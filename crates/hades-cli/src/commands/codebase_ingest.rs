//! Native Rust implementation of the `hades codebase ingest` command.
//!
//! Walks a directory (or single file), detects language, runs AST
//! analysis, chunks at function/class boundaries, embeds chunks via
//! the Persephone embedder, and stores everything in dedicated codebase
//! collections.
//!
//! Supports:
//! - Recursive directory traversal (respects common ignore patterns)
//! - Language auto-detection from file extension
//! - Incremental ingestion via symbol_hash comparison
//! - Python import graph resolution (file→file edges)
//! - Rust and Go semantic enrichment through language servers
//! - Per-file error isolation in batch mode

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use ignore::WalkBuilder;
use serde_json::{Value, json};
use tracing::{debug, error, info, warn};

use hades_core::HadesConfig;
use hades_core::chunking::ChunkingStrategy;
use hades_core::chunking::prechunk::PrechunkWindow;
use hades_core::code::lsp::go_symbols::GoSymbolExtractor;
use hades_core::code::lsp::symbols::FileExtraction;
use hades_core::code::lsp::{
    EdgeKind, GoplsSession, LspEdgeResolver, RustAnalyzerSession, RustSymbolExtractor,
    group_files_by_crate, group_files_by_go_module,
};
use hades_core::code::{
    self, AnalysisOptions, AnalysisTier, AnalyzerOutcome, AstChunking, Language, Symbol, SymbolKind,
};
use hades_core::code::{cpp_edges, python_calls, rust_imports, tree_sitter_edges};
use hades_core::db::collections::CODEBASE;
use hades_core::db::crud;
use hades_core::db::keys;
use hades_core::db::query::ExecutionTarget;
use hades_core::db::{ArangoErrorKind, ArangoPool};
use hades_core::home::{
    fault::{Fault, fixed_text},
    reading,
};
pub(crate) use hades_core::ingest_routing::discovery::discover_by_route;
use hades_core::ingest_routing::discovery::{SKIP_DIRS, UnhandledFile, shebang_of};
use hades_core::persephone::embedding::EmbeddingClient;

use super::output::{self, OutputFormat};

/// Per-file result for JSON output.
#[derive(serde::Serialize)]
struct FileResult {
    path: String,
    success: bool,
    language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_symbols: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_chunks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_embeddings: Option<usize>,
    /// Embedding preparation failed; the previous committed graph is retained.
    /// The summary keeps this diagnostic separate from database write failures.
    #[serde(skip_serializing_if = "Option::is_none")]
    embedding_error: Option<String>,
    /// Whose fault a failure is, in a home read alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    fault: Option<Fault>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    duration_ms: u64,
}

/// Why the chunks of a file have no vectors.
struct NotEmbedded {
    message: String,
    fault: Fault,
}

/// Codebase ingest command failed with partial results.
#[derive(Debug, thiserror::Error)]
#[error("{failed} of {total} files failed to ingest")]
pub struct CodebaseIngestFailure {
    pub total: usize,
    pub failed: usize,
}

/// Accumulators for cross-file import resolution.
///
/// Collects per-file import data during the ingest loop so that
/// import edges can be resolved in a batch pass after all files are processed.
#[derive(Default)]
struct ImportContext {
    prepared_sources: HashMap<String, String>,
    prepared_symbols: HashMap<String, Vec<Value>>,
    /// Python: rel_path → list of import symbols (with metadata for resolution).
    python_imports: HashMap<String, Vec<Symbol>>,
    /// Python: rel_path → all definition symbols (for building the resolution index).
    python_file_symbols: HashMap<String, Vec<Symbol>>,
    /// Rust: rel_path → list of expanded use-paths.
    rust_imports: HashMap<String, Vec<String>>,
    /// Rust: rel_path → all symbols (for building the resolution index).
    rust_file_symbols: HashMap<String, Vec<Symbol>>,
    /// C/C++/CUDA: rel_path → semantic symbols and resolved call metadata.
    cpp_file_symbols: HashMap<String, Vec<Symbol>>,
    /// File keys whose libclang analysis succeeded this run. Their symbols'
    /// prior libclang call edges are replaced by this run's answer, including
    /// "no calls" (#194). Preserved files are absent: they carry no call
    /// metadata, so their earlier answers stand.
    cpp_semantic_file_keys: Vec<String>,
    /// Lower-fidelity files used for syntax-only relationship resolution.
    structural_file_symbols: HashMap<String, Vec<Symbol>>,
    /// Inbound edges remapped inside acknowledged file transactions.
    repointed_edges: u64,
    committed_revisions: HashMap<String, String>,
    remapped_symbols: usize,
}

/// What the code phase runs over.
pub enum CodeSource {
    /// A path of this machine: discover the files, take the namespace from the path,
    /// and use every analyzer there is.
    Tree(PathBuf),
    /// The named tree of a home read.
    Home(HomeSource),
}

/// The chosen code files of one code root (g13). No discovery, no ignore files, no
/// git, no language server and no libclang: the person chose the files, and what is
/// in them must start nothing and open nothing on this machine.
pub struct HomeSource {
    /// Where the code root is in the tree. No row and no key has it.
    pub base: PathBuf,
    /// The key of the code root's folder.
    pub namespace: String,
    pub files: Vec<HomeFile>,
    /// Files that are read already. The others are linked to them, and they are
    /// never stored again.
    pub context: Vec<HomeFile>,
    /// The key of the job, for the mark on the file that is worked on.
    pub job: String,
}

impl HomeSource {
    /// Say on its edge that this file is worked on, and take that off the last one.
    ///
    /// One that cannot be written stops nothing: the read goes on, and only a file
    /// that ends the whole process would then have no name.
    async fn at(&self, db: &ArangoPool, last: &mut Option<String>, file: &HomeFile) {
        let marked = reading::trying(db, last.as_deref(), &file.key, &file.hash, &self.job).await;
        if let Err(error) = marked {
            warn!(file = %file.key, %error, "the file that is read is not marked");
        }
        *last = Some(file.key.clone());
    }

    /// Say on all edges that the links between the files are made now.
    async fn linking(&self, db: &ArangoPool) {
        let files: Vec<(&str, &str)> = self
            .files
            .iter()
            .map(|file| (file.key.as_str(), file.hash.as_str()))
            .collect();
        if let Err(error) = reading::linking(db, &files, &self.job).await {
            warn!(%error, "the project whose links are made is not marked");
        }
    }
}

pub struct HomeFile {
    pub path: PathBuf,
    /// The key of the file's row in the home map.
    pub key: String,
    /// The hash of its bytes, as the map has it.
    pub hash: String,
}

/// What one file is in a run.
#[derive(Debug, Clone, Copy)]
enum Role<'a> {
    Tree,
    /// A file of a home map, by the key of its row. The code row holds the key, so
    /// that a forget removes no other file's reading.
    Home(&'a str),
    /// A file of [`HomeSource::context`].
    Context,
}

/// The result of a context file that is not as it was read.
fn left_out(rel_path: &str) -> FileResult {
    FileResult {
        path: rel_path.to_owned(),
        success: true,
        language: None,
        num_symbols: None,
        num_chunks: None,
        num_embeddings: None,
        embedding_error: None,
        fault: None,
        skipped: Some(true),
        error: Some("not linked to: the stored row is not this file as it was read".into()),
        duration_ms: 0,
    }
}

/// One half of an ingest, as data rather than as printed output.
///
/// The unified `hades ingest` runs the code phase and the document phase against
/// one root and emits a single envelope, so neither phase may print its own. The
/// failure travels beside the summary instead of replacing it: a run that
/// ingested 180 files and lost its enrichment has to report both.
pub struct PhaseOutcome {
    /// The phase's summary, as it would have appeared in its own envelope.
    pub data: Value,
    /// Set when the phase finished but its outcome is a failure.
    pub failure: Option<anyhow::Error>,
}

/// Run the codebase ingest command, printing its own envelope.
#[allow(clippy::too_many_arguments)]
pub async fn run(
    config: &HadesConfig,
    path: PathBuf,
    language: Option<&str>,
    batch: bool,
    unparsed_ext: &[String],
    compile_commands: Option<&Path>,
    force: bool,
    allow_analysis_downgrade: bool,
) -> Result<()> {
    let outcome = run_phase(
        config,
        CodeSource::Tree(path),
        language,
        batch,
        unparsed_ext,
        compile_commands,
        force,
        allow_analysis_downgrade,
        false,
        "--allow-analysis-downgrade",
        std::sync::Arc::new(hades_core::source_git::Batch::default()),
    )
    .await?;
    output::print_output_with_success(
        "codebase.ingest",
        outcome.data,
        &OutputFormat::Json,
        outcome.failure.is_none(),
    );
    match outcome.failure {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// The code phase itself.
// TODO: support --batch to enable parallel/batched ingestion
#[allow(clippy::too_many_arguments)]
pub async fn run_phase(
    config: &HadesConfig,
    source: CodeSource,
    language: Option<&str>,
    batch: bool,
    unparsed_ext: &[String],
    compile_commands: Option<&Path>,
    force: bool,
    allow_analysis_downgrade: bool,
    allow_degraded_enrichment: bool,
    request_failure_option: &'static str,
    provenance: std::sync::Arc<hades_core::source_git::Batch>,
) -> Result<PhaseOutcome> {
    let cmd_start = Instant::now();

    // Resolve the ingest root before anything derives from it.
    let (path, source_git) = match &source {
        CodeSource::Tree(path) => {
            let path = resolve_ingest_root(path)?;
            let source_git = provenance.resolve(&path).await?;
            (path, source_git)
        }
        // No git: it would run hooks and filters that the project names.
        CodeSource::Home(home) => (home.base.clone(), None),
    };
    let home = match &source {
        CodeSource::Tree(_) => None,
        CodeSource::Home(home) => Some(home),
    };

    let unparsed_set = normalize_unparsed_ext(unparsed_ext);
    let lang_override = parse_language_arg(language)?;

    // Connect to services.
    let db = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;
    hades_core::embedding_profile::admission::require_legacy(&db, "code ingestion").await?;

    // Embedding is optional — ingest proceeds without vectors if the service is unavailable.
    let embedder = match EmbeddingClient::connect_at(&config.embedding.service.socket).await {
        Ok(client) => {
            info!("connected to embedding service");
            Some(client)
        }
        Err(e) => {
            warn!(error = %e, "embedding service unavailable — ingesting without vectors");
            None
        }
    };

    // A file without vectors would look read and never be found by a search.
    if home.is_some() && embedder.is_none() {
        bail!("the embedding service is unavailable, and a read of chosen files needs it");
    }

    // Ask the backend what it will accept, once per run. The answer is a
    // property of the load profile the embedder happens to be running, so it
    // cannot be a constant and must not be read per file.
    let embedding_window = resolve_embedding_window(embedder.as_ref(), config).await?;

    // Ensure codebase collections exist.
    ensure_collections(&db).await?;

    // Discover source files.
    let files = match home {
        Some(home) => home.files.iter().map(|file| file.path.clone()).collect(),
        None => discover_files(&path, lang_override, &unparsed_set)?,
    };
    if home.is_none() {
        provenance.prepare(&files).await;
    }
    let source_git = if files.is_empty() || home.is_some() {
        source_git
    } else {
        provenance.common(&files).await?
    };
    if files.is_empty() {
        return Ok(PhaseOutcome {
            data: json!({ "source_git": source_git, "total": 0, "message": "no supported source files found" }),
            failure: None,
        });
    }

    info!(file_count = files.len(), "discovered source files");

    // Compute base path for relative paths.
    let base = match home {
        Some(home) => home.base.clone(),
        None => ingest_base_path(&path),
    };
    let namespace = match home {
        Some(home) => &home.namespace,
        None => base.to_str().context("ingest root must be valid UTF-8")?,
    };
    preflight_file_identities(&db, namespace, &base, &files).await?;

    // ── Analyzer preflight (#164/#167) ─────────────────────────────────
    // Resolve each needed analyzer (config/env override wins over PATH) and
    // probe it FROM the ingest base, because the rustup shim resolves
    // per-directory. This runs BEFORE any file is touched, so an analyzer that
    // cannot run stops the ingest up front rather than after files have been
    // rewritten without its enrichment (#164). Re-ingest no longer purges a
    // file's semantic edges (codebase_persist.rs keeps them until a successful
    // request replaces them), but a replaced file node still loses the
    // analyzer's markers. `--allow-analysis-downgrade` is the explicit
    // override, matching its existing fidelity semantics.
    // None of them runs for a home read: they are programs that obey the project,
    // and there the project is a user's upload (g13).
    let needs_rust = home.is_none()
        && files
            .iter()
            .any(|f| is_semantic_target(f, lang_override, &unparsed_set, Language::Rust, "rs"));
    let needs_go = home.is_none()
        && files
            .iter()
            .any(|f| is_semantic_target(f, lang_override, &unparsed_set, Language::Go, "go"));
    let rust_analyzer_cmd = if needs_rust {
        preflight_or_bail(
            "rust-analyzer",
            config.analyzers.rust_analyzer.as_deref(),
            &base,
            allow_analysis_downgrade,
        )
        .await?
    } else {
        None
    };
    let gopls_cmd = if needs_go {
        preflight_or_bail(
            "gopls",
            config.analyzers.gopls.as_deref(),
            &base,
            allow_analysis_downgrade,
        )
        .await?
    } else {
        None
    };

    // Snapshot old endpoint identities once, before any file replaces vertices.
    // The final indexed orphan pass needs deleted identities as well as survivors.
    let affected_keys: Vec<_> = files
        .iter()
        .map(|path| keys::scoped_file_key(namespace, &rel_path_for(&base, path)))
        .collect();
    let affected_ids = hades_core::db::query::query(
        &db,
        "FOR fk IN @keys FOR s IN @@symbols FILTER s.file_key == fk RETURN s._id",
        Some(&json!({"keys":affected_keys,"@symbols":CODEBASE.symbols})),
        None,
        false,
        ExecutionTarget::Writer,
    )
    .await?
    .results
    .into_iter()
    .map(|id| {
        id.as_str()
            .map(str::to_owned)
            .context("invalid prior symbol identity")
    })
    .collect::<Result<Vec<_>>>()?;

    // Process each file with per-file error isolation.
    let mut results: Vec<FileResult> = Vec::with_capacity(files.len());
    // File keys whose symbol set was rebuilt this run — the inputs to the
    // post-run dangling-edge sweep (#183).
    let mut rewritten_file_keys: Vec<String> = Vec::new();
    // Accumulators for cross-file import resolution.
    let mut imports = ImportContext {
        prepared_sources: HashMap::new(),
        prepared_symbols: HashMap::new(),
        python_imports: HashMap::new(),
        python_file_symbols: HashMap::new(),
        rust_imports: HashMap::new(),
        rust_file_symbols: HashMap::new(),
        cpp_file_symbols: HashMap::new(),
        cpp_semantic_file_keys: Vec::new(),
        structural_file_symbols: HashMap::new(),
        repointed_edges: 0,
        committed_revisions: HashMap::new(),
        remapped_symbols: 0,
    };
    let rust_abs_paths: Vec<_> = files
        .iter()
        .filter(|path| is_semantic_target(path, lang_override, &unparsed_set, Language::Rust, "rs"))
        .cloned()
        .collect();
    let go_abs_paths: Vec<_> = files
        .iter()
        .filter(|path| is_semantic_target(path, lang_override, &unparsed_set, Language::Go, "go"))
        .cloned()
        .collect();
    // Discover incomplete semantic results BEFORE replacing any stored file.
    // A later warning cannot recover edges already purged by replacement (#179).
    let rust_prepared = if rust_analyzer_cmd.is_some() {
        prepare_rust_analyzer_phase(&base, &rust_abs_paths, rust_analyzer_cmd.as_deref()).await?
    } else {
        PreparedLsp::default()
    };
    let go_prepared = if gopls_cmd.is_some() {
        prepare_gopls_phase(&base, &go_abs_paths, gopls_cmd.as_deref()).await?
    } else {
        PreparedLsp::default()
    };
    imports
        .prepared_sources
        .extend(rust_prepared.source_hashes.clone());
    imports
        .prepared_sources
        .extend(go_prepared.source_hashes.clone());

    for (prepared, analyzer) in [(&rust_prepared, "rust-analyzer"), (&go_prepared, "gopls")] {
        let resolver =
            LspEdgeResolver::new_scoped(prepared.extractions.clone(), analyzer, namespace);
        for symbol in resolver.build_symbol_documents() {
            imports
                .prepared_symbols
                .entry(symbol.file_path.clone())
                .or_default()
                .push(serde_json::to_value(symbol)?);
        }
    }

    // Auto-activate batch mode for large input sets.
    let batch_mode = batch || files.len() > 5;

    let total_files = files.len();
    // What a project is linked to comes first, so that a stop leaves it out of
    // nothing that is stored.
    let mut marked = None;
    for (home, file) in home
        .into_iter()
        .flat_map(|home| home.context.iter().map(move |file| (home, file)))
    {
        home.at(&db, &mut marked, file).await;
        let rel_path = rel_path_for(&base, &file.path);
        let role = Role::Context;
        let read = ingest_file(
            &db,
            embedder.as_ref(),
            config,
            &file.path,
            &rel_path,
            None,
            &mut imports,
            None,
            force,
            true,
            false,
            embedding_window,
            namespace,
            &None,
            role,
        );
        if let Err(error) = read.await {
            warn!(path = %rel_path, error = %format!("{error:#}"), "a file is not linked to");
        }
    }
    for (idx, file_path) in files.iter().enumerate() {
        if batch_mode {
            let progress = json!({
                "type": "progress",
                "current": idx + 1,
                "total": total_files,
                "percent": ((idx + 1) as f64 / total_files as f64 * 100.0),
            });
            eprintln!("{}", serde_json::to_string(&progress).unwrap_or_default());
        }

        let item_start = Instant::now();
        let rel_path = rel_path_for(&base, file_path);

        // Route unparsed-allowlisted files (e.g. CUDA `.cu`) through the
        // parser-free fallback: line/size chunk + embed, no AST (#121).
        let file_ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_lowercase());
        // The unparsed allowlist is orthogonal to `--language`: an allowlisted
        // extension with no recognized parser (e.g. `.cu`) always takes the
        // parser-free path, even when `--language` is set for other files.
        // `discover_files` likewise includes these regardless of the override.
        // Extensionless scripts are classified by shebang: a `#!…python3` file
        // gets the Python analyzer, a `#!/bin/bash` one has no analyzer and
        // takes the raw-text path rather than erroring out (#183).
        let shebang = if file_ext.is_none() {
            shebang_of(file_path)
        } else {
            None
        };
        let shebang_lang = shebang.and_then(|(_, lang)| lang);
        let has_shebang = shebang.is_some();
        // An explicit `--language` still wins; shebang only fills the gap where
        // there was previously no signal at all.
        let effective_override = lang_override.or(shebang_lang);
        // The unparsed allowlist stays orthogonal to `--language`: an
        // allowlisted extension with no parser takes the raw-text path even when
        // `--language` is set for other files. Only the shebang clause is gated,
        // and only on a shebang-derived language — gating the whole predicate on
        // `effective_override` would send `--unparsed-ext sh` files through
        // whatever `--language` names, and diverge from `is_semantic_target`,
        // which is the split #164 exists to prevent.
        let is_unparsed = Language::from_path(&rel_path).is_none()
            && (file_ext
                .as_deref()
                .is_some_and(|e| unparsed_set.contains(e))
                || (has_shebang && shebang_lang.is_none() && lang_override.is_none()));

        let role = match home {
            Some(home) => {
                home.at(&db, &mut marked, &home.files[idx]).await;
                Role::Home(&home.files[idx].key)
            }
            None => Role::Tree,
        };
        let result = async {
            let source_git = match home {
                Some(_) => None,
                None => provenance.resolve(file_path).await?,
            };
            if is_unparsed {
                async {
                    let key = keys::scoped_file_key(namespace, &rel_path);
                    let observed = super::codebase_persist::revision(db.writer(), &key).await?;
                    let result = ingest_unparsed_file(
                        &db,
                        embedder.as_ref(),
                        config,
                        embedding_window,
                        file_path,
                        &rel_path,
                        None,
                        "no registered language or grammar",
                        force,
                        allow_analysis_downgrade,
                        namespace,
                        &source_git,
                        role,
                    )
                    .await?;
                    if result.skipped == Some(true) && result.num_symbols.is_none() {
                        collect_preserved_targets(
                            &db,
                            &key,
                            observed.as_deref(),
                            &rel_path,
                            None,
                            &mut imports,
                        )
                        .await?;
                    }
                    Ok::<_, anyhow::Error>(result)
                }
                .await
            } else {
                ingest_file(
                    &db,
                    embedder.as_ref(),
                    config,
                    file_path,
                    &rel_path,
                    effective_override,
                    &mut imports,
                    compile_commands,
                    force,
                    allow_analysis_downgrade,
                    gopls_cmd.is_some(),
                    embedding_window,
                    namespace,
                    &source_git,
                    role,
                )
                .await
            }
        }
        .await;

        let duration = item_start.elapsed().as_millis() as u64;
        match result {
            Ok(r) => {
                // A file that was actually rewritten (not skipped) had its symbol
                // set purged and rebuilt, so a symbol another file points at may
                // have disappeared. Remember it for the post-run dangling sweep.
                if r.skipped != Some(true) && r.success {
                    rewritten_file_keys.push(keys::scoped_file_key(namespace, &rel_path));
                }
                results.push(FileResult {
                    duration_ms: duration,
                    fault: r.fault.filter(|_| home.is_some()),
                    ..r
                })
            }
            Err(e) => {
                error!(path = %rel_path, error = %format!("{e:#}"), "ingest failed");
                results.push(FileResult {
                    path: rel_path,
                    success: false,
                    language: None,
                    num_symbols: None,
                    num_chunks: None,
                    num_embeddings: None,
                    embedding_error: None,
                    fault: home.map(|_| Fault::of(&e)),
                    skipped: None,
                    // The report of a home read keeps no text that can name another file.
                    error: Some(match home {
                        Some(_) => fixed_text(&e),
                        None => format!("{e:#}"),
                    }),
                    duration_ms: duration,
                });
            }
        }
    }

    // What follows is about all files together, so the mark is on each of them.
    if let Some(home) = home {
        home.linking(&db).await;
    }

    // Resolve Python import graph edges (file→symbol where possible, file→file fallback).
    let py_symbol_index = build_python_symbol_index_scoped(&imports.python_file_symbols, namespace);
    let py_import_edges = resolve_python_imports_scoped(
        &imports.python_imports,
        &imports.python_file_symbols,
        &py_symbol_index,
        namespace,
    );

    // Resolve Python call graph edges (symbol → symbol). Uses the calls + parent_symbol
    // metadata attached during AST extraction; reuses the bare-name index already built
    // for imports as the Strategy-3 fallback.
    let py_qualified_index =
        python_calls::build_qualified_index_scoped(&imports.python_file_symbols, namespace);
    let py_call_edges = python_calls::resolve_python_calls_scoped(
        &imports.python_file_symbols,
        &py_qualified_index,
        &py_symbol_index,
        namespace,
    );

    // Resolve compiler-grade C/C++/CUDA calls, including CUDA kernel launches.
    // libclang records target USRs and definition spans during each file parse;
    // this batch phase maps them onto HADES's cross-file span keys.
    let cpp_call_edges =
        cpp_edges::resolve_cpp_calls_scoped(&base, &imports.cpp_file_symbols, namespace);

    let structural_edges =
        tree_sitter_edges::resolve_scoped(&imports.structural_file_symbols, namespace);

    // Resolve Rust import graph edges (file → symbol).
    let rust_symbol_index =
        rust_imports::build_symbol_index_scoped(&imports.rust_file_symbols, namespace);
    let rs_import_edges = rust_imports::resolve_rust_imports_scoped(
        &imports.rust_imports,
        &rust_symbol_index,
        namespace,
    );

    // This separate enrichment stage is all-or-nothing. File replacements
    // preceding it remain committed, but failures cannot masquerade as success.
    // In a home read one file that nobody can parse must not keep a whole project
    // without links. A file that failed is in none of the maps above, and the read
    // that takes it at last links the others to it (g13).
    let deferred = home.is_none() && results.iter().any(|result| !result.success);
    let relationship_error = if deferred {
        Some(
            "relationship stage deferred because file preparation failed; retry ingestion"
                .to_owned(),
        )
    } else {
        super::codebase_persist::store_relationships(
        &db,
        std::mem::take(&mut imports.committed_revisions),
        vec![super::codebase_persist::SemanticReplacement {
            collection: CODEBASE.calls_edges,
            analyzer: "libclang",
            file_keys: std::mem::take(&mut imports.cpp_semantic_file_keys),
            // The resolver's scope: every C-family file in this run, analyzed
            // or preserved (#194 review).
            target_file_keys: imports
                .cpp_file_symbols
                .keys()
                .map(|rel_path| keys::scoped_file_key(namespace, rel_path))
                .collect(),
        }],
        vec![
            (CODEBASE.imports_edges, py_import_edges.clone()),
            (CODEBASE.calls_edges, py_call_edges.clone()),
            (CODEBASE.calls_edges, cpp_call_edges.clone()),
            (CODEBASE.calls_edges, structural_edges.calls.clone()),
            (CODEBASE.imports_edges, structural_edges.imports.clone()),
            (CODEBASE.imports_edges, rs_import_edges.clone()),
        ],
    ).await.err().map(|error| format!("failed to atomically store cross-file relationships; earlier file replacements remain committed: {error}"))
    };
    let stored_relationships = usize::from(relationship_error.is_none());

    let total_import_edges =
        py_import_edges.len() + rs_import_edges.len() + structural_edges.imports.len();

    let mut enrichment_failure: Option<String> = None;

    // ── rust-analyzer deep analysis ────────────────────────────────────
    // Persist complete results prepared before replacement. The storage pass
    // augments syn symbols with qualified names, calls and impl-trait edges.
    let ra_stats = if relationship_error.is_none()
        && !rust_abs_paths.is_empty()
        && rust_analyzer_cmd.is_some()
    {
        rust_prepared
            .store(&db, &base, "rust-analyzer", "ra", &results)
            .await
    } else {
        rust_prepared.stats
    };

    // Total enrichment failure is loud, not an info line (#164). The preflight
    // passed, Rust files were ingested, and the phase produced nothing — that
    // is the exact state that previously reported success while the graph
    // silently lost its calls/implements layer. Only the downgrade flag makes
    // proceeding an explicit choice.
    if relationship_error.is_none()
        && !rust_abs_paths.is_empty()
        && rust_analyzer_cmd.is_some()
        && ra_stats.workspaces == 0
        && !ra_stats.store_failed
        && !allow_analysis_downgrade
    {
        enrichment_failure.get_or_insert_with(|| {
            format!(
                "rust-analyzer enrichment produced nothing across {} Rust file(s) \
             (crates_analyzed = 0) despite a passing preflight. The graph would \
             keep syn symbols but lose calls/implements edges. Investigate the \
             analyzer session logs above, or pass --allow-analysis-downgrade to \
             accept the loss explicitly.",
                rust_abs_paths.len()
            )
        });
    }

    // A store failure is a distinct stage from analysis failure (#180): the
    // analyzer did its job, but the results never reached ArangoDB. Attribute
    // it correctly so operators don't chase analyzer session logs for a
    // database error.
    if ra_stats.store_failed && !allow_analysis_downgrade {
        enrichment_failure.get_or_insert_with(|| {
            format!(
                "rust-analyzer analyzed {} crate(s) but enrichment storage failed (see warnings \
             for source/revision validation or database errors). Earlier commits may remain; \
             retry or explicitly accept incomplete enrichment with --allow-analysis-downgrade.",
                ra_stats.workspaces
            )
        });
    }

    let gopls_stats =
        if relationship_error.is_none() && !go_abs_paths.is_empty() && gopls_cmd.is_some() {
            go_prepared
                .store(&db, &base, "gopls", "gopls", &results)
                .await
        } else {
            go_prepared.stats
        };

    // Enrichment failures are recorded rather than raised here, and returned
    // after the summary JSON is printed. `codebase ingest` writes the graph
    // before these checks run, so unwinding early exits non-zero having done
    // the work and printed nothing on stdout — which reads as "ingest failed,
    // nothing written" to anything parsing the output (#194 review). The
    // existing `CodebaseIngestFailure` at the end of this function already
    // follows print-then-fail; these now match it.

    // Same store-vs-analysis attribution as the rust-analyzer path (#180):
    // gopls analyzed its modules but the results never reached ArangoDB, so
    // exiting 0 would silently lose the Go calls/implements layer.
    if gopls_stats.store_failed && !allow_analysis_downgrade {
        enrichment_failure.get_or_insert_with(|| {
            format!(
                "gopls analyzed {} module(s) but enrichment storage failed (see warnings \
             for source/revision validation or database errors). Earlier commits may remain; \
             retry or explicitly accept incomplete enrichment with --allow-analysis-downgrade.",
                gopls_stats.workspaces
            )
        });
    }

    // Same loud-zero rule as rust-analyzer (#164), widened to partial failure.
    //
    // A passing preflight with Go files ingested and zero modules analyzed is
    // silent semantic loss. So is *some* modules analyzed — but only when this
    // run actually rewrote files in a module that failed. The fidelity guard
    // stands aside for `.go` files whenever the phase is scheduled (#193), so a
    // failed module means the files it owns were purged and rebuilt at
    // `structural` with nothing restoring their semantic layer.
    //
    // Gated on real loss, not on the failure alone: `go_abs_paths` comes from
    // discovery and includes files this run skipped as unchanged. Those were
    // never purged, so the previous run's gopls symbols and edges are still in
    // the graph and there is nothing to report. Bailing there would assert a
    // loss that did not happen, on the common case of re-running ingest over an
    // unchanged tree with one perpetually-unhappy module.
    let rewritten_go_under_failed_module = failed_enrichment_paths(&base, &results, &gopls_stats);
    let rewritten_rust_under_failure = failed_enrichment_paths(&base, &results, &ra_stats);
    if !allow_analysis_downgrade && !rewritten_rust_under_failure.is_empty() {
        enrichment_failure.get_or_insert_with(|| format!(
            "rust-analyzer enrichment incomplete for rewritten files: {}; retry ingestion or explicitly allow analysis downgrade",
            rewritten_rust_under_failure.join(", ")
        ));
    }

    if relationship_error.is_none()
        && !go_abs_paths.is_empty()
        && gopls_cmd.is_some()
        && !allow_analysis_downgrade
    {
        if gopls_stats.workspaces == 0 {
            enrichment_failure.get_or_insert_with(|| {
                format!(
                    "gopls enrichment produced nothing across {} Go file(s) despite a \
                 passing preflight. Investigate the session logs above, or pass \
                 --allow-analysis-downgrade to accept the loss explicitly.",
                    go_abs_paths.len()
                )
            });
        } else if !rewritten_go_under_failed_module.is_empty() {
            enrichment_failure.get_or_insert_with(|| {
                format!(
                    "gopls analyzed {} of {} Go module(s); {} workspace/file failures \
                 (see the warnings above). {} file(s) under the failed module(s) were \
                 refreshed from source with prior semantic edges retained where available. \
                 Fix the failing module(s) and re-run, or pass --allow-analysis-downgrade \
                 to accept incomplete enrichment explicitly.",
                    gopls_stats.workspaces,
                    gopls_stats.workspaces_attempted,
                    gopls_stats.failed_workspaces.len() + gopls_stats.failed_files.len(),
                    rewritten_go_under_failed_module.len()
                )
            });
        } else if !gopls_stats.failed_workspaces.is_empty() {
            warn!(
                analyzed = gopls_stats.workspaces,
                attempted = gopls_stats.workspaces_attempted,
                failed = gopls_stats.failed_workspaces.len(),
                "gopls could not start a session for some module(s); no file under \
                 them was rewritten this run, so nothing was lost"
            );
        }
    }

    let failed_requests = ra_stats.failed_request_count + gopls_stats.failed_request_count;
    // Unified ingest accepts request failures only, not tier loss or store errors (#179).
    if failed_requests > 0 && !(allow_analysis_downgrade || allow_degraded_enrichment) {
        enrichment_failure.get_or_insert_with(|| format!("{failed_requests} semantic request(s) failed after retry; content refreshed; prior affected semantic edges retained; retry or explicitly accept degraded enrichment with {request_failure_option}"));
    }

    // Earlier file commits survive a skipped/failed enrichment store. Cleanup
    // therefore runs unconditionally and reports failure without masking it.
    if let Err(error) = super::codebase_persist::prune_semantic_orphans(&db, affected_ids).await {
        enrichment_failure.get_or_insert_with(|| {
            format!("semantic orphan cleanup failed; graph may retain invalid endpoints: {error:#}")
        });
    }

    // Report inbound edges left dangling by this run's rebuilds.
    //
    // Purging a file removes only its *outgoing* edges, by design — inbound ones
    // are owned by other source files this run may not have touched. A rebuild
    // that drops a symbol (rename, re-qualification, analyzer change) leaves
    // those pointing at nothing, which fails the `imports_edge_endpoints`
    // invariant in `codebase validate` (#183). Counted, not deleted: the edge
    // records a real dependency, and removing it would erase the only signal
    // that the dependent needs re-ingesting. Runs after the enrichment phases so
    // a symbol rust-analyzer/gopls recreates is not counted as gone.
    // File transactions already re-pointed moved symbols (#9). A symbol that kept
    // its name and changed only its line is the common case, and its dependents
    // were skipped precisely because nothing about them changed -- so the edge is
    // still correct about the dependency and wrong only about the key.
    let repointed = imports.repointed_edges;
    if repointed > 0 {
        info!(
            edges = repointed,
            symbols = imports.remapped_symbols,
            "re-pointed inbound edges onto symbols that moved without being renamed"
        );
    }

    let dangling_inbound = count_dangling_inbound(&db, &rewritten_file_keys).await;
    if dangling_inbound > 0 {
        warn!(
            edges = dangling_inbound,
            "inbound edges point at symbols this run removed and could not be \
             re-pointed: the symbol was renamed or dropped, or its qualified name \
             gained or lost a sibling, which makes position stop identifying it; \
             re-run `codebase ingest --force <the same ingest root>` to re-resolve \
             them (--force because the dependents' own content_hash is unchanged, \
             and the original root because keys are relative to it -- a narrower \
             path re-bases them and writes duplicate nodes), or run \
             `hades codebase prune-orphans` to drop them"
        );
    }

    // Output summary.
    let total = results.len();
    let succeeded = results.iter().filter(|r| r.success).count();
    let failed = results
        .iter()
        .filter(|r| !r.success && r.skipped != Some(true))
        .count();
    let skipped = results.iter().filter(|r| r.skipped == Some(true)).count();
    let duration_ms = cmd_start.elapsed().as_millis() as u64;

    let files_embedded = results
        .iter()
        .filter(|r| r.num_embeddings.is_some_and(|n| n > 0))
        .count();
    let total_embeddings: usize = results.iter().filter_map(|r| r.num_embeddings).sum();

    // Files preserved because embedding preparation failed (e.g. embedder
    // GPU OOM, timeout). Their per-file `embedding_error` carries the message;
    // we surface a count + the affected paths here so a green-looking "completed"
    // doesn't hide silent vector loss.
    let embedding_failures: Vec<&str> = results
        .iter()
        .filter(|r| r.embedding_error.is_some())
        .map(|r| r.path.as_str())
        .collect();

    let mut result_data = json!({
        "source_git": source_git,
        "total": total,
        "completed": succeeded,
        "failed": failed,
        "skipped": skipped,
        "embedding": {
            "service_connected": embedder.is_some(),
            "files_embedded": files_embedded,
            "total_embeddings": total_embeddings,
            "files_with_embedding_failures": embedding_failures.len(),
            "embedding_failure_paths": embedding_failures,
        },
        // Inbound edges now pointing at symbols this run removed. Surfaced in
        // the JSON contract, not just stderr, so an agent parsing stdout sees
        // that the graph needs attention rather than only "completed: N".
                        "dangling_inbound_edges": dangling_inbound,
        // Inbound edges re-pointed onto symbols that moved without being
        // renamed (#9), as opposed to the ones above, which could not be.
        "repointed_inbound_edges": repointed,
        "relationship_error": relationship_error,
        "enrichment_error": enrichment_failure,
        "import_edges": total_import_edges * stored_relationships,
        "python_import_edges": py_import_edges.len() * stored_relationships,
        "rust_import_edges": rs_import_edges.len() * stored_relationships,
        "python_call_edges": py_call_edges.len() * stored_relationships,
        "cpp_call_edges": cpp_call_edges.len() * stored_relationships,
        "structural_call_edges": structural_edges.calls.len() * stored_relationships,
        "structural_import_edges": structural_edges.imports.len() * stored_relationships,
        "rust_analyzer": {
            "symbols": ra_stats.symbols,
            "edges": ra_stats.edges,
            "crates_analyzed": ra_stats.workspaces,
            "failed_workspaces": ra_stats.failed_workspaces,
            "failed_files": ra_stats.failed_files,
            "failed_requests": ra_stats.failed_requests,
            "failed_request_count": ra_stats.failed_request_count,
            "failed_requests_truncated": ra_stats.failed_request_count > ra_stats.failed_requests.len(),
            "no_calls": ra_stats.no_calls,
            "no_call_count": ra_stats.no_call_count,
            "store_errors": ra_stats.store_errors,
            "store_failed": ra_stats.store_failed,
        },
        "gopls": {
            "symbols": gopls_stats.symbols,
            "edges": gopls_stats.edges,
            "modules_analyzed": gopls_stats.workspaces,
            "failed_workspaces": gopls_stats.failed_workspaces,
            "failed_files": gopls_stats.failed_files,
            "failed_requests": gopls_stats.failed_requests,
            "failed_request_count": gopls_stats.failed_request_count,
            "failed_requests_truncated": gopls_stats.failed_request_count > gopls_stats.failed_requests.len(),
            "no_calls": gopls_stats.no_calls,
            "no_call_count": gopls_stats.no_call_count,
            "store_errors": gopls_stats.store_errors,
            "store_failed": gopls_stats.store_failed,
        },
        "results": results,
        "duration_ms": duration_ms,
    });
    if home.is_some() {
        result_data["analyzers"] = json!("in_process");
    }

    // The failure travels with the summary rather than replacing it, so the
    // caller can emit both. Enrichment loss outranks per-file failures because
    // it means the graph is missing a whole layer of edges.
    let failure = if let Some(message) = relationship_error {
        Some(anyhow::anyhow!("{message}"))
    } else if let Some(message) = enrichment_failure {
        Some(anyhow::anyhow!("{message}"))
    } else if failed > 0 {
        Some(CodebaseIngestFailure { total, failed }.into())
    } else {
        None
    };

    Ok(PhaseOutcome {
        data: result_data,
        failure,
    })
}
/// Escape hatch for the late-chunking path, read once per process.
static LATE_CHUNKING_DISABLED: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("HADES_DISABLE_LATE_CHUNKING")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
});

/// Resolve the shared policy before any file writes; no guessed backend ceiling.
async fn resolve_embedding_window(
    embedder: Option<&EmbeddingClient>,
    config: &HadesConfig,
) -> Result<Option<PrechunkWindow>> {
    match embedder {
        Some(client) => Ok(Some(config.chunking.prechunk.from_backend(client).await?)),
        None => Ok(None), // no embedding request or row will be produced
    }
}

#[allow(clippy::too_many_arguments)]
async fn prepare_embeddings(
    embedder: Option<&EmbeddingClient>,
    config: &HadesConfig,
    source: &str,
    chunks: Vec<hades_core::chunking::TextChunk>,
    embedding_window: Option<PrechunkWindow>,
    fkey: &str,
    late: bool,
) -> Result<(
    Vec<hades_core::chunking::TextChunk>,
    Vec<usize>,
    Vec<Value>,
    Option<NotEmbedded>,
    Option<hades_core::chunking::windows::WindowPlan>,
)> {
    let Some(client) = embedder.filter(|_| !chunks.is_empty()) else {
        let parents = chunks.iter().map(|c| c.chunk_index).collect();
        return Ok((chunks, parents, Vec::new(), None, None));
    };
    let policy = embedding_window.context("missing resolved embedding window")?;
    match hades_core::chunking::prechunk::embed_chunks(
        client,
        source,
        chunks,
        policy,
        "code",
        Some(config.embedding.batch.size),
        late,
    )
    .await
    {
        Ok((chunks, parents, r, plan)) => {
            let summary = plan.as_ref().map(|p| p.summary()).unwrap_or(Value::Null);
            let rows = chunks.iter().zip(&r.embeddings).map(|(c, vector)| {
                let ckey = keys::chunk_key(fkey, c.chunk_index);
                let mut row = json!({"_key": keys::embedding_key(&ckey), "chunk_key": ckey,
                    "file_key": fkey, "chunk_index": c.chunk_index, "embedding": vector,
                    "model": r.model, "model_hash": keys::model_hash(&r.model), "dimension": r.dimension,
                    "window_tokens": policy.tokens});
                let index = row["chunk_index"].as_u64().expect("mapped chunk index") as usize;
                row["parent_chunk_index"] = json!(parents[index]);
                row["embedding_window"] = plan.as_ref().map(|p| p.chunk_provenance(index, &summary)).unwrap_or(Value::Null);
                row
            }).collect();
            Ok((chunks, parents, rows, None, plan))
        }
        Err(e) => Ok((
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Some(NotEmbedded {
                message: e.to_string(),
                fault: Fault::of(&e),
            }),
            None,
        )),
    }
}

// ── Collection setup ────────────────────────────────────────────────────

/// Ensure all codebase collections, named graph, and indices exist.
///
/// Creation order (per ontology spec §7.1):
/// 1. Document collections (files, chunks, embeddings, symbols)
/// 2. Edge collections (defines, calls, implements, imports)
/// 3. Named graph `codebase_graph` via Gharial API
/// 4. Persistent indices on document collections
async fn ensure_collections(db: &ArangoPool) -> Result<()> {
    // Step 1–2: Create collections.
    let existing = crud::list_collections(db, false)
        .await
        .context("failed to list collections")?;
    let existing_names: Vec<&str> = existing.iter().map(|c| c.name.as_str()).collect();

    for (name, col_type) in CODEBASE.all_collections() {
        if !existing_names.contains(&name) {
            info!(collection = name, col_type, "creating collection");
            crud::create_collection(db, name, Some(col_type))
                .await
                .with_context(|| format!("failed to create collection: {name}"))?;
        }
    }

    // Step 3: Create named graph (idempotent — 409 means it already exists).
    ensure_named_graph(db).await?;

    // Step 4: Ensure persistent indices.
    ensure_indices(db).await?;

    Ok(())
}

/// The named graph name.
const CODEBASE_GRAPH: &str = "codebase_graph";

/// Create the `codebase_graph` named graph via the Gharial API.
///
/// The named graph enforces `_from`/`_to` vertex constraints at insert
/// time — an edge with `_from` pointing to the wrong collection is
/// rejected by ArangoDB rather than silently corrupting the graph.
async fn ensure_named_graph(db: &ArangoPool) -> Result<()> {
    let body = json!({
        "name": CODEBASE_GRAPH,
        "edgeDefinitions": [
            {
                "collection": CODEBASE.defines_edges,
                "from": [CODEBASE.files],
                "to": [CODEBASE.symbols],
            },
            {
                "collection": CODEBASE.calls_edges,
                "from": [CODEBASE.symbols],
                "to": [CODEBASE.symbols],
            },
            {
                "collection": CODEBASE.implements_edges,
                "from": [CODEBASE.symbols],
                "to": [CODEBASE.symbols],
            },
            {
                "collection": CODEBASE.imports_edges,
                "from": [CODEBASE.files],
                "to": [CODEBASE.files, CODEBASE.symbols],
            },
        ],
        "orphanCollections": [CODEBASE.chunks, CODEBASE.embeddings],
    });

    match db.writer().post("gharial", &body).await {
        Ok(_) => {
            info!(graph = CODEBASE_GRAPH, "created named graph");
        }
        Err(e) if e.kind() == ArangoErrorKind::Conflict => {
            debug!(graph = CODEBASE_GRAPH, "named graph already exists");
        }
        Err(e) if !named_graph_failure_is_fatal(&e) => {
            // Non-fatal: edge collections work for AQL traversals without
            // a named graph wrapper. Forbidden/NotFound typically mean the
            // Metis proxy or RBAC blocks the gharial management endpoint;
            // Unavailable means the endpoint is temporarily down.
            warn!(
                graph = CODEBASE_GRAPH,
                error = %e,
                kind = ?e.kind(),
                "failed to create named graph (non-fatal — edges still work)"
            );
        }
        Err(e) => {
            return Err(anyhow::anyhow!(e).context("failed to create named graph"));
        }
    }
    Ok(())
}

/// Whether a failed gharial create must stop the ingest.
///
/// Forbidden, not-found and unavailable are tolerated: edge collections work
/// for AQL traversals without the named graph wrapper, and a proxy that has
/// not learned the gharial route (a rolling upgrade) refuses it. The exception
/// is a pinned client's `EndpointUnavailable` (s12b): the proxy socket is
/// missing, refusing, or cannot reach ArangoDB, which makes every later write
/// of this ingest fail too, and swallowing it here would bury the
/// `DATABASE_UNAVAILABLE` code the caller needs. It used to arrive as
/// `Http{502}`, which was fatal; this keeps it so.
fn named_graph_failure_is_fatal(e: &hades_core::db::ArangoError) -> bool {
    if matches!(e, hades_core::db::ArangoError::EndpointUnavailable { .. }) {
        return true;
    }
    !matches!(
        e.kind(),
        ArangoErrorKind::Conflict
            | ArangoErrorKind::Forbidden
            | ArangoErrorKind::NotFound
            | ArangoErrorKind::Unavailable
    )
}

/// Ensure persistent indices exist on codebase document collections.
///
/// ArangoDB's `ensureIndex` is idempotent — if an index with the same
/// fields and type already exists, it returns the existing index.
async fn ensure_indices(db: &ArangoPool) -> Result<()> {
    let indices: &[(&str, &[&str])] = &[
        (CODEBASE.chunks, &["file_key"]),
        (CODEBASE.chunks, &["symbols[*]"]),
        (CODEBASE.embeddings, &["file_key"]),
        (CODEBASE.embeddings, &["chunk_key"]),
        (CODEBASE.symbols, &["file_key"]),
        (CODEBASE.symbols, &["kind"]),
    ];

    for (collection, fields) in indices {
        let path = format!("index?collection={collection}");
        let body = json!({
            "type": "persistent",
            "fields": fields,
        });
        db.writer()
            .post(&path, &body)
            .await
            .with_context(|| format!("failed to ensure index on {collection} {fields:?}"))?;
    }

    debug!("ensured {} persistent indices", indices.len());
    Ok(())
}

// ── File discovery ──────────────────────────────────────────────────────

/// Discover source files to ingest from a path.
///
/// If `path` is a file, returns just that file (if it matches the language
/// filter). If a directory, walks recursively, skipping common non-source
/// directories.
/// Normalize an `--unparsed-ext` allowlist: trim, strip a leading dot, lowercase.
///
/// Shared with `codebase drift` so the same flag value always produces the same
/// discovery set. This is not cosmetic: `discover_files` matches a file's
/// lowercased, dot-less extension against this set, so an entry of `.md` or
/// ` md ` silently matches nothing. If drift normalized differently from ingest,
/// files ingest *did* pick up would be absent from drift's disk set, get reported
/// as `stale`, and — piped into `codebase retire` — have their live nodes
/// deleted. Parity here has to be structural, not conventional.
pub(crate) fn normalize_unparsed_ext(unparsed_ext: &[String]) -> std::collections::HashSet<String> {
    unparsed_ext
        .iter()
        .map(|e| e.trim().trim_start_matches('.').to_lowercase())
        .filter(|e| !e.is_empty())
        .collect()
}

/// Parse a `--language` override, accepting the word forms as well as extensions.
///
/// Shared with `codebase drift` for the same reason as
/// [`normalize_unparsed_ext`]: drift documents that its flags must match the
/// ingest invocation, so it has to accept exactly what ingest accepts. Parsing
/// via `Language::from_extension` alone would reject `rust`, `python`, `golang`,
/// and `cuda` — all of which ingest takes.
pub(crate) fn parse_language_arg(language: Option<&str>) -> Result<Option<Language>> {
    let Some(l) = language else { return Ok(None) };
    let lang = match l.to_lowercase().as_str() {
        "python" | "py" => Language::Python,
        "rust" | "rs" => Language::Rust,
        "c" | "cpp" | "c++" | "cuda" | "cu" => Language::Cpp,
        "go" | "golang" => Language::Go,
        other => {
            bail!("unsupported language: {other}. Supported: python, rust, go, c/c++/cuda")
        }
    };
    Ok(Some(lang))
}

/// Field on a `codebase_files` node naming the ingest root it was built from.
///
/// Read by `codebase drift` to scope its graph query. The root is also part of
/// the file identity, so distinct trees retain independent documents (#13).
pub(crate) const INGEST_ROOT_FIELD: &str = "ingest_root";

/// The base directory that ingest strips to form a file node's `rel_path`.
///
/// A file node's `_key` is `keys::scoped_file_key(namespace, rel_path)` where `rel_path` is the
/// path relative to this base — so anything comparing graph keys against the
/// working tree (e.g. `codebase drift`) MUST derive keys through this same
/// function, or every key mismatches and the comparison is meaningless.
/// Resolve the ingest root: it must exist, and it is canonicalized.
///
/// Canonical because everything downstream mixes two derivations of the same
/// tree. [`ingest_base_path`] canonicalizes the base, while `discover_files`
/// returned paths exactly as the operator typed them, so a relative argument
/// left the two in different spaces. [`rel_path_for`] then stripped an absolute
/// base off a relative path, failed, and fell back to the whole path as given.
///
/// Measured on `crates/hades-proto`, three files: an absolute argument keyed
/// them `build_rs`, `src_lib_rs`, `tests_proto_types_rs`, and a relative
/// argument keyed the same three files
/// `crates_hades-proto_build_rs` and so on. Six file nodes for three files,
/// each with its own chunks, symbols and embeddings, and both sets stamped with
/// the same `ingest_root`, so `codebase drift` could not tell them apart.
///
/// The rust-analyzer phase broke from the other end of the same cause. Its
/// `rust_abs_paths` were relative, so the crate-root walk in
/// `find_workspace_root` popped to an empty path (`Cargo.toml` existing in the
/// process cwd), and spawning a session with an empty working directory failed
/// with ENOENT. Every call and implements edge in the run was lost, which #164's
/// guard then correctly refused to accept silently.
pub(crate) fn resolve_ingest_root(path: &Path) -> Result<PathBuf> {
    if !path.exists() {
        bail!("path not found: {}", path.display());
    }
    path.canonicalize()
        .with_context(|| format!("failed to resolve ingest path: {}", path.display()))
}

pub(crate) fn ingest_base_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.parent()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
    }
}

/// The `rel_path` a file node records: the path relative to the ingest base.
///
/// Single home for this derivation. The ingest loop and `codebase drift` both
/// call it, so drift cannot silently disagree with ingest about which file a key
/// refers to.
pub(crate) fn rel_path_for(base: &Path, file_path: &Path) -> String {
    file_path
        .strip_prefix(base)
        .unwrap_or(file_path)
        .to_string_lossy()
        .to_string()
}

/// Compute the graph `_key` for a discovered file, relative to `base`.
pub(crate) fn file_key_for(base: &Path, file_path: &Path) -> String {
    keys::scoped_file_key(&base.to_string_lossy(), &rel_path_for(base, file_path))
}

/// Fail closed before replacing any legacy or conflicting file graph.
async fn preflight_file_identities(
    db: &ArangoPool,
    namespace: &str,
    base: &Path,
    files: &[PathBuf],
) -> Result<()> {
    let legacy = hades_core::db::query::query(
        db,
        "FOR f IN @@files FILTER f.file_key_version != 2 LIMIT 1 RETURN f._key",
        Some(&json!({"@files": CODEBASE.files})),
        Some(1),
        false,
        ExecutionTarget::Reader,
    )
    .await?;
    if !legacy.results.is_empty() {
        bail!(
            "legacy code-file identities require explicit migration; ingest into an isolated new database and follow docs/code-file-identities.md; existing data was not purged"
        );
    }
    let mut identities = HashMap::new();
    for file in files {
        file.to_str()
            .context("source paths must be valid UTF-8; refusing lossy identity conversion")?;
        let relative = rel_path_for(base, file);
        let key = keys::scoped_file_key(namespace, &relative);
        if let Some(previous) = identities.insert(key.clone(), relative.clone())
            && previous != relative
        {
            bail!("file identity conflict between {previous} and {relative}; no files were purged");
        }
    }
    let entries: Vec<_> = identities
        .into_iter()
        .map(|(key, path)| json!({"key":key,"path":path}))
        .collect();
    for batch in entries.chunks(500) {
        let rows = hades_core::db::query::query(db,
            "FOR item IN @items LET f = DOCUMENT(@@files, item.key) RETURN f == null OR (f.file_key_version == 2 AND f.path == item.path AND f.ingest_root == @root)",
            Some(&json!({"@files":CODEBASE.files,"items":batch,"root":namespace})), Some(500), false, ExecutionTarget::Reader).await?;
        if rows.results.len() != batch.len()
            || rows.results.iter().any(|row| row.as_bool() != Some(true))
        {
            bail!("file identity conflict in ingest batch; refusing to purge existing data");
        }
    }
    Ok(())
}

async fn verify_file_identity(
    db: &ArangoPool,
    namespace: &str,
    relative: &str,
    key: &str,
) -> Result<()> {
    let rows = hades_core::db::query::query(db,
        "LET f = DOCUMENT(@@files, @key) RETURN f == null OR (f.file_key_version == 2 AND f.path == @path AND f.ingest_root == @root)",
        Some(&json!({"@files": CODEBASE.files, "key": key, "path": relative, "root": namespace})),
        Some(1), false, ExecutionTarget::Reader).await?;
    if rows.results.first().and_then(Value::as_bool) != Some(true) {
        bail!(
            "file identity conflict for {relative}; stored root/path/version do not match; refusing to purge existing data"
        );
    }
    Ok(())
}

/// The outcome of a discovery walk: what will be ingested, and what will not.
pub(crate) struct Discovery {
    pub files: Vec<PathBuf>,
    pub unhandled: Vec<UnhandledFile>,
}

pub(crate) fn discover_files(
    path: &Path,
    lang_override: Option<Language>,
    unparsed_set: &std::collections::HashSet<String>,
) -> Result<Vec<PathBuf>> {
    Ok(discover_files_detailed(path, lang_override, unparsed_set)?.files)
}

/// Walk the tree, returning both the files ingest will process and the ones it
/// will not, each with a reason.
pub(crate) fn discover_files_detailed(
    path: &Path,
    lang_override: Option<Language>,
    unparsed_set: &std::collections::HashSet<String>,
) -> Result<Discovery> {
    // Whether a path's (lowercased) extension is in the unparsed allowlist.
    let ext_allowed = |p: &Path| {
        p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| unparsed_set.contains(&e.to_lowercase()))
    };

    if path.is_file() {
        let path_str = path.to_string_lossy();
        if lang_override.is_some()
            || Language::from_path(&path_str).is_some()
            || ext_allowed(path)
            || shebang_of(path).is_some()
        {
            return Ok(Discovery {
                files: vec![path.to_path_buf()],
                unhandled: Vec::new(),
            });
        }
        bail!(
            "unsupported file type: {}. Use --language or --unparsed-ext to override.",
            path.display()
        );
    }

    let mut files = Vec::new();
    let mut unhandled = Vec::new();
    let walker = WalkBuilder::new(path)
        .follow_links(false)
        .add_custom_ignore_filename(".hadesignore")
        .filter_entry(|entry| {
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
                && let Some(name) = entry.file_name().to_str()
            {
                return !SKIP_DIRS.contains(&name);
            }
            true
        })
        .build();

    for entry in walker {
        let entry = entry.context("error walking directory")?;
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let entry_path = entry.path();
        let path_str = entry_path.to_string_lossy();
        let has_ext = entry_path.extension().is_some();

        let (include, reason) = if Language::from_path(&path_str).is_some() {
            // File has a recognized source extension — always include.
            (true, "")
        } else if ext_allowed(entry_path) {
            // Extension is in the unparsed allowlist (e.g. cu,cuh) — include
            // for the parser-free embedding fallback (#121).
            (true, "")
        } else if lang_override.is_some() && !has_ext {
            // Language override active: include extensionless files only
            // (skip .md, .json, images, etc.).
            (true, "")
        } else if !has_ext && shebang_of(entry_path).is_some() {
            // Extensionless script identified by its shebang. `--unparsed-ext`
            // is extension-keyed and so can never name these (#183); without
            // this branch they are invisible to both ingest and drift.
            (true, "")
        } else if has_ext {
            (false, "no handler for extension")
        } else {
            (false, "no extension and no shebang")
        };

        if include {
            files.push(entry_path.to_path_buf());
        } else {
            unhandled.push(UnhandledFile {
                path: path_str.to_string(),
                reason,
            });
        }
    }

    files.sort();
    unhandled.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(Discovery { files, unhandled })
}

// ── Per-file ingest ─────────────────────────────────────────────────────

/// Ingest a single source file: analyze → chunk → embed → store.
#[allow(clippy::too_many_arguments)]
async fn ingest_file(
    db: &ArangoPool,
    embedder: Option<&EmbeddingClient>,
    config: &HadesConfig,
    file_path: &Path,
    rel_path: &str,
    lang_override: Option<Language>,
    imports: &mut ImportContext,
    compile_commands: Option<&Path>,
    force: bool,
    allow_analysis_downgrade: bool,
    gopls_scheduled: bool,
    embedding_window: Option<PrechunkWindow>,
    namespace: &str,
    source_git: &Option<hades_core::source_git::SourceGit>,
    role: Role<'_>,
) -> Result<FileResult> {
    // Read source.
    let fkey = keys::scoped_file_key(namespace, rel_path);
    let expected_revision = super::codebase_persist::revision(db.writer(), &fkey).await?;
    let source = std::fs::read_to_string(file_path)
        .with_context(|| format!("failed to read {}", file_path.display()))?;

    if let Some(expected) = imports.prepared_sources.get(rel_path)
        && *expected != code::compute_content_hash(&source)
    {
        anyhow::bail!("source changed since semantic preparation for {rel_path}; retry ingestion");
    }

    // Detect language.
    let lang = lang_override
        .or_else(|| Language::from_path(rel_path))
        .ok_or_else(|| anyhow::anyhow!("cannot detect language for {rel_path}"))?;

    let reenriched_this_run = reenrichment_hatch(file_path, rel_path, gopls_scheduled);

    // Analyze.
    // Pass the absolute path to the analyzer so libclang resolves C/C++ includes
    // consistently regardless of cwd. Keys and logging still use rel_path.
    let options = AnalysisOptions {
        compilation_database: compile_commands.map(Path::to_path_buf),
        text_only: !matches!(role, Role::Tree),
    };
    // An error text can repeat the path, and it goes into the row. So a home read
    // gives the place in the project, and not the folder of the tree (g13).
    let name = match role {
        Role::Tree => file_path.to_string_lossy(),
        Role::Home(_) | Role::Context => rel_path.into(),
    };
    let mut analysis = match code::analyze_with_fallback(&source, lang, &name, &options) {
        AnalyzerOutcome::Success(analysis) => analysis,
        // It has no symbols, so there is nothing to link to.
        AnalyzerOutcome::Failed { .. } if matches!(role, Role::Context) => {
            return Ok(left_out(rel_path));
        }
        AnalyzerOutcome::Failed { analyzer, reason } => {
            warn!(
                path = rel_path,
                analyzer,
                reason,
                "semantic and structural analysis unavailable; using raw text fallback"
            );
            let result = ingest_unparsed_file(
                db,
                embedder,
                config,
                embedding_window,
                file_path,
                rel_path,
                Some(lang.name()),
                &reason,
                force,
                allow_analysis_downgrade,
                namespace,
                source_git,
                role,
            )
            .await?;
            if result.skipped == Some(true) && result.num_symbols.is_none() {
                collect_preserved_targets(
                    db,
                    &fkey,
                    expected_revision.as_deref(),
                    rel_path,
                    Some(lang),
                    imports,
                )
                .await?;
            }
            return Ok(result);
        }
    };
    info!(
        path = rel_path,
        analyzer = analysis.analyzer,
        analysis_tier = %analysis.analysis_tier,
        fallback_reason = analysis.fallback_reason.as_deref(),
        "selected code analyzer"
    );

    // Check for incremental skip via content_hash.
    //
    // **Not `symbol_hash`, which is name-only and cannot see a comment edit.**
    // That was the gate until #7: `5c84d44` in one corpus changed two files in
    // doc comments alone, touching no symbol-declaring line, so the names hashed
    // identically, both files were reported `skipped`, and their stored chunks
    // kept text the corpus had retired -- served by `db_query` as current while
    // the symbol half, which rust-analyzer re-reads every run, moved on. The two
    // halves of one file disagreed and only one of them is what search reads.
    //
    // The two hashes are not independent, so this is a replacement and not an
    // addition: a byte-identical file has identical symbols, so `content_hash`
    // unchanged implies `symbol_hash` unchanged. It is the strictly stronger
    // predicate, and the weaker one was letting real changes through.
    //
    // Nor can the decision be split per artifact -- chunks on content, symbols
    // on names. `symbol_key` hashes the line number, so a comment that adds
    // eight lines moves every later symbol's key, and chunk documents reference
    // those keys in `overlapping_symbols`. Refreshing chunks while leaving
    // symbols would point fresh chunks at keys that no longer exist. Within one
    // file the two move together or not at all.
    //
    // `symbol_hash` keeps its real job, which is cross-file: whether a file's
    // *dependents* need their import and call edges re-resolved. See the
    // `dangling_inbound` warning in the caller, which is about exactly that.
    //
    // Only skip if the content is unchanged AND embeddings aren't needed (either
    // already present or no embedder available to backfill). `--force` bypasses
    // this entirely, re-ingesting in place (#145) — the per-file purge below
    // touches only this file's own symbols and outbound edges, so inbound
    // authored bridge edges are preserved (unlike a cascading `db purge`).
    verify_file_identity(db, namespace, rel_path, &fkey).await?;
    if preserve_higher_fidelity(
        db,
        &fkey,
        analysis.analysis_tier,
        allow_analysis_downgrade,
        reenriched_this_run,
    )
    .await?
    {
        collect_preserved_targets(
            db,
            &fkey,
            expected_revision.as_deref(),
            rel_path,
            Some(lang),
            imports,
        )
        .await?;
        warn!(
            path = rel_path,
            incoming_tier = %analysis.analysis_tier,
            "preserving higher-fidelity stored analysis"
        );
        return Ok(FileResult {
            path: rel_path.to_string(),
            success: true,
            language: Some(lang.name().to_string()),
            num_symbols: None,
            num_chunks: None,
            num_embeddings: None,
            embedding_error: None,
            fault: None,
            skipped: Some(true),
            error: Some("higher-fidelity stored analysis preserved".to_string()),
            duration_ms: 0,
        });
    }
    let content_hash = hades_core::code::compute_content_hash(&source);
    let context = matches!(role, Role::Context);
    let unchanged = (context || !force)
        && check_unchanged(db, &fkey, &content_hash, embedder.is_some()).await? == Some(true);
    if context && !unchanged {
        return Ok(left_out(rel_path));
    }
    if unchanged {
        // Skipping persistence must not remove a target from relationship
        // resolution. Retain the revision observed before analysis so a
        // concurrent replacement causes the later relationship stage to fail.
        let observed = expected_revision
            .clone()
            .context("file appeared during analysis; retry ingestion")?;
        let num_symbols = analysis.symbols.len();
        imports.committed_revisions.insert(fkey.clone(), observed);
        collect_relationship_symbols(imports, &fkey, rel_path, lang, &mut analysis);
        debug!(
            path = rel_path,
            "unchanged (same content_hash, embeddings present), skipping"
        );
        return Ok(FileResult {
            path: rel_path.to_string(),
            success: true,
            language: Some(lang.name().to_string()),
            num_symbols: Some(num_symbols),
            num_chunks: None,
            num_embeddings: None,
            embedding_error: None,
            fault: None,
            skipped: Some(true),
            error: None,
            duration_ms: 0,
        });
    }

    // Snapshot prior identities before preparing a replacement. Purging happens
    // only inside the later atomic store, after analysis/embedding succeeds.
    // Symbol/edge inserts are overwrite-by-key only, so without this a renamed
    // or deleted symbol would leave an orphaned row that later inflates
    // `symbol_count` and dangles in the graph (#126). We only reach here when
    // the file actually changed (the unchanged-skip returned above), so an
    // unchanged file — which has no orphans — is never needlessly purged.
    // RA enrichment runs afterward and *augments* the freshly-written syn set.
    // Read the symbols about to be destroyed, so the rewrite can be paired with
    // its predecessor (#9). After the purge a key cannot be reversed into a
    // name, so this is the only moment both sides are knowable.
    let previous_symbols = existing_symbol_identities(db, &fkey).await?;

    // Chunk with AST-aligned chunking.
    let chunker = AstChunking::new(analysis.top_level_defs.clone());
    let (chunks, parents, embedding_docs, embedding_error, window_plan) = prepare_embeddings(
        embedder,
        config,
        &source,
        chunker.chunk(&source),
        embedding_window,
        &fkey,
        !*LATE_CHUNKING_DISABLED,
    )
    .await?;

    // Build file document (embedding_count populated after embed step below).
    let num_sym = analysis.symbols.len();
    let num_chk = chunks.len();

    // Build line→byte offset table for symbol-chunk interval intersection.
    let line_offsets = build_line_offsets(&source);

    // Build chunk documents with symbol context.
    let chunk_docs: Vec<Value> = chunks
        .iter()
        .map(|c| {
            // Find symbols whose span overlaps this chunk (interval intersection).
            let overlapping_symbols: Vec<String> = analysis
                .symbols
                .iter()
                .filter(|s| s.kind.is_primitive())
                .filter_map(|s| {
                    let sym_start = line_offsets
                        .get(s.start_line.saturating_sub(1))
                        .copied()
                        .unwrap_or(0);
                    let sym_end = line_offsets
                        .get(s.end_line)
                        .copied()
                        .unwrap_or(source.len());
                    if c.start_char < sym_end && sym_start < c.end_char {
                        Some(keys::symbol_key(&fkey, &s.qualified_name(), s.start_line))
                    } else {
                        None
                    }
                })
                .collect();

            let ckey = keys::chunk_key(&fkey, c.chunk_index);
            json!({
                "_key": ckey,
                "file_key": fkey,
                "chunk_index": c.chunk_index,
                "parent_chunk_index": parents[c.chunk_index],
                "total_chunks": c.total_chunks,
                "text": c.text,
                "start_char": c.start_char,
                "end_char": c.end_char,
                "symbols": overlapping_symbols,
                "analysis_tier": analysis.analysis_tier.as_str(),
                "analyzer": analysis.analyzer,
            })
        })
        .collect();

    // Build symbol documents (primitives only — imports and impl blocks are not vertices).
    let mut symbol_docs: Vec<Value> = analysis
        .symbols
        .iter()
        .filter(|s| s.kind.is_primitive())
        .map(|s| {
            let qname = s.qualified_name();
            let skey = keys::symbol_key(&fkey, &qname, s.start_line);
            json!({
                "_key": skey,
                "file_key": fkey,
                "file_path": rel_path,
                "name": s.name,
                "qualified_name": qname,
                "kind": s.kind.universal_kind().unwrap(),
                "lang_kind": s.kind.lang_kind(),
                "start_line": s.start_line,
                "end_line": s.end_line,
                "metadata": s.metadata,
                "analysis_tier": analysis.analysis_tier.as_str(),
                "analyzer": analysis.analyzer,
            })
        })
        .collect();

    // Keep source-derived LSP identities present even when their own requests fail.
    // This also lets moved semantic edge sources be paired before the atomic purge.
    if let Some(prepared) = imports.prepared_symbols.get(rel_path) {
        for doc in prepared {
            if !symbol_docs
                .iter()
                .any(|existing| existing["_key"] == doc["_key"])
            {
                symbol_docs.push(doc.clone());
            }
        }
    }
    // Defines belongs to the refreshed content, including analyzer-only symbols
    // prepared before this write. A later skipped enrichment store cannot omit it.
    let define_edges: Vec<Value> = symbol_docs
        .iter()
        .map(|symbol| {
            let skey = symbol["_key"].as_str().expect("prepared symbol key");
            json!({"_key":keys::edge_key(&fkey,"defines",skey),
            "_from":format!("{}/{}",CODEBASE.files,fkey),
            "_to":format!("{}/{}",CODEBASE.symbols,skey),
            "file_path":rel_path,"symbol_name":symbol["name"],
            "analysis_tier":symbol["analysis_tier"],"analyzer":symbol["analyzer"],
            "resolution":if symbol["analysis_tier"] == "semantic" {"semantic"} else {"syntactic"}})
        })
        .collect();

    if let Some(error) = &embedding_error {
        return Ok(FileResult {
            path: rel_path.to_owned(),
            success: false,
            language: Some(lang.name().to_owned()),
            num_symbols: None,
            num_chunks: None,
            num_embeddings: None,
            embedding_error: Some(error.message.clone()),
            fault: Some(error.fault),
            skipped: Some(false),
            error: Some("embedding preparation failed; committed file graph retained".into()),
            duration_ms: 0,
        });
    }
    let num_embeddings_written = embedding_docs.len();

    // Build file document (after embedding so we can record embedding_count).
    // symbol_count reflects primitives only (no imports, no impl blocks), and is
    // counted from the DEDUPLICATED stored set (distinct `_key`) rather than the
    // pre-dedup primitive list — the upsert collapses any same-keyed symbols, so
    // counting the input would over-report and break `symbol_count_consistency`
    // (#113). With qualified-name keying collisions should not occur, but this
    // keeps the denorm honest regardless.
    // Pair the old keys with the new ones, for symbols that moved without being
    // renamed. Recorded on the shared context and applied after every file has
    // been written, because a dependent may itself be rewritten later in the run.
    let symbol_key_remap = pair_moved_symbol_keys(&previous_symbols, &symbol_docs);

    let primitive_count = symbol_docs
        .iter()
        .filter_map(|d| d["_key"].as_str())
        .collect::<std::collections::HashSet<_>>()
        .len();
    let mut file_doc = file_document(FileRow {
        key: &fkey,
        namespace,
        source_git,
        path: rel_path,
        language: lang.name(),
        content_hash: &content_hash,
        symbol_hash: &analysis.symbol_hash,
        metrics: Some(&analysis.metrics),
        symbol_count: primitive_count,
        relationships_pending: true,
        chunk_count: num_chk,
        embedding_count: num_embeddings_written,
        total_lines: analysis.metrics.total_lines,
        tier: analysis.analysis_tier,
        analyzer: &analysis.analyzer,
        fallback_reason: analysis.fallback_reason.as_deref(),
        role,
    });

    file_doc["embedding_window_plan"] = json!(window_plan);
    let remapped_symbols = symbol_key_remap.len();
    let stored = super::codebase_persist::Replacement {
        key: fkey.clone(),
        expected_revision,
        chunks: chunk_docs,
        symbols: symbol_docs,
        embeddings: embedding_docs,
        defines: define_edges,
        file: file_doc,
        purge_symbols: true,
        merge_file: false,
        symbol_remap: symbol_key_remap,
    }
    .store(db)
    .await
    .context("failed to atomically replace file graph")?;
    imports.repointed_edges += stored.moved_edges;
    imports
        .committed_revisions
        .insert(fkey.clone(), stored.revision);
    imports.remapped_symbols += remapped_symbols;

    collect_relationship_symbols(imports, &fkey, rel_path, lang, &mut analysis);

    info!(
        path = rel_path,
        language = lang.name(),
        symbols = num_sym,
        chunks = num_chk,
        embeddings = num_embeddings_written,
        "ingested"
    );

    Ok(FileResult {
        path: rel_path.to_string(),
        success: true,
        language: Some(lang.name().to_string()),
        num_symbols: Some(num_sym),
        num_chunks: Some(num_chk),
        num_embeddings: Some(num_embeddings_written),
        embedding_error: None,
        fault: None,
        skipped: None,
        error: None,
        duration_ms: 0,
    })
}

/// One common file schema across analyzers; parser metrics remain optional (#172).
struct FileRow<'a> {
    source_git: &'a Option<hades_core::source_git::SourceGit>,
    key: &'a str,
    namespace: &'a str,
    path: &'a str,
    language: &'a str,
    content_hash: &'a str,
    symbol_hash: &'a str,
    metrics: Option<&'a hades_core::code::CodeMetrics>,
    symbol_count: usize,
    relationships_pending: bool,
    chunk_count: usize,
    embedding_count: usize,
    total_lines: usize,
    tier: AnalysisTier,
    analyzer: &'a str,
    fallback_reason: Option<&'a str>,
    role: Role<'a>,
}

fn file_document(row: FileRow<'_>) -> Value {
    let mut document = json!({
        "_key": row.key,
        "file_key_version": 2,
        "ingest_root": row.namespace,
        "source_git": row.source_git,
        "path": row.path,
        "rel_path": row.path,
        "kind": "file",
        "language": row.language,
        "symbol_hash": row.symbol_hash,
        // Full-source hash remains the incremental/drift digest, independent
        // of the name-only symbol hash used by dependency resolution (#172).
        "content_hash": row.content_hash,
        "symbol_count": row.symbol_count,
        "relationships_pending": row.relationships_pending,
        "chunk_count": row.chunk_count,
        "embedding_count": row.embedding_count,
        "total_lines": row.total_lines,
        "status": "PROCESSED",
        "analysis_tier": row.tier.as_str(),
        "analyzer": row.analyzer,
        "fallback_reason": row.fallback_reason,
        "ingested_at": chrono::Utc::now().to_rfc3339(),
    });
    if let Some(metrics) = row.metrics {
        document["metrics"] = json!(metrics);
    }
    if let Role::Home(file) = row.role {
        document["home_file"] = json!(file);
    }
    document
}

/// Retain durable targets when incoming analysis is deliberately not applied.
/// Stored call metadata is excluded: this path must not rewrite outgoing edges.
async fn collect_preserved_targets(
    db: &ArangoPool,
    key: &str,
    expected_revision: Option<&str>,
    rel_path: &str,
    lang: Option<Language>,
    imports: &mut ImportContext,
) -> Result<()> {
    let client = db.writer().clone().with_response_limit(32 * 1024 * 1024)?;
    let response = client.post("cursor", &json!({
        "query":"RETURN { file: DOCUMENT(@@files, @key), symbols: (FOR s IN @@symbols FILTER s.file_key == @key RETURN s) }",
        "bindVars":{"@files":CODEBASE.files,"@symbols":CODEBASE.symbols,"key":key},
        "batchSize":1,"ttl":30,"memoryLimit":33554432,
        "options":{"maxRuntime":30,"failOnWarning":true}
    })).await?;
    let rows = hades_core::db::query::completed_rows(&response)
        .context("invalid preserved target snapshot")?;
    anyhow::ensure!(rows.len() == 1, "incomplete preserved target snapshot");
    let row = &rows[0];
    let revision = row["file"]["_rev"]
        .as_str()
        .context("preserved file has no revision")?;
    anyhow::ensure!(
        Some(revision) == expected_revision,
        "preserved file changed during analysis; retry ingestion"
    );
    let lang = match lang {
        Some(language) => language,
        None => match row["file"]["language"]
            .as_str()
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "python" => Language::Python,
            "rust" => Language::Rust,
            "c++" | "cpp" | "c" | "cuda" => Language::Cpp,
            "go" => Language::Go,
            _ => bail!("preserved file has no supported stored language"),
        },
    };
    let mut symbols = Vec::new();
    for document in row["symbols"]
        .as_array()
        .context("invalid preserved symbols")?
    {
        let name = document["name"]
            .as_str()
            .context("preserved symbol has no name")?;
        let qualified = document["qualified_name"]
            .as_str()
            .context("preserved symbol has no qualified name")?;
        let start_line = usize::try_from(
            document["start_line"]
                .as_u64()
                .context("invalid preserved symbol start line")?,
        )?;
        let end_line = usize::try_from(
            document["end_line"]
                .as_u64()
                .context("invalid preserved symbol end line")?,
        )?;
        anyhow::ensure!(
            start_line > 0 && end_line >= start_line,
            "invalid preserved symbol range"
        );
        anyhow::ensure!(
            document["_key"].as_str()
                == Some(keys::symbol_key(key, qualified, start_line).as_str()),
            "preserved symbol identity does not match its stored definition"
        );
        let kind = match document["kind"].as_str() {
            Some("callable") => SymbolKind::Function,
            Some("type") => SymbolKind::Class,
            Some("value") => SymbolKind::Variable,
            Some("module") => SymbolKind::Module,
            _ => bail!("unsupported preserved symbol primitive"),
        };
        let mut metadata = match &document["metadata"] {
            Value::Object(fields) => fields.clone(),
            Value::Null => serde_json::Map::new(),
            _ => bail!("invalid preserved symbol metadata"),
        };
        metadata.remove("calls");
        metadata.insert("qualified_name".into(), json!(qualified));
        // Some LSP documents store ownership outside the metadata object.
        if let Some(parent) = document["parent_symbol"].as_str() {
            metadata.insert("parent_symbol".into(), json!(parent));
        }
        symbols.push(Symbol {
            name: name.to_owned(),
            kind,
            start_line,
            end_line,
            metadata: Value::Object(metadata),
        });
    }
    imports
        .committed_revisions
        .insert(key.to_owned(), revision.to_owned());
    // Structural callers may resolve to semantic targets. No import statements
    // or call metadata are loaded, so the preserved file contributes no sources.
    imports
        .structural_file_symbols
        .insert(rel_path.to_owned(), symbols.clone());
    match lang {
        Language::Python => {
            imports
                .python_file_symbols
                .insert(rel_path.to_owned(), symbols);
        }
        Language::Rust => {
            imports
                .rust_file_symbols
                .insert(rel_path.to_owned(), symbols);
        }
        Language::Cpp => {
            imports
                .cpp_file_symbols
                .insert(rel_path.to_owned(), symbols);
        }
        Language::Go => {}
        _ => {}
    }
    Ok(())
}

fn collect_relationship_symbols(
    imports: &mut ImportContext,
    fkey: &str,
    rel_path: &str,
    lang: Language,
    analysis: &mut hades_core::code::FileAnalysis,
) {
    // Collect Python import symbols for later edge resolution.
    if lang == Language::Python {
        let py_import_syms: Vec<Symbol> = analysis
            .symbols
            .iter()
            .filter(|s| s.kind == hades_core::code::SymbolKind::Import)
            .cloned()
            .collect();
        if !py_import_syms.is_empty() {
            imports
                .python_imports
                .insert(rel_path.to_string(), py_import_syms);
        }
    }

    // Collect Rust use-paths for later import edge resolution.
    // Symbol transfer into the index is deferred until after all uses of analysis.symbols.
    if lang == Language::Rust {
        let use_paths = rust_imports::collect_use_paths(&analysis.symbols);
        if !use_paths.is_empty() {
            imports.rust_imports.insert(rel_path.to_string(), use_paths);
        }
    }

    // Transfer symbols into relationship indexes.
    if analysis.analysis_tier == AnalysisTier::Structural {
        imports
            .structural_file_symbols
            .insert(rel_path.to_string(), analysis.symbols.clone());
    }
    match lang {
        Language::Rust if uses_semantic_relationship_resolver(lang, analysis.analysis_tier) => {
            imports
                .rust_file_symbols
                .insert(rel_path.to_string(), std::mem::take(&mut analysis.symbols));
        }
        Language::Python if uses_semantic_relationship_resolver(lang, analysis.analysis_tier) => {
            imports
                .python_file_symbols
                .insert(rel_path.to_string(), std::mem::take(&mut analysis.symbols));
        }
        Language::Cpp if uses_semantic_relationship_resolver(lang, analysis.analysis_tier) => {
            imports.cpp_semantic_file_keys.push(fkey.to_string());
            imports
                .cpp_file_symbols
                .insert(rel_path.to_string(), std::mem::take(&mut analysis.symbols));
        }
        Language::Cpp => {}
        Language::Go => {}
        _ => {}
    }
}

fn uses_semantic_relationship_resolver(language: Language, tier: AnalysisTier) -> bool {
    matches!(language, Language::Rust | Language::Python | Language::Cpp)
        && tier == AnalysisTier::Semantic
}

// ── Unparsed-language fallback (#121) ────────────────────────────────────

/// Map an unparsed file extension to a language label for the file node.
fn unparsed_language_label(rel_path: &str) -> &'static str {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase());
    match ext.as_deref() {
        Some("cu") | Some("cuh") => "cuda",
        Some("cpp") | Some("cc") | Some("cxx") | Some("hpp") | Some("hh") | Some("hxx") => "cpp",
        // `.h` is shared by C and C++; labelled "c" as an intentional
        // simplification. The label is for human display / RGCN features only,
        // not parsing, so the ambiguity is harmless here.
        Some("c") | Some("h") => "c",
        Some("go") => "go",
        _ => "other",
    }
}

/// Ingest a file whose language has no parser: size-chunk the raw text, embed
/// the chunks as node features, and attach them to the file node — WITHOUT
/// symbol/edge extraction. The file node is *merged* (existing fields
/// preserved), not overwritten, so a pre-existing node's metadata survives
/// (e.g. an externally-created stub's `note`/`source`). See #121.
#[allow(clippy::too_many_arguments)]
async fn ingest_unparsed_file(
    db: &ArangoPool,
    embedder: Option<&EmbeddingClient>,
    config: &HadesConfig,
    embedding_window: Option<PrechunkWindow>,
    file_path: &Path,
    rel_path: &str,
    language_label: Option<&str>,
    fallback_reason: &str,
    force: bool,
    allow_analysis_downgrade: bool,
    namespace: &str,
    source_git: &Option<hades_core::source_git::SourceGit>,
    role: Role<'_>,
) -> Result<FileResult> {
    let fkey = keys::scoped_file_key(namespace, rel_path);
    let expected_revision = super::codebase_persist::revision(db.writer(), &fkey).await?;
    let source = std::fs::read_to_string(file_path)
        .with_context(|| format!("failed to read {}", file_path.display()))?;
    verify_file_identity(db, namespace, rel_path, &fkey).await?;
    let lang_label = language_label.unwrap_or_else(|| unparsed_language_label(rel_path));

    if preserve_higher_fidelity(
        db,
        &fkey,
        AnalysisTier::Text,
        allow_analysis_downgrade,
        false,
    )
    .await?
    {
        warn!(
            path = rel_path,
            fallback_reason, "raw fallback skipped to preserve higher-fidelity stored analysis"
        );
        return Ok(FileResult {
            path: rel_path.to_string(),
            success: true,
            language: Some(lang_label.to_string()),
            num_symbols: None,
            num_chunks: None,
            num_embeddings: None,
            embedding_error: None,
            fault: None,
            skipped: Some(true),
            error: Some("higher-fidelity stored analysis preserved".to_string()),
            duration_ms: 0,
        });
    }
    let content_hash = code::compute_content_hash(&source);
    if !force && check_unchanged(db, &fkey, &content_hash, embedder.is_some()).await? == Some(true)
    {
        debug!(path = rel_path, "unchanged raw text, skipping");
        return Ok(FileResult {
            path: rel_path.to_string(),
            success: true,
            language: Some(lang_label.to_string()),
            num_symbols: Some(0),
            num_chunks: None,
            num_embeddings: None,
            embedding_error: None,
            fault: None,
            skipped: Some(true),
            error: None,
            duration_ms: 0,
        });
    }

    // Parser-free chunking: empty defs => whole file, split at line boundaries
    // to stay under the max chunk size.
    let chunker = AstChunking::new(Vec::new());
    let (chunks, parents, embedding_docs, embedding_error, window_plan) = prepare_embeddings(
        embedder,
        config,
        &source,
        chunker.chunk(&source),
        embedding_window,
        &fkey,
        false,
    )
    .await?;
    let num_chk = chunks.len();

    // Chunk documents — no symbol overlap (unparsed files have no symbols).
    let chunk_docs: Vec<Value> = chunks
        .iter()
        .map(|c| {
            let ckey = keys::chunk_key(&fkey, c.chunk_index);
            json!({
                "_key": ckey,
                "file_key": fkey,
                "chunk_index": c.chunk_index,
                "parent_chunk_index": parents[c.chunk_index],
                "total_chunks": c.total_chunks,
                "text": c.text,
                "start_char": c.start_char,
                "end_char": c.end_char,
                "symbols": [],
                "analysis_tier": "text",
                "analyzer": "raw-text",
            })
        })
        .collect();

    if let Some(error) = &embedding_error {
        return Ok(FileResult {
            path: rel_path.to_owned(),
            success: false,
            language: Some(lang_label.to_owned()),
            num_symbols: None,
            num_chunks: None,
            num_embeddings: None,
            embedding_error: Some(error.message.clone()),
            fault: Some(error.fault),
            skipped: Some(false),
            error: Some("embedding preparation failed; committed file graph retained".into()),
            duration_ms: 0,
        });
    }
    let num_embeddings_written = embedding_docs.len();

    // Merge the file node — preserve any pre-existing fields, set only ours,
    // create if absent.
    let total_lines = source.lines().count();
    let mut fields = file_document(FileRow {
        key: &fkey,
        namespace,
        source_git,
        path: rel_path,
        language: lang_label,
        // With no parser, both digests are the full-source hash, as before.
        content_hash: &content_hash,
        symbol_hash: &content_hash,
        metrics: None,
        symbol_count: 0,
        relationships_pending: false,
        chunk_count: num_chk,
        embedding_count: num_embeddings_written,
        total_lines,
        tier: AnalysisTier::Text,
        analyzer: "raw-text",
        fallback_reason: Some(fallback_reason),
        role,
    });
    fields["embedding_window_plan"] = json!(window_plan);
    super::codebase_persist::Replacement {
        key: fkey.clone(),
        expected_revision,
        chunks: chunk_docs,
        symbols: Vec::new(),
        embeddings: embedding_docs,
        defines: Vec::new(),
        file: fields,
        purge_symbols: allow_analysis_downgrade,
        merge_file: true,
        symbol_remap: Vec::new(),
    }
    .store(db)
    .await
    .context("failed to atomically replace fallback file graph")?;

    info!(
        path = rel_path,
        language = lang_label,
        chunks = num_chk,
        embeddings = num_embeddings_written,
        "ingested (unparsed)"
    );

    Ok(FileResult {
        path: rel_path.to_string(),
        success: true,
        language: Some(lang_label.to_string()),
        num_symbols: Some(0),
        num_chunks: Some(num_chk),
        num_embeddings: Some(num_embeddings_written),
        embedding_error: None,
        fault: None,
        skipped: None,
        error: None,
        duration_ms: 0,
    })
}

/// Merge-write a `codebase_files` node: PATCH (preserving existing fields) when
/// it exists, otherwise insert. Lets the unparsed fallback attach to a
/// pre-existing file node without clobbering its metadata (#121).
#[cfg(test)]
async fn upsert_merge_file_node(db: &ArangoPool, fkey: &str, fields: Value) -> Result<()> {
    match crud::update_document(db, CODEBASE.files, fkey, &fields).await {
        Ok(_) => Ok(()),
        Err(e) if e.is_not_found() => {
            let mut doc = fields;
            doc["_key"] = json!(fkey);
            crud::insert_documents(db, CODEBASE.files, &[doc], true)
                .await
                .context("failed to insert file document")?;
            Ok(())
        }
        Err(e) => Err(anyhow::Error::new(e).context("failed to merge file document")),
    }
}

// ── Line-offset table ─────────────────────────────────────────────────

/// Build a byte-offset table for each line in `source`.
///
/// `offsets[i]` is the byte position where line `i` starts (0-based line
/// numbering). An extra sentinel entry for `offsets[line_count]` equals
/// `source.len()`, so callers can use `offsets[end_line]` to get the byte
/// position just past the last line of a span without bounds checks.
fn build_line_offsets(source: &str) -> Vec<usize> {
    let mut offsets = vec![0];
    for (i, b) in source.bytes().enumerate() {
        if b == b'\n' {
            offsets.push(i + 1);
        }
    }
    offsets.push(source.len());
    offsets
}

// ── Stale embedding cleanup ────────────────────────────────────────────

/// Remove existing embedding documents for a file.
///
/// Called before (re-)embedding to ensure stale vectors from a previous
/// run don't linger when the embedder is unavailable or fails.
#[cfg(test)]
async fn delete_file_embeddings(db: &ArangoPool, file_key: &str) {
    if let Err(e) = hades_core::db::query::remove_docs_by_fields(
        db,
        CODEBASE.embeddings,
        &["file_key"],
        file_key,
    )
    .await
    {
        debug!(file_key, error = %e, "failed to clean up old embeddings (non-fatal)");
    }
}

/// Delete all chunk documents for a file.
///
/// Called before re-chunking on **both** the parsed and unparsed paths so that a
/// re-ingest which produces fewer chunks leaves no orphaned high-index chunk docs
/// behind (overwrite-by-key only updates the chunks that still exist). The parsed
/// path was missing this call until #159.
#[cfg(test)]
async fn delete_file_chunks(db: &ArangoPool, file_key: &str) {
    if let Err(e) =
        hades_core::db::query::remove_docs_by_fields(db, CODEBASE.chunks, &["file_key"], file_key)
            .await
    {
        debug!(file_key, error = %e, "failed to clean up old chunks (non-fatal)");
    }
}

/// Count inbound edges left dangling by this run's rebuilds. **Read-only.**
///
/// Deliberately reports rather than deletes. An inbound edge belongs to a file
/// this run may not have touched, and it encodes a real relationship: `b.py`
/// imports something from `a.py`. When a rebuild of `a.py` renames the target
/// symbol, deleting that edge destroys the only record that `b.py` depends on
/// `a.py` — and nothing re-derives it, because `b.py` is itself unchanged and
/// every later ingest skips it. The graph would then pass `validate` and `drift`
/// while silently missing a true relation, which is the same class of false
/// green this change set exists to remove. Re-ingesting the dependent (or an
/// explicit `codebase prune-orphans`) is the honest repair, so the count is
/// surfaced in the JSON summary and the operator decides.
///
/// Scoped two ways so the number means something: the target key must carry the
/// `{file_key}__` prefix of a file this run actually rewrote, AND the target
/// must genuinely not resolve — a symbol recreated by enrichment is not counted.
///
/// Note: symbols of files whose key exceeds the 254-byte budget carry a
/// *truncated* file_key prefix and fall outside this filter; `prune-orphans`
/// remains the global backstop.
async fn count_dangling_inbound(db: &ArangoPool, file_keys: &[String]) -> u64 {
    if file_keys.is_empty() {
        return 0;
    }
    let mut dangling = 0u64;
    for edges in [
        CODEBASE.imports_edges,
        CODEBASE.calls_edges,
        CODEBASE.implements_edges,
    ] {
        // Prefix test first: it is a cheap string comparison that eliminates
        // almost every edge, whereas DOCUMENT() is an unindexable per-edge
        // lookup. Ordering it last made this a full scan of all three edge
        // collections on every run.
        let aql = "\
            LET prefixes = (FOR fk IN @keys RETURN CONCAT(@symbols_name, '/', fk, '__')) \
            RETURN LENGTH( \
                FOR e IN @@edges \
                    FILTER LENGTH(FOR p IN prefixes FILTER STARTS_WITH(e._to, p) LIMIT 1 RETURN 1) > 0 \
                      AND DOCUMENT(e._to) == null \
                    RETURN 1)";
        let bind = json!({
            "@edges": edges,
            "symbols_name": CODEBASE.symbols,
            "keys": file_keys,
        });
        match hades_core::db::query::query(
            db,
            aql,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        {
            Ok(rows) => {
                dangling += rows
                    .results
                    .first()
                    .and_then(|v| v.as_u64())
                    .unwrap_or_default();
            }
            Err(e) => {
                warn!(collection = edges, error = %e, "failed to check for dangling inbound edges after re-ingest (non-fatal)");
            }
        }
    }
    dangling
}

/// The symbols a file holds right now, as `(qualified_name, start_line, key)`.
///
/// Read immediately before a purge so the rewrite can be paired with what it
/// replaced (#9). Ordered by line, because the pairing is positional among
/// symbols that share a qualified name.
async fn existing_symbol_identities(
    db: &ArangoPool,
    file_key: &str,
) -> Result<Vec<(String, u64, String)>> {
    let aql = "FOR s IN @@symbols FILTER s.file_key == @key \
               SORT s.start_line, s._key \
               RETURN [s.qualified_name, s.start_line, s._key]";
    let bind = json!({ "@symbols": CODEBASE.symbols, "key": file_key });
    let result =
        hades_core::db::query::query(db, aql, Some(&bind), None, false, ExecutionTarget::Writer)
            .await?;
    result
        .results
        .iter()
        .map(|row| {
            let values = row.as_array().context("invalid prior symbol identity")?;
            Ok((
                values
                    .first()
                    .and_then(Value::as_str)
                    .context("missing prior symbol name")?
                    .to_owned(),
                values
                    .get(1)
                    .and_then(Value::as_u64)
                    .context("missing prior symbol line")?,
                values
                    .get(2)
                    .and_then(Value::as_str)
                    .context("missing prior symbol key")?
                    .to_owned(),
            ))
        })
        .collect()
}

/// Pair each old symbol key with the key that replaced it.
///
/// Matched on `(qualified_name, position among symbols sharing that name)`,
/// which is stable when a file's text moves but its symbol set does not -- the
/// case #9 is about. Names are not unique within a file (618 colliding groups in
/// one real corpus), so the position is what disambiguates, exactly as the line
/// does in the key itself.
///
/// **A name whose count changed is deliberately not paired.** If a file gained
/// or lost one of three `Config::new`s, position no longer identifies the same
/// symbol, and a wrong pairing would silently re-point a dependency at the wrong
/// definition. An unpaired symbol leaves its inbound edges dangling, which is
/// true and visible, and `count_dangling_inbound` still reports it.
fn pair_moved_symbol_keys(
    previous: &[(String, u64, String)],
    written: &[Value],
) -> Vec<(String, String)> {
    if previous.is_empty() {
        return Vec::new();
    }
    let mut now: Vec<(String, u64, String)> = written
        .iter()
        .filter_map(|d| {
            Some((
                d["qualified_name"].as_str()?.to_string(),
                d["start_line"].as_u64().unwrap_or(0),
                d["_key"].as_str()?.to_string(),
            ))
        })
        .collect();
    now.sort_by(|a, b| (a.1, &a.2).cmp(&(b.1, &b.2)));
    // Two symbol documents can collide on one `_key`, which the upsert then
    // collapses -- the same reason `primitive_count` counts the deduplicated
    // set. Counting the pre-dedup docs here would make the after-count exceed
    // what the database holds, trip the count-changed guard, and silently drop a
    // remap that was correct.
    now.dedup_by(|a, b| a.2 == b.2);

    let mut by_name_before: HashMap<&str, Vec<&str>> = HashMap::new();
    for (name, _, key) in previous {
        by_name_before.entry(name.as_str()).or_default().push(key);
    }
    let mut by_name_after: HashMap<&str, Vec<&str>> = HashMap::new();
    for (name, _, key) in &now {
        by_name_after.entry(name.as_str()).or_default().push(key);
    }

    let mut pairs = Vec::new();
    for (name, before) in by_name_before {
        let Some(after) = by_name_after.get(name) else {
            continue; // the name is gone: a real removal, not a move
        };
        if before.len() != after.len() {
            continue; // the count changed: position no longer identifies
        }
        for (old, new) in before.iter().zip(after.iter()) {
            if old != new {
                pairs.push(((*old).to_string(), (*new).to_string()));
            }
        }
    }
    pairs
}

/// Re-point inbound edges from a symbol's old key onto its replacement.
///
/// Returns how many edges were moved.
///
/// **Written under the canonical key, not updated in place.** An edge's `_key`
/// is `edge_key(from, kind, to)`, so changing `_to` with an `UPDATE` leaves the
/// key describing the old target. That is not merely untidy: the rust-analyzer
/// and gopls phases re-resolve cross-file `calls` and `implements` edges for
/// *every* file in the run, skipped ones included, and write them under the
/// canonical new key. An in-place update therefore left two documents for one
/// relation -- the phase's correct one and this one, stale-keyed -- which
/// traversals and neighbour counts both double. Inserting at the canonical key
/// collapses with whatever the phase wrote, and removing the old document
/// leaves exactly one edge. Found by review of #11 before it merged.
///
/// **Every read completes before any write.** The remap can chain: two symbols
/// sharing a qualified name can move such that one's new key is another's old
/// key (`A -> B` and `B -> C` in the same file). Resolving edges against a
/// collection that is being written in the same query would drag an edge for the
/// first symbol onto the third position, silently attaching a dependency to a
/// definition nobody wrote. Reading first fixes each edge's destination from its
/// pre-move target, which is the only reading that means anything.
#[cfg(test)]
async fn repoint_inbound_edges(db: &ArangoPool, remap: &[(String, String)]) -> u64 {
    let remap = remap.to_vec();
    let collections = CODEBASE
        .all_collections()
        .iter()
        .map(|(name, _)| name.to_string())
        .collect();
    hades_core::db::transaction::run(db, collections, move |client| async move {
        super::codebase_persist::remap_inbound(&client, &remap).await
    })
    .await
    .unwrap()
}

/// Purge a file's existing symbols and the **source-owned (outgoing) edges**
/// the file's own ingest will recreate, before re-writing. Symbol/edge inserts
/// are overwrite-by-key only, so without this a renamed/deleted symbol leaves
/// an orphaned row — which inflates `symbol_count` and dangles in the graph
/// (#126). This makes `codebase_symbols` authoritative on re-ingest.
///
/// Only edges with `_from` in this file (the file node for `defines`, or one of
/// its symbols for `calls`/`implements`/`imports`) are removed — those are
/// rebuilt by this file's ingest. **Incoming** edges (`_to` in this file) are
/// owned by *other* source files and are NOT touched here: deleting them would
/// drop valid edges that a skipped source file never rebuilds. Incoming edges
/// left dangling by a rename/delete are cleaned by `hades codebase prune`.
///
/// The `ids` list is snapshotted in-query from the current symbols plus the
/// file `_id`, so the edge filter is consistent even under concurrent inserts.
#[cfg(test)]
async fn purge_file_symbols_and_edges(db: &ArangoPool, file_key: &str) {
    let aql = "\
        LET ids = APPEND( \
            (FOR s IN @@symbols FILTER s.file_key == @key RETURN s._id), \
            [CONCAT(@files_name, '/', @key)]) \
        LET syms = (FOR d IN @@symbols FILTER d.file_key == @key REMOVE d IN @@symbols RETURN 1) \
        LET defs = (FOR e IN @@defines FILTER e._from IN ids REMOVE e IN @@defines RETURN 1) \
        LET calls = (FOR e IN @@calls FILTER e._from IN ids REMOVE e IN @@calls RETURN 1) \
        LET impls = (FOR e IN @@implements FILTER e._from IN ids REMOVE e IN @@implements RETURN 1) \
        LET imps = (FOR e IN @@imports FILTER e._from IN ids REMOVE e IN @@imports RETURN 1) \
        RETURN 1";
    let bind = json!({
        "@symbols": CODEBASE.symbols,
        "@defines": CODEBASE.defines_edges,
        "@calls": CODEBASE.calls_edges,
        "@implements": CODEBASE.implements_edges,
        "@imports": CODEBASE.imports_edges,
        "files_name": CODEBASE.files,
        "key": file_key,
    });
    if let Err(e) =
        hades_core::db::query::query(db, aql, Some(&bind), None, false, ExecutionTarget::Writer)
            .await
    {
        warn!(file_key, error = %e, "failed to purge stale symbols/edges before re-ingest");
    }
}

// ── Incremental check ───────────────────────────────────────────────────

/// May the fidelity guard stand aside for this file, because a post-loop LSP
/// phase will re-supply what the rewrite drops?
///
/// True for Go alone, and only when the gopls phase will actually run. Go has no
/// per-file semantic analyzer, so `ingest_file` can never reproduce a stored
/// `Semantic` on its own and the guard would pin the node forever (#193).
///
/// Rust is deliberately NOT in this set. `rust_ast` produces `Semantic` per file
/// and rust-analyzer only augments it, so a stored `Semantic` is something
/// `ingest_file` normally reproduces. Releasing the guard there would let a file
/// `syn` cannot parse — a mid-edit save, or syntax newer than the pinned `syn` —
/// fall to tree-sitter and silently overwrite semantic artifacts nothing would
/// restore.
///
/// Keyed on the path's own extension rather than on `ingest_file`'s resolved
/// language, because the resolved language *is* `--language` when that flag is
/// given: `--language go` makes every file in the tree resolve to Go, which
/// would hand the hatch to `.rs`, `.py` and `.h` files whose stored `Semantic`
/// gopls cannot rebuild. The override can force how a file is parsed; it cannot
/// make gopls able to re-enrich it.
///
/// Note what `gopls_scheduled` does and does not promise. It means the preflight
/// found a runnable binary, so the phase will run — not that it will succeed for
/// this file's module. Releasing the guard is therefore a bet that re-enrichment
/// follows the purge, and the bet is covered in two places.
///
/// A module resolution is required here, not just a `.go` extension.
/// `group_files_by_go_module` silently drops any path with no `go.mod`/`go.work`
/// ancestor, so a module-less `.go` file is one gopls will never be handed: it
/// would land in neither `workspaces` nor `workspaces_attempted`, leaving the
/// caller's partial-failure check blind to it while the guard had already been
/// released. Requiring the same resolution the grouping uses keeps the hatch a
/// strict subset of what the phase will actually attempt.
///
/// The remaining case — a module gopls is handed but cannot start a session on —
/// is caught by `run_ingest`, which compares `workspaces` against
/// `workspaces_attempted` and refuses to exit 0 over files it purged and could
/// not rebuild.
fn reenrichment_hatch(file_path: &Path, rel_path: &str, gopls_scheduled: bool) -> bool {
    gopls_scheduled
        && Language::from_path(rel_path) == Some(Language::Go)
        && hades_core::code::lsp::gopls::find_go_module_root(file_path).is_some()
}

/// Return true when replacing the stored artifacts would lower fidelity.
///
/// `reenriched_this_run` is the escape hatch for languages whose semantic
/// artifacts come from a post-loop LSP phase rather than from the per-file
/// analyzer. Go has no semantic analyzer, so `ingest_file` can only ever offer
/// `Structural`; the gopls phase supplies the semantic symbols and edges
/// afterwards, in this same run. Blocking the rewrite there protects nothing —
/// the purge is immediately followed by re-enrichment — while permanently
/// pinning every `.go` node against re-ingest (#193). C++ and Python have no
/// such phase, so a genuine downgrade there is permanent and still blocked, and
/// neither does Rust: `rust_ast` produces `Semantic` per file and
/// rust-analyzer only augments it, so the caller must not set this for Rust.
///
/// The hatch never applies to an incoming `Text`. That tier is only reached
/// when every parser failed, and a file that defeated tree-sitter defeats the
/// LSP phase too, so nothing re-supplies what the purge would drop. Enforced
/// here rather than left to callers, because it is the one case where being
/// wrong costs a silent, permanent loss of structure.
fn should_preserve_tier(
    stored: Option<AnalysisTier>,
    incoming: AnalysisTier,
    allow_downgrade: bool,
    reenriched_this_run: bool,
) -> bool {
    let hatch = reenriched_this_run && incoming > AnalysisTier::Text;
    !allow_downgrade && !hatch && stored.is_some_and(|tier| tier > incoming)
}

/// Enforce monotonic analyzer fidelity before any destructive per-file write.
///
/// Compares against the stored file node's `analysis_tier`, which records the
/// analysis that produced that node's `symbol_hash` and chunks — the LSP phases
/// deliberately leave it alone (see `store_lsp_extractions`).
async fn preserve_higher_fidelity(
    db: &ArangoPool,
    file_key: &str,
    incoming: AnalysisTier,
    allow_downgrade: bool,
    reenriched_this_run: bool,
) -> Result<bool> {
    match crud::get_document(db, CODEBASE.files, file_key).await {
        Ok(doc) => {
            let stored = doc["analysis_tier"].as_str().and_then(AnalysisTier::parse);
            let preserve =
                should_preserve_tier(stored, incoming, allow_downgrade, reenriched_this_run);
            if preserve && doc["relationships_pending"] == true {
                anyhow::bail!(
                    "relationship recovery requires the stored analyzer tier; restore its prerequisites or explicitly allow analysis downgrade"
                );
            }
            Ok(preserve)
        }
        Err(e) if e.is_not_found() => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// Check if a file can be skipped during incremental ingest.
///
/// Returns `Some(true)` if the file should be skipped:
/// - Content hash matches, relationships are complete, and embeddings need no backfill
///
/// Returns `Some(false)` if re-processing is needed:
/// - Content hash differs, relationships are pending, or embeddings need backfill
///
/// Returns `None` if the file is not in the database (first ingest).
async fn check_unchanged(
    db: &ArangoPool,
    file_key: &str,
    new_content_hash: &str,
    embedder_available: bool,
) -> Result<Option<bool>> {
    match crud::get_document(db, CODEBASE.files, file_key).await {
        Ok(doc) => {
            if doc["relationships_pending"] == true {
                return Ok(Some(false));
            }

            // `content_hash` and not `symbol_hash` (#7). A row written before
            // that field existed has none, so the empty string never matches a
            // real digest and the file is re-processed once to record one --
            // the same "no stored hash means changed" rule the document half
            // uses, rather than a skip that could never be revisited.
            let stored_hash = doc["content_hash"].as_str().unwrap_or("");
            if stored_hash != new_content_hash {
                return Ok(Some(false)); // content changed, must re-process
            }
            // Code unchanged. Skip only if embeddings aren't needed or already complete.
            if embedder_available {
                // Files with no chunks have nothing to embed — always skip.
                let chunk_count = doc["chunk_count"].as_u64().unwrap_or(0);
                if chunk_count == 0 {
                    return Ok(Some(true));
                }
                // Skip only if every chunk has an embedding. A partial-success
                // state (e.g. from a prior ingest that hit embedder OOM on some
                // batches) must NOT be treated as "done" — the missing chunks
                // need backfill on this run. Previously this checked only
                // `embedding_count > 0`, which left partial-success files stuck.
                let embedding_count = doc["embedding_count"].as_u64().unwrap_or(0);
                Ok(Some(embedding_count >= chunk_count))
            } else {
                Ok(Some(true)) // no embedder → nothing to backfill → skip
            }
        }
        Err(e) if e.is_not_found() => Ok(None),
        Err(e) => Err(e.into()),
    }
}

// ── semantic language-server enrichment ───────────────────────────────

/// Stats returned from the rust-analyzer enrichment phase.
///
/// Analysis and storage are reported separately (#180): `workspaces` counts
/// crates/modules the analyzer processed, while `store_errors`/`store_failed`
/// describe what happened when writing the results to ArangoDB. A store
/// failure must not be conflated with `workspaces == 0` — that signature is
/// reserved for the analyzer itself producing nothing (#164).
#[derive(Default)]
struct SemanticLspStats {
    failed_requests: Vec<hades_core::code::lsp::symbols::FailedRequest>,
    failed_request_count: usize,
    no_calls: Vec<hades_core::code::lsp::symbols::FailedRequest>,
    no_call_count: usize,
    /// Symbol documents actually stored (created + updated).
    symbols: usize,
    /// Edge documents actually stored (created + updated).
    edges: usize,
    /// Crates (rust-analyzer) or modules (gopls) successfully analyzed.
    workspaces: usize,
    /// Crates/modules the phase *attempted*. Greater than `workspaces` means
    /// some were skipped after their language-server session failed to start,
    /// which the caller must treat as loss rather than success (#194 review).
    ///
    /// Supplied by the phase rather than derived inside `store_lsp_extractions`:
    /// that function has four exits, and deriving it there let them disagree
    /// (two returned `Default`, i.e. zero, while `workspaces` was non-zero).
    /// A `saturating_sub` against a zero placeholder never fires, so the check
    /// this field exists for would have been silently dead on the second phase
    /// to adopt it.
    workspaces_attempted: usize,
    /// Documents ArangoDB rejected individually (illegal key, bad body).
    /// Retained for output compatibility; atomic stores report store_failed instead.
    store_errors: usize,
    /// The store stage failed wholesale (request-level error). Analysis
    /// results exist but none of them reached the database.
    store_failed: bool,
    /// Workspace roots whose language-server session failed to start. Their
    /// files were handed to the phase but never enriched, so the caller needs
    /// them to decide whether this run destroyed anything (#194 review).
    failed_workspaces: Vec<PathBuf>,
    failed_files: Vec<PathBuf>,
}

/// Report affected rewritten files regardless of extension: --language can
/// schedule an analyzer for a file whose suffix is not .rs or .go.
fn failed_enrichment_paths<'a>(
    base: &Path,
    results: &'a [FileResult],
    stats: &SemanticLspStats,
) -> Vec<&'a str> {
    results
        .iter()
        .filter(|result| result.success && result.skipped != Some(true))
        .filter(|result| {
            let path = base.join(&result.path);
            stats.failed_files.contains(&path)
        })
        .map(|result| result.path.as_str())
        .collect()
}

/// Prepare rust-analyzer results before any file graph is replaced (#179).
/// Failed requests must be known while the previous graph still exists.
/// Complete results are stored after the syn pass using the same symbol keys.
async fn prepare_rust_analyzer_phase(
    base: &Path,
    rust_files: &[PathBuf],
    command: Option<&str>,
) -> Result<PreparedLsp> {
    let source_hashes = semantic_source_hashes(base, rust_files);
    let groups = group_files_by_crate(rust_files);
    if groups.is_empty() {
        return Ok(PreparedLsp::default());
    }

    info!(
        crate_count = groups.len(),
        file_count = rust_files.len(),
        "starting rust-analyzer enrichment"
    );

    let mut all_extractions = HashMap::new();
    let mut crates_analyzed = 0;
    let mut failed_workspaces = Vec::new();
    let mut failed_files = Vec::new();

    for (crate_root, crate_files) in &groups {
        info!(
            crate_root = %crate_root.display(),
            file_count = crate_files.len(),
            "analyzing crate with rust-analyzer"
        );

        let session = match RustAnalyzerSession::start_with_options(
            crate_root,
            command,
            hades_core::code::lsp::DEFAULT_INDEX_TIMEOUT_SECS,
        )
        .await
        {
            Ok(s) => s,
            Err(e) => {
                // If rust-analyzer isn't installed or fails to start,
                // skip this crate but try others.
                warn!(
                    crate_root = %crate_root.display(),
                    error = %e,
                    "failed to start rust-analyzer session, skipping crate"
                );
                failed_workspaces.push(crate_root.clone());
                failed_files.extend(crate_files.iter().cloned());
                continue;
            }
        };

        let extractor = RustSymbolExtractor::new(&session, true).with_path_root(base);
        let file_refs: Vec<&Path> = crate_files.iter().map(|p| p.as_path()).collect();
        let extractions = extractor.extract_crate(&file_refs).await;
        failed_files.extend(
            crate_files
                .iter()
                .filter(|path| !extractions.contains_key(path.to_string_lossy().as_ref()))
                .cloned(),
        );

        // Convert absolute path keys to relative paths (matching file_key convention).
        for (abs_path_str, extraction) in extractions {
            let abs = Path::new(&abs_path_str);
            let rel = abs
                .strip_prefix(base)
                .unwrap_or(abs)
                .to_string_lossy()
                .to_string();
            all_extractions.insert(rel, extraction);
        }

        crates_analyzed += 1;

        // Graceful shutdown — non-fatal if it fails.
        if let Err(e) = session.shutdown().await {
            debug!(error = %e, "rust-analyzer shutdown warning (non-fatal)");
        }
    }

    Ok(PreparedLsp::new(
        all_extractions,
        source_hashes,
        SemanticLspStats {
            workspaces: crates_analyzed,
            workspaces_attempted: groups.len(),
            failed_workspaces,
            failed_files,
            ..Default::default()
        },
        base,
    ))
}

/// Run gopls over each discovered Go module. Tree-sitter artifacts remain in
/// place when gopls is absent or a module fails, satisfying the #152 fallback
/// contract without a database-wide language mode.
async fn prepare_gopls_phase(
    base: &Path,
    go_files: &[PathBuf],
    command: Option<&str>,
) -> Result<PreparedLsp> {
    let source_hashes = semantic_source_hashes(base, go_files);
    let groups = group_files_by_go_module(go_files);
    if groups.is_empty() {
        return Ok(PreparedLsp::default());
    }
    info!(
        module_count = groups.len(),
        file_count = go_files.len(),
        "starting gopls semantic enrichment"
    );
    let mut all_extractions = HashMap::new();
    let mut modules_analyzed = 0;
    let mut failed_files = Vec::new();
    let mut failed_modules: Vec<PathBuf> = Vec::new();
    for (module_root, module_files) in &groups {
        let session = match GoplsSession::start_with_options(
            module_root,
            command,
            hades_core::code::lsp::DEFAULT_INDEX_TIMEOUT_SECS,
        )
        .await
        {
            Ok(session) => session,
            Err(error) => {
                warn!(
                    module_root = %module_root.display(),
                    %error,
                    "gopls unavailable for module; Tree-sitter data retained"
                );
                failed_modules.push(module_root.clone());
                failed_files.extend(module_files.iter().cloned());
                continue;
            }
        };
        let extractor = GoSymbolExtractor::new(&session, true).with_path_root(base);
        let file_refs: Vec<&Path> = module_files.iter().map(PathBuf::as_path).collect();
        let extractions = extractor.extract_module(&file_refs).await;
        failed_files.extend(
            module_files
                .iter()
                .filter(|path| !extractions.contains_key(path.to_string_lossy().as_ref()))
                .cloned(),
        );
        for (absolute, extraction) in extractions {
            let absolute = Path::new(&absolute);
            let relative = absolute
                .strip_prefix(base)
                .unwrap_or(absolute)
                .to_string_lossy()
                .into_owned();
            all_extractions.insert(relative, extraction);
        }
        modules_analyzed += 1;
        if let Err(error) = session.shutdown().await {
            debug!(%error, "gopls shutdown warning (non-fatal)");
        }
    }
    Ok(PreparedLsp::new(
        all_extractions,
        source_hashes,
        SemanticLspStats {
            workspaces: modules_analyzed,
            workspaces_attempted: groups.len(),
            failed_workspaces: failed_modules,
            failed_files,
            ..Default::default()
        },
        base,
    ))
}

#[derive(Default)]
struct PreparedLsp {
    extractions: HashMap<String, FileExtraction>,
    source_hashes: HashMap<String, String>,
    stats: SemanticLspStats,
}

fn semantic_source_hashes(base: &Path, paths: &[PathBuf]) -> HashMap<String, String> {
    paths.iter().filter_map(|path| match std::fs::read_to_string(path) {
        Ok(source) => Some((rel_path_for(base, path), code::compute_content_hash(&source))),
        Err(error) => {
            warn!(path = %path.display(), %error, "failed to read semantic input; this file will report its own ingest failure");
            None
        }
    }).collect()
}

impl PreparedLsp {
    fn new(
        extractions: HashMap<String, FileExtraction>,
        source_hashes: HashMap<String, String>,
        mut stats: SemanticLspStats,
        _base: &Path,
    ) -> Self {
        let mut paths: Vec<_> = extractions.keys().cloned().collect();
        paths.sort();
        for path in paths {
            let extraction = &extractions[&path];
            stats.failed_request_count += extraction.failed_request_count;
            stats.no_call_count += extraction.no_call_count;
            let remaining = hades_core::code::lsp::symbols::FAILED_REQUEST_LIMIT
                .saturating_sub(stats.no_calls.len());
            stats
                .no_calls
                .extend(extraction.no_calls.iter().take(remaining).cloned());
            // Reapply the sample budget across files; the count above stays exact (#185).
            for failure in &extraction.failed_requests {
                hades_core::code::lsp::symbols::retain_failure(
                    &mut stats.failed_requests,
                    failure.clone(),
                );
            }
        }
        Self {
            extractions,
            source_hashes,
            stats,
        }
    }

    async fn store(
        mut self,
        db: &ArangoPool,
        base: &Path,
        analyzer: &'static str,
        prefix: &'static str,
        results: &[FileResult],
    ) -> SemanticLspStats {
        let result = async {
            let successful: std::collections::HashSet<_> = results
                .iter()
                .filter(|r| r.success)
                .map(|r| r.path.as_str())
                .collect();
            self.extractions
                .retain(|path, _| successful.contains(path.as_str()));
            let files: Vec<_> = self
                .source_hashes
                .keys()
                .filter(|path| successful.contains(path.as_str()))
                .map(|path| base.join(path))
                .collect();
            let revisions = enrichment_revisions(db, base, &files).await?;
            for (path, input) in &revisions {
                anyhow::ensure!(
                    self.source_hashes.get(path) == Some(&input.content_hash),
                    "source changed since semantic preparation for {path}; retry ingestion"
                );
            }
            store_lsp_extractions(
                db,
                self.extractions,
                revisions,
                self.stats.workspaces,
                self.stats.workspaces_attempted,
                analyzer,
                prefix,
                base.to_str().context("ingest root must be valid UTF-8")?,
            )
            .await
        }
        .await;
        match result {
            Ok(stored) => {
                self.stats.symbols = stored.symbols;
                self.stats.edges = stored.edges;
                self.stats.store_failed = stored.store_failed;
                self.stats.store_errors = stored.store_errors;
            }
            Err(error) => {
                warn!(analyzer, error = %format!("{error:#}"), "prepared enrichment could not be stored");
                self.stats.store_failed = true;
            }
        }
        info!(
            analyzer,
            symbols = self.stats.symbols,
            edges = self.stats.edges,
            failed_requests = self.stats.failed_request_count,
            store_failed = self.stats.store_failed,
            "semantic enrichment storage complete"
        );
        self.stats
    }
}

#[derive(Clone)]
struct EnrichmentInput {
    revision: String,
    content_hash: String,
    path: PathBuf,
}

impl EnrichmentInput {
    async fn verify_source(&self) -> std::result::Result<(), hades_core::db::ArangoError> {
        let input = self.clone();
        tokio::task::spawn_blocking(move || {
            let source = std::fs::read_to_string(&input.path).map_err(|error| {
                hades_core::db::ArangoError::Request(format!(
                    "cannot recheck enrichment source: {error}"
                ))
            })?;
            if code::compute_content_hash(&source) != input.content_hash {
                return Err(hades_core::db::ArangoError::Request(
                    "source changed during enrichment; retry ingestion".into(),
                ));
            }
            Ok(())
        })
        .await
        .map_err(|error| {
            hades_core::db::ArangoError::Request(format!(
                "enrichment source verification task failed: {error}"
            ))
        })?
    }
}

async fn enrichment_revisions(
    db: &ArangoPool,
    base: &Path,
    files: &[PathBuf],
) -> Result<HashMap<String, EnrichmentInput>> {
    let namespace = base.to_str().context("ingest root must be valid UTF-8")?;
    let mut revisions = HashMap::new();
    for path in files {
        let relative = path
            .strip_prefix(base)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        let key = keys::scoped_file_key(namespace, &relative);
        let document = db
            .writer()
            .get(&format!("document/{}/{key}", CODEBASE.files))
            .await?;
        let input = EnrichmentInput {
            revision: document["_rev"]
                .as_str()
                .context("enrichment file has no revision")?
                .to_owned(),
            content_hash: document["content_hash"]
                .as_str()
                .context("enrichment file has no content hash; re-ingest it")?
                .to_owned(),
            path: path.clone(),
        };
        input.verify_source().await?;
        revisions.insert(relative, input);
    }
    Ok(revisions)
}

// Serialized payload is not ArangoDB transaction memory: leave headroom for
// indexes, old versions and AQL updates under the unchanged 32 MiB server cap.
const ENRICHMENT_PAYLOAD_BUDGET: usize = 1024 * 1024;
const ENRICHMENT_FILE_RESERVE: usize = 64 * 1024;

#[derive(Default)]
struct EnrichmentFileGroup {
    path: String,
    key: String,
    patch: Value,
    symbols: Vec<Value>,
    edges: Vec<(EdgeKind, Value)>,
    successful_calls: Vec<String>,
    successful_implements: Vec<String>,
}

/// Commit whole-file enrichment groups. A later failure retains earlier complete
/// groups; no failed group publishes partial documents or success metadata.
#[allow(clippy::too_many_arguments)]
async fn store_lsp_extractions(
    db: &ArangoPool,
    mut all_extractions: HashMap<String, FileExtraction>,
    mut revisions: HashMap<String, EnrichmentInput>,
    workspaces: usize,
    workspaces_attempted: usize,
    analyzer: &'static str,
    metadata_prefix: &'static str,
    namespace: &str,
) -> Result<SemanticLspStats> {
    if all_extractions.is_empty() {
        return Ok(SemanticLspStats {
            workspaces,
            workspaces_attempted,
            ..Default::default()
        });
    }
    let file_patches: Vec<_> = all_extractions
        .iter()
        .map(|(path, extraction)| {
            (
                path.clone(),
                keys::scoped_file_key(namespace, path),
                extraction.symbols.len(),
                extraction.analyzed_at.clone(),
            )
        })
        .collect();
    // Request outcomes are keyed by the exact persisted symbol identity. Go
    // implementation queries own incoming interface edges, not implementor calls.
    let mut outcomes = HashMap::new();
    for (path, extraction) in &all_extractions {
        let fkey = keys::scoped_file_key(namespace, path);
        let mut calls = Vec::new();
        let mut implementations = Vec::new();
        for (index, symbol) in extraction.symbols.iter().enumerate() {
            let id = format!(
                "{}/{}",
                CODEBASE.symbols,
                keys::symbol_key(
                    &fkey,
                    &symbol.qualified_name,
                    symbol.start_line as usize + 1
                )
            );
            if !extraction.failed_edge_symbols.contains(&index) {
                calls.push(id.clone());
                if analyzer != "gopls" {
                    implementations.push(id.clone());
                }
            }
            if analyzer == "gopls"
                && symbol.kind == "interface"
                && !extraction.failed_implementation_interfaces.contains(&index)
            {
                implementations.push(id);
            }
        }
        outcomes.insert(fkey, (calls, implementations));
    }
    // Resolve against current source for every successfully stored input, even
    // when its documentSymbol request failed. These are resolver-only syntactic
    // identities, never injected from old database rows or stored as semantic output.
    let semantic_files: std::collections::HashSet<_> = all_extractions.keys().cloned().collect();
    for (path, input) in &revisions {
        if all_extractions.contains_key(path) {
            continue;
        }
        let source = std::fs::read_to_string(&input.path)
            .with_context(|| format!("reading resolver source {path}"))?;
        if code::compute_content_hash(&source) != input.content_hash {
            warn!(
                path,
                "resolver source changed before enrichment; no enrichment stored"
            );
            return Ok(SemanticLspStats {
                workspaces,
                workspaces_attempted,
                store_failed: true,
                ..Default::default()
            });
        }
        let analysis = code::analyze_with_language(
            &source,
            if analyzer == "gopls" {
                Language::Go
            } else {
                Language::Rust
            },
            path,
        )
        .with_context(|| format!("parsing resolver source {path}"))?;
        let mut extraction = FileExtraction::empty();
        extraction.symbols = analysis
            .symbols
            .iter()
            .filter(|s| s.kind.is_primitive())
            .map(|s| hades_core::code::lsp::symbols::ExtractedSymbol {
                name: s.name.clone(),
                qualified_name: s.qualified_name(),
                kind: match s.kind.universal_kind() {
                    Some("callable") => "function",
                    Some("type") => "struct",
                    Some("module") => "module",
                    _ => "variable",
                }
                .into(),
                start_line: s.start_line.saturating_sub(1) as u32,
                end_line: s.end_line.saturating_sub(1) as u32,
                visibility: String::new(),
                signature: String::new(),
                parent_symbol: None,
                impl_trait: None,
                is_pyo3: false,
                is_ffi: false,
                is_unsafe: false,
                derives: Vec::new(),
                python_name: None,
                calls: Vec::new(),
            })
            .collect();
        all_extractions.insert(path.clone(), extraction);
    }
    let resolver = LspEdgeResolver::new_scoped(all_extractions, analyzer, namespace);
    let symbols = resolver
        .build_symbol_documents()
        .into_iter()
        .filter(|symbol| semantic_files.contains(&symbol.file_path))
        .map(serde_json::to_value)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let semantic_file_ids: std::collections::HashSet<_> = semantic_files
        .iter()
        .map(|path| {
            format!(
                "{}/{}",
                CODEBASE.files,
                keys::scoped_file_key(namespace, path)
            )
        })
        .collect();
    let semantic_edges: Vec<_> = resolver
        .build_edges()
        .into_iter()
        .filter(|edge| edge.kind != EdgeKind::Defines || semantic_file_ids.contains(&edge.from))
        .collect();
    let edge_docs: Vec<(EdgeKind, Value)> = semantic_edges
        .iter()
        .map(|e| {
            let from_suffix = e.from.rsplit('/').next().unwrap_or(&e.from);
            let to_suffix = e.to.rsplit('/').next().unwrap_or(&e.to);
            let edge_key = keys::edge_key(from_suffix, e.kind.as_str(), to_suffix);
            let mut doc = json!({
                "_key": edge_key,
                "_from": e.from,
                "_to": e.to,
                "analysis_tier": "semantic",
                "analyzer": analyzer,
                "resolution": "semantic",
            });
            // Merge edge metadata.
            if let Value::Object(meta) = &e.metadata
                && let Value::Object(ref mut obj) = doc
            {
                for (k, v) in meta {
                    obj.insert(k.clone(), v.clone());
                }
            }
            (e.kind, doc)
        })
        .collect();

    let mut groups: HashMap<String, EnrichmentFileGroup> = file_patches
        .into_iter()
        .map(|(path, key, count, analyzed_at)| {
            let (successful_calls, successful_implements) = outcomes.remove(&key).unwrap();
            let patch = json!({format!("{metadata_prefix}_analyzed"):true,
                format!("{metadata_prefix}_symbol_count"):count,
                format!("{metadata_prefix}_analyzed_at"):analyzed_at});
            (
                key.clone(),
                EnrichmentFileGroup {
                    path,
                    key,
                    patch,
                    successful_calls,
                    successful_implements,
                    ..Default::default()
                },
            )
        })
        .collect();
    // Defines edges include every resolver symbol (including non-primitives).
    // Calls/implements belong to the source symbol's file, even across files.
    let owners: HashMap<String, String> = edge_docs
        .iter()
        .filter(|(kind, _)| *kind == EdgeKind::Defines)
        .map(|(_, edge)| {
            (
                edge["_to"].as_str().unwrap().to_owned(),
                edge["_from"]
                    .as_str()
                    .unwrap()
                    .rsplit('/')
                    .next()
                    .unwrap()
                    .to_owned(),
            )
        })
        .collect();
    for symbol in symbols {
        groups
            .get_mut(
                symbol["file_key"]
                    .as_str()
                    .context("symbol missing file owner")?,
            )
            .context("symbol has no enrichment file")?
            .symbols
            .push(symbol);
    }
    for (kind, edge) in edge_docs {
        let source = edge["_from"].as_str().context("edge missing source")?;
        let owner = if kind == EdgeKind::Defines {
            source.rsplit('/').next().unwrap()
        } else {
            owners
                .get(if kind == EdgeKind::Implements && analyzer == "gopls" {
                    edge["_to"]
                        .as_str()
                        .context("interface edge missing target")?
                } else {
                    source
                })
                .context("edge has no request owner file")?
        };
        let group = groups
            .get_mut(owner)
            .context("edge has no enrichment file")?;
        let eligible = match kind {
            EdgeKind::Calls => group.successful_calls.iter().any(|id| edge["_from"] == *id),
            EdgeKind::Implements => group
                .successful_implements
                .iter()
                .any(|id| edge[if analyzer == "gopls" { "_to" } else { "_from" }] == *id),
            _ => true,
        };
        if eligible {
            group.edges.push((kind, edge));
        }
    }
    let mut groups: Vec<_> = groups.into_values().collect();
    groups.sort_by(|a, b| a.path.cmp(&b.path));
    let mut batches = Vec::new();
    let mut batch = Vec::new();
    let mut bytes = 0;
    for group in groups {
        let size = serde_json::to_vec(&(
            &group.symbols,
            &group.edges,
            &group.patch,
            &group.key,
            &group.successful_calls,
            &group.successful_implements,
        ))?
        .len()
            + ENRICHMENT_FILE_RESERVE;
        if size > ENRICHMENT_PAYLOAD_BUDGET {
            warn!(file = %group.path, size, analyzer, "enrichment file exceeds transaction payload budget; no enrichment stored");
            return Ok(SemanticLspStats {
                workspaces,
                workspaces_attempted,
                store_failed: true,
                ..Default::default()
            });
        }
        if bytes + size > ENRICHMENT_PAYLOAD_BUDGET {
            batches.push(std::mem::take(&mut batch));
            bytes = 0;
        }
        bytes += size;
        batch.push(group);
    }
    if !batch.is_empty() {
        batches.push(batch);
    }
    let mut stats = SemanticLspStats {
        workspaces,
        workspaces_attempted,
        ..Default::default()
    };
    for batch in batches {
        let symbol_count: usize = batch.iter().map(|g| g.symbols.len()).sum();
        let edge_count: usize = batch.iter().map(|g| g.edges.len()).sum();
        let collections = CODEBASE
            .all_collections()
            .into_iter()
            .map(|(name, _)| name.to_owned())
            .collect();
        let namespace_owned = namespace.to_owned();
        let stored = hades_core::db::transaction::run(db, collections, move |client| async move {
            for group in &batch {
                if !revisions.contains_key(&group.path) {
                    return Err(hades_core::db::ArangoError::Request("missing enrichment preparation revision".into()));
                }
            }
            // Include dependencies without extractions. Revisions refreshed by our
            // own prior commits are carried forward; intervening writes still fail.
            for (path, expected) in &revisions {
                let key = keys::scoped_file_key(&namespace_owned, path);
                if super::codebase_persist::revision(&client, &key).await?.as_deref() != Some(expected.revision.as_str()) {
                    return Err(hades_core::db::ArangoError::Request("file changed during enrichment; retry ingestion".into()));
                }
            }
            for group in &batch {
                // Empty successful answers deliberately remove obsolete edges.
                // Failed request owners are absent, leaving their prior answers intact.
                for (collection, ids, incoming) in [
                    (CODEBASE.calls_edges, &group.successful_calls, false),
                    (CODEBASE.implements_edges, &group.successful_implements, analyzer == "gopls"),
                ] {
                    super::codebase_persist::query(&client,
                        if incoming {"FOR id IN @ids FOR e IN @@edges FILTER e._to == id FILTER e.resolution == 'semantic' OR e.analysis_tier == 'semantic' REMOVE e IN @@edges"}
                        else {"FOR id IN @ids FOR e IN @@edges FILTER e._from == id FILTER e.resolution == 'semantic' OR e.analysis_tier == 'semantic' REMOVE e IN @@edges"},
                        json!({"ids":ids,"@edges":collection}), false).await?;
                }
                let mut docs = vec![(CODEBASE.symbols, group.symbols.clone())];
                for kind in [EdgeKind::Defines, EdgeKind::Calls, EdgeKind::Implements] {
                    docs.push((kind.collection(), group.edges.iter().filter(|(k, _)| *k == kind).map(|(_, d)| d.clone()).collect()));
                }
                for (collection, docs) in docs {
                    if docs.is_empty() { continue; }
                    let response = client.post(&format!("document/{collection}?overwriteMode=replace"), &json!(docs)).await?;
                    let rows = response.as_array().ok_or_else(|| hades_core::db::ArangoError::Request("invalid enrichment batch response".into()))?;
                    if rows.len() != docs.len() || rows.iter().any(|row| row["error"] == true) {
                        return Err(hades_core::db::ArangoError::Request(format!("failed enrichment batch in {collection}")));
                    }
                }
                client.patch(&format!("document/{}/{}", CODEBASE.files, group.key), &group.patch).await?;
            }
            super::codebase_persist::query(&client,
                "FOR fk IN @fkeys LET c = LENGTH(FOR s IN @@sym FILTER s.file_key == fk RETURN 1) UPDATE fk WITH { symbol_count: c } IN @@files",
                json!({"fkeys":batch.iter().map(|g| &g.key).collect::<Vec<_>>(),
                    "@sym":CODEBASE.symbols,"@files":CODEBASE.files}), false).await?;
            for group in &batch {
                revisions.get_mut(&group.path).unwrap().revision = super::codebase_persist::revision(&client, &group.key).await?
                    .ok_or_else(|| hades_core::db::ArangoError::Request("enrichment file disappeared".into()))?;
            }
            for input in revisions.values() { input.verify_source().await?; }
            Ok(revisions)
        }).await;
        match stored {
            Ok(updated) => {
                revisions = updated;
                stats.symbols += symbol_count;
                stats.edges += edge_count;
            }
            Err(error) => {
                warn!(%error, analyzer, committed_symbols = stats.symbols, committed_edges = stats.edges,
                    "atomic enrichment file group failed; earlier committed groups retained; failed commit acknowledgment may leave an uncertain outcome");
                stats.store_failed = true;
                return Ok(stats);
            }
        }
    }
    Ok(stats)
}

// ── Python import graph resolution ──────────────────────────────────────

/// Resolve Python import statements to file→file edges.
///
/// Only creates edges for imports that resolve to files within the
/// ingested set. External package imports are silently skipped.
/// Build a symbol index for Python files: bare name → vec of (rel_path, symbol_key).
#[cfg(test)]
fn build_python_symbol_index(
    file_symbols: &HashMap<String, Vec<Symbol>>,
) -> HashMap<String, Vec<(String, String)>> {
    build_python_symbol_index_scoped(file_symbols, "")
}

fn build_python_symbol_index_scoped(
    file_symbols: &HashMap<String, Vec<Symbol>>,
    namespace: &str,
) -> HashMap<String, Vec<(String, String)>> {
    hades_core::code::python_calls::build_bare_index_scoped(file_symbols, namespace)
}

/// Build a mapping from Python module name → relative file path.
fn build_python_module_map(all_files: &HashMap<String, Vec<Symbol>>) -> HashMap<String, String> {
    let mut module_to_file: HashMap<String, String> = HashMap::new();
    for rel_path in all_files.keys() {
        let p = Path::new(rel_path);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let mut parts: Vec<&str> = p
            .parent()
            .map(|parent| {
                parent
                    .components()
                    .filter_map(|c| c.as_os_str().to_str())
                    .collect()
            })
            .unwrap_or_default();
        parts.push(stem);
        let module = parts.join(".");
        let module = module
            .strip_suffix(".__init__")
            .unwrap_or(&module)
            .to_string();
        module_to_file.insert(module, rel_path.clone());
    }
    module_to_file
}

/// Resolve a Python module name to a file path, trying exact then prefix match.
fn resolve_module_to_file<'a>(
    module: &str,
    module_to_file: &'a HashMap<String, String>,
) -> Option<&'a String> {
    module_to_file.get(module).or_else(|| {
        let mut parts: Vec<&str> = module.split('.').collect();
        while parts.len() > 1 {
            parts.pop();
            let prefix = parts.join(".");
            if let Some(path) = module_to_file.get(&prefix) {
                return Some(path);
            }
        }
        None
    })
}

#[cfg(test)]
fn resolve_python_imports(
    python_imports: &HashMap<String, Vec<Symbol>>,
    python_file_symbols: &HashMap<String, Vec<Symbol>>,
    symbol_index: &HashMap<String, Vec<(String, String)>>,
) -> Vec<Value> {
    resolve_python_imports_scoped(python_imports, python_file_symbols, symbol_index, "")
}

fn resolve_python_imports_scoped(
    python_imports: &HashMap<String, Vec<Symbol>>,
    python_file_symbols: &HashMap<String, Vec<Symbol>>,
    symbol_index: &HashMap<String, Vec<(String, String)>>,
    namespace: &str,
) -> Vec<Value> {
    // Build module→file mapping from all known Python files.
    let module_to_file = build_python_module_map(python_file_symbols);

    let mut edges = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for (source_path, import_syms) in python_imports {
        let source_fkey = keys::scoped_file_key(namespace, source_path);

        for sym in import_syms {
            let import_type = sym
                .metadata
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let module = sym
                .metadata
                .get("module")
                .and_then(|v| v.as_str())
                .unwrap_or("");

            if module.is_empty() {
                continue;
            }

            match import_type {
                "from_import" => {
                    // `from module import Name` — try to resolve Name to a specific symbol.
                    let original_name = sym
                        .metadata
                        .get("original_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&sym.name);

                    // First, find the target file.
                    let target_file = resolve_module_to_file(module, &module_to_file);

                    // Try symbol-level resolution: look up the imported name in the symbol index.
                    let mut resolved = false;
                    if let Some(targets) = symbol_index.get(original_name) {
                        // A matching bare name in another module is not evidence
                        // that this import refers to it. Unknown modules stay
                        // unresolved; known modules retain the file fallback.
                        let target =
                            target_file.and_then(|tf| targets.iter().find(|(path, _)| path == tf));

                        if let Some((target_path, target_skey)) = target
                            && target_path != source_path
                        {
                            let edge_key = keys::edge_key(&source_fkey, "imports", target_skey);
                            if seen.insert(edge_key.clone()) {
                                edges.push(json!({
                                    "_from": format!("{}/{}", CODEBASE.files, source_fkey),
                                    "_to": format!("{}/{}", CODEBASE.symbols, target_skey),
                                    "_key": edge_key,
                                    "resolved": true,
                                    "style": "from_import",
                                    "source_path": source_path,
                                    "target_path": target_path,
                                    "symbol_name": original_name,
                                    "module_path": module,
                                }));
                                resolved = true;
                            }
                        }
                    }

                    // Fall back to file→file if symbol not found (external package or
                    // symbol not in our index).
                    if !resolved
                        && let Some(target_path) = target_file
                        && target_path != source_path
                    {
                        let target_fkey = keys::scoped_file_key(namespace, target_path);
                        let edge_key = keys::edge_key(&source_fkey, "imports", &target_fkey);
                        if seen.insert(edge_key.clone()) {
                            edges.push(json!({
                                "_from": format!("{}/{}", CODEBASE.files, source_fkey),
                                "_to": format!("{}/{}", CODEBASE.files, target_fkey),
                                "_key": edge_key,
                                "resolved": false,
                                "style": "from_import",
                                "source_path": source_path,
                                "target_path": target_path,
                                "module_path": module,
                            }));
                        }
                    }
                }

                "import" => {
                    // `import module` — file-level edge (no specific symbol target).
                    if let Some(target_path) = resolve_module_to_file(module, &module_to_file)
                        && target_path != source_path
                    {
                        let target_fkey = keys::scoped_file_key(namespace, target_path);
                        let edge_key = keys::edge_key(&source_fkey, "imports", &target_fkey);
                        if seen.insert(edge_key.clone()) {
                            edges.push(json!({
                                "_from": format!("{}/{}", CODEBASE.files, source_fkey),
                                "_to": format!("{}/{}", CODEBASE.files, target_fkey),
                                "_key": edge_key,
                                "resolved": false,
                                "style": "import",
                                "source_path": source_path,
                                "target_path": target_path,
                                "module_path": module,
                            }));
                        }
                    }
                }

                _ => {}
            }
        }
    }

    edges
}

/// Resolve an analyzer command (config/env override wins over PATH) and probe
/// it from the workspace. Returns the command to use, or None when the
/// operator explicitly accepted the downgrade.
///
/// The probe runs from `workspace` because the rustup shim resolves
/// per-directory (#164): the same `rust-analyzer` can work in a shell and die
/// inside a repo whose rust-toolchain.toml pins a toolchain missing the
/// component. Probing anywhere else validates the wrong toolchain.
async fn preflight_or_bail(
    name: &str,
    configured: Option<&str>,
    workspace: &Path,
    allow_analysis_downgrade: bool,
) -> Result<Option<String>> {
    let probe = hades_core::code::lsp::resolve_and_probe_async(name, configured, workspace).await;
    match probe.outcome {
        Ok(version) => {
            info!(analyzer = name, %version, source = probe.source, "analyzer preflight passed");
            Ok(Some(probe.command))
        }
        Err(e) if allow_analysis_downgrade => {
            warn!(
                analyzer = name,
                error = %e,
                "analyzer preflight FAILED; proceeding without semantic \
                 enrichment because --allow-analysis-downgrade was passed"
            );
            Ok(None)
        }
        Err(e) => anyhow::bail!(
            "{name} preflight failed ({source}): {e}\n\
             Source files needing it were discovered, and `--force` would purge \
             semantic edges this analyzer rebuilds. Fix the analyzer (for the \
             rustup shim: `rustup component add rust-analyzer --toolchain \
             <the workspace's pinned toolchain>`), pin a binary in hades.yaml \
             under `analyzers.{}`, or pass --allow-analysis-downgrade to \
             proceed without semantic enrichment.",
            name.replace('-', "_"),
            source = probe.source,
        ),
    }
}

/// Is `path` a target for semantic enrichment in `want` language?
///
/// The ONE predicate shared by the preflight gate and the per-file tracking
/// loop, so the set the gate protects and the set the phases process cannot
/// diverge. The language override counts (matching the loop's historical
/// behavior), and unparsed-allowlisted files never count.
fn is_semantic_target(
    path: &Path,
    lang_override: Option<Language>,
    unparsed_set: &std::collections::HashSet<String>,
    want: Language,
    want_ext: &str,
) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase());
    let is_unparsed = Language::from_path(&path.to_string_lossy()).is_none()
        && ext.as_deref().is_some_and(|e| unparsed_set.contains(e));
    !is_unparsed && (lang_override == Some(want) || ext.as_deref() == Some(want_ext))
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {

    #[test]
    fn prepared_enrichment_bounds_diagnostics_but_counts_every_failure() {
        use hades_core::code::lsp::symbols::FailedRequest;
        let extractions = (0..105)
            .map(|n| {
                let mut extraction = FileExtraction::empty();
                let file = format!("{n:03}.rs");
                extraction.failed_request_count = 1;
                extraction.failed_requests.push(FailedRequest {
                    file: file.clone(),
                    symbol: "caller".into(),
                    request: "callHierarchy/outgoingCalls".into(),
                    reason: "fixture".into(),
                });
                (file, extraction)
            })
            .collect();
        let prepared = PreparedLsp::new(
            extractions,
            HashMap::new(),
            SemanticLspStats::default(),
            Path::new("/fixture"),
        );
        assert_eq!(prepared.stats.failed_request_count, 105);
        assert_eq!(prepared.stats.failed_requests.len(), 100);
        assert_eq!(prepared.stats.failed_requests[99].file, "099.rs");
    }
    #[tokio::test]
    async fn raw_fallback_leaves_semantic_edges_to_enrichment_cleanup() {
        with_temp_db("raw_edge_ownership", Fixtures::Codebase, |pool| async move {
            let root = tempfile::tempdir().unwrap();
            let source = root.path().join("main.rs");
            std::fs::write(&source,"unparsed replacement content").unwrap();
            let namespace = root.path().to_str().unwrap();
            let file = keys::scoped_file_key(namespace,"main.rs");
            let old = keys::symbol_key(&file,"old",1);
            pool.writer().post(&format!("document/{}",CODEBASE.files), &json!({"_key":file,"analysis_tier":"semantic","content_hash":"old","file_key_version":2,"path":"main.rs","ingest_root":namespace})).await.unwrap();
            pool.writer().post(&format!("document/{}",CODEBASE.symbols), &json!({"_key":old,"file_key":file})).await.unwrap();
            let endpoint=format!("{}/{}",CODEBASE.symbols,old);
            pool.writer().post(&format!("document/{}",CODEBASE.calls_edges), &json!({"_key":"prior","_from":endpoint,"_to":endpoint,"resolution":"semantic"})).await.unwrap();
            let result=ingest_unparsed_file(&pool,None,&HadesConfig::default(),None,&source,"main.rs",Some("rust"),"controlled parser failure",true,true,namespace,&None,Role::Tree).await.unwrap();
            assert!(result.success);
            assert!(pool.writer().get(&format!("document/{}/prior",CODEBASE.calls_edges)).await.is_ok(),"raw replacement purged semantic edge");
            super::super::codebase_persist::prune_semantic_orphans(&pool,vec![endpoint]).await.unwrap();
            assert!(pool.writer().get(&format!("document/{}/prior",CODEBASE.calls_edges)).await.unwrap_err().is_not_found());
            let row=pool.writer().get(&format!("document/{}/{file}",CODEBASE.files)).await.unwrap();
            assert_eq!(row["analyzer"],"raw-text");
        }).await;
    }

    #[tokio::test]
    async fn preserved_snapshot_requires_explicit_complete_array() {
        use axum::{Json, Router};
        let valid_rows =
            json!([{ "file": {"_rev":"revision", "language":"python"}, "symbols":[] }]);
        for response in [
            json!({}),
            json!({"result":valid_rows}),
            json!({"hasMore":null,"result":valid_rows}),
            json!({"hasMore":"false","result":valid_rows}),
            json!({"hasMore":0,"result":valid_rows}),
            json!({"hasMore":true,"result":valid_rows}),
            json!({"hasMore":false,"result":null}),
            json!({"hasMore":false,"result":{}}),
            json!({"hasMore":false,"result":[]}),
            json!({"hasMore":false,"result":valid_rows}),
        ] {
            let valid = response == json!({"hasMore":false,"result":valid_rows});
            let root = tempfile::tempdir().unwrap();
            let socket = root.path().join("db.sock");
            let listener = tokio::net::UnixListener::bind(&socket).unwrap();
            let served = response.clone();
            let app = Router::new().fallback(move || {
                let response = served.clone();
                async move { Json(response) }
            });
            let peer = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let config = serde_json::from_value(json!({"database":{"name":"fixture", "sockets":{"readonly":socket,"readwrite":socket}}})).unwrap();
            let pool = ArangoPool::from_config(&config).unwrap();
            assert_eq!(
                (collect_preserved_targets(
                    &pool,
                    "file",
                    Some("revision"),
                    "file.py",
                    None,
                    &mut ImportContext::default()
                )
                .await)
                    .is_ok(),
                valid,
                "{response}"
            );
            peer.abort();
            let _ = peer.await;
        }
    }

    /// The key of a chosen code file is the same wherever the tree is, and a move of
    /// its project changes no row (g13).
    #[test]
    fn a_home_source_takes_its_namespace_and_not_its_path() {
        let key = |base: &str| {
            let home = HomeSource {
                job: "j".into(),
                base: PathBuf::from(base),
                namespace: "4f".repeat(16),
                files: vec![HomeFile {
                    path: Path::new(base).join("src/lib.rs"),
                    key: "0a".repeat(16),
                    hash: "0b".repeat(32),
                }],
                context: Vec::new(),
            };
            let place = rel_path_for(&home.base, &home.files[0].path);
            keys::scoped_file_key(&home.namespace, &place)
        };
        assert_eq!(key("/one/tree"), key("/another"));
        assert_eq!(
            key("/one/tree"),
            keys::scoped_file_key(&"4f".repeat(16), "src/lib.rs")
        );
    }

    /// Its row is what another read stored, and this one only links to it. So with
    /// `force`, and with a row of other bytes, nothing is written for it (g13).
    #[tokio::test]
    async fn a_context_file_is_never_stored() {
        use axum::http::{Method, StatusCode};
        use axum::{Json, Router};
        let text = "def one():\n    return 1\n";
        let hash = hades_core::code::compute_content_hash(text);
        let row = |hash: &str, pending: bool| {
            json!({"_rev": "r1", "analysis_tier": "semantic", "content_hash": hash,
                   "relationships_pending": pending, "chunk_count": 0})
        };
        for (stored, linked) in [
            (Some(row(&hash, false)), true),
            (Some(row(&hash, true)), false),
            (Some(row("other", false)), false),
            (None, false),
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("a.py");
            std::fs::write(&path, text).unwrap();
            let socket = root.path().join("db.sock");
            let listener = tokio::net::UnixListener::bind(&socket).unwrap();
            let served = stored.clone();
            let app = Router::new().fallback(move |request: axum::extract::Request| {
                let served = served.clone();
                async move {
                    let place = request.uri().path().to_owned();
                    if request.method() == Method::GET && place.contains("/document/") {
                        return match served {
                            Some(row) => (StatusCode::OK, Json(row)),
                            None => (
                                StatusCode::NOT_FOUND,
                                Json(json!({"error": true, "errorNum": 1202, "code": 404})),
                            ),
                        };
                    }
                    let body = axum::body::to_bytes(request.into_body(), 65_536)
                        .await
                        .unwrap();
                    let body = String::from_utf8_lossy(&body).into_owned();
                    assert!(
                        place.ends_with("/cursor") && body.contains("RETURN f == null"),
                        "a context file asks for more than its row: {place} {body}"
                    );
                    (
                        StatusCode::CREATED,
                        Json(json!({"result": [true], "hasMore": false})),
                    )
                }
            });
            let peer = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let config: HadesConfig = serde_json::from_value(json!({"database": {
                "name": "fixture", "sockets": {"readonly": socket, "readwrite": socket}}}))
            .unwrap();
            let pool = ArangoPool::from_config(&config).unwrap();
            let mut imports = ImportContext::default();
            let namespace = "4f".repeat(16);
            let result = ingest_file(
                &pool,
                None,
                &config,
                &path,
                "a.py",
                None,
                &mut imports,
                None,
                true,
                true,
                false,
                None,
                &namespace,
                &None,
                Role::Context,
            )
            .await
            .unwrap();
            assert_eq!(result.skipped, Some(true), "{stored:?}");
            assert_eq!(
                imports.committed_revisions.len(),
                usize::from(linked),
                "{stored:?}"
            );
            assert_eq!(
                imports.python_file_symbols.len(),
                usize::from(linked),
                "{stored:?}"
            );
            peer.abort();
        }
    }

    include!("codebase_embedding_retry_tests.rs");
    include!("codebase_enrichment_store_tests.rs");
    use super::*;
    use hades_core::test_support::{Fixtures, with_temp_db};
    use std::collections::HashSet;
    use std::fs;
    use tempfile::TempDir;

    // ── #159 regression: shrinking re-ingest must not leave orphan chunks ──

    /// Count documents in `col` whose `file_key` matches.
    async fn count_by_file_key(pool: &ArangoPool, col: &str, fkey: &str) -> u64 {
        let aql = "FOR d IN @@col FILTER d.file_key == @fk COLLECT WITH COUNT INTO n RETURN n";
        let bind = json!({ "@col": col, "fk": fkey });
        hades_core::db::query::query_single(pool, aql, Some(&bind), ExecutionTarget::Reader)
            .await
            .ok()
            .flatten()
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    }

    /// Remove every trace of a test fixture file from the codebase graph.
    /// Sweep tag for the #159 live test's fixtures, across all PIDs.
    /// How many of this file's stored chunks contain `needle`.
    ///
    /// The question #7 turns on: not how many chunks exist, but whether any of
    /// them still carries text the source no longer has.
    async fn count_chunks_containing(pool: &ArangoPool, fkey: &str, needle: &str) -> u64 {
        let aql = "FOR c IN @@chunks FILTER c.file_key == @fk AND CONTAINS(c.text, @needle) \
                   COLLECT WITH COUNT INTO n RETURN n";
        let bind = json!({ "@chunks": CODEBASE.chunks, "fk": fkey, "needle": needle });
        hades_core::db::query::query_single(pool, aql, Some(&bind), ExecutionTarget::Reader)
            .await
            .ok()
            .flatten()
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    }

    async fn cleanup_fixture(pool: &ArangoPool, fkey: &str) {
        purge_file_symbols_and_edges(pool, fkey).await;
        delete_file_chunks(pool, fkey).await;
        delete_file_embeddings(pool, fkey).await;
        let aql = "FOR d IN @@files FILTER d._key == @fk REMOVE d IN @@files";
        let bind = json!({ "@files": CODEBASE.files, "fk": fkey });
        let _ = hades_core::db::query::query(
            pool,
            aql,
            Some(&bind),
            None,
            false,
            ExecutionTarget::Writer,
        )
        .await;
    }

    #[tokio::test]
    async fn analyzer_preflight_still_requires_explicit_downgrade() {
        let root = tempfile::tempdir().unwrap();
        let missing = "/nonexistent/hades-audit-analyzer";
        let strict = preflight_or_bail("rust-analyzer", Some(missing), root.path(), false).await;
        assert!(strict.unwrap_err().to_string().contains("preflight failed"));
        assert!(
            preflight_or_bail("rust-analyzer", Some(missing), root.path(), true)
                .await
                .unwrap()
                .is_none()
        );
        assert_eq!(
            preflight_or_bail("fixture", Some("/usr/bin/python3"), root.path(), false)
                .await
                .unwrap()
                .as_deref(),
            Some("/usr/bin/python3")
        );
    }

    /// #193 end to end: a `.go` node stamped `semantic` by the old gopls patch
    /// must be re-ingestable, and must still be protected when nothing will
    /// re-enrich it.
    ///
    /// The regression this pins is a property of a real write-read-write cycle,
    /// not of `should_preserve_tier`'s truth table: the guard returned early at
    /// `preserve_higher_fidelity`, ahead of the `!force` check, so every `.go`
    /// file reported `skipped` on every run after the first with `--force`
    /// included. A unit test on a pure function cannot observe that.
    ///
    /// Both directions are asserted, because the fix is only correct if it
    /// releases the guard *and* leaves it in force where nothing restores the
    /// purged data.
    ///
    /// A comment-only edit re-chunks, and the retired text is *gone* (#7).
    ///
    /// The end-to-end half of the gate test below. That one asserts the decision;
    /// this one drives `ingest_file` twice and reads the stored chunks, because
    /// the harm reported in #7 was not a wrong decision in the abstract -- it was
    /// `db_query` returning a sentence the source had retired, as if current.
    ///
    /// No embedder: chunks are stored either way, and the text is what is under
    /// test. Runs in its own database, so the counts are exact.
    #[tokio::test]
    async fn a_comment_only_edit_removes_the_retired_chunk_text() {
        with_temp_db("chunktext", Fixtures::Codebase, |pool| async move {
            const RETIRED: &str = "the lock file is the subject of this resolution";
            const REPLACEMENT: &str = "the flags gate nothing and the outer run resolved first";

            let dir = TempDir::new().unwrap();
            let path = dir.path().join("manifest.rs");
            let rel_path = format!("__hades_test7_{}/manifest.rs", std::process::id());
            let fkey = keys::file_key(&rel_path);
            let config = HadesConfig::default();

            // Padding so the file chunks into more than one piece, with the
            // sentence under test in a comment above a later symbol -- the exact
            // shape of the edit that used to be skipped.
            let body: String = (0..30)
                .map(|i| {
                    format!(
                        "/// Padded documentation for generated function {i}, long enough \
                         that the chunker emits several chunks for this file.\n\
                         pub fn generated_{i}(input: u64) -> u64 {{ input + {i} }}\n\n"
                    )
                })
                .collect();

            let ingest = |src: String| {
                let pool = pool.clone();
                let path = path.clone();
                let rel_path = rel_path.clone();
                let config = config.clone();
                async move {
                    fs::write(&path, &src).unwrap();
                    let mut imports = ImportContext::default();
                    ingest_file(
                        &pool,
                        None,
                        &config,
                        &path,
                        &rel_path,
                        None,
                        &mut imports,
                        None,
                        false,
                        false,
                        false,
                        None,
                        "",
                        &None,
                        Role::Tree,
                    )
                    .await
                    .expect("ingest")
                }
            };

            let first = ingest(format!("/// {RETIRED}\n{body}")).await;
            assert!(
                first.skipped.is_none_or(|s| !s),
                "the first ingest must not skip"
            );
            assert_eq!(
                count_chunks_containing(&pool, &fkey, RETIRED).await,
                1,
                "setup: the retired sentence must be stored before it is retired"
            );

            // Comment only. Every symbol name is identical, so the old
            // `symbol_hash` gate skipped this and left the sentence behind.
            let second = ingest(format!("/// {REPLACEMENT}\n{body}")).await;
            assert!(
                second.skipped.is_none_or(|s| !s),
                "a comment-only edit must be re-processed, not skipped (#7)"
            );
            assert_eq!(
                count_chunks_containing(&pool, &fkey, RETIRED).await,
                0,
                "the retired sentence is still in a stored chunk, which is what \
                 #7 reported: semantic search serves it as current"
            );
            assert_eq!(
                count_chunks_containing(&pool, &fkey, REPLACEMENT).await,
                1,
                "the replacement text must be stored"
            );
        })
        .await
    }

    // --- symbol key remapping (#9) ------------------------------------------

    /// Re-pointing collapses onto the canonical key instead of duplicating.
    ///
    /// The rust-analyzer and gopls phases re-resolve cross-file `calls` and
    /// `implements` edges for every file in the run, skipped ones included, and
    /// write them under `edge_key(from, kind, to)` for the *new* target. An
    /// in-place `UPDATE` of `_to` left the old document beside that one, keyed
    /// for a target it no longer names: two documents for one relation, which
    /// traversals and neighbour counts double. Found by review of #11.
    #[tokio::test]
    async fn re_pointing_collapses_onto_the_canonical_edge() {
        with_temp_db("repoint", Fixtures::Codebase, |pool| async move {
            let caller = "f_consumer_rs__calls_it__aaa";
            let (old, new) = ("f_provider_rs__target__old", "f_provider_rs__target__new");

            // Only the new symbol exists: the file was rewritten.
            let sym = json!({ "_key": new, "file_key": "f_provider_rs",
                              "qualified_name": "target", "start_line": 20 });
            crud::insert_documents(&pool, CODEBASE.symbols, &[sym], true)
                .await
                .expect("symbol");

            // What the analyzer phase already wrote, at the canonical key.
            let canonical = keys::edge_key(caller, "calls", new);
            let rebuilt = json!({ "_key": canonical,
                "_from": format!("{}/{}", CODEBASE.symbols, caller),
                "_to": format!("{}/{}", CODEBASE.symbols, new) });
            // And the stale one the skipped dependent still owns.
            let stale_key = keys::edge_key(caller, "calls", old);
            let stale = json!({ "_key": stale_key,
                "_from": format!("{}/{}", CODEBASE.symbols, caller),
                "_to": format!("{}/{}", CODEBASE.symbols, old) });
            crud::insert_documents(&pool, CODEBASE.calls_edges, &[rebuilt, stale], true)
                .await
                .expect("edges");
            assert_eq!(count_all(&pool, CODEBASE.calls_edges).await, 2, "setup");

            repoint_inbound_edges(&pool, &[(old.to_string(), new.to_string())]).await;

            assert_eq!(
                count_all(&pool, CODEBASE.calls_edges).await,
                1,
                "one relation must leave one edge; an in-place update leaves two, \
                 the analyzer's and a stale-keyed copy"
            );
            let keys_left = edge_keys(&pool, CODEBASE.calls_edges).await;
            assert_eq!(
                keys_left,
                vec![canonical],
                "the surviving edge must carry the canonical key for its target"
            );
            assert_eq!(
                dangling_in(&pool, CODEBASE.calls_edges).await,
                0,
                "the surviving edge must resolve"
            );
        })
        .await
    }

    /// A chained remap sends each edge to its own target, not the last one.
    ///
    /// Two symbols sharing a qualified name can move so that one's new key is
    /// another's old key (`A -> B` and `B -> C`). Resolving against a collection
    /// being written in the same query would drag the edge for the first symbol
    /// onto the third position, attaching a dependency to a definition nobody
    /// wrote -- the very outcome the count-changed guard exists to prevent.
    /// Reading every edge before writing any is what makes this hold.
    #[tokio::test]
    async fn a_chained_remap_does_not_drag_an_edge_past_its_target() {
        with_temp_db("chain", Fixtures::Codebase, |pool| async move {
            let caller = "f_c_rs__calls_it__aaa";
            let (a, b, c) = ("f_p_rs__dup__a", "f_p_rs__dup__b", "f_p_rs__dup__c");

            let syms: Vec<Value> = [b, c]
                .iter()
                .map(|k| {
                    json!({ "_key": k, "file_key": "f_p_rs",
                                 "qualified_name": "dup", "start_line": 1 })
                })
                .collect();
            crud::insert_documents(&pool, CODEBASE.symbols, &syms, true)
                .await
                .expect("symbols");

            let edges: Vec<Value> = [a, b]
                .iter()
                .map(|t| {
                    json!({ "_key": keys::edge_key(caller, "calls", t),
                            "_from": format!("{}/{}", CODEBASE.symbols, caller),
                            "_to": format!("{}/{}", CODEBASE.symbols, t) })
                })
                .collect();
            crud::insert_documents(&pool, CODEBASE.calls_edges, &edges, true)
                .await
                .expect("edges");

            // A moved to where B was; B moved on to C.
            repoint_inbound_edges(
                &pool,
                &[
                    (a.to_string(), b.to_string()),
                    (b.to_string(), c.to_string()),
                ],
            )
            .await;

            let mut targets = edge_targets(&pool, CODEBASE.calls_edges).await;
            targets.sort();
            assert_eq!(
                targets,
                vec![
                    format!("{}/{}", CODEBASE.symbols, b),
                    format!("{}/{}", CODEBASE.symbols, c),
                ],
                "each edge follows its own symbol; both landing on the last key \
                 would mean an edge was dragged through the chain"
            );
        })
        .await
    }

    /// A chain split across the read chunk boundary still resolves correctly.
    ///
    /// The chunking that keeps a repository-wide remap out of one bind parameter
    /// must not reintroduce the hazard it sits beside: if a write landed between
    /// two reads, the chunk holding `B -> C` would find the edge the chunk
    /// holding `A -> B` had just moved to B, and drag it on to C. Padding puts
    /// the two halves of one chain in different read chunks.
    #[tokio::test]
    async fn a_chain_across_a_chunk_boundary_is_not_dragged() {
        with_temp_db("chunkchain", Fixtures::Codebase, |pool| async move {
            const CHUNK: usize = 2_000;
            let caller = "f_c_rs__calls_it__aaa";
            let (a, b, c) = ("f_p_rs__dup__a", "f_p_rs__dup__b", "f_p_rs__dup__c");

            let syms: Vec<Value> = [b, c]
                .iter()
                .map(|k| {
                    json!({ "_key": k, "file_key": "f_p_rs",
                            "qualified_name": "dup", "start_line": 1 })
                })
                .collect();
            crud::insert_documents(&pool, CODEBASE.symbols, &syms, true)
                .await
                .expect("symbols");

            let edges: Vec<Value> = [a, b]
                .iter()
                .map(|t| {
                    json!({ "_key": keys::edge_key(caller, "calls", t),
                            "_from": format!("{}/{}", CODEBASE.symbols, caller),
                            "_to": format!("{}/{}", CODEBASE.symbols, t) })
                })
                .collect();
            crud::insert_documents(&pool, CODEBASE.calls_edges, &edges, true)
                .await
                .expect("edges");

            // `A -> B` first, then enough inert pairs to fill the chunk, so
            // `B -> C` lands in the next read.
            let mut remap = vec![(a.to_string(), b.to_string())];
            remap.extend(
                (0..CHUNK).map(|i| (format!("f_pad__{i}__old"), format!("f_pad__{i}__new"))),
            );
            remap.push((b.to_string(), c.to_string()));
            assert!(remap.len() > CHUNK, "the chain must span two read chunks");

            repoint_inbound_edges(&pool, &remap).await;

            let mut targets = edge_targets(&pool, CODEBASE.calls_edges).await;
            targets.sort();
            assert_eq!(
                targets,
                vec![
                    format!("{}/{}", CODEBASE.symbols, b),
                    format!("{}/{}", CODEBASE.symbols, c),
                ],
                "a chain split across chunks must still send each edge to its own \
                 symbol; both on the last key means a write landed between reads"
            );
        })
        .await
    }

    async fn count_all(pool: &ArangoPool, col: &str) -> u64 {
        let aql = "FOR d IN @@col COLLECT WITH COUNT INTO n RETURN n";
        hades_core::db::query::query_single(
            pool,
            aql,
            Some(&json!({ "@col": col })),
            ExecutionTarget::Reader,
        )
        .await
        .ok()
        .flatten()
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
    }

    async fn edge_keys(pool: &ArangoPool, col: &str) -> Vec<String> {
        rows_of(pool, "FOR e IN @@col SORT e._key RETURN e._key", col).await
    }

    async fn edge_targets(pool: &ArangoPool, col: &str) -> Vec<String> {
        rows_of(pool, "FOR e IN @@col RETURN e._to", col).await
    }

    async fn rows_of(pool: &ArangoPool, aql: &str, col: &str) -> Vec<String> {
        hades_core::db::query::query(
            pool,
            aql,
            Some(&json!({ "@col": col })),
            None,
            false,
            ExecutionTarget::Reader,
        )
        .await
        .map(|r| {
            r.results
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
    }

    async fn dangling_in(pool: &ArangoPool, col: &str) -> u64 {
        let aql = "FOR e IN @@col FILTER DOCUMENT(e._to) == null \
                   COLLECT WITH COUNT INTO n RETURN n";
        hades_core::db::query::query_single(
            pool,
            aql,
            Some(&json!({ "@col": col })),
            ExecutionTarget::Reader,
        )
        .await
        .ok()
        .flatten()
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
    }

    fn sym(name: &str, line: u64, key: &str) -> (String, u64, String) {
        (name.to_string(), line, key.to_string())
    }

    fn written(name: &str, line: u64, key: &str) -> Value {
        json!({ "qualified_name": name, "start_line": line, "_key": key })
    }

    /// A symbol that moved without being renamed is paired with its replacement.
    ///
    /// The #9 case: a comment grows above a symbol, its definition line moves,
    /// `symbol_key` hashes the line, and a dependent that was skipped still
    /// names the old key.
    #[test]
    fn a_moved_symbol_is_paired_with_its_new_key() {
        let before = vec![
            sym("first", 2, "f__first__aaa"),
            sym("target", 8, "f__target__bbb"),
        ];
        let after = vec![
            written("first", 2, "f__first__aaa"),
            written("target", 14, "f__target__ccc"),
        ];
        let pairs = pair_moved_symbol_keys(&before, &after);
        assert_eq!(
            pairs,
            vec![("f__target__bbb".to_string(), "f__target__ccc".to_string())],
            "only the symbol whose key changed is paired"
        );
    }

    /// A renamed symbol is NOT paired, so its dependents dangle honestly.
    ///
    /// Re-pointing here would silently attach a dependency to a definition the
    /// author did not write, which is worse than the dangling edge it replaces.
    #[test]
    fn a_renamed_symbol_is_not_paired() {
        let before = vec![sym("old_name", 4, "f__old_name__aaa")];
        let after = vec![written("new_name", 4, "f__new_name__bbb")];
        assert!(
            pair_moved_symbol_keys(&before, &after).is_empty(),
            "a rename must not be re-pointed: the name is gone, not moved"
        );
    }

    /// When a name's count changes, position no longer identifies a symbol.
    ///
    /// Three `Config::new` become two and the survivors shift up. Pairing by
    /// position would attach a dependent to a different definition that happens
    /// to sit where the old one did. 618 groups in one real corpus share a
    /// qualified name, so this is the common shape, not a corner.
    #[test]
    fn a_name_whose_count_changed_is_not_paired() {
        let before = vec![
            sym("Config::new", 10, "f__Config__new__a"),
            sym("Config::new", 20, "f__Config__new__b"),
            sym("Config::new", 30, "f__Config__new__c"),
        ];
        let after = vec![
            written("Config::new", 10, "f__Config__new__a"),
            written("Config::new", 25, "f__Config__new__d"),
        ];
        assert!(
            pair_moved_symbol_keys(&before, &after).is_empty(),
            "an ambiguous set must be left alone, not guessed at"
        );
    }

    /// Same count, all moved: each is paired in line order.
    #[test]
    fn same_named_symbols_pair_in_line_order() {
        let before = vec![
            sym("Wire::id", 10, "f__Wire__id__a"),
            sym("Wire::id", 20, "f__Wire__id__b"),
        ];
        let after = vec![
            written("Wire::id", 16, "f__Wire__id__x"),
            written("Wire::id", 26, "f__Wire__id__y"),
        ];
        let mut pairs = pair_moved_symbol_keys(&before, &after);
        pairs.sort();
        assert_eq!(
            pairs,
            vec![
                ("f__Wire__id__a".to_string(), "f__Wire__id__x".to_string()),
                ("f__Wire__id__b".to_string(), "f__Wire__id__y".to_string()),
            ],
            "the first of the pair maps to the first, by line"
        );
    }

    /// A file whose symbols did not move produces no work.
    #[test]
    fn an_unmoved_file_pairs_nothing() {
        let before = vec![sym("a", 1, "f__a__k"), sym("b", 9, "f__b__k")];
        let after = vec![written("a", 1, "f__a__k"), written("b", 9, "f__b__k")];
        assert!(pair_moved_symbol_keys(&before, &after).is_empty());
    }

    /// A first ingest has nothing to pair against.
    #[test]
    fn a_new_file_pairs_nothing() {
        assert!(pair_moved_symbol_keys(&[], &[written("a", 1, "f__a__k")]).is_empty());
    }

    /// The incremental gate reads `content_hash`, not `symbol_hash` (#7).
    ///
    /// The bug this guards: a comment-only edit leaves every symbol *name*
    /// identical, so the name-only `symbol_hash` matched and the file was
    /// skipped while its stored chunks kept text the source had retired. A
    /// corpus served that retired text through semantic search as current.
    ///
    /// Asserted at the gate rather than through a full ingest, because that is
    /// where the decision is made and a full ingest needs an embedder.
    #[tokio::test]
    async fn preserved_symbols_resolve_targets_without_regenerating_outgoing_calls() {
        with_temp_db("preserved_targets", Fixtures::Codebase, |pool| async move {
            let namespace = "fixture";
            let file_key = keys::scoped_file_key(namespace, "provider.py");
            let target_key = keys::symbol_key(&file_key, "target", 3);
            pool.writer()
                .post(
                    "document/codebase_files",
                    &json!({"_key":file_key,"analysis_tier":"semantic"}),
                )
                .await
                .unwrap();
            pool.writer().post("document/codebase_symbols", &json!({
                "_key":target_key,"file_key":file_key,"name":"target","qualified_name":"target",
                "start_line":3,"end_line":4,"kind":"callable",
                "metadata":{"calls":[{"name":"caller","qualified_name":"caller"}]}
            })).await.unwrap();
            let revision = super::super::codebase_persist::revision(pool.writer(), &file_key)
                .await
                .unwrap();
            let mut imports = ImportContext::default();
            collect_preserved_targets(
                &pool,
                &file_key,
                revision.as_deref(),
                "provider.py",
                Some(Language::Python),
                &mut imports,
            )
            .await
            .unwrap();
            imports.python_file_symbols.insert(
                "consumer.py".into(),
                vec![Symbol {
                    name: "caller".into(),
                    kind: SymbolKind::Function,
                    start_line: 1,
                    end_line: 2,
                    metadata: json!({"calls":[{"name":"target","qualified_name":"target"}]}),
                }],
            );
            let bare = build_python_symbol_index_scoped(&imports.python_file_symbols, namespace);
            let qualified =
                python_calls::build_qualified_index_scoped(&imports.python_file_symbols, namespace);
            let edges = python_calls::resolve_python_calls_scoped(
                &imports.python_file_symbols,
                &qualified,
                &bare,
                namespace,
            );
            assert_eq!(
                edges.len(),
                1,
                "preserved outgoing call metadata must not be replayed"
            );
            assert_eq!(edges[0]["_to"], format!("codebase_symbols/{target_key}"));
            assert_eq!(
                imports.committed_revisions.get(&file_key),
                revision.as_ref()
            );
            pool.writer()
                .patch(
                    &format!("document/codebase_files/{file_key}"),
                    &json!({"changed":true}),
                )
                .await
                .unwrap();
            assert!(
                collect_preserved_targets(
                    &pool,
                    &file_key,
                    revision.as_deref(),
                    "provider.py",
                    Some(Language::Python),
                    &mut ImportContext::default()
                )
                .await
                .is_err()
            );
        })
        .await;
    }

    #[tokio::test]
    async fn explicit_fallback_recovery_clears_pending_only_after_commit() {
        with_temp_db("fallback_pending", Fixtures::Codebase, |pool| async move {
            let config = HadesConfig::default();
            let tree = tempfile::tempdir().unwrap();
            let path = tree.path().join("file.py");
            std::fs::write(&path, "def target():\n    return 1\n").unwrap();
            let mut imports = ImportContext::default();
            ingest_file(
                &pool,
                None,
                &config,
                &path,
                "file.py",
                None,
                &mut imports,
                None,
                false,
                false,
                false,
                None,
                "",
                &None,
                Role::Tree,
            )
            .await
            .unwrap();
            let key = keys::scoped_file_key("", "file.py");
            let document = format!("document/codebase_files/{key}");
            let before = pool.reader().get(&document).await.unwrap();
            assert_eq!(before["relationships_pending"], true);
            let rejected = ingest_unparsed_file(
                &pool,
                None,
                &config,
                None,
                &path,
                "file.py",
                Some("python"),
                "fixture analyzer unavailable",
                false,
                false,
                "",
                &None,
                Role::Tree,
            )
            .await;
            assert!(
                rejected.is_err(),
                "incomplete higher-fidelity data must not silently skip"
            );
            pool.writer().put("collection/codebase_chunks/properties", &json!({
                "schema":{"level":"strict","rule":{"type":"object","required":["fault_marker"]}}
            })).await.unwrap();
            assert!(
                ingest_unparsed_file(
                    &pool,
                    None,
                    &config,
                    None,
                    &path,
                    "file.py",
                    Some("python"),
                    "fixture analyzer unavailable",
                    false,
                    true,
                    "",
                    &None,
                    Role::Tree,
                )
                .await
                .is_err()
            );
            assert_eq!(pool.reader().get(&document).await.unwrap(), before);
            pool.writer()
                .put(
                    "collection/codebase_chunks/properties",
                    &json!({"schema":null}),
                )
                .await
                .unwrap();
            let recovered = ingest_unparsed_file(
                &pool,
                None,
                &config,
                None,
                &path,
                "file.py",
                Some("python"),
                "fixture analyzer unavailable",
                false,
                true,
                "",
                &None,
                Role::Tree,
            )
            .await
            .unwrap();
            assert!(recovered.success && recovered.skipped != Some(true));
            let after = pool.reader().get(&document).await.unwrap();
            assert_eq!(after["relationships_pending"], false);
            assert_eq!(after["analysis_tier"], "text");
            assert_eq!(
                crud::count_collection(&pool, CODEBASE.symbols)
                    .await
                    .unwrap(),
                0
            );
            let repeated = ingest_unparsed_file(
                &pool,
                None,
                &config,
                None,
                &path,
                "file.py",
                Some("python"),
                "fixture analyzer unavailable",
                false,
                true,
                "",
                &None,
                Role::Tree,
            )
            .await
            .unwrap();
            assert_eq!(repeated.skipped, Some(true));
        })
        .await;
    }

    #[tokio::test]
    async fn pending_relationships_cannot_be_skipped_or_silently_downgraded() {
        with_temp_db("pending_gate", Fixtures::Codebase, |pool| async move {
            pool.writer()
                .post(
                    "document/codebase_files",
                    &json!({
                        "_key":"pending", "content_hash":"same", "analysis_tier":"semantic",
                        "relationships_pending":true, "chunk_count":1, "embedding_count":1
                    }),
                )
                .await
                .unwrap();
            assert_eq!(
                check_unchanged(&pool, "pending", "same", true)
                    .await
                    .unwrap(),
                Some(false)
            );
            let error =
                preserve_higher_fidelity(&pool, "pending", AnalysisTier::Structural, false, false)
                    .await
                    .unwrap_err();
            assert!(error.to_string().contains("relationship recovery requires"));
            assert!(
                !preserve_higher_fidelity(&pool, "pending", AnalysisTier::Structural, true, false)
                    .await
                    .unwrap()
            );
        })
        .await;
    }

    #[tokio::test]
    async fn the_gate_reads_content_hash_not_symbol_hash() {
        with_temp_db("gate", Fixtures::Codebase, |pool| async move {
            let fkey = "issue7__gate__lib_rs";
            // A file as stored by a previous run.
            let stored = json!({
                "_key": fkey,
                "path": "src/lib.rs",
                "kind": "file",
                "symbol_hash": "names-did-not-move",
                "content_hash": "the-old-bytes",
                "chunk_count": 2,
                "embedding_count": 2,
            });
            crud::insert_documents(&pool, CODEBASE.files, &[stored], true)
                .await
                .expect("store fixture file node");

            // The comment-only edit: same symbol names, different bytes. The
            // gate must refuse to skip.
            assert_eq!(
                check_unchanged(&pool, fkey, "the-new-bytes", true)
                    .await
                    .expect("gate query"),
                Some(false),
                "a file whose content changed must be re-processed, even though \
                 its symbol names are identical -- this is #7"
            );

            // And an untouched file must still skip, or incrementality is gone.
            assert_eq!(
                check_unchanged(&pool, fkey, "the-old-bytes", true)
                    .await
                    .expect("gate query"),
                Some(true),
                "an unchanged file must still skip"
            );
        })
        .await
    }

    /// Uses a disposable database, including cleanup after assertion failures.
    #[tokio::test]
    async fn test_stamped_go_node_is_reingestable_but_still_guarded() {
        with_temp_db("stamped", Fixtures::Codebase, |pool| async move {
            let config = HadesConfig::default();
            let pid = std::process::id();
            let dir = TempDir::new().unwrap();
            let path = dir.path().join("stamped.go");
            let rel_path = format!("__hades_test193_{pid}/stamped.go");
            let fkey = keys::file_key(&rel_path);
            cleanup_fixture(&pool, &fkey).await;

            // A real Go module: `reenrichment_hatch` requires one, because
            // `group_files_by_go_module` drops module-less files and gopls would
            // never be handed this file otherwise.
            fs::write(dir.path().join("go.mod"), "module example.com/fixture\n").unwrap();
            fs::write(
                &path,
                "package fixture\n\nfunc Stamped(input uint64) uint64 { return input + 1 }\n",
            )
            .unwrap();

            // First ingest: Go has no per-file semantic analyzer, so this lands at
            // `structural` with a tree-sitter serialized digest.
            let mut imports = ImportContext::default();
            let first = ingest_file(
                &pool,
                None,
                &config,
                &path,
                &rel_path,
                None,
                &mut imports,
                None,
                false,
                false,
                false,
                None,
                "",
                &None,
                Role::Tree,
            )
            .await
            .expect("first ingest failed");
            assert!(
                first.skipped.is_none_or(|s| !s),
                "first ingest must not skip (error: {:?})",
                first.error
            );

            super::super::codebase_persist::store_relationships(
                &pool,
                std::mem::take(&mut imports.committed_revisions),
                Vec::new(),
                Vec::new(),
            )
            .await
            .expect("complete fixture relationship stage");

            // Reproduce the pre-fix state: the old `store_lsp_extractions` stamped
            // the file node `semantic` while leaving `symbol_hash` tree-sitter's.
            upsert_merge_file_node(
                &pool,
                &fkey,
                json!({ "analysis_tier": "semantic", "analyzer": "gopls" }),
            )
            .await
            .expect("failed to stamp fixture node");

            // The bug: with gopls scheduled, this returned skipped regardless of
            // `--force`, because the guard runs ahead of the force check.
            let mut imports = ImportContext::default();
            let released = ingest_file(
                &pool,
                None,
                &config,
                &path,
                &rel_path,
                None,
                &mut imports,
                None,
                true,
                false,
                true,
                None,
                "",
                &None,
                Role::Tree,
            )
            .await
            .expect("re-ingest with gopls scheduled failed");
            assert!(
                released.skipped.is_none_or(|s| !s),
                "a stamped .go node must be re-ingestable when the gopls phase will \
             re-enrich it (error: {:?})",
                released.error
            );

            super::super::codebase_persist::store_relationships(
                &pool,
                std::mem::take(&mut imports.committed_revisions),
                Vec::new(),
                Vec::new(),
            )
            .await
            .expect("complete fixture relationship stage");

            // And the guard must still hold when nothing will restore the purge —
            // re-stamp, then re-ingest with no gopls phase scheduled.
            upsert_merge_file_node(
                &pool,
                &fkey,
                json!({ "analysis_tier": "semantic", "analyzer": "gopls" }),
            )
            .await
            .expect("failed to re-stamp fixture node");
            let mut imports = ImportContext::default();
            let preserved = ingest_file(
                &pool,
                None,
                &config,
                &path,
                &rel_path,
                None,
                &mut imports,
                None,
                true,
                false,
                false,
                None,
                "",
                &None,
                Role::Tree,
            )
            .await
            .expect("re-ingest without gopls failed");
            assert_eq!(
                preserved.skipped,
                Some(true),
                "with no re-enrichment scheduled the fidelity guard must still \
             preserve (error: {:?})",
                preserved.error
            );

            cleanup_fixture(&pool, &fkey).await;
        })
        .await;
    }

    /// A re-ingest that produces *fewer* chunks than the previous run must not
    /// leave the old high-index chunk docs behind (#159).
    ///
    /// Chunk inserts are overwrite-by-key, so without an explicit delete the
    /// parsed path kept chunks `N+1..M` from the longer previous version
    /// forever — inflating `chunk_count` and stranding chunks that reference
    /// symbols the pre-write purge had already removed. `--force` could not
    /// clear them, so the graph never converged.
    ///
    /// Runs for every parsed language that owns the parsed path, so a future
    /// language added to `Language` inherits the coverage.
    ///
    /// Requires ArangoDB (skips if the socket is absent, per the integration
    /// test convention). Uses a PID-suffixed fixture path so its keys never
    /// collide with real data, and removes every document it wrote.
    #[tokio::test]
    async fn test_reingest_shrinking_file_leaves_no_orphan_chunks() {
        with_temp_db("shrink", Fixtures::Codebase, |pool| async move {
            let config = HadesConfig::default();
            let pid = std::process::id();

            // (extension, long source generator, short source) per parsed language.
            let cases: Vec<(&str, String, &str)> = vec![
                (
                    "rs",
                    (0..40)
                        .map(|i| {
                            format!(
                                "/// Padded documentation for generated function {i}, long enough \
                             that the chunker emits several chunks for this file.\n\
                             pub fn generated_{i}(input: u64) -> u64 {{\n\
                             \x20   let mut acc = input;\n\
                             \x20   for step in 0..{i}u64 {{ acc = acc.wrapping_add(step); }}\n\
                             \x20   acc\n\
                             }}\n\n"
                            )
                        })
                        .collect(),
                    "pub fn only() -> u64 { 1 }\n",
                ),
                (
                    "go",
                    std::iter::once("package fixture\n\n".to_string())
                        .chain((0..40).map(|i| {
                            format!(
                                "// Padded documentation for generated function {i}, long enough \
                             that the chunker emits several chunks for this file.\n\
                             func Generated{i}(input uint64) uint64 {{\n\
                             \x20   acc := input\n\
                             \x20   for step := 0; step < {i}; step++ {{ acc += uint64(step) }}\n\
                             \x20   return acc\n\
                             }}\n\n"
                            )
                        }))
                        .collect(),
                    "package fixture\n\nfunc Only() uint64 { return 1 }\n",
                ),
            ];

            for (ext, long_src, short_src) in cases {
                let dir = TempDir::new().unwrap();
                let path = dir.path().join(format!("shrink.{ext}"));
                let rel_path = format!("__hades_test159_{pid}/shrink.{ext}");
                let fkey = keys::file_key(&rel_path);

                // Start clean in case this PID's fixture somehow survived.
                cleanup_fixture(&pool, &fkey).await;

                fs::write(&path, &long_src).unwrap();
                let mut imports = ImportContext::default();
                let first = ingest_file(
                    &pool,
                    None,
                    &config,
                    &path,
                    &rel_path,
                    None,
                    &mut imports,
                    None,
                    false,
                    false,
                    false,
                    None,
                    "",
                    &None,
                    Role::Tree,
                )
                .await
                .unwrap_or_else(|e| panic!("first ingest failed for .{ext}: {e}"));
                let after_first = count_by_file_key(&pool, CODEBASE.chunks, &fkey).await;
                assert!(
                    after_first > 1,
                    ".{ext} fixture must produce multiple chunks to exercise the shrink case, \
                 got {after_first}"
                );
                assert_eq!(
                    first.num_chunks.unwrap_or(0) as u64,
                    after_first,
                    ".{ext} first ingest: reported chunk count must match stored docs"
                );

                fs::write(&path, short_src).unwrap();
                let mut imports = ImportContext::default();
                let second = ingest_file(
                    &pool,
                    None,
                    &config,
                    &path,
                    &rel_path,
                    None,
                    &mut imports,
                    None,
                    true,
                    false,
                    false,
                    None,
                    "",
                    &None,
                    Role::Tree,
                )
                .await
                .unwrap_or_else(|e| panic!("second ingest failed for .{ext}: {e}"));
                let after_second = count_by_file_key(&pool, CODEBASE.chunks, &fkey).await;

                // The regression: without the delete, after_second would still equal
                // after_first, because overwrite-by-key only rewrote 0..N.
                assert!(
                    after_second < after_first,
                    ".{ext} shrinking re-ingest left orphan chunks: {after_first} before, \
                 {after_second} after (#159)"
                );
                assert_eq!(
                    second.num_chunks.unwrap_or(0) as u64,
                    after_second,
                    ".{ext} second ingest: reported chunk count must match stored docs (#159)"
                );

                // No chunk may reference a symbol the purge removed (validate #7).
                let dangling = {
                    let aql = "FOR c IN @@chunks FILTER c.file_key == @fk \
                           FOR s IN (c.symbols || []) \
                           FILTER DOCUMENT(CONCAT(@syms_name, '/', s)) == null \
                           COLLECT WITH COUNT INTO n RETURN n";
                    let bind = json!({
                        "@chunks": CODEBASE.chunks,
                        "syms_name": CODEBASE.symbols,
                        "fk": fkey,
                    });
                    hades_core::db::query::query_single(
                        &pool,
                        aql,
                        Some(&bind),
                        ExecutionTarget::Reader,
                    )
                    .await
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                };
                assert_eq!(
                    dangling, 0,
                    ".{ext} chunks reference removed symbols (#159)"
                );

                cleanup_fixture(&pool, &fkey).await;
            }
        })
        .await;
    }

    #[test]
    fn test_unparsed_language_label() {
        assert_eq!(unparsed_language_label("core/kernels/adamw.cu"), "cuda");
        assert_eq!(unparsed_language_label("k.cuh"), "cuda");
        assert_eq!(unparsed_language_label("src/foo.cpp"), "cpp");
        assert_eq!(unparsed_language_label("a/b.h"), "c");
        assert_eq!(unparsed_language_label("notes.txt"), "other");
        assert_eq!(unparsed_language_label("Makefile"), "other");
    }

    #[test]
    fn test_analysis_fidelity_is_monotonic_without_explicit_downgrade() {
        assert!(should_preserve_tier(
            Some(AnalysisTier::Semantic),
            AnalysisTier::Structural,
            false,
            false
        ));
        assert!(should_preserve_tier(
            Some(AnalysisTier::Structural),
            AnalysisTier::Text,
            false,
            false
        ));
        assert!(!should_preserve_tier(
            Some(AnalysisTier::Semantic),
            AnalysisTier::Structural,
            true,
            false
        ));
        assert!(!should_preserve_tier(
            Some(AnalysisTier::Structural),
            AnalysisTier::Semantic,
            false,
            false
        ));
    }

    /// #193: a language whose semantic artifacts come from a post-loop LSP phase
    /// must not be pinned against re-ingest by its own enrichment.
    ///
    /// Go can only ever offer `Structural` from `ingest_file`, so once a node was
    /// stamped `Semantic` the guard fired on every subsequent run and skipped the
    /// file permanently — `--force` included, since the guard runs ahead of it.
    /// When the gopls phase will re-enrich in this same run, the purge it was
    /// protecting is undone immediately, so preserving buys nothing.
    #[test]
    fn test_pending_lsp_reenrichment_releases_the_fidelity_guard() {
        assert!(!should_preserve_tier(
            Some(AnalysisTier::Semantic),
            AnalysisTier::Structural,
            false,
            true
        ));

        // Without a scheduled phase the guard still holds: a C++ node whose
        // libclang analysis is gone has nothing to restore it this run.
        assert!(should_preserve_tier(
            Some(AnalysisTier::Semantic),
            AnalysisTier::Structural,
            false,
            false
        ));
    }

    /// The hatch must never release a raw-text write, whatever the caller says.
    ///
    /// `Text` is only reached when the semantic analyzer *and* tree-sitter both
    /// failed, and a file that defeated tree-sitter defeats the LSP phase too —
    /// so the premise the hatch rests on ("re-enrichment undoes the purge") is
    /// false exactly there. Left to the caller, this cost a silent, permanent
    /// loss of structure for a partially-written `.go` file.
    #[test]
    fn test_hatch_never_releases_a_raw_text_downgrade() {
        for stored in [AnalysisTier::Semantic, AnalysisTier::Structural] {
            assert!(
                should_preserve_tier(Some(stored), AnalysisTier::Text, false, true),
                "incoming Text must be preserved against stored {stored:?} even with \
                 re-enrichment scheduled"
            );
        }

        // An explicit downgrade is still the operator's call to make.
        assert!(!should_preserve_tier(
            Some(AnalysisTier::Semantic),
            AnalysisTier::Text,
            true,
            true
        ));
    }

    /// The hatch is Go-only, keyed on the file's own extension.
    ///
    /// Rust must never get it: `rust_ast` produces `Semantic` per file and
    /// rust-analyzer only augments, so releasing the guard would let a source
    /// file `syn` cannot parse fall to tree-sitter and overwrite good semantic
    /// artifacts nothing would restore.
    ///
    /// Calls the production predicate rather than restating it, so changing the
    /// rule breaks this test instead of leaving it asserting a private copy.
    #[test]
    fn test_reenrichment_hatch_is_go_only() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("go.mod"), "module example.com/x\n").unwrap();
        let go = dir.path().join("handler.go");
        fs::write(&go, "package x\n").unwrap();

        assert!(reenrichment_hatch(&go, "internal/server/handler.go", true));
        assert!(
            !reenrichment_hatch(&go, "internal/server/handler.go", false),
            "no gopls phase scheduled means nothing will re-supply the purge"
        );

        for rel in ["src/lib.rs", "pkg/mod.py", "src/engine.cpp", "src/util.h"] {
            let other = dir.path().join(rel.rsplit('/').next().unwrap());
            fs::write(&other, "x\n").unwrap();
            assert!(
                !reenrichment_hatch(&other, rel, true),
                "{rel} has a per-file semantic analyzer and must keep the guard"
            );
        }
    }

    /// A `.go` file in no Go module must NOT get the hatch (#194 review).
    ///
    /// `group_files_by_go_module` silently drops paths with no `go.mod`/`go.work`
    /// ancestor, so gopls is never handed them. They land in neither
    /// `workspaces` nor `workspaces_attempted`, which means the caller's
    /// partial-failure check cannot see them either — releasing the guard would
    /// purge their stored enrichment with nothing to restore it and nothing to
    /// report it.
    #[test]
    fn test_hatch_requires_a_resolvable_go_module() {
        let dir = TempDir::new().unwrap();
        let orphan = dir.path().join("stray.go");
        fs::write(&orphan, "package x\n").unwrap();
        assert!(
            !reenrichment_hatch(&orphan, "stray.go", true),
            "a .go file gopls will never be handed must keep the guard"
        );

        // Same file, once the module it belongs to exists.
        fs::write(dir.path().join("go.mod"), "module example.com/x\n").unwrap();
        assert!(
            reenrichment_hatch(&orphan, "stray.go", true),
            "with a module root present the phase will attempt it"
        );
    }

    /// `--language go` must not hand the hatch to the whole tree.
    ///
    /// The flag forces how a file is *parsed*; it cannot make gopls able to
    /// re-enrich a `.rs` or `.py` file. Keying the hatch on `ingest_file`'s
    /// resolved language got this backwards, because that value IS the override
    /// -- every file resolved to Go and every file lost the guard, with only the
    /// Go grammar's recovery heuristic standing between that and a silent
    /// overwrite of semantic artifacts gopls cannot rebuild.
    #[test]
    fn test_language_override_cannot_widen_the_hatch() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("go.mod"), "module example.com/x\n").unwrap();

        // The predicate never sees the override, so there is nothing to widen.
        for rel in ["lib.rs", "mod.py", "engine.cpp"] {
            let p = dir.path().join(rel);
            fs::write(&p, "x\n").unwrap();
            assert!(
                !reenrichment_hatch(&p, rel, true),
                "{rel} must keep the guard even on a `--language go` run"
            );
        }
        let go = dir.path().join("main.go");
        fs::write(&go, "package main\n").unwrap();
        assert!(
            reenrichment_hatch(&go, "cmd/main.go", true),
            "a real Go file still gets the hatch"
        );
    }

    #[test]
    fn test_only_semantic_languages_use_dedicated_edge_resolvers() {
        for language in [Language::Rust, Language::Python, Language::Cpp] {
            assert!(uses_semantic_relationship_resolver(
                language,
                AnalysisTier::Semantic
            ));
            assert!(!uses_semantic_relationship_resolver(
                language,
                AnalysisTier::Structural
            ));
        }
        assert!(!uses_semantic_relationship_resolver(
            Language::Go,
            AnalysisTier::Semantic
        ));
    }

    #[test]
    fn test_discover_files_unparsed_ext() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("shader.wgsl"), "fn main() {}\n").unwrap();
        fs::write(dir.path().join("shader.vert"), "void main() {}\n").unwrap();
        fs::write(dir.path().join("app.py"), "x = 1\n").unwrap();
        fs::write(dir.path().join("readme.md"), "# hi\n").unwrap();

        // Without the allowlist: only the .py is picked up.
        let files = discover_files(dir.path(), None, &HashSet::new()).unwrap();
        assert_eq!(files.len(), 1);

        // Explicitly allowlisted extensions are ingested as raw text.
        let allow: HashSet<String> = ["wgsl", "vert"].iter().map(|s| s.to_string()).collect();
        let files = discover_files(dir.path(), None, &allow).unwrap();
        assert_eq!(files.len(), 3);
    }

    #[test]
    fn test_discover_files_unparsed_single_file() {
        let dir = TempDir::new().unwrap();
        let shader = dir.path().join("backward.wgsl");
        fs::write(&shader, "fn main() {}\n").unwrap();

        // Single unparsed file is rejected without the allowlist...
        assert!(discover_files(&shader, None, &HashSet::new()).is_err());
        // ...and accepted with it.
        let allow: HashSet<String> = ["wgsl"].iter().map(|s| s.to_string()).collect();
        let files = discover_files(&shader, None, &allow).unwrap();
        assert_eq!(files.len(), 1);
    }

    #[test]
    fn test_discover_files_single() {
        let dir = TempDir::new().unwrap();
        let py_file = dir.path().join("test.py");
        fs::write(&py_file, "x = 1\n").unwrap();

        let files = discover_files(&py_file, None, &HashSet::new()).unwrap();
        assert_eq!(files.len(), 1);
    }

    #[test]
    fn test_discover_files_directory() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.py"), "x = 1\n").unwrap();
        fs::write(dir.path().join("b.rs"), "fn main() {}\n").unwrap();
        fs::write(dir.path().join("c.go"), "package demo\n").unwrap();
        fs::write(dir.path().join("d.cpp"), "void run() {}\n").unwrap();
        fs::write(dir.path().join("readme.md"), "# hi\n").unwrap();

        let files = discover_files(dir.path(), None, &HashSet::new()).unwrap();
        assert_eq!(files.len(), 4); // all registered languages, not .md
    }

    #[test]
    fn test_discover_files_skips_dirs() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.py"), "x = 1\n").unwrap();
        let git_dir = dir.path().join(".git");
        fs::create_dir(&git_dir).unwrap();
        fs::write(git_dir.join("config.py"), "x = 1\n").unwrap();
        let pycache = dir.path().join("__pycache__");
        fs::create_dir(&pycache).unwrap();
        fs::write(pycache.join("mod.py"), "x = 1\n").unwrap();

        let files = discover_files(dir.path(), None, &HashSet::new()).unwrap();
        assert_eq!(files.len(), 1); // only a.py
    }

    #[test]
    fn test_discover_files_includes_extensionless_shebang_scripts() {
        let dir = tempfile::tempdir().unwrap();
        // Extensionless shell script: `--unparsed-ext` is extension-keyed and so
        // can never name this file (#183).
        fs::write(dir.path().join("deploy-thing"), "#!/bin/bash\necho hi\n").unwrap();
        // Extensionless Python script: should be recognized as Python.
        fs::write(dir.path().join("runner"), "#!/usr/bin/env python3\nx = 1\n").unwrap();
        // Extensionless non-script: no shebang, stays out.
        fs::write(dir.path().join("NOTES"), "just prose\n").unwrap();

        let d = discover_files_detailed(dir.path(), None, &HashSet::new()).unwrap();
        let names: Vec<String> = d
            .files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert!(names.contains(&"deploy-thing".to_string()), "got {names:?}");
        assert!(names.contains(&"runner".to_string()), "got {names:?}");
        assert!(!names.contains(&"NOTES".to_string()), "got {names:?}");

        // And the one that stayed out is REPORTED, not silently dropped.
        let unhandled: Vec<&str> = d.unhandled.iter().map(|u| u.reason).collect();
        assert_eq!(d.unhandled.len(), 1, "{:?}", d.unhandled);
        assert_eq!(unhandled[0], "no extension and no shebang");
    }

    #[test]
    fn test_shebang_sniffing_is_extensionless_only() {
        let dir = tempfile::tempdir().unwrap();
        // An extension-bearing script must NOT be admitted by the shebang path:
        // the ingest loop only sniffs extensionless files, so admitting it here
        // would pass discovery and then fail with "cannot detect language"
        // instead of the actionable unsupported-file-type bail.
        let with_ext = dir.path().join("deploy.sh");
        fs::write(&with_ext, "#!/bin/bash\necho hi\n").unwrap();
        assert!(shebang_of(&with_ext).is_none());

        let without_ext = dir.path().join("deploy-thing");
        fs::write(&without_ext, "#!/bin/bash\necho hi\n").unwrap();
        assert!(shebang_of(&without_ext).is_some());
    }

    #[test]
    fn test_discover_files_reports_unhandled_extensions() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.py"), "x = 1\n").unwrap();
        fs::write(dir.path().join("data.json"), "{}\n").unwrap();
        fs::write(dir.path().join("Config.toml"), "k = 1\n").unwrap();

        let d = discover_files_detailed(dir.path(), None, &HashSet::new()).unwrap();
        assert_eq!(d.files.len(), 1, "only the .py is handled");
        // The two unhandled files are counted with a reason rather than falling
        // outside drift's notion of source entirely — that silence was the bug.
        assert_eq!(d.unhandled.len(), 2, "{:?}", d.unhandled);
        assert!(
            d.unhandled
                .iter()
                .all(|u| u.reason == "no handler for extension")
        );
    }

    #[test]
    fn test_discover_files_language_override() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("script"), "x = 1\n").unwrap(); // no extension

        // Without override: no files found.
        let files = discover_files(dir.path(), None, &HashSet::new()).unwrap();
        assert_eq!(files.len(), 0);

        // With override: extensionless file is included.
        let files = discover_files(dir.path(), Some(Language::Python), &HashSet::new()).unwrap();
        assert_eq!(files.len(), 1);
    }

    #[test]
    fn test_discover_files_override_excludes_non_source() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("script"), "x = 1\n").unwrap(); // no extension — included
        fs::write(dir.path().join("readme.md"), "# hi\n").unwrap(); // has extension — excluded
        fs::write(dir.path().join("data.json"), "{}").unwrap(); // has extension — excluded
        fs::write(dir.path().join("real.py"), "x = 1\n").unwrap(); // recognized — included

        let files = discover_files(dir.path(), Some(Language::Python), &HashSet::new()).unwrap();
        assert_eq!(files.len(), 2); // script + real.py, not readme.md or data.json
    }

    /// Helper to create a Python import symbol for tests.
    fn make_import_sym(name: &str, import_type: &str, module: &str) -> Symbol {
        let mut metadata = json!({ "type": import_type, "module": module });
        if import_type == "from_import" {
            metadata["original_name"] = json!(name);
        }
        Symbol {
            name: name.to_string(),
            kind: SymbolKind::Import,
            start_line: 1,
            end_line: 1,
            metadata,
        }
    }

    /// Helper to create a definition symbol for tests.
    fn make_def_sym(name: &str, kind: SymbolKind) -> Symbol {
        Symbol {
            name: name.to_string(),
            kind,
            start_line: 1,
            end_line: 10,
            metadata: json!({}),
        }
    }

    #[test]
    fn primitive_bare_call_index_excludes_impl_targets() {
        let namespace = "/fixture";
        let files = HashMap::from([
            (
                "00_impl.py".to_owned(),
                vec![make_def_sym("Store", SymbolKind::Impl)],
            ),
            (
                "store.py".to_owned(),
                vec![make_def_sym("Store", SymbolKind::Struct)],
            ),
            (
                "main.py".to_owned(),
                vec![Symbol {
                    name: "caller".into(),
                    kind: SymbolKind::Function,
                    start_line: 1,
                    end_line: 2,
                    metadata: json!({"calls":[{"name":"Store","qualified_name":"alias.Store"}]}),
                }],
            ),
        ]);
        let bare = build_python_symbol_index_scoped(&files, namespace);
        assert_eq!(bare["Store"].len(), 1);
        let edges =
            python_calls::resolve_python_calls_scoped(&files, &HashMap::new(), &bare, namespace);
        let key = keys::symbol_key(&keys::scoped_file_key(namespace, "store.py"), "Store", 1);
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0]["_to"], format!("codebase_symbols/{key}"));
    }

    #[test]
    fn python_import_target_must_belong_to_requested_module() {
        let namespace = "/fixture/repository";
        let mut observations = Vec::new();
        for (module, defines_requested, expected_target) in [
            ("external_package", false, None),
            ("config", false, Some(("config.py", false))),
            ("config", true, Some(("config.py", true))),
        ] {
            let imports = HashMap::from([(
                "app.py".to_owned(),
                vec![make_import_sym("Config", "from_import", module)],
            )]);
            let mut files = HashMap::from([
                ("app.py".to_owned(), vec![]),
                (
                    "unrelated.py".to_owned(),
                    vec![make_def_sym("Config", SymbolKind::Class)],
                ),
                ("config.py".to_owned(), vec![]),
            ]);
            if defines_requested {
                files
                    .get_mut("config.py")
                    .unwrap()
                    .push(make_def_sym("Config", SymbolKind::Class));
            }
            let index = build_python_symbol_index_scoped(&files, namespace);
            let edges = resolve_python_imports_scoped(&imports, &files, &index, namespace);
            let valid = match expected_target {
                None => edges.is_empty(),
                Some((path, resolved)) => {
                    edges.len() == 1
                        && edges[0]["target_path"] == path
                        && edges[0]["resolved"] == resolved
                }
            };
            observations.push(
                json!({"module":module,"defines_requested":defines_requested,
                "valid":valid,"edges":edges}),
            );
        }
        println!("{}", serde_json::to_string_pretty(&observations).unwrap());
        assert!(
            observations.iter().all(|row| row["valid"] == true),
            "import resolution invented a target outside the requested module"
        );
    }

    #[test]
    fn test_resolve_python_imports_basic() {
        // core/models.py does `from core.utils import helper`
        let mut imports = HashMap::new();
        imports.insert(
            "core/models.py".to_string(),
            vec![make_import_sym("helper", "from_import", "core.utils")],
        );
        imports.insert("core/utils.py".to_string(), vec![]);

        // utils.py defines a function called `helper`
        let mut file_symbols = HashMap::new();
        file_symbols.insert(
            "core/models.py".to_string(),
            vec![make_def_sym("Model", SymbolKind::Class)],
        );
        file_symbols.insert(
            "core/utils.py".to_string(),
            vec![make_def_sym("helper", SymbolKind::Function)],
        );

        let index = build_python_symbol_index(&file_symbols);
        let edges = resolve_python_imports(&imports, &file_symbols, &index);

        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0]["resolved"], true);
        assert_eq!(edges[0]["style"], "from_import");
        assert_eq!(edges[0]["source_path"], "core/models.py");
        assert_eq!(edges[0]["symbol_name"], "helper");
        // Should be file→symbol edge
        assert!(
            edges[0]["_to"]
                .as_str()
                .unwrap()
                .contains("codebase_symbols")
        );
    }

    #[test]
    fn test_resolve_python_imports_no_self_edge() {
        let mut imports = HashMap::new();
        imports.insert(
            "core/models.py".to_string(),
            vec![make_import_sym("core.models", "import", "core.models")],
        );

        let file_symbols: HashMap<String, Vec<Symbol>> = HashMap::new();
        let index = build_python_symbol_index(&file_symbols);
        let edges = resolve_python_imports(&imports, &file_symbols, &index);
        assert!(edges.is_empty());
    }

    #[test]
    fn test_resolve_python_imports_init_package() {
        let mut imports = HashMap::new();
        imports.insert("core/__init__.py".to_string(), vec![]);
        imports.insert(
            "app.py".to_string(),
            vec![make_import_sym("core", "import", "core")],
        );

        let mut file_symbols = HashMap::new();
        file_symbols.insert("core/__init__.py".to_string(), vec![]);
        file_symbols.insert("app.py".to_string(), vec![]);

        let index = build_python_symbol_index(&file_symbols);
        let edges = resolve_python_imports(&imports, &file_symbols, &index);

        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0]["target_path"], "core/__init__.py");
    }

    #[test]
    fn test_resolve_python_imports_dedup() {
        let mut imports = HashMap::new();
        imports.insert(
            "a.py".to_string(),
            vec![
                make_import_sym("b", "import", "b"),
                make_import_sym("b", "import", "b"), // duplicate
            ],
        );

        let mut file_symbols = HashMap::new();
        file_symbols.insert("a.py".to_string(), vec![]);
        file_symbols.insert("b.py".to_string(), vec![]);

        let index = build_python_symbol_index(&file_symbols);
        let edges = resolve_python_imports(&imports, &file_symbols, &index);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_resolve_python_imports_from_import_symbol_level() {
        // server.py does `from config import EmbeddingConfig`
        let mut imports = HashMap::new();
        imports.insert(
            "server.py".to_string(),
            vec![make_import_sym("EmbeddingConfig", "from_import", "config")],
        );

        let mut file_symbols = HashMap::new();
        file_symbols.insert("server.py".to_string(), vec![]);
        file_symbols.insert(
            "config.py".to_string(),
            vec![make_def_sym("EmbeddingConfig", SymbolKind::Class)],
        );

        let index = build_python_symbol_index(&file_symbols);
        let edges = resolve_python_imports(&imports, &file_symbols, &index);

        assert_eq!(edges.len(), 1);
        // Should target the symbol, not the file
        let to = edges[0]["_to"].as_str().unwrap();
        assert!(
            to.starts_with("codebase_symbols/"),
            "expected symbol edge, got: {to}"
        );
        assert!(to.contains("EmbeddingConfig"));
    }

    #[test]
    fn test_resolve_python_imports_fallback_to_file() {
        // server.py does `from config import SomethingUnknown`
        let mut imports = HashMap::new();
        imports.insert(
            "server.py".to_string(),
            vec![make_import_sym("SomethingUnknown", "from_import", "config")],
        );

        let mut file_symbols = HashMap::new();
        file_symbols.insert("server.py".to_string(), vec![]);
        file_symbols.insert("config.py".to_string(), vec![]); // no symbols defined

        let index = build_python_symbol_index(&file_symbols);
        let edges = resolve_python_imports(&imports, &file_symbols, &index);

        assert_eq!(edges.len(), 1);
        // Should fall back to file→file
        let to = edges[0]["_to"].as_str().unwrap();
        assert!(
            to.starts_with("codebase_files/"),
            "expected file edge fallback, got: {to}"
        );
    }

    // ── Route discovery ─────────────────────────────────────────────────

    /// One walk has to place every file, and say so for the ones it cannot.
    #[test]
    fn discovery_routes_code_documents_and_names_the_rest() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        std::fs::create_dir_all(root.join("src")).expect("mkdir");
        std::fs::create_dir_all(root.join("docs")).expect("mkdir");
        std::fs::write(root.join("src/lib.rs"), "pub fn a() {}\n").expect("write");
        std::fs::write(root.join("src/app.py"), "x = 1\n").expect("write");
        std::fs::write(root.join("docs/spec.md"), "# spec\n").expect("write");
        std::fs::write(root.join("README.md"), "# readme\n").expect("write");
        std::fs::write(root.join("Makefile"), "all:\n").expect("write");
        std::fs::write(root.join("config.toml"), "[a]\n").expect("write");

        let found = discover_by_route(root, &std::collections::HashSet::new()).expect("discovery");

        let mut code: Vec<String> = found
            .code
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        code.sort();
        assert_eq!(code, vec!["app.py", "lib.rs"]);

        let mut docs: Vec<String> = found
            .documents
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        docs.sort();
        assert_eq!(docs, vec!["README.md", "spec.md"]);

        // Neither pipeline claims these, and both are reported with a reason
        // rather than dropped, which is the hole this discovery closes.
        let mut unrouted: Vec<(String, &str)> = found
            .unrouted
            .iter()
            .map(|u| (u.path.rsplit('/').next().unwrap().to_string(), u.reason))
            .collect();
        unrouted.sort();
        assert_eq!(
            unrouted,
            vec![
                ("Makefile".to_string(), "no extension and no shebang"),
                ("config.toml".to_string(), "no handler for extension"),
            ]
        );
    }

    /// An extension the operator asked to embed without a parser is code, since
    /// the code phase is what ingests it. Reporting it as unrouted while that
    /// phase stored it would be wrong in the direction operators trust.
    #[test]
    fn an_unparsed_extension_counts_as_code_not_unrouted() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        std::fs::write(root.join("Cargo.toml"), "[package]\n").expect("write");
        std::fs::write(root.join("notes.sql"), "SELECT 1;\n").expect("write");

        let allow = normalize_unparsed_ext(&["toml".to_string()]);
        let found = discover_by_route(root, &allow).expect("discovery");

        assert_eq!(
            found.code.len(),
            1,
            "the manifest is claimed by the code phase"
        );
        assert!(found.code[0].ends_with("Cargo.toml"));
        assert_eq!(found.unrouted.len(), 1, "the .sql is still declined");
        assert!(found.unrouted[0].path.ends_with("notes.sql"));
    }

    // ── Ingest root resolution ──────────────────────────────────────────

    /// One tree named two ways must produce one set of keys.
    ///
    /// Before the root was canonicalized it produced two. The base was
    /// canonical and the discovered paths were not, so `rel_path_for`'s
    /// `strip_prefix` missed and fell back to the whole path as typed: three
    /// files in `crates/hades-proto` keyed as `build_rs` from an absolute
    /// argument and `crates_hades-proto_build_rs` from a relative one, six
    /// nodes for three files, both halves stamped with the same ingest root.
    ///
    /// A `..` detour rather than a relative path, deliberately: a relative path
    /// resolves against the process cwd, and mutating that races every other
    /// test in the binary.
    #[test]
    fn one_tree_named_two_ways_keys_identically() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let tree = tmp.path().join("tree");
        std::fs::create_dir_all(tree.join("src")).expect("mkdir");
        std::fs::write(tree.join("src/lib.rs"), "pub fn a() {}\n").expect("write lib.rs");
        std::fs::write(tree.join("build.rs"), "fn main() {}\n").expect("write build.rs");

        let unparsed = std::collections::HashSet::new();
        let keys_for = |root: &Path| -> Vec<String> {
            let root = resolve_ingest_root(root).expect("root resolves");
            let base = ingest_base_path(&root);
            let mut keys: Vec<String> = discover_files(&root, None, &unparsed)
                .expect("discovery succeeds")
                .iter()
                .map(|f| file_key_for(&base, f))
                .collect();
            keys.sort();
            keys
        };

        let canonical = keys_for(&tree);
        let detoured = keys_for(&tree.join("..").join("tree"));

        assert_eq!(canonical, detoured, "the same tree keyed two ways");
        assert_eq!(
            canonical,
            vec![
                keys::scoped_file_key(tree.to_str().unwrap(), "build.rs"),
                keys::scoped_file_key(tree.to_str().unwrap(), "src/lib.rs"),
            ],
            "keys must be relative to the ingest root, not to how it was typed"
        );
    }

    #[test]
    fn resolve_ingest_root_reports_a_missing_path_by_name() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let missing = tmp.path().join("not-here");
        let err = resolve_ingest_root(&missing).expect_err("must not resolve");
        assert!(err.to_string().contains("not-here"), "{err}");
    }

    #[tokio::test]
    async fn enrichment_rejects_partial_metadata_and_stale_preparation() {
        use hades_core::code::lsp::symbols::ExtractedSymbol;
        with_temp_db("enrichment_atomic", Fixtures::Codebase, |pool| async move {
            let tree = tempfile::tempdir().unwrap();
            let namespace = tree.path().to_str().unwrap();
            let path = "fixture.rs";
            let source = "fn target() {}\n";
            std::fs::write(tree.path().join(path), source).unwrap();
            let key = keys::scoped_file_key(namespace, path);
            pool.writer()
                .post(
                    "document/codebase_files",
                    &json!({"_key":key,"path":path,"symbol_count":0,"content_hash":code::compute_content_hash(source)}),
                )
                .await
                .unwrap();
            let before = pool
                .writer()
                .get(&format!("document/codebase_files/{key}"))
                .await
                .unwrap();
            let dependency = tree.path().join("dependency.rs");
            std::fs::write(&dependency, "pub struct Dependency;\n").unwrap();
            let dependency_key = keys::scoped_file_key(namespace, "dependency.rs");
            pool.writer().post("document/codebase_files", &json!({
                "_key":dependency_key, "content_hash":code::compute_content_hash("pub struct Dependency;\n")
            })).await.unwrap();
            let revisions = enrichment_revisions(&pool, tree.path(), &[tree.path().join(path), dependency.clone()]).await.unwrap();
            let mut extraction = FileExtraction::empty();
            extraction.symbols.push(ExtractedSymbol {
                name: "target".into(),
                qualified_name: "target".into(),
                kind: "function".into(),
                visibility: "public".into(),
                signature: "fn target()".into(),
                start_line: 0,
                end_line: 1,
                parent_symbol: None,
                impl_trait: None,
                is_pyo3: false,
                is_ffi: false,
                is_unsafe: false,
                derives: Vec::new(),
                python_name: None,
                calls: Vec::new(),
            });
            let extractions = HashMap::from([(path.to_owned(), extraction)]);
            std::fs::write(tree.path().join(path), "fn newer() {}\n").unwrap();
            assert!(enrichment_revisions(&pool, tree.path(), &[tree.path().join(path)]).await.is_err());
            let changed = store_lsp_extractions(&pool, extractions.clone(), revisions.clone(),
                1, 1, "fixture", "fixture", namespace).await.unwrap();
            assert!(changed.store_failed);
            assert_eq!(pool.writer().get(&format!("document/codebase_files/{key}")).await.unwrap(), before);
            assert_eq!(crud::count_collection(&pool, CODEBASE.symbols).await.unwrap(), 0);
            std::fs::write(tree.path().join(path), source).unwrap();
            // Even a captured input without an extraction can influence another
            // file's analyzer output, so it must participate in validation.
            std::fs::write(&dependency, "pub struct ChangedDependency;\n").unwrap();
            let dependency_changed = store_lsp_extractions(&pool, extractions.clone(), revisions.clone(),
                1, 1, "fixture", "fixture", namespace).await.unwrap();
            assert!(dependency_changed.store_failed);
            assert_eq!(crud::count_collection(&pool, CODEBASE.symbols).await.unwrap(), 0);
            std::fs::write(&dependency, "pub struct Dependency;\n").unwrap();
            pool.writer().put("collection/codebase_files/properties", &json!({
                "schema":{"level":"strict","rule":{"type":"object","required":["fault_marker"]}}
            })).await.unwrap();
            let failed = store_lsp_extractions(
                &pool,
                extractions.clone(),
                revisions.clone(),
                1,
                1,
                "fixture",
                "fixture",
                namespace,
            )
            .await
            .unwrap();
            assert!(failed.store_failed);
            assert_eq!(failed.symbols, 0);
            assert_eq!(
                pool.writer()
                    .get(&format!("document/codebase_files/{key}"))
                    .await
                    .unwrap(),
                before
            );
            assert_eq!(
                crud::count_collection(&pool, CODEBASE.symbols)
                    .await
                    .unwrap(),
                0
            );
            assert_eq!(
                crud::count_collection(&pool, CODEBASE.defines_edges)
                    .await
                    .unwrap(),
                0
            );
            pool.writer()
                .put(
                    "collection/codebase_files/properties",
                    &json!({"schema":null}),
                )
                .await
                .unwrap();
            let success = store_lsp_extractions(
                &pool,
                extractions.clone(),
                revisions.clone(),
                1,
                1,
                "fixture",
                "fixture",
                namespace,
            )
            .await
            .unwrap();
            assert!(!success.store_failed);
            assert_eq!(success.symbols, 1);
            let committed = pool
                .writer()
                .get(&format!("document/codebase_files/{key}"))
                .await
                .unwrap();
            assert_eq!(committed["fixture_analyzed"], true);
            assert_eq!(committed["symbol_count"], 1);
            let stale = store_lsp_extractions(
                &pool,
                extractions,
                revisions,
                1,
                1,
                "fixture",
                "fixture",
                namespace,
            )
            .await
            .unwrap();
            assert!(stale.store_failed);
            assert_eq!(
                pool.writer()
                    .get(&format!("document/codebase_files/{key}"))
                    .await
                    .unwrap(),
                committed
            );
        })
        .await;
    }

    /// A proxy that is down will fail every later write, so `ensure_named_graph`
    /// must not shrug it off as "gharial is blocked" (s12b, carried review note).
    #[tokio::test]
    async fn named_graph_step_is_fatal_when_the_proxy_is_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = hades_core::config::HadesConfig::with_database("s12b_graph_step");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
        config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
        let pool = ArangoPool::from_config(&config).unwrap();

        let error = ensure_named_graph(&pool).await.unwrap_err();
        let code = hades_core::service::arango_code_in_chain(error.as_ref());
        assert_eq!(code, Some("DATABASE_UNAVAILABLE"), "{error:#}");
    }

    #[test]
    fn named_graph_failure_fatality_by_error() {
        use hades_core::db::{ArangoError, Route, UnavailableCause};
        let unavailable = ArangoError::EndpointUnavailable {
            route: Route::Writer,
            socket: "/x".into(),
            cause: UnavailableCause::Missing,
            fallback_off: true,
        };
        assert!(named_graph_failure_is_fatal(&unavailable));
        // Unchanged: a blocked or temporarily-down gharial endpoint, and an
        // old proxy that refuses the route (rolling upgrade), stay non-fatal.
        let refused = ArangoError::ProxyRefused {
            route: Route::Writer,
            socket: "/x".into(),
            method: "POST".into(),
            path: "/_api/gharial".into(),
            text: "no".into(),
        };
        assert!(!named_graph_failure_is_fatal(&refused));
        let plain_503 = ArangoError::Http {
            status: 503,
            message: "down".into(),
        };
        assert!(!named_graph_failure_is_fatal(&plain_503));
    }
}

//! HADES CLI — native Rust knowledge graph system.
//!
//! All commands are implemented natively. The Python CLI dependency has
//! been fully removed (strangler-fig migration complete).

mod commands;

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process;

use clap::{Parser, Subcommand};
use hades_core::config;

use commands::{
    codebase::CodebaseCmd,
    db::DbCmd,
    embed::{EmbedCmd, EmbedGpuCmd, EmbedServiceCmd},
    graph_embed::GraphEmbedCmd,
    schema::SchemaCmd,
    smell::SmellCmd,
    task::TaskCmd,
    tools::ToolsCmd,
    user::UserCmd,
};

/// HADES — AI model interface for semantic search over academic papers,
/// backed by ArangoDB with vector similarity and graph traversal.
#[derive(Parser)]
#[command(name = "hades", version, about)]
struct Cli {
    /// Output format for every command (#164). `raw` is accepted only by
    /// `embed text`, where it prints the bare vector for piping.
    #[arg(
        short = 'f',
        long,
        global = true,
        value_parser = ["json", "jsonl", "table", "raw"]
    )]
    format: Option<String>,

    /// Target ArangoDB database name (overrides config/env).
    #[arg(long = "database", alias = "db", global = true)]
    database: Option<String>,

    /// GPU device index for embedding commands.
    #[arg(short = 'g', long = "gpu", global = true)]
    gpu: Option<u32>,

    /// Internal sealed configuration handoff from the daemon to its ingest child.
    #[arg(long, hide = true, global = true)]
    resolved_config_fd: Option<i32>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Guided-reading administration and recovery through shared core operations.
    #[command(subcommand)]
    Reading(commands::reading::ReadingCmd),
    /// Mechanically import graphable documents, preserving source revisions.
    #[command(subcommand)]
    Graphable(commands::graphable::GraphableCmd),
    /// System status for workspace discovery.
    Status {
        /// Verbose output.
        #[arg(short = 'V', long)]
        verbose: bool,
    },

    /// Metadata-first context orientation for a database.
    Orient {
        /// Collection to orient on.
        #[arg(short = 'c', long)]
        collection: Option<String>,
    },

    /// Extract text from documents (PDF, LaTeX, etc).
    Extract {
        /// File path to extract from.
        file: PathBuf,

        /// Output file path.
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },

    /// Ingest documents into the knowledge base.
    Ingest {
        /// Input file paths to ingest.
        inputs: Vec<String>,

        /// Custom document ID (single input only).
        #[arg(long)]
        id: Option<String>,

        /// Run in batch mode.
        #[arg(short = 'b', long)]
        batch: bool,

        /// Resume a previously interrupted batch.
        #[arg(short = 'r', long, conflicts_with = "reset")]
        resume: bool,

        /// Custom metadata as JSON.
        #[arg(short = 'm', long)]
        metadata: Option<String>,

        /// Embedding task type (e.g. "code" for Jina Code LoRA).
        #[arg(short = 't', long)]
        task: Option<String>,

        /// Compliance claims (CS-NN format).
        #[arg(long)]
        claims: Vec<String>,

        /// Collection profile name (must be defined in the runtime schema).
        #[arg(short = 'c', long)]
        collection: Option<String>,

        /// Force re-processing of existing documents.
        #[arg(long)]
        force: bool,

        /// Accept failed semantic requests in a directory ingest, with exact counts and bounded diagnostics (#179, #185).
        #[arg(long)]
        allow_degraded_enrichment: bool,

        /// Reset batch state (clear previous checkpoint).
        #[arg(long, conflicts_with = "resume")]
        reset: bool,

        /// Maximum concurrent items (overrides config, must be >= 1).
        #[arg(long)]
        concurrency: Option<NonZeroUsize>,

        /// Comma-separated extensions to embed without a parser, e.g.
        /// `toml,wgsl`. Chunked by size and embedded as features, with no symbol
        /// or edge extraction.
        ///
        /// Use it for files that carry meaning but have no analyzer. Manifests
        /// are the case that prompted this on the unified command: three
        /// conformance citations in this workspace live only in a `Cargo.toml`,
        /// so a graph without them is missing edges the census counts.
        #[arg(long = "unparsed-ext", value_delimiter = ',')]
        unparsed_ext: Vec<String>,

        /// Derive document keys from each input's path relative to this
        /// directory, instead of from its file stem.
        ///
        /// Use this for any tree: stems are not unique across directories, so
        /// eleven files named `README.md` all key as `README`, the first wins,
        /// and the rest are reported as skipped. With `--root` they key as
        /// `docs_a_README`, `docs_b_README` and so on, which is how
        /// `codebase ingest` has always keyed files. Inputs outside the root
        /// fall back to the stem with a warning.
        #[arg(long)]
        root: Option<PathBuf>,
    },

    /// Create a compliance edge linking a document to a smell node.
    Link {
        /// Source document ID.
        source_id: String,

        /// Compliance claims (CS-NN format).
        #[arg(long)]
        claims: Vec<String>,

        /// Skip confirmation.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// Database operations — query, CRUD, indexes, and graph traversal.
    #[command(subcommand)]
    Db(DbCmd),

    /// Embedding generation and service management.
    #[command(subcommand)]
    Embed(EmbedCmd),

    /// Code ingestion and graph operations.
    #[command(subcommand)]
    Codebase(CodebaseCmd),

    /// Persephone task management — create, track, review, and hand off tasks.
    #[command(subcommand)]
    Task(TaskCmd),

    /// Code smell and compliance checking.
    #[command(subcommand)]
    Smell(SmellCmd),

    /// Graph embedding operations — train and query structural embeddings.
    #[command(subcommand)]
    GraphEmbed(GraphEmbedCmd),

    /// Declarative schema operations — apply YAML schema files at bootstrap.
    ///
    /// Distinct from `db schema {init,list,show,version}` which inspects
    /// the live `hades_schema` collection. See `docs/declarative-schema.md`.
    #[command(subcommand)]
    Schema(SchemaCmd),

    /// External analyzer inventory and health (rust-analyzer, gopls).
    #[command(subcommand)]
    Tools(ToolsCmd),

    /// Set up and manage the users of the MCP endpoint, as root on its host.
    ///
    /// Each user gets one ArangoDB account, one private database and one entry
    /// in the clients file. Not a daemon command: no socket reaches it.
    #[command(subcommand)]
    User(UserCmd),

    /// Start the HADES daemon (Unix socket query server, optional LAN MCP endpoint).
    Daemon {
        /// Socket path (default: /run/hades/hades.sock).
        #[arg(long)]
        socket: Option<String>,

        /// Serve the MCP endpoint over HTTPS on this address (loopback or
        /// RFC1918 only, e.g. 192.168.0.10:8088). Requires --mcp-clients-file,
        /// --mcp-tls-cert and --mcp-tls-key.
        #[arg(long, env = "HADES_MCP_BIND")]
        mcp_bind: Option<String>,

        /// The MCP clients file: each client's name, tier (read or provision)
        /// and the SHA-256 of its bearer token. See docs/mcp-deployment.md.
        #[arg(long, env = "HADES_MCP_CLIENTS_FILE")]
        mcp_clients_file: Option<std::path::PathBuf>,

        /// PEM certificate chain the MCP endpoint serves. The endpoint speaks
        /// TLS 1.3 with post-quantum hybrid key exchange only.
        #[arg(long, env = "HADES_MCP_TLS_CERT")]
        mcp_tls_cert: Option<std::path::PathBuf>,

        /// PEM private key for --mcp-tls-cert, not readable by other users.
        #[arg(long, env = "HADES_MCP_TLS_KEY")]
        mcp_tls_key: Option<std::path::PathBuf>,

        /// Folder of ArangoDB password files, one `<account>.password` for
        /// each client with an `arango_user` in the clients file.
        #[arg(long, env = "HADES_MCP_USERS_DIR", requires = "mcp_bind")]
        mcp_users_dir: Option<std::path::PathBuf>,

        /// Refuse to start while any client in the clients file has neither an
        /// `arango_user` nor an `agent_of`.
        // s34: BoolishValueParser so the environment form is declared: y, yes,
        // t, true, on, 1 or n, no, f, false, off, 0, in any case, and anything
        // else stops startup.
        #[arg(
            long,
            env = "HADES_MCP_REQUIRE_ACCOUNTS",
            requires = "mcp_bind",
            value_parser = clap::builder::BoolishValueParser::new()
        )]
        mcp_require_accounts: bool,

        /// Refuse a client that presents no certificate, in the TLS handshake, and
        /// refuse to start while any client in the clients file lists no `cert_sha256`.
        #[arg(
            long,
            env = "HADES_MCP_REQUIRE_CLIENT_CERTS",
            requires = "mcp_bind",
            value_parser = clap::builder::BoolishValueParser::new()
        )]
        mcp_require_client_certs: bool,

        /// Retired in s11 for --mcp-clients-file. Kept only so that giving it
        /// stops startup with a message naming the replacement.
        #[arg(long, env = "HADES_MCP_TOKEN_FILE", hide = true)]
        mcp_token_file: Option<std::path::PathBuf>,

        /// Databases the MCP endpoint serves in addition to the
        /// configured default (comma-separated). Anything else is refused,
        /// except that with provisioning on, every existing database whose
        /// name matches `--mcp-db-prefix` is served too, for reads and task
        /// writes as well as provisioning. A listed database that matches no `--mcp-db-prefix` is
        /// never seeded or ingested into (#193), though Agent-tier task
        /// writes still reach it; writes are also ACL-gated.
        #[arg(long, env = "HADES_MCP_DBS", value_delimiter = ',')]
        mcp_dbs: Vec<String>,

        /// Database-name prefixes the MCP endpoint may provision, e.g. `bident_`:
        /// the only databases it may create, seed or ingest into (#193).
        ///
        /// Provisioning is off unless this and `--mcp-ingest-root` are both
        /// given, and then only clients whose tier is `provision` get it.
        #[arg(
            long = "mcp-db-prefix",
            env = "HADES_MCP_DB_PREFIXES",
            value_delimiter = ','
        )]
        mcp_db_prefixes: Vec<String>,

        /// Directories the MCP endpoint may INGEST FROM.
        ///
        /// Ingest makes the daemon read paths off its own filesystem, so without
        /// this a client could have it embed anything the daemon's user can read
        /// and then query it back out. Paths are canonicalized before the check,
        /// so `..` and symlinks cannot escape a listed root.
        #[arg(
            long = "mcp-ingest-root",
            env = "HADES_MCP_INGEST_ROOTS",
            value_delimiter = ','
        )]
        mcp_ingest_roots: Vec<std::path::PathBuf>,

        /// Directories `db_figure` may READ PICTURES FROM (repeatable or
        /// comma-separated).
        ///
        /// `db_figure` reads a stored figure's source file off the daemon's
        /// filesystem, so only files that canonicalize to somewhere inside one
        /// of these are served. Defaults to the `--mcp-ingest-root` list. A client
        /// with its own part of `--mcp-user-files-dir` also gets the pictures in
        /// that part. With neither root given, the endpoint serves no other
        /// picture. A database ingested from a folder outside these still lists
        /// its figures, but `db_figure` refuses them with `outside_attach_root`.
        #[arg(
            long = "mcp-attach-root",
            env = "HADES_MCP_ATTACH_ROOTS",
            value_delimiter = ','
        )]
        mcp_attach_roots: Vec<std::path::PathBuf>,

        /// Folder in which the MCP endpoint keeps the files that users upload.
        ///
        /// Each client with an `arango_user` and a `default_db` has its own part
        /// of it, and `db_figure` shows it the pictures there. An absolute path to
        /// an existing folder of the daemon's user, mode 0700, that overlaps no
        /// `--mcp-ingest-root` and no `--mcp-attach-root`. Default: none, and then
        /// no file is kept.
        #[arg(
            long,
            env = "HADES_MCP_USER_FILES_DIR",
            requires = "mcp_bind",
            value_name = "DIR"
        )]
        mcp_user_files_dir: Option<std::path::PathBuf>,

        /// Largest file that is kept, in MiB, at most 512.
        #[arg(
            long,
            env = "HADES_MCP_USER_FILE_MAX_MIB",
            requires = "mcp_user_files_dir",
            value_name = "MIB",
            default_value_t = hades_core::home::files::DEFAULT_MAX_FILE_MIB,
            value_parser = clap::value_parser!(u64).range(1..)
        )]
        mcp_user_file_max_mib: u64,

        /// The most that one user's kept files hold together, in MiB.
        #[arg(
            long,
            env = "HADES_MCP_USER_FILES_MAX_MIB",
            requires = "mcp_user_files_dir",
            value_name = "MIB",
            default_value_t = hades_core::home::files::DEFAULT_MAX_USER_MIB,
            value_parser = clap::value_parser!(u64).range(1..)
        )]
        mcp_user_files_max_mib: u64,

        /// What an upload leaves free on the disk of that folder, in MiB. 0 turns
        /// the reserve off.
        #[arg(
            long,
            env = "HADES_MCP_USER_FILES_RESERVE_MIB",
            requires = "mcp_user_files_dir",
            value_name = "MIB",
            default_value_t = hades_core::home::files::DEFAULT_RESERVE_MIB
        )]
        mcp_user_files_reserve_mib: u64,

        /// Permit guided-reading proposals while denying direct MCP graph/ingest writes.
        #[arg(long, requires = "mcp_bind")]
        mcp_guided_reading: bool,

        /// Browser `Origin` values the MCP endpoint accepts, e.g.
        /// `http://app.example:8080`, `https://app.example:*` or `null`
        /// (repeatable or comma-separated). Default: none, so every request
        /// carrying an `Origin` header is refused; clients that send none are
        /// unaffected. Replaces `HADES_MCP_ALLOWED_ORIGINS`, which in turn
        /// replaces `mcp.allowed_origins` in hades.yaml. The environment
        /// variable is read by the daemon, not by clap, so precedence stays
        /// one testable function.
        #[arg(
            long = "mcp-allowed-origin",
            value_delimiter = ',',
            requires = "mcp_bind"
        )]
        mcp_allowed_origins: Vec<String>,
    },
}

/// Initialize tracing (structured logging to stderr).
fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .init();
}

/// Run `codebase ingest` (or update) with shared runtime + error handling.
#[allow(clippy::too_many_arguments)]
fn run_codebase_ingest(
    config: &hades_core::config::HadesConfig,
    path: PathBuf,
    language: Option<&str>,
    batch: bool,
    unparsed_ext: &[String],
    compile_commands: Option<&std::path::Path>,
    force: bool,
    allow_analysis_downgrade: bool,
) -> anyhow::Result<()> {
    init_tracing();
    let rt = tokio::runtime::Runtime::new()?;
    let result = rt.block_on(commands::codebase_ingest::run(
        config,
        path,
        language,
        batch,
        unparsed_ext,
        compile_commands,
        force,
        allow_analysis_downgrade,
    ));
    match result {
        Ok(()) => Ok(()),
        Err(e) => {
            if e.downcast_ref::<commands::codebase_ingest::CodebaseIngestFailure>()
                .is_some()
            {
                tracing::error!(error = %e, "codebase ingest failed");
                process::exit(1);
            }
            Err(e)
        }
    }
}

impl Cli {
    /// `raw` has to live in the one global value set, because a command-local
    /// `--format` would shadow the global flag again (#164). So its scope is
    /// enforced here, before dispatch, as a usage error rather than a runtime
    /// one: `embed text` has printed a bare vector under `-f raw` since before
    /// the flag was global, and scripts pipe it (#186).
    fn validate_format_scope(&self) -> Result<(), clap::Error> {
        if self.format.as_deref() == Some("raw")
            && !matches!(self.command, Commands::Embed(EmbedCmd::Text { .. }))
        {
            use clap::CommandFactory;
            return Err(Cli::command().error(
                clap::error::ErrorKind::InvalidValue,
                "format 'raw' is only supported by `hades embed text`; \
                 use json, jsonl or table",
            ));
        }
        Ok(())
    }
}

/// The socket path and the MCP options that a parsed `daemon` command asks for.
/// Apart from the match arm in `run` so that a test can hold each security flag
/// to the field it sets (g9): two of them are bools side by side, and crossing
/// them compiles.
fn daemon_options(
    command: Commands,
) -> anyhow::Result<(Option<String>, Option<commands::daemon::McpOptions>)> {
    let Commands::Daemon {
        socket,
        mcp_bind,
        mcp_clients_file,
        mcp_tls_cert,
        mcp_tls_key,
        mcp_users_dir,
        mcp_require_accounts,
        mcp_require_client_certs,
        mcp_token_file,
        mcp_dbs,
        mcp_db_prefixes,
        mcp_ingest_roots,
        mcp_attach_roots,
        mcp_user_files_dir,
        mcp_user_file_max_mib,
        mcp_user_files_max_mib,
        mcp_user_files_reserve_mib,
        mcp_guided_reading,
        mcp_allowed_origins,
    } = command
    else {
        anyhow::bail!("not the daemon command");
    };
    let on = commands::daemon::check_mcp_flags(
        mcp_bind.as_deref(),
        mcp_clients_file.as_deref(),
        mcp_tls_cert.as_deref(),
        mcp_tls_key.as_deref(),
        mcp_token_file.as_deref(),
    )?;
    let user_files = mcp_user_files_dir
        .map(|dir| {
            let limits = commands::mcp_user_files::limits(
                mcp_user_file_max_mib,
                mcp_user_files_max_mib,
                mcp_user_files_reserve_mib,
            )?;
            anyhow::Ok(commands::mcp_user_files::UserFilesOptions { dir, limits })
        })
        .transpose()?;
    let mcp = match (on, mcp_bind, mcp_clients_file, mcp_tls_cert, mcp_tls_key) {
        (true, Some(bind), Some(clients_file), Some(tls_cert), Some(tls_key)) => {
            Some(commands::daemon::McpOptions {
                guided_reading: mcp_guided_reading,
                bind,
                clients_file,
                tls_cert,
                tls_key,
                users_dir: mcp_users_dir,
                require_accounts: mcp_require_accounts,
                require_client_certs: mcp_require_client_certs,
                extra_dbs: mcp_dbs,
                provision_db_prefixes: mcp_db_prefixes,
                provision_ingest_roots: mcp_ingest_roots,
                attach_roots: mcp_attach_roots,
                user_files,
                allowed_origins: mcp_allowed_origins,
            })
        }
        // check_mcp_flags returned false, or refused every other mix.
        _ => None,
    };
    Ok((socket, mcp))
}

/// Process entry. Errors that carry a proxy code (s12b) are reported with it;
/// every other error leaves the way `main` returning `Err` always did.
fn main() -> std::process::ExitCode {
    let Err(error) = run() else {
        return std::process::ExitCode::SUCCESS;
    };
    // The chain, not the top error: `.context(..)` layers sit above the
    // `ArangoError` that decides the code.
    let code = error
        .chain()
        .find_map(hades_core::service::arango_code_in_chain);
    match code {
        Some(code) => commands::output::print_coded_error("hades", &error, code),
        None => eprintln!("Error: {error:?}"),
    }
    std::process::ExitCode::FAILURE
}

fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if let Err(error) = cli.validate_format_scope() {
        error.exit();
    }
    if let Some(format) = &cli.format {
        commands::output::set_format(format);
    }

    // One global format definition avoids shadowing at subcommands (#164).
    let format = cli.format.clone().unwrap_or_else(|| "json".into());

    let (mut config, provenance) = if let Some(fd) = cli.resolved_config_fd {
        anyhow::ensure!(
            matches!(&cli.command, Commands::Ingest { .. }),
            "resolved configuration is only accepted for ingestion"
        );
        let (config, snapshot) = config::snapshot::load_ingest(fd)?;
        anyhow::ensure!(
            cli.database
                .as_deref()
                .is_none_or(|database| Some(database) == config.database.name.as_deref())
                && cli.gpu.is_none(),
            "inherited ingestion configuration does not accept database or GPU overrides"
        );
        (
            config,
            std::sync::Arc::new(hades_core::source_git::Batch::from_snapshot(snapshot)),
        )
    } else {
        (
            config::load_config()?,
            std::sync::Arc::new(hades_core::source_git::Batch::default()),
        )
    };
    config.apply_cli_overrides(cli.database.as_deref(), cli.gpu);

    // ── Command dispatch ────────────────────────────────────────────────
    match cli.command {
        Commands::Reading(command) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::reading::run(&config, command, &format))
        }
        Commands::Graphable(command) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::graphable::run(&config, command, &format))
        }
        Commands::Ingest {
            inputs,
            id,
            batch,
            resume,
            metadata,
            task,
            claims,
            collection,
            force,
            reset,
            concurrency,
            root,
            unparsed_ext,
            allow_degraded_enrichment,
        } => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            // Only the daemon's sealed handoff sets it, and it names all there is to
            // read (g13 step 3).
            if let Some(read) = config.home_read.take() {
                anyhow::ensure!(
                    inputs.is_empty(),
                    "a read of chosen files takes no input path"
                );
                return match rt.block_on(commands::home_read::run(&config, read)) {
                    Err(error)
                        if error
                            .downcast_ref::<commands::ingest::IngestFailure>()
                            .is_some() =>
                    {
                        process::exit(1)
                    }
                    done => done,
                };
            }
            let input_paths: Vec<PathBuf> = inputs.into_iter().map(PathBuf::from).collect();

            // One directory means one tree, and a tree is ingested whole: the
            // routing table sends each file to the code or the document pipeline
            // by extension, both write the same graph, and one envelope reports
            // what happened to everything. Naming files explicitly keeps the
            // document-only behaviour, which is what a single paper wants.
            if input_paths.len() == 1 && input_paths[0].is_dir() {
                // Flags that cannot mean anything for a whole tree are refused
                // rather than ignored. They were being destructured and dropped,
                // so `--id` on a directory silently keyed nothing and `--resume`
                // silently resumed nothing, under a `success: true` envelope.
                let mut unsupported: Vec<&str> = Vec::new();
                if id.is_some() {
                    unsupported.push("--id");
                }
                if batch {
                    unsupported.push("--batch");
                }
                if resume {
                    unsupported.push("--resume");
                }
                if reset {
                    unsupported.push("--reset");
                }
                if !claims.is_empty() {
                    unsupported.push("--claims");
                }
                if root.is_some() {
                    unsupported.push("--root");
                }
                if !unsupported.is_empty() {
                    anyhow::bail!(
                        "{} cannot be combined with a directory: a tree ingest keys \
                         every file relative to the directory given, so --root is \
                         implied and --id names a single document. Pass explicit file \
                         paths to use them.",
                        unsupported.join(", ")
                    );
                }
                let result = rt.block_on(commands::ingest::run_unified(
                    &config,
                    input_paths.into_iter().next().expect("checked len"),
                    force,
                    metadata.as_deref(),
                    concurrency.map(NonZeroUsize::get),
                    &unparsed_ext,
                    collection.as_deref(),
                    task.as_deref(),
                    allow_degraded_enrichment,
                    provenance,
                    if cli.resolved_config_fd.is_some() {
                        "allow_degraded_enrichment"
                    } else {
                        "--allow-degraded-enrichment"
                    },
                ));
                return match result {
                    Ok(()) => Ok(()),
                    Err(e) => {
                        if e.downcast_ref::<commands::ingest::IngestFailure>()
                            .is_some()
                            || e.downcast_ref::<commands::codebase_ingest::CodebaseIngestFailure>()
                                .is_some()
                        {
                            tracing::error!(error = %e, "ingest failed");
                            process::exit(1);
                        }
                        Err(e)
                    }
                };
            }

            // Named files use document ingestion, with no semantic requests to
            // accept. Refuse the override before it can be silently dropped (#185).
            if allow_degraded_enrichment {
                anyhow::bail!(
                    "--allow-degraded-enrichment applies to a directory ingest; \
                     named files are ingested as documents. Pass the directory instead."
                );
            }

            // A single code file named directly would take the document path and be
            // stored as prose: extraction reads it, the extractor calls it
            // SOURCE_TYPE_CODE, and it lands in `documents` with no symbols, no
            // edges and no AST chunks. Routing it to the code phase instead is not
            // a one-line change, because a code file's key derives from the ingest
            // root and a lone file bases at its parent, so it would write a second
            // node under a re-based key rather than updating the existing one.
            // Refused until per-file re-ingest carries a root.
            if input_paths.len() == 1
                && matches!(
                    hades_core::ingest_routing::route_for(&input_paths[0]),
                    hades_core::ingest_routing::Route::Code(_)
                )
            {
                anyhow::bail!(
                    "{} is source code, and a single file named directly would be \
                     stored as a document with no symbols or edges. Pass the tree \
                     instead: the ingest is incremental, so only files whose content \
                     hash changed are re-processed.",
                    input_paths[0].display()
                );
            }

            // `--unparsed-ext` selects extensions during a tree walk, and there
            // is no walk here. Forwarding it would have no effect and dropping it
            // silently is how `hades ingest Cargo.toml --unparsed-ext toml` looked
            // like it had asked for the parser-free path.
            if !unparsed_ext.is_empty() {
                anyhow::bail!(
                    "--unparsed-ext applies to a directory ingest, which walks a tree \
                     and routes by extension. Named files are ingested as documents. \
                     Pass the directory instead, or use `codebase ingest --unparsed-ext` \
                     for the code path."
                );
            }

            let result = rt.block_on(commands::ingest::run(
                &config,
                input_paths,
                batch,
                metadata.as_deref(),
                &claims,
                collection.as_deref(),
                force,
                task.as_deref(),
                id.as_deref(),
                resume,
                reset,
                concurrency.map(NonZeroUsize::get),
                root,
                provenance,
            ));
            match result {
                Ok(()) => Ok(()),
                Err(e) => {
                    if e.downcast_ref::<commands::ingest::IngestFailure>()
                        .is_some()
                    {
                        process::exit(1);
                    }
                    Err(e)
                }
            }
        }
        Commands::Codebase(CodebaseCmd::Ingest {
            path,
            language,
            batch,
            unparsed_ext,
            compile_commands,
            force,
            allow_analysis_downgrade,
        }) => run_codebase_ingest(
            &config,
            path,
            language.as_deref(),
            batch,
            &unparsed_ext,
            compile_commands.as_deref(),
            force,
            allow_analysis_downgrade,
        ),
        Commands::Codebase(CodebaseCmd::Update { path }) => {
            run_codebase_ingest(&config, path, None, false, &[], None, false, false)
        }
        Commands::Codebase(CodebaseCmd::Stats) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::codebase_mgmt::run_stats(&config))
        }
        Commands::Codebase(CodebaseCmd::Validate) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::codebase_validate::run_validate(&config))
        }
        Commands::Codebase(CodebaseCmd::PruneOrphans { dry_run }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::codebase_prune::run_prune(&config, dry_run))
        }
        Commands::Codebase(CodebaseCmd::Drift {
            path,
            language,
            unparsed_ext,
            full,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::codebase_drift::run_drift(
                &config,
                path,
                language.as_deref(),
                &unparsed_ext,
                full,
            ))
        }
        Commands::Tools(ToolsCmd::Install {
            ref tool,
            ref version,
            allow_unverified,
        }) => {
            init_tracing();
            commands::tools::run_install(tool, version.as_deref(), allow_unverified)
        }
        Commands::Tools(ToolsCmd::Status { workspace }) => {
            init_tracing();
            commands::tools::run_status(&config, workspace)
        }
        Commands::Codebase(CodebaseCmd::Retire {
            files,
            from,
            dry_run,
            yes,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::codebase_retire::run_retire(
                &config, files, from, dry_run, yes,
            ))
        }
        Commands::GraphEmbed(GraphEmbedCmd::Embed { node_id }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::graph_embed_query::run_embed(&config, &node_id))
        }
        Commands::GraphEmbed(GraphEmbedCmd::Neighbors { node_id, limit }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::graph_embed_query::run_neighbors(
                &config, &node_id, limit,
            ))
        }
        Commands::GraphEmbed(GraphEmbedCmd::Train {
            epochs,
            dimension,
            hidden_dim,
            num_bases,
            dropout,
            lr,
            weight_decay,
            patience,
            val_ratio,
            test_ratio,
            neg_ratio,
            seed,
            export_to,
            checkpoint_dir,
            val_every,
            prefetch_depth,
            no_export,
        }) => {
            // GNN training is infrequent, and an infrequently exercised
            // default device is a forgotten one. No fallback to hades.yaml
            // gpu.device here: the run must declare its GPU explicitly.
            if cli.gpu.is_none() {
                anyhow::bail!(
                    "graph-embed train requires an explicit GPU declaration: pass --gpu N. \
                     Training has no default device by design (a rarely exercised default \
                     is a forgotten default). Check the machine's GPU layout (see the gpu \
                     section of /etc/hades/hades.yaml) before picking."
                );
            }
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::graph_embed_train::run(
                &config,
                epochs,
                dimension,
                hidden_dim,
                num_bases,
                dropout,
                lr,
                weight_decay,
                patience,
                val_ratio,
                test_ratio,
                neg_ratio,
                seed,
                export_to.as_deref(),
                &checkpoint_dir,
                val_every,
                prefetch_depth,
                no_export,
            ))
        }
        Commands::GraphEmbed(GraphEmbedCmd::Update {
            export_to,
            checkpoint_dir,
            new_nodes,
        }) => {
            // Same rule as train: the inductive update places the model on a
            // GPU too, so it declares its device per run, no fallback.
            if cli.gpu.is_none() {
                anyhow::bail!(
                    "graph-embed update requires an explicit GPU declaration: pass --gpu N. \
                     Training-service operations have no default device by design (a rarely \
                     exercised default is a forgotten default). Check the machine's GPU \
                     layout (see the gpu section of /etc/hades/hades.yaml) before picking."
                );
            }
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::graph_embed_update::run(
                &config,
                export_to.as_deref(),
                &checkpoint_dir,
                new_nodes,
            ))
        }
        Commands::Schema(SchemaCmd::Apply {
            file,
            dry_run,
            force,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::schema::run_apply(&config, &file, dry_run, force))
        }
        // `--db` only as it was typed: HADES_DATABASE sits in `config`, and it
        // must not name the database that a new user gets (s35).
        Commands::User(command) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            let database = cli.database.as_deref();
            rt.block_on(commands::user::run(&config, command, database, &format))
        }
        command @ Commands::Daemon { .. } => {
            init_tracing();
            let (socket, mcp) = daemon_options(command)?;
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::daemon::run(&config, socket.as_deref(), mcp))
        }
        // ── Native DB search (vector + optional hybrid + optional structural)
        Commands::Db(commands::db::DbCmd::Query {
            search_text: Some(ref text),
            limit,
            ref collection,
            hybrid,
            structural,
            rerank,
            figure_limit,
            exact,
            ref filter,
            ref filter_json,
            ..
        }) => {
            if rerank {
                eprintln!(
                    "error: --rerank requires a cross-encoder model and is not yet available in the native CLI"
                );
                eprintln!("hint: use --hybrid and/or --structural for improved ranking");
                process::exit(1);
            }
            let filter = commands::db_search::parse_filter(filter, filter_json.as_deref())?;
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_search::run_query(
                &config,
                text,
                limit,
                collection.as_deref(),
                hybrid,
                structural,
                figure_limit,
                exact,
                filter,
                &format,
            ))
        }
        Commands::Db(commands::db::DbCmd::Query {
            search_text: None, ..
        }) => {
            eprintln!("error: search text is required for db query");
            eprintln!("usage: hades db query \"search terms\" [--hybrid] [--structural]");
            process::exit(1);
        }
        // ── Native DB read commands ─────────────────────────────────────
        Commands::Db(commands::db::DbCmd::Lookup {
            collection,
            field,
            value,
            limit,
            fields,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_lookup(
                &config, collection, field, value, limit, fields,
            ))
        }
        Commands::Db(commands::db::DbCmd::Get {
            fields,
            collection,
            key,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_get(
                &config,
                &collection,
                &key,
                &format,
                fields.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Count { collection }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_count(&config, &collection))
        }
        Commands::Db(commands::db::DbCmd::Collections {}) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_collections(&config, &format))
        }
        Commands::Db(commands::db::DbCmd::Check { document_id }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_check(&config, &document_id))
        }
        Commands::Db(commands::db::DbCmd::Recent { limit, fields }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_recent(
                &config,
                limit,
                &format,
                fields.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::List {
            collection,
            limit,
            paper,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_list(
                &config,
                collection.as_deref(),
                limit,
                paper.as_deref(),
                &format,
            ))
        }
        Commands::Db(commands::db::DbCmd::Aql { aql, bind, limit }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_aql(
                &config,
                &aql,
                bind.as_deref(),
                limit,
                &format,
            ))
        }
        Commands::Db(commands::db::DbCmd::Health { verbose }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_health(&config, verbose))
        }
        Commands::Db(commands::db::DbCmd::Stats {}) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_stats(&config, &format))
        }
        Commands::Db(commands::db::DbCmd::Export {
            collection,
            output,
            limit,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_export(
                &config,
                &collection,
                output.as_deref(),
                cli.format.as_deref().unwrap_or("jsonl"),
                limit,
            ))
        }
        Commands::Db(commands::db::DbCmd::IndexStatus { collection }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_index_status(
                &config,
                collection.as_deref(),
                &format,
            ))
        }
        Commands::Db(commands::db::DbCmd::IndexVerify {
            collection,
            probes,
            limit,
            min_overlap,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_index_verify(
                &config,
                collection.as_deref(),
                probes,
                limit,
                min_overlap,
                &format,
            ))
        }
        Commands::Db(commands::db::DbCmd::Databases {}) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_read::run_databases(&config, &format))
        }
        // ── Native DB write commands ────────────────────────────────────
        Commands::Db(commands::db::DbCmd::Insert {
            collection,
            data,
            input,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_insert(
                &config,
                &collection,
                data.as_deref(),
                input.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Update {
            collection,
            key,
            data,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_update(
                &config,
                &collection,
                &key,
                data.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Delete {
            collection,
            key,
            force,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_delete(
                &config,
                &collection,
                &key,
                force,
            ))
        }
        Commands::Db(commands::db::DbCmd::Purge { document_id, force }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_purge(&config, &document_id, force))
        }
        Commands::Db(commands::db::DbCmd::Create { name, r#type }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_create_collection(
                &config, &name, &r#type,
            ))
        }
        Commands::Db(commands::db::DbCmd::CreateDatabase { name }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_create_database(&config, &name))
        }
        Commands::Db(commands::db::DbCmd::Truncate { collection, force }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_truncate(
                &config,
                &collection,
                force,
            ))
        }
        Commands::Db(commands::db::DbCmd::DropCollection { collection, force }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_drop_collection(
                &config,
                &collection,
                force,
            ))
        }
        Commands::Db(commands::db::DbCmd::CreateIndex { collection, force }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_write::run_create_index(
                &config,
                collection.as_deref(),
                force,
            ))
        }
        // ── Native DB graph commands ──────────────────────────────────
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::Traverse {
            start,
            direction,
            min_depth,
            max_depth,
            graph,
            fields,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_traverse(
                &config,
                &start,
                &direction,
                min_depth,
                max_depth,
                graph.as_deref(),
                fields.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::ShortestPath {
            source,
            target,
            graph,
            fields,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_shortest_path(
                &config,
                &source,
                &target,
                graph.as_deref(),
                fields.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::Neighbors {
            vertex,
            direction,
            limit,
            graph,
            fields,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_neighbors(
                &config,
                &vertex,
                &direction,
                limit,
                graph.as_deref(),
                fields.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::List {})) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_list(&config))
        }
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::Create {
            name,
            edge_definitions,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_create(
                &config,
                &name,
                edge_definitions.as_deref(),
            ))
        }
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::Drop {
            name,
            drop_collections,
            force,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_drop(
                &config,
                &name,
                drop_collections,
                force,
            ))
        }
        Commands::Db(commands::db::DbCmd::Graph(commands::db::DbGraphCmd::Materialize {
            edge,
            dry_run,
            register,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_graph::run_materialize(
                &config,
                edge.as_deref(),
                dry_run,
                register,
            ))
        }
        // ── Native DB schema commands ────────────────────────────────
        Commands::Db(commands::db::DbCmd::Schema(commands::db::DbSchemaCmd::Init {
            seed,
            force,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_schema::run_init(&config, &seed, force))
        }
        Commands::Db(commands::db::DbCmd::Schema(commands::db::DbSchemaCmd::List {})) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_schema::run_list(&config))
        }
        Commands::Db(commands::db::DbCmd::Schema(commands::db::DbSchemaCmd::Show { name })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_schema::run_show(&config, &name))
        }
        Commands::Db(commands::db::DbCmd::Schema(commands::db::DbSchemaCmd::Version {})) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_schema::run_version(&config))
        }
        // Managed database setup (#225)
        Commands::Db(commands::db::DbCmd::Setup(commands::db_setup::DbSetupCmd::Run(args))) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_setup::run_run(&config, args))
        }
        Commands::Db(commands::db::DbCmd::Setup(commands::db_setup::DbSetupCmd::Inspect {
            operation_id,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_setup::run_inspect(&config, &operation_id))
        }
        Commands::Db(commands::db::DbCmd::Setup(commands::db_setup::DbSetupCmd::Diagnose {
            operation_id,
        })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::db_setup::run_diagnose(&config, &operation_id))
        }
        // ── Native system commands ────────────────────────────────────
        Commands::Status { verbose } => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::system::run_status(&config, verbose, &format))
        }
        Commands::Orient { collection } => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::system::run_orient(
                &config,
                collection.as_deref(),
                &format,
            ))
        }
        // ── Native task commands ───────────────────────────────────────
        Commands::Task(commands::task::TaskCmd::List {
            status,
            r#type,
            parent,
            limit,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_list(
                &config,
                status.as_deref(),
                r#type.as_deref(),
                parent.as_deref(),
                limit,
                &format,
            ))
        }
        Commands::Task(commands::task::TaskCmd::Show { key }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_show(&config, &key, &format))
        }
        Commands::Task(commands::task::TaskCmd::Create {
            title,
            description,
            r#type,
            parent,
            priority,
            tags,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_create(
                &config,
                &title,
                description.as_deref(),
                &r#type,
                parent.as_deref(),
                priority.as_deref(),
                &tags,
            ))
        }
        Commands::Task(commands::task::TaskCmd::Update {
            key,
            title,
            description,
            priority,
            add_tags,
            remove_tags,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_update(
                &config,
                hades_core::dispatch::TaskUpdateParams {
                    key,
                    title,
                    description,
                    priority,
                    status: None,
                    add_tags,
                    remove_tags,
                },
            ))
        }
        Commands::Task(commands::task::TaskCmd::Close { key, message }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_close(
                &config,
                &key,
                message.as_deref(),
            ))
        }
        Commands::Task(commands::task::TaskCmd::Start { key }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_start(&config, &key))
        }
        Commands::Task(commands::task::TaskCmd::Review { key, message }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_review(
                &config,
                &key,
                message.as_deref(),
            ))
        }
        Commands::Task(commands::task::TaskCmd::Approve { key, human }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_approve(&config, &key, human))
        }
        Commands::Task(commands::task::TaskCmd::Block {
            key,
            message,
            blocker,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_block(
                &config,
                &key,
                message.as_deref(),
                blocker.as_deref(),
            ))
        }
        Commands::Task(commands::task::TaskCmd::Unblock { key }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_unblock(&config, &key))
        }
        Commands::Task(commands::task::TaskCmd::Handoff { key, message }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_handoff(
                &config,
                &key,
                message.as_deref(),
            ))
        }
        Commands::Task(commands::task::TaskCmd::HandoffShow { key }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_handoff_show(
                &config, &key, &format,
            ))
        }
        Commands::Task(commands::task::TaskCmd::Context { key }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_context(&config, &key))
        }
        Commands::Task(commands::task::TaskCmd::Log { key, limit }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_log(&config, &key, limit))
        }
        Commands::Task(commands::task::TaskCmd::Sessions { key }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_sessions(&config, &key))
        }
        Commands::Task(commands::task::TaskCmd::Dep {
            key,
            add,
            remove,
            graph,
        }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_dep(
                &config,
                &key,
                add.as_deref(),
                remove.as_deref(),
                graph,
            ))
        }
        Commands::Task(commands::task::TaskCmd::Usage) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_usage(&config))
        }
        Commands::Task(commands::task::TaskCmd::GraphIntegration {}) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::task_mgmt::run_graph_integration(&config, &format))
        }
        // All TaskCmd variants are handled natively above.

        // ── Embed commands ────────────────────────────────────────────
        Commands::Embed(EmbedCmd::Text { text }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::embed_mgmt::run_embed_text(
                &config, &text, &format,
            ))
        }
        Commands::Embed(EmbedCmd::Service(EmbedServiceCmd::Status)) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::embed_mgmt::run_service_status(&config))
        }
        Commands::Embed(EmbedCmd::Service(EmbedServiceCmd::Start { foreground })) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::embed_mgmt::run_service_start(&config, foreground))
        }
        Commands::Embed(EmbedCmd::Service(EmbedServiceCmd::Stop)) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::embed_mgmt::run_service_stop())
        }
        Commands::Embed(EmbedCmd::Gpu(EmbedGpuCmd::Status)) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::embed_mgmt::run_gpu_status(&config))
        }
        Commands::Embed(EmbedCmd::Gpu(EmbedGpuCmd::List)) => commands::embed_mgmt::run_gpu_list(),

        // ── Extract command ───────────────────────────────────────────
        Commands::Extract { file, output } => {
            commands::embed_mgmt::run_extract(&file, &format, output.as_deref())
        }

        // ── Smell & compliance commands ──────────────────────────────
        Commands::Smell(SmellCmd::Check { path, verbose }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::smell_mgmt::run_smell_check(
                &config, &path, &format, verbose,
            ))
        }
        Commands::Smell(SmellCmd::Verify { path, claims }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::smell_mgmt::run_smell_verify(
                &config, &path, &claims,
            ))
        }
        Commands::Smell(SmellCmd::Report { path, output }) => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::smell_mgmt::run_smell_report(
                &config,
                &path,
                output.as_deref(),
                &format,
            ))
        }
        Commands::Link {
            source_id,
            claims,
            force,
        } => {
            init_tracing();
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(commands::smell_mgmt::run_link(
                &config, &source_id, &claims, force,
            ))
        }
    }
}

#[cfg(test)]
mod format_contract_tests {
    use super::*;
    use clap::CommandFactory;

    /// The s11 flags parse under their documented names.
    #[test]
    fn the_mcp_tls_and_clients_flags_parse() {
        let cli = Cli::try_parse_from([
            "hades",
            "daemon",
            "--mcp-bind",
            "127.0.0.1:10443",
            "--mcp-clients-file",
            "/etc/hades/mcp-clients.yaml",
            "--mcp-tls-cert",
            "/etc/hades/mcp-tls.crt",
            "--mcp-tls-key",
            "/etc/hades/mcp-tls.key",
        ]);
        assert!(cli.is_ok(), "{:?}", cli.err());
    }

    /// s34: the two account flags parse, and neither means anything without
    /// the endpoint they configure.
    #[test]
    fn the_account_flags_parse_and_need_the_endpoint() {
        let base = [
            "hades",
            "daemon",
            "--mcp-bind",
            "127.0.0.1:10443",
            "--mcp-clients-file",
            "/c",
            "--mcp-tls-cert",
            "/crt",
            "--mcp-tls-key",
            "/key",
        ];
        let with = [
            &base[..],
            &[
                "--mcp-users-dir",
                "/etc/hades/users",
                "--mcp-require-accounts",
            ][..],
        ]
        .concat();
        let Commands::Daemon {
            mcp_users_dir,
            mcp_require_accounts,
            ..
        } = Cli::try_parse_from(with).unwrap().command
        else {
            panic!("not the daemon command");
        };
        assert_eq!(mcp_users_dir, Some(PathBuf::from("/etc/hades/users")));
        assert!(mcp_require_accounts);
        for alone in [
            &["--mcp-users-dir", "/u"][..],
            &["--mcp-require-accounts"][..],
        ] {
            let args = [&["hades", "daemon"][..], alone].concat();
            assert!(Cli::try_parse_from(args).is_err(), "{alone:?}");
        }
    }

    /// s34: the environment form of each account flag. Read off the clap
    /// definition, because setting a variable here would race other tests.
    #[test]
    fn the_account_flags_have_their_environment_names() {
        let command = Cli::command();
        let daemon = command.find_subcommand("daemon").unwrap();
        for (long, env) in [
            ("mcp-users-dir", "HADES_MCP_USERS_DIR"),
            ("mcp-require-accounts", "HADES_MCP_REQUIRE_ACCOUNTS"),
        ] {
            let arg = daemon
                .get_arguments()
                .find(|a| a.get_long() == Some(long))
                .unwrap_or_else(|| panic!("no --{long}"));
            assert_eq!(arg.get_env().and_then(|e| e.to_str()), Some(env), "{long}");
        }
    }

    /// g13 step 2: the folder needs the endpoint, the limits need the folder, and
    /// each value reaches its own field.
    #[test]
    fn the_user_file_settings_need_the_folder() {
        const MIB: u64 = 1024 * 1024;
        let base = [
            "hades",
            "daemon",
            "--mcp-bind",
            "127.0.0.1:10443",
            "--mcp-clients-file",
            "/c",
            "--mcp-tls-cert",
            "/crt",
            "--mcp-tls-key",
            "/key",
        ];
        let folder = ["--mcp-user-files-dir", "/var/lib/hades/user-files"];
        let options = |more: &[&str]| {
            let cli = Cli::try_parse_from([&base[..], more].concat())?;
            let (_, mcp) = daemon_options(cli.command)?;
            anyhow::Ok(mcp.expect("the endpoint is on").user_files)
        };

        assert_eq!(options(&[]).unwrap(), None);
        let set = options(&folder).unwrap().unwrap();
        assert_eq!(set.dir, PathBuf::from("/var/lib/hades/user-files"));
        let of = |limits: hades_core::home::files::FileLimits| {
            [limits.max_file, limits.max_user, limits.reserve].map(|bytes| bytes / MIB)
        };
        assert_eq!(of(set.limits), [256, 20_480, 10_240]);
        let named = [
            &folder[..],
            &["--mcp-user-file-max-mib", "1"],
            &["--mcp-user-files-max-mib", "2"],
            &["--mcp-user-files-reserve-mib", "0"],
        ]
        .concat();
        assert_eq!(of(options(&named).unwrap().unwrap().limits), [1, 2, 0]);

        assert!(Cli::try_parse_from([&["hades", "daemon"][..], &folder].concat()).is_err());
        for flag in [
            "--mcp-user-file-max-mib",
            "--mcp-user-files-max-mib",
            "--mcp-user-files-reserve-mib",
        ] {
            let said = options(&[flag, "5"]).unwrap_err().to_string();
            assert!(said.contains("--mcp-user-files-dir"), "{flag}: {said}");
            let zero = options(&[&folder[..], &[flag, "0"]].concat());
            assert_eq!(zero.is_ok(), flag == "--mcp-user-files-reserve-mib");
        }
        let said = options(&[&folder[..], &["--mcp-user-file-max-mib", "513"]].concat())
            .unwrap_err()
            .to_string();
        assert!(
            said.starts_with("--mcp-user-file-max-mib is at most 512"),
            "{said}"
        );
    }

    /// g13 step 2: their environment names, read off the clap definition as above.
    #[test]
    fn the_user_file_settings_have_their_environment_names() {
        let command = Cli::command();
        let daemon = command.find_subcommand("daemon").unwrap();
        for (long, env) in [
            ("mcp-user-files-dir", "HADES_MCP_USER_FILES_DIR"),
            ("mcp-user-file-max-mib", "HADES_MCP_USER_FILE_MAX_MIB"),
            ("mcp-user-files-max-mib", "HADES_MCP_USER_FILES_MAX_MIB"),
            (
                "mcp-user-files-reserve-mib",
                "HADES_MCP_USER_FILES_RESERVE_MIB",
            ),
        ] {
            let arg = daemon
                .get_arguments()
                .find(|a| a.get_long() == Some(long))
                .unwrap_or_else(|| panic!("no --{long}"));
            assert_eq!(arg.get_env().and_then(|e| e.to_str()), Some(env), "{long}");
        }
    }

    /// g9: the flag parses, and means nothing without the endpoint.
    #[test]
    fn the_client_cert_flag_parses_and_needs_the_endpoint() {
        let cli = Cli::try_parse_from([
            "hades",
            "daemon",
            "--mcp-bind",
            "127.0.0.1:10443",
            "--mcp-clients-file",
            "/c",
            "--mcp-tls-cert",
            "/crt",
            "--mcp-tls-key",
            "/key",
            "--mcp-require-client-certs",
        ])
        .unwrap();
        let Commands::Daemon {
            mcp_require_client_certs,
            ..
        } = cli.command
        else {
            panic!("not the daemon command");
        };
        assert!(mcp_require_client_certs);
        assert!(Cli::try_parse_from(["hades", "daemon", "--mcp-require-client-certs"]).is_err());
    }

    /// g9: its environment form, read off the clap definition as above.
    #[test]
    fn the_client_cert_flag_has_its_environment_name() {
        let command = Cli::command();
        let daemon = command.find_subcommand("daemon").unwrap();
        let arg = daemon
            .get_arguments()
            .find(|a| a.get_long() == Some("mcp-require-client-certs"))
            .expect("no --mcp-require-client-certs");
        assert_eq!(
            arg.get_env().and_then(|e| e.to_str()),
            Some("HADES_MCP_REQUIRE_CLIENT_CERTS")
        );
    }

    #[test]
    fn export_help_states_its_jsonl_default() {
        let error = Cli::try_parse_from(["hades", "db", "export", "--help"])
            .err()
            .unwrap();
        assert_eq!(error.kind(), clap::error::ErrorKind::DisplayHelp);
        assert!(
            error
                .to_string()
                .contains("jsonl (default and only supported format)")
        );
    }

    #[test]
    fn raw_format_is_scoped_to_embed_text() {
        let cli = Cli::try_parse_from(["hades", "embed", "text", "hello", "-f", "raw"]).unwrap();
        assert_eq!(cli.format.as_deref(), Some("raw"));
        assert!(matches!(
            cli.command,
            Commands::Embed(EmbedCmd::Text { .. })
        ));
        cli.validate_format_scope().unwrap();

        for args in [
            &["hades", "status", "-f", "raw"][..],
            &["hades", "db", "export", "documents", "-f", "raw"][..],
            &["hades", "-f", "raw", "embed", "service", "status"][..],
        ] {
            let error = Cli::try_parse_from(args)
                .unwrap()
                .validate_format_scope()
                .expect_err("raw must be refused outside embed text");
            assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
            assert!(error.to_string().contains("hades embed text"), "{error}");
        }
    }

    #[test]
    fn every_rendered_command_accepts_format_and_ingest_force_is_long_only() {
        fn visit(mut command: clap::Command, path: Vec<String>) {
            let help = command.render_long_help().to_string();
            assert!(help.contains("--format"), "{}: {help}", path.join(" "));
            for format in ["json", "jsonl", "table"] {
                let mut args = path.clone();
                args.extend(["-f".into(), format.into(), "--help".into()]);
                let error = Cli::try_parse_from(args).err().expect("help must exit");
                assert_eq!(error.kind(), clap::error::ErrorKind::DisplayHelp);
            }
            for child in command.get_subcommands() {
                if child.get_name() == "help" {
                    continue;
                }
                let mut path = path.clone();
                path.push(child.get_name().into());
                visit(child.clone(), path);
            }
        }
        let mut command = Cli::command();
        command.build();
        visit(command, vec!["hades".into()]);
        assert!(matches!(
            Cli::try_parse_from(["hades", "ingest", "--force", "-f", "json"])
                .unwrap()
                .command,
            Commands::Ingest { force: true, .. }
        ));
        assert!(matches!(
            Cli::try_parse_from(["hades", "codebase", "ingest", ".", "--force", "-f", "json"])
                .unwrap()
                .command,
            Commands::Codebase(CodebaseCmd::Ingest { force: true, .. })
        ));
    }
}

/// `db index-verify` refuses an argument out of bounds by name, before a client
/// exists (s32).
#[cfg(test)]
mod index_verify_parse_tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from([&["hades", "db", "index-verify"], args].concat())
    }

    /// Every one of `bad` is refused with a message that holds `bounds`.
    fn refused(flag: &str, bad: &[&str], bounds: [&str; 2]) {
        for value in bad {
            let Err(error) = parse(&[flag, value]) else {
                panic!("{flag} {value} was accepted");
            };
            let message = error.to_string();
            assert!(bounds.iter().all(|b| message.contains(b)), "{message}");
        }
    }

    #[test]
    fn the_defaults_are_the_documented_ones() {
        let Commands::Db(commands::db::DbCmd::IndexVerify {
            collection,
            probes,
            limit,
            min_overlap,
        }) = parse(&[]).unwrap().command
        else {
            panic!("not index-verify");
        };
        assert_eq!((collection, probes, limit), (None, 20, 10));
        assert_eq!(min_overlap, 0.95);
    }

    #[test]
    fn probes_are_held_to_200() {
        refused("--probes", &["0", "201", "-1"], ["1..", "200"]);
        for good in ["1", "200"] {
            parse(&["--probes", good]).unwrap();
        }
    }

    #[test]
    fn the_limit_is_held_to_what_a_search_allows() {
        refused("--limit", &["0", "1001", "-1"], ["1..", "1000"]);
        for good in ["1", "1000"] {
            parse(&["--limit", good]).unwrap();
        }
    }

    #[test]
    fn the_overlap_is_held_to_a_share() {
        let bad = ["-0.1", "1.01", "NaN", "inf", "most"];
        refused("--min-overlap", &bad, ["0.0", "1.0"]);
        for good in ["0", "0.0", "1", "1.0"] {
            parse(&["--min-overlap", good]).unwrap();
        }
    }
}

#[cfg(test)]
mod db_setup_parse_tests {
    use super::*;

    /// `db setup run --database` names the database to create (the spec's flag). It shares
    /// the id of the global `--database`, so clap also writes its value to the global
    /// target. That is harmless: setup builds its admin client against `_system` and never
    /// reads the configured database name. A distinct id would make clap refuse the
    /// duplicate long flag (#225).
    #[test]
    fn setup_database_flag_names_the_new_database() {
        let cli = Cli::try_parse_from([
            "hades",
            "--db",
            "elsewhere",
            "db",
            "setup",
            "run",
            "--database",
            "managed",
            "--provider",
            "p",
            "--operation-id",
            "o",
            "--generation",
            "g",
            "--chunking",
            "conventional",
            "--passage-tokens",
            "500",
            "--overlap-tokens",
            "200",
        ])
        .unwrap();
        assert_eq!(cli.database.as_deref(), Some("managed"));
        let Commands::Db(commands::db::DbCmd::Setup(commands::db_setup::DbSetupCmd::Run(args))) =
            cli.command
        else {
            panic!("expected db setup run");
        };
        assert_eq!(args.database, "managed");
    }
}

#[cfg(test)]
mod user_parse_tests {
    use super::*;

    const PATHS: [&str; 4] = ["--clients-file", "/c", "--users-dir", "/u"];

    #[test]
    fn user_add_takes_its_database_from_the_global_flag() {
        let args = [
            &[
                "hades",
                "user",
                "add",
                "laptop",
                "--db",
                "laptop_kb",
                "--token-file",
                "/t",
            ][..],
            &PATHS[..],
        ]
        .concat();
        let cli = Cli::try_parse_from(args).unwrap();
        assert_eq!(cli.database.as_deref(), Some("laptop_kb"));
        let Commands::User(UserCmd::Add(add)) = cli.command else {
            panic!("expected user add");
        };
        assert_eq!(add.name, "laptop");
        assert_eq!(add.tier, commands::mcp_clients::ClientTier::Read);
        assert_eq!(add.common.service_account, "hades");
        assert_eq!(
            add.common.arango_socket,
            std::path::Path::new("/run/arangodb3/arangodb.sock")
        );
    }

    #[test]
    fn a_typed_root_password_never_prints() {
        let args = [
            &[
                "hades",
                "user",
                "add",
                "laptop",
                "--token-file",
                "/t",
                "--root-password",
                "typed-s3cret",
            ][..],
            &PATHS[..],
        ]
        .concat();
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(!format!("{:?}", cli.command).contains("typed-s3cret"));
    }

    /// `user` with `args`, and the paths that every subcommand needs.
    fn parse_user(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from([&["hades", "user"][..], args, &PATHS[..]].concat())
    }

    #[test]
    fn user_add_takes_a_token_file_or_an_identity_folder_and_not_both() {
        use clap::error::ErrorKind;
        let with = |more: &[&str]| {
            parse_user(&[&["add", "laptop", "--db", "laptop_kb"][..], more].concat())
        };
        for (more, kind) in [
            (&[][..], ErrorKind::MissingRequiredArgument),
            (
                &["--identity-dir", "/d", "--token-file", "/t"],
                ErrorKind::ArgumentConflict,
            ),
        ] {
            let e = with(more).err().expect("a usage error");
            assert_eq!(e.kind(), kind, "{e}");
        }
        let cli = with(&["--identity-dir", "/d", "--endpoint-cert", "/e"]).unwrap();
        let Commands::User(UserCmd::Add(args)) = cli.command else {
            panic!("expected user add");
        };
        let path = std::path::Path::new;
        assert_eq!(args.identity_dir.as_deref(), Some(path("/d")));
        assert_eq!(args.common.endpoint_cert.as_deref(), Some(path("/e")));
        assert_eq!(args.token_file, None);
    }

    #[test]
    fn user_transfer_needs_the_token_file_of_a_new_user_and_only_then() {
        let transfer = ["transfer", "--db", "laptop_kb", "--to", "desk"];
        let with = |more: &[&str]| parse_user(&[&transfer[..], more].concat());
        for more in [
            &["--new"][..],
            &["--token-file", "/t"],
            &["--tier", "provision"],
        ] {
            let e = with(more).err().expect("a usage error");
            assert_eq!(
                e.kind(),
                clap::error::ErrorKind::MissingRequiredArgument,
                "{e}"
            );
        }
        let cli = with(&["--new", "--token-file", "/t"]).unwrap();
        assert_eq!(cli.database.as_deref(), Some("laptop_kb"));
        let Commands::User(UserCmd::Transfer(args)) = cli.command else {
            panic!("expected user transfer");
        };
        assert!(args.new && args.to == "desk");
        assert_eq!(args.tier, commands::mcp_clients::ClientTier::Read);
        with(&[]).unwrap();
    }

    #[test]
    fn user_remove_takes_force_as_a_short_flag() {
        for (flags, forced) in [(&["-y"][..], true), (&["--force"], true), (&[], false)] {
            let cli = parse_user(&[&["remove", "laptop"][..], flags].concat()).unwrap();
            let Commands::User(UserCmd::Remove(args)) = cli.command else {
                panic!("expected user remove");
            };
            assert_eq!((args.name.as_str(), args.force), ("laptop", forced));
        }
    }

    #[test]
    fn user_rotate_needs_at_least_one_thing_to_rotate() {
        let e = parse_user(&["rotate", "laptop"]).err().expect("an error");
        assert_eq!(
            e.kind(),
            clap::error::ErrorKind::MissingRequiredArgument,
            "{e}"
        );
        // A new token of its own beside a new pair would be two answers to one
        // question (g9).
        let both = ["--identity-dir", "/d", "--token-file", "/t"];
        let e = parse_user(&[&["rotate", "laptop"][..], &both].concat());
        let e = e.err().expect("a usage error");
        assert_eq!(e.kind(), clap::error::ErrorKind::ArgumentConflict, "{e}");
        for (flags, password, token, identity) in [
            (&["--password"][..], true, false, false),
            (&["--token-file", "/t"], false, true, false),
            (&["--password", "--token-file", "/t"], true, true, false),
            (&["--identity-dir", "/d"], false, false, true),
            (&["--password", "--identity-dir", "/d"], true, false, true),
        ] {
            let cli = parse_user(&[&["rotate", "laptop"][..], flags].concat()).unwrap();
            let Commands::User(UserCmd::Rotate(args)) = cli.command else {
                panic!("expected user rotate");
            };
            assert_eq!(args.name, "laptop");
            assert_eq!(
                (
                    args.password,
                    args.token_file.is_some(),
                    args.identity_dir.is_some()
                ),
                (password, token, identity)
            );
        }
    }

    #[test]
    fn user_agent_add_and_remove_parse() {
        use clap::error::ErrorKind;
        use commands::user_agent::AgentCmd;
        let add = ["agent", "add", "reader", "--of", "laptop"];
        for (flags, token, identity) in [
            (["--token-file", "/t"], true, false),
            (["--identity-dir", "/d"], false, true),
        ] {
            let cli = parse_user(&[&add[..], &flags[..]].concat()).unwrap();
            let Commands::User(UserCmd::Agent(AgentCmd::Add(args))) = cli.command else {
                panic!("expected user agent add");
            };
            assert_eq!((args.name.as_str(), args.of.as_str()), ("reader", "laptop"));
            assert_eq!(
                (args.token_file.is_some(), args.identity_dir.is_some()),
                (token, identity)
            );
        }
        let both = ["--token-file", "/t", "--identity-dir", "/d"];
        for (more, kind) in [
            (&[][..], ErrorKind::MissingRequiredArgument),
            (&both[..], ErrorKind::ArgumentConflict),
        ] {
            let refused = parse_user(&[&add[..], more].concat()).err().unwrap();
            assert_eq!(refused.kind(), kind);
        }
        let without_user = parse_user(&["agent", "add", "reader", "--token-file", "/t"]);
        let kind = without_user.err().unwrap().kind();
        assert_eq!(kind, ErrorKind::MissingRequiredArgument);

        let cli = parse_user(&["agent", "remove", "reader"]).unwrap();
        let Commands::User(UserCmd::Agent(AgentCmd::Remove(args))) = cli.command else {
            panic!("expected user agent remove");
        };
        assert_eq!(args.name, "reader");
    }

    #[test]
    fn user_list_takes_files_only() {
        for (flags, files_only) in [(&["list"][..], false), (&["list", "--files-only"], true)] {
            let cli = parse_user(flags).unwrap();
            let Commands::User(UserCmd::List(args)) = cli.command else {
                panic!("expected user list");
            };
            assert_eq!(args.files_only, files_only);
        }
    }

    /// Read off the clap definition, because setting a variable here would race
    /// other tests.
    #[test]
    fn the_user_flags_have_their_environment_names() {
        use clap::CommandFactory;
        let command = Cli::command();
        let add = command
            .find_subcommand("user")
            .and_then(|user| user.find_subcommand("add"))
            .unwrap();
        for (long, env) in [
            ("clients-file", Some("HADES_MCP_CLIENTS_FILE")),
            ("users-dir", Some("HADES_MCP_USERS_DIR")),
            // The one that the daemon reads its own certificate from.
            ("endpoint-cert", Some("HADES_MCP_TLS_CERT")),
            ("root-password", None),
            ("root-password-file", None),
        ] {
            let arg = add
                .get_arguments()
                .find(|a| a.get_long() == Some(long))
                .unwrap_or_else(|| panic!("no --{long}"));
            assert_eq!(arg.get_env().and_then(|e| e.to_str()), env, "{long}");
        }
    }
}

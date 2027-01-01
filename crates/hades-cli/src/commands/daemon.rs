//! Unix domain socket daemon server.
//!
//! Binds to a socket (default `/run/hades/hades.sock`), accepts
//! connections, reads length-prefixed JSON requests, hands each payload
//! to the transport-agnostic service layer in [`hades_core::service`],
//! and writes length-prefixed JSON responses.
//!
//! This module owns only transport concerns: socket lifecycle, framing,
//! payload limits, and idle timeouts. Parsing, session policy, tier
//! authorization, and dispatch live in `hades_core::service`. Unix
//! socket peers are local operators, so connections here run under
//! [`ConnectionPolicy::local_admin`].

use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::signal;
use tokio::time::timeout;

use hades_core::config::HadesConfig;
use hades_core::db::ArangoPool;
use hades_core::dispatch::DaemonResponse;
use hades_core::home::files::UserFiles;
use hades_core::service::{self, ConnectionPolicy};

use super::mcp_server;
use super::mcp_user_files::{UserFilesOptions, UserFilesRoot};

/// Options for the optional LAN MCP endpoint (#155).
#[derive(Debug, Clone)]
pub struct McpOptions {
    /// Deny direct knowledge writes on this MCP endpoint.
    pub guided_reading: bool,
    /// Explicit bind address, e.g. `192.168.0.10:8088`. Must be loopback,
    /// RFC1918, or IPv6 unique-local — validated before any socket opens.
    pub bind: String,
    /// The clients file (s11): each client's name, tier and token hash.
    /// Required; the endpoint never serves unauthenticated.
    pub clients_file: std::path::PathBuf,
    /// PEM certificate chain the endpoint serves. Required: HTTPS only.
    pub tls_cert: std::path::PathBuf,
    /// PEM private key for `tls_cert`, not readable by other users.
    pub tls_key: std::path::PathBuf,
    /// Folder of `<account>.password` files (s34). Needed once any client in
    /// the clients file has an `arango_user`.
    pub users_dir: Option<std::path::PathBuf>,
    /// Refuse to start while any client has neither an account (s34) nor a user
    /// it is an agent of (g8), so that none is left running on the shared login
    /// by omission.
    pub require_accounts: bool,
    /// Refuse a client with no certificate in the handshake, and refuse to
    /// start while any client lists none (g9).
    pub require_client_certs: bool,
    /// Databases served in addition to the configured default. The
    /// endpoint refuses any database not on this list or under a provisioning
    /// prefix, and never provisions one that matches no prefix (#193).
    pub extra_dbs: Vec<String>,
    /// Database name prefixes this endpoint may create, seed or ingest into.
    /// Empty means it may provision nothing, which is the default.
    pub provision_db_prefixes: Vec<String>,
    /// Directories this endpoint may ingest from. Empty means nothing, which is
    /// the default. A path must canonicalize to somewhere inside one of these,
    /// so `..` and symlinks cannot walk out.
    pub provision_ingest_roots: Vec<std::path::PathBuf>,
    /// Directories `db_figure` may read a picture's source file from
    /// (`--mcp-attach-root`). Empty means the ingest roots; with those empty
    /// too, a client sees only the pictures in its own part of `user_files`,
    /// and one without a part sees none.
    pub attach_roots: Vec<std::path::PathBuf>,
    /// Where the files that users upload are kept (g13 step 2). `None` keeps
    /// none.
    pub user_files: Option<UserFilesOptions>,
    /// Origin allowlist from `--mcp-allowed-origin`; empty defers to the
    /// environment, then the config file.
    pub allowed_origins: Vec<String>,
}

/// Environment variable that supplies the Origin allowlist when no flag does.
const ALLOWED_ORIGINS_ENV: &str = "HADES_MCP_ALLOWED_ORIGINS";

/// Pick the Origin allowlist: flag, else environment, else `hades.yaml`. The
/// first non-empty source replaces the rest rather than merging with them, so
/// an operator can narrow a list a file widened to any non-empty list. An empty
/// flag or environment value counts as unset, so it cannot narrow a file's list
/// to nothing; emptying it means editing the file, as `docs/mcp-deployment.md`
/// says. There is deliberately no sentinel for "empty". The winner is
/// validated. Pure over its inputs so precedence is testable without touching
/// process env; the caller passes the env value in.
pub fn resolve_allowed_origins(
    cli: &[String],
    env: Option<&str>,
    config: &[String],
) -> Result<Vec<String>> {
    let from_env: Vec<String> = env
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| v.split(',').map(|e| e.trim().to_string()).collect())
        .unwrap_or_default();
    let chosen = if !cli.is_empty() {
        cli
    } else if !from_env.is_empty() {
        &from_env
    } else {
        config
    };
    mcp_server::validate_allowed_origins(chosen)
}

/// The MCP endpoint's connection policy, from its flags. Pure over `opts`, so
/// the startup rules are testable without opening a socket.
fn mcp_policy(opts: &McpOptions) -> Result<ConnectionPolicy> {
    // Provisioning needs BOTH a name prefix and an ingest root. The
    // earlier `&&` here enabled it when either was given, so
    // `--mcp-ingest-root` alone granted a LAN token the ingest command
    // with no bound on which database it could write, which is the
    // opposite of what the flag help and the deployment document say.
    //
    // A blank prefix is rejected rather than ignored: it is a prefix of
    // every name, so it would widen both the creation gate and the MCP
    // read allowlist to everything. Checked before the listener opens,
    // like the bind and token checks around it.
    for prefix in &opts.provision_db_prefixes {
        anyhow::ensure!(
            !prefix.trim().is_empty(),
            "--mcp-db-prefix was given an empty value, which would permit \
             every database name. Remove the flag to disable provisioning."
        );
    }
    let mut policy = if opts.guided_reading {
        anyhow::ensure!(
            !opts.provision_db_prefixes.is_empty(),
            "--mcp-guided-reading requires an explicit --mcp-db-prefix"
        );
        ConnectionPolicy::agent_with_provisioning(service::ProvisioningLimits {
            database_prefixes: opts.provision_db_prefixes.clone(),
            ingest_roots: vec![],
        })
    } else if opts.provision_db_prefixes.is_empty() || opts.provision_ingest_roots.is_empty() {
        if !opts.provision_db_prefixes.is_empty() || !opts.provision_ingest_roots.is_empty() {
            tracing::warn!(
                "provisioning needs both --mcp-db-prefix and --mcp-ingest-root; \
                 only one was given, so it stays disabled"
            );
        }
        ConnectionPolicy::agent_only()
    } else {
        let limits = service::ProvisioningLimits {
            database_prefixes: opts.provision_db_prefixes.clone(),
            ingest_roots: opts.provision_ingest_roots.clone(),
        };
        tracing::warn!(
            prefixes = ?limits.database_prefixes,
            roots = ?limits.ingest_roots,
            "MCP provisioning enabled: this endpoint can create databases and \
             start ingests that read the named directories"
        );
        ConnectionPolicy::agent_with_provisioning(limits)
    };
    policy.guided_reading = opts.guided_reading;
    // `db_figure` reads from the attach roots, defaulting to the ingest roots
    // (design section 8): a picture an agent could have ingested is one it may
    // see. This holds for every policy above, the agent-only one included.
    // With neither flag the list is empty, which on this transport permits no
    // picture. `policy_for` then adds a client's own folder of uploaded files to
    // that client's list (g13 step 2).
    //
    // Blank entries are dropped first: a bare `--mcp-attach-root=` or an empty
    // `HADES_MCP_ATTACH_ROOTS=` is one empty value after clap's delimiter, and
    // it must not stop the default from applying. An empty path matches
    // nothing either way, since it does not canonicalize.
    let named: Vec<_> = opts
        .attach_roots
        .iter()
        .filter(|root| !root.as_os_str().is_empty())
        .cloned()
        .collect();
    policy.attach_roots = if named.is_empty() {
        opts.provision_ingest_roots.clone()
    } else {
        named
    };
    if !policy.attach_roots.is_empty() {
        tracing::info!(roots = ?policy.attach_roots, "MCP db_figure attach roots");
    }
    Ok(policy)
}

/// Default socket path per the daemon protocol spec.
const DEFAULT_SOCKET: &str = "/run/hades/hades.sock";
/// Maximum payload size (16 MiB, per protocol spec).
const MAX_PAYLOAD: u32 = 16 * 1024 * 1024;
/// Idle timeout — close connection if no request received within this window.
const IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// Per-request execution timeout.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// A slow reader must not retain a response indefinitely.
const WRITE_TIMEOUT: Duration = Duration::from_secs(15);

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run the HADES daemon: always the Unix domain socket listener, plus
/// the LAN MCP endpoint when explicitly enabled.
pub async fn run(
    config: &HadesConfig,
    socket_path: Option<&str>,
    mcp: Option<McpOptions>,
) -> Result<()> {
    // Register before either listener can admit an ingestion job. Keep the
    // cleanup path outside run_inner so startup/accept errors also drain owners.
    let mut interrupt = signal::unix::signal(signal::unix::SignalKind::interrupt())?;
    let mut terminate = signal::unix::signal(signal::unix::SignalKind::terminate())?;
    let signals = tokio::spawn(async move {
        tokio::select! { _ = interrupt.recv() => {}, _ = terminate.recv() => {} }
        hades_core::ingest_jobs::begin_shutdown();
    });
    let result = run_inner(config, socket_path, mcp).await;
    let cleanup = hades_core::ingest_jobs::shutdown_and_wait().await;
    signals.abort();
    cleanup.context("ingestion shutdown cleanup failed")?;
    result
}

/// Health-check each route once at startup and warn about any that does not
/// answer. Runs only for a pinned client (fallback off): with fallback on,
/// startup is exactly as it was before s12b and costs no extra request. A dead
/// route only warns, since the daemon still starts and fails closed per request
/// until the proxy returns (spec 2.2). Returns how many routes warned.
async fn warn_unhealthy_routes(pool: &ArangoPool) -> usize {
    if !(pool.reader().is_pinned() && pool.writer().is_pinned()) {
        return 0;
    }
    let health = pool.health_check().await;
    let mut warned = 0;
    for (role, endpoint) in [
        ("reader", &health.route.reader),
        ("writer", &health.route.writer),
    ] {
        if !endpoint.healthy {
            warned += 1;
            tracing::warn!(
                role,
                socket = endpoint.socket.as_deref().unwrap_or(""),
                "ArangoDB proxy route is not answering at startup; requests on it will fail until it returns"
            );
        }
    }
    warned
}

/// Whether the MCP endpoint is on, from its flags, or why they cannot start it.
///
/// Pure over its inputs so the startup refusals are testable without parsing a
/// command line. `retired_token_file` is the hidden `--mcp-token-file`: it is
/// refused even with MCP off, since an environment file still naming it was
/// written for the shared-token endpoint s11 replaced.
pub fn check_mcp_flags(
    bind: Option<&str>,
    clients_file: Option<&Path>,
    tls_cert: Option<&Path>,
    tls_key: Option<&Path>,
    retired_token_file: Option<&Path>,
) -> Result<bool> {
    anyhow::ensure!(
        retired_token_file.is_none(),
        "--mcp-token-file (HADES_MCP_TOKEN_FILE) was replaced by --mcp-clients-file \
         (HADES_MCP_CLIENTS_FILE) in s11: each client now has its own entry with a tier \
         and a token hash. See \"Clients and credentials\" in docs/mcp-deployment.md."
    );
    let Some(_) = bind else {
        anyhow::ensure!(
            clients_file.is_none() && tls_cert.is_none() && tls_key.is_none(),
            "--mcp-clients-file, --mcp-tls-cert and --mcp-tls-key require --mcp-bind \
             (or HADES_MCP_BIND)"
        );
        return Ok(false);
    };
    anyhow::ensure!(
        clients_file.is_some(),
        "--mcp-bind requires --mcp-clients-file (or HADES_MCP_CLIENTS_FILE): the MCP \
         endpoint never serves unauthenticated"
    );
    anyhow::ensure!(
        tls_cert.is_some() && tls_key.is_some(),
        "the MCP endpoint serves only https: --mcp-bind requires --mcp-tls-cert and \
         --mcp-tls-key (or HADES_MCP_TLS_CERT and HADES_MCP_TLS_KEY)"
    );
    Ok(true)
}

/// Everything the MCP endpoint needs before its listener opens.
struct PreparedMcp {
    addr: std::net::SocketAddr,
    app: axum::Router,
    tls: Arc<rustls::ServerConfig>,
    shutdown: mcp_server::EndpointShutdown,
    /// Each client's folder for uploaded files, to be cleared of unfinished ones
    /// when the address is bound (g13 step 2).
    user_files: Vec<(String, UserFiles)>,
    /// The same folders, each with a pool on its user's database.
    user_pools: Vec<(ArangoPool, UserFiles)>,
}

/// The folder for the files that users upload, checked against every shared
/// folder of the endpoint, or `None` when none is set (g13 step 2).
///
/// Both lists are compared whole, also a root that the other settings leave
/// unused: the next change of a flag could put it to use.
fn user_files_root(opts: &McpOptions) -> Result<Option<UserFilesRoot>> {
    let Some(files) = &opts.user_files else {
        return Ok(None);
    };
    let shared: Vec<_> = opts
        .provision_ingest_roots
        .iter()
        .chain(&opts.attach_roots)
        // An empty setting gives one blank entry, as in `mcp_policy`.
        .filter(|root| !root.as_os_str().is_empty())
        .cloned()
        .collect();
    UserFilesRoot::load(&files.dir, files.limits, &shared).map(Some)
}

/// Check and build the MCP endpoint without opening a socket: the bind
/// policy, clients file, client accounts and their password files, Origin
/// allowlist, endpoint policy, the folder for uploaded files, each client's
/// tier and login, and the TLS pair, then the app. Any failure stops daemon
/// startup here, so a misconfigured endpoint never listens. It writes nothing.
fn prepare_mcp(config: &HadesConfig, opts: McpOptions) -> Result<PreparedMcp> {
    let addr: std::net::SocketAddr = opts
        .bind
        .parse()
        .with_context(|| format!("invalid MCP bind address '{}'", opts.bind))?;
    mcp_server::ensure_private_bind(&addr)?;
    let clients = super::mcp_clients::ClientSet::load(&opts.clients_file)?;
    // s34: read straight after the clients file, so that a login that cannot
    // be used stops startup before anything else is built.
    let accounts = super::mcp_accounts::AccountSet::load(
        &clients,
        opts.users_dir.as_deref(),
        opts.require_accounts,
    )?;
    // g9: a stated end date never refuses a client, so startup goes on and the
    // log is where the operator learns that a certificate is due for rotation.
    let today = chrono::Utc::now().date_naive();
    for warning in super::mcp_client_certs::lifetime_warnings(&clients, today) {
        let message = if warning.days_left >= 0 {
            "MCP client certificate nears its stated end date"
        } else {
            "MCP client certificate is past its stated end date and works until it is rotated"
        };
        tracing::warn!(
            client = %warning.client,
            fingerprint = %warning.fingerprint,
            cert_not_after = %warning.not_after,
            days_left = warning.days_left,
            "{message}"
        );
    }
    let allowed_origins = resolve_allowed_origins(
        &opts.allowed_origins,
        std::env::var(ALLOWED_ORIGINS_ENV).ok().as_deref(),
        &config.mcp.allowed_origins,
    )?;
    if allowed_origins.is_empty() {
        tracing::info!(
            "MCP allowed origins: none; every request carrying a browser \
             Origin header is refused (requests without one are unaffected)"
        );
    } else {
        tracing::info!(origins = ?allowed_origins, "MCP allowed origins");
    }
    let policy = mcp_policy(&opts)?;
    // g9: read off the entries before the next line takes them.
    let client_certs = super::mcp_client_certs::ClientCertPolicy::for_clients(
        &clients,
        opts.require_client_certs,
    )?;
    let files = user_files_root(&opts)?;
    let clients = mcp_server::ClientPolicies::new(clients, &accounts, &policy, files.as_ref())?;
    let user_files = clients.user_files();
    let user_pools = clients.user_pools(config);
    if files.is_some() {
        tracing::info!(
            users = user_files.len(),
            "MCP endpoint keeps the files that users upload"
        );
    }
    tracing::info!(
        clients = ?clients.names(),
        accounts = accounts.len(),
        client_certificates = %client_certs,
        "MCP clients loaded"
    );
    let tls = super::mcp_tls::load_tls(&opts.tls_cert, &opts.tls_key, &client_certs)?;
    // One gate for the process: every request's server shares its permits,
    // and shutdown drains the dispatches it tracks.
    let gate = mcp_server::DispatchGate::new(mcp_server::DISPATCH_PERMITS);
    let shutdown = mcp_server::EndpointShutdown::new(gate.clone());
    let app = mcp_server::build_app(
        &addr,
        config.clone(),
        clients,
        allowed_origins,
        &opts.extra_dbs,
        gate,
        shutdown.rmcp_token(),
    )?;
    Ok(PreparedMcp {
        addr,
        app,
        tls,
        shutdown,
        user_files,
        user_pools,
    })
}

/// Remove what uploads left unfinished when the daemon last stopped (g13 step
/// 2). One user's unusable folder is that user's trouble and stops neither the
/// others nor the daemon.
///
/// It blocks, for up to 10 seconds at each folder that another process has
/// locked.
fn clear_unfinished_uploads(user_files: Vec<(String, UserFiles)>) {
    for (client, files) in user_files {
        match files.clear_unfinished() {
            Ok(0) => {}
            Ok(removed) => {
                tracing::info!(%client, removed, "unfinished uploads removed");
            }
            Err(error) => {
                tracing::warn!(%client, %error, "unfinished uploads could not be removed");
            }
        }
        // The named copies of reads that ended with the last daemon (g13 step 3). A
        // read that outlived it holds its lock, and keeps them.
        if let Err(error) = files.clear_views(None) {
            tracing::warn!(%client, %error, "the names of an ended read could not be removed");
        }
    }
}

async fn run_inner(
    config: &HadesConfig,
    socket_path: Option<&str>,
    mcp: Option<McpOptions>,
) -> Result<()> {
    let socket = socket_path.unwrap_or(DEFAULT_SOCKET);
    let pool = Arc::new(ArangoPool::from_config(config).context("failed to connect to ArangoDB")?);
    let config = Arc::new(config.clone());

    warn_unhealthy_routes(&pool).await;

    // Fail-closed MCP startup: bind policy, clients and TLS are validated
    // before either listener opens, so a misconfigured network endpoint
    // stops the daemon rather than silently serving without it.
    let mcp_task = match mcp {
        Some(opts) => {
            let PreparedMcp {
                addr,
                app,
                tls,
                shutdown,
                user_files,
                user_pools,
            } = prepare_mcp(&config, opts)?;
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .with_context(|| format!("failed to bind MCP endpoint {addr}"))?;
            // g13 step 2: only now. A second daemon that is started by mistake
            // fails at the bind or, with another address, at the socket. Before
            // these the uploads of the running one would be taken for left over.
            // Nothing is served until this is done,
            // so no upload of this daemon can be under way.
            refuse_a_running_daemon(socket)?;
            tokio::task::spawn_blocking(move || clear_unfinished_uploads(user_files))
                .await
                .context("removing unfinished uploads failed")?;
            let task = tokio::spawn(mcp_server::serve_app(
                listener,
                tls,
                app,
                shutdown.listener_token(),
            ));
            // g13 step 2: what a stop, a changed folder or a restored database
            // left apart. In the background, so an unreachable database holds up
            // neither the start nor a call.
            for (pool, files) in user_pools {
                hades_core::home::reconcile_in_background(pool, files);
            }
            // Refuse new calls from the moment shutdown is requested, not from
            // when `serve_unix` returns: a call admitted between the two would
            // lengthen the drain.
            let admission = mcp_server::stop_admitting_when(
                shutdown.gate().clone(),
                hades_core::ingest_jobs::shutdown_requested(),
            );
            Some((task, shutdown, admission))
        }
        None => None,
    };

    // Everything fallible after the MCP spawn runs inside `serve_unix`, so its
    // result is captured here and the stop block below always runs: a `?` that
    // skipped it would drop a detached MCP dispatch at exit with no warning.
    let unix_result = serve_unix(socket, &pool, &config).await;

    // Gracefully stop the MCP endpoint, if running, in the order ruling R7
    // fixes (`EndpointShutdown::stop`): refuse new calls, stop the listener,
    // drain detached dispatches for up to 30 s so a call that finishes in that
    // time still gets its result, then stop rmcp and wait up to 5 s for the
    // serve task. A client that hung up left its dispatch running, and
    // cutting it off before the drain would leave a write half done.
    let mut serve_result = Ok(());
    if let Some((task, shutdown, admission)) = mcp_task {
        serve_result = shutdown
            .stop(task, mcp_server::DRAIN_BOUND, mcp_server::SERVE_STOP_BOUND)
            .await;
        // Still pending only when `serve_unix` failed before any shutdown
        // request; admission is already off either way.
        admission.abort();
    }
    // The first error wins: a Unix startup failure explains the exit better
    // than the MCP endpoint's own result.
    unix_result.and(serve_result)
}

/// Fail when another daemon answers on the socket.
fn refuse_a_running_daemon(socket: &str) -> Result<()> {
    if std::os::unix::net::UnixStream::connect(socket).is_ok() {
        anyhow::bail!("{socket} is in use — another daemon is already running");
    }
    Ok(())
}

/// The Unix-socket half of the daemon: stale-socket checks, bind, and the
/// accept loop until shutdown is requested. Split out of [`run_inner`] so any
/// error here returns to the caller, which still stops and drains the MCP
/// endpoint before it propagates.
async fn serve_unix(socket: &str, pool: &Arc<ArangoPool>, config: &Arc<HadesConfig>) -> Result<()> {
    // Clean up stale socket — but only after verifying it's actually a socket
    // and that no live daemon is listening on it.
    if Path::new(socket).exists() {
        let meta = std::fs::metadata(socket).with_context(|| format!("failed to stat {socket}"))?;
        if !meta.file_type().is_socket() {
            anyhow::bail!("{socket} exists but is not a Unix socket — refusing to overwrite");
        }
        refuse_a_running_daemon(socket)?;
        // Stale socket from a previous unclean shutdown.
        std::fs::remove_file(socket).context("failed to remove stale socket")?;
    }

    // Ensure parent directory exists (/run/hades/ may already be there).
    if let Some(parent) = Path::new(socket).parent() {
        std::fs::create_dir_all(parent).ok();
    }

    let listener =
        UnixListener::bind(socket).with_context(|| format!("failed to bind {socket}"))?;
    close_to_others(Path::new(socket))
        .with_context(|| format!("failed to restrict the mode of {socket}"))?;
    tracing::info!(socket, "daemon listening");

    // Accept loop with graceful shutdown.
    let shutdown = hades_core::ingest_jobs::shutdown_requested();
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            result = listener.accept() => {
                let (stream, _addr) = result.context("accept failed")?;
                let Some(permit) = super::transport_limits::try_local_connection() else {
                    // Refuse before allocating a request buffer or spawning work.
                    drop(stream);
                    continue;
                };
                let pool = Arc::clone(pool);
                let config = Arc::clone(config);
                tokio::spawn(async move {
                    let _permit = permit;
                    if let Err(e) = handle_connection(stream, &pool, &config).await {
                        tracing::debug!(error = %e, "connection closed with error");
                    }
                });
            }
            () = &mut shutdown => {
                tracing::info!("shutting down");
                break;
            }
        }
    }

    // Cleanup socket file.
    let _ = std::fs::remove_file(socket);
    tracing::info!("socket removed, daemon stopped");

    Ok(())
}

/// Take every "other" bit off the socket. Every peer gets the local admin
/// ceiling, so who may connect is the file mode, and `bind` leaves that to the
/// umask. Owner and group keep what they have: the system unit's operators
/// connect through the group.
fn close_to_others(socket: &Path) -> std::io::Result<()> {
    let mut permissions = std::fs::metadata(socket)?.permissions();
    permissions.set_mode(permissions.mode() & !0o007);
    std::fs::set_permissions(socket, permissions)
}

// ---------------------------------------------------------------------------
// Connection handler
// ---------------------------------------------------------------------------

/// Handle a single connection: serial request → response loop.
///
/// Reads frames, delegates each payload to the service layer under the
/// local-admin policy, and writes response frames back.
async fn handle_connection(
    mut stream: UnixStream,
    pool: &ArangoPool,
    config: &HadesConfig,
) -> Result<()> {
    loop {
        // Read the 4-byte length header with idle timeout.
        let mut len_buf = [0u8; 4];
        match timeout(IDLE_TIMEOUT, stream.read_exact(&mut len_buf)).await {
            Ok(Ok(_)) => {}
            Ok(Err(_)) => return Ok(()), // EOF or broken pipe → clean close
            Err(_) => return Ok(()),     // idle timeout → close
        }

        let len = u32::from_be_bytes(len_buf);

        // Reject oversized payloads without reading the body.
        if len > MAX_PAYLOAD {
            let resp = DaemonResponse::err(
                "PAYLOAD_TOO_LARGE",
                format!("payload {len} bytes exceeds {} byte limit", MAX_PAYLOAD),
            );
            write_frame(&mut stream, &resp).await.ok();
            return Ok(()); // close connection after oversized payload
        }

        // Read the JSON payload with timeout (client may stall after header).
        let mut payload = vec![0u8; len as usize];
        match timeout(IDLE_TIMEOUT, stream.read_exact(&mut payload)).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => return Err(e).context("failed to read payload"),
            Err(_) => return Ok(()), // client stalled mid-payload → close
        }

        let request_timeout = if serde_json::from_slice::<serde_json::Value>(&payload)
            .ok()
            .is_some_and(|v| v["command"] == "reading.extract")
        {
            Duration::from_secs(610)
        } else {
            REQUEST_TIMEOUT
        };
        let response = service::handle_request(
            pool,
            config,
            ConnectionPolicy::local_admin(),
            &payload,
            request_timeout,
        )
        .await;

        write_frame(&mut stream, &response).await?;
    }
}

// ---------------------------------------------------------------------------
// Frame codec
// ---------------------------------------------------------------------------

/// Write a length-prefixed JSON response frame.
async fn write_frame(stream: &mut UnixStream, response: &DaemonResponse) -> Result<()> {
    write_frame_with_timeout(stream, response, WRITE_TIMEOUT).await
}

async fn write_frame_with_timeout(
    stream: &mut UnixStream,
    response: &DaemonResponse,
    budget: Duration,
) -> Result<()> {
    let json = serde_json::to_vec(response)?;
    let len = u32::try_from(json.len()).context("response exceeds frame length range")?;
    timeout(budget, async {
        stream.write_all(&len.to_be_bytes()).await?;
        stream.write_all(&json).await?;
        stream.flush().await
    })
    .await
    .context("response write timed out")??;
    Ok(())
}

// ---------------------------------------------------------------------------
// Signal handling
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
use super::cursor_mock;

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixStream;

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn cli_origin_list_replaces_config_list() {
        let cli = strings(&["http://cli.example:1"]);
        let config = strings(&["http://cfg.example:2"]);
        // Flag beats env beats config, and a winner replaces rather than merges.
        assert_eq!(
            resolve_allowed_origins(&cli, Some("http://env.example:3"), &config).unwrap(),
            cli
        );
        assert_eq!(
            resolve_allowed_origins(&[], Some("http://env.example:3, null"), &config).unwrap(),
            strings(&["http://env.example:3", "null"])
        );
        assert_eq!(resolve_allowed_origins(&[], None, &config).unwrap(), config);
        // An empty env var is unset, not an empty list that would mask the file.
        assert_eq!(
            resolve_allowed_origins(&[], Some(" "), &config).unwrap(),
            config
        );
        assert!(resolve_allowed_origins(&[], None, &[]).unwrap().is_empty());
    }

    #[test]
    fn resolved_origins_are_validated_whichever_source_wins() {
        assert!(resolve_allowed_origins(&strings(&["http://a.example"]), None, &[]).is_err());
        assert!(resolve_allowed_origins(&[], Some("http://a.example"), &[]).is_err());
        assert!(resolve_allowed_origins(&[], None, &strings(&["http://a.example"])).is_err());
        // A bad lower-priority source is replaced, so it does not stop startup.
        assert!(
            resolve_allowed_origins(
                &strings(&["http://ok.example:1"]),
                None,
                &strings(&["http://a.example"])
            )
            .is_ok()
        );
    }

    /// A failure after the MCP endpoint is spawned must still stop it. Here
    /// the Unix socket path is a regular file, so startup fails right after
    /// the spawn without any socket contention.
    #[tokio::test]
    async fn unix_startup_failure_still_stops_the_mcp_endpoint() {
        let dir = tempfile::tempdir().unwrap();
        let (clients_file, tls_cert, tls_key) = endpoint_files(dir.path());
        let not_a_socket = dir.path().join("hades.sock");
        std::fs::write(&not_a_socket, "x").unwrap();
        let port = {
            let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            probe.local_addr().unwrap().port()
        };
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let opts = McpOptions {
            guided_reading: false,
            bind: format!("127.0.0.1:{port}"),
            clients_file,
            tls_cert,
            tls_key,
            users_dir: None,
            require_accounts: false,
            require_client_certs: false,
            extra_dbs: vec![],
            provision_db_prefixes: vec![],
            provision_ingest_roots: vec![],
            attach_roots: vec![],
            user_files: None,
            allowed_origins: vec![],
        };
        let err = run_inner(&config, Some(not_a_socket.to_str().unwrap()), Some(opts))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("not a Unix socket"), "{err:#}");
        assert!(
            tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .is_err(),
            "the MCP endpoint was left serving after startup failed"
        );
    }

    #[test]
    fn closing_the_socket_to_others_keeps_owner_and_group() {
        use std::os::unix::fs::PermissionsExt;
        let file = tempfile::NamedTempFile::new().unwrap();
        for (before, after) in [(0o777, 0o770), (0o755, 0o750), (0o770, 0o770)] {
            std::fs::set_permissions(file.path(), std::fs::Permissions::from_mode(before)).unwrap();
            close_to_others(file.path()).unwrap();
            let mode = std::fs::metadata(file.path()).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, after, "from {before:o}");
        }
    }

    /// Only the owner and the group may hold any bit of the socket, whatever
    /// the umask of the process left on it.
    #[tokio::test]
    async fn the_daemon_socket_gives_others_no_access() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("hades.sock");
        let path = socket.to_str().unwrap().to_string();
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let config = Arc::new(config);
        let pool = Arc::new(ArangoPool::from_config(&config).unwrap());
        let server = tokio::spawn(async move { serve_unix(&path, &pool, &config).await });
        // Without a connection: one would hold a slot of the count that the
        // test of the connection caps takes whole, and one can succeed before
        // the mode is set.
        let mut mode = None;
        let closed = timeout(Duration::from_secs(5), async {
            while mode.is_none_or(|mode| mode & 0o007 != 0) {
                tokio::time::sleep(Duration::from_millis(5)).await;
                mode = std::fs::metadata(&socket)
                    .ok()
                    .map(|found| found.permissions().mode());
            }
        })
        .await;
        server.abort();
        assert!(closed.is_ok(), "no socket, or others hold bits: {mode:?}");
    }

    // --- s11: flags and startup order --------------------------------------

    fn p(path: &str) -> Option<&Path> {
        Some(Path::new(path))
    }

    #[test]
    fn mcp_bind_without_tls_is_refused() {
        for (cert, key) in [(None, None), (p("/c"), None), (None, p("/k"))] {
            let m = format!(
                "{:#}",
                check_mcp_flags(Some("127.0.0.1:1"), p("/clients"), cert, key, None).unwrap_err()
            );
            for needle in ["serves only https", "--mcp-tls-cert", "--mcp-tls-key"] {
                assert!(m.contains(needle), "{needle}: {m}");
            }
        }
        assert!(
            check_mcp_flags(Some("127.0.0.1:1"), p("/clients"), p("/c"), p("/k"), None).unwrap()
        );
        assert!(!check_mcp_flags(None, None, None, None, None).unwrap());
    }

    #[test]
    fn mcp_bind_without_a_clients_file_is_refused() {
        let m = format!(
            "{:#}",
            check_mcp_flags(Some("127.0.0.1:1"), None, p("/c"), p("/k"), None).unwrap_err()
        );
        assert!(
            m.contains("--mcp-clients-file") && m.contains("never serves unauthenticated"),
            "{m}"
        );
    }

    #[test]
    fn the_retired_token_file_names_its_replacement() {
        for bind in [Some("127.0.0.1:1"), None] {
            let m = format!(
                "{:#}",
                check_mcp_flags(bind, p("/clients"), p("/c"), p("/k"), p("/old-token"))
                    .unwrap_err()
            );
            assert!(
                m.contains("--mcp-clients-file") && m.contains("docs/mcp-deployment.md"),
                "{m}"
            );
        }
    }

    /// A clients file and a TLS pair under `dir`; the key is mode 0600.
    fn endpoint_files(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let clients = dir.join("mcp-clients.yaml");
        std::fs::write(
            &clients,
            "clients:\n  - name: test\n    tier: read\n    token_sha256: \
             aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
        )
        .unwrap();
        let made = rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
        let cert = dir.join("mcp.crt");
        let key = dir.join("mcp.key");
        std::fs::write(&cert, made.cert.pem()).unwrap();
        std::fs::write(&key, made.signing_key.serialize_pem()).unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        (clients, cert, key)
    }

    fn free_port() -> u16 {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        probe.local_addr().unwrap().port()
    }

    #[test]
    fn startup_loads_clients_and_tls_before_binding() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (clients, cert, key) = endpoint_files(dir.path());
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let with = |clients: &Path, port: u16| McpOptions {
            bind: format!("127.0.0.1:{port}"),
            clients_file: clients.to_path_buf(),
            tls_cert: cert.clone(),
            tls_key: key.clone(),
            users_dir: None,
            require_accounts: false,
            require_client_certs: false,
            guided_reading: false,
            extra_dbs: vec![],
            provision_db_prefixes: vec![],
            provision_ingest_roots: vec![],
            attach_roots: vec![],
            user_files: None,
            allowed_origins: vec![],
        };

        let bad_clients = dir.path().join("empty.yaml");
        std::fs::write(&bad_clients, "clients: []\n").unwrap();
        let port = free_port();
        assert!(prepare_mcp(&config, with(&bad_clients, port)).is_err());
        std::net::TcpListener::bind(("127.0.0.1", port)).expect("nothing listened on the port");

        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o644)).unwrap();
        let port = free_port();
        let m = format!(
            "{:#}",
            prepare_mcp(&config, with(&clients, port)).err().unwrap()
        );
        assert!(m.contains("readable by other users"), "{m}");
        std::net::TcpListener::bind(("127.0.0.1", port)).expect("nothing listened on the port");

        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(prepare_mcp(&config, with(&clients, free_port())).is_ok());
    }

    /// s34: a login that cannot be read stops the endpoint before it opens.
    #[test]
    fn a_bad_account_stops_prepare_mcp() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (clients, cert, key) = endpoint_files(dir.path());
        std::fs::write(
            &clients,
            "clients:\n  - name: test\n    tier: read\n    arango_user: alpha\n    \
             token_sha256: \
             aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
        )
        .unwrap();
        let users = dir.path().join("users");
        std::fs::create_dir(&users).unwrap();
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let with = |port: u16| McpOptions {
            bind: format!("127.0.0.1:{port}"),
            clients_file: clients.clone(),
            tls_cert: cert.clone(),
            tls_key: key.clone(),
            users_dir: Some(users.clone()),
            require_accounts: false,
            require_client_certs: false,
            guided_reading: false,
            extra_dbs: vec![],
            provision_db_prefixes: vec![],
            provision_ingest_roots: vec![],
            attach_roots: vec![],
            user_files: None,
            allowed_origins: vec![],
        };

        let port = free_port();
        let m = format!("{:#}", prepare_mcp(&config, with(port)).err().unwrap());
        assert!(m.contains("'test'") && m.contains("is missing"), "{m}");
        std::net::TcpListener::bind(("127.0.0.1", port)).expect("nothing listened on the port");

        let password = users.join("alpha.password");
        std::fs::write(&password, "fake-password\n").unwrap();
        std::fs::set_permissions(&password, std::fs::Permissions::from_mode(0o640)).unwrap();
        let prepared = prepare_mcp(&config, with(free_port()));
        assert!(prepared.is_ok(), "{:#}", prepared.err().unwrap());
    }

    /// g13 step 2: a daemon that stopped during an upload leaves an unfinished
    /// file, which nobody would go on with. A finished copy stays, no folder is
    /// made, and one unusable folder does not stop the others or the start.
    #[tokio::test]
    async fn unfinished_uploads_are_removed_once_the_address_is_bound() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |path: &Path, mode| {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        let dir = tempfile::tempdir().unwrap();
        let (clients, cert, key) = endpoint_files(dir.path());
        let users = dir.path().join("users");
        std::fs::create_dir(&users).unwrap();
        let mut entries = String::from("clients:\n");
        for (user, digit) in [("alpha", "a"), ("beta", "b"), ("gamma", "c")] {
            entries.push_str(&format!(
                "  - name: {user}\n    tier: read\n    arango_user: {user}\n    \
                 default_db: {user}_kb\n    token_sha256: {}\n",
                digit.repeat(64)
            ));
            let password = users.join(format!("{user}.password"));
            std::fs::write(&password, "fake-password\n").unwrap();
            mode(&password, 0o640);
        }
        std::fs::write(&clients, entries).unwrap();

        let files = dir.path().join("files");
        let (copy, part) = ("a".repeat(32), format!("{}.part", "b".repeat(32)));
        std::fs::create_dir(&files).unwrap();
        mode(&files, 0o700);
        // `alpha` comes first and its folder is open to others, so it is not
        // used. `gamma` has none.
        for user in ["alpha", "beta"] {
            let home = files.join(format!("{user}_kb/home"));
            std::fs::create_dir_all(&home).unwrap();
            mode(home.parent().unwrap(), 0o700);
            mode(&home, if user == "alpha" { 0o755 } else { 0o700 });
            std::fs::write(home.join(&copy), "kept").unwrap();
            std::fs::write(home.join(&part), "unfinished").unwrap();
        }

        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        // A database server that answers nothing and keeps the first line of each
        // request. No other route is tried.
        let (heard, mut asked) = tokio::sync::mpsc::unbounded_channel();
        config.database.sockets.fallback = false;
        let sockets = &mut config.database.sockets;
        for (name, socket) in [
            ("ro", &mut sockets.readonly),
            ("rw", &mut sockets.readwrite),
        ] {
            let path = dir.path().join(name);
            *socket = Some(path.to_str().unwrap().to_owned());
            let listener = UnixListener::bind(&path).unwrap();
            let heard = heard.clone();
            tokio::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    let mut line = String::new();
                    let mut reader = tokio::io::BufReader::new(stream);
                    let _ = tokio::io::AsyncBufReadExt::read_line(&mut reader, &mut line).await;
                    let _ = heard.send(line);
                }
            });
        }
        let mut opts = cert_opts(free_port(), &clients, &cert, &key, false);
        opts.users_dir = Some(users);
        opts.user_files = Some(UserFilesOptions {
            dir: files.clone(),
            limits: crate::commands::mcp_user_files::limits(1, 1, 0).unwrap(),
        });
        let prepared = prepare_mcp(&config, opts.clone());
        assert!(prepared.is_ok(), "{:#}", prepared.err().unwrap());
        let beta = files.join("beta_kb/home");
        assert!(beta.join(&part).exists(), "removed before the bind");
        clear_unfinished_uploads(prepared.unwrap().user_files);
        assert!(beta.join(&copy).exists());
        assert!(!beta.join(&part).exists());
        assert!(files.join("alpha_kb/home").join(&part).exists());
        assert!(!files.join("gamma_kb").exists());

        // Another daemon holds the address, and the upload may be its own.
        std::fs::write(beta.join(&part), "unfinished").unwrap();
        // Both starts end at this socket path at the latest.
        let not_a_socket = dir.path().join("hades.sock");
        std::fs::write(&not_a_socket, "x").unwrap();
        let start = |opts| run_inner(&config, not_a_socket.to_str(), Some(opts));
        let other = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut taken = opts.clone();
        taken.bind = other.local_addr().unwrap().to_string();
        let error = format!("{:#}", start(taken).await.unwrap_err());
        assert!(error.contains("failed to bind MCP endpoint"), "{error}");
        assert!(beta.join(&part).exists());
        // So does one that has another address and finds the socket in use.
        let live = dir.path().join("live.sock");
        let _running = UnixListener::bind(&live).unwrap();
        let second = run_inner(&config, live.to_str(), Some(opts.clone())).await;
        let error = format!("{:#}", second.unwrap_err());
        assert!(error.contains("already running"), "{error}");
        assert!(beta.join(&part).exists());
        // With an address of its own it clears them.
        let error = format!("{:#}", start(opts.clone()).await.unwrap_err());
        assert!(error.contains("not a Unix socket"), "{error}");
        assert!(!beta.join(&part).exists());
        assert!(beta.join(&copy).exists());
        // It also began to compare each user's copies with that user's rows, and
        // the database that does not answer held up nothing. The copy stays.
        let compares = async {
            loop {
                let line = asked.recv().await.unwrap();
                if line.starts_with("POST /_db/alpha_kb/") {
                    break;
                }
            }
        };
        let compares = tokio::time::timeout(std::time::Duration::from_secs(5), compares);
        assert!(compares.await.is_ok(), "nothing was compared");
        assert!(beta.join(&copy).exists());

        // A folder that breaks a rule stops the start.
        mode(&files, 0o755);
        let error = prepare_mcp(&config, opts).err().expect("mode 0755");
        assert!(format!("{error:#}").contains("the mode it needs is 0700"));
    }

    /// s34: `--mcp-require-accounts` reaches the check it turns on.
    #[test]
    fn a_required_account_stops_prepare_mcp() {
        let dir = tempfile::tempdir().unwrap();
        // The one entry, `test`, has no `arango_user`.
        let (clients, cert, key) = endpoint_files(dir.path());
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let with = |port: u16, require_accounts: bool| McpOptions {
            bind: format!("127.0.0.1:{port}"),
            clients_file: clients.clone(),
            tls_cert: cert.clone(),
            tls_key: key.clone(),
            users_dir: None,
            require_accounts,
            require_client_certs: false,
            guided_reading: false,
            extra_dbs: vec![],
            provision_db_prefixes: vec![],
            provision_ingest_roots: vec![],
            attach_roots: vec![],
            user_files: None,
            allowed_origins: vec![],
        };

        let port = free_port();
        let error = prepare_mcp(&config, with(port, true))
            .err()
            .expect("an entry without an account must stop startup");
        let m = format!("{error:#}");
        assert!(
            m.contains("'test'") && m.contains("--mcp-require-accounts"),
            "{m}"
        );
        std::net::TcpListener::bind(("127.0.0.1", port)).expect("nothing listened on the port");

        // The same files start without the flag, so it alone refused them.
        let prepared = prepare_mcp(&config, with(free_port(), false));
        assert!(prepared.is_ok(), "{:#}", prepared.err().unwrap());
    }

    /// Endpoint options that differ from the plainest only in the g9 flag.
    fn cert_opts(
        port: u16,
        clients: &Path,
        cert: &Path,
        key: &Path,
        require_client_certs: bool,
    ) -> McpOptions {
        McpOptions {
            bind: format!("127.0.0.1:{port}"),
            clients_file: clients.to_path_buf(),
            tls_cert: cert.to_path_buf(),
            tls_key: key.to_path_buf(),
            users_dir: None,
            require_accounts: false,
            require_client_certs,
            guided_reading: false,
            extra_dbs: vec![],
            provision_db_prefixes: vec![],
            provision_ingest_roots: vec![],
            attach_roots: vec![],
            user_files: None,
            allowed_origins: vec![],
        }
    }

    /// g9: `--mcp-require-client-certs` reaches the check it turns on.
    #[test]
    fn a_required_client_certificate_stops_prepare_mcp() {
        let dir = tempfile::tempdir().unwrap();
        // The one entry, `test`, lists no certificate.
        let (clients, cert, key) = endpoint_files(dir.path());
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let prepare =
            |port, require| prepare_mcp(&config, cert_opts(port, &clients, &cert, &key, require));

        let port = free_port();
        let error = prepare(port, true)
            .err()
            .expect("an entry without a certificate must stop startup");
        let m = format!("{error:#}");
        assert!(
            m.contains("'test'") && m.contains("--mcp-require-client-certs"),
            "{m}"
        );
        std::net::TcpListener::bind(("127.0.0.1", port)).expect("nothing listened on the port");

        // The same files start without the flag, so it alone refused them.
        let prepared = prepare(free_port(), false);
        assert!(prepared.is_ok(), "{:#}", prepared.err().unwrap());

        // Once the entry lists a certificate, the flag lets it start.
        let mut listed = std::fs::read_to_string(&clients).unwrap();
        listed.push_str(&format!("    cert_sha256: {}\n", "b".repeat(64)));
        std::fs::write(&clients, listed).unwrap();
        let prepared = prepare(free_port(), true);
        assert!(prepared.is_ok(), "{:#}", prepared.err().unwrap());
    }

    /// g9: each of the two "require" flags, given alone on the command line,
    /// turns on its own check and not the other one.
    #[test]
    fn each_require_flag_turns_on_only_its_own_check() {
        use clap::Parser as _;

        let dir = tempfile::tempdir().unwrap();
        // The one entry, `test`, has no account and lists no certificate, so
        // either check refuses it, and the error names the flag that asked.
        let (clients, cert, key) = endpoint_files(dir.path());
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        for (flag, accounts, client_certs) in [
            ("--mcp-require-accounts", true, false),
            ("--mcp-require-client-certs", false, true),
        ] {
            let cli = crate::Cli::try_parse_from([
                "hades",
                "daemon",
                "--mcp-bind",
                "127.0.0.1:10443",
                "--mcp-clients-file",
                clients.to_str().unwrap(),
                "--mcp-tls-cert",
                cert.to_str().unwrap(),
                "--mcp-tls-key",
                key.to_str().unwrap(),
                flag,
            ])
            .unwrap();
            let (_, opts) = crate::daemon_options(cli.command).unwrap();
            let opts = opts.expect("the endpoint is on");
            let set = (opts.require_accounts, opts.require_client_certs);
            // Opens no socket: `prepare_mcp` only checks and builds.
            let error = prepare_mcp(&config, opts)
                .err()
                .expect("the entry must stop startup");
            let m = format!("{error:#}");
            assert!(m.contains(&format!("and {flag} requires")), "{flag}: {m}");
            assert_eq!(set, (accounts, client_certs), "{flag}");
        }
    }

    /// g9: what the clients file and the flag say is what the handshake does.
    /// The app and the TLS config are the ones `prepare_mcp` returns, so a
    /// policy that is loaded and logged but never handed on fails here.
    #[tokio::test]
    async fn the_handshake_follows_the_clients_file_and_the_flag() {
        use crate::commands::mcp_tls::testing::{
            Holds, Seen, client_cert, client_config, pair, roots, tls_send,
        };
        use crate::commands::mcp_tls::{HANDSHAKE_TIMEOUT, TlsListener};
        use sha2::{Digest, Sha256};

        const FAKE_TOKEN: &str = "fake-token";
        const HEALTHZ: &[u8] =
            b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        // Answered by the endpoint itself, so it needs no database.
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
        let tools_list = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
             Authorization: Bearer {FAKE_TOKEN}\r\n\
             Content-Type: application/json\r\n\
             Accept: application/json, text/event-stream\r\n\
             MCP-Protocol-Version: 2025-11-25\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        );

        let server = pair();
        let (a, b) = (client_cert("laptop"), client_cert("reader"));
        let dir = tempfile::tempdir().unwrap();
        let clients = dir.path().join("mcp-clients.yaml");
        let token_sha256: String = Sha256::digest(FAKE_TOKEN)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let entry = format!(
            "clients:\n  - name: laptop\n    tier: read\n    token_sha256: {token_sha256}\n"
        );
        let listed = format!("{entry}    cert_sha256: {}\n", a.fingerprint);
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());

        // Served as `run_inner` serves it, minus the process-wide connection
        // cap, which another test fills on purpose.
        let serve = async |clients_yaml: &str, require: bool| {
            std::fs::write(&clients, clients_yaml).unwrap();
            let opts = cert_opts(0, &clients, &server.cert, &server.key, require);
            let PreparedMcp {
                app, tls, shutdown, ..
            } = prepare_mcp(&config, opts).unwrap();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let listener = TlsListener::new(listener, tls, HANDSHAKE_TIMEOUT);
            tokio::spawn(mcp_server::serve_on(
                listener,
                app,
                shutdown.listener_token(),
            ));
            addr
        };
        let send = async |addr, holds: Holds<'_>, request: &[u8]| {
            let tls13 = &[&rustls::version::TLS13];
            let client = client_config(roots(&server), holds, None, tls13);
            tls_send(addr, client, request).await
        };
        let served = |seen: Seen, want: u16, needle: &str, case: &str| match seen {
            Seen::Served { status, body, .. } => {
                assert_eq!(status, want, "{case}: {body}");
                assert!(body.contains(needle), "{case}: {body}");
            }
            other => panic!("{case}: {other:?}"),
        };
        let refused = |seen: Seen, alert: &str, case: &str| match seen {
            Seen::Refused(error) => assert!(error.contains(alert), "{case}: {error}"),
            other => panic!("{case}: {other:?}"),
        };
        let mcp = tools_list.as_bytes();
        let (health, tools) = (r#""status":"ok""#, r#""tools":["#);
        let wrong_token = "missing or invalid bearer token\n";

        // Listed, flag off: a certificate is asked for and may be left out.
        // The token of an entry that lists one is then refused.
        let addr = serve(&listed, false).await;
        let seen = send(addr, Holds::Nothing, HEALTHZ).await;
        served(seen, 200, health, "flag off, none, /healthz");
        let seen = send(addr, Holds::Cert(&a), HEALTHZ).await;
        served(seen, 200, health, "flag off, listed, /healthz");
        let seen = send(addr, Holds::Cert(&b), HEALTHZ).await;
        refused(seen, "AccessDenied", "flag off, unlisted, /healthz");
        let seen = send(addr, Holds::Cert(&a), mcp).await;
        served(seen, 200, tools, "flag off, listed, /mcp");
        let seen = send(addr, Holds::Nothing, mcp).await;
        served(seen, 401, wrong_token, "flag off, none, /mcp");

        // Listed, flag on: no certificate, no request, on any route.
        let addr = serve(&listed, true).await;
        let seen = send(addr, Holds::Nothing, HEALTHZ).await;
        refused(seen, "CertificateRequired", "flag on, none, /healthz");
        let seen = send(addr, Holds::Nothing, mcp).await;
        refused(seen, "CertificateRequired", "flag on, none, /mcp");
        let seen = send(addr, Holds::Cert(&a), HEALTHZ).await;
        served(seen, 200, health, "flag on, listed, /healthz");
        let seen = send(addr, Holds::Cert(&a), mcp).await;
        served(seen, 200, tools, "flag on, listed, /mcp");
        let seen = send(addr, Holds::Cert(&b), HEALTHZ).await;
        refused(seen, "AccessDenied", "flag on, unlisted, /healthz");

        // No entry lists one, flag off: token alone, as before g9.
        let addr = serve(&entry, false).await;
        let seen = send(addr, Holds::Nothing, HEALTHZ).await;
        served(seen, 200, health, "none listed, none, /healthz");
        let seen = send(addr, Holds::Nothing, mcp).await;
        served(seen, 200, tools, "none listed, none, /mcp");
    }

    #[tokio::test]
    async fn stalled_reader_cannot_retain_a_response_indefinitely() {
        let (_client, mut server) = UnixStream::pair().unwrap();
        let response = DaemonResponse::ok(serde_json::json!({"text":"x".repeat(2*1024*1024)}));
        let error = write_frame_with_timeout(&mut server, &response, Duration::from_millis(50))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("response write timed out"));
    }

    /// Helper: write a length-prefixed frame to a stream.
    async fn write_request(stream: &mut UnixStream, payload: &[u8]) {
        let len = payload.len() as u32;
        stream.write_all(&len.to_be_bytes()).await.unwrap();
        stream.write_all(payload).await.unwrap();
        stream.flush().await.unwrap();
    }

    /// Helper: read a length-prefixed response from a stream.
    async fn read_response(stream: &mut UnixStream) -> DaemonResponse {
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).await.unwrap();
        let len = u32::from_be_bytes(len_buf);
        let mut buf = vec![0u8; len as usize];
        stream.read_exact(&mut buf).await.unwrap();
        serde_json::from_slice(&buf).unwrap()
    }

    #[tokio::test]
    async fn test_agent_access_denied_wire_protocol() {
        // End-to-end: send an agent-session admin command over the wire
        // and verify the daemon returns ACCESS_DENIED without dispatching.
        let (mut client, server) = UnixStream::pair().unwrap();

        // A private mock contains any request if the authorization guard regresses.
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let payload = serde_json::to_vec(&serde_json::json!({
            "session": "agent",
            "command": "db.aql",
            "params": { "aql": "RETURN 1" }
        }))
        .unwrap();

        // Run client I/O and server handler concurrently.
        let client_task = async {
            write_request(&mut client, &payload).await;
            let resp = read_response(&mut client).await;
            // Close client → handle_connection sees EOF and exits.
            drop(client);
            resp
        };

        let (resp, _) = tokio::join!(client_task, handle_connection(server, &mock.pool, &config),);

        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("ACCESS_DENIED"));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    /// g13 step 2: a part of a file is in the request, and no line of the log at
    /// `info` or above holds it, for an upload that the map refuses and for three
    /// that are malformed. It stands here
    /// because `hades-core` has no subscriber to read the log with.
    #[tokio::test]
    async fn no_log_line_holds_what_an_upload_sent() {
        use hades_core::home::files::FileLimits;
        use mcp_server::protocol_tests::LogLines;
        use std::os::unix::fs::PermissionsExt;

        let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = lines.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || LogLines(sink.clone()))
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        // As in `mcp_protocol_tests`: with one subscriber alone, another test's
        // thread could decide that a line is off.
        let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        tracing::info!("the log is read");

        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1_000,
            reserve: 0,
        };
        let mut policy = ConnectionPolicy::agent_with_provisioning(Default::default());
        policy.caller = Some("laptop".into());
        policy.database_scope = service::DatabaseScope::Own(Some("fixture".into()));
        policy.user_files = UserFiles::for_database(dir.path(), "fixture", limits);

        let good: serde_json::Value = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/put_call.json"
        ))
        .unwrap();
        let with = |field: &str, value: &str| {
            let mut params = good.clone();
            params[field] = value.into();
            params
        };
        for (params, code) in [
            // The database holds no such row.
            (good.clone(), "UPLOAD_REFUSED"),
            (with("offset", "aGVsbG8="), "UNKNOWN_COMMAND"),
            (with("aGVsbG8=", "x"), "UNKNOWN_COMMAND"),
            (with("data", "aGVsbG8"), "INVALID_PARAMS"),
        ] {
            let nothing = serde_json::json!({"result":[null],"hasMore":false});
            let mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(nothing)]).await;
            let request = serde_json::json!({"command": "home.put", "params": params});
            let resp = service::handle_request(
                &mock.pool,
                &HadesConfig::with_database("fixture"),
                policy.clone(),
                &serde_json::to_vec(&request).unwrap(),
                Duration::from_secs(5),
            )
            .await;
            assert_eq!(resp.error_code.as_deref(), Some(code), "{resp:?}");
        }
        let logged = String::from_utf8(lines.lock().unwrap().clone()).unwrap();
        assert!(logged.contains("the log is read"));
        assert!(!logged.contains("aGVsbG8"), "{logged}");
    }

    #[tokio::test]
    async fn test_frame_roundtrip() {
        let (mut client, mut server) = UnixStream::pair().unwrap();

        let payload = b"{\"command\":\"orient\",\"params\":{}}";
        write_request(&mut client, payload).await;

        // Read frame on the server side.
        let mut len_buf = [0u8; 4];
        server.read_exact(&mut len_buf).await.unwrap();
        let len = u32::from_be_bytes(len_buf);
        let mut buf = vec![0u8; len as usize];
        server.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, payload);

        // Write a response from server.
        let resp = DaemonResponse::ok(serde_json::json!({"test": true}));
        write_frame(&mut server, &resp).await.unwrap();

        // Read response on client side.
        let got = read_response(&mut client).await;
        assert!(got.success);
        assert_eq!(got.data.unwrap()["test"], true);
    }
}

#[cfg(test)]
mod route_check_tests {
    use super::*;
    use hades_core::config::HadesConfig;

    #[tokio::test]
    async fn startup_check_warns_for_each_dead_pinned_route() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = HadesConfig::with_database("route_db");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
        config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
        let pool = ArangoPool::from_config(&config).unwrap();
        assert_eq!(warn_unhealthy_routes(&pool).await, 2);
    }

    #[tokio::test]
    async fn startup_check_skipped_with_fallback_on() {
        // Both configured sockets exist but refuse connections (bound, then
        // the listener dropped), so fallback-on resolution takes them before
        // the direct socket: if the check ever ran with fallback on, it would
        // health-check these dead files, never an arangod on this machine.
        let dir = tempfile::tempdir().unwrap();
        let mut config = HadesConfig::with_database("route_db");
        assert!(config.database.sockets.fallback);
        let ro = dir.path().join("ro.sock");
        let rw = dir.path().join("rw.sock");
        for path in [&ro, &rw] {
            drop(std::os::unix::net::UnixListener::bind(path).unwrap());
        }
        config.database.sockets.readonly = Some(ro.display().to_string());
        config.database.sockets.readwrite = Some(rw.display().to_string());
        let pool = ArangoPool::from_config(&config).unwrap();
        assert_eq!(pool.reader().socket_path(), Some(ro.as_path()));
        assert_eq!(pool.writer().socket_path(), Some(rw.as_path()));
        assert_eq!(warn_unhealthy_routes(&pool).await, 0);
    }
}

#[cfg(test)]
mod mcp_policy_tests {
    //! The MCP endpoint's policy, built from its flags before any socket opens.
    use super::*;
    use std::path::PathBuf;

    fn opts(prefixes: &[&str], ingest: &[&str], attach: &[&str]) -> McpOptions {
        McpOptions {
            guided_reading: false,
            bind: "127.0.0.1:0".into(),
            clients_file: PathBuf::from("/dev/null"),
            tls_cert: PathBuf::from("/dev/null"),
            tls_key: PathBuf::from("/dev/null"),
            users_dir: None,
            require_accounts: false,
            require_client_certs: false,
            extra_dbs: vec![],
            provision_db_prefixes: prefixes.iter().map(|p| p.to_string()).collect(),
            provision_ingest_roots: ingest.iter().map(PathBuf::from).collect(),
            attach_roots: attach.iter().map(PathBuf::from).collect(),
            user_files: None,
            allowed_origins: vec![],
        }
    }

    fn paths(list: &[&str]) -> Vec<PathBuf> {
        list.iter().map(PathBuf::from).collect()
    }

    /// g13 step 2: both kinds of shared folder are compared with the user files,
    /// also one that the other settings leave unused.
    #[test]
    fn every_shared_folder_is_compared_with_the_user_files() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let around = tmp.path().join("a");
        let files = around.join("files");
        std::fs::create_dir_all(files.join("inside")).unwrap();
        std::fs::set_permissions(&files, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut folders = vec![around.clone(), files.clone(), files.join("inside")];
        for (n, target) in folders.clone().iter().enumerate() {
            let link = tmp.path().join(format!("link{n}"));
            std::os::unix::fs::symlink(target, &link).unwrap();
            folders.push(link);
        }
        let load = |ingest: &[&str], attach: &[&str]| {
            let mut opts = opts(&[], ingest, attach);
            opts.user_files = Some(UserFilesOptions {
                dir: files.clone(),
                limits: crate::commands::mcp_user_files::limits(1, 1, 0).unwrap(),
            });
            user_files_root(&opts)
        };
        for folder in &folders {
            let folder = folder.to_str().unwrap();
            // No prefix is given, so the ingest root permits no ingest, and the
            // attach root takes its place for the pictures.
            for (ingest, attach) in [(folder, "/srv/photos"), ("/srv/hades-ingest", folder)] {
                let error = load(&[ingest], &[attach]).unwrap_err();
                let said = format!("{error:#}");
                assert!(said.contains(&format!("overlaps {folder},")), "{said}");
            }
        }
        let beside = around.join("files2");
        let beside = beside.to_str().unwrap();
        // A blank entry is an empty setting, and names no folder.
        assert!(load(&[beside, ""], &[beside, ""]).unwrap().is_some());
        assert_eq!(user_files_root(&opts(&[], &[], &[])).unwrap(), None);
    }

    #[test]
    fn attach_roots_default_to_the_ingest_roots() {
        // Provisioning on: the folders an agent may ingest from are the folders
        // it may fetch pictures from, unless named separately.
        let policy = mcp_policy(&opts(&["bident_"], &["/srv/hades-ingest"], &[])).unwrap();
        assert!(policy.allow_provisioning);
        assert_eq!(policy.attach_roots, paths(&["/srv/hades-ingest"]));
        // The agent-only policy (provisioning off, since no prefix was given)
        // takes the same default.
        let policy = mcp_policy(&opts(&[], &["/srv/hades-ingest"], &[])).unwrap();
        assert!(!policy.allow_provisioning);
        assert_eq!(policy.attach_roots, paths(&["/srv/hades-ingest"]));
    }

    #[test]
    fn a_named_attach_root_replaces_the_default() {
        let policy = mcp_policy(&opts(
            &["bident_"],
            &["/srv/hades-ingest"],
            &["/srv/photos"],
        ))
        .unwrap();
        assert_eq!(policy.attach_roots, paths(&["/srv/photos"]));
        let policy = mcp_policy(&opts(&[], &[], &["/srv/photos"])).unwrap();
        assert_eq!(policy.attach_roots, paths(&["/srv/photos"]));
    }

    #[test]
    fn no_roots_at_all_reads_no_figures() {
        let policy = mcp_policy(&opts(&[], &[], &[])).unwrap();
        assert!(policy.attach_roots.is_empty());
        assert_eq!(
            policy.attach_scope(),
            hades_core::figures::AttachScope::Roots(Vec::new())
        );
    }

    #[test]
    fn guided_reading_also_takes_the_attach_roots() {
        let mut o = opts(&["bident_"], &["/srv/hades-ingest"], &[]);
        o.guided_reading = true;
        let policy = mcp_policy(&o).unwrap();
        assert!(policy.guided_reading);
        assert_eq!(policy.attach_roots, paths(&["/srv/hades-ingest"]));
    }
}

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

use std::os::unix::fs::FileTypeExt;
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
use hades_core::service::{self, ConnectionPolicy};

use super::mcp_server;

/// Options for the optional LAN MCP endpoint (#155).
#[derive(Debug, Clone)]
pub struct McpOptions {
    /// Deny direct knowledge writes on this MCP endpoint.
    pub guided_reading: bool,
    /// Explicit bind address, e.g. `192.168.0.10:8088`. Must be loopback,
    /// RFC1918, or IPv6 unique-local — validated before any socket opens.
    pub bind: String,
    /// Bearer-token file (one token per line). Required; the endpoint
    /// never serves unauthenticated.
    pub token_file: std::path::PathBuf,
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

async fn run_inner(
    config: &HadesConfig,
    socket_path: Option<&str>,
    mcp: Option<McpOptions>,
) -> Result<()> {
    let socket = socket_path.unwrap_or(DEFAULT_SOCKET);
    let pool = Arc::new(ArangoPool::from_config(config).context("failed to connect to ArangoDB")?);
    let config = Arc::new(config.clone());

    warn_unhealthy_routes(&pool).await;

    // Fail-closed MCP startup: bind policy and tokens are validated
    // before either listener opens, so a misconfigured network endpoint
    // stops the daemon rather than silently serving without it.
    let mcp_shutdown = tokio_util::sync::CancellationToken::new();
    let mcp_task = match mcp {
        Some(opts) => {
            let addr: std::net::SocketAddr = opts
                .bind
                .parse()
                .with_context(|| format!("invalid MCP bind address '{}'", opts.bind))?;
            mcp_server::ensure_private_bind(&addr)?;
            let tokens = mcp_server::TokenSet::load(&opts.token_file)?;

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
            } else if opts.provision_db_prefixes.is_empty()
                || opts.provision_ingest_roots.is_empty()
            {
                if !opts.provision_db_prefixes.is_empty() || !opts.provision_ingest_roots.is_empty()
                {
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
            // Build the full app before spawning: router/pool-cache
            // failures stop daemon startup here instead of dying silently
            // in a background task.
            let app =
                mcp_server::build_app(&addr, (*config).clone(), tokens, &opts.extra_dbs, policy)?;
            let listener = tokio::net::TcpListener::bind(addr)
                .await
                .with_context(|| format!("failed to bind MCP endpoint {addr}"))?;
            let token = mcp_shutdown.clone();
            Some(tokio::spawn(mcp_server::serve_app(listener, app, token)))
        }
        None => None,
    };

    // Clean up stale socket — but only after verifying it's actually a socket
    // and that no live daemon is listening on it.
    if Path::new(socket).exists() {
        let meta = std::fs::metadata(socket).with_context(|| format!("failed to stat {socket}"))?;
        if !meta.file_type().is_socket() {
            anyhow::bail!("{socket} exists but is not a Unix socket — refusing to overwrite");
        }
        // Probe for a live daemon.
        if std::os::unix::net::UnixStream::connect(socket).is_ok() {
            anyhow::bail!("{socket} is in use — another daemon is already running");
        }
        // Stale socket from a previous unclean shutdown.
        std::fs::remove_file(socket).context("failed to remove stale socket")?;
    }

    // Ensure parent directory exists (/run/hades/ may already be there).
    if let Some(parent) = Path::new(socket).parent() {
        std::fs::create_dir_all(parent).ok();
    }

    let listener =
        UnixListener::bind(socket).with_context(|| format!("failed to bind {socket}"))?;
    tracing::info!(socket, "daemon listening");

    // Accept loop with graceful shutdown.
    let shutdown = hades_core::ingest_jobs::shutdown_requested();
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            result = listener.accept() => {
                let (stream, _addr) = result.context("accept failed")?;
                let Some(permit) = super::transport_limits::try_connection() else {
                    // Refuse before allocating a request buffer or spawning work.
                    drop(stream);
                    continue;
                };
                let pool = Arc::clone(&pool);
                let config = Arc::clone(&config);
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

    hades_core::reading::chat::shutdown().await;

    // Cleanup socket file.
    let _ = std::fs::remove_file(socket);
    tracing::info!("socket removed, daemon stopped");

    // Gracefully stop the MCP endpoint, if running.
    if let Some(task) = mcp_task {
        mcp_shutdown.cancel();
        match tokio::time::timeout(Duration::from_secs(5), task).await {
            Ok(Ok(result)) => result?,
            Ok(Err(join_err)) => tracing::warn!(error = %join_err, "mcp task join error"),
            Err(_) => tracing::warn!("mcp endpoint did not stop within 5s"),
        }
    }
    Ok(())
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

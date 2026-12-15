//! ArangoDB connection pool with split read/write clients.
//!
//! `ArangoPool` holds one or two `ArangoClient` instances — a reader and
//! a writer.  When both resolve to the same socket (common in single-node
//! setups), they share a single underlying hyper client.
//!
//! Reader/writer labels select endpoints, not credential identities. Both clients
//! use the configured database username/password; a reader route is not an ACL
//! guarantee when it reaches the same authenticated server as the writer.

use std::path::Path;
use std::time::Instant;

use serde::Serialize;
use serde_json::Value;
use tracing::{debug, info, instrument, warn};

use super::error::ArangoError;
use super::transport::ArangoClient;
use crate::config::HadesConfig;

/// Connection pool holding split read/write ArangoDB clients.
///
/// Construct via [`ArangoPool::from_config`] for production or
/// [`ArangoPool::new`] for testing with explicit clients.
#[derive(Clone, Debug)]
pub struct ArangoPool {
    reader: ArangoClient,
    writer: ArangoClient,
    /// True when reader and writer share the same underlying client.
    shared: bool,
}

impl ArangoPool {
    /// Build a pool from the HADES configuration.
    ///
    /// Creates separate RO and RW clients when different sockets are
    /// configured; shares a single client otherwise.
    pub fn from_config(config: &HadesConfig) -> Result<Self, ArangoError> {
        let reader = ArangoClient::from_config(config, true)?;
        let writer = ArangoClient::from_config(config, false)?;

        let shared = endpoints_equal(
            reader.socket_path(),
            writer.socket_path(),
            reader.base_url(),
            writer.base_url(),
        );
        if shared {
            debug!("reader and writer share the same socket");
        } else {
            debug!(
                reader = ?reader.socket_path(),
                writer = ?writer.socket_path(),
                "reader and writer use separate sockets"
            );
        }

        Ok(Self {
            reader,
            writer,
            shared,
        })
    }

    /// Build a pool from explicit clients (for testing).
    pub fn new(reader: ArangoClient, writer: ArangoClient) -> Self {
        let shared = endpoints_equal(
            reader.socket_path(),
            writer.socket_path(),
            reader.base_url(),
            writer.base_url(),
        );
        Self {
            reader,
            writer,
            shared,
        }
    }

    /// The read-only client.
    pub fn reader(&self) -> &ArangoClient {
        &self.reader
    }

    /// The read-write client.
    pub fn writer(&self) -> &ArangoClient {
        &self.writer
    }

    /// The target database name (same for both clients).
    pub fn database(&self) -> &str {
        self.reader.database()
    }

    /// Whether reader and writer share the same underlying connection.
    pub fn is_shared(&self) -> bool {
        self.shared
    }

    /// Check health of all clients by hitting `GET /_api/version`.
    ///
    /// Returns the server version string on success.  Logs latency and
    /// any errors via tracing.
    #[instrument(skip(self), fields(db = %self.reader.database()))]
    pub async fn health_check(&self) -> HealthStatus {
        let start = Instant::now();

        let reader_ok;
        let writer_ok;
        let mut version = String::new();

        if self.shared {
            // Same endpoint — only check once
            match self.check_client(&self.reader, "reader").await {
                Ok(v) => {
                    debug!(
                        role = "reader",
                        latency_ms = start.elapsed().as_millis() as u64,
                        "healthy"
                    );
                    version = v;
                    reader_ok = true;
                }
                Err(e) => {
                    warn!(role = "reader", error = %e, "health check failed");
                    reader_ok = false;
                }
            }
            writer_ok = reader_ok;
        } else {
            // Different endpoints — check concurrently
            let (reader_result, writer_result) = tokio::join!(
                self.check_client(&self.reader, "reader"),
                self.check_client(&self.writer, "writer"),
            );

            let elapsed = start.elapsed().as_millis() as u64;

            match reader_result {
                Ok(v) => {
                    debug!(role = "reader", latency_ms = elapsed, "healthy");
                    version = v;
                    reader_ok = true;
                }
                Err(e) => {
                    warn!(role = "reader", error = %e, "health check failed");
                    reader_ok = false;
                }
            }

            match writer_result {
                Ok(v) => {
                    debug!(role = "writer", latency_ms = elapsed, "healthy");
                    if version.is_empty() {
                        version = v;
                    }
                    writer_ok = true;
                }
                Err(e) => {
                    warn!(role = "writer", error = %e, "health check failed");
                    writer_ok = false;
                }
            }
        }

        if reader_ok && writer_ok {
            info!(
                version = %version,
                shared = self.shared,
                latency_ms = start.elapsed().as_millis() as u64,
                "ArangoDB healthy"
            );
        }

        HealthStatus {
            version,
            reader_ok,
            writer_ok,
            shared: self.shared,
            route: self.route(reader_ok, writer_ok),
        }
    }

    /// Which endpoints this pool is pinned to and whether each answered.
    ///
    /// Reported so an operator can see from `status` alone that a daemon is
    /// on the proxy sockets, without reading its configuration (spec 2.2).
    pub fn route(&self, reader_ok: bool, writer_ok: bool) -> RouteHealth {
        let describe = |client: &ArangoClient, healthy: bool| RouteEndpoint {
            // A TCP client has no socket; its base URL is the endpoint.
            socket: client
                .socket_path()
                .map(|p| p.display().to_string())
                .or_else(|| Some(client.base_url().to_string()).filter(|u| !u.is_empty())),
            healthy,
        };
        RouteHealth {
            fallback: !(self.reader.is_pinned() && self.writer.is_pinned()),
            reader: describe(&self.reader, reader_ok),
            writer: describe(&self.writer, writer_ok),
        }
    }

    /// Ping a single client and extract the version string.
    async fn check_client(&self, client: &ArangoClient, role: &str) -> Result<String, ArangoError> {
        let resp = client.get("version").await?;
        let version = resp
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        debug!(role, version, "client responded");
        Ok(version.to_string())
    }
}

/// Result of a health check.
#[derive(Debug, Clone, Serialize)]
pub struct HealthStatus {
    /// ArangoDB server version string.
    pub version: String,
    /// Whether the reader client is healthy.
    pub reader_ok: bool,
    /// Whether the writer client is healthy.
    pub writer_ok: bool,
    /// Whether reader and writer share the same connection.
    pub shared: bool,
    /// The routes in use and their individual health.
    pub route: RouteHealth,
}

/// `database.sockets.fallback` and the two endpoints it governs.
#[derive(Debug, Clone, Serialize)]
pub struct RouteHealth {
    /// False when the clients are pinned to the proxy sockets.
    pub fallback: bool,
    pub reader: RouteEndpoint,
    pub writer: RouteEndpoint,
}

/// One route's endpoint and whether it answered `GET /_api/version`.
#[derive(Debug, Clone, Serialize)]
pub struct RouteEndpoint {
    /// The Unix socket path in use. For a TCP client (fallback on, no socket)
    /// this holds the base URL instead.
    pub socket: Option<String>,
    pub healthy: bool,
}

/// Compare two clients' endpoints to determine if they share a connection.
///
/// For Unix socket clients: canonicalizes paths to handle symlinks.
/// For TCP clients: compares base URLs.
/// Mixed socket/TCP: always different.
fn endpoints_equal(
    socket_a: Option<&Path>,
    socket_b: Option<&Path>,
    base_url_a: &str,
    base_url_b: &str,
) -> bool {
    match (socket_a, socket_b) {
        (Some(a), Some(b)) => {
            // Try canonical comparison first to resolve symlinks
            match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
                (Ok(ca), Ok(cb)) => ca == cb,
                _ => a == b,
            }
        }
        (None, None) => base_url_a.trim_end_matches('/') == base_url_b.trim_end_matches('/'),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_from_config_shared() {
        let mut config = HadesConfig::default();
        config.database.name = Some("test_pool_db".to_string());
        let pool = ArangoPool::from_config(&config).unwrap();
        assert!(pool.is_shared());
        assert_eq!(pool.database(), "test_pool_db");
    }

    #[test]
    fn test_pool_accessors() {
        let config = HadesConfig::with_database("test_db");
        let pool = ArangoPool::from_config(&config).unwrap();
        // Both should target the same database
        assert_eq!(pool.reader().database(), pool.writer().database());
    }

    /// One-shot HTTP responder on a Unix socket, answering `GET /_api/version`.
    fn serve_version(path: &Path) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::UnixListener::bind(path).unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut conn, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = conn.read(&mut buf).await;
                    let body = r#"{"server":"arango","version":"3.12.0"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = conn.write_all(resp.as_bytes()).await;
                });
            }
        });
    }

    #[tokio::test]
    async fn health_reports_route_and_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let ro = dir.path().join("ro.sock");
        let rw = dir.path().join("rw.sock");
        serve_version(&ro);

        let mut config = HadesConfig::with_database("route_db");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(ro.to_str().unwrap().into());
        config.database.sockets.readwrite = Some(rw.to_str().unwrap().into());
        let pool = ArangoPool::from_config(&config).unwrap();

        let status = pool.health_check().await;
        assert!(status.reader_ok);
        assert!(!status.writer_ok);
        assert!(!status.route.fallback);
        assert_eq!(status.route.reader.socket.as_deref(), ro.to_str());
        assert!(status.route.reader.healthy);
        assert_eq!(status.route.writer.socket.as_deref(), rw.to_str());
        assert!(!status.route.writer.healthy);

        let json = serde_json::to_value(&status.route).unwrap();
        assert_eq!(json["fallback"], false);
        assert_eq!(json["reader"]["healthy"], true);
        assert_eq!(json["writer"]["healthy"], false);
    }

    #[test]
    fn route_reports_fallback_on_for_default_config() {
        let config = HadesConfig::with_database("route_db");
        let pool = ArangoPool::from_config(&config).unwrap();
        assert!(pool.route(true, true).fallback);
    }
}

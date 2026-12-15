//! HTTP transport for ArangoDB over Unix socket or TCP.
//!
//! Uses `hyperlocal` for Unix domain socket connections (the primary path)
//! and falls back to TCP via `hyper-util` when no socket is available.

use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::Engine;
use http::header::{AUTHORIZATION, CONTENT_TYPE};
use http::{Method, Request, StatusCode, Uri};
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Bytes;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use hyperlocal::{UnixClientExt, UnixConnector};
use serde_json::Value;
use tracing::{debug, trace};

use super::error::{ArangoError, ArangoErrorBody};
use crate::config::HadesConfig;

/// Async ArangoDB client.
///
/// Sends HTTP requests to ArangoDB over a Unix domain socket (preferred)
/// or TCP.  Each instance targets a single database.
/// Default request timeout (30 seconds, matches Python read_timeout).
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Default pool idle timeout (90 seconds).
const DEFAULT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Clone)]
pub struct ArangoClient {
    /// Unix socket path, if connected via UDS.
    socket_path: Option<PathBuf>,
    /// Base URL for TCP connections (e.g. `http://localhost:8529`).
    base_url: String,
    /// Target database name.
    database: String,
    /// Pre-encoded Basic auth header value.
    auth_header: Option<String>,
    /// Timeout for individual HTTP requests.
    request_timeout: Duration,
    /// Optional wire-byte ceiling, enforced before JSON deserialization.
    response_limit: Option<usize>,
    transaction_id: Option<String>,
    /// The hyper client for Unix socket connections.
    unix_client: Option<Client<UnixConnector, Full<Bytes>>>,
    /// The hyper client for TCP connections.
    tcp_client: Option<Client<hyper_util::client::legacy::connect::HttpConnector, Full<Bytes>>>,
}

impl std::fmt::Debug for ArangoClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArangoClient")
            .field("socket_path", &self.socket_path)
            .field("base_url", &self.base_url)
            .field("database", &self.database)
            .field("has_auth", &self.auth_header.is_some())
            .finish()
    }
}

impl ArangoClient {
    /// Select a validated database on the same explicit administrative connection.
    /// Provisioning never rediscovers endpoints or copies credentials into receipts.
    pub(crate) fn for_database(&self, name: &str) -> Result<Self, ArangoError> {
        if self.transaction_id.is_some()
            || name.is_empty()
            || name.len() > 64
            || !name.as_bytes()[0].is_ascii_alphabetic()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(ArangoError::Request(
                "invalid provisioning database selection".into(),
            ));
        }
        let mut client = self.clone();
        client.database = name.into();
        Ok(client)
    }

    pub(crate) fn in_transaction(&self, id: &str) -> Result<Self, ArangoError> {
        if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ArangoError::Request(
                "invalid transaction identifier".into(),
            ));
        }
        let mut client = self.clone();
        client.transaction_id = Some(id.to_owned());
        Ok(client)
    }

    /// Create a client from the HADES configuration.
    ///
    /// Socket discovery priority:
    /// 1. Explicit socket from config (readonly/readwrite)
    /// 2. Direct socket: `/run/arangodb3/arangodb.sock`
    /// 3. TCP fallback: `http://{host}:{port}`
    ///
    /// `read_only` selects the read-only or read-write socket path.
    pub fn from_config(config: &HadesConfig, read_only: bool) -> Result<Self, ArangoError> {
        if !config.database.sockets.fallback {
            check_pinned_sockets(config)?;
        }
        let socket_path = resolve_socket(config, read_only);
        let database = config
            .effective_database()
            .map_err(|e| ArangoError::Request(e.to_string()))?
            .to_string();
        let base_url = config
            .database_url()
            .map_err(|e| ArangoError::Request(e.to_string()))?;

        let auth_header = config.database.password.as_deref().map(|pw| {
            let credentials = format!("{}:{}", config.database.username, pw);
            let encoded = base64::engine::general_purpose::STANDARD.encode(credentials);
            format!("Basic {encoded}")
        });

        let mut client = Self {
            socket_path: socket_path.clone(),
            base_url,
            database,
            auth_header,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            response_limit: None,
            transaction_id: None,
            unix_client: None,
            tcp_client: None,
        };

        if let Some(ref sock) = socket_path {
            client.unix_client = Some(Client::unix());
            debug!(
                socket = %sock.display(),
                db = %client.database,
                "ArangoDB client using Unix socket"
            );
        } else {
            let connector = hyper_util::client::legacy::connect::HttpConnector::new();
            client.tcp_client = Some(
                Client::builder(TokioExecutor::new())
                    .pool_idle_timeout(DEFAULT_POOL_IDLE_TIMEOUT)
                    .build(connector),
            );
            debug!(
                url = %client.base_url,
                db = %client.database,
                "ArangoDB client using TCP"
            );
        }

        Ok(client)
    }

    /// Create a client with an explicit socket path (for testing).
    pub fn with_socket(
        socket_path: PathBuf,
        database: &str,
        username: &str,
        password: &str,
    ) -> Self {
        let credentials = format!("{username}:{password}");
        let encoded = base64::engine::general_purpose::STANDARD.encode(credentials);

        Self {
            socket_path: Some(socket_path),
            base_url: String::new(),
            database: database.to_string(),
            auth_header: Some(format!("Basic {encoded}")),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            response_limit: None,
            transaction_id: None,
            unix_client: Some(Client::unix()),
            tcp_client: None,
        }
    }

    /// Create a client with an explicit TCP URL (for testing).
    pub fn with_url(base_url: &str, database: &str, username: &str, password: &str) -> Self {
        let credentials = format!("{username}:{password}");
        let encoded = base64::engine::general_purpose::STANDARD.encode(credentials);
        let connector = hyper_util::client::legacy::connect::HttpConnector::new();

        Self {
            socket_path: None,
            base_url: base_url.to_string(),
            database: database.to_string(),
            auth_header: Some(format!("Basic {encoded}")),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            response_limit: None,
            transaction_id: None,
            unix_client: None,
            tcp_client: Some(
                Client::builder(TokioExecutor::new())
                    .pool_idle_timeout(DEFAULT_POOL_IDLE_TIMEOUT)
                    .build(connector),
            ),
        }
    }

    /// Set a per-response wire-byte ceiling before JSON parsing.
    ///
    /// This bounds the HTTP payload, not the parsed JSON heap or total bytes
    /// across cursor pages. Callers must budget those separately.
    pub fn with_response_limit(mut self, bytes: usize) -> Result<Self, ArangoError> {
        if bytes == 0 {
            return Err(ArangoError::Request(
                "response byte limit must be positive".into(),
            ));
        }
        self.response_limit = Some(bytes);
        Ok(self)
    }

    /// The database this client targets.
    pub fn database(&self) -> &str {
        &self.database
    }

    /// The base URL for TCP connections (empty when using Unix socket).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The socket path, if using Unix domain socket.
    pub fn socket_path(&self) -> Option<&Path> {
        self.socket_path.as_deref()
    }

    // ── HTTP primitives ────────────────────────────────────────────

    /// Send a GET request to `/_db/{database}/_api/{path}`.
    pub async fn get(&self, path: &str) -> Result<Value, ArangoError> {
        self.request(Method::GET, path, None).await
    }

    /// Send a POST request with a JSON body.
    pub async fn post(&self, path: &str, body: &Value) -> Result<Value, ArangoError> {
        self.request(Method::POST, path, Some(body)).await
    }

    /// Send a PUT request with a JSON body.
    pub async fn put(&self, path: &str, body: &Value) -> Result<Value, ArangoError> {
        self.request(Method::PUT, path, Some(body)).await
    }

    /// Send a PATCH request with a JSON body.
    pub async fn patch(&self, path: &str, body: &Value) -> Result<Value, ArangoError> {
        self.request(Method::PATCH, path, Some(body)).await
    }

    /// Send a DELETE request.
    pub async fn delete(&self, path: &str) -> Result<Value, ArangoError> {
        self.request(Method::DELETE, path, None).await
    }

    /// Send a POST request with a raw string body (for NDJSON import).
    pub async fn post_raw(
        &self,
        path: &str,
        body: &str,
        content_type: &str,
    ) -> Result<Value, ArangoError> {
        self.request_raw(Method::POST, path, body.as_bytes(), content_type)
            .await
    }

    /// General-purpose request to `/_db/{database}/_api/{path}`.
    ///
    /// This is the escape hatch for any ArangoDB REST call not covered
    /// by the typed methods above.
    pub async fn request(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value, ArangoError> {
        let body_bytes = match body {
            Some(v) => serde_json::to_vec(v)?,
            None => Vec::new(),
        };
        self.request_raw(method, path, &body_bytes, "application/json")
            .await
    }

    /// Low-level request with raw bytes body.
    async fn request_raw(
        &self,
        method: Method,
        path: &str,
        body: &[u8],
        content_type: &str,
    ) -> Result<Value, ArangoError> {
        let api_path = format!("/_db/{}/_api/{}", self.database, path);
        let uri = self.build_uri(&api_path)?;

        trace!(%method, %uri, body_len = body.len(), "ArangoDB request");

        let mut builder = Request::builder().method(method).uri(uri);

        builder = builder.header(CONTENT_TYPE, content_type);
        if let Some(id) = &self.transaction_id {
            builder = builder.header("x-arango-trx-id", id);
        }

        if let Some(ref auth) = self.auth_header {
            builder = builder.header(AUTHORIZATION, auth.as_str());
        }

        let req = builder
            .body(Full::new(Bytes::copy_from_slice(body)))
            .map_err(|e| ArangoError::Request(e.to_string()))?;

        let timeout = self.request_timeout;
        let response_future = if let Some(ref client) = self.unix_client {
            client.request(req)
        } else if let Some(ref client) = self.tcp_client {
            client.request(req)
        } else {
            return Err(ArangoError::Request("no transport configured".to_string()));
        };

        let deadline = tokio::time::Instant::now() + timeout;
        let response = tokio::time::timeout_at(deadline, response_future)
            .await
            .map_err(|_| {
                ArangoError::Request(format!("request timed out after {}s", timeout.as_secs()))
            })??;

        let status = response.status();
        let body = Limited::new(
            response.into_body(),
            self.response_limit.unwrap_or(usize::MAX),
        );
        let body_bytes = tokio::time::timeout_at(deadline, body.collect())
            .await
            .map_err(|_| {
                ArangoError::Request(format!(
                    "response body timed out within {}s request budget",
                    timeout.as_secs_f64()
                ))
            })?
            .map_err(|error| ArangoError::Request(format!("response body rejected: {error}")))?
            .to_bytes();

        trace!(
            status = status.as_u16(),
            body_len = body_bytes.len(),
            "ArangoDB response"
        );

        // 204 No Content → empty success
        if status == StatusCode::NO_CONTENT {
            return Ok(Value::Object(serde_json::Map::new()));
        }

        // Try to parse as JSON
        let json: Value = if body_bytes.is_empty() {
            Value::Object(serde_json::Map::new())
        } else {
            serde_json::from_slice(&body_bytes).unwrap_or_else(|_| {
                // Non-JSON response — wrap as raw text
                serde_json::json!({
                    "raw": String::from_utf8_lossy(&body_bytes)
                })
            })
        };

        if status.is_success() {
            return Ok(json);
        }

        // Try to parse ArangoDB's structured error response
        if let Ok(err_body) = serde_json::from_value::<ArangoErrorBody>(json.clone()) {
            return Err(ArangoError::Api {
                status: status.as_u16(),
                error_num: err_body.error_num,
                message: err_body.error_message,
                body: json,
            });
        }

        Err(ArangoError::Http {
            status: status.as_u16(),
            message: json.to_string(),
        })
    }

    /// Build a URI for the given path, using Unix socket or TCP.
    fn build_uri(&self, path: &str) -> Result<Uri, ArangoError> {
        if let Some(ref socket) = self.socket_path {
            Ok(hyperlocal::Uri::new(socket, path).into())
        } else {
            format!("{}{}", self.base_url, path)
                .parse()
                .map_err(|e| ArangoError::Request(format!("invalid URI: {e}")))
        }
    }
}

// ---------------------------------------------------------------------------
// Socket discovery
// ---------------------------------------------------------------------------

/// Direct ArangoDB socket.
const DIRECT_SOCKET: &str = "/run/arangodb3/arangodb.sock";

/// Resolve the best available socket path from config and filesystem probing.
/// Build-time checks for `database.sockets.fallback = false`.
///
/// Pinning only means something if both sockets are named, are distinct and
/// cannot be resolved against a changing cwd, so each is refused here, before
/// any client exists, rather than surfacing later as a confusing request error.
/// Deliberately no existence check: a proxy that is down must fail at request
/// time (and recover when it returns), not stop the daemon from starting.
fn check_pinned_sockets(config: &HadesConfig) -> Result<(), ArangoError> {
    let sockets = &config.database.sockets;
    let readonly = sockets.readonly.as_deref().ok_or_else(|| {
        ArangoError::Config(
            "database.sockets.fallback is false, so database.sockets.readonly \
             (ARANGO_RO_SOCKET) must name the read-only proxy socket"
                .into(),
        )
    })?;
    let readwrite = sockets.readwrite.as_deref().ok_or_else(|| {
        ArangoError::Config(
            "database.sockets.fallback is false, so database.sockets.readwrite \
             (ARANGO_RW_SOCKET) must name the read-write proxy socket"
                .into(),
        )
    })?;
    for (key, path) in [("readonly", readonly), ("readwrite", readwrite)] {
        if !Path::new(path).is_absolute() {
            return Err(ArangoError::Config(format!(
                "database.sockets.{key} must be an absolute path when fallback is off, got '{path}'"
            )));
        }
    }
    if readonly == readwrite {
        return Err(ArangoError::Config(format!(
            "database.sockets.readonly and readwrite both name '{readonly}'. \
             With fallback off they must be the two proxy sockets"
        )));
    }
    Ok(())
}

fn resolve_socket(config: &HadesConfig, read_only: bool) -> Option<PathBuf> {
    // 1. Explicit socket from config (set via YAML or env override)
    if let Some(socket) = config.effective_socket(read_only) {
        let path = PathBuf::from(socket);
        if path.exists() {
            debug!(socket = %path.display(), "using configured socket");
            return Some(path);
        }
        debug!(socket = %path.display(), "configured socket not found, probing");
    }

    // 2. Direct ArangoDB socket
    let direct = PathBuf::from(DIRECT_SOCKET);
    if direct.exists() {
        debug!(socket = %direct.display(), "using direct ArangoDB socket");
        return Some(direct);
    }

    // 3. No socket found — caller will use TCP
    debug!("no Unix socket found, will use TCP");
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn bounded_mock(
        response: &'static [u8],
        delay: Duration,
    ) -> (tempfile::TempDir, ArangoClient, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("transport.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                request.push(stream.read_u8().await.unwrap());
                assert!(request.len() <= 4096, "mock request headers too large");
            }
            stream.write_all(response).await.unwrap();
            tokio::time::sleep(delay).await;
        });
        let client = ArangoClient::with_socket(socket, "fixture", "root", "fixture");
        (dir, client, task)
    }

    #[tokio::test]
    async fn bounded_response_accepts_exact_limit() {
        let (_dir, client, task) = bounded_mock(
            b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}",
            Duration::ZERO,
        )
        .await;
        let value = client
            .with_response_limit(11)
            .unwrap()
            .get("version")
            .await
            .unwrap();
        assert_eq!(value, serde_json::json!({"ok": true}));
        task.await.unwrap();
    }

    #[tokio::test]
    async fn bounded_response_rejects_chunked_overflow_before_json() {
        let (_dir, client, task) = bounded_mock(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\nabcdef\r\n6\r\nghijkl\r\n0\r\n\r\n", Duration::ZERO
        ).await;
        let error = client
            .with_response_limit(11)
            .unwrap()
            .get("version")
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("length limit exceeded"),
            "{error}"
        );
        task.await.unwrap();
    }

    #[tokio::test]
    async fn bounded_response_body_shares_request_deadline() {
        let (_dir, mut client, task) = bounded_mock(
            b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{",
            Duration::from_secs(5),
        )
        .await;
        client.request_timeout = Duration::from_millis(100);
        let error = client
            .with_response_limit(11)
            .unwrap()
            .get("version")
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("response body timed out"),
            "{error}"
        );
        task.abort();
        let _ = task.await;
    }

    #[test]
    fn test_build_uri_tcp() {
        let client = ArangoClient {
            socket_path: None,
            base_url: "http://localhost:8529".into(),
            database: "test_db".into(),
            auth_header: None,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            response_limit: None,
            transaction_id: None,
            unix_client: None,
            tcp_client: None,
        };

        let uri = client.build_uri("/_db/test_db/_api/version").unwrap();
        assert_eq!(
            uri.to_string(),
            "http://localhost:8529/_db/test_db/_api/version"
        );
    }

    #[test]
    fn test_build_uri_unix_socket() {
        let client = ArangoClient {
            socket_path: Some(PathBuf::from("/tmp/test.sock")),
            base_url: String::new(),
            database: "test_db".into(),
            auth_header: None,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            response_limit: None,
            transaction_id: None,
            unix_client: None,
            tcp_client: None,
        };

        let uri = client.build_uri("/_db/test_db/_api/version").unwrap();
        // hyperlocal encodes the socket path in the URI authority
        let uri_str = uri.to_string();
        assert!(uri_str.contains("_api/version"), "URI: {uri_str}");
    }

    #[test]
    fn test_auth_header_encoding() {
        let client = ArangoClient::with_url("http://localhost:8529", "test_db", "root", "secret");
        let auth = client.auth_header.unwrap();
        assert!(auth.starts_with("Basic "));
        // Decode and verify
        let encoded = auth.strip_prefix("Basic ").unwrap();
        let decoded = String::from_utf8(
            base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(decoded, "root:secret");
    }

    #[test]
    fn test_client_from_config_defaults() {
        let config = HadesConfig::with_database("test_db");
        // This will fall through to TCP since no sockets exist in test env
        let client = ArangoClient::from_config(&config, true).unwrap();
        assert_eq!(client.database(), "test_db");
        // No password in default config → no auth header
        assert!(client.auth_header.is_none());
    }

    fn pinned(ro: Option<&str>, rw: Option<&str>) -> HadesConfig {
        let mut config = HadesConfig::with_database("test_db");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = ro.map(str::to_owned);
        config.database.sockets.readwrite = rw.map(str::to_owned);
        config
    }

    fn config_message(config: &HadesConfig) -> String {
        match ArangoClient::from_config(config, true) {
            Err(e @ ArangoError::Config(_)) => {
                assert_eq!(e.kind(), crate::db::error::ArangoErrorKind::Client);
                e.to_string()
            }
            other => panic!("expected ArangoError::Config, got {other:?}"),
        }
    }

    #[test]
    fn pinned_readonly_unset() {
        assert_eq!(
            config_message(&pinned(None, Some("/run/rw.sock"))),
            "database.sockets.fallback is false, so database.sockets.readonly \
             (ARANGO_RO_SOCKET) must name the read-only proxy socket"
        );
    }

    #[test]
    fn pinned_readwrite_unset() {
        assert_eq!(
            config_message(&pinned(Some("/run/ro.sock"), None)),
            "database.sockets.fallback is false, so database.sockets.readwrite \
             (ARANGO_RW_SOCKET) must name the read-write proxy socket"
        );
    }

    #[test]
    fn pinned_relative_paths() {
        assert_eq!(
            config_message(&pinned(Some("x"), Some("/run/rw.sock"))),
            "database.sockets.readonly must be an absolute path when fallback is off, got 'x'"
        );
        assert_eq!(
            config_message(&pinned(Some("/run/ro.sock"), Some("y"))),
            "database.sockets.readwrite must be an absolute path when fallback is off, got 'y'"
        );
    }

    #[test]
    fn pinned_same_path() {
        assert_eq!(
            config_message(&pinned(Some("/run/x.sock"), Some("/run/x.sock"))),
            "database.sockets.readonly and readwrite both name '/run/x.sock'. \
             With fallback off they must be the two proxy sockets"
        );
    }

    #[test]
    fn pinned_valid_config_builds_without_socket_existing() {
        let config = pinned(Some("/run/ro.sock"), Some("/run/rw.sock"));
        assert!(ArangoClient::from_config(&config, true).is_ok());
    }
}

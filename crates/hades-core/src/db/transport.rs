//! HTTP transport for ArangoDB over Unix socket or TCP.
//!
//! Uses `hyperlocal` for Unix domain socket connections (the primary path)
//! and falls back to TCP via `hyper-util` when no socket is available, unless
//! `database.sockets.fallback` is off, in which case each route is pinned to
//! its configured proxy socket and nothing else is ever tried.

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
use tracing::{debug, info, trace};

use super::error::{ArangoError, ArangoErrorBody, Route, UnavailableCause};
use super::segment::name_segment;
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
    /// The route this client is pinned to, set only with
    /// `database.sockets.fallback` off, so request failures can name the
    /// route and its proxy. `None` with the fallback on and for the explicit
    /// constructors, whose errors stay exactly as they were before s12b.
    pinned_route: Option<Route>,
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
    /// Socket discovery priority, with `database.sockets.fallback` on (the
    /// default):
    /// 1. Explicit socket from config (readonly/readwrite), if it exists
    /// 2. Direct socket: `/run/arangodb3/arangodb.sock`
    /// 3. TCP fallback: `http://{host}:{port}`
    ///
    /// With the fallback off there is no discovery: the reader uses exactly
    /// `readonly` and the writer exactly `readwrite`, unprobed, and no TCP
    /// client is built. A proxy that is down fails the request with
    /// [`ArangoError::EndpointUnavailable`] instead of rerouting (s12b).
    ///
    /// `read_only` selects the read-only or read-write socket path.
    pub fn from_config(config: &HadesConfig, read_only: bool) -> Result<Self, ArangoError> {
        Self::from_config_with(config, read_only, Path::new(DIRECT_SOCKET))
    }

    /// [`Self::from_config`] with the direct socket as a parameter, so tests
    /// can put a live listener there and prove a pinned client never uses it.
    fn from_config_with(
        config: &HadesConfig,
        read_only: bool,
        direct: &Path,
    ) -> Result<Self, ArangoError> {
        let fallback_off = !config.database.sockets.fallback;
        if fallback_off {
            check_pinned_sockets(config)?;
        }
        let route = Route::for_read_only(read_only);
        let socket_path = resolve_socket_with(config, read_only, direct);
        if fallback_off && socket_path.is_none() {
            // check_pinned_sockets has already required both sockets, so this
            // cannot happen; it is checked anyway because the alternative
            // below is a TCP client, which is exactly what pinning forbids.
            return Err(ArangoError::Config(format!(
                "database.sockets.fallback is false and the {route} has no socket"
            )));
        }
        // Failures are named only for a pinned client (ruling S9). With the
        // fallback on, the configured socket is not known to be a proxy (the
        // shipped template points both routes at arangod's own socket), and
        // spec 2.1 promises nothing changes there, error kinds included.
        let pinned_route = fallback_off.then_some(route);
        let database = config
            .effective_database()
            .map_err(|e| ArangoError::Request(e.to_string()))?
            .to_string();
        database_segment(&database)?;
        let base_url = config
            .database_url()
            .map_err(|e| ArangoError::Request(e.to_string()))?;

        let auth_header = config.database.password.as_ref().map(|pw| {
            let credentials = format!("{}:{}", config.database.username, pw.expose());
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
            pinned_route,
        };

        if let Some(ref sock) = socket_path {
            client.unix_client = Some(Client::unix());
            if fallback_off {
                // One line per client so an operator can see from the log
                // alone what HADES is pinned to.
                info!(
                    route = %route,
                    socket = %sock.display(),
                    fallback = false,
                    db = %client.database,
                    "ArangoDB client pinned to proxy socket"
                );
            } else {
                debug!(
                    socket = %sock.display(),
                    db = %client.database,
                    "ArangoDB client using Unix socket"
                );
            }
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
            pinned_route: None,
        }
    }

    /// Create a client with an explicit TCP URL (for testing).
    #[cfg(test)]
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
            pinned_route: None,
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

    /// Wait `timeout` for each response instead of the default (s32).
    ///
    /// For one call that is known to take long, on a clone: an index build
    /// holds its request open until the build is done.
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// The database this client targets.
    pub fn database(&self) -> &str {
        &self.database
    }

    /// The base URL for TCP connections (empty when using Unix socket).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// True when this client was built with `database.sockets.fallback` off.
    pub fn is_pinned(&self) -> bool {
        self.pinned_route.is_some()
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
        // `path` arrives already built: its callers pass each segment through
        // `db::segment`, which cannot be done here without losing which `/`
        // and `?` belong to the path and which came with a name (s37).
        let database = database_segment(&self.database)?;
        let api_path = format!("/_db/{database}/_api/{path}");
        let uri = self.build_uri(&api_path)?;

        trace!(%method, %uri, body_len = body.len(), "ArangoDB request");
        // Kept only for a pinned client, the one case a refusal is named.
        // `Method::clone` does not allocate for the standard methods.
        let refusal_method = self.pinned_route.map(|_| method.clone());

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
            })?
            .map_err(|error| self.name_connect_error(error))?;

        let status = response.status();
        // Read before the body consumes the response. Only the proxy sets it,
        // so its absence is what keeps ArangoDB's own 403 an `Api` error.
        let proxy_marker = response
            .headers()
            .get(PROXY_MARKER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let body = Limited::new(
            response.into_body(),
            self.response_limit.unwrap_or(usize::MAX),
        );
        // A body that cannot be read must not hide a classification already
        // known from the status and marker (PR 266 review): the caller would
        // lose PROXY_REFUSED / DATABASE_UNAVAILABLE. The limit and deadline
        // still apply; only the error that reports their breach changes.
        let read_result = match tokio::time::timeout_at(deadline, body.collect()).await {
            Err(_) => Err(format!(
                "response body timed out within {}s request budget",
                timeout.as_secs_f64()
            )),
            Ok(Err(error)) => Err(format!("response body rejected: {error}")),
            Ok(Ok(collected)) => Ok(Vec::<u8>::from(collected.to_bytes())),
        };
        let (body_bytes, read_failure) = match read_result {
            Ok(bytes) => (bytes, None),
            Err(message) => (Vec::new(), Some(message)),
        };

        trace!(
            status = status.as_u16(),
            body_len = body_bytes.len(),
            "ArangoDB response"
        );

        if let (Some(route), Some(marker)) = (self.pinned_route, proxy_marker.as_deref()) {
            let socket = || self.socket_path.clone().unwrap_or_default();
            let text = || match &read_failure {
                Some(failure) => format!("proxy reply body unreadable ({failure})"),
                None => String::from_utf8_lossy(&body_bytes).trim().to_owned(),
            };
            match (status.as_u16(), marker) {
                (403, "refused") => {
                    return Err(ArangoError::ProxyRefused {
                        route,
                        socket: socket(),
                        method: refusal_method.as_ref().map_or("", Method::as_str).into(),
                        path: api_path.into(),
                        text: text().into(),
                    });
                }
                (502..=504, "upstream-unavailable") => {
                    return Err(ArangoError::EndpointUnavailable {
                        route,
                        socket: socket(),
                        cause: UnavailableCause::Upstream(text()),
                        fallback_off: true,
                    });
                }
                _ => {}
            }
        }

        if let Some(failure) = read_failure {
            return Err(ArangoError::Request(failure));
        }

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

    /// Name a failure to reach this route's socket (spec s12b 2.3).
    ///
    /// The cause is the `std::io::Error` from the Unix connect, found by
    /// walking hyper's source chain. Anything else, and any client that is
    /// not pinned, stays `ArangoError::Transport`.
    fn name_connect_error(&self, error: hyper_util::client::legacy::Error) -> ArangoError {
        let (Some(route), Some(socket)) = (self.pinned_route, self.socket_path.as_ref()) else {
            return error.into();
        };
        if !error.is_connect() {
            return error.into();
        }
        let mut source = std::error::Error::source(&error);
        while let Some(current) = source {
            if let Some(io) = current.downcast_ref::<std::io::Error>() {
                let cause = match io.kind() {
                    std::io::ErrorKind::NotFound => UnavailableCause::Missing,
                    std::io::ErrorKind::ConnectionRefused => UnavailableCause::Refused,
                    std::io::ErrorKind::PermissionDenied => UnavailableCause::PermissionDenied,
                    _ => break,
                };
                return ArangoError::EndpointUnavailable {
                    route,
                    socket: socket.clone(),
                    cause,
                    fallback_off: true,
                };
            }
            source = current.source();
        }
        error.into()
    }

    /// Build a URI for the given path, using Unix socket or TCP.
    fn build_uri(&self, path: &str) -> Result<Uri, ArangoError> {
        let invalid = |e: &dyn std::fmt::Display| ArangoError::Request(format!("invalid URI: {e}"));
        if let Some(ref socket) = self.socket_path {
            // `hyperlocal::Uri::new` unwraps its parse, so a path holding a
            // space or control character panicked the request task (s37). The
            // path is parsed here, where a failure is an error, and hyperlocal
            // only ever encodes the socket into the authority.
            let request: Uri = path.parse().map_err(|e| invalid(&e))?;
            let mut parts = Uri::from(hyperlocal::Uri::new(socket, "/")).into_parts();
            parts.path_and_query = request.into_parts().path_and_query;
            Uri::from_parts(parts).map_err(|e| invalid(&e))
        } else {
            format!("{}{}", self.base_url, path)
                .parse()
                .map_err(|e| invalid(&e))
        }
    }
}

// ---------------------------------------------------------------------------
// Socket discovery
// ---------------------------------------------------------------------------

/// ArangoDB's own socket, with no proxy before it. Public because `hades user`
/// connects to it by default (s35).
pub const DIRECT_SOCKET: &str = "/run/arangodb3/arangodb.sock";

/// Response header the ArangoDB proxies set on their own answers: `refused`
/// on a 403, `upstream-unavailable` on a 502. ArangoDB never sets it.
const PROXY_MARKER: &str = "x-arango-proxy";

/// The database segment of a request path (s37).
///
/// The name is a setting: no daemon request carries it, and the MCP endpoint
/// checks the one an MCP call names before a client is built for it. So a bad
/// one is [`ArangoError::Config`], like a bad socket setting, and not the
/// `InvalidSegment` that tells a caller its own parameter was refused.
fn database_segment(name: &str) -> Result<String, ArangoError> {
    name_segment("configured database name", name).map_err(|e| ArangoError::Config(e.to_string()))
}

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
    // Compare components, not strings: `./` segments and doubled separators
    // spell the same socket. Lexical only, since a socket need not exist yet,
    // and `..` is left alone because resolving it needs the filesystem.
    if Path::new(readonly)
        .components()
        .eq(Path::new(readwrite).components())
    {
        return Err(ArangoError::Config(format!(
            "database.sockets.readonly and readwrite both name '{readonly}'. \
             With fallback off they must be the two proxy sockets"
        )));
    }
    Ok(())
}

/// Resolve the best available socket path from config and filesystem probing.
///
/// `direct` is the direct ArangoDB socket ([`DIRECT_SOCKET`] outside tests).
/// With the fallback off this is not discovery at all: the route's configured
/// socket is returned unprobed and `direct` is never considered. Probing would
/// fix the decision for the client's lifetime, so a daemon started while a
/// proxy was down would never use it; unprobed, the next request finds the
/// proxy once it is back.
fn resolve_socket_with(config: &HadesConfig, read_only: bool, direct: &Path) -> Option<PathBuf> {
    if !config.database.sockets.fallback {
        return config.effective_socket(read_only).map(PathBuf::from);
    }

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
    if direct.exists() {
        debug!(socket = %direct.display(), "using direct ArangoDB socket");
        return Some(direct.to_path_buf());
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
            pinned_route: None,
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
            pinned_route: None,
        };

        let uri = client.build_uri("/_db/test_db/_api/version").unwrap();
        // hyperlocal encodes the socket path in the URI authority
        let uri_str = uri.to_string();
        assert!(uri_str.contains("_api/version"), "URI: {uri_str}");
    }

    /// A client pinned by hand to a socket that does not exist: a path refused
    /// while building the URI comes back as `Request`, and a request that was
    /// sent comes back as a connection error. The two cannot be confused.
    fn client_without_a_server(dir: &tempfile::TempDir) -> ArangoClient {
        ArangoClient {
            socket_path: Some(dir.path().join("absent.sock")),
            base_url: String::new(),
            database: "test_db".into(),
            auth_header: None,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            response_limit: None,
            transaction_id: None,
            unix_client: Some(Client::unix()),
            tcp_client: None,
            pinned_route: None,
        }
    }

    async fn assert_unbuildable_path_is_an_error(path: &str) {
        let dir = tempfile::tempdir().unwrap();
        let error = client_without_a_server(&dir).get(path).await.unwrap_err();
        let ArangoError::Request(message) = &error else {
            panic!("expected a refusal before sending, got {error:?}");
        };
        assert!(message.starts_with("invalid URI: "), "{message}");
        assert!(!message.chars().any(char::is_control), "{message:?}");
    }

    // s37: each of these panicked the request task on a Unix socket, because
    // `hyperlocal::Uri::new` unwraps its parse. TCP already returned an error.
    #[tokio::test]
    async fn unix_path_with_a_space_is_an_error_not_a_panic() {
        assert_unbuildable_path_is_an_error("collection/a b/count").await;
    }

    #[tokio::test]
    async fn unix_path_with_a_newline_is_an_error_not_a_panic() {
        assert_unbuildable_path_is_an_error("document/tasks/a\nb").await;
    }

    #[tokio::test]
    async fn unix_path_over_the_uri_limit_is_an_error_not_a_panic() {
        assert_unbuildable_path_is_an_error(&"k".repeat(70_000)).await;
    }

    /// Names no request path can hold, and none a caller of a daemon sent.
    const BAD_DATABASE_NAMES: [&str; 4] = ["", "a/_api/version?", "..", "a\nb"];

    #[track_caller]
    fn assert_database_is_misconfigured(name: &str, error: &ArangoError) {
        let ArangoError::Config(message) = error else {
            panic!("{name:?}: expected the configuration error, got {error:?}");
        };
        assert!(
            message.starts_with("the configured database name "),
            "{message}"
        );
        assert!(!message.chars().any(char::is_control), "{message:?}");
    }

    /// The database comes from `--db`, the environment or the YAML, so a bad
    /// one is the configuration error a bad socket setting gets, at the point
    /// the client is built (s37).
    #[test]
    fn a_client_is_not_built_for_a_bad_database_name() {
        let dir = tempfile::tempdir().unwrap();
        for name in BAD_DATABASE_NAMES {
            let mut config = crate::db::segment::harness::unreachable_config(&dir);
            config.database.name = Some(name.into());
            for read_only in [true, false] {
                let error = ArangoClient::from_config(&config, read_only).unwrap_err();
                assert_database_is_misconfigured(name, &error);
            }
        }
    }

    /// `with_socket` and `with_url` cannot fail, so the first request answers
    /// for a name they were given (s37).
    #[tokio::test]
    async fn a_request_on_a_bad_database_name_is_a_configuration_error() {
        let dir = tempfile::tempdir().unwrap();
        for name in BAD_DATABASE_NAMES {
            let mut client = client_without_a_server(&dir);
            client.database = name.into();
            let error = client.get("version").await.unwrap_err();
            assert_database_is_misconfigured(name, &error);
        }
    }

    /// Control for the harness above: a well-formed path does get sent.
    #[tokio::test]
    async fn unix_path_that_builds_reaches_the_connection() {
        let dir = tempfile::tempdir().unwrap();
        let error = client_without_a_server(&dir)
            .get("collection/ok/count")
            .await
            .unwrap_err();
        assert!(!matches!(error, ArangoError::Request(_)), "{error:?}");
    }

    /// The Unix URI is assembled from parts since s37, so it is held to
    /// exactly what `hyperlocal` itself builds, query included.
    #[test]
    fn unix_uri_matches_what_hyperlocal_builds() {
        let dir = tempfile::tempdir().unwrap();
        let client = client_without_a_server(&dir);
        let path = "/_db/test_db/_api/index?collection=a%20b";
        let expected: Uri = hyperlocal::Uri::new(client.socket_path.as_ref().unwrap(), path).into();
        assert_eq!(client.build_uri(path).unwrap(), expected);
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
    fn pinned_same_path_equivalent_spellings() {
        for (ro, rw) in [
            (
                "/run/arango-rwproxy/./readwrite.sock",
                "/run/arango-rwproxy/readwrite.sock",
            ),
            (
                "/run/arango-rwproxy//readwrite.sock",
                "/run/arango-rwproxy/readwrite.sock",
            ),
            ("//run//x.sock", "/run/./x.sock"),
        ] {
            let message = config_message(&pinned(Some(ro), Some(rw)));
            assert!(message.contains("both name"), "{ro} vs {rw}: {message}");
        }
    }

    #[test]
    fn pinned_valid_config_builds_without_socket_existing() {
        let config = pinned(Some("/run/ro.sock"), Some("/run/rw.sock"));
        assert!(ArangoClient::from_config(&config, true).is_ok());
    }

    // ── Fallback off: resolution and runtime errors (spec 4.2, items 3 to 8) ──

    use crate::db::error::{ArangoErrorKind, Route, UnavailableCause};

    /// A pinned config whose two sockets live in `dir` (neither created).
    fn pinned_in(dir: &Path) -> (HadesConfig, PathBuf, PathBuf) {
        let ro = dir.join("ro.sock");
        let rw = dir.join("rw.sock");
        let config = pinned(ro.to_str(), rw.to_str());
        (config, ro, rw)
    }

    fn proxy_reply(status: &str, proxy: Option<&str>, body: &str) -> String {
        let marker = proxy
            .map(|value| format!("X-Arango-Proxy: {value}\r\n"))
            .unwrap_or_default();
        format!(
            "HTTP/1.1 {status}\r\n{marker}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// Answer exactly one request on a Unix socket at `socket`.
    fn serve_once(socket: &Path, response: String) -> tokio::task::JoinHandle<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::UnixListener::bind(socket).unwrap();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                request.push(stream.read_u8().await.unwrap());
                assert!(request.len() <= 4096, "mock request headers too large");
            }
            stream.write_all(response.as_bytes()).await.unwrap();
        })
    }

    fn assert_nothing_accepted(result: std::io::Result<impl std::fmt::Debug>) {
        match result {
            Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::WouldBlock, "{e}"),
            Ok(conn) => panic!("a connection reached an endpoint fallback must not use: {conn:?}"),
        }
    }

    /// Item 3: the configured path is kept as-is (no existence probe), and a
    /// live listener at the direct socket is never contacted.
    #[tokio::test]
    async fn pinned_socket_never_uses_direct() {
        let dir = tempfile::tempdir().unwrap();
        let direct = dir.path().join("arangodb.sock");
        let listener = std::os::unix::net::UnixListener::bind(&direct).unwrap();
        listener.set_nonblocking(true).unwrap();
        let (config, ro, rw) = pinned_in(dir.path());

        assert_eq!(
            resolve_socket_with(&config, true, &direct),
            Some(ro.clone())
        );
        assert_eq!(
            resolve_socket_with(&config, false, &direct),
            Some(rw.clone())
        );

        let client = ArangoClient::from_config_with(&config, true, &direct).unwrap();
        assert_eq!(client.socket_path(), Some(ro.as_path()));
        assert!(client.tcp_client.is_none());
        let error = client.get("version").await.unwrap_err();
        assert!(
            matches!(error, ArangoError::EndpointUnavailable { .. }),
            "{error:?}"
        );
        assert_nothing_accepted(listener.accept());
    }

    /// Item 4: a missing socket is `EndpointUnavailable`, and the TCP endpoint
    /// named by `ARANGO_HOST`/`ARANGO_PORT` is never built or contacted.
    #[tokio::test]
    async fn missing_socket_is_endpoint_unavailable_and_no_tcp() {
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        tcp.set_nonblocking(true).unwrap();
        let port = tcp.local_addr().unwrap().port();
        let mut config = HadesConfig::with_database("test_db");
        {
            let _env = crate::config::test_env::env_guard();
            // SAFETY: every env-mutating test holds the crate-wide env lock.
            unsafe {
                std::env::set_var("ARANGO_HOST", "127.0.0.1");
                std::env::set_var("ARANGO_PORT", port.to_string());
            }
            let applied = config.apply_env_overrides();
            unsafe {
                std::env::remove_var("ARANGO_HOST");
                std::env::remove_var("ARANGO_PORT");
            }
            applied.unwrap();
        }
        assert_eq!(config.database.port, port);
        let dir = tempfile::tempdir().unwrap();
        let (pinned_config, _ro, rw) = pinned_in(dir.path());
        config.database.sockets = pinned_config.database.sockets;

        let client = ArangoClient::from_config(&config, false).unwrap();
        assert!(client.tcp_client.is_none());
        assert_eq!(client.socket_path(), Some(rw.as_path()));

        let error = client.get("version").await.unwrap_err();
        match &error {
            ArangoError::EndpointUnavailable {
                route,
                socket,
                cause,
                fallback_off,
            } => {
                assert_eq!(*route, Route::Writer);
                assert_eq!(socket, &rw);
                assert_eq!(*cause, UnavailableCause::Missing);
                assert!(*fallback_off);
            }
            other => panic!("expected EndpointUnavailable, got {other:?}"),
        }
        assert_eq!(error.kind(), ArangoErrorKind::Unavailable);
        assert_eq!(
            error.to_string(),
            format!(
                "the read-write ArangoDB proxy socket {} does not exist. Is arango-rwproxy \
                 running? Fallback is off, so no other endpoint was tried.",
                rw.display()
            )
        );
        assert_nothing_accepted(tcp.accept());
    }

    /// Item 5: a socket file with no listener behind it.
    #[tokio::test]
    async fn stale_socket_is_connection_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        drop(std::os::unix::net::UnixListener::bind(&ro).unwrap());
        assert!(ro.exists());

        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("version").await.unwrap_err();
        assert!(
            matches!(
                &error,
                ArangoError::EndpointUnavailable {
                    route: Route::Reader,
                    cause: UnavailableCause::Refused,
                    ..
                }
            ),
            "{error:?}"
        );
        assert_eq!(
            error.to_string(),
            format!(
                "the read-only ArangoDB proxy socket {} refused the connection. \
                 Fallback is off, so no other endpoint was tried.",
                ro.display()
            )
        );
    }

    /// Item 6: a socket the HADES user may not open. Root ignores the mode,
    /// so the test proves nothing there and is skipped.
    #[tokio::test]
    async fn unwritable_socket_is_permission_denied() {
        // SAFETY: geteuid has no preconditions and cannot fail.
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipped: root ignores socket permissions");
            return;
        }
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let _listener = std::os::unix::net::UnixListener::bind(&ro).unwrap();
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o000)).unwrap();

        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("version").await.unwrap_err();
        assert!(
            matches!(
                &error,
                ArangoError::EndpointUnavailable {
                    cause: UnavailableCause::PermissionDenied,
                    ..
                }
            ),
            "{error:?}"
        );
        assert_eq!(
            error.to_string(),
            format!(
                "HADES may not open the read-only ArangoDB proxy socket {} (permission denied). \
                 The HADES user must be in the socket's group.",
                ro.display()
            )
        );
    }

    /// Item 7a: the proxy's own refusal is named, and never mistaken for
    /// ArangoDB's.
    #[tokio::test]
    async fn proxy_403_with_header_is_proxy_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let text = "write operations are not permitted on the read-only proxy";
        let task = serve_once(&ro, proxy_reply("403 Forbidden", Some("refused"), text));

        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client
            .request(Method::POST, "document/c", None)
            .await
            .unwrap_err();
        match &error {
            ArangoError::ProxyRefused {
                route,
                socket,
                method,
                path,
                text: got,
            } => {
                assert_eq!(*route, Route::Reader);
                assert_eq!(socket, &ro);
                assert_eq!(&**method, "POST");
                assert_eq!(&**path, "/_db/test_db/_api/document/c");
                assert_eq!(&**got, text);
            }
            other => panic!("expected ProxyRefused, got {other:?}"),
        }
        assert_eq!(error.kind(), ArangoErrorKind::Forbidden);
        assert_eq!(
            error.to_string(),
            format!("the read-only proxy refused POST /_db/test_db/_api/document/c: {text}")
        );
        task.await.unwrap();
    }

    /// Item 7b: a 403 without the proxy's header is ArangoDB's own refusal.
    #[tokio::test]
    async fn arango_403_without_header_stays_api_error() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let body = r#"{"error":true,"errorNum":11,"errorMessage":"not authorized to execute this request","code":403}"#;
        let task = serve_once(&ro, proxy_reply("403 Forbidden", None, body));

        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("collection").await.unwrap_err();
        assert!(
            matches!(
                error,
                ArangoError::Api {
                    status: 403,
                    error_num: 11,
                    ..
                }
            ),
            "{error:?}"
        );
        task.await.unwrap();
    }

    /// Item 7c: the proxy is up but cannot reach ArangoDB.
    #[tokio::test]
    async fn upstream_unavailable_502_is_endpoint_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let text = "dial unix /run/arangodb3/arangodb.sock: connect: no such file or directory";
        let task = serve_once(
            &ro,
            proxy_reply("502 Bad Gateway", Some("upstream-unavailable"), text),
        );

        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("version").await.unwrap_err();
        match &error {
            ArangoError::EndpointUnavailable {
                route: Route::Reader,
                cause: UnavailableCause::Upstream(got),
                ..
            } => assert_eq!(got, text),
            other => panic!("expected EndpointUnavailable(Upstream), got {other:?}"),
        }
        assert_eq!(error.kind(), ArangoErrorKind::Unavailable);
        assert_eq!(
            error.to_string(),
            format!(
                "the read-only proxy at {} cannot reach ArangoDB: {text}",
                ro.display()
            )
        );
        task.await.unwrap();
    }

    /// Item 8: a pool built while the proxy is down uses it as soon as it is
    /// back, with no restart, because the path was never probed at build time.
    #[tokio::test]
    async fn pool_recovers_when_socket_appears() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let pool = crate::db::ArangoPool::from_config(&config).unwrap();

        let error = pool.reader().get("version").await.unwrap_err();
        assert!(
            matches!(
                error,
                ArangoError::EndpointUnavailable {
                    cause: UnavailableCause::Missing,
                    ..
                }
            ),
            "{error:?}"
        );

        let task = serve_once(&ro, proxy_reply("200 OK", None, r#"{"version":"3.12"}"#));
        let value = pool.reader().get("version").await.unwrap();
        assert_eq!(value, serde_json::json!({"version": "3.12"}));
        task.await.unwrap();
    }

    /// Item 10: with the fallback on, resolution is what it was before s12b.
    #[tokio::test]
    async fn fallback_on_behaviour_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let direct = dir.path().join("arangodb.sock");
        let ro = dir.path().join("ro.sock");
        let mut config = HadesConfig::with_database("test_db");
        assert!(config.database.sockets.fallback);
        config.database.sockets.readonly = Some(ro.to_str().unwrap().into());

        // The writer still borrows the reader's socket.
        assert_eq!(config.effective_socket(false), ro.to_str());

        // Nothing exists: no socket, so the client is built on TCP.
        assert_eq!(resolve_socket_with(&config, true, &direct), None);
        let client = ArangoClient::from_config_with(&config, true, &direct).unwrap();
        assert!(client.socket_path().is_none());
        assert!(client.tcp_client.is_some());

        // A live direct socket wins over a missing configured one.
        let _direct = std::os::unix::net::UnixListener::bind(&direct).unwrap();
        assert_eq!(
            resolve_socket_with(&config, true, &direct),
            Some(direct.clone())
        );

        // An existing configured socket wins over the direct one.
        let _ro = std::os::unix::net::UnixListener::bind(&ro).unwrap();
        assert_eq!(
            resolve_socket_with(&config, true, &direct),
            Some(ro.clone())
        );
        assert_eq!(resolve_socket_with(&config, false, &direct), Some(ro));
    }

    /// A fallback-on client whose configured socket is `socket`, with the
    /// direct socket somewhere that does not exist.
    fn fallback_on_client(dir: &Path, socket: &Path) -> ArangoClient {
        let mut config = HadesConfig::with_database("test_db");
        assert!(config.database.sockets.fallback);
        config.database.sockets.readonly = Some(socket.to_str().unwrap().into());
        let direct = dir.join("absent-direct.sock");
        ArangoClient::from_config_with(&config, true, &direct).unwrap()
    }

    /// Ruling S9: with the fallback on, the configured socket may be arangod's
    /// own (the shipped template), so a dead socket stays `Transport`.
    #[tokio::test]
    async fn fallback_on_dropped_socket_stays_transport() {
        let dir = tempfile::tempdir().unwrap();
        let ro = dir.path().join("ro.sock");
        let listener = std::os::unix::net::UnixListener::bind(&ro).unwrap();
        let client = fallback_on_client(dir.path(), &ro);
        assert_eq!(client.socket_path(), Some(ro.as_path()));
        drop(listener);

        let error = client.get("version").await.unwrap_err();
        assert!(matches!(error, ArangoError::Transport(_)), "{error:?}");
        assert_eq!(error.kind(), ArangoErrorKind::Transport);
    }

    /// Ruling S9: with the fallback on, the proxy marker is not read at all.
    #[tokio::test]
    async fn fallback_on_proxy_marker_403_stays_api() {
        let dir = tempfile::tempdir().unwrap();
        let ro = dir.path().join("ro.sock");
        let body = r#"{"error":true,"errorNum":11,"errorMessage":"forbidden","code":403}"#;
        let task = serve_once(&ro, proxy_reply("403 Forbidden", Some("refused"), body));
        let client = fallback_on_client(dir.path(), &ro);

        let error = client
            .request(Method::POST, "document/c", None)
            .await
            .unwrap_err();
        assert!(
            matches!(error, ArangoError::Api { status: 403, .. }),
            "{error:?}"
        );
        task.await.unwrap();
    }

    /// 503 and 504 carrying `upstream-unavailable` map exactly like 502.
    #[tokio::test]
    async fn upstream_unavailable_503_and_504_map_like_502() {
        for status in ["503 Service Unavailable", "504 Gateway Timeout"] {
            let dir = tempfile::tempdir().unwrap();
            let (config, ro, _rw) = pinned_in(dir.path());
            let task = serve_once(
                &ro,
                proxy_reply(status, Some("upstream-unavailable"), "upstream down"),
            );
            let client = ArangoClient::from_config(&config, true).unwrap();
            let error = client.get("version").await.unwrap_err();
            match &error {
                ArangoError::EndpointUnavailable {
                    route: Route::Reader,
                    cause: UnavailableCause::Upstream(text),
                    ..
                } => assert_eq!(text, "upstream down", "{status}"),
                other => panic!("{status}: expected Upstream, got {other:?}"),
            }
            assert_eq!(error.kind(), ArangoErrorKind::Unavailable);
            task.await.unwrap();
        }
    }

    /// A 502 with no marker is not the proxy's, so it stays as before s12b.
    #[tokio::test]
    async fn pinned_502_without_marker_stays_http() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let task = serve_once(&ro, proxy_reply("502 Bad Gateway", None, "bad gateway"));
        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("version").await.unwrap_err();
        assert!(
            matches!(error, ArangoError::Http { status: 502, .. }),
            "{error:?}"
        );
        task.await.unwrap();
    }

    /// Only the exact marker values are recognised; anything else is not a
    /// proxy refusal.
    #[tokio::test]
    async fn pinned_403_with_unknown_marker_stays_api() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let body = r#"{"error":true,"errorNum":11,"errorMessage":"forbidden","code":403}"#;
        let task = serve_once(&ro, proxy_reply("403 Forbidden", Some("something"), body));
        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("collection").await.unwrap_err();
        assert!(
            matches!(error, ArangoError::Api { status: 403, .. }),
            "{error:?}"
        );
        task.await.unwrap();
    }

    /// A marked proxy reply whose body cannot be read keeps its typed error
    /// (PR 266 review): the caller must not lose PROXY_REFUSED or
    /// DATABASE_UNAVAILABLE because the body broke after the headers.
    #[tokio::test]
    async fn marked_reply_with_broken_body_keeps_proxy_classification() {
        for (status, marker) in [
            ("403 Forbidden", "refused"),
            ("502 Bad Gateway", "upstream-unavailable"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let (config, ro, _rw) = pinned_in(dir.path());
            // Promises 100 bytes, sends 4, then the stream ends.
            let reply = format!(
                "HTTP/1.1 {status}\r\nX-Arango-Proxy: {marker}\r\nContent-Length: 100\r\n\r\nstop"
            );
            let task = serve_once(&ro, reply);
            let client = ArangoClient::from_config(&config, true).unwrap();
            let error = client.get("version").await.unwrap_err();
            match &error {
                ArangoError::ProxyRefused { text, .. } => {
                    assert_eq!(marker, "refused");
                    assert!(text.contains("body unreadable"), "{text}");
                }
                ArangoError::EndpointUnavailable {
                    cause: UnavailableCause::Upstream(text),
                    ..
                } => {
                    assert_eq!(marker, "upstream-unavailable");
                    assert!(text.contains("body unreadable"), "{text}");
                }
                other => panic!("{status}: expected a proxy error, got {other:?}"),
            }
            task.await.unwrap();
        }
    }

    /// An unmarked reply with a broken body is still a plain request error.
    #[tokio::test]
    async fn unmarked_reply_with_broken_body_stays_request_error() {
        let dir = tempfile::tempdir().unwrap();
        let (config, ro, _rw) = pinned_in(dir.path());
        let task = serve_once(
            &ro,
            "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 100\r\n\r\nstop".to_string(),
        );
        let client = ArangoClient::from_config(&config, true).unwrap();
        let error = client.get("version").await.unwrap_err();
        assert!(matches!(error, ArangoError::Request(_)), "{error:?}");
        task.await.unwrap();
    }

    /// With the fallback on there was another endpoint to try, so the
    /// messages do not claim otherwise.
    #[test]
    fn fallback_on_messages_omit_fallback_sentence() {
        let error = ArangoError::EndpointUnavailable {
            route: Route::Reader,
            socket: PathBuf::from("/run/arango-roproxy/readonly.sock"),
            cause: UnavailableCause::Missing,
            fallback_off: false,
        };
        assert_eq!(
            error.to_string(),
            "the read-only ArangoDB proxy socket /run/arango-roproxy/readonly.sock does not \
             exist. Is arango-roproxy running?"
        );
        let error = ArangoError::EndpointUnavailable {
            route: Route::Writer,
            socket: PathBuf::from("/run/arango-rwproxy/readwrite.sock"),
            cause: UnavailableCause::Refused,
            fallback_off: false,
        };
        assert_eq!(
            error.to_string(),
            "the read-write ArangoDB proxy socket /run/arango-rwproxy/readwrite.sock refused \
             the connection."
        );
    }
}

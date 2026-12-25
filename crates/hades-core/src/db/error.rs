//! ArangoDB error types.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Error returned by ArangoDB operations.
#[derive(Debug, thiserror::Error)]
pub enum ArangoError {
    /// ArangoDB returned an HTTP error with a structured error body.
    #[error("ArangoDB {status}: {message} (error {error_num})")]
    Api {
        status: u16,
        error_num: u32,
        message: String,
        /// Full response body for debugging.
        body: serde_json::Value,
    },

    /// HTTP-level error without a parseable ArangoDB body.
    #[error("HTTP {status}: {message}")]
    Http { status: u16, message: String },

    /// Transport-level error (connection refused, timeout, etc).
    #[error("transport error: {0}")]
    Transport(#[from] hyper_util::client::legacy::Error),

    /// Error building or sending the HTTP request.
    #[error("request error: {0}")]
    Request(String),

    /// The HADES configuration cannot build a client (checked before any
    /// connection is attempted).
    #[error("{0}")]
    Config(String),

    /// The socket for this route cannot be used, or the proxy behind it
    /// cannot reach ArangoDB. "Try again later": nothing about the request
    /// itself was refused.
    #[error("{}", unavailable_message(*.route, .socket, .cause, *.fallback_off))]
    EndpointUnavailable {
        route: Route,
        socket: PathBuf,
        cause: UnavailableCause,
        /// Whether another endpoint could have been tried. Only shapes the
        /// message: there is never a retry elsewhere from this error.
        fallback_off: bool,
    },

    /// The proxy refused the request (a 403 carrying `X-Arango-Proxy:
    /// refused`). Unlike `EndpointUnavailable`, retrying cannot help.
    ///
    /// `Box<str>` rather than `String` keeps `ArangoError` small: with three
    /// `String`s it reached 104 bytes and pushed every `Result<_,
    /// HandlerError>` over clippy's `result_large_err` threshold.
    #[error("the {} proxy refused {method} {path}: {text}", .route.access())]
    ProxyRefused {
        route: Route,
        socket: PathBuf,
        method: Box<str>,
        path: Box<str>,
        text: Box<str>,
    },

    /// A name, key or id that cannot be a segment of a request path. Nothing
    /// was sent. Built only by `db::segment` (s37), which escapes `shown`, so
    /// no control character a caller supplied is echoed back.
    #[error("the {what} \"{shown}\" was refused because {reason}")]
    InvalidSegment {
        what: &'static str,
        shown: Box<str>,
        reason: &'static str,
    },

    /// JSON serialization/deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Classify errors for matching without inspecting fields.
impl ArangoError {
    pub fn kind(&self) -> ArangoErrorKind {
        match self {
            Self::Api { status, .. } | Self::Http { status, .. } => match *status {
                401 => ArangoErrorKind::Unauthorized,
                403 => ArangoErrorKind::Forbidden,
                404 => ArangoErrorKind::NotFound,
                409 => ArangoErrorKind::Conflict,
                503 => ArangoErrorKind::Unavailable,
                _ if *status >= 500 => ArangoErrorKind::Server,
                _ => ArangoErrorKind::Client,
            },
            Self::EndpointUnavailable { .. } => ArangoErrorKind::Unavailable,
            Self::ProxyRefused { .. } => ArangoErrorKind::Forbidden,
            Self::Transport(_) => ArangoErrorKind::Transport,
            Self::Request(_) => ArangoErrorKind::Transport,
            Self::Json(_) | Self::Config(_) | Self::InvalidSegment { .. } => {
                ArangoErrorKind::Client
            }
        }
    }

    pub fn is_not_found(&self) -> bool {
        self.kind() == ArangoErrorKind::NotFound
    }

    /// Whether a query was stopped by its own `memoryLimit` (g10 step 1, s51).
    ///
    /// ArangoDB gives error 32 (`ERROR_RESOURCE_LIMIT`) and HTTP 500 both for
    /// this limit and for the server's global one, so only the message tells
    /// them apart. The words are those of `ResourceMonitor::increaseMemoryUsage`
    /// in `lib/Basics/ResourceUsage.cpp` of 3.12. Other words stay a plain
    /// database failure, so a rewording costs a name and never gives a wrong one.
    pub fn is_query_memory_limit(&self) -> bool {
        matches!(
            self,
            Self::Api { error_num: 32, message, .. }
                if message.contains("query would use more memory than allowed")
        )
    }
}

/// Which of the two proxy routes a client serves (spec s12b 2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// `pool.reader()`, pinned to `database.sockets.readonly` (roproxy).
    Reader,
    /// `pool.writer()`, pinned to `database.sockets.readwrite` (rwproxy).
    Writer,
}

impl Route {
    pub(crate) fn for_read_only(read_only: bool) -> Self {
        if read_only {
            Self::Reader
        } else {
            Self::Writer
        }
    }

    /// The access the route's proxy grants, as the messages name it.
    fn access(self) -> &'static str {
        match self {
            Self::Reader => "read-only",
            Self::Writer => "read-write",
        }
    }

    /// The systemd unit an operator should check.
    fn proxy_unit(self) -> &'static str {
        match self {
            Self::Reader => "arango-roproxy",
            Self::Writer => "arango-rwproxy",
        }
    }
}

impl std::fmt::Display for Route {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Reader => "reader",
            Self::Writer => "writer",
        })
    }
}

/// Why a route's endpoint could not serve a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnavailableCause {
    /// The socket file does not exist.
    Missing,
    /// The socket file exists but nothing is listening (a stale file).
    Refused,
    /// The HADES user may not open the socket.
    PermissionDenied,
    /// The proxy answered, but cannot reach ArangoDB; carries its text.
    Upstream(String),
}

/// The runtime messages of spec s12b 2.4, verbatim. The "Fallback is off"
/// sentence is only true when it is off, so it is only said then.
fn unavailable_message(
    route: Route,
    socket: &Path,
    cause: &UnavailableCause,
    fallback_off: bool,
) -> String {
    let access = route.access();
    let socket = socket.display();
    let tail = if fallback_off {
        " Fallback is off, so no other endpoint was tried."
    } else {
        ""
    };
    match cause {
        UnavailableCause::Missing => format!(
            "the {access} ArangoDB proxy socket {socket} does not exist. Is {} running?{tail}",
            route.proxy_unit()
        ),
        UnavailableCause::Refused => {
            format!("the {access} ArangoDB proxy socket {socket} refused the connection.{tail}")
        }
        UnavailableCause::PermissionDenied => format!(
            "HADES may not open the {access} ArangoDB proxy socket {socket} (permission \
             denied). The HADES user must be in the socket's group."
        ),
        UnavailableCause::Upstream(text) => {
            format!("the {access} proxy at {socket} cannot reach ArangoDB: {text}")
        }
    }
}

/// Broad error categories for pattern matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArangoErrorKind {
    NotFound,
    Unauthorized,
    Forbidden,
    Conflict,
    Unavailable,
    Server,
    Client,
    Transport,
}

/// ArangoDB's standard JSON error response body.
#[derive(Debug, Deserialize)]
pub(crate) struct ArangoErrorBody {
    #[allow(dead_code)]
    pub error: bool,
    #[serde(rename = "errorNum")]
    pub error_num: u32,
    #[serde(rename = "errorMessage")]
    pub error_message: String,
    #[allow(dead_code)]
    pub code: u16,
}

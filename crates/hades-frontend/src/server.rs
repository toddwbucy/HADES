//! The local HTTP server: the page's files, seven read-only routes to the
//! library, and three routes of the pairing with Claude Code (g9 step 3).
//!
//! Each route to the library is one method of [`Calls`], so what a page can ask
//! of the endpoint is the list in `calls.rs`. The pairing's routes call nothing:
//! they hold the open view and the person's picks in this process. Who may ask at all is decided in `access.rs`:
//! [`router`] puts every route and every file behind its guard, and nothing is
//! added after it. No route writes to the library.
//!
//! The process connects to the endpoint before it opens its port. A wrong
//! folder or address is then an error in the terminal, and not a page that
//! shows nothing (g9 step 2).

use std::ffi::OsStr;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::{BytesRejection, QueryRejection};
use axum::extract::{DefaultBodyLimit, Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use chrono::Utc;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::access::{Access, guard};
use crate::calls::{CallError, Calls, Endpoint, seen_text};
use crate::channel::Channel;
use crate::mcp_client::{McpClient, load_identity};
use crate::pairing::{ChannelState, Pairing, ViewPost};
use crate::payload::BoundedJson;
use crate::shutdown::shutdown_requested;
use crate::transport_limits::AdmittedListener;

/// How long one route may take. The endpoint ends a call at 60 s and the client
/// at 70 s, so the page gets their answer and not a cut line.
const ROUTE_TIME: Duration = Duration::from_secs(75);

/// How long answers that are under way may still take after a signal. They are
/// reads, so nothing is lost with one that is cut.
const STOP_GRACE: Duration = Duration::from_secs(3);

/// The largest body of a write. A view is two names and two ids.
const MAX_BODY: usize = 16 * 1024;
const MAX_TAB_CHARS: usize = 64;

const HTML: &str = "text/html; charset=utf-8";
const JS: &str = "text/javascript; charset=utf-8";
const CSS: &str = "text/css; charset=utf-8";

/// Every file the page loads, with the path it is served at. They are in the
/// binary, so the page needs no other host. The vendored libraries are pinned:
/// see `web/vendor/PROVENANCE.md`.
///
/// The reading page's files stay in `web/` for g10, and are not in this list.
const ASSETS: &[(&str, &str, &[u8])] = &[
    ("/", HTML, include_bytes!("../web/index.html")),
    ("/viewer.js", JS, include_bytes!("../web/viewer.js")),
    ("/workspace.js", JS, include_bytes!("../web/workspace.js")),
    ("/pairing.js", JS, include_bytes!("../web/pairing.js")),
    (
        "/workspace-model.js",
        JS,
        include_bytes!("../web/workspace-model.js"),
    ),
    (
        "/workspace.css",
        CSS,
        include_bytes!("../web/workspace.css"),
    ),
    (
        "/hades-logo.png",
        "image/png",
        include_bytes!("../web/hades-logo.png"),
    ),
    (
        "/vendor/graphology.min.js",
        JS,
        include_bytes!("../web/vendor/graphology.min.js"),
    ),
    (
        "/vendor/sigma.min.js",
        JS,
        include_bytes!("../web/vendor/sigma.min.js"),
    ),
    (
        "/vendor/fa2.bundle.min.js",
        JS,
        include_bytes!("../web/vendor/fa2.bundle.min.js"),
    ),
];

/// Serves the viewer until a signal ends it. Nothing listens before the
/// endpoint has answered.
pub async fn serve(endpoint: &str, identity_dir: &Path, bind: &str) -> Result<()> {
    let requested = Access::loopback(bind)?;
    let identity = load_identity(identity_dir)?;
    let client = tokio::select! {
        // The error can hold the endpoint's own words, and goes to a terminal.
        client = McpClient::connect(endpoint, identity) => {
            client.map_err(|error| anyhow!(seen_text(&format!("{error:#}"))))?
        }
        () = shutdown_requested() => bail!("stopped before the viewer was ready"),
    };
    // Read once, here. `hades-viewer hook` reads the same variable in its own
    // process.
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR");
    let runtime_dir = runtime_dir.as_deref();
    run(Calls::new(client), requested, runtime_dir, print_ready).await
}

/// The part of [`serve`] after the connection. `announce` gets the one line that
/// holds the link, once the port is open.
async fn run<E: Endpoint>(
    calls: Calls<E>,
    requested: SocketAddr,
    runtime_dir: Option<&OsStr>,
    announce: impl FnOnce(&str) -> Result<()>,
) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(requested)
        .await
        .with_context(|| format!("failed to bind {requested}"))?;
    // With port 0 the system has picked the port here. The link, the cookie's
    // name and the Host check all take it from this address.
    let addr = listener
        .local_addr()
        .context("failed to read the bound address")?;
    let access = Arc::new(Access::new(addr, calls.database().to_owned()));
    let pairing = Arc::new(Pairing::new(calls.database().to_owned()));
    let app = router(Arc::new(calls), access.clone(), pairing.clone());
    // After the port is bound, and before the link is out. Dropping the future,
    // as the end of this function does, takes the socket file away.
    let hooks = listen_for_hooks(runtime_dir, pairing);
    tracing::info!(%addr, "hades-viewer serving");
    announce(&format!(
        "hades-viewer is ready. Open this link once: {}",
        access.link()
    ))?;
    let server =
        axum::serve(AdmittedListener(listener), app).with_graceful_shutdown(shutdown_requested());
    tokio::select! {
        ended = server => ended.context("server error"),
        () = async {
            shutdown_requested().await;
            tokio::time::sleep(STOP_GRACE).await;
        } => Ok(()),
        () = hooks => Ok(()),
    }
}

/// Opens the hooks' socket and gives the future that answers on it, which never
/// ends. A viewer without it still serves its page, and the page says why the
/// pairing is off. Call it inside a tokio runtime.
fn listen_for_hooks(
    runtime_dir: Option<&OsStr>,
    pairing: Arc<Pairing>,
) -> impl Future<Output = ()> + use<> {
    let channel = match Channel::open(runtime_dir) {
        Ok(channel) => {
            pairing.set_channel(ChannelState::On);
            Some(channel)
        }
        Err(reason) => {
            tracing::warn!("pairing with Claude Code is off: {reason}");
            pairing.set_channel(ChannelState::Off {
                reason: reason.to_string(),
            });
            None
        }
    };
    async move {
        match channel {
            Some(channel) => channel.run(pairing).await,
            None => std::future::pending().await,
        }
    }
}

/// The ready line is the command's output, so it goes to stdout. It holds the
/// link, so a stdout that cannot be written ends the start: without the link the
/// viewer is of no use, and the log must not get it instead. The error does not
/// repeat the line.
fn print_ready(line: &str) -> Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    writeln!(out, "{line}")
        .and_then(|()| out.flush())
        .context("the link could not be written to stdout, so the viewer stops")
}

/// Every route and every file, behind the guard.
pub fn router<E: Endpoint>(
    calls: Arc<Calls<E>>,
    access: Arc<Access>,
    pairing: Arc<Pairing>,
) -> Router {
    let pairing = Router::new()
        .route("/api/pairing", get(pairing_list))
        .route("/api/view", post(view))
        .route("/api/pair", post(pair))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(pairing);
    let mut routes = Router::new()
        .route("/api/start", get(start::<E>))
        .route("/api/list", get(list::<E>))
        .route("/api/search", get(search::<E>))
        .route("/api/passage", get(passage::<E>))
        .route("/api/node", get(node::<E>))
        .route("/api/neighbors", get(neighbors::<E>))
        .route("/api/text", get(text::<E>))
        .with_state(calls)
        .merge(pairing)
        .route_layer(middleware::from_fn(route_deadline));
    for &(path, kind, body) in ASSETS {
        routes = routes.route(
            path,
            get(move || async move { ([(header::CONTENT_TYPE, kind)], body) }),
        );
    }
    guard(routes, access)
}

fn refused(status: StatusCode, code: &str, error: &str) -> Response {
    (status, BoundedJson(json!({"code": code, "error": error}))).into_response()
}

fn answer<T: Serialize>(result: Result<T, CallError>) -> Response {
    match result {
        Ok(value) => BoundedJson(value).into_response(),
        Err(error) => refused(error.status, &error.code, &error.message),
    }
}

/// When it ends the route, the route's future is dropped, and its slot is free.
async fn route_deadline(request: Request, next: Next) -> Response {
    match tokio::time::timeout(ROUTE_TIME, next.run(request)).await {
        Ok(response) => response,
        Err(_) => refused(
            StatusCode::GATEWAY_TIMEOUT,
            "VIEWER_TIMEOUT",
            "the library did not answer in time",
        ),
    }
}

type Held<E> = State<Arc<Calls<E>>>;
/// A query that cannot be read is an answer of ours. axum's own text repeats
/// parts of it.
type Asked<T> = Result<Query<T>, QueryRejection>;

fn read<T>(asked: Asked<T>) -> Result<T, CallError> {
    asked
        .map(|Query(query)| query)
        .map_err(|_| CallError::invalid("the request lacks a value, or holds one twice".into()))
}

async fn start<E: Endpoint>(State(calls): Held<E>) -> Response {
    answer(calls.start().await)
}

#[derive(Deserialize)]
struct ListQuery {
    corpus: String,
}

async fn list<E: Endpoint>(State(calls): Held<E>, asked: Asked<ListQuery>) -> Response {
    let work = async { calls.list(read(asked)?.corpus.parse()?).await };
    answer(work.await)
}

#[derive(Deserialize)]
struct SearchQuery {
    corpus: String,
    text: String,
}

async fn search<E: Endpoint>(State(calls): Held<E>, asked: Asked<SearchQuery>) -> Response {
    let work = async {
        let query = read(asked)?;
        let hits = calls.search(query.corpus.parse()?, &query.text).await?;
        Ok(json!({ "hits": hits }))
    };
    answer(work.await)
}

#[derive(Deserialize)]
struct PassageQuery {
    corpus: String,
    parent: String,
    index: u32,
}

async fn passage<E: Endpoint>(State(calls): Held<E>, asked: Asked<PassageQuery>) -> Response {
    let work = async {
        let query = read(asked)?;
        let corpus = query.corpus.parse()?;
        let id = calls.passage(corpus, &query.parent, query.index).await?;
        Ok(json!({ "id": id }))
    };
    answer(work.await)
}

async fn pairing_list(State(pairing): State<Arc<Pairing>>) -> Response {
    BoundedJson(pairing.list(Utc::now())).into_response()
}

type Sent = Result<Bytes, BytesRejection>;

/// The body of a write. A body that does not parse is not repeated: it holds
/// names of what is open.
fn body_of<T: DeserializeOwned>(sent: Sent) -> Result<T, CallError> {
    sent.ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .ok_or_else(|| CallError::invalid("the request's body is not the one of this route".into()))
}

fn done(result: Result<(), CallError>) -> Response {
    match result {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(error) => refused(error.status, &error.code, &error.message),
    }
}

async fn view(State(pairing): State<Arc<Pairing>>, sent: Sent) -> Response {
    done(body_of::<ViewPost>(sent).and_then(|posted| {
        let plain = (1..=MAX_TAB_CHARS).contains(&posted.tab.len())
            && posted
                .tab
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'));
        if !plain {
            return Err(CallError::invalid(
                "a tab is 1 to 64 letters, digits, _ and -".into(),
            ));
        }
        pairing.show(posted, Utc::now());
        Ok(())
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairBody {
    session: String,
    picked: bool,
}

async fn pair(State(pairing): State<Arc<Pairing>>, sent: Sent) -> Response {
    done(body_of::<PairBody>(sent).and_then(|body| {
        pairing
            .pick(&body.session, body.picked)
            .map_err(|_| CallError {
                status: StatusCode::NOT_FOUND,
                code: "NOT_FOUND".into(),
                message: "This session is no longer in the list.".into(),
            })
    }))
}

#[derive(Deserialize)]
struct NodeQuery {
    id: String,
}

async fn node<E: Endpoint>(State(calls): Held<E>, asked: Asked<NodeQuery>) -> Response {
    let work = async { calls.node(&read(asked)?.id).await };
    answer(work.await)
}

#[derive(Deserialize)]
struct NeighborsQuery {
    id: String,
    graph: Option<String>,
}

async fn neighbors<E: Endpoint>(State(calls): Held<E>, asked: Asked<NeighborsQuery>) -> Response {
    let work = async {
        let query = read(asked)?;
        calls.neighbors(&query.id, query.graph.as_deref()).await
    };
    answer(work.await)
}

#[derive(Deserialize)]
struct TextQuery {
    corpus: String,
    parent: String,
}

async fn text<E: Endpoint>(State(calls): Held<E>, asked: Asked<TextQuery>) -> Response {
    let work = async {
        let query = read(asked)?;
        calls.text(query.corpus.parse()?, &query.parent).await
    };
    answer(work.await)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use axum::body::{Body, to_bytes};
    use axum::http::Method;
    use serde_json::Value;
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tower::ServiceExt;

    use super::*;
    use crate::calls::tests::{Fake, fails, fake, healthy};
    use crate::pairing::HookMessage;

    /// One request for each route, as the page sends it.
    const ROUTES: [&str; 7] = [
        "/api/start",
        "/api/list?corpus=default",
        "/api/search?corpus=default&text=how%20late%20chunking%20works",
        "/api/passage?corpus=default&parent=paper_a&index=0",
        "/api/node?id=documents/paper_a",
        "/api/neighbors?id=documents/paper_a&graph=papers",
        "/api/text?corpus=default&parent=paper_a",
    ];

    /// Answers `passage` too: the shared reply of `db_lookup` holds a text and
    /// no id.
    fn answers_all() -> Arc<Calls<Fake>> {
        fake(1000, |tool, arguments| {
            if tool == "db_lookup" && arguments["fields"][0] == "_id" {
                let row = json!({"_id": "chunks/paper_a_chunk_0", "chunk_index": 0});
                return Ok(json!({"documents": [row]}));
            }
            crate::calls::tests::from_files(tool, arguments)
        })
    }

    /// The routes that take a write, each with a body that changes something.
    const WRITES: [(&str, &str); 2] = [
        (
            "/api/view",
            r#"{"tab":"t1","view":{"graph":"papers","node":{"id":"documents/paper_a","name":"Paper A"},"edge":null}}"#,
        ),
        ("/api/pair", r#"{"session":"s1","picked":true}"#),
    ];

    struct Viewer {
        app: Router,
        pairing: Arc<Pairing>,
        calls: Arc<Calls<Fake>>,
        cookie: String,
        page_key: String,
    }

    const HOST: &str = "127.0.0.1:4321";

    async fn ask(app: &Router, method: Method, uri: &str, headers: &[(&str, &str)]) -> Response {
        let mut request = Request::builder()
            .method(method)
            .uri(uri)
            .header(header::HOST, HOST);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let request = request.body(Body::empty()).unwrap();
        app.clone().oneshot(request).await.unwrap()
    }

    async fn body(response: Response) -> String {
        let bytes = to_bytes(response.into_body(), 1 << 24).await.unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn between<'a>(text: &'a str, before: &str, after: &str) -> &'a str {
        let (_, rest) = text.split_once(before).unwrap();
        rest.split_once(after).unwrap().0
    }

    /// The whole router, opened by its link as a person does.
    async fn viewer(calls: Arc<Calls<Fake>>) -> Viewer {
        let access = Access::new(HOST.parse().unwrap(), calls.database().to_owned());
        let link = access.link();
        let pairing = Arc::new(Pairing::new(calls.database().to_owned()));
        let app = router(calls.clone(), Arc::new(access), pairing.clone());
        let opened = ask(
            &app,
            Method::GET,
            link.strip_prefix("http://127.0.0.1:4321").unwrap(),
            &[],
        )
        .await;
        assert_eq!(opened.status(), StatusCode::OK);
        let cookie = opened.headers()[header::SET_COOKIE].to_str().unwrap();
        let cookie = cookie.split(';').next().unwrap().to_owned();
        let page_key = between(&body(opened).await, "page-key\" content=\"", "\"").to_owned();
        Viewer {
            app,
            pairing,
            calls,
            cookie,
            page_key,
        }
    }

    impl Viewer {
        /// A request as the page makes it.
        async fn get(&self, uri: &str) -> (StatusCode, Value) {
            let headers = [
                ("cookie", self.cookie.as_str()),
                ("x-hades-page-key", &self.page_key),
                ("x-hades-database", "laptop_kb"),
            ];
            let response = ask(&self.app, Method::GET, uri, &headers).await;
            let status = response.status();
            let text = body(response).await;
            (status, serde_json::from_str(&text).unwrap_or(json!(text)))
        }

        /// A write as the page makes it, with `without` left out.
        async fn write(&self, uri: &str, sent: &str, without: &str) -> (StatusCode, Value) {
            let headers = [
                ("cookie", self.cookie.as_str()),
                ("x-hades-page-key", &self.page_key),
                ("x-hades-database", "laptop_kb"),
                ("origin", "http://127.0.0.1:4321"),
                ("x-hades-workspace", "1"),
                ("content-type", "application/json"),
            ];
            let mut request = Request::builder()
                .method(Method::POST)
                .uri(uri)
                .header(header::HOST, HOST);
            for (name, value) in headers.into_iter().filter(|(name, _)| *name != without) {
                request = request.header(name, value);
            }
            let request = request.body(Body::from(sent.to_owned())).unwrap();
            let response = self.app.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let text = body(response).await;
            (status, serde_json::from_str(&text).unwrap_or(json!(text)))
        }

        fn prompt(&self, session: &str) -> Option<String> {
            let message = HookMessage::UserPromptSubmit {
                session: session.to_owned(),
                folder: None,
                title: None,
            };
            self.pairing.hear(message, Utc::now()).packet
        }
    }

    #[tokio::test]
    async fn the_api_routes_are_exactly_these() {
        let viewer = viewer(answers_all()).await;
        for (uri, keys) in ROUTES.into_iter().zip([
            &["collections", "database", "graphs"][..],
            &["rows", "total"],
            &["hits"],
            &["id"],
            &["attrs", "collection", "degree", "id", "label"],
            &["edges", "nodes", "rows"],
            &["gap", "overlap", "spacing", "text", "whole"],
        ]) {
            let (status, value) = viewer.get(uri).await;
            assert_eq!(status, StatusCode::OK, "{uri}: {value}");
            let mut found: Vec<_> = value.as_object().unwrap().keys().collect();
            found.sort();
            assert_eq!(found, keys, "{uri}");
        }
        let (status, value) = viewer.get("/api/pairing").await;
        assert_eq!(status, StatusCode::OK, "{value}");
        let mut found: Vec<_> = value.as_object().unwrap().keys().collect();
        found.sort();
        assert_eq!(found, ["reason", "refresh", "sessions", "state"]);
        viewer.prompt("s1");
        for (uri, sent) in WRITES {
            let (status, value) = viewer.write(uri, sent, "").await;
            assert_eq!(status, StatusCode::NO_CONTENT, "{uri}: {value}");
        }
        for uri in [
            "/api/databases",
            "/api/graphs?db=laptop_kb",
            "/api/graph-data?graph=papers",
            "/api/expand?graph=papers&node=documents/paper_a",
            "/api/content?file_key=a",
            "/api/reading/state",
            "/api/reading/chat",
            "/api",
            "/api/",
            "/reading",
            "/reading.js",
            "/reading.css",
            "/reading-chat.js",
            "/workspace-chat.js",
            "/vendor/pdf.mjs",
        ] {
            let (status, value) = viewer.get(uri).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri}: {value}");
        }
    }

    /// The second half fails if a route is added outside `guard`, the first if
    /// the cookie alone opens the API.
    #[tokio::test]
    async fn no_route_runs_without_the_cookie() {
        let viewer = viewer(answers_all()).await;
        let page = [
            ("x-hades-page-key", viewer.page_key.as_str()),
            ("x-hades-database", "laptop_kb"),
        ];
        let cookie = [("cookie", viewer.cookie.as_str()), page[1]];
        for uri in ROUTES {
            let status = ask(&viewer.app, Method::GET, uri, &cookie).await.status();
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri} by cookie alone");
        }
        let files = ASSETS.iter().map(|(path, ..)| *path);
        for uri in ROUTES.into_iter().chain(files).chain(["/open.js", "/x"]) {
            for method in [Method::GET, Method::HEAD, Method::POST] {
                let status = ask(&viewer.app, method.clone(), uri, &page).await.status();
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {uri}");
            }
        }
        viewer.prompt("s1");
        let before = serde_json::to_value(viewer.pairing.list(Utc::now())).unwrap();
        for uri in ["/api/pairing", "/api/view", "/api/pair"] {
            let status = ask(&viewer.app, Method::GET, uri, &cookie).await.status();
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri} by cookie alone");
        }
        for (uri, sent) in WRITES {
            let (status, _) = viewer.write(uri, sent, "cookie").await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{uri}");
        }
        let after = serde_json::to_value(viewer.pairing.list(Utc::now())).unwrap();
        assert_eq!(after, before);
        assert!(viewer.calls.seen().is_empty());
        for (path, kind, bytes) in ASSETS {
            let response = ask(&viewer.app, Method::GET, path, &cookie).await;
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(response.headers()[header::CONTENT_TYPE], *kind);
            let served = to_bytes(response.into_body(), 1 << 24).await.unwrap();
            assert_eq!(served, *bytes, "{path}");
        }
    }

    #[tokio::test]
    async fn a_tool_name_from_the_page_goes_nowhere() {
        let plain = viewer(answers_all()).await;
        plain.get("/api/node?id=documents/a").await;
        let odd = viewer(answers_all()).await;
        let (status, _) = odd
            .get("/api/node?id=documents/a&tool=db_purge&db=other&collection=x&fields=y")
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(odd.calls.seen(), plain.calls.seen());
        assert_eq!(odd.calls.seen().len(), 2);
    }

    #[tokio::test]
    async fn a_request_that_cannot_be_read_sends_nothing_and_is_not_repeated() {
        let viewer = viewer(answers_all()).await;
        for uri in [
            "/api/list",
            "/api/list?corpus=marker",
            "/api/search?corpus=default",
            "/api/passage?corpus=default&parent=a&index=marker",
            "/api/node?id=marker",
            "/api/node?id=documents/a&id=marker",
            "/api/neighbors?graph=marker",
            "/api/neighbors?id=documents/a&graph=",
            "/api/text?parent=marker",
        ] {
            let (status, value) = viewer.get(uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
            assert_eq!(value["code"], "INVALID_PARAMS", "{uri}");
            assert!(!value.to_string().contains("marker"), "{uri}: {value}");
        }
        assert!(viewer.calls.seen().is_empty());
    }

    #[tokio::test]
    async fn an_endpoint_error_is_a_code_and_a_text() {
        let viewer = viewer(fails("REFUSED", "not for you")).await;
        let (status, value) = viewer.get(ROUTES[1]).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(value, json!({"code": "REFUSED", "error": "not for you"}));
    }

    #[tokio::test]
    async fn a_refusal_after_the_database_changed_shows_no_rows() {
        let text = "database 'laptop_kb' is not held for this client (held: reader_kb)";
        let viewer = viewer(fails("REFUSED", text)).await;
        for uri in ROUTES {
            let (status, value) = viewer.get(uri).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
            assert_eq!(value, json!({"code": "REFUSED", "error": text}), "{uri}");
        }
    }

    /// The clock is paused, so it jumps to the deadline once nothing else runs.
    #[tokio::test(start_paused = true)]
    async fn a_slow_endpoint_ends_at_the_route_deadline() {
        // No permit: no call is ever answered.
        let viewer = viewer(fake(0, |_, _| Ok(Value::Null))).await;
        let before = tokio::time::Instant::now();
        // More than there are slots, one after the other.
        for _ in 0..5 {
            let (status, value) = viewer.get(ROUTES[1]).await;
            assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
            assert_eq!(value["code"], "VIEWER_TIMEOUT");
        }
        assert_eq!(before.elapsed().as_secs(), 5 * 75);
    }

    // --- the pairing ---

    #[tokio::test]
    async fn a_view_from_another_site_is_refused() {
        let viewer = viewer(answers_all()).await;
        viewer.prompt("s1");
        viewer.pairing.pick("s1", true).ok().unwrap();
        for (uri, sent) in WRITES {
            for missing in ["origin", "x-hades-workspace"] {
                let (status, _) = viewer.write(uri, sent, missing).await;
                assert_eq!(status, StatusCode::FORBIDDEN, "{uri} without {missing}");
            }
            let (status, _) = viewer.write(uri, sent, "x-hades-database").await;
            assert_eq!(status, StatusCode::CONFLICT, "{uri}");
        }
        assert_eq!(viewer.prompt("s1"), None);
    }

    #[tokio::test]
    async fn a_posted_view_reaches_a_picked_session() {
        let viewer = viewer(answers_all()).await;
        viewer.prompt("s1");
        for (uri, sent) in WRITES {
            let (status, value) = viewer.write(uri, sent, "").await;
            assert_eq!(status, StatusCode::NO_CONTENT, "{uri}: {value}");
        }
        let packet = viewer.prompt("s1").expect("a packet");
        assert!(
            packet.ends_with("node documents/paper_a \"Paper A\"\n"),
            "{packet}"
        );
        let (_, list) = viewer.get("/api/pairing").await;
        assert_eq!(list["sessions"][0]["last_packet"]["text"], packet);
    }

    #[tokio::test]
    async fn a_pick_of_an_unknown_session_is_404() {
        let viewer = viewer(answers_all()).await;
        let (status, value) = viewer.write(WRITES[1].0, WRITES[1].1, "").await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            value,
            json!({"code": "NOT_FOUND", "error": "This session is no longer in the list."})
        );
    }

    #[tokio::test]
    async fn an_unknown_field_is_refused() {
        let viewer = viewer(answers_all()).await;
        viewer.prompt("s1");
        viewer.pairing.pick("s1", true).ok().unwrap();
        viewer.write(WRITES[0].0, WRITES[0].1, "").await;
        let held = viewer.prompt("s1").expect("a packet");
        let long = format!(r#"{{"tab":"{}","view":null}}"#, "t".repeat(65));
        let huge = format!(r#"{{"tab":"t1","view":null}}{}"#, " ".repeat(MAX_BODY));
        for sent in [
            r#"{"tab":"t1","view":{"graph":"g","node":null,"edge":null,"path":"/marker"}}"#,
            r#"{"tab":"t1","view":{"graph":"g","selection_text":"marker"}}"#,
            r#"{"tab":"t1","view":{"node":{"id":"documents/a","name":"a","text":"marker"}}}"#,
            r#"{"tab":"t1","view":null,"marker":1}"#,
            // No `view` at all would read as a closed tab.
            r#"{"tab":"t1"}"#,
            r#"{"tab":"a marker","view":null}"#,
            r#"{"tab":"","view":null}"#,
            "marker",
            &long,
            &huge,
        ] {
            let (status, value) = viewer.write("/api/view", sent, "").await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{sent:.80}");
            assert_eq!(value["code"], "INVALID_PARAMS");
            assert!(!value.to_string().contains("marker"), "{value}");
        }
        let (status, _) = viewer
            .write("/api/pair", r#"{"session":"s1","picked":false,"x":1}"#, "")
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // Neither the view nor the pick changed, so nothing new goes out.
        assert_eq!(viewer.prompt("s1"), None);
        let (_, list) = viewer.get("/api/pairing").await;
        assert_eq!(list["sessions"][0]["picked"], true);
        assert_eq!(list["sessions"][0]["last_packet"]["text"], held);
    }

    #[tokio::test]
    async fn the_pairing_routes_make_no_tool_call() {
        let viewer = viewer(answers_all()).await;
        viewer.prompt("s1");
        viewer.get("/api/pairing").await;
        for (uri, sent) in WRITES {
            viewer.write(uri, sent, "").await;
        }
        assert!(viewer.calls.seen().is_empty());
    }

    #[tokio::test]
    async fn a_channel_that_is_off_says_why() {
        let viewer = viewer(answers_all()).await;
        let _hooks = listen_for_hooks(None, viewer.pairing.clone());
        let (_, list) = viewer.get("/api/pairing").await;
        assert_eq!(list["state"], "off");
        assert!(list["reason"].as_str().unwrap().contains("XDG_RUNTIME_DIR"));
        assert_eq!(viewer.get("/api/start").await.0, StatusCode::OK);

        let runtime = tempfile::tempdir().unwrap();
        std::fs::set_permissions(runtime.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let hooks = listen_for_hooks(Some(runtime.path().as_os_str()), viewer.pairing.clone());
        assert_eq!(viewer.get("/api/pairing").await.1["state"], "on");
        // The end of the server takes the socket file with it.
        let socket = runtime.path().join("hades-viewer/hook.sock");
        assert!(socket.exists());
        drop(hooks);
        assert!(!socket.exists());
    }

    // --- over real connections ---

    async fn raw(addr: SocketAddr, host: &str, target: &str, headers: &str) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let request =
            format!("GET {target} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n{headers}\r\n");
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut reply = Vec::new();
        stream.read_to_end(&mut reply).await.unwrap();
        String::from_utf8_lossy(&reply).into_owned()
    }

    fn status(reply: &str) -> &str {
        reply.split(' ').nth(1).unwrap_or_default()
    }

    /// The owner's choice of the default bind (hub choice c-my280hyo): with port
    /// 0 the system picks, and everything that names a port names the real one.
    #[tokio::test]
    async fn on_port_0_the_link_opens_the_viewer_on_the_real_port() {
        let _admission = crate::transport_limits::ADMISSION_FIXTURE.lock().await;
        let (send, printed) = tokio::sync::oneshot::channel::<String>();
        let calls = Arc::into_inner(healthy()).unwrap();
        let server = run(calls, "127.0.0.1:0".parse().unwrap(), None, |line| {
            send.send(line.to_owned()).unwrap();
            Ok(())
        });
        let client = async {
            let line = printed.await.unwrap();
            let link = line
                .strip_prefix("hades-viewer is ready. Open this link once: http://")
                .unwrap_or_else(|| panic!("not the ready line: {line}"));
            let (host, open) = link.split_at(link.find('/').unwrap());
            let addr: SocketAddr = host.parse().unwrap();
            assert!(addr.ip().is_loopback());
            assert_ne!(addr.port(), 0, "the printed port is the bound one");

            // No other name reaches the link, so none of these uses it up.
            let other = if addr.port() == 1 { 2 } else { addr.port() - 1 };
            for name in [format!("127.0.0.1:{other}"), "127.0.0.1:0".into()] {
                assert_eq!(status(&raw(addr, &name, open, "").await), "421", "{name}");
            }
            assert_eq!(status(&raw(addr, host, "/api/start", "").await), "401");

            let opened = raw(addr, host, open, "").await;
            assert_eq!(status(&opened), "200", "{opened}");
            let cookie = between(&opened, "set-cookie: ", ";");
            assert!(cookie.starts_with(&format!("hades_viewer_{}=", addr.port())));
            let key = between(&opened, "page-key\" content=\"", "\"");
            assert_eq!(status(&raw(addr, host, open, "").await), "401", "once only");

            let cookie = format!("Cookie: {cookie}\r\n");
            assert_eq!(status(&raw(addr, host, "/", &cookie).await), "200");
            assert_eq!(status(&raw(addr, host, "/api/start", &cookie).await), "401");
            let page = format!("{cookie}x-hades-page-key: {key}\r\n");
            let started = raw(addr, host, "/api/start", &page).await;
            assert_eq!(status(&started), "200");
            assert!(started.contains("\"database\":\"laptop_kb\""), "{started}");
            // The same proofs under another spelling of the host.
            let local = format!("localhost:{}", addr.port());
            assert_eq!(status(&raw(addr, &local, "/api/start", &page).await), "200");
        };
        tokio::time::timeout(Duration::from_secs(20), async {
            // The client's end drops the server, and its listener with it.
            tokio::select! {
                result = server => panic!("the server ended first: {result:?}"),
                () = client => {}
            }
            // Its connections run as tasks of their own, so wait for those too.
            crate::transport_limits::all_connections_closed().await;
        })
        .await
        .expect("the server answers and ends in time");
    }

    #[tokio::test]
    async fn a_link_that_cannot_be_printed_ends_the_start_and_is_not_repeated() {
        let link = Mutex::new(String::new());
        let calls = Arc::into_inner(healthy()).unwrap();
        let ended = run(calls, "127.0.0.1:0".parse().unwrap(), None, |line| {
            *link.lock().unwrap() = line.rsplit_once("key=").unwrap().1.to_owned();
            Err(anyhow!("stdout is closed"))
        })
        .await
        .unwrap_err();
        let link = link.into_inner().unwrap();
        assert_eq!(link.len(), 64);
        assert!(!format!("{ended:?}").contains(&link));
    }

    /// The bind is the first check, then the folder. Neither needs an endpoint,
    /// and with neither right nothing is contacted.
    #[tokio::test]
    async fn a_refused_start_names_its_cause() {
        let dir = tempfile::tempdir().unwrap();
        let start = async |bind: &str| {
            let error = serve("https://127.0.0.1:1/mcp", dir.path(), bind).await;
            format!("{:#}", error.unwrap_err())
        };
        let error = start("0.0.0.0:0").await;
        assert!(error.contains("binds loopback only"), "{error}");
        let error = start("127.0.0.1:0").await;
        assert!(error.contains("client.token is missing"), "{error}");
    }
}

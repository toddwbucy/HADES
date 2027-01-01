//! Who may talk to the viewer (g9 step 2).
//!
//! The viewer holds a person's credential for a remote endpoint, so
//! whatever talks to it on loopback has to prove itself. There are two
//! attackers: another local user, who can open a loopback port, and any web
//! site the person visits, which can make the browser send requests to it.
//! Every rule against them is in this file.
//!
//! [`guard`] applies them from the outside in: the reply headers, Host, the
//! one-time link and the cookie, the page key, writes, the stale tab, and then
//! the route. The reply headers are outermost, so they are on every answer, a
//! refused Host included.
//!
//! Each run makes three secrets:
//!
//! - The **link key** is in the link printed on stdout. It works once, and what
//!   it gives out is the other two.
//! - The **cookie** is needed on every path but `/open`, which hands it out.
//! - The **page key** is needed as well on `/api` and every path under `/api/`,
//!   in the header `x-hades-page-key`. It leaves the process only in the body of
//!   the answer to the link, where `/open.js` moves it to `localStorage`.
//!
//! The cookie alone is not enough for the API because browsers do not separate
//! cookies by port: a server that another local user runs on another port of
//! the same loopback name, and that the person opens in the same browser,
//! receives the cookie. `SameSite` does not stop this, because ports of one host
//! are one site, and `HttpOnly` hides a cookie from scripts, not from servers.
//! `localStorage` belongs to one scheme, host and port, so that server does not
//! get the page key. With the cookie it can still read the static files, which
//! hold nothing private. `localStorage` rather than `sessionStorage`, because
//! the link opens once: a closed tab would otherwise cost a restart. A stored
//! page key is worthless once the process ends.
//!
//! **The link can be used by another first.** A browser that is started with
//! the link as an argument shows it in the process list, and a local user who is
//! faster than the person can use it. The person learns of it from the text of
//! their own attempt, which says that the link was already used.
//!
//! **A program that served the same scheme, host and port while the viewer was
//! down** can leave three things in the person's browser, each of which can get
//! the page key:
//!
//! - *Cached files.* A kept copy of `/open`, `/`, or any script `/` loads runs as
//!   the viewer's own. The answer to the link asks the browser to clear its cache
//!   for this address, and gives its own script a fresh address. That does not
//!   close this route. A kept `/open` that was served with a `No-Vary-Search`
//!   header can answer the link whatever its query: the viewer then never sees
//!   the request, so nothing is cleared, and the kept page can read the link key
//!   from its own address. A browser may also ignore the request to clear.
//! - *An open tab.* A page of that program that is still open has the viewer's
//!   scheme, host and port, and can read `localStorage`.
//! - *A service worker.* One that is still registered sees the answer to the
//!   link.
//!
//! Nothing here keeps out a program that can read the person's browser profile
//! or this process.

use crate::payload::BoundedJson;
use anyhow::{Result, anyhow};
use axum::{
    Router,
    extract::{Request, State},
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
};
use rand::{TryRngCore, rngs::OsRng};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};

const LINK_PATH: &str = "/open";
const LINK_SCRIPT_PATH: &str = "/open.js";
/// Answered by [`guard`] itself, as part of the answer to the link.
const LINK_SCRIPT: &str = include_str!("../web/open.js");
const PAGE_KEY_HEADER: &str = "x-hades-page-key";
const NO_COOKIE: &str = "Open the link that hades-viewer printed when it started.";
/// For the right key after its use, so that a person whose link another used
/// first is told so (g9 step 2).
const USED_LINK: &str =
    "This link was already used. If that was not you, stop hades-viewer and start it again.";
const STALE_TAB: &str = "This page was opened on another database. Reload it.";
/// The one API route a page calls before it knows the database's name.
const START_PATH: &str = "/api/start";

/// The reply to the link, with the page key in its `meta` element. A redirect
/// would lose a `SameSite=Strict` cookie when the link was followed from another
/// site's page, so the page moves on by its own script, which first stores the
/// key. The script is a file because the policy forbids an inline one, and there
/// is no refresh element, which would race it (g9 step 2).
fn opened_page(page_key: &str) -> String {
    // New in every answer, so that a copy of the script cached under another
    // query does not stand for it, unless that copy was served with a
    // `No-Vary-Search` header (g9 step 2). It is no secret and comes from none.
    let version = random_hex::<8>();
    format!(
        "<!DOCTYPE html>\n\
         <meta charset=\"utf-8\">\n\
         <meta name=\"hades-page-key\" content=\"{page_key}\">\n\
         <title>hades-viewer</title>\n\
         <p id=\"status\"></p>\n\
         <a href=\"/\">Continue to the viewer</a>\n\
         <script src=\"{LINK_SCRIPT_PATH}?v={version}\" defer></script>\n"
    )
}

/// What keeps the page's requests on loopback (g9 step 2). `index.html` holds an
/// inline style block and the layout library starts its worker from a blob:
/// those are the only two openings.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; \
                      img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; \
                      worker-src 'self' blob:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

/// The secrets and names one run of the viewer answers to. It has no `Debug`,
/// so that no secret can reach a log or an error text by way of it.
pub struct Access {
    hosts: Vec<String>,
    link_key: String,
    /// Whether the link key has had its one use.
    used: Mutex<bool>,
    link: String,
    cookie_name: String,
    cookie_value: String,
    page_key: String,
    database: String,
}

impl Access {
    /// Parses `IP:PORT` and refuses anything but loopback.
    pub fn loopback(bind: &str) -> Result<SocketAddr> {
        let refused = |address: &str| {
            anyhow!("hades-viewer binds loopback only, and {address} is not a loopback address")
        };
        match bind.parse::<SocketAddr>() {
            Ok(addr) if addr.ip().is_loopback() => Ok(addr),
            Ok(addr) => Err(refused(&addr.ip().to_string())),
            // An address without its port is a different mistake from a name.
            Err(_) if bind.parse::<IpAddr>().is_ok() => {
                Err(anyhow!("invalid bind address `{bind}` (want IP:PORT)"))
            }
            Err(_) => Err(refused(bind)),
        }
    }

    /// `addr` is the bound address, so port 0 is already resolved.
    pub fn new(addr: SocketAddr, database: String) -> Self {
        let key = secret();
        Self {
            hosts: allowed_hosts_for(&addr),
            link: format!("http://{addr}{LINK_PATH}?key={key}"),
            link_key: key,
            used: Mutex::new(false),
            // Browsers share cookies between the ports of one host, so the
            // name keeps two viewers from overwriting each other's.
            cookie_name: format!("hades_viewer_{}", addr.port()),
            cookie_value: secret(),
            page_key: secret(),
            database,
        }
    }

    /// `http://{addr}/open?key={64 hex}`. For stdout only.
    pub fn link(&self) -> String {
        self.link.clone()
    }

    /// Uses the link if the query holds its key and nothing has used it. The
    /// comparison and the burn happen under one lock, so two uses that arrive
    /// together cannot both pass.
    fn burn(&self, query: Option<&str>) -> Link {
        let Some(given) =
            query.and_then(|q| q.split('&').find_map(|pair| pair.strip_prefix("key=")))
        else {
            return Link::Refused;
        };
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        if !constant_time_eq(self.link_key.as_bytes(), given.as_bytes()) {
            Link::Refused
        } else if std::mem::replace(&mut *used, true) {
            Link::Used
        } else {
            Link::Opens
        }
    }

    /// Whether any cookie of our exact name has our value. A browser sends the
    /// cookies of every program on this host, so ours may stand among others, in
    /// several headers, next to bytes that are not text, or behind a namesake
    /// that another port set. Only the right value opens anything.
    fn has_cookie(&self, headers: &HeaderMap) -> bool {
        headers
            .get_all(header::COOKIE)
            .iter()
            .flat_map(|h| h.as_bytes().split(|b| *b == b';'))
            .any(|pair| {
                let pair = pair.trim_ascii();
                pair.iter().position(|b| *b == b'=').is_some_and(|at| {
                    pair[..at] == *self.cookie_name.as_bytes()
                        && constant_time_eq(&pair[at + 1..], self.cookie_value.as_bytes())
                })
            })
    }

    /// Whether the request names the page key, in exactly one header.
    fn has_page_key(&self, headers: &HeaderMap) -> bool {
        let mut values = headers.get_all(PAGE_KEY_HEADER).iter();
        matches!(
            (values.next(), values.next()),
            (Some(value), None)
                if constant_time_eq(value.as_bytes(), self.page_key.as_bytes())
        )
    }
}

/// What a request for the link gets.
enum Link {
    Opens,
    Used,
    Refused,
}

/// A secret of 32 bytes, as 64 lowercase hex characters.
fn secret() -> String {
    random_hex::<32>()
}

/// `N` bytes from the operating system, as lowercase hex.
fn random_hex<const N: usize>() -> String {
    let mut bytes = [0u8; N];
    // With no randomness there is no safe way to serve.
    OsRng
        .try_fill_bytes(&mut bytes)
        .expect("the operating system's random generator");
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compares two byte strings in time that does not depend on their content, for
/// equal lengths. Unequal lengths return at once, which tells nothing: the
/// secrets' length is fixed and public.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// The Host header values this server answers to: the literal bind address, plus
/// the loopback spellings when bound to loopback. A browser enforces same-origin
/// by name, so without this a hostname rebound to 127.0.0.1 would pass as the
/// viewer's own page.
fn allowed_hosts_for(addr: &SocketAddr) -> Vec<String> {
    let port = addr.port();
    let mut hosts = vec![addr.to_string(), format!("{}:{}", addr.ip(), port)];
    if addr.ip().is_loopback() {
        hosts.push(format!("localhost:{port}"));
        hosts.push(format!("127.0.0.1:{port}"));
        hosts.push(format!("[::1]:{port}"));
    }
    // A browser leaves the default port of `http` out of the header.
    if port == 80 {
        let bare: Vec<_> = hosts
            .iter()
            .filter_map(|host| host.strip_suffix(":80").map(str::to_owned))
            .collect();
        hosts.extend(bare);
    }
    hosts.sort();
    hosts.dedup();
    hosts
}

/// Wraps every route in `inner`, and adds `GET /open` and `GET /open.js`.
///
/// Both are answered here and not by a route, so no route or fallback of
/// `inner` can stand in their place. A route added to the returned router
/// afterwards would be outside every gate.
pub fn guard(inner: Router, access: Arc<Access>) -> Router {
    // The last layer added is the outermost one.
    inner
        .layer(middleware::from_fn_with_state(access.clone(), current_tab))
        .layer(middleware::from_fn(same_origin_write))
        .layer(middleware::from_fn_with_state(access.clone(), page_key))
        .layer(middleware::from_fn_with_state(
            access.clone(),
            link_and_cookie,
        ))
        .layer(middleware::from_fn_with_state(access, known_host))
        .layer(middleware::map_response(reply_headers))
}

fn refusal(status: StatusCode, error: &str) -> Response {
    (status, BoundedJson(serde_json::json!({ "error": error }))).into_response()
}

async fn reply_headers(mut response: Response) -> Response {
    let headers = response.headers_mut();
    for (name, value) in [
        (header::CACHE_CONTROL, "no-store"),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (header::CONTENT_SECURITY_POLICY, POLICY),
    ] {
        headers.insert(name, HeaderValue::from_static(value));
    }
    response
}

/// Refuses a request under any other name, which defeats DNS rebinding.
async fn known_host(State(access): State<Arc<Access>>, req: Request, next: Next) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or_default();
    if access.hosts.iter().any(|h| h == host) {
        return next.run(req).await;
    }
    tracing::warn!(%host, "rejected request with unrecognized Host header");
    refusal(StatusCode::MISDIRECTED_REQUEST, "unrecognized Host header")
}

/// One answer for every missing or wrong proof, so that it tells nothing. The
/// right link key after its use is the one case with its own text.
fn closed() -> Response {
    (StatusCode::UNAUTHORIZED, NO_COOKIE).into_response()
}

/// The link gives out both proofs once; everything else needs the cookie. No log
/// here names the query, the cookie or the page, which hold the secrets.
async fn link_and_cookie(State(access): State<Arc<Access>>, req: Request, next: Next) -> Response {
    if req.uri().path() == LINK_PATH {
        // GET alone: a HEAD must neither use up the key nor get the cookie.
        if req.method() != Method::GET {
            return closed();
        }
        match access.burn(req.uri().query()) {
            Link::Opens => {}
            Link::Used => return (StatusCode::UNAUTHORIZED, USED_LINK).into_response(),
            Link::Refused => return closed(),
        }
        tracing::info!("the one-time link was used");
        let cookie = format!(
            "{}={}; HttpOnly; SameSite=Strict; Path=/",
            access.cookie_name, access.cookie_value
        );
        // No `Secure`, as loopback HTTP has no TLS, and no end date: the value
        // dies with this process.
        let page = opened_page(&access.page_key);
        // What an earlier server on this port put in the cache must not run on
        // the pages that follow. The cache alone: clearing storage would take
        // what an open tab of the viewer holds.
        let headers = [
            (header::SET_COOKIE, cookie),
            (
                HeaderName::from_static("clear-site-data"),
                "\"cache\"".to_string(),
            ),
        ];
        return (headers, Html(page)).into_response();
    }
    if !access.has_cookie(req.headers()) {
        return closed();
    }
    if req.uri().path() == LINK_SCRIPT_PATH
        && (req.method() == Method::GET || req.method() == Method::HEAD)
    {
        let kind = [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")];
        return (kind, LINK_SCRIPT).into_response();
    }
    next.run(req).await
}

/// The API needs the page key too, on every method. The test is on the path as
/// written, which is what the routes match, so another spelling of `/api` finds
/// no route under it.
async fn page_key(State(access): State<Arc<Access>>, req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if (path == "/api" || path.starts_with("/api/")) && !access.has_page_key(req.headers()) {
        return closed();
    }
    next.run(req).await
}

/// Anything but a read has to come from the viewer's own page. A page of
/// another origin cannot set the custom header without a preflight, which is
/// itself refused here, and cannot forge `Origin`.
async fn same_origin_write(req: Request, next: Next) -> Response {
    if req.method() != Method::GET && req.method() != Method::HEAD {
        let headers = req.headers();
        let text = |name: HeaderName| headers.get(name).and_then(|v| v.to_str().ok());
        // `known_host` has already held this to the viewer's own names.
        let same = text(header::ORIGIN)
            .zip(text(header::HOST))
            .is_some_and(|(origin, host)| origin == format!("http://{host}"));
        let custom = headers.get("x-hades-workspace").is_some_and(|h| h == "1");
        let fetch = headers
            .get("sec-fetch-site")
            .is_none_or(|h| h == "same-origin");
        if !same || !custom || !fetch {
            return refusal(
                StatusCode::FORBIDDEN,
                "same-origin workspace write required",
            );
        }
    }
    next.run(req).await
}

/// A tab that was opened on another database must not mix the two.
async fn current_tab(State(access): State<Arc<Access>>, req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if path.starts_with("/api/") && path != START_PATH {
        let named = req
            .headers()
            .get("x-hades-database")
            .is_some_and(|v| v.as_bytes() == access.database.as_bytes());
        if !named {
            return refusal(StatusCode::CONFLICT, STALE_TAB);
        }
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::{Body, to_bytes},
        http::{Method, Request, StatusCode, header},
        routing::get,
    };
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tower::ServiceExt;

    const PORT: u16 = 8088;
    const HOST: &str = "127.0.0.1:8088";
    const DATABASE: &str = "fixture";
    const NO_COOKIE: &str = "Open the link that hades-viewer printed when it started.";

    struct Viewer {
        app: Router,
        /// Path and query of the printed link.
        open: String,
        key: String,
        /// How often the POST handler ran.
        writes: Arc<AtomicUsize>,
    }

    struct Reply {
        status: StatusCode,
        headers: axum::http::HeaderMap,
        body: String,
    }

    /// The inner router has a fallback and an `/open` route of its own, so that
    /// every test also proves the guard answers before both.
    fn viewer() -> Viewer {
        let writes = Arc::new(AtomicUsize::new(0));
        let counter = writes.clone();
        let inner = Router::new()
            .route("/", get(|| async { "page" }))
            .route("/open", get(|| async { "inner open" }))
            .route(
                "/api/x",
                get(|| async { "x" }).post(move || {
                    let counter = counter.clone();
                    async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        "written"
                    }
                }),
            )
            .route("/api/start", get(|| async { "start" }))
            .fallback(|| async { "inner fallback" });
        viewer_over(inner, writes)
    }

    /// The guard around `inner`, with what the printed link says.
    fn viewer_over(inner: Router, writes: Arc<AtomicUsize>) -> Viewer {
        let access = Access::new(SocketAddr::from(([127, 0, 0, 1], PORT)), DATABASE.into());
        let link = access.link();
        let open = link
            .strip_prefix(&format!("http://{HOST}"))
            .expect("the link names the bound address")
            .to_string();
        let key = open
            .strip_prefix("/open?key=")
            .expect("the link opens /open with a key")
            .to_string();
        Viewer {
            app: guard(inner, Arc::new(access)),
            open,
            key,
            writes,
        }
    }

    async fn send(app: &Router, method: Method, uri: &str, headers: &[(&str, &str)]) -> Reply {
        let mut request = Request::builder().method(method).uri(uri);
        if !headers.iter().any(|(n, _)| n.eq_ignore_ascii_case("host")) {
            request = request.header(header::HOST, HOST);
        }
        for (name, value) in headers {
            request = request.header(*name, value.as_bytes());
        }
        let response = app
            .clone()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let (parts, body) = response.into_parts();
        let body = to_bytes(body, 1 << 20).await.unwrap();
        Reply {
            status: parts.status,
            headers: parts.headers,
            body: String::from_utf8(body.to_vec()).unwrap(),
        }
    }

    async fn fetch(app: &Router, uri: &str, headers: &[(&str, &str)]) -> Reply {
        send(app, Method::GET, uri, headers).await
    }

    const PAGE_KEY: &str = "x-hades-page-key";

    /// The two proofs a page holds after it followed the link.
    struct Signed {
        /// The `name=value` pair a browser would send.
        pair: String,
        page_key: String,
    }

    impl Signed {
        fn cookie(&self) -> (&'static str, &str) {
            ("cookie", &self.pair)
        }

        fn key(&self) -> (&'static str, &str) {
            (PAGE_KEY, &self.page_key)
        }
    }

    /// The page key in the answer to the link, or nothing.
    fn page_key_in(body: &str) -> Option<&str> {
        let (_, rest) = body.split_once(r#"<meta name="hades-page-key" content=""#)?;
        rest.split_once('"').map(|(value, _)| value)
    }

    fn signed(reply: &Reply) -> Signed {
        let set = reply.headers[header::SET_COOKIE].to_str().unwrap();
        Signed {
            pair: set.split(';').next().unwrap().to_string(),
            page_key: page_key_in(&reply.body).unwrap_or_default().to_string(),
        }
    }

    const USED: &str =
        "This link was already used. If that was not you, stop hades-viewer and start it again.";

    /// The answer to the right link key after its one use.
    fn assert_used(reply: &Reply, what: &str) {
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{what}");
        assert_eq!(reply.body, USED, "{what}");
        assert!(reply.headers.get(header::SET_COOKIE).is_none(), "{what}");
        assert!(reply.headers.get("clear-site-data").is_none(), "{what}");
        assert_reply_headers(reply.status, &reply.headers);
    }

    /// The address of the script that the answer to the link loads.
    fn script_in(body: &str) -> &str {
        let (_, rest) = body.split_once(r#"<script src=""#).unwrap();
        rest.split_once('"').unwrap().0
    }

    #[tokio::test]
    async fn only_the_answer_to_the_link_clears_the_cache() {
        let viewer = viewer();
        let mut others = vec![
            fetch(&viewer.app, &viewer.open, &[("host", "evil.example")]).await,
            send(&viewer.app, Method::HEAD, &viewer.open, &[]).await,
            fetch(&viewer.app, "/open?key=wrong", &[]).await,
        ];
        let opened = fetch(&viewer.app, &viewer.open, &[]).await;
        let values: Vec<_> = opened.headers.get_all("clear-site-data").iter().collect();
        // The cache alone: "storage" would clear what other tabs hold.
        assert_eq!(values, [r#""cache""#]);
        let page = signed(&opened);
        let both = [page.cookie(), page.key(), ("x-hades-database", DATABASE)];
        let script = script_in(&opened.body).to_string();
        for path in [&viewer.open, "/", &script, "/open.js", "/api/x", "/none"] {
            others.push(fetch(&viewer.app, path, &both).await);
            others.push(fetch(&viewer.app, path, &[]).await);
        }
        others.push(send(&viewer.app, Method::POST, "/api/x", &both).await);
        for reply in &others {
            assert!(
                reply.headers.get("clear-site-data").is_none(),
                "{}",
                reply.status
            );
        }
    }

    /// A copy of the script that an earlier server on this port left in the
    /// cache must not be what the page with the key runs.
    #[tokio::test]
    async fn the_script_address_is_new_in_every_answer_to_a_link() {
        let mut addresses = Vec::new();
        for _ in 0..2 {
            let viewer = viewer();
            let opened = fetch(&viewer.app, &viewer.open, &[]).await;
            let page = signed(&opened);
            let address = script_in(&opened.body).to_string();
            let version = address
                .strip_prefix("/open.js?v=")
                .expect("the script has a query");
            assert_eq!(version.len(), 16);
            assert!(
                version
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            );
            let cookie = page.pair.split_once('=').unwrap().1;
            for secret in [viewer.key.as_str(), cookie, page.page_key.as_str()] {
                assert!(!secret.contains(version));
            }
            let script = fetch(&viewer.app, &address, &[page.cookie()]).await;
            assert_eq!(script.status, StatusCode::OK);
            assert_eq!(script.body, include_str!("../web/open.js"));
            assert_closed(&fetch(&viewer.app, &address, &[]).await, "no cookie");
            addresses.push(address);
        }
        assert_ne!(addresses[0], addresses[1]);
    }

    #[tokio::test]
    async fn a_used_link_says_so_and_only_for_the_right_key() {
        let viewer = viewer();
        let wrong = format!("/open?key={}", "0".repeat(64));
        // Before the use, nothing is called used.
        for uri in [wrong.as_str(), "/open"] {
            assert_closed(&fetch(&viewer.app, uri, &[]).await, uri);
        }
        let page = sign_in(&viewer).await;
        for headers in [&[][..], &[page.cookie(), page.key()]] {
            let again = fetch(&viewer.app, &viewer.open, headers).await;
            assert_used(&again, "right key");
        }
        let short = &viewer.open[..viewer.open.len() - 1];
        for uri in [wrong.as_str(), short, "/open?key=", "/open"] {
            assert_closed(&fetch(&viewer.app, uri, &[]).await, uri);
        }
        let post = send(&viewer.app, Method::POST, &viewer.open, &[]).await;
        assert_closed(&post, "POST");
        // The answer to a HEAD has no text to compare (g9 step 2).
        let head = send(&viewer.app, Method::HEAD, &viewer.open, &[]).await;
        assert_eq!(head.status, StatusCode::UNAUTHORIZED);
        assert!(head.headers.get(header::SET_COOKIE).is_none());
    }

    async fn sign_in(viewer: &Viewer) -> Signed {
        let reply = fetch(&viewer.app, &viewer.open, &[]).await;
        assert_eq!(reply.status, StatusCode::OK);
        signed(&reply)
    }

    fn assert_closed(reply: &Reply, what: &str) {
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{what}");
        assert_eq!(reply.body, NO_COOKIE, "{what}");
        assert!(reply.headers.get(header::SET_COOKIE).is_none(), "{what}");
    }

    /// The headers a write from the viewer's own page carries.
    fn write_headers() -> [(&'static str, &'static str); 3] {
        [
            ("origin", "http://127.0.0.1:8088"),
            ("x-hades-workspace", "1"),
            ("sec-fetch-site", "same-origin"),
        ]
    }

    #[tokio::test]
    async fn the_api_needs_the_page_key_beside_the_cookie() {
        let viewer = viewer();
        let page = sign_in(&viewer).await;
        let named = ("x-hades-database", DATABASE);
        for (method, path) in [
            (Method::GET, "/api/x"),
            (Method::HEAD, "/api/x"),
            (Method::GET, "/api/start"),
            (Method::GET, "/api/none"),
            (Method::GET, "/api"),
            (Method::GET, "/api/"),
            (Method::OPTIONS, "/api/x"),
            (Method::DELETE, "/api/x"),
        ] {
            let reply = send(&viewer.app, method.clone(), path, &[page.cookie(), named]).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{method} {path}");
        }
        // A write that passes every other gate.
        let write = [&[page.cookie(), named][..], &write_headers()].concat();
        let reply = send(&viewer.app, Method::POST, "/api/x", &write).await;
        assert_closed(&reply, "write");
        assert_eq!(viewer.writes.load(Ordering::SeqCst), 0);
        // Before the write gate and the stale tab, which would name their rules.
        let reply = send(&viewer.app, Method::POST, "/api/x", &[page.cookie()]).await;
        assert_closed(&reply, "bare write");
        let reply = fetch(&viewer.app, "/api/x", &[page.cookie()]).await;
        assert_closed(&reply, "stale read");
    }

    #[tokio::test]
    async fn a_wrong_or_repeated_page_key_is_refused() {
        let viewer = viewer();
        let page = sign_in(&viewer).await;
        let right = page.page_key.as_str();
        let short = &right[..right.len().saturating_sub(1)];
        let long = format!("{right}0");
        let upper = right.to_uppercase();
        let joined = format!("{right}, {right}");
        let zeros = "0".repeat(64);
        let base = [page.cookie(), ("x-hades-database", DATABASE)];
        let write = [&base[..], &write_headers()].concat();
        let mut cases: Vec<Vec<(&str, &str)>> = [&zeros, short, &long, &upper, &joined, ""]
            .into_iter()
            .map(|value| vec![(PAGE_KEY, value)])
            .collect();
        for pair in [(right, right), (right, &zeros[..]), (&zeros[..], right)] {
            cases.push(vec![(PAGE_KEY, pair.0), (PAGE_KEY, pair.1)]);
        }
        for case in &cases {
            let reply = fetch(&viewer.app, "/api/x", &[&base[..], case].concat()).await;
            assert_closed(&reply, &format!("read {case:?}"));
            let headers = [&write[..], case].concat();
            let reply = send(&viewer.app, Method::POST, "/api/x", &headers).await;
            assert_closed(&reply, &format!("write {case:?}"));
        }
        assert_eq!(viewer.writes.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn both_proofs_open_the_api_and_neither_alone() {
        let viewer = viewer();
        let page = sign_in(&viewer).await;
        let named = ("x-hades-database", DATABASE);
        let both = [page.cookie(), page.key(), named];
        assert_eq!(fetch(&viewer.app, "/api/x", &both).await.body, "x");
        let write = [&both[..], &write_headers()].concat();
        let reply = send(&viewer.app, Method::POST, "/api/x", &write).await;
        assert_eq!(reply.body, "written");
        assert_eq!(viewer.writes.load(Ordering::SeqCst), 1);
        let reply = fetch(&viewer.app, "/api/x", &[page.key(), named]).await;
        assert_closed(&reply, "no cookie");
    }

    /// Routes match the path as it is written, so another spelling of `/api`
    /// reaches no handler under it.
    #[tokio::test]
    async fn no_spelling_of_api_reaches_a_handler_without_the_page_key() {
        let viewer = viewer();
        let page = sign_in(&viewer).await;
        let headers = [page.cookie(), ("x-hades-database", DATABASE)];
        for path in [
            "//api/x",
            "/%61pi/x",
            "/ap%69/x",
            "/API/x",
            "/api%2Fx",
            "/%2Fapi/x",
            "/./api/x",
            "/x/../api/x",
            "/api;a/x",
        ] {
            let reply = fetch(&viewer.app, path, &headers).await;
            assert_eq!(reply.body, "inner fallback", "{path}");
        }
        // A request that names the whole address has the same path.
        let absolute = format!("http://{HOST}/api/x");
        let reply = fetch(&viewer.app, &absolute, &headers).await;
        assert_closed(&reply, "absolute form");
        for path in ["/api//x", "/api/./x", "/api/%78"] {
            let reply = fetch(&viewer.app, path, &headers).await;
            assert_closed(&reply, path);
        }
    }

    #[tokio::test]
    async fn the_page_key_leaves_only_in_the_answer_to_the_link() {
        let viewer = viewer();
        let opened = fetch(&viewer.app, &viewer.open, &[]).await;
        let page = signed(&opened);
        let secret = page.page_key.as_str();
        assert_eq!(secret.len(), 64);
        assert!(
            secret
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
        assert_eq!(opened.body.matches(secret).count(), 1);
        for (name, value) in &opened.headers {
            assert!(!value.to_str().unwrap().contains(secret), "{name}");
        }
        let both = [page.cookie(), page.key(), ("x-hades-database", DATABASE)];
        let mut later = Vec::new();
        for path in [
            "/",
            "/open.js",
            "/api/x",
            "/api/start",
            "/api/none",
            "/none",
        ] {
            later.push(fetch(&viewer.app, path, &both).await);
            later.push(fetch(&viewer.app, path, &[page.cookie()]).await);
            later.push(fetch(&viewer.app, path, &[]).await);
        }
        later.push(send(&viewer.app, Method::POST, "/api/x", &both).await);
        later.push(fetch(&viewer.app, "/", &[("host", "evil.example"), page.key()]).await);
        // The used link, with and without what it gave out.
        for headers in [&both[..], &[]] {
            let again = fetch(&viewer.app, &viewer.open, headers).await;
            assert_used(&again, "used link");
            later.push(again);
        }
        for reply in &later {
            assert!(!reply.body.contains(secret), "{}", reply.status);
            assert!(!reply.body.contains("hades-page-key\" content"));
            for (name, value) in &reply.headers {
                assert!(!value.to_str().unwrap().contains(secret), "{name}");
            }
        }
    }

    #[tokio::test]
    async fn the_link_script_needs_the_cookie_and_carries_the_headers() {
        let viewer = viewer();
        let closed = fetch(&viewer.app, "/open.js", &[]).await;
        assert_closed(&closed, "/open.js");
        assert_reply_headers(closed.status, &closed.headers);
        let page = sign_in(&viewer).await;
        let script = fetch(&viewer.app, "/open.js", &[page.cookie()]).await;
        assert_eq!(script.status, StatusCode::OK);
        assert_reply_headers(script.status, &script.headers);
        assert_eq!(
            script.headers[header::CONTENT_TYPE],
            "text/javascript; charset=utf-8"
        );
        assert_eq!(script.body, include_str!("../web/open.js"));
    }

    #[test]
    fn only_a_loopback_bind_is_accepted() {
        for bind in ["127.0.0.1:0", "[::1]:0"] {
            assert!(Access::loopback(bind).is_ok(), "{bind}");
        }
        for (bind, address) in [
            ("0.0.0.0:1", "0.0.0.0"),
            ("[::]:1", "::"),
            ("10.0.0.1:1", "10.0.0.1"),
            ("[fd00::1]:1", "fd00::1"),
            ("localhost:1", "localhost:1"),
        ] {
            let error = Access::loopback(bind).unwrap_err().to_string();
            assert_eq!(
                error,
                format!(
                    "hades-viewer binds loopback only, and {address} is not a loopback address"
                )
            );
        }
    }

    #[tokio::test]
    async fn without_the_cookie_every_path_is_401() {
        let viewer = viewer();
        for path in ["/", "/viewer.js", "/api/x", "/api/start", "/none"] {
            let reply = fetch(&viewer.app, path, &[]).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{path}");
            assert_eq!(reply.body, NO_COOKIE, "{path}");
        }
        // A method that no route takes must not answer 405 past the cookie.
        for (method, path) in [(Method::POST, "/"), (Method::OPTIONS, "/api/x")] {
            let reply = send(&viewer.app, method, path, &[]).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{path}");
        }
        let wrong = format!("hades_viewer_{PORT}={}", "0".repeat(64));
        let reply = fetch(&viewer.app, "/", &[("cookie", &wrong)]).await;
        assert_eq!(
            (reply.status, reply.body.as_str()),
            (StatusCode::UNAUTHORIZED, NO_COOKIE)
        );
    }

    #[tokio::test]
    async fn the_link_works_once() {
        let viewer = viewer();
        let first = fetch(&viewer.app, &viewer.open, &[]).await;
        assert_eq!(first.status, StatusCode::OK);
        let cookies: Vec<_> = first.headers.get_all(header::SET_COOKIE).iter().collect();
        assert_eq!(cookies.len(), 1);
        let set = cookies[0].to_str().unwrap();
        let mut parts = set.split("; ");
        let pair = parts.next().unwrap();
        assert_eq!(
            parts.collect::<Vec<_>>(),
            ["HttpOnly", "SameSite=Strict", "Path=/"]
        );
        let (name, value) = pair.split_once('=').unwrap();
        assert_eq!(name, format!("hades_viewer_{PORT}"));
        assert_eq!(value.len(), 64);
        assert!(
            value
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
        assert_eq!(viewer.key.len(), 64);
        // It moves on by a script of its own, not an inline one, which the
        // policy would not run.
        assert!(!first.body.contains("http-equiv"));
        assert!(first.body.contains(r#"<script src="/open.js?v="#));
        assert!(first.body.contains(r#"" defer></script>"#));
        assert_eq!(first.body.matches("<script").count(), 1);
        assert!(first.body.contains(r#"<p id="status">"#));
        assert!(first.body.contains(r#"<a href="/">"#));

        let page = fetch(&viewer.app, "/", &[("cookie", pair)]).await;
        assert_eq!((page.status, page.body.as_str()), (StatusCode::OK, "page"));

        for cookie in [None, Some(pair)] {
            let headers: Vec<_> = cookie.map(|c| ("cookie", c)).into_iter().collect();
            let again = fetch(&viewer.app, &viewer.open, &headers).await;
            assert_used(&again, "second use");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn two_uses_at_once_give_one_cookie() {
        // Repeated, because one pass can miss a race.
        for _ in 0..50 {
            let viewer = viewer();
            let start = Arc::new(tokio::sync::Barrier::new(16));
            let calls: Vec<_> = (0..16)
                .map(|_| {
                    let (app, open, start) =
                        (viewer.app.clone(), viewer.open.clone(), start.clone());
                    tokio::spawn(async move {
                        start.wait().await;
                        fetch(&app, &open, &[]).await
                    })
                })
                .collect();
            let mut opened = 0;
            for call in calls {
                let reply = call.await.unwrap();
                if reply.status == StatusCode::OK {
                    assert!(reply.headers.contains_key(header::SET_COOKIE));
                    opened += 1;
                } else {
                    assert_used(&reply, "lost the race");
                }
            }
            assert_eq!(opened, 1);
        }
    }

    #[tokio::test]
    async fn a_wrong_key_does_not_burn_the_link() {
        let viewer = viewer();
        let mut near = viewer.key.clone();
        let last = if near.pop() == Some('0') { '1' } else { '0' };
        near.push(last);
        for uri in [
            format!("/open?key={near}"),
            format!("/open?key={}", &viewer.key[..63]),
            format!("/open?key={}0", viewer.key),
            format!("/open?kee={}", viewer.key),
            "/open?key=".to_string(),
            "/open".to_string(),
        ] {
            let reply = fetch(&viewer.app, &uri, &[]).await;
            assert_closed(&reply, &uri);
        }
        sign_in(&viewer).await;
    }

    #[tokio::test]
    async fn a_head_request_does_not_use_the_link() {
        let viewer = viewer();
        let head = send(&viewer.app, Method::HEAD, &viewer.open, &[]).await;
        assert_eq!(head.status, StatusCode::UNAUTHORIZED);
        assert!(head.headers.get(header::SET_COOKIE).is_none());
        sign_in(&viewer).await;
    }

    #[tokio::test]
    async fn the_three_secrets_are_three_values_and_none_serves_as_another() {
        let viewer = viewer();
        // Neither later secret opens the link, and the link stays unused.
        let early = fetch(&viewer.app, "/open?key=", &[]).await;
        assert_closed(&early, "empty key");
        let page = sign_in(&viewer).await;
        let cookie = page.pair.split_once('=').unwrap().1;
        let values = [viewer.key.as_str(), cookie, page.page_key.as_str()];
        assert!(values[0] != values[1] && values[1] != values[2] && values[0] != values[2]);
        assert!(!viewer.open.contains(cookie));
        let named = ("x-hades-database", DATABASE);
        for (index, value) in values.iter().enumerate() {
            let posing = format!("hades_viewer_{PORT}={value}");
            let reply = fetch(&viewer.app, "/", &[("cookie", &posing)]).await;
            let expected = if index == 1 { 200 } else { 401 };
            assert_eq!(reply.status.as_u16(), expected, "as the cookie: {index}");
            let headers = [page.cookie(), (PAGE_KEY, *value), named];
            let reply = fetch(&viewer.app, "/api/x", &headers).await;
            let expected = if index == 2 { 200 } else { 401 };
            assert_eq!(reply.status.as_u16(), expected, "as the page key: {index}");
        }
        let fresh = self::viewer();
        for value in [cookie, page.page_key.as_str()] {
            let reply = fetch(&fresh.app, &format!("/open?key={value}"), &[]).await;
            assert_closed(&reply, "as the link key");
        }
        sign_in(&fresh).await;
    }

    #[tokio::test]
    async fn the_cookie_is_found_by_its_exact_name() {
        let viewer = viewer();
        let pair = sign_in(&viewer).await.pair;
        let (name, value) = pair.split_once('=').unwrap();
        let wrong = format!("{name}={}", "0".repeat(64));

        let among = format!("theme=dark; {pair}; other=1");
        let after_wrong = format!("{wrong}; {pair}");
        let before_wrong = format!("{pair}; {wrong}");
        // Another program on this host may set a cookie that is not ASCII.
        let beside_bytes = format!("note=caf\u{e9}; {pair}");
        for cookie in [&among, &after_wrong, &before_wrong, &beside_bytes] {
            let reply = fetch(&viewer.app, "/", &[("cookie", cookie)]).await;
            assert_eq!(reply.status, StatusCode::OK, "{cookie}");
        }
        let second = fetch(&viewer.app, "/", &[("cookie", "a=b"), ("cookie", &pair)]).await;
        assert_eq!(second.status, StatusCode::OK);

        for cookie in [
            format!("x{pair}"),
            format!("{name}0={value}"),
            format!("hades_viewer_{}={value}", PORT + 1),
            format!("hades_viewer={value}"),
            format!("{}={value}", name.to_uppercase()),
            format!("other={pair}"),
            format!("{pair}0"),
            format!("{name}={}", &value[..63]),
            format!("{name}=\"{value}\""),
            format!("{name}={value},x=1"),
            value.to_string(),
            format!("{wrong}; {wrong}"),
        ] {
            let reply = fetch(&viewer.app, "/", &[("cookie", &cookie)]).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{cookie}");
        }
    }

    /// A browser leaves the default port of `http` out of the Host header.
    #[test]
    fn a_host_without_a_port_is_known_only_on_port_80() {
        for (bind, bare) in [
            ("127.0.0.1:80", true),
            ("[::1]:80", true),
            ("127.0.0.1:8080", false),
            ("127.0.0.1:8088", false),
            ("[::1]:8088", false),
        ] {
            let addr: SocketAddr = bind.parse().unwrap();
            let hosts = allowed_hosts_for(&addr);
            for name in ["127.0.0.1", "localhost", "[::1]"] {
                assert_eq!(hosts.iter().any(|h| h == name), bare, "{name} on {bind}");
                let full = format!("{name}:{}", addr.port());
                assert!(hosts.contains(&full), "{full} on {bind}");
            }
        }
    }

    #[tokio::test]
    async fn another_host_name_is_refused_before_the_link() {
        let viewer = viewer();
        for host in [
            "evil.example",
            "evil.example:8088",
            "127.0.0.1:8089",
            "127.0.0.1",
            "",
        ] {
            let reply = fetch(&viewer.app, &viewer.open, &[("host", host)]).await;
            assert_eq!(reply.status, StatusCode::MISDIRECTED_REQUEST, "{host}");
            assert!(reply.headers.get(header::SET_COOKIE).is_none());
        }
        let pair = sign_in(&viewer).await.pair;
        let reply = fetch(
            &viewer.app,
            "/",
            &[("host", "evil.example"), ("cookie", &pair)],
        )
        .await;
        assert_eq!(reply.status, StatusCode::MISDIRECTED_REQUEST);
        for host in ["localhost:8088", "[::1]:8088"] {
            let reply = fetch(&viewer.app, "/", &[("host", host), ("cookie", &pair)]).await;
            assert_eq!(reply.status, StatusCode::OK, "{host}");
        }
    }

    #[tokio::test]
    async fn a_write_from_another_site_is_refused() {
        let viewer = viewer();
        let page = sign_in(&viewer).await;
        let base = [page.cookie(), page.key(), ("x-hades-database", DATABASE)];
        let origin = format!("http://{HOST}");
        let good = [
            ("origin", origin.as_str()),
            ("x-hades-workspace", "1"),
            ("sec-fetch-site", "same-origin"),
        ];
        let bad: [&[(&str, &str)]; 3] = [
            &[
                ("", ""),
                ("http://evil.example", ""),
                ("http://127.0.0.1:8089", ""),
                ("http://localhost:8088", ""),
                ("https://127.0.0.1:8088", ""),
                ("null", ""),
            ],
            &[("", ""), ("0", ""), ("true", "")],
            &[("cross-site", ""), ("same-site", ""), ("none", "")],
        ];
        for (which, values) in bad.iter().enumerate() {
            for (value, _) in values.iter() {
                let mut headers = base.to_vec();
                for (index, header) in good.iter().enumerate() {
                    if index != which {
                        headers.push(*header);
                    } else if !value.is_empty() {
                        headers.push((header.0, value));
                    }
                }
                // An absent sec-fetch-site is allowed, and is checked below.
                if which == 2 && value.is_empty() {
                    continue;
                }
                let reply = send(&viewer.app, Method::POST, "/api/x", &headers).await;
                assert_eq!(reply.status, StatusCode::FORBIDDEN, "{which} {value:?}");
            }
        }
        for method in [Method::PUT, Method::DELETE, Method::PATCH, Method::OPTIONS] {
            let reply = send(&viewer.app, method.clone(), "/api/x", &base).await;
            assert_eq!(reply.status, StatusCode::FORBIDDEN, "{method}");
        }
        assert_eq!(viewer.writes.load(Ordering::SeqCst), 0);

        for headers in [&good[..], &good[..2]] {
            let headers = [&base[..], headers].concat();
            let reply = send(&viewer.app, Method::POST, "/api/x", &headers).await;
            assert_eq!(
                (reply.status, reply.body.as_str()),
                (StatusCode::OK, "written")
            );
        }
        assert_eq!(viewer.writes.load(Ordering::SeqCst), 2);
        // Reading needs none of the three.
        for method in [Method::GET, Method::HEAD] {
            let reply = send(&viewer.app, method, "/api/x", &base).await;
            assert_eq!(reply.status, StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn a_stale_database_name_is_409() {
        let viewer = viewer();
        let page = sign_in(&viewer).await;
        let (cookie, key) = (page.cookie(), page.key());
        for headers in [
            vec![cookie, key],
            vec![cookie, key, ("x-hades-database", "other")],
            vec![cookie, key, ("x-hades-database", "")],
        ] {
            for path in ["/api/x", "/api/none", "/api/start/x"] {
                let reply = fetch(&viewer.app, path, &headers).await;
                assert_eq!(reply.status, StatusCode::CONFLICT, "{path}");
                assert!(
                    reply
                        .body
                        .contains("This page was opened on another database. Reload it.")
                );
            }
        }
        let named = [cookie, key, ("x-hades-database", DATABASE)];
        assert_eq!(fetch(&viewer.app, "/api/x", &named).await.body, "x");
        assert_eq!(
            fetch(&viewer.app, "/api/start", &[cookie, key]).await.body,
            "start"
        );
        assert_eq!(fetch(&viewer.app, "/", &[cookie]).await.body, "page");
    }

    /// Every reply has each of these once, whatever its status.
    fn assert_reply_headers(status: StatusCode, headers: &axum::http::HeaderMap) {
        const EXPECTED: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; worker-src 'self' blob:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";
        for (name, value) in [
            ("cache-control", "no-store"),
            ("x-content-type-options", "nosniff"),
            ("referrer-policy", "no-referrer"),
            ("content-security-policy", EXPECTED),
        ] {
            let got: Vec<_> = headers.get_all(name).iter().collect();
            assert_eq!(got, [value], "{status} {name}");
        }
    }

    /// The test router above has its own fallback. A router without one gets
    /// axum's own 404 and 405, which the gates and the headers must cover too.
    #[tokio::test]
    async fn the_gates_cover_a_router_with_no_fallback() {
        let inner = Router::new().route("/", get(|| async { "page" }));
        let viewer = viewer_over(inner, Arc::default());

        for (method, path) in [(Method::GET, "/none"), (Method::POST, "/")] {
            let reply = send(&viewer.app, method, path, &[]).await;
            assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{path}");
            assert_reply_headers(reply.status, &reply.headers);
        }

        let page = sign_in(&viewer).await;
        let cookie = page.cookie();
        let unknown = fetch(&viewer.app, "/none", &[cookie]).await;
        assert_eq!(unknown.status, StatusCode::NOT_FOUND);
        assert_reply_headers(unknown.status, &unknown.headers);

        let origin = format!("http://{HOST}");
        let write = [
            cookie,
            ("origin", origin.as_str()),
            ("x-hades-workspace", "1"),
        ];
        let refused = send(&viewer.app, Method::POST, "/", &write).await;
        assert_eq!(refused.status, StatusCode::METHOD_NOT_ALLOWED);
        assert_reply_headers(refused.status, &refused.headers);
    }

    #[tokio::test]
    async fn every_reply_carries_the_policy() {
        let viewer = viewer();
        let opened = fetch(&viewer.app, &viewer.open, &[]).await;
        let page = signed(&opened);
        let (cookie, key) = (page.cookie(), page.key());
        let replies = [
            (StatusCode::OK, opened.headers.clone()),
            {
                let reply = fetch(&viewer.app, "/", &[cookie]).await;
                (reply.status, reply.headers)
            },
            {
                let reply = fetch(&viewer.app, "/", &[]).await;
                (reply.status, reply.headers)
            },
            {
                let reply = send(&viewer.app, Method::POST, "/api/x", &[cookie, key]).await;
                (reply.status, reply.headers)
            },
            {
                let reply = fetch(&viewer.app, "/api/x", &[cookie, key]).await;
                (reply.status, reply.headers)
            },
            {
                let reply = fetch(&viewer.app, "/", &[("host", "evil.example")]).await;
                (reply.status, reply.headers)
            },
        ];
        assert_eq!(
            replies.iter().map(|r| r.0.as_u16()).collect::<Vec<_>>(),
            [200, 200, 401, 403, 409, 421]
        );
        for (status, headers) in &replies {
            assert_reply_headers(*status, headers);
        }
    }

    /// Log output written while `f` runs on this thread. One global subscriber
    /// with a thread-local buffer, as in `hades-extractor/tests/scanned.rs`: a
    /// scoped subscriber can miss a callsite that another thread met first.
    fn logs_of(f: impl FnOnce()) -> String {
        use std::cell::RefCell;

        thread_local! {
            static LOGS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        struct ThreadBuf;
        impl std::io::Write for ThreadBuf {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                LOGS.with(|l| l.borrow_mut().extend_from_slice(b));
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_writer(|| ThreadBuf)
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .expect("no other global subscriber in this test binary");

        f();
        LOGS.with(|l| String::from_utf8(std::mem::take(&mut *l.borrow_mut())).unwrap())
    }

    #[test]
    fn the_link_and_the_cookie_reach_no_log() {
        let mut secrets = Vec::new();
        let mut replies = Vec::new();
        let logs = logs_of(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            runtime.block_on(async {
                let viewer = viewer();
                replies.push(fetch(&viewer.app, &viewer.open, &[("host", "evil.example")]).await);
                replies.push(send(&viewer.app, Method::HEAD, &viewer.open, &[]).await);
                replies.push(fetch(&viewer.app, &viewer.open, &[]).await);
                let page = signed(&replies[2]);
                secrets.push(viewer.key.clone());
                secrets.push(page.pair.split_once('=').unwrap().1.to_string());
                secrets.push(page.page_key.clone());
                let (cookie, key) = (page.cookie(), page.key());
                let named = ("x-hades-database", DATABASE);
                replies.push(fetch(&viewer.app, "/api/x", &[cookie, key, named]).await);
                replies.push(fetch(&viewer.app, "/api/x", &[cookie, key]).await);
                let wrong = (PAGE_KEY, "wrong");
                replies.push(fetch(&viewer.app, "/api/x", &[cookie, wrong]).await);
                replies.push(fetch(&viewer.app, "/open.js", &[cookie]).await);
                replies.push(fetch(&viewer.app, &viewer.open, &[cookie]).await);
                replies.push(fetch(&viewer.app, "/", &[]).await);
                replies.push(fetch(&viewer.app, "/", &[cookie]).await);
                replies.push(send(&viewer.app, Method::POST, "/api/x", &[cookie]).await);
                replies.push(fetch(&viewer.app, "/api/x", &[cookie]).await);
                replies.push(fetch(&viewer.app, "/", &[("host", "evil.example"), cookie]).await);
            });
        });
        // An empty capture would prove nothing.
        assert!(logs.contains("the one-time link was used"), "{logs}");
        assert_eq!(secrets.len(), 3);
        for secret in &secrets {
            assert_eq!(secret.len(), 64);
            assert!(!logs.contains(secret.as_str()));
            for (index, reply) in replies.iter().enumerate() {
                // The page key is in the body of the answer to the link.
                if index != 2 || secret != &secrets[2] {
                    assert!(!reply.body.contains(secret.as_str()), "reply {index}");
                }
                for (name, value) in &reply.headers {
                    // The one header the cookie's value may leave the server in.
                    if index == 2 && name == header::SET_COOKIE && secret == &secrets[1] {
                        continue;
                    }
                    assert!(
                        !value.to_str().unwrap().contains(secret.as_str()),
                        "reply {index} {name}"
                    );
                }
            }
        }
    }
}

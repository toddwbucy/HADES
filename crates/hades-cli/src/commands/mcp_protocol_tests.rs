//! Protocol tests for the stateless MCP endpoint (s10, spec section 4).
//!
//! They drive the real axum router with raw HTTP so status codes and headers
//! are asserted exactly, and every tool call lands on a fake [`Dispatcher`]
//! that records what it was handed. No ArangoDB, embedder or network.

use super::*;
use crate::commands::mcp_accounts::AccountSet;
use crate::commands::mcp_client_certs::ClientCertPolicy;
use crate::commands::mcp_clients::{ClientSet, ClientTier};
use crate::commands::mcp_tls::testing::{
    ClientCert, Holds, Pair, Reply, client_cert, client_config, pair, roots, send_on, tls_connect,
};
use crate::commands::mcp_tls::{HANDSHAKE_TIMEOUT, TlsListener, load_tls};
use axum::body::Body;
use axum::http::{HeaderMap, Request as HttpRequest, Version};
use hades_core::dispatch::DaemonResponse;
use hades_core::service::ProvisioningLimits;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;
use tower::ServiceExt;

/// One recorded dispatch: the database target, the policy `run` passed, and the
/// daemon frame decoded from the payload bytes.
type Call = (DbTarget, ConnectionPolicy, Value);

/// Records every dispatch and answers with a reply fixed per test.
struct FakeDispatcher {
    calls: Mutex<Vec<Call>>,
    reply: Result<DaemonResponse, String>,
    /// In hold mode every dispatch takes one permit from here before it
    /// replies, so the test decides when each call ends. It starts empty.
    hold: Option<Arc<Semaphore>>,
    /// Dispatches that ran to their reply, counted inside the dispatch future
    /// itself, so a dispatch that was dropped part way never counts.
    completed: Arc<AtomicUsize>,
}

impl FakeDispatcher {
    fn new(reply: Result<DaemonResponse, String>, hold: Option<Arc<Semaphore>>) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(Vec::new()),
            reply,
            hold,
            completed: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn replying(reply: DaemonResponse) -> Arc<Self> {
        Self::new(Ok(reply), None)
    }

    fn refusing(message: &str) -> Arc<Self> {
        Self::new(Err(message.to_string()), None)
    }

    /// A fake whose dispatches wait until the returned semaphore gets a permit
    /// for each of them.
    fn holding() -> (Arc<Self>, Arc<Semaphore>) {
        let release = Arc::new(Semaphore::new(0));
        let fake = Self::new(
            Ok(DaemonResponse::ok(json!({"held": true}))),
            Some(release.clone()),
        );
        (fake, release)
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    fn completed(&self) -> usize {
        self.completed.load(Ordering::SeqCst)
    }
}

impl Dispatcher for FakeDispatcher {
    fn dispatch(
        &self,
        target: DbTarget,
        policy: ConnectionPolicy,
        payload: Vec<u8>,
    ) -> futures::future::BoxFuture<'static, Result<DaemonResponse, DispatchError>> {
        let frame: Value = serde_json::from_slice(&payload).expect("payload is a JSON frame");
        self.calls.lock().unwrap().push((target, policy, frame));
        let reply = self.reply.clone().map_err(DispatchError::Refused);
        let hold = self.hold.clone();
        let completed = self.completed.clone();
        Box::pin(async move {
            if let Some(release) = hold {
                release
                    .acquire()
                    .await
                    .expect("release is never closed")
                    .forget();
            }
            completed.fetch_add(1, Ordering::SeqCst);
            reply
        })
    }
}

const SUPPORTED: [&str; 4] = ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"];

fn router(fake: Arc<FakeDispatcher>) -> Router {
    router_with(
        fake,
        DispatchGate::new(DISPATCH_PERMITS),
        ConnectionPolicy::agent_only(),
    )
}

/// The full router over `fake`, with the test's own gate and startup policy.
fn router_with(fake: Arc<FakeDispatcher>, gate: DispatchGate, policy: ConnectionPolicy) -> Router {
    build_router_with(
        fake,
        gate,
        Arc::new(ClientPolicies::single("tok", policy)),
        vec!["127.0.0.1".to_string(), "localhost".to_string()],
        Vec::new(),
        CancellationToken::new(),
    )
}

/// `policy` as the one client `ClientPolicies::single` names dispatches it.
fn as_test_client(mut policy: ConnectionPolicy) -> ConnectionPolicy {
    policy.caller = Some("test".into());
    policy
}

/// A startup policy unlike the default in every field a transport sets, so a
/// test that records it cannot pass by matching `agent_only()` by accident.
fn provisioned_policy() -> ConnectionPolicy {
    let mut policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
        database_prefixes: vec!["agent_".into()],
        ingest_roots: vec![PathBuf::from("/srv/hades-ingest")],
    });
    policy.guided_reading = true;
    policy
}

/// The `_meta` a 2026-07-28 request carries; the spike found `protocolVersion`
/// and `clientCapabilities` required and `clientInfo` optional.
fn meta(version: &str, client: &str) -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": {"name": client, "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {},
    })
}

fn modern_body(id: u64, method: &str, mut params: Value, meta: Value) -> Value {
    params["_meta"] = meta;
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// Headers a modern request repeats from its body: the version, the method,
/// and for `tools/call` the tool name.
fn modern_headers(version: &str, method: &str, name: Option<&str>) -> Vec<(String, String)> {
    let mut headers = vec![
        ("mcp-protocol-version".to_string(), version.to_string()),
        ("mcp-method".to_string(), method.to_string()),
    ];
    if let Some(name) = name {
        headers.push(("mcp-name".to_string(), name.to_string()));
    }
    headers
}

/// POST one JSON-RPC message to `/mcp` with the bearer, a loopback Host and
/// both Accept types. The body is parsed as plain JSON only, never as SSE, so
/// a regression to event streams fails here rather than passing silently.
async fn post(
    router: &Router,
    body: &Value,
    extra_headers: &[(String, String)],
) -> (StatusCode, HeaderMap, Value) {
    post_as(router, "Bearer tok", body, extra_headers).await
}

/// [`post`] with the given `Authorization` header value.
async fn post_as(
    router: &Router,
    authorization: &str,
    body: &Value,
    extra_headers: &[(String, String)],
) -> (StatusCode, HeaderMap, Value) {
    let (status, headers, bytes) =
        post_bytes(router, authorization, None, body, extra_headers).await;
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&bytes)))
    };
    (status, headers, value)
}

/// The same request on a connection that proved `certificate`, or that
/// presented none, as `serve_on` attaches that to every request (g9).
async fn post_with(
    router: &Router,
    authorization: &str,
    certificate: Option<CertFingerprint>,
    body: &Value,
    extra_headers: &[(String, String)],
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let fact = Some(PeerCertificate(certificate));
    post_bytes(router, authorization, fact, body, extra_headers).await
}

/// The request behind [`post_as`] and [`post_with`], with the reply's body as
/// it came. With no `fact` the request says nothing about its connection.
async fn post_bytes(
    router: &Router,
    authorization: &str,
    fact: Option<PeerCertificate>,
    body: &Value,
    extra_headers: &[(String, String)],
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut request = HttpRequest::builder()
        .method("POST")
        .uri("/mcp")
        .header("authorization", authorization)
        .header("host", "127.0.0.1")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    for (name, value) in extra_headers {
        request = request.header(name.as_str(), value.as_str());
    }
    let mut request = request.body(Body::from(body.to_string())).unwrap();
    if let Some(fact) = fact {
        request.extensions_mut().insert(ConnectInfo(fact));
    }
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    (status, headers, bytes.to_vec())
}

/// A modern `tools/call` with every header and `_meta` field in agreement.
async fn call_tool(router: &Router, id: u64, name: &str, arguments: Value) -> Value {
    call_tool_as(router, "Bearer tok", id, name, arguments).await
}

/// [`call_tool`] with the given `Authorization` header value.
async fn call_tool_as(
    router: &Router,
    authorization: &str,
    id: u64,
    name: &str,
    arguments: Value,
) -> Value {
    let body = modern_body(
        id,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
        meta("2026-07-28", "t"),
    );
    let (status, headers, value) = post_as(
        router,
        authorization,
        &body,
        &modern_headers("2026-07-28", "tools/call", Some(name)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_json_content_type(&headers);
    value
}

fn assert_json_content_type(headers: &HeaderMap) {
    let content_type = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.starts_with("application/json"),
        "expected application/json, got {content_type:?}"
    );
}

/// The HADES envelope a tool result carries as its single text block.
fn envelope(result: &Value) -> Value {
    let text = result["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("no text content: {result}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

/// Every JSON path in `value` whose leaf is the string `needle`.
fn paths_to(value: &Value, needle: &str, prefix: &str, out: &mut Vec<String>) {
    match value {
        Value::String(s) if s == needle => out.push(prefix.to_string()),
        Value::Object(map) => {
            for (key, child) in map {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                paths_to(child, needle, &path, out);
            }
        }
        Value::Array(items) => {
            for (i, child) in items.iter().enumerate() {
                paths_to(child, needle, &format!("{prefix}[{i}]"), out);
            }
        }
        _ => {}
    }
}

fn ok_fake() -> Arc<FakeDispatcher> {
    FakeDispatcher::replying(DaemonResponse::ok(json!({"collections": []})))
}

#[tokio::test]
async fn discover_lists_all_versions_and_instructions() {
    let router = router(ok_fake());
    let body = modern_body(1, "server/discover", json!({}), meta("2026-07-28", "t"));
    let (status, headers, value) = post(
        &router,
        &body,
        &modern_headers("2026-07-28", "server/discover", None),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert!(headers.get("mcp-session-id").is_none());
    let result = &value["result"];
    let versions: Vec<&str> = result["supportedVersions"]
        .as_array()
        .unwrap_or_else(|| panic!("no supportedVersions: {value}"))
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for version in SUPPORTED {
        assert!(
            versions.contains(&version),
            "{version} missing: {versions:?}"
        );
    }
    assert!(result["capabilities"]["tools"].is_object(), "{value}");
    assert!(
        result["instructions"]
            .as_str()
            .unwrap_or_default()
            .starts_with("HADES knowledge-graph tools."),
        "{value}"
    );
}

/// Every description string under `value`: tool descriptions and the
/// `description` of every input-schema property.
fn descriptions(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                match (key.as_str(), inner) {
                    ("description", Value::String(text)) => out.push(text.clone()),
                    _ => descriptions(inner, out),
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| descriptions(item, out)),
        _ => {}
    }
}

/// Phrases that direct an agent's behaviour instead of describing what the
/// catalog holds. The MCP surface is a card catalog over the library: it says
/// what is held, how to retrieve it, what it costs and what is refused, and
/// leaves the research to whoever is reading it (s27).
const DIRECTIVE_PHRASES: &[&str] = &[
    "you ",
    "you.",
    "your",
    "yourself",
    "call this first",
    "start here",
    "start with `",
    "ask only",
    "rather than waiting",
    "rather than retrying",
    "before guessing",
    "read session state first",
    "poll explicitly",
    "reuse the exact",
    "use the ",
    "use `",
    "seed it with",
    "include ",
    "use create_database",
    "include standing",
    "there was no way",
    "should ",
    "must not ",
];

fn directive_phrases(text: &str) -> Vec<&'static str> {
    let lower = text.to_lowercase();
    DIRECTIVE_PHRASES
        .iter()
        .copied()
        .filter(|phrase| lower.contains(phrase))
        .collect()
}

#[tokio::test]
async fn every_agent_facing_text_reads_as_a_catalog_not_directions() {
    let router = router(ok_fake());
    let mut texts = Vec::new();
    for (id, method) in [(40, "server/discover"), (41, "tools/list")] {
        let body = modern_body(id, method, json!({}), meta("2026-07-28", "t"));
        let (status, _, value) =
            post(&router, &body, &modern_headers("2026-07-28", method, None)).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        if let Some(instructions) = value["result"]["instructions"].as_str() {
            texts.push(instructions.to_string());
        }
        descriptions(&value["result"]["tools"], &mut texts);
    }
    // 281 today. Of the workspace and the home map tools, the one with the fewest
    // texts has three, so this fails when the texts of any of them are not
    // collected (g8).
    assert!(texts.len() > 278, "found only {} texts", texts.len());
    let offending: Vec<String> = texts
        .iter()
        .filter_map(|text| {
            let found = directive_phrases(text);
            (!found.is_empty()).then(|| format!("{found:?} in: {text}"))
        })
        .collect();
    assert!(
        offending.is_empty(),
        "{} directive texts:\n{}",
        offending.len(),
        offending.join("\n\n")
    );
}

#[tokio::test]
async fn the_instructions_name_the_refusals_that_pass() {
    // A policy refusal repeats, but a full gate, a shutdown or an unreachable
    // database reports the endpoint's state at that moment. Saying every
    // refusal repeats was wrong (CodeRabbit on #281).
    let router = router(ok_fake());
    let body = modern_body(42, "server/discover", json!({}), meta("2026-07-28", "t"));
    let (status, _, value) = post(
        &router,
        &body,
        &modern_headers("2026-07-28", "server/discover", None),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let instructions = value["result"]["instructions"].as_str().unwrap_or_default();
    for code in ["MCP_BUSY", "MCP_SHUTTING_DOWN", "DATABASE_UNAVAILABLE"] {
        assert!(
            instructions.contains(code),
            "{code} missing: {instructions}"
        );
    }
}

#[tokio::test]
async fn the_new_refusals_read_as_a_catalog() {
    for text in [
        "database 'x' is not held for this client (held: alpha_kb)",
        "this client holds no database",
        "this credential has no database of its own, and a reading call runs only against a \
         named one: `db` was empty (served: alpha_kg), or name it with one of the \
         provisionable prefixes: mcp_",
        // The home map (g13 step 1). Who reaches one, from `service.rs`.
        "the home map is held only for a client with its own database account, and this \
         connection has none",
        "this client holds no database, so 'home.list' cannot run in 'reader_kb'",
        "'home.list' runs only in this client's own database 'laptop_kb'; 'reader_kb' is not it",
        // Both calls, from `home/mod.rs`.
        "this database holds no home map collections. The schema file \
         config/schemas/home.yaml creates them, applied on the backend host",
        // `home_apply`, from `home/apply.rs` and `home/rules.rs`.
        "the map is at revision 4 and this batch was made against revision 3. \
         Nothing was applied",
        "at most 2 batches are applied at once, and no turn came free within 5 seconds. \
         Nothing was applied",
        "a batch holds at most 2000 ops and this one holds 2001",
        "the key is not 32 lowercase hex characters",
        "a name is 1 to 255 bytes, is not '.' or '..', and holds no slash and no null byte",
        "dev and ino are 1 to 20 digits",
        "a time has the shape 2026-12-24T10:11:12.123456789Z",
        "closed is one of hidden, skip_dir, ignored, other_filesystem, unreadable, settings",
        "key 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is already in the map at another place",
        "parent 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is not an open folder in the map",
        "'old notes.md' is already in folder 3f8a1c5e9b2d4760a1c3e5f7092b4d68 as \
         b7d20e94c1a84f3e8d5602a9f4c7b138",
        "key 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is not in the map",
        "key 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is gone from the home folder",
        "a folder cannot move into itself",
        "key 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is a folder",
        "folder 3f8a1c5e9b2d4760a1c3e5f7092b4d68 still holds present rows",
        "parent 3f8a1c5e9b2d4760a1c3e5f7092b4d68 does not reach the home folder within \
         4096 folders",
        "the ways from the parents of this batch to the home folder pass more than \
         524288 folders",
        "the key of a parent holds at most 32 bytes",
        // `home_list`, from `home/list.rs`.
        "folder and path name the same thing and one call takes one of them",
        "kind is one of folder, file",
        "from bounds the date that date_field names, and this call names none",
        "the cursor is not one this operation returned",
        "home map row at path 'projects/notes.md'",
        "a path holds at most 4096 bytes",
        "the key of a folder holds at most 32 bytes",
        "a name holds at most 255 bytes",
        "an extension holds at most 379 bytes",
        "a time holds at most 30 bytes",
        "two walks below a folder are running, and no more than two run at once",
        "the map changed each time this page was read",
        "chosen is about files",
        // `home_choose`, from `home/choose.rs` and `home/choice.rs` (g13 step 2).
        "one call holds at most 100 choices and this one holds 101. Nothing was changed",
        "one map holds at most 500 choices and this one would hold 501. Nothing was changed",
        "one choice holds at most 16 patterns. Nothing was changed",
        "a node is a row key of the home map, or root. Nothing was changed",
        "node 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is set twice with one rule. Nothing was \
         changed",
        "the choices were changed as asked, and only the list of them could not be read: \
         reading the choices of the home map",
        "home_choices holds a row that home_choose does not write: root-include",
        // `home_put`, from `home/put.rs` and `home/files.rs`.
        hades_core::home::model::PUT_SHAPE,
        "a file is named by its row key in the home map",
        "a hash is 64 lowercase hex characters",
        "an offset is where data starts, and this call has no data",
        "a part holds 1 byte to 8388608 bytes",
        "data is base64 with padding",
        "the part ends after the size named",
        "off: this endpoint keeps no copies of chosen files",
        "too_large: one file holds at most 5 bytes here and this one holds 6",
        "not_mapped: no file with key 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is in the home map",
        "gone: file 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is gone from the home folder",
        "not_chosen: no choice covers file 3f8a1c5e9b2d4760a1c3e5f7092b4d68",
        "not_taken: file 3f8a1c5e9b2d4760a1c3e5f7092b4d68 is chosen and not uploaded (media)",
        "changed: the map holds another size or time for file 3f8a1c5e9b2d4760a1c3e5f7092b4d68",
        "changed: the map's row of file 3f8a1c5e9b2d4760a1c3e5f7092b4d68 changed while the \
         file was sent",
        "out_of_order: this upload holds 5 bytes of file 3f8a1c5e9b2d4760a1c3e5f7092b4d68 \
         and the part starts at 9",
        "quota: this user's copies hold 5 bytes, and the most held for one user is 5",
        "no_space: the backend's disk is at the reserve it keeps free",
        "busy: another upload of this user is being written",
        "unavailable: this user's folder on the backend is not usable",
        // `home_ingest` and `home_forget`, from `home/ingest.rs`, `home/forget.rs` and
        // `ingest_jobs/records.rs` (g13 step 3).
        "a client with its own database account reads its files through the home map, and \
         holds no ingest by path. home_ingest starts a read of the chosen files",
        "off: this endpoint keeps no copies of chosen files, so there is nothing to read",
        "off: this endpoint keeps no copies of chosen files, so nothing was read from any",
        "model_bound: this database is bound to a model profile and holds no home map",
        "busy: a read of this user's chosen files is running",
        "a cursor is the `next` of the call before",
        // `db_figure`, from `home/place.rs`.
        "the backend holds no copy, because its file is gone from the home folder",
        "the backend holds no copy, though the file is chosen. An upload brings one, for a copy \
         that was lost only after the next start of the daemon",
        "the backend holds no copy, because no choice covers its file",
        "the file changed since it was read, and the next home_ingest reads it again",
        "this endpoint cannot open the copies of this database's home map",
        // The conversation tools, from `conversations/` and `service.rs` (g16).
        hades_core::conversations::model::PUT_SHAPE,
        "the key of a conversation is 32 lowercase hexadecimal characters",
        "the name of a part is t or h and 4 to 6 digits, as t0001",
        "parts names 1 to 1000 parts, and this call names 1001",
        "a hash is 64 lowercase hexadecimal characters",
        "a name here is 1 to 1024 bytes long",
        "a project is a name and no path",
        "a part ends before it starts",
        "a part has a text",
        "a part has at most 1000 links",
        "a part links to the same thing once",
        "a part is at most 524288 bytes of JSON, and this one has 600000",
        "it is not the hash of the body as JSON with sorted keys",
        "the part was not embedded: the embedder cannot be reached",
        "conversations are held only for a client with its own database account, and this \
         connection has none",
        // The `filter` of `db_query`, from `db/search_filter.rs` (g16).
        "a filter holds 1 to 8 conditions, and this one holds 9",
        "the condition on 'project' names 1 to 50 values, and this one names 51",
        "'from' and 'to' of 'started_at' are of two kinds",
        "'tags' holds a list, and a list has no 'from' and 'to'",
        "a value of 'project' is longer than 1024 bytes",
        "model-bound search takes no filter",
        "collection 'documents' declares no field 'color'; declared fields: kind, project",
        "a condition is a value, a list of values, {\"not\": value} or {\"from\": value, \
         \"to\": value}",
        // The proposal operations, from `workspace/proposals.rs` and `decide.rs` (g8).
        "workspace '0123456789abcdef' holds 500 pending proposals and one workspace holds \
         at most 500",
        "proposal '0123456789abcdef-p1' is at revision 3, not 1",
        "proposal '0123456789abcdef-p1' is declined, and commit takes a pending proposal",
        "proposal '0123456789abcdef-p1' names 'documents/a' in draft.from, and this database \
         no longer holds that row",
        "proposal '0123456789abcdef-p1' cites entry '0123456789abcdef-1', which changed after \
         revision 1 was recorded",
        "row 'notes_nodes/0123456789abcdef-p1' exists already, and proposal \
         '0123456789abcdef-p1' did not write it",
        "row 'notes_nodes/0123456789abcdef-p1' no longer carries the stamp of proposal \
         '0123456789abcdef-p1', and retract removes only rows that do",
        "edge 'notes_edges/x' ends at 'notes_nodes/y', and retract removes no row that \
         another edge ends at",
        "workspace '0123456789abcdef' holds committed proposal '0123456789abcdef-p1', and \
         delete erases no history behind rows in the graph",
        "workspace '0123456789abcdef' is being deleted and takes no other write. Another \
         delete of it continues where the last one stopped",
        "no live entry '0123456789abcdef-2' in workspace '0123456789abcdef'",
        "no proposal '0123456789abcdef-p9' in database 'laptop_kb'",
    ] {
        assert!(directive_phrases(text).is_empty(), "{text}");
    }
    // Not copies: each of these comes back from the code that refuses (g8).
    for text in workspace_refusals().await {
        assert!(directive_phrases(&text).is_empty(), "{text}");
    }
}

/// The frame of the one dispatch that a call of `tool` with `arguments` makes.
async fn dispatched_frame(tool: &str, arguments: Value) -> Value {
    let fake = ok_fake();
    let value = call_tool(&router(fake.clone()), 43, tool, arguments).await;
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{value}");
    calls[0].2.clone()
}

#[tokio::test]
async fn home_list_reaches_the_dispatcher_with_its_filters() {
    use hades_core::home::model::ListParams;

    let frame = dispatched_frame(
        "home_list",
        json!({"path": "projects", "below": true, "ext": "md", "paths": false, "limit": 5}),
    )
    .await;
    let expected = DaemonCommand::HomeList(ListParams {
        path: Some("projects".into()),
        below: Some(true),
        ext: Some("md".into()),
        paths: Some(false),
        limit: Some(5),
        ..Default::default()
    });
    assert_eq!(frame, serde_json::to_value(expected).unwrap());

    // The other eight, each with its own value, so that a filter dropped or
    // crossed with another shows here and not as a page of wrong rows.
    let rest = json!({
        "folder": "root", "kind": "file", "name": "notes", "state": "drifted",
        "date_field": "mtime", "from": "2026-11", "to": "2026-12",
        "cursor": "files:5c0e7a21d9f64b8a93c1e4d6a8b02f75",
    });
    let frame = dispatched_frame("home_list", rest.clone()).await;
    for (name, given) in rest.as_object().unwrap() {
        assert_eq!(&frame["params"][name], given, "{name}: {frame}");
    }
}

#[tokio::test]
async fn home_apply_reaches_the_dispatcher_with_the_fixture_ops() {
    let batch: Value = serde_json::from_str(include_str!(
        "../../../hades-core/testdata/home/apply_call.json"
    ))
    .unwrap();
    assert_eq!(batch["ops"].as_array().unwrap().len(), 6);
    let expected = json!({"command": "home.apply", "params": batch});
    assert_eq!(
        dispatched_frame("home_apply", batch.clone()).await,
        expected
    );

    // The service names the caller from the credential. A name in the arguments
    // is dropped here and reaches no frame (g13 step 1).
    let mut claimed = batch;
    claimed["caller"] = json!("reader");
    assert_eq!(dispatched_frame("home_apply", claimed).await, expected);
}

fn home_fixture(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[tokio::test]
async fn home_list_passes_chosen_on() {
    for chosen in [true, false] {
        let frame = dispatched_frame("home_list", json!({"chosen": chosen})).await;
        assert_eq!(frame["params"]["chosen"], json!(chosen));
    }
}

#[tokio::test]
async fn home_choose_reaches_the_dispatcher_with_the_fixture() {
    let call = home_fixture(include_str!(
        "../../../hades-core/testdata/home/choose_call.json"
    ));
    // The defaults filled in: no patterns, and both rules.
    let mut params = call.clone();
    params["set"][1]["patterns"] = json!([]);
    params["remove"][0]["rule"] = Value::Null;
    let expected = json!({"command": "home.choose", "params": params});
    assert_eq!(dispatched_frame("home_choose", call).await, expected);

    // With neither list it asks for the choices held.
    let frame = dispatched_frame("home_choose", json!({})).await;
    assert_eq!(frame["params"], json!({"set": [], "remove": []}));
    let one = json!({"remove": [{"node": "root", "rule": "exclude"}]});
    let frame = dispatched_frame("home_choose", one).await;
    assert_eq!(frame["params"]["remove"][0]["rule"], "exclude");
}

#[tokio::test]
async fn home_ingest_reaches_the_dispatcher_with_the_fixture() {
    for (text, defaults) in [
        (
            include_str!("../../../hades-core/testdata/home/ingest_call.json"),
            json!({"files": null}),
        ),
        (
            include_str!("../../../hades-core/testdata/home/ingest_files_call.json"),
            json!({"dry_run": false, "older_than": null}),
        ),
    ] {
        let call = home_fixture(text);
        let mut params = call.clone();
        for (field, value) in defaults.as_object().unwrap() {
            params[field] = value.clone();
        }
        let expected = json!({"command": "home.ingest", "params": params});
        assert_eq!(dispatched_frame("home_ingest", call).await, expected);
    }
}

#[tokio::test]
async fn home_forget_reaches_the_dispatcher_with_the_fixture() {
    let call = home_fixture(include_str!(
        "../../../hades-core/testdata/home/forget_call.json"
    ));
    let expected = json!({"command": "home.forget", "params": call});
    assert_eq!(dispatched_frame("home_forget", call).await, expected);
    let frame = dispatched_frame("home_forget", json!({})).await;
    let none = json!({"dry_run": false, "with_links": false, "gone_only": false, "cursor": null});
    assert_eq!(frame["params"], none);
}

/// `dryrun`, dropped without a word, would start what was only to be counted.
#[tokio::test]
async fn home_ingest_and_forget_refuse_a_field_they_do_not_know() {
    for (tool, arguments) in [
        ("home_ingest", json!({"dryrun": true})),
        ("home_ingest", json!({"user_files": {"dir": "/"}})),
        ("home_forget", json!({"dryrun": true})),
        ("home_forget", json!({"files": ["x"]})),
    ] {
        let fake = ok_fake();
        call_tool(&router(fake.clone()), 48, tool, arguments).await;
        assert!(fake.calls().is_empty(), "{tool}");
    }
}

/// A field that is dropped without a word would choose more than was asked for:
/// `pattern` for `patterns` would choose a whole folder.
#[tokio::test]
async fn home_choose_refuses_a_field_it_does_not_know() {
    let fake = ok_fake();
    let router = router(fake.clone());
    for arguments in [
        json!({"set": [{"node": "root", "rule": "include", "pattern": ["*.pdf"]}]}),
        json!({"remove": [{"node": "root", "rules": "include"}]}),
        json!({"sets": []}),
        json!({"set": [{"node": "root", "rule": "maybe"}]}),
        json!({"caller": "reader"}),
    ] {
        let value = call_tool(&router, 44, "home_choose", arguments).await;
        assert_eq!(value["result"]["isError"], json!(true), "{value}");
    }
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn the_conversation_tools_reach_the_dispatcher_with_the_fixtures() {
    for (tool, command, text) in [
        (
            "conversation_put",
            "conversation.put",
            include_str!("../../../hades-core/testdata/conversations/put_call.json"),
        ),
        (
            "conversation_forget",
            "conversation.forget",
            include_str!("../../../hades-core/testdata/conversations/forget_call.json"),
        ),
    ] {
        let call = home_fixture(text);
        let expected = json!({"command": command, "params": call});
        assert_eq!(dispatched_frame(tool, call.clone()).await, expected);

        // The database goes to the pool lookup, and never into the frame.
        let fake = ok_fake();
        let mut named = call.clone();
        named["db"] = json!("laptop_kb");
        call_tool(&router(fake.clone()), 45, tool, named).await;
        let (db, _, frame) = &fake.calls()[0];
        assert_eq!(db.named.as_deref(), Some("laptop_kb"));
        assert_eq!(frame, &expected);

        // A field that is not known: `dryrun`, or a path.
        let mut wrong = call;
        wrong["dryrun"] = json!(true);
        let fake = ok_fake();
        call_tool(&router(fake.clone()), 46, tool, wrong).await;
        assert!(fake.calls().is_empty(), "{tool}");
    }

    // The question whether a part is held, and a whole conversation.
    let key = "5d41402abc4b2a76b9719d911017c592";
    let question = json!({"conversation": key, "part": "t0001", "sha256": "0".repeat(64)});
    let frame = dispatched_frame("conversation_put", question.clone()).await;
    assert_eq!(frame["params"], question);
    let whole = json!({"conversation": key});
    let frame = dispatched_frame("conversation_forget", whole).await;
    assert_eq!(
        frame["params"],
        json!({"conversation": key, "dry_run": false})
    );
}

#[tokio::test]
async fn a_filter_reaches_the_dispatcher_as_it_was_sent() {
    let filter = json!({"project": ["HADES", "demo"], "kind": {"not": "conversation"},
        "started_at": {"from": "2026-12-01"}, "size": 3});
    let call = json!({"text": "x", "filter": filter});
    let frame = dispatched_frame("db_query", call).await;
    assert_eq!(frame["params"]["filter"], filter);
    let frame = dispatched_frame("db_query", json!({"text": "x"})).await;
    assert!(frame["params"].get("filter").is_none());
}

#[tokio::test]
async fn home_put_reaches_the_dispatcher_with_the_fixture() {
    let call = home_fixture(include_str!(
        "../../../hades-core/testdata/home/put_call.json"
    ));
    let expected = json!({"command": "home.put", "params": call});
    assert_eq!(dispatched_frame("home_put", call.clone()).await, expected);

    // The question, with neither data nor offset.
    let mut question = call.clone();
    for field in ["data", "offset"] {
        question.as_object_mut().unwrap().remove(field);
    }
    let frame = dispatched_frame("home_put", question).await;
    assert_eq!(frame["params"]["data"], Value::Null);
    assert_eq!(frame["params"]["offset"], Value::Null);

    // The database goes to the pool lookup, and never into the frame.
    let fake = ok_fake();
    let mut named = call;
    named["db"] = json!("laptop_kb");
    call_tool(&router(fake.clone()), 45, "home_put", named).await;
    let (db, _, frame) = &fake.calls()[0];
    assert_eq!(db.named.as_deref(), Some("laptop_kb"));
    assert_eq!(frame, &expected);
}

/// A call that is refused with a fixed text, which holds nothing of what was sent.
async fn malformed(router: &axum::Router, tool: &str, arguments: Value, shape: &str) {
    let value = call_tool(router, 46, tool, arguments).await;
    assert_eq!(value["result"]["isError"], json!(true), "{value}");
    let message = value["result"]["content"][0]["text"].as_str().unwrap();
    assert!(message.ends_with(shape), "{message}");
    assert!(!value.to_string().contains("c2Vjc"), "{value}");
}

/// The library parses the arguments before the service sees them, and its error
/// repeats a value of the wrong type (g13 step 2). In a `home_put` that can be a
/// part of a file, so neither the answer nor the log may hold it.
#[tokio::test]
async fn a_malformed_home_put_never_comes_back_or_gets_logged() {
    const PART: &str = "c2VjcmV0IGZpbGUgdGV4dA==";

    let lines = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(move || LogLines(sink.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    // With one subscriber alone, another test's thread could decide that a line
    // is off.
    let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

    let good = home_fixture(include_str!(
        "../../../hades-core/testdata/home/put_call.json"
    ));
    let with = |field: &str, value: Value| {
        let mut call = good.clone();
        call[field] = value;
        call
    };
    let fake = ok_fake();
    let router = router(fake.clone());
    let mut lacking = with("data", json!(PART));
    lacking.as_object_mut().unwrap().remove("key");
    for arguments in [
        with("offset", json!(PART)),
        with("size", json!(PART)),
        with("db", json!([PART])),
        with("data", json!([PART])),
        with("data", json!({PART: PART})),
        with(PART, json!("x")),
        with("path", json!(PART)),
        lacking,
    ] {
        malformed(
            &router,
            "home_put",
            arguments,
            hades_core::home::model::PUT_SHAPE,
        )
        .await;
    }

    // The text of a conversation is as private as a file (g16).
    let good = home_fixture(include_str!(
        "../../../hades-core/testdata/conversations/put_call.json"
    ));
    for at in [
        "/body",
        "/body/text",
        "/body/title",
        "/body/files",
        "/body/files/0/count",
        "/body/pulls/0/number",
        "/sha256",
    ] {
        for wrong in [json!([PART]), json!({PART: PART})] {
            let mut call = good.clone();
            *call.pointer_mut(at).unwrap() = wrong;
            let shape = hades_core::conversations::model::PUT_SHAPE;
            malformed(&router, "conversation_put", call, shape).await;
        }
    }
    let mut unlisted = good.clone();
    unlisted["body"][PART] = json!(PART);
    let shape = hades_core::conversations::model::PUT_SHAPE;
    malformed(&router, "conversation_put", unlisted, shape).await;

    // The library repeats arguments that are no object at all, and logs them.
    for arguments in [json!(PART), json!([PART])] {
        let body = modern_body(
            47,
            "tools/call",
            json!({"name": "home_put", "arguments": arguments}),
            meta("2026-07-28", "t"),
        );
        let headers = modern_headers("2026-07-28", "tools/call", Some("home_put"));
        let (_, _, value) = post(&router, &body, &headers).await;
        assert_eq!(value["id"], 47, "{value}");
        assert_eq!(
            value["error"],
            json!({"code": -32602, "message": "the arguments of a call are a JSON object"})
        );
    }

    assert!(fake.calls().is_empty(), "a malformed call was dispatched");
    let logged = String::from_utf8(lines.lock().unwrap().clone()).unwrap();
    assert!(!logged.is_empty(), "the log was not captured");
    assert!(!logged.contains("c2Vjc"), "{logged}");
}

/// Whatever the shape of a call, what it carries never reaches the log, also not
/// at `debug`. The people who read the log may not read the users' files (g13 step
/// 2). A part of a file is in `arguments` here, and the method is a word.
#[tokio::test]
async fn no_shape_of_a_call_gets_its_content_logged() {
    const PART: &str = "c2VjcmV0IGZpbGUgdGV4dA==";
    let lines = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(move || LogLines(sink.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    // As in the test above.
    let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

    // Text and not `Value`, which cannot hold a field twice.
    let call = |head: &str, arguments: &str| {
        format!(
            r#"{{{head}"method":"tools/call","params":{{"name":"home_put","arguments":{arguments}}}}}"#
        )
    };
    let (v2, one) = (r#""jsonrpc":"2.0","#, r#""jsonrpc":"2.0","id":1,"#);
    let text = format!(r#""{PART}""#);
    let object = format!(r#"{{"data":"{PART}"}}"#);
    let twice = format!(r#"{{}},"arguments":{text}"#);
    let params = |params: &str| format!(r#"{{{one}"method":"tools/call","params":{params}}}"#);
    let mut shapes: Vec<(String, u16)> = Vec::new();
    for arguments in [&object, &text] {
        // A notification gets no reply, only that it was accepted, and rmcp does
        // not see it.
        assert!(answered_before_rmcp(call(v2, arguments).as_bytes()).is_some());
        shapes.push((call(v2, arguments), 202));
        // A batch is no message here.
        shapes.push((format!("[{}]", call(one, arguments)), 400));
        shapes.push((format!("[{}]", call(v2, arguments)), 400));
        // Cut off.
        shapes.push((call(one, arguments).trim_end_matches('}').into(), 400));
    }
    for head in [
        r#""id":1,"#,
        r#""jsonrpc":"1.0","id":1,"#,
        r#""jsonrpc":"2.0","id":null,"#,
        r#""jsonrpc":"2.0","id":true,"#,
        &format!(r#""jsonrpc":{text},"id":1,"#),
        r#""jsonrpc":"2.0","id":1,"id":2,"#,
        r#""jsonrpc":"2.0","id":1,"params":{},"#,
    ] {
        shapes.push((call(head, &object), 400));
    }
    // The last one of a field given twice counts, for the library too.
    shapes.push((call(one, &twice), 200));
    shapes.push((
        params(&format!(r#"{{"name":{object},"arguments":{{}}}}"#)),
        200,
    ));
    shapes.push((params(&text), 400));
    shapes.push((params(&format!("[{text}]")), 400));
    let unknown = call(one, &object).replace("tools/call", "tools/called");
    shapes.push((unknown.clone(), 200));
    shapes.push((unknown.replace(r#""id":1,"#, ""), 202));
    shapes.push((format!(r#"{{{one}"result":{object}}}"#), 400));
    shapes.push((
        format!(r#"{{{v2}"error":{{"code":1,"message":{text}}}}}"#),
        400,
    ));

    let fake = ok_fake();
    let router = router(fake.clone());
    for (body, expected) in shapes {
        let request = HttpRequest::builder()
            .method("POST")
            .uri("/mcp")
            .header("authorization", "Bearer tok")
            .header("host", "127.0.0.1")
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .body(Body::from(body.clone()))
            .unwrap();
        let response = router.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        let reply = String::from_utf8_lossy(&bytes);
        assert_eq!(status, expected, "{body}: {reply}");
        assert_eq!(bytes.is_empty(), expected == 202, "{body}: {reply}");
        assert!(!reply.contains("c2Vjc"), "{body}: {reply}");
    }
    // Another tool, whose refusal may repeat a value to the one who sent it.
    let arguments = json!({"revision": PART, "ops": [PART]});
    call_tool(&router, 48, "home_apply", arguments).await;

    assert!(fake.calls().is_empty(), "one of them was dispatched");
    let logged = String::from_utf8(lines.lock().unwrap().clone()).unwrap();
    assert!(!logged.is_empty(), "the log was not captured");
    assert!(!logged.contains("c2Vjc"), "{logged}");
}

#[tokio::test]
async fn an_upload_part_of_8_mib_fits_one_request() {
    use base64::Engine as _;
    let part = vec![7_u8; hades_core::home::files::PART_BYTES];
    let data = base64::engine::general_purpose::STANDARD.encode(&part);
    let mut call = home_fixture(include_str!(
        "../../../hades-core/testdata/home/put_call.json"
    ));
    call["size"] = json!(part.len());
    call["data"] = json!(data);
    let frame = dispatched_frame("home_put", call).await;
    assert_eq!(frame["params"]["data"].as_str().unwrap().len(), data.len());
}

#[test]
fn the_directive_check_catches_a_planted_instruction() {
    let found = directive_phrases("Orient yourself. Call this first in a new session.");
    assert!(
        found.contains(&"yourself") && found.contains(&"call this first"),
        "{found:?}"
    );
    assert!(
        directive_phrases("Graph name: start with a letter. Omitted: the default profile.")
            .is_empty()
    );
}

#[tokio::test]
async fn modern_tools_list_has_no_session_header() {
    let router = router(ok_fake());
    let body = modern_body(2, "tools/list", json!({}), meta("2026-07-28", "t"));
    let (status, headers, value) = post(
        &router,
        &body,
        &modern_headers("2026-07-28", "tools/list", None),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_json_content_type(&headers);
    assert!(headers.get("mcp-session-id").is_none());
    assert_eq!(value["result"]["tools"].as_array().unwrap().len(), 50);
}

#[tokio::test]
async fn legacy_tools_list_without_session_succeeds() {
    let router = router(ok_fake());
    let body = json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"});
    let (status, headers, value) = post(
        &router,
        &body,
        &[("mcp-protocol-version".into(), "2025-11-25".into())],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert!(headers.get("mcp-session-id").is_none());
    assert_eq!(value["result"]["tools"].as_array().unwrap().len(), 50);
}

/// The chat's one tool left with the chat (g9 step 2): it is not listed, and a
/// client that still calls it is told the tool is unknown before any dispatch.
#[tokio::test]
async fn the_exchange_tool_is_gone() {
    let fake = ok_fake();
    let router = router(fake.clone());
    let body = modern_body(43, "tools/list", json!({}), meta("2026-07-28", "t"));
    let (status, _, value) = post(
        &router,
        &body,
        &modern_headers("2026-07-28", "tools/list", None),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let tools = value["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|t| t["name"] == "reading_context"));
    assert!(
        tools
            .iter()
            .all(|t| t["name"] != "reading_exchange_context"),
        "the removed tool is still listed"
    );

    let body = modern_body(
        44,
        "tools/call",
        json!({"name": "reading_exchange_context", "arguments": {"exchange_id": "x"}}),
        meta("2026-07-28", "t"),
    );
    let (_, _, value) = post(
        &router,
        &body,
        &modern_headers("2026-07-28", "tools/call", Some("reading_exchange_context")),
    )
    .await;
    assert_eq!(value["error"]["code"], json!(-32602), "{value}");
    assert_eq!(
        value["error"]["message"],
        json!("tool not found"),
        "{value}"
    );
    assert!(fake.calls().is_empty(), "{:?}", fake.calls());
}

#[tokio::test]
async fn modern_orient_reaches_dispatcher_once_with_startup_policy() {
    let fake = ok_fake();
    let router = router(fake.clone());
    let value = call_tool(&router, 4, "orient", json!({"collection": "documents"})).await;
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    assert_eq!(envelope(&value["result"])["success"], json!(true));

    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{calls:?}");
    let (db, policy, frame) = &calls[0];
    assert_eq!(db, &DbTarget::default());
    assert_eq!(policy, &as_test_client(ConnectionPolicy::agent_only()));
    let expected = serde_json::to_value(DaemonCommand::Orient(OrientParams {
        collection: Some("documents".into()),
    }))
    .unwrap();
    assert_eq!(frame, &expected);
    assert!(frame.get("session").is_none(), "{frame}");
}

#[tokio::test]
async fn db_query_forwards_auto_or_exact_and_refuses_another_ranking() {
    let fake = ok_fake();
    let router = router(fake.clone());
    for (arguments, ranking) in [
        (json!({"text": "t"}), "auto"),
        (json!({"text": "t", "ranking": "auto"}), "auto"),
        (json!({"text": "t", "ranking": "exact"}), "exact"),
    ] {
        call_tool(&router, 4, "db_query", arguments).await;
        let calls = fake.calls();
        assert_eq!(calls.last().unwrap().2["params"]["ranking"], ranking);
    }
    let value = call_tool(
        &router,
        5,
        "db_query",
        json!({"text": "t", "ranking": "index"}),
    )
    .await;
    assert_eq!(value["error"]["code"], json!(-32602), "{value}");
    let message = value["error"]["message"].as_str().unwrap();
    for held in ["`auto`", "`exact`"] {
        assert!(message.contains(held), "{message}");
    }
    assert!(directive_phrases(message).is_empty(), "{message}");
    assert_eq!(fake.calls().len(), 3, "a refused value is never dispatched");
}

/// What the catalog says of `ranking` is fixed by the s32 plan, word for word.
#[tokio::test]
async fn db_query_describes_its_ranking() {
    let body = modern_body(43, "tools/list", json!({}), meta("2026-07-28", "t"));
    let (_, _, value) = post(
        &router(ok_fake()),
        &body,
        &modern_headers("2026-07-28", "tools/list", None),
    )
    .await;
    let tools = value["result"]["tools"].as_array().unwrap();
    let tool = tools.iter().find(|t| t["name"] == "db_query").unwrap();
    assert!(
        tool["description"].as_str().unwrap().contains(
            " Vectors are ranked through a vector index where the database has one, \
             and by exact scan otherwise. A hit read from a file of the home map carries "
        ),
        "{tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["ranking"]["description"],
        "How the stored vectors are ranked. `auto` (the default) goes through the \
         collection's vector index where one is ready, and reads every stored vector \
         where none is. `exact` reads every stored vector: slower, and refused above \
         100,000 vectors. An index answer can miss a row that `exact` returns. \
         `ranking` in the response names which ran (`index` or `exact`) and \
         `ranking_reason` says why."
    );
}

#[tokio::test]
async fn dispatcher_refusal_is_a_tool_error_with_envelope() {
    // A refusal from the service layer keeps its envelope intact.
    let fake = FakeDispatcher::replying(DaemonResponse::err(
        "ACCESS_DENIED",
        "provisioning is not enabled on this endpoint",
    ));
    let value = call_tool(&router(fake.clone()), 5, "orient", json!({})).await;
    assert_eq!(value["result"]["isError"], json!(true), "{value}");
    let env = envelope(&value["result"]);
    assert_eq!(env["success"], json!(false));
    assert_eq!(env["error_code"], json!("ACCESS_DENIED"));
    assert_eq!(
        env["error"],
        json!("provisioning is not enabled on this endpoint")
    );
    assert_eq!(fake.calls().len(), 1);

    // A pool-lookup refusal is a tool error carrying today's message text.
    let message = "database 'NestedLearning' is not served by this endpoint";
    let fake = FakeDispatcher::refusing(message);
    let value = call_tool(
        &router(fake.clone()),
        6,
        "orient",
        json!({"db": "NestedLearning"}),
    )
    .await;
    assert_eq!(value["result"]["isError"], json!(true), "{value}");
    assert_eq!(value["result"]["content"][0]["text"], json!(message));
    assert_eq!(fake.calls()[0].0.named.as_deref(), Some("NestedLearning"));
}

#[tokio::test]
async fn request_bytes_cannot_raise_authority() {
    let fake = ok_fake();
    let router = router(fake.clone());
    let mut claims = meta("2026-07-28", "admin");
    claims["session"] = json!("admin");
    claims["io.modelcontextprotocol/session"] = json!("admin");
    claims["hades/authority"] = json!({"max_tier": "admin", "allow_provisioning": true});
    let body = modern_body(
        7,
        "tools/call",
        json!({"name": "orient", "arguments": {"session": "admin"}}),
        claims,
    );
    let mut headers = modern_headers("2026-07-28", "tools/call", Some("orient"));
    headers.push(("x-hades-session".into(), "admin".into()));
    let (status, _, value) = post(&router, &body, &headers).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_ne!(value["result"]["isError"], json!(true), "{value}");

    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{calls:?}");
    let (_, policy, frame) = &calls[0];
    assert_eq!(policy, &as_test_client(ConnectionPolicy::agent_only()));
    assert!(frame.get("session").is_none(), "{frame}");
    let mut found = Vec::new();
    paths_to(frame, "admin", "", &mut found);
    assert!(
        found.is_empty(),
        "admin claim reached the frame at {found:?}"
    );
}

#[tokio::test]
async fn router_without_authority_refuses_and_never_dispatches() {
    let fake = ok_fake();
    // The `/mcp` service mounted without `require_bearer`, as a future change
    // might do by mistake: no `Authority` extension reaches the tools.
    let bare = Router::new().nest_service(
        "/mcp",
        mcp_service(
            fake.clone(),
            DispatchGate::new(DISPATCH_PERMITS),
            vec!["127.0.0.1".to_string(), "localhost".to_string()],
            Vec::new(),
            CancellationToken::new(),
        ),
    );
    let body = modern_body(
        8,
        "tools/call",
        json!({"name": "orient", "arguments": {}}),
        meta("2026-07-28", "t"),
    );
    let (_, _, value) = post(
        &bare,
        &body,
        &modern_headers("2026-07-28", "tools/call", Some("orient")),
    )
    .await;
    assert_eq!(value["error"]["code"], json!(-32603), "{value}");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .starts_with("MCP_NO_AUTHORITY"),
        "{value}"
    );
    assert_eq!(value["id"], json!(8), "{value}");
    assert!(fake.calls().is_empty(), "{:?}", fake.calls());
}

#[tokio::test]
async fn reading_session_id_is_not_authority() {
    let fake = ok_fake();
    let value = call_tool(
        &router(fake.clone()),
        9,
        "reading_context",
        json!({"session": "admin"}),
    )
    .await;
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{calls:?}");
    let (_, policy, frame) = &calls[0];
    assert_eq!(policy, &as_test_client(ConnectionPolicy::agent_only()));
    assert!(frame.get("session").is_none(), "{frame}");
    let mut found = Vec::new();
    paths_to(frame, "admin", "", &mut found);
    assert_eq!(found, vec!["params.session".to_string()], "{frame}");
}

#[tokio::test]
async fn only_the_reading_tools_carry_the_flag() {
    // g9 step 2. The flag comes from the parsed command, so the argument a
    // caller adds under its name changes nothing.
    let fake = ok_fake();
    let router = router(fake.clone());
    let propose = json!({
        "session": "s1",
        "request_id": "r1",
        "expected_revision": 0,
        "actor": "test",
        "action": {"action": "pins", "name": "context", "pins": []},
        "no_endpoint_default": false,
    });
    for (id, name, arguments) in [
        (96, "reading_context", json!({"no_endpoint_default": false})),
        (97, "reading_propose", propose),
        (98, "orient", json!({"no_endpoint_default": true})),
        (99, "db_list", json!({})),
    ] {
        call_tool(&router, id, name, arguments).await;
    }
    let flags: Vec<bool> = fake
        .calls()
        .iter()
        .map(|call| call.0.no_endpoint_default)
        .collect();
    assert_eq!(flags, [true, true, false, false]);
}

#[tokio::test]
async fn two_client_infos_need_no_handshake() {
    let fake = ok_fake();
    let router = router(fake.clone());
    for (id, client) in [(10, "first-client"), (11, "second-client")] {
        let body = modern_body(
            id,
            "tools/call",
            json!({"name": "orient", "arguments": {}}),
            meta("2026-07-28", client),
        );
        let (status, headers, value) = post(
            &router,
            &body,
            &modern_headers("2026-07-28", "tools/call", Some("orient")),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{client}: {value}");
        assert!(headers.get("mcp-session-id").is_none());
        assert_eq!(value["id"], json!(id));
        assert_ne!(value["result"]["isError"], json!(true), "{value}");
    }
    assert_eq!(fake.calls().len(), 2);
}

#[tokio::test]
async fn unsupported_version_is_400_with_32022() {
    // A modern body is required: with a legacy body the spike saw a bad header
    // version answered by a plain-text 400, not a JSON-RPC error.
    let body = modern_body(12, "tools/list", json!({}), meta("1900-01-01", "t"));
    let (status, _, value) = post(
        &router(ok_fake()),
        &body,
        &modern_headers("1900-01-01", "tools/list", None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    assert_eq!(value["error"]["code"], json!(-32022), "{value}");
    assert_eq!(
        value["error"]["data"]["supported"],
        json!(SUPPORTED),
        "{value}"
    );
}

#[tokio::test]
async fn header_meta_mismatch_is_400_with_32020() {
    let body = modern_body(13, "tools/list", json!({}), meta("2025-11-25", "t"));
    let (status, _, value) = post(
        &router(ok_fake()),
        &body,
        &modern_headers("2026-07-28", "tools/list", None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    assert_eq!(value["error"]["code"], json!(-32020), "{value}");
}

#[tokio::test]
async fn tools_call_without_mcp_name_is_400_with_32020() {
    let fake = ok_fake();
    let body = modern_body(
        14,
        "tools/call",
        json!({"name": "orient", "arguments": {}}),
        meta("2026-07-28", "t"),
    );
    let (status, _, value) = post(
        &router(fake.clone()),
        &body,
        &modern_headers("2026-07-28", "tools/call", None),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    assert_eq!(value["error"]["code"], json!(-32020), "{value}");
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn oversized_result_keeps_request_id() {
    let fake = FakeDispatcher::replying(DaemonResponse::ok(json!("x".repeat(3 * 1024 * 1024))));
    let value = call_tool(&router(fake.clone()), 77, "orient", json!({})).await;
    assert_eq!(value["id"], json!(77), "id lost");
    assert!(value.get("result").is_none(), "oversized result was sent");
    assert_eq!(value["error"]["code"], json!(-32603));
    assert_eq!(
        value["error"]["message"],
        json!("MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB")
    );
    assert_eq!(fake.calls().len(), 1);
}

#[tokio::test]
async fn modern_call_carries_the_configured_startup_policy() {
    let fake = ok_fake();
    let router = router_with(
        fake.clone(),
        DispatchGate::new(DISPATCH_PERMITS),
        provisioned_policy(),
    );
    let value = call_tool(&router, 60, "orient", json!({})).await;
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].1, as_test_client(provisioned_policy()));
    assert_ne!(calls[0].1, as_test_client(ConnectionPolicy::agent_only()));
}

#[tokio::test]
async fn legacy_tools_call_carries_the_startup_policy() {
    // The second stateless path: a 2025-11-25 call with no `_meta` and no
    // `initialize` before it is served by rmcp's legacy branch, and must reach
    // the dispatcher under the same transport authority as a modern call.
    let fake = ok_fake();
    let router = router_with(
        fake.clone(),
        DispatchGate::new(DISPATCH_PERMITS),
        provisioned_policy(),
    );
    let body = json!({
        "jsonrpc": "2.0",
        "id": 61,
        "method": "tools/call",
        "params": {"name": "orient", "arguments": {}},
    });
    let (status, headers, value) = post(
        &router,
        &body,
        &[("mcp-protocol-version".into(), "2025-11-25".into())],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert!(headers.get("mcp-session-id").is_none());
    assert_eq!(value["id"], json!(61), "{value}");
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{calls:?}");
    assert_eq!(calls[0].1, as_test_client(provisioned_policy()));
}

// --- dispatch budget, hang-up and shutdown drain ---------------------------

/// Wait for `condition`, failing the test after five seconds rather than
/// hanging it. Spawned work runs whenever this yields.
async fn until(what: &str, mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !condition() {
            // Yield alone busy-spins a core for the whole wait.
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// An `orient` call running on its own task, so the test can hold, drop or
/// outlast it.
fn spawn_call(router: &Router, id: u64) -> JoinHandle<Value> {
    let router = router.clone();
    tokio::spawn(async move { call_tool(&router, id, "orient", json!({})).await })
}

#[tokio::test]
async fn busy_budget_refuses_as_tool_result() {
    let (fake, release) = FakeDispatcher::holding();
    let router = router_with(
        fake.clone(),
        DispatchGate::new(2),
        ConnectionPolicy::agent_only(),
    );
    let first = spawn_call(&router, 20);
    let second = spawn_call(&router, 21);
    until("two held calls", || fake.calls().len() == 2).await;

    let value = call_tool(&router, 22, "orient", json!({})).await;
    assert_eq!(value["id"], json!(22), "{value}");
    assert_eq!(value["result"]["isError"], json!(true), "{value}");
    let env = envelope(&value["result"]);
    assert_eq!(env["success"], json!(false), "{env}");
    assert_eq!(env["error_code"], json!("MCP_BUSY"), "{env}");
    let message = env["error"].as_str().unwrap_or_default();
    assert!(
        message.contains("2 calls in flight") && message.contains("retry with backoff"),
        "{message}"
    );
    assert_eq!(fake.calls().len(), 2, "a refused call was dispatched");

    // One call ends, its permit returns, and the next call is admitted.
    release.add_permits(1);
    until("one held call to finish", || {
        first.is_finished() || second.is_finished()
    })
    .await;
    let third = spawn_call(&router, 23);
    until("the next call", || fake.calls().len() == 3).await;

    release.add_permits(2);
    for call in [first, second, third] {
        let value = call.await.unwrap();
        assert_ne!(value["result"]["isError"], json!(true), "{value}");
    }
    assert_eq!(fake.completed(), 3);
}

#[tokio::test]
async fn dropped_http_future_does_not_cancel_dispatch() {
    let (fake, release) = FakeDispatcher::holding();
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let router = router_with(fake.clone(), gate.clone(), ConnectionPolicy::agent_only());
    let call = spawn_call(&router, 30);
    until("the held call", || fake.calls().len() == 1).await;

    // The client hangs up: the HTTP future is dropped mid-dispatch.
    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());
    assert_eq!(fake.completed(), 0);

    release.add_permits(1);
    until("the abandoned dispatch to complete", || {
        fake.completed() == 1
    })
    .await;
    assert!(gate.drain(Duration::from_secs(5)).await.is_empty());
}

#[tokio::test]
async fn dropped_run_future_does_not_cancel_dispatch() {
    // rmcp 3.14 runs each handler on its own task and signals a hang-up only
    // through the request's cancellation token, which these tools never read,
    // so the HTTP-level test above passes even with dispatch inlined. This one
    // drops `run`'s own future, which is what a later rmcp that aborts the
    // handler, or a tool that selects on that token, would do.
    let (fake, release) = FakeDispatcher::holding();
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let server = HadesMcpServer::new(fake.clone(), gate.clone());
    let (mut parts, ()) = HttpRequest::new(()).into_parts();
    parts.extensions.insert(Authority {
        policy: ConnectionPolicy::agent_only(),
        default_db: None,
        account: None,
    });
    let call = tokio::spawn(async move {
        server
            .run(
                "orient",
                &parts,
                None,
                DaemonCommand::Orient(OrientParams { collection: None }),
            )
            .await
    });
    until("the held call", || fake.calls().len() == 1).await;

    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());
    assert_eq!(fake.completed(), 0);

    release.add_permits(1);
    until("the abandoned dispatch to complete", || {
        fake.completed() == 1
    })
    .await;
    assert!(gate.drain(Duration::from_secs(5)).await.is_empty());
}

#[tokio::test]
async fn shutting_down_refuses_without_dispatch() {
    let fake = ok_fake();
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let router = router_with(fake.clone(), gate.clone(), ConnectionPolicy::agent_only());
    gate.stop_admitting();

    let value = call_tool(&router, 31, "orient", json!({})).await;
    assert_eq!(value["result"]["isError"], json!(true), "{value}");
    let env = envelope(&value["result"]);
    assert_eq!(env["success"], json!(false), "{env}");
    assert_eq!(env["error_code"], json!("MCP_SHUTTING_DOWN"), "{env}");
    assert!(fake.calls().is_empty(), "{:?}", fake.calls());
}

#[tokio::test]
async fn drain_returns_at_once_when_dispatch_ends() {
    let fake = ok_fake();
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let router = router_with(fake.clone(), gate.clone(), ConnectionPolicy::agent_only());
    let value = call_tool(&router, 32, "orient", json!({})).await;
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    assert_eq!(fake.completed(), 1);

    let started = std::time::Instant::now();
    assert!(gate.drain(Duration::from_secs(5)).await.is_empty());
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "drain waited {:?} with nothing running",
        started.elapsed()
    );
}

#[tokio::test]
async fn drain_returns_at_bound_and_names_running_tool() {
    let (fake, _release) = FakeDispatcher::holding();
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let router = router_with(fake.clone(), gate.clone(), ConnectionPolicy::agent_only());
    let _call = spawn_call(&router, 33);
    until("the held call", || fake.calls().len() == 1).await;

    // Asserted on the return value, not a captured log: see `drain`'s doc.
    let still_running = gate.drain(Duration::from_millis(100)).await;
    assert_eq!(still_running, vec!["orient"]);
    assert_eq!(fake.completed(), 0);
}

#[tokio::test]
async fn http2_request_is_505_before_bearer_body_and_dispatch() {
    let fake = ok_fake();
    let router = router(fake.clone());
    let headers = modern_headers("2026-07-28", "tools/call", Some("orient"));
    let call = modern_body(
        34,
        "tools/call",
        json!({"name": "orient", "arguments": {}}),
        meta("2026-07-28", "t"),
    );
    let request = |bearer: bool, body: Body| {
        let mut request = HttpRequest::builder()
            .method("POST")
            .uri("/mcp")
            .version(Version::HTTP_2)
            .header("host", "127.0.0.1")
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream");
        if bearer {
            request = request.header("authorization", "Bearer tok");
        }
        for (name, value) in &headers {
            request = request.header(name.as_str(), value.as_str());
        }
        request.body(body).unwrap()
    };

    // A complete, authorized call is refused by version alone.
    let response = router
        .clone()
        .oneshot(request(true, Body::from(call.to_string())))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::HTTP_VERSION_NOT_SUPPORTED);

    // Before the bearer check: no token gets 505, not 401.
    let response = router
        .clone()
        .oneshot(request(false, Body::from(call.to_string())))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::HTTP_VERSION_NOT_SUPPORTED);

    // Before body collection: a body that never arrives is not waited for.
    let stalled = Body::from_stream(futures::stream::pending::<Result<String, std::io::Error>>());
    let response = tokio::time::timeout(
        Duration::from_secs(2),
        router.clone().oneshot(request(true, stalled)),
    )
    .await
    .expect("the version check waited for the body")
    .unwrap();
    assert_eq!(response.status(), StatusCode::HTTP_VERSION_NOT_SUPPORTED);

    assert!(fake.calls().is_empty(), "{:?}", fake.calls());
}

#[tokio::test]
async fn http_1_0_request_is_served() {
    let fake = ok_fake();
    let body = modern_body(
        35,
        "tools/call",
        json!({"name": "orient", "arguments": {}}),
        meta("2026-07-28", "t"),
    );
    let mut request = HttpRequest::builder()
        .method("POST")
        .uri("/mcp")
        .version(Version::HTTP_10)
        .header("authorization", "Bearer tok")
        .header("host", "127.0.0.1")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    for (name, value) in modern_headers("2026-07-28", "tools/call", Some("orient")) {
        request = request.header(name, value);
    }
    let response = router(fake.clone())
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(fake.calls().len(), 1);
}

// ---------------------------------------------------------------------------
// Origin validation (s10, spec section 2)
// ---------------------------------------------------------------------------

fn router_with_origins(fake: Arc<FakeDispatcher>, origins: &[&str]) -> Router {
    build_router_with(
        fake,
        DispatchGate::new(DISPATCH_PERMITS),
        Arc::new(ClientPolicies::single(
            "tok",
            ConnectionPolicy::agent_only(),
        )),
        vec!["127.0.0.1".to_string(), "localhost".to_string()],
        origins.iter().map(|o| o.to_string()).collect(),
        CancellationToken::new(),
    )
}

/// One `orient` call, with an `Origin` header when given.
async fn call_with_origin(router: &Router, origin: Option<&str>) -> StatusCode {
    let body = modern_body(
        90,
        "tools/call",
        json!({"name": "orient", "arguments": {}}),
        meta("2026-07-28", "t"),
    );
    let mut request = HttpRequest::builder()
        .method("POST")
        .uri("/mcp")
        .header("authorization", "Bearer tok")
        .header("host", "127.0.0.1")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    for (name, value) in modern_headers("2026-07-28", "tools/call", Some("orient")) {
        request = request.header(name, value);
    }
    if let Some(origin) = origin {
        request = request.header("origin", origin);
    }
    // A refusal is plain text, not JSON, so only the status is read.
    router
        .clone()
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap()
        .status()
}

#[tokio::test]
async fn listed_origin_passes() {
    let fake = ok_fake();
    let router = router_with_origins(fake.clone(), &["http://ok.example:8080"]);
    assert_eq!(
        call_with_origin(&router, Some("http://ok.example:8080")).await,
        StatusCode::OK
    );
    assert_eq!(fake.calls().len(), 1);
}

#[tokio::test]
async fn unlisted_origin_is_403_and_never_dispatches() {
    let fake = ok_fake();
    let router = router_with_origins(fake.clone(), &["http://ok.example:8080"]);
    assert_eq!(
        call_with_origin(&router, Some("http://evil.example:8080")).await,
        StatusCode::FORBIDDEN
    );
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn null_origin_is_403() {
    let fake = ok_fake();
    let router = router_with_origins(fake.clone(), &["http://ok.example:8080"]);
    assert_eq!(
        call_with_origin(&router, Some("null")).await,
        StatusCode::FORBIDDEN
    );
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn malformed_origin_is_403() {
    let fake = ok_fake();
    let router = router_with_origins(fake.clone(), &["http://ok.example:8080"]);
    assert_eq!(
        call_with_origin(&router, Some("not a url")).await,
        StatusCode::FORBIDDEN
    );
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn absent_origin_passes() {
    let fake = ok_fake();
    let router = router_with_origins(fake.clone(), &["http://ok.example:8080"]);
    assert_eq!(call_with_origin(&router, None).await, StatusCode::OK);
    assert_eq!(fake.calls().len(), 1);
}

#[tokio::test]
async fn empty_list_refuses_any_present_origin() {
    let fake = ok_fake();
    let router = router_with_origins(fake.clone(), &[]);
    assert_eq!(
        call_with_origin(&router, Some("http://ok.example:8080")).await,
        StatusCode::FORBIDDEN
    );
    assert!(fake.calls().is_empty());
    // No Origin at all is how agents and curl arrive, and stays open.
    assert_eq!(call_with_origin(&router, None).await, StatusCode::OK);
}

// --- shutdown over a real loopback listener (R7) ---------------------------

/// The endpoint served on a loopback port the OS picks, as the daemon serves it:
/// the real router over `fake`, axum on the listener token, rmcp on its own.
/// Only the process-wide connection admission is left out (see [`serve_on`]).
async fn serve_loopback(
    fake: Arc<FakeDispatcher>,
) -> (
    std::net::SocketAddr,
    EndpointShutdown,
    JoinHandle<anyhow::Result<()>>,
) {
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let shutdown = EndpointShutdown::new(gate.clone());
    let app = build_router_with(
        fake,
        gate,
        Arc::new(ClientPolicies::single(
            "tok",
            ConnectionPolicy::agent_only(),
        )),
        vec!["127.0.0.1".to_string()],
        Vec::new(),
        shutdown.rmcp_token(),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(serve_on(listener, app, shutdown.listener_token()));
    (addr, shutdown, task)
}

/// A plain listener proves no certificate. Only tests serve one: `serve_app`
/// always puts TLS in front (g9).
impl Connected<IncomingStream<'_, tokio::net::TcpListener>> for PeerCertificate {
    fn connect_info(_: IncomingStream<'_, tokio::net::TcpListener>) -> Self {
        Self(None)
    }
}

/// A modern `orient` call as the bytes of one HTTP/1.1 request.
fn raw_orient(id: u64, token: &str, extra_headers: &[(&str, &str)]) -> Vec<u8> {
    let body = modern_body(
        id,
        "tools/call",
        json!({"name": "orient", "arguments": {}}),
        meta("2026-07-28", "t"),
    )
    .to_string();
    let mut head = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\
         Content-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\n\
         Content-Length: {}\r\n",
        body.len()
    );
    for (name, value) in modern_headers("2026-07-28", "tools/call", Some("orient")) {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    for (name, value) in extra_headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    format!("{head}\r\n{body}").into_bytes()
}

/// A modern `orient` call written as raw HTTP/1.1 on its own connection, read
/// to EOF. Returns the status code and the body, which is not parsed, because a
/// cut-short call answers plain text.
fn spawn_raw_call(addr: std::net::SocketAddr, id: u64) -> JoinHandle<(u16, String)> {
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(&raw_orient(id, "tok", &[("Connection", "close")]))
            .await
            .unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let raw = String::from_utf8_lossy(&raw).into_owned();
        let (head, body) = raw
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("no HTTP head: {raw:?}"));
        let status = head
            .split(' ')
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("no status line: {head:?}"));
        (status, body.to_string())
    })
}

#[tokio::test]
async fn call_finishing_inside_the_drain_gets_its_result() {
    let (fake, release) = FakeDispatcher::holding();
    let (addr, shutdown, serve) = serve_loopback(fake.clone()).await;
    let call = spawn_raw_call(addr, 40);
    until("the held call", || fake.calls().len() == 1).await;

    let stopper = shutdown.clone();
    let stop = tokio::spawn(async move {
        stopper
            .stop(serve, Duration::from_secs(5), Duration::from_secs(5))
            .await
    });
    // Shutdown has begun: no new call is admitted and axum stops accepting.
    until("shutdown to begin", || {
        !shutdown.gate().admitting() && shutdown.listener_token().is_cancelled()
    })
    .await;
    // Long enough for anything that answers the waiting call early to do so;
    // the 200 below can only follow the release, since the fake holds until then.
    tokio::time::sleep(Duration::from_millis(100)).await;

    // The dispatch ends inside the drain, so its client gets the result.
    release.add_permits(1);
    let (status, body) = tokio::time::timeout(Duration::from_secs(5), call)
        .await
        .expect("the call was answered")
        .unwrap();
    assert_eq!(status, 200, "{body}");
    let value: Value = serde_json::from_str(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
    assert_eq!(value["id"], json!(40), "{value}");
    assert_ne!(value["result"]["isError"], json!(true), "{value}");
    assert_eq!(envelope(&value["result"])["data"]["held"], json!(true));
    assert_eq!(fake.completed(), 1);

    tokio::time::timeout(Duration::from_secs(10), stop)
        .await
        .expect("shutdown finished")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn call_still_running_at_the_drain_bound_is_cut_short() {
    let (fake, _release) = FakeDispatcher::holding();
    let (addr, shutdown, serve) = serve_loopback(fake.clone()).await;
    let call = spawn_raw_call(addr, 41);
    until("the held call", || fake.calls().len() == 1).await;

    // The dispatch never ends: the drain gives up at its bound, rmcp stops
    // waiting, and the serve task still stops inside its own bound.
    let started = std::time::Instant::now();
    shutdown
        .stop(serve, Duration::from_millis(200), Duration::from_secs(5))
        .await
        .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "shutdown took {:?}",
        started.elapsed()
    );
    let (status, body) = tokio::time::timeout(Duration::from_secs(5), call)
        .await
        .expect("the call was answered")
        .unwrap();
    // rmcp's own answer to a request it stopped waiting on: plain text, not
    // JSON-RPC, so the client cannot tell whether the call took effect.
    assert_eq!(status, 500, "{body}");
    assert!(body.contains("empty response"), "{body}");
    assert_eq!(fake.completed(), 0);
}

#[tokio::test]
async fn admission_stops_when_shutdown_is_requested() {
    // The daemon's shutdown signal stands in as a token here: the watcher must
    // flip admission as soon as it fires, not when the Unix listener has
    // finished its own shutdown.
    let fake = ok_fake();
    let gate = DispatchGate::new(DISPATCH_PERMITS);
    let router = router_with(fake.clone(), gate.clone(), ConnectionPolicy::agent_only());
    let requested = CancellationToken::new();
    let watcher = stop_admitting_when(gate.clone(), requested.clone().cancelled_owned());

    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        gate.admitting(),
        "admission stopped before shutdown was requested"
    );

    requested.cancel();
    tokio::time::timeout(Duration::from_secs(5), watcher)
        .await
        .expect("the watcher ended")
        .unwrap();
    let value = call_tool(&router, 42, "orient", json!({})).await;
    assert_eq!(
        envelope(&value["result"])["error_code"],
        json!("MCP_SHUTTING_DOWN")
    );
    assert!(fake.calls().is_empty(), "{:?}", fake.calls());

    // The later stop_admitting in the stop sequence is harmless.
    gate.stop_admitting();
    assert!(!gate.admitting());
}

// ---------------------------------------------------------------------------
// One credential per client (s11)
// ---------------------------------------------------------------------------

/// An endpoint with provisioning and two clients: `alpha` reads, `beta`
/// provisions.
fn two_client_router(fake: Arc<FakeDispatcher>) -> Router {
    let set = ClientSet::from_entries(vec![
        ("alpha".into(), ClientTier::Read, "alpha-token".into()),
        ("beta".into(), ClientTier::Provision, "beta-token".into()),
    ])
    .with_default_db("alpha", "alpha_kg")
    .with_default_db("beta", "beta_kg");
    build_router_with(
        fake,
        DispatchGate::new(DISPATCH_PERMITS),
        Arc::new(
            ClientPolicies::new(set, &AccountSet::default(), &provisioned_policy(), None).unwrap(),
        ),
        vec!["127.0.0.1".to_string(), "localhost".to_string()],
        Vec::new(),
        CancellationToken::new(),
    )
}

#[tokio::test]
async fn each_credential_dispatches_under_its_own_policy() {
    let fake = ok_fake();
    let router = two_client_router(fake.clone());
    call_tool_as(&router, "Bearer alpha-token", 90, "orient", json!({})).await;
    call_tool_as(&router, "Bearer beta-token", 91, "orient", json!({})).await;
    let calls = fake.calls();
    assert_eq!(calls.len(), 2, "{calls:?}");
    let alpha = &calls[0].1;
    assert!(!alpha.allow_provisioning, "{alpha:?}");
    assert_eq!(alpha.caller.as_deref(), Some("alpha"));
    let mut beta_want = provisioned_policy();
    beta_want.caller = Some("beta".into());
    assert_eq!(calls[1].1, beta_want);
}

#[tokio::test]
async fn each_credential_carries_its_own_default_database() {
    let fake = ok_fake();
    let router = two_client_router(fake.clone());
    call_tool_as(&router, "Bearer alpha-token", 92, "orient", json!({})).await;
    call_tool_as(&router, "Bearer beta-token", 93, "orient", json!({})).await;
    call_tool_as(
        &router,
        "Bearer alpha-token",
        94,
        "orient",
        json!({"db": "other_kg"}),
    )
    .await;
    let calls = fake.calls();
    assert_eq!(
        calls[0].0,
        DbTarget {
            named: None,
            client_default: Some("alpha_kg".into()),
            account: None,
            no_endpoint_default: false,
        }
    );
    assert_eq!(
        calls[1].0,
        DbTarget {
            named: None,
            client_default: Some("beta_kg".into()),
            account: None,
            no_endpoint_default: false,
        }
    );
    assert_eq!(
        calls[2].0,
        DbTarget {
            named: Some("other_kg".into()),
            client_default: Some("alpha_kg".into()),
            account: None,
            no_endpoint_default: false,
        }
    );
}

#[tokio::test]
async fn a_credential_without_a_default_names_none() {
    let fake = ok_fake();
    let router = router(fake.clone());
    call_tool(&router, 95, "orient", json!({})).await;
    assert_eq!(fake.calls()[0].0, DbTarget::default());
}

#[tokio::test]
async fn a_call_is_held_to_its_accounts_database_through_the_real_router() {
    // The production router end to end (s34): the account reaches the pool
    // lookup, and the lookup knows which databases are owned. Both calls name
    // a database nobody serves, so even a broken wire shows as a different
    // refusal and nothing is ever connected to.
    let set = ClientSet::from_entries(vec![
        ("alpha".into(), ClientTier::Read, "alpha-token".into()),
        ("beta".into(), ClientTier::Read, "beta-token".into()),
    ])
    .with_account("alpha", "alpha")
    .with_default_db("alpha", "alpha_kb");
    let accounts = AccountSet::from_entries(&[("alpha", "alpha", "pw-alpha")]);
    let clients =
        ClientPolicies::new(set, &accounts, &ConnectionPolicy::agent_only(), None).unwrap();
    let router = build_router(
        HadesConfig::with_database("endpoint_kb"),
        DispatchGate::new(DISPATCH_PERMITS),
        Arc::new(clients),
        vec!["127.0.0.1".to_string(), "localhost".to_string()],
        Vec::new(),
        &["alpha_kb".to_string()],
        CancellationToken::new(),
    )
    .unwrap();
    // `alpha_kb` is on --mcp-dbs here, yet beta's refusal does not list it.
    for (token, want) in [
        (
            "Bearer alpha-token",
            "database 'other_kb' is not held for this client (held: alpha_kb)",
        ),
        (
            "Bearer beta-token",
            "database 'other_kb' is not served by this endpoint (served: endpoint_kb)",
        ),
    ] {
        let reply = call_tool_as(&router, token, 96, "orient", json!({"db": "other_kb"})).await;
        let text = format!("{reply:?}");
        assert!(text.contains(want), "{text}");
        assert!(!text.contains("pw-alpha"), "{text}");
    }
}

#[tokio::test]
async fn an_unknown_credential_is_401_and_never_dispatched() {
    let fake = ok_fake();
    let router = two_client_router(fake.clone());
    let response = router
        .clone()
        .oneshot(
            HttpRequest::builder()
                .method("POST")
                .uri("/mcp")
                .header("authorization", "Bearer gamma-token")
                .header("host", "127.0.0.1")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        response.headers().get("www-authenticate").unwrap(),
        "Bearer"
    );
    let bytes = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    assert_eq!(&bytes[..], b"missing or invalid bearer token\n");
    assert!(fake.calls().is_empty());
}

// ---------------------------------------------------------------------------
// The workspace tools (g8)
// ---------------------------------------------------------------------------

/// A workspace id of the shape the store hands out.
const WS: &str = "0123456789abcdef";

/// `laptop` is a person who owns `database`, `reader` is its agent and `guest`
/// has no account. They are read from a clients file and a password folder, as
/// the daemon reads them, so no test runs on a client that no file can give.
fn workspace_clients(database: &str) -> Arc<ClientPolicies> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let password = dir.path().join("laptop-login.password");
    std::fs::write(&password, "pw-laptop-login\n").unwrap();
    std::fs::set_permissions(&password, std::fs::Permissions::from_mode(0o640)).unwrap();
    let entry = |name: &str, rest: &str| {
        let hash: String = Sha256::digest(format!("{name}-token"))
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        format!("  - name: {name}\n    tier: read\n    token_sha256: {hash}\n{rest}")
    };
    let account = format!("    arango_user: laptop-login\n    default_db: {database}\n");
    let body = [
        entry("laptop", &account),
        entry("reader", "    agent_of: laptop\n"),
        entry("guest", ""),
    ]
    .concat();
    let file = dir.path().join("mcp-clients.yaml");
    std::fs::write(&file, format!("clients:\n{body}")).unwrap();
    let set = ClientSet::load(&file).unwrap();
    let accounts = AccountSet::load(&set, Some(dir.path()), false).unwrap();
    Arc::new(ClientPolicies::new(set, &accounts, &ConnectionPolicy::agent_only(), None).unwrap())
}

fn workspace_router(dispatcher: Arc<dyn Dispatcher>, clients: Arc<ClientPolicies>) -> Router {
    build_router_with(
        dispatcher,
        DispatchGate::new(DISPATCH_PERMITS),
        clients,
        vec!["127.0.0.1".to_string()],
        Vec::new(),
        CancellationToken::new(),
    )
}

/// `a` with the fields of `b` added.
fn joined(a: &Value, b: &Value) -> Value {
    let mut all = a.clone();
    let fields = b.as_object().unwrap().clone();
    all.as_object_mut().unwrap().extend(fields);
    all
}

/// One call of a workspace tool, and the command it builds.
struct WorkspaceCall {
    tool: &'static str,
    arguments: Value,
    frame: Value,
}

/// A call of each workspace tool with every argument it takes but `db`. An
/// argument has the name of its operation's field, so the operation is the
/// arguments and the `op` tag.
fn workspace_calls() -> Vec<WorkspaceCall> {
    let entry = format!("{WS}-1");
    let envelope = json!({"request_id": "r1", "label": "a-model"});
    let on = |rest: Value| joined(&json!({"workspace": WS}), &rest);
    [
        ("workspace_list", "read", "list", json!({"discarded": true})),
        (
            "workspace_state",
            "read",
            "state",
            on(json!({"kinds": ["pin", "note"], "removed": true, "after": 7, "limit": 20})),
        ),
        (
            "workspace_history",
            "read",
            "history",
            on(json!({"after": 8, "limit": 30})),
        ),
        (
            "workspace_create",
            "write",
            "create",
            json!({"name": "n", "purpose": "p"}),
        ),
        (
            "workspace_rename",
            "write",
            "rename",
            on(json!({"name": "m", "purpose": "q"})),
        ),
        (
            "workspace_add",
            "write",
            "add",
            on(json!({"entries": [
                {"kind": "item", "target": "documents/a", "excerpt": "e"},
                {"kind": "pin", "target": "documents/b", "note": "look"},
                {"kind": "note", "text": "t", "on": entry},
            ]})),
        ),
        (
            "workspace_change",
            "write",
            "change",
            on(
                json!({"entry": entry, "revision": 3, "excerpt": "e", "note": "n",
                "seen": false, "text": "t"}),
            ),
        ),
        (
            "workspace_remove",
            "write",
            "remove",
            on(json!({"entry": entry, "revision": 4})),
        ),
        ("workspace_discard", "write", "discard", on(json!({}))),
        ("workspace_restore", "write", "restore", on(json!({}))),
        ("workspace_delete", "decide", "delete", on(json!({}))),
        (
            "workspace_proposals",
            "read",
            "proposals",
            json!({"status": "declined", "workspace": WS, "after": format!("{WS}-p2"), "limit": 5}),
        ),
        (
            "workspace_commit",
            "decide",
            "commit",
            json!({"proposal": format!("{WS}-p1"), "revision": 1}),
        ),
        (
            "workspace_decline",
            "decide",
            "decline",
            json!({"proposal": format!("{WS}-p1"), "revision": 1, "reason": "no"}),
        ),
        (
            "workspace_retract",
            "decide",
            "retract",
            json!({"proposal": format!("{WS}-p1"), "revision": 2}),
        ),
    ]
    .into_iter()
    .map(|(tool, command, op, own)| {
        let operation = joined(&json!({"op": op}), &own);
        let (arguments, params) = if command == "read" {
            (own, json!({"operation": operation}))
        } else {
            (
                joined(&envelope, &own),
                joined(&envelope, &json!({"operation": operation})),
            )
        };
        WorkspaceCall {
            tool,
            arguments,
            frame: json!({"command": format!("workspace.{command}"), "params": params}),
        }
    })
    .chain(draft_calls())
    .collect()
}

/// The two draft tools, a call for each kind. Their arguments are flat, and the
/// draft of the command holds them.
fn draft_calls() -> Vec<WorkspaceCall> {
    let entry = format!("{WS}-1");
    let node = json!({
        "graph": "notes", "label": "Claim", "text": "t",
        "is": [{"text": "a claim", "entry": entry}], "is_not": [{"text": "a proof", "entry": null}],
        "evidence": [entry], "links": [{"to": "documents/a", "relation": "found_in", "text": "l"}],
        "inferred": true, "rationale": "r",
    });
    let edge = json!({
        "graph": "notes", "from": "documents/a", "to": "documents/b", "relation": "matches",
        "text": "t", "evidence": [entry], "inferred": false, "rationale": "r",
    });
    let target = [
        ("workspace_propose", "propose", json!({"workspace": WS})),
        (
            "workspace_revise",
            "revise",
            json!({"proposal": format!("{WS}-p1"), "revision": 1}),
        ),
    ];
    let mut calls = Vec::new();
    for (tool, op, names) in target {
        for (kind, draft) in [("node", &node), ("edge", &edge)] {
            let envelope = json!({"request_id": "r1", "sender_label": "a-model"});
            let arguments = joined(&joined(&envelope, &names), draft);
            let arguments = joined(&arguments, &json!({"kind": kind}));
            let tagged = joined(draft, &json!({"kind": kind}));
            let operation = joined(
                &joined(&names, &json!({"op": op})),
                &json!({"draft": tagged}),
            );
            calls.push(WorkspaceCall {
                tool,
                arguments,
                frame: json!({"command": "workspace.write", "params": {
                    "request_id": "r1", "label": "a-model", "operation": operation,
                }}),
            });
        }
    }
    calls
}

#[tokio::test]
async fn a_person_and_its_agent_dispatch_as_two_callers_on_one_database() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone(), workspace_clients("laptop_kb"));
    for (id, token) in [(200, "Bearer laptop-token"), (201, "Bearer reader-token")] {
        call_tool_as(&router, token, id, "workspace_list", json!({})).await;
    }
    let calls = fake.calls();
    assert_eq!(calls.len(), 2, "{calls:?}");
    for (target, policy, _) in &calls {
        assert_eq!(target.named, None);
        assert_eq!(target.client_default.as_deref(), Some("laptop_kb"));
        assert_eq!(target.account.as_ref().unwrap().user, "laptop-login");
        assert_eq!(policy.acts_for.as_deref(), Some("laptop"));
    }
    let who = |call: &Call| (call.1.caller.clone(), call.1.role, call.1.workspace);
    assert_eq!(
        who(&calls[0]),
        (
            Some("laptop".into()),
            CallerRole::Person,
            WorkspaceGrant::Decide
        )
    );
    assert_eq!(
        who(&calls[1]),
        (
            Some("reader".into()),
            CallerRole::Agent,
            WorkspaceGrant::Write
        )
    );
}

#[tokio::test]
async fn a_guest_reads_with_the_shared_grant() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone(), workspace_clients("laptop_kb"));
    call_tool_as(
        &router,
        "Bearer guest-token",
        202,
        "workspace_list",
        json!({}),
    )
    .await;
    let calls = fake.calls();
    assert_eq!(calls.len(), 1, "{calls:?}");
    let (target, policy, frame) = &calls[0];
    assert_eq!(target, &DbTarget::default());
    assert_eq!(policy.caller.as_deref(), Some("guest"));
    assert_eq!(policy.acts_for, None);
    assert_eq!(
        (policy.role, policy.workspace),
        (CallerRole::Shared, WorkspaceGrant::Read)
    );
    assert_eq!(frame["command"], "workspace.read");
}

#[tokio::test]
async fn each_workspace_tool_builds_its_command() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone(), workspace_clients("laptop_kb"));
    let calls = workspace_calls();

    // The table names every workspace tool there is, with every argument.
    let mut listed: Vec<(String, Vec<String>)> = HadesMcpServer::tool_router()
        .list_all()
        .into_iter()
        .filter(|tool| tool.name.starts_with("workspace_"))
        .map(|tool| {
            let schema = serde_json::to_value(&tool.input_schema).unwrap();
            let properties = schema["properties"].as_object().unwrap();
            let mut names: Vec<String> = properties.keys().cloned().collect();
            names.sort();
            (tool.name.to_string(), names)
        })
        .collect();
    // A draft tool has two calls, one for each kind, and takes the arguments
    // of both.
    let mut named: std::collections::BTreeMap<String, std::collections::BTreeSet<String>> =
        Default::default();
    for call in &calls {
        let with_db = joined(&call.arguments, &json!({"db": "x"}));
        let names = with_db.as_object().unwrap().keys().cloned();
        named
            .entry(call.tool.to_string())
            .or_default()
            .extend(names);
    }
    let table: Vec<(String, Vec<String>)> = named
        .into_iter()
        .map(|(tool, names)| (tool, names.into_iter().collect()))
        .collect();
    listed.sort();
    assert_eq!(listed, table);
    assert_eq!(table.len(), 17);

    for (i, call) in calls.iter().enumerate() {
        let arguments = joined(&call.arguments, &json!({"db": "named_kb"}));
        let id = 210 + i as u64;
        let reply = call_tool_as(&router, "Bearer reader-token", id, call.tool, arguments).await;
        assert_ne!(
            reply["result"]["isError"],
            json!(true),
            "{}: {reply}",
            call.tool
        );
        let recorded = fake.calls();
        assert_eq!(recorded.len(), i + 1, "{}: {reply}", call.tool);
        let (target, _, frame) = &recorded[i];
        assert_eq!(frame, &call.frame, "{}", call.tool);
        // The lookup holds the name to the caller's own database, so each tool
        // has to hand it over.
        assert_eq!(target.named.as_deref(), Some("named_kb"), "{}", call.tool);
        // The service parses the same frame and the store checks the same shape.
        match serde_json::from_value::<DaemonCommand>(frame.clone()).unwrap() {
            DaemonCommand::WorkspaceRead(request) => request.check(),
            DaemonCommand::WorkspaceWrite(request) => request.check(),
            DaemonCommand::WorkspaceDecide(request) => request.check(),
            other => panic!("{}: {other:?}", call.tool),
        }
        .unwrap_or_else(|e| panic!("{}: {e}", call.tool));
    }
}

#[tokio::test]
async fn a_workspace_argument_left_out_takes_its_stated_default() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone(), workspace_clients("laptop_kb"));
    let entry = format!("{WS}-1");
    let cases = [
        (
            "workspace_list",
            json!({}),
            json!({"op": "list", "discarded": false}),
        ),
        (
            "workspace_state",
            json!({"workspace": WS}),
            json!({"op": "state", "workspace": WS, "kinds": [], "removed": false,
                "after": null, "limit": null}),
        ),
        (
            "workspace_history",
            json!({"workspace": WS}),
            json!({"op": "history", "workspace": WS, "after": null, "limit": null}),
        ),
        (
            "workspace_create",
            json!({"request_id": "r1", "name": "n"}),
            json!({"op": "create", "name": "n", "purpose": ""}),
        ),
        (
            "workspace_rename",
            json!({"request_id": "r1", "workspace": WS, "purpose": "p"}),
            json!({"op": "rename", "workspace": WS, "name": null, "purpose": "p"}),
        ),
        (
            "workspace_change",
            json!({"request_id": "r1", "workspace": WS, "entry": entry, "revision": 1,
                "seen": true}),
            json!({"op": "change", "workspace": WS, "entry": entry, "revision": 1,
                "excerpt": null, "note": null, "seen": true, "text": null}),
        ),
        (
            "workspace_proposals",
            json!({}),
            json!({"op": "proposals", "status": "pending", "workspace": null, "after": null,
                "limit": null}),
        ),
        (
            "workspace_propose",
            json!({"request_id": "r1", "workspace": WS, "kind": "node", "label": "Claim"}),
            json!({"op": "propose", "workspace": WS, "draft": {"kind": "node", "graph": "notes",
                "label": "Claim", "text": "", "is": [], "is_not": [], "evidence": [],
                "links": [], "inferred": false, "rationale": null}}),
        ),
    ];
    for (i, (tool, arguments, operation)) in cases.into_iter().enumerate() {
        let id = 230 + i as u64;
        let reply = call_tool_as(&router, "Bearer reader-token", id, tool, arguments).await;
        let recorded = fake.calls();
        assert_eq!(recorded.len(), i + 1, "{tool}: {reply}");
        let params = &recorded[i].2["params"];
        assert_eq!(params["operation"], operation, "{tool}");
        assert_eq!(params.get("label").unwrap_or(&Value::Null), &Value::Null);
    }
}

#[tokio::test]
async fn no_tool_argument_can_name_the_caller() {
    // The argument types do not refuse an unknown name, as on every other tool:
    // it is dropped, and the frame is the one without it.
    let fake = ok_fake();
    let router = workspace_router(fake.clone(), workspace_clients("laptop_kb"));
    let person = json!({"name": "laptop", "role": "person", "user": "laptop"});
    let claims = json!({
        "caller": person, "role": "person", "user": "laptop", "acts_for": "laptop",
        "agent_of": "laptop", "arango_user": "root", "account": "root", "session": "admin",
    });
    for (i, call) in workspace_calls().iter().enumerate() {
        let arguments = joined(&call.arguments, &claims);
        let id = 240 + i as u64;
        let reply = call_tool_as(&router, "Bearer reader-token", id, call.tool, arguments).await;
        let recorded = fake.calls();
        assert_eq!(recorded.len(), i + 1, "{}: {reply}", call.tool);
        let (target, policy, frame) = &recorded[i];
        assert_eq!(frame, &call.frame, "{}", call.tool);
        assert_eq!(target.account.as_ref().unwrap().user, "laptop-login");
        let stamp = serde_json::to_value(policy.caller_stamp()).unwrap();
        assert_eq!(
            stamp,
            json!({"name": "reader", "role": "agent", "user": "laptop"}),
            "{}",
            call.tool
        );
        assert_eq!(policy.workspace, WorkspaceGrant::Write);
    }

    // An entry's type does refuse one, so nothing is sent at all.
    let before = fake.calls().len();
    let entry = json!({"kind": "note", "text": "t", "caller": person});
    let arguments = json!({"request_id": "r1", "workspace": WS, "entries": [entry]});
    let reply = call_tool_as(
        &router,
        "Bearer reader-token",
        260,
        "workspace_add",
        arguments,
    )
    .await;
    assert!(
        reply.to_string().contains("unknown field `caller`"),
        "{reply}"
    );
    assert_eq!(fake.calls().len(), before);
}

#[tokio::test]
async fn each_workspace_tool_is_held_to_the_callers_own_database() {
    // The production router: the lookup refuses the name before it opens
    // anything. Were it to let one through, the sockets named here do not
    // exist and nothing falls back from them, so no database is reached.
    let nowhere = tempfile::tempdir().unwrap();
    let socket = |name: &str| Some(nowhere.path().join(name).display().to_string());
    let mut config = HadesConfig::with_database("endpoint_kb");
    config.database.sockets.readonly = socket("ro.sock");
    config.database.sockets.readwrite = socket("rw.sock");
    config.database.sockets.fallback = false;
    let router = build_router(
        config,
        DispatchGate::new(DISPATCH_PERMITS),
        workspace_clients("laptop_kb"),
        vec!["127.0.0.1".to_string()],
        Vec::new(),
        &[],
        CancellationToken::new(),
    )
    .unwrap();
    for call in workspace_calls() {
        let arguments = joined(&call.arguments, &json!({"db": "other_kb"}));
        for token in ["Bearer laptop-token", "Bearer reader-token"] {
            let reply = call_tool_as(&router, token, 261, call.tool, arguments.clone()).await;
            assert_eq!(
                reply["result"]["content"][0]["text"],
                json!("database 'other_kb' is not held for this client (held: laptop_kb)"),
                "{}: {reply}",
                call.tool
            );
        }
    }
}

#[tokio::test]
async fn a_field_of_the_other_kind_is_refused_before_dispatch() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone(), workspace_clients("laptop_kb"));
    let base = json!({"request_id": "r1", "workspace": WS});
    let edge = json!({"kind": "edge", "from": "documents/a", "to": "documents/b",
        "relation": "matches"});
    let node = json!({"kind": "node", "label": "Claim"});
    for (i, (arguments, wanted)) in [
        (
            joined(&edge, &json!({"is": [{"text": "x"}]})),
            "a draft of kind edge holds no is",
        ),
        (
            joined(&edge, &json!({"label": "x"})),
            "a draft of kind edge holds no label",
        ),
        (
            joined(&node, &json!({"relation": "matches"})),
            "a draft of kind node holds no relation",
        ),
        (
            json!({"kind": "field", "label": "x"}),
            "kind is node or edge, not 'field'",
        ),
        (
            json!({"kind": "node"}),
            "a draft of kind node: missing field `label`",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        for tool in ["workspace_propose", "workspace_revise"] {
            let mut arguments = joined(&base, &arguments);
            if tool == "workspace_revise" {
                arguments.as_object_mut().unwrap().remove("workspace");
                arguments["proposal"] = json!(format!("{WS}-p1"));
                arguments["revision"] = json!(1);
            }
            let id = 280 + i as u64;
            let reply = call_tool_as(&router, "Bearer reader-token", id, tool, arguments).await;
            assert_eq!(reply["result"]["isError"], json!(true), "{reply}");
            let refusal = envelope(&reply["result"]);
            assert_eq!(refusal["error_code"], "INVALID_PARAMS", "{refusal}");
            assert_eq!(refusal["error"], wanted, "{tool}");
            assert!(directive_phrases(wanted).is_empty());
        }
    }
    assert!(fake.calls().is_empty(), "{:?}", fake.calls());
}

#[test]
fn the_workspace_texts_state_the_limits_of_the_code() {
    use hades_core::workspace::{
        LIST_MAX, MAX_ADD, MAX_DRAFT_BYTES, MAX_EVIDENCE, MAX_EVIDENCE_BYTES, MAX_LABEL_BYTES,
        MAX_LINE_BYTES, MAX_LINKS, MAX_LIVE_ENTRIES, MAX_NAME_BYTES, MAX_NODE_LABEL_BYTES,
        MAX_PENDING_PROPOSALS, MAX_PURPOSE_BYTES, MAX_REPLY_BYTES, MAX_REQUEST_BYTES,
        MAX_STATEMENTS, MAX_TEXT_BYTES, PAGE_DEFAULT, PAGE_MAX, STATE_PROPOSALS,
    };
    let tools = HadesMcpServer::tool_router().list_all();
    let find = |name: &str| tools.iter().find(|tool| tool.name == name).unwrap();
    let reply = format!("ends early at {} MiB", MAX_REPLY_BYTES / (1024 * 1024));
    let page = format!("(default {PAGE_DEFAULT}, most {PAGE_MAX})");
    for (tool, wanted) in [
        ("workspace_list", format!("At most {LIST_MAX},")),
        ("workspace_list", reply.clone()),
        ("workspace_state", page.clone()),
        ("workspace_state", reply.clone()),
        ("workspace_history", page.clone()),
        ("workspace_history", reply.clone()),
        ("workspace_add", format!("Adds 1 to {MAX_ADD} entries")),
        ("workspace_add", format!("more than {MAX_ADD} entries")),
        (
            "workspace_add",
            format!("over {} KiB", MAX_REQUEST_BYTES / 1024),
        ),
        (
            "workspace_add",
            format!("pass {MAX_LIVE_ENTRIES} live entries"),
        ),
        ("workspace_proposals", page.clone()),
        ("workspace_proposals", reply.clone()),
        (
            "workspace_propose",
            format!("up to {MAX_EVIDENCE} entry ids"),
        ),
        (
            "workspace_propose",
            format!("a draft over {} KiB", MAX_DRAFT_BYTES / 1024),
        ),
        (
            "workspace_propose",
            format!("evidence over {} KiB", MAX_EVIDENCE_BYTES / 1024),
        ),
        (
            "workspace_propose",
            format!("{MAX_PENDING_PROPOSALS} pending proposals"),
        ),
        ("workspace_decline", format!("up to {MAX_LINE_BYTES} bytes")),
        (
            "workspace_state",
            format!("up to {STATE_PROPOSALS} pending proposals"),
        ),
    ] {
        let text = find(tool).description.as_deref().unwrap_or_default();
        assert!(text.contains(&wanted), "{tool}: no '{wanted}' in: {text}");
    }
    // A staged delete has no size at which it is refused.
    let delete = find("workspace_delete").description.as_deref().unwrap();
    assert!(delete.contains("finished is false"), "{delete}");
    assert!(!delete.contains("33554432"), "{delete}");
    for (tool, argument, wanted) in [
        (
            "workspace_propose",
            "label",
            format!("1 to {MAX_NODE_LABEL_BYTES} bytes"),
        ),
        (
            "workspace_propose",
            "sender_label",
            format!("at most {MAX_LABEL_BYTES} bytes"),
        ),
        (
            "workspace_propose",
            "is",
            format!("up to {MAX_STATEMENTS} statements"),
        ),
        (
            "workspace_propose",
            "links",
            format!("Up to {MAX_LINKS} edges"),
        ),
        (
            "workspace_propose",
            "rationale",
            format!("up to {MAX_LINE_BYTES} bytes"),
        ),
        (
            "workspace_state",
            "limit",
            format!("1 to {PAGE_MAX} (default {PAGE_DEFAULT})"),
        ),
        (
            "workspace_history",
            "limit",
            format!("1 to {PAGE_MAX} (default {PAGE_DEFAULT})"),
        ),
        (
            "workspace_create",
            "label",
            format!("at most {MAX_LABEL_BYTES} bytes"),
        ),
        (
            "workspace_create",
            "name",
            format!("1 to {MAX_NAME_BYTES} bytes"),
        ),
        (
            "workspace_rename",
            "name",
            format!("1 to {MAX_NAME_BYTES} bytes"),
        ),
        (
            "workspace_create",
            "purpose",
            format!("at most {MAX_PURPOSE_BYTES} bytes"),
        ),
        (
            "workspace_rename",
            "purpose",
            format!("at most {MAX_PURPOSE_BYTES} bytes"),
        ),
        (
            "workspace_change",
            "excerpt",
            format!("at most {MAX_TEXT_BYTES} bytes"),
        ),
        (
            "workspace_change",
            "note",
            format!("at most {MAX_TEXT_BYTES} bytes"),
        ),
        (
            "workspace_change",
            "text",
            format!("1 to {MAX_TEXT_BYTES} bytes"),
        ),
    ] {
        let schema = serde_json::to_value(&find(tool).input_schema).unwrap();
        let text = schema["properties"][argument]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(
            text.contains(&wanted),
            "{tool}.{argument}: no '{wanted}' in: {text}"
        );
    }
}

/// The error code and the text a caller over MCP is refused with: the tool, the
/// real dispatcher and the real service, over a database that gives `answers`
/// in order. `own` is the user's database in the clients file. The pool's is
/// always `fixture`.
async fn workspace_refusal(
    own: &str,
    client: &str,
    tool: &str,
    arguments: Value,
    answers: Vec<cursor_mock::Reply>,
) -> (String, String) {
    let mock = cursor_mock::Mock::new(answers).await;
    let clients = workspace_clients(own);
    let cache = PoolCache::new(HadesConfig::with_database("endpoint_kb"), &[], Vec::new())
        .unwrap()
        .with_owned(clients.owned_databases());
    let entry: DbEntry = (
        Arc::new(HadesConfig::with_database("fixture")),
        Arc::new(mock.pool.clone()),
    );
    // Both logins find their pool here, so no call ever opens another.
    cache.pools.write().await.extend([
        ((Some("laptop-login".into()), own.into()), entry.clone()),
        ((None, "endpoint_kb".into()), entry),
    ]);
    let dispatcher = ArangoDispatcher {
        pools: Arc::new(cache),
    };
    let router = workspace_router(Arc::new(dispatcher), clients);
    let token = format!("Bearer {client}-token");
    let reply = call_tool_as(&router, &token, 270, tool, arguments).await;
    assert_eq!(reply["result"]["isError"], json!(true), "{tool}: {reply}");
    let refusal = envelope(&reply["result"]);
    let field = |name: &str| {
        refusal[name]
            .as_str()
            .unwrap_or_else(|| panic!("{tool}: no {name} in {reply}"))
            .to_string()
    };
    (field("error_code"), field("error"))
}

/// Every refusal of the workspace operations, each from the code that makes it
/// and each held to the words that tell it from any other failure.
async fn workspace_refusals() -> Vec<String> {
    use cursor_mock::Reply;

    const REUSED_ID: &str = "request_id 'r1' was used by this credential with a different payload";
    const STALE: &str = "is at revision 2, not 1";
    const BAD_KEY: &str = "'entries[0].target': the document key \"..\" was refused because it is a relative path segment";

    fn error(status: u16, number: u32, message: &str) -> Reply {
        Reply {
            status,
            body: json!({"error": true, "code": status, "errorNum": number,
                "errorMessage": message}),
            gate: None,
        }
    }
    fn rows(rows: Value) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }
    /// The answers of a transaction: it begins, the request has no event yet,
    /// and `then` follows.
    fn transaction(then: Vec<Reply>) -> Vec<Reply> {
        let begun = Reply::page(json!({"result": {"id": "123", "status": "running"}}));
        [begun, rows(json!([]))].into_iter().chain(then).collect()
    }
    /// An `add` asks for its event once before the transaction.
    fn add_transaction(then: Vec<Reply>) -> Vec<Reply> {
        let mut answers = vec![error(404, 1202, "document not found")];
        answers.extend(transaction(then));
        answers
    }
    let held = |discarded: bool, live: u64| {
        rows(json!([{
            "_key": WS, "format": 1, "name": "n", "purpose": "", "discarded": discarded,
            "created_by": {"name": "laptop", "role": "person", "user": "laptop"},
            "created_at": "t0", "updated_at": "t0", "entry_seq": 7, "live_entries": live,
            "event_seq": 9, "last_event_hash": "h",
        }]))
    };
    let pin = |removed: bool| rows(json!([{"kind": "pin", "revision": 2, "removed": removed}]));

    let entry = format!("{WS}-1");
    let write = |rest: Value| joined(&json!({"request_id": "r1", "workspace": WS}), &rest);
    let add = |entries: Value| write(json!({"entries": entries}));
    let change = |rest: Value| joined(&write(json!({"entry": entry, "revision": 2})), &rest);
    let discard = || write(json!({}));
    let note = json!({"kind": "note", "text": "t"});
    let big = json!({"kind": "note", "text": "x".repeat(12_000)});
    let item = |target: &str| json!([{"kind": "item", "target": target}]);

    // By the agent, which holds every write. (tool, arguments, answers, words)
    let by_agent: Vec<(&str, Value, Vec<Reply>, &str)> = vec![
        // What a call's own bytes show: no answer, because none is asked for.
        (
            "workspace_rename",
            discard(),
            vec![],
            "and this call names neither",
        ),
        (
            "workspace_propose",
            write(json!({"kind": "node", "label": " "})),
            vec![],
            "'draft.label': 1 to 200 bytes",
        ),
        (
            "workspace_propose",
            write(json!({"kind": "node", "label": "l", "inferred": true})),
            vec![],
            "an inferred draft holds a rationale",
        ),
        (
            "workspace_propose",
            write(json!({"kind": "node", "label": "l",
                "is": [{"text": "t", "entry": entry}]})),
            vec![],
            "is not in this draft's evidence",
        ),
        (
            "workspace_propose",
            write(
                json!({"kind": "edge", "from": "tasks/a", "to": "documents/b",
                "relation": "r"}),
            ),
            vec![],
            "collection 'tasks' is not in graph 'notes'",
        ),
        (
            "workspace_propose",
            write(json!({"kind": "node", "label": "l", "evidence": [entry, entry]})),
            vec![],
            "at most 10 entries, each named once",
        ),
        (
            "workspace_add",
            add(json!([])),
            vec![],
            "1 to 100 entries in one call, got 0",
        ),
        (
            "workspace_add",
            add(json!(vec![big.clone(); 30])),
            vec![],
            "one call holds at most 262144 bytes, got ",
        ),
        (
            "workspace_add",
            add(json!([{"kind": "note", "text": "x".repeat(12_001)}])),
            vec![],
            "'entries[0].text': at most 12000 bytes",
        ),
        (
            "workspace_add",
            add(json!([{"kind": "note", "text": ""}])),
            vec![],
            "a note holds some text",
        ),
        (
            "workspace_add",
            add(item("documents")),
            vec![],
            "'documents' is not collection/key",
        ),
        (
            "workspace_add",
            add(item("hades_schema/x")),
            vec![],
            "holds HADES's own records and no entry points into it",
        ),
        ("workspace_add", add(item("documents/..")), vec![], BAD_KEY),
        (
            "workspace_change",
            change(json!({})),
            vec![],
            "change names no field",
        ),
        (
            "workspace_remove",
            write(json!({"entry": "x-1", "revision": 1})),
            vec![],
            "is that id, a hyphen and a number",
        ),
        (
            "workspace_discard",
            json!({"request_id": "r 1", "workspace": WS}),
            vec![],
            "1 to 96 ASCII letters, digits, underscores or hyphens",
        ),
        (
            "workspace_discard",
            write(json!({"label": "l".repeat(201)})),
            vec![],
            "'label': at most 200 bytes",
        ),
        (
            "workspace_restore",
            json!({"request_id": "r1", "workspace": "x"}),
            vec![],
            "a workspace id is 16 hexadecimal characters",
        ),
        (
            "workspace_create",
            json!({"request_id": "r1", "name": " "}),
            vec![],
            "'name': 1 to 200 bytes",
        ),
        (
            "workspace_create",
            json!({"request_id": "r1", "name": "n", "purpose": "p".repeat(2_001)}),
            vec![],
            "'purpose': at most 2000 bytes",
        ),
        (
            "workspace_state",
            json!({"workspace": WS, "limit": 501}),
            vec![],
            "limit must be 1..=500, got 501",
        ),
        // What the database holds.
        (
            "workspace_state",
            json!({"workspace": WS}),
            vec![rows(json!([]))],
            "document not found: hades_ws_workspaces/0123456789abcdef",
        ),
        (
            "workspace_create",
            json!({"request_id": "r1", "name": "n"}),
            vec![Reply::page(json!({"type": 3}))],
            "collection 'hades_ws_workspaces' is not a document collection",
        ),
        (
            "workspace_add",
            add(item("documents/gone")),
            vec![error(404, 1202, "document not found"), rows(json!([]))],
            "'entries[0].target': no row 'documents/gone' in database 'fixture'",
        ),
        (
            "workspace_add",
            add(json!([{"kind": "note", "text": "t", "on": entry}])),
            add_transaction(vec![held(false, 1), rows(json!([]))]),
            "'entries[0].on': no live entry '0123456789abcdef-1' in workspace",
        ),
        (
            "workspace_add",
            add(json!([note])),
            add_transaction(vec![held(false, 5_000)]),
            "one workspace holds at most 5000. This call adds 1",
        ),
        (
            "workspace_discard",
            discard(),
            vec![
                Reply::page(json!({"result": {"id": "123", "status": "running"}})),
                rows(json!([{"request_hash": "of another payload"}])),
            ],
            REUSED_ID,
        ),
        (
            "workspace_rename",
            write(json!({"name": "m"})),
            transaction(vec![held(true, 1)]),
            "is discarded and takes no write until it is restored",
        ),
        (
            "workspace_change",
            change(json!({"text": "t"})),
            transaction(vec![held(false, 1), pin(false)]),
            "'text': a pin holds no text",
        ),
        (
            "workspace_change",
            change(json!({"seen": true, "revision": 1})),
            transaction(vec![held(false, 1), pin(false)]),
            STALE,
        ),
        (
            "workspace_remove",
            write(json!({"entry": entry, "revision": 2})),
            transaction(vec![held(false, 1), pin(true)]),
            "entry '0123456789abcdef-1' was removed",
        ),
        (
            "workspace_remove",
            write(json!({"entry": entry, "revision": 2})),
            transaction(vec![held(false, 1), rows(json!([]))]),
            "document not found: hades_ws_entries/0123456789abcdef-1",
        ),
        // What the credential holds.
        (
            "workspace_delete",
            discard(),
            vec![],
            "workspace delete is held for the credential that owns database 'fixture'. \
             This credential is an agent of 'laptop'.",
        ),
        (
            "task_create",
            json!({"title": "t"}),
            vec![],
            "an agent credential writes only the workspace collections of database 'fixture'. \
             'task.create' writes outside them.",
        ),
        (
            "kg_create",
            json!({"name": "g"}),
            vec![],
            "Agent session cannot invoke Provisioning-tier command on this endpoint",
        ),
        (
            "home_apply",
            json!({"revision": 0, "ops": []}),
            vec![],
            "Agent session cannot invoke Provisioning-tier command on this endpoint",
        ),
    ];
    let by_person = vec![(
        "workspace_delete",
        discard(),
        transaction(vec![held(false, 1)]),
        "is not discarded, and delete erases only a discarded workspace",
    )];
    let mut texts = Vec::new();
    let mut conflicts = 0;
    for (client, cases) in [("reader", by_agent), ("laptop", by_person)] {
        for (tool, arguments, answers, words) in cases {
            let (code, text) = workspace_refusal("fixture", client, tool, arguments, answers).await;
            assert!(text.contains(words), "{tool}: no '{words}' in: {text}");
            // The tool texts promise this code by name for these two.
            if [REUSED_ID, STALE].contains(&words) {
                assert_eq!(code, "CONFLICT", "{tool}: {text}");
                conflicts += 1;
            }
            // The segment helper's words, under the store's own code (s37).
            if words == BAD_KEY {
                assert_eq!(code, "INVALID_PARAMS", "{tool}: {text}");
            }
            texts.push(text);
        }
    }
    assert_eq!(conflicts, 2);
    for tool in ["workspace_discard", "workspace_delete"] {
        let (_, text) = workspace_refusal("fixture", "guest", tool, discard(), vec![]).await;
        assert_eq!(
            text,
            "workspace writes are held for a credential with its own database account. \
             This credential has none."
        );
        texts.push(text);
        // The pool is on another database than the credential's own.
        let (_, text) = workspace_refusal("laptop_kb", "laptop", tool, discard(), vec![]).await;
        assert_eq!(
            text,
            format!(
                "'{}' runs only in this client's own database 'laptop_kb'; 'fixture' is not it",
                if tool == "workspace_delete" {
                    "workspace.decide"
                } else {
                    "workspace.write"
                }
            )
        );
        texts.push(text);
    }

    // The endpoint refuses a user with no database before this gate is reached,
    // so the service is asked directly.
    let mock = cursor_mock::Mock::new(vec![]).await;
    let mut policy = workspace_clients("fixture")
        .authorize("laptop-token", None)
        .unwrap()
        .policy;
    policy.database_scope = DatabaseScope::Own(None);
    let frame = json!({"command": "workspace.write",
        "params": {"request_id": "r1", "operation": {"op": "discard", "workspace": WS}}});
    let reply = service::handle_request(
        &mock.pool,
        &HadesConfig::with_database("fixture"),
        policy,
        &serde_json::to_vec(&frame).unwrap(),
        REQUEST_TIMEOUT,
    )
    .await;
    let text = reply.error.unwrap();
    assert_eq!(
        text,
        "this client holds no database, so 'workspace.write' cannot run in 'fixture'"
    );
    texts.push(text);
    texts
}

// ---------------------------------------------------------------------------
// The certificate and the token select the same entry (g9)
// ---------------------------------------------------------------------------

/// `alpha` lists the first certificate, `beta` the second and `gamma` none.
fn certificate_router(fake: Arc<FakeDispatcher>, a: CertFingerprint, b: CertFingerprint) -> Router {
    let set = ClientSet::from_entries(vec![
        ("alpha".into(), ClientTier::Read, "alpha-token".into()),
        ("beta".into(), ClientTier::Read, "beta-token".into()),
        ("gamma".into(), ClientTier::Read, "gamma-token".into()),
    ])
    .with_cert("alpha", a)
    .with_cert("beta", b);
    let endpoint = ConnectionPolicy::agent_only();
    build_router_with(
        fake,
        DispatchGate::new(DISPATCH_PERMITS),
        Arc::new(ClientPolicies::new(set, &AccountSet::default(), &endpoint, None).unwrap()),
        vec!["127.0.0.1".to_string()],
        Vec::new(),
        CancellationToken::new(),
    )
}

/// Two fingerprints for the tests that make no handshake.
fn two_fingerprints() -> (CertFingerprint, CertFingerprint) {
    (CertFingerprint::of_der(b"a"), CertFingerprint::of_der(b"b"))
}

/// The body and headers of an `orient` call that dispatches once accepted.
fn orient_call(id: u64) -> (Value, Vec<(String, String)>) {
    let params = json!({"name": "orient", "arguments": {}});
    (
        modern_body(id, "tools/call", params, meta("2026-07-28", "t")),
        modern_headers("2026-07-28", "tools/call", Some("orient")),
    )
}

/// The clients the fake was called for, in order.
fn callers(fake: &FakeDispatcher) -> Vec<String> {
    let calls = fake.calls();
    calls.into_iter().map(|c| c.1.caller.unwrap()).collect()
}

const WRONG_TOKEN_BODY: &str = "missing or invalid bearer token\n";

#[tokio::test]
async fn a_token_with_its_own_entrys_certificate_is_dispatched() {
    let fake = ok_fake();
    let (a, b) = two_fingerprints();
    let router = certificate_router(fake.clone(), a, b);
    let (body, headers) = orient_call(100);
    for (case, authorization, certificate) in [
        ("alpha", "Bearer alpha-token", Some(a)),
        ("beta", "Bearer beta-token", Some(b)),
        ("gamma, which lists none", "Bearer gamma-token", None),
    ] {
        let (status, ..) = post_with(&router, authorization, certificate, &body, &headers).await;
        assert_eq!(status, StatusCode::OK, "{case}");
    }
    assert_eq!(callers(&fake), ["alpha", "beta", "gamma"]);
}

#[tokio::test]
async fn every_certificate_mismatch_is_the_wrong_token_401_and_never_dispatched() {
    let fake = ok_fake();
    let (a, b) = two_fingerprints();
    let router = certificate_router(fake.clone(), a, b);
    let (body, headers) = orient_call(101);
    let wrong_token = post_with(&router, "Bearer wrong", None, &body, &headers).await;
    for (case, authorization, certificate) in [
        ("a wrong token", "Bearer wrong", None),
        ("no certificate", "Bearer alpha-token", None),
        ("beta's certificate", "Bearer alpha-token", Some(b)),
        ("an entry that lists none", "Bearer gamma-token", Some(a)),
        ("a certificate and a wrong token", "Bearer wrong", Some(a)),
        // Refused before the token check, by the same reply.
        ("another scheme", "Basic alpha-token", Some(a)),
        ("no scheme", "alpha-token", Some(a)),
    ] {
        let reply = post_with(&router, authorization, certificate, &body, &headers).await;
        assert_eq!(reply.0, StatusCode::UNAUTHORIZED, "{case}");
        assert_eq!(reply.1.get("www-authenticate").unwrap(), "Bearer", "{case}");
        assert_eq!(reply.2, WRONG_TOKEN_BODY.as_bytes(), "{case}");
        assert_eq!(reply, wrong_token, "{case}");
    }
    assert!(fake.calls().is_empty());
}

#[tokio::test]
async fn a_request_with_no_connection_fact_counts_as_no_certificate() {
    let fake = ok_fake();
    let (a, b) = two_fingerprints();
    let router = certificate_router(fake.clone(), a, b);
    let (body, headers) = orient_call(102);
    let (status, ..) = post_bytes(&router, "Bearer gamma-token", None, &body, &headers).await;
    assert_eq!(status, StatusCode::OK);
    let (status, ..) = post_bytes(&router, "Bearer alpha-token", None, &body, &headers).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(callers(&fake), ["gamma"]);
}

/// A writer into one shared buffer, for the tests that read what is logged.
pub(in crate::commands) struct LogLines(pub Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogLines {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_refusal_is_logged_with_its_reason_and_a_strangers_wrong_token_is_not() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .with_writer(move || LogLines(sink.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    // While only one subscriber exists, tracing lets the first thread to reach
    // a log line decide for all threads whether it is on. Tests run in
    // parallel, so a second one makes it ask every subscriber instead.
    let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

    let (a, b) = two_fingerprints();
    let router = certificate_router(ok_fake(), a, b);
    let (body, headers) = orient_call(103);
    let mut logged = Vec::new();
    for (authorization, certificate) in [
        ("Bearer wrong", None),
        ("Bearer alpha-token", Some(a)),
        ("Bearer alpha-token", None),
        ("Bearer alpha-token", Some(b)),
        ("Bearer gamma-token", Some(a)),
        ("Bearer wrong", Some(a)),
    ] {
        post_with(&router, authorization, certificate, &body, &headers).await;
        let bytes = std::mem::take(&mut *lines.lock().unwrap());
        logged.push(String::from_utf8(bytes).unwrap());
    }
    assert_eq!(logged[..2], ["", ""]);
    for (line, reason) in logged[2..].iter().zip([
        "'alpha' came with no certificate".to_string(),
        format!("'alpha' came with certificate {b}"),
        format!("'gamma' came with certificate {a}"),
        "the certificate of MCP client 'alpha'".to_string(),
    ]) {
        assert_eq!(line.lines().count(), 1, "{line}");
        assert!(
            line.contains("MCP request refused at the token check"),
            "{line}"
        );
        assert!(line.contains(&reason), "{reason}: {line}");
        for token in ["alpha-token", "gamma-token", "wrong"] {
            assert!(!line.contains(token), "{line}");
        }
    }
}

/// [`certificate_router`] behind the endpoint's own TLS listener, which asks
/// for a certificate and lists `a` and `b`.
async fn serve_certificates(
    fake: Arc<FakeDispatcher>,
    a: &ClientCert,
    b: &ClientCert,
) -> (std::net::SocketAddr, Pair) {
    let server = pair();
    let listed = ClientCertPolicy::Optional(vec![a.fingerprint, b.fingerprint]);
    let config = load_tls(&server.cert, &server.key, &listed).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = certificate_router(fake, a.fingerprint, b.fingerprint);
    let listener = TlsListener::new(listener, config, HANDSHAKE_TIMEOUT);
    tokio::spawn(serve_on(listener, app, CancellationToken::new()));
    (addr, server)
}

/// One request on a new connection by a client that holds `holds`.
async fn send_once(
    (addr, server): &(std::net::SocketAddr, Pair),
    holds: Holds<'_>,
    request: &[u8],
) -> Reply {
    let config = client_config(roots(server), holds, None, &[&rustls::version::TLS13]);
    send_on(&mut tls_connect(*addr, config).await, request).await
}

/// Everything about the reply but its `date` header, which moves with the clock.
fn assert_wrong_token_reply(reply: &Reply, case: &str) {
    assert_eq!(reply.status, 401, "{case}: {reply:?}");
    assert_eq!(reply.header("www-authenticate"), Some("Bearer"), "{case}");
    assert_eq!(reply.body, WRONG_TOKEN_BODY, "{case}");
}

#[tokio::test]
async fn the_certificate_reaches_the_token_check_over_real_tls() {
    let fake = ok_fake();
    let (a, b) = (client_cert("alpha"), client_cert("beta"));
    let endpoint = serve_certificates(fake.clone(), &a, &b).await;

    let reply = send_once(
        &endpoint,
        Holds::Cert(&a),
        &raw_orient(110, "alpha-token", &[]),
    )
    .await;
    assert_eq!(reply.status, 200, "{reply:?}");
    assert_eq!(callers(&fake), ["alpha"]);

    for (case, holds, token) in [
        ("a wrong token", Holds::Nothing, "wrong"),
        ("beta's certificate", Holds::Cert(&b), "alpha-token"),
        ("no certificate", Holds::Nothing, "alpha-token"),
        ("an entry that lists none", Holds::Cert(&a), "gamma-token"),
    ] {
        let reply = send_once(&endpoint, holds, &raw_orient(111, token, &[])).await;
        assert_wrong_token_reply(&reply, case);
    }
    assert_eq!(callers(&fake), ["alpha"]);

    let reply = send_once(
        &endpoint,
        Holds::Nothing,
        &raw_orient(112, "gamma-token", &[]),
    )
    .await;
    assert_eq!(reply.status, 200, "{reply:?}");
    assert_eq!(callers(&fake), ["alpha", "gamma"]);
}

#[tokio::test]
async fn one_connection_cannot_carry_a_second_entrys_token() {
    let fake = ok_fake();
    let (a, b) = (client_cert("alpha"), client_cert("beta"));
    let (addr, server) = serve_certificates(fake.clone(), &a, &b).await;
    let tls13 = &[&rustls::version::TLS13];
    let config = client_config(roots(&server), Holds::Cert(&a), None, tls13);

    // One connect call. The second reply can only come on this connection, and
    // `send_on` fails if the server closed it after the first.
    let mut connection = tls_connect(addr, config).await;
    let first = send_on(&mut connection, &raw_orient(113, "alpha-token", &[])).await;
    assert_eq!(first.status, 200, "{first:?}");
    assert_ne!(first.header("connection"), Some("close"));
    let second = send_on(&mut connection, &raw_orient(114, "beta-token", &[])).await;
    assert_wrong_token_reply(&second, "beta's token on alpha's connection");
    assert_eq!(callers(&fake), ["alpha"]);
}

#[tokio::test]
async fn a_request_header_cannot_claim_a_certificate() {
    let fake = ok_fake();
    let (a, b) = (client_cert("alpha"), client_cert("beta"));
    let endpoint = serve_certificates(fake.clone(), &a, &b).await;
    let claimed = a.fingerprint.to_string();
    let claims = [
        "x-client-cert",
        "x-client-cert-sha256",
        "x-ssl-client-sha256",
        "x-forwarded-client-cert",
        "ssl-client-cert",
    ]
    .map(|name| (name, claimed.as_str()));
    let request = raw_orient(115, "alpha-token", &claims);
    let reply = send_once(&endpoint, Holds::Nothing, &request).await;
    assert_wrong_token_reply(&reply, "claimed in headers");
    assert!(fake.calls().is_empty());
}

/// The client signs for its first certificate only. Any after it are copies
/// anyone could append, so they must select nothing.
#[tokio::test]
async fn the_identity_is_the_first_certificate_a_client_sends() {
    let fake = ok_fake();
    let (a, b) = (client_cert("alpha"), client_cert("beta"));
    let endpoint = serve_certificates(fake.clone(), &a, &b).await;
    let chain = || Holds::CertThen(&a, &b);
    let reply = send_once(&endpoint, chain(), &raw_orient(116, "alpha-token", &[])).await;
    assert_eq!(reply.status, 200, "{reply:?}");
    let reply = send_once(&endpoint, chain(), &raw_orient(117, "beta-token", &[])).await;
    assert_wrong_token_reply(&reply, "beta's certificate sent second");
    assert_eq!(callers(&fake), ["alpha"]);
}

#[tokio::test]
async fn the_bearer_scheme_is_case_insensitive() {
    let fake = ok_fake();
    let router = two_client_router(fake.clone());
    call_tool_as(&router, "bearer alpha-token", 92, "orient", json!({})).await;
    call_tool_as(&router, "BEARER alpha-token", 93, "orient", json!({})).await;
    let calls = fake.calls();
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert!(calls.iter().all(|c| c.1.caller.as_deref() == Some("alpha")));
}

/// What the viewer sends, and the daemon frame each call must become. The
/// viewer depends on no other HADES crate, so this file is all the two sides
/// share (g9 step 2).
const VIEWER_CALLS: &str = include_str!("../../../hades-core/testdata/viewer/calls.json");

#[tokio::test]
async fn every_viewer_call_reaches_dispatch_as_written() {
    let entries: Vec<Value> = serde_json::from_str(VIEWER_CALLS).unwrap();
    assert!(!entries.is_empty(), "calls.json holds no call");
    let fake = ok_fake();
    let router = router(fake.clone());
    for (i, entry) in entries.iter().enumerate() {
        let name = entry["name"].as_str().unwrap();
        // The client adds the database to every call, so the file holds none.
        let mut arguments = entry["arguments"].clone();
        assert!(arguments.get("db").is_none(), "{name} names a database");
        arguments["db"] = json!("laptop_kb");

        let reply = call_tool(
            &router,
            200 + i as u64,
            entry["tool"].as_str().unwrap(),
            arguments,
        )
        .await;
        assert_eq!(
            envelope(&reply["result"])["success"],
            json!(true),
            "{name}: {reply}"
        );

        let calls = fake.calls();
        assert_eq!(calls.len(), i + 1, "{name} dispatched other than once");
        let (target, _, frame) = &calls[i];
        assert_eq!(
            target,
            &DbTarget {
                named: Some("laptop_kb".into()),
                ..DbTarget::default()
            },
            "{name}"
        );
        assert_eq!(frame, &entry["command"], "{name}");
    }
}

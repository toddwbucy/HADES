//! Protocol tests for the stateless MCP endpoint (s10, spec section 4).
//!
//! They drive the real axum router with raw HTTP so status codes and headers
//! are asserted exactly, and every tool call lands on a fake [`Dispatcher`]
//! that records what it was handed. No ArangoDB, embedder or network.

use super::*;
use axum::body::Body;
use axum::http::{HeaderMap, Request as HttpRequest};
use hades_core::dispatch::DaemonResponse;
use serde_json::{Value, json};
use std::sync::Mutex;
use tower::ServiceExt;

/// One recorded dispatch: target database, the policy `run` passed, and the
/// daemon frame decoded from the payload bytes.
type Call = (Option<String>, ConnectionPolicy, Value);

/// Records every dispatch and answers with a reply fixed per test.
struct FakeDispatcher {
    calls: Mutex<Vec<Call>>,
    reply: Result<DaemonResponse, String>,
}

impl FakeDispatcher {
    fn replying(reply: DaemonResponse) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(Vec::new()),
            reply: Ok(reply),
        })
    }

    fn refusing(message: &str) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(Vec::new()),
            reply: Err(message.to_string()),
        })
    }

    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }
}

impl Dispatcher for FakeDispatcher {
    fn dispatch(
        &self,
        db: Option<String>,
        policy: ConnectionPolicy,
        payload: Vec<u8>,
    ) -> futures::future::BoxFuture<'static, Result<DaemonResponse, DispatchError>> {
        let frame: Value = serde_json::from_slice(&payload).expect("payload is a JSON frame");
        self.calls.lock().unwrap().push((db, policy, frame));
        let reply = self.reply.clone().map_err(DispatchError::Refused);
        Box::pin(async move { reply })
    }
}

const SUPPORTED: [&str; 4] = ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"];

fn router(fake: Arc<FakeDispatcher>) -> Router {
    build_router_with(
        fake,
        Arc::new(TokenSet::from_tokens(vec!["tok".into()])),
        vec!["127.0.0.1".to_string(), "localhost".to_string()],
        Vec::new(),
        ConnectionPolicy::agent_only(),
    )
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
    let mut request = HttpRequest::builder()
        .method("POST")
        .uri("/mcp")
        .header("authorization", "Bearer tok")
        .header("host", "127.0.0.1")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    for (name, value) in extra_headers {
        request = request.header(name.as_str(), value.as_str());
    }
    let response = router
        .clone()
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&bytes)))
    };
    (status, headers, value)
}

/// A modern `tools/call` with every header and `_meta` field in agreement.
async fn call_tool(router: &Router, id: u64, name: &str, arguments: Value) -> Value {
    let body = modern_body(
        id,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
        meta("2026-07-28", "t"),
    );
    let (status, headers, value) = post(
        router,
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
    assert_eq!(value["result"]["tools"].as_array().unwrap().len(), 25);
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
    assert_eq!(value["result"]["tools"].as_array().unwrap().len(), 25);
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
    assert_eq!(db, &None);
    assert_eq!(policy, &ConnectionPolicy::agent_only());
    let expected = serde_json::to_value(DaemonCommand::Orient(OrientParams {
        collection: Some("documents".into()),
    }))
    .unwrap();
    assert_eq!(frame, &expected);
    assert!(frame.get("session").is_none(), "{frame}");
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
    assert_eq!(fake.calls()[0].0.as_deref(), Some("NestedLearning"));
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
    assert_eq!(policy, &ConnectionPolicy::agent_only());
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
            vec!["127.0.0.1".to_string(), "localhost".to_string()],
            Vec::new(),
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
    assert_eq!(policy, &ConnectionPolicy::agent_only());
    assert!(frame.get("session").is_none(), "{frame}");
    let mut found = Vec::new();
    paths_to(frame, "admin", "", &mut found);
    assert_eq!(found, vec!["params.session".to_string()], "{frame}");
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

//! Full CLI graph lifecycle on disposable data with deterministic embedding RPCs.
//! This validates pipeline contracts, not production-model retrieval quality.
use axum::{
    Json, Router,
    routing::{get, post},
};
use hades_core::db::{ArangoPool, keys};
use hades_core::test_support::{
    AccountFixture, AuthServer, Fixtures, with_auth_server, with_temp_accounts, with_temp_db,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::process::Command;
use tokio::task::JoinHandle;

const MODEL: &str = "jinaai/jina-embeddings-v4";

include!("fixtures/ingest_vector_freshness.rs");
include!("fixtures/db_insert_outcomes.rs");
include!("fixtures/materialize_outcomes.rs");
include!("fixtures/document_metadata_outcomes.rs");
include!("fixtures/document_key_outcomes.rs");
include!("fixtures/schema_apply_outcomes.rs");
include!("fixtures/lsp_request_outcomes.rs");
include!("fixtures/libclang_edge_ownership_outcomes.rs");
include!("fixtures/drift_unparsed_outcomes.rs");
include!("fixtures/provisioning_scope_outcomes.rs");
include!("fixtures/home_read_outcomes.rs");
include!("fixtures/conversation_outcomes.rs");

struct Embedder {
    fail: Arc<AtomicBool>,
    models_calls: Arc<AtomicUsize>,
    fail_repeated_models: Arc<AtomicBool>,
    hold: Arc<AtomicBool>,
    /// Hold only the requests with this word in a text.
    hold_on: Arc<std::sync::Mutex<Option<String>>>,
    /// Every text that was sent to be embedded.
    texts: Arc<std::sync::Mutex<Vec<String>>>,
    entered: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    socket: PathBuf,
    task: JoinHandle<()>,
    _directory: tempfile::TempDir,
}
impl Drop for Embedder {
    fn drop(&mut self) {
        self.release.notify_one();
        self.task.abort();
    }
}
impl Embedder {
    async fn new() -> Self {
        Self::for_task("code").await
    }
    async fn for_task(expected_task: &'static str) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("embedder.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let fail = Arc::new(AtomicBool::new(false));
        let fault = fail.clone();
        let models_calls = Arc::new(AtomicUsize::new(0));
        let model_requests = models_calls.clone();
        let fail_repeated_models = Arc::new(AtomicBool::new(false));
        let models_fault = fail_repeated_models.clone();
        let hold = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let hold_on = Arc::new(std::sync::Mutex::new(None::<String>));
        let texts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let hold_request = hold.clone();
        // `pictures` takes images too, and every task of a read and of a search.
        let modalities: &[&str] = match expected_task {
            "pictures" => &["text", "image"],
            _ => &["text"],
        };
        let (held_word, seen_texts) = (hold_on.clone(), texts.clone());
        let entered_request = entered.clone();
        let release_request = release.clone();
        let app = Router::new()
            .route("/v1/models", get(move || {
                let calls = model_requests.clone();
                let fault = models_fault.clone();
                async move {
                    if calls.fetch_add(1, Ordering::SeqCst) > 0 && fault.load(Ordering::SeqCst) {
                        return (axum::http::StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({"error":"model metadata unavailable after preflight"})));
                    }
                    (axum::http::StatusCode::OK,
                        Json(json!({"data":[{"id":MODEL,"dimension":2048,"max_seq_length":8192,"device":"cpu",
                            "modalities":modalities}]})))
                }
            }))
            .route("/v1/embeddings", post(move |Json(body): Json<Value>| {
                let fault = fault.clone();
                let sent: Vec<String> = body["input"].as_array().into_iter().flatten()
                    .filter_map(|text| text.as_str().map(String::from)).collect();
                let held = held_word.lock().unwrap().as_ref()
                    .is_some_and(|word| sent.iter().any(|text| text.contains(word)));
                seen_texts.lock().unwrap().extend(sent);
                let hold = hold_request.clone();
                let entered = entered_request.clone();
                let release = release_request.clone();
                async move {
                if held || hold.load(Ordering::SeqCst) {
                    entered.notify_one();
                    release.notified().await;
                }
                if fault.load(Ordering::SeqCst) { return Json(json!({"error":"injected embedding failure"})); }
                if expected_task == "mixed" {
                    assert!(matches!(body["task"].as_str(), Some("code" | "retrieval.passage")));
                } else if expected_task == "pictures" {
                    assert!(matches!(body["task"].as_str(),
                        Some("code" | "retrieval.passage" | "retrieval.query")));
                } else { assert_eq!(body["task"], expected_task, "ingest/query must agree on the adapter"); }
                let inputs = body["input"].as_array().unwrap();
                let mut data = Vec::new();
                if let Some(bounds) = body["late_chunk"]["boundaries"].as_array() {
                    assert_eq!(inputs.len(), 1);
                    let text = inputs[0].as_str().unwrap();
                    for (i, boundary) in bounds.iter().enumerate() {
                        let start = boundary[0].as_u64().unwrap() as usize;
                        let end = boundary[1].as_u64().unwrap() as usize;
                        data.push(json!({"index":0,"embedding":vector(&text[start..end]),
                            "chunk_index":i,"char_start":start,"char_end":end}));
                    }
                } else {
                    for (i, input) in inputs.iter().enumerate() {
                        data.push(json!({"index":i,"embedding":vector(input.as_str().unwrap())}));
                    }
                }
                Json(json!({"model":MODEL,"data":data}))
            }}));
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            fail,
            models_calls,
            fail_repeated_models,
            hold,
            hold_on,
            texts,
            entered,
            release,
            socket,
            task,
            _directory: directory,
        }
    }
}

#[tokio::test]
async fn raw_files_reuse_run_embedding_policy_when_metadata_becomes_unavailable() {
    with_temp_db("raw_window_policy", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        embedder.fail_repeated_models.store(true, Ordering::SeqCst);
        let tree = tempfile::tempdir().unwrap();
        for name in ["first.legacy", "second.legacy"] {
            std::fs::write(tree.path().join(name), "quartz raw text\n".repeat(2000)).unwrap();
        }
        std::fs::write(
            tree.path().join("parsed.py"),
            "def quartz():\n    return 1\n",
        )
        .unwrap();
        // Both Python analyzers reject this, exercising ingest_file's fallback.
        std::fs::write(tree.path().join("broken.py"), "def (").unwrap();
        cli(
            &pool,
            &embedder,
            &[
                "codebase",
                "ingest",
                tree.path().to_str().unwrap(),
                "--unparsed-ext",
                "legacy",
            ],
            true,
        )
        .await;
        assert_eq!(embedder.models_calls.load(Ordering::SeqCst), 1);
        for name in ["first.legacy", "second.legacy", "parsed.py", "broken.py"] {
            let key = keys::scoped_file_key(tree.path().to_str().unwrap(), name);
            let file = pool
                .reader()
                .get(&format!("document/codebase_files/{key}"))
                .await
                .unwrap();
            assert!(file["embedding_count"].as_u64().unwrap() > 0, "{file}");
            assert_eq!(file["chunk_count"], file["embedding_count"]);
            if name != "parsed.py" {
                assert_eq!(file["analyzer"], "raw-text", "{file}");
            }
        }
        let budgets = hades_core::db::query::query(
            &pool,
            "FOR e IN codebase_embeddings RETURN DISTINCT e.window_tokens",
            None,
            None,
            false,
            hades_core::db::query::ExecutionTarget::Reader,
        )
        .await
        .unwrap()
        .results;
        assert_eq!(
            budgets,
            vec![json!(8192 - 256)],
            "all files use the preflight ceiling and margin"
        );
    })
    .await;
}

fn vector(text: &str) -> Vec<f32> {
    let mut vector = vec![0.; 2048];
    let index = if text.contains("sapphire") {
        2
    } else if text.contains("quartz") {
        0
    } else {
        1
    };
    vector[index] = 1.;
    vector
}

fn cli_command(pool: &ArangoPool, embedder: &Embedder, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hades"));
    command
        .args(["--db", pool.database()])
        .args(args)
        .env("HADES_EMBEDDER_SOCKET", &embedder.socket)
        .env(
            "HADES_EXTRACTOR_SOCKET",
            embedder._directory.path().join("absent-extractor.sock"),
        )
        .env_remove("HADES_DISABLE_LATE_CHUNKING")
        .env_remove("HADES_DEFAULT_COLLECTION")
        .kill_on_drop(true);
    command
}

async fn cli(pool: &ArangoPool, embedder: &Embedder, args: &[&str], success: bool) -> Value {
    let output = cli_command(pool, embedder, args).output().await.unwrap();
    assert_eq!(
        output.status.success(),
        success,
        "{args:?}\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["success"], success, "{report}");
    report["data"].clone()
}
async fn ingest(pool: &ArangoPool, embedder: &Embedder, root: &Path) -> Value {
    let data = cli(pool, embedder, &["ingest", root.to_str().unwrap()], true).await;
    assert!(data.get("disabled_by_profile").is_none(), "{data}");
    assert!(data.get("profile_pin").is_none(), "{data}");
    data
}
async fn validate(pool: &ArangoPool, embedder: &Embedder) {
    let result = cli(pool, embedder, &["codebase", "validate"], true).await;
    assert_eq!(result["summary"]["failed"], 0, "{result}");
}
async fn search(pool: &ArangoPool, embedder: &Embedder, text: &str) -> Value {
    cli(
        pool,
        embedder,
        &[
            "db",
            "query",
            text,
            "--collection",
            "codebase",
            "--limit",
            "10",
        ],
        true,
    )
    .await
}
fn assert_hit(result: &Value, key: &str, marker: &str) {
    let hit = &result["results"][0];
    assert_eq!(hit["file_key"], key, "{result}");
    assert!(hit["text"].as_str().unwrap().contains(marker), "{result}");
    assert_eq!(hit["score"], 1.0);
}

struct PrivateDaemon {
    child: tokio::process::Child,
    ingests: Vec<(u32, PathBuf)>,
}
impl Drop for PrivateDaemon {
    fn drop(&mut self) {
        // Failure cleanup verifies the unique private source path before
        // signalling a recorded group. Never signal a historical database PID.
        for (pid, root) in &self.ingests {
            if let Ok(command) = std::fs::read(format!("/proc/{pid}/cmdline"))
                && command
                    .windows(root.as_os_str().as_encoded_bytes().len())
                    .any(|part| part == root.as_os_str().as_encoded_bytes())
            {
                // SAFETY: fixture identity checked; this ingest owns a fresh group.
                unsafe {
                    libc::kill(-(*pid as i32), libc::SIGKILL);
                }
            }
        }
        let _ = self.child.start_kill();
    }
}

async fn daemon_request(socket: &Path, request: Value) -> Value {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let mut stream = tokio::net::UnixStream::connect(socket).await.unwrap();
        let bytes = serde_json::to_vec(&request).unwrap();
        stream.write_u32(bytes.len() as u32).await.unwrap();
        stream.write_all(&bytes).await.unwrap();
        let size = stream.read_u32().await.unwrap() as usize;
        assert!(size <= 1024 * 1024);
        let mut body = vec![0; size];
        stream.read_exact(&mut body).await.unwrap();
        serde_json::from_slice(&body).unwrap()
    })
    .await
    .expect("private daemon request timed out")
}

/// The files `mcp_endpoint_file` writes beside a fixture's token file.
enum McpFile {
    Clients,
    Cert,
    Key,
}

/// One throwaway certificate for the whole test process, naming loopback.
fn fixture_tls() -> &'static rcgen::CertifiedKey<rcgen::KeyPair> {
    static TLS: std::sync::OnceLock<rcgen::CertifiedKey<rcgen::KeyPair>> =
        std::sync::OnceLock::new();
    TLS.get_or_init(|| {
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into(), "localhost".into()]).unwrap()
    })
}

/// Since s11 the endpoint serves only HTTPS and reads a clients file, so a
/// fixture daemon gets both, written beside its token file: one `provision`
/// client holding that token's hash (every fixture daemon grants
/// provisioning), and the process's certificate with its key at 0600.
/// Returns the path of the file asked for.
fn mcp_endpoint_file(token: &std::path::Path, which: McpFile) -> String {
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;
    let dir = token.parent().unwrap();
    let secret = std::fs::read_to_string(token).unwrap();
    let hash: String = sha2::Sha256::digest(secret.trim().as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let clients = dir.join("mcp-clients.yaml");
    std::fs::write(
        &clients,
        format!("clients:\n  - name: fixture\n    tier: provision\n    token_sha256: {hash}\n"),
    )
    .unwrap();
    let cert = dir.join("mcp-tls.crt");
    std::fs::write(&cert, fixture_tls().cert.pem()).unwrap();
    let key = dir.join("mcp-tls.key");
    std::fs::write(&key, fixture_tls().signing_key.serialize_pem()).unwrap();
    std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    let path = match which {
        McpFile::Clients => clients,
        McpFile::Cert => cert,
        McpFile::Key => key,
    };
    path.to_str().unwrap().to_string()
}

/// A rustls client on aws-lc-rs that trusts only the fixture certificate. Its
/// default key exchange offers X25519MLKEM768 first, which the endpoint needs.
fn fixture_tls_client() -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    roots.add(fixture_tls().cert.der().clone()).unwrap();
    let provider = std::sync::Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut config = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    config
}

struct PrivateMcp {
    client: reqwest::Client,
    url: String,
    token: String,
    next_id: std::sync::atomic::AtomicU64,
}

impl PrivateMcp {
    async fn connect(address: std::net::SocketAddr) -> Self {
        Self::connect_as(address, "private-fixture-token").await
    }

    /// Connect as the client whose bearer token is `token` (s34).
    async fn connect_as(address: std::net::SocketAddr, token: &str) -> Self {
        let client = reqwest::Client::builder()
            .no_proxy()
            .use_preconfigured_tls(fixture_tls_client())
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap();
        // A legacy-era (2025-03-26) client on purpose, so this suite also
        // covers legacy clients against a real database. The endpoint is
        // stateless in both eras since the rmcp 3.14 port (s10): it issues
        // no Mcp-Session-Id and the client sends none.
        let mcp = Self {
            client,
            url: format!("https://{address}/mcp"),
            token: token.to_string(),
            next_id: std::sync::atomic::AtomicU64::new(2),
        };
        let response = mcp
            .post(json!({"jsonrpc":"2.0","id":1,"method":"initialize",
            "params":{"protocolVersion":"2025-03-26","capabilities":{},
                "clientInfo":{"name":"isolated-ingest-test","version":"1"}}}))
            .await;
        assert!(
            response.headers().get("mcp-session-id").is_none(),
            "stateless endpoint issued a session id"
        );
        assert!(Self::message(response, 1).await["result"].is_object());
        let response = mcp
            .post(json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .await;
        assert_eq!(response.status(), reqwest::StatusCode::ACCEPTED);
        mcp
    }

    async fn post(&self, body: Value) -> reqwest::Response {
        let request = self
            .client
            .post(&self.url)
            .bearer_auth(&self.token)
            .header("accept", "application/json, text/event-stream")
            .header("mcp-protocol-version", "2025-03-26")
            .json(&body);
        let response = request.send().await.unwrap();
        assert!(
            response.status().is_success(),
            "MCP HTTP {}",
            response.status()
        );
        response
    }

    async fn message(mut response: reqwest::Response, id: u64) -> Value {
        // Private replies can be JSON or SSE; bound bytes before accumulation.
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.unwrap() {
            assert!(bytes.len() + chunk.len() <= 1024 * 1024);
            bytes.extend_from_slice(&chunk);
        }
        if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
            assert_eq!(value["id"], id);
            return value;
        }
        let body = std::str::from_utf8(&bytes).unwrap();
        body.lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .filter_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
            .find(|value| value["id"] == id)
            .unwrap_or_else(|| panic!("missing private MCP response {id}: {body}"))
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let response = self.post(json!({"jsonrpc":"2.0","id":id,"method":"tools/call", "params":{"name":name,"arguments":arguments}})).await;
        let message = Self::message(response, id).await;
        serde_json::from_str(message["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    }

    /// The raw JSON-RPC `result`. A refusal from the pool lookup is plain text
    /// with `isError: true`, which `call_tool` cannot parse (s34).
    async fn call_tool_result(&self, name: &str, arguments: Value) -> Value {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let response = self
            .post(json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}}))
            .await;
        let message = Self::message(response, id).await;
        assert!(
            message["result"].is_object(),
            "{name} gave no tool result: {message}"
        );
        message["result"].clone()
    }

    async fn start(&self, db: &str, path: &Path) -> Value {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let response = self
            .post(json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
            "params":{"name":"ingest_start","arguments":{"db":db,"path":path}}}))
            .await;
        let message = Self::message(response, id).await;
        let text = message["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("unexpected MCP result: {message}"));
        serde_json::from_str(text).unwrap_or_else(|_| panic!("unexpected tool envelope: {text}"))
    }
}

/// Round-trip authored graph writes through a private HTTPS MCP endpoint.
#[tokio::test]
async fn mcp_authored_graph_tool_roundtrip() {
    with_temp_db("mcp_authored", Fixtures::Empty, |pool| async move {
        let tree = tempfile::tempdir().unwrap();
        let token = tree.path().join("token");
        std::fs::write(&token, "private-fixture-token\n").unwrap();
        let socket = tree.path().join("daemon.sock");
        let log = tree.path().join("daemon.log");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let child = Command::new(env!("CARGO_BIN_EXE_hades"))
            .args(["--db", pool.database(), "daemon", "--socket"])
            .arg(&socket)
            .args([
                "--mcp-bind",
                &address.to_string(),
                "--mcp-clients-file",
                mcp_endpoint_file(&token, McpFile::Clients).as_str(),
                "--mcp-tls-cert",
                mcp_endpoint_file(&token, McpFile::Cert).as_str(),
                "--mcp-tls-key",
                mcp_endpoint_file(&token, McpFile::Key).as_str(),
                "--mcp-db-prefix",
                pool.database(),
                "--mcp-ingest-root",
                tree.path().to_str().unwrap(),
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let mut daemon = PrivateDaemon {
            child,
            ingests: Vec::new(),
        };
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while tokio::net::UnixStream::connect(&socket).await.is_err() {
                assert!(
                    daemon.child.try_wait().unwrap().is_none(),
                    "{}",
                    std::fs::read_to_string(&log).unwrap()
                );
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let mcp = PrivateMcp::connect(address).await;
        let db = pool.database();
        let created = mcp
            .call_tool("kg_create", json!({"db":db,"name":"research"}))
            .await;
        assert_eq!(created["success"], true, "{created}");
        hades_core::db::crud::insert_document(
            &pool,
            "documents",
            &json!({"_key":"paper-1","title":"Processed paper"}),
        )
        .await
        .unwrap();
        let node = mcp
            .call_tool(
                "kg_add_node",
                json!({"db":db,"graph":"research","key":"claim-1",
                "data":{"title":"Claim"}}),
            )
            .await;
        assert_eq!(node["data"]["_id"], "research_nodes/claim-1", "{node}");
        let edge = mcp
            .call_tool(
                "kg_add_edge",
                json!({"db":db,"graph":"research","key":"supports-1",
                "from":"research_nodes/claim-1","to":"documents/paper-1",
                "data":{"relation":"supported_by"}}),
            )
            .await;
        assert_eq!(edge["data"]["_id"], "research_edges/supports-1", "{edge}");
        let result = mcp
            .call_tool(
                "graph_traverse",
                json!({"db":db,"graph":"research",
                "start":"research_nodes/claim-1"}),
            )
            .await;
        assert_eq!(result["success"], true, "{result}");
        assert!(result.to_string().contains("documents/paper-1"), "{result}");
        let duplicate = mcp
            .call_tool(
                "kg_add_node",
                json!({"db":db,"graph":"research","key":"claim-1",
                "data":{"title":"Different"}}),
            )
            .await;
        assert_eq!(duplicate["success"], false, "{duplicate}");
        assert_eq!(
            hades_core::db::crud::get_document(&pool, "research_nodes", "claim-1")
                .await
                .unwrap()["title"],
            "Claim"
        );
    })
    .await;
}

#[tokio::test]
async fn mcp_ingestion_limit_and_tree_ownership_span_databases() {
    with_temp_db("mcp_ingest_a", Fixtures::Codebase, |a| async move {
        with_temp_db("mcp_ingest_b", Fixtures::Codebase, |b| async move {
            let embedder = Embedder::new().await;
            embedder.hold.store(true, Ordering::SeqCst);
            let tree = tempfile::tempdir().unwrap();
            let roots: Vec<_> = (0..4)
                .map(|i| {
                    let root = tree.path().join(format!("source{i}"));
                    std::fs::create_dir(&root).unwrap();
                    std::fs::write(
                        root.join("fixture.py"),
                        "def target():\n    return 'quartz_mcp'\n",
                    )
                    .unwrap();
                    root
                })
                .collect();
            let token = tree.path().join("token");
            std::fs::write(&token, "private-fixture-token\n").unwrap();
            let socket = tree.path().join("daemon.sock");
            let log = tree.path().join("daemon.log");
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            drop(listener);
            let prefixes = format!("{},{}", a.database(), b.database());
            let child = cli_command(
                &a,
                &embedder,
                &[
                    "daemon",
                    "--socket",
                    socket.to_str().unwrap(),
                    "--mcp-bind",
                    &address.to_string(),
                    "--mcp-clients-file",
                    mcp_endpoint_file(&token, McpFile::Clients).as_str(),
                    "--mcp-tls-cert",
                    mcp_endpoint_file(&token, McpFile::Cert).as_str(),
                    "--mcp-tls-key",
                    mcp_endpoint_file(&token, McpFile::Key).as_str(),
                    "--mcp-dbs",
                    b.database(),
                    "--mcp-db-prefix",
                    &prefixes,
                    "--mcp-ingest-root",
                    tree.path().to_str().unwrap(),
                ],
            )
            .env("HADES_USE_GPU", "false")
            .env("TOKIO_WORKER_THREADS", "2")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
            let mut daemon = PrivateDaemon {
                child,
                ingests: Vec::new(),
            };
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                while tokio::net::UnixStream::connect(&socket).await.is_err() {
                    assert!(
                        daemon.child.try_wait().unwrap().is_none(),
                        "{}",
                        std::fs::read_to_string(&log).unwrap()
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
            let mcp = PrivateMcp::connect(address).await;
            let first = mcp.start(a.database(), &roots[0]).await;
            if let Some(pid) = first["data"]["pid"].as_u64() {
                daemon.ingests.push((pid as u32, roots[0].clone()));
            }
            assert_eq!(first["success"], true, "{first}");
            // Both contenders target B while A already owns one slot. A
            // per-database counter or check-before-reserve race admits three.
            let (candidate_one, candidate_two) = tokio::join!(
                mcp.start(b.database(), &roots[1]),
                mcp.start(b.database(), &roots[2])
            );
            for (result, root) in [(&candidate_one, &roots[1]), (&candidate_two, &roots[2])] {
                if let Some(pid) = result["data"]["pid"].as_u64() {
                    daemon.ingests.push((pid as u32, root.clone()));
                }
            }
            let (second, refused) = if candidate_one["success"] == true {
                (&candidate_one, &candidate_two)
            } else {
                (&candidate_two, &candidate_one)
            };
            assert_eq!(second["success"], true, "{second}");
            assert_eq!(refused["success"], false, "{refused}");
            assert!(
                refused
                    .to_string()
                    .contains("already admitted across this service"),
                "{refused}"
            );
            let mut jobs = Vec::new();
            for (result, pool) in [(&first, &a), (second, &b)] {
                assert_eq!(result["success"], true, "{result}");
                assert_eq!(result["data"]["database"], pool.database());
                let pid = result["data"]["pid"].as_u64().unwrap() as u32;
                jobs.push((
                    pool,
                    result["data"]["job_id"].as_str().unwrap().to_owned(),
                    pid,
                ));
            }
            assert_ne!(jobs[0].2, jobs[1].2);
            // Held embedder requests keep both children alive throughout all
            // competing starts. Count the actual direct children, not job rows.
            let tasks_path = format!("/proc/{}/task", daemon.child.id().unwrap());
            let children = || -> Vec<u32> {
                let mut ids = Vec::new();
                for task in std::fs::read_dir(&tasks_path).unwrap() {
                    let path = task.unwrap().path().join("children");
                    match std::fs::read_to_string(path) {
                        Ok(text) => {
                            ids.extend(text.split_whitespace().map(|id| id.parse::<u32>().unwrap()))
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => panic!("cannot count private daemon children: {error}"),
                    }
                }
                ids.sort_unstable();
                ids.dedup();
                ids
            };
            let mut expected = vec![jobs[0].2, jobs[1].2];
            expected.sort_unstable();
            assert_eq!(children(), expected);
            let (over_a, over_b, overlap) = tokio::join!(
                mcp.start(a.database(), &roots[3]),
                mcp.start(b.database(), &roots[3]),
                mcp.start(b.database(), &roots[0])
            );
            for denied in [&over_a, &over_b] {
                assert_eq!(denied["success"], false, "{denied}");
                assert!(
                    denied
                        .to_string()
                        .contains("already admitted across this service"),
                    "{denied}"
                );
            }
            assert_eq!(overlap["success"], false, "{overlap}");
            assert!(
                overlap.to_string().contains("overlapping tree"),
                "{overlap}"
            );
            assert_eq!(children(), expected);
            for (pool, job, pid) in &jobs {
                let row = hades_core::db::crud::get_document(pool, "hades_ingest_jobs", job)
                    .await
                    .unwrap();
                assert_eq!(row["status"], "running");
                assert_eq!(row["pid"], *pid);
                assert_eq!(
                    hades_core::db::crud::count_collection(pool, "hades_ingest_jobs")
                        .await
                        .unwrap(),
                    1
                );
            }
            assert_eq!(
                unsafe { libc::kill(daemon.child.id().unwrap() as i32, libc::SIGTERM) },
                0
            );
            assert!(
                tokio::time::timeout(std::time::Duration::from_secs(10), daemon.child.wait())
                    .await
                    .unwrap()
                    .unwrap()
                    .success()
            );
            for (pool, job, pid) in &jobs {
                assert_eq!(unsafe { libc::kill(*pid as i32, 0) }, -1);
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::ESRCH)
                );
                let row = hades_core::db::crud::get_document(pool, "hades_ingest_jobs", job)
                    .await
                    .unwrap();
                assert_eq!(row["status"], "failed", "{row}");
                assert!(row["detail"].as_str().unwrap().contains("shutdown"));
            }
            assert!(!socket.exists());
        })
        .await;
    })
    .await;
}

/// The daemon envelope inside a tool result.
fn tool_envelope(result: &Value) -> Value {
    let text = result["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("tool result without text: {result}"));
    serde_json::from_str(text).unwrap_or_else(|_| panic!("unexpected tool envelope: {text}"))
}

const ALPHA_TOKEN: &str = "fake-alpha-token-for-tests";
const BETA_TOKEN: &str = "fake-beta-token-for-tests";
/// The token of alpha's agent, whose entry has no login or database of its own.
const AGENT_TOKEN: &str = "fake-token-of-alphas-agent-for-tests";

/// A daemon with the clients alpha and beta, each with its own account of `fx`, and
/// alpha's agent.
struct WallDaemon {
    daemon: PrivateDaemon,
    address: std::net::SocketAddr,
    log: PathBuf,
    /// Holds the token file, the password files, the socket and the log.
    _private: tempfile::TempDir,
}

/// Start it. Alpha's tier is `provision`. The daemon's own login is the shared
/// account, which ArangoDB shuts out of both users' databases.
async fn start_wall_daemon(
    fx: &AccountFixture,
    beta_tier: &str,
    embedder: &Embedder,
    ingest_root: &Path,
    extra: &[&str],
) -> WallDaemon {
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;

    // Apart from the ingest root, so no password file is ingestible.
    let private = tempfile::tempdir().unwrap();
    // `mcp_endpoint_file` rewrites its own one-client file on every call,
    // so the two-client file has another name.
    let token = private.path().join("token");
    std::fs::write(&token, "private-fixture-token\n").unwrap();
    let clients = private.path().join("wall-clients.yaml");
    let mut entries = String::from("clients:\n");
    for (name, tier, secret, account) in [
        ("alpha", "provision", ALPHA_TOKEN, &fx.a),
        ("beta", beta_tier, BETA_TOKEN, &fx.b),
    ] {
        let hash: String = sha2::Sha256::digest(secret.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        entries.push_str(&format!(
            "  - name: {name}\n    tier: {tier}\n    token_sha256: {hash}\n    \
             default_db: {}\n    arango_user: {}\n",
            account.database, account.user
        ));
    }
    let hash: String = sha2::Sha256::digest(AGENT_TOKEN.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    entries.push_str(&format!(
        "  - name: alpha-agent\n    tier: read\n    token_sha256: {hash}\n    agent_of: alpha\n"
    ));
    std::fs::write(&clients, entries).unwrap();
    let users = private.path().join("users");
    std::fs::create_dir(&users).unwrap();
    std::fs::set_permissions(&users, std::fs::Permissions::from_mode(0o750)).unwrap();
    for account in [&fx.a, &fx.b] {
        let path = users.join(format!("{}.password", account.user));
        std::fs::write(&path, format!("{}\n", account.password)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }

    let socket = private.path().join("daemon.sock");
    let log = private.path().join("daemon.log");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let child = Command::new(env!("CARGO_BIN_EXE_hades"))
        .args(["--db", &fx.shared.database, "daemon", "--socket"])
        .arg(&socket)
        .args(["--mcp-bind", &address.to_string()])
        .arg("--mcp-clients-file")
        .arg(&clients)
        .args([
            "--mcp-tls-cert",
            mcp_endpoint_file(&token, McpFile::Cert).as_str(),
            "--mcp-tls-key",
            mcp_endpoint_file(&token, McpFile::Key).as_str(),
            "--mcp-require-accounts",
            // Matches neither user database, so only the own-database rule
            // can let alpha's writes through.
            "--mcp-db-prefix",
            "zz_unused_",
        ])
        .arg("--mcp-users-dir")
        .arg(&users)
        .arg("--mcp-ingest-root")
        .arg(ingest_root)
        .args(extra)
        .env("ARANGO_SOCKET", &fx.socket)
        .env("ARANGO_RO_SOCKET", &fx.socket)
        .env("ARANGO_RW_SOCKET", &fx.socket)
        .env("ARANGO_USERNAME", &fx.shared.user)
        .env("ARANGO_PASSWORD", &fx.shared.password)
        // The root login must not be what makes a call work.
        .env_remove("ARANGO_AUTH_ROOT_PASSWORD")
        .env("HADES_EMBEDDER_SOCKET", &embedder.socket)
        .env(
            "HADES_EXTRACTOR_SOCKET",
            embedder._directory.path().join("absent-extractor.sock"),
        )
        .env_remove("HADES_DISABLE_LATE_CHUNKING")
        .env_remove("HADES_DEFAULT_COLLECTION")
        .env("HADES_USE_GPU", "false")
        .env("TOKIO_WORKER_THREADS", "2")
        // The secret check below reads this log, so its level is fixed.
        .env("RUST_LOG", "info")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut daemon = PrivateDaemon {
        child,
        ingests: Vec::new(),
    };
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while tokio::net::UnixStream::connect(&socket).await.is_err() {
            assert!(
                daemon.child.try_wait().unwrap().is_none(),
                "{}",
                std::fs::read_to_string(&log).unwrap()
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    WallDaemon {
        daemon,
        address,
        log,
        _private: private,
    }
}

/// Wait until a job is over and give its last status.
async fn ended_job(mcp: &PrivateMcp, seen: &mut Vec<String>, job: &str) -> Value {
    let wait = async {
        loop {
            let status = call_seen(mcp, seen, "ingest_status", json!({"job_id":job})).await;
            let status = tool_envelope(&status);
            assert_eq!(status["success"], true, "{status}");
            let now = status["data"]["status"].as_str();
            if !matches!(now, Some("starting" | "running")) {
                break status;
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(120), wait)
        .await
        .expect("the ingest did not finish")
}

/// Call a tool and keep its result for the secret check at the end.
async fn call_seen(mcp: &PrivateMcp, seen: &mut Vec<String>, tool: &str, args: Value) -> Value {
    let result = mcp.call_tool_result(tool, args).await;
    seen.push(result.to_string());
    result
}

/// No secret of the two users reached the log or a client. A failure names the
/// kind of secret and never prints it.
fn assert_wall_kept_its_secrets(fx: &AccountFixture, log: &Path, seen: &[String]) {
    let log = std::fs::read_to_string(log).unwrap();
    assert!(
        log.contains("mcp tool call"),
        "the daemon log was not captured"
    );
    for (kind, secret) in [
        ("the shared account's password", fx.shared.password.as_str()),
        ("alpha's password", fx.a.password.as_str()),
        ("beta's password", fx.b.password.as_str()),
        ("alpha's token", ALPHA_TOKEN),
        ("beta's token", BETA_TOKEN),
        ("the token of alpha's agent", AGENT_TOKEN),
    ] {
        assert!(!log.contains(secret), "the daemon log holds {kind}");
        assert!(
            !seen.iter().any(|result| result.contains(secret)),
            "a tool result holds {kind}"
        );
    }
}

/// Two MCP clients, two ArangoDB accounts, two databases, and a daemon whose
/// own login ArangoDB shuts out of both (g7, s34). It needs a server with
/// logins on, so only `test_isolated_database.py --accounts` runs it for real.
#[tokio::test]
async fn account_wall_over_mcp() {
    with_temp_accounts("mcpwall", |fx| async move {
        let embedder = Embedder::new().await;
        // A read of chosen files needs both services, also when it holds no document.
        let extractor = home_read_outcomes::stand_in_extractor(&embedder);
        let tree = tempfile::tempdir().unwrap();
        let source = tree.path().join("source");
        std::fs::create_dir(&source).unwrap();
        std::fs::write(
            source.join("fixture.py"),
            "def target():\n    return 'quartz_wall'\n",
        )
        .unwrap();

        let users_files = tempfile::tempdir().unwrap();
        let private = std::os::unix::fs::PermissionsExt::from_mode(0o700);
        std::fs::set_permissions(users_files.path(), private).unwrap();
        let extra = [
            "--mcp-user-files-dir",
            users_files.path().to_str().unwrap(),
            "--mcp-user-files-reserve-mib",
            "0",
        ];
        let WallDaemon {
            daemon: _daemon,
            address,
            log,
            _private,
        } = start_wall_daemon(&fx, "read", &embedder, tree.path(), &extra).await;
        let alpha = PrivateMcp::connect_as(address, ALPHA_TOKEN).await;
        let beta = PrivateMcp::connect_as(address, BETA_TOKEN).await;
        let mut seen = Vec::new();

        // 1. Alpha seeds its own database, which matches no prefix.
        let seeded = call_seen(&alpha, &mut seen, "db_schema_init", json!({"seed":"empty"})).await;
        assert_eq!(tool_envelope(&seeded)["success"], true, "{seeded}");

        // 2. No path is ingested for an account, whatever it is. Alpha's files come
        // through its home map (g13 step 3).
        let refused = call_seen(&alpha, &mut seen, "ingest_start", json!({"path":source})).await;
        assert_eq!(refused["isError"], true, "{refused}");
        let refused = tool_envelope(&refused);
        assert_eq!(refused["error_code"], "ACCESS_DENIED", "{refused}");
        assert_eq!(
            refused["error"],
            "a client with its own database account reads its files through the home map, and \
             holds no ingest by path. home_ingest starts a read of the chosen files"
        );

        // Alpha maps, chooses and uploads the same file, and has it read. The
        // daemon's own login holds `none` on alpha's database, so only a child that
        // logged in as alpha can write there.
        let alpha_db = ArangoPool::new(
            fx.client(&fx.a, &fx.a.database),
            fx.client(&fx.a, &fx.a.database),
        );
        let schema = include_str!("../../../config/schemas/home.yaml");
        let schema = hades_core::schema_apply::parse(schema).unwrap();
        hades_core::schema_apply::apply(&alpha_db, &schema, Default::default())
            .await
            .expect("home.yaml must apply over the empty seed with alpha's own login");
        let empty = call_seen(&alpha, &mut seen, "home_list", json!({})).await;
        let empty = tool_envelope(&empty);
        assert_eq!(empty["success"], true, "{empty}");
        assert_eq!(empty["data"]["revision"], 0, "{empty}");
        assert_eq!(empty["data"]["rows"], json!([]), "{empty}");
        let project = "0d4c7e1f5a2b4983b6c8d0e2f4a69175";
        let code = "1e5d8f206b3c4a94c7d9e1f3a5b7c286";
        let bytes = std::fs::read(source.join("fixture.py")).unwrap();
        let mtime = "2026-12-24T10:11:12.123456789Z";
        let ops = json!([
            {"op": "add", "key": project, "parent": "root", "name": "source",
             "node": {"kind": "folder", "dev": "1", "ino": "1", "repo": true}},
            {"op": "add", "key": code, "parent": project, "name": "fixture.py",
             "node": {"kind": "file", "dev": "1", "ino": "2", "size": bytes.len(),
                      "mtime": mtime, "link": false}},
        ]);
        let hash = <sha2::Sha256 as sha2::Digest>::digest(&bytes);
        let hash: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
        let data = {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        };
        for (tool, args) in [
            ("home_apply", json!({"revision": 0, "ops": ops})),
            (
                "home_choose",
                json!({"set": [{"node": project, "rule": "include"}]}),
            ),
            (
                "home_put",
                json!({"key": code, "sha256": hash, "size": bytes.len(), "mtime": mtime,
                       "data": data}),
            ),
        ] {
            let done = call_seen(&alpha, &mut seen, tool, args).await;
            assert_eq!(tool_envelope(&done)["success"], true, "{tool}: {done}");
        }
        let started = call_seen(&alpha, &mut seen, "home_ingest", json!({})).await;
        let started = tool_envelope(&started);
        assert_eq!(started["success"], true, "{started}");
        assert_eq!(started["data"]["database"], fx.a.database, "{started}");
        let job = started["data"]["job_id"].as_str().unwrap();
        let finished = ended_job(&alpha, &mut seen, job).await;
        assert_eq!(finished["data"]["status"], "completed", "{finished}");
        let files = hades_core::db::collections::CODEBASE.files;
        let stored = fx
            .client(&fx.a, &fx.a.database)
            .get(&format!("collection/{files}/count"))
            .await
            .unwrap();
        assert!(stored["count"].as_u64().unwrap() > 0, "{stored}");
        // Asked for by name: a listing leaves out what the login cannot read,
        // while this answers 403 for that and 1203 only for true absence.
        let absent = fx
            .client(&fx.b, &fx.b.database)
            .get(&format!("collection/{files}"))
            .await;
        assert!(
            matches!(
                absent,
                Err(hades_core::db::ArangoError::Api {
                    status: 404,
                    error_num: 1203,
                    ..
                })
            ),
            "{absent:?}"
        );

        // 3 and 4. Any other database is refused before a login is used: beta's
        // for a write and a read, and the endpoint's own default for a read.
        for (tool, args, named) in [
            (
                "ingest_start",
                json!({"db":fx.b.database,"path":source}),
                &fx.b.database,
            ),
            (
                "db_collections",
                json!({"db":fx.b.database}),
                &fx.b.database,
            ),
            (
                "db_collections",
                json!({"db":fx.shared.database}),
                &fx.shared.database,
            ),
        ] {
            let refused = call_seen(&alpha, &mut seen, tool, args).await;
            assert_eq!(refused["isError"], true, "{tool}: {refused}");
            assert_eq!(
                refused["content"][0]["text"],
                format!(
                    "database '{named}' is not held for this client (held: {})",
                    fx.a.database
                ),
                "{tool}"
            );
        }

        // 5. The name matches the endpoint's prefix, so only the account rule
        // refuses it.
        let created = call_seen(
            &alpha,
            &mut seen,
            "create_database",
            json!({"name":"zz_unused_x"}),
        )
        .await;
        assert_eq!(created["isError"], true, "{created}");
        let created = tool_envelope(&created);
        assert_eq!(created["error_code"], "ACCESS_DENIED", "{created}");
        assert!(
            created["error"].as_str().unwrap().contains("creates none"),
            "{created}"
        );
        let databases = fx
            .client(&fx.shared, "_system")
            .get("database")
            .await
            .unwrap();
        let names = databases["result"].as_array().unwrap();
        // The first check shows that the listing works at all.
        assert!(names.contains(&json!(fx.shared.database)), "{databases}");
        assert!(!names.contains(&json!("zz_unused_x")), "{databases}");

        // 6. Beta names no database and gets its own, not the endpoint default.
        let oriented = call_seen(&beta, &mut seen, "orient", json!({})).await;
        let oriented = tool_envelope(&oriented);
        assert_eq!(oriented["success"], true, "{oriented}");
        assert_eq!(oriented["data"]["database"], fx.b.database, "{oriented}");

        // 7. The home map (g13 step 1), which holds the project of block 2 already.
        use hades_core::db::crud;
        use hades_core::home::{FILES, FOLDERS, ROOT_KEY};
        let folder = "3f8a1c5e9b2d4760a1c3e5f7092b4d68";
        let file = "5c0e7a21d9f64b8a93c1e4d6a8b02f75";
        let batch = json!({"revision": 1, "ops": [
            {"op": "add", "key": folder, "parent": ROOT_KEY, "name": "café projects",
             "node": {"kind": "folder", "dev": "66306", "ino": "1835021", "repo": true}},
            {"op": "add", "key": file, "parent": folder, "name": "my notes.md",
             "node": {"kind": "file", "dev": "66306", "ino": "1835044", "size": 2318,
                      "mtime": "2026-12-24T10:11:12.123456789Z", "link": false}},
        ]});
        let applied = call_seen(&alpha, &mut seen, "home_apply", batch.clone()).await;
        let applied = tool_envelope(&applied);
        assert_eq!(applied["success"], true, "{applied}");
        assert_eq!(applied["data"]["revision"], 2, "{applied}");
        assert_eq!(applied["data"]["applied"]["add"], 2, "{applied}");

        let listed = call_seen(&alpha, &mut seen, "home_list", json!({})).await;
        let listed = tool_envelope(&listed);
        assert_eq!(listed["data"]["revision"], 2, "{listed}");
        let rows: Vec<_> = listed["data"]["rows"]
            .as_array()
            .unwrap_or_else(|| panic!("no rows: {listed}"))
            .iter()
            .filter(|row| [json!(folder), json!(file)].contains(&row["_key"]))
            .map(|row| json!([row["kind"], row["_key"], row["path"]]))
            .collect();
        assert_eq!(
            rows,
            [
                json!(["folder", folder, "café projects"]),
                json!(["file", file, "café projects/my notes.md"]),
            ],
            "{listed}"
        );

        // Read past HADES with alpha's own login. The daemon's login holds
        // `none` on this database, so the write ran as alpha's account, and
        // the root row names the client that the credential named.
        let row = crud::get_document(&alpha_db, FILES, file).await.unwrap();
        assert_eq!(row["name"], "my notes.md", "{row}");
        assert_eq!(row["parent"], folder, "{row}");
        let root = crud::get_document(&alpha_db, FOLDERS, ROOT_KEY)
            .await
            .unwrap();
        assert_eq!(root["revision"], 2, "{root}");
        assert_eq!(root["applied_by"], "alpha", "{root}");

        // Beta's tier stops the write, the pool lookup keeps it out of alpha's
        // database, and its own database has no map.
        let denied = call_seen(&beta, &mut seen, "home_apply", batch).await;
        assert_eq!(denied["isError"], true, "{denied}");
        let denied = tool_envelope(&denied);
        assert_eq!(denied["error_code"], "ACCESS_DENIED", "{denied}");
        assert_eq!(
            denied["error"],
            "Agent session cannot invoke Provisioning-tier command on this endpoint"
        );
        let refused = call_seen(&beta, &mut seen, "home_list", json!({"db": fx.a.database})).await;
        assert_eq!(refused["isError"], true, "{refused}");
        assert_eq!(
            refused["content"][0]["text"],
            format!(
                "database '{}' is not held for this client (held: {})",
                fx.a.database, fx.b.database
            )
        );
        let absent = call_seen(&beta, &mut seen, "home_list", json!({})).await;
        assert_eq!(absent["isError"], true, "{absent}");
        let absent = tool_envelope(&absent);
        assert_eq!(absent["error_code"], "NOT_FOUND", "{absent}");
        // The database's own error follows this text.
        assert!(
            absent["error"].as_str().unwrap().starts_with(
                "this database holds no home map collections. The schema file \
                 config/schemas/home.yaml creates them, applied on the backend host"
            ),
            "{absent}"
        );

        // 8. No secret reached the log or a client.
        assert_wall_kept_its_secrets(&fx, &log, &seen);
        extractor.abort();
    })
    .await;
}

/// A user's kept copies over MCP, with logins on: each user stores the files that
/// it chose, and neither upload, ingest nor a picture reaches the other user's
/// (g13 step 2). As for `account_wall_over_mcp`, only `--accounts` runs it.
#[tokio::test]
async fn account_wall_user_files() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use hades_core::db::crud;
    use hades_core::home::{FILES, ROOT_KEY};
    use hades_core::schema_apply;
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;

    const PAPERS: &str = "3f8a1c5e9b2d4760a1c3e5f7092b4d68";
    const CHOSEN: &str = "5c0e7a21d9f64b8a93c1e4d6a8b02f75";
    const OTHER: &str = "7be1d3f05a964c28b1e07d92c4a6f813";
    const BETAS: &str = "0a6f3b8c2e1d49f5a7c4b9e8d2f10563";
    const MTIME: &str = "2026-12-24T10:11:12.123456789Z";
    // Three pictures of 3 by 2 pixels, each in another colour.
    let pictures = [
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGPgEomCIAY4CwAaVALRmygVXwAAAABJRU5ErkJggg==",
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGOIEuGCIAY4CwAeFALR2jdxhgAAAABJRU5ErkJggg==",
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGMQieKCIAY4CwAccALR9SHKQgAAAABJRU5ErkJggg==",
    ]
    .map(|text| STANDARD.decode(text).unwrap());
    let sha = |bytes: &[u8]| -> String {
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    let put = |key: &str, whole: &[u8], offset: usize, part: &[u8]| {
        json!({"key": key, "sha256": sha(whole), "size": whole.len(), "mtime": MTIME,
               "offset": offset, "data": STANDARD.encode(part)})
    };
    let file = |key: &str, name: &str, ino: &str, whole: &[u8]| {
        json!({"op": "add", "key": key, "parent": PAPERS, "name": name,
               "node": {"kind": "file", "dev": "66306", "ino": ino, "size": whole.len(),
                        "mtime": MTIME, "link": false}})
    };
    let papers = json!({"op": "add", "key": PAPERS, "parent": ROOT_KEY, "name": "Papers",
        "node": {"kind": "folder", "dev": "66306", "ino": "1835021", "repo": false}});
    let refused = |result: &Value, code: &str, start: &str| {
        assert_eq!(result["isError"], true, "{result}");
        let envelope = tool_envelope(result);
        assert_eq!(envelope["error_code"], code, "{envelope}");
        let error = envelope["error"].as_str().unwrap();
        assert!(error.starts_with(start), "{error}");
    };

    with_temp_accounts("userfile", |fx| async move {
        let [chosen, other, betas] = &pictures;
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        let files_dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(files_dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        // The daemon may resolve the path, so the check below knows both.
        let real_dir = files_dir.path().canonicalize().unwrap();
        let schema = schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
            .expect("home.yaml must parse");
        let mut pools = Vec::new();
        for account in [&fx.a, &fx.b] {
            let pool = ArangoPool::new(
                fx.client(account, &account.database),
                fx.client(account, &account.database),
            );
            schema_apply::apply(&pool, &schema, schema_apply::ApplyOptions::default())
                .await
                .expect("home.yaml must apply with the user's own login");
            // home.yaml makes `documents`. Only an ingest makes `figures`.
            crud::create_collection(&pool, "figures", Some(2))
                .await
                .unwrap();
            pools.push(pool);
        }
        let alpha_db = &pools[0];

        let wall = start_wall_daemon(
            &fx,
            "provision",
            &embedder,
            tree.path(),
            &[
                "--mcp-user-files-dir",
                files_dir.path().to_str().unwrap(),
                "--mcp-user-files-reserve-mib",
                "0",
            ],
        )
        .await;
        let alpha = PrivateMcp::connect_as(wall.address, ALPHA_TOKEN).await;
        let beta = PrivateMcp::connect_as(wall.address, BETA_TOKEN).await;
        let mut seen = Vec::new();
        let home = |database: &str| files_dir.path().join(database).join("home");
        let (alpha_home, beta_home) = (home(&fx.a.database), home(&fx.b.database));

        // 1. Alpha maps two pictures and chooses the first by its key.
        let batch = json!({"revision": 0, "ops": [
            papers.clone(),
            file(CHOSEN, "chosen.png", "1835044", chosen),
            file(OTHER, "other.png", "1835045", other),
        ]});
        let applied = call_seen(&alpha, &mut seen, "home_apply", batch).await;
        assert_eq!(tool_envelope(&applied)["success"], true, "{applied}");
        let choice = json!({"set": [{"node": CHOSEN, "rule": "include"}]});
        let chose = call_seen(&alpha, &mut seen, "home_choose", choice).await;
        let chose = tool_envelope(&chose);
        assert_eq!(chose["data"]["choices"][0]["node"], CHOSEN, "{chose}");
        let wanted = call_seen(&alpha, &mut seen, "home_list", json!({"chosen": true})).await;
        let wanted = tool_envelope(&wanted);
        assert_eq!(wanted["data"]["rows"][0]["_key"], CHOSEN, "{wanted}");
        assert_eq!(wanted["data"]["rows"][0]["upload"], "wanted", "{wanted}");

        // 2. It uploads that one in two parts.
        let (first, second) = chosen.split_at(40);
        let sent = put(CHOSEN, chosen, 0, first);
        let sent = tool_envelope(&call_seen(&alpha, &mut seen, "home_put", sent).await);
        assert_eq!(sent["data"]["held"], false, "{sent}");
        assert_eq!(sent["data"]["received"], 40, "{sent}");
        let sent = put(CHOSEN, chosen, 40, second);
        let sent = tool_envelope(&call_seen(&alpha, &mut seen, "home_put", sent).await);
        assert_eq!(sent["data"]["held"], true, "{sent}");
        let copy = alpha_home.join(CHOSEN);
        assert_eq!(sha(&std::fs::read(&copy).unwrap()), sha(chosen));
        let row = crud::get_document(alpha_db, FILES, CHOSEN).await.unwrap();
        assert_eq!(row["content_hash"], sha(chosen), "{row}");

        // 3. The other one is not chosen, and nothing of it reaches the disk.
        let answer = put(OTHER, other, 0, other);
        let answer = call_seen(&alpha, &mut seen, "home_put", answer).await;
        refused(&answer, "UPLOAD_REFUSED", "not_chosen: ");
        let on_disk = |folder: &Path, key: &str| {
            std::fs::read_dir(folder).unwrap().any(|entry| {
                let name = entry.unwrap().file_name();
                name.to_string_lossy().starts_with(key)
            })
        };
        assert!(on_disk(&alpha_home, CHOSEN));
        assert!(!on_disk(&alpha_home, OTHER));

        // 4. Beta maps, chooses and uploads a file of its own.
        let batch = json!({"revision": 0, "ops": [
            papers, file(BETAS, "betas.png", "1835046", betas),
        ]});
        let applied = call_seen(&beta, &mut seen, "home_apply", batch).await;
        assert_eq!(tool_envelope(&applied)["success"], true, "{applied}");
        let choice = json!({"set": [{"node": PAPERS, "rule": "include", "patterns": ["*.PNG"]}]});
        let chose = call_seen(&beta, &mut seen, "home_choose", choice).await;
        assert_eq!(tool_envelope(&chose)["success"], true, "{chose}");
        let sent = put(BETAS, betas, 0, betas);
        let sent = tool_envelope(&call_seen(&beta, &mut seen, "home_put", sent).await);
        assert_eq!(sent["data"]["held"], true, "{sent}");
        let betas_copy = beta_home.join(BETAS);
        assert_eq!(&std::fs::read(&betas_copy).unwrap(), betas);

        // 5. No upload of alpha reaches beta's file.
        let answer = put(BETAS, chosen, 0, chosen);
        let answer = call_seen(&alpha, &mut seen, "home_put", answer).await;
        refused(&answer, "UPLOAD_REFUSED", "not_mapped: ");
        let mut named = put(BETAS, chosen, 0, chosen);
        named["db"] = json!(fx.b.database);
        let answer = call_seen(&alpha, &mut seen, "home_put", named).await;
        assert_eq!(answer["isError"], true, "{answer}");
        assert_eq!(
            answer["content"][0]["text"],
            format!(
                "database '{}' is not held for this client (held: {})",
                fx.b.database, fx.a.database
            )
        );
        assert_eq!(&std::fs::read(&betas_copy).unwrap(), betas);
        assert!(!on_disk(&alpha_home, BETAS));

        // 6. No ingest reads a kept copy, of the other user or of its own, nor any
        // other path (g13 step 3).
        for folder in [&beta_home, &alpha_home] {
            let answer = json!({"path": folder});
            let answer = call_seen(&alpha, &mut seen, "ingest_start", answer).await;
            let text = "a client with its own database account reads its files through the \
                        home map, and holds no ingest by path.";
            refused(&answer, "ACCESS_DENIED", text);
        }
        let collections = alpha_db.reader().get("collection").await.unwrap();
        let names: Vec<_> = collections["result"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|row| row["name"].as_str())
            .collect();
        assert!(names.contains(&FILES), "{names:?}");
        assert!(!names.contains(&"hades_ingest_jobs"), "{names:?}");

        // 7. A row that alpha's login writes shows alpha's copy, and not beta's.
        for (key, path, whole) in [("own", &copy, chosen), ("others", &betas_copy, betas)] {
            let document = json!({"_key": key, "source_path": path, "source_rel": key,
                "content_hash": sha(whole)});
            crud::insert_document(alpha_db, "documents", &document)
                .await
                .unwrap();
            let figure = json!({"_key": format!("{key}_fig_0"), "parent_key": key,
                "kind": "file", "index": 0, "image_sha256": sha(whole)});
            crud::insert_document(alpha_db, "figures", &figure)
                .await
                .unwrap();
        }
        let own = json!({"figure_key": "own_fig_0"});
        let own = call_seen(&alpha, &mut seen, "db_figure", own).await;
        assert_ne!(own["isError"], true, "{own}");
        assert_eq!(own["content"][1]["type"], "image", "{own}");
        let others = json!({"figure_key": "others_fig_0"});
        let others = call_seen(&alpha, &mut seen, "db_figure", others).await;
        refused(&others, "FIGURE_REFUSED", "outside_attach_root: ");

        // 8. The choice is taken back. That alone removes no copy, and no new upload
        // is taken.
        let choice = json!({"remove": [{"node": CHOSEN}]});
        let chose = call_seen(&alpha, &mut seen, "home_choose", choice).await;
        let chose = tool_envelope(&chose);
        assert_eq!(chose["data"]["choices"], json!([]), "{chose}");
        assert!(copy.exists());
        let answer = put(CHOSEN, chosen, 0, chosen);
        let answer = call_seen(&alpha, &mut seen, "home_put", answer).await;
        refused(&answer, "UPLOAD_REFUSED", "not_chosen: ");

        // 9. No secret reached the log or a client, and no client learned where
        // the copies lie.
        assert_wall_kept_its_secrets(&fx, &wall.log, &seen);
        for dir in [files_dir.path(), &real_dir] {
            let dir = dir.to_str().unwrap();
            assert!(!seen.iter().any(|result| result.contains(dir)));
        }
    })
    .await;
}

/// Whether ArangoDB says this client's database has no such collection. Asked
/// for by name, as in the test above: 1203 is given only for true absence, so a
/// refused login does not pass for a missing collection.
async fn collection_is_absent(client: &hades_core::db::ArangoClient, name: &str) -> bool {
    match client.get(&format!("collection/{name}")).await {
        Ok(_) => false,
        Err(hades_core::db::ArangoError::Api {
            status: 404,
            error_num: 1203,
            ..
        }) => true,
        Err(error) => panic!("asking for collection {name}: {error}"),
    }
}

const A_TOKEN: &str = "fake-token-of-user-a-for-tests";
const A_AGENT_TOKEN: &str = "fake-token-of-agent-a-for-tests";
const B_TOKEN: &str = "fake-token-of-user-b-for-tests";
const B_AGENT_TOKEN: &str = "fake-token-of-agent-b-for-tests";

/// A daemon with logins on that serves users a and b and an agent of each, and a
/// connection of each of the four (g8). One set-up for every test of the wall
/// around an agent, so that what an agent's entry comes to need is added once.
struct AgentWall {
    daemon: PrivateDaemon,
    log: PathBuf,
    a: PrivateMcp,
    a_agent: PrivateMcp,
    b: PrivateMcp,
    b_agent: PrivateMcp,
    /// The files of the daemon, removed when the test ends.
    _private: tempfile::TempDir,
}

async fn start_agent_wall(fx: &AccountFixture) -> AgentWall {
    use sha2::Digest;
    use std::os::unix::fs::PermissionsExt;

    let private = tempfile::tempdir().unwrap();
    let token = private.path().join("token");
    std::fs::write(&token, "private-fixture-token\n").unwrap();
    let clients = private.path().join("wall-clients.yaml");
    let mut entries = String::from("clients:\n");
    // An agent's entry holds `agent_of` and nothing else of its own: its
    // database and its login come from its user's entry (g8).
    let user = |account: &hades_core::test_support::TestAccount| {
        format!(
            "default_db: {}\n    arango_user: {}",
            account.database, account.user
        )
    };
    for (name, secret, whose) in [
        ("a", A_TOKEN, user(&fx.a)),
        ("a-agent", A_AGENT_TOKEN, "agent_of: a".to_string()),
        ("b", B_TOKEN, user(&fx.b)),
        ("b-agent", B_AGENT_TOKEN, "agent_of: b".to_string()),
    ] {
        let hash: String = sha2::Sha256::digest(secret.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        entries.push_str(&format!(
            "  - name: {name}\n    tier: read\n    token_sha256: {hash}\n    {whose}\n"
        ));
    }
    std::fs::write(&clients, entries).unwrap();
    let users = private.path().join("users");
    std::fs::create_dir(&users).unwrap();
    std::fs::set_permissions(&users, std::fs::Permissions::from_mode(0o750)).unwrap();
    for account in [&fx.a, &fx.b] {
        let path = users.join(format!("{}.password", account.user));
        std::fs::write(&path, format!("{}\n", account.password)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }

    let socket = private.path().join("daemon.sock");
    let log = private.path().join("daemon.log");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    // Provisioning stays off, and no step embeds or extracts anything, so
    // both of those services are named at sockets that do not exist.
    let child = Command::new(env!("CARGO_BIN_EXE_hades"))
        .args(["--db", &fx.shared.database, "daemon", "--socket"])
        .arg(&socket)
        .args(["--mcp-bind", &address.to_string()])
        .arg("--mcp-clients-file")
        .arg(&clients)
        .args([
            "--mcp-tls-cert",
            mcp_endpoint_file(&token, McpFile::Cert).as_str(),
            "--mcp-tls-key",
            mcp_endpoint_file(&token, McpFile::Key).as_str(),
            "--mcp-require-accounts",
        ])
        .arg("--mcp-users-dir")
        .arg(&users)
        .env("ARANGO_SOCKET", &fx.socket)
        .env("ARANGO_RO_SOCKET", &fx.socket)
        .env("ARANGO_RW_SOCKET", &fx.socket)
        .env("ARANGO_USERNAME", &fx.shared.user)
        .env("ARANGO_PASSWORD", &fx.shared.password)
        // The root login must not be what makes a call work.
        .env_remove("ARANGO_AUTH_ROOT_PASSWORD")
        .env(
            "HADES_EMBEDDER_SOCKET",
            private.path().join("absent-embedder.sock"),
        )
        .env(
            "HADES_EXTRACTOR_SOCKET",
            private.path().join("absent-extractor.sock"),
        )
        .env("HADES_USE_GPU", "false")
        .env("TOKIO_WORKER_THREADS", "2")
        // The secret check below reads this log, so its level is fixed.
        .env("RUST_LOG", "info")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut daemon = PrivateDaemon {
        child,
        ingests: Vec::new(),
    };
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while tokio::net::UnixStream::connect(&socket).await.is_err() {
            assert!(
                daemon.child.try_wait().unwrap().is_none(),
                "{}",
                std::fs::read_to_string(&log).unwrap()
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let a = PrivateMcp::connect_as(address, A_TOKEN).await;
    let a_agent = PrivateMcp::connect_as(address, A_AGENT_TOKEN).await;
    let b = PrivateMcp::connect_as(address, B_TOKEN).await;
    let b_agent = PrivateMcp::connect_as(address, B_AGENT_TOKEN).await;
    AgentWall {
        daemon,
        log,
        a,
        a_agent,
        b,
        b_agent,
        _private: private,
    }
}

/// Call a tool and keep its result for the secret check at the end.
async fn seen_call(mcp: &PrivateMcp, seen: &mut Vec<String>, tool: &str, args: Value) -> Value {
    let result = mcp.call_tool_result(tool, args).await;
    seen.push(result.to_string());
    result
}

/// The `data` of a call that must succeed.
async fn seen_done(mcp: &PrivateMcp, seen: &mut Vec<String>, tool: &str, args: Value) -> Value {
    let envelope = tool_envelope(&seen_call(mcp, seen, tool, args).await);
    assert_eq!(envelope["success"], true, "{tool}: {envelope}");
    envelope["data"].clone()
}

/// A call that must be refused with exactly this code and text.
async fn seen_refused(
    mcp: &PrivateMcp,
    seen: &mut Vec<String>,
    tool: &str,
    args: Value,
    code: &str,
    text: &str,
) {
    let result = seen_call(mcp, seen, tool, args).await;
    assert_eq!(result["isError"], true, "{tool}: {result}");
    let envelope = tool_envelope(&result);
    assert_eq!(envelope["error_code"], code, "{tool}: {envelope}");
    assert_eq!(envelope["error"], text, "{tool}: {envelope}");
}

/// No secret of the four clients or their accounts is in the daemon's log or in a
/// reply. A failure names the kind and never the secret.
fn assert_agent_wall_kept_its_secrets(fx: &AccountFixture, log: &Path, seen: &[String]) {
    let log = std::fs::read_to_string(log).unwrap();
    assert!(
        log.contains("mcp tool call"),
        "the daemon log was not captured"
    );
    for (kind, secret) in [
        ("the shared account's password", fx.shared.password.as_str()),
        ("a's password", fx.a.password.as_str()),
        ("b's password", fx.b.password.as_str()),
        ("a's token", A_TOKEN),
        ("the token of a's agent", A_AGENT_TOKEN),
        ("b's token", B_TOKEN),
        ("the token of b's agent", B_AGENT_TOKEN),
    ] {
        assert!(!log.contains(secret), "the daemon log holds {kind}");
        assert!(
            !seen.iter().any(|result| result.contains(secret)),
            "a tool result holds {kind}"
        );
    }
}

/// Two users, an agent of each, and one workspace (g8). An agent's calls log in
/// to ArangoDB as its user's account, so the database would let `a-agent` do
/// everything `a` can. The tier check and the agent's gate in `handle_request`
/// are the only wall between an agent and its user's graph, and this test is
/// the end-to-end proof of that wall. Provisioning is off on this endpoint: that
/// an agent never holds it where it is on is proven by the unit test
/// `an_agent_never_provisions_or_decides_whatever_its_entry_holds` in
/// `mcp_clients.rs`. This test needs a server with logins on, so only
/// `test_isolated_database.py --accounts` runs it for real.
#[tokio::test]
async fn account_wall_workspace_over_mcp() {
    use hades_core::db::crud;
    use hades_core::workspace::COLLECTIONS;

    use crate::{seen_call as call, seen_done as done, seen_refused as refused};

    with_temp_accounts("mcpws", |fx| async move {
        let a_db = fx.client(&fx.a, &fx.a.database);
        let b_db = fx.client(&fx.b, &fx.b.database);
        let a_pool = ArangoPool::new(a_db.clone(), a_db.clone());
        crud::create_collection(&a_pool, "documents", Some(2))
            .await
            .unwrap();
        crud::insert_document(
            &a_pool,
            "documents",
            &json!({"_key": "paper-1", "title": "paper-1"}),
        )
        .await
        .unwrap();

        let AgentWall {
            a,
            a_agent,
            b,
            b_agent,
            log,
            daemon: _daemon,
            _private,
        } = start_agent_wall(&fx).await;
        let mut seen = Vec::new();
        let person = json!({"name": "a", "role": "person", "user": "a"});
        let agent = json!({"name": "a-agent", "role": "agent", "user": "a"});

        // 1. The agent makes a workspace, and with it the four collections, in
        // its user's database and in no other.
        for name in COLLECTIONS {
            assert!(collection_is_absent(&a_db, name).await, "{name} came early");
        }
        let created = done(
            &a_agent,
            &mut seen,
            "workspace_create",
            json!({"request_id": "create", "name": "reading list"}),
        )
        .await;
        let id = created["workspace"].as_str().unwrap().to_string();
        for name in COLLECTIONS {
            assert!(!collection_is_absent(&a_db, name).await, "A has no {name}");
            assert!(collection_is_absent(&b_db, name).await, "B has {name}");
        }

        // 2. The user and the agent write in one workspace.
        for (mcp, entry) in [
            (&a, json!({"kind": "item", "target": "documents/paper-1"})),
            (
                &a_agent,
                json!({"kind": "pin", "target": "documents/paper-1", "note": "see part 4"}),
            ),
        ] {
            // Both send one request id, which is remembered per credential.
            let added = done(
                mcp,
                &mut seen,
                "workspace_add",
                json!({"request_id": "add", "workspace": id, "entries": [entry]}),
            )
            .await;
            assert_eq!(added["changed"], true, "{added}");
            assert_eq!(added["entries"][0]["added"], true, "{added}");
        }

        // 3. Each event names the credential that made it, not the account
        // that all three calls logged in as.
        let history = done(&a, &mut seen, "workspace_history", json!({"workspace": id})).await;
        let events: Vec<_> = history["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| json!([event["sequence"], event["operation"], event["caller"]]))
            .collect();
        assert_eq!(
            events,
            [
                json!([1, "create", agent]),
                json!([2, "add", person]),
                json!([3, "add", agent]),
            ],
            "{history}"
        );

        // 4. A `caller` argument is dropped, as any unknown argument is, and
        // the event still names the agent.
        let claimed = done(
            &a_agent,
            &mut seen,
            "workspace_add",
            json!({
                "request_id": "claim", "workspace": id, "caller": person,
                "entries": [{"kind": "note", "text": "who wrote this"}],
            }),
        )
        .await;
        assert_eq!(claimed["sequence"], 4, "{claimed}");
        let history = done(
            &a,
            &mut seen,
            "workspace_history",
            json!({"workspace": id, "after": 3}),
        )
        .await;
        let events = history["events"].as_array().unwrap();
        assert_eq!(events.len(), 1, "{history}");
        assert_eq!(events[0]["sequence"], 4, "{history}");
        assert_eq!(events[0]["caller"], agent, "{history}");

        // 5. Inside an entry the same claim is refused, and nothing is added.
        let before = done(
            &a_agent,
            &mut seen,
            "workspace_state",
            json!({"workspace": id}),
        )
        .await;
        let kinds: Vec<_> = before["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| json!([entry["kind"], entry["added_by"]]))
            .collect();
        assert_eq!(
            kinds,
            [
                json!(["item", person]),
                json!(["pin", agent]),
                json!(["note", agent]),
            ],
            "{before}"
        );
        let smuggled = call(
            &a_agent,
            &mut seen,
            "workspace_add",
            json!({
                "request_id": "smuggle", "workspace": id,
                "entries": [{"kind": "note", "text": "and this", "caller": person}],
            }),
        )
        .await;
        assert_eq!(smuggled["isError"], true, "{smuggled}");
        // Refused before dispatch, so it is plain text and not an envelope.
        assert!(
            smuggled["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("unknown field `caller`"),
            "{smuggled}"
        );
        let after = done(
            &a_agent,
            &mut seen,
            "workspace_state",
            json!({"workspace": id}),
        )
        .await;
        assert_eq!(after, before);

        // 6. A change that names a stale revision is a conflict. The pin is
        // the second entry, at its first revision.
        let pin = &before["entries"][1];
        assert_eq!(pin["revision"], 1, "{pin}");
        let pin = pin["id"].as_str().unwrap();
        refused(
            &a_agent,
            &mut seen,
            "workspace_change",
            json!({
                "request_id": "stale", "workspace": id, "entry": pin, "revision": 0,
                "note": "see part 5",
            }),
            "CONFLICT",
            &format!("entry '{pin}' is at revision 1, not 0"),
        )
        .await;

        // 7. One request id serves one call of a credential, whichever tool it
        // comes through: the agent's create has used this one.
        refused(
            &a_agent,
            &mut seen,
            "workspace_rename",
            json!({"request_id": "create", "workspace": id, "name": "another name"}),
            "CONFLICT",
            "request_id 'create' was used by this credential with a different payload",
        )
        .await;
        let after = done(
            &a_agent,
            &mut seen,
            "workspace_state",
            json!({"workspace": id}),
        )
        .await;
        assert_eq!(after, before);

        // 8. A's own list shows the workspace, so B's empty one is not a list
        // that shows nothing to anyone. The reply names the database it read.
        let listed = done(&a, &mut seen, "workspace_list", json!({})).await;
        assert_eq!(listed["workspaces"][0]["id"], id.as_str(), "{listed}");
        for mcp in [&b, &b_agent] {
            let listed = done(mcp, &mut seen, "workspace_list", json!({})).await;
            assert_eq!(
                listed,
                json!({"workspaces": [], "partial": false, "database": fx.b.database})
            );
        }

        for mcp in [&b, &b_agent] {
            // 9. The id alone opens nothing from B's side.
            refused(
                mcp,
                &mut seen,
                "workspace_state",
                json!({"workspace": id}),
                "NOT_FOUND",
                &format!("document not found: hades_ws_workspaces/{id}"),
            )
            .await;

            // 10. Nor does A's database by name, which the pool lookup refuses
            // in plain text before any login is used.
            let foreign = call(
                mcp,
                &mut seen,
                "workspace_list",
                json!({"db": fx.a.database}),
            )
            .await;
            assert_eq!(foreign["isError"], true, "{foreign}");
            assert_eq!(
                foreign["content"][0]["text"],
                format!(
                    "database '{}' is not held for this client (held: {})",
                    fx.a.database, fx.b.database
                )
            );
        }
        // B's reads made nothing there either.
        for name in COLLECTIONS {
            assert!(collection_is_absent(&b_db, name).await, "B has {name}");
        }

        // 11. The agent discards the workspace, which is all that a delete asks
        // for first. So only the tier check stands in the way of its delete.
        let discarded = done(
            &a_agent,
            &mut seen,
            "workspace_discard",
            json!({"request_id": "discard", "workspace": id}),
        )
        .await;
        assert_eq!(discarded["changed"], true, "{discarded}");
        refused(
            &a_agent,
            &mut seen,
            "workspace_delete",
            json!({"request_id": "delete", "workspace": id}),
            "ACCESS_DENIED",
            &format!(
                "workspace delete is held for the credential that owns database '{}'. \
                 This credential is an agent of 'a'.",
                fx.a.database
            ),
        )
        .await;
        let kept = done(
            &a_agent,
            &mut seen,
            "workspace_state",
            json!({"workspace": id}),
        )
        .await;
        assert_eq!(kept["workspace"]["discarded"], true, "{kept}");
        assert_eq!(kept["entries"], before["entries"], "{kept}");
        // The five accepted writes and nothing else: no refused call left one.
        let history = done(
            &a_agent,
            &mut seen,
            "workspace_history",
            json!({"workspace": id}),
        )
        .await;
        let operations: Vec<_> = history["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| event["operation"].clone())
            .collect();
        assert_eq!(
            operations,
            ["create", "add", "add", "add", "discard"],
            "{history}"
        );

        // 12. The task board is agent tier, so only the agent's gate refuses
        // this one. `task_create` never makes its collection, so it is made
        // here: without the gate the call would then store a task.
        crud::create_collection(&a_pool, "persephone_tasks", Some(2))
            .await
            .unwrap();
        refused(
            &a_agent,
            &mut seen,
            "task_create",
            json!({"title": "outside the workspace"}),
            "ACCESS_DENIED",
            &format!(
                "an agent credential writes only the workspace collections of database '{}'. \
                 'task.create' writes outside them.",
                fx.a.database
            ),
        )
        .await;
        let tasks = crud::count_collection(&a_pool, "persephone_tasks").await;
        assert_eq!(tasks.unwrap(), 0, "the refused call stored a task");

        // 13. The agent reads its user's home map, row for row, and writes
        // nothing into it (g13). B's agent finds no map in its own database.
        use hades_core::home::{CHOICES, CONTAINS, FILES, FOLDERS, ROOT_KEY, model::ApplyParams};
        for (name, kind) in [(FOLDERS, 2), (FILES, 2), (CHOICES, 2), (CONTAINS, 3)] {
            crud::create_collection(&a_pool, name, Some(kind))
                .await
                .unwrap();
        }
        let add = |key: &str, name: &str| {
            json!({"op": "add", "key": key, "parent": ROOT_KEY, "name": name,
                   "node": {"kind": "folder", "dev": "66306", "ino": "1835021", "repo": false}})
        };
        let folder = "3f8a1c5e9b2d4760a1c3e5f7092b4d68";
        hades_core::home::apply(
            &a_pool,
            ApplyParams {
                revision: 0,
                ops: vec![add(folder, "projects")],
                caller: Some("a".into()),
                files: None,
            },
        )
        .await
        .unwrap();
        let map = done(&a, &mut seen, "home_list", json!({})).await;
        assert_eq!(map["revision"], 1, "{map}");
        assert_eq!(map["rows"][0]["path"], "projects", "{map}");
        assert_eq!(done(&a_agent, &mut seen, "home_list", json!({})).await, map);
        let file = "5c0e7a21d9f64b8a93c1e4d6a8b02f75";
        for (tool, arguments) in [
            (
                "home_apply",
                json!({"revision": 1, "ops": [add(file, "more")]}),
            ),
            (
                "home_choose",
                json!({"set": [{"node": folder, "rule": "include"}]}),
            ),
            (
                "home_put",
                json!({"key": file, "sha256": "0".repeat(64), "size": 1,
                       "mtime": "2026-12-24T10:11:12.123456789Z"}),
            ),
        ] {
            refused(
                &a_agent,
                &mut seen,
                tool,
                arguments,
                "ACCESS_DENIED",
                "Agent session cannot invoke Provisioning-tier command on this endpoint",
            )
            .await;
        }
        assert_eq!(done(&a, &mut seen, "home_list", json!({})).await, map);
        let absent = tool_envelope(&call(&b_agent, &mut seen, "home_list", json!({})).await);
        assert_eq!(absent["error_code"], "NOT_FOUND", "{absent}");

        // 14. The user deletes it, on the same login: three entries, and the
        // five events above. One event is left, and it records the delete.
        let deleted = done(
            &a,
            &mut seen,
            "workspace_delete",
            json!({"request_id": "delete", "workspace": id}),
        )
        .await;
        assert_eq!(deleted["entries_erased"], 3, "{deleted}");
        assert_eq!(deleted["events_erased"], 5, "{deleted}");
        let history = done(&a, &mut seen, "workspace_history", json!({"workspace": id})).await;
        let events = history["events"].as_array().unwrap();
        assert_eq!(events.len(), 1, "{history}");
        assert_eq!(events[0]["operation"], "delete", "{history}");
        assert_eq!(events[0]["caller"], person, "{history}");

        // 15. No secret reached the log or a client.
        assert_agent_wall_kept_its_secrets(&fx, &log, &seen);
    })
    .await;
}

/// The point of proposals (g8): an agent proposes, its own commit is refused and
/// writes nothing, and only the credential that owns the database commits. As above,
/// an agent's calls log in as its user's account, so HADES's own checks are what
/// keep the agent out of the graph.
#[tokio::test]
async fn account_wall_proposals_over_mcp() {
    use crate::{seen_call as call, seen_done as done, seen_refused as refused};
    use hades_core::db::crud;

    with_temp_accounts("mcpprop", |fx| async move {
        let a_db = fx.client(&fx.a, &fx.a.database);
        let b_db = fx.client(&fx.b, &fx.b.database);
        let a_pool = ArangoPool::new(a_db.clone(), a_db.clone());
        crud::create_collection(&a_pool, "documents", Some(2))
            .await
            .unwrap();
        for key in ["paper-1", "paper-2"] {
            crud::insert_document(&a_pool, "documents", &json!({"_key": key, "title": key}))
                .await
                .unwrap();
        }
        let AgentWall {
            a,
            a_agent,
            b,
            b_agent,
            log,
            daemon: _daemon,
            _private,
        } = start_agent_wall(&fx).await;
        let mut seen = Vec::new();
        let agent = json!({"name": "a-agent", "role": "agent", "user": "a"});
        // What a decision can write: the graph, and the events of the workspaces.
        let counts = async || {
            let mut counts = Vec::new();
            for name in ["notes_nodes", "notes_edges", "hades_ws_events"] {
                counts.push(crud::count_collection(&a_pool, name).await.unwrap());
            }
            counts
        };

        // 1. The agent proposes a note that cites an entry, and a link.
        let created = done(
            &a_agent,
            &mut seen,
            "workspace_create",
            json!({"request_id": "create", "name": "claims"}),
        )
        .await;
        let id = created["workspace"].as_str().unwrap().to_string();
        let added = done(
            &a_agent,
            &mut seen,
            "workspace_add",
            json!({"request_id": "add", "workspace": id, "entries": [
                {"kind": "item", "target": "documents/paper-1", "excerpt": "as part 4 says"},
            ]}),
        )
        .await;
        let entry = added["entries"][0]["id"].clone();
        let note = done(
            &a_agent,
            &mut seen,
            "workspace_propose",
            json!({"request_id": "note", "workspace": id, "kind": "node", "label": "Claim",
                "evidence": [entry], "links": [{"to": "documents/paper-1", "relation": "found_in"}]}),
        )
        .await;
        assert_eq!(note["revision"], 1, "{note}");
        let link = done(
            &a_agent,
            &mut seen,
            "workspace_propose",
            json!({"request_id": "link", "workspace": id, "kind": "edge",
                "from": "documents/paper-1", "to": "documents/paper-2", "relation": "matches"}),
        )
        .await;
        let proposals = [note["proposal"].clone(), link["proposal"].clone()];
        let before = counts().await;
        assert_eq!(before[..2], [0, 0], "a proposal reached the graph");

        // 2. The agent's own decisions are refused and write nothing.
        for (i, proposal) in proposals.iter().enumerate() {
            for op in ["commit", "decline", "retract"] {
                refused(
                    &a_agent,
                    &mut seen,
                    &format!("workspace_{op}"),
                    json!({"request_id": format!("{op}-{i}"), "proposal": proposal, "revision": 1}),
                    "ACCESS_DENIED",
                    &format!(
                        "workspace {op} is held for the credential that owns database '{}'. \
                         This credential is an agent of 'a'.",
                        fx.a.database
                    ),
                )
                .await;
            }
        }
        assert_eq!(counts().await, before);

        // 3. Nothing of A's is listed or decided from B's side.
        for mcp in [&b, &b_agent] {
            let listed = done(mcp, &mut seen, "workspace_proposals", json!({})).await;
            assert_eq!(listed["proposals"], json!([]), "{listed}");
        }
        let foreign = call(
            &b,
            &mut seen,
            "workspace_commit",
            json!({"request_id": "foreign", "proposal": proposals[0], "revision": 1}),
        )
        .await;
        assert_eq!(foreign["isError"], true, "{foreign}");
        assert_eq!(tool_envelope(&foreign)["error_code"], "NOT_FOUND", "{foreign}");
        assert!(collection_is_absent(&b_db, "notes_nodes").await);

        // 4. The person reads both, each in the agent's name, and commits them.
        let pending = done(&a, &mut seen, "workspace_proposals", json!({})).await;
        let listed = pending["proposals"].as_array().unwrap();
        assert_eq!(listed.len(), 2, "{pending}");
        for proposal in listed {
            assert_eq!(proposal["proposed_by"], agent, "{proposal}");
        }
        let commit = |request: &str, proposal: &Value| {
            json!({"request_id": request, "proposal": proposal, "revision": 1})
        };
        let mut ids = Vec::new();
        for (i, proposal) in proposals.iter().enumerate() {
            let arguments = commit(&format!("person-{i}"), proposal);
            let done = done(&a, &mut seen, "workspace_commit", arguments).await;
            ids.push(done["created_ids"].clone());
        }
        let written: usize = ids.iter().map(|ids| ids.as_array().unwrap().len()).sum();
        assert_eq!(written, 3, "{ids:?}");
        let after = counts().await;
        assert_eq!(after[..2], [1, 2]);
        let arguments = commit("again", &proposals[0]);
        let again = done(&a, &mut seen, "workspace_commit", arguments).await;
        assert_eq!(again["created_ids"], ids[0], "{again}");
        assert_eq!(again["changed"], false, "{again}");
        assert_eq!(counts().await, after);

        // 5. The agent finds the note in the graph, with both names on it.
        let near = done(
            &a_agent,
            &mut seen,
            "graph_neighbors",
            json!({"vertex": "documents/paper-1", "graph": "notes"}),
        )
        .await;
        let note_id = ids[0]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .find_map(|id| id.strip_prefix("notes_nodes/"))
            .unwrap()
            .to_string();
        assert!(near.to_string().contains(&note_id), "{near}");
        let row = done(
            &a_agent,
            &mut seen,
            "db_get",
            json!({"collection": "notes_nodes", "key": note_id}),
        )
        .await;
        let row = row.to_string();
        for held in ["a-agent", "committed_by", "as part 4 says"] {
            assert!(row.contains(held), "no {held} in {row}");
        }

        // 6. The person takes both back.
        for (i, proposal) in proposals.iter().enumerate() {
            let arguments = commit(&format!("back-{i}"), proposal);
            done(&a, &mut seen, "workspace_retract", arguments).await;
        }
        assert_eq!(counts().await[..2], [0, 0]);

        // 7. Each event names its caller, and no refused call left one.
        let history = done(&a, &mut seen, "workspace_history", json!({"workspace": id})).await;
        let events: Vec<_> = history["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| json!([event["operation"], event["caller"]["name"]]))
            .collect();
        assert_eq!(
            events,
            [
                json!(["create", "a-agent"]),
                json!(["add", "a-agent"]),
                json!(["propose", "a-agent"]),
                json!(["propose", "a-agent"]),
                json!(["commit", "a"]),
                json!(["commit", "a"]),
                json!(["retract", "a"]),
                json!(["retract", "a"]),
            ],
            "{history}"
        );

        // 8. No secret reached the log or a client.
        assert_agent_wall_kept_its_secrets(&fx, &log, &seen);
    })
    .await;
}

/// Runs `hades user` as an operator does, and keeps all it printed for the
/// secret checks (s35).
struct UserCli {
    socket: PathBuf,
    root_password: String,
    service: String,
    clients: PathBuf,
    users: PathBuf,
    /// What each run printed, named by its subcommand and stream.
    printed: Vec<(String, String)>,
    /// Every secret the test knows by now, each as (kind, secret).
    secrets: Vec<(String, String)>,
}

impl UserCli {
    /// Register what a run with `args` may have written: every password file, and
    /// the file its `--token-file` names. A run that failed may have written them
    /// too, and one that is not there is no error (s35). A secret that is known
    /// already is not added again.
    fn learn_secrets(&mut self, args: &[&str]) {
        // A failure names the file and never what it holds.
        let read = |path: &Path| match std::fs::read(path) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).trim().to_string(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => panic!("{} cannot be read: {e}", path.display()),
        };
        let mut found = Vec::new();
        for entry in std::fs::read_dir(&self.users).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "password") {
                let account = path.file_stem().unwrap().to_string_lossy();
                let password = read(&path);
                if !password.is_empty() {
                    found.extend(password_forms(&account, &password));
                }
            }
        }
        if let Some(at) = args.iter().position(|arg| *arg == "--token-file") {
            let token = read(Path::new(args[at + 1]));
            if !token.is_empty() {
                found.push(("the token of this run".to_string(), token));
            }
        }
        for (kind, secret) in found {
            if self.secrets.iter().all(|(_, known)| *known != secret) {
                self.secrets.push((kind, secret));
            }
        }
    }

    /// `text` from a child process, fit to be printed.
    fn hide(&self, text: impl std::fmt::Display) -> String {
        hide_secrets(&text.to_string(), &self.secrets)
    }

    /// Not `assert_eq`, which would print a child's text as it is.
    fn assert_fields(&self, data: &Value, wanted: &[(&str, Value)]) {
        for (field, want) in wanted {
            assert!(
                data[field] == *want,
                "{field} is not {want}: {}",
                self.hide(data)
            );
        }
    }

    /// One run, which must exit 0 and report success. Returns its `data`.
    async fn run(&mut self, subcommand: &str, args: &[&str]) -> Value {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hades"));
        command
            .args(["user", subcommand])
            .args(args)
            .arg("--clients-file")
            .arg(&self.clients)
            .arg("--users-dir")
            .arg(&self.users)
            .arg("--arango-socket")
            .arg(&self.socket)
            .args(["--service-account", &self.service])
            // The only way the root password gets in.
            .env("ARANGO_ROOT_PASSWORD", &self.root_password)
            .env_remove("ARANGO_AUTH_ROOT_PASSWORD")
            // The runner's config names the test server's socket for both
            // routes, and a route is refused here. The install template names
            // this path. The command only compares it and connects to
            // `--arango-socket` (s35).
            .env("ARANGO_RO_SOCKET", hades_core::db::DIRECT_SOCKET)
            .env("ARANGO_RW_SOCKET", hades_core::db::DIRECT_SOCKET)
            // Every line the command can log, so the secret checks see it all.
            .env("RUST_LOG", "trace")
            .env("NO_COLOR", "1")
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true);
        let output = tokio::time::timeout(std::time::Duration::from_secs(120), command.output())
            .await
            .unwrap_or_else(|_| panic!("hades user {subcommand} did not finish"))
            .unwrap();
        // Lossy, because the error of a strict conversion holds the bytes.
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        // CI keeps this text, so a leak must not be printed by the very run
        // that shows it. That run may also be the one that made the secret, so
        // its files are read before any failure text is formed.
        self.learn_secrets(args);
        let shown = self.hide(format!("stdout={stdout}\nstderr={stderr}"));
        assert!(output.status.success(), "user {subcommand}: {shown}");
        let report: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|_| panic!("user {subcommand} printed no envelope: {shown}"));
        self.assert_fields(
            &report,
            &[
                ("success", json!(true)),
                ("command", json!(format!("user.{subcommand}"))),
            ],
        );
        // Without this a silent log would pass the secret checks.
        assert!(
            stderr.contains("ArangoDB request"),
            "user {subcommand} logged no request at trace level"
        );
        let run = self.printed.len() / 2 + 1;
        for (stream, text) in [("stdout", stdout), ("stderr", stderr)] {
            let place = format!("the {stream} of run {run}, user {subcommand}");
            self.printed.push((place, text));
        }
        report["data"].clone()
    }

    /// `user list` finds exactly these users, each as (name, tier, database),
    /// and nothing wrong. It has asked ArangoDB.
    async fn assert_list_is_clean(&mut self, users: &[(&str, &str, &str)]) {
        let data = self.run("list", &[]).await;
        let rows: Vec<Value> = users
            .iter()
            .map(|(name, tier, database)| {
                json!({"name":name, "tier":tier, "arango_user":name, "database":database,
                    "cert_sha256":null, "cert_not_after":null, "cert_days_left":null,
                    "agents":[], "differs":[]})
            })
            .collect();
        self.assert_fields(
            &data,
            &[
                ("users", json!(rows)),
                ("arango_checked", json!(true)),
                ("agents", json!([])),
                ("other_clients", json!([])),
                ("unfinished_setups", json!([])),
                // One of these leaves `success` true.
                ("ownerless_databases", json!([])),
                ("problems", json!([])),
            ],
        );
    }

    fn password_file(&self, account: &str) -> PathBuf {
        self.users.join(format!("{account}.password"))
    }

    /// The clients file, and every file of the users folder but the password
    /// files of `accounts`, as (place, text).
    fn files_without_secrets(&self, accounts: &[&str]) -> Vec<(String, String)> {
        let mut files = vec![self.clients.clone()];
        files.extend(
            std::fs::read_dir(&self.users)
                .unwrap()
                .map(|entry| entry.unwrap().path()),
        );
        files.retain(|path| !accounts.iter().any(|a| *path == self.password_file(a)));
        files
            .iter()
            .map(|path| {
                let bytes = std::fs::read(path).unwrap();
                (
                    path.display().to_string(),
                    String::from_utf8_lossy(&bytes).into_owned(),
                )
            })
            .collect()
    }
}

/// Whether ArangoDB itself lets this login list the collections of `database`.
/// No HADES check is in the path. Any answer but yes or a refusal is a failure:
/// a database that is missing must not look like a closed one (s35).
async fn arango_lets_in(
    server: &AuthServer,
    account: &str,
    password: &str,
    database: &str,
) -> bool {
    use hades_core::db::ArangoErrorKind::{Forbidden, Unauthorized};
    let client = server.client(account, password, database);
    match client.get("collection").await {
        Ok(_) => true,
        Err(e) if matches!(e.kind(), Unauthorized | Forbidden) => false,
        Err(e) => panic!("the login of '{account}' to '{database}' could not be tried: {e}"),
    }
}

/// A failure names the kind of secret and the place, and never the secret.
fn assert_no_secret(places: &[(String, String)], secrets: &[(String, String)]) {
    for (place, text) in places {
        for (kind, secret) in secrets {
            assert!(!secret.is_empty(), "{kind} is empty");
            assert!(!text.contains(secret.as_str()), "{place} holds {kind}");
        }
    }
}

/// A login's password, as it is and as the Basic header sends it.
fn password_forms(account: &str, password: &str) -> [(String, String); 2] {
    use base64::Engine;
    let header = base64::engine::general_purpose::STANDARD.encode(format!("{account}:{password}"));
    [
        (format!("the password of '{account}'"), password.to_string()),
        (format!("the Basic credentials of '{account}'"), header),
    ]
}

/// `text` with every secret replaced by its kind. Everything of a child process
/// that this test prints goes through here, because CI keeps it (s35). It has
/// no way to fail, so no failure of its own can show a secret.
fn hide_secrets(text: &str, secrets: &[(String, String)]) -> String {
    let mut text = text.to_string();
    for (kind, secret) in secrets.iter().filter(|(_, secret)| !secret.is_empty()) {
        text = text.replace(secret.as_str(), &format!("<{kind}>"));
    }
    text
}

/// The log at `path`, fit to be printed.
fn hidden_log(path: &Path, secrets: &[(String, String)]) -> String {
    match std::fs::read(path) {
        Ok(bytes) => hide_secrets(&String::from_utf8_lossy(&bytes), secrets),
        Err(e) => format!("the log cannot be read: {e}"),
    }
}

/// Prints the daemon's log when a later assertion fails: the log goes with its
/// tempdir, and CI is the only place where this test runs (s35).
struct LogOnPanic {
    log: PathBuf,
    secrets: Vec<(String, String)>,
}

impl Drop for LogOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let log = hidden_log(&self.log, &self.secrets);
            eprintln!("E2E: the daemon log at the failure:\n{log}");
        }
    }
}

/// The Basic forms are written out, so that a form that `password_forms` stops
/// giving is missed here. No server, so its name is outside the `account_wall_`
/// filter: that target must not count a pass that asked ArangoDB nothing.
#[test]
fn a_childs_output_is_printed_without_the_logins() {
    let mut secrets = Vec::from(password_forms("root", "fake-pw-root"));
    secrets.extend(password_forms("svc", "fake-pw-svc"));
    let text = "start root=fake-pw-root, Basic cm9vdDpmYWtlLXB3LXJvb3Q= middle\n\
                svc=fake-pw-svc, Basic c3ZjOmZha2UtcHctc3Zj, again fake-pw-root end";
    assert_eq!(
        hide_secrets(text, &secrets),
        "start root=<the password of 'root'>, Basic <the Basic credentials of 'root'> middle\n\
         svc=<the password of 'svc'>, Basic <the Basic credentials of 'svc'>, again \
         <the password of 'root'> end"
    );
}

/// What a run wrote is hidden in that run's own output, also when the test has
/// not read it yet. No server and no child process, so its name is outside the
/// `account_wall_` filter, as above (s35).
#[test]
fn what_a_run_wrote_is_hidden_in_its_own_output() {
    let dir = tempfile::tempdir().unwrap();
    let mut cli = UserCli {
        socket: dir.path().join("absent.sock"),
        root_password: "fake-pw-root".into(),
        service: "svc".into(),
        clients: dir.path().join("clients.yaml"),
        users: dir.path().join("users"),
        printed: Vec::new(),
        secrets: Vec::from(password_forms("root", "fake-pw-root")),
    };
    std::fs::create_dir(&cli.users).unwrap();
    let token = dir.path().join("laptop.token");
    let args = ["laptop", "--token-file", token.to_str().unwrap()];
    // A run that stopped before it wrote anything.
    cli.learn_secrets(&args);
    assert_eq!(cli.secrets.len(), 2);

    // `add`, then `rotate --password`, which has no token file.
    let text = "fake-pw-one, Basic bGFwdG9wOmZha2UtcHctb25l, fake-t0ken, fake-pw-root";
    let hidden = "<the password of 'laptop'>, Basic <the Basic credentials of 'laptop'>, \
                  <the token of this run>, <the password of 'root'>";
    std::fs::write(cli.password_file("laptop"), "fake-pw-one\n").unwrap();
    std::fs::write(&token, "fake-t0ken\n").unwrap();
    cli.learn_secrets(&args);
    assert_eq!(cli.hide(text), hidden);
    std::fs::write(cli.password_file("laptop"), "fake-pw-two\n").unwrap();
    cli.learn_secrets(&["laptop", "--password"]);
    assert_eq!(cli.hide("fake-pw-two"), "<the password of 'laptop'>");

    // The test registers the same secrets again, under its own names.
    cli.secrets.extend(password_forms("laptop", "fake-pw-one"));
    let own = ("the token of 'laptop'".to_string(), "fake-t0ken".into());
    cli.secrets.push(own);
    assert_eq!(cli.hide(text), hidden);
    let known = cli.secrets.len();
    cli.learn_secrets(&args);
    assert_eq!(cli.secrets.len(), known, "nothing is added twice");
}

/// `hades user add` makes two users, and the real daemon serves them from the
/// files the command wrote, with nothing done by hand between the two (g7, s35).
/// Like `account_wall_over_mcp` it needs a server with logins on, so only
/// `test_isolated_database.py --accounts` runs it for real.
#[tokio::test]
async fn account_wall_users_made_by_the_command() {
    use std::os::unix::fs::PermissionsExt;

    const SERVICE_PASSWORD: &str = "fake-pw-shared-for-tests";

    with_auth_server("usercmd", |fx| async move {
        // Printed for whoever reads the CI log, and kept for the secret checks.
        let mut said: Vec<(String, String)> = Vec::new();
        let mut say = |line: String| {
            eprintln!("E2E: {line}");
            said.push(("a printed line".into(), line));
        };

        // A stand-in for the shared account. `rw` on `_system` opens to it every
        // database without an explicit grant, so only the command's `none` can
        // shut it out (g7).
        let (service, service_db) = (fx.name("svc"), fx.name("svcdb"));
        let root = fx.root();
        root.post("database", &json!({"name":service_db}))
            .await
            .unwrap();
        let account = json!({"user":service, "passwd":SERVICE_PASSWORD, "active":true});
        root.post("user", &account).await.unwrap();
        for database in ["_system", service_db.as_str()] {
            root.put(
                &format!("user/{service}/database/{database}"),
                &json!({"grant":"rw"}),
            )
            .await
            .unwrap();
        }

        // The command refuses folders that others can write, and a new folder's
        // mode follows the umask, so every mode is set here.
        let private = tempfile::tempdir().unwrap();
        let folder = |name: &str, mode: u32| {
            let path = private.path().join(name);
            std::fs::create_dir(&path).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            path
        };
        let tokens = folder("tokens", 0o700);
        let tls = folder("tls", 0o700);
        let mut cli = UserCli {
            socket: fx.socket.clone(),
            root_password: fx.root_password.clone(),
            service: service.clone(),
            // Its own folder: `mcp_endpoint_file` writes a clients file too.
            clients: folder("etc", 0o750).join("clients.yaml"),
            users: folder("users", 0o750),
            printed: Vec::new(),
            secrets: Vec::from(password_forms("root", &fx.root_password)),
        };
        cli.secrets
            .extend(password_forms(&service, SERVICE_PASSWORD));

        // 1. The command makes both users.
        let (alpha, alpha_db) = (fx.name("alpha"), fx.name("alphadb"));
        let (beta, beta_db) = (fx.name("beta"), fx.name("betadb"));
        let users = [
            (alpha.as_str(), "provision", alpha_db.as_str()),
            (beta.as_str(), "read", beta_db.as_str()),
        ];
        let (mut passwords, mut bearers) = (Vec::new(), Vec::new());
        for (name, tier, database) in users {
            let token_file = tokens.join(name);
            let token_path = token_file.to_str().unwrap();
            let args = [
                name,
                "--db",
                database,
                "--tier",
                tier,
                "--token-file",
                token_path,
            ];
            let made = cli.run("add", &args).await;
            // Before the report is looked at, so that a failure cannot print them.
            let read = |path: &Path| std::fs::read_to_string(path).unwrap().trim().to_string();
            let (password, token) = (read(&cli.password_file(name)), read(&token_file));
            cli.secrets.extend(password_forms(name, &password));
            cli.secrets
                .push((format!("the token of '{name}'"), token.clone()));
            passwords.push(password);
            bearers.push(token);
            cli.assert_fields(
                &made,
                &[
                    ("name", json!(name)),
                    ("arango_user", json!(name)),
                    ("database", json!(database)),
                    ("tier", json!(tier)),
                    ("service_account", json!(service)),
                    ("resumed", json!(false)),
                    ("restart_required", json!(true)),
                ],
            );
        }

        // 2. ArangoDB is asked directly. Each login has a database that it gets
        // into, so a refusal is about the database and not about the password.
        for (account, password, open, closed) in [
            (
                &alpha,
                passwords[0].as_str(),
                &alpha_db,
                [&beta_db, "_system"],
            ),
            (
                &beta,
                passwords[1].as_str(),
                &beta_db,
                [&alpha_db, "_system"],
            ),
            (
                &service,
                SERVICE_PASSWORD,
                &service_db,
                [&alpha_db, &beta_db],
            ),
        ] {
            assert!(
                arango_lets_in(&fx, account, password, open).await,
                "'{account}' does not reach '{open}'"
            );
            for database in closed {
                assert!(
                    !arango_lets_in(&fx, account, password, database).await,
                    "'{account}' reaches '{database}'"
                );
            }
            say(format!(
                "ArangoDB lets '{account}' into '{open}' and refuses it {closed:?}"
            ));
        }

        // 3. The daemon starts as the stand-in on the files as they are.
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        let tls_token = tls.join("token");
        std::fs::write(&tls_token, "private-fixture-token\n").unwrap();
        let socket = private.path().join("daemon.sock");
        let log = private.path().join("daemon.log");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let child = Command::new(env!("CARGO_BIN_EXE_hades"))
            .args(["--db", &service_db, "daemon", "--socket"])
            .arg(&socket)
            .args(["--mcp-bind", &address.to_string()])
            .arg("--mcp-clients-file")
            .arg(&cli.clients)
            .arg("--mcp-users-dir")
            .arg(&cli.users)
            .args([
                "--mcp-tls-cert",
                mcp_endpoint_file(&tls_token, McpFile::Cert).as_str(),
                "--mcp-tls-key",
                mcp_endpoint_file(&tls_token, McpFile::Key).as_str(),
                "--mcp-require-accounts",
                // Matches no database here.
                "--mcp-db-prefix",
                "zz_unused_",
            ])
            .arg("--mcp-ingest-root")
            .arg(tree.path())
            .env("ARANGO_SOCKET", &fx.socket)
            .env("ARANGO_RO_SOCKET", &fx.socket)
            .env("ARANGO_RW_SOCKET", &fx.socket)
            .env("ARANGO_USERNAME", &service)
            .env("ARANGO_PASSWORD", SERVICE_PASSWORD)
            // The root login must not be what makes a call work.
            .env_remove("ARANGO_AUTH_ROOT_PASSWORD")
            .env_remove("ARANGO_ROOT_PASSWORD")
            .env("HADES_EMBEDDER_SOCKET", &embedder.socket)
            .env(
                "HADES_EXTRACTOR_SOCKET",
                embedder._directory.path().join("absent-extractor.sock"),
            )
            .env_remove("HADES_DISABLE_LATE_CHUNKING")
            .env_remove("HADES_DEFAULT_COLLECTION")
            .env("HADES_USE_GPU", "false")
            .env("TOKIO_WORKER_THREADS", "2")
            // The checks below read this log, so its level and form are fixed.
            .env("RUST_LOG", "info")
            .env("NO_COLOR", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut daemon = PrivateDaemon {
            child,
            ingests: Vec::new(),
        };
        tokio::time::timeout(std::time::Duration::from_secs(30), async {
            while tokio::net::UnixStream::connect(&socket).await.is_err() {
                assert!(
                    daemon.child.try_wait().unwrap().is_none(),
                    "the daemon exited: {}",
                    hidden_log(&log, &cli.secrets)
                );
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            let log = hidden_log(&log, &cli.secrets);
            panic!("the daemon did not start in time: {log}")
        });
        // From here on. It holds every secret the daemon read when it started.
        let _log_on_panic = LogOnPanic {
            log: log.clone(),
            secrets: cli.secrets.clone(),
        };

        // 4. Each token opens its own user's database, and no other. No call
        // names a database but the refused one.
        //
        // The daemon's log names the client of a call and not the ArangoDB
        // account, so the proof of the account is ArangoDB's. `db_collections`
        // sends the request that step 2 saw refused to both other logins the
        // daemon has, the stand-in and the other user. An answer from alpha's
        // database can therefore only have come to alpha's account.
        //
        // Each result is checked for secrets first: `tool_envelope` prints one
        // that it cannot read.
        for ((name, _, database), bearer) in users.iter().zip(&bearers) {
            let mcp = PrivateMcp::connect_as(address, bearer).await;
            for tool in ["orient", "db_collections"] {
                let result = mcp.call_tool_result(tool, json!({})).await;
                assert_no_secret(
                    &[(format!("a {tool} result"), result.to_string())],
                    &cli.secrets,
                );
                let answer = tool_envelope(&result);
                cli.assert_fields(&answer, &[("success", json!(true))]);
                cli.assert_fields(&answer["data"], &[("database", json!(database))]);
                if tool == "db_collections" {
                    let held = answer["data"]["collections"].as_array().unwrap();
                    // The mark that `user add` puts into the database it made.
                    assert!(
                        held.iter().any(|c| c["name"] == "hades_user_mark"),
                        "{name}: {}",
                        cli.hide(&answer)
                    );
                }
                say(format!(
                    "{tool} with the token of '{name}' answered from '{database}', which \
                     ArangoDB opens to no other login the daemon has: it ran as '{name}'"
                ));
            }
        }
        let mcp = PrivateMcp::connect_as(address, &bearers[0]).await;
        let refused = mcp
            .call_tool_result("db_collections", json!({"db":beta_db}))
            .await;
        assert_no_secret(&[("a refusal".into(), refused.to_string())], &cli.secrets);
        cli.assert_fields(&refused, &[("isError", json!(true))]);
        let why = format!("database '{beta_db}' is not held for this client (held: {alpha_db})");
        cli.assert_fields(&refused["content"][0], &[("text", json!(why))]);
        say(format!("'{alpha}' is refused '{beta_db}' by the daemon"));

        // 5. The files and ArangoDB agree about both users.
        cli.assert_list_is_clean(&users).await;
        say("user list finds nothing that differs".into());

        // 6. No secret got out, in all that was written so far.
        let written = |cli: &UserCli| {
            let log = std::fs::read_to_string(&log).unwrap();
            assert!(
                log.contains("mcp tool call"),
                "the daemon log was not captured"
            );
            let mut places = cli.files_without_secrets(&[&alpha, &beta]);
            places.push(("the daemon log".into(), log));
            places.extend(cli.printed.iter().cloned());
            places
        };
        assert_no_secret(&written(&cli), &cli.secrets);

        // 7. Last, because the running daemon still holds the old password:
        // nothing is asked of it after this. The only run of the command's own
        // `rotate --password` against a server.
        let rotated = cli.run("rotate", &[&alpha, "--password"]).await;
        let old = &passwords[0];
        let new = std::fs::read_to_string(cli.password_file(&alpha)).unwrap();
        let new = new.trim();
        cli.secrets.extend(password_forms(&alpha, new));
        cli.assert_fields(
            &rotated,
            &[
                ("name", json!(alpha)),
                ("password_rotated", json!(true)),
                ("token_rotated", json!(false)),
                ("restart_required", json!(true)),
            ],
        );
        // Not `assert_ne`, which would print both.
        assert!(new != old, "the password file still holds the old password");
        assert!(
            arango_lets_in(&fx, &alpha, new, &alpha_db).await,
            "the new password is refused"
        );
        let started = std::time::Instant::now();
        while arango_lets_in(&fx, &alpha, old, &alpha_db).await {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(10),
                "the old password still works"
            );
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        cli.assert_list_is_clean(&users).await;
        say(format!(
            "after user rotate, ArangoDB takes the new password of '{alpha}' and refuses the old"
        ));

        // 6 again, now with the new password and the two last runs.
        let places = written(&cli);
        assert_no_secret(&places, &cli.secrets);
        assert_no_secret(&said, &cli.secrets);
        eprintln!("E2E: no secret in {} outputs and files", places.len());
    })
    .await;
}

#[tokio::test]
async fn daemon_shutdown_reaps_running_ingestion_and_persists_failure() {
    with_temp_db(
        "daemon_ingest_shutdown",
        Fixtures::Codebase,
        |pool| async move {
            for signal in [libc::SIGTERM, libc::SIGINT] {
                let embedder = Embedder::new().await;
                embedder.hold.store(true, Ordering::SeqCst);
                let tree = tempfile::tempdir().unwrap();
                let source = tree.path().join("source");
                std::fs::create_dir(&source).unwrap();
                std::fs::write(
                    source.join("fixture.py"),
                    "def target():\n    return 'quartz_shutdown'\n",
                )
                .unwrap();
                let socket = tree.path().join("daemon.sock");
                let log = tree.path().join("daemon.log");
                let child = cli_command(
                    &pool,
                    &embedder,
                    &["daemon", "--socket", socket.to_str().unwrap()],
                )
                .env("HADES_USE_GPU", "false")
                .env("TOKIO_WORKER_THREADS", "2")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::fs::File::create(&log).unwrap())
                .spawn()
                .unwrap();
                let mut daemon = PrivateDaemon {
                    child,
                    ingests: Vec::new(),
                };
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    loop {
                        if tokio::net::UnixStream::connect(&socket).await.is_ok() {
                            break;
                        }
                        assert!(
                            daemon.child.try_wait().unwrap().is_none(),
                            "private daemon exited: {}",
                            std::fs::read_to_string(&log).unwrap()
                        );
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                })
                .await
                .unwrap();
                let before = snapshot_graph(&pool).await;
                let started = daemon_request(
                    &socket,
                    json!({"command":"ingest.start","params":{"path":source}}),
                )
                .await;
                assert_eq!(started["success"], true, "{started}");
                let job = started["data"]["job_id"].as_str().unwrap();
                let pid = started["data"]["pid"].as_u64().unwrap() as u32;
                daemon.ingests.push((pid, source.clone()));
                // The request connection has already closed. Detached ownership
                // must keep this actual ingestion alive while it awaits the mock.
                tokio::time::timeout(
                    std::time::Duration::from_secs(10),
                    embedder.entered.notified(),
                )
                .await
                .expect("private ingestion did not reach synthetic embedding");
                let status = daemon_request(
                    &socket,
                    json!({"command":"ingest.status","params":{"job_id":job}}),
                )
                .await;
                assert_eq!(status["data"]["status"], "running", "{status}");
                assert_eq!(status["data"]["owned_by_service"], true);
                assert!(std::path::Path::new(&format!("/proc/{pid}")).exists());
                let duplicate = daemon_request(
                    &socket,
                    json!({"command":"ingest.start","params":{"path":source}}),
                )
                .await;
                assert_eq!(duplicate["success"], false, "{duplicate}");
                // SAFETY: signal only the private daemon's unreaped direct child.
                assert_eq!(
                    unsafe { libc::kill(daemon.child.id().unwrap() as i32, signal) },
                    0
                );
                let exited =
                    tokio::time::timeout(std::time::Duration::from_secs(10), daemon.child.wait())
                        .await
                        .expect("private daemon did not drain ingestion")
                        .unwrap();
                assert!(
                    exited.success(),
                    "{}",
                    std::fs::read_to_string(&log).unwrap()
                );
                // Direct ingestion was reaped by the daemon before the daemon exit.
                assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::ESRCH)
                );
                let recorded = hades_core::db::crud::get_document(&pool, "hades_ingest_jobs", job)
                    .await
                    .unwrap();
                assert_eq!(recorded["status"], "failed", "{recorded}");
                assert!(recorded["detail"].as_str().unwrap().contains("shutdown"));
                assert_eq!(recorded["pid"], pid);
                assert!(recorded["finished_at"].is_string());
                assert_eq!(recorded["output_storage"], "bounded_job_record");
                assert_eq!(recorded["log_path"], Value::Null);
                assert_eq!(snapshot_graph(&pool).await, before);
                assert!(!socket.exists());
                embedder.hold.store(false, Ordering::SeqCst);
                embedder.release.notify_one();
                // A new daemon instance must admit a retry after the previous
                // owner durably recorded failure, and persist normal completion.
                let child = cli_command(
                    &pool,
                    &embedder,
                    &["daemon", "--socket", socket.to_str().unwrap()],
                )
                .env("HADES_USE_GPU", "false")
                .env("TOKIO_WORKER_THREADS", "2")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::fs::File::create(&log).unwrap())
                .spawn()
                .unwrap();
                let mut restarted = PrivateDaemon {
                    child,
                    ingests: Vec::new(),
                };
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    while tokio::net::UnixStream::connect(&socket).await.is_err() {
                        assert!(restarted.child.try_wait().unwrap().is_none());
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                })
                .await
                .unwrap();
                // Simulate an interrupted previous owner. Its saved PID is a
                // live, unrelated fixture process: neither PID existence nor
                // reuse establishes ownership for this new daemon instance.
                let stale_job = "0123456789abcdef0123456789abcdef";
                hades_core::db::crud::insert_document(
                    &pool,
                    "hades_ingest_jobs",
                    &json!({"_key":stale_job,"status":"running",
                        "owner_instance":recorded["owner_instance"],
                        "pid":std::process::id(),"path":source}),
                )
                .await
                .unwrap();
                let stale_before =
                    hades_core::db::crud::get_document(&pool, "hades_ingest_jobs", stale_job)
                        .await
                        .unwrap();
                let stale_status = daemon_request(
                    &socket,
                    json!({"command":"ingest.status","params":{"job_id":stale_job}}),
                )
                .await;
                assert_eq!(stale_status["success"], true, "{stale_status}");
                assert_eq!(stale_status["data"]["status"], "recovery_required");
                assert_eq!(stale_status["data"]["recorded_status"], "running");
                assert_eq!(stale_status["data"]["owned_by_service"], false);
                let refused = daemon_request(
                    &socket,
                    json!({"command":"ingest.start","params":{"path":source}}),
                )
                .await;
                assert_eq!(refused["success"], false, "{refused}");
                assert_eq!(
                    hades_core::db::crud::get_document(&pool, "hades_ingest_jobs", stale_job)
                        .await
                        .unwrap(),
                    stale_before,
                    "reading or refusing an unowned job must not rewrite its record"
                );
                assert_eq!(snapshot_graph(&pool).await, before);
                // Only this disposable fixture is reconciled explicitly. The
                // daemon must never infer a terminal outcome from a saved PID.
                hades_core::db::crud::update_document(
                    &pool,
                    "hades_ingest_jobs",
                    stale_job,
                    &json!({"status":"failed","detail":"fixture-only reconciliation"}),
                )
                .await
                .unwrap();
                let retry = daemon_request(
                    &socket,
                    json!({"command":"ingest.start","params":{"path":source}}),
                )
                .await;
                assert_eq!(retry["success"], true, "{retry}");
                let retry_job = retry["data"]["job_id"].as_str().unwrap();
                let retry_pid = retry["data"]["pid"].as_u64().unwrap() as u32;
                restarted.ingests.push((retry_pid, source.clone()));
                let completed = tokio::time::timeout(std::time::Duration::from_secs(20), async {
                    loop {
                        let status = daemon_request(
                            &socket,
                            json!({"command":"ingest.status","params":{"job_id":retry_job}}),
                        )
                        .await;
                        assert_eq!(status["success"], true, "{status}");
                        match status["data"]["status"].as_str() {
                            Some("running" | "starting") => {
                                tokio::time::sleep(std::time::Duration::from_millis(20)).await
                            }
                            _ => break status["data"].clone(),
                        }
                    }
                })
                .await
                .unwrap();
                assert_eq!(completed["status"], "completed", "{completed}");
                assert_eq!(completed["result"]["success"], true);
                assert_ne!(completed["owner_instance"], recorded["owner_instance"]);
                assert_eq!(unsafe { libc::kill(retry_pid as i32, 0) }, -1);
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::ESRCH)
                );
                validate(&pool, &embedder).await;
                assert_eq!(
                    unsafe { libc::kill(restarted.child.id().unwrap() as i32, signal) },
                    0
                );
                assert!(
                    tokio::time::timeout(
                        std::time::Duration::from_secs(10),
                        restarted.child.wait()
                    )
                    .await
                    .unwrap()
                    .unwrap()
                    .success()
                );
                assert!(!socket.exists());
                hades_core::db::crud::delete_document(&pool, "hades_ingest_jobs", stale_job)
                    .await
                    .unwrap();
            }
        },
    )
    .await;
}

#[tokio::test]
async fn ingest_query_modify_move_delete_and_partial_failure_recover() {
    with_temp_db("cli_lifecycle", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        let provider = root.join("provider.py");
        let consumer = root.join("consumer.py");
        std::fs::write(&provider, "def target():\n    return 'quartz_original'\n").unwrap();
        std::fs::write(&consumer, "from provider import target\n\ndef caller():\n    return target()\n").unwrap();
        let original_key = keys::scoped_file_key(root.to_str().unwrap(), "provider.py");
        let first = ingest(&pool, &embedder, root).await;
        assert_eq!(first["code"]["completed"], 2);
        assert_eq!(first["code"]["embedding"]["files_with_embedding_failures"], 0);
        assert!(first["code"]["embedding"]["total_embeddings"].as_u64().unwrap() > 0);
        validate(&pool, &embedder).await;
        assert_hit(&search(&pool, &embedder, "quartz").await, &original_key, "quartz_original");
        let repeated = ingest(&pool, &embedder, root).await;
        assert_eq!(repeated["code"]["skipped"], 2);

        // Content changes and definition-line shifts must update text/vectors
        // and re-point the unchanged consumer's inbound symbol edges.
        std::fs::write(&provider, "# moved definition\n\ndef target():\n    return 'sapphire_revised'\n").unwrap();
        ingest(&pool, &embedder, root).await;
        validate(&pool, &embedder).await;
        let changed = search(&pool, &embedder, "sapphire").await;
        assert_hit(&changed, &original_key, "sapphire_revised");
        assert!(!changed.to_string().contains("quartz_original"));

        let renamed = root.join("renamed.py");
        std::fs::rename(&provider, &renamed).unwrap();
        std::fs::write(&consumer, "from renamed import target\n\ndef caller():\n    return target()\n").unwrap();
        ingest(&pool, &embedder, root).await;
        let drift = cli(&pool, &embedder, &["codebase", "drift", root.to_str().unwrap(), "--full"], true).await;
        assert_eq!(drift["stale"]["keys"], json!([original_key]));
        cli(&pool, &embedder, &["codebase", "retire", "--file", &original_key, "--yes"], true).await;
        validate(&pool, &embedder).await;
        let moved_key = keys::scoped_file_key(root.to_str().unwrap(), "renamed.py");
        assert_hit(&search(&pool, &embedder, "sapphire").await, &moved_key, "sapphire_revised");

        // Extraction setup fails, but the code phase must remain durable and
        // the top-level batch must report failure. No real extractor is used.
        std::fs::write(root.join("notes.md"), "A document needing extraction.\n").unwrap();
        std::fs::write(&consumer, "from renamed import target\n\ndef caller():\n    # recovered_code_phase\n    return target()\n").unwrap();
        let partial = cli(&pool, &embedder, &["ingest", root.to_str().unwrap()], false).await;
        assert!(partial["document_phase_error"].as_str().is_some(), "{partial}");
        assert_eq!(partial["code"]["failed"], 0);
        validate(&pool, &embedder).await;
        let recovered = search(&pool, &embedder, "consumer").await;
        assert!(recovered.to_string().contains("recovered_code_phase"));
        std::fs::remove_file(root.join("notes.md")).unwrap();
        let retry = ingest(&pool, &embedder, root).await;
        assert_eq!(retry["code"]["skipped"], 2);

        std::fs::remove_file(renamed).unwrap();
        std::fs::remove_file(consumer).unwrap();
        let drift = cli(&pool, &embedder, &["codebase", "drift", root.to_str().unwrap(), "--full"], true).await;
        assert_eq!(drift["stale"]["count"], 2);
        for key in drift["stale"]["keys"].as_array().unwrap() {
            cli(&pool, &embedder, &["codebase", "retire", "--file", key.as_str().unwrap(), "--yes"], true).await;
        }
        validate(&pool, &embedder).await;
        assert_eq!(search(&pool, &embedder, "sapphire").await["result_count"], 0);
        for collection in ["codebase_files", "codebase_chunks", "codebase_symbols", "codebase_embeddings"] {
            assert_eq!(hades_core::db::crud::count_collection(&pool, collection).await.unwrap(), 0);
        }
    }).await;
}

/// The tree ingest ends by building the vector index, and a search says it used
/// it (s32). The embedder serves only the task `code`, so a search through the
/// index that embedded its query with another adapter fails here.
#[tokio::test]
async fn tree_ingest_builds_the_index_over_the_bar_and_search_names_it() {
    with_temp_db("ingest_index_tail", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::for_task("code").await;
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        for (name, marker) in [
            ("one", "quartz"),
            ("two", "quartz"),
            ("three", "sapphire"),
            ("four", "sapphire"),
            ("five", "granite"),
            ("six", "granite"),
        ] {
            std::fs::write(
                root.join(format!("{name}.py")),
                format!("def {name}():\n    return '{marker}_{name}'\n"),
            )
            .unwrap();
        }
        let report = |data: &Value| {
            data["vector_index"]
                .as_array()
                .unwrap_or_else(|| panic!("no vector_index array: {data}"))
                .iter()
                .find(|r| r["collection"] == "codebase_embeddings")
                .cloned()
                .unwrap()
        };

        // The default bar is 2,000, so nothing is built and the envelope says
        // so, with one report per vector collection.
        let first = ingest(&pool, &embedder, root).await;
        assert_eq!(report(&first)["outcome"], "none", "{first}");
        assert_eq!(report(&first)["reason"], "below_threshold", "{first}");
        let reported: Vec<_> = first["vector_index"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["collection"].as_str().unwrap().to_string())
            .collect();
        let expected: Vec<_> = hades_core::db::vector_index::vector_sources()
            .iter()
            .map(|source| source.collection.to_string())
            .collect();
        assert_eq!(reported, expected);
        let scanned = search(&pool, &embedder, "quartz").await;
        assert_eq!(scanned["ranking"], "exact", "{scanned}");
        assert_eq!(scanned["ranking_reason"], "no_index", "{scanned}");

        // The same ingest under a bar of 2 builds, though every file is
        // unchanged and skipped. The config file is outside the tree.
        let config = tempfile::tempdir().unwrap();
        let bar = config.path().join("bar.yaml");
        std::fs::write(&bar, "vector_index:\n  min_vectors: 2\n").unwrap();
        let output = cli_command(&pool, &embedder, &["ingest", root.to_str().unwrap()])
            .env("HADES_CONFIG", &bar)
            .output()
            .await
            .unwrap();
        assert!(
            output.status.success(),
            "stdout={}\nstderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let second: Value = serde_json::from_slice(&output.stdout).unwrap();
        let second = &second["data"];
        assert_eq!(second["code"]["skipped"], 6, "{second}");
        assert_eq!(report(second)["outcome"], "built", "{second}");

        let found = search(&pool, &embedder, "quartz").await;
        assert_eq!(found["ranking"], "index", "{found}");
        assert_eq!(found["ranking_reason"], "index_ready", "{found}");
        let exact = cli(
            &pool,
            &embedder,
            &[
                "db",
                "query",
                "quartz",
                "--collection",
                "codebase",
                "--limit",
                "10",
                "--exact",
            ],
            true,
        )
        .await;
        assert_eq!(exact["ranking"], "exact", "{exact}");
        assert_eq!(exact["ranking_reason"], "requested", "{exact}");
        // Equal scores are ordered by key on both paths, so the best hit is the
        // same row and not only the same score.
        let best = exact["results"][0]["file_key"].as_str().unwrap();
        assert_hit(&exact, best, "quartz");
        assert_hit(&found, best, "quartz");

        // A changed file goes through the ingest's own write path into the
        // indexed collection: a stream transaction that removes the old rows
        // and posts the new ones. The index has to follow both (s32).
        std::fs::write(
            root.join("one.py"),
            "def one():\n    return 'sapphire_changed'\n",
        )
        .unwrap();
        let changed = ingest(&pool, &embedder, root).await;
        // `completed` counts the skipped files too.
        assert_eq!(changed["code"]["completed"], 6, "{changed}");
        assert_eq!(changed["code"]["skipped"], 5, "{changed}");
        assert_eq!(report(&changed)["outcome"], "kept", "{changed}");
        let key = keys::scoped_file_key(root.to_str().unwrap(), "one.py");
        let new_text = search(&pool, &embedder, "sapphire").await;
        assert_eq!(new_text["ranking"], "index", "{new_text}");
        let hit = new_text["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|hit| hit["file_key"] == key.as_str())
            .unwrap_or_else(|| panic!("the changed file is not found: {new_text}"));
        assert!(
            hit["text"].as_str().unwrap().contains("sapphire_changed"),
            "{hit}"
        );
        assert_eq!(hit["score"], 1.0, "{hit}");
        let old_text = search(&pool, &embedder, "quartz").await;
        assert_eq!(old_text["ranking"], "index", "{old_text}");
        for answer in [&new_text, &old_text] {
            assert!(!answer.to_string().contains("quartz_one"), "{answer}");
        }

        // A document phase that cannot start (there is no extractor) still
        // fails the ingest as it did before, and the tail still reports.
        std::fs::write(root.join("notes.md"), "A document needing extraction.\n").unwrap();
        let failed = cli(&pool, &embedder, &["ingest", root.to_str().unwrap()], false).await;
        assert!(failed["document_phase_error"].is_string(), "{failed}");
        assert_eq!(failed["outcome"], "failed", "{failed}");
        assert_eq!(report(&failed)["outcome"], "kept", "{failed}");
    })
    .await;
}

#[tokio::test]
async fn failed_chunk_replacement_preserves_previous_file_graph() {
    with_temp_db("failed_replace", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        let file = tree.path().join("provider.py");
        std::fs::write(&file, "def target():\n    return 'quartz_original'\n").unwrap();
        std::fs::write(tree.path().join("consumer.py"), "from provider import target\n\ndef caller():\n    return target()\n").unwrap();
        ingest(&pool, &embedder, tree.path()).await;
        let before = snapshot_graph(&pool).await;
        let before_chunks = hades_core::db::crud::count_collection(&pool, "codebase_chunks").await.unwrap();
        let before_symbols = hades_core::db::crud::count_collection(&pool, "codebase_symbols").await.unwrap();
        assert!(before_chunks > 0 && before_symbols > 0);
        pool.writer().put("collection/codebase_chunks/properties", &json!({
            "schema": {"level":"strict", "message":"isolated replacement rejection", "rule": {
                "type":"object", "required":["audit_required_marker"]
            }}
        })).await.unwrap();
        std::fs::write(&file, "# shifted\n\ndef target():\n    return 'sapphire_revised'\n").unwrap();
        let failed = cli(&pool, &embedder, &["ingest", tree.path().to_str().unwrap()], false).await;
        let after_chunks = hades_core::db::crud::count_collection(&pool, "codebase_chunks").await.unwrap();
        let after_symbols = hades_core::db::crud::count_collection(&pool, "codebase_symbols").await.unwrap();
        println!("FAILED_REPLACEMENT_EVIDENCE {}", json!({"before_chunks":before_chunks,"before_symbols":before_symbols,"after_chunks":after_chunks,"after_symbols":after_symbols,"report":failed}));
        assert_eq!(after_chunks, before_chunks, "failed replacement must preserve committed chunks");
        assert_eq!(after_symbols, before_symbols, "failed replacement must preserve committed symbols");
        assert_eq!(snapshot_graph(&pool).await, before, "failed replacement must preserve full graph contents");
        pool.writer().put("collection/codebase_chunks/properties", &json!({"schema": null})).await.unwrap();
        ingest(&pool, &embedder, tree.path()).await;
        validate(&pool, &embedder).await;
        let key = keys::scoped_file_key(tree.path().to_str().unwrap(), "provider.py");
        assert_hit(&search(&pool, &embedder, "sapphire").await, &key, "sapphire_revised");
    }).await;
}

async fn snapshot_graph(pool: &ArangoPool) -> Value {
    let mut snapshot = serde_json::Map::new();
    for (collection, _) in hades_core::db::collections::CODEBASE.all_collections() {
        let result = hades_core::db::query::query(
            pool,
            "FOR d IN @@collection SORT d._key RETURN UNSET(d, '_rev')",
            Some(&json!({"@collection":collection})),
            None,
            false,
            hades_core::db::query::ExecutionTarget::Writer,
        )
        .await
        .unwrap();
        snapshot.insert(collection.into(), json!(result.results));
    }
    Value::Object(snapshot)
}

#[tokio::test]
async fn embedding_failure_preserves_committed_graph_before_transaction() {
    with_temp_db(
        "embedding_rollback",
        Fixtures::Codebase,
        |pool| async move {
            let embedder = Embedder::new().await;
            let tree = tempfile::tempdir().unwrap();
            let file = tree.path().join("provider.py");
            std::fs::write(&file, "def target():\n    return 'quartz_original'\n").unwrap();
            ingest(&pool, &embedder, tree.path()).await;
            let before = snapshot_graph(&pool).await;
            std::fs::write(&file, "def target():\n    return 'sapphire_revised'\n").unwrap();
            embedder.fail.store(true, Ordering::SeqCst);
            let failed = cli(
                &pool,
                &embedder,
                &["ingest", tree.path().to_str().unwrap()],
                false,
            )
            .await;
            assert_eq!(
                failed["code"]["embedding"]["files_with_embedding_failures"],
                1
            );
            assert_eq!(snapshot_graph(&pool).await, before);
            embedder.fail.store(false, Ordering::SeqCst);
            ingest(&pool, &embedder, tree.path()).await;
            validate(&pool, &embedder).await;
        },
    )
    .await;
}

#[tokio::test]
async fn relationship_failure_is_retried_without_force() {
    with_temp_db(
        "relationship_retry",
        Fixtures::Codebase,
        |pool| async move {
            let embedder = Embedder::new().await;
            let tree = tempfile::tempdir().unwrap();
            std::fs::write(
                tree.path().join("provider.py"),
                "def target():\n    return 'quartz'\n",
            )
            .unwrap();
            std::fs::write(
                tree.path().join("consumer.py"),
                "from provider import target\n\ndef caller():\n    return target()\n",
            )
            .unwrap();
            pool.writer().put("collection/codebase_calls_edges/properties", &json!({
            "schema":{"level":"strict","rule":{"type":"object","required":["fault_marker"]}}
        })).await.unwrap();
            let failure = cli(
                &pool,
                &embedder,
                &["ingest", tree.path().to_str().unwrap()],
                false,
            )
            .await;
            assert_eq!(failure["code"]["import_edges"], 0);
            assert_eq!(failure["code"]["python_call_edges"], 0);
            assert!(
                failure["code"]["relationship_error"]
                    .as_str()
                    .unwrap()
                    .contains("failed to atomically store")
            );

            for name in ["provider.py", "consumer.py"] {
                let key = keys::scoped_file_key(tree.path().to_str().unwrap(), name);
                assert_eq!(
                    pool.reader()
                        .get(&format!("document/codebase_files/{key}"))
                        .await
                        .unwrap()["relationships_pending"],
                    true
                );
            }
            for collection in ["codebase_imports_edges", "codebase_calls_edges"] {
                assert_eq!(
                    hades_core::db::crud::count_collection(&pool, collection)
                        .await
                        .unwrap(),
                    0
                );
            }
            pool.writer()
                .put(
                    "collection/codebase_calls_edges/properties",
                    &json!({"schema":null}),
                )
                .await
                .unwrap();
            let retry = ingest(&pool, &embedder, tree.path()).await;
            assert_eq!(retry["code"]["skipped"], 0);
            assert!(
                retry["code"]["python_call_edges"].as_u64().unwrap() > 0,
                "{retry}"
            );
            for name in ["provider.py", "consumer.py"] {
                let key = keys::scoped_file_key(tree.path().to_str().unwrap(), name);
                assert_eq!(
                    pool.reader()
                        .get(&format!("document/codebase_files/{key}"))
                        .await
                        .unwrap()["relationships_pending"],
                    false
                );
            }
            validate(&pool, &embedder).await;
            assert_eq!(
                ingest(&pool, &embedder, tree.path()).await["code"]["skipped"],
                2
            );
        },
    )
    .await;
}

#[tokio::test]
async fn changed_consumer_keeps_relationships_to_unchanged_provider() {
    with_temp_db("unchanged_provider", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        std::fs::write(tree.path().join("provider.py"), "def target():\n    return 'quartz'\n").unwrap();
        let consumer = tree.path().join("consumer.py");
        std::fs::write(&consumer, "from provider import target\n\ndef caller():\n    return target()\n").unwrap();
        ingest(&pool, &embedder, tree.path()).await;
        let before = snapshot_graph(&pool).await;
        assert!(!before["codebase_calls_edges"].as_array().unwrap().is_empty());
        std::fs::write(&consumer, "from provider import target\n\ndef caller():\n    # revised consumer body\n    return target()\n").unwrap();
        let updated = ingest(&pool, &embedder, tree.path()).await;
        assert_eq!(updated["code"]["skipped"], 1);
        let after = snapshot_graph(&pool).await;
        assert_eq!(after["codebase_calls_edges"], before["codebase_calls_edges"], "unchanged provider must remain a resolution target");
        assert_eq!(after["codebase_imports_edges"], before["codebase_imports_edges"]);
        validate(&pool, &embedder).await;
    }).await;
}

#[tokio::test]
async fn killed_cli_during_embedding_preserves_graph_and_retries() {
    with_temp_db(
        "killed_preparation",
        Fixtures::Codebase,
        |pool| async move {
            let embedder = Embedder::new().await;
            let tree = tempfile::tempdir().unwrap();
            let file = tree.path().join("provider.py");
            std::fs::write(&file, "def target():\n    return 'quartz'\n").unwrap();
            ingest(&pool, &embedder, tree.path()).await;
            let before = snapshot_graph(&pool).await;
            std::fs::write(&file, "# move\ndef target():\n    return 'sapphire'\n").unwrap();
            embedder.hold.store(true, Ordering::SeqCst);
            let mut child =
                cli_command(&pool, &embedder, &["ingest", tree.path().to_str().unwrap()])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .unwrap();
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                embedder.entered.notified(),
            )
            .await
            .expect("CLI never reached the controlled embedding request");
            child.start_kill().unwrap();
            let status = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
                .await
                .expect("test CLI did not exit")
                .unwrap();
            assert!(!status.success());
            assert_eq!(
                snapshot_graph(&pool).await,
                before,
                "process interruption during preparation must preserve all collections"
            );
            embedder.hold.store(false, Ordering::SeqCst);
            embedder.release.notify_one();
            let retry = ingest(&pool, &embedder, tree.path()).await;
            assert_eq!(retry["code"]["failed"], 0);
            validate(&pool, &embedder).await;
            let key = keys::scoped_file_key(tree.path().to_str().unwrap(), "provider.py");
            assert_hit(
                &search(&pool, &embedder, "sapphire").await,
                &key,
                "sapphire",
            );
        },
    )
    .await;
}

#[tokio::test]
async fn explicitly_unparsed_provider_preserves_registered_language_targets() {
    with_temp_db("unparsed_target", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path().to_str().unwrap();
        std::fs::write(
            tree.path().join("provider.legacy"),
            "def target():\n    return 'quartz'\n",
        )
        .unwrap();
        let consumer = tree.path().join("consumer.py");
        std::fs::write(
            &consumer,
            "from provider import target\n\ndef caller():\n    return target()\n",
        )
        .unwrap();
        cli(
            &pool,
            &embedder,
            &[
                "codebase",
                "ingest",
                tree.path().join("provider.legacy").to_str().unwrap(),
                "--language",
                "python",
            ],
            true,
        )
        .await;
        cli(
            &pool,
            &embedder,
            &["codebase", "ingest", root, "--unparsed-ext", "legacy"],
            true,
        )
        .await;
        let before = snapshot_graph(&pool).await;
        assert!(
            !before["codebase_calls_edges"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        std::fs::write(
            &consumer,
            "from provider import target\n\ndef caller():\n    # changed\n    return target()\n",
        )
        .unwrap();
        let result = cli(
            &pool,
            &embedder,
            &["codebase", "ingest", root, "--unparsed-ext", "legacy"],
            true,
        )
        .await;
        assert_eq!(result["skipped"], 1);
        let after = snapshot_graph(&pool).await;
        assert_eq!(
            after["codebase_calls_edges"],
            before["codebase_calls_edges"]
        );
        assert_eq!(
            after["codebase_imports_edges"],
            before["codebase_imports_edges"]
        );
        let key = keys::scoped_file_key(root, "provider.legacy");
        let provider = pool
            .reader()
            .get(&format!("document/codebase_files/{key}"))
            .await
            .unwrap();
        assert_eq!(provider["analysis_tier"], "semantic");
        assert_eq!(provider["language"], "Python");
        validate(&pool, &embedder).await;
    })
    .await;
}

#[tokio::test]
async fn analyzer_failure_retains_summary_and_failure_envelope() {
    use std::os::unix::fs::PermissionsExt;
    with_temp_db("analyzer_failure", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        std::fs::create_dir(tree.path().join("src")).unwrap();
        std::fs::write(tree.path().join("Cargo.toml"), "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\nedition = \"2024\"\n").unwrap();
        std::fs::write(tree.path().join("src/lib.rs"), "pub fn target() -> u32 { 7 }\n").unwrap();
        let tools = tempfile::tempdir().unwrap();
        let analyzer = tools.path().join("failing-analyzer");
        std::fs::write(&analyzer, "#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'rust-analyzer fixture'; exit 0; fi\nexit 1\n").unwrap();
        std::fs::set_permissions(&analyzer, std::fs::Permissions::from_mode(0o700)).unwrap();
        for direct in [true, false] {
            let root = tree.path().to_str().unwrap();
            let args = if direct { vec!["codebase", "ingest", root] } else { vec!["ingest", root] };
            let output = tokio::time::timeout(std::time::Duration::from_secs(30),
                cli_command(&pool, &embedder, &args).env("HADES_RUST_ANALYZER_PATH", &analyzer).output())
                .await.expect("failing analyzer did not terminate promptly").unwrap();
            assert!(!output.status.success());
            let report: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("missing JSON summary: {error}; stderr={}", String::from_utf8_lossy(&output.stderr)));
            assert_eq!(report["success"], false, "{report}");
            let code = if direct { &report["data"] } else { &report["data"]["code"] };
            assert_eq!(code["completed"], 1, "file commit must remain visible: {report}");
            assert!(code["enrichment_error"].as_str().unwrap().contains("rust-analyzer"), "{report}");
            assert_eq!(code["rust_analyzer"]["crates_analyzed"], 0);
        }
        assert!(hades_core::db::crud::count_collection(&pool, "codebase_chunks").await.unwrap() > 0);
        validate(&pool, &embedder).await;
    }).await;
}

#[tokio::test]
async fn partial_extraction_failure_is_not_marked_as_empty_success() {
    use std::os::unix::fs::PermissionsExt;
    with_temp_db(
        "partial_extraction",
        Fixtures::Codebase,
        |pool| async move {
            let embedder = Embedder::new().await;
            let tree = tempfile::tempdir().unwrap();
            std::fs::create_dir(tree.path().join("src")).unwrap();
            std::fs::write(
                tree.path().join("Cargo.toml"),
                "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
            )
            .unwrap();
            std::fs::write(tree.path().join("src/lib.rs"), "mod broken;\n").unwrap();
            std::fs::write(
                tree.path().join("src/broken.rs"),
                "pub fn target() -> u32 { 7 }\n",
            )
            .unwrap();
            let scripts = tempfile::tempdir().unwrap();
            let analyzer = scripts.path().join("partial-analyzer");
            std::fs::write(&analyzer, include_str!("fixtures/partial_analyzer.py")).unwrap();
            std::fs::set_permissions(&analyzer, std::fs::Permissions::from_mode(0o700)).unwrap();
            let root = tree.path().to_str().unwrap();
            let output = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                cli_command(&pool, &embedder, &["codebase", "ingest", root])
                    .env("HADES_RUST_ANALYZER_PATH", &analyzer)
                    .output(),
            )
            .await
            .expect("partial analyzer fixture timed out")
            .unwrap();
            assert!(
                !output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            let report: Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(report["success"], false);
            let data = &report["data"];
            assert_eq!(data["completed"], 2);
            assert_eq!(data["rust_analyzer"]["crates_analyzed"], 1);
            assert_eq!(
                data["rust_analyzer"]["failed_files"]
                    .as_array()
                    .unwrap()
                    .len(),
                1
            );
            assert!(
                data["enrichment_error"]
                    .as_str()
                    .unwrap()
                    .contains("src/broken.rs")
            );
            for (path, expected) in [("src/lib.rs", json!(true)), ("src/broken.rs", Value::Null)] {
                let key = keys::scoped_file_key(root, path);
                assert_eq!(
                    pool.reader()
                        .get(&format!("document/codebase_files/{key}"))
                        .await
                        .unwrap()["ra_analyzed"],
                    expected
                );
            }
            validate(&pool, &embedder).await;
        },
    )
    .await;
}

#[tokio::test]
async fn failed_workspace_is_not_hidden_by_another_successful_workspace() {
    use std::os::unix::fs::PermissionsExt;
    with_temp_db("partial_workspace", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        for name in ["successful", "failed"] {
            let root = tree.path().join(name);
            std::fs::create_dir_all(root.join("src")).unwrap();
            std::fs::write(
                root.join("Cargo.toml"),
                format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
            )
            .unwrap();
            std::fs::write(root.join("src/lib.rs"), "pub fn target() -> u32 { 7 }\n").unwrap();
        }
        let scripts = tempfile::tempdir().unwrap();
        let analyzer = scripts.path().join("partial-analyzer");
        std::fs::write(&analyzer, include_str!("fixtures/partial_analyzer.py")).unwrap();
        std::fs::set_permissions(&analyzer, std::fs::Permissions::from_mode(0o700)).unwrap();
        let root = tree.path().to_str().unwrap();
        let output = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            cli_command(&pool, &embedder, &["codebase", "ingest", root])
                .env("HADES_RUST_ANALYZER_PATH", &analyzer)
                .output(),
        )
        .await
        .expect("workspace fixture timed out")
        .unwrap();
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(!output.status.success(), "{report}");
        assert_eq!(report["success"], false);
        let data = &report["data"];
        assert_eq!(data["completed"], 2);
        assert_eq!(data["rust_analyzer"]["crates_analyzed"], 1);
        assert_eq!(
            data["rust_analyzer"]["failed_workspaces"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert!(
            data["enrichment_error"]
                .as_str()
                .unwrap()
                .contains("failed/src/lib.rs")
        );
        validate(&pool, &embedder).await;
    })
    .await;
}

#[tokio::test]
async fn killed_cli_after_transactional_chunk_write_rolls_back_and_retries() {
    with_temp_db(
        "cli_transaction_death",
        Fixtures::Codebase,
        |pool| async move {
            let embedder = Embedder::new().await;
            let tree = tempfile::tempdir().unwrap();
            let file = tree.path().join("provider.py");
            std::fs::write(&file, "def target():\n    return 'quartz'\n").unwrap();
            std::fs::write(
                tree.path().join("consumer.py"),
                "from provider import target\n\ndef caller():\n    return target()\n",
            )
            .unwrap();
            ingest(&pool, &embedder, tree.path()).await;
            let before = snapshot_graph(&pool).await;
            std::fs::write(&file, "# moved\ndef target():\n    return 'sapphire'\n").unwrap();

            // Transparent private UDS proxy: forward transaction headers unchanged,
            // but withhold one response after ArangoDB acknowledges replacement chunks.
            let directory = tempfile::tempdir().unwrap();
            let socket = directory.path().join("database.sock");
            let listener = tokio::net::UnixListener::bind(&socket).unwrap();
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .unix_socket(pool.writer().socket_path().unwrap().to_path_buf())
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .unwrap();
            let entered = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let paused = Arc::new(AtomicBool::new(false));
            let signal = entered.clone();
            let gate = release.clone();
            let app = Router::new().fallback(move |request: axum::extract::Request| {
                let client = client.clone();
                let signal = signal.clone();
                let gate = gate.clone();
                let paused = paused.clone();
                async move {
                    let (parts, body) = request.into_parts();
                    let intercept = parts.method == axum::http::Method::POST
                        && parts.uri.path().ends_with("/document/codebase_chunks")
                        && parts.headers.contains_key("x-arango-trx-id");
                    let body = axum::body::to_bytes(body, 32 * 1024 * 1024).await.unwrap();
                    let response = client
                        .request(
                            parts.method,
                            format!("http://localhost{}", parts.uri.path_and_query().unwrap()),
                        )
                        .headers(parts.headers)
                        .body(body)
                        .send()
                        .await
                        .unwrap();
                    let status = response.status();
                    let headers = response.headers().clone();
                    let bytes = response.bytes().await.unwrap();
                    if intercept && !paused.swap(true, Ordering::SeqCst) {
                        assert!(status.is_success());
                        let rows: Value = serde_json::from_slice(&bytes).unwrap();
                        assert!(
                            rows.as_array()
                                .unwrap()
                                .iter()
                                .all(|row| row["error"] != true)
                        );
                        signal.notify_one();
                        gate.notified().await;
                    }
                    let mut response = axum::http::Response::new(axum::body::Body::from(bytes));
                    *response.status_mut() = status;
                    *response.headers_mut() = headers;
                    response
                }
            });
            let proxy = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let mut child =
                cli_command(&pool, &embedder, &["ingest", tree.path().to_str().unwrap()])
                    .env("ARANGO_RO_SOCKET", &socket)
                    .env("ARANGO_RW_SOCKET", &socket)
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(15), entered.notified())
                .await
                .expect("CLI never reached an acknowledged transactional chunk write");
            child.start_kill().unwrap();
            assert!(
                !tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
                    .await
                    .unwrap()
                    .unwrap()
                    .success()
            );
            release.notify_one();
            proxy.abort();
            let _ = proxy.await;

            // No ingestion cleanup task survives the process. Acquisition of all
            // collection locks proves the abandoned transaction has released them.
            tokio::time::timeout(std::time::Duration::from_secs(100), async {
                loop {
                    let collections = hades_core::db::collections::CODEBASE
                        .all_collections()
                        .iter()
                        .map(|(name, _)| name.to_string())
                        .collect();
                    if hades_core::db::transaction::run(&pool, collections, |_| async { Ok(()) })
                        .await
                        .is_ok()
                    {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                }
            })
            .await
            .expect("abandoned CLI transaction did not release its locks");
            assert_eq!(
                snapshot_graph(&pool).await,
                before,
                "all collections must survive process death during replacement"
            );
            ingest(&pool, &embedder, tree.path()).await;
            validate(&pool, &embedder).await;
            let key = keys::scoped_file_key(tree.path().to_str().unwrap(), "provider.py");
            assert_hit(
                &search(&pool, &embedder, "sapphire").await,
                &key,
                "sapphire",
            );
        },
    )
    .await;
}

#[tokio::test]
async fn prechunk_override_above_backend_ceiling_fails_at_ingest_entry() {
    let embedder = Embedder::new().await;
    let ready = hades_core::persephone::embedding::EmbeddingClient::connect_at(
        embedder.socket.to_str().unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(ready.info().await.unwrap().max_seq_length, Some(8192));
    let dir = tempfile::tempdir().unwrap();
    // Only profile-presence reads may precede the legacy provider preflight.
    // Invalid policy must still fail before any data/collection operation.
    let db_socket = dir.path().join("database.sock");
    let listener = tokio::net::UnixListener::bind(&db_socket).unwrap();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let observed = calls.clone();
    let app = Router::new().fallback(move |request: axum::extract::Request| {
        let calls = observed.clone();
        async move {
            calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(request.method(), "GET");
            assert!(matches!(request.uri().path(),
                "/_db/hades_test_preflight/_api/collection/hades_workspace/properties" |
                "/_db/hades_test_preflight/_api/collection/hades_setup/properties"));
            (axum::http::StatusCode::NOT_FOUND, Json(json!({"error":true,"code":404,"errorNum":1203,"errorMessage":"collection not found"})))
        }
    });
    let database = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let config = dir.path().join("hades.yaml");
    std::fs::write(&config, format!(
        "embedding:\n  service:\n    socket: {}\nchunking:\n  prechunk:\n    max_window_tokens: 9000\n",
        embedder.socket.display())).unwrap();
    let input = dir.path().join("fixture.txt");
    std::fs::write(&input, "private ingest preflight fixture").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_hades"))
        .env("HADES_CONFIG", config)
        .env("HADES_EMBEDDER_SOCKET", &embedder.socket)
        .env("ARANGO_SOCKET", &db_socket)
        .env("ARANGO_RO_SOCKET", &db_socket)
        .env("ARANGO_RW_SOCKET", &db_socket)
        .args([
            "ingest",
            input.to_str().unwrap(),
            "--db",
            "hades_test_preflight",
        ])
        .output()
        .await
        .unwrap();
    database.abort();
    let _ = database.await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "only profile-presence probes may precede invalid legacy policy"
    );
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("9000") && error.contains("8192"), "{error}");
    assert!(error.contains("max_window_tokens"), "{error}");
}

#[tokio::test]
async fn non_ingest_command_does_not_validate_the_embedding_ceiling() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("database.sock");
    let listener = tokio::net::UnixListener::bind(&socket).unwrap();
    let app = Router::new().fallback(|| async { Json(json!({"result":[]})) });
    let peer = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let config = dir.path().join("hades.yaml");
    std::fs::write(
        &config,
        "chunking:\n  prechunk:\n    max_window_tokens: 9000\n",
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_hades"))
        .env("HADES_CONFIG", &config)
        .env("HADES_EMBEDDER_SOCKET", dir.path().join("absent.sock"))
        .env("ARANGO_SOCKET", &socket)
        .env("ARANGO_RO_SOCKET", &socket)
        .env("ARANGO_RW_SOCKET", &socket)
        .args(["db", "databases", "--db", "hades_test_mock"])
        .output()
        .await
        .unwrap();
    peer.abort();
    let _ = peer.await;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn missing_git_is_named_by_both_cli_ingest_entries() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("input");
    std::fs::create_dir(&input).unwrap();
    std::fs::write(input.join("source.py"), "def fixture():\n    return 1\n").unwrap();
    for prefix in [vec!["ingest"], vec!["codebase", "ingest"]] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_hades"))
            .args(["--db", "fixture"])
            .args(prefix)
            .arg(&input)
            .env("PATH", root.path())
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("git executable not found on PATH"),
            "{stderr}"
        );
    }
}

#[tokio::test]
async fn file_row_shape_is_independent_of_analysis_tier() {
    with_temp_db("file_shape", Fixtures::Codebase, |pool| async move {
        let embedder = Embedder::new().await;
        let tree = tempfile::tempdir().unwrap();
        std::fs::write(
            tree.path().join("semantic.py"),
            "def greet():\n    return 'hello'\n",
        )
        .unwrap();
        std::fs::write(
            tree.path().join("structural.go"),
            "package fixture\nfunc greet() string { return \"hello\" }\n",
        )
        .unwrap();
        std::fs::write(tree.path().join("raw.toml"), "name = 'fixture'\n").unwrap();
        let root = tree.path().to_str().unwrap();
        for force in [false, true] {
            let mut args = vec![
                "codebase",
                "ingest",
                root,
                "--unparsed-ext",
                "toml",
                "--allow-analysis-downgrade",
            ];
            if force {
                args.push("--force");
            }
            let output = cli_command(&pool, &embedder, &args)
                .env(
                    "HADES_GOPLS_PATH",
                    embedder._directory.path().join("absent-gopls"),
                )
                .output()
                .await
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let rows = hades_core::db::query::query(
                &pool,
                "FOR d IN codebase_files SORT d.path RETURN d",
                None,
                None,
                false,
                hades_core::db::query::ExecutionTarget::Reader,
            )
            .await
            .unwrap()
            .results;
            assert_eq!(rows.len(), 3);
            let keys: std::collections::BTreeSet<_> = rows[0]
                .as_object()
                .unwrap()
                .keys()
                .filter(|key| key.as_str() != "metrics")
                .cloned()
                .collect();
            let mut tiers = std::collections::BTreeSet::new();
            for row in &rows {
                assert_eq!(
                    row.as_object()
                        .unwrap()
                        .keys()
                        .filter(|key| key.as_str() != "metrics")
                        .cloned()
                        .collect::<std::collections::BTreeSet<_>>(),
                    keys,
                    "{row}"
                );
                assert_eq!(row["path"], row["rel_path"]);
                assert_eq!(row["ingest_root"], root);
                assert_eq!(row["relationships_pending"], false);
                tiers.insert(row["analysis_tier"].as_str().unwrap());
                if row["analysis_tier"] == "text" {
                    assert_eq!(row["analyzer"], "raw-text");
                    assert!(row.get("metrics").is_none());
                    assert_eq!(row["symbol_hash"], row["content_hash"]);
                } else {
                    assert!(row["metrics"].is_object());
                }
            }
            assert_eq!(
                tiers,
                std::collections::BTreeSet::from(["semantic", "structural", "text"])
            );
            let symbols = hades_core::db::query::query(
                &pool,
                "FOR s IN codebase_symbols RETURN s",
                None,
                None,
                false,
                hades_core::db::query::ExecutionTarget::Reader,
            )
            .await
            .unwrap()
            .results;
            assert!(symbols.len() >= 2);
            let keys: std::collections::BTreeSet<_> =
                symbols[0].as_object().unwrap().keys().cloned().collect();
            for symbol in &symbols {
                assert_eq!(
                    symbol
                        .as_object()
                        .unwrap()
                        .keys()
                        .cloned()
                        .collect::<std::collections::BTreeSet<_>>(),
                    keys
                );
            }
        }
    })
    .await;
}

include!("fixtures/lsp_ownership.rs");

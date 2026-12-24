//! Full service-envelope admission and timeout contracts; private sockets only.
use hades_core::config::HadesConfig;
use hades_core::db::{ArangoClient, ArangoPool};
use hades_core::service::{ConnectionPolicy, handle_request};
use serde_json::json;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Notify;
#[path = "common/cursor_mock.rs"]
mod cursor_mock;
use cursor_mock::{Mock, Reply};
#[path = "common/embedding_mock.rs"]
mod embedding_mock;
use embedding_mock::start_embedder;

const PAYLOAD: &[u8] = br#"{"command":"db.query","params":{"text":"fixture","limit":1}}"#;

async fn request(pool: &ArangoPool, config: &HadesConfig) -> hades_core::dispatch::DaemonResponse {
    handle_request(
        pool,
        config,
        ConnectionPolicy::agent_only(),
        PAYLOAD,
        Duration::from_secs(10),
    )
    .await
}

/// The index list a search reads first: no vector index, so the scan answers (s32).
fn no_index() -> Reply {
    Reply::page(
        json!({"indexes":[{"id":"embeddings/0","name":"primary","type":"primary","fields":["_key"]}]}),
    )
}
const LIST: &str = "GET index?collection=embeddings";

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn overload_is_explicit_and_timeout_retains_budget_until_cursor_cleanup() {
    let _serial = SERIAL.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("embedder.sock");
    let embedder = start_embedder(&socket, 4).await;
    let gates: Vec<_> = (0..4).map(|_| Arc::new(Notify::new())).collect();
    let cleanup = Arc::new(Notify::new());
    let mut replies: Vec<_> = gates
        .iter()
        .flat_map(|gate| {
            let page = json!({"id":"123","hasMore":true,"result":[]});
            [no_index(), Reply::blocked(page, gate.clone())]
        })
        .collect();
    replies.push(Reply::blocked(json!({"error":false}), cleanup.clone()));
    let mut mock = Mock::new(replies).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    let mut callers = Vec::new();
    for i in 0..4 {
        let pool = mock.pool.clone();
        let config = config.clone();
        callers.push(tokio::spawn(async move {
            handle_request(
                &pool,
                &config,
                ConnectionPolicy::agent_only(),
                PAYLOAD,
                if i == 0 {
                    Duration::from_secs(1)
                } else {
                    Duration::from_secs(10)
                },
            )
            .await
        }));
        mock.event(LIST).await;
        mock.event("POST cursor").await;
    }
    let response = request(&mock.pool, &config).await;
    assert_eq!(response.error_code.as_deref(), Some("SEARCH_OVERLOADED"));
    let timed_out = callers.remove(0).await.unwrap();
    assert_eq!(timed_out.error_code.as_deref(), Some("INTERNAL"));
    assert_eq!(
        request(&mock.pool, &config).await.error_code.as_deref(),
        Some("SEARCH_OVERLOADED")
    );
    assert_eq!(timed_out.error.as_deref(), Some("request timed out"));
    gates[0].notify_one();
    mock.event("DELETE cursor/123").await;
    assert_eq!(
        request(&mock.pool, &config).await.error_code.as_deref(),
        Some("SEARCH_OVERLOADED")
    );
    cleanup.notify_one();
    let mut absent = config.clone();
    absent.embedding.service.socket = directory
        .path()
        .join("absent.sock")
        .to_string_lossy()
        .into_owned();
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let response = request(&mock.pool, &absent).await;
            if response.error_code.as_deref() == Some("SERVICE_ERROR") {
                break;
            }
            assert_eq!(response.error_code.as_deref(), Some("SEARCH_OVERLOADED"));
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    for caller in callers {
        caller.abort();
        let _ = caller.await;
    }
    for gate in &gates[1..] {
        gate.notify_one();
    }
    for _ in 0..3 {
        mock.released().await;
    }
    embedder.await.unwrap();
}

#[tokio::test]
async fn oversized_query_text_is_rejected_before_service_io() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("absent.sock");
    let client = ArangoClient::with_socket(socket.clone(), "fixture", "fixture", "fixture");
    let pool = ArangoPool::new(client.clone(), client);
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    let payload =
        serde_json::to_vec(&json!({"command":"db.query", "params":{"text":"x".repeat(64*1024+1)}}))
            .unwrap();
    let response = handle_request(
        &pool,
        &config,
        ConnectionPolicy::agent_only(),
        &payload,
        Duration::from_secs(1),
    )
    .await;
    assert_eq!(response.error_code.as_deref(), Some("INVALID_PARAMS"));
    assert!(response.error.unwrap().contains("64 KiB"));
}

fn stored_vector(index: usize) -> serde_json::Value {
    let mut vector = vec![0.0; 2048];
    vector[0] = 1.0;
    json!({"chunk_key":format!("c{index}"),"parent_key":"p", "model":"jinaai/jina-embeddings-v4", "dimension":2048,"embedding":vector})
}

#[tokio::test]
async fn invalid_stored_vectors_fail_without_partial_results() {
    let _serial = SERIAL.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("embedder.sock");
    let embedder = start_embedder(&socket, 7).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    for field in [
        "model",
        "dimension",
        "embedding",
        "missing_model",
        "missing_dimension",
        "null_model",
        "null_dimension",
    ] {
        let mut invalid = stored_vector(1);
        match field {
            "model" => invalid[field] = json!("different-model"),
            "dimension" => invalid[field] = json!(128),
            "missing_model" => {
                invalid.as_object_mut().unwrap().remove("model");
            }
            "missing_dimension" => {
                invalid.as_object_mut().unwrap().remove("dimension");
            }
            "null_model" => invalid["model"] = json!(null),
            "null_dimension" => invalid["dimension"] = json!(null),
            _ => invalid[field] = json!([1, "bad"]),
        }
        let mut mock = Mock::new(vec![
            no_index(),
            Reply::page(json!({"id":"123","hasMore":true,"result":[stored_vector(0),invalid]})),
        ])
        .await;
        let response = request(&mock.pool, &config).await;
        assert!(!response.success);
        assert_eq!(response.error_code.as_deref(), Some("QUERY_FAILED"));
        let error = response.error.unwrap();
        if field.starts_with("missing_") || field.starts_with("null_") {
            assert!(error.contains("missing model or dimension metadata"));
            assert!(error.contains("corrected writer"));
            assert!(error.contains("hades ingest --force"));
        } else if field == "embedding" {
            assert!(error.contains("invalid keys or vector"));
            assert!(!error.contains("--force"));
        } else {
            assert!(error.contains("incompatible with the query"));
            assert!(!error.contains("--force"));
        }
        assert!(response.data.is_none());
        mock.event(LIST).await;
        mock.event("POST cursor").await;
        mock.released().await;
    }
    embedder.await.unwrap();
}

#[tokio::test]
async fn oversized_response_and_aggregate_details_fail_without_partial_results() {
    let _serial = SERIAL.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("embedder.sock");
    let embedder = start_embedder(&socket, 2).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    let mut mock = Mock::new(vec![
        no_index(),
        Reply::page(json!({"hasMore":false,"result":[stored_vector(0)]})),
        Reply::page(
            json!({"hasMore":false,"result":[{"parent_key":"p","text":"x".repeat(2*1024*1024)}]}),
        ),
    ])
    .await;
    let response = request(&mock.pool, &config).await;
    assert_eq!(response.error_code.as_deref(), Some("QUERY_FAILED"));
    assert!(response.error.unwrap().contains("length limit exceeded"));
    assert!(response.data.is_none());
    mock.event(LIST).await;
    mock.event("POST cursor").await;
    mock.event("POST cursor").await;

    let mut replies = vec![
        no_index(),
        Reply::page(
            json!({"hasMore":false,"result":(0..20).map(stored_vector).collect::<Vec<_>>()}),
        ),
    ];
    for page in 0..5 {
        replies.push(Reply::page(json!({"id":"123","hasMore":page<4,"result":(0..4).map(|_|json!({"parent_key":"p","text":"x".repeat(60_000)})).collect::<Vec<_>>()})));
    }
    let mut mock = Mock::new(replies).await;
    let payload =
        serde_json::to_vec(&json!({"command":"db.query","params":{"text":"fixture","limit":20}}))
            .unwrap();
    let response = handle_request(
        &mock.pool,
        &config,
        ConnectionPolicy::agent_only(),
        &payload,
        Duration::from_secs(10),
    )
    .await;
    assert_eq!(response.error_code.as_deref(), Some("QUERY_FAILED"));
    assert!(
        response
            .error
            .unwrap()
            .contains("result byte budget exceeded")
    );
    assert!(response.data.is_none());
    mock.event(LIST).await;
    mock.event("POST cursor").await;
    mock.event("POST cursor").await;
    for _ in 0..4 {
        mock.event("POST cursor/123").await;
    }
    mock.released().await;
    embedder.await.unwrap();
}

#[tokio::test]
async fn detail_rows_above_vector_page_limit_fit_result_budget() {
    let _serial = SERIAL.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("embedder.sock");
    let embedder = start_embedder(&socket, 1).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    let mut mock = Mock::new(vec![
        no_index(),
        Reply::page(json!({"hasMore":false,"result":[stored_vector(0),stored_vector(1)]})),
        Reply::page(json!({"id":"123","hasMore":true,"result":[{"parent_key":"p","text":"x".repeat(300_000),"score":1.0}]})),
        Reply::page(json!({"id":"123","hasMore":false,"result":[{"parent_key":"p","text":"y".repeat(300_000),"score":1.0}]})),
    ]).await;
    let payload =
        serde_json::to_vec(&json!({"command":"db.query","params":{"text":"fixture","limit":2}}))
            .unwrap();
    let response = handle_request(
        &mock.pool,
        &config,
        ConnectionPolicy::agent_only(),
        &payload,
        Duration::from_secs(10),
    )
    .await;
    assert!(response.success, "{response:?}");
    assert_eq!(response.data.unwrap()["result_count"], 2);
    mock.event(LIST).await;
    mock.event("POST cursor").await;
    let detail = mock.event("POST cursor").await;
    assert_eq!(detail["batchSize"], 1);
    mock.event("POST cursor/123").await;
    mock.released().await;
    embedder.await.unwrap();
}

/// Two vector indexes on one field during a rebuild. While the new one trains,
/// neither is used (s32).
fn two_indexes(collection: &str) -> Reply {
    let index = |id: u32, state: &str| {
        json!({"id":format!("{collection}/{id}"),"name":format!("hades_vec_{id}"),"type":"vector",
            "fields":["embedding"],"trainingState":state,
            "params":{"metric":"cosine","dimension":2048,"nLists":8}})
    };
    Reply::page(json!({"indexes":[index(64, "ready"), index(128, "training")]}))
}

/// One page past the scan's row budget. The rows are never looked at.
fn over_budget() -> Reply {
    Reply::page(json!({"hasMore":false,"result":vec![0; 100_001]}))
}

/// A search that is too large for the scan says what kept it off the index:
/// the row budget alone points nobody at the index that needs repair (s32).
#[tokio::test]
async fn a_failed_scan_says_why_the_index_was_not_used() {
    let _serial = SERIAL.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("embedder.sock");
    let embedder = start_embedder(&socket, 2).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();

    let mock = Mock::new(vec![two_indexes("embeddings"), over_budget()]).await;
    let response = request(&mock.pool, &config).await;
    assert_eq!(response.error_code.as_deref(), Some("QUERY_FAILED"));
    let error = response.error.unwrap();
    assert!(error.contains("index_not_ready"), "{error}");
    assert!(
        error.contains("streaming query row budget exceeded"),
        "{error}"
    );

    // A caller who asked for the scan is told of no index.
    let mock = Mock::new(vec![over_budget()]).await;
    let payload = serde_json::to_vec(
        &json!({"command":"db.query","params":{"text":"fixture","ranking":"exact"}}),
    )
    .unwrap();
    let response = handle_request(
        &mock.pool,
        &config,
        ConnectionPolicy::agent_only(),
        &payload,
        Duration::from_secs(10),
    )
    .await;
    let error = response.error.unwrap();
    assert!(
        error.contains("streaming query row budget exceeded"),
        "{error}"
    );
    assert!(!error.contains("index"), "{error}");
    embedder.await.unwrap();
}

/// The figure vectors have their own index, so their path and its reason can
/// differ from the passages' (s32).
#[tokio::test]
async fn figures_name_their_own_ranking_and_reason() {
    let _serial = SERIAL.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("embedder.sock");
    let embedder = start_embedder(&socket, 2).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_string_lossy().into_owned();
    let absent = || {
        let mut reply = Reply::page(
            json!({"error":true,"code":404,"errorNum":1203,"errorMessage":"collection not found"}),
        );
        reply.status = 404;
        reply
    };
    let present = || Reply::page(json!({"error":false,"code":200}));
    // An unmanaged database that holds both figure collections and no passage.
    let up_to_figures = || {
        vec![
            absent(),
            absent(),
            no_index(),
            Reply::page(json!({"hasMore":false,"result":[]})),
            present(),
            present(),
            two_indexes("figure_embeddings"),
        ]
    };

    let mut replies = up_to_figures();
    replies.push(Reply::page(
        json!({"hasMore":false,"result":[stored_vector(0)]}),
    ));
    replies.push(Reply::page(
        json!({"hasMore":false,"result":[{"figure_key":"c0","score":1.0}]}),
    ));
    let mock = Mock::with_policy_responses(replies).await;
    let response = request(&mock.pool, &config).await;
    assert!(response.success, "{response:?}");
    let data = response.data.unwrap();
    assert_eq!(data["ranking"], "exact");
    assert_eq!(data["ranking_reason"], "no_index");
    assert_eq!(data["figures_state"], "ok", "{data}");
    assert_eq!(data["figures_ranking"], "exact");
    assert_eq!(data["figures_ranking_reason"], "index_not_ready");

    // A failed figure scan names the reason in its error, and claims no ranking.
    let mut replies = up_to_figures();
    replies.push(over_budget());
    let mock = Mock::with_policy_responses(replies).await;
    let response = request(&mock.pool, &config).await;
    assert!(response.success, "{response:?}");
    let data = response.data.unwrap();
    assert_eq!(data["figures_state"], "failed", "{data}");
    let error = data["figures_error"].as_str().unwrap();
    assert!(error.contains("index_not_ready"), "{error}");
    assert!(
        error.contains("streaming query row budget exceeded"),
        "{error}"
    );
    for field in ["figures_ranking", "figures_ranking_reason"] {
        assert!(data.get(field).is_none(), "{data}");
    }
    embedder.await.unwrap();
}

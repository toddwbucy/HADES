//! The parts of a conversation are stored and removed in the `default` profile
//! whatever `HADES_DEFAULT_COLLECTION` says (g16 review). The held check and the
//! links name `documents`, so another profile would part the rows from them.
//!
//! A test binary of its own because it sets that variable: in the library's
//! test binary it would race every test that reads the default profile.
use hades_core::config::HadesConfig;
use hades_core::conversations::{forget, model::ForgetParams, model::PutParams, put};
use hades_core::db::{ArangoClient, ArangoPool};
use serde_json::{Value, json};
use std::time::Duration;

#[path = "common/cursor_mock.rs"]
#[allow(dead_code)]
mod cursor_mock;
#[path = "common/embedding_mock.rs"]
mod embedding_mock;

use cursor_mock::{Mock, Reply};

/// What the first transaction of a call writes. The mock refuses to begin it, so
/// the call ends there.
async fn written(mock: &mut Mock) -> Vec<String> {
    loop {
        // A call that asks more than the mock has answers for would wait without end.
        let next = tokio::time::timeout(Duration::from_secs(30), mock.events.recv());
        let next = next.await.expect("the call asks no more than is planned");
        let (request, body) = next.expect("a transaction begins");
        if request == "POST transaction/begin" {
            let written = body["collections"]["exclusive"].clone();
            return serde_json::from_value(written).unwrap();
        }
    }
}

fn refused() -> Reply {
    Reply {
        status: 500,
        body: json!({"error": true, "code": 500, "errorNum": 4, "errorMessage": "planted"}),
        gate: None,
    }
}

fn page(result: Value) -> Reply {
    Reply::page(json!({"result": result, "hasMore": false}))
}

fn assert_default_profile(written: &[String]) {
    for name in ["documents", "chunks", "embeddings"] {
        assert!(written.iter().any(|one| one == name), "{written:?}");
    }
    assert!(
        !written.iter().any(|one| one.starts_with("codebase_")),
        "{written:?}"
    );
}

#[tokio::test]
async fn parts_of_a_conversation_do_not_follow_the_default_collection_setting() {
    // SAFETY: the only test in this binary, so no other thread reads the
    // environment while it is set.
    unsafe { std::env::set_var("HADES_DEFAULT_COLLECTION", "codebase") };

    // Removal: whether it is marked as forgotten, the part ids, no collection of authored links, then the transaction.
    let conversation = "5d41402abc4b2a76b9719d911017c592";
    let part = format!("documents/cv_{conversation}_t0001");
    let mut mock = Mock::new(vec![
        page(json!([false])),
        page(json!([[part]])),
        page(json!([])),
        refused(),
    ])
    .await;
    let params: ForgetParams =
        serde_json::from_value(json!({"conversation": conversation})).unwrap();
    forget(&mock.pool, params).await.unwrap_err();
    assert_default_profile(&written(&mut mock).await);

    // Storage: the mark, the held check, then the transaction of the pipeline.
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("embed.sock");
    let embedder = embedding_mock::start_embedder(&socket, 100).await;
    let mut config = HadesConfig::default();
    config.embedding.service.socket = socket.to_str().unwrap().to_owned();
    let mut mock = Mock::new(vec![page(json!([false])), page(json!([])), refused()]).await;
    let call = include_str!("../testdata/conversations/put_call.json");
    let params: PutParams = serde_json::from_str(call).unwrap();
    put(&mock.pool, &config, params).await.unwrap_err();
    assert_default_profile(&written(&mut mock).await);
    embedder.abort();
}

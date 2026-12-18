//! Tests for the Persephone embedding client.
//!
//! Connection tests require a running Persephone embedding service.
//! Type and config tests run without a service.

use std::path::PathBuf;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

#[path = "common/embedding_mock.rs"]
mod embedding_mock;

use hades_core::persephone::embedding::{
    EmbedResult, EmbeddingClient, EmbeddingClientConfig, EmbeddingEndpoint, EmbeddingError,
};

#[test]
fn test_config_defaults() {
    let config = EmbeddingClientConfig::default();
    // Default is OpenAI-compatible HTTP endpoint (vLLM-style local URL).
    // Unix socket variant is opt-in for the hades-weaver-bridge use case.
    match &config.endpoint {
        EmbeddingEndpoint::Tcp(url) => {
            assert_eq!(url, "http://localhost:8087/v1");
        }
        EmbeddingEndpoint::Unix(_) => panic!("expected Tcp/HTTP endpoint by default"),
    }
    assert_eq!(config.model, "jinaai/jina-embeddings-v4");
    assert_eq!(config.timeout.as_secs(), 300);
    assert_eq!(config.connect_timeout.as_secs(), 10);
}

#[test]
fn test_embed_result_struct() {
    let result = EmbedResult {
        embeddings: vec![vec![0.1, 0.2, 0.3]],
        model: "test-model".to_string(),
        dimension: 3,
        duration_ms: 42,
    };
    assert_eq!(result.embeddings.len(), 1);
    assert_eq!(result.embeddings[0].len(), 3);
    assert_eq!(result.dimension, 3);
}

#[test]
fn test_endpoint_variants() {
    let unix = EmbeddingEndpoint::Unix(PathBuf::from("/tmp/test.sock"));
    let tcp = EmbeddingEndpoint::Tcp("http://localhost:50051".to_string());

    // Just verify they construct without panic
    assert!(matches!(unix, EmbeddingEndpoint::Unix(_)));
    assert!(matches!(tcp, EmbeddingEndpoint::Tcp(_)));
}

#[tokio::test]
async fn test_connect_nonexistent_socket_fails() {
    use hades_core::persephone::embedding::EmbeddingClient;

    let dir = tempfile::tempdir().expect("failed to create tempdir");
    let socket_path = dir.path().join("nonexistent.sock");

    let config = EmbeddingClientConfig {
        endpoint: EmbeddingEndpoint::Unix(socket_path),
        connect_timeout: std::time::Duration::from_millis(500),
        ..Default::default()
    };

    let result = EmbeddingClient::connect(config).await;
    assert!(
        result.is_err(),
        "expected connection error for nonexistent socket"
    );
}

#[tokio::test]
async fn embed_images_sends_one_empty_input_per_image() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("e.sock");
    let (server, log) =
        embedding_mock::start_embedder_recording(&socket, 2, &["text", "image"]).await;
    let client = EmbeddingClient::connect(EmbeddingClientConfig {
        endpoint: EmbeddingEndpoint::Unix(socket),
        ..Default::default()
    })
    .await
    .unwrap();
    let images = vec![vec![1u8, 2, 3], vec![9u8, 8, 7, 6]];
    let result = client
        .embed_images(&images, "retrieval.passage")
        .await
        .unwrap();
    assert_eq!(result.embeddings.len(), 2);
    assert_eq!(result.dimension, 2048);
    server.await.unwrap();
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 2, "one request per image");
    for (body, bytes) in log.iter().zip(&images) {
        assert_eq!(body["input"], serde_json::json!([""]));
        assert_eq!(
            body["images"],
            serde_json::json!([BASE64_STANDARD.encode(bytes)])
        );
        assert_eq!(body["task"], "retrieval.passage");
    }
}

/// Every image response is checked for its model, not only the first: a
/// batch whose vectors come from two models is two vector spaces under one
/// label (s15 review). The stable two-model batch is
/// `embed_images_sends_one_empty_input_per_image`.
#[tokio::test]
async fn embed_images_refuses_a_model_change_mid_batch() {
    let images = vec![vec![1u8, 2, 3], vec![9u8, 8, 7, 6]];
    for second in [
        // Not the configured model at all, with the same 2048 dimension.
        "other/embedder",
        // An accepted alias of the configured model, but not the name the
        // first image's response gave: the text batch path refuses that too.
        "/models/jinaai--jina-embeddings-v4",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("e.sock");
        let server = embedding_mock::start_embedder_with_models(
            &socket,
            2,
            &["jinaai/jina-embeddings-v4", second],
        )
        .await;
        let client = EmbeddingClient::connect(EmbeddingClientConfig {
            endpoint: EmbeddingEndpoint::Unix(socket),
            ..Default::default()
        })
        .await
        .unwrap();
        let err = match client.embed_images(&images, "retrieval.passage").await {
            Ok(result) => panic!(
                "{second}: accepted a batch from two models, labelled '{}'",
                result.model
            ),
            Err(err) => err,
        };
        assert!(
            matches!(err, EmbeddingError::InvalidResponse(_)),
            "{second}: {err}"
        );
        assert!(err.to_string().contains("model"), "{second}: {err}");
        server.await.unwrap();
    }
}

#[tokio::test]
async fn embed_images_refuses_a_text_only_backend() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("e.sock");
    let (server, log) = embedding_mock::start_embedder_recording(&socket, 1, &[]).await;
    let client = EmbeddingClient::connect(EmbeddingClientConfig {
        endpoint: EmbeddingEndpoint::Unix(socket),
        ..Default::default()
    })
    .await
    .unwrap();
    let err = client
        .embed_images(&[vec![1u8, 2, 3]], "retrieval.passage")
        .await
        .unwrap_err();
    assert!(
        matches!(err, EmbeddingError::ImagesUnsupported { .. }),
        "{err}"
    );
    assert!(err.to_string().contains("image"), "{err}");
    assert!(log.lock().unwrap().is_empty(), "no POST may be made");
    server.abort();
}

//! Private fixed-vector embedder for isolated contracts and memory measurements.
use serde_json::json;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
#[allow(dead_code)]
pub(super) async fn start_embedder(
    socket: &std::path::Path,
    count: usize,
) -> tokio::task::JoinHandle<()> {
    start_embedder_with_ceiling(socket, count, 11892).await
}
#[allow(dead_code)]
pub(super) async fn start_embedder_with_ceiling(
    socket: &std::path::Path,
    count: usize,
    ceiling: u32,
) -> tokio::task::JoinHandle<()> {
    serve(socket, count, ceiling, &["text", "image"], None, &[]).await
}
/// Like `start_embedder`, but the `/v1/models` listing reports `modalities`
/// (s15: a text-only backend must be refused before any image is sent).
#[allow(dead_code)]
pub(super) async fn start_embedder_with_modalities(
    socket: &std::path::Path,
    count: usize,
    modalities: &[&str],
) -> tokio::task::JoinHandle<()> {
    serve(socket, count, 11892, modalities, None, &[]).await
}
/// Records every POST body so a test can assert what the client sent.
#[allow(dead_code)]
pub(super) async fn start_embedder_recording(
    socket: &std::path::Path,
    count: usize,
    modalities: &[&str],
) -> (
    tokio::task::JoinHandle<()>,
    Arc<Mutex<Vec<serde_json::Value>>>,
) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let handle = serve(socket, count, 11892, modalities, Some(log.clone()), &[]).await;
    (handle, log)
}
/// Names `models[n]` as the serving model in its answer to the nth POST, and
/// the last entry after that, so a test can change the model mid-batch (s15).
#[allow(dead_code)]
pub(super) async fn start_embedder_with_models(
    socket: &std::path::Path,
    count: usize,
    models: &[&str],
) -> tokio::task::JoinHandle<()> {
    serve(socket, count, 11892, &["text", "image"], None, models).await
}
async fn serve(
    socket: &std::path::Path,
    count: usize,
    ceiling: u32,
    modalities: &[&str],
    log: Option<Arc<Mutex<Vec<serde_json::Value>>>>,
    models: &[&str],
) -> tokio::task::JoinHandle<()> {
    let modalities: Vec<String> = modalities.iter().map(|m| m.to_string()).collect();
    let served: Vec<String> = models.iter().map(|m| m.to_string()).collect();
    let listener = tokio::net::UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        let mut embedded = 0;
        while embedded < count {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(stream.read_u8().await.unwrap());
                assert!(headers.len() < 8192);
            }
            let headers = String::from_utf8(headers).unwrap();
            let models = headers.starts_with("GET /v1/models");
            let len: usize = headers
                .lines()
                .find_map(|line| {
                    line.to_lowercase()
                        .strip_prefix("content-length:")
                        .map(|n| n.trim().parse().unwrap())
                })
                .unwrap_or(0);
            let mut body = vec![0; len];
            stream.read_exact(&mut body).await.unwrap();
            let mut vector = vec![0.0; 2048];
            vector[0] = 1.0;
            let body = if models {
                json!({"data":[{"id":"jinaai/jina-embeddings-v4","dimension":2048,"max_seq_length":ceiling,"modalities":modalities}]}).to_string()
            } else {
                let model = served
                    .get(embedded)
                    .or(served.last())
                    .map_or("jinaai/jina-embeddings-v4", String::as_str)
                    .to_string();
                embedded += 1;
                let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
                if let Some(log) = &log {
                    log.lock().unwrap().push(request.clone());
                }
                let data = if let Some(images) = request["images"].as_array() {
                    images
                        .iter()
                        .enumerate()
                        .map(|(i, image)| json!({"index":i,"embedding":image_vector(image)}))
                        .collect::<Vec<_>>()
                } else if let Some(bounds) = request["late_chunk"]["boundaries"].as_array() {
                    bounds
                        .iter()
                        .enumerate()
                        .map(|(i, b)| {
                            json!({"index":0,"chunk_index":i,
                        "char_start":b[0],"char_end":b[1],"embedding":vector})
                        })
                        .collect::<Vec<_>>()
                } else if let Some(image) = request["input"][0]
                    .as_str()
                    .and_then(|text| text.strip_prefix(IMAGE_QUERY_PREFIX))
                {
                    vec![json!({"index":0,"embedding":image_vector(&json!(image))})]
                } else {
                    // One vector per input text, so a document of several
                    // passages embeds (s16). A single input answers as before.
                    let inputs = request["input"].as_array().map_or(1, Vec::len).max(1);
                    (0..inputs)
                        .map(|i| json!({"index":i,"embedding":vector}))
                        .collect::<Vec<_>>()
                };
                json!({"model":model,"data":data}).to_string()
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        }
    })
}

/// A text input of this prefix and an image's base64 is embedded as that
/// image's own vector, so a search contract can aim a query at one figure
/// and check the ranking (s15: real query text and image vectors share the
/// Jina v4 space; the fixed text vector here would tie every figure at 0).
#[allow(dead_code)]
pub(super) const IMAGE_QUERY_PREFIX: &str = "mock-image-query:";

/// A one-hot vector whose axis is keyed by the image's bytes, never axis 0
/// (text's), so a test can tell a re-embedded image from a stale one (s15).
fn image_vector(image: &serde_json::Value) -> Vec<f32> {
    // FNV-1a over the base64 text: stable, dependency-free, and distinct
    // enough for a handful of fixture images.
    let hash = image
        .as_str()
        .unwrap_or_default()
        .bytes()
        .fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
    let mut vector = vec![0.0; 2048];
    vector[1 + (hash % 2047) as usize] = 1.0;
    vector
}

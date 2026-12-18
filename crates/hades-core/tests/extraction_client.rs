//! Tests for the Persephone extraction client.
//!
//! Connection tests require a running Persephone extraction service.
//! Type and config tests run without a service.

use std::path::PathBuf;

use hades_core::persephone::extraction::{
    ExtractOptions, ExtractResult, ExtractionClientConfig, ExtractionEndpoint,
};
use hades_proto::extraction::SourceType;

#[test]
fn test_config_defaults() {
    let config = ExtractionClientConfig::default();
    match &config.endpoint {
        ExtractionEndpoint::Unix(path) => {
            assert_eq!(path, &PathBuf::from("/run/hades/extractor.sock"));
        }
        ExtractionEndpoint::Tcp(_) => panic!("expected Unix endpoint by default"),
    }
    assert_eq!(config.timeout.as_secs(), 600);
    assert_eq!(config.connect_timeout.as_secs(), 10);
}

#[test]
fn test_endpoint_variants() {
    let unix = ExtractionEndpoint::Unix(PathBuf::from("/tmp/test.sock"));
    let tcp = ExtractionEndpoint::Tcp("http://localhost:50052".to_string());

    assert!(matches!(unix, ExtractionEndpoint::Unix(_)));
    assert!(matches!(tcp, ExtractionEndpoint::Tcp(_)));
}

#[test]
fn test_extract_options_default() {
    let opts = ExtractOptions::default();
    assert!(!opts.extract_tables);
    assert!(!opts.extract_equations);
    assert!(!opts.extract_images);
    assert!(!opts.use_ocr);
    assert!(opts.source_type.is_none());
}

#[test]
fn test_extract_options_all() {
    let opts = ExtractOptions::all();
    assert!(opts.extract_tables);
    assert!(opts.extract_equations);
    assert!(opts.extract_images);
    assert!(!opts.use_ocr);
    assert!(opts.source_type.is_none());
}

#[test]
fn test_extract_result_struct() {
    let result = ExtractResult {
        reading_document_json: String::new(),
        full_text: "Hello world".to_string(),
        tables: vec![],
        equations: vec![],
        images: vec![],
        metadata: std::collections::HashMap::new(),
        source_type: SourceType::Pdf,
    };
    assert_eq!(result.full_text, "Hello world");
    assert!(result.tables.is_empty());
    assert!(matches!(result.source_type, SourceType::Pdf));
}

#[test]
fn test_source_type_variants() {
    // Verify all proto enum variants are accessible
    let _unknown = SourceType::Unknown;
    let _pdf = SourceType::Pdf;
    let _latex = SourceType::Latex;
    let _code = SourceType::Code;
    let _markdown = SourceType::Markdown;
    let _text = SourceType::Text;
}

#[tokio::test]
async fn test_connect_nonexistent_socket_fails() {
    use hades_core::persephone::extraction::ExtractionClient;

    let dir = tempfile::tempdir().expect("failed to create tempdir");
    let socket_path = dir.path().join("nonexistent.sock");

    let config = ExtractionClientConfig {
        endpoint: ExtractionEndpoint::Unix(socket_path),
        connect_timeout: std::time::Duration::from_millis(500),
        ..Default::default()
    };

    let result = ExtractionClient::connect(config).await;
    assert!(
        result.is_err(),
        "expected connection error for nonexistent socket"
    );
}

/// An old extractor must not turn degraded output into a successful ingest.
#[tokio::test]
async fn deployed_fallback_response_is_rejected() {
    use hades_core::persephone::extraction::ExtractionClient;
    use hades_proto::extraction::extraction_service_server::{
        ExtractionService, ExtractionServiceServer,
    };
    use hades_proto::extraction::{
        CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo,
    };
    use tonic::{Request, Response, Status};
    struct Fallback;
    #[tonic::async_trait]
    impl ExtractionService for Fallback {
        async fn extract(
            &self,
            _: Request<ExtractRequest>,
        ) -> Result<Response<ExtractResponse>, Status> {
            Ok(Response::new(ExtractResponse {
                full_text: "degraded text".into(),
                metadata: [("extractor".into(), "pymupdf_fallback".into())].into(),
                ..Default::default()
            }))
        }
        async fn render_region(
            &self,
            _: tonic::Request<hades_proto::extraction::RenderRegionRequest>,
        ) -> std::result::Result<
            tonic::Response<hades_proto::extraction::RenderRegionResponse>,
            tonic::Status,
        > {
            Err(tonic::Status::unimplemented("render_region"))
        }
        async fn capabilities(
            &self,
            _: Request<CapabilitiesRequest>,
        ) -> Result<Response<ExtractorInfo>, Status> {
            Ok(Response::new(ExtractorInfo::default()))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extract.sock");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExtractionServiceServer::new(Fallback))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let client = ExtractionClient::connect_unix_at(path).await.unwrap();
    let result = client
        .extract_file(std::path::Path::new("fixture.pdf"), Default::default())
        .await;
    server.abort();
    let _ = server.await;
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("degraded pymupdf_fallback extraction rejected")
    );
}

/// An empty extraction is its own variant so a caller that legitimately
/// expects nothing (an image file with no text) can match on it, not on text.
#[tokio::test]
async fn empty_extraction_is_no_content() {
    use hades_core::persephone::extraction::{ExtractionClient, ExtractionError};
    use hades_proto::extraction::extraction_service_server::{
        ExtractionService, ExtractionServiceServer,
    };
    use hades_proto::extraction::{
        CapabilitiesRequest, ExtractRequest, ExtractResponse, ExtractorInfo,
    };
    use tonic::{Request, Response, Status};
    struct Empty;
    #[tonic::async_trait]
    impl ExtractionService for Empty {
        async fn extract(
            &self,
            _: Request<ExtractRequest>,
        ) -> Result<Response<ExtractResponse>, Status> {
            Ok(Response::new(ExtractResponse::default()))
        }
        async fn render_region(
            &self,
            _: tonic::Request<hades_proto::extraction::RenderRegionRequest>,
        ) -> std::result::Result<
            tonic::Response<hades_proto::extraction::RenderRegionResponse>,
            tonic::Status,
        > {
            Err(tonic::Status::unimplemented("render_region"))
        }
        async fn capabilities(
            &self,
            _: Request<CapabilitiesRequest>,
        ) -> Result<Response<ExtractorInfo>, Status> {
            Ok(Response::new(ExtractorInfo::default()))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extract.sock");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExtractionServiceServer::new(Empty))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let client = ExtractionClient::connect_unix_at(path).await.unwrap();
    let result = client
        .extract_file(std::path::Path::new("fixture.png"), Default::default())
        .await;
    server.abort();
    let _ = server.await;
    let err = result.unwrap_err();
    assert!(matches!(err, ExtractionError::NoContent), "got {err:?}");
    assert_eq!(
        err.to_string(),
        "extraction returned no content (empty text, no tables, equations, or images)"
    );
}

/// Serves RenderRegion with a chosen status or PNG, and nothing else.
struct RegionMock {
    reply: Result<hades_proto::extraction::RenderRegionResponse, tonic::Code>,
}

#[tonic::async_trait]
impl hades_proto::extraction::extraction_service_server::ExtractionService for RegionMock {
    async fn extract(
        &self,
        _: tonic::Request<hades_proto::extraction::ExtractRequest>,
    ) -> Result<tonic::Response<hades_proto::extraction::ExtractResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("extract"))
    }
    async fn render_region(
        &self,
        _: tonic::Request<hades_proto::extraction::RenderRegionRequest>,
    ) -> Result<tonic::Response<hades_proto::extraction::RenderRegionResponse>, tonic::Status> {
        match &self.reply {
            Ok(r) => Ok(tonic::Response::new(r.clone())),
            Err(code) => Err(tonic::Status::new(*code, "mock")),
        }
    }
    async fn capabilities(
        &self,
        _: tonic::Request<hades_proto::extraction::CapabilitiesRequest>,
    ) -> Result<tonic::Response<hades_proto::extraction::ExtractorInfo>, tonic::Status> {
        Ok(tonic::Response::new(Default::default()))
    }
}

/// Runs one `render_region` call against a mock answering with `reply`.
async fn render_against(
    reply: Result<hades_proto::extraction::RenderRegionResponse, tonic::Code>,
) -> Result<
    hades_core::persephone::extraction::RenderedRegion,
    hades_core::persephone::extraction::ExtractionError,
> {
    use hades_core::persephone::extraction::{ExtractionClient, RegionRequest};
    use hades_proto::extraction::BoundingBox;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("region.sock");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(
                hades_proto::extraction::extraction_service_server::ExtractionServiceServer::new(
                    RegionMock { reply },
                ),
            )
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let client = ExtractionClient::connect_unix_at(path).await.unwrap();
    let result = client
        .render_region(RegionRequest {
            file_path: PathBuf::from("paper.pdf"),
            page_no: 1,
            bbox: BoundingBox {
                l: 0.0,
                t: 0.0,
                r: 10.0,
                b: 10.0,
                coord_origin: "TOPLEFT".into(),
            },
            max_side: 1024,
            expected_sha256: "00".into(),
        })
        .await;
    server.abort();
    let _ = server.await;
    result
}

#[tokio::test]
async fn render_region_maps_failed_precondition_to_changed() {
    use hades_core::persephone::extraction::ExtractionError;
    let err = render_against(Err(tonic::Code::FailedPrecondition))
        .await
        .unwrap_err();
    assert!(matches!(err, ExtractionError::RegionChanged), "got {err:?}");
}

#[tokio::test]
async fn render_region_maps_not_found_to_missing() {
    use hades_core::persephone::extraction::ExtractionError;
    let err = render_against(Err(tonic::Code::NotFound))
        .await
        .unwrap_err();
    assert!(matches!(err, ExtractionError::RegionMissing), "got {err:?}");
}

#[tokio::test]
async fn render_region_maps_invalid_argument_to_invalid() {
    use hades_core::persephone::extraction::ExtractionError;
    let err = render_against(Err(tonic::Code::InvalidArgument))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ExtractionError::RegionInvalid(_)),
        "got {err:?}"
    );
}

/// Every other status stays the boxed `Status`, which `db_figure` reads as
/// "unavailable".
#[tokio::test]
async fn render_region_leaves_other_statuses_boxed() {
    use hades_core::persephone::extraction::ExtractionError;
    for code in [
        tonic::Code::Internal,
        tonic::Code::Unavailable,
        tonic::Code::ResourceExhausted,
    ] {
        let err = render_against(Err(code)).await.unwrap_err();
        assert!(
            matches!(&err, ExtractionError::Status(s) if s.code() == code),
            "{code:?} gave {err:?}"
        );
    }
}

#[tokio::test]
async fn render_region_returns_the_png() {
    let png = vec![0x89, b'P', b'N', b'G'];
    let got = render_against(Ok(hades_proto::extraction::RenderRegionResponse {
        png: png.clone(),
        width: 64,
        height: 32,
    }))
    .await
    .unwrap();
    assert_eq!((got.png, got.width, got.height), (png, 64, 32));
}

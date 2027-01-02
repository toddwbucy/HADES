//! A stand-in for the MCP endpoint, inside the test process.
//!
//! It speaks TLS 1.3 on a loopback port the system picks, and answers each tool
//! with the reply file that `hades-core` checks against its own handlers.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use rustls::client::danger::HandshakeSignatureValid;
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms, aws_lc_rs};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{DigitallySignedStruct, DistinguishedName, ServerConfig, SignatureScheme};
use rustls_pki_types::{CertificateDer, PrivateKeyDer, UnixTime};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

macro_rules! reply_file {
    ($name:literal) => {
        serde_json::from_str(include_str!(concat!(
            "../../../hades-core/testdata/viewer/replies/",
            $name
        )))
        .unwrap()
    };
}

#[path = "fake_home.rs"]
mod fake_home;
use fake_home::Home;

/// One request as it arrived: the tool, if it was a call of one, and everything
/// that was sent beside the body.
#[derive(Clone)]
pub struct RecordedCall {
    pub tool: Option<String>,
    pub arguments: Value,
    pub request_line: String,
    pub headers: Vec<(String, String)>,
}

pub struct FakeEndpoint {
    pub url: String,
    /// The endpoint's certificate in PEM form, for `endpoint.crt`.
    pub certificate: String,
    calls: Arc<Mutex<Vec<RecordedCall>>>,
    connections: Arc<AtomicUsize>,
    refusal: Arc<Mutex<Option<String>>>,
    listening: tokio::task::JoinHandle<()>,
    open: Arc<Mutex<tokio::task::JoinSet<()>>>,
    home: Arc<Mutex<Home>>,
}

impl FakeEndpoint {
    /// `client` is the one certificate it takes. With `None` it asks for none.
    pub async fn start(client: Option<CertificateDer<'static>>) -> Self {
        let mut params = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()]).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = params.self_signed(&key).unwrap();
        let provider = aws_lc_rs::default_provider();
        let algorithms = provider.signature_verification_algorithms;
        let config = ServerConfig::builder_with_provider(Arc::new(hybrid_only(provider)))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap();
        let config = match client {
            Some(listed) => {
                config.with_client_cert_verifier(Arc::new(OneClient { listed, algorithms }))
            }
            None => config.with_no_client_auth(),
        };
        let der = PrivateKeyDer::try_from(key.serialize_der()).unwrap();
        let config = config
            .with_single_cert(vec![cert.der().clone()], der)
            .unwrap();

        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}/mcp", tcp.local_addr().unwrap());
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let calls = Arc::new(Mutex::new(Vec::new()));
        let connections = Arc::new(AtomicUsize::new(0));
        let refusal = Arc::new(Mutex::new(None));
        let open = Arc::new(Mutex::new(tokio::task::JoinSet::new()));
        let (record, count) = (calls.clone(), connections.clone());
        let home = Arc::new(Mutex::new(Home::default()));
        let homes = home.clone();
        let (refused, tasks) = (refusal.clone(), open.clone());
        let listening = tokio::spawn(async move {
            loop {
                let (stream, _) = tcp.accept().await.unwrap();
                count.fetch_add(1, Ordering::SeqCst);
                let (acceptor, record) = (acceptor.clone(), record.clone());
                let (refused, home) = (refused.clone(), homes.clone());
                tasks.lock().unwrap().spawn(async move {
                    let Ok(stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let service = service_fn(|request| {
                        respond(request, record.clone(), refused.clone(), home.clone())
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await;
                });
            }
        });
        Self {
            url,
            certificate: cert.pem(),
            calls,
            connections,
            refusal,
            listening,
            open,
            home,
        }
    }

    /// The places of the map that the stand-in holds, with the state of each file.
    pub fn places(&self) -> std::collections::BTreeMap<String, Option<String>> {
        self.home.lock().unwrap().places()
    }

    pub fn calls(&self) -> Vec<RecordedCall> {
        self.calls.lock().unwrap().clone()
    }

    pub fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    /// From now on every tool call is a refusal with this text.
    pub fn refuse_all(&self, text: &str) {
        *self.refusal.lock().unwrap() = Some(text.to_owned());
    }

    /// From now on nothing listens, and every open connection is cut.
    pub async fn stop(&self) {
        self.listening.abort();
        let mut open = std::mem::take(&mut *self.open.lock().unwrap());
        open.shutdown().await;
        // The listener's port closes when its task has ended.
        while !self.listening.is_finished() {
            tokio::task::yield_now().await;
        }
    }
}

/// The key exchanges of the real endpoint, so a client without them fails here.
fn hybrid_only(mut provider: CryptoProvider) -> CryptoProvider {
    use rustls::NamedGroup::{X25519MLKEM768, secp256r1MLKEM768, secp384r1MLKEM1024};
    let hybrid = [X25519MLKEM768, secp256r1MLKEM768, secp384r1MLKEM1024];
    provider
        .kx_groups
        .retain(|group| hybrid.contains(&group.name()));
    assert!(!provider.kx_groups.is_empty());
    provider
}

/// Takes the one listed certificate and no other, as the endpoint does.
#[derive(Debug)]
struct OneClient {
    listed: CertificateDer<'static>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ClientCertVerifier for OneClient {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        if *end_entity == self.listed {
            return Ok(ClientCertVerified::assertion());
        }
        Err(rustls::Error::General("not listed".into()))
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.3 only".into()))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

async fn respond(
    request: hyper::Request<Incoming>,
    record: Arc<Mutex<Vec<RecordedCall>>>,
    refusal: Arc<Mutex<Option<String>>>,
    home: Arc<Mutex<Home>>,
) -> Result<hyper::Response<Full<Bytes>>, hyper::Error> {
    let request_line = format!("{} {}", request.method(), request.uri());
    let headers = request.headers().iter().map(|(name, value)| {
        let value = String::from_utf8_lossy(value.as_bytes()).into_owned();
        (name.to_string(), value)
    });
    let headers = headers.collect();
    let body = request.into_body().collect().await?.to_bytes();
    let message: Value = serde_json::from_slice(&body).unwrap();
    let params = &message["params"];
    let tool = params["name"].as_str().map(str::to_owned);
    let (status, body) = match (message["method"].as_str(), tool.as_deref()) {
        (Some("initialize"), _) => (
            200,
            result(&message, json!({"protocolVersion": "2025-03-26"})),
        ),
        (Some("tools/call"), Some(tool)) => {
            let refused = refusal.lock().unwrap().clone();
            // The endpoint's own refusal is plain text, not an envelope.
            let failed = refused.is_some();
            let text = refused.unwrap_or_else(|| {
                json!({"request_id": null, "success": true, "error": null, "error_code": null,
                "data": if tool.starts_with("home_") || tool == "ingest_status" {
                    home.lock().unwrap().reply(tool, &params["arguments"])
                } else {
                    reply(tool, &params["arguments"])
                }})
                .to_string()
            });
            let content = json!([{"type": "text", "text": text}]);
            let answer = json!({"content": content, "isError": failed});
            (200, result(&message, answer))
        }
        _ => (202, String::new()),
    };
    record.lock().unwrap().push(RecordedCall {
        tool,
        arguments: params["arguments"].clone(),
        request_line,
        headers,
    });
    let response = hyper::Response::builder().status(status);
    Ok(response.body(Full::new(Bytes::from(body))).unwrap())
}

fn result(message: &Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": message["id"], "result": result}).to_string()
}

fn reply(tool: &str, arguments: &Value) -> Value {
    let neighbors: Value = reply_file!("graph_neighbors.json");
    match tool {
        "orient" => reply_file!("orient.json"),
        "graph_list" => reply_file!("graph_list.json"),
        "db_collections" => reply_file!("db_collections.json"),
        "db_list" => reply_file!("db_list.json"),
        "db_query" => reply_file!("db_query.json"),
        "graph_neighbors" => neighbors,
        // The files hold one document and one text. The chunk of a hit is the
        // neighbor's, so the parts of the page fit together.
        "db_lookup" if arguments["fields"][0] == "_id" => {
            let vertex = &neighbors["results"][0]["vertex"];
            let row = json!({"_id": vertex["_id"], "chunk_index": vertex["chunk_index"]});
            json!({"collection": "chunks", "documents": [row], "count": 1})
        }
        "db_lookup" => reply_file!("db_lookup.json"),
        "db_get"
            if arguments["key"]
                .as_str()
                .is_some_and(|key| key.contains("made_up")) =>
        {
            let key = arguments["key"].as_str().unwrap();
            let id = format!("{}/{key}", arguments["collection"].as_str().unwrap());
            match arguments["collection"].as_str().unwrap() {
                "documents" => {
                    let hash = Sha256::digest(made_up_pdf());
                    let hash: String = hash.iter().map(|b| format!("{b:02x}")).collect();
                    json!({"_id": id, "_key": key, "source": "home_map", "content_hash": hash})
                }
                "home_files" => json!({"name": "Made up.pdf", "parent": "made_up_folder"}),
                "home_folders" => json!({"name": "papers", "parent": "root"}),
                _ => json!({
                    "_id": id, "_key": key, "parent_key": "made_up", "chunk_index": 1,
                    "text": "## Second\n\nA river carries the small stones far-\nther than the large ones.",
                }),
            }
        }
        "db_get" if arguments["collection"] == "chunks" => {
            let mut chunk = neighbors["results"][0]["vertex"].clone();
            let text: Value = reply_file!("db_lookup.json");
            chunk["text"] = text["documents"][0]["text"].clone();
            chunk
        }
        "db_get" => reply_file!("db_get.json"),
        other => panic!("the viewer calls no tool named {other}"),
    }
}

/// A PDF of three pages, each with a line of its own. The first counts in units of two
/// points, and the last is turned.
pub fn made_up_pdf() -> Vec<u8> {
    let lines = [
        "The first page is about rain on a roof.",
        "A river carries the small stones farther than the large ones.",
        "The last page is about snow in the hills.",
    ];
    let mut objects = vec![
        "<</Type/Catalog/Pages 2 0 R>>".to_owned(),
        "<</Type/Pages/Count 3/Kids[4 0 R 6 0 R 8 0 R]>>".to_owned(),
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_owned(),
    ];
    let kinds = ["/UserUnit 2", "", "/Rotate 90"];
    for (i, line) in lines.iter().enumerate() {
        let kind = kinds[i];
        let words = format!("BT /F1 18 Tf 50 700 Td ({line}) Tj ET");
        objects.push(format!(
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]{kind}/Resources<</Font<</F1 3 0 R>>>>/Contents {} 0 R>>",
            5 + 2 * i
        ));
        objects.push(format!(
            "<</Length {}>>\nstream\n{words}\nendstream",
            words.len()
        ));
    }
    let mut pdf = "%PDF-1.4\n".to_owned();
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (i, object) in objects.iter().enumerate() {
        table += &format!("{:010} 00000 n \n", pdf.len());
        pdf += &format!("{} 0 obj\n{object}\nendobj\n", i + 1);
    }
    let start = pdf.len();
    pdf += &format!(
        "{table}trailer\n<</Size {}/Root 1 0 R>>\nstartxref\n{start}\n%%EOF\n",
        objects.len() + 1
    );
    pdf.into_bytes()
}

//! TLS for the MCP endpoint (s11): HTTPS only, post-quantum key exchange only.
//!
//! The endpoint speaks TLS 1.3 and offers only the hybrid ML-KEM groups, so a
//! recorded session cannot be decrypted later by a quantum computer. The hybrid
//! keeps X25519 or ECDH inside the exchange, so it is no weaker than classical
//! TLS if ML-KEM is broken. A client offering only classical groups, or only
//! TLS 1.2, fails the handshake: there is no fallback to downgrade to. Clients
//! need OpenSSL 3.5 or later (Node 24 and later, so Claude Code), which offers
//! X25519MLKEM768 first by default.
//!
//! A connection whose first byte is not a TLS handshake record gets a fixed
//! plain-text 400 naming https, so a client pointed at `http://` learns why
//! rather than seeing a reset.

use std::io;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use anyhow::{Context, Result};
use rustls::ServerConfig;
use rustls::crypto::aws_lc_rs::{self, kx_group};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::sync::mpsc;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

/// How long a connection has to complete its TLS handshake.
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// What a connection that does not start with a TLS handshake receives.
pub(crate) const PLAINTEXT_REFUSAL: &[u8] = b"HTTP/1.1 400 Bad Request\r\n\
Content-Type: text/plain\r\nConnection: close\r\nContent-Length: 32\r\n\r\n\
this endpoint serves only https\n";

/// The first byte of every TLS record that opens a handshake.
const TLS_HANDSHAKE_RECORD: u8 = 0x16;

/// Finished handshakes waiting for `accept`. Matches the connection cap.
const HANDSHAKED_QUEUE: usize = 64;

/// The provider the endpoint uses: aws-lc-rs with only the hybrid ML-KEM
/// groups, strongest-supported-first as clients order them. Never the process
/// default, whose groups include classical-only X25519 and P-256.
pub(crate) fn server_provider() -> rustls::crypto::CryptoProvider {
    let mut provider = aws_lc_rs::default_provider();
    provider.kx_groups = vec![
        kx_group::X25519MLKEM768,
        kx_group::SECP256R1MLKEM768,
        kx_group::SECP384R1MLKEM1024,
    ];
    provider
}

/// Load the endpoint's certificate chain and key into a TLS 1.3 server config.
///
/// Fails, naming the path, when a file is missing or holds no certificate or
/// key, when the key is readable by other users, or when the key does not
/// match the certificate. Called before the listener opens.
pub fn load_tls(cert: &Path, key: &Path) -> Result<Arc<ServerConfig>> {
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(key)
            .with_context(|| format!("cannot read MCP TLS key {}", key.display()))?
            .permissions()
            .mode();
        // Group read is allowed: VM 180 keeps service secrets root:hades 0640.
        anyhow::ensure!(
            mode & 0o007 == 0,
            "MCP TLS key {} is readable by other users (mode {:o}); set it to 0640 or 0600",
            key.display(),
            mode & 0o777
        );
    }
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert)
        .with_context(|| format!("cannot read MCP TLS certificate {}", cert.display()))?
        .collect::<std::result::Result<_, _>>()
        .with_context(|| format!("MCP TLS certificate {} is not valid PEM", cert.display()))?;
    anyhow::ensure!(
        !certs.is_empty(),
        "MCP TLS certificate {} holds no certificate",
        cert.display()
    );
    let key_der = PrivateKeyDer::from_pem_file(key)
        .with_context(|| format!("MCP TLS key {} holds no usable private key", key.display()))?;
    let mut config = ServerConfig::builder_with_provider(Arc::new(server_provider()))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("the TLS provider does not support TLS 1.3")?
        .with_no_client_auth()
        .with_single_cert(certs, key_der)
        .with_context(|| {
            format!(
                "MCP TLS certificate {} and key {} do not form a usable pair",
                cert.display(),
                key.display()
            )
        })?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// A connection whose handshake finished, with its peer address.
type Handshaked<L> = (
    TlsStream<Replay<<L as axum::serve::Listener>::Io>>,
    <L as axum::serve::Listener>::Addr,
);

/// A listener that hands axum only connections that completed a TLS handshake.
///
/// A background task accepts from `inner` and runs each handshake as its own
/// task under a timeout, so a client that connects and stalls cannot hold up
/// another. In production `inner` is the admitted listener, so its connection
/// permit is held through the handshake and the cap covers handshakes too.
pub struct TlsListener<L: axum::serve::Listener> {
    ready: mpsc::Receiver<Handshaked<L>>,
    local_addr: Result<L::Addr, (io::ErrorKind, String)>,
    accepting: tokio::task::JoinHandle<()>,
}

impl<L> TlsListener<L>
where
    L: axum::serve::Listener,
    L::Io: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    L::Addr: Clone + Send + Sync + std::fmt::Debug + 'static,
{
    pub fn new(mut inner: L, config: Arc<ServerConfig>, handshake_timeout: Duration) -> Self {
        let local_addr = inner.local_addr().map_err(|e| (e.kind(), e.to_string()));
        let (tx, ready) = mpsc::channel(HANDSHAKED_QUEUE);
        let acceptor = TlsAcceptor::from(config);
        let accepting = tokio::spawn(async move {
            loop {
                let (io, addr) = inner.accept().await;
                if tx.is_closed() {
                    break;
                }
                let tx = tx.clone();
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    match tokio::time::timeout(handshake_timeout, handshake(io, acceptor)).await {
                        Ok(Some(stream)) => {
                            let _ = tx.send((stream, addr)).await;
                        }
                        Ok(None) => {}
                        // Debug, not warn: a port scan must not fill the journal.
                        Err(_) => tracing::debug!(?addr, "MCP TLS handshake timed out"),
                    }
                });
            }
        });
        Self {
            ready,
            local_addr,
            accepting,
        }
    }
}

impl<L: axum::serve::Listener> Drop for TlsListener<L> {
    fn drop(&mut self) {
        self.accepting.abort();
    }
}

impl<L> axum::serve::Listener for TlsListener<L>
where
    L: axum::serve::Listener,
    L::Io: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    L::Addr: Clone + Send + Sync + std::fmt::Debug + 'static,
{
    type Io = TlsStream<Replay<L::Io>>;
    type Addr = L::Addr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.ready.recv().await {
            Some(ready) => ready,
            // The accept task only ends when the listener is dropped, so this
            // is unreachable while axum holds it. Never return, like a
            // listener with no more clients.
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.local_addr
            .clone()
            .map_err(|(kind, message)| io::Error::new(kind, message))
    }
}

/// Read the first byte. A TLS handshake record goes on to the handshake with
/// that byte replayed. Anything else gets [`PLAINTEXT_REFUSAL`] and is closed.
///
/// The byte is read here rather than by tokio-rustls's lazy acceptor because
/// that acceptor writes a TLS alert before giving the stream back, which would
/// put binary bytes ahead of the plain-text reply.
async fn handshake<IO>(mut io: IO, acceptor: TlsAcceptor) -> Option<TlsStream<Replay<IO>>>
where
    IO: AsyncRead + AsyncWrite + Unpin,
{
    let mut first = [0u8; 1];
    if io.read_exact(&mut first).await.is_err() {
        return None;
    }
    if first[0] != TLS_HANDSHAKE_RECORD {
        let _ = io.write_all(PLAINTEXT_REFUSAL).await;
        let _ = io.shutdown().await;
        tracing::debug!("MCP connection sent plain HTTP; refused with 400");
        return None;
    }
    match acceptor
        .accept(Replay {
            first: Some(first[0]),
            inner: io,
        })
        .await
    {
        Ok(stream) => Some(stream),
        Err(e) => {
            tracing::debug!(error = %e, "MCP TLS handshake failed");
            None
        }
    }
}

/// A stream that yields one byte already read from it before the rest.
pub struct Replay<IO> {
    first: Option<u8>,
    inner: IO,
}

impl<IO: AsyncRead + Unpin> AsyncRead for Replay<IO> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if let Some(byte) = self.first.take() {
            if buf.remaining() == 0 {
                self.first = Some(byte);
                return Poll::Ready(Ok(()));
            }
            buf.put_slice(&[byte]);
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<IO: AsyncWrite + Unpin> AsyncWrite for Replay<IO> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::crypto::SupportedKxGroup;
    use rustls::crypto::aws_lc_rs::kx_group;
    use rustls::{NamedGroup, RootCertStore, SupportedProtocolVersion};
    use std::net::SocketAddr;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct Pair {
        _dir: tempfile::TempDir,
        cert: std::path::PathBuf,
        key: std::path::PathBuf,
        der: rustls_pki_types::CertificateDer<'static>,
    }

    fn pair() -> Pair {
        let made = rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()])
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let cert = dir.path().join("mcp.crt");
        let key = dir.path().join("mcp.key");
        std::fs::write(&cert, made.cert.pem()).unwrap();
        std::fs::write(&key, made.signing_key.serialize_pem()).unwrap();
        set_mode(&key, 0o600);
        Pair {
            _dir: dir,
            cert,
            key,
            der: made.cert.der().clone(),
        }
    }

    fn set_mode(path: &std::path::Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    fn roots(pair: &Pair) -> RootCertStore {
        let mut roots = RootCertStore::empty();
        roots.add(pair.der.clone()).unwrap();
        roots
    }

    async fn serve(pair: &Pair, handshake_timeout: Duration) -> SocketAddr {
        let config = load_tls(&pair.cert, &pair.key).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route("/healthz", axum::routing::get(|| async { "ok" }));
        tokio::spawn(async move {
            axum::serve(TlsListener::new(listener, config, handshake_timeout), app)
                .await
                .unwrap();
        });
        addr
    }

    /// GET /healthz over TLS with the given client groups and versions.
    /// Returns the status, the body and the negotiated key exchange group.
    async fn tls_get(
        addr: SocketAddr,
        roots: RootCertStore,
        kx_groups: Option<Vec<&'static dyn SupportedKxGroup>>,
        versions: &[&'static SupportedProtocolVersion],
    ) -> std::io::Result<(u16, String, NamedGroup)> {
        let mut provider = rustls::crypto::aws_lc_rs::default_provider();
        if let Some(groups) = kx_groups {
            provider.kx_groups = groups;
        }
        let config = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
            .with_protocol_versions(versions)
            .unwrap()
            .with_root_certificates(roots)
            .with_no_client_auth();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
        let tcp = tokio::net::TcpStream::connect(addr).await?;
        let name = rustls_pki_types::ServerName::try_from("127.0.0.1").unwrap();
        let mut tls = connector.connect(name, tcp).await?;
        let group = tls
            .get_ref()
            .1
            .negotiated_key_exchange_group()
            .unwrap()
            .name();
        tls.write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await?;
        let mut buf = Vec::new();
        // A peer that closes without close_notify ends the read with an error
        // after the response arrived; the bytes are what matter.
        let _ = tls.read_to_end(&mut buf).await;
        let text = String::from_utf8_lossy(&buf).into_owned();
        let status = text[9..12].parse().unwrap();
        let body = text
            .split("\r\n\r\n")
            .nth(1)
            .unwrap_or_default()
            .to_string();
        Ok((status, body, group))
    }

    const TLS13: &[&SupportedProtocolVersion] = &[&rustls::version::TLS13];

    #[tokio::test]
    async fn https_with_the_certificate_trusted_is_served() {
        let pair = pair();
        let addr = serve(&pair, HANDSHAKE_TIMEOUT).await;
        let (status, body, group) = tls_get(addr, roots(&pair), None, TLS13).await.unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, "ok");
        assert_eq!(group, NamedGroup::X25519MLKEM768);
    }

    #[tokio::test]
    async fn a_classical_only_client_is_refused() {
        let pair = pair();
        let addr = serve(&pair, HANDSHAKE_TIMEOUT).await;
        let classical: Vec<&'static dyn SupportedKxGroup> =
            vec![kx_group::X25519, kx_group::SECP256R1];
        assert!(
            tls_get(addr, roots(&pair), Some(classical), TLS13)
                .await
                .is_err()
        );
        let (status, _, _) = tls_get(addr, roots(&pair), None, TLS13).await.unwrap();
        assert_eq!(status, 200);
    }

    #[tokio::test]
    async fn a_tls12_only_client_is_refused() {
        let pair = pair();
        let addr = serve(&pair, HANDSHAKE_TIMEOUT).await;
        let tls12: &[&SupportedProtocolVersion] = &[&rustls::version::TLS12];
        assert!(tls_get(addr, roots(&pair), None, tls12).await.is_err());
    }

    #[tokio::test]
    async fn plain_http_gets_the_https_refusal() {
        assert_eq!(
            PLAINTEXT_REFUSAL.len()
                - PLAINTEXT_REFUSAL
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .unwrap()
                - 4,
            32,
            "Content-Length must match the body"
        );
        let pair = pair();
        let addr = serve(&pair, HANDSHAKE_TIMEOUT).await;
        let mut tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        tcp.write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let mut buf = Vec::new();
        tcp.read_to_end(&mut buf).await.unwrap();
        assert_eq!(buf, PLAINTEXT_REFUSAL);
    }

    #[tokio::test]
    async fn an_untrusted_client_is_refused() {
        let pair = pair();
        let addr = serve(&pair, HANDSHAKE_TIMEOUT).await;
        let err = tls_get(addr, RootCertStore::empty(), None, TLS13)
            .await
            .unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("certificate"),
            "{err}"
        );
        let (status, _, _) = tls_get(addr, roots(&pair), None, TLS13).await.unwrap();
        assert_eq!(status, 200);
    }

    #[tokio::test]
    async fn a_silent_connection_does_not_block_a_handshake() {
        let pair = pair();
        let addr = serve(&pair, Duration::from_secs(1)).await;
        let mut silent = tokio::net::TcpStream::connect(addr).await.unwrap();
        let started = std::time::Instant::now();
        let (status, _, _) = tls_get(addr, roots(&pair), None, TLS13).await.unwrap();
        assert_eq!(status, 200);
        assert!(started.elapsed() < Duration::from_secs(2));
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let mut buf = [0u8; 16];
        let n = tokio::time::timeout(Duration::from_secs(1), silent.read(&mut buf))
            .await
            .expect("the silent connection is closed by now")
            .unwrap_or(0);
        assert_eq!(n, 0, "nothing is written to a connection that sent nothing");
    }

    #[test]
    fn load_tls_refuses_a_world_readable_key() {
        let pair = pair();
        set_mode(&pair.key, 0o644);
        let m = format!("{:#}", load_tls(&pair.cert, &pair.key).unwrap_err());
        assert!(m.contains(&pair.key.display().to_string()), "{m}");
        for ok in [0o640, 0o600] {
            set_mode(&pair.key, ok);
            load_tls(&pair.cert, &pair.key).unwrap();
        }
    }

    #[test]
    fn load_tls_refuses_a_mismatched_pair() {
        let one = pair();
        let other = pair();
        let m = format!("{:#}", load_tls(&one.cert, &other.key).unwrap_err());
        assert!(m.contains(&one.cert.display().to_string()), "{m}");
        assert!(m.contains(&other.key.display().to_string()), "{m}");
    }

    #[test]
    fn load_tls_names_a_missing_file() {
        let pair = pair();
        let missing = pair.cert.with_file_name("absent.crt");
        let m = format!("{:#}", load_tls(&missing, &pair.key).unwrap_err());
        assert!(m.contains("absent.crt"), "{m}");
    }
}

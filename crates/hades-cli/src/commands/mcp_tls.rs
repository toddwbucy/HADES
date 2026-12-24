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
//! Once a clients file entry lists a certificate, the handshake also asks the
//! client for one (g9). A certificate on no entry, or one whose key the client
//! does not hold, fails the handshake. While no entry lists one, the handshake
//! asks for none. The check is `ListedClientCerts` in `mcp_client_certs`.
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
use axum::extract::connect_info::Connected;
use axum::serve::IncomingStream;
use rustls::ServerConfig;
use rustls::crypto::aws_lc_rs::{self, kx_group};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::sync::mpsc;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

use super::mcp_client_certs::{
    CertFingerprint, ClientCertPolicy, ListedClientCerts, PeerCertificate,
};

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
///
/// `clients` decides whether the handshake asks for a client certificate, and
/// which ones pass (g9).
pub fn load_tls(cert: &Path, key: &Path, clients: &ClientCertPolicy) -> Result<Arc<ServerConfig>> {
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
    let provider = Arc::new(server_provider());
    let algorithms = provider.signature_verification_algorithms;
    let check = |listed: &[CertFingerprint], mandatory| {
        Arc::new(ListedClientCerts::new(
            listed.to_vec(),
            mandatory,
            algorithms,
        ))
    };
    let builder = ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("the TLS provider does not support TLS 1.3")?;
    let builder = match clients {
        ClientCertPolicy::NotAsked => builder.with_no_client_auth(),
        ClientCertPolicy::Optional(listed) => {
            builder.with_client_cert_verifier(check(listed, false))
        }
        ClientCertPolicy::Required(listed) => {
            builder.with_client_cert_verifier(check(listed, true))
        }
    };
    let mut config = builder.with_single_cert(certs, key_der).with_context(|| {
        format!(
            "MCP TLS certificate {} and key {} do not form a usable pair",
            cert.display(),
            key.display()
        )
    })?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    // Keep no session and offer none (g9). rustls resumes sessions by default,
    // and a resumed one restores the certificate of its first handshake without
    // running the check again. With none to resume, every connection goes
    // through the check. The cost is one full handshake for each new connection.
    config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});
    config.send_tls13_tickets = 0;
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

/// What the token check learns of a connection (g9), read from its own TLS
/// session once, when axum takes the connection. rustls records a certificate
/// there only after the client signed the handshake with its key.
///
/// The first certificate is the one that was checked and signed for. A client
/// can append copies of other certificates after it, and they are not read.
impl<L> Connected<IncomingStream<'_, TlsListener<L>>> for PeerCertificate
where
    L: axum::serve::Listener,
    L::Io: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    L::Addr: Clone + Send + Sync + std::fmt::Debug + 'static,
{
    fn connect_info(stream: IncomingStream<'_, TlsListener<L>>) -> Self {
        let chain = stream.io().get_ref().1.peer_certificates();
        Self(
            chain
                .and_then(|chain| chain.first())
                .map(|cert| CertFingerprint::of_der(cert)),
        )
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

/// The certificates and the client that tests of a TLS endpoint need (g9).
///
/// A test client holds a key, so nothing here derives `Debug` over a
/// certificate or a key, and [`Seen`] carries only text and numbers: a failing
/// assertion prints neither.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use rustls::client::ResolvesClientCert;
    use rustls::crypto::SupportedKxGroup;
    use rustls::sign::CertifiedKey;
    use rustls::{NamedGroup, RootCertStore, SignatureScheme, SupportedProtocolVersion};
    use rustls_pki_types::PrivatePkcs8KeyDer;
    use std::net::SocketAddr;

    /// The endpoint's own certificate and key, on disk as `load_tls` reads them.
    pub(crate) struct Pair {
        _dir: tempfile::TempDir,
        pub cert: std::path::PathBuf,
        pub key: std::path::PathBuf,
        der: CertificateDer<'static>,
    }

    pub(crate) fn pair() -> Pair {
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

    pub(crate) fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    pub(crate) fn roots(pair: &Pair) -> RootCertStore {
        let mut roots = RootCertStore::empty();
        roots.add(pair.der.clone()).unwrap();
        roots
    }

    /// A self-signed client certificate made for one test.
    pub(crate) struct ClientCert {
        pub der: CertificateDer<'static>,
        pub fingerprint: CertFingerprint,
        key: PrivatePkcs8KeyDer<'static>,
    }

    impl ClientCert {
        fn private_key(&self) -> PrivateKeyDer<'static> {
            PrivateKeyDer::Pkcs8(self.key.clone_key())
        }
    }

    pub(crate) fn client_cert(name: &str) -> ClientCert {
        client_cert_from(rcgen::CertificateParams::new(vec![name.into()]).unwrap())
    }

    /// The same, for a test that sets a date or a flag inside the certificate.
    pub(crate) fn client_cert_from(params: rcgen::CertificateParams) -> ClientCert {
        let key = rcgen::KeyPair::generate().unwrap();
        let der = params.self_signed(&key).unwrap().der().clone();
        ClientCert {
            fingerprint: CertFingerprint::of_der(&der),
            der,
            key: PrivatePkcs8KeyDer::from(key.serialize_der()),
        }
    }

    /// What the test client holds.
    pub(crate) enum Holds<'a> {
        Nothing,
        Cert(&'a ClientCert),
        /// These bytes as the certificate, signed for with the key of `key`.
        Forged {
            der: Vec<u8>,
            key: &'a ClientCert,
        },
        /// The first certificate with its key, and the second sent after it.
        /// The second needs no key: a certificate is public.
        CertThen(&'a ClientCert, &'a ClientCert),
    }

    /// Presents one chain whatever the server asks. rustls's own builder
    /// refuses a certificate and key that do not match, and a forger would not.
    struct Presents(Arc<CertifiedKey>);

    /// By hand: the derived form would print the certificate's bytes.
    impl std::fmt::Debug for Presents {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Presents")
        }
    }

    impl ResolvesClientCert for Presents {
        fn resolve(&self, _: &[&[u8]], _: &[SignatureScheme]) -> Option<Arc<CertifiedKey>> {
            Some(self.0.clone())
        }

        fn has_certs(&self) -> bool {
            true
        }
    }

    pub(crate) fn client_config(
        roots: RootCertStore,
        holds: Holds<'_>,
        kx_groups: Option<Vec<&'static dyn SupportedKxGroup>>,
        versions: &[&'static SupportedProtocolVersion],
    ) -> Arc<rustls::ClientConfig> {
        let mut provider = aws_lc_rs::default_provider();
        if let Some(groups) = kx_groups {
            provider.kx_groups = groups;
        }
        let builder = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
            .with_protocol_versions(versions)
            .unwrap()
            .with_root_certificates(roots);
        Arc::new(match holds {
            Holds::Nothing => builder.with_no_client_auth(),
            Holds::Cert(cert) => builder
                .with_client_auth_cert(vec![cert.der.clone()], cert.private_key())
                .unwrap(),
            Holds::Forged { der, key } => {
                let signer = aws_lc_rs::sign::any_supported_type(&key.private_key()).unwrap();
                let forged = CertifiedKey::new(vec![CertificateDer::from(der)], signer);
                builder.with_client_cert_resolver(Arc::new(Presents(Arc::new(forged))))
            }
            Holds::CertThen(own, extra) => builder
                .with_client_auth_cert(vec![own.der.clone(), extra.der.clone()], own.private_key())
                .unwrap(),
        })
    }

    /// What one request showed.
    #[derive(Debug)]
    pub(crate) enum Seen {
        /// The client's connect call failed. The text is its error.
        ConnectFailed(String),
        /// Connect returned, no HTTP byte came back, and the read ended with
        /// this error. In TLS 1.3 the client finishes its handshake before the
        /// server judges its certificate, so a refusal shows up here.
        Refused(String),
        Served {
            status: u16,
            body: String,
            group: NamedGroup,
            kind: rustls::HandshakeKind,
        },
    }

    /// Send `request` over a new TLS connection and read until it closes.
    pub(crate) async fn tls_send(
        addr: SocketAddr,
        config: Arc<rustls::ClientConfig>,
        request: &[u8],
    ) -> Seen {
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let name = rustls_pki_types::ServerName::try_from("127.0.0.1").unwrap();
        let mut tls = match tokio_rustls::TlsConnector::from(config)
            .connect(name, tcp)
            .await
        {
            Ok(tls) => tls,
            Err(e) => return Seen::ConnectFailed(e.to_string()),
        };
        // The server may have refused and closed already. Its alert is still in
        // the socket, so the read below is what tells.
        let _ = tls.write_all(request).await;
        let mut buf = Vec::new();
        let end = tls.read_to_end(&mut buf).await;
        if buf.is_empty() {
            return Seen::Refused(match end {
                Ok(_) => "closed with no alert".into(),
                Err(e) => e.to_string(),
            });
        }
        // A peer that closes without close_notify ends the read with an error
        // after the response arrived; the bytes are what matter.
        let text = String::from_utf8_lossy(&buf);
        let session = tls.get_ref().1;
        Seen::Served {
            status: text[9..12].parse().unwrap(),
            body: text
                .split("\r\n\r\n")
                .nth(1)
                .unwrap_or_default()
                .to_string(),
            group: session.negotiated_key_exchange_group().unwrap().name(),
            kind: session.handshake_kind().unwrap(),
        }
    }

    /// A client's end of one connection, for a test that sends more than one
    /// request on it.
    pub(crate) type Connection = tokio_rustls::client::TlsStream<tokio::net::TcpStream>;

    /// One reply, read by its `content-length` so the connection stays usable.
    #[derive(Debug)]
    pub(crate) struct Reply {
        pub status: u16,
        /// Names in lower case, in the order they came.
        headers: Vec<(String, String)>,
        pub body: String,
    }

    impl Reply {
        pub(crate) fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, value)| value.as_str())
        }
    }

    /// Open one TLS connection. The only connect call [`send_on`] relies on.
    pub(crate) async fn tls_connect(
        addr: SocketAddr,
        config: Arc<rustls::ClientConfig>,
    ) -> Connection {
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let name = rustls_pki_types::ServerName::try_from("127.0.0.1").unwrap();
        tokio_rustls::TlsConnector::from(config)
            .connect(name, tcp)
            .await
            .unwrap()
    }

    /// Send one request on an open connection and read its whole reply. Fails
    /// the test if the server closed the connection instead of answering.
    pub(crate) async fn send_on(connection: &mut Connection, request: &[u8]) -> Reply {
        let exchange = async {
            connection.write_all(request).await.unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                head.push(connection.read_u8().await.expect("a reply, not a close"));
            }
            let head = String::from_utf8(head).unwrap();
            let headers: Vec<(String, String)> = head
                .lines()
                .skip(1)
                .filter_map(|line| line.split_once(':'))
                .map(|(name, value)| (name.to_lowercase(), value.trim().to_string()))
                .collect();
            let mut reply = Reply {
                status: head[9..12].parse().unwrap(),
                headers,
                body: String::new(),
            };
            let length = reply
                .header("content-length")
                .expect("the endpoint states each reply's length")
                .parse()
                .unwrap();
            let mut body = vec![0u8; length];
            connection.read_exact(&mut body).await.unwrap();
            reply.body = String::from_utf8(body).unwrap();
            reply
        };
        tokio::time::timeout(Duration::from_secs(10), exchange)
            .await
            .expect("the endpoint answered")
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use rustls::crypto::SupportedKxGroup;
    use rustls::{HandshakeKind, NamedGroup, RootCertStore, SupportedProtocolVersion};
    use std::net::SocketAddr;

    const HEALTHZ: &[u8] = b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";

    async fn serve(pair: &Pair, handshake_timeout: Duration) -> SocketAddr {
        serve_with(pair, &ClientCertPolicy::NotAsked, handshake_timeout).await
    }

    async fn serve_with(
        pair: &Pair,
        clients: &ClientCertPolicy,
        handshake_timeout: Duration,
    ) -> SocketAddr {
        let config = load_tls(&pair.cert, &pair.key, clients).unwrap();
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
        let config = client_config(roots, Holds::Nothing, kx_groups, versions);
        match tls_send(addr, config, HEALTHZ).await {
            Seen::Served {
                status,
                body,
                group,
                ..
            } => Ok((status, body, group)),
            Seen::ConnectFailed(e) => Err(std::io::Error::other(e)),
            // Not an `Err`: a caller that expects the handshake to fail must
            // not pass on a connection the endpoint accepted.
            Seen::Refused(e) => {
                panic!("the connection was accepted and then closed with no reply: {e}")
            }
        }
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

    // `.err().unwrap()` in these three, not `unwrap_err()`: that one would print
    // the whole config, certificate bytes included, if the call succeeded (g9).
    #[test]
    fn load_tls_refuses_a_world_readable_key() {
        let pair = pair();
        set_mode(&pair.key, 0o644);
        let m = format!(
            "{:#}",
            load_tls(&pair.cert, &pair.key, &ClientCertPolicy::NotAsked)
                .err()
                .unwrap()
        );
        assert!(m.contains(&pair.key.display().to_string()), "{m}");
        for ok in [0o640, 0o600] {
            set_mode(&pair.key, ok);
            load_tls(&pair.cert, &pair.key, &ClientCertPolicy::NotAsked).unwrap();
        }
    }

    #[test]
    fn load_tls_refuses_a_mismatched_pair() {
        let one = pair();
        let other = pair();
        let m = format!(
            "{:#}",
            load_tls(&one.cert, &other.key, &ClientCertPolicy::NotAsked)
                .err()
                .unwrap()
        );
        assert!(m.contains(&one.cert.display().to_string()), "{m}");
        assert!(m.contains(&other.key.display().to_string()), "{m}");
    }

    #[test]
    fn load_tls_names_a_missing_file() {
        let pair = pair();
        let missing = pair.cert.with_file_name("absent.crt");
        let m = format!(
            "{:#}",
            load_tls(&missing, &pair.key, &ClientCertPolicy::NotAsked)
                .err()
                .unwrap()
        );
        assert!(m.contains("absent.crt"), "{m}");
    }

    /// One GET /healthz to a new endpoint under `clients`, by a client that
    /// holds `holds` and is otherwise a default TLS 1.3 client.
    async fn healthz(clients: &ClientCertPolicy, holds: Holds<'_>) -> Seen {
        let pair = pair();
        let addr = serve_with(&pair, clients, HANDSHAKE_TIMEOUT).await;
        tls_send(
            addr,
            client_config(roots(&pair), holds, None, TLS13),
            HEALTHZ,
        )
        .await
    }

    fn assert_served(seen: Seen, case: &str) {
        assert!(
            matches!(seen, Seen::Served { status: 200, .. }),
            "{case}: {seen:?}"
        );
    }

    /// The connect call returned, no HTTP byte came back, and the read error
    /// names `alert`.
    fn assert_refused(seen: Seen, alert: &str, case: &str) {
        assert!(
            matches!(&seen, Seen::Refused(e) if e.contains(alert)),
            "{case}: wanted {alert}, saw {seen:?}"
        );
    }

    fn assert_connect_failed(seen: Seen, alert: &str, case: &str) {
        assert!(
            matches!(&seen, Seen::ConnectFailed(e) if e.contains(alert)),
            "{case}: wanted {alert}, saw {seen:?}"
        );
    }

    /// The two policies that ask for a certificate, each listing only `cert`.
    fn asking(cert: CertFingerprint) -> [ClientCertPolicy; 2] {
        [
            ClientCertPolicy::Optional(vec![cert]),
            ClientCertPolicy::Required(vec![cert]),
        ]
    }

    #[tokio::test]
    async fn a_listed_certificate_is_served_and_none_is_let_through_when_optional() {
        let alice = client_cert("alice");
        let policy = ClientCertPolicy::Optional(vec![alice.fingerprint]);
        assert_served(healthz(&policy, Holds::Cert(&alice)).await, "listed");
        assert_served(healthz(&policy, Holds::Nothing).await, "none");
    }

    #[tokio::test]
    async fn a_certificate_on_no_entry_fails_the_handshake() {
        let (alice, bob) = (client_cert("alice"), client_cert("bob"));
        for policy in asking(alice.fingerprint) {
            let seen = healthz(&policy, Holds::Cert(&bob)).await;
            assert_refused(seen, "AccessDenied", &policy.to_string());
        }
    }

    #[tokio::test]
    async fn no_certificate_fails_the_handshake_when_one_is_required() {
        let alice = client_cert("alice");
        let policy = ClientCertPolicy::Required(vec![alice.fingerprint]);
        assert_refused(
            healthz(&policy, Holds::Nothing).await,
            "CertificateRequired",
            "none",
        );
        assert_served(healthz(&policy, Holds::Cert(&alice)).await, "listed");
    }

    /// A certificate is public, so a copy of a listed one must open nothing.
    #[tokio::test]
    async fn a_listed_certificate_without_its_key_fails_the_handshake() {
        let (alice, bob) = (client_cert("alice"), client_cert("bob"));
        for policy in asking(alice.fingerprint) {
            let copied = Holds::Forged {
                der: alice.der.to_vec(),
                key: &bob,
            };
            let seen = healthz(&policy, copied).await;
            assert_refused(seen, "DecryptError", &policy.to_string());
        }
    }

    #[tokio::test]
    async fn bytes_that_are_not_a_certificate_cannot_pass() {
        let (alice, bob) = (client_cert("alice"), client_cert("bob"));
        let garbage = vec![0xa5u8; 300];
        let present = || Holds::Forged {
            der: garbage.clone(),
            key: &bob,
        };
        for policy in asking(alice.fingerprint) {
            let seen = healthz(&policy, present()).await;
            assert_refused(seen, "AccessDenied", &format!("not listed, {policy}"));
        }
        // Listed by an operator's mistake: there is no key in them to sign for.
        for policy in asking(CertFingerprint::of_der(&garbage)) {
            let seen = healthz(&policy, present()).await;
            assert_refused(seen, "BadCertificate", &format!("listed, {policy}"));
        }
    }

    #[tokio::test]
    async fn the_dates_and_flags_inside_a_listed_certificate_are_not_read() {
        let mut ended = rcgen::CertificateParams::new(vec!["ended".into()]).unwrap();
        ended.not_after = rcgen::date_time_ymd(2020, 1, 1);
        let mut authority = rcgen::CertificateParams::new(vec!["authority".into()]).unwrap();
        authority.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        for (case, params) in [("ended", ended), ("authority", authority)] {
            let cert = client_cert_from(params);
            for policy in asking(cert.fingerprint) {
                assert_served(healthz(&policy, Holds::Cert(&cert)).await, case);
            }
        }
    }

    #[tokio::test]
    async fn an_endpoint_with_no_listed_certificate_serves_a_client_that_holds_one() {
        let alice = client_cert("alice");
        assert_served(
            healthz(&ClientCertPolicy::NotAsked, Holds::Cert(&alice)).await,
            "not asked",
        );
    }

    #[tokio::test]
    async fn the_s11_rules_hold_under_every_client_certificate_policy() {
        let alice = client_cert("alice");
        let [optional, required] = asking(alice.fingerprint);
        for policy in [ClientCertPolicy::NotAsked, optional, required] {
            let case = policy.to_string();
            let pair = pair();
            let addr = serve_with(&pair, &policy, HANDSHAKE_TIMEOUT).await;
            let send = |kx_groups, versions| {
                let config = client_config(roots(&pair), Holds::Cert(&alice), kx_groups, versions);
                tls_send(addr, config, HEALTHZ)
            };

            let seen = send(None, TLS13).await;
            assert!(
                matches!(
                    seen,
                    Seen::Served {
                        status: 200,
                        group: NamedGroup::X25519MLKEM768,
                        kind: HandshakeKind::Full,
                        ..
                    }
                ),
                "{case}: {seen:?}"
            );

            let classical: Vec<&'static dyn SupportedKxGroup> =
                vec![kx_group::X25519, kx_group::SECP256R1];
            let seen = send(Some(classical), TLS13).await;
            assert_connect_failed(seen, "HandshakeFailure", &case);

            let seen = send(None, &[&rustls::version::TLS12]).await;
            assert_connect_failed(seen, "ProtocolVersion", &case);
        }
    }

    /// Two connections by one client, both served after a full handshake. They
    /// share one client config, because that is where a client keeps a session
    /// to offer the second time.
    async fn assert_resumes_nothing(policy: ClientCertPolicy, holds: Holds<'_>) {
        let pair = pair();
        let addr = serve_with(&pair, &policy, HANDSHAKE_TIMEOUT).await;
        let client = client_config(roots(&pair), holds, None, TLS13);
        for connection in ["first", "second"] {
            let seen = tls_send(addr, client.clone(), HEALTHZ).await;
            assert!(
                matches!(
                    seen,
                    Seen::Served {
                        status: 200,
                        kind: HandshakeKind::Full,
                        ..
                    }
                ),
                "{policy}, {connection} connection: {seen:?}"
            );
        }
    }

    /// Either line in `load_tls` alone stops resumption today, so the two tests
    /// after this one cannot tell when one goes missing (g9). The last three
    /// hold by rustls's defaults: `max_tls13_tickets` above 0 would let a
    /// client's request override `send_tls13_tickets`, a stateless ticket would
    /// be a session kept by the client, and early data is a request sent before
    /// the handshake ends.
    #[test]
    fn the_endpoint_keeps_and_issues_no_session() {
        let pair = pair();
        let [optional, required] = asking(client_cert("alice").fingerprint);
        for policy in [ClientCertPolicy::NotAsked, optional, required] {
            let config = load_tls(&pair.cert, &pair.key, &policy).unwrap();
            assert_eq!(config.send_tls13_tickets, 0, "{policy}: tickets sent");
            assert!(!config.session_storage.can_cache(), "{policy}: a store");
            assert_eq!(config.max_tls13_tickets, 0, "{policy}: tickets on request");
            assert!(!config.ticketer.enabled(), "{policy}: stateless tickets");
            assert_eq!(config.max_early_data_size, 0, "{policy}: early data");
        }
    }

    /// A resumed session does not run the certificate check again (g9).
    #[tokio::test]
    async fn a_second_connection_makes_a_full_handshake() {
        let alice = client_cert("alice");
        let policy = ClientCertPolicy::Optional(vec![alice.fingerprint]);
        assert_resumes_nothing(policy, Holds::Cert(&alice)).await;
    }

    #[tokio::test]
    async fn a_second_connection_with_no_certificate_makes_a_full_handshake() {
        assert_resumes_nothing(ClientCertPolicy::NotAsked, Holds::Nothing).await;
    }
}

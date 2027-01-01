//! The front end's one MCP client (g13 step 1). The g9 design owns its rules
//! (`docs/superpowers/specs/2026-12-24-g9-frontend-mcp-design.md`, 5.2).
//!
//! It holds a bearer token, so its first job is to decide which server may
//! receive it. That is a pin and nothing else: the server presents a
//! certificate that is in `endpoint.crt`, byte for byte, and proves that it has
//! that certificate's key. The connection is TLS 1.3 with the endpoint's three
//! hybrid ML-KEM groups (`hades-cli`'s `mcp_tls.rs`), so there is no weaker one
//! to fall back to.
//!
//! No error here holds the token or the key, and the module logs nothing. It knows
//! the MCP tool contract and nothing about the tools.

use std::fmt;
use std::fs::{Metadata, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::Context;
use rustls::client::Resumption;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::aws_lc_rs::{self, kx_group};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::sign::CertifiedKey;
use rustls::{ClientConfig, DigitallySignedStruct, SignatureScheme};
use rustls_pki_types::pem::{self, PemObject};
use rustls_pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use serde::Deserialize;
use serde_json::{Value, json};

/// The largest reply that is read. The endpoint bounds a tool result at 2 MiB.
pub const MAX_REPLY_BYTES: usize = 4 * 1024 * 1024;

/// How long one call may take, from the TCP connect to the last byte of the
/// reply. Opening the session as a whole has the same limit.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(70);

/// Far above any token, and far below what would hurt to read.
const MAX_TOKEN_BYTES: u64 = 8 * 1024;

/// For `endpoint.crt` and `client.crt`. A file holds one certificate, or a few,
/// of about 2 KiB each. This leaves room for many more, and a file that grows
/// without end is not read into memory.
const MAX_CERTS_BYTES: u64 = 64 * 1024;

/// For `client.key`. An RSA key of 8192 bits, far longer than any in use, is
/// about 6.5 KiB of PEM (g9 step 1, s43).
const MAX_KEY_BYTES: u64 = 16 * 1024;

const PROTOCOL_VERSION: &str = "2025-03-26";

/// The code of a failure below the tool contract: TLS, HTTP or a reply that is
/// not one.
pub const TRANSPORT: &str = "TRANSPORT";

/// The code of an envelope that reports a failure and names no code.
const TOOL_ERROR: &str = "TOOL_ERROR";

/// The code of the endpoint's own refusal, which is plain text and no envelope.
/// It has a code of its own because the viewer answers it with 403 (g9 step 2).
pub const REFUSED: &str = "REFUSED";

/// The code of a JSON-RPC error whose text names none (g9 step 2).
pub const RPC_ERROR: &str = "RPC_ERROR";

// ---------------------------------------------------------------------------
// The identity folder
// ---------------------------------------------------------------------------

/// The bearer token. It has no `Debug` and no `Display`, so printing it is a
/// compile error and each use is an explicit [`expose`](Self::expose).
struct Token(String);

impl Token {
    fn expose(&self) -> &str {
        &self.0
    }
}

/// What the front end holds to reach its endpoint. One folder, as the g9
/// design lays it out.
pub struct Identity {
    token: Token,
    /// Every one is a pin.
    endpoint_certs: Vec<CertificateDer<'static>>,
    client: Option<ClientIdentity>,
}

impl fmt::Debug for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Identity").finish_non_exhaustive()
    }
}

/// The client's own certificate and key (g9 step 1, s43). It has no `Debug`, as
/// it holds the key.
pub struct ClientIdentity {
    /// The client's certificate first, then any others in `client.crt`.
    pub chain: Vec<CertificateDer<'static>>,
    pub key: PrivateKeyDer<'static>,
}

/// Read the identity folder `dir`. An error names the file and never what is
/// in it.
pub fn load_identity(dir: &Path) -> anyhow::Result<Identity> {
    let user = effective_user();
    check_folder(dir, user)?;
    let endpoint = dir.join("endpoint.crt");
    Ok(Identity {
        token: read_token(&dir.join("client.token"), user)?,
        endpoint_certs: read_certs(&endpoint, user)?
            .with_context(|| format!("{} is missing", endpoint.display()))?,
        client: client_identity(dir, user)?,
    })
}

/// The client's own certificate and key, if the folder holds them (g9 step 1,
/// s43). With neither file the client presents no certificate, and the endpoint
/// decides whether the token is enough.
///
/// Only a name that does not exist counts as absent. Any other failure stops the
/// start: a client that went on without its certificate would hide the mistake.
///
/// The pair is checked here, where the files can be named, and not at the first
/// handshake. What rustls says about it is left out, as for the PEM reader.
fn client_identity(dir: &Path, user: u32) -> anyhow::Result<Option<ClientIdentity>> {
    let (cert_file, key_file) = (dir.join("client.crt"), dir.join("client.key"));
    let one_alone = |held: &str, absent: &str| {
        anyhow::anyhow!(
            "{} holds {held} and not {absent}. A client certificate needs both files",
            dir.display()
        )
    };
    let (chain, key) = match (
        read_certs(&cert_file, user)?,
        read_client_key(&key_file, user)?,
    ) {
        (Some(chain), Some(key)) => (chain, key),
        (None, None) => return Ok(None),
        (Some(_), None) => return Err(one_alone("client.crt", "client.key")),
        (None, Some(_)) => return Err(one_alone("client.key", "client.crt")),
    };
    let signing_key = provider()
        .key_provider
        .load_private_key(key.clone_key())
        .ok()
        .with_context(|| {
            format!(
                "{} holds no private key that this client can use",
                key_file.display()
            )
        })?;
    anyhow::ensure!(
        CertifiedKey::new(chain.clone(), signing_key)
            .keys_match()
            .is_ok(),
        "{} and {} do not belong together: the first certificate must be the one made for this key",
        cert_file.display(),
        key_file.display()
    );
    Ok(Some(ClientIdentity { chain, key }))
}

pub(crate) fn effective_user() -> u32 {
    // SAFETY: geteuid takes no arguments and cannot fail.
    unsafe { libc::geteuid() }
}

/// Refuse an identity folder that another user owns or can write: whoever
/// writes it can put another `endpoint.crt` there, and so choose the server
/// that receives the token. The g9 design makes the folder mode 0700 (5.3).
///
/// The limit of this check: the folder may be reached through a link, the
/// folders above it are not looked at, and the files are then opened by path.
/// So which folder the path leads to can be changed, by a link or a rename, by
/// anyone who can write any folder on the way to it, the parent of a link's
/// target included.
pub(crate) fn check_folder(dir: &Path, user: u32) -> anyhow::Result<()> {
    let at = dir.display();
    let folder = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(dir)
    {
        Ok(folder) => folder,
        Err(e) if e.kind() == ErrorKind::NotFound => anyhow::bail!("{at} is missing"),
        Err(e) if e.raw_os_error() == Some(libc::ENOTDIR) => {
            anyhow::bail!("{at} is not a folder")
        }
        Err(e) => return Err(e).with_context(|| format!("{at} cannot be read")),
    };
    let meta = folder
        .metadata()
        .with_context(|| format!("{at} cannot be read"))?;
    check_owner(dir, meta.uid(), user)?;
    check_not_writable(dir, &meta, 0o700)
}

/// `owner` is who `path` belongs to, and `user` whom this process runs as.
pub(crate) fn check_owner(path: &Path, owner: u32, user: u32) -> anyhow::Result<()> {
    anyhow::ensure!(
        owner == user || owner == 0,
        "{} belongs to another user (uid {owner}), and the owner it needs is uid {user} or root",
        path.display()
    );
    Ok(())
}

/// Only the owner may write. `needed` is the mode the refusal names.
pub(crate) fn check_not_writable(path: &Path, meta: &Metadata, needed: u32) -> anyhow::Result<()> {
    let mode = meta.permissions().mode() & 0o777;
    anyhow::ensure!(
        mode & 0o022 == 0,
        "{} is writable by other users (mode {mode:04o}), and the mode it needs is {needed:04o}",
        path.display()
    );
    Ok(())
}

/// The mode rule for a secret: no permission at all for group or others.
fn check_private(path: &Path, meta: &Metadata) -> anyhow::Result<()> {
    let mode = meta.permissions().mode() & 0o777;
    anyhow::ensure!(
        mode & 0o077 == 0,
        "{} is readable by other users (mode {mode:04o}), and the mode it needs is 0600",
        path.display()
    );
    Ok(())
}

/// The content of an identity file, if it is a regular file that passes `check`
/// and holds no more than `cap` bytes. `None` is a name that does not exist, and
/// nothing else: a link that leads nowhere is an error.
///
/// The path is looked up once. The type, the owner, the mode and the content
/// all come from that one handle, as for the backend's password files (s34): a
/// check on the path says nothing about the file a later open finds.
pub(crate) fn read_checked(
    path: &Path,
    cap: u64,
    check: impl FnOnce(&Metadata) -> anyhow::Result<()>,
) -> anyhow::Result<Option<Vec<u8>>> {
    let at = path.display();
    let opened = OpenOptions::new()
        .read(true)
        // O_NOFOLLOW: what a link points at can be changed by someone who
        // cannot write this folder. O_NONBLOCK: a pipe opens at once instead
        // of waiting for a writer, and the type check then refuses it.
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path);
    let file = match opened {
        Ok(file) => file,
        // A link, and a socket.
        Err(e) if matches!(e.raw_os_error(), Some(libc::ELOOP | libc::ENXIO)) => {
            anyhow::bail!("{at} is not a regular file")
        }
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("{at} cannot be read")),
    };
    let meta = file
        .metadata()
        .with_context(|| format!("{at} cannot be read"))?;
    anyhow::ensure!(meta.is_file(), "{at} is not a regular file");
    check(&meta)?;
    let mut bytes = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("{at} cannot be read"))?;
    anyhow::ensure!(
        bytes.len() as u64 <= cap,
        "{at} is longer than {cap} bytes, the most that is read"
    );
    Ok(Some(bytes))
}

/// The token in `path`.
///
/// It must belong to `user` or to root, as `endpoint.crt` must, and nobody else
/// may read it. For most processes the mode alone implies the owner: a private
/// file that opens is our own. A process that runs as root opens any file, and
/// there only the owner check stops it from sending a token that another
/// account wrote (the coordinator's ruling on the token file's owner, g13
/// step 1).
fn read_token(path: &Path, user: u32) -> anyhow::Result<Token> {
    let at = path.display();
    let mut bytes = read_checked(path, MAX_TOKEN_BYTES, |meta| {
        check_owner(path, meta.uid(), user)?;
        check_private(path, meta)
    })?
    .with_context(|| format!("{at} is missing"))?;
    // One line break, the one an editor adds.
    if bytes.last() == Some(&b'\n') {
        bytes.pop();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
    }
    anyhow::ensure!(!bytes.is_empty(), "{at} is empty");
    // Anything else cannot be sent as a bearer token. Refused here, where the
    // file can be named, rather than at the first call.
    anyhow::ensure!(
        bytes.iter().all(u8::is_ascii_graphic),
        "{at} does not hold one line of printable ASCII without spaces"
    );
    let token = String::from_utf8(bytes)
        .ok()
        .with_context(|| format!("{at} is not text"))?;
    Ok(Token(token))
}

/// Every certificate in `path`, or `None` if there is no such file. In
/// `endpoint.crt` an old and a new certificate sit together while one is changed.
///
/// Anyone may read the file, because a certificate is public. Only its owner
/// may write it, because it decides which server receives the token, or who the
/// client is.
fn read_certs(path: &Path, user: u32) -> anyhow::Result<Option<Vec<CertificateDer<'static>>>> {
    let at = path.display();
    let Some(bytes) = read_checked(path, MAX_CERTS_BYTES, |meta| {
        check_owner(path, meta.uid(), user)?;
        check_not_writable(path, meta, 0o644)
    })?
    else {
        return Ok(None);
    };
    // The PEM reader's own error is left out: it prints the line it refused,
    // which could be a secret that was put in the wrong file.
    let certs = CertificateDer::pem_slice_iter(&bytes)
        .collect::<Result<Vec<_>, _>>()
        .ok()
        .with_context(|| format!("{at} is not valid PEM"))?;
    anyhow::ensure!(!certs.is_empty(), "{at} holds no certificate");
    Ok(Some(certs))
}

/// The first private key in `path`, or `None` if there is no such file (g9
/// step 1, s43). The mode rule is the token's.
fn read_client_key(path: &Path, user: u32) -> anyhow::Result<Option<PrivateKeyDer<'static>>> {
    let at = path.display();
    let Some(bytes) = read_checked(path, MAX_KEY_BYTES, |meta| {
        check_owner(path, meta.uid(), user)?;
        check_private(path, meta)
    })?
    else {
        return Ok(None);
    };
    match PrivateKeyDer::from_pem_slice(&bytes) {
        Ok(key) => Ok(Some(key)),
        Err(pem::Error::NoItemsFound) => anyhow::bail!("{at} holds no private key"),
        // Its text can hold a line of the key.
        Err(_) => anyhow::bail!("{at} is not valid PEM"),
    }
}

// ---------------------------------------------------------------------------
// The server check
// ---------------------------------------------------------------------------

/// Accepts a server that presents a pinned certificate and proves its key.
///
/// The endpoint's certificate is public, so the bytes alone prove nothing: a
/// server with a copy would pass. The second half is the handshake signature,
/// which this type always hands to the crypto provider and never answers
/// itself. No name, date, flag or system root is read, because the endpoint's
/// certificate is marked as an authority and the standard check refuses it.
#[derive(Debug)]
struct PinnedEndpoint {
    pins: Vec<CertificateDer<'static>>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for PinnedEndpoint {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if self
            .pins
            .iter()
            .any(|pin| pin.as_ref() == end_entity.as_ref())
        {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::General(
                "the certificate the server sent is not one in endpoint.crt".into(),
            ))
        }
    }

    /// Never reached, because only TLS 1.3 is offered. It checks all the same.
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algorithms)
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

/// aws-lc-rs with only the endpoint's hybrid ML-KEM groups, in its order.
fn provider() -> CryptoProvider {
    let mut provider = aws_lc_rs::default_provider();
    provider.kx_groups = vec![
        kx_group::X25519MLKEM768,
        kx_group::SECP256R1MLKEM768,
        kx_group::SECP384R1MLKEM1024,
    ];
    provider
}

fn tls_config(identity: &Identity) -> anyhow::Result<ClientConfig> {
    let provider = provider();
    let verifier = PinnedEndpoint {
        pins: identity.endpoint_certs.clone(),
        algorithms: provider.signature_verification_algorithms,
    };
    let builder = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("the TLS provider does not support TLS 1.3")?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier));
    // rustls sends the certificate only to a server that asks for one, and by
    // then this server has proved the pinned key.
    let mut config = match &identity.client {
        None => builder.with_no_client_auth(),
        Some(client) => builder
            .with_client_auth_cert(client.chain.clone(), client.key.clone_key())
            .context("client.crt and client.key do not form a usable pair")?,
    };
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    // A resumed session skips the certificate and its signature. Without
    // resumption every connection passes both halves of the pin.
    config.resumption = Resumption::disabled();
    Ok(config)
}

// ---------------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------------

/// Why a call gave no data: a stable code and one text.
#[derive(Debug)]
pub struct ToolError {
    pub code: String,
    pub message: String,
}

/// The request and the opening of the session have the same limit, and either
/// can end first. A person reads one sentence for both.
const NO_ANSWER_IN_TIME: &str = "The endpoint did not answer in time.";

impl ToolError {
    fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }

    fn transport(message: impl Into<String>) -> Self {
        Self::new(TRANSPORT, message)
    }

    /// A reqwest error prints its URL and its causes, and never a header. The
    /// URL is left out: it says nothing the caller does not know, and a query
    /// in it could.
    fn http(error: reqwest::Error) -> Self {
        if error.is_timeout() {
            return Self::transport(NO_ANSWER_IN_TIME);
        }
        Self::transport(format!("{:#}", anyhow::Error::new(error.without_url())))
    }

    /// A JSON-RPC error. The endpoint puts its own code in front of the text
    /// (`MCP_RESPONSE_TOO_LARGE: ...`). The number beside it is JSON-RPC's.
    fn rpc(error: &Value) -> Self {
        let text = error["message"].as_str().unwrap_or("an error with no text");
        let is_code = |code: &str| {
            code.starts_with(|c: char| c.is_ascii_uppercase())
                && code
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        };
        match text.split_once(": ") {
            Some((code, rest)) if is_code(code) => Self::new(code, rest),
            _ => Self::new(RPC_ERROR, text),
        }
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ToolError {}

/// The daemon's response envelope, which a tool result holds as text.
#[derive(Deserialize)]
struct Envelope {
    success: bool,
    #[serde(default)]
    data: Value,
    error: Option<String>,
    error_code: Option<String>,
}

/// An open session with the endpoint. It has no `Debug`, as it holds the token.
pub struct McpClient {
    http: reqwest::Client,
    endpoint: reqwest::Url,
    token: Token,
    database: String,
    next_id: AtomicU64,
}

impl McpClient {
    /// Opens the session and calls `orient` once to learn the caller's database.
    /// `endpoint` is the full address, its path included.
    pub async fn connect(endpoint: &str, identity: Identity) -> anyhow::Result<Self> {
        Self::connect_within(endpoint, identity, CALL_TIMEOUT).await
    }

    /// [`connect`](Self::connect) with `limit` in place of [`CALL_TIMEOUT`], so
    /// that a test need not wait for it.
    async fn connect_within(
        endpoint: &str,
        identity: Identity,
        limit: Duration,
    ) -> anyhow::Result<Self> {
        let endpoint = endpoint_url(endpoint)?;
        // The rustls configuration is the whole of the TLS setup. reqwest also
        // has native-tls compiled in, and does not turn to it: a configuration
        // it cannot use makes `build` fail.
        let http = reqwest::Client::builder()
            .use_preconfigured_tls(tls_config(&identity)?)
            .https_only(true)
            // The token goes to the pinned endpoint and to no address that a
            // reply or the environment names.
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(limit)
            .build()
            .context("the HTTPS client cannot be built")?;
        let mut client = Self {
            http,
            endpoint,
            token: identity.token,
            database: String::new(),
            next_id: AtomicU64::new(1),
        };
        client.database = tokio::time::timeout(limit, client.open_session())
            .await
            .map_err(|_| ToolError::transport(NO_ANSWER_IN_TIME))??;
        Ok(client)
    }

    /// The database every call names.
    pub fn database(&self) -> &str {
        &self.database
    }

    /// One tool call. Adds `db`. Returns the envelope's `data`.
    pub async fn call(&self, tool: &'static str, mut arguments: Value) -> Result<Value, ToolError> {
        let Some(named) = arguments.as_object_mut() else {
            return Err(ToolError::new(
                TOOL_ERROR,
                format!("the arguments of {tool} are not an object"),
            ));
        };
        named.insert("db".into(), json!(self.database));
        self.call_tool(tool, arguments).await
    }

    /// `initialize`, `notifications/initialized` and `orient`. Returns the
    /// database `orient` names.
    async fn open_session(&self) -> Result<String, ToolError> {
        self.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "hades-viewer", "version": env!("CARGO_PKG_VERSION")},
            }),
        )
        .await?;
        self.post(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .await?;
        let overview = self.call_tool("orient", json!({})).await?;
        match overview["database"].as_str() {
            Some(name) if !name.is_empty() => Ok(name.to_string()),
            _ => Err(ToolError::transport("orient named no database")),
        }
    }

    async fn call_tool(&self, tool: &str, arguments: Value) -> Result<Value, ToolError> {
        let params = json!({"name": tool, "arguments": arguments});
        tool_data(&self.request("tools/call", params).await?)
    }

    /// One JSON-RPC request. Returns its `result`.
    async fn request(&self, method: &str, params: Value) -> Result<Value, ToolError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let response = self
            .post(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await?;
        let mut message = find_message(&read_reply(response).await?, id)
            .ok_or_else(|| ToolError::transport(format!("the reply does not answer {method}")))?;
        if let Some(error) = message.get("error") {
            return Err(ToolError::rpc(error));
        }
        let result = message["result"].take();
        if !result.is_object() {
            return Err(ToolError::transport(format!("{method} gave no result")));
        }
        Ok(result)
    }

    async fn post(&self, body: &Value) -> Result<reqwest::Response, ToolError> {
        let response = self
            .http
            .post(self.endpoint.clone())
            .bearer_auth(self.token.expose())
            .header("accept", "application/json, text/event-stream")
            .header("mcp-protocol-version", PROTOCOL_VERSION)
            .json(body)
            .send()
            .await
            .map_err(ToolError::http)?;
        // Redirects are not followed, so a 3xx arrives here too.
        if !response.status().is_success() {
            return Err(ToolError::transport(format!(
                "the endpoint answered HTTP {}",
                response.status()
            )));
        }
        Ok(response)
    }
}

/// Check the endpoint's address before anything connects. The refusals do not
/// repeat it, because a credential can be pasted into it.
fn endpoint_url(endpoint: &str) -> anyhow::Result<reqwest::Url> {
    anyhow::ensure!(
        endpoint.starts_with("https://"),
        "the MCP endpoint must start with https://"
    );
    let url = reqwest::Url::parse(endpoint).context("the MCP endpoint is not a valid URL")?;
    // reqwest would send these as a second `Authorization` header.
    anyhow::ensure!(
        url.username().is_empty() && url.password().is_none(),
        "the MCP endpoint must not hold a user name or a password"
    );
    Ok(url)
}

/// The body, read in pieces so that no more than [`MAX_REPLY_BYTES`] is ever
/// collected.
async fn read_reply(mut response: reqwest::Response) -> Result<Vec<u8>, ToolError> {
    let mut bytes = Vec::new();
    while let Some(piece) = response.chunk().await.map_err(ToolError::http)? {
        if bytes.len() + piece.len() > MAX_REPLY_BYTES {
            return Err(ToolError::transport(format!(
                "the reply is longer than {MAX_REPLY_BYTES} bytes"
            )));
        }
        bytes.extend_from_slice(&piece);
    }
    Ok(bytes)
}

/// The JSON-RPC message that answers request `id`, from a JSON body or an event
/// stream.
fn find_message(body: &[u8], id: u64) -> Option<Value> {
    let answers = |message: &Value| message["id"] == id;
    if let Ok(message) = serde_json::from_slice::<Value>(body) {
        return Some(message).filter(answers);
    }
    // An event's data is its `data:` lines joined by line breaks, and an empty
    // line ends the event. The last event may lack that line.
    let mut data = String::new();
    for line in std::str::from_utf8(body).ok()?.lines().chain([""]) {
        if let Some(part) = line.strip_prefix("data:") {
            data.push_str(part);
            data.push('\n');
        } else if line.is_empty() {
            let message = serde_json::from_str::<Value>(&data).ok().filter(answers);
            if message.is_some() {
                return message;
            }
            data.clear();
        }
    }
    None
}

/// The `data` of the envelope in a tool result, or the refusal it holds.
fn tool_data(result: &Value) -> Result<Value, ToolError> {
    let refused = result["isError"] == true;
    let text = result["content"][0]["text"].as_str().unwrap_or_default();
    match serde_json::from_str::<Envelope>(text) {
        Ok(envelope) if envelope.success && !refused => Ok(envelope.data),
        Ok(envelope) => Err(ToolError::new(
            envelope.error_code.as_deref().unwrap_or(TOOL_ERROR),
            envelope.error.as_deref().unwrap_or(text),
        )),
        // The endpoint's own refusals are plain text, for example for a
        // database that the client does not hold (s34).
        Err(_) if refused => Err(ToolError::new(REFUSED, text)),
        Err(_) => Err(ToolError::transport("the tool result is not an envelope")),
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::{Debug, Display};
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::Instant;

    use http_body_util::{BodyExt, Full};
    use hyper::body::{Bytes, Incoming};
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
    use rustls::sign::SingleCertAndKey;
    use rustls::{DistinguishedName, HandshakeKind, ServerConfig};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;

    use super::*;

    const TOKEN: &str = "fake-token-for-tests";

    // --- the identity folder ---

    fn set_mode(path: &Path, mode: u32) {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// An identity folder with the fake token and these certificates as pins.
    fn identity_dir(pins: &[&rcgen::Certificate]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let token = dir.path().join("client.token");
        std::fs::write(&token, format!("{TOKEN}\n")).unwrap();
        set_mode(&token, 0o600);
        let pems: String = pins.iter().map(|pin| pin.pem()).collect();
        let endpoint = dir.path().join("endpoint.crt");
        std::fs::write(&endpoint, pems).unwrap();
        // Set, not left to the umask: the client looks at both.
        set_mode(&endpoint, 0o644);
        set_mode(dir.path(), 0o700);
        dir
    }

    fn make_pipe(path: &Path) {
        let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: `name` is a NUL-terminated path in the test's own folder.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    }

    fn identity(pins: &[&rcgen::Certificate]) -> Identity {
        load_identity(identity_dir(pins).path()).unwrap()
    }

    /// Everything an error can print. Every error of these tests passes through
    /// here, so each of them is checked for the token.
    fn shown(error: &(impl Display + Debug)) -> String {
        let text = format!("{error} | {error:#} | {error:?}");
        assert!(!text.contains(TOKEN), "an error shows the token: {text}");
        text
    }

    /// The refusal of this folder, checked for its token and for its key.
    fn load_err(dir: &Path) -> String {
        let text = shown(&load_identity(dir).expect_err("this identity folder must be refused"));
        let key = dir.join("client.key");
        // A pipe has no content to look for, and reading it would hang.
        if key.is_file() {
            assert_shows_no_line_of(&text, &std::fs::read(&key).unwrap_or_default());
        }
        text
    }

    /// No line of `secret` is in `text`, neither as text nor as the list of
    /// numbers that `Debug` prints for bytes (g9 step 1, s43).
    fn assert_shows_no_line_of(text: &str, secret: &[u8]) {
        for line in secret.split(|byte| *byte == b'\n') {
            if line.len() < 8 {
                continue;
            }
            let numbers = format!("{line:?}");
            let numbers = numbers.trim_matches(['[', ']']);
            assert!(
                !text.contains(&*String::from_utf8_lossy(line)) && !text.contains(numbers),
                "an error shows a line of the key file"
            );
        }
    }

    /// The refusal of a folder that may hold a pipe. The load is on a thread of
    /// its own: an open that waits for a writer would hang the whole test run
    /// instead of failing.
    fn load_err_at_once(dir: &Path) -> String {
        let (done, result) = std::sync::mpsc::channel();
        let path = dir.to_path_buf();
        std::thread::spawn(move || {
            let _ = done.send(load_identity(&path).err().map(|e| shown(&e)));
        });
        result
            .recv_timeout(Duration::from_secs(10))
            .expect("the read waits on the pipe")
            .expect("a pipe must be refused")
    }

    /// Put `chain` and `key` into the identity folder `dir`, with the modes the
    /// documentation asks for.
    fn add_client(dir: &Path, chain: &[&rcgen::Certificate], key: &rcgen::KeyPair) {
        let pems: String = chain.iter().map(|cert| cert.pem()).collect();
        for (name, content) in [("client.crt", pems), ("client.key", key.serialize_pem())] {
            let file = dir.join(name);
            std::fs::write(&file, content).unwrap();
            set_mode(&file, 0o600);
        }
    }

    /// A good identity folder with a client certificate of its own.
    fn client_dir() -> tempfile::TempDir {
        let dir = identity_dir(&[&made().cert]);
        let client = made();
        add_client(dir.path(), &[&client.cert], &client.key);
        dir
    }

    const CLIENT_FILES: [&str; 2] = ["client.crt", "client.key"];

    // --- the listener ---

    struct Made {
        cert: rcgen::Certificate,
        key: rcgen::KeyPair,
    }

    impl Made {
        fn key_der(&self) -> PrivateKeyDer<'static> {
            PrivateKeyDer::try_from(self.key.serialize_der()).unwrap()
        }
    }

    /// A self-signed certificate with the CA mark, as the documented command
    /// for the endpoint makes it.
    fn made() -> Made {
        made_with(|_| {})
    }

    fn made_with(change: impl FnOnce(&mut rcgen::CertificateParams)) -> Made {
        let mut params = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()]).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        change(&mut params);
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = params.self_signed(&key).unwrap();
        Made { cert, key }
    }

    const TLS13: &[&rustls::SupportedProtocolVersion] = &[&rustls::version::TLS13];

    fn tls13_server(pair: &Made) -> ServerConfig {
        server(pair, aws_lc_rs::default_provider(), TLS13)
    }

    fn server(
        pair: &Made,
        provider: CryptoProvider,
        versions: &[&'static rustls::SupportedProtocolVersion],
    ) -> ServerConfig {
        ServerConfig::builder_with_provider(Arc::new(provider))
            .with_protocol_versions(versions)
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![pair.cert.der().clone()], pair.key_der())
            .unwrap()
    }

    /// Accepts any client certificate whose key the client proves. The real
    /// endpoint's list of certificates is in another crate, and the listener
    /// itself records which one came (g9 step 1, s43).
    #[derive(Debug)]
    struct AnyClient {
        required: bool,
        algorithms: WebPkiSupportedAlgorithms,
    }

    impl ClientCertVerifier for AnyClient {
        fn client_auth_mandatory(&self) -> bool {
            self.required
        }

        fn root_hint_subjects(&self) -> &[DistinguishedName] {
            &[]
        }

        fn verify_client_cert(
            &self,
            _end_entity: &CertificateDer<'_>,
            _intermediates: &[CertificateDer<'_>],
            _now: UnixTime,
        ) -> Result<ClientCertVerified, rustls::Error> {
            Ok(ClientCertVerified::assertion())
        }

        fn verify_tls12_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, rustls::Error> {
            rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algorithms)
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

    /// A server that asks for a client certificate, and refuses a client that
    /// has none if `required`.
    fn asking_server(pair: &Made, required: bool) -> ServerConfig {
        let provider = aws_lc_rs::default_provider();
        let verifier = AnyClient {
            required,
            algorithms: provider.signature_verification_algorithms,
        };
        ServerConfig::builder_with_provider(Arc::new(provider))
            .with_protocol_versions(TLS13)
            .unwrap()
            .with_client_cert_verifier(Arc::new(verifier))
            .with_single_cert(vec![pair.cert.der().clone()], pair.key_der())
            .unwrap()
    }

    /// One HTTP request as the listener received it.
    struct Seen {
        path: String,
        authorization: String,
        accept: String,
        protocol: String,
        body: Value,
    }

    impl Seen {
        fn tool(&self) -> Option<&str> {
            self.body["params"]["name"].as_str()
        }
    }

    enum Reply {
        Http {
            status: u16,
            headers: Vec<(&'static str, &'static str)>,
            body: String,
        },
        /// The request is read and never answered.
        Never,
        /// The request is read and the connection is closed.
        Gone,
    }

    fn reply(status: u16, body: String) -> Reply {
        Reply::Http {
            status,
            headers: Vec::new(),
            body,
        }
    }

    fn rpc_result(message: &Value, result: Value) -> Reply {
        let reply_to = json!({"jsonrpc": "2.0", "id": message["id"], "result": result});
        reply(200, reply_to.to_string())
    }

    fn tool_result(message: &Value, is_error: bool, text: &str) -> Reply {
        rpc_result(
            message,
            json!({"content": [{"type": "text", "text": text}], "isError": is_error}),
        )
    }

    fn envelope(message: &Value, data: Value) -> Reply {
        let text = json!({"request_id": null, "success": true, "data": data,
            "error": null, "error_code": null});
        tool_result(message, false, &text.to_string())
    }

    /// The contract file of `orient`, which hades-core checks against the
    /// handler. `connect` makes that call, so it is read here and not in
    /// `calls` (g9 step 2).
    const ORIENT: &str = include_str!("../../hades-core/testdata/viewer/replies/orient.json");

    /// What a healthy endpoint answers.
    fn healthy(message: &Value) -> Reply {
        match message["method"].as_str() {
            Some("initialize") => rpc_result(message, json!({"protocolVersion": "2025-03-26"})),
            Some("notifications/initialized") => reply(202, String::new()),
            _ if message["params"]["name"] == "orient" => {
                envelope(message, serde_json::from_str(ORIENT).unwrap())
            }
            _ => envelope(message, json!({"rows": []})),
        }
    }

    /// [`healthy`], with `answer` for each `home_list` call.
    fn home_list_answers(message: &Value, answer: impl FnOnce(&Value) -> Reply) -> Reply {
        if message["params"]["name"] == "home_list" {
            answer(message)
        } else {
            healthy(message)
        }
    }

    struct Listener {
        url: String,
        seen: Arc<Mutex<Vec<Seen>>>,
        /// How each handshake ended, from the listener's side.
        handshakes: mpsc::UnboundedReceiver<Result<HandshakeKind, String>>,
        /// The certificates each client presented, one entry for each finished
        /// handshake. An empty entry is a client that presented none.
        presented: Arc<Mutex<Vec<Vec<CertificateDer<'static>>>>>,
    }

    impl Listener {
        /// The error the next handshake ended with. The listener reads a
        /// request only after a finished handshake on the same connection, so
        /// after this error no request can follow on it.
        async fn failed_handshake(&mut self) -> String {
            let ended = tokio::time::timeout(Duration::from_secs(10), self.handshakes.recv())
                .await
                .expect("the listener saw no handshake")
                .unwrap();
            let error = ended.expect_err("the handshake must fail on the listener too");
            assert!(self.seen.lock().unwrap().is_empty(), "a request arrived");
            error
        }

        fn calls_of(&self, tool: &str) -> usize {
            let seen = self.seen.lock().unwrap();
            seen.iter().filter(|seen| seen.tool() == Some(tool)).count()
        }
    }

    async fn serve(config: ServerConfig, answers: fn(&Value) -> Reply) -> Listener {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}/mcp", tcp.local_addr().unwrap());
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (ended, handshakes) = mpsc::unbounded_channel();
        let record = seen.clone();
        let presented = Arc::new(Mutex::new(Vec::new()));
        let clients = presented.clone();
        tokio::spawn(async move {
            loop {
                let (stream, _) = tcp.accept().await.unwrap();
                let (acceptor, record, ended) = (acceptor.clone(), record.clone(), ended.clone());
                let clients = clients.clone();
                tokio::spawn(async move {
                    let stream = match acceptor.accept(stream).await {
                        Ok(stream) => stream,
                        Err(e) => {
                            let _ = ended.send(Err(e.to_string()));
                            return;
                        }
                    };
                    let tls = stream.get_ref().1;
                    let chain = tls.peer_certificates().unwrap_or_default().to_vec();
                    clients.lock().unwrap().push(chain);
                    let _ = ended.send(Ok(tls.handshake_kind().unwrap()));
                    let service = service_fn(|request| respond(request, record.clone(), answers));
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await;
                });
            }
        });
        Listener {
            url,
            seen,
            handshakes,
            presented,
        }
    }

    async fn respond(
        request: hyper::Request<Incoming>,
        record: Arc<Mutex<Vec<Seen>>>,
        answers: fn(&Value) -> Reply,
    ) -> std::io::Result<hyper::Response<Full<Bytes>>> {
        let header = |name: &str| {
            let value = request.headers().get(name);
            value.map_or(String::new(), |value| value.to_str().unwrap().to_string())
        };
        let mut seen = Seen {
            path: request.uri().to_string(),
            authorization: header("authorization"),
            accept: header("accept"),
            protocol: header("mcp-protocol-version"),
            body: Value::Null,
        };
        let body = request.into_body().collect().await.unwrap().to_bytes();
        seen.body = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let answer = answers(&seen.body);
        record.lock().unwrap().push(seen);
        match answer {
            Reply::Never => std::future::pending().await,
            Reply::Gone => Err(ErrorKind::ConnectionAborted.into()),
            Reply::Http {
                status,
                headers,
                body,
            } => {
                let mut response = hyper::Response::builder().status(status);
                for (name, value) in headers {
                    response = response.header(name, value);
                }
                Ok(response.body(Full::new(Bytes::from(body))).unwrap())
            }
        }
    }

    /// A listener with its own certificate, and a client that pins it.
    async fn connected(answers: fn(&Value) -> Reply) -> (Listener, McpClient) {
        let pair = made();
        let listener = serve(tls13_server(&pair), answers).await;
        let client = McpClient::connect(&listener.url, identity(&[&pair.cert]))
            .await
            .unwrap();
        (listener, client)
    }

    async fn connect_err(url: &str, identity: Identity) -> String {
        let refused = McpClient::connect(url, identity).await.err();
        shown(&refused.expect("the client must refuse this endpoint"))
    }

    async fn call_err(client: &McpClient) -> ToolError {
        let refused = client.call("home_list", json!({})).await.err();
        let error = refused.expect("the call must fail");
        shown(&error);
        error
    }

    // --- the identity folder: tests ---

    #[test]
    fn a_token_file_others_can_read_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        let token = dir.path().join("client.token");
        for mode in [0o640, 0o604] {
            set_mode(&token, mode);
            let expected = format!(
                "{} is readable by other users (mode {mode:04o}), and the mode it needs is 0600",
                token.display()
            );
            assert!(load_err(dir.path()).contains(&expected));
        }
        set_mode(&token, 0o600);
        let identity = load_identity(dir.path()).unwrap();
        assert_eq!(identity.token.expose(), TOKEN, "one line break is dropped");
    }

    #[test]
    fn a_token_file_that_is_a_link_or_empty_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        let token = dir.path().join("client.token");

        for empty in ["", "\n", "\r\n"] {
            std::fs::write(&token, empty).unwrap();
            assert!(load_err(dir.path()).contains("is empty"));
        }

        // The file behind the link is a good token file, so only the link is wrong.
        let real = dir.path().join("elsewhere");
        std::fs::write(&real, TOKEN).unwrap();
        set_mode(&real, 0o600);
        std::fs::remove_file(&token).unwrap();
        symlink(&real, &token).unwrap();
        assert!(load_err(dir.path()).contains("is not a regular file"));

        // A pipe with no writer: the open must not wait for one.
        std::fs::remove_file(&token).unwrap();
        make_pipe(&token);
        assert!(load_err_at_once(dir.path()).contains("is not a regular file"));

        std::fs::remove_file(&token).unwrap();
        assert!(load_err(dir.path()).contains("is missing"));
    }

    #[tokio::test]
    async fn the_token_is_in_no_debug_output_and_no_error() {
        let pair = made();
        let dir = identity_dir(&[&pair.cert]);
        let shown_identity = format!("{:?}", load_identity(dir.path()).unwrap());
        assert_eq!(shown_identity, "Identity { .. }");

        // A token that cannot be sent as a header, and one that is too long.
        let token = dir.path().join("client.token");
        for bad in [
            format!("{TOKEN}\n{TOKEN}\n"),
            format!("{TOKEN}\u{e9}"),
            TOKEN.repeat(1000),
        ] {
            std::fs::write(&token, bad).unwrap();
            load_err(dir.path());
        }

        // The endpoint refuses the token.
        let listener = serve(tls13_server(&pair), |_| reply(401, "no".into())).await;
        let error = connect_err(&listener.url, identity(&[&pair.cert])).await;
        assert!(error.contains("TRANSPORT") && error.contains("401"));

        // The token pasted into the address, where a URL has a user and a password.
        for credential in [TOKEN.to_string(), format!("reader:{TOKEN}")] {
            let url = listener
                .url
                .replace("https://", &format!("https://{credential}@"));
            let error = connect_err(&url, identity(&[&pair.cert])).await;
            assert!(error.contains("user name or a password"), "{error}");
        }
        assert_eq!(listener.seen.lock().unwrap().len(), 1, "only the 401 call");
    }

    #[test]
    fn an_endpoint_file_with_no_certificate_is_refused() {
        let dir = identity_dir(&[]);
        assert!(load_err(dir.path()).contains("holds no certificate"));
        let file: PathBuf = dir.path().join("endpoint.crt");
        std::fs::remove_file(&file).unwrap();
        assert!(load_err(dir.path()).contains(&file.display().to_string()));
    }

    #[test]
    fn an_endpoint_file_that_is_a_link_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        let endpoint = dir.path().join("endpoint.crt");
        // The file behind the link is good, so only the link is wrong.
        let real = dir.path().join("elsewhere");
        std::fs::rename(&endpoint, &real).unwrap();
        symlink(&real, &endpoint).unwrap();
        let expected = format!("{} is not a regular file", endpoint.display());
        assert!(load_err(dir.path()).contains(&expected));
    }

    #[test]
    fn an_endpoint_file_that_is_a_pipe_is_refused_at_once() {
        let dir = identity_dir(&[&made().cert]);
        let endpoint = dir.path().join("endpoint.crt");
        std::fs::remove_file(&endpoint).unwrap();
        make_pipe(&endpoint);
        let error = load_err_at_once(dir.path());
        assert!(error.contains("is not a regular file"), "{error}");
    }

    #[test]
    fn an_endpoint_file_others_can_write_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        let endpoint = dir.path().join("endpoint.crt");
        for mode in [0o664, 0o646] {
            set_mode(&endpoint, mode);
            let expected = format!(
                "{} is writable by other users (mode {mode:04o}), and the mode it needs is 0644",
                endpoint.display()
            );
            let error = load_err(dir.path());
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn an_endpoint_file_over_the_cap_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        let endpoint = dir.path().join("endpoint.crt");
        // A good certificate, and then line breaks that PEM ignores.
        let mut content = std::fs::read(&endpoint).unwrap();
        content.resize(64 * 1024, b'\n');
        std::fs::write(&endpoint, &content).unwrap();
        assert_eq!(load_identity(dir.path()).unwrap().endpoint_certs.len(), 1);
        content.push(b'\n');
        std::fs::write(&endpoint, &content).unwrap();
        let error = load_err(dir.path());
        assert!(error.contains("is longer than 65536 bytes"), "{error}");
    }

    #[test]
    fn a_broken_endpoint_file_is_refused_without_its_content() {
        let dir = identity_dir(&[]);
        let endpoint = dir.path().join("endpoint.crt");
        std::fs::write(&endpoint, "-----BEGIN pasted\n").unwrap();
        let error = load_err(dir.path());
        assert!(error.contains("is not valid PEM"), "{error}");
        // The PEM reader's own error prints the line as a list of bytes.
        assert!(!error.contains("[45, 45"), "{error}");
    }

    #[test]
    fn an_identity_folder_others_can_write_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        // Neither file can load, so the folder is what is refused first.
        std::fs::remove_file(dir.path().join("client.token")).unwrap();
        for mode in [0o770, 0o707] {
            set_mode(dir.path(), mode);
            let expected = format!(
                "{} is writable by other users (mode {mode:04o}), and the mode it needs is 0700",
                dir.path().display()
            );
            let error = load_err(dir.path());
            assert!(error.contains(&expected), "{error}");
        }
        set_mode(dir.path(), 0o700);
        assert!(load_err(dir.path()).contains("client.token is missing"));

        let file = dir.path().join("endpoint.crt");
        assert!(load_err(&file).contains("is not a folder"));
        assert!(load_err(&dir.path().join("absent")).contains("absent is missing"));
    }

    #[test]
    fn a_file_or_folder_of_another_user_is_refused() {
        let at = Path::new("endpoint.crt");
        check_owner(at, 1000, 1000).unwrap();
        check_owner(at, 0, 1000).unwrap();
        for (owner, user) in [(1001, 1000), (1000, 0)] {
            let error = shown(&check_owner(at, owner, user).unwrap_err());
            let expected = format!(
                "endpoint.crt belongs to another user (uid {owner}), \
                 and the owner it needs is uid {user} or root"
            );
            assert!(error.contains(&expected), "{error}");
        }

        // The file and the folder both pass through that check: they belong to
        // this test's user, and are read here as if for another one. As root
        // there is no such pair, because root as owner is accepted.
        let user = effective_user();
        if user == 0 {
            return;
        }
        let dir = client_dir();
        for refused in [
            read_certs(&dir.path().join("endpoint.crt"), user + 1).err(),
            check_folder(dir.path(), user + 1).err(),
            // The client's own two (g9 step 1, s43). The certificate is read
            // first, so the key has a line of its own.
            client_identity(dir.path(), user + 1).err(),
            read_client_key(&dir.path().join("client.key"), user + 1).err(),
        ] {
            assert!(shown(&refused.unwrap()).contains("belongs to another user"));
        }
    }

    #[test]
    fn a_token_file_of_another_user_is_refused_before_it_is_read() {
        // As in the test above: this user's file, read as if for another one.
        let user = effective_user();
        if user == 0 {
            return;
        }
        let dir = identity_dir(&[&made().cert]);
        let token = dir.path().join("client.token");
        assert!(read_token(&token, user).is_ok());
        // An empty file is refused for its content once it is read, so a
        // refusal for its owner came first.
        std::fs::write(&token, "").unwrap();
        let error = shown(&read_token(&token, user).err().unwrap());
        assert!(error.contains("is empty"), "{error}");
        let error = shown(&read_token(&token, user + 1).err().unwrap());
        let expected = format!(
            "{} belongs to another user (uid {user}), and the owner it needs is uid {} or root",
            token.display(),
            user + 1
        );
        assert!(error.contains(&expected), "{error}");
    }

    #[tokio::test]
    async fn a_public_endpoint_file_in_a_private_folder_connects() {
        let pair = made();
        let dir = identity_dir(&[&pair.cert]);
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&dir.path().join("endpoint.crt")), 0o644);
        assert_eq!(mode(dir.path()), 0o700);
        // The folder may be reached through a link.
        let beside = tempfile::tempdir().unwrap();
        let link = beside.path().join("identity");
        symlink(dir.path(), &link).unwrap();
        for folder in [dir.path(), &link] {
            let listener = serve(tls13_server(&pair), healthy).await;
            let identity = load_identity(folder).unwrap();
            McpClient::connect(&listener.url, identity).await.unwrap();
        }
    }

    // --- the client's own certificate: tests (g9 step 1, s43) ---

    #[tokio::test]
    async fn the_client_presents_the_certificate_in_its_folder() {
        let (pair, client, second) = (made(), made(), made());
        let dir = identity_dir(&[&pair.cert]);
        // Every certificate in the file is sent, in the order of the file.
        add_client(dir.path(), &[&client.cert, &second.cert], &client.key);
        let listener = serve(asking_server(&pair, true), healthy).await;
        let identity = load_identity(dir.path()).unwrap();
        let mcp = McpClient::connect(&listener.url, identity).await.unwrap();
        mcp.call("home_list", json!({})).await.unwrap();
        let presented = listener.presented.lock().unwrap();
        assert!(!presented.is_empty());
        let chain = [client.cert.der().clone(), second.cert.der().clone()];
        assert!(presented.iter().all(|seen| *seen == chain));
    }

    /// An endpoint whose map holds the one file that it was sent, chosen and not
    /// yet kept.
    fn one_file_answers(message: &Value) -> Reply {
        static SENT: Mutex<Value> = Mutex::new(Value::Null);
        let asked = &message["params"]["arguments"];
        let mut sent = SENT.lock().unwrap();
        let data = match message["params"]["name"].as_str() {
            Some("home_apply") => {
                *sent = asked["ops"][0].clone();
                json!({"revision": 1,
                    "applied": {"add": 1, "move": 0, "change": 0, "gone": 0, "back": 0}})
            }
            Some("home_list") => {
                let mut rows = Vec::new();
                if sent.is_object() {
                    let mut row = sent["node"].clone();
                    for (field, value) in [
                        ("_key", sent["key"].clone()),
                        ("parent", sent["parent"].clone()),
                        ("name", sent["name"].clone()),
                        ("present", json!(true)),
                        ("upload", json!("wanted")),
                    ] {
                        row[field] = value;
                    }
                    rows.push(row);
                }
                json!({"revision": rows.len(), "rows": rows, "next": null,
                    "limits": {"batch_ops": 500, "max_file": 1000}})
            }
            Some("home_choose") => json!({"choices": [], "more": false}),
            Some("home_put") => json!({"held": true, "received": 1, "part_bytes": 1000}),
            _ => return healthy(message),
        };
        envelope(message, data)
    }

    /// The mapper reaches the endpoint through this client, so it presents the
    /// certificate too (g9 step 2), and so do `choose` and `upload` (g13 step 2).
    /// Whole runs, from the command line on, against a listener that lets no
    /// client in without one.
    #[tokio::test]
    async fn the_mapper_presents_the_certificate_in_its_identity_folder() {
        use clap::Parser;
        let (pair, client) = (made(), made());
        let dir = identity_dir(&[&pair.cert]);
        let home = tempfile::tempdir().unwrap();
        std::fs::write(home.path().join("note.txt"), "x").unwrap();
        let listener = serve(asking_server(&pair, true), one_file_answers).await;
        let run = async |task: &[&str]| {
            let mut args = vec![
                "hades-viewer".as_ref(),
                "map".as_ref(),
                "--mcp-endpoint".as_ref(),
                listener.url.as_ref(),
                "--identity-dir".as_ref(),
                dir.path().as_os_str(),
            ];
            args.extend(task.iter().map(std::ffi::OsStr::new));
            let crate::Command::Map(args) = crate::Cli::try_parse_from(args).unwrap().command
            else {
                panic!("not the mapper");
            };
            crate::map::command(args, Some(home.path().as_os_str())).await
        };

        // The calls that only this run makes.
        let runs: [(&[&str], &str); 3] = [
            (&["--dry-run"], "home_list"),
            (&["choose"], "home_choose"),
            (&["upload"], "home_put"),
        ];
        for (task, _) in runs {
            shown(&run(task).await.expect_err("a folder with no certificate"));
        }
        assert!(listener.presented.lock().unwrap().is_empty());
        add_client(dir.path(), &[&client.cert], &client.key);
        for (task, call) in runs {
            assert_eq!(listener.calls_of(call), 0, "{task:?}");
            run(task).await.unwrap();
            assert!(listener.calls_of(call) > 0, "{task:?}");
        }
        let presented = listener.presented.lock().unwrap();
        assert!(!presented.is_empty());
        assert!(
            presented
                .iter()
                .all(|seen| *seen == [client.cert.der().clone()])
        );
    }

    #[tokio::test]
    async fn a_folder_with_no_certificate_presents_none() {
        let pair = made();
        let listener = serve(asking_server(&pair, false), healthy).await;
        let mcp = McpClient::connect(&listener.url, identity(&[&pair.cert]))
            .await
            .unwrap();
        mcp.call("home_list", json!({})).await.unwrap();
        let presented = listener.presented.lock().unwrap();
        assert!(!presented.is_empty());
        assert!(presented.iter().all(|seen| seen.is_empty()));
    }

    #[tokio::test]
    async fn a_listener_that_requires_a_certificate_refuses_a_folder_without_one() {
        let pair = made();
        let mut listener = serve(asking_server(&pair, true), healthy).await;
        connect_err(&listener.url, identity(&[&pair.cert])).await;
        // This also asserts that no request arrived.
        let ended = listener.failed_handshake().await;
        assert!(ended.contains("peer sent no certificates"), "{ended}");
    }

    #[test]
    fn one_certificate_file_without_the_other_stops_the_start() {
        for (held, absent) in [("client.crt", "client.key"), ("client.key", "client.crt")] {
            let dir = client_dir();
            std::fs::remove_file(dir.path().join(absent)).unwrap();
            let expected = format!(
                "{} holds {held} and not {absent}. A client certificate needs both files",
                dir.path().display()
            );
            let error = load_err(dir.path());
            assert!(error.contains(&expected), "{error}");
        }
    }

    /// Only a name that does not exist counts as "no certificate". A client
    /// that took a broken file for an absent one would connect without its
    /// certificate and tell nobody.
    #[test]
    fn a_client_file_that_cannot_be_opened_is_never_taken_as_absent() {
        // Dangling links: one of them, with the other name absent, and both.
        for dangling in [&CLIENT_FILES[..1], &CLIENT_FILES[1..], &CLIENT_FILES[..]] {
            let dir = identity_dir(&[&made().cert]);
            for name in dangling {
                symlink(dir.path().join("absent"), dir.path().join(name)).unwrap();
            }
            let error = load_err(dir.path());
            let expected = format!("{} is not a regular file", dangling[0]);
            assert!(error.contains(&expected), "{error}");
        }

        // A file with no read permission. Root reads it all the same.
        if effective_user() == 0 {
            return;
        }
        for name in CLIENT_FILES {
            let dir = client_dir();
            set_mode(&dir.path().join(name), 0o000);
            let error = load_err(dir.path());
            assert!(error.contains(&format!("{name} cannot be read")), "{error}");
        }
    }

    #[test]
    fn a_client_file_that_is_a_link_is_refused() {
        for name in CLIENT_FILES {
            let dir = client_dir();
            let file = dir.path().join(name);
            // The file behind the link is good, so only the link is wrong.
            let real = dir.path().join("elsewhere");
            std::fs::rename(&file, &real).unwrap();
            symlink(&real, &file).unwrap();
            let expected = format!("{} is not a regular file", file.display());
            let error = load_err(dir.path());
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn a_client_file_that_is_a_pipe_is_refused_at_once() {
        for name in CLIENT_FILES {
            let dir = client_dir();
            let file = dir.path().join(name);
            std::fs::remove_file(&file).unwrap();
            make_pipe(&file);
            let error = load_err_at_once(dir.path());
            let expected = format!("{} is not a regular file", file.display());
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn a_key_file_others_can_read_is_refused() {
        let dir = client_dir();
        let key = dir.path().join("client.key");
        for mode in [0o640, 0o604] {
            set_mode(&key, mode);
            let expected = format!(
                "{} is readable by other users (mode {mode:04o}), and the mode it needs is 0600",
                key.display()
            );
            let error = load_err(dir.path());
            assert!(error.contains(&expected), "{error}");
        }
        set_mode(&key, 0o600);
        assert!(load_identity(dir.path()).unwrap().client.is_some());
    }

    #[test]
    fn a_client_certificate_others_can_write_is_refused_and_others_may_read_it() {
        let dir = client_dir();
        let cert = dir.path().join("client.crt");
        for mode in [0o664, 0o646] {
            set_mode(&cert, mode);
            let expected = format!(
                "{} is writable by other users (mode {mode:04o}), and the mode it needs is 0644",
                cert.display()
            );
            let error = load_err(dir.path());
            assert!(error.contains(&expected), "{error}");
        }
        set_mode(&cert, 0o644);
        assert!(load_identity(dir.path()).unwrap().client.is_some());
    }

    #[test]
    fn a_client_file_over_its_cap_is_refused() {
        for (name, cap) in [("client.crt", 64 * 1024), ("client.key", 16 * 1024)] {
            let dir = client_dir();
            let file = dir.path().join(name);
            // Good content, and then line breaks that PEM ignores.
            let mut content = std::fs::read(&file).unwrap();
            content.resize(cap, b'\n');
            std::fs::write(&file, &content).unwrap();
            assert!(load_identity(dir.path()).unwrap().client.is_some());
            content.push(b'\n');
            std::fs::write(&file, &content).unwrap();
            let error = load_err(dir.path());
            let expected = format!("{} is longer than {cap} bytes", file.display());
            assert!(error.contains(&expected), "{error}");
        }
    }

    #[test]
    fn a_client_file_with_no_usable_content_is_refused() {
        let dir = client_dir();
        let (cert, key) = (dir.path().join("client.crt"), dir.path().join("client.key"));
        let good = [&cert, &key].map(|file| std::fs::read_to_string(file).unwrap());
        let refused = |file: &Path, content: &str, reason: &str| {
            let before = std::fs::read(file).unwrap();
            std::fs::write(file, content).unwrap();
            let error = load_err(dir.path());
            let expected = format!("{} {reason}", file.display());
            assert!(error.contains(&expected), "{error}");
            // `load_err` looks for lines of the key file as it is now.
            assert_shows_no_line_of(&error, good[1].as_bytes());
            std::fs::write(file, before).unwrap();
        };

        // The last of each is the other file's content.
        for content in ["", "not a certificate\n", &good[1]] {
            refused(&cert, content, "holds no certificate");
        }
        for content in ["", "not a private key\n", &good[0]] {
            refused(&key, content, "holds no private key");
        }

        // The PEM reader's own errors for these print what they refused.
        let line = good[1].lines().nth(1).unwrap();
        for broken in [
            format!("-----BEGIN {line}\n"),
            format!("-----BEGIN {line}-----\n"),
            format!("-----BEGIN PRIVATE KEY-----\n{line}!\n-----END PRIVATE KEY-----\n"),
        ] {
            refused(&cert, &broken, "is not valid PEM");
            refused(&key, &broken, "is not valid PEM");
        }

        // Good PEM around bytes that are no key: a key cut short.
        let cut = format!("-----BEGIN PRIVATE KEY-----\n{line}\n-----END PRIVATE KEY-----\n");
        refused(&key, &cut, "holds no private key that this client can use");
        assert!(load_identity(dir.path()).unwrap().client.is_some());
    }

    #[test]
    fn a_key_that_is_not_the_certificates_own_is_refused() {
        let dir = identity_dir(&[&made().cert]);
        let (client, other) = (made(), made());
        let names = [
            dir.path().join("client.crt").display().to_string(),
            dir.path().join("client.key").display().to_string(),
        ];
        let refused = || {
            let error = load_err(dir.path());
            assert!(error.contains("do not belong together"), "{error}");
            assert!(names.iter().all(|name| error.contains(name)), "{error}");
        };
        add_client(dir.path(), &[&client.cert], &other.key);
        refused();
        // The key of a later certificate is no better: the first is the client's.
        add_client(dir.path(), &[&other.cert, &client.cert], &client.key);
        refused();
        // Good PEM around bytes that are no certificate.
        add_client(dir.path(), &[], &client.key);
        std::fs::write(
            dir.path().join("client.crt"),
            "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n",
        )
        .unwrap();
        refused();
        add_client(dir.path(), &[&client.cert], &client.key);
        assert!(load_identity(dir.path()).unwrap().client.is_some());
    }

    #[tokio::test]
    async fn the_key_is_in_no_debug_output_and_no_error() {
        let pair = made();
        let dir = identity_dir(&[&pair.cert]);
        let client = made();
        add_client(dir.path(), &[&client.cert], &client.key);
        let key = std::fs::read(dir.path().join("client.key")).unwrap();

        let identity = load_identity(dir.path()).unwrap();
        assert!(identity.client.is_some());
        assert_eq!(format!("{identity:?}"), "Identity { .. }");
        // The TLS configuration holds the key too, and it can be printed.
        let config = format!("{:?}", tls_config(&identity).unwrap());
        assert_shows_no_line_of(&config, &key);
        let der = format!("{:?}", client.key.serialize_der());
        assert!(!config.contains(der.trim_matches(['[', ']'])));

        // A key that does not fit, past the check that `load_identity` makes.
        let mut unfit = identity;
        unfit.client.as_mut().unwrap().key = made().key_der();
        let error = shown(&tls_config(&unfit).unwrap_err());
        assert!(error.contains("client.crt and client.key"), "{error}");

        // The endpoint refuses the client that holds the key.
        let listener = serve(asking_server(&pair, true), |_| reply(401, "no".into())).await;
        let error = connect_err(&listener.url, load_identity(dir.path()).unwrap()).await;
        assert!(error.contains("401"), "{error}");
        assert_shows_no_line_of(&error, &key);
    }

    // --- which server gets the token: tests ---

    #[tokio::test]
    async fn a_plain_http_endpoint_is_refused_before_any_connection() {
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        tcp.set_nonblocking(true).unwrap();
        let url = format!("http://{}/mcp", tcp.local_addr().unwrap());
        let error = connect_err(&url, identity(&[&made().cert])).await;
        assert!(error.contains("must start with https://"), "{error}");
        let none = tcp.accept().unwrap_err();
        assert_eq!(none.kind(), std::io::ErrorKind::WouldBlock);
    }

    #[tokio::test]
    async fn the_pinned_certificate_is_accepted_with_a_ca_mark_a_past_end_date_and_another_name() {
        let pair = made_with(|params| {
            params.subject_alt_names = vec![rcgen::SanType::DnsName(
                "another.example".try_into().unwrap(),
            )];
            params.not_before = rcgen::date_time_ymd(2019, 1, 1);
            params.not_after = rcgen::date_time_ymd(2020, 1, 1);
        });
        // Each reply closes its connection, so each request opens a new one.
        let mut listener = serve(tls13_server(&pair), |message| match healthy(message) {
            Reply::Http { status, body, .. } => Reply::Http {
                status,
                headers: vec![("connection", "close")],
                body,
            },
            other => other,
        })
        .await;
        let client = McpClient::connect(&listener.url, identity(&[&pair.cert]))
            .await
            .unwrap();
        assert_eq!(client.database(), "laptop_kb");
        // The listener offers to resume a session. The client never does, so
        // both halves of the pin were checked on every connection.
        for _ in 0..3 {
            let kind = listener.handshakes.recv().await.unwrap().unwrap();
            assert_ne!(kind, HandshakeKind::Resumed);
        }
    }

    #[tokio::test]
    async fn another_certificate_for_the_same_address_is_refused() {
        let mut listener = serve(tls13_server(&made()), healthy).await;
        let error = connect_err(&listener.url, identity(&[&made().cert])).await;
        assert!(error.contains("TRANSPORT"), "{error}");
        assert!(error.contains("is not one in endpoint.crt"), "{error}");
        listener.failed_handshake().await;
    }

    #[tokio::test]
    async fn a_server_that_presents_the_pinned_certificate_without_its_key_is_refused() {
        let pinned = made();
        let provider = aws_lc_rs::default_provider();
        let other_key = provider
            .key_provider
            .load_private_key(made().key_der())
            .unwrap();
        // `with_single_cert` refuses this pair, so it goes in as a resolver.
        let stolen = CertifiedKey::new(vec![pinned.cert.der().clone()], other_key);
        let config = ServerConfig::builder_with_provider(Arc::new(provider))
            .with_protocol_versions(TLS13)
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(Arc::new(SingleCertAndKey::from(stolen)));
        let mut listener = serve(config, healthy).await;
        let error = connect_err(&listener.url, identity(&[&pinned.cert])).await;
        assert!(error.contains("BadSignature"), "{error}");
        let ended = listener.failed_handshake().await;
        assert!(ended.contains("DecryptError"), "{ended}");
    }

    #[tokio::test]
    async fn with_two_pins_both_servers_are_accepted() {
        let (old, new) = (made(), made());
        for pair in [&old, &new] {
            let listener = serve(tls13_server(pair), healthy).await;
            let both = identity(&[&old.cert, &new.cert]);
            McpClient::connect(&listener.url, both).await.unwrap();
        }
    }

    #[test]
    fn the_verifier_never_asserts_a_signature_itself() {
        let (code, _) = include_str!("mcp_client.rs")
            .split_once("#[cfg(test)]\nmod tests")
            .unwrap();
        assert!(code.contains("impl ServerCertVerifier for"));
        assert!(!code.contains("HandshakeSignatureValid::assertion"));
    }

    #[tokio::test]
    async fn a_server_without_the_hybrid_groups_is_refused() {
        let pair = made();
        let config = tls_config(&identity(&[&pair.cert])).unwrap();
        let offered: Vec<_> = config
            .crypto_provider()
            .kx_groups
            .iter()
            .map(|group| group.name())
            .collect();
        assert_eq!(
            offered,
            [
                rustls::NamedGroup::X25519MLKEM768,
                rustls::NamedGroup::secp256r1MLKEM768,
                rustls::NamedGroup::secp384r1MLKEM1024,
            ]
        );

        let mut classical = aws_lc_rs::default_provider();
        classical.kx_groups = vec![kx_group::X25519];
        let mut listener = serve(server(&pair, classical, TLS13), healthy).await;
        connect_err(&listener.url, identity(&[&pair.cert])).await;
        let ended = listener.failed_handshake().await;
        assert!(ended.contains("NoKxGroupsInCommon"), "{ended}");
    }

    #[tokio::test]
    async fn a_server_that_offers_only_tls_1_2_is_refused() {
        let pair = made();
        // reqwest builds rustls with `tls12`, so such a listener can be made.
        let tls12: &[&rustls::SupportedProtocolVersion] = &[&rustls::version::TLS12];
        let config = server(&pair, aws_lc_rs::default_provider(), tls12);
        let mut listener = serve(config, healthy).await;
        connect_err(&listener.url, identity(&[&pair.cert])).await;
        // The reason matters. A client that did offer TLS 1.2 would fail here
        // too, because its hybrid groups do not exist in TLS 1.2.
        let ended = listener.failed_handshake().await;
        assert!(ended.contains("Tls12NotOffered"), "{ended}");
    }

    #[tokio::test]
    async fn a_redirect_is_not_followed() {
        let (listener, client) = connected(|message| {
            home_list_answers(message, |_| Reply::Http {
                status: 307,
                headers: vec![("location", "/elsewhere")],
                body: String::new(),
            })
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "TRANSPORT");
        assert!(error.message.contains("307"), "{}", error.message);
        assert_eq!(listener.calls_of("home_list"), 1);
        let seen = listener.seen.lock().unwrap();
        assert!(seen.iter().all(|seen| seen.path == "/mcp"));
    }

    // --- the calls: tests ---

    #[tokio::test]
    async fn connect_learns_the_database_and_every_call_names_it() {
        let (listener, client) = connected(healthy).await;
        assert_eq!(client.database(), "laptop_kb");
        let data = client.call("home_list", json!({})).await.unwrap();
        assert_eq!(data, json!({"rows": []}));
        // A caller cannot name another database.
        client
            .call("home_list", json!({"db": "other_kb", "limit": 5}))
            .await
            .unwrap();

        let seen = listener.seen.lock().unwrap();
        for request in seen.iter() {
            assert_eq!(request.authorization, format!("Bearer {TOKEN}"));
            assert_eq!(request.accept, "application/json, text/event-stream");
            assert_eq!(request.protocol, "2025-03-26");
        }
        let methods: Vec<_> = seen.iter().map(|s| s.body["method"].clone()).collect();
        assert_eq!(
            methods,
            [
                "initialize",
                "notifications/initialized",
                "tools/call",
                "tools/call",
                "tools/call"
            ]
        );
        assert_eq!(seen[2].tool(), Some("orient"));
        assert_eq!(
            seen[3].body["params"],
            json!({"name": "home_list", "arguments": {"db": "laptop_kb"}})
        );
        assert_eq!(
            seen[4].body["params"]["arguments"],
            json!({"db": "laptop_kb", "limit": 5})
        );
    }

    #[tokio::test]
    async fn a_reply_as_an_event_stream_is_read() {
        let (_listener, client) = connected(|message| {
            home_list_answers(message, |message| {
                let Reply::Http { body, .. } = envelope(message, json!({"rows": [1]})) else {
                    unreachable!()
                };
                // A comment, an empty event, a message with another id, and
                // the reply on two data lines.
                let (head, tail) = body.split_at(body.find(',').unwrap() + 1);
                Reply::Http {
                    status: 200,
                    headers: vec![("content-type", "text/event-stream")],
                    body: format!(
                        ": hello\r\n\r\nid: 0\r\ndata:\r\n\r\n\
                         data: {{\"jsonrpc\":\"2.0\",\"id\":999,\"result\":{{}}}}\n\n\
                         event: message\ndata: {head}\ndata: {tail}\n\n"
                    ),
                }
            })
        })
        .await;
        let data = client.call("home_list", json!({})).await.unwrap();
        assert_eq!(data, json!({"rows": [1]}));
    }

    #[tokio::test]
    async fn a_reply_over_the_limit_is_refused() {
        let (_listener, client) = connected(|message| {
            // A good reply in every way but its size.
            home_list_answers(message, |message| {
                envelope(message, json!("x".repeat(MAX_REPLY_BYTES)))
            })
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "TRANSPORT");
        assert!(error.message.contains("4194304 bytes"), "{}", error.message);
    }

    #[tokio::test]
    async fn a_refusal_keeps_its_code_and_text() {
        let (_listener, client) = connected(|message| {
            home_list_answers(message, |message| {
                let text = json!({"success": false, "data": null, "error_code": "CONFLICT",
                    "error": "the map is at revision 7"});
                tool_result(message, true, &text.to_string())
            })
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "CONFLICT");
        assert_eq!(error.message, "the map is at revision 7");

        // A JSON-RPC error: with a code of the endpoint's own, and without one.
        let (_listener, client) =
            connected(|message| rpc_error(message, "MCP_RESPONSE_TOO_LARGE: over 2 MiB")).await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "MCP_RESPONSE_TOO_LARGE");
        assert_eq!(error.message, "over 2 MiB");

        let (_listener, client) =
            connected(|message| rpc_error(message, "tool not found: home_list")).await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "RPC_ERROR");
        assert_eq!(error.message, "tool not found: home_list");
    }

    fn rpc_error(message: &Value, text: &str) -> Reply {
        home_list_answers(message, |message| {
            let error = json!({"jsonrpc": "2.0", "id": message["id"],
                "error": {"code": -32603, "message": text}});
            reply(200, error.to_string())
        })
    }

    #[tokio::test]
    async fn a_refusal_that_is_plain_text_keeps_its_text() {
        let (_listener, client) = connected(|message| {
            home_list_answers(message, |message| {
                tool_result(message, true, "this client holds no database")
            })
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "REFUSED");
        assert_eq!(error.message, "this client holds no database");
    }

    #[tokio::test]
    async fn a_plain_text_refusal_is_refused_with_its_text() {
        const TEXT: &str = "database 'a' is not held for this client (held: b)";
        let (_listener, client) = connected(|message| {
            home_list_answers(message, |message| tool_result(message, true, TEXT))
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "REFUSED");
        assert_eq!(error.message, TEXT);

        // An envelope that names no code is not such a refusal.
        let (_listener, client) = connected(|message| {
            home_list_answers(message, |message| {
                tool_result(message, true, r#"{"success": false, "error": "no reason"}"#)
            })
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "TOOL_ERROR");
        assert_eq!(error.message, "no reason");
    }

    #[tokio::test]
    async fn a_reply_the_endpoint_would_not_send_keeps_its_code() {
        let (_listener, client) = connected(|message| {
            rpc_error(
                message,
                "MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB",
            )
        })
        .await;
        let error = call_err(&client).await;
        assert_eq!(error.code, "MCP_RESPONSE_TOO_LARGE");
        assert_eq!(error.message, "serialized response exceeds 2 MiB");
    }

    #[tokio::test]
    async fn the_client_works_again_after_the_endpoint_comes_back() {
        // The first call loses its connection, as when the endpoint stops.
        let (listener, client) = connected(|message| {
            home_list_answers(message, |message| {
                if message["params"]["arguments"]["limit"] == 1 {
                    Reply::Gone
                } else {
                    healthy(message)
                }
            })
        })
        .await;
        let lost = client.call("home_list", json!({"limit": 1})).await;
        let error = lost.expect_err("the connection was closed");
        shown(&error);
        assert_eq!(error.code, "TRANSPORT");
        let data = client.call("home_list", json!({})).await.unwrap();
        assert_eq!(data, json!({"rows": []}));
        // The client does not send a call twice on its own.
        assert_eq!(listener.calls_of("home_list"), 2);
    }

    #[tokio::test]
    async fn a_call_that_gets_no_answer_ends_at_its_limit() {
        let limit = Duration::from_secs(2);
        let pair = made();
        let listener = serve(tls13_server(&pair), |message| {
            home_list_answers(message, |_| Reply::Never)
        })
        .await;
        let client = McpClient::connect_within(&listener.url, identity(&[&pair.cert]), limit)
            .await
            .unwrap();
        let started = Instant::now();
        let error = call_err(&client).await;
        assert_eq!(error.code, "TRANSPORT");
        assert_eq!(error.message, "The endpoint did not answer in time.");
        assert!(started.elapsed() >= limit && started.elapsed() < limit * 5);
        assert_eq!(listener.calls_of("home_list"), 1);

        // The connect counts too: this listener never answers the handshake.
        let silent = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}/mcp", silent.local_addr().unwrap());
        let started = Instant::now();
        let connecting = McpClient::connect_within(&url, identity(&[&pair.cert]), limit);
        let error = shown(&connecting.await.err().unwrap());
        assert!(error.contains("did not answer in time"), "{error}");
        assert!(started.elapsed() < limit * 5);
    }
}

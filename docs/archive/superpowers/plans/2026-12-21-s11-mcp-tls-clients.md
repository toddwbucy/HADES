# s11: TLS and Per-Client Credentials on the MCP Endpoint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The MCP endpoint serves only HTTPS, and each client has its own credential, which decides that client's access tier and gives it a caller name that every request carries.

**Architecture:** A clients file replaces the token file. Each entry names a client, its tier (`read` or `provision`) and the SHA-256 of its bearer token. `require_bearer` matches the presented token and attaches a per-client `ConnectionPolicy` with `caller` set, at or below the endpoint's policy from its flags. A `TlsListener` wraps the existing admitted listener with tokio-rustls, completes handshakes concurrently under a timeout, and answers a plaintext request with a fixed 400 that names https.

**Tech Stack:** Rust 2024, axum 0.8, rmcp 3.x, tokio-rustls 0.26 on rustls 0.23 with the aws-lc-rs provider and its ML-KEM hybrid groups (already in the build through docling), rustls-pki-types PEM parsing, serde_yaml, sha2. Tests: rcgen (new dev-dependency) and reqwest.

**Spec:** hub step s11, approved as q-mxuv8a3r:

> TLS on the MCP endpoint and one credential per client: each credential maps to its own access tier and a caller name carried into every request. OAuth (an external provider, HADES as resource server only) and MCP Tasks for ingest_start wait until a client needs them. Check: plain HTTP is refused, two clients with different credentials get their own tier and name, and an unknown credential gets 401.

There is no separate design doc. The design decisions below are the plan's, and approving the plan approves them.

## Design decisions

1. **Tiers.** A client is `read` or `provision`. `read` is `ConnectionPolicy::agent_only()`. `provision` is the endpoint's provisioning policy from `--mcp-db-prefix` and `--mcp-ingest-root`. No client gets `Admin` over the network: CLAUDE.md gives a network transport an agent ceiling, and s11 keeps it. Endpoint-wide settings stay endpoint-wide and apply to every client: the prefixes, the ingest and attach roots, `--mcp-dbs`, `--mcp-guided-reading` and the Origin allowlist. A per-client prefix list waits until a client needs one.
2. **Startup refuses an impossible tier.** A `provision` client on an endpoint without provisioning stops startup with a message naming the client and both remedies. It is never quietly lowered to `read`.
3. **Tokens are stored as hashes.** The file holds `token_sha256`, the lowercase hex SHA-256 of the exact token string, so a copy of the file grants nothing. Every entry is compared in constant time, with no early exit on a match.
4. **The caller name** is a new `caller: Option<String>` on `ConnectionPolicy`, set only by the transport and `None` on the Unix socket. `service::handle_request` runs every request inside a `tracing` span with `caller`, so every log line of a dispatch carries it. The MCP layer also logs one `mcp tool call` line per call, with `caller`, `tool`, `ok` and `elapsed_ms`. The self-reported `actor` label on `reading_propose` is unchanged: it names the harness and model, not the credential.
5. **`--mcp-token-file` is removed.** It stays a hidden flag only so that giving it, or `HADES_MCP_TOKEN_FILE`, stops startup with a message naming `--mcp-clients-file` and `docs/mcp-deployment.md`. Two auth paths would be two things to secure.
6. **TLS is required whenever MCP is on.** `--mcp-bind` requires `--mcp-clients-file`, `--mcp-tls-cert` and `--mcp-tls-key`. There is no plaintext mode, loopback included. Tests and the guided-reading e2e make their own self-signed certificate. The private-bind rule stays: TLS does not make a public bind acceptable, since no public exposure is in scope.
7. **Plaintext gets a clear refusal, not a reset.** A connection whose first bytes are not a TLS ClientHello gets `HTTP/1.1 400 Bad Request` with the body `this endpoint serves only https\n`, then the connection closes. `LazyConfigAcceptor::take_io` gives the stream back for this.
8. **Handshakes cannot block one another.** A background task accepts from the admitted listener and runs each handshake as its own task under a 10 s timeout, then hands finished streams to `accept()` through a channel of 64. The admission permit is taken before the handshake, so the 64-connection cap covers handshakes too.
9. **Post-quantum key exchange is required.** The endpoint speaks TLS 1.3 only and offers only hybrid ML-KEM groups, in this order: `X25519MLKEM768`, `SECP256R1MLKEM768`, `SECP384R1MLKEM1024`. A client that offers only classical groups such as X25519, or only TLS 1.2, fails the handshake rather than falling back. A recorded session therefore cannot be decrypted later by a quantum computer. The hybrid keeps X25519 or ECDH inside the exchange, so it is no weaker than classical TLS if ML-KEM is ever broken. Clients need OpenSSL 3.5 or later, which puts X25519MLKEM768 first by default. That covers Node 24 and later (Claude Code), the Python on the laptop, and curl on VM 180, all checked on 2026-12-21. The certificate signature stays ECDSA P-256 (decision 13). That protects authentication, which a quantum attacker could break only in real time, not after the fact. An ML-DSA certificate is possible with this rustls and can come later.
10. **ALPN advertises `http/1.1` only.** The endpoint already answers h2c with 505. HTTP/2 over TLS stays unsupported until a client needs it.
11. **Key file permissions.** Startup refuses a TLS key readable by other users (`mode & 0o007 != 0`). Group read is allowed, because VM 180 keeps service secrets as `root:hades 0640`.
12. **No reload.** The clients file and certificate are read at startup. A change means restarting the daemon, which costs only in-flight calls because the endpoint is stateless.
13. **The certificate** is an ECDSA P-256 key, self-signed per host, with subject alternative names for the LAN address, `127.0.0.1` and `localhost`, so an ssh tunnel to 127.0.0.1 also verifies. Clients trust it explicitly: Claude Code through `NODE_EXTRA_CA_CERTS`, the Python check scripts through a new `--ca-file`.

## Global Constraints

- Every dependency version lives in the root `Cargo.toml` `[workspace.dependencies]`, and crates use `dep.workspace = true`.
- `tokio-rustls = { version = "0.26", default-features = false, features = ["aws-lc-rs", "logging"] }`, `rustls = { version = "0.23", default-features = false, features = ["aws-lc-rs", "std"] }` and `rustls-pki-types = { version = "1", features = ["std"] }`. TLS 1.2 is not compiled into the release build (only the tests enable it, to prove a TLS 1.2 client is refused). Use these, not ring or OpenSSL. Dev-dependency `rcgen = "0.14"`.
- Build the server config from `rustls::crypto::aws_lc_rs::default_provider()` with `kx_groups` replaced by exactly `[X25519MLKEM768, SECP256R1MLKEM768, SECP384R1MLKEM1024]` from `rustls::crypto::aws_lc_rs::kx_group`. Then call `ServerConfig::builder_with_provider(Arc::new(provider)).with_protocol_versions(&[&rustls::version::TLS13])`. Never use the process-default provider, whose defaults include classical groups.
- The tests' TLS client is tokio-rustls, never reqwest. reqwest uses the system OpenSSL, and CI's is older than 3.5, which has no ML-KEM.
- Authority comes from the transport, never from request bytes. `caller` is written only by `require_bearer`.
- The 401 response stays `401`, `WWW-Authenticate: Bearer`, body `missing or invalid bearer token\n`.
- A client name matches `^[a-z0-9][a-z0-9_-]{0,31}$`. Names are unique, and so are token hashes.
- `thiserror` in libraries, `anyhow` in the binary, `tracing` for logs, never `println!`.
- Every user-facing text follows the catalog voice in `docs/model-operation-vocabulary.md`.
- CHANGELOG entry under `[Unreleased]` in the same commit as the change it describes.
- Tokens, the clients file's hashes and the TLS key are never printed or committed. On VM 180, compute hashes with `sudo` and print only the hash.
- Evidence and the PR body carry no box paths: thinkpad, olympus, 192.168, /home, /dbpool, /bulk-store, /srv/.

## Review Focus

Six lines, not five, because post-quantum key exchange was added after the plan was first written.

1. A bearer scheme in another case (`bearer abc`). RFC 9110 makes the scheme case-insensitive, so the client must be authenticated. Tested in Task 2.
2. A token with a trailing newline or spaces, as pasted into a config. Clients send it as given, so the hash is of the exact header value and a padded token is a 401. Tested in Task 2, and `docs/mcp-deployment.md` says how to hash without a newline.
3. A client that opens TCP and never sends a ClientHello. It must not delay another client's handshake, and it is dropped at 10 s. Tested in Task 3.
4. A clients file with a duplicate name, a duplicate hash, an uppercase hash or an unknown field. Each stops startup with a message naming the line's client. Tested in Task 1.
5. A client that offers only classical key exchange (X25519, P-256) or only TLS 1.2. It must fail the handshake, never fall back to a group a quantum computer could break later. Tested in Task 3.
6. A certificate and key that do not match. Startup fails before the listener opens and names both paths. Tested in Task 3.

---

### Task 1: The clients file

**Files:**
- Create: `crates/hades-cli/src/commands/mcp_clients.rs`
- Modify: `crates/hades-cli/src/commands/mod.rs` (declare the module)
- Modify: `crates/hades-cli/Cargo.toml` (add `serde_yaml.workspace = true` if absent)

**Interfaces:**
- Produces:
  - `pub enum ClientTier { Read, Provision }`, deserialized from `read` and `provision`.
  - `pub struct Client { pub name: String, pub tier: ClientTier }`
  - `pub struct ClientSet`, with `pub fn load(path: &Path) -> anyhow::Result<ClientSet>`, `pub fn authenticate(&self, presented: &str) -> Option<&Client>` and `pub fn clients(&self) -> &[Client]`.
  - `#[cfg(test)] pub(crate) fn from_entries(entries: Vec<(String, ClientTier, String)>) -> ClientSet`, taking (name, tier, token), which hashes the token, for other modules' tests.

The file format, documented in the module doc:

```yaml
clients:
  - name: thinkpad
    tier: provision
    token_sha256: 3f5a...64 lowercase hex
```

- [ ] **Step 1: Write the failing tests** in `mcp_clients.rs`:
  - `a_clients_file_loads_names_and_tiers`
  - `an_empty_or_missing_clients_file_fails_closed`: `clients: []` and a missing path both error, and the message says the endpoint never serves unauthenticated.
  - `a_bad_entry_names_its_client`: one test per case, each error containing the client name: duplicate name, duplicate hash, hash not 64 lowercase hex (uppercase included), a name outside the pattern, an unknown field (`deny_unknown_fields`), an unknown tier.
  - `authenticate_matches_the_exact_token`: `from_entries` with `alpha` and `beta`. `"alpha-token"` gives `alpha`, `"beta-token"` gives `beta`, and `"alpha-token\n"`, `" alpha-token"` and `""` give `None`.
  - `the_last_entry_matches_as_well_as_the_first`: with five entries, the first and the fifth token each authenticate as their own client.

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p hades-cli --bin hades mcp_clients`
Expected: compile error, `mcp_clients` items not found.

- [ ] **Step 3: Implement `mcp_clients.rs`.** Hash with `sha2::Sha256`. Compare the presented hash against each stored hash with the constant-time `ct_eq` that `mcp_server.rs` has today, moved to this module as `pub(crate) fn ct_eq`, and fold the results without an early return.

- [ ] **Step 4: Run them to see them pass**

Run: `cargo test -p hades-cli --bin hades mcp_clients`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_clients.rs crates/hades-cli/src/commands/mod.rs crates/hades-cli/src/commands/mcp_server.rs crates/hades-cli/Cargo.toml
git commit -m "Add the MCP clients file: a name, tier and token hash per client (s11)"
```

### Task 2: A policy and a caller per credential

**Files:**
- Modify: `crates/hades-core/src/service.rs` (`ConnectionPolicy.caller`, the request span)
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`require_bearer`, `TokenSet` removed, the per-call log line, module doc)
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs` (`policy_for`)

**Interfaces:**
- Consumes: Task 1's `ClientSet`, `Client`, `ClientTier`.
- Produces:
  - `ConnectionPolicy.caller: Option<String>`, `None` in `local_admin()`, `agent_only()` and `agent_with_provisioning()`.
  - `pub fn policy_for(endpoint: &ConnectionPolicy, client: &Client) -> anyhow::Result<ConnectionPolicy>` in `mcp_clients.rs`, beside the types it reads. `daemon.rs::mcp_policy` keeps building the endpoint policy from the flags, unchanged. `Read` gives `agent_only()` with the endpoint's `guided_reading` and `attach_roots`. `Provision` gives a clone of the endpoint policy, and an error when `!endpoint.allow_provisioning`. Both set `caller = Some(name)`.
  - `pub struct ClientPolicies` in `mcp_server.rs`: built once at startup from a `ClientSet` and the endpoint policy, so every tier error is raised before the listener opens. `fn authorize(&self, presented: &str) -> Option<ConnectionPolicy>`.
  - `build_app` and `build_router` take `Arc<ClientPolicies>` in place of `Arc<TokenSet>` and `ConnectionPolicy`.

- [ ] **Step 1: Write the failing tests**
  - In `mcp_clients.rs`: `a_read_client_gets_the_agent_ceiling`, `a_provision_client_gets_the_endpoint_limits`, and `a_provision_client_on_an_endpoint_without_provisioning_stops_startup`. The last asserts the error names the client, `--mcp-db-prefix`, `--mcp-ingest-root` and `tier: read`.
  - In `mcp_server.rs` tests, through `build_router` and the recording `Dispatcher` seam the protocol tests already use, with clients `alpha` (read) and `beta` (provision):
    - `each_credential_dispatches_under_its_own_policy`: one tool call with each token. The recorded policies have `allow_provisioning` false with `caller == Some("alpha")`, and true with `caller == Some("beta")`.
    - `an_unknown_credential_is_401_and_never_dispatched`: the documented 401 status, header and body, and zero recorded dispatches.
    - `the_bearer_scheme_is_case_insensitive`: `bearer alpha-token` and `BEARER alpha-token` both dispatch as `alpha`.
  - Update the existing token tests to the new types rather than keeping `TokenSet`.

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p hades-cli --bin hades -- mcp_clients:: mcp_server::`
Expected: compile errors for `caller`, `policy_for` and `ClientPolicies`.

- [ ] **Step 3: Implement.**
  - Add the `caller` field.
  - In `handle_request`, instrument the work after `parse_request` with `tracing::info_span!("request", caller = policy.caller.as_deref().unwrap_or("local"))`, and `.instrument()` the dispatch future.
  - In `require_bearer`, split the header value at the first space, compare the scheme with `eq_ignore_ascii_case("bearer")`, and pass the rest unchanged to `ClientPolicies::authorize`.
  - In `HadesMcpServer::call`, after the dispatch resolves, log `tracing::info!(caller, tool, ok, elapsed_ms, "mcp tool call")`.
  - Rewrite the module doc's security-boundary paragraph: HTTPS only, one credential per client, tier and caller from the credential.

- [ ] **Step 4: Run them to see them pass, then the crate**

Run: `cargo test -p hades-core --lib service && cargo test -p hades-cli --bins`
Expected: PASS, including the `mcp_tools_list.json` fixture test, which this task does not change.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/service.rs crates/hades-cli/src/commands/mcp_server.rs crates/hades-cli/src/commands/mcp_clients.rs crates/hades-cli/src/commands/daemon.rs
git commit -m "Give each MCP credential its own tier and caller name (s11)"
```

### Task 3: The TLS listener

**Files:**
- Create: `crates/hades-cli/src/commands/mcp_tls.rs`
- Modify: `Cargo.toml` and `crates/hades-cli/Cargo.toml` (the dependencies in Global Constraints)
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`serve_app` takes the TLS config)

**Interfaces:**
- Produces:
  - `pub fn load_tls(cert: &Path, key: &Path) -> anyhow::Result<Arc<rustls::ServerConfig>>`. It reads a PEM chain with `CertificateDer::pem_file_iter` and a key with `PrivateKeyDer::from_pem_file`, and refuses a key whose mode has any `0o007` bit. It sets ALPN to `[b"http/1.1"]` and uses the provider and versions from Global Constraints. Errors name the path: missing, unreadable, no certificate, no key, or a key that does not match the certificate.
  - `pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10)`
  - `pub(crate) const PLAINTEXT_REFUSAL: &[u8]`, the exact bytes `HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: 32\r\n\r\nthis endpoint serves only https\n`. The test asserts the body length matches the header.
  - `pub struct TlsListener<L>`, with `pub fn new(inner: L, config: Arc<rustls::ServerConfig>, handshake_timeout: Duration) -> Self`, implementing `axum::serve::Listener` with `Io = tokio_rustls::server::TlsStream<L::Io>`. It is generic so tests can use a plain `TcpListener` and stay off the process-wide connection cap. The background accept task is aborted when the listener drops.
  - `serve_app(listener: TcpListener, tls: Arc<rustls::ServerConfig>, app: Router, shutdown: CancellationToken)` serves `TlsListener::new(AdmittedListener(listener), tls, HANDSHAKE_TIMEOUT)`.

- [ ] **Step 1: Write the failing tests** in `mcp_tls.rs`. Each makes a certificate with `rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()])` in a `tempfile` dir and serves a two-route router (`/healthz` returns 200 `ok`) through `TlsListener` on `127.0.0.1:0`:
  - A test helper `tls_get(addr, roots, kx_groups, versions) -> Result<(u16, String, NamedGroup)>`: a tokio-rustls client that sends `GET /healthz HTTP/1.1` and returns the status, the body and `negotiated_key_exchange_group()`.
  - `https_with_the_certificate_trusted_is_served`: with the default aws-lc-rs client groups, gets 200 `ok`, and the negotiated group is `NamedGroup::X25519MLKEM768`.
  - `a_classical_only_client_is_refused`: a client limited to `[X25519, SECP256R1]` fails the handshake, and the next default client is served.
  - `a_tls12_only_client_is_refused`: a client with protocol versions `[TLS12]` fails the handshake. The client's crate enables `tls12` only as a dev-dependency feature.
  - `plain_http_gets_the_https_refusal`: a raw `TcpStream` writes `GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n` and reads to EOF, and the bytes equal `PLAINTEXT_REFUSAL`.
  - `an_untrusted_client_is_refused`: a client with an empty root store fails with a certificate error, and the server keeps serving the next trusted request.
  - `a_silent_connection_does_not_block_a_handshake`: with a 1 s handshake timeout, open a TCP connection that sends nothing, then a trusted https request still returns 200 within 2 s. After 1.5 s, the silent socket reads EOF.
  - `load_tls_refuses_a_world_readable_key`: mode `0o644` errors with the key path. `0o640` and `0o600` load.
  - `load_tls_refuses_a_mismatched_pair`: a certificate from one rcgen call and a key from another error, naming both paths.

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p hades-cli --bin hades mcp_tls`
Expected: compile errors, `mcp_tls` not found.

- [ ] **Step 3: Implement `mcp_tls.rs` and the `serve_app` change.** Each handshake task:
  1. Runs under `tokio::time::timeout(handshake_timeout, ...)`.
  2. Drives `LazyConfigAcceptor::new(rustls::server::Acceptor::default(), io)`.
  3. On error, calls `take_io()` and writes `PLAINTEXT_REFUSAL` best-effort, then drops the stream.
  4. On success, calls `start.into_stream(config.clone())` and sends `(stream, addr)` on an `mpsc::channel(64)`.
  
  A failed handshake is logged at `debug`, never `warn`, because a port scan must not fill the journal. Use `L::Addr: Clone + Send + 'static`.

- [ ] **Step 4: Run them to see them pass**

Run: `cargo test -p hades-cli --bin hades mcp_tls`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml Cargo.lock crates/hades-cli/Cargo.toml crates/hades-cli/src/commands/mcp_tls.rs crates/hades-cli/src/commands/mcp_server.rs crates/hades-cli/src/commands/mod.rs
git commit -m "Serve the MCP endpoint over TLS only, refusing plain HTTP by name (s11)"
```

### Task 4: Daemon flags, scripts and docs

**Files:**
- Modify: `crates/hades-cli/src/main.rs`, `crates/hades-cli/src/commands/daemon.rs`
- Modify: `scripts/check_mcp_workflow.py`, `scripts/check_retrieval_eval.py`, `scripts/test_guided_reading.py`
- Modify: `docs/mcp-deployment.md`, `deploy/systemd/daemon.env.example`, `deploy/systemd/hades-daemon.service`, `services/systemd/hades-daemon.service`, `docs/installation-thinkpad-services.md`, `docs/guided-reading.md`, `docs/codex-reading.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 1's `ClientSet::load`, Task 2's `ClientPolicies`, Task 3's `load_tls` and `serve_app`.
- Produces: the flags `--mcp-clients-file` (`HADES_MCP_CLIENTS_FILE`), `--mcp-tls-cert` (`HADES_MCP_TLS_CERT`) and `--mcp-tls-key` (`HADES_MCP_TLS_KEY`). `McpOptions` gains `clients_file`, `tls_cert` and `tls_key`, and loses `token_file`.

- [ ] **Step 1: Write the failing tests** in `main.rs`, with clap's `try_parse_from`, and in `daemon.rs`:
  - `mcp_bind_without_tls_is_refused`: `--mcp-bind` and `--mcp-clients-file` without a certificate error, and the message contains `serves only https` and both TLS flags.
  - `the_retired_token_file_names_its_replacement`: `--mcp-token-file x` errors, naming `--mcp-clients-file` and `docs/mcp-deployment.md`.
  - `startup_loads_clients_and_tls_before_binding`: a `daemon.rs` test of the step that prepares the endpoint. Given a free port and a bad clients file, or a bad key, it errors, and the test can then bind that port itself, which shows nothing listened on it.

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p hades-cli --bins -- mcp_bind_without_tls the_retired_token startup_loads`
Expected: FAIL or compile error.

- [ ] **Step 3: Implement the flags and startup order:** clients, then policies, then TLS, then bind.

- [ ] **Step 4: Update the scripts.**
  - Both check scripts take `--ca-file`. They build an `ssl.create_default_context(cafile=...)` and pass it to the opener through `HTTPSHandler(context=...)`, and they refuse an `http://` URL with a message naming https.
  - `test_guided_reading.py` makes a certificate with `openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 1 -subj /CN=localhost -addext subjectAltName=IP:127.0.0.1,DNS:localhost`. It writes a one-client clients file and passes the TLS flags. It runs the Node test with `NODE_EXTRA_CA_CERTS` set to the certificate and an `https://` MCP URL.

- [ ] **Step 5: Update the docs.**
  - In `docs/mcp-deployment.md`:
    - "Running it" gets the new flags.
    - The "plain HTTP" bullet is replaced by TLS.
    - A new section, "Clients and credentials", covers the format, tiers and startup refusals. It shows how to make a token and its hash without a newline: `t=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))"); printf %s "$t" | sha256sum`. It covers restart-to-apply and revoking by deleting the entry.
    - A section says the endpoint speaks TLS 1.3 with post-quantum hybrid key exchange only. It names the groups and the OpenSSL 3.5 floor for clients, and gives the `openssl s_client` check from Task 5.
    - A certificate section gives the `openssl` command with SANs for the LAN address, `127.0.0.1` and `localhost`, and the key at mode 0640 or 0600.
    - Client registration uses `https://` and `NODE_EXTRA_CA_CERTS`.
    - The status table gains the plaintext 400 row.
    - A note says the log line carries `caller`.
  - The env example and the unit comments name the new variables.
  - CHANGELOG, under `[Unreleased]`:
    - `### Changed`: the endpoint is HTTPS only, and `--mcp-token-file` is replaced by `--mcp-clients-file`, as a breaking change with the migration in one line.
    - `### Added`: tiers per client, a caller name in every log line, and TLS 1.3 with post-quantum hybrid key exchange (ML-KEM) required.

- [ ] **Step 6: Run the whole suite**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add -A crates scripts docs deploy services CHANGELOG.md
git commit -m "Wire the clients file and TLS into the daemon, scripts and docs (s11)"
```

### Task 5: Deploy on VM 180 and run the check

**Files:**
- Create: `docs/evidence/mcp-tls-s11-2026-12.json` (scrubbed)

These steps change VM 180's live endpoint. Back up first, and keep the old binary and config for rollback.

- [ ] **Step 1: Back up and build.**
  - Copy `/usr/local/bin/hades` to `/usr/local/bin/hades.pre-s11`.
  - Copy `/etc/hades/daemon.conf` to `/etc/hades/daemon.conf.pre-s11`.
  - Build the release `hades` from the branch, as s28 did.

- [ ] **Step 2: Make the certificate on the VM.**
  - Run the documented `openssl` command with SANs `IP:192.168.10.180,IP:127.0.0.1,DNS:localhost`.
  - Write `/etc/hades/mcp-tls.crt` (`root:hades 0644`) and `/etc/hades/mcp-tls.key` (`root:hades 0640`).
  - Copy the certificate, which is public, to the laptop at `~/.config/hades/vm180-mcp.crt`.

- [ ] **Step 3: Write `/etc/hades/mcp-clients.yaml`** (`root:hades 0640`).
  - `thinkpad`, tier `provision`: the hash of the existing token, `sudo sh -c 'tr -d "\n" < /etc/hades/mcp-token | sha256sum'`. The command prints only the hash, so existing clients keep their token.
  - `s11-check`, tier `read`: a new token made on the VM into `/etc/hades/mcp-token-s11-check` (`root:hades 0640`), with its hash.

- [ ] **Step 4: Switch the daemon.**
  - Edit `daemon.conf` by key with `sed`, never printing the file: remove `HADES_MCP_TOKEN_FILE`, and add `HADES_MCP_CLIENTS_FILE`, `HADES_MCP_TLS_CERT` and `HADES_MCP_TLS_KEY`.
  - Install the binary and restart `hades-daemon`.
  - Expected: `systemctl is-active hades-daemon` gives `active`, and the journal shows `mcp endpoint listening`.

- [ ] **Step 5: Run the check through the ssh tunnel to 127.0.0.1:11443.** Read the tokens into file descriptors with `sudo cat`, never echoed.
  1. A plain `http://` request to `/healthz` gets the 400 with `this endpoint serves only https`.
  2. `https://` with `--cacert` gets 200 on `/healthz`.
  3. `thinkpad` calls `create_database` with a name outside the permitted prefixes. The refusal is the prefix limit, not the tier, because the provisioning tier passed, and no database is created.
  4. `s11-check` makes the same call and gets the tier refusal.

  (Corrected during execution: the plan first used `ingest_status`, which is Agent tier by design, so both clients reached the job lookup.)
  5. `s11-check` calls `db_list`, which passes at the agent tier.
  6. An unknown token gets 401 with `WWW-Authenticate: Bearer`.
  7. `openssl s_client -connect 127.0.0.1:11443 -groups X25519MLKEM768 -tls1_3` completes and reports that group, while `-groups X25519` and `-tls1_2` each fail the handshake.
  8. The journal since the restart has `mcp tool call` lines with `caller=thinkpad` and `caller=s11-check`.
  
  Expected: all eight match.

- [ ] **Step 6: Retire the check credential.** Remove the `s11-check` entry and its token file, restart, and confirm that token now gets 401. Close the tunnel by its process id.

- [ ] **Step 7: Write the evidence and commit.** Record the eight results and the two caller names, with no addresses, paths or tokens.

```bash
git add docs/evidence/mcp-tls-s11-2026-12.json
git commit -m "Record the s11 TLS and credential check on VM 180 (s11)"
```

Afterward, Todd updates the client registration where Claude Code connects, which nothing in this plan can do for him. The command goes in the PR body:

```bash
claude mcp add --transport http hades https://<vm>:10443/mcp --header "Authorization: Bearer <token>"
```

It needs `NODE_EXTRA_CA_CERTS=~/.config/hades/vm180-mcp.crt` in that shell's environment.

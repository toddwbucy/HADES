# g9 Step 1: Client Certificates on the MCP Endpoint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A clients file entry may list the SHA-256 fingerprint of one client certificate. The endpoint then accepts that client only when its connection proved that certificate and its request carries that entry's token.

**Architecture:** The clients file gains `cert_sha256` and `cert_not_after`. The endpoint installs a certificate check of its own in rustls. The check hashes the whole certificate the client sent and looks the hash up in the list from the clients file. rustls then checks the client's handshake signature with the key in that certificate. axum hands the proven fingerprint to each request of that connection. `require_bearer` accepts a request only when the token and the fingerprint select the same entry. A flag makes a certificate required for every client. The last two tasks let `hades user` make and rotate a certificate, and let the front end present one.

**Tech Stack:** Rust 2024, rustls 0.23.49 with aws-lc-rs, tokio-rustls 0.26.4, axum 0.8.8, sha2, chrono, clap 4. Tasks 1 to 6 add no dependency. Task 7 moves `rcgen` from a test dependency to a dependency of `hades-cli`, and says why there. Task 8 adds none: its tests use the test crates that g13's Task 7 adds to `hades-frontend`.

**Spec:** `docs/superpowers/specs/2026-12-24-g9-frontend-mcp-design.md`, sections 5.2 (the identity folder and the seam), 5.3 and 5.4, the certificate checks in section 8, and build step 1 in section 9. It is on branch `docs/g9-frontend-mcp-design` at `1cba4ca`, and not in this worktree. The owner picked its four choices on the hub on 2026-12-24. The revised text is not approved yet.

**Not in this plan:** the viewer as an MCP client, the removal of the Codex chat, the hooks, and the deploy (design steps 2, 3 and 4). The front end's check of the endpoint's certificate is built with the front end's MCP client, in g13's first step. Agent entries and `agent_of` are g8's. This plan adds a certificate to every kind of entry that exists when it is built.

## Before the first task

This branch was cut from `feat/s34-mcp-accounts` at `5ba05c2`. Line numbers in this plan are from that commit.

| Tasks | What they are | What they need |
|---|---|---|
| 1 to 6 | The endpoint half | s34 only. They can be built today. |
| 7 | `hades user` issues and rotates | s35 merged and taken into this branch, and the owner's ruling on `g9s1-key-origin` at the end of this plan |
| 8 | The front end presents its certificate | Task 7 of g13's first step, which writes the front end's MCP client |

Tasks 1 to 6 and g13's first step touch different crates. They can be built in either order with no rework.

Until Task 7, nothing in the `hades` binary makes a certificate. A test makes one with `rcgen`, which is a test dependency today (root `Cargo.toml:60-61`, "Test certificates only"). An operator makes one with `openssl`, and Task 6 documents that command.

One rule holds for every deploy: a person's entry lists a certificate only once the front end on that machine can present it. That is Task 8.

## Global Constraints

- Nothing weakens s11. `server_provider()` (`mcp_tls.rs:49-57`) and `with_protocol_versions(&[&rustls::version::TLS13])` (`mcp_tls.rs:91`) do not change. The `tls12` feature of rustls stays a test-only feature (`crates/hades-cli/Cargo.toml:47`).
- Nothing logs a token, a private key or a whole certificate. That covers log lines, errors, responses and test failure messages. A fingerprint may be logged. No `CertificateDer`, `PrivateKeyDer` or key pair is ever formatted with `{:?}`, because the debug form of a certificate is its bytes.
- The check reads no field inside a certificate: no name, no date, no flag. It hashes the bytes and it hands the signature to rustls.
- While no entry lists a certificate and the flag is off, the handshake asks for no certificate, as today, and every existing test passes unchanged.
- The clients file still refuses unknown fields. `cert_sha256` and `cert_not_after` are the two new fields, and both are optional.
- No new text reaches an MCP client. Every refusal after the handshake is the 401 that a wrong token gets today, with the same header and body. The new messages are startup errors and log lines, which only the operator reads.
- Every test in this plan is local: loopback sockets and files under `tempfile::tempdir()`. No test needs a database, an embedder, Docker or the logins-on server from s34. Each task says so again.
- A handshake that the server refuses in TLS 1.3 does not fail the client's connect call. The client learns of it at its first read. A test for such a case asserts three things: the connect call returned, no HTTP byte came back, and the read error names the alert.
- Comments explain why, and cite g9 where the code is new.
- `CHANGELOG.md` gets its entry under `[Unreleased]` in Task 6's commit. Tasks 7 and 8 each add a line.
- Agents do not edit `CLAUDE.md`.

## Review Focus

Each line is pinned by a test in the task named.

1. A certificate that is on no entry. The handshake ends with `access_denied`, whether certificates are optional or required, and no HTTP is parsed (Task 2).
2. A listed certificate with another entry's token. The reply is the wrong-token 401, byte for byte, and nothing is dispatched (Task 4).
3. No certificate when one is required. The handshake ends with `certificate_required` (Task 2). An entry that lists none stops startup under the flag (Tasks 2 and 5).
4. A certificate presented when the token's entry lists none. The same 401 (Task 4).
5. Two entries list one fingerprint. Startup stops and the message names both clients (Task 1).
6. A fingerprint in the wrong form or case: upper case, colons, 63 or 65 characters, a letter past `f`. Startup stops, the message names the client, and the value is not repeated (Task 1).
7. A client that speaks only TLS 1.2 and holds a listed certificate. It is refused with `protocol_version` under every policy, before any certificate is read (Task 2).
8. A copy of a listed certificate without its key. The handshake ends with `decrypt_error` (Task 2).
9. The key exchange. Under each of the three policies the served group is still `X25519MLKEM768`, and a classical-only client is still refused (Task 2). This is the test that fails if a change here weakens s11.
10. One connection, two tokens. A connection that proved entry A's certificate cannot use entry B's token on its second request (Task 4).
11. A refusal's log text holds the client's name and the fingerprint, and can never hold the token, because the type that makes the text does not carry one (Task 4).
12. A resumed session would skip the check. No session is resumed (Task 3).
13. An endpoint that presents the pinned certificate without its key. The front end refuses it (Task 8, if the client from g13 does not hold that test already).

## File Structure

| File | Change |
|---|---|
| `crates/hades-cli/src/commands/mcp_client_certs.rs` | New. The fingerprint type, the stated lifetime report, the policy for the handshake, the certificate check, the connection's proven certificate. |
| `crates/hades-cli/src/commands/mod.rs` | Declares the module, beside `mcp_clients` at line 31. |
| `crates/hades-cli/src/commands/mcp_clients.rs` | `cert_sha256` and `cert_not_after` with their rules. `Client` carries both. A lookup by fingerprint. |
| `crates/hades-cli/src/commands/mcp_tls.rs` | `load_tls` takes the policy. No session resumption. The connection hands its proven certificate to axum. Shared test helpers. |
| `crates/hades-cli/src/commands/mcp_server.rs` | `authorize` takes the certificate. `require_bearer` reads it. `serve_on` carries it. |
| `crates/hades-cli/src/commands/mcp_protocol_tests.rs` | The same-entry tests on the real router, by `oneshot` and over real TLS. |
| `crates/hades-cli/src/commands/daemon.rs`, `src/main.rs` | The flag, the wiring, the startup report. |
| `docs/mcp-deployment.md`, `deploy/systemd/README.md`, `CHANGELOG.md` | Documents. |
| `crates/hades-cli/src/commands/user_certs.rs` and the `hades user` files from s35 | Task 7 only. |
| `crates/hades-frontend/src/mcp_client.rs` | Task 8 only. |

## What each case looks like

The tests assert these. The alert names are as rustls 0.23.49 prints them in a client's error.

| Case | Policy | Where it stops | What a rustls client sees |
|---|---|---|---|
| Listed certificate, its own token | any | nowhere | 200 |
| No certificate, token of an entry that lists none | not asked, optional | nowhere | 200 |
| Certificate on no entry | optional, required | handshake | connect returns, then a read error with `AccessDenied` |
| No certificate | required | handshake | connect returns, then a read error with `CertificateRequired` |
| Listed certificate, another key | optional, required | handshake | connect returns, then a read error with `DecryptError` |
| Listed bytes that are not a certificate | optional, required | handshake | connect returns, then a read error with `BadCertificate` |
| TLS 1.2 only | any | handshake | connect fails with `ProtocolVersion` |
| Classical-only key exchange | any | handshake | connect fails with `HandshakeFailure` |
| Listed certificate, another entry's token | optional, required | HTTP | 401 |
| No certificate, token of an entry that lists one | optional | HTTP | 401 |
| Listed certificate, token of an entry that lists none | optional | HTTP | 401 |

---

### Task 1: The clients file lists a certificate

A reviewer can accept this alone: the file gains two checked fields, and startup says which certificates near their stated end date. Nothing in the handshake changes yet. Its proof is local.

**Files:**
- Create: `crates/hades-cli/src/commands/mcp_client_certs.rs`
- Modify: `crates/hades-cli/src/commands/mod.rs:31`
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs:1-18` (the module comment), `:41-52` (`Client`), `:56-64` (`FileEntry`), `:104-200` (the entry loop), `:226-240` (`from_entries`), `:336` (`parse_hash` becomes `pub(super)`), `:566` (the test helper `client`)
- Modify: `crates/hades-cli/src/commands/daemon.rs:305-331` (the startup report)
- Test: the `tests` modules of `mcp_clients.rs` and `mcp_client_certs.rs`

**Interfaces:**
- Produces, in `mcp_client_certs.rs`:

```rust
/// The SHA-256 of a whole certificate in DER form (g9).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CertFingerprint([u8; 32]);

impl CertFingerprint {
    /// 64 lowercase hex characters, or None. The rule `token_sha256` has.
    pub fn parse(hex: &str) -> Option<Self>;
}
// Display and Debug both write the 64 lowercase hex characters.

/// A client certificate with 30 days or fewer of its stated lifetime left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifetimeWarning {
    pub client: String,
    pub fingerprint: CertFingerprint,
    pub not_after: chrono::NaiveDate,
    pub days_left: i64,   // below zero once the date is past
}
pub const CERT_WARN_DAYS: i64 = 30;
pub fn lifetime_warnings(clients: &ClientSet, today: chrono::NaiveDate) -> Vec<LifetimeWarning>;
```

- `CertFingerprint::parse` calls `mcp_clients::parse_hash`, so the two hash fields share one rule.
- `days_left` is `(not_after - today).num_days()`. An entry is reported when `days_left <= CERT_WARN_DAYS`. An entry with no `cert_not_after` is never reported.
- `FileEntry` gains `cert_sha256: Option<String>` and `cert_not_after: Option<String>`, both `#[serde(default)]`.
- `Client` gains `pub cert: Option<CertFingerprint>` and `pub cert_not_after: Option<chrono::NaiveDate>`.
- Produces, test-only, beside `with_account`: `ClientSet::with_cert(self, client: &str, cert: CertFingerprint) -> Self`.
- The rules, checked in the entry loop after the token rules. Each message starts `MCP client '{name}' in {path}: ` like its neighbors.

| Rule | The message ends |
|---|---|
| `cert_sha256` is not 64 lowercase hex | `cert_sha256 must be 64 lowercase hex characters with no colons, the SHA-256 of the whole certificate in DER form` |
| another entry lists the same fingerprint | `its cert_sha256 is already listed by client '{other}', so the two could not be told apart` |
| `cert_not_after` is not a date | `cert_not_after must be a date written as YYYY-MM-DD` |
| `cert_not_after` without `cert_sha256` | `cert_not_after is set, but the entry lists no cert_sha256` |

- No message repeats the value of either field. A token pasted into the wrong field must not reach the log (the s34 rule at `mcp_clients.rs:168-169`).
- The date is parsed with `chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")`.
- `prepare_mcp` calls `lifetime_warnings(&clients, chrono::Utc::now().date_naive())` right after `AccountSet::load`, and logs one `tracing::warn!` for each, with the fields `client`, `fingerprint`, `cert_not_after` and `days_left`. The message is `MCP client certificate nears its stated end date` while `days_left >= 0`. Past the date it is `MCP client certificate is past its stated end date and works until it is rotated`. Startup goes on in both cases.

- [ ] **Step 1: Write the failing tests.** In `mcp_clients.rs`, with the module's `write`, `load_err` and `entry` helpers and two new constants, `CERT_A` (`"c".repeat(64)`) and `CERT_B` (`"d".repeat(64)`):

  - `an_entry_may_list_its_certificate`: the first entry has `cert_sha256: {CERT_A}` and `cert_not_after: 2029-03-28`, written without quotes. The second has neither. The first loads with `cert == CertFingerprint::parse(CERT_A)` and the date 2029-03-28. The second has `None` for both.
  - `a_fingerprint_in_the_wrong_form_names_its_client`: one load for each of these values: `CERT_A` in upper case, the colon form (`AB:CD:` and so on, 95 characters), 63 characters, 65 characters, 64 characters with one `g`, and the empty string. Each message contains `'alpha'`, `cert_sha256` and `64 lowercase hex`.
  - `a_rejected_fingerprint_is_not_echoed`: the value `Pasted-S3cret-Value!`. The message contains `'alpha'` and `cert_sha256`, and does not contain the value. It mirrors `a_rejected_account_value_is_not_echoed` at line 659.
  - `two_entries_cannot_list_one_certificate`: the message contains `'alpha'`, `'beta'` and `cert_sha256`.
  - `an_end_date_needs_a_certificate_and_a_real_date`: `cert_not_after` alone gives a message with `'alpha'`, `cert_not_after` and `cert_sha256`. Beside a good `cert_sha256`, each of `2029-13-01`, `28-03-2029`, `soon` and the empty string gives a message with `'alpha'` and `YYYY-MM-DD`, and without the value `soon`.
  - `a_token_hash_and_a_fingerprint_may_be_equal_across_entries`: entry `alpha` has `token_sha256: {CERT_A}` and entry `beta` has `cert_sha256: {CERT_A}`. It loads. The two fields are separate lists.

  In `mcp_client_certs.rs`:

  - `a_fingerprint_prints_as_its_hex`: `format!("{fp}")` and `format!("{fp:?}")` both equal the 64 characters that were parsed.
  - `the_last_thirty_days_and_the_days_after_are_reported`: one entry with a certificate and a date. With `today` 31 days before the date the list is empty. At 30 days it holds one warning with `days_left == 30`. On the date, `0`. One day after, `-1`. An entry with a certificate and no date, and an entry with no certificate, are never in the list.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_client`
Expected: FAIL to compile, `mcp_client_certs` not found. The filter matches both modules.

- [ ] **Step 3: Implement** the type, the two fields, the four rules, `with_cert`, `lifetime_warnings` and the startup report. Add the two fields as commented lines to the example in the module comment of `mcp_clients.rs`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_client && cargo test -p hades-cli --bin hades commands::daemon`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_client_certs.rs crates/hades-cli/src/commands/mod.rs crates/hades-cli/src/commands/mcp_clients.rs crates/hades-cli/src/commands/daemon.rs
git commit -m "Let a clients file entry list its certificate fingerprint (g9)"
```

---

### Task 2: The handshake accepts only a listed certificate

A reviewer can accept this alone: it is the whole certificate check, about forty lines, with its tests. After it, an entry that lists a certificate still works by token alone, because Task 4 has not tied the two together. That is safe to land: it only adds a refusal for certificates on no entry. Its proof is local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_client_certs.rs` (the policy and the check)
- Modify: `crates/hades-cli/src/commands/mcp_tls.rs:1-13` (the module comment), `:64-104` (`load_tls`), `:272-371` (the test helpers move to a shared module)
- Modify: `crates/hades-cli/src/commands/daemon.rs:305-333` (`prepare_mcp` builds the policy and passes it)
- Test: the `tests` modules of `mcp_client_certs.rs` and `mcp_tls.rs`

**Interfaces:**
- Consumes: `ClientSet::clients()`, `Client.cert` (Task 1).
- Produces, in `mcp_client_certs.rs`:

```rust
impl CertFingerprint {
    /// The fingerprint of these bytes, read as a whole certificate.
    pub fn of_der(der: &[u8]) -> Self;
}

/// What the handshake asks of a client (g9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientCertPolicy {
    /// No entry lists a certificate. The handshake asks for none, as before g9.
    NotAsked,
    /// Asked for. A client with none goes on to the token check.
    Optional(Vec<CertFingerprint>),
    /// `--mcp-require-client-certs`. A client with none fails the handshake.
    Required(Vec<CertFingerprint>),
}

impl ClientCertPolicy {
    pub fn for_clients(clients: &ClientSet, require: bool) -> Result<Self>;
}
// Display: "not asked for", "optional, {n} listed", "required, {n} listed".

/// The endpoint's own check of a client certificate (g9 design, 5.3).
#[derive(Debug)]
pub(crate) struct ListedClientCerts { /* listed, mandatory, algorithms */ }

impl ListedClientCerts {
    pub(crate) fn new(listed: Vec<CertFingerprint>, mandatory: bool,
                      algorithms: rustls::crypto::WebPkiSupportedAlgorithms) -> Self;
}
impl rustls::server::danger::ClientCertVerifier for ListedClientCerts { /* below */ }
```

- `for_clients`: the fingerprints of the entries that list one, in file order. With `require` false: none listed gives `NotAsked`, otherwise `Optional`. With `require` true: the first entry that lists none stops with `MCP client '{name}' has no cert_sha256, and --mcp-require-client-certs requires one for every client`. Otherwise `Required`.
- The check, method by method. This table is the whole of it.

| Method | What it does |
|---|---|
| `offer_client_auth` | Not overridden. It is true. |
| `client_auth_mandatory` | Returns `mandatory`. |
| `root_hint_subjects` | Returns `&[]`. There is no authority to name. |
| `verify_client_cert(end_entity, _, _)` | `Ok(ClientCertVerified::assertion())` when `CertFingerprint::of_der(end_entity)` is in `listed`. Otherwise `Err(Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure))`, after one `tracing::debug!` with the field `fingerprint` and the message `MCP client certificate is on no clients file entry`. The other certificates the client sent and the time are not read. |
| `verify_tls12_signature` | Always `Err(Error::General("TLS 1.2 is not served".into()))`. |
| `verify_tls13_signature(message, cert, dss)` | `rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)`, and nothing else. |
| `supported_verify_schemes` | `self.algorithms.supported_schemes()`. |
| `requires_raw_public_keys` | Not overridden. It is false. |

- The lookup is a plain scan. Fingerprints are not secret, so it need not be constant time.
- The debug level is on purpose. A stranger can send any certificate, and a failed handshake is logged at debug today for the same reason (`mcp_tls.rs:223`).
- `load_tls(cert: &Path, key: &Path, clients: &ClientCertPolicy) -> Result<Arc<ServerConfig>>`. The provider is built once, `Arc::new(server_provider())`, and gives both the builder and `signature_verification_algorithms`. `NotAsked` keeps `.with_no_client_auth()`. `Optional` and `Required` call `.with_client_cert_verifier(Arc::new(ListedClientCerts::new(..)))` with `mandatory` false and true. Nothing else in `load_tls` changes in this task.
- `prepare_mcp` calls `ClientCertPolicy::for_clients(&clients, false)?` before `ClientPolicies::new` takes the set, passes it to `load_tls`, and adds `client_certificates = %policy` to the `MCP clients loaded` line (`daemon.rs:327-331`). Task 5 replaces the `false`.
- Produces, in `mcp_tls.rs`, a `#[cfg(test)] pub(crate) mod testing` that holds today's `Pair`, `pair` and `roots` and these new helpers. Task 4 uses them from `mcp_protocol_tests.rs`.

```rust
/// A self-signed client certificate made for one test.
pub(crate) struct ClientCert { pub der: CertificateDer<'static>, pub fingerprint: CertFingerprint, /* key */ }
pub(crate) fn client_cert(name: &str) -> ClientCert;

/// What the test client holds.
pub(crate) enum Holds<'a> {
    Nothing,
    Cert(&'a ClientCert),
    /// These bytes as the certificate, signed for with the key of `key`.
    Forged { der: Vec<u8>, key: &'a ClientCert },
}

pub(crate) fn client_config(roots: RootCertStore, holds: Holds<'_>,
    kx_groups: Option<Vec<&'static dyn SupportedKxGroup>>,
    versions: &[&'static SupportedProtocolVersion]) -> Arc<rustls::ClientConfig>;

/// What one request showed.
pub(crate) enum Seen {
    /// The client's connect call failed. The text is its error.
    ConnectFailed(String),
    /// Connect returned, no HTTP byte came back, and the read ended with this error.
    Refused(String),
    Served { status: u16, body: String, group: NamedGroup, kind: rustls::HandshakeKind },
}
pub(crate) async fn tls_send(addr: SocketAddr, config: Arc<rustls::ClientConfig>, request: &[u8]) -> Seen;
```

- `client_cert` uses `rcgen`: `CertificateParams::new(vec![name.into()])`, `KeyPair::generate()`, `params.self_signed(&key)`. The key leaves `ClientCert` only as `PrivateKeyDer::Pkcs8` for the client config.
- `Holds::Forged` needs a `ResolvesClientCert` that returns a `CertifiedKey` built from the given bytes and `aws_lc_rs::sign::any_supported_type` of the other key.
- `tls_send` ignores an error from its write and reads anyway. The server may have closed already, and the alert is still in the socket.
- `tls_get` and `serve` keep their shape, so the s11 tests do not change. `serve` passes `&ClientCertPolicy::NotAsked`.

- [ ] **Step 1: Write the failing tests.** In `mcp_client_certs.rs`:

  - `the_fingerprint_is_the_sha256_of_every_byte`: `CertFingerprint::of_der(b"abc")` prints `ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`.
  - `only_a_listed_certificate_passes_the_check`: `verify_client_cert` is `Ok` for a listed certificate. For another one the error equals `Error::InvalidCertificate(CertificateError::ApplicationVerificationFailure)`. For the listed one with its last byte changed, the same error.
  - `the_extra_certificates_and_the_time_are_not_read`: a listed certificate passes with two garbage intermediates and `UnixTime::since_unix_epoch(Duration::ZERO)`.
  - `the_policy_follows_the_entries_and_the_flag`: no entry lists one gives `NotAsked`. One of two gives `Optional` with that one. Both listed and `require` gives `Required` with both, in file order. One of two and `require` gives an error that contains `'beta'` and `--mcp-require-client-certs`.
  - `the_policy_prints_its_mode_and_count`: the three `Display` texts.

  In `mcp_tls.rs`, each over a real loopback listener with `GET /healthz`. `alice` is listed and `bob` is not:

  - `a_listed_certificate_is_served_and_none_is_let_through_when_optional`: `Optional([alice])`. `Holds::Cert(&alice)` and `Holds::Nothing` are both `Served` with 200.
  - `a_certificate_on_no_entry_fails_the_handshake`: under `Optional([alice])` and under `Required([alice])`, `Holds::Cert(&bob)` is `Refused`, and the text contains `AccessDenied`.
  - `no_certificate_fails_the_handshake_when_one_is_required`: `Required([alice])`. `Holds::Nothing` is `Refused` with `CertificateRequired`. `Holds::Cert(&alice)` is `Served`.
  - `a_listed_certificate_without_its_key_fails_the_handshake`: `Holds::Forged { der: alice's bytes, key: &bob }` is `Refused` with `DecryptError`.
  - `bytes_that_are_not_a_certificate_cannot_pass`: 300 fixed bytes. Not listed, they are `Refused` with `AccessDenied`. With their own fingerprint listed, they are `Refused` with `BadCertificate`.
  - `the_dates_and_flags_inside_a_listed_certificate_are_not_read`: a certificate whose own end date is 2020-01-01, and one with the authority flag, each listed. Both are `Served`. Make them with `params.not_after = rcgen::date_time_ymd(2020, 1, 1)` and `params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained)`.
  - `an_endpoint_with_no_listed_certificate_serves_a_client_that_holds_one`: `NotAsked`. `Holds::Cert(&alice)` is `Served`.
  - `the_s11_rules_hold_under_every_client_certificate_policy`: for each of `NotAsked`, `Optional([alice])` and `Required([alice])`, with `Holds::Cert(&alice)`: the default client is `Served` with `group == NamedGroup::X25519MLKEM768`. A client with only `kx_group::X25519` and `kx_group::SECP256R1` is `ConnectFailed` with `HandshakeFailure`. A client with only `rustls::version::TLS12` is `ConnectFailed` with `ProtocolVersion`.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_tls && cargo test -p hades-cli --bin hades commands::mcp_client_certs`
Expected: FAIL to compile, `ClientCertPolicy` not found.

- [ ] **Step 3: Implement** `of_der`, the policy, the check, the new `load_tls`, the `prepare_mcp` lines and the `testing` module. Update the five `load_tls` calls in the tests of `mcp_tls.rs` (`:316`, `:466`, `:470`, `:478`, `:487`) to pass `&ClientCertPolicy::NotAsked`. Add one paragraph on client certificates to the module comment.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_tls && cargo test -p hades-cli --bin hades commands::mcp_client_certs && cargo test -p hades-cli --bin hades commands::daemon`
Expected: PASS, the nine s11 tests among them.

`verify_tls12_signature` has no unit test. A test cannot build the signature value it takes, because `DigitallySignedStruct::new` is private in rustls 0.23.49. Its body is one `Err`, which the reviewer reads. The last test above shows that a TLS 1.2 client never reaches it.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_client_certs.rs crates/hades-cli/src/commands/mcp_tls.rs crates/hades-cli/src/commands/daemon.rs
git commit -m "Check a client certificate against the clients file in the handshake (g9)"
```

---

### Task 3: Every connection makes a full handshake

A reviewer can accept or reject this alone. rustls resumes TLS sessions by default: a server keeps 256 of them in memory. A resumed session does not call the check again. rustls restores the certificate of the first handshake. Turning resumption off means every connection proves its key. The cost is one full handshake for each new connection. If this task is rejected, Task 4 still holds, because the restored certificate is the one that was proven and the list cannot change while the process lives. Its proof is local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_tls.rs` (`load_tls`, after the `alpn_protocols` line at `:102`)
- Test: the `tests` module in the same file

**Interfaces:**
- `load_tls` sets, for every policy: `config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {})` and `config.send_tls13_tickets = 0`.

- [ ] **Step 1: Write the failing test** `a_second_connection_makes_a_full_handshake`: one `Arc<rustls::ClientConfig>` from `client_config`, used for two `tls_send` calls one after the other, under `Optional([alice])` with `Holds::Cert(&alice)`. Both are `Served`, and both have `kind == rustls::HandshakeKind::Full`.

- [ ] **Step 2: Run it**

Run: `cargo test -p hades-cli --bin hades commands::mcp_tls::tests::a_second_connection`
Expected: FAIL. The second call has `kind == Resumed`.

- [ ] **Step 3: Add the two lines**, with a comment that says why and cites g9.

- [ ] **Step 4: Run the module**

Run: `cargo test -p hades-cli --bin hades commands::mcp_tls`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_tls.rs
git commit -m "Resume no TLS session on the MCP endpoint (g9)"
```

---

### Task 4: The certificate and the token select the same entry

A reviewer can accept this alone: one rule in one function, and the path that carries the handshake's result to it. Its proof is local. The tests use the fake dispatcher that `mcp_protocol_tests.rs` already has, so no database is involved.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_client_certs.rs` (`PeerCertificate`)
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs` (`by_cert`, beside `clients()` at `:283`)
- Modify: `crates/hades-cli/src/commands/mcp_tls.rs` (the connection hands over its certificate, after the `Listener` impl at `:168-192`)
- Modify: `crates/hades-cli/src/commands/mcp_server.rs:202-205` (`authorize`), `:247-272` (`require_bearer`), `:2326-2339` (`serve_on`), and the five test calls of `authorize` at `:2925`, `:2936`, `:2958`, `:2970`, `:2995`
- Test: `mcp_server.rs` tests beside `a_clients_account_reaches_its_authority` (`:2914`), and `mcp_protocol_tests.rs` beside `an_unknown_credential_is_401_and_never_dispatched` (`:1461`)

**Interfaces:**
- Consumes: `Client.cert`, `ClientSet::with_cert` (Task 1). `load_tls`, `ClientCertPolicy`, `client_cert`, `Holds`, `client_config`, `tls_send`, `Seen` (Task 2).
- Produces:

```rust
// mcp_client_certs.rs
/// The certificate a connection proved in its handshake, if any (g9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCertificate(pub Option<CertFingerprint>);

// mcp_clients.rs
impl ClientSet {
    /// The entry that lists this certificate, if any. At most one does.
    pub fn by_cert(&self, cert: &CertFingerprint) -> Option<&Client>;
}

// mcp_server.rs
/// Why a request was refused at the token check (g9). It holds no token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refused {
    UnknownToken { certificate_of: Option<String> },
    CertificateMissing { client: String },
    CertificateOfAnother { client: String, presented: CertFingerprint },
    CertificateNotListed { client: String, presented: CertFingerprint },
}

impl ClientPolicies {
    pub(crate) fn authorize(&self, presented: &str, certificate: Option<&CertFingerprint>)
        -> Result<Authority, Refused>;
}
```

- The rule in `authorize`. The token selects entry T, as today. Then:

| T lists | The connection proved | Result |
|---|---|---|
| nothing | nothing | `Ok` |
| fingerprint F | F | `Ok` |
| fingerprint F | nothing | `CertificateMissing` |
| fingerprint F | another | `CertificateOfAnother` |
| nothing | any | `CertificateNotListed` |
| no entry has this token | nothing, or any | `UnknownToken`, with the name of the entry that lists the certificate, if one does |

- `Refused` prints as:

| Variant | Text |
|---|---|
| `UnknownToken { Some(name) }` | `a connection that proved the certificate of MCP client '{name}' sent a token that is no client's` |
| `UnknownToken { None }` | `the token is no client's` |
| `CertificateMissing` | `the token of MCP client '{client}' came with no certificate, and its entry lists one` |
| `CertificateOfAnother` | `the token of MCP client '{client}' came with certificate {presented}, and its entry lists another` |
| `CertificateNotListed` | `the token of MCP client '{client}' came with certificate {presented}, and its entry lists none` |

- `require_bearer` reads the certificate from `request.extensions().get::<axum::extract::ConnectInfo<PeerCertificate>>()`. A request with no such extension counts as no certificate. That fails closed for an entry that lists one. The test over real TLS below is what proves the extension is there in production.
- On `Err`, the reply is today's 401, unchanged: the status, `www-authenticate: Bearer`, and the body `missing or invalid bearer token\n`. A missing or malformed `Authorization` header gets it without a call to `authorize`, as today.
- `require_bearer` logs `tracing::warn!(reason = %refused, "MCP request refused at the token check")` for every `Refused` but `UnknownToken { certificate_of: None }`. That one stays silent, as a wrong token is today, because a stranger can send it. Each of the others needs a real token or a listed key.
- In `mcp_tls.rs`: `impl<L> axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, TlsListener<L>>> for PeerCertificate`, with the bounds of the `Listener` impl at `:168-173`. It reads `stream.io().get_ref().1.peer_certificates()`, takes the first certificate and returns its `CertFingerprint::of_der`. No chain gives `PeerCertificate(None)`.
- `serve_on` serves `app.into_make_service_with_connect_info::<PeerCertificate>()` and gains the bound `PeerCertificate: for<'a> Connected<IncomingStream<'a, L>>`.
- A `#[cfg(test)]` impl of `Connected<IncomingStream<'_, tokio::net::TcpListener>>` returns `PeerCertificate(None)`, so `serve_loopback` (`mcp_protocol_tests.rs:1155`) keeps serving a plain listener.
- `ClientPolicies::single` does not change. Its one client lists no certificate, so every existing `oneshot` test passes as it is.

- [ ] **Step 1: Write the failing tests.** In `mcp_server.rs`, on a set of `alpha` (lists A), `beta` (lists B) and `gamma` (lists none), built with `from_entries` and `with_cert`:

  - `a_token_and_a_certificate_must_select_the_same_entry`: one assertion for each row. `(alpha-token, A)` is `Ok` and its policy's caller is `alpha`. `(gamma-token, none)` is `Ok`. `(alpha-token, none)` is `CertificateMissing { client: alpha }`. `(alpha-token, B)` is `CertificateOfAnother { client: alpha, presented: B }`. `(gamma-token, A)` is `CertificateNotListed { client: gamma, presented: A }`. `(wrong, A)` is `UnknownToken { certificate_of: Some(alpha) }`. `(wrong, none)` is `UnknownToken { certificate_of: None }`.
  - `a_refusal_names_the_client_and_the_fingerprint_and_never_the_token`: the token is `alpha-token-S3cret`. For each refusal from the test above, the text contains the client's name, contains the 64 hex characters where a certificate was presented, and does not contain the token.

  In `mcp_protocol_tests.rs`, on the real router from `build_router_with` over `ok_fake()`, with the same three clients. Add `post_with(router, authorization, certificate: Option<CertFingerprint>, body, headers)`, which is `post_as` (`:181`) plus `axum::extract::ConnectInfo(PeerCertificate(certificate))` in the request's extensions:

  - `every_certificate_mismatch_is_the_wrong_token_401_and_never_dispatched`: the three mismatch rows and `(wrong, A)`. Each reply has status 401, `www-authenticate: Bearer`, and a body equal to `missing or invalid bearer token\n`. `fake.calls()` is empty at the end.
  - `a_request_with_no_connection_fact_counts_as_no_certificate`: a plain `post_as`. `gamma-token` dispatches. `alpha-token` gets 401.
  - `the_certificate_reaches_the_token_check_over_real_tls`: the same router served by `serve_on(TlsListener::new(listener, config, HANDSHAKE_TIMEOUT), app, shutdown)`, with `config` from `load_tls(.., &ClientCertPolicy::Optional(vec![A, B]))`. The request is a raw `POST /mcp` like the one in `spawn_raw_call` (`:1184`). `Holds::Cert(&a)` with `alpha-token` is `Served` with 200, and the fake saw one call with caller `alpha`. `Holds::Cert(&b)` with `alpha-token`, `Holds::Nothing` with `alpha-token`, and `Holds::Cert(&a)` with `gamma-token` are each `Served` with 401. `Holds::Nothing` with `gamma-token` is 200.
  - `one_connection_cannot_carry_a_second_entrys_token`: one TLS connection that holds A's certificate sends two requests, one after the other. The first carries `alpha-token` and gets 200. The second carries `beta-token` and gets 401. The fake saw one call.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_server`
Expected: FAIL to compile, `authorize` takes one argument. `mcp_protocol_tests` is a child module of `mcp_server` (`mcp_server.rs:3638`), so this filter runs both.

- [ ] **Step 3: Implement** `PeerCertificate`, `by_cert`, `Refused`, the new `authorize`, the `require_bearer` change, the two `Connected` impls and the `serve_on` change. Give the five old test calls of `authorize` a `None`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_ && cargo test -p hades-cli --bin hades commands::daemon`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands
git commit -m "Accept a request only when its certificate and token select one entry (g9)"
```

---

### Task 5: `--mcp-require-client-certs`

A reviewer can accept this alone: one flag and its wiring. Its proof is local.

**Files:**
- Modify: `crates/hades-cli/src/main.rs` (the flag after `mcp_require_accounts` at `:253`, the destructuring near `:812`, the `McpOptions` literal at `:838`, two tests in `format_contract_tests` after `:1576`)
- Modify: `crates/hades-cli/src/commands/daemon.rs:34-71` (`McpOptions`), `prepare_mcp`, and the `McpOptions` literals in tests at `:652`, `:759`, `:810`, `:845`, `:1016`
- Test: `daemon.rs` tests beside `a_required_account_stops_prepare_mcp` (`:839`)

**Interfaces:**
- Consumes: `ClientCertPolicy::for_clients` (Task 2).
- Produces the flag, in the shape of `--mcp-require-accounts`:

```rust
/// Refuse a client that presents no certificate, in the TLS handshake, and
/// refuse to start while any client in the clients file lists no `cert_sha256`.
#[arg(
    long,
    env = "HADES_MCP_REQUIRE_CLIENT_CERTS",
    requires = "mcp_bind",
    value_parser = clap::builder::BoolishValueParser::new()
)]
mcp_require_client_certs: bool,
```

- Produces: `McpOptions.require_client_certs: bool`.
- `prepare_mcp` passes `opts.require_client_certs` to `for_clients`, in place of the `false` from Task 2. There is one call, and its result goes to `load_tls`.
- With the flag on, `/healthz` needs a certificate too, because the handshake comes first. Nothing in `deploy/` or `scripts/` calls `/healthz` today.

- [ ] **Step 1: Write the failing tests.** In `main.rs`:

  - `the_client_cert_flag_parses_and_needs_the_endpoint`: the base arguments of `the_account_flags_parse_and_need_the_endpoint` (`:1532`) plus `--mcp-require-client-certs` parse with the field true. `hades daemon --mcp-require-client-certs` alone is a clap error.
  - `the_client_cert_flag_has_its_environment_name`: the argument `mcp-require-client-certs` has the env name `HADES_MCP_REQUIRE_CLIENT_CERTS`, read off the clap definition as at `:1576`.

  In `daemon.rs`:

  - `a_required_client_certificate_stops_prepare_mcp`: the files from `endpoint_files`, whose one entry `test` lists no certificate. With the flag, `prepare_mcp` fails, the message contains `'test'` and `--mcp-require-client-certs`, and the port is still free. Without the flag the same files prepare. Then the clients file is rewritten with `cert_sha256` on `test`, and with the flag it prepares.

  The chain from the flag to the handshake is then pinned in three links: this test shows the flag reaches `for_clients`. `the_policy_follows_the_entries_and_the_flag` shows `for_clients` gives `Required`. `no_certificate_fails_the_handshake_when_one_is_required` shows what `Required` does.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades format_contract_tests && cargo test -p hades-cli --bin hades commands::daemon`
Expected: FAIL to compile, no field `require_client_certs`.

- [ ] **Step 3: Implement** the flag, the field and the one changed argument.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades format_contract_tests && cargo test -p hades-cli --bin hades commands::daemon`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/main.rs crates/hades-cli/src/commands/daemon.rs
git commit -m "Add --mcp-require-client-certs (g9)"
```

---

### Task 6: Documents, the gates, and the proof with Claude Code

A reviewer can accept this alone: it is what an operator reads, and the one check that no automated test can make.

**Files:**
- Modify: `docs/mcp-deployment.md` (a new part `### Client certificates` right before the TLS part at line 426, and one sentence in the TLS part near line 448)
- Modify: `deploy/systemd/README.md` (one sentence after the `HADES_MCP_REQUIRE_ACCOUNTS` lines near 205-209)
- Modify: `CHANGELOG.md` (`[Unreleased]`)

What `docs/mcp-deployment.md` must say, in the file's own voice:

- The two fields, with an example entry. The fingerprint is the SHA-256 of the whole certificate, 64 lowercase hex, no colons. The four startup rules from Task 1.
- How to make a client certificate by hand, and how to get its fingerprint. These commands were run with OpenSSL 4.1.1:

```bash
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -days 825 -subj "/CN=laptop" \
  -addext "basicConstraints=critical,CA:FALSE" -addext "extendedKeyUsage=clientAuth" \
  -keyout client.key -out client.crt
chmod 600 client.key
openssl x509 -in client.crt -noout -fingerprint -sha256 | cut -d= -f2 | tr -d : | tr A-F a-f
```

- The identity folder: one folder for each client, with `client.crt`, `client.key`, `client.token` and `endpoint.crt`, a copy of the endpoint's certificate. Those are the names the front end reads (design 5.2). The three secret files are mode 0600.
- The subject holds the entry's name and nothing else. Claude Code offers its certificate to every server that asks for one.
- What the endpoint checks: the fingerprint, and that the client holds the key. What it does not check: names, dates, flags, an issuer. The certificate is accepted because it is listed.
- The stated lifetime: `cert_not_after`, the startup warning at 30 days, and that a certificate past its date keeps working until it is rotated.
- The three modes, as a table: no entry lists one, some do, `--mcp-require-client-certs`. For each: what the handshake asks, and what a client with no certificate gets.
- The refusal table from "What each case looks like" above, with the alert names in their TLS spelling (`access_denied`, `certificate_required`, `decrypt_error`). In TLS 1.3 a refused client sees the alert at its first read, not at connect.
- `--mcp-require-client-certs` and `HADES_MCP_REQUIRE_CLIENT_CERTS`, with the same value rules and the same `--mcp-bind` rule as `HADES_MCP_REQUIRE_ACCOUNTS` (lines 289-299). With it on, `/healthz` needs a certificate.
- The order to roll it in: list a certificate on each entry, restart, see every client connect with its certificate, then set the flag and restart.
- Rotation by hand: make a new certificate and a new token, replace both hashes in the entry, carry the new folder to the client, restart the daemon. Before the restart only the old pair works. After it only the new pair works.
- Revocation: remove the entry and restart. Deleting only `cert_sha256` turns the entry into a token-only entry.
- What the log holds: the fingerprint and the client's name, never a token or a key. A certificate on no entry is logged at debug level.
- The endpoint resumes no TLS session.
- The checks from a client, beside the commands near line 454: `curl --cacert endpoint.crt --cert client.crt --key client.key https://<lan-ip>:10443/healthz`, and the same without `--cert` and `--key`.
- Claude Code: `CLAUDE_CODE_CLIENT_CERT` and `CLAUDE_CODE_CLIENT_KEY` beside `NODE_EXTRA_CA_CERTS`, set in the environment that starts it, each naming a file in the identity folder. They hold one certificate for the whole process. Say that Claude Code's documentation promises them only for sign-in requests, and name the version this step tried.
- The endpoint's own certificate does not change with this step. One fact for the day it is replaced: a client that trusts a file of two certificates needs them to have different subject names. With one subject for both, Node trusts only the first (tried with Node 26.14).

No host names, addresses or home paths. Example names are `laptop` and `reader`.

`CHANGELOG.md`: under Added, client certificates on the MCP endpoint (g9), with the two fields and the flag. Under Changed, two lines: the endpoint resumes no TLS session, and with the flag on `/healthz` needs a certificate.

- [ ] **Step 1: Write the three documents.**

- [ ] **Step 2: Run the gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: all three pass with no warnings.

- [ ] **Step 3: The proof with Claude Code.** This step starts a daemon on loopback and runs Claude Code twice. Run it only where the implementer's own brief allows a daemon to start. If it does not, report the step as not run. It reads no database: listing the tools touches none.

  1. In a scratch folder, make an endpoint pair with the command in `docs/mcp-deployment.md` as it is, with `subjectAltName=IP:127.0.0.1,DNS:localhost`. Make a client pair with the command above, subject `reader`.
  2. Make a token with `openssl rand -hex 32`, into a file of mode 0600. Write a clients file with one entry: `reader`, tier `read`, the token's SHA-256, and the client certificate's fingerprint. Print neither the token nor the key.
  3. Start `hades daemon` with `--socket` on a scratch path, `--mcp-bind 127.0.0.1:<free port>`, the clients file, the endpoint pair and `--mcp-require-client-certs`.
  4. Write an MCP config file for Claude Code with one `http` server at `https://127.0.0.1:<port>/mcp` and the header `Authorization: Bearer <token>`.
  5. Run Claude Code once with `NODE_EXTRA_CA_CERTS`, `CLAUDE_CODE_CLIENT_CERT` and `CLAUDE_CODE_CLIENT_KEY` set, `--mcp-config <file> --strict-mcp-config --no-session-persistence --debug-file <log>`, and a prompt that asks for the names of the tools of that server. Expected: the debug log shows the server connected, and the reply names HADES tools.
  6. Run it again without the two certificate variables. Expected: the server does not connect, and the daemon's log at debug level holds `MCP TLS handshake failed` with `peer sent no certificates`.
  7. Stop the daemon by its process id. Remove the scratch folder.

  Record in the pull request body: the Claude Code version, and for each run what was seen. If run 5 fails at the handshake, the design's fallback applies (its 5.3, "If a later Claude Code stops presenting its certificate"), and the pull request says so in its first line.

- [ ] **Step 4: Commit**

```bash
git add docs/mcp-deployment.md deploy/systemd/README.md CHANGELOG.md
git commit -m "Document client certificates on the MCP endpoint (g9)"
```

---

### Task 7: `hades user` issues and rotates a certificate (depends on s35) (depends on g9s1-key-origin)

This task is written for the recommended option, `backend-makes-folder`. It is written against the s35 plan as read at `869827d`, where `user_secrets.rs` and `user_store.rs` exist and the rest does not. Its first step is to read what landed and to change the names here to match. The rules below do not change with the names. Its proof is local, like the unit tests of s35: the fake backend and files in a temp folder.

**Files:**
- Create: `crates/hades-cli/src/commands/user_certs.rs`
- Modify: `Cargo.toml:60-61` and `crates/hades-cli/Cargo.toml:45` (`rcgen` moves from `[dev-dependencies]` to `[dependencies]`, and the comment "Test certificates only" is replaced)
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs` (`FileEntry` as s35 leaves it, and `ClientsDoc::set_cert`)
- Modify: `crates/hades-cli/src/commands/user_store.rs` (`SetupRecord`), `user.rs`, `user_add.rs`, `user_rotate.rs`, `user_list.rs`, `main.rs` (`user_parse_tests`)
- Modify: `docs/mcp-deployment.md`, `deploy/systemd/README.md` (the user setup runbook from s35), `CHANGELOG.md`

**The dependency.** `rcgen` 0.14.12 is in `Cargo.lock` today, for tests. This task makes it part of the `hades` binary, so that `hades user` can make a key and a certificate without a second program on the backend host. `cargo tree` shows what comes with it that the binary does not have today: `rcgen`, `pem`, `yasna`, `time` and the small crates `time` needs. `x509-parser` is an optional part of `rcgen` and stays off. No version in `Cargo.lock` changes. s35's rule "No new dependency" is about that step, and this is the one exception g9 asks for.

**Interfaces:**
- Consumes: `CertFingerprint` (Task 1). From s35: `ClientsDoc`, `set_token_hash`, `save`, `UsersDir`, `SetupRecord`, `AddStep::Client`, `random_secret`, `sha256_hex`, `write_token_file`, `AddArgs`, `AddRequest`, `RotateArgs`, `rotate_token`, `list`, and the test fixture `Fx`.
- Produces, in `user_certs.rs`:

```rust
/// The stated lifetime of a client certificate (g9 design, 5.3).
pub const CLIENT_CERT_DAYS: i64 = 825;
pub const CERT_FILE: &str = "client.crt";
pub const KEY_FILE: &str = "client.key";
pub const TOKEN_FILE: &str = "client.token";
pub const ENDPOINT_FILE: &str = "endpoint.crt";

/// A new key and its self-signed certificate. Its Debug shows no key.
pub(crate) struct IssuedCert { /* certificate PEM, key PEM as a Password, fingerprint, not_after */ }
impl IssuedCert {
    pub fn fingerprint(&self) -> CertFingerprint;
    pub fn not_after(&self) -> chrono::NaiveDate;
}
pub(crate) fn issue(name: &str, today: chrono::NaiveDate) -> Result<IssuedCert>;

/// Make `dir`, mode 0700, and its four files. `dir` must not exist.
pub(crate) fn write_identity_dir(dir: &Path, issued: &IssuedCert, token: &Password,
                                 endpoint_cert: &Path) -> Result<()>;
/// What `<dir>/client.crt` and `<dir>/client.token` hash to, or None when `dir` is not there.
pub(crate) fn identity_dir_hashes(dir: &Path) -> Result<Option<(CertFingerprint, String)>>;
```

- The certificate `issue` makes: an ECDSA P-256 key, from `KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)`. `KeyPair::generate()` makes P-384 in this version. The subject is the common name `name` and nothing else. No alternative names. Not an authority. Extended key usage `clientAuth`. It starts on `today` and ends on `today + 825 days`. `not_after()` is that end day, and it goes into `cert_not_after`.
- `write_identity_dir` refuses a folder that exists with `identity folder {path} already exists, and it is never written into`. A write that fails removes what it made, as `write_token_file` does. `client.crt`, `client.key` and `client.token` are mode 0600. `endpoint.crt` is a copy of `endpoint_cert` and is mode 0644, because it is public. Modes are set with `set_permissions`, never left to the umask.
- `FileEntry`'s two new fields get `skip_serializing_if = "Option::is_none"`, like its other optional fields in s35.
- `ClientsDoc::set_cert(&mut self, name: &str, cert: Option<(&CertFingerprint, chrono::NaiveDate)>) -> Result<()>`. `None` clears both fields.
- `SetupRecord` gains `#[serde(default)] pub cert_sha256: Option<String>`. A record written before this task still reads.
- The shared arguments of `hades user` gain `--endpoint-cert <FILE>`, also read from `HADES_MCP_TLS_CERT`, the variable the daemon reads. `--identity-dir` without it is refused with `--identity-dir needs the endpoint's certificate to copy: give --endpoint-cert or HADES_MCP_TLS_CERT`.
- `user add`: `--token-file` becomes optional, and `--identity-dir <DIR>` is new. Exactly one of the two is given, by a clap group. `AddRequest` carries which.
- The `Client` step of `add` with `--identity-dir`: make a token and a certificate. Save both hashes in the record. Write the folder. Add the entry with both hashes and the date, and save the clients file. On a second run, a folder whose two hashes equal the record's is kept. A missing folder gets a new token and certificate. Any other folder at that path is refused with `identity folder {path} exists`, and nothing changes.
- `user rotate`: `--identity-dir <DIR>` joins the group `what`, and it conflicts with `--token-file`. Produces `rotate_identity(users: &UsersDir, clients_file: &Path, name: &str, identity_dir: &Path, endpoint_cert: &Path, today: chrono::NaiveDate) -> Result<()>`: a new token and certificate, then `write_identity_dir`, then `set_token_hash` and `set_cert` and one `save`. An existing folder is refused and nothing changes.
- `rotate --token-file` on an entry that lists a certificate is refused with `client '{name}' lists a certificate, so its token and certificate change together: give --identity-dir`. A rotation never leaves a new token beside an old certificate.
- `rotate --identity-dir` on an entry that lists no certificate gives it one. That is how a user made before this task, or by `transfer --new`, gets a certificate. `transfer --new` keeps `--token-file` alone.
- The envelopes of `user.add` and `user.rotate` gain `identity_dir`, `cert_sha256` and `cert_not_after`. The stderr line after a rotation is `Restart the daemon. Until then it accepts the old certificate and token of '{name}', and refuses the new ones.`
- Each row of `user.list` gains `cert_sha256`, `cert_not_after` and `cert_days_left`, each null when the entry lists none. A certificate past its date adds `certificate past its stated end date {date}` to the row's `differs`.
- `issue` and `write_identity_dir` are `pub(crate)` so that the g8 command that adds an agent entry can write the same folder.
- A private key is held as a `Password`, so no debug print shows it. Nothing secret in the folder is printed.

- [ ] **Step 1: Read the landed s35 code** and bring the names above in line with it. Merge it into this branch first. `FileEntry` literals in s35's code then need the two new fields, and the compiler names each one.

- [ ] **Step 2: Write the failing tests.** In `user_certs.rs`:

  - `an_issued_certificate_passes_the_endpoints_own_check`: `issue("laptop", today)`, then `ListedClientCerts` with its fingerprint accepts its DER. The fingerprint equals `CertFingerprint::of_der` of the DER read back from the PEM.
  - `an_issued_certificate_states_825_days_and_names_only_its_client`: `not_after()` is `today + 825 days`. The PEM, decoded, holds the bytes of `laptop` and of no other name given to the test.
  - `an_identity_folder_is_private_and_never_written_into`: the folder is mode 0700, its three secret files 0600 and `endpoint.crt` 0644, under a umask of 000 and of 077. `endpoint.crt` equals the file it was copied from. A second write to the same path fails and leaves the first folder as it was. `identity_dir_hashes` gives the fingerprint and the token hash.
  - `two_issued_keys_differ`: two calls give different fingerprints.

  In `user_add.rs`, `user_rotate.rs` and `user_list.rs`, with `Fx`:

  - `add_with_an_identity_folder_lists_the_certificate`: after `add`, `ClientSet::load` accepts the file, and the entry's `cert` is the folder's certificate and its date is 825 days out. The folder's token hashes to the entry's `token_sha256`.
  - `a_stop_after_the_identity_folder_keeps_it`: the first run fails at the save of the clients file, as in s35's `a_stop_after_the_token_file_keeps_the_token`. The second run keeps the folder byte for byte, and the entry matches it.
  - `a_rotation_replaces_both_hashes_in_one_save`: after `rotate_identity`, the entry holds the new folder's two hashes and neither old one. The old folder is untouched. A second entry in the file is equal before and after.
  - `the_old_pair_works_until_the_restart_and_the_new_pair_after`: build a `ClientPolicies` from the clients file before the rotation and one after it, the way `a_clients_account_reaches_its_authority` builds one. With the first, `authorize(old token, old fingerprint)` is `Ok` and `authorize(new token, new fingerprint)` is `Err`. With the second it is the other way round. With either one, the old token with the new fingerprint and the new token with the old fingerprint are both `Err`.
  - `a_token_only_rotation_of_an_entry_with_a_certificate_is_refused`: the message contains `--identity-dir`, and the clients file is byte for byte unchanged.
  - `a_rewritten_clients_file_keeps_every_certificate`: any `ClientsDoc` change to one entry leaves the `cert_sha256` and `cert_not_after` of the others, and writes no such key for an entry without them.
  - `list_shows_the_days_left`: `cert_days_left` is 825 on the day of issue. With a date in the past, `differs` holds the line above and the second value `list` returns is false.

  In `main.rs`, `user_parse_tests`: `user add laptop --db laptop_kb` with neither flag is a clap error. So is one with both. `user rotate laptop --identity-dir /d --token-file /t` is a clap error. `user rotate laptop --identity-dir /d` parses.

- [ ] **Step 3: Run them**

Run: `cargo test -p hades-cli --bin hades commands::user`
Expected: FAIL to compile, `user_certs` not found.

- [ ] **Step 4: Implement**, then add to the documents: the `--identity-dir` and `--endpoint-cert` flags in the user setup runbook, the folder's four files, the order of a rotation (rotate, carry the folder, restart, point the client at it), and the one limit: a daemon that restarts by itself before the folder is carried makes the new pair live early.

- [ ] **Step 5: Run the gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: all three pass with no warnings.

- [ ] **Step 6: Commit**

```bash
git add Cargo.toml crates/hades-cli docs/mcp-deployment.md deploy/systemd/README.md CHANGELOG.md
git commit -m "Let hades user issue and rotate a client certificate (g9)"
```

---

### Task 8: The front end presents its certificate (depends on Task 7 of g13's first step)

A reviewer can accept this alone: one function that reads two files, and its tests. It is written against the g13 plan as read at `da89497`, where the front end's MCP client is planned and not built. Its first step is to read what landed. Its proof is local: a TLS listener that the test opens on loopback.

`hades-frontend` depends on no other HADES crate. So this task shares no code with Tasks 1 to 7. It shares the file names of the identity folder and nothing else.

**Files:**
- Modify: `crates/hades-frontend/src/mcp_client.rs` (`client_identity`, and its tests)
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes, from g13's Task 7: `Identity`, `ClientIdentity { chain, key }`, `load_identity(dir)`, `tls_config(identity)`, and the seam `fn client_identity(dir: &Path) -> anyhow::Result<Option<ClientIdentity>>`, which returns `Ok(None)` there. `tls_config` already ends its builder with `with_client_auth_cert` when the identity holds a certificate.
- `client_identity` after this task:

| The folder holds | Result |
|---|---|
| neither `client.crt` nor `client.key` | `Ok(None)`. The client presents no certificate. |
| both | `Ok(Some(..))`: every certificate in `client.crt`, in order, and the key in `client.key` |
| one and not the other | an error: `{dir} holds {one} and not {other}. A client certificate needs both files` |
| a `client.key` that is not a regular file, or that group or others can read | an error, with the text `load_identity` has for the token file: `{file} is readable by other users (mode {mode}), and the mode it needs is 0600` |
| a `client.crt` with no certificate, or a `client.key` with no usable key | an error that names the file and none of its content |

- No error and no debug output holds a byte of the key.
- The front end's check of the endpoint is g13's Task 7. The g9 design sets two rules for it (5.2). If the landed client lacks either, this task adds it:
  - Every certificate in `endpoint.crt` is a pin, not only the first.
  - A test named `a_server_without_the_key_of_the_pinned_certificate_is_refused`: the test listener presents the pinned certificate and signs with another key, through a `ResolvesServerCert` that returns a `CertifiedKey` built from the two. `connect` fails. The scratch program showed the error is `BadSignature`, and that a check without the signature step lets this server in.

- [ ] **Step 1: Read the landed client** and bring the names above in line with it.

- [ ] **Step 2: Write the failing tests** in `mcp_client::tests`. The test listener asks for a client certificate, accepts any, checks its handshake signature, and keeps the bytes of the one it saw. That is a test-only verifier of about twenty lines, since this crate cannot use `ListedClientCerts`.

  - `the_client_presents_the_certificate_in_its_folder`: the listener saw exactly the certificate in `client.crt`, and the call worked.
  - `a_folder_with_no_certificate_presents_none`: the listener saw none, and the call worked. This replaces g13's `the_seam_reads_no_client_certificate_yet`.
  - `one_certificate_file_without_the_other_stops_the_start`: each way round. The message names both files.
  - `a_key_file_others_can_read_is_refused`: mode 0640 and mode 0604 are refused with the text above. Mode 0600 loads.
  - `the_key_is_in_no_debug_output_and_no_error`: the `Debug` text of `Identity`, and the text of every error these tests produce, hold no line of the key file.
  - `a_listener_that_requires_a_certificate_refuses_a_folder_without_one`: `connect` returns an error, because `connect` makes the first call. No tool call reached the listener.
  - The two tests for the endpoint check above, where the landed client lacks them.

- [ ] **Step 3: Run them**

Run: `cargo test -p hades-frontend --bin hades-viewer mcp_client::`
Expected: FAIL. `the_client_presents_the_certificate_in_its_folder` sees no certificate.

- [ ] **Step 4: Implement** `client_identity`.

- [ ] **Step 5: Run the gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: all three pass with no warnings.

- [ ] **Step 6: Commit**

```bash
git add crates/hades-frontend/src/mcp_client.rs CHANGELOG.md
git commit -m "Present the client certificate from the front end's identity folder (g9)"
```

---

## After the last task

Tasks 1 to 6 can go up as one pull request before s35 and g13's first step land. Tasks 7 and 8 are one pull request each, after the step each depends on.

`CLAUDE.md` needs no change for this step. A search of it finds no mention of the clients file, TLS, a bearer token or a client certificate. Its lines 79 to 81 say authority comes from the transport and never from request bytes. A certificate proven in the handshake is a fact of the transport, so that sentence still holds.

The pull request body carries these notes for the later steps of g9:

- The endpoint's own certificate does not change. The front end pins it (design 5.2), and g13's first step builds that check.
- The deployed backend sets `--mcp-require-client-certs` only in step 4, once the viewer and Claude Code each connect with a certificate.
- `scripts/check_mcp_workflow.py` and `scripts/check_retrieval_eval.py` reach the endpoint with a token and present no certificate (`check_mcp_workflow.py:58`). They keep working while their entry lists none and the flag is off. Step 4 teaches them to present one.
- The front end's client and the endpoint's check meet for the first time on a real endpoint in the deploy. Until then each is tested against a listener in its own crate.

## Calls of mine

Each can be overruled before the task is built.

1. **Three policies, as one enum.** "Required with nothing listed" then cannot be written.
2. **The check lives in its own file,** `mcp_client_certs.rs`, not in `mcp_tls.rs`. A reviewer of the security code reads one short file.
3. **An unlisted certificate is logged at debug, a mismatch after a good token or a listed key at warn.** A stranger can cause the first and not the second.
4. **A request with no connection fact counts as no certificate.** The other way is to refuse it, which would put the fact into several hundred `oneshot` tests. One test over real TLS proves the fact is there.
5. **`Refused` is a type.** The log line is its text, so the rule "no token in a log" is kept by what the type can hold.
6. **No test captures log output.** The repository has no such helper today, and the type above makes one unneeded.
7. **A token-only rotation is refused for an entry with a certificate.** One way to rotate.
8. **`transfer --new` gets no `--identity-dir`.** `rotate --identity-dir` covers it, and Task 7 stays small.
9. **The seam is filled here, not in the viewer step.** The mapper from g13 runs before the viewer does, and it must present a certificate as soon as its entry lists one.

## Decisions for the owner

**Where a client's private key is made.** Under the pick `both`, a client needs its key and its token. Today the token is made on the backend host and carried to the user's machine. The key can be made there too and carried in the same folder, or it can be made on the user's machine and never leave it. This decides Task 7 only. Tasks 1 to 6 and Task 8 are the same either way, and an operator can list a certificate by hand after Task 6 in both.

```decision g9s1-key-origin
question: Where is a client's private key made?
options:
- backend-makes-folder: hades user makes the key, the certificate and the token on the backend host and writes one folder to carry. One trip, like the token today. It costs the key crossing between machines beside the token, and rcgen with four more crates becoming part of the hades binary.
- client-makes-key: The key is made on the user's machine and never leaves it. hades user is given the certificate file and records its fingerprint. A carried token is then useless alone, and the hades binary gains no crate. It costs two trips, and the user runs one openssl command until the viewer can make a certificate.
recommend: backend-makes-folder
about: s23
```

With `client-makes-key`, Task 7 shrinks: `user_certs.rs`, the key and the `rcgen` move go away. `add` and `rotate` take `--client-cert <FILE>` beside `--token-file`, read the certificate, and write its fingerprint and an end date of 825 days from that day.

## Not verified

- **What was compiled and run.** One scratch program outside the repository, built with `cargo build --offline` against a copy of this worktree's `Cargo.lock`. It holds the check of Task 2, both `Connected` impls and the `serve_on` bound of Task 4, the two lines of Task 3, and a front end check as the design's 5.2 has it. It ran every row of "What each case looks like" but the three HTTP rows, forty times, with the same result each time. Nothing in the repository was compiled, and no test in this plan was run.
- **The HTTP half.** `authorize`, `Refused` and the `require_bearer` change were not compiled. That hyper serves two requests sent one after the other on one connection, as `one_connection_cannot_carry_a_second_entrys_token` needs, is from memory.
- **`serde_yaml` and an unquoted date.** That it reads `cert_not_after: 2029-03-28` as a string is from memory. The first test of Task 1 shows it.
- **The by-hand certificate through the check.** The `openssl` commands in Task 6 were run, and the two fingerprint forms agree. That certificate was not sent through the scratch program. The scratch program's certificates came from `rcgen`.
- **Claude Code.** One trial on 2026-12-24, version 2.1.358: it presented its certificate to an HTTPS MCP server that asked for one and did not require it. Not tried: a server that requires one, a whole session with tool calls, and a server that names no authority in its request. Task 6, step 3 tries all three.
- **The daemon without a database.** Task 6, step 3 assumes `hades daemon` starts and lists its tools with no reachable ArangoDB. `run_inner` builds the pool and only warns (`daemon.rs:361-364`). I did not start one.
- **s35.** Task 7 is written against a plan, and two of its files. The step machine of `user add`, `ClientsDoc` and `Fx` are not built. The names can change.
- **g13's first step.** Task 8 is written against Task 7 of that plan at `da89497`. None of it is built, and that plan is being revised. It pins the first certificate in `endpoint.crt` and has no test for a server without the key. The g9 design asks for both, and Task 8 adds what is missing.
- **The two halves together.** The scratch program ran the endpoint's check and the front end's check, each with a standard peer. It did not run them against each other.
- **The `rcgen` calls of Task 7.** `generate_for`, `PKCS_ECDSA_P256_SHA256`, `IsCa`, `ExtendedKeyUsagePurpose::ClientAuth` and `date_time_ymd` were read in the 0.14.12 source. A certificate with no alternative name was not made.
- **The design.** This plan follows the g9 design at `1cba4ca`. The owner picked its four choices. Its revised text is not approved, and g8's shape for an agent entry is still being revised.

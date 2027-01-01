//! MCP streamable-HTTP endpoint for the trusted LAN (#155).
//!
//! Serves a curated agent-tier tool surface over the Model Context
//! Protocol so remote agent sessions consume HADES without a local
//! binary. Every tool call is serialized to the daemon frame format and
//! routed through [`hades_core::service::handle_request`] under
//! [`ConnectionPolicy::agent_only`] — the identical parse/authorize/
//! dispatch path the Unix socket uses, with the network transport's tier
//! ceiling. No tool here can reach an Admin-tier command even if one
//! were mounted by mistake.
//!
//! Security boundary (per #155, s11): HTTPS only, explicit bind to a
//! loopback or RFC1918 address only, and one credential per client from the
//! clients file ([`super::mcp_clients`]). The credential a request presents
//! decides its tier, at or below the endpoint's flags, and its caller name,
//! which every log line of the request carries. Startup fails closed when the
//! clients file is missing, empty or names a tier the endpoint cannot grant.
//! ArangoDB ACLs on the `hades` user remain the authoritative per-database
//! write gate.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::Router;
use axum::extract::connect_info::{ConnectInfo, Connected};
use axum::extract::{Request, State};
use axum::http::request::Parts;
use axum::http::{StatusCode, Version, header::AUTHORIZATION};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::serve::IncomingStream;
use futures::future::{BoxFuture, FutureExt};
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::tool::Extension;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock, ProtocolVersion, ServerCapabilities, ServerConfig,
};
use rmcp::transport::streamable_http_server::session::never::NeverSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData as McpError, ServerHandler, tool, tool_handler, tool_router};
use tokio::sync::{RwLock, Semaphore};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use hades_core::config::HadesConfig;
use hades_core::db::ArangoPool;
use hades_core::db::search_filter::Filter;
use hades_core::db::vector_rank::Ranking;
use hades_core::dispatch::{
    DaemonCommand, DaemonResponse, DbCountParams, DbCreateDatabaseParams, DbFigureParams,
    DbGetParams, DbGraphNeighborsParams, DbGraphTraverseParams, DbListParams, DbSchemaInitParams,
    IngestStartParams, IngestStatusParams, KgAddEdgeParams, KgAddNodeParams, KgCreateParams,
    OrientParams, SmellReportParams, TaskCreateParams, TaskListParams, TaskShowParams,
    TaskUpdateParams,
};
use hades_core::home::files::UserFiles;
use hades_core::service::{self, ConnectionPolicy};
#[cfg(test)]
use hades_core::service::{DatabaseScope, WorkspaceGrant};
use hades_core::workspace::{
    CallerRole, DecideOp, DecideRequest, Draft, DraftLink, DraftStatement, EntryKind, NewEntry,
    ProposalStatus, ReadOp, ReadRequest, WriteOp, WriteRequest,
};

use super::mcp_accounts::{Account, AccountSet};
use super::mcp_client_certs::{CertFingerprint, PeerCertificate};
#[cfg(test)]
use super::mcp_clients::ClientTier;
use super::mcp_clients::{ClientSet, policy_for};
use super::mcp_user_files::UserFilesRoot;

/// Per-request execution timeout — matches the Unix daemon transport.
pub(super) const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum request body size (16 MiB, matching the daemon protocol limit).
const MAX_BODY: usize = 16 * 1024 * 1024;
/// Largest serialized tool result the endpoint will send (2 MiB). It covers
/// tool results returned through `HadesMcpServer::run` only, not every server
/// message as the retired session layer did; the other results (`tools/list`,
/// `server/discover`, `initialize`) are fixed and small. The transport answers
/// with plain JSON, so a response is buffered whole in memory and again in
/// each socket queue until a slow reader drains it; with up to 64 calls in
/// flight, an unbounded result would let one client pin gigabytes. The value
/// is the limit the session layer enforced, kept so clients see no change. It
/// is not a measured figure for this transport: the opt-in memory benchmark
/// defaults to 1 MiB results and accepts nothing at or above this bound.
const MAX_RESPONSE: usize = 2 * 1024 * 1024;

/// A `Write` sink that counts bytes and fails once past a budget, so
/// measuring a result never allocates the oversized buffer it is guarding.
struct ByteBudget(usize);

impl std::io::Write for ByteBudget {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(bytes.len())
            .ok_or_else(|| std::io::Error::other("response over budget"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Refuse a tool result whose serialized form exceeds [`MAX_RESPONSE`]. The
/// id is attached by rmcp from the request, so the error carries the
/// original request id on the wire.
fn bound_response(result: CallToolResult) -> Result<CallToolResult, McpError> {
    if serde_json::to_writer(ByteBudget(MAX_RESPONSE), &result).is_err() {
        return Err(McpError::internal_error(
            "MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB",
            None,
        ));
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Credentials
// ---------------------------------------------------------------------------

/// Each accepted client with the policy its requests run under, resolved once
/// at startup so every tier error is raised before the listener opens (s11).
pub struct ClientPolicies {
    clients: ClientSet,
    /// Each client's policy, default database and account, keyed by client name.
    authorities: HashMap<String, Authority>,
    endpoint: ConnectionPolicy,
}

impl ClientPolicies {
    /// Resolve every client in `clients` against the endpoint's policy and its
    /// login in `accounts`. `files` holds the users' kept copies, when the
    /// endpoint keeps any (g13 step 2).
    pub fn new(
        clients: ClientSet,
        accounts: &AccountSet,
        endpoint: &ConnectionPolicy,
        files: Option<&UserFilesRoot>,
    ) -> Result<Self> {
        let owned = account_databases(&clients);
        let authorities = clients
            .clients()
            .iter()
            .map(|client| {
                // `None` in `Authority.account` means the shared login, so a
                // client that names an account must never end up with it: that
                // would read as `hades` without a word (s34). Checked here,
                // where the authority is built, whatever the caller passed.
                let account = match (&client.agent_of, &client.arango_user) {
                    // An agent runs as its user (g8), so the login must be the
                    // one of that entry's account.
                    (Some(user), _) => {
                        let login = clients
                            .clients()
                            .iter()
                            .find(|c| c.name == *user)
                            .and_then(|c| c.arango_user.as_deref());
                        let account = accounts
                            .for_client(&client.name)
                            .filter(|account| login == Some(account.user.as_str()));
                        Some(account.with_context(|| {
                            format!(
                                "MCP client '{}' is an agent of '{user}', but no login was \
                                 loaded for that user's account",
                                client.name
                            )
                        })?)
                    }
                    (None, Some(user)) => {
                        let account = accounts
                            .for_client(&client.name)
                            .filter(|account| account.user == *user);
                        Some(account.with_context(|| {
                            format!(
                                "MCP client '{}' has an arango_user, but no login was loaded \
                                 for its account",
                                client.name
                            )
                        })?)
                    }
                    (None, None) => None,
                };
                let mut policy = policy_for(endpoint, client, files)?;
                // An account client and its agents are held to its own name by
                // their scope. Every other client is told which names are
                // taken, so it cannot create a user's database on the shared
                // login (g7, s34, g8).
                if client.user().is_none() {
                    policy.reserved_databases = owned.clone();
                }
                let authority = Authority {
                    policy,
                    default_db: client.default_db.clone(),
                    account,
                };
                Ok((client.name.clone(), authority))
            })
            .collect::<Result<_>>()?;
        let mut endpoint = endpoint.clone();
        if let Some(files) = files {
            endpoint.closed_dir = Some(files.dir().to_owned());
        }
        Ok(Self {
            clients,
            authorities,
            endpoint,
        })
    }

    /// One client named `test`, token `token`, dispatching `policy` with its
    /// caller set. For tests that need any authenticated request.
    #[cfg(test)]
    pub(crate) fn single(token: &str, policy: ConnectionPolicy) -> Self {
        let mut policy = policy;
        policy.caller = Some("test".into());
        Self {
            clients: ClientSet::from_entries(vec![("test".into(), ClientTier::Read, token.into())]),
            authorities: HashMap::from([(
                "test".to_string(),
                Authority {
                    policy: policy.clone(),
                    default_db: None,
                    account: None,
                },
            )]),
            endpoint: policy,
        }
    }

    /// The authority (policy, default database and account) of the client
    /// whose token is `presented`, when `certificate`, the one the connection
    /// proved, selects the same clients file entry (g9). An entry that lists a
    /// certificate needs it, and one that lists none works only without one.
    pub(crate) fn authorize(
        &self,
        presented: &str,
        certificate: Option<&CertFingerprint>,
    ) -> Result<Authority, Refused> {
        let Some(client) = self.clients.authenticate(presented) else {
            let holder = certificate.and_then(|cert| self.clients.by_cert(cert));
            return Err(Refused::UnknownToken {
                certificate_of: holder.map(|c| c.name.clone()),
            });
        };
        let name = client.name.clone();
        match (client.cert.as_ref(), certificate) {
            (None, None) => {}
            (Some(listed), Some(proved)) if listed == proved => {}
            (Some(_), None) => return Err(Refused::CertificateMissing { client: name }),
            (Some(_), Some(proved)) => {
                return Err(Refused::CertificateOfAnother {
                    client: name,
                    presented: *proved,
                });
            }
            (None, Some(proved)) => {
                return Err(Refused::CertificateNotListed {
                    client: name,
                    presented: *proved,
                });
            }
        }
        // `new` resolved an authority for every client, so this always finds
        // one. If it ever did not, the request is refused, as before g9.
        self.authorities
            .get(&name)
            .cloned()
            .ok_or(Refused::UnknownToken {
                certificate_of: None,
            })
    }

    /// The client names, in file order, for the startup log.
    pub fn names(&self) -> Vec<&str> {
        self.clients
            .clients()
            .iter()
            .map(|c| c.name.as_str())
            .collect()
    }

    /// The databases that belong to a client with an account (g7), which
    /// `PoolCache` serves to nobody but that client and its agents (g8).
    pub fn owned_databases(&self) -> Vec<String> {
        account_databases(&self.clients)
    }

    /// Each client that has a folder for uploaded files, with that folder, in
    /// file order (g13 step 2). An agent sees its user's folder, which is named
    /// once, with the user.
    pub fn user_files(&self) -> Vec<(String, UserFiles)> {
        self.names()
            .into_iter()
            .filter_map(|name| {
                let policy = &self.authorities.get(name)?.policy;
                if policy.role == CallerRole::Agent {
                    return None;
                }
                Some((name.to_owned(), policy.user_files.clone()?))
            })
            .collect()
    }

    /// Each folder of [`user_files`](Self::user_files) with a pool on its user's
    /// database, under that user's own login (g13 step 2). Which rows belong to
    /// which folder comes from one entry, as it does for a call.
    ///
    /// An entry whose pool cannot be built is left out, and the log names it.
    pub fn user_pools(&self, config: &HadesConfig) -> Vec<(ArangoPool, UserFiles)> {
        let pool = |(client, files): (String, UserFiles)| {
            let authority = self.authorities.get(&client)?;
            let account = authority.account.as_deref()?;
            let config = config_for(config, authority.default_db.as_deref()?, Some(account));
            match ArangoPool::from_config(&config) {
                Ok(pool) => Some((pool, files)),
                Err(error) => {
                    tracing::warn!(
                        %client, %error,
                        "the client's kept copies are not compared with its home map"
                    );
                    None
                }
            }
        };
        self.user_files().into_iter().filter_map(pool).collect()
    }

    /// The endpoint policy the clients were resolved against, which also
    /// scopes the databases the endpoint serves.
    pub fn endpoint(&self) -> &ConnectionPolicy {
        &self.endpoint
    }
}

/// `base` for the database `name`, under the login of `account` when there is one.
fn config_for(base: &HadesConfig, name: &str, account: Option<&Account>) -> HadesConfig {
    let mut config = base.clone();
    config.apply_cli_overrides(Some(name), None);
    if let Some(account) = account {
        config.database.username = account.user.clone();
        config.database.password = Some(account.password.clone());
    }
    config
}

/// The `default_db` of every client that has an account: the databases that are
/// a user's own (g7).
fn account_databases(clients: &ClientSet) -> Vec<String> {
    clients
        .clients()
        .iter()
        .filter(|c| c.arango_user.is_some())
        .filter_map(|c| c.default_db.clone())
        .collect()
}

/// Why a request was refused at the token check (g9). It holds no token, so
/// its text can go to the log. The client is told none of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refused {
    UnknownToken {
        /// The client whose certificate the connection proved, if it proved one.
        certificate_of: Option<String>,
    },
    CertificateMissing {
        client: String,
    },
    CertificateOfAnother {
        client: String,
        presented: CertFingerprint,
    },
    CertificateNotListed {
        client: String,
        presented: CertFingerprint,
    },
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownToken {
                certificate_of: Some(name),
            } => write!(
                f,
                "a connection that proved the certificate of MCP client '{name}' sent a token \
                 that is no client's"
            ),
            Self::UnknownToken {
                certificate_of: None,
            } => f.write_str("the token is no client's"),
            Self::CertificateMissing { client } => write!(
                f,
                "the token of MCP client '{client}' came with no certificate, and its entry \
                 lists one"
            ),
            Self::CertificateOfAnother { client, presented } => write!(
                f,
                "the token of MCP client '{client}' came with certificate {presented}, and its \
                 entry lists another"
            ),
            Self::CertificateNotListed { client, presented } => write!(
                f,
                "the token of MCP client '{client}' came with certificate {presented}, and its \
                 entry lists none"
            ),
        }
    }
}

/// The one reply to every request that fails the token check, whatever failed,
/// so it cannot tell a caller which half was right (g9).
fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [("www-authenticate", "Bearer")],
        "missing or invalid bearer token\n",
    )
        .into_response()
}

/// Axum middleware: require `Authorization: Bearer <token>` naming a known
/// client, over a connection that proved that client's certificate if its entry
/// lists one (g9), then attach the [`Authority`] that client's requests run
/// under.
///
/// This is the only writer of that extension. Extensions are server-side
/// request state, not headers, so no byte a client sends can supply or widen
/// one. The scheme is matched without regard to case (RFC 9110 section 11.1),
/// and the token after it is compared exactly as sent.
async fn require_bearer(
    State(clients): State<Arc<ClientPolicies>>,
    mut request: Request,
    next: Next,
) -> Response {
    // Written by `serve_on` from the connection's own handshake. A request
    // without it counts as one with no certificate, never as one to let by (g9).
    let certificate = request
        .extensions()
        .get::<ConnectInfo<PeerCertificate>>()
        .and_then(|ConnectInfo(peer)| peer.0);
    let token = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, token)| token);
    let Some(token) = token else {
        return unauthorized();
    };

    match clients.authorize(token, certificate.as_ref()) {
        Ok(authority) => {
            request.extensions_mut().insert(authority);
            next.run(request).await
        }
        Err(refused) => {
            // Any stranger can send a wrong token, and that must not fill the
            // journal. Each other refusal took a real token or a listed key.
            let stranger = Refused::UnknownToken {
                certificate_of: None,
            };
            if refused != stranger {
                tracing::warn!(reason = %refused, "MCP request refused at the token check");
            }
            unauthorized()
        }
    }
}

// ---------------------------------------------------------------------------
// Bind policy
// ---------------------------------------------------------------------------

/// Refuse to serve on anything but a loopback, RFC1918, or IPv6
/// unique-local (fc00::/7) address. The LAN endpoint is plain HTTP with
/// bearer tokens — acceptable only inside the explicitly trusted
/// network, so a public or wildcard bind is a configuration error, not
/// a choice.
pub fn ensure_private_bind(addr: &SocketAddr) -> Result<()> {
    let ip = addr.ip();
    let ok = match ip {
        std::net::IpAddr::V4(v4) => v4.is_loopback() || v4.is_private(),
        // `Ipv6Addr::is_unique_local` is unstable in std; check fc00::/7
        // directly.
        std::net::IpAddr::V6(v6) => v6.is_loopback() || (v6.segments()[0] & 0xfe00) == 0xfc00,
    };
    anyhow::ensure!(
        ok,
        "refusing to bind MCP endpoint to {ip}: bind a loopback, RFC1918, or IPv6 \
         unique-local address explicitly (wildcard and public addresses are not \
         served — see #155 security boundary)"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Per-database pool cache
// ---------------------------------------------------------------------------

/// One database's dispatch context: the config and pool handed to
/// `service::handle_request` for requests targeting that database.
type DbEntry = (Arc<HadesConfig>, Arc<ArangoPool>);

/// What one pool belongs to: the account it logs in as (`None` for the shared
/// login) and its database. The login is part of the key so that a pool built
/// for one can never be handed to another (s34).
type PoolKey = (Option<String>, String);

/// Lazily-built (config, pool) pairs per login and database name, scoped by
/// an explicit allowlist.
///
/// The Unix daemon serves its one configured database; the MCP tools
/// take an optional `db` so one endpoint can serve both the knowledge
/// graph and the task board. The allowlist defaults to the configured
/// database alone — parity with the Unix socket — and widens only via
/// `--mcp-dbs` and, when provisioning is on, to every database whose name
/// matches a provisioning prefix. Without the allowlist, an authenticated LAN
/// agent could read every database the `hades` ArangoDB user can reach,
/// including production research databases. ArangoDB ACLs remain the only
/// write gate, and only where the operator has restricted them; the allowlist
/// scopes remote *reads*.
///
/// All of that is for clients on the shared login. A client with an account
/// (g7) gets its own database under its own login and nothing else, so the
/// allowlist, the endpoint default and the prefixes are never read for it.
struct PoolCache {
    base_config: HadesConfig,
    default_db: String,
    allowed: std::collections::HashSet<String>,
    /// Name prefixes a provisioned endpoint may also serve.
    ///
    /// A database this endpoint just created is not on `--mcp-dbs`, so without
    /// this the client could create `bident_v5` and then be told it is not
    /// served. Empty for a non-provisioned endpoint, which leaves the allowlist
    /// exactly as it was.
    provision_prefixes: Vec<String>,
    /// Databases that belong to a client with an account. Refused to every
    /// client on the shared login, whatever else would serve them (s34).
    owned: std::collections::HashSet<String>,
    pools: RwLock<HashMap<PoolKey, DbEntry>>,
}

impl PoolCache {
    fn new(
        base_config: HadesConfig,
        extra_dbs: &[String],
        provision_prefixes: Vec<String>,
    ) -> Result<Self> {
        let default_db = base_config
            .database
            .name
            .clone()
            .context("MCP endpoint requires a configured default database")?;
        let mut allowed: std::collections::HashSet<String> = extra_dbs.iter().cloned().collect();
        allowed.insert(default_db.clone());
        for name in &allowed {
            anyhow::ensure!(
                is_valid_db_name(name),
                "invalid database name '{name}' in MCP allowlist: \
                 expected [A-Za-z0-9_-], max 64 chars"
            );
        }
        Ok(Self {
            base_config,
            default_db,
            allowed,
            provision_prefixes,
            owned: std::collections::HashSet::new(),
            pools: RwLock::new(HashMap::new()),
        })
    }

    /// The same cache with `owned` refused to every client on the shared login.
    ///
    /// ArangoDB's `none` grant for that login is the wall around a user's
    /// database, but an operator sets it by hand, so this is a second layer
    /// for the time it is missing (s34).
    fn with_owned(mut self, owned: impl IntoIterator<Item = String>) -> Self {
        self.owned = owned.into_iter().collect();
        self
    }

    /// The pool for `target`. Which database the caller may have is decided on
    /// every call before the pool cache is read: a pool built for one client
    /// must not open its database to another (s30).
    async fn entry_for(&self, target: &DbTarget) -> Result<DbEntry, String> {
        let account = target.account.as_deref();
        let name = match account {
            Some(_) => Self::held_name(target)?,
            None => self.served_name(target)?,
        };
        // A name that only matches a provisionable prefix is chosen by the
        // caller, so a pool kept for it would let the cache grow without end.
        // Such a pool serves this one call. Building it does no I/O.
        let keep = account.is_some()
            || self.allowed.contains(name)
            || target.client_default.as_deref() == Some(name);
        if !keep {
            return self.open(name, None);
        }
        let key: PoolKey = (account.map(|a| a.user.clone()), name.to_string());
        if let Some(entry) = self.pools.read().await.get(&key) {
            return Ok(entry.clone());
        }
        // Re-check under the write lock so concurrent first-hits for the
        // same login and database build one pool, not two.
        let mut pools = self.pools.write().await;
        if let Some(entry) = pools.get(&key) {
            return Ok(entry.clone());
        }
        let entry = self.open(name, account)?;
        pools.insert(key, entry.clone());
        Ok(entry)
    }

    fn open(&self, name: &str, account: Option<&Account>) -> Result<DbEntry, String> {
        let config = config_for(&self.base_config, name, account);
        let pool = ArangoPool::from_config(&config)
            .map_err(|e| format!("failed to open database '{name}': {e}"))?;
        Ok((Arc::new(config), Arc::new(pool)))
    }

    /// The context `db.create_database` runs in on the shared login. Its
    /// handler takes the connection settings and the login from the config and
    /// sets the name to `_system` itself, so that is the name given here: no
    /// served database is involved, and an owned endpoint default does not
    /// block an unrelated name (s34). The name being created is checked by the
    /// service layer. Not cached, so no later call can be handed this pool.
    fn creation_entry(&self) -> Result<DbEntry, String> {
        let mut config = self.base_config.clone();
        config.apply_cli_overrides(Some("_system"), None);
        let pool = ArangoPool::from_config(&config)
            .map_err(|e| format!("failed to open a connection to create a database: {e}"))?;
        Ok((Arc::new(config), Arc::new(pool)))
    }

    /// The database of a client with an account: its own, or a refusal (g7).
    /// It takes no `self`, so nothing the endpoint serves can widen it.
    fn held_name(target: &DbTarget) -> Result<&str, String> {
        let Some(own) = target.client_default.as_deref() else {
            return Err("this client holds no database".to_string());
        };
        match target.named.as_deref() {
            Some(name) if name != own => Err(format!(
                "database '{name}' is not held for this client (held: {own})"
            )),
            _ => Ok(own),
        }
    }

    /// The database of a client on the shared login: the one the call named,
    /// else the client's default, else the endpoint's own (s30), except for a
    /// call that takes no endpoint default (g9 step 2). A client's default is
    /// served to that client only, and an owned database to none of these
    /// clients (s34).
    fn served_name<'a>(&'a self, target: &'a DbTarget) -> Result<&'a str, String> {
        let own = target.client_default.as_deref();
        let name = match target.named.as_deref().or(own) {
            Some(name) => name,
            None if target.no_endpoint_default => {
                return Err(format!(
                    "this credential has no database of its own, and a reading call runs \
                     only against a named one: `db` was empty (served: {}){}",
                    self.served_list(None),
                    self.prefix_hint()
                ));
            }
            None => &self.default_db,
        };
        if !is_valid_db_name(name) {
            return Err(format!(
                "invalid database name '{name}': expected [A-Za-z0-9_-], max 64 chars"
            ));
        }
        let provisionable = self
            .provision_prefixes
            .iter()
            .any(|prefix| name.starts_with(prefix));
        let served = self.allowed.contains(name) || own == Some(name) || provisionable;
        if served && !self.owned.contains(name) {
            return Ok(name);
        }
        Err(format!(
            "database '{name}' is not served by this endpoint (served: {}); \
             add it to --mcp-dbs on the daemon to expose it{}",
            self.served_list(own),
            self.prefix_hint()
        ))
    }

    /// What a client with the default `own` can read by name: the endpoint's
    /// set plus that default, less every owned database. Another client's
    /// default is listed only when it is one of those, so a refusal never
    /// reveals one this client cannot read (s30). Both refusals of
    /// [`Self::served_name`] list from here.
    fn served_list(&self, own: Option<&str>) -> String {
        let mut served: Vec<&str> = self.allowed.iter().map(String::as_str).collect();
        served.extend(own);
        served.retain(|name| !self.owned.contains(*name));
        served.sort_unstable();
        served.dedup();
        served.join(", ")
    }

    /// The end of a refusal on an endpoint with provisionable prefixes, which
    /// also serves names that are in no list.
    fn prefix_hint(&self) -> String {
        if self.provision_prefixes.is_empty() {
            return String::new();
        }
        format!(
            ", or name it with one of the provisionable prefixes: {}",
            self.provision_prefixes.join(", ")
        )
    }
}

// ---------------------------------------------------------------------------
// Authority and dispatch
// ---------------------------------------------------------------------------

/// The authority one request runs under, carried as an HTTP request extension.
///
/// Stateless mode has no session to pin a policy to, so each request carries
/// its own. It is written only by [`require_bearer`] and read by
/// [`HadesMcpServer::run`]; the body, `_meta` and headers never feed it.
#[derive(Clone)]
pub(crate) struct Authority {
    pub policy: ConnectionPolicy,
    /// The client's own default database from the clients file (s30), read
    /// only from there, so no request byte can choose or widen it.
    pub default_db: Option<String>,
    /// The ArangoDB login the client's calls run as (s34). `None` is the
    /// shared login, and only for a client whose entry names neither an account
    /// nor a user it is an agent of (g8).
    pub account: Option<Arc<Account>>,
}

/// The database one call targets: the one it named, and the calling client's
/// default, which serves when it names none and is readable by that client
/// only (s30). With an account, that default is the only database the call can
/// have, and it runs as the account (s34). Resolved by `PoolCache::entry_for`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct DbTarget {
    pub named: Option<String>,
    pub client_default: Option<String>,
    pub account: Option<Arc<Account>>,
    /// The endpoint's own database is not a fallback for this call (g9 step 2).
    pub no_endpoint_default: bool,
}

/// Why a dispatch produced no daemon response.
#[derive(Debug)]
pub(crate) enum DispatchError {
    /// The pool lookup refused the target database. Carries the message
    /// `PoolCache::entry_for` wrote, which names what is served, or for a
    /// client with an account what it holds (s34).
    Refused(String),
}

/// What `run` hands a serialized command to.
///
/// The production implementation is [`ArangoDispatcher`]. The seam exists so
/// protocol tests can record the policy and frame a call produced without an
/// ArangoDB behind them.
pub(crate) trait Dispatcher: Send + Sync + 'static {
    fn dispatch(
        &self,
        target: DbTarget,
        policy: ConnectionPolicy,
        payload: Vec<u8>,
    ) -> BoxFuture<'static, Result<DaemonResponse, DispatchError>>;

    /// [`Self::dispatch`] for `db.create_database` alone, the one command that
    /// is not about a database this endpoint serves (s34).
    fn dispatch_creation(
        &self,
        target: DbTarget,
        policy: ConnectionPolicy,
        payload: Vec<u8>,
    ) -> BoxFuture<'static, Result<DaemonResponse, DispatchError>> {
        self.dispatch(target, policy, payload)
    }
}

/// Resolves the database through the pool cache and runs the frame through
/// the shared service layer, the same parse/authorize/dispatch path as the
/// Unix socket.
struct ArangoDispatcher {
    pools: Arc<PoolCache>,
}

impl Dispatcher for ArangoDispatcher {
    fn dispatch(
        &self,
        target: DbTarget,
        policy: ConnectionPolicy,
        payload: Vec<u8>,
    ) -> BoxFuture<'static, Result<DaemonResponse, DispatchError>> {
        let pools = self.pools.clone();
        async move {
            let (config, pool) = pools
                .entry_for(&target)
                .await
                .map_err(DispatchError::Refused)?;
            Ok(service::handle_request(&pool, &config, policy, &payload, REQUEST_TIMEOUT).await)
        }
        .boxed()
    }

    fn dispatch_creation(
        &self,
        target: DbTarget,
        policy: ConnectionPolicy,
        payload: Vec<u8>,
    ) -> BoxFuture<'static, Result<DaemonResponse, DispatchError>> {
        // A client with an account keeps its own context: it creates nothing,
        // and must not get one on the shared login on the way to that refusal.
        if target.account.is_some() {
            return self.dispatch(target, policy, payload);
        }
        let pools = self.pools.clone();
        async move {
            let (config, pool) = pools.creation_entry().map_err(DispatchError::Refused)?;
            Ok(service::handle_request(&pool, &config, policy, &payload, REQUEST_TIMEOUT).await)
        }
        .boxed()
    }
}

// ---------------------------------------------------------------------------
// Dispatch budget and shutdown drain
// ---------------------------------------------------------------------------

/// Dispatches that may run at once, process-wide. It replaces the request
/// budget the retired session layer held. The listener cap and the body permit
/// count connections and unanswered requests; this counts dispatches that have
/// not finished, which outlive a client that hangs up, so it is the limit that
/// stops a disconnect-and-retry loop from piling up work.
pub(crate) const DISPATCH_PERMITS: usize = 64;
/// How long shutdown waits for detached dispatches. Shorter than the 60 s
/// request timeout on purpose: with the 1 s answer grace and 5 s serve wait
/// after it ([`EndpointShutdown::stop`]) and then the ingest-job drain, the
/// daemon still stops inside systemd's default 90 s stop timeout, and the unit
/// sets no `TimeoutStopSec` of its own.
pub(crate) const DRAIN_BOUND: Duration = Duration::from_secs(30);

/// The tool name of each running dispatch, keyed by a per-gate counter.
type RunningTools = HashMap<u64, &'static str>;

/// Admission, tracking and drain for detached dispatches.
///
/// rmcp cancels a stateless request's token when its client disconnects
/// (rmcp #857). In 3.14 that is cooperative and these tools never read the
/// token, but a tool that did, or an rmcp that drops the handler instead,
/// would stop a write part way. The Unix transport never cancels, and an agent
/// that gives up on a slow write must not leave it half done. So each dispatch
/// runs on its own task, owned by this gate rather than by the request, and
/// shutdown waits for it.
#[derive(Clone)]
pub struct DispatchGate {
    permits: Arc<Semaphore>,
    /// The permit count, kept for the busy message: `Semaphore` reports only
    /// what is available.
    capacity: usize,
    tracker: TaskTracker,
    admitting: Arc<AtomicBool>,
    /// Tool name of every running dispatch, so a drain that runs out of time
    /// can say what it left behind. Keyed by `next_id`, since two dispatches
    /// of the same tool are two entries.
    running: Arc<Mutex<RunningTools>>,
    next_id: Arc<AtomicU64>,
}

/// One entry in [`DispatchGate::running`], removed when the dispatch task
/// ends or is dropped, however that happens.
struct RunningEntry {
    running: Arc<Mutex<RunningTools>>,
    id: u64,
}

impl Drop for RunningEntry {
    fn drop(&mut self) {
        lock_running(&self.running).remove(&self.id);
    }
}

/// The registry is only ever held for one insert, remove or copy, so a
/// poisoned lock still holds a consistent map; keep using it rather than
/// panicking inside a `Drop`.
fn lock_running(running: &Mutex<RunningTools>) -> std::sync::MutexGuard<'_, RunningTools> {
    running
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl DispatchGate {
    pub fn new(permits: usize) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(permits)),
            capacity: permits,
            tracker: TaskTracker::new(),
            admitting: Arc::new(AtomicBool::new(true)),
            running: Arc::new(Mutex::new(HashMap::new())),
            next_id: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Refuse every later call with `MCP_SHUTTING_DOWN`. Flipped as soon as
    /// shutdown is requested ([`stop_admitting_when`]) and again, harmlessly,
    /// before the listener stops, so no call is admitted that the drain would
    /// then have to wait for. Idempotent: there is no way back to admitting.
    pub fn stop_admitting(&self) {
        self.admitting.store(false, Ordering::SeqCst);
    }

    fn admitting(&self) -> bool {
        self.admitting.load(Ordering::SeqCst)
    }

    fn register(&self, tool: &'static str) -> RunningEntry {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        lock_running(&self.running).insert(id, tool);
        RunningEntry {
            running: self.running.clone(),
            id,
        }
    }

    /// Wait up to `bound` for every dispatch to end and return the tools
    /// still running, sorted (empty when the drain completed). On timeout,
    /// log one `warn` naming the count and each running tool: the runtime
    /// drops those tasks when the daemon exits, cutting each short as its own
    /// timeout would, and the log is how an operator knows to check what it
    /// was writing. The names are returned as well as logged so tests assert
    /// on them directly: a test that captures the `warn` through a scoped
    /// subscriber races tracing's callsite-interest cache against any other
    /// test reaching the same callsite first (failed once in CI on PR 265).
    pub async fn drain(&self, bound: Duration) -> Vec<&'static str> {
        self.tracker.close();
        if tokio::time::timeout(bound, self.tracker.wait())
            .await
            .is_ok()
        {
            return Vec::new();
        }
        let mut tools: Vec<&'static str> = lock_running(&self.running).values().copied().collect();
        tools.sort_unstable();
        tracing::warn!(
            still_running = tools.len(),
            tools = ?tools,
            bound_secs = bound.as_secs_f64(),
            "MCP dispatches still running after the shutdown drain bound"
        );
        tools
    }
}

/// Stop `gate` admitting as soon as `requested` resolves.
///
/// The daemon stops the MCP endpoint only after its Unix listener has shut
/// down. Since g9 step 2 the listener waits for nothing there: it leaves its
/// accept loop and removes its socket file, and connections still open run
/// detached. The window is short but not empty, and a call admitted in it
/// would start a dispatch the drain then has to wait for. So admission follows
/// the request itself, and stays right if the listener ever has something to
/// wait for again. [`EndpointShutdown::stop`] flips it again later, which is
/// harmless.
pub fn stop_admitting_when(
    gate: DispatchGate,
    requested: impl std::future::Future<Output = ()> + Send + 'static,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        requested.await;
        gate.stop_admitting();
    })
}

/// How long shutdown waits for the serve task once the rmcp token is
/// cancelled. Every request still open has then just been answered, so this
/// covers only writing those answers out.
pub(crate) const SERVE_STOP_BOUND: Duration = Duration::from_secs(5);

/// Everything stopping the endpoint needs: the gate and two tokens, which must
/// stay separate (ruling R7).
///
/// axum and rmcp each watch a token, and cancelling them together cut every
/// waiting call short: rmcp answers a request whose handler has not replied
/// with a bodiless plain-text 500 ("empty response") the moment its token is
/// cancelled, while the detached dispatch it was waiting on may still commit
/// during the drain. A client that sent a write would then see a failure over a
/// write that landed. So rmcp gets its own token, not a child of the
/// listener's, and it is cancelled only after the drain.
#[derive(Clone)]
pub struct EndpointShutdown {
    gate: DispatchGate,
    /// Ends axum's accept loop. Requests already on an HTTP/1 connection run
    /// on; the connection closes after its current response.
    listener: CancellationToken,
    /// Ends rmcp's wait on every request still open. Cancelled last.
    rmcp: CancellationToken,
}

impl EndpointShutdown {
    pub fn new(gate: DispatchGate) -> Self {
        Self {
            gate,
            listener: CancellationToken::new(),
            rmcp: CancellationToken::new(),
        }
    }

    pub fn gate(&self) -> &DispatchGate {
        &self.gate
    }

    /// The token handed to [`serve_app`].
    pub fn listener_token(&self) -> CancellationToken {
        self.listener.clone()
    }

    /// The token handed to rmcp through [`build_app`]. Deliberately not a child
    /// of [`Self::listener_token`]; see the type's comment.
    pub fn rmcp_token(&self) -> CancellationToken {
        self.rmcp.clone()
    }

    /// Stop the endpoint whose serve task is `serve` (ruling R7):
    ///
    /// 1. Stop admitting, so a call that arrives now gets `MCP_SHUTTING_DOWN`
    ///    rather than a dispatch the drain would wait for. Usually already done
    ///    when shutdown was first requested ([`stop_admitting_when`]).
    /// 2. Cancel the listener token: axum accepts nothing new, and requests
    ///    already in flight keep their connections.
    /// 3. Drain dispatches for up to `drain_bound`.
    /// 4. Wait up to [`ANSWER_GRACE`] for the serve task with rmcp still
    ///    waiting, so every call whose dispatch ended is answered with its
    ///    result. The drain returns the moment the last dispatch task ends,
    ///    before `run` has handed that result to rmcp, and rmcp's wait is an
    ///    unbiased `select!` against its token: cancelling straight after the
    ///    drain still turned a finished call into a 500.
    /// 5. Cancel the rmcp token. A call whose dispatch is still running gets
    ///    rmcp's plain-text 500, and the dispatch is dropped when the runtime
    ///    exits, which the drain's `warn` names.
    /// 6. Wait up to `serve_bound` for the serve task.
    ///
    /// With the daemon's bounds that is at most 30 s + 1 s + 5 s.
    pub async fn stop(
        &self,
        mut serve: tokio::task::JoinHandle<Result<()>>,
        drain_bound: Duration,
        serve_bound: Duration,
    ) -> Result<()> {
        self.gate.stop_admitting();
        self.listener.cancel();
        // Drain even when serving failed: the dispatches it admitted still run.
        self.gate.drain(drain_bound).await;
        // The serve task ends once every connection has had its answer, which
        // with nothing left running is at once.
        if let Ok(joined) = tokio::time::timeout(ANSWER_GRACE, &mut serve).await {
            self.rmcp.cancel();
            return serve_outcome(joined);
        }
        self.rmcp.cancel();
        match tokio::time::timeout(serve_bound, serve).await {
            Ok(joined) => serve_outcome(joined),
            Err(_) => {
                tracing::warn!(
                    bound_secs = serve_bound.as_secs_f64(),
                    "mcp endpoint did not stop within its bound"
                );
                Ok(())
            }
        }
    }
}

/// How long shutdown keeps rmcp waiting after the drain, for the answers of
/// calls whose dispatches ended to be written out. See [`EndpointShutdown::stop`].
pub(crate) const ANSWER_GRACE: Duration = Duration::from_secs(1);

fn serve_outcome(joined: std::result::Result<Result<()>, tokio::task::JoinError>) -> Result<()> {
    joined.unwrap_or_else(|join_err| {
        tracing::warn!(error = %join_err, "mcp task join error");
        Ok(())
    })
}

/// A refusal the gate issues before dispatch, in the tool-error style every
/// other refusal uses: `isError` with the HADES envelope as its text.
fn gate_refusal(code: &str, message: String) -> Result<CallToolResult, McpError> {
    let text = serde_json::to_string(&DaemonResponse::err(code, message))
        .map_err(|e| McpError::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::error(vec![ContentBlock::text(text)]))
}

pub(crate) fn is_valid_db_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

// ---------------------------------------------------------------------------
// Tool argument schemas
// ---------------------------------------------------------------------------
//
// Thin schemars-typed mirrors of the dispatch param structs. Kept separate
// so hades-core stays schema-free and so each description is written for
// the consuming agent, not the wire format.

/// Shared doc text for the optional `db` field.
macro_rules! db_field_doc {
    () => {
        "Database to run against (default: the database the operator set for this credential, \
         else the endpoint's configured database)"
    };
}

/// Doc text for `db` on the two reading tools, whose default stops short of the
/// endpoint's own database (g9 step 2).
macro_rules! reading_db_field_doc {
    () => {
        "Database holding the readings (default: the database the operator set for this \
         credential). A credential with none names one here: a reading call never falls back \
         to the endpoint's own database."
    };
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct ReadingReadArgs {
    #[schemars(description = reading_db_field_doc!())]
    db: Option<String>,
    session: Option<String>,
    /// context gives bounded focus and decisions; state gives proposal details; export gives history.
    view: Option<String>,
}
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct ReadingProposeArgs {
    #[schemars(description = reading_db_field_doc!())]
    db: Option<String>,
    session: String,
    request_id: String,
    expected_revision: u64,
    /// Attribution label, not a credential: the harness and model identity, when known.
    actor: String,
    /// Example: {"action":"propose","id":"note1","draft":{"title":"A title","note":"A sourced note","is":null,"is_not":null,"standing":"Source status or qualification","highlight":"existing_human_highlight_id","basis":"Why this belongs within the reading boundaries","from":null,"to":null,"relation":null,"inferred":false,"rationale":null}}. The highlight key is named "highlight", not "highlight_id". standing, basis and inferred are required. The other action: {"action":"pins","name":"context","pins":[{"reference":"existing_reference_id","note":"Reason for pinning","seen":false}]}. Only these two actions are permitted.
    action: ReadingAgentAction,
}
/// Publish the actual nested schema so a model need not guess required draft fields.
#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum ReadingAgentAction {
    Propose {
        id: String,
        draft: Box<hades_core::reading::Draft>,
    },
    Pins {
        name: String,
        pins: Vec<hades_core::reading::Pin>,
    },
}
impl From<ReadingAgentAction> for hades_core::reading::Action {
    fn from(value: ReadingAgentAction) -> Self {
        match value {
            ReadingAgentAction::Propose { id, draft } => Self::Propose { id, draft: *draft },
            ReadingAgentAction::Pins { name, pins } => Self::Pins { name, pins },
        }
    }
}
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbOnlyArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct SchemaInitArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Seed ontology name. Only \"empty\" is accepted today: it creates hades_schema with metadata and no edge definitions."
    )]
    seed: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct CreateDatabaseArgs {
    #[schemars(
        description = "Name of the database to create. Must begin with a prefix this endpoint is allowed to provision. No name is accepted from a client with its own database account."
    )]
    name: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct KgCreateArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Graph name: 1–48 ASCII letters, digits, or underscores; start with a letter. Creates NAME_nodes and NAME_edges. The graph can also link to ingested documents and codebase_files."
    )]
    name: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct KgAddNodeArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    graph: String,
    #[schemars(
        description = "Stable node key, 1–128 ASCII letters, digits, underscores, or hyphens"
    )]
    key: String,
    #[schemars(description = "Node properties as a JSON object; system fields are reserved")]
    data: serde_json::Value,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct KgAddEdgeArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    graph: String,
    #[schemars(
        description = "Stable edge key, 1–128 ASCII letters, digits, underscores, or hyphens"
    )]
    key: String,
    #[schemars(
        description = "Existing source vertex as collection/key; authored nodes, documents, and codebase_files are supported"
    )]
    from: String,
    #[schemars(
        description = "Existing target vertex as collection/key; authored nodes, documents, and codebase_files are supported"
    )]
    to: String,
    #[schemars(description = "Edge properties as a JSON object; system fields are reserved")]
    data: serde_json::Value,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct IngestStartArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Directory (or single file) to ingest, as a path on the HADES host. Must lie inside a directory this endpoint is allowed to ingest from. A directory is routed by file extension: code to the analyzers, documents to extraction, both into the same graph."
    )]
    path: String,
    #[schemars(description = "Re-ingest files whose content digest is unchanged. Default false.")]
    force: Option<bool>,
    #[schemars(
        description = "Accept failed semantic requests for a directory ingest (rejected for a single file); enrichment_degraded, an exact failed_request_count, a bounded failed_requests sample and failed_requests_truncated remain in the result. Default false."
    )]
    allow_degraded_enrichment: Option<bool>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct IngestStatusArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Job id returned by ingest_start")]
    job_id: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct OrientArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Optional collection to orient on; omit for a whole-graph overview")]
    collection: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbQueryArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Natural-language query text to search for")]
    text: String,
    #[schemars(
        description = "Collection *profile* to search (`default`, `codebase`) — not an \
                       arbitrary collection name. Omit for `default`."
    )]
    collection: Option<String>,
    #[schemars(description = "Maximum results to return (default 10)")]
    limit: Option<u32>,
    #[schemars(
        description = "Blend vector similarity with keyword term-coverage (the \
                       fraction of distinct query terms present; not BM25 — no term \
                       frequency, IDF, or length normalization). Omitted: hybrid where \
                       the database supports it, plain where it does not. Pass false \
                       for plain vector ranking. hybrid_applied in the response says \
                       which ran"
    )]
    hybrid: Option<bool>,
    // Accepted but not advertised. The cross-encoder it needs does not ship, so
    // the shared handler rejects it and putting it in the schema would hand an
    // agent a schema-legal argument that always errors. Dropping it silently is
    // worse still: a client written against `docs/daemon-protocol.md`, or one
    // holding a schema cached across a daemon upgrade, would send `rerank: true`
    // and get `success` with results it believes were reranked. Passing it
    // through lets the handler answer with its own "use hybrid and/or
    // structural instead" guidance, which is what the CLI does at the argument
    // boundary.
    #[schemars(skip)]
    rerank: Option<bool>,
    #[schemars(description = "Blend in structural (graph-topology) embedding similarity")]
    structural: Option<bool>,
    #[schemars(
        description = "Figures (pictures) to list beside the passages in `figures`, ranked \
                       by image vector against the same query (default 3, max 10, 0 turns \
                       the list off). Each names a `figure_key` and whether its stored rows \
                       carry what `db_figure` needs to check it against its source \
                       (`openable`, with the cause in `not_openable` when they do not); \
                       the list carries no image."
    )]
    figure_limit: Option<u32>,
    #[schemars(
        description = "How the stored vectors are ranked. `auto` (the default) goes through \
                       the collection's vector index where one is ready, and reads every \
                       stored vector where none is. `exact` reads every stored vector: \
                       slower, and refused above 100,000 vectors. An index answer can miss \
                       a row that `exact` returns. `ranking` in the response names which ran \
                       (`index` or `exact`) and `ranking_reason` says why."
    )]
    ranking: Option<String>,
    #[schemars(
        description = "Conditions on declared fields of the collection, such as \
                       `{\"project\": \"HADES\"}`. A field is declared by an index in the \
                       database's schema, and a refusal names the declared ones."
    )]
    filter: Option<Filter>,
}

/// `db_query`'s `ranking` argument.
///
/// Read here and not by serde, so that a refused value is answered with the
/// two that are held (s32).
fn parse_ranking(value: Option<&str>) -> Result<Ranking, McpError> {
    match value {
        None | Some("auto") => Ok(Ranking::Auto),
        Some("exact") => Ok(Ranking::Exact),
        Some(other) => Err(McpError::invalid_params(
            format!("ranking '{other}' is not held; the values are `auto` and `exact`"),
            None,
        )),
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbLookupArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    collection: String,
    field: String,
    value: serde_json::Value,
    limit: Option<u32>,
    fields: Option<Vec<String>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbGetArgs {
    #[schemars(
        description = "Vertex fields to return. Omit to exclude full_text, embedding, text and body; name bulk fields explicitly to retrieve them."
    )]
    fields: Option<Vec<String>>,
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Collection holding the document")]
    collection: String,
    #[schemars(description = "Document _key to fetch")]
    key: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbFigureArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "A `figure_key` from db_query's `figures` list, e.g. 'lake_fig_0'")]
    figure_key: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbListArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Collection *profile* to list documents from (`default`, `codebase`). Omit for `default`. This does NOT enumerate collections: use db_collections for that."
    )]
    collection: Option<String>,
    #[schemars(description = "Maximum documents to return")]
    limit: Option<u32>,
    #[schemars(description = "Filter by source paper/document identifier")]
    paper: Option<String>,
    #[schemars(
        description = "Fields to return per document, e.g. [\"_key\", \"status\"]. Omit and every field comes back except the bulk text and vector ones (full_text, embedding, text, body), which otherwise make the payload proportional to the corpus rather than to the row count."
    )]
    fields: Option<Vec<String>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct DbCountArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Collection to count documents in")]
    collection: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct GraphNeighborsArgs {
    #[schemars(
        description = "Vertex fields to return. Omit to exclude full_text, embedding, text and body; name bulk fields explicitly to retrieve them."
    )]
    fields: Option<Vec<String>>,
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Start vertex as collection/_key, e.g. 'wt_assertions/trace-01'")]
    vertex: String,
    #[schemars(description = "Edge direction: 'any' (default), 'inbound', or 'outbound'")]
    direction: Option<String>,
    #[schemars(description = "Maximum neighbors to return")]
    limit: Option<u32>,
    #[schemars(
        description = "Named graph to traverse. Omit it only when the database has \
                      exactly one graph; with several, the error names them. \
                      graph_list reports every graph and its edge definitions."
    )]
    graph: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct GraphTraverseArgs {
    #[schemars(
        description = "Vertex fields to return. Omit to exclude full_text, embedding, text and body; name bulk fields explicitly to retrieve them."
    )]
    fields: Option<Vec<String>>,
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Start vertex as collection/_key")]
    start: String,
    #[schemars(description = "Edge direction: 'outbound' (default), 'inbound', or 'any'")]
    direction: Option<String>,
    #[schemars(description = "Minimum traversal depth (default 1)")]
    min_depth: Option<u32>,
    #[schemars(description = "Maximum traversal depth (default 1)")]
    max_depth: Option<u32>,
    #[schemars(description = "Maximum vertices to return")]
    limit: Option<u32>,
    #[schemars(
        description = "Named graph to traverse. Omit it only when the database has \
                      exactly one graph; with several, the error names them. \
                      graph_list reports every graph and its edge definitions."
    )]
    graph: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct SmellReportArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Exact stored relative file path or codebase_files/<key> ID; no local filesystem access"
    )]
    path: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TaskListArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Filter by status, e.g. 'open', 'in_progress', 'done'")]
    status: Option<String>,
    #[schemars(description = "Filter by task type")]
    r#type: Option<String>,
    #[schemars(description = "Filter to children of this parent task key")]
    parent: Option<String>,
    #[schemars(description = "Maximum tasks to return")]
    limit: Option<u32>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TaskShowArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Task _key to show")]
    key: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TaskCreateArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Short task title")]
    title: String,
    #[schemars(description = "Longer task description")]
    description: Option<String>,
    #[schemars(description = "Task type (default 'task')")]
    r#type: Option<String>,
    #[schemars(description = "Parent task key for subtasks")]
    parent: Option<String>,
    #[schemars(description = "Priority: 'low', 'medium' (default), 'high', 'critical'")]
    priority: Option<String>,
    #[schemars(description = "Tags to attach")]
    tags: Option<Vec<String>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TaskUpdateArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Task _key to update")]
    key: String,
    #[schemars(description = "New title")]
    title: Option<String>,
    #[schemars(description = "New description")]
    description: Option<String>,
    #[schemars(description = "New priority")]
    priority: Option<String>,
    #[schemars(description = "New status")]
    status: Option<String>,
    #[schemars(description = "Tags to add")]
    add_tags: Option<Vec<String>>,
    #[schemars(description = "Tags to remove")]
    remove_tags: Option<Vec<String>>,
}

// The workspace tools (g8). None of these types has a field for the caller:
// the service layer sets it from the credential.

/// Shared doc texts of the workspace arguments.
macro_rules! workspace_field_doc {
    () => {
        "A workspace id, as workspace_list and workspace_create return it."
    };
}
macro_rules! request_id_field_doc {
    () => {
        "1 to 96 letters, digits, underscores or hyphens. Remembered for the sending credential \
         with the event of the call. The same id with other arguments is refused with CONFLICT on \
         every workspace tool and in every workspace. A call that changes nothing leaves no \
         event, and its request_id is not remembered."
    };
}
macro_rules! label_field_doc {
    () => {
        "Free text such as a model name, at most 200 bytes. Stored as a label on the event of \
         the call and on each entry it adds, never as identity."
    };
}
macro_rules! entry_field_doc {
    () => {
        "An entry id, as workspace_add and workspace_state return it."
    };
}
macro_rules! revision_field_doc {
    () => {
        "The entry's revision, as workspace_state reports it."
    };
}
macro_rules! proposal_field_doc {
    () => {
        "A proposal id, as workspace_proposals and workspace_propose return it."
    };
}
macro_rules! proposal_revision_field_doc {
    () => {
        "The proposal's revision, as workspace_proposals reports it."
    };
}
macro_rules! after_field_doc {
    () => {
        "The more value of the page before. Omitted: the first page. more is null on the last page."
    };
}
macro_rules! limit_field_doc {
    () => {
        "The most rows of one page, 1 to 500 (default 100)."
    };
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceListArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "True returns the discarded workspaces in place of the live ones. Default false."
    )]
    discarded: Option<bool>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceStateArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(description = "The kinds of entry returned. Omitted: every kind.")]
    kinds: Option<Vec<EntryKind>>,
    #[schemars(description = "True returns the removed entries too. Default false.")]
    removed: Option<bool>,
    #[schemars(description = after_field_doc!())]
    after: Option<u64>,
    #[schemars(description = limit_field_doc!())]
    limit: Option<u32>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceHistoryArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(description = after_field_doc!())]
    after: Option<u64>,
    #[schemars(description = limit_field_doc!())]
    limit: Option<u32>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceCreateArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(
        description = "The workspace's name, 1 to 200 bytes. Spaces at its ends are dropped."
    )]
    name: String,
    #[schemars(description = "What the workspace is for, at most 2000 bytes. Omitted: empty.")]
    purpose: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceRenameArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(
        description = "The new name, 1 to 200 bytes. Spaces at its ends are dropped. Omitted: unchanged."
    )]
    name: Option<String>,
    #[schemars(description = "The new purpose, at most 2000 bytes. Omitted: unchanged.")]
    purpose: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceAddArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(description = "The entries, each an item, a pin or a note.")]
    entries: Vec<NewEntry>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceChangeArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(description = entry_field_doc!())]
    entry: String,
    #[schemars(description = revision_field_doc!())]
    revision: u64,
    #[schemars(
        description = "An item's new excerpt, at most 12000 bytes. Omitted: unchanged. Only an item holds one."
    )]
    excerpt: Option<String>,
    #[schemars(
        description = "A pin's new note, at most 12000 bytes. Omitted: unchanged. Only a pin holds one."
    )]
    note: Option<String>,
    #[schemars(description = "A pin's seen flag. Omitted: unchanged. Only a pin holds one.")]
    seen: Option<bool>,
    #[schemars(
        description = "A note's new text, 1 to 12000 bytes. Omitted: unchanged. Only a note holds one."
    )]
    text: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceRemoveArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(description = entry_field_doc!())]
    entry: String,
    #[schemars(description = revision_field_doc!())]
    revision: u64,
}

/// For discard, restore and delete, which name a workspace and nothing in it.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceOnlyArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceProposalsArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "The status listed. Default pending.")]
    status: Option<ProposalStatus>,
    #[schemars(description = "A workspace id. Omitted: every workspace that is not discarded.")]
    workspace: Option<String>,
    #[schemars(description = after_field_doc!())]
    after: Option<String>,
    #[schemars(description = limit_field_doc!())]
    limit: Option<u32>,
}

/// Shared doc texts of the two draft tools.
macro_rules! sender_label_field_doc {
    () => {
        "Free text such as a model name, at most 200 bytes. Stored as a label on the proposal \
         and the event, never as identity."
    };
}
macro_rules! kind_field_doc {
    () => {
        "node or edge"
    };
}

/// The draft of a proposal, flat: a node's fields and an edge's side by side.
/// Which of them a kind holds is for [`flat_draft`] to say.
#[derive(serde::Deserialize, serde::Serialize, schemars::JsonSchema)]
struct DraftArgs {
    #[schemars(
        description = "The authored graph the draft is for. Default notes, which holds notes."
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    graph: Option<String>,
    #[schemars(description = "The note's label, 1 to 200 bytes. Only a node holds one.")]
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[schemars(description = "The text of the note or of the edge, at most 12000 bytes.")]
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[schemars(description = "What the note is: up to 20 statements. Only a node holds them.")]
    #[serde(skip_serializing_if = "Option::is_none")]
    is: Option<Vec<DraftStatement>>,
    #[schemars(description = "What the note is not: up to 20 statements. Only a node holds them.")]
    #[serde(skip_serializing_if = "Option::is_none")]
    is_not: Option<Vec<DraftStatement>>,
    #[schemars(description = "Up to 10 entry ids of the workspace that the draft rests on.")]
    #[serde(skip_serializing_if = "Option::is_none")]
    evidence: Option<Vec<String>>,
    #[schemars(
        description = "Up to 10 edges from the new note to rows that exist. Only a node holds them."
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    links: Option<Vec<DraftLink>>,
    #[schemars(
        description = "The row an edge starts at, as collection/key. Only an edge holds one."
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    from: Option<String>,
    #[schemars(
        description = "The row an edge ends at, as collection/key. Only an edge holds one."
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    to: Option<String>,
    #[schemars(
        description = "The edge's relation, 1 to 64 letters, digits, underscores or hyphens. Only an edge holds one."
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    relation: Option<String>,
    #[schemars(
        description = "True when the draft is an inference and not stated by its evidence."
    )]
    #[serde(skip_serializing_if = "Option::is_none")]
    inferred: Option<bool>,
    #[schemars(description = "The reasoning, up to 2000 bytes. Required when inferred is true.")]
    #[serde(skip_serializing_if = "Option::is_none")]
    rationale: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceProposeArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = sender_label_field_doc!())]
    sender_label: Option<String>,
    #[schemars(description = workspace_field_doc!())]
    workspace: String,
    #[schemars(description = kind_field_doc!())]
    kind: String,
    #[serde(flatten)]
    draft: DraftArgs,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceReviseArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = sender_label_field_doc!())]
    sender_label: Option<String>,
    #[schemars(description = proposal_field_doc!())]
    proposal: String,
    #[schemars(description = proposal_revision_field_doc!())]
    revision: u64,
    #[schemars(description = kind_field_doc!())]
    kind: String,
    #[serde(flatten)]
    draft: DraftArgs,
}

/// For commit and retract, which name a proposal as it was read.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceProposalArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = proposal_field_doc!())]
    proposal: String,
    #[schemars(description = proposal_revision_field_doc!())]
    revision: u64,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct WorkspaceDeclineArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = request_id_field_doc!())]
    request_id: String,
    #[schemars(description = label_field_doc!())]
    label: Option<String>,
    #[schemars(description = proposal_field_doc!())]
    proposal: String,
    #[schemars(description = proposal_revision_field_doc!())]
    revision: u64,
    #[schemars(description = "Why it is declined, up to 2000 bytes. Stored on the proposal.")]
    reason: Option<String>,
}

/// The draft that the flat arguments of `kind` make. A field of the other kind
/// is named in the refusal, where the parse would only call it unknown.
fn flat_draft(kind: &str, args: DraftArgs) -> Result<Draft, String> {
    let other: &[&str] = match kind {
        "node" => &["from", "to", "relation"],
        "edge" => &["label", "is", "is_not", "links"],
        _ => return Err(format!("kind is node or edge, not '{kind}'")),
    };
    // Only the arguments that were sent are in the object.
    let mut fields = match serde_json::to_value(args) {
        Ok(serde_json::Value::Object(fields)) => fields,
        _ => return Err("the draft could not be read".into()),
    };
    if let Some(field) = other.iter().find(|field| fields.contains_key(**field)) {
        return Err(format!("a draft of kind {kind} holds no {field}"));
    }
    fields.insert("kind".into(), kind.into());
    serde_json::from_value(fields.into())
        .map_err(|error| format!("a draft of kind {kind}: {error}"))
}

/// As [`workspace_write`], for a decision.
fn workspace_decide(
    request_id: String,
    label: Option<String>,
    operation: DecideOp,
) -> DaemonCommand {
    DaemonCommand::WorkspaceDecide(DecideRequest {
        request_id,
        label,
        operation,
        caller: None,
    })
}

/// The command of a workspace write. The caller stays empty: the service layer
/// sets it from this request's transport authority (g8).
fn workspace_write(request_id: String, label: Option<String>, operation: WriteOp) -> DaemonCommand {
    DaemonCommand::WorkspaceWrite(WriteRequest {
        request_id,
        label,
        operation,
        caller: None,
    })
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct HomeListArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Key of the folder whose rows are listed, `root` for the home folder. Refused together with `path`."
    )]
    folder: Option<String>,
    #[schemars(
        description = "Path of a folder or file below the home folder, an empty text for the home folder itself. Refused together with `folder`."
    )]
    path: Option<String>,
    #[schemars(
        description = "With a folder: everything below it, not only the rows directly in it. Default false."
    )]
    below: Option<bool>,
    #[schemars(description = "Kind of row: `folder` or `file`")]
    kind: Option<String>,
    #[schemars(description = "Part of a name, letter case ignored; not a pattern")]
    name: Option<String>,
    #[schemars(
        description = "Extension of a file, held in lower case without its dot: `md` finds `Notes.MD`, and `.md` finds nothing"
    )]
    ext: Option<String>,
    #[schemars(description = "State of a file: `mapped`, `current`, `drifted` or `gone`")]
    state: Option<String>,
    #[schemars(
        description = "The date that `from` and `to` bound: `first_seen`, `mtime` or `gone_at`. A row without that date is left out."
    )]
    date_field: Option<String>,
    #[schemars(
        description = "Lower bound of `date_field`, itself included: a UTC time or the start of one, e.g. `2026-12`"
    )]
    from: Option<String>,
    #[schemars(
        description = "Upper bound of `date_field`, itself not included: a UTC time or the start of one, e.g. `2026-12-24`"
    )]
    to: Option<String>,
    #[schemars(description = "Whether each row carries its `path`. Default true.")]
    paths: Option<bool>,
    #[schemars(
        description = "True gives only the present files that a choice covers, each with `upload`. Default false."
    )]
    chosen: Option<bool>,
    #[schemars(description = "Maximum rows in the page, 1 to 2000 (default 1000)")]
    limit: Option<u32>,
    #[schemars(description = "The `next` value of the page before")]
    cursor: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct HomeApplyArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "The map revision the batch was made against, as `home_list` reports it; 0 before the first batch"
    )]
    revision: u64,
    // Plain objects and not `Op`: the handler reads each one on its own, so a
    // malformed op is refused by its number (g13 step 1).
    #[schemars(
        description = "The changes, in order. Each is an object with `op`, a `key`, and for add, change and back a `node` that holds the row's kind and metadata."
    )]
    ops: Vec<serde_json::Value>,
}

// No type of the choices drops a field that it does not know (g13 step 2). A
// `pattern` for `patterns`, dropped without a word, would choose a whole folder.

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct HomeChooseArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "Choices to set. One replaces the choice that its node holds with the same rule. At most 100 in `set` and `remove` together."
    )]
    set: Option<Vec<HomeChoiceArg>>,
    #[schemars(description = "Choices to remove. One that is not held changes nothing.")]
    remove: Option<Vec<HomeUnchooseArg>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(inline)]
struct HomeChoiceArg {
    #[schemars(
        description = "Row key of a folder or a file in the home map, `root` for the home folder"
    )]
    node: String,
    #[schemars(description = "What the choice says about what it covers: `include` or `exclude`")]
    rule: HomeRuleArg,
    #[schemars(
        description = "File name patterns with `*` and `?`, letter case ignored: at most 16, each of at most 64 bytes. Omitted: every name."
    )]
    patterns: Option<Vec<String>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(inline)]
struct HomeUnchooseArg {
    #[schemars(description = "Row key of the folder or file, `root` for the home folder")]
    node: String,
    #[schemars(description = "Rule of the choice to remove. Omitted: both.")]
    rule: Option<HomeRuleArg>,
}

#[derive(Clone, Copy, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
enum HomeRuleArg {
    Include,
    Exclude,
}

impl From<HomeRuleArg> for hades_core::home::choice::Rule {
    fn from(rule: HomeRuleArg) -> Self {
        match rule {
            HomeRuleArg::Include => Self::Include,
            HomeRuleArg::Exclude => Self::Exclude,
        }
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct HomePutFields {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Row key of the file in the home map")]
    key: String,
    #[schemars(description = "SHA-256 of the whole file, 64 lowercase hex characters")]
    sha256: String,
    #[schemars(description = "Size of the whole file in bytes, as the map holds it")]
    size: u64,
    #[schemars(description = "Modification time of the file, as the map holds it")]
    mtime: String,
    #[schemars(description = "Byte of the file at which `data` starts (default 0)")]
    offset: Option<u64>,
    #[schemars(
        description = "One part of the file in base64 with padding. Omitted: the call asks whether the copy is held."
    )]
    data: Option<String>,
}

/// The arguments of `home_put`, with a parse of their own (g13 step 2).
///
/// rmcp parses the arguments before any code of this endpoint runs and answers
/// with the error of that parse, and serde's errors repeat what was sent. Here that can be the content of a file, so every error is
/// [`PUT_SHAPE`](hades_core::home::model::PUT_SHAPE).
struct HomePutArgs(HomePutFields);

impl<'de> serde::Deserialize<'de> for HomePutArgs {
    fn deserialize<D: serde::Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        HomePutFields::deserialize(from)
            .map(Self)
            .map_err(|_| serde::de::Error::custom(hades_core::home::model::PUT_SHAPE))
    }
}

impl schemars::JsonSchema for HomePutArgs {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        HomePutFields::schema_name()
    }
    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        HomePutFields::json_schema(generator)
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct ConversationPutFields {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Key of the conversation, 32 lowercase hex characters")]
    conversation: String,
    #[schemars(
        description = "Name of the part: `t0001` and on for the talk, `h0001` and on for reports of helper agents"
    )]
    part: String,
    #[schemars(description = "SHA-256 of `body` as JSON with sorted keys and no spaces")]
    sha256: String,
    #[schemars(
        description = "The part. Omitted: the call asks whether a part with this hash is held."
    )]
    body: Option<hades_core::conversations::model::PartBody>,
}

/// The arguments of `conversation_put`, with a parse of their own as
/// [`HomePutArgs`]: what was sent can be the text of a conversation (g16).
struct ConversationPutArgs(ConversationPutFields);

impl<'de> serde::Deserialize<'de> for ConversationPutArgs {
    fn deserialize<D: serde::Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        ConversationPutFields::deserialize(from)
            .map(Self)
            .map_err(|_| serde::de::Error::custom(hades_core::conversations::model::PUT_SHAPE))
    }
}

impl schemars::JsonSchema for ConversationPutArgs {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        ConversationPutFields::schema_name()
    }
    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        ConversationPutFields::json_schema(generator)
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct ConversationForgetArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "Key of the conversation, 32 lowercase hex characters")]
    conversation: String,
    #[schemars(description = "Names of 1 to 1000 parts. Omitted: the whole conversation.")]
    parts: Option<Vec<String>>,
    #[schemars(description = "True counts what would go and removes nothing. Default false.")]
    dry_run: Option<bool>,
    #[schemars(
        description = "Only without `parts`. `keep`: the person forgets it, and its key stays as a mark that refuses it. `lift`: removes the mark and no part. Omitted: the marks stay as they are."
    )]
    mark: Option<hades_core::conversations::model::ForgetMark>,
}

// A field that is dropped without a word would start a read, or a removal, that was
// only to be counted: `dryrun` for `dry_run` (g13 step 3).

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct HomeIngestArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(
        description = "True counts what a read would do and starts nothing. Default false."
    )]
    dry_run: Option<bool>,
    #[schemars(
        description = "UTC time in the shape `2026-12-24T10:11:12.123456789Z`. A reading made before it is made again."
    )]
    older_than: Option<String>,
    #[schemars(
        description = "1 to 20 row keys of files in the home map. The job then reads these and no other file."
    )]
    files: Option<Vec<String>>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct HomeForgetArgs {
    #[schemars(description = db_field_doc!())]
    db: Option<String>,
    #[schemars(description = "True lists the readings and removes nothing. Default false.")]
    dry_run: Option<bool>,
    #[schemars(
        description = "True also removes a reading that authored links end at. The links stay. Default false."
    )]
    with_links: Option<bool>,
    #[schemars(
        description = "True leaves out the files that are present and only not chosen. Default false."
    )]
    gone_only: Option<bool>,
    #[schemars(description = "The `next` value of the call before")]
    cursor: Option<String>,
}

// ---------------------------------------------------------------------------
// The MCP server
// ---------------------------------------------------------------------------

/// The HADES MCP tool server: a curated agent-tier surface over the
/// shared daemon service layer.
pub struct HadesMcpServer {
    /// Shared by every request; holds no per-client state, since the policy
    /// travels on each request as an [`Authority`] extension.
    dispatcher: Arc<dyn Dispatcher>,
    /// Process-wide, shared by every per-request server rmcp builds.
    gate: DispatchGate,
    tool_router: ToolRouter<Self>,
}

impl HadesMcpServer {
    fn new(dispatcher: Arc<dyn Dispatcher>, gate: DispatchGate) -> Self {
        Self {
            dispatcher,
            gate,
            tool_router: Self::tool_router(),
        }
    }

    /// Route a command through the dispatcher under the request's transport
    /// authority and wrap the response envelope as a tool result.
    async fn run(
        &self,
        tool: &'static str,
        parts: &Parts,
        db: Option<String>,
        cmd: DaemonCommand,
    ) -> Result<CallToolResult, McpError> {
        match self.call(tool, parts, db, cmd).await? {
            Ok(resp) => envelope_result(&resp),
            Err(refused) => Ok(refused),
        }
    }

    /// Route a command through the dispatcher and return its envelope, or the
    /// tool result that refused it before dispatch (busy, shutting down, a
    /// database this endpoint does not serve).
    ///
    /// The frame is built from typed tool arguments and never carries a
    /// top-level `session`, so the service layer resolves the session to the
    /// policy ceiling; a tool argument named `session` lands under `params`.
    ///
    /// The dispatch runs on a task the [`DispatchGate`] tracks, holding a
    /// permit taken before the pool lookup, so a refused call costs nothing.
    /// Dropping this future (the client hung up) drops only the wait; the
    /// dispatch runs to its end and its permit returns then. `tool` names the
    /// dispatch in the shutdown drain's warning.
    async fn call(
        &self,
        tool: &'static str,
        parts: &Parts,
        db: Option<String>,
        cmd: DaemonCommand,
    ) -> Result<Result<DaemonResponse, CallToolResult>, McpError> {
        // Fail closed: a `/mcp` mounted without the authentication middleware
        // has no authority to act under, so it must not fall back to one.
        let Some(Authority {
            policy,
            default_db,
            account,
        }) = parts.extensions.get::<Authority>().cloned()
        else {
            tracing::error!("MCP tool call reached run without transport authority");
            return Err(McpError::internal_error(
                "MCP_NO_AUTHORITY: the request carries no transport authority",
                None,
            ));
        };
        if !self.gate.admitting() {
            return gate_refusal(
                "MCP_SHUTTING_DOWN",
                "the MCP endpoint is shutting down and admits no new calls; \
                 retry once it is back"
                    .to_string(),
            )
            .map(Err);
        }
        let Ok(permit) = self.gate.permits.clone().try_acquire_owned() else {
            return gate_refusal(
                "MCP_BUSY",
                format!(
                    "the MCP endpoint has {} calls in flight; retry with backoff",
                    self.gate.capacity
                ),
            )
            .map(Err);
        };
        let payload =
            serde_json::to_vec(&cmd).map_err(|e| McpError::internal_error(e.to_string(), None))?;
        let entry = self.gate.register(tool);
        let caller = policy.caller.clone().unwrap_or_default();
        let target = DbTarget {
            named: db,
            client_default: default_db,
            account,
            // Set from the parsed command, so no request byte can clear it:
            // a reading call names its database, or has a default (g9 step 2).
            no_endpoint_default: matches!(
                cmd,
                DaemonCommand::ReadingRead(_) | DaemonCommand::ReadingPropose(_)
            ),
        };
        // Chosen by the command itself, so no other tool can end up in the
        // context that skips the served-database check (s34).
        let creates = matches!(cmd, DaemonCommand::DbCreateDatabase(_));
        // The payload holds it all. A part of an upload is 10.7 MiB, and this
        // would keep a second one until the dispatch ends (g13 step 2).
        drop(cmd);
        let dispatch = if creates {
            self.dispatcher.dispatch_creation(target, policy, payload)
        } else {
            self.dispatcher.dispatch(target, policy, payload)
        };
        let handle = self.gate.tracker.spawn(async move {
            // Both are released when the dispatch ends, not when the client
            // stops waiting for it.
            let _permit = permit;
            let _entry = entry;
            let started = std::time::Instant::now();
            let outcome = dispatch.await;
            // One line per call naming its client, logged when the dispatch
            // ends so a call whose client hung up is still accounted for (s11).
            tracing::info!(
                caller = %caller,
                tool,
                ok = matches!(&outcome, Ok(resp) if resp.success),
                elapsed_ms = started.elapsed().as_millis() as u64,
                "mcp tool call"
            );
            outcome
        });
        let outcome = handle.await.map_err(|e| {
            tracing::error!(tool, error = %e, "MCP dispatch task failed");
            McpError::internal_error(format!("MCP_DISPATCH_FAILED: {e}"), None)
        })?;
        Ok(match outcome {
            Ok(resp) => Ok(resp),
            Err(DispatchError::Refused(msg)) => {
                Err(CallToolResult::error(vec![ContentBlock::text(msg)]))
            }
        })
    }
}

/// The envelope as one text block: a tool result on success, a tool error
/// otherwise, bounded by [`MAX_RESPONSE`].
fn envelope_result(resp: &DaemonResponse) -> Result<CallToolResult, McpError> {
    let text =
        serde_json::to_string(resp).map_err(|e| McpError::internal_error(e.to_string(), None))?;
    bound_response(if resp.success {
        CallToolResult::success(vec![ContentBlock::text(text)])
    } else {
        CallToolResult::error(vec![ContentBlock::text(text)])
    })
}

/// A `db_figure` envelope as a text block naming the figure, then the picture
/// as an image block (s15/g6 design 8). The base64 is moved out of the text,
/// so the agent pays for the picture once. A refusal or any envelope without
/// a picture goes back as `run` would send it.
fn figure_result(mut resp: DaemonResponse) -> Result<CallToolResult, McpError> {
    let picture = match resp
        .data
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
    {
        Some(data) if resp.success => data.remove("data_base64"),
        _ => None,
    };
    let Some(serde_json::Value::String(picture)) = picture else {
        return envelope_result(&resp);
    };
    let mime_type = resp
        .data
        .as_ref()
        .and_then(|data| data.get("mime_type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("image/jpeg")
        .to_string();
    let text =
        serde_json::to_string(&resp).map_err(|e| McpError::internal_error(e.to_string(), None))?;
    bound_response(CallToolResult::success(vec![
        ContentBlock::text(text),
        ContentBlock::image(picture, mime_type),
    ]))
}

// The handler's picture budget must leave the text block room under the cap.
const _: () = assert!(
    hades_core::figures::FIGURE_BASE64_BUDGET + 32 * 1024 <= MAX_RESPONSE,
    "db_figure's base64 budget leaves no room for its text block"
);

// A workspace page must fit under the cap too (g8). The store bounds the page as
// JSON, and `run` sends that JSON as a string, whose escaping at most doubles a
// byte. The few bytes of the envelope around it need no room of their own: a
// row's ids, times and field names are never escaped, so no page doubles whole.
const _: () = assert!(
    2 * hades_core::workspace::MAX_REPLY_BYTES <= MAX_RESPONSE,
    "a full workspace page can pass the response cap once it is escaped"
);

#[tool_router]
impl HadesMcpServer {
    #[tool(
        description = "Read guided-reading sessions, current human focus, pins, and proposal decisions. Source references are text: no view of the browser is included. Each call returns the state at that moment, and reading starts nothing."
    )]
    async fn reading_context(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<ReadingReadArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "reading_context",
            &parts,
            a.db,
            DaemonCommand::ReadingRead(hades_core::reading::ReadRequest {
                session: a.session,
                view: a.view.unwrap_or_else(|| "context".into()),
                source_hash: None,
            }),
        )
        .await
    }
    #[tool(
        description = "Propose a sourced note/relationship from a human highlight or post a named pin set. Takes the current revision and highlight IDs that reading_context reports. Requires provisioning permission for the database. Cannot accept, edit human classifications, or advance stages: acceptance occurs in the human viewer. A repeated request ID with the same payload returns the original result."
    )]
    async fn reading_propose(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<ReadingProposeArgs>,
    ) -> Result<CallToolResult, McpError> {
        let action = a.action.into();
        self.run(
            "reading_propose",
            &parts,
            a.db,
            DaemonCommand::ReadingPropose(hades_core::reading::Mutation {
                session: a.session,
                request_id: a.request_id,
                expected_revision: a.expected_revision,
                actor: a.actor,
                action,
            }),
        )
        .await
    }

    #[tool(
        description = "Enumerate the collections in a database with their document counts and types. Covers every collection, including the symbol and edge collections of a code graph, which the collection *profiles* orient reports do not name."
    )]
    async fn db_collections(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbOnlyArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "db_collections",
            &parts,
            a.db,
            DaemonCommand::DbCollections {},
        )
        .await
    }

    #[tool(
        description = "List the named graphs in a database with their edge definitions. graph_traverse and graph_neighbors take one of these names. An empty list means the database defines no graph."
    )]
    async fn graph_list(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbOnlyArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run("graph_list", &parts, a.db, DaemonCommand::DbGraphList {})
            .await
    }

    #[tool(
        description = "Seed a database's hades_schema collection, which runtime operations read. The step create_database points at: a fresh database has no schema, and graph loading fails without one. Requires provisioning. A client with its own database account seeds only its own database, and any other client only one whose name matches a provisioning prefix. A database whose hades_schema already holds documents is refused rather than overwritten."
    )]
    async fn db_schema_init(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<SchemaInitArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "db_schema_init",
            &parts,
            a.db,
            DaemonCommand::DbSchemaInit(DbSchemaInitParams {
                seed: a.seed,
                force: false,
            }),
        )
        .await
    }

    #[tool(
        description = "Create a new database. Only available when this endpoint was started with provisioning enabled, and only for names matching a permitted prefix. Refused for a client with its own database account, which creates no database. A new database has no schema, and db_schema_init seeds one. That seed is empty: it writes schema metadata with no relations, which is enough to ingest and search but not to train, so a graph meant for graph-embed needs a schema file (config/schemas/codebase.yaml) applied from the CLI first; there is no MCP operation for that yet."
    )]
    async fn create_database(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<CreateDatabaseArgs>,
    ) -> Result<CallToolResult, McpError> {
        // No target on purpose: the database being created is not served yet,
        // and the handler talks to `_system`. See `Dispatcher::dispatch_creation`.
        self.run(
            "create_database",
            &parts,
            None,
            DaemonCommand::DbCreateDatabase(DbCreateDatabaseParams { name: a.name }),
        )
        .await
    }

    /// Expose graph creation to provisioning-enabled MCP clients.
    #[tool(
        description = "Create a named authored knowledge graph with its own node and edge collections. It can link to existing processed documents and codebase files. Requires provisioning and an existing database: its own for a client with its own database account, and one matching a provisioning prefix for any other client."
    )]
    async fn kg_create(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<KgCreateArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "kg_create",
            &parts,
            a.db,
            DaemonCommand::KgCreate(KgCreateParams { name: a.name }),
        )
        .await
    }

    /// Expose keyed authored vertex insertion over MCP.
    #[tool(
        description = "Add a keyed authored node to a knowledge graph. Authored nodes live outside ingest-owned collections, so document re-ingest does not replace them. Duplicate keys are refused."
    )]
    async fn kg_add_node(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<KgAddNodeArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "kg_add_node",
            &parts,
            a.db,
            DaemonCommand::KgAddNode(KgAddNodeParams {
                graph: a.graph,
                key: a.key,
                data: a.data,
            }),
        )
        .await
    }

    /// Expose keyed authored edge insertion over MCP.
    #[tool(
        description = "Add a keyed authored edge between existing nodes, processed documents, or codebase files in the named graph. Both endpoints must exist; duplicate edge keys are refused."
    )]
    async fn kg_add_edge(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<KgAddEdgeArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "kg_add_edge",
            &parts,
            a.db,
            DaemonCommand::KgAddEdge(KgAddEdgeParams {
                graph: a.graph,
                key: a.key,
                from: a.from,
                to: a.to,
                data: a.data,
            }),
        )
        .await
    }

    #[tool(
        description = "Start ingesting a tree into a database and return a job id after recording child startup. One command handles both halves: file extension decides whether each file goes to the code analyzers (symbols, edges, AST chunks) or to document extraction, and both land in the same graph. The call returns once the job starts. The ingest itself runs for minutes, and ingest_status reports its progress by job_id. Requires provisioning, and writes only into a database whose name matches a provisioning prefix. A client with its own database account is refused: its files are read through home_ingest."
    )]
    async fn ingest_start(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<IngestStartArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "ingest_start",
            &parts,
            a.db,
            DaemonCommand::IngestStart(IngestStartParams {
                path: a.path,
                force: a.force.unwrap_or(false),
                allow_degraded_enrichment: a.allow_degraded_enrichment.unwrap_or(false),
            }),
        )
        .await
    }

    #[tool(
        description = "Progress and outcome of an ingest job started by ingest_start or home_ingest. Status is starting, running, completed, partial (some files stored, others failed; the result names them), failed, or recovery_required when this service cannot verify ownership of an unfinished record. Recovery requires administrator review before retrying. Terminal result contains the captured JSON envelope when available; failed startup or invalid output can leave result null."
    )]
    async fn ingest_status(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<IngestStatusArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "ingest_status",
            &parts,
            a.db,
            DaemonCommand::IngestStatus(IngestStatusParams { job_id: a.job_id }),
        )
        .await
    }

    #[tool(
        description = "Overview of a HADES knowledge graph: its collection profiles, document counts, and schema hints. With `collection`, the detail of that one collection."
    )]
    async fn orient(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<OrientArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "orient",
            &parts,
            a.db,
            DaemonCommand::Orient(OrientParams {
                collection: a.collection,
            }),
        )
        .await
    }

    #[tool(
        description = "Semantic search over a HADES knowledge graph. Embeds the query text and returns the closest chunks/nodes, optionally blended with keyword term-coverage (not BM25) or structural graph similarity. `collection` names a profile (default, codebase), not an arbitrary collection. Vectors are ranked through a vector index where the database has one, and by exact scan otherwise. A hit read from a file of the home map carries `home_file`, the row key of that file, and `source_rel`, its place in the home folder now. A hit with `kind: conversation` is a record of what was said on its date."
    )]
    async fn db_query(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbQueryArgs>,
    ) -> Result<CallToolResult, McpError> {
        let ranking = parse_ranking(a.ranking.as_deref())?;
        self.run(
            "db_query",
            &parts,
            a.db,
            DaemonCommand::DbQuery {
                text: a.text,
                limit: a.limit,
                collection: a.collection,
                // Passed through unset, so the handler picks hybrid where the
                // database supports it (s20).
                hybrid: a.hybrid,
                // Forwarded, not forced: an unadvertised `rerank: true` must
                // reach the handler's guard and be refused out loud.
                rerank: a.rerank.unwrap_or(false),
                structural: a.structural.unwrap_or(false),
                figure_limit: a.figure_limit,
                ranking,
                filter: a.filter,
            },
        )
        .await
    }

    #[tool(
        description = "Read-only indexed equality lookup. Requires a persistent index beginning with field; refuses scans. Limit defaults to 10, capped at 1000. Bulk fields omitted unless explicitly named in fields."
    )]
    async fn db_lookup(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbLookupArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "db_lookup",
            &parts,
            a.db,
            DaemonCommand::DbLookup(hades_core::dispatch::DbLookupParams {
                collection: a.collection,
                field: a.field,
                value: a.value,
                limit: a.limit,
                fields: a.fields,
            }),
        )
        .await
    }

    #[tool(description = "Fetch a single document by collection and _key.")]
    async fn db_get(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbGetArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "db_get",
            &parts,
            a.db,
            DaemonCommand::DbGet(DbGetParams {
                fields: a.fields,
                collection: a.collection,
                key: a.key,
            }),
        )
        .await
    }

    #[tool(
        description = "Fetch one figure's picture by the `figure_key` db_query lists in `figures`. Returns a short text block naming the figure (figure_key, parent_key, kind, source_rel, width, height), then the picture as a JPEG at most 1024 px on its long side, read fresh from the source file. Each call returns one image. db_query's figures list is text and carries no image. A refusal comes back as FIGURE_REFUSED with a reason first: outside_attach_root, changed, unavailable, missing or too_large. For a file of the home map, `source_rel` is its place in the home folder now."
    )]
    async fn db_figure(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbFigureArgs>,
    ) -> Result<CallToolResult, McpError> {
        let cmd = DaemonCommand::DbFigure(DbFigureParams {
            figure_key: a.figure_key,
            // Not sent: the field is skipped on the wire, and the service sets
            // it from this request's transport authority.
            scope: Default::default(),
            files: None,
        });
        match self.call("db_figure", &parts, a.db, cmd).await? {
            Ok(resp) => figure_result(resp),
            Err(refused) => Ok(refused),
        }
    }

    #[tool(
        description = "List documents from a collection profile, bounded, with an optional field projection. Omitting `collection` lists the `default` profile's documents; it does not enumerate collections, which is what db_collections is for."
    )]
    async fn db_list(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbListArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "db_list",
            &parts,
            a.db,
            DaemonCommand::DbList(DbListParams {
                collection: a.collection,
                limit: a.limit,
                paper: a.paper,
                fields: a.fields,
            }),
        )
        .await
    }

    #[tool(description = "Count documents in a collection.")]
    async fn db_count(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<DbCountArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "db_count",
            &parts,
            a.db,
            DaemonCommand::DbCount(DbCountParams {
                collection: a.collection,
            }),
        )
        .await
    }

    #[tool(
        description = "List direct graph neighbors of a vertex (edges in, out, or both), with the connecting edges."
    )]
    async fn graph_neighbors(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<GraphNeighborsArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "graph_neighbors",
            &parts,
            a.db,
            DaemonCommand::DbGraphNeighbors(DbGraphNeighborsParams {
                fields: a.fields,
                vertex: a.vertex,
                direction: a.direction.unwrap_or_else(|| "any".to_string()),
                limit: a.limit,
                graph: a.graph,
            }),
        )
        .await
    }

    #[tool(
        description = "Traverse the graph from a start vertex between min and max depth, returning reached vertices and paths."
    )]
    async fn graph_traverse(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<GraphTraverseArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "graph_traverse",
            &parts,
            a.db,
            DaemonCommand::DbGraphTraverse(DbGraphTraverseParams {
                fields: a.fields,
                start: a.start,
                direction: a.direction.unwrap_or_else(|| "outbound".to_string()),
                min_depth: a.min_depth.unwrap_or(1),
                max_depth: a.max_depth.unwrap_or(1),
                limit: a.limit,
                graph: a.graph,
            }),
        )
        .await
    }

    #[tool(
        description = "Report up to 100 recorded smell associations by exact stored file path or codebase_files ID. Reads the graph only; does not scan local files."
    )]
    async fn smell_report(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<SmellReportArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "smell_report",
            &parts,
            a.db,
            DaemonCommand::SmellStoredReport(SmellReportParams { path: a.path }),
        )
        .await
    }

    #[tool(description = "List tasks on the kanban board, filterable by status, type, or parent.")]
    async fn task_list(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<TaskListArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "task_list",
            &parts,
            a.db,
            DaemonCommand::TaskList(TaskListParams {
                status: a.status,
                task_type: a.r#type,
                parent: a.parent,
                limit: a.limit,
            }),
        )
        .await
    }

    #[tool(
        description = "Return one task document by its key. Its log entries and relationship edges are stored separately and are not included."
    )]
    async fn task_show(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<TaskShowArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "task_show",
            &parts,
            a.db,
            DaemonCommand::TaskShow(TaskShowParams { key: a.key }),
        )
        .await
    }

    #[tool(description = "Create a task on the kanban board.")]
    async fn task_create(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<TaskCreateArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "task_create",
            &parts,
            a.db,
            DaemonCommand::TaskCreate(TaskCreateParams {
                title: a.title,
                description: a.description,
                task_type: a.r#type.unwrap_or_else(|| "task".to_string()),
                parent: a.parent,
                priority: a.priority.unwrap_or_else(|| "medium".to_string()),
                tags: a.tags.unwrap_or_default(),
            }),
        )
        .await
    }

    #[tool(description = "Update a task's title, description, status, priority, or tags.")]
    async fn task_update(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<TaskUpdateArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "task_update",
            &parts,
            a.db,
            DaemonCommand::TaskUpdate(TaskUpdateParams {
                key: a.key,
                title: a.title,
                description: a.description,
                priority: a.priority,
                status: a.status,
                add_tags: a.add_tags.unwrap_or_default(),
                remove_tags: a.remove_tags.unwrap_or_default(),
            }),
        )
        .await
    }

    #[tool(
        description = "The stored map of the home folder of the client that owns this database: one row for each mapped folder and file, with its name, the key of its folder, its path below the home folder, size, times, route (code, document or unrouted) and state (mapped, current, drifted, gone). The map holds no file content. A path is made when a page is read and is not a stored field, so `db_get`, `db_lookup` and the graph tools return rows without one. Without a folder the whole map is paged. With `folder` (a row key) or `path`, the rows directly inside that folder, or everything below it with `below`. A `path` that names a file gives that file's one row. A page below a folder walks every row below it, so its cost follows the size of that folder. At most two such walks run at once, for all clients together, and one more is refused with CONFLICT. `paths: false` leaves the path out of the rows. `chosen: true` gives only the present files that a choice covers, each with `upload`: kept, wanted, or not_taken with the reason in `why`. Such a page can be empty while `next` is set. Filters: part of a name, extension, state, kind, and a date range on first_seen, mtime or gone_at. A closed folder is one row with the reason. No present row is below it, but a gone row from an earlier run can still be listed there. Limit defaults to 1000, capped at 2000, and a page also ends at 1 MiB. `next` holds the cursor of the following page. `revision` changes whenever the map changes. Held only for a client with its own database account, and for an agent of one."
    )]
    async fn home_list(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<HomeListArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "home_list",
            &parts,
            a.db,
            DaemonCommand::HomeList(hades_core::home::model::ListParams {
                folder: a.folder,
                path: a.path,
                below: a.below,
                kind: a.kind,
                name: a.name,
                ext: a.ext,
                state: a.state,
                date_field: a.date_field,
                from: a.from,
                to: a.to,
                paths: a.paths,
                chosen: a.chosen,
                limit: a.limit,
                cursor: a.cursor,
                // The service sets it.
                max_file: None,
            }),
        )
        .await
    }

    #[tool(
        description = "Apply one batch of changes to the stored map of the home folder: add, move, change, gone and back, each naming a row by its key. The front end's mapper sends it after comparing the home folder with the stored map. A batch names the map revision it was made against, and is refused whole with CONFLICT when the map has changed since. A batch is applied whole or not at all, and a refusal names the first op that failed. At most 2000 ops in a batch. At most two batches are applied at once, for all clients together. A third, for another database, waits up to 5 seconds for a turn and is refused with CONFLICT when none comes free. A second batch for one database waits up to 5 seconds for the first, and fails with QUERY_FAILED when that has not ended. A move writes one row, whatever the folder holds, and every row below keeps its key. An op holds names, sizes, times, device and inode numbers, and no file content is accepted. Requires provisioning, and writes only into the client's own database."
    )]
    async fn home_apply(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<HomeApplyArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "home_apply",
            &parts,
            a.db,
            DaemonCommand::HomeApply(hades_core::home::model::ApplyParams {
                revision: a.revision,
                ops: a.ops,
                // The service sets both from the credential (g13).
                caller: None,
                files: None,
            }),
        )
        .await
    }

    #[tool(
        description = "Set and remove the choices of the home map, and list the choices held. A choice names a folder or a file by its row key, with the rule `include` or `exclude`. A file follows the nearest choice at or above it, and a file with none is not chosen. A choice on a folder may hold patterns such as `*.pdf`, matched against file names. With patterns, `include` covers only the names that match, and `exclude` takes out only the names that match. A choice follows its folder when the folder is renamed. The reply lists every choice with its path, at most 500 in one map. A call with neither `set` nor `remove` changes no choice. The backend's copy of a file that is no longer chosen is removed later, and what was read from it stays. Requires provisioning, and writes only into the client's own database."
    )]
    async fn home_choose(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<HomeChooseArgs>,
    ) -> Result<CallToolResult, McpError> {
        use hades_core::home::{choice::Choice, model};
        let set = a.set.unwrap_or_default().into_iter().map(|choice| Choice {
            node: choice.node,
            rule: choice.rule.into(),
            patterns: choice.patterns.unwrap_or_default(),
        });
        let remove = a.remove.unwrap_or_default().into_iter();
        let remove = remove.map(|choice| model::Unchoose {
            node: choice.node,
            rule: choice.rule.map(Into::into),
        });
        self.run(
            "home_choose",
            &parts,
            a.db,
            DaemonCommand::HomeChoose(model::ChooseParams {
                set: set.collect(),
                remove: remove.collect(),
                // The service sets it from the credential (g13).
                caller: None,
            }),
        )
        .await
    }

    #[tool(
        description = "Store the backend's copy of one chosen file of the home folder. The front end sends it. A call names the file by its row key, with its SHA-256, size and modification time, and never by a path. Without `data`, the reply says whether the copy is held, and bytes this user already holds under that hash are taken with nothing sent. `data` is one part of the file in base64, at most 8 MiB before encoding, and `offset` is where the part starts. The copy is in place only when the whole file has arrived and its hash is the one named. One copy is held for each file, and a later upload replaces it. A refusal comes back as UPLOAD_REFUSED with a reason first: off, not_mapped, gone, not_chosen, not_taken, too_large, changed, out_of_order, hash_mismatch, quota, no_space, busy or unavailable. Requires provisioning, and writes only into the client's own folder."
    )]
    async fn home_put(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(HomePutArgs(a)): Parameters<HomePutArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "home_put",
            &parts,
            a.db,
            DaemonCommand::HomePut(hades_core::home::model::PutParams {
                key: a.key,
                sha256: a.sha256,
                size: a.size,
                mtime: a.mtime,
                offset: a.offset,
                data: a.data,
                // The service sets it from the credential (g13).
                files: None,
            }),
        )
        .await
    }

    #[tool(
        description = "Start a read of the chosen files of the home folder, and return a job id. The job reads each chosen file whose copy the backend holds and that has no reading yet, or that changed since it was read. A document is stored under its file's row key, and a code file under a key made from its project folder, so a renamed folder leaves both in place. An edge in `home_reading_edges` runs from each file to what was read from it. Code is analyzed by parsers alone: no build tool or language server runs. `dry_run: true` starts nothing and changes nothing. Its reply counts the chosen files, those that are current, those to read, those whose copy has not arrived, and by extension those that nothing here can read. `older_than` is a time, and a reading made before it is made again. The backend's copies of files that are no longer chosen are deleted first, and what was read from them stays. One job reads at most 20000 files, and `left` counts the rest. `files` names 1 to 20 files by row key and limits the job to them: no other file is read, no copy is deleted, and `left` counts named files alone. A named file that is not read comes back in `not_read` with a reason: not_mapped, gone, not_chosen, not_taken, unrouted, needs_bytes or current. When none is left to read, no job starts and `job_id` is null. ingest_status reports the job, and names each failed file by its row key. A refusal comes back as READ_REFUSED with a reason first: off, busy, model_bound or unavailable. Requires provisioning, and writes only into the client's own database."
    )]
    async fn home_ingest(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<HomeIngestArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "home_ingest",
            &parts,
            a.db,
            DaemonCommand::HomeIngest(hades_core::home::model::IngestParams {
                dry_run: a.dry_run.unwrap_or(false),
                older_than: a.older_than,
                files: a.files,
                // The service sets it from the credential (g13).
                user_files: None,
            }),
        )
        .await
    }

    #[tool(
        description = "Remove what was read from files that are no longer chosen or are gone from the home folder. A chosen file is never touched. `dry_run: true` changes nothing and lists each reading with the authored links that end at it, counted by collection. A reading with such links is kept and named, unless `with_links` is true. The links themselves are never removed, and point at nothing once their reading is gone. `gone_only: true` limits the call to files that are gone. One call handles at most 50 readings, and `next` is the cursor for the rest. The removal is final: the text and vectors come back only when the file is chosen and read again. READ_REFUSED with the reason busy means that a read is running. Requires provisioning, and writes only into the client's own database."
    )]
    async fn home_forget(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<HomeForgetArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "home_forget",
            &parts,
            a.db,
            DaemonCommand::HomeForget(hades_core::home::model::ForgetParams {
                dry_run: a.dry_run.unwrap_or(false),
                with_links: a.with_links.unwrap_or(false),
                gone_only: a.gone_only.unwrap_or(false),
                cursor: a.cursor,
                // The service sets it from the credential (g13).
                files: None,
            }),
        )
        .await
    }

    #[tool(
        description = "Store one part of a conversation that a person had with an agent. The front end sends it, after it took secrets and private paths out on the person's own machine. Without `body`, the reply says whether a part with this hash is held. With it, the part replaces the one of the same name, and its passages are embedded for `db_query`. A conversation that was forgotten is refused with `CONVERSATION_FORGOTTEN`. A part holds at most 512 KiB of JSON. Its links run to files of the home map by row key and to pull requests, and a file that is not in the map gets no link and is counted in `not_on_map`. Requires provisioning, and writes only into the client's own database."
    )]
    async fn conversation_put(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(ConversationPutArgs(a)): Parameters<ConversationPutArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "conversation_put",
            &parts,
            a.db,
            DaemonCommand::ConversationPut(hades_core::conversations::model::PutParams {
                conversation: a.conversation,
                part: a.part,
                sha256: a.sha256,
                body: a.body,
            }),
        )
        .await
    }

    #[tool(
        description = "Remove a conversation from the database, or some of its parts: the text, the passages, the vectors and the links that were stored with them. `dry_run: true` changes nothing. The reply names the parts, and counts in `links`, by collection, the authored links that end at them. Those links are never removed, and point at nothing once their part is gone. `mark: keep` leaves one row with the key of the conversation, and `conversation_put` refuses it until `mark: lift`. The removal is final: the text comes back only when the front end sends it again. Requires provisioning, and writes only into the client's own database."
    )]
    async fn conversation_forget(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<ConversationForgetArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "conversation_forget",
            &parts,
            a.db,
            DaemonCommand::ConversationForget(hades_core::conversations::model::ForgetParams {
                conversation: a.conversation,
                parts: a.parts,
                dry_run: a.dry_run.unwrap_or(false),
                mark: a.mark,
            }),
        )
        .await
    }

    // One tool for each workspace operation (g8). Which credential may call
    // which is the service's to say, so every client is shown all eleven.

    #[tool(
        description = "The workspaces of a database: id, name, purpose, who created each, its counts of live entries and of pending and committed proposals, and its last change, newest change first. At most 100, a reply ends early at 1 MiB, and partial is true when more exist. No argument returns the rest. A workspace is scratch space, and nothing in one is in the graph. discarded lists the discarded ones in place of the live ones. A database with no workspace returns none."
    )]
    async fn workspace_list(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceListArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "workspace_list",
            &parts,
            a.db,
            DaemonCommand::WorkspaceRead(ReadRequest {
                operation: ReadOp::List {
                    discarded: a.discarded.unwrap_or(false),
                },
            }),
        )
        .await
    }

    #[tool(
        description = "One workspace and its entries, oldest first. An entry is an item (a pointer to a row, with an optional excerpt), a pin (a pointer with a note and a seen flag) or a note (text on the workspace or on another entry). Each entry names who added it: the credential, its role and the user it acts for. The first page also lists up to 100 pending proposals without their drafts, and workspace_proposals returns the drafts. At most limit entries a call (default 100, most 500), and a reply ends early at 1 MiB. more is the after value of the next page. kinds keeps only the named kinds. Removed entries are left out unless removed is true. Refused: an id that is not a workspace of this database."
    )]
    async fn workspace_state(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceStateArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "workspace_state",
            &parts,
            a.db,
            DaemonCommand::WorkspaceRead(ReadRequest {
                operation: ReadOp::State {
                    workspace: a.workspace,
                    kinds: a.kinds.unwrap_or_default(),
                    removed: a.removed.unwrap_or(false),
                    after: a.after,
                    limit: a.limit,
                },
            }),
        )
        .await
    }

    #[tool(
        description = "The events of one workspace, oldest first: each write with the credential that made it, its role, the user it acts for, the time, the request and its result. Each event carries the hash of the one before it. At most limit events a call (default 100, most 500), and a reply ends early at 1 MiB. more is the after value of the next page. A deleted workspace returns one event, the delete."
    )]
    async fn workspace_history(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceHistoryArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "workspace_history",
            &parts,
            a.db,
            DaemonCommand::WorkspaceRead(ReadRequest {
                operation: ReadOp::History {
                    workspace: a.workspace,
                    after: a.after,
                    limit: a.limit,
                },
            }),
        )
        .await
    }

    #[tool(
        description = "Makes a workspace with a name and a purpose and returns its id. It is scratch space in the caller's own database, and nothing in it is in the graph. Held for a credential with its own database account, and for an agent of one. Names are not unique. A request_id is remembered for the credential that sent it: the same id with the same arguments returns the first result, and the same id with other arguments is refused with CONFLICT."
    )]
    async fn workspace_create(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceCreateArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Create {
            name: a.name,
            purpose: a.purpose.unwrap_or_default(),
        };
        self.run(
            "workspace_create",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Changes a workspace's name, its purpose, or both. Refused: a discarded workspace, and a call that names neither."
    )]
    async fn workspace_rename(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceRenameArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Rename {
            workspace: a.workspace,
            name: a.name,
            purpose: a.purpose,
        };
        self.run(
            "workspace_rename",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Adds 1 to 100 entries to a workspace in one call, all or none. An item points at a row as collection/key and may carry an excerpt. A pin points at a row and carries a note for the other party. A note carries text, on the workspace or on another entry's id. A pointer names an existing row of this database, in a collection whose name holds only ASCII letters, digits, _ and -, and does not start with _ or hades_. A pointer to a row whose key is . or .. is refused. An item with no excerpt that the workspace already holds is not added again: its id comes back with added false. Returns each entry's id in the order sent. Refused: a pointer to a row that is not there, named by the entry's position counted from 0, more than 100 entries, a call over 256 KiB, and a workspace that would pass 5000 live entries."
    )]
    async fn workspace_add(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceAddArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Add {
            workspace: a.workspace,
            entries: a.entries,
        };
        self.run(
            "workspace_add",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Changes one entry: an item's excerpt, a pin's note or seen flag, or a note's text. revision is the entry's revision as workspace_state reports it, and a stale one is refused with CONFLICT. Refused: a call that names no field, a field the entry's kind does not hold, and a removed entry."
    )]
    async fn workspace_change(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceChangeArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Change {
            workspace: a.workspace,
            entry: a.entry,
            revision: a.revision,
            excerpt: a.excerpt,
            note: a.note,
            seen: a.seen,
            text: a.text,
        };
        self.run(
            "workspace_change",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Marks one entry removed. It stays in history, and workspace_state leaves it out unless removed is true. Nothing is erased, and no tool brings a removed entry back. revision is the entry's revision, and a stale one is refused with CONFLICT."
    )]
    async fn workspace_remove(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceRemoveArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Remove {
            workspace: a.workspace,
            entry: a.entry,
            revision: a.revision,
        };
        self.run(
            "workspace_remove",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Hides a workspace from workspace_list. Its entries and history stay, and workspace_restore brings it back. A discarded workspace takes no other write and no decision on its proposals."
    )]
    async fn workspace_discard(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceOnlyArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Discard {
            workspace: a.workspace,
        };
        self.run(
            "workspace_discard",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Brings a discarded workspace back into workspace_list. Refused: a workspace that is being deleted."
    )]
    async fn workspace_restore(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceOnlyArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = WriteOp::Restore {
            workspace: a.workspace,
        };
        self.run(
            "workspace_restore",
            &parts,
            a.db,
            workspace_write(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Erases a discarded workspace with its entries, its proposals and its history, and leaves one event that records who deleted it and when. The request_ids of the erased writes are forgotten with them. The rows go in batches. finished is false when a large workspace was not done within the call, and the same call again continues it. Once a delete has begun, the workspace takes no other write, and restore is refused. Returns the counts erased. Held for the credential that owns the database, so an agent's credential is refused. Refused: a workspace that is not discarded, and one with a committed proposal."
    )]
    async fn workspace_delete(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceOnlyArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "workspace_delete",
            &parts,
            a.db,
            workspace_decide(
                a.request_id,
                a.label,
                DecideOp::Delete {
                    workspace: a.workspace,
                },
            ),
        )
        .await
    }

    #[tool(
        description = "Proposals by status, oldest first: pending (the default), committed, declined or retracted. Each holds its id, revision and draft, a copy of the evidence it cites, and who proposed, last revised and decided it: the credential, its role and the user it acts for. A declined one holds the reason when one was given, and a committed one holds the ids it created. workspace keeps one workspace's. Without it, proposals of discarded workspaces are left out. At most limit a call (default 100, most 500), and a reply ends early at 1 MiB. more is the after value of the next page."
    )]
    async fn workspace_proposals(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceProposalsArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.run(
            "workspace_proposals",
            &parts,
            a.db,
            DaemonCommand::WorkspaceRead(ReadRequest {
                operation: ReadOp::Proposals {
                    status: a.status.unwrap_or_default(),
                    workspace: a.workspace,
                    after: a.after,
                    limit: a.limit,
                },
            }),
        )
        .await
    }

    #[tool(
        description = "Records a draft of a note or a link in a workspace. Nothing reaches the graph until the credential that owns the database commits it. kind is node or edge. A node takes label, text, is, is_not and links. An edge takes from, to, relation and text. Both take graph, evidence, inferred and rationale. graph names an authored graph and defaults to notes. An edge ends at a node of that graph, a document or a code file that exists now. evidence lists up to 10 entry ids of the same workspace, and a copy of each is kept with the draft. An inferred draft carries a rationale. Returns the proposal id and revision 1. Refused: a field the kind does not hold, an end or an entry that is not there, a draft over 64 KiB, evidence over 128 KiB, and a workspace with 500 pending proposals."
    )]
    async fn workspace_propose(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceProposeArgs>,
    ) -> Result<CallToolResult, McpError> {
        let draft = match flat_draft(&a.kind, a.draft) {
            Ok(draft) => draft,
            Err(reason) => return gate_refusal("INVALID_PARAMS", reason),
        };
        let operation = WriteOp::Propose {
            workspace: a.workspace,
            draft,
        };
        self.run(
            "workspace_propose",
            &parts,
            a.db,
            workspace_write(a.request_id, a.sender_label, operation),
        )
        .await
    }

    #[tool(
        description = "Replaces the draft of a pending proposal, whoever proposed it, and records who revised it. The arguments are the whole new draft, as in workspace_propose. The evidence is copied again as it is now. revision is the proposal's revision, and a stale one is refused with CONFLICT. Returns the new revision. Refused: a proposal that is committed, declined or retracted."
    )]
    async fn workspace_revise(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceReviseArgs>,
    ) -> Result<CallToolResult, McpError> {
        let draft = match flat_draft(&a.kind, a.draft) {
            Ok(draft) => draft,
            Err(reason) => return gate_refusal("INVALID_PARAMS", reason),
        };
        let operation = WriteOp::Revise {
            proposal: a.proposal,
            revision: a.revision,
            draft,
        };
        self.run(
            "workspace_revise",
            &parts,
            a.db,
            workspace_write(a.request_id, a.sender_label, operation),
        )
        .await
    }

    #[tool(
        description = "Writes a pending proposal to the graph, all of it or none. revision is the one that was reviewed, and any other is refused with CONFLICT. Each row records who first proposed it, everybody who revised it and who committed it. A statement of a note names who wrote the draft that was committed. Returns the ids created, and a repeat returns the same ids. The rows are found by graph_neighbors, graph_traverse and db_get. They are not embedded, so db_query does not find them. Held for the credential that owns the database: an agent's credential is refused. Refused: an edge end that no longer exists, and an evidence entry that changed or was removed after the revision was recorded."
    )]
    async fn workspace_commit(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceProposalArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = DecideOp::Commit {
            proposal: a.proposal,
            revision: a.revision,
        };
        self.run(
            "workspace_commit",
            &parts,
            a.db,
            workspace_decide(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Closes a pending proposal with an optional reason of up to 2000 bytes. Nothing is written to the graph, and the proposal stays readable under status declined. Held for the credential that owns the database: an agent's credential is refused, for its own proposals too."
    )]
    async fn workspace_decline(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceDeclineArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = DecideOp::Decline {
            proposal: a.proposal,
            revision: a.revision,
            reason: a.reason,
        };
        self.run(
            "workspace_decline",
            &parts,
            a.db,
            workspace_decide(a.request_id, a.label, operation),
        )
        .await
    }

    #[tool(
        description = "Removes the rows a commit created, and no other row. The proposal stays readable under status retracted. revision is the committed one. Returns the ids removed, and under already_gone the ids that were missing before. Held for the credential that owns the database: an agent's credential is refused. Refused: a proposal that is not committed, a row another edge ends at, and a row that no longer carries the proposal's stamp."
    )]
    async fn workspace_retract(
        &self,
        Extension(parts): Extension<Parts>,
        Parameters(a): Parameters<WorkspaceProposalArgs>,
    ) -> Result<CallToolResult, McpError> {
        let operation = DecideOp::Retract {
            proposal: a.proposal,
            revision: a.revision,
        };
        self.run(
            "workspace_retract",
            &parts,
            a.db,
            workspace_decide(a.request_id, a.label, operation),
        )
        .await
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for HadesMcpServer {
    // The eras this endpoint serves, newest first. 2024-11-05 (HTTP+SSE) is
    // not served: it needs a held-open stream, which a stateless endpoint
    // cannot offer.
    fn supported_protocol_versions(&self) -> std::borrow::Cow<'static, [ProtocolVersion]> {
        std::borrow::Cow::Owned(vec![
            ProtocolVersion::V_2026_07_28,
            ProtocolVersion::V_2025_11_25,
            ProtocolVersion::V_2025_06_18,
            ProtocolVersion::V_2025_03_26,
        ])
    }

    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                rmcp::model::Implementation::new("hades", env!("CARGO_PKG_VERSION"))
                    .with_title("HADES knowledge graph"),
            )
            // What a client reads before it looks at a single tool, so it
            // carries the three things that otherwise cost a round trip each:
            // which profile to search, how the traversal graph is resolved,
            // and that ingest is a job rather than a call. Authored KG writes
            // have their own collections so source ingest retains its owner.
            .with_instructions(
                "HADES knowledge-graph tools. Every result is the HADES JSON \
             envelope: {success, data, error, error_code}. `orient` gives an overview \
             of a database's collections, and `db` names the database.\n\n\
             Searching: `db_query` takes a collection *profile*, not a collection. \
             `codebase` holds code and the default profile holds documents. Each is \
             embedded with a different model adapter, and the two do not share a \
             vector space.\n\n\
             Traversal: `graph_traverse` and `graph_neighbors` resolve the graph \
             when the database has exactly one, and otherwise the error names the \
             graphs to choose from. A code graph built by ingest is \
             `codebase_graph`. `graph_list` reports each graph with its edge \
             definitions, which name the real edge collections.\n\n\
             Building a graph: `kg_create` creates an authored graph in an existing \
             database. `create_database` creates a database, and is refused to a \
             client with its own database account. `kg_add_node` adds keyed nodes \
             and `kg_add_edge` links them to other authored nodes or existing `documents` and \
             `codebase_files`. `graph_list` reports the result. \
             `ingest_start` takes one directory and routes every \
             file by extension, code to the analyzers and documents to extraction, \
             into the same graph. It returns a job id at once, because ingests \
             run for minutes, and `ingest_status` reports progress. Files \
             nothing claims are listed under `unrouted` rather than skipped.\n\n\
             Workspaces: a workspace is scratch space in a database, kept in the hades_ws_ \
             collections. workspace_list, workspace_state and workspace_history read it. \
             workspace_create, workspace_rename, workspace_add, workspace_change, \
             workspace_remove, workspace_discard and workspace_restore write it, for a \
             credential with its own database account and for an agent of one. \
             workspace_delete is held for the credential that owns the database. \
             workspace_propose and workspace_revise stage a note or a link, and \
             workspace_proposals lists them. workspace_commit writes one to the graph, \
             workspace_decline closes one and workspace_retract removes what a commit wrote. \
             Those three are held for the credential that owns the database. Each write \
             is recorded with the credential that made it and the user it acts for. An \
             agent's credential writes workspaces only: task_create, task_update and every \
             provisioning tool are refused to it.\n\n\
             Limits: this endpoint runs at the agent access tier, so raw AQL, \
             purge, insert and graph drop are unavailable. `create_database`, \
             `db_schema_init`, `ingest_start`, and `kg_*` writes need provisioning, \
             which is off unless the operator enabled it. A client with its own database \
             account reads and writes only its own database, whatever the prefixes, and \
             `create_database` is refused to it. For any other client these writes act \
             only on databases whose names match the operator's provisioning prefixes, \
             including when `db` is omitted. `ingest_start` reads only from specific \
             directories. \
             `db_schema_init` seeds only a database with no schema yet; it never \
             replaces one. A policy refusal names what would have been permitted, and \
             the same request is refused again. `MCP_BUSY` (every dispatch slot in \
             use), `MCP_SHUTTING_DOWN` and `DATABASE_UNAVAILABLE` report the \
             endpoint's state at that moment, and the same request can succeed \
             once it changes.\n\n\
             Home map: a client with its own database account may hold a map of its home \
             folder, one row for each folder and file. `home_list` pages it, takes a folder \
             or a file by path, and gives each row's path. `db_get`, `db_lookup`, \
             `graph_neighbors` and `graph_traverse` on the graph `home_map` read the stored \
             rows, which hold a folder key and a name and no path. A traversal with no graph \
             named is refused while the database holds two graphs. The map holds names, sizes \
             and times, never file content. An agent of that client reads the same map. \
             `home_apply` writes it. `home_choose` holds which folders and files are chosen \
             for reading, and `home_put` takes the front end's copy of a chosen file. \
             `home_ingest` reads the chosen files, and `home_forget` removes readings on \
             request. All five need provisioning. `conversation_put` and \
             `conversation_forget` store and remove parts of the client's own \
             conversations with an agent, and need provisioning too. A stored part is found \
             by `db_query` beside the documents, with `kind: conversation`.\n\n\
             Ownership: `ingest_start` rewrites rows and edges its files own. \
             `kg_add_node` and `kg_add_edge` write into separate authored \
             collections, so re-ingest does not replace those rows. An authored \
             edge can become dangling if its ingested endpoint is later removed.",
            )
    }
}

// ---------------------------------------------------------------------------
// Router / serve
// ---------------------------------------------------------------------------

/// The SDK collects the raw body itself, so Axum extractor-only limits do not apply.
pub(super) async fn enforce_body_limit(request: Request, next: Next) -> Response {
    enforce_body_limit_with_timeout(request, next, Duration::from_secs(15)).await
}

async fn enforce_body_limit_with_timeout(
    request: Request,
    next: Next,
    budget: Duration,
) -> Response {
    static BODIES: std::sync::LazyLock<tokio::sync::Semaphore> =
        std::sync::LazyLock::new(|| tokio::sync::Semaphore::new(64));
    let Ok(_permit) = BODIES.try_acquire() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "MCP request capacity is full",
        )
            .into_response();
    };
    let (parts, body) = request.into_parts();
    let bytes = match tokio::time::timeout(budget, axum::body::to_bytes(body, MAX_BODY)).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            use std::error::Error;
            if error
                .source()
                .is_some_and(|source| source.is::<http_body_util::LengthLimitError>())
            {
                return (StatusCode::PAYLOAD_TOO_LARGE, "MCP request exceeds 16 MiB")
                    .into_response();
            }
            return (StatusCode::BAD_REQUEST, "failed to read MCP request body").into_response();
        }
        Err(_) => {
            return (StatusCode::REQUEST_TIMEOUT, "MCP request body timed out").into_response();
        }
    };
    if let Some(answer) = answered_before_rmcp(&bytes) {
        return answer;
    }
    next.run(Request::from_parts(parts, axum::body::Body::from(bytes)))
        .await
}

/// Answer the calls that rmcp must not see, because it could repeat or log what
/// they carry, and in a `home_put` that can be a part of a file (g13 step 2).
///
/// - Arguments that are not an object: rmcp answers with the value itself.
/// - A `tools/call` without an `id`, which is a notification: JSON-RPC gives it no
///   reply, and nothing is run for it. rmcp drops one too, but how it logs what it
///   drops is its own matter. This is the transport's answer to any notification.
///
/// Every other call goes on as it is, one that cannot be read here too.
fn answered_before_rmcp(body: &[u8]) -> Option<Response> {
    use serde_json::value::RawValue;
    // Of a field that is given twice the last one counts, as for rmcp.
    type Fields<'a> = std::collections::HashMap<String, &'a RawValue>;

    let message: Fields = serde_json::from_slice(body).ok()?;
    let is_call = message
        .get("method")
        .and_then(|method| serde_json::from_str::<String>(method.get()).ok())
        .is_some_and(|method| method == "tools/call");
    let Some(id) = message.get("id") else {
        return is_call.then(|| StatusCode::ACCEPTED.into_response());
    };
    let params: Fields = serde_json::from_str(message.get("params")?.get()).ok()?;
    let arguments = params.get("arguments")?.get();
    if arguments.starts_with('{') || arguments == "null" {
        return None;
    }
    let refusal = serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": -32602, "message": "the arguments of a call are a JSON object"},
    });
    Some(axum::Json(refusal).into_response())
}

/// Refuse any `/mcp` request that is not HTTP/1.0 or HTTP/1.1 with 505.
///
/// axum's `serve` uses hyper-util's auto builder, and feature unification turns
/// on its `http2` feature in this build, so the listener accepts h2c with prior
/// knowledge. One admitted HTTP/2 connection could then multiplex many
/// requests, each buffering a response of up to 2 MiB. Held to HTTP/1.x, one
/// admitted connection is one request at a time, so the 64-connection cap
/// bounds buffered responses. This runs outermost, before the bearer check and
/// body collection, so a refused request costs neither.
async fn require_http1(request: Request, next: Next) -> Response {
    match request.version() {
        Version::HTTP_10 | Version::HTTP_11 => next.run(request).await,
        _ => (
            StatusCode::HTTP_VERSION_NOT_SUPPORTED,
            "the MCP endpoint speaks HTTP/1.1 only\n",
        )
            .into_response(),
    }
}

/// Check the Origin allowlist before any listener opens.
///
/// An entry is `scheme://host:port`, `scheme://host:*` or the literal `null`,
/// with scheme `http` or `https`. rmcp matches entries as given, so one that
/// cannot match (no port, a path, userinfo) would silently refuse the client
/// it was written for; refusing it at startup names the entry instead.
pub fn validate_allowed_origins(entries: &[String]) -> Result<Vec<String>> {
    entries
        .iter()
        .map(|entry| {
            validate_origin_entry(entry).map_err(|why| {
                anyhow::anyhow!(
                    "invalid MCP allowed origin {entry:?}: {why} \
                     (expected scheme://host:port, scheme://host:*, or null)"
                )
            })
        })
        .collect()
}

/// Validate one entry and return it in the form rmcp matches.
///
/// rmcp 3.14 lowercases scheme and host on both sides of the comparison
/// (`normalize_host` in its streamable-HTTP tower), so `HTTP://App.Example:8080`
/// is a working entry; lowercasing here keeps the logged list equal to what rmcp
/// holds instead of refusing a spelling it would accept.
fn validate_origin_entry(entry: &str) -> std::result::Result<String, &'static str> {
    if entry.eq_ignore_ascii_case("null") {
        return Ok("null".to_string());
    }
    let Some((scheme, rest)) = entry.split_once("://") else {
        return Err("not a scheme://host:port origin");
    };
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err("the scheme must be http or https");
    }
    if rest.contains(['/', '?', '#']) {
        return Err("an origin has no path, query or fragment");
    }
    if rest.contains('@') {
        return Err("an origin has no userinfo");
    }
    if rest.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("contains whitespace");
    }
    // The port is whatever follows the last colon outside an IPv6 bracket.
    let (host, port) = match rest.rsplit_once(':') {
        Some((host, port)) if !(host.starts_with('[') && !host.ends_with(']')) => (host, port),
        _ => return Err("it has no port"),
    };
    if host.is_empty() || host == "[]" {
        return Err("it has no host");
    }
    if !host.starts_with('[') {
        if !host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        {
            return Err("the host is not a valid name");
        }
        // http::Uri rejects these, so rmcp would silently drop the entry.
        if host
            .split('.')
            .any(|label| label.is_empty() || label.starts_with('-') || label.ends_with('-'))
        {
            return Err("a host label is empty or starts or ends with '-'");
        }
    } else {
        // http::Uri takes any URI characters between the brackets, so `[zz]`
        // reached rmcp and could never match an Origin. A zone id is accepted
        // because http::Uri parses one, in RFC 6874's `%25` form only;
        // browsers never send one, so it only serves a non-browser client.
        let inner = &host[1..host.len() - 1];
        let (address, zone) = match inner.split_once("%25") {
            Some((address, zone)) => (address, Some(zone)),
            None => (inner, None),
        };
        if address.parse::<std::net::Ipv6Addr>().is_err() {
            return Err("the host in brackets is not an IPv6 address");
        }
        if zone.is_some_and(|zone| {
            zone.is_empty()
                || !zone
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-._~".contains(c))
        }) {
            return Err("the IPv6 zone id after %25 is empty or not plain characters");
        }
    }
    // `u16::from_str` would accept `+80`, which http::Uri refuses.
    if port != "*"
        && (port.is_empty()
            || !port.bytes().all(|b| b.is_ascii_digit())
            || port.parse::<u16>().is_err())
    {
        return Err("the port must be a number up to 65535, or *");
    }
    Ok(format!("{scheme}://{}:{port}", host.to_ascii_lowercase()))
}

/// Build the axum application: bearer-gated `/mcp`, open `/healthz`.
///
/// `allowed_hosts` feeds the transport's Host-header validation (MCP
/// DNS-rebinding protection). The SDK default only allows localhost
/// forms, which would 400 every LAN client — the bind address must be
/// included explicitly.
fn build_router(
    config: HadesConfig,
    gate: DispatchGate,
    clients: Arc<ClientPolicies>,
    allowed_hosts: Vec<String>,
    allowed_origins: Vec<String>,
    extra_dbs: &[String],
    rmcp_shutdown: CancellationToken,
) -> Result<Router> {
    let pools = PoolCache::new(
        config,
        extra_dbs,
        clients.endpoint().provisioning.database_prefixes.clone(),
    )?
    .with_owned(clients.owned_databases());
    let pools = Arc::new(pools);
    Ok(build_router_with(
        Arc::new(ArangoDispatcher { pools }),
        gate,
        clients,
        allowed_hosts,
        allowed_origins,
        rmcp_shutdown,
    ))
}

/// [`build_router`] over any [`Dispatcher`], so protocol tests can drive the
/// real router and middleware without ArangoDB. A client's policy reaches the
/// tools only through [`require_bearer`], which attaches it to each accepted
/// request.
fn build_router_with(
    dispatcher: Arc<dyn Dispatcher>,
    gate: DispatchGate,
    clients: Arc<ClientPolicies>,
    allowed_hosts: Vec<String>,
    allowed_origins: Vec<String>,
    rmcp_shutdown: CancellationToken,
) -> Router {
    // Layers run outermost last: version, then bearer, then body collection.
    let mcp_router = Router::new()
        .nest_service(
            "/mcp",
            mcp_service(
                dispatcher,
                gate,
                allowed_hosts,
                allowed_origins,
                rmcp_shutdown,
            ),
        )
        .layer(middleware::from_fn(enforce_body_limit))
        .layer(middleware::from_fn_with_state(clients, require_bearer))
        .layer(middleware::from_fn(require_http1));

    Router::new()
        .route(
            "/healthz",
            get(|| async { axum::Json(serde_json::json!({"status": "ok"})) }),
        )
        .merge(mcp_router)
}

/// The rmcp service mounted at `/mcp`, without the authentication middleware.
/// Kept separate so a test can mount it bare and prove a call without an
/// [`Authority`] is refused.
fn mcp_service(
    dispatcher: Arc<dyn Dispatcher>,
    gate: DispatchGate,
    allowed_hosts: Vec<String>,
    allowed_origins: Vec<String>,
    rmcp_shutdown: CancellationToken,
) -> StreamableHttpService<HadesMcpServer, NeverSessionManager> {
    StreamableHttpService::new(
        move || Ok(HadesMcpServer::new(dispatcher.clone(), gate.clone())),
        Default::default(),
        StreamableHttpServerConfig::default()
            // Stateless in both protocol eras: no `Mcp-Session-Id` is minted
            // or required, so a restart or a second replica loses nothing.
            .with_legacy_session_mode(false)
            // Plain `application/json`: nothing holds a stream open.
            .with_json_response(true)
            .with_allowed_hosts(allowed_hosts)
            // Enforced with an empty list by default: a browser page cannot
            // script the endpoint unless the operator listed its origin.
            // Requests without an `Origin` header (agents, curl) are not
            // browsers and pass; the bearer token still gates them.
            .with_allowed_origins(allowed_origins)
            .enforce_origin_validation()
            .with_max_request_body_bytes(MAX_BODY)
            // rmcp's own token, cancelled only after the dispatch drain
            // (ruling R7, `EndpointShutdown`): cancelling it answers every
            // waiting call with a bodiless 500, so it must not fire while a
            // dispatch that could still finish is running. Dispatches are
            // detached and drained by the gate, so this ends only the waits.
            .with_cancellation_token(rmcp_shutdown),
    )
}

/// Build the full application for a bound listener: host allowlist from
/// the bind address, bearer gate, pool cache. Fallible — call this
/// BEFORE spawning the serve task so a bad configuration stops daemon
/// startup instead of dying silently in a background task.
pub fn build_app(
    addr: &SocketAddr,
    config: HadesConfig,
    clients: ClientPolicies,
    allowed_origins: Vec<String>,
    extra_dbs: &[String],
    gate: DispatchGate,
    rmcp_shutdown: CancellationToken,
) -> Result<Router> {
    // Host allowlist: localhost forms for on-box clients, plus the bind
    // address itself for LAN clients (a port-less entry matches any port).
    let allowed_hosts = vec![
        "localhost".to_string(),
        "127.0.0.1".to_string(),
        "::1".to_string(),
        addr.ip().to_string(),
    ];
    build_router(
        config,
        gate,
        Arc::new(clients),
        allowed_hosts,
        allowed_origins,
        extra_dbs,
        rmcp_shutdown,
    )
}

/// Serve a pre-built application over TLS until `shutdown` fires, then finish
/// the requests already in flight. Pass [`EndpointShutdown::listener_token`],
/// never the rmcp token (ruling R7).
///
/// The connection cap admits a connection before its handshake, so the 64
/// slots bound handshakes too (s11).
pub async fn serve_app(
    listener: tokio::net::TcpListener,
    tls: Arc<rustls::ServerConfig>,
    app: Router,
    shutdown: CancellationToken,
) -> Result<()> {
    serve_on(
        super::mcp_tls::TlsListener::new(
            super::transport_limits::AdmittedListener(listener),
            tls,
            super::mcp_tls::HANDSHAKE_TIMEOUT,
        ),
        app,
        shutdown,
    )
    .await
}

/// [`serve_app`] over any listener. Tests serve a plain `TcpListener` here so
/// they do not take slots from the process-wide connection cap, which another
/// test fills on purpose.
pub(super) async fn serve_on<L>(listener: L, app: Router, shutdown: CancellationToken) -> Result<()>
where
    L: axum::serve::Listener,
    L::Addr: std::fmt::Display + std::fmt::Debug,
    PeerCertificate: for<'a> Connected<IncomingStream<'a, L>>,
{
    let addr = listener.local_addr().context("mcp listener local_addr")?;
    tracing::info!(%addr, "mcp endpoint listening");
    // Each request carries the certificate its connection proved, which is
    // where `require_bearer` reads it (g9).
    let app = app.into_make_service_with_connect_info::<PeerCertificate>();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move { shutdown.cancelled_owned().await })
        .await
        .context("mcp server error")?;
    tracing::info!("mcp endpoint stopped");
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
use super::cursor_mock;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reading_tool_publishes_draft_fields_and_excludes_human_actions() {
        let schema = serde_json::to_value(schemars::schema_for!(ReadingProposeArgs)).unwrap();
        let draft = &schema["$defs"]["Draft"];
        for field in ["highlight", "standing", "basis", "inferred"] {
            assert!(draft["properties"].get(field).is_some());
            assert!(
                draft["required"]
                    .as_array()
                    .unwrap()
                    .contains(&serde_json::json!(field))
            );
        }
        assert!(
            serde_json::from_value::<ReadingAgentAction>(
                serde_json::json!({"action":"accept","id":"proposal","proposal_revision":1})
            )
            .is_err()
        );
    }
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use tower::ServiceExt;

    fn test_config() -> HadesConfig {
        let mut config = HadesConfig::default();
        config.database.name = Some("bident_burn".to_string());
        config
    }

    fn test_router() -> Router {
        build_router(
            test_config(),
            DispatchGate::new(DISPATCH_PERMITS),
            Arc::new(ClientPolicies::single(
                "tok",
                ConnectionPolicy::agent_only(),
            )),
            vec!["127.0.0.1".to_string(), "localhost".to_string()],
            Vec::new(),
            &[],
            CancellationToken::new(),
        )
        .unwrap()
    }

    /// The request context a tool sees behind `require_bearer` on an
    /// agent-only endpoint: request parts carrying that `Authority`.
    fn agent_parts() -> Parts {
        let (mut parts, ()) = HttpRequest::new(()).into_parts();
        parts.extensions.insert(Authority {
            policy: ConnectionPolicy::agent_only(),
            default_db: None,
            account: None,
        });
        parts
    }

    #[tokio::test]
    async fn mcp_smell_report_dispatches_database_only_under_agent_policy() {
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result": [], "hasMore": false}),
        )])
        .await;
        let config = HadesConfig::with_database("fixture");
        let cache = Arc::new(PoolCache::new(config.clone(), &[], Vec::new()).unwrap());
        cache.pools.write().await.insert(
            (None, "fixture".into()),
            (Arc::new(config), Arc::new(mock.pool.clone())),
        );
        let server = HadesMcpServer::new(
            Arc::new(ArangoDispatcher { pools: cache }),
            DispatchGate::new(DISPATCH_PERMITS),
        );
        let result = server
            .smell_report(
                Extension(agent_parts()),
                Parameters(SmellReportArgs {
                    db: None,
                    path: "nonexistent/stored-file.rs".into(),
                }),
            )
            .await
            .unwrap();
        assert_ne!(result.is_error, Some(true), "{result:?}");
        let serialized = serde_json::to_string(&result).unwrap();
        assert!(serialized.contains("stored_graph"), "{serialized}");
        let request = mock.event("POST cursor").await;
        assert_eq!(request["bindVars"]["path"], "nonexistent/stored-file.rs");
        assert!(
            request["query"]
                .as_str()
                .unwrap()
                .contains("FOR e IN compliance_edges")
        );
    }

    /// Answers every call with one fixed envelope and records the frame it
    /// was given, so a tool's result shape is testable without ArangoDB.
    struct CannedDispatcher {
        response: DaemonResponse,
        frames: Arc<Mutex<Vec<serde_json::Value>>>,
    }

    impl Dispatcher for CannedDispatcher {
        fn dispatch(
            &self,
            _target: DbTarget,
            _policy: ConnectionPolicy,
            payload: Vec<u8>,
        ) -> BoxFuture<'static, Result<DaemonResponse, DispatchError>> {
            self.frames
                .lock()
                .unwrap()
                .push(serde_json::from_slice(&payload).unwrap());
            let response = self.response.clone();
            async move { Ok(response) }.boxed()
        }
    }

    async fn call_db_figure(
        response: DaemonResponse,
    ) -> (Result<CallToolResult, McpError>, Vec<serde_json::Value>) {
        let frames = Arc::new(Mutex::new(Vec::new()));
        let server = HadesMcpServer::new(
            Arc::new(CannedDispatcher {
                response,
                frames: frames.clone(),
            }),
            DispatchGate::new(DISPATCH_PERMITS),
        );
        let result = server
            .db_figure(
                Extension(agent_parts()),
                Parameters(DbFigureArgs {
                    db: Some("bident_burn".into()),
                    figure_key: "lake_fig_0".into(),
                }),
            )
            .await;
        let frames = frames.lock().unwrap().clone();
        (result, frames)
    }

    #[tokio::test]
    async fn db_figure_answers_with_text_then_an_image_block() {
        let (result, frames) = call_db_figure(DaemonResponse::ok(serde_json::json!({
            "figure_key": "lake_fig_0",
            "parent_key": "lake",
            "kind": "file",
            "source_rel": "corpus/lake.png",
            "mime_type": "image/jpeg",
            "width": 30,
            "height": 20,
            "data_base64": "/9j/AAAA",
        })))
        .await;
        let result = result.unwrap();
        assert_ne!(result.is_error, Some(true), "{result:?}");
        assert_eq!(result.content.len(), 2, "{result:?}");
        let text = result.content[0].as_text().expect("first block is text");
        let envelope: serde_json::Value = serde_json::from_str(&text.text).unwrap();
        assert_eq!(envelope["success"], true);
        assert_eq!(envelope["data"]["figure_key"], "lake_fig_0");
        assert_eq!(envelope["data"]["source_rel"], "corpus/lake.png");
        assert!(
            !text.text.contains("data_base64"),
            "the picture rides in the image block only: {}",
            text.text
        );
        let image = result.content[1]
            .as_image()
            .expect("second block is an image");
        assert_eq!(image.mime_type, "image/jpeg");
        assert_eq!(image.data, "/9j/AAAA");

        // The frame names the figure and carries no scope: the service sets
        // that from the transport.
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0]["command"], "db.figure");
        assert_eq!(
            frames[0]["params"],
            serde_json::json!({"figure_key": "lake_fig_0"})
        );
    }

    #[tokio::test]
    async fn a_refused_figure_is_one_error_text_block() {
        let (result, _) = call_db_figure(DaemonResponse::err(
            "FIGURE_REFUSED",
            "outside_attach_root: figure 'lake_fig_0' (source_rel 'corpus/lake.png') ...",
        ))
        .await;
        let result = result.unwrap();
        assert_eq!(result.is_error, Some(true), "{result:?}");
        assert_eq!(result.content.len(), 1);
        let text = &result.content[0].as_text().unwrap().text;
        assert!(text.contains("FIGURE_REFUSED"), "{text}");
        assert!(text.contains("outside_attach_root: "), "{text}");
    }

    #[tokio::test]
    async fn a_figure_over_the_response_cap_is_refused_not_sent() {
        // The handler's budget keeps a real picture under the cap; this is
        // the backstop if it ever did not.
        let (result, _) = call_db_figure(DaemonResponse::ok(serde_json::json!({
            "figure_key": "lake_fig_0",
            "mime_type": "image/jpeg",
            "data_base64": "A".repeat(MAX_RESPONSE),
        })))
        .await;
        let error = result.unwrap_err();
        assert!(
            error.message.contains("MCP_RESPONSE_TOO_LARGE"),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn mcp_lookup_forwards_indexed_query_at_network_agent_ceiling() {
        let mut mock = cursor_mock::Mock::new(vec![
            cursor_mock::Reply::page(serde_json::json!({"indexes":[{"id":"nodes/2","name":"by_ident","type":"persistent","fields":["ident"]}]})),
            cursor_mock::Reply::page(serde_json::json!({"result":[{"ident":"wanted","full_text":"requested"}],"hasMore":false})),
        ]).await;
        let config = HadesConfig::with_database("fixture");
        let cache = Arc::new(PoolCache::new(config.clone(), &[], Vec::new()).unwrap());
        cache.pools.write().await.insert(
            (None, "fixture".into()),
            (Arc::new(config), Arc::new(mock.pool.clone())),
        );
        let server = HadesMcpServer::new(
            Arc::new(ArangoDispatcher { pools: cache }),
            DispatchGate::new(DISPATCH_PERMITS),
        );
        let result = server
            .db_lookup(
                Extension(agent_parts()),
                Parameters(DbLookupArgs {
                    db: None,
                    collection: "nodes".into(),
                    field: "ident".into(),
                    value: serde_json::json!("wanted"),
                    limit: Some(2),
                    fields: Some(vec!["ident".into(), "full_text".into()]),
                }),
            )
            .await
            .unwrap();
        assert_ne!(result.is_error, Some(true), "{result:?}");
        mock.event("GET index?collection=nodes").await;
        let query = mock.event("POST cursor").await;
        assert_eq!(query["bindVars"]["value"], "wanted");
        assert_eq!(query["bindVars"]["limit"], 2);
        assert_eq!(
            query["bindVars"]["indexes"],
            serde_json::json!(["by_ident"])
        );
        assert_eq!(
            query["bindVars"]["keep"],
            serde_json::json!(["ident", "full_text"])
        );
        assert!(
            query["query"]
                .as_str()
                .unwrap()
                .contains("forceIndexHint: true")
        );
    }

    // --- tokens ------------------------------------------------------------

    #[test]
    fn ct_eq_basics() {
        use super::super::mcp_clients::ct_eq;
        assert!(ct_eq(b"secret", b"secret"));
        assert!(!ct_eq(b"secret", b"secreT"));
        assert!(!ct_eq(b"secret", b"secre"));
        assert!(ct_eq(b"", b""));
    }

    // --- bind policy -------------------------------------------------------

    #[test]
    fn bind_policy_allows_loopback_and_rfc1918() {
        for good in [
            "127.0.0.1:8088",
            "192.168.0.10:8088",
            "10.1.2.3:8088",
            "[::1]:8088",
            "[fd00::1]:8088",
        ] {
            let addr: SocketAddr = good.parse().unwrap();
            assert!(
                ensure_private_bind(&addr).is_ok(),
                "{good} should be allowed"
            );
        }
    }

    #[test]
    fn bind_policy_refuses_public_and_wildcard() {
        for bad in [
            "0.0.0.0:8088",
            "8.8.8.8:8088",
            "[::]:8088",
            "203.0.113.7:80",
        ] {
            let addr: SocketAddr = bad.parse().unwrap();
            assert!(
                ensure_private_bind(&addr).is_err(),
                "{bad} should be refused"
            );
        }
    }

    // --- database allowlist ------------------------------------------------

    /// A pool lookup target: the database a call named, and the calling
    /// client's own default (s30).
    fn t(named: Option<&str>, own: Option<&str>) -> DbTarget {
        DbTarget {
            named: named.map(str::to_string),
            client_default: own.map(str::to_string),
            account: None,
            no_endpoint_default: false,
        }
    }

    /// The target of a reading call on the shared login (g9 step 2).
    fn reading(named: Option<&str>, own: Option<&str>) -> DbTarget {
        DbTarget {
            no_endpoint_default: true,
            ..t(named, own)
        }
    }

    fn account(user: &str) -> Option<Arc<Account>> {
        Some(Arc::new(Account {
            user: user.into(),
            password: format!("pw-{user}").into(),
        }))
    }

    /// A target for a client with an account.
    fn ta(named: Option<&str>, own: Option<&str>, user: &str) -> DbTarget {
        DbTarget {
            named: named.map(str::to_string),
            client_default: own.map(str::to_string),
            account: account(user),
            no_endpoint_default: false,
        }
    }

    /// An endpoint that serves a default, one extra database and one prefix.
    fn wide_cache() -> PoolCache {
        PoolCache::new(
            test_config(),
            &["weavertools_v2".to_string()],
            vec!["mcp_".to_string()],
        )
        .unwrap()
    }

    /// The text of a refusal's "(served: ...)" list.
    fn served(err: &str) -> &str {
        let start = err.find("(served: ").expect("refusal lists what is served") + 9;
        let end = start + err[start..].find(')').expect("served list is closed");
        &err[start..end]
    }

    #[tokio::test]
    async fn db_allowlist_defaults_to_configured_database_only() {
        let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        // Default database resolves.
        assert!(cache.entry_for(&t(None, None)).await.is_ok());
        assert!(cache.entry_for(&t(Some("bident_burn"), None)).await.is_ok());
        // Anything else — including a production database name — is
        // refused before any pool is built.
        let err = cache
            .entry_for(&t(Some("NestedLearning"), None))
            .await
            .unwrap_err();
        assert!(err.contains("not served"), "unexpected error: {err}");
    }

    #[tokio::test]
    async fn db_allowlist_widens_only_via_explicit_list() {
        let cache =
            PoolCache::new(test_config(), &["weavertools_v2".to_string()], Vec::new()).unwrap();
        assert!(
            cache
                .entry_for(&t(Some("weavertools_v2"), None))
                .await
                .is_ok()
        );
        assert!(cache.entry_for(&t(Some("bident_burn"), None)).await.is_ok());
        assert!(
            cache
                .entry_for(&t(Some("NestedLearning"), None))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn a_client_default_is_used_when_a_call_names_no_database() {
        let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        let (config, _) = cache.entry_for(&t(None, Some("alpha_kg"))).await.unwrap();
        assert_eq!(config.database.name.as_deref(), Some("alpha_kg"));
        let (config, _) = cache
            .entry_for(&t(Some("alpha_kg"), Some("alpha_kg")))
            .await
            .unwrap();
        assert_eq!(config.database.name.as_deref(), Some("alpha_kg"));
    }

    #[tokio::test]
    async fn a_client_without_a_default_gets_the_endpoint_database() {
        let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        let (config, _) = cache.entry_for(&t(None, None)).await.unwrap();
        assert_eq!(config.database.name.as_deref(), Some("bident_burn"));
    }

    #[tokio::test]
    async fn a_client_default_is_served_to_that_client_only() {
        let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        let err = cache
            .entry_for(&t(Some("alpha_kg"), Some("beta_kg")))
            .await
            .unwrap_err();
        assert!(err.contains("not served"), "{err}");
        assert_eq!(served(&err), "beta_kg, bident_burn", "{err}");
        // The endpoint's own database stays readable by a client with a default.
        assert!(
            cache
                .entry_for(&t(Some("bident_burn"), Some("beta_kg")))
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn a_cached_pool_does_not_serve_another_clients_default() {
        let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        cache.entry_for(&t(None, Some("alpha_kg"))).await.unwrap();
        assert!(cache.entry_for(&t(Some("alpha_kg"), None)).await.is_err());
        assert!(
            cache
                .entry_for(&t(Some("alpha_kg"), Some("beta_kg")))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn a_default_equal_to_the_endpoint_database_is_listed_once() {
        let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        let err = cache
            .entry_for(&t(Some("other"), Some("bident_burn")))
            .await
            .unwrap_err();
        assert_eq!(served(&err), "bident_burn", "{err}");
    }

    // --- a reading call names its database (g9 step 2) ----------------------

    #[tokio::test]
    async fn a_reading_call_with_no_database_is_refused_and_lists_the_served_names() {
        let cache = wide_cache();
        let err = cache.entry_for(&reading(None, None)).await.unwrap_err();
        assert_eq!(
            err,
            "this credential has no database of its own, and a reading call runs only \
             against a named one: `db` was empty (served: bident_burn, weavertools_v2), \
             or name it with one of the provisionable prefixes: mcp_"
        );
        assert!(cache.pools.read().await.is_empty());

        // With no prefix there is nothing to add after the list.
        let narrow = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
        let err = narrow.entry_for(&reading(None, None)).await.unwrap_err();
        assert!(
            err.ends_with("`db` was empty (served: bident_burn)"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn an_empty_reading_call_database_name_is_refused_as_a_name() {
        // `""` and blank text are names to this lookup, invalid ones, so
        // neither can end up at the endpoint's own database.
        let cache = wide_cache();
        for named in ["", "  "] {
            let err = cache
                .entry_for(&reading(Some(named), None))
                .await
                .unwrap_err();
            assert!(err.starts_with("invalid database name"), "{err}");
        }
        assert!(cache.pools.read().await.is_empty());
    }

    #[tokio::test]
    async fn a_reading_call_uses_the_clients_own_default() {
        let cache = wide_cache();
        let (config, _) = cache
            .entry_for(&reading(None, Some("alpha_kg")))
            .await
            .unwrap();
        assert_eq!(config.database.name.as_deref(), Some("alpha_kg"));
    }

    #[tokio::test]
    async fn a_reading_call_may_name_the_endpoint_database() {
        let cache = wide_cache();
        let (config, _) = cache
            .entry_for(&reading(Some("bident_burn"), None))
            .await
            .unwrap();
        assert_eq!(config.database.name.as_deref(), Some("bident_burn"));
    }

    #[tokio::test]
    async fn the_refusal_lists_no_owned_database() {
        let cache = wide_cache().with_owned(["weavertools_v2".to_string()]);
        let err = cache.entry_for(&reading(None, None)).await.unwrap_err();
        assert!(err.contains("a reading call runs only"), "{err}");
        assert!(!err.contains("weavertools_v2"), "{err}");
    }

    // --- a client's own account (s34) --------------------------------------

    #[tokio::test]
    async fn an_account_client_gets_its_own_database_under_its_own_login() {
        let cache = wide_cache();
        for named in [None, Some("alpha_kb")] {
            let (config, pool) = cache
                .entry_for(&ta(named, Some("alpha_kb"), "alpha"))
                .await
                .unwrap();
            assert_eq!(pool.database(), "alpha_kb");
            assert_eq!(config.database.username, "alpha");
            assert_eq!(
                config.database.password.as_ref().map(|p| p.expose()),
                Some("pw-alpha")
            );
        }
    }

    #[tokio::test]
    async fn an_account_client_is_refused_every_other_database() {
        let cache = wide_cache();
        // The endpoint default, an --mcp-dbs name, a provisionable name (Review
        // Focus 3) and another client's database.
        for other in ["bident_burn", "weavertools_v2", "mcp_beta", "beta_kb"] {
            let err = cache
                .entry_for(&ta(Some(other), Some("alpha_kb"), "alpha"))
                .await
                .unwrap_err();
            assert_eq!(
                err,
                format!("database '{other}' is not held for this client (held: alpha_kb)")
            );
        }
    }

    #[tokio::test]
    async fn an_account_client_with_no_database_is_refused() {
        let cache = wide_cache();
        for named in [None, Some("bident_burn"), Some("mcp_beta")] {
            let err = cache
                .entry_for(&ta(named, None, "alpha"))
                .await
                .unwrap_err();
            assert_eq!(err, "this client holds no database");
        }
    }

    #[tokio::test]
    async fn two_logins_never_share_a_pool() {
        // Review Focus 4. The clients file forbids this pairing; the cache must
        // not depend on that.
        let cache = wide_cache();
        let a = cache
            .entry_for(&ta(None, Some("bident_burn"), "alpha"))
            .await
            .unwrap();
        let b = cache
            .entry_for(&ta(None, Some("bident_burn"), "beta"))
            .await
            .unwrap();
        let shared = cache.entry_for(&t(None, None)).await.unwrap();
        assert!(!Arc::ptr_eq(&a.1, &b.1) && !Arc::ptr_eq(&a.1, &shared.1));
        assert_eq!(b.0.database.username, "beta");
        assert_eq!(shared.0.database.username, test_config().database.username);
    }

    #[tokio::test]
    async fn an_owned_database_is_refused_to_every_other_caller() {
        let owned = ["bident_burn", "weavertools_v2", "mcp_alpha"];
        let cache = wide_cache().with_owned(owned.map(str::to_string));
        // The endpoint default (named or not), an --mcp-dbs name, a name under a
        // provisionable prefix, and a caller whose own default is the owned name.
        for (named, own) in [
            (None, None),
            (Some("bident_burn"), None),
            (Some("weavertools_v2"), Some("other_kb")),
            (Some("mcp_alpha"), None),
            (None, Some("mcp_alpha")),
        ] {
            let err = cache.entry_for(&t(named, own)).await.unwrap_err();
            assert!(err.contains("is not served by this endpoint"), "{err}");
            for name in owned {
                assert!(!served(&err).split(", ").any(|s| s == name), "{err}");
            }
        }
        // The owner still gets its database.
        let (_, pool) = cache
            .entry_for(&ta(None, Some("mcp_alpha"), "alpha"))
            .await
            .unwrap();
        assert_eq!(pool.database(), "mcp_alpha");
    }

    #[tokio::test]
    async fn a_database_nobody_owns_is_served_as_before() {
        let cache = wide_cache().with_owned(["alpha_kb".to_string()]);
        assert!(cache.entry_for(&t(None, None)).await.is_ok());
        assert!(
            cache
                .entry_for(&t(Some("weavertools_v2"), None))
                .await
                .is_ok()
        );
        assert!(cache.entry_for(&t(Some("mcp_new"), None)).await.is_ok());
    }

    /// A stand-in for ArangoDB on a private socket: answers every request as a
    /// created database and hands its request line and body to the test.
    fn created_database_stub(
        socket: &std::path::Path,
    ) -> tokio::sync::mpsc::UnboundedReceiver<(String, serde_json::Value)> {
        let listener = tokio::net::UnixListener::bind(socket).unwrap();
        let (seen, requests) = tokio::sync::mpsc::unbounded_channel();
        let app = Router::new().fallback(move |request: Request| {
            let seen = seen.clone();
            async move {
                let line = format!("{} {}", request.method(), request.uri().path());
                let body = axum::body::to_bytes(request.into_body(), 4096)
                    .await
                    .unwrap();
                let body = serde_json::from_slice(&body).unwrap_or_default();
                seen.send((line, body)).unwrap();
                axum::Json(serde_json::json!({"error": false, "code": 201, "result": true}))
            }
        });
        tokio::spawn(async move { axum::serve(listener, app).await });
        requests
    }

    /// With the endpoint default owned by an account client, `create_database`
    /// is about the name it is given, not about that default (s34). The wall
    /// itself stays: no pool opens the owned database on the shared login.
    #[tokio::test]
    async fn an_owned_endpoint_default_does_not_block_creating_another_database() {
        let clients = ClientSet::from_entries(vec![
            ("laptop".into(), ClientTier::Provision, "tok-a".into()),
            ("builder".into(), ClientTier::Provision, "tok-b".into()),
            ("reader".into(), ClientTier::Read, "tok-c".into()),
            ("fresh".into(), ClientTier::Provision, "tok-d".into()),
        ])
        .with_account("laptop", "laptop")
        .with_default_db("laptop", "mcp_alpha")
        .with_account("fresh", "fresh"); // an account that holds no database
        let accounts = AccountSet::from_entries(&[
            ("laptop", "laptop", "pw-laptop"),
            ("fresh", "fresh", "pw-fresh"),
        ]);
        let endpoint = ConnectionPolicy::agent_with_provisioning(service::ProvisioningLimits {
            database_prefixes: vec!["mcp_".into()],
            ingest_roots: vec![],
        });
        let policies = ClientPolicies::new(clients, &accounts, &endpoint, None).unwrap();

        // Pinned to two sockets of this test, so nothing here can reach a real
        // ArangoDB. Nothing listens on the read one.
        let dir = tempfile::tempdir().unwrap();
        let socket = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
        let mut requests = created_database_stub(&dir.path().join("rw.sock"));
        let mut config = HadesConfig::with_database("mcp_alpha");
        config.database.sockets.readonly = Some(socket("ro.sock"));
        config.database.sockets.readwrite = Some(socket("rw.sock"));
        config.database.sockets.fallback = false;
        let pools = Arc::new(
            PoolCache::new(config, &[], vec!["mcp_".into()])
                .unwrap()
                .with_owned(policies.owned_databases()),
        );
        let server = HadesMcpServer::new(
            Arc::new(ArangoDispatcher {
                pools: pools.clone(),
            }),
            DispatchGate::new(DISPATCH_PERMITS),
        );
        let create = async |token: &str, name: &str| {
            let (mut parts, ()) = HttpRequest::new(()).into_parts();
            parts
                .extensions
                .insert(policies.authorize(token, None).unwrap());
            let args = CreateDatabaseArgs { name: name.into() };
            let result = server
                .create_database(Extension(parts), Parameters(args))
                .await
                .unwrap();
            (
                result.is_error != Some(true),
                serde_json::to_string(&result).unwrap(),
            )
        };

        let (ok, text) = create("tok-b", "mcp_new").await;
        assert!(ok, "{text}");
        let (line, body) = requests.try_recv().unwrap();
        assert_eq!(line, "POST /_db/_system/_api/database");
        assert_eq!(body, serde_json::json!({"name": "mcp_new"}));

        // Everything that refused a name before still does: an owned name, a
        // name under no prefix, a read client, and both kinds of account client.
        for (token, name, want) in [
            ("tok-b", "mcp_alpha", "may not create database 'mcp_alpha'"),
            ("tok-b", "other", "may not create database 'other'"),
            ("tok-c", "mcp_new", "ACCESS_DENIED"),
            ("tok-a", "mcp_new", "holds one database and creates none"),
            ("tok-d", "mcp_new", "this client holds no database"),
        ] {
            let (ok, text) = create(token, name).await;
            assert!(!ok && text.contains(want), "{name}: {text}");
        }
        assert!(requests.try_recv().is_err(), "a refused create was sent");

        // The owned default is still closed to the shared login, named or not,
        // and no pool on that login was left behind by the creation.
        for named in [None, Some("mcp_alpha")] {
            let err = pools.entry_for(&t(named, None)).await.unwrap_err();
            assert!(err.contains("is not served by this endpoint"), "{err}");
        }
        {
            let cached = pools.pools.read().await;
            assert!(cached.keys().all(|(login, _)| login.is_some()));
            for name in ["mcp_alpha", "_system"] {
                assert!(!cached.contains_key(&(None, name.to_string())), "{name}");
            }
        }
        // The handler names `_system` itself, so the request seen above does
        // not show which database the context was opened on. This does.
        let (config, pool) = pools.creation_entry().unwrap();
        assert_eq!(config.database.name.as_deref(), Some("_system"));
        assert_eq!(pool.database(), "_system");
    }

    #[test]
    fn a_clients_account_reaches_its_authority() {
        let clients = ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "tok-a".into()),
            ("beta".into(), ClientTier::Read, "tok-b".into()),
        ])
        .with_account("alpha", "alpha-login")
        .with_default_db("alpha", "alpha_kb");
        let accounts = AccountSet::from_entries(&[("alpha", "alpha-login", "pw-alpha")]);
        let policies =
            ClientPolicies::new(clients, &accounts, &ConnectionPolicy::agent_only(), None).unwrap();

        let alpha = policies.authorize("tok-a", None).unwrap();
        assert_eq!(
            alpha.account.as_ref().map(|a| a.user.as_str()),
            Some("alpha-login")
        );
        assert_eq!(alpha.default_db.as_deref(), Some("alpha_kb"));
        assert_eq!(
            alpha.policy.database_scope,
            DatabaseScope::Own(Some("alpha_kb".into()))
        );

        let beta = policies.authorize("tok-b", None).unwrap();
        assert_eq!(beta.account, None);
        assert_eq!(beta.policy.database_scope, DatabaseScope::Transport);
    }

    /// `alpha` lists the first fingerprint, `beta` the second and `gamma` none
    /// (g9). Every token holds `S3cret`, so one search finds any that leaks.
    fn certificate_policies() -> (ClientPolicies, CertFingerprint, CertFingerprint) {
        let (a, b) = (CertFingerprint::of_der(b"a"), CertFingerprint::of_der(b"b"));
        let entry = |name: &str| {
            let token = format!("{name}-token-S3cret");
            (name.to_string(), ClientTier::Read, token)
        };
        let clients = ClientSet::from_entries(vec![entry("alpha"), entry("beta"), entry("gamma")])
            .with_cert("alpha", a)
            .with_cert("beta", b);
        let endpoint = ConnectionPolicy::agent_only();
        let policies =
            ClientPolicies::new(clients, &AccountSet::default(), &endpoint, None).unwrap();
        (policies, a, b)
    }

    #[test]
    fn a_token_and_a_certificate_must_select_the_same_entry() {
        let (policies, a, b) = certificate_policies();
        let select = |token: &str, certificate: Option<CertFingerprint>| {
            policies
                .authorize(token, certificate.as_ref())
                .map(|authority| authority.policy.caller.unwrap())
        };
        assert_eq!(select("alpha-token-S3cret", Some(a)), Ok("alpha".into()));
        assert_eq!(select("beta-token-S3cret", Some(b)), Ok("beta".into()));
        assert_eq!(select("gamma-token-S3cret", None), Ok("gamma".into()));
        assert_eq!(
            select("alpha-token-S3cret", None),
            Err(Refused::CertificateMissing {
                client: "alpha".into()
            })
        );
        assert_eq!(
            select("alpha-token-S3cret", Some(b)),
            Err(Refused::CertificateOfAnother {
                client: "alpha".into(),
                presented: b
            })
        );
        assert_eq!(
            select("gamma-token-S3cret", Some(a)),
            Err(Refused::CertificateNotListed {
                client: "gamma".into(),
                presented: a
            })
        );
        assert_eq!(
            select("wrong-S3cret", Some(a)),
            Err(Refused::UnknownToken {
                certificate_of: Some("alpha".into())
            })
        );
        assert_eq!(
            select("wrong-S3cret", None),
            Err(Refused::UnknownToken {
                certificate_of: None
            })
        );
    }

    #[test]
    fn a_refusal_names_the_client_and_the_fingerprint_and_never_the_token() {
        let (policies, a, b) = certificate_policies();
        for (token, certificate, want) in [
            (
                "alpha-token-S3cret",
                None,
                "the token of MCP client 'alpha' came with no certificate, and its entry lists one"
                    .to_string(),
            ),
            (
                "alpha-token-S3cret",
                Some(b),
                format!(
                    "the token of MCP client 'alpha' came with certificate {b}, and its entry \
                     lists another"
                ),
            ),
            (
                "gamma-token-S3cret",
                Some(a),
                format!(
                    "the token of MCP client 'gamma' came with certificate {a}, and its entry \
                     lists none"
                ),
            ),
            (
                "wrong-S3cret",
                Some(a),
                "a connection that proved the certificate of MCP client 'alpha' sent a token \
                 that is no client's"
                    .to_string(),
            ),
            ("wrong-S3cret", None, "the token is no client's".to_string()),
        ] {
            let refused = policies
                .authorize(token, certificate.as_ref())
                .err()
                .unwrap();
            assert_eq!(refused.to_string(), want);
            assert!(!format!("{refused} {refused:?}").contains("S3cret"));
        }
    }

    #[test]
    fn a_client_without_an_account_has_every_owned_database_reserved() {
        let clients = ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "tok-a".into()),
            ("beta".into(), ClientTier::Read, "tok-b".into()),
            ("gamma".into(), ClientTier::Read, "tok-c".into()),
        ])
        .with_account("alpha", "alpha")
        .with_default_db("alpha", "alpha_kb")
        .with_account("gamma", "gamma")
        .with_default_db("gamma", "gamma_kb")
        .with_default_db("beta", "shared_kb");
        let accounts =
            AccountSet::from_entries(&[("alpha", "alpha", "pw-a"), ("gamma", "gamma", "pw-g")]);
        let policies =
            ClientPolicies::new(clients, &accounts, &ConnectionPolicy::agent_only(), None).unwrap();
        let mut reserved = policies
            .authorize("tok-b", None)
            .unwrap()
            .policy
            .reserved_databases;
        reserved.sort();
        assert_eq!(
            reserved,
            vec!["alpha_kb".to_string(), "gamma_kb".to_string()]
        );
        // An account client is held by its Own scope instead.
        assert!(
            policies
                .authorize("tok-a", None)
                .unwrap()
                .policy
                .reserved_databases
                .is_empty()
        );
    }

    /// The case where the reserved names decide (s34): a `read` client may
    /// create nothing anyway, but a `provision` client on the shared login
    /// could take a user's database name that matches a prefix.
    #[test]
    fn a_provision_client_without_an_account_cannot_take_an_owned_name() {
        let clients = ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "tok-a".into()),
            ("beta".into(), ClientTier::Provision, "tok-b".into()),
        ])
        .with_account("alpha", "alpha")
        .with_default_db("alpha", "alpha_kb");
        let accounts = AccountSet::from_entries(&[("alpha", "alpha", "pw-a")]);
        let endpoint = ConnectionPolicy::agent_with_provisioning(service::ProvisioningLimits {
            database_prefixes: vec!["alpha_".into()],
            ingest_roots: vec![],
        });
        let policies = ClientPolicies::new(clients, &accounts, &endpoint, None).unwrap();
        let beta = policies.authorize("tok-b", None).unwrap().policy;
        assert!(!beta.permits_database("alpha_kb"));
        // The prefix is in effect, so only the reserved name was refused.
        assert!(beta.permits_database("alpha_other"));
    }

    #[test]
    fn a_client_with_an_account_and_no_loaded_login_stops_startup() {
        let clients =
            ClientSet::from_entries(vec![("alpha".into(), ClientTier::Read, "tok-a".into())])
                .with_account("alpha", "alpha")
                .with_default_db("alpha", "alpha_kb");
        let endpoint = ConnectionPolicy::agent_only();
        let error = ClientPolicies::new(clients.clone(), &AccountSet::default(), &endpoint, None)
            .err()
            .expect("a missing login must stop startup");
        assert!(format!("{error:#}").contains("'alpha'"), "{error:#}");
        // A login for a different account is no better than none.
        let wrong = AccountSet::from_entries(&[("alpha", "someone-else", "pw")]);
        assert!(ClientPolicies::new(clients, &wrong, &endpoint, None).is_err());
    }

    /// g13 step 2: no policy of the endpoint, its own included, leaves the user
    /// files open, and only an account client that holds a database has a folder.
    #[test]
    fn the_user_files_are_closed_on_every_policy_of_the_endpoint() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let limits = super::super::mcp_user_files::limits(1, 1, 0).unwrap();
        let files = UserFilesRoot::load(tmp.path(), limits, &[]).unwrap();
        let clients = ClientSet::from_entries(vec![
            ("plain".into(), ClientTier::Read, "tok-p".into()),
            // Before its user, whose folder it sees (g8).
            ("reader".into(), ClientTier::Read, "tok-r".into()),
            ("alpha".into(), ClientTier::Read, "tok-a".into()),
        ])
        .with_account("alpha", "alpha")
        .with_default_db("alpha", "alpha_kb")
        .with_agent("reader", "alpha");
        let accounts =
            AccountSet::from_entries(&[("alpha", "alpha", "pw"), ("reader", "alpha", "pw")]);
        let endpoint = ConnectionPolicy::agent_only();
        let policies = ClientPolicies::new(clients, &accounts, &endpoint, Some(&files)).unwrap();

        let closed = Some(files.dir());
        assert_eq!(policies.endpoint().closed_dir.as_deref(), closed);
        for token in ["tok-p", "tok-r", "tok-a"] {
            let policy = policies.authorize(token, None).unwrap().policy;
            assert_eq!(policy.closed_dir.as_deref(), closed, "{token}");
        }
        assert_eq!(
            policies.user_files(),
            [("alpha".to_string(), files.for_database("alpha_kb").unwrap())]
        );
        let pools = policies.user_pools(&test_config());
        assert_eq!(pools.len(), 1);
        assert_eq!(pools[0].0.database(), "alpha_kb");
        assert_eq!(pools[0].1, files.for_database("alpha_kb").unwrap());
    }

    #[test]
    fn owned_databases_are_the_account_clients_databases() {
        let clients = ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "tok-a".into()),
            ("beta".into(), ClientTier::Read, "tok-b".into()),
            ("gamma".into(), ClientTier::Read, "tok-c".into()),
        ])
        .with_account("alpha", "alpha")
        .with_default_db("alpha", "alpha_kb")
        .with_default_db("beta", "shared_kb")
        .with_account("gamma", "gamma"); // an account that holds no database
        let accounts =
            AccountSet::from_entries(&[("alpha", "alpha", "pw-a"), ("gamma", "gamma", "pw-g")]);
        let policies =
            ClientPolicies::new(clients, &accounts, &ConnectionPolicy::agent_only(), None).unwrap();
        assert_eq!(policies.owned_databases(), vec!["alpha_kb".to_string()]);
    }

    // --- an agent of a user (g8) -------------------------------------------

    /// The user `alpha` on the account `alpha-login`, its agent `reader`, and
    /// `beta` with neither.
    fn a_user_and_its_agent() -> ClientSet {
        ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "tok-a".into()),
            ("reader".into(), ClientTier::Read, "tok-r".into()),
            ("beta".into(), ClientTier::Read, "tok-b".into()),
        ])
        .with_account("alpha", "alpha-login")
        .with_default_db("alpha", "alpha_kb")
        .with_agent("reader", "alpha")
    }

    #[test]
    fn an_agent_gets_its_users_database_and_login() {
        let accounts = AccountSet::from_entries(&[
            ("alpha", "alpha-login", "pw-alpha"),
            ("reader", "alpha-login", "pw-alpha"),
        ]);
        let endpoint = ConnectionPolicy::agent_with_provisioning(service::ProvisioningLimits {
            database_prefixes: vec!["mcp_".into()],
            ingest_roots: vec!["/srv/hades-ingest".into()],
        });
        let policies =
            ClientPolicies::new(a_user_and_its_agent(), &accounts, &endpoint, None).unwrap();
        let reader = policies.authorize("tok-r", None).unwrap();
        assert_eq!(reader.default_db.as_deref(), Some("alpha_kb"));
        assert_eq!(
            reader.account.as_ref().map(|a| a.user.as_str()),
            Some("alpha-login")
        );
        // The agent is held by its scope, as its user is. The names are for the
        // client that has neither.
        assert!(reader.policy.reserved_databases.is_empty());
        assert_eq!(
            policies
                .authorize("tok-b", None)
                .unwrap()
                .policy
                .reserved_databases,
            vec!["alpha_kb".to_string()]
        );
        assert_eq!(policies.owned_databases(), vec!["alpha_kb".to_string()]);

        assert_eq!(reader.policy.role, CallerRole::Agent);
        assert_eq!(reader.policy.workspace, WorkspaceGrant::Write);
        assert_eq!(reader.policy.acts_for.as_deref(), Some("alpha"));
        assert_eq!(reader.policy.caller.as_deref(), Some("reader"));
        assert!(!reader.policy.allow_provisioning);
        assert_eq!(
            reader.policy.database_scope,
            DatabaseScope::Own(Some("alpha_kb".into()))
        );
    }

    /// Two users and an agent of each, from the files an operator writes to the
    /// authority of a request (g8). With one user, code that gave an agent some
    /// user's database or login would look right.
    #[test]
    fn each_agent_gets_its_own_users_database_and_login() {
        use sha2::{Digest, Sha256};
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        for account in ["login-a", "login-b"] {
            let path = dir.path().join(format!("{account}.password"));
            std::fs::write(&path, format!("pw-{account}\n")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        }
        let entry = |name: &str, rest: &str| {
            let hash: String = Sha256::digest(format!("tok-{name}"))
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            format!("  - name: {name}\n    tier: read\n    token_sha256: {hash}\n{rest}")
        };
        let entries = [
            entry(
                "laptop",
                "    arango_user: login-a\n    default_db: laptop_kb\n",
            ),
            entry("reader", "    agent_of: laptop\n"),
            entry(
                "desk",
                "    arango_user: login-b\n    default_db: desk_kb\n",
            ),
            entry("scout", "    agent_of: desk\n"),
        ];
        // Users first, agents first, and each user before the other.
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]] {
            let file = dir.path().join("mcp-clients.yaml");
            let body = order.map(|i| entries[i].as_str()).concat();
            std::fs::write(&file, format!("clients:\n{body}")).unwrap();
            let clients = ClientSet::load(&file).unwrap();
            let accounts = AccountSet::load(&clients, Some(dir.path()), true).unwrap();
            // Two accounts, whatever number of clients logs in to them.
            assert_eq!(accounts.len(), 2);
            let policies =
                ClientPolicies::new(clients, &accounts, &ConnectionPolicy::agent_only(), None)
                    .unwrap();

            use CallerRole::{Agent, Person};
            use WorkspaceGrant::{Decide, Write};
            for (name, role, workspace, user, database, login) in [
                ("laptop", Person, Decide, "laptop", "laptop_kb", "login-a"),
                ("reader", Agent, Write, "laptop", "laptop_kb", "login-a"),
                ("desk", Person, Decide, "desk", "desk_kb", "login-b"),
                ("scout", Agent, Write, "desk", "desk_kb", "login-b"),
            ] {
                let got = policies.authorize(&format!("tok-{name}"), None).unwrap();
                let at = format!("{name} in order {order:?}");
                assert_eq!(got.policy.role, role, "{at}");
                assert_eq!(got.policy.workspace, workspace, "{at}");
                assert_eq!(got.policy.acts_for.as_deref(), Some(user), "{at}");
                assert_eq!(got.policy.caller.as_deref(), Some(name), "{at}");
                assert_eq!(
                    got.policy.database_scope,
                    DatabaseScope::Own(Some(database.into())),
                    "{at}"
                );
                assert_eq!(got.default_db.as_deref(), Some(database), "{at}");
                let account = got.account.unwrap();
                assert_eq!(account.user, login, "{at}");
                assert_eq!(account.password.expose(), format!("pw-{login}"), "{at}");
            }

            let held = |name: &str| {
                let got = policies.authorize(&format!("tok-{name}"), None).unwrap();
                (got.account.unwrap(), got.default_db)
            };
            let (reader, scout) = (held("reader"), held("scout"));
            assert_eq!(reader, held("laptop"));
            assert_eq!(scout, held("desk"));
            assert_ne!(reader.0, scout.0);
            assert_ne!(reader.1, scout.1);
        }
    }

    /// Without this an agent would run on the shared login, which `None` means.
    #[test]
    fn an_agent_with_no_loaded_login_stops_startup() {
        for reader in [
            None,
            // Its user's entry name is not its user's account.
            Some(("reader", "alpha", "pw-other")),
            Some(("reader", "someone-else", "pw-other")),
        ] {
            let mut entries = vec![("alpha", "alpha-login", "pw-alpha")];
            entries.extend(reader);
            let error = ClientPolicies::new(
                a_user_and_its_agent(),
                &AccountSet::from_entries(&entries),
                &ConnectionPolicy::agent_only(),
                None,
            )
            .err()
            .expect("a missing login must stop startup");
            assert_eq!(
                format!("{error:#}"),
                "MCP client 'reader' is an agent of 'alpha', but no login was loaded for that \
                 user's account"
            );
        }
    }

    /// A certificate selects an entry and not the user behind it (g8, g9), so an
    /// agent is not reached with its user's certificate, nor the user with its
    /// agent's.
    #[test]
    fn a_certificate_selects_the_agent_or_its_user_and_never_both() {
        let (a, b) = (CertFingerprint::of_der(b"a"), CertFingerprint::of_der(b"b"));
        let accounts = AccountSet::from_entries(&[
            ("alpha", "alpha-login", "pw-alpha"),
            ("reader", "alpha-login", "pw-alpha"),
        ]);
        let resolve = |clients: ClientSet| {
            ClientPolicies::new(clients, &accounts, &ConnectionPolicy::agent_only(), None).unwrap()
        };
        let policies = resolve(
            a_user_and_its_agent()
                .with_cert("alpha", a)
                .with_cert("reader", b),
        );
        for (token, certificate, name, role, workspace) in [
            (
                "tok-r",
                b,
                "reader",
                CallerRole::Agent,
                WorkspaceGrant::Write,
            ),
            (
                "tok-a",
                a,
                "alpha",
                CallerRole::Person,
                WorkspaceGrant::Decide,
            ),
        ] {
            let got = policies.authorize(token, Some(&certificate)).unwrap();
            assert_eq!(got.policy.caller.as_deref(), Some(name));
            assert_eq!((got.policy.role, got.policy.workspace), (role, workspace));
            assert_eq!(got.policy.acts_for.as_deref(), Some("alpha"));
            assert_eq!(
                got.policy.database_scope,
                DatabaseScope::Own(Some("alpha_kb".into()))
            );
            assert_eq!(got.default_db.as_deref(), Some("alpha_kb"));
            assert_eq!(got.account.unwrap().user, "alpha-login");
        }

        let refusal = |policies: &ClientPolicies, token: &str, certificate: Option<&_>| {
            policies.authorize(token, certificate).err().unwrap()
        };
        let another = |client: &str, presented| Refused::CertificateOfAnother {
            client: client.into(),
            presented,
        };
        assert_eq!(refusal(&policies, "tok-r", Some(&a)), another("reader", a));
        assert_eq!(refusal(&policies, "tok-a", Some(&b)), another("alpha", b));
        assert_eq!(
            refusal(&policies, "tok-r", None),
            Refused::CertificateMissing {
                client: "reader".into()
            }
        );

        // The agent's entry lists none, and its user's lists one.
        let policies = resolve(a_user_and_its_agent().with_cert("alpha", a));
        let got = policies.authorize("tok-r", None).unwrap();
        assert_eq!(got.policy.role, CallerRole::Agent);
        for presented in [a, b] {
            assert_eq!(
                refusal(&policies, "tok-r", Some(&presented)),
                Refused::CertificateNotListed {
                    client: "reader".into(),
                    presented,
                }
            );
        }
    }

    /// An agent runs in the pool its user runs in, `create_database` included:
    /// that call never gets the `_system` context on the shared login, which
    /// has no cached pool to be seen by (s34, g8).
    #[tokio::test]
    async fn an_agent_shares_its_users_pool_and_never_gets_the_creation_context() {
        let accounts = AccountSet::from_entries(&[
            ("alpha", "alpha-login", "pw-alpha"),
            ("reader", "alpha-login", "pw-alpha"),
        ]);
        let endpoint = ConnectionPolicy::agent_with_provisioning(service::ProvisioningLimits {
            database_prefixes: vec!["mcp_".into()],
            ingest_roots: vec![],
        });
        let policies =
            ClientPolicies::new(a_user_and_its_agent(), &accounts, &endpoint, None).unwrap();
        // Pinned to sockets nothing listens on, so no call can connect.
        let dir = tempfile::tempdir().unwrap();
        let socket = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
        let mut config = test_config();
        config.database.sockets.readonly = Some(socket("ro.sock"));
        config.database.sockets.readwrite = Some(socket("rw.sock"));
        config.database.sockets.fallback = false;
        let pools = Arc::new(PoolCache::new(config, &[], vec!["mcp_".into()]).unwrap());
        let server = HadesMcpServer::new(
            Arc::new(ArangoDispatcher {
                pools: pools.clone(),
            }),
            DispatchGate::new(DISPATCH_PERMITS),
        );
        let (mut parts, ()) = HttpRequest::new(()).into_parts();
        parts
            .extensions
            .insert(policies.authorize("tok-r", None).unwrap());
        let result = server
            .create_database(
                Extension(parts),
                Parameters(CreateDatabaseArgs {
                    name: "mcp_new".into(),
                }),
            )
            .await
            .unwrap();
        let text = serde_json::to_string(&result).unwrap();
        assert!(
            result.is_error == Some(true) && text.contains("ACCESS_DENIED"),
            "{text}"
        );
        // The refused call went by the agent's own pool. The creation context
        // is never cached, so with it this would be empty.
        let held = (Some("alpha-login".to_string()), "alpha_kb".to_string());
        assert_eq!(
            pools.pools.read().await.keys().cloned().collect::<Vec<_>>(),
            vec![held]
        );

        let mut entries = Vec::new();
        for token in ["tok-a", "tok-r"] {
            let authority = policies.authorize(token, None).unwrap();
            let target = DbTarget {
                named: None,
                client_default: authority.default_db,
                account: authority.account,
                no_endpoint_default: false,
            };
            entries.push(pools.entry_for(&target).await.unwrap());
        }
        assert!(Arc::ptr_eq(&entries[0].1, &entries[1].1));
        assert_eq!(pools.pools.read().await.len(), 1);
    }

    /// A name that only matches a provisionable prefix is chosen by the
    /// caller, so keeping its pool would let one client grow the cache without
    /// end. Names the operator listed, client defaults and accounts are kept.
    #[tokio::test]
    async fn a_name_that_only_matches_a_prefix_leaves_no_cached_pool() {
        let cache = PoolCache::new(
            test_config(),
            &["mcp_listed".to_string()],
            vec!["mcp_".into()],
        )
        .unwrap();
        for i in 0..50 {
            let name = format!("mcp_{i}");
            let (config, _) = cache.entry_for(&t(Some(&name), None)).await.unwrap();
            assert_eq!(config.database.name.as_deref(), Some(name.as_str()));
        }
        assert!(cache.pools.read().await.is_empty());

        for target in [
            t(Some("mcp_listed"), None),
            t(None, None),
            t(None, Some("mcp_own")),
        ] {
            let first = cache.entry_for(&target).await.unwrap();
            let second = cache.entry_for(&target).await.unwrap();
            assert!(Arc::ptr_eq(&first.1, &second.1));
        }
        assert_eq!(cache.pools.read().await.len(), 3);
    }

    // --- database names ----------------------------------------------------

    #[test]
    fn db_name_validation() {
        assert!(is_valid_db_name("weavertools_v2"));
        assert!(is_valid_db_name("bident_burn"));
        assert!(!is_valid_db_name(""));
        assert!(!is_valid_db_name("db/../etc"));
        assert!(!is_valid_db_name(&"x".repeat(65)));
    }

    // --- origin allowlist entries ------------------------------------------

    fn origin_err(entry: &str) -> String {
        let err = validate_allowed_origins(&[entry.to_string()]).unwrap_err();
        format!("{err:#}")
    }

    #[test]
    fn portless_origin_entry_stops_startup() {
        assert!(origin_err("http://a.example").contains("http://a.example"));
    }

    #[test]
    fn unparseable_origin_entry_stops_startup() {
        assert!(origin_err("not a url").contains("not a url"));
    }

    #[test]
    fn origin_with_path_stops_startup() {
        assert!(origin_err("http://a.example:80/x").contains("http://a.example:80/x"));
    }

    #[test]
    fn valid_origin_entries_pass() {
        let entries = vec![
            "http://a.example:8080".to_string(),
            "https://b.example:*".to_string(),
            "null".to_string(),
        ];
        assert_eq!(validate_allowed_origins(&entries).unwrap(), entries);
    }

    #[test]
    fn origin_scheme_host_and_null_are_normalized_like_rmcp() {
        // rmcp lowercases scheme and host on both sides of the comparison, so the
        // returned (and logged) list must be the lowercase form it will match.
        let got = validate_allowed_origins(&[
            "HTTP://App.Example:8080".to_string(),
            "Https://B.Example:*".to_string(),
            "NULL".to_string(),
        ])
        .unwrap();
        assert_eq!(
            got,
            vec!["http://app.example:8080", "https://b.example:*", "null"]
        );
    }

    #[test]
    fn origin_port_must_be_all_ascii_digits() {
        // `u16::from_str` accepts a leading `+`, which http::Uri rejects, so rmcp
        // would silently drop the entry.
        for bad in [
            "http://a.example:+80",
            "http://a.example:-1",
            "http://a.example:",
        ] {
            assert!(
                validate_allowed_origins(&[bad.to_string()]).is_err(),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn origin_host_labels_must_be_well_formed() {
        for bad in [
            "http://a..b:80",
            "http://-:80",
            "http://-a.example:80",
            "http://a-.example:80",
            "http://a.example.:80",
            "http://.a.example:80",
        ] {
            assert!(
                validate_allowed_origins(&[bad.to_string()]).is_err(),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn bracketed_ipv6_hosts_must_be_ipv6_literals() {
        // http::Uri accepts any URI characters inside brackets, so `[zz]` parsed
        // in rmcp yet could never match an Origin a client sends.
        for good in [
            "http://[::1]:8080",
            "https://[2001:db8::1]:*",
            // RFC 6874 zone id, which http::Uri (and so rmcp) also parses.
            "http://[fe80::1%25eth0]:8080",
        ] {
            assert_eq!(
                validate_allowed_origins(&[good.to_string()]).unwrap(),
                vec![good.to_string()],
                "{good:?} must be accepted unchanged"
            );
            // rmcp parses entries with http::Uri; an entry it cannot parse is
            // one HADES must not accept either.
            let base = good.strip_suffix(":*").unwrap_or(good);
            assert!(axum::http::Uri::try_from(base).is_ok(), "{good:?}");
        }
        assert_eq!(
            validate_allowed_origins(&["http://[2001:DB8::1]:80".to_string()]).unwrap(),
            vec!["http://[2001:db8::1]:80".to_string()]
        );
        for bad in [
            "http://[zz]:80",
            "http://[]",
            "http://[]:80",
            "http://[1.2.3.4]:80",
            "http://[::1::2]:80",
            "http://[fe80::1%eth0]:80",
            "http://[fe80::1%25]:80",
            "http://[fe80::1%25e/th]:80",
        ] {
            assert!(
                validate_allowed_origins(&[bad.to_string()]).is_err(),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn other_malformed_origin_entries_are_named_and_refused() {
        for bad in [
            "ftp://a.example:21",
            "http://u@a.example:80",
            "http://a.example:80?x=1",
            "http://a.example:80#f",
            "http://:80",
            "http://a.example:notaport",
            "http://a.example:99999",
            "",
        ] {
            assert!(
                validate_allowed_origins(&[bad.to_string()]).is_err(),
                "{bad:?} must be refused"
            );
        }
    }

    // --- tool surface ------------------------------------------------------

    #[test]
    fn every_registered_tool_name_is_a_listed_tool() {
        // The drain registry takes a `&'static str` per call site, so a typo
        // there would name a tool that does not exist in the shutdown warning.
        let src = include_str!("mcp_server.rs");
        let production = src.split_once("\nmod tests {").unwrap().0;
        let lines: Vec<&str> = production.lines().collect();
        let mut literals = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            // `db_figure` calls `self.call` directly to shape its own result.
            let Some((_, after)) = line
                .split_once("self.run(")
                .or_else(|| line.split_once("self.call("))
            else {
                continue;
            };
            let text = if after.trim().is_empty() {
                lines[i + 1]
            } else {
                after
            };
            // `run` forwards its own `tool` argument to `call`; only call
            // sites that name a tool carry a literal.
            if text.trim_start().starts_with("tool,") {
                continue;
            }
            let name = text.split('"').nth(1).expect("tool name literal");
            literals.push(name.to_string());
        }
        let listed: Vec<String> = HadesMcpServer::tool_router()
            .list_all()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        assert_eq!(listed.len(), 50);
        for name in &literals {
            assert!(listed.contains(name), "{name} is not a listed tool");
        }
        for name in &listed {
            assert!(literals.contains(name), "{name} is never passed to run");
        }
    }

    // Two documents list the tools by hand (#328).
    #[test]
    fn the_documents_name_every_tool() {
        let deployment = include_str!("../../../../docs/mcp-deployment.md");
        let (_, table) = deployment.split_once("## What the endpoint is").unwrap();
        let (table, _) = table.split_once("Every call is serialized").unwrap();
        let vocabulary = include_str!("../../../../docs/model-operation-vocabulary.md");
        for tool in HadesMcpServer::tool_router().list_all() {
            let name = format!("`{}`", tool.name);
            assert!(table.contains(&name), "mcp-deployment.md table: {name}");
            assert!(vocabulary.contains(&name), "vocabulary: {name}");
        }
    }

    #[test]
    fn tool_surface_includes_authored_kg_writes() {
        let router = HadesMcpServer::tool_router();
        let mut names: Vec<String> = router
            .list_all()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                // Provisioning tools are advertised on every endpoint
                // and authorized on none by default: calling one without
                // provisioning returns ACCESS_DENIED naming the permitted
                // prefixes and roots. Advertised rather than hidden so a client
                // learns why it cannot provision instead of concluding the
                // capability does not exist.
                "conversation_forget",
                "conversation_put",
                "create_database",
                "db_collections",
                "db_count",
                "db_figure",
                "db_get",
                "db_list",
                "db_lookup",
                "db_query",
                "db_schema_init",
                "graph_list",
                "graph_neighbors",
                "graph_traverse",
                "home_apply",
                "home_choose",
                "home_forget",
                "home_ingest",
                "home_list",
                "home_put",
                "ingest_start",
                "ingest_status",
                "kg_add_edge",
                "kg_add_node",
                "kg_create",
                "orient",
                "reading_context",
                "reading_propose",
                "smell_report",
                "task_create",
                "task_list",
                "task_show",
                "task_update",
                // The workspace tools are listed for every client in the same
                // way, and the service refuses by credential (g8).
                "workspace_add",
                "workspace_change",
                "workspace_commit",
                "workspace_create",
                "workspace_decline",
                "workspace_delete",
                "workspace_discard",
                "workspace_history",
                "workspace_list",
                "workspace_proposals",
                "workspace_propose",
                "workspace_remove",
                "workspace_rename",
                "workspace_restore",
                "workspace_retract",
                "workspace_revise",
                "workspace_state",
            ]
        );
    }

    #[tokio::test]
    async fn stalled_body_times_out_before_handler_execution() {
        async fn unexpected_handler() -> StatusCode {
            panic!("stalled body must not reach the handler")
        }
        let app = Router::new()
            .route("/mcp", axum::routing::post(unexpected_handler))
            .layer(middleware::from_fn(|request, next| {
                enforce_body_limit_with_timeout(request, next, Duration::from_millis(20))
            }));
        let body = Body::from_stream(futures::stream::pending::<Result<String, std::io::Error>>());
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            app.oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .body(body)
                    .unwrap(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    }

    #[tokio::test]
    async fn chunked_body_limit_applies_before_sdk_collection() {
        let chunks = futures::stream::iter(
            (0..17).map(|_| Ok::<_, std::io::Error>(" ".repeat(1024 * 1024))),
        );
        let response = test_router()
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer tok")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .body(Body::from_stream(chunks))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    // --- http surface ------------------------------------------------------

    #[tokio::test]
    async fn healthz_is_open() {
        let app = test_router();
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn mcp_requires_bearer_token() {
        let app = test_router();
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn mcp_rejects_wrong_token() {
        let app = test_router();
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer wrong")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn lan_host_header_accepted_when_allowlisted() {
        // The SDK's default allowlist is localhost-only, which would 400
        // every LAN client. This pins the fix: the bind address entry
        // admits LAN Host headers (port-less entries match any port).
        let app = build_router(
            test_config(),
            DispatchGate::new(DISPATCH_PERMITS),
            Arc::new(ClientPolicies::single(
                "tok",
                ConnectionPolicy::agent_only(),
            )),
            vec!["192.168.0.10".to_string()],
            Vec::new(),
            &[],
            CancellationToken::new(),
        )
        .unwrap();
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#;
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer tok")
                    .header("host", "192.168.0.10:8088")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .body(Body::from(init))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn unallowlisted_host_header_rejected() {
        let app = test_router(); // allows 127.0.0.1 + localhost only
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer tok")
                    .header("host", "evil.example.com")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn mcp_initialize_succeeds_with_token() {
        let app = test_router();
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#;
        let resp = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer tok")
                    .header("host", "127.0.0.1")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .body(Body::from(init))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = http_body_util::BodyExt::collect(resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        assert_eq!(
            status,
            StatusCode::OK,
            "body: {}",
            String::from_utf8_lossy(&body)
        );
    }

    // --- stateless protocol surface (s10) ---------------------------------

    /// A request in the 2026-07-28 era: the version travels in a header and
    /// in `_meta`, and the method is mirrored in `Mcp-Method`.
    fn modern_request(method: &str, pad: usize) -> HttpRequest<Body> {
        let body = serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": method,
            "params": {"_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
                "io.modelcontextprotocol/clientCapabilities": {},
                "pad": "x".repeat(pad),
            }},
        });
        HttpRequest::builder()
            .method("POST")
            .uri("/mcp")
            .header("authorization", "Bearer tok")
            .header("host", "127.0.0.1")
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .header("mcp-protocol-version", "2026-07-28")
            .header("mcp-method", method)
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    /// The JSON-RPC message in a response. Only plain JSON is accepted:
    /// `json_response(true)` promises `application/json`, and reading an SSE
    /// event here would let a regression to event streams pass unnoticed.
    async fn rpc_body(resp: Response) -> serde_json::Value {
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        assert!(
            content_type.starts_with("application/json"),
            "expected application/json, got {content_type:?}"
        );
        let bytes = http_body_util::BodyExt::collect(resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&bytes)))
    }

    #[tokio::test]
    async fn legacy_initialize_has_no_session_id() {
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}"#;
        let resp = test_router()
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer tok")
                    .header("host", "127.0.0.1")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .body(Body::from(init))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers().get("mcp-session-id").is_none());
        let body = rpc_body(resp).await;
        assert_eq!(body["result"]["protocolVersion"], "2025-11-25");
    }

    #[tokio::test]
    async fn stale_session_id_is_ignored() {
        let resp = test_router()
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer tok")
                    .header("host", "127.0.0.1")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .header("mcp-protocol-version", "2025-11-25")
                    .header("mcp-session-id", "made-up")
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers().get("mcp-session-id").is_none());
    }

    #[tokio::test]
    async fn get_and_delete_are_405() {
        for method in ["GET", "DELETE"] {
            let resp = test_router()
                .oneshot(
                    HttpRequest::builder()
                        .method(method)
                        .uri("/mcp")
                        .header("authorization", "Bearer tok")
                        .header("host", "127.0.0.1")
                        .header("accept", "application/json, text/event-stream")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED, "{method}");
        }
    }

    #[tokio::test]
    async fn tool_list_matches_pre_port_fixture() {
        let resp = test_router()
            .oneshot(modern_request("tools/list", 0))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = rpc_body(resp).await;
        let mut tools: Vec<serde_json::Value> = body["result"]["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t["name"], "description": t["description"],
                    "inputSchema": t["inputSchema"],
                })
            })
            .collect();
        tools.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        assert_eq!(tools.len(), 50);
        let fixture: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("testdata/mcp_tools_list.json")).unwrap();
        assert_eq!(tools, fixture);
    }

    #[tokio::test]
    async fn body_between_4_and_16_mib_is_accepted() {
        // rmcp 2.x capped bodies at 4 MiB; the endpoint promises 16 MiB.
        let resp = test_router()
            .oneshot(modern_request("tools/list", 6 * 1024 * 1024))
            .await
            .unwrap();
        assert_ne!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[test]
    fn response_over_2_mib_becomes_too_large_error() {
        let big = CallToolResult::success(vec![ContentBlock::text("x".repeat(3 * 1024 * 1024))]);
        let err = bound_response(big).unwrap_err();
        assert_eq!(
            err.message,
            "MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB"
        );
        let small = CallToolResult::success(vec![ContentBlock::text("ok")]);
        assert!(bound_response(small).is_ok());
    }
}

#[cfg(test)]
#[path = "mcp_memory_benchmark.rs"]
mod memory_benchmark;

#[cfg(test)]
#[path = "mcp_protocol_tests.rs"]
pub(super) mod protocol_tests;

//! Transport-agnostic daemon request service.
//!
//! Everything between "raw request payload" and "response envelope" lives
//! here: parsing, session resolution, access-tier authorization, dispatch,
//! and error mapping. Transports (the Unix-socket listener today, a network
//! endpoint tomorrow) own only framing and connection lifecycle, and hand
//! each payload to [`handle_request`] together with the [`ConnectionPolicy`]
//! their trust boundary implies.
//!
//! The session tier is a property of the transport, not the request. The
//! policy sets a ceiling; a client-supplied `session` field may restrict a
//! connection below that ceiling but can never raise it. Payload bytes are
//! attacker-controlled on a network transport, so nothing parsed from them
//! participates in granting authority.

use std::path::{Path, PathBuf};
use std::time::Duration;
use tracing::Instrument;

use serde_json::Value;
use tokio::time::timeout;

use crate::config::HadesConfig;
use crate::conversations::model::PUT_SHAPE as CONVERSATION_SHAPE;
use crate::db::ArangoPool;
use crate::dispatch::{
    self, AccessTier, DaemonCommand, DaemonResponse, DispatchError, HandlerError, WriteScope,
};
use crate::figures::AttachScope;
use crate::home::files::UserFiles;
use crate::home::model::PUT_SHAPE;
use crate::workspace::{Caller, CallerRole};

// ---------------------------------------------------------------------------
// Session policy
// ---------------------------------------------------------------------------

/// Whether a session is an AI agent (restricted) or admin (unrestricted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionKind {
    /// Unrestricted — human operator on a trusted local transport.
    Admin,
    /// Restricted — limited to [`AccessTier::Agent`] commands.
    Agent,
}

/// Which databases a connection's provisioning writes may land in.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DatabaseScope {
    /// The transport's own rule: the provisioning prefixes.
    #[default]
    Transport,
    /// A client with its own ArangoDB account (g7): exactly this database,
    /// or none while the user holds no database.
    Own(Option<String>),
}

/// What a connection may do to a workspace (g8). Ordered: each level holds the
/// ones before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum WorkspaceGrant {
    #[default]
    Read,
    /// [`AccessTier::Workspace`] commands.
    Write,
    /// [`AccessTier::Commit`] commands too.
    Decide,
}

/// The authority ceiling a transport grants its connections.
///
/// Constructed by the transport, never from request bytes. A request may
/// self-restrict below the ceiling via its `session` field; requesting a
/// tier above the ceiling is an error, not a silent clamp.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionPolicy {
    /// Guided MCP endpoints allow proposals but deny direct knowledge provisioning.
    pub guided_reading: bool,
    /// Highest tier this connection may operate at.
    pub max_tier: SessionKind,
    /// Whether this connection may invoke [`AccessTier::Provisioning`]
    /// commands: creating a database and starting an ingest.
    ///
    /// Off by default and settable only by the transport, never by a request.
    /// A network transport that turns this on is handing a bearer token the
    /// ability to create databases and to make the daemon read paths off the
    /// server's filesystem, so it comes with [`ProvisioningLimits`] rather
    /// than alone.
    pub allow_provisioning: bool,
    /// What a provisioned connection may name. Ignored when
    /// `allow_provisioning` is false. Under [`DatabaseScope::Own`] its
    /// `database_prefixes` are ignored and its `ingest_roots` still apply (s34).
    pub provisioning: ProvisioningLimits,
    /// Which databases those writes may land in. Every constructor starts at
    /// [`DatabaseScope::Transport`]; only the transport narrows it, for a
    /// client with its own database account (g7, s34).
    pub database_scope: DatabaseScope,
    /// Database names this connection may neither create nor provision,
    /// whatever its prefixes say. The transport fills it for a client without
    /// an account with the names that account clients own (g7, s34):
    /// `db.create_database` names its target in the payload, so no check on the
    /// served pool sees it. Empty in every constructor.
    pub reserved_databases: Vec<String>,
    /// Folders `db.figure` may read a picture's source file from (s15/g6).
    ///
    /// Separate from `provisioning.ingest_roots` because reading a picture
    /// back is not provisioning: an agent-only endpoint may serve pictures
    /// without being able to ingest. The MCP endpoint defaults it to the
    /// ingest roots. See [`Self::attach_scope`] for what empty means.
    pub attach_roots: Vec<PathBuf>,
    /// This user's folder of kept copies (g13 step 2). The transport makes it
    /// from the client's entry. `None` for a client without its own database, on
    /// an endpoint that keeps no copies, and in every constructor.
    pub user_files: Option<UserFiles>,
    /// The folder that holds the kept copies of every user (g13 step 2). Nothing
    /// in it is read by a path, except by `db.figure` in this connection's own
    /// `user_files`. The MCP endpoint sets it on every policy, because the shared
    /// folders above can be links that lead there after the startup check. `None`
    /// in every constructor.
    pub closed_dir: Option<PathBuf>,
    /// The name of the client this connection authenticated as (s11).
    ///
    /// Set only by a transport that tells its clients apart, never from
    /// request bytes. The MCP endpoint sets it from the credential the request
    /// presented. `None` on the Unix socket, whose peer is the local operator.
    /// Every request runs inside a `tracing` span carrying it.
    pub caller: Option<String>,
    /// What kind of caller the transport authenticated (g8). Like the two
    /// fields below, set only by the transport and never from request bytes.
    pub role: CallerRole,
    /// The entry of the user this connection acts for (g8): its own for a
    /// person, the entry that owns the agent for an agent.
    pub acts_for: Option<String>,
    /// What this connection may do to a workspace (g8). Only the grant to decide
    /// reaches past the workspace collections: a commit writes the authored
    /// graph.
    pub workspace: WorkspaceGrant,
}

/// Bounds on what a provisioned connection may create and read.
///
/// Both lists are empty by default, and empty means "nothing is permitted"
/// rather than "everything": a transport that grants provisioning without
/// saying what may be named has granted nothing, which is the safe direction
/// for a default to fail in.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProvisioningLimits {
    /// Database names a provisioned connection may create must start with one
    /// of these. Keeps a LAN client from creating or targeting a name that
    /// collides with a production graph.
    pub database_prefixes: Vec<String>,
    /// Directories an ingest may read from. A path is permitted only if it
    /// canonicalizes to something inside one of these.
    ///
    /// Without this an MCP client can have the daemon read and embed anything
    /// the daemon's user can read, then query it back out through `db.query`,
    /// which is exfiltration wearing a retrieval interface.
    pub ingest_roots: Vec<PathBuf>,
}

impl ConnectionPolicy {
    /// Policy for trusted local transports (Unix socket peers): admin
    /// ceiling, admin default — the daemon's historical local behavior.
    ///
    /// Provisioning is allowed because an admin session could already create a
    /// database and run an ingest by other means on this transport, and the
    /// limits are empty because they do not gate an admin session.
    pub fn local_admin() -> Self {
        Self {
            guided_reading: false,
            max_tier: SessionKind::Admin,
            allow_provisioning: true,
            provisioning: ProvisioningLimits::default(),
            database_scope: DatabaseScope::Transport,
            reserved_databases: Vec::new(),
            attach_roots: Vec::new(),
            user_files: None,
            closed_dir: None,
            caller: None,
            role: CallerRole::Operator,
            acts_for: None,
            workspace: WorkspaceGrant::Decide,
        }
    }

    /// Policy for network transports: agent ceiling. A request claiming
    /// an admin session is rejected outright.
    pub fn agent_only() -> Self {
        Self {
            guided_reading: false,
            max_tier: SessionKind::Agent,
            allow_provisioning: false,
            provisioning: ProvisioningLimits::default(),
            database_scope: DatabaseScope::Transport,
            reserved_databases: Vec::new(),
            attach_roots: Vec::new(),
            user_files: None,
            closed_dir: None,
            caller: None,
            role: CallerRole::Shared,
            acts_for: None,
            workspace: WorkspaceGrant::Read,
        }
    }

    /// Agent ceiling, plus provisioning inside `limits`.
    ///
    /// The ceiling stays at agent on purpose: this grants exactly the
    /// provisioning commands and nothing else, so raw AQL, purge and graph drop
    /// remain unavailable to the transport that gets this.
    pub fn agent_with_provisioning(limits: ProvisioningLimits) -> Self {
        Self {
            guided_reading: false,
            max_tier: SessionKind::Agent,
            allow_provisioning: true,
            provisioning: limits,
            database_scope: DatabaseScope::Transport,
            reserved_databases: Vec::new(),
            attach_roots: Vec::new(),
            user_files: None,
            closed_dir: None,
            caller: None,
            role: CallerRole::Shared,
            acts_for: None,
            workspace: WorkspaceGrant::Read,
        }
    }

    /// Whether `name` is a database this connection may create or provision.
    ///
    /// Never without `allow_provisioning`. Under [`DatabaseScope::Own`] only
    /// the client's own database, to write into and not to create: the service
    /// gate refuses `db.create_database` there first. `reserved_databases` is
    /// not consulted. Under [`DatabaseScope::Transport`] a name in
    /// `reserved_databases` is refused; any other is judged by the provisioning
    /// prefixes, or permitted outright to an admin ceiling that names none.
    pub fn permits_database(&self, name: &str) -> bool {
        if !self.allow_provisioning {
            return false;
        }
        // A client with its own account is held to that one name (g7, s34).
        // Every `Own` returns here, so holding no database can never reach
        // the prefix rule below.
        if let DatabaseScope::Own(own) = &self.database_scope {
            return own.as_deref() == Some(name);
        }
        // Before the admin shortcut, so that no ceiling skips it (g7, s34).
        if self.reserves(name) {
            return false;
        }
        if self.max_tier == SessionKind::Admin && self.provisioning.database_prefixes.is_empty() {
            return true;
        }
        // An empty prefix is a prefix of everything, so one blank entry would
        // turn this gate and the MCP read allowlist into allow-all. A blank
        // comes from a bare `--mcp-db-prefix=` or an empty
        // `HADES_MCP_DB_PREFIXES=` in an environment file, both of which clap's
        // comma delimiter turns into one empty value. Rejected at startup as
        // well; ignored here so the two cannot disagree.
        self.provisioning
            .database_prefixes
            .iter()
            .filter(|prefix| !prefix.is_empty())
            .any(|prefix| name.starts_with(prefix))
    }

    /// Whether `name` is in `reserved_databases`, matched exactly.
    fn reserves(&self, name: &str) -> bool {
        self.reserved_databases.iter().any(|held| held == name)
    }

    /// Whether `path` is inside a directory this connection may ingest from.
    ///
    /// Canonicalizes first, so `..` and symlinks cannot walk out of a permitted
    /// root. A path that does not exist is refused: there is nothing to ingest,
    /// and resolving a missing path would have to guess.
    ///
    /// A path in `closed_dir`, equal to it or around it is refused, because an
    /// ingest reads everything below its path (g13 step 2). When `closed_dir`
    /// itself does not resolve, nothing can be told, and every path is refused.
    pub fn permits_ingest_path(&self, path: &Path) -> bool {
        if !self.allow_provisioning {
            return false;
        }
        if self.max_tier == SessionKind::Admin && self.provisioning.ingest_roots.is_empty() {
            return true;
        }
        let Ok(candidate) = std::fs::canonicalize(path) else {
            return false;
        };
        if let Some(closed) = &self.closed_dir {
            let Ok(closed) = std::fs::canonicalize(closed) else {
                return false;
            };
            if candidate.starts_with(&closed) || closed.starts_with(&candidate) {
                return false;
            }
        }
        self.provisioning.ingest_roots.iter().any(|root| {
            std::fs::canonicalize(root)
                .map(|root| candidate.starts_with(root))
                .unwrap_or(false)
        })
    }
}

impl ConnectionPolicy {
    /// The folders `db.figure` may read from on this connection.
    ///
    /// A local admin transport with no attach roots named is unrestricted,
    /// like its empty provisioning limits: the operator on that socket could
    /// read the file with the CLI. Every other policy gets exactly its roots,
    /// and an empty list permits nothing. So on a network endpoint started with
    /// neither `--mcp-attach-root` nor `--mcp-ingest-root`, a client sees no
    /// picture but those in its own folder of uploaded files, which the
    /// transport adds to that client's roots (g13 step 2).
    ///
    /// With a `closed_dir`, a root that leads into it gives this user's own
    /// folder at most, and never another user's (g13 step 2).
    pub fn attach_scope(&self) -> AttachScope {
        if self.max_tier == SessionKind::Admin && self.attach_roots.is_empty() {
            return AttachScope::Unrestricted;
        }
        let roots = self.attach_roots.clone();
        match &self.closed_dir {
            None => AttachScope::Roots(roots),
            Some(closed) => AttachScope::RootsAround {
                roots,
                closed: closed.clone(),
                own: self.user_files.as_ref().map(UserFiles::home),
            },
        }
    }

    /// The caller this connection's workspace commands are recorded as (g8).
    /// The name is `caller`, or `local` when the transport named none.
    pub fn caller_stamp(&self) -> Caller {
        Caller {
            name: self.caller.clone().unwrap_or_else(|| "local".into()),
            role: self.role,
            user: self.acts_for.clone(),
        }
    }
}

/// Put the authority the transport grants onto a parsed command.
///
/// Today that is `db.figure`'s attach scope, the caller that a workspace write
/// or decision is recorded as (g8), and the client name that `home.apply` and
/// `home.choose` store (g13). `home.put`, `home.apply`, `home.ingest`,
/// `home.forget` and `db.figure` get the user's folder of kept copies, and
/// `home.list` its limit for one file. Their params skip the
/// field on the wire, so a request cannot name one, and this overwrites whatever
/// the command held, so a command built in-process cannot carry one past here
/// either.
///
/// A skipped field is lost when a command is serialized, so this has to run
/// after the last parse.
pub fn apply_transport_authority(cmd: &mut DaemonCommand, policy: &ConnectionPolicy) {
    match cmd {
        DaemonCommand::DbFigure(params) => {
            params.scope = policy.attach_scope();
            params.files.clone_from(&policy.user_files);
        }
        DaemonCommand::WorkspaceWrite(request) => request.caller = Some(policy.caller_stamp()),
        DaemonCommand::WorkspaceDecide(request) => request.caller = Some(policy.caller_stamp()),
        DaemonCommand::HomeApply(params) => {
            params.caller = policy.caller.clone();
            params.files = policy.user_files.clone();
        }
        DaemonCommand::HomeChoose(params) => params.caller = policy.caller.clone(),
        DaemonCommand::HomePut(params) => params.files = policy.user_files.clone(),
        // Its `files` are the row keys that the caller names.
        DaemonCommand::HomeIngest(params) => params.user_files = policy.user_files.clone(),
        DaemonCommand::HomeForget(params) => params.files = policy.user_files.clone(),
        DaemonCommand::HomeList(params) => {
            let files = policy.user_files.as_ref();
            params.max_file = files.map(|files| files.limits().max_file);
        }
        _ => {}
    }
}

/// Resolve the effective session tier from the transport policy and the
/// request's optional self-declared session.
///
/// Absent → the policy ceiling (admin locally, agent on the network).
/// `"agent"` → agent, always honored (self-restriction).
/// `"admin"` → admin only when the ceiling allows it; otherwise
/// `ACCESS_DENIED`, because silently downgrading an explicit claim would
/// misreport what tier the commands then run at.
pub fn resolve_session(
    policy: &ConnectionPolicy,
    requested: Option<SessionKind>,
    request_id: &Option<String>,
) -> Result<SessionKind, DaemonResponse> {
    match requested {
        None => Ok(policy.max_tier),
        Some(SessionKind::Agent) => Ok(SessionKind::Agent),
        Some(SessionKind::Admin) => match policy.max_tier {
            SessionKind::Admin => Ok(SessionKind::Admin),
            SessionKind::Agent => Err(DaemonResponse::err(
                "ACCESS_DENIED",
                "transport policy caps this connection at agent tier; \
                 admin session is not available on this endpoint",
            )
            .with_request_id(request_id.clone())),
        },
    }
}

// ---------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------

/// A parsed request frame, before authorization.
#[derive(Debug)]
pub struct ParsedRequest {
    /// Client-chosen correlation id, echoed on every response.
    pub request_id: Option<String>,
    /// Self-declared session from the frame, if present. Advisory only —
    /// [`resolve_session`] decides what it is worth.
    pub requested_session: Option<SessionKind>,
    /// The decoded command.
    pub command: DaemonCommand,
}

/// Parse a raw JSON payload into a [`ParsedRequest`].
///
/// Returns `Err(DaemonResponse)` on failure — the caller sends it directly
/// to the client.
pub fn parse_request(payload: &[u8]) -> Result<ParsedRequest, DaemonResponse> {
    let frame: Value = serde_json::from_slice(payload)
        .map_err(|e| DaemonResponse::err("MALFORMED_JSON", e.to_string()))?;
    // serde reads a list as the command too, and the check for a `home.put` below
    // would not see it (g13 step 2).
    if !frame.is_object() {
        return Err(DaemonResponse::err(
            "MALFORMED_JSON",
            "a request is a JSON object",
        ));
    }

    let request_id = frame
        .get("request_id")
        .and_then(|v| v.as_str())
        .map(String::from);

    let requested_session = match frame.get("session").and_then(|v| v.as_str()) {
        Some("agent") => Some(SessionKind::Agent),
        Some("admin") => Some(SessionKind::Admin),
        None => None,
        Some(other) => {
            return Err(DaemonResponse::err(
                "INVALID_SESSION",
                format!("unknown session type '{other}'; expected \"agent\" or \"admin\""),
            )
            .with_request_id(request_id));
        }
    };

    // serde repeats a value of the wrong type and a name it does not know, whole.
    // In a `home.put` either can be a part of a file (g13 step 2), and in a
    // `conversation.put` a part of what somebody said (g16).
    let shape = match frame["command"].as_str() {
        Some("home.put") => Some(PUT_SHAPE),
        Some("conversation.put") => Some(CONVERSATION_SHAPE),
        _ => None,
    };
    let command: DaemonCommand = serde_json::from_value(frame).map_err(|e| {
        let error = shape.map_or_else(|| e.to_string(), String::from);
        DaemonResponse::err("UNKNOWN_COMMAND", error).with_request_id(request_id.clone())
    })?;

    Ok(ParsedRequest {
        request_id,
        requested_session,
        command,
    })
}

/// Why the tier check refused `cmd`.
///
/// The two workspace texts state what the credential holds (g8). A session that
/// restricted itself is told about its session instead, because its credential
/// may well hold the tier.
fn tier_refusal(
    cmd: &DaemonCommand,
    policy: &ConnectionPolicy,
    session: SessionKind,
    database: &str,
) -> String {
    let tier = cmd.access_tier();
    if let DaemonCommand::WorkspaceDecide(request) = cmd
        && policy.role == CallerRole::Agent
        && let Some(user) = &policy.acts_for
    {
        return format!(
            "workspace {} is held for the credential that owns database '{database}'. \
             This credential is an agent of '{user}'.",
            request.operation.name(),
        );
    }
    if matches!(tier, AccessTier::Workspace | AccessTier::Commit)
        && policy.workspace == WorkspaceGrant::Read
        && session == policy.max_tier
    {
        return "workspace writes are held for a credential with its own database account. \
                This credential has none."
            .into();
    }
    format!("{session:?} session cannot invoke {tier:?}-tier command on this endpoint")
}

/// Why a command that is held to the caller's own database was refused on
/// `name`. It says nothing about prefixes, which do not apply to such a client.
fn own_database_refusal(cmd: &DaemonCommand, own: Option<&str>, name: &str) -> String {
    let command = cmd.wire_name();
    match own {
        Some(own) => {
            format!(
                "'{command}' runs only in this client's own database '{own}'; '{name}' is not it"
            )
        }
        None => format!("this client holds no database, so '{command}' cannot run in '{name}'"),
    }
}

/// Render a prefix list for an error message, saying so when it is empty.
fn describe_prefixes(prefixes: &[String]) -> String {
    if prefixes.is_empty() {
        "none configured, so no database may be created here".to_string()
    } else {
        prefixes.join(", ")
    }
}

/// Render a root list for an error message, saying so when it is empty.
fn describe_roots(roots: &[PathBuf]) -> String {
    if roots.is_empty() {
        "none configured, so nothing may be ingested here".to_string()
    } else {
        roots
            .iter()
            .map(|r| r.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

// ---------------------------------------------------------------------------
// Request handling
// ---------------------------------------------------------------------------

/// Handle one request payload end to end: parse, resolve the session tier
/// against the transport policy, enforce access tiers, dispatch with a
/// timeout, and map errors to the protocol envelope.
///
/// Always returns a [`DaemonResponse`]; transport-level concerns (framing,
/// payload size limits, idle timeouts) belong to the caller.
pub async fn handle_request(
    pool: &ArangoPool,
    config: &HadesConfig,
    policy: ConnectionPolicy,
    payload: &[u8],
    request_timeout: Duration,
) -> DaemonResponse {
    // Every log line of the request carries who made it (s11). The span is
    // entered for the whole request, dispatch included, so a handler's own
    // logs need no caller argument.
    let span = tracing::info_span!(
        "request",
        caller = policy.caller.as_deref().unwrap_or("local")
    );
    handle_request_in_span(pool, config, policy, payload, request_timeout)
        .instrument(span)
        .await
}

async fn handle_request_in_span(
    pool: &ArangoPool,
    config: &HadesConfig,
    policy: ConnectionPolicy,
    payload: &[u8],
    request_timeout: Duration,
) -> DaemonResponse {
    let parsed = match parse_request(payload) {
        Ok(parsed) => parsed,
        Err(resp) => return resp,
    };

    let session = match resolve_session(&policy, parsed.requested_session, &parsed.request_id) {
        Ok(session) => session,
        Err(resp) => return resp,
    };

    let request_id = parsed.request_id;
    let mut cmd = parsed.command;
    apply_transport_authority(&mut cmd, &policy);

    if policy.guided_reading
        && cmd.access_tier() == AccessTier::Provisioning
        && !matches!(cmd, DaemonCommand::ReadingPropose(_))
    {
        return DaemonResponse::err(
            "ACCESS_DENIED",
            "guided reading permits proposals, not direct graph or ingestion writes",
        )
        .with_request_id(request_id);
    }

    // Enforce access tier. Agent-tier commands are always available; Admin and
    // Internal need an admin session; Provisioning needs an admin session or a
    // transport that explicitly granted it; Workspace and Commit need the
    // transport's grant, even for an admin session, and a session that did not
    // restrict itself (g8). The grant comes from the policy the transport
    // constructed, so a request still cannot raise its own authority.
    let permitted = match cmd.access_tier() {
        AccessTier::Agent => true,
        // Provisioning requires the transport to have granted it AND the session
        // to still be at the level the transport grants. `||` on the policy flag
        // ignored self-restriction: on the Unix socket, where the ceiling is
        // admin and provisioning comes with it, a client declaring
        // `"session":"agent"` resolved to Agent and was then let through on the
        // transport flag alone. The documented guarantee is that a request may
        // restrict itself below the ceiling, and it has to hold for this tier.
        AccessTier::Provisioning => policy.allow_provisioning && session == policy.max_tier,
        // As for provisioning: granted by the transport, and lost by a session
        // that restricted itself (g8). Until agents hold database accounts of
        // their own, this and the write scope are what keep an agent from a
        // decision: the database itself would take the write.
        AccessTier::Workspace => {
            policy.workspace >= WorkspaceGrant::Write && session == policy.max_tier
        }
        AccessTier::Commit => {
            policy.workspace == WorkspaceGrant::Decide && session == policy.max_tier
        }
        AccessTier::Admin | AccessTier::Internal => session == SessionKind::Admin,
    };
    if !permitted {
        let message = tier_refusal(&cmd, &policy, session, pool.database());
        return DaemonResponse::err("ACCESS_DENIED", message).with_request_id(request_id);
    }

    // An agent's credential writes nothing but the workspace collections,
    // whatever tier a command was given (g8). The task board's writes are agent
    // tier, so the check above lets them through, and until agents hold
    // database accounts of their own ArangoDB would take them as the user's.
    // It reads the role and nothing else: every other caller keeps what its
    // tier gives it.
    if policy.role == CallerRole::Agent && cmd.write_scope() == WriteScope::Other {
        let message = format!(
            "an agent credential writes only the workspace collections of database '{}'. \
             '{}' writes outside them.",
            pool.database(),
            cmd.wire_name(),
        );
        return DaemonResponse::err("ACCESS_DENIED", message).with_request_id(request_id);
    }

    // The home map is one user's own, and so are the conversations (g16), so only a client with its own database
    // account reaches one, and an agent of it (g13 step 1). This comes before the
    // provisioning limits, because their refusal names prefixes: a prefix-scoped
    // client would read there that a prefix-named database helps, and none does.
    if matches!(
        cmd,
        DaemonCommand::HomeList(_)
            | DaemonCommand::HomeApply(_)
            | DaemonCommand::HomeChoose(_)
            | DaemonCommand::HomePut(_)
            | DaemonCommand::HomeIngest(_)
            | DaemonCommand::HomeForget(_)
            | DaemonCommand::ConversationPut(_)
            | DaemonCommand::ConversationForget(_)
    ) && policy.database_scope == DatabaseScope::Transport
    {
        return DaemonResponse::err(
            "ACCESS_DENIED",
            match cmd {
                DaemonCommand::ConversationPut(_) | DaemonCommand::ConversationForget(_) => {
                    "conversations are held only for a client with its own database account, and \
                     this connection has none"
                }
                _ => {
                    "the home map is held only for a client with its own database account, and \
                     this connection has none"
                }
            },
        )
        .with_request_id(request_id);
    }

    // Where a write may land. The tier check above says what the connection may
    // do; this says in which database. Enforced here rather than in the handler
    // because it is authorization, and authorization belongs beside the policy
    // that granted it, not beside the operation that obeys it.
    //
    // Checking only the name `db.create_database` is given left `ingest.start`
    // and `db.schema.init` free to write into any database the transport served,
    // including the MCP default that is exposed only for reading: one
    // `db_schema_init` with no `db` wiped a production schema (#193).
    // `ingest.start` writes into the config's database and `db.schema.init`
    // through the pool, so both names are checked.
    //
    // `db.create_database` names its target in the payload and is judged below.
    let provisions = cmd.access_tier() == AccessTier::Provisioning
        && !matches!(cmd, DaemonCommand::DbCreateDatabase(_));
    let targets = [Some(pool.database()), config.database.name.as_deref()];
    let mut targets = targets.into_iter().flatten();
    let refusal = match &policy.database_scope {
        // A client with its own account, or an agent of one: one rule and one
        // text for every command that is held to the own database (s34, g8,
        // g13). It goes by tier, so a later command of these tiers cannot miss
        // it. `home.list` is the one read among them: its tier is Agent, and it
        // reads one user's own map.
        DatabaseScope::Own(own)
            if provisions
                || matches!(
                    cmd.access_tier(),
                    AccessTier::Workspace | AccessTier::Commit
                )
                || matches!(cmd, DaemonCommand::HomeList(_)) =>
        {
            let stray = targets.find(|name| own.as_deref() != Some(*name));
            stray.map(|name| own_database_refusal(&cmd, own.as_deref(), name))
        }
        DatabaseScope::Own(_) => None,
        // On the shared login a provisioning write may only land in a database
        // this connection could have created.
        DatabaseScope::Transport if provisions => targets
            .find(|name| !policy.permits_database(name))
            .map(|name| {
                // A reserved name may well match a prefix, so the second text
                // would be false for it. No owner is named (g7, s34).
                if policy.reserves(name) {
                    format!(
                        "provisioning writes may target only a database this endpoint may \
                         create; '{name}' is not one"
                    )
                } else {
                    format!(
                        "provisioning writes may target only a database this endpoint may \
                         create; '{name}' matches no provisioning prefix. Permitted prefixes: {}",
                        describe_prefixes(&policy.provisioning.database_prefixes),
                    )
                }
            }),
        DatabaseScope::Transport => None,
    };
    if let Some(message) = refusal {
        return DaemonResponse::err("ACCESS_DENIED", message).with_request_id(request_id);
    }
    match &cmd {
        // Replacing a populated schema is an operator decision, taken at the
        // CLI (`hades db schema init --force`), which dispatches directly. No
        // daemon transport carries it, the local socket included (#193).
        DaemonCommand::DbSchemaInit(p) if p.force => {
            return DaemonResponse::err(
                "ACCESS_DENIED",
                "db.schema.init does not accept force over the daemon protocol; \
                 replace a populated schema with `hades db schema init --force` \
                 on the database host",
            )
            .with_request_id(request_id);
        }
        // An account client's user has no access to `_system`, so it creates
        // no database, its own name included (g7, s34).
        DaemonCommand::DbCreateDatabase(p)
            if matches!(policy.database_scope, DatabaseScope::Own(_)) =>
        {
            return DaemonResponse::err(
                "ACCESS_DENIED",
                format!(
                    "a client with its own database account holds one database and creates \
                     none; '{}' was not created",
                    p.name,
                ),
            )
            .with_request_id(request_id);
        }
        DaemonCommand::DbCreateDatabase(p) if !policy.permits_database(&p.name) => {
            return DaemonResponse::err(
                "ACCESS_DENIED",
                format!(
                    "this endpoint may not create database '{}'. Permitted prefixes: {}",
                    p.name,
                    describe_prefixes(&policy.provisioning.database_prefixes),
                ),
            )
            .with_request_id(request_id);
        }
        // Before the path is looked at, so the answer says nothing about it. A shared
        // folder is nobody's own (g13 step 3).
        DaemonCommand::IngestStart(_) if matches!(policy.database_scope, DatabaseScope::Own(_)) => {
            return DaemonResponse::err(
                "ACCESS_DENIED",
                "a client with its own database account reads its files through the home map, \
                 and holds no ingest by path. home_ingest starts a read of the chosen files",
            )
            .with_request_id(request_id);
        }
        DaemonCommand::IngestStart(p) if !policy.permits_ingest_path(Path::new(&p.path)) => {
            return DaemonResponse::err(
                "ACCESS_DENIED",
                format!(
                    "this endpoint may not ingest '{}'. It must exist and lie inside \
                     one of the permitted roots: {}",
                    p.path,
                    describe_roots(&policy.provisioning.ingest_roots),
                ),
            )
            .with_request_id(request_id);
        }
        _ => {}
    }

    let cmd_value = fallback_payload(&cmd);

    // The deadline is published to the handlers as well as enforced here, so
    // a handler with optional work (db.query's figures) can stop that work in
    // time and still answer, rather than lose everything to the timeout.
    let deadline = tokio::time::Instant::now() + request_timeout;
    let dispatched =
        dispatch::REQUEST_DEADLINE.scope(deadline, dispatch::dispatch(pool, config, cmd));
    match timeout(request_timeout, dispatched).await {
        Ok(Ok(data)) => DaemonResponse::ok(data).with_request_id(request_id),
        Ok(Err(DispatchError::NotImplemented(name))) => {
            let mut resp = DaemonResponse::err(
                "NOT_IMPLEMENTED",
                format!("command '{name}' not yet implemented natively"),
            );
            resp.data = cmd_value;
            resp.with_request_id(request_id)
        }
        Ok(Err(DispatchError::Handler(e))) => {
            DaemonResponse::err(handler_error_code(&e), error_chain(&e)).with_request_id(request_id)
        }
        Err(_) => DaemonResponse::err("INTERNAL", "request timed out").with_request_id(request_id),
    }
}

/// The command as it came, for the subprocess fallback of a command without a
/// native handler (`NotImplemented`).
///
/// `home.put` has a handler, and it gets none: that would hold a second copy of
/// its part, up to 10.7 MiB, for as long as the handler runs (g13 step 2). So has
/// `conversation.put` (g16).
fn fallback_payload(cmd: &DaemonCommand) -> Option<Value> {
    if matches!(
        cmd,
        DaemonCommand::HomePut(_) | DaemonCommand::ConversationPut(_)
    ) {
        return None;
    }
    serde_json::to_value(cmd).ok()
}

/// Map a [`HandlerError`] to a protocol error code string.
pub fn handler_error_code(e: &HandlerError) -> &'static str {
    // Before every other arm: a database error formatted into any variant
    // that keeps it as a source must still say which kind it was.
    if let Some(code) = arango_code_in_chain(e) {
        return code;
    }
    if segment_refusal(e).is_some() {
        return "INVALID_PARAMS";
    }
    match e {
        HandlerError::InvalidNodeId { .. }
        | HandlerError::InvalidLimit { .. }
        | HandlerError::InvalidParameter { .. } => "INVALID_PARAMS",
        HandlerError::NodeNotFound(_) | HandlerError::DocumentNotFound { .. } => "NOT_FOUND",
        HandlerError::NoEmbedding { .. } | HandlerError::InvalidEmbedding { .. } => "QUERY_FAILED",
        // A query that failed because something was not there is a different
        // answer from a query that broke, and a caller surveying a graph needs
        // to tell them apart: "no such collection" ends the question, while
        // QUERY_FAILED invites a retry. Reported by one session as turning a
        // single question into six probes to establish a negative.
        HandlerError::Query { source, .. } if source.is_not_found() => "NOT_FOUND",
        HandlerError::Query { .. } => "QUERY_FAILED",
        HandlerError::InsertFailed { .. } => "INSERT_FAILED",
        HandlerError::MaterializationFailed { .. } => "MATERIALIZATION_FAILED",
        HandlerError::SearchOverloaded => "SEARCH_OVERLOADED",
        HandlerError::ServiceError(_) => "SERVICE_ERROR",
        HandlerError::Conflict(_) => "CONFLICT",
        HandlerError::ConversationForgotten => "CONVERSATION_FORGOTTEN",
        HandlerError::FigureRefused { .. } => "FIGURE_REFUSED",
        HandlerError::UploadRefused { .. } => "UPLOAD_REFUSED",
        HandlerError::ReadRefused { .. } => "READ_REFUSED",
    }
}

/// The stable code of a proxy failure anywhere in an error's source chain.
///
/// `DATABASE_UNAVAILABLE` ("try again later") and `PROXY_REFUSED` ("this
/// request will never pass") must stay distinguishable, because a caller that
/// cannot tell "not allowed" from "broken" retries the first kind forever.
/// The walk is by type, so it does not matter how many wrappers
/// (`HandlerError`, `DispatchError`, `anyhow` context) sit above the
/// `ArangoError`. The CLI uses the same function over `anyhow::Error::chain()`.
pub fn arango_code_in_chain(e: &(dyn std::error::Error + 'static)) -> Option<&'static str> {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(err) = current {
        match err.downcast_ref::<crate::db::ArangoError>() {
            Some(crate::db::ArangoError::EndpointUnavailable { .. }) => {
                return Some("DATABASE_UNAVAILABLE");
            }
            Some(crate::db::ArangoError::ProxyRefused { .. }) => return Some("PROXY_REFUSED"),
            _ => {}
        }
        current = err.source();
    }
    None
}

/// The refusal of a name or key that cannot be part of a request path, from
/// anywhere in an error's source chain (s37).
fn segment_refusal(e: &(dyn std::error::Error + 'static)) -> Option<String> {
    let mut current = Some(e);
    while let Some(err) = current {
        if let Some(refusal @ crate::db::ArangoError::InvalidSegment { .. }) = err.downcast_ref() {
            return Some(refusal.to_string());
        }
        current = err.source();
    }
    None
}

/// The proxy code a child `hades` process printed as `error_code: <CODE>`.
///
/// Only the two known codes are accepted, so arbitrary stderr text cannot put
/// an invented code into a job record. The last matching line wins.
pub fn error_code_from_stderr(text: &str) -> Option<&'static str> {
    text.lines()
        .rev()
        .filter_map(|line| line.trim_end().strip_prefix("error_code: "))
        .find_map(|code| match code {
            "DATABASE_UNAVAILABLE" => Some("DATABASE_UNAVAILABLE"),
            "PROXY_REFUSED" => Some("PROXY_REFUSED"),
            _ => None,
        })
}

/// An error and everything under it, as one line.
///
/// `HandlerError::Query` carries its `ArangoError` as `#[source]` and renders
/// only its own context, so building a response from `to_string()` dropped the
/// reason at the last step: `graph_neighbors` reported "graph traverse from
/// 'codebase_files/x'", which restates the request, while the cause it already
/// held said `graph 'default' not found`. Walking the chain costs nothing and
/// turns a restatement into an answer.
///
/// A refused path segment is reported alone: the contexts above it quote the
/// caller's value as it came, control characters included (s37).
pub fn error_chain(e: &(dyn std::error::Error + 'static)) -> String {
    if let Some(refusal) = segment_refusal(e) {
        return refusal;
    }
    let mut message = e.to_string();
    let mut cause = e.source();
    while let Some(next) = cause {
        let text = next.to_string();
        // thiserror's `#[error(transparent)]` repeats the source verbatim, and a
        // message ending in its own cause reads worse for the repetition.
        if !message.contains(&text) {
            message.push_str(": ");
            message.push_str(&text);
        }
        cause = next.source();
    }
    message
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
use crate::cursor_mock;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handler_error_code_mapping() {
        assert_eq!(
            handler_error_code(&HandlerError::NodeNotFound("x".into())),
            "NOT_FOUND",
        );
        assert_eq!(
            handler_error_code(&HandlerError::InvalidNodeId {
                node_id: "x".into(),
                reason: "bad".into(),
            }),
            "INVALID_PARAMS",
        );
        assert_eq!(
            handler_error_code(&HandlerError::InvalidLimit {
                limit: 0,
                max: 1000
            }),
            "INVALID_PARAMS",
        );
        assert_eq!(
            handler_error_code(&HandlerError::NoEmbedding {
                node_id: "x".into(),
            }),
            "QUERY_FAILED",
        );
    }

    #[test]
    fn parse_rejects_malformed_json() {
        let resp = parse_request(b"not json at all").unwrap_err();
        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("MALFORMED_JSON"));
    }

    /// serde would read this list as a `home.put` and repeat what is in it.
    #[test]
    fn parse_rejects_a_list_and_repeats_nothing_of_it() {
        let payload = br#"["home.put", {"offset": "c2VjcmV0"}]"#;
        let resp = parse_request(payload).unwrap_err();
        assert_eq!(resp.error_code.as_deref(), Some("MALFORMED_JSON"));
        assert_eq!(resp.error.as_deref(), Some("a request is a JSON object"));
    }

    #[test]
    fn parse_rejects_unknown_command() {
        let payload = serde_json::to_vec(&serde_json::json!({
            "command": "nonexistent.cmd",
            "params": {}
        }))
        .unwrap();
        let resp = parse_request(&payload).unwrap_err();
        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
    }

    #[test]
    fn parse_echoes_request_id_on_error() {
        let payload = serde_json::to_vec(&serde_json::json!({
            "request_id": "req-42",
            "command": "nonexistent.cmd",
            "params": {}
        }))
        .unwrap();
        let resp = parse_request(&payload).unwrap_err();
        assert_eq!(resp.request_id.as_deref(), Some("req-42"));
    }

    #[test]
    fn parse_leaves_absent_session_unresolved() {
        let payload = serde_json::to_vec(&serde_json::json!({
            "request_id": "req-1",
            "command": "orient",
            "params": {}
        }))
        .unwrap();
        let parsed = parse_request(&payload).unwrap();
        assert_eq!(parsed.request_id.as_deref(), Some("req-1"));
        // Absent session is None — the transport policy decides the tier,
        // not the parser.
        assert_eq!(parsed.requested_session, None);
    }

    #[test]
    fn parse_reads_explicit_agent_session() {
        let payload = serde_json::to_vec(&serde_json::json!({
            "session": "agent",
            "command": "orient",
            "params": {}
        }))
        .unwrap();
        let parsed = parse_request(&payload).unwrap();
        assert_eq!(parsed.requested_session, Some(SessionKind::Agent));
    }

    #[test]
    fn parse_rejects_unknown_session() {
        let payload = serde_json::to_vec(&serde_json::json!({
            "session": "superuser",
            "command": "orient",
            "params": {}
        }))
        .unwrap();
        let resp = parse_request(&payload).unwrap_err();
        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("INVALID_SESSION"));
    }

    // --- resolve_session: the A1 matrix -----------------------------------

    #[test]
    fn local_admin_policy_defaults_to_admin() {
        // Historical local behavior: absent session on the Unix socket → admin.
        let tier = resolve_session(&ConnectionPolicy::local_admin(), None, &None).unwrap();
        assert_eq!(tier, SessionKind::Admin);
    }

    #[test]
    fn local_admin_policy_honors_self_restriction() {
        let tier = resolve_session(
            &ConnectionPolicy::local_admin(),
            Some(SessionKind::Agent),
            &None,
        )
        .unwrap();
        assert_eq!(tier, SessionKind::Agent);
    }

    #[test]
    fn agent_only_policy_defaults_to_agent() {
        // Absent session on a network transport → agent, never admin.
        let tier = resolve_session(&ConnectionPolicy::agent_only(), None, &None).unwrap();
        assert_eq!(tier, SessionKind::Agent);
    }

    #[test]
    fn agent_only_policy_rejects_admin_claim() {
        // The A1 fix: request bytes cannot elevate above the transport ceiling.
        let resp = resolve_session(
            &ConnectionPolicy::agent_only(),
            Some(SessionKind::Admin),
            &Some("req-9".into()),
        )
        .unwrap_err();
        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("ACCESS_DENIED"));
        assert_eq!(resp.request_id.as_deref(), Some("req-9"));
    }

    #[test]
    fn agent_only_policy_accepts_explicit_agent() {
        let tier = resolve_session(
            &ConnectionPolicy::agent_only(),
            Some(SessionKind::Agent),
            &None,
        )
        .unwrap();
        assert_eq!(tier, SessionKind::Agent);
    }

    // --- handle_request: authorization before dispatch --------------------

    #[tokio::test]
    async fn agent_session_blocked_from_admin_command() {
        // Tier check fires before dispatch — no live DB needed.
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let payload = serde_json::to_vec(&serde_json::json!({
            "session": "agent",
            "command": "db.aql",
            "params": { "aql": "RETURN 1" }
        }))
        .unwrap();

        let resp = handle_request(
            &mock.pool,
            &config,
            ConnectionPolicy::local_admin(),
            &payload,
            Duration::from_secs(5),
        )
        .await;

        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("ACCESS_DENIED"));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    #[tokio::test]
    async fn agent_only_policy_blocks_admin_command_without_session_field() {
        // The frame carries no session at all — under an agent-only policy
        // the admin-tier command must still be denied. This is the exact
        // payload that reached dispatch as Admin before the A1 fix.
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(
            serde_json::json!({"result":[7],"hasMore":false}),
        )])
        .await;

        let payload = serde_json::to_vec(&serde_json::json!({
            "command": "db.aql",
            "params": { "aql": "RETURN 1" }
        }))
        .unwrap();

        let resp = handle_request(
            &mock.pool,
            &config,
            ConnectionPolicy::agent_only(),
            &payload,
            Duration::from_secs(5),
        )
        .await;

        assert!(!resp.success);
        assert_eq!(resp.error_code.as_deref(), Some("ACCESS_DENIED"));
        assert!(
            mock.events.try_recv().is_err(),
            "rejected command reached database mock"
        );
    }

    /// Building, forcing and dropping a vector index are writes (s32). A drop
    /// has no command of its own: it happens only inside this one.
    #[tokio::test]
    async fn an_agent_session_cannot_build_force_or_drop_a_vector_index() {
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());

        for params in [
            serde_json::json!({}),
            serde_json::json!({"force": true}),
            serde_json::json!({"collection": "embeddings", "force": true}),
        ] {
            let request = serde_json::json!({"command": "db.create_index", "params": params});
            let command: DaemonCommand = serde_json::from_value(request.clone()).unwrap();
            assert_eq!(command.access_tier(), AccessTier::Admin);

            let payload = serde_json::to_vec(&request).unwrap();
            // The provisioning policy permits this very database, so it is the
            // tier that refuses and not the database bound.
            let provisioning = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
                database_prefixes: vec!["fixture".to_string()],
                ingest_roots: vec![std::env::temp_dir()],
            });
            for policy in [ConnectionPolicy::agent_only(), provisioning] {
                let mut mock = cursor_mock::Mock::new(Vec::new()).await;
                let resp = handle_request(
                    &mock.pool,
                    &config,
                    policy,
                    &payload,
                    Duration::from_secs(5),
                )
                .await;
                assert!(!resp.success, "{request}");
                assert_eq!(resp.error_code.as_deref(), Some("ACCESS_DENIED"));
                assert!(
                    mock.events.try_recv().is_err(),
                    "rejected command reached database mock"
                );
            }
        }
    }

    // ── Provisioning limits ─────────────────────────────────────────────

    #[test]
    fn an_error_reports_its_cause_not_a_restatement() {
        let e = HandlerError::Query {
            context: "graph traverse from 'codebase_files/x'".into(),
            source: crate::db::ArangoError::Request("graph 'default' not found".into()),
        };
        let rendered = error_chain(&e);
        assert!(
            rendered.contains("graph 'default' not found"),
            "the cause must survive: {rendered}"
        );
        assert!(
            rendered.contains("graph traverse from"),
            "the context must survive too: {rendered}"
        );
    }

    #[test]
    fn a_plain_network_endpoint_provisions_nothing() {
        let policy = ConnectionPolicy::agent_only();
        assert!(!policy.permits_database("bident_v5"));
        assert!(!policy.permits_ingest_path(Path::new("/opt/HADES")));
    }

    #[test]
    fn provisioning_without_limits_permits_nothing_either() {
        // Empty lists mean nothing is in bounds, not everything. A transport
        // that grants the tier and forgets the bounds has granted no reach.
        let policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits::default());
        assert!(!policy.permits_database("bident_v5"));
        assert!(!policy.permits_ingest_path(Path::new("/opt/HADES")));
    }

    #[test]
    fn database_names_are_gated_by_prefix() {
        let policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["bident_".to_string()],
            ingest_roots: Vec::new(),
        });
        assert!(policy.permits_database("bident_v5"));
        assert!(!policy.permits_database("WeaverTools_v4"));
        assert!(!policy.permits_database("_system"));
    }

    #[test]
    fn ingest_paths_cannot_walk_out_of_a_permitted_root() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().join("allowed");
        let outside = tmp.path().join("secrets");
        std::fs::create_dir_all(root.join("inner")).expect("mkdir");
        std::fs::create_dir_all(&outside).expect("mkdir");
        std::fs::write(outside.join("token"), "s3cret").expect("write");

        let policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["bident_".to_string()],
            ingest_roots: vec![root.clone()],
        });

        assert!(policy.permits_ingest_path(&root));
        assert!(policy.permits_ingest_path(&root.join("inner")));

        // The whole point: a traversal that resolves outside the root is refused
        // rather than read, because ingest turns a readable path into queryable
        // vectors.
        assert!(!policy.permits_ingest_path(&outside));
        assert!(!policy.permits_ingest_path(&root.join("../secrets")));
        assert!(!policy.permits_ingest_path(&root.join("../secrets/token")));

        // A path that does not exist cannot be shown to be inside the root, so
        // it is refused rather than guessed at.
        assert!(!policy.permits_ingest_path(&root.join("nope")));
    }

    /// A blank entry is a prefix of every name, so it cannot be treated as one.
    #[test]
    fn an_empty_prefix_does_not_permit_everything() {
        let policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec![String::new()],
            ingest_roots: vec![std::path::PathBuf::from("/opt")],
        });
        assert!(!policy.permits_database("_system"));
        assert!(!policy.permits_database("WeaverTools_v4"));
    }

    /// Self-restriction has to hold for the provisioning tier as well: the Unix
    /// socket grants it with the admin ceiling, and a client that declares
    /// `"session":"agent"` has asked not to have it.
    #[test]
    fn a_self_restricted_session_loses_provisioning() {
        let local = ConnectionPolicy::local_admin();
        assert!(local.allow_provisioning);

        // What handle_request computes, for each resolved session.
        let permitted = |policy: &ConnectionPolicy, session: SessionKind| {
            policy.allow_provisioning && session == policy.max_tier
        };
        assert!(permitted(&local, SessionKind::Admin));
        assert!(
            !permitted(&local, SessionKind::Agent),
            "declaring an agent session must give up provisioning"
        );

        // The network endpoint's granted level IS agent, so it keeps it there.
        let network = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["bident_".to_string()],
            ingest_roots: vec![std::path::PathBuf::from("/opt")],
        });
        assert!(permitted(&network, SessionKind::Agent));
    }

    #[test]
    fn a_local_admin_transport_is_not_narrowed_by_empty_limits() {
        // The Unix socket is a local operator who could already do all of this
        // with the CLI, so empty limits there mean unrestricted rather than
        // nothing. Only the network path fails closed.
        let policy = ConnectionPolicy::local_admin();
        assert!(policy.permits_database("anything"));
        assert!(policy.permits_ingest_path(Path::new("/")));
    }
}

#[cfg(test)]
mod provisioning_target_tests {
    //! A provisioning write may only land in a database the connection could
    //! have created, and no daemon transport may replace a populated schema
    //! (#193). Every refusal here happens before the database is touched.
    use super::*;
    use crate::cursor_mock;
    use crate::home::files::FileLimits;
    use serde_json::json;

    fn bident_only() -> ConnectionPolicy {
        ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["bident_".to_string()],
            ingest_roots: vec![std::env::temp_dir()],
        })
    }

    async fn refused(policy: ConnectionPolicy, database: Option<&str>, request: Value) -> String {
        let mut config = HadesConfig::default();
        config.database.name = database.map(str::to_string);
        // The mock's database is "fixture", which matches no "bident_" prefix.
        let mut mock = cursor_mock::Mock::new(Vec::new()).await;
        let payload = serde_json::to_vec(&request).unwrap();
        let resp = handle_request(
            &mock.pool,
            &config,
            policy,
            &payload,
            Duration::from_secs(5),
        )
        .await;
        assert!(!resp.success, "{resp:?}");
        assert_eq!(
            resp.error_code.as_deref(),
            Some("ACCESS_DENIED"),
            "{resp:?}"
        );
        assert!(
            mock.events.try_recv().is_err(),
            "refused provisioning write reached the database"
        );
        resp.error.unwrap_or_default()
    }

    fn schema_init(force: bool) -> Value {
        json!({"command":"db.schema.init","params":{"seed":"empty","force":force}})
    }

    fn ingest_start() -> Value {
        json!({"command":"ingest.start",
            "params":{"path": std::env::temp_dir().display().to_string()}})
    }

    /// A client with its own database account (g7, s34).
    fn own(database: Option<&str>) -> ConnectionPolicy {
        let mut policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            // A prefix that matches the mock's database, to prove it is ignored.
            database_prefixes: vec!["fix".to_string()],
            ingest_roots: vec![std::env::temp_dir()],
        });
        policy.database_scope = DatabaseScope::Own(database.map(str::to_string));
        policy
    }

    #[test]
    fn an_own_scope_permits_exactly_its_database() {
        assert!(own(Some("alpha_kb")).permits_database("alpha_kb"));
        for other in ["alpha_kb2", "alpha", "fixture", "_system", ""] {
            assert!(!own(Some("alpha_kb")).permits_database(other), "{other}");
        }
        // Review Focus 2: no database means nothing, never the prefix rule.
        assert!(!own(None).permits_database("fixture"));
    }

    #[tokio::test]
    async fn an_account_client_writes_only_into_its_own_database() {
        for request in [schema_init(false), ingest_start()] {
            let name = request["command"].as_str().unwrap().to_string();
            let error = refused(own(Some("alpha_kb")), Some("fixture"), request.clone()).await;
            assert_eq!(
                error,
                format!(
                    "'{name}' runs only in this client's own database 'alpha_kb'; \
                     'fixture' is not it"
                )
            );
            // The pool is on the client's own database, and only the config
            // names another one.
            let error = refused(own(Some("fixture")), Some("other"), request.clone()).await;
            assert_eq!(
                error,
                format!(
                    "'{name}' runs only in this client's own database 'fixture'; 'other' is not it"
                )
            );
            let error = refused(own(None), Some("fixture"), request).await;
            assert_eq!(
                error,
                format!("this client holds no database, so '{name}' cannot run in 'fixture'")
            );
        }
    }

    #[tokio::test]
    async fn an_account_client_creates_no_database() {
        let create = json!({"command":"db.create_database","params":{"name":"alpha_kb"}});
        // Even its own name: the account has no access to _system.
        let error = refused(own(Some("alpha_kb")), Some("alpha_kb"), create).await;
        assert!(error.contains("creates none"), "{error}");
    }

    #[tokio::test]
    async fn an_account_client_cannot_force_a_reseed_of_its_own_database() {
        // The own-database rule lets the call through, and the #193 rule stops it.
        let error = refused(own(Some("fixture")), Some("fixture"), schema_init(true)).await;
        assert!(error.contains("hades db schema init --force"), "{error}");
    }

    #[tokio::test]
    async fn provisioning_writes_refuse_a_database_outside_the_prefixes() {
        // Named (config carries it) and defaulted (only the pool knows it) alike.
        for database in [Some("fixture"), None] {
            for request in [schema_init(false), ingest_start()] {
                let error = refused(bident_only(), database, request).await;
                assert!(error.contains("'fixture'"), "{error}");
                assert!(error.contains("matches no provisioning prefix"), "{error}");
                assert!(error.contains("bident_"), "{error}");
            }
        }
    }

    #[tokio::test]
    async fn ingest_is_refused_when_its_config_database_is_outside_the_prefixes() {
        // `ingest.start` writes into the config's database, so a permitted pool
        // name does not cover a production database named in the config.
        let policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["fix".to_string()],
            ingest_roots: vec![std::env::temp_dir()],
        });
        let error = refused(policy, Some("WeaverTools_v6"), ingest_start()).await;
        assert!(error.contains("'WeaverTools_v6'"), "{error}");
    }

    /// Make `link` lead to `target`, whatever it was before.
    fn turn(link: &Path, target: &Path) {
        let _ = std::fs::remove_file(link);
        std::os::unix::fs::symlink(target, link).unwrap();
    }

    /// An ingest reads whatever its path resolves to, so a shared folder that is
    /// a link must not lead to the kept copies when it is turned after the
    /// startup check (g13 step 2).
    #[tokio::test]
    async fn no_ingest_by_path_reaches_the_user_files() {
        let tmp = tempfile::tempdir().unwrap();
        let around = tmp.path().join("around");
        let files = around.join("files");
        let shared = tmp.path().join("shared");
        let root = tmp.path().join("root");
        let limits = FileLimits {
            max_file: 1,
            max_user: 1,
            reserve: 0,
        };
        let user = |database| UserFiles::for_database(&files, database, limits).unwrap();
        let (own_home, other_home) = (user("fixture").home(), user("beta_kb").home());
        for folder in [&own_home, &other_home, &shared.join("papers")] {
            std::fs::create_dir_all(folder).unwrap();
        }
        turn(&root, &shared);

        let mut policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["fix".into()],
            ingest_roots: vec![root.clone()],
        });
        // A client without an account: one with its own ingests by no path at all
        // (g13 step 3).
        assert_eq!(policy.database_scope, DatabaseScope::Transport);
        policy.closed_dir = Some(files.clone());
        assert!(policy.permits_ingest_path(&root.join("papers")));

        let refuse_all = async || {
            for path in [&other_home, &own_home, &files, &around] {
                let request = json!({"command":"ingest.start",
                    "params":{"path": path.display().to_string()}});
                let error = refused(policy.clone(), Some("fixture"), request).await;
                assert_eq!(
                    error,
                    format!(
                        "this endpoint may not ingest '{}'. It must exist and lie inside \
                         one of the permitted roots: {}",
                        path.display(),
                        root.display()
                    )
                );
            }
        };
        refuse_all().await;
        // Now the root itself holds the files, or lies among them.
        for target in [files.clone(), around.clone(), files.join("beta_kb")] {
            turn(&root, &target);
            refuse_all().await;
            assert!(!policy.permits_ingest_path(&root), "{target:?}");
        }

        // A folder next to the user files, in the same root, stays open.
        turn(&root, &around);
        let beside = around.join("files2");
        std::fs::create_dir(&beside).unwrap();
        assert!(policy.permits_ingest_path(&beside));
        // Where the user files are cannot be told any more, so nothing passes.
        std::fs::rename(&files, around.join("moved")).unwrap();
        assert!(!policy.permits_ingest_path(&beside));
        policy.closed_dir = None;
        assert!(policy.permits_ingest_path(&beside));
    }

    #[test]
    fn a_closed_folder_does_not_limit_the_local_socket() {
        let tmp = tempfile::tempdir().unwrap();
        let mut admin = ConnectionPolicy::local_admin();
        admin.closed_dir = Some(tmp.path().to_path_buf());
        assert!(admin.permits_ingest_path(tmp.path()));
        assert_eq!(admin.attach_scope(), AttachScope::Unrestricted);
    }

    #[tokio::test]
    async fn no_daemon_transport_may_force_a_schema_reseed() {
        for policy in [ConnectionPolicy::local_admin(), bident_only()] {
            let error = refused(policy, Some("fixture"), schema_init(true)).await;
            assert!(
                error.contains("hades db schema init --force") || error.contains("prefix"),
                "{error}"
            );
        }
        // On the local socket, where every database is provisionable, the
        // refusal is the force rule itself rather than the prefix.
        let error = refused(
            ConnectionPolicy::local_admin(),
            Some("fixture"),
            schema_init(true),
        )
        .await;
        assert!(error.contains("does not accept force"), "{error}");
    }

    fn reserving(names: &[&str]) -> ConnectionPolicy {
        let mut policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            // A prefix that matches every name below, so only the reservation refuses.
            database_prefixes: vec!["fix".to_string()],
            ingest_roots: vec![std::env::temp_dir()],
        });
        policy.reserved_databases = names.iter().map(|n| n.to_string()).collect();
        policy
    }

    #[test]
    fn a_reserved_database_is_not_permitted_whatever_the_prefix_says() {
        let policy = reserving(&["fixture", "fix_owned"]);
        assert!(!policy.permits_database("fixture"));
        assert!(!policy.permits_database("fix_owned"));
        // Exact names only: a neighbour under the same prefix is untouched.
        assert!(policy.permits_database("fix_owned2"));
        assert!(policy.permits_database("fix_other"));
        // An empty list is today's behaviour.
        assert!(reserving(&[]).permits_database("fixture"));
    }

    #[test]
    fn a_reservation_also_binds_a_policy_with_no_prefixes() {
        // The admin shortcut must not skip the reservation.
        let mut admin = ConnectionPolicy::local_admin();
        assert!(admin.permits_database("anything"));
        admin.reserved_databases = vec!["anything".to_string()];
        assert!(!admin.permits_database("anything"));
    }

    #[tokio::test]
    async fn a_client_without_an_account_cannot_create_or_provision_a_reserved_database() {
        let create = json!({"command":"db.create_database","params":{"name":"fix_owned"}});
        let error = refused(reserving(&["fix_owned"]), Some("fixture"), create).await;
        assert!(
            error.contains("may not create database 'fix_owned'"),
            "{error}"
        );
        for request in [schema_init(false), ingest_start()] {
            let error = refused(reserving(&["fixture"]), Some("fixture"), request).await;
            assert_eq!(
                error,
                "provisioning writes may target only a database this endpoint may create; \
                 'fixture' is not one"
            );
        }
    }

    // ── The home map (g13 step 1) ───────────────────────────────────────

    const NO_ACCOUNT: &str = "the home map is held only for a client with its own database \
                              account, and this connection has none";

    fn home_list() -> Value {
        json!({"command":"home.list","params":{}})
    }

    fn home_apply() -> Value {
        json!({"command":"home.apply","params":{"revision":0,"ops":[]}})
    }

    #[tokio::test]
    async fn home_commands_are_refused_without_an_own_database() {
        for request in [home_list(), home_apply()] {
            let error = refused(bident_only(), Some("fixture"), request).await;
            assert_eq!(error, NO_ACCOUNT);
        }
    }

    #[tokio::test]
    async fn the_local_socket_cannot_reach_a_home_map() {
        for request in [home_list(), home_apply()] {
            let error = refused(ConnectionPolicy::local_admin(), Some("fixture"), request).await;
            assert_eq!(error, NO_ACCOUNT);
        }
    }

    #[tokio::test]
    async fn home_list_is_refused_to_a_client_that_holds_no_database() {
        let error = refused(own(None), Some("fixture"), home_list()).await;
        assert_eq!(
            error,
            "this client holds no database, so 'home.list' cannot run in 'fixture'"
        );
    }

    #[tokio::test]
    async fn home_list_reads_only_the_own_database() {
        let error = refused(own(Some("other")), Some("fixture"), home_list()).await;
        assert_eq!(
            error,
            "'home.list' runs only in this client's own database 'other'; 'fixture' is not it"
        );
    }

    #[tokio::test]
    async fn home_apply_lands_only_in_the_own_database() {
        let error = refused(own(Some("other")), Some("fixture"), home_apply()).await;
        assert_eq!(
            error,
            "'home.apply' runs only in this client's own database 'other'; 'fixture' is not it"
        );
    }

    #[tokio::test]
    async fn home_apply_needs_the_provisioning_tier() {
        // The database is this client's own, so only the tier refuses.
        let mut policy = ConnectionPolicy::agent_only();
        policy.database_scope = DatabaseScope::Own(Some("fixture".to_string()));
        let error = refused(policy, Some("fixture"), home_apply()).await;
        assert_eq!(
            error,
            "Agent session cannot invoke Provisioning-tier command on this endpoint"
        );
    }

    #[tokio::test]
    async fn the_service_stamps_the_caller_on_home_apply() {
        let mut policy = own(Some("fixture"));
        policy.caller = Some("laptop".to_string());
        // A name already on a command built in-process is overwritten too.
        let mut cmd = DaemonCommand::HomeApply(crate::home::model::ApplyParams {
            revision: 0,
            ops: Vec::new(),
            caller: Some("reader".to_string()),
            files: None,
        });
        apply_transport_authority(&mut cmd, &policy);
        let DaemonCommand::HomeApply(params) = &cmd else {
            panic!("{cmd:?}");
        };
        assert_eq!(params.caller.as_deref(), Some("laptop"));

        // The same policy and database, so only the extra field refuses.
        let mut mock = cursor_mock::Mock::new(Vec::new()).await;
        let mut request = home_apply();
        request["params"]["caller"] = json!("reader");
        let resp = handle_request(
            &mock.pool,
            &HadesConfig::with_database("fixture"),
            policy,
            &serde_json::to_vec(&request).unwrap(),
            Duration::from_secs(5),
        )
        .await;
        assert!(!resp.success, "{resp:?}");
        assert_eq!(resp.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
        assert!(resp.error.unwrap_or_default().contains("caller"));
        assert!(
            mock.events.try_recv().is_err(),
            "a request naming its caller reached the database"
        );
    }

    // ── Choices and uploads (g13 step 2) ────────────────────────────────

    /// The call of the wire fixture, whose data is the base64 of `hello`.
    fn home_put() -> Value {
        let params: Value =
            serde_json::from_str(include_str!("../testdata/home/put_call.json")).unwrap();
        json!({"command":"home.put","params":params})
    }

    fn home_choose() -> Value {
        let params: Value =
            serde_json::from_str(include_str!("../testdata/home/choose_call.json")).unwrap();
        json!({"command":"home.choose","params":params})
    }

    /// A user files dir with nothing in it, and the folder of `database` there.
    fn user_files(database: &str) -> (tempfile::TempDir, UserFiles) {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        std::fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1 << 20,
            reserve: 0,
        };
        let files = UserFiles::for_database(dir.path(), database, limits).unwrap();
        (dir, files)
    }

    /// The two commands of step 3, each as a dry run and as itself.
    fn home_reads() -> Vec<Value> {
        let key = "3f8a1c5e9b2d4760a1c3e5f7092b4d68";
        let mut reads = vec![
            json!({"command":"home.ingest","params":{"files":[key]}}),
            json!({"command":"home.ingest","params":{"files":[key],"dry_run":true}}),
            json!({"command":"home.forget","params":{"with_links":true}}),
        ];
        for command in ["home.ingest", "home.forget"] {
            for dry_run in [true, false] {
                reads.push(json!({"command":command,"params":{"dry_run":dry_run}}));
            }
        }
        reads
    }

    /// Every name below `dir` with its size and times.
    fn listing(dir: &Path) -> Vec<String> {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let meta = entry.metadata().unwrap();
            let times = (meta.modified().unwrap(), meta.len());
            found.push(format!("{} {times:?}", entry.path().display()));
            if meta.is_dir() {
                found.extend(listing(&entry.path()));
            }
        }
        found.sort();
        found
    }

    /// Only the person's own login starts a read or a forget. The database and the
    /// folder of an agent's entry are its user's, so only the tier refuses.
    #[tokio::test]
    async fn home_ingest_and_forget_from_an_agent_entry_touch_nothing() {
        let (dir, files) = user_files("fixture");
        std::fs::create_dir_all(files.home()).unwrap();
        let copy = files.home().join("3f8a1c5e9b2d4760a1c3e5f7092b4d68");
        std::fs::write(copy, "a copy").unwrap();
        let before = listing(dir.path());
        let mut requests = home_reads();
        requests.extend([home_apply(), home_choose(), home_put()]);
        for request in requests {
            for role in [CallerRole::Shared, CallerRole::Agent] {
                let mut policy = ConnectionPolicy::agent_only();
                policy.database_scope = DatabaseScope::Own(Some("fixture".to_string()));
                policy.user_files = Some(files.clone());
                policy.role = role;
                assert_eq!(
                    refused(policy, Some("fixture"), request.clone()).await,
                    "Agent session cannot invoke Provisioning-tier command on this endpoint"
                );
            }
        }
        assert_eq!(listing(dir.path()), before);
    }

    #[tokio::test]
    async fn home_ingest_and_forget_land_only_in_the_own_database() {
        let (dir, files) = user_files("other");
        for request in home_reads() {
            let mut policy = own(Some("other"));
            policy.user_files = Some(files.clone());
            let command = request["command"].as_str().unwrap().to_owned();
            assert_eq!(
                refused(policy, Some("fixture"), request).await,
                format!(
                    "'{command}' runs only in this client's own database 'other'; 'fixture' is \
                     not it"
                )
            );
        }
        assert!(holds_nothing(&dir));
    }

    #[tokio::test]
    async fn the_local_socket_has_no_home_read() {
        for request in home_reads() {
            for policy in [bident_only(), ConnectionPolicy::local_admin()] {
                let error = refused(policy, Some("fixture"), request.clone()).await;
                assert_eq!(error, NO_ACCOUNT);
            }
        }
    }

    /// One text, whatever the path is, so it says nothing about the backend's disk.
    #[tokio::test]
    async fn an_ingest_by_path_from_an_account_client_is_refused_before_the_path() {
        let shared = tempfile::tempdir().unwrap();
        let inside = shared.path().join("papers");
        std::fs::create_dir(&inside).unwrap();
        for path in ["/", "/no/such/folder", inside.to_str().unwrap()] {
            let mut policy = own(Some("fixture"));
            policy.provisioning.ingest_roots = vec![shared.path().to_owned()];
            let request = json!({"command":"ingest.start","params":{"path":path}});
            assert_eq!(
                refused(policy, Some("fixture"), request).await,
                "a client with its own database account reads its files through the home map, \
                 and holds no ingest by path. home_ingest starts a read of the chosen files"
            );
        }
    }

    #[tokio::test]
    async fn the_service_stamps_the_folder_on_each_home_command() {
        let (dir, files) = user_files("fixture");
        let (_other_dir, others) = user_files("other");
        let mut policy = own(Some("fixture"));
        for given in [Some(files.clone()), None] {
            policy.user_files = given.clone();
            let named = Some(vec!["3f8a1c5e9b2d4760a1c3e5f7092b4d68".to_owned()]);
            let mut ingest = DaemonCommand::HomeIngest(crate::home::model::IngestParams {
                files: named.clone(),
                user_files: Some(others.clone()),
                ..Default::default()
            });
            apply_transport_authority(&mut ingest, &policy);
            assert!(matches!(
                &ingest,
                DaemonCommand::HomeIngest(p) if p.user_files == given && p.files == named
            ));
            let mut forget = DaemonCommand::HomeForget(crate::home::model::ForgetParams {
                files: Some(others.clone()),
                ..Default::default()
            });
            apply_transport_authority(&mut forget, &policy);
            assert!(matches!(&forget, DaemonCommand::HomeForget(p) if p.files == given));
            let mut figure = DaemonCommand::DbFigure(dispatch::DbFigureParams {
                figure_key: "f".into(),
                scope: AttachScope::Unrestricted,
                files: Some(others.clone()),
            });
            apply_transport_authority(&mut figure, &policy);
            assert!(matches!(&figure, DaemonCommand::DbFigure(p) if p.files == given));
        }

        let place = json!({"dir": "/", "database": "other"});
        for (command, field, value) in [
            ("home.ingest", "user_files", json!("x")),
            ("home.ingest", "user_files", place.clone()),
            ("home.ingest", "files", place.clone()),
            ("home.forget", "files", json!(["x"])),
            ("home.forget", "files", place),
            ("home.forget", "file", json!("x")),
        ] {
            let request = json!({"command": command, "params": {field: value}});
            let resp = sent_by_the_owner(Some(files.clone()), &request).await;
            assert_eq!(resp.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
        }
        // A list is only ever a list of row keys.
        let request = json!({"command": "home.ingest", "params": {"files": ["../other"]}});
        let resp = sent_by_the_owner(Some(files.clone()), &request).await;
        assert_eq!(resp.error_code.as_deref(), Some("INVALID_PARAMS"));
        assert!(!resp.error.unwrap().contains("../other"));
        assert!(holds_nothing(&dir));
    }

    #[tokio::test]
    async fn an_endpoint_without_copies_reads_and_forgets_nothing() {
        for request in home_reads() {
            let resp = sent_by_the_owner(None, &request).await;
            assert_eq!(resp.error_code.as_deref(), Some("READ_REFUSED"));
            assert!(resp.error.unwrap().starts_with("off: "));
        }
    }

    fn holds_nothing(dir: &tempfile::TempDir) -> bool {
        std::fs::read_dir(dir.path()).unwrap().next().is_none()
    }

    #[tokio::test]
    async fn home_choose_and_put_land_only_in_the_own_database() {
        let (dir, files) = user_files("other");
        for request in [home_choose(), home_put()] {
            let mut policy = own(Some("other"));
            policy.user_files = Some(files.clone());
            let error = refused(policy, Some("fixture"), request.clone()).await;
            let command = request["command"].as_str().unwrap();
            assert_eq!(
                error,
                format!(
                    "'{command}' runs only in this client's own database 'other'; 'fixture' is \
                     not it"
                )
            );
            let error = refused(own(None), Some("fixture"), request.clone()).await;
            assert_eq!(
                error,
                format!("this client holds no database, so '{command}' cannot run in 'fixture'")
            );
        }
        assert!(holds_nothing(&dir));
    }

    #[tokio::test]
    async fn home_choose_and_put_are_refused_without_an_own_database() {
        for request in [home_choose(), home_put()] {
            for policy in [bident_only(), ConnectionPolicy::local_admin()] {
                let error = refused(policy, Some("fixture"), request.clone()).await;
                assert_eq!(error, NO_ACCOUNT);
            }
        }
    }

    /// An agent's entry has the tier `read`. The database and the folder are its
    /// own here, so only the tier refuses.
    #[tokio::test]
    async fn home_choose_and_put_from_a_read_entry_touch_nothing() {
        let (dir, files) = user_files("fixture");
        for request in [home_choose(), home_put()] {
            let mut policy = ConnectionPolicy::agent_only();
            policy.database_scope = DatabaseScope::Own(Some("fixture".to_string()));
            policy.user_files = Some(files.clone());
            let error = refused(policy, Some("fixture"), request.clone()).await;
            assert_eq!(
                error,
                "Agent session cannot invoke Provisioning-tier command on this endpoint"
            );

            let mut guided = own(Some("fixture"));
            guided.guided_reading = true;
            guided.user_files = Some(files.clone());
            let error = refused(guided, Some("fixture"), request).await;
            assert_eq!(
                error,
                "guided reading permits proposals, not direct graph or ingestion writes"
            );
        }
        assert!(holds_nothing(&dir));
    }

    /// Send `request` as the client `laptop` that owns the database `fixture`.
    /// The database must not be asked.
    async fn sent_by_the_owner(files: Option<UserFiles>, request: &Value) -> DaemonResponse {
        let mut policy = own(Some("fixture"));
        policy.caller = Some("laptop".to_string());
        policy.user_files = files;
        let mut mock = cursor_mock::Mock::new(Vec::new()).await;
        let resp = handle_request(
            &mock.pool,
            &HadesConfig::with_database("fixture"),
            policy,
            &serde_json::to_vec(request).unwrap(),
            Duration::from_secs(5),
        )
        .await;
        assert!(!resp.success, "{resp:?}");
        assert!(mock.events.try_recv().is_err(), "the database was asked");
        resp
    }

    #[tokio::test]
    async fn the_service_stamps_the_folder_and_a_request_cannot() {
        let (dir, files) = user_files("fixture");
        let (_other_dir, others) = user_files("other");
        let mut policy = own(Some("fixture"));
        policy.caller = Some("laptop".to_string());

        // What a command built in-process holds is overwritten, also by nothing.
        for given in [Some(files.clone()), None] {
            policy.user_files = given.clone();
            let params = home_put()["params"].take();
            let mut params: crate::home::model::PutParams = serde_json::from_value(params).unwrap();
            params.files = Some(others.clone());
            let mut put = DaemonCommand::HomePut(params);
            apply_transport_authority(&mut put, &policy);
            assert!(matches!(&put, DaemonCommand::HomePut(p) if p.files == given));

            let mut list = DaemonCommand::HomeList(crate::home::model::ListParams {
                max_file: Some(7),
                ..Default::default()
            });
            apply_transport_authority(&mut list, &policy);
            let max = given.as_ref().map(|files| files.limits().max_file);
            assert!(matches!(&list, DaemonCommand::HomeList(p) if p.max_file == max));

            let mut apply = DaemonCommand::HomeApply(crate::home::model::ApplyParams {
                revision: 0,
                ops: Vec::new(),
                caller: None,
                files: Some(others.clone()),
            });
            apply_transport_authority(&mut apply, &policy);
            assert!(matches!(&apply, DaemonCommand::HomeApply(p) if p.files == given));
        }
        let mut choose = DaemonCommand::HomeChoose(crate::home::model::ChooseParams {
            caller: Some("reader".to_string()),
            ..Default::default()
        });
        apply_transport_authority(&mut choose, &policy);
        assert!(matches!(
            &choose,
            DaemonCommand::HomeChoose(p) if p.caller.as_deref() == Some("laptop")
        ));

        for (mut request, field) in [
            (home_put(), "files"),
            (home_put(), "caller"),
            (home_put(), "path"),
            (home_choose(), "caller"),
        ] {
            request["params"][field] = json!("x");
            let resp = sent_by_the_owner(Some(files.clone()), &request).await;
            assert_eq!(resp.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
        }
        assert!(holds_nothing(&dir));
    }

    #[tokio::test]
    async fn an_upload_refusal_has_its_own_code() {
        let resp = sent_by_the_owner(None, &home_put()).await;
        assert_eq!(resp.error_code.as_deref(), Some("UPLOAD_REFUSED"));
        assert_eq!(
            resp.error.as_deref(),
            Some("off: this endpoint keeps no copies of chosen files")
        );
    }

    #[tokio::test]
    async fn a_folder_of_another_database_is_refused_by_the_service_too() {
        let (dir, others) = user_files("other");
        let resp = sent_by_the_owner(Some(others), &home_put()).await;
        assert_eq!(resp.error_code.as_deref(), Some("SERVICE_ERROR"));
        assert!(holds_nothing(&dir));
    }

    /// serde repeats a value of the wrong type and a name it does not know, and
    /// either can be a part of a file.
    #[tokio::test]
    async fn a_refused_put_repeats_nothing_of_what_was_sent() {
        let (_dir, files) = user_files("fixture");
        let bytes = "aGVsbG8gd29ybGQh".repeat(1_000);
        let mut cases = Vec::new();
        for field in ["offset", "size", "key", "sha256", "mtime", "data", "other"] {
            let mut request = home_put();
            request["params"][field] = json!(bytes);
            cases.push(request);
        }
        for value in [json!([bytes]), json!({"x": bytes})] {
            let mut request = home_put();
            request["params"]["data"] = value;
            cases.push(request);
        }
        let mut named = home_put();
        named["params"][&bytes] = json!(1);
        cases.push(named);
        let mut bare = home_put();
        bare["params"] = json!(bytes);
        cases.push(bare);

        for request in cases {
            let resp = sent_by_the_owner(Some(files.clone()), &request).await;
            let shown = serde_json::to_string(&resp).unwrap();
            assert!(!shown.contains("aGVsbG8"), "{:.300}", shown);
            assert!(shown.len() < 500, "{} bytes", shown.len());
        }
    }

    fn conversation_calls() -> [Value; 3] {
        let call = |name: &str, text: &str| {
            let params: Value = serde_json::from_str(text).unwrap();
            json!({"command": name, "params": params})
        };
        let forget = include_str!("../testdata/conversations/forget_call.json");
        let mut look = call("conversation.forget", forget);
        look["params"]["dry_run"] = json!(true);
        [
            call(
                "conversation.put",
                include_str!("../testdata/conversations/put_call.json"),
            ),
            call("conversation.forget", forget),
            look,
        ]
    }

    /// A conversation is one user's own, and only the person sends or removes it (g16).
    #[tokio::test]
    async fn conversations_need_an_own_database_and_the_persons_login() {
        for request in conversation_calls() {
            for policy in [bident_only(), ConnectionPolicy::local_admin()] {
                let error = refused(policy, Some("fixture"), request.clone()).await;
                assert_eq!(
                    error,
                    "conversations are held only for a client with its own database account, \
                     and this connection has none"
                );
            }
            let error = refused(own(Some("other")), Some("fixture"), request.clone()).await;
            assert!(error.contains("own database 'other'"), "{error}");
            for role in [CallerRole::Shared, CallerRole::Agent] {
                let mut policy = ConnectionPolicy::agent_only();
                policy.database_scope = DatabaseScope::Own(Some("fixture".to_string()));
                policy.role = role;
                let error = refused(policy, Some("fixture"), request.clone()).await;
                assert_eq!(
                    error,
                    "Agent session cannot invoke Provisioning-tier command on this endpoint"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_refused_conversation_put_repeats_nothing_of_what_was_sent() {
        let planted = "planted words ".repeat(100);
        for (at, field) in [
            ("/params", "conversation"),
            ("/params", "body"),
            ("/params", "other"),
            ("/params/body", "text"),
            ("/params/body", "speaker"),
            ("/params/body", "files"),
        ] {
            for value in [json!(planted), json!([planted]), json!({"x": planted})] {
                let mut request = conversation_calls()[0].clone();
                request.pointer_mut(at).unwrap()[field] = value;
                let resp = sent_by_the_owner(None, &request).await;
                let shown = serde_json::to_string(&resp).unwrap();
                assert!(!shown.contains("planted"), "{field}: {:.300}", shown);
            }
        }
    }

    #[test]
    fn no_second_copy_of_a_part_is_kept() {
        let command = |request| serde_json::from_value::<DaemonCommand>(request).unwrap();
        assert_eq!(fallback_payload(&command(home_put())), None);
        let [put, ..] = conversation_calls();
        assert_eq!(fallback_payload(&command(put)), None);
        let list = fallback_payload(&command(home_list())).unwrap();
        assert_eq!(list["command"], "home.list");
    }
}

#[cfg(test)]
mod insert_outcome_tests {
    use super::*;
    use serde_json::{Value, json};

    async fn insert(data: Value, response: Value) -> DaemonResponse {
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply::page(response)]).await;
        let payload =
            serde_json::to_vec(&json!({"request_id":"insert-test", "command":"db.insert",
            "params":{"collection":"docs", "data":data}}))
            .unwrap();
        let result = handle_request(
            &mock.pool,
            &HadesConfig::default(),
            ConnectionPolicy::local_admin(),
            &payload,
            Duration::from_secs(3),
        )
        .await;
        assert_eq!(mock.event("POST document/docs").await, data);
        assert_eq!(result.request_id.as_deref(), Some("insert-test"));
        assert!(
            mock.events.try_recv().is_err(),
            "insert must not retry automatically"
        );
        result
    }
    fn good() -> Value {
        json!({"_id":"docs/new", "_key":"new", "_rev":"revision"})
    }
    fn bad() -> Value {
        json!({"error":true,"errorNum":1210,"errorMessage":"duplicate fixture key"})
    }

    #[tokio::test]
    async fn insert_failure_envelope_preserves_partial_outcome_diagnostics() {
        for (responses, expected) in [
            (json!([good(), bad()]), "1 succeeded, 1 failed"),
            (json!([bad(), bad()]), "0 succeeded, 2 failed"),
        ] {
            let result = insert(json!([{}, {}]), responses).await;
            assert!(!result.success);
            assert_eq!(result.error_code.as_deref(), Some("INSERT_FAILED"));
            assert!(result.data.is_none());
            let error = result.error.unwrap();
            assert!(error.contains(expected), "{error}");
            assert!(error.contains("1210") && error.contains("duplicate fixture key"));
            assert!(error.contains("successful items remain committed"));
            assert!(error.contains("\"index\":1"));
        }
    }

    #[tokio::test]
    async fn insert_success_preserves_single_and_array_payloads() {
        for (input, output) in [
            (json!({"error":true}), good()),
            (json!([{}, {}]), json!([good(), good()])),
            (json!([]), json!([])),
        ] {
            let result = insert(input, output.clone()).await;
            assert!(result.success, "{:?}", result);
            assert_eq!(result.data, Some(output));
            assert!(result.error.is_none());
        }
    }

    #[tokio::test]
    async fn malformed_insert_responses_do_not_claim_known_outcomes() {
        for response in [
            json!({}),
            json!([good()]),
            json!([good(), null]),
            json!([good(), {}]),
            json!([good(),{"error":"true"}]),
        ] {
            let result = insert(json!([{}, {}]), response).await;
            assert!(!result.success);
            assert_eq!(result.error_code.as_deref(), Some("QUERY_FAILED"));
            assert!(result.error.unwrap().contains("write outcome is uncertain"));
        }
        let result = insert(json!({}), json!([])).await;
        assert!(!result.success);
    }

    #[tokio::test]
    async fn invalid_insert_input_is_rejected_before_any_write() {
        for input in [json!(null), json!("text"), json!([{}, 1])] {
            let mut mock = cursor_mock::Mock::new(vec![]).await;
            let payload = serde_json::to_vec(
                &json!({"command":"db.insert","params":{"collection":"docs","data":input}}),
            )
            .unwrap();
            let result = handle_request(
                &mock.pool,
                &HadesConfig::default(),
                ConnectionPolicy::local_admin(),
                &payload,
                Duration::from_secs(3),
            )
            .await;
            assert!(!result.success);
            assert_eq!(result.error_code.as_deref(), Some("INVALID_PARAMS"));
            assert!(mock.events.try_recv().is_err());
        }
    }
}

#[cfg(test)]
mod materialization_outcome_tests {
    use super::*;
    use serde_json::json;

    fn page(value: Value) -> cursor_mock::Reply {
        cursor_mock::Reply::page(value)
    }
    fn failure() -> cursor_mock::Reply {
        cursor_mock::Reply {
            status: 503,
            body: json!({"error":true,"errorNum":503,"errorMessage":"injected failure"}),
            gate: None,
        }
    }
    fn setup(strategy: &str, existing_edge: bool) -> Vec<cursor_mock::Reply> {
        let mut collections = vec![
            json!({"name":"hades_schema","type":2}),
            json!({"name":"docs","type":2}),
        ];
        if existing_edge {
            collections.push(json!({"name":"edges","type":3}));
        }
        vec![
            page(json!({"result":collections})),
            page(json!({"hasMore":false,"result":[
                {"schema_type":"schema_meta"},
                {"schema_type":"edge_definition","name":"edges","source_field":"related","from_collections":["docs"],"to_collections":["docs"],"materialize_strategy":strategy},
                {"schema_type":"named_graph","name":"fixture_graph","edge_definitions":["edges"]}
            ]})),
            page(json!({"result":collections})),
        ]
    }
    async fn execute(
        replies: Vec<cursor_mock::Reply>,
        dry_run: bool,
        register: bool,
    ) -> DaemonResponse {
        let mock = cursor_mock::Mock::new(replies).await;
        let payload = serde_json::to_vec(&json!({"request_id":"materialize-test","command":"db.graph.materialize","params":{"dry_run":dry_run,"register":register}})).unwrap();
        let response = handle_request(
            &mock.pool,
            &HadesConfig::default(),
            ConnectionPolicy::local_admin(),
            &payload,
            Duration::from_secs(3),
        )
        .await;
        assert_eq!(response.request_id.as_deref(), Some("materialize-test"));
        response
    }
    fn report(response: DaemonResponse) -> Value {
        assert!(!response.success, "{response:?}");
        assert!(response.data.is_none());
        assert_eq!(
            response.error_code.as_deref(),
            Some("MATERIALIZATION_FAILED")
        );
        let error = response.error.unwrap();
        assert!(error.contains("earlier writes, if any, remain committed"));
        serde_json::from_str(
            error
                .split_once("inspect report before retrying: ")
                .unwrap()
                .1,
        )
        .unwrap()
    }
    fn source() -> cursor_mock::Reply {
        page(json!({"hasMore":false,"result":[{"_id":"docs/start","ref":"docs/end"}]}))
    }
    #[tokio::test]
    async fn scan_and_strategy_errors_fail_including_dry_run() {
        for dry_run in [false, true] {
            let mut replies = setup("standard", true);
            replies.push(failure());
            let r = report(execute(replies, dry_run, false).await);
            assert_eq!(r["dry_run"], dry_run);
            assert_eq!(r["totals"]["collections_scanned"], 1);
            assert_eq!(r["totals"]["errors"].as_array().unwrap().len(), 1);
        }
        let r = report(execute(setup("unsupported", true), false, false).await);
        assert!(
            r["totals"]["errors"][0]
                .as_str()
                .unwrap()
                .contains("unknown materialize_strategy")
        );
    }
    #[tokio::test]
    async fn import_creation_and_registration_errors_retain_outcomes() {
        let mut replies = setup("standard", true);
        replies.push(source());
        replies.push(page(json!({"created":0,"updated":0,"errors":1})));
        let r = report(execute(replies, false, false).await);
        assert_eq!(r["totals"]["edges_created"], 0);
        assert!(
            r["totals"]["errors"][0]
                .as_str()
                .unwrap()
                .contains("1 of 1 documents failed")
        );
        let mut replies = setup("standard", false);
        replies.extend([source(), failure(), failure()]);
        let r = report(execute(replies, false, false).await);
        assert_eq!(r["totals"]["errors"].as_array().unwrap().len(), 2);
        let mut replies = setup("standard", true);
        replies.extend([source(), page(json!({"created":1,"errors":0})), failure()]);
        let r = report(execute(replies, false, true).await);
        assert_eq!(r["totals"]["edges_created"], 1);
        assert!(
            r["totals"]["errors"][0]
                .as_str()
                .unwrap()
                .contains("create graph fixture_graph")
        );
    }
    #[tokio::test]
    async fn missing_collections_and_skipped_references_are_not_execution_failures() {
        let mut replies = setup("standard", true);
        replies[2].body = json!({"result":[{"name":"hades_schema","type":2}]});
        let response = execute(replies, false, false).await;
        assert!(response.success, "{response:?}");
        assert_eq!(response.data.unwrap()["totals"]["collections_missing"], 1);
        let mut replies = setup("standard", true);
        replies.push(page(
            json!({"hasMore":false,"result":[{"_id":"docs/start","ref":"bare-key"}]}),
        ));
        let response = execute(replies, false, false).await;
        assert!(response.success, "{response:?}");
        assert_eq!(response.data.unwrap()["totals"]["edges_skipped"], 1);
    }

    #[tokio::test]
    async fn successful_materialization_and_dry_run_preserve_report() {
        for dry_run in [false, true] {
            let mut replies = setup("standard", true);
            replies.push(source());
            if !dry_run {
                replies.extend([
                    page(json!({"created":1,"errors":0})),
                    page(json!({"error":false})),
                ]);
            }
            let response = execute(replies, dry_run, true).await;
            assert!(response.success, "{response:?}");
            let r = response.data.unwrap();
            assert_eq!(r["totals"]["edges_created"], 1);
            assert_eq!(r["totals"]["errors"], json!([]));
            assert_eq!(
                r["named_graphs_registered"],
                if dry_run {
                    json!([])
                } else {
                    json!(["fixture_graph"])
                }
            );
        }
    }
}

#[cfg(test)]
mod graph_response_tests {
    use super::*;
    use serde_json::json;

    async fn request(
        command: &str,
        params: Value,
        replies: Vec<Value>,
    ) -> (DaemonResponse, cursor_mock::Mock) {
        let mock =
            cursor_mock::Mock::new(replies.into_iter().map(cursor_mock::Reply::page).collect())
                .await;
        let payload = serde_json::to_vec(
            &json!({"request_id":"graph-test", "command":command,"params":params}),
        )
        .unwrap();
        let response = handle_request(
            &mock.pool,
            &HadesConfig::default(),
            ConnectionPolicy::local_admin(),
            &payload,
            Duration::from_secs(3),
        )
        .await;
        assert_eq!(response.request_id.as_deref(), Some("graph-test"));
        (response, mock)
    }

    #[tokio::test]
    async fn malformed_graph_metadata_fails_listing_and_automatic_resolution() {
        for command in ["db.graph.list", "db.graph.neighbors"] {
            let (response, mut mock) = request(
                command,
                json!({"vertex":"docs/start","direction":"any"}),
                vec![json!({})],
            )
            .await;
            assert!(!response.success, "{response:?}");
            assert_eq!(response.error_code.as_deref(), Some("QUERY_FAILED"));
            assert!(response.data.is_none());
            assert!(response.error.unwrap().contains("graphs must be an array"));
            mock.event("GET gharial").await;
            assert!(
                mock.events.try_recv().is_err(),
                "malformed discovery must not issue a traversal"
            );
        }
    }

    #[tokio::test]
    async fn automatic_graph_selection_preserves_absence_ambiguity_and_single_graph() {
        for (graphs, message) in [
            (json!([]), "no named graph"),
            (
                json!([{"_key":"one","edgeDefinitions":[]},{"_key":"two","edgeDefinitions":[]}]),
                "2 named graphs",
            ),
        ] {
            let (response, mut mock) = request(
                "db.graph.neighbors",
                json!({"vertex":"docs/start","direction":"any"}),
                vec![json!({"graphs":graphs})],
            )
            .await;
            assert!(!response.success, "{response:?}");
            assert!(response.error.unwrap().contains(message));
            mock.event("GET gharial").await;
            assert!(mock.events.try_recv().is_err());
        }
        let (response, mut mock) = request(
            "db.graph.neighbors",
            json!({"vertex":"docs/start","direction":"any"}),
            vec![
                json!({"graphs":[{"_key":"only_graph","edgeDefinitions":[]}]}),
                json!({"result":[],"hasMore":false}),
            ],
        )
        .await;
        assert!(response.success, "{response:?}");
        mock.event("GET gharial").await;
        let query = mock.event("POST cursor").await;
        assert_eq!(query["bindVars"]["graph"], "only_graph");
        assert!(mock.events.try_recv().is_err());
    }
}

#[cfg(test)]
mod orientation_outcome_tests {
    use super::*;
    use serde_json::json;

    fn page(value: Value) -> cursor_mock::Reply {
        cursor_mock::Reply::page(value)
    }
    fn error(status: u16) -> cursor_mock::Reply {
        cursor_mock::Reply {
            status,
            body: json!({"error":true,"code":status,"errorNum":if status==404 {1203} else {status as u32},"errorMessage":"injected metadata failure"}),
            gate: None,
        }
    }
    fn empty_rows() -> cursor_mock::Reply {
        page(json!({"hasMore":false,"result":[]}))
    }
    async fn orient(collection: Option<&str>, replies: Vec<cursor_mock::Reply>) -> DaemonResponse {
        let mock = cursor_mock::Mock::new(replies).await;
        let payload=serde_json::to_vec(&json!({"command":"orient","request_id":"orient-test","params":{"collection":collection}})).unwrap();
        let response = handle_request(
            &mock.pool,
            &HadesConfig::default(),
            ConnectionPolicy::local_admin(),
            &payload,
            Duration::from_secs(3),
        )
        .await;
        assert_eq!(response.request_id.as_deref(), Some("orient-test"));
        response
    }
    fn failed(response: DaemonResponse, stage: &str) {
        assert!(!response.success, "{response:?}");
        assert!(response.data.is_none());
        assert_eq!(response.error_code.as_deref(), Some("QUERY_FAILED"));
        let message = response.error.unwrap();
        assert!(message.contains(stage), "{message}");
    }
    #[tokio::test]
    async fn detail_propagates_malformed_authorization_and_backend_errors() {
        for stage in 0..3 {
            for status in [200, 403, 503] {
                let mut replies = vec![page(json!({"count":2}))];
                for _ in 0..stage {
                    replies.push(empty_rows());
                }
                replies.push(if status == 200 {
                    page(json!({}))
                } else {
                    error(status)
                });
                failed(
                    orient(Some("docs"), replies).await,
                    [
                        "orientation sample",
                        "orientation recent documents",
                        "orientation indexes",
                    ][stage],
                );
            }
        }
    }
    #[tokio::test]
    async fn detail_preserves_empty_and_missing_collection_results() {
        for missing in [false, true] {
            let replies = if missing {
                (0..4).map(|_| error(404)).collect()
            } else {
                vec![
                    page(json!({"count":0})),
                    empty_rows(),
                    empty_rows(),
                    page(json!({"indexes":[]})),
                ]
            };
            let response = orient(Some("docs"), replies).await;
            assert!(response.success, "{response:?}");
            assert_eq!(
                response.data.unwrap(),
                json!({"database":"fixture","collection":"docs","count":0,"schema_fields":[],"recent":[],"indexes":[]})
            );
        }
    }
    #[tokio::test]
    async fn overview_recent_failure_is_not_absence() {
        for status in [200, 403, 503] {
            let mut replies = (0..3).map(|_| page(json!({"count":0}))).collect::<Vec<_>>();
            replies.push(page(json!({"indexes":[]})));
            replies.push(if status == 200 {
                page(json!({}))
            } else {
                error(status)
            });
            failed(orient(None, replies).await, "orientation recent documents");
        }
        for missing in [false, true] {
            let mut replies = Vec::new();
            for _ in crate::db::collections::CollectionProfile::all() {
                if missing {
                    replies.extend((0..5).map(|_| error(404)));
                } else {
                    replies.extend((0..3).map(|_| page(json!({"count":0}))));
                    replies.push(page(json!({"indexes":[
                        {"id":"c/0","type":"primary","fields":["_key"]},
                        {"id":"c/1","type":"persistent","fields":["tags[*]"]},
                        {"id":"c/2","type":"persistent","fields":["kind","tags"]}]})));
                    replies.push(empty_rows());
                }
            }
            let response = orient(None, replies).await;
            assert!(response.success, "{response:?}");
            let data = response.data.unwrap();
            assert_eq!(
                data["profiles"].as_array().unwrap().len(),
                crate::db::collections::CollectionProfile::all().len()
            );
            for profile in data["profiles"].as_array().unwrap() {
                let fields = match missing {
                    true => json!([]),
                    false => json!(["kind", "tags"]),
                };
                assert_eq!(profile["filter_fields"], fields);
            }
            assert_eq!(
                data["totals"],
                json!({"documents":0,"chunks":0,"embeddings":0})
            );
        }
    }
}

#[cfg(test)]
mod compliance_outcome_tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn report_envelope_preserves_incomplete_evidence_and_verdict() {
        let root = tempfile::tempdir().unwrap();
        let file = root.path().join("claim.rs");
        let socket = root.path().join("embedding.sock");
        // No verified reference in these cases, so no embedding request is needed.
        let _listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let mut config = HadesConfig::default();
        config.embedding.service.socket = socket.display().to_string();
        let empty = json!({"result":[],"hasMore":false});
        let found = json!({"result":[{"_key":"smell-032-test","_id":"smell_specs/smell-032-test","name":"CS-32: example","smell_id":32}],"hasMore":false});
        for (case, content, rows, expected) in [
            ("empty", "fn example() {}", vec![empty.clone()], true),
            (
                "missing",
                "// CS-32",
                vec![empty.clone(), empty.clone()],
                false,
            ),
            (
                "unlinked",
                "// CS-32",
                vec![empty.clone(), found, empty],
                false,
            ),
        ] {
            std::fs::write(&file, content).unwrap();
            let mock =
                cursor_mock::Mock::new(rows.into_iter().map(cursor_mock::Reply::page).collect())
                    .await;
            let payload = serde_json::to_vec(&json!({"command":"smell.report",
                "request_id":"compliance-verdict","params":{"path":file}}))
            .unwrap();
            let response = handle_request(
                &mock.pool,
                &config,
                ConnectionPolicy::local_admin(),
                &payload,
                Duration::from_secs(3),
            )
            .await;
            assert!(response.success, "{case}: {response:?}");
            assert_eq!(response.request_id.as_deref(), Some("compliance-verdict"));
            assert!(response.error.is_none());
            let data = response.data.unwrap();
            assert_eq!(data["passed"], expected, "{case}: {data}");
            if case != "empty" {
                let key = if case == "missing" {
                    "missing_from_graph"
                } else {
                    "unlinked_claims"
                };
                assert_eq!(data["ref_verification"][key].as_array().unwrap().len(), 1);
            }
        }
    }
    // ── Proxy error codes (s12b, spec 4.2 item 9) ───────────────────────

    /// A config pinned to two socket paths in `dir`, neither created.
    fn pinned_config(dir: &Path) -> (HadesConfig, PathBuf, PathBuf) {
        let ro = dir.join("ro.sock");
        let rw = dir.join("rw.sock");
        let mut config = HadesConfig::with_database("s12b_codes");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(ro.to_string_lossy().into_owned());
        config.database.sockets.readwrite = Some(rw.to_string_lossy().into_owned());
        (config, ro, rw)
    }

    /// A mock proxy that refuses every request, as `arango-rwproxy` does.
    fn serve_refusals(socket: &Path) -> tokio::task::JoinHandle<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::UnixListener::bind(socket).unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        match stream.read_u8().await {
                            Ok(byte) => request.push(byte),
                            Err(_) => return,
                        }
                    }
                    let body = "write operations are not permitted";
                    let reply = format!(
                        "HTTP/1.1 403 Forbidden\r\nX-Arango-Proxy: refused\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(reply.as_bytes()).await;
                });
            }
        })
    }

    async fn code_for(config: &HadesConfig, command: serde_json::Value) -> DaemonResponse {
        let pool = ArangoPool::from_config(config).unwrap();
        handle_request(
            &pool,
            config,
            ConnectionPolicy::local_admin(),
            &serde_json::to_vec(&command).unwrap(),
            Duration::from_secs(5),
        )
        .await
    }

    /// Run `command` against a missing socket and against a refusing proxy.
    async fn assert_proxy_codes(command: serde_json::Value) {
        let dir = tempfile::tempdir().unwrap();
        let (config, _ro, rw) = pinned_config(dir.path());

        let missing = code_for(&config, command.clone()).await;
        assert!(!missing.success);
        assert_eq!(
            missing.error_code.as_deref(),
            Some("DATABASE_UNAVAILABLE"),
            "{missing:?}"
        );

        let server = serve_refusals(&rw);
        let refused = code_for(&config, command).await;
        server.abort();
        assert!(!refused.success);
        assert_eq!(
            refused.error_code.as_deref(),
            Some("PROXY_REFUSED"),
            "{refused:?}"
        );
    }

    #[tokio::test]
    async fn insert_maps_unavailable_and_refused() {
        assert_proxy_codes(json!({
            "command": "db.insert",
            "params": {"collection": "c", "data": {"a": 1}}
        }))
        .await;
    }

    #[tokio::test]
    async fn create_database_maps_unavailable_not_service_error() {
        assert_proxy_codes(json!({
            "command": "db.create_database",
            "params": {"name": "s12b_check_codes"}
        }))
        .await;
    }

    #[tokio::test]
    async fn graph_create_maps_unavailable_and_refused() {
        assert_proxy_codes(json!({
            "command": "db.graph.create",
            "params": {"name": "g", "edge_definitions": []}
        }))
        .await;
    }

    /// A fallback-on config whose two configured sockets exist but refuse
    /// every connection: each is bound and its listener dropped, so the file
    /// stays. Resolution takes an existing configured socket before the
    /// direct one, so no request can reach an arangod running on the test
    /// machine at /run/arangodb3/arangodb.sock. Asserted, not assumed.
    fn fallback_on_refusing(dir: &Path) -> (HadesConfig, PathBuf, PathBuf) {
        let (mut config, ro, rw) = pinned_config(dir);
        config.database.sockets.fallback = true;
        for path in [&ro, &rw] {
            drop(std::os::unix::net::UnixListener::bind(path).unwrap());
            assert!(path.exists());
        }
        let mut system = config.clone();
        system.database.name = Some("_system".into());
        for (cfg, read_only, path) in [
            (&config, true, &ro),
            (&config, false, &rw),
            (&system, false, &rw),
        ] {
            let client = crate::db::ArangoClient::from_config(cfg, read_only).unwrap();
            assert_eq!(client.socket_path(), Some(path.as_path()));
        }
        (config, ro, rw)
    }

    /// Fallback on keeps today's codes: the named errors are never produced.
    #[tokio::test]
    async fn fallback_on_keeps_existing_code() {
        let dir = tempfile::tempdir().unwrap();
        let (config, _ro, _rw) = fallback_on_refusing(dir.path());
        let resp = code_for(
            &config,
            json!({"command":"db.insert","params":{"collection":"c","data":{"a":1}}}),
        )
        .await;
        assert_eq!(resp.error_code.as_deref(), Some("QUERY_FAILED"), "{resp:?}");
    }

    /// s37: a database name the caller never sent is not the caller's
    /// parameter. The pool is built by hand because `from_config` refuses the
    /// name; the socket does not exist, so nothing can be sent either way.
    #[tokio::test]
    async fn a_bad_configured_database_name_is_not_the_callers_parameter() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["", "a/b"] {
            let client = crate::db::ArangoClient::with_socket(
                dir.path().join("absent.sock"),
                name,
                "fixture",
                "fixture",
            );
            let pool = ArangoPool::new(client.clone(), client);
            for command in [
                json!({"command":"db.count","params":{"collection":"docs"}}),
                json!({"command":"task.show","params":{"key":"t"}}),
                json!({"command":"db.insert","params":{"collection":"docs","data":{}}}),
            ] {
                let resp = handle_request(
                    &pool,
                    &HadesConfig::with_database(name),
                    ConnectionPolicy::local_admin(),
                    &serde_json::to_vec(&command).unwrap(),
                    Duration::from_secs(5),
                )
                .await;
                assert_eq!(
                    resp.error_code.as_deref(),
                    Some("QUERY_FAILED"),
                    "{name:?} {command}: {resp:?}"
                );
                assert!(
                    resp.error
                        .as_deref()
                        .is_some_and(|text| text.contains("the configured database name ")),
                    "{name:?} {command}: {resp:?}"
                );
            }
        }
    }

    /// s37, through the real request path: a bad key or collection is answered
    /// `INVALID_PARAMS` before anything is sent. The sockets do not exist, so a
    /// request that was sent answers `DATABASE_UNAVAILABLE` instead.
    #[tokio::test]
    async fn a_bad_path_segment_is_invalid_params_and_is_never_sent() {
        let dir = tempfile::tempdir().unwrap();
        let config = crate::db::segment::harness::unreachable_config(&dir);
        let traversal = "../../../_system/_api/user";
        for bad in [traversal, "..", "a?returnOld=true", "a b", "a\nb"] {
            for command in [
                json!({"command":"task.show","params":{"key":bad}}),
                json!({"command":"task.update","params":{"key":bad,"title":"t"}}),
                json!({"command":"task.close","params":{"key":bad}}),
                json!({"command":"task.start","params":{"key":bad}}),
                json!({"command":"task.review","params":{"key":bad}}),
                json!({"command":"task.approve","params":{"key":bad}}),
                json!({"command":"task.unblock","params":{"key":bad}}),
                json!({"command":"task.handoff","params":{"key":bad,"message":"m"}}),
                json!({"command":"task.dep","params":{"key":bad}}),
                json!({"command":"task.block","params":{"key":"t","message":"m","blocker":bad}}),
                json!({"command":"db.update","params":{"collection":"c","key":bad,"data":{}}}),
            ] {
                assert_segment_refused(&config, command).await;
            }
        }
        for bad in [traversal, "..", "a\nb"] {
            for command in [
                json!({"command":"db.count","params":{"collection":bad}}),
                json!({"command":"orient","params":{"collection":bad}}),
                json!({"command":"db.insert","params":{"collection":bad,"data":{}}}),
            ] {
                assert_segment_refused(&config, command).await;
            }
        }
        for command in [
            json!({"command":"db.check","params":{"document_id":"c/.."}}),
            json!({"command":"db.check","params":{"document_id":"c/a\nb"}}),
            json!({"command":"link_code_smell","params":{"source_id":"../k","smell_id":"CS-01","enforcement":"static"}}),
        ] {
            assert_segment_refused(&config, command).await;
        }
        // Control: legal values are sent.
        for command in [
            json!({"command":"task.show","params":{"key":"task_1:a"}}),
            json!({"command":"db.count","params":{"collection":"abc? <> 123!"}}),
        ] {
            let resp = code_for(&config, command).await;
            assert_eq!(
                resp.error_code.as_deref(),
                Some("DATABASE_UNAVAILABLE"),
                "{resp:?}"
            );
        }
    }

    async fn assert_segment_refused(config: &HadesConfig, command: Value) {
        let shown = command.to_string();
        let resp = code_for(config, command).await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("INVALID_PARAMS"),
            "{shown}: {resp:?}"
        );
        let message = resp.error.unwrap();
        assert!(
            message.contains("was refused because"),
            "{shown}: {message}"
        );
        assert!(!message.chars().any(char::is_control), "{message:?}");
    }

    /// Ruling S19, request path: with fallback on, create_database answers
    /// exactly what main answered, `HandlerError::ServiceError` rendered as
    /// `service error: failed to create database '<name>': <e>`, with nothing
    /// appended from a source chain.
    #[tokio::test]
    async fn fallback_on_create_database_request_failure_keeps_service_error() {
        let dir = tempfile::tempdir().unwrap();
        let (config, _ro, _rw) = fallback_on_refusing(dir.path());
        let mut system = config.clone();
        system.database.name = Some("_system".into());
        let inner = crate::db::ArangoClient::from_config(&system, false)
            .unwrap()
            .post("database", &json!({ "name": "s12b_check_x" }))
            .await
            .unwrap_err();
        assert!(
            matches!(inner, crate::db::ArangoError::Transport(_)),
            "{inner:?}"
        );

        let resp = code_for(
            &config,
            json!({"command":"db.create_database","params":{"name":"s12b_check_x"}}),
        )
        .await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("SERVICE_ERROR"),
            "{resp:?}"
        );
        assert_eq!(
            resp.error.as_deref(),
            Some(
                format!("service error: failed to create database 's12b_check_x': {inner}")
                    .as_str()
            )
        );
    }

    /// Connect path. `from_config` cannot fail here with fallback on: the
    /// handler sets the database to `_system`, so the only fallible steps
    /// (database name, URL) succeed, and the sockets are not probed. It can
    /// fail pinned, with `ArangoError::Config` (a missing socket setting),
    /// which is not a proxy code, so the answer is main's ServiceError text,
    /// `service error: ArangoDB connect failed: <e>` (ruling S19).
    #[tokio::test]
    async fn create_database_connect_failure_is_service_error_with_old_text() {
        let dir = tempfile::tempdir().unwrap();
        let (valid, _ro, _rw) = pinned_config(dir.path());
        // The pool is built from a valid config; the handler's own config
        // (what db_create_database clones) is the broken one.
        let pool = ArangoPool::from_config(&valid).unwrap();
        let mut config = valid.clone();
        config.database.sockets.readwrite = None;
        let mut system = config.clone();
        system.database.name = Some("_system".into());
        let inner = crate::db::ArangoClient::from_config(&system, false)
            .unwrap_err()
            .to_string();
        let payload = serde_json::to_vec(
            &json!({"command":"db.create_database","params":{"name":"s12b_check_x"}}),
        )
        .unwrap();
        let resp = handle_request(
            &pool,
            &config,
            ConnectionPolicy::local_admin(),
            &payload,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(
            resp.error_code.as_deref(),
            Some("SERVICE_ERROR"),
            "{resp:?}"
        );
        assert_eq!(
            resp.error.as_deref(),
            Some(format!("service error: ArangoDB connect failed: {inner}").as_str())
        );
    }

    /// Ruling S19, pinned: the two proxy errors still win over SERVICE_ERROR
    /// for create_database, and the message names the proxy failure.
    #[tokio::test]
    async fn create_database_pinned_proxy_codes_win() {
        let dir = tempfile::tempdir().unwrap();
        let (config, _ro, rw) = pinned_config(dir.path());
        let mut system = config.clone();
        system.database.name = Some("_system".into());
        let client = crate::db::ArangoClient::from_config(&system, false).unwrap();
        let command = json!({"command":"db.create_database","params":{"name":"s12b_check_x"}});

        let inner = client
            .post("database", &json!({ "name": "s12b_check_x" }))
            .await
            .unwrap_err();
        assert!(
            matches!(inner, crate::db::ArangoError::EndpointUnavailable { .. }),
            "{inner:?}"
        );
        let missing = code_for(&config, command.clone()).await;
        assert_eq!(
            missing.error_code.as_deref(),
            Some("DATABASE_UNAVAILABLE"),
            "{missing:?}"
        );
        assert_eq!(
            missing.error.as_deref(),
            Some(format!("failed to create database 's12b_check_x': {inner}").as_str())
        );

        let server = serve_refusals(&rw);
        let refused = code_for(&config, command).await;
        server.abort();
        assert_eq!(
            refused.error_code.as_deref(),
            Some("PROXY_REFUSED"),
            "{refused:?}"
        );
        let text = refused.error.unwrap_or_default();
        assert!(
            text.starts_with("failed to create database 's12b_check_x': ")
                && !text.starts_with("service error: "),
            "{text}"
        );
    }

    #[test]
    fn stderr_error_code_line_is_parsed() {
        assert_eq!(
            error_code_from_stderr("noise\nerror_code: PROXY_REFUSED\nthe proxy refused"),
            Some("PROXY_REFUSED")
        );
        assert_eq!(error_code_from_stderr("error_code: SOMETHING_ELSE\n"), None);
        assert_eq!(error_code_from_stderr("no code here"), None);
    }
}

#[cfg(test)]
mod db_figure_tests {
    //! `db.figure` reads a file off the server, so which folders it may read
    //! is authority, and authority comes from the transport (s15/g6 design 8).
    use super::*;
    use crate::cursor_mock;
    use crate::figures::AttachScope;
    use crate::home::files::FileLimits;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    fn figure_request() -> Value {
        json!({"command":"db.figure","params":{"figure_key":"lake_fig_0"}})
    }

    #[test]
    fn db_figure_is_agent_tier() {
        let parsed = parse_request(&serde_json::to_vec(&figure_request()).unwrap()).unwrap();
        assert!(matches!(parsed.command, DaemonCommand::DbFigure(_)));
        assert_eq!(parsed.command.access_tier(), AccessTier::Agent);
    }

    #[test]
    fn attach_scope_follows_the_transport() {
        // A local operator with no roots named is not narrowed: the CLI on the
        // same host could read the file anyway.
        assert_eq!(
            ConnectionPolicy::local_admin().attach_scope(),
            AttachScope::Unrestricted
        );
        // A network endpoint with no roots reads nothing.
        assert_eq!(
            ConnectionPolicy::agent_only().attach_scope(),
            AttachScope::Roots(Vec::new())
        );
        let mut named = ConnectionPolicy::agent_only();
        named.attach_roots = vec![PathBuf::from("/srv/hades-ingest")];
        assert_eq!(
            named.attach_scope(),
            AttachScope::Roots(vec![PathBuf::from("/srv/hades-ingest")])
        );
        let mut local = ConnectionPolicy::local_admin();
        local.attach_roots = vec![PathBuf::from("/srv/a")];
        assert_eq!(
            local.attach_scope(),
            AttachScope::Roots(vec![PathBuf::from("/srv/a")])
        );
    }

    /// The row the handler's one query returns for `lake_fig_0`.
    fn row(source_path: &Path, sha: &str, kind: &str) -> cursor_mock::Reply {
        cursor_mock::Reply::page(json!({"result":[{
            "figure_key": "lake_fig_0",
            "parent_key": "lake",
            "kind": kind,
            "image_sha256": sha,
            "source_path": source_path.display().to_string(),
            "source_rel": "corpus/lake.png",
        }],"hasMore":false}))
    }

    async fn call(
        policy: ConnectionPolicy,
        reply: cursor_mock::Reply,
        request: Value,
    ) -> DaemonResponse {
        let mut config = HadesConfig::default();
        config.database.name = Some("fixture".to_string());
        let mock = cursor_mock::Mock::new(vec![reply]).await;
        handle_request(
            &mock.pool,
            &config,
            policy,
            &serde_json::to_vec(&request).unwrap(),
            Duration::from_secs(10),
        )
        .await
    }

    fn lake(dir: &Path) -> (PathBuf, String) {
        let img = image::RgbImage::from_pixel(30, 20, image::Rgb([20, 90, 200]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let bytes = bytes.into_inner();
        let path = dir.join("lake.png");
        std::fs::write(&path, &bytes).unwrap();
        (path, crate::db::keys::hex_digest(&Sha256::digest(&bytes)))
    }

    #[tokio::test]
    async fn db_figure_scope_comes_from_the_policy_not_the_request() {
        let tmp = tempfile::tempdir().unwrap();
        let (path, sha) = lake(tmp.path());

        // A request cannot name its own scope: the field is not on the wire.
        let mut smuggled = figure_request();
        smuggled["params"]["scope"] = json!({"Unrestricted": null});
        let refused = parse_request(&serde_json::to_vec(&smuggled).unwrap()).unwrap_err();
        assert_eq!(refused.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
        smuggled["params"]["scope"] = json!("Unrestricted");
        assert!(parse_request(&serde_json::to_vec(&smuggled).unwrap()).is_err());

        // A network endpoint with no attach root refuses a file it could read.
        let resp = call(
            ConnectionPolicy::agent_only(),
            row(&path, &sha, "file"),
            figure_request(),
        )
        .await;
        assert!(!resp.success, "{resp:?}");
        assert_eq!(resp.error_code.as_deref(), Some("FIGURE_REFUSED"));
        let message = resp.error.unwrap();
        assert!(message.starts_with("outside_attach_root: "), "{message}");
        assert!(message.contains("lake_fig_0"), "{message}");
        assert!(message.contains("corpus/lake.png"), "{message}");
        let absolute = path.display().to_string();
        assert!(
            !message.contains(&absolute),
            "a refusal must not show the absolute path: {message}"
        );

        // The same endpoint with the folder named as an attach root serves it.
        let mut policy = ConnectionPolicy::agent_only();
        policy.attach_roots = vec![tmp.path().to_path_buf()];
        let resp = call(policy, row(&path, &sha, "file"), figure_request()).await;
        assert!(resp.success, "{resp:?}");
        let data = resp.data.unwrap();
        assert_eq!(data["figure_key"], "lake_fig_0");
        assert_eq!(data["parent_key"], "lake");
        assert_eq!(data["kind"], "file");
        assert_eq!(data["source_rel"], "corpus/lake.png");
        assert_eq!(data["mime_type"], "image/jpeg");
        assert_eq!(data["width"], 30);
        assert_eq!(data["height"], 20);
        assert!(data["data_base64"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(data.get("source_path").is_none(), "{data}");
        assert!(!data.to_string().contains(&absolute), "{data}");
    }

    #[test]
    fn the_transport_scope_overwrites_whatever_the_command_held() {
        let mut cmd = DaemonCommand::DbFigure(dispatch::DbFigureParams {
            figure_key: "k".into(),
            scope: AttachScope::Unrestricted,
            files: None,
        });
        apply_transport_authority(&mut cmd, &ConnectionPolicy::agent_only());
        let DaemonCommand::DbFigure(params) = cmd else {
            unreachable!()
        };
        assert_eq!(params.scope, AttachScope::Roots(Vec::new()));
    }

    #[tokio::test]
    async fn every_refusal_reason_comes_back_under_one_code() {
        let tmp = tempfile::tempdir().unwrap();
        let (path, sha) = lake(tmp.path());
        let mut policy = ConnectionPolicy::agent_only();
        policy.attach_roots = vec![tmp.path().to_path_buf()];
        let cases = [
            (row(&path, &"0".repeat(64), "file"), "changed: "),
            (row(&tmp.path().join("gone.png"), &sha, "file"), "missing: "),
            (row(&path, &sha, "figure"), "unavailable: "),
        ];
        for (reply, prefix) in cases {
            let resp = call(policy.clone(), reply, figure_request()).await;
            assert_eq!(
                resp.error_code.as_deref(),
                Some("FIGURE_REFUSED"),
                "{resp:?}"
            );
            let message = resp.error.unwrap();
            assert!(message.starts_with(prefix), "{message}");
            assert!(
                !message.contains(&tmp.path().display().to_string()),
                "{message}"
            );
        }
    }

    /// A user sees the pictures of its own folder and of the shared ones. No
    /// link, in a shared folder or in its own, shows it another user's
    /// (g13 step 2).
    #[tokio::test]
    async fn a_picture_comes_from_the_own_folder_or_a_shared_one() {
        let tmp = tempfile::tempdir().unwrap();
        let files = tmp.path().join("files");
        let shared = tmp.path().join("shared");
        let limits = FileLimits {
            max_file: 1,
            max_user: 1,
            reserve: 0,
        };
        let user = |database| UserFiles::for_database(&files, database, limits).unwrap();
        let (own_home, other_home) = (user("alpha_kb").home(), user("beta_kb").home());
        for folder in [&other_home, &shared] {
            std::fs::create_dir_all(folder).unwrap();
        }
        let mut policy = ConnectionPolicy::agent_only();
        policy.attach_roots = vec![shared.clone(), own_home.clone()];
        policy.user_files = Some(user("alpha_kb"));
        policy.closed_dir = Some(files.clone());

        let get = async |policy: &ConnectionPolicy, path: &Path, sha: &str| {
            let resp = call(policy.clone(), row(path, sha, "file"), figure_request()).await;
            let said = resp.error.unwrap_or_default();
            assert!(!said.contains(&files.display().to_string()), "{said}");
            said.split(':').next().unwrap().to_string()
        };

        // The own folder is not there yet, and a shared picture is served.
        let (path, sha) = lake(&shared);
        assert_eq!(get(&policy, &path, &sha).await, "");
        std::fs::create_dir_all(&own_home).unwrap();
        let (path, sha) = lake(&own_home);
        assert_eq!(get(&policy, &path, &sha).await, "");

        // The other user's picture, by its path and through a shared link.
        let (path, sha) = lake(&other_home);
        assert_eq!(get(&policy, &path, &sha).await, "outside_attach_root");
        let link = shared.join("link");
        std::os::unix::fs::symlink(&files, &link).unwrap();
        let linked = link.join("beta_kb/home/lake.png");
        assert_eq!(get(&policy, &linked, &sha).await, "outside_attach_root");
        // The same when the shared folder itself is turned into such a link.
        policy.attach_roots[0] = link;
        assert_eq!(get(&policy, &path, &sha).await, "outside_attach_root");
        // A client without a folder reaches neither one there.
        let mut plain = policy.clone();
        plain.user_files = None;
        assert_eq!(get(&plain, &path, &sha).await, "outside_attach_root");
        let own_picture = own_home.join("lake.png");
        assert_eq!(get(&plain, &own_picture, &sha).await, "outside_attach_root");

        // The own folder turned into a link to the other one shows nothing.
        std::fs::remove_dir_all(&own_home).unwrap();
        std::os::unix::fs::symlink(&other_home, &own_home).unwrap();
        assert_eq!(get(&policy, &path, &sha).await, "outside_attach_root");
        assert_eq!(
            get(&policy, &own_picture, &sha).await,
            "outside_attach_root"
        );

        // Where the user files are cannot be told, so nothing is read.
        policy.attach_roots[0] = shared.clone();
        policy.closed_dir = Some(tmp.path().join("gone"));
        let shared_picture = shared.join("lake.png");
        assert_eq!(
            get(&policy, &shared_picture, &sha).await,
            "outside_attach_root"
        );
    }

    #[tokio::test]
    async fn an_unknown_figure_is_not_found() {
        let resp = call(
            ConnectionPolicy::agent_only(),
            cursor_mock::Reply::page(json!({"result":[],"hasMore":false})),
            figure_request(),
        )
        .await;
        assert_eq!(resp.error_code.as_deref(), Some("NOT_FOUND"), "{resp:?}");
    }
}

#[cfg(test)]
pub(crate) mod workspace_gate_tests {
    //! Who may write a workspace, who may decide, and as whom each is recorded
    //! (g8). Until agents hold database accounts of their own, HADES's own checks
    //! are all that keep an agent's credential from a decision, so every
    //! refusal here is asserted word for word and happens before the database
    //! is touched.
    use super::*;
    use crate::cursor_mock;
    use crate::workspace;
    use serde_json::json;

    /// A user's own entry of the clients file, at tier `read` on an endpoint
    /// with no figure folder: field for field what `policy_for` in
    /// `mcp_clients.rs` returns for it, but for the names.
    pub(crate) fn person() -> ConnectionPolicy {
        let mut policy = ConnectionPolicy::agent_only();
        policy.caller = Some("laptop".into());
        policy.role = CallerRole::Person;
        policy.acts_for = Some("laptop".into());
        policy.workspace = WorkspaceGrant::Decide;
        policy.database_scope = DatabaseScope::Own(Some("fixture".into()));
        policy
    }

    /// That user's agent, on the same endpoint. On a provisioning endpoint
    /// without guided reading it differs only in its attach roots, which are
    /// the endpoint's.
    pub(crate) fn agent() -> ConnectionPolicy {
        let mut policy = person();
        policy.caller = Some("reader".into());
        policy.role = CallerRole::Agent;
        policy.workspace = WorkspaceGrant::Write;
        policy
    }

    pub(crate) fn create() -> Value {
        json!({"command": "workspace.write",
            "params": {"request_id": "r1", "operation": {"op": "create", "name": "n"}}})
    }

    pub(crate) fn delete() -> Value {
        json!({"command": "workspace.decide", "params": {"request_id": "r2",
            "operation": {"op": "delete", "workspace": "00000000000000aa"}}})
    }

    /// The answer, and the first request that reached the database, if any.
    ///
    /// The mock answers that request with a failure. It must have an answer:
    /// with none it panics before it reports the event, and "nothing reached
    /// the database" would hold whatever happened.
    ///
    /// The config names the caller's own database while the pool stays on
    /// `fixture`, so a gate that read the config and not the pool would let a
    /// stray call through, and a test would see it.
    async fn send(policy: ConnectionPolicy, request: Value) -> (DaemonResponse, Option<String>) {
        let configured = match &policy.database_scope {
            DatabaseScope::Own(Some(own)) => own.clone(),
            _ => "fixture".into(),
        };
        let mut mock = cursor_mock::Mock::new(vec![cursor_mock::Reply {
            status: 500,
            body: json!({"error": true, "code": 500, "errorNum": 4, "errorMessage": "injected"}),
            gate: None,
        }])
        .await;
        let response = handle_request(
            &mock.pool,
            &HadesConfig::with_database(&configured),
            policy,
            &serde_json::to_vec(&request).unwrap(),
            Duration::from_secs(5),
        )
        .await;
        let reached = mock.events.try_recv().ok().map(|(line, _)| line);
        (response, reached)
    }

    /// The text of a refusal that touched no database.
    pub(crate) async fn refused(policy: ConnectionPolicy, request: Value) -> String {
        let (response, reached) = send(policy, request).await;
        assert!(!response.success, "{response:?}");
        assert_eq!(
            response.error_code.as_deref(),
            Some("ACCESS_DENIED"),
            "{response:?}"
        );
        assert_eq!(reached, None, "a refused call reached the database");
        response.error.unwrap_or_default()
    }

    /// The error code, and the first request that reached the database. "Not
    /// ACCESS_DENIED" alone also holds for a frame that never parsed.
    pub(crate) async fn code(policy: ConnectionPolicy, request: Value) -> (String, Option<String>) {
        let (response, reached) = send(policy, request).await;
        (response.error_code.unwrap_or_default(), reached)
    }

    /// What `code` returns for a call that passed every gate and whose handler
    /// then met the mock's failure on `first`.
    pub(crate) fn passed(first: &str) -> (String, Option<String>) {
        ("QUERY_FAILED".into(), Some(first.into()))
    }

    /// The first request each handler makes.
    pub(crate) const CREATE_BEGINS: &str = "GET collection/hades_ws_workspaces/properties";
    pub(crate) const DELETE_BEGINS: &str = "POST transaction/begin";

    #[tokio::test]
    async fn an_agent_writes_a_workspace_and_decides_nothing() {
        // Review Focus 4.
        assert_eq!(
            refused(agent(), delete()).await,
            "workspace delete is held for the credential that owns database 'fixture'. \
             This credential is an agent of 'laptop'."
        );
        assert_eq!(code(agent(), create()).await, passed(CREATE_BEGINS));
        assert_eq!(code(person(), create()).await, passed(CREATE_BEGINS));
        assert_eq!(code(person(), delete()).await, passed(DELETE_BEGINS));
    }

    fn decide(operation: Value) -> Value {
        json!({"command": "workspace.decide",
            "params": {"request_id": "r3", "operation": operation}})
    }

    fn commit() -> Value {
        decide(json!({"op": "commit", "proposal": "00000000000000aa-p1", "revision": 1}))
    }

    /// The call passed every gate, and its handler asked the database.
    async fn reaches_the_database(policy: ConnectionPolicy, request: Value) {
        let (code, reached) = code(policy, request).await;
        assert_eq!(code, "QUERY_FAILED");
        assert!(reached.is_some());
    }

    /// `delete`, the fourth decision, is in the test above.
    #[tokio::test]
    async fn an_agents_decision_never_reaches_the_database() {
        for (op, extra) in [
            ("commit", json!({})),
            ("decline", json!({"reason": "no"})),
            ("retract", json!({})),
        ] {
            let mut operation = json!({"op": op, "proposal": "00000000000000aa-p1", "revision": 1});
            operation
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let request = decide(operation);
            assert_eq!(
                refused(agent(), request.clone()).await,
                format!(
                    "workspace {op} is held for the credential that owns database 'fixture'. \
                     This credential is an agent of 'laptop'."
                )
            );
            reaches_the_database(person(), request).await;
        }
    }

    #[tokio::test]
    async fn a_client_without_an_account_proposes_nothing() {
        let propose = json!({"command": "workspace.write", "params": {"request_id": "r3",
            "operation": {"op": "propose", "workspace": "00000000000000aa",
                "draft": {"kind": "node", "label": "Claim"}}}});
        for (request, holder) in [(propose, agent()), (commit(), person())] {
            assert_eq!(
                refused(ConnectionPolicy::agent_only(), request.clone()).await,
                "workspace writes are held for a credential with its own database account. \
                 This credential has none."
            );
            reaches_the_database(holder, request).await;
        }
    }

    /// A clients file entry at tier `provision` with neither `arango_user` nor
    /// `agent_of`, as the MCP endpoint builds it: a prefix that matches the
    /// mock's database, a root that is also the attach root, and the names that
    /// account clients own. `permits_database` holds for it on `fixture`, so a
    /// tier arm that asked that helper would let it through.
    fn provisioner() -> ConnectionPolicy {
        let mut policy = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits {
            database_prefixes: vec!["fix".into()],
            ingest_roots: vec![std::env::temp_dir()],
        });
        policy.attach_roots = policy.provisioning.ingest_roots.clone();
        policy.reserved_databases = vec!["laptop_kb".into()];
        policy.caller = Some("desk".into());
        policy
    }

    /// The same client holding the mock's database as its own, with the role of
    /// a client that has no account. It models no real client: an entry with an
    /// account is a person, [`person_provisioner`]. It stays as a guard, so that
    /// a scope and provisioning together never stand in for the grant.
    fn account_provisioner() -> ConnectionPolicy {
        let mut policy = provisioner();
        policy.reserved_databases = Vec::new();
        policy.database_scope = DatabaseScope::Own(Some("fixture".into()));
        policy
    }

    /// The real provisioning client with an account: a user's own entry at tier
    /// `provision`, which owns the mock's database. The reserved names are for
    /// clients without an account.
    fn person_provisioner() -> ConnectionPolicy {
        let mut policy = account_provisioner();
        policy.caller = Some("laptop".into());
        policy.role = CallerRole::Person;
        policy.acts_for = Some("laptop".into());
        policy.workspace = WorkspaceGrant::Decide;
        policy
    }

    #[tokio::test]
    async fn a_person_holds_both_tiers_on_every_endpoint() {
        for policy in [
            person_provisioner(),
            guided(person_provisioner()),
            guided(person()),
        ] {
            assert_eq!(code(policy.clone(), create()).await, passed(CREATE_BEGINS));
            assert_eq!(code(policy, delete()).await, passed(DELETE_BEGINS));
        }
    }

    /// `client` on a guided reading endpoint, which provisions with a prefix
    /// and no ingest root. The attach roots default to the ingest roots, so
    /// they are empty too.
    fn guided(mut client: ConnectionPolicy) -> ConnectionPolicy {
        client.guided_reading = true;
        client.provisioning.ingest_roots = Vec::new();
        client.attach_roots = Vec::new();
        client
    }

    /// Read tier clients, each on a plain and on a guided endpoint. The first
    /// has no account and is as the MCP endpoint builds it. The second holds a
    /// database with the role of a client that has none. It models no real
    /// client, which would be [`person`], and stays as a guard.
    fn readers() -> [ConnectionPolicy; 4] {
        let mut shared = ConnectionPolicy::agent_only();
        shared.caller = Some("desk".into());
        shared.reserved_databases = vec!["laptop_kb".into()];
        let mut account = ConnectionPolicy::agent_only();
        account.caller = Some("laptop".into());
        account.database_scope = DatabaseScope::Own(Some("fixture".into()));
        [
            shared.clone(),
            guided(shared),
            account.clone(),
            guided(account),
        ]
    }

    #[tokio::test]
    async fn a_client_without_an_account_writes_no_workspace() {
        // Review Focus 5.
        for policy in [
            ConnectionPolicy::agent_only(),
            // Provisioning is a grant of its own and opens neither tier.
            ConnectionPolicy::agent_with_provisioning(ProvisioningLimits::default()),
            provisioner(),
        ] {
            for request in [create(), delete()] {
                assert_eq!(
                    refused(policy.clone(), request).await,
                    "workspace writes are held for a credential with its own database account. \
                     This credential has none."
                );
            }
        }
    }

    /// `base`, and `base` with one field changed at a time. None of these fields
    /// may stand in for the grant, the session or the scope.
    ///
    /// It covers every field but the three that the gates do read: `workspace`,
    /// `max_tier` and `database_scope` stay as `base` has them, and the calling
    /// test varies them. It never changes two fields together, so a client that
    /// really holds several, as a provisioning one does, is a case of its own.
    pub(crate) fn with_each_other_field(base: ConnectionPolicy) -> Vec<ConnectionPolicy> {
        let changes: [fn(&mut ConnectionPolicy); 17] = [
            |_| {},
            |p| p.allow_provisioning = true,
            |p| p.provisioning.database_prefixes = vec!["fix".into()],
            |p| p.provisioning.ingest_roots = vec![std::env::temp_dir()],
            |p| p.guided_reading = true,
            |p| p.attach_roots = vec![std::env::temp_dir()],
            |p| p.reserved_databases = vec!["other".into()],
            |p| p.closed_dir = Some(std::env::temp_dir()),
            |p| p.user_files = Some(kept_files()),
            |p| p.caller = Some("desk".into()),
            |p| p.caller = None,
            |p| p.acts_for = Some("desk".into()),
            |p| p.acts_for = None,
            |p| p.role = CallerRole::Person,
            |p| p.role = CallerRole::Agent,
            |p| p.role = CallerRole::Operator,
            |p| p.role = CallerRole::Shared,
        ];
        changes
            .into_iter()
            .map(|change| {
                let mut policy = base.clone();
                change(&mut policy);
                policy
            })
            .collect()
    }

    #[tokio::test]
    async fn only_the_grant_opens_a_workspace_tier() {
        for (grant, request) in [
            (WorkspaceGrant::Read, create()),
            (WorkspaceGrant::Read, delete()),
            (WorkspaceGrant::Write, delete()),
        ] {
            let mut base = ConnectionPolicy::agent_only();
            base.workspace = grant;
            let mut policies = with_each_other_field(base.clone());
            let mut owner = base.clone();
            owner.database_scope = DatabaseScope::Own(Some("fixture".into()));
            policies.push(owner);
            for mut client in [
                provisioner(),
                account_provisioner(),
                person_provisioner(),
                guided(provisioner()),
                guided(account_provisioner()),
                guided(person_provisioner()),
            ] {
                assert!(client.permits_database("fixture"));
                client.workspace = grant;
                policies.push(client);
            }
            for mut client in readers() {
                client.workspace = grant;
                policies.push(client);
            }
            // An admin session is not a grant either.
            base.max_tier = SessionKind::Admin;
            policies.push(base);
            for policy in policies {
                refused(policy, request.clone()).await;
            }
        }
    }

    #[tokio::test]
    async fn no_other_field_makes_up_for_a_restricted_session() {
        for policy in with_each_other_field(ConnectionPolicy::local_admin()) {
            for mut request in [create(), delete()] {
                request["session"] = json!("agent");
                refused(policy.clone(), request).await;
            }
        }

        // Holding exactly the grant the tier asks for does not help either.
        let mut writer = ConnectionPolicy::local_admin();
        writer.workspace = WorkspaceGrant::Write;
        let mut request = create();
        request["session"] = json!("agent");
        assert_eq!(
            refused(writer, request).await,
            "Agent session cannot invoke Workspace-tier command on this endpoint"
        );
    }

    #[tokio::test]
    async fn a_self_restricted_session_loses_the_workspace_tiers() {
        // Review Focus 5.
        for (mut request, tier) in [(create(), "Workspace"), (delete(), "Commit")] {
            request["session"] = json!("agent");
            assert_eq!(
                refused(ConnectionPolicy::local_admin(), request).await,
                format!("Agent session cannot invoke {tier}-tier command on this endpoint")
            );
        }
    }

    #[tokio::test]
    async fn the_operator_on_the_socket_holds_both_tiers() {
        let operator = ConnectionPolicy::local_admin;
        assert_eq!(code(operator(), create()).await, passed(CREATE_BEGINS));
        assert_eq!(code(operator(), delete()).await, passed(DELETE_BEGINS));
        assert_eq!(
            serde_json::to_value(operator().caller_stamp()).unwrap(),
            json!({"name": "local", "role": "operator", "user": null})
        );
    }

    #[tokio::test]
    async fn a_workspace_write_lands_only_in_the_callers_own_database() {
        let scoped = |own: Option<&str>| {
            let mut policy = person();
            policy.database_scope = DatabaseScope::Own(own.map(str::to_string));
            policy
        };
        let stray = |request: &Value| {
            format!(
                "{} runs only in this client's own database 'laptop_kb'; 'fixture' is not it",
                request["command"].to_string().replace('"', "'")
            )
        };
        for request in [create(), delete()] {
            assert_eq!(
                refused(scoped(Some("laptop_kb")), request.clone()).await,
                stray(&request)
            );
        }
        assert_eq!(
            refused(scoped(None), create()).await,
            "this client holds no database, so 'workspace.write' cannot run in 'fixture'"
        );

        let mut agent = agent();
        agent.database_scope = DatabaseScope::Own(Some("laptop_kb".into()));
        for request in [create(), home_list()] {
            assert_eq!(
                refused(agent.clone(), request.clone()).await,
                stray(&request)
            );
        }

        // The names are compared whole and exactly.
        for near in ["fix", "fixture2", "Fixture", ""] {
            refused(scoped(Some(near)), create()).await;
        }
        // Neither an admin ceiling nor any other field lifts the scope.
        let mut admin = ConnectionPolicy::local_admin();
        admin.database_scope = DatabaseScope::Own(Some("laptop_kb".into()));
        for base in [scoped(Some("laptop_kb")), admin] {
            for policy in with_each_other_field(base) {
                // No real agent holds the grant to decide. One that did meets
                // the write scope first, which refuses it on every database.
                for request in [create(), delete(), home_list()] {
                    let expected = if request == delete() && policy.role == CallerRole::Agent {
                        "an agent credential writes only the workspace collections of database \
                         'fixture'. 'workspace.decide' writes outside them."
                            .to_string()
                    } else {
                        stray(&request)
                    };
                    assert_eq!(refused(policy.clone(), request.clone()).await, expected);
                }
            }
        }
    }

    fn home_list() -> Value {
        json!({"command": "home.list", "params": {}})
    }

    fn home_apply() -> Value {
        json!({"command": "home.apply", "params": {"revision": 0, "ops": []}})
    }

    /// A user's folder of kept copies, which is never made (g13 step 2).
    fn kept_files() -> UserFiles {
        let limits = crate::home::files::FileLimits {
            max_file: 1,
            max_user: 1,
            reserve: 0,
        };
        let dir = std::env::temp_dir().join("hades-no-such-user-files");
        UserFiles::for_database(&dir, "fixture", limits).unwrap()
    }

    /// Every command that changes the map, or the copies of its files.
    fn home_writes() -> [Value; 7] {
        let key = "00000000000000000000000000000001";
        [
            home_apply(),
            json!({"command": "home.choose",
                "params": {"set": [{"node": "root", "rule": "include"}]}}),
            json!({"command": "home.put", "params": {"key": key, "sha256": "0".repeat(64),
                "size": 1, "mtime": "2026-12-24T10:11:12.123456789Z"}}),
            json!({"command": "home.ingest", "params": {}}),
            json!({"command": "home.ingest", "params": {"dry_run": true}}),
            json!({"command": "home.forget", "params": {}}),
            json!({"command": "home.forget", "params": {"dry_run": true}}),
        ]
    }

    /// The map is read by the user and by its agent, and written with the
    /// user's own credential (g13 design, "MCP operations").
    #[tokio::test]
    async fn an_agent_reads_the_home_map_and_only_its_user_writes_it() {
        for policy in [person(), person_provisioner(), agent(), guided(agent())] {
            assert_eq!(code(policy, home_list()).await, passed("POST cursor"));
        }
        assert_eq!(
            code(person_provisioner(), home_apply()).await,
            passed("POST transaction/begin")
        );
        for write in home_writes() {
            assert_eq!(
                refused(agent(), write).await,
                "Agent session cannot invoke Provisioning-tier command on this endpoint"
            );
        }
        // An agent on a policy that provisions, which no transport builds: the
        // scope gate refuses without the tier check.
        let mut raised = person_provisioner();
        raised.role = CallerRole::Agent;
        raised.user_files = Some(kept_files());
        for write in home_writes() {
            let name = write["command"].as_str().unwrap().to_owned();
            assert_eq!(
                refused(raised.clone(), write).await,
                format!(
                    "an agent credential writes only the workspace collections of database \
                     'fixture'. '{name}' writes outside them."
                )
            );
        }

        // Choosing and uploading are the user's too, and which files are chosen is
        // a read (g13 step 2).
        let chosen = json!({"command": "home.list", "params": {"chosen": true}});
        for policy in [person(), agent()] {
            assert_eq!(code(policy, chosen.clone()).await, passed("POST cursor"));
        }
        let mut owner = person_provisioner();
        owner.user_files = Some(kept_files());
        for write in home_writes() {
            let (code, reached) = code(owner.clone(), write).await;
            // The folder is never made, and a read or a forget may lock it before it
            // asks the database.
            let past_the_gates = match code.as_str() {
                "QUERY_FAILED" => reached.is_some(),
                code => code == "READ_REFUSED",
            };
            assert!(past_the_gates, "{code}");
        }
    }

    #[tokio::test]
    async fn workspace_read_is_agent_tier() {
        let list = json!({"command": "workspace.read", "params": {"operation": {"op": "list"}}});
        assert_eq!(
            code(ConnectionPolicy::agent_only(), list).await,
            passed("POST cursor")
        );
    }

    #[test]
    fn the_constructors_grant_what_the_table_says() {
        let provisioned = ConnectionPolicy::agent_with_provisioning(ProvisioningLimits::default());
        for (policy, role, workspace) in [
            (
                ConnectionPolicy::local_admin(),
                CallerRole::Operator,
                WorkspaceGrant::Decide,
            ),
            (
                ConnectionPolicy::agent_only(),
                CallerRole::Shared,
                WorkspaceGrant::Read,
            ),
            (provisioned, CallerRole::Shared, WorkspaceGrant::Read),
        ] {
            assert_eq!(
                (policy.role, policy.acts_for, policy.workspace),
                (role, None, workspace)
            );
        }
        assert_eq!(WorkspaceGrant::default(), WorkspaceGrant::Read);
    }

    #[test]
    fn a_request_cannot_name_its_caller() {
        // Review Focus 3.
        for mut smuggled in [create(), delete()] {
            smuggled["params"]["caller"] =
                json!({"name": "laptop", "role": "person", "user": "laptop"});
            let refused = parse_request(&serde_json::to_vec(&smuggled).unwrap()).unwrap_err();
            assert_eq!(refused.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
            assert!(refused.error.unwrap().contains("caller"));
        }
    }

    #[test]
    fn a_decision_cannot_name_its_committer() {
        let parsed = |request: &Value| parse_request(&serde_json::to_vec(request).unwrap());
        assert!(parsed(&commit()).is_ok());

        let person = json!({"name": "laptop", "role": "person", "user": "laptop"});
        let mut caller = commit();
        caller["params"]["caller"] = person.clone();
        let mut committer = commit();
        committer["params"]["operation"]["committed_by"] = person;
        for (smuggled, field) in [(caller, "caller"), (committer, "committed_by")] {
            let refused = parsed(&smuggled).unwrap_err();
            assert_eq!(refused.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
            assert!(
                refused
                    .error
                    .unwrap()
                    .contains(&format!("unknown field `{field}`"))
            );
        }
    }

    #[test]
    fn the_transport_caller_overwrites_whatever_the_command_held() {
        let reader = Some(Caller {
            name: "reader".into(),
            role: CallerRole::Agent,
            user: Some("laptop".into()),
        });

        let mut request: workspace::WriteRequest =
            serde_json::from_value(create()["params"].clone()).unwrap();
        request.caller = Some(person().caller_stamp());
        let mut cmd = DaemonCommand::WorkspaceWrite(request);
        apply_transport_authority(&mut cmd, &agent());
        let DaemonCommand::WorkspaceWrite(request) = cmd else {
            unreachable!()
        };
        assert_eq!(request.caller, reader);

        let mut request: workspace::DecideRequest =
            serde_json::from_value(delete()["params"].clone()).unwrap();
        request.caller = Some(person().caller_stamp());
        let mut cmd = DaemonCommand::WorkspaceDecide(request);
        apply_transport_authority(&mut cmd, &agent());
        let DaemonCommand::WorkspaceDecide(request) = cmd else {
            unreachable!()
        };
        assert_eq!(request.caller, reader);
    }
}

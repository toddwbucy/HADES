//! ArangoDB as `root`, behind one small trait (s35).
//!
//! [`UserBackend`] is everything `hades user` asks of ArangoDB. [`RootArango`]
//! sends it to the server. `testing::FakeArango` keeps it in memory, so the
//! order of the steps and every stop between them are tested with no server.
//! One walk of the trait runs against both, in this file's tests.
//!
//! The facts about ArangoDB's HTTP API are in [`RootArango`]'s methods and in
//! [`parse_explicit_grants`]. They come from the vendor's 3.12 documentation of
//! `/_api/user`, and `server_contract_every_backend_call` pins them.
//!
//! No message here carries a password.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use hades_core::config::{HadesConfig, Password};
use hades_core::db::segment::name_segment;
use hades_core::db::{
    ArangoClient, ArangoError, ArangoErrorKind, ArangoPool, DIRECT_SOCKET, UnavailableCause, crud,
};
use hades_core::dispatch::{DaemonCommand, DbSchemaInitParams, dispatch};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use serde_json::{Value, json};

/// Holds one document, [`MARK_KEY`], in each database `hades user` made.
pub const MARK_COLLECTION: &str = "hades_user_mark";
pub const MARK_KEY: &str = "mark";
pub const MARK_FORMAT: &str = "hades-user-database-v1";

/// ArangoDB's name for the grant on every database without its own.
const EVERY_DATABASE: &str = "*";
pub(crate) const SYSTEM: &str = "_system";

/// What an account holds on one database. `None` is a stored refusal. `Unset`
/// is no entry at all, and then `*` and `_system` decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grant {
    Rw,
    Ro,
    None,
    Unset,
}

impl fmt::Display for Grant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Rw => "rw",
            Self::Ro => "ro",
            Self::None => "none",
            Self::Unset => "unset",
        })
    }
}

/// The record inside a user database that HADES made it, and for whom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mark {
    pub setup_id: String,
    /// The user's name. `None` after the user was removed.
    pub owner: Option<String>,
    pub made_at: String,
}

/// What `hades user` asks of ArangoDB. `pub(crate)`, so the
/// `async_fn_in_trait` lint does not apply.
pub(crate) trait UserBackend {
    async fn account_exists(&self, account: &str) -> Result<bool>;
    async fn create_account(&self, account: &str, password: &Password) -> Result<()>;
    async fn set_password(&self, account: &str, password: &Password) -> Result<()>;
    /// False when the account was already gone.
    async fn delete_account(&self, account: &str) -> Result<bool>;
    async fn database_exists(&self, database: &str) -> Result<bool>;
    async fn create_database(&self, database: &str) -> Result<()>;
    /// ArangoDB's own id of the database. One that is dropped and made again
    /// under the same name gets another. An error when it does not exist.
    async fn database_id(&self, database: &str) -> Result<String>;
    async fn apply_schema(&self, database: &str, schema: &SchemaFile) -> Result<()>;
    async fn read_mark(&self, database: &str) -> Result<Option<Mark>>;
    async fn write_mark(&self, database: &str, mark: &Mark) -> Result<()>;
    /// ArangoDB takes one for a database that does not exist yet, and keeps it.
    async fn set_grant(&self, account: &str, database: &str, grant: Grant) -> Result<()>;
    /// Back to no grant of its own on `database`, which need not exist.
    async fn clear_grant(&self, account: &str, database: &str) -> Result<()>;
    /// Every grant the account holds by name, `"*"` included. Unset ones too.
    /// Databases that do not exist are left out, also when a grant is kept.
    async fn explicit_grants(&self, account: &str) -> Result<BTreeMap<String, Grant>>;
    /// Whether ArangoDB lets this login read `database`. False for a wrong
    /// password, and also for a right one without a grant there.
    async fn login_works(&self, account: &str, password: &Password, database: &str)
    -> Result<bool>;
}

/// ArangoDB on its own socket, as `root`. No `Debug`, so nothing can print it.
pub struct RootArango {
    socket: PathBuf,
    password: Password,
    system: ArangoClient,
    /// `dispatch` takes one. No connection is made from it.
    config: HadesConfig,
}

impl RootArango {
    /// Log in, and prove that `/_api/user` answers. The caller has already
    /// asked [`refuse_proxy_socket`] about `socket`.
    pub async fn connect(config: &HadesConfig, socket: &Path, password: Password) -> Result<Self> {
        let system =
            ArangoClient::with_socket(socket.to_path_buf(), SYSTEM, "root", password.expose());
        let arango = Self {
            socket: socket.to_path_buf(),
            password,
            system,
            config: config.clone(),
        };
        let shown = socket.display();
        match arango.system.get(&user_path("root")?).await {
            Err(e) if e.kind() == ArangoErrorKind::Unauthorized => Err(anyhow::Error::new(e)
                .context(format!("ArangoDB refused the root login on {shown}"))),
            result => arango
                .user_api(result)
                .with_context(|| format!("the root login on {shown} could not be checked")),
        }?;
        Ok(arango)
    }

    /// Name the likely cause of a 403 under `/_api/user`. ArangoDB does not
    /// send one to `root`, and a HADES proxy refuses that whole path.
    fn user_api(&self, result: Result<Value, ArangoError>) -> Result<Value> {
        result.map_err(|e| {
            let forbidden = e.kind() == ArangoErrorKind::Forbidden;
            let e = anyhow::Error::new(e);
            if forbidden {
                e.context(format!(
                    "{} refused a request to /_api/user, as a HADES proxy does: \
                     give ArangoDB's own socket",
                    self.socket.display()
                ))
            } else {
                e
            }
        })
    }

    /// `root` on `database`, for the calls that take a pool.
    fn pool(&self, database: &str) -> Result<ArangoPool, ArangoError> {
        let client = self.client(database, "root", &self.password)?;
        Ok(ArangoPool::new(client.clone(), client))
    }

    /// `account` on `database`.
    ///
    /// The client encodes the name itself, so it gets the name as it is. It
    /// would also refuse a bad one, but as a mistake in the configuration,
    /// which this name does not come from (s35).
    fn client(
        &self,
        database: &str,
        account: &str,
        password: &Password,
    ) -> Result<ArangoClient, ArangoError> {
        name_segment("database name", database)?;
        let socket = self.socket.clone();
        Ok(ArangoClient::with_socket(
            socket,
            database,
            account,
            password.expose(),
        ))
    }
}

/// Whether the request that failed with `e` may have reached ArangoDB.
///
/// It did not when the name was refused before there was a request, or when no
/// connection was made. Every other failure counts as sent, one that this
/// function does not know too: a caller that says "nothing was changed" must be
/// right (s35).
pub(crate) fn may_have_been_sent(e: &anyhow::Error) -> bool {
    match e.downcast_ref::<ArangoError>() {
        Some(ArangoError::InvalidSegment { .. }) => false,
        Some(ArangoError::Transport(e)) => !e.is_connect(),
        // A proxy that answered is not a missing connection.
        Some(ArangoError::EndpointUnavailable { cause, .. }) => {
            matches!(cause, UnavailableCause::Upstream(_))
        }
        _ => true,
    }
}

/// The path of an account. `root` sends these requests, so a name that would
/// change which one is sent is refused, and nothing is sent (s35, s37).
fn user_path(account: &str) -> Result<String, ArangoError> {
    Ok(format!("user/{}", name_segment("account name", account)?))
}

/// The path of the grant of `account` on `database`, checked as [`user_path`] is.
fn grant_path(account: &str, database: &str) -> Result<String, ArangoError> {
    Ok(format!(
        "{}/database/{}",
        user_path(account)?,
        name_segment("database name", database)?
    ))
}

impl UserBackend for RootArango {
    async fn account_exists(&self, account: &str) -> Result<bool> {
        need_name("account", account)?;
        // 404 for an account that does not exist.
        match self.system.get(&user_path(account)?).await {
            Err(e) if e.is_not_found() => Ok(false),
            result => self
                .user_api(result)
                .map(|_| true)
                .with_context(|| format!("ArangoDB account '{account}' could not be looked up")),
        }
    }

    async fn create_account(&self, account: &str, password: &Password) -> Result<()> {
        need_name("account", account)?;
        // 409 for a name that is taken. No grant goes with it: a new account
        // holds nothing.
        let body = json!({ "user": account, "passwd": password.expose(), "active": true });
        self.user_api(self.system.post("user", &body).await)
            .with_context(|| format!("ArangoDB account '{account}' could not be made"))?;
        Ok(())
    }

    async fn set_password(&self, account: &str, password: &Password) -> Result<()> {
        need_name("account", account)?;
        // PATCH changes what is named and keeps the grants. PUT replaces the
        // account and would reset them.
        let path = user_path(account)?;
        let body = json!({ "passwd": password.expose() });
        self.user_api(self.system.patch(&path, &body).await)
            .with_context(|| {
                format!("the password of ArangoDB account '{account}' could not be set")
            })?;
        Ok(())
    }

    async fn delete_account(&self, account: &str) -> Result<bool> {
        need_name("account", account)?;
        // 404 for an account that does not exist. Its grants go with it.
        let path = user_path(account)?;
        match self.system.delete(&path).await {
            Err(e) if e.is_not_found() => Ok(false),
            result => self
                .user_api(result)
                .map(|_| true)
                .with_context(|| format!("ArangoDB account '{account}' could not be deleted")),
        }
    }

    async fn database_exists(&self, database: &str) -> Result<bool> {
        need_name("database", database)?;
        // `result` is an array of names. The list stays here: nothing in this
        // command may go over every database of the server (s35).
        let listing = self
            .system
            .get("database")
            .await
            .context("ArangoDB's databases could not be listed")?;
        let names = listing["result"]
            .as_array()
            .and_then(|names| names.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
            .ok_or_else(|| anyhow!("ArangoDB's list of databases has no array of names"))?;
        Ok(names.contains(&database))
    }

    async fn create_database(&self, database: &str) -> Result<()> {
        need_name("database", database)?;
        // 409 for a name that is taken. Never a `users` field: it would make
        // accounts and grants that no step of the setup knows of.
        self.system
            .post("database", &json!({ "name": database }))
            .await
            .with_context(|| format!("database '{database}' could not be made"))?;
        Ok(())
    }

    async fn database_id(&self, database: &str) -> Result<String> {
        need_name("database", database)?;
        let client = self.client(database, "root", &self.password)?;
        client
            .get("database/current")
            .await
            .map_err(anyhow::Error::new)
            .and_then(|current| parse_database_id(&current))
            .with_context(|| format!("the id of database '{database}' could not be read"))
    }

    async fn apply_schema(&self, database: &str, schema: &SchemaFile) -> Result<()> {
        need_name("database", database)?;
        let failed = || format!("the schema of database '{database}' could not be applied");
        let pool = self.pool(database)?;
        // `db schema init` refuses a schema that holds documents, and a second
        // run finds the first one's.
        let seeded = match crud::count_collection(&pool, "hades_schema").await {
            Ok(count) => count > 0,
            Err(e) if e.is_not_found() => false,
            Err(e) => return Err(e).with_context(failed),
        };
        if !seeded {
            let seed = DaemonCommand::DbSchemaInit(DbSchemaInitParams {
                seed: "empty".into(),
                force: false,
            });
            // On the heap: every caller up to the command holds this value otherwise, and
            // the tests of a debug build then run out of stack.
            Box::pin(dispatch(&pool, &self.config, seed))
                .await
                .with_context(failed)?;
        }
        // `force` skips the in-use guard, which would refuse a second run over
        // the documents the first one seeded. It removes nothing.
        let options = ApplyOptions {
            dry_run: false,
            force: true,
        };
        schema_apply::apply(&pool, schema, options)
            .await
            .with_context(failed)?;
        Ok(())
    }

    async fn read_mark(&self, database: &str) -> Result<Option<Mark>> {
        need_name("database", database)?;
        // Any 404 is "no mark": the document (1202), the collection (1203) or
        // the database is missing.
        match crud::get_document(&self.pool(database)?, MARK_COLLECTION, MARK_KEY).await {
            Ok(document) => read_mark_document(database, &document).map(Some),
            Err(e) if e.is_not_found() => Ok(None),
            Err(e) => {
                Err(e).with_context(|| format!("the mark in database '{database}' cannot be read"))
            }
        }
    }

    async fn write_mark(&self, database: &str, mark: &Mark) -> Result<()> {
        need_name("database", database)?;
        let failed = || format!("the mark in database '{database}' could not be written");
        let pool = self.pool(database)?;
        match crud::create_collection(&pool, MARK_COLLECTION, None).await {
            // 409: a transfer, or a run that stopped before the document.
            Err(e) if e.kind() != ArangoErrorKind::Conflict => {
                return Err(e).with_context(failed);
            }
            _ => {}
        }
        let stored = crud::upsert_documents(&pool, MARK_COLLECTION, &[mark_document(mark)])
            .await
            .with_context(failed)?;
        // The import answers with success also when it refused the document.
        if stored.errors > 0 || stored.created + stored.updated != 1 {
            return Err(MarkNotStored).with_context(failed);
        }
        Ok(())
    }

    async fn set_grant(&self, account: &str, database: &str, grant: Grant) -> Result<()> {
        need_name("account", account)?;
        need_name("database", database)?;
        refuse_unset(account, database, grant)?;
        let path = grant_path(account, database)?;
        let body = json!({ "grant": grant.to_string() });
        self.user_api(self.system.put(&path, &body).await)
            .with_context(|| {
                format!("'{account}' could not be given {grant} on database '{database}'")
            })?;
        Ok(())
    }

    async fn clear_grant(&self, account: &str, database: &str) -> Result<()> {
        need_name("account", account)?;
        need_name("database", database)?;
        let path = grant_path(account, database)?;
        self.user_api(self.system.delete(&path).await)
            .with_context(|| {
                format!("the grant of '{account}' on database '{database}' could not be cleared")
            })?;
        Ok(())
    }

    async fn explicit_grants(&self, account: &str) -> Result<BTreeMap<String, Grant>> {
        need_name("account", account)?;
        // Without `full=true` the listing holds the effective access, where an
        // explicit `none` and no entry look the same.
        let path = format!("{}/database?full=true", user_path(account)?);
        self.user_api(self.system.get(&path).await)
            .and_then(|listing| parse_explicit_grants(&listing))
            .with_context(|| {
                format!("the grants of ArangoDB account '{account}' could not be read")
            })
    }

    async fn login_works(
        &self,
        account: &str,
        password: &Password,
        database: &str,
    ) -> Result<bool> {
        need_name("account", account)?;
        need_name("database", database)?;
        let client = self.client(database, account, password)?;
        match client.get("collection").await {
            Ok(_) => Ok(true),
            // ArangoDB answers a missing grant with either one.
            Err(e)
                if matches!(
                    e.kind(),
                    ArangoErrorKind::Unauthorized | ArangoErrorKind::Forbidden
                ) =>
            {
                Ok(false)
            }
            Err(e) => Err(e).with_context(|| {
                format!("the login of '{account}' to database '{database}' could not be tried")
            }),
        }
    }
}

/// Both backends call this before anything else. An empty name changes the
/// request: `user/` lists every account, so an account named `""` would exist.
/// `--service-account` and a hand-edited clients file can hold one (s35).
fn need_name(what: &str, name: &str) -> Result<()> {
    ensure!(!name.is_empty(), "the {what} name is empty");
    Ok(())
}

/// Whether ArangoDB answered `error` because the name is taken. Then the request
/// made nothing, which no other failed answer to a create request says (s35).
pub(crate) fn name_is_taken(error: &anyhow::Error) -> bool {
    error
        .chain()
        .filter_map(|cause| cause.downcast_ref::<ArangoError>())
        .any(|e| e.kind() == ArangoErrorKind::Conflict)
}

/// Both backends hold to this, so it is written once.
fn refuse_unset(account: &str, database: &str, grant: Grant) -> Result<()> {
    ensure!(
        grant != Grant::Unset,
        "refusing to clear the grant of '{account}' on '{database}': \
         without one, the account's default access decides"
    );
    Ok(())
}

fn mark_document(mark: &Mark) -> Value {
    json!({
        "_key": MARK_KEY,
        "format": MARK_FORMAT,
        "made_by": "hades user add",
        "setup_id": mark.setup_id,
        "owner": mark.owner,
        "made_at": mark.made_at,
    })
}

/// The mark document is there and is not one that HADES writes. Asking again
/// gives the same answer, which is not so for any other failed read (s35).
#[derive(Debug)]
struct InvalidMark;

impl fmt::Display for InvalidMark {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the mark is not valid")
    }
}

/// Whether `error` is [`UserBackend::read_mark`]'s for a mark that is there and
/// not valid.
pub(crate) fn mark_is_invalid(error: &anyhow::Error) -> bool {
    error.downcast_ref::<InvalidMark>().is_some()
}

/// ArangoDB answered the import of the mark, and did not store it. A strict
/// schema rule on the collection does that, which an account with `rw` on the
/// database can set (s35).
#[derive(Debug)]
struct MarkNotStored;

impl fmt::Display for MarkNotStored {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ArangoDB did not store the document")
    }
}

impl std::error::Error for MarkNotStored {}

/// Whether `error` is ArangoDB's own answer to [`UserBackend::write_mark`], so
/// that the next run may well get the same one.
///
/// A request without an answer is not: it may have been stored, and the next
/// run can tell. 503 is not either: a server that is starting or stopping sends
/// it, whatever the request (s35).
///
/// This decides whether a removal goes on. What a message may state about the
/// mark is [`mark_is_known_unwritten`].
pub(crate) fn mark_write_was_refused(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<MarkNotStored>()
            || matches!(
                cause.downcast_ref::<ArangoError>(),
                Some(ArangoError::Api { status, .. } | ArangoError::Http { status, .. })
                    if *status != 503
            )
    })
}

/// Whether `error`, of [`UserBackend::write_mark`], says that the mark is as it
/// was. For what a message states, and not for what a run does.
///
/// After a 5xx nobody knows: the server may have stored the mark before it
/// failed (s35, ruling 38).
pub(crate) fn mark_is_known_unwritten(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<MarkNotStored>()
            || matches!(
                cause.downcast_ref::<ArangoError>(),
                Some(ArangoError::Api { status, .. } | ArangoError::Http { status, .. })
                    if (400..500).contains(status)
            )
    })
}

fn read_mark_document(database: &str, document: &Value) -> Result<Mark> {
    parse_mark(database, document).context(InvalidMark)
}

/// Strict, because the mark decides whether a database may be handed over.
fn parse_mark(database: &str, document: &Value) -> Result<Mark> {
    let text = |field: &str| {
        document[field]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| anyhow!("the mark in database '{database}' has no text in '{field}'"))
    };
    let format = text("format")?;
    ensure!(
        format == MARK_FORMAT,
        "the mark in database '{database}' has the format '{format}', expected '{MARK_FORMAT}'"
    );
    let owner = match document.get("owner") {
        Some(Value::Null) => None,
        _ => Some(text("owner")?),
    };
    Ok(Mark {
        setup_id: text("setup_id")?,
        owner,
        made_at: text("made_at")?,
    })
}

/// Refuse `socket` when the config names it as a route, because a route may be
/// a proxy, and the root password goes to ArangoDB's own socket only (s35).
///
/// With `database.sockets.fallback` on as with it off: the mode does not say
/// what listens there. One path is not refused, [`DIRECT_SOCKET`], which the
/// install template names for both routes.
pub fn refuse_proxy_socket(config: &HadesConfig, socket: &Path) -> Result<()> {
    refuse_routes(config, socket, Path::new(DIRECT_SOCKET))
}

/// [`refuse_proxy_socket`], where `direct` is ArangoDB's own socket path. A
/// parameter so that a test needs no socket in `/run`.
fn refuse_routes(config: &HadesConfig, socket: &Path, direct: &Path) -> Result<()> {
    let sockets = &config.database.sockets;
    // A path that cannot be resolved is compared as it is written.
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    for (key, proxy) in [
        ("readonly", &sockets.readonly),
        ("readwrite", &sockets.readwrite),
    ] {
        let Some(proxy) = proxy.as_deref().map(Path::new) else {
            continue;
        };
        // `direct` itself is not resolved: were it a link to a proxy, that
        // proxy's own path would pass here.
        if proxy == direct || real(proxy) == direct {
            continue;
        }
        ensure!(
            proxy != socket && real(proxy) != real(socket),
            "{} is taken for a proxy socket: the config names it as database.sockets.{key}. \
             Give ArangoDB's own socket with --arango-socket",
            socket.display()
        );
    }
    Ok(())
}

/// Read ArangoDB's answer to `GET user/{account}/database?full=true`: under
/// `result`, one object for each database and one for `*`, with a `permission`
/// of `rw`, `ro`, `none` or `undefined`.
pub fn parse_explicit_grants(listing: &Value) -> Result<BTreeMap<String, Grant>> {
    let databases = listing["result"]
        .as_object()
        .ok_or_else(|| anyhow!("ArangoDB's listing of grants has no 'result' object"))?;
    databases
        .iter()
        .map(|(database, entry)| {
            let grant = match entry["permission"].as_str() {
                Some("rw") => Grant::Rw,
                Some("ro") => Grant::Ro,
                Some("none") => Grant::None,
                Some("undefined") => Grant::Unset,
                // Never read as "holds nothing": this is what the wall is
                // checked with.
                Some(other) => bail!("ArangoDB lists an unknown grant '{other}' on '{database}'"),
                None => bail!("ArangoDB lists no permission on '{database}'"),
            };
            Ok((database.clone(), grant))
        })
        .collect()
}

/// Read ArangoDB's answer to `GET database/current`: under `result`, the `id`,
/// a text of digits. A whole number is taken as its text. Anything else is an
/// error, because a wrong id would have a second `add` use a database that is
/// not its own, or refuse the one that is (s35).
fn parse_database_id(current: &Value) -> Result<String> {
    match &current["result"]["id"] {
        Value::String(id) if !id.is_empty() => Ok(id.clone()),
        Value::Number(id) if id.is_u64() || id.is_i64() => Ok(id.to_string()),
        other => bail!("ArangoDB answered with {other} as its id"),
    }
}

/// What differs from the grants a user must hold. Empty when all is right.
///
/// `database` is the one the account owns. `service` is the shared account,
/// which reaches every database through `_system` unless it holds an explicit
/// `none` there (g7).
pub(crate) async fn grant_differences<B: UserBackend>(
    arango: &B,
    account: &str,
    database: Option<&str>,
    service: &str,
) -> Result<Vec<String>> {
    if !arango.account_exists(account).await? {
        return Ok(vec![format!("account '{account}' does not exist")]);
    }
    let grants = arango.explicit_grants(account).await?;
    let mut lines = Vec::new();
    if let Some(db) = database {
        let got = holds(&grants, db);
        if got != Grant::Rw {
            lines.push(format!("'{account}' holds {got} on '{db}', expected rw"));
        }
    }
    let got = holds(&grants, SYSTEM);
    if got != Grant::None {
        lines.push(format!("'{account}' holds {got} on _system, expected none"));
    }
    for (other, got) in &grants {
        let checked_elsewhere =
            other == SYSTEM || other == EVERY_DATABASE || Some(other.as_str()) == database;
        if !checked_elsewhere && gives_access(*got) {
            lines.push(format!(
                "'{account}' holds {got} on '{other}', expected no grant"
            ));
        }
    }
    let got = holds(&grants, EVERY_DATABASE);
    if gives_access(got) {
        lines.push(format!(
            "'{account}' holds {got} on every database by default, expected none"
        ));
    }
    if let Some(db) = database {
        let got = holds(&arango.explicit_grants(service).await?, db);
        if got != Grant::None {
            lines.push(format!(
                "'{service}' holds {got} on '{db}', expected an explicit none"
            ));
        }
    }
    Ok(lines)
}

pub(crate) fn holds(grants: &BTreeMap<String, Grant>, database: &str) -> Grant {
    grants.get(database).copied().unwrap_or(Grant::Unset)
}

pub(crate) fn gives_access(grant: Grant) -> bool {
    matches!(grant, Grant::Rw | Grant::Ro)
}

/// The grant through which an account reaches a database (s35).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    /// Its explicit one there.
    Own(Grant),
    /// The one on `*`.
    Default(Grant),
    /// The one on `_system`, `ro` as well as `rw`.
    System(Grant),
}

/// Through which grant an account gets into a database, or `None` when it does
/// not: from its explicit grant there, the one on `*` and the one on `_system`.
///
/// The explicit grant decides alone, so an explicit `none` always closes the
/// database. Without one, the account gets the higher of the other two:
///
/// | `_system` | `*` unset | `*` none | `*` ro | `*` rw |
/// | --- | --- | --- | --- | --- |
/// | unset | none | none | ro | rw |
/// | none | none | none | ro | rw |
/// | ro | ro | ro | ro | rw |
/// | rw | rw | rw | rw | rw |
///
/// ArangoDB 3.12 gave these answers, and
/// `server_what_an_account_reaches_without_its_own_grant` holds it to them. When
/// both give the same level, the one on `*` is named.
///
/// This is the only place with the rule. The tests' fake uses it too (s35).
fn access(own: Grant, every: Grant, system: Grant) -> Option<Reach> {
    match (own, every, system) {
        (Grant::Unset, Grant::Rw, _) => Some(Reach::Default(Grant::Rw)),
        (Grant::Unset, _, Grant::Rw) => Some(Reach::System(Grant::Rw)),
        (Grant::Unset, Grant::Ro, _) => Some(Reach::Default(Grant::Ro)),
        (Grant::Unset, _, Grant::Ro) => Some(Reach::System(Grant::Ro)),
        (own, _, _) => gives_access(own).then_some(Reach::Own(own)),
    }
}

/// How an account with these grants reaches `database`, by [`access`].
pub(crate) fn reach(grants: &BTreeMap<String, Grant>, database: &str) -> Option<Reach> {
    let grant = |on| holds(grants, on);
    access(grant(database), grant(EVERY_DATABASE), grant(SYSTEM))
}

#[cfg(test)]
pub(crate) mod testing {
    use std::cell::RefCell;
    use std::ops::Deref;

    use hades_core::db::Route;

    use super::*;

    /// ArangoDB in memory. What it does is what the contract walk in this
    /// file's tests shows the server doing.
    ///
    /// Who gets into a database is the rule of the command itself, [`access`].
    /// `server_what_an_account_reaches_without_its_own_grant` measures the
    /// server's answers for every pair of grants on `_system` and `*`.
    pub struct FakeArango(RefCell<State>);

    #[derive(Default)]
    struct State {
        accounts: BTreeMap<String, Password>,
        databases: BTreeMap<String, Database>,
        /// By account and database. No entry is `Unset`.
        grants: BTreeMap<(String, String), Grant>,
        /// The id of the newest database. None is given twice.
        last_id: u64,
    }

    #[derive(Default)]
    struct Database {
        id: String,
        schema_applied: bool,
        mark: Option<Mark>,
        /// The mark document is there and is not one that HADES writes.
        broken_mark: bool,
    }

    impl State {
        fn grant(&self, account: &str, database: &str) -> Grant {
            let key = (account.to_owned(), database.to_owned());
            self.grants.get(&key).copied().unwrap_or(Grant::Unset)
        }

        /// By [`access`], at either level.
        fn has_access(&self, account: &str, database: &str) -> bool {
            let grant = |on| self.grant(account, on);
            access(grant(database), grant(EVERY_DATABASE), grant(SYSTEM)).is_some()
        }

        /// A new and empty database, in place of one with that name.
        fn make_database(&mut self, name: &str) {
            self.last_id += 1;
            let database = Database {
                id: self.last_id.to_string(),
                ..Database::default()
            };
            self.databases.insert(name.to_owned(), database);
        }

        fn need_account(&self, account: &str) -> Result<()> {
            ensure!(
                self.accounts.contains_key(account),
                "fake ArangoDB: no account '{account}'"
            );
            Ok(())
        }

        fn need_database(&mut self, database: &str) -> Result<&mut Database> {
            self.databases
                .get_mut(database)
                .ok_or_else(|| anyhow!("fake ArangoDB: no database '{database}'"))
        }
    }

    impl FakeArango {
        /// A server with the shared account `hades`, which holds `rw` on
        /// `_system`.
        pub fn new() -> Self {
            let fake = Self(RefCell::default()).with_database(SYSTEM);
            let fake = fake.with_account("hades");
            let key = ("hades".to_owned(), SYSTEM.to_owned());
            fake.0.borrow_mut().grants.insert(key, Grant::Rw);
            fake
        }

        /// An account that something else made. It holds no grant.
        pub fn with_account(self, name: &str) -> Self {
            let password = Password::new("fake-pw-of-something-else");
            self.0
                .borrow_mut()
                .accounts
                .insert(name.to_owned(), password);
            self
        }

        /// A database that something else made, so it has no mark.
        pub fn with_database(self, name: &str) -> Self {
            self.0.borrow_mut().make_database(name);
            self
        }

        /// Something else drops the database and makes another under its name.
        /// The command itself drops none, so this is no call of the trait.
        pub fn remake_database(&self, name: &str) {
            assert!(self.has_database(name));
            self.0.borrow_mut().make_database(name);
        }

        pub fn has_account(&self, account: &str) -> bool {
            self.0.borrow().accounts.contains_key(account)
        }

        pub fn has_database(&self, database: &str) -> bool {
            self.0.borrow().databases.contains_key(database)
        }

        pub fn password_of(&self, account: &str) -> Option<Password> {
            self.0.borrow().accounts.get(account).cloned()
        }

        pub fn grant(&self, account: &str, database: &str) -> Grant {
            self.0.borrow().grant(account, database)
        }

        pub fn mark(&self, database: &str) -> Option<Mark> {
            self.0.borrow().databases.get(database)?.mark.clone()
        }

        /// Make the mark one that is not valid, as an account with `rw` on
        /// `database` can.
        pub fn break_mark(&self, database: &str) {
            let mut state = self.0.borrow_mut();
            state.databases.get_mut(database).unwrap().broken_mark = true;
        }

        pub fn schema_applied(&self, database: &str) -> bool {
            let state = self.0.borrow();
            state
                .databases
                .get(database)
                .is_some_and(|d| d.schema_applied)
        }
    }

    impl UserBackend for FakeArango {
        async fn account_exists(&self, account: &str) -> Result<bool> {
            need_name("account", account)?;
            Ok(self.has_account(account))
        }

        async fn create_account(&self, account: &str, password: &Password) -> Result<()> {
            need_name("account", account)?;
            ensure!(
                !self.has_account(account),
                "fake ArangoDB: account '{account}' exists"
            );
            let mut state = self.0.borrow_mut();
            state.accounts.insert(account.to_owned(), password.clone());
            Ok(())
        }

        async fn set_password(&self, account: &str, password: &Password) -> Result<()> {
            need_name("account", account)?;
            let mut state = self.0.borrow_mut();
            state.need_account(account)?;
            state.accounts.insert(account.to_owned(), password.clone());
            Ok(())
        }

        async fn delete_account(&self, account: &str) -> Result<bool> {
            need_name("account", account)?;
            let mut state = self.0.borrow_mut();
            state.grants.retain(|(holder, _), _| holder != account);
            Ok(state.accounts.remove(account).is_some())
        }

        async fn database_exists(&self, database: &str) -> Result<bool> {
            need_name("database", database)?;
            Ok(self.has_database(database))
        }

        async fn create_database(&self, database: &str) -> Result<()> {
            need_name("database", database)?;
            // The server's kind of error: `add` acts on it.
            if self.has_database(database) {
                return Err(ArangoError::Http {
                    status: 409,
                    message: format!("fake ArangoDB: database '{database}' exists"),
                }
                .into());
            }
            self.0.borrow_mut().make_database(database);
            Ok(())
        }

        async fn database_id(&self, database: &str) -> Result<String> {
            need_name("database", database)?;
            Ok(self.0.borrow_mut().need_database(database)?.id.clone())
        }

        async fn apply_schema(&self, database: &str, schema: &SchemaFile) -> Result<()> {
            need_name("database", database)?;
            schema_apply::validate(schema)?;
            self.0.borrow_mut().need_database(database)?.schema_applied = true;
            Ok(())
        }

        async fn read_mark(&self, database: &str) -> Result<Option<Mark>> {
            need_name("database", database)?;
            if (self.0.borrow().databases.get(database)).is_some_and(|d| d.broken_mark) {
                let document = json!({ "format": "forged" });
                return read_mark_document(database, &document).map(Some);
            }
            Ok(self.mark(database))
        }

        async fn write_mark(&self, database: &str, mark: &Mark) -> Result<()> {
            need_name("database", database)?;
            self.0.borrow_mut().need_database(database)?.mark = Some(mark.clone());
            Ok(())
        }

        async fn set_grant(&self, account: &str, database: &str, grant: Grant) -> Result<()> {
            need_name("account", account)?;
            need_name("database", database)?;
            refuse_unset(account, database, grant)?;
            let mut state = self.0.borrow_mut();
            state.need_account(account)?;
            // The database need not exist, as on the server.
            let key = (account.to_owned(), database.to_owned());
            state.grants.insert(key, grant);
            Ok(())
        }

        async fn clear_grant(&self, account: &str, database: &str) -> Result<()> {
            need_name("account", account)?;
            need_name("database", database)?;
            let mut state = self.0.borrow_mut();
            state.need_account(account)?;
            let key = (account.to_owned(), database.to_owned());
            state.grants.remove(&key);
            Ok(())
        }

        async fn explicit_grants(&self, account: &str) -> Result<BTreeMap<String, Grant>> {
            need_name("account", account)?;
            let state = self.0.borrow();
            state.need_account(account)?;
            let names = state.databases.keys().map(String::as_str);
            Ok(names
                .chain([EVERY_DATABASE])
                .map(|name| (name.to_owned(), state.grant(account, name)))
                .collect())
        }

        async fn login_works(
            &self,
            account: &str,
            password: &Password,
            database: &str,
        ) -> Result<bool> {
            need_name("account", account)?;
            need_name("database", database)?;
            let mut state = self.0.borrow_mut();
            if state.accounts.get(account) != Some(password) || !state.has_access(account, database)
            {
                return Ok(false);
            }
            // Only an account with default access learns that it is missing.
            state.need_database(database)?;
            Ok(true)
        }
    }

    const READS: [&str; 6] = [
        "account_exists",
        "database_exists",
        "database_id",
        "read_mark",
        "explicit_grants",
        "login_works",
    ];

    /// Every method of [`UserBackend`].
    pub const METHODS: [&str; 14] = [
        "account_exists",
        "create_account",
        "set_password",
        "delete_account",
        "database_exists",
        "create_database",
        "database_id",
        "apply_schema",
        "read_mark",
        "write_mark",
        "set_grant",
        "clear_grant",
        "explicit_grants",
        "login_works",
    ];

    /// Logs every call to a backend, and can make one of them fail.
    pub struct Counted<B> {
        backend: B,
        log: RefCell<Vec<String>>,
        /// Calls left until the one that fails, and whether it takes effect
        /// first. `None` is never.
        fail_in: RefCell<Option<(usize, bool)>>,
        /// The arguments of the `set_grant` calls that do nothing.
        ignored: RefCell<Option<String>>,
        lose: RefCell<Option<String>>,
        /// The call that ArangoDB answers with an error every time, the
        /// status, and whether it takes effect first.
        refused: RefCell<Option<(String, u16, bool)>>,
    }

    impl<B> Counted<B> {
        pub fn new(backend: B) -> Self {
            Self {
                backend,
                log: RefCell::default(),
                fail_in: RefCell::default(),
                ignored: RefCell::default(),
                lose: RefCell::default(),
                refused: RefCell::default(),
            }
        }

        /// The `n`th call from now fails before it reaches the backend.
        pub fn fail_on(&self, n: usize) {
            assert!(n > 0, "the next call is number 1");
            *self.fail_in.borrow_mut() = Some((n, false));
        }

        /// As [`Self::lose_ack`], for the `n`th call from now.
        pub fn lose_answer_on(&self, n: usize) {
            assert!(n > 0, "the next call is number 1");
            *self.fail_in.borrow_mut() = Some((n, true));
        }

        /// Every `set_grant` with these arguments succeeds and has no effect.
        pub fn ignore_grant(&self, arguments: &str) {
            *self.ignored.borrow_mut() = Some(arguments.to_owned());
        }

        /// Every call that is logged as `call` gets an error as ArangoDB's
        /// answer and has no effect, until [`Self::allow_all`].
        pub fn refuse(&self, call: &str) {
            self.answer_with(call, 400, false);
        }

        /// As [`Self::refuse`], with this status. With `stored` the call takes
        /// effect first: after a 5xx nobody knows which of the two it was (s35).
        pub fn answer_with(&self, call: &str, status: u16, stored: bool) {
            *self.refused.borrow_mut() = Some((call.to_owned(), status, stored));
        }

        pub fn allow_all(&self) {
            *self.refused.borrow_mut() = None;
        }

        /// The next call of `method` takes effect and then fails, as when the
        /// connection drops before ArangoDB's answer arrives.
        pub fn lose_ack(&self, method: &str) {
            assert!(METHODS.contains(&method), "no method '{method}'");
            *self.lose.borrow_mut() = Some(method.to_owned());
        }

        /// Each call as `"{method} {arguments}"`, the failed ones too.
        pub fn calls(&self) -> Vec<String> {
            self.log.borrow().clone()
        }

        /// [`Self::calls`] without those that only read.
        pub fn writes(&self) -> Vec<String> {
            let mut calls = self.calls();
            calls.retain(|call| !READS.contains(&call.split(' ').next().unwrap_or_default()));
            calls
        }

        pub fn clear(&self) {
            self.log.borrow_mut().clear();
        }

        /// Log one call, and make it when it is not the one to fail.
        async fn call<T>(
            &self,
            method: &str,
            arguments: &[&str],
            call: impl Future<Output = Result<T>>,
        ) -> Result<T> {
            let line = [&[method], arguments].concat().join(" ");
            self.log.borrow_mut().push(line.clone());
            let mut lost = self.lose.borrow_mut().take_if(|m| m == method).is_some();
            match self.fail_in.take() {
                // The kind of error that says that nothing was sent.
                Some((1, false)) => {
                    return Err(ArangoError::EndpointUnavailable {
                        route: Route::Writer,
                        socket: "/absent.sock".into(),
                        cause: UnavailableCause::Refused,
                        fallback_off: true,
                    })
                    .with_context(|| format!("stopped by the test before: {line}"));
                }
                Some((1, true)) => lost = true,
                left => *self.fail_in.borrow_mut() = left.map(|(n, lose)| (n - 1, lose)),
            }
            let refused = self.refused.borrow().clone();
            if let Some((_, status, stored)) = refused.filter(|(call, ..)| *call == line) {
                if stored {
                    call.await?;
                }
                return Err(ArangoError::Http {
                    status,
                    message: "refused by the test".into(),
                })
                .context(line);
            }
            let result = call.await;
            if lost && result.is_ok() {
                bail!("answer lost by the test: {line}");
            }
            result
        }
    }

    impl<B> Deref for Counted<B> {
        type Target = B;
        fn deref(&self) -> &B {
            &self.backend
        }
    }

    // A password is never among the arguments given to `call`.
    impl<B: UserBackend> UserBackend for Counted<B> {
        async fn account_exists(&self, account: &str) -> Result<bool> {
            let call = self.backend.account_exists(account);
            self.call("account_exists", &[account], call).await
        }
        async fn create_account(&self, account: &str, password: &Password) -> Result<()> {
            let call = self.backend.create_account(account, password);
            self.call("create_account", &[account], call).await
        }
        async fn set_password(&self, account: &str, password: &Password) -> Result<()> {
            let call = self.backend.set_password(account, password);
            self.call("set_password", &[account], call).await
        }
        async fn delete_account(&self, account: &str) -> Result<bool> {
            let call = self.backend.delete_account(account);
            self.call("delete_account", &[account], call).await
        }
        async fn database_exists(&self, database: &str) -> Result<bool> {
            let call = self.backend.database_exists(database);
            self.call("database_exists", &[database], call).await
        }
        async fn create_database(&self, database: &str) -> Result<()> {
            let call = self.backend.create_database(database);
            self.call("create_database", &[database], call).await
        }
        async fn database_id(&self, database: &str) -> Result<String> {
            let call = self.backend.database_id(database);
            self.call("database_id", &[database], call).await
        }
        async fn apply_schema(&self, database: &str, schema: &SchemaFile) -> Result<()> {
            let call = self.backend.apply_schema(database, schema);
            self.call("apply_schema", &[database], call).await
        }
        async fn read_mark(&self, database: &str) -> Result<Option<Mark>> {
            let call = self.backend.read_mark(database);
            self.call("read_mark", &[database], call).await
        }
        async fn write_mark(&self, database: &str, mark: &Mark) -> Result<()> {
            let call = self.backend.write_mark(database, mark);
            self.call("write_mark", &[database], call).await
        }
        async fn set_grant(&self, account: &str, database: &str, grant: Grant) -> Result<()> {
            let call = self.backend.set_grant(account, database, grant);
            let arguments = [account, database, &grant.to_string()];
            if self.ignored.borrow().as_ref() == Some(&arguments.join(" ")) {
                return self.call("set_grant", &arguments, async { Ok(()) }).await;
            }
            self.call("set_grant", &arguments, call).await
        }
        async fn clear_grant(&self, account: &str, database: &str) -> Result<()> {
            let call = self.backend.clear_grant(account, database);
            self.call("clear_grant", &[account, database], call).await
        }
        async fn explicit_grants(&self, account: &str) -> Result<BTreeMap<String, Grant>> {
            let call = self.backend.explicit_grants(account);
            self.call("explicit_grants", &[account], call).await
        }
        async fn login_works(
            &self,
            account: &str,
            password: &Password,
            database: &str,
        ) -> Result<bool> {
            let call = self.backend.login_works(account, password, database);
            self.call("login_works", &[account, database], call).await
        }
    }
}

#[cfg(test)]
mod tests {
    use hades_core::db::segment::collection_segment;
    use hades_core::schema_apply;
    use hades_core::test_support::{AuthServer, with_auth_server};
    use serde_json::json;

    use super::testing::{Counted, FakeArango, METHODS};
    use super::*;

    const SCHEMA: &str = include_str!("../../../../config/schemas/codebase.yaml");

    /// With the client's own errors: one socket that is not there, and one
    /// that closes each connection without an answer.
    #[tokio::test]
    async fn only_a_request_that_never_left_counts_as_not_sent() {
        let dir = tempfile::tempdir().unwrap();
        let set_password = async |socket: PathBuf| {
            let password = Password::new("fake-root");
            let arango = RootArango {
                system: ArangoClient::with_socket(socket.clone(), SYSTEM, "root", "fake-root"),
                socket,
                password,
                config: HadesConfig::default(),
            };
            let new = Password::new("fake-new");
            arango.set_password("laptop", &new).await.unwrap_err()
        };
        let e = set_password(dir.path().join("absent.sock")).await;
        assert!(!may_have_been_sent(&e), "{e:#}");

        let socket = dir.path().join("closes.sock");
        let listener = tokio::net::UnixListener::bind(&socket).unwrap();
        let closes = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut some = [0; 16];
                // The request has left when a part of it is here.
                let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut some).await;
            }
        });
        let e = set_password(socket).await;
        assert!(may_have_been_sent(&e), "{e:#}");
        closes.abort();

        let refused = user_path("../root").unwrap_err();
        assert!(!may_have_been_sent(&refused.into()));
        // An answer was sent for, and so was what nobody knows.
        let http = ArangoError::Http {
            status: 500,
            message: "fake".into(),
        };
        assert!(may_have_been_sent(&anyhow::Error::new(http)));
        assert!(may_have_been_sent(&anyhow!("something else")));
    }

    #[test]
    fn explicit_grants_are_read_from_the_full_listing() {
        // The shape in ArangoDB's HTTP API documentation for `full=true`.
        let listing = json!({"error": false, "code": 200, "result": {
            "_system": {"permission": "none", "collections": {"*": "undefined"}},
            "laptop_kb": {"permission": "rw", "collections": {"*": "undefined"}},
            "other_kb": {"permission": "undefined", "collections": {}},
            "*": {"permission": "none"}
        }});
        let grants = parse_explicit_grants(&listing).unwrap();
        assert_eq!(grants["laptop_kb"], Grant::Rw);
        assert_eq!(grants["_system"], Grant::None);
        assert_eq!(grants["other_kb"], Grant::Unset);
        assert_eq!(grants["*"], Grant::None);
        assert!(parse_explicit_grants(&json!({"result": {"x": {"permission": "admin"}}})).is_err());
        // A listing without the parts is an error, never "holds nothing".
        assert!(parse_explicit_grants(&json!({"result": {"x": {}}})).is_err());
        assert!(parse_explicit_grants(&json!({"error": false})).is_err());
    }

    // ── which socket gets the root password ────────────────────────

    fn routes(readonly: &Path, readwrite: &Path, fallback: bool) -> HadesConfig {
        let mut config = HadesConfig::default();
        let text = |path: &Path| Some(path.to_str().unwrap().to_owned());
        config.database.sockets.readonly = text(readonly);
        config.database.sockets.readwrite = text(readwrite);
        config.database.sockets.fallback = fallback;
        config
    }

    #[test]
    fn a_configured_proxy_socket_is_refused_by_name_in_both_modes() {
        let ro = Path::new("/run/arango-roproxy/readonly.sock");
        let rw = Path::new("/run/arango-rwproxy/readwrite.sock");
        for fallback in [false, true] {
            let config = routes(ro, rw, fallback);
            for (proxy, key) in [(ro, "readonly"), (rw, "readwrite")] {
                let refused = refuse_proxy_socket(&config, proxy);
                let refused = refused.expect_err("a configured proxy socket is refused");
                assert_eq!(
                    format!("{refused:#}"),
                    format!(
                        "{} is taken for a proxy socket: the config names it as \
                         database.sockets.{key}. Give ArangoDB's own socket with --arango-socket",
                        proxy.display()
                    ),
                    "fallback {fallback}"
                );
            }
            refuse_proxy_socket(&config, Path::new(DIRECT_SOCKET)).unwrap();
            // One route of its own does not cover for the other.
            let mixed = routes(Path::new(DIRECT_SOCKET), rw, fallback);
            assert!(refuse_proxy_socket(&mixed, rw).is_err(), "{fallback}");
            refuse_proxy_socket(&mixed, Path::new(DIRECT_SOCKET)).unwrap();
        }
    }

    /// The install template names ArangoDB's own socket for both routes.
    #[test]
    fn the_direct_socket_is_accepted_when_the_config_names_it() {
        let direct = Path::new(DIRECT_SOCKET);
        for fallback in [false, true] {
            refuse_proxy_socket(&routes(direct, direct, fallback), direct)
                .unwrap_or_else(|e| panic!("fallback {fallback}: {e:#}"));
        }
        refuse_proxy_socket(&HadesConfig::default(), direct).unwrap();
    }

    #[test]
    fn a_link_does_not_hide_a_proxy_socket_or_the_direct_one() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path().canonicalize().unwrap();
        let path = |name: &str| dir.join(name);
        let (proxy, link) = (path("proxy.sock"), path("link.sock"));
        let (direct, to_direct) = (path("direct.sock"), path("to-direct.sock"));
        // Plain files stand in for the sockets: only the paths are compared.
        std::fs::write(&proxy, "").unwrap();
        std::fs::write(&direct, "").unwrap();
        std::os::unix::fs::symlink(&proxy, &link).unwrap();
        std::os::unix::fs::symlink(&direct, &to_direct).unwrap();
        for fallback in [false, true] {
            let check = |route: &Path, socket: &Path| {
                refuse_routes(&routes(route, route, fallback), socket, &direct)
            };
            let m = format!("{:#}", check(&proxy, &link).unwrap_err());
            assert!(
                m.contains(link.to_str().unwrap()) && m.contains("database.sockets.readonly"),
                "{m}"
            );
            // The other way round: the config names the link.
            assert!(check(&link, &proxy).is_err(), "{fallback}");
            // A route that is a link to ArangoDB's own socket leads there too.
            for socket in [&direct, &to_direct] {
                check(&to_direct, socket).unwrap();
                check(&direct, socket).unwrap();
            }
            // The path of the direct socket is no proof when it is itself a
            // link to a configured proxy.
            let refused = refuse_routes(&routes(&proxy, &proxy, fallback), &link, &link);
            assert!(refused.is_err(), "{fallback}");
        }
    }

    #[test]
    fn a_mark_is_read_back_and_another_format_is_refused() {
        for owner in [Some("laptop".to_string()), None] {
            let mark = Mark {
                owner,
                ..mark("laptop")
            };
            assert_eq!(
                parse_mark("laptop_kb", &mark_document(&mark)).unwrap(),
                mark
            );
        }
        for (field, value) in [
            ("format", json!("hades-user-database-v2")),
            ("format", Value::Null),
            ("setup_id", Value::Null),
            ("owner", json!(7)),
        ] {
            let mut document = mark_document(&mark("laptop"));
            document[field] = value;
            let m = format!("{:#}", parse_mark("laptop_kb", &document).unwrap_err());
            assert!(m.contains("laptop_kb") && m.contains(field), "{m}");
        }
    }

    // ── the grant check ────────────────────────────────────────────

    #[tokio::test]
    async fn the_grant_check_names_each_difference() {
        let arango = FakeArango::new().with_database("other_kb");
        assert_eq!(
            grant_differences(&arango, "laptop", Some("laptop_kb"), "hades")
                .await
                .unwrap(),
            ["account 'laptop' does not exist"]
        );
        arango
            .create_account("laptop", &Password::new("x"))
            .await
            .unwrap();
        arango.create_database("laptop_kb").await.unwrap();
        for (account, database, grant) in [
            ("hades", "laptop_kb", Grant::None),
            ("laptop", "laptop_kb", Grant::Rw),
            ("laptop", "_system", Grant::None),
        ] {
            arango.set_grant(account, database, grant).await.unwrap();
        }
        assert!(
            grant_differences(&arango, "laptop", Some("laptop_kb"), "hades")
                .await
                .unwrap()
                .is_empty()
        );
        arango
            .set_grant("laptop", "other_kb", Grant::Ro)
            .await
            .unwrap();
        arango
            .set_grant("laptop", "laptop_kb", Grant::Ro)
            .await
            .unwrap();
        assert_eq!(
            grant_differences(&arango, "laptop", Some("laptop_kb"), "hades")
                .await
                .unwrap(),
            [
                "'laptop' holds ro on 'laptop_kb', expected rw",
                "'laptop' holds ro on 'other_kb', expected no grant",
            ]
        );
    }

    /// `laptop` with its database, `other_kb` beside it, and the grants given.
    /// A grant that is not given stays unset.
    async fn granted(grants: &[(&str, &str, Grant)]) -> FakeArango {
        let arango = FakeArango::new()
            .with_account("laptop")
            .with_database("laptop_kb")
            .with_database("other_kb");
        for (account, database, grant) in grants {
            arango.set_grant(account, database, *grant).await.unwrap();
        }
        arango
    }

    const OWN: (&str, &str, Grant) = ("laptop", "laptop_kb", Grant::Rw);
    const NO_SYSTEM: (&str, &str, Grant) = ("laptop", "_system", Grant::None);
    const SHARED_OUT: (&str, &str, Grant) = ("hades", "laptop_kb", Grant::None);

    async fn differences(grants: &[(&str, &str, Grant)]) -> Vec<String> {
        grant_differences(&granted(grants).await, "laptop", Some("laptop_kb"), "hades")
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn the_own_database_needs_rw() {
        assert_eq!(
            differences(&[NO_SYSTEM, SHARED_OUT]).await,
            ["'laptop' holds unset on 'laptop_kb', expected rw"]
        );
        for (grant, got) in [(Grant::Ro, "ro"), (Grant::None, "none")] {
            assert_eq!(
                differences(&[("laptop", "laptop_kb", grant), NO_SYSTEM, SHARED_OUT]).await,
                [format!("'laptop' holds {got} on 'laptop_kb', expected rw")]
            );
        }
    }

    #[tokio::test]
    async fn system_needs_an_explicit_none() {
        assert_eq!(
            differences(&[OWN, SHARED_OUT]).await,
            ["'laptop' holds unset on _system, expected none"]
        );
        for (grant, got) in [(Grant::Ro, "ro"), (Grant::Rw, "rw")] {
            assert_eq!(
                differences(&[OWN, SHARED_OUT, ("laptop", "_system", grant)]).await,
                [format!("'laptop' holds {got} on _system, expected none")]
            );
        }
    }

    #[tokio::test]
    async fn another_database_may_hold_none_and_nothing_more() {
        for (grant, got) in [(Grant::Ro, "ro"), (Grant::Rw, "rw")] {
            assert_eq!(
                differences(&[OWN, NO_SYSTEM, SHARED_OUT, ("laptop", "other_kb", grant)]).await,
                [format!(
                    "'laptop' holds {got} on 'other_kb', expected no grant"
                )]
            );
        }
        let none = ("laptop", "other_kb", Grant::None);
        assert!(
            differences(&[OWN, NO_SYSTEM, SHARED_OUT, none])
                .await
                .is_empty()
        );
    }

    #[tokio::test]
    async fn a_default_grant_on_every_database_is_named() {
        for (grant, got) in [(Grant::Rw, "rw"), (Grant::Ro, "ro")] {
            assert_eq!(
                differences(&[OWN, NO_SYSTEM, SHARED_OUT, ("laptop", "*", grant)]).await,
                [format!(
                    "'laptop' holds {got} on every database by default, expected none"
                )]
            );
        }
        // Unset, and an explicit none, both give nothing by default.
        assert!(differences(&[OWN, NO_SYSTEM, SHARED_OUT]).await.is_empty());
        let none = ("laptop", "*", Grant::None);
        assert!(
            differences(&[OWN, NO_SYSTEM, SHARED_OUT, none])
                .await
                .is_empty()
        );
    }

    #[tokio::test]
    async fn the_shared_account_needs_an_explicit_none() {
        assert_eq!(
            differences(&[OWN, NO_SYSTEM]).await,
            ["'hades' holds unset on 'laptop_kb', expected an explicit none"]
        );
        for (grant, got) in [(Grant::Ro, "ro"), (Grant::Rw, "rw")] {
            assert_eq!(
                differences(&[OWN, NO_SYSTEM, ("hades", "laptop_kb", grant)]).await,
                [format!(
                    "'hades' holds {got} on 'laptop_kb', expected an explicit none"
                )]
            );
        }
    }

    #[tokio::test]
    async fn a_user_without_a_database_needs_only_none_on_system() {
        let check =
            async |arango: &FakeArango| grant_differences(arango, "laptop", None, "hades").await;
        let arango = granted(&[]).await;
        assert_eq!(
            check(&arango).await.unwrap(),
            ["'laptop' holds unset on _system, expected none"]
        );
        arango
            .set_grant("laptop", "_system", Grant::None)
            .await
            .unwrap();
        assert!(check(&arango).await.unwrap().is_empty());
        arango
            .set_grant("laptop", "laptop_kb", Grant::Rw)
            .await
            .unwrap();
        assert_eq!(
            check(&arango).await.unwrap(),
            ["'laptop' holds rw on 'laptop_kb', expected no grant"]
        );
    }

    // ── the counter ────────────────────────────────────────────────

    #[tokio::test]
    async fn counted_fails_the_call_it_is_told_to() {
        let arango = Counted::new(FakeArango::new());
        let password = Password::new("fake-pw-counted");
        arango.fail_on(2);
        arango.create_account("one", &password).await.unwrap();
        arango.create_account("two", &password).await.unwrap_err();
        arango.create_account("three", &password).await.unwrap();
        assert!(arango.has_account("one") && arango.has_account("three"));
        assert!(!arango.has_account("two"), "the failed call had no effect");

        arango.lose_ack("create_database");
        arango.set_password("one", &password).await.unwrap();
        arango.create_database("kb").await.unwrap_err();
        assert!(arango.has_database("kb"), "the lost call had its effect");
        arango.create_database("kb_two").await.unwrap();

        // The right password, but `one` holds no grant.
        assert!(
            !arango
                .login_works("one", &password, "_system")
                .await
                .unwrap()
        );
        assert_eq!(
            arango.calls(),
            [
                "create_account one",
                "create_account two",
                "create_account three",
                "set_password one",
                "create_database kb",
                "create_database kb_two",
                "login_works one _system",
            ]
        );
        assert_eq!(arango.writes().len(), 6, "{:?}", arango.writes());
        assert!(!arango.calls().concat().contains("fake-pw"));
        arango.clear();
        assert!(arango.calls().is_empty());
    }

    #[tokio::test]
    async fn counted_refuses_one_call_every_time() {
        let arango = Counted::new(FakeArango::new());
        arango.refuse("create_database kb");
        for _ in 0..2 {
            let e = arango.create_database("kb").await.unwrap_err();
            assert!(mark_write_was_refused(&e), "{e:#}");
        }
        assert!(!arango.has_database("kb"));
        arango.create_database("other_kb").await.unwrap();
        arango.allow_all();
        arango.create_database("kb").await.unwrap();
    }

    /// Ruling 38. A 5xx does not stop a removal, and it does not say that the
    /// mark is as it was: ArangoDB may have stored it before it failed.
    #[test]
    fn only_a_4xx_or_a_document_not_stored_leaves_the_mark_known() {
        let http = |status| {
            anyhow::Error::from(ArangoError::Http {
                status,
                message: "from the test".into(),
            })
        };
        let api = |status| {
            anyhow::Error::from(ArangoError::Api {
                status,
                error_num: 1,
                message: "from the test".into(),
                body: Value::Null,
            })
        };
        let no_answer = || anyhow::Error::from(ArangoError::Request("timeout".into()));
        let mut cases = vec![
            ("not stored", MarkNotStored.into(), true, true),
            ("no answer", no_answer(), false, false),
            ("anything else", anyhow!("anything else"), false, false),
        ];
        for (status, refused, unwritten) in [
            (400, true, true),
            (404, true, true),
            (409, true, true),
            (500, true, false),
            (502, true, false),
            (504, true, false),
            (503, false, false),
        ] {
            cases.push(("http", http(status), refused, unwritten));
            cases.push(("api", api(status), refused, unwritten));
        }
        for (what, e, refused, unwritten) in cases {
            let e = e.context("the mark");
            assert_eq!(mark_write_was_refused(&e), refused, "{what}: {e:#}");
            assert_eq!(mark_is_known_unwritten(&e), unwritten, "{what}: {e:#}");
        }
    }

    /// Only ArangoDB's own answer counts. After any other failure the write may
    /// have been stored, or a later one may be.
    #[test]
    fn a_refused_mark_write_is_told_from_one_without_an_answer() {
        let refused = |e: anyhow::Error| mark_write_was_refused(&e.context("the mark"));
        let http = |status| ArangoError::Http {
            status,
            message: "from the test".into(),
        };
        let api = ArangoError::Api {
            status: 400,
            error_num: 1620,
            message: "schema violation".into(),
            body: Value::Null,
        };
        assert!(refused(api.into()));
        assert!(refused(http(403).into()) && refused(http(500).into()));
        assert!(!refused(http(503).into()));
        assert!(!refused(ArangoError::Request("timeout".into()).into()));
        assert!(!refused(anyhow!("anything else")));
        // Refused here, before anything was sent (s37): the run must stop.
        for unsent in [
            || name_segment("collection name", "a/b").unwrap_err(),
            || ArangoError::Request("invalid URI: from the test".into()),
            || ArangoError::Config("the configured database name".into()),
        ] {
            assert!(!refused(unsent().into()), "{:?}", unsent());
            assert!(!name_is_taken(&unsent().into()), "{:?}", unsent());
            assert!(!mark_is_invalid(&unsent().into()), "{:?}", unsent());
            assert!(!unsent().is_not_found(), "{:?}", unsent());
        }
    }

    // ── one contract, two backends ─────────────────────────────────

    struct Names {
        account: String,
        service: String,
        database: String,
        other: String,
        /// A database that is never made.
        gone: String,
    }

    fn mark(owner: &str) -> Mark {
        Mark {
            setup_id: "0123abcd".into(),
            owner: Some(owner.into()),
            made_at: "2026-12-24T00:00:00Z".into(),
        }
    }

    fn holds_nothing(grants: &BTreeMap<String, Grant>) -> bool {
        grants
            .values()
            .all(|g| matches!(g, Grant::Unset | Grant::None))
    }

    /// Every fact about ArangoDB that a test against [`FakeArango`] may lean
    /// on. It runs against the fake and against the server, so a difference
    /// between the two fails here (s35).
    async fn walk<B: UserBackend>(arango: &B, names: &Names) {
        let Names {
            account,
            service,
            database,
            other,
            gone,
        } = names;
        let (first, second) = (
            Password::new("fake-pw-first"),
            Password::new("fake-pw-second"),
        );
        let schema = schema_apply::parse(SCHEMA).unwrap();

        // Nothing is there yet, and nothing can be done to what is not there.
        assert!(!arango.account_exists(account).await.unwrap());
        assert!(!arango.database_exists(database).await.unwrap());
        assert!(!arango.delete_account(account).await.unwrap());
        assert!(arango.explicit_grants(account).await.is_err());
        assert!(
            arango
                .set_grant(account, "_system", Grant::None)
                .await
                .is_err()
        );
        assert!(arango.set_password(account, &first).await.is_err());
        assert!(
            !arango
                .login_works(account, &first, "_system")
                .await
                .unwrap()
        );
        assert_eq!(arango.read_mark(gone).await.unwrap(), None);
        assert!(arango.write_mark(gone, &mark(account)).await.is_err());
        assert!(arango.apply_schema(gone, &schema).await.is_err());

        // Making a thing twice fails the second time.
        arango.create_account(account, &first).await.unwrap();
        assert!(arango.account_exists(account).await.unwrap());
        assert!(arango.create_account(account, &second).await.is_err());
        arango.create_database(database).await.unwrap();
        let taken = arango.create_database(database).await.unwrap_err();
        assert!(name_is_taken(&taken), "{taken:#}");
        arango.create_database(other).await.unwrap();
        for name in [database.as_str(), other, "_system"] {
            assert!(arango.database_exists(name).await.unwrap(), "{name}");
        }
        assert!(!arango.database_exists(gone).await.unwrap());
        // Each database has an id of its own, and keeps it.
        let id = arango.database_id(database).await.unwrap();
        assert!(!id.is_empty());
        assert_eq!(arango.database_id(database).await.unwrap(), id);
        assert_ne!(arango.database_id(other).await.unwrap(), id);
        assert!(arango.database_id(gone).await.is_err());

        // A new account holds nothing, and the listing names what is unset.
        let fresh = arango.explicit_grants(account).await.unwrap();
        assert!(holds_nothing(&fresh), "{fresh:?}");
        assert_eq!(fresh[database], Grant::Unset);
        assert_eq!(fresh[other], Grant::Unset);
        assert!(!arango.login_works(account, &first, database).await.unwrap());

        for grant in [Grant::Ro, Grant::None, Grant::Rw] {
            arango.set_grant(account, database, grant).await.unwrap();
            let grants = arango.explicit_grants(account).await.unwrap();
            assert_eq!(grants[database], grant);
            assert_eq!(grants[other], Grant::Unset);
            assert_eq!(
                arango.login_works(account, &first, database).await.unwrap(),
                grant != Grant::None,
                "login with {grant}"
            );
        }
        assert!(
            arango
                .set_grant(account, database, Grant::Unset)
                .await
                .is_err()
        );
        arango.set_grant(account, other, Grant::Ro).await.unwrap();
        arango.clear_grant(account, other).await.unwrap();
        let cleared = arango.explicit_grants(account).await.unwrap();
        assert_eq!(cleared[other], Grant::Unset);
        assert_eq!(cleared[database], Grant::Rw);
        // The second create_account above did not change the password.
        assert!(
            !arango
                .login_works(account, &second, database)
                .await
                .unwrap()
        );
        assert!(!arango.login_works(account, &first, other).await.unwrap());
        assert!(!arango.login_works(account, &first, gone).await.unwrap());

        // The default grant has the name `*`.
        for grant in [Grant::Ro, Grant::None] {
            arango.set_grant(account, "*", grant).await.unwrap();
            assert_eq!(arango.explicit_grants(account).await.unwrap()["*"], grant);
        }

        // A new password keeps the grants.
        arango
            .set_grant(account, "_system", Grant::None)
            .await
            .unwrap();
        let before = arango.explicit_grants(account).await.unwrap();
        assert_eq!(before["_system"], Grant::None);
        arango.set_password(account, &second).await.unwrap();
        assert_eq!(arango.explicit_grants(account).await.unwrap(), before);
        assert!(
            arango
                .login_works(account, &second, database)
                .await
                .unwrap()
        );
        // How soon the old one stops is not documented, so this waits a little.
        let mut tries = 0;
        while arango.login_works(account, &first, database).await.unwrap() {
            tries += 1;
            assert!(tries < 100, "the old password still works");
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }

        // The shared account: `rw` on `_system` reaches a database that it has
        // no entry for, and an explicit `none` stops that (g7).
        arango.create_account(service, &first).await.unwrap();
        arango
            .set_grant(service, "_system", Grant::Rw)
            .await
            .unwrap();
        assert!(arango.login_works(service, &first, database).await.unwrap());
        assert_eq!(
            grant_differences(arango, account, Some(database), service)
                .await
                .unwrap(),
            [format!(
                "'{service}' holds unset on '{database}', expected an explicit none"
            )]
        );
        arango
            .set_grant(service, database, Grant::None)
            .await
            .unwrap();
        assert!(!arango.login_works(service, &first, database).await.unwrap());
        assert!(
            grant_differences(arango, account, Some(database), service)
                .await
                .unwrap()
                .is_empty()
        );

        // One mark, and the newer one wins.
        assert_eq!(arango.read_mark(database).await.unwrap(), None);
        for owner in [Some(account.clone()), Some(service.clone()), None] {
            let mark = Mark {
                owner,
                ..mark(account)
            };
            arango.write_mark(database, &mark).await.unwrap();
            assert_eq!(arango.read_mark(database).await.unwrap(), Some(mark));
        }
        assert_eq!(arango.read_mark(other).await.unwrap(), None);

        // The second run is what a stopped `add` does.
        arango.apply_schema(database, &schema).await.unwrap();
        arango.apply_schema(database, &schema).await.unwrap();
        assert!(arango.read_mark(database).await.unwrap().is_some());
        assert_eq!(arango.database_id(database).await.unwrap(), id);

        // The grants go with the account. The database and its mark stay.
        assert!(arango.delete_account(account).await.unwrap());
        assert!(!arango.account_exists(account).await.unwrap());
        assert!(!arango.delete_account(account).await.unwrap());
        assert!(
            !arango
                .login_works(account, &second, database)
                .await
                .unwrap()
        );
        assert!(arango.read_mark(database).await.unwrap().is_some());
        arango.create_account(account, &first).await.unwrap();
        let again = arango.explicit_grants(account).await.unwrap();
        assert!(holds_nothing(&again), "{again:?}");
        assert_eq!(again[database], Grant::Unset);
        assert_eq!(again["_system"], fresh["_system"]);
        assert!(!arango.login_works(account, &first, database).await.unwrap());
    }

    /// Run the walk, and show that it left no method of the trait out and that
    /// the log holds no password.
    async fn walk_every_method<B: UserBackend>(arango: &Counted<B>, names: &Names) {
        walk(arango, names).await;
        let calls = arango.calls();
        for method in METHODS {
            assert!(
                calls.iter().any(|c| c.split(' ').next() == Some(method)),
                "the walk never called {method}"
            );
        }
        assert!(!calls.concat().contains("fake-pw"));
        // After the check above, which these calls must not satisfy.
        assert_refused(&empty_name_answers(arango).await);
    }

    /// Call every method that takes a name with an empty one. Each row is the
    /// call, the error it must give, and the error it gave.
    async fn empty_name_answers<B: UserBackend>(
        arango: &B,
    ) -> Vec<(&'static str, &'static str, Option<String>)> {
        const ACCOUNT: &str = "the account name is empty";
        const DATABASE: &str = "the database name is empty";
        fn error<T>(result: Result<T>) -> Option<String> {
            result.err().map(|e| format!("{e:#}"))
        }
        let password = Password::new("fake-pw-empty");
        let schema = schema_apply::parse(SCHEMA).unwrap();
        let mark = mark("laptop");
        vec![
            (
                "account_exists",
                ACCOUNT,
                error(arango.account_exists("").await),
            ),
            (
                "create_account",
                ACCOUNT,
                error(arango.create_account("", &password).await),
            ),
            (
                "set_password",
                ACCOUNT,
                error(arango.set_password("", &password).await),
            ),
            (
                "delete_account",
                ACCOUNT,
                error(arango.delete_account("").await),
            ),
            (
                "database_exists",
                DATABASE,
                error(arango.database_exists("").await),
            ),
            (
                "create_database",
                DATABASE,
                error(arango.create_database("").await),
            ),
            ("database_id", DATABASE, error(arango.database_id("").await)),
            (
                "apply_schema",
                DATABASE,
                error(arango.apply_schema("", &schema).await),
            ),
            ("read_mark", DATABASE, error(arango.read_mark("").await)),
            (
                "write_mark",
                DATABASE,
                error(arango.write_mark("", &mark).await),
            ),
            (
                "set_grant, account",
                ACCOUNT,
                error(arango.set_grant("", "kb", Grant::None).await),
            ),
            (
                "set_grant, database",
                DATABASE,
                error(arango.set_grant("laptop", "", Grant::None).await),
            ),
            (
                "clear_grant, account",
                ACCOUNT,
                error(arango.clear_grant("", "kb").await),
            ),
            (
                "clear_grant, database",
                DATABASE,
                error(arango.clear_grant("laptop", "").await),
            ),
            (
                "explicit_grants",
                ACCOUNT,
                error(arango.explicit_grants("").await),
            ),
            (
                "login_works, account",
                ACCOUNT,
                error(arango.login_works("", &password, "kb").await),
            ),
            (
                "login_works, database",
                DATABASE,
                error(arango.login_works("laptop", &password, "").await),
            ),
        ]
    }

    fn assert_refused(answers: &[(&str, &str, Option<String>)]) {
        for (call, want, got) in answers {
            assert_eq!(got.as_deref(), Some(*want), "{call}");
        }
    }

    #[tokio::test]
    async fn the_fake_passes_the_contract_walk() {
        let names = Names {
            account: "laptop".into(),
            service: "svc".into(),
            database: "laptop_kb".into(),
            other: "other_kb".into(),
            gone: "gone_kb".into(),
        };
        let arango = Counted::new(FakeArango::new());
        walk_every_method(&arango, &names).await;
        assert!(arango.schema_applied("laptop_kb") && !arango.schema_applied("other_kb"));
    }

    #[tokio::test]
    async fn server_contract_every_backend_call() {
        with_auth_server("contract", |fx| async move {
            let config = HadesConfig::default();
            // No `unwrap_err`: it would need `Debug` on `RootArango`.
            let wrong = Password::new("fake-pw-wrong-root");
            let refused = RootArango::connect(&config, &fx.socket, wrong).await.err();
            let m = format!("{:#}", refused.expect("a wrong root password is refused"));
            assert!(
                m.contains("ArangoDB refused the root login on") && !m.contains("fake-pw"),
                "{m}"
            );

            let password = Password::new(fx.root_password.clone());
            let arango = RootArango::connect(&config, &fx.socket, password)
                .await
                .unwrap();
            let names = Names {
                account: fx.name("a"),
                service: fx.name("svc"),
                database: fx.name("kb"),
                other: fx.name("other"),
                gone: fx.name("gone"),
            };
            walk_every_method(&Counted::new(arango), &names).await;

            // What only the server can show.
            let root = fx.client("root", &fx.root_password, &names.database);
            let meta = root.get("document/hades_schema/meta").await.unwrap();
            assert!(
                !meta["relation_order"].as_array().unwrap().is_empty(),
                "{meta}"
            );
            let marks = collection_segment(MARK_COLLECTION).unwrap();
            let count = root
                .get(&format!("collection/{marks}/count"))
                .await
                .unwrap();
            assert_eq!(count["count"], 1, "one mark after three writes");
            let listed = root.get("collection").await.unwrap();
            let collections: Vec<&str> = listed["result"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|c| c["name"].as_str())
                .collect();
            assert!(collections.contains(&MARK_COLLECTION), "{collections:?}");
            for ledger in ["hades_setup", "hades_workspace"] {
                assert!(!collections.contains(&ledger), "{collections:?}");
            }
        })
        .await;
    }

    /// A stand-in for the shared account: `rw` on `_system`.
    async fn shared<B: UserBackend>(arango: &B, account: &str, password: &Password) {
        arango.create_account(account, password).await.unwrap();
        arango
            .set_grant(account, "_system", Grant::Rw)
            .await
            .unwrap();
    }

    /// `hades user add` shuts the shared account out of a database before it
    /// makes it. That rests on these answers (s35 Ruling 15).
    async fn grant_before_database<B: UserBackend>(arango: &B, svc: &str, pre: &str, plain: &str) {
        let password = Password::new("fake-pw-svc");
        shared(arango, svc, &password).await;
        arango.set_grant(svc, pre, Grant::None).await.unwrap();
        // The listing holds only databases that exist, so it cannot show this.
        let before = arango.explicit_grants(svc).await.unwrap();
        assert_eq!(before.get(pre), None);
        arango.create_database(pre).await.unwrap();
        let after = arango.explicit_grants(svc).await.unwrap();
        assert_eq!(after[pre], Grant::None);
        assert!(!arango.login_works(svc, &password, pre).await.unwrap());
        // Without the grant the account gets in, so the grant is what stops it.
        arango.create_database(plain).await.unwrap();
        assert!(arango.login_works(svc, &password, plain).await.unwrap());
    }

    #[tokio::test]
    async fn the_fake_keeps_a_grant_set_before_its_database_exists() {
        grant_before_database(&FakeArango::new(), "svc", "pre_kb", "plain_kb").await;
    }

    #[tokio::test]
    async fn server_a_grant_set_before_its_database_exists() {
        with_auth_server("pregrant", |fx| async move {
            let arango = as_root(&fx).await;
            let (svc, pre, plain) = (fx.name("svc"), fx.name("pre"), fx.name("plain"));
            grant_before_database(&arango, &svc, &pre, &plain).await;
        })
        .await;
    }

    /// `remove` and `transfer` shut out an account that gets in through `*` with
    /// an explicit `none` on the one database. That rests on these answers (s35).
    async fn none_beats_the_default<B: UserBackend>(arango: &B, account: &str, dbs: [&str; 2]) {
        let password = Password::new("fake-pw-default");
        arango.create_account(account, &password).await.unwrap();
        for database in dbs {
            arango.create_database(database).await.unwrap();
        }
        let [closed, open] = dbs;
        arango.set_grant(account, "*", Grant::Rw).await.unwrap();
        for database in dbs {
            let reached = arango.login_works(account, &password, database).await;
            assert!(reached.unwrap(), "`*` does not open '{database}'");
        }
        let set = arango.set_grant(account, closed, Grant::None).await;
        set.unwrap();
        let reached = arango.login_works(account, &password, closed).await;
        assert!(!reached.unwrap(), "`none` does not close '{closed}'");
        // Only that one: the default grant is as it was.
        let reached = arango.login_works(account, &password, open).await;
        assert!(reached.unwrap(), "'{open}' is closed too");
        let grants = arango.explicit_grants(account).await.unwrap();
        assert_eq!(holds(&grants, "*"), Grant::Rw);
        assert_eq!(holds(&grants, closed), Grant::None);
        assert_eq!(holds(&grants, open), Grant::Unset);
    }

    #[tokio::test]
    async fn the_fake_lets_an_explicit_none_win_over_the_default() {
        none_beats_the_default(&FakeArango::new(), "reader", ["closed_kb", "open_kb"]).await;
    }

    #[tokio::test]
    async fn server_an_explicit_none_wins_over_the_default_grant() {
        with_auth_server("nonewins", |fx| async move {
            let arango = as_root(&fx).await;
            let (closed, open) = (fx.name("closed"), fx.name("open"));
            none_beats_the_default(&arango, &fx.name("u"), [&closed, &open]).await;
        })
        .await;
    }

    /// What ArangoDB answered: `ok`, `refused` for a 401 or a 403, and the kind,
    /// status and error number of anything else. No spaces and no message text.
    fn answer(result: Result<Value, ArangoError>) -> String {
        match result {
            Ok(_) => "ok".into(),
            Err(
                ArangoError::Api {
                    status: 401 | 403, ..
                }
                | ArangoError::Http {
                    status: 401 | 403, ..
                },
            ) => "refused".into(),
            Err(e) => {
                let kind = e.kind();
                match e {
                    ArangoError::Api {
                        status, error_num, ..
                    } => format!("{kind:?}:{status}:{error_num}"),
                    ArangoError::Http { status, .. } => format!("{kind:?}:{status}"),
                    _ => format!("{kind:?}"),
                }
            }
        }
    }

    /// The answers for one pair of grants on `_system` and `*`, as text.
    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    struct Probe {
        reported: String,
        listed: String,
        /// The list of collections, then the document.
        read: [String; 2],
        /// A document into root's collection, then a new collection.
        write: [String; 2],
        code: String,
        /// How often the answers were asked for until they stood still.
        asked: usize,
    }

    fn probe_line(system: Grant, every: Grant, before: &Probe, after: &Probe) -> String {
        format!(
            "PROBE reach: _system={system} *={every} | reported={} listed={} read={} write={} \
             code={} | after none: reported={} read={} | asked={}+{}",
            before.reported,
            before.listed,
            before.read.join("/"),
            before.write.join("/"),
            before.code,
            after.reported,
            after.read.join("/"),
            before.asked,
            after.asked,
        )
    }

    #[test]
    fn a_probe_line_holds_every_answer_in_one_form() {
        let pair = |first: &str, second: &str| [first.to_string(), second.to_string()];
        let before = Probe {
            reported: "ro".into(),
            listed: "unset".into(),
            read: pair("ok", "ok"),
            write: pair("refused", "NotFound:404:1203"),
            code: "system:ro".into(),
            asked: 2,
        };
        let after = Probe {
            reported: "none".into(),
            read: pair("refused", "refused"),
            asked: 1,
            ..Probe::default()
        };
        assert_eq!(
            probe_line(Grant::Ro, Grant::None, &before, &after),
            "PROBE reach: _system=ro *=none | reported=ro listed=unset read=ok/ok \
             write=refused/NotFound:404:1203 code=system:ro | after none: reported=none \
             read=refused/refused | asked=2+1"
        );
        let failed = |status| ArangoError::Http {
            status,
            message: "x".into(),
        };
        for (status, want) in [(401, "refused"), (403, "refused"), (404, "NotFound:404")] {
            assert_eq!(answer(Err(failed(status))), want);
        }
        assert_eq!(answer(Ok(Value::Null)), "ok");
    }

    /// The rows and the columns of [`MEASURED`], in this order.
    const GRANTS: [Grant; 4] = [Grant::Unset, Grant::None, Grant::Ro, Grant::Rw];

    /// What ArangoDB 3.12 gives an account on a database where it has no grant
    /// of its own. A row for each grant on `_system`, a column for each on `*`.
    /// Measured on a server, and not derived from the code (s35).
    const MEASURED: [[Grant; 4]; 4] = [
        [Grant::None, Grant::None, Grant::Ro, Grant::Rw],
        [Grant::None, Grant::None, Grant::Ro, Grant::Rw],
        [Grant::Ro, Grant::Ro, Grant::Ro, Grant::Rw],
        [Grant::Rw, Grant::Rw, Grant::Rw, Grant::Rw],
    ];

    /// All sixteen: the grant on `_system`, the one on `*`, and the level.
    fn measured() -> impl Iterator<Item = (Grant, Grant, Grant)> {
        GRANTS.into_iter().zip(MEASURED).flat_map(|(system, row)| {
            let row = GRANTS.into_iter().zip(row);
            row.map(move |(every, level)| (system, every, level))
        })
    }

    /// `none`, or the kind of the grant and its level.
    fn reach_text(reach: Option<Reach>) -> String {
        match reach {
            None => "none".into(),
            Some(Reach::Own(grant)) => format!("own:{grant}"),
            Some(Reach::Default(grant)) => format!("default:{grant}"),
            Some(Reach::System(grant)) => format!("system:{grant}"),
        }
    }

    /// The level in a [`reach_text`].
    fn level_of(text: &str) -> &str {
        text.rsplit(':').next().unwrap()
    }

    #[test]
    fn the_rule_gives_what_arangodb_gives() {
        let mut wrong = Vec::new();
        for (system, every, level) in measured() {
            let mut grants = BTreeMap::from([
                (SYSTEM.to_string(), system),
                (EVERY_DATABASE.to_string(), every),
            ]);
            let got = reach_text(reach(&grants, "kb"));
            if level_of(&got) != level.to_string() {
                wrong.push(format!("_system={system} *={every}: {got}, not {level}"));
            }
            grants.insert("kb".into(), Grant::None);
            assert_eq!(reach(&grants, "kb"), None, "_system={system} *={every}");
            // A grant of its own decides alone, also a lower one.
            grants.insert("kb".into(), Grant::Ro);
            assert_eq!(reach(&grants, "kb"), Some(Reach::Own(Grant::Ro)));
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        // The one on `*` is named when both give the same.
        for grant in [Grant::Ro, Grant::Rw] {
            let same = access(Grant::Unset, grant, grant);
            assert_eq!(same, Some(Reach::Default(grant)));
        }
    }

    /// Whether the server's answers are the ones of the table, and the rule of
    /// the command gives the same level as the server reports.
    fn agrees(level: Grant, before: &Probe, after: &Probe) -> bool {
        let all = |answers: &[String; 2], allowed: bool| {
            let want = if allowed { "ok" } else { "refused" };
            answers.iter().all(|answer| answer == want)
        };
        before.reported == level.to_string()
            && before.listed == "unset"
            && all(&before.read, gives_access(level))
            && all(&before.write, level == Grant::Rw)
            && level_of(&before.code) == before.reported
            && closed(after)
    }

    /// Whether the explicit `none` closed the database.
    fn closed(after: &Probe) -> bool {
        after.reported == "none" && after.read.iter().all(|read| read == "refused")
    }

    #[test]
    fn an_answer_that_is_not_the_tables_is_found() {
        let pair = |answer: &str| [answer.to_string(), answer.to_string()];
        let before = Probe {
            reported: "ro".into(),
            listed: "unset".into(),
            read: pair("ok"),
            write: pair("refused"),
            code: "system:ro".into(),
            asked: 2,
        };
        let after = Probe {
            reported: "none".into(),
            read: pair("refused"),
            ..Probe::default()
        };
        assert!(agrees(Grant::Ro, &before, &after));
        for level in [Grant::None, Grant::Rw] {
            assert!(!agrees(level, &before, &after), "{level}");
        }
        let changes: [fn(&mut Probe, &mut Probe); 7] = [
            |before, _| before.reported = "rw".into(),
            |before, _| before.listed = "ro".into(),
            |before, _| before.read[1] = "refused".into(),
            |before, _| before.write[0] = "ok".into(),
            |before, _| before.code = "none".into(),
            |_, after| after.reported = "ro".into(),
            |_, after| after.read[0] = "ok".into(),
        ];
        for (n, change) in changes.into_iter().enumerate() {
            let (mut before, mut after) = (before.clone(), after.clone());
            change(&mut before, &mut after);
            assert!(!agrees(Grant::Ro, &before, &after), "change {n}");
        }
    }

    /// Root's collection in the probed database, and its one document.
    const PROBED: (&str, &str) = ("notes", "one");

    /// Ask once. `write` stays empty.
    async fn probe_reads(
        fx: &AuthServer,
        arango: &RootArango,
        account: &str,
        password: &str,
        database: &str,
    ) -> Probe {
        let path = grant_path(account, database).unwrap();
        let reported = match fx.root().get(&path).await {
            Ok(found) => found["result"]
                .as_str()
                .map_or_else(|| found["result"].to_string(), str::to_owned),
            Err(e) => answer(Err(e)),
        };
        let (listed, code) = match arango.explicit_grants(account).await {
            Ok(grants) => (
                holds(&grants, database).to_string(),
                reach_text(reach(&grants, database)),
            ),
            Err(_) => ("error".into(), "error".into()),
        };
        let client = fx.client(account, password, database);
        let document = format!("document/{}/{}", PROBED.0, PROBED.1);
        Probe {
            reported,
            listed,
            read: [
                answer(client.get("collection").await),
                answer(client.get(&document).await),
            ],
            code,
            ..Probe::default()
        }
    }

    /// Ask until `settled` accepts an answer and the one before it, for about
    /// two seconds at most. The last answer counts, settled or not.
    async fn probe_until(
        ask: impl AsyncFn() -> Probe,
        settled: impl Fn(Option<&Probe>, &Probe) -> bool,
    ) -> Probe {
        let (mut asked, mut last) = (0, None);
        loop {
            asked += 1;
            let now = ask().await;
            if settled(last.as_ref(), &now) || asked == 20 {
                return Probe { asked, ..now };
            }
            last = Some(now);
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }

    /// What an account without a grant of its own on a database reaches there,
    /// for every pair of grants on `_system` and `*`: the answers of
    /// [`MEASURED`], and [`reach`] gives the same.
    ///
    /// Then `remove` and `transfer` send an explicit `none` on the database, and
    /// that closes it for all sixteen (s35).
    #[tokio::test]
    async fn server_what_an_account_reaches_without_its_own_grant() {
        with_auth_server("reach", |fx| async move {
            const PASSWORD: &str = "fake-pw-reach";
            let arango = as_root(&fx).await;
            let database = fx.name("kb");
            arango.create_database(&database).await.unwrap();
            let root = fx.client("root", &fx.root_password, &database);
            let (collection, key) = PROBED;
            let into = format!("document/{collection}");
            root.post("collection", &json!({ "name": collection }))
                .await
                .unwrap();
            root.post(&into, &json!({ "_key": key })).await.unwrap();

            let (mut lines, mut wrong) = (Vec::new(), Vec::new());
            for (n, (system, every, level)) in measured().enumerate() {
                // A fresh account for each pair, so that no state carries over.
                let account = fx.name(&format!("u{n}"));
                let answers: Result<(Probe, Probe)> = async {
                    let password = Password::new(PASSWORD);
                    arango.create_account(&account, &password).await?;
                    for (on, grant) in [(SYSTEM, system), (EVERY_DATABASE, every)] {
                        if grant != Grant::Unset {
                            arango.set_grant(&account, on, grant).await?;
                        }
                    }
                    let ask = || probe_reads(&fx, &arango, &account, PASSWORD, &database);
                    // Two in a row that are the same count. It does not wait for
                    // the answer of the table, which would hide a late one.
                    let mut before = probe_until(&ask, |last, now| last == Some(now)).await;
                    // After the reads. ArangoDB may give the account a grant on
                    // a collection that it makes, so that comes last.
                    let client = fx.client(&account, PASSWORD, &database);
                    let made = json!({ "name": format!("made{n}") });
                    before.write = [
                        answer(client.post(&into, &json!({ "by": n })).await),
                        answer(client.post("collection", &made).await),
                    ];
                    // The call that `remove` and `transfer` make.
                    let none = arango.set_grant(&account, &database, Grant::None);
                    none.await?;
                    let after = probe_until(&ask, |_, now| closed(now)).await;
                    Ok((before, after))
                }
                .await;
                // A failed request of the setup must not lose the other lines.
                let (line, right) = match answers {
                    Ok((before, after)) => (
                        probe_line(system, every, &before, &after),
                        agrees(level, &before, &after),
                    ),
                    Err(e) => (
                        format!("PROBE reach: _system={system} *={every} | not measured: {e:#}"),
                        false,
                    ),
                };
                if !right {
                    wrong.push(format!("{line} | expected {level}"));
                }
                lines.push(line);
            }
            // Test output that is read in the CI log. It starts on a new line,
            // because the test's name stands on this one.
            eprintln!("\n{}", lines.join("\n"));
            assert_eq!(lines.len(), 16);
            assert!(wrong.is_empty(), "not as in the table: {wrong:#?}");
        })
        .await;
    }

    async fn as_root(fx: &AuthServer) -> RootArango {
        let root = Password::new(fx.root_password.clone());
        RootArango::connect(&HadesConfig::default(), &fx.socket, root)
            .await
            .unwrap()
    }

    /// Whether a grant on a database that does not exist can be taken back. A
    /// setup that stopped between the two leaves one, and `hades user remove`
    /// must clear it (s35 Task 5). An error is an observation here, so that the
    /// line holds every answer.
    async fn clear_before_database<B: UserBackend>(arango: &B, svc: &str, name: &str) -> String {
        fn text<T: fmt::Display>(result: Result<T>) -> String {
            result.map_or_else(|e| format!("error: {e:#}"), |value| value.to_string())
        }
        let password = Password::new("fake-pw-svc");
        shared(arango, svc, &password).await;
        arango.set_grant(svc, name, Grant::None).await.unwrap();
        let clear = text(arango.clear_grant(svc, name).await.map(|()| "ok"));
        // What a second `hades user remove` does.
        let again = text(arango.clear_grant(svc, name).await.map(|()| "ok"));
        arango.create_database(name).await.unwrap();
        let after = text(arango.explicit_grants(svc).await.map(|g| holds(&g, name)));
        let login = text(arango.login_works(svc, &password, name).await);
        format!(
            "PROBE cleargrant: clear={clear}; clear_again={again}; after={after}; login={login}"
        )
    }

    const CLEARED: &str = "PROBE cleargrant: clear=ok; clear_again=ok; after=unset; login=true";

    #[tokio::test]
    async fn the_fake_clears_a_grant_before_its_database_exists() {
        let line = clear_before_database(&FakeArango::new(), "svc", "pre_kb").await;
        assert_eq!(line, CLEARED);
    }

    /// The assertion is a hope until CI has run it. If it fails there, the line
    /// holds the server's answers, and this test and the fake are rewritten.
    #[tokio::test]
    async fn server_a_grant_cleared_before_its_database_exists() {
        with_auth_server("cleargr", |fx| async move {
            let arango = as_root(&fx).await;
            let line = clear_before_database(&arango, &fx.name("svc"), &fx.name("pre")).await;
            // Test output that is read in the CI log, like the skip line.
            eprintln!("{line}");
            assert_eq!(line, CLEARED);
        })
        .await;
    }

    // ── the requests, without a server ─────────────────────────────

    /// Answers each request on a Unix socket with the next reply, and keeps
    /// `METHOD /path` and the body of each.
    struct Scripted {
        socket: PathBuf,
        seen: std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>>,
        task: tokio::task::JoinHandle<()>,
        _dir: tempfile::TempDir,
    }

    impl Drop for Scripted {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl Scripted {
        fn new(replies: Vec<(u16, Value)>) -> Self {
            use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

            let dir = tempfile::tempdir().unwrap();
            let socket = dir.path().join("arango.sock");
            let listener = tokio::net::UnixListener::bind(&socket).unwrap();
            let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let log = seen.clone();
            let task = tokio::spawn(async move {
                for (status, reply) in replies {
                    let (stream, _) = listener.accept().await.unwrap();
                    let mut stream = BufReader::new(stream);
                    let (mut request, mut length) = (String::new(), 0);
                    loop {
                        let mut line = String::new();
                        stream.read_line(&mut line).await.unwrap();
                        let line = line.trim_end();
                        if line.is_empty() {
                            break;
                        }
                        if request.is_empty() {
                            request = line.trim_end_matches(" HTTP/1.1").to_owned();
                        }
                        if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                            length = n.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0; length];
                    stream.read_exact(&mut body).await.unwrap();
                    // Null for no body, and for the NDJSON of an import with
                    // more than one line.
                    let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    log.lock().unwrap().push((request, body));
                    let reply = reply.to_string();
                    let wire = format!(
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                    stream.write_all(wire.as_bytes()).await.unwrap();
                }
            });
            Self {
                socket,
                seen,
                task,
                _dir: dir,
            }
        }

        fn seen(&self) -> Vec<(String, Value)> {
            self.seen.lock().unwrap().clone()
        }

        async fn connect(&self) -> Result<RootArango> {
            let password = Password::new("fake-pw-root");
            RootArango::connect(&HadesConfig::default(), &self.socket, password).await
        }
    }

    fn ok() -> (u16, Value) {
        (200, json!({"error": false, "code": 200}))
    }

    fn error(status: u16) -> (u16, Value) {
        (
            status,
            json!({"error": true, "code": status, "errorNum": 1, "errorMessage": "scripted"}),
        )
    }

    #[tokio::test]
    async fn root_sends_the_documented_requests() {
        let server = Scripted::new(vec![ok(); 9]);
        let arango = server.connect().await.unwrap();
        let password = Password::new("fake-pw-laptop");
        arango.create_account("laptop", &password).await.unwrap();
        arango.set_password("laptop", &password).await.unwrap();
        arango.create_database("laptop_kb").await.unwrap();
        arango
            .set_grant("laptop", "laptop_kb", Grant::Rw)
            .await
            .unwrap();
        arango.clear_grant("laptop", "laptop_kb").await.unwrap();
        // Refused here, so no request is sent for it.
        let unset = arango.set_grant("laptop", "laptop_kb", Grant::Unset).await;
        assert!(unset.is_err());
        // A name is one path segment, whatever is in it.
        assert!(arango.account_exists("a?database b").await.unwrap());
        assert!(arango.delete_account("laptop").await.unwrap());
        assert!(
            arango
                .login_works("laptop", &password, "laptop_kb")
                .await
                .unwrap()
        );
        let api = |line: &str| line.replacen(' ', " /_db/_system/_api/", 1);
        assert_eq!(
            server.seen(),
            [
                (api("GET user/root"), Value::Null),
                (
                    api("POST user"),
                    json!({"user": "laptop", "passwd": "fake-pw-laptop", "active": true})
                ),
                (
                    api("PATCH user/laptop"),
                    json!({"passwd": "fake-pw-laptop"})
                ),
                (api("POST database"), json!({"name": "laptop_kb"})),
                (
                    api("PUT user/laptop/database/laptop_kb"),
                    json!({"grant": "rw"})
                ),
                (api("DELETE user/laptop/database/laptop_kb"), Value::Null),
                (api("GET user/a%3Fdatabase%20b"), Value::Null),
                (api("DELETE user/laptop"), Value::Null),
                (
                    "GET /_db/laptop_kb/_api/collection".to_string(),
                    Value::Null
                ),
            ]
        );
    }

    #[tokio::test]
    async fn an_empty_name_sends_no_request() {
        // More replies than are needed, so a request that does leave is
        // answered and recorded.
        let server = Scripted::new(vec![ok(); 30]);
        let arango = server.connect().await.unwrap();
        let answers = empty_name_answers(&arango).await;
        let sent: Vec<String> = server.seen().into_iter().map(|(line, _)| line).collect();
        assert_eq!(sent, ["GET /_db/_system/_api/user/root"], "only the login");
        assert_refused(&answers);
    }

    /// s37: each call that puts a name into a path refuses one that would leave
    /// its place there, before a request is sent. The replies are there as in
    /// the test above. A call that is wrong does not hide the ones after it.
    #[tokio::test]
    async fn a_name_that_would_change_the_path_sends_no_request() {
        let server = Scripted::new(vec![ok(); 80]);
        let arango = server.connect().await.unwrap();
        let password = Password::new("fake-pw-laptop");
        let schema = schema_apply::parse(SCHEMA).unwrap();
        let mark = mark("laptop");
        let mut wrong = Vec::new();
        for bad in ["../../_api/version", "a/b", "..", ".", "a\nb"] {
            let answers = [
                ("account_exists", arango.account_exists(bad).await.err()),
                (
                    "set_password",
                    arango.set_password(bad, &password).await.err(),
                ),
                ("delete_account", arango.delete_account(bad).await.err()),
                (
                    "set_grant, account",
                    arango.set_grant(bad, "kb", Grant::None).await.err(),
                ),
                (
                    "set_grant, database",
                    arango.set_grant("laptop", bad, Grant::None).await.err(),
                ),
                (
                    "clear_grant, account",
                    arango.clear_grant(bad, "kb").await.err(),
                ),
                (
                    "clear_grant, database",
                    arango.clear_grant("laptop", bad).await.err(),
                ),
                ("explicit_grants", arango.explicit_grants(bad).await.err()),
                (
                    "login_works, database",
                    arango.login_works("laptop", &password, bad).await.err(),
                ),
                (
                    "apply_schema",
                    arango.apply_schema(bad, &schema).await.err(),
                ),
                ("database_id", arango.database_id(bad).await.err()),
                ("read_mark", arango.read_mark(bad).await.err()),
                ("write_mark", arango.write_mark(bad, &mark).await.err()),
            ];
            for (call, error) in answers {
                let refused = error.as_ref().is_some_and(|e| {
                    matches!(e.downcast_ref(), Some(ArangoError::InvalidSegment { .. }))
                        && !format!("{e:#}").contains('\n')
                });
                if !refused {
                    wrong.push(format!("{call} {bad:?}: {error:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "not refused:\n{}", wrong.join("\n"));
        let sent: Vec<String> = server.seen().into_iter().map(|(line, _)| line).collect();
        assert_eq!(sent, ["GET /_db/_system/_api/user/root"], "only the login");
    }

    /// s37: the client encodes the name of its database, so nothing here does.
    #[tokio::test]
    async fn a_name_is_encoded_once() {
        let server = Scripted::new(vec![ok(); 5]);
        let arango = server.connect().await.unwrap();
        let password = Password::new("fake-pw-laptop");
        let odd = "a b%";
        arango.clear_grant(odd, odd).await.unwrap();
        assert!(arango.login_works("laptop", &password, odd).await.unwrap());
        assert!(mark_is_invalid(&arango.read_mark(odd).await.unwrap_err()));
        let sent: Vec<String> = server.seen().into_iter().map(|(line, _)| line).collect();
        assert_eq!(
            sent[1..],
            [
                "DELETE /_db/_system/_api/user/a%20b%25/database/a%20b%25",
                "GET /_db/a%20b%25/_api/collection",
                "GET /_db/a%20b%25/_api/document/hades_user_mark/mark",
            ]
        );
    }

    #[tokio::test]
    async fn the_id_of_a_database_is_a_text_that_is_not_empty() {
        let current = |id: Value| {
            let result = json!({"name": "laptop_kb", "id": id, "isSystem": false});
            (200, json!({"error": false, "code": 200, "result": result}))
        };
        let server = Scripted::new(vec![
            ok(),
            current(json!("4711")),
            current(json!(4711)),
            current(json!("")),
            current(json!(1.5)),
            current(Value::Null),
            ok(),
            error(404),
        ]);
        let arango = server.connect().await.unwrap();
        for _ in 0..2 {
            assert_eq!(arango.database_id("laptop_kb").await.unwrap(), "4711");
        }
        for received in ["\"\"", "1.5", "null", "null"] {
            let e = arango.database_id("laptop_kb").await.unwrap_err();
            assert_eq!(
                format!("{e:#}"),
                format!(
                    "the id of database 'laptop_kb' could not be read: ArangoDB answered with \
                     {received} as its id"
                )
            );
        }
        // The database is gone.
        arango.database_id("laptop_kb").await.unwrap_err();
        let sent = server.seen().into_iter().skip(1);
        for (request, _) in sent {
            assert_eq!(request, "GET /_db/laptop_kb/_api/database/current");
        }
    }

    /// `e` in every format holds no password, as it is or in the header that
    /// carries it.
    fn assert_no_secret(e: &anyhow::Error) {
        use base64::Engine;

        let m = format!("{e} {e:#} {e:?} {e:#?}");
        assert!(!m.contains("fake-pw") && !m.contains("Basic "), "{m}");
        for login in ["root:fake-pw-root", "laptop:fake-pw-laptop"] {
            let encoded = base64::engine::general_purpose::STANDARD.encode(login);
            assert!(!m.contains(&encoded), "{m}");
        }
    }

    #[tokio::test]
    async fn a_refusal_names_the_socket_and_no_password() {
        let server = Scripted::new(vec![error(401)]);
        let e = server.connect().await.err().unwrap();
        assert_no_secret(&e);
        let m = format!("{e:#}");
        let socket = server.socket.display();
        assert!(
            m.contains(&format!("ArangoDB refused the root login on {socket}")),
            "{m}"
        );

        drop(server);
        let server = Scripted::new(vec![error(403)]);
        let e = server.connect().await.err().unwrap();
        assert_no_secret(&e);
        let m = format!("{e:#}");
        assert!(m.contains("as a HADES proxy does"), "{m}");

        // A proxy that lets the first read through still refuses the writes.
        let mut replies = vec![ok()];
        replies.extend(vec![error(403); 6]);
        let server = Scripted::new(replies);
        let arango = server.connect().await.unwrap();
        let password = Password::new("fake-pw-laptop");
        let errors = [
            arango.account_exists("laptop").await.unwrap_err(),
            arango
                .create_account("laptop", &password)
                .await
                .unwrap_err(),
            arango.set_password("laptop", &password).await.unwrap_err(),
            arango.delete_account("laptop").await.unwrap_err(),
            arango
                .set_grant("laptop", "kb", Grant::Rw)
                .await
                .unwrap_err(),
            arango.explicit_grants("laptop").await.unwrap_err(),
        ];
        let want = format!(
            "{} refused a request to /_api/user, as a HADES proxy does: \
             give ArangoDB's own socket",
            server.socket.display()
        );
        for e in errors {
            assert_no_secret(&e);
            let m = format!("{e:#}");
            assert!(m.contains(&want), "{m}");
        }
    }

    #[tokio::test]
    async fn a_mark_that_arangodb_did_not_store_is_an_error() {
        let refused = json!({"error": false, "created": 0, "updated": 0, "errors": 1, "empty": 0});
        let stored = json!({"error": false, "created": 1, "updated": 0, "errors": 0, "empty": 0});
        // 409: the collection is there from a run that stopped before the document.
        let server = Scripted::new(vec![
            ok(),
            error(409),
            (201, refused),
            error(409),
            (201, stored),
        ]);
        let arango = server.connect().await.unwrap();
        let mark = mark("laptop");
        let e = arango.write_mark("laptop_kb", &mark).await.unwrap_err();
        let m = format!("{e:#}");
        assert!(m.contains("laptop_kb"), "{m}");
        assert!(m.contains("ArangoDB did not store the document"), "{m}");
        assert!(mark_write_was_refused(&e));
        arango.write_mark("laptop_kb", &mark).await.unwrap();
        let (request, body) = server.seen().pop().unwrap();
        assert!(
            request.starts_with("POST /_db/laptop_kb/_api/import?collection=hades_user_mark&"),
            "{request}"
        );
        assert_eq!(
            body,
            json!({
                "_key": "mark", "format": "hades-user-database-v1", "made_by": "hades user add",
                "setup_id": "0123abcd", "owner": "laptop", "made_at": "2026-12-24T00:00:00Z",
            })
        );
    }
}

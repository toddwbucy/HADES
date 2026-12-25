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
use hades_core::db::segment::{collection_segment, name_segment};
use hades_core::db::{ArangoClient, ArangoError, ArangoErrorKind, ArangoPool, crud};
use hades_core::dispatch::{DaemonCommand, DbSchemaInitParams, dispatch};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use hades_core::workspace::{self, AgentAccess};
use serde_json::{Value, json};

/// Holds one document, [`MARK_KEY`], in each database `hades user` made.
pub const MARK_COLLECTION: &str = "hades_user_mark";
pub const MARK_KEY: &str = "mark";
pub const MARK_FORMAT: &str = "hades-user-database-v1";

/// ArangoDB's name for the grant on every database without its own.
const EVERY_DATABASE: &str = "*";
/// Its name for the grant on every collection of a database without its own.
const EVERY_COLLECTION: &str = "*";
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
    /// Every database by name, sorted.
    async fn databases(&self) -> Result<Vec<String>>;
    async fn database_exists(&self, database: &str) -> Result<bool>;
    async fn create_database(&self, database: &str) -> Result<()>;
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
    // Not called yet: it waits for `hades user list` (s35 Task 6).
    #[allow(dead_code)]
    async fn login_works(&self, account: &str, password: &Password, database: &str)
    -> Result<bool>;
    /// Make the workspace collections that are missing. Changes none that
    /// exists.
    // Not called yet: it waits for `hades user agent add` (g8 step 3, Task 4).
    #[allow(dead_code)]
    async fn make_workspace_store(&self, database: &str) -> Result<()>;
    /// ArangoDB refuses one for a collection that does not exist, except `*`.
    async fn set_collection_grant(
        &self,
        account: &str,
        database: &str,
        collection: &str,
        grant: Grant,
    ) -> Result<()>;
    /// The account's own grant on every collection of `database`, and on `*`.
    async fn collection_grants(
        &self,
        account: &str,
        database: &str,
    ) -> Result<BTreeMap<String, Grant>>;
    /// What the account gets on a collection of a database it has no entry for.
    async fn default_collection_grant(&self, account: &str) -> Result<Grant>;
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

/// The path of the grant of `account` on `collection` of `database`, checked as
/// [`user_path`] is. `*` is a name here as any other, and goes out as `%2A` (g8).
fn collection_grant_path(
    account: &str,
    database: &str,
    collection: &str,
) -> Result<String, ArangoError> {
    Ok(format!(
        "{}/{}",
        grant_path(account, database)?,
        collection_segment(collection)?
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

    async fn databases(&self) -> Result<Vec<String>> {
        // `result` is an array of names. The vendor promises no order.
        let listing = self
            .system
            .get("database")
            .await
            .context("ArangoDB's databases could not be listed")?;
        let mut names = listing["result"]
            .as_array()
            .and_then(|names| {
                names
                    .iter()
                    .map(|n| n.as_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| anyhow!("ArangoDB's list of databases has no array of names"))?;
        names.sort();
        Ok(names)
    }

    async fn database_exists(&self, database: &str) -> Result<bool> {
        need_name("database", database)?;
        Ok(self.databases().await?.iter().any(|name| name == database))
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
            dispatch(&pool, &self.config, seed)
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

    async fn make_workspace_store(&self, database: &str) -> Result<()> {
        need_name("database", database)?;
        workspace::ensure_collections(&self.pool(database)?)
            .await
            .with_context(|| {
                format!("the workspace collections of database '{database}' could not be made")
            })
    }

    async fn set_collection_grant(
        &self,
        account: &str,
        database: &str,
        collection: &str,
        grant: Grant,
    ) -> Result<()> {
        need_name("account", account)?;
        need_name("database", database)?;
        need_name("collection", collection)?;
        let target = format!("{database}/{collection}");
        refuse_unset(account, &target, grant)?;
        let path = collection_grant_path(account, database, collection)?;
        let body = json!({ "grant": grant.to_string() });
        self.user_api(self.system.put(&path, &body).await)
            .with_context(|| {
                format!("'{account}' could not be given {grant} on collection '{target}'")
            })?;
        Ok(())
    }

    async fn collection_grants(
        &self,
        account: &str,
        database: &str,
    ) -> Result<BTreeMap<String, Grant>> {
        need_name("account", account)?;
        need_name("database", database)?;
        // The listing of `explicit_grants`: only `full=true` tells a
        // collection's own grant from what the account gets there by default.
        let path = format!("{}/database?full=true", user_path(account)?);
        self.user_api(self.system.get(&path).await)
            .and_then(|listing| parse_collection_grants(&listing, database))
            .with_context(|| {
                format!(
                    "the collection grants of '{account}' on database '{database}' \
                     could not be read"
                )
            })
    }

    async fn default_collection_grant(&self, account: &str) -> Result<Grant> {
        need_name("account", account)?;
        // The full listing leaves the collection grant of database `*` out, so
        // it is asked for by name. The answer is what the account gets, so a
        // grant on database `*` shows here too.
        let path = collection_grant_path(account, EVERY_DATABASE, EVERY_COLLECTION)?;
        self.user_api(self.system.get(&path).await)
            .and_then(|answer| parse_grant(&answer["result"], "*/*"))
            .with_context(|| {
                format!("the default collection grant of '{account}' could not be read")
            })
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

/// Refuse `socket` when the config names it as a proxy socket.
///
/// Only with `database.sockets.fallback` off are the configured sockets known
/// to be proxies. With it on, one may be ArangoDB's own.
pub fn refuse_proxy_socket(config: &HadesConfig, socket: &Path) -> Result<()> {
    let sockets = &config.database.sockets;
    if sockets.fallback {
        return Ok(());
    }
    // A path that cannot be resolved is compared as it is written.
    let real = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    for (key, proxy) in [
        ("readonly", &sockets.readonly),
        ("readwrite", &sockets.readwrite),
    ] {
        let Some(proxy) = proxy.as_deref().map(Path::new) else {
            continue;
        };
        ensure!(
            proxy != socket && real(proxy) != real(socket),
            "{} is a proxy socket: the config names it as database.sockets.{key}. \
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
            let grant = parse_grant(&entry["permission"], database)?;
            Ok((database.clone(), grant))
        })
        .collect()
}

/// Read the same answer for one database: under its `collections`, one level
/// for each collection and one for `*`. ArangoDB lists none for database `*`.
fn parse_collection_grants(listing: &Value, database: &str) -> Result<BTreeMap<String, Grant>> {
    let entry = listing["result"]
        .get(database)
        .ok_or_else(|| anyhow!("ArangoDB's listing of grants has no database '{database}'"))?;
    entry["collections"]
        .as_object()
        .ok_or_else(|| anyhow!("ArangoDB lists no collections of database '{database}'"))?
        .iter()
        .map(|(collection, level)| {
            let grant = parse_grant(level, &format!("{database}/{collection}"))?;
            Ok((collection.clone(), grant))
        })
        .collect()
}

/// ArangoDB's word for a grant. `on` is what the error names.
fn parse_grant(level: &Value, on: &str) -> Result<Grant> {
    Ok(match level.as_str() {
        Some("rw") => Grant::Rw,
        Some("ro") => Grant::Ro,
        Some("none") => Grant::None,
        Some("undefined") => Grant::Unset,
        // Never read as "holds nothing": this is what the wall is checked with.
        Some(other) => bail!("ArangoDB lists an unknown grant '{other}' on '{on}'"),
        None => bail!("ArangoDB lists no permission on '{on}'"),
    })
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
    lines.extend(access_elsewhere(account, &grants, database));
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

/// What gives `account` more than its own `database`. The rule is the same for
/// a user's account and for its agents' account, so it is written once (g8).
fn access_elsewhere(
    account: &str,
    grants: &BTreeMap<String, Grant>,
    database: Option<&str>,
) -> Vec<String> {
    let mut lines = Vec::new();
    let got = holds(grants, SYSTEM);
    if got != Grant::None {
        lines.push(format!("'{account}' holds {got} on _system, expected none"));
    }
    for (other, got) in grants {
        let checked_elsewhere =
            other == SYSTEM || other == EVERY_DATABASE || Some(other.as_str()) == database;
        if !checked_elsewhere && gives_access(*got) {
            lines.push(format!(
                "'{account}' holds {got} on '{other}', expected no grant"
            ));
        }
    }
    let got = holds(grants, EVERY_DATABASE);
    if gives_access(got) {
        lines.push(format!(
            "'{account}' holds {got} on every database by default, expected none"
        ));
    }
    lines
}

/// Give `account` what an agent account holds. The collections must exist.
///
/// It clears no grant that is too much: [`agent_grant_differences`] names those.
// Not called yet: it waits for `hades user agent add` (g8 step 3, Task 4).
#[allow(dead_code)]
pub(crate) async fn set_agent_grants<B: UserBackend>(
    arango: &B,
    account: &str,
    database: Option<&str>,
) -> Result<()> {
    // `_system` first: access to it reaches every database without a grant of
    // its own, so no moment is open. Then `*`, so nothing rests on a default.
    arango.set_grant(account, SYSTEM, Grant::None).await?;
    arango
        .set_grant(account, EVERY_DATABASE, Grant::None)
        .await?;
    let Some(db) = database else {
        return Ok(());
    };
    arango.set_grant(account, db, Grant::Ro).await?;
    arango
        .set_collection_grant(account, db, EVERY_COLLECTION, Grant::Ro)
        .await?;
    for (collection, access) in workspace::AGENT_GRANTS {
        arango
            .set_collection_grant(account, db, collection, agent_grant(access))
            .await?;
    }
    Ok(())
}

/// Take `account` off `database`, its collection grants included.
// Not called yet: it waits for `hades user transfer` (g8 step 3, Task 6).
#[allow(dead_code)]
pub(crate) async fn revoke_agent_grants<B: UserBackend>(
    arango: &B,
    account: &str,
    database: &str,
) -> Result<()> {
    // Only clearing takes the collection grants along. The `none` after it
    // keeps the account out should it ever get access by default.
    arango.clear_grant(account, database).await?;
    arango.set_grant(account, database, Grant::None).await
}

/// What differs from the grants of [`set_agent_grants`]. Empty when all is
/// right.
// Not called yet: it waits for `hades user agent add` (g8 step 3, Task 4).
#[allow(dead_code)]
pub(crate) async fn agent_grant_differences<B: UserBackend>(
    arango: &B,
    account: &str,
    database: Option<&str>,
) -> Result<Vec<String>> {
    if !arango.account_exists(account).await? {
        return Ok(vec![format!("account '{account}' does not exist")]);
    }
    let grants = arango.explicit_grants(account).await?;
    let mut lines = Vec::new();
    if let Some(db) = database {
        let got = holds(&grants, db);
        if got != Grant::Ro {
            lines.push(format!("'{account}' holds {got} on '{db}', expected ro"));
        }
    }
    lines.extend(access_elsewhere(account, &grants, database));
    // No listing shows this one, so it is asked for by name.
    let got = arango.default_collection_grant(account).await?;
    if gives_access(got) {
        lines.push(format!(
            "'{account}' holds {got} on every collection by default, expected none"
        ));
    }
    let Some(db) = database else {
        return Ok(lines);
    };
    let mut collections = arango.collection_grants(account, db).await?;
    for (collection, access) in workspace::AGENT_GRANTS {
        let want = agent_grant(access);
        match collections.remove(collection) {
            None => lines.push(format!(
                "collection '{collection}' does not exist in '{db}'"
            )),
            Some(got) if got != want => lines.push(format!(
                "'{account}' holds {got} on '{db}/{collection}', expected {want}"
            )),
            Some(_) => {}
        }
    }
    let got = collections.remove(EVERY_COLLECTION).unwrap_or(Grant::Unset);
    if got != Grant::Ro {
        lines.push(format!("'{account}' holds {got} on '{db}/*', expected ro"));
    }
    // What is left has no row in the list. A grant of its own there decides
    // whatever the database's grant says.
    for (collection, got) in collections {
        if got != Grant::Unset {
            lines.push(format!(
                "'{account}' holds {got} on '{db}/{collection}', expected no grant of its own"
            ));
        }
    }
    Ok(lines)
}

fn agent_grant(access: AgentAccess) -> Grant {
    match access {
        AgentAccess::ReadWrite => Grant::Rw,
        AgentAccess::ReadOnly => Grant::Ro,
    }
}

pub(crate) fn holds(grants: &BTreeMap<String, Grant>, database: &str) -> Grant {
    grants.get(database).copied().unwrap_or(Grant::Unset)
}

pub(crate) fn gives_access(grant: Grant) -> bool {
    matches!(grant, Grant::Rw | Grant::Ro)
}

#[cfg(test)]
pub(crate) mod testing {
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::ops::Deref;

    use super::*;

    /// ArangoDB in memory. What it does is what the contract walk in this
    /// file's tests shows the server doing.
    ///
    /// What the walk does not pin, so this fake's answer is unproven: access
    /// through `*`. The walk pins that a grant on `*` is stored and read back.
    /// It never logs in through one, and it never tries `*` = `none` beside `rw`
    /// on `_system`, which gives access here.
    ///
    /// Nor does it pin these answers about collection grants (g8):
    /// `default_collection_grant` with a database grant on `*` or `_system`, or
    /// for an account that does not exist, and a grant on collection `*` of a
    /// database that does not exist.
    pub struct FakeArango(RefCell<State>);

    #[derive(Default)]
    struct State {
        accounts: BTreeMap<String, Password>,
        databases: BTreeMap<String, Database>,
        /// By account and database. No entry is `Unset`.
        grants: BTreeMap<(String, String), Grant>,
        /// By account, database and collection. No entry is `Unset`.
        collection_grants: BTreeMap<[String; 3], Grant>,
    }

    #[derive(Default)]
    struct Database {
        schema_applied: bool,
        mark: Option<Mark>,
        /// Not those that hold the schema and the mark, which the server lists.
        collections: BTreeSet<String>,
        /// The mark document is there and is not one that HADES writes.
        broken_mark: bool,
    }

    impl State {
        fn grant(&self, account: &str, database: &str) -> Grant {
            let key = (account.to_owned(), database.to_owned());
            self.grants.get(&key).copied().unwrap_or(Grant::Unset)
        }

        fn collection_grant(&self, account: &str, database: &str, collection: &str) -> Grant {
            let key = [account, database, collection].map(str::to_owned);
            let grant = self.collection_grants.get(&key).copied();
            grant.unwrap_or(Grant::Unset)
        }

        /// The grant with that name, else the default one. `rw` on `_system`
        /// is `rw` on every database without a grant of its own (g7).
        fn has_access(&self, account: &str, database: &str) -> bool {
            match self.grant(account, database) {
                Grant::Unset => {
                    gives_access(self.grant(account, EVERY_DATABASE))
                        || self.grant(account, SYSTEM) == Grant::Rw
                }
                grant => gives_access(grant),
            }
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
            self.0
                .borrow_mut()
                .databases
                .insert(name.to_owned(), Database::default());
            self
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

        /// A collection that something else made in `database`, which exists.
        pub fn with_collection(self, database: &str, name: &str) -> Self {
            let mut state = self.0.borrow_mut();
            let database = state.need_database(database).unwrap();
            database.collections.insert(name.to_owned());
            drop(state);
            self
        }

        pub fn has_collection(&self, database: &str, name: &str) -> bool {
            let state = self.0.borrow();
            state
                .databases
                .get(database)
                .is_some_and(|d| d.collections.contains(name))
        }

        pub fn collection_grant(&self, account: &str, database: &str, name: &str) -> Grant {
            self.0.borrow().collection_grant(account, database, name)
        }

        /// Every account's grant on the collection goes with it (g8).
        pub fn drop_collection(&self, database: &str, name: &str) {
            let mut state = self.0.borrow_mut();
            let collections = &mut state.need_database(database).unwrap().collections;
            assert!(collections.remove(name), "no '{name}' in '{database}'");
            state
                .collection_grants
                .retain(|[_, on, collection], _| on != database || collection != name);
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
            state
                .collection_grants
                .retain(|[holder, _, _], _| holder != account);
            Ok(state.accounts.remove(account).is_some())
        }

        async fn databases(&self) -> Result<Vec<String>> {
            Ok(self.0.borrow().databases.keys().cloned().collect())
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
            let mut state = self.0.borrow_mut();
            state
                .databases
                .insert(database.to_owned(), Database::default());
            Ok(())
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
            state
                .collection_grants
                .retain(|[holder, on, _], _| holder != account || on != database);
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

        async fn make_workspace_store(&self, database: &str) -> Result<()> {
            need_name("database", database)?;
            let mut state = self.0.borrow_mut();
            let collections = &mut state.need_database(database)?.collections;
            collections.extend(workspace::COLLECTIONS.map(str::to_owned));
            Ok(())
        }

        async fn set_collection_grant(
            &self,
            account: &str,
            database: &str,
            collection: &str,
            grant: Grant,
        ) -> Result<()> {
            need_name("account", account)?;
            need_name("database", database)?;
            need_name("collection", collection)?;
            refuse_unset(account, &format!("{database}/{collection}"), grant)?;
            let mut state = self.0.borrow_mut();
            state.need_account(account)?;
            if collection != EVERY_COLLECTION {
                ensure!(
                    state
                        .need_database(database)?
                        .collections
                        .contains(collection),
                    "fake ArangoDB: no collection '{collection}' in '{database}'"
                );
            }
            let key = [account, database, collection].map(str::to_owned);
            state.collection_grants.insert(key, grant);
            Ok(())
        }

        async fn collection_grants(
            &self,
            account: &str,
            database: &str,
        ) -> Result<BTreeMap<String, Grant>> {
            need_name("account", account)?;
            need_name("database", database)?;
            let mut state = self.0.borrow_mut();
            state.need_account(account)?;
            let mut names = state.need_database(database)?.collections.clone();
            names.insert(EVERY_COLLECTION.to_owned());
            Ok(names
                .into_iter()
                .map(|name| {
                    let grant = state.collection_grant(account, database, &name);
                    (name, grant)
                })
                .collect())
        }

        async fn default_collection_grant(&self, account: &str) -> Result<Grant> {
            need_name("account", account)?;
            let state = self.0.borrow();
            state.need_account(account)?;
            // The highest of what decides without a grant that names one.
            let grants = [
                state.collection_grant(account, EVERY_DATABASE, EVERY_COLLECTION),
                state.grant(account, EVERY_DATABASE),
                state.grant(account, SYSTEM),
            ];
            Ok([Grant::Rw, Grant::Ro]
                .into_iter()
                .find(|level| grants.contains(level))
                .unwrap_or(Grant::None))
        }
    }

    const READS: [&str; 8] = [
        "account_exists",
        "databases",
        "database_exists",
        "read_mark",
        "explicit_grants",
        "login_works",
        "collection_grants",
        "default_collection_grant",
    ];

    /// Every method of [`UserBackend`].
    pub const METHODS: [&str; 18] = [
        "account_exists",
        "create_account",
        "set_password",
        "delete_account",
        "databases",
        "database_exists",
        "create_database",
        "apply_schema",
        "read_mark",
        "write_mark",
        "set_grant",
        "clear_grant",
        "explicit_grants",
        "login_works",
        "make_workspace_store",
        "set_collection_grant",
        "collection_grants",
        "default_collection_grant",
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
        /// The call that ArangoDB refuses every time.
        refused: RefCell<Option<String>>,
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
            *self.refused.borrow_mut() = Some(call.to_owned());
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
                Some((1, false)) => bail!("stopped by the test before: {line}"),
                Some((1, true)) => lost = true,
                left => *self.fail_in.borrow_mut() = left.map(|(n, lose)| (n - 1, lose)),
            }
            if self.refused.borrow().as_ref() == Some(&line) {
                return Err(ArangoError::Http {
                    status: 400,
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
        async fn databases(&self) -> Result<Vec<String>> {
            self.call("databases", &[], self.backend.databases()).await
        }
        async fn database_exists(&self, database: &str) -> Result<bool> {
            let call = self.backend.database_exists(database);
            self.call("database_exists", &[database], call).await
        }
        async fn create_database(&self, database: &str) -> Result<()> {
            let call = self.backend.create_database(database);
            self.call("create_database", &[database], call).await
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
        async fn make_workspace_store(&self, database: &str) -> Result<()> {
            let call = self.backend.make_workspace_store(database);
            self.call("make_workspace_store", &[database], call).await
        }
        async fn set_collection_grant(
            &self,
            account: &str,
            database: &str,
            collection: &str,
            grant: Grant,
        ) -> Result<()> {
            let call = self
                .backend
                .set_collection_grant(account, database, collection, grant);
            let arguments = [account, database, collection, &grant.to_string()];
            self.call("set_collection_grant", &arguments, call).await
        }
        async fn collection_grants(
            &self,
            account: &str,
            database: &str,
        ) -> Result<BTreeMap<String, Grant>> {
            let call = self.backend.collection_grants(account, database);
            self.call("collection_grants", &[account, database], call)
                .await
        }
        async fn default_collection_grant(&self, account: &str) -> Result<Grant> {
            let call = self.backend.default_collection_grant(account);
            self.call("default_collection_grant", &[account], call)
                .await
        }
    }
}

#[cfg(test)]
mod tests {
    use hades_core::schema_apply;
    use hades_core::test_support::{AuthServer, with_auth_server};
    use serde_json::json;

    use super::testing::{Counted, FakeArango, METHODS};
    use super::*;

    const SCHEMA: &str = include_str!("../../../../config/schemas/codebase.yaml");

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

    #[test]
    fn collection_grants_are_read_from_the_full_listing() {
        let listing = json!({"error": false, "code": 200, "result": {
            "laptop_kb": {"permission": "ro", "collections": {
                "hades_ws_entries": "rw", "notes_nodes": "undefined", "docs": "none", "*": "ro"
            }},
            "odd_kb": {"permission": "ro", "collections": {"docs": "admin"}},
            "worse_kb": {"permission": "ro", "collections": {"docs": null}},
            "*": {"permission": "none"}
        }});
        let grants = parse_collection_grants(&listing, "laptop_kb").unwrap();
        let want = [
            ("hades_ws_entries", Grant::Rw),
            ("notes_nodes", Grant::Unset),
            ("docs", Grant::None),
            ("*", Grant::Ro),
        ];
        assert_eq!(grants, want.map(|(name, g)| (name.to_owned(), g)).into());
        // What cannot be read is an error, never "holds nothing".
        for (database, want) in [
            ("odd_kb", "an unknown grant 'admin' on 'odd_kb/docs'"),
            ("worse_kb", "no permission on 'worse_kb/docs'"),
            ("gone_kb", "no database 'gone_kb'"),
            ("*", "no collections of database '*'"),
        ] {
            let e = parse_collection_grants(&listing, database).unwrap_err();
            assert!(format!("{e:#}").contains(want), "{e:#}");
        }
    }

    #[test]
    fn a_configured_proxy_socket_is_refused_by_name() {
        let mut config = HadesConfig::default();
        config.database.sockets.readonly = Some("/run/arango-roproxy/readonly.sock".into());
        config.database.sockets.readwrite = Some("/run/arango-rwproxy/readwrite.sock".into());
        config.database.sockets.fallback = false;
        for proxy in [
            "/run/arango-roproxy/readonly.sock",
            "/run/arango-rwproxy/readwrite.sock",
        ] {
            let m = format!(
                "{:#}",
                refuse_proxy_socket(&config, Path::new(proxy)).unwrap_err()
            );
            assert!(m.contains(proxy) && m.contains("--arango-socket"), "{m}");
        }
        refuse_proxy_socket(&config, Path::new(hades_core::db::DIRECT_SOCKET)).unwrap();
        // With the fallback on, a configured socket may be ArangoDB's own.
        config.database.sockets.fallback = true;
        refuse_proxy_socket(&config, Path::new("/run/arango-rwproxy/readwrite.sock")).unwrap();
    }

    #[test]
    fn a_link_to_a_proxy_socket_is_refused_too() {
        let dir = tempfile::tempdir().unwrap();
        let (proxy, link) = (dir.path().join("proxy.sock"), dir.path().join("link.sock"));
        // A plain file stands in for the socket: only its path is compared.
        std::fs::write(&proxy, "").unwrap();
        std::os::unix::fs::symlink(&proxy, &link).unwrap();
        let mut config = HadesConfig::default();
        config.database.sockets.fallback = false;
        config.database.sockets.readwrite = Some(proxy.to_str().unwrap().into());
        let m = format!("{:#}", refuse_proxy_socket(&config, &link).unwrap_err());
        assert!(
            m.contains(link.to_str().unwrap()) && m.contains("database.sockets.readwrite"),
            "{m}"
        );
        // The other way round: the config names the link.
        config.database.sockets.readwrite = Some(link.to_str().unwrap().into());
        assert!(refuse_proxy_socket(&config, &proxy).is_err());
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

    // ── an agent account (g8) ──────────────────────────────────────

    async fn with_agent() -> FakeArango {
        let arango = FakeArango::new()
            .with_database("laptop_kb")
            .with_database("other_kb")
            .with_account("laptop_agent")
            .with_collection("laptop_kb", "notes_nodes");
        arango.make_workspace_store("laptop_kb").await.unwrap();
        set_agent_grants(&arango, "laptop_agent", Some("laptop_kb"))
            .await
            .unwrap();
        arango
    }

    #[tokio::test]
    async fn the_agent_check_names_every_side_door() {
        // Each of these would let an agent change more than the workspace, or
        // stop it from writing there, while the other grants look right. The
        // check must not call such an account clean (g8).
        let differs = |arango: FakeArango| async move {
            agent_grant_differences(&arango, "laptop_agent", Some("laptop_kb"))
                .await
                .unwrap()
        };
        assert!(differs(with_agent().await).await.is_empty());

        let arango = with_agent().await;
        arango
            .set_grant("laptop_agent", "laptop_kb", Grant::Rw)
            .await
            .unwrap();
        assert_eq!(
            differs(arango).await,
            ["'laptop_agent' holds rw on 'laptop_kb', expected ro"]
        );

        let arango = with_agent().await;
        arango
            .set_collection_grant("laptop_agent", "laptop_kb", "notes_nodes", Grant::Rw)
            .await
            .unwrap();
        assert_eq!(
            differs(arango).await,
            ["'laptop_agent' holds rw on 'laptop_kb/notes_nodes', expected no grant of its own"]
        );

        let arango = with_agent().await;
        arango
            .set_collection_grant("laptop_agent", "*", "*", Grant::Rw)
            .await
            .unwrap();
        assert_eq!(
            differs(arango).await,
            ["'laptop_agent' holds rw on every collection by default, expected none"]
        );

        let arango = with_agent().await;
        arango.drop_collection("laptop_kb", "hades_ws_events");
        assert_eq!(
            differs(arango).await,
            ["collection 'hades_ws_events' does not exist in 'laptop_kb'"]
        );
    }

    #[tokio::test]
    async fn a_grant_on_the_default_collection_of_every_database_is_read() {
        let arango = with_agent().await;
        arango
            .set_collection_grant("laptop_agent", "laptop_kb", "*", Grant::Rw)
            .await
            .unwrap();
        assert_eq!(
            agent_grant_differences(&arango, "laptop_agent", Some("laptop_kb"))
                .await
                .unwrap(),
            ["'laptop_agent' holds rw on 'laptop_kb/*', expected ro"]
        );
    }

    #[tokio::test]
    async fn the_agent_check_keeps_its_order() {
        let arango = with_agent().await;
        for (database, grant) in [
            ("laptop_kb", Grant::None),
            ("_system", Grant::Ro),
            ("other_kb", Grant::Rw),
            ("*", Grant::Ro),
        ] {
            arango
                .set_grant("laptop_agent", database, grant)
                .await
                .unwrap();
        }
        for (collection, grant) in [
            ("hades_ws_entries", Grant::Ro),
            ("*", Grant::None),
            ("notes_nodes", Grant::None),
        ] {
            arango
                .set_collection_grant("laptop_agent", "laptop_kb", collection, grant)
                .await
                .unwrap();
        }
        arango.drop_collection("laptop_kb", "hades_ws_proposals");
        assert_eq!(
            agent_grant_differences(&arango, "laptop_agent", Some("laptop_kb"))
                .await
                .unwrap(),
            [
                "'laptop_agent' holds none on 'laptop_kb', expected ro",
                "'laptop_agent' holds ro on _system, expected none",
                "'laptop_agent' holds rw on 'other_kb', expected no grant",
                "'laptop_agent' holds ro on every database by default, expected none",
                // No grant on collection `*` of database `*` was set. The fake
                // answers with the highest grant that decides there, and `ro`
                // on `_system` and `ro` on `*` each bring this line along.
                "'laptop_agent' holds ro on every collection by default, expected none",
                "'laptop_agent' holds ro on 'laptop_kb/hades_ws_entries', expected rw",
                "collection 'hades_ws_proposals' does not exist in 'laptop_kb'",
                "'laptop_agent' holds none on 'laptop_kb/*', expected ro",
                "'laptop_agent' holds none on 'laptop_kb/notes_nodes', \
                 expected no grant of its own",
            ]
        );
    }

    #[tokio::test]
    async fn an_agent_account_that_is_missing_is_the_only_line() {
        let arango = Counted::new(FakeArango::new().with_database("laptop_kb"));
        for database in [Some("laptop_kb"), None] {
            arango.clear();
            assert_eq!(
                agent_grant_differences(&arango, "laptop_agent", database)
                    .await
                    .unwrap(),
                ["account 'laptop_agent' does not exist"]
            );
            assert_eq!(arango.calls(), ["account_exists laptop_agent"]);
        }
    }

    #[tokio::test]
    async fn a_collection_made_again_has_lost_its_grant() {
        // `server_contract_every_backend_call` shows the server doing the same.
        let arango = with_agent().await;
        arango.drop_collection("laptop_kb", "hades_ws_entries");
        assert!(!arango.has_collection("laptop_kb", "hades_ws_entries"));
        arango.make_workspace_store("laptop_kb").await.unwrap();
        assert!(arango.has_collection("laptop_kb", "hades_ws_entries"));
        assert_eq!(
            agent_grant_differences(&arango, "laptop_agent", Some("laptop_kb"))
                .await
                .unwrap(),
            ["'laptop_agent' holds unset on 'laptop_kb/hades_ws_entries', expected rw"]
        );
    }

    #[tokio::test]
    async fn the_agent_grants_are_set_in_an_order_that_opens_nothing() {
        let arango = Counted::new(
            FakeArango::new()
                .with_database("laptop_kb")
                .with_account("laptop_agent"),
        );
        arango.make_workspace_store("laptop_kb").await.unwrap();
        arango.clear();
        set_agent_grants(&arango, "laptop_agent", Some("laptop_kb"))
            .await
            .unwrap();
        let want = [
            "set_grant laptop_agent _system none",
            "set_grant laptop_agent * none",
            "set_grant laptop_agent laptop_kb ro",
            "set_collection_grant laptop_agent laptop_kb * ro",
            "set_collection_grant laptop_agent laptop_kb hades_ws_workspaces rw",
            "set_collection_grant laptop_agent laptop_kb hades_ws_entries rw",
            "set_collection_grant laptop_agent laptop_kb hades_ws_proposals rw",
            "set_collection_grant laptop_agent laptop_kb hades_ws_events rw",
        ];
        assert_eq!(arango.writes(), want);

        arango.clear();
        set_agent_grants(&arango, "laptop_agent", None)
            .await
            .unwrap();
        assert_eq!(arango.writes(), want[..2]);
    }

    #[tokio::test]
    async fn a_revoked_agent_holds_an_explicit_none() {
        let arango = Counted::new(with_agent().await);
        assert_eq!(
            arango.collection_grant("laptop_agent", "laptop_kb", "hades_ws_entries"),
            Grant::Rw
        );
        revoke_agent_grants(&arango, "laptop_agent", "laptop_kb")
            .await
            .unwrap();
        assert_eq!(
            arango.writes(),
            [
                "clear_grant laptop_agent laptop_kb",
                "set_grant laptop_agent laptop_kb none",
            ]
        );
        assert_eq!(arango.grant("laptop_agent", "laptop_kb"), Grant::None);
        let left = arango
            .collection_grants("laptop_agent", "laptop_kb")
            .await
            .unwrap();
        assert!(left.values().all(|g| *g == Grant::Unset), "{left:?}");
        assert!(
            agent_grant_differences(&arango, "laptop_agent", None)
                .await
                .unwrap()
                .is_empty()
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
        /// A second account, for the collection grants (g8).
        agent: String,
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
            ..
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
        assert!(arango.database_exists(database).await.unwrap());
        assert!(!arango.database_exists(gone).await.unwrap());
        let databases = arango.databases().await.unwrap();
        for name in [database.as_str(), other, "_system"] {
            assert!(databases.iter().any(|d| d == name), "{name}: {databases:?}");
        }
        assert!(databases.is_sorted(), "{databases:?}");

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

        walk_an_agent(arango, names).await;
    }

    /// The part of the walk about collection grants (g8). `names.database` is
    /// there and has no workspace store yet.
    async fn walk_an_agent<B: UserBackend>(arango: &B, names: &Names) {
        let Names {
            database,
            gone,
            agent,
            ..
        } = names;
        let password = Password::new("fake-pw-agent");
        let all_unset =
            |grants: &BTreeMap<String, Grant>| grants.values().all(|g| *g == Grant::Unset);

        // An account that is not there.
        assert!(
            arango
                .set_collection_grant(agent, database, "*", Grant::Ro)
                .await
                .is_err()
        );
        arango.collection_grants(agent, database).await.unwrap_err();

        // A new one has no collection grant, and none by default.
        arango.create_account(agent, &password).await.unwrap();
        let fresh = arango.collection_grants(agent, database).await.unwrap();
        assert!(all_unset(&fresh) && fresh.contains_key("*"), "{fresh:?}");
        assert_eq!(
            arango.default_collection_grant(agent).await.unwrap(),
            Grant::None
        );
        // `unwrap_err` shows the grants when there is no error.
        arango.collection_grants(agent, gone).await.unwrap_err();

        // Before the store exists. So the collections come first.
        assert!(!fresh.contains_key(workspace::ENTRIES), "{fresh:?}");
        assert!(
            arango
                .set_collection_grant(agent, database, workspace::ENTRIES, Grant::Rw)
                .await
                .is_err()
        );
        arango
            .set_collection_grant(agent, database, "*", Grant::Ro)
            .await
            .unwrap();
        assert!(arango.make_workspace_store(gone).await.is_err());

        arango.make_workspace_store(database).await.unwrap();
        arango.make_workspace_store(database).await.unwrap();
        assert!(
            arango
                .set_collection_grant(agent, database, workspace::ENTRIES, Grant::Unset)
                .await
                .is_err()
        );
        // The second run is what `agent sync` does.
        for _ in 0..2 {
            set_agent_grants(arango, agent, Some(database))
                .await
                .unwrap();
            assert_eq!(
                agent_grant_differences(arango, agent, Some(database))
                    .await
                    .unwrap(),
                [""; 0]
            );
        }
        let held = arango.collection_grants(agent, database).await.unwrap();
        assert_eq!(held.get("*"), Some(&Grant::Ro), "{held:?}");
        for name in workspace::COLLECTIONS {
            assert_eq!(held.get(name), Some(&Grant::Rw), "{name}: {held:?}");
        }
        assert!(
            arango
                .login_works(agent, &password, database)
                .await
                .unwrap()
        );

        // The collection grants go with the database's, and with the account.
        arango.clear_grant(agent, database).await.unwrap();
        let cleared = arango.collection_grants(agent, database).await.unwrap();
        assert!(all_unset(&cleared), "{cleared:?}");
        set_agent_grants(arango, agent, Some(database))
            .await
            .unwrap();
        assert!(arango.delete_account(agent).await.unwrap());
        arango.create_account(agent, &password).await.unwrap();
        let again = arango.collection_grants(agent, database).await.unwrap();
        assert!(all_unset(&again), "{again:?}");

        // A revoked account keeps an explicit `none` and nothing else.
        set_agent_grants(arango, agent, Some(database))
            .await
            .unwrap();
        revoke_agent_grants(arango, agent, database).await.unwrap();
        let revoked = arango.explicit_grants(agent).await.unwrap();
        assert_eq!(revoked.get(database), Some(&Grant::None), "{revoked:?}");
        let left = arango.collection_grants(agent, database).await.unwrap();
        assert!(all_unset(&left), "{left:?}");
        assert_eq!(
            agent_grant_differences(arango, agent, None).await.unwrap(),
            [""; 0]
        );

        // The side door that no listing shows, on an account that holds what
        // an agent account holds: `none` on database `*` must not hide it. It
        // is shut again, because the server test goes on with this account.
        set_agent_grants(arango, agent, Some(database))
            .await
            .unwrap();
        let open = format!("'{agent}' holds rw on every collection by default, expected none");
        for (grant, want) in [(Grant::Rw, vec![open]), (Grant::None, vec![])] {
            arango
                .set_collection_grant(agent, "*", "*", grant)
                .await
                .unwrap();
            assert_eq!(arango.default_collection_grant(agent).await.unwrap(), grant);
            assert_eq!(
                agent_grant_differences(arango, agent, Some(database))
                    .await
                    .unwrap(),
                want,
                "with {grant} on collection '*' of database '*'"
            );
        }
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
            (
                "make_workspace_store",
                DATABASE,
                error(arango.make_workspace_store("").await),
            ),
            (
                "set_collection_grant, account",
                ACCOUNT,
                error(
                    arango
                        .set_collection_grant("", "kb", "*", Grant::None)
                        .await,
                ),
            ),
            (
                "set_collection_grant, database",
                DATABASE,
                error(
                    arango
                        .set_collection_grant("laptop", "", "*", Grant::None)
                        .await,
                ),
            ),
            (
                "set_collection_grant, collection",
                "the collection name is empty",
                error(
                    arango
                        .set_collection_grant("laptop", "kb", "", Grant::None)
                        .await,
                ),
            ),
            (
                "collection_grants, account",
                ACCOUNT,
                error(arango.collection_grants("", "kb").await),
            ),
            (
                "collection_grants, database",
                DATABASE,
                error(arango.collection_grants("laptop", "").await),
            ),
            (
                "default_collection_grant",
                ACCOUNT,
                error(arango.default_collection_grant("").await),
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
            agent: "laptop_agent".into(),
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
                agent: fx.name("agent"),
            };
            let arango = Counted::new(arango);
            walk_every_method(&arango, &names).await;

            // What only the server can show.
            let root = fx.client("root", &fx.root_password, &names.database);
            // A collection takes the grants on it along when it is dropped, and
            // a new one of the same name starts without. `hades user agent
            // sync` exists for that (g8).
            let (agent, database) = (&names.agent, &names.database);
            set_agent_grants(&arango, agent, Some(database))
                .await
                .unwrap();
            let granted = arango.collection_grants(agent, database).await.unwrap();
            let entries = granted.get(workspace::ENTRIES);
            assert_eq!(entries, Some(&Grant::Rw), "{granted:?}");
            let entries = collection_segment(workspace::ENTRIES).unwrap();
            root.delete(&format!("collection/{entries}")).await.unwrap();
            arango.make_workspace_store(database).await.unwrap();
            let remade = arango.collection_grants(agent, database).await.unwrap();
            let entries = remade.get(workspace::ENTRIES);
            assert_eq!(entries, Some(&Grant::Unset), "{remade:?}");
            let events = remade.get(workspace::EVENTS);
            assert_eq!(events, Some(&Grant::Rw), "the others stay: {remade:?}");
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
        let mut replies = vec![ok(); 11];
        replies.push((
            200,
            json!({"error": false, "code": 200, "result": {
                "laptop_kb": {"permission": "ro", "collections": {"*": "ro"}}
            }}),
        ));
        replies.push((200, json!({"error": false, "code": 200, "result": "none"})));
        let server = Scripted::new(replies);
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
        for (collection, grant) in [("hades_ws_entries", Grant::Rw), ("*", Grant::Ro)] {
            arango
                .set_collection_grant("laptop_agent", "laptop_kb", collection, grant)
                .await
                .unwrap();
        }
        // Refused here too, so no request.
        let unset = arango
            .set_collection_grant("laptop_agent", "laptop_kb", "*", Grant::Unset)
            .await;
        assert!(unset.is_err());
        let grants = arango
            .collection_grants("laptop_agent", "laptop_kb")
            .await
            .unwrap();
        assert_eq!(grants, BTreeMap::from([("*".to_string(), Grant::Ro)]));
        assert_eq!(
            arango
                .default_collection_grant("laptop_agent")
                .await
                .unwrap(),
            Grant::None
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
                (
                    api("PUT user/laptop_agent/database/laptop_kb/hades_ws_entries"),
                    json!({"grant": "rw"})
                ),
                (
                    api("PUT user/laptop_agent/database/laptop_kb/%2A"),
                    json!({"grant": "ro"})
                ),
                (api("GET user/laptop_agent/database?full=true"), Value::Null),
                (api("GET user/laptop_agent/database/%2A/%2A"), Value::Null),
            ]
        );
    }

    #[tokio::test]
    async fn the_store_is_made_in_the_named_database_only() {
        // All four are there, so nothing is written.
        let mut replies = vec![ok()];
        replies.extend(vec![(200, json!({"error": false, "type": 2})); 4]);
        let server = Scripted::new(replies);
        let arango = server.connect().await.unwrap();
        arango.make_workspace_store("laptop_kb").await.unwrap();
        let sent: Vec<String> = server.seen().into_iter().map(|(line, _)| line).collect();
        let want = workspace::COLLECTIONS
            .map(|name| format!("GET /_db/laptop_kb/_api/collection/{name}/properties"));
        assert_eq!(sent[1..], want);
    }

    #[tokio::test]
    async fn a_refused_collection_grant_names_the_request_and_the_socket() {
        let mut replies = vec![ok()];
        replies.extend(vec![error(403); 3]);
        let server = Scripted::new(replies);
        let arango = server.connect().await.unwrap();
        let answers = [
            (
                arango
                    .set_collection_grant("laptop_agent", "kb", "notes_nodes", Grant::Ro)
                    .await
                    .unwrap_err(),
                "'laptop_agent' could not be given ro on collection 'kb/notes_nodes'",
            ),
            (
                arango
                    .collection_grants("laptop_agent", "kb")
                    .await
                    .unwrap_err(),
                "the collection grants of 'laptop_agent' on database 'kb' could not be read",
            ),
            (
                arango
                    .default_collection_grant("laptop_agent")
                    .await
                    .unwrap_err(),
                "the default collection grant of 'laptop_agent' could not be read",
            ),
        ];
        let proxy = format!(
            "{} refused a request to /_api/user, as a HADES proxy does",
            server.socket.display()
        );
        for (e, want) in answers {
            assert_no_secret(&e);
            let m = format!("{e:#}");
            assert!(m.contains(want) && m.contains(&proxy), "{m}");
        }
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
        let server = Scripted::new(vec![ok(); 120]);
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
                ("read_mark", arango.read_mark(bad).await.err()),
                ("write_mark", arango.write_mark(bad, &mark).await.err()),
                // An agent's account (g8).
                (
                    "make_workspace_store",
                    arango.make_workspace_store(bad).await.err(),
                ),
                (
                    "set_collection_grant, account",
                    arango
                        .set_collection_grant(bad, "kb", "docs", Grant::None)
                        .await
                        .err(),
                ),
                (
                    "set_collection_grant, database",
                    arango
                        .set_collection_grant("laptop_agent", bad, "docs", Grant::None)
                        .await
                        .err(),
                ),
                (
                    "set_collection_grant, collection",
                    arango
                        .set_collection_grant("laptop_agent", "kb", bad, Grant::None)
                        .await
                        .err(),
                ),
                (
                    "collection_grants, account",
                    arango.collection_grants(bad, "kb").await.err(),
                ),
                (
                    "default_collection_grant",
                    arango.default_collection_grant(bad).await.err(),
                ),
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

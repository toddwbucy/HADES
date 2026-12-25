//! A throwaway database per test, dropped even when the test panics.
//!
//! Behind the `test-support` feature, which is off by default and enabled only
//! through a dev-dependency, so nothing here reaches a release build.
//!
//! **Why a database and not a collection.** The sweeps under test are
//! collection-global: `prune-orphans` deletes every orphan in the database and
//! `retire` removes every edge incident on its targets, not just fixture rows.
//! Run against a shared database, an exact-count assertion depends on whatever
//! else happens to be there, and a failing assertion deletes unrelated records
//! as a side effect. An isolated database makes the counts exact and the blast
//! radius nil.
//!
//! **Why it lives in the library.** Three write tests each carried their own
//! copy until 2026-09-14. Two named `bident_burn`, a database that had been
//! dropped, so they either panicked on a 404 or skipped without a word
//! depending on the flags. The first fix moved them onto one shape kept in two
//! places, `hades-cli`'s test module and `hades-core`'s `tests/common`, which is
//! the same two-halves-of-one-rule problem this repository has spent two days
//! removing: the copies had already drifted in signature, naming and fixtures,
//! and "kept in step" had no mechanism. `hades-cli` is a bin-only crate whose
//! test module nothing can import, so the single definition goes here, where
//! both its own `tests/` targets and the CLI's unit tests can reach it.
//!
//! The rule it implements is CLAUDE.md's: a write test gets a database created
//! for the test, never a corpus somebody is querying.
//!
//! ## Environment
//!
//! - `ARANGO_SOCKET` must explicitly name a separate test server's socket.
//!   No default system socket is used by write fixtures.
//! - `ARANGO_PASSWORD` is required.
//! - `HADES_TEST_USER` is the user, default `root`. **It needs `rw` on
//!   `_system`**, since this creates and drops databases. `root` has it, and
//!   `scripts/install/setup-arangodb-user.sh` grants it to the `hades` user.
//! - `ARANGO_TESTS=1` turns every skip into a panic, so a run that exercised
//!   nothing cannot report green.
//!
//! [`with_temp_accounts`] and [`with_auth_server`] need a server with logins on,
//! which the one above is not, so they read their own variables and never these
//! (s34):
//!
//! - `ARANGO_AUTH_SOCKET` names that server's socket.
//! - `ARANGO_AUTH_ROOT_PASSWORD` is its `root` password, required with the socket.
//! - `ARANGO_AUTH_TESTS=1` turns a skip into a panic.

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use futures::FutureExt;
use serde_json::json;

use crate::db::collections::CODEBASE;
use crate::db::crud;
use crate::db::segment::{collection_segment, name_segment};
use crate::db::{ArangoClient, ArangoError, ArangoPool};
use crate::workspace::{AGENT_GRANTS, AgentAccess, ensure_collections};

/// Distinguishes databases created by tests running in one process.
///
/// The pid alone is not enough: tests in one binary run in parallel and share
/// it, so the delete-before-create in one was dropping a sibling's database
/// mid-run.
static SEQ: AtomicU32 = AtomicU32::new(0);

/// `ARANGO_TESTS=1` turns a skip into a failure.
fn strict() -> bool {
    switched_on("ARANGO_TESTS")
}

fn switched_on(variable: &str) -> bool {
    std::env::var(variable).is_ok_and(|v| v == "1" || v == "true")
}

/// Which collections the fixture database starts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fixtures {
    /// Nothing. The test creates what it needs.
    Empty,
    /// The universal code layer, from [`CODEBASE.all_collections`].
    ///
    /// Taken from that list rather than written out here, because it is the same
    /// list `ingest` creates from, and a ninth entry added there has to appear
    /// in the fixture too. `retire`'s sweep binds all four codebase edge
    /// collections and maps ArangoDB's 1203 (collection not found) to an empty
    /// result, so a fixture missing one makes the sweep silently report nothing.
    Codebase,
}

/// Create a throwaway database, run `f` against it, then drop it whether or not
/// `f` panicked.
///
/// `tag` distinguishes one target's databases from another's in a listing.
/// Skips, with a line on stderr, when the socket or password is absent; under
/// `ARANGO_TESTS=1` a skip is a panic, and so is a database the server refused
/// to create.
pub async fn with_temp_db<F, Fut>(tag: &str, fixtures: Fixtures, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    // `'static` is what `tokio::task::spawn` requires of the future below. It
    // compiles without it, since every caller passes an `async move` block that
    // already satisfies it, but stating it here puts a mismatch at the call
    // site rather than inside this function.
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let Some(socket) = std::env::var_os("ARANGO_SOCKET").filter(|v| !v.is_empty()) else {
        if strict() {
            panic!("ARANGO_TESTS requires ARANGO_SOCKET for an explicitly isolated test server");
        }
        eprintln!("skipping: ARANGO_SOCKET must name an explicitly isolated test server");
        return;
    };
    let socket = std::path::PathBuf::from(socket);
    if !socket.exists() {
        if strict() {
            panic!(
                "ARANGO_TESTS is set but socket not found at {}",
                socket.display()
            );
        }
        eprintln!(
            "skipping: ArangoDB socket not found at {}",
            socket.display()
        );
        return;
    }
    let Ok(password) = std::env::var("ARANGO_PASSWORD") else {
        if strict() {
            panic!("ARANGO_TESTS is set but ARANGO_PASSWORD is not");
        }
        eprintln!("skipping: ARANGO_PASSWORD not set");
        return;
    };
    let user = std::env::var("HADES_TEST_USER").unwrap_or_else(|_| "root".to_string());

    let db_name = format!(
        "hades_test_{tag}_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let sys = ArangoClient::with_socket(socket.clone(), "_system", &user, &password);
    // A leftover from a killed run carrying this exact name is ours; nothing
    // else can hold it.
    let _ = sys.delete(&format!("database/{db_name}")).await;
    if let Err(e) = sys.post("database", &json!({ "name": db_name })).await {
        // Not a skip. The previous harness swallowed every refusal, so a wrong
        // password made five tests report `ok` having run nothing. `_system`
        // rw is the grant this needs.
        if strict() {
            panic!(
                "ARANGO_TESTS is set but creating '{db_name}' as '{user}' failed \
                 (needs rw on _system): {e}"
            );
        }
        eprintln!("skipping: cannot create test database '{db_name}' as '{user}': {e}");
        return;
    }

    let client = ArangoClient::with_socket(socket, &db_name, &user, &password);
    let pool = ArangoPool::new(client.clone(), client);

    // `JoinHandle` captures a panic instead of unwinding through us, so the
    // database is dropped either way and the failure is re-raised after.
    //
    // **The fixtures are created inside the task, not before it.** Creating them
    // out here put one `expect` outside the only path that drops the database,
    // so a fixture that failed to create leaked the database it was meant to be
    // isolated in -- the failure this harness exists to prevent, in the setup of
    // the harness itself.
    let outcome = tokio::task::spawn(async move {
        if fixtures == Fixtures::Codebase {
            for (name, col_type) in CODEBASE.all_collections() {
                crud::create_collection(&pool, name, Some(col_type))
                    .await
                    .expect("create fixture collection");
            }
        }
        f(pool).await
    })
    .await;

    if let Err(e) = sys.delete(&format!("database/{db_name}")).await {
        // Reported rather than ignored: a leaked database is invisible
        // otherwise, and accumulates on a shared instance.
        eprintln!("warning: failed to drop test database '{db_name}': {e}");
    }

    if let Err(join_err) = outcome {
        std::panic::resume_unwind(join_err.into_panic());
    }
}

/// One ArangoDB login and the one database it owns.
///
/// No `Debug` here or on [`AccountFixture`], so a stray `{:?}` in a test cannot
/// print a password.
pub struct TestAccount {
    pub user: String,
    pub password: String,
    pub database: String,
}

/// Accounts and databases made for one test on a server with logins on.
pub struct AccountFixture {
    pub socket: PathBuf,
    /// Stands for the shared `hades` service account.
    pub shared: TestAccount,
    pub a: TestAccount,
    pub b: TestAccount,
}

impl AccountFixture {
    /// A client that logs in as `account` and targets `database`.
    ///
    /// The two are separate so a test can aim a login at a database that is not
    /// its own, with no HADES check in the path.
    pub fn client(&self, account: &TestAccount, database: &str) -> ArangoClient {
        ArangoClient::with_socket(
            self.socket.clone(),
            database,
            &account.user,
            &account.password,
        )
    }

    fn accounts(&self) -> [&TestAccount; 3] {
        [&self.shared, &self.a, &self.b]
    }

    /// Make the databases, the accounts and the grants, as `root`.
    async fn create(&self, sys: &ArangoClient) -> Result<(), ArangoError> {
        for account in self.accounts() {
            sys.post("database", &json!({ "name": account.database }))
                .await?;
            sys.post(
                "user",
                &json!({ "user": account.user, "passwd": account.password, "active": true }),
            )
            .await?;
        }
        let (shared, a, b) = (&self.shared, &self.a, &self.b);
        // `rw` on `_system` reaches every database without an explicit grant,
        // so the shared account needs an explicit `none` on both user databases
        // (g7). `a` and `b` get no entry at all for the databases they do not
        // own: that a new account starts with no access is part of the proof.
        for (account, database, grant) in [
            (shared, "_system", "rw"),
            (shared, shared.database.as_str(), "rw"),
            (shared, a.database.as_str(), "none"),
            (shared, b.database.as_str(), "none"),
            (a, "_system", "none"),
            (a, a.database.as_str(), "rw"),
            (b, "_system", "none"),
            (b, b.database.as_str(), "rw"),
        ] {
            sys.put(
                &format!("user/{}/database/{database}", account.user),
                &json!({ "grant": grant }),
            )
            .await?;
        }
        Ok(())
    }

    /// `owner`'s agent account, `{owner.user}_agent`, with the grants of the
    /// design's part 9 on `owner.database` (g8). Makes the workspace
    /// collections first, as `root`. Removed with the fixture.
    pub async fn make_agent(&self, owner: &TestAccount) -> TestAccount {
        let user = agent_name(owner);
        let agent = TestAccount {
            password: format!("fake-pw-{user}"),
            database: owner.database.clone(),
            user,
        };
        let root_password = auth_root_password();
        let root = |database: &str| {
            ArangoClient::with_socket(self.socket.clone(), database, "root", &root_password)
        };

        // First, because ArangoDB refuses a grant on a collection that does
        // not exist.
        let inside = root(&owner.database);
        ensure_collections(&ArangoPool::new(inside.clone(), inside))
            .await
            .unwrap_or_else(|e| panic!("making the workspace collections as root: {e}"));

        let sys = root("_system");
        sys.post(
            "user",
            &json!({ "user": agent.user, "passwd": agent.password, "active": true }),
        )
        .await
        .unwrap_or_else(|e| panic!("making the account {} as root: {e}", agent.user));

        // `_system` goes first, because access to it reaches every database
        // with no grant of its own. `*` is ArangoDB's name for every database
        // and for every collection.
        let database = agent.database.as_str();
        let mut grants = vec![
            ("_system", None, "none"),
            ("*", None, "none"),
            (database, None, "ro"),
            (database, Some("*"), "ro"),
        ];
        grants.extend(AGENT_GRANTS.iter().map(|(collection, access)| {
            let grant = match access {
                AgentAccess::ReadWrite => "rw",
                AgentAccess::ReadOnly => "ro",
            };
            (database, Some(*collection), grant)
        }));
        for (database, collection, grant) in grants {
            let path = grant_path(&agent.user, database, collection)
                .unwrap_or_else(|e| panic!("the grant {grant} of {}: {e}", agent.user));
            sys.put(&path, &json!({ "grant": grant }))
                .await
                .unwrap_or_else(|e| panic!("PUT {path} with grant {grant} as root: {e}"));
        }
        agent
    }

    /// Remove all six, and the agent accounts of `a` and `b` where a test made
    /// them, returning what could not be removed. Every removal is tried even
    /// when an earlier one fails.
    async fn remove(&self, sys: &ArangoClient) -> Vec<(String, ArangoError)> {
        let mut failed = Vec::new();
        for owner in [&self.a, &self.b] {
            let agent = agent_name(owner);
            let deleted = match user_path(&agent) {
                Ok(path) => sys.delete(&path).await,
                Err(refused) => Err(refused),
            };
            match deleted {
                Err(e) if !e.is_not_found() => failed.push((format!("user/{agent}"), e)),
                _ => {}
            }
        }
        for account in self.accounts() {
            for path in [
                format!("user/{}", account.user),
                format!("database/{}", account.database),
            ] {
                if let Err(e) = sys.delete(&path).await {
                    failed.push((path, e));
                }
            }
        }
        failed
    }
}

fn agent_name(owner: &TestAccount) -> String {
    format!("{}_agent", owner.user)
}

fn user_path(user: &str) -> Result<String, ArangoError> {
    Ok(format!("user/{}", name_segment("account name", user)?))
}

/// The path of `user`'s grant on `database`, or on one collection of it.
fn grant_path(user: &str, database: &str, collection: Option<&str>) -> Result<String, ArangoError> {
    let mut path = format!(
        "{}/database/{}",
        user_path(user)?,
        name_segment("database name", database)?
    );
    if let Some(collection) = collection {
        path = format!("{path}/{}", collection_segment(collection)?);
    }
    Ok(path)
}

/// The `root` password of the server with logins on. The panic never shows the
/// variable's value.
fn auth_root_password() -> String {
    std::env::var("ARANGO_AUTH_ROOT_PASSWORD")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| panic!("ARANGO_AUTH_SOCKET is set but ARANGO_AUTH_ROOT_PASSWORD is not"))
}

/// The server with logins on that the environment names, as its socket and its
/// `root` password. `None` is a skip, already reported on stderr.
///
/// One definition for both fixtures below, so their skip and panic rules cannot
/// drift apart (s35).
fn auth_server_from_env(tag: &str) -> Option<(PathBuf, String)> {
    assert!(
        tag.len() <= 8
            && tag.starts_with(|c: char| c.is_ascii_lowercase())
            && tag
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
        "account fixture tag '{tag}' must be 1 to 8 of a-z and 0-9, starting with a letter"
    );
    let strict = switched_on("ARANGO_AUTH_TESTS");
    let Some(socket) = std::env::var_os("ARANGO_AUTH_SOCKET").filter(|v| !v.is_empty()) else {
        if strict {
            panic!(
                "ARANGO_AUTH_TESTS requires ARANGO_AUTH_SOCKET for a test server with logins on"
            );
        }
        eprintln!("skipping: ARANGO_AUTH_SOCKET must name a test server with logins on");
        return None;
    };
    let socket = PathBuf::from(socket);
    let root_password = auth_root_password();
    if !socket.exists() {
        if strict {
            panic!(
                "ARANGO_AUTH_TESTS is set but socket not found at {}",
                socket.display()
            );
        }
        eprintln!(
            "skipping: ArangoDB socket not found at {}",
            socket.display()
        );
        return None;
    }
    Some((socket, root_password))
}

/// Create three accounts that own one database each, run `f` with them, then
/// remove all six whether or not `f` panicked (s34).
///
/// Skips, with a line on stderr, when `ARANGO_AUTH_SOCKET` is absent; under
/// `ARANGO_AUTH_TESTS=1` a skip is a panic. A named server that then refuses the
/// setup is always a panic: only a runner that made that server sets the
/// variable, so there is no machine on which a refusal is expected.
///
/// `tag` is at most 8 characters of `a-z` and `0-9`, starting with a letter,
/// because the account names go into an MCP clients file and must pass its
/// 32-character name rule.
pub async fn with_temp_accounts<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(AccountFixture) -> Fut,
    Fut: Future<Output = ()>,
{
    let Some((socket, root_password)) = auth_server_from_env(tag) else {
        return;
    };

    let run = format!(
        "{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let account = |role: &str| {
        let user = format!("{tag}-{run}-{role}");
        TestAccount {
            // Throwaway, on a throwaway server. Different per account, so a
            // mixed-up login fails instead of passing by luck.
            password: format!("fake-pw-{user}"),
            database: format!("hades_test_{user}"),
            user,
        }
    };
    let names = || AccountFixture {
        socket: socket.clone(),
        shared: account("shared"),
        a: account("a"),
        b: account("b"),
    };
    let fixture = names();
    let sys = ArangoClient::with_socket(socket.clone(), "_system", "root", &root_password);
    // Leftovers from a killed run carrying these exact names are ours. Usually
    // there are none, so the 404s are expected.
    let _ = fixture.remove(&sys).await;

    // Setup is inside the caught block for the reason given in `with_temp_db`:
    // a setup that fails halfway must still be cleaned up. `catch_unwind` and
    // not a spawned task, because the caller's future need not be `Send`.
    let given = names();
    let outcome = AssertUnwindSafe(async {
        given
            .create(&sys)
            .await
            .unwrap_or_else(|e| panic!("creating the test accounts as root failed: {e}"));
        f(given).await
    })
    .catch_unwind()
    .await;

    for (path, e) in fixture.remove(&sys).await {
        eprintln!("warning: failed to remove test fixture '{path}': {e}");
    }
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

/// A server with logins on, for a test that makes its own accounts and
/// databases (s35). No `Debug`, as for [`AccountFixture`].
pub struct AuthServer {
    pub socket: PathBuf,
    pub root_password: String,
    /// Starts every name the test may make: `{tag}-{pid}-{seq}-`.
    pub prefix: String,
}

impl AuthServer {
    /// `_system` as `root`.
    pub fn root(&self) -> ArangoClient {
        self.client("root", &self.root_password, "_system")
    }

    /// `{prefix}{role}`. `role` is at most 8 of a-z and 0-9, so the name
    /// passes the client, account and database name rules.
    pub fn name(&self, role: &str) -> String {
        assert!(
            (1..=8).contains(&role.len())
                && role
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
            "fixture role '{role}' must be 1 to 8 of a-z and 0-9"
        );
        format!("{}{role}", self.prefix)
    }

    /// A client that logs in as `account` and targets `database`.
    pub fn client(&self, account: &str, password: &str, database: &str) -> ArangoClient {
        ArangoClient::with_socket(self.socket.clone(), database, account, password)
    }

    /// Delete every account and database whose name starts with the prefix,
    /// returning what could not be listed or deleted. Every removal is tried
    /// even when an earlier one fails.
    async fn remove_all(&self) -> Vec<(String, ArangoError)> {
        let sys = self.root();
        let mut failed = Vec::new();
        for (path, name) in [("user", "/user"), ("database", "")] {
            let listing = match sys.get(path).await {
                Ok(listing) => listing,
                Err(e) => {
                    failed.push((path.to_owned(), e));
                    continue;
                }
            };
            // An account is `{"user": name, ..}`, a database only its name.
            let names = listing["result"].as_array().into_iter().flatten();
            let ours = names
                .filter_map(|entry| entry.pointer(name)?.as_str())
                .filter(|name| name.starts_with(&self.prefix));
            for name in ours {
                let deleted = match name_segment("test fixture name", name) {
                    Ok(segment) => sys.delete(&format!("{path}/{segment}")).await,
                    Err(refused) => Err(refused),
                };
                if let Err(e) = deleted {
                    failed.push((format!("{path}/{name}"), e));
                }
            }
        }
        failed
    }
}

/// Run `f` with a server that has logins on, then remove what it made there,
/// whether or not `f` panicked (s35).
///
/// For a test of code that makes accounts and databases itself. Every name it
/// makes must come from [`AuthServer::name`]: only names with this run's prefix
/// are removed. The prefix holds the process id and a counter, so no other
/// test, and nothing that was on the server before, has one.
///
/// Skips and panics as [`with_temp_accounts`] does, and takes the same `tag`.
pub async fn with_auth_server<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(AuthServer) -> Fut,
    Fut: Future<Output = ()>,
{
    let Some((socket, root_password)) = auth_server_from_env(tag) else {
        return;
    };
    let prefix = format!(
        "{tag}-{}-{}-",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let server = || AuthServer {
        socket: socket.clone(),
        root_password: root_password.clone(),
        prefix: prefix.clone(),
    };
    let ours = server();
    // Leftovers from a killed run with this process id are ours. A failure here
    // is a refused `root`, which is never expected on a server a runner made.
    if let Some((what, e)) = ours.remove_all().await.into_iter().next() {
        panic!("clearing '{what}' as root before the test failed: {e}");
    }

    let outcome = AssertUnwindSafe(async { f(server()).await })
        .catch_unwind()
        .await;

    for (what, e) in ours.remove_all().await {
        eprintln!("warning: failed to remove test fixture '{what}': {e}");
    }
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

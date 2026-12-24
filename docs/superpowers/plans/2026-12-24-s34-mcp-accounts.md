# s34: MCP Calls Run as the Caller's Own ArangoDB Account Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A client entry may name its own ArangoDB account. Every MCP call from that client then logs in to ArangoDB as that account, against that client's own database and no other.

**Architecture:** The clients file gains an optional `arango_user`. At startup the endpoint reads that account's password from a file in a users folder. `require_bearer` already attaches a server-side `Authority` to each request, and that `Authority` now carries the login. `PoolCache::entry_for` builds the pool with it and refuses every database but the client's own. In `hades-core`, `ConnectionPolicy` gains a `DatabaseScope`, so the provisioning-write gate checks the client's own database by exact name. The password type prints as hidden.

**Tech Stack:** Rust 2024, axum 0.8, rmcp 3.x, serde_yaml, clap 4. Python 3 for the test runner. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g7-user-owned-databases-design.md`, sections 1, 2, 3 and 6, and the Checks that belong to them. The owner approved it on the hub as q-my1s738j (2026-12-24).

**Not in this plan:** the `hades user` admin command (spec section 4, step s35), and the VM 180 deploy with the laptop as first user (step s36). Until s35, a test or an operator makes accounts and grants by hand. The user setup runbook in `deploy/systemd/README.md` and the pointer in `docs/installation.md` (spec section 7) land with s35, when the command they describe exists.

## Global Constraints

- Authority comes from the transport, never from request bytes. The account reaches a call only through the `Authority` that `require_bearer` writes.
- A password or token never appears in a command line, a log line, an error, a response, the clients file or the repository. Errors name the client and the path, never file content.
- The clients file still refuses unknown fields. `arango_user` is the one new field and is optional.
- An entry without `arango_user` behaves exactly as it does today, in every path.
- The proxies do not change. Tests here do not run through a proxy. The deployed proxy is checked in s36.
- Refusal text states what is held and names no next action for an agent (s27). `directive_phrases` in `mcp_protocol_tests.rs` must find nothing in a new refusal.
- Comments explain why, and cite g7 or s34 where the code is new.
- Tests write only to databases made for the test. Nothing here contacts a live server.
- `CHANGELOG.md` gets one entry under `[Unreleased]`, in the last task's commit.
- The build machine has no Docker and no test `arangod`. The runner commands in Tasks 7 and 8 are run by the pull request's CI job "Isolated database contracts": push the branch and read that job's log. Nobody starts a second `arangod` on the backend host for this.

## Review Focus

Each line is pinned by a test in the task named.

1. A password file ends in a newline, as every editor writes it. The login uses the content without that one trailing newline, and keeps inner and leading spaces (Task 4).
2. A user holds no database and has tier `provision`. No provisioning write may fall back to the prefix rule (Task 2).
3. The endpoint's prefix happens to match another user's database name. The caller is still refused it (Tasks 2 and 5).
4. Two accounts reach the same database name. Their pools are never shared (Task 5).
5. A login that ArangoDB refuses. The error names neither the password nor the `Authorization` header (Task 7).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/config/password.rs` | New. The `Password` type. |
| `crates/hades-core/src/config/{mod,types,snapshot}.rs`, `db/transport.rs` | The password field takes the new type. |
| `crates/hades-core/src/service.rs` | `DatabaseScope`, the exact-name gate, the create refusal. |
| `crates/hades-core/src/test_support.rs` | `with_temp_accounts`, a fixture of accounts on a server with logins on. |
| `crates/hades-core/tests/account_wall.rs` | New. ArangoDB itself refuses, with no HADES check in the path. |
| `crates/hades-cli/src/commands/mcp_clients.rs` | `arango_user` and its rules. `policy_for` sets the scope. |
| `crates/hades-cli/src/commands/mcp_accounts.rs` | New. Password files and the startup refusals. |
| `crates/hades-cli/src/commands/mcp_server.rs` | `Authority`, `DbTarget` and `PoolCache` carry the login. |
| `crates/hades-cli/src/commands/daemon.rs`, `src/main.rs` | Two flags and the wiring. |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | The end to end test over MCP, beside the daemon tests already there. |
| `scripts/test_isolated_database.py`, `.github/workflows/ci.yml` | An `--accounts` mode with logins on, and its CI step. |
| `docs/mcp-deployment.md`, `docs/specs/workstation-specific-tests.md`, `deploy/systemd/README.md`, `CHANGELOG.md` | Documents. |

---

### Task 1: A password that prints as hidden

**Files:**
- Create: `crates/hades-core/src/config/password.rs`
- Modify: `crates/hades-core/src/config/mod.rs`, `config/types.rs:69-73,226-231,254-256`, `config/snapshot.rs:99,191`, `db/transport.rs:156`
- Modify (test literals only): `config/snapshot.rs` tests, `ingest_jobs/records.rs:967`, `crates/hades-cli/tests/daemon_shutdown.rs:14`

**Interfaces:**
- Produces: `hades_core::config::Password`
  - `Password::new(value: impl Into<String>) -> Password`
  - `Password::expose(&self) -> &str`
  - `impl Debug` writes exactly `<hidden>`
  - `impl From<String>` and `impl From<&str>`
  - derives `Clone, PartialEq, Eq`. No `Display`, no `Serialize`, no `Deserialize`.
- Produces: `DatabaseConfig.password: Option<Password>`, still `#[serde(skip)]`. `require_password(&self) -> anyhow::Result<&str>` keeps its signature.

- [ ] **Step 1: Write the failing tests** in `config/password.rs`

```rust
#[test]
fn a_password_prints_as_hidden() {
    let password = Password::new("s3cret-value");
    assert_eq!(format!("{password:?}"), "<hidden>");
    assert_eq!(password.expose(), "s3cret-value");
}

#[test]
fn a_config_never_prints_its_password() {
    let mut config = crate::config::HadesConfig::default();
    config.database.password = Some("s3cret-value".into());
    let shown = format!("{config:?}");
    assert!(!shown.contains("s3cret-value"), "{shown}");
    assert!(shown.contains("<hidden>"), "{shown}");
}
```

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-core --lib config::password`
Expected: FAIL to compile, `Password` not found.

- [ ] **Step 3: Add `Password` and change the field type.** The snapshot envelope keeps `password: Option<String>` on the wire, converting at `snapshot.rs:99` and `:191`, so the sealed format does not change. The header at `transport.rs:156` is built from `expose()`.

- [ ] **Step 4: Run the crate's tests**

Run: `cargo test -p hades-core --lib config:: && cargo test -p hades-core --lib ingest_jobs:: && cargo build -p hades-cli --tests`
Expected: PASS, and the build has no warnings.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core crates/hades-cli/tests/daemon_shutdown.rs
git commit -m "Give the database password a type that prints as hidden (s34)"
```

---

### Task 2: A client with an account provisions its own database only

**Files:**
- Modify: `crates/hades-core/src/service.rs:49-88` (the struct), `:110-148` (three constructors), `:151-169` (`permits_database`), `:429-476` (the gate and the create arm)
- Test: the `provisioning_target_tests` module in the same file

**Interfaces:**
- Produces:

```rust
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
```

- Produces: `ConnectionPolicy.database_scope: DatabaseScope`. All three constructors set `Transport`.
- `permits_database(&self, name: &str) -> bool`: after the `allow_provisioning` check, `Own(own)` returns `own.as_deref() == Some(name)`. The prefixes are not consulted. `Transport` keeps today's logic unchanged.
- The six-command gate keeps its command list. Its message depends on the scope:
  - `Own(Some(own))`: `provisioning writes land only in this client's own database '{own}'; '{name}' is not it`
  - `Own(None)`: `this client holds no database, so no provisioning write can land; '{name}' was refused`
  - `Transport`: today's text, unchanged.
- A new arm before the existing create arm: `DbCreateDatabase` under any `Own(_)` answers `ACCESS_DENIED` with `a client with its own database account holds one database and creates none; '{name}' was not created`.

- [ ] **Step 1: Write the failing tests**, using the module's `refused`, `schema_init` and `ingest_start` helpers. The mock's database is `fixture`.

```rust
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
        let error = refused(own(Some("alpha_kb")), Some("fixture"), request).await;
        assert_eq!(
            error,
            "provisioning writes land only in this client's own database 'alpha_kb'; \
             'fixture' is not it"
        );
    }
    let error = refused(own(None), Some("fixture"), schema_init(false)).await;
    assert!(error.starts_with("this client holds no database"), "{error}");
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
```

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-core --lib service::`
Expected: FAIL to compile, `DatabaseScope` not found.

- [ ] **Step 3: Implement the enum, the field, `permits_database` and the two gate changes.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-core --lib service::`
Expected: PASS, including every test that was there before.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/service.rs
git commit -m "Gate an account client's provisioning writes on its own database (s34)"
```

---

### Task 3: `arango_user` in the clients file

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs:40-57` (`Client`, `FileEntry`), `:78-154` (`load`), `:160-185` (test builders), `:216-237` (`policy_for`)
- Test: the `tests` module in the same file

**Interfaces:**
- Consumes: `hades_core::service::DatabaseScope` (Task 2).
- Produces: `Client.arango_user: Option<String>`, read from an optional `arango_user` field.
- Produces: `ClientSet::with_account(self, client: &str, arango_user: &str) -> Self`, test-only, beside `with_default_db`.
- `policy_for`: for a client with `arango_user`, in both tiers, sets `policy.database_scope = DatabaseScope::Own(client.default_db.clone())`. A client without one keeps `Transport`.
- Rules `load` adds. Each error starts `MCP client '{name}' in {path}:` like the others:
  - `arango_user` follows the client name rule (`valid_name`): 1 to 32 characters of `a-z`, `0-9`, `-` and `_`, starting with a letter or digit.
  - `root` and `hades` are refused as reserved.
  - No two entries share an `arango_user`.
  - An entry with an account shares its `default_db` with no other entry. The error names both clients. Entries without an account may still share one.
  - `default_db` stays optional beside an account. Without it the user holds no database.

- [ ] **Step 1: Write the failing tests**, using the module's `write`, `load_err`, `ALPHA` and `BETA` helpers.

```rust
const ACCOUNT: &str = "clients:\n  - name: alpha\n    tier: read\n    token_sha256: {A}\n    \
                       arango_user: alpha\n    default_db: alpha_kb\n";

#[test]
fn an_entry_may_name_its_account() {
    let (_dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
    let set = ClientSet::load(&path).unwrap();
    assert_eq!(set.clients()[0].arango_user.as_deref(), Some("alpha"));
    assert_eq!(set.clients()[0].default_db.as_deref(), Some("alpha_kb"));
}

#[test]
fn an_account_may_hold_no_database_yet() {
    let body = ACCOUNT.replace("{A}", ALPHA).replace("    default_db: alpha_kb\n", "");
    let (_dir, path) = write(&body);
    assert_eq!(ClientSet::load(&path).unwrap().clients()[0].default_db, None);
}

#[test]
fn a_bad_or_reserved_account_name_stops_the_load() {
    for bad in ["root", "hades", "Alpha", "", "a b", "-lead"] {
        let m = load_err(&ACCOUNT.replace("{A}", ALPHA).replace("arango_user: alpha", &format!("arango_user: '{bad}'")));
        assert!(m.contains("'alpha'") && m.contains("arango_user"), "{bad}: {m}");
    }
}
```

Add three more in the same style, each asserting the message names the client:
- `two_entries_cannot_share_an_account`
- `an_account_shares_its_database_with_no_other_entry` (the second entry has no account and names the same `default_db`, and the message names both clients)
- `entries_without_an_account_may_still_share_a_default` (loads cleanly)

And for `policy_for`:

```rust
#[test]
fn an_account_sets_the_own_database_scope_in_both_tiers() {
    let endpoint = endpoint_with_provisioning(); // the module's helper at mcp_clients.rs:470
    for tier in [ClientTier::Read, ClientTier::Provision] {
        let client = Client { name: "alpha".into(), tier, default_db: Some("alpha_kb".into()), arango_user: Some("alpha".into()) };
        let policy = policy_for(&endpoint, &client).unwrap();
        assert_eq!(policy.database_scope, DatabaseScope::Own(Some("alpha_kb".into())));
    }
    let plain = Client { name: "beta".into(), tier: ClientTier::Provision, default_db: Some("beta_kb".into()), arango_user: None };
    assert_eq!(policy_for(&endpoint, &plain).unwrap().database_scope, DatabaseScope::Transport);
}
```

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_clients`
Expected: FAIL to compile, no field `arango_user`.

- [ ] **Step 3: Implement the field, the rules and the `policy_for` change.** The shared-database rule needs every entry, so check it after the loop.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_clients`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_clients.rs
git commit -m "Let a clients file entry name its ArangoDB account (s34)"
```

---

### Task 4: Password files and the startup refusals

**Files:**
- Create: `crates/hades-cli/src/commands/mcp_accounts.rs`
- Modify: `crates/hades-cli/src/commands/mod.rs` (declare the module)

**Interfaces:**
- Consumes: `ClientSet::clients()`, `Client.arango_user` (Task 3), `Password` (Task 1).
- Produces:

```rust
/// One client's ArangoDB login.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Account {
    pub user: String,
    pub password: Password,
}

/// The login of every client that has an account, keyed by client name.
#[derive(Debug, Clone, Default)]
pub struct AccountSet { /* private */ }

impl AccountSet {
    pub fn load(clients: &ClientSet, users_dir: Option<&Path>, require_accounts: bool) -> Result<Self>;
    pub fn for_client(&self, client: &str) -> Option<Arc<Account>>;
    pub fn len(&self) -> usize;
    /// Test-only: (client name, account, password).
    #[cfg(test)]
    pub(crate) fn from_entries(entries: &[(&str, &str, &str)]) -> Self;
}
```

- The password file is `<users_dir>/<arango_user>.password`. Its content is the password, less one trailing `\n` or `\r\n`. Nothing else is trimmed.
- `load` stops on each of these. The message names the client and the path, and never any file content:
  - `require_accounts` is true and an entry has no `arango_user`. The message names `--mcp-require-accounts`.
  - an entry has an account and `users_dir` is `None`. The message names `--mcp-users-dir` and `HADES_MCP_USERS_DIR`.
  - the file is missing
  - the path is not a regular file (checked with `symlink_metadata`, so a symlink is refused)
  - any of the mode bits `0o007` is set: "readable by others"
  - the password is empty after the newline is removed
- With no account in the clients file, `load` succeeds with an empty set and never looks at `users_dir`.

- [ ] **Step 1: Write the failing tests.** Two helpers in the test module:
  - `users_dir(files: &[(&str, &str, u32)]) -> tempfile::TempDir` writes one `<account>.password` per entry, with that content and that mode (`PermissionsExt`).
  - `one_account(name: &str) -> ClientSet` is one `read` client called `name` whose account is also `name`, built with `ClientSet::from_entries(...).with_account(...)`.

```rust
#[test]
fn a_password_file_is_read_without_its_last_newline() {
    // Review Focus 1.
    let dir = users_dir(&[("alpha", " two words \n", 0o640)]);
    let set = AccountSet::load(&one_account("alpha"), Some(dir.path()), false).unwrap();
    let account = set.for_client("alpha").unwrap();
    assert_eq!(account.user, "alpha");
    assert_eq!(account.password.expose(), " two words ");
}

#[test]
fn a_refusal_never_carries_the_password() {
    let dir = users_dir(&[("alpha", "s3cret-value\n", 0o644)]);
    let m = format!("{:#}", AccountSet::load(&one_account("alpha"), Some(dir.path()), false).unwrap_err());
    assert!(m.contains("'alpha'") && m.contains("readable by others"), "{m}");
    assert!(m.contains("alpha.password"), "{m}");
    assert!(!m.contains("s3cret-value"), "{m}");
}
```

Add one test per remaining refusal, each asserting the client name and the phrase in quotes:
- `no_users_folder_stops_the_load` ("--mcp-users-dir")
- `a_missing_password_file_stops_the_load` ("is missing")
- `a_symlinked_password_file_stops_the_load` ("not a regular file")
- `an_empty_password_stops_the_load`, for an empty file and for a file holding only `\n` ("is empty")
- `require_accounts_refuses_an_entry_without_one` ("--mcp-require-accounts")
- `no_accounts_needs_no_users_folder` (loads, `len() == 0`, with `users_dir` set to a path that does not exist)

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_accounts`
Expected: FAIL to compile, module not found.

- [ ] **Step 3: Implement `mcp_accounts.rs`.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_accounts`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_accounts.rs crates/hades-cli/src/commands/mod.rs
git commit -m "Read each client's ArangoDB password from its own file at startup (s34)"
```

---

### Task 5: A call runs as the caller's account, in its own database

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs:116-168` (`ClientPolicies`), `:267-366` (`PoolCache`), `:378-392` (`Authority`, `DbTarget`), `:1149-1192` (`call`)
- Test: the `tests` module in the same file, beside the s30 allowlist tests at `:2544`

**Interfaces:**
- Consumes: `AccountSet`, `Account` (Task 4).
- Produces:
  - `Authority.account: Option<Arc<Account>>`
  - `DbTarget.account: Option<Arc<Account>>`. `DbTarget` keeps its derives. Existing literals add `account: None`.
  - `ClientPolicies::new(clients: ClientSet, accounts: &AccountSet, endpoint: &ConnectionPolicy) -> Result<Self>`, one new argument on the signature at `:125`. `ClientPolicies::single` sets `account: None`.
  - `call` copies `Authority.account` into the `DbTarget`.
- `PoolCache::entry_for` when `target.account` is `Some(account)`:
  - Own database is `target.client_default`. If it is `None`, refuse with exactly `this client holds no database`.
  - If the call names a database other than its own, refuse with exactly `database '{name}' is not held for this client (held: {own})`. No pool is built.
  - Otherwise build the pool from the base config with the database name, `username = account.user` and `password = account.password`.
  - `allowed`, the endpoint default and the provisioning prefixes are never consulted for this client.
- The pool map is keyed by the login as well as the database: `HashMap<(Option<String>, String), DbEntry>`, where the first part is the account's user, and `None` for the shared login.
- `PoolCache::new` keeps its signature.
- When `target.account` is `None`, `entry_for` behaves exactly as today.

- [ ] **Step 1: Write the failing tests.**

```rust
fn account(user: &str) -> Option<Arc<Account>> {
    Some(Arc::new(Account { user: user.into(), password: format!("pw-{user}").into() }))
}

/// A target for a client with an account.
fn ta(named: Option<&str>, own: Option<&str>, user: &str) -> DbTarget {
    DbTarget { named: named.map(str::to_string), client_default: own.map(str::to_string), account: account(user) }
}

/// An endpoint that serves a default, one extra database and one prefix.
fn wide_cache() -> PoolCache {
    PoolCache::new(test_config(), &["weavertools_v2".to_string()], vec!["mcp_".to_string()]).unwrap()
}

#[tokio::test]
async fn an_account_client_gets_its_own_database_under_its_own_login() {
    let cache = wide_cache();
    for named in [None, Some("alpha_kb")] {
        let (config, pool) = cache.entry_for(&ta(named, Some("alpha_kb"), "alpha")).await.unwrap();
        assert_eq!(pool.database(), "alpha_kb");
        assert_eq!(config.database.username, "alpha");
        assert_eq!(config.database.password.as_ref().map(|p| p.expose()), Some("pw-alpha"));
    }
}

#[tokio::test]
async fn an_account_client_is_refused_every_other_database() {
    let cache = wide_cache();
    // The endpoint default, an --mcp-dbs name, a provisionable name (Review
    // Focus 3) and another client's database.
    for other in ["bident_burn", "weavertools_v2", "mcp_beta", "beta_kb"] {
        let err = cache.entry_for(&ta(Some(other), Some("alpha_kb"), "alpha")).await.unwrap_err();
        assert_eq!(err, format!("database '{other}' is not held for this client (held: alpha_kb)"));
    }
}

#[tokio::test]
async fn an_account_client_with_no_database_is_refused() {
    let cache = wide_cache();
    for named in [None, Some("bident_burn"), Some("mcp_beta")] {
        let err = cache.entry_for(&ta(named, None, "alpha")).await.unwrap_err();
        assert_eq!(err, "this client holds no database");
    }
}

#[tokio::test]
async fn two_logins_never_share_a_pool() {
    // Review Focus 4. The clients file forbids this pairing; the cache must
    // not depend on that.
    let cache = wide_cache();
    let a = cache.entry_for(&ta(None, Some("bident_burn"), "alpha")).await.unwrap();
    let b = cache.entry_for(&ta(None, Some("bident_burn"), "beta")).await.unwrap();
    let shared = cache.entry_for(&t(None, None)).await.unwrap();
    assert!(!Arc::ptr_eq(&a.1, &b.1) && !Arc::ptr_eq(&a.1, &shared.1));
    assert_eq!(b.0.database.username, "beta");
    assert_eq!(shared.0.database.username, test_config().database.username);
}

#[test]
fn the_new_refusals_read_as_a_catalog() {
    for text in [
        "database 'x' is not held for this client (held: alpha_kb)",
        "this client holds no database",
    ] {
        assert!(directive_phrases(text).is_empty(), "{text}");
    }
}
```

`directive_phrases` lives in `mcp_protocol_tests.rs`. Put the last test there, or widen the helper to `pub(super)`.

Add `a_clients_account_reaches_its_authority`: build `ClientPolicies::new` from a `ClientSet` with one account client and `AccountSet::from_entries`, call `authorize(token)`, and assert the `Authority` carries that account's user, the client's `default_db`, and `DatabaseScope::Own` in its policy. A second client without an account gets `account: None` and `DatabaseScope::Transport`.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_`
Expected: FAIL to compile, no field `account`.

- [ ] **Step 3: Implement the changes.** In `daemon.rs:313`, pass `&AccountSet::default()` for now so the crate builds. Task 6 replaces it.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_`
Expected: PASS, including every s11 and s30 test that was there before.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands
git commit -m "Run each MCP call as the caller's account, in its own database only (s34)"
```

---

### Task 6: The two flags and the startup wiring

**Files:**
- Modify: `crates/hades-cli/src/main.rs:214-300` (the `Daemon` flags), `:787-830` (building `McpOptions`), the `format_contract_tests` module
- Modify: `crates/hades-cli/src/commands/daemon.rs:34-65` (`McpOptions`), `:292-338` (`prepare_mcp`)

**Interfaces:**
- Consumes: `AccountSet::load`, `ClientPolicies::new` (Tasks 4 and 5).
- Produces two flags, both with `requires = "mcp_bind"` as `--mcp-guided-reading` has:
  - `--mcp-users-dir <DIR>`, env `HADES_MCP_USERS_DIR`
  - `--mcp-require-accounts`, env `HADES_MCP_REQUIRE_ACCOUNTS`
- Produces: `McpOptions.users_dir: Option<PathBuf>` and `McpOptions.require_accounts: bool`.
- `prepare_mcp` loads the accounts right after the clients file, before the policy and TLS, so a bad account stops startup before the listener opens. It logs the count of accounts beside the client names, and nothing from a file.

- [ ] **Step 1: Write the failing tests** in `format_contract_tests`

```rust
#[test]
fn the_account_flags_parse_and_need_the_endpoint() {
    let base = ["hades", "daemon", "--mcp-bind", "127.0.0.1:10443",
        "--mcp-clients-file", "/c", "--mcp-tls-cert", "/crt", "--mcp-tls-key", "/key"];
    let with = [&base[..], &["--mcp-users-dir", "/etc/hades/users", "--mcp-require-accounts"]].concat();
    assert!(Cli::try_parse_from(with).is_ok());
    for alone in [&["--mcp-users-dir", "/u"][..], &["--mcp-require-accounts"][..]] {
        let args = [&["hades", "daemon"][..], alone].concat();
        assert!(Cli::try_parse_from(args).is_err(), "{alone:?}");
    }
}
```

The second half holds only while `HADES_MCP_BIND` is unset in the test process, which is the case for every test in this module.

In `daemon.rs`, beside the `prepare_mcp` tests at `:742-771` and with their `with(&clients, port)` fixture, add `a_bad_account_stops_prepare_mcp`: a clients file with one account entry, a users folder without its password file, and `users_dir` set to that folder. Assert `prepare_mcp` fails, and that the error names the client and "is missing". Then write the password file, mode 0640, and assert `prepare_mcp` succeeds.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades format_contract_tests && cargo test -p hades-cli --bin hades commands::daemon`
Expected: FAIL, unknown argument `--mcp-users-dir`.

- [ ] **Step 3: Add the flags, the two options and the `prepare_mcp` call.** Remove the placeholder from Task 5.

- [ ] **Step 4: Run every unit test in both crates**

Run: `cargo test --workspace --lib --bins`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/main.rs crates/hades-cli/src/commands/daemon.rs
git commit -m "Add --mcp-users-dir and --mcp-require-accounts to the daemon (s34)"
```

---

### Task 7: A test server with logins on, and proof that ArangoDB is the wall

**Files:**
- Modify: `scripts/test_isolated_database.py` (a new `--accounts` mode)
- Modify: `crates/hades-core/src/test_support.rs`
- Create: `crates/hades-core/tests/account_wall.rs`
- Modify: `.github/workflows/ci.yml:190-191` (a second runner step)

**Interfaces:**
- The runner's `--accounts` flag joins the group that holds `--contract` and `--mcp-authored`. In that mode:
  - arangod starts with `--server.authentication true`, `--server.authentication-unix-sockets true` and `--server.jwt-secret-keyfile`, as `scripts/verify_database_acl.py:41,87-88` does. The key file is made in the run's private folder, mode 0600.
  - Readiness and setup calls carry a superuser JWT made from that key. The plain `api()` call would get 401 and must not be read as a crash.
  - The runner sets the ArangoDB root user's password to a fresh random value with one `PATCH /_api/user/root`.
  - Tests get `ARANGO_AUTH_SOCKET`, `ARANGO_AUTH_ROOT_PASSWORD` and `ARANGO_AUTH_TESTS=1`. They do not get `ARANGO_SOCKET`, `ARANGO_PASSWORD` or `ARANGO_TESTS`.
  - It runs `-p hades-core --test account_wall`, then `-p hades-cli --test codebase_lifecycle account_wall_` (Task 8), and returns.
- Produces, in `test_support`:

```rust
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
    /// A client that logs in as `account` and targets `database`, built with
    /// `ArangoClient::with_socket` (`db/transport.rs:212`).
    pub fn client(&self, account: &TestAccount, database: &str) -> ArangoClient;
}

pub async fn with_temp_accounts<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(AccountFixture) -> Fut,
    Fut: Future<Output = ()>;
```

- `with_temp_accounts` follows `with_temp_db`: without `ARANGO_AUTH_SOCKET` it prints a skip line and returns, and with `ARANGO_AUTH_TESTS=1` a skip is a panic. It logs in as `root` with `ARANGO_AUTH_ROOT_PASSWORD`.
- It makes three databases and three accounts, with per-process names, and removes all six even when the test panics. Account names follow the client name rule in Task 3, since Task 8 writes them into a clients file.
- The grants it sets, and no others:

| Account | `_system` | shared's database | a's database | b's database |
|---|---|---|---|---|
| shared | `rw` | `rw` | `none` | `none` |
| a | `none` | no grant | `rw` | no grant |
| b | `none` | no grant | no grant | `rw` |

"No grant" is deliberate. It proves that a new account starts with no access.

- [ ] **Step 1: Write the failing test**, `crates/hades-core/tests/account_wall.rs`

```rust
use hades_core::db::ArangoError;
use hades_core::test_support::with_temp_accounts;

fn refused_by_arangodb(error: &ArangoError) -> bool {
    matches!(error,
        ArangoError::Api { status: 401 | 403, .. } | ArangoError::Http { status: 401 | 403, .. })
}

/// No HADES check is in this path: a bare client, one login, one database.
#[tokio::test]
async fn arangodb_itself_refuses_a_login_outside_its_own_database() {
    with_temp_accounts("wall", |fx| async move {
        for own in [&fx.a, &fx.b, &fx.shared] {
            fx.client(own, &own.database).get("collection").await
                .unwrap_or_else(|e| panic!("{} on its own database: {e}", own.user));
        }
        for (who, database) in [
            (&fx.a, &fx.b.database),
            (&fx.b, &fx.a.database),
            (&fx.a, &fx.shared.database),
            (&fx.a, &"_system".to_string()),
            (&fx.shared, &fx.a.database),
            (&fx.shared, &fx.b.database),
        ] {
            let error = fx.client(who, database).get("collection").await.unwrap_err();
            assert!(refused_by_arangodb(&error), "{} on {database}: {error}", who.user);
        }
    })
    .await;
}

/// Review Focus 5.
#[tokio::test]
async fn a_refused_login_names_no_secret() {
    with_temp_accounts("secret", |fx| async move {
        let wrong = hades_core::test_support::TestAccount {
            user: fx.a.user.clone(),
            password: "wrong-s3cret-value".into(),
            database: fx.a.database.clone(),
        };
        let error = fx.client(&wrong, &fx.a.database).get("collection").await.unwrap_err();
        assert!(refused_by_arangodb(&error), "{error}");
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains("wrong-s3cret-value") && !shown.contains("Basic "), "{shown}");
    })
    .await;
}
```

`ArangoClient::get(&self, path: &str)` is at `db/transport.rs:296`. `collection` lists the database's collections, which is a cheap read.

- [ ] **Step 2: Run it through the runner**

Run: `python3 scripts/test_isolated_database.py --docker --accounts`
Expected: FAIL, the runner refuses the unknown `--accounts`.

- [ ] **Step 3: Implement the runner mode, the fixture and the CI step.** The CI step runs the same command after the existing runner step.

- [ ] **Step 4: Run both runner modes**

Run: `python3 scripts/test_isolated_database.py --docker --accounts`
Expected: `account-wall-core: PASS`. The `codebase_lifecycle account_wall_` target passes with zero tests until Task 8.

Run: `python3 scripts/test_isolated_database.py --docker`
Expected: every existing target still passes. The default mode is unchanged.

On the build machine these two runs happen in CI (see Global Constraints). The task is done when the CI job shows both.

- [ ] **Step 5: Commit**

```bash
git add scripts/test_isolated_database.py crates/hades-core/src/test_support.rs crates/hades-core/tests/account_wall.rs .github/workflows/ci.yml
git commit -m "Test the account wall against an ArangoDB with logins on (s34)"
```

---

### Task 8: The wall, end to end over MCP

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (`PrivateMcp` gains a token, and one new test)

**Interfaces:**
- Consumes: `with_temp_accounts` (Task 7), the two flags (Task 6), and the file's own `Embedder`, `PrivateDaemon`, `mcp_endpoint_file` and `PrivateMcp`.
- `PrivateMcp` gains a `token: String` field. `connect(address)` keeps the token `private-fixture-token`. New: `connect_as(address, token: &str) -> Self`.
- New: `PrivateMcp::call_tool_result(&self, name: &str, arguments: Value) -> Value`, the raw JSON-RPC `result` object. A refusal from the pool lookup is plain text with `isError: true`, which `call_tool` cannot parse.

The test, `account_wall_over_mcp`. Model the daemon start, the stand-in embedder and the wait for an ingest on `mcp_ingestion_limit_and_tree_ownership_span_databases` in the same file.

- Setup inside `with_temp_accounts("mcpwall", ...)`:
  - A clients file with two entries: `alpha` (tier `provision`, account `fx.a.user`, database `fx.a.database`) and `beta` (tier `read`, account `fx.b.user`, database `fx.b.database`), each with its own token hash.
  - A users folder, mode 0750, with both password files, mode 0640.
  - The daemon runs as the shared account: `--db <fx.shared.database>`, `ARANGO_USERNAME` and `ARANGO_PASSWORD` set from `fx.shared`, and the three socket variables set from `ARANGO_AUTH_SOCKET`.
  - Flags: `--mcp-users-dir`, `--mcp-require-accounts`, `--mcp-ingest-root <tree>`, and `--mcp-db-prefix zz_unused_`, a prefix that matches neither user database.
- Assertions:
  1. As alpha, `db_schema_init` with no `db` succeeds. Its database matches no prefix, so the own-database rule let it through.
  2. As alpha, `ingest_start` with no `db` on a small tree, waited to completion, succeeds. Then `fx.client(&fx.a, &fx.a.database)` counts more than zero rows in the collection the ingest fills, and the same collection does not exist in `fx.b.database` (checked as `fx.b`). The daemon's own login holds `none` on that database, so only a child process that logged in as alpha could have written those rows. This is the test the spec asks for on the sealed config.
  3. As alpha, `ingest_start` and a read tool, each naming `fx.b.database`, return `isError: true` with exactly `database '<b>' is not held for this client (held: <a>)`.
  4. As alpha, a read tool naming `fx.shared.database`, the endpoint default, gets the same refusal form.
  5. As alpha, `db_create_database` named `zz_unused_x` answers `ACCESS_DENIED` with "creates none". Afterwards `fx.client(&fx.shared, "_system")` lists no database of that name.
  6. As beta, `orient` with no `db` reports `fx.b.database`.
  7. The daemon log holds none of the three passwords and neither token. Neither does any tool result this test received.

- [ ] **Step 1: Write the test and the two `PrivateMcp` additions.**

- [ ] **Step 2: Run it to see it exercise the wall**

Run: `python3 scripts/test_isolated_database.py --docker --accounts`
Expected: `account_wall_over_mcp` runs and PASSES, since Tasks 1 to 7 built what it checks. To see it fail first, run it once with the `--mcp-users-dir` argument removed from the daemon command. Expected then: the daemon exits at startup, and the log names client `alpha` and `--mcp-users-dir`. Put the argument back.

- [ ] **Step 3: Run the default mode**

Run: `python3 scripts/test_isolated_database.py --docker`
Expected: PASS. In that mode `account_wall_over_mcp` prints its skip line, because `ARANGO_AUTH_SOCKET` is not set.

- [ ] **Step 4: Commit**

```bash
git add crates/hades-cli/tests/codebase_lifecycle.rs
git commit -m "Prove the account wall end to end over MCP (s34)"
```

---

### Task 9: Documents

**Files:**
- Modify: `docs/mcp-deployment.md` ("Clients and credentials", near line 148, and the flag tables that list the `HADES_MCP_*` settings)
- Modify: `docs/specs/workstation-specific-tests.md` (the runner's `--accounts` mode, beside the `--docker` lines near 43)
- Modify: `deploy/systemd/README.md` (one sentence beside the `HADES_MCP_CLIENTS_FILE` lines near 199, naming `HADES_MCP_USERS_DIR` and `HADES_MCP_REQUIRE_ACCOUNTS` and pointing at `docs/mcp-deployment.md`)
- Modify: `CHANGELOG.md` (`[Unreleased]`, Added)

What `docs/mcp-deployment.md` must say, in the file's own voice:

- The `arango_user` field, with an example entry, and the five rules from Task 3.
- The users folder: `<dir>/<arango_user>.password`, root-owned, group `hades`, mode 0640, in a folder of mode 0750. `--mcp-users-dir` and `HADES_MCP_USERS_DIR`.
- `--mcp-require-accounts` and `HADES_MCP_REQUIRE_ACCOUNTS`: with it, an entry without an account stops startup.
- What changes for a client with an account: it reads and writes its own database only. `HADES_DATABASE`, `--mcp-dbs` and the prefixes add nothing for it. `db_create_database` is refused. The six provisioning writes land only in its own database. The two refusal texts, word for word.
- What the account needs in ArangoDB, as a short list: `rw` on its own database, `none` on `_system`, no other grant, and an explicit `none` for the shared `hades` account on that database. Say that an operator sets these on ArangoDB's own socket, because both proxies refuse `/_api/user`.
- What stays the same for an entry without an account: everything.
- One limit, stated plainly: the ingest folders are set for the whole endpoint, so two `provision` users can each ingest the same folder.

No box names, addresses or home paths. Example names are `laptop` and `reader`.

- [ ] **Step 1: Write the four documents.**

- [ ] **Step 2: Run the gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: all three pass with no warnings.

- [ ] **Step 3: Commit**

```bash
git add docs/mcp-deployment.md docs/specs/workstation-specific-tests.md deploy/systemd/README.md CHANGELOG.md
git commit -m "Document client accounts on the MCP endpoint (s34)"
```

---

## After the last task

The pull request body names the lines in CLAUDE.md that this change makes stale, for the owner to edit: the single `hades` ArangoDB user in "Critical rules" 1, and the MCP read scoping sentence beside it. It also says that s35 adds the admin command and s36 checks the deployed proxies.

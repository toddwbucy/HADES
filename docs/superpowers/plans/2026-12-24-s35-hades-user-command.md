# s35: The `hades user` Admin Command Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One CLI group, `hades user`, sets up and manages the users of the MCP endpoint: `add`, `list`, `transfer`, `rotate` and `remove`.

**Architecture:** The command is CLI only. It logs in to ArangoDB's own socket as `root` through one small trait, `UserBackend`, so every rule about order and stopping is tested against an in-memory fake with no server. It writes three kinds of file: a password file for each user in the users folder, a token file the operator names, and the clients file. While `user add` runs it keeps a setup record in the users folder, so a second run finishes a stopped one and continues only what the record says the first run made. A mark document inside each user database says HADES made it, and who owns it.

**Tech Stack:** Rust 2024 with std file locks and `/dev/urandom`, clap 4, serde_yaml, serde_json. Python 3 for the test runner. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g7-user-owned-databases-design.md`, section 4, the Checks that belong to it, and section 7. The owner approved it on the hub as q-my1s738j (2026-12-24).

**Not in this plan:** the deploy and the first real user (s36). The proxies. Any daemon command or MCP tool. Reloading the clients file without a restart.

## Before the first task

This branch was cut from `feat/s34-mcp-accounts` at `fd62ac3`. The s34 branch has a later commit, `b2161b5`, that holds the s34 documents. Task 8 edits those documents. So the branch takes in the tip of s34, or `main` once s34 is merged, before Task 1. Line numbers in this plan are from `fd62ac3`.

## Decisions for Todd

The design's default schema for a new user database is `config/schemas/codebase.yaml`, a path inside the repository. `hades user add` runs as root on the backend host, where the working folder is not a checkout. CLAUDE.md says ontology has no compile-time fallback, so compiling that file into the binary needs a ruling.

```decision s35-default-schema
question: Where does hades user add get its default schema file on a backend host with no repository checkout?
options:
- built-in: The binary carries the copy of config/schemas/codebase.yaml it was built with, and --schema names another file. It works from any folder. It is one more compiled-in piece beside CollectionProfile.
- flag-required: --schema is required on every user add and nothing is compiled in. The operator keeps the file on the backend host, and the default in the design goes away.
- repo-path: The default is the path config/schemas/codebase.yaml, read from the folder the command runs in. It fails with "file not found" anywhere but a checkout.
recommend: built-in
about: s35
```

With `built-in`, Task 4 adds one `include_str!` line and an optional `--schema`. With `flag-required`, Task 4 drops that line and makes `--schema` required. With `repo-path`, Task 4 gives `--schema` a default value and nothing else changes. Task 8's runbook shows the flag only when it is needed. The database still stores its own schema in every case, and the schema loader gains no fallback.

## Calls of mine

Each can be overruled before the build starts.

1. **All of it lives in `hades-cli`.** The clients file and the password reader are there already. `hades-core` gains one public constant and one test fixture.
2. **ArangoDB sits behind one trait.** The build machine has no test ArangoDB. With the trait, the order of steps, a stop at any step and every refusal get real unit tests.
3. **A stopped `add` is recorded in `<users dir>/<name>.setup.json`,** mode 0600. It is removed when the setup finishes. The model is the `db setup` ledger: intent is written before a request, and only an acknowledged step is continued.
4. **One kind of stop is not finished by a second run.** If the first run died inside the one request that makes the account or the database, nothing proves who made it. The second run refuses, and `user remove` clears the setup. The design forbids adopting. The ledger has the same rule (`workspace_setup/mod.rs:186-196`).
5. **The account carries no HADES mark.** ArangoDB's documentation says custom attributes in a user's `extra` are not preserved. So the setup record is the only proof that an account is ours.
6. **The mark is the document `hades_user_mark/mark`,** in a collection of its own. `db schema init --force` truncates `hades_schema`. The names `hades_setup` and `hades_workspace` switch search to the profile path (`embedding_profile/admission.rs:9-14`).
7. **The account name is the user name.** There is no `--account` flag. The design's example uses one name for both.
8. **`--clients-file` and `--users-dir` have no default.** They also read the daemon's own variables, `HADES_MCP_CLIENTS_FILE` and `HADES_MCP_USERS_DIR`. A default could edit a file the daemon does not read.
9. **The command does not make the users folder.** It refuses a missing one. The folder's group decides who can read every password.
10. **A password file takes the group of the users folder.** No group lookup is needed, and no test needs root.
11. **A secret is 32 bytes from `/dev/urandom`, written as 64 hex characters.** That is true for the token and for the password.
12. **The clients file is rewritten whole.** Every entry is kept, hand-made ones included. Comments in the file are lost, since `serde_yaml` does not keep them.
13. **Every rewrite is loaded by `ClientSet::load` before it replaces the file.** The command can then never write a clients file the daemon refuses.
14. **`--service-account` names the shared account,** default `hades`. The test server has no `hades` account. `user add` refuses when that account does not exist, because skipping its grant would leave the database open to a `hades` account made later.
15. **`user add` reads the grants back** and fails if the account holds anything but its own database.
16. **`user remove` needs `--force`,** as `db truncate` and `db purge` do. It also clears a stopped setup, and deletes only what the record says was made.
17. **`transfer` keeps no record.** Each of its steps can be repeated, and the mark and the clients file say how far it got. `transfer --new` makes the new owner with the `add` steps, minus the database.
18. **`user list` needs the root password, or `--files-only`.** A list that skipped the grants without saying so would read as a clean result.
19. **The root password file may have no permission for group or others.** That is stricter than a user's file. Giving both the file and `ARANGO_ROOT_PASSWORD` is refused.
20. **`rotate`, `remove` and `transfer` act on users only.** An entry without `arango_user` is refused by name.

## Global Constraints

- The command is CLI only. It adds no `DaemonCommand`, so neither the Unix socket nor the MCP endpoint can reach it. `dispatch.rs` and `service.rs` do not change.
- It connects to ArangoDB's own socket as `root`, never through `ArangoClient::from_config`. It refuses a proxy socket by name.
- The root password comes from `ARANGO_ROOT_PASSWORD` or from a file named on the command line. A password on the command line is refused.
- A password or token never appears in a command line, a log line, an error, a response, the clients file, the setup record or the repository. Every secret the command holds is a `hades_core::config::Password`. No function that takes one carries `#[instrument]` without `skip`.
- A generated password is written to its password file and nowhere else. A token is written to its token file, mode 0600, and nowhere else. The clients file gets the token's hash.
- The password file is `<users dir>/<arango_user>.password`, owned by whoever runs the command (root), group of the users folder, mode 0640. File modes are set with `set_permissions` after the file is made, never left to the umask.
- The grants `user add` leaves: `rw` for the account on its own database, `none` for the account on `_system`, `none` for the shared account on that database, and nothing else.
- The command never adopts an account or a database it did not make. It never drops a database (#118).
- `hades db setup` and its ledger are not used. No collection named `hades_setup` or `hades_workspace` is made.
- The default tier is `read`.
- No new dependency. Every dependency version lives in the root `Cargo.toml`.
- Every test writes only inside a `tempfile::tempdir()`, and only to accounts and databases it made. No test needs root. No test, example or default names `Conveyance_KG`.
- The build machine has no Docker and no test ArangoDB. A test whose name starts with `server_`, and all of Task 7, runs only in the pull request's CI job "Isolated database contracts", in the step "Account wall contracts with logins on". Local evidence for those is the build and the fixture's skip line. Push the branch and read that step's log.
- Comments explain why, and cite g7 or s35 where the code is new.
- `CHANGELOG.md` gets one entry under `[Unreleased]`, in the last task's commit.
- Agents do not edit `CLAUDE.md`. The stale lines are named at the end of this plan.

## Review Focus

Each line is pinned by a test in the task named.

1. The operator's umask is 077, or 000. The password file is still exactly 0640, the token file 0600 and a new clients file 0640 (Tasks 1 and 2).
2. A user or a database is named `123`, `true`, `null` or `off`. YAML reads those as a number or a word. The rewritten clients file still loads, with the same names (Task 2).
3. `--service-account` is mistyped, or the server has no `hades` account. `user add` refuses before it makes anything (Task 4).
4. The operator runs `user add` again after a stop, with another `--db`. It is refused, and the message names the database of the stopped setup (Task 4).
5. The first run died inside the one request that makes the account or the database. The second run adopts nothing and names the way out (Tasks 4 and 5).

## File Structure

| File | Change |
|---|---|
| `crates/hades-cli/src/commands/user_secrets.rs` | New. Random secrets, the token hash, where the root password comes from. |
| `crates/hades-cli/src/commands/user_store.rs` | New. The users folder: lock, password file, token file, setup record. |
| `crates/hades-cli/src/commands/mcp_accounts.rs` | `read_password` becomes the shared `read_secret_file`. |
| `crates/hades-cli/src/commands/mcp_clients.rs` | `ClientsDoc`, the safe rewrite of the clients file. `ClientTier` and `FileEntry` can be written. |
| `crates/hades-cli/src/commands/user_arango.rs` | New. `UserBackend`, the real one over `ArangoClient`, the fake, the grant check. |
| `crates/hades-cli/src/commands/user.rs` | New. The clap group, the shared arguments, `run`, the test fixtures. |
| `crates/hades-cli/src/commands/user_add.rs`, `user_transfer.rs`, `user_remove.rs`, `user_rotate.rs`, `user_list.rs` | New. One file for each subcommand. |
| `crates/hades-cli/src/main.rs`, `commands/mod.rs` | The `User` variant, its dispatch arm, the modules. |
| `crates/hades-core/src/db/transport.rs`, `db/mod.rs` | `DIRECT_SOCKET` becomes public. |
| `crates/hades-core/src/test_support.rs` | `with_auth_server`, a fixture that cleans up by name prefix. |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | The end to end test with the real binary and the real daemon. |
| `scripts/test_isolated_database.py` | One more target in the `--accounts` mode. |
| `deploy/systemd/README.md`, `docs/mcp-deployment.md`, `docs/installation.md`, `docs/model-operation-vocabulary.md`, `docs/specs/workstation-specific-tests.md`, `CHANGELOG.md` | Documents. |

## The command at a glance

```text
hades user add <name> --db <database> --token-file <FILE> [--tier read|provision] [--schema <FILE>]
hades user list [--files-only]
hades user transfer --db <database> --to <name> [--new --token-file <FILE> [--tier read|provision]]
hades user rotate <name> [--password] [--token-file <FILE>]
hades user remove <name> --force
```

Every subcommand also takes these:

| Flag | Also read from | Default |
|---|---|---|
| `--clients-file <FILE>` | `HADES_MCP_CLIENTS_FILE` | none, required |
| `--users-dir <DIR>` | `HADES_MCP_USERS_DIR` | none, required |
| `--arango-socket <PATH>` | nothing | `/run/arangodb3/arangodb.sock` |
| `--root-password-file <FILE>` | the password itself: `ARANGO_ROOT_PASSWORD` | none |
| `--service-account <NAME>` | nothing | `hades` |

`--db` is the global `--database` flag (`main.rs:42`). The command reads it from the command line only, never from `HADES_DATABASE`. The envelope commands are `user.add`, `user.list`, `user.transfer`, `user.rotate` and `user.remove`.

---

### Task 1: Secrets and the users folder

**Files:**
- Create: `crates/hades-cli/src/commands/user_secrets.rs`, `crates/hades-cli/src/commands/user_store.rs`
- Modify: `crates/hades-cli/src/commands/mcp_accounts.rs:62,99-127`, `commands/mcp_clients.rs:30` (`ClientTier` derives `serde::Serialize`), `commands/mod.rs`

**Interfaces:**
- Consumes: `hades_core::config::Password`, `ClientTier`.
- Produces, in `mcp_accounts.rs`: `pub(crate) fn read_secret_file(owner: &str, path: &Path, forbidden_mode: u32) -> Result<Password>`. It is today's `read_password` with two parameters. Messages start `{owner}: password file {path}`. `AccountSet::load` calls it with `format!("MCP client '{name}'")` and `0o007`, and every s34 test passes unchanged. With `0o077` the mode message is `is readable by group or others: remove every permission for both (mode 0600)`.
- Produces, in `user_secrets.rs`:

```rust
pub const ROOT_PASSWORD_ENV: &str = "ARANGO_ROOT_PASSWORD";

/// 32 bytes from /dev/urandom as 64 lowercase hex characters.
pub fn random_secret() -> Result<Password>;
/// `bytes` random bytes as lowercase hex, for ids and temporary names. Not a secret.
pub fn random_hex(bytes: usize) -> Result<String>;
/// The `token_sha256` of `token`: 64 lowercase hex.
pub fn sha256_hex(token: &Password) -> String;
/// The ArangoDB root password, from exactly one of the two places. `env_value`
/// is a parameter so that no test changes the process environment.
pub fn root_password(file: Option<&Path>, env_value: Option<String>) -> Result<Password>;
```

- `root_password` reads the file with `read_secret_file("the ArangoDB root user", path, 0o077)`. Both given, neither given, or an empty variable is an error that names `ARANGO_ROOT_PASSWORD` and `--root-password-file` and no value.
- Produces, in `user_store.rs`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddStep { Account, PasswordFile, Database, Schema, Mark, Grants, Client, Done }

/// What one unfinished `user add` has made so far. It holds no secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetupRecord {
    pub format: String,              // RECORD_FORMAT, any other value is refused on read
    pub name: String,
    pub database: Option<String>,    // None: a user made without a database
    pub tier: ClientTier,
    pub schema_sha256: Option<String>,
    pub setup_id: String,            // random_hex(16), also written into the mark
    pub next: AddStep,               // the first step that is not acknowledged
    pub in_flight: bool,             // the request of `next` was sent, or about to be
    pub token_sha256: Option<String>,
}
pub const RECORD_FORMAT: &str = "hades-user-setup-v1";

pub struct UsersDir { /* private */ }
impl UsersDir {
    /// Check the folder and take the lock on `<dir>/.lock`.
    pub fn open(dir: &Path) -> Result<Self>;
    /// Check the folder and take no lock. For `user list`.
    pub fn read_only(dir: &Path) -> Result<Self>;
    pub fn path(&self) -> &Path;
    pub fn gid(&self) -> u32;
    pub fn password_path(&self, account: &str) -> PathBuf;
    pub fn write_password(&self, account: &str, password: &Password) -> Result<()>;
    pub fn remove_password(&self, account: &str) -> Result<bool>;
    pub fn record(&self, name: &str) -> Result<Option<SetupRecord>>;
    pub fn save_record(&self, record: &SetupRecord) -> Result<()>;
    pub fn remove_record(&self, name: &str) -> Result<bool>;
    pub fn records(&self) -> Result<Vec<SetupRecord>>;
}

/// A new file, mode 0600, holding the token and one newline.
pub fn write_token_file(path: &Path, token: &Password) -> Result<()>;
/// The `token_sha256` of the token in `path`, or None when there is no file.
pub fn token_file_hash(path: &Path) -> Result<Option<String>>;
/// Write through a new file beside `path`, then rename. The mode, and the
/// owner and group when given, are set by chmod and chown before the rename.
/// `check` sees the new file first. If it fails, the new file is removed and
/// `path` is untouched. File and folder are synced.
pub(crate) fn write_atomic_checked(path: &Path, content: &[u8], mode: u32, uid: Option<u32>,
    gid: Option<u32>, check: impl FnOnce(&Path) -> Result<()>) -> Result<()>;
/// `write_atomic_checked` with a check that accepts everything.
pub(crate) fn write_atomic(path: &Path, content: &[u8], mode: u32, uid: Option<u32>, gid: Option<u32>) -> Result<()>;
```

- The folder checks, by `symlink_metadata`: it exists, it is a directory and not a link, and it has no permission for others. A missing folder is refused with `users folder {dir} is missing: make it root-owned, group hades, mode 0750 (deploy/systemd/README.md)`. The command never makes it.
- The lock is `std::fs::File::try_lock`. A held lock is refused with `another hades user command holds the lock on {dir}`.
- The files:

| File | Path | Mode | Group | How it is written |
|---|---|---|---|---|
| password | `<dir>/<account>.password` | 0640 | the folder's | `write_atomic`. The content is the password and one `\n`. |
| setup record | `<dir>/<name>.setup.json` | 0600 | left alone | `write_atomic` |
| lock | `<dir>/.lock` | 0600 | left alone | made once, never removed |
| token | the operator's path | 0600 | left alone | `create_new`, so an existing file or a link is never written through |

- [ ] **Step 1: Write the failing tests.** In `user_secrets.rs`:

```rust
#[test]
fn a_secret_is_64_hex_and_prints_as_hidden() {
    let (a, b) = (random_secret().unwrap(), random_secret().unwrap());
    for s in [&a, &b] {
        assert_eq!(s.expose().len(), 64);
        assert!(s.expose().bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
    }
    assert_ne!(a.expose(), b.expose());
    assert_eq!(format!("{a:?}"), "<hidden>");
    assert_eq!(sha256_hex(&Password::new("abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

#[test]
fn the_root_password_comes_from_exactly_one_place() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("root.pw");
    std::fs::write(&file, "from-file-s3cret\n").unwrap();
    std::fs::set_permissions(&file, Permissions::from_mode(0o600)).unwrap();
    assert_eq!(root_password(Some(&file), None).unwrap().expose(), "from-file-s3cret");
    assert_eq!(root_password(None, Some("from-env-s3cret".into())).unwrap().expose(), "from-env-s3cret");
    let both = root_password(Some(&file), Some("from-env-s3cret".into())).unwrap_err();
    let neither = root_password(None, None).unwrap_err();
    for m in [format!("{both:#}"), format!("{neither:#}")] {
        assert!(m.contains("ARANGO_ROOT_PASSWORD") && m.contains("--root-password-file"), "{m}");
        assert!(!m.contains("s3cret"), "{m}");
    }
    assert!(root_password(None, Some(String::new())).is_err());
    // Stricter than a user's file: the group may not read root's password.
    std::fs::set_permissions(&file, Permissions::from_mode(0o640)).unwrap();
    let m = format!("{:#}", root_password(Some(&file), None).unwrap_err());
    assert!(m.contains("group or others") && !m.contains("s3cret"), "{m}");
}
```

In `user_store.rs`, with a helper `users_folder(mode: u32) -> tempfile::TempDir`:

```rust
#[test]
fn the_daemon_reads_the_password_file_the_command_writes() {
    let dir = users_folder(0o750);
    let users = UsersDir::open(dir.path()).unwrap();
    users.write_password("laptop", &Password::new("first-s3cret")).unwrap();
    users.write_password("laptop", &Password::new("second-s3cret")).unwrap();
    let path = users.password_path("laptop");
    // Review Focus 1: chmod ignores the umask, so this holds under any umask.
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o7777, 0o640);
    let clients = ClientSet::from_entries(vec![("laptop".into(), ClientTier::Read, "t".into())])
        .with_account("laptop", "laptop");
    let set = AccountSet::load(&clients, Some(dir.path()), true).unwrap();
    assert_eq!(set.for_client("laptop").unwrap().password.expose(), "second-s3cret");
    // No temporary file is left behind.
    let mut names: Vec<_> = std::fs::read_dir(dir.path()).unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names, [".lock", "laptop.password"]);
}
```

Add these in the same style:
- `a_second_command_cannot_take_the_lock`: a second `UsersDir::open` on the same folder fails with "holds the lock". After the first is dropped it succeeds. `read_only` succeeds while the lock is held.
- `a_users_folder_that_is_missing_linked_or_open_to_others_is_refused`: one case each, for a missing path, a symlink to a good folder, and mode 0o755. Each message names the path.
- `a_token_file_is_new_private_and_never_overwritten`: mode is exactly 0600, the content is the token and `\n`, `token_file_hash` equals `sha256_hex`. A second write to the same path fails and leaves the content alone. A write through a symlink fails.
- `a_setup_record_round_trips_and_holds_no_secret`: save, read back equal, the file mode is 0600. A file with `"format": "x"` is refused. `records()` lists it. `remove_record` returns true once and false after.
- `a_file_mode_is_set_and_never_left_to_the_umask` (Review Focus 1): `write_atomic(path, b"x", 0o666, None, None)` leaves the mode at exactly 0666. A mode given only when the file is made loses the bits the umask names, so only a chmod passes. A `check` that fails in `write_atomic_checked` leaves the old bytes of `path` in place and no new file beside it.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::user_s`
Expected: FAIL to compile, modules not found.

- [ ] **Step 3: Implement the two modules and the `read_secret_file` change.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::user_s && cargo test -p hades-cli --bin hades commands::mcp_accounts`
Expected: PASS, including every s34 test in `mcp_accounts`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands
git commit -m "Write a user's password file, token file and setup record safely (s35)"
```

---

### Task 2: The clients file, edited safely

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs:54-64` (`FileEntry`), and a new `ClientsDoc` below `ClientSet`
- Test: the `tests` module in the same file

**Interfaces:**
- Consumes: `user_store::write_atomic_checked` (Task 1).
- `FileEntry` becomes `pub(crate)` with public fields. It derives `Debug, Clone, PartialEq, Eq, serde::Serialize` beside `Deserialize`. Its two optional fields get `skip_serializing_if = "Option::is_none"`.
- Produces:

```rust
/// The clients file as a document the `hades user` commands change (s35).
pub struct ClientsDoc { /* path, entries, whether the file existed */ }

impl ClientsDoc {
    /// The file must exist. With entries it must pass `ClientSet::load`. A
    /// file this command left with no entry is an empty document.
    pub fn load(path: &Path) -> Result<Self>;
    /// As `load`, but a missing file is an empty document. For the first `user add`.
    pub fn load_or_new(path: &Path) -> Result<Self>;
    pub fn entries(&self) -> &[FileEntry];
    pub fn entry(&self, name: &str) -> Option<&FileEntry>;
    /// The entry with an `arango_user` whose `default_db` is `database`.
    pub fn owner_of(&self, database: &str) -> Option<&FileEntry>;
    pub fn add(&mut self, entry: FileEntry) -> Result<()>;
    pub fn remove(&mut self, name: &str) -> Result<FileEntry>;
    pub fn set_default_db(&mut self, name: &str, database: Option<&str>) -> Result<()>;
    pub fn set_token_hash(&mut self, name: &str, token_sha256: &str) -> Result<()>;
    /// Replace the file. `new_file_gid` is used only when the file did not exist.
    pub fn save(&self, new_file_gid: u32) -> Result<()>;
}
```

- `save` writes two comment lines, then `serde_yaml::to_string` of `{clients: [...]}`, through `write_atomic_checked`. The comment lines are `# MCP clients. Written by hades user. Comments are not kept.` and `# Format: docs/mcp-deployment.md, "Clients and credentials".`
- The check is `ClientSet::load` on the new file. If it fails, the target is untouched and the load error is returned. With no entry the check is skipped and `clients: []` is written.
- An existing file keeps its owner, group and mode. A new file gets mode 0640 and `new_file_gid`.
- Entry order is kept. `add` appends.

- [ ] **Step 1: Write the failing tests**, with the module's `write`, `entry`, `ALPHA` and `BETA` helpers.

```rust
fn file_entry(name: &str, hash: &str, account: bool, db: Option<&str>) -> FileEntry {
    FileEntry { name: name.into(), tier: ClientTier::Read, token_sha256: hash.into(),
        default_db: db.map(str::to_string), arango_user: account.then(|| name.to_string()) }
}

#[test]
fn a_rewrite_keeps_hand_made_entries_and_loads_as_the_daemon_loads_it() {
    let (dir, path) = write(&format!(
        "# hand-made\nclients:\n{}    default_db: research_kg\n", entry("reader", "read", ALPHA)));
    let before = std::fs::metadata(&path).unwrap();
    let mut doc = ClientsDoc::load(&path).unwrap();
    doc.add(file_entry("laptop", BETA, true, Some("laptop_kb"))).unwrap();
    doc.save(before.gid()).unwrap();
    let set = ClientSet::load(&path).unwrap();
    assert_eq!(set.clients()[0].name, "reader");
    assert_eq!(set.clients()[0].default_db.as_deref(), Some("research_kg"));
    assert_eq!(set.clients()[1].arango_user.as_deref(), Some("laptop"));
    // The file keeps its mode, and no temporary file is left.
    let after = std::fs::metadata(&path).unwrap();
    assert_eq!(after.permissions().mode(), before.permissions().mode());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn names_that_yaml_reads_as_numbers_or_words_survive() {
    // Review Focus 2.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mcp-clients.yaml");
    let names = ["123", "true", "null", "off", "1e3", "0"];
    let mut doc = ClientsDoc::load_or_new(&path).unwrap();
    for (i, name) in names.iter().enumerate() {
        // Database names start with a letter, and may still be a YAML word.
        let db = ["no", "yes", "on", "y", "n", "inf"][i];
        doc.add(file_entry(name, &format!("{i:064x}"), true, Some(db))).unwrap();
    }
    doc.save(std::fs::metadata(dir.path()).unwrap().gid()).unwrap();
    let set = ClientSet::load(&path).unwrap();
    let got: Vec<_> = set.clients().iter().map(|c| c.name.as_str()).collect();
    assert_eq!(got, names);
    assert_eq!(set.clients()[0].default_db.as_deref(), Some("no"));
    // Review Focus 1: a new file is exactly 0640.
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o7777, 0o640);
}

#[test]
fn a_save_that_breaks_a_load_rule_changes_nothing() {
    let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
    let bytes = std::fs::read(&path).unwrap();
    let mut doc = ClientsDoc::load(&path).unwrap();
    // A second entry that names the account entry's database.
    doc.add(file_entry("beta", BETA, false, Some("alpha_kb"))).unwrap();
    let m = format!("{:#}", doc.save(0).unwrap_err());
    assert!(m.contains("'alpha'") && m.contains("'beta'"), "{m}");
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
```

Add these in the same style:
- `a_missing_file_is_an_empty_document_only_for_load_or_new`: `load` fails and names the path. `load_or_new` gives no entries.
- `add_refuses_a_name_that_is_there`, and `remove`, `set_default_db` and `set_token_hash` each fail for a name that is not there.
- `the_last_entry_can_be_removed`: after `remove` and `save` the file holds `clients: []`. `ClientSet::load` then fails with "names no client", and `ClientsDoc::load` reads the file as an empty document.
- `one_entry_changes_and_the_rest_do_not`: `set_token_hash` and `set_default_db(name, None)` on one of two entries. The other entry is equal before and after. A cleared `default_db` leaves no `default_db` key in the file.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_clients`
Expected: FAIL to compile, `ClientsDoc` not found.

- [ ] **Step 3: Implement `ClientsDoc`.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_clients`
Expected: PASS, including every s11, s30 and s34 test.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_clients.rs
git commit -m "Rewrite the clients file through the daemon's own loader (s35)"
```

---

### Task 3: ArangoDB as root, behind one trait

**Files:**
- Create: `crates/hades-cli/src/commands/user_arango.rs`
- Modify: `crates/hades-core/src/db/transport.rs:551` (`pub const DIRECT_SOCKET`), `crates/hades-core/src/db/mod.rs:20` (re-export it), `crates/hades-core/src/test_support.rs` (`with_auth_server`), `scripts/test_isolated_database.py:353-358`, `crates/hades-cli/src/commands/mod.rs`

**Interfaces:**
- Consumes: `ArangoClient::with_socket` (`db/transport.rs:212`), `ArangoPool::new`, `crud`, `schema_apply`, `dispatch::dispatch`.
- Produces, in `user_arango.rs`:

```rust
pub const MARK_COLLECTION: &str = "hades_user_mark";
pub const MARK_KEY: &str = "mark";
pub const MARK_FORMAT: &str = "hades-user-database-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grant { Rw, Ro, None, Unset }      // Display: rw, ro, none, unset

/// The record inside a user database that HADES made it, and for whom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mark { pub setup_id: String, pub owner: Option<String>, pub made_at: String }

/// What `hades user` asks of ArangoDB. `pub(crate)`, so the
/// `async_fn_in_trait` lint does not apply.
pub(crate) trait UserBackend {
    async fn account_exists(&self, account: &str) -> Result<bool>;
    async fn create_account(&self, account: &str, password: &Password) -> Result<()>;
    async fn set_password(&self, account: &str, password: &Password) -> Result<()>;
    /// False when the account was already gone.
    async fn delete_account(&self, account: &str) -> Result<bool>;
    async fn databases(&self) -> Result<Vec<String>>;
    async fn database_exists(&self, database: &str) -> Result<bool>;
    async fn create_database(&self, database: &str) -> Result<()>;
    async fn apply_schema(&self, database: &str, schema: &SchemaFile) -> Result<()>;
    async fn read_mark(&self, database: &str) -> Result<Option<Mark>>;
    async fn write_mark(&self, database: &str, mark: &Mark) -> Result<()>;
    async fn set_grant(&self, account: &str, database: &str, grant: Grant) -> Result<()>;
    /// Every grant the account holds by name, `"*"` included. Unset ones too.
    async fn explicit_grants(&self, account: &str) -> Result<BTreeMap<String, Grant>>;
    async fn login_works(&self, account: &str, password: &Password, database: &str) -> Result<bool>;
}

pub struct RootArango { /* socket, root password, a `_system` client, the config */ }
impl RootArango {
    pub async fn connect(config: &HadesConfig, socket: &Path, password: Password) -> Result<Self>;
}
impl UserBackend for RootArango { /* the table below */ }

/// Refuse `socket` when the config names it as a proxy socket.
pub fn refuse_proxy_socket(config: &HadesConfig, socket: &Path) -> Result<()>;
pub fn parse_explicit_grants(listing: &serde_json::Value) -> Result<BTreeMap<String, Grant>>;
/// What differs from the grants a user must hold. Empty when all is right.
pub(crate) async fn grant_differences<B: UserBackend>(
    arango: &B, account: &str, database: Option<&str>, service: &str) -> Result<Vec<String>>;

#[cfg(test)]
pub(crate) mod testing { pub struct FakeArango; pub struct Counted<B>; }
```

- `RootArango` sends these. Paths are under `/_db/_system/_api/` unless a database is named.

| Method | Request | Notes |
|---|---|---|
| `connect` | `GET user/root` | 401: `ArangoDB refused the root login on {socket}`. 403, here or on any later request under `user/`: `{socket} refused a request to /_api/user, as a HADES proxy does: give ArangoDB's own socket`. |
| `account_exists` | `GET user/{account}` | 404 is false |
| `create_account` | `POST user` with `user`, `passwd`, `active: true` | no grant is sent, and no `extra` |
| `set_password` | `PATCH user/{account}` with `passwd` | PATCH keeps the grants. PUT would reset them. |
| `delete_account` | `DELETE user/{account}` | 404 is `Ok(false)` |
| `databases`, `database_exists` | `GET database` | the `result` array |
| `create_database` | `POST database` with `name` | never a `users` field |
| `apply_schema` | on a root client for that database | Seeds `empty` through `dispatch::dispatch` and `DbSchemaInitParams` when `hades_schema` is missing or empty. Then `schema_apply::apply` with `force: true`, so a second run passes the in-use guard. |
| `read_mark` | `GET document/hades_user_mark/mark` in that database | 404 is `None`. Another `format` is an error. |
| `write_mark` | `crud::create_collection`, where 409 is fine, then `crud::upsert_documents` | the document also carries `format` and `made_by: "hades user add"` |
| `set_grant` | `PUT user/{account}/database/{database}` with `grant` | `Grant::Unset` is refused. The command never clears a grant. |
| `explicit_grants` | `GET user/{account}/database?full=true` | through `parse_explicit_grants` |
| `login_works` | `GET collection` as the account, in that database | 401 and 403 are false |

- `refuse_proxy_socket` refuses only when `config.database.sockets.fallback` is false and `socket` equals `sockets.readonly` or `sockets.readwrite`, as written or after `canonicalize`. With the fallback on, a configured socket may be ArangoDB's own (`transport.rs:143-146`), so nothing is refused by name there. The message names the socket, the config key and `--arango-socket`.
- `grant_differences` returns these lines. `list` prints them and `add` fails on any.

| Finding | Line |
|---|---|
| the account is missing | `account '{a}' does not exist` |
| own database is not `rw` | `'{a}' holds {got} on '{db}', expected rw` |
| `_system` is not an explicit `none` | `'{a}' holds {got} on _system, expected none` |
| any other database is `rw` or `ro` | `'{a}' holds {got} on '{other}', expected no grant` |
| the `*` grant is `rw` or `ro` | `'{a}' holds {got} on every database by default, expected none` |
| the shared account has no explicit `none` | `'{service}' holds {got} on '{db}', expected an explicit none` |

- `testing::FakeArango` keeps accounts, passwords, databases, schemas, marks and grants in memory. `FakeArango::new()` holds the account `hades` with `rw` on `_system`. `with_account(name)` and `with_database(name)` add one made by something else. Readers: `has_account`, `has_database`, `password_of`, `grant(account, database)`, `mark(database)`, `schema_applied(database)`.
- `testing::Counted<B>` wraps any `UserBackend`, the fake and the real one. It logs each call as `"{method} {arguments}"`, never a password. `fail_on(n)` makes the nth call from now fail before it reaches the backend. `lose_ack(method)` lets the next call of that method take effect and then fail. `calls()` is the log. `writes()` is the log without the read calls. `clear()` empties the log. It derefs to the backend.
- Produces, in `hades_core::test_support`:

```rust
/// A server with logins on, for a test that makes its own accounts and
/// databases (s35). No `Debug`, as for `AccountFixture`.
pub struct AuthServer {
    pub socket: PathBuf,
    pub root_password: String,
    /// Starts every name the test may make: `{tag}-{pid}-{seq}-`.
    pub prefix: String,
}
impl AuthServer {
    /// `_system` as `root`.
    pub fn root(&self) -> ArangoClient;
    /// `{prefix}{role}`. `role` is at most 8 of a-z and 0-9, so the name
    /// passes the client, account and database name rules.
    pub fn name(&self, role: &str) -> String;
    /// A client that logs in as `account` and targets `database`.
    pub fn client(&self, account: &str, password: &str, database: &str) -> ArangoClient;
}

pub async fn with_auth_server<F, Fut>(tag: &str, f: F)
where F: FnOnce(AuthServer) -> Fut, Fut: Future<Output = ()>;
```

- `with_auth_server` reads the three `ARANGO_AUTH_*` variables and skips or panics exactly as `with_temp_accounts` does (`test_support.rs:292-334`). Before and after `f`, also when `f` panics, it deletes every account and every database whose name starts with `prefix`.
- The runner's `--accounts` mode gains one target between the two it has: `command("user-admin", ["-p", "hades-cli", "--bin", "hades", "commands::user"], account_env, require_passed=True)`.

- [ ] **Step 1: Write the failing tests.**

```rust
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
}

#[test]
fn a_configured_proxy_socket_is_refused_by_name() {
    let mut config = HadesConfig::default();
    config.database.sockets.readonly = Some("/run/arango-roproxy/readonly.sock".into());
    config.database.sockets.readwrite = Some("/run/arango-rwproxy/readwrite.sock".into());
    config.database.sockets.fallback = false;
    for proxy in ["/run/arango-roproxy/readonly.sock", "/run/arango-rwproxy/readwrite.sock"] {
        let m = format!("{:#}", refuse_proxy_socket(&config, Path::new(proxy)).unwrap_err());
        assert!(m.contains(proxy) && m.contains("--arango-socket"), "{m}");
    }
    refuse_proxy_socket(&config, Path::new(hades_core::db::DIRECT_SOCKET)).unwrap();
    // With the fallback on, a configured socket may be ArangoDB's own.
    config.database.sockets.fallback = true;
    refuse_proxy_socket(&config, Path::new("/run/arango-rwproxy/readwrite.sock")).unwrap();
}

#[tokio::test]
async fn the_grant_check_names_each_difference() {
    let arango = FakeArango::new().with_database("other_kb");
    assert_eq!(grant_differences(&arango, "laptop", Some("laptop_kb"), "hades").await.unwrap(),
        ["account 'laptop' does not exist"]);
    arango.create_account("laptop", &Password::new("x")).await.unwrap();
    arango.create_database("laptop_kb").await.unwrap();
    for (account, database, grant) in [("hades", "laptop_kb", Grant::None),
        ("laptop", "laptop_kb", Grant::Rw), ("laptop", "_system", Grant::None)] {
        arango.set_grant(account, database, grant).await.unwrap();
    }
    assert!(grant_differences(&arango, "laptop", Some("laptop_kb"), "hades").await.unwrap().is_empty());
    arango.set_grant("laptop", "other_kb", Grant::Ro).await.unwrap();
    arango.set_grant("laptop", "laptop_kb", Grant::Ro).await.unwrap();
    assert_eq!(grant_differences(&arango, "laptop", Some("laptop_kb"), "hades").await.unwrap(), [
        "'laptop' holds ro on 'laptop_kb', expected rw",
        "'laptop' holds ro on 'other_kb', expected no grant",
    ]);
}
```

Add these:
- `the_shared_account_needs_an_explicit_none`: a fake where `hades` has no grant on `laptop_kb` gives `'hades' holds unset on 'laptop_kb', expected an explicit none`.
- `a_user_without_a_database_needs_only_none_on_system`: `database: None`.
- `counted_fails_the_call_it_is_told_to`: `fail_on(2)` lets call 1 through, fails call 2 with no change in the fake, and lets call 3 through. `lose_ack("create_database")` fails the call and the database exists after. `calls()` holds no password.
- `server_contract_every_backend_call`, inside `with_auth_server("contract", ...)`: on the real server, walk every `UserBackend` method once with names from `fx.name(..)`. Assert that an account that was just made has every grant `Unset` or `None`, that `set_grant` then `explicit_grants` round-trips `Rw`, `Ro` and `None`, that `login_works` is true for the right password and false for a wrong one, that `set_password` keeps the grants, that `read_mark` is `None` before `write_mark` and equal after, that `apply_schema` twice succeeds and leaves `hades_schema/meta` with a `relation_order` that is not empty, and that no collection named `hades_setup` or `hades_workspace` exists.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::user_arango`
Expected: FAIL to compile, module not found.

- [ ] **Step 3: Implement the module, the fixture and the runner target.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::user_arango -- --nocapture`
Expected: PASS. The fixture has no test of its own. This build compiles it, through the `test-support` feature the crate's dev-dependency turns on. `server_contract_every_backend_call` prints `skipping: ARANGO_AUTH_SOCKET must name a test server with logins on`. Its proof is the CI target `user-admin` (see Global Constraints). If the server's `full=true` shape differs from the sample above, fix the parser and the sample together.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands crates/hades-core/src scripts/test_isolated_database.py
git commit -m "Reach ArangoDB as root behind one trait, with a fake for tests (s35)"
```

---

### Task 4: `hades user add` (depends on s35-default-schema)

The decision changes one thing here: where the schema comes from when `--schema` is not given.

**Files:**
- Create: `crates/hades-cli/src/commands/user.rs`, `crates/hades-cli/src/commands/user_add.rs`
- Modify: `crates/hades-cli/src/main.rs:58-212` (a `User` variant), `:455` (its dispatch arm), a new `user_parse_tests` module beside `db_setup_parse_tests` at `:1657`
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs:30,315` (`ClientTier` derives `clap::ValueEnum`, `valid_name` becomes `pub(crate)`), `commands/mod.rs`

**Interfaces:**
- Consumes: Tasks 1, 2 and 3.
- Produces, in `user.rs`:

```rust
#[derive(Debug, clap::Subcommand)]
pub enum UserCmd { Add(AddArgs) }           // Tasks 5 and 6 add the other four

#[derive(Debug, clap::Args)]
pub struct UserArgs {                       // flattened into every subcommand as `common`
    #[arg(long, env = "HADES_MCP_CLIENTS_FILE")] pub clients_file: PathBuf,
    #[arg(long, env = "HADES_MCP_USERS_DIR")] pub users_dir: PathBuf,
    #[arg(long, default_value = hades_core::db::DIRECT_SOCKET)] pub arango_socket: PathBuf,
    #[arg(long)] pub root_password_file: Option<PathBuf>,
    #[arg(long, default_value = "hades")] pub service_account: String,
    /// Exists only to be refused. A `Password`, so no debug print shows it.
    #[arg(long, hide = true)] pub root_password: Option<Password>,
}

#[derive(Debug, clap::Args)]
pub struct AddArgs {
    pub name: String,
    #[arg(long)] pub token_file: PathBuf,
    #[arg(long, value_enum, default_value = "read")] pub tier: ClientTier,
    #[arg(long)] pub schema: Option<PathBuf>,
    #[command(flatten)] pub common: UserArgs,
}

/// What every subcommand works with.
pub(crate) struct Admin<'a, B: UserBackend> {
    pub arango: &'a B,
    pub users: UsersDir,
    pub clients_file: PathBuf,
    pub service_account: String,
}

pub async fn run(config: &HadesConfig, command: UserCmd, database: Option<&str>, format: &str) -> Result<()>;
```

- `main.rs` passes `cli.database.as_deref()` as `database`. That is the flag alone. `HADES_DATABASE` reaches only `config`, which this command does not read for a database name.
- `run` does these in order and stops at the first failure: refuse a typed `--root-password`, `refuse_proxy_socket`, `UsersDir::open`, `root_password(..)` with `std::env::var(ROOT_PASSWORD_ENV).ok()`, `RootArango::connect`, the subcommand, `output::print_output_with_success`.
- A typed `--root-password` is refused with `a password on the command line is refused: it is in the shell history and in the process list. Give ARANGO_ROOT_PASSWORD or --root-password-file, and change the password that was typed`.
- Produces, in `user_add.rs`:

```rust
/// (depends on s35-default-schema)
pub const DEFAULT_SCHEMA: &str = include_str!("../../../../config/schemas/codebase.yaml");

pub(crate) struct AddRequest {
    pub name: String,
    pub database: Option<String>,        // None only from `transfer --new`
    pub tier: ClientTier,
    pub schema: Option<SchemaFile>,      // parsed and validated before anything is made
    pub schema_sha256: Option<String>,
    pub token_file: PathBuf,
}
impl AddRequest {
    /// Check the names and read the schema. No ArangoDB, no write.
    pub fn new(name: &str, database: Option<&str>, tier: ClientTier,
               schema: Option<&Path>, token_file: &Path, service_account: &str) -> Result<Self>;
}

pub(crate) struct AddOutcome { pub resumed: bool, pub password_file: PathBuf, pub token_file: PathBuf }

pub(crate) async fn add<B: UserBackend>(admin: &Admin<'_, B>, request: &AddRequest) -> Result<AddOutcome>;
```

- `AddRequest::new` refuses: a name that fails `valid_name`, the names `root`, `hades` and the service account, a database name that is not 1 to 64 of `[A-Za-z0-9_-]` starting with a letter, a schema that fails `schema_apply::parse` or `validate`, and a token file whose folder does not exist.
- `user add` without `--db` is refused with `user add needs --db <database>, the database to make for this user. HADES_DATABASE is not used here`.
- The steps of `add`. The record is saved with the new `next` after each one.

| Step | What it does | Repeat on a second run |
|---|---|---|
| checks | Every refusal in the next table. Nothing is made yet. | yes |
| `Account` | Saves the record with `in_flight: true`. Then `create_account(name, random_secret())`. | by the rule below |
| `PasswordFile` | `write_password`. On a second run the first password is gone, since only memory held it. The step then calls `set_password` with a new one first. | yes |
| `Database` | Saves `in_flight: true`. Then `create_database`. | by the rule below |
| `Schema` | `apply_schema` | yes |
| `Mark` | `write_mark` with the record's `setup_id` and `owner: name` | yes |
| `Grants` | `set_grant(service, db, None)`, then `set_grant(name, db, Rw)`, then `set_grant(name, "_system", None)`. Then `grant_differences` must be empty. | yes |
| `Client` | Makes a token and saves its hash in the record. Then `write_token_file`. Then adds the entry and saves the clients file. On a second run, a token file whose hash equals the record's is kept, and a missing one gets a new token. | yes |
| `Done` | Removes the record. | |

With `database: None` the steps `Database`, `Schema` and `Mark` are skipped, `Grants` sets only `_system`, and the entry has no `default_db`.

- The refusals. Each one that changed nothing ends with `Nothing was changed.`

| State | The message contains |
|---|---|
| the name is in the clients file and there is no record | `user '{name}' is already in {clients file}` |
| another entry holds `arango_user: {name}` or `default_db: {db}` | that entry's name |
| no record, and the account exists | `ArangoDB account '{name}' exists and this command did not make it` |
| no record, and the database exists | `database '{db}' exists and this command did not make it` |
| the shared account does not exist | `the shared account '{service}' does not exist on this server` |
| the token file exists and does not hold the record's token | `token file {path} exists` |
| a record with another database, tier or schema | `a setup of user '{name}' is unfinished. It was started with --db {db} and tier {tier}`, and `hades user remove {name} --force` |
| the record says `in_flight` for `Account` or `Database`, and that thing exists | `the earlier run stopped while ArangoDB was making {account or database} '{x}'`, `cannot tell who made it`, and `hades user remove {name} --force` |
| the record acknowledges the account or the database, and it is gone | `this setup made {account or database} '{x}' and it is gone` |

A record that says `in_flight` for a thing that does not exist is fine: the step makes it.

- The envelope of `user.add`: `name`, `arango_user`, `database`, `tier`, `clients_file`, `password_file`, `token_file`, `resumed`, and `restart_required: true`. It also prints `Restart the daemon to load client '{name}'.` on stderr.
- Produces, in `user.rs` under `#[cfg(test)] pub(crate) mod testing`, for Tasks 4, 5 and 6:
  - `Fx`: a tempdir with a users folder of mode 0750, a clients file path, a folder for token files, and the public field `arango: Counted<FakeArango>`. `Fx::new()` and `Fx::with(fake)` make one. `admin()` opens the users folder, so a test holds one at a time. `clients_file()` and `token_dir()` are the paths. `token(name)` is the content of `<token dir>/<name>.token`. `request(name, Option<&str>)` has tier `read` and the default schema. `add(name, database)` and `add_without_database(name)` run `add`. `assert_finished(name, database)` is below. Task 5 adds `transfer`, `transfer_new` and `remove`. Task 6 adds `list`.
  - `assert_finished` checks all of these: `ClientSet::load` accepts the clients file and the entry has that `arango_user`, `default_db` and tier. `AccountSet::load(.., Some(users dir), true)` accepts the folder, and its password equals `password_of(name)` in the fake. The token file is mode 0600 and its hash is the entry's `token_sha256`. The grants are `rw`, `none` and `none` as in Global Constraints. The mark's owner is the name. No setup record is left.
  - `ServerFx::new(&AuthServer)`: the same on the real server, over `Counted<RootArango>`. It makes a stand-in shared account, `fx.name("svc")`, with `rw` on `_system`. `assert_walled(name, database)` logs in with the password file: the own database answers, `_system` and every other test database are refused, and the stand-in is refused on the user's database.

- [ ] **Step 1: Write the failing tests.** In `main.rs`:

```rust
#[cfg(test)]
mod user_parse_tests {
    use super::*;
    use commands::user::UserCmd;

    const PATHS: [&str; 4] = ["--clients-file", "/c", "--users-dir", "/u"];

    #[test]
    fn user_add_takes_its_database_from_the_global_flag() {
        let args = [&["hades", "user", "add", "laptop", "--db", "laptop_kb", "--token-file", "/t"][..], &PATHS[..]].concat();
        let cli = Cli::try_parse_from(args).unwrap();
        assert_eq!(cli.database.as_deref(), Some("laptop_kb"));
        let Commands::User(UserCmd::Add(add)) = cli.command else { panic!("expected user add") };
        assert_eq!(add.name, "laptop");
        assert_eq!(add.tier, commands::mcp_clients::ClientTier::Read);
        assert_eq!(add.common.service_account, "hades");
        assert_eq!(add.common.arango_socket, std::path::Path::new("/run/arangodb3/arangodb.sock"));
    }

    #[test]
    fn a_typed_root_password_never_prints() {
        let args = [&["hades", "user", "add", "laptop", "--token-file", "/t",
            "--root-password", "typed-s3cret"][..], &PATHS[..]].concat();
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(!format!("{:?}", cli.command).contains("typed-s3cret"));
    }
}
```

In `user_add.rs`:

```rust
#[tokio::test]
async fn add_makes_everything_in_the_design_order() {
    let fx = Fx::new();
    let outcome = fx.add("laptop", "laptop_kb").await.unwrap();
    assert!(!outcome.resumed);
    assert_eq!(fx.arango.writes(), [
        "create_account laptop",
        "create_database laptop_kb",
        "apply_schema laptop_kb",
        "write_mark laptop_kb",
        "set_grant hades laptop_kb none",
        "set_grant laptop laptop_kb rw",
        "set_grant laptop _system none",
    ]);
    fx.assert_finished("laptop", "laptop_kb");
}

#[tokio::test]
async fn a_stop_at_any_arangodb_call_is_finished_by_a_second_run() {
    let clean = Fx::new();
    clean.add("laptop", "laptop_kb").await.unwrap();
    for stop in 1..=clean.arango.calls().len() {
        let fx = Fx::new();
        fx.arango.fail_on(stop);
        fx.add("laptop", "laptop_kb").await.expect_err("the first run stops");
        // The password file is written after the account and before the database.
        let has_file = fx.admin().users.password_path("laptop").exists();
        assert_eq!(has_file, fx.arango.has_account("laptop"), "stop {stop}");
        fx.add("laptop", "laptop_kb").await
            .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
        fx.assert_finished("laptop", "laptop_kb");
    }
}

#[tokio::test]
async fn what_something_else_made_is_never_adopted() {
    for (fx, needle) in [
        (Fx::with(FakeArango::new().with_account("laptop")), "ArangoDB account 'laptop' exists"),
        (Fx::with(FakeArango::new().with_database("laptop_kb")), "database 'laptop_kb' exists"),
    ] {
        let m = format!("{:#}", fx.add("laptop", "laptop_kb").await.unwrap_err());
        assert!(m.contains(needle) && m.contains("did not make it"), "{m}");
        assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
        assert!(fx.admin().users.record("laptop").unwrap().is_none());
    }
}

#[tokio::test]
async fn a_run_that_died_inside_a_create_request_is_not_adopted() {
    // Review Focus 5.
    for (method, what) in [("create_account", "account 'laptop'"), ("create_database", "database 'laptop_kb'")] {
        let fx = Fx::new();
        fx.arango.lose_ack(method);
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        let before = fx.arango.writes().len();
        let m = format!("{:#}", fx.add("laptop", "laptop_kb").await.unwrap_err());
        assert!(m.contains(what) && m.contains("cannot tell who made it"), "{m}");
        assert!(m.contains("hades user remove laptop --force"), "{m}");
        assert_eq!(fx.arango.writes().len(), before, "the second run wrote nothing");
    }
}
```

Add these in the same style:
- `a_second_run_with_another_database_is_refused` (Review Focus 4): stop the first run at `create_database`, then run `add("laptop", "other_kb")`. The message contains `--db laptop_kb`. `other_kb` is not made.
- `a_missing_shared_account_stops_add_before_it_makes_anything` (Review Focus 3): an `Admin` whose `service_account` is `hadse`. The message contains `'hadse' does not exist`, and `writes()` is empty.
- `a_name_in_the_clients_file_is_refused`, and `a_database_another_entry_holds_is_refused`.
- `reserved_and_malformed_names_are_refused_before_arangodb`: `AddRequest::new` for `root`, `hades`, `Laptop`, a 33 character name, and the databases `_system`, `1db` and `has space`.
- `an_existing_token_file_is_never_overwritten`: a file at the token path with other content. `add` fails, the file is unchanged, and `writes()` is empty.
- `a_stop_after_the_token_file_keeps_the_token`: a directory sits at the clients file path, so the first run fails at the save. Remove the directory and run again. The token file has the same bytes as before, and its hash is the entry's `token_sha256`.
- `a_user_without_a_database_gets_no_database_steps`: `request(name, None)`. `writes()` is `create_account`, then `set_grant .. _system none`. The entry has no `default_db`.
- `no_secret_reaches_the_record_the_clients_file_or_an_error`: after a run stopped at each step, and after a clean run, neither the fake's password for the account nor the token in the token file appears in the record file, the clients file, the error text or `calls()`.
- `server_add_twice_gives_two_walled_users`, inside `with_auth_server("useradd", ...)`: two `add` calls on `ServerFx`. `assert_walled` holds for both. `hades_schema/meta` in each database has a `relation_order` that is not empty.
- `server_a_stopped_add_is_finished_by_a_second_run`: the stop loop above on `ServerFx`, with new names from `fx.name(..)` for each stop. `assert_walled` holds after each second run.
- `server_add_refuses_what_something_else_made`: a database made as root with `fx.root()`, then `add` naming it. It is refused, and the database still has no collection named `hades_user_mark`.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades user`
Expected: FAIL to compile, no `User` variant.

- [ ] **Step 3: Implement the group, the wiring and `add`.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades user && cargo test -p hades-cli --bin hades format_contract_tests`
Expected: PASS. `every_rendered_command_accepts_format_and_ingest_force_is_long_only` now walks `user add` too. The three `server_` tests print the skip line, and their proof is the CI target `user-admin`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src
git commit -m "Add hades user add, which a second run can finish (s35)"
```

---

### Task 5: `hades user transfer` and `hades user remove`

**Files:**
- Create: `crates/hades-cli/src/commands/user_transfer.rs`, `crates/hades-cli/src/commands/user_remove.rs`
- Modify: `crates/hades-cli/src/commands/user.rs` (two variants, their arguments, their arms in `run`), `commands/mod.rs`, `main.rs` (`user_parse_tests`)

**Interfaces:**
- Consumes: `Admin`, `add`, `AddRequest`, `ClientsDoc`, `UserBackend`, `grant_differences`, `Fx`, `ServerFx`.
- Produces:

```rust
#[derive(Debug, clap::Args)]
pub struct TransferArgs {
    #[arg(long)] pub to: String,
    /// Make the new owner in this run.
    #[arg(long, requires = "token_file")] pub new: bool,
    #[arg(long)] pub token_file: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "read")] pub tier: ClientTier,
    #[command(flatten)] pub common: UserArgs,
}
#[derive(Debug, clap::Args)]
pub struct RemoveArgs {
    pub name: String,
    #[arg(short = 'y', long)] pub force: bool,
    #[command(flatten)] pub common: UserArgs,
}

pub(crate) struct TransferRequest { pub database: String, pub to: String, pub new_user: Option<AddRequest> }
pub(crate) struct TransferOutcome { pub from: Option<String>, pub made_user: bool, pub changed: bool }
pub(crate) async fn transfer<B: UserBackend>(admin: &Admin<'_, B>, request: &TransferRequest) -> Result<TransferOutcome>;

pub(crate) struct RemoveOutcome {
    pub account_deleted: bool,
    /// The database the user held. It stays, with no owner.
    pub database_left: Option<String>,
    /// What a stopped setup left that this command will not touch, each as
    /// `account 'x'` or `database 'x'`. The operator checks these by hand.
    pub left_for_the_operator: Vec<String>,
    pub clients_left: usize,
}
pub(crate) async fn remove<B: UserBackend>(admin: &Admin<'_, B>, name: &str) -> Result<RemoveOutcome>;
```

- `transfer` checks these before it changes anything:

| State | The message contains |
|---|---|
| `read_mark(db)` is `None` | `database '{db}' carries no user mark, so it is not a user database` |
| `--to` has no entry, and no `--new` | `user '{to}' is not in {clients file}`, and `--new` |
| `--to` has no `arango_user` | `client '{to}' has no arango_user` |
| `--to` holds another database | `user '{to}' already holds database '{other}'` |
| the clients file gives the database to a user that is neither the mark's owner nor `--to` | `Run hades user list` |

- Then, in this order:
  1. With `--new` and no entry for `--to`: `add` with `database: None`. An entry that is there is left alone, so a second run does not need a new token.
  2. When the mark names an owner that is not `--to`, and that account exists: `set_grant(old, db, None)`.
  3. `set_grant(service, db, None)`, `set_grant(to, db, Rw)`, `set_grant(to, "_system", None)`.
  4. `write_mark` with `owner: to`. `setup_id` and `made_at` are kept.
  5. One save of the clients file: the old owner's entry loses `default_db`, and the new owner's gains it.
  6. `grant_differences(to, Some(db), service)` must be empty.
- When the mark, the grants and the clients file already say `--to`, nothing is sent and `changed` is false.
- `remove` without `--force` is refused in `run` with `refusing to remove user '{name}' without --force (-y). Its ArangoDB account, password file and client entry are deleted. Its database stays.`
- `remove` for a user in the clients file, in this order. Access goes first, and the entry goes last, so a second run still knows the account.
  1. `delete_account`. An account that is gone is fine.
  2. When the entry has a database whose mark names this account: `write_mark` with `owner: None`.
  3. `remove_password`.
  4. Remove the entry and save.
  5. `remove_record`.
- `remove` for a stopped setup, which has a record and no entry: the account is deleted only when the record acknowledges it (`next > Account`). A database whose mark carries this `setup_id` gets `owner: None`. Then the password file, then the record. Two things go into `left_for_the_operator` when they exist: an account the record does not acknowledge, and the record's database when it has no mark.
- `remove` refuses a name with no entry and no record, and an entry without `arango_user`: `client '{name}' has no arango_user, so it is not a user this command manages`.
- The shared account keeps its `none` on the database. So after `remove` only `root` reaches it.
- The envelope of `user.transfer`: `database`, `from`, `to`, `made_user`, `changed`, `restart_required`. Of `user.remove`: `name`, `account_deleted`, `database_left`, `left_for_the_operator`, `clients_left`, `restart_required`. With `clients_left: 0` it also prints `The clients file names no client now. The daemon will not start until one is added.` on stderr.

- [ ] **Step 1: Write the failing tests.**

```rust
#[tokio::test]
async fn transfer_moves_access_old_owner_first() {
    let fx = Fx::new();
    fx.add("laptop", "laptop_kb").await.unwrap();
    fx.add_without_database("desk").await.unwrap();
    fx.arango.clear();
    let outcome = fx.transfer("laptop_kb", "desk").await.unwrap();
    assert_eq!(outcome.from.as_deref(), Some("laptop"));
    assert_eq!(fx.arango.writes(), [
        "set_grant laptop laptop_kb none",
        "set_grant hades laptop_kb none",
        "set_grant desk laptop_kb rw",
        "set_grant desk _system none",
        "write_mark laptop_kb",
    ]);
    assert_eq!(fx.arango.mark("laptop_kb").unwrap().owner.as_deref(), Some("desk"));
    let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
    assert_eq!(doc.entry("desk").unwrap().default_db.as_deref(), Some("laptop_kb"));
    // The old user keeps its account and entry, and holds no database.
    assert_eq!(doc.entry("laptop").unwrap().default_db, None);
    assert!(fx.arango.has_account("laptop"));
}

#[tokio::test]
async fn a_database_without_the_mark_cannot_be_transferred() {
    let fx = Fx::with(FakeArango::new().with_database("plain_db"));
    fx.add_without_database("desk").await.unwrap();
    fx.arango.clear();
    let m = format!("{:#}", fx.transfer("plain_db", "desk").await.unwrap_err());
    assert!(m.contains("carries no user mark"), "{m}");
    assert!(fx.arango.writes().is_empty());
}

#[tokio::test]
async fn remove_takes_the_account_and_leaves_the_database_without_an_owner() {
    let fx = Fx::new();
    fx.add("laptop", "laptop_kb").await.unwrap();
    let outcome = fx.remove("laptop").await.unwrap();
    assert_eq!(outcome.database_left.as_deref(), Some("laptop_kb"));
    assert_eq!(outcome.clients_left, 0);
    assert!(!fx.arango.has_account("laptop") && fx.arango.has_database("laptop_kb"));
    assert_eq!(fx.arango.mark("laptop_kb").unwrap().owner, None);
    assert_eq!(fx.arango.grant("hades", "laptop_kb"), Grant::None);
    assert!(!fx.admin().users.password_path("laptop").exists());
    // And the ownerless database can go to a new user.
    fx.transfer_new("laptop_kb", "desk").await.unwrap();
    fx.assert_finished("desk", "laptop_kb");
}
```

Add these in the same style:
- `a_stopped_transfer_is_finished_by_a_second_run`: `fail_on` each call of a clean transfer in turn. The second run succeeds, and the end state equals that of the clean run.
- `transfer_new_makes_the_owner_in_the_same_run`, and its stop loop: after a stop at any call, the same `transfer --new` finishes, and the token file made by the first run is kept.
- `a_target_that_holds_a_database_is_refused`, `a_target_without_an_account_is_refused`, `a_missing_target_names_the_new_flag`.
- `a_transfer_that_is_already_done_changes_nothing`: `changed` is false and `writes()` is empty.
- `remove_needs_force`: the function `run` calls for the check fails without it, and the message contains `--force (-y)`.
- `a_stopped_remove_is_finished_by_a_second_run`: `fail_on` each call in turn.
- `remove_clears_a_stopped_setup` (Review Focus 5): after `lose_ack("create_database")` and the refused second `add`, `remove("laptop")` deletes the acknowledged account, the password file and the record. It leaves the database, which the record does not acknowledge, and `left_for_the_operator` is `["database 'laptop_kb'"]`. An `add("laptop", "second_kb")` then succeeds.
- `remove_leaves_an_account_it_cannot_prove_it_made`: after `lose_ack("create_account")`, `remove("laptop")` deletes no account, and `left_for_the_operator` is `["account 'laptop'"]`.
- `remove_names_a_database_a_stopped_setup_left_unmarked`: stop `add` at `apply_schema`, then `remove`. `left_for_the_operator` is `["database 'laptop_kb'"]`.
- `remove_refuses_a_client_without_an_account`, and `remove_refuses_a_name_it_does_not_know`.
- `user_parse_tests`: `user transfer --db laptop_kb --to desk --new` without `--token-file` is a clap error. `user remove laptop -y` parses with `force: true`.
- `server_transfer_moves_access_to_the_new_owner`, inside `with_auth_server("userxfer", ...)`: `add` user a with a database, then `transfer --new` to user b. With the password files: b reads the database and ArangoDB refuses a. Then `remove` b, and `transfer --new` to user c: c reads it. A database made as root with no mark is refused.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades user`
Expected: FAIL to compile, modules not found.

- [ ] **Step 3: Implement both subcommands.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades user`
Expected: PASS. The `server_` test prints the skip line, and its proof is the CI target `user-admin`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src
git commit -m "Add hades user transfer and remove (s35)"
```

---

### Task 6: `hades user rotate` and `hades user list`

**Files:**
- Create: `crates/hades-cli/src/commands/user_rotate.rs`, `crates/hades-cli/src/commands/user_list.rs`
- Modify: `crates/hades-cli/src/commands/user.rs` (two variants, their arguments, their arms in `run`), `commands/mod.rs`, `main.rs` (`user_parse_tests`)

**Interfaces:**
- Consumes: `Admin`, `UsersDir`, `ClientsDoc`, `UserBackend`, `grant_differences`, `read_secret_file`, `Fx`, `ServerFx`.
- Produces:

```rust
#[derive(Debug, clap::Args)]
#[command(group(clap::ArgGroup::new("what").required(true).multiple(true).args(["password", "token_file"])))]
pub struct RotateArgs {
    pub name: String,
    /// Make a new ArangoDB password.
    #[arg(long)] pub password: bool,
    /// Make a new token, and write it to this new file.
    #[arg(long)] pub token_file: Option<PathBuf>,
    #[command(flatten)] pub common: UserArgs,
}
#[derive(Debug, clap::Args)]
pub struct ListArgs {
    /// Show what the files say and ask ArangoDB nothing.
    #[arg(long)] pub files_only: bool,
    #[command(flatten)] pub common: UserArgs,
}

pub(crate) async fn rotate_password<B: UserBackend>(admin: &Admin<'_, B>, name: &str) -> Result<()>;
/// Needs no ArangoDB, so `run` asks for no root password when only the token changes.
pub(crate) fn rotate_token(users: &UsersDir, clients_file: &Path, name: &str, token_file: &Path) -> Result<()>;

/// `arango` is None with `--files-only`.
pub(crate) async fn list<B: UserBackend>(arango: Option<&B>, users: &UsersDir,
    clients_file: &Path, service_account: &str) -> Result<(serde_json::Value, bool)>;
```

- `rotate_password`: `random_secret`, then `set_password`, then `write_password`. The old password stops working at once. The daemon holds the old one until it restarts.
- `rotate_token`: `random_secret`, then `write_token_file`, then `set_token_hash` and save. An existing token file is refused and nothing changes. The old token works until the daemon restarts.
- With both flags, the password goes first. Both functions refuse a name with no entry, and an entry without `arango_user`.
- The envelope of `user.rotate`: `name`, `password_rotated`, `token_rotated`, `token_file`, `restart_required: true`. It prints `Restart the daemon. Until then it logs in with the old password, and calls from '{name}' fail.` on stderr when the password changed.
- `list` without `--files-only` and without a root password is refused in `run`: `user list checks the grants as the ArangoDB root user. Give ARANGO_ROOT_PASSWORD or --root-password-file, or --files-only for the files alone`.
- The data of `user.list`:

| Field | Content |
|---|---|
| `users` | one row for each entry with `arango_user`: `name`, `tier`, `arango_user`, `database`, `differs` |
| `other_clients` | the entries without `arango_user`: `name`, `tier`, `database` |
| `unfinished_setups` | from `UsersDir::records`: `name`, `database`, `next` |
| `ownerless_databases` | databases whose mark has no owner. Empty with `--files-only`. |
| `arango_checked` | false with `--files-only` |

- A row's `differs` holds, in this order: what `read_secret_file` says about the password file, the lines of `grant_differences`, `login refused with the password in {path}`, and `database '{db}' carries no user mark` or `the mark of '{db}' names '{x}' as owner`. With `--files-only` only the first kind can appear.
- The second value `list` returns is true when no row has a difference. `run` passes it to `print_output_with_success`.
- `ownerless_databases` comes from `databases()` and one `read_mark` for each.

- [ ] **Step 1: Write the failing tests.**

```rust
#[tokio::test]
async fn a_rotated_token_replaces_the_hash_and_the_old_token_stops_matching() {
    let fx = Fx::new();
    fx.add("laptop", "laptop_kb").await.unwrap();
    let old = fx.token("laptop");                       // the content of the token file
    let next = fx.token_dir().join("laptop-2.token");
    rotate_token(&fx.admin().users, &fx.clients_file(), "laptop", &next).unwrap();
    let new = std::fs::read_to_string(&next).unwrap();
    // `authenticate` is the daemon's own check.
    let set = ClientSet::load(&fx.clients_file()).unwrap();
    assert!(set.authenticate(old.trim_end()).is_none());
    assert_eq!(set.authenticate(new.trim_end()).map(|c| c.name.as_str()), Some("laptop"));
    // The same path again is refused, and the hash stays.
    let m = format!("{:#}", rotate_token(&fx.admin().users, &fx.clients_file(), "laptop", &next).unwrap_err());
    assert!(m.contains("exists"), "{m}");
    assert!(ClientSet::load(&fx.clients_file()).unwrap().authenticate(new.trim_end()).is_some());
}

#[tokio::test]
async fn list_is_clean_after_add_and_names_each_difference() {
    let fx = Fx::new();
    fx.add("laptop", "laptop_kb").await.unwrap();
    let (data, ok) = fx.list().await.unwrap();
    assert!(ok, "{data}");
    assert_eq!(data["users"][0]["differs"], json!([]));
    assert_eq!(data["arango_checked"], true);
    // Three things go wrong: a stray grant, a lost shared grant, a changed password.
    fx.arango.set_grant("laptop", "_system", Grant::Ro).await.unwrap();
    fx.arango.forget_grant("hades", "laptop_kb");
    fx.arango.set_password("laptop", &Password::new("changed-elsewhere")).await.unwrap();
    let (data, ok) = fx.list().await.unwrap();
    assert!(!ok);
    let differs = data["users"][0]["differs"].to_string();
    for needle in ["holds ro on _system, expected none",
        "'hades' holds unset on 'laptop_kb', expected an explicit none",
        "login refused with the password in"] {
        assert!(differs.contains(needle), "{needle}: {differs}");
    }
}
```

Add these in the same style:
- `a_rotated_password_reaches_arangodb_and_the_file`: after `rotate_password`, the fake's password for the account differs from before, and equals the password file's content less its newline. The file is still mode 0640.
- `rotate_refuses_a_client_without_an_account`, for both functions.
- `user_parse_tests`: `user rotate laptop` with neither flag is a clap error. With both flags it parses.
- `list_files_only_asks_arangodb_nothing`: `list(None, ..)` gives `arango_checked: false`, one user row, and a `differs` line when the password file is mode 0644.
- `list_shows_other_clients_unfinished_setups_and_ownerless_databases`: a hand-made entry without an account, an `add` stopped at `create_database`, and a user removed after `add`.
- `list_never_shows_a_secret`: the data, serialized, contains neither the password nor the token.
- `server_list_matches_arangodb_and_a_rotated_password_locks_the_old_one_out`, inside `with_auth_server("userlist", ...)`: after `add`, `list` is clean. A grant changed as root with `fx.root()` shows in `differs`. After `rotate_password`, a login with the new password file works, and a login with the old password is refused within 10 seconds.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades user`
Expected: FAIL to compile, modules not found.

- [ ] **Step 3: Implement both subcommands.** `FakeArango` gains `forget_grant` for the test above.

- [ ] **Step 4: Run every unit test in both crates**

Run: `cargo test --workspace --lib --bins`
Expected: PASS. The `server_` test prints the skip line, and its proof is the CI target `user-admin`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src
git commit -m "Add hades user rotate and list (s35)"
```

---

### Task 7: The command and the daemon, end to end

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (one new test)

**Interfaces:**
- Consumes: `with_auth_server` (Task 3), the built `hades` binary, and the file's own `Embedder`, `PrivateDaemon`, `mcp_endpoint_file`, `PrivateMcp::connect_as` and `call_tool_result`.

The test is `account_wall_users_made_by_the_command`. Its name starts with `account_wall_`, so the runner's target `account-wall-mcp` runs it with no change to the runner. Model the daemon start on `account_wall_over_mcp` in the same file (`:812`).

- Setup, inside `with_auth_server("usercmd", ...)`:
  - As root, make a stand-in shared account `fx.name("svc")` with `rw` on `_system`, and a database `fx.name("svcdb")` for the daemon's `--db`.
  - A tempdir with a users folder of mode 0750, a path for the clients file, and a folder for token files.
  - Run the binary twice: `hades user add <alpha> --db <alpha db> --tier provision --token-file <..>` and the same for beta with tier `read`. Both get `--clients-file`, `--users-dir`, `--arango-socket <fx.socket>` and `--service-account <svc>`. The environment has `ARANGO_ROOT_PASSWORD` set from `fx.root_password`, and `RUST_LOG=trace`. Keep each run's stdout and stderr.
- Assertions:
  1. Both runs exit 0, and each stdout is an envelope with `success: true` and `restart_required: true`.
  2. With the two password files: each account reads its own database, and ArangoDB refuses it the other's and `_system`. ArangoDB refuses the stand-in on both. This is the hub's check on two accounts, two databases and the grants.
  3. The daemon starts as the stand-in with the clients file and users folder the command wrote, and `--mcp-require-accounts`, `--mcp-db-prefix zz_unused_` and `--mcp-ingest-root`. No file was touched by hand between the command and the daemon.
  4. With the token from alpha's token file, `orient` with no `db` reports alpha's database. A read that names beta's database returns `isError: true` with `database '<beta db>' is not held for this client (held: <alpha db>)`. With beta's token, `orient` reports beta's database.
  5. `hades user list` exits 0 with `success: true` and no difference for either user.
  6. Neither password, neither token and not the root password appears in any stdout or stderr of the `hades user` runs, in the daemon log, in the clients file, or in any file of the users folder except the two password files.

- [ ] **Step 1: Write the test.**

- [ ] **Step 2: Run it**

Run: `python3 scripts/test_isolated_database.py --docker --accounts`
Expected: `account-wall-core: PASS`, `user-admin: PASS`, `account-wall-mcp: PASS`. Tasks 1 to 6 built what this test checks, so it passes when first run. To see it fail first, run it once with `--service-account` removed from both `user add` calls. Expected then: the first `user add` exits 1, and its stderr contains `the shared account 'hades' does not exist on this server`. Put the argument back.

On the build machine this run happens in CI (see Global Constraints). Locally, `cargo build -p hades-cli --tests` must pass, and the test prints its skip line.

- [ ] **Step 3: Run the default mode**

Run: `python3 scripts/test_isolated_database.py --docker`
Expected: PASS, in CI. In that mode the new test prints its skip line.

- [ ] **Step 4: Commit**

```bash
git add crates/hades-cli/tests/codebase_lifecycle.rs
git commit -m "Prove hades user add against the real daemon (s35)"
```

---

### Task 8: Documents (depends on s35-default-schema)

The decision changes one thing here: whether the runbook's `user add` example carries `--schema`.

**Files:**
- Modify: `deploy/systemd/README.md` (a new section after "The MCP endpoint is off by default", near line 190)
- Modify: `docs/mcp-deployment.md` (the section "What the account needs in ArangoDB" that s34 added, and "Clients and credentials")
- Modify: `docs/installation.md:95-116` (step 2, "Create the ArangoDB user")
- Modify: `docs/model-operation-vocabulary.md` (one row in "Catalog Coverage", near line 57)
- Modify: `docs/specs/workstation-specific-tests.md` (the `--accounts` mode that s34 documented)
- Modify: `CHANGELOG.md` (`[Unreleased]`, Added)

What `deploy/systemd/README.md` must hold, as a runbook in the file's own voice. Its section title is "Users: one account and one database for each client".

- Who runs it and where: root, on the backend host, against ArangoDB's own socket. A proxy socket is refused. Both proxies refuse `/_api/user`.
- Making the users folder once: `install -d -o root -g hades -m 0750 /etc/hades/users`. Then `HADES_MCP_USERS_DIR` and `HADES_MCP_REQUIRE_ACCOUNTS` in the daemon's environment file.
- Giving the root password without leaving it in the shell history: `read -rs ARANGO_ROOT_PASSWORD` and `export ARANGO_ROOT_PASSWORD`, or a file of mode 0600 named by `--root-password-file`. A password typed as an argument is refused.
- `hades user add laptop --db laptop_kb --tier provision --token-file ./laptop.token`, with the two path flags. What it makes, in order. The token file is the only copy of the token: carry it to the client, then delete it. Restart the daemon. (depends on s35-default-schema: with `flag-required` the example also shows `--schema`.)
- A stopped `add`: run the same command again. The one case it refuses, in plain words, and the way out: `hades user remove <name> --force`, then drop by hand whatever the message named, as root.
- `hades user list`, and what a line in `differs` means.
- A new machine: `hades user transfer --db laptop_kb --to desk --new --token-file ./desk.token`. The old user keeps its account and holds no database.
- A lost token or a reinstall: `hades user rotate laptop --token-file ./laptop-2.token`. A new password: `--password`, and the user's calls fail until the daemon restarts.
- `hades user remove laptop --force`. The database stays with no owner, and only `root` reaches it until a `transfer`. HADES drops no database.
- The clients file is rewritten by the command. Entries made by hand are kept. Comments are not. Do not edit the file while a `hades user` command runs.

What the others must say:

- `docs/mcp-deployment.md`: `hades user add` sets the four grants in "What the account needs in ArangoDB", and the list stays as the description of what it sets. One paragraph on the mark, `hades_user_mark/mark`. A link to the runbook. The sentence that says an operator sets the grants by hand goes.
- `docs/installation.md`: one paragraph at the end of step 2. The `hades` account is the daemon's own. Each MCP client gets its own account from `hades user add`. Link to the runbook.
- `docs/model-operation-vocabulary.md`: the row `hades_user_mark`, route "`db_get` by key only", status PARTIAL.
- `docs/specs/workstation-specific-tests.md`: the `user-admin` target and the new test in `account-wall-mcp`.
- `CHANGELOG.md`: one Added entry that names the five subcommands, the files it writes and the runbook.

No box names, addresses or home paths. Example names are `laptop`, `desk` and `reader`.

- [ ] **Step 1: Write the six documents.**

- [ ] **Step 2: Run the gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: all three pass with no warnings.

- [ ] **Step 3: Commit**

```bash
git add deploy/systemd/README.md docs/mcp-deployment.md docs/installation.md docs/model-operation-vocabulary.md docs/specs/workstation-specific-tests.md CHANGELOG.md
git commit -m "Document the hades user command and the user runbook (s35)"
```

---

## After the last task

The pull request body names the lines of `CLAUDE.md` that this change makes stale, for the owner to edit:

| Lines | What is stale |
|---|---|
| 49-51 | "14 top-level command groups" and its list. `user` is a new group. |
| 114-131 | "ArangoDB access" describes one way to connect. `hades user` uses none of it: it logs in as `root` on ArangoDB's own socket and refuses a proxy socket. |
| 202 | The ArangoDB row of the services table names one transport. |
| 244-255 | Critical rule 1 says HADES connects as the `hades` user, and that a database HADES did not create gets an explicit `hades` grant. A user database now gets `hades` = `none` from `hades user add`, and each MCP client has its own account. |
| 276-293 | Critical rule 4 says to apply a schema file when creating a database. `hades user add` does that itself. |

The body also carries three notes for s36:

- `user add` refuses a name that is in the clients file. A client that exists today with the shared login is removed from the file by hand before `hades user add` makes it a user.
- The daemon's unit must be able to read the users folder.
- This plan tests no proxy. The answer of the deployed proxies to `GET /_api/user/root` is checked on the backend host.

## Not verified

- The ArangoDB HTTP shapes come from the vendor's 3.12 documentation, not from a server: the `full=true` listing and its `"undefined"` value, 404 for a missing user, and that `PATCH` on a user keeps its grants. `server_contract_every_backend_call` is what proves them.
- How soon ArangoDB refuses an old password after a change. The design says at once. The test allows 10 seconds.
- The numbers ArangoDB gives for a missing mark (1202 for the document, 1203 for the collection). The code treats any 404 on that read as no mark.
- That no MCP tool lets a client write into `hades_user_mark`. I did not check tool by tool. The account holds `rw` on its whole database, so it could change the owner in its own mark. The grants, not the mark, decide access.
- The proxies' reply to a read of `/_api/user`. The design says both proxies refuse every method there. `docs/specs/proxy-only-arango.md` 1.7 says a read is refused only if its open question 4 was answered yes. I did not read the proxy's code. A proxy that passes the read still refuses the first write, and the command then names the proxy.
- I ran two scratch builds on the pinned toolchain, outside the repository. `File::try_lock`, `std::os::unix::fs::chown` and `/dev/urandom` work as Task 1 uses them. `serde_yaml` writes and reads back the names in Review Focus 2. Nothing else in this plan was compiled.

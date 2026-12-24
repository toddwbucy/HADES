# g8 Step 3: The Agent's Own ArangoDB Account Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every call of an agent's credential logs in to ArangoDB as that user's agent account. ArangoDB lets that account read the user's database and write only the workspace collections.

**Architecture:** The user's entry in the clients file names a second account in `agent_account`. The loader gives each agent entry that login, and an agent entry without one stops startup. `hades user agent add` makes the account, its password file, the workspace collections and the grants, in recorded steps that a second run can finish. A list in `hades-core` says which grant the agent account holds on each workspace collection, and every command reads that list.

**Tech Stack:** Rust 2024, clap 4, serde_yaml, serde_json, ArangoDB 3.12 user API. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g8-workspace-ops-design.md` on branch `docs/g8-workspace-ops-design`, at `b46584a`. This plan builds its third build step (hub step s41): part 9, the third row of part 1's rule on who makes the collections, and the Checks that belong to them.

**Not in this plan:** the deploy (s42). Proposals (s40). A certificate on an entry, or a folder of files from `agent add` (g9). A read-only workspace collection (g12). Any change to the proxies.

## Assumes from the step before

This branch was cut at `f355730`. It holds s34 and Tasks 1 to 3 of s39. Before Task 2, take in `main` once s39 and s35 are merged there. If they are not merged, stop and ask. Then check each row below against the merged code. Keep the behavior where a name differs.

**From s39** (plan `2026-12-24-g8-step1-workspace-store.md`):

| What this plan uses | Its task | On its branch at `b9e8336` |
|---|---|---|
| `workspace::{COLLECTIONS, WORKSPACES, ENTRIES, PROPOSALS, EVENTS, Caller, CallerRole, WriteRequest, write}` | 1, 2 | yes |
| `workspace::ensure_collections(&ArangoPool)`. It asks for each collection first and makes only a missing one, so a login that may not make one can still call it | 2 | yes, `workspace/store.rs:251` |
| `ConnectionPolicy.role`, `acts_for`, `workspace` | 3 | yes |
| `Client.agent_of`, `Client::user()`, `FileEntry.agent_of`, the five `agent_of` rules, the copy of the user's `default_db`, `ClientSet::with_agent`, the agent arms in `AccountSet::load` and `ClientPolicies::new` | 5 | no |
| `workspace_router` in `mcp_protocol_tests.rs` | 6 | no |
| The test `account_wall_workspace_over_mcp` | 7 | no |
| `user_agent.rs`, `AgentCmd`, `AgentAddArgs`, `AgentRemoveArgs`, `agent_add`, `agent_remove`, `ClientsDoc::agents_of`, `RemoveOutcome.agents_removed`, the `agents` field of `user list` | 9 | no |

**From s35** (plan `2026-12-24-s35-hades-user-command.md` in the s35 worktree):

| What this plan uses | Its task | On its branch at `c169e72` |
|---|---|---|
| `UsersDir`, `SetupRecord`, `write_atomic`, `write_token_file`, `token_file_hash`, `random_secret`, `sha256_hex`, `read_secret_file` | 1 | yes |
| `ClientsDoc`, `FileEntry` with public fields | 2 | yes |
| `UserBackend`, `RootArango`, `Grant`, `Mark`, `parse_explicit_grants`, `need_name`, `segment`, `FakeArango`, `Counted`, the contract `walk`, `with_auth_server` | 3 | yes |
| `add`, `AddRequest`, `Admin`, `UserCmd`, `UserArgs`, `Fx`, `ServerFx`, `Setup::check_clients_file` and `Setup::own_entry` | 4 | yes |
| `transfer`, `remove`, `RemoveOutcome` | 5 | no |
| `rotate_password`, `rotate_token`, `list` | 6 | no |
| The test `account_wall_users_made_by_the_command` | 7 | no |
| The section "Users: one account and one database for each client" in `deploy/systemd/README.md` | 8 | no |

On the s35 branch `user add` sets the service account's `none` before it makes the database (`user_add.rs:536`). That is stricter than setting it right after. This plan changes neither.

**From s40,** which is built beside this step: `workspace::ensure_store(&ArangoPool)`, its Task 2. Only Task 10 here needs it.

## Where this step and s40 meet

| File | s40 | This step |
|---|---|---|
| `workspace/model.rs`, `mod.rs` | New operations | One list, `AGENT_GRANTS`, beside `COLLECTIONS` |
| `workspace/store.rs` | `ensure_store` and more | No change |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | `account_wall_proposals_over_mcp`, on the clients file of `account_wall_workspace_over_mcp` | That set-up gains agent accounts (Task 5), and one new test (Task 8) |
| `mcp_protocol_tests.rs` | Six tools | `workspace_router` gives `reader` another login |
| `docs/mcp-deployment.md`, `CHANGELOG.md` | Its own lines | Its own lines |

Whichever step merges second gives the clients file of s40's test its agent accounts. Without them that daemon does not start, which is the rule of this step.

## The grants

What ArangoDB 3.12 says. The source is its manual, "Managing Users" (`docs.arango.ai/arangodb/3.12/operations/administration/user-management/`), and its HTTP API, "Users" (`docs.arango.ai/arangodb/3.12/develop/http-api/users/`), read on 2026-12-24.

- A document write needs `rw` on the collection and at least `ro` on the database. Making or dropping a collection, or making an index, needs `rw` on the database.
- An account with no access to a database has none to its collections, whatever they are granted.
- A grant that names a collection decides for that collection. Without one, the highest of four decides: the `*` collection grant of that database, the default grant of database `*`, the database's own grant, and the grant on `_system`.
- So a `*` collection grant can raise access and never lowers it. The graph is read-only because the database, `_system` and `*` give no more than `ro`.
- A database with no grant of its own gets the higher of `*` and `_system`.
- A new account starts with no access.
- Collections whose name starts with `_` follow the database grant. Nobody reads `_users`.

What only its source shows, on the 3.12 branch (`RestUsersHandler.cpp`, `User.cpp`, `Collections.cpp`):

- A grant on a collection that does not exist is refused. A grant on a database that does not exist is kept. So the collections come first here.
- Dropping a collection removes every account's grant on it. Clearing a database grant also removes that account's collection grants there.
- The `full=true` listing shows no collection grant of database `*`. It has to be asked for by name.

What the agent account of user `laptop` gets:

| On | Grant | Why |
|---|---|---|
| `_system` | `none` | `rw` there is admin over every database with no grant of its own. Set first, so no moment is open |
| `*`, every other database | `none` | It is the default already. Set, so that nothing rests on a default |
| `laptop_kb` | `ro` | Reads, search and traversal. No collection, index or graph can be made |
| `laptop_kb`, collection `*` | `ro` | The design's row. It says in the listing what the rest of the database is |
| `hades_ws_workspaces` | `rw` | Every workspace write updates its counters |
| `hades_ws_entries` | `rw` | add, change, remove |
| `hades_ws_proposals` | `rw` | propose and revise (s40) |
| `hades_ws_events` | `rw` | Every write appends its event in the same transaction |

These get no grant of their own, so they are `ro`: `<graph>_nodes` and `<graph>_edges`, `documents`, `chunks`, `embeddings`, every `codebase_` collection, `hades_schema`, `hades_user_mark`, `hades_reading_` and `persephone_` collections, and any collection made later.

**What this wall does not cover.** At ArangoDB's level the agent account can change or erase any row of the four workspace collections, history included. HADES alone keeps an agent from deleting a workspace. The graph is what this step protects.

## Calls of mine

Each can be overruled before the build starts.

1. **The grant list is `workspace::AGENT_GRANTS` in `hades-core`,** beside the collection names. A unit test fails when a workspace collection has no row there.
2. **The command an operator runs after a new workspace collection is `hades user agent sync`.** It takes no user name. It repairs the collections and grants of every user that has an agent account.
3. **`agent add` keeps a record, `<user>.agent-setup.json`,** on the pattern of `user add`. One unfinished agent setup per user. It holds no secret.
4. **`agent add` and `agent remove` always need the root password,** also for a second agent. Each run of `add` sets and checks the grants again. One rule is easier than two.
5. **`agent remove` clears a stopped `agent add`.** Without this an account could be left that no command removes.
6. **`agent add` refuses a database that does not carry the mark of that user.** It would make collections in it as root.
7. **A user with no database may get an agent.** The account holds `none` everywhere until a `transfer` gives the user a database.
8. **After a `transfer` the old user's agent account holds an explicit `none` on the database.** Its old grant is cleared first, which takes the collection grants with it.
9. **An agent account with no agent entry is reported by `user list`** as a difference. Only a stopped command or a hand edit leaves one.
10. **The daemon reads the agent account's password also when the user has no agent entry.** A bad file is then found at startup and not when an agent is added.
11. **The root backend gains four calls and not one.** The design names the grant on one collection. Making the store, reading the grants back and reading the default collection grant are the other three.
12. **A clients file from build step 1, with an agent entry and no `agent_account`, is refused and not converted.** Nothing was deployed with one. The error names the way out.

## Global Constraints

- No path lets an agent's call log in as its user's account or as the shared service account. A missing login is an error at startup, never a default.
- Four tests fail if such a fallback is ever added: `an_agent_without_an_agent_account_stops_the_load` (Task 5), `an_agent_never_gets_its_users_login` (Task 5), `an_agent_without_its_own_login_stops_startup` (Task 5) and `account_wall_agent_made_by_the_command` (Task 8).
- Authority comes from the clients file, never from request bytes. This step adds no MCP tool, no `DaemonCommand` and no tier.
- `hades user` stays CLI only. It logs in as `root` on ArangoDB's own socket and refuses a proxy socket.
- A failure never reports success. Each run that reports success has set the grants and read them back.
- The commands open only databases that an entry of the clients file names as a `default_db`. None walks over all databases.
- An account this command did not make is never adopted.
- A password or a token never appears in a command line, a log line, an error, an envelope, the clients file, a record or the repository. Every secret is a `hades_core::config::Password`.
- Request paths are built only from names that passed `segment` in `user_arango.rs`, or through `db::crud`.
- No database is dropped. No test, example or default names `Conveyance_KG`.
- Comments explain why, and cite g8 where the code is new.
- The build machine has no test ArangoDB. A test marked CI, and every test whose name starts with `server_` or `account_wall_`, is proved by the pull request's job "Isolated database contracts", step "Account wall contracts with logins on". Locally it builds and prints its skip line. The runner `scripts/test_isolated_database.py` does not change: its three `--accounts` targets match these tests by file and by name.
- Every cargo command runs with `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. The gates before each commit are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`.
- Each task that changes behavior adds its line to `CHANGELOG.md` under `[Unreleased]`, in its own commit.
- Each commit message ends with the attribution lines of the session that makes it.

## Review Focus

1. A later goal adds a workspace collection and forgets its grant. A unit test fails (Task 1). After the fix, `agent sync` repairs the users that exist (Task 7).
2. The agent account holds a grant through a side door: `*`, the default collection grant, or an explicit `rw` on one graph collection. The check names it, and `agent add` and `list` do not call it clean (Task 2).
3. `agent add` stops at any point, and the operator runs it again. It finishes, adopts nothing, and leaves no agent entry without an account (Task 4).
4. A user is named `laptop_agent`, or a user's name is 27 characters long. Both are refused before anything is made (Task 4).
5. A database is transferred while both users have agents. The old agent reads nothing and the new one has its grants (Task 6).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/workspace/model.rs`, `mod.rs` | `AgentAccess` and `AGENT_GRANTS` |
| `crates/hades-core/src/test_support.rs` | `AccountFixture::make_agent` |
| `crates/hades-core/tests/account_wall.rs` | The check of this step, with no HADES gate in the path |
| `crates/hades-cli/src/commands/user_arango.rs` | Four calls on `UserBackend`, the agent's grants set and checked, the fake |
| `crates/hades-cli/src/commands/mcp_clients.rs` | `agent_account`, its rules, `Login` |
| `crates/hades-cli/src/commands/mcp_accounts.rs` | The agent account's password, and which login an agent entry gets |
| `crates/hades-cli/src/commands/mcp_server.rs` | An agent's `Authority` holds that login. `PoolCache` does not change |
| `crates/hades-cli/src/commands/user_store.rs` | `AgentRecord` |
| `crates/hades-cli/src/commands/user_agent.rs` | `agent add`, `agent remove`, `agent sync` |
| `crates/hades-cli/src/commands/user.rs`, `user_add.rs`, `user_transfer.rs`, `user_remove.rs`, `user_rotate.rs`, `user_list.rs`, `main.rs` | What each gains in part 9 |
| `crates/hades-cli/src/commands/mcp_protocol_tests.rs`, `crates/hades-cli/tests/codebase_lifecycle.rs` | Tests |
| `docs/mcp-deployment.md`, `deploy/systemd/README.md`, `docs/specs/workstation-specific-tests.md`, `CHANGELOG.md` | Documents |

This step adds no collection. Lists of known collections need no new row: `is_data_owned` (`workspace_setup/database.rs:165`), `CollectionProfile`, `db.purge`, the export and the coverage table. `AGENT_GRANTS` is a new list, and Task 1 ties it to `COLLECTIONS`.

---

### Task 1: The grant list, and ArangoDB's own refusal

Proof: local for the list. CI for the wall. This task needs only what is on the branch today.

**Files:**
- Modify: `crates/hades-core/src/workspace/model.rs` (after `COLLECTIONS`), `mod.rs`
- Modify: `crates/hades-core/src/test_support.rs:210-279` (`AccountFixture`)
- Test: `model.rs`, `crates/hades-core/tests/account_wall.rs`

**Interfaces:**
- Consumes: `workspace::{COLLECTIONS, ensure_collections, write}`, `with_temp_accounts(tag, f)`, `AccountFixture::client(&TestAccount, database) -> ArangoClient`, `ArangoPool::new(reader, writer)`, `dispatch::dispatch(&pool, &config, cmd)`, `transaction::run(&pool, Vec<String>, f)`.
- Produces, re-exported from `workspace`:

```rust
/// What a user's agent account may do in one workspace collection (g8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentAccess { ReadWrite, ReadOnly }

/// The agent account's grant on each workspace collection, by name. A new
/// workspace collection needs a row here, and `hades user agent sync` then
/// gives it to the users that exist. No grant follows the name prefix (g8).
pub const AGENT_GRANTS: [(&str, AgentAccess); 4] = [
    (WORKSPACES, AgentAccess::ReadWrite),
    (ENTRIES, AgentAccess::ReadWrite),
    (PROPOSALS, AgentAccess::ReadWrite),
    (EVENTS, AgentAccess::ReadWrite),
];
```

- Produces, in `test_support.rs`:

```rust
impl AccountFixture {
    /// `owner`'s agent account, `{owner.user}_agent`, with the grants of the
    /// design's part 9 on `owner.database`. Makes the workspace collections
    /// first, as `root`. Removed with the fixture.
    pub async fn make_agent(&self, owner: &TestAccount) -> TestAccount;
}
```

- `make_agent` reads `ARANGO_AUTH_ROOT_PASSWORD` for its root client, as `with_temp_accounts` does. The password is `fake-pw-{owner.user}_agent`. It sets the grants in the order of "The grants": `_system` `none`, `*` `none`, the database `ro`, collection `*` `ro`, then each row of `AGENT_GRANTS`. A collection grant is `PUT user/{account}/database/{database}/{collection}` with `{"grant": ..}`, on `_system`.
- `AccountFixture::remove` also deletes `{a.user}_agent` and `{b.user}_agent`. A 404 for those two is not a failure.

- [ ] **Step 1: Write the failing tests.** In `model.rs`:

```rust
#[test]
fn every_workspace_collection_has_one_agent_grant() {
    // Review Focus 1. A collection without a row would be read-only for agents
    // without a word.
    let mut granted: Vec<&str> = AGENT_GRANTS.iter().map(|(name, _)| *name).collect();
    let mut held = COLLECTIONS.to_vec();
    granted.sort_unstable();
    held.sort_unstable();
    assert_eq!(granted, held);
}
```

In `account_wall.rs`:

```rust
/// The check of g8 step 3. No HADES gate is in this path: bare clients, and
/// `dispatch` below the service layer that holds the tier check.
#[tokio::test]
async fn arangodb_holds_the_agent_account_to_the_workspace_collections() {
    with_temp_accounts("agent", |fx| async move {
        let agent = fx.make_agent(&fx.a).await;
        let config = HadesConfig::default();
        let pool = |account| {
            let client = fx.client(account, &fx.a.database);
            ArangoPool::new(client.clone(), client)
        };
        let (person_pool, agent_pool) = (pool(&fx.a), pool(&agent));
        let create = DaemonCommand::KgCreate(KgCreateParams { name: "notes".into() });
        dispatch(&person_pool, &config, create).await.unwrap();
        let node = |key: &str| DaemonCommand::KgAddNode(KgAddNodeParams {
            graph: "notes".into(), key: key.into(), data: json!({"label": "n"}),
        });
        dispatch(&person_pool, &config, node("mine")).await.unwrap();

        // The graph: refused for the bare login, and for the command itself.
        let bare = fx.client(&agent, &fx.a.database);
        let error = bare.post("document/notes_nodes", &json!({"_key": "x"})).await.unwrap_err();
        assert!(refused_by_arangodb(&error), "{error}");
        assert!(dispatch(&agent_pool, &config, node("theirs")).await.is_err());
        let owner = fx.client(&fx.a, &fx.a.database);
        assert_eq!(owner.get("collection/notes_nodes/count").await.unwrap()["count"], 1);
        // It still reads the graph.
        bare.get("document/notes_nodes/mine").await.unwrap();

        // The workspace: accepted.
        for (collection, _) in AGENT_GRANTS {
            bare.post(&format!("document/{collection}"), &json!({"_key": "x"}))
                .await
                .unwrap_or_else(|e| panic!("{collection}: {e}"));
        }
    })
    .await;
}
```

Add these in the same style, each with its own `with_temp_accounts` and `make_agent`:
- `the_agent_account_writes_through_a_transaction`: `transaction::run` on the agent's pool over the four names inserts one row in `ENTRIES` and commits, and the row is there. The same call over `ENTRIES` and `notes_nodes` fails, and neither collection gains a row. Then `workspace::write` on the agent's pool runs `create` and one `add` of a note, with a caller of role `Agent`. Both succeed.
- `the_agent_account_changes_nothing_else`: each of these is refused by ArangoDB for the bare login: an AQL `INSERT {} INTO notes_nodes` and an AQL `UPDATE` of the row `mine` (`POST cursor`), `POST document/hades_schema`, `POST document/documents`, `POST collection`, `POST index?collection=hades_ws_entries` with a persistent index, `PUT collection/notes_nodes/truncate`, and `DELETE collection/hades_ws_entries`. The person's login makes `hades_schema` and `documents` first, so a 404 is not taken for a refusal. The row `mine` is unchanged at the end.
- `the_agent_account_reaches_no_other_database`: the agent's login gets `collection` in A's database, and is refused in B's, in the shared one and in `_system`.

The production change that fails the first two: a database grant of `rw`, or a missing row of `AGENT_GRANTS`.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-core --lib workspace::model && cargo build -p hades-core --tests`
Expected: FAIL to compile, `AGENT_GRANTS` not found.

- [ ] **Step 3: Write the list and `make_agent`.**

- [ ] **Step 4: Run the gates.** Expected: PASS. In CI, `account-wall-core: PASS`.

If ArangoDB refuses the agent's transaction or its write, stop and report. Do not widen a grant to make the test pass.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/workspace crates/hades-core/src/test_support.rs crates/hades-core/tests/account_wall.rs
git commit -m "Prove that ArangoDB holds an agent account to the workspace (g8)"
```

---

### Task 2: Collection grants as root, set and checked (waits on s35 and s39 in the branch)

Proof: local with the fake. CI for the contract.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_arango.rs`

**Interfaces:**
- Consumes: `UserBackend`, `RootArango` (`system`, `pool`, `user_api`), `segment`, `need_name`, `Grant`, `explicit_grants`, `FakeArango`, `Counted`, `METHODS`, `READS`, `walk`, `Names`. `workspace::{AGENT_GRANTS, AgentAccess, COLLECTIONS, ensure_collections}`.
- Produces:

```rust
// Four calls on the trait UserBackend.
/// Make the workspace collections that are missing. Changes none that exists.
async fn make_workspace_store(&self, database: &str) -> Result<()>;
/// ArangoDB refuses one for a collection that does not exist, except `*`.
async fn set_collection_grant(&self, account: &str, database: &str, collection: &str, grant: Grant) -> Result<()>;
/// The account's own grant on every collection of `database`, and on `*`.
async fn collection_grants(&self, account: &str, database: &str) -> Result<BTreeMap<String, Grant>>;
/// What the account gets on a collection of a database it has no entry for.
async fn default_collection_grant(&self, account: &str) -> Result<Grant>;

/// Give `account` what an agent account holds. The collections must exist.
pub(crate) async fn set_agent_grants<B: UserBackend>(arango: &B, account: &str, database: Option<&str>) -> Result<()>;
/// Take `account` off `database`, its collection grants included.
pub(crate) async fn revoke_agent_grants<B: UserBackend>(arango: &B, account: &str, database: &str) -> Result<()>;
/// What differs from that. Empty when all is right.
pub(crate) async fn agent_grant_differences<B: UserBackend>(arango: &B, account: &str, database: Option<&str>) -> Result<Vec<String>>;
```

- `RootArango` sends:

| Method | Request |
|---|---|
| `make_workspace_store` | `workspace::ensure_collections(&self.pool(database))` |
| `set_collection_grant` | `PUT user/{account}/database/{database}/{collection}` with `{"grant": ..}`. `Grant::Unset` is refused, as in `set_grant` |
| `collection_grants` | `GET user/{account}/database?full=true`, then `result.{database}.collections`. A database that is not listed is an error. The level names parse as in `parse_explicit_grants`, so move that match into one function |
| `default_collection_grant` | `GET user/{account}/database/%2A/%2A`, then the text in `result` |

- `set_agent_grants` calls, in this order: `set_grant` on `_system` `none`, `set_grant` on `*` `none`. With a database: `set_grant` on it `ro`, `set_collection_grant` on `*` `ro`, then one for each row of `AGENT_GRANTS`.
- `revoke_agent_grants` calls `clear_grant`, then `set_grant` with `none`.
- `agent_grant_differences` returns these lines, in this order:

| Finding | Line |
|---|---|
| the account is missing, and then nothing else is checked | `account '{a}' does not exist` |
| the database is not `ro` | `'{a}' holds {got} on '{db}', expected ro` |
| `_system` is not an explicit `none` | `'{a}' holds {got} on _system, expected none` |
| another database is `rw` or `ro` | `'{a}' holds {got} on '{other}', expected no grant` |
| `*` is `rw` or `ro` | `'{a}' holds {got} on every database by default, expected none` |
| the default collection grant is `rw` or `ro` | `'{a}' holds {got} on every collection by default, expected none` |
| a name of `AGENT_GRANTS` is not in the listing | `collection '{c}' does not exist in '{db}'` |
| its grant is another one | `'{a}' holds {got} on '{db}/{c}', expected {want}` |
| collection `*` is not `ro` | `'{a}' holds {got} on '{db}/*', expected ro` |
| any other collection has a grant of its own | `'{a}' holds {got} on '{db}/{c}', expected no grant of its own` |

- `FakeArango`: a database holds a set of collection names. `make_workspace_store` adds the four. Collection grants are kept by account, database and collection. `set_collection_grant` fails for a collection that is not there, except `*`. `clear_grant` and `delete_account` remove the collection grants. Test helpers: `with_collection(database, name)`, `has_collection(database, name)`, `collection_grant(account, database, name) -> Grant`, `drop_collection(database, name)`, which also removes the grants on it.
- `METHODS` holds 18 names. `collection_grants` and `default_collection_grant` join `READS`. `Counted` logs `set_collection_grant` as `set_collection_grant {account} {database} {collection} {grant}`.

- [ ] **Step 1: Write the failing tests**

```rust
async fn with_agent() -> FakeArango {
    let arango = FakeArango::new().with_database("laptop_kb").with_database("other_kb")
        .with_account("laptop_agent").with_collection("laptop_kb", "notes_nodes");
    arango.make_workspace_store("laptop_kb").await.unwrap();
    set_agent_grants(&arango, "laptop_agent", Some("laptop_kb")).await.unwrap();
    arango
}

#[tokio::test]
async fn the_agent_check_names_every_side_door() {
    // Review Focus 2.
    let differs = |arango: FakeArango| async move {
        agent_grant_differences(&arango, "laptop_agent", Some("laptop_kb")).await.unwrap()
    };
    assert!(differs(with_agent().await).await.is_empty());

    let arango = with_agent().await;
    arango.set_grant("laptop_agent", "laptop_kb", Grant::Rw).await.unwrap();
    assert_eq!(differs(arango).await, ["'laptop_agent' holds rw on 'laptop_kb', expected ro"]);

    let arango = with_agent().await;
    arango.set_collection_grant("laptop_agent", "laptop_kb", "notes_nodes", Grant::Rw).await.unwrap();
    assert_eq!(differs(arango).await,
        ["'laptop_agent' holds rw on 'laptop_kb/notes_nodes', expected no grant of its own"]);

    let arango = with_agent().await;
    arango.set_collection_grant("laptop_agent", "*", "*", Grant::Rw).await.unwrap();
    assert_eq!(differs(arango).await,
        ["'laptop_agent' holds rw on every collection by default, expected none"]);

    let arango = with_agent().await;
    arango.drop_collection("laptop_kb", "hades_ws_events");
    assert_eq!(differs(arango).await, ["collection 'hades_ws_events' does not exist in 'laptop_kb'"]);
}
```

Add these:
- `the_agent_grants_are_set_in_an_order_that_opens_nothing`: over `Counted`, the writes of `set_agent_grants` are the eight calls in the order above, starting with `set_grant laptop_agent _system none`. With `None` they are the first two.
- `a_revoked_agent_holds_an_explicit_none`: after `revoke_agent_grants` the grant is `None`, no collection grant is left, and `agent_grant_differences(.., None)` is empty.
- `a_grant_on_the_default_collection_of_every_database_is_read`: a `*` grant of `rw` on the database's collection `*` gives the `'laptop_kb/*'` line.
- In `root_sends_the_documented_requests`, the exact path and body of the three HTTP calls, with `%2A` for `*`.
- Extend `walk`, which runs on the fake and on the server. Before the store exists, `set_collection_grant` on `hades_ws_entries` fails and on `*` passes. `make_workspace_store` twice passes. After `set_agent_grants`, `agent_grant_differences` is empty and `login_works` is true. `clear_grant` leaves every collection grant `Unset`. A new account's `default_collection_grant` is `Grant::None`, and after `rw` on `*` and `*` it is `Rw`.
- In `server_contract_every_backend_call`: drop `hades_ws_entries` as root, make the store again, and see that the grant on it is `Unset`. This pins why `agent sync` exists.
- `empty_name_answers` and `walk_every_method` cover the four new methods.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::user_arango`
Expected: FAIL to compile, `set_agent_grants` not found.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run the gates.** Expected: PASS. In CI, `user-admin: PASS`. If the server and the fake differ, change the fake, and stop if a rule under "The grants" was wrong.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/user_arango.rs
git commit -m "Set and check an agent account's collection grants as root (g8)"
```

---

### Task 3: `agent_account` in the clients file

Proof: local.

This task adds the field and four of the five rules. The rule that an agent needs one comes in Task 5, together with the login. Until then `hades user agent add` still writes an entry without it.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs` (`Client`, `FileEntry`, `ClientSet::load`, `ClientsDoc`)
- Modify: `crates/hades-cli/src/commands/user_add.rs:300-338` (`check_clients_file`), and every literal of `Client` and `FileEntry`

**Interfaces:**
- Consumes: `valid_name`, the `accounts` set in `ClientSet::load`, `Client.agent_of`.
- Produces:

```rust
pub struct Client {
    // ... the fields of today
    /// The ArangoDB account this user's agents log in as (g8). The loader
    /// copies it onto each agent entry, as it copies `default_db`.
    pub agent_account: Option<String>,
}
// FileEntry gains, with skip_serializing_if as its neighbors have:
#[serde(default)] pub agent_account: Option<String>,

impl ClientsDoc {
    pub fn set_agent_account(&mut self, name: &str, account: Option<&str>) -> Result<()>;
}
```

- The rules. Each error starts `MCP client '{name}' in {path}: `.

| Rule | The error goes on |
|---|---|
| Only on an entry with `arango_user`. This covers an agent entry too | `agent_account is set and arango_user is not: only a user has an agent account` |
| The account name rule. The value is not echoed, since a secret may have been pasted | `agent_account is not an account name: 1 to 32 characters of a-z, 0-9, '-' and '_', starting with a letter or digit` |
| Not `root` or `hades` | `agent_account '{value}' is reserved` |
| No account twice in the file, over `arango_user` and `agent_account` together. Both go into the one `accounts` set | `agent_account '{value}' is already the account of an entry`. For an `arango_user` the text of today stays |

- `check_clients_file` of `user add`: an entry whose `agent_account` is the new user's name is a conflict, with the text it has for `arango_user`. The `--service-account` check looks at `agent_account` as well.

- [ ] **Step 1: Write the failing tests**
  - `a_user_may_name_an_agent_account`: `ACCOUNT` with `agent_account: alpha_agent` loads, and `clients()[0].agent_account` is `Some("alpha_agent")`.
  - `each_agent_account_rule_stops_the_load`: one body for each row. Each error names the client and holds the row's text. A pasted secret with an uppercase letter is not in the error.
  - `no_account_name_appears_twice`: four bodies. The same name in both fields of one entry. `agent_account` equal to a later `arango_user`, and to an earlier one. Two users with one `agent_account`.
  - `an_agent_entry_gets_its_users_agent_account`: the loaded `reader` has `agent_account: Some("alpha_agent")`, in both file orders.
  - `a_rewrite_keeps_the_agent_account`: `set_agent_account` then `save` then `load` gives it back. With `None` the file holds no `agent_account` key.
  - In `user_add.rs`, `a_name_that_is_an_agent_account_is_refused` (Review Focus 4): with `agent_account: laptop_agent` on user `laptop`, `add("laptop_agent", ..)` is refused, names client `laptop`, and `writes()` is empty.
- [ ] **Step 2: Run them.** `cargo test -p hades-cli --bin hades commands::mcp_clients`. Expected: FAIL to compile, no field `agent_account`.
- [ ] **Step 3: Implement.** Copy the field onto agent entries after the loop, where `default_db` is copied.
- [ ] **Step 4: Run the gates.** Expected: PASS, with every s11, s30, s34, s35 and s39 test unchanged but for the new field in literals.
- [ ] **Step 5: Commit.** `git commit -m "Let a user's entry name its agent account (g8)"`

---

### Task 4: `hades user agent add` makes the account

Proof: local with the fake. CI for the `server_` test.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_store.rs` (the record), `user_agent.rs`, `user.rs` (the arm in `run`)
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 2's `make_workspace_store`, `set_agent_grants`, `agent_grant_differences`. Task 3's `set_agent_account`. From s35: `Admin`, `UsersDir`, `write_atomic`, `random_secret`, `token_file_hash`, `write_token_file`, `name_is_taken`, `valid_name`, `connect`, `check_common`, `Fx`, `ServerFx`.
- Produces, in `user_store.rs`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentStep { Account, PasswordFile, Store, Grants, User, Client, Done }

/// What one unfinished `agent add` has made so far. It holds no secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRecord {
    pub format: String,               // AGENT_RECORD_FORMAT, any other value is refused on read
    pub user: String,
    pub account: String,
    pub agent: String,
    pub next: AgentStep,
    pub in_flight: bool,
    pub token_sha256: Option<String>,
}
pub const AGENT_RECORD_FORMAT: &str = "hades-agent-setup-v1";

impl UsersDir {   // the file is `<user>.agent-setup.json`, mode 0600
    pub fn agent_record(&self, user: &str) -> Result<Option<AgentRecord>>;
    pub fn save_agent_record(&self, record: &AgentRecord) -> Result<()>;
    pub fn remove_agent_record(&self, user: &str) -> Result<bool>;
    pub fn agent_records(&self) -> Result<Vec<AgentRecord>>;
}
```

- `records()` of s35 matches `.setup.json`. The new name ends in `-setup.json`, so neither list sees the other's file. A test holds that.
- Produces, in `user_agent.rs`, in place of s39's `agent_add`:

```rust
pub(crate) struct AgentAddRequest { pub name: String, pub user: String, pub token_file: PathBuf }
pub(crate) struct AgentAddOutcome {
    pub account: String,
    pub made_account: bool,
    pub resumed: bool,
    pub database: Option<String>,
}
pub(crate) async fn agent_add<B: UserBackend>(admin: &Admin<'_, B>, request: &AgentAddRequest) -> Result<AgentAddOutcome>;
/// `{user}_agent`, or why there is none.
pub(crate) fn agent_account_name(arango_user: &str) -> Result<String>;
```

- `Fx` and `ServerFx` gain `agent_add(name, user)`, with the token file `<token dir>/<name>.token`.
- The account is the one the user's entry names in `agent_account`, else `agent_account_name(arango_user)`.
- The checks. All run before the first write, and each refusal ends `Nothing was changed.`

| State | The message contains |
|---|---|
| `name` is not a client name | the name rule |
| `name` is in the clients file, and the entry is not the one this setup wrote | `'{name}' is already in {clients file}` |
| `user` has no entry, or it has no `arango_user` | `'{user}' is not a user in {clients file}` |
| the user's account name is over 26 characters | `the account name '{user}' holds {n} characters. An agent account is that name with '_agent' added, and a name holds at most 32` |
| the account name is an entry's `arango_user`, another entry's `agent_account`, or `--service-account` | `the account name '{account}' is already used` and by what |
| a record of this user names another agent | `a setup of agent '{other}' for user '{user}' is unfinished`, and `hades user agent remove {other}` |
| the account exists, the entry does not name it and the record does not acknowledge it | `ArangoDB account '{account}' exists and this command did not make it` |
| the same, and the record says `in_flight` for `Account` | `the earlier run stopped while account '{account}' was being made`, `cannot tell who made it`, and `hades user agent remove {name}` |
| the entry or the record names the account, and it is gone | `account '{account}' is gone`, and `hades user agent remove` |
| the user has a database, and its mark's owner is not `user` | `database '{db}' does not carry the mark of user '{user}'` |
| the token file exists and does not hold this setup's token, or it is the clients file | as in `user add` |

- The steps. The record is saved with the new `next` after each.

| Step | What it does | On a second run |
|---|---|---|
| `Account` | Saves `in_flight: true`, then `create_account(account, random_secret())`. Skipped when the entry names the account | by the checks above |
| `PasswordFile` | `write_password(account, ..)`. The first run's password is lost with its memory, so a second run calls `set_password` first | yes |
| `Store` | `make_workspace_store(db)`. Skipped without a database | always |
| `Grants` | `set_agent_grants(account, db)`. Then `agent_grant_differences` must be empty | always |
| `User` | `set_agent_account(user, Some(account))` and save | yes |
| `Client` | The token's hash goes into the record, then `write_token_file`, then the entry `{name, tier: read, token_sha256, agent_of: user}` and a save. The token rules are those of `Setup::write_client` (`user_add.rs:607`) | yes |
| `Done` | `remove_agent_record(user)` | |

- A run always starts at `Store` or earlier, whatever the record says. So a run that reports success has set and checked the grants itself.
- `run` calls `check_common`, `UsersDir::open` and `connect` for `agent add`, as for `user add`.
- An error after the first write says `the setup of agent '{name}' stopped. Run the same command again to finish it, or 'hades user agent remove {name}' to clear it`. After a create request with no answer it does not promise the second run, as `Setup::what_now` does.
- The envelope of `user.agent.add` gains `agent_account`, `made_account`, `database`, `password_file` and `resumed`. A failure prints one too, with `success: false` and `error`.
- The help text of `agent add` says that it needs the root password.
- In every `server_` test of this plan and in Task 8, the role given to `AuthServer::name` for a user holds at most 4 characters. The name it returns must stay within 26, and the prefix takes up to 20.

- [ ] **Step 1: Write the failing tests** in `user_agent.rs`

```rust
#[tokio::test]
async fn agent_add_makes_the_account_before_the_entry() {
    let fx = Fx::new();
    fx.add("laptop", "laptop_kb").await.unwrap();
    fx.arango.clear();
    let outcome = fx.agent_add("reader", "laptop").await.unwrap();
    assert!(outcome.made_account && !outcome.resumed);
    assert_eq!(fx.arango.writes(), [
        "create_account laptop_agent",
        "make_workspace_store laptop_kb",
        "set_grant laptop_agent _system none",
        "set_grant laptop_agent * none",
        "set_grant laptop_agent laptop_kb ro",
        "set_collection_grant laptop_agent laptop_kb * ro",
        "set_collection_grant laptop_agent laptop_kb hades_ws_workspaces rw",
        "set_collection_grant laptop_agent laptop_kb hades_ws_entries rw",
        "set_collection_grant laptop_agent laptop_kb hades_ws_proposals rw",
        "set_collection_grant laptop_agent laptop_kb hades_ws_events rw",
    ]);
    fx.assert_agent_finished("reader", "laptop", "laptop_kb");
}

#[tokio::test]
async fn a_stop_at_any_arangodb_call_is_finished_by_a_second_agent_add() {
    // Review Focus 3.
    let clean = Fx::new();
    clean.add("laptop", "laptop_kb").await.unwrap();
    clean.arango.clear();
    clean.agent_add("reader", "laptop").await.unwrap();
    for stop in 1..=clean.arango.calls().len() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.fail_on(stop);
        fx.agent_add("reader", "laptop").await.expect_err("the first run stops");
        // The file the daemon reads never holds an agent without an account.
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        assert!(doc.entry("reader").is_none(), "stop {stop}");
        fx.agent_add("reader", "laptop").await
            .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
        fx.assert_agent_finished("reader", "laptop", "laptop_kb");
    }
}
```

`Fx::assert_agent_finished(agent, user, database)` checks all of these. `ClientSet::load` accepts the file, the agent's entry has `agent_of` and no account, and the user's entry has the `agent_account`. The password file is mode 0640 and holds the fake's password for the account. The token file is mode 0600 and authenticates as the agent. `agent_grant_differences` is empty. No agent record is left.

s39's test `agent_add_writes_an_entry_and_a_token_and_asks_arangodb_nothing` goes, because this step ends that rule. Its other tests stay, on the new function. Add these:
- `each_agent_add_refusal_changes_nothing`: one case for each row of the check table. The clients file bytes are the same, `writes()` is empty, and no token file is left.
- `a_long_user_name_gets_no_agent` (Review Focus 4): 26 characters pass `agent_account_name` and 27 fail, naming the count.
- `an_agent_account_something_else_made_is_never_adopted`: `FakeArango::new().with_account("laptop_agent")`.
- `a_create_with_a_lost_answer_is_not_adopted`: `lose_ack("create_account")`. The second run is refused and writes nothing.
- `a_second_agent_shares_the_account`: `made_account` is false, there is no `create_account` or `set_password` in the writes, and both agents load.
- `a_user_without_a_database_may_have_an_agent`: only the grants on `_system` and `*` are set, and no store is made.
- `a_grant_that_does_not_stick_stops_agent_add`: `Counted` ignores one `set_collection_grant`, so give `ignore_grant` that call too. The run fails, the message names the collection, and there is no entry.
- `no_secret_reaches_the_agent_record_or_an_error`, on the model of the test in `user_add.rs:1554`.
- `the_two_kinds_of_record_do_not_mix`: with both files in the folder, `records()` and `agent_records()` each list one.
- `server_agent_add_gives_a_walled_agent`, inside `with_auth_server("agentadd", ..)`, on `ServerFx`: `add` two users, then `agent_add`. With the password file, the agent's login reads its user's database, writes a row in `hades_ws_entries`, and is refused a row in `documents` and any request to the other user's database. The user's own login still writes `documents`.

- [ ] **Step 2: Run them.** `cargo test -p hades-cli --bin hades commands::user_agent`. Expected: FAIL to compile, `AgentAddRequest` not found.
- [ ] **Step 3: Implement,** with one `CHANGELOG.md` line under "Added".
- [ ] **Step 4: Run the gates.** Expected: PASS. In CI, `user-admin: PASS`.
- [ ] **Step 5: Commit.** `git commit -m "Make an ArangoDB account for a user's agents (g8)"`

---

### Task 5: An agent's calls run on the agent account, or nothing starts

Proof: local. The changed test in `codebase_lifecycle.rs` is CI.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs`, `mcp_accounts.rs:42-82` (`AccountSet::load`), `mcp_server.rs:129-178` (`ClientPolicies::new`)
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs` (`workspace_router` and its assertion on the login)
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (the set-up of `account_wall_workspace_over_mcp`)
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 3's `Client.agent_account`. `read_secret_file(owner, path, 0o007)`. Task 1's `AccountFixture::make_agent`.
- Produces:

```rust
/// Which ArangoDB login a client's calls run as (g8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Login<'a> {
    /// The daemon's own. Only for an entry that is neither a user nor an agent.
    Shared,
    Account(&'a str),
    /// An agent whose user has no agent account. Startup stops on it. It is a
    /// value of its own so that no caller can read it as `Shared`.
    Missing,
}
impl Client { pub fn login(&self) -> Login<'_>; }
```

- `login()`: with `agent_of`, the `agent_account` or `Missing`. Else with `arango_user`, that account. Else `Shared`.
- The loader's last rule, after the loop. `agent_of` must name an entry with an `agent_account`: `agent_of '{user}' has no agent_account, so this agent has no login of its own. Take this entry out of the file, then make the agent with hades user agent add`.
- `AccountSet::load`: for each user with an `agent_account`, it reads `<users dir>/<agent_account>.password` with the owner text `MCP client '{user}', agent account`, also when the user has no agent. Each agent entry gets that `Arc<Account>`. `Login::Missing` is an error that names the agent. It never looks up the user's login for an agent.
- `ClientPolicies::new`: the account must be loaded and its `user` must equal the name in `Login::Account`. Else startup stops with `MCP client '{name}' has no login loaded for account '{account}'`. `Missing` stops it too.
- `PoolCache::entry_for` (`mcp_server.rs:390`) does not change. Its key is the account and the database, so the person and the agents get two pools.
- `with_agent(client, user)`, the test helper of s39, sets `agent_account` to `{user}_agent` on both entries.

- [ ] **Step 1: Write the failing tests.** In `mcp_clients.rs`:

```rust
#[test]
fn an_agent_without_an_agent_account_stops_the_load() {
    // The rule that no agent ever falls back to its user's login.
    let body = format!("{}{}    agent_of: alpha\n",
        ACCOUNT.replace("{A}", ALPHA), entry("reader", "read", BETA));
    let m = load_err(&body);
    assert!(m.contains("'reader'") && m.contains("agent_of 'alpha' has no agent_account"), "{m}");
}
```

In `mcp_accounts.rs`:

```rust
#[test]
fn an_agent_never_gets_its_users_login() {
    let clients = ClientSet::from_entries(vec![
        ("laptop".into(), ClientTier::Read, "t".into()),
        ("reader".into(), ClientTier::Read, "u".into()),
    ]).with_account("laptop", "laptop").with_agent("reader", "laptop");
    let dir = users_dir(&[("laptop", "pw-person\n", 0o640), ("laptop_agent", "pw-agent\n", 0o640)]);
    let set = AccountSet::load(&clients, Some(dir.path()), true).unwrap();
    assert_eq!(set.for_client("laptop").unwrap().user, "laptop");
    let agent = set.for_client("reader").unwrap();
    assert_eq!((agent.user.as_str(), agent.password.expose()), ("laptop_agent", "pw-agent"));

    // Without the agent's file the user's own is right there, and is not used.
    std::fs::remove_file(dir.path().join("laptop_agent.password")).unwrap();
    let m = load_err(&clients, Some(dir.path()), true);
    assert!(m.contains("'laptop', agent account") && m.contains("laptop_agent.password is missing"), "{m}");
}
```

Add these:
- In `mcp_accounts.rs`, `an_unsafe_agent_password_file_stops_startup`: mode 0644, an empty file and a link each fail, name the user, and carry no content. `the_agent_password_is_read_with_no_agent_entry`: a user with `agent_account`, no agent and no file fails.
- In `mcp_server.rs`, `an_agent_without_its_own_login_stops_startup`: `ClientPolicies::new` fails for an `AccountSet` in which `reader` has the login `laptop`, and for one with no login for `reader`. It also fails for a `Client` set by hand to `agent_of` with no `agent_account`.
- In `mcp_server.rs`, `a_person_and_its_agents_get_two_pools_on_one_database`: `entry_for` with `ta(None, Some("laptop_kb"), "laptop")` and with `"laptop_agent"` gives two pools on `laptop_kb`, with the two user names in their configs. A second agent's call gets the same `Arc` as the first agent's.
- s39's `an_agent_logs_in_as_its_user` goes. s39's `an_agent_gets_its_users_database_and_login` now expects the account `laptop_agent` or `alpha_agent`. In `a_person_and_its_agent_dispatch_as_two_callers_on_one_database` the second call's account is `laptop_agent`. Every clients file text in a test with `agent_of` gains the `agent_account` line on its user.

In `codebase_lifecycle.rs`, `account_wall_workspace_over_mcp`: call `fx.make_agent` for `a` and `b`, write their password files, and add `agent_account` to the two users' entries. Its first step, in which `a-agent` makes the first workspace, stays. The four collections are there before it now, so the assertion that B's database has none becomes: B's `hades_ws_workspaces` holds no row.

- [ ] **Step 2: Run them.** `cargo test -p hades-cli --bin hades commands::mcp_`. Expected: FAIL to compile, `Login` not found.
- [ ] **Step 3: Implement,** with a `CHANGELOG.md` line under "Changed": an agent entry whose user has no `agent_account` stops startup.
- [ ] **Step 4: Run the gates.** Expected: PASS. In CI, `account-wall-mcp: PASS`.
- [ ] **Step 5: Commit.** `git commit -m "Run an agent's calls as the agent account and never as its user (g8)"`

---

### Task 6: `agent remove`, `user remove` and `user transfer`

Proof: local with the fake. CI for the `server_` test.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_agent.rs`, `user_remove.rs`, `user_transfer.rs`, `user.rs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 2's grant functions, Task 3's `set_agent_account`, Task 4's record and `agent_add`, `ClientsDoc::agents_of(user) -> Vec<&FileEntry>`, s35's `transfer` and `remove`.
- Produces, in place of s39's `agent_remove`:

```rust
pub(crate) struct AgentRemoveOutcome {
    pub user: String,
    /// The account that went with the user's last agent.
    pub account_deleted: Option<String>,
    /// As in `RemoveOutcome`: what a stopped setup left that nothing proves is ours.
    pub left_for_the_operator: Vec<String>,
}
pub(crate) async fn agent_remove<B: UserBackend>(admin: &Admin<'_, B>, name: &str) -> Result<AgentRemoveOutcome>;
// RemoveOutcome gains: pub agent_account_deleted: Option<String>
```

- `agent_remove`, for an entry with `agent_of`:
  1. When it is the user's last agent: `delete_account`, where a missing one is fine, then `remove_password`.
  2. One save that takes the entry out, and for the last agent the `agent_account` field too.
  3. `remove_agent_record(user)` when the record names this agent.
- Access goes first. A stop after step 1 leaves a file whose password is gone, so the daemon refuses to start and names the user. A second run finishes it.
- For a stopped setup, which has a record that names this agent and no entry: when the user has no other agent, the account is deleted if the record acknowledges it (`next > Account`) or the user's entry names it. Then the password file, the field and the record. An account that exists and is not acknowledged goes into `left_for_the_operator`.
- It refuses a name with neither: `'{name}' is not an agent entry`.
- `remove` of a user: before s35's first step, delete the agent account the entry names, or one that a stopped `agent add` of this user acknowledged. Then its password file goes with the user's, the agent entries go in the one save, and the agent record goes with the setup record.
- `transfer`, added to s35's order:
  - Before the old user's grant changes: `revoke_agent_grants(old.agent_account, db)`, when the old user has one and that account exists.
  - After the new user's grants: when the new user has an `agent_account`, `make_workspace_store(db)` and `set_agent_grants(account, Some(db))`.
  - At the end, `agent_grant_differences` of the new user's agent account must be empty, and of the old one with `None`.
  - "Already done" counts only when those two hold as well.
- The envelope of `user.agent.remove`: `name`, `agent_of`, `account_deleted`, `left_for_the_operator`, `restart_required: true`. `user.remove` gains `agent_account_deleted`.

- [ ] **Step 1: Write the failing tests**
  - `the_last_agent_takes_the_account_with_it`: two agents. Removing the first writes nothing to ArangoDB. Removing the second deletes `laptop_agent`, its password file and the field. The user's account, entry and password file stay, and the file loads.
  - `a_stopped_agent_remove_is_finished_by_a_second_run`: `fail_on` each call in turn, and one stop at the save, with a folder at the path of the new clients file.
  - `agent_remove_clears_a_stopped_agent_add`: stop `agent_add` at each call after `create_account`, then remove. No account, password file, record or field is left. `agent_add` then succeeds.
  - `agent_remove_leaves_an_account_it_cannot_prove_it_made`: after `lose_ack("create_account")`, `left_for_the_operator` is `["account 'laptop_agent'"]` and the account is there.
  - `removing_a_user_deletes_both_accounts`: also when a stopped `agent add` made the account and the entry does not name it yet.
  - `a_transfer_moves_the_agents_with_the_database` (Review Focus 5): `laptop` with `reader` and `laptop_kb`, `desk` with `helper` and no database. After `transfer`, the grant of `laptop_agent` on `laptop_kb` is `None` with no collection grant left, and `agent_grant_differences("desk_agent", Some("laptop_kb"))` is empty. `reader` still names `laptop`. In `calls()`, `laptop_agent` loses its grant before `desk_agent` gets one.
  - `a_stopped_transfer_with_agents_is_finished_by_a_second_run`: `fail_on` each call in turn. A repeat after success has `changed: false` and no write.
  - `a_transfer_repairs_a_missing_agent_grant`: the mark, the user's grants and the file already say `desk`, and one collection grant is missing. The run sets it and `changed` is true.
  - `server_a_transfer_shuts_the_old_agent_out`, inside `with_auth_server("agentxfr", ..)`: with the password files, the old agent's login is refused on the database, and the new one writes `hades_ws_entries` and is refused on `documents`. Then `remove` of the new user, and its agent's login is refused.
- [ ] **Step 2: Run them.** `cargo test -p hades-cli --bin hades commands::user`. Expected: FAIL to compile, `AgentRemoveOutcome` not found.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the gates.** Expected: PASS, with s35's transfer and remove tests unchanged for users with no agent.
- [ ] **Step 5: Commit.** `git commit -m "Carry the agent account through remove and transfer (g8)"`

---

### Task 7: `user list`, `user rotate` and `agent sync`

Proof: local with the fake. CI for the `server_` test.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_list.rs`, `user_rotate.rs`, `user_agent.rs`, `user.rs` (`AgentCmd::Sync`), `main.rs` (`user_parse_tests`), `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 2's grant functions, `UsersDir::agent_records`, `ClientsDoc::agents_of`, `login_works`, `read_secret_file`.
- Produces:

```rust
#[derive(Debug, clap::Args)]
pub struct AgentSyncArgs { #[command(flatten)] pub common: UserArgs }   // AgentCmd::Sync

pub(crate) struct SyncRow {
    pub user: String,
    pub agent_account: String,
    pub database: Option<String>,
    /// What went wrong for this user. The others are still done.
    pub error: Option<String>,
}
pub(crate) async fn agent_sync<B: UserBackend>(admin: &Admin<'_, B>) -> Result<Vec<SyncRow>>;
```

- `agent_sync`: for each entry with an `agent_account`, in file order. It checks that the account exists and that the database carries this user's mark, then runs `make_workspace_store`, `set_agent_grants` and `agent_grant_differences`. It makes no account and changes no file. The envelope is `user.agent.sync` with `users`. `success` is false, and the exit code is not 0, when any row has an error.
- `list`: a user's row gains `agent_account`. It is null without one, else:

```json
{"name": "laptop_agent", "database": "ro",
 "collections": {"*": "ro", "hades_ws_workspaces": "rw", "hades_ws_entries": "rw",
                 "hades_ws_proposals": "rw", "hades_ws_events": "rw"}}
```

  `collections` holds each collection with a grant of its own. With `--files-only` it holds the name alone. The top level gains `unfinished_agent_setups`: `user`, `agent`, `agent_account` and `next`.
- The row's `differs` gains, after the user's own lines and in this order: what `read_secret_file` says about the agent's password file, the lines of `agent_grant_differences`, `login refused with the password in {path}`, and `agent account '{a}' has no agent entry`. With `--files-only` only the first and the last can appear.
- `list` reads the grants from `_system` and opens only the user's own `default_db`.
- `rotate_password` on a user: a new password for the user's account and its file, then the same for `agent_account`. A second run after a stop makes both new again, and both files match. The envelope gains `accounts_rotated`, a list of names. On an agent entry it stays refused.

- [ ] **Step 1: Write the failing tests**
  - `list_shows_the_agent_account_and_its_grants`: after `agent_add`, the row's `agent_account` equals the JSON above, `differs` is empty and `ok` is true.
  - `list_names_a_changed_collection_grant`: `rw` on `notes_nodes` for the agent, and one workspace grant set to `ro`. `ok` is false, and both lines are in `differs`.
  - `list_names_an_agent_account_that_nothing_uses`, and `list_shows_an_unfinished_agent_setup`.
  - `list_opens_only_databases_an_entry_names`: with a third database that no entry names, no line of `calls()` holds its name.
  - `list_files_only_asks_nothing_about_agents`: no call, and a bad mode on the agent's password file shows.
  - `rotate_gives_both_accounts_a_new_password`: both of the fake's passwords change, differ from each other and equal the two files. After a stop at the second `set_password`, a second run leaves both files right.
  - `sync_gives_a_new_collection_to_every_user` (Review Focus 1): two users with agents. For each, `drop_collection("..", "hades_ws_events")` stands for a collection an older version did not have. After `agent_sync` both have it with `rw`, and `writes()` holds no `create_account` or `set_password`.
  - `sync_reports_one_failure_and_does_the_rest`: the first user's account is gone. Its row has an error, the second user's is repaired, and `success` is false.
  - `sync_refuses_a_database_without_the_mark`: nothing is written in it.
  - `user_parse_tests`: `user agent sync` parses with the two path flags.
  - `server_agent_sync_repairs_a_dropped_collection`, inside `with_auth_server("agentsyn", ..)`: drop `hades_ws_entries` as root. `list` is not clean. After `agent_sync` the agent's login writes a row there and `list` is clean.
- [ ] **Step 2: Run them.** `cargo test -p hades-cli --bin hades user`. Expected: FAIL to compile, `agent_sync` not found.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the gates.** Expected: PASS. In CI, `user-admin: PASS`.
- [ ] **Step 5: Commit.** `git commit -m "Show, rotate and repair the agent account (g8)"`

---

### Task 8: The command and the daemon, end to end

Proof: CI.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (one test after `account_wall_users_made_by_the_command`)

**Interfaces:**
- Consumes: the set-up of `account_wall_users_made_by_the_command`: the built binary, the stand-in shared account, the daemon start. If it sits inside that test, move it to a function both call. `PrivateMcp::connect_as`, `tool_envelope`, `call_tool_result`, `AuthServer::{client, root}`.
- The test is named `account_wall_agent_made_by_the_command`. The runner's target `account-wall-mcp` runs every test of this file that starts with `account_wall_`.

- [ ] **Step 1: Write the test,** inside `with_auth_server("agentcmd", ..)`. Set-up: `hades user add` for a user with tier `provision`, then `hades user agent add <agent> --of <user>`, then the daemon with `--mcp-require-accounts`. No file is touched by hand.

| Step | Assert |
|---|---|
| Both commands | Exit 0, `success: true`. The second names `agent_account` and `made_account: true` |
| The agent calls `workspace_create`, then `workspace_add` with a note | Success |
| The agent calls `orient`, `db_collections` and `workspace_history` | Success, on the user's database. The events name the agent, and the user it acts for |
| The person calls `kg_create` with `notes` and `kg_add_node` | Success |
| The agent calls `kg_add_node` | `ACCESS_DENIED`, from HADES |
| A bare client with `<user>_agent.password` posts to `document/notes_nodes` | ArangoDB answers 403, and the count stays 1 |
| The same client posts to `document/hades_ws_entries` | Success |
| As root, set the agent account's grant on the database to `none`. Then the agent and the person each call `workspace_list` | The agent's call fails, within 10 seconds. The person's succeeds. **If an agent's calls ever fell back to another login, the agent's call would succeed here** |
| `hades user list` | `success: false`, and `differs` names the grant |
| `hades user agent sync`, then the agent calls `workspace_list` | Success, with no restart |
| Stop the daemon. Take the `agent_account` line out of a copy of the clients file, and start a daemon with the copy | It exits with an error that names the agent and `agent_account`, and its socket is never there |
| `hades user agent remove <agent>` | Exit 0. The agent account's login is refused. The daemon starts with the file as it is now |

End with the secret check of `account_wall_over_mcp`: no password and no token in any output, log, record or clients file.

- [ ] **Step 2: Check it builds.** `cargo build -p hades-cli --tests`, then the gates. Expected: PASS, and the test prints its skip line.
- [ ] **Step 3: Run it in CI.** `python3 scripts/test_isolated_database.py --docker --accounts`. Expected: all three targets PASS, and `account-wall-mcp` lists the new test as run.
- [ ] **Step 4: Commit.** `git commit -m "Prove the agent account over MCP from the command to the daemon (g8)"`

---

### Task 9: Documents

Proof: local.

**Files:**
- Modify: `docs/mcp-deployment.md` ("Clients and credentials", "Client accounts", "What the account needs in ArangoDB", "Check the grants"), `deploy/systemd/README.md` (the users runbook), `docs/specs/workstation-specific-tests.md` (the `--accounts` targets), `CHANGELOG.md` (read the lines of Tasks 4 to 7 as one entry)

**What each says:**
- `mcp-deployment.md`: `agent_account` in the example and its five rules. An agent's calls log in as that account. No setting lets them use another login. The sentence of s39 that the tier check is the only wall goes. "What the account needs" gains the table "The grants" of this plan, with the reason for each row and the paragraph "What this wall does not cover". "Check the grants" gains the lines for `laptop_agent`: `laptop_kb` is `ro`, the four collections are `rw`, and `_system` is `none`.
- `deploy/systemd/README.md`: `agent add` and `agent remove` need the root password. What each makes and deletes. A stopped run is run again. `hades user agent sync`, and the three times it is run: after an upgrade that adds a workspace collection, after a workspace collection was dropped or loaded again, and when `list` shows an agent grant that differs. A database that was restored under a new name gives the agent account nothing until `hades user transfer` or `agent sync` has run. The agent account is not covered by a copy of the clients file alone: its password file is in the users folder, and `hades user rotate --password` makes new ones.
- `workstation-specific-tests.md`: what the three `--accounts` targets now also prove.

- [ ] **Step 1: Write them.** Example names are `laptop` and `reader`. No host name, address or home path.
- [ ] **Step 2: Check them.** `grep -n "agent_account\|agent sync" docs/mcp-deployment.md deploy/systemd/README.md`. Expected: both files name both. `grep -n "logs in as its user" docs/mcp-deployment.md`. Expected: nothing. Then the gates.
- [ ] **Step 3: Commit.** `git commit -m "Document the agent account and its grants (g8)"`

---

### Task 10: The `notes` graph is made with the store (waits on s40's Task 2)

Proof: local for the build. CI for the graph.

An agent's `propose` needs the graph `notes`, and the agent account cannot make it. Until this task, the person's first `workspace_create` makes it. If s40 is not on `main` when Tasks 1 to 9 are done, open the pull request without this task, and give the task to whichever branch merges second.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_arango.rs` (`RootArango::make_workspace_store`), `crates/hades-cli/tests/codebase_lifecycle.rs` (the set-up of `account_wall_proposals_over_mcp`), `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `workspace::ensure_store(pool: &ArangoPool) -> Result<(), HandlerError>`. It runs `ensure_collections`, then makes the authored graph `notes` if it is missing. It logs a name conflict and does not fail on it.
- Produces: nothing new. `make_workspace_store` calls `ensure_store` in place of `ensure_collections`. `AGENT_GRANTS` gains no row, so `notes_nodes` and `notes_edges` are `ro`.

- [ ] **Step 1: Write the failing test.** Extend `server_agent_add_gives_a_walled_agent`: after `agent_add`, root's `GET gharial/notes` answers, and the agent's login reads `notes_nodes` and is refused a write to it and to `notes_edges`. In `account_wall_proposals_over_mcp`, give both users agent accounts as Task 5 did for `account_wall_workspace_over_mcp`, and let the agent propose before the person has called anything.
- [ ] **Step 2: Check that it builds.** `cargo build -p hades-cli --tests`. In CI, before step 3, the first assertion fails with a 404.
- [ ] **Step 3: Change the one call.**
- [ ] **Step 4: Run the gates.** In CI all three `--accounts` targets PASS.
- [ ] **Step 5: Commit.** `git commit -m "Make the notes graph with the workspace store (g8)"`

---

## Notes for the pull request

- **Backups and exports.** This step adds no collection, so a dump and a plain export hold what they held. It adds one password file for each user with an agent, `<user>_agent.password`, one short-lived record, `<user>.agent-setup.json`, and one field in the clients file. The s33 plan backs up databases and names no users folder, so none of the three is in its backups.
- **s36's `scripts/trace_user_list.py`** runs `user list` against a fake ArangoDB. After this step `list` also asks for collection grants when a user has an agent. Check that fake if s36's tool is kept.
- **s42** makes the laptop's agent with `hades user agent add`. It needs the root password.
- **g12** adds a workspace collection the agent only reads. It adds the name to `COLLECTIONS`, one `ReadOnly` row to `AGENT_GRANTS`, and the operator runs `agent sync`.
- **g9** has `agent add` write a folder with a certificate and a key beside the token. That part goes into the step `Client`.
- `CLAUDE.md` lines that go stale, for the owner to edit:
  - Critical rule 1 says HADES connects as the `hades` user. After s35 each user has an account, and after this step each user with an agent has two.
  - "ArangoDB access" describes one login. An agent's pool is its own, and ArangoDB limits it by collection.
  - "hades-frontend depends on no other HADES crate" was stale before this step: `crates/hades-frontend/Cargo.toml` names `hades-core` on this branch. This step does not touch that crate.
- Nothing merges and nothing deploys without the owner.

## Not verified

- No build and no test was run. The code was read at `f355730` on this branch, `b9e8336` for s39 and `c169e72` for s35. The parts of both that are not built were read as plans.
- That a stream transaction honors a collection grant for an account with `ro` on the database. The manual names no rule for transactions. Task 1 proves it, and it comes first for that reason. If it fails, the design's part 9 cannot be built as written.
- The rules under "What only its source shows" were read through a page reader that quotes parts of the 3.12 branch. The manual does not state them. Task 2's contract walk pins the first two. The exact patch version the runner's image holds was not compared.
- How ArangoDB answers `GET user/{account}/database/%2A/%2A`. The manual shows the path with plain names. The contract walk pins it.
- How soon a changed grant takes effect for a login that is in use. Task 8 allows 10 seconds.
- That the deployed proxies pass a write from an account with `ro` on the database. No test here has a proxy in its path. s42 checks it.
- That no agent tier read makes a collection or writes a row through a helper. An agent's login would now be refused there. I saw that `reading::read` makes nothing. s39's Task 4 reads each handler, and Task 8 calls three reads as the agent.

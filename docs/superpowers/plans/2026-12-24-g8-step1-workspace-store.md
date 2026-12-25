# g8 Step 1: Person and Agent Credentials and the Workspace Store Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A user's database holds workspaces that the person and that user's agents write with one set of operations. Every write is recorded with the credential that made it and the user it acts for. An agent's credential can write a workspace and nothing else.

**Architecture:** A new `hades-core` module, `workspace`, holds the wire shapes and the store. The store keeps four `hades_ws_` collections in the caller's own database, and each write is one transaction that also appends a hash-chained event. Three new daemon commands carry the operations, one command for each tier: `workspace.read`, `workspace.write` and `workspace.decide`. The clients file gains `agent_of`. The transport turns each entry into a role and a grant on `ConnectionPolicy`, and the service layer stamps the caller onto a command in a field the wire skips.

**Tech Stack:** Rust 2024, axum 0.8, rmcp 3.x, serde, serde_yaml, schemars, clap 4. Python 3 for the test runner. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g8-workspace-ops-design.md` on branch `docs/g8-workspace-ops-design`, at commit `2cfb94a` or later. This plan builds its first build step: parts 1 to 5, parts 7 and 8, the documents of part 12, and the Checks that belong to them. Both of the design's own choices are decided (its "Decided" section).

**Not in this plan:** propose, revise, commit, decline, retract and the `proposals` read (build step 2). The agent's own ArangoDB account, `agent_account` and the collection grants (build step 3). The deploy (build step 4). The highlight kind of entry and palettes (g10). In this step an agent's calls log in to ArangoDB as its user's own account.

## Before the first task

This branch is `feat/g8-step1-workspace-store`, cut from `feat/s34-mcp-accounts` at `5ba05c2`. Line numbers in this plan are from that commit. The design file is not on this branch. Read it on its own branch.

Tasks 1 to 8 need nothing from s35. Task 9 needs the `hades user` command of s35 on this branch first. Take in `main` once s35 is merged there, then start Task 9.

Task 6 depends on the choice `g8s1-tool-shape`, which is at the end of this plan.

## Calls of mine

Each can be overruled before the build starts.

1. **The store is a module of `hades-core` named `workspace`.** `workspace_setup` and the collection `hades_workspace` are older and unrelated. Nothing here touches them.
2. **An entry's id is its workspace's id, a hyphen and a number,** such as `5f0c2a9e7b1d4c3a-12`. The number is the order entries were added in. Paging and "oldest first" then need no second field.
3. **A request id is remembered for one credential, for good.** The key of an event is the hash of the caller's name and the request id. So the person and an agent can both send `r1`.
4. **`delete` leaves one event.** It erases the workspace, its entries and its other events, then records who deleted it and when. The design's goal is that every operation is recorded. It also lets a repeat of the same delete return the first result.
5. **A discarded workspace takes no write but `restore` and `delete`.**
6. **`rename`, `discard` and `restore` name no revision.** The last one wins, and history keeps each.
7. **The pointer check runs before the transaction.** A row can go away a moment after any check, and g12's save checks again.
8. **Store tests run in the runner's default mode, with logins off.** They prove the store's rules. Task 7 proves the same operations over MCP with two users on the logins-on server.
9. **An agent entry loses `task_create` and `task_update`** (design call 15). They are agent tier and write the task board.
10. **`reading::record_hash` becomes `pub(crate)`,** and the store uses it. A second copy of the hash rule would be a second thing to keep in step.
11. **An agent's refused decision names the one operation and the user.** The design's example sentence lists four operations. Three of them do not exist until build step 2.
12. **A workspace command reaches a client with no account as a read only.** It can list and read the workspaces of a database it may read. It can write none.

## Global Constraints

- Authority comes from the transport, never from request bytes. The caller reaches a handler only through `ConnectionPolicy` and `apply_transport_authority`.
- The tier check is the only wall in this step. ArangoDB does not hold an agent back until build step 3. No task may weaken a gate test to make another test pass.
- `DaemonCommand::access_tier`, `DaemonCommand::write_scope` and `dispatch` match every command by name. None has a catch-all arm.
- Every workspace write is one transaction. It writes its rows and its event together, or writes nothing.
- A workspace write lands only in the caller's own database. Nothing here reads or writes `Conveyance_KG`.
- The four collection names are fixed in the `workspace` module. They are not a `CollectionProfile` and not rows of `hades_schema`. Nothing else about a workspace is compiled in.
- The clients file still refuses unknown fields. `agent_of` is the one new field and is optional.
- An entry without `agent_of` behaves as it does today in every path, except that a person's entry gains the workspace and commit tiers.
- Text an agent reads states what is held, how to get it, what it costs and what is refused. It names no next action. `directive_phrases` in `mcp_protocol_tests.rs` must find nothing in a new tool text, argument text or refusal.
- A password or a token never appears in a command line, a log line, an error, a response or the repository.
- Comments explain why, and cite g8 where the code is new.
- Tests write only to databases made for the test. Nothing here contacts a live server.
- `CHANGELOG.md` gets one entry under `[Unreleased]`, in Task 8's commit. Task 9 adds its own line.
- The build machine has no Docker and no test `arangod`. A proof marked CI is run by the pull request's job "Isolated database contracts": push the branch and read that job's log. Nobody starts an `arangod` on the backend host for this.

## Review Focus

Each line is pinned by a test in the task named.

1. A later change adds a command with no row in the command table, or with a catch-all arm. The build or the table test fails (Task 4).
2. A command that writes the graph is given the agent tier by mistake. The table test fails. An agent's credential is still refused that command, and nothing reaches the database (Task 4).
3. A request names its own caller, in the frame or as a tool argument. The frame is refused at parse. The tool argument is dropped. History names the credential that sent it (Tasks 3, 6 and 7).
4. An agent sends a decision, which in this step is `delete`. It is refused before any database call, and nothing is erased (Tasks 3 and 7).
5. A session restricts itself below its transport, or a client has no account. Neither is ever treated as the person (Task 3).
6. An `add` is sent again after a lost reply, or holds one bad pointer among 100. The workspace holds one set of entries, or none (Task 2).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/workspace/mod.rs` | New. The module's public names. |
| `crates/hades-core/src/workspace/model.rs` | New. Constants, `Caller`, the wire shapes and their checks. |
| `crates/hades-core/src/workspace/store.rs` | New. The collections, the three entry points and the event chain. |
| `crates/hades-core/src/lib.rs` | `pub mod workspace`, and the test module of Task 4. |
| `crates/hades-core/src/reading/mod.rs` | `record_hash` becomes `pub(crate)`. |
| `crates/hades-core/src/dispatch.rs` | Three commands, two tiers, `WriteScope`, `wire_name`. |
| `crates/hades-core/src/service.rs` | `WorkspaceGrant`, three policy fields, the stamp, the tier arms, two gates. |
| `crates/hades-core/src/command_table.rs` | New, tests only. One row for every command, and the wall tests. |
| `crates/hades-core/tests/workspace_store.rs` | New. The store against a disposable database. |
| `crates/hades-cli/src/commands/mcp_clients.rs` | `agent_of`, its rules, and the policy of each kind of entry. |
| `crates/hades-cli/src/commands/mcp_accounts.rs` | An agent entry resolves to its user's login. |
| `crates/hades-cli/src/commands/mcp_server.rs` | The authority of an agent entry, eleven tools, the instructions. |
| `crates/hades-cli/src/commands/mcp_protocol_tests.rs` | The tools' frames, the two callers, the catalog texts. |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | One end to end test over MCP on the logins-on server. |
| `scripts/test_isolated_database.py` | `workspace_store` joins `DATABASE_CONTRACTS`. |
| `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `deploy/systemd/README.md`, `CHANGELOG.md` | Documents. |
| `crates/hades-cli/src/commands/user_agent.rs`, `user.rs`, `user_rotate.rs`, `user_remove.rs`, `user_transfer.rs`, `user_list.rs` | Task 9 only, after s35. |

---

### Task 1: The workspace model

Proof: local.

**Files:**
- Create: `crates/hades-core/src/workspace/mod.rs`, `crates/hades-core/src/workspace/model.rs`
- Modify: `crates/hades-core/src/lib.rs:25` (declare the public module `workspace`, before `workspace_setup`)
- Test: a `tests` module in `model.rs`

**Interfaces:**
- Produces, in `model.rs`, all re-exported from `workspace`:

```rust
pub const WORKSPACES: &str = "hades_ws_workspaces";
pub const ENTRIES: &str = "hades_ws_entries";
pub const PROPOSALS: &str = "hades_ws_proposals";
pub const EVENTS: &str = "hades_ws_events";
pub const COLLECTIONS: [&str; 4] = [WORKSPACES, ENTRIES, PROPOSALS, EVENTS];

pub const ROW_FORMAT: u32 = 1;
pub const MAX_ADD: usize = 100;
pub const MAX_LIVE_ENTRIES: u64 = 5_000;
pub const MAX_NAME_BYTES: usize = 200;
pub const MAX_PURPOSE_BYTES: usize = 2_000;
pub const MAX_TEXT_BYTES: usize = 12_000;
pub const MAX_LABEL_BYTES: usize = 200;
pub const MAX_REQUEST_BYTES: usize = 256 * 1024;
pub const MAX_REPLY_BYTES: usize = 1024 * 1024;
pub const PAGE_DEFAULT: u32 = 100;
pub const PAGE_MAX: u32 = 500;
pub const LIST_MAX: usize = 100;

/// What kind of caller a transport authenticated (g8 design, part 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallerRole { Person, Agent, Operator, #[default] Shared }

/// Who made a workspace call. Built by HADES from the transport, never parsed
/// from a request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Caller {
    /// The client entry's name. `local` on the Unix socket.
    pub name: String,
    pub role: CallerRole,
    /// The entry of the user this caller acts for: its own for a person, the
    /// `agent_of` entry for an agent, `None` for the operator.
    pub user: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind { Item, Pin, Note }

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NewEntry {
    Item { target: String, #[serde(default)] excerpt: Option<String> },
    Pin { target: String, #[serde(default)] note: String },
    Note { text: String, #[serde(default)] on: Option<String> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadRequest { pub operation: ReadOp }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReadOp {
    List { #[serde(default)] discarded: bool },
    State {
        workspace: String,
        #[serde(default)] kinds: Vec<EntryKind>,
        #[serde(default)] removed: bool,
        #[serde(default)] after: Option<u64>,
        #[serde(default)] limit: Option<u32>,
    },
    History { workspace: String, #[serde(default)] after: Option<u64>, #[serde(default)] limit: Option<u32> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriteRequest {
    pub request_id: String,
    /// Free text, such as a model name. A label, never identity.
    #[serde(default)] pub label: Option<String>,
    pub operation: WriteOp,
    /// Set by the service layer from the transport. Not on the wire.
    #[serde(skip)] pub caller: Option<Caller>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum WriteOp {
    Create { name: String, #[serde(default)] purpose: String },
    Rename { workspace: String, #[serde(default)] name: Option<String>, #[serde(default)] purpose: Option<String> },
    Add { workspace: String, entries: Vec<NewEntry> },
    Change {
        workspace: String, entry: String, revision: u64,
        #[serde(default)] excerpt: Option<String>,
        #[serde(default)] note: Option<String>,
        #[serde(default)] seen: Option<bool>,
        #[serde(default)] text: Option<String>,
    },
    Remove { workspace: String, entry: String, revision: u64 },
    Discard { workspace: String },
    Restore { workspace: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecideRequest {
    pub request_id: String,
    #[serde(default)] pub label: Option<String>,
    pub operation: DecideOp,
    #[serde(skip)] pub caller: Option<Caller>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecideOp { Delete { workspace: String } }

impl ReadRequest { pub fn check(&self) -> Result<(), HandlerError>; }
impl WriteRequest { pub fn check(&self) -> Result<(), HandlerError>; }
impl DecideRequest { pub fn check(&self) -> Result<(), HandlerError>; }
impl WriteOp { pub fn name(&self) -> &'static str; }     // "create", "rename", "add", ...
impl DecideOp { pub fn name(&self) -> &'static str; }    // "delete"
/// `collection/key`, with the collection rule below applied.
pub fn split_target(target: &str) -> Result<(&str, &str), String>;
```

- A doc comment on a field of `NewEntry` or `EntryKind` becomes a schema description that agents read. Write each one in catalog voice.
- `check` tests shape only and reads no database. Every failure is `HandlerError::InvalidParameter { name, reason }`. `name` is the field, and for an entry of an `add` it is `entries[<index>].<field>`, counted from 0.

| Field | Rule | `reason` |
|---|---|---|
| `request_id` | 1 to 96 ASCII letters, digits, underscores or hyphens | `1 to 96 ASCII letters, digits, underscores or hyphens` |
| `label` | at most 200 bytes | `at most 200 bytes` |
| `workspace` | 16 lowercase hexadecimal characters | `a workspace id is 16 hexadecimal characters` |
| `entry`, and `on` of a note | the call's workspace id, a hyphen, then 1 to 10 digits | `an entry id of workspace '{workspace}' is that id, a hyphen and a number` |
| `name` | 1 to 200 bytes after trimming | `1 to 200 bytes` |
| `purpose` | at most 2,000 bytes | `at most 2000 bytes` |
| `entries` | 1 to 100 | `1 to 100 entries in one call, got {n}` |
| `target` | `collection/key`. The collection is 1 to 256 of `[A-Za-z0-9_-]`. The key is 1 to 254 bytes with no `/`, space or control character | `'{target}' is not collection/key` |
| `target` | the collection does not start with `_` or `hades_` | `collection '{collection}' holds HADES's own records and no entry points into it` |
| `excerpt`, `note`, `text` | at most 12,000 bytes. A note's `text` is not empty | `at most 12000 bytes`, `a note holds some text` |
| `rename` | `name` or `purpose` is given | name `operation`, reason `rename changes a name, a purpose or both, and this call names neither` |
| `change` | at least one of the four fields is given | name `operation`, reason `change names no field` |
| `limit` | 1 to 500 | `HandlerError::InvalidLimit { limit, max: 500 }` |
| the whole request | at most 262,144 bytes as JSON | name `request`, reason `one call holds at most 262144 bytes, got {n}` |

- [ ] **Step 1: Write the failing tests** in `model.rs`

```rust
fn write(operation: serde_json::Value) -> serde_json::Value {
    json!({"request_id": "r1", "operation": operation})
}

#[test]
fn a_request_cannot_carry_its_own_caller() {
    let mut smuggled = write(json!({"op": "create", "name": "n"}));
    smuggled["caller"] = json!({"name": "laptop", "role": "person", "user": "laptop"});
    let error = serde_json::from_value::<WriteRequest>(smuggled).unwrap_err().to_string();
    assert!(error.contains("unknown field `caller`"), "{error}");
}

#[test]
fn the_caller_never_reaches_the_wire() {
    let mut request: WriteRequest =
        serde_json::from_value(write(json!({"op": "create", "name": "n"}))).unwrap();
    request.caller = Some(Caller { name: "reader".into(), role: CallerRole::Agent, user: Some("laptop".into()) });
    let wire = serde_json::to_value(&request).unwrap();
    assert!(wire.get("caller").is_none(), "{wire}");
}

#[test]
fn a_pointer_names_a_library_row() {
    for good in ["documents/paper-1", "codebase_symbols/a:b", "home_folders/91bc", "notes_edges/1"] {
        assert!(split_target(good).is_ok(), "{good}");
    }
    for bad in ["documents", "documents/", "/k", "other_db/documents/k", "docs here/k",
                "_users/root", "hades_schema/x", "hades_ws_entries/x", "hades_reading_sources/x"] {
        assert!(split_target(bad).is_err(), "{bad}");
    }
}
```

Add these in the same style:
- `every_operation_parses_from_its_wire_shape`: one JSON value for each of the eleven operations parses, and `name()` returns `create`, `rename`, `add`, `change`, `remove`, `discard`, `restore` and `delete`. The three read tags are `list`, `state` and `history`. The kind tags are `item`, `pin` and `note`.
- `a_role_is_stored_as_plain_text`: the four roles serialize as `person`, `agent`, `operator` and `shared`.
- `a_kind_that_is_not_held_is_refused_at_parse`: an entry with `kind: highlight` fails to parse. g10 adds that kind.
- `add_takes_one_to_a_hundred_entries`: 0 and 101 fail `check` with the reason in the table. 1 and 100 pass.
- `a_bad_entry_is_named_by_its_position`: 3 entries, the third with a target of `hades_schema/x`. The error's `name` is `entries[2].target`.
- `a_request_over_256_kib_is_refused`: 30 items with 12,000-byte excerpts fail on `request`.
- `ids_follow_their_rule`: a workspace id of 15 characters, an uppercase one, and an entry id that starts with another workspace's id all fail.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-core --lib workspace::`
Expected: FAIL to compile, module `workspace` not found.

- [ ] **Step 3: Write `model.rs` and `mod.rs`.** `mod.rs` declares `model`, re-exports everything in it, and has a module comment that names g8 and says the collections are fixed here by design.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-core --lib workspace::`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/workspace crates/hades-core/src/lib.rs
git commit -m "Add the workspace wire shapes and their checks (g8)"
```

---

### Task 2: The workspace store

Proof: CI. The tests need ArangoDB.

**Files:**
- Create: `crates/hades-core/src/workspace/store.rs`, `crates/hades-core/tests/workspace_store.rs`
- Modify: `crates/hades-core/src/workspace/mod.rs`, `crates/hades-core/src/reading/mod.rs:25` (`fn record_hash` becomes `pub(crate) fn record_hash`), `scripts/test_isolated_database.py:23-24` (add `"workspace_store"` to `DATABASE_CONTRACTS`)

**Interfaces:**
- Consumes: Task 1. `db::transaction::run`, `db::crud::create_collection`, `db::index::ensure_lookup_index`, `reading::record_hash`.
- Produces, re-exported from `workspace`:

```rust
/// Make the four collections and their indexes if they are missing. It asks
/// for each collection first and creates only a missing one, so a login that
/// may not create a collection can still call it once they exist (build step 3).
pub async fn ensure_collections(pool: &ArangoPool) -> Result<(), HandlerError>;
pub async fn read(pool: &ArangoPool, request: ReadRequest) -> Result<Value, HandlerError>;
pub async fn write(pool: &ArangoPool, request: WriteRequest) -> Result<Value, HandlerError>;
pub async fn decide(pool: &ArangoPool, request: DecideRequest) -> Result<Value, HandlerError>;
/// The hash of an event row, with its own `event_hash` field left out.
pub fn event_hash(event: &Value) -> String;
```

- `ensure_collections`: for each name, `GET collection/{name}/properties` through `pool.writer()`, as `reading::ensure` does (`reading/mod.rs:72`). On a not-found answer (`ArangoError::is_not_found`) it calls `create_collection(pool, name, Some(2))`, treats error 1207 as made, and then makes a lookup index on `workspace` for `ENTRIES` and for `EVENTS`. A collection that exists with a type other than 2 is refused. `write` calls it for `create` only. No read calls it.
- `write` and `decide` refuse a request whose `caller` is `None` with `HandlerError::ServiceError("workspace command reached its handler with no caller")`. They call `check` first.
- Every write and `delete` run in one `transaction::run` over `WORKSPACES`, `ENTRIES` and `EVENTS`. `PROPOSALS` is made here and first written in build step 2.

The rows:

| Row | Fields |
|---|---|
| workspace | `_key` (16 hex, from `rand::random::<u64>()`), `format`, `name`, `purpose`, `discarded`, `created_by` (a `Caller`), `created_at`, `updated_at`, `entry_seq`, `live_entries`, `event_seq`, `last_event_hash` |
| entry | `_key` (`{workspace}-{seq}`), `format`, `workspace`, `seq`, `kind`, `added_by` (a `Caller`), `label`, `added_at`, `revision` (starts at 1), `removed`, `removed_by`, `removed_at`, `changed_by`, `changed_at`. An item holds `target` and `excerpt`. A pin holds `target`, `note` and `seen`. A note holds `text` and `on` |
| event | `_key` (`record_hash` of `[caller.name, request_id]`), `format`, `workspace`, `sequence`, `operation`, `caller`, `label`, `at`, `request` (as sent, so with no caller), `request_hash` (`record_hash` of the request and the caller), `receipt`, `previous_hash`, `event_hash` |

The rules, beyond the design's parts 4, 5 and 7:

- **A request id.** The event key is looked up first, inside the transaction. A hit with the same `request_hash` returns its `receipt` and writes nothing. A hit with another hash is `HandlerError::Conflict("request_id '{id}' was used by this credential with a different payload")`.
- **Every result** is the receipt: `workspace`, `sequence` (the workspace's `event_seq` after the call) and `changed`. `create` adds `name`. `add` adds `entries`, a list of `{id, seq, added}` in the order sent. `change` and `remove` add `entry` and `revision`. `delete` adds `entries_erased` and `events_erased`.
- **A call that changes nothing** writes no row and no event, and returns `changed: false`. That covers a `rename` to the same values, a `discard` of a discarded workspace, a `restore` of a live one, and an `add` whose every entry is already held.
- **Pointers.** Before the transaction, each `target` is looked up through `pool.reader()`, with at most one query for each distinct collection in the call. A missing collection or a missing row is `InvalidParameter` with name `entries[i].target` and reason `no row '{target}' in database '{database}'`.
- **A note on an entry.** `on` must name a live entry of the same workspace. Otherwise the reason is `no live entry '{id}' in workspace '{workspace}'`.
- **A repeat item.** An item with no excerpt, whose target a live item with no excerpt already holds, is not written. Its result is the held entry's `id` and `seq` with `added: false`. A pin and a note are always new.
- **The limit.** An `add` that would take `live_entries` past 5,000 is `Conflict("workspace '{id}' holds {n} live entries and one workspace holds at most 5000. This call adds {m}")`.
- **`change`.** A stale `revision` is `Conflict("entry '{id}' is at revision {n}, not {m}")`. A removed entry is `Conflict("entry '{id}' was removed")`. A field the kind does not hold is `InvalidParameter` with the field's name and reason `a {kind} holds no {field}`. `seen` is a pin's.
- **`remove`** sets `removed`, `removed_by` and `removed_at`, adds 1 to `revision`, and takes 1 from `live_entries`.
- **A discarded workspace** refuses every write but `restore` with `Conflict("workspace '{id}' is discarded and takes no write until it is restored")`.
- **`delete`** refuses a live workspace with `Conflict("workspace '{id}' is not discarded, and delete erases only a discarded workspace")`. It erases the workspace row, its entries and its events. It then writes one event with operation `delete`, the next sequence number and the last `previous_hash`.
- **A missing workspace** is `HandlerError::DocumentNotFound { collection: WORKSPACES, key }`. A missing entry is the same with `ENTRIES`.
- **`list`** returns `workspaces`, `partial` and `database`. Rows are newest `updated_at` first, at most 100. Each row holds `id`, `name`, `purpose`, `discarded`, `created_by`, `created_at`, `updated_at`, `live_entries` and `event_seq`. `discarded: true` lists only discarded ones.
- **`state`** returns `workspace` (the same fields), `entries` and `more`. Entries are in `seq` order, after `after`. `kinds` keeps the named kinds. Removed entries are left out unless `removed` is true. An entry is returned as stored, with `id` in place of `_key` and without `_id` and `_rev`.
- **`history`** returns `workspace`, `events` and `more`, in `sequence` order after `after`. For a deleted workspace it returns the one delete event.
- **A page** holds at most `limit` rows, and stops before the row that would take the reply past 1 MiB. `more` is the `seq` or `sequence` of the last row returned, or null at the end.
- **A read on a database without the collections** treats "collection not found" as empty: `list` returns no workspace, and `state` and `history` return `DocumentNotFound`. A read never creates a collection.

- [ ] **Step 1: Write the failing tests** in `tests/workspace_store.rs`, on the model of `tests/kg_authored.rs`. Each uses `with_temp_db("ws_store", Fixtures::Empty, ..)` and calls the three entry points with callers the test builds.

```rust
fn person() -> Caller { Caller { name: "laptop".into(), role: CallerRole::Person, user: Some("laptop".into()) } }
fn agent() -> Caller { Caller { name: "reader".into(), role: CallerRole::Agent, user: Some("laptop".into()) } }

#[tokio::test]
async fn a_workspace_is_stored_and_history_names_each_caller() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "reading list").await;
        add(&pool, agent(), "r1", &id, json!([{"kind": "item", "target": "documents/paper-1"}])).await;
        add(&pool, person(), "r2", &id, json!([{"kind": "pin", "target": "documents/paper-1", "note": "see 4"}])).await;

        let state = read_state(&pool, &id).await;
        assert_eq!(state["entries"][0]["added_by"], json!({"name": "reader", "role": "agent", "user": "laptop"}));
        assert_eq!(state["entries"][1]["added_by"], json!({"name": "laptop", "role": "person", "user": "laptop"}));
        assert_eq!(state["entries"][0]["id"], format!("{id}-1"));
        assert_eq!(state["workspace"]["live_entries"], 2);

        let events = read_history(&pool, &id).await["events"].clone();
        let events = events.as_array().unwrap();
        assert_eq!(events.len(), 3);
        for (i, event) in events.iter().enumerate() {
            assert_eq!(event["sequence"], i as u64 + 1);
            assert_eq!(event["event_hash"], workspace::event_hash(event));
            let before = if i == 0 { json!("") } else { events[i - 1]["event_hash"].clone() };
            assert_eq!(event["previous_hash"], before);
        }
        assert_eq!(events[1]["caller"]["name"], "reader");
        assert_eq!(events[1]["caller"]["user"], "laptop");
    })
    .await;
}
```

Add these in the same style. Each names what it must assert.
- `add_is_all_or_none` (Review Focus 6): 100 items where entry 57 points at `documents/none`. The error is `INVALID_PARAMS` through `service::handler_error_code` and names `entries[57].target`. `state` holds no entry and `event_seq` is unchanged. Then 100 good notes add 100.
- `a_repeat_add_returns_what_is_held` (Review Focus 6): the same item under a second request id returns the first `id` with `added: false` and `changed: false`, and `event_seq` does not move. The same target with an excerpt is a new entry. Two pins on one target are two entries.
- `a_request_id_returns_its_first_result`: the same id and payload returns equal JSON and one event. The same id with another payload is `CONFLICT` with the text above. The agent's `r1` and the person's `r1` both run.
- `change_and_remove_name_a_revision`: a stale revision is `CONFLICT`. `seen` on an item is `INVALID_PARAMS`. A removed entry leaves `state`, comes back with `removed: true` and `removed_by`, and `live_entries` drops by 1.
- `a_pointer_stays_inside_the_library`: `documents/missing` and `nocollection/x` are refused with the "no row" reason. Nothing is written by either call.
- `a_note_sits_on_a_live_entry_of_its_own_workspace`: `on` an entry of another workspace, and `on` a removed entry, are refused.
- `a_workspace_holds_at_most_5000_live_entries`: 50 calls of 100 notes pass. One more note is `CONFLICT`. After one `remove`, one note passes.
- `state_pages_and_filters`: 250 entries read in three pages of 100, 100 and 50 through `more`. `kinds: ["note"]` returns only notes, in order. 90 notes of 12,000 bytes return fewer than 90 in the first page, with `more` set.
- `discard_restore_and_delete`: a discarded workspace leaves `list` and shows under `discarded: true`. An `add` to it is `CONFLICT`. `delete` of a live workspace is `CONFLICT`. After `delete` of a discarded one, a count of its rows in `ENTRIES` is 0 and in `EVENTS` is 1. `state` is `NOT_FOUND`. `history` returns one event with operation `delete` and the caller. The same delete request again returns the first receipt.
- `reads_on_a_database_without_the_collections_are_empty`: `list` returns no workspace, `state` is `NOT_FOUND`, and `crud::list_collections` still shows none of the four names.
- `a_write_with_no_caller_writes_nothing`: `caller: None` is `SERVICE_ERROR`, and no collection was made.
- `two_writers_do_not_lose_an_entry`: `tokio::join!` of one `add` from each caller. Both pass, the two entries have `seq` 1 and 2, and `live_entries` is 2.
- `the_collections_are_asked_for_before_they_are_made`: after the first `create`, a second `ensure_collections` passes and the four collections each have type 2.

- [ ] **Step 2: Run them.** The store tests cannot run on the build machine.

Run: `cargo build -p hades-core --tests`
Expected: FAIL to compile, `workspace::write` not found.

- [ ] **Step 3: Write `store.rs`.** Follow `reading::mutate` (`reading/mod.rs:357`) for the transaction, the receipt and the chain. Build AQL with bind variables only. No value from a request is put into query text.

- [ ] **Step 4: Check it builds, then run the contract in CI**

Run: `cargo build -p hades-core --tests && cargo clippy -p hades-core --all-targets -- -D warnings`
Expected: PASS, with no warning.

CI: `python3 scripts/test_isolated_database.py --docker --contract workspace_store`, and the full default run of the job.
Expected: `workspace_store` passes in the job's `results.json`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/workspace crates/hades-core/src/reading/mod.rs \
  crates/hades-core/tests/workspace_store.rs scripts/test_isolated_database.py
git commit -m "Store workspaces, entries and a hash-chained history (g8)"
```

---

### Task 3: Three commands, two tiers and the caller stamp

Proof: local. One more store test runs in CI.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs:802` (the enum), `:1071` (`AccessTier`), `:1120` (`access_tier`), `:1269` (`dispatch`)
- Modify: `crates/hades-core/src/service.rs:60-102` (the policy), `:132-176` (three constructors), `:267` (`apply_transport_authority`), `:441-463` (the tier check)
- Test: a new `workspace_gate_tests` module in `service.rs`, and one test in `tests/workspace_store.rs`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces, in `dispatch.rs`:

```rust
#[serde(rename = "workspace.read")]   WorkspaceRead(crate::workspace::ReadRequest),
#[serde(rename = "workspace.write")]  WorkspaceWrite(crate::workspace::WriteRequest),
#[serde(rename = "workspace.decide")] WorkspaceDecide(crate::workspace::DecideRequest),

// AccessTier gains two variants. Their doc comments say what the design's part 3 says.
Workspace,   // writes that land only in the workspace collections
Commit,      // deciding: in this step, erasing a workspace
```

`workspace.read` is `AccessTier::Agent`. `workspace.write` is `Workspace`. `workspace.decide` is `Commit`. The three `dispatch` arms call `workspace::read`, `write` and `decide`.

- Produces, in `service.rs`:

```rust
/// What a connection may do to a workspace (g8). Ordered: each level holds the ones before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum WorkspaceGrant { #[default] Read, Write, Decide }

// Three new fields on ConnectionPolicy, each set only by a transport.
pub role: CallerRole,
/// The entry of the user this connection acts for (g8).
pub acts_for: Option<String>,
pub workspace: WorkspaceGrant,

impl ConnectionPolicy {
    /// The caller this connection's workspace commands are recorded as.
    /// The name is `caller`, or `local` when the transport named none.
    pub fn caller_stamp(&self) -> Caller;
}
```

| Constructor | `role` | `acts_for` | `workspace` |
|---|---|---|---|
| `local_admin()` | `Operator` | `None` | `Decide` |
| `agent_only()` | `Shared` | `None` | `Read` |
| `agent_with_provisioning(..)` | `Shared` | `None` | `Read` |

- `apply_transport_authority` sets `caller = Some(policy.caller_stamp())` on `WorkspaceWrite` and on `WorkspaceDecide`. It overwrites whatever the command held.
- The tier check gains two arms. Both follow the provisioning arm: a session below its transport's level loses the tier.

```rust
AccessTier::Workspace => policy.workspace >= WorkspaceGrant::Write && session == policy.max_tier,
AccessTier::Commit => policy.workspace == WorkspaceGrant::Decide && session == policy.max_tier,
```

- The refusals of those two arms. All are `ACCESS_DENIED`.

| Case | Text |
|---|---|
| `role` is `Agent`, the command is `Commit` tier | `workspace {op} is held for the credential that owns database '{database}'. This credential is an agent of '{user}'.` |
| `workspace` is `Read`, and the session is at its transport's level | `workspace writes are held for a credential with its own database account. This credential has none.` |
| any other case | today's text: `{session:?} session cannot invoke {tier:?}-tier command on this endpoint` |

`{op}` is `DecideOp::name()`. `{database}` is `pool.database()`. `{user}` is `policy.acts_for`.

- One more gate, after the tier check, for `WorkspaceWrite` and `WorkspaceDecide`. Under `DatabaseScope::Own`, the pool's database must be the caller's own. It does not use `permits_database`, which returns false for every policy without provisioning.

| Scope | Text |
|---|---|
| `Own(Some(own))`, and the pool names another database | `workspace writes land only in this credential's own database '{own}'. '{name}' is not it.` |
| `Own(None)` | `this credential holds no database, so no workspace write can land. '{name}' was refused.` |

- [ ] **Step 1: Write the failing tests** in `service.rs`, in a module that uses `cursor_mock` as `provisioning_target_tests` does.

```rust
fn person() -> ConnectionPolicy {
    let mut policy = ConnectionPolicy::agent_only();
    policy.caller = Some("laptop".into());
    policy.role = CallerRole::Person;
    policy.acts_for = Some("laptop".into());
    policy.workspace = WorkspaceGrant::Decide;
    policy.database_scope = DatabaseScope::Own(Some("fixture".into()));
    policy
}
fn agent() -> ConnectionPolicy {
    let mut policy = person();
    policy.caller = Some("reader".into());
    policy.role = CallerRole::Agent;
    policy.workspace = WorkspaceGrant::Write;
    policy
}
fn create() -> Value {
    json!({"command": "workspace.write",
        "params": {"request_id": "r1", "operation": {"op": "create", "name": "n"}}})
}
fn delete() -> Value {
    json!({"command": "workspace.decide", "params": {"request_id": "r2",
        "operation": {"op": "delete", "workspace": "00000000000000aa"}}})
}

#[tokio::test]
async fn an_agent_writes_a_workspace_and_decides_nothing() {
    // Review Focus 4. `refused` asserts ACCESS_DENIED and that nothing reached the database.
    assert_eq!(
        refused(agent(), delete()).await,
        "workspace delete is held for the credential that owns database 'fixture'. \
         This credential is an agent of 'laptop'."
    );
    assert_ne!(code(agent(), create()).await, "ACCESS_DENIED");
    assert_ne!(code(person(), delete()).await, "ACCESS_DENIED");
}

#[test]
fn a_request_cannot_name_its_caller() {
    // Review Focus 3.
    let mut smuggled = create();
    smuggled["params"]["caller"] = json!({"name": "laptop", "role": "person", "user": "laptop"});
    let refused = parse_request(&serde_json::to_vec(&smuggled).unwrap()).unwrap_err();
    assert_eq!(refused.error_code.as_deref(), Some("UNKNOWN_COMMAND"));
    assert!(refused.error.unwrap().contains("caller"));
}

#[test]
fn the_transport_caller_overwrites_whatever_the_command_held() {
    let mut request: workspace::WriteRequest = serde_json::from_value(create()["params"].clone()).unwrap();
    request.caller = Some(person().caller_stamp());
    let mut cmd = DaemonCommand::WorkspaceWrite(request);
    apply_transport_authority(&mut cmd, &agent());
    let DaemonCommand::WorkspaceWrite(request) = cmd else { unreachable!() };
    assert_eq!(request.caller, Some(Caller { name: "reader".into(), role: CallerRole::Agent, user: Some("laptop".into()) }));
}
```

`refused(policy, request) -> String` and `code(policy, request) -> String` are local helpers, written as `refused` is at `service.rs:1062`. Add these in the same style:
- `a_client_without_an_account_writes_no_workspace` (Review Focus 5): `agent_only()` gets the second text of the table for `create` and for `delete`.
- `a_self_restricted_session_loses_the_workspace_tiers` (Review Focus 5): `local_admin()` with `"session": "agent"` in the frame gets `Agent session cannot invoke Workspace-tier command on this endpoint`, and the same with `Commit-tier` for `delete`.
- `the_operator_on_the_socket_holds_both_tiers`: `local_admin()` is not `ACCESS_DENIED` for either, and its stamp is `{name: "local", role: operator, user: null}`.
- `a_workspace_write_lands_only_in_the_callers_own_database`: a person whose scope is `Own(Some("laptop_kb"))` on the mock's `fixture` gets the first text of the second table. `Own(None)` gets the second.
- `workspace_read_is_agent_tier`: `agent_only()` is not `ACCESS_DENIED` for `{"command": "workspace.read", "params": {"operation": {"op": "list"}}}`.
- `the_constructors_grant_what_the_table_says`: the three rows of the constructor table.

In `tests/workspace_store.rs` (CI), add `the_stamp_reaches_history_through_the_request_path`. It sends `create` and one `add` through `service::handle_request` with a person's policy and an agent's policy. The agent's frame also tries `"label": "laptop"`. History's two events name `laptop` as person and `reader` as agent, and the label is stored as a label.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-core --lib service::workspace_gate_tests`
Expected: FAIL to compile, `WorkspaceGrant` not found.

- [ ] **Step 3: Add the commands, the tiers, the policy fields, the stamp and the two gates.**

- [ ] **Step 4: Run the crate's tests**

Run: `cargo test -p hades-core --lib service:: && cargo test -p hades-core --lib dispatch:: && cargo build --workspace --tests`
Expected: PASS. Every s34 test in `provisioning_target_tests` passes unchanged.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/dispatch.rs crates/hades-core/src/service.rs crates/hades-core/tests/workspace_store.rs
git commit -m "Add the workspace commands, two tiers and the caller stamp (g8)"
```

---

### Task 4: The wall: one row for every command, and no other write for an agent

Proof: local.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (`WriteScope`, `write_scope`, `wire_name`, two lint attributes), `crates/hades-core/src/service.rs` (one gate, after the tier check), `crates/hades-core/src/lib.rs` (the module `command_table`, under `cfg(test)`)
- Create: `crates/hades-core/src/command_table.rs` (tests only)

**Interfaces:**
- Consumes: Task 3.
- Produces, in `dispatch.rs`:

```rust
/// Where a command's writes land (g8). It holds an agent's credential to the
/// workspace collections, whatever tier a command was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteScope {
    /// Changes nothing in any database.
    None,
    /// Writes only the `hades_ws_` collections.
    Workspace,
    /// Anything else: the graph, the task board, a schema, a collection, a database.
    Other,
}

impl DaemonCommand {
    pub fn write_scope(&self) -> WriteScope;
    /// The name this command has on the wire, such as `db.query`.
    pub fn wire_name(&self) -> String;
}
```

- `access_tier` and `write_scope` each carry `#[deny(clippy::wildcard_enum_match_arm, clippy::match_wildcard_for_single_variants)]`. With both lints, `cargo clippy` refuses a catch-all arm that covers one command or many.
- `write_scope` is `Workspace` for `workspace.write` and `workspace.decide`, and `Other` for these 37. Every other command is `None`.

| Group | Commands with `WriteScope::Other` |
|---|---|
| Reading desk | `reading.chat`, `reading.open`, `reading.open_or_resume`, `reading.upload`, `reading.extract`, `reading.mutate`, `reading.propose` |
| Database | `db.aql`, `db.insert`, `db.update`, `db.delete`, `db.purge`, `db.create_collection`, `db.create_index`, `db.create_database`, `db.schema.init`, `db.graph.create`, `db.graph.drop`, `db.graph.materialize` |
| Authored graph and ingest | `kg.create`, `kg.add_node`, `kg.add_edge`, `ingest.start` |
| Task board | `task.create`, `task.update`, `task.close`, `task.start`, `task.review`, `task.approve`, `task.block`, `task.unblock`, `task.handoff`, `task.dep` |
| Smells | `link_code_smell` |

That is 34 names. Three more are `Other` because they run work on the host and not because they write a database: `smell.check`, `smell.verify` and `smell.report`. An agent's credential never holds their tier in any case.

- Before filling the table, read each handler this plan calls `None` down to the calls it makes. A handler that writes is moved to `Other`, and the commit message names it. This column came from a pattern scan of `dispatch.rs`, not from tracing every call.
- The new gate in `handle_request_in_span`, after the tier check and for every command:

```rust
if policy.role == CallerRole::Agent && cmd.write_scope() == WriteScope::Other { /* refuse */ }
```

Its text, with `ACCESS_DENIED`: `an agent credential writes only the workspace collections of database '{database}'. '{command}' writes outside them.` `{command}` is `wire_name()`.

- [ ] **Step 1: Write the failing tests** in `command_table.rs`.

```rust
/// One row for every command: its wire name, the smallest params that parse,
/// its tier and where it writes.
const TABLE: &[(&str, &str, AccessTier, WriteScope)] = &[
    ("orient", "{}", AccessTier::Agent, WriteScope::None),
    ("task.create", r#"{"title":"t"}"#, AccessTier::Agent, WriteScope::Other),
    ("db.insert", r#"{"collection":"c","data":{}}"#, AccessTier::Admin, WriteScope::Other),
    ("workspace.write", r#"{"request_id":"r","operation":{"op":"discard","workspace":"00000000000000aa"}}"#,
        AccessTier::Workspace, WriteScope::Workspace),
    // ... one row for each of the 77 commands
];

/// The agent tier commands that write outside a workspace. They were there
/// before g8. A new name here needs a reason in review.
const AGENT_TIER_WRITES: &[&str] = &["task.create", "task.update", "task.close", "task.start",
    "task.review", "task.approve", "task.block", "task.unblock", "task.handoff", "task.dep",
    "link_code_smell"];

/// Every wire name the code holds, read from serde's own refusal of an unknown one.
fn every_wire_name() -> Vec<String> {
    let error = serde_json::from_value::<DaemonCommand>(json!({"command": "no.such", "params": {}}))
        .unwrap_err().to_string();
    let (_, listed) = error.split_once("expected one of ").expect("serde lists the variants");
    listed.split('`').skip(1).step_by(2).map(str::to_owned).collect()
}

#[test]
fn every_command_has_a_row() {
    // Review Focus 1.
    let names = every_wire_name();
    assert!(names.len() >= 77, "serde listed only {} commands", names.len());
    let rows: Vec<&str> = TABLE.iter().map(|row| row.0).collect();
    for name in &names {
        assert!(rows.contains(&name.as_str()), "command '{name}' has no row in TABLE");
    }
    assert_eq!(rows.len(), names.len(), "TABLE has a row for a command that is gone, or a row twice");
}

#[test]
fn each_row_is_what_the_code_says() {
    for (name, params, tier, scope) in TABLE {
        let cmd = command(name, params);
        assert_eq!(cmd.wire_name(), *name);
        assert_eq!(cmd.access_tier(), *tier, "{name}");
        assert_eq!(cmd.write_scope(), *scope, "{name}");
    }
}

#[test]
fn no_command_that_writes_outside_a_workspace_is_agent_tier() {
    // Review Focus 2.
    for (name, _, tier, scope) in TABLE {
        match scope {
            WriteScope::Other if *tier == AccessTier::Agent =>
                assert!(AGENT_TIER_WRITES.contains(name), "'{name}' writes outside a workspace at agent tier"),
            WriteScope::Workspace =>
                assert!(matches!(tier, AccessTier::Workspace | AccessTier::Commit), "{name}"),
            _ => assert!(!matches!(tier, AccessTier::Workspace | AccessTier::Commit), "{name}"),
        }
    }
    for name in AGENT_TIER_WRITES {
        assert!(TABLE.iter().any(|row| row.0 == *name && row.3 == WriteScope::Other), "{name}");
    }
}

#[tokio::test]
async fn an_agent_is_refused_every_write_outside_a_workspace() {
    // Review Focus 2. The agent policy is Task 3's, on the mock's database.
    for (name, params, _, scope) in TABLE {
        if *scope != WriteScope::Other { continue; }
        let mut mock = cursor_mock::Mock::new(Vec::new()).await;
        let resp = handle_request(&mock.pool, &HadesConfig::default(), agent(), &frame(name, params),
            Duration::from_secs(5)).await;
        assert_eq!(resp.error_code.as_deref(), Some("ACCESS_DENIED"), "{name}: {resp:?}");
        assert!(mock.events.try_recv().is_err(), "'{name}' reached the database for an agent");
    }
}
```

`command(name, params)` parses `{"command": name, "params": params}`, and `frame` is the same as bytes. `agent()` is copied from Task 3's test module. The mock is `crate::cursor_mock`, which `lib.rs:35` compiles for unit tests. Add these:
- `an_agent_reads_and_writes_its_workspace`: the agent's response is not `ACCESS_DENIED` for `db.get`, `db.count`, `task.list`, `workspace.read` and `workspace.write`. The test names these five and does not loop over the table, so no test reaches the embedder or the trainer.
- `the_refusal_names_the_command`: an agent's `task.create` returns exactly `an agent credential writes only the workspace collections of database 'fixture'. 'task.create' writes outside them.`
- `the_table_test_sees_a_planted_command`: `every_wire_name()` contains `workspace.decide` and `orient`, and no name is empty.

The tier of each row is the value `access_tier` returns at `5ba05c2`: 42 commands at agent tier, 19 admin, 7 provisioning and 6 internal, plus the three new ones.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-core --lib command_table`
Expected: FAIL to compile, `WriteScope` not found.

- [ ] **Step 3: Add `WriteScope`, `write_scope`, `wire_name`, the lint attributes and the gate.** `wire_name` reads the `command` field of the serialized command.

- [ ] **Step 4: Run the tests and the lint**

Run: `cargo test -p hades-core --lib command_table && cargo test -p hades-core --lib service:: && cargo clippy -p hades-core --all-targets -- -D warnings`
Expected: PASS. Then add a `_ => WriteScope::None` arm to `write_scope` by hand, run clippy again, see it fail, and take the arm out.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/dispatch.rs crates/hades-core/src/service.rs \
  crates/hades-core/src/command_table.rs crates/hades-core/src/lib.rs
git commit -m "Hold an agent credential to workspace writes, with a row for every command (g8)"
```

---

### Task 5: Person and agent entries in the clients file

Proof: local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs:41-64` (`Client`, `FileEntry`), `:85-221` (`load`), `:295-321` (`policy_for`), and the `Client` literals at `:193`, `:230` and `:566`
- Modify: `crates/hades-cli/src/commands/mcp_accounts.rs:40-80` (`AccountSet::load`)
- Modify: `crates/hades-cli/src/commands/mcp_server.rs:129-176` (`ClientPolicies::new`)
- Test: the `tests` modules of those three files

**Interfaces:**
- Consumes: Task 3's policy fields.
- Produces:

```rust
pub struct Client {
    // ... the four fields of today
    /// The entry of the user this client is an agent of (g8). The loader gives
    /// an agent its user's `default_db`.
    pub agent_of: Option<String>,
}
impl Client {
    /// The entry of the user this client acts for: its own name with an
    /// `arango_user`, the `agent_of` name for an agent, `None` otherwise.
    pub fn user(&self) -> Option<&str>;
}
// FileEntry gains: #[serde(default)] agent_of: Option<String>
// Test-only, beside `with_account`: the same set with `client` made an agent of `user`.
#[cfg(test)] pub(crate) fn with_agent(self, client: &str, user: &str) -> Self;
```

- The loader's rules for an entry with `agent_of`. Each error starts `MCP client '{name}' in {path}: `.

| Rule | The error goes on |
|---|---|
| It has no `arango_user` | `agent_of and arango_user cannot both be set: an entry is a user or an agent of one` |
| It has no `default_db` | `an agent entry has no default_db: its calls run in its user's database` |
| Its tier is `read` | `an agent entry has tier read: provisioning is held for its user` |
| The value is a client name. A bad value is not echoed | `agent_of is not a client name: 1 to 32 characters of a-z, 0-9, '-' and '_', starting with a letter or digit` |
| It names an entry of the file that has `arango_user`, in either file order | `agent_of '{value}' names no entry with an arango_user` |

- The last rule runs after the loop. The loader then copies the user's `default_db` onto the agent's `Client`. That copy comes after the s34 check at `:201-219`, which must keep seeing the file's own values.
- `policy_for` sets, after what it does today:

| Entry | `role` | `acts_for` | `workspace` | `database_scope` |
|---|---|---|---|---|
| has `arango_user` | `Person` | its own name | `Decide` | `Own(default_db)`, as today |
| has `agent_of` | `Agent` | the `agent_of` name | `Write` | `Own(default_db)` |
| neither | `Shared` | `None` | `Read` | unchanged |

- `AccountSet::load` gives an agent entry its user's login, as the same `Arc<Account>`, under the agent's own client name. `--mcp-require-accounts` accepts an agent entry. No password file is read for it.
- `ClientPolicies::new` builds an agent's `Authority` with its user's `default_db` and that login. A missing one stops startup with `MCP client '{name}' is an agent of '{user}', but no login was loaded for that user's account`. `reserved_databases` is filled only for an entry with neither `arango_user` nor `agent_of`.

- [ ] **Step 1: Write the failing tests.** In `mcp_clients.rs`, with the module's `write`, `load_err`, `entry`, `ALPHA`, `BETA` and `ACCOUNT`:

```rust
fn with_agent(extra: &str) -> String {
    format!("{}{}    agent_of: alpha\n{extra}", ACCOUNT.replace("{A}", ALPHA), entry("reader", "read", BETA))
}

#[test]
fn an_agent_entry_runs_in_its_users_database() {
    let (_dir, path) = write(&with_agent(""));
    let set = ClientSet::load(&path).unwrap();
    let reader = &set.clients()[1];
    assert_eq!(reader.agent_of.as_deref(), Some("alpha"));
    assert_eq!(reader.default_db.as_deref(), Some("alpha_kb"));
    assert_eq!(reader.arango_user, None);
    assert_eq!((reader.user(), set.clients()[0].user()), (Some("alpha"), Some("alpha")));
}

#[test]
fn an_agent_holds_the_workspace_tier_and_its_user_holds_both() {
    let (_dir, path) = write(&with_agent(""));
    let set = ClientSet::load(&path).unwrap();
    let endpoint = endpoint_with_provisioning();
    let person = policy_for(&endpoint, &set.clients()[0]).unwrap();
    let agent = policy_for(&endpoint, &set.clients()[1]).unwrap();
    assert_eq!((person.role, person.workspace), (CallerRole::Person, WorkspaceGrant::Decide));
    assert_eq!((agent.role, agent.workspace), (CallerRole::Agent, WorkspaceGrant::Write));
    assert_eq!(agent.acts_for.as_deref(), Some("alpha"));
    assert_eq!(agent.caller.as_deref(), Some("reader"));
    assert!(!agent.allow_provisioning);
    assert_eq!(agent.database_scope, DatabaseScope::Own(Some("alpha_kb".into())));
}
```

Add these:
- `each_agent_rule_stops_the_load`: one body for each row of the rule table. Each error names `'reader'` and holds the text of its row. A pasted secret as the `agent_of` value does not appear in the error.
- `an_agent_may_come_before_its_user_in_the_file`.
- `an_agent_cannot_be_the_agent_of_an_agent`, and `an_entry_cannot_be_its_own_agent`.
- `a_user_may_have_two_agents`: both load, and both get the user's database.
- `a_client_with_no_account_reads_only`: its policy has role `Shared` and grant `Read`.

In `mcp_accounts.rs`:
- `an_agent_logs_in_as_its_user`: with one password file, `for_client("reader")` and `for_client("alpha")` are the same login, and `load(.., true)` passes.

In `mcp_server.rs`:
- `an_agent_gets_its_users_database_and_login`: `ClientPolicies::new` then `authorize` with the agent's token returns `default_db: Some("alpha_kb")`, the account user `alpha`, and no `reserved_databases`.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_clients`
Expected: FAIL to compile, no field `agent_of`.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_clients && cargo test -p hades-cli --bin hades commands::mcp_accounts && cargo test -p hades-cli --bin hades commands::mcp_server`
Expected: PASS, with every s11, s30 and s34 test unchanged.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_clients.rs crates/hades-cli/src/commands/mcp_accounts.rs \
  crates/hades-cli/src/commands/mcp_server.rs
git commit -m "Let a clients file entry be an agent of a user (g8)"
```

---

### Task 6: MCP tools in catalog voice (depends on g8s1-tool-shape)

Proof: local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (argument types near `:837`, eleven tools in the `#[tool_router]` block from `:1394`, the instructions at `:1951`)
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs:386` (the text count), `:439` (the refusal list), and new tests beside `two_client_router` at `:1336`

**Interfaces:**
- Consumes: Tasks 1, 3 and 5.
- Produces eleven tools. Each takes `db` with `db_field_doc!()`. Each write and `workspace_delete` also takes `request_id` and `label`. Every other argument has the name its operation's field has in Task 1.

| Tool | Command and operation | Its text |
|---|---|---|
| `workspace_list` | `workspace.read`, `list` | `The workspaces of a database: id, name, purpose, who created each, its live entry count and its last change, newest change first. At most 100, and partial is true when more exist. A workspace is scratch space, and nothing in one is in the graph. discarded lists the discarded ones in place of the live ones. A database with no workspace returns none.` |
| `workspace_state` | `workspace.read`, `state` | `One workspace and its entries, oldest first. An entry is an item (a pointer to a row, with an optional excerpt), a pin (a pointer with a note and a seen flag) or a note (text on the workspace or on another entry). Each entry names who added it: the credential, its role and the user it acts for. At most limit entries a call (default 100, most 500), and a reply ends early at 1 MiB. more is the after value of the next page. kinds keeps only the named kinds. Removed entries are left out unless removed is true. Refused: an id that is not a workspace of this database.` |
| `workspace_history` | `workspace.read`, `history` | `The events of one workspace, oldest first: each write with the credential that made it, its role, the user it acts for, the time, the request and its result. Each event carries the hash of the one before it. At most limit events a call (default 100, most 500), and a reply ends early at 1 MiB. more is the after value of the next page. A deleted workspace returns one event, the delete.` |
| `workspace_create` | `workspace.write`, `create` | `Makes a workspace with a name and a purpose and returns its id. It is scratch space in the caller's own database, and nothing in it is in the graph. Held for a credential with its own database account, and for an agent of one. Names are not unique. A request_id is remembered for the credential that sent it: the same id with the same arguments returns the first result, and the same id with other arguments is refused with CONFLICT.` |
| `workspace_rename` | `workspace.write`, `rename` | `Changes a workspace's name, its purpose, or both. Refused: a discarded workspace, and a call that names neither.` |
| `workspace_add` | `workspace.write`, `add` | `Adds 1 to 100 entries to a workspace in one call, all or none. An item points at a row as collection/key and may carry an excerpt. A pin points at a row and carries a note for the other party. A note carries text, on the workspace or on another entry's id. A pointer names an existing row of this database, in any collection whose name does not start with _ or hades_. An item with no excerpt that the workspace already holds is not added again: its id comes back with added false. Returns each entry's id in the order sent. Refused: a pointer to a row that is not there, named by the entry's position, more than 100 entries, a call over 256 KiB, and a workspace that would pass 5000 live entries.` |
| `workspace_change` | `workspace.write`, `change` | `Changes one entry: an item's excerpt, a pin's note or seen flag, or a note's text. revision is the entry's revision as workspace_state reports it, and a stale one is refused with CONFLICT. Refused: a field the entry's kind does not hold, and a removed entry.` |
| `workspace_remove` | `workspace.write`, `remove` | `Marks one entry removed. It stays in history, and workspace_state leaves it out unless removed is true. Nothing is erased. revision is the entry's revision, and a stale one is refused with CONFLICT.` |
| `workspace_discard` | `workspace.write`, `discard` | `Hides a workspace from workspace_list. Its entries and history stay, and workspace_restore brings it back. A discarded workspace takes no other write.` |
| `workspace_restore` | `workspace.write`, `restore` | `Brings a discarded workspace back into workspace_list.` |
| `workspace_delete` | `workspace.decide`, `delete` | `Erases a discarded workspace with its entries and its history, and leaves one event that records who deleted it and when. Held for the credential that owns the database, so an agent's credential is refused. Refused: a workspace that is not discarded.` |

- The argument texts: `request_id` is `1 to 96 letters, digits, underscores or hyphens. Remembered for the sending credential.` `label` is `Free text such as a model name. Stored as a label on the entry and the event, never as identity.` `workspace` is `A workspace id, as workspace_list and workspace_create return it.` `entries` uses the schema of `NewEntry`.
- The instructions at `:1951` gain one paragraph, before `Limits:`:

```text
Workspaces: a workspace is scratch space in a database, kept in the hades_ws_ collections. workspace_list, workspace_state and workspace_history read it. workspace_create, workspace_rename, workspace_add, workspace_change, workspace_remove, workspace_discard and workspace_restore write it, for a credential with its own database account and for an agent of one. workspace_delete is held for the credential that owns the database. Each write is recorded with the credential that made it and the user it acts for. An agent's credential writes workspaces only: task_create, task_update and every provisioning tool are refused to it.
```

- The same instructions say `this endpoint runs at the agent access tier`. Leave that sentence as it is.

- [ ] **Step 1: Write the failing tests** in `mcp_protocol_tests.rs`.

```rust
/// `laptop` is a person, `reader` is its agent, `guest` has no account.
fn workspace_router(fake: Arc<FakeDispatcher>) -> Router {
    let set = ClientSet::from_entries(vec![
        ("laptop".into(), ClientTier::Read, "laptop-token".into()),
        ("reader".into(), ClientTier::Read, "reader-token".into()),
        ("guest".into(), ClientTier::Read, "guest-token".into()),
    ])
    .with_account("laptop", "laptop")
    .with_default_db("laptop", "laptop_kb")
    .with_agent("reader", "laptop");
    let accounts = AccountSet::from_entries(&[("laptop", "laptop", "pw"), ("reader", "laptop", "pw")]);
    // ... build_router_with, as two_client_router does
}

#[tokio::test]
async fn a_person_and_its_agent_dispatch_as_two_callers_on_one_database() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone());
    call_tool_as(&router, "Bearer laptop-token", 1, "workspace_list", json!({})).await;
    call_tool_as(&router, "Bearer reader-token", 2, "workspace_list", json!({})).await;
    let calls = fake.calls();
    for call in &calls {
        assert_eq!(call.0.client_default.as_deref(), Some("laptop_kb"));
        assert_eq!(call.0.account.as_ref().unwrap().user, "laptop");
        assert_eq!(call.1.acts_for.as_deref(), Some("laptop"));
    }
    assert_eq!((calls[0].1.role, calls[0].1.workspace), (CallerRole::Person, WorkspaceGrant::Decide));
    assert_eq!((calls[1].1.role, calls[1].1.workspace), (CallerRole::Agent, WorkspaceGrant::Write));
    assert_eq!(calls[1].1.caller.as_deref(), Some("reader"));
}

#[tokio::test]
async fn no_tool_argument_can_name_the_caller() {
    // Review Focus 3.
    let fake = ok_fake();
    let router = workspace_router(fake.clone());
    call_tool_as(&router, "Bearer reader-token", 3, "workspace_create", json!({
        "request_id": "r1", "name": "n",
        "caller": {"name": "laptop", "role": "person", "user": "laptop"},
    })).await;
    let frame = &fake.calls()[0].2;
    assert_eq!(frame["command"], "workspace.write");
    assert!(!frame.to_string().contains("caller"), "{frame}");
}
```

Add these:
- `each_workspace_tool_builds_its_command`: one call for each of the eleven tools. The recorded frame holds the command and the `op` of the table, and its params parse as that command's request type.
- `a_guest_reads_with_the_shared_grant`: the guest's `workspace_list` is dispatched with role `Shared` and grant `Read`.
- In `every_agent_facing_text_reads_as_a_catalog_not_directions`, the count check becomes `texts.len() > 37`.
- In `the_new_refusals_read_as_a_catalog`, add every refusal text of Tasks 2, 3 and 4, with example values filled in.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_protocol_tests`
Expected: FAIL, tool `workspace_list` not found.

- [ ] **Step 3: Add the argument types, the eleven tools and the paragraph.** Each tool builds its typed command and calls `self.run`, as `task_create` does at `:1881`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::mcp_ && cargo clippy --workspace --all-targets -- -D warnings`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/mcp_server.rs crates/hades-cli/src/commands/mcp_protocol_tests.rs
git commit -m "Serve the workspace operations over MCP in catalog voice (g8)"
```

---

### Task 7: Two users and their agents, end to end

Proof: CI. The test needs the logins-on server.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (one test after `account_wall_over_mcp` at `:812`)

**Interfaces:**
- Consumes: Tasks 1 to 6, `with_temp_accounts` and `AccountFixture` from `hades_core::test_support`, and this file's `PrivateDaemon`, `mcp_endpoint_file`, `PrivateMcp::connect_as` and `tool_envelope`.
- The test is named `account_wall_workspace_over_mcp`. The runner's `--accounts` mode already runs every test of this file whose name starts `account_wall_`, so the runner does not change.

- [ ] **Step 1: Write the test.** Set the daemon up as `account_wall_over_mcp` does: a clients file with token hashes, a users folder of mode 0750 with password files of mode 0640, `--mcp-require-accounts` and `--mcp-users-dir`. The clients are `a` and `b` (each with `arango_user` and `default_db` from the fixture) and `a-agent` and `b-agent` (each with `agent_of`). Seed `documents/paper-1` in A's database with `fx.client(&fx.a, &fx.a.database)`.

The steps and what each asserts:

| Step | Assert |
|---|---|
| `a-agent` calls `workspace_create` | Success. The four `hades_ws_` collections now exist in A's database and not in B's |
| `a` adds an item on `documents/paper-1`, and `a-agent` adds a pin on it | Both succeed |
| `a` calls `workspace_history` | Three events. Their callers are `{a-agent, agent, a}`, `{a, person, a}` and `{a-agent, agent, a}` |
| `a-agent` calls `workspace_add` with a `caller` argument that names `a` | Success, and the new event's caller is still `a-agent` (Review Focus 3) |
| `b` and `b-agent` call `workspace_list` | No workspace |
| `b-agent` calls `workspace_state` with A's workspace id | `NOT_FOUND` |
| `b-agent` calls `workspace_list` with `db` set to A's database | Refused, with `is not held for this client` |
| `a-agent` calls `workspace_discard`, then `workspace_delete` | Discard succeeds. Delete is `ACCESS_DENIED` with the Task 3 text. `workspace_state` still returns the entries (Review Focus 4) |
| `a-agent` calls `task_create` | `ACCESS_DENIED` with the Task 4 text. A's database has no `persephone_tasks` collection |
| `a` calls `workspace_delete` | Success. `workspace_history` returns one event, a delete by `{a, person, a}` |

End with the secret check that `account_wall_over_mcp` ends with: no password and no token is in the daemon's log or in any tool result.

- [ ] **Step 2: Check it builds**

Run: `cargo build -p hades-cli --tests && cargo clippy -p hades-cli --all-targets -- -D warnings`
Expected: PASS. Without `ARANGO_AUTH_SOCKET` the test skips with a line on stderr, as the model test does.

- [ ] **Step 3: Run it in CI**

CI: `python3 scripts/test_isolated_database.py --docker --accounts`, in the step "Account wall contracts with logins on".
Expected: `account-wall-mcp` passes and lists `account_wall_workspace_over_mcp` as run.

- [ ] **Step 4: Commit**

```bash
git add crates/hades-cli/tests/codebase_lifecycle.rs
git commit -m "Prove workspaces over MCP with two users and their agents (g8)"
```

---

### Task 8: Documents

Proof: local.

**Files:**
- Modify: `docs/daemon-protocol.md:88-140` (sessions and tiers), and a new section "Commands: Workspace" after "Commands: Authored knowledge graphs" at `:679`
- Modify: `docs/model-operation-vocabulary.md:38-59` (the coverage table), `:76-80` (the tier table)
- Modify: `docs/mcp-deployment.md:14-30` (the tool table), `:151-222` ("Clients and credentials"), `:224` ("Client accounts: one database for each client"), `:654` (the sentence on task writes)
- Modify: `deploy/systemd/README.md:208` (one paragraph), `CHANGELOG.md`

**What each says:**
- `daemon-protocol.md`: six tiers. The tier table gains `Workspace` and `Commit` with the design's part 3 table of who holds what. The new section gives each operation's params and result from Tasks 1 and 2, every refusal text, and the rule that a request cannot name its caller. It says that an agent's credential is refused every command that writes outside the workspace collections.
- `model-operation-vocabulary.md`: four coverage rows. `hades_ws_workspaces` has the route `workspace_list`, `hades_ws_entries` has `workspace_state`, and `hades_ws_events` has `workspace_history`. All three are ROUTE. `hades_ws_proposals` is PARTIAL, by `db_get` only, until build step 2. The tier table gains two rows and no count is guessed: take each count from Task 4's table.
- `mcp-deployment.md`: the tool table gains the eleven tools. "Clients and credentials" gains `agent_of` in the example, the five loader rules, and what each kind of entry holds. "Client accounts" says that until build step 3 an agent's calls log in as its user's account, so the tier check is the only wall between an agent and the graph. The sentence at `:654` says that an agent entry is refused the two task tools.
- `deploy/systemd/README.md`: one paragraph beside the link to "Client accounts" at `:208`. An agent entry is added by hand in this step, with a token made as the document already shows. Task 9 replaces this with the command.
- `CHANGELOG.md`: one entry under `[Unreleased]`, "Added".
- The tier of `db.collections` and `db.graph.list` is `Agent` in the code and `Internal` in `daemon-protocol.md`. That drift is older than this plan. Leave it, and name it in the pull request.
- `CLAUDE.md` names four tiers and one kind of client. The owner edits that file. Name the lines that go stale in the pull request.

- [ ] **Step 1: Write the documents.** Use `laptop` and `reader` as example names. No host name, address or home path.

- [ ] **Step 2: Check them**

Run: `grep -n "workspace_delete\|agent_of" docs/mcp-deployment.md docs/daemon-protocol.md | head` and `cargo test -p hades-cli --bin hades commands::mcp_protocol_tests`
Expected: both documents name both, and the tests pass.

- [ ] **Step 3: Commit**

```bash
git add docs/daemon-protocol.md docs/model-operation-vocabulary.md docs/mcp-deployment.md \
  deploy/systemd/README.md CHANGELOG.md
git commit -m "Document workspaces, the two new tiers and agent entries (g8)"
```

---

### Task 9: `hades user agent add` and `agent remove` (depends on s35)

Proof: local, with s35's fakes. No ArangoDB call is made by either command in this step.

This task is written against the s35 plan (`docs/superpowers/plans/2026-12-24-s35-hades-user-command.md` on branch `feat/s35-user-admin`). s35 was not built when this plan was written. Check each name below against the merged code before Step 1, and keep the behavior where a name differs.

**Files:**
- Create: `crates/hades-cli/src/commands/user_agent.rs`
- Modify: `crates/hades-cli/src/commands/user.rs` (`UserCmd::Agent`, its arm in `run`), `commands/mod.rs`, `main.rs` (`user_parse_tests`)
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs` (`FileEntry.agent_of` gets `skip_serializing_if`, `ClientsDoc::agents_of`)
- Modify: s35's `user_rotate.rs`, `user_remove.rs`, `user_transfer.rs` and `user_list.rs`, for the four rule changes below
- Modify: `deploy/systemd/README.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes, from s35: `ClientsDoc` (`load`, `entry`, `add`, `remove`, `save`), `FileEntry`, `UsersDir`, `write_token_file`, `random_secret`, `sha256_hex`, `UserArgs`, `UserCmd`, `rotate_token`, `remove`, `Fx`.
- Produces:

```rust
#[derive(Debug, clap::Subcommand)]
pub enum AgentCmd { Add(AgentAddArgs), Remove(AgentRemoveArgs) }   // UserCmd::Agent(AgentCmd), with #[command(subcommand)]

#[derive(Debug, clap::Args)]
pub struct AgentAddArgs {
    pub name: String,
    /// The user this agent acts for.
    #[arg(long)] pub of: String,
    #[arg(long)] pub token_file: PathBuf,
    #[command(flatten)] pub common: UserArgs,
}
#[derive(Debug, clap::Args)]
pub struct AgentRemoveArgs { pub name: String, #[command(flatten)] pub common: UserArgs }

pub(crate) fn agent_add(users: &UsersDir, clients_file: &Path, name: &str, user: &str, token_file: &Path) -> Result<()>;
pub(crate) fn agent_remove(users: &UsersDir, clients_file: &Path, name: &str) -> Result<String>;   // the user it was an agent of

impl ClientsDoc { pub fn agents_of(&self, user: &str) -> Vec<&FileEntry>; }
```

- `run` asks for no root password and makes no ArangoDB connection for `agent add` and `agent remove`, as it does for `rotate` with only `--token-file`.
- `agent_add` writes a clients file entry and a token file, and nothing else. The entry is `{name, tier: read, token_sha256, agent_of: user}`. The order is `random_secret`, `write_token_file`, `ClientsDoc::add`, `save`. When the save fails, it removes the token file it wrote and returns the save's error.
- Its refusals. Each ends `Nothing was changed.`

| State | The message contains |
|---|---|
| `name` is in the clients file | `'{name}' is already in {clients file}` |
| `user` has no entry, or its entry has no `arango_user` | `'{user}' is not a user in {clients file}` |
| the token file exists | `token file {path} exists` |

- The envelope of `user.agent.add`: `name`, `agent_of`, `token_file`, `clients_file` and `restart_required: true`. It prints `Restart the daemon to load client '{name}'.` on stderr. The envelope of `user.agent.remove`: `name`, `agent_of` and `restart_required: true`.
- `agent_remove` refuses a name with no entry, and an entry with no `agent_of`: `'{name}' is not an agent entry`.
- Four s35 rules change:

| s35 function | Change |
|---|---|
| `rotate_token` | It accepts an entry with `agent_of` as well as one with `arango_user`. An entry with neither is still refused by name |
| `rotate_password`, `transfer` | An agent entry is refused: `'{name}' is an agent of '{user}', and this command acts on a user`. After a `transfer` of a database, every agent entry still names the user it named before |
| `remove` (of a user) | It removes every entry whose `agent_of` is that user, in the same `save`. Without this the rewritten file fails `ClientSet::load`. `RemoveOutcome` gains `agents_removed: Vec<String>`. `remove` of an agent's name is refused and names `hades user agent remove` |
| `list` | A user's row gains `agents`, the names of its agent entries. An agent entry is not listed under `other_clients` |

- [ ] **Step 1: Write the failing tests.** In `main.rs`, `user_agent_add_parses` checks `hades user agent add reader --of laptop --token-file /t` with the `PATHS` of `user_parse_tests`. In `user_agent.rs`, with `Fx`:

```rust
#[tokio::test]
async fn agent_add_writes_an_entry_and_a_token_and_asks_arangodb_nothing() {
    let fx = Fx::new();
    fx.add("laptop", "laptop_kb").await.unwrap();
    let writes_before = fx.arango.writes().len();
    let token = fx.token_dir().join("reader.token");
    agent_add(&fx.admin().users, &fx.clients_file(), "reader", "laptop", &token).unwrap();

    let set = ClientSet::load(&fx.clients_file()).unwrap();
    let reader = set.clients().iter().find(|c| c.name == "reader").unwrap();
    assert_eq!(reader.agent_of.as_deref(), Some("laptop"));
    assert_eq!(reader.default_db.as_deref(), Some("laptop_kb"));
    assert_eq!(reader.arango_user, None);
    let presented = std::fs::read_to_string(&token).unwrap();
    assert_eq!(set.authenticate(presented.trim_end()).unwrap().name, "reader");
    assert_eq!(std::fs::metadata(&token).unwrap().permissions().mode() & 0o7777, 0o600);
    assert_eq!(fx.arango.writes().len(), writes_before);
    // No password file was made for the agent.
    assert!(!fx.admin().users.password_path("reader").exists());
}
```

Add these:
- `each_agent_add_refusal_changes_nothing`: one case for each row of the refusal table. The clients file bytes are equal before and after, and no token file is left.
- `a_failed_save_leaves_no_token_file`: a clients file made read-only fails the save, and the token file is gone.
- `an_agents_token_can_be_rotated`: `rotate_token` on `reader` passes, and the old token no longer authenticates.
- `removing_a_user_removes_its_agents`: after `remove` of `laptop`, the file loads and holds neither name, and the outcome lists `reader`.
- `agent_remove_removes_one_entry`: the user's entry and a second agent stay.
- `a_transfer_leaves_agent_entries_with_their_user`: after a `transfer` from `laptop`, `reader` still names `agent_of: laptop`, and the clients file loads only if `laptop` still has an entry with `arango_user`.
- `list_shows_a_users_agents`.

- [ ] **Step 2: Run them**

Run: `cargo test -p hades-cli --bin hades commands::user_agent`
Expected: FAIL to compile, `agent_add` not found.

- [ ] **Step 3: Implement,** and replace the hand-made agent entry in `deploy/systemd/README.md` and `docs/mcp-deployment.md` with the two commands. Add one line to `CHANGELOG.md`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-cli --bin hades commands::user && cargo test -p hades-cli --bin hades commands::mcp_clients && cargo clippy --workspace --all-targets -- -D warnings`
Expected: PASS, with every s35 test unchanged except the ones this task's four rule changes name.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands crates/hades-cli/src/main.rs deploy/systemd/README.md \
  docs/mcp-deployment.md CHANGELOG.md
git commit -m "Add hades user agent add and remove, for the entry and the token (g8)"
```

---

## After the last task

- Run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins` on the build machine.
- Push the branch and read both steps of the CI job "Isolated database contracts".
- The pull request names the `CLAUDE.md` lines that go stale, the tier drift in `daemon-protocol.md`, and any handler that Task 4 moved to `WriteScope::Other`.
- Nothing merges and nothing deploys without the owner.

## Not verified

- No build and no test was run in this repository. Every file, type and function named in Tasks 1 to 8 was read at `5ba05c2`.
- Three things were tried in a scratch crate outside the repository. serde names every variant when it refuses an unknown command, through `from_value` as well. A `#[serde(skip)]` field on a `deny_unknown_fields` struct is refused as an unknown field. The two clippy lints refuse a catch-all arm. The scratch crate used serde 1.0.230 and clippy 0.1.95. The repository pins serde 1.0.228 and toolchain 1.98.1.
- Task 4's `WriteScope` column came from a pattern scan of the handlers in `dispatch.rs`. A handler that writes through a helper in another module can be missed. Task 4 has a step for this.
- Task 4's `TABLE` needs the smallest params that parse for each of 74 existing commands. This plan gives four of them.
- How ArangoDB answers a lookup in a collection that does not exist, and whether the lookup index call needs more than Task 2 gives it. `a_pointer_stays_inside_the_library` settles the first in CI.
- That 50 transactions of 100 rows each fit the CI job's time. If not, the 5,000 test shrinks by a constant that the test overrides.
- s35 is not built. Task 9's names come from its plan and can differ in the merged code.
- The g9 design adds a certificate to each kind of entry and has `agent add` write a folder of files. Task 9 writes a token file only. Whichever of the two lands second adds the other's part.
- The design's build step 3 changes what Task 7 sets up: each user then needs an agent account, and an agent's `workspace_create` can no longer make the collections.

## Decisions for the owner

The design leaves the shape of the MCP tools to this plan. `docs/mcp-deployment.md` says every tool definition sits in each client's context, so the surface has to earn its size. Flat tools are easier for an agent to complete, and the one nested tool HADES has today, `reading_propose`, needed a worked example in its text.

```decision g8s1-tool-shape
question: How many MCP tools carry the workspace operations?
options:
- one-per-operation: Eleven tools in this step, such as workspace_add, each with flat arguments and its own text. The catalog grows from 26 tools to 37 now and to 43 with build step 2. Each operation a later goal adds is one more tool.
- one-per-command: Three tools, workspace_read, workspace_write and workspace_decide, each with a nested operation argument. The catalog grows by 3 and stays there. Each text has to cover many operations, and an agent fills in a nested shape.
recommend: one-per-operation
about: s22
```

Task 6 depends on this choice. Tasks 1 to 5 do not. Tasks 7 and 8 use the tool names Task 6 ends with.

With `one-per-operation`, Task 6 stands as written. With `one-per-command`, Task 6 builds three tools. Each takes `db` and the request type of its command, with the schema of `ReadOp`, `WriteOp` or `DecideOp` published as `ReadingAgentAction` is today. The three texts carry what the eleven carry. Every test in Task 6 stays, with the tool names changed.

The block is filed under `s22`, the g8 design step. The hub has no step for this build yet.

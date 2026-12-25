# g12 Step 1: Save a Workspace as a Node Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A save of a workspace is a proposal that only the person commits. Its commit writes one node for the workspace and one edge to each thing it holds. A second save rewrites the same node.

**Architecture:** A save is a third draft kind, `workspace`, on the propose and commit path of g8 step 2. The caller names the event it read. HADES fills the rest of the draft from the workspace, under the transaction's lock. The commit runs in one stream transaction over the workspace collections, `saved_workspaces` and `saved_holds_edges`. The collections, the edge definition and the graph `workspace_graph` are data in `config/schemas/home.yaml`. The rows an edge may end at are read from that graph at run time and not listed in Rust.

**Tech Stack:** Rust 2024, serde, schemars, rmcp 3.x, ArangoDB 3.12 stream transactions, YAML schema files. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g12-saved-workspaces-design.md` on branch `docs/g12-saved-workspaces-design`, at `f4dca4f`. This plan builds its first build step (hub step s59): parts 1 to 3, the `saved` fields, the needs marked s59, and the first row of "Asks of s41". It rests on the approved g8 and g13 designs on `main`.

**Not in this plan:** the embed text, the vector row, `embed_text`, `vector_state` and the `workspaces` list in search (s60). The placement pass (s61). The Save control on the page and the file drop (s62). Highlights (s53). This step makes the collection `saved_workspace_embeddings`, sets its grant and writes no row in it.

## Before the first task

This branch was cut from g8 step 2 at `ed13f4b`. Merge only `origin/` heads, after a `git fetch`.

| Merge | Before | It must hold |
|---|---|---|
| nothing | Tasks 1 and 2 | They need only what is on this branch |
| `origin/feat/g8-step2-proposals` | Task 3 | Its Task 3. At `092e07a` it does |
| `origin/feat/g13-step1-home-map`, or `main` once it holds s47 | Task 4 | Its Task 1, `config/schemas/home.yaml` |
| `origin/feat/g8-step2-proposals` again | Task 6 | Its Task 4, commit |
| the same | Task 7 | Its Task 5, retract and the staged delete |
| `origin/feat/g8-step3-agent-account` | Task 8 | Its Tasks 1, 2 and 7. Tasks 1 and 2 are at `cfa419b` |
| `origin/feat/g8-step2-proposals` again | Tasks 9 and 10 | Its Tasks 6 to 9 |

Where a step is on `main` by then, merge `main`. The s40 and s41 branches both hold s39 and both change `workspace/model.rs`. Keep both sides.

## Assumes from the step before

Check each row against the merged code before the task that uses it. Keep the behavior where a name differs.

**From s39** (`2026-12-24-g8-step1-workspace-store.md`), on this branch:

| What this plan uses | Its task |
|---|---|
| `Caller`, `CallerRole`, `COLLECTIONS`, `WORKSPACES`, `ENTRIES`, `PROPOSALS`, `EVENTS`, `MAX_LIVE_ENTRIES` (5,000), `MAX_NAME_BYTES`, `MAX_PURPOSE_BYTES`, `invalid`, `check_entry_id` in `workspace/model.rs` | 1 |
| `Workspace`, `Call`, `Tx`, `finish`, `writable`, `ENTRY_BATCH` (40), `READ_REPLY_BYTES` (4 MiB) in `workspace/store.rs` | 2 |
| `handle_request`, `ConnectionPolicy`, `WorkspaceGrant`, the tier refusal in `service.rs:416` | 3 |

**From s40** (`2026-12-24-g8-step2-proposals.md`):

| What this plan uses | Its task | Built at `092e07a` |
|---|---|---|
| `Draft`, `NodeDraft`, `EdgeDraft`, `Draft::{kind, evidence, check, ends}` | 1 | yes, and on this branch |
| `kg_node_row(key, data, stamp)`, `kg_edge_row(key, from, to, data, stamp)` in `dispatch.rs` | 2 | yes, and on this branch |
| `Draft::{graph, prepare}`, `Proposal`, `ProposalStatus`, `Prepared { writes, reads }`, `Tx::{propose, revise, proposal, aql, insert, replace, row}`, `bounded(pool)`, `copy_entry(id, row)`, `proposals::{list, put_heads}`, `read_page` | 3 | yes |
| `DecideOp::Commit`, `Draft::prepare_commit`, `graph_rows`, `Tx::after_graph_change(ids)`, the order of a commit | 4 | no |
| `DecideOp::Retract`, `Draft::prepare_retract`, the staged delete, the delete's refusal of a committed proposal | 5 | no |
| `workspace.decide` with `WriteScope::Other` | 6 | no |
| The six proposal tools, `flat_draft(kind, fields)`, the 43 tools | 7 | no |
| `account_wall_proposals_over_mcp` and its set-up | 8 | no |
| The proposal sections of three documents | 9 | no |

**From s41** (`2026-12-24-g8-step3-agent-account.md`):

| What this plan uses | Its task | Built at `cfa419b` |
|---|---|---|
| `AGENT_GRANTS`, `AgentAccess`, `AccountFixture::make_agent`, the helpers `forbidden`, `accepted`, `count`, `pool` of `tests/account_wall.rs` | 1 | yes |
| `set_agent_grants`, `agent_grant_differences`, `collection_grants`, `set_collection_grant`, `FakeArango::with_collection` | 2 | yes |
| `hades user agent sync`, the grants that `hades user list` shows | 7 | no |

**From s47** (`2026-12-24-g13-step1-home-map.md`): `config/schemas/home.yaml` with `home_files` and `home_folders`, and the `home_yaml_*` tests in `schema_apply.rs`. Its Task 1, built. Its Task 10 makes `hades user add` apply that file to a new user's database. It is not built, and only the documents here name it.

**What s40 built or plans that this step has to change.** It cannot be used as written for a save:

1. `Draft::graph()` returns `&str` for every kind. A save names no authored graph, so it becomes `Option<&str>` (Task 1, or Task 3 if the function arrives with the merge).
2. `graph_rows` returns every row at once, and the commit then refuses a key that exists. A save rewrites rows and can hold 16 MiB. It takes its own arm (Task 6).
3. A committed proposal stays committed until it is retracted, and a delete is refused while one exists. Only the last save can be retracted. So an older save would block a delete for good. A new status, `replaced`, closes that (Task 6).
4. Its test `a_kind_that_is_not_held_is_refused_at_parse` names `workspace`. That name comes out of the test (Task 1).

## What a save writes

One transaction. It declares `hades_ws_workspaces`, `hades_ws_entries`, `hades_ws_proposals`, `hades_ws_events`, `saved_workspaces` and `saved_holds_edges` as exclusive. It declares as read the graph's end collections and the chunk and figure collections, those that exist. ArangoDB's limits on it are those of `db/transaction.rs:80-93`: 32 MiB of changes, 5 seconds to get the locks, 60 seconds in all.

| Order | What | Refuses or writes |
|---|---|---|
| 1 | The event under this request id | A repeat returns the first receipt |
| 2 | The proposal, the workspace | s40's checks: committed already, status, revision, discarded |
| 3 | The mark of the last save | Refuses a draft older than it |
| 4 | Each listed entry's kind, revision, removed flag, target and host | Refuses when one changed. Leaves out one that was removed |
| 5 | The target rows and the parents of passages and figures | Leaves out a target that is gone |
| 6 | The node row and the edge rows that exist under the keys to write | Refuses when one has another stamp |
| 7 | `saved_workspaces` | Writes the node under the workspace's id, by replace |
| 8 | `saved_holds_edges` | Writes one edge for each linked entry, by replace, at most 40 a statement |
| 9 | `saved_holds_edges` | Removes this node's edges whose stamp is not this proposal's |
| 10 | `hades_ws_proposals` | The proposal of the save before becomes `replaced`. This one becomes `committed` |
| 11 | `after_graph_change` | Whatever a later goal puts there |
| 12 | `hades_ws_workspaces`, then `hades_ws_events` | The workspace row with its `saved` mark, then the event, last |

Steps 1 to 6 only read. **A commit that breaks anywhere leaves nothing**: the transaction aborts, the node and the edges are those of the save before, and the proposal is still pending.

**How a second save finds the first node:** by its key. The node's `_key` is the workspace's id. An edge's `_key` is the entry's id, which is the workspace's id, a hyphen and the entry's number.

**A repeat.** The same request id returns the same receipt. A new request id for the same revision returns the same `created_ids` with `changed: false`, as s40 does. Neither writes a row.

### Which wall stands behind each write

| Write | Refused by the HADES tier check | Refused by ArangoDB for the agent account |
|---|---|---|
| `saved_workspaces`, `saved_holds_edges` | yes, `workspace.decide` is commit tier | yes, `ro` by name (Task 8) |
| `saved_workspace_embeddings` | yes. Nothing writes it in this step | yes, `ro` by name (Task 8) |
| The proposal's new status, the `saved` mark, the event of a commit | yes | **no.** That account holds `rw` on the `hades_ws_` collections, and it must |
| The proposal row and event of a propose or revise | no, either party may | no |

So a program that holds the agent's password and goes around HADES could forge a mark or a pending draft. It cannot put a node or an edge in the graph. The commit reads the mark only to find the save before. It checks the stamp on the graph rows themselves.

### The bounds

| Constant, in `workspace/save.rs` | Value | What it holds |
|---|---|---|
| `MAX_LIVE_ENTRIES` (s39) | 5,000 | Entries one save lists, and so edges one commit writes. It removes at most 5,000 more |
| `MAX_SAVE_BYTES` | 16 MiB | Each listed entry row as JSON plus `SAVE_EDGE_BYTES`, summed |
| `SAVE_EDGE_BYTES` | 2,048 | The most an edge holds beside its entry rows: the ends, the hash, the stamp |
| `MAX_SAVE_NOTES_BYTES` | 65,536 | The notes on the workspace, as JSON. Also the notes on any one entry |
| `MAX_HELD_BYTES` | 163,840 | The whole filled draft, as JSON |
| `MAX_NOT_LINKED` | 100 | Entries named one by one in `not_linked`. `not_linked_count` counts them all |

- Largest proposal row: under 200 KiB. This keeps s40's batch of 4 rows in one 4 MiB reply, and its delete batch of 100 proposals in one transaction. To stay there, the draft stores an entry as `[number, revision]` and not as its full id.
- Largest node row: under 192 KiB. Largest edge row: under 128 KiB.
- The transaction: 16 MiB of new rows. At 1 KiB of overhead for each of 5,000 new and 5,000 old edges, that is about 26 of 32 MiB. The 1 KiB is a guess, and Task 6 has a test at the limit.
- Every bound is checked at propose and revise, before a row is written. A commit writes only entries that have not changed since, so it stays inside them.
- Entry rows are read at most 40 at a time, so a reply stays under 4 MiB. The heads of 5,000 entries are about 3.2 MiB at the longest keys.

### What the draft pins

| Case | At commit |
|---|---|
| A listed entry was removed | Left out, and named in `not_linked` |
| A listed entry was changed | Refused. `revise` records the save again |
| An entry was added | Not written. `changed_since_save` is true |
| The workspace was renamed, or its purpose changed | The node gets the draft's words. `changed_since_save` is true |
| A note on the workspace was changed or removed | The node gets the draft's text. `changed_since_save` is true |
| A target is gone | Left out, and named in `not_linked` |
| Two saves are pending | Either can be committed first. After the newer one, the older is refused and stays pending until it is revised or declined |
| Two pending saves with nothing changed between them | Both commit. The second replaces the first |

## Calls of mine

Each can be overruled before the build starts.

1. **A save names `sequence` and nothing else.** HADES fills in the name, the purpose, the notes and the entries. Otherwise an agent would send up to 5,000 ids, and could send a name or an author that the workspace does not hold. `sequence` is the `event_seq` of the state the caller read. A workspace that changed after it is refused. So the draft still holds what the proposer saw, as the design says.
2. **A save takes the whole workspace.** There is no list of entries to pick from. To leave one out, remove it.
3. **An entry that changed after the draft stops the commit.** The design says only what happens to one that is gone. s40 refuses changed evidence for the same reason: the person would commit words nobody reviewed.
4. **An older save cannot be committed over a newer one.** It would bring back an earlier state without a word.
5. **A save that a later one rewrote gets the status `replaced`.** It is the fifth status.
6. **A change that matters is a rename, or an add, change or remove of an item or a note.** Pins, proposals and discards do not turn `changed_since_save` true, because no save holds them.
7. **The mark on the workspace row holds no entry ids and no text hash.** The design's need 6 names both. The ids are in the committed proposal. On the row they would add 100 KiB to each line of `workspace_list`. The hash belongs to s60.
8. **`created_ids` of a save holds the node alone.** 5,000 edge ids would not fit in an event. The receipt counts the edges.
9. **An edge keeps the entry's own fields in one object, `item`.** A highlight carries its own `content_hash` (g10, 5.3), and the edge has one too, taken at the save.
10. **A passage of a code file links to its code file.** The design names documents only.
11. **A note on a pin or on another note is not saved.** It is named in `not_linked`. The design speaks of notes on the workspace and on an entry that gets an edge.
12. **A workspace that holds its own node gets no edge for it.**
13. **A read of proposals shows the first 100 entry ids of a save, with `entry_count`.** All of them would cost an agent tens of thousands of tokens. `workspace_state` pages through the entries.
14. **The three `ro` grants are a second list, set only where the collection exists.** ArangoDB refuses a grant on a collection that is not there. In `AGENT_GRANTS` they would make `hades user agent add` fail on a database made before this step.
15. **An empty workspace can be saved.** It has a name and a purpose, and the node has no edge.
16. **The numbers in "The bounds"** other than 5,000. 64 KiB of notes is about the text one embedder window takes.

## Global Constraints

- Only the person's entry and the Unix socket commit or retract a save. An agent's call is refused by the tier check before any read or write.
- The proposer and the committer come from `Call.caller`, never from a request. A request that sends `held` is refused.
- No kind of node or edge is defined in Rust. Rust holds the three collection names and the graph's name. What an edge may end at comes from the graph.
- A commit writes no row that ingest owns, and no edge between two members.
- No call embeds anything in this step.
- Every string from a caller reaches ArangoDB as a bind variable. Collection names are bound as `@@name`. No request path is formatted by hand.
- Text an agent reads states what is held, how to get it, what it costs and what is refused. `directive_phrases` in `mcp_protocol_tests.rs` finds nothing in it.
- Comments explain why, and cite g12 where the code is new.
- Tests write only to databases made for the test. A proof marked CI runs in the pull request's job "Isolated database contracts". Nobody starts an `arangod` on the build machine.
- Every cargo command runs with `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. The gates before each commit are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`.
- Each commit message ends with the attribution lines of the session that makes it.

## Review Focus

1. The reply to a Save is lost and the person sends it again, or two clients commit at once. One node and one set of edges exist (Task 6).
2. A workspace is saved many times and then deleted. No old save blocks the delete once the last is retracted (Task 7).
3. An agent changes an excerpt between the person's reading and the commit. Nothing is written (Task 6).
4. The database was made before this step. Propose names the missing layer and the file that declares it. No ArangoDB error reaches the caller (Task 5).
5. A workspace at 5,000 entries, near the byte limit, is saved, and then saved again with 5,000 other entries. Both fit (Task 6).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/workspace/save.rs` | New. The bounds, the filled draft, the plan of a save, its rows, its commit and its retract |
| `crates/hades-core/src/workspace/draft.rs` | The variant `Workspace` |
| `crates/hades-core/src/workspace/model.rs`, `mod.rs` | The names of the layer, `AGENT_READ_GRANTS`, the status `Replaced`, exports |
| `crates/hades-core/src/workspace/store.rs` | `content_seq` and `saved` on the workspace row, the layout carried into `Tx` |
| `crates/hades-core/src/workspace/proposals.rs`, `decide.rs` | One arm each for the new kind, and how a read shows it |
| `config/schemas/home.yaml`, `crates/hades-core/src/schema_apply.rs` (tests) | The layer |
| `crates/hades-core/tests/saved_workspaces.rs` | New. The contracts of this step on a disposable database |
| `scripts/test_isolated_database.py` | `saved_workspaces` joins `DATABASE_CONTRACTS` |
| `crates/hades-core/src/test_support.rs`, `tests/account_wall.rs` | The three grants, and ArangoDB's own refusal |
| `crates/hades-cli/src/commands/user_arango.rs` | The three grants set and checked |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `tests/codebase_lifecycle.rs` | Tool texts, one argument, one end to end test |
| `docs/codebase-graph-ontology.md`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `docs/mcp-deployment.md`, `deploy/systemd/README.md`, `CHANGELOG.md` | Documents |

Lists of known collections. This step adds `saved_workspaces`, `saved_holds_edges` and `saved_workspace_embeddings`, and declares `notes_nodes` in the schema file:

| List | Do they join it |
|---|---|
| `config/schemas/home.yaml` | Yes, Task 4 |
| `relation_order` in that file | No. The edges are not trained |
| `workspace::COLLECTIONS` | No. They are graph and not workspace store, and the first `create` does not make them |
| The agent account's grants | Yes, `ro` in the new list `AGENT_READ_GRANTS`, Task 8 |
| `CollectionProfile` (`db/collections.rs`) | No. s60 adds two fields |
| The vector index rule of s32 (`db/vector_index.rs:132-152`, its branch) | No. It takes its sources from the profiles. `saved_workspace_embeddings` holds no row before s60 |
| `is_data_owned` (`workspace_setup/database.rs:170`) | No. It covers a managed workspace, and that setup refuses the `home_` collections of the same file already |
| `db.purge` (`dispatch.rs:2772`) | No. An edge to a purged document stays, as the design says. The next save names it |
| `codebase retire` (`codebase_retire.rs:240`) | Nothing to add. It looks at every edge collection. It reports a saved edge that ends at the file or its symbols, and removes it only with `--yes`. The node's `member_count` is then too high until the next save |
| Graph loading and training export | No. Both follow `relation_order` |
| Backup and plain export (s33) | Nothing to do. They take every collection |
| `MOVING` in `scripts/install/managed_workspace.py`, `scripts/verify_workspace_backup.py` | No. They name the reading desk's collections |
| The coverage table in `docs/model-operation-vocabulary.md` | Yes, three rows, Task 10 |

---

### Task 1: The draft of a save

Proof: local. Needs only this branch.

**Files:**
- Modify: `crates/hades-core/src/workspace/draft.rs` (`Draft` at `:28`, its methods at `:101-154`, the test `a_kind_that_is_not_held_is_refused_at_parse`), `mod.rs`

**Interfaces:**
- Consumes: `Draft`, `model::{invalid, Caller}`.
- Produces, re-exported from `workspace`:

```rust
// Draft gains
Workspace(WorkspaceDraft),                 // kind "workspace"

/// A save. The caller names `sequence`, and HADES fills in the rest (g12).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceDraft {
    /// Sent: the workspace's event_seq as the caller read it. Stored: the
    /// event of the last change that a save would hold.
    pub sequence: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<Held>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Held {
    pub name: String,
    pub purpose: String,
    /// The notes on the workspace itself, oldest first.
    pub notes: Vec<HeldNote>,
    /// Every other live entry but the pins, in order of number.
    pub entries: Vec<HeldEntry>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeldNote { pub entry: String, pub text: String, pub added_by: Caller, pub added_at: String }
/// An entry's number and its revision. The id is the workspace's id, a hyphen
/// and the number. Stored as a pair: 5,000 full ids would not fit the row (g12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldEntry(pub u64, pub u64);
```

- `kind()` is `workspace`. `evidence()` and `ends()` are empty. `check` refuses a draft with `held`: `InvalidParameter`, name `draft.held`, reason `HADES fills this in from the workspace, and no request carries it`. If `Draft::graph()` is there, it returns `Option<&str>`, `None` for a save.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn a_save_names_a_sequence_and_nothing_else() {
    assert_eq!(check(json!({"kind": "workspace", "sequence": 14})), Ok(()));
    let missing = check(json!({"kind": "workspace"})).unwrap_err();
    assert!(missing.contains("missing field `sequence`"), "{missing}");
    for field in ["name", "purpose", "notes", "entries", "graph", "evidence", "_key", "proposed_by"] {
        let error = check(json!({"kind": "workspace", "sequence": 1, field: "x"})).unwrap_err();
        assert!(error.contains(&format!("unknown field `{field}`")), "{error}");
    }
}

#[test]
fn a_request_cannot_fill_in_a_save() {
    let held = json!({"name": "n", "purpose": "", "notes": [], "entries": [[1, 1]]});
    refused(json!({"kind": "workspace", "sequence": 1, "held": held}), "draft.held",
        "HADES fills this in from the workspace, and no request carries it");
}
```

  Add `a_filled_save_reads_back_as_it_was_stored`: a `Draft` with `held` equals itself after `to_value` and `from_value`, and an entry is stored as `[12, 1]`. Take `workspace` out of `a_kind_that_is_not_held_is_refused_at_parse` and keep `field`.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib workspace::draft`. Expected: FAIL, unknown variant `workspace`.
- [ ] **Step 3: Implement.** Every other `match` on `Draft` that the compiler names gets an arm. In a place that a later task fills, the arm returns `invalid("draft.kind", "a save is not recorded by this build")`.
- [ ] **Step 4: Run the gates.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add the draft of a saved workspace (g12)"`

---

### Task 2: Which entry becomes which edge

Proof: local. Needs only this branch and Task 1. Pure functions, no database.

**Files:**
- Create: `crates/hades-core/src/workspace/save.rs`
- Modify: `crates/hades-core/src/workspace/mod.rs`, `model.rs` (the four names)

**Interfaces:**
- Consumes: Task 1's types. `kg_node_row(key, data, stamp)` and `kg_edge_row(key, from, to, data, stamp)`. `CollectionProfile::all()` with `metadata`, `chunks`, `foreign_key` and `figures`.
- Produces, in `model.rs`, public:

```rust
/// The graph layer of a saved workspace. `config/schemas/home.yaml` declares
/// it, and no code makes it (g12).
pub const SAVED_NODES: &str = "saved_workspaces";
pub const SAVED_EDGES: &str = "saved_holds_edges";
pub const SAVED_VECTORS: &str = "saved_workspace_embeddings";
pub const SAVED_GRAPH: &str = "workspace_graph";
```

- Produces, in `save.rs`, `pub(super)`, beside the constants of "The bounds":

```rust
/// What an edge may end at, read from the graph, and the collections whose rows
/// stand for their file.
#[derive(Debug, Clone, Default)]
pub struct SaveLayout { pub ends: BTreeSet<String>, pub parents: Vec<Parent> }
#[derive(Debug, Clone)]
pub struct Parent {
    pub collection: String,          // "chunks", "codebase_chunks", "figures"
    pub foreign_key: String,         // "parent_key", "file_key"
    pub metadata: String,            // "documents", "codebase_files"
    pub names: &'static str,         // the edge's field: "passage" or "figure"
}
/// `existing` are the database's collections. One that is missing is left out.
pub fn save_layout(ends: BTreeSet<String>, existing: &BTreeSet<String>) -> SaveLayout;

/// What the commit reads of a listed entry before it writes.
pub struct EntryHead { pub id: String, pub kind: String, pub revision: u64, pub removed: bool,
                       pub on: Option<String>, pub target: Option<String> }
pub struct Host { pub entry: String, pub target: String, pub notes: Vec<String> }
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NotLinked { pub entry: String, pub target: Option<String>, pub reason: String }
pub struct SavePlan { pub hosts: Vec<Host>, pub not_linked: Vec<NotLinked> }
/// Compare the draft with the entries as they are, and pair notes with hosts.
pub fn plan_save(proposal: &str, revision: u64, workspace: &str, held: &Held, heads: Vec<EntryHead>)
    -> Result<SavePlan, HandlerError>;

/// A target or parent row that exists, by `collection/key`.
pub struct TargetRow { pub parent: Option<String>, pub content_hash: Option<String> }
pub struct Link { pub host: Host, pub to: String, pub via: Option<(&'static str, String)>,
                  pub content_hash: Option<String> }
/// Move each host whose end is not there from `plan` to `not_linked`.
pub fn link(layout: &SaveLayout, workspace: &str, plan: SavePlan, rows: &BTreeMap<String, TargetRow>)
    -> (Vec<Link>, Vec<NotLinked>);

pub fn node_row(workspace: &str, held: &Held, members: u64, not_linked: &[NotLinked],
                first_saved_at: &str, saved_at: &str, stamp: Value) -> Result<Value, HandlerError>;
/// `copy` is the entry's row without its bookkeeping. `notes` are its notes, oldest first.
pub fn edge_row(workspace: &str, link: &Link, copy: Value, notes: &[HeldNote], stamp: Value)
    -> Result<Value, HandlerError>;
```

The rules:

- A pin is never listed. An entry of any other kind with a `target` is a host, so a later kind such as `highlight` works with no change here.
- A note with `on` belongs to its host's edge. It is not linked when `on` is not a host, or when that host is not linked.
- A direct end is a target whose collection is in `ends`. A target in a `Parent` collection ends at `{metadata}/{row's foreign key}`, and `via` is `(names, target)`.
- `content_hash` is set only for an end in a profile's `metadata` collection.
- `not_linked` is in order of entry number. `node_row` writes the first 100 and `not_linked_count`.
- The node row: `_key` the workspace's id, `name`, `purpose`, `notes`, `member_count`, `not_linked`, `not_linked_count`, `first_saved_at`, `saved_at`, `_hades`.
- The edge row: `_key` the entry's id, `_from`, `_to`, `entry`, `kind`, `added_by`, `added_at`, `item` (every other field of `copy`), `notes`, and `content_hash`, `passage` or `figure` when there is one, and `_hades`.

The reasons in `not_linked`, exact:

| Case | `reason` |
|---|---|
| Removed since the draft | `the entry was removed after revision {revision} was recorded` |
| The row is gone, or a passage's or figure's file is | `this database no longer holds the row` |
| No end of the graph | `collection '{collection}' is not an end of graph 'workspace_graph'` |
| The workspace's own node | `the row is the node of this workspace` |
| A note on a pin or a note | `a save holds notes on the workspace and on its items, and this note is on neither` |
| A note whose host is not linked | `the entry this note is on is not linked` |

`plan_save` refuses an entry whose revision moved. `Conflict`: `proposal '{proposal}' lists entry '{entry}', which changed after revision {revision} was recorded`. Removal is judged first, because it moves the revision too. A listed entry with no head counts as removed.

- [ ] **Step 1: Write the failing tests** in `save.rs`. `layout()` has the seven ends of the design and all three parents.

```rust
#[test]
fn a_passage_and_a_figure_end_at_their_file() {
    let rows = targets(json!({
        "chunks/c1": {"parent": "paper"}, "documents/paper": {"content_hash": "h1"},
        "codebase_chunks/k1": {"parent": "main_rs"}, "codebase_files/main_rs": {"content_hash": "h2"},
        "figures/f1": {"parent": "paper"},
    }));
    let plan = plan_of(&["chunks/c1", "codebase_chunks/k1", "figures/f1"]);
    let (links, left) = link(&layout(), WS, plan, &rows);
    let got: Vec<_> = links.iter().map(|l| (l.to.as_str(), l.via.clone(), l.content_hash.as_deref())).collect();
    assert_eq!(got, [
        ("documents/paper", Some(("passage", "chunks/c1".into())), Some("h1")),
        ("codebase_files/main_rs", Some(("passage", "codebase_chunks/k1".into())), Some("h2")),
        ("documents/paper", Some(("figure", "figures/f1".into())), Some("h1")),
    ]);
    assert!(left.is_empty());
}
```

  Add these:
  - `every_end_of_the_graph_is_linked_directly`: one item in each of the seven collections, and `via` is `None`. A `home_files` end has no `content_hash`, also when its row holds one.
  - `the_ends_come_from_the_graph`: with `documents` taken out of `ends`, a document is not linked, with the third reason. Fails if Rust ever holds its own list.
  - `each_entry_that_is_left_out_has_its_reason`: one case for each row of the table, compared as whole values and in order of number.
  - `a_changed_entry_stops_the_save_and_a_removed_one_does_not`.
  - `a_kind_added_later_is_carried_whole`: a head of kind `highlight` on `documents/paper`. Its edge holds `start`, `end`, `exact`, `label` and its own `content_hash` under `item`, and the document's hash at the top.
  - `the_rows_of_a_save`: `node_row` and one `edge_row` with two notes equal exact JSON values.
  - `two_entries_on_one_row_make_two_edges`.
  - `an_edge_is_never_larger_than_its_measure` (the bound): an item with a target of 511 bytes, an excerpt of 12,000 bytes, notes of 64 KiB, and a stamp with three callers of 32-byte names. The edge row is at most the JSON of its entry rows plus 2,048 bytes, and under 128 KiB.
  - `the_largest_node_stays_small`: name, purpose and notes at their limits and 150 entries not linked. 100 are listed, `not_linked_count` is 150, and the row is under 192 KiB.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib workspace::save`. Expected: FAIL to compile, `plan_save` not found.
- [ ] **Step 3: Implement.** Until Tasks 5 and 6 use the module, it carries `#![cfg_attr(not(test), expect(dead_code))]`, which fails the build once it is stale.
- [ ] **Step 4: Run the gates.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "Plan the node and the edges of a saved workspace (g12)"`

---

### Task 3: The `saved` mark and what counts as a change (waits on the s40 merge at `092e07a`)

Proof: local for the row. CI for the store.

**Files:**
- Modify: `crates/hades-core/src/workspace/store.rs` (`Workspace`, `view`, `Tx::{workspace, rename, add, change, remove}`)
- Test: `store.rs`, `crates/hades-core/tests/workspace_store.rs`

**Interfaces:**
- Produces, in `store.rs`, `pub(super)`:

```rust
// Workspace gains
/// The event of the last change that a save would hold. `None` on a row made
/// before g12, and `Tx::workspace` then takes the last event of any kind.
#[serde(default)] pub content_seq: Option<u64>,
#[serde(default)] pub saved: Option<Saved>,

/// What the last save of a workspace left on its row (g12).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Saved {
    pub node: String,                // "saved_workspaces/{id}"
    pub proposal: String,
    pub sequence: u64,               // the draft's sequence
    pub member_count: u64,
    pub first_saved_at: String, pub saved_at: String,
    pub saved_by: Caller,
}
impl Workspace {
    pub fn content_seq(&self) -> u64;
    /// Mark the call as a change that a save would hold. Called before `finish`.
    pub fn touch(&mut self);         // content_seq = Some(event_seq + 1)
}
```

- `touch` is called by `rename`, by an `add` that stores at least one entry that is not a pin, and by a `change` or a `remove` of an entry that is not a pin. Not by `create`, `discard`, `restore`, `propose`, `revise` or a decision. `create` sets `content_seq` to `Some(1)`.
- `view` gains `saved` and `changed_since_save`. `saved` is null, or `node`, `proposal`, `member_count`, `first_saved_at`, `saved_at` and `saved_by`. `changed_since_save` is null when `saved` is, else `content_seq() > saved.sequence`. So `list` and `state` show both.

- [ ] **Step 1: Write the failing tests.** In `store.rs`:
  - `an_older_workspace_row_still_reads`: a row without the two fields reads, and its view has both as null.
  - `changed_since_save_follows_the_draft_and_not_the_commit`: `saved.sequence` 4 with `content_seq` 4 gives false, also with `event_seq` 9. With `content_seq` 6 it gives true.

  In `workspace_store.rs` (CI), `only_what_a_save_holds_moves_the_content`: plant a mark on the row with `crud::update_document`, at the current event. Adding a pin, marking it seen, a discard and a restore leave `changed_since_save` false. Then each of a rename, an added item, a changed excerpt and a removed note turns it true, each on its own workspace.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib workspace::store`. Expected: FAIL to compile, no field `content_seq`.
- [ ] **Step 3: Implement.** Whole-view assertions in `store.rs` and `workspace_store.rs` gain the two fields. Name each one that changed in the commit message.
- [ ] **Step 4: Run the gates,** and `cargo build -p hades-core --tests`. CI: `workspace_store` and `workspace_proposals` pass.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Keep a saved mark and the last change on a workspace (g12)"`

---

### Task 4: The layer in the schema file (waits on s47)

Proof: local for the file. CI for the graph.

**Files:**
- Modify: `config/schemas/home.yaml`, `crates/hades-core/src/schema_apply.rs` (tests), `scripts/test_isolated_database.py` (add `"saved_workspaces"` after `"workspace_proposals"`), `CHANGELOG.md`
- Create: `crates/hades-core/tests/saved_workspaces.rs`

**Interfaces:**
- Consumes: `schema_apply::{parse, validate, apply, ApplyOptions}`, `HOME_YAML`, Task 2's four names.
- Produces, in `tests/saved_workspaces.rs`: `with_saved(tag, f)`, which runs `f(pool)` on a temporary database with `home.yaml` applied. Every later database test here uses it.

The YAML, under the sections that exist. It is the design's, with one collection more:

```yaml
collections:
  # An authored note is an end of a saved workspace. The workspace store makes
  # the graph `notes` around this collection when it finds it empty (g12).
  - name: notes_nodes
    type: document
  # Saved workspaces (g12 step 1). Only a commit of a save writes them.
  - name: saved_workspaces
    type: document
  - name: saved_workspace_embeddings
    type: document
  - name: saved_holds_edges
    type: edge

edge_definitions:
  - name: saved_holds_edges
    from_collections: [saved_workspaces]
    to_collections: [documents, codebase_files, codebase_symbols, home_files, home_folders, notes_nodes, saved_workspaces]
    description: "A saved workspace holds an item."

named_graphs:
  - name: workspace_graph
    edges: [saved_holds_edges]
    description: "Saved workspaces and what each one holds."
```

- **`notes_nodes` is not in the design's YAML and has to be here.** `schema_apply::validate` refuses an edge definition that names a collection the file does not declare. `kg_create` accepts a `notes_nodes` that exists, is a document collection and is empty (`dispatch.rs`, `kg_create`). So the first workspace still gets its `notes` graph.
- `relation_order` does not change, and its two commented lines stay the last lines of the file. A test of s47 reads them there.
- The file's header gains one line under "Who writes which collection": `a saved workspace   saved_workspaces, saved_holds_edges, saved_workspace_embeddings`.
- A database made before this step gets the layer from `hades --db <database> schema apply config/schemas/home.yaml --force`. Existing collections and graphs are skipped, and only `hades_schema` rows are written. ArangoDB cannot add an edge definition to a graph that exists, and none is added: `workspace_graph` is a new graph.

- [ ] **Step 1: Write the failing tests.** In `schema_apply.rs`, `home_yaml_holds_the_saved_workspace_layer`: the four names of Task 2 are declared with their types. `saved_holds_edges` runs from `saved_workspaces` alone. `workspace_graph` holds that one definition. `relation_order` does not hold it. In `saved_workspaces.rs` (CI):
  - `the_layer_applies_to_a_new_database`: `db.graph.list` holds `workspace_graph` with one definition from `saved_workspaces` to the seven ends.
  - `the_layer_applies_on_top_of_an_older_database`: apply `home.yaml` with the layer taken out of the parsed file. Create a workspace, which makes `notes`, and a row in `notes_nodes`, `documents` and `home_files`. Apply the whole file with `force`. The rows are unchanged, `_rev` included, and `workspace_graph` is there.
  - `the_first_workspace_still_makes_the_notes_graph`: after `with_saved`, one `create` makes the graph `notes`.
- [ ] **Step 2: Run.** `cargo test -p hades-core --lib schema_apply::tests::home_yaml`. Expected: FAIL, no collection `saved_workspaces`.
- [ ] **Step 3: Write the YAML.**
- [ ] **Step 4: Run the gates,** and `cargo build -p hades-core --tests`. The s47 tests `home_yaml_*` pass unchanged. CI: `saved_workspaces` and `home_map` pass.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Declare saved workspaces in the home schema (g12)"`

---

### Task 5: Propose and revise a save (waits on Tasks 3 and 4)

Proof: CI. The way a read shows a save is tested locally.

**Files:**
- Modify: `workspace/save.rs`, `proposals.rs` (`prepare`, `propose`, `revise`, `list`, `put_heads`), `store.rs` (`Prepared`, `Tx`), `CHANGELOG.md`
- Test: `proposals.rs`, `tests/saved_workspaces.rs`

**Interfaces:**
- Consumes: Task 1's types, Task 2's `save_layout`, Task 3's `content_seq()`. `db_graph_list(&bounded(pool)?)`, `crud::list_collections(pool, true)`.
- Produces:

```rust
// Prepared and Tx gain
pub save: Option<SaveLayout>,

/// The layer as this database has it, or the refusal that names what is missing.
pub(super) async fn read_save_layout(pool: &ArangoPool) -> Result<SaveLayout, HandlerError>;
impl Tx {
    /// Fill in a save from the workspace as it is under the lock, and hold it to the bounds.
    pub(super) async fn fill(&self, workspace: &Workspace, draft: WorkspaceDraft) -> Result<WorkspaceDraft, HandlerError>;
}
```

- `Draft::prepare` for a save calls `read_save_layout` and returns `Prepared::default()`. It makes no graph. A propose or revise of a save declares no graph collection, so it runs on the agent account too.
- `read_save_layout` needs the three collections with their types (2, 2 and 3) and a graph `workspace_graph` with one definition for `saved_holds_edges` from `saved_workspaces`. `ends` is that definition's `to`.
- `propose` and `revise` call `fill` first, after their own checks and before any write. `revise` then compares the filled draft with the stored one, so a revise of an unchanged workspace is `changed: false`.
- `fill`: compares `sequence`. Reads the keys of the live entries that are not pins, in order of `seq`. Reads their rows 40 at a time, adds up `row JSON + 2,048`, keeps the notes with `on: null` as `HeldNote` and every other entry as `HeldEntry`, and adds up the notes on each host. It stops at the first bound passed. The stored `sequence` is `workspace.content_seq()`.
- The receipt of a save adds `entry_count`, the number of `held.entries`.
- **The `proposals` read** shows a save's `held.entries` as the first 100 ids, and adds `held.entry_count`. The first page of `state` adds `name` and `entry_count` to a save's head.

The refusals, exact. All but the first are `Conflict`:

| Case | Text |
|---|---|
| `sequence` is past the last event | `InvalidParameter`, `draft.sequence`: `workspace '{id}' is at event {held}, and the draft names event {named}` |
| The workspace changed after it | `workspace '{id}' changed at event {content}, after event {named} that the draft names` |
| The layer is missing | `database '{db}' takes no saved workspace: {what} is missing. config/schemas/home.yaml declares it, and an operator applies that file on the backend host` |
| Notes on the workspace | `the notes on workspace '{id}' hold {n} bytes as JSON, and one save holds at most 65536` |
| Notes on one entry | `the notes on entry '{entry}' hold {n} bytes as JSON, and one save holds at most 65536 on one entry` |
| The whole save | `a save of workspace '{id}' passes 16777216 bytes, counted as each entry's stored row and 2048 bytes for its edge` |
| The filled draft | `the draft of a save of workspace '{id}' holds {n} bytes, and a proposal holds at most 163840` |

`{what}` is `collection '{name}'` or `graph 'workspace_graph' with edges from 'saved_workspaces' in 'saved_holds_edges'`.

- [ ] **Step 1: Write the failing tests** in `saved_workspaces.rs`. `setup(&pool)` seeds `documents/paper-1` and `paper-2` and a `chunks` row of `paper-1`. It makes a workspace with an item on each document, a note on the first item, a note on the workspace and a pin, and returns its id. `save(&pool, caller, request_id, &ws)` reads the state and proposes with its `event_seq`.

```rust
#[tokio::test]
async fn a_save_holds_what_the_workspace_held() {
    with_saved("saved", |pool| async move {
        let ws = setup(&pool).await;
        let receipt = save(&pool, agent(), "s1", &ws).await.unwrap();
        assert_eq!((&receipt["kind"], &receipt["entry_count"]), (&json!("workspace"), &json!(3)));
        rename(&pool, person(), "s2", &ws, "Another name").await;
        let row = pending(&pool, &ws).await[0].clone();
        let held = &row["draft"]["held"];
        assert_eq!(held["name"], "Reading list");
        assert_eq!(held["entries"], json!([format!("{ws}-1"), format!("{ws}-2"), format!("{ws}-3")]));
        assert_eq!(held["notes"][0]["added_by"]["name"], "laptop");
        assert_eq!(row["proposed_by"], json!({"name": "reader", "role": "agent", "user": "laptop"}));
        assert_eq!(count(&pool, "saved_workspaces").await, 0);
    })
    .await;
}
```

  Add these:
  - `a_save_of_a_workspace_that_moved_is_refused`: a `sequence` from before an added item, and one past the last event. No proposal row and no event is written. A `sequence` from before an added pin passes.
  - `a_database_without_the_layer_is_refused_by_name` (Review Focus 4): on a database with no schema, then with each of the three collections or the graph missing. The text names what is missing, the code is `CONFLICT`, and nothing is written. The same workspace still takes a `node` proposal.
  - `each_bound_of_a_save_is_refused_before_a_write`: notes on the workspace, notes on one entry and the 16 MiB sum, each one step over. Rows are planted with `crud::insert_documents` and the workspace's counters set to match. The counts of all collections do not move.
  - `a_revise_records_the_save_again`: after an added item, a revise lists it and is revision 2. A second revise is `changed: false`.
  - `two_saves_can_be_pending`: both parties propose, and both are listed.
  - Locally, `a_read_shows_the_first_entries_of_a_save`: 250 entries give 100 ids and `entry_count` 250. A `node` proposal is returned as before.
- [ ] **Step 2: Run.** `cargo test -p hades-core --lib workspace::proposals`. Expected: FAIL, `a_read_shows_the_first_entries_of_a_save`.
- [ ] **Step 3: Implement.** Correct the comment on `PROPOSAL_BATCH`: a row of a save is at most 160 KiB of draft.
- [ ] **Step 4: Run the gates,** and `cargo build -p hades-core --tests`. CI: `saved_workspaces` and `workspace_proposals` pass.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Record a save of a workspace as a proposal (g12)"`

---

### Task 6: Commit a save (waits on Task 5 and s40's Task 4)

Proof: CI.

**Files:**
- Modify: `workspace/save.rs`, `decide.rs` (`prepare_commit`, the commit), `model.rs` (`ProposalStatus::Replaced`, `name`, the test that counts four statuses), `CHANGELOG.md`
- Test: `tests/saved_workspaces.rs`

**Interfaces:**
- Consumes: s40's commit: its replay, status, revision and discard checks, `Proposal`, `after_graph_change(&[String])`, `finish`. Task 2's functions, Task 3's `Saved`, Task 5's `read_save_layout`. `copy_entry(id, row)`, made `pub(super)`.
- Produces:

```rust
// ProposalStatus gains `Replaced`, name "replaced".
/// The `_hades` stamp of every row a commit writes. If s40 built it inside
/// `graph_rows`, move it out so that both paths share it.
pub(super) fn stamp(proposal: &Proposal, committed_by: &Caller, at: &str) -> Value;

pub(super) struct SaveOutcome { pub member_count: u64, pub edges_removed: u64, pub not_linked: Vec<NotLinked> }
impl Tx {
    /// Steps 3 to 10 of "What a save writes", without this proposal's own row.
    /// It moves `workspace.saved` and the workspace's two proposal counters.
    pub(super) async fn commit_save(&self, workspace: &mut Workspace, proposal: &Proposal) -> Result<SaveOutcome, HandlerError>;
}
```

- `prepare_commit` for a save: `writes` are `SAVED_NODES` and `SAVED_EDGES`. `reads` are the layout's `ends` and `parents`, without the two in `writes` and without a collection that does not exist. `save` is the layout.
- The order is the table under "What a save writes". `commit_save` does no write before every check has passed.
- Rows are written with `FOR row IN @rows INSERT row INTO @@collection OPTIONS {overwriteMode: "replace"} RETURN NEW._key`. A reply with another number of keys is an error.
- Entry rows are read at most 40 at a time, with their notes. Edges are written as they are ready, at most 40 a statement. So the commit never holds the whole save in memory.
- Target rows are read one statement for each collection and 1,000 keys, and return `_id`, `content_hash` and the foreign key only.
- Old edges go with `FOR e IN @@edges FILTER e._from == @node AND e._hades.proposal != @proposal REMOVE e IN @@edges RETURN 1`, counted on the server.
- `first_saved_at` comes from the mark, or is now. `committed_proposals` goes up by 1, and down by 1 when an earlier save becomes `replaced`. `pending_proposals` goes down by 1.
- `created_ids` is `["saved_workspaces/{id}"]`. `after_graph_change` gets the node's id and the ids of the edges written.
- The receipt adds `proposal`, `revision`, `created_ids`, `member_count`, `edges_removed`, `not_linked` (at most 100) and `not_linked_count`.

The refusals beside s40's. Both are `Conflict`:

| Case | Text |
|---|---|
| Older than the last save | `proposal '{id}' holds the workspace as of event {a}, and proposal '{last}' saved it as of event {b}` |
| A row that no save wrote | `row '{row}' carries no stamp of a save of workspace '{workspace}', and a save replaces only rows that do` |

A row carries the stamp when `_hades.source` is `workspace` and `_hades.workspace` is this workspace.

- [ ] **Step 1: Write the failing tests.** `counts(&pool)` returns the row counts of `saved_workspaces`, `saved_holds_edges`, `saved_workspace_embeddings` and the four workspace collections. `commit(&pool, request_id, &proposal, revision)` runs as the person.

```rust
/// The check of this step.
#[tokio::test]
async fn only_the_persons_commit_writes_the_node_and_a_second_save_rewrites_it() {
    with_saved("saved", |pool| async move {
        let ws = setup(&pool).await;                       // items 1 and 2, a note on item 1
        save(&pool, agent(), "s1", &ws).await.unwrap();
        let before = counts(&pool).await;
        // Through `handle_request`, with the policy a transport gives an agent's entry.
        let refused = send_decide(&pool, agent(), WorkspaceGrant::Write, "c1",
            json!({"op": "commit", "proposal": format!("{ws}-p1"), "revision": 1})).await;
        assert_eq!(refused.error_code.as_deref(), Some("ACCESS_DENIED"));
        assert_eq!(counts(&pool).await, before);

        let first = commit(&pool, "c1", &format!("{ws}-p1"), 1).await.unwrap();
        assert_eq!(first["created_ids"], json!([format!("saved_workspaces/{ws}")]));
        assert_eq!((&first["member_count"], &first["edges_removed"]), (&json!(2), &json!(0)));
        assert_eq!(neighbors(&pool, &format!("saved_workspaces/{ws}")).await, ["documents/paper-1", "documents/paper-2"]);
        let node = row(&pool, "saved_workspaces", &ws).await;
        assert_eq!(node["_hades"]["proposed_by"], json!({"name": "reader", "role": "agent", "user": "laptop"}));
        assert_eq!(node["_hades"]["committed_by"]["name"], "laptop");
        let edge = row(&pool, "saved_holds_edges", &format!("{ws}-1")).await;
        assert_eq!(edge["_hades"], node["_hades"]);
        assert_eq!(edge["notes"].as_array().unwrap().len(), 1);

        remove(&pool, person(), "r1", &format!("{ws}-2")).await;
        save(&pool, person(), "s2", &ws).await.unwrap();
        let second = commit(&pool, "c2", &format!("{ws}-p2"), 1).await.unwrap();
        assert_eq!((&second["member_count"], &second["edges_removed"]), (&json!(1), &json!(1)));
        assert_eq!((count(&pool, "saved_workspaces").await, count(&pool, "saved_holds_edges").await), (1, 1));
        assert_eq!(row(&pool, "saved_workspaces", &ws).await["first_saved_at"], node["first_saved_at"]);
        assert_eq!(statuses(&pool, &ws).await, ["replaced", "committed"]);
    })
    .await;
}
```

  Add these:
  - `a_save_broken_part_way_leaves_no_row`: a schema on `hades_ws_events` refuses the operation `commit`, set and taken off as s40's `a_commit_broken_part_way_leaves_no_row` does. The event is the last write. A broken first save leaves `counts` unchanged and the proposal pending. A broken second save, with one entry removed and one added, leaves the node and every edge as they were, `_rev` included. With the schema off, the same request passes. It fails if any row is written outside the transaction.
  - `a_repeat_of_a_save_writes_nothing_twice` (Review Focus 1): the same request id returns an equal receipt. A new one returns the same `created_ids` and `changed: false`. No `_rev` moves. `tokio::join!` of two commits gives one event with operation `commit`.
  - `the_draft_decides_what_is_written`: after the draft, an item is added, item 2 is removed and the workspace is renamed. The commit writes the drafted name and one edge. `not_linked` names item 2 as removed. `changed_since_save` is true, and is false after the next save.
  - `a_changed_entry_stops_a_save` (Review Focus 3): the agent changes an excerpt. The commit is refused with Task 2's text, and `counts` do not move. After a revise, revision 2 commits the new excerpt.
  - `a_gone_target_is_left_out_and_named`: `documents/paper-2` is deleted. The save commits with one edge and names the item with its reason, in the receipt and on the node.
  - `each_kind_of_entry_becomes_what_the_design_says`: one item in each of the seven ends, one on a chunk, one on a figure, one on `embeddings`, one on the workspace's own node, a pin and a note on the pin. The edges, `passage`, `figure`, `content_hash` and `not_linked` are compared as whole lists.
  - `an_older_save_does_not_replace_a_newer_one`: two are pending with an item added between them. The newer commits, the older is refused with the text above, and the node does not move. With nothing changed between them, both commit.
  - `a_row_no_save_wrote_is_not_replaced`: a row planted under the node's key, then under an edge's key. Each refuses the save, and the row is unchanged.
  - `saved_shows_in_list_and_state`: null before. After, `saved` holds the node, the proposal, the count and `saved_by`. A later pin leaves `changed_since_save` false.
  - `the_largest_save_fits_one_transaction` (Review Focus 5): plant 5,000 items with excerpts so that the sum is within 1% of 16 MiB. Save. Then mark them all removed, plant 5,000 others of the same size, and save again. Both commit, the second with `edges_removed: 5000`. The test prints the time of each commit and fails over 45 seconds.
- [ ] **Step 2: Run.** `cargo build -p hades-core --tests`. Expected: FAIL to compile, or the arm of Task 1 refuses the commit.
- [ ] **Step 3: Implement.** Take the `expect(dead_code)` line off `save.rs`.
- [ ] **Step 4: Run the gates.** CI: `saved_workspaces`, `workspace_proposals` and `workspace_store` pass. If the largest save fails with ArangoDB error 32, stop and report the size at which it passes. Do not raise the transaction's limit.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Commit a saved workspace as one node with its edges (g12)"`

---

### Task 7: Retract a save (waits on Task 6 and s40's Task 5)

Proof: CI.

**Files:**
- Modify: `workspace/save.rs`, `decide.rs` (`prepare_retract`, the retract), `CHANGELOG.md`
- Test: `tests/saved_workspaces.rs`

**Interfaces:**
- Consumes: s40's retract: the replay, the status and revision checks, `removed_ids`, `already_gone`, its look for other edges, `after_graph_change`.
- Produces: `Tx::retract_save(&self, workspace: &mut Workspace, proposal: &Proposal) -> Result<RetractOutcome, HandlerError>` with `removed_ids`, `already_gone` and `edges_removed`.

What a retract of the last save does, in one transaction:

1. Refuses a proposal that is not `committed`, with s40's text. A `replaced` save is such a one: `proposal '{id}' is replaced, and retract takes a committed proposal`.
2. Refuses when the node, or an edge that starts at it, carries another stamp, with s40's text. A node that is gone is passed over and named under `already_gone`.
3. Refuses when an edge that is not the node's own ends at the node, in any edge collection, with s40's text. Another saved workspace may hold this one.
4. Removes every edge that starts at the node, then the node. Sets `saved` to null and the proposal to `retracted`. Moves the counter. Calls `after_graph_change`, then `finish`.

`prepare_retract` lists the collections. `writes` are those of the two that exist. `reads` are all other edge collections. It does not call `read_save_layout`, so a dropped graph does not hold a retract back.

What it leaves: the workspace with all its entries, its history, and every proposal row. An earlier save does not come back. After it:

| Read | Answer |
|---|---|
| `graph_neighbors` on a document that was held, in `workspace_graph` | The workspace is not in it |
| `db_get` on the node | `NOT_FOUND` |
| An item in another workspace that points at the node | Stays. The next save of that workspace names it as gone |
| `db_query` | Never listed a saved workspace in this step, so nothing changes |
| `workspace_list`, `workspace_state` | `saved` and `changed_since_save` are null |

- [ ] **Step 1: Write the failing tests.**
  - `a_retract_removes_the_node_and_all_its_edges`: after two saves, the first proposal's retract is refused with the text above and nothing moves. The second's removes one node and all edges. `documents` and `hades_ws_entries` keep their counts. The reads answer as in the table.
  - `a_workspace_saved_three_times_can_be_deleted` (Review Focus 2): discard, then delete is refused with s40's text and the third proposal's id. Restore, retract the third, discard, delete. It ends with `finished: true`, and no row of the workspace is left but its event.
  - `a_workspace_that_another_one_holds_is_not_retracted`: workspace B holds A's node and is saved. A's retract is refused and names the edge. After B's retract, A's passes.
  - `a_node_someone_replaced_is_not_removed`: the node is replaced by a row without the stamp. The retract is refused and the row is there.
  - `a_node_already_gone_does_not_hold_a_retract`: its edges still go, and `already_gone` names it.
  - `a_broken_retract_removes_nothing`: with a schema on `hades_ws_events` that refuses `retract`.
  - `an_agents_retract_writes_nothing`: `ACCESS_DENIED` through `handle_request`, and `counts` do not move.
  - `a_save_after_a_retract_is_a_first_save`: `first_saved_at` is new, and the node has the same key.
  - `a_discarded_workspace_keeps_its_node`.
- [ ] **Step 2: Run.** `cargo build -p hades-core --tests`. In CI the first test fails before step 3.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the gates.** CI: `saved_workspaces` and `workspace_proposals` pass.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Retract the last save of a workspace (g12)"`

---

### Task 8: Read-only for the agent account, by name (waits on Task 6 and s41's Tasks 1, 2 and 7)

Proof: local with the fake. CI for ArangoDB's refusal.

**Files:**
- Modify: `workspace/model.rs`, `crates/hades-core/src/test_support.rs` (`make_agent`), `crates/hades-core/tests/account_wall.rs`, `crates/hades-cli/src/commands/user_arango.rs`, `CHANGELOG.md`

**Interfaces:**
- Produces, in `model.rs`:

```rust
/// Graph collections the agent account reads and never writes, each by name.
/// Set only where the collection exists: the schema file makes them, and a
/// database made before g12 has none (g12). `AGENT_GRANTS` holds the
/// collections every workspace database has.
pub const AGENT_READ_GRANTS: [&str; 3] = [SAVED_NODES, SAVED_EDGES, SAVED_VECTORS];
```

- `set_agent_grants` ends with one `collection_grants` read, then `set_collection_grant(.., Grant::Ro)` for each of the three that the listing holds.
- `agent_grant_differences`: one of the three that exists and is not `ro` gives the line `'{a}' holds {got} on '{db}/{c}', expected ro`. One that does not exist gives no line. None of them gives the line `expected no grant of its own`.
- `make_agent` does the same on the test server.

What each grant protects:

| Collection | Why the agent account must not write it |
|---|---|
| `saved_workspaces` | A row is a node that a person committed. A search and a graph view will show it as that |
| `saved_holds_edges` | A row says that the person put this thing in that workspace. Placement counts these edges (s61) |
| `saved_workspace_embeddings` | A row decides which workspace a search lists first (s60) |

All three are `ro` already, through the database's own grant. The named grant decides over the default, so a later `rw` on `*` cannot open them.

- [ ] **Step 1: Write the failing tests.** In `account_wall.rs`:
  - `arangodb_holds_the_agent_account_out_of_saved_workspaces`: A's own login applies `home.yaml`, then `make_agent`. The owner saves a workspace, and plants one row in `saved_workspace_embeddings`. No HADES gate is in the path. For the bare agent login, each of these is `forbidden` on each of the three: a `POST document`, an AQL `UPDATE` and `REMOVE` of a row that exists, and `PUT collection/{name}/truncate`. An edge body carries `_from` and `_to`, so its refusal is about the grant. The agent reads one row of each. Then the agent proposes a second save through `workspace::write`, which succeeds. `workspace::decide` with that commit on the agent's pool, below the service layer, fails with ArangoDB's 403. The rows are unchanged, `_rev` included, and the proposal is pending. The owner's commit of it passes.
  - `the_named_grant_holds_when_the_default_opens`: root sets `rw` for the agent on collection `*` of the database. A bare write to `notes_nodes` is now accepted, which shows that the door is open. The three still refuse. It fails if the three grants are dropped.

  In `user_arango.rs`:
  - `the_saved_collections_are_read_only_where_they_exist`: on the fake, a database without them gives no difference and no failed call. With the three made by `with_collection`, the check gives three lines until `set_agent_grants` has run, and then none.
  - `a_write_grant_on_a_saved_collection_is_named`: `rw` on `saved_holds_edges` gives one line.
  - `sync_grants_a_layer_that_came_later`: `agent_add`, then the three collections, then `agent_sync`. All three are `ro`.
- [ ] **Step 2: Run.** `cargo test -p hades-cli --bin hades commands::user`. Expected: FAIL to compile, `AGENT_READ_GRANTS` not found.
- [ ] **Step 3: Implement.** If ArangoDB accepts one of the agent's writes, stop and report.
- [ ] **Step 4: Run the gates.** CI: `python3 scripts/test_isolated_database.py --docker --accounts` passes all three targets.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Hold the agent account to reading saved workspaces (g12)"`

---

### Task 9: The tool texts and one argument (waits on Task 7 and s40's Task 7)

Proof: local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `flat_draft(kind, fields)`, `workspace_router`, `call_tool_as`, `ok_fake`, `the_new_refusals_read_as_a_catalog`.
- Produces: the optional argument `sequence` on `workspace_propose` and `workspace_revise`. No new tool. The count stays 43.
- The argument texts. `kind`: `node, edge or workspace`. `sequence`: `For kind workspace only: the event_seq of the workspace, as workspace_state reports it.`
- `flat_draft`: a kind that is not held returns `kind is node, edge or workspace, not '{kind}'`. A field of another kind returns s40's `a draft of kind {kind} holds no {field}`, which now also covers `sequence` on a node and `label` on a save.

The texts. Each is s40's or s39's with the changes of this step, whole:

| Tool | Text |
|---|---|
| `workspace_propose` | `Records a draft of a note, a link or a save in a workspace. Nothing reaches the graph until the credential that owns the database commits it. kind is node, edge or workspace. A node takes label, text, is, is_not and links. An edge takes from, to, relation and text. Both take graph, evidence, inferred and rationale. graph names an authored graph and defaults to notes. An edge ends at a node of that graph, a document or a code file that exists now. evidence lists up to 10 entry ids of the same workspace, and a copy of each is kept with the draft. An inferred draft carries a rationale. A workspace draft is a save of the whole workspace and takes sequence alone. HADES records the name, the purpose, the notes on the workspace and every live entry but the pins, as they are at that event. Returns the proposal id and revision 1. Refused: a field the kind does not hold, an end or an entry that is not there, a draft over 64 KiB, evidence over 128 KiB, and a workspace with 500 pending proposals. A save is also refused when the workspace changed after sequence, over 16 MiB, over 64 KiB of notes on the workspace or on one entry, and in a database without the saved workspace collections.` |
| `workspace_revise` | s40's text, and before its `Refused:` sentence: `A save is recorded again from the workspace as it is now.` |
| `workspace_proposals` | s40's text with `pending (the default), committed, declined, retracted or replaced`, and after its sentence on the ids created: `Replaced is a save that a later save rewrote. A save lists its first 100 entry ids, and entry_count counts them all.` |
| `workspace_commit` | `Writes a pending proposal to the graph, all of it or none. revision is the one that was reviewed, and any other is refused with CONFLICT. Each row records who proposed, revised and committed it. Returns the ids created, and a repeat returns the same ids. A save writes one node in saved_workspaces under the workspace's id, and one edge in saved_holds_edges to the row each entry points at. A passage or a figure is linked by its file. A later save rewrites the same node and removes the edges of entries it does not list. not_linked names entries that got no edge, with the reason, at most 100. The rows are found by graph_neighbors, graph_traverse and db_get, for a save in graph workspace_graph. They are not embedded, so db_query does not find them. Held for the credential that owns the database: an agent's credential is refused. Refused: an edge end that no longer exists, an evidence entry that changed or was removed after the revision was recorded, a save with an entry that changed since, and a save older than the last one committed.` |
| `workspace_retract` | `Removes the rows a commit created, and no other row. The proposal stays readable under status retracted. revision is the committed one. Returns the ids removed, and under already_gone the ids that were missing before. For a save it removes the node and all its edges, and edges_removed counts them. The workspace and its entries stay, and no earlier save comes back. Held for the credential that owns the database: an agent's credential is refused. Refused: a proposal that is not committed, a save that a later save replaced, a row another edge ends at, and a row that no longer carries the proposal's stamp.` |
| `workspace_list` | s40's text, with `A workspace is scratch space, and nothing in one is in the graph.` replaced by `A workspace is scratch space, and its entries are not in the graph. saved names the node of the last save, or is null. changed_since_save is true when the workspace changed after it.` |
| `workspace_state` | s40's text, and before `At most limit entries`: `saved names the node of the last save, or is null, and changed_since_save is true when the workspace changed after it.` |

- The instructions paragraph on workspaces gains, after its sentence on proposals: `A proposal of kind workspace saves the workspace as one node of graph workspace_graph, linked to what it holds.`

- [ ] **Step 1: Write the failing tests.**
  - `a_flat_save_becomes_one_draft`: `kind: workspace` with `sequence: 14` gives the frame `workspace.write` with the draft `{"kind": "workspace", "sequence": 14}` and no other draft field, not even `graph`.
  - `a_save_takes_no_field_of_a_note`: `label`, `graph`, `evidence` and `held` with `kind: workspace`, and `sequence` with `kind: node`. The first three and the last return `INVALID_PARAMS` with the text above. `held` is no argument of the tool and does not reach the frame. `fake.calls()` is empty for the refused ones.
  - In `the_new_refusals_read_as_a_catalog`, every refusal of Tasks 1, 5, 6 and 7 and every `not_linked` reason of Task 2, with example values.
- [ ] **Step 2: Run.** `cargo test -p hades-cli --bin hades commands::mcp_protocol_tests`. Expected: FAIL, `kind is node or edge`.
- [ ] **Step 3: Implement.** Any stored tool listing under `commands/testdata/` that a test compares is made again the way its test says.
- [ ] **Step 4: Run the gates.** Expected: PASS, with the tool counts unchanged and `every_agent_facing_text_reads_as_a_catalog_not_directions` green.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Serve saves of a workspace over MCP (g12)"`

---

### Task 10: The check over MCP, and the documents (waits on Tasks 8 and 9 and s40's Tasks 8 and 9)

Proof: CI for the test. Local for the documents.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (one test after `account_wall_proposals_over_mcp`), `docs/codebase-graph-ontology.md`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `docs/mcp-deployment.md`, `deploy/systemd/README.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: the set-up of `account_wall_proposals_over_mcp` with users `a` and `b`, their agents and the agent accounts of s41. The runner's target `account-wall-mcp` runs every test here whose name starts with `account_wall_`.

- [ ] **Step 1: Write the test** `account_wall_saved_workspace_over_mcp`. A's own login applies `home.yaml` to A's database only.

| Step | Assert |
|---|---|
| `a-agent` creates a workspace, adds two items and proposes a save with the `event_seq` it read | Success, `entry_count: 2` |
| `a-agent` commits it | `ACCESS_DENIED`, and the counts of `saved_workspaces` and `saved_holds_edges` are 0 |
| `a` commits it | One node, two edges |
| `a-agent` calls `graph_neighbors` on a held document in `workspace_graph` | The node, with `_hades.proposed_by.name` `a-agent` and `_hades.committed_by.name` `a` |
| `a` removes one item, proposes and commits | One node, one edge |
| `a-agent` retracts | `ACCESS_DENIED`, and the counts do not move |
| `a` retracts | No node, no edge, and `workspace_list` shows `saved: null` |
| `b` proposes a save in B's database | `CONFLICT`, and the text names `config/schemas/home.yaml` |

  End with the secret check that `account_wall_over_mcp` ends with.
- [ ] **Step 2: Check that it builds.** `cargo build -p hades-cli --tests`. Without `ARANGO_AUTH_SOCKET` it skips.
- [ ] **Step 3: Write the documents.**
  - `codebase-graph-ontology.md` section 8: a new part 8.4, "Saved workspaces: the save is the truth", and "Agent writes over MCP" becomes 8.5. Saved rows are owned by the save. Ingest never touches them. A second save rewrites them. An edge to a removed row stays and is named by the next save. `codebase retire --yes` removes one that ends at a retired file, after it has listed it. The two row shapes of Task 2. The text on MCP writes gains the commit of a save.
  - `model-operation-vocabulary.md`: three rows in the coverage table. `saved_workspaces` is ROUTE by `workspace_list`, `graph_neighbors` and `db_get`. `saved_holds_edges` is ROUTE by `graph_neighbors` and `graph_traverse`. `saved_workspace_embeddings` is PARTIAL, by `db_get` alone, and empty until s60. The draft kind and the status `replaced`.
  - `daemon-protocol.md`: the draft kind, `sequence`, the filled draft, the receipts, the bounds, the refusals, `saved` and `changed_since_save`.
  - `mcp-deployment.md`: the three `ro` grants in the grant table, and the wall table of this plan. "What this wall does not cover" gains the mark and the pending draft.
  - `deploy/systemd/README.md`: for a user database made before this step, two commands in this order: `schema apply` of `home.yaml` with `--force`, then `hades user agent sync`. Until the first has run, a save is refused by name. Until the second has run, `hades user list` marks three grants, and the default still holds the three read-only.
  - No host name, address or home path. Example clients are `laptop` and `reader`.
- [ ] **Step 4: Run the gates,** and `grep -c saved_holds_edges docs/codebase-graph-ontology.md docs/model-operation-vocabulary.md docs/daemon-protocol.md docs/mcp-deployment.md`. Expected: each file names it. CI: `account-wall-mcp` lists the new test as run and passed.
- [ ] **Step 5: Commit.** `git commit -m "Prove a saved workspace over MCP and document it (g12)"`

---

## What later steps build on

| Later step | What it uses from here |
|---|---|
| s60, the vector | `prepare_commit` for the embedder call. `node_row`, which gains the embed fields. `SAVED_VECTORS`. `retract_save`, which then removes the vector row too. `Saved`, which gains the text hash. A node saved before s60 has no `vector_state`, and its next save adds one |
| s61, placement | `saved_holds_edges` by `_to`, for `held`. `SAVED_NODES` for the list of workspaces. Its own collection `hades_ws_placements` joins `COLLECTIONS` and `AGENT_GRANTS`, with `ReadOnly` |
| s62, the page | Save is `workspace_propose` with `sequence`, then `workspace_commit`. `saved` and `changed_since_save` |
| s53, highlights | A new entry kind with a `target` is carried whole under `item` |
| g11 | `workspace_graph`, and `after_graph_change` for its summary |

## Notes for the pull request

- **`CLAUDE.md` lines that go stale,** for the owner to edit:
  - Critical rule 4 names `config/schemas/codebase.yaml` as the file to apply. A user's database takes `home.yaml`, and after this step a save needs it.
  - "Ontology is data, not code" says that a database's graphs come from its schema. That holds for `workspace_graph`. The names of its three collections are also in `workspace/model.rs`, because the commit writes them.
- `home.yaml` now declares `notes_nodes`. The graph `notes` is still made by the code with the first workspace.
- `schema apply --force` writes the file's `relation_order` over the one in the database. A user database whose order was grown by hand would lose what was added. This is so today.
- A commit of a large save holds the workspace collections locked while it runs. Another workspace write that waits over 5 seconds fails and can be sent again.
- Nothing merges and nothing deploys without the owner.

## Not verified

- No build and no test was run. This branch was read at `ed13f4b`, s40 at `092e07a`, s41 at `cfa419b` and s47 at `2875902`. s40's Tasks 4 to 9 and s41's Task 7 were read as plans.
- The size ArangoDB charges for an edge that is written, replaced or removed. The 1 KiB a row is a guess. `the_largest_save_fits_one_transaction` measures it.
- How long the largest save takes. It makes about 270 requests to ArangoDB. The deadline is 60 seconds.
- That `INSERT` with `overwriteMode: "replace"` works on an edge collection inside a stream transaction, and that ArangoDB replaces `_from` and `_to` with it.
- That a stream transaction on an account with `ro` on a declared exclusive collection is refused with 403, and at which request. s41's Task 1 shows it for `notes_nodes`.
- Whether an edge to a `codebase_symbols` row outlives a re-ingest of its file. The design lists the same gap. If the symbol's key changes, the edge dangles and the next save names the item as gone.
- That the read-write proxy passes the making of the new graph and collections. It passes named graphs today (`docs/specs/proxy-only-arango.md:227`).
- The highlight fields were read in the g10 design. No code for them exists.

# g8 Step 2: Propose, Revise, Commit, Decline and Retract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An agent or the person stages a note or a link as a proposal inside a workspace. Only the person's commit writes it to the graph, in one transaction that writes everything or nothing.

**Architecture:** Proposals are rows of `hades_ws_proposals`, written by the store of build step 1 with its request ids, revisions and event chain. A draft is an open enum tagged by `kind`, and each kind brings its own checks, collections and rows. A commit reads the graph's layout first, then opens one transaction over the workspace collections and that graph's two collections. The graph rows are built by the same functions `kg_add_node` and `kg_add_edge` use. `delete` no longer runs in one transaction. It marks the workspace, erases its rows in bounded batches, and can be resumed.

**Tech Stack:** Rust 2024, serde, schemars, rmcp 3.x, ArangoDB 3.12 stream transactions. Python 3 for the check script and the test runner. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g8-workspace-ops-design.md` on branch `docs/g8-workspace-ops-design`, at `b46584a`. This plan builds its second build step (hub step s40): the proposal rows of parts 5 and 6, the `notes` graph of part 1, the proposal and retract rules of parts 5 to 7, and the Checks that belong to them.

**Not in this plan:** the agent's own ArangoDB account and its grants (s41). The deploy (s42). The `field` draft, highlights and palettes (g10). The folder summary mark (g11, s56). The `workspace` draft (g12). A screen for review (g9, s45).

## Assumes from the step before

The plan of build step 1 is `docs/superpowers/plans/2026-12-24-g8-step1-workspace-store.md`. Line numbers here are from `f355730`, where its Tasks 1 to 3 are built. Check each row against the finished branch before Task 1 starts.

| What this plan uses | From step 1's task | On the branch at `f355730` |
|---|---|---|
| `Caller`, `CallerRole`, the request types, `WriteOp`, `DecideOp`, `ReadOp`, `check`, `name`, `split_target`, the `MAX_` constants, `COLLECTIONS` | 1 | yes, `workspace/model.rs` |
| `ensure_collections`, `read`, `write`, `decide`, `event_hash`, and the private `Workspace`, `Operation`, `Call`, `Tx`, `transact`, `PageRows`, `read_page`, `fetch`, `fetch_or_empty`, `no_collection`, `no_document`, `missing` | 2 | yes, `workspace/store.rs` |
| The test file `tests/workspace_store.rs` and its place in `DATABASE_CONTRACTS` | 2 | yes |
| `WorkspaceGrant`, `caller_stamp`, `apply_transport_authority`, `tier_refusal`, the `Own` database gate, `workspace_gate_tests` with `person`, `agent`, `refused`, `code` | 3 | yes, `service.rs` |
| `WriteScope`, `write_scope`, `wire_name`, `command_table.rs` with `TABLE` | 4 | no. Task 6 here waits on it |
| `agent_of` in the clients file | 5 | no. Tasks 8 and 9 here wait on it |
| The eleven tools, `workspace_router`, `with_agent`, the counts of 37 tools | 6 | no. Task 7 here waits on it |
| `account_wall_workspace_over_mcp` and its daemon set-up | 7 | no. Task 8 here waits on it |
| The workspace sections of the documents | 8 | no. Task 9 here waits on it |

Nothing here uses step 1's Task 9 (`hades user agent add`).

## The operations of this step

Six new MCP tools, one for each operation. With the 37 of step 1 the catalog holds 43. No tool is removed.

| Tool | Command and operation | Tier | An agent's entry |
|---|---|---|---|
| `workspace_proposals` | `workspace.read`, `proposals` | agent | may call it |
| `workspace_propose` | `workspace.write`, `propose` | workspace | may call it |
| `workspace_revise` | `workspace.write`, `revise` | workspace | may call it |
| `workspace_commit` | `workspace.decide`, `commit` | commit | refused by tier, before any read |
| `workspace_decline` | `workspace.decide`, `decline` | commit | refused by tier, before any read |
| `workspace_retract` | `workspace.decide`, `retract` | commit | refused by tier, before any read |

An agent is refused every decline, of its own proposal as well as another's. Decline is commit tier in the design.

Which ArangoDB account each one runs as:

| Operation | In this step | From s41 on | Collections it writes |
|---|---|---|---|
| propose, revise by the person | the user's account | the same | `hades_ws_proposals`, `hades_ws_workspaces`, `hades_ws_events` |
| propose, revise by an agent | the user's account | the agent account | the same three |
| commit, retract | the user's account | the same | the same three, and `<graph>_nodes` and `<graph>_edges` |
| decline, delete | the user's account | the same | the `hades_ws_` collections |
| proposals | the caller's account | the caller's account | none |
| making the `notes` graph | the user's account | already made by `hades user` | creates `notes_nodes`, `notes_edges`, and `documents` and `codebase_files` when missing |

Only the commit tier writes a graph row. Only a person's entry and the Unix socket hold that tier. So no graph row is ever written on an agent's login. In s41 an agent's propose finds the `notes` graph there and creates nothing, because the code asks before it makes.

## Calls of mine

Each can be overruled before the build starts.

1. **On `workspace_propose` and `workspace_revise`, `label` is the note's label and the free text sender label is `sender_label`.** The draft has a field `label` (design part 6), and every step 1 write tool has an argument `label` for the sender's free text. Flat arguments cannot hold both. On the daemon wire nothing collides, because the draft is its own object.
2. **A commit refuses when an evidence entry changed or was removed after the draft was recorded.** An agent may change an excerpt after the person read the proposal. Without this check the commit would write words nobody reviewed. So the proposal keeps a copy of its evidence, a review shows that copy, and the commit compares it with the live entry.
3. **A commit of a proposal that is already committed at that revision returns the same ids and `changed: false`,** whatever its request id. It appends no event. Two clients that commit at the same moment both get the ids.
4. **A proposal id is `<workspace>-p<number>`.** The new note's key is that id. A link of the draft gets `-l1`, `-l2` and so on after it.
5. **`commit`, `decline`, `retract` and `revise` name the proposal and its revision, and no workspace.** The id holds the workspace.
6. **An end of an edge must exist when it is proposed, and again at commit.** A draft cannot point at a note that is still a proposal. A new note names its own edges in `links`.
7. **An end that changed but still exists does not stop a commit.** The design asks only that it exists.
8. **Limits.** One draft is at most 64 KiB as JSON, with 10 evidence entries, 10 links and 20 statements in each list. Its evidence copies hold at most 128 KiB. A workspace holds at most 500 pending proposals. None was measured.
9. **Evidence is optional.** The design requires a rationale for an inferred draft and does not require evidence.
10. **A retract passes when a row is already gone,** and names it. Otherwise a row removed by another tool would hold the workspace against a delete for good.
11. **A retract looks for other edges in every edge collection of the database,** not only in the graph's own. A later goal's edges may end at a note.
12. **A discarded workspace takes no commit, decline or retract.** This follows step 1's rule that it takes only `restore` and `delete`.
13. **`workspace.decide` becomes `WriteScope::Other`.** It now writes the graph. An agent then stays refused even if the command were given the agent tier by mistake.
14. **A failure to make the `notes` graph does not fail `workspace_create`** when the reason is a conflict, such as a user's own `notes_nodes` with rows in it. A draft that names another graph still works.
15. **`delete` runs in stages and resumes** (Task 5). It replaces step 1's one-transaction `delete`. ArangoDB charges a remove for its keys and not for the row's body, but one workspace has no limit on its events or decided proposals. So no row count is small enough to promise that one transaction holds them all.
16. **Decided proposals and events of one workspace have no cap.** A cap would be a dead end of its own: a full workspace could take no commit, decline or retract. None is needed, because every read of them is paged and a delete takes them in batches. The caps that exist, 5,000 live entries and 500 pending proposals, each have a way out: `remove`, or a decision.
17. **Once a delete has begun, `restore` is refused.** Rows may be gone already. Any credential of the commit tier can finish it, under any request id.
18. **A delete of a workspace that is already deleted returns the first delete's receipt with `changed: false`.** Step 1 answered `NOT_FOUND`. Without this, a person who lost the last reply could not tell success from a wrong id.
19. **The relation is 1 to 64 letters, digits, underscores or hyphens.** It is a value on the edge and no list holds the allowed ones.

## Global Constraints

- Every write of an operation is one transaction, except `delete`. The graph rows, the proposal, the workspace row and the event change together or not at all.
- `delete` is a series of transactions, each bounded. Every call moves it forward, and no size of workspace stops it.
- Authority comes from the transport. The proposer and the committer are `Call.caller`, never a field of a request. `proposed_by`, `committed_by`, `_hades`, `_key` and `status` are refused as unknown fields.
- An agent's `commit`, `decline` and `retract` are refused by the tier check before any database call.
- A commit of the two kinds here adds rows to `<graph>_nodes` and `<graph>_edges` of one authored graph. It changes no existing row and embeds nothing.
- Every string from a caller reaches ArangoDB as an AQL bind variable. Collection names of a graph are bound as `@@collection`. No request path is formatted from a draft.
- Draft kinds are open. A new kind is one new enum variant, its struct and one arm in each method of `Draft`. No other code matches on a kind.
- A stored status, kind or operation name is plain text. The list of statuses can grow.
- Stored row bounds: a proposal row is at most about 200 KiB, a committed note row at most about 200 KiB. No commit writes more than 11 graph rows.
- Text an agent reads states what is held, what it costs and what is refused. `directive_phrases` in `mcp_protocol_tests.rs` must find nothing in it.
- Comments explain why, and cite g8 where the code is new.
- Tests write only to databases made for the test. A proof marked CI runs in the pull request's job "Isolated database contracts". Nobody starts an `arangod` on the build machine.
- Every cargo command runs with `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. The gates before each commit are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`.
- Each commit message ends with the attribution lines of the session that makes it.

## Review Focus

1. Two commits of one proposal arrive at the same moment. Both return the same ids and one set of rows exists (Task 4).
2. The reply of a commit is lost and the person sends it again, with the same request id or a new one. No second row is written (Task 4).
3. An agent changes the evidence after the person has read the proposal. The commit is refused and writes nothing (Task 4).
4. A draft tries to name a collection, a key or an owner of its own. It is refused at parse or by the end rule, and nothing is stored (Tasks 1 and 3).
5. The person retracts a note that another edge ends at, or whose key another tool has since reused. The retract is refused and removes nothing (Task 5).
6. A delete stops part way, or meets a workspace far larger than one transaction holds. The next delete goes on from there and ends with the same receipt (Task 5).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/workspace/draft.rs` | New. `Draft`, its two kinds, their shape checks |
| `crates/hades-core/src/workspace/proposals.rs` | New. The proposal row, propose, revise, decline, the `proposals` read |
| `crates/hades-core/src/workspace/decide.rs` | New. The graph rows, commit, retract, the staged delete, the place for later goals' work |
| `crates/hades-core/src/workspace/store.rs` | New operations routed, `Prepared`, counters, `state`, `delete`, the `notes` graph |
| `crates/hades-core/src/workspace/model.rs`, `mod.rs` | The new operations, their checks, exports |
| `crates/hades-core/src/dispatch.rs` | Three row builders shared by `kg_add_node`, `kg_add_edge` and commit. `write_scope` of `workspace.decide` |
| `crates/hades-core/src/workspace_setup/database.rs` | `notes_nodes` and `notes_edges` are known names |
| `crates/hades-core/src/service.rs`, `command_table.rs` | Tests, and one table row |
| `crates/hades-core/tests/workspace_proposals.rs` | New. The proposal contracts on a disposable database |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs` | Six tools, changed texts |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | One end to end test over MCP |
| `scripts/test_isolated_database.py` | `workspace_proposals` joins `DATABASE_CONTRACTS` |
| `scripts/check_workspace_ops.py`, `scripts/tests/test_workspace_ops.py` | New. The person's side of the check |
| `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md` | Documents |

Lists of known collections. This step adds no `hades_ws_` collection. It adds two graph collections, `notes_nodes` and `notes_edges`.

| List | Do the two join it |
|---|---|
| `is_data_owned` (`workspace_setup/database.rs:165`), which setup verification uses to refuse unknown names | Yes, Task 2. Without it a managed workspace with a `notes` graph fails its checkpoints |
| `CollectionProfile` (`db/collections.rs`) | No. Nothing is embedded or searched |
| `db.purge` (`dispatch.rs:2768`) | No. It removes ingest rows and leaves authored edges dangling, as today |
| `codebase retire` (`codebase_retire.rs:250`) | Nothing to do. It lists all collections and already reports authored edges before it removes them |
| `MOVING` in `scripts/install/managed_workspace.py:25` | No. It names only the reading desk's collections, which move. All others stay |
| `scripts/verify_workspace_backup.py` | No. It compares every collection with the manifest and names only the reading desk's |
| The backup and plain export of s33 | Nothing to do, by its plan. It takes every collection of a database |
| The agent account's grants (s41) | No write grant. s41 makes the `notes` graph through `ensure_store`, and the `*` grant gives `ro` |
| The coverage table in `docs/model-operation-vocabulary.md` | `NAME_nodes`, `NAME_edges` already have a row. `hades_ws_proposals` changes from PARTIAL to ROUTE, Task 9 |

---

### Task 1: The draft and its shape checks

Proof: local.

**Files:**
- Create: `crates/hades-core/src/workspace/draft.rs`
- Modify: `crates/hades-core/src/workspace/mod.rs`, `model.rs` (make `invalid`, `check_text` and `check_entry_id` `pub(super)`), `crates/hades-core/src/dispatch.rs:3754-3805` and `:18` (add `kg_endpoint`, export it)
- Test: a `tests` module in `draft.rs`

**Interfaces:**
- Consumes: `model::{MAX_TEXT_BYTES, invalid, check_text, check_entry_id}`, `dispatch::kg_names(graph) -> Result<(String, String), HandlerError>`.
- Produces, re-exported from `workspace`:

```rust
pub const DEFAULT_GRAPH: &str = "notes";
pub const MAX_DRAFT_BYTES: usize = 64 * 1024;
pub const MAX_EVIDENCE: usize = 10;
pub const MAX_LINKS: usize = 10;
pub const MAX_STATEMENTS: usize = 20;
pub const MAX_LINE_BYTES: usize = 2_000;      // a statement, a rationale, a decline reason, a link's text
pub const MAX_NODE_LABEL_BYTES: usize = 200;
pub const MAX_RELATION_BYTES: usize = 64;

/// What a proposal would write. Tagged by kind, and open: a later goal adds a
/// variant and one arm in each method here and in `decide.rs` (g8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Draft { Node(NodeDraft), Edge(EdgeDraft) }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeDraft {
    #[serde(default = "default_graph")] pub graph: String,
    pub label: String,
    #[serde(default)] pub text: String,
    #[serde(default)] pub is: Vec<DraftStatement>,
    #[serde(default)] pub is_not: Vec<DraftStatement>,
    #[serde(default)] pub evidence: Vec<String>,
    #[serde(default)] pub links: Vec<DraftLink>,
    #[serde(default)] pub inferred: bool,
    #[serde(default)] pub rationale: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeDraft {
    #[serde(default = "default_graph")] pub graph: String,
    pub from: String, pub to: String, pub relation: String,
    #[serde(default)] pub text: String,
    #[serde(default)] pub evidence: Vec<String>,
    #[serde(default)] pub inferred: bool,
    #[serde(default)] pub rationale: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DraftStatement { pub text: String, #[serde(default)] pub entry: Option<String> }
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DraftLink { pub to: String, pub relation: String, #[serde(default)] pub text: String }

impl Draft {
    pub fn kind(&self) -> &'static str;                       // "node", "edge"
    pub fn evidence(&self) -> &[String];
    /// Shape only. Reads no database. `workspace` is the id every evidence entry must carry.
    pub fn check(&self, workspace: &str) -> Result<(), HandlerError>;
    /// The rows outside the draft that must exist: field name, then `collection/key`.
    pub(super) fn ends(&self) -> Vec<(String, String)>;
}
```

- Produces in `dispatch.rs` handlers, taken out of `kg_add_edge` (`:3957-3985`) and called by it, so the rule has one copy:

```rust
/// An edge of an authored graph ends at that graph's nodes, a document or a code file.
pub(crate) fn kg_endpoint(graph: &str, nodes: &str, field: &str, id: &str) -> Result<(), HandlerError>;
```

- The doc comments on `DraftStatement` and `DraftLink` become schema text. They are: `One statement about the note, 1 to 2000 bytes.` on `text`. `The id of the evidence entry the statement came from, when there is one.` on `entry`. `The row the edge ends at, as collection/key: a node of the same graph, a document or a code file.` on `to`. `The relation, 1 to 64 letters, digits, underscores or hyphens.` on `relation`. `Text held on the edge, at most 2000 bytes.` on the link's `text`.
- `check` fails with `HandlerError::InvalidParameter`. Names start with `draft.`:

| Field | Rule | `reason` |
|---|---|---|
| `draft` | the whole draft is at most 65,536 bytes as JSON | `a draft holds at most 65536 bytes, got {n}` |
| `draft.graph` | `kg_names` accepts it | `kg_names`'s own reason |
| `draft.label` | 1 to 200 bytes after trimming | `1 to 200 bytes` |
| `draft.text` | at most 12,000 bytes | `at most 12000 bytes` |
| `draft.is`, `draft.is_not` | at most 20 each | `at most 20 statements` |
| `draft.is[i].text` and the same for `is_not` | 1 to 2,000 bytes | `1 to 2000 bytes` |
| `draft.is[i].entry` | one of `draft.evidence` | `'{entry}' is not in this draft's evidence` |
| `draft.evidence` | at most 10, none twice | `at most 10 entries, each named once` |
| `draft.evidence[i]` | an entry id of the workspace | `check_entry_id`'s reason |
| `draft.links` | at most 10 | `at most 10 links` |
| `draft.links[i].to`, `draft.from`, `draft.to` | `kg_endpoint` accepts it | `kg_endpoint`'s reason |
| `draft.relation`, `draft.links[i].relation` | 1 to 64 of `[A-Za-z0-9_-]` | `1 to 64 ASCII letters, digits, underscores or hyphens` |
| `draft.links[i].text` | at most 2,000 bytes | `at most 2000 bytes` |
| `draft.rationale` | at most 2,000 bytes. Not empty after trimming when `inferred` is true | `at most 2000 bytes`, `an inferred draft holds a rationale` |

- [ ] **Step 1: Write the failing tests**

```rust
const WS: &str = "0123456789abcdef";

fn node(extra: Value) -> Value {
    let mut draft = json!({"kind": "node", "label": "Claim"});
    draft.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    draft
}
fn check(draft: Value) -> Result<(), String> {
    serde_json::from_value::<Draft>(draft).map_err(|e| e.to_string())?
        .check(WS).map_err(|e| e.to_string())
}

#[test]
fn a_draft_names_nothing_but_its_own_fields() {
    // Review Focus 4.
    for field in ["_key", "_id", "_from", "_hades", "key", "collection", "status", "proposed_by", "committed_by"] {
        let error = check(node(json!({field: "x"}))).unwrap_err();
        assert!(error.contains(&format!("unknown field `{field}`")), "{error}");
    }
    let statement = json!([{"text": "t", "proposed_by": {"name": "laptop"}}]);
    assert!(check(node(json!({"is": statement}))).unwrap_err().contains("unknown field `proposed_by`"));
}

#[test]
fn an_edge_ends_only_inside_its_graph() {
    let edge = |to: &str| json!({"kind": "edge", "from": "documents/a", "to": to, "relation": "matches"});
    for good in ["notes_nodes/n", "documents/b", "codebase_files/f"] {
        assert!(check(edge(good)).is_ok(), "{good}");
    }
    for bad in ["hades_schema/x", "hades_ws_entries/x", "_users/root", "other_nodes/n", "notes_edges/e",
                "codebase_symbols/s", "documents", "documents/", "documents/a/b"] {
        assert!(check(edge(bad)).unwrap_err().contains("draft.to"), "{bad}");
    }
}
```

Add these in the same style:
- `a_draft_left_out_graph_is_notes`: the parsed graph is `notes`, and serializing writes it out.
- `is_and_is_not_are_lists_of_statements`: a plain string for `is` fails to parse. Two statements parse in order.
- `a_statement_cites_the_drafts_own_evidence`: an `entry` that is not in `evidence` fails on `draft.is[0].entry`.
- `evidence_belongs_to_the_workspace`: an entry id of another workspace fails on `draft.evidence[0]`, and a repeated id fails on `draft.evidence`.
- `an_inferred_draft_needs_a_rationale`: `null`, empty and blank all fail. The same draft with `inferred: false` passes.
- `each_limit_holds_at_its_edge`: for every number in the table, the limit passes and one more fails.
- `a_kind_that_is_not_held_is_refused_at_parse`: `field` and `workspace` fail to parse.
- `ends_names_every_row_the_draft_points_at`: a node with two links gives `draft.links[0].to` and `draft.links[1].to`. An edge gives `draft.from` and `draft.to`.

- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib workspace::draft`. Expected: FAIL to compile, module `draft` not found.
- [ ] **Step 3: Write `draft.rs` and `kg_endpoint`.** `check` calls `kg_names`, then `kg_endpoint` with the node collection it returned, and rewrites the error's `name` to the field path.
- [ ] **Step 4: Run the tests.** `cargo test -p hades-core --lib workspace:: && cargo test -p hades-core --lib dispatch::`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add the draft of a proposal and its checks (g8)"`

---

### Task 2: The rows of an authored graph, and the notes graph

Proof: local for the builders. CI for the graph.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs:3938-4003` (`kg_add_node`, `kg_add_edge`) and `:18` (exports)
- Modify: `crates/hades-core/src/workspace/store.rs:251` (add two functions after `ensure_collections`), `:300` (`create` calls the new one), `mod.rs`
- Modify: `crates/hades-core/src/workspace_setup/database.rs:165` and its test at `:392`
- Create: `crates/hades-core/tests/workspace_proposals.rs`
- Modify: `scripts/test_isolated_database.py:24` (add `"workspace_proposals"` after `"workspace_store"`)
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: `dispatch::{kg_create, db_graph_list, kg_layout, kg_names}`, `workspace::{ensure_collections, DEFAULT_GRAPH}`.
- Produces, in `dispatch.rs` handlers, exported `pub(crate)`:

```rust
/// One row of an authored graph's node collection. `data` may hold no reserved field.
pub(crate) fn kg_node_row(key: &str, data: &Value, stamp: Value) -> Result<Value, HandlerError>;
/// One row of its edge collection. The caller has checked that both ends exist.
pub(crate) fn kg_edge_row(key: &str, from: &str, to: &str, data: &Value, stamp: Value) -> Result<Value, HandlerError>;
```

  Both apply `kg_key` and `kg_data` as today and set `_key`, `_hades` (the stamp) and, for an edge, `_from` and `_to`. `kg_add_node` and `kg_add_edge` call them with `{"basis": "authored"}`. Their behavior does not change.
- Produces, in `store.rs`, re-exported from `workspace`:

```rust
/// Make the default authored graph if it is missing. It asks first, so a login
/// that may not create a collection can call it once the graph exists (s41).
pub async fn ensure_notes_graph(pool: &ArangoPool) -> Result<(), HandlerError>;
/// Everything a workspace needs: `ensure_collections`, then `ensure_notes_graph`.
/// The first `create` calls it, and s41's `hades user` calls it too.
pub async fn ensure_store(pool: &ArangoPool) -> Result<(), HandlerError>;
```

- `ensure_notes_graph` lists the graphs and returns when one is named `notes`. Otherwise it calls `kg_create(pool, "notes")`. A `HandlerError::Conflict` from that call is logged with `tracing::warn!` and is not an error. Every other error is returned.
- `ensure_collections` also makes lookup indexes on `workspace` and on `status` for `PROPOSALS`, when it makes that collection.
- `is_data_owned` returns true for exactly `notes_nodes` and `notes_edges` as well. The comment above it says why.

- [ ] **Step 1: Write the failing tests.** In `dispatch.rs`, a module `kg_row_tests`:
  - `a_node_row_carries_its_stamp`: `kg_node_row("k", &json!({"label": "n"}), json!({"basis": "authored", "source": "workspace"}))` equals `{"_key": "k", "label": "n", "_hades": {...}}`.
  - `a_row_takes_no_reserved_field`: each of `_key`, `_id`, `_rev`, `_from`, `_to` and `_hades` in `data` is `InvalidParameter`, for both functions.
  - `a_bad_key_makes_no_row`: `a/b`, an empty key and a key of 129 bytes fail.

  In `database.rs`, add `notes_nodes` and `notes_edges` to the accepted names of `data_owned_shapes`, and `notes`, `notes_other` and `my_notes_nodes` to the refused ones.

  In `tests/workspace_proposals.rs` (CI), with its own small helpers modeled on `tests/workspace_store.rs:14-139`:
  - `the_first_workspace_makes_the_notes_graph`: after one `create`, `db.graph.list` holds `notes`, and `notes_nodes` has type 2 and `notes_edges` type 3. A second `create` passes.
  - `a_taken_name_does_not_stop_a_workspace`: with a collection `notes_nodes` that holds one row and no graph, `create` succeeds, the row is unchanged and no graph `notes` exists.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib kg_row_tests`. Expected: FAIL to compile, `kg_node_row` not found.
- [ ] **Step 3: Implement.** Point `write`'s `create` arm at `ensure_store`.
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib && cargo build -p hades-core --tests`. Expected: PASS, with `existing_collections_are_asked_for_and_not_made` unchanged. CI: `python3 scripts/test_isolated_database.py --docker` passes `workspace_proposals`, `workspace_store` and `kg_authored`.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line under "Added": the first workspace of a database also makes an authored graph named `notes`. `git commit -m "Share the authored row builders and make the notes graph (g8)"`

---

### Task 3: Propose, revise and the proposal reads

Proof: CI. Shape tests are local.

**Files:**
- Create: `crates/hades-core/src/workspace/proposals.rs`
- Modify: `crates/hades-core/src/workspace/model.rs` (`ReadOp`, `WriteOp`, `check`, `name`), `store.rs` (`Workspace`, `Operation`, `transact`, `Tx`, `read`, `write`, `state`, `PageRows`), `mod.rs`
- Modify: `CHANGELOG.md`
- Test: `model.rs`, `proposals.rs`, `crates/hades-core/tests/workspace_proposals.rs`

**Interfaces:**
- Consumes: Task 1's `Draft` (`check`, `ends`, `evidence`, `kind`). Task 2's `ensure_notes_graph`. `dispatch::kg_layout(pool, graph) -> Result<(String, String), HandlerError>`. `transaction::run_with_reads(pool, writes, reads, f)`. From `store.rs`: `Call`, `Tx` (`row`, `insert`, `replace`, `aql`, `writable`, `finish`), `fetch_or_empty`, `read_page`.
- Produces, in `model.rs`:

```rust
pub const MAX_PENDING_PROPOSALS: u64 = 500;
pub const MAX_EVIDENCE_BYTES: usize = 128 * 1024;
pub const STATE_PROPOSALS: usize = 100;

// ReadOp gains
Proposals {
    #[serde(default)] status: ProposalStatus,
    #[serde(default)] workspace: Option<String>,
    #[serde(default)] after: Option<String>,      // a proposal id
    #[serde(default)] limit: Option<u32>,
}
// WriteOp gains
Propose { workspace: String, draft: Draft },
Revise { proposal: String, revision: u64, draft: Draft },

/// Where a proposal stands. Stored as plain text, and the list can grow (g10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProposalStatus { #[default] Pending, Committed, Declined, Retracted }

/// The workspace part of a proposal id. Refuses anything else with name `proposal`
/// and reason `a proposal id is a workspace id, -p and a number`.
pub fn proposal_workspace(id: &str) -> Result<&str, HandlerError>;
```

- Produces, in `proposals.rs`, visible in the `workspace` module:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Proposal {
    #[serde(rename = "_key")] pub key: String,    // "{workspace}-p{seq}"
    pub format: u32, pub workspace: String, pub seq: u64, pub kind: String,
    pub draft: Draft,
    /// A copy of each evidence entry, as it stood when this revision was recorded.
    pub evidence: Vec<Value>,
    pub revision: u64, pub status: ProposalStatus,
    pub proposed_by: Caller, pub label: Option<String>, pub proposed_at: String,
    pub revised_by: Option<Caller>, pub revised_at: Option<String>,
    pub decided_by: Option<Caller>, pub decided_at: Option<String>, pub reason: Option<String>,
    pub created_ids: Vec<String>,
    pub retracted_by: Option<Caller>, pub retracted_at: Option<String>,
}
impl Tx {
    pub(super) async fn proposal(&self, id: &str) -> Result<Proposal, HandlerError>;
    /// The copies of a draft's evidence entries, in the draft's order, from live entries.
    pub(super) async fn evidence(&self, workspace: &str, ids: &[String]) -> Result<Vec<Value>, HandlerError>;
    /// The first of `ends` whose row this database does not hold.
    pub(super) async fn missing_end(&self, ends: &[(String, String)]) -> Result<Option<(String, String)>, HandlerError>;
}
```

- Produces, in `store.rs`:

```rust
/// What an operation learned before its transaction, and the collections the
/// transaction declares beside the workspace's own.
#[derive(Default)]
pub(super) struct Prepared { pub writes: Vec<String>, pub reads: Vec<String> }
async fn transact(pool: &ArangoPool, call: Call, operation: Operation, prepared: Prepared) -> Result<Value, HandlerError>;
```

- `Workspace` gains `proposal_seq`, `pending_proposals` and `committed_proposals`, each `u64` with `#[serde(default)]`, because a row of step 1 has none. `view` returns the last two. So `list` and `state` show them.

The rules:

- `Operation::workspace()` returns the workspace part of a proposal id for the operations that name one. `PROPOSALS` joins the transaction's collections for every operation that reads or writes a proposal. `transact` maps "collection not found" to a missing workspace only when `prepared` is empty.
- The transaction's client is given `with_response_limit(READ_REPLY_BYTES)`, so no reply inside a transaction is buffered past 4 MiB.
- `Call.replay` is looked up before any other read for `propose` and `revise`, as `add` does at `store.rs:301-310`.
- **Propose and revise prepare** outside the transaction: `ensure_notes_graph` when the graph is `notes`, then `kg_layout`. A graph that is not an authored one is `InvalidParameter` with name `draft.graph`. `reads` are the graph's node collection, `documents` and `codebase_files`.
- **Inside the transaction** each checks the ends, then the evidence. A missing end is `InvalidParameter`, named by its field, reason `no row '{id}' in database '{database}'`. An evidence entry that is not live is `InvalidParameter` with name `draft.evidence[i]`, reason `no live entry '{id}' in workspace '{workspace}'`.
- **An evidence copy** holds every field of the entry row except `_key`, `format`, `workspace`, `seq`, `revision`, `removed`, `removed_by`, `removed_at`, `changed_by`, `changed_at` and `seen`, and gains `entry`, the entry's id. So a later kind of entry is copied with its own fields, and a pin marked seen does not count as changed. Copies over 131,072 bytes as JSON are `InvalidParameter` with name `draft.evidence`, reason `the evidence holds {n} bytes, and a proposal holds at most 131072`.
- **Propose** writes revision 1, status `pending`. Its receipt adds `proposal`, `revision` and `kind`. Past 500 pending it is `Conflict("workspace '{id}' holds {n} pending proposals and one workspace holds at most 500")`.
- **Revise** takes a pending proposal at the named revision, from either party. It replaces draft, kind and evidence, adds 1 to `revision`, and sets `revised_by` and `revised_at`. `proposed_by` never changes. A draft and evidence equal to what is held write nothing and return `changed: false`.
- **Refusals** on a proposal. No such row: `DocumentNotFound { collection: PROPOSALS, key }`. Not pending: `Conflict("proposal '{id}' is {status}, and {operation} takes a pending proposal")`. Stale: `Conflict("proposal '{id}' is at revision {held}, not {named}")`. Status is checked before revision.
- **The `proposals` read** returns `proposals`, `more` and `database`. Order is `proposed_at`, then `_key`, oldest first. `after` is the id of the last row of the page before, and `more` is that id for the next page, or null. An `after` that is not held is `InvalidParameter` with name `after`, reason `no proposal '{after}' in database '{database}'`. Without `workspace` it leaves out proposals of discarded workspaces, because none of them can be decided. With it, it returns them. `limit` is 1 to 500, default 100. A page ends early at 1 MiB.
- It reads keys first and then rows, 4 at a time (`PROPOSAL_BATCH`), through `read_page`. A row is at most 64 KiB of draft and 128 KiB of evidence, three times that when ArangoDB escapes text outside ASCII. Four rows are about 2.4 MiB, under the 4 MiB reply limit. `PageRows` gains the rule for its cursor: a number field, or the row's id. A batch is put in the order of `keys` in Rust, so the AQL sort by `position` is no longer needed.
- **`state`** returns, on a page with no `after`, `proposals` and `proposals_partial`: the pending proposals of the workspace, oldest first, at most 100. Each holds `id`, `kind`, `revision`, `status`, `proposed_by`, `proposed_at`, `revised_by`, `graph`, and those of `label`, `from`, `to` and `relation` the draft holds. The statement reads these fields by name and does not look at the kind. The full drafts come from `proposals`. They count toward the reply's 1 MiB before the entries do.
- A returned proposal has `id` in place of `_key`, and no `_id` or `_rev`.

- [ ] **Step 1: Write the failing tests.** In `model.rs`: `the_new_operations_parse_from_their_wire_shape` (tags `proposals`, `propose` and `revise`), `a_proposal_id_follows_its_rule` (`<ws>-p1` passes, `<ws>-1`, `<ws>-p`, `<ws>-p1x` and an uppercase id fail), and `a_step_one_workspace_row_still_reads` in `store.rs` (a row without the three counters deserializes to zeros).

In `tests/workspace_proposals.rs`. `setup(&pool)` seeds `documents/paper-1` and `documents/paper-2`, makes a workspace and returns its id. `propose(&pool, caller, request_id, &ws, draft)` returns the receipt.

```rust
#[tokio::test]
async fn a_proposal_names_its_proposer_and_its_reviser() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let receipt = propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        assert_eq!((&receipt["proposal"], &receipt["revision"]), (&json!(id), &json!(1)));
        revise(&pool, person(), "p2", &id, 1, node("Sharper claim")).await;
        let row = proposals(&pool, json!({})).await["proposals"][0].clone();
        assert_eq!(row["proposed_by"], json!({"name": "reader", "role": "agent", "user": "laptop"}));
        assert_eq!(row["revised_by"], json!({"name": "laptop", "role": "person", "user": "laptop"}));
        assert_eq!((&row["revision"], &row["status"]), (&json!(2), &json!("pending")));
        assert_eq!(row["draft"]["label"], "Sharper claim");
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}
```

Add these:
- `an_end_that_is_not_held_is_refused` (Review Focus 4): an edge to `documents/none`, a link to `documents/none`, and graph `nosuch` are `INVALID_PARAMS` with the names above. No proposal row and no event is written.
- `evidence_is_copied_from_live_entries`: the row's `evidence[0]` holds `entry`, `kind`, `target`, `excerpt` and `added_by`, and no `revision`. A removed entry is refused.
- `a_repeat_propose_returns_the_first_result`: the same request id returns equal JSON, and one row exists. Another payload under it is `CONFLICT`. The repeat still answers after `documents/paper-1` is deleted.
- `a_revise_names_a_revision`: a stale one is `CONFLICT` with the text above. Equal content returns `changed: false`, and `event_seq` does not move.
- `two_revises_at_once_keep_one`: `tokio::join!` of two revises of revision 1. One passes, the other is `CONFLICT`, and the row is at revision 2.
- `proposals_page_across_workspaces`: 5 proposals in two workspaces come back in `proposed_at` order with `limit: 2` in pages of 2, 2 and 1, and none twice. After one workspace is discarded, only the other's come back. Naming the discarded one returns its own.
- `large_proposals_page_without_loss`: 12 drafts, each with 10 evidence entries of 12,000 bytes. Every page is under `MAX_REPLY_BYTES`, and the pages hold all 12.
- `state_lists_what_is_pending`: `proposals` holds both kinds with their heads and no `draft`. The page read with `after` has no `proposals` field. `pending_proposals` is 2.
- `a_workspace_holds_at_most_500_pending`: the 501st is `CONFLICT`.

- [ ] **Step 2: Run.** `cargo test -p hades-core --lib workspace::`. Expected: FAIL to compile, no variant `Propose`.
- [ ] **Step 3: Implement.** Make `Tx`, its fields and the helpers used here `pub(super)`. Keep `store.rs` for routing and shared helpers, and put proposal code in `proposals.rs`.
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib && cargo build -p hades-core --tests`, then the gates. Expected: PASS. CI: `workspace_proposals` and `workspace_store` pass. In `workspace_store.rs`, only assertions on the full workspace view may gain the two counters.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Record proposals and their revisions in a workspace (g8)"`

---

### Task 4: Commit

Proof: CI. The row builder is tested locally.

**Files:**
- Create: `crates/hades-core/src/workspace/decide.rs`
- Modify: `model.rs` (`DecideOp::Commit`), `store.rs` (`decide`, `Tx::apply`), `mod.rs`, `CHANGELOG.md`
- Test: `decide.rs`, `crates/hades-core/tests/workspace_proposals.rs`

**Interfaces:**
- Consumes: Task 2's `kg_node_row(key, data, stamp)` and `kg_edge_row(key, from, to, data, stamp)`. Task 3's `Proposal`, `ProposalStatus`, `Prepared`, `Tx::{proposal, evidence, missing_end}`, `proposal_workspace`. `dispatch::kg_layout`.
- Produces:

```rust
// DecideOp gains
Commit { proposal: String, revision: u64 },

/// The rows one commit writes, each a full document with its `_key`.
pub(super) struct GraphRows { pub nodes: Vec<Value>, pub edges: Vec<Value> }
/// Pure. One arm for each kind of draft.
pub(super) fn graph_rows(proposal: &Proposal, committed_by: &Caller, at: &str) -> Result<GraphRows, HandlerError>;

impl Draft {
    /// The collections this kind's commit writes and reads. Outside the transaction.
    pub(super) async fn prepare_commit(&self, pool: &ArangoPool) -> Result<Prepared, HandlerError>;
}
impl Tx {
    /// The one place for work that follows a change of the graph (g8). It runs
    /// inside the transaction of a commit or a retract of any kind, after the
    /// graph rows and before the event. `ids` are the rows written or removed.
    /// g11's s56 marks its folder summary old here, and adds the collection it
    /// writes to `Prepared::writes`.
    pub(super) async fn after_graph_change(&self, ids: &[String]) -> Result<(), HandlerError>;
}
```

  In this step `after_graph_change` only logs the count of ids with `tracing::debug!`.

What a commit writes. Nothing else can come from a proposal:

| Row | Key | Fields |
|---|---|---|
| Node, in `<graph>_nodes` | the proposal id | `label` (trimmed), `text`, `is`, `is_not`, `evidence`, `inferred`, `rationale`, `_hades` |
| Edge of an edge draft, in `<graph>_edges` | the proposal id | `_from`, `_to`, `relation`, `text`, `evidence`, `inferred`, `rationale`, `_hades` |
| Edge of link `n` of a node draft, counted from 1 | the proposal id and `-l{n}` | the same, with `_from` the new node |

- Each item of `is` and `is_not` is `{text, entry, proposal, proposed_by, committed_by}`. Both are lists, empty when the draft has none.
- `_hades` is `{basis: "authored", source: "workspace", workspace, proposal, revision, proposed_by, revised_by, committed_by, committed_at}`. Each `_by` is the stored `Caller` with name, role and user. `revised_by` is null when nobody revised.
- `evidence` is the proposal's stored copies.

The order of a commit:

1. `check`, then the replay lookup by request id.
2. Outside the transaction, read the proposal. When it is pending, a revision other than the one named is refused here, and `prepare_commit` runs `kg_layout`. `writes` are the graph's two collections. `reads` are `documents` and `codebase_files`. A revision never changes under its number, so the draft read here is the draft the transaction reads.
3. In the transaction: the replay lookup again. Then the proposal again.
4. A proposal already committed at the named revision returns `changed: false` with its `created_ids`. No event.
5. The workspace takes writes. The status is pending. The revision matches.
6. Every end still exists. The evidence built from the live entries equals the stored copies. No row holds one of the new keys.
7. Insert the node rows, then the edge rows, with `FOR row IN @rows INSERT row INTO @@collection RETURN NEW._id`.
8. Set `status`, `decided_by`, `decided_at` and `created_ids`. Move the workspace's two counters.
9. `after_graph_change`.
10. `finish`, which stores the workspace row and appends the event.

The receipt adds `proposal`, `revision` and `created_ids`, the node first.

Refusals, beyond those of Task 3. All are `Conflict`, and none writes anything:

| Case | Text |
|---|---|
| An end is gone | `proposal '{id}' names '{end}' in {field}, and this database no longer holds that row` |
| Evidence was removed | `proposal '{id}' cites entry '{entry}', which was removed after revision {revision} was recorded` |
| Evidence changed | `proposal '{id}' cites entry '{entry}', which changed after revision {revision} was recorded` |
| The key is taken | `row '{row}' exists already, and proposal '{id}' did not write it` |

A graph that was dropped is `kg_layout`'s refusal, with name `draft.graph`.

**Two commits at one moment.** Both read a pending proposal and both ask for a transaction. The collections are locked exclusively, so the second begins after the first ends, within the 5 second lock timeout (`db/transaction.rs:81`). It then finds the proposal committed at step 4 and returns the same ids. With one shared request id it finds the event at step 3 and returns the first receipt.

- [ ] **Step 1: Write the failing tests.** In `decide.rs`:
  - `a_note_row_records_who_proposed_and_who_committed`: `graph_rows` of a node with one link, one `is` statement, a reviser and evidence equals the exact two rows above, compared as whole JSON values.
  - `an_edge_row_is_one_edge`: no node row, one edge, key equal to the proposal id.
  - `is_and_is_not_are_lists_even_when_empty`.
  - `the_largest_commit_stays_small`: a draft at every limit with evidence at 128 KiB gives rows that each stay under 256 KiB.

In `tests/workspace_proposals.rs` (CI). `commit(&pool, request_id, &proposal, revision)` runs as the person. `counts(&pool)` returns the row counts of `notes_nodes`, `notes_edges`, `hades_ws_proposals` and `hades_ws_events`.

```rust
#[tokio::test]
async fn the_agents_commit_writes_nothing_and_the_persons_writes_both() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, edge("documents/paper-1", "documents/paper-2")).await;
        let before = counts(&pool).await;
        // Through `handle_request`, with the policy a transport gives an agent's entry.
        for (request_id, n) in [("c1", 1), ("c2", 2)] {
            let refused = send_decide(&pool, agent(), WorkspaceGrant::Write, request_id,
                json!({"op": "commit", "proposal": format!("{ws}-p{n}"), "revision": 1})).await;
            assert_eq!(refused.error_code.as_deref(), Some("ACCESS_DENIED"));
            assert_eq!(refused.error.unwrap(), format!(
                "workspace commit is held for the credential that owns database '{}'. \
                 This credential is an agent of 'laptop'.", pool.database()));
        }
        assert_eq!(counts(&pool).await, before);

        let note = commit(&pool, "c1", &format!("{ws}-p1"), 1).await.unwrap();
        let link = commit(&pool, "c2", &format!("{ws}-p2"), 1).await.unwrap();
        assert_eq!(note["created_ids"], json!([format!("notes_nodes/{ws}-p1")]));
        assert_eq!(link["created_ids"], json!([format!("notes_edges/{ws}-p2")]));
        // Review Focus 2: the same request, then a new one.
        assert_eq!(commit(&pool, "c1", &format!("{ws}-p1"), 1).await.unwrap(), note);
        let again = commit(&pool, "c9", &format!("{ws}-p1"), 1).await.unwrap();
        assert_eq!((&again["created_ids"], &again["changed"]), (&note["created_ids"], &json!(false)));
        assert_eq!((count(&pool, "notes_nodes").await, count(&pool, "notes_edges").await), (1, 1));
        let row = crud::get_document(&pool, "notes_nodes", &format!("{ws}-p1")).await.unwrap();
        assert_eq!(row["_hades"]["proposed_by"]["name"], "reader");
        assert_eq!(row["_hades"]["committed_by"]["name"], "laptop");
    })
    .await;
}

/// The break is ArangoDB's own: a schema on the events collection that refuses
/// the event of a commit. The event is the last write, so the graph rows, the
/// proposal and the workspace were written before it.
#[tokio::test]
async fn a_commit_broken_part_way_leaves_no_row() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let draft = json!({"kind": "node", "label": "Claim",
            "links": [{"to": "documents/paper-1", "relation": "found_in"}]});
        propose(&pool, agent(), "p1", &ws, draft).await;
        let id = format!("{ws}-p1");
        let before = counts(&pool).await;
        let refuse_commits = json!({"rule": {"properties": {"operation": {"not": {"enum": ["commit"]}}}},
            "level": "strict", "message": "the test refuses a commit event"});
        set_schema(&pool, EVENTS, refuse_commits).await;

        let broken = commit(&pool, "c1", &id, 1).await.unwrap_err();
        assert!(broken.to_string().contains("hades_ws_events did not store every row"), "{broken}");
        assert_eq!(counts(&pool).await, before);
        assert_eq!(proposals(&pool, json!({})).await["proposals"][0]["status"], "pending");

        set_schema(&pool, EVENTS, Value::Null).await;
        let whole = commit(&pool, "c1", &id, 1).await.unwrap();
        assert_eq!(whole["created_ids"], json!([format!("notes_nodes/{id}"), format!("notes_edges/{id}-l1")]));
    })
    .await;
}
```

`set_schema` sends `PUT collection/{name}/properties` with `{"schema": ...}` for the fixed name `EVENTS`.

Add these:
- `two_commits_at_once_write_one_row` (Review Focus 1): `tokio::join!` of two commits with request ids `c1` and `c2`. Both pass with equal `created_ids`. Exactly one has `changed: true`. One node row and one event with operation `commit` exist. Then the same with one shared request id on a second proposal, and both receipts are equal.
- `a_commit_and_a_revise_at_once_agree`: `tokio::join!` of a commit and a revise of revision 1. Either the commit passed, the revise is `CONFLICT` and the row holds revision 1, or the revise passed, the commit is `CONFLICT` and no graph row exists.
- `a_commit_names_the_revision_the_person_read`: a commit of revision 1 after a revise is `CONFLICT`, and no graph row exists.
- `changed_evidence_stops_a_commit` (Review Focus 3): the agent changes the excerpt of a cited item, and the commit is refused with the text above. After a `revise` with the same draft, a commit of revision 2 writes the new excerpt. A removed entry is refused with its own text. A cited pin that was marked seen does not stop a commit.
- `a_gone_end_stops_a_commit_and_a_changed_one_does_not`: delete `documents/paper-2`, and the edge's commit is refused with nothing written. For a second edge, update `documents/paper-1`'s title, and the commit passes.
- `a_taken_key_stops_a_commit`: with a link's key `{id}-l1` already in `notes_edges`, the commit of a note with one link is refused, `notes_nodes` is empty and the old edge is unchanged.
- `evidence_outlives_its_entry`: remove the entry after the commit, and the graph row still holds the copy.
- `a_note_goes_to_the_graph_it_names`: with a graph `research` made by `kg_create`, a draft that names it writes `research_nodes` and nothing in `notes_nodes`.
- `the_graph_reads_return_a_commit`: `db.graph.neighbors` on `documents/paper-1` in graph `notes` returns the note.
- `a_discarded_workspace_takes_no_commit`.

- [ ] **Step 2: Run.** `cargo test -p hades-core --lib workspace::decide`. Expected: FAIL to compile, `graph_rows` not found.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib && cargo build -p hades-core --tests`, then the gates. CI: `workspace_proposals` passes. `a_commit_broken_part_way_leaves_no_row` fails if any graph row is written outside the transaction.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Commit a proposal to the graph in one transaction (g8)"`

---

### Task 5: Decline, retract, and a delete that resumes

Proof: CI.

**Files:**
- Modify: `workspace/model.rs` (`DecideOp::Decline`, `DecideOp::Retract`), `decide.rs`, `proposals.rs`, `store.rs` (`Workspace`, `writable`, `set_discarded`, `state`, `history`, and `delete` at `:657`, which moves to `decide.rs`), `CHANGELOG.md`
- Test: `model.rs`, `crates/hades-core/tests/workspace_proposals.rs`, `tests/workspace_store.rs` (`discard_restore_and_delete`)

**Interfaces:**
- Consumes: Task 3's `Proposal`, `Prepared`, `Tx::proposal`. Task 4's `after_graph_change` and `created_ids`. `crud::list_collections(pool, true)`.
- Produces:

```rust
// DecideOp gains
Decline { proposal: String, revision: u64, #[serde(default)] reason: Option<String> },
Retract { proposal: String, revision: u64 },

impl Draft {
    /// The collections this kind's retract writes and reads. Outside the transaction.
    pub(super) async fn prepare_retract(&self, pool: &ArangoPool) -> Result<Prepared, HandlerError>;
}

/// On the workspace row from the first step of a delete to the last. `Workspace`
/// holds it as `#[serde(default)] deleting: Option<Deleting>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Deleting {
    /// The key of the delete's event, which the batches leave alone.
    pub event: String,
    pub entries_erased: u64, pub proposals_erased: u64, pub events_erased: u64,
}
/// Rows one transaction of a delete erases, by collection.
const ERASE_ENTRIES: usize = 1_000;
const ERASE_PROPOSALS: usize = 100;
const ERASE_EVENTS: usize = 100;
/// A call starts no further batch after this long. The transport ends a request at 60 seconds.
const DELETE_BUDGET: Duration = Duration::from_secs(30);

/// Begin or resume the delete of a workspace, and run it until it ends or the budget does.
pub(super) async fn delete(pool: &ArangoPool, call: Call, workspace: &str) -> Result<Value, HandlerError>;
```

- **Decline** closes a pending proposal at the named revision. It stores `decided_by`, `decided_at` and `reason`, and writes nothing to the graph. `reason` is at most 2,000 bytes. A decline of a proposal already declined at that revision returns `changed: false` and keeps the first reason.
- **Retract** takes a committed proposal at its committed revision.
  - `prepare_retract` lists the collections. `writes` are those of the graph's two that still exist. `reads` are all other edge collections. It does not call `kg_layout`, so a dropped graph does not hold a retract back.
  - In the transaction it reads each row of `created_ids`. A row whose `_hades.source` is not `workspace` or whose `_hades.proposal` is not this proposal refuses the whole call. A row that is gone is passed over.
  - For each node it would remove, it looks in every edge collection for one edge with that node as `_from` or `_to` that is not in `created_ids`. One found refuses the call.
  - It removes the rows by key, edges first, sets `status` to `retracted` with `retracted_by` and `retracted_at`, moves the counter, calls `after_graph_change` with the removed ids, and finishes.
  - The receipt adds `proposal`, `revision`, `removed_ids` and `already_gone`. A repeat with a new request id returns `changed: false`, `removed_ids: []` and every id under `already_gone`.
- **Delete** replaces step 1's one-transaction `delete` with these stages. Each is its own transaction over the four workspace collections, through `transact`.
  1. **Begin.** It looks up the request id first, so an id used with another payload is refused here. It refuses a live workspace, as in step 1, and one that holds a committed proposal. Then it sets `deleting` on the workspace row and appends the `delete` event with the receipt so far, `finished: false`. The event claims the request id and names who deleted the workspace, whatever happens next.
  2. **Erase.** Each transaction erases one batch of one collection: entries, then proposals, then events. The `delete` event is skipped. The same transaction adds the batch to the counts in `deleting`. So the counts are right after any break.
  3. **End.** When no row is left, one transaction writes the final receipt into the `delete` event, seals its hash again over the same `previous_hash` and `sequence`, and removes the workspace row. The event is the only one left and nothing follows it in the chain.
- **A repeat resumes.** While the workspace row exists with `deleting` set, every `delete` of it goes on at stage 2, under the first request id or a new one, from any caller of the commit tier. Once the row is gone, the first request id returns the final receipt. Another id returns the same receipt with `changed: false`. That event is found by `workspace` and `operation == "delete"` in the events. An id that was never a workspace stays `NOT_FOUND`.
- **The receipt** is step 1's with `proposals_erased` and `finished` added. A call that reaches `DELETE_BUDGET` returns the counts so far with `finished: false`. The budget is looked at after a batch, so every call erases at least one. A call cut off by the 60 second request timeout loses only its running batch.
- **Everything else on a workspace being deleted.** `writable` and `set_discarded` refuse every other write and decision, `restore` too. The workspace view gains `deleting`, true or false, so `list` with `discarded: true` shows it. `state` returns the view with no entries and no proposals. `history` returns only the `delete` event as soon as there is one. The `proposals` read leaves its proposals out, also when the workspace is named. So no read reports a half erased page.
- **Two deletes at once** take the exclusive locks in turn. Each batch is counted once, and both end with the same counts.

Why a batch always fits. `maxTransactionSize` (`db/transaction.rs:81`) is ArangoDB's own option on the stream transaction. It is no HADES count of request bytes. ArangoDB 3.12's source (`RocksDBTrxBaseMethods.cpp`) compares it with the memory the transaction tracks. A delete adds the growth of the write batch, which holds the key, and an overhead made from the key's length. The body is not charged.

| Batch | Largest row | If the whole body were charged | As 3.12 charges it, at a guess of 1 KiB a row |
|---|---|---|---|
| 1,000 entries | about 14 KiB | about 13.7 MiB of 32 | about 1 MiB |
| 100 proposals | about 200 KiB | about 19.5 MiB of 32 | about 0.1 MiB |
| 100 events | about 264 KiB | about 25.8 MiB of 32 | about 0.1 MiB |

So each batch fits by either count, with at least 6 MiB to spare in the worse one. A later goal that adds a larger entry kind keeps `ERASE_ENTRIES` times its largest row under 32 MiB.

| Case | Text (`Conflict`) |
|---|---|
| Retract of a proposal that is not committed | `proposal '{id}' is {status}, and retract takes a committed proposal` |
| A row carries another stamp | `row '{row}' no longer carries the stamp of proposal '{id}', and retract removes only rows that do` |
| Another edge ends at a row | `edge '{edge}' ends at '{row}', and retract removes no row that another edge ends at` |
| Any other write or decision during a delete | `workspace '{id}' is being deleted and takes no other write. Another delete of it continues where the last one stopped` |
| Delete with a committed proposal | `workspace '{id}' holds committed proposal '{proposal}', and delete erases no history behind rows in the graph` |

- [ ] **Step 1: Write the failing tests** in `tests/workspace_proposals.rs`:

```rust
#[tokio::test]
async fn retract_removes_what_the_commit_wrote_and_no_other() {
    // Review Focus 5.
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", linked_node("documents/paper-1")).await;     // {ws}-p1
        let kept = committed(&pool, &ws, "2", node("Kept")).await;                          // {ws}-p2
        let link = committed(&pool, &ws, "3", edge(&row_of(&kept), &row_of(&note))).await;  // {ws}-p3
        let before = counts(&pool).await;
        conflict(retract(&pool, "x1", &note, 1).await, &format!(
            "edge 'notes_edges/{link}' ends at 'notes_nodes/{note}', and retract removes no row that another edge ends at"));
        assert_eq!(counts(&pool).await, before);

        retract(&pool, "x2", &link, 1).await.unwrap();
        let receipt = retract(&pool, "x3", &note, 1).await.unwrap();
        assert_eq!(receipt["removed_ids"], json!([format!("notes_edges/{note}-l1"), format!("notes_nodes/{note}")]));
        assert_eq!((count(&pool, "notes_nodes").await, count(&pool, "notes_edges").await), (1, 0));
        assert_eq!(count(&pool, "documents").await, 2);
    })
    .await;
}
```

Add these:
- `an_edge_of_any_collection_holds_a_note`: an edge in a plain edge collection `other_edges` that ends at the note refuses the retract.
- `a_replaced_row_is_not_removed`: remove the node with `crud`, insert another under the same key with `_hades: {"basis": "authored"}`, and the retract is refused. The new row is still there.
- `a_row_already_gone_does_not_hold_a_retract`: after `crud` removed the node, the retract passes and names it under `already_gone`.
- `a_broken_retract_removes_nothing`: with a schema on `hades_ws_events` that refuses the operation `retract`, set as Task 4 does, the retract fails, the counts are unchanged and the status is `committed`.
- `a_decline_writes_no_graph_row`: the reason and `decided_by` come back in `proposals` with `status: declined`. A commit of it is `CONFLICT`. A second decline returns `changed: false` and the first reason stays.
- `a_commit_and_a_decline_at_once_leave_one_decision`: after `tokio::join!`, one passed and one is `CONFLICT`. A node row exists only when the status is `committed`.
- `an_agent_is_refused_every_decision`: `decline` of its own proposal and `retract` of a committed one are `ACCESS_DENIED` through `handle_request`, and `counts` is unchanged.
- `delete_waits_for_a_retract`: `delete` of a discarded workspace with a committed proposal is refused and erases nothing. After restore, retract and discard, it passes with `finished: true` and `proposals_erased` right. The workspace leaves no proposal row and one event.
- `a_delete_broken_between_batches_resumes` (Review Focus 6): plant 2,500 entry rows with `crud::insert_documents`. A schema on `hades_ws_workspaces` refuses a row whose `deleting.entries_erased` is 2000, set as Task 4 does. The delete `d1` fails, and exactly 1,500 entries are left. Take the schema off. `d1` again returns `finished: true` and `entries_erased: 2500`, and the one event left has a right `event_hash`. A second case resumes with `d2` and gets the same counts, and its event names the caller of `d1`.
- `a_workspace_being_deleted_takes_no_other_write`: in the broken state of the test above, `add`, `rename`, `restore`, `propose` and `commit` are each `CONFLICT` with the text above. `list` with `discarded: true` shows `deleting: true`. `state` returns no entries. `history` returns the one `delete` event. The agent's `delete` through `handle_request` is `ACCESS_DENIED` and erases nothing.
- `a_workspace_far_above_one_transaction_is_deleted` (Review Focus 6): plant 120,000 small entry rows with one AQL insert, and 200 event rows of 200 KiB. First, `transaction::run` with one `REMOVE` of all of them fails with ArangoDB error 32, which proves that step 1's way would dead-end here. Then `delete` is called with one request id until `finished` is true, at most 20 times. The counts grow with every call. No row of the workspace is left but its event, and the counts equal what was planted.
- `two_deletes_at_once_count_each_row_once`: `tokio::join!` of `d1` and `d2` on a workspace with 2,500 entries. Both return `finished: true` with `entries_erased: 2500`, and one event is left.
- `a_request_id_cannot_start_two_deletes`: with `d1` broken part way on one workspace, `d1` on another is `CONFLICT` and marks nothing. The first still ends.
- `a_pending_edge_to_a_retracted_note_is_refused`: the edge was proposed before the retract, and its commit is refused with the "no longer holds that row" text.

In `tests/workspace_store.rs`, `discard_restore_and_delete` changes in two places. The expected receipt gains `"proposals_erased": 0` and `"finished": true`. The delete `r10` of the workspace that is gone returns that receipt with `changed: false`, where it expected `NOT_FOUND`. A delete of an id that never existed is added and is `NOT_FOUND`.

- [ ] **Step 2: Run.** `cargo build -p hades-core --tests`. Expected: FAIL to compile, or no variant `Retract`.
- [ ] **Step 3: Implement.** The edge look is one query for each edge collection: `FOR e IN @@edges FILTER (e._from IN @rows OR e._to IN @rows) AND e._id NOT IN @own LIMIT 1 RETURN {edge: e._id, row: e._to IN @rows ? e._to : e._from}`. A batch of a delete is `LET erased = (FOR r IN @@collection FILTER r.workspace == @workspace AND r._key != @event LIMIT @batch REMOVE r IN @@collection RETURN 1) RETURN LENGTH(erased)`. A transaction that erases nothing from one collection goes on to the next, and ends the delete when all three are empty.
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib && cargo build -p hades-core --tests`, then the gates. CI: `workspace_proposals` and `workspace_store` pass.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Decline and retract proposals, and delete a workspace in stages (g8)"`

---

### Task 6: The wall around a decision (waits on step 1's Task 4)

Proof: local.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (`WriteScope`'s comments, `write_scope`), `command_table.rs` (the row of `workspace.decide` and one test), `service.rs` (`workspace_gate_tests`)

**Interfaces:**
- Consumes: step 1's `WriteScope { None, Workspace, Other }`, `DaemonCommand::write_scope`, `TABLE`. From `workspace_gate_tests`: `person()`, `agent()`, `refused(policy, request) -> String`, `code(policy, request)`, `passed(first)`. Tasks 3 to 5's operations.
- Produces: `workspace.decide` has `WriteScope::Other`. The comment on `Workspace` says that a `create` also makes the empty `notes` graph once.

- [ ] **Step 1: Write the failing tests.** In `command_table.rs`, change the row of `workspace.decide` to `WriteScope::Other`. In `no_command_that_writes_outside_a_workspace_is_agent_tier`, `WriteScope::Workspace` now asserts the tier `Workspace` alone, and `Commit` tier asserts the scope `Other`. In `service.rs`:

```rust
#[tokio::test]
async fn an_agents_decision_never_reaches_the_database() {
    for (op, extra) in [("commit", json!({})), ("decline", json!({"reason": "no"})), ("retract", json!({}))] {
        let mut operation = json!({"op": op, "proposal": "00000000000000aa-p1", "revision": 1});
        operation.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let request = json!({"command": "workspace.decide", "params": {"request_id": "r3", "operation": operation}});
        // `refused` asserts ACCESS_DENIED and that no request reached the mock.
        assert_eq!(refused(agent(), request.clone()).await, format!(
            "workspace {op} is held for the credential that owns database 'fixture'. \
             This credential is an agent of 'laptop'."));
        assert_ne!(code(person(), request).await.0, "ACCESS_DENIED");
    }
}
```

  Add `a_client_without_an_account_proposes_nothing`: `agent_only()` gets step 1's "This credential has none." text for `propose` and for `commit`. Add `a_decision_cannot_name_its_committer`: a frame with `params.caller`, and one with `params.operation.committed_by`, are refused at parse.
- [ ] **Step 2: Run.** `cargo test -p hades-core --lib command_table`. Expected: FAIL, `workspace.decide` has scope `Workspace`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib command_table && cargo test -p hades-core --lib service::`, then the gates. Expected: PASS. `an_agent_is_refused_every_write_outside_a_workspace` now covers `workspace.decide` as well.
- [ ] **Step 5: Commit.** `git commit -m "Count a decision as a graph write in the command table (g8)"`

---

### Task 7: Six MCP tools in catalog voice (waits on step 1's Task 6)

Proof: local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (argument types, six tools, four texts, the instructions, the sorted tool list of its test near `:3411`), `mcp_protocol_tests.rs` (counts, refusals, new tests), `CHANGELOG.md`

**Interfaces:**
- Consumes: step 1's tool style, `self.run(tool, &parts, db, cmd)`, `gate_refusal(code, message)`, `workspace_router`, `call_tool_as`, `ok_fake`. The operations of Tasks 3 to 5, `Draft`, `DraftStatement`, `DraftLink`, `ProposalStatus`.
- Produces the tools. Each takes `db` with `db_field_doc!()`. Each argument has a description.

| Tool | Arguments beside `db` |
|---|---|
| `workspace_proposals` | `status`, `workspace`, `after`, `limit`, all optional |
| `workspace_propose` | `workspace`, `request_id`, `kind`. Optional: `sender_label`, `graph`, `label`, `text`, `is`, `is_not`, `evidence`, `links`, `from`, `to`, `relation`, `inferred`, `rationale` |
| `workspace_revise` | `proposal`, `revision`, and all of `workspace_propose` but `workspace` |
| `workspace_commit` | `proposal`, `revision`, `request_id`. Optional: `label` |
| `workspace_decline` | the same, and an optional `reason` |
| `workspace_retract` | the same as `workspace_commit` |

The tool texts:

| Tool | Text |
|---|---|
| `workspace_proposals` | `Proposals by status, oldest first: pending (the default), committed, declined or retracted. Each holds its id, revision and draft, a copy of the evidence it cites, and who proposed, last revised and decided it: the credential, its role and the user it acts for. A declined one holds the reason when one was given, and a committed one holds the ids it created. workspace keeps one workspace's. Without it, proposals of discarded workspaces are left out. At most limit a call (default 100, most 500), and a reply ends early at 1 MiB. more is the after value of the next page.` |
| `workspace_propose` | `Records a draft of a note or a link in a workspace. Nothing reaches the graph until the credential that owns the database commits it. kind is node or edge. A node takes label, text, is, is_not and links. An edge takes from, to, relation and text. Both take graph, evidence, inferred and rationale. graph names an authored graph and defaults to notes. An edge ends at a node of that graph, a document or a code file that exists now. evidence lists up to 10 entry ids of the same workspace, and a copy of each is kept with the draft. An inferred draft carries a rationale. Returns the proposal id and revision 1. Refused: a field the kind does not hold, an end or an entry that is not there, a draft over 64 KiB, evidence over 128 KiB, and a workspace with 500 pending proposals.` |
| `workspace_revise` | `Replaces the draft of a pending proposal, whoever proposed it, and records who revised it. The arguments are the whole new draft, as in workspace_propose. The evidence is copied again as it is now. revision is the proposal's revision, and a stale one is refused with CONFLICT. Returns the new revision. Refused: a proposal that is committed, declined or retracted.` |
| `workspace_commit` | `Writes a pending proposal to the graph, all of it or none. revision is the one that was reviewed, and any other is refused with CONFLICT. Each row records who proposed, revised and committed it. Returns the ids created, and a repeat returns the same ids. The rows are found by graph_neighbors, graph_traverse and db_get. They are not embedded, so db_query does not find them. Held for the credential that owns the database: an agent's credential is refused. Refused: an edge end that no longer exists, and an evidence entry that changed or was removed after the revision was recorded.` |
| `workspace_decline` | `Closes a pending proposal with an optional reason of up to 2000 bytes. Nothing is written to the graph, and the proposal stays readable under status declined. Held for the credential that owns the database: an agent's credential is refused, for its own proposals too.` |
| `workspace_retract` | `Removes the rows a commit created, and no other row. The proposal stays readable under status retracted. revision is the committed one. Returns the ids removed, and under already_gone the ids that were missing before. Held for the credential that owns the database: an agent's credential is refused. Refused: a proposal that is not committed, a row another edge ends at, and a row that no longer carries the proposal's stamp.` |

- The argument texts: `kind` is `node or edge`. `label` on propose and revise is `The note's label, 1 to 200 bytes.` `sender_label` is `Free text such as a model name. Stored as a label on the proposal and the event, never as identity.` `is` is `What the note is: up to 20 statements.` `is_not` is `What the note is not: up to 20 statements.` `links` is `Up to 10 edges from the new note to rows that exist.` `inferred` is `True when the draft is an inference and not stated by its evidence.` `rationale` is `The reasoning, up to 2000 bytes. Required when inferred is true.` `revision` is `The proposal's revision, as workspace_proposals reports it.` `proposal` is `A proposal id, as workspace_proposals and workspace_propose return it.` The other fields repeat their rule from Task 1.
- Changed texts of step 1:
  - `workspace_state` gains, before `At most limit entries`: `The first page also lists up to 100 pending proposals without their drafts, and workspace_proposals returns the drafts.`
  - `workspace_list`: `its live entry count` becomes `its counts of live entries and of pending and committed proposals`.
  - `workspace_delete`, whole: `Erases a discarded workspace with its entries, its proposals and its history, and leaves one event that records who deleted it and when. The rows go in batches. finished is false when a large workspace was not done within the call, and the same call again continues it. Once a delete has begun, the workspace takes no other write, and restore is refused. Returns the counts erased. Held for the credential that owns the database, so an agent's credential is refused. Refused: a workspace that is not discarded, and one with a committed proposal.`
  - `workspace_discard`: the last sentence becomes `A discarded workspace takes no other write and no decision on its proposals.`
- The instructions paragraph that step 1 added gains, after its sentence on `workspace_delete`: `workspace_propose and workspace_revise stage a note or a link, and workspace_proposals lists them. workspace_commit writes one to the graph, workspace_decline closes one and workspace_retract removes what a commit wrote. Those three are held for the credential that owns the database.`
- The two draft tools share one function: `fn flat_draft(kind: &str, fields: serde_json::Map<String, Value>) -> Result<Draft, String>`. `fields` holds only the arguments that were sent. It adds `kind` and parses `Draft`. A field that belongs to the other kind returns `a draft of kind {kind} holds no {field}`, and a kind that is not held returns `kind is node or edge, not '{kind}'`. The tool returns the text through `gate_refusal("INVALID_PARAMS", ..)` with no dispatch.

- [ ] **Step 1: Write the failing tests** in `mcp_protocol_tests.rs`:

```rust
#[tokio::test]
async fn a_flat_propose_becomes_one_draft() {
    let fake = ok_fake();
    let router = workspace_router(fake.clone());
    call_tool_as(&router, "Bearer reader-token", 1, "workspace_propose", json!({
        "workspace": "00000000000000aa", "request_id": "p1", "kind": "node", "label": "Claim",
        "sender_label": "a model", "links": [{"to": "documents/a", "relation": "found_in"}],
        "proposed_by": "laptop", "caller": {"name": "laptop"},
    })).await;
    let frame = &fake.calls()[0].2;
    assert_eq!(frame["command"], "workspace.write");
    assert_eq!(frame["params"]["label"], "a model");
    assert_eq!(frame["params"]["operation"]["draft"]["label"], "Claim");
    assert_eq!(frame["params"]["operation"]["draft"]["graph"], "notes");
    assert!(!frame.to_string().contains("laptop"), "{frame}");
}
```

  Add these:
  - `each_proposal_tool_builds_its_command`: one call for each of the six tools gives the command and `op` of the table, and the params parse as that command's request type.
  - `a_field_of_the_other_kind_is_refused_before_dispatch`: `kind: edge` with `is` returns `INVALID_PARAMS` with the text above, and `fake.calls()` is empty.
  - The two tool counts go from 37 to 43, the text count check to `texts.len() > 43`, and the sorted list in `mcp_server.rs` gains the six names.
  - In `the_new_refusals_read_as_a_catalog`, add every refusal text of Tasks 1, 3, 4, 5 and 7, with example values.
- [ ] **Step 2: Run.** `cargo test -p hades-cli --bin hades commands::mcp_protocol_tests`. Expected: FAIL, tool `workspace_propose` not found.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `cargo test -p hades-cli --bin hades commands::mcp_`, then the gates. Expected: PASS.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line that names the six tools. `git commit -m "Serve proposals over MCP in catalog voice (g8)"`

---

### Task 8: The check of this step, over MCP with logins on (waits on step 1's Tasks 5 and 7)

Proof: CI.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (one test after `account_wall_workspace_over_mcp`)

**Interfaces:**
- Consumes: the clients file, users folder and daemon set-up of step 1's `account_wall_workspace_over_mcp`: clients `a`, `a-agent`, `b` and `b-agent`. If that set-up is still inside the one test, move it to a function both tests call. `PrivateMcp::connect_as`, `tool_envelope`, `AccountFixture::client(account, database)`.
- The test is named `account_wall_proposals_over_mcp`. The runner's `--accounts` mode runs every test of this file whose name starts `account_wall_` (`scripts/test_isolated_database.py:355-357`), so the runner does not change.

- [ ] **Step 1: Write the test.** Seed `documents/paper-1` and `documents/paper-2` in A's database.

| Step | Assert |
|---|---|
| `a-agent` creates a workspace, adds an item with an excerpt, and proposes a node that cites it and links to `documents/paper-1` | Success, `revision: 1`. `notes_nodes` in A's database is empty |
| `a-agent` proposes an edge from `documents/paper-1` to `documents/paper-2` | Success |
| `a-agent` commits, declines and retracts each | `ACCESS_DENIED` with the text of step 1. The counts of `notes_nodes`, `notes_edges` and `hades_ws_events`, read with A's own login, do not move |
| `b` and `b-agent` call `workspace_proposals` | An empty list |
| `b` commits A's proposal id | `NOT_FOUND`. B's database holds no graph row |
| `a` calls `workspace_proposals` | Two pending. Each `proposed_by` is `{a-agent, agent, a}` |
| `a` commits both | Three ids in all |
| `a` commits the first again with a new request id | The same ids, `changed: false`, and the counts do not move |
| `a-agent` calls `graph_neighbors` on `documents/paper-1` in graph `notes` | It returns the note. Its row, by `db_get`, holds `_hades.proposed_by.name` `a-agent`, `_hades.committed_by.name` `a`, and the excerpt in `evidence` |
| `a` retracts both | `notes_nodes` and `notes_edges` are empty |
| `a` calls `workspace_history` | Each event names its caller, and no event has the operation of a refused call |

End with the secret check that `account_wall_over_mcp` ends with.

- [ ] **Step 2: Check it builds.** `cargo build -p hades-cli --tests`, then the gates. Expected: PASS. Without `ARANGO_AUTH_SOCKET` the test skips.
- [ ] **Step 3: Run it in CI.** `python3 scripts/test_isolated_database.py --docker --accounts`. Expected: `account-wall-mcp` lists `account_wall_proposals_over_mcp` as run and passed.
- [ ] **Step 4: Commit.** `git commit -m "Prove propose and commit over MCP with a person and an agent (g8)"`

---

### Task 9: The person's check script, and the documents (waits on step 1's Task 8)

Proof: local.

**Files:**
- Create: `scripts/check_workspace_ops.py`, `scripts/tests/test_workspace_ops.py`
- Modify: `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `McpClient(url, token, timeout, legacy, cafile)` with `connect()` and `call(name, arguments, expect_error=False)` from `scripts/check_mcp_workflow.py`, loaded as `scripts/check_retrieval_eval.py:43` loads it. The tools of Task 7.
- Produces a script that takes `--url`, `--token-file` (the person's) and `--ca-file`, then one command. It never prints a token. It prints JSON and exits 0 or 1.

| Command | What it does |
|---|---|
| `pending` | Prints the pending proposals: id, revision, kind, proposer, draft |
| `commit PROPOSAL --revision N`, `decline PROPOSAL --revision N [--reason T]`, `retract PROPOSAL --revision N` | One decision with a fresh request id |
| `roundtrip --agent-token-file F` | The whole check with both credentials, in the caller's own database |

`roundtrip` uses `exercise(person, agent, report)`: the agent creates a workspace, adds a note entry and proposes a note that cites it. Its commit must be `ACCESS_DENIED`, and `db_count` of `notes_nodes` must not move. The person commits, repeats it and gets the same ids. The agent proposes a second note with a link to the first, and the person commits it. `graph_neighbors` on the first note returns the second. The person then retracts both, newest first, discards the workspace and deletes it, repeating the delete until `finished` is true. The report names each step. When a step fails, the report names the workspace id and what is left, and the script removes nothing more.

- [ ] **Step 1: Write the failing tests** in `test_workspace_ops.py`, with a fake peer for each credential as `scripts/tests/test_mcp_workflow.py:20-62` has:
  - `test_a_whole_roundtrip_leaves_no_row`: the calls end with retract, retract, discard, delete, and `success` is true.
  - `test_an_agents_commit_that_passes_fails_the_check`: the report says so and `success` is false.
  - `test_a_refusal_for_another_reason_fails_the_check`: the agent's commit returns `CONFLICT`.
  - `test_a_repeat_with_other_ids_fails_the_check`.
  - `test_a_decision_names_its_revision`: `commit` without `--revision` exits 2 and sends nothing.
  - `test_no_token_is_printed`: the output of a failing run holds neither token.
- [ ] **Step 2: Run.** `python3 -m unittest discover -s scripts/tests -p 'test_workspace_ops.py' -v`. Expected: FAIL, the script is not there.
- [ ] **Step 3: Write the script, then the documents.**
  - `daemon-protocol.md`: the params, results and refusal texts of the six operations, the statuses, the stages of a delete and its `finished` field, the draft fields and limits, the rows a commit writes with their stamp, and the account table of this plan. The commit tier now writes the graph.
  - `model-operation-vocabulary.md`: `hades_ws_proposals` is ROUTE by `workspace_proposals`. The six operations. No count is guessed: take each from the command table.
  - `mcp-deployment.md`: six rows in the tool table, one paragraph on what an agent's entry may do with a proposal, and how to run the script. It says that until s41 only the HADES tier check keeps an agent out of the graph.
  - `CHANGELOG.md`: the script.
  - No host name, address or home path. Example clients are `laptop` and `reader`.
- [ ] **Step 4: Run.** `python3 -m unittest discover -s scripts/tests -p 'test_*.py'`, and `grep -c workspace_commit docs/daemon-protocol.md docs/mcp-deployment.md docs/model-operation-vocabulary.md`. Expected: PASS, and each document names it.
- [ ] **Step 5: Commit.** `git commit -m "Add the person's workspace check and document proposals (g8)"`

---

## What later steps build on

| Later step | What it uses from here |
|---|---|
| s41, the agent account | `workspace::ensure_store`, which makes the collections and the `notes` graph. The account table. Only commit and retract write a graph collection |
| g9, s45, the review list | `workspace_proposals`, `workspace_commit`, `workspace_decline` |
| g10, s53 | A new `Draft` variant for `field`. A new field on `NodeDraft` for `type`. `is` and `is_not` as stored lists of statements, each with its `proposal`. `ProposalStatus` for a withdrawn proposal. A new entry kind is copied into `evidence` with its own fields. `entry` and `proposal` stay free as field names on the two rows. A highlight that is attached again counts as changed evidence, so s53 records the copy again when it moves the anchor |
| g11, s56 | `Tx::after_graph_change(ids)` in `workspace/decide.rs`, and `Prepared::writes` for the collection it marks |
| g12, s59 | A new `Draft` variant with its own `prepare_commit`, rows and `prepare_retract`. `prepare_commit` runs before the transaction, which is where the embedder call of s60 fits |

In step 2 a `remove` of an entry closes no proposal. A commit that cites the entry is refused, and the person declines or either party revises. g10 adds the proposer's own remove.

## Notes for the pull request

- `CLAUDE.md`'s sentence on command tiers names four. After step 1 there are six. After this step the commit tier also writes the graph, and `workspace.decide` has the write scope `Other`.
- `CLAUDE.md`'s ontology part says a database's graphs come from its schema. The `notes` graph is made by the code with the first workspace, as `kg_create` makes one. It is not in `hades_schema`, so graph-embed training does not read it.
- The first `workspace_create` also makes `documents` and `codebase_files` when they are missing, because `kg_create` does.
- Task 5 replaces step 1's one-transaction `delete` with a staged one. These of step 1's tests change:
  - `discard_restore_and_delete` in `tests/workspace_store.rs`: the receipt gains `proposals_erased` and `finished`, and a delete of a deleted workspace under a new request id returns the receipt with `changed: false` and not `NOT_FOUND`.
  - Any assertion on a whole workspace view, in `tests/workspace_store.rs` or `store.rs`: it gains `pending_proposals`, `committed_proposals` and `deleting`.
  - The test literals of `Workspace` in `store.rs` gain the new fields.
  - Name any other that changed.
- Nothing merges and nothing deploys without the owner.

## Not verified

- No build and no test was run. The code was read at `f355730`. Step 1's Tasks 4 to 8 were not built then, so Tasks 6 to 9 rest on that plan's text.
- That an ArangoDB collection schema accepts `not` with `enum`, and that a strict one refuses a row sent through the Document API inside a stream transaction. If it does not, break the commit with a unique index on `sequence` in `hades_ws_events` and a planted event that holds the next number.
- An authored edge can still dangle. A document that is removed while a commit runs is not locked, and `kg_add_edge` checks its ends outside a transaction. Both are so today for `kg_add_edge`.
- The size a remove costs was read from ArangoDB's 3.12 source through a page reader that quotes parts. The overhead constants were not seen, so 1 KiB a row is a guess. The batches fit without it. The premise that 120,000 removes in one transaction fail with error 32 is not measured. If they pass, the test plants more rows until they fail.
- How many batches one call runs in 30 seconds. `finished` and the repeat make the answer harmless.
- That a stream transaction honors a collection grant, which s41 depends on.
- That serde refuses an unknown field in a struct held by an internally tagged variant. `a_draft_names_nothing_but_its_own_fields` settles it.
- The limits in call 8 were chosen and not measured.
- The g9 to g12 designs were read only where they name g8, in their worktrees as of today. g10, g11 and g12 can still change.

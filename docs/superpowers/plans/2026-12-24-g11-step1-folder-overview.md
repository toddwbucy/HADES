# g11 step 1: the folder overview over MCP. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An MCP client asks for one folder of its home map and gets what the folder holds, with counts of everything below each sub-folder. The answer is one bounded page, whatever the size of the map. This is hub step s55.

**Architecture:** A new `hades-core::nav` module holds a stored summary and one read. A background pass in the daemon counts the whole map and writes one small row for each folder. The pass runs about 30 seconds after map writes settle. The read, `db.graph.overview`, never counts below a folder. It joins one page of live rows with their stored counts, and says when the counts are old. The MCP tool is `graph_overview`.

**Tech Stack:** Rust 1.98.1, edition 2024. ArangoDB 3.12 through `db::query` and `db::crud`. `tokio` for the background pass. `rmcp` and `schemars` for the tool. Python 3 for the generator.

**Spec:** `docs/superpowers/specs/2026-12-24-g11-graph-navigation-design.md` on branch `docs/g11-graph-navigation-design` at `ca721df`. Sections 5.1, 5.2, 5.3, 5.7 and 5.8, item 1 of section 9, and in section 8 isolated tests 1 to 5, 8 and 9, the unit tests for pages and refusals, the catalog tests, and the scale check for counts.

**Not in this plan:**

- Every link between folders: the rows of `hades_nav_links`, `beside`, `links_out`, a file's own link count, and the links among the rows of an open file or collection. Step s56 builds them with `graph_around`.
- The marking call at the end of an ingest job, in `kg_add_node`, `kg_add_edge` and g8's decide code. That is s56. Until then the row counts of the summary show such a change (Task 4).
- The `chosen` count, the choice shown on a row, and the mark after a choice. They need s48 and come with s58.
- The two named grants for the agent account, and any deploy. Both are s58.
- Any screen.

## Global Constraints

- Work in the worktree `g11-step1` on branch `feat/g11-step1-folder-overview`, cut from `feat/g13-step1-home-map` at `2875902`. Every line number below is from that commit.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. Cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3` on the build machine.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` or `with_temp_accounts` (`crates/hades-core/src/test_support.rs`) and `scripts/test_isolated_database.py`. No test touches a real database.
- No test, script or task reads a real home folder. No test touches the database `Conveyance_KG`.
- **Every read is bounded in bytes before it is buffered.** Rows are read only through `query::query_fold` with `FoldLimits` (`db/query.rs:176`, `:190`), or through a client made with `with_response_limit` (`db/transport.rs:263`). No task calls `query::query`, `query_single` or `crud::list_collections` for a read of stored rows on an unlimited client. A write statement that returns one small value may use `query::query_single` with `ExecutionTarget::Writer`.
- **Over a limit is refused by name.** No answer is cut down in silence. A page that ends early carries `more`.
- A value from a request or a stored row reaches AQL only as a bind variable. A collection name reaches it as `@@name` or as a constant of the code. No task formats an ArangoDB request path by hand.
- Authority comes from the transport. A request cannot say who it is or that it may start a pass.
- Every text an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate.
- Logging is `tracing`. A comment says why, and names g11 where the reason is this design.
- `hades-frontend` is not touched.

## Before the first task

1. `git fetch origin`. If `origin/feat/g13-step1-home-map` or `origin/main` holds a newer state of s47 than `2875902`, merge that origin ref. s47 has one more fix round, which bounds the reads of `home::apply`. Task 1 here adds one call to the end of that function.
2. Check each row of the next section against the merged tree.
3. Tasks 1 to 9 need nothing from s39. **Before Task 10**, merge `origin/feat/g8-step1-workspace-store`, or `origin/main` when s39 has landed there. Task 10 waits until that ref holds s39's Tasks 5 to 7.
4. A task's implementer gets that task with "Global Constraints", "Calls of mine" and "The bounds". Tasks 4, 5, 7 and 8 also get the refusal table of Task 2. Task 7 also gets the reply tables of Tasks 4 and 5.

| Task | Waits on |
| --- | --- |
| 1 to 8 | nothing but the task before it |
| 9 | Task 4. Its million-file run is a hand check |
| 10 | Task 8, and s39 merged |

## Assumes from the step before

| What | Where | Made by |
| --- | --- | --- |
| `config/schemas/home.yaml` | on this branch | s47 Task 1 |
| `home_reading_edges`, from `home_files` to `documents` or `codebase_files`. No code writes it yet. Tests insert its rows | same file | s47 Task 1. s49 writes rows, with the file's key as the edge's key |
| `home::{FOLDERS, FILES, CONTAINS, ROOT_KEY, STATES, MAX_PATH_BYTES}` | `home/mod.rs:49-99` | s47 Task 2 |
| `home::rules::valid_key` | `home/rules.rs` | s47 Task 2 |
| `home::apply(pool, ApplyParams)`, the one function that writes the map | `home/apply.rs:36` | s47 Task 3 |
| The stored fields `parent`, `name`, `present`, `closed`, `size`, `mtime`, `state`, `route`, `link`, and `revision` on `home_folders/root` | s47 plan, Task 3 table | s47 Task 3 |
| `home::database_error`, private today. Task 4 makes it `pub(crate)` | `home/mod.rs:32` | s47 Task 4 |
| `with_home` and the op helpers, as the model for this plan's own test helpers | `crates/hades-core/tests/home_map.rs:31` | s47 Tasks 1 and 3 |
| `DaemonCommand::HomeApply` and `apply_transport_authority` | `dispatch.rs:1054`, `service.rs:270` | s47 Task 5 |
| `ConnectionPolicy::database_scope` and `DatabaseScope::Own` | `service.rs:45`, `:81` | s34, merged |
| 28 MCP tools and the block for the home map in `account_wall_over_mcp` | `mcp_protocol_tests.rs:572`, `codebase_lifecycle.rs:1050` | s47 Task 6 |
| `CallerRole::{Person, Agent, Operator, Shared}`, `ConnectionPolicy::role` | `origin/feat/g8-step1-workspace-store` | s39 Tasks 1 and 3 |
| `DaemonCommand::write_scope`, `WriteScope`, and `TABLE` in `command_table.rs` | same ref | s39 Task 4 |
| `agent_of` in the clients file | same ref | s39 Task 5 |

## The bounds

Every number is a constant in `nav/mod.rs` with a comment that gives its sum. A `const` assertion keeps each sum under its total, as `home/list.rs:94` does.

**One `graph_overview` call:**

| Bound | Value | What happens at it |
| --- | --- | --- |
| Children in a page, `limit` | default 100, most 500 | `limit must be 1..=500, got {n}` |
| Relations in `links`, `link_limit` | default 50, most 200 | refused, Task 2 table |
| `group` | 600 bytes | refused before any query |
| `after` | 4,096 bytes | refused before any query |
| `state` | 1 to 4 values | refused before any query |
| One response of the database, `RESPONSE_BYTES` | 1 MiB, and at most 100 rows | the transport stops reading, and the call fails with `QUERY_FAILED` |
| One child as JSON, `CHILD_BYTES` | 2,560 bytes | cannot be passed: a name is at most 255 bytes, and every other text is cut by the query |
| The chain of groups above, `place` | 4,096 bytes of path, so at most 2,048 groups | refused, Task 2 table |
| Rows of a collection looked at for one page, `SCAN_ROWS` | 5,000 | the page ends and carries `more` |
| Server memory for each query, `SERVER_BYTES` | 64 MiB | refused, Task 2 table |
| Held in the daemon, `OVERVIEW_HELD_BYTES` | 24 MiB | the sum of the rows below |
| The reply as MCP sends it | under 2 MiB (`mcp_server.rs:82`) | cannot be passed: `the_largest_page_fits_one_reply` (Task 2) |

The sum behind 24 MiB: one response twice while it is joined, 2 MiB. 100 parsed rows of it at 8 KiB, 0.8 MiB. 501 parsed children at 8 KiB, 3.9 MiB. The groups above, parsed, 2,048 at 512 bytes, 1 MiB. The graph definitions, at most 1 MiB as text and 16 MiB parsed, are dropped before the children are read. So the peak is 17 MiB for the definitions, or 7.7 MiB for the rest.

**One pass:**

| Bound | Value | What happens at it |
| --- | --- | --- |
| Folders, `MAX_FOLDERS` | 500,000 | no summary is made, and `summary.reason` says so |
| Held for one folder | 192 bytes, no name and no path | |
| Held for one file | nothing. A file row is added to its folder's counts and dropped | |
| Rows in one response | 2,000, and at most 1 MiB | the pass ends with an error |
| Rows one query reads, `PASS_WINDOW` | 50,000, and 2,000 for readings | the next query goes on after the last key |
| Rows in one write | 1,000, each at most 1,024 bytes | |
| Rows in one delete | 5,000 | the delete repeats until none is left |
| Server memory for each query | 64 MiB | the pass ends with an error |
| Held in the daemon, `PASS_HELD_BYTES` | 112 MiB, reached at 500,000 folders. A million files in 150,000 folders need about 35 MiB | |
| Passes at once in the daemon | 1 | the next one waits |
| Time of one pass, `PASS_SECONDS` | 600 | the pass ends with an error, and nothing is published |

The list of folders is allocated once, at the count the server gave. It never grows, because a growing list holds two copies.

## Every list that names collections

The two new collections are `hades_nav_groups` and `hades_nav_links`. I read each list below.

| List | Do they join it | Why |
| --- | --- | --- |
| `config/schemas/home.yaml` | **Yes**, Task 1 | It is the only thing that makes them |
| `config/schemas/codebase.yaml` | No | A database without a map has no summary |
| `CollectionProfile` and `known_collections` (`db/collections.rs:72`, `:202`) | No | They name what ingest writes. The five map collections are not in it either. Losing the summary costs one pass |
| `CODEBASE.all_collections` (`db/collections.rs:135`) | No | Code ingest does not write them |
| `db.purge` (`dispatch.rs:2741`) | No | It removes one document's rows. No summary row belongs to a document. The document count changes, so the summary reads as old |
| `is_data_owned` in managed setup (`workspace_setup/database.rs:163`) | No | It tolerates no map collection, so a managed workspace cannot hold a map today. The new two follow the map |
| The code store's transaction list (`pipeline/profiled_code/mod.rs:291`) | No | It names what one code write touches |
| The reading desk's endpoint list (`reading/mod.rs:278`) | No | It takes ends of graph edges. The new two are in no graph |
| The g14 backup and export | No list to join | It takes every collection. A restore keeps the summary, and the next pass replaces it |
| g8's `AGENT_GRANTS` (s41, `workspace::AGENT_GRANTS`) | Not here | The `*` grant gives `ro`. The design gives the two named lines to s58 |
| The coverage table in `docs/model-operation-vocabulary.md` | **Yes**, Task 8 | Every stored kind has a row |
| The groups that `graph_overview` shows | **Never** | `NEVER_GROUPS`, Task 2. The prefix `hades_` covers both |
| `home_yaml_carries_the_code_layer_unchanged` (`schema_apply.rs:1203`) | No change | It allows more collections than the code layer |

`figures` joins `home.yaml` in Task 1 with a lookup index on `parent_key`. Ingest makes that collection today without one, and a count for each document would then read the whole collection. The g10 design asks for the same line (its section on ingest and schema), and s51 builds it too. Whichever lands second has nothing to add.

## Calls of mine

The owner has not ruled on these. Each is a place where the design left room.

1. **All link counts between folders wait for s56.** The design's build step 1 reads "the summary's counts, and `graph_overview`". Step 2 reads "Links over MCP". So this tool returns `links` only for a database with no map, where each relation has one live count (isolated test 5). The tool text says that links between folders are not held. s56 adds fields and removes none.
2. **The pass runs inside the daemon, not as a child process.** The design left this to the plan. Its memory has a stated bound, one pass runs at a time, and no password has to be handed to another process.
3. **The pass holds folders and never files.** The design says it "builds the tree in memory". The tree here is the folders, 192 bytes each. File rows stream through.
4. **More than 500,000 folders gives no summary.** The reply says so. Folders still list, without counts.
5. **`stale` is worked out on each read from three things:** the mark, the map's revision, and the row counts of nine collections. Any difference means old. A lost mark is then harmless, so the marking call never fails a map write.
6. **The mark is set right after the commit, not inside the map's transaction.** A transaction that names a missing collection fails whole. So a database whose schema file was not applied again would stop taking map writes.
7. **Two remakes are kept apart by a lease on the head row.** It holds 180 seconds and is renewed. A daemon that stops in the middle leaves a lease that ends by itself, and rows that nothing reads.
8. **A remake that sees the map change is thrown away** and tried again after the next quiet time. Mixed counts are never published.
9. **`files` counts every file row, `gone` ones too,** so the four states add up to it. A `gone` file is a child of its last folder with its state shown, as in `home_list`.
10. **A closed folder has no row in the summary.** It shows its reason, and it is counted in `folders` and `closed` of the folders above.
11. **`documents` and `codebase_files` appear at the top of a map only for rows that no mapped file was read into.** A page of such a group looks at 5,000 rows at most, so it can end early.
12. **`figure_embeddings` is never a group.** The design's list leaves it out, and its reason covers it.
13. **A relation in `links` names its groups in two lists,** `from_groups` and `to_groups`. One relation can join several collections. The design's `from` and `to` stay free for s56, where each is one group.
14. **In a database with no map, `codebase_defines_edges` is in `links`.** Files and symbols are two groups there, so nothing else would show that they belong together.
15. **The tool is held for every MCP client, as `db_get` is.** `home_list` is held only for a client with its own account. An endpoint client without one reaches no user's database (s34), so nothing new opens. Only a client with its own account starts a pass.
16. **Order by name is the server's text order,** with the row key to break a tie. ArangoDB can treat two different names as equal, and the key keeps the pages whole.

## Review Focus

1. **A read that is not bounded before it is buffered.** Every reviewer checks each `query_fold` for its four limits, and each other read for `with_response_limit`. Pinned by `no_read_of_nav_is_unlimited` (Task 5) and `the_largest_page_fits_one_reply` (Task 2).
2. **A count shown as current when it is old.** Pinned by `a_change_without_a_mark_reads_as_stale` and `a_moved_folder_is_stale_until_the_next_pass` (Tasks 4 and 5).
3. **Two remakes, or one that dies.** Pinned by `of_two_passes_one_is_busy`, `a_dead_pass_is_taken_over_and_its_rows_are_removed`, `a_pass_that_lost_its_lease_publishes_nothing` and `a_map_that_changes_during_a_pass_is_not_published` (Task 3).
4. **A page that skips or repeats.** Names with a space, control characters, names that the server sorts as equal, and collection keys in mixed case. Pinned by `names_that_sort_as_equal_page_once_each` (Task 4) and `collection_keys_of_every_shape_page_once` (Task 5).
5. **An agent that starts a pass.** Pinned by `a_request_cannot_ask_for_a_pass` (Task 7) and by Task 10.
6. **A damaged map.** A ring of folders and a missing parent must end, not hang. Pinned by `a_ring_and_an_orphan_are_left_out_and_counted` (Task 2) and `a_folder_that_does_not_reach_home_is_refused` (Task 4).

## File Structure

| File | Task | What it holds |
| --- | --- | --- |
| `config/schemas/home.yaml` | 1 | The two collections, and `figures` |
| `crates/hades-core/src/nav/mod.rs` (new) | 1, 2 | Names, limits, re-exports |
| `crates/hades-core/src/nav/mark.rs` (new) | 1 | The mark on the head row |
| `crates/hades-core/src/nav/model.rs` (new) | 2 | `OverviewParams`, `Counts`, the cursor, the checks |
| `crates/hades-core/src/nav/tree.rs` (new) | 2 | The folder tree and its sums |
| `crates/hades-core/src/nav/pass.rs` (new) | 3 | The pass |
| `crates/hades-core/src/nav/overview.rs` (new) | 4, 5 | The read |
| `crates/hades-core/src/nav/runner.rs` (new) | 6 | When a pass runs |
| `crates/hades-core/src/home/apply.rs` | 1 | One call after the commit |
| `crates/hades-core/tests/nav_overview.rs` (new) | 1, 3 to 6, 9 | Every ArangoDB test of this plan |
| `scripts/test_isolated_database.py` | 1, 9 | The contract, and the scale mode |
| `crates/hades-core/src/dispatch.rs`, `service.rs` | 7, 10 | The command, its tier, who starts a pass |
| `crates/hades-cli/src/commands/db.rs`, `db_graph.rs` | 7 | `hades db graph overview` |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json` | 8 | The tool |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | 8, 10 | Over real MCP |
| `scripts/make_home_map.py`, `scripts/tests/test_make_home_map.py` (new) | 9 | The generator |
| `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `docs/specs/workstation-specific-tests.md`, `CHANGELOG.md` | 7 to 10 | |

---

### Task 1: The two collections and the mark

**Waits on:** nothing. **Proof:** local for one test, CI for four.

**Files:**
- Create: `crates/hades-core/src/nav/mod.rs`, `crates/hades-core/src/nav/mark.rs`, `crates/hades-core/tests/nav_overview.rs`
- Modify: `config/schemas/home.yaml`, `crates/hades-core/src/lib.rs` (`pub mod nav;` after `ingest_routing`), `crates/hades-core/src/home/apply.rs:36-83`, `crates/hades-core/src/schema_apply.rs` (tests), `scripts/test_isolated_database.py:24`

**Interfaces:**
- Consumes: `home::apply`, `query::query_single` (`db/query.rs:387`), `schema_apply::{parse, apply}`.
- Produces:

```rust
// nav/mod.rs
pub const GROUPS: &str = "hades_nav_groups";
pub const LINKS: &str = "hades_nav_links";
pub const HEAD: &str = "head";

// nav/mark.rs
/// Mark the summary as old. Never fails its caller: the write it follows is committed.
pub async fn mark_old(pool: &ArangoPool);
/// How long until `quiet` has passed since the last mark. Zero when there is no mark.
pub(crate) async fn quiet_left(pool: &ArangoPool, quiet: Duration) -> Result<Duration, ArangoError>;

// tests/nav_overview.rs
async fn with_nav<F, Fut>(tag: &str, f: F); // a fresh database with home.yaml applied, as `with_home` does it
```

In `home.yaml`, after `home_reading_edges`:

```yaml
  # Pictures of a document. Ingest makes this collection too, without the index,
  # and counting one document's figures would then read all of them (g11 step 1).
  - name: figures
    type: document
    lookup_fields: [parent_key]
  # A summary of the map: counts for each folder, and links between folders.
  # It is made from the other collections, so losing it costs one pass (g11).
  - name: hades_nav_groups
    type: document
    lookup_fields: [revision]
  - name: hades_nav_links
    type: document
    lookup_fields: [revision]
```

The file's header gains one line under "Who writes which collection": `the daemon   hades_nav_groups, hades_nav_links`. The last two lines of the file stay last, because a test reads them (`schema_apply.rs:1256`).

**The head row,** `hades_nav_groups/head`. Task 1 writes the first three fields. Task 3 writes the rest.

| Field | Meaning |
| --- | --- |
| `mark` | goes up by one with each mark |
| `marked_at` | the server's time of the last mark, `DATE_NOW()` in milliseconds |
| `next` | the number the next summary gets, 1 at first |
| `current`, `previous` | the two summaries whose rows are kept |
| `leftover` | a number whose rows may exist and that nothing reads |
| `pass` | `{id, until}` while a pass runs, else null |
| `computed_at`, `made_mark`, `map_revision`, `rows` | what `current` was made from |
| `outside` | rows of `documents` and `codebase_files` that no mapped file was read into |
| `refused` | `{folders, mark, map_revision}` when the map has too many folders, else null |

The head row has no field named `revision`. The rows of a summary do, and a delete by `revision` must never match the head.

`mark_old` runs one statement, with constants for the names:

```aql
UPSERT {_key: "head"}
  INSERT {_key: "head", mark: 1, marked_at: DATE_NOW(), next: 1}
  UPDATE {mark: OLD.mark + 1, marked_at: DATE_NOW()}
  IN hades_nav_groups
```

It tries three times on the ArangoDB errors 1200 (write conflict) and 1210 (unique constraint), and gives up after two seconds in all. A missing collection (1203) is logged at `debug`, and any other failure at `warn`.

`home::apply` calls it once, after `transaction::run` returned `Ok`, and only when at least one op was applied or the root row was made. `run_batch` hands that out as a flag beside its reply. The reply itself does not change.

- [ ] **Step 1: Write the failing tests**

In `schema_apply.rs`: `home_yaml_declares_the_summary_outside_every_graph`. Both names are document collections with the lookup field `revision`. `figures` has `parent_key`. No edge definition, no named graph and no `relation_order` entry names any of the three. Fails when one is put in a graph.

In `tests/nav_overview.rs`:

- `a_map_write_marks_the_summary`: after one `home::apply` the head has `mark: 1`. After a second one, `mark: 2` and a later or equal `marked_at`. Fails when the call is taken out of `home::apply`.
- `a_batch_that_changes_nothing_leaves_no_mark`: the same batch again leaves `mark` as it was.
- `a_map_write_works_without_the_summary_collections`: both are dropped first. `home::apply` returns `Ok` and the map row is stored. Fails when the mark is moved into the transaction.
- `a_refused_batch_leaves_no_mark`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib schema_apply::tests::home_yaml`. Expected: the new test fails, because `hades_nav_groups` is not declared.
- [ ] **Step 3: Write the file lines, the module, the call, and add `"nav_overview"` to `DATABASE_CONTRACTS`**
- [ ] **Step 4: Run them**

Run: `cargo test -p hades-core --lib schema_apply::tests::home_yaml && cargo test -p hades-core --test nav_overview --no-run`
Expected: 4 passed, and the test target compiles.
CI: `python3 scripts/test_isolated_database.py --docker --contract nav_overview`, and `--contract home_map` for s47's own tests.

- [ ] **Step 5: Commit**

```bash
git add config/schemas/home.yaml crates/hades-core scripts/test_isolated_database.py
git commit -m "Declare the summary collections and mark them old after a map write (g11, s55)"
```

---

### Task 2: The rules, the tree and the shapes

**Waits on:** Task 1. **Proof:** local.

**Files:**
- Create: `crates/hades-core/src/nav/model.rs`, `crates/hades-core/src/nav/tree.rs`
- Modify: `crates/hades-core/src/nav/mod.rs`

**Interfaces:**
- Consumes: `home::rules::valid_key`, `home::{STATES, ROOT_KEY}`, `HandlerError` (`dispatch.rs:106`), the `base64` crate (already a dependency).
- Produces:

```rust
// nav/mod.rs: every constant of "The bounds", and
pub const NEVER_GROUPS: &[&str] = &[
    "embeddings", "codebase_embeddings", "figure_embeddings", "saved_workspace_embeddings",
    "home_folders", "home_files", "home_choices",
];
/// Rows whose place is inside a document or a code file.
pub const HELD_ELSEWHERE: &[&str] = &["chunks", "figures", "codebase_chunks", "codebase_symbols"];
/// A document collection that may be shown as a group. Names that start with `_` or `hades_` never are.
pub(crate) fn may_be_group(name: &str, is_edge: bool) -> bool;

// nav/model.rs
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverviewParams {
    pub group: Option<String>,
    pub limit: Option<u32>,
    pub after: Option<String>,
    pub link_limit: Option<u32>,
    pub state: Option<Vec<String>>,
    /// Set by the service from the transport, never read from a request (g11).
    #[serde(skip)]
    pub starts_pass: bool,
}
pub(crate) enum Group { Top, Folder(String), File(String), Collection(String) }
pub(crate) enum Part { Folders, Files, Collections, Symbols, Passages, Figures, Rows }
/// A position in the stated order: the part, the value it is ordered by, and the row's key.
pub(crate) struct Cursor { pub part: Part, pub at: serde_json::Value, pub key: String }
pub(crate) struct Asked { pub group: Group, pub limit: usize, pub link_limit: usize,
                          pub after: Option<Cursor>, pub states: Option<Vec<String>> }
pub(crate) fn check(params: &OverviewParams) -> Result<Asked, HandlerError>;
impl Cursor {
    pub(crate) fn encode(&self, group: &Group) -> String;
    pub(crate) fn decode(text: &str, group: &Group) -> Option<Cursor>;
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counts(pub [u64; 16]);
impl Counts { pub fn add(&mut self, other: &Counts); pub fn to_json(&self) -> serde_json::Value; }
pub(crate) fn folder_child(key: &str, name: &str, present: bool, closed: Option<&str>, counts: Option<&Counts>) -> serde_json::Value;
/// `place` and `groups` from the groups above, top first, each an id and a name.
pub(crate) fn place_json(above: &[(String, String)]) -> (serde_json::Value, serde_json::Value);

// nav/tree.rs
pub(crate) struct Folder { pub key: u128, pub parent: u128, pub counts: Counts, /* flags, index of the parent */ }
pub(crate) struct Tree { /* one Vec<Folder> of fixed capacity, sorted by key */ }
impl Tree {
    pub(crate) fn with_capacity(folders: usize) -> Self;
    pub(crate) fn push(&mut self, key: &str, parent: &str, present: bool, closed: bool) -> Result<(), Full>;
    pub(crate) fn seal(&mut self);
    /// Add what one file, or one reading, holds to its own folder. `false`: no such folder.
    pub(crate) fn add(&mut self, folder: &str, counts: &Counts) -> bool;
    /// Sum every folder into the ones above it. Returns the top's counts and how many folders do not reach it.
    pub(crate) fn sum(&mut self) -> (Counts, u64);
    /// Every folder that reaches the top and is not closed, by key.
    pub(crate) fn rows(&self) -> impl Iterator<Item = (String, &Counts)>;
}
```

A key is held as the `u128` its 32 hex characters spell. The top is not a `Folder`. It has its own `Counts`.

`Counts::to_json` gives the one shape that is stored and sent:

```json
{"folders": 12, "files": 757, "bytes": 48211004, "closed": 2,
 "state": {"mapped": 201, "current": 548, "drifted": 8, "gone": 0},
 "route": {"code": 600, "document": 90, "unrouted": 67},
 "documents": 90, "code_files": 458, "passages": 5120, "symbols": 9120, "figures": 14}
```

`folders` and `closed` count present folders. `passages` counts rows of `chunks` and of `codebase_chunks`.

`sum` works from the leaves up with a count of open children for each folder. A folder in a ring is never reached, so the work ends after each folder is taken once.

A cursor is base64url of a JSON list: the version 1, the group's id, the part, the value and the key. `decode` gives `None` for another version, another group, or a value of the wrong type for its part.

**The refusals.** All are raised before the first query, except those marked "read". The code is in the second column.

| When | Code | Text after `invalid parameter '{name}': ` |
| --- | --- | --- |
| `limit` is 0 or over 500 | `INVALID_PARAMS` | none. The whole text is `limit must be 1..=500, got {n}` |
| `link_limit` | `INVALID_PARAMS` | `link_limit is 1 to 200 and this call names {n}` |
| `group` is over 600 bytes, or has a slash and is not a map id | `INVALID_PARAMS` | `a group is home_folders/KEY, home_files/KEY or a collection name` |
| `group` names a collection that is absent or never shown (read) | `INVALID_PARAMS` | `this database shows no group of that name. A group is a folder, a file that was read, or a collection` |
| `group` names a folder or file that is not in the map (read) | `NOT_FOUND` | none. The whole text is `node not found: {group}` |
| The file has no reading (read) | `INVALID_PARAMS` | `{group} is mapped and was not read, so it holds nothing` |
| The folders above do not lead to the home folder (read) | `INVALID_PARAMS` | `the folders above {group} do not reach the home folder within 4096 bytes of path` |
| `state` is empty, too long or has an unknown value | `INVALID_PARAMS` | `state is one or more of mapped, current, drifted, gone` |
| `state` with a file or a collection | `INVALID_PARAMS` | `state keeps files of the home map, and this group holds none` |
| `state` and no summary exists (read) | `CONFLICT` | none. The whole text is `state keeps folders by the stored summary, and this database has none yet` |
| `after` | `INVALID_PARAMS` | `the cursor was not given for this group` |
| The server's memory limit, ArangoDB error 32 (read) | `CONFLICT` | none. The whole text is `one page of this group needs more than 64 MiB on the database server, and none was returned` |

- [ ] **Step 1: Write the failing tests**

In `nav::model::tests`:

- `each_refusal_has_its_text`: one case for each row above that is raised before a query. A `group` of 601 bytes is not repeated in the text.
- `the_top_has_three_names`: no group, `top` and `home_folders/root` all give `Group::Top`.
- `a_cursor_round_trips_for_every_part`: with a name of 255 control characters. The text is at most 4,096 bytes.
- `a_cursor_of_another_group_is_refused`, and `a_cursor_that_was_changed_is_refused`.
- `a_request_cannot_ask_for_a_pass`: `{"starts_pass": true}` does not parse.
- `counts_have_one_shape`: `to_json` of the numbers 1 to 16 equals a literal with every field.
- `bookkeeping_and_vectors_are_never_groups`: `hades_schema`, `hades_nav_groups`, `hades_nav_links`, `hades_ws_entries`, `_graphs`, each of `NEVER_GROUPS`, and any edge collection. `notes_nodes` and `documents` may be.
- `the_largest_page_fits_one_reply`: 500 folder children with names of 255 `\u{1}` characters, every count at `u64::MAX`, and 2,048 groups above. Built with `folder_child` and `place_json`, which Task 4 uses too. Serialized as an envelope and once more as a JSON string, it is under 2 MiB. Fails when `CHILD_BYTES` or the most of `limit` goes up.

In `nav::tree::tests`:

- `counts_add_up_from_the_leaves`: three levels, files at each, one closed folder. Each folder's counts are literals, and so are the top's.
- `a_gone_file_is_counted_in_files_and_gone`.
- `a_ring_and_an_orphan_are_left_out_and_counted`: `sum` returns 3 for a ring of two and one orphan, and the other counts are right.
- `one_more_folder_than_the_capacity_is_refused`.
- `a_folder_costs_192_bytes`: `size_of::<Folder>() <= 192`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib nav::`. Expected: a compile error.
- [ ] **Step 3: Write the two files and the constants**
- [ ] **Step 4: Run them.** Run: `cargo test -p hades-core --lib nav::`. Expected: 14 passed.
- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/nav
git commit -m "Add the rules, the folder tree and the cursor of the overview (g11, s55)"
```

---

### Task 3: The pass

**Waits on:** Task 2. **Proof:** CI.

**Files:**
- Create: `crates/hades-core/src/nav/pass.rs`
- Modify: `crates/hades-core/src/nav/mod.rs`, `crates/hades-core/tests/nav_overview.rs`

**Interfaces:**
- Consumes: Task 1's head row, Task 2's `Tree` and `Counts`, `query::query_fold`, `crud::insert_documents(pool, collection, &rows, true)` (`db/crud.rs:147`).
- Produces:

```rust
pub enum PassOutcome {
    Published { revision: u64, stats: PassStats },
    /// The map changed while it was read. Nothing was published.
    MapChanged,
    /// Another pass holds the lease, or took it over.
    Busy,
    TooManyFolders(u64),
}
pub struct PassStats { pub folders: u64, pub files: u64, pub readings: u64, pub unplaced: u64, pub rows_written: u64, pub elapsed: Duration }
pub async fn remake(pool: &ArangoPool) -> Result<PassOutcome, ArangoError>;

#[cfg(feature = "test-support")]
pub enum Stage { Claimed, Counted, Written }
/// `remake` with another lease. `hook` runs after each stage, and `false` stops the pass dead, as a killed daemon would.
#[cfg(feature = "test-support")]
pub async fn remake_for_test<H, Fut>(pool: &ArangoPool, lease: Duration, hook: H) -> Result<Option<PassOutcome>, ArangoError>
where H: FnMut(Stage) -> Fut + Send, Fut: Future<Output = bool> + Send;
```

**The order of work:**

1. Make the head row if it is absent. Take the lease in one statement. It matches only when `pass` is null or `pass.until` is in the past, by the server's clock:

   ```aql
   FOR h IN hades_nav_groups FILTER h._key == "head"
     FILTER h.pass == null OR h.pass.until < DATE_NOW()
     UPDATE h WITH {pass: {id: @id, until: DATE_NOW() + @lease}} IN hades_nav_groups
     RETURN NEW
   ```

   No row back, or error 1200, is `Busy`. `id` is 16 random bytes in hex.
2. Delete the rows of both collections whose `revision` is `leftover`, or is `next` or higher. The second part covers a restored database. Then, only while `pass.id` is still ours, set `leftover` to `next` and raise `next` by one. The old `next` is this summary's number.
3. In one query, read the map revision, `mark`, and `LENGTH()` of the nine watched collections. A watched collection that does not exist counts as 0. The nine: `home_folders`, `home_files`, `home_reading_edges`, `documents`, `codebase_files`, `chunks`, `codebase_chunks`, `codebase_symbols`, `figures`.
4. Over 500,000 folders: write `refused`, give the lease back, and return `TooManyFolders`.
5. Read the folders, then the files, in windows by key. Each row of the answer is a short list of values: `[key, parent, present, closed]` and `[key, parent, size, state, route]`. No name is read.
6. Read the readings in windows of 2,000. For each edge: the parent of its file, the collection it ends in, and the counts of that row's `chunks`, `figures`, `codebase_symbols` and `codebase_chunks`. Each count is a sub-query on `parent_key` or `file_key`, which the schema file indexes.
7. `sum`. `outside` is the count of `documents` less the readings that end there, never below 0. The same for `codebase_files`.
8. Read the map revision again. Another number gives the lease back and returns `MapChanged`.
9. Write one row for the top, with the folder key `root`, and one for each row of the tree: `{_key: "{number}_{folder key}", revision: number, counts: {...}}`.
10. Publish in one statement, only while `pass.id` is ours: `current` takes the number, `previous` takes the old `current`, `leftover` takes the old `previous`, `pass` and `refused` become null, and `made_mark`, `map_revision`, `rows`, `outside` and `computed_at` are set. No match is `Busy`.
11. Delete the rows of `leftover` and set it to null while it still names that number. A failure here is logged. The next pass does it.

Before each window and each write, the pass renews the lease when 30 seconds went by since the last time. When that finds another id, the pass deletes the rows of its own number and returns `Busy`. Any error gives the lease back if it can. The whole pass runs under a timeout of `PASS_SECONDS`.

What this gives, case by case:

| Case | What happens |
| --- | --- |
| Two remakes meet | One takes the lease. The other is `Busy` and wrote nothing |
| The daemon stops in the middle | Readers keep the old summary. After at most 180 seconds the lease ends. The next pass deletes the rows of the dead one first |
| The map changes during a pass | Nothing is published. The mark is still newer, so the summary reads as old, and the runner tries again (Task 6) |
| Another watched collection changes during a pass | The summary is published and reads as old at once, because its row counts differ |
| A reader began on the summary before | Its rows are kept until one more summary is published |

- [ ] **Step 1: Write the failing tests** in `tests/nav_overview.rs`. A helper inserts folder, file, reading, chunk, symbol and figure rows by hand.

- `a_map_of_three_levels_has_the_known_counts`: every stored row equals a literal, the top included, with one document of 3 passages and 1 figure, one code file of 4 symbols and 2 passages, one drifted file, one gone file and one closed folder. Fails when any one count is read from the wrong field.
- `the_counts_match_a_direct_count`: 300 files in 40 folders. For each folder, the stored `files` and `bytes` equal a traversal's.
- `rows_outside_the_map_are_counted`: two documents without a reading give `outside.documents: 2`.
- `only_two_summaries_are_kept`: after three passes the rows hold two different `revision` values, and the head row is there.
- `of_two_passes_one_is_busy`: the second starts in the first one's `Counted` hook.
- `a_dead_pass_is_taken_over_and_its_rows_are_removed`: stopped dead at `Written` with a lease of one second. `current` did not change. After the lease ended, the next pass publishes and no row of the dead number is left.
- `a_pass_that_lost_its_lease_publishes_nothing`: the hook at `Written` puts another id into `pass`.
- `a_map_that_changes_during_a_pass_is_not_published`: `home::apply` runs in the `Counted` hook. The outcome is `MapChanged`.
- `a_restored_summary_with_later_rows_is_cleaned`: a row of number `next` is inserted by hand first.
- `a_pass_without_the_collections_is_an_error_and_makes_none`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --test nav_overview --no-run`. Expected: a compile error.
- [ ] **Step 3: Write `pass.rs`**
- [ ] **Step 4: Run them.** The same command compiles. CI: `python3 scripts/test_isolated_database.py --docker --contract nav_overview`. Expected: every test passes.
- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/nav crates/hades-core/tests/nav_overview.rs
git commit -m "Count the home map into a stored summary, one folder at a time (g11, s55)"
```

---

### Task 4: The read of the map: the top and a folder

**Waits on:** Task 3. **Proof:** CI for the tests, local for the build.

**Files:**
- Create: `crates/hades-core/src/nav/overview.rs`
- Modify: `crates/hades-core/src/nav/mod.rs`, `crates/hades-core/tests/nav_overview.rs`, `crates/hades-core/src/home/mod.rs:32` (`pub(crate) fn database_error`)

**Interfaces:**
- Consumes: `check`, `Cursor`, `Group`, `may_be_group` (Task 2), the head row (Tasks 1 and 3), `remake` in tests.
- Produces:

```rust
pub async fn overview(pool: &ArangoPool, params: OverviewParams) -> Result<Overview, HandlerError>;
pub struct Overview {
    pub reply: serde_json::Value,
    /// The summary is missing or old, and a new one could be made. Task 7 acts on it.
    pub wants_pass: bool,
}
/// The `summary` part of a reply.
pub(crate) struct Freshness { pub current: Option<u64>, pub stale: bool, /* computed_at, reason */ }
```

A database has a map when `home_folders/root` exists. Without it, this task returns the refusal texts for a folder or a file. Task 5 adds the rest.

**The reads of one call,** in order:

1. The collection list, through a client with a response limit of 1 MiB.
2. One query: the head row, the map revision, the watched counts, the group's own row, and the two totals of its children.
3. The groups above, 16 at a time by key, as `home/list.rs:278` climbs. It follows `parent` and not the edges, so two edges into one folder cannot make it fan out. It stops with the refusal of Task 2 past 4,096 bytes of names.
4. The folder part of the page, then the file part while the page has room, then at the top the collections.
5. For the files of the page that were read: the live counts of `symbols`, `passages` and `figures`, by index.

The page query for folders. The one for files is the same without `s`, and with the reading edge, found by `_from`:

```aql
FOR d IN home_folders FILTER d.parent == @folder
  FILTER d.name >= @name FILTER d.name > @name OR d._key > @key   // only with a cursor
  LET s = DOCUMENT(CONCAT("hades_nav_groups/", @summary, "_", d._key))
  FILTER LENGTH(FOR x IN @states FILTER s.counts.state[x] > 0 RETURN 1) > 0   // only with `state`
  SORT d.name, d._key LIMIT @n
  RETURN {...}
```

The two lines about the cursor are both needed. ArangoDB can compare two different names as neither smaller nor larger, and then the key decides. `@n` is one more than the room left. The sort keeps `@n` rows, so its memory does not grow with the folder. Its time does: it reads each row directly in the folder.

**The reply** has the shape of the design's section 5.3, less its links:

| Field | Value |
| --- | --- |
| `database`, `grouping` | the name, and `map` |
| `summary` | `{revision, computed_at, stale}`, or `{missing: true}`. `reason` is added when the map has too many folders: `the map holds {n} folders, and a summary is made of at most 500000` |
| `group` | `id` (`top` at the top), `kind`, `name`, `place`, `counts`, and `closed` for a closed folder |
| `groups` | each id of `place`, with its name |
| a folder child | `id`, `kind: "folder"`, `name`, `counts`. `closed` with the reason and no counts when closed. `present: false` when gone |
| a file child | `id`, `kind: "file"`, `name`, `state`, `route`, `size`, `mtime`. `link: true` for a link. `reading` and `counts` when it was read |
| a collection child, at the top | `id` (the name), `kind: "collection"`, `name`, `counts: {"rows": n}` |
| `children_total` | live, and after `state` |
| `order` | `folders, then files, each by name`. At the top: `folders, then files, then collections, each by name` |
| `more` | a cursor or null |

At the top, a collection of `HELD_ELSEWHERE` is not a child, and neither is an empty one. `documents` and `codebase_files` show the number in `outside`. Without a summary they show with no count when the collection holds rows. With `state`, no collection is a child.

`stale` is true when `mark` differs from `made_mark`, or the map revision from `map_revision`, or any watched count from `rows`. `wants_pass` is true when the summary is stale or missing, unless `refused` was written for this same `mark` and `map_revision`, or the summary collections do not exist.

- [ ] **Step 1: Write the failing tests** in `tests/nav_overview.rs`:

- `overview_gives_the_known_counts_at_each_of_three_levels` (isolated test 1): the map of Task 3's first test. At the top, in a folder and in its sub-folder, `counts`, `children` with their order, `children_total` and `place` equal literals.
- `a_folder_of_1200_files_pages_in_name_order_in_three_calls` (isolated test 2): `limit: 500`. Pages of 500, 500 and 200, each name once, `more` null at the end.
- `names_that_sort_as_equal_page_once_each`: `a`, `"a\u{1}"`, `"a\u{2}"`, `A`, `a b`, `"\u{e9}"`, `"e\u{301}"` with `limit: 1`. Seven pages, seven keys.
- `a_page_goes_on_after_its_last_row_was_removed`: the row the cursor names is deleted between two calls. No other row is lost or repeated.
- `a_moved_folder_is_stale_until_the_next_pass` (isolated test 3): after the move `stale` is true and the counts are the old ones. After `remake` it is false, and the counts equal a direct count.
- `a_change_without_a_mark_reads_as_stale`: a file row, and in a second case a chunk row, inserted straight into ArangoDB.
- `with_no_summary_the_top_lists_folders_without_counts` (isolated test 4): `summary` is `{"missing": true}`, no child has `counts`, `wants_pass` is true.
- `a_new_folder_has_no_counts_and_the_reply_says_stale`.
- `state_keeps_files_and_the_folders_that_hold_them`, with `children_total` to match, and `state_without_a_summary_is_refused`.
- `a_closed_folder_shows_its_reason_and_no_counts`, and opening it gives no children.
- `the_top_shows_collections_outside_the_map`: `notes_nodes` with 2 rows, `documents` with its one outside row. Not `chunks`, `hades_schema`, `home_choices` or an empty collection.
- `a_folder_that_does_not_reach_home_is_refused`: a ring of two, and a chain past the limit. The call ends within five seconds.
- `the_map_without_the_summary_collections_still_lists`: `wants_pass` is false.
- `a_map_with_too_many_folders_says_so`: `refused` is written by hand.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --test nav_overview --no-run`. Expected: a compile error.
- [ ] **Step 3: Write `overview.rs`**
- [ ] **Step 4: Run them.** The same command compiles. CI: `python3 scripts/test_isolated_database.py --docker --contract nav_overview`. Expected: every test passes.
- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/nav crates/hades-core/src/home/mod.rs crates/hades-core/tests/nav_overview.rs
git commit -m "Read one folder of the map with its stored counts (g11, s55)"
```

---

### Task 5: The read of a file, a collection, and a database with no map

**Waits on:** Task 4. **Proof:** local for one test, CI for the rest.

**Files:**
- Modify: `crates/hades-core/src/nav/overview.rs`, `crates/hades-core/tests/nav_overview.rs`

**Interfaces:**
- Consumes: Task 4. The graph list of ArangoDB (`gharial`), read as `db_graph_list` reads it (`dispatch.rs:3602`) and through a client with a response limit of 1 MiB.
- Produces: no new name. `overview` answers every group.

| Group | Children, in order | `order` |
| --- | --- | --- |
| A file read as code | `codebase_symbols` with its `file_key`, by `start_line`, then key: `{id, kind: "symbol", name, symbol_kind, line}` | `symbols by line` |
| A file read as a document | `chunks` with its `parent_key`, by `chunk_index`: `{id, kind: "passage", index}`. Then `figures`, by `page_no`: `{id, kind: "figure", name, page}` | `passages in order, then figures by page` |
| A collection | its rows by key: `{id, kind: "row", name}` | `rows by key` |
| The top with no map | each collection that `may_be_group`, by name, empty ones too: `{id, kind: "collection", name, counts: {"rows": n}}` | `collections by name` |

- `name` of a symbol, a figure and a row is cut to 200 characters by the query, so no body crosses the wire. A figure's is its `caption`. A row's is the first text among `name`, `title`, `label` and `caption`, else its key.
- No text of a passage is returned. `db_get` returns it.
- With no map, `grouping` is `collection`, `summary` is absent and `wants_pass` is false. All counts are live.
- `links`, only at the top with no map: `{relation, from_groups, to_groups, count}` for each edge collection that a named graph defines, largest count first, then by name. One relation in two graphs is one entry with both lists joined. `links_total` is the full number. A `home_` or `hades_` relation is not listed.
- A page of `documents` or `codebase_files` in a database with a map keeps only rows that no reading edge ends at. The query takes at most `SCAN_ROWS` keys after the cursor. When it took that many, `more` names the last key it looked at, even if the page is short or empty.
- `children_total` of such a group is the number in `outside`, and it is absent without a summary.
- The group's own `place` is `["top"]` for a collection. For a file it is its folders.

- [ ] **Step 1: Write the failing tests**

Local, in `nav::overview::tests`: `no_read_of_nav_is_unlimited`. The text of `overview.rs`, `pass.rs` and `mark.rs`, each before its test module, holds no `query::query(` and no `list_collections(pool`. Every `query_single(` in it is given `ExecutionTarget::Writer`. Fails when a read is written the easy way.

CI, in `tests/nav_overview.rs`:

- `a_database_with_no_map_is_grouped_by_collection` (isolated test 5): the code layer, `notes_nodes` and one authored graph. Children, counts, `links` in order and `links_total` equal literals. A row added afterwards is in the next call's count.
- `a_schema_with_no_map_rows_is_grouped_by_collection`: `home.yaml` applied and nothing mapped.
- `link_limit_cuts_the_relations_and_keeps_the_total`.
- `a_code_file_holds_its_symbols_by_line`, paged with `limit: 2` over five symbols, two on one line.
- `a_document_holds_passages_then_figures`: the page break falls between the two kinds.
- `a_file_that_was_not_read_is_refused`, with the text of Task 2.
- `collection_keys_of_every_shape_page_once`: keys `a`, `B`, `Z1`, `_x`, `a-b`, `a_b`, `10`, `9`, with `limit: 1`. If this fails because the key index and the text order differ, sort and filter on `CONCAT(d._key, "")`, which no index serves, and say so in the commit message.
- `a_scan_that_finds_nothing_still_goes_on`: 6,000 documents that were read and one that was not, last by key. The first page is empty and has `more`. The second has the one row.
- `bookkeeping_and_vector_collections_are_refused_as_groups`: `hades_schema`, `embeddings`, `home_files`, `codebase_defines_edges` and `nothing_here` give the same text.
- `a_long_title_is_cut_by_the_server`: a title of 10,000 characters gives a name of 200.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --test nav_overview --no-run && cargo test -p hades-core --lib nav::`. Expected: the new local test passes only when Task 4 kept its rule. The database tests fail in CI until Step 3.
- [ ] **Step 3: Write the four kinds**
- [ ] **Step 4: Run them.** The same command passes. CI: `python3 scripts/test_isolated_database.py --docker --contract nav_overview`.
- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/nav crates/hades-core/tests/nav_overview.rs
git commit -m "Open a read file, a collection and a database without a map (g11, s55)"
```

---

### Task 6: When a pass runs

**Waits on:** Task 3. **Proof:** local for the timing, CI for one.

**Files:**
- Create: `crates/hades-core/src/nav/runner.rs`
- Modify: `crates/hades-core/src/nav/mod.rs`, `crates/hades-core/tests/nav_overview.rs`. Task 5's test `no_read_of_nav_is_unlimited` gains `runner.rs`

**Interfaces:**
- Consumes: `quiet_left` (Task 1), `remake` and `PassOutcome` (Task 3).
- Produces:

```rust
#[derive(Clone, Copy)]
pub struct Timing { pub quiet: Duration, pub gap: Duration, pub failed_gap: Duration }
impl Default for Timing { /* 30 s, 30 s, 60 s */ }
pub struct Runner { /* the databases it works for, and one permit */ }
impl Runner {
    pub fn new(timing: Timing) -> Self;
    /// A map write by this process was committed. Returns at once.
    pub fn after_write(&self, pool: &ArangoPool);
    /// A read found the summary old or missing. Returns at once.
    pub fn after_read(&self, pool: &ArangoPool);
}
/// The daemon's own.
pub fn runner() -> &'static Runner;
```

The rules:

- There is at most one background task for each database. A call while one is there does nothing, except that a write is remembered for one more round.
- After a write the task sleeps for `quiet` first. Then, and after a read at once, it asks `quiet_left` and sleeps for what is left, until nothing is. So a mapper that sends batches for ten minutes gets one pass, 30 seconds after its last batch.
- It then waits for the one permit of the daemon and calls `remake` with the caller's own pool. That is the account that owns the database (design, 5.2).
- `MapChanged` starts the round again. After five of them the task ends. The next write or read starts another.
- Two passes for one database start at least `gap` apart, and after an error `failed_gap`. A viewer that reads every second cannot start a pass every second.
- `Busy`, `TooManyFolders` and an error end the task. An error is logged at `warn` with the database name and the error, and no row content.
- The task keeps nothing after it ends but the time of its end, one entry for each database that the daemon serves.
- A restart of the daemon forgets a waiting pass. The next read by a client with its own account finds the summary old and starts one.

- [ ] **Step 1: Write the failing tests** in `nav::runner::tests`, with `tokio::time::pause` and a private seam: `Runner` calls a `Remake` trait whose test version counts and returns a scripted outcome.

- `ten_writes_in_ten_seconds_give_one_pass_30_seconds_after_the_last`.
- `a_read_starts_a_pass_at_once_when_writes_are_quiet`, and `a_read_during_writes_waits_for_them`.
- `a_hundred_reads_give_one_pass`.
- `a_changed_map_is_tried_five_times`.
- `a_failed_pass_is_not_tried_again_for_60_seconds`.
- `two_databases_never_pass_at_the_same_time`.
- `the_defaults_are_30_30_and_60_seconds`.

CI: `a_write_is_followed_by_a_summary`: a `Runner` with a quiet time of one second. After `home::apply` and `after_write`, the head's `current` is set within ten seconds.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib nav::runner`. Expected: a compile error.
- [ ] **Step 3: Write `runner.rs`**
- [ ] **Step 4: Run them.** The same command. Expected: 8 passed. CI: the `nav_overview` contract.
- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/nav crates/hades-core/tests/nav_overview.rs
git commit -m "Remake the summary when map writes have settled (g11, s55)"
```

---

### Task 7: The command through dispatch, the service and the CLI

**Waits on:** Tasks 5 and 6. **Proof:** local.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (near `:926`, `:1155`, `:1481`, tests near `:8502` and `:10240`), `crates/hades-core/src/service.rs:270-276` and `:616-627`, `crates/hades-cli/src/commands/db.rs:317`, `crates/hades-cli/src/commands/db_graph.rs`, `crates/hades-cli/src/main.rs:1147`, `docs/daemon-protocol.md`

**Interfaces:**
- Consumes: `nav::overview`, `nav::OverviewParams`, `nav::runner`.
- Produces:

```rust
// dispatch.rs, in DaemonCommand
#[serde(rename = "db.graph.overview")]
DbGraphOverview(crate::nav::OverviewParams),
```

- The tier is `Agent`. It is a bounded read and the caller writes no query.
- The dispatch arm calls `nav::overview`. When the reply says `wants_pass` and the params say `starts_pass`, it calls `nav::runner().after_read(pool)`. It returns the reply either way and does not wait.
- `apply_transport_authority` sets `starts_pass` on the command: true when `policy.database_scope` is `Own(Some(_))`, else false. Task 10 adds the role.
- `handle_request_in_span` notes before dispatch whether the command is `HomeApply`. After a success it calls `nav::runner().after_write(pool)`.

| Caller | May call it | Its read starts a pass |
| --- | --- | --- |
| A client with its own account, `read` or `provision` | yes, in its own database only (s34) | yes |
| A client without an account | yes, in the databases the endpoint serves it | no |
| The daemon's local socket, and the CLI | yes | no. Neither is the account that owns the database |
| An agent's entry | yes, in its user's database only | no (Task 10) |

The CLI: `hades db graph overview [GROUP] [-n N] [--after CURSOR] [--link-limit N] [--state S,S]`. It prints the envelope as `run_neighbors` does.

- [ ] **Step 1: Write the failing tests**

- `dispatch.rs`: `the_overview_uses_its_wire_name_and_tier`. `{"command":"db.graph.overview","params":{}}` parses, is `Agent`, and serializes back without `starts_pass`.
- `service.rs`: `only_a_client_with_its_own_account_starts_a_pass`: `apply_transport_authority` under `own(Some("fixture"))` sets true. Under `own(None)`, `agent_only()` and `local_admin()` it sets false, also when the command was built with true.
- `service.rs`: `a_request_cannot_ask_for_a_pass`: a request with `"starts_pass": true` is refused with `UNKNOWN_COMMAND`, and the mock database saw no call.
- `service.rs`: `an_overview_refused_by_its_params_reads_nothing`: `limit: 501` gives `INVALID_PARAMS`, and the mock saw no call.
- `db.rs`: `db_graph_overview_parses`: the flags reach `OverviewParams`, and `--state mapped,gone` gives two values.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib overview`. Expected: a compile error.
- [ ] **Step 3: Write it.** `docs/daemon-protocol.md` gains the command: its params, the reply table of Tasks 4 and 5, the refusals of Task 2, the table above, and that a count can be old. The `CONFLICT` row at `:225` gains the two new cases.
- [ ] **Step 4: Run them.** Run: `cargo test -p hades-core --lib && cargo test -p hades-cli --bin hades`. Expected: all pass.
- [ ] **Step 5: Commit**

```bash
git add crates docs/daemon-protocol.md
git commit -m "Route db.graph.overview, and let the owner's calls start a pass (g11, s55)"
```

---

### Task 8: The MCP tool `graph_overview`

**Waits on:** Task 7. **Proof:** local for the protocol tests. CI with logins on for one test.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (arguments after `DbOnlyArgs`' users near `:1257`, the tool after `graph_list` at `:1583`, the instructions' "Home map" paragraph, the counts at `:3515` and `:3897` and the sorted list of names), `mcp_protocol_tests.rs` (`:399`, `:440`, `:572`, `:587`), `testdata/mcp_tools_list.json`, `crates/hades-cli/tests/codebase_lifecycle.rs`, `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `DaemonCommand::DbGraphOverview`, `HadesMcpServer::run`, `db_field_doc!`.
- Produces: `GraphOverviewArgs { db, group, limit, after, link_limit, state }`. The tool count goes from 28 to 29.

The description:

> One group of a database and what it holds. With no `group`: the top of the database, which is the top folders and files of the home map and one group for each collection outside the map. A folder holds its folders, then its files, each by name. A file that was read holds its symbols by line, or its passages in order and then its figures. A collection holds its rows by key. Each folder carries counts of everything below it: folders, closed folders, bytes, files by state and by route, documents, code files, passages, symbols and figures. Those counts come from a stored summary, so the cost of a call follows the rows directly in the group and not what lies below it. The server makes the summary again about 30 seconds after changes to the map settle. A count can be a little old, and `summary.stale` is true then. `summary.missing` is true while no summary exists, and folders then carry no counts. Links between folders are not held. A database with no home map is grouped by collection, with live counts, and `links` gives the edge count of each relation, largest first. `children_total` is the full count and `more` is the cursor of the next page. A page can hold fewer than `limit` children and still carry `more`. `place` lists the groups above this one, top first, and `groups` names them. Refused: a `group` that is not a folder, a file that was read or a collection of this database, a `limit` or `link_limit` outside its range, and a cursor that was not given for this group.

The arguments:

| Argument | Text |
| --- | --- |
| `group` | `Id of a folder (home_folders/KEY) or of a file that was read (home_files/KEY), or a collection name. Omitted: the top of the database.` |
| `limit` | `Maximum children in the page, 1 to 500 (default 100)` |
| `after` | `The more value of the page before, for the same group` |
| `link_limit` | `Maximum relations in links, 1 to 200 (default 50)` |
| `state` | `States of a file to keep: mapped, current, drifted, gone. Folders that hold such a file are kept too, by the stored summary. Held for a folder and for the top of a home map.` |

Names of fields and values inside these texts are in backquotes in the code, as in the other tools.

The "Home map" paragraph of the server instructions gains one sentence: `graph_overview` returns one folder with counts of what lies below each of its folders.

- [ ] **Step 1: Write the failing tests**

- The counts become 29, `:399` becomes `> 29`, and the sorted list gains `graph_overview`.
- `graph_overview_reaches_the_dispatcher_with_its_arguments`: all five values arrive, and `starts_pass` in the arguments reaches no frame.
- `the_new_refusals_read_as_a_catalog` gains every text of Task 2's table, and the `reason` text of Task 4.
- `codebase_lifecycle.rs`: `account_wall_overview_over_mcp`, a new test beside `account_wall_over_mcp`, with the same setup. The runner's `--accounts` mode takes every test whose name starts `account_wall_`. The database of alpha gets `home.yaml` through `schema_apply::apply` with alpha's own client. Then (isolated test 8):
  - alpha maps one folder with one file. `graph_overview` at once lists the folder with `summary.missing`.
  - Within 75 seconds the summary exists, `stale` is false and the folder's `files` is 1. So the pass ran as alpha's account, since the daemon's login holds `none` there.
  - beta calls with `db` set to alpha's database, and is refused with `is not held for this client`.
  - beta calls with alpha's folder id and no `db`, and gets `NOT_FOUND` with `node not found: home_folders/{key}`.
  - beta's own top names no folder of alpha.
  - It ends with the secret check of `account_wall_over_mcp`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades commands::mcp_`. Expected: the count tests fail with 28 against 29.
- [ ] **Step 3: Add the tool, the texts, the fixture entry and the documents**

  - `docs/model-operation-vocabulary.md`: `graph_overview` in the tier tables. The coverage table gains `hades_nav_groups`, `hades_nav_links` with the route `graph_overview`, and the note that the second holds no row until s56. The status of the first is ROUTE and of the second NO ROUTE. The map's row and the row of `documents` name the tool.
  - `docs/mcp-deployment.md`: the tool table. Under "The home map": the schema file is applied again to a database that has a map, with `--force`, so that its summary can be made. Until then folders list without counts.
  - `CHANGELOG.md`: one entry under "Added".

- [ ] **Step 4: Run them.** The same command. Expected: all pass. Run: `cargo test -p hades-cli --test codebase_lifecycle --no-run`. CI: `python3 scripts/test_isolated_database.py --docker --accounts`.
- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli docs CHANGELOG.md
git commit -m "Add the graph_overview MCP tool (g11, s55)"
```

---

### Task 9: The generator and the scale run

**Waits on:** Task 4. **Proof:** local for the generator. CI for 20,000 files. A hand check for a million.

**Files:**
- Create: `scripts/make_home_map.py`, `scripts/tests/test_make_home_map.py`
- Modify: `crates/hades-core/tests/nav_overview.rs`, `scripts/test_isolated_database.py`, `scripts/tests/test_isolated_runner.py`, `.github/workflows/ci.yml` (after "Account wall contracts with logins on"), `docs/specs/workstation-specific-tests.md`

**Interfaces:**
- Produces: `python3 scripts/make_home_map.py --files N --out DIR`, and `python3 scripts/test_isolated_database.py --docker --nav-scale N`.

**The generator** makes rows from numbers. It opens no folder but `--out`, which must be new or empty. It writes line by line and holds no list of files. The same `N` gives the same bytes.

- `folders.jsonl`, `files.jsonl`, `contains.jsonl`, `readings.jsonl`, `documents.jsonl`, `chunks.jsonl`: rows as `home::apply` and ingest store them.
- `N * 15 / 100` folders, 25 of them at the top. Folder `i` past those lies in folder `(i - 25) / 8`. File `i` lies in folder `i` modulo the number of folders. A key is the first 32 hex characters of the SHA-256 of `folder {i}` or `file {i}`. One file in a hundred was read, at most 10,000, with two passages each.
- `expected.json`: the counts of the top and of each top folder, worked out by the generator itself.

**The mode.** The runner starts its own private server, as in every mode. It checks that `/tmp` has 4 KiB free for each file, before it starts anything, and stops with `the scale run needs {n} GiB free under /tmp and {m} are free`. It runs the generator into its own folder and passes that folder as `HADES_NAV_MAP_DIR`. Then it runs the ignored test `overview_at_scale` with `require_passed=True`.

**The test** loads the files in chunks of 5,000 rows through `crud::insert_documents`, runs one `remake`, then calls `overview` for the top 20 times. It prints the seconds of the load, the pass and each call, the peak memory of the pass, and the bytes of the reply. It reads the peak from `VmHWM` in `/proc/self/status`, after it wrote `5` to `/proc/self/clear_refs`.

**The pass line,** each an assertion:

| What | Line |
| --- | --- |
| The slowest of the 20 calls, the first one included | under 1.0 second |
| The reply | under 100,000 bytes |
| The counts of the top and of its 25 folders | equal `expected.json` |
| `summary.stale` | false |
| The peak memory of the pass, over what the process held before it | under 128 MiB: the bound of 112 MiB and room for the allocator |

**Where it runs:**

| Run | Where | Time allowed |
| --- | --- | --- |
| 20,000 files | CI, one new step: `python3 scripts/test_isolated_database.py --docker --nav-scale 20000 --command-timeout 300` | 5 minutes, inside the job's 30 (`ci.yml:168`) |
| 1,000,000 files | By hand on the backend host: `python3 scripts/test_isolated_database.py --docker --nav-scale 1000000 --command-timeout 3600` | an hour |

A million rows do not go into CI. The contracts share one command with a limit of 900 seconds (`test_isolated_database.py:108`, `:436`), and the private server has one processor and 1 GiB. So the CI run proves the script, the counts and the bounds at 20,000 files. **It does not prove the million-file line. That line is proven only by the hand check, and the pull request says whether it was run.** The hand check makes and removes its own server. It reaches no database of the host.

- [ ] **Step 1: Write the failing tests**

`test_make_home_map.py`: `test_the_counts_match_the_rows` adds up the rows of 2,000 files by walking `parent` and compares with `expected.json`. `test_two_runs_are_equal`. `test_a_folder_that_is_not_empty_is_refused`. `test_every_key_is_32_hex`.

`test_isolated_runner.py`: `test_the_scale_run_stops_when_tmp_is_too_small`, with `shutil.disk_usage` replaced. No process was started.

- [ ] **Step 2: See them fail.** Run: `python3 -m unittest discover -s scripts/tests -p 'test_make_home_map.py' -v`. Expected: the script is missing.
- [ ] **Step 3: Write the script, the mode, the test and the CI step.** `docs/specs/workstation-specific-tests.md` gains both runs and the pass line.
- [ ] **Step 4: Run them.** Run the same command, `python3 -m unittest discover -s scripts/tests -p 'test_isolated_runner.py' -v`, and `cargo test -p hades-core --test nav_overview --no-run`. Expected: all pass, and it compiles.
- [ ] **Step 5: Commit**

```bash
git add scripts crates/hades-core/tests/nav_overview.rs .github/workflows/ci.yml docs/specs/workstation-specific-tests.md
git commit -m "Generate a home map and time the overview over it (g11, s55)"
```

---

### Task 10: An agent's entry reads and never starts a pass

**Waits on:** Task 8, and s39 merged. **Proof:** local for the policy. CI with logins on for the rest.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (`write_scope`), `crates/hades-core/src/command_table.rs` (`TABLE`), `crates/hades-core/src/service.rs` (`apply_transport_authority`), `crates/hades-cli/tests/codebase_lifecycle.rs`, the tool counts and lists of Task 8, `docs/mcp-deployment.md`, `docs/daemon-protocol.md`

**Interfaces:**
- Consumes, from s39: `CallerRole::Agent`, `ConnectionPolicy::role`, `WriteScope::None`, `service::workspace_gate_tests::{agent, person}`, and the clients file field `agent_of`.
- Produces: no new name.

- `starts_pass` is true only when the scope is `Own(Some(_))` **and** `policy.role` is not `CallerRole::Agent`.
- `DbGraphOverview` has the write scope `None`. A comment says why: the pass that a person's read can start is not part of the call, and an agent's read starts none.
- `TABLE` gains `("db.graph.overview", "{}", AccessTier::Agent, WriteScope::None)`.
- s39 adds tools of its own. The counts become its number and one more, and `mcp_tools_list.json` holds both.

- [ ] **Step 1: Write the failing tests**

- `service.rs`: `an_agents_read_starts_no_pass`: under `agent()` the stamp is false, under `person()` true, for commands that are equal in every other way. Fails when the role is not looked at.
- `every_command_has_a_row` and `each_row_is_what_the_code_says` (s39) fail until the row is there.
- `codebase_lifecycle.rs`: `account_wall_overview_with_an_agent` (isolated test 9). The clients are alpha and beta, each with an account, and `alpha-agent` with `agent_of: alpha`.
  1. alpha maps a folder. The test waits until the summary is there and not stale.
  2. alpha and `alpha-agent` make the same call. The two `data` values are equal.
  3. The test inserts one file row with alpha's own ArangoDB client, so no mark is left. It waits until 31 seconds have passed since the pass.
  4. `alpha-agent` calls three times over ten seconds. Each reply says `stale: true`. The head's `current`, `next` and `pass` are what they were. So no pass began.
  5. alpha calls once. Within 60 seconds `current` is a new number, and the next reply says `stale: false`.
  6. `alpha-agent` with `db` set to beta's database is refused with `is not held for this client`. With beta's folder id it gets `NOT_FOUND`.
  7. The secret check, with the agent's token in it.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib`. Expected: a compile error in `write_scope`, which has no catch-all arm.
- [ ] **Step 3: Write it.** `docs/mcp-deployment.md` says, where s39 lists what each kind of entry holds: an agent's entry reads the overview, and only its user's own calls bring an old summary up to date. Take the words "(Task 10)" of Task 7's table into `docs/daemon-protocol.md` as the plain rule.
- [ ] **Step 4: Run the gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: clean, and all pass. CI: `python3 scripts/test_isolated_database.py --docker --accounts` lists both `account_wall_overview_` tests as run.

- [ ] **Step 5: Commit**

```bash
git add crates docs
git commit -m "Keep an agent's read from starting a pass (g11, s55)"
```

---

## After the last task

- The million-file run of Task 9, on the backend host, when the owner says so. Its printed numbers go into the pull request.
- Nothing is deployed here. Step s58 applies `home.yaml` again to each user's database.

## Notes for the pull request

- **The hub title has two checks.** The first, known counts at three levels, runs in CI. The second, a million files, is a hand check. The pull request gives its numbers, or says that it was not run.
- **Links between folders are not here.** They come with s56, in the same tool.
- **`CLAUDE.md`.** No line goes stale through this work. Critical rule 4 is one that s47 lists already.
- **For s56.** `nav/pass.rs` is where links are counted, and `LINKS` is declared and empty. `nav::mark_old` is the call for the other writers, and `nav::runner().after_write` starts the wait. A CLI ingest runs outside the daemon, so its mark is found by the next read. The tool text loses the sentence "Links between folders are not held".
- **For s58.** The `chosen` count, and the two `ro` lines in `AGENT_GRANTS`. The design's sample also shows a folder child's `choice`, which needs s48.
- **For s47's Task 10 and s35.** The schema file now makes eight collections beside the code layer, not five. A test that counts them changes.
- **For s51 (g10).** `figures` is in `home.yaml` with its lookup field.

## Not verified

- Nothing was built or run. The code was read at `2875902`, and s39 at `origin/feat/g8-step1-workspace-store` (`b2f267c`). s39's Tasks 5 to 7 are read from its plan, not from code.
- Every time in this plan. No query was timed. Whether a pass over a million files ends within 600 seconds on the private server is what the hand check shows.
- The memory sums are arithmetic from the sizes of the types.
- That a range over `_key` and a sort by `_key` use one order for keys in mixed case. `collection_keys_of_every_shape_page_once` shows it, and Task 5 names the way out.
- That the server keeps only `LIMIT` rows while it sorts. If it does not, a very large folder meets the 64 MiB limit and is refused by name.
- That `LENGTH()` of a whole collection inside a query is as cheap as its count call.
- That error 32 is what the server gives at `memoryLimit` in a streamed query. Task 4's reviewer checks the mapping.
- That 4 KiB for each file is enough room for the private server's data.
- How much of the CI job's 30 minutes is free today.
- That a managed workspace refuses the map collections in practice. It follows from `workspace_setup/database.rs:163` and `:194`.

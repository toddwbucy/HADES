# g12 Step 4: Ruling in Bulk, the Save Control and the File Drop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The person accepts or declines placement suggestions in groups. The workspace panel gains a Save control, a Placements filter and a file drop.

**Architecture:** A ruling is a new operation, `place`, on `workspace.decide`. It runs in one stream transaction that locks the suggestion rows and the workspace rows together. The page reaches it through one fixed route of the viewer. A file drop sends a name, a size and a time to the viewer process. That process finds the file in the mapped home folder and uploads it with the calls of s48.

**Tech Stack:** Rust 2024, serde, schemars, rmcp 3.x, axum, ArangoDB 3.12 stream transactions, plain JavaScript modules with Node's own test runner. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g12-saved-workspaces-design.md` on branch `docs/g12-saved-workspaces-design`, at `f4dca4f`. This plan builds its fourth build step (hub step s62) less the deploy: parts 6, 8 and 11, the counts of part 10, need 11, and the proof of the 30-day removal. The owner's picks are `suggest-only`, `same-node` and `note`.

**Not in this plan:** the deploy (see the last section), any change to how a suggestion is worked out, an edge written by a ruling, and an undo of an accept. A person takes back an accept with Remove in the panel.

## Where this plan differs from the design

| The design says | This plan does | Why |
|---|---|---|
| A drop chooses, uploads, starts the read, then adds the item (part 6) | It adds the item before the read starts | The placement pass then always sees which workspace the file was dropped into |
| Each file's drop starts its own read | One read starts after the last file of a drop, and names the files of that drop | A user has one read at a time, and a second one is refused as `busy` |
| "Nothing here is a new backend operation" (part 6) | `home_ingest` gains one optional argument, `files`: 1 to 20 row keys. s49 builds it | As s49 was planned, a read took every chosen file that waited. **The owner picked "Only the dropped files" on 2026-12-24.** A drop reads the files that were dropped and nothing else |
| The page sends the file | The page sends name, size and time. The viewer process opens the file itself | A browser gives a page no path. The bytes are on the same machine already |

## Before the first task

This branch was cut from g12 step 3 at `4cadb3c`, which held plans and no code of g12. Merge only `origin/` heads, after a `git fetch`. Where a step is on `main` by then, merge `main`.

| Merge | Before | It must hold |
|---|---|---|
| `origin/feat/g12-step3-placement-pass` | Task 1 | s59, s60 and s61, all tasks |
| `origin/feat/g8-step3-agent-account` | Task 5 | Its Tasks 1, 2 and 7 |
| `origin/feat/g9-step2-viewer-mcp` | Task 6 | s44, Tasks 6 to 9 |
| `origin/feat/g9-step3-hook-pairing` (s45) and `origin/feat/g10-step2-palettes-panel` (s52) | Task 6 | `Calls::commit`, and the panel |
| `origin/feat/g10-step4-review-while-reading` (s54), if it is built | Task 7 | The Proposals filter. Without it, a waiting save shows in s45's list |
| `origin/feat/g13-step2-own-folder-upload` and `origin/feat/g13-step3-read-chosen-set` | Task 9 | s48 Tasks 9 and 10, and s49 Tasks 5, 8 and 10 |

Tasks 1 to 5 need no page. Tasks 6 to 8 do not wait on g13. Tasks 9 and 10 do.

## Assumes from the step before

Check each row against the merged code before the task that uses it. Keep the behavior where a name differs.

| What this plan uses | From |
|---|---|
| `DecideOp`, `DecideRequest::check`, `invalid`, `check_workspace`, `MAX_REQUEST_BYTES` (256 KiB), `MAX_LIVE_ENTRIES` (5,000) in `workspace/model.rs` | g8 step 2 |
| `Operation`, `Prepared`, `Call`, `Tx`, `transact`, `held_items`, `plan_add`, `finish` in `workspace/store.rs` (`:110`, `:149`, `:155`, `:628`, `:573`, `:794`, `:1100`, `:914` at `b514904`) | g8 step 2 |
| `tier_refusal` (`service.rs:404`). `WorkspaceDecide` has the tier `Commit` (`dispatch.rs:1187`) | g8 step 2 |
| `Workspace::touch()`, `content_seq`, `changed_since_save`, `WorkspaceDraft { sequence, held }`, the commit receipt with `member_count`, `not_linked`, `not_linked_count` | s59, Tasks 1 to 6 |
| `vector_state` and `vector_reason` on the receipt and on `saved` | s60 |
| `PLACEMENTS`, `PASS_WRITES`, the row, `ReadOp::Placements`, `PlacementFilter`, `leave_out`, the write scan of `the_pass_writes_only_the_named_collections` | s61, Tasks 1, 2, 4, 6 |
| `Calls<E>`, `Endpoint`, `CallError`, `BoundedJson`, `guard`, `calls.json`, `replies/`, `the_api_routes_are_exactly_these` | s44, Tasks 6 to 8 |
| `Calls::commit`, `POST /api/commit {proposal, revision}` | s45 |
| `hadesPanel.mount`, its filters, its three-second poll of the head, `request_id` made by the viewer for each press | s52, Tasks 7 to 9 |
| `router(calls, access, home)` and `--root` on `serve` | s51, Task 9 |
| `home_root`, `load_settings`, `walk`, `run`, `read_map`, `entries_by_key`, `open_entry`, `upload`, `MapBackend` | s47, s48 |
| `home_choose`, `home_put`, `home_ingest`, `ingest_status`, and their refusals `UPLOAD_REFUSED` and `READ_REFUSED` | s48, s49 |
| `files` of `home_ingest`, the reply `nothing_to_read` with a null `job_id`, `not_read` with its seven reasons, and `failed` in the result of the job | s49, Tasks 1, 5 and 8 |

## The bounds

| Bound | Value | Past it |
|---|---|---|
| Pairs in one `place` call | 1 to 500 | Refused before any query |
| Different workspaces in one call | 50 | Refused before any query. A decline by job stops there and says what is `left` |
| `document` | 1 to 254 bytes of ArangoDB's key characters, no slash | Refused before any query |
| `workspace` | 16 hexadecimal characters | Refused before any query |
| `job` | 32 hexadecimal characters | Refused before any query |
| `request_id`, `label` | 96 and 200 bytes, as g8 has them | Refused before any query |
| One request | 256 KiB, as g8 has it. 500 of the longest pairs take about 155 KB | Refused before any query |
| Live entries of a workspace | 5,000 | The whole call is refused and nothing is written |
| Rows read in one query of a ruling | 100 | Next query |
| Workspaces kept in a row's `accepted` list | 20 | The oldest leaves the list. The entry stays |
| One body from the page to `/api/place` | 192 KiB | 413 |
| Files in one drop | 20 | The page refuses the whole drop. Nothing is looked for, sent or added |
| Files in one read from the page | 20, the limit of `home_ingest` | The oldest 20 go first. The others keep waiting |
| A file name in a drop | 255 bytes | Refused, nothing is walked |
| Largest dropped file | The backend's limit, 256 MiB by default (s48). The viewer stops at 512 MiB, the most that setting accepts | Refused before a byte is sent |
| Drops at work in one viewer | 1, in a slot of its own beside the four of `Calls` | `VIEWER_BUSY` |
| Places shown when a file is in more than one | 10 | The page says there are more |

## What each act may write

This list is the contract. Task 2 puts the first two rows in the code as constants, and Tasks 2 and 5 compare the writes against it.

| Act | May write | Writes no |
|---|---|---|
| Accept | `hades_ws_workspaces`, `hades_ws_entries`, `hades_ws_events`, `hades_ws_placements` | node, edge or vector |
| Decline | `hades_ws_workspaces`, `hades_ws_events`, `hades_ws_placements` | entry, node, edge or vector |
| Save, the proposal | `hades_ws_workspaces`, `hades_ws_proposals`, `hades_ws_events` | node, edge or vector |
| Save, the commit | `saved_workspaces`, `saved_holds_edges`, `saved_workspace_embeddings`, `hades_ws_workspaces`, `hades_ws_proposals`, `hades_ws_events` | entry or suggestion |
| The placement pass | `hades_ws_placements` (unchanged) | anything else |

**Accepting is not a commit to the graph.** An accepted document is an item of the workspace. It becomes an edge when the person saves.

## One call, one transaction, one answer for each pair

The design does not say what happens when one pair of a group fails. This plan does this:

- **A bad shape refuses the whole call,** before any query. So does a pair that is named twice.
- **A pair that no longer holds is reported and skipped.** The list on the page can be minutes old. One purged document must not block the other 499.
- **A fault refuses the whole call and writes nothing.** That is a database error, a full workspace, or a write that ArangoDB refuses.

| Result for a pair | When | Written |
|---|---|---|
| `added` | The document is now an item | Entry, row, workspace, event |
| `held` | The workspace held it already, as `documents/K` or `home_files/K` | The row is marked accepted. No second entry |
| `declined` | The offer is closed | Row, workspace, event |
| `already_accepted`, `already_declined` | A repeat, or a decline after an accept | Nothing |
| `not_suggested` | A decline of a workspace that the row does not offer | Nothing |
| `no_suggestion` | No row, or its 30 days are over | Nothing |
| `no_document` | The document is gone | Nothing |
| `no_workspace`, `discarded` | An accept into a workspace that is gone or discarded | Nothing |

A decline works for a workspace that is discarded or gone. Only the row changes then.

**A repeat.** The same `request_id` with the same payload gives the first receipt again, and writes nothing. A new id with the same pairs gives `already_accepted` or `already_declined`. When a call changed no live workspace, no event holds its id. Its repeat is worked out again and gives the results of a repeat.

## Calls of mine

1. **One transaction, one result for each pair,** as above.
2. **An accept after a decline is allowed.** The person may change their mind. The key leaves `declined`. A decline after an accept changes nothing, because the item is there and Remove is the way to take it out.
3. **A decline moves the workspace's event count and not its content.** So `changed_since_save` stays false after a decline.
4. **One event for each workspace a call changed.** The first holds the whole request and answers a repeat. Each other one holds its own pairs only. Its key comes from the caller, the `request_id` and the workspace.
5. **A decline of everything in one job takes 500 pairs at a time** and returns `left`. The page sends the next call only on the next press.
6. **An agent can still add a document to a workspace with `workspace_add`.** g8 allows that. What it cannot do is rule on a suggestion or save. The person's save stays the only way into the graph.
7. **`workspace_add` takes `origin: "drop"` and refuses every other value.** `placement` is written by `place` alone.
8. **The drop routes do not each make one kind of tool call.** `POST /api/drop` runs a fixed list of calls, in a fixed order, with arguments the viewer makes. No tool name and no argument of a call comes from the page.
9. **A drop that adds a choice and is then refused takes that choice back.**
10. **A press starts a waiting read, and nothing else does.** After `busy` the page does not try again by itself.
11. **The count of open suggestions is asked for every 60 seconds** while the page is visible. The list is read only when a person opens the filter.

## Global Constraints

- Gates for every task, with `OPENSSL_LIB_DIR=/usr/lib/openssl-3` and `OPENSSL_INCLUDE_DIR=/usr/include/openssl-3` set: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --lib --bins`. For a page task also every Node test under `crates/hades-frontend/web/tests/`.
- Tests that need ArangoDB run in CI only, on databases made by `with_temp_db` or `with_temp_accounts`. No task touches a real database.
- No deliberately broken commit is pushed to see a test fail. Local runs show the failure.
- `hades-frontend` depends on no other HADES crate.
- Every route sits behind `guard`: the cookie, and the page key in `x-hades-page-key`. A write also needs `x-hades-workspace: 1`, the database header and a same-origin `Origin`. **There is no form post and no file body in this plan.** The drop is a JSON call that carries the same headers.
- Nothing rests on the page's port or address, or on browser storage that outlives a start of the viewer.
- Text from the endpoint reaches the page through `textContent` only.
- A value from a request reaches AQL only as a bind variable.
- Tool texts read as a catalog. They direct nobody.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`, in the same commit.
- Commit messages end with the two attribution lines of the session that builds.

## Review Focus

1. **A ruling that writes to the graph.** Pinned by `accept_writes_only_the_named_collections`, `decline_writes_only_the_named_collections` and `a_ruling_leaves_every_other_collection_as_it_was`.
2. **An agent that rules.** Pinned by `an_agents_place_is_refused_before_any_read` and, in CI, `arangodb_refuses_the_agent_account_a_ruling`.
3. **A pass and a ruling at the same time.** A lost decline would offer the pair again. Pinned by `a_pass_after_a_ruling_keeps_it` and `a_ruling_declares_the_suggestion_rows_exclusively`.
4. **A page that names a path.** Pinned by `a_drop_takes_no_path_from_the_page` and `a_file_in_a_private_folder_is_not_found`.
5. **An accept of more than the person saw.** Pinned by `a_group_accept_sends_only_the_rows_that_were_read`.
6. **A drop that reads another file.** Pinned by `a_read_always_names_its_files` and `a_read_names_the_dropped_files_alone`.

## File Structure

| File | Task | What changes |
|---|---|---|
| `crates/hades-core/src/workspace/model.rs` | 1, 3 | `DecideOp::Place`, `Pair`, `origin` on an item |
| `crates/hades-core/src/placement/ruling.rs` (new) | 2 | The plan of a ruling, pure, and the two write lists |
| `crates/hades-core/src/workspace/store.rs` | 2, 3 | The `place` arm of `Tx::apply`, the extra events |
| `crates/hades-core/src/placement/store.rs`, `read.rs` | 3 | `dropped_into`, unsaved holders, the counts |
| `crates/hades-core/src/dispatch.rs`, `service.rs` | 1 | Tests, and an arm where a match asks for one |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs` | 4 | `workspace_place`, `origin` on `workspace_add` |
| `crates/hades-core/tests/placement_ruling_db.rs` (new) | 2, 3, 5 | CI tests. Joins `DATABASE_CONTRACTS` in `scripts/test_isolated_database.py` |
| `crates/hades-core/tests/account_wall.rs`, `crates/hades-cli/tests/codebase_lifecycle.rs` | 5 | The walls, CI only |
| `crates/hades-frontend/src/calls.rs`, `server.rs` | 6, 9 | Calls and routes |
| `crates/hades-frontend/src/drop.rs` (new) | 9 | The drop |
| `crates/hades-frontend/src/map/upload.rs` | 9 | `send_one`, split out of `upload` |
| `crates/hades-frontend/web/panel.js`, `panel.css` | 7, 8, 10 | The three controls |
| `crates/hades-core/testdata/viewer/calls.json`, `replies/` | 6, 9 | The wire contract |
| `scripts/check_placement.py` | 3 | Prints the counts of rulings |
| `docs/` files, named in each task | 4, 7, 8, 10, 11 | |

**Every list that names collections.** This plan adds no collection. `workspace::COLLECTIONS`, `AGENT_GRANTS`, `AGENT_READ_GRANTS`, `is_data_owned` and `PASS_WRITES` stay as s61 leaves them. It adds two lists, `ACCEPT_WRITES` and `DECLINE_WRITES`.

---

### Task 1: The shape of a ruling, and who may send one

**Proof:** a bad ruling and an agent's ruling are both refused with no request to the database.

**Files:** modify `workspace/model.rs`, `dispatch.rs`, `service.rs` (tests), `docs/daemon-protocol.md`, `CHANGELOG.md`.

**Interfaces.** Consumes `DecideOp`, `DecideRequest::check`, `invalid`, `check_workspace`. Produces:

```rust
pub const MAX_PLACE_PAIRS: usize = 500;
pub const MAX_PLACE_WORKSPACES: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ruling { Accept, Decline }

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pair { pub document: String, pub workspace: String }

// a new variant of DecideOp, with the name "place"
Place { action: Ruling, #[serde(default)] pairs: Vec<Pair>, #[serde(default)] job: Option<String> }
```

The refusals, all `INVALID_PARAMS`, in this order:

| Case | Parameter | Text |
|---|---|---|
| Neither `pairs` nor `job` | `pairs` | `a ruling names 1 to 500 pairs, or a job to decline` |
| Both | `job` | `a ruling names pairs or a job, not both` |
| `job` with `accept` | `job` | `a job is declined as a whole. An accept names its pairs` |
| `job` has another shape | `job` | `a job id is 32 hexadecimal characters` |
| More than 500 pairs | `pairs` | `one call rules on at most 500 pairs. This call names 501` |
| `document` is empty, over 254 bytes, or holds another character | `pairs[3].document` | `a document key is 1 to 254 bytes of letters, digits and _-:.@()+,=;$!*'%` |
| `workspace` has another shape | `pairs[3].workspace` | The text `check_workspace` has |
| A pair twice | `pairs[7]` | `this pair is named twice` |
| More than 50 workspaces | `pairs` | `one call names at most 50 workspaces. This call names 51` |

`Operation::workspace()` returns `None` for `Place`. `workspace.decide` keeps its tier, so `tier_refusal` needs no new code. Its text for an agent is: `workspace place is held for the credential that owns database 'laptop'. This credential is an agent of 'laptop'.`

- [ ] **Step 1: Write the failing tests.** In `workspace::model::tests`:
  - `a_ruling_is_checked_before_any_query`: each row of the table, with its parameter and text. It fails when a check is taken out.
  - `five_hundred_of_the_longest_pairs_fit_one_request`: it passes `check`.
  - `a_ruling_refuses_an_unknown_field`: `{"action": "accept", "force": true}`.

  In `service.rs`, `workspace_gate_tests`:
  - `an_agents_place_is_refused_before_any_read`: through `handle_request` with `agent`. The code is that of the other refused commits, the text is the one above, and the mock saw no request. It fails when `WorkspaceDecide` drops to the `Agent` tier.
  - `a_persons_bad_place_reaches_no_database`.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib place`. Expected: a compile error.
- [ ] **Step 3: Write the shape.** Until Task 2 the arm in `Tx::apply` answers `HandlerError::ServiceError("place is not built")`.
- [ ] **Step 4: Run the gates.** Expected: PASS.
- [ ] **Step 5: Commit:** `Workspace: add the shape of a ruling on suggestions (g12 step 4)`

### Task 2: The ruling, in one transaction

**Proof:** an accept adds items and no edge, a decline adds nothing, and both write only what the list names.

**Files:** create `placement/ruling.rs`, `tests/placement_ruling_db.rs`. Modify `placement/mod.rs`, `workspace/store.rs`, `scripts/test_isolated_database.py`, `CHANGELOG.md`.

**Interfaces.** Consumes Task 1, `PLACEMENTS`, `held_items`, `plan_add`, `touch`, `seal`. Produces:

```rust
pub const ACCEPT_WRITES: [&str; 4] = [WORKSPACES, ENTRIES, EVENTS, PLACEMENTS];
pub const DECLINE_WRITES: [&str; 3] = [WORKSPACES, EVENTS, PLACEMENTS];

pub(crate) enum Outcome { Added, Held, Declined, AlreadyAccepted, AlreadyDeclined,
    NotSuggested, NoSuggestion, NoDocument, NoWorkspace, Discarded }
/// What the transaction read about one document.
pub(crate) struct Suggestion { pub document: String, pub job: String, pub exists: bool,
    pub workspaces: Vec<Value>, pub declined: Vec<String>, pub accepted: Vec<String> }
/// Pure. Rules on one pair and changes the suggestion in memory.
pub(crate) fn rule(row: Option<&mut Suggestion>, workspace: Option<&Workspace>, held: bool,
    pair: &Pair, action: Ruling, by: &Caller, at: &str) -> Outcome;
```

**The row after a ruling.** An offered workspace gets `state` `accepted` or `declined`, with `ruled_by` (the caller's name) and `ruled_at`. A declined key joins `declined`. An accept into a workspace that the row does not offer goes into a new list, `accepted`, of at most 20 keys. The row's own `state` becomes `ruled` when no workspace in it is `open`. `expires_at`, `made_at` and `job` never change.

**The entry of an accept** is an item with `target` `documents/K` and no excerpt. It also holds `origin: "placement"` and `job`. `added_by` is the person. s59 copies those fields into the edge at the save.

**The transaction.** `transact` already declares `hades_ws_workspaces`, `hades_ws_entries` and `hades_ws_events` as exclusive (`store.rs:597`). `Prepared.writes` adds `hades_ws_placements`, and `Prepared.reads` adds `documents`. A decline declares no `hades_ws_entries`. So give `Operation` a function that returns its write set, and make `transact` use it. ArangoDB then refuses any other write. The pass takes the suggestion rows exclusively too (s61), so the two run one after the other.

In order:

1. A repeat of the id returns its receipt.
2. For `job`: read the open rows of that job in key order, until 500 pairs or 50 workspaces.
3. Read the suggestion rows, 100 keys at a time, with a projection of the fields above. Leave out a row whose `expires_at` has passed. Check in the same query that the document exists.
4. Read each workspace once. Then ask `held_items` for `documents/K` and `home_files/K` of this call only.
5. Rule on each pair in the order sent.
6. Insert the entries. Update only the ruled fields of the rows, 100 at a time. Replace each changed workspace and insert its event. `touch()` runs first where an entry was added.

A database without `hades_ws_placements` cannot begin the transaction. The answer is `NOT_FOUND`: `this database holds no placement suggestions`.

The receipt:

```json
{"action": "accept", "changed": true, "added": 36, "held": 1, "declined": 0, "skipped": 3, "left": 0,
 "results": [{"document": "K", "workspace": "00000000000000a1", "result": "added", "entry": "00000000000000a1-7"}],
 "workspaces": [{"workspace": "00000000000000a1", "sequence": 12, "changed_since_save": true}]}
```

`left` is 0 unless the call named a job. `entry` is there for `added` and `held` only.

- [ ] **Step 1: Write the failing tests.** In `placement::ruling::tests`:
  - `each_result_of_the_table`: one case for each row of the result table, with the row that comes out.
  - `an_accept_after_a_decline_takes_the_key_off_the_list`.
  - `a_decline_after_an_accept_changes_nothing`.
  - `a_row_is_ruled_when_nothing_in_it_is_open`: with one of two workspaces ruled it stays `open`.
  - `the_accepted_list_keeps_the_newest_20`.

  In `workspace::store::tests`, on the mock:
  - `accept_writes_only_the_named_collections` and `decline_writes_only_the_named_collections`: s61's write scan over a full ruling. The set of names equals the constant, and is not empty.
  - `a_ruling_declares_the_suggestion_rows_exclusively`: the body of `transaction/begin`. It fails when the row lock becomes a read.
  - `a_second_workspace_gets_its_own_event`: two events, two keys, and only the first holds the whole request.
  - `a_full_workspace_refuses_the_whole_call`: one of two workspaces holds 4,999 entries and gets two. No insert was sent, and the transaction was aborted.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib ruling`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Add the CI tests** to `placement_ruling_db.rs`, and add `placement_ruling_db` to `DATABASE_CONTRACTS`:
  - `three_accepted_pairs_are_three_items_and_no_edge`: three entries with `origin` `placement`, no row in `saved_holds_edges`, and `changed_since_save` is true.
  - `a_ruling_leaves_every_other_collection_as_it_was`: count and checksum every collection before and after an accept, and again for a decline. Only the named ones differ.
  - `one_gone_document_does_not_stop_the_others`: 2 `added`, 1 `no_document`.
  - `the_same_request_twice_writes_once`, and `a_new_request_for_the_same_pairs_adds_nothing`.
  - `the_same_id_with_other_pairs_is_a_conflict`.
  - `a_job_of_600_pairs_is_declined_in_two_calls`: `left` is 100, then 0.
  - `a_pass_after_a_ruling_keeps_it`: decline, change the document's hash, place again. The declined workspace is not offered.
- [ ] **Step 5: Run the gates.** Expected: PASS. CI runs the new contract.
- [ ] **Step 6: Commit:** `Placement: rule on suggestions in one transaction (g12 step 4)`

### Task 3: Where an entry came from, and the counts of rulings

**Proof:** the pass knows which workspace a file was dropped into, and the summary counts what was accepted and declined.

**Files:** modify `workspace/model.rs`, `workspace/store.rs`, `placement/store.rs`, `placement/read.rs`, `tests/placement_ruling_db.rs`, `scripts/check_placement.py` and its test, `CHANGELOG.md`.

**Interfaces.** Produces:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin { Drop }
// NewEntry::Item gains
#[serde(default, skip_serializing_if = "Option::is_none")] origin: Option<Origin>
```

- `workspace_add` with `origin: "placement"` is refused by serde, which names `drop`. An add without `origin` stores no such field, so today's entries and request hashes stay as they are.
- An item that is held already keeps its fields. A drop on it changes nothing.
- The pass fills `dropped_into`. One query in each batch reads the live items on `home_files/K` with `origin` `drop` whose `added_by.role` is `person`. An agent's entry does not count. Several workspaces give the one with the oldest entry.
- `leave_out` grows. It also holds a workspace with a live item on `documents/K` or `home_files/K` that is not saved yet. The query asks only for the workspaces that would be offered, at most 10 for each document, through the index on `workspace`. No new index is made. `PASS_WRITES` does not change.
- The summary gains `open`, `accepted` and `declined` on each job, and `total` with the same three. They count pairs. Each workspace of a job gains `open`. The counts cover the rows that are held, so 30 days.
- With `workspace` and `state: "open"` together, a row comes back only while that workspace is open in it.
- `check_placement.py` prints the three counts for its job.

- [ ] **Step 1: Write the failing tests:** `an_origin_other_than_drop_is_refused_at_parse`. `an_add_without_an_origin_hashes_as_before`, against a hash written into the test. `the_pass_still_writes_only_its_collection` is s61's test and stays green. `the_counts_are_of_pairs` on the pure sum. In the script's test: `the_counts_of_rulings_are_printed`.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib`. Expected: FAIL.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Add the CI tests:**
  - `a_dropped_file_names_its_workspace_and_is_not_offered_it`.
  - `an_agents_drop_entry_is_not_trusted`: `dropped_into` is null.
  - `a_held_document_is_not_offered_before_its_save`.
  - `the_summary_counts_match_the_rulings`: 3 accepted, 2 declined, 1 open, and the sums over all rows agree.
  - `a_row_past_its_30_days_is_removed`: write a row whose `expires_at` is a minute ago, and one for next month. Poll every 3 seconds for at most 90. The first is gone and the second is there. ArangoDB looks about every 30 seconds.
- [ ] **Step 5: Run the gates and the script tests.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: record drops and count rulings (g12 step 4)`

### Task 4: The tool `workspace_place`

**Proof:** the tool list has one more tool, and its text reads as a catalog.

**Files:** modify `mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`.

The tool text:

> Accepts or declines placement suggestions, up to 500 pairs of a document and a workspace in one call. An accepted pair becomes an item of the workspace, marked as from placement. It becomes an edge of the graph at the next save of that workspace. A declined pair is not offered again while its suggestion is held. The answer has one result for each pair. Held for the credential that owns the database.

| Argument | Text |
|---|---|
| `request_id` | The text the other decide tools have |
| `action` | `accept or decline.` |
| `pairs` | `1 to 500 pairs. document is a document key, at most 254 bytes. workspace is a workspace id, 16 hexadecimal characters.` |
| `job` | `Declines the open suggestions of one ingest job, 500 pairs at a time. 32 hexadecimal characters. Not taken together with pairs, or with accept.` |
| `label` | The text the other tools have |

`workspace_add` gains `origin` on an item: `drop marks an item whose file was dropped on the page. No other value is taken.`

- [ ] **Step 1: Write the failing tests:** the count of tools goes up by one from what the merge holds. `workspace_place_maps_to_the_place_operation`: both forms, field by field. `the_ruling_refusals_read_as_a_catalog`: the texts of Task 1 go through `directive_phrases`. `every_agent_facing_text_reads_as_a_catalog_not_directions` covers the new tool text.
- [ ] **Step 2: Run** `cargo test -p hades-cli --bins mcp`. Expected: FAIL.
- [ ] **Step 3: Write the tool.** Make the tool list file again the way its test describes.
- [ ] **Step 4: Write the documents.** The vocabulary gains the row of `workspace_place` and the table "What each act may write". The protocol gains the operation, its receipt and the ten results. The deployment document lists the tool as the person's.
- [ ] **Step 5: Run the gates.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: add the workspace_place tool (g12 step 4)`

### Task 5: The walls, and accept to edge (CI only)

**Proof:** this is the build's own check of the hub step. A group is accepted, a save makes its members edges, and an agent's call of the same tool writes nothing.

**Files:** modify `tests/placement_ruling_db.rs`, `tests/account_wall.rs`, `crates/hades-cli/tests/codebase_lifecycle.rs`, `CHANGELOG.md`.

**All of these tests run in CI only.** They need ArangoDB, and the second and third need its logins on (`--accounts`).

- [ ] **Step 1: Write the tests.**
  - `an_accepted_group_becomes_edges_at_the_save`, in `placement_ruling_db.rs` with s59's `with_saved`: accept 3 pairs, and the workspace has 0 edges. Propose and commit the save. `saved_holds_edges` has 3 edges from the workspace's node to the 3 documents. Each edge's `item` holds `origin` `placement` and the job. The commit wrote only the collections of its row in the list. The embedder socket points into the test's own folder, so the save's `vector_state` is `absent` and nothing is called.
  - `arangodb_refuses_the_agent_account_a_ruling`, in `account_wall.rs`: `make_agent`, then `dispatch` a `place` on the agent's login. `dispatch` sits below the tier check, so only ArangoDB stands in the way. The call fails. The rows of `hades_ws_placements`, `hades_ws_entries`, `hades_ws_workspaces` and `hades_ws_events` are the same by count and checksum. Then the same call on the owner's login succeeds. Without that last part the test could pass on a broken fixture.
  - `account_wall_place_over_mcp`, in `codebase_lifecycle.rs`: two clients, `laptop` and `reader`, each with a database and one suggestion, and an agent of `laptop`.
    - The agent's `workspace_place` is refused with the text of Task 1. Every row stays as it was. Its `workspace_placements` answers.
    - `laptop` names `reader`'s database in `db`. It is refused, and `reader`'s rows do not change.
    - `laptop` sends `reader`'s document key and workspace id to its own database. The result is `no_suggestion`, and nothing is written in either.
    - `laptop` accepts its own pair, and the result is `added`.
- [ ] **Step 2: Check that they compile:** `cargo test --workspace --no-run`. Expected: no error.
- [ ] **Step 3: Run the gates.** Then CI runs the three. Expected: PASS.
- [ ] **Step 4: Commit:** `Placement: prove the walls around a ruling (g12 step 4)`

**What the ArangoDB wall holds and what it does not.** The agent account has read only on the suggestion rows and on the saved collections. So it cannot begin a ruling's transaction and cannot write an edge. It can write workspace entries, because g8 lets an agent add items.

### Task 6: The viewer's calls and routes (waits on s44, s45 and s52)

**Proof:** local, with the endpoint held in memory.

**Files:** modify `src/calls.rs`, `src/server.rs`, `testdata/viewer/calls.json`, `testdata/viewer/replies/` (`placements_summary`, `placements_rows`, `place`, `propose_save`, `commit_save`), `tests/viewer_replies.rs`, `CHANGELOG.md`.

**Interfaces.** Produces:

```rust
pub async fn placements(&self) -> Result<PlacementSummary, CallError>;
pub async fn placement_rows(&self, job: &str, workspace: Option<&str>, after: Option<&str>) -> Result<PlacementRows, CallError>;
pub async fn place(&self, action: Ruling, target: PlaceTarget) -> Result<Placed, CallError>;
pub async fn propose_save(&self, workspace: &str, sequence: u64) -> Result<Proposed, CallError>;
pub enum PlaceTarget { Pairs(Vec<Pair>), Job(String) }
pub struct Proposed { pub proposal: String, pub revision: u64, pub entry_count: u64 }
```

`Ruling` and `Pair` are the viewer's own types. The crate takes nothing from `hades-core`. `Head` gains `event_seq` if s52 has not kept it, `saved` and `changed_since_save`. `Entry` gains `origin`. The reply of `/api/commit` gains `member_count`, `not_linked`, `not_linked_count`, `vector_state` and `vector_reason`. They are null for another kind of draft.

| Route | Tool | Body or query |
|---|---|---|
| `GET /api/placements` | `workspace_placements` | none |
| `GET /api/placements/rows` | `workspace_placements` | `job`, `workspace`, `after`. State `open`, limit 200 |
| `POST /api/place` | `workspace_place` | `{action, pairs}` or `{action, job}`, at most 192 KiB |
| `POST /api/save` | `workspace_propose`, kind `workspace` | `{id, sequence}` |

The viewer checks each shape by the table of Task 1 before a call. It makes the `request_id` for each press, and sends no call twice.

- [ ] **Step 1: Write the failing tests.** In `calls::tests`: `the_calls_are_the_fixture` and `every_reply_file_is_read` cover the new files. `a_bad_ruling_sends_nothing`: 501 pairs, a key with a slash, a job with an accept. In `server::tests`: the two list tests gain the four routes. `no_route_runs_without_the_page_key`: each new route without `x-hades-page-key` is refused, and the endpoint recorded nothing. `a_write_needs_its_header_and_origin` gains the two writes. `a_place_body_over_its_limit_is_413`. `a_place_body_cannot_name_a_tool_or_a_database`: `{"action", "pairs", "tool", "db"}` is 400 and nothing is sent. In `hades-core`, `every_viewer_call_reaches_dispatch_as_written` covers the calls.
- [ ] **Step 2: Run** `cargo test -p hades-frontend --bin hades-viewer place`. Expected: a compile error.
- [ ] **Step 3: Write them.**
- [ ] **Step 4: Run the gates.** Also run `cargo tree -p hades-frontend -e normal,build,dev --prefix none`. Expected: the only line that starts with `hades-` is `hades-frontend`.
- [ ] **Step 5: Commit:** `Viewer: add the routes for a save and a ruling (g12 step 4)`

### Task 7: The Save control

**Proof:** one press saves the open workspace, and the head then says so.

**Files:** modify `web/panel.js`, `web/panel.css`, `web/tests/panel.test.cjs`, `docs/frontend-workspace.md`, `CHANGELOG.md`.

A press sends `/api/save` with the `event_seq` that is on the screen, then `/api/commit` with the proposal and revision that came back. So the person saves what they saw. The button is off while a save runs. It is also off when nothing changed and the vector is stored. It is on when the vector is absent, because a second save tries it again (s60).

| State | Line in the head | Button |
|---|---|---|
| Never saved | `Not saved yet` | `Save` |
| Saved, no change | `Saved on 2026-12-24. 12 linked.` | `Save`, off |
| Changed | `Changed since the last save` | `Save` |
| Saving | `Saving...` | `Save`, off |
| Some items have no edge | `Saved. 10 linked, 2 not linked.` with `Show` for the list | |
| No vector | `Saved. Search cannot find it by meaning yet: the embedder did not answer.` The part after the colon is `vector_reason` in plain words | `Save` |
| No workspace open | No line | No button |

The words for `vector_reason` come from one table in `panel.js`. A reason that is not in it shows as `the search part was not stored`.

| Refusal | Text |
|---|---|
| 409 or 412 on the first call | `This workspace changed while you looked at it. The list is up to date now. Look at it and save again.` |
| The second call fails | `The save waits under Proposals. It is not in the graph yet.` |
| 403 | `This credential cannot save a workspace.` |
| No answer | `The answer was lost. The list shows what is stored.` |

An agent's proposed save is a row under Proposals: `save, proposed by reader, acting for laptop`, with Commit and Decline. It has no Edit. In `hadesDraftForm` a `workspace` draft is not known, and s54's sentence stays.

- [ ] **Step 1: Write the failing tests** in `panel.test.cjs`: `each_state_of_a_save_has_its_line`. `a_save_sends_the_sequence_on_the_screen`: the poll brings a newer one while the press is handled, and the older one is sent. `a_save_that_stops_between_its_calls_says_where_it_is`. `an_unchanged_workspace_cannot_be_saved_again`. `an_absent_vector_leaves_the_button_on`. `a_name_with_markup_is_text`.
- [ ] **Step 2: Run** `node --test crates/hades-frontend/web/tests/panel.test.cjs`. Expected: FAIL.
- [ ] **Step 3: Write it.** The panel is one component, so both pages get it.
- [ ] **Step 4: Run every Node test and the gates.** Expected: PASS.
- [ ] **Step 5: Commit:** `Viewer: save a workspace from the panel (g12 step 4)`

### Task 8: The Placements filter

**Proof:** one press accepts a group, its rows leave the list, and nothing moves by itself.

**Files:** modify `web/panel.js`, `web/panel.css`, `web/tests/panel.test.cjs`, `docs/frontend-workspace.md`, `CHANGELOG.md`.

The filter `Placements` is the last one in the row. It shows every ingest job, whatever workspace is open. The head shows `37 suggestions`, and nothing at 0. That number is `total.open`. It is read at load, every 60 seconds while the page is visible, after a ruling, and when the filter opens.

```
Read of 2026-12-24, 40 documents                               [Decline all 41]
  Attention papers        37 suggestions        [Accept 37] [Decline 37]
    Lost in the Middle         near: Attention Is All You Need, 2 more
                               folder: papers      [Accept] [Decline]
  Retrieval notes          4 suggestions        [Accept 4] [Decline 4]
  3 documents are near nothing you hold.
```

- The summary draws the jobs and their groups. The rows of a group are read when the person opens it, 200 at a time, with `Show more`.
- **A group button sends only rows that were read onto the page.** An unopened group has `Open` and no Accept. When the group holds more than was read, the button counts what it sends: `Accept the 200 shown`. One call takes 500. Past that it says `Accept the first 500 of 1,240`.
- `Decline all 41` sends the job. It asks first: `Decline all 41 suggestions of this read?` with `Decline` and `Keep`. When `left` is over 0 the job stays, with the new count.
- A job shows its top 10 workspaces. `more_workspaces` over 0 adds the group `Other workspaces`. It reads the rows of the job with no workspace filter, and each row is ruled alone.
- A ruled row leaves the list. One that was skipped stays, with its reason. Focus goes to the next row. The list does not scroll.
- The controls are off while a ruling runs.

| Case | Text |
|---|---|
| Nothing suggested | `No suggestions. They appear after a read, for documents near a saved workspace.` |
| All of a group ruled | The group leaves. The line above the list says `36 added, 1 already there. Save Attention papers to link them.` |
| Declined | `37 declined. They are not offered again while the read is kept.` |
| `no_document` | `This document is gone.` |
| `no_suggestion` | `This suggestion is over.` |
| `no_workspace` | `This workspace is gone.` |
| `discarded` | `This workspace is discarded.` |
| `already_accepted`, `already_declined` | `Already accepted.` `Already declined.` |
| A full workspace | `This workspace is full. It holds at most 5,000 entries. Nothing was added.` |
| 403 | `This credential cannot rule on suggestions.` |
| No answer | `The answer was lost. The list shows what is stored.` The list is then read again |
| `truncated` | `There are more suggestions than this list counts.` |

- [ ] **Step 1: Write the failing tests:**
  - `a_group_accept_sends_only_the_rows_that_were_read`: the summary says 300 and 200 were read. One call, 200 pairs.
  - `one_press_is_one_call`: with 600 read rows, 500 pairs go and 100 stay.
  - `an_arrival_changes_the_count_and_not_the_list`: the count goes from 41 to 60, and the drawn rows and the scroll position stay.
  - `a_ruled_row_leaves_and_a_skipped_row_says_why`: one case for each result.
  - `a_whole_read_is_declined_only_after_the_question`.
  - `each_empty_state_and_refusal_has_its_sentence`.
  - `the_count_is_not_asked_for_while_the_page_is_hidden`.
  - `titles_and_folder_names_are_text`: a title with markup makes no element.
- [ ] **Step 2: Run** `node --test crates/hades-frontend/web/tests/panel.test.cjs`. Expected: FAIL.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run every Node test and the gates.** Expected: PASS.
- [ ] **Step 5: Commit:** `Viewer: rule on suggestions in the panel (g12 step 4)`

### Task 9: The drop in the viewer process (waits on s48, s49 and s51)

**Proof:** local, over a temporary home folder and an endpoint in memory. The drop finds the file, sends it by the calls of s48, and takes no path from the page.

**Files:** create `src/drop.rs`. Modify `src/map/upload.rs`, `src/calls.rs`, `src/server.rs`, `src/main.rs`, `testdata/viewer/calls.json`, `replies/`, `CHANGELOG.md`.

**Interfaces.** Consumes `home: Option<Arc<Path>>`, the map functions, Task 3's `origin`. Produces:

```rust
// map/upload.rs, split out of `upload`, which now calls it for each wanted row
pub(crate) enum Sent { Kept, Changed, Refused { reason: String, text: String } }
pub(crate) async fn send_one<B: MapBackend>(backend: &B, file: std::fs::File, row: &WantedRow,
    ask_first: bool, progress: &(dyn Fn(u64) + Sync)) -> anyhow::Result<Sent>;

// drop.rs
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct DropRequest { pub workspace: String, pub name: String, pub size: u64, pub modified: u64 } // ms
#[derive(Serialize, Clone)]
pub struct DropState { pub drop: String, pub name: String, pub step: Step, pub sent: u64, pub size: u64,
    pub places: Vec<String>, pub more_places: bool, pub code: Option<String>, pub entry: Option<String>,
    pub file: Option<String> }   // the row key of the file in `home_files`, set with `Added`
#[derive(Deserialize)] #[serde(deny_unknown_fields)]
pub struct ReadRequest { pub files: Vec<String> }   // 1 to 20 row keys
// calls.rs
pub async fn read_files(&self, files: &[String]) -> Result<ReadStart, CallError>;
pub struct ReadStart { pub job: Option<String>, pub not_read: Vec<NotRead> }   // no job: nothing to read
pub struct NotRead { pub file: String, pub reason: String }
#[serde(rename_all = "snake_case")]
pub enum Step { Looking, Choose, Sending, Added, Refused }
/// Files of the walk with this name, this size and this time, cut to milliseconds.
pub(crate) fn matches(walk: &Walk, name: &str, size: u64, modified: u64) -> Vec<usize>;
```

`WantedRow` stands for whatever s48 passes for one row of `home_list`. Keep its name.

| Route | Does |
|---|---|
| `POST /api/drop` | Takes a `DropRequest`, starts the work, answers `{"drop": id}` at once |
| `GET /api/drop?drop=` | The `DropState` from the viewer's memory. No tool call |
| `POST /api/drop/place` | `{drop, place}`. `place` is a number in the list of places |
| `POST /api/drop/read` | `{files}`, the row keys of dropped files. One `home_ingest` with exactly these `files`. Answers with the job and `not_read` |
| `GET /api/drop/read?job=` | One `ingest_status` |

**No route starts a read without `files`,** because that would read every chosen file that waits. The viewer refuses an empty list, more than 20, a key twice, and a key that is not 32 lowercase hexadecimal characters. It sends nothing then. A key is no path, and the backend looks it up in the person's own map only.

The upload can outlast the 75 seconds of a route. So it runs as a task of the viewer, and the page asks for its state each second. The last state stays until the next drop. A stopped viewer ends the drop, and the next drop of the same file starts over.

The steps, always in this order:

1. Refuse a bad name, a size over 512 MiB, or a viewer without a home folder. The tool calls start after this.
2. Load the settings, walk the home folder, and run the map pass of s47. Closed and private folders are not in the walk.
3. `matches`. None is `not_in_home`. One goes on. More is `Choose`, and the page shows up to 10 places as paths below the home folder.
4. If no choice covers the file, call `home_choose` with an include on the file's own node. If its own node is excluded, take that away first.
5. `open_entry`, then `send_one` with `ask_first`. The first `home_put` carries no bytes. So a file that is too large, or that is kept already, sends none.
6. `workspace_add` with the item `home_files/KEY` and `origin` `drop`. Then `Added`.

A refusal in step 5 takes back what step 4 changed. A refusal in step 6 leaves the uploaded file and its choice. The state then names the workspace refusal.

- [ ] **Step 1: Write the failing tests.** In `drop::tests`:
  - `a_drop_makes_the_named_calls_in_order`: the recorded tools are the fixed list, and no other.
  - `a_drop_takes_no_path_from_the_page`: names with `/`, `..`, a zero byte or 256 bytes are refused, and nothing was walked. A body with `path` is 400.
  - `a_file_in_a_private_folder_is_not_found`: the answer is the same as for a file that does not exist.
  - `a_file_with_another_time_is_not_a_match`, and `two_places_wait_for_a_choice`.
  - `a_file_swapped_after_the_choice_is_not_sent`: `Changed`, and no part went out.
  - `a_file_over_the_backends_limit_sends_no_byte`: the first call without `data` answers `too_large`, and the choice is taken back.
  - `a_covered_file_uses_no_choice`.
  - `the_item_is_added_before_any_read`: `home_ingest` is not in the recorded calls of a drop.
  - `an_added_drop_names_its_row_key`.
  - `a_read_always_names_its_files`: `{}`, `{"files": []}`, 21 keys, a key twice, a path and an extra field `older_than` are each 400, and nothing was sent. With two keys, one `home_ingest` holds these two and no other argument but `db`.
  - `a_reply_with_no_job_is_no_error`: `not_read` reaches the page with its reasons.
  - `a_second_drop_is_busy_and_the_other_routes_still_answer`.
  - `at_most_8_mib_of_a_file_is_held`: the largest part that was sent.

  In `map::upload::tests`: s48's tests stay green over `send_one`. In `server::tests`: the list tests gain the five routes, all behind the cookie, the page key and the write headers.
- [ ] **Step 2: Run** `cargo test -p hades-frontend --bin hades-viewer drop::`. Expected: a compile error.
- [ ] **Step 3: Write it.** The walk, the open and the hash run in `spawn_blocking`.
- [ ] **Step 4: Run the gates.** Expected: PASS.
- [ ] **Step 5: Commit:** `Viewer: find and upload a dropped file (g12 step 4)`

### Task 10: The drop on the page (waits on Task 9)

**Proof:** a dropped file shows as an item before its read ends, and each refusal has its sentence.

**Files:** modify `web/panel.js`, `web/panel.css`, `web/tests/panel.test.cjs`, `web/index.html` and `web/doc.html` where the page handles a drop, `docs/frontend-workspace.md`, `CHANGELOG.md`.

- The panel is the drop target. While a file is over it, it shows `Drop to add to Attention papers`. With no workspace open it shows `Open a workspace first`.
- **Dropping the file is the person's choice.** Nothing is looked at while the file is only held over the page. After the drop, the page reads the name, the size and the time. It never reads the bytes. The viewer opens the file after that.
- A drop anywhere else on the page does nothing. The browser must not leave the page for the file.
- Files of one drop go one after another. When the last is done and at least one was added, the page starts one read. **The read names the files of this drop that were added, and no other file is read.**
- **A drop of more than 20 files is refused whole.** The page does not take the first 20, because a person cannot see which those are.
- **When another read is running,** the dropped files keep waiting. Their items stay in the list with their mark, and the copies stay on the backend. `Start the read` sends the row keys of the same files again. When more than 20 wait after several drops, one press sends the oldest 20, and the button stays for the others.
- The list of waiting files is in the page's memory. After a reload, each item with `origin` `drop` has `Read this file` in its row. It sends the key in the item's target. A file that was read by then answers `current`, and nothing runs.
- The panel polls `ingest_status` through the viewer every 5 seconds while a read runs and the page is visible.

| Moment | Text |
|---|---|
| Looking | `Looking for paper.pdf in your home folder` |
| More than one place | `paper.pdf is in more than one place. Which one?` with a button for each, and `None of these` |
| More than 10 | `There are more places. Rename the file and drop it again.` |
| Sending | `Sending paper.pdf, 40 of 120 MB` with a bar |
| Added | The item row, with `waiting to be read` |
| Reading | `Reading paper.pdf`, or `Reading 3 files` |
| Read | The row loses its mark. `paper.pdf was read.` |
| Read, and this file is under `failed` of the job | `paper.pdf could not be read.` with `Start the read` |
| `not_read`, `current` | The row loses its mark. `paper.pdf was read already.` |
| `not_read`, `not_taken` or `unrouted` | `HADES does not read this kind of file.` |
| `not_read`, any other reason | `paper.pdf is not ready to be read. Drop it again.` |
| Read failed | `The read did not finish.` with `Start the read` |

| Refusal | Text |
|---|---|
| `not_in_home` | `paper.pdf is not in your mapped home folder. Move it there and drop it again.` |
| No home folder | `This viewer has no home folder, so it cannot take files.` |
| A folder | `Drop files, not folders.` |
| Over 20 files | `Drop at most 20 files at a time. None of these was added.` |
| `too_large`, and over 512 MiB | `paper.pdf is too large. The most is 256 MB.` The number comes from the backend. Without one: `paper.pdf is too large.` |
| `not_taken` | `HADES does not read this kind of file.` |
| `changed`, `hash_mismatch`, `gone` | `paper.pdf changed while it was sent. Drop it again.` |
| `quota` | `Your space on the backend is full.` |
| `no_space`, `unavailable`, `busy` | `The backend cannot take the file now. Drop it again later.` |
| `off` | `File upload is off on this backend.` |
| Too many choices | `Your list of chosen files is full. It holds at most 500.` |
| `READ_REFUSED` `busy` | `Another read is running. Your dropped files wait.` with `Start the read` |
| `READ_REFUSED`, any other | `The read did not start.` with `Start the read` |
| `VIEWER_BUSY` | `Another file is being sent. Drop this one after it.` |

- [ ] **Step 1: Write the failing tests:** `each_moment_and_refusal_has_its_sentence`. `a_drop_sends_no_bytes`: the body of `/api/drop` holds the four fields only, and the file object's `arrayBuffer`, `text` and `stream` were not called. `a_drop_outside_the_panel_does_not_leave_the_page`: `preventDefault` was called and nothing was sent. `three_files_start_one_read`. `a_read_names_the_dropped_files_alone`: three are dropped and one is refused. The read holds the two keys. `a_busy_read_leaves_the_files_waiting_and_a_press_names_the_same_ones`: nothing is sent between the answer and the press. `twenty_five_waiting_files_go_in_two_presses`. `twenty_one_files_are_refused_whole`: no request was sent. `a_dropped_item_can_be_read_after_a_reload`. `a_refused_file_does_not_stop_the_next`. `no_read_starts_when_nothing_was_added`. `a_folder_is_refused`. `the_item_shows_before_the_read_ends`.
- [ ] **Step 2: Run** `node --test crates/hades-frontend/web/tests/panel.test.cjs`. Expected: FAIL.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run every Node test and the gates.** Expected: PASS.
- [ ] **Step 5: Commit:** `Viewer: drop a file on a workspace (g12 step 4)`

### Task 11: The browser test, and the documents (waits on Tasks 1 to 10)

**Files:** modify `web/tests/browser-panel.cjs`, which s52 adds with `page.route` fixtures. Modify `docs/frontend-workspace.md`, `deploy/systemd/README.md`, `CHANGELOG.md`.

- [ ] **Step 1: Write the browser test,** run where s52 runs its own, with its fixtures:
  - Save is pressed, and the head reads `Saved on`.
  - Placements lists two jobs. One press accepts a group. Its rows leave, and one `/api/place` was sent.
  - A file is dropped. Its item is there while the read in the fixtures still runs. The read that was asked for named that file alone.
  - No request left the page's own origin.
- [ ] **Step 2: Read the documents once through.** `docs/frontend-workspace.md` has the three controls, what a drop reads and does not read, and the largest file. `deploy/systemd/README.md` says that `hades-viewer serve` needs `--root` for a drop.
- [ ] **Step 3: Run the gates, every Node test and the script tests.** Expected: PASS.
- [ ] **Step 4: Commit:** `Viewer: test the save, the ruling and the drop in a browser (g12 step 4)`

---

## After the last task

Hand checks for a person at a browser. No test covers them.

1. Is it clear that `Accept` does not put anything in the graph yet, and that `Save` does?
2. Do the near documents and the folder give enough to rule on a group without opening it?
3. Does a real file from the desktop's file manager match? Try Firefox and Chrome. Try one with a space and an accent in its name.
4. Does the drop target show early enough, on both pages?
5. Can a group be opened, read and accepted from the keyboard alone, with a visible focus?
6. Does a 200 MB file show steady progress, and does the rest of the page answer meanwhile?

## What later steps build on

- g11's s58 calls `workspace_add` for a collect. It sends no `origin`.
- Whoever sets the two floors for good reads the counts of rulings by job.
- A later undo of a ruling has the events it needs: each holds its pairs.

## Notes for the pull request

- `CLAUDE.md` says nothing about the `Commit` tier, the workspace collections or placement. Its list of tiers has four names. The owner edits that file.
- A dropped file that no choice covers uses one of the 500 choices of the map.
- A drop runs a map pass, so other changes in the home folder reach the map too. It reads no file but the dropped ones, by the owner's pick.
- The design says a drop needs nothing new on the backend. It needs `files` on `home_ingest`, which s49 builds.
- An agent can add items to a workspace, as g8 decided. The ruling and the save are the person's.

## Not verified

- Nothing was run for this plan. The names of functions in steps that are not built come from their plans.
- That the time a browser gives for a file equals the file's own time in whole milliseconds. A browser set to resist fingerprinting may round it. The file is then refused as not in the home folder. Hand check 3 looks at this.
- That ArangoDB answers 403 when the agent's login begins a transaction that names a read-only collection as exclusive. The CI test of Task 5 shows it.
- How long a ruling of 500 pairs over 50 workspaces takes. The transaction has 60 seconds.
- How long a map pass of a large home folder takes before a drop finds its file.
- The cost of the summary at 100,000 rows, each minute for an open page.

## The deploy

This plan does not build it. **Its runbook is a separate document, and it waits on the owner's pick of who types deploy commands.** The design gives what it must do and what it must check.

What it waits on: s42, s46 and s50. Then the laptop holds its credential, its agent's credential, its front end, a mapped home folder and a database with documents.

What it must do:

1. Put the new `hades` on the backend host and the new `hades-viewer` on the user's machine.
2. Bring the schema of each user's database that existed before up to date, so it has the three saved collections and the graph of saved workspaces.
3. Give each agent account its named reads of the saved collections and the suggestion rows, with s41's command that repairs grants.
4. Set the two floors once, from the check with real vectors, and write down the numbers.
5. Leave `Conveyance_KG` alone.

What it must check:

1. **With a check user, who is dropped afterwards.** Three workspaces with different purposes are saved. A search for each purpose lists the right one. The passages of a search are the same as with `workspace_limit: 0`.
2. The scored run of s17 gives the same score as before.
3. The corpus of the design's part 10 meets its bars: 36 of 40, 32 of 40, 38 of 40 and 32 of 40, and at most 2 of the 10 outside documents. The edges and the saved workspaces do not change. The embedder gets no call from the pass.
4. A job that takes `embeddings` past 2,000 vectors gives rows that say `answered_by: index`.
5. **The hub's check on the laptop, with the real user, last.** After a read of a chosen folder, Placements shows the groups. The owner accepts one group into a workspace and saves it with the Save control. `graph_neighbors` on its node returns the new members as edges. A search for its purpose lists it. The agent's call of `workspace_place` is refused.

The design names no way back. The runbook has to give one.

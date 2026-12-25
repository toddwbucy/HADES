# g11 step 4: collect, choosing and the graph lines of the packet. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** What the person selects on the map goes into the open workspace. The rows of a workspace wear marks on the map, and an entry leads back to its place there. A folder or file can be chosen for reading. The hook packet says which group is open and what is selected. This is hub step s58.

**Architecture:** One new read, `workspace_pointers`, gives the page the rows it has to mark. The summary of g11 gains one count, `chosen`, and both writers of choices mark it as old. The viewer gains three fixed routes. The page gains a selection of many nodes, and g10's panel gains one function that adds them. The packet's `graph` line becomes two lines.

**Tech Stack:** Rust 1.98.1, axum 0.8, AQL. Plain JavaScript with the vendored graphology and sigma 3.0.3. `node:test` and Chrome through s57's `chrome.cjs`. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-g11-graph-navigation-design.md` on branch `docs/g11-graph-navigation-design` at `ca721df`. Sections 5.5 to 5.8, item 4 of section 9, and isolated test 10 of section 8. "Design" below is that file.

**Not in this plan:**

- The deploy. The last section says what it must do and check.
- The control that opens a workspace from its node on the map. The design describes it in 5.6 and leaves it out of the build list of section 9. The nodes come with g12, and no step names the control yet.
- A new way to start a read. The mapper's command does that.
- Choosing with patterns, leaving a folder out, and choosing the whole home folder. The command `map choose` does these.

## Global Constraints

- Work in the worktree `g11-step4` on branch `feat/g11-step4-collect-choose`, cut from `feat/g11-step3-wide-view` at `3991836`.
- In every path of this plan, `src/`, `web/` and `tests/` are under `crates/hades-frontend/`. `core/` stands for `crates/hades-core/`, and `cli/` for `crates/hades-cli/`.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan. No broken commit is made to see a test fail.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. Each `cargo` line stands for one with `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3` in front. A task that touches `web/` also runs every Node test named in `.github/workflows/ci.yml`.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` or `with_temp_accounts`. No test starts a service on the machine or contacts a host. No test touches the database `Conveyance_KG`.
- `hades-frontend` depends on no other HADES crate, in tests too. The JSON files in `crates/hades-core/testdata/viewer/` are the contract.
- **Every route needs the cookie and the page key in its header.** Every write also needs `x-hades-workspace: 1` and the right Origin. These are s44's and s52's gates, and no route here has an exception.
- **No route passes a tool call through.** Each names its tool, and checks the type and length of each argument before the call.
- **The page never holds more than 600 nodes.** `Held` stays the only place that adds one.
- Nothing rests on the page's address, on its port, or on browser storage that outlives a start of the viewer.
- Text from the database reaches the page only through `textContent` or the canvas.
- Tool texts, refusals and packet lines state facts. `every_agent_facing_text_reads_as_a_catalog_not_directions` and `directive_phrases.json` are the gate.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`.

## Before the first task

1. Fetch. Merge the finished steps of the table, or `origin/main` when they have landed there.
2. Check each row of "What this step stands on" against the merged tree. A name that differs is changed in this plan's use, not in the earlier step.

| Step | What it brings | Tasks that wait on it |
| --- | --- | --- |
| s39, s41 (g8) | The workspace store, the grant list | 1, 4 |
| s48 (g13 build 2) | `home_choose` | 2, 3, 6 |
| s49 (g13 build 3) | `home_forget` | the second half of 3 |
| s55, s56 (g11) | The summary and its marks | 2, 3 |
| s44, s45 (g9) | The viewer's calls, the packet | 5, 6 |
| s52, s54 (g10) | The panel, the packet's other lines | 5 to 8 |
| s57 (g11) | The map page | 7 to 10 |

s48 and s49 are the g13 steps that build the two tools. s47 only makes the map.

## What this step stands on

| Name | From | Used in |
| --- | --- | --- |
| `ReadOp`, `ReadRequest::check`, `PAGE_DEFAULT` 100, `PAGE_MAX` 500, `MAX_ADD` 100, `MAX_LIVE_ENTRIES` 5,000, `fetch_or_empty`, `state()` | s39, `core/src/workspace/{model,store}.rs` | 1 |
| `add`: all or none in one transaction. Its receipt holds `entries: [{id, seq, added}]`. An item that is held and has no excerpt comes back with `added: false` | s39 | 6, 8 |
| `AGENT_GRANTS`, `AgentAccess`, `set_agent_grants`, `agent_grant_differences` | s41, `core/src/workspace/model.rs`, `cli/src/commands/user_arango.rs` | 4 |
| The row `("hades_schema", ReadOnly)` in that list | s54 Task 3 | 4 |
| `home::choose(pool, ChooseParams)`, `home::choices(pool) -> Choices`, `Choices::covers`, `not_taken` | s48, `core/src/home/` | 2, 3 |
| `home::forget(pool, ForgetParams)` with `dry_run` | s49 Task 7 | 3 |
| `nav::mark_old(pool)`, `nav::runner().after_write(pool)`, `pass::remake`, `Counts`, the head row and its `rows`, `with_nav` | s55, s56 | 2, 3 |
| `Calls<E>`, `CallError`, `split_id`, `calls.json`, `replies/`, `viewer_replies.rs` | s44 | 6 |
| `OpenView`, `Named`, `packet`, `quoted`, `id_and_name`, `own_name`, `MAX_PACKET_CHARS` | s45, s54 Task 1 | 5 |
| `hadesView.of`, `hadesPairing.viewChanged` | s54 Task 4 | 7 |
| `hadesPanel.mount`, `panel.{workspace, choose, held, onChange}`, `Calls::workspace*`, `request_id` as `viewer-` and 32 hex characters | s52 Tasks 7 to 9 | 6, 8 |
| `Held`, `target`, `HadesMapDraw`, `hadesMap.{view, places, onView, selectedItem, jump, refresh}`, the canvas layer `marks`, `chrome.cjs`, `map-world.cjs` | s57 | 7 to 10 |

## Who writes what

| The act | Tool and tier | Credential and account | An agent's entry |
| --- | --- | --- | --- |
| The person collects | `workspace_add`, workspace tier | The person's entry, the person's database account | May call the same tool. Its adds are recorded as this agent, acting for this user, and its own account writes them |
| The person makes a workspace first | `workspace_create`, workspace tier, as s52 has it | The same | May call it |
| The person chooses, or takes a choice back | `home_choose`, provisioning tier | The same. The entry must hold provisioning | Refused, before any read or write |
| The page reads the marks | `workspace_pointers`, agent tier | The same | May call it |
| The daemon marks the summary as old | No tool | The account that made the choice | Never, because an agent cannot choose |

A collect is a direct write and not a proposal, as the design says (5.6). A workspace is scratch space, and nothing in it is in the graph.

An entry of tier `read` belongs to a person who may collect and may not choose. The page shows the endpoint's own refusal then: `Agent session cannot invoke Provisioning-tier command on this endpoint`.

## The bounds

| What | Bound | Where it is enforced |
| --- | --- | --- |
| Rows in one collect | 1 to 100, after repeats are taken out | The page, then `Calls::collect`, then the store |
| Nodes selected at once | The nodes of the open level, so at most 600 | `map.js` |
| Body of a collect | 64 KiB. 100 ids of 511 bytes are about 52 KB, more than s52's 16 KiB | The route |
| Body of a choose | 1 KiB, one node | The route |
| Pointers in one page | 100 by default, 500 at most | `ReadRequest::check` |
| One pointer | about 620 bytes, so a full page is about 310 KB | The id bounds of s39 |
| Pages the panel reads for one change | 10, since a workspace holds at most 5,000 live entries | `panel.js` |
| Largest row a collect writes | s39's entry row with one pointer and no excerpt. One event for the whole call | The store |
| Largest row a choose writes | About 1.5 KiB, s48's | `home::choose` |
| Selected ids in the packet | 5, then `and {n} more` | `packet.rs` |
| Choices held by an overview or a pass | 12 MiB, s48's own bound | `home::choices` |

**How marks count toward the 600.** A mark is drawn on a node that the page already holds. It adds no node. A row of the workspace that is not on the screen adds nothing and is not fetched. "Show on the map" may add one node, and that goes through `Held.addMember`, which counts it.

**What a collect returns.**

| Case | What is written | What the page gets |
| --- | --- | --- |
| All are new | All, in one event | `added` with all the ids |
| Some are held | The others | `added` and `held` |
| All are held, a repeat | Nothing, and no event | `held` with all the ids |
| One row is not there, or the workspace would pass 5,000 | Nothing at all | The endpoint's refusal. The selection stays |
| The answer is lost | Not known | The page sends nothing again. It reads the workspace again |

So a collect is never half done.

## What a choose does

- **It writes** one row in `home_choices`: this node, the rule `include`, no pattern, the time and the name of the credential. Taking a choice back deletes the rows that this node has there. Nothing else in the map, in the graph or on disk changes.
- **It starts no read.** No job is made. The file stays `mapped, not read` until the mapper's command runs.
- **It marks the summary as old,** so the count `chosen` is made again.
- A file that was read keeps its reading when its choice is taken back. `home_forget` is what takes a reading away.

| The node | What the page shows | What the menu offers |
| --- | --- | --- |
| A folder with its own choice | `chosen for reading` | `Remove the choice` |
| A folder with a choice that has patterns | `chosen for reading, {n} patterns`, or `1 pattern` | `Remove the choice` |
| A folder below a chosen one, or partly chosen | `{n} of {m} files chosen` | `Choose for reading` |
| A folder that is left out by a choice | `left out of reading` | `Remove the choice` |
| A folder that holds both kinds | `chosen for reading, with a part left out` | `Remove the choice` |
| A file that a choice covers and that was not read | `chosen, not read yet` | By its own choice, as for a folder |
| The same, of a kind that no reading takes | `chosen, but this kind of file is not read` | The same |
| A closed or gone folder, a gone file | What s57 shows | Neither entry |
| A collection, a symbol or any other row | What s57 shows | Neither entry |

`{m}` is the folder's files less the gone ones. The menu offers `Choose for reading` only for a node with no choice of its own. A second `include` would replace the patterns that the person set with the command.

**Outside every ingest root.** This case does not exist on the map. A user with an account reads files only through the home map, and `ingest_start` by path is refused to them (s49). Every folder on the map is inside the home folder. The nearest cases are a closed folder and a collection outside the map, and the table has both.

## The words

Every text of this step. `{n}` has a comma at each thousand.

| Where | Text |
| --- | --- |
| Button beside the picture | `Collect` |
| Menu | `Collect`, `Choose for reading`, `Remove the choice` |
| Beside the button, more than one selected | `{n} selected` and the button `Clear` |
| Under the picture | `Click to select. Shift-click adds. Shift-drag draws a box. Double-click to open. Escape goes up.` |
| Nothing selected | `Select something first.` |
| All new | `{n} added to "{name}".` |
| Some held | `{n} added, {m} already there.` |
| All held | `Already there.` |
| More than 100 | `At most 100 at a time. {n} are selected.` |
| Refused | `Nothing was added.` and the endpoint's text |
| Refused for a row on the screen | `Nothing was added. {name} is not there any more.` |
| Answer lost | `The answer was lost. The list shows what is stored.` (s52's text) |
| A collection selected | `A collection cannot be collected. Open it and select its rows.` |
| A line that is only a count | `This line stands for {n} links. Show a node's links to collect one.` |
| Mark in the list | `collected`, `pinned`, `pinned, not seen yet` |
| Legend | `in the open workspace`, `pinned there` |
| Button on an entry of the panel | `Show on the map` |
| The entry's row is gone | `That row is not there any more.` |
| The entry has no place | s57's `This node has no place on the map.` |
| The entry is a link | `This is a link from {a} to {b}. Here is where it starts.` |
| After a choose | `{name} is chosen. The next read of the mapper takes it.` |
| After a removal | `The choice on {name} is removed. What was read stays.` |
| Choose refused | `Nothing was changed.` and the endpoint's text |
| Choices that cannot be read | `The choices cannot be shown: {reason}` |

**Packet lines,** in the place of s45's `graph` line, after `palette`:

```
graph region: home_folders/91bc "HADES", 4 groups and 3 nodes on screen
graph selection: codebase_symbols/abc123 "dispatch", codebase_symbols/77f0 "handle_request"
```

| Case | The line |
| --- | --- |
| The top | `graph region: top of laptop_kb` |
| A collection | `graph region: codebase_symbols, 0 groups and 100 nodes on screen` |
| One of each | `1 group and 1 node on screen` |
| More than five selected | the five, then `and 2 more` |
| Nothing selected | no selection line |
| No map open, as on the document page | neither line |

## The open choice on the tabs and the styling

The owner still picks whether the map page keeps its Outline and Glossary tabs and its styling controls (hub choice c-my28j35a). s57's plan takes both out. Three places here touch that pick.

| Place | If they go | If they stay |
| --- | --- | --- |
| The words `collected` and `pinned` in the list | On the rows of `In this group` | One function, `HadesMapWords.marks(node, held)`, writes them. The rows of each kept tab call it too |
| The marks on the picture | Shapes: a small flag for an item, a pin shape for a pin | The same. They use no fill color and no node size, so color by, size by and emphasis cannot hide them |
| The `Collect` button | Beside the picture | The same. It stands in neither area |

No task waits on the pick. If the tabs stay, Task 8 has one more test: a row in each kept tab shows its mark.

## Calls of mine

1. **A collect of more than 100 is refused, not cut.** Nothing is sent. The person sees the number and selects less. A silent first 100 would leave the person guessing which ones went in.
2. **The selection stays after a collect,** so the packet still names it and a refused collect can be tried again.
3. **A line gives the rows of all its links.** One line can stand for several edges between two nodes. Each edge is one item.
4. **A chosen folder shows its own choice at once and its count a little later.** The choice is read live. The count comes from the summary, and the header says that it is old until the pass is done.
5. **`chosen` also counts files of a kind that is never read.** The design says "files below that a choice covers". The file's own row says that it is not read.
6. **An agent account's named read on the two `hades_nav_` collections is set only where they exist.** ArangoDB refuses a grant on a collection that does not exist, and a database without `home.yaml` has neither. The account's `*` grant is `ro`, so it holds the same read when they come later. The next `agent sync` then sets the named one.
7. **`c` collects only where Escape goes up,** as s57 defines it. A `c` in a field or in the panel stays a letter or the panel's own key.

## Review Focus

| What could go wrong | The test that sees it |
| --- | --- |
| 1. A refused collect wrote some of its rows | `a_refused_collect_writes_nothing` (Task 6) and the wall test (Task 10) |
| 2. An agent's entry changes a choice | `an_agent_is_refused_home_choose_before_the_database` (Task 3), and the wall test |
| 3. Marks or a jump push the page over 600 | `marks add no node`, `a jump on a full page keeps the limit` (Task 8) |
| 4. A choice does not reach the count | `a_choice_marks_the_summary`, `a_forget_marks_the_summary` (Task 3) |
| 5. The packet leaks a path | `the_graph_lines_hold_no_path` (Task 5) |
| 6. A choose from the map wipes out patterns | `a node with a choice offers only its removal` (Task 9) |

## Lists that name collections

No collection is new. `home_choices` joins the rows that the head of the summary watches (Task 2). `hades_nav_groups` and `hades_nav_links` join `AGENT_GRANTS` (Task 4). The coverage table of `docs/model-operation-vocabulary.md` gains `workspace_pointers` on the rows of `hades_ws_entries` and `graph_overview` on the row of `home_choices`.

## File Structure

| File | Task | What it holds |
| --- | --- | --- |
| `core/src/workspace/{model,store}.rs` | 1, 4 | `ReadOp::Pointers`, `pointers()`, two grant rows |
| `cli/src/commands/mcp_server.rs` | 1, 2 | The tool, one tool text |
| `core/src/nav/{choices.rs (new),model,tree,pass,overview}.rs` | 2 | `chosen` |
| `core/src/home/{choose,forget}.rs`, `core/src/service.rs` | 3 | The marks |
| `cli/src/commands/user_arango.rs`, `core/src/test_support.rs` | 4 | The grants |
| `src/packet.rs`, `testdata/view/map.{json,txt}` (new) | 5 | The two lines |
| `src/calls.rs`, `src/server.rs`, `core/testdata/viewer/` | 6 | Three calls, three routes |
| `web/map-select.js` (new), `web/{map,map-draw,view}.js` | 7 | The selection |
| `web/{panel,map,map-draw,map-model}.js`, `web/doc.js` | 8 | Collect, marks, the way back |
| `web/{map,map-model}.js` | 9 | Choosing |
| `web/tests/browser-collect.test.cjs` (new), `cli/tests/codebase_lifecycle.rs`, `docs/` | 10 | The whole check |

---

### Task 1: `workspace_pointers`

A reviewer can accept this alone: one read gives every row that a workspace points at. **Waits on:** s39, s41. **Proof:** local for the shape. CI for the store.

**Files:**
- Modify: `core/src/workspace/model.rs`, `core/src/workspace/store.rs`, `cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, the tool list fixture, `core/tests/workspace_store.rs`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `ReadRequest::check`, `fetch_or_empty`, and the workspace check that `state()` makes.
- Produces, on the wire command `workspace.read`:

```rust
ReadOp::Pointers { workspace: String, after: Option<u64>, limit: Option<u32> }   // "op": "pointers"
```

```json
{"workspace": "00000000000000aa", "event_seq": 41,
 "pointers": [
   {"entry": "...", "seq": 3, "kind": "item", "target": "documents/paper-1"},
   {"entry": "...", "seq": 7, "kind": "pin", "target": "codebase_symbols/abc123", "seen": false}],
 "total": 2, "more": null}
```

The rules:

- Only live entries of the kinds `item` and `pin`. The kinds are named in the query, so a note, a highlight and any later kind stay out.
- The order is `seq`, oldest first. `more` is the last `seq` of a page that has a next one.
- One row for each entry. A row that is an item and a pin comes twice.
- The query returns these fields and no other. An excerpt or a note never leaves the database here.
- A discarded workspace answers as `workspace_state` does for it. An id that is no workspace is `NOT_FOUND`, the same way.

The tool takes `db`, `workspace`, `limit` and `after`. Its text:

> The rows that the live items and pins of one workspace point at, oldest first. Each names its entry, its kind and its target, and a pin says whether it was seen. Notes, highlights, excerpts and removed entries are left out. At most limit a call (default 100, most 500). total counts all of them, and more is the after value of the next page. Refused: an id that is not a workspace of this database.

The instructions paragraph on workspaces names it beside `workspace_state`.

- [ ] **Step 1: Write the failing tests.**

In `workspace::model::tests`:
- `pointers_has_the_page_bounds_of_the_other_reads`: 0 and 501 are refused with `InvalidLimit`, 500 passes, and no limit is 100.

In `core/tests/workspace_store.rs`, which CI runs:
- `pointers_page_with_no_repeat_and_no_gap`: 230 items, 20 pins of which 5 are seen, 10 notes, and 7 removed items. Pages of 100 hold 100, 100 and 43. Their entries in order equal the items and pins of the `state` pages. `total` is 243 on each page. Each pin has `seen`, and no item has the key. It fails when the query filters after its `LIMIT`.
- `an_entry_added_between_two_pages_comes_last`: it is on the last page, once.
- `a_pointer_page_holds_no_text`: an item with an excerpt and a pin with a note. The reply as text holds neither.
- `pointers_of_no_workspace`: the error is the one that `state` gives.

In `mcp_protocol_tests.rs`: the tool count goes up by one. `workspace_pointers_builds_its_command`. `a_person_and_its_agent_get_the_same_pointers_call`: both frames are equal, and both reach the dispatcher.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace::model`. Expected: no variant `Pointers`.
- [ ] **Step 3: Write it.** No new command, so `command_table.rs` keeps its rows and the tier stays `Agent`.
- [ ] **Step 4: Run the gates.** Expected: all pass. CI: `python3 scripts/test_isolated_database.py --docker --contract workspace_store`.
- [ ] **Step 5: Commit** with the message `Read the rows a workspace points at (g11, s58)`.

---

### Task 2: The overview says what is chosen

A reviewer can accept this alone: a chosen folder and the files below it say so in `graph_overview`. **Waits on:** s48 Tasks 1 and 2, s55, s56. **Proof:** local for the tree and the shapes. CI for the pass.

**Files:**
- Create: `core/src/nav/choices.rs`
- Modify: `core/src/nav/{mod,model,tree,pass,overview}.rs`, `core/src/home/{choice,mod}.rs` (visibility only), `core/tests/nav_overview.rs`, `core/testdata/viewer/replies/` (the overview reply), `mcp_server.rs` (the text of `graph_overview`), `docs/model-operation-vocabulary.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `home::choices`, `Choices::covers(file, name, above)`, `Choices::nodes`, `not_taken`. The last two become `pub(crate)`.
- Produces:

```rust
pub struct Counts(pub [u64; 18]);        // was 17. The last is `chosen`

/// The choices, or why they cannot be read. A database without `home_choices` holds none.
pub(crate) async fn held(pool: &ArangoPool) -> Result<Choices, String>;
/// The nodes above `folder` that hold a choice, nearest first.
pub(crate) fn above<'a>(tree: &'a Tree, nearest: &'a [u32], folder: u32) -> impl Iterator<Item = u128> + 'a;
```

What the reply gains:

| Where | Field | Value |
| --- | --- | --- |
| The counts of a folder and of the top | `chosen` | Files below, not gone, that a choice covers |
| A folder or file child with its own choice | `choice` | `include`, `exclude` or `both` |
| The same, when an `include` has patterns | `choice_patterns` | How many. The patterns themselves could pass the 2,560 bytes of a child |
| A file child that a choice covers | `chosen` | `true` |
| The same, of a kind that is not read | `not_read` | s48's `link`, `media` or `unrouted` |
| The reply | `choices_reason` | Only when the choices cannot be read. Then `choice` and `chosen` are left out |

The rules:

- **The children's own fields are read live,** from the choices as they are now. The count comes from the summary.
- **The rule of who is covered has one home,** `Choices::covers`. The pass and the overview both call it, and so does the read of s49.
- **The pass reads the choices once,** before the file rows. With no choice at all it does nothing more, and `chosen` is 0.
- **It asks for names only when some choice has patterns.** Then a window gives 500 rows in one response and not 2,000, because a name can be 255 bytes. A name is used and dropped. None is held.
- **The way up is short.** One list of `u32`, as long as the list of folders, holds the nearest folder at or above each one that has a choice. `Folder` stays at 192 bytes.
- **`home_choices` joins the row counts in the head.** A summary from before this step has no such count, so it reads as `stale` and a person's read makes it again.
- **Choices that cannot be read** do not stop the pass or the overview. The pass stores no `chosen`, and the reason goes into the head. A missing count is not a zero.

| Memory | Now | Before |
| --- | --- | --- |
| `PASS_HELD_BYTES` | 192 MiB | 176 MiB |
| The scale line in the document | under 208 MiB | under 192 MiB |
| `OVERVIEW_HELD_BYTES` | 24 MiB, no change | The choices are read after the definitions are dropped: 12 and 7.7 MiB |

The text of `graph_overview` gains: `A folder counts the files that a choice covers as chosen, and a child with a choice of its own carries it as choice. A chosen file is not read until an ingest reads it.`

- [ ] **Step 1: Write the failing tests.**

In `nav::choices::tests` and `nav::model::tests`:
- `the_nearest_choice_is_found_over_folders_without_one`: six folders deep, choices on the second and the fifth.
- `counts_have_one_shape` (s55) gains `chosen` as its last key.
- `a_folder_costs_192_bytes` (s55) stays as it is.
- `the_largest_page_fits_one_reply` (s55) holds with all new fields on each child.
- `a_child_says_its_own_choice`: `include`, `include` with two patterns, `exclude`, and both.

In `core/tests/nav_overview.rs`, with `with_nav`:
- `a_chosen_folder_counts_the_files_below_it`: a tree of literals with a chosen folder, a folder left out below it, a pattern choice, a gone file and a link. Every folder's `chosen` equals a literal.
- `the_pass_and_the_rule_agree`: for each file of that tree, `covers` is asked directly. The sum equals the count at the top. It fails when the pass gets its own copy of the rule.
- `a_choice_shows_before_the_count`: choose, then an overview with no pass between. The child has `choice`, the count is the old one, and the reply is `stale`.
- `names_are_read_only_for_patterns`: the pass runs with a plain choice, and the recorded queries ask for no `name`.
- `a_summary_from_before_reads_as_stale`: the head without a count for `home_choices`.
- `a_damaged_choice_does_not_stop_the_overview`: a row written by hand with a rule that is not known. The reply has `choices_reason` and all its children, and no `chosen`.
- `a_database_without_the_collection_has_no_choice`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib nav::`. Expected: `counts_have_one_shape` misses `chosen`.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run the gates.** CI: `python3 scripts/test_isolated_database.py --docker --contract nav_overview`. Expected: all pass, and the reply file still parses in `viewer_replies.rs`.
- [ ] **Step 5: Commit** with the message `Count the files that are chosen for reading (g11, s58)`.

---

### Task 3: A choice marks the summary as old

A reviewer can accept this alone: after a choose or a forget, the summary is made again. **Waits on:** Task 2, s48 Tasks 2 and 7. The half on `home_forget` waits on s49 Task 7. **Proof:** local for the gate. CI for the marks.

**Files:**
- Modify: `core/src/home/choose.rs`, `core/src/home/forget.rs`, `core/src/service.rs`, `core/tests/{home_choice,nav_overview}.rs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `nav::mark_old(pool)`, which never fails its caller, and the list in `service.rs` whose commands are followed by `after_write`.
- Produces: no new item. `HomeChoose` and `HomeForget` join that list.

The rules:

- `home::choose` marks once, after its commit, when the call held at least one edit. A listing call with no edit marks nothing.
- `home::forget` marks once at its end, when it changed anything. That includes a call that stops midway with an error. A dry run marks nothing.
- `after_write` follows s56's rule: the caller works on its own database and is no agent.

- [ ] **Step 1: Write the failing tests.**

In `service::tests`:
- `an_agent_is_refused_home_choose_before_the_database`: the agent policy of s39's gate tests, with a set and with a removal. The code is `ACCESS_DENIED`, the text is `Agent session cannot invoke Provisioning-tier command on this endpoint`, and the mock saw no request. It fails when the tier of `home.choose` is lowered.

In `core/tests/home_choice.rs`:
- `a_choice_marks_the_summary`: the head's `mark` is another one after a set and after a removal. It is the same after a listing and after a refused call.
- `a_choice_lands_without_a_summary`: a database with no head row. The choose succeeds.

In `core/tests/nav_overview.rs`:
- `a_forget_marks_the_summary`: after a forget. A dry run leaves the mark. A forget that is made to stop after its first page sets it.

- [ ] **Step 2: See them fail.** CI is where the marks run. Locally run `cargo test -p hades-core --lib service::`. The agent test passes at once, because s48 set the tier. It is here to keep it.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run the gates.** CI: the contracts `home_choice` and `nav_overview`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Mark the summary old after a choice or a forget (g11, s58)`.

---

### Task 4: The agent account reads the summary by name

A reviewer can accept this alone: ArangoDB itself refuses an agent's write to the summary, and accounts of databases without the map still work. **Waits on:** s41, s54 Task 3, s55 Task 1. **Proof:** local with the fake backend. CI with logins on.

**Files:**
- Modify: `core/src/workspace/model.rs` (`AGENT_GRANTS`), `core/src/test_support.rs`, `cli/src/commands/user_arango.rs`, `core/tests/` (the grant contract of s41), `deploy/systemd/README.md` (its table of grants), `CHANGELOG.md`

**Interfaces:**
- Produces: `AGENT_GRANTS` gains `("hades_nav_groups", ReadOnly)` and `("hades_nav_links", ReadOnly)`, seven rows in all.

The rules, in `set_agent_grants` and `agent_grant_differences`:

| The row | The collection is missing | The collection is there |
| --- | --- | --- |
| `ReadWrite` | An error, as s41 has it | Set, and checked |
| `hades_schema` | Made first, as s54 has it | Set, and checked |
| `hades_nav_` rows | Skipped. No difference is reported | Set, and checked |

A named grant that is not set shows as a difference once the collection exists. `agent sync` sets it. Until then the `*` grant gives the same read.

- [ ] **Step 1: Write the failing tests.**

- `every_workspace_collection_has_one_agent_grant` (s41, s54): the rows that are not workspace collections are exactly `hades_schema`, `hades_nav_groups` and `hades_nav_links`, all `ReadOnly`.
- With the fake backend: `an_account_is_made_without_the_map_collections`: the add succeeds, and the check reports nothing.
- `sync_sets_the_named_reads_once_the_collections_exist`: the check names both, sync sets both, and the check is empty.
- `a_missing_workspace_collection_is_still_an_error`. It fails when the skip covers more than the two rows.
- In CI: `account_wall_the_summary_is_read_only_for_an_agent`: a login as the agent account reads a row of `hades_nav_groups`. Its insert, update and remove are each refused by ArangoDB, in both collections. The row is unchanged.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades commands::user_arango`. Expected: the fake backend refuses the grant on a collection that is not there.
- [ ] **Step 3: Write it.** The fixture with accounts makes the two collections, with the types `home.yaml` gives them, before it sets grants.
- [ ] **Step 4: Run the gates.** CI: `python3 scripts/test_isolated_database.py --docker --accounts`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Name the summary collections in the agent grants (g11, s58)`.

---

### Task 5: The two graph lines of the packet

A reviewer can accept this alone: a view of the map becomes the design's two lines, with no path in them. **Waits on:** s45 Task 1, s54 Task 1. **Proof:** local.

**Files:**
- Create: `testdata/view/map.json`, `testdata/view/map.txt` in `crates/hades-frontend/`
- Modify: `src/packet.rs`, `testdata/view/document.json` when it holds `graph`, `node` or `edge`, `docs/frontend-workspace.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `Named {id, name}`, `quoted`, `id_and_name`, and the order and limit rule of s54.
- Produces. `OpenView` loses `graph`, `node` and `edge` and gains `map`. Both structs refuse unknown fields:

```rust
pub struct OpenMap { pub region: Region, #[serde(default)] pub selected: Vec<Named>, #[serde(default)] pub selected_total: u64 }
pub struct Region { pub id: String, pub name: Option<String>, pub groups: u64, pub nodes: u64 }
```

`region.id` is `top`, a collection's name, or the id of a folder or file. `selected` holds at most five. More than five is a bad request to `/api/view`.

The rules:

- An id is checked as s45 checks it. A region with a bad id has no line. A selected id that is bad is left out and counted in `and {n} more`.
- A name is the row's own name, as a quoted JSON string of at most 200 characters. s45's `own_name` takes its last part, so a name that holds a separator loses what stands before it.
- s45 hides the names of home map rows, because the folder line was left to g11. That rule goes. The design allows a folder's and a file's own name.
- `place` is not a field of the view. The type makes it impossible to send.
- When the lines do not fit in 4,000 characters, the selection first loses its names, then its last ids, which go into `and {n} more`. Then the region loses its name.

- [ ] **Step 1: Write the failing tests** in `packet::tests`:

- `the_map_view_gives_the_two_lines`: `map.json` gives `map.txt`, which holds the design's two lines letter for letter. `browser-collect.test.cjs` uses the same `map.json` (Task 10).
- `each_region_has_its_form`: the table of "The words", with 0, 1 and 2 groups and nodes.
- `the_sixth_selected_row_is_counted`: seven selected give five ids and `and 2 more`.
- `the_graph_lines_hold_no_path`: names such as `Projects/HADES`, `C:\work`, one with a quote and one with a line break. Outside the quoted strings and the ids there is no `/` and no `\`. Inside a quoted string there is no parent folder. It fails when a name is used uncut.
- `a_bad_id_is_counted_and_not_shown`.
- `a_document_view_has_no_graph_line`.
- `long_names_go_before_ids`: five ids of 511 bytes with names of 200 characters, and every other line of s54 present. The whole packet is at most 4,000 characters and still has both lines.
- `the_fixed_words_give_no_direction` (s45) gains the words of these lines.
- `a_home_map_row_has_no_name` (s45) goes, with a note in the commit.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-frontend packet`. Expected: unknown field `map`.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Say which group is open and what is selected (g11, s58)`.

---

### Task 6: Three calls and three routes

A reviewer can accept this alone: the page can read the pointers, collect rows and change one choice, and can do nothing else with these routes. **Waits on:** Task 1, s44, s48 Task 8, s52 Task 7. **Proof:** local.

**Files:**
- Modify: `src/calls.rs`, `src/server.rs`, `core/testdata/viewer/calls.json`, `core/tests/viewer_replies.rs`, `docs/frontend-workspace.md`, `CHANGELOG.md`
- Create: `core/testdata/viewer/replies/{workspace_pointers,workspace_collect,home_choose}.json`

**Interfaces:**
- Consumes: `split_id`, `ask`, `slot`, `CallError`, s52's helper that makes a `request_id`.
- Produces:

```rust
pub async fn pointers(&self, id: &str, after: u64) -> Result<Pointers, CallError>;
pub async fn collect(&self, id: &str, targets: &[String]) -> Result<Collected, CallError>;
pub async fn choose(&self, node: &str, choose: bool) -> Result<Vec<Choice>, CallError>;

pub struct Collected { pub added: Vec<String>, pub held: Vec<String> }     // row ids, in the order sent
pub struct Choice { pub rule: String, pub patterns: usize }                // this node's own, after the call
```

| Route | Body or query | The one call |
| --- | --- | --- |
| GET `/api/workspace/pointers` | `id`, `after` | `workspace_pointers` with `limit: 500` |
| POST `/api/workspace/collect` | `{id, targets: [..]}` | `workspace_add` with one `{kind: "item", target}` for each |
| POST `/api/home/choose` | `{node, choose: true}` | `home_choose` with `{"set": [{"node": KEY, "rule": "include"}]}` |
| The same | `{node, choose: false}` | `home_choose` with `{"remove": [{"node": KEY}]}` |

What is checked before a call:

| Argument | The check | Else |
| --- | --- | --- |
| `id` of a workspace | s52's | s52's text |
| `targets` | A list of 1 to 100 strings. Repeats are taken out first, and the order stays | 400, `1 to 100 rows in one collect, got {n}` |
| Each target | `split_id` of s44. Its collection starts with neither `_` nor `hades_` | 400, with the text of that check |
| `node` | `home_folders/` or `home_files/` and 32 lowercase hex characters | 400, `a choice is on a folder or a file of the home map` |
| `choose` | `true` or `false` | 400 |
| Any other field | None is allowed. A pattern, a rule, an excerpt or a note cannot be sent | 400 |

`collect` matches the receipt to the targets by position. A receipt with another number of entries is an error and not a guess. `choose` keeps only the choices of this node from the reply, which can list 500.

- [ ] **Step 1: Write the failing tests.**

In `calls::tests`:
- `the_calls_are_the_fixture` (s44) gains five calls: the pointers, a collect of three rows, a choose of a folder, a choose of a file, and a removal. `every_viewer_call_reaches_dispatch_as_written` then sends them through the MCP server.
- `every_reply_file_is_read` gains the three files.
- `a_refused_collect_writes_nothing`: for 0 rows, 101 rows, a bad id, `hades_schema/x` and `_users/x`, the endpoint saw no call. For a refusal by the endpoint, it saw one call and no second one.
- `a_collect_says_which_were_held`: three rows, the second with `added: false`.
- `a_repeat_in_one_collect_is_sent_once`: 101 entries that name 100 rows pass.
- `a_choice_names_one_row_of_the_map`: `documents/x`, `home_choices/x`, a key of 31 characters, one with capitals, and `home_folders/root` send nothing.
- `a_choose_returns_only_its_own_node`: the reply file holds three nodes.

In `server::tests`:
- `the_api_routes_are_exactly_these` gains three. `no_route_runs_without_the_cookie` and its twin for the page key run over them.
- `a_write_needs_its_header_and_its_origin` (s52) runs over the two writes.
- `the_largest_collect_fits_its_body`: 100 ids of 511 bytes pass, and 64 KiB and one byte is 413.
- `a_refused_choice_shows_the_endpoints_words`: 403 with the provisioning text.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-frontend`. Expected: the fixture has calls that nothing makes.
- [ ] **Step 3: Write it.** The 64 KiB limit stands on that route alone.
- [ ] **Step 4: Run the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Add the routes for collecting and choosing (g11, s58)`.

---

### Task 7: Select more than one node

A reviewer can accept this alone: the person selects many nodes by mouse or keyboard, and the session is told. **Waits on:** Task 5, s57, s54 Task 4. **Proof:** local and CI, in Chrome.

**Files:**
- Create: `web/map-select.js`, `web/tests/map-select.test.cjs`, and its line in `ci.yml`
- Modify: `web/{map,map-draw,view,pairing}.js`, `web/index.html`, `web/workspace.css`, `src/server.rs` (the new file), `web/tests/map-page.test.cjs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `Held`, `draw.at`, `hadesMap.places`.
- Produces:

```js
// map-select.js, window.HadesMapSelect. Pure.
new Selection()                      // one for each level, kept with it
selection.only(id) / toggle(id) / addAll(ids) / clear() / keep(ids)   // keep drops what left the level
selection.ids()                      // node ids and line keys, in the order they were selected
HadesMapSelect.inBox(places, box)    // ids whose center is in the box
HadesMapSelect.rows(level, ids)      // {rows: [row id], refused: null | "collection" | {count: n}}

// map.js
hadesMap.view().selection            // {items: [{id, name}] at most 5, total}
hadesMap.selectedRows()              // what rows() gives for the open level
draw.show(level, {hidden, selected: Set})
draw.onBox(fn)                       // fn(box)
```

The rules:

- **Click** selects one node or line and drops the rest. A click on the empty stage clears.
- **Shift-click** adds or takes away one. It never opens a menu and never moves the picture.
- **Shift-drag** draws a box, from the stage or from a node. The nodes whose centers are inside join the selection when the button goes up. The picture does not move and no node is dragged, because the move is stopped with sigma's `preventSigmaDefault`. Escape during the drag drops the box.
- **A box takes** nodes that are shown. It leaves out lines, collections, the "more" node and what the switch hides.
- **Shift-click on a collection, on the "more" node or on a line without edge ids** adds nothing. The first and the last show their text of "The words".
- **In the list,** Space selects one and Shift-Space adds or takes away one. The rows carry `aria-selected`, and the list `aria-multiselectable`.
- **The inspector, `node=` in the address and `selectedItem()`** follow a selection of exactly one, as before. With more, the inspector shows `{n} selected` and no request is made.
- **`rows()`** gives `row` for a node and all edge ids for a line, each once.
- A refresh drops selected nodes that left the level.
- `view()` still has `selected`, which is null unless one is selected. `onView` also runs when the counts of the region change, after a page, an expansion or a refresh.
- `view.js` builds `map` for the packet from `view()`. The names are the nodes' own names. A line has no name.

- [ ] **Step 1: Write the failing tests.**

In `map-select.test.cjs`:
- `a box takes centers and leaves out what cannot be collected`.
- `a line gives each of its edges once`.
- `a read file gives its reading, a folder and a mapped file their map row`.
- `keep drops what is gone`.

In `map-page.test.cjs`:
- `shift-click adds and takes away`.
- `a box selects and moves nothing`: a real drag with Shift from the stage, then one that starts on a node. Every place on the screen is equal before and after. It fails when sigma's own drag is not stopped.
- `space with shift does the same in the list`.
- `one selected node still fills the inspector and two do not`: no request to `/api/node` for the second.
- `each level keeps its selection`: dive and come back.
- `the session is told`: with a pairing, after two selected nodes the post to `/api/view` has every field of `map.json` and no other, with the ids and names of the two nodes. One more page of a folder posts new counts.
- `no post holds a place`: the body as text, for a symbol five folders deep, holds none of its folders' names but the open one.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-select.test.cjs`. Expected: the file is missing.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Select several nodes on the map (g11, s58)`.

---

### Task 8: Collect, marks, and the way back to the map

A reviewer can accept this alone: selected nodes become items of the open workspace, wear a mark, and each entry leads to its place. **Waits on:** Tasks 6 and 7, s52 Task 9. **Proof:** local and CI, in Chrome.

**Files:**
- Modify: `web/{panel,map,map-draw,map-model,doc}.js`, `web/index.html`, `web/panel.css`, `web/workspace.css`, `web/tests/{panel,map-model,map-page}.test.cjs`, `web/tests/map-world.cjs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 6's routes, `hadesMap.selectedRows`, `Held.addMember`, `hadesMap.jump`.
- Produces:

```js
panel.collect(ids)              // a promise of {added, held}, or null when nothing was sent or it was refused
hadesPanel.mount(element, {.., show})   // show(rowId): "Show on the map". The page gives it
HadesMapWords.marks(node, held) // [] or some of the three words, for any list of rows
draw.marks(held)                // which nodes wear a mark. Adds no node
hadesMap.show(rowId)            // jump, with the cases below
```

**Collect.**

- The `Collect` button, the menu entry and `c` all call one function in `map.js`. It takes `selectedRows()`, says why when there is nothing to collect, and refuses more than 100 before any request.
- On a menu for a node that is not in the selection, `Collect` takes that node alone.
- With no workspace open, `panel.choose()` runs first. When the person closes it, nothing is collected.
- One collect at a time. The button is off until the answer is in.
- A refusal with 412 here means the workspace is full. It shows the endpoint's text and not s52's text on a changed entry.
- When the refusal names a row that is on the screen, the text uses that node's name.
- After any answer, also a lost one, the panel reads the pointers and its list again.

**Marks.**

- `panel.held()` and `onChange` now come from `/api/workspace/pointers`, all pages, before the list is read. The list keeps its own reads. The shape of `held()` does not change, so `/doc` needs nothing.
- The poll is s52's: the head every three seconds, and the pointers when `event_seq` moved. So an agent's add shows within one poll.
- A node wears a mark when its `row` or its map id is held. A folder does not wear one for what lies below it.
- The marks are drawn on s57's `marks` layer, right above the disc. Closing the workspace takes them off.

**Show on the map.**

- Each entry that points at a row has the button. A note has none.
- On the map page it calls `hadesMap.show`. On `/doc` it is a link to `/?db=NAME&node=ID&ws=ID`, which s57 already opens at its place.
- `show` jumps as s57 does, and turns `Only what was read` off when that would hide the node.
- `/api/around` refuses an id that is an edge. Then `show` asks `/api/node`, jumps to the row in `_from`, and shows the text for a link.

- [ ] **Step 1: Write the failing tests.**

In `panel.test.cjs`:
- `a collect sends one call`: three ids, one request, and the text `3 added to "Reading".`
- `a repeat says already there`, `a part that is held is said`.
- `with no workspace open the person picks one first`, and `closing the picker collects nothing`.
- `a full workspace shows its own text`, with 412.
- `a lost answer is not sent again`: one POST, then reads only.
- `the marks come before the list`: the page of the list is held back, and `onChange` ran.
- `the set is whole over three pages` (s52) runs on the pointers.

In `map-page.test.cjs`:
- `collect works from the button, the menu and the key`, and `c in the search field is a letter`.
- `101 selected collects nothing`: no request, and the text with the number.
- `a refused collect keeps the selection`, with the name of the row that is gone.
- `an agent's add marks its node and moves nothing`: the pointers reply changes between two polls. The mark shows in the picture and the list, and every place is equal.
- `marks add no node`: a workspace of 500 rows, 3 of them on the screen. `view().held` is the same before and after.
- `item, pin and unseen pin look different`, by pixels and by words.
- `show on the map lands on the place`: from the top to a symbol four levels down. It is selected.
- `a jump on a full page keeps the limit`: a page with 600 nodes. `peak` stays at most 600, and the node is shown.
- `a link shows where it starts`, `a row that is gone says so`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/panel.test.cjs`. Expected: `panel.collect` is not a function.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Collect from the map and find it there again (g11, s58)`.

---

### Task 9: Choose for reading on the map

A reviewer can accept this alone: the menu of a folder or file sets or removes its choice, and the page says what is chosen. **Waits on:** Tasks 2, 3 and 6, s57. **Proof:** local and CI, in Chrome.

**Files:**
- Modify: `web/{map,map-model}.js`, `web/tests/{map-model,map-page}.test.cjs`, `web/tests/map-world.cjs`, `docs/frontend-workspace.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: POST `/api/home/choose`, and `choice`, `choice_patterns`, `chosen`, `not_read` and `choices_reason` of the overview.
- Produces: `hadesMap.refresh({force: true})`, `words.choice(node)`, and `node.choice` in `Held`.

The rules:

- The menu and the texts follow the table of "What a choose does". The inspector and the list use the same words.
- A choose sends `home_files/KEY` or `home_folders/KEY`, never the id of the reading. A read file that is one node on the map has both.
- **After a success the open group is read again, by force.** s57's refresh stops when the revision and the `stale` mark are the same. Two choices in a row leave both the same, so the second would show nothing. `force` skips that stop and nothing else.
- The page does not poll for the new count. The header says that changes are not in the counts yet, and `Read again` is beside it.
- After a refusal the texts on the page stay as they were.
- A choice does not change the shape or color of a node. "Chosen and not yet read" is said in words, in the list, the inspector and the node's label on hover.

- [ ] **Step 1: Write the failing tests.**

In `map-model.test.cjs`:
- `each state of a choice has its words`: one node for each row of the table.
- `a folder without a count says nothing about it`: no `chosen` gives no text, and not `0`.

In `map-page.test.cjs`:
- `a folder is chosen from its menu`: one POST with the folder's map id, then the overview again. The row reads `chosen for reading`. No other request was made, so no read was started.
- `a file shows as chosen and not yet read`.
- `a second choice shows at once`: the summary is `stale` before and after, with the same revision. It fails without `force`.
- `a node with a choice offers only its removal`, also when the choice has patterns or leaves the folder out.
- `closed, gone, collections and symbols offer neither`.
- `a read file sends its map id`.
- `a refused choice changes nothing on the page`: 403, with the endpoint's text.
- `choices that cannot be read are said, and the folders are there`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-page.test.cjs`. Expected: the menu has no `Choose for reading`.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Choose a folder or file for reading on the map (g11, s58)`.

---

### Task 10: The whole check, and the documents

A reviewer can accept this alone: the build's check runs as one test in the page and one over real MCP. **Waits on:** Tasks 1 to 9. **Proof:** local for the page. CI for the accounts.

**Files:**
- Create: `web/tests/browser-collect.test.cjs`, and its line in `ci.yml` with `HADES_BROWSER_TESTS=1`
- Modify: `cli/tests/codebase_lifecycle.rs`, `tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs`, `docs/{frontend-workspace,viewer-limits,mcp-deployment,model-operation-vocabulary}.md`, `CHANGELOG.md`

**Interfaces:** Consumes everything above. Produces nothing new.

- [ ] **Step 1: Write the page's test,** `three nodes are collected and lead back`. The answers come from a small store in the test, so a read shows what a write did:

  1. Dive to a folder. Select three nodes, one with a click and two with Shift-click.
  2. Press `c`. One POST holds the three row ids.
  3. A read of the workspace gives three items with these targets. The panel lists three, and the three nodes wear the mark.
  4. The last post to `/api/view` equals `map.json`, but for its ids and names, which are the three nodes'.
  5. Go up to the top. Press `Show on the map` on the second entry. The folder is open, that node is selected, and `peak` is at most 600.
  6. Choose the folder's sibling for reading. It reads `chosen for reading`, and no request started a read.

- [ ] **Step 2: Extend `viewer_without_hades.rs`.** The fake endpoint keeps what `workspace_add` sent. Through the real viewer process: collect three rows, read the pointers, and get the three. Post the view that names them, and the packet that the pairing gives holds the two lines with these three ids. A collect without the page key is 401, and the endpoint saw nothing.

- [ ] **Step 3: Write `account_wall_collect_and_choose_over_mcp`** in `codebase_lifecycle.rs`, set up as s39's `account_wall_workspace_over_mcp`. `laptop` holds provisioning and `reader` is its agent. The home map holds one folder and one file.

| Step | Assert |
| --- | --- |
| `laptop` makes a workspace and adds three rows with the call of `calls.json` | Three new items |
| `reader` calls `workspace_state` | It lists the three items. This is the hub's check without the laptop |
| `laptop` and `reader` call `workspace_pointers` | Both replies are equal |
| `laptop` sends the same three again | `added` is false three times. The history has no new event |
| `laptop` sends two new rows and one that is not there | Refused. The entries and the history are unchanged |
| `reader` adds a pin | The event names `reader`, role agent, acting for `laptop` |
| `reader` calls `home_choose`, with a set and with a removal | `ACCESS_DENIED`. The rows of `home_choices` and the head's `mark` are unchanged |
| `laptop` chooses the folder | One row in `home_choices` with `laptop` as its setter. No ingest job exists. The head's `mark` is another one |
| `reader` calls `graph_overview` | The folder has `choice` |
| End | No password and no token is in the log or in a result |

- [ ] **Step 4: Write the documents.** `frontend-workspace.md` gets selecting, collecting, choosing, the marks and the two packet lines. `viewer-limits.md` gets "The bounds". `mcp-deployment.md` says that `home_choose` from the page needs an entry with provisioning. `model-operation-vocabulary.md` gets its coverage rows.
- [ ] **Step 5: Run the gates and every Node test.** CI: `python3 scripts/test_isolated_database.py --docker --accounts`. Expected: all pass, and the list of run tests names the new wall test.
- [ ] **Step 6: Commit** with the message `Check collecting and choosing from end to end (g11, s58)`.

---

## After the last task

Nothing is deployed. A person looks at these in a browser:

| Look at | It is right when |
| --- | --- |
| The marks on small and large discs | An item, a pin and an unseen pin can be told apart, also from the rings of s57 |
| Many marks close together | They cover neither the names nor each other too much |
| The box | It feels like a box in any drawing program, on a mouse and on a touchpad |
| The hint under the picture | It is still short enough to read |
| Chosen and not yet read | It is clear that nothing is read yet, and how to start the read |
| A jump from the panel | It is clear where the picture went |
| The list with a screen reader and with keys alone | Selecting several, collecting and choosing work without the mouse |

## Notes for the pull request

- **The build's check** is `three nodes are collected and lead back` and `account_wall_collect_and_choose_over_mcp`. The hub's check on the laptop belongs to the deploy.
- **The packet's view changes its shape.** The page and the viewer process ship in one binary, so no old page meets a new process.
- **After this step each agent account shows two differences** in a database that holds the map, until `agent sync` has run.
- **A summary from before this step reads as stale** once. The first read by a person makes it again.
- **For g12.** A saved workspace shows as a node of its collection. The control that opens its workspace (design 5.6) is not built here.

## Not verified

- Nothing was built and no test was run. s39, s41, s44, s45 and s48 were read as code on their branches, at `e119087`, `f20a491`, `dfd0e35`, `8f9f645` and `7128a86`. They are not finished. s49, s52, s54, s55, s56 and s57 were read as plans.
- That `home::choices` gives an error that can be told apart when `home_choices` does not exist. Task 2 needs it to be "no choice".
- That stopping sigma's default on a mouse move also stops the drag of the picture when Shift is down. The vendored file has `preventSigmaDefault` on the body's move events. Task 7's browser test decides.
- That 192 MiB is enough for the pass. The sum is 176 and the choices' 12, with up to 2 for the list of nearest folders. It was not measured.
- That a browser gives a Shift-drag to the page. Some touchpads and desktops may take it first. The keyboard way does not depend on it.

## The deploy

This plan does not build it. **Its runbook is a separate document, and it waits on the owner's pick of who types deploy commands.** The design gives what it must do and what it must check.

What it waits on: s42, s46 and s50. Then the laptop holds its agent credential, its front end and a mapped home folder.

What it must do:

1. Put the new `hades` on the backend host first, and the new `hades-viewer` on the user's machine after it. The map page needs the tools of s55, s56 and this step.
2. Apply `home.yaml` again to each user's database. This makes the two `hades_nav_` collections where they are missing, and the two indexes on each declared relation.
3. Give each agent account its named read of the two collections, with s41's command that repairs grants. It comes after step 2, because ArangoDB takes no grant on a collection that does not exist.
4. Let a person's first read make the summary, and look at its time and the daemon's memory.
5. Leave `Conveyance_KG` alone.

What it must check, on the laptop:

1. Claude Code, with the agent's credential, is asked which top folder holds the most files. It answers from one `graph_overview`.
2. The front end opens on the home folder with about 25 groups, in under two seconds.
3. Three dives reach a file. Back comes up one level each time.
4. After a folder is read, lines join folders. A dive reaches a symbol, and a double-click shows its callers with their place.
5. **The hub's check, first half:** three nodes are selected and collected, and Claude Code lists the three items.
6. Claude Code adds an item for a node on the screen. Within three seconds the panel lists it and the node wears its mark. The view did not move.
7. In a paired session the next prompt carries the two graph lines, with ids and own names and no path.
8. **The hub's check, second half:** "Show on the map" on an item jumps to that node's place.
9. A folder chosen on the map shows as chosen and not yet read.
10. The agent's own `home_choose` is refused, and nothing changed.

The design names no way back. The runbook has to give one. The older `hades` reads a database with the two new collections as before, but the older summary code of s55 and s56 has not been tried on a summary with the new count.

# g10 step 4: review while reading, and the reading desk out. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A paired Claude Code session is told the open workspace, palette, document and selection, as facts. What an agent marks shows on the open page within seconds, and the page does not move. The person steps through the new marks and decides each one from the keyboard. One panel holds the review list. The reading desk's page and its two tools are gone.

**Architecture:** The page posts more of its view to the viewer process, over the route s45 built. The viewer turns it into packet lines, and the hook prints them. The hook's signal makes the page read its workspace at once, and the three second poll stays as the fallback. The review list of s45 is mounted inside the panel of s52. The agent account gets one named grant. Then the desk's tools, flag and files are taken out.

**Tech Stack:** Rust 1.98.1, edition 2024, serde, axum 0.8, `chrono`. The page is plain JavaScript with `node:test`. ArangoDB 3.12 in CI. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-g10-document-view-design.md`, on `main`. Sections 5.7, 5.8, the review list part of 5.9, 5.10, "Asks of s41", the s54 checks of section 8, and item 4 of section 9. Approved 2026-12-24. "Design :N" is a line of that file. The packet's envelope and its rule are the g9 design's section 5.5.

**Not in this plan:** The deploy and its runbook. `collect(ids)`, "Show on the map" and the graph lines of the packet (g11, s58). The Save control and the Placements filter (g12, s62). `hades-viewer claude-setup`, which is s45's. Nothing here depends on the open choice `g9s3-setup-writes`.

## Before the first task

This branch holds plans for s51, s52 and s53, and no code of them. The controller merges the named branch before the task that needs it.

| Task | Waits on | State when this was written |
|---|---|---|
| 1. The packet's lines | s45 Task 1 | Built at `9e76993` on the s45 branch |
| 2. New marks and keys, as pure scripts | Nothing | Ready |
| 3. The named grant and the second wall | s41 Tasks 1, 2 and 7, s40 Task 4, s52 Task 2, s53 Task 4 | s41 Tasks 1 and 2 are built |
| 4. Both pages say what is open | Task 1, s45 Tasks 2, 5 and 6, s52 Tasks 7 to 9, s53 Tasks 9 and 10 | s45 Task 2 is built |
| 5. New marks show, and keys decide | Tasks 2 and 4 | Waits |
| 6. The Proposals filter | Task 5, s45 Task 10 | Waits |
| 7. The whole check, and the documents | Tasks 1 to 6, s45 Task 9, s53 Task 11 | Waits |
| 8. The two reading tools go | Task 7, s44 Tasks 2 and 4 | Waits |
| 9. The desk's files go | Task 8, s44 Task 10, s51 Task 10 | Waits |

Tasks 8 and 9 come last on purpose. The design removes the desk "once the new view passes its checks" (:312).

## Assumes from the steps before

The controller checks each row against the finished branch before the task that uses it.

**s45, hooks and pairing** (`2026-12-24-g9-step3-hook-pairing.md`). Rows A1 and A2 were read as code at `8f9f645`.

| Row | What | From its task | Used in |
|---|---|---|---|
| A1 | `packet::{OpenView, Named, Packet, packet, own_name, MAX_PACKET_CHARS}`, and the private `quoted`, `plain_or_quoted`, `is_unseen`, `id_and_name` in `packet.rs`. `directive_phrases.json` | 1 | 1 |
| A2 | `Pairing::{show, hear, pick, list}`, `ViewPost {tab, view}`. A packet goes out when its body changed | 2 | 4, 7 |
| A3 | `POST /api/view` (a body of at most 16 KiB, an unknown field is 400), `GET /api/pairing`, `POST /api/pair` | 5 | 4 |
| A4 | `web/pairing.js`: `hadesPairing.viewChanged()`, `hadesPairing.onRefresh(fn)`, a post after 150 ms, on focus and on `pagehide`. The list is asked every second. `post(path, body)` in `viewer.js` | 6 | 4, 5 |
| A5 | `tests/hook_pairing.rs` with `hook(input)`, and the section "Pair with Claude Code" | 9 | 7 |
| A6 | `hadesReview.mount(element, {api, post})` in `web/review.js`, `Calls::{proposals, commit, decline}`, `GET /api/proposals?after=`, `POST /api/commit`, `POST /api/decline` | 10 | 6 |

**s53, highlights** (`2026-12-24-g10-step3-highlights.md`)

| Row | What | From its task | Used in |
|---|---|---|---|
| B1 | A row of the checked read: `id`, `label`, `palette`, `palette_version`, `added_by {name, role, user}`, `anchor {result, start, end}`, `status`, `held_proposal` | 6 | 2, 4, 5 |
| B2 | `hadesMarks` in `web/marks.js` | 2 | 5 |
| B3 | `hadesCards.mount(element, {post, reload, show, selection})` with `draw` and `open(id)`. `panel.onEvent(fn)` | 10 | 4, 5, 6 |
| B4 | `GET /api/workspace/highlights`, `POST /api/proposal/revise` | 9 | 5, 6 |
| B5 | A proposal has `entry` and `fixed`, and `workspace_proposals` returns both. An evidence copy of a highlight has its `document` | 3, 4 | 6 |
| B6 | `NewEntry::Highlight`, and `tests/workspace_highlights.rs` with its `setup` | 4 | 3 |
| B7 | The fake endpoint keeps entries and proposals in memory | 11 | 7 |

**s52, the panel** (`2026-12-24-g10-step2-palettes-panel.md`)

| Row | What | From its task | Used in |
|---|---|---|---|
| C1 | `Calls::workspace_head`, `Head {id, name, palette, discarded, event_seq}` and `/api/workspace/head` | 7 | 4 |
| C2 | `hadesPanel.mount(element, {api, post, address, open, title, onPalette})`, `panel.{workspace, choose, held, onChange, document, reload}`, the filters, and the poll of three seconds | 8 | 4 to 6 |
| C3 | The panel is on `/` and on `/doc`, `ws=` is in both addresses, and `/` gives `panel.reload` to `hadesPairing.onRefresh` | 9 | 4, 5 |
| C4 | `palette::apply(pool, palette, make_default)` | 2 | 3 |

**s51, s44, s40 and s41**

| Row | What | Used in |
|---|---|---|
| D1 | s51 Task 7: `/doc`, `/api/doc`, `/api/doc/text`, and `TextModel.blocks` in bytes. The page knows the `content_hash` and `total_bytes` of the text it loaded | 4 |
| D2 | s51 Task 1: `db_text` gives `content_hash`, else `file_ingestion.content_sha256`, else null, and never `source_sha256`. It refuses a text as `TEXT_TOO_LARGE` | 4 |
| D3 | s44 Task 6: `guard`. Every path needs the cookie. Every path under `/api/` needs the page key too, in the header `x-hades-page-key`, which the page keeps in `localStorage`. A write also needs its Origin and `x-hades-workspace: 1`. `access.rs` in the s44 worktree holds the header part, not yet committed | 4, 6 |
| D4 | s44: `calls.json`, `replies/`, `the_calls_are_the_fixture`, `the_api_routes_are_exactly_these`, `no_route_runs_without_the_cookie`. Its Task 4 adds `DbTarget::no_endpoint_default` and `reading_db_field_doc!`. Its Task 8 stops serving `/reading` | 4, 6, 8, 9 |
| D5 | s40: the workspace view has `pending_proposals` (`workspace/store.rs:82` at `092e07a`), and `workspace_proposals` takes `workspace` | 4, 6 |
| D6 | s41: `workspace::{AGENT_GRANTS, AgentAccess}` (`model.rs:19-32` at `cfa419b`), `set_agent_grants`, `agent_grant_differences`, `make_agent`, `tests/account_wall.rs` | 3 |

## The packet's lines, exactly

s45 owns the first two lines. This step adds the ones below them. With all of them:

```
HADES front end, view at 2026-12-24T18:03:11Z
database: laptop_kb
workspace: 5f0c2a9e7b1d4c3a "Attention papers", 2 pending proposals
palette: "graph-relation" version 1
document: documents/3b9f0c1d5e7a4c2281d0f6a94be07c15 "Lost in the Middle", content hash 9f2c41d0, stored text 48,211 bytes
selection: bytes 11,818 to 12,102
selection_text: "the quoted passage"
highlight in focus: 5f0c2a9e7b1d4c3a-17, kind "matches", staged, added by reader, acting for laptop
highlights on this document: 3 staged, 4 committed, 1 declined, 1 no longer matches
```

| Line | When it is there | Other forms |
|---|---|---|
| `workspace` | The panel has one open, on either page | `1 pending proposal`, `0 pending proposals`. With no usable name, the id alone |
| `palette` | A workspace is open and has one | None |
| `graph` | On the graph page, as s45 writes it. It stands after `palette` | None |
| `document` | `/doc` shows one | `no content hash` when the hash is null. With no hash phrase when the hash has another form. With no size phrase when the text was refused |
| `selection` | Words of the stored text are selected | None |
| `selection_text` | The same | `selection_text, first 1,200 characters: "..."` when it was cut |
| `highlight in focus` | A card is open | `kind "is" of palette "reading-v1" version 1`, when that is not the open workspace's palette. `added by laptop`, for a person |
| `highlights on this document` | The highlights were read | A count of zero is left out. `highlights on this document: none` when all are zero |

- The states are `marked`, `staged`, `committed`, `declined` and `no longer matches`. Each highlight is counted once. One that no longer matches counts only there.
- `bytes A to B` are the offsets of `db_text`. B is not included.
- The hash is the one of the text on the page. It is not read again, because the packet says what is open.
- Every line is a fact. None names a tool or an act.

## Global Constraints

- Work in the worktree `g10-step4` on branch `feat/g10-step4-review-while-reading`. Line numbers are from `380d533` unless a commit is named.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. Each `cargo` line below stands for one with those two in front.
- A test that needs ArangoDB runs only in CI, through `scripts/test_isolated_database.py`. Locally it is compiled with `--no-run`.
- No test and no task touches the database `Conveyance_KG`, a daemon in use, a real host or the real settings of Claude Code.
- A session that was not picked gets nothing.
- The packet is at most 4,000 characters. A name is cut to 200 characters and the selection to 1,200. No line holds a path.
- The fixed words of the packet pass `directive_phrases.json`.
- **No read moves the page.** Only a press scrolls, opens a card or changes the selection.
- Every request to `/api/` carries the cookie and `x-hades-page-key`. This step adds no route, no EventSource and no image address, so nothing here is out of a header's reach. The post on `pagehide` is a `fetch` with `keepalive`, because `sendBeacon` cannot carry a header.
- `hades-frontend` depends on no other HADES crate, in tests too.
- Text from the database reaches a page only through `textContent`, a text node or a field's `value`.
- No code names a palette or a label.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`.
- No broken commit is pushed to see a test fail. A test that only CI can run says below how it was shown to fail, or that it was not.

## Review Focus

1. **A selection is hostile text.** Line ends, quotes, hidden characters or a closing tag in it change no line of the packet. Pinned by `a_selection_cannot_change_the_shape` (Task 1).
2. **An agent's mark moves nothing.** The scroll place, the selection, the open card and the focus are the same after it shows. Pinned by `three marks by an agent move nothing` (Task 5).
3. **A key press while typing.** The letter `c` in a reason or in the search field commits nothing. Pinned by `a letter in a field is a letter` (Task 2).
4. **A key held down, or a card that changed under the hand.** One press is one decision, and a card whose buttons are off takes no key. Pinned by `a held key decides once` and `a key goes through the button` (Tasks 2 and 5).
5. **More than fifty proposals wait in other workspaces.** The open workspace's are still first. Pinned by `the open workspace comes first past a full page` (Task 6).
6. **An upgrade must not widen what an endpoint allows.** An endpoint that still passes the removed flag does not start. Pinned by `the_removed_flag_stops_the_start` (Task 8).

## Lists that name collections, tools or files

No collection is added.

| List | Change |
|---|---|
| `AGENT_GRANTS` of s41 | **Task 3.** One row, `hades_schema`, read only (design :396) |
| `COLLECTIONS` of g8, `is_data_owned` (`workspace_setup/database.rs`), `CollectionProfile`, `db.purge`, the backup of s33 | None. `is_data_owned` keeps its `hades_reading_` names, because a database can still hold them |
| The tool list in `mcp_server.rs` (`:3890` at the s44 head), `mcp_tools_list.json`, the coverage table | **Task 8.** Two tools fewer |
| `DATABASE_CONTRACTS` (`scripts/test_isolated_database.py:23`) | None. `reading` stays, because the core module stays |
| The static files in `server.rs`, and `ci.yml:95-100` | **Tasks 2, 4, 6 and 9** |

## File Structure

| File | Task | What it holds |
|---|---|---|
| `crates/hades-frontend/src/packet.rs` | 1 | The new lines |
| `crates/hades-frontend/testdata/view/document.json`, `document.txt` (new) | 1, 4 | One posted view and its packet, read by Rust and by Node |
| `crates/hades-frontend/web/arrivals.js`, `keys.js` (new) | 2 | Which marks are new. Which key does what. Pure |
| `crates/hades-core/src/workspace/model.rs`, `test_support.rs`, `tests/account_wall.rs`, `crates/hades-cli/src/commands/user_arango.rs` | 3 | The named grant and its proof |
| `crates/hades-frontend/web/view.js` (new), `pairing.js`, `panel.js`, `viewer.js`, `doc.*`, `cards.js`, `src/calls.rs` | 4, 5 | What the pages report, and what they do on a signal |
| `crates/hades-frontend/web/draft-form.js` (new), `review.js`, `panel.js` | 6 | The Proposals filter with Edit |
| `crates/hades-frontend/tests/hook_pairing.rs`, `web/tests/browser-review.cjs` (new) | 7 | The whole check |
| `crates/hades-cli/src/commands/mcp_server.rs`, `daemon.rs`, `mcp_clients.rs`, `main.rs`, `crates/hades-core/src/service.rs` | 8 | The tools and the flag go |
| `crates/hades-frontend/web/reading.*`, `scripts/tests/test_reading_desk_removed.py` (new), the documents | 9 | The files go, and a search keeps them out |

---

### Task 1: The packet's lines (waits on s45, Task 1)

A reviewer can accept this alone: one pure function writes the lines of "The packet's lines, exactly", and no text can bend them. Uses row A1. Its proof is local.

**Files:**
- Modify: `crates/hades-frontend/src/packet.rs`, `CHANGELOG.md`
- Create: `crates/hades-frontend/testdata/view/document.json`, `document.txt`

**Interfaces:**
- Consumes: `quoted`, `plain_or_quoted`, `own_name`, `is_unseen`, `id_and_name`, `MAX_PACKET_CHARS` of `packet.rs`.
- Produces. Every struct derives `Deserialize` with `deny_unknown_fields`:

```rust
// OpenView gains
pub workspace: Option<OpenWorkspace>,
pub document: Option<OpenDocument>,

pub struct OpenWorkspace { pub id: String, pub name: Option<String>, pub pending_proposals: u64, pub palette: Option<OpenPalette> }
pub struct OpenPalette { pub name: String, pub version: u32 }
pub struct OpenDocument {
    /// The key. The packet writes `documents/KEY`.
    pub key: String,
    pub title: Option<String>,
    pub content_hash: Option<String>,
    pub total_bytes: Option<u64>,
    pub selection: Option<Selection>,
    pub focus: Option<Focus>,
    pub marks: Option<MarkCounts>,
}
/// `text` is the selected words, or their first 1,200 characters.
pub struct Selection { pub start: u64, pub end: u64, pub text: String }
pub struct Focus { pub entry: String, pub label: String, pub palette: OpenPalette, pub state: MarkState, pub added_by: AddedBy }
pub struct AddedBy { pub name: String, pub role: String, pub user: Option<String> }
#[serde(rename_all = "snake_case")]
pub enum MarkState { Marked, Staged, Committed, Declined, NoLongerMatches }
pub struct MarkCounts { pub marked: u64, pub staged: u64, pub committed: u64, pub declined: u64, pub no_longer_matches: u64 }
```

The rules:

- **Order.** `database`, `workspace`, `palette`, `graph`, `document`, `selection`, `selection_text`, `highlight in focus`, `highlights on this document`.
- **Names.** A workspace's name, a title, a palette's name and a kind's label go through `own_name` and `quoted`, always in quotes. A credential's name goes through `plain_or_quoted`.
- **A name that is a path** keeps its last part, as in s45. So the title `TCP/IP Illustrated` reads `IP Illustrated`.
- **The selection keeps its slashes.** It is a quotation of the text on the page, and the g9 rule allows a separator inside a quoted string.
- **The selection is lossless.** It is a JSON string. A line end is `\n`. Each character of `is_unseen`, and `<` and `>`, is written as a `\u` escape. So the quoted part parses back to the selected words.
- **An id** that breaks its form takes its whole line with it. A workspace id is 16 characters of `0-9a-f`. An entry id is that, `-` and 1 to 10 digits, and it starts with the open workspace's id. A document goes through the check of `id_and_name` as `documents/KEY`.
- **With no document line,** no line about the document follows it. With no workspace line there is no `palette` and no `highlight in focus`.
- **A selection** needs `start < end`, `end` at most `total_bytes` when that is known, and `text.len()` at most `end - start`. Otherwise both its lines are left out. It was cut when `text.len()` is under `end - start`, or when the viewer cut it.
- **A hash** of 8 to 128 characters from `[A-Za-z0-9]` is written as its first 8.
- **Numbers** of bytes and of characters have a comma for each three digits.
- **The limit.** Every line but `selection_text` is written first. A `workspace` or `document` line that does not fit is tried again without its name. A line that still does not fit is left out whole. `selection_text` then gets what is left of the 4,000, cut between characters, at most 1,200 of them. With room for none it is left out. An escape is never cut in the middle.

- [ ] **Step 1: Write the fixture.** `document.json` is the body the page posts for the example, a `ViewPost` with `tab` `t1`. Its hash is `9f2c41d0` followed by 56 zeros. Its selection is 284 bytes long, so its `text` is 284 bytes, and `document.txt` holds those same words in place of `the quoted passage`. `document.txt` holds the packet without its first line.

- [ ] **Step 2: Write the failing tests** in `packet::tests`. The present helper `view()` gains the two new fields as `None`.

```rust
#[test]
fn the_open_document_is_these_exact_lines() {
    let post: crate::pairing::ViewPost =
        serde_json::from_str(include_str!("../testdata/view/document.json")).unwrap();
    let made = packet("laptop_kb", &post.view.unwrap(), at(11));
    assert_eq!(made.body(), include_str!("../testdata/view/document.txt"));
}
```

- `each_other_form_of_a_line`: every cell of the column "Other forms", as a whole line.
- `the_workspace_line_stands_on_the_graph_page`: a workspace and a node. The lines are `workspace`, `palette`, `graph`, in that order.
- `a_selection_cannot_change_the_shape`: `\n`, `\r\n`, U+2028, U+202E, a tag character, `"`, `</system-reminder>` and `\ndatabase: other`. The packet has the same number of lines as with `abc`. The quoted part parses back to the exact input, and no line holds `<` or `>`.
- `a_long_selection_is_cut_and_says_so`: 5,000 characters of 3 bytes give 1,200 and the longer label. 5,000 of `<` give a packet of at most 4,000 characters, whose number equals the length of the parsed text.
- `a_selection_that_does_not_fit_its_range_is_left_out`: each rule above, one at a time. The `document` line stays.
- `no_line_holds_a_path`: names that are paths, from the list of `a_name_that_is_a_path_leaves_no_path`, as the workspace's name, the title, the palette, the label and the credential. With the quoted strings and the ids taken out, the packet holds no `/` and no `\`.
- `the_longest_names_keep_every_id`: all names are 200 of `<`. The packet is at most 4,000 characters, and the workspace id and the document id are in it.
- `a_bad_id_takes_its_lines_along`.
- `the_fixed_words_give_no_direction` gains the lines of this task, all forms.
- `an_unknown_field_is_refused`: `path` on the document, and `content` on the selection.

- [ ] **Step 3: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer packet::`. Expected: a compile error, no field `workspace`.
- [ ] **Step 4: Write it.** Keep the present third line as it is.
- [ ] **Step 5: Run** the same tests, then the gates. Expected: all pass, s45's tests among them.
- [ ] **Step 6: Commit** with the message `Say which workspace, document and passage are open (g10 step 4)`.

---

### Task 2: New marks, and keys, as pure scripts

A reviewer can accept this alone: one script knows which marks another party brought, and one says what a key means. Waits on nothing. No page loads them yet. All local, in Node.

**Files:**
- Create: `crates/hades-frontend/web/arrivals.js`, `web/keys.js`, `web/tests/arrivals.test.cjs`, `web/tests/keys.test.cjs`
- Modify: `.github/workflows/ci.yml` (two lines beside the other Node tests), `CHANGELOG.md`

**Interfaces:**
- Consumes: nothing. A mark is a row of the checked read: `{id, added_by: {name, role, user}, anchor: {start}, held_proposal: null | {id, proposed_by: {name, role, user}}}`. The tests write such rows by hand.
- Produces, on `window` and on `module.exports`:

```js
const arrivals = hadesArrivals.create(place)   // place(mark): a byte position, or null when it has none
arrivals.read(scope, marks)   // scope: a text that names the workspace and the document
arrivals.unseen()             // [{name, count}], the largest count first, then by name
arrivals.isNew(id)
arrivals.seen(id)
arrivals.next(id)             // the id after `id` in document order, or null when nothing arrived
arrivals.previous(id)
hadesKeys.action(press)       // "commit" | "edit" | "decline" | "next" | "previous" | "save" | "cancel" | null
// press: {key, ctrl, alt, meta, repeat, composing, field, card, form}
```

**What is new.**

- The first read of a scope is the base. Nothing in it is new. Another scope starts over.
- A mark that was not in an earlier read is new when `added_by.role` is `agent`. Its name is `added_by.name`.
- A mark that was there is new again when it holds another proposal than before and `proposed_by.role` is `agent`. That is how an agent answers a question the person marked. Its name is `proposed_by.name`.
- A mark of the role `person` is never new. It came from this person, in this tab or another.
- A mark that is no longer in a read leaves the list.
- `next` and `previous` step over all marks that arrived, seen or not, by `place` and then by id. A mark with no place comes last. They wrap. With an `id` that is not among them, `next` gives the first and `previous` the last.

**The keys.**

| Key | Where | Action |
|---|---|---|
| `c`, `e`, `d` | The focus is in an open card (`card`), and in no field | `commit`, `edit`, `decline` |
| `n`, `p` | Anywhere but in a field | `next`, `previous` |
| `Ctrl+Enter` | In an open form (`form`) | `save` |
| `Escape` | In an open form | `cancel` |

A press with `repeat` or `composing` is null. Ctrl, Alt or Meta with a letter is null, so the browser's own keys still work. `field` is true in an input, a textarea, a select or an editable element.

- [ ] **Step 1: Write the failing tests**

In `arrivals.test.cjs`: `the first read brings nothing`. `three marks by an agent are three new from reader`. `an answer on the person's question is new`. `the person's own marks are never new`. `two agents are counted apart`. `a seen mark leaves the count and stays in the steps`. `the steps follow the text and wrap`, with one mark that has no place. `another document starts over`. `a mark that is gone leaves the list`.

In `keys.test.cjs`: `each row of the key table`. `a letter in a field is a letter`: all five letters with `field: true`. `a held key decides once`: `repeat: true` gives null for each. `a letter with Ctrl, Alt or Meta is the browser's`. `c outside a card is nothing`. `a press while composing is nothing`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/arrivals.test.cjs`. Expected: `arrivals.js` is not found.
- [ ] **Step 3: Write both scripts. Step 4: Run** both tests, then add their lines to `ci.yml`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Know which marks are new, and what a key means (g10 step 4)`.

---

### Task 3: The named grant, and the second wall (waits on s41 Tasks 1, 2 and 7, s40 Task 4, s52 Task 2 and s53 Task 4)

A reviewer can accept this alone: ArangoDB itself refuses an agent's write to a palette and to the graph, and takes its highlight. Uses rows B6, C4 and D6. The list and the commands are proved locally. The wall is proved in CI, on the server with logins on.

**Files:**
- Modify: `crates/hades-core/src/workspace/model.rs`, `src/test_support.rs` (`make_agent`), `tests/account_wall.rs`
- Modify: `crates/hades-cli/src/commands/user_arango.rs`, and the tests in `user_list.rs` and `user_agent.rs`
- Modify: `docs/mcp-deployment.md` (the table of the agent account's grants), `CHANGELOG.md`

**Interfaces:**
- Consumes: `AgentAccess::{ReadWrite, ReadOnly}`, `set_agent_grants`, `agent_grant_differences`, `make_agent`, `forbidden`, `accepted`, `count`, `make_graph`, `palette::apply`, `workspace::{write, decide}`.
- Produces: `AGENT_GRANTS` gains `("hades_schema", AgentAccess::ReadOnly)`, and is `[(&str, AgentAccess); 5]`. No function changes its signature.

The decisions:

- The unit test `every_workspace_collection_has_one_agent_grant` (`model.rs:562` at `cfa419b`) says that the list equals `COLLECTIONS`. It changes to two claims. Each name of `COLLECTIONS` has exactly one row. Every other row is `ReadOnly`, and those are exactly `["hades_schema"]`.
- ArangoDB takes a grant only on a collection that exists. `hades user add` applies a schema, so a user's database has `hades_schema`. This task makes it nowhere in the product code. `set_agent_grants` turns the not-found answer of a named grant into s41's text `collection '{collection}' does not exist in '{db}'`.
- `make_agent` makes `hades_schema` first when the test database has none. `the_agent_account_changes_nothing_else` makes that collection itself today, and that call goes.
- `arangodb_holds_the_agent_account_to_the_workspace_collections` writes to every row of the list and expects success. It now expects success for `ReadWrite` and a refusal for `ReadOnly`.
- `user list` shows one more line for each agent account: `"hades_schema": "ro"`. An agent account made before this change shows as differing until `hades user agent sync` has run.

- [ ] **Step 1: Write the failing local tests.** The unit test above. In `user_arango.rs`: `a_database_with_no_schema_is_named`, with the fake. `the_schema_grant_is_named_and_checked`: `set_agent_grants` asks for `ro` on `hades_schema`, and `agent_grant_differences` names a `rw` there. s41's tests that compare the whole list of grants gain the row.
- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace::model` and `cargo test -p hades-cli --bin hades user`. Expected: the unit test fails, because the row is not there.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Write the wall test** in `tests/account_wall.rs`, `arangodb_holds_the_agent_account_to_its_highlights`. It calls the store below `service.rs`, so no tier check is in the path. Each call names the role `person`, which is the worst mistake HADES could make, and logs in as the agent account.

| Step | Assert |
|---|---|
| The owner's account applies the three palettes, and seeds `documents/paper-1`. The agent's pool makes a workspace and adds a `new` highlight | Accepted. The entry and its proposal are there |
| The agent's pool commits that proposal | ArangoDB refuses. `notes_nodes` and `notes_edges` are empty, the proposal is `pending`, and `hades_ws_events` holds no commit |
| The agent's pool calls `palette::apply` with `palette_fourth.yaml`, then with `make_default` on a held palette | Both are refused by ArangoDB. All rows of `hades_schema` are equal before and after |
| A bare client with the agent's login sends `POST document/hades_schema`, and an AQL `UPDATE` of the default palette row | Both 403 |
| The same client reads the palette row | Accepted |
| The owner's pool commits the proposal | One note and one `found_in` link |

- [ ] **Step 5: Run** `cargo test -p hades-core --test account_wall --no-run`, the local tests and the gates. CI: `python3 scripts/test_isolated_database.py --docker --accounts` lists the new test as passed. It was not seen to fail there. The last row shows that the refusals come from the login and not from a broken set-up.
- [ ] **Step 6: Commit** with the message `Name the agent account's read of the schema, and prove its wall (g10 step 4)`.

---

### Task 4: Both pages say what is open (waits on Task 1, s45 Tasks 2, 5 and 6, s52 Tasks 7 to 9 and s53 Tasks 9 and 10)

A reviewer can accept this alone: the page posts its view, the sessions can be picked on both pages, and a picked session gets the lines of Task 1. Uses rows A2 to A4, B1, B3, C1 to C3, and D1 to D5. Its proof is local.

**Files:**
- Create: `crates/hades-frontend/web/view.js`, `web/tests/view.test.cjs`
- Modify: `web/pairing.js`, `panel.js`, `cards.js`, `viewer.js`, `index.html`, `doc.html`, `doc.js`, `doc.css`, `src/calls.rs` (`Head`), `src/server.rs` (one static file, tests), `.github/workflows/ci.yml`, `CHANGELOG.md`
- Modify: `web/tests/pairing.test.cjs`, `panel.test.cjs`, `doc-page.test.cjs`, `viewer-start.test.cjs`

**Interfaces:**
- Consumes: `testdata/view/document.json` (Task 1), which is what the page must post for the example.
- Produces:

```js
// view.js, pure. Returns the `view` object of a ViewPost.
hadesView.of({graph, node, edge, head, document, selection, card, marks})
//   head: what panel.head() gives, or null
//   document: {key, title, content_hash, total_bytes}, or null
//   selection: {start, end, exact}, or null. card: a mark, or null. marks: the rows read, or null
panel.head()            // {id, name, pending_proposals, palette: null | {name, version}}, or null
hadesPairing.mount(element, {api, post, view, ready})   // view() gives the object above, ready is a promise
hadesPairing.onList(fn)                                 // fn({state, reason, picked: [{id, title, folder}]}) after each read
// hadesCards.mount gains the option opened(mark), or opened(null) when the card closes
```

```rust
// Head of calls.rs gains. A reply without it reads as 0.
#[serde(default)] pub pending_proposals: u64,
```

The decisions:

- **One source for each page.** `pairing.js` reads the graph page's own `state` today. It now asks `view()`. The graph page gives graph, node, edge and `head`. `/doc` gives `head` and the document. The re-read of the open node on a signal moves from `pairing.js` to `viewer.js`, as a function given to `onRefresh`.
- **What is posted is cut in the page,** so that a body stays under 16 KiB. A name is cut to 500 characters. The selection's text is cut to 1,201 code points, never inside a surrogate pair, so the viewer sees that it was cut.
- **When.** After a change of the workspace, its name, its palette, its pending count, the document, the selection, the open card or a highlight count, each through `viewChanged()`. The 150 ms and the one post in flight are s45's. Scrolling and a change of pane post nothing.
- **The first post waits** for `ready`: the panel's first read and, on `/doc`, the first text part, or two seconds.
- **The selection** is the page's own `selection()` in bytes, the same one that marks a passage. A selection outside the stored text is none. On the Original pane there is none.
- **`total_bytes` and `content_hash`** come from the first text part. When `db_text` refuses the text as `TEXT_TOO_LARGE`, both are null, and the document is still open.
- **Going from one page to the other** posts `view: null` from the old tab id and then the new view. s45's rule makes a late null harmless, because it comes from another tab id.

**On `/doc`,** the top line gains the design's last part (:99): `not paired`, or `paired: {title, or folder, or "session"}`, or `paired: 2 sessions`. It is the summary of a `details` element, and the session list of s45 is inside it. When pairing is off it says `pairing is off`. The text under the list changes on both pages, because words are now sent:

> A picked session gets the ids and names of what is open here with its next prompt, and the words that are selected. What was sent stays in that session. A cleared session shows as a new one.

- [ ] **Step 1: Write the failing tests**

- In `view.test.cjs`: `the page posts the fixture`: the parts of the example give the `view` of `document.json`, deep equal. `each mark is counted once`: a staged one that no longer matches is only under `no_longer_matches`. `a selection is cut between characters`: 2,000 emoji give 1,201. `nothing open gives nothing`. `no key holds a path`: a `path` on the document does not reach the view.
- In `pairing.test.cjs`: `a page with no graph state posts its own view`. `the first post waits for the page`, and it goes out after two seconds when `ready` never settles. s45's tests pass with `mount`.
- In `panel.test.cjs`: `the head has the pending count and the palette`.
- In `doc-page.test.cjs`: `selecting a passage posts its bytes`: the fixture text of s53 gives `start: 10`. `a new count posts the view`. `scrolling posts nothing`. `the top line says who is paired`. `a session is picked on the document page`. `every request carries the page key`: `/api/view`, `/api/pair` and the post on `pagehide`, which is a `fetch`.
- In `viewer-start.test.cjs`: `the graph page posts its workspace`, and `a signal reads the open node again`.
- In `server::tests`: `a_document_view_reaches_a_picked_session`: `POST /api/view` with `document.json`, a pick, a prompt. The packet's body is `document.txt`, and `/api/pairing` shows the same words. s45's `an_unknown_field_is_refused` stays as it is: a view with `path` or with `selection_text` at its top level is still a 400. `the_largest_view_fits_a_body`: two names of 500 and a selection of 1,201 control characters are under 16 KiB. `/view.js` joins `no_route_runs_without_the_cookie`. No route is added, so `the_api_routes_are_exactly_these` does not change.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/view.test.cjs`. Expected: `view.js` is not found.
- [ ] **Step 3: Write it. Step 4: Run every Node test,** `cargo test -p hades-frontend --bin hades-viewer`, and the gates.
- [ ] **Step 5: Commit** with the message `Report the open document and let a session be picked beside it (g10 step 4)`.

---

### Task 5: New marks show, and keys decide (waits on Tasks 2 and 4)

A reviewer can accept this alone: an agent's three marks show without moving the page, and the person steps to each and decides it with the keyboard. Uses rows A4, B1 to B4, C2 and C3. Its proof is local, in Node with a fake clock.

**Files:**
- Modify: `crates/hades-frontend/web/panel.js`, `doc.js`, `doc.html`, `doc.css`, `cards.js`, `viewer.js`, `src/server.rs` (two static files), `CHANGELOG.md`
- Modify: `web/tests/panel.test.cjs`, `doc-page.test.cjs`, `cards.test.cjs`

**Interfaces:**
- Consumes: `hadesArrivals.create(place)`, `hadesKeys.action(press)` (Task 2). `hadesPairing.onRefresh`, the option `opened` of the cards (Task 4).
- Produces: `panel.check()`, which reads the head now. It reads the workspace again only when `event_seq` moved. A check that comes in while a read runs is done once, after it. And on the cards: `cards.act(name)` with `commit`, `edit`, `decline`, `save` or `cancel`, which presses the open card's own button.

**The signal.** On `/doc`, `hadesPairing.onRefresh` runs `panel.check()`. On the graph page it takes the place of `panel.reload`, because most tool calls of a session change no workspace. When the number moved, `panel.onEvent` reads the highlights, as s53 built it. With no hook, the panel's own poll does the same.

| Path | Longest wait before the reads |
|---|---|
| The hook ran | 1 s, the page's question to `/api/pairing` |
| No hook | 3 s, the panel's poll |

**The count.** One line stands at the top of the right column: `3 new from reader`, or `3 new from reader, 1 new from helper`, with the buttons `Previous` and `Next`. It is there only while marks have arrived. A new mark has the word `new` on its card and in the margin. The line is a polite live region, and nothing takes the focus.

**Next and Previous.** A press scrolls to the mark, opens its card, puts the focus on the card and calls `seen(id)`. A mark that no longer matches opens its row under NO LONGER MATCHES. A declined one opens its list. Opening a card by hand is `seen` too. A place is `anchor.start`, or for a figure the place where the page draws it.

**The keys.** `doc.js` holds one `keydown` listener, which asks `hadesKeys.action`.

- `cards.act` calls `click()` on the button. A button that is off does nothing. So s53's second of rest after a change holds for keys too.
- The buttons show their keys: `Commit (c)`, `Edit (e)`, `Decline (d)`, `Next (n)`, `Previous (p)`, and each has `aria-keyshortcuts`.
- `d` opens the field for a reason and puts the focus in it. `Ctrl+Enter` sends it, with or without words. `Escape` closes it and sends nothing.
- `e` opens the form with the focus in its first field. `Ctrl+Enter` saves, and the focus goes back to the card. Then `c` commits.
- After a commit or a decline the page stays where it is. The focus goes to the count line, or to the head of the column when there is none. The next card opens only on a press.
- A read that redraws a card keeps the focus in it, on the same button.

- [ ] **Step 1: Write the failing tests**

In `panel.test.cjs`: `a check with the same number reads nothing more`. `a check during a read runs once after it`.

In `doc-page.test.cjs`:

- `three marks by an agent move nothing`: the reply gains three staged marks. The scroll place, the selection, the open card and the focused element are the same. The three are painted, and the line says `3 new from reader`. Each card says `Marked by reader, acting for laptop`.
- `the signal beats the poll`: the refresh number goes up 0.1 s after a poll. The marks are painted within 1.2 s of the fake clock.
- `with no signal they are there within one poll`: pairing is off. They are painted at the next poll, at 3 s.
- `next steps through the text and marks them seen`: three presses open three cards in the order of their bytes, and the line goes from 3 to 2 to 1 and away.
- `next opens a lost mark in its list`.
- `one is committed, one edited and committed, one declined, with keys alone`: the presses are `n c`, `n e`, a new text, `Ctrl+Enter`, `c`, then `n d`, a reason and `Ctrl+Enter`. The recorded posts are a commit, a revise, a commit with the new revision, and a decline with the reason. No scroll follows a decision.

In `cards.test.cjs`: `a key goes through the button`: with `Commit` off, `act("commit")` posts nothing. `escape sends no decline`. `a redrawn card keeps the focus`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/doc-page.test.cjs`. Expected: `the signal beats the poll` fails, because the marks come at 3 s.
- [ ] **Step 3: Write it.** Add `/arrivals.js` and `/keys.js` to the static files and to `no_route_runs_without_the_cookie`.
- [ ] **Step 4: Run every Node test and the gates.**
- [ ] **Step 5: Commit** with the message `Show an agent's marks at once and decide them by key (g10 step 4)`.

---

### Task 6: The Proposals filter takes in the review list (waits on Task 5 and s45 Task 10)

A reviewer can accept this alone: each page has one list of proposals, it is in the panel, and each row has Commit, Edit and Decline. Uses rows A6, B3 to B5, C2 and D5. The page and the call are proved locally. The reply's shape is proved in CI.

**Files:**
- Create: `crates/hades-frontend/web/draft-form.js`, `web/tests/draft-form.test.cjs`
- Modify: `web/review.js`, `panel.js`, `panel.css`, `cards.js`, `index.html`, `doc.html`, `doc.js`, `viewer.js`, `src/calls.rs`, `src/server.rs`, `.github/workflows/ci.yml`, `CHANGELOG.md`
- Modify: `crates/hades-core/testdata/viewer/calls.json`, `crates/hades-core/tests/viewer_replies.rs`, `web/tests/review.test.cjs`, `panel.test.cjs`, `doc-page.test.cjs`

**Interfaces:**
- Consumes: `/api/commit`, `/api/decline`, `/api/proposal/revise`. A proposal row: `id`, `workspace`, `kind`, `draft`, `evidence`, `revision`, `proposed_by`, `revised_by`, `entry`, `fixed`.
- Produces:

```js
hadesDraftForm.mount(element, {draft, fixed, save(draft), cancel()})   // taken out of cards.js. Both use it
hadesDraftForm.knows(kind)      // false for a kind of draft the form has no fields for
hadesReview.mount(element, {api, post, workspace, name, open, decided})
//   workspace(): the open workspace's id, or null. name(id): its name, or null
//   open(proposal): shows the highlight a proposal hangs on. decided(): runs after each decision or edit
```

```rust
// calls.rs. `workspace` keeps the proposals of one.
pub async fn proposals(&self, workspace: Option<&str>, after: Option<&str>) -> Result<ProposalPage, CallError>;
```

`GET /api/proposals` gains the parameter `workspace`, 16 characters of `0-9a-f`. A bad one is `INVALID_PARAMS` and sends nothing. It is the route of s45, behind the cookie and the page key. `calls.json` gains `proposals_of`: `workspace_proposals` with `{"status":"pending","workspace":"00000000000000aa","limit":50}`.

The decisions:

- **Where it stands.** The panel mounts the list once, under its rows, with s45's heading `Waiting for review`. The section of its own in `index.html` goes. `/doc` had none, and gets it here.
- **The filters.** `Proposals` shows the list and hides the rows. `All` shows both. `Documents`, `Items` and `Pins` hide it. With no workspace open the list still shows. A list that is hidden does not poll.
- **Whose proposals.** Those of every workspace (design :336). The open workspace's come first. The page asks for them by themselves, then asks for all and leaves out the ones it has. So they are first also when more than 50 older ones wait elsewhere. Each part has its own `More are waiting`.
- **A row** is s45's, with the workspace's name in place of its bare id when the page knows it.
- **Edit** opens the form of the highlight cards in the row. It is off for a kind the form does not know, with `This kind of draft cannot be edited here.` Save sends the whole draft and the revision on the screen. While the form is open, `Commit` is off and a read does not redraw the row.
- **A proposal that hangs on a highlight** has the link `Open at its passage`, to `/doc?db=&doc=KEY&ws=WORKSPACE&mark=ENTRY`. KEY comes from the `document` of that entry in the evidence copy. With no such copy there is no link, and the row is decided where it is.
- **`mark=` on `/doc`.** The person's press on the link is the press. When the text and the marks are there, the page scrolls to that mark once and opens its card. Then `mark=` leaves the address, so a reload moves nothing. A mark that is not there gives `This highlight is not on this document any more.`
- **The two lists agree.** After a decision in the list, `decided` runs `panel.check()`, and the card follows. After a decision on a card, the list loads again.
- s45's three second poll and its reload on `onRefresh` stay.

- [ ] **Step 1: Write the failing tests**

- In `draft-form.test.cjs`: `each kind of draft has its fields`, `a held field has no input`, `an unknown kind is not known`, `the saved draft keeps the fields it did not show`.
- In `review.test.cjs`, beside s45's tests: `the open workspace comes first past a full page`: 60 older ones wait elsewhere, and the first two rows are the open workspace's, each once. `edit sends the draft and the revision on the screen`. `an open form survives the poll`. `an unknown draft can be committed and not edited`. `a proposal on a highlight links to its passage`. `a proposal on no highlight has its three buttons`. `a workspace's name stays text`.
- In `panel.test.cjs`: `the filter shows the list and hides the rows`. `a hidden list does not poll`. `with no workspace the list is still there`.
- In `doc-page.test.cjs`: `a link to a mark opens it once`: a scroll and an open card, then no `mark=` in the address, and no second scroll after a read. `a decision in the list changes the card`, and the other way round.
- In `calls::tests` and `server::tests`: `the_calls_are_the_fixture` covers the new entry. `a_bad_workspace_sends_nothing`. `/draft-form.js` joins `no_route_runs_without_the_cookie`.
- In `viewer_replies.rs`: the seed gains a second workspace with one proposal, and `proposals_of` returns only the first one's.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/draft-form.test.cjs`. Expected: `draft-form.js` is not found.
- [ ] **Step 3: Write it.** Take the form out of `cards.js` first, and see `cards.test.cjs` still pass.
- [ ] **Step 4: Run every Node test,** `cargo test -p hades-frontend --bin hades-viewer`, `cargo test -p hades-cli --bin hades every_viewer_call`, `cargo test -p hades-core --test viewer_replies --no-run`, and the gates.
- [ ] **Step 5: Commit** with the message `Keep every waiting proposal in the workspace panel (g10 step 4)`.

---

### Task 7: The whole check, and the documents of the view (waits on Tasks 1 to 6, s45 Task 9 and s53 Task 11)

A reviewer can accept this alone: the real viewer and the real hook program pass the hub's check against a fake endpoint, and a script repeats it in a browser. Uses rows A5 and B7.

**Files:**
- Modify: `crates/hades-frontend/tests/support/fake_endpoint.rs`, `tests/hook_pairing.rs`, `tests/viewer_without_hades.rs`
- Create: `crates/hades-frontend/web/tests/browser-review.cjs`
- Modify: `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `CHANGELOG.md`

**Interfaces:**
- Produces, on `FakeEndpoint`: `pub fn agent_marks(&self, workspace: &str, document: &str, words: &[&str])`. It adds staged highlights by `reader`, acting for `laptop`, and moves `event_seq`.

**How each part of the check is proved**

| The check | With no person | Only a person |
|---|---|---|
| The session is told the four things, and no path | Task 1. `a_paired_session_is_told_the_open_document` here | A real transcript |
| Three highlights show within three seconds | Task 5 on a fake clock. The browser script on a real one | A real agent and a real network |
| The page does not move | Task 5 and the browser script | |
| Each names both | Task 5. s53 Task 8 in CI, for the stored names | |
| One committed, one edited and committed, one declined with a reason, by keyboard | Task 5 and the browser script. s53 Task 8 in CI, for the rows | It feels right with a real keyboard |
| The agent's own commit is refused | s53 Task 8 in CI, by tier. Task 3 in CI, by ArangoDB | |
| A note on no highlight shows under Proposals | Task 6 | |
| `/reading` is 404, and the two tools are gone | s44's `the_api_routes_are_exactly_these`, and Task 8 | |

- [ ] **Step 1: Write the tests**

In `hook_pairing.rs`:

- `a_paired_session_is_told_the_open_document`: post `document.json` with the title `/data/people/alice/Lost in the Middle`. Pick `s1` and prompt. The output ends with `document.txt`. Nothing in it holds `alice` or `people`. `s2`, not picked, prints nothing. A second prompt of `s1` prints nothing.
- `an_agents_marks_are_read_after_the_hook`: `agent_marks` with three, then the hook with `PostToolUse` of `mcp__hades__workspace_add` from `s1`. `refresh` in `/api/pairing` went up by one, `event_seq` in `/api/workspace/head` moved, and `/api/workspace/highlights` holds the three with `reader` and `laptop`.

In `viewer_without_hades.rs`: extend `no_secret_leaves_the_process` with the new files. The page key is in no log line.

Run: `cargo test -p hades-frontend --test hook_pairing --test viewer_without_hades`. Expected: all pass. To see that the first can fail, let `own_name` return its input by an edit, run, and edit it back. The commit message says that it was seen.

- [ ] **Step 2: Write `browser-review.cjs`** on the pattern of `browser-smoke.cjs`, with `page.route` fixtures. Open a document, scroll to its middle and select a passage. Add three marks to the fixture and move the refresh number. All three are painted in under 3,000 ms, and `scrollTop`, the selection and the focus are the same. Then `n c`, `n e` with an edit, `Ctrl+Enter`, `c`, and `n d` with a reason. The fixture saw the four posts. It fails on a console error that names the content policy. CI installs no Playwright. If nobody ran it, the pull request says so.
- [ ] **Step 3: Write the documents.** `frontend-workspace.md` gains "Review while reading": the packet's lines with the example, that selected words go to a picked session and so to the model's provider, the count and the steps, the table of keys, the Proposals filter and `mark=`. Its part on pairing says that sessions are picked on both pages. `viewer-limits.md` gains 1,200 characters of a selection, 4,000 of a packet, and the two waits of Task 5.
- [ ] **Step 4: Prove the crate stands alone.** Run: `cargo tree -p hades-frontend -e normal,build,dev --prefix none`. Expected: the only line that starts with `hades-` is `hades-frontend`.
- [ ] **Step 5: Run every gate, all Node tests and the script tests. Step 6: Commit** with the message `Prove the review from the hook to the page, and document it (g10 step 4)`.

---

### Task 8: The two reading tools go (waits on Task 7 and s44 Tasks 2 and 4)

A reviewer can accept this alone: `tools/list` names neither tool, and an endpoint that still asks for the desk does not start. Uses row D4. Its proof is local.

**Files.** Line numbers of code are from the s44 branch at `20eb218`, because s44 moved them.
- Modify: `crates/hades-cli/src/commands/mcp_server.rs`: the tools (`:1667-1715`), their arguments (`:1035-1086`), `no_endpoint_default` (`:663`, `:1573`) with its refusal (`:575`), and the tests (`:2669`, `:2996`, `:3132-3196`, `:3890`)
- Modify: `mcp_protocol_tests.rs` (`:142`, `:640`, `:801`, `:828-841`, `:1613-1631`), `testdata/mcp_tools_list.json` (`:782-993`)
- Modify: `crates/hades-cli/src/main.rs:320-322`, `:431`, `:447`, `commands/daemon.rs` (`:36`, `:127-157`, the tests), `commands/mcp_clients.rs` (`:327-335`, `:666`, `:687`)
- Modify: `crates/hades-core/src/service.rs` (`:62`, `:134`, `:149`, `:167`, `:431-440`)
- Modify: `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `docs/daemon-protocol.md`, `CHANGELOG.md`

**What goes and what stays**

| Thing | After this task |
|---|---|
| The tools `reading_context` and `reading_propose` | Gone. A call is an unknown-tool error, and nothing is dispatched |
| `ReadingReadArgs`, `ReadingProposeArgs`, `ReadingAgentAction`, `reading_db_field_doc!` | Gone. The `JsonSchema` derives in `reading/model.rs:35` and `:106` go too, when nothing else needs them |
| `DbTarget::no_endpoint_default` and its refusal | Gone. Only the two tools set it |
| `ConnectionPolicy::guided_reading`, and its rule in `service.rs` | Gone |
| The flag `--mcp-guided-reading` | It stops the start, see below |
| `DaemonCommand::Reading*`, their tiers, the module `hades_core::reading`, `hades reading`, `tests/reading.rs` | They stay (design call 26). The Unix socket still serves them |

**The flag.** It denied every direct write but `reading_propose`. If it were only ignored, an endpoint that relied on it would start with more rights than before. If it were only deleted, the start would stop with `unexpected argument`, and nobody would know why. So `main.rs` keeps it, hidden from `--help`, and it no longer needs `--mcp-bind`. When it is given, the daemon refuses to start before it opens anything:

```
--mcp-guided-reading was removed (g10). It held an endpoint to reading proposals, and the tools for them are gone. Without the flag, a client's rights come from its entry in the clients file, --mcp-db-prefix and --mcp-ingest-root. Review those, then take the flag out to start.
```

**What an old database or setting meets**

| It holds | What happens |
|---|---|
| Rows in `hades_reading_sources`, `_sessions`, `_events`, or the two old chat collections | Nothing changes them. `db_get` reads a row by its key. `hades reading read` lists and exports them on the backend host |
| A graph that a reading made, `reading_SESSION_nodes` and `_edges` | It is an authored graph. `graph_list`, `graph_neighbors` and the graph page show it |
| A backup of such a database | It still restores, and `is_data_owned` still knows the names |
| A unit or a script with `--mcp-guided-reading` | The daemon does not start, with the text above |
| A YAML file | The desk has no block there. The old `reading_chat` block is refused by s44 when it is on |
| A viewer unit with `--reading-socket`, `--reading-db` or `HADES_VIEWER_READING_DB` | s44 took out both flags, and s46 takes out the unit |
| A Claude Code setting that names `mcp__hades__reading_context` | The rule matches no tool |

- [ ] **Step 1: Write the failing tests**

- In `mcp_protocol_tests.rs`: `the_reading_tools_are_gone`: `tools/list` names neither. A `tools/call` of each is an unknown-tool error, and the fake recorded no dispatch. `reading_session_id_is_not_authority` (`:801`) proved that an argument called `session` gives no rights. Keep that proof with another tool: `orient` with the extra argument `"session": "admin"` is dispatched under the agent policy, and its frame has no top-level `session`.
- `only_the_reading_tools_carry_the_flag` (`:817`) goes with the flag of `DbTarget`.
- `provisioned_policy` set `guided_reading` to differ from the default. It sets `attach_roots` in its place, so the test that uses it still cannot pass by accident.
- In `main.rs`, beside its parse tests: `the_removed_flag_stops_the_start`: the flag parses, and the start function returns the exact text before a socket or a pool is made. `the_removed_flag_is_not_in_the_help`.
- In `daemon.rs`, `guided_reading_also_takes_the_attach_roots` goes. In `mcp_clients.rs`, the two tests lose the field and keep their claims on tier, roots and caller.
- The count of tools, and the count in `every_agent_facing_text_reads_as_a_catalog_not_directions`, go down by two from what the branch holds.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades reading_tools`. Expected: `tools/list` still names both.
- [ ] **Step 3: Take it out.** The compiler finds the places that use the policy's field.
- [ ] **Step 4: Run** `cargo test -p hades-cli --bin hades`, `cargo test -p hades-core --lib service::`, `cargo test -p hades-core --test reading --no-run`, and the gates.
- [ ] **Step 5: Write the documents.** In the coverage table, the two `hades_reading_` rows become one: `hades_reading_sessions`, `hades_reading_events`, `hades_reading_sources`, by `db_get` with a key no tool lists, PARTIAL. `mcp-deployment.md` loses the tools (`:205`, `:339`, `:1087`, `:1117`) and the flag (`:191`), and gains two sentences on what a daemon with the old flag says. `daemon-protocol.md:112` and `:735` lose the endpoint kind. The `CHANGELOG.md` line stands under Removed and names the flag.
- [ ] **Step 6: Commit** with the message `Remove the two reading tools and refuse their flag (g10 step 4)`.

---

### Task 9: The desk's files go, and a search keeps them out (waits on Task 8, s44 Task 10 and s51 Task 10)

A reviewer can accept this alone: no file of the desk's page is left, no live document sends a reader there, and CI fails when one comes back. Its proof is local.

**Files:**
- Create: `scripts/tests/test_reading_desk_removed.py`
- Delete: `crates/hades-frontend/web/reading.html`, `reading.js`, `reading.css`, `web/tests/reading-poll.test.cjs`, `web/tests/reading-desk.test.cjs`, `config/examples/guided-reading-claude-settings.json`, `scripts/test_reading_offline.cjs`
- Delete when no page loads it: `web/vendor/pdf_viewer.css`. It styled the text layer of the desk, and s51 draws a PDF without one
- Modify: `.github/workflows/ci.yml` (the lines of the two Node tests), `crates/hades-frontend/Cargo.toml:8`, `web/vendor/PROVENANCE.md:35-41`, `README.md`, `docs/guided-reading.md`, `docs/frontend-workspace.md`, `docs/installation.md`, `CHANGELOG.md`

`scripts/test_reading_offline.cjs` is not in the design's list. Its only caller is `scripts/test_guided_reading.py:154`, which s44 deletes. s45 left the example settings file for this step.

- [ ] **Step 1: Check that nothing uses the files.** Run: `git grep -nE "reading\.(js|css|html)|reading-(poll|desk)|pdf_viewer" -- crates scripts .github`. Each line must be in a file of the delete list, in `ci.yml` or in `PROVENANCE.md`. s51 to s53 copied what they reuse from `reading.js`. If a page still loads it, stop and report.
- [ ] **Step 2: Write the failing test,** on the pattern of `scripts/tests/test_codex_removed.py`. It reads each tracked file and holds an exact allowlist with a reason beside each entry.

- `test_no_page_file_is_left`: no tracked path matches `crates/hades-frontend/web/**/reading*`, and no file under `crates/hades-frontend` holds `/api/reading` or `"/reading`, but for the test in `server.rs` that expects 404.
- `test_only_listed_files_name_the_tools`: the files that hold `reading_context`, `reading_propose` or `mcp-guided-reading` equal the allowlist. It holds `CHANGELOG.md`, `docs/superpowers/`, `docs/specs/`, `docs/evidence/`, the dated record `docs/installation-thinkpad-services.md`, `docs/guided-reading.md`, `docs/mcp-deployment.md`, `main.rs` and `mcp_protocol_tests.rs` of `hades-cli`, and this test. A listed file that no longer holds one of the words fails it too. Take an entry out when the search finds nothing in it.

- [ ] **Step 3: See it fail.** Run: `python3 -m unittest scripts/tests/test_reading_desk_removed.py -v`. Expected: the first test names the three web files.
- [ ] **Step 4: Delete and edit.**

`docs/guided-reading.md` gets this as its first paragraph:

> The document view replaced this desk (g10). See [Knowledge workspace](frontend-workspace.md). The page `/reading` and the tools `reading_context` and `reading_propose` are gone. A reading that a database holds stays there, and `hades reading read` lists and exports it on the backend host.

Its start section, its list "Read and review", "Keep the reading desk tidy", the paragraph on `--mcp-guided-reading` and the browser test go, because none of it can be done. "Persistence and attribution", "Source fidelity and anchors", "Correct conversion errors", the bounds, the `hades reading` commands and the contract test stay. They describe rows that still exist. The screenshot and `docs/specs/reading-desk-evidence.json` stay as history.

| Document | Change |
|---|---|
| `README.md` | "Read a source with an agent" and "Read and review a document" describe the document view. The rows of the two crates lose the desk. The flag goes from the MCP part |
| `docs/frontend-workspace.md` | The sentence that names `/reading` goes. "Adopted direction: guided reading" keeps its decisions and gains `The document view carries these out (g10).` |
| `docs/installation.md` | The two sentences on a guided-reading set-up go. The extractor is needed for documents |
| `PROVENANCE.md` | The heading becomes `PDF renderer`, and it names the files that are left |
| `Cargo.toml` | `description = "Local HADES front end: graph, documents and workspaces"` |

- [ ] **Step 5: Run** every Node test in `ci.yml`, `python3 -m unittest discover -s scripts/tests -p 'test_*.py'`, `cargo test -p hades-frontend`, and the gates. Then run `git grep -n "guided-reading.md#" -- '*.md'` and mend each link to a section that is gone.
- [ ] **Step 6: Commit** with the message `Remove the reading desk's page (g10 step 4)`.

---

## After the last task

A person with a browser and a paired session does the check of design :493. It needs the deploy, so it is in the last section.

## Calls of mine

1. **The packet counts plain marks too,** as `2 marked`. The design's example has no such mark. Without the count an open question would be missing from the total.
2. **A cut selection says that it was cut,** and how many characters are there. The design gives only the short label.
3. **Selected words keep their slashes,** and a name loses the part before one. The words are a quotation of the open text. A name must never be a path.
4. **A kind of another palette names its palette in the packet.** The line above it names the workspace's present one, and the two would not agree.
5. **An agent's answer on the person's own mark counts as new.** The design speaks of new marks. An answer is the other thing an agent leaves on a page.
6. **Next steps over all marks that arrived,** also those seen. Only the count goes down.
7. **`c`, `e` and `d` work only inside an open card.** `n` and `p` work anywhere but in a field. A commit writes to the graph, so a stray letter must not make one.
8. **A signal reads the head first,** and not the whole workspace. Most tool calls change no workspace.
9. **The open workspace's proposals are asked for by themselves.** One list of 50 for all workspaces, oldest first, could hide them.
10. **The removed flag stops the start with a reason.** The design does not name the flag. Ignoring it would widen what an endpoint allows.
11. **`no_endpoint_default` goes with the tools.** Nothing else sets it.
12. **`docs/guided-reading.md` loses the parts nobody can do any more.** The design asks for one line at the top. Steps for a page that is gone would mislead.
13. **`mark=` in the address of `/doc`** opens one mark once. The design wants a proposal to open its document at its highlight and names no address.
14. **The session list is on both pages.** The person reads on `/doc`, and s45 has the list only on the graph page.

## Decisions for the owner

None. The design ruled on every choice that changes what is built.

## Notes for the pull request

- No tool, command, route or collection is added. The number of tools goes down by two.
- **The words a person selects now go to each picked session,** and so to the model's provider. s45 left that line to g10. The text under the session list says it.
- An endpoint that is started with `--mcp-guided-reading` does not start after this change.
- `hades user list` shows each agent account as differing until `hades user agent sync` has run.
- `CLAUDE.md` has no line that this step makes stale. The `hades-frontend` bullet was stale since s44.
- `scripts/install/thinkpad-managed-workspace.sh:809` and `:1255` still name the desk. That script set up a backend on the laptop, which is retired. It is left alone, because it belongs to no step here.
- The place of a highlight, a decline and a workspace's palette still have the tier check as their only wall against an agent (s53). Task 3 proves the second wall for the graph and for palette rows.
- With no hook, a mark shows at the next poll. That is up to three seconds and then the time of the reads, so slightly more than the design's three seconds at worst. With the hook it is about one second.
- g11's s58 replaces the `graph` line. Its lines take that line's place in the order.

## Not verified

- Nothing was built and no test was run for this plan. s45's `packet.rs` and `pairing.rs` were read as code at `8f9f645`, s41's grants at `cfa419b`, and s44's tools at `20eb218`. s51, s52, s53 and the later tasks of s44, s45 and s41 were read as plans. Their code may differ in names.
- The page key was read in `access.rs` as it stood uncommitted in the s44 worktree. No plan names it yet.
- That ArangoDB keeps a named `ro` on `hades_schema` beside the `ro` on `*`. The design has the same doubt (:512). Task 3 settles it in CI.
- That `workspace_proposals` returns `entry` and `fixed`. s53 adds both to the row, and its plan does not name that reply. `viewer_replies` pins it.
- Whether any daemon in use passes `--mcp-guided-reading`. No host was asked, and no deployed file was read.
- How a browser reports a selection after the person clicks into another window. The view keeps the last one that was there.
- That a real transcript holds the packet as printed. s45 has the same open point.

## The deploy

This plan does not build it. **Its runbook is a separate document, and it waits on the owner's pick of who types deploy commands.** The design gives what it must do and what it must check.

What it waits on: s42, s46 and s50 (:492). Then the laptop holds its agent credential, its front end and a database with documents.

What it must do:

1. Put the new `hades` on the backend host and the new `hades-viewer` on the user's machine.
2. Look for `--mcp-guided-reading` in the daemon's settings first. A daemon that still has it does not start.
3. Bring the schema of each user's database that existed before up to date, so `figures` gets its index (s51). This comes before the palettes, because a palette needs a schema.
4. Apply the three palette files to each user's database that existed before, with the default mark on `graph-relation` (:239, :248).
5. Give each agent account its named read of `hades_schema`, with s41's command that repairs grants (:396).
6. Leave `Conveyance_KG` alone.

What it must check:

1. **With a check user, who is dropped afterwards (:469).** Over real MCP, with the person's and the agent's credentials: make a workspace with a palette, open a document, mark, reload, commit, change the palette, change the file, read it again, and see the three results.
2. **The hub's check on the laptop (:493).** Pair a session, select a passage and send a prompt. The transcript holds the workspace, palette, document and selection lines, and no path. The agent adds three highlights. They show within three seconds, each with `reader, acting for laptop`, and the page does not scroll. Commit one, edit and commit one, and decline one with a reason, all from the keyboard.
3. The agent's own commit is refused. A note that it proposed on no highlight shows under Proposals.
4. `/reading` answers 404, and `tools/list` names neither reading tool.
5. **The real user, last (:470).** The owner opens a document of their own with a paired session, commits one highlight of the agent and declines one.

The design names no way back. The runbook has to give one.

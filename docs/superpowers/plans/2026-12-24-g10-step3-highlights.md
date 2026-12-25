# g10 step 3: highlights, and commit on the page. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The person or the agent marks a passage with a kind of the workspace's palette. HADES checks the words against the stored text. A mark that says something about the graph is a staged proposal, and the person commits, edits or declines it on the page.

**Architecture:** A highlight is a fourth kind of workspace entry. Its anchor is a byte range of the stored text and a copy of the words. HADES finds the words before the transaction and compares them again inside it. The kind's effect, which is data, decides which g8 draft is staged beside the entry. A read of one document's highlights compares each one with the text as it is now. The page paints from that read, and its cards call the same tools an agent calls, plus those of the commit tier.

**Tech Stack:** Rust 1.98.1, edition 2024, serde, schemars, `rmcp`, ArangoDB 3.12 stream transactions. In the front end: axum 0.8, plain JavaScript, `node:test`. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-g10-document-view-design.md` on branch `docs/g10-document-view-design` at `8aa1c99`. Sections 5.3, 5.4, 5.6, the s53 parts of 5.1, 5.5, 5.7 and 5.9, the needs table, the s53 checks of section 8, and item 3 of section 9. Approved 2026-12-24. "Design :N" is a line of that file.

**Not in this plan:** The packet lines, the refresh on the hook's signal, the count of new marks with Next and Previous, keys for the card, the Proposals filter, the check with the agent's own ArangoDB account, and the deploy (all s54). `collect(ids)` and "Show on the map" (s58). A box inside a figure. Highlights in code files.

## Before the first task

This branch holds plans only for s44, s51 and s52. It holds no g8 code. The controller merges the named branch before the task that needs it.

| Task | Waits on | Merge first | State when this was written |
|---|---|---|---|
| 1 | Nothing | Nothing | Ready |
| 2 | Nothing | Nothing | Ready |
| 3 | s40 Tasks 1 to 5 | `origin/feat/g8-step2-proposals`, which holds s39 Tasks 1 to 3 | s40 Tasks 1 to 3 are built (`092e07a`) |
| 4 | Tasks 1 and 3, s52 Tasks 1, 2 and 4, s51 Tasks 1 and 3 | `origin/feat/g10-step2-palettes-panel`, with s51 in it | s51 Task 1 is built (`ffea619`, on its local branch). The rest is planned |
| 5 | Task 4 | Nothing more | Waits |
| 6 | Tasks 4 and 5 | Nothing more | Waits |
| 7 | Tasks 5 and 6, s39 Task 6, s40 Task 7, s52 Task 5 | `origin/feat/g8-step1-workspace-store`, finished | Planned |
| 8 | Task 7, s39 Tasks 5 and 7, s40 Task 8, s52 Task 6 | Nothing more | Planned |
| 9 | Task 7, s44 Tasks 5 to 8, s52 Task 7 | The branch that builds s44 | Planned |
| 10 | Tasks 2 and 9, s51 Tasks 4, 7 and 8, s52 Tasks 8 and 9 | Nothing more | Planned |
| 11 | All of the above, s51 Task 10, s52 Task 10 | Nothing more | Waits |

s41 and s45 are not needed. Where s45 may have landed first, the task says what to reuse.

## Assumes from the steps before

The controller checks each row against the finished branch before the task that uses it.

**s39, the workspace store** (plan `2026-12-24-g8-step1-workspace-store.md`)

| Row | What | From its task | Used in |
|---|---|---|---|
| A1 | `EntryKind`, `NewEntry`, `ReadOp::State`, `WriteOp::{Add, Change, Remove}`, `check_entry`, `split_target` in `workspace/model.rs` | 1 | 4, 5, 6 |
| A2 | `write`, `check_targets`, `Tx::{add, change, remove, live_entry, aql, insert, replace, finish}`, `plan_add`, `change_entry`, `state`, `read_page`, `Page`, `ENTRY_BATCH` of 40 and `READ_REPLY_BYTES` of 4 MiB in `workspace/store.rs` | 2 | 4, 5, 6 |
| A3 | An entry row has a field `label`, which is the sender's free text (`store.rs:1131`) | 2 | 4 |
| A4 | `workspace_gate_tests` with `person`, `agent`, `refused`, `passed`, and `tier_refusal` in `service.rs` | 3 | 5 |
| A5 | The tools `workspace_add`, `workspace_change`, `workspace_remove`, `workspace_state`, and `workspace_router` | 6 | 7 |
| A6 | `account_wall_workspace_over_mcp` and its set-up | 7 | 8 |

**s40, proposals** (plan `2026-12-24-g8-step2-proposals.md`)

| Row | What | From its task | Used in |
|---|---|---|---|
| B1 | `Draft`, `NodeDraft`, `EdgeDraft`, `DraftStatement`, `DraftLink`, `Draft::{check, ends, evidence, kind}` and the `MAX_` constants in `workspace/draft.rs` | 1 | 3, 4, 5 |
| B2 | `kg_names`, `kg_endpoint`, `kg_layout`, `ensure_notes_graph` | 1, 2 | 3, 4 |
| B3 | `Proposal`, `ProposalStatus`, `Prepared`, `Tx::{proposal, evidence, missing_end}`, the evidence copy and its list of left out fields, `WriteOp::{Propose, Revise}`, the counters on `Workspace` | 3 | 3 to 6 |
| B4 | `graph_rows`, `GraphRows`, `Draft::prepare_commit`, the ten steps of a commit, `after_graph_change` | 4 | 3, 6 |
| B5 | `DecideOp::{Decline, Retract}`, `Draft::prepare_retract`, `ERASE_ENTRIES` | 5 | 3 |
| B6 | The six proposal tools and `flat_draft` | 7 | 7 |
| B7 | `account_wall_proposals_over_mcp` | 8 | 8 |

**s51, the document page** (plan `2026-12-24-g10-step1-document-view.md`)

| Row | What | From its task | Used in |
|---|---|---|---|
| C1 | `handlers::db_text`, its query with `SUBSTRING_BYTES` and `TO_HEX`, `MAX_TEXT_PART` of 262,144 | 1 | 4 |
| C2 | **To check, not built at `ffea619`:** `db_text` returns `content_hash` as the row's own, else `file_ingestion.content_sha256`, else null. It never returns `source_sha256` | 1, by a ruling after its plan | 4, 6, 10 |
| C3 | **To check, not built at `ffea619`:** `db_text` has a refusal with a name of its own for a text the server cannot cut within its memory limit | 1, by the same review | 4, 6 |
| C4 | `figures.text_offset`, and an index on `figures.parent_key` | 3 | 4, 6 |
| C5 | `TextModel` with `blocks`, each `{kind, text, start, end}` in bytes. Each block is one element with one text node | 4, 7 | 10 |
| C6 | The column IN THE GRAPH, which asks `/api/neighbors` for `notes` when `/api/start` lists it | 8 | 10 |

**s52, palettes and the panel** (plan `2026-12-24-g10-step2-palettes-panel.md`)

| Row | What | From its task | Used in |
|---|---|---|---|
| D1 | `palette::{Palette, Kind, Effect, Field, Held, held, apply}` and `palette_fourth.yaml` | 1, 2 | 4 |
| D2 | `PaletteRef` on the workspace row, and `choose(held, name, version)` in `store.rs` | 4 | 4, 5 |
| D3 | `workspace_palette`, `workspace_palette_list` | 5 | 7 |
| D4 | `Calls::{workspace, workspace_head, palettes, remove_entry}`, the ten routes, `CONFLICT` as 412 and `ACCESS_DENIED` as 403 | 7 | 9 |
| D5 | `hadesPanel.mount`, `panel.{workspace, reload}`, and the poll of `event_seq` | 8 | 10 |
| D6 | The palette bar of `/doc`, whose kinds are not buttons yet | 9 | 10 |

**s44, the viewer over MCP** (plan `2026-12-24-g9-step2-viewer-mcp.md`)

| Row | What | Used in |
|---|---|---|
| E1 | `Calls<E>` with 4 slots, `Endpoint`, `CallError`, `calls.json`, `replies/`, and the tests that pin them | 9 |
| E2 | `guard`: the cookie, `x-hades-database`, and on a write the Origin and `x-hades-workspace: 1` | 9 |
| E3 | The search route, whose hit has `corpus`, `parent_id` and `title` | 10 |

## The anchor, exactly

**What is stored for a highlight.** One row of `hades_ws_entries`, kind `highlight`:

| Field | Holds | Set by |
|---|---|---|
| `target` | `documents/KEY`, or `figures/KEY` | The caller |
| `document` | `documents/KEY`. The same as `target`, or the document of the figure | HADES |
| `exact` | The marked words. For a figure, its caption, at most 2,000 bytes, or an empty text | The caller, after the comparison |
| `start`, `end` | Byte offsets in `full_text`, end not included. Null for a figure | HADES |
| `prefix`, `suffix` | Up to 500 bytes on each side, cut between characters. Empty for a figure | HADES |
| `content_hash` | The hash of the file the document was read from, or null. See "The file hash" | HADES |
| `image_sha256` | The figure row's value. Null for text | HADES |
| `label`, `palette`, `palette_version` | The kind, and the palette it came from | HADES, from the label the caller sent |
| `note` | Words from whoever made it, or null | The caller |
| `on` | For a kind with the effect `field`: the note it belongs to. Null otherwise | The caller |
| `proposal` | The id of the proposal that hangs on it, or null | HADES |
| `sender_label` | What every other entry holds in `label` | The transport's request |

The rest is as on every entry of s39.

**The unit is the byte of UTF-8, everywhere but inside the page.**

| Place | Unit |
|---|---|
| `start` and `end` on a highlight, on the wire and in every reply | Bytes |
| `offset`, `size`, `next`, `total_bytes` of `db_text` (s51 Task 1) | Bytes |
| `chunks.start_char`, `end_char`. The name says character, and the value is a byte (`chunking/mod.rs:26-32`) | Bytes |
| `figures.text_offset` | Bytes |
| AQL `SUBSTRING_BYTES` | Bytes. `SUBSTRING`, `FIND_FIRST` and `LENGTH` count characters and are not used on a text here |
| A position inside one text node of the page | UTF-16 units. `marks.js` turns it into bytes and back, and nothing else does |

One fixture text pins this in Rust, in ArangoDB, over MCP and in the page. It is written here with escapes, and in Rust it reads:

```rust
"\u{e9}\u{65e5}\u{1f600} the marked words, and more."
```

Its first three characters take 2, 3 and 4 bytes. The words `the marked words` start at byte 10, at character 4 and at UTF-16 unit 5. They end at byte 26. A test that finds 4 or 5 has the wrong unit.

**"The words match" means:** the bytes `start..end` of the stored `full_text`, in UTF-8, equal the bytes of `exact`. The comparison is `==` on `&str` in Rust. Nothing is trimmed, folded, normalized or joined. `\r\n` and `\n` differ. An `e` with a combining accent and an accented `e` of one code point differ. A range that starts or ends inside a character matches nothing. AQL's own `==` and search functions are not trusted with this, because they can follow a language's collation.

**The words are always compared with the stored text itself.** The file hash never stands in for that. A new extraction of an unchanged file changes the text and not the hash.

**"Occurs once" means:** the bytes `prefix + exact + suffix` start at exactly one position of the stored text. Positions that overlap count each. The desk's `match_indices` counts `aa` in `aaa` once (`reading/mod.rs:409-410`), and here it is two.

**The results.** They are on the wire as `anchor.result`:

| Wire name | Test | Shown as |
|---|---|---|
| `in_place` | The bytes at the stored offsets equal `exact` | The highlight, painted |
| `found_elsewhere` | Not `in_place`. The stored `prefix + exact + suffix` occurs once | The highlight, painted at the new place, with `Confirm this place` |
| `no_longer_matches` | Anything else: none, more than one, or the document is gone | A row under NO LONGER MATCHES. Nothing is painted |

For a figure, `in_place` means that the figure row is there with the same `image_sha256`. `found_elsewhere` means that exactly one other figure of the document has it.

**The file hash.** Two writers store documents, and they keep it in different fields:

| Writer | Field that holds the hash of the file | When it is absent |
|---|---|---|
| The ordinary one: `orchestrator.rs:734` writes the text, then `ingest.rs` adds `content_hash` in a second write | `content_hash` | Older rows. A file that changed while it was read. The moment between the two writes |
| The profiled one, for a model-bound database (`profiled_documents/mod.rs:255`, chosen by `is_managed` in `admission.rs`) | `file_ingestion.content_sha256` | A row stored from text and not from a file |

`source_sha256` of the profiled writer is a hash of the text, so it is not used here. The hash a highlight stores and the hash a check reads both come from one AQL expression, which is the one of `db_text` (row C2).

`anchor.file_changed` has three values:

| Value | When | Shown as |
|---|---|---|
| `true` | Both hashes are there and differ | `The file changed since this was marked.` |
| `false` | Both are there and equal | Nothing |
| `null` | One of them, or both, is null | `It cannot be told whether the file changed since this was marked.` |

A document with a null hash takes highlights like any other. The design names no rule for it.

**A text that cannot be read.** When the server's memory limit stops the cut, a mark, a move, a commit and a checked read are each refused with the name `db_text` gives it (row C3), and nothing is written. `workspace_state` without `target`, `workspace_proposals`, a decline and a remove read no text and still work.

## Who may do what

The tier check is in `service.rs`, before any request reaches the database. "Store" is a rule inside the transaction, after the lock and before the first write. "ArangoDB" is the grant of the agent's own account, from s41 on.

| Act | Agent | Person | Refused to an agent by | Does ArangoDB refuse it too |
|---|---|---|---|---|
| Add a highlight, with or without a draft | Yes | Yes | | |
| Change its note, or its kind | Yes | Yes | | |
| Change its kind so that its own pending proposal closes | Only the proposer | Only the proposer | Store | No |
| Give it a new place: confirm, or attach again | **No** | Yes | Service, before any read | **No.** The agent account may write `hades_ws_entries` |
| Remove one with no pending proposal | Yes | Yes | | |
| Remove one with a pending proposal | Only the proposer | Only the proposer | Store | No |
| Propose on a highlight, revise a draft | Yes | Yes | | |
| Commit, and retract | **No** | Yes | Tier, before any read | Yes. It may not write `NAME_nodes` or `NAME_edges` |
| Decline | **No** | Yes | Tier, before any read | **No.** It may write `hades_ws_proposals` |
| Change the palette, or a palette row | **No** | Yes, and never a row | Tier (s52) | Only for the row, in `hades_schema` |

An edit alone is a revise, which either party may do (design :273). Edit and then commit is the person's, because the commit is.

## Global Constraints

- Work in the worktree `g10-step3` on branch `feat/g10-step3-highlights`. Line numbers in `workspace/` are from `092e07a`. Others are from `355289d`.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. Each `cargo` line below stands for one with those two in front.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` and `scripts/test_isolated_database.py`. Locally it is compiled with `--no-run`.
- No test and no task touches the database `Conveyance_KG`, a daemon or a real host.
- **A palette is data.** No code matches on a label or on a palette's name. Code matches on the four effects.
- **Nothing reaches the graph but by a commit,** and no read changes a stored anchor.
- **HADES writes the stamp.** `document`, `end`, `content_hash`, `image_sha256`, `palette`, `palette_version`, `proposal`, `added_by` and `status` are refused as unknown fields of a request.
- Every value from a caller reaches ArangoDB as a bind variable. No request path is built from one.
- A size is checked before the bytes are held.
- `hades-frontend` depends on no other HADES crate, in tests too.
- Text from the database reaches a page only through `textContent` or a text node.
- Text an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate. It finds `use the ` inside `because the ` and `refuse the ` as well, so agent texts avoid both.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`.

**The bounds,** each with the place that enforces it:

| What | Bound | Where |
|---|---|---|
| Marked words | 1 to 12,000 bytes, not all blank (design :159) | `check_entry` |
| Context a caller sends | 500 bytes on each side | `check_entry` |
| A highlight's note | 2,000 bytes. With 12,000, a batch of 40 rows could pass s39's 4 MiB reply limit | `check_entry` |
| A statement made from marked words | 2,000 bytes, which is g8's limit for a statement | `build_draft` |
| Highlights in one call | 100, all on one document, inside the 256 KiB of a call | `check_entry`, `prepare_highlights` |
| Live highlights on one document in one workspace | 500 | `Tx::add_highlights`, before the insert |
| Live entries of a workspace, highlights among them | 5,000 (s39). Pending proposals 500 (s40) | The store |
| Statements in one list of a committed note | 40 | The commit of a `field` draft |
| A text that is searched | 16 MiB, the extractor's message limit (`hades-extractor/src/service.rs:57`) | `scan`, from the first part's total |
| One reply of ArangoDB for one part, or one batch of cuts | 2 MiB for a part of 256 KiB. 4 MiB for cuts | The client's response limit, while it is read |
| Memory ArangoDB may use for one cut | 256 MiB | `memoryLimit` of the statement |
| Checked highlights in one page | 100, in the order they were added. A page ends early at 1 MiB | `checked` |
| Held by the daemon for one checked page | Under 8 MiB: 100 rows of at most 17 KiB, one reply of 4 MiB, one page of 1 MiB | `checked` |
| Documents in the counts of a workspace | 500, in the order of their ids | `state` |
| Held by the viewer for one call | One reply of at most 4 MiB (s44) | The MCP client |
| A body with a mark or a draft | 192 KiB. The 16 KiB of s52 cannot hold 12,000 bytes of words once JSON escapes them | The routes of Task 9 |

## Review Focus

1. **A byte is not a character.** Pinned by the fixture text in Tasks 1, 2, 4, 8 and 10.
2. **The document is read again while a call runs.** The call is refused and writes nothing. Pinned by `a_text_that_changed_after_the_search_is_refused` (Task 4) and `a_commit_that_meets_a_new_reading_is_refused` (Task 6).
3. **An agent's refused call wrote nothing.** Pinned by `an_agent_moves_no_highlight` (Task 5), where no request reaches the database, and by `account_wall_highlights_over_mcp` (Task 8), where all rows are compared before and after.
4. **An old mark commits what its card says, whatever the workspace's palette is now.** Pinned by `a_gray_highlight_commits_its_own_draft` (Task 4).
5. **A commit changes a row only in its `is` or `is_not` list.** Pinned by `a_field_commit_changes_one_list_and_nothing_else` (Task 3).
6. **The page never paints words other than the marked ones.** Pinned by `a mark whose words differ from the page is not painted` (Task 10).
7. **The same hash does not mean the same text, and a missing hash does not mean an unchanged file.** Pinned by `a_new_text_with_the_same_hash_is_compared_too` and `a_missing_hash_is_never_unchanged` (Task 6).
8. **A read never moves an anchor.** Pinned by `a_read_changes_no_row` (Task 6).
9. **A selection that crosses blocks, starts inside an emoji or holds a line end.** Pinned by three tests of Task 2.

## Lists that name kinds, statuses or collections

No collection is added. These lists were checked:

| List | Change |
|---|---|
| `COLLECTIONS`, `AGENT_GRANTS` of s41, `is_data_owned`, `CollectionProfile`, `db.purge`, the backup of s33 | None |
| `EntryKind`, `NewEntry`, `check_entry`, `plan_add`, `change_entry` | **Task 4, Task 5** |
| The fields an evidence copy leaves out (s40 Task 3) | **Task 4.** It gains `proposal`. Without that, a decision about one card would count as changed evidence of another |
| `Draft`, `ProposalStatus`, `GraphRows` | **Task 3** |
| `flat_draft` and the texts `kind is node or edge` | **Task 7** |
| The kinds the panel asks for: `item`, `pin`, `note` (s52 Task 7) | None. Highlights stay out of that list |
| `ERASE_ENTRIES` times the largest row under 32 MiB (s40 Task 5) | None. 1,000 rows of at most 17 KiB are about 16.6 MiB. Task 4 pins the row |
| The coverage table (`model-operation-vocabulary.md`) | **Task 7.** The rows of `hades_ws_entries` and `figures` |

## File Structure

| File | Task | What it holds |
|---|---|---|
| `crates/hades-core/src/anchor.rs` (new) | 1 | Finding words in a text that comes in parts. The three results. Pure |
| `crates/hades-frontend/web/marks.js`, `web/tests/marks.test.cjs` (new) | 2 | Selection to bytes, colors, segments, card rows. Pure |
| `crates/hades-core/src/workspace/draft.rs`, `proposals.rs`, `decide.rs` | 3 | `type`, the `field` draft, `withdrawn` |
| `crates/hades-core/src/workspace/highlight.rs` (new) | 4, 5 | The entry, its check, its draft, its changes |
| `crates/hades-core/src/workspace/checked.rs` (new) | 6 | The checked read, the counts, the check in a commit |
| `crates/hades-core/tests/workspace_highlights.rs` (new) | 4 to 6 | The ArangoDB tests |
| `crates/hades-core/src/service.rs` | 5 | The gate for a new place |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json` | 7 | The changed tools |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | 8 | Two credentials, end to end |
| `crates/hades-frontend/src/calls.rs`, `server.rs`, `testdata/viewer/` | 9 | Calls and routes |
| `crates/hades-frontend/web/cards.js`, `web/tests/cards.test.cjs` (new), `web/doc.*`, `web/panel.js` | 10 | The page |
| `web/tests/browser-marks.cjs` (new), the documents | 11 | The whole check |

---

### Task 1: Find words in a text that comes in parts

A reviewer can accept this alone: a pure module says where words are in a text, how often, and which of three results an old anchor has. Waits on nothing. Its proof is local.

**Files:**
- Create: `crates/hades-core/src/anchor.rs`
- Modify: `crates/hades-core/src/lib.rs` (`pub mod anchor;`), `CHANGELOG.md`

**Interfaces:**
- Consumes: nothing.
- Produces:

```rust
pub const MAX_EXACT_BYTES: usize = 12_000;
pub const CONTEXT_BYTES: usize = 500;
/// A search for an exact count stops here. The refusal then says "at least".
pub const COUNT_STOP: u32 = 100;

/// Looks for one needle in a text that arrives in parts.
pub struct Finder { /* the needle, the last bytes seen, the count */ }
impl Finder {
    /// `needle` is not empty. `stop_after` is 2 when only "exactly once" matters.
    pub fn new(needle: String, stop_after: u32) -> Self;
    /// The next part, in order. A part is any length and ends between characters.
    pub fn push(&mut self, part: &str);
    /// Positions where the needle starts, overlapping ones too, up to `stop_after`.
    pub fn count(&self) -> u32;
    /// The byte offset of the first one in the whole text.
    pub fn first(&self) -> Option<u64>;
    /// The count has reached `stop_after`, so more parts change nothing.
    pub fn done(&self) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum Judged {
    InPlace { start: u64, end: u64 },
    FoundElsewhere { start: u64, end: u64 },
    NoLongerMatches,
}
/// The marked words at the stored place, compared byte for byte.
pub fn in_place(exact: &str, cut: Option<&str>) -> bool;
/// What a search for `prefix + exact + suffix` says about words not in place.
pub fn elsewhere(prefix: &str, exact: &str, found: &Finder) -> Judged;
/// Whether the file changed since a mark. None when either hash is missing.
pub fn file_changed(marked: Option<&str>, now: Option<&str>) -> Option<bool>;
/// The first words of a passage as a note's label: runs of white space become
/// one space, then whole words up to 80 bytes. A longer first word is cut
/// between characters.
pub fn first_words(text: &str) -> String;
```

The search, in one way:

- `push` first looks at the join: the kept tail and the first `needle.len() - 1` bytes of the part, moved to a character's edge. Only a hit that starts before the join and ends after it counts there. Then it looks at the part itself. So nothing is counted twice, and no part is copied whole.
- After a hit at `p` the search goes on at the next character after `p`.
- The tail is the last `needle.len() - 1` bytes of everything seen, made longer by up to 3 bytes so that it starts at a character. It grows across parts that are shorter than the needle.
- It uses `str::find`, whose time is linear for one hit. `COUNT_STOP` bounds the repeats. No crate is added.

- [ ] **Step 1: Write the failing tests** in `anchor.rs`:

```rust
const TEXT: &str = "\u{e9}\u{65e5}\u{1f600} the marked words, and more.";

#[test]
fn the_offset_counts_bytes() {
    let mut finder = Finder::new("the marked words".into(), COUNT_STOP);
    finder.push(TEXT);
    assert_eq!((finder.count(), finder.first()), (1, Some(10)));   // not 4, not 5
    assert_eq!(&TEXT[10..26], "the marked words");
}
```

- `every_cut_gives_the_same_answer`: `TEXT`, and a text of 3,000 bytes with the needle three times, cut into two parts at every character, and into parts of 1, 7 and 1,000 characters. The count and the first offset never change. It fails when the join is not searched.
- `a_hit_over_three_parts_is_found`: the middle part is shorter than the needle.
- `overlapping_hits_count_each`: `aa` in `aaa` is 2.
- `the_count_stops`: 1,000 hits with `stop_after` 100 gives 100 and `done()`.
- `bytes_and_nothing_else_match`: an accent in one code point against a combining one, `\r\n` against `\n`, `Words` against `words`, and a word with a space after it are each not in place and not found.
- `the_three_results`: in place. Moved by an insert before it, which gives `FoundElsewhere` with the start of `exact` and not of `prefix`. Gone. There twice, which is `NoLongerMatches`. A `None` cut with no hit.
- `the_wire_names`: `in_place`, `found_elsewhere`, `no_longer_matches`.
- `a_missing_hash_says_nothing`: equal is `Some(false)`, different is `Some(true)`, and with one or both hashes missing it is `None`.
- `first_words_are_a_label`: 80 bytes at most, no line break, a first word of 200 bytes of 3 byte characters cut between two of them, and a blank text gives an empty text.
- `sixteen_mib_are_searched`: a needle of 13,000 bytes at the very end of 16 MiB, and the text `aaaa...` with a needle of 12,000 `a`, which ends at `COUNT_STOP`. The test prints the time and asserts only the answer.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib anchor`. Expected: a compile error, no such items in `anchor`.
- [ ] **Step 3: Write the module.** Its doc comment holds the definition of "match" from "The anchor, exactly".
- [ ] **Step 4: Run** the same tests, then the gates. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Find marked words in a stored text by bytes (g10 step 3)`.

---

### Task 2: The page's model of a mark

A reviewer can accept this alone: a pure script turns a selection into a byte range, and a mark into what is painted and what its card says. Waits on nothing. All local, in Node. The tests make their blocks by hand, in the shape of s51's `TextModel`: `{kind, text, start, end}` with bytes.

**Files:**
- Create: `crates/hades-frontend/web/marks.js`, `web/tests/marks.test.cjs`
- Modify: `.github/workflows/ci.yml:95-101` (one line), `CHANGELOG.md`

**Interfaces:**
- Consumes: nothing.
- Produces, on `window.hadesMarks` and on `module.exports`:

```js
// A place is {block, unit}: the index of a block and a UTF-16 position in it.
rangeOf(blocks, from, to)          // {start, end, exact} in bytes, or null when it is empty or blank
textAt(blocks, start, end)         // the stored text of a byte range, over blocks
look(mark, current, palettes)      // {color, text, filled, dashed, painted}
segments(blocks, marks)            // Map: block index -> [{from, to, ids}] in units, in order, not overlapping
rows(draft)                        // the lines a commit writes, as [{what, text}]
fits(mark, shown)                  // the mark's words equal the shown text at its place
fileLine(mark)                     // the line for file_changed: "" for false, a text for true and for null
relationOk(name)                   // 1 to 64 of a-z, 0-9 and _
```

The decisions:

- `rangeOf` takes the places in either order. A place inside a surrogate pair moves outward, so no half character is marked. `exact` is cut from the blocks and never from `Selection.toString()`, because a browser changes line ends and white space there.
- A selection may cross blocks. The page shows its length, and refuses one over 12,000 bytes.
- `mark` is one row of the checked read (Task 6). `current` is the workspace's palette, `{palette, version, kinds}`. `palettes` is every palette held.
- `fileLine` gives the texts of "The file hash". A missing field counts as null.

**`look`: the color, and what turns gray.**

| The mark was made with | Color | Text |
|---|---|---|
| The workspace's palette, same version | The kind's | `shown_as` |
| The same palette, another version, whose present version holds that label with the same effect, `type`, `relation` and `field` | The present kind's | The present `shown_as` |
| The same palette, another version, and that kind is gone or does something else | `gray` | `{shown_as}, {palette} v{version}` |
| Another palette | `gray` | `{shown_as}, {palette}` |

`shown_as` is that of the palette the mark names. When that palette is not in the list, the label stands in. Gray says one thing: these colors belong to another palette. It is no fault and it blocks nothing.

| `status` | Outline | Painted |
|---|---|---|
| `marked` | Thin line, not filled | Yes |
| `staged` | `dashed: true` | Yes |
| `committed` | `filled: true` | Yes |
| `declined` | | No |
| any, with `no_longer_matches` | | No |

**`rows`: what the card says a commit writes.**

| Draft | Lines |
|---|---|
| `node` | `One note in {graph}: "{label}"`, then `Type: {type}`, `Text: {text}`, one `Is: {text}` and `Is not: {text}` for each statement, and `One link from the note to {to}: {relation}` for each link |
| `edge` | `One link in {graph} from {from} to {to}: {relation}`, then `Text: {text}` |
| `field` | `One statement in the {Is or Is not} list of {node}: {text}` |
| Any other kind, or a field not named here | Its name and its JSON as text, so nothing is committed unseen |

An empty field has no line. `evidence` has none, because the card shows the words. An inferred draft ends with `Inferred: {rationale}`.

- [ ] **Step 1: Write the failing tests**

- `a selection behind wide characters gives bytes`: one block with the fixture text, from unit 5 to unit 21, gives `{start: 10, end: 26, exact: "the marked words"}`.
- `the bytes agree with TextEncoder`: for every pair of places in a mixed text of three blocks, `start` and `end` equal the encoded lengths, and `textAt(start, end)` equals `exact`.
- `half an emoji becomes the whole one`.
- `a selection over two blocks keeps the line ends`: blocks that end in `\r\n`.
- `a selection made backwards is the same range`, and `a blank selection is null`.
- `each row of the gray table`: written with the palettes `lab-notes` version 1 and 2 and a second made-up palette. No shipped palette name is in `marks.js`.
- `each row of the status table`.
- `overlapping marks split into segments`: three marks, one inside another and one over a block's end. The segments of a block are in order and do not overlap, and their texts join to the marked text.
- `five hundred marks on three MiB are split`: the answer is right, and the test prints the time.
- `each draft has its rows`, and `an unknown draft shows its JSON`.
- `a mark whose words differ does not fit`: one byte changed.
- `a missing hash has its own line`: `true`, `false`, `null` and an absent field.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/marks.test.cjs`. Expected: `marks.js` is not found.
- [ ] **Step 3: Write the script. Step 4: Run it again,** then add the line to `ci.yml`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Turn a selection into bytes and a mark into a card (g10 step 3)`.

---

### Task 3: A note's type, the `field` draft and a withdrawn proposal (waits on s40, Tasks 1 to 5)

A reviewer can accept this alone: a proposal can carry a type, a statement for a committed note can be committed and retracted, and a proposal can be closed by its proposer. Uses rows B1 to B5. Shapes are proved locally. Rows are proved in CI.

**Files:**
- Modify: `crates/hades-core/src/workspace/draft.rs`, `proposals.rs`, `decide.rs`, `model.rs`
- Modify: `crates/hades-core/tests/workspace_proposals.rs`, `docs/daemon-protocol.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: s40's draft, commit and retract.
- Produces:

```rust
pub enum Draft { Node(NodeDraft), Edge(EdgeDraft), Field(FieldDraft) }
// NodeDraft gains. It is left out when absent, so an old draft serializes as before.
#[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
pub note_type: Option<String>,

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldDraft {
    #[serde(default = "default_graph")] pub graph: String,
    /// The committed note, as `NAME_nodes/KEY`.
    pub node: String,
    pub field: crate::palette::Field,       // "is" or "is_not"
    pub text: String,
    #[serde(default)] pub evidence: Vec<String>,
}
pub const MAX_NOTE_STATEMENTS: usize = 40;

// ProposalStatus gains Withdrawn, on the wire "withdrawn".
// GraphRows gains
pub statements: Vec<Statement>,
pub(super) struct Statement { pub node: String, pub field: crate::palette::Field, pub row: Value }
// Proposal gains, each `#[serde(default)]`
pub entry: Option<String>,          // the highlight it hangs on. Task 4 sets it
pub fixed: Vec<String>,             // draft fields the kind holds. Task 4 sets it, Task 5 checks it
pub changed_ids: Vec<String>,       // rows a commit changed and did not make

impl Tx {
    /// Close a pending proposal for its proposer. Writes the proposal row and moves the counter.
    pub(super) async fn withdraw(&self, workspace: &mut Workspace, proposal: Proposal) -> Result<(), HandlerError>;
}
```

If s52 Task 1 is not merged yet, make `crates/hades-core/src/palette/mod.rs` hold only `Field`, with s52's derives, and let the merge of s52 replace it.

The rules:

- `type` is 1 to 64 lowercase letters, digits and underscores. It lands on the note row as `type`, and it is left out when the draft has none.
- `Draft::check` for a field: `kg_names(graph)`, then `node` is a key of that graph's node collection, then `text` 1 to 2,000 bytes, then the evidence rule of s40. `ends()` is `[("draft.node", node)]`.
- `prepare_commit` writes only the graph's node collection. It writes no edge.
- **Condition 1 (design :214).** In the transaction the note row is read. Its `_hades.source` is `workspace` and it has a `_hades.proposal`. Otherwise the commit is refused.
- **Condition 2.** The commit appends one statement `{text, entry, proposal, proposed_by, committed_by}` to that list, with `UPDATE` of that one field. No other field of the row changes, `_hades` among them. `created_ids` is empty and `changed_ids` holds the note's id. The receipt gives both.
- **Condition 3.** A retract of a note is refused while one of its lists holds a statement whose `proposal` is another one. A retract of a `field` proposal takes out the one statement that carries its id. When the note or the statement is gone, the id is under `already_gone`.
- `after_graph_change` gets `changed_ids` as well.
- A withdrawn proposal sets `decided_by` to its proposer, `decided_at`, and no reason. It takes no decision and no revise, by s40's text for a decided proposal. It does not hold back a delete.

| Case | Code | Text |
|---|---|---|
| A bad type | `INVALID_PARAMS`, `draft.type` | `1 to 64 lowercase letters, digits and underscores` |
| `node` is not in the graph's notes | `INVALID_PARAMS`, `draft.node` | `a field draft names a note as {graph}_nodes/KEY` |
| The note is not from a workspace commit | `CONFLICT` | `note '{node}' was not made by a workspace commit, and a field draft adds a statement only to one that was` |
| The list is full | `CONFLICT` | `the {field} list of note '{node}' holds 40 statements, the most it can hold` |
| Retract of a note with another's statement | `CONFLICT` | `note '{node}' holds a statement of proposal '{other}', and retract removes no note that another proposal added to` |

- [ ] **Step 1: Write the failing local tests**

- In `draft.rs`: `a_type_is_optional_and_checked`. `a_draft_with_no_type_serializes_as_before`, byte for byte. `a_field_draft_names_a_note_of_its_graph`: `documents/a`, `other_nodes/n` and `notes_edges/e` are refused. s40's test `a_kind_that_is_not_held_is_refused_at_parse` keeps `workspace` and drops `field`.
- In `decide.rs`: `a_typed_note_row_holds_its_type`. `a_field_commit_is_one_statement`: `graph_rows` gives no node, no edge and the exact statement above.
- In `model.rs`: `withdrawn_has_its_wire_name`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace::`. Expected: a compile error.
- [ ] **Step 3: Write it.** Each `match` on `Draft` shows a place that is missing.
- [ ] **Step 4: Write the database tests** in `tests/workspace_proposals.rs`:

- `a_field_commit_changes_one_list_and_nothing_else`: read the whole note row before and after. With the new statement taken out, the two are equal, `_rev` aside. Another note in the graph is unchanged. The statement names the agent as proposer and the person as committer.
- `a_field_commit_sent_twice_adds_one_statement`: the same request id, then a new one, then two at once with `tokio::join!`.
- `a_note_from_kg_add_node_takes_no_statement`: the refusal above, and the row is unchanged.
- `a_field_retract_takes_out_its_one_statement`: two statements from two proposals. The other one stays.
- `a_note_with_anothers_statement_is_not_retracted`: refused. After the field proposal is retracted, the note's retract passes.
- `a_field_commit_broken_part_way_leaves_the_note`: with the schema on `hades_ws_events` that s40's `a_commit_broken_part_way_leaves_no_row` sets.
- `the_forty_first_statement_is_refused`.
- `a_withdrawn_proposal_takes_no_decision`: the test sets the status on the row. Commit, decline and revise are each `CONFLICT`, and `proposals` with `status: withdrawn` returns it.

- [ ] **Step 5: Run** `cargo test -p hades-core --lib workspace::`, `cargo test -p hades-core --test workspace_proposals --no-run`, then the gates.
- [ ] **Step 6: Commit** with the message `Add a statement to a committed note, and a type to a new one (g10 step 3)`.

---

### Task 4: Add a highlight, with its draft (waits on s52 Tasks 1, 2 and 4, and s51 Tasks 1 and 3)

A reviewer can accept this alone: a highlight is stored only when its words are in the stored text, and its proposal is stored with it or not at all. Waits on Tasks 1 and 3 too. Uses rows A1 to A3, B1 to B3, C1 to C4, D1 and D2. Shapes and the draft are proved locally. The rest is proved in CI.

**Files:**
- Create: `crates/hades-core/src/workspace/highlight.rs`, `crates/hades-core/tests/workspace_highlights.rs`
- Modify: `workspace/model.rs`, `store.rs`, `proposals.rs` (the fields a copy leaves out), `mod.rs`, `dispatch.rs` (`text_part`)
- Modify: `scripts/test_isolated_database.py:23` (`workspace_highlights` joins `DATABASE_CONTRACTS`), `docs/daemon-protocol.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `Finder`, `in_place`, `first_words`, `COUNT_STOP` (Task 1). `Draft`, `FieldDraft`, `Proposal.entry` and `.fixed` (Task 3). `palette::held`, `choose`, `Kind`, `Effect`.
- Produces, on the wire:

```rust
// EntryKind gains Highlight. NewEntry gains
/// Words of a document, or a whole figure, marked with a kind of the
/// workspace's palette.
Highlight {
    /// The document, as documents/KEY, or the figure, as figures/KEY.
    target: String,
    /// The kind: a label of the workspace's palette.
    label: String,
    /// The marked words, 1 to 12000 bytes, as the stored text holds them. Absent on a figure.
    exact: Option<String>,
    /// The byte where the words start in the stored text, as db_text counts them.
    start: Option<u64>,
    /// The bytes just before the words, at most 500. They tell apart words that occur more than once.
    prefix: Option<String>,
    /// The bytes just after the words, at most 500.
    suffix: Option<String>,
    /// Text held with the highlight, at most 2000 bytes.
    note: Option<String>,
    /// What the proposal of this highlight holds, where the kind has one.
    draft: Option<HighlightDraft>,
}
/// What the caller can set in the draft that a kind makes. HADES fills in the
/// document, the evidence and the kind's own relation, type or list.
#[serde(deny_unknown_fields)]
pub struct HighlightDraft {
    /// An authored graph. notes when absent.
    pub graph: Option<String>,
    /// For a note: its label, 1 to 200 bytes. The first of the marked words when absent.
    pub label: Option<String>,
    /// The text of the note, the link or the statement. For a note and a statement, the marked words when absent.
    pub text: Option<String>,
    /// For a link: the row it ends at, as collection/key: a node of the graph, a document or a code file.
    pub to: Option<String>,
    /// For a link whose kind names no relation: 1 to 64 lowercase letters, digits and underscores.
    pub relation: Option<String>,
    /// For a statement: the note it belongs to. A pending proposal of this workspace, or a committed note as NAME_nodes/KEY.
    pub on: Option<String>,
    /// Whether the draft is a conclusion and not a reading of the words.
    pub inferred: Option<bool>,
    /// The reasoning, up to 2000 bytes. Required when inferred is true.
    pub rationale: Option<String>,
}
```

  Each `Option` is left out of the JSON when it is absent.
- Produces, inside the crate:

```rust
// dispatch.rs handlers. Taken out of `db_text`, which calls it. The reply of db.text stays as it is.
pub(crate) struct TextPart { pub rev: String, pub content_hash: Option<String>, pub total: u64, pub offset: u64, pub next: Option<u64>, pub text: String }
pub(crate) async fn text_part(pool: &ArangoPool, id: &str, offset: u64, size: u32) -> Result<TextPart, HandlerError>;
/// The AQL expression for the hash of a document's file (row C2). `db_text` and `cuts` share it.
pub(crate) const FILE_HASH_AQL: &str;
/// Gives a stopped cut the name `db_text` gives it (row C3). `text_part` and `cuts` share it.
pub(crate) fn text_error(id: &str, source: ArangoError) -> HandlerError;

// highlight.rs
pub(super) const MAX_SEARCHED: u64 = 16 * 1024 * 1024;
pub(super) const MAX_ON_DOCUMENT: usize = 500;
/// Push every finder over the text of `id`, part by part. Returns the `_rev` read.
pub(super) async fn scan(pool: &ArangoPool, id: &str, finders: &mut [Finder]) -> Result<String, HandlerError>;
pub(super) struct Cut { pub exact: Option<String>, pub prefix: String, pub suffix: String }
pub(super) struct Cuts { pub rev: String, pub content_hash: Option<String>, pub cuts: Vec<Cut> }
pub(super) enum Built {
    Nothing,
    Own { draft: Draft, fixed: Vec<String> },
    Join { proposal: String, field: Field, statement: DraftStatement },
}
pub(super) struct Mark<'a> { pub workspace: &'a str, pub entry: &'a str, pub document: &'a str, pub words: &'a str }
/// Pure. What a kind makes of a mark. One arm for each effect.
pub(super) fn build_draft(kind: &Kind, mark: &Mark<'_>, sent: Option<&HighlightDraft>) -> Result<Built, HandlerError>;
impl Tx {
    /// Cut `spans` out of the text inside the transaction, in one statement.
    pub(super) async fn cuts(&self, id: &str, spans: &[(u64, u64)]) -> Result<Cuts, HandlerError>;
}
```

**Before the transaction,** after s39's look for a repeat:

1. `palette::held`.
2. For a figure, its row: `parent_key`, `image_sha256`, `caption`, `index`.
3. For each highlight with words and no `start`, a `Finder` with `COUNT_STOP`, and one `scan` for all of them. A scan stops when every finder is done. If `rev` differs between two parts, it starts over once, and the second time it is refused.
4. When a kind may stage something: `ensure_notes_graph` for `notes`, then `kg_layout`. The drafts of one call name one graph.

`Prepared.reads` is `documents`, `figures` when one is marked, and what `propose` declares.

**In the transaction,** all before the first insert:

1. The workspace takes writes. Its palette is chosen from the list of step 1 with `choose`. Then each label is looked up in it.
2. `cuts`. The words at each place equal `exact`, in Rust. For words that were searched, `rev` equals the one of the scan.
3. The count of live highlights on the document.
4. The entries by `plan_add`. The offsets, the context, the hash and the palette come from here. `sender_label` takes the call's label, and `label` the kind. Items, pins and notes keep `label` as it is.
5. For each `Own`, a proposal as `propose` writes one, with `entry` and `fixed`. The entry's `proposal` is set. For each `Join`, the staged note is revised once for the whole call.

**The cut,** with all values bound. It has `batchSize` 1 and `memoryLimit` 268435456. `{FILE_HASH_AQL}` stands for the shared constant:

```
LET row = DOCUMENT(@id)
LET total = IS_STRING(row.full_text) ? LENGTH(TO_HEX(row.full_text)) / 2 : 0
RETURN { rev: row._rev, held: IS_STRING(row.full_text), hash: {FILE_HASH_AQL},
  cuts: (FOR s IN @spans
    LET fits = s.end <= total
    LET lead = MIN([500, s.start]) LET tail = MIN([500, total - s.end])
    RETURN !fits ? null : {
      exact: SUBSTRING_BYTES(row.full_text, s.start, s.end - s.start),
      prefix: FIRST(FOR b IN 0..3 FILTER b < lead
        LET c = SUBSTRING_BYTES(row.full_text, s.start - lead + b, lead - b) FILTER c != null LIMIT 1 RETURN c),
      suffix: FIRST(FOR b IN 0..3 FILTER b < tail
        LET c = SUBSTRING_BYTES(row.full_text, s.end, tail - b) FILTER c != null LIMIT 1 RETURN c) }) }
```

A null `prefix` or `suffix` is an empty text. The words of one call hold at most 256 KiB, and 100 contexts at most 100 KiB. Six times that is about 2.1 MiB, under the 4 MiB of the client.

**What each effect makes.** `build_draft` starts from the effect and never from the label:

| Effect | Draft | `fixed` | Fields it takes from `draft` |
|---|---|---|---|
| `nothing` | None | | None. A `draft` is refused |
| `note` | `node`. `label` is `first_words`, `text` is the words, `type` is the kind's. One link to the document, `found_in` | `kind`, `type`, `found_in`, `evidence` | `graph`, `label`, `text`, `inferred`, `rationale` |
| `edge` | `edge` from the document to `to`, with the kind's relation, or the one that was sent | `kind`, `from`, `evidence`, and `relation` when the kind names it | `graph`, `to`, `relation` only when the kind names none, `text`, `inferred`, `rationale` |
| `field`, `on` a committed note | `field` on that note. The graph is the note's | `kind`, `node`, `field`, `evidence` | `on`, `text` |
| `field`, `on` a pending `node` proposal | A statement in that draft, and the highlight in its evidence. No proposal of its own | | `on`, `text` |

`evidence` is the highlight's own id. For a figure the words are its caption. Without one, a note's label is `Figure {index + 1}` and its text is empty. The link of a figure ends at its document (design :431). Then `Draft::check` runs on the result, as for any proposal.

**The refusals.** `InvalidParameter` puts `invalid parameter '{name}': ` in front, and names are `entries[{i}].{field}`. All of them come before a write.

| Case | Code | Text |
|---|---|---|
| Another target | `INVALID_PARAMS`, `target` | `a highlight is on a document or a figure, as documents/KEY or figures/KEY` |
| Words missing, blank or too long | `INVALID_PARAMS`, `exact` | `1 to 12000 bytes, not all blank` |
| `exact`, `start`, `prefix` or `suffix` on a figure | `INVALID_PARAMS`, that field | `a figure is marked whole and holds no words` |
| `start` with `prefix` or `suffix` | `INVALID_PARAMS`, `start` | `a highlight names a start or the words around it, and this one names both` |
| `start` over 2147483647 | `INVALID_PARAMS`, `start` | `at most 2147483647` |
| Context or note too long | `INVALID_PARAMS`, that field | `at most 500 bytes`, `at most 2000 bytes` |
| Two documents in one call | `INVALID_PARAMS`, `entries` | `the highlights of one call are on one document, and this call names '{a}' and '{b}'` |
| Two graphs in one call | `INVALID_PARAMS`, `entries` | `the drafts of one call name one graph, and this call names '{a}' and '{b}'` |
| The words are not at `start` | `INVALID_PARAMS`, `start` | `the stored text of {document} holds other words at byte {start}` |
| Not found | `INVALID_PARAMS`, `exact` | `these words occur 0 times in the stored text of {document}, and a highlight needs exactly 1` |
| Found more than once | `INVALID_PARAMS`, `exact` | `these words occur {n} times in the stored text of {document}, and a highlight needs exactly 1. start, or a longer prefix and suffix, tells them apart` |
| Found 100 times or more | the same | the same, with `at least 100` for `{n}` |
| No stored text | `INVALID_PARAMS`, `target` | `{document} holds no stored text` |
| The server cannot cut the text | The one of `db_text` (row C3) | The one of `db_text` |
| Over 16 MiB, and a search is needed | `INVALID_PARAMS`, `exact` | `{document} holds {n} bytes of text, and words without a start are looked for in at most 16777216` |
| A figure with no `image_sha256` | `INVALID_PARAMS`, `target` | `figure '{key}' holds no picture hash` |
| No such label | `INVALID_PARAMS`, `label` | `'{label}' is not a kind of palette '{name}' version {n}, which holds {labels}` |
| The database holds no palette | `INVALID_PARAMS`, `label` | `database '{db}' holds no palette, so a highlight has no kinds to take` |
| A draft for `nothing` | `INVALID_PARAMS`, `draft` | `the kind '{label}' proposes nothing and takes no draft` |
| A field the effect does not take | `INVALID_PARAMS`, `draft.{field}` | `the kind '{label}' takes no {field}` |
| `edge` with no `to` | `INVALID_PARAMS`, `draft.to` | `the kind '{label}' links this document to a row, and this highlight names none` |
| `edge` with no relation from anyone | `INVALID_PARAMS`, `draft.relation` | `the kind '{label}' names no relation, and this highlight names none` |
| A bad relation | `INVALID_PARAMS`, `draft.relation` | `1 to 64 lowercase letters, digits and underscores` |
| `field` with no `on` | `INVALID_PARAMS`, `draft.on` | `the kind '{label}' adds to a note, and this highlight names none` |
| `on` is not a pending note proposal of this workspace | `INVALID_PARAMS`, `draft.on` | `no pending note proposal '{on}' in workspace '{ws}'` |
| `on` is neither form | `INVALID_PARAMS`, `draft.on` | `a pending proposal id, or a note as NAME_nodes/KEY` |
| A statement over 2,000 bytes | `INVALID_PARAMS`, `draft.text` | `a statement holds 1 to 2000 bytes, got {n}` |
| The document changed after the search | `CONFLICT` | `{document} was read again while this call ran, and nothing was written` |
| 500 are there | `CONFLICT` | `workspace '{ws}' holds {n} live highlights on {document} and takes at most 500. This call adds {m}` |

A staged note takes the limits of its draft: 10 evidence entries and 20 statements in a list. So nine passages can join a note that began as a highlight. The tenth is refused with s40's own text.

The receipt of each entry gains `start`, `end` and `proposal`. For a joined one it gains `joined`, the note's proposal, and `joined_revision`.

- [ ] **Step 1: Write the failing local tests**

- In `model.rs`: `a_highlight_cannot_carry_its_stamp`: each of `document`, `end`, `content_hash`, `image_sha256`, `palette`, `palette_version`, `proposal` and `added_by` is an unknown field. `each_highlight_limit_holds_at_its_edge`. `an_old_add_serializes_as_before`, so a repeat of an old request id still finds its result.
- In `highlight.rs`: `each_effect_makes_its_draft`: the five rows of the table, compared as whole JSON. `every_kind_of_the_shipped_palettes_makes_its_draft`: 13 kinds, read from the files, against a table in the test. `a_kind_nobody_knows_makes_its_draft`: the three of `palette_fourth.yaml`. `each_draft_refusal_has_its_text`.
- `forty_highlight_rows_fit_a_reply`: 40 rows at every limit, all of control characters, serialize under 4 MiB. `a_highlight_row_is_under_17_kib`: the largest row in plain text. `one_highlight_fits_the_evidence_limit`: the largest row is under 128 KiB even escaped.
- With `cursor_mock`, and the replies of s40's `workspace/mocks.rs` for a transaction: `the_text_is_searched_in_parts`: three replies of 256 KiB, and the needle lies over a join. No request asks for `full_text` alone. `a_text_over_16_mib_is_refused_after_one_part`: one request was made. `a_text_that_changes_between_parts_starts_over_once`. `a_text_that_changed_after_the_search_is_refused`: the mock gives one `rev` to the scan and another to the cut. The refusal is the text above, and the transaction is aborted with no insert sent. `a_text_the_server_cannot_cut_is_refused_by_name`: the mock answers the scan, and then the cut, with ArangoDB's memory limit error. The code is that of `db_text`, and no insert is sent.
- s51's tests of `db.text` pass unchanged.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace::highlight`. Expected: a compile error.
- [ ] **Step 3: Write it.** `store.rs` only routes to `highlight.rs`.
- [ ] **Step 4: Write the database tests** in `tests/workspace_highlights.rs`. `setup` applies the three palettes and the fourth, seeds `documents/paper-1` with the fixture text, a `content_hash` and two figures, and makes a workspace with `graph-relation`.

- `words_alone_land_on_the_right_bytes`: the agent sends `the marked words`. The row has `start` 10 and `end` 26. `prefix` is the 10 bytes before and `suffix` is `, and more.`. The hash is the document's.
- `a_start_is_compared_in_bytes`: `start: 10` passes. 4, 5, 9 and 11 are each refused with the text above, and 1, which is inside the first character, too. No entry and no event is written.
- `a_db_text_offset_is_a_highlight_start`: the `offset` of a part read with `db.text`, plus the words' place in it, passes. So does a chunk's `start_char`.
- `words_that_occur_twice_are_refused_with_the_count`, and with a longer prefix they pass.
- `other_bytes_are_not_the_words`: a combining accent, `\n` for `\r\n`, a capital and a space after.
- `the_stamp_of_both_writers_is_the_file_hash`: a row with `content_hash`. A row with `source_sha256` and `file_ingestion.content_sha256`, whose highlight holds the second. A row with `source_sha256` alone, whose highlight is made and holds null. It fails when a text hash is taken for a file hash.
- `a_highlight_and_its_proposal_are_one_write`: a `new` mark by the agent. The entry names the proposal and the proposal names the entry. The entry, the proposal and the event each hold `reader`, `agent` and `laptop`. The graph holds nothing. Then, with a schema on `hades_ws_proposals` that refuses every row, a second mark leaves no entry, no proposal and no event.
- `a_mark_that_proposes_nothing_has_no_proposal`.
- `a_commit_of_each_effect`: `new` writes one node and one `found_in` edge. `claim` writes the type. `matches` writes one edge with `matches`. `link` writes the caller's relation. `rests_on`, of the fourth palette, writes `rests_on`. Each row holds the highlight as evidence, and names who proposed and who committed.
- `a_field_highlight_joins_a_staged_note`: in a `reading-v1` workspace. The note's draft gains the statement and the evidence and goes to revision 2, by the caller. The highlight has no proposal. The note's commit holds the words.
- `a_field_highlight_on_a_committed_note_has_its_own_proposal`.
- `a_label_outside_the_palette_is_refused`: `is` in the `graph-relation` workspace, with the whole text.
- `a_gray_highlight_commits_its_own_draft`: stage `matches`, change the palette to `content-kind`, and compare the entry row. It is unchanged. The commit writes `matches`.
- `one_bad_highlight_adds_none`: 100 entries, the last with a wrong word.
- `the_five_hundred_and_first_is_refused`, and after one remove it passes.
- `a_figure_is_marked_whole`: its hash and caption are on the row, and its `found_in` link ends at the document.
- `a_repeat_returns_the_first_result`: also after the document's text has changed.

- [ ] **Step 5: Run** `cargo test -p hades-core --lib`, `cargo test -p hades-core --test workspace_highlights --no-run`, then the gates.
- [ ] **Step 6: Commit** with the message `Mark a passage, and stage what its kind says (g10 step 3)`.

---

### Task 5: Change, move and take back a highlight (waits on Task 4)

A reviewer can accept this alone: each party can do to a highlight what "Who may do what" says, and nothing else. Uses rows A1, A2, A4 and B3. The gate and the plan of a change are proved locally. The rows are proved in CI.

**Files:**
- Modify: `workspace/highlight.rs`, `model.rs`, `store.rs`, `proposals.rs`, `crates/hades-core/src/service.rs`
- Modify: `crates/hades-core/tests/workspace_highlights.rs`, `docs/daemon-protocol.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `build_draft`, `Built`, `scan`, `Tx::cuts` (Task 4). `Tx::withdraw` (Task 3).
- Produces:

```rust
// WriteOp::Change gains, each `Option`, left out when absent
label: Option<String>, draft: Option<HighlightDraft>,
exact: Option<String>, start: Option<u64>, prefix: Option<String>, suffix: Option<String>,
target: Option<String>,
// `note` is a field of a pin and of a highlight now.
// WriteOp::Propose gains
entry: Option<String>,        // the highlight the proposal hangs on
impl WriteOp {
    /// The call gives a highlight another place: any of exact, start, prefix, suffix, target.
    pub fn moves_a_highlight(&self) -> bool;
}
/// Pure. What a change of kind does to the proposal that is there.
pub(super) enum Before { Free, Own { pending: bool, committed: bool, mine: bool }, Joined { pending: bool, committed: bool } }
pub(super) enum After { Label, Stage, Revise, WithdrawThen, LeaveThen, Same }
pub(super) fn plan_change(before: &Before, new: &Built, same_label: bool, draft_sent: bool) -> Result<After, HandlerError>;
```

**A change of kind.** The new label is a kind of the workspace's present palette. The highlight takes that palette's name and version.

| Before | New effect | Who | What happens |
|---|---|---|---|
| No proposal, or one that is declined, retracted or withdrawn | `nothing` | Either | The label changes |
| The same | `note`, `edge`, or `field` on a committed note | Either | A new proposal, whose proposer is the caller. After a decline the same label does this too |
| The same | `field` on a staged note | Either | It joins that note |
| Its own pending proposal | `note`, `edge`, or `field` on a committed note | Either | The draft and `fixed` are replaced. The revision goes up by 1, with `revised_by` |
| Its own pending proposal | `nothing`, or `field` on a staged note | The proposer | The proposal is withdrawn, then as in the first or third row |
| Joined to a pending note | Any | Either | Its statement and its evidence leave that draft, as a revision. Then as if it had none |
| Committed, on its own or with its note | Any | Nobody | Refused |
| The same label, still pending, and no `draft` | | Either | `changed: false`. An edit that was made is not lost |

"The proposer" is the caller whose name, role and user equal `proposed_by`.

**A new place.** It is the person's (design :187, :424). `service.rs` refuses the call when `moves_a_highlight()` and the grant is below `Decide`, beside the tier check and before any request. The words go through the same search and the same cut as in Task 4. The document stays the same one. A text highlight takes words, and a figure takes `target`. The row gets new offsets, context, hash and words. The label and the palette stay. A pending proposal that it holds or has joined records its evidence again and goes up by one revision, because s40 promises that a revision never changes under its number. The draft's own text stays, and its card shows it. Every other proposal that cites the highlight keeps its old copy, and its commit is refused by s40's rule until someone revises it.

**A remove.**

| The highlight | Who | What happens |
|---|---|---|
| Has no pending proposal | Either, as for any entry (s39) | It is removed. A committed note stays |
| Has its own pending proposal | The proposer | It is removed, and the proposal is `withdrawn`, in one transaction |
| The same | Anyone else | Refused |
| Joined a pending note | Either | It is removed, and its statement leaves the draft as a revision |

**A proposal that hangs on a highlight.** `propose` with `entry` sets both names. The highlight is live, is in the draft's evidence, and has no pending or committed proposal. Its kind sets no rule for this draft, so `fixed` holds only `evidence`. That is how an agent answers a question the person marked (design :267).

**A revise** of a proposal with `fixed` may not change what is named there. `kind` is the draft's kind. `found_in` is the link to the document. `evidence` means the highlight stays in it.

| Case | Code | Text |
|---|---|---|
| An agent moves a highlight | `ACCESS_DENIED` | `the place of a highlight is changed only by the credential that owns database '{db}'. This credential is an agent of '{user}'.` |
| A remove, or a change that would close it, by another | `CONFLICT` | `highlight '{id}' holds pending proposal '{p}' of '{name}', and only its proposer takes it back. The credential that owns database '{db}' can decline it` |
| A change of a committed one | `CONFLICT` | `highlight '{id}' is committed as proposal '{p}', and its kind stays until that is retracted` |
| A highlight field on another entry | `INVALID_PARAMS`, that field | s39's `a {kind} holds no {field}` |
| `draft` with no `label` | `INVALID_PARAMS`, `draft` | `a draft goes with a label. The draft of a pending proposal is replaced by revise` |
| Another document | `INVALID_PARAMS`, `target` | `a highlight stays on its document, and '{target}' is not of {document}` |
| Revise of a held field | `CONFLICT` | `proposal '{id}' comes from the kind '{label}', which holds its {field}` |
| `entry` is not live, or not in the evidence | `INVALID_PARAMS`, `entry` | `no live highlight '{id}' in this draft's evidence` |
| `entry` has a proposal | `CONFLICT` | `highlight '{id}' holds proposal '{p}', which is {status}` |

- [ ] **Step 1: Write the failing local tests**

- In `workspace_gate_tests`: `an_agent_moves_no_highlight`: for each of `exact`, `start`, `prefix`, `suffix` and `target`, `refused(agent(), ..)` is the text above. `refused` also proves that no request reached the database. The person's call passes the gate. It fails when the check moves into the store. `an_agent_changes_a_kind`: a change with only `label` passes the gate for `agent()`.
- In `highlight.rs`: `each_row_of_the_change_table`, over `plan_change`. `a_held_field_is_not_revised`: each name in `fixed`.
- In `model.rs`: `an_old_change_serializes_as_before`, and the same for `propose`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Write the database tests.** `everything(&pool)` returns all rows of the four `hades_ws_` collections, `notes_nodes` and `notes_edges`, sorted by id.

- `only_the_proposer_takes_a_staged_mark_back`: the person's remove of the agent's mark is refused, and `everything` is equal before and after. The agent's remove passes. The entry is removed, the proposal is `withdrawn`, `pending_proposals` went down by one, and there is one event. Then the same with the two parties changed over.
- `a_change_to_a_quiet_kind_closes_the_proposal_for_its_proposer_only`.
- `a_change_of_kind_replaces_the_draft`: `new` to `matches`. Revision 2, the reviser is named, and a commit of revision 1 is refused.
- `a_gray_mark_takes_a_present_kind_only`: after the palette changed, `new` is refused with the present labels, and `claim` passes. The row then names `content-kind` version 1.
- `a_field_mark_leaves_the_note_it_joined`: the statement and the evidence are gone, and the note's revision is one higher.
- `a_declined_mark_can_be_staged_again`, and `a_retracted_one_is_a_plain_mark`.
- `a_committed_mark_keeps_its_kind`, and its remove leaves the note.
- `the_person_confirms_a_new_place`: put a sentence of 30 bytes before the words. The change writes offsets 30 higher, the new hash, revision 2 and one event. The pending proposal is one revision higher and holds the new copy. Its commit passes.
- `the_person_attaches_a_mark_again`: other words of the same document. The old words are in the history.
- `an_answer_hangs_on_a_question`: the person marks `question`, the agent proposes with `entry`. Both rows name each other.
- `two_decisions_at_once_agree`: `tokio::join!` of the proposer's remove and the person's decline. The proposal has exactly one closing status, and the counter went down by one.

- [ ] **Step 5: Run** the local tests, `cargo test -p hades-core --test workspace_highlights --no-run`, then the gates.
- [ ] **Step 6: Commit** with the message `Change, move and take back a highlight (g10 step 3)`.

---

### Task 6: The checked read, the counts, and the check in a commit (waits on Tasks 4 and 5)

A reviewer can accept this alone: a read says for each highlight of a document whether its words are still there, and a commit refuses one whose words are gone. Uses rows A2, B3, B4, C2 and C3. The page's bounds are proved locally. The three results are proved in CI.

**Files:**
- Create: `crates/hades-core/src/workspace/checked.rs`
- Modify: `workspace/model.rs` (`ReadOp::State`), `store.rs` (`read`, `state`), `decide.rs` (steps 2 and 6 of a commit), `mod.rs`
- Modify: `crates/hades-core/tests/workspace_highlights.rs`, `docs/daemon-protocol.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `in_place`, `elsewhere`, `file_changed`, `Judged`, `Finder` (Task 1). `scan`, `Cuts`, `FILE_HASH_AQL`, `text_error` (Task 4).
- Produces:

```rust
// ReadOp::State gains
#[serde(default)] target: Option<String>,
pub const CHECKED_MAX: u32 = 100;
const DRAFT_BATCH: usize = 10;
pub(super) async fn checked(pool: &ArangoPool, id: &str, target: &str, kinds: &[EntryKind], removed: bool, after: u64, limit: u32) -> Result<Value, HandlerError>;
/// Outside the transaction: judge each highlight of a proposal's evidence.
/// Refuses one that no longer matches. Returns the `_rev` of each document read.
pub(super) async fn check_evidence(pool: &ArangoPool, proposal: &Proposal) -> Result<Vec<(String, String)>, HandlerError>;
```

**With `target`,** the read returns the live entries that point at it, and for a document the highlights on its figures too. The order is `seq`, oldest first. `limit` is 1 to 100, default 100. A page ends early at 1 MiB. `more` is the `after` of the next page. The reply gains `document`: `{id, held, content_hash, total_bytes}`. Each live highlight gains three fields that no row holds:

| Field | Holds |
|---|---|
| `anchor` | `{result, start, end, target, file_changed}`. `start` and `end` are where the words are now, and null when they are nowhere. `target` is the figure as it is now. `file_changed` is true, false or null |
| `status` | `staged`, `committed` or `declined`, from its proposal or from the note it joined. Otherwise `marked`. A retracted and a withdrawn proposal give `marked` |
| `held_proposal` | The proposal with its draft and `fixed`, and without its evidence. For a joined highlight, the note's proposal, with `joined: true`. Null when there is none |

The steps:

1. One statement gives the workspace, the keys of the page and one more, and the document's `_rev`.
2. The rows, 40 at a time.
3. The cuts at the stored offsets, 40 at a time, compared in Rust. When the text did not change this is the whole check, and no text is searched. It runs whatever the hashes say.
4. For those not in place, one `scan` with one `Finder` each, `stop_after` 2. For figures, one query on `parent_key` for the `image_sha256` of up to 100 figures.
5. The proposals, 10 at a time, without `evidence`, until the page is full. A draft is at most 64 KiB, and six times that when it is all control characters, so ten are under the 4 MiB limit.
6. If `_rev` moved between steps 1 and 4, the read starts over once. The second time it is `CONFLICT`: `{document} is being read again, and its highlights cannot be compared at this moment`.

When the document is gone, `document.held` is false, every highlight is `no_longer_matches`, and `file_changed` is null. When its text cannot be cut, or is over 16 MiB and a search is needed, the read is refused by name, as in Task 4. No highlight is reported as lost for that reason.

**Without `target`** the read is as before, and `limit` stays at 500. The first page gains `highlights`: `[{document, marked, staged, committed, declined}]`, at most 500 documents by id, and `highlights_partial`. It counts toward the 1 MiB before the entries do. It holds no count of lost words, because that would search the text of every document.

**In a commit.** `check_evidence` runs in step 2, outside the transaction, over the highlights in the evidence. There are at most 10. In step 6 the transaction, which declares `documents` as read, reads `_rev` of each of those documents and refuses the commit when one moved. A highlight that is `in_place` or `found_elsewhere` passes. `file_changed` never decides a commit. The row holds the evidence as it was marked.

| Case | Code | Text |
|---|---|---|
| The words are gone | `CONFLICT` | `proposal '{id}' cites highlight '{entry}', whose words are no longer in the stored text of {document} exactly once` |
| A new reading in between | `CONFLICT` | `{document} was read again while this commit ran, and nothing was written` |

- [ ] **Step 1: Write the failing local tests**

- `a_target_page_holds_at_most_100`: 101 is `limit must be 1..=100, got 101`. With no target, 500 passes.
- With `cursor_mock`: `a_document_that_did_not_change_is_not_searched`: no request holds a part query. `one_search_serves_the_whole_page`: 100 lost highlights over a text of three parts make three part requests. `a_page_stops_before_a_mebibyte_and_reads_no_more_drafts`. `a_commit_that_meets_a_new_reading_is_refused`: the mock gives one `rev` outside the transaction and another inside. No insert is sent. `a_text_that_cannot_be_cut_loses_no_highlight`: the read is refused by name and holds no `no_longer_matches`.
- `each_status_comes_from_its_proposal`: the five statuses and none, for its own and for a joined one.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace::checked`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Write the database tests:**

- `a_new_reading_gives_the_three_results`: four highlights. The new text keeps the first at its bytes, moves the second behind a new sentence with a 4 byte character in it, changes one letter of the third, and holds the fourth twice. The results are `in_place`, `found_elsewhere` with the exact new bytes, and `no_longer_matches` twice. `file_changed` is true on all four.
- `a_read_changes_no_row`: `everything` is equal before and after that read.
- `a_new_text_with_the_same_hash_is_compared_too`: the words are gone and `file_changed` is false.
- `a_missing_hash_is_never_unchanged`: marked with null, and marked with a hash whose row then lost it. Both are `in_place` with `file_changed` null. A profiled row with a new `file_ingestion.content_sha256` gives true, and one with only a new `source_sha256` gives false.
- `a_figure_is_found_by_its_picture`: the figure keys change places after a new reading. Then its picture is there twice, and it no longer matches.
- `a_document_that_is_gone_keeps_its_marks`: every stored word comes back.
- `highlights_page_without_loss`: 250 of them come back in pages of 100, 100 and 50, none twice.
- `a_workspace_counts_its_highlights_by_document`.
- `a_commit_of_lost_words_writes_nothing`: refused with the text above. `everything` is equal before and after. A decline of it passes.
- `a_commit_of_moved_words_passes`: the row's evidence holds the old offsets and the old hash.

- [ ] **Step 5: Run** the local tests, `cargo test -p hades-core --test workspace_highlights --no-run`, then the gates.
- [ ] **Step 6: Commit** with the message `Say which highlights still match their document (g10 step 3)`.

---

### Task 7: The tools say it (waits on s39 Task 6, s40 Task 7 and s52 Task 5)

A reviewer can accept this alone: an MCP client marks, reads and takes back highlights with the tools that are there. No tool is added, so the count stays. Waits on Tasks 5 and 6. Uses rows A5, B6 and D3. Its proof is local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`
- Modify: `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: the wire shapes of Tasks 3 to 6. The doc comments in `NewEntry::Highlight` and `HighlightDraft` are schema text, and Task 4 gives them.
- Produces, on the tools:

| Tool | New arguments |
|---|---|
| `workspace_state` | `target` |
| `workspace_add` | None. `entries` takes the kind `highlight` |
| `workspace_change` | `highlight_label`, `draft`, `exact`, `start`, `prefix`, `suffix`, `target` |
| `workspace_propose` | `entry`, `type`, `node`, `field` |
| `workspace_revise` | `type`, `node`, `field` |

On `workspace_change` the argument `label` is the sender's free text already (s39), so the kind is `highlight_label`. On the wire both are plain `label`s of their own objects. `flat_draft` takes `field` as a third kind, and its refusal becomes `kind is node, edge or field, not '{kind}'`.

**The texts, exactly.**

`workspace_add` gains, after its sentence on a note:

> A highlight marks words of a document, or a whole figure, with a label of the workspace's palette, as workspace_palette lists them. The words are compared byte for byte with the stored text db_text returns. start is the byte they begin at. Without start, prefix, the words and suffix together occur exactly once in the text, and any other count is refused with the count. HADES records the offsets, up to 500 bytes on each side and the document's content_hash. A label whose effect is note, edge or field also stages a proposal in the same call, and nothing of it is in the graph until the credential that owns the database commits it. A field label on a pending note proposal joins that draft and has no proposal of its own.

Its refusals gain, before `more than 100 entries`:

> a label the palette does not hold, words the stored text does not hold, a text too large for the server to cut, highlights on more than one document in one call, a document with 500 live highlights in the workspace,

`workspace_change`, whole:

> Changes one entry: an item's excerpt, a pin's note or seen flag, a note's text, or a highlight's note, kind or place. highlight_label is a label of the workspace's present palette, and draft sets what its proposal holds. A new kind replaces the draft of the pending proposal. A kind that proposes nothing closes it as withdrawn, which only its proposer can do. exact with start, or with prefix and suffix, gives a highlight new words on the same document, and target gives a figure highlight another figure of it. A new place is held for the credential that owns the database, so an agent's credential is refused it. revision is the entry's revision as workspace_state reports it, and a stale one is refused with CONFLICT. Refused: a field the entry's kind does not hold, a new kind for a committed highlight, and a removed entry.

`workspace_remove` gains, after `Nothing is erased.`:

> A highlight with a pending proposal is removed only by the proposer, and the proposal closes as withdrawn. For any other credential it is refused, and the refusal names the proposer. A highlight that joined a pending note takes its words out of that draft.

`workspace_state` gains, before its sentence on `kinds`:

> The first page counts the highlights of each document by status. target keeps the entries on one row. For a document it also compares each highlight with the stored text as it is now and returns anchor: in_place, found_elsewhere with the new bytes, or no_longer_matches. anchor.file_changed says whether content_hash differs from the one recorded, and is null when either is missing. status is marked, staged, committed or declined, and held_proposal holds the draft. With target a page holds at most 100 entries. A read changes no highlight.

`workspace_propose` gains, after `An edge takes from, to, relation and text.`:

> A node can also carry a type. A field takes node, field and text: one statement for the is or is_not list of a note that a workspace commit made. entry names a highlight in evidence that the proposal hangs on.

Its `kind is node or edge.` becomes `kind is node, edge or field.` `workspace_revise` gains, before `Returns the new revision.`:

> A proposal that came from a highlight keeps what its kind holds: the draft's kind, its document, and the type, relation or list the palette names.

`workspace_commit` gains to its refusals:

> a highlight whose words are no longer in the stored text exactly once, and a field draft on a note that no workspace commit made

and before `Held for`:

> A field draft creates no row. It adds one statement to a note, whose id comes back under changed_ids.

`workspace_retract` gains, before `Held for`:

> For a field draft it takes out the one statement. A note that holds a statement of another committed proposal is refused.

`workspace_proposals`: `pending (the default), committed, declined or retracted` becomes `pending (the default), committed, declined, retracted or withdrawn by its proposer`.

The argument texts:

| Argument | Text |
|---|---|
| `target` on state | `A row as collection/key. Keeps the entries that point at it.` |
| `highlight_label` | `A highlight's new kind: a label of the workspace's palette.` |
| `draft` | `What the proposal of the new kind holds. The words of the highlight fill what is absent.` |
| `exact`, `start`, `prefix`, `suffix` | The texts of Task 4 |
| `target` on change | `For a figure highlight: another figure of the same document, as figures/KEY.` |
| `entry` | `A highlight entry id, one of evidence.` |
| `type` | `The kind of note, 1 to 64 lowercase letters, digits and underscores.` |
| `node` | `For a field draft: the committed note, as NAME_nodes/KEY.` |
| `field` | `For a field draft: is or is_not.` |

The instructions paragraph gains: `A highlight is a workspace entry on a document's stored text, and workspace_state with target says which ones still match.`

- [ ] **Step 1: Write the failing tests** in `mcp_protocol_tests.rs`:

- `a_highlight_reaches_the_dispatcher_as_sent`: the fixture words with the characters before them as `prefix`. The frame parses as a `WriteRequest`, and the emoji is whole.
- `a_highlight_label_is_not_the_senders_label`: `workspace_change` with both. The frame has `params.label` and `params.operation.label`, each with its own value.
- `a_field_draft_is_flat`: `kind: field` with `to` is refused before dispatch, with s40's text for a field of another kind.
- `the_stamp_is_refused_over_mcp`: an entry with `content_hash` never reaches the dispatcher.
- `every_agent_facing_text_reads_as_a_catalog_not_directions` passes over the new texts, with the same tool count.
- `the_new_refusals_read_as_a_catalog`: every refusal of Tasks 3 to 6, with values filled in.
- `the_largest_checked_page_fits_the_reply`: a page of 1 MiB of plain text goes through `envelope_result`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades highlight`. Expected: unknown argument, or a missing variant.
- [ ] **Step 3: Write it. Step 4: Run** `cargo test -p hades-cli --bin hades commands::mcp_`, then the gates.
- [ ] **Step 5: Write the documents.** The vocabulary names the four statuses, the three results, the three values of `file_changed` and the `field` draft. `mcp-deployment.md` gets one paragraph with the table "Who may do what", for the clients `laptop` and `reader`.
- [ ] **Step 6: Commit** with the message `Mark and check passages over MCP (g10 step 3)`.

---

### Task 8: Two credentials, end to end (waits on s39 Tasks 5 and 7, s40 Task 8 and s52 Task 6)

A reviewer can accept this alone: over real MCP the agent marks, the person decides, and no refused call wrote anything. Waits on Task 7. Uses rows A6 and B7. Its proof is CI, on the server with logins on.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs`

**Interfaces:**
- Consumes: the set-up of `account_wall_palettes_over_mcp`, with the credentials `laptop` and `reader`.
- Produces: `account_wall_highlights_over_mcp`. The runner finds it by its `account_wall_` prefix.

- [ ] **Step 1: Write the test.** `rows()` reads every row of the four `hades_ws_` collections, `notes_nodes` and `notes_edges` with the test's own root client.

| Step | Assert |
|---|---|
| Apply the three palettes. Seed `documents/paper-1` with the fixture text, and `documents/paper-2` | |
| `reader` makes a workspace and marks `the marked words` as `new`, with words alone | `start` is 10, `end` is 26. One proposal is pending. The entry, the proposal and the event name `reader`, `agent`, `laptop` |
| `reader` marks as `matches` with `to` `documents/paper-2` | A second proposal |
| Keep `rows()`. `reader` calls `workspace_commit`, `workspace_decline`, and `workspace_change` with `start` | Each is `ACCESS_DENIED` with its exact text. `rows()` is equal |
| `laptop` calls `workspace_remove` on the first mark | `CONFLICT`, and it names `reader`. `rows()` is equal |
| `reader` adds an entry with `added_by`, and one with `content_hash` | Both are refused. `rows()` is equal |
| `laptop` commits the first | One note and one `found_in` link. The stamp names `reader` as proposer, `laptop` as its user and as committer |
| `reader` calls `graph_neighbors` on `documents/paper-1` in `notes` | The note is there |
| `laptop` changes the palette to `content-kind`, then commits the second | The edge has the relation `matches` |
| `reader` marks as `claim` and removes it | The proposal is `withdrawn` |
| The document's text is replaced and the words are gone. `reader` calls `workspace_state` with `target` | `no_longer_matches`, with the stored words |

If s41 is merged, add after the fourth row: `reader`'s own login sends an insert to `notes_nodes` straight to ArangoDB, and it is refused. The same login's change of a row in `hades_ws_entries` passes. So the test says in code that the place of a highlight has one wall. If s41 is not merged, leave it out and say so in the pull request. s54 has the check in its list.

- [ ] **Step 2: Compile it.** Run: `cargo test -p hades-cli --test codebase_lifecycle --no-run`. Expected: it compiles. CI runs it with `--accounts`. The fourth row fails when a tier changes, or when the gate of Task 5 moves behind a write.
- [ ] **Step 3: Run the gates and commit** with the message `Prove over MCP who may decide a highlight (g10 step 3)`.

---

### Task 9: The viewer's calls and routes (waits on s44 Tasks 5 to 8 and s52 Task 7)

A reviewer can accept this alone: the viewer reads, makes and decides highlights for the person, through fixed calls that JSON files pin. Waits on Task 7. Uses rows D4, E1 and E2. The calls are proved locally. The reply shapes are proved in CI.

**Files:**
- Modify: `crates/hades-core/testdata/viewer/calls.json`, `crates/hades-core/tests/viewer_replies.rs`, `crates/hades-frontend/src/calls.rs`, `src/server.rs`, `CHANGELOG.md`
- Create: `replies/highlights.json`, `highlight_added.json`, `proposal_decided.json` beside `calls.json`

**Interfaces:**
- Consumes: the tool arguments of Task 7.
- Produces, on `Calls<E>`:

```rust
pub async fn highlights(&self, id: &str, doc: &str, after: u64) -> Result<Marks, CallError>;
pub async fn mark(&self, id: &str, mark: NewMark, request_id: &str) -> Result<Value, CallError>;
pub async fn change_mark(&self, change: MarkChange, request_id: &str) -> Result<Value, CallError>;
pub async fn revise(&self, proposal: &str, revision: u64, draft: Value, request_id: &str) -> Result<Value, CallError>;
pub async fn commit(&self, proposal: &str, revision: u64, request_id: &str) -> Result<Value, CallError>;
pub async fn decline(&self, proposal: &str, revision: u64, request_id: &str, reason: Option<&str>) -> Result<Value, CallError>;
pub async fn retract(&self, proposal: &str, revision: u64, request_id: &str) -> Result<Value, CallError>;
pub struct Marks { pub document: MarkedDocument, pub marks: Vec<Value>, pub event_seq: u64, pub more: Option<u64> }
pub struct MarkedDocument { pub held: bool, pub content_hash: Option<String>, pub total_bytes: u64 }
// Page of s52 gains
pub highlights: Vec<Value>,
```

`commit` and `decline` are the signatures of s45's Task 10. If s45 is merged, use its two methods and its two routes, and add only the rest.

| Route | Body | Tool |
|---|---|---|
| GET `/api/workspace/highlights?id=&doc=KEY&after=N` | | `workspace_state` with `target`, `kinds: ["highlight"]`, `limit: 100` |
| POST `/api/highlight/add` | `{id, doc, label, start, exact, draft?, note?}`, or `{id, figure, label, draft?, note?}` | `workspace_add` with one entry |
| POST `/api/highlight/change` | `{id, entry, revision}` and `{label, draft?}`, or `{start, exact}`, or `{figure}`, or `{note}` | `workspace_change` |
| POST `/api/proposal/revise` | `{proposal, revision, draft}` | `workspace_revise`, with the draft's fields as flat arguments |
| POST `/api/commit` | `{proposal, revision}` | `workspace_commit` |
| POST `/api/decline` | `{proposal, revision, reason?}` | `workspace_decline` |
| POST `/api/retract` | `{proposal, revision}` | `workspace_retract` |

The decisions:

- A remove uses s52's `/api/workspace/remove`.
- A body refuses unknown fields. No body can name a tool, a caller, a database or a request id. A body with words or a draft is at most 192 KiB, and the three decisions keep s52's 16 KiB. The size is checked while the body is read.
- `doc` and `figure` are keys. The viewer builds `documents/KEY` and `figures/KEY`.
- The page always sends `start`. So a mark made on the page needs no search on the backend.
- In `revise`, the draft's `label` goes to the argument `label`, as s40 gives it.
- `marks` pass through as they are. The viewer checks no label, no color and no status.
- One press is one request id, `viewer-` and 32 hex digits. A lost answer is not sent again.

- [ ] **Step 1: Extend the fixtures.** `calls.json` gains one entry for each call, and two each for the add and the change of a figure. The words are the fixture text's, with `start` 10.
- [ ] **Step 2: Write the failing tests**

- In `calls::tests`: `the_calls_are_the_fixture` covers the new entries. `a_mark_with_unknown_words_passes_through`: a palette and a status the viewer never saw. `a_bad_key_or_proposal_sends_nothing`.
- In `server::tests`: the seven routes join `the_api_routes_are_exactly_these` and `no_route_runs_without_the_cookie`, and the six writes join `a_write_needs_its_header_and_origin`. `twelve_thousand_control_characters_fit_a_body`. `a_body_over_192_kib_is_refused`. `a_body_with_a_stamp_is_refused`: `added_by`, `content_hash`, `db`, `request_id`. `a_conflict_keeps_its_text`: 412 with the endpoint's words.
- In `viewer_replies.rs`: the seed gains one staged and one lost highlight, and one whose document has no hash. The three files are compared by shape.

- [ ] **Step 3: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer highlight`. Expected: a compile error.
- [ ] **Step 4: Write it. Step 5: Run** the tests, `cargo test -p hades-core --test viewer_replies --no-run`, and the gates.
- [ ] **Step 6: Commit** with the message `Give the viewer the highlight calls (g10 step 3)`.

---

### Task 10: Mark, decide and see it on the page (waits on s51 Tasks 4, 7 and 8, and s52 Tasks 8 and 9)

A reviewer can accept this alone: a person marks words, sees them painted, and commits, edits or declines the card. Waits on Tasks 2 and 9. Uses rows C2, C5, C6, D5, D6 and E3. Its proof is local, in Node.

**Files:**
- Create: `crates/hades-frontend/web/cards.js`, `web/tests/cards.test.cjs`
- Modify: `web/doc.html`, `doc.js`, `doc.css`, `panel.js`, `web/tests/doc-page.test.cjs`, `panel.test.cjs`, `src/server.rs` (two static files), `.github/workflows/ci.yml`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `hadesMarks` (Task 2), the routes of Task 9, `TextModel.blocks`, `hadesPanel`.
- Produces: `panel.onEvent(fn)`, where `fn(event_seq)` runs after each read of the panel that found a new number. And:

```js
const cards = window.hadesCards.mount(element, {
  post, reload,                 // reload reads the highlights again
  show(mark),                   // scrolls the text to a mark. Only a press calls it
  selection(),                  // {start, end, exact} or null
});
cards.draw({marks, palette, palettes, document})
cards.open(id)                  // opens the card of a mark. Only a press calls it
```

**Marking.** A selection in the text turns the kinds of the palette bar into live buttons. `mousedown` keeps the selection, as in `web/reading.js`. The buttons are off with no workspace open, with no selection, over 12,000 bytes, and while one mark is under way. Beside them the bar says why: `Open a workspace to mark a passage.` or `The selection holds {n} bytes, and a mark holds at most 12000.`

| Effect | A press |
|---|---|
| `nothing`, `note` | Marks at once |
| `edge` | Opens the target picker first. With no relation in the kind, it also asks for a name, checked by `relationOk` |
| `field` | Opens the note picker first |

The target picker lists the panel's rows that a link can end at: `documents/`, `codebase_files/` and `notes_nodes/`. Below them is a search on the marked words, cut to 500 characters, through the viewer's search route. The note picker lists the staged notes of this workspace and the committed notes under IN THE GRAPH. A figure has a `Mark` button on its box, which marks it whole with the same steps.

**Painting.** `segments` splits a block's text node into `mark` elements. The text of the block stays the same, character for character. The kind's words stand in the margin beside the block and never in it. Before a mark is painted, `fits` compares its words with the page's own text. When they differ, or the reply's `content_hash` or `total_bytes` is not that of the loaded text, nothing new is painted. The notice line says `This document was read again. The marks shown are for the text on this page.` with the button `Show the new text`. `fits` is the rule that counts, because the hash can stay the same over a new text.

**The right column,** in this order:

| Part | Holds |
|---|---|
| `STAGED` | One card for each, in document order. Its head has `Commit all of mine ({n})` |
| `COMMITTED` | A count that opens to a list. Each has `Retract` |
| `NO LONGER MATCHES` | The stored words, the kind, who and when. `Remove`, and `Attach to the selected words` while there is a selection |
| `MARKS` | A count that opens: marks that propose nothing |
| `DECLINED` | A count that opens, with the reason |
| A line | `{n} highlights here were made with {palette}`, for each other palette |

**A card shows:** the color and the words of the kind. The marked words, 600 characters with `Show all`. `Marked by {name}`, or `Marked by {name}, acting for {user}` when the role is `agent`. The same for who proposed and who revised, when they differ. The note. The line of `fileLine`, when there is one. Then `A commit writes:` and the lines of `rows`. A joined highlight says `Goes with the note "{label}"` and links to that card.

| Action | What it sends | After it |
|---|---|---|
| `Commit` | The proposal and the revision on the screen | `Committed.` The highlights, `/api/start` and the `notes` neighbors are read again, so the note shows under IN THE GRAPH |
| `Edit` | A form with every field of the draft but those in `fixed`. `Save` sends a revise | The card shows the new revision. `Commit` is off while the form is open |
| `Decline` | The revision and an optional reason of up to 2,000 bytes | The mark is no longer painted, and moves to `DECLINED` |
| `Change kind` | The kinds of the present palette, with the pickers | The draft is replaced |
| `Remove` | s52's route | Off for a pending proposal of another, with `Only {name} takes this back. Decline closes it.` |
| `Confirm this place` | The words and the new start | Only on `found_elsewhere` |

- `Commit all of mine` takes the staged marks whose `added_by`, `proposed_by` and `revised_by`, when there is one, are all of the role `person`. It commits them one after the other, in document order. One that fails stays staged and shows its reason, and the rest go on. An agent's mark is never in it.
- `Commit` is off on a mark that no longer matches, with `The marked words are not in the text any more, so a commit is refused.` Decline stays on.
- A committed mark whose words are gone says `The note was made from text this file no longer has.`
- When the read of the highlights is refused because the text cannot be cut, the column shows the endpoint's text in place of the parts, and no mark is shown as lost.
- 412 shows the endpoint's text and reads again. When a reload brings another revision, the card says `Changed since you opened it`, and its buttons are off for one second. A lost answer reads again and says `The answer was lost. The page shows what is stored.` No press is sent twice.
- A card that is being edited is not redrawn by a read. No read scrolls, opens a card or changes the selection.

**Reading.** The page reads all pages of the document's highlights on load, after each of its own writes, and when `panel.onEvent` runs. One read runs at a time, and a late answer for another document or workspace is dropped. A document has at most 500 marks, so at worst about 40 MiB arrive in pages of 1 MiB.

**The panel's document row** says `3 staged, 4 committed`, from the counts of Task 6, and `no highlights` when there are none. For the open document the page adds `1 no longer matches`.

- [ ] **Step 1: Write the failing tests**

In `cards.test.cjs`, with a stand-in for the document and a recording `post`:

- `a card shows who, the words and every row a commit writes`: for the three drafts, and for one with an unknown field.
- `commit sends the revision on the screen`, `decline sends its reason`, `edit sends the whole draft`.
- `a held field cannot be edited`: each name in `fixed` has no input.
- `an open edit survives a read`, and `commit is off while it is open`.
- `commit all takes the person's own and goes on after a failure`: five marks, where one is the agent's, one was revised by the agent and one is refused. Two calls succeed, one failure is shown, and two are untouched.
- `lost words cannot be committed and can be declined`.
- `a mark with no hash says it cannot be told`: with `file_changed` null the line is there, and `Commit` is on.
- `a mark of another is not offered for removal`.
- `a stale revision reads again`, `a lost answer is not sent again`.
- `text with markup stays text`: words, a note, a reason, a label and a name with `<img src=x onerror=alert(1)>`.

In `doc-page.test.cjs`:

- `a marked passage sends bytes`: the fixture text, and the body holds `start: 10` and `the marked words`.
- `painting adds and drops nothing`: after 40 marks, some over two blocks, the joined text equals the stored text.
- `each kind asks for what it needs`: with the fourth palette. It fails if the page knows a label.
- `a change of palette turns old marks gray and keeps their words`.
- `a mark whose words differ from the page is not painted`: also when the hash and the length are the same.
- `a new reading does not move the page`: `scrollIntoView` was not called, the old text stays, and the button loads the new one.
- `a mark by an agent moves nothing`: the scroll place, the selection and the open card are the same after a read that adds three.
- `a committed mark shows its note in the graph column`: also when `/api/start` did not list `notes` at load.
- `a refused read loses no mark`.
- `with no workspace the bar sends nothing`.

In `panel.test.cjs`: `onEvent runs once for a new number`, `a document row counts its highlights`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/cards.test.cjs`. Expected: `cards.js` is not found.
- [ ] **Step 3: Write it.** `cards.js` holds no fetch of its own. Add both scripts to the static routes and to `no_route_runs_without_the_cookie`, and the new test file to `ci.yml`. s52's test `no_source_names_a_palette` covers the new files.
- [ ] **Step 4: Run every Node test and the gates.**
- [ ] **Step 5: Commit** with the message `Mark a passage and decide its card on the page (g10 step 3)`.

---

### Task 11: The whole check, and the documents (waits on Tasks 1 to 10, s51 Task 10 and s52 Task 10)

A reviewer can accept this alone: the real viewer program passes the hub's check against a fake endpoint, and a script repeats it in a browser.

**Files:**
- Modify: `crates/hades-frontend/tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs`
- Create: `crates/hades-frontend/web/tests/browser-marks.cjs`
- Modify: `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `docs/model-operation-vocabulary.md`, `CHANGELOG.md`

**How each part of the check is proved**

| The check | With no person | Only a person at a browser |
|---|---|---|
| Either party marks with a kind of the palette | Tasks 4 and 8 in CI, Task 10 | Selecting with a real mouse, over two paragraphs and in a table |
| The words are compared with the stored text | Tasks 1 and 4 | |
| A graph mark is staged, and the person commits, edits or declines | Tasks 3, 5 and 8 in CI, Task 10 | The card reads well, and it is clear what a commit writes |
| A committed New mark shows as a note on its document | Task 8 in CI. Task 10, `a committed mark shows its note in the graph column` | It shows without a reload |
| A mark whose words were edited away is listed | Task 6 in CI, Task 10, and `lost_words_are_listed` here | The real path: edit a file, read it again through g13, and look |
| Both marks turn gray and keep their labels | Tasks 2, 4 and 10 | Gray can be told from the seven colors, and dashed from filled |

- [ ] **Step 1: Write the tests** in `viewer_without_hades.rs`. The fake endpoint keeps entries and proposals in memory and answers in the shapes of the reply files.

- `a_mark_is_made_committed_and_seen`: mark, read, commit, and the neighbors hold the note.
- `lost_words_are_listed`: the fake's text changes. The next read says `no_longer_matches`, and its commit is 412 with the text.
- `an_agent_credential_in_the_viewer_decides_nothing`: `ACCESS_DENIED` becomes 403 for each of the three decisions, with the endpoint's words.
- Extend `no_secret_leaves_the_process` with the new routes and files.

Run: `cargo test -p hades-frontend --test viewer_without_hades`. Expected: all pass. To see that the second can fail, let the fake answer `in_place` always by an edit, run, and edit it back.

- [ ] **Step 2: Write `browser-marks.cjs`** on the pattern of `browser-smoke.cjs`, with `page.route` fixtures: select words behind an emoji with the mouse, mark, reload, see the dashed outline, edit, commit, see the fill, change the palette, see gray, load a new reading, and see the lost mark in its list. It fails on a console error that names the content policy. CI installs no Playwright. If nobody ran it, the pull request says so.
- [ ] **Step 3: Write the documents.** `frontend-workspace.md` gains "Mark a passage": the kinds, the card, the three results, what gray means, what the line about the file means, who may do what, and how to take a mark back. `viewer-limits.md` gains 12,000 bytes, 500 marks on a document, 100 in a page and 192 KiB.
- [ ] **Step 4: Prove the crate stands alone.** Run: `cargo tree -p hades-frontend -e normal,build,dev --prefix none`. Expected: the only line that starts with `hades-` is `hades-frontend`.
- [ ] **Step 5: Run every gate, all Node tests and the script tests. Step 6: Commit** with the message `Prove highlights end to end, and document them (g10 step 3)`.

---

## After the last task

These need a real backend and a person:

1. Do the check of design :489 in a real browser, step by step, with a file that is edited and read again.
2. Mark a passage of a real PDF whose text has tables and long lines.
3. Mark one passage on a document of several megabytes, by words alone, and look at how long the search takes.

## Calls of mine

1. **Only the person gives a highlight a new place.** The design leaves that to "the person's click" (:187, :424) and does not list it among an agent's writes (:295). An agent takes its own mark back and makes a new one.
2. **A draft sent with a highlight is a short form,** not g8's whole draft. The caller cannot know the entry's id, which the evidence needs. HADES fills in the document, the evidence and what the palette holds.
3. **A note mark with no draft gets one made from the words.** An edge mark with no target is refused, because there is nothing to link to.
4. **A proposal that came from a mark keeps what its kind holds** when it is revised. Otherwise an edit could change what a kind commits, which the design rules out (:49).
5. **`found_elsewhere` can be committed.** The design refuses only a mark that no longer matches (:270).
6. **Overlapping occurrences count each.** This is stricter than the desk.
7. **A highlight's note holds 2,000 bytes,** where a pin's holds 12,000. The reason is s39's batch of 40 rows.
8. **500 highlights on one document in one workspace, one document in one call, one graph in one call, 40 statements in a list.** None was measured.
9. **A move of a mark raises the revision of its pending proposal.** So a commit from an old card is refused, and the draft's own text stays.
10. **`Commit all of mine` leaves out a mark that an agent revised.**
11. **The page has `Retract` in the committed list,** and lists for plain and declined marks. The design's screen names neither place, and its rules need both (:271, :272).
12. **The panel shows lost words only for the open document.** For all of them each read would search every text.
13. **`draft` on `workspace_change` is an object,** as `entries` and `links` are. As flat arguments its `label` and `text` would collide with two that are there.
14. **An answer that hangs on a mark** is named by `entry` on `workspace_propose`. The mark's own kind sets no rule for it.
15. **The sender's free text on a highlight row is `sender_label`,** because `label` is the kind there (design :163).
16. **A checked read of a text that cannot be cut is refused whole.** To report its marks as lost would be false, and the design has no fourth result.

## Decisions for the owner

None. The design ruled on every choice that changes what is built.

## Notes for the pull request

- No tool, no command and no collection is added. The number of tools stays.
- `CLAUDE.md` has no line that this step makes stale. Its sentence on tiers was stale since g8.
- Until s54, an agent's mark shows at the three second poll and not at the hook's signal, and a proposal that hangs on no mark is not on this page.
- Until s41 is deployed, the tier check is the only wall for every refusal in "Who may do what". After it, commit and retract have two walls. Decline and a new place still have one.
- The nine passages that can join a staged note come from s40's limit of 10 evidence entries. After the note is committed, each further passage has a proposal of its own.
- A commit of a `field` draft is the first one that changes a row.
- A user's own database is not model-bound, so its documents hold `content_hash`. The second field matters only for older model-bound databases.

## Not verified

- Nothing was built and no test was run for this plan. Claims about the code come from reading it at the commits named above.
- s40 Tasks 4 to 9, s39 Tasks 5 to 9, s44, s52 and s51 after its Task 1 were read as plans. Their code may differ in names.
- Rows C2 and C3 are rulings on s51 that its code did not hold at `ffea619`. If C3 lands with no shared function, Task 4 makes `text_error` from it.
- That `SUBSTRING_BYTES` gives null for a cut inside a character, inside a stream transaction too. s51's Task 1 settles the first in CI, and `a_start_is_compared_in_bytes` the second.
- That `DOCUMENT(@id)` in a stream transaction needs only the declared read of `documents`, and that `_rev` is the same outside and inside when nobody wrote the row.
- At what size of text the server's memory limit stops a cut. A sum says near 20 MiB. The limit of 16 MiB for a search is under it, and neither was measured.
- The time of a search in a text near 16 MiB. It is 64 requests, and ArangoDB makes the hex form of the whole text for each one. If it is slow, the total can be asked for once.
- That a reply of 1 MiB full of quotes stays under the endpoint's 2 MiB once it is JSON inside JSON. The limit is older than this step.
- How a browser reports a selection that ends at the edge of a block, and painting 500 marks over a text of several megabytes.

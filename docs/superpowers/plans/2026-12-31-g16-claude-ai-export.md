# g16: conversations from a claude.ai export. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hades-viewer conversations --export <folder>` puts the claude.ai conversations into the owner's database, all but those that the owner takes off a list.

**Architecture:** A second reader turns the export into the `Session` values that the s64 run already takes, one conversation at a time. A list file on the owner's computer says what stays out, and a `no` is the s64 mark `Forgotten`. Cleaning, parts, state, removal and send are the s64 code. The backend learns one optional field, `source`.

**Tech Stack:** Rust 1.98.1, edition 2024, and one Python script for the measurement. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-31-g16-claude-ai-export-design.md` (hub q-myc5u7ki), on top of `2026-12-29-g16-conversations-design.md`.

**Base:** main after PR 340 and PR 349 are merged (`feat/g16-forgotten-mark`). All names below are from that code.

## Global Constraints

- The repository is public. Fixtures are written by hand with made-up names. No host name, home path, address, real title, id or text.
- **No agent and no test opens the owner's export.** Only Task 1 reads it, run by the main session with the owner, and it prints counts and field names.
- A `no`, a private path and a secret leave before anything is sent. An unclear mark never counts as `yes`.
- No title and no text is in the state file, in an error or on stdout. Titles go to stderr and to the list file, cleaned by `Cleaner::clean` first.
- The Claude Code runs send nothing new and change no hash. The wire field is absent for them.
- `hades-frontend` names no `hades_core` item outside tests. JSON in `crates/hades-core/testdata/conversations/` is the contract.
- Gates as in s64: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --features hades-core/test-support -- -D warnings`, `cargo test --workspace --lib --bins`. Database tests run only in CI.
- CHANGELOG entry under `[Unreleased]` in Task 8. Text that an MCP client reads is in catalog voice.

## Review Focus

1. A later export with other ids, or of another account. Expected: the run stops and sends nothing, so that no taken-off conversation comes back under a new id. (Task 7)
2. A list that an editor or a hand changed: `No`, CRLF, a byte order mark, `n`, a deleted line, every line deleted. Expected: no such change ever sends more. (Task 5)
3. A title that holds a password or the name of a private folder. Expected: it is gone from the list, the state and stderr, and a rule still matches the title as it was. (Tasks 5, 8)
4. An older export run after a newer one. Expected: nothing is removed and nothing shrinks. (Task 6)
5. One state file with both kinds, after `--recheck`. Expected: a run of one kind never counts the other kind as checked. (Task 3)

## What the design leaves to this plan

| Point | Here |
| --- | --- |
| A conversation has no project, and `PartBody.project` must not be empty | `claude.ai` |
| `put.rs` writes `source: claude_code` for every row | an optional `source` on the wire |
| s64 keeps a conversation as stored when its file lost messages (`Built::shorter`) | A message on a left branch is still there. Only one that is nowhere in the export counts as lost |
| s64 holds all sessions and all parts in memory | the export is read by place in the file, and part bodies are made again at send time |
| `check_place` refuses a private sessions folder | not applied to the export folder, which the guide asks to be private |
| `state::read` drops the content of a file with no database name | what the list needs is a file of its own, so `--list` works without a backend |
| A link to a pull request "named by its address" | `https://github.com/<owner>/<name>/pull/<number>` in a kept message |
| Artifacts, projects, memories, design chats | Artifacts are tool input and stay out. Only the conversations file is opened |

## File structure

| File | Its one job |
| --- | --- |
| `scripts/claude_ai_export_shape.py` | Counts and field names of an export |
| `crates/hades-frontend/src/conversations/export.rs` (new) | The export to `Session` values. The only place that knows its format |
| `.../conversations/list.rs` (new) | The list file, the rules and the record of what was listed |
| `.../conversations/{send,state,parts,record,mod}.rs` | Changed, not copied |
| `crates/hades-core/src/conversations/{model,put}.rs` | `source` |

**Order.** Tasks 1, 2, 3 and 5 can run at the same time. 4 needs the results of 1. 6 needs 3 and 4 (3 and 6 both change `send.rs`). 7 needs 5 and 6. 8 needs 2 and 7.

---

### Task 1: Measure what the design leaves unknown

**Files:** Create `scripts/claude_ai_export_shape.py`, `scripts/tests/test_claude_ai_export_shape.py`.

**Produces:** `python3 -I <script> <export folder> [<second export folder>]`, JSON of numbers and names on stdout. It reads one array element at a time.

- [ ] **Step 1:** Test first, over a made-up export with the marker `PLANTED` in every string value and in one object key that is not a plain word: `assertNotIn("PLANTED", output)`, and the counts below are exact. A name or a `type` value is printed only when it matches `[a-z0-9_]{1,40}`, else it is counted as `another`.
- [ ] **Step 2:** Run `python3 -m unittest scripts/tests/test_claude_ai_export_shape.py`. Expected: FAIL, no script.
- [ ] **Step 3:** Write the script. It counts: the files of the folder by name and size, the top-level form, field names per level, `sender` values, block types, conversations and messages, the largest element in bytes, characters of kept text, messages with no parent inside their conversation, conversations with more than one leaf, message ids that stand in two conversations, `human` messages whose parent is `human` with the field names of both, and ids that are no UUID. With two folders: ids of conversations and messages in both, in one only, and of the shared ones how many changed their parent, their date or their title.
- [ ] **Step 4:** The test passes. Commit `feat: measure the shape of a claude.ai export`.
- [ ] **Step 5:** The main session runs it with the owner and writes the numbers into this table.

| Question | If so | If not |
| --- | --- | --- |
| Field names are `uuid`, `name`, `created_at`, `chat_messages`, and `sender`, `parent_message_uuid`, `content`, `attachments[].file_name`, `files[].file_name` (expected, not verified) | Task 4 as written | Task 4 takes the names that were found |
| The conversations file is one array at the top | `Elements` as written | `Elements` also takes the one object key that holds the array |
| A spoken note has its words in a block type of its own | that type goes in as text of the person | nothing to add, and the guide says that voice is missing |
| A field tells a typed `human` message from one that a program added | Task 4 leaves the added ones out | the owner decides (see the end) |
| Two exports share their conversation and message ids | Task 7 as written | **stop.** Keys cannot rest on ids, and the design goes back to the owner |
| No message id stands in two conversations | `claim` needs no change | keys of messages are `<conversation id>/<message id>` |
| The largest element is under 64 MiB | that limit | the limit is twice the largest |

### Task 2: The backend knows the source

**Files:** Modify `crates/hades-core/src/conversations/{model,put,mod}.rs`. Test in `model.rs`, `crates/hades-cli/tests/fixtures/conversation_outcomes.rs`.

**Produces:** `PartBody.source: Option<ConversationSource>` with `pub enum ConversationSource { ClaudeAi }`, serde name `claude_ai`, `default` and `skip_serializing_if`. Absent means `claude_code`.

- [ ] **Step 1:** Tests. `a_part_without_a_source_keeps_its_hash`: the fixture `put_call.json` still passes `check` unchanged, and `serde_json::to_value` of it has no `source`. `a_source_is_claude_ai_or_absent`: `"claude_code"` and `"planted"` are refused by `PUT_SHAPE`. In `conversation_outcomes.rs` (CI): a put with `source: claude_ai` gives `documents.source` and `conversations.source` of `claude_ai`, and `db_query` with `{"source": "claude_ai"}` finds only it.
- [ ] **Step 2:** `cargo test -p hades-core --lib conversations`. Expected: does not compile.
- [ ] **Step 3:** `fields()` writes the source of the body. `describe()` returns `source` with the other fields of the part and no longer binds `SOURCE` for the row. `ConversationPutFields` in `mcp_server.rs` takes it through `PartBody`.
- [ ] **Step 4:** Pass, and `cargo test -p hades-cli --tests --no-run`. Commit `feat: a conversation part says its source`.

### Task 3: Two kinds in one state file

**Files:** Modify `conversations/{state,send,parts,record,mod}.rs`.

**Produces:**

```rust
// record.rs. Session and Known each get `origin: Origin`, default ClaudeCode.
// Not `Source`: mod.rs has one of that name already.
pub(crate) enum Origin { ClaudeCode, ClaudeAi }
// parts.rs, in place of the fixed prefix: "claude_code\0" or "claude_ai\0"
pub(crate) fn conversation_key(origin: Origin, id: &str) -> String;
// send.rs
pub(crate) struct Run<'a, B> { /* as now, and */ pub(crate) origin: Origin }
```

`Known.origin` is `serde(default, skip_serializing_if = "Origin::is_claude_code")`. So a file of the older program is read, a file without claude.ai stays readable for it, and the older program refuses a file with claude.ai entries instead of ignoring them. `VERSION` stays 1.

- [ ] **Step 1:** Tests. `a_state_of_an_older_program_is_read` (a literal JSON of today's shape, and writing it back adds no field). `the_two_keys_of_one_id_differ`, and the Claude Code key of a fixed id equals today's value. `a_run_looks_only_at_its_own_kind` with `Fake`: state holds one of each, both `doubt()`ed. After a claude.ai run the Claude Code entry has `looked == false`, and the reverse. `a_removal_of_either_kind_is_done_by_any_run`.
- [ ] **Step 2:** `cargo test -p hades-frontend conversations`. Expected: does not compile.
- [ ] **Step 3:** `look()` takes only keys of `self.origin`. `removals()` and `save_and_take_out` stay over all. `forgotten()` in `mod.rs` resolves an id: a `Known` whose `session` is the id, else `held()` under both keys and the one that has parts or a mark.
- [ ] **Step 4:** All conversation tests pass. Commit `feat: the state holds the source of a conversation`.

### Task 4: Read the export

**Files:** Create `conversations/export.rs` and `testdata/conversations/export/conversations.json`.

**Produces:**

```rust
pub(crate) struct Export { /* the open file and the place of each conversation */ }
impl Export {
    /// Reads the whole file once. Messages of the result have id and time, and no text.
    pub(crate) fn open(folder: &Path) -> anyhow::Result<(Export, Found)>;
    /// One conversation with its text, read again from its place.
    pub(crate) fn full(&self, id: &str) -> Result<Session, Refused>;
    /// For the list: id, first date, characters of talk, title as written.
    pub(crate) fn listed(&self) -> &[Listed];
}
// record.rs, Session: message ids that are in the export and not on the newest path
pub(crate) left: BTreeSet<String>,
```

- [ ] **Step 1:** Tests over the fixture, each string that must stay out being `PLANTED`:
  - `only_talk_is_kept`: tool input and output, thinking, added prompts, the summary and `extracted_content` of an attachment are in no `Message.text`.
  - `a_name_of_an_attachment_and_an_upload_is_kept`: a line `[attached file: notes.pdf]` under the message, also when it has no other text.
  - `the_newest_path_is_taken`: from the message with the latest time back by `parent_message_uuid`. The others are in `left`. A cycle ends, an unknown parent ends.
  - `a_pull_request_address_becomes_a_pull`: one `Pull { repository: "example/demo", number: 7 }`.
  - `a_missing_field_refuses_that_conversation_alone`, and the reason repeats no value.
  - `brackets_and_quotes_in_strings_do_not_split_an_element`, and a file that is cut off gives an error and no `Found`.
  - `only_the_conversations_file_is_opened`: other files in the folder are unreadable (mode 000) and the read succeeds.
- [ ] **Step 2:** `cargo test -p hades-frontend export`. Expected: does not compile.
- [ ] **Step 3:** Open with `record::open_session`. Split the top array by bytes (depth, string, escape) into places, then `serde_json::from_slice` one element, under the limit of Task 1. `Message`: empty `cwd`, no branch, no files, `From::Person` for `human` and `From::Claude` for `assistant`, another sender is counted. One `Title { after: 0, by_person: true }`. Time by `time_of`. Unknown block types go to `Session.unknown` by `count`. `project_of` in `parts.rs` gives `claude.ai` for `Origin::ClaudeAi`, and `close` puts `"source": "claude_ai"` into the body for it alone.
- [ ] **Step 4:** Pass. Commit `feat: read a claude.ai export`.

### Task 5: The list

**Files:** Create `conversations/list.rs`.

**Produces:**

```rust
pub(crate) struct Listed { pub id: String, pub date: String, pub chars: u64, pub title: String }
pub(crate) struct Choice { pub taken_off: BTreeSet<String>, pub new: Vec<String> /* ids */ }
pub(crate) enum ListState { Written, LinesGone(usize), Ready(Choice) }
/// `write: false` is a dry run. `kept` are ids that `--again` asked for.
pub(crate) fn update(folder: &Path, listed: &[Listed], taken: &BTreeSet<String>,
    kept: &BTreeSet<String>, clean: &Cleaner, write: bool) -> anyhow::Result<ListState>;
pub(crate) fn allow(folder: &Path, id: &str) -> anyhow::Result<()>;
```

Two files in the identity folder, both mode 0600, replaced by rename: `claude-ai.list` and `claude-ai.seen.json` (marks by id, and the rules, no title). The list:

```text
# yes: send. no: keep out. Deleting a line does not take a conversation off.
# Rules hold for later exports too:   no title <word>    no dates 2025-01-01..2025-03-31
yes  2025-03-14  12k  An example title  00000000-0000-4000-8000-000000000001
```

The first three fields and the last one are parsed. The title is for the reader, cleaned and on one line.

- [ ] **Step 1:** Tests.
  - `without_a_list_it_is_written_and_nothing_is_chosen`: `Written`. The same for a list with no conversation line.
  - `a_mark_is_yes_or_no`: any case, CRLF and a byte order mark are read. `n`, `yess`, `""`, a short line, a bad rule and two lines of one id give an error with the line number and no title.
  - `a_deleted_line_comes_back_and_stops`: `LinesGone(1)`, the line has its former mark.
  - `a_lost_list_keeps_each_no_and_rule`: written again from the record and from `taken`.
  - `a_title_rule_takes_old_and_new`: case does not count, and the word may stand inside a longer one. It matches the title before cleaning. A date rule takes both end days.
  - `what_again_asked_for_beats_a_rule`.
  - `a_dry_run_writes_nothing`. `order_and_comments_of_the_person_stay`.
  - `a_planted_secret_in_a_title_is_in_neither_file`.
- [ ] **Step 2:** `cargo test -p hades-frontend list`. Expected: does not compile.
- [ ] **Step 3:** Write it. Rules rewrite the marks of the lines that they match. New conversations are appended. Lines of ones that are not in the export stay.
- [ ] **Step 4:** Pass. Commit `feat: the list of a claude.ai export`.

### Task 6: The run over an export

**Files:** Modify `conversations/{send,parts}.rs`.

**Consumes:** `Export`, `Origin`. **Produces:**

```rust
pub(crate) enum Talks<'a> { Folder, Export(&'a Export) }   // a field of `Run`
impl Talks<'_> { fn full<'s>(&self, s: &'s Session) -> anyhow::Result<Cow<'s, Session>>; }
```

`Run::all` takes the `Found` from its source. `Built::make_parts`, `learn` and `first_ones` call `full` for one session, make its parts and drop it. For an export, `Built.talks` keeps each `Part` without its `body`, and `send` makes the parts of one conversation again just before it sends them. A hash that differs from the planned one fails that conversation.

`Summary` gets `not_in_export` (conversations with parts whose id the export lacks), not written when 0. Such a run names their ids.

- [ ] **Step 1:** Tests with `Fake` and made-up exports:
  - `a_second_run_over_one_export_sends_nothing`.
  - `a_grown_conversation_sends_its_last_part_and_new_ones`.
  - `a_new_title_sends_the_conversation_again_whole`: the same ids with another title. Each part is sent again, and the old title is in no part that stays.
  - `a_new_branch_replaces_the_parts_behind_it`: no stored text holds the left branch, and it is not counted in `Built.shorter`.
  - `an_older_export_removes_nothing`: less messages, and one conversation less. No forget call, `not_in_export == 1`.
  - `a_run_that_is_cut_off_sends_the_rest_once`: `Fake` fails after the second put.
  - `a_secret_that_was_taken_out_stays_out` when the secrets file changed.
- [ ] **Step 2:** `cargo test -p hades-frontend conversations::send`. Expected: FAIL.
- [ ] **Step 3:** In `sort_out`, "there" is the message ids and `session.left`. No other rule of s64 changes. `put` of a body with `source` that the endpoint answers with `RPC_ERROR` and the `PUT_SHAPE` words becomes `OLD_BACKEND` and ends the run.
- [ ] **Step 4:** All conversation tests pass. Commit `feat: send the conversations of an export`.

### Task 7: The command

**Files:** Modify `conversations/mod.rs`, `src/main.rs` (parse test).

**Produces:** `--export <folder>` and `--list` (needs `--export`) on `ConversationsArgs`. `--list` needs `--identity-dir` and no endpoint.

Order of a run: `check_marked` and `Cleaner`, then the state lock, `Export::open`, the guard, `list::update`, the marks, `Run::all`.

The guard: when the state holds claude.ai conversations and the export holds none of their ids, stop: "this export holds none of the conversations that were sent before. Nothing was sent". `--list` still works.

The marks: each id of `Choice.taken_off` whose `Known` is not `Forgotten` gets `Mark::Forgotten`, `away = false`, its `session`, `origin` and `last`. Then s64 removes it with `mark: keep`, also when it was never sent, so that a lost state cannot bring it back.

- [ ] **Step 1:** Tests.
  - `the_first_run_writes_the_list_and_calls_nothing` (`Fake.calls` is empty).
  - `a_no_leaves_no_part_and_keeps_out_without_the_list_and_without_the_state`.
  - `a_yes_after_a_no_changes_nothing`, and the run says to use `--again`.
  - `again_writes_yes_and_sends`, also for one that a rule matches.
  - `a_new_conversation_goes_in_and_its_clean_title_is_told`. A dry run tells it and writes no file.
  - `an_export_with_other_ids_stops_the_run`.
  - `forget_by_id_finds_a_claude_ai_conversation` with and without the state.
  - `show_of_an_export_prints_a_conversation` and refuses one that is marked `no`.
- [ ] **Step 2:** `cargo test -p hades-frontend`. Expected: FAIL.
- [ ] **Step 3:** Wire it. With `--export`, `sent`, `shown` and `--again` use `Origin::ClaudeAi`, and `check_place` is not called for the export folder. `--again` calls `list::allow` before `release`, and skips `release` when nothing was held. `LinesGone` ends the run with the count. `Written` says where the list is and ends with success. Lines that speak of a "session file" say "the export" for this origin.
- [ ] **Step 4:** Pass. Commit `feat: conversations --export`.

### Task 8: The design's checks, and the guide

**Files:** Modify `crates/hades-frontend/tests/viewer_without_hades.rs` (and its `support`), `crates/hades-cli/tests/fixtures/conversation_outcomes.rs`, `docs/frontend-workspace.md`, `CHANGELOG.md`.

- [ ] **Step 1:** Tests with the real binary and the stand-in:
  - `a_planted_password_of_an_export_leaves_nowhere`: in a message, a title and an attachment name. Search all calls, stdout, stderr and every file of the identity folder.
  - `claude_code_sends_nothing_new_after_an_export_run`.
  - `a_500_mb_export_stays_under_500_mb` (`#[ignore]`): write the export under `TMPDIR`, run `--list` and then a send, read `ru_maxrss` with `libc::wait4`, assert under 500 MiB.

  In `conversation_outcomes.rs` (CI): after a `no`, no row, chunk, vector or edge of it, and a put is refused as forgotten.
- [ ] **Step 2:** `cargo test -p hades-frontend --test viewer_without_hades`, then the ignored test alone. Expected: pass, or a fault of Tasks 4 to 7 to fix there.
- [ ] **Step 3:** Guide, a section "Read your claude.ai conversations". It says first: all conversations go in but those that you take off, a personal one that you miss goes in too, and `conversations forget <id> --yes` takes it out. Then: the net is no promise, keep the export in a folder that `private` names, the list and its rules, a renamed conversation is sent again whole, a conversation that you deleted in claude.ai stays, text of attachments and artifacts stays out, update the backend first.
- [ ] **Step 4:** All gates. Commit `docs: conversations from a claude.ai export`.
- [ ] **Step 5:** After the deploy, with the owner: `--list`, mark, `--dry-run` (it counts the text), send, send again (expected: 0 parts). With the next real export: run Task 1's script over both first, then `--dry-run`.

## For the owner

**What gets built.** One command that reads your claude.ai export on your computer. The first time it only writes a list and sends nothing. You write `no` where you want, by line, by a word of the title or by dates. The rest goes into your database, cleaned as the Claude Code talks are. A later export sends only what is new.

**What is not built.** Project documents, text of attachments, artifacts, design chats, memories, cloud Claude Code transcripts, ChatGPT, a monthly fetch.

**What only you can decide or do.**

1. **Ask claude.ai for a second export now.** One export cannot show that ids stay the same. If they change, a `no` would not hold and the plan is wrong. Recommendation: yes, before the build, so that Task 1 compares two.
2. **Let the measurement run on your export** (Task 1). It prints numbers and field names. Recommendation: yes.
3. **A title rule: also inside a longer word?** `no title tax` would then take "syntax" too. Recommendation: yes. Too much kept out can be asked back, and too much sent cannot be unsent with the same certainty.
4. **Only if no field tells them apart:** some `human` messages may come from a program. Send them as yours, or leave out every second `human` message in a row? Recommendation: send them, after the count shows how many there are.

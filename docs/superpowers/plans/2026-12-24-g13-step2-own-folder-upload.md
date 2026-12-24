# g13 step 2: a user's own folder, choices and upload. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A person chooses folders and files of the home map for reading. The front end uploads each chosen file, and the backend keeps one copy in a folder that belongs to that user alone.

**Architecture:** `hades-core::home` gains the rule that says which files a set of choices covers, a module that is the only code to touch a user's folder on disk, and two handlers, `home.choose` and `home.put`. The daemon gets one new folder setting and three size settings. The transport makes each account client's folder from its client entry. No shared folder may overlap the user files, so no ingest by path can read a kept copy. In `hades-frontend`, `hades-viewer map choose` and `hades-viewer map upload` use the MCP client and the walk of step 1.

**Tech Stack:** Rust 1.98.1, edition 2024. ArangoDB 3.12 through `db::transaction`, `db::query`. `rustix` 1 with its `fs` feature for file calls relative to an open folder. It is already in `Cargo.lock` at 1.1.4. `sha2` and `base64`, both in the workspace.

**Spec:** `docs/superpowers/specs/2026-12-24-g13-home-map-design.md` on branch `docs/g13-home-map-design` at `7ea7e24`. Sections 5, 6 and 8, "Decided", build step 2, and "What later goals ask of the map". The caller of `home_choose` is described in the g11 design at `bf1d15f`, section 5.6 and its step s58.

**Check (hub step s48):** with logins on, user A uploads a chosen file and it lands with the right hash, A is refused B's folder, and an upload of a file that is not chosen is refused. The test `account_wall_user_files` (Task 8) is that check.

**Not in this plan:** `home_ingest`, `home_forget`, reading edges, the match by hash, and `db_figure` finding a mapped file by its key. The refusal of `ingest_start` by path for account clients. Those are s49. The g11 screen, its route and its `chosen` count (s58). g11's "mark the summary old" call. Any deploy. Any upload from the real laptop.

## Where this plan differs from the design

| The design says | This plan builds | Why, and what follows |
| --- | --- | --- |
| Section 5: a copy sits under its home path. A `move` renames the copy. | A copy's name on disk is its map key (depends on g13s2-copy-names). | The decision below. |
| Section 6 and call 10: the next read deletes the copy of a file that is no longer chosen, and its reading stays. | Such a copy goes only when nothing in the graph was read from it. | A document in the graph then keeps the file its pictures are drawn from. In this step nothing is read, so the two rules give the same result. They part in s49. |
| Section 5 and call 12: `ingest_start` by path is refused for an account client, and its own folder is the only one it can ingest or show pictures from. | Both stay as they are today, and move to s49. | `home_ingest` is their replacement and does not exist yet. This step only makes sure that a path can never reach a kept copy. |
| Section 5: a request names a key, the hash and the size. | It also names the modification time. | The stamp `hashed_mtime` is then the time of the bytes that were hashed, and a file that changed after the map run is refused. |

## Decision for the owner

The backend keeps one copy of each chosen file, and that copy needs a name on disk. The approved design uses the file's path in the home folder. The same design rules that a map row stores no path, so that a move writes one row. A copy stored under its path brings the larger change back, this time on disk.

```decision g13s2-copy-names
question: How is a kept copy of a chosen file named on the backend's disk?
options:
- by-key: A copy is stored under its map key. A move or rename in the home folder changes nothing on the backend's disk. The step that reads files (s49) makes a short-lived named tree for the code analyzers at each read.
- by-path: As the design says today. A copy is stored under its home path and analyzers read it in place. Every move or rename in the home folder must also rename on the backend's disk in step with the database, and a crash between the two needs a repair pass.
recommend: by-key
about: s48
```

The plan is written for `by-key`.

**What changes under `by-path`.** Tasks 1, 2, 3, 6, 7, 9 and 10 stay as written.

- **Task 4** gains a second name type beside `MapKey`: a list of names, each accepted by `name_refusal` (`home/rules.rs:26`) as one path component. Each folder on the way is made and opened relative to the one before, never through a link. Unfinished uploads move to a folder of their own, because a real file may be called `<key>.part`. Counting and listing walk a tree. Tests are added for a planted link at every depth, and for a file and a folder that want one name.
- **Task 5** resolves the place from the map while it holds the lock, on every part.
- **A new task after Task 5** makes `home::apply` rename a copy, or a folder of copies, after its commit. It handles two names that swap, a move into a folder that does not exist yet, and folders left empty. It adds the repair pass: at daemon start and before each upload run, compare the tree with the map, move what is misplaced, and remove what has no row. A test stops between the commit and the rename.
- **Task 8** checks the path on disk, and one move.
- **s49** then needs no named tree.

## Global Constraints

- Work in the worktree `g13-step2` on branch `feat/g13-step2-own-folder-upload`. Line numbers below are from `53aac48`, except in `home/list.rs` and `home/mod.rs`, which are from `4c2ab23` on `feat/g13-step1-home-map`. Merge the finished step 1 before Task 1.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- Gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. Every `cargo` line below carries both.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` or `with_temp_accounts` and `scripts/test_isolated_database.py`. No test touches a real database, starts a service on this machine by hand, or contacts a host.
- No test reads `$HOME` or a real home folder. File tests use `tempfile`.
- Authority comes from the transport and the client entry. A request cannot name its caller, its folder, a path or its tier.
- Only `home/files.rs` opens, writes, renames or removes anything in a user's folder.
- No client text becomes a path. `MapKey` is the only type that names a file in a user's folder (depends on g13s2-copy-names).
- `ingest_start` and `account_wall_over_mcp` stay as s34 built them.
- Every text an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate. It refuses the word "include" followed by a space, so the texts below write the rule in backticks.
- No refusal, log line above `debug`, or reply holds the backend path of a user's folder, file content, or base64 data.
- The non-test code of `hades-frontend` names no new `hades_core` item. JSON fixtures in `crates/hades-core/testdata/home/` are the contract between the crates.
- Logging is `tracing`. A comment says why, and names g13 where the reason is this design.

## Assumes from the step before

Check each against the finished step 1 branch before Task 1.

| Item | Step 1 task |
| --- | --- |
| `config/schemas/home.yaml` with `home_choices` (lookup on `node`) and `home_files` (lookup on `content_hash`) | 1 |
| `tests/home_map.rs` with `with_home`, `insert`, `insert_read_file`, `edge`, `small_map`, and `home_map` in `DATABASE_CONTRACTS` | 1, 3 |
| `home::{FOLDERS, FILES, CONTAINS, ROOT_KEY, MAX_DEPTH, LIST_PAGE_BYTES}`, `home::database_error` | 2, 4 |
| `home::rules::{valid_key, valid_time, now_stamp}`, `home::model::{ApplyParams, ListParams}` | 2 |
| `home::apply(pool, params)`, whose reply holds `applied.gone`, and which carries unknown fields of a row along (`home/apply.rs:247`) | 3 |
| `home::list`, `home::paths`, and in `home/list.rs` `check`, `page_query`, `reply`, `take_page`, `row` | 4 |
| `DaemonCommand::{HomeList, HomeApply}`, the caller stamp in `apply_transport_authority`, the own-database gate and the home-map gate in `service.rs` | 5 |
| The tools `home_list` and `home_apply`, tool count 28, eight provisioning tools, `the_new_refusals_read_as_a_catalog` | 6 |
| `mcp_client::{McpClient, ToolError, load_identity}` with `connect` and `call` | 7 |
| `map::{home_root, settings::load_settings, walk::{walk, Walk, Entry, Kind, stamp}}` | 8 |
| `map::run::{MapBackend, run, Summary}`, `map::wire::{read_page, Stored, StoredRow}`, the `Map` variant of `Command` | 9 |

## Calls of mine

The owner has not ruled on these. Each can be overruled.

1. **`home_choose` deletes nothing.** The changed choice is the mark. No flag is written on each file, because one choice can cover thousands of rows. A copy that is no longer chosen therefore stays on the backend until space is needed or s49 reads. I have no reason that outweighs this. The price is privacy: taking a choice back does not remove the bytes at once.
2. **The daemon makes a user's folder at the first upload, not at start.** A user who uploads nothing has no folder. The operator makes only the one folder above them all.
3. **One upload call at a time for one user.** A file lock in the user's folder orders uploads, copies and deletes. So a choice taken back during an upload cannot leave a copy behind.
4. **A part must start where the last one ended.** The backend keeps no upload record. The unfinished file's own length is the record, so a daemon restart loses nothing and there is no table to clean.
5. **The hash is computed over the file on disk, after the last part, and one file is at most 512 MiB.** It covers what was stored and not what was received. A hash made as parts arrive needs a state that a daemon restart loses, and a job needs a status call. A limit needs neither. Task 4 has the arithmetic.
6. **Defaults: 256 MiB for one file, 20 GiB for one user, 10 GiB always left free on the disk.** 256 MiB is what `db_figure` reads at most (`figures.rs:341`). 10 GiB is the floor the backup design uses. All three are settings.
7. **An `include` with patterns narrows. An `exclude` with patterns takes out only what matches.** So "only the PDF files here" and "everything here but the logs" both work, also on one folder.
8. **A pattern is matched against the file's name only,** with `*` and `?`, letter case ignored. No path patterns. It cannot be slow on any input.
9. **`home_list` gains `chosen: true`** and tells for each chosen file whether its copy is held. This is how the front end learns what to send. No new read tool.
10. **The shared picture folders stay for an account client, and its own folder is added.** Documents it ingests by path keep their pictures.
11. **`map upload` runs a map pass first.** The rows are then fresh, and a file is opened only when this run's own walk saw it. So the backend cannot name a file that is hidden, closed or private.
12. **A copy is removed at two moments in this step:** after a `home_apply` that removed its row, and when a new upload finds no room. s49 adds the third, the start of a read.
13. **`rustix` becomes a direct dependency** of `hades-core` and `hades-frontend`. The other way is `unsafe` calls through `libc` for each file operation.

## Review Focus

1. **No client text becomes a path.** Look for any `join`, `format!` or `openat` in `home/files.rs` that takes a value other than a `MapKey` or a constant. Pinned by `a_map_key_is_the_only_name_a_copy_can_have` (Task 4).
2. **A planted link or folder.** At the user's folder, at `home`, at the unfinished name and at the final name. Pinned by the four `a_planted_*` tests (Task 4).
3. **Refused before any byte.** Not chosen, wrong tier, another database: no file and no folder is made. Pinned by `a_file_that_no_choice_covers_is_refused_and_no_folder_is_made` (Task 5), `home_put_from_a_read_entry_touches_nothing` (Task 7) and `account_wall_user_files` (Task 8).
4. **A choice taken back while its file is being sent.** The next part is refused and no copy stays. Pinned by `a_choice_taken_back_between_two_parts_leaves_no_copy` (Task 5). A copy with a reading is never removed. Pinned by `a_copy_that_something_was_read_from_stays` (Task 5).
5. **No ingest by path reaches a kept copy,** whoever asks. Pinned by `a_shared_folder_that_overlaps_the_user_files_stops_startup` and `no_ingest_by_path_reaches_the_user_files` (Task 6), and block 6 of `account_wall_user_files` (Task 8).
6. **A full disk or a full quota** leaves the old copy whole. Pinned by `a_part_past_the_quota_is_refused_and_the_old_copy_stays` (Task 4).
7. **A file that changes while the front end reads it.** Pinned by `a_file_that_changed_since_the_walk_is_not_sent` and `a_file_swapped_for_a_link_is_not_opened` (Task 10).
8. **A backend that asks for a file the person hid.** Pinned by `a_key_the_walk_did_not_see_is_never_opened` (Task 10).

## File Structure

| File | Task | What it holds |
| --- | --- | --- |
| `crates/hades-core/src/home/choice.rs` (new) | 1 | Which files a set of choices covers. Pure |
| `crates/hades-core/src/home/model.rs` | 1, 3, 5 | `ChooseParams`, `PutParams`, `ListParams.chosen` |
| `crates/hades-core/testdata/home/{choose_call,choose_reply,chosen_reply,put_call,put_reply}.json` (new) | 1, 3 | The wire contract |
| `crates/hades-core/src/home/choose.rs` (new) | 2 | `home::choose`, `home::choices` |
| `crates/hades-core/src/home/covered.rs` (new) | 3 | The folders above a file, and what an upload would do with it |
| `crates/hades-core/src/home/list.rs` | 3 | The `chosen` filter |
| `crates/hades-core/src/home/files.rs` (new) | 4 | The user's folder on disk |
| `crates/hades-core/src/home/put.rs` (new) | 5 | `home::put`, `home::sweep` |
| `crates/hades-core/tests/home_choice.rs` (new), `scripts/test_isolated_database.py` | 2, 3, 5 | Every ArangoDB test of this plan but one. `home_choice` joins `DATABASE_CONTRACTS` |
| `crates/hades-cli/src/commands/mcp_user_files.rs` (new), `daemon.rs`, `main.rs`, `mcp_clients.rs`, `mcp_server.rs` | 6 | The settings, their checks, each client's folder |
| `services/systemd/hades-daemon.service`, `deploy/systemd/README.md`, `daemon.env.example` | 6 | Where the folder is |
| `crates/hades-core/src/dispatch.rs`, `service.rs`, `docs/daemon-protocol.md` | 6, 7 | Two commands, the refusals |
| `mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `tests/codebase_lifecycle.rs`, `docs/` | 8 | Two tools, the account check |
| `crates/hades-frontend/src/map/choose.rs` (new), `main.rs` | 9 | `map choose` |
| `crates/hades-frontend/src/map/open.rs`, `map/upload.rs` (new) | 10 | `map upload` |

This plan adds no collection. `home_choices` exists since step 1. No code profile names it, so `db.purge` and `db truncate` do not reach it. Backups and the export take every collection. g8's agent account gets it read-only through its `*` grant. `is_data_owned` (`workspace_setup/database.rs:163`) concerns managed workspaces, which hold no home map.

## The user's folder, in one place

(depends on g13s2-copy-names)

```
<user files dir>/            the operator makes it. Owner: the daemon's Unix user. 0700
  <database>/                the daemon makes it at the first upload. 0700
    lock                     0600, empty, never removed
    home/                    0700. `db_figure` may read here for this user
      <key>                  one kept copy, 0600. 32 lowercase hex characters
      <key>.part             an upload under way, 0600
```

- `<database>` is the entry's `default_db` in the operator's clients file. It passed `is_valid_db_name` (`mcp_server.rs:864`): 1 to 64 of `A-Z a-z 0-9 _ -`. For an account entry a name that starts with `_` stops startup (`mcp_clients.rs:159`). Two account entries cannot name one database. So it holds no slash and no dot, it is not empty, and it belongs to one user. `UserFiles::for_database` checks the same rule again and gives `None`, so an unsafe folder cannot be made even by a wrong caller.
- `<key>` comes from a request, but only as a `MapKey`. The backend also needs a row with that key in the caller's own database before it touches the disk.
- The extractor runs as the same Unix user as the daemon in both kinds of install (`services/systemd/hades-extractor.service`, `User=hades`), so 0700 and 0600 let it read. Its `ProtectSystem=strict` leaves `/var/lib` readable. Its `PrivateTmp=true` hides `/tmp`, and `ProtectHome=read-only` still lets it read a home.

---

## The backend half

### Task 1: Which files a set of choices covers

**Proof:** local.

**Files:**
- Create: `crates/hades-core/src/home/choice.rs`, `testdata/home/choose_call.json`, `testdata/home/choose_reply.json`
- Modify: `crates/hades-core/src/home/mod.rs`, `home/model.rs`

**Interfaces:**
- Consumes: `home::ROOT_KEY`, `rules::valid_key`, `ingest_routing::is_document_extension` (`ingest_routing.rs:94`).
- Produces:

```rust
// home/mod.rs
pub const CHOICES: &str = "home_choices";
pub const MAX_CHOICES: usize = 500;          // rows in one map
pub const MAX_CHOICE_EDITS: usize = 100;     // entries of `set` and `remove` in one call
pub const MAX_PATTERNS: usize = 16;          // in one choice
pub const MAX_PATTERN_BYTES: usize = 64;
pub const MAX_LOOSE_BYTES: u64 = 1024 * 1024;

// home/choice.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rule { Include, Exclude }
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice { pub node: String, pub rule: Rule, #[serde(default)] pub patterns: Vec<String> }
/// The choices of one map, by node.
#[derive(Debug, Clone, Default)]
pub struct Choices { /* private */ }
impl Choices {
    pub fn new(choices: impl IntoIterator<Item = Choice>) -> Self;
    /// `above`: the keys of the folders that hold the file, nearest first, the root last.
    /// g11's summary calls this (g13 design, "What later goals ask of the map").
    pub fn covers<'a>(&self, file: &str, name: &str, above: impl IntoIterator<Item = &'a str>) -> bool;
}
pub fn matches(pattern: &str, name: &str) -> bool;
pub fn pattern_refusal(pattern: &str) -> Option<&'static str>;
/// Why a chosen file is not uploaded: "link", "media" or "unrouted". None when it is.
pub fn not_taken(ext: &str, route: &str, link: bool, size: u64, in_repo: bool) -> Option<&'static str>;

// home/model.rs
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChooseParams {
    #[serde(default)] pub set: Vec<Choice>,
    #[serde(default)] pub remove: Vec<Unchoose>,
    #[serde(skip)] pub caller: Option<String>,   // from the transport
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Unchoose { pub node: String, pub rule: Option<Rule> }  // no rule: both
```

The rule. Start at the file, then go up. At each place that has a choice:

| At this place | The answer |
| --- | --- |
| An `exclude` with no patterns, or with one that matches the name | Not chosen. Stop |
| Else an `include` with no patterns, or with one that matches | Chosen. Stop |
| Else an `include` whose patterns do not match | Not chosen. Stop |
| Else only an `exclude` whose patterns do not match | Go up |

At the top with no answer: not chosen.

`not_taken`, in this order. A link gives `link`. An extension in `NEVER_UPLOADED` gives `media`. Route `unrouted` gives `unrouted`, unless a folder above has `repo` and the size is at most `MAX_LOOSE_BYTES`. `NEVER_UPLOADED` is `aac avi flac m4a mkv mov mp3 mp4 ogg wav webm`. The routing table calls these documents (`ingest_routing.rs:42`), and the extractor refuses them.

`pattern_refusal` gives `a pattern is 1 to 64 bytes and holds no slash and no control character`.

`matches` keeps one place to go back to, the last `*`. Its work is at most the length of the pattern times the length of the name. It compares characters in lowercase.

`choose_call.json` holds the arguments of one call: a folder with `include` and two patterns, a file with `exclude`, and one `remove` without a rule. `choose_reply.json` holds the reply of Task 2.

- [ ] **Step 1: Write the failing tests** in `home::choice::tests`:

- `the_nearest_choice_decides`: a table with one case for each line of the rule table, one for "no choice at all", one for a file's own `exclude` below an included folder, and one for a file's own `include` below an excluded folder.
- `an_include_with_patterns_narrows_the_one_above`: `root` included, `Papers` included with `*.pdf`. `Papers/a.txt` is not covered. `b.txt` in the home folder is.
- `an_exclude_with_patterns_takes_out_only_what_matches`: one folder with a plain `include` and an `exclude` with `*.log`. `a.log` is not covered. `a.txt` is.
- `patterns_match_a_name_with_star_and_question_mark`: `*.pdf` matches `A.PDF` and not `a.pdf.txt`. `a?c` matches `abc` and `a\u{e9}c`. `[a]` matches only the name `[a]`.
- `a_pattern_with_many_stars_is_not_slow`: 32 times `*a` against 255 times `a` and then `b` returns false in under 1 second.
- `a_pattern_is_refused_for_a_slash_a_control_character_or_its_size`: at 64 bytes accepted, at 65 refused, empty refused.
- `links_media_and_loose_files_are_not_taken`: `MAX_LOOSE_BYTES` in a repo is taken, one byte more is not, and the same file outside a repo is not.
- `every_never_uploaded_extension_is_one_the_routing_claims`: each passes `is_document_extension`, so the list cannot hold a dead entry.

In `home::model::tests`: `the_choose_fixture_parses` and `choose_params_refuse_a_caller_on_the_wire`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::choice`. Expected: a compile error.
- [ ] **Step 3: Write the module, the types and the two fixtures.**
- [ ] **Step 4: Run them.** Run: `cargo test -p hades-core --lib home::`. Expected: all pass.
- [ ] **Step 5: Commit.** `git commit -m "Add the rule that says which files a choice covers (g13 step 2)"`

---

### Task 2: `home::choose` and `home::choices`

**Proof:** CI.

**Files:**
- Create: `crates/hades-core/src/home/choose.rs`, `crates/hades-core/tests/home_choice.rs`
- Modify: `home/mod.rs`, `scripts/test_isolated_database.py:24` (add `"home_choice"`)

**Interfaces:**
- Consumes: Task 1. `transaction::run_with_reads(pool, write, read, op)` (`db/transaction.rs:39`), `home::paths`, `home::database_error`.
- Produces:

```rust
pub async fn choose(pool: &ArangoPool, params: ChooseParams) -> Result<Value, HandlerError>;
/// Every choice of the map. An error when a stored row breaks the rules.
pub async fn choices(pool: &ArangoPool) -> Result<Choices, HandlerError>;
```

A stored row: `_key` (`<node>-include` or `<node>-exclude`), `node`, `rule`, `patterns`, `set_at`, `set_by`. The largest row is about 1.5 KiB, because node, rule and patterns are bounded before the write.

The reply, which `choose_reply.json` holds:

```json
{"choices": [{"node": "3f8a...", "rule": "include", "patterns": ["*.pdf"], "kind": "folder",
              "path": "Papers", "present": true, "set_at": "2026-12-24T10:11:12.123456789Z"}],
 "more": false}
```

The order of work:

1. Refuse bad shapes before any database call. Each is `INVALID_PARAMS` and ends with `. Nothing was changed`. More than 100 edits: `one call holds at most 100 choices and this one holds {n}`. A node that is not `root` and not a key: `a node is a row key of the home map, or root`. More than 16 patterns: `one choice holds at most 16 patterns`. Then `pattern_refusal`. The same node and rule twice in `set`: `node {node} is set twice with one rule`.
2. One transaction. It writes `home_choices` and reads `home_folders` and `home_files`.
3. Every node of `set` must be a present row, and `root` always is. Otherwise `node {node} is not a present row of the home map`. Patterns on a file: `a choice on a file holds no patterns`. A closed folder: `folder {node} is closed, and the map holds nothing inside it`.
4. Apply `remove`, then `set`. A `set` on a node and rule that has a row replaces it.
5. Remove every choice whose node has no row in the map any more. Keys are random and never used again, so such a choice can cover nothing.
6. More than 500 rows after that: `one map holds at most 500 choices and this one would hold {n}`. The transaction is dropped.
7. After the commit, read the choices, sorted by `_key`. Make each `path` with `home::paths`. Cut the page with `take_page(rows, 500, LIST_PAGE_BYTES)`. `more` says whether it was cut.

A call with nothing in `set` and `remove` skips 2 to 6. No call touches a kept copy.

`choices` reads with `LIMIT 501` and returns only `node`, `rule` and `patterns`. The query itself gives `null` for a row with more than 16 patterns, and cuts each pattern at 65 characters. So the answer is bounded before it is sent. A row that then fails the rules of step 1, or a 501st row, is `HandlerError::ServiceError("home_choices holds a row that home_choose does not write: {key}")`. Every caller stops on it. So a damaged choice uploads nothing and deletes nothing.

- [ ] **Step 1: Write the failing tests** in `tests/home_choice.rs`. Copy `with_home` and `insert` from `tests/home_map.rs`. Each test makes its map with `home::apply`.

- `a_choice_is_stored_listed_with_its_path_and_replaced`: a second `set` of the same node and rule with other patterns leaves one row.
- `include_and_exclude_on_one_folder_are_two_rows`, and a `remove` without a rule takes both.
- `one_bad_choice_changes_nothing`: a good `set` and one with an unknown node. No row is stored.
- `a_choice_on_a_gone_or_closed_or_unknown_row_is_refused`.
- `a_choice_follows_a_renamed_folder`: after a `move`, the reply gives the new `path` and the same `node`.
- `a_choice_whose_row_left_the_map_is_dropped`.
- `the_501st_choice_is_refused`: 500 rows inserted by hand are accepted, and one more through `choose` is refused.
- `a_stored_choice_that_breaks_the_rules_stops_every_reader`: a hand-made row with 17 patterns. `choices` gives `SERVICE_ERROR`.
- `the_caller_is_recorded_on_the_choice`.
- `an_empty_call_writes_nothing`: every `_rev` is what it was.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --test home_choice --no-run`. Expected: a compile error.
- [ ] **Step 3: Write `home/choose.rs`.**
- [ ] **Step 4: Compile, then CI.** `python3 scripts/test_isolated_database.py --docker --contract home_choice`
- [ ] **Step 5: Commit.** `git commit -m "Store the choices of a home map (g13 step 2)"`

---

### Task 3: `home_list` pages the chosen files

**Proof:** local for two tests, CI for the rest.

**Files:**
- Create: `crates/hades-core/src/home/covered.rs`, `testdata/home/chosen_reply.json`
- Modify: `home/list.rs` (`check`, `page_query`, `reply`), `home/model.rs`, `home/mod.rs`, `tests/home_choice.rs`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:

```rust
// home/model.rs, ListParams gains
pub chosen: Option<bool>,   // true: only present files that a choice covers

// home/covered.rs
pub(crate) struct Above { pub key: String, pub repo: bool }
/// The folders above each folder key, the folder itself first and the root last.
/// A folder whose way up does not end at the root has no entry.
pub(crate) async fn above(pool: &ArangoPool, folders: &[String]) -> Result<HashMap<String, Vec<Above>>, HandlerError>;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Upload { NotChosen, NotTaken(&'static str), Wanted, Kept }
/// What an upload would do with a stored file row.
pub(crate) fn upload_of(row: &Value, above: Option<&Vec<Above>>, choices: &Choices) -> Upload;
```

`above` runs the query of `home::paths` (`home/list.rs:91`) and returns `[v._key, v.repo == true]` in place of `v.name`.

`upload_of`: no way up gives `NotChosen`. Then `Choices::covers`, then `not_taken`. `Kept` needs `kept_at` on the row, and `hashed_size` and `hashed_mtime` equal to `size` and `mtime`. Anything else is `Wanted`.

With `chosen: true`:

- The call reads files only, as `kind: file` does. `page_query` adds `FILTER d.present == true`. Other filters work with it. `kind: folder` with it is `INVALID_PARAMS`: `chosen is about files`. `false` is the same as absent.
- `reply` cuts the page as it does today and takes `next` from the last row read. Only then does it drop the rows no choice covers. So a page may hold no row while `next` is set, and no row is skipped.
- Each row gains `upload`: `kept`, `wanted` or `not_taken`. A `not_taken` row also gains `why`: `link`, `media` or `unrouted`.
- A `path` that names one file goes through the same filter.

- [ ] **Step 1: Write the failing tests.**

Local, in `home::covered::tests`: `upload_of_follows_choice_then_kind_then_stamp`, a table with one case for each variant and each `why`, one where only `mtime` differs (`Wanted`), and one with no way up (`NotChosen`). `the_chosen_fixture_has_the_rows_a_reply_gives`: `chosen_reply.json` holds one `kept`, one `wanted` and one `not_taken` row, and their fields equal what `row` and the filter give.

CI:

- `chosen_lists_what_the_choices_cover_and_no_other_file`: the tree of the design's rules, with a folder, a file, a pattern and an exclude.
- `a_page_without_a_chosen_file_still_gives_the_next_cursor`: 30 files, the only chosen one last in key order, `limit: 10`. Three pages, the row once.
- `a_file_moved_out_of_a_chosen_folder_is_no_longer_listed`.
- `a_repo_lets_a_small_unrouted_file_through`: `Makefile` below a `repo` folder is `wanted`. The same name elsewhere is `not_taken`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::covered`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib home::`. Expected: all pass, step 1's list tests too. CI: contracts `home_choice` and `home_map`.
- [ ] **Step 5: Commit.** `git commit -m "List the chosen files and whether a copy is held (g13 step 2)"`

---

### Task 4: The user's folder on disk

**Proof:** local. This is the task a security reviewer reads first.

**Files:**
- Create: `crates/hades-core/src/home/files.rs`
- Modify: `Cargo.toml` (`rustix = { version = "1", features = ["fs"] }`), `crates/hades-core/Cargo.toml`, `Cargo.lock`, `home/mod.rs`

**Interfaces:**
- Consumes: `rules::valid_key`.
- Produces:

```rust
pub const PART_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_MAX_FILE_MIB: u64 = 256;
pub const LARGEST_MAX_FILE_MIB: u64 = 512;   // the most the setting accepts
pub const LOCK_WAIT: Duration = Duration::from_secs(10);
pub const DEFAULT_MAX_USER_MIB: u64 = 20 * 1024;
pub const DEFAULT_RESERVE_MIB: u64 = 10 * 1024;

/// A name a copy may have. The only way to make one is `parse`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapKey(String);
impl MapKey { pub fn parse(text: &str) -> Option<Self>; pub fn as_str(&self) -> &str; }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileLimits { pub max_file: u64, pub max_user: u64, pub reserve: u64 }  // bytes

/// One user's folder. The fields are private: the transport makes it from a client entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserFiles { /* folder: PathBuf, limits: FileLimits */ }
impl UserFiles {
    pub fn for_database(files_dir: &Path, database: &str, limits: FileLimits) -> Option<Self>;
    /// `<files dir>/<database>/home`. It may not exist yet.
    pub fn home(&self) -> PathBuf;
    pub fn limits(&self) -> FileLimits;
    /// Remove unfinished uploads. For daemon start, when none can be running.
    pub fn clear_unfinished(&self) -> io::Result<u64>;
    pub(crate) fn open(&self) -> Result<OpenHome, Refusal>;                   // makes the folders
    pub(crate) fn open_existing(&self) -> Result<Option<OpenHome>, Refusal>;  // makes nothing
}
/// The folder, open and locked. Every call is relative to the open folder.
pub(crate) struct OpenHome { /* private */ }
pub(crate) enum Progress { Received(u64), Kept }
impl OpenHome {
    pub fn write_part(&self, key: &MapKey, offset: u64, bytes: &[u8], size: u64, sha256: &str) -> Result<Progress, Refusal>;
    pub fn holds(&self, key: &MapKey, sha256: &str) -> Result<bool, Refusal>;          // reads and hashes
    pub fn copy_from(&self, from: &MapKey, key: &MapKey, sha256: &str) -> Result<bool, Refusal>;
    pub fn remove(&self, key: &MapKey) -> Result<bool, Refusal>;
    pub fn keys(&self) -> Result<Vec<MapKey>, Refusal>;                                // sorted
    pub fn clear_unfinished(&self, older_than: Duration) -> Result<u64, Refusal>;
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal { pub reason: &'static str, pub detail: String }
```

**Opening.** The files dir is opened as a folder. `<database>`, then `home`, are each opened relative to the one before with `DIRECTORY | NOFOLLOW | CLOEXEC`. `open` first tries `mkdirat` with mode 0700 and accepts "exists". Each opened folder must be owned by the daemon's effective user and have no permission for group or others. A failure is `unavailable`: `this user's folder on the backend is not usable`. The cause and the path go to the log only, at `warn`. Then `lock` is opened with `CREATE | NOFOLLOW`, 0600, and locked with `flock`, exclusive. It retries every 50 ms for `LOCK_WAIT`, then refuses with `busy`: `another upload of this user is being written`. Dropping `OpenHome` frees the lock, and so does the end of the process.

**`write_part`, in this order.**

1. Offset 0: `unlinkat` on `<key>.part`, which removes a link itself and never its target. Then `openat` with `CREATE | EXCL | RDWR | NOFOLLOW | CLOEXEC`, 0600. A later offset: `openat` with `RDWR | NOFOLLOW | CLOEXEC`. It must be a regular file with one name (`nlink` 1).
2. The file's length must be `offset`. Otherwise `out_of_order`: `this upload holds {n} bytes of file {key} and the part starts at {offset}`. The unfinished file stays.
3. The quota. Bytes held, less the old copy of this key, plus this part, must be at most `max_user`. At offset 0 the whole `size` is counted in place of the part. Otherwise `quota`: `this user's copies hold {n} bytes, and the most held for one user is {max}`.
4. The disk. Free bytes from `fstatvfs`, less this part, must be at least `reserve`. Otherwise `no_space`: `the backend's disk is at the reserve it keeps free`. An `ENOSPC` from a write gives the same.
5. Write, then `fdatasync`. So the disk never holds back more than one part for the last step. When the length is then below `size`, return `Received(length)`.
6. When it is `size`: read the whole file back through the same handle and hash it. A difference removes the unfinished file and is `hash_mismatch`: `the bytes received for file {key} do not hash to the value named, and none were kept`.
7. `fsync` the file. `renameat` it over `<key>` in the same folder. `fsync` the folder. The old copy, or a link planted there, is replaced in one step. Return `Kept`.

**What is counted.** Each regular file counts its size, or 4 KiB when it is smaller, so many tiny files count too. The first use after the daemon starts lists the folder. After that a process-wide table, by folder, is kept up to date under the lock. `keys` counts again. Uploads that replace a file can pass the quota by at most the size of the file being replaced.

**What a crash leaves.** A `.part` file, or a whole copy with no stamp in the database. An upload at offset 0 replaces the `.part`. Daemon start removes every one. A sweep removes those older than one hour (Task 5). A copy without a stamp is found by the next question for the same hash, or swept.

**The largest file and the request limit.** A call is cut off 60 seconds after its body has arrived (`mcp_server.rs:68`, `service.rs:579`). The 15 seconds for the body come before that. The rates below are assumptions for a slow disk and a processor without SHA instructions: read 100 MiB/s, hash 150 MiB/s, write with flush 50 MiB/s. Reading and hashing are counted one after the other.

| Call, with a file of 512 MiB | Lock | Work | Total |
| --- | --- | --- | --- |
| The last part | 10 s | write one part 0.2 s, read 5.1 s, hash 3.4 s | 18.7 s |
| The question, worst case: the copy under this key has another hash, and another file's copy is used | 10 s | read and hash 8.5 s, then read, hash and write 18.8 s | 37.3 s |
| The first part, when a sweep must make room (Task 5) | 10 s twice | sweep 10 s, write one part 0.2 s | 30.2 s |

The margin is 22 seconds, for the database reads and a busy disk. 1024 MiB would need 64.6 seconds, so 512 is the largest round value that fits. If a host is slower still, nothing is lost: the blocking work goes on after the cut-off, the copy lands, and the next question finds it and stamps it.

`copy_from` opens the source with `NOFOLLOW`, writes `<key>.part` as above under the same quota and disk rules, hashes while it copies, and renames. A source whose bytes no longer hash to `sha256` gives `false` and leaves nothing.

- [ ] **Step 1: Write the failing tests** in `home::files::tests`. Limits are small numbers, `reserve` is 0.

- `a_map_key_is_the_only_name_a_copy_can_have`: `MapKey::parse` refuses the empty text, `..`, `a/b`, `root`, 31 and 33 characters, an upper-case letter, and a key with `.part` behind it.
- `a_folder_is_made_only_for_a_database_name`: `for_database` gives `None` for the empty text, `.`, `..`, `a/b`, `_system`, a name with a null byte, and 65 characters. It gives a folder for `laptop_kb`.
- `a_file_in_three_parts_lands_with_its_hash_and_mode`: the copy equals the source, its mode is 0600, both folders are 0700, and no `.part` is left.
- `nothing_shows_under_the_key_before_the_last_part`.
- `a_wrong_hash_leaves_no_file_and_keeps_the_old_copy`.
- `a_second_upload_replaces_the_copy`.
- `a_part_at_the_wrong_offset_is_refused_and_the_upload_can_go_on`: one byte too early and one too late are refused. The right offset is then accepted.
- `an_upload_at_offset_zero_starts_over`.
- `a_planted_link_at_the_unfinished_name_is_not_followed`: `<key>.part` links to a file outside. After an upload at offset 0 the outside file is unchanged. At a later offset the call is refused.
- `a_planted_link_at_the_key_is_replaced_and_not_followed`.
- `a_planted_link_in_place_of_the_folder_is_refused`: once for `<database>`, once for `home`.
- `a_planted_folder_at_the_key_is_refused`: `unavailable`, and no `.part` is left.
- `a_folder_others_can_read_is_refused`: `home` with mode 0750.
- `a_part_past_the_quota_is_refused_and_the_old_copy_stays`: exactly at the quota is accepted. One byte more is refused.
- `replacing_a_file_at_the_quota_is_accepted`.
- `tiny_files_count_four_kib_each`.
- `a_part_past_the_reserve_is_refused`: `reserve` is `u64::MAX`.
- `two_openers_of_one_folder_wait_for_each_other`, with two users' folders open at once.
- `copy_from_checks_the_source`: a changed source gives `false` and leaves nothing.
- `clear_unfinished_removes_parts_and_no_copy`.
- `a_refusal_never_names_the_folder`: every refusal made in this module is without the temporary folder's path.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::files`. Expected: a compile error.
- [ ] **Step 3: Write `home/files.rs`.** No `unsafe`. No `std::fs` call that takes a path below the files dir, except in tests.
- [ ] **Step 4: Run.** Expected: 21 passed. Then take `NOFOLLOW` out of the later-offset open, see `a_planted_link_at_the_unfinished_name_is_not_followed` fail, and put it back by editing.
- [ ] **Step 5: Commit.** `git commit -m "Keep one user's copies in a folder only that user reaches (g13 step 2)"`

---

### Task 5: `home::put`, and the copies that go

**Proof:** CI, and one local test.

**Files:**
- Create: `crates/hades-core/src/home/put.rs`, `testdata/home/put_call.json`, `testdata/home/put_reply.json`
- Modify: `home/model.rs`, `home/mod.rs`, `home/apply.rs`, `dispatch.rs:170-190` (`HandlerError`), `service.rs:606-625` (`handler_error_code`), `tests/home_choice.rs`

**Interfaces:**
- Consumes: Tasks 1 to 4.
- Produces:

```rust
// home/model.rs
#[derive(Clone, Serialize, Deserialize)]          // Debug by hand: the length of `data`, never its text
#[serde(deny_unknown_fields)]
pub struct PutParams {
    pub key: String,
    pub sha256: String,             // 64 lowercase hex characters
    pub size: u64,
    pub mtime: String,              // the time the map holds
    pub offset: Option<u64>,        // with `data`. Default 0
    pub data: Option<String>,       // base64 with padding, 1 byte to 8 MiB decoded
    #[serde(skip)] pub files: Option<UserFiles>,   // from the transport
}
// ApplyParams gains, from the transport:
#[serde(skip)] pub files: Option<UserFiles>,

// home/put.rs
pub async fn put(pool: &ArangoPool, params: PutParams) -> Result<Value, HandlerError>;
pub const SWEEP_BUDGET: Duration = Duration::from_secs(10);
/// Delete the copies that no choice covers and that nothing was read from. `only` limits it to
/// these keys. It starts no new group after `budget`. Returns how many went.
pub async fn sweep(pool: &ArangoPool, files: &UserFiles, only: Option<&[String]>, budget: Option<Duration>)
    -> Result<u64, HandlerError>;
/// Of these map keys, the ones that something in the graph was read from. s49 extends this one.
async fn read_from(pool: &ArangoPool, keys: &[String]) -> Result<HashSet<String>, HandlerError>;

// dispatch.rs, HandlerError. Code: UPLOAD_REFUSED
#[error("{reason}: {detail}")]
UploadRefused { reason: &'static str, detail: String },
```

The reply: `{"key": "...", "held": false, "received": 8388608, "part_bytes": 8388608}`. `held: true` means the copy is in place and stamped.

**The order of work in `put`.**

1. Shapes, before any other work. Each is `INVALID_PARAMS`: a key that `MapKey::parse` refuses, a hash that is not 64 lowercase hex characters, a time that `valid_time` refuses, `offset` without `data`. The length of `data` is checked before it is decoded: `a part holds 1 byte to 8388608 bytes`. A part that passes `size`: `the part ends after the size named`.
2. No `files`: `off`: `this endpoint keeps no copies of chosen files`.
3. `size` over `max_file`: `too_large`: `one file holds at most {max} bytes here and this one holds {size}`.
4. Read the row, the folders above it and the choices. Refuse with this table. Nothing on disk has been touched.
5. Open the folder, which takes the lock, and do step 4 again. A choice taken back in between is seen here.
6. Without `data`: `holds` the hash under this key, or else find one other row (`LIMIT 1`) with `content_hash == sha256` and a `kept_at`, and `copy_from` it. No room for that copy is answered as not held, and the first part then makes room. A file of size 0 is written here, since it has no part to send. Then stamp and answer `held: true`, or answer `held: false, received: 0`.
7. With `data`: `write_part`. On `Kept`, stamp. When a part at offset 0 is refused with `quota` or `no_space`, let go of the lock, `sweep` with `SWEEP_BUDGET`, and try the part once more. A later part is refused at once.

| Reason | When | Detail |
| --- | --- | --- |
| `not_mapped` | No row, or the row is a folder | `no file with key {key} is in the home map` |
| `gone` | `present` is false | `file {key} is gone from the home folder` |
| `not_chosen` | `NotChosen` | `no choice covers file {key}` |
| `not_taken` | `NotTaken(why)` | `file {key} is chosen and not uploaded ({why})` |
| `changed` | The row's size or time is another | `the map holds another size or time for file {key}` |

**The stamp** is one statement: update the row where `_key`, `present`, `size` and `mtime` are still as read. It sets `content_hash`, `hashed_size`, `hashed_mtime` and `kept_at`. `state` is not touched. When it finds no row, the answer is `changed`. The copy stays until the next upload or sweep.

The lookup by hash reads only the caller's own database. A file that another user holds is never mentioned.

**Blocking work** runs in `spawn_blocking`. `OpenHome` moves into each such call and comes back with the result. So when a request is cut off at 60 seconds, the lock is held until the write has ended.

**`sweep`.** With no folder it returns 0. It takes keys 2,000 at a time. For each group it opens the folder, which takes the lock, reads the rows, the folders above, the choices and `read_from`, then removes. It then sets `kept_at` to nothing on the rows it emptied. A copy goes when nothing was read from it, and:

- no row has its key, or
- the row is present and `upload_of` gives `NotChosen` or `NotTaken`.

A copy stays when `read_from` names it, and when the row's way up is broken. The sweep also removes `.part` files older than one hour. A failed read of the choices or of `read_from` ends it with nothing more removed. With a budget, the wait for the lock ends with the budget too.

**`read_from` today.** A key is named when its row's `state` is not `mapped`, or when an edge in `home_reading_edges` starts at `home_files/<key>`. Nothing in this step writes either one, so today it names no key. The check is here so that s49 cannot forget it.

**Who calls it.** `apply`, after its commit, for the keys of its `gone` ops only. A failure there is a `warn` in the log, because the batch is applied. `put`, when there is no room (step 7). `choose` does not call it. s49's `home_ingest` calls it before it plans.

- [ ] **Step 1: Write the failing tests.**

Local, in `home::put::tests`: `put_params_never_print_their_data`, and `the_put_fixtures_parse`.

CI, in `tests/home_choice.rs`, with a `UserFiles` in a temporary folder:

- `a_chosen_file_lands_with_its_hash_and_its_stamp`: three parts. The row has `content_hash` equal to the SHA-256 of the bytes, `hashed_size`, `hashed_mtime`, `kept_at`, and `state: "mapped"`. `home_list` with `chosen` gives `kept`.
- `a_file_that_no_choice_covers_is_refused_and_no_folder_is_made`: `not_chosen`, once with `data` and once without. `<files dir>` is empty after.
- `every_refusal_of_the_table_writes_nothing`: one case for each row, with a link, an `mp3` and an unrouted file for `not_taken`.
- `a_file_at_the_size_limit_is_accepted_and_one_byte_more_is_refused`.
- `a_part_of_8_mib_is_accepted_and_one_byte_more_is_refused`.
- `a_touched_file_is_taken_with_no_bytes`: `mtime` changes through `home::apply`. The question answers `held: true` and the stamp has the new time.
- `a_second_file_with_the_same_bytes_is_copied_on_the_backend`.
- `an_empty_file_is_kept_without_a_part`.
- `a_moved_file_keeps_its_copy`: after a `move` of its folder inside the chosen one, the row is `kept` and nothing on disk changed.
- `a_choice_taken_back_between_two_parts_leaves_no_copy`: the second part is `not_chosen`. After a `sweep` neither the key nor a `.part` older than the limit is there. The test sets the file's time back by two hours.
- `taking_a_choice_back_deletes_nothing_and_a_sweep_does`: after `choose` the file and `kept_at` are still there. After `sweep` both are gone and the row is still there.
- `choosing_again_before_a_sweep_sends_nothing`: `home_list` gives `kept`.
- `a_full_quota_first_removes_what_is_no_longer_chosen`: the new upload is accepted, and the old copy is gone.
- `a_full_quota_of_chosen_copies_is_refused`: nothing is removed.
- `a_copy_that_something_was_read_from_stays`: two rows that are no longer chosen, one with `state: "current"` and one with a reading edge, both set by hand. A third row with neither loses its copy.
- `a_deleted_file_loses_its_copy_and_a_read_one_keeps_it`: the second row has `state: "current"`, set by hand.
- `a_damaged_choice_deletes_nothing`.
- `a_copy_with_no_stamp_is_found_by_the_next_question`: the stamp is taken off the row by hand.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::put`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib home::`, then `--test home_choice --no-run`. CI: contracts `home_choice` and `home_map`.
- [ ] **Step 5: Commit.** `git commit -m "Take a chosen file in parts and check its hash (g13 step 2)"`

---

### Task 6: The settings, and the walls around the user files

**Proof:** local.

**Files:**
- Create: `crates/hades-cli/src/commands/mcp_user_files.rs`
- Modify: `main.rs:245-310` and `:812-843`, `daemon.rs:32-71`, `:299-335` and its tests, `mcp_clients.rs:289-325`, `mcp_server.rs:129-180`, `crates/hades-core/src/service.rs:54-241`
- Modify: `services/systemd/hades-daemon.service:55`, `deploy/systemd/README.md`, `deploy/systemd/daemon.env.example`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 4.
- Produces:

```rust
// mcp_user_files.rs
pub struct UserFilesRoot { dir: PathBuf, limits: FileLimits }
impl UserFilesRoot {
    /// Check the folder at startup. `shared`: the ingest and picture folders of the endpoint.
    pub fn load(dir: &Path, limits: FileLimits, shared: &[PathBuf]) -> Result<Self>;
    pub fn for_database(&self, database: &str) -> Option<UserFiles>;
}
// mcp_clients.rs
pub fn policy_for(endpoint: &ConnectionPolicy, client: &Client, files: Option<&UserFilesRoot>) -> Result<ConnectionPolicy>;
// mcp_server.rs
ClientPolicies::new(clients, &accounts, &policy, files: Option<&UserFilesRoot>)
// service.rs, ConnectionPolicy. Both None in every constructor.
pub user_files: Option<UserFiles>,
pub closed_dir: Option<PathBuf>,
```

| Flag | Environment | Default | Range |
| --- | --- | --- | --- |
| `--mcp-user-files-dir` | `HADES_MCP_USER_FILES_DIR` | none, and then no copy is kept | an absolute path |
| `--mcp-user-file-max-mib` | `HADES_MCP_USER_FILE_MAX_MIB` | 256 | 1 to 512. Above: `--mcp-user-file-max-mib is at most 512, the largest file whose hash fits one request` |
| `--mcp-user-files-max-mib` | `HADES_MCP_USER_FILES_MAX_MIB` | 20480 | 1 or more |
| `--mcp-user-files-reserve-mib` | `HADES_MCP_USER_FILES_RESERVE_MIB` | 10240 | 0 or more, 0 turns it off |

The first needs `--mcp-bind`. The other three need the first.

`load` stops startup with one of these. Each starts `--mcp-user-files-dir {dir}`:

- `must be an absolute path`
- `is not a folder`
- `is owned by uid {n}, and the daemon runs as uid {m}`
- `has mode {mode}, and the mode it needs is 0700`
- `overlaps {folder}, which every client of this endpoint can read from`. Both sides are resolved first. A shared folder that does not exist yet is compared as written. It covers one inside the other, both ways, and the same folder.

**The limits.** In `policy_for`, every policy whose scope is `DatabaseScope::Own` gets `user_files`: `files.for_database(own)`, or `None`. When it is there, `user_files.home()` is added to that policy's `attach_roots`. `ingest_roots` stay as they are. This is keyed on the scope and not on `arango_user`. g8's agent entry has the same scope, so it sees its own user's pictures. Its tier still refuses every write.

**No ingest by path reaches a kept copy.** Three walls, for every client of the endpoint:

- `load` refuses an overlap at startup. `shared` is every `--mcp-ingest-root` and every `--mcp-attach-root`, also one that the rest of the settings leave unused.
- A shared folder can be a link that is turned later. So `ConnectionPolicy` gains `closed_dir: Option<PathBuf>`, the user files dir, set on every policy of the endpoint. `permits_ingest_path` (`service.rs:226`) is false when the resolved path is inside it, equal to it, or around it. The refusal is today's text.
- The ingest walk follows no link (`ingest_routing/discovery.rs:124`, `codebase_ingest.rs:1335`).

The local socket is not limited, as today. Its caller is the operator, who can read the disk.

After the policies are made, `prepare_mcp` calls `clear_unfinished` for each account client's folder. A failure is a `warn`.

**The units.** The system unit gets `StateDirectory=hades/jobs hades/user-files`. Its `ProtectSystem=strict` makes any other place read-only for the daemon. The folder is then `/var/lib/hades/user-files`, mode 0700 from `StateDirectoryMode`. The runbook's value for a user unit is `~/.local/share/hades/user-files`, made by hand with mode 0700. It warns against `/tmp`, which the extractor's system unit cannot see.

`docs/mcp-deployment.md`: the "One limit" paragraph at `:457` stays true for shared folders. It gains one sentence: the copies a user uploads are not in a shared folder, and no ingest by path reads them. A part "Each user's own folder" gives the layout, the four settings, who can read the files, what is refused, and that the operator removes `<user files dir>/<database>` when a user's database is dropped.

- [ ] **Step 1: Write the failing tests.**

In `mcp_user_files.rs`:

- `a_folder_that_breaks_a_rule_stops_startup`, one case for each text.
- `a_shared_folder_that_overlaps_the_user_files_stops_startup`: the user files dir inside a shared folder, equal to it, around it, and each of the three again through a link. All six for an ingest root and for an attach root. Two folders side by side, `/a/files` and `/a/files2`, are accepted.
- `the_largest_file_setting_is_512_mib`: 512 is accepted and 513 is refused.
- `the_largest_file_fits_the_request_limit`: from `LARGEST_MAX_FILE_MIB`, `LOCK_WAIT`, `SWEEP_BUDGET` and the three assumed rates, each row of the table in Task 4 is at least 20 seconds under `REQUEST_TIMEOUT`. Raising the setting's limit or either wait without a look at the others fails here.

In `mcp_clients.rs`: `an_account_client_sees_pictures_from_its_own_folder_and_the_shared_ones`: two account clients. Each has its own `home()` in `attach_roots` and not the other's, and `ingest_roots` are the endpoint's. `a_client_without_an_account_has_no_user_folder`.

In `service.rs`: `no_ingest_by_path_reaches_the_user_files`: an account client A and one ingest root. `ingest_start` on B's folder, on A's own folder, on the user files dir and on the folder around it are each `ACCESS_DENIED` with today's text, and the mock database saw no call. Then the root is turned into a link to the user files dir, and all four are refused again. Before that, `permits_ingest_path` is true for a folder in the root.

In `daemon.rs`: `unfinished_uploads_are_removed_at_startup`. In `main.rs`: `the_user_file_settings_need_the_folder`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades commands::mcp_user_files`. Expected: a compile error.
- [ ] **Step 3: Write it, the unit line and the documents.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib service::` and `cargo test -p hades-cli --bin hades`. Expected: all pass.
- [ ] **Step 5: Commit.** `git commit -m "Keep the user files apart from the shared folders (g13 step 2)"`

---

### Task 7: The two commands through dispatch and the service

**Proof:** local.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs`, `crates/hades-core/src/service.rs`, `docs/daemon-protocol.md`

**Interfaces:**
- Consumes: Tasks 2, 5 and 6, and step 1's gates.
- Produces:

```rust
#[serde(rename = "home.choose")]
HomeChoose(crate::home::ChooseParams),   // AccessTier::Provisioning
#[serde(rename = "home.put")]
HomePut(crate::home::PutParams),         // AccessTier::Provisioning
```

- Both join the own-database gate and the home-map gate that step 1 made. Both are refused on the local socket, as `home.apply` is.
- `apply_transport_authority` sets `files = policy.user_files.clone()` on `HomePut` and `HomeApply`, and `caller` on `HomeChoose`. It overwrites what a command built in the process held.
- `UPLOAD_REFUSED` joins the error table of `docs/daemon-protocol.md`, with the thirteen reasons of the tool text in Task 8. A "home map" section gains both commands, and the tier table names them.

- [ ] **Step 1: Write the failing tests.**

In `dispatch.rs`: `the_choose_and_put_commands_have_their_wire_names_and_tiers`.

In `service.rs`, module `provisioning_target_tests`:

- `home_choose_and_put_land_only_in_the_own_database`: `own(Some("other"))`, both commands, step 1's text.
- `home_choose_and_put_are_refused_without_an_own_database`: `bident_only()` and `local_admin()`.
- `home_put_from_a_read_entry_touches_nothing`: a policy with scope `Own(Some("fixture"))`, no provisioning, and a `user_files` in a temporary folder. The text is `Agent session cannot invoke Provisioning-tier command on this endpoint`. The mock database saw no call and the folder is empty. The same for `home.choose`.
- `the_service_stamps_the_folder_and_a_request_cannot`: `"files"` in the params is refused as an unknown field. After `apply_transport_authority` the command holds the policy's folder.
- `an_upload_refusal_has_its_own_code`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib service::provisioning_target_tests::home`. Expected: a compile error.
- [ ] **Step 3: Write it and the protocol section.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib`. Expected: all pass.
- [ ] **Step 5: Commit.** `git commit -m "Route home.choose and home.put through the service (g13 step 2)"`

---

### Task 8: The MCP tools, and the check with logins on

**Proof:** local for the protocol tests. CI with logins on for the check of this step.

**Files:**
- Modify: `mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `crates/hades-cli/tests/codebase_lifecycle.rs`, `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 7.
- Produces: `HomeChooseArgs { db, set: Option<Vec<HomeChoiceArg>>, remove: Option<Vec<HomeUnchooseArg>> }` and `HomePutArgs { db, key, sha256, size, mtime, offset, data }`. `HomeListArgs` gains `chosen: Option<bool>`. The tool count goes from 28 to 30. Provisioning tools go from eight to ten.

g11's route sends `home_choose` with `{"set": [{"node": KEY, "rule": "include"}]}` for "Choose for reading" and `{"remove": [{"node": KEY}]}` for "Remove the choice". `KEY` is the part of a node id after `home_folders/` or `home_files/`.

`home_choose`:

> Set and remove the choices of the home map, and list the choices held. A choice names a folder or a file by its row key, with the rule `include` or `exclude`. A file follows the nearest choice at or above it, and a file with none is not chosen. A choice on a folder may hold patterns such as `*.pdf`, matched against file names. With patterns, `include` covers only the names that match, and `exclude` takes out only the names that match. A choice follows its folder when the folder is renamed. The reply lists every choice with its path, at most 500 in one map. A call with neither `set` nor `remove` changes no choice. The backend's copy of a file that is no longer chosen is removed later, and only when nothing was read from it. Requires provisioning, and writes only into the client's own database.

`home_put`:

> Store the backend's copy of one chosen file of the home folder. The front end sends it. A call names the file by its row key, with its SHA-256, size and modification time, and never by a path. Without `data`, the reply says whether the copy is held, and bytes this user already holds under that hash are taken with nothing sent. `data` is one part of the file in base64, at most 8 MiB before encoding, and `offset` is where the part starts. The copy is in place only when the whole file has arrived and its hash is the one named. One copy is held for each file, and a later upload replaces it. A refusal comes back as UPLOAD_REFUSED with a reason first: off, not_mapped, gone, not_chosen, not_taken, too_large, changed, out_of_order, hash_mismatch, quota, no_space, busy or unavailable. Requires provisioning, and writes only into the client's own folder.

`home_list` gains, before "Limit defaults":

> `chosen: true` gives only the present files that a choice covers, each with `upload`: kept, wanted, or not_taken with the reason in `why`. Such a page can be empty while `next` is set.

The text of `ingest_start` does not change. The "Home map" paragraph of the server instructions gains: "`home_choose` holds which folders and files are chosen for reading, and `home_put` takes the front end's copy of a chosen file. Both need provisioning."

`docs/model-operation-vocabulary.md` gains a coverage row: `home_choices`, read by `home_choose` and by `db_lookup` on `node`. A second one: the kept copies of chosen files, `db_figure` for a stored picture and no other route.

- [ ] **Step 1: Write the failing tests.**

In `mcp_protocol_tests.rs`: the counts become 30. `home_choose_reaches_the_dispatcher_with_the_fixture` and `home_put_reaches_the_dispatcher_with_the_fixture` use the fixture files. `an_upload_part_of_8_mib_fits_one_request`: a call with a full part passes the body limit and reaches the fake dispatcher. `the_new_refusals_read_as_a_catalog` gains every text of Tasks 2, 4, 5 and 6 that a client can read.

In `codebase_lifecycle.rs`, a new test `account_wall_user_files`. The accounts runner picks it up by its name (`test_isolated_database.py:357`). Move the daemon start of `account_wall_over_mcp` (`:826-936`) into one helper that both tests call, with extra arguments. Tag `userfile`. Both alpha and beta are `provision`. The files dir is a temporary folder of mode 0700, the reserve is 0. Each user's database gets `home.yaml` applied through its own login, and a `figures` collection.

1. alpha maps `Papers/chosen.png` and `Papers/other.png`, a real small picture each, and chooses the first by key.
2. alpha uploads the first in two parts. The reply has `held: true`. The file at `<files dir>/<alpha's database>/home/<key>` has the SHA-256 of the source, and so has `content_hash` on the row.
3. alpha uploads `other.png`. The answer is `UPLOAD_REFUSED`, and the text starts `not_chosen: `. No file with that key is on disk, finished or not.
4. beta maps, chooses and uploads a file of its own.
5. **Upload.** alpha's `home_put` with beta's key is `not_mapped`. With `db` set to beta's database it is refused as not held. Beta's file is unchanged.
6. **Ingest.** alpha's `ingest_start` with the path of beta's `home`, and with the path of its own, are both `ACCESS_DENIED` as outside every permitted root. No job row is made.
7. **Figures.** Two document rows and two `kind: file` figure rows are inserted into alpha's database by its own login. One `source_path` is alpha's own copy, one is beta's. `db_figure` returns the first as a picture. The second is `FIGURE_REFUSED: outside_attach_root`.
8. alpha removes the choice. The copy is still on disk, and a new upload of that file is `not_chosen`.
9. No reply and no log line holds a password or a token. No reply holds the path of the files dir, but for the two refusals of block 6, which repeat the path that was sent.

`account_wall_over_mcp` keeps every assertion.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades commands::mcp_`. Expected: the counts fail with 28 against 30.
- [ ] **Step 3: Add the tools, texts, fixture entries and documents.**
- [ ] **Step 4: Run.** The same command, all pass. `cargo test -p hades-cli --test codebase_lifecycle --no-run`. CI: `python3 scripts/test_isolated_database.py --docker --accounts`.
- [ ] **Step 5: Commit.** `git commit -m "Add the home_choose and home_put MCP tools (g13 step 2)"`

---

## The front end half

### Task 9: `hades-viewer map choose`

**Proof:** local, with the in-memory backend of step 1.

**Files:**
- Create: `crates/hades-frontend/src/map/choose.rs`
- Modify: `crates/hades-frontend/src/main.rs`, `map/mod.rs`, `map/run.rs`, `map/wire.rs`, `docs/frontend-workspace.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: step 1, Tasks 7 to 9. `choose_call.json` and `choose_reply.json`.
- Produces:

```rust
// map/run.rs, MapBackend gains
async fn choose(&self, arguments: serde_json::Value) -> Result<serde_json::Value, ToolError>;
/// Every stored row, paged. Taken out of `run`, which now calls it.
pub(crate) async fn read_map<B: MapBackend>(backend: &B) -> anyhow::Result<Stored>;
// map/wire.rs
/// The key of the present row at these names, walked down from the root.
pub(crate) fn key_at(stored: &Stored, names: &[String]) -> Option<String>;
// map/choose.rs
/// The parts of `path` below `root`, by text alone. It opens nothing and follows no link.
pub(crate) fn names_below(root: &Path, cwd: &Path, path: &Path) -> anyhow::Result<Vec<String>>;
```

```
hades-viewer map choose [PATH...] [--exclude] [--pattern GLOB]... [--remove]
```

- With no `PATH` it lists the choices.
- `--remove` takes both rules off each `PATH`. It cannot stand with `--exclude` or `--pattern`.
- `Map` gets an optional subcommand. `--mcp-endpoint`, `--identity-dir`, `--root` and `--settings` become global flags, so they work before and after `choose`. Clap does not allow a flag that is both global and required, so the two that are needed are checked when the mode starts. Plain `hades-viewer map` works as before.
- A path is turned into a key on this machine, from the stored map. **The path itself is never sent.** It could name a private folder. A path that is not in the map gives `'{path}' is not in the stored map` and nothing is sent.
- A path with `..`, or outside the home folder, is refused.
- The reply is printed as JSON on stdout.

- [ ] **Step 1: Write the failing tests** in `map::choose::tests`:

- `a_path_becomes_names_below_the_root`: absolute, relative to a folder inside the root, and the root itself.
- `a_path_outside_the_root_or_with_dots_is_refused`.
- `a_choice_is_sent_by_key_and_the_path_never_leaves`: the request equals the fixture's shape, and no request holds the path's text.
- `a_path_that_is_not_mapped_sends_nothing`.
- `no_path_lists_the_choices_and_sets_none`.
- `remove_takes_both_rules`.

In `main.rs`: `the_map_flags_work_before_and_after_a_subcommand`, and `remove_stands_alone`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer map::choose`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-frontend --bin hades-viewer`. Expected: all pass, step 1's tests too.
- [ ] **Step 5: Commit.** `git commit -m "Choose folders and files from the front end (g13 step 2)"`

---

### Task 10: `hades-viewer map upload`

**Proof:** local.

**Files:**
- Create: `crates/hades-frontend/src/map/open.rs`, `map/upload.rs`
- Modify: `crates/hades-frontend/Cargo.toml` (`rustix`, `sha2`), `main.rs`, `map/mod.rs`, `map/run.rs` (`run` takes `&Walk`), `map/wire.rs`, `docs/frontend-workspace.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 9, `chosen_reply.json`, `put_call.json`, `put_reply.json`.
- Produces:

```rust
// map/open.rs
pub(crate) enum NotOpened { Changed, Unreadable }
/// Open the file that the walk recorded, and no other.
pub(crate) fn open_entry(root: &OwnedFd, walk: &Walk, entry: usize) -> Result<std::fs::File, NotOpened>;
// map/run.rs, MapBackend gains
async fn chosen(&self, cursor: Option<String>) -> Result<serde_json::Value, ToolError>;  // paths false, limit 2000
async fn put(&self, arguments: serde_json::Value) -> Result<serde_json::Value, ToolError>;
// map/wire.rs
/// The walk's entry for each present stored key, matched from the root down.
pub(crate) fn entries_by_key(walk: &Walk, stored: &Stored) -> HashMap<String, usize>;
// map/upload.rs
pub async fn upload<B: MapBackend>(backend: &B, root: &Path, walk: &Walk, dry_run: bool) -> anyhow::Result<UploadSummary>;
```

**The run.**

1. Read the settings, walk the home and run the map pass of step 1. Then read the stored map again and make `entries_by_key`.
2. Page `home_list` with `chosen: true`, to the last page. A `kept` or `not_taken` row is counted. **Its file is not opened.**
3. For each `wanted` row, find the walk's entry. With none, count `not_here`. The backend cannot make this program open a file that the walk did not record.
4. `open_entry`. Hash the file. Send it. Files go one at a time.
5. With `--dry-run`: no map batch, no open and no `home_put`. It prints the counts and the bytes that would go.

**`open_entry`** goes down from the open root, one name at a time, with `NOFOLLOW`. So a link anywhere on the way ends it. The last open adds `NONBLOCK`, for a pipe put there since. The handle must then be a regular file with the device, inode, size and time of the walk. Anything else is `Changed`.

**Sending one file.** At most 8 MiB of it is in memory.

- A question without `data` comes first when the file is over 1 MiB or the row's `content_hash` is the hash just made. A smaller new file goes straight away, in one call, because asking would cost as much as sending.
- Parts start at 1 MiB. A part that took under 3 seconds doubles the next one, up to the reply's `part_bytes`. The endpoint gives a body 15 seconds (`mcp_server.rs:2051`).
- After a `TRANSPORT` error the file starts again at offset 0 with half the part size, at least 256 KiB. After the fourth try the run stops with the error.
- `out_of_order`: the file starts again at offset 0, once.
- After the last byte is read, the handle's size and time are read again. A difference counts the file as `changed` and its last part is not sent.

| Refusal | The run |
| --- | --- |
| `changed`, `gone`, `not_mapped`, `not_chosen`, `hash_mismatch` | Counts the file as `changed` and goes on. The next run sends it |
| `too_large`, `not_taken` | Counts it as `not_taken` and goes on |
| `quota`, `no_space`, `off`, `busy`, `unavailable`, any other code | Stops, with the code and the text |

The summary, on stdout:

```json
{"map": {}, "chosen": 0, "kept_before": 0,
 "sent": {"files": 0, "bytes": 0, "calls": 0}, "taken_without_bytes": 0,
 "not_taken": 0, "changed": 0, "not_here": 0, "unreadable": 0,
 "content_bytes_sent": 0, "dry_run": false}
```

The exit code is 0 only when the run finished and `changed`, `not_here` and `unreadable` are 0.

- [ ] **Step 1: Write the failing tests.** The backend in memory keeps each request and follows the offset rule of Task 4.

In `map::open::tests`: `the_recorded_file_is_opened`, `a_file_swapped_for_a_link_is_not_opened`, `a_folder_on_the_way_swapped_for_a_link_is_not_followed`, `a_pipe_in_place_of_the_file_does_not_block`, `a_file_that_changed_since_the_walk_is_not_sent` (size, time, and another inode).

In `map::upload::tests`:

- `only_wanted_files_are_opened`: a tree with one `wanted`, one `kept`, one `not_taken` and one that is not listed. The last three have mode 000, and the run ends with `unreadable: 0`.
- `a_key_the_walk_did_not_see_is_never_opened`: the backend lists a key whose row names a file inside a private folder. `not_here: 1`, and no request holds its content.
- `the_requests_match_the_put_fixture`: the fields are exactly `key`, `sha256`, `size`, `mtime`, `offset` and `data`. No request holds a path.
- `a_large_file_goes_in_parts_that_grow_to_the_limit`: 20 MiB. No part is over 8 MiB, and the parts joined are the file.
- `a_held_file_sends_no_bytes`.
- `a_small_new_file_is_one_call`, and `an_empty_file_is_one_question`.
- `a_transport_error_starts_the_file_again_with_smaller_parts`, and `the_fourth_failure_stops_the_run`.
- `a_file_that_grows_while_it_is_read_is_counted_as_changed`.
- `a_full_quota_stops_the_run_and_a_refused_file_does_not`.
- `a_dry_run_opens_nothing_and_sends_nothing`.
- `a_second_run_sends_no_content`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer map::`. Expected: a compile error.
- [ ] **Step 3: Write it.** `docs/frontend-workspace.md` gains "Choose and upload": the two commands, the rule table of Task 1, and what leaves the machine: the bytes of chosen files and their hashes.
- [ ] **Step 4: Run, then the gates.** `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`. Expected: clean.
- [ ] **Step 5: Commit.** `git commit -m "Upload the chosen files of the home folder (g13 step 2)"`

---

## After the last task

These run on real hosts, only with the owner's word, and wait on s36.

- The system unit starts with the new `StateDirectory`, and `/var/lib/hades/user-files` is there with mode 0700.
- A check user chooses a small generated tree and uploads it. A second run sends 0 content bytes.
- The extractor's own user, inside the extractor's unit, can read one kept copy. This is the one fact s49 stands on that only a host can show.

## What later steps build on

**s49 builds the reading, and takes these over from this step.**

1. **The refusal of `ingest_start` by path** for a client with an account, together with `home_ingest`. The same change makes the client's own folder its only ingest and picture folder. Block 2 of `account_wall_over_mcp`, which proves that an ingest child logs in as the caller's account, then runs through `home_ingest` with the same assertions.
2. **`read_from`.** s49 writes reading edges and the states after `mapped`, and extends this function if it adds another trace of a reading. `home_ingest` calls `home::sweep` before it plans. The design's section 6 deletes the copy of a file that was read and is no longer chosen. The rule here keeps it, so s49 follows this rule or asks the owner.
3. **The named tree** (depends on g13s2-copy-names). A kept copy has no name and no extension, and a code analyzer needs a project as a tree. For each job:
   - Where: `<user files dir>/<database>/view-<job id>/`, beside `home` and so on the same file system. Never under `/tmp`, which the extractor's unit cannot see.
   - Who: the daemon's Unix user makes and owns it, folders 0700. The extractor runs as the same user.
   - How: one hard link for each chosen file, to `home/<key>`. That takes no space. An upload during the job renames a new file into place, so the job goes on with the bytes it started with. A tool that writes into a file of the tree would change the kept copy. s49 checks that no analyzer does, and copies the file where one might.
   - Names: folder and file names come from the map rows, so they are text that a client sent. Each one is checked with `name_refusal` as one path component. Each folder is made, and each link is set, relative to the open folder above it with no link followed, as `home/files.rs` does. No joined path text is used. A name that is refused, or taken already, makes that file a failed file of the job.
   - Removal: when the job ends, whatever its result. Daemon start removes each tree whose job no longer runs.
4. **Routing by extension.** The name is the map row's `name`, and the route is the row's `route`. The extractor and the analyzers get the path in the named tree, which has the extension. The extractor falls back to the bytes only for some files without one (`hades-extractor/src/service.rs:470`).
5. **Pictures.** `db_figure` must open `home/<key>`, found by the file's key. A path in the named tree is gone after the job. `db_figure` reads at most 256 MiB (`figures.rs:341`), so a larger file has no pictures.

s49 can count on: `home_list` with `chosen: true`, `UserFiles::home`, and a `content_hash` that is SHA-256 over raw bytes in lowercase hex. That is the document row's hash (`crates/hades-cli/src/commands/ingest.rs:1064`), and the code row's hash for UTF-8 text (`code/symbols.rs:268`). `state` does not change on upload. s49 owns the move from `drifted` to `current`.

**g11.** `home_choose` takes a row key and answers with every choice. `Choices::covers` with `home::choices` is the code for its `chosen` count. Its "mark the summary old" call has one place, the end of `home::choose`.

**s35 and s36.** `hades user remove` and a dropped database leave the folder. The runbook says to delete it. Otherwise old copies count toward the quota of a new user with a database of the same name, until a sweep.

## Notes for the pull request

**For the owner: the kept copies are not in the backup.** After a restore, clear `kept_at` on the rows of `home_files`, then run `hades-viewer map upload` once to send the chosen files again. A chosen file that was deleted from the laptop cannot be sent again, so keep your own backup of files you care about.

**For the owner: root on the backend host can read the copies,** and so can the daemon's Unix user. The wall between two users' folders is the daemon's check, as the design says.

**For the owner: taking a choice back does not delete the copy at once.** It goes when space is needed, or at the next read once s49 is built.

**One line of `CLAUDE.md` goes stale.** "One dispatch layer, two front doors" says "`Provisioning` covers `db.create_database`, `db.schema_init`, `ingest.start` and `ingest.status`". It also covers `home.choose` and `home.put`.

## Not verified

- Nothing here was built or run. Names and line numbers were read at the commits named under "Global Constraints". Tasks 5 to 10 of step 1 were not built when this was written, so their interfaces come from its plan.
- That `ProtectSystem=strict`, `PrivateUsers=true` and SELinux together let the extractor read `/var/lib/hades/user-files`. The unit text says yes. A host check is listed above.
- What systemd does with a `StateDirectory` that already exists with another owner, for the new entry.
- The three disk and hash rates behind the 512 MiB limit. They are assumptions, chosen low, and not measurements.
- Memory with many 8 MiB parts at once. A call holds its base64 text in several copies between the tool and the handler (`mcp_server.rs:1349`, `service.rs:574`). One front end sends one part at a time.
- The time of a sweep over a full map of chosen files. During an upload it starts no new group of 2,000 after 10 seconds. The length of one group was not measured.
- That no analyzer writes into the files it reads. The named tree of s49 depends on it.
- That clap accepts the global flags beside the optional subcommand as written. The two tests in Task 9 show it.
- `flock` and `renameat` on a network file system. The runbook says a local disk.

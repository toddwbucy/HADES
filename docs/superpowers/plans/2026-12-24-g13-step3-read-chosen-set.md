# g13 step 3: read the chosen set under map keys. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One request reads every chosen file of the home map into the user's database. Each reading is keyed by the map, so a rename or a move breaks nothing that was read.

**Architecture:** `hades-core::home` gains the rule that says which files a read takes, the record of a reading, a named tree for one job, and `home_forget`. `home_ingest` starts the existing detached job. Its child process gets the user's folder in the sealed configuration, never in its arguments. The document and code pipelines each accept a given key or namespace in place of one made from a path. `db_figure` and `db_query` find a file's place through the map. In `hades-frontend`, the comparison gains the match by hash, and `map ingest` and `map forget` use the new operations.

**Tech Stack:** Rust 1.98.1, edition 2024. ArangoDB 3.12 through `db::transaction` and `db::query`. `rustix` with `fs`, from step 2. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-g13-home-map-design.md` on branch `docs/g13-home-map-design` at `7ea7e24`. Sections 1 (rule 3), 2, 3, 4, 5, 6 and 7, "Calls of mine" 7 to 10 and 12, the database tests, and build step 3.

**Check (hub step s49):** a mixed tree of code and documents is chosen and read, both halves link back to the map, and a renamed folder breaks neither a figure nor a search hit. The test `account_wall_home_read` (Task 8) is that check, from end to end with logins on. Its parts are `both_halves_link_back_to_the_map` (Task 5), `a_renamed_folder_keeps_the_figure` and `a_renamed_folder_keeps_the_search_hit` (Task 6).

**Not in this plan:** the laptop's first real map (s50). The list of saved workspaces in the dry run of `home_forget` (g12, s61). The g11 screen. Any sandbox for code analyzers. Any deploy.

## Where this plan differs from the design

| The design says | This plan builds | Why, and what follows |
| --- | --- | --- |
| Section 7: a file that moved and did not change needs nothing from the job. Section 4: a code file moved inside its project is read again at its new place. | Section 4's row. A document needs nothing. A code file whose place below its code root changed is read again. | The two lines disagree. A code key is made from that place, and imports depend on it. |
| Approach A: today's code analysis runs over the uploaded tree. | Parsers that run inside the job only. | The owner's pick `in-process`, below. |
| Section 5: a copy sits under its home path. | A copy's name is its map key (the owner picked `by-key` for g13s2-copy-names). A named tree lives for one job. | The owner's pick. |
| Section 7: the dry run says which files need bytes. | It gives their count. `home_list` with `chosen: true` names them. | That list exists since step 2 and is paged. |
| Section 6: `home_forget` removes the readings of files that are not chosen or are gone. | It keeps a reading that authored links end at, and names it, unless the call has `with_links: true`. | `db.purge` leaves such links pointing at nothing. The design wants them reported, and a person must see them first. |
| Section 7: `home_ingest` reads the whole chosen set. | It also takes `files`, 1 to 20 row keys, and then reads those files alone. | The owner's pick for a file drop: "Only the dropped files". Without `files` nothing changes. |
| "Assumes from other goals": g8 can list the authored links on a reading. | This step lists them itself. | `codebase retire` already does it on main (`codebase_retire.rs:240`). So nothing here waits on g8. |

## Decision for the owner

The design wants today's code analysis over the uploaded tree. For Rust and Go that analysis starts `rust-analyzer` and `gopls`. By default `rust-analyzer` runs a project's build scripts and macros, and `cargo` obeys settings files inside the project. In this step the project comes from a user's upload. The analyzers run as the daemon's Unix user, which can read every user's password file and every user's folder. For C and C++, `libclang` opens any file that an `#include` names. So an uploaded project could run code there, or read what another user keeps.

```decision g13s3-code-analyzers
question: Which code analyzers may run over a project that a user uploaded?
options:
- in-process: Only parsers that read the text they are given. Files, symbols, chunks, vectors and search all work. Rust and Python get imports, and Python gets calls. Call links between Rust, Go and C++ functions are fewer than an ingest by path gives today.
- full-analyzers: The same analyzers as an ingest by path. The richest code graph. Code inside an uploaded project can then run on the backend as the daemon's own user, which can read every user's password and files.
recommend: in-process
about: s49
```

**The owner picked `in-process` on 2026-12-24.** The plan is written for it. The rest of this section says what `full-analyzers` would have changed. Only Task 4 would differ: the outside analyzers get the code tree as their root. Two things are then added. Each kept copy in a code tree is a real copy and not a hard link, because `cargo` can rewrite `Cargo.lock`. And the runbook says that every user with an account must be trusted with the backend. A later step can give the analyzers a sandbox and lift the limit.

## Global Constraints

- Work in the worktree `g13-step3` on branch `feat/g13-step3-read-chosen-set`. Line numbers are from `0010602`. Merge the finished steps 1 and 2 before Task 1.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- Gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. Every `cargo` line below carries both.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` or `with_temp_accounts` and `scripts/test_isolated_database.py`. No test touches a real database, a GPU, a model or a real home folder. The embedder and the extractor are the fakes the tests have today.
- Authority comes from the transport and the client entry. A request names no caller, folder, path or tier.
- Only `home/files.rs` and the new `home/view.rs` touch a user's folder on disk. Every call is relative to an open folder and follows no link.
- **The backend path of a user's folder is in no reply, no stored row and no process argument.** A place in the home folder is text from the user's own map. The design lets `home_list`, `db_figure` and a search hit show it.
- A list is bounded before it is built. Paths are made for a group of folders whose size is limited first, as `home/list.rs` does since `ae4e216`.
- Every text an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate.
- The non-test code of `hades-frontend` names no new `hades_core` item. The JSON fixtures in `crates/hades-core/testdata/home/` are the contract.
- If s37 (request paths through `db/segment.rs`) or g8 build 1 merged first, follow them: document paths go through the new type, and both new commands get `WriteScope::Other`.

## Assumes from the step before

Check each against the finished branch before Task 1.

| Item | Where it comes from |
| --- | --- |
| `home_reading_edges` in `config/schemas/home.yaml`, from `home_files` to `documents` or `codebase_files`, in the graph `home_map` and not in `relation_order` | step 1, Task 1 |
| `home::in_transaction`, `Stop`, `database_error`, `home::paths` with its bounds, `rules::{valid_key, valid_time, name_refusal, now_stamp}`. `apply` carries unknown row fields along | step 1, Tasks 2 to 4, and `ae4e216` |
| The caller stamp, the own-database gate and the home-map gate in `service.rs` | step 1, Task 5 |
| `map::{walk, diff, wire, run}`, `MapBackend`, `Plan`, `Summary` | step 1, Tasks 8 and 9 |
| `Choices::covers`, `home::choices`, `not_taken` | step 2, Tasks 1 and 2 |
| `covered::{Above, above, Upload, upload_of}`. `Kept` means that the stamp fits the row | step 2, Task 3 |
| `files::{MapKey, UserFiles, OpenHome, FileLimits, Refusal}`, `LOCK_WAIT` of 10 seconds | step 2, Task 4 |
| `home::put`, `home::sweep(pool, files, only, budget)`, and the row fields `content_hash`, `hashed_size`, `hashed_mtime`, `kept_at` | step 2, Task 5 |
| `ConnectionPolicy.user_files`, `policy_for(endpoint, client, files)`, `UserFilesRoot` | step 2, Task 6 |
| Tool count 30, ten provisioning tools, `account_wall_user_files` and the daemon start helper both account tests call | step 2, Task 8 |
| `map upload`, `open_entry`, `entries_by_key`, the optional subcommand of `Map` | step 2, Tasks 9 and 10 |

From main and from g7, checked in the code of this branch: an ingest child logs in with the caller's own account, because the job gets that client's configuration (`account_wall_over_mcp`, block 2). An agent's entry holds the read tier, so the tier check refuses it a provisioning command before dispatch.

## Calls of mine

The owner has not ruled on these. Each can be overruled.

1. **A read takes only files whose copy the backend holds.** A chosen file that was not uploaded is counted as `needs_bytes` and does not fail the job.
2. **A forgotten reading with authored links stays until the person asks twice** (table above). A read follows the same rule: when a code file gets a new key, its old row stays while authored links end at it.
3. **A read needs the embedder and the extractor.** Today a code ingest without an embedder stores files with no vectors. Such a file would look `current` and never be found by a search.
4. **One read at a time for one user, held by a file lock.** The lock dies with the process. So a read that was cut off never blocks the next one. Today an unfinished job record blocks every later ingest until an administrator repairs it.
5. **An account client opens pictures only from its own folder.** The design says so (section 5). A document that such a client read by path before keeps its text, and its pictures are refused as `outside_attach_root`.
6. **A document's place is not stored on its row.** `source_path`, `source_rel` and the extractor's own `source` field are left out. A search hit gets its place from the map.
7. **`home_ingest` has `older_than` and no `force`.** After a model or extractor change, the front end names the time it started. Each round then takes readings older than that, so a set of any size ends.
8. **A code file over 4 MiB is not read.** It is generated text in practice, and one parser holds it in memory many times over.
9. **A read of named files names each file it leaves out, and reads the rest.** One bad file does not stop the others. When none is left to read, no job starts.
10. **A read of named files deletes nothing of another file.** It skips the sweep of copies, and it settles and purges for the named files alone. The next read without `files` does the rest.
11. **A named code file is linked to its project without reading the project.** The files of its root that are read already serve as context (Task 4). A file that waits stays out, and its links are made when it is read.
12. **The same bytes at two missing places are paired by name first, then in key order.** The design does not say what happens with more than one match.

## Review Focus

1. **An agent's entry reads, starts and forgets nothing.** Pinned by `home_ingest_and_forget_from_an_agent_entry_touch_nothing` (Task 8) and block 6 of `account_wall_home_read` (Task 8).
2. **No backend path leaves.** Look at the job row, the child's envelope, its `detail`, document rows and every refusal. Pinned by `no_row_and_no_reply_names_the_users_folder` (Task 5) and `the_first_line_of_a_cut_tail_is_dropped` (Task 5).
3. **An uploaded project runs nothing.** Pinned by `a_home_read_starts_no_program` (Task 4).
4. **Interrupted at any point,** a file is either recorded with the hash that was read, or it is read next time. Pinned by `a_killed_read_is_finished_by_the_next_one` (Task 5).
5. **Changed while it is read.** Pinned by `a_new_upload_during_a_read_leaves_the_file_drifted` (Task 5) and `a_file_that_left_the_map_during_the_read_leaves_no_reading` (Task 1).
6. **A rename.** Pinned by the three tests named under "Check", and by `a_moved_document_is_not_embedded_again` (Task 5).
7. **Names from the map become folders on disk.** Pinned by the tests of Task 2.
8. **A removed choice removes no reading.** Pinned by `a_file_no_longer_chosen_keeps_its_reading` (Task 5).
9. **A read of named files touches no other file.** Pinned by `a_read_of_named_files_reads_those_alone`, `a_read_of_named_files_deletes_no_copy` and `a_named_code_file_reads_no_file_of_its_project` (Task 5), and by `a_key_of_another_users_map_is_not_mapped` (Task 8).

## File Structure

| File | Task | What it holds |
| --- | --- | --- |
| `crates/hades-core/src/home/reading.rs` (new) | 1 | What a read takes, the code root, the record of a reading, the states |
| `crates/hades-core/src/home/choice.rs`, `covered.rs` | 1 | `Choices::chosen_at` |
| `crates/hades-core/src/home/view.rs` (new), `files.rs` | 2 | The named tree of one job, the read lock, one named copy for a picture |
| `crates/hades-cli/src/commands/ingest.rs`, `crates/hades-core/src/pipeline/orchestrator.rs` | 3 | Documents under a given key |
| `crates/hades-cli/src/commands/codebase_ingest.rs`, `crates/hades-core/src/code/mod.rs` | 4 | Code under a given namespace, with no outside program |
| `crates/hades-cli/src/commands/home_read.rs` (new), `main.rs` | 5 | The child's run |
| `crates/hades-core/src/home/ingest.rs` (new), `ingest_jobs/records.rs`, `config/{snapshot,types}.rs` | 5 | The dry run, the start, the end of a job |
| `crates/hades-core/src/home/links.rs` (new), `dispatch.rs` | 5 | Authored links that end at a reading, and the one way a reading is purged |
| `crates/hades-core/src/home/place.rs` (new), `dispatch.rs` | 6 | A figure and a hit through the map |
| `crates/hades-core/src/home/forget.rs` (new) | 7 | `home_forget` |
| `service.rs`, `dispatch.rs`, `mcp_server.rs`, `mcp_clients.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json` | 8 | Commands, refusals, tools |
| `crates/hades-core/tests/home_read.rs` (new), `scripts/test_isolated_database.py` | 1, 5, 6, 7 | ArangoDB tests. `home_read` joins `DATABASE_CONTRACTS` (`:23`) |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | 3, 4, 5, 8 | Tests that run the `hades` binary |
| `crates/hades-frontend/src/map/{diff,wire,run}.rs`, `home/{model,apply}.rs` | 9 | The match by hash |
| `crates/hades-frontend/src/map/{ingest,forget}.rs` (new), `main.rs` | 10 | `map ingest`, `map forget` |

This plan adds no collection, so no collection list changes. `home_reading_edges` exists since step 1.

## The numbers, in one place

| Bound | Value | Where it is enforced |
| --- | --- | --- |
| Files one job reads, code trees counted whole | 20,000 | `reading::plan`, before a link is made |
| Files that one request may name in `files` | 1 to 20 | `home::ingest`, by shape, before any query |
| Rows of the map held at once while planning | 2,000 | `reading::plan`, one page |
| Time of a dry run | 40 s of the 60 s request | `home::ingest`, between pages |
| Extensions named in a dry run | 100, the rest under `other` | `home::ingest`, while counting |
| One code file | 4 MiB | `home_read.rs`, by size before it is opened |
| One document, one picture source | 512 MiB at upload, 256 MiB for `db_figure` | step 2, `figures.rs:341` |
| Folder levels in a named tree | 64 | `view.rs`, before the first folder is made |
| Text of one place in a named tree | 3,000 bytes | the same |
| Failed files named in a result | 200, with the full count beside them | `home_read.rs`, while collecting |
| Text of one failure | 300 bytes | the same |
| Readings in one `home_forget` call | 50, and 30 s | `forget.rs`, before each purge |
| Edges looked at in one `home_forget` call | 2,000 | `forget.rs`, `LIMIT` of the page query |
| Text of all places in one `db_query` reply | 256 KiB | `place.rs`, before the next group of 64 folders is asked for |
| Old code rows kept on one edge | 16 | `reading::record`. One more fails the file with `old_rows` |
| Jobs in the whole service, run time of one | 2, and 6 hours | today's limits, unchanged |

---

## The backend half

### Task 1: What a read takes, and what it records

**Proof:** local for the rules, CI for the record.

**Files:**
- Create: `crates/hades-core/src/home/reading.rs`, `crates/hades-core/tests/home_read.rs`
- Modify: `home/mod.rs`, `home/choice.rs`, `scripts/test_isolated_database.py:23`, `docs/codebase-graph-ontology.md` (section 8.1)

**Interfaces:**
- Consumes: step 2's `upload_of`, `above`, `choices`. `keys::scoped_file_key`.
- Produces:

```rust
// home/mod.rs
pub const READING: &str = "home_reading_edges";
pub const READ_MAX_FILES: usize = 20_000;
// home/choice.rs
/// The key of the choice that covers the file, the nearest at or above it.
pub fn chosen_at<'a>(&'a self, file: &str, name: &str, above: impl IntoIterator<Item = &'a str>) -> Option<&'a str>;

// home/reading.rs
/// One chosen file that the job will read.
pub struct ToRead { pub key: String, pub names: Vec<String>, pub content_hash: String, pub size: u64 }
/// A code root with every file its tree needs. `names` start below the root.
/// `context` is empty without `only`: files that are analyzed for links and not read again.
pub struct CodeRoot { pub root: String, pub files: Vec<ToRead>, pub context: Vec<ToRead> }
#[derive(Default)]
pub struct ReadPlan { pub documents: Vec<ToRead>, pub code: Vec<CodeRoot>, pub counts: Counts, pub not_read: Vec<NotRead> }
#[derive(Default, Serialize)]
pub struct Counts { pub chosen: u64, pub current: u64, pub documents: u64, pub code_files: u64,
    pub code_roots: u64, pub needs_bytes: u64, pub not_taken: u64, pub left: u64,
    pub unrouted: BTreeMap<String, u64>, pub complete: bool }
/// Which files a read is about. `only`: the row keys a request names. None is the whole chosen set.
/// `older_than`: readings made before it are made again.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Which { pub only: Option<Vec<String>>, pub older_than: Option<String> }
/// A named file that is not read, and why.
#[derive(Clone, Serialize)]
pub struct NotRead { pub key: String, pub reason: &'static str }
/// `budget`: stop between pages after it.
pub async fn plan(pool: &ArangoPool, which: &Which, budget: Option<Duration>) -> Result<ReadPlan, HandlerError>;
/// The same walk with counts alone. It holds no file names.
pub async fn count(pool: &ArangoPool, which: &Which, budget: Option<Duration>) -> Result<Counts, HandlerError>;
/// The rows of the named files alone, in one query. Which are to be read, and why each other one is not.
pub async fn named(pool: &ArangoPool, keys: &[String], older_than: Option<&str>) -> Result<(Vec<String>, Vec<NotRead>), HandlerError>;

pub struct Reading { pub file: String, pub to: String, pub hash: String, pub root: Option<String>, pub job: String }
pub enum Recorded { Current, Drifted, LeftTheMap, TooManyOldRows }
pub async fn record(pool: &ArangoPool, reading: Reading) -> Result<Recorded, HandlerError>;
/// Bring `state` in step with the edges and stamps. Returns how many rows changed.
/// `only`: these files and no other.
pub async fn settle(pool: &ArangoPool, only: Option<&[String]>) -> Result<u64, HandlerError>;
/// Pure. The state that a row and the hash of its reading give.
pub fn state_of(row: &Value, reading_hash: Option<&str>) -> &'static str;
```

**The edge**, `home_reading_edges/K`. Its key is the file's key, so one file has one reading.

```json
{"_key": "K", "_from": "home_files/K", "_to": "documents/K", "hash": "...", "read_at": "...",
 "root": "<folder key, code only>", "old": ["codebase_files/..."], "job": "<job id>"}
```

The largest edge is under 4 KiB: 16 entries of `old`, each under 150 bytes, and the rest under 1 KiB.

**A file is read when** it is present, `upload_of` gives `Kept`, its `route` is `document` or `code`, and one of these holds:

- it has no edge, or the row its edge names is missing,
- the edge's `hash` is not the row's `content_hash`,
- the edge's `read_at` is before `older_than`,
- its id would now be another. A document's id is `documents/K`. A code file's id is `codebase_files/` with `scoped_file_key(root, place below root)`. This finds a code file that moved inside its project, and a file whose new extension changes its route. A moved or renamed document keeps its id.

When one file of a code root is read, the tree holds every chosen code file of that root whose copy is held, because imports are resolved over the files of one run (`codebase_ingest.rs:502`). It also holds the root's small unrouted files. The pipeline skips the unchanged ones by hash. A code root that does not fit the rest of the 20,000 is left for the next job. One that alone holds more is counted as failed with `root_too_large`.

**With `only`,** the same rules decide, and only for the named files. `older_than` stays one more reason to read, for a named file alone. It never adds a file. Each named file that is not read gets the first reason that fits:

| `reason` | The named file |
| --- | --- |
| `not_mapped` | No row of `home_files` in the caller's own map has this key. A key of a folder and a key of another user's map look the same |
| `gone` | The row is there, and the file is no longer in the home folder |
| `not_chosen` | No choice covers it. This holds also while an old copy is still there |
| `not_taken` | Step 2 does not take such a file, for example a link |
| `unrouted` | Nothing here reads its extension |
| `needs_bytes` | It is chosen, and the backend holds no copy that fits the row |
| `current` | It has a reading of these bytes, and `older_than` does not ask for a newer one |

The counts then cover the named files alone. `chosen` is how many of them a choice covers. `left` is how many named files did not fit the 20,000 of this job, which takes two or more very large code roots. **`left` never counts another file that waits.**

For a named code file, `files` of its root holds the named files. `context` holds the other chosen code files of the root that are `current`. A file that waits is in neither. Both together count against the 20,000, and a root that is too large alone fails with `root_too_large`, as before.

**The code root** is the `root` on the edge while that folder is still above the file. Otherwise it is the nearest folder above with `repo: true`, and otherwise the folder `chosen_at` names. A choice on the file itself gives the folder that holds it.

**`state_of`:** not present is `gone`. No reading is `mapped`. The reading's hash equal to `content_hash`, with `hashed_size` and `hashed_mtime` equal to `size` and `mtime`, is `current`. Anything else is `drifted`.

**`record`** is one `in_transaction` that locks `home_files` and `home_reading_edges`. It reads the row again.

- No row: it writes nothing and gives `LeftTheMap`. The caller removes the reading it just stored.
- Otherwise it writes the edge and `state`. When `to` differs from the old edge's `_to`, the old id joins `old`. The caller purges the ids in `old` afterwards, and takes each off the edge when it is gone. A run that stops in between is finished by the next one, which starts with the edges that hold an `old`.

`settle` pages the edges by key, 2,000 at a time, and writes `state` only where it differs. It covers a touched file and a file that came back, for which nothing is read.

- [ ] **Step 1: Write the failing tests.**

Local, in `home::reading::tests`:

- `a_file_is_read_for_each_reason_and_for_no_other`: a table with one row for each reason above, and one `current` file that is not read.
- `a_moved_document_is_not_read_and_a_moved_code_file_is`.
- `the_code_root_is_the_nearest_repo_then_the_choice`: with a repo, with none, and with a choice on the file itself.
- `a_recorded_root_is_kept_while_it_is_above_the_file`: a new `repo` mark lower down changes nothing. A move out of the root gives a new one.
- `a_renamed_project_keeps_every_code_key`.
- `state_of_follows_presence_then_reading_then_stamp`: every row of the table of design section 3.
- `each_named_file_that_is_not_read_has_the_first_reason_that_fits`: one row for each reason of the table.
- `older_than_adds_no_file_that_was_not_named`.
- In `home::choice::tests`: `chosen_at_names_the_nearest_choice`.

CI, in `tests/home_read.rs`, with `with_home` from step 1:

- `one_file_makes_the_whole_code_root_run_and_no_document`.
- `named_files_are_planned_alone`: ten files wait and two are named. The plan holds two, `left` is 0, and `settle` with `only` changes no other row.
- `a_named_code_file_has_only_read_files_as_context`: one file of the root is `current` and one waits. The first is in `context`, and the second is nowhere.
- `a_full_job_leaves_the_rest`: the limit is a parameter of an inner function, set to 5. Two rounds take everything once.
- `a_file_that_left_the_map_during_the_read_leaves_no_reading`: the row goes between `plan` and `record`. The answer is `LeftTheMap` and no edge is there.
- `a_record_with_another_id_keeps_the_old_one_on_the_edge`.
- `a_touched_file_is_current_again_without_a_read`: `home::apply` changes `mtime`, `home::put` asks and stamps, `settle` gives `current`.
- `a_gone_file_that_is_read_stays_gone`: the edge has the new hash and the state is `gone`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::reading`. Expected: a compile error.
- [ ] **Step 3: Write it.** The queries name collections only through bind variables. Section 8.1 of the ontology gains `home_reading_edges` as ingest-owned, the edge's fields, and that `ingest_root` holds a folder key for a file read through the map, so `codebase drift` does not apply to it.
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib home::`, then `cargo test -p hades-core --test home_read --no-run`. CI: `python3 scripts/test_isolated_database.py --docker --contract home_read`.
- [ ] **Step 5: Commit.** `git commit -m "Say which chosen files a read takes and record each reading (g13 step 3)"`

---

### Task 2: The named tree of one job

**Proof:** local. A security reviewer reads this task first. The whole task rests on the owner's pick `by-key` (g13s2-copy-names).

**Files:**
- Create: `crates/hades-core/src/home/view.rs`
- Modify: `home/files.rs`, `home/mod.rs`

**Interfaces:**
- Consumes: `MapKey`, `UserFiles`, `OpenHome`, `name_refusal`.
- Produces:

```rust
pub const VIEW_MAX_DEPTH: usize = 64;
pub const VIEW_MAX_PATH: usize = 3_000;
/// Held for a whole read. The kernel frees it when the process ends.
pub struct ReadLock(OwnedFd);
/// Why one file is not in the tree: "name", "too_deep", "taken", "no_copy".
pub enum Linked { Yes(PathBuf), No(&'static str) }
impl UserFiles {
    /// None while another process reads for this user. It makes the user's folder if needed.
    pub fn read_lock(&self) -> io::Result<Option<ReadLock>>;
    pub fn open_view(&self, job: &str) -> io::Result<View>;
    /// Remove one job's tree. A missing tree is no error.
    pub fn remove_view(&self, job: &str) -> io::Result<()>;
    /// Daemon start: remove every tree and named copy that no running read owns.
    pub fn clear_views(&self) -> io::Result<u64>;
    /// One copy under a short-lived name with `ext`. Dropping it removes the name.
    pub fn named_copy(&self, key: &MapKey, ext: &str) -> io::Result<Option<NamedCopy>>;
}
impl View {
    pub fn link_document(&self, key: &MapKey, name: &str) -> io::Result<Linked>;
    pub fn link_code(&self, root: &MapKey, names: &[String], key: &MapKey) -> io::Result<Linked>;
    pub fn code_base(&self, root: &MapKey) -> PathBuf;
}
```

```
<user files dir>/<database>/
  read.lock                         0600, empty, never removed
  view-<job id>/                    0700, for one job
    documents/<file key>/<name>     a hard link to home/<file key>
    code/<root key>/<names...>      the same, at its place below the code root
  figure-<32 hex characters>/file.<ext>     for one db_figure call
```

- Each document has a folder of its own, so two files with one name never meet. No folder name above a document or a code root is written to disk.
- Each name goes through `name_refusal` and is made or opened relative to the open folder above it, with `NOFOLLOW`. `linkat` is given the open `home` folder and the key, without the flag that follows a link.
- A tree is on the same file system as `home`, so a hard link is always possible. It takes no space, and it keeps the bytes it was made with when an upload renames a new file into place.
- Links are made in groups of 2,000 under the folder lock, so an upload waits for one group at most.
- Removal opens each folder relative to its parent and never follows a link. The depth bound keeps the open folders under 70.
- `ext` for `named_copy` is 1 to 16 of `a-z 0-9`. Anything else gives a name without an extension.
- `clear_views` does nothing for a user whose read lock is held.

- [ ] **Step 1: Write the failing tests** in `home::view::tests`, on a `tempfile` folder.

- `two_documents_with_one_name_are_both_linked`.
- `a_code_file_sits_at_its_place_below_the_root`.
- `a_name_that_is_no_name_is_not_linked`: `..`, a name with a slash, and an empty name. Nothing outside the tree changes.
- `a_planted_link_on_the_way_is_not_followed`: a link where the tree wants a folder, at each level.
- `a_planted_link_at_the_key_is_not_opened`: `home/<key>` is a link to a file outside. The answer is `no_copy`.
- `the_65th_level_is_refused_and_the_64th_is_not`, and the same for 3,000 and 3,001 bytes.
- `a_new_upload_does_not_change_the_linked_bytes`.
- `removing_a_tree_leaves_the_copies_and_follows_no_link`: a link in the tree points to a folder outside, which stays whole.
- `a_second_reader_gets_no_lock_and_a_dead_one_frees_it`: a child process takes the lock and is killed.
- `clear_views_leaves_the_tree_of_a_running_read`.
- `a_named_copy_goes_when_it_is_dropped`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::view`. Expected: a compile error.
- [ ] **Step 3: Write it.** No `unsafe`, and no `std::fs` call on a path below the files dir, except in tests.
- [ ] **Step 4: Run.** Expected: all pass. Take `NOFOLLOW` off the folder open by editing, see `a_planted_link_on_the_way_is_not_followed` fail, and put it back by editing.
- [ ] **Step 5: Commit.** `git commit -m "Give one read a named tree of the kept copies (g13 step 3)"`

---

### Task 3: Documents under a file's key

**Proof:** CI, and one local test.

**Files:**
- Modify: `crates/hades-cli/src/commands/ingest.rs:487-690`, `:765-960`, `crates/hades-core/src/pipeline/orchestrator.rs:732-745`

**Interfaces:**
- Produces:

```rust
// commands/ingest.rs
pub(crate) struct KeyedDocument { pub key: String, pub path: PathBuf }
pub(crate) struct KeyedResult { pub key: String, pub hash: Option<String>, pub error: Option<String> }
/// Read documents whose key is given. `on_done` runs after each one, before the next result.
pub(crate) async fn run_keyed<F, Fut>(config: &HadesConfig, documents: Vec<KeyedDocument>, force: bool, on_done: F)
    -> Result<Vec<KeyedResult>>
where F: Fn(KeyedResult) -> Fut + Send + Sync + 'static, Fut: Future<Output = KeyedResult> + Send;
// pipeline: PipelineConfig gains
/// The extractor repeats the path it was given. False leaves that field out of the row.
pub keep_source: bool,   // true everywhere but in run_keyed
```

Today one `custom_id` serves a whole run (`ingest.rs:626`). The service set-up in `run_phase` and the per-file work in `ingest_file` move into functions that both callers use. `run_phase` keeps its behavior and its output.

What `run_keyed` does differently for each file:

- The key is the given one. `derive_doc_key` and the collision check are not used, because one key belongs to one file.
- The unchanged skip stays: a stored `content_hash` equal to the file's hash reads nothing and embeds nothing. The result still holds the hash, so a reading that was stored but not recorded is recorded now.
- The row gets `source: "home_map"`, `content_hash`, `ingested_at` and `status`. It gets no `source_path`, `source_rel` or `source_git`. `extractor_metadata` loses `source`, which the extractor fills with the path (`hades-extractor/src/service.rs:816`).
- The item id is the key, so no checkpoint, log line or result names a path.
- `git` is not run.

- [ ] **Step 1: Write the failing tests.** The embedder of `codebase_lifecycle.rs` gains `embed_calls: Arc<AtomicUsize>` and answers a picture with a fixed vector.

Local, in `ingest.rs`: `a_keyed_row_names_no_path`: the pure function that builds the metadata, given a path, returns no value that holds it.

CI, in `codebase_lifecycle.rs`: `two_documents_with_one_name_are_both_stored`: `a/notes.md` and `b/notes.md` with two keys. Two rows, each with its own text. This is the overwrite case of the design. `a_name_no_document_key_allows_is_stored`: `R&D plan (2).md`. `an_unchanged_keyed_document_is_not_embedded`: `embed_calls` does not move, and the result holds the hash. These call `run_keyed` through the child of Task 5, so they stay red until then. Mark them with the task number.

- [ ] **Step 2: See the local one fail.** Run: `cargo test -p hades-cli --bin hades commands::ingest`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** The same command, and `cargo test -p hades-core --lib pipeline::`. Expected: all pass. The CI contracts `document_replacement_db` and `figures_db`, and `--cli-lifecycle`, pass with no change to their old assertions.
- [ ] **Step 5: Commit.** `git commit -m "Let a document ingest take a key for each file (g13 step 3)"`

---

### Task 4: Code under a folder's key, with no outside program

**Proof:** local and CI. The rule against outside programs is the owner's pick `in-process`.

**Files:**
- Modify: `crates/hades-cli/src/commands/codebase_ingest.rs:166-340` and the callers of `base.to_str()` at `:1223`, `crates/hades-core/src/code/mod.rs:32-38`, `:120-142`

**Interfaces:**
- Produces:

```rust
// commands/codebase_ingest.rs
/// What the code phase runs over.
pub enum CodeSource {
    /// Today's behavior: discover the files, take the namespace from the path.
    Tree(PathBuf),
    /// A named tree of a home read. No discovery, no git, no language server, no libclang.
    /// `context`: files that are read already. They are analyzed for links and never stored again.
    Home { base: PathBuf, namespace: String, files: Vec<PathBuf>, context: Vec<PathBuf> },
}
// code/mod.rs
pub struct AnalysisOptions {
    pub compilation_database: Option<PathBuf>,
    /// Use only parsers that read the text they are given. libclang opens what an `#include` names.
    pub text_only: bool,
}
```

- `run_phase` takes a `CodeSource` in place of `path`. `namespace` is passed to `preflight_file_identities` as an argument.
- With `Home`: `ingest_root` on each row is the namespace, which is the root folder's key. `source_git` is null. Ignore files inside the project have no say, because the person chose the files.
- `preflight_or_bail`, `prepare_rust_analyzer_phase` and the gopls phase are not reached. A summary field `analyzers: "in_process"` says so.
- With `text_only`, C, C++ and CUDA go to tree-sitter through the fallback that exists (`code/mod.rs:110`), at the tier `structural`. Go is `structural` as it is before gopls runs. Rust (`syn`) and Python stay `semantic`.
- **A file of `context` takes the branch that skips an unchanged file today** (`codebase_ingest.rs:1554`), whatever `force` says. That branch already hands the file's symbols to the link stage and stores nothing for it. A context file whose stored row is gone, has another hash or waits for its links is left out. It is never stored in its place. The link stage may write an edge between a context file and a named file. So a named file is linked to what was read before it.
- Without an embedder `Home` returns an error before the first file (call 3). A code file that is not UTF-8 fails by itself, as today.

- [ ] **Step 1: Write the failing tests.**

Local: in `code::tests`, `text_only_never_opens_an_include`: a C++ source that includes a FIFO by its absolute path. The analysis returns within 5 seconds with the tier `structural`. With `libclang` it would block. In `codebase_ingest.rs`, `a_home_source_takes_its_namespace_and_not_its_path`: the key of `src/lib.rs` equals `scoped_file_key(<folder key>, "src/lib.rs")` for two different bases. `a_context_file_is_never_stored`: with `force`, and with a stored row of another hash. Neither sends a write for it.

CI, in `codebase_lifecycle.rs`, through the child of Task 5 and red until then:

- `a_home_read_starts_no_program`: `PATH` holds a folder with `git`, `cargo`, `rust-analyzer`, `gopls` and `go`, each a script that writes a marker file. The project holds a `Cargo.toml`, a `build.rs`, a `.cargo/config.toml` and a `go.mod`. The read completes and no marker is there.
- `an_ignore_file_drops_no_chosen_file`.
- `a_code_file_moved_in_its_project_has_one_row`: the new key is there, the old row, its symbols and its chunks are gone, and the edge points at the new one.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib code::`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib code::` and `cargo test -p hades-cli --bin hades`. CI: `python3 scripts/test_isolated_database.py --docker --cli-lifecycle` and `file_identity`, with their old assertions unchanged.
- [ ] **Step 5: Commit.** `git commit -m "Let a code ingest take a namespace and read text only (g13 step 3)"`

---

### Task 5: The job

**Proof:** CI, and local tests for the envelope and the texts.

**Files:**
- Create: `crates/hades-core/src/home/ingest.rs`, `home/links.rs`, `crates/hades-cli/src/commands/home_read.rs`, `testdata/home/ingest_call.json`, `ingest_reply.json`, `ingest_dry_reply.json`, `ingest_status_reply.json`, `ingest_files_call.json`, `ingest_files_reply.json`, `ingest_files_nothing_reply.json`
- Modify: `home/model.rs`, `config/types.rs:28`, `config/snapshot.rs`, `ingest_jobs/records.rs`, `crates/hades-cli/src/main.rs:430-490`, `commands/daemon.rs` (`prepare_mcp`), `dispatch.rs` (`HandlerError`, and `db_purge` at `:2741` becomes `pub(crate)`), `home/files.rs`, `service.rs` (`handler_error_code`), `CHANGELOG.md`

**Interfaces:**
- Consumes: Tasks 1 to 4, `home::sweep`.
- Produces:

```rust
// home/model.rs
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestParams {
    #[serde(default)] pub dry_run: bool,
    pub older_than: Option<String>,                 // a time that `valid_time` accepts
    pub files: Option<Vec<String>>,                 // 1 to 20 row keys of `home_files`
    #[serde(skip)] pub user_files: Option<UserFiles>,   // from the transport
}
pub const MAX_NAMED_FILES: usize = 20;
// home/ingest.rs
pub async fn ingest(pool: &ArangoPool, config: &HadesConfig, params: IngestParams) -> Result<Value, HandlerError>;
/// What the child is told. Only the sealed snapshot carries it.
#[derive(Clone, Serialize, Deserialize)]
pub struct HomeRead { pub files: UserFiles, pub job: String, pub which: Which }
// config/types.rs, runtime only and skipped by YAML, like `ingest_binding`
pub home_read: Option<HomeRead>,
// dispatch.rs. Code: READ_REFUSED
#[error("{reason}: {detail}")]
ReadRefused { reason: &'static str, detail: String },
// ingest_jobs/records.rs
pub(crate) async fn start_home(pool: &ArangoPool, config: &HadesConfig, read: HomeRead) -> Result<Value, HandlerError>;
// home/links.rs
/// Authored edges that end at each reading or at a part of it, counted by collection.
pub async fn links_to(pool: &ArangoPool, readings: &[String]) -> Result<HashMap<String, BTreeMap<String, u64>>, HandlerError>;
pub enum Purged { Removed, Linked(BTreeMap<String, u64>) }
/// The handler behind `db.purge` for one reading. Without `with_links`, a reading with links stays.
pub async fn purge_reading(pool: &ArangoPool, reading: &str, with_links: bool) -> Result<Purged, HandlerError>;
```

`links_to` looks at every edge collection except the four code relations and the two of the map. For a document it looks for edges at the document, its chunks and its figures. For a code file it looks at the file and its symbols. One query for each collection covers all readings of the call, at most 50. A failed query ends the call before anything is removed, as in `codebase_retire.rs`.

**`files` on the wire is the list of row keys.** The user's folder is `user_files` in this one struct, because the two would share a name. The other home commands keep the name they have.

`UserFiles` gains `Serialize` and `Deserialize` for the snapshot alone. No request type reads it, because every such field is skipped.

`Envelope` in `snapshot.rs` gains `home_read` with a default, and its version becomes 4. `load_ingest` accepts 1 to 4.

**The request.** In this order:

| Reason | When | Detail |
| --- | --- | --- |
| (`INVALID_PARAMS`) | `older_than` is not a time | step 1's text for a time |
| (`INVALID_PARAMS`) | `files` is empty or holds more than 20 | `files names 1 to 20 row keys of home_files. This call names 21` |
| (`INVALID_PARAMS`) | a key fails `valid_key` | `files[3] is not a row key of home_files. A key is 32 lowercase hexadecimal characters` |
| (`INVALID_PARAMS`) | a key stands twice | `files names the same row key twice, at 2 and at 5` |
| `off` | no `user_files` | `this endpoint keeps no copies of chosen files, so there is nothing to read` |
| `model_bound` | the database is a managed workspace | `this database is bound to a model profile and holds no home map` |
| `busy` | the read lock is held | `a read of this user's chosen files is running` |
| `busy` | two jobs run in the service | `2 ingest jobs are running on this backend, and it runs 2 at a time` |

A dry run does not look at the last two rows. The `INVALID_PARAMS` rows come before any query.

**With `files`,** `reading::named` runs after `model_bound` and before `busy`. Every named file that will not be read is in `not_read`, with its reason from Task 1. None is dropped in silence.

- At least one is to be read: the job starts, and the reply gains `not_read`.
- None is: no lock is taken, no job starts and no row is written. The reply is `{"job_id": null, "status": "nothing_to_read", "database", "not_read"}`. It is a success and not a refusal, because a file that is `current` is the common case.
- With `dry_run`: the counts of the named files alone, and `not_read`.
- `busy` keeps nothing for later. The same call, sent again, reads the same files.

**Naming a file gives no new right.** The tier, the home-map gate and the own-database rule are those of the call without `files`. A key is only looked up in `home_files` of the caller's own database, and it is never made into a path before a row was found.

With `dry_run` the reply is the counts of `reading::count` with a budget of 40 seconds. `complete: false` says that the time ended first. **A dry run writes nothing:** no sweep, no state, no folder, no job row.

Otherwise the call takes the read lock to see that no read runs. Under it, every job row with `kind: "home"` that is `starting` or `running` is one whose process has died. It is set to `failed` with the detail `the backend stopped while this read was running`, and its tree is removed. Then the lock is let go, the job row is written and the child starts. The child takes the lock for itself. If another child was faster, it ends with `busy`.

The job row: `{_key, kind: "home", status, owner_instance, database, older_than, files, started_at}`. `files` is the list of keys, or null. It has no `path`. The reply: `{"job_id", "status": "running", "database", "poll": "ingest_status"}`.

**The child** is `hades ingest --resolved-config-fd N`. With `home_read` in the snapshot, `main.rs` calls `home_read::run`, and any input path beside it is an error. It does this:

1. Take the read lock. Connect to the database, the embedder and the extractor. A missing service ends the job before anything changes.
2. `home::sweep`. The copies of files that no choice covers go, and their readings stay (design, section 6). **With named files this step is left out.** So `copies_removed` is 0, and no copy of any file goes.
3. `settle`. Then purge what the edges hold under `old`. With named files both look at the named files alone.
4. `plan`, with the same named files. It looks at each one again, so a file that lost its choice since the request is in `not_read` of the envelope. Make the tree. A file that cannot be linked is a failed file, and the rest go on.
5. Each code root through `run_phase` with `CodeSource::Home`. After the phase, `record` each file that is stored and has no `relationships_pending`.
6. The documents through `run_keyed`. `on_done` calls `record` after each one.
7. For `LeftTheMap`, purge the reading and fail the file with `left_map`. For a changed id, purge the old row, with `purge_reading` and without `with_links`.
8. Print the envelope.

```json
{"outcome": "partial", "copies_removed": 0, "analyzers": "in_process",
 "documents": {"read": 0, "unchanged": 0, "failed": 0},
 "code": {"roots": 0, "read": 0, "unchanged": 0, "failed": 0},
 "needs_bytes": 0, "left": 0, "drifted": 0, "kept_for_links": 0, "not_read": [],
 "failed": [{"key": "...", "reason": "too_large", "detail": "..."}], "failed_total": 0}
```

`not_read` is empty without named files. A file of `context` is in no count. `outcome` is `completed` with no failed file, `partial` when some were read, and `failed` when none was. The reasons are `name`, `too_deep`, `taken`, `no_copy`, `too_large`, `root_too_large`, `not_utf8`, `extract`, `embed`, `store`, `left_map` and `old_rows`.

**The owner** in the daemon removes the tree after the child is reaped, at every end of `own_start`. The child cannot do it, because a stop kills it at once. `prepare_mcp` calls `clear_views` for each account client.

**No path in the job row.** The owner replaces the text of the user's folder with `<files>` in `result` and `detail` before it writes them. A cut stderr tail may begin in the middle of a path, so its first line is dropped.

**When a read is cut off, or a file changes:**

| What happens | What is left | What the next read does |
| --- | --- | --- |
| The child dies during a document | The old reading, or the new one without its edge. The store is one transaction. | Reads it, or records it by its hash with nothing embedded |
| The child dies during a code root | Whole files. No edge of this root is new. | Runs the root again. Unchanged files are skipped by hash |
| The daemon dies | The child runs on under its lock, or dies with it. The row says `running`. | Closes the row and removes the tree |
| A new upload during the read | The job goes on with the old bytes. The edge holds their hash and the state is `drifted`. | Reads the new bytes |
| The file is edited at home, not mapped yet | `current`, for the bytes the map knows | The next map run makes it `drifted` |
| The file leaves the map during the read | No reading, and a failed file `left_map` | Nothing |
| The choice is taken back during the read | The reading, and the copy until the next read | Deletes the copy. The reading stays |

- [ ] **Step 1: Write the failing tests.**

Local: `the_snapshot_carries_a_home_read_and_yaml_cannot` in `config::snapshot`. In `records.rs`: `the_users_folder_is_taken_out_of_every_text`, and `the_first_line_of_a_cut_tail_is_dropped`. In `home_read.rs`: `the_result_names_200_failures_and_counts_all`, and `the_ingest_fixtures_match`. In `home::ingest::tests`, on the mock: `a_bad_list_of_files_reaches_no_database`, with an empty list, 21 keys, a key twice, a key in capitals and a path. Each gives its text, and the mock saw no request.

CI, in `codebase_lifecycle.rs`. A helper makes a database with `home.yaml`, maps, chooses and puts files through `hades_core::home`, then starts the child with a sealed snapshot, as the daemon does.

- `both_halves_link_back_to_the_map`: a repo with two Python files that import each other, a `Makefile`, a Markdown file, and a PNG. Each of the four readable files has an edge from its row to a stored document or code row. `graph_traverse` on `home_map` from the folder reaches both halves. The import edge is there. All four are `current`. `codebase_files` rows have the folder's key as `ingest_root`.
- `a_moved_document_is_not_embedded_again`: move the folder with `home::apply`, read again. `embed_calls` does not move. This is the design's test "the embedder is called zero times".
- `an_edited_file_is_drifted_and_then_current`: with one row in each collection after it, and only the new text.
- `a_file_no_longer_chosen_keeps_its_reading`: after the read the copy is gone. The document, the edge and the state are as before.
- `a_killed_read_is_finished_by_the_next_one`: the embedder holds the second document and the child is killed. The first is `current`. The next read ends `completed`, and the first is not embedded again.
- `a_new_upload_during_a_read_leaves_the_file_drifted`.
- `no_row_and_no_reply_names_the_users_folder`: the fake extractor repeats its path in `source` and fails one file with an error that holds it. Every row of every collection and the envelope are searched for the folder's text.
- `a_read_of_named_files_reads_those_alone`: five documents wait and two are named. Two are `current`. The other three have no reading, no edge and no vector, and `embed_calls` fits two. `left` is 0. A read without `files` then reads the three.
- `a_read_of_named_files_deletes_no_copy`: another file has lost its choice and its copy is still there. After the named read the copy is there. After a read without `files` it is gone.
- `a_named_code_file_reads_no_file_of_its_project`: `a.py` is read, `c.py` waits, and `b.py` is named and imports both. The stored rows, chunks and vectors of `a.py` do not change, and `c.py` has no row. The edge from `b.py` to `a.py` is there. After `c.py` is read, so is the edge from `b.py` to it.
- `a_read_without_an_embedder_changes_nothing`.
- `one_bad_file_leaves_the_rest_read`: `partial`, with that file's key.
- `an_old_code_row_with_links_stays_after_a_move`: `kept_for_links` is 1 and the old id is still on the edge.

In `tests/home_read.rs`: `a_dry_run_writes_nothing` compares a dump of every collection and a listing of the folder, with and without `files`. `each_file_that_is_not_read_is_named`: one key for each reason of Task 1 and one to read. The job starts, and `not_read` has the others. `nothing_to_read_starts_no_job`: a `current` file alone. The jobs collection has the same count, and it answers so while another read holds the lock. `a_named_file_is_read_again_when_its_reading_is_older`: with `older_than`, the named file only. `the_counts_name_100_extensions_and_other`. `a_dead_read_is_closed_and_does_not_block`: a job row of another instance is `running`, and `ingest` starts one.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib home::ingest && cargo test -p hades-core --lib config::snapshot`. Expected: a compile error.
- [ ] **Step 3: Write it.** The changelog line, under "Added": the chosen files of a home map can be read into the user's own database.
- [ ] **Step 4: Run.** `cargo test --workspace --lib --bins`. CI: `--cli-lifecycle`, and the contract `home_read`. The tests of Tasks 3 and 4 that waited pass now.
- [ ] **Step 5: Commit.** `git commit -m "Read the chosen files in one detached job (g13 step 3)"`

---

### Task 6: A figure and a hit find their file through the map

**Proof:** CI.

**Files:**
- Create: `crates/hades-core/src/home/place.rs`
- Modify: `crates/hades-core/src/dispatch.rs:1893-2130` (`db_figure`), `:6190-6360` (`db_query`), `:6540` (`rank_figures`), `DbFigureParams`

**Interfaces:**
- Consumes: Tasks 1 and 2, `home::paths`.
- Produces:

```rust
pub const PLACE_BYTES: usize = 256 * 1024;
/// The mapped file behind one reading, found by the id of the reading.
pub struct Source { pub file: String, pub name: String, pub ext: String, pub present: bool, pub chosen: bool,
    pub kept: bool, pub place: Option<String> }
pub async fn source_of(pool: &ArangoPool, document: &str) -> Result<Option<Source>, HandlerError>;
/// Add `home_file` and `source_rel` to rows, best first, until the budget is used.
pub(crate) async fn add_places(pool: &ArangoPool, rows: &mut [Value], collection: &str) -> &'static str;
// dispatch.rs, DbFigureParams gains, from the transport
#[serde(skip)] pub files: Option<UserFiles>,
```

**`db_figure`.** The first query also returns `d.source`. Only when it is `home_map` is the map asked. So a database without a map runs the same query as today.

- The file is opened as a `NamedCopy` with the row's extension. The pictures inside a DOCX, a PPTX, an HTML file or an archive need that extension, because the extractor routes by it (`hades-extractor/src/route.rs:53`). Whether a file is a PDF is also decided by `ext` and not by a path. The attach scope of this call is the one folder made for it.
- Hash checks stay as they are. `source_rel` is the place in the home folder now.
- A copy that is not there is `missing`. The detail follows `figure '{figure_key}' (source_rel '{place}'): `
  - `the backend holds no copy, because no choice covers its file`
  - `the backend holds no copy, because its file is gone from the home folder`
  - `the backend holds no copy, and the file is chosen, so the next upload brings one`
- A new copy that was not read yet is `changed`: `the file changed since it was read, and the next home_ingest reads it again`.

**`db_query`.** After the results are ranked and cut, `add_places` runs for the passages and for the figures. For each row it looks up the edge that ends at the row's document or code file. It uses the edge index on `_to`. It then asks `home::paths` for at most 64 folders at a time, which is at most 256 KiB. It asks for the next group only while the places held are under `PLACE_BYTES`. A later row keeps `home_file` and has `source_rel: null`. `places_state` is `ok`, `cut`, `absent` or `failed`. A failure here never fails the search. A database without `home_reading_edges` gives `absent` and no new field in the rows.

- [ ] **Step 1: Write the failing tests** in `tests/home_read.rs`, with the fake extractor and embedder of `figures_db.rs`.

- `a_renamed_folder_keeps_the_figure`: a PNG, a PDF figure and a DOCX figure, each read under a folder. The folder is renamed with `home::apply`. `db.figure` returns the same three pictures, and `source_rel` has the new folder name.
- `a_renamed_folder_keeps_the_search_hit`: one passage of a document and one of a code file. After the rename the same keys come back in the same order, with the new `source_rel`, and nothing was read in between.
- `the_extractor_gets_the_files_extension`: the fake refuses a path without `.docx`.
- `each_missing_copy_says_why`: the three details, and no folder path in any of them.
- `a_new_copy_that_was_not_read_is_changed`.
- `places_stop_at_their_budget`: long folder names and 200 hits. The reply holds at most 256 KiB of places, `places_state` is `cut`, and no group of folders is asked for after the budget is used.
- `a_search_without_a_map_is_as_before`: an old database, with the same keys in each row as before this change.
- `no_named_copy_is_left_after_a_figure`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --test home_read --no-run`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib`. CI: contracts `home_read`, `figures_db` and `profiled_search`.
- [ ] **Step 5: Commit.** `git commit -m "Find a figure's file and a hit's place through the map (g13 step 3)"`

---

### Task 7: `home::forget`

**Proof:** CI.

**Files:**
- Create: `crates/hades-core/src/home/forget.rs`, `testdata/home/forget_call.json`, `forget_reply.json`
- Modify: `home/model.rs`, `home/mod.rs`

**Interfaces:**
- Consumes: Task 2's read lock, Task 5's `links_to` and `purge_reading`.
- Produces:

```rust
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForgetParams {
    #[serde(default)] pub dry_run: bool,
    #[serde(default)] pub with_links: bool,
    pub cursor: Option<String>,                     // a file key
    #[serde(skip)] pub files: Option<UserFiles>,    // from the transport
}
pub const FORGET_PAGE: usize = 50;
pub async fn forget(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError>;
```

`forget` pages `home_reading_edges` by key, 2,000 at a time. It takes the first 50 whose file is gone or whose file no choice covers. Nothing else can be named, so a request cannot point it at a chosen file or at a document from elsewhere.

For each reading, when `dry_run` is false: with links and without `with_links` it stays. Otherwise `purge_reading` runs for the edge's `_to` and each id in `old`. Then one transaction removes the edge. A present row becomes `mapped`. A gone row goes with its containing edge, and the map's `revision` goes up by one, so a map run in progress reads the map again. Authored edges are never removed. With `with_links` they stay and point at nothing, as after `db.purge`, and the reply counts them.

It holds the read lock for the call. A running read gives `READ_REFUSED`, `busy`. After 30 seconds no new reading is started.

```json
{"dry_run": true, "removed": 0, "kept_for_links": 0, "next": null,
 "readings": [{"file": "...", "reading": "documents/...", "name": "a.pdf", "why": "not_chosen",
               "links": {"notes_edges": 2}, "done": false}]}
```

It holds ids and names and no path. `next` can be set with fewer than 50 readings.

- [ ] **Step 1: Write the failing tests** in `tests/home_read.rs`:

- `a_deleted_file_is_gone_with_its_reading_until_it_is_forgotten`: the design's test. After `forget` the document, chunks, vectors, figures, edge, row and containing edge are gone, and `revision` is one higher.
- `a_chosen_file_is_never_forgotten`.
- `a_file_that_is_not_chosen_goes_back_to_mapped`: its row stays.
- `a_dry_run_of_forget_writes_nothing`.
- `a_reading_with_links_stays_until_the_call_says_so`: links at the document, at a chunk and at a symbol. With `with_links`, the reading goes and the three edges are still there.
- `forget_goes_on_after_a_stop`: the purge is done and the edge is still there, set by hand. The next call ends cleanly.
- `fifty_one_readings_take_two_calls`.
- `a_running_read_makes_forget_busy`: nothing is removed.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --test home_read --no-run`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-core --lib home::`. CI: contract `home_read`.
- [ ] **Step 5: Commit.** `git commit -m "Forget readings on request and report what hangs on them (g13 step 3)"`

---

### Task 8: The commands, the tools, and the check with logins on

**Proof:** local for the gates and the protocol. CI with logins on for the check of this step.

**Files:**
- Modify: `dispatch.rs`, `service.rs:270`, `:477-515`, `:601`, `mcp_clients.rs:289`, `mcp_server.rs:995-1015`, `:1700`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `crates/hades-cli/tests/codebase_lifecycle.rs:950-1000`, `docs/{model-operation-vocabulary,daemon-protocol,mcp-deployment}.md`, `CHANGELOG.md`

**Interfaces:**
- Produces:

```rust
#[serde(rename = "home.ingest")]
HomeIngest(crate::home::IngestParams),   // AccessTier::Provisioning, dry run too
#[serde(rename = "home.forget")]
HomeForget(crate::home::ForgetParams),   // AccessTier::Provisioning, dry run too
```

- Both stand in each place of `service.rs` that names `HomeApply`: the home-map gate, the own-database gate and the transport stamp. `apply_transport_authority` sets the user's folder on both and on `DbFigure`. On `HomeIngest` that field is `user_files`, and a list in `files` stays as the caller sent it. The local socket has no own database and is refused both.
- `ingest.start` from a policy with `DatabaseScope::Own` is `ACCESS_DENIED` before the path is looked at: `a client with its own database account reads its files through the home map, and holds no ingest by path. home_ingest starts a read of the chosen files`.
- `policy_for`: for an account entry of either tier, `provisioning.ingest_roots` is empty, and `attach_roots` is its own `home()` or empty. Step 2's `an_account_client_sees_pictures_from_its_own_folder_and_the_shared_ones` becomes `an_account_client_sees_pictures_from_its_own_folder_only`.
- The tool count goes from 30 to 32. Provisioning tools go from ten to twelve.

`home_ingest`, with `db`, `dry_run`, `older_than` and `files`:

> Start a read of the chosen files of the home folder, and return a job id. The job reads each chosen file whose copy the backend holds and that has no reading yet, or that changed since it was read. A document is stored under its file's row key, and a code file under a key made from its project folder, so a renamed folder leaves both in place. An edge in `home_reading_edges` runs from each file to what was read from it. Code is analyzed by parsers alone: no build tool or language server runs. `dry_run: true` starts nothing and changes nothing. Its reply counts the chosen files, those that are current, those to read, those whose copy has not arrived, and by extension those that nothing here can read. `older_than` is a time, and a reading made before it is made again. The backend's copies of files that are no longer chosen are deleted first, and what was read from them stays. One job reads at most 20000 files, and `left` counts the rest. `files` names 1 to 20 files by row key and limits the job to them: no other file is read, no copy is deleted, and `left` counts named files alone. A named file that is not read comes back in `not_read` with a reason: not_mapped, gone, not_chosen, not_taken, unrouted, needs_bytes or current. When none is left to read, no job starts and `job_id` is null. ingest_status reports the job, and names each failed file by its row key. A refusal comes back as READ_REFUSED with a reason first: off, busy or model_bound. Requires provisioning, and writes only into the client's own database.

`home_forget`, with `db`, `dry_run`, `with_links` and `cursor`:

> Remove what was read from files that are no longer chosen or are gone from the home folder. A chosen file is never touched. `dry_run: true` changes nothing and lists each reading with the authored links that end at it, counted by collection. A reading with such links is kept and named, unless `with_links` is true. The links themselves are never removed, and point at nothing once their reading is gone. One call handles at most 50 readings, and `next` is the cursor for the rest. The removal is final: the text and vectors come back only when the file is chosen and read again. READ_REFUSED with the reason busy means that a read is running. Requires provisioning, and writes only into the client's own database.

`ingest_start` loses its last sentence. In its place: "Requires provisioning, and writes only into a database whose name matches a provisioning prefix. A client with its own database account is refused: its files are read through home_ingest." `db_figure` gains: "For a file of the home map, `source_rel` is its place in the home folder now." `db_query` gains: "A hit read from a file of the home map carries `home_file`, the row key of that file, and `source_rel`, its place in the home folder now." The `ingest_status` text says "started by ingest_start or home_ingest". The "Home map" paragraph of the server instructions gains one sentence: "`home_ingest` reads the chosen files, and `home_forget` removes readings on request."

The documents: the vocabulary gains both tools and the edge's coverage row. The protocol gains both commands, `files` with the seven reasons of `not_read`, `READ_REFUSED`, its three reasons and the table "When a read is cut off". The deployment guide says that an account client has no ingest folder and no shared picture folder, and what the backend runs over an uploaded project.

- [ ] **Step 1: Write the failing tests.**

In `service.rs`:

- `home_ingest_and_forget_from_an_agent_entry_touch_nothing`: scope `Own`, no provisioning, `user_files` in a temporary folder that holds one copy. Both commands, with `dry_run` true and false. The text is `Agent session cannot invoke Provisioning-tier command on this endpoint`. The mock database saw no call, and the folder's listing and times are as before. The same for `home.apply`, `home.choose` and `home.put`.
- `home_ingest_and_forget_land_only_in_the_own_database`, and `the_local_socket_has_no_home_read`.
- `an_ingest_by_path_from_an_account_client_is_refused_before_the_path`: a path that exists, one that does not, and one inside the old shared root. One text, and no database call.
- `the_service_stamps_the_folder_on_each_home_command`: `files` in the params is an unknown field, and for `home.ingest` `user_files` is. An object in `files` of `home.ingest` is refused, and a list there never becomes a folder.
- `a_list_of_files_needs_the_same_tier_and_database`: the first two tests of this list again, with `files`.

In `mcp_protocol_tests.rs`: the counts become 32. `home_ingest_reaches_the_dispatcher_with_the_fixture`, also with `ingest_files_call.json`, and `home_forget_reaches_the_dispatcher_with_the_fixture`. `the_new_refusals_read_as_a_catalog` gains every text of Tasks 5 to 8.

In `codebase_lifecycle.rs`:

`account_wall_over_mcp`, block 2: alpha's `ingest_start` is refused with the text above. Then alpha maps, chooses and uploads the same Python file and calls `home_ingest`. The assertions that follow stay word for word: the job completes, alpha's database has the file, and beta's has no such collection. They prove that the child logs in as alpha.

`account_wall_home_read`, the check of s49. Alpha and beta are `provision`. A third entry has alpha's database and the tier `read`, as an agent's entry has.

1. Alpha maps a folder `Work` with a repo of two Python files, a Markdown file, and a PNG. It chooses `Work` and uploads. `home_ingest` with `dry_run` counts 4 chosen and 4 to read.
2. `home_ingest` completes. Each of the four files has a reading edge, two to `documents` and two to `codebase_files`. `home_list` gives `current` for each.
3. `db_query` finds a word of the Markdown file and a word of the Python file. `db_figure` returns the PNG.
4. Alpha renames `Work` to `Archive`, by one `move`. **The same two searches return the same keys, and the same figure key returns the same picture.** Each `source_rel` starts with `Archive/`.
5. `home_ingest` again: 0 read, and the embedder saw no call.
6. The third entry calls `home_ingest`, `home_forget`, `home_choose` and `home_put`. Each is `ACCESS_DENIED`. A dump of alpha's database and a listing of its folder are the same before and after. Its `db_query` and `db_figure` work.
7. Beta cannot read, forget or open a figure of alpha's. Beta's `db_figure` with alpha's figure key is not found. `a_key_of_another_users_map_is_not_mapped`: beta's `home_ingest` names one of alpha's file keys in `files`. The answer is `nothing_to_read` with `not_mapped`, the same as for a key that nobody has. Neither database changes.
8. Alpha takes the choice back and calls `home_ingest`. The folder `home` is empty, and both searches still answer. `db_figure` is `missing`, with the text for a file that no choice covers.
9. `home_forget` with `dry_run` lists four readings, and without it removes them. The searches find nothing.
10. No reply, no row of alpha's database and no log line at `info` or above holds the path of the files dir, a password or a token.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib service::` and `cargo test -p hades-cli --bin hades commands::mcp_`. Expected: a compile error, then the counts 30 against 32.
- [ ] **Step 3: Write the commands, tools, texts, fixtures and documents.**
- [ ] **Step 4: Run.** The same commands, all pass. CI: `python3 scripts/test_isolated_database.py --docker --accounts`.
- [ ] **Step 5: Commit.** `git commit -m "Add home_ingest and home_forget, and end ingest by path for account clients (g13 step 3)"`

---

## The front end half

### Task 9: A new place is matched by hash

**Proof:** local, and one CI test for the wider `back`.

**Files:**
- Modify: `crates/hades-core/src/home/model.rs:60`, `home/apply.rs:507`, `testdata/home/apply_call.json`, `crates/hades-frontend/src/map/{diff,wire,run}.rs`, `docs/daemon-protocol.md`, `docs/frontend-workspace.md`

**Interfaces:**
- Produces:

```rust
// home/model.rs. Both or neither. Without them a row goes back to its last place, as today.
Back { key: String, #[serde(default)] parent: Option<String>, #[serde(default)] name: Option<String>, node: Node },
// map/diff.rs
/// Files worth hashing: a walked file with no match, whose size a missing file with a reading has.
pub(crate) fn hash_candidates(walk: &Walk, plan: &Plan, stored: &Stored) -> Vec<usize>;
pub fn diff(walk: &Walk, stored: &Stored, hashes: &HashMap<usize, String>, new_key: &mut dyn FnMut() -> String) -> Result<Plan, WalkChanged>;
```

This is rule 3 of design section 1, after place and after device and inode. `run` compares once, hashes the candidates through `open_entry`, and compares again with the hashes.

- A missing file is a stored file with a `content_hash` and a state other than `mapped`, that is gone or that nothing in this walk matched. A file of size 0 is never matched by hash.
- An equal hash makes it the same node. A row that is still present gets a `move` and a `change`. A gone row gets a `back` with `parent` and `name`. The refusals of `move` for a place that is taken or unknown apply to this `back` too.
- With several files of one hash: first the pairs with the same name, then the rest in the byte order of key and of name.
- The hash stays on this machine. `sent` has no field for it. The summary gains `hashed: {files, bytes}`.
- With `--dry-run` nothing is opened, and `hashed.files` counts the candidates.

- [ ] **Step 1: Write the failing tests.**

In `map::diff::tests`: `a_file_at_a_new_place_with_the_same_bytes_keeps_its_key`, `another_file_of_the_same_size_is_new`, `a_copy_of_a_file_that_is_still_there_is_new`, `a_missing_file_without_a_reading_is_not_hashed`, `two_files_with_the_same_bytes_are_paired_by_name`, `an_empty_file_is_never_matched_by_hash`.

In `map::run::tests`: `only_candidates_are_opened` (every other file has mode 000), `no_request_holds_the_hash`, `a_new_machine_keeps_every_key`: another device and other inodes, a new time on every file, and one file moved. No `add` and no `gone` is sent.

In `home::apply::tests`: `back_to_another_place_checks_that_place`, `back_with_only_a_name_is_refused`. CI, in `tests/home_read.rs`: `a_file_that_came_back_elsewhere_is_current_without_a_read`: gone, back at a new place, asked for by `home::put` with the same hash, `settle`. The document was not touched.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer map::diff`. Expected: a compile error.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Run.** `cargo test -p hades-frontend --bin hades-viewer` and `cargo test -p hades-core --lib home::`. CI: contracts `home_map` and `home_read`.
- [ ] **Step 5: Commit.** `git commit -m "Match a file at a new place by its hash (g13 step 3)"`

---

### Task 10: `hades-viewer map ingest` and `map forget`

**Proof:** local, with the backend in memory.

**Files:**
- Create: `crates/hades-frontend/src/map/ingest.rs`, `map/forget.rs`
- Modify: `main.rs`, `map/mod.rs`, `map/run.rs`, `docs/frontend-workspace.md`, `CHANGELOG.md`

**Interfaces:**

```rust
// MapBackend gains
async fn ingest(&self, arguments: Value) -> Result<Value, ToolError>;
async fn job(&self, job_id: &str) -> Result<Value, ToolError>;      // ingest_status
async fn forget(&self, arguments: Value) -> Result<Value, ToolError>;
```

```
hades-viewer map ingest [--dry-run] [--again]
hades-viewer map forget [--yes] [--with-links]
```

**`map ingest`:** the upload run of step 2, then `home_ingest`, then `ingest_status` every 2 seconds, and every 10 seconds after the first minute. While the result has `left` over 0 and the round read at least one file, it starts the next round. `--again` sends the time of its start as `older_than` in each round, so every reading made before is made again. `--dry-run` sends no batch and no bytes, and calls `home_ingest` with `dry_run`.

- After a `TRANSPORT` error in `ingest_status` it asks again, five times in a row at most. The job goes on without it. The error then names the job id.
- An interrupt ends the program and not the job. A line on stderr says so.
- `busy` from `home_ingest` stops the run with the code and the text.
- An upload that stops for `quota` or `no_space` starts no read.

The summary is one JSON object: step 2's upload summary under `upload`, and under `read` the sums of the rounds with the failed files. For a failed file it adds the place below the home folder, which it knows from its own walk. The exit code is 0 only when nothing failed.

**`map forget`** without `--yes` runs the dry run over every page and prints it. With `--yes` it removes. It never prompts.

- [ ] **Step 1: Write the failing tests** in `map::ingest::tests` and `map::forget::tests`:

- `the_loop_is_map_upload_start_and_poll`: the order of the requests.
- `the_next_round_starts_while_files_are_left`, and `a_round_that_reads_nothing_is_the_last`.
- `again_names_one_time_in_every_round`.
- `a_failed_file_is_named_by_its_place_and_ends_with_code_1`.
- `a_lost_poll_is_asked_again_and_the_sixth_failure_names_the_job`.
- `a_full_quota_starts_no_read`.
- `a_dry_run_sends_no_bytes_and_starts_no_job`.
- `forget_without_yes_is_a_dry_run`: no request without `dry_run: true`.
- `forget_follows_the_cursor`, also over a page with no reading.
- `the_requests_match_the_fixtures`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer map::ingest`. Expected: a compile error.
- [ ] **Step 3: Write it.** `docs/frontend-workspace.md` gains "Read and forget".
- [ ] **Step 4: Run, then the gates.** `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`. Expected: clean.
- [ ] **Step 5: Commit.** `git commit -m "Read and forget the chosen files from the front end (g13 step 3)"`

---

## If the owner picks by-path

This is choice `g13s2-copy-names`. Copies then sit in a tree under their home path, and a `move` renames on disk (step 2's plan). Tasks 1, 3, 4, 7, 8, 9 and 10 stay as written.

- **Task 2** loses `View`, `NamedCopy`, `clear_views` and the depth bounds. The read lock stays. `home::apply` and `home::put` then also need it, because a rename or an upload during a read would change the tree under the job. A `home_apply` with a `move` waits, or is refused as `busy`.
- **Task 5** gives the pipelines the files in place, found by `home::paths`. The code base is the root folder's own path. The replacement of the user's folder in the job row stays. The row "A new upload during the read" changes: the job hashes each file before and after it reads it, and a change fails that file.
- **Task 6** opens the file at the path from the map, with the user's `home()` as the attach scope. A crash between the database and the disk gives `missing` until step 2's repair pass runs.

## After the last task

These run on real hosts, only with the owner's word, and wait on s36.

- The extractor's own unit can read a file in a `view-` folder and in a `figure-` folder.
- A check user reads a small generated tree with a PDF, a DOCX, a picture and a repo. A rename follows, then the figure and the search.
- `systemctl stop` during a read, then a start: the tree is gone, and the next read ends well.
- The time of a dry run over the real map. The budget is 40 seconds.

## What later steps build on

- **s50** runs `hades-viewer map ingest` once the choices are made.
- **g10** opens a document by its file key. `place::source_of` gives the place and whether a copy is held.
- **g12, s61** adds saved workspaces to the dry run of `home_forget`. Its place is the `links` of one reading.
- **g12, s62** calls `home_ingest` with `files` after a file drop.
- **Search runs that map a fixture folder** use `hades-viewer map ingest --root <dir>`, because an account client has no ingest by path.

## Notes for the pull request

**For the owner: an account client can no longer ingest by path,** and it opens no picture from a shared folder. The shared folders still serve clients without an account. A `provision` entry still needs `--mcp-db-prefix` and `--mcp-ingest-root` on the endpoint, as today.

**For the owner: code links are fewer than an ingest by path gives,** by the pick `in-process`. The graph has files, symbols, chunks and vectors. It lacks the links that `rust-analyzer`, `gopls` and `libclang` add.

**For the owner: a removed choice leaves the text searchable.** Only `map forget --yes` removes it.

**Lines of `CLAUDE.md` that go stale.** "`Provisioning` covers `db.create_database`, `db.schema_init`, `ingest.start` and `ingest.status`" is also true for `home.apply`, `home.choose`, `home.put`, `home.ingest` and `home.forget`. "The extension decides, in one place" stays true. "Code: ... `semantic` (go: tree-sitter + gopls; C/C++/CUDA: libclang)" does not hold for a file read through the map, which gets the tier `structural` for these. "`hades ingest` is the single front door for ingesting any tree" holds for paths, and `home_ingest` is the door for the home map.

## Not verified

- Nothing here was built or run. Line numbers were read at `0010602`. Step 2's Tasks 3 to 10 were not built when this was written, so their interfaces come from its plan.
- That `rust-analyzer` runs build scripts and macros by default comes from its published settings, as known when this was written. This branch sends it no setting that turns them off (`code/lsp/rust_analyzer.rs:40`). No project was run to show it.
- What the extractor opens beside the file it is given, such as a picture that an HTML file names by an absolute path. It runs as the same Unix user. Each document has a folder of its own, so a relative name finds nothing. A person should check this before a second user gets an account.
- An HTML or Markdown file whose pictures lie beside it is read without them, for the same reason.
- That the extractor reads a hard link in the user's folder under its unit's sandbox. A host check is listed.
- The cost of `links_to` on a database with many edge collections. Each one is one indexed query for 50 readings.
- One gap stays. The child stores a new document and dies before it records it, and the file then leaves the map before the next read. That document has no edge, and `home_forget` does not see it. `db.purge` on the backend host removes it.

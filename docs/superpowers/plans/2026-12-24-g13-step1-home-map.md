# g13 step 1: the home folder map. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A client with its own database can hold a map of its home folder. One row stands for each folder and each file. The front end's `hades-viewer map` writes the map, and any MCP client of that user reads it.

**Architecture:** A schema file adds the map collections to a user database. A new `hades-core::home` module holds the rules and two handlers, `home.list` and `home.apply`. They go through dispatch, the service layer and the MCP endpoint like every other command. In `hades-frontend`, a small MCP client and a new `map` module walk a folder, compare it with the stored map, and send the difference in batches.

**Tech Stack:** Rust 1.98.1, edition 2024. ArangoDB 3.12 through `db::transaction`, `db::query` and `db::crud`. `rmcp` and `schemars` for the tools. In the front end: `ignore` for the walk, `reqwest` over `rustls` (aws-lc-rs) for HTTPS.

**Spec:** `docs/superpowers/specs/2026-12-24-g13-home-map-design.md` on branch `docs/g13-home-map-design` at `d9702af`. Sections 1, 2, 8 and 9, the "Decided" record, and "What later goals ask of the map".

**Not in this plan:** Choices, upload, each user's folder on the backend, and reading the chosen set. The refusal of `ingest_start` by path for account clients (design section 5, build step 2). The match by hash (design section 1, rule 3), which needs a reading and comes with build step 3. A watcher or a timer. The run at viewer start (design section 1, "When it runs"), which waits until g9 puts the viewer on the user's machine. Client certificates, which are g9's first build step. g11's two `hades_nav_` collections and its "mark the summary old" call. g10's `figures` lookup field. g12's collections. Any screen. Any deploy, and the map of the real laptop, which is the owner's check after merge.

## Global Constraints

- Work in the worktree `g13-step1` on branch `feat/g13-step1-home-map`. It is cut from `feat/s34-mcp-accounts` at `5ba05c2`. Every line number below is from that commit. s37 is landing in `service.rs` and will shift some.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- The gates are `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` or `with_temp_accounts` (`crates/hades-core/src/test_support.rs:95`, `:292`) and `scripts/test_isolated_database.py`. The build machine has no test server. Each task says whether its proof is local or CI.
- No test and no task walks a real home folder. A test walks only a tree it made in a temporary folder. Every test passes its own root. No test reads `$HOME`.
- No test and no task touches the database `Conveyance_KG`.
- The map step sends no file content and no hash. It opens no file.
- Authority comes from the transport. A request cannot name its caller, its database or its tier.
- Every text an MCP client reads is in catalog voice (`docs/model-operation-vocabulary.md`, "The Catalog Voice"). It states what is held, how to get it, what it costs and what is refused. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate.
- Logging is `tracing`. A comment says why, and names g13 where the reason is this design.
- The non-test code of `crates/hades-frontend/src/mcp_client.rs` and `src/map/` names no `hades_core` item. It speaks the MCP tool contract as JSON. One test may name `hades_core::ingest_routing::discovery::SKIP_DIRS` to pin a copied list. g9 plans to drop the crate dependency, and this plan does not deepen it.

## Calls of mine

The owner has not ruled on these. Each one is a place where the design left room.

1. **The map relations are in `relation_order`.** The brief for this plan asks that the map load through `graph::load`. The loader scans only that list. This turns over the design draft's call 15, and the design now says so. The price is 8 KiB of feature memory for each map node in a training load. The list only grows once a model is trained on a database.
2. **The front end pins the endpoint's certificate by its bytes.** The endpoint's certificate is marked as a CA, and the standard verifier in `rustls` refuses such a certificate as a server certificate (`rustls-webpki` 0.103.17, `verify_cert.rs:462`). So the client accepts exactly the certificate in its identity folder and checks the handshake signature. It checks no name and no end date. g9's viewer meets the same wall.
3. **`dev` and `ino` travel and rest as strings of digits.** An inode number can pass 2^53, and a page in a browser would lose it as a number.
4. **A time is one fixed text shape,** `2026-12-24T10:11:12.123456789Z`. Text order is then time order, and the mapper can compare a stored time with a fresh one exactly.
5. **A name that is not UTF-8 is not mapped.** It is counted in the run's summary. Sending it changed would make a row no path leads to.
6. **`gone` and closing a folder touch one row. A folder `move` touches every row below.** The mapper sends one `gone` for each vanished row, deepest first. A move is capped at 20,000 rows below, and a CI test proves that number fits one transaction.
7. **The two commands are refused on every connection without its own database,** the daemon's local socket included. Design call 13 says the operations exist only for a client with an account.
8. **The backend makes `ext`, `route` and `path` from the name.** The mapper sends none of them, so they cannot disagree with the name.
9. **Two JSON fixture files are the wire contract between the crates.** The core, the MCP layer and the front end each test against the same two files. No crate depends on another for it.
10. **`home_apply` takes `ops` as plain JSON objects in the tool schema.** The handler parses each one and names its position in a refusal. The tool schema stays small, because every client carries it for a whole session.

## Review Focus

1. **CLAUDE.md critical rule 4.** A graph loads only what `relation_order` names. Pinned by `home_yaml_keeps_the_code_relations_first` (Task 1) and `a_map_written_by_apply_loads_through_graph_load` (Task 3).
2. **What leaves the machine.** A request holds names, sizes, times, device and inode numbers, flags and closed reasons. No content, no hash, no path, no link target. Pinned by `every_request_holds_only_listed_fields`, `an_unreadable_file_is_mapped_without_being_opened` and `the_root_path_never_leaves` (Task 9), and by `the_call_fixture_parses_as_ops`, which refuses a `content` field (Task 2).
3. **Closed and private folders.** Nothing inside a closed folder is listed or sent. A private folder leaves no trace. A broken settings file stops the run before anything is sent. Pinned by `a_hidden_folder_is_one_closed_row_and_nothing_inside_is_read`, `a_private_folder_leaves_no_trace` and `a_bad_settings_file_stops_the_run` (Task 8), and on the backend by `an_add_under_a_closed_folder_is_refused` (Task 3).
4. **Keys.** A key is random hex. It is legal for any name, two paths never share one, and a second run keeps it. Pinned by `a_map_key_is_never_changed_by_the_document_key_rule` (Task 2), `names_of_any_spelling_are_stored_whole` and `a_second_row_at_one_place_is_refused` (Task 3), and `a_second_run_sends_nothing` (Task 9).
5. **A real home folder.** Links and link loops: `a_link_is_one_row_and_is_never_followed`. A folder that cannot be read: `an_unreadable_folder_is_closed_with_its_reason`. A name that is not UTF-8: `a_name_that_is_not_utf8_is_counted_and_not_sent`. Sockets and pipes: `a_special_file_is_counted_and_not_mapped`. A file that vanishes during the walk: `a_file_that_vanished_is_counted_and_skipped`. Another file system: `a_folder_on_another_device_is_closed`. All in Task 8. A folder that moves during the walk: `two_folders_with_one_identity_stop_the_run` (Task 9).
6. **A move must never carry a key to the wrong file.** Hard links: `two_hard_links_are_two_rows_and_never_a_move`. A reused inode: `a_reused_inode_with_another_birth_time_is_gone_and_add`. No birth time: `without_a_birth_time_a_file_needs_size_and_time_and_a_folder_never_moves`. All in Task 9.
7. **All or nothing, and one run at a time.** Pinned by `one_bad_op_refuses_the_whole_batch` and `a_stale_revision_is_refused_whole` (Task 3), and `every_prefix_of_the_ops_leaves_a_valid_map` (Task 9).
8. **A folder move.** Rows below are found by walking edges, never by a text range on `path`, because ArangoDB sorts text by language rules. Pinned by `a_folder_move_keeps_every_key_below_and_rewrites_the_paths`, which has the siblings `a`, `ab` and `a b`, and by `a_folder_move_at_the_row_cap_fits_one_transaction` (Task 3).
9. **Authority.** Tier, own database only, account clients only, and the caller stamped by the service. Pinned by the seven service tests of Task 5 and by the block in `account_wall_over_mcp` (Task 6).
10. **The credential.** The token is read from a file only the user can read. It is in no argument, no log line, no error and no `Debug` output. TLS 1.3 only, hybrid groups only, one pinned certificate. One seam for the client certificate. Pinned by the tests of Task 7.
11. **Catalog voice.** Pinned by `every_agent_facing_text_reads_as_a_catalog_not_directions` and the longer `the_new_refusals_read_as_a_catalog` (Task 6).
12. **Size.** A home folder can hold close to a million files. The walk keeps one small record for each entry, with a parent index and no full path. A batch holds at most 2,000 ops and a page at most 2,000 rows and 1 MiB. Pinned by `a_tree_of_20000_files_maps_in_bounded_batches` (Task 9) and `a_page_never_passes_one_mebibyte` (Task 4). The 50,000-file run is a deploy check.

## File Structure

| File | Task | What it holds |
| --- | --- | --- |
| `config/schemas/home.yaml` (new) | 1 | The code layer of `codebase.yaml` plus the map collections |
| `crates/hades-core/tests/home_map.rs` (new) | 1, 3, 4 | Every ArangoDB test of this plan |
| `scripts/test_isolated_database.py` | 1 | `home_map` joins `DATABASE_CONTRACTS` |
| `crates/hades-core/src/home/mod.rs` (new) | 2 | Names, limits, re-exports |
| `crates/hades-core/src/home/rules.rs` (new) | 2 | Pure rules: key, name, time, path, route, state |
| `crates/hades-core/src/home/model.rs` (new) | 2 | `Op`, `Node`, `ApplyParams`, `ListParams` |
| `crates/hades-core/testdata/home/apply_call.json`, `list_reply.json` (new) | 2 | The wire contract |
| `crates/hades-core/src/home/apply.rs` (new) | 3 | `home::apply` |
| `crates/hades-core/src/home/list.rs` (new) | 4 | `home::list`, `home::revision` |
| `crates/hades-core/src/dispatch.rs`, `service.rs` | 5 | Two commands, their tiers, the gate, the caller stamp |
| `docs/daemon-protocol.md` | 5 | The two commands |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json` | 6 | Two tools |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | 6 | One block in `account_wall_over_mcp` |
| `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md` | 6, 9 | Catalog rows, the runbook, the entry |
| `crates/hades-frontend/Cargo.toml`, `src/mcp_client.rs` (new) | 7 | The front end's MCP client |
| `crates/hades-frontend/src/map/mod.rs`, `settings.rs`, `walk.rs` (new) | 8 | The walk |
| `crates/hades-frontend/src/map/diff.rs`, `wire.rs`, `run.rs` (new), `src/main.rs` | 9 | The comparison, the run, the `map` mode |
| `docs/frontend-workspace.md` | 9 | How to map a home folder |
| `crates/hades-cli/src/commands/user_add.rs` (from s35) | 10 | The default schema of a new user |

---

## The backend half

Tasks 1 to 6 stand alone. They need nothing from the front end.

### Task 1: The schema file `config/schemas/home.yaml`

**Proof:** local for three tests, CI for one.

**Files:**
- Create: `config/schemas/home.yaml`, `crates/hades-core/tests/home_map.rs`
- Modify: `crates/hades-core/src/schema_apply.rs` (its `tests` module), `scripts/test_isolated_database.py:23-24`

**Interfaces:**
- Consumes: `schema_apply::{parse, validate, apply, ApplyOptions}` (`schema_apply.rs:257`, `:314`, `:551`), `RuntimeSchema::load` and `relation_index` (`graph/runtime_schema.rs:179`, `:292`), `db::index::list_indexes`, `with_temp_db(tag, Fixtures::Empty, f)`.
- Produces: the file, and in `tests/home_map.rs`:

```rust
/// A fresh database with `home.yaml` applied.
async fn with_home<F, Fut>(tag: &str, f: F)
where F: FnOnce(ArangoPool) -> Fut + Send + 'static, Fut: Future<Output = ()> + Send + 'static;
```

The file copies lines 34 to 100 of `config/schemas/codebase.yaml` unchanged: `feature_dim`, `model_type`, its eleven collections, four edge definitions and one named graph. It adds:

```yaml
collections:
  - name: home_folders
    type: document
    lookup_fields: [path, parent]
  - name: home_files
    type: document
    lookup_fields: [path, parent, content_hash, state]
  - name: home_choices
    type: document
    lookup_fields: [node]
  - name: home_contains_edges
    type: edge
  - name: home_reading_edges
    type: edge

edge_definitions:
  - name: home_contains_edges
    from_collections: [home_folders]
    to_collections: [home_folders, home_files]
    description: "A folder holds a folder or a file."
  - name: home_reading_edges
    from_collections: [home_files]
    to_collections: [documents, codebase_files]
    description: "A mapped file was read into this document or code file."

named_graphs:
  - name: home_map
    edges: [home_contains_edges, home_reading_edges]
    description: "The home folder, its files, and what was read from them."

relation_order:
  - codebase_defines_edges
  - codebase_calls_edges
  - codebase_imports_edges
  - codebase_implements_edges
  - home_contains_edges
  - home_reading_edges
```

Its header comment says four things. What the file is for. The apply command, `hades --db <database> schema apply config/schemas/home.yaml`, with `--force` once the database holds map rows (`schema_apply.rs:798`). Why the map relations are in `relation_order` (CLAUDE.md critical rule 4). Who writes which collection: the mapper writes folders, files and containing edges, the user writes choices, ingest writes reading edges.

- [ ] **Step 1: Write the failing tests**

In `schema_apply.rs`, with `include_str!("../../../config/schemas/home.yaml")` and the same for `codebase.yaml`:

- `home_yaml_parses_and_validates`: `parse` then `validate` return `Ok`.
- `home_yaml_carries_the_code_layer_unchanged`: every collection of `codebase.yaml` is in `home.yaml` with the same name, type and lookup fields. The same holds for each edge definition and for `codebase_graph`. `feature_dim` and `model_type` are equal.
- `home_yaml_keeps_the_code_relations_first`: `relation_order[..4]` equals the whole `relation_order` of `codebase.yaml`. `relation_order[4..]` equals `["home_contains_edges", "home_reading_edges"]`.

In `tests/home_map.rs`:

- `home_yaml_applies_to_an_empty_database`: after `with_home`, `RuntimeSchema::load` returns `Ok`. `relation_index("home_contains_edges") == Some(4)` and `relation_index("home_reading_edges") == Some(5)`. `list_indexes` shows a persistent index on `path` and on `parent` for `home_folders`, and on `path`, `parent`, `content_hash` and `state` for `home_files`. A second `apply` with `force: false` returns `Ok` with `collections_created == 0`.

- [ ] **Step 2: Run them and see them fail**

Run: `cargo test -p hades-core --lib schema_apply::tests::home_yaml`
Expected: a compile error, because the file is missing.

- [ ] **Step 3: Write the file, the helper, and add `"home_map"` to `DATABASE_CONTRACTS`**

- [ ] **Step 4: Run the local tests**

Run: `cargo test -p hades-core --lib schema_apply::tests::home_yaml`
Expected: 3 passed.
Run: `cargo test -p hades-core --test home_map --no-run`
Expected: it compiles. CI runs it: `python3 scripts/test_isolated_database.py --docker --contract home_map`.

- [ ] **Step 5: Commit**

```bash
git add config/schemas/home.yaml crates/hades-core/tests/home_map.rs crates/hades-core/src/schema_apply.rs scripts/test_isolated_database.py
git commit -m "Add the home map schema file (g13 step 1)"
```

---

### Task 2: The map's rules and its wire types

**Proof:** local.

**Files:**
- Create: `crates/hades-core/src/home/mod.rs`, `home/rules.rs`, `home/model.rs`, `crates/hades-core/testdata/home/apply_call.json`, `crates/hades-core/testdata/home/list_reply.json`
- Modify: `crates/hades-core/src/lib.rs:12` (add `pub mod home;` after `graphable`)

**Interfaces:**
- Consumes: `ingest_routing::route_for` (`ingest_routing.rs:71`), `db::keys::normalize_document_key` (`db/keys.rs:25`), `chrono`.
- Produces:

```rust
// home/mod.rs
pub const FOLDERS: &str = "home_folders";
pub const FILES: &str = "home_files";
pub const CONTAINS: &str = "home_contains_edges";
pub const ROOT_KEY: &str = "root";
pub const MAX_BATCH_OPS: usize = 2_000;
pub const MAX_MOVE_ROWS: usize = 20_000;
pub const MAX_NAME_BYTES: usize = 255;
pub const LIST_DEFAULT_LIMIT: u32 = 1_000;
pub const LIST_MAX_LIMIT: u32 = 2_000;
pub const LIST_PAGE_BYTES: usize = 1024 * 1024;
pub const CLOSED_REASONS: &[&str] =
    &["hidden", "skip_dir", "ignored", "other_filesystem", "unreadable", "settings"];
pub const STATES: &[&str] = &["mapped", "current", "drifted", "gone"];

// home/rules.rs
pub fn valid_key(key: &str) -> bool;                      // 32 characters of 0-9 and a-f
pub fn name_refusal(name: &str) -> Option<&'static str>;  // None when the name is accepted
pub fn valid_number(text: &str) -> bool;                  // 1 to 20 ASCII digits
pub fn valid_time(text: &str) -> bool;                    // 2026-12-24T10:11:12.123456789Z
pub fn now_stamp() -> String;                             // the same shape, in UTC
pub fn child_path(parent_path: &str, name: &str) -> String;
pub fn ext_of(name: &str) -> String;                      // lowercase, no dot, "" when none
pub fn route_of(name: &str, link: bool) -> &'static str;  // "code", "document" or "unrouted"
pub fn state_after_change(state: &str, size_or_time_changed: bool) -> &'static str;
pub fn state_after_back(state: &str) -> &'static str;
pub fn kept_when_gone(state: &str) -> bool;

// home/model.rs
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Node {
    Folder { dev: String, ino: String, btime: Option<String>, closed: Option<String>, repo: bool },
    File { dev: String, ino: String, btime: Option<String>, size: u64, mtime: String, link: bool },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    Add { key: String, parent: String, name: String, node: Node },
    Move { key: String, parent: String, name: String },
    Change { key: String, node: Node },
    Gone { key: String },
    Back { key: String, node: Node },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplyParams {
    pub revision: u64,
    pub ops: Vec<serde_json::Value>,
    /// Set by the service from the transport, never read from a request (g13).
    #[serde(skip)]
    pub caller: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListParams {
    pub folder: Option<String>,     // a folder's key
    pub path: Option<String>,       // a folder's path below the home folder, "" for the home folder
    pub below: Option<bool>,        // with a folder: everything below it, not only what is in it
    pub kind: Option<String>,       // "folder" or "file"
    pub name: Option<String>,       // part of a name, letter case ignored
    pub ext: Option<String>,
    pub state: Option<String>,
    pub date_field: Option<String>, // "first_seen", "mtime" or "gone_at"
    pub from: Option<String>,       // a time or the start of one, included
    pub to: Option<String>,         // a time or the start of one, not included
    pub limit: Option<u32>,
    pub cursor: Option<String>,
}
```

The rules, each a decision:

- `name_refusal` returns `Some("a name is 1 to 255 bytes, is not '.' or '..', and holds no slash and no null byte")` or `None`. Nothing else refuses a name.
- `child_path("", name)` is the name. Otherwise it is the parent path, one slash, and the name.
- `ext_of` and `route_of` call `Path::new(name)`. A link is always `unrouted`.
- `state_after_change`: `current` becomes `drifted` when size or time changed. Every other state stays.
- `state_after_back`: `gone` becomes `drifted`. This step cannot check a hash, so it does not claim `current`.
- `kept_when_gone` is false only for `mapped`.

`apply_call.json` holds the arguments of one `home_apply` call: `revision` and five ops, one of each kind, with a folder node, a file node and a link. `list_reply.json` holds the `data` of one `home_list` reply: a folder row, a closed folder row, a file row and a link row, `revision`, `next` and `limits`.

- [ ] **Step 1: Write the failing tests**

In `home::rules::tests`:

- `a_key_is_32_lowercase_hex`: accepts `0123456789abcdef0123456789abcdef`. Refuses 31 characters, an upper-case letter, `root`, and `a/b`.
- `a_map_key_is_never_changed_by_the_document_key_rule`: for 256 keys built from fixed byte patterns, `normalize_document_key(key) == key`. One of them ends in `1`, one in `f1`.
- `names_are_refused_for_four_reasons_only`: accepts `my notes.md`, `R&D.txt`, `"na\u{ef}ve caf\u{e9}.pdf"`, `...`, `a.b`, `a_b`, `2501.12345v2`, a name with a line break, and a name of 255 bytes. Refuses the empty name, `.`, `..`, `a/b`, `"a\0b"` and a name of 256 bytes.
- `a_path_is_the_parent_path_and_the_name`: `child_path("", "a") == "a"` and `child_path("a", "b c") == "a/b c"`.
- `ext_and_route_come_from_the_name`: `Notes.MD` gives `md` and `document`. `main.rs` gives `rs` and `code`. `LICENSE` gives the empty text and `unrouted`. `x.pdf` as a link gives `unrouted`.
- `a_time_has_one_shape`: accepts `2026-12-24T10:11:12.123456789Z`. Refuses `+00:00` in place of `Z`, six digits after the point, and a date alone. `valid_time(&now_stamp())` holds.
- `the_state_rules`: one assertion for each line of the three state rules above.

In `home::model::tests`:

- `the_call_fixture_parses_as_ops`: every element of the fixture's `ops` parses into `Op`, and the five kinds are all there. A copy of the `add` op with one more field, `"content": "x"`, is refused. So is an op with `"op": "erase"`.
- `apply_params_refuse_a_caller_on_the_wire`: `{"revision":0,"ops":[],"caller":"x"}` does not parse.

- [ ] **Step 2: Run them and see them fail**

Run: `cargo test -p hades-core --lib home::`
Expected: a compile error, because the module is missing.

- [ ] **Step 3: Write the module and the two fixture files**

- [ ] **Step 4: Run them**

Run: `cargo test -p hades-core --lib home::`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/home crates/hades-core/src/lib.rs crates/hades-core/testdata/home
git commit -m "Add the home map rules and wire types (g13 step 1)"
```

---

### Task 3: `home::apply`

**Proof:** CI. Every test here needs ArangoDB.

**Files:**
- Create: `crates/hades-core/src/home/apply.rs`
- Modify: `crates/hades-core/src/home/mod.rs`, `crates/hades-core/tests/home_map.rs`

**Interfaces:**
- Consumes: Task 2. `db::transaction::run` (`db/transaction.rs:25`), `dispatch::HandlerError` (`dispatch.rs:106`), `graph::load` (`graph/loader.rs:79`).
- Produces:

```rust
pub async fn apply(pool: &ArangoPool, params: ApplyParams) -> Result<serde_json::Value, HandlerError>;
```

The reply is `{"revision": 4, "applied": {"add": 2, "move": 0, "change": 1, "gone": 0, "back": 0}, "unchanged": 3}`.

**What is stored.** The test `stored_rows_hold_exactly_these_fields` pins these names. g10, g11 and g12 read them.

| Row | Fields |
| --- | --- |
| The home folder, `home_folders/root` | `_key`, `name` (empty), `path` (empty), `present`, `first_seen`, `revision`, `applied_at`, `applied_by` |
| A folder | `_key`, `parent`, `name`, `path`, `dev`, `ino`, `btime` (when known), `first_seen`, `present`, `gone_at` (when gone), `closed` (when closed), `repo` |
| A file | `_key`, `parent`, `name`, `path`, `dev`, `ino`, `btime` (when known), `first_seen`, `present`, `gone_at` (when gone), `size`, `mtime`, `ext`, `route`, `state`, `link` |
| A containing edge | `_key` (the child's key), `_from` (`home_folders/<parent>`), `_to` |

An absent field is absent, not null. `revision` on the root row is the map revision that g11 reads.

**The order of work.**

1. More than 2,000 ops is refused with `INVALID_PARAMS`: `invalid parameter 'ops': a batch holds at most 2000 ops and this one holds {n}. Nothing was applied`.
2. Each op is parsed into `Op`. A failure is `invalid parameter 'ops': op {i}: {the parse error}. Nothing was applied`.
3. One `db::transaction::run` over `home_folders`, `home_files` and `home_contains_edges` holds everything below.
4. A missing collection is refused with `NOT_FOUND`, as a `HandlerError::Query` whose context is `this database holds no home map collections. The schema file config/schemas/home.yaml creates them, applied on the backend host`.
5. The stored revision is the root row's `revision`, or 0 with no root row. Another `revision` in the request is refused with `CONFLICT`: `the map is at revision {stored} and this batch was made against revision {given}. Nothing was applied`.
6. With no root row, the root row is made.
7. The ops run in order. Each must hold against the map as the earlier ops left it. The first that does not is refused as `invalid parameter 'ops': op {i} ({op}): {reason}. Nothing was applied`, and the transaction is dropped.
8. When any row changed, `revision` goes up by one and `applied_at` and `applied_by` are set. `applied_by` is `params.caller`, or `local`. A batch that changed nothing leaves the revision alone.

**What each op needs and does.**

| Op | It does | Nothing happens when |
| --- | --- | --- |
| `add` | Inserts the row with `first_seen`, `present: true`, and for a file `ext`, `route` and `state: mapped`. Inserts its containing edge. | The key is in the map at the same parent, name and kind |
| `move` | Sets `parent`, `name`, `path` and the edge's `_from`. For a folder, rewrites `path` on every row below, found by walking `home_contains_edges` outward from the folder. | Parent and name are already those |
| `change` | Refreshes `dev`, `ino`, `btime`, and `size`, `mtime`, `link` or `closed`, `repo`. A file's state follows `state_after_change`. | Every value is already that |
| `gone` | Removes a row and its edge when `kept_when_gone` is false, or when it is a folder with no row below. Otherwise sets `present: false`, `gone_at`, and for a file `state: gone`. | The key is not in the map, or the row is already gone |
| `back` | Sets `present: true`, drops `gone_at`, refreshes as `change` does. A file's state follows `state_after_back`. | The row is present |

**The reasons a single op is refused.**

| Ops | When | `{reason}` |
| --- | --- | --- |
| all | The key is not 32 lowercase hex characters | `the key is not 32 lowercase hex characters` |
| `add`, `move` | `name_refusal` gives a text | that text |
| `add`, `change`, `back` | `dev` or `ino` is not 1 to 20 digits | `dev and ino are 1 to 20 digits` |
| `add`, `change`, `back` | A time is not in the fixed shape | `a time has the shape 2026-12-24T10:11:12.123456789Z` |
| `add`, `change`, `back` | `closed` is not in `CLOSED_REASONS` | `closed is one of hidden, skip_dir, ignored, other_filesystem, unreadable, settings` |
| `add` | The key is in the map at another parent, name or kind | `key {key} is already in the map at another place` |
| `add`, `move`, `back` | The parent is not a present folder without `closed` | `parent {parent} is not an open folder in the map` |
| `add`, `move` | Another row, present or gone, holds that parent and name | `'{name}' is already in folder {parent} as {other}` |
| `move`, `change`, `back` | The key is not in the map | `key {key} is not in the map` |
| `move`, `change` | The row is gone | `key {key} is gone from the home folder` |
| `move` | The new parent is the row or below it | `a folder cannot move into itself` |
| `move` | More than 20,000 rows are below | `the folder holds {n} rows below it and one move rewrites at most 20000` |
| `change`, `back` | The node's kind is not the row's | `key {key} is a {kind}` |
| `gone`, `change` | A folder goes or closes while it holds a present row | `folder {key} still holds present rows` |

- [ ] **Step 1: Write the failing tests**

All in `tests/home_map.rs`, each inside `with_home`. A small helper builds ops as JSON.

- `the_first_batch_makes_the_root_and_revision_one`.
- `the_same_batch_twice_changes_nothing_the_second_time`: the second call names revision 1. Its reply has `revision: 1` and `unchanged` equal to the op count. Every row is equal to what it was.
- `a_stale_revision_is_refused_whole`: the error is the `CONFLICT` text above and no row was written.
- `one_bad_op_refuses_the_whole_batch`: three ops, the second with the name `a/b`. The message starts `invalid parameter 'ops': op 1 (add):`. The first op's row is not stored and the revision did not move.
- `names_of_any_spelling_are_stored_whole`: files named `my notes.md`, `R&D.txt`, `"na\u{ef}ve caf\u{e9}.pdf"`, `...`, `a.b`, `a_b`, `2501.12345v2` and `2501.12345` in one folder. Eight rows with eight keys. Each row's `name` and `path` are equal to what was sent, byte for byte. An equality query on `path` finds each one.
- `a_second_row_at_one_place_is_refused` and `a_reused_key_at_another_place_is_refused`.
- `an_add_under_a_closed_folder_is_refused`.
- `a_file_move_keeps_its_key_and_changes_parent_name_path_and_edge`.
- `a_folder_move_keeps_every_key_below_and_rewrites_the_paths`: the tree holds `a/b/c.txt`, `a/d.txt`, `ab/e.txt`, `a b/f.txt` and `"a/\u{e9}t\u{e9}/g.txt"`. Folder `a` moves to `z/a2`. The paths below become `z/a2/b/c.txt`, `z/a2/d.txt` and `"z/a2/\u{e9}t\u{e9}/g.txt"`. `ab/e.txt` and `a b/f.txt` did not change. No key changed.
- `a_folder_cannot_move_into_itself`.
- `a_folder_move_at_the_row_cap_fits_one_transaction`: 20,000 file rows and edges are inserted below one folder with `crud::insert_documents`. One move succeeds and a sampled row has its new path. With one more row the move is refused with the count.
- `gone_removes_a_mapped_file_and_keeps_a_read_one`: one file row is inserted by hand with `state: "current"`. After `gone` on both files, the mapped one and its edge are absent. The read one has `present: false`, a `gone_at`, and `state: "gone"`. After `back` it has `present: true`, `state: "drifted"`, and no `gone_at`.
- `a_folder_with_present_rows_cannot_go_or_close`.
- `a_change_refreshes_metadata_and_drifts_a_read_file`.
- `stored_rows_hold_exactly_these_fields`: the key sets of the root row, an open folder, a closed folder, a file, a link and an edge equal the table above.
- `the_caller_is_recorded_on_the_root_row`: with `caller: Some("laptop")` the root row has `applied_by: "laptop"`.
- `a_map_written_by_apply_loads_through_graph_load`: a map of two folders and three files. `RuntimeSchema::load` then `graph::load` return `Ok`. The id map holds six nodes, the root included. The graph holds five edges, all with relation index 4. `collection_names` holds `home_folders` and `home_files`. No node has an embedding.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-core --test home_map --no-run`
Expected: a compile error, because `home::apply` is missing.

- [ ] **Step 3: Write `home/apply.rs`**

Read what the batch touches, check the ops against a working copy in memory, then write. A batch of 2,000 ops must not make 2,000 round trips for reads. The checks come before the first write, so a refusal leaves the transaction empty.

- [ ] **Step 4: See them compile, and run them in CI**

Run: `cargo test -p hades-core --test home_map --no-run`
Expected: it compiles.
CI: `python3 scripts/test_isolated_database.py --docker --contract home_map`
Expected: every test of Tasks 1 and 3 passes. If `a_folder_move_at_the_row_cap_fits_one_transaction` fails on the transaction size, lower `MAX_MOVE_ROWS` to a number that passes, and change the two texts that name it.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/home crates/hades-core/tests/home_map.rs
git commit -m "Apply a batch of map changes in one transaction (g13 step 1)"
```

---

### Task 4: `home::list` and `home::revision`

**Proof:** local for three tests, CI for seven.

**Files:**
- Create: `crates/hades-core/src/home/list.rs`
- Modify: `crates/hades-core/src/home/mod.rs`, `crates/hades-core/tests/home_map.rs`

**Interfaces:**
- Consumes: Tasks 2 and 3. `db::query::query` with `ExecutionTarget::Reader`.
- Produces:

```rust
pub async fn list(pool: &ArangoPool, params: ListParams) -> Result<serde_json::Value, HandlerError>;
/// The map revision. 0 before the first batch. g11's summary reads this.
pub async fn revision(pool: &ArangoPool) -> Result<u64, HandlerError>;
pub(crate) fn row(kind: &str, stored: serde_json::Value) -> serde_json::Value;
pub(crate) fn take_page(rows: Vec<serde_json::Value>, limit: usize, budget: usize) -> (Vec<serde_json::Value>, bool);
pub(crate) fn parse_cursor(text: &str) -> Option<(&str, &str)>;
```

The reply is `{"revision": 4, "rows": [...], "next": "files:0a1b..." , "limits": {"batch_ops": 2000, "list_limit": 2000}}`. `next` is null on the last page.

The decisions:

- A row is the stored row without `_id` and `_rev`, plus `kind` (`folder` or `file`). The root row is never a row.
- Rows come as folders in key order, then files in key order. The cursor is `folders:<key>` or `files:<key>`, the last key of the page.
- With no `folder` and no `path`, the whole map is paged. With one of them, the rows directly inside that folder. With `below: true`, everything below it, matched by the start of `path`.
- `ext`, `state`, and `date_field: mtime` are about files. With any of them, no folder is returned.
- `name` matches a part of the name, letter case ignored. `from` and `to` compare as text, so `2026-12` is a valid start.
- A page ends at `limit` rows or at 1 MiB of rows, whichever comes first. It always holds one row at least.
- `limit` outside 1 to 2,000 is `HandlerError::InvalidLimit`.
- These are `INVALID_PARAMS`, with the parameter named: `folder` and `path` together (`folder and path name the same thing and one call takes one of them`), a `kind`, `state` or `date_field` outside its list, `from` or `to` without `date_field`, and a cursor that does not parse (`the cursor is not one this operation returned`).
- A `folder` or `path` that names no folder is `HandlerError::NodeNotFound`, with `home_folders/{key}` or `home folder at path '{path}'`.
- A missing collection is the `NOT_FOUND` of Task 3, item 4 of its order of work.

- [ ] **Step 1: Write the failing tests**

Local, in `home::list::tests`:

- `take_page_stops_at_the_byte_budget_and_keeps_one_row_at_least`.
- `a_cursor_round_trips_and_a_bad_one_is_refused`.
- `rows_match_the_reply_fixture`: `row` over the four stored rows of `list_reply.json` gives its four rows.

CI, in `tests/home_map.rs`:

- `list_pages_the_whole_map_without_the_root`: 25 rows read with `limit: 10` come as three pages, each row once, the root never.
- `list_gives_what_a_folder_holds_by_key_and_by_path`.
- `list_below_a_folder_takes_only_its_subtree`: with the siblings `a`, `ab` and `a b`.
- `list_filters_by_name_part_extension_state_kind_and_dates`.
- `a_page_never_passes_one_mebibyte`: 2,000 files with names of 255 bytes, `limit: 2000`. The serialized `rows` are at most 1 MiB and `next` is set.
- `list_on_a_database_without_the_schema_names_the_schema_file`: on `with_temp_db` with no schema, the code is `NOT_FOUND` and the text holds `config/schemas/home.yaml`.
- `revision_is_zero_before_the_first_batch_and_follows_apply`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-core --lib home::list`
Expected: a compile error.

- [ ] **Step 3: Write `home/list.rs`**

- [ ] **Step 4: Run them**

Run: `cargo test -p hades-core --lib home::`
Expected: 12 passed.
CI: `python3 scripts/test_isolated_database.py --docker --contract home_map`

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/home crates/hades-core/tests/home_map.rs
git commit -m "Page the stored home map with filters (g13 step 1)"
```

---

### Task 5: The two commands through dispatch and the service

**Proof:** local.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (the enum near `:1031-1046`, `access_tier` near `:1188`, `dispatch` near `:1269`, the tests near `:8459`)
- Modify: `crates/hades-core/src/service.rs` (`:267-271`, `:478-486`, a new block after `:518`, the tests at `:1047`)
- Modify: `docs/daemon-protocol.md` (a "Commands: home map" section, and the tier table at `:120`)

**Interfaces:**
- Consumes: Tasks 3 and 4.
- Produces:

```rust
// dispatch.rs, in DaemonCommand
#[serde(rename = "home.list")]
HomeList(crate::home::ListParams),
#[serde(rename = "home.apply")]
HomeApply(crate::home::ApplyParams),
```

The tiers: `home.list` is `Agent`. It is a bounded read and the caller writes no query. `home.apply` is `Provisioning`. It writes, and only the mapper of the database's owner sends it.

The dispatch arms follow the reading module: `crate::home::list(pool, p).await.map_err(Into::into)`.

In `service.rs`:

- `apply_transport_authority` also sets `p.caller = policy.caller.clone()` on `HomeApply`.
- `HomeApply` joins the six commands of the own-database gate at `:478`.
- A new block after that gate covers both commands. Each refusal is `ACCESS_DENIED`:

| The connection | Text |
| --- | --- |
| `DatabaseScope::Transport` | `the home map is held only for a client with its own database account, and this connection has none` |
| `DatabaseScope::Own(None)` | `this client holds no database, so it holds no home map` |
| `DatabaseScope::Own(Some(own))` and the pool's database is another | `the home map of this client is in its own database '{own}', and '{name}' is not it` |

- [ ] **Step 1: Write the failing tests**

In `dispatch.rs` tests:

- `home_commands_use_their_wire_names_and_tiers`: `{"command":"home.list","params":{}}` parses to `HomeList` with the `Agent` tier. `{"command":"home.apply","params":{"revision":0,"ops":[]}}` parses to `HomeApply` with the `Provisioning` tier. Each serializes back to its wire name.

In `service.rs`, module `provisioning_target_tests`, with its `refused` and `own` helpers:

- `home_commands_are_refused_without_an_own_database`: both commands under `bident_only()` give the first text.
- `the_local_socket_cannot_reach_a_home_map`: both commands under `ConnectionPolicy::local_admin()` give the first text.
- `home_list_is_refused_to_a_client_that_holds_no_database`: `own(None)` gives the second text.
- `home_list_reads_only_the_own_database`: `own(Some("other"))` gives the third text with `other` and `fixture`.
- `home_apply_lands_only_in_the_own_database`: `own(Some("other"))` gives `provisioning writes land only in this client's own database 'other'; 'fixture' is not it`.
- `home_apply_needs_the_provisioning_tier`: a policy from `agent_only()` with `database_scope` set to `Own(Some("fixture"))` gives `Agent session cannot invoke Provisioning-tier command on this endpoint`.
- `the_service_stamps_the_caller_on_home_apply`: after `apply_transport_authority` with `policy.caller = Some("laptop")`, the command holds `caller: Some("laptop")`. A request that carries `"caller"` in its params is not accepted, and the mock database saw no call.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-core --lib service::provisioning_target_tests::home`
Expected: a compile error, because the variants are missing.

- [ ] **Step 3: Add the variants, the tiers, the arms, the stamp and the gate. Write the protocol section.**

The section in `docs/daemon-protocol.md` gives each command's params, reply, tier, the refusal table of Task 3 and the stored fields.

- [ ] **Step 4: Run them**

Run: `cargo test -p hades-core --lib service::`
Expected: all pass, the seven new ones included.
Run: `cargo test -p hades-core --lib home_commands_use_their_wire_names_and_tiers`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/dispatch.rs crates/hades-core/src/service.rs docs/daemon-protocol.md
git commit -m "Route home.list and home.apply through dispatch and the service (g13 step 1)"
```

---

### Task 6: The MCP tools `home_list` and `home_apply`

**Proof:** local for the protocol tests. CI with logins on for one block.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (argument types near `:1036`, tools inside the `#[tool_router] impl` at `:1394`, the instructions at `:1951-1993`, the counts at `:3223`, `:3243-3276`, `:3602`)
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs` (`:399`, `:439`, `:474`, `:489`, and new tests)
- Modify: `crates/hades-cli/src/commands/testdata/mcp_tools_list.json` (two entries, in name order)
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (one block in `account_wall_over_mcp`, `:812`)
- Modify: `docs/model-operation-vocabulary.md` (the coverage table at `:38-59` and the tier tables), `docs/mcp-deployment.md` (the tool table at `:16`, "Seven tools" at `:624`, a short part under "Client accounts"), `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 5. `HadesMcpServer::run` (`mcp_server.rs:1238`), `db_field_doc!` (`:837`).
- Produces: `HomeListArgs` with `db` and the twelve fields of `ListParams`, and `HomeApplyArgs { db: Option<String>, revision: u64, ops: Vec<serde_json::Value> }`. Both derive `serde::Deserialize` and `schemars::JsonSchema`.

The tool count goes from 26 to 28. Provisioning tools go from seven to eight.

The description of `home_list`:

> The stored map of the home folder of the client that owns this database: one row for each mapped folder and file, with its name, its path below the home folder, size, times, route (code, document or unrouted) and state (mapped, current, drifted, gone). The map holds no file content. Without a folder the whole map is paged. With `folder` (a row key) or `path`, the rows directly inside that folder, or everything below it with `below`. Filters: part of a name, extension, state, kind, and a date range on first_seen, mtime or gone_at. A closed folder is one row with the reason, and nothing inside it is held. Limit defaults to 1000, capped at 2000, and a page also ends at 1 MiB. `next` holds the cursor of the following page. `revision` changes whenever the map changes. Held only for a client with its own database account.

The description of `home_apply`:

> Apply one batch of changes to the stored map of the home folder: add, move, change, gone and back, each naming a row by its key. The front end's mapper sends it after comparing the home folder with the stored map. A batch names the map revision it was made against, and is refused whole with CONFLICT when the map has changed since. A batch is applied whole or not at all, and a refusal names the first op that failed. At most 2000 ops in a batch. A folder move rewrites the path of every row below it, at most 20000 rows. An op holds names, sizes, times, device and inode numbers, and no file content is accepted. Requires provisioning, and writes only into the client's own database.

Each argument's description is one plain statement, for example `ops`: "The changes, in order. Each is an object with `op`, a `key`, and for add, change and back a `node` that holds the row's kind and metadata."

One paragraph joins the server instructions, before "Ownership:":

> Home map: a client with its own database account may hold a map of its home folder, one row for each folder and file. `home_list` pages it, and `db_get`, `db_lookup`, `graph_neighbors` and `graph_traverse` on the graph `home_map` read it too. The map holds names, sizes and times, never file content. `home_apply` writes it and needs provisioning.

The coverage table in `docs/model-operation-vocabulary.md` gains one row: `home_folders`, `home_files` and `home_contains_edges`, read by `home_list`, `db_get`, `db_lookup`, `graph_neighbors` and `graph_traverse`.

`docs/mcp-deployment.md` gains, under "Client accounts", how a user database gets its map collections until `hades user` makes them: an operator runs `hades --db <database> schema apply config/schemas/home.yaml` on the backend host, logged in as that user's own account through `ARANGO_USERNAME` and `ARANGO_PASSWORD`. It also says the entry needs `tier: provision` and an endpoint with provisioning on.

- [ ] **Step 1: Write the failing tests**

In `mcp_protocol_tests.rs`:

- The counts at `:474` and `:489` become 28, and `:399` becomes `> 28`.
- `home_list_reaches_the_dispatcher_with_its_filters`: a call with `path`, `below`, `ext` and `limit` gives one `DaemonCommand::HomeList` with those four values.
- `home_apply_reaches_the_dispatcher_with_the_fixture_ops`: the arguments are `crates/hades-core/testdata/home/apply_call.json`, read with `include_str!`. The dispatcher sees one `DaemonCommand::HomeApply` with the same `revision` and the same five ops, and `caller` is not taken from the arguments.
- `the_new_refusals_read_as_a_catalog` gains the three texts of Task 5, the `NOT_FOUND` and `CONFLICT` texts of Task 3, and every `{reason}` of Task 3's table.

In `mcp_server.rs`: the counts at `:3223` and `:3602` become 28, and the sorted list at `:3243-3276` gains `home_apply` and `home_list`.

In `codebase_lifecycle.rs`, a block in `account_wall_over_mcp` before its last check. It runs only with logins on:

- The test makes `home_folders`, `home_files` and `home_contains_edges` in alpha's database with alpha's own client.
- alpha's `home_list` gives `revision: 0` and no rows.
- alpha's `home_apply` with one folder and one file gives `revision: 1`. alpha's `home_list` then gives those two rows.
- alpha's own ArangoDB client reads the file row in alpha's database. So the write ran as alpha's account.
- beta, a `read` client, is refused `home_apply` with `ACCESS_DENIED`.
- beta's `home_list` with `db` set to alpha's database is refused with `database '{name}' is not held for this client (held: {own})`.
- beta's own `home_list` is refused with `NOT_FOUND`, and the text names `config/schemas/home.yaml`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-cli --bin hades commands::mcp_`
Expected: the count tests fail with 26 against 28, and the two new tests fail with an unknown tool.

- [ ] **Step 3: Add the two tools, the texts, the fixture entries and the documents**

The fixture test prints both lists when they differ. Copy the two new entries from its output, in name order.

- [ ] **Step 4: Run them**

Run: `cargo test -p hades-cli --bin hades commands::mcp_`
Expected: all pass.
Run: `cargo test -p hades-cli --test codebase_lifecycle --no-run`
Expected: it compiles. CI runs the block: `python3 scripts/test_isolated_database.py --docker --accounts`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands crates/hades-cli/tests/codebase_lifecycle.rs docs/model-operation-vocabulary.md docs/mcp-deployment.md CHANGELOG.md
git commit -m "Add the home_list and home_apply MCP tools (g13 step 1)"
```

---

## The front end half

Tasks 7 to 9 need Tasks 2 and 6 only for the two fixture files and the tool names.

### Task 7: The front end's MCP client

**Proof:** local. The tests talk to a TLS listener that the test itself opens on loopback.

**Files:**
- Create: `crates/hades-frontend/src/mcp_client.rs`
- Modify: `crates/hades-frontend/Cargo.toml`, `crates/hades-frontend/src/main.rs:11-17` (one `mod` line)

**Interfaces:**
- Consumes: the wire the test client speaks at `crates/hades-cli/tests/codebase_lifecycle.rs:386-477`, and the three key exchange groups of `mcp_tls.rs:49-57`.
- Produces:

```rust
/// What the front end holds to reach its endpoint. One folder, as the g9 design lays it out.
pub struct Identity {
    token: Token,                                        // no Debug, no Display
    endpoint_cert: rustls_pki_types::CertificateDer<'static>,
    client: Option<ClientIdentity>,
}
/// The client's own certificate and key. g9's first build step fills this in.
pub struct ClientIdentity {
    pub chain: Vec<rustls_pki_types::CertificateDer<'static>>,
    pub key: rustls_pki_types::PrivateKeyDer<'static>,
}
pub fn load_identity(dir: &Path) -> anyhow::Result<Identity>;
/// THE SEAM for client certificates (g9 step 1). Always `Ok(None)` in this plan.
fn client_identity(dir: &Path) -> anyhow::Result<Option<ClientIdentity>>;
fn tls_config(identity: &Identity) -> anyhow::Result<rustls::ClientConfig>;

pub struct ToolError { pub code: String, pub message: String }
pub struct McpClient { /* private */ }
impl McpClient {
    /// Opens the session and calls `orient` once to learn the caller's database.
    pub async fn connect(endpoint: &str, identity: Identity) -> anyhow::Result<Self>;
    pub fn database(&self) -> &str;
    /// One tool call. Adds `db`. Returns the envelope's `data`.
    pub async fn call(&self, tool: &'static str, arguments: serde_json::Value) -> Result<serde_json::Value, ToolError>;
}
pub const MAX_REPLY_BYTES: usize = 4 * 1024 * 1024;
pub const CALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(70);
```

This is the one MCP client of the front end. g9's second build step extends it for the viewer. It holds nothing about the map.

The identity folder:

| File | Read in this plan | What it is |
| --- | --- | --- |
| `client.token` | yes | The bearer token. One trailing line break is dropped. |
| `endpoint.crt` | yes | The endpoint's own certificate, in PEM. The first certificate in it is the pin. |
| `client.crt`, `client.key` | no | The seam. `client_identity` does not open them. |

The decisions:

- `load_identity` refuses a `client.token` that is missing, is not a regular file, is empty, or has any permission for group or others. The last text is `{file} is readable by other users (mode {mode}), and the mode it needs is 0600`. No text holds the token.
- The token type has no `Debug` and no `Display` that shows it. `Identity` prints as `Identity { .. }`.
- The endpoint must start with `https://`. Another scheme is refused before any connection.
- `tls_config`: TLS 1.3 only. The provider is aws-lc-rs with exactly `X25519MLKEM768`, `SECP256R1MLKEM768` and `SECP384R1MLKEM1024`. ALPN is `http/1.1`.
- The server check is a pin. A `ServerCertVerifier` accepts the handshake only when the server's certificate is equal, byte for byte, to the one in `endpoint.crt`. `verify_tls13_signature` calls `rustls::crypto::verify_tls13_signature` with the provider's algorithms. `verify_tls12_signature` always fails. Call 2 says why the standard verifier cannot be used.
- The seam: `tls_config` matches on `identity.client`. `None` ends the builder with `with_no_client_auth()`. `Some` ends it with `with_client_auth_cert`. That match is the only place g9 touches for the certificate.
- The session is the one the test client at `codebase_lifecycle.rs:386-418` opens: `initialize`, then `notifications/initialized`, then `tools/call`. Each request carries the bearer token, `accept: application/json, text/event-stream` and `mcp-protocol-version`. A reply is JSON or an event stream, and is read up to `MAX_REPLY_BYTES`.
- `connect` calls `orient` and keeps `data.database`. `call` adds that name as `db` to every call.
- A tool result with `isError`, or an envelope with `success: false`, becomes a `ToolError` with the envelope's `error_code` and `error`. An HTTP or TLS failure becomes a `ToolError` with the code `TRANSPORT`.

New dependencies in `crates/hades-frontend/Cargo.toml`: `reqwest = { workspace = true, features = ["rustls-tls-manual-roots-no-provider"] }`, `rustls`, `rustls-pki-types`. For tests: `rcgen`, `tokio-rustls`, `hyper = { workspace = true, features = ["server"] }`, `hyper-util`, `http-body-util`.

- [ ] **Step 1: Write the failing tests**

In `mcp_client::tests`. A helper starts a loopback TLS listener with a certificate from `rcgen` that is marked as a CA, and answers the MCP calls from a small table.

- `a_token_file_others_can_read_is_refused`: mode 0640 and mode 0604 are both refused with the text above. Mode 0600 loads.
- `a_token_file_that_is_a_link_or_empty_is_refused`.
- `the_token_is_in_no_debug_output_and_no_error`: the `Debug` text of `Identity`, and the text of every error these tests produce, do not hold the token.
- `the_seam_reads_no_client_certificate_yet`: with `client.crt` and `client.key` present in the folder, `client_identity` returns `Ok(None)`.
- `a_plain_http_endpoint_is_refused_before_any_connection`.
- `the_pinned_certificate_is_accepted_though_it_is_marked_as_a_ca`: `connect` succeeds.
- `another_certificate_for_the_same_address_is_refused`.
- `a_server_without_the_hybrid_groups_is_refused`: the listener offers only `X25519`.
- `connect_learns_the_database_and_every_call_names_it`: the listener's `orient` names `laptop_kb`. A later `call("home_list", json!({}))` arrives with `db: "laptop_kb"` and the bearer token.
- `a_reply_as_an_event_stream_is_read`.
- `a_reply_over_the_limit_is_refused`.
- `a_refusal_keeps_its_code_and_text`: an envelope with `error_code: "CONFLICT"` gives a `ToolError` with that code and its text.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-frontend --bin hades-viewer mcp_client::`
Expected: a compile error.

- [ ] **Step 3: Write `mcp_client.rs` and add the dependencies**

- [ ] **Step 4: Run them**

Run: `cargo test -p hades-frontend --bin hades-viewer mcp_client::`
Expected: 12 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend/Cargo.toml crates/hades-frontend/src/mcp_client.rs crates/hades-frontend/src/main.rs Cargo.lock
git commit -m "Add the front end's MCP client with one seam for client certificates (g13 step 1)"
```

---

### Task 8: The walk

**Proof:** local. Every test walks a tree it made in a temporary folder.

**Files:**
- Create: `crates/hades-frontend/src/map/mod.rs`, `map/settings.rs`, `map/walk.rs`
- Modify: `crates/hades-frontend/Cargo.toml` (`ignore`, `chrono`, `serde_yaml`), `crates/hades-frontend/src/main.rs` (one `mod` line)

**Interfaces:**
- Consumes: the `ignore` crate, set up as `discover_by_route` sets it (`ingest_routing/discovery.rs:123-134`).
- Produces:

```rust
// map/mod.rs
/// The folder the map stands for. g10's viewer calls this to find a file on disk.
pub fn home_root(flag: Option<&Path>, home_env: Option<&OsStr>) -> anyhow::Result<PathBuf>;
pub const SKIP_DIRS: &[&str] = &["__pycache__", "node_modules", "target", "venv", "dist", "build"];

// map/settings.rs
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings { pub open: Vec<String>, pub closed: Vec<String>, pub private: Vec<String> }
pub fn load_settings(path: Option<&Path>) -> anyhow::Result<Settings>;

// map/walk.rs
pub enum Kind {
    Folder { closed: Option<&'static str>, repo: bool },
    File { size: u64, mtime: String, link: bool },
}
pub struct Entry {
    pub parent: Option<usize>,   // an index into Walk::entries. None for the root.
    pub name: String,
    pub dev: u64,
    pub ino: u64,
    pub btime: Option<String>,
    pub kind: Kind,
}
#[derive(Default)]
pub struct Skipped { pub not_utf8: u64, pub special: u64, pub vanished: u64, pub name_too_long: u64 }
pub struct Walk { pub entries: Vec<Entry>, pub skipped: Skipped }  // entries[0] is the root
pub fn walk(root: &Path, settings: &Settings) -> anyhow::Result<Walk>;
pub(crate) enum Verdict { Open, Closed(&'static str), Private }
pub(crate) fn verdict(name: &str, rel: &str, dev: u64, root_dev: u64, settings: &Settings) -> Verdict;
pub(crate) fn stamp(time: std::time::SystemTime) -> String;
```

The decisions:

- The walk uses `ignore::WalkBuilder` with `follow_links(false)`, the `.hadesignore` file name, and `hidden(false)`. The mapper applies the hidden rule itself in `filter_entry`, so the settings can open one hidden folder.
- `verdict` decides each folder, in this order: `private` in the settings, `closed` in the settings (`settings`), a name in `SKIP_DIRS` (`skip_dir`), another device than the root's (`other_filesystem`), a hidden name not listed under `open` (`hidden`). A hidden file is not recorded.
- A closed folder is one entry with its reason. The walk does not go inside. A private folder gives no entry.
- An ignore file's match never reaches `filter_entry` (`ignore` 0.4.25, `walk.rs:1070`). So after the walk, each open folder is listed once more. A sub-folder that is on disk and is neither an entry nor private becomes a closed entry with the reason `ignored`. A `.git` entry found there sets `repo`.
- A folder the walker cannot read becomes closed with the reason `unreadable`.
- A link is a file entry with `link: true`. Its size and time come from the link itself. Its target is never read.
- A name that is not UTF-8 gives no entry. `not_utf8` goes up, and a folder of that kind is not entered.
- A socket, a pipe or a device gives no entry. `special` goes up.
- An entry that is gone when its metadata is read gives no entry. `vanished` goes up.
- A name over 255 bytes gives no entry. `name_too_long` goes up.
- `stamp` gives the fixed time shape of call 4. A year outside 0001 to 9999 is moved to the nearest of the two.
- An entry holds its name and its parent's index. No entry holds a full path.
- The settings file is YAML. Each list holds paths below the root, with `/` between parts. A path that starts with `/` or holds `..` is an error. `private` wins over `closed`, and `closed` wins over `open`. A folder above an opened hidden folder is an open entry that holds only the way down to it.
- `load_settings(None)` gives the empty settings. A file that is named and missing, cannot be read, or does not parse is an error. The run stops before anything is sent, because the file decides what leaves the machine.
- `home_root` takes the flag, or else the value of `HOME` that the caller passes in. It refuses a path that is not a folder.

- [ ] **Step 1: Write the failing tests**

In `map::walk::tests` and `map::settings::tests`:

- `a_small_tree_gives_one_entry_for_each_folder_and_file`, with the right parents, sizes and times.
- `names_with_a_space_an_ampersand_and_letters_outside_ascii_are_whole`: `my notes.md`, `R&D.txt` and `"na\u{ef}ve caf\u{e9}.pdf"`.
- `a_hidden_folder_is_one_closed_row_and_nothing_inside_is_read`: `.secret/key.txt` gives one entry, `.secret`, closed as `hidden`. No entry is named `key.txt`.
- `a_hidden_file_is_not_recorded`.
- `a_skip_dir_is_closed_with_its_reason`: `node_modules`.
- `an_ignored_folder_is_closed_and_an_ignored_file_is_not_recorded`: through `.hadesignore`, and through `.gitignore` in a folder that holds `.git`.
- `a_folder_with_a_git_entry_is_a_repo`.
- `a_folder_on_another_device_is_closed`: `verdict` with a device unlike the root's.
- `an_unreadable_folder_is_closed_with_its_reason`: a folder of mode 000. The test returns early when it runs as root.
- `a_link_is_one_row_and_is_never_followed`: a link to a file, a link to a folder, and a link to its own parent. Three link entries, and nothing below the second or the third.
- `a_name_that_is_not_utf8_is_counted_and_not_sent`: a file and a folder named with the byte `0xff`.
- `a_special_file_is_counted_and_not_mapped`: a Unix socket.
- `a_file_that_vanished_is_counted_and_skipped`: the function that reads one entry is called on a path that does not exist.
- `a_private_folder_leaves_no_trace`: no entry holds its name, and `skipped` did not change.
- `a_folder_closed_in_the_settings_is_one_closed_row`.
- `an_opened_hidden_folder_is_mapped_and_its_hidden_parent_shows_only_the_way`: `open: [".config/app"]`. The entries hold `.config`, `app` and what is in `app`. They do not hold `.config/other`.
- `a_bad_settings_file_stops_the_run`: an unknown key, a path with `..`, and a named file that is missing each give an error.
- `the_skip_list_is_the_ingest_walkers`: `SKIP_DIRS` equals `hades_core::ingest_routing::discovery::SKIP_DIRS`.
- `a_time_far_outside_the_calendar_is_moved_to_its_edge`.
- `home_root_takes_the_flag_or_the_passed_home_and_refuses_a_file`: no test reads the real `HOME`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-frontend --bin hades-viewer map::`
Expected: a compile error.

- [ ] **Step 3: Write the three files**

- [ ] **Step 4: Run them**

Run: `cargo test -p hades-frontend --bin hades-viewer map::`
Expected: 20 passed.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend/Cargo.toml crates/hades-frontend/src/map crates/hades-frontend/src/main.rs Cargo.lock
git commit -m "Walk a folder into map entries, with closed and private folders (g13 step 1)"
```

---

### Task 9: The comparison, the run, and `hades-viewer map`

**Proof:** local. The tests use a backend held in memory.

**Files:**
- Create: `crates/hades-frontend/src/map/diff.rs`, `map/wire.rs`, `map/run.rs`
- Modify: `crates/hades-frontend/src/main.rs` (`Command` at `:35-40`, the match at `:122-148`), `crates/hades-frontend/Cargo.toml` (`rand`)
- Modify: `docs/frontend-workspace.md` (a new section, "Map the home folder"), `CHANGELOG.md`

**Interfaces:**
- Consumes: Tasks 7 and 8, and the two fixture files of Task 2, read with `include_str!("../../../hades-core/testdata/home/...")`.
- Produces:

```rust
// map/wire.rs
pub struct StoredRow { /* the fields of a home_list row the comparison reads */ }
pub struct Stored { pub revision: u64, pub rows: Vec<StoredRow>, pub batch_ops: usize }
pub fn read_page(data: &serde_json::Value) -> anyhow::Result<(u64, Vec<StoredRow>, Option<String>, usize)>;
pub fn add_op(key: &str, parent: &str, entry: &Entry) -> serde_json::Value;
pub fn move_op(key: &str, parent: &str, name: &str) -> serde_json::Value;
pub fn change_op(key: &str, entry: &Entry) -> serde_json::Value;
pub fn gone_op(key: &str) -> serde_json::Value;
pub fn back_op(key: &str, entry: &Entry) -> serde_json::Value;

// map/diff.rs
pub struct Plan { pub ops: Vec<serde_json::Value>, pub present_after: u64 }
pub struct WalkChanged;
pub fn diff(walk: &Walk, stored: &Stored, new_key: &mut dyn FnMut() -> String) -> Result<Plan, WalkChanged>;

// map/run.rs
pub(crate) trait MapBackend {
    async fn list(&self, cursor: Option<String>) -> Result<serde_json::Value, ToolError>;
    async fn apply(&self, revision: u64, ops: &[serde_json::Value]) -> Result<serde_json::Value, ToolError>;
}
impl MapBackend for McpClient { /* home_list with limit 2000, home_apply */ }
pub struct Summary { /* serializes to the JSON below */ }
pub async fn run<B: MapBackend>(backend: &B, walk: Walk, dry_run: bool) -> anyhow::Result<Summary>;
pub fn new_key() -> String;   // 16 random bytes as 32 lowercase hex characters
```

The mode:

```
hades-viewer map --mcp-endpoint <https URL> --identity-dir <DIR> [--root <DIR>] [--settings <FILE>] [--dry-run]
```

`--mcp-endpoint` and `--identity-dir` also read `HADES_MCP_ENDPOINT` and `HADES_IDENTITY_DIR`. No flag and no variable takes a token. `--root` defaults to the home folder. `--settings` defaults to `~/.config/hades/map.yaml`, and that default may be absent.

**The comparison**, design section 1:

1. A walked entry and a stored row with the same path and kind are the same node. A present row with other metadata is a `change`. A gone row is a `back`.
2. A stored row whose path now holds the other kind is `gone`, with every stored row below it. The walked entry is an `add`.
3. A walked entry with no stored path, and one present stored row whose path is not on disk, are a `move` when they have the same kind, device, inode and birth time, and no third entry or row shares those three values. With no birth time, a file must also have the same size and time, and a folder is never matched. A row below a kind change of rule 2 is never matched.
4. A folder is matched before anything inside it. What is below a moved folder is then compared at its new place.
5. Every walked entry left is an `add` with a new key. Every present stored row left is a `gone`.
6. Two walked folders with the same device and inode mean the tree changed during the walk. `diff` returns `WalkChanged` and nothing is sent.

**The order of the ops.** First the `gone` ops of rule 2, deepest first. Then one op for each walked entry that needs one, parents before children. Then every other `gone`, deepest first. Every prefix of this list leaves a valid map, so a run that is cut short is finished by the next run.

**The run.**

1. Page the whole map with `home_list`. Every page must name the same revision. If one does not, start the read again.
2. `diff`.
3. With `dry_run`, stop here.
4. Send the ops in batches of the size the backend named in `limits.batch_ops`. Each batch names the revision the batch before it returned.
5. On `CONFLICT`, go back to 1 with the same walk. After the third `CONFLICT`, stop with an error.
6. Any other refusal stops the run with its code and text.

The summary goes to stdout as one JSON object. Logs go to stderr.

```json
{"walked": {"folders": 0, "files": 0, "links": 0, "closed": 0},
 "skipped": {"not_utf8": 0, "special": 0, "vanished": 0, "name_too_long": 0},
 "stored": 0,
 "sent": {"add": 0, "move": 0, "change": 0, "gone": 0, "back": 0, "batches": 0, "bytes": 0},
 "content_bytes_sent": 0, "revision": 0, "dry_run": false}
```

`walked.folders` counts every folder entry but the root, closed ones included. `walked.files` counts every file entry, links included. `stored` is the count of present rows after the run, and it equals those two added. `content_bytes_sent` is always 0 in this step. The exit code is 0 only when the run finished.

- [ ] **Step 1: Write the failing tests**

In `map::wire::tests`:

- `the_ops_match_the_call_fixture`: the five builders, given the keys and values of `apply_call.json`, give its five ops exactly.
- `the_reply_fixture_is_read`: `read_page` over `list_reply.json` gives its revision, four rows and cursor.

In `map::diff::tests`, with walks and stored maps built by hand:

- `an_empty_map_gets_one_add_for_each_entry_parents_first`.
- `a_second_run_sends_nothing`: the stored map is what the first plan made.
- `an_edited_file_is_a_change` and `a_deleted_file_is_gone`.
- `a_renamed_file_is_a_move_and_keeps_its_key`.
- `a_moved_folder_is_one_move_and_nothing_below_it_is_sent`.
- `a_file_moved_out_of_a_deleted_folder_keeps_its_key`: its `move` comes before the folder's `gone`.
- `a_file_moved_into_a_new_folder_follows_that_folders_add`.
- `a_file_replaced_by_a_folder_of_the_same_name_is_gone_then_add`.
- `a_gone_row_whose_path_returns_is_back`.
- `two_hard_links_are_two_rows_and_never_a_move`: two entries share a device and inode. One stored row with those values vanished. No `move` is made.
- `a_reused_inode_with_another_birth_time_is_gone_and_add`.
- `without_a_birth_time_a_file_needs_size_and_time_and_a_folder_never_moves`.
- `two_folders_with_one_identity_stop_the_run`.
- `every_prefix_of_the_ops_leaves_a_valid_map`: the ops of five mixed cases are applied one at a time to a model of Task 3's rules, and none is refused.

In `map::run::tests`, with a `MapBackend` held in memory that keeps every request body:

- `a_run_pages_the_map_and_chains_the_revisions`.
- `a_conflict_starts_the_read_again_and_a_third_one_stops`.
- `a_dry_run_sends_no_apply`.
- `every_request_holds_only_listed_fields`: a tree with files, a link, a closed folder and a repo is mapped. In every `apply` body, an op holds only `op`, `key`, `parent`, `name` and `node`. A node holds only `kind`, `dev`, `ino`, `btime`, `size`, `mtime`, `link`, `closed` and `repo`. No body holds the text of any file in the tree.
- `an_unreadable_file_is_mapped_without_being_opened`: a file of mode 000 gets its `add` with the right size.
- `the_root_path_never_leaves`: the temporary root has a marker in its name, and no request body holds it.
- `a_tree_of_20000_files_maps_in_bounded_batches`: 20,000 empty files in 100 folders. No batch holds more than 2,000 ops, and the summary's `stored` equals the walked count.
- `the_summary_counts_what_was_walked_and_sent`.
- `a_new_key_is_32_lowercase_hex_and_two_are_never_equal`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-frontend --bin hades-viewer map::`
Expected: a compile error.

- [ ] **Step 3: Write the three files, the `Map` variant and the documents**

The section in `docs/frontend-workspace.md` gives the command, the identity folder, the settings file, the table "What leaves the machine" from design section 8, and one example line for a timer. `CHANGELOG.md` gains the `map` mode under "Added".

- [ ] **Step 4: Run them, then the gates**

Run: `cargo test -p hades-frontend --bin hades-viewer`
Expected: all pass.
Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins`
Expected: clean, and every local test of this plan passes.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend docs/frontend-workspace.md CHANGELOG.md Cargo.lock
git commit -m "Add hades-viewer map: compare a folder with the stored map and send the difference (g13 step 1)"
```

---

### Task 10: A new user's database gets the map collections (depends on s35)

This task waits until s35 is on the branch. It is written against the s35 plan, `docs/superpowers/plans/2026-12-24-s35-hades-user-command.md` on `feat/s35-user-admin`, Task 4. Until then an operator applies the file by hand, as Task 6 wrote into `docs/mcp-deployment.md`.

**Proof:** local for one test. CI with logins on for s35's own `user add` tests.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_add.rs` (from s35), the `user add` part of `deploy/systemd/README.md` (from s35 Task 8), `CHANGELOG.md`

**Interfaces:**
- Consumes: `user_add::DEFAULT_SCHEMA`, `AddRequest::new(name, database, tier, schema, token_file, service_account)`, and `UserBackend::apply_schema(&self, database, schema)`, which seeds an empty schema when there is none and then calls `schema_apply::apply` with `force: true`.
- Produces: no new item.

What changes follows s35's open choice `s35-default-schema`:

| The owner's pick there | The change here |
| --- | --- |
| `built-in` | `DEFAULT_SCHEMA` reads `config/schemas/home.yaml` in place of `codebase.yaml` |
| `flag-required` | Nothing in code. The runbook's `user add` line names `--schema config/schemas/home.yaml` |
| `repo-path` | The default value of `--schema` becomes `config/schemas/home.yaml` |

`apply_schema` runs with `force: true`, so `hades user add` on a user that already has a database adds the map collections and touches no row.

- [ ] **Step 1: Write the failing test**

Under `built-in`, in `user_add` tests: `the_default_schema_holds_the_home_map`. `schema_apply::parse(DEFAULT_SCHEMA)` gives a file with the collection `home_folders` and a `relation_order` of six. Under the other two picks, the test parses the file the runbook names.

- [ ] **Step 2: See it fail**

Run: `cargo test -p hades-cli --bin hades commands::user_add`
Expected: it fails, because the default still names `codebase.yaml`.

- [ ] **Step 3: Make the change in the table, and change the runbook line**

Where s35's account tests count the collections of a new user database, add the five map collections.

- [ ] **Step 4: Run it**

Run: `cargo test -p hades-cli --bin hades commands::user_add`
Expected: it passes. CI: `python3 scripts/test_isolated_database.py --docker --accounts`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli/src/commands/user_add.rs deploy/systemd/README.md CHANGELOG.md
git commit -m "Give a new user's database the home map collections (g13 step 1)"
```

---

## After the last task

These are checks on real hosts. None runs without the owner's word.

- On the backend host, with a check user that is dropped afterwards: `hades-viewer map --root <a generated tree of 50,000 files>`. The run prints its time and its bytes. A second run sends nothing. Then the tree's top folder is renamed, and the next run sends one `move`.
- On the laptop, after s36: `hades-viewer map`. `walked` and `stored` match, and `content_bytes_sent` is 0. From Claude Code, `home_list` with a path answers what a folder holds, and finds a file by name, type and date. This is the owner's check.
- Lines in `CLAUDE.md` that this work makes stale. Only the owner edits that file.
  - The provisioning paragraph lists four commands. `home.apply` is one more.
  - Critical rule 4 names `config/schemas/codebase.yaml` as the file to apply. For a user database it is `config/schemas/home.yaml`.
  - The `hades-frontend` paragraph says the crate shells out to `hades` and depends on no HADES crate. The `map` mode speaks MCP and shells out to nothing. The crate still depends on `hades-core` for the reading desk, until g9.
- For g9: its viewer will meet call 2. The endpoint's certificate is marked as a CA, and the standard `rustls` verifier refuses it.
- For g11: `home::revision` and the root row's `revision` are the map revision. Every map write goes through `home::apply`, which is the one place for the "mark the summary old" call.

## Not verified

- Nothing in this plan was built or run. Every name, signature and line number was read in the worktree at `5ba05c2`.
- That 20,000 rewritten rows fit the 32 MiB transaction size of `db::transaction::run`. The CI test `a_folder_move_at_the_row_cap_fits_one_transaction` settles it, and Task 3 says what to do if it fails.
- That a batch of 2,000 ops finishes inside the 60-second request limit on the backend host. The 50,000-file check measures it.
- The cost of `home_list` over a map of a million rows. A filter that matches few rows reads many to fill a page.
- That `serde` refuses unknown fields inside the tagged enums `Op` and `Node` as written. `the_call_fixture_parses_as_ops` proves it or shows it.
- The names `--mcp-endpoint`, `--identity-dir` and `endpoint.crt`. The g9 design says the viewer is started with the endpoint's address and the person's folder. It names no flag, and it names no file for the endpoint's certificate under the owner's pick of pinned certificates. g9's plan may rename them. They are in one module.
- That the endpoint's certificate is marked as a CA on every install. I read it on one client's copy. The pin of call 2 works for both kinds.
- Whether the read-write proxy passes the collection, index and graph calls that `schema apply` makes when the login is a user's own account. An operator can use ArangoDB's own socket.
- The memory of a walk of a million entries, and of the stored map read back for the comparison. Both are held in memory in one run.
- s35 is not on this branch. Task 10 is written against its plan, not its code.
- Inode and birth time behavior on network homes and on file systems other than the laptop's.

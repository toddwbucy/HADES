# g10 step 2: palettes as data, and the workspace panel. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A palette, the named list of highlight kinds, is a row in a user's database. Each workspace names one. Three new tools read and change it. One panel in the front end lists a workspace's documents, items and pins.

**Architecture:** A YAML file is checked and becomes one row of `hades_schema`. A new module, `hades-core::palette`, holds the check and the rows. The workspace store of g8 gains one field and three operations. The viewer gains fixed routes over the workspace tools. One script, `panel.js`, draws the panel on the document page and on the graph page. The code knows seven colors and four effects. It knows no palette, no kind and no label.

**Tech Stack:** Rust 1.98.1, edition 2024, `serde_yaml`, clap 4, ArangoDB 3.12 stream transactions, `rmcp` and `schemars`. In the front end: axum 0.8, plain JavaScript, `node:test`. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-g10-document-view-design.md` on branch `docs/g10-document-view-design` at `8aa1c99`. Section 5.5, the s52 parts of 5.1, 5.9 and 5.10, the tools table, the s52 checks of section 8, and item 2 of section 9. Approved 2026-12-24. "Design :N" below is a line of that file.

**Not in this plan:** Highlights, the label check in `workspace_add` and `workspace_change`, gray marks, and the counts of highlights on a document's row (s53). The Proposals filter, the hook's packet lines, the named `ro` grant on `hades_schema`, and the deploy that gives existing databases their palettes (s54). `collect(ids)` and "Show on the map" (g11, s58). The Save control and the Placements filter (g12, s62).

## Before the first task

| Tasks | What they need | State when this was written |
|---|---|---|
| 1, 2 | Nothing that is not on `main` | Ready |
| 3 | s35, its `add` command | Built on the s35 branch, not merged |
| 4 | s39 Tasks 1 to 4 | Built on the g8 step 1 branch, not merged |
| 5 | s39 Tasks 5 and 6 | Planned |
| 6 | s39 Task 7 | Planned |
| 7 | s44 Tasks 5 to 8, s51 Task 6 | Planned |
| 8 | Task 7 for its reply shapes, s44 Task 9 for `api` | Planned |
| 9 | s51 Tasks 7 to 9, s44 Task 9 | Planned |
| 10 | All of the above, s44 Task 10, s51 Task 10 | Waits |

The controller merges each finished step in before the task that needs it. s45 is not needed. Where it may have landed first, the task says what to reuse.

## Assumes from the step before

The controller checks each row against the finished branch before the task that uses it.

**s35, `hades user add`** (code at `5bf24ff`)

| Row | What | Used in |
|---|---|---|
| A1 | `user_add.rs:28` embeds the schema with `include_str!`. The arm `AddStep::Schema` (`:445`) calls `arango.apply_schema(database, schema)` and then marks the step done | 3 |
| A2 | The trait `UserBackend` (`user_arango.rs:66`), `RootArango`, the fake with `Database.schema_applied`, `Counted`, `METHODS` and the contract `walk` | 3 |
| A3 | A setup that stopped in the `Schema` step runs that step again as a whole. The record format is checked on read | 3 |

**s39, the workspace store** (code at `b2f267c`, plan `2026-12-24-g8-step1-workspace-store.md`)

| Row | What | Used in |
|---|---|---|
| B1 | `ReadOp`, `WriteOp::Create { name, purpose }`, `DecideOp::Delete`, their `check` and `name`, in `workspace/model.rs` | 4 |
| B2 | `struct Workspace` with `view()` and `receipt()`, `write`, `decide`, `read`, `Tx::create`, `Tx::writable`, `Tx::finish`, in `workspace/store.rs` | 4 |
| B3 | `Call::new` hashes the request as serialized. A field that is left out when absent does not change the hash of an old request | 4 |
| B4 | `workspace_gate_tests` with `person`, `agent`, `refused`, `code` (`service.rs:2378`). `refused` proves that no request reached the database | 4 |
| B5 | The tier refusal text of `workspace.decide` (`service.rs:401-425`) | 4, 5, 6 |
| B6 | The eleven workspace tools, their argument types, the paragraph `Workspaces:` in the instructions, and `workspace_router` in `mcp_protocol_tests.rs` | 5, 7 |
| B7 | `workspace_add` with an item that is already held and has no excerpt gives the held id back with `added: false` | 7, 9 |
| B8 | The test `account_wall_workspace_over_mcp` and its daemon set-up, in `crates/hades-cli/tests/codebase_lifecycle.rs` | 6 |

**s44, the viewer over MCP** (`2026-12-24-g9-step2-viewer-mcp.md`)

| Row | What | Used in |
|---|---|---|
| C1 | `testdata/viewer/calls.json`, `replies/`, `tests/viewer_replies.rs`, and the tests `every_viewer_call_reaches_dispatch_as_written`, `the_calls_are_the_fixture`, `every_reply_file_is_read` | 7 |
| C2 | `trait Endpoint`, `Calls<E>` with 4 slots, `CallError { status, code, message }` | 7 |
| C3 | `guard`: the cookie on every path, `x-hades-database` on every `/api/` request but `/api/start`, and on a write the Origin and `x-hades-workspace: 1` | 7, 9 |
| C4 | `payload::BoundedJson` at 16 MiB. The MCP client reads a reply of at most 4 MiB | 7 |
| C5 | `web/viewer.js` has `api(path, params)`. The graph page takes `?db=&graph=&node=` | 8, 9 |
| C6 | `tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs`, and no HADES crate in `hades-frontend/Cargo.toml` | 10 |

**s51, the document page** (`2026-12-24-g10-step1-document-view.md`)

| Row | What | Used in |
|---|---|---|
| D1 | `Calls::doc(key)` gives `{id, title, read_at, content_hash}`, and `/api/doc?doc=KEY` serves it | 7, 9 |
| D2 | `web/doc.html`, `doc.js`, `doc.css`, and the address `/doc?db=NAME&doc=KEY[&chunk=N]` | 9 |
| D3 | `router(calls, access, home)`, `the_api_routes_are_exactly_these`, `no_route_runs_without_the_cookie`, `web/tests/doc-page.test.cjs` | 7, 9 |

## Global Constraints

- Work in the worktree `g10-step2` on branch `feat/g10-step2-palettes-panel`. Line numbers with no branch named are from `b07919b`.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. Each `cargo` line below stands for one with those two in front.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` and `scripts/test_isolated_database.py`. Locally it is compiled with `--no-run`.
- No test and no task touches the database `Conveyance_KG`, a daemon or a real host.
- **A palette is data.** Outside `config/palettes/`, tests and documents, no source file holds a palette's name, except the seed list of `hades user add` (Task 3).
- **Only the person changes a palette.** The tier comes from the transport. The refusal comes before any read or write.
- A size is checked before the bytes are held.
- Every value from a caller reaches ArangoDB as a bind variable.
- `hades-frontend` depends on no other HADES crate, in tests too.
- Text from the database reaches a page only through `textContent` or a text node.
- Text an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`.

**The bounds,** each with the place that enforces it:

| What | Bound | Where |
|---|---|---|
| A palette file | 64 KiB, read through a limited reader before the parse | `palette::read_file` |
| Kinds in a palette | 2 to 7 (design :240) | `palette::check` |
| Palette name | 1 to 64 bytes | `palette::check` |
| `label` | 1 to 32 bytes | `palette::check` |
| `shown_as` | 1 to 40 bytes | `palette::check` |
| `meaning` | 1 to 300 bytes | `palette::check` |
| `relation`, `type` | 1 to 64 bytes (design :209 for a relation) | `palette::check` |
| Palettes in one database | 50 rows | `palette::apply`, in its transaction |
| Reading the palettes | 50 rows and 1 MiB, through `query_fold`. ArangoDB gets 32 MiB | `palette::held` |
| One panel request | 500 entries, one page of `workspace_state` | `Calls::workspace` |
| Text of an entry sent to the page | 300 characters | `Calls::workspace` |
| Rows the panel draws at once | 200, then a button for 200 more | `panel.js` |
| Entries the panel holds | 5,000, which is g8's limit for a workspace | g8's store |
| A write body from the page | 16 KiB | the routes of Task 7 |

## Review Focus

1. **No palette is compiled in.** Pinned by `no_source_names_a_palette` (Task 3), and by a fourth palette with made-up labels that goes through the command, the tools and the page (Tasks 2, 6, 8 and 10).
2. **An agent's palette change writes nothing.** Pinned by `an_agent_changes_no_palette` (Task 4), where no request reaches the database, and by `account_wall_palettes_over_mcp` (Task 6), where the events are counted before and after.
3. **A failed file writes nothing.** Pinned by `each_rule_refuses_its_file` (Task 1) and `a_refused_file_writes_nothing` (Task 2).
4. **A held palette never changes and never goes away.** Pinned by `a_held_version_keeps_its_kinds` and `schema_init_with_force_keeps_the_palettes` (Task 2).
5. **An old workspace, an old request and a database with no palette still work.** Pinned by three tests of Task 4.
6. **The panel's set is whole and its signal is exact.** Pinned by `the set is whole over three pages` and `the signal fires once for a change` (Task 8).
7. **A document the person removed does not come back on a poll.** Pinned by `opening a document adds it once` (Task 9).
8. **Every new route and file sits behind `guard`.** Pinned by `no_route_runs_without_the_cookie` and `a_write_needs_its_header_and_origin` (Task 7).

## Where a palette row lives, and every list that names such things

A row is in `hades_schema`, with `schema_type: "palette"` (design :236). No collection is added.

| List or path | Does it need a change |
|---|---|
| `RuntimeSchema::load` (`runtime_schema.rs:191-238`) | No. It skips a type it does not know. Task 2 pins that |
| `schema_init` with `force` (`dispatch.rs:7773`) | **Yes, Task 2.** It truncates `hades_schema` today, which would erase palettes. "No command removes a row" (design :241) |
| `schema_init` without `force` (`dispatch.rs:7753`) | No. It refuses a collection that holds anything |
| `schema apply` (`schema_apply.rs:611-666`) | No. It replaces rows by its own keys and removes none |
| `is_data_owned`, setup verification (`workspace_setup/database.rs:165`) | No. `hades_schema` is there already |
| `ontology.rs:26` | No. It filters on `edge_definition` |
| `CollectionProfile` and `db.purge` (`dispatch.rs:2722`) | No. They know document collections only |
| The backup and export of s33 | No. Both take every collection of a database |
| `AGENT_GRANTS` of s41 | No, not here. An agent account reads `hades_schema` through its `*` grant of `ro`. s54 names the grant (design :396) |
| `hades user add` | **Yes, Task 3** |
| `hades user` transfer and remove | No. They move or drop a whole database |
| The pointer rule of `workspace_add` (`model.rs:354` on the g8 branch) | No. It refuses `hades_` collections, so no entry points at a palette |
| `command_table.rs` of s39 | No. It has one row for each command, and no command is new |
| The coverage table (`model-operation-vocabulary.md:46`) | **Yes, Task 5.** The `hades_schema` row gains the two reads |

## File Structure

| File | Task | What it holds |
|---|---|---|
| `config/palettes/graph-relation.yaml`, `reading-v1.yaml`, `content-kind.yaml` (new) | 1 | The three palettes |
| `crates/hades-core/src/palette/mod.rs`, `check.rs`, `rows.rs` (new) | 1, 2 | The file's check, the rows |
| `crates/hades-core/tests/palettes.rs` (new) | 2, 4 | The ArangoDB tests |
| `crates/hades-core/tests/fixtures/palette_fourth.yaml` (new) | 1 | A palette nobody ships |
| `crates/hades-core/src/dispatch.rs` | 2 | `schema_init` keeps palettes |
| `crates/hades-cli/src/commands/schema.rs`, `main.rs` | 2 | `hades schema palette` |
| `crates/hades-cli/src/commands/user_add.rs`, `user_arango.rs` | 3 | The three files for a new user |
| `crates/hades-core/src/workspace/model.rs`, `store.rs` | 4 | The field and three operations |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json` | 5 | Three tools |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | 6 | Two credentials, end to end |
| `crates/hades-frontend/src/calls.rs`, `server.rs`, `crates/hades-core/testdata/viewer/` | 7 | The viewer's calls and routes |
| `crates/hades-frontend/web/panel.js`, `panel.css`, `tests/panel.test.cjs` (new) | 8 | The panel |
| `web/doc.html`, `doc.js`, `index.html`, `viewer.js`, `workspace.js`, `workspace-model.js` | 9 | The panel on both pages, the tray out |
| `web/tests/browser-panel.cjs` (new) | 10 | The browser script |

---

### Task 1: The three palette files and their check

A reviewer can accept this alone: three files say what each palette holds, and one function says whether a file is a palette. Waits on nothing. Uses no Assumes row. Its proof is local.

**Files:**
- Create: `config/palettes/graph-relation.yaml`, `config/palettes/reading-v1.yaml`, `config/palettes/content-kind.yaml`
- Create: `crates/hades-core/src/palette/mod.rs`, `crates/hades-core/src/palette/check.rs`, `crates/hades-core/tests/fixtures/palette_fourth.yaml`
- Modify: `crates/hades-core/src/lib.rs` (`pub mod palette;`), `crates/hades-cli/src/commands/mcp_protocol_tests.rs` (one test), `CHANGELOG.md`

**Interfaces:**
- Consumes: nothing.
- Produces:

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Palette { pub palette: String, pub version: u32, pub kinds: Vec<Kind> }

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kind {
    pub label: String,
    pub shown_as: String,
    pub color: Color,
    pub meaning: String,
    pub effect: Effect,
    /// Only with the effect `note`.
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub note_type: Option<String>,
    /// Only with the effect `edge`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<String>,
    /// Only with the effect `field`, and required there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<Field>,
}
#[serde(rename_all = "snake_case")]
pub enum Color { Yellow, Purple, Blue, Green, Red, Orange, Teal }
#[serde(rename_all = "snake_case")]
pub enum Effect { Nothing, Note, Edge, Field }
#[serde(rename_all = "snake_case")]
pub enum Field { Is, IsNot }

pub const MAX_FILE_BYTES: u64 = 64 * 1024;
pub const MIN_KINDS: usize = 2;
pub const MAX_KINDS: usize = 7;

#[derive(Debug, thiserror::Error)]
pub enum PaletteError {
    #[error("{0}")]
    Refused(String),
    #[error("the palette file cannot be read: {0}")]
    Io(#[from] std::io::Error),
}
/// Read at most `MAX_FILE_BYTES`, parse, check. Nothing is written.
pub fn read_file(path: &Path) -> Result<Palette, PaletteError>;
pub fn parse(yaml: &str) -> Result<Palette, PaletteError>;
pub fn check(palette: &Palette) -> Result<(), PaletteError>;
```

The derives on the three enums are the same as on `Kind`, with `Copy` and `Hash` added.

**The files.** Each value is from the design's table, at the line named. The key names are mine, because the design gives none for a parameter's place.

`config/palettes/graph-relation.yaml` (design :222-226):

```yaml
# How a marked passage relates to the graph. Apply it with
# `hades --db <database> schema palette config/palettes/graph-relation.yaml`.
# The kinds of a version never change. A change is a new version.
palette: graph-relation
version: 1
kinds:
  - label: mark
    shown_as: Mark
    color: yellow
    meaning: Worth coming back to. It says nothing about the graph.
    effect: nothing
  - label: question
    shown_as: Question
    color: purple
    meaning: Something to ask or to check.
    effect: nothing
  - label: new
    shown_as: New
    color: blue
    meaning: An idea the graph does not hold yet.
    effect: note
  - label: matches
    shown_as: Matches
    color: green
    meaning: The passage is about a node the graph holds.
    effect: edge
    relation: matches
  - label: conflicts
    shown_as: Conflicts
    color: red
    meaning: The passage disagrees with a node the graph holds.
    effect: edge
    relation: conflicts_with
```

`config/palettes/reading-v1.yaml` (design :227-230). Its comment says that `reading-v1` is the set's name and that its version is the number below (design :218):

```yaml
palette: reading-v1
version: 1
kinds:
  - label: node
    shown_as: New node
    color: blue
    meaning: An idea worth a note of its own.
    effect: note
  - label: is
    shown_as: IS
    color: green
    meaning: The passage says what a note is.
    effect: field
    field: is
  - label: is_not
    shown_as: IS NOT
    color: red
    meaning: The passage says what a note is not.
    effect: field
    field: is_not
  - label: question
    shown_as: Question
    color: purple
    meaning: Something to ask or to check.
    effect: nothing
```

`config/palettes/content-kind.yaml` (design :231-234):

```yaml
palette: content-kind
version: 1
kinds:
  - label: claim
    shown_as: Claim
    color: blue
    meaning: The passage asserts something that can be checked.
    effect: note
    type: claim
  - label: definition
    shown_as: Definition
    color: green
    meaning: The passage says what a term means.
    effect: note
    type: definition
  - label: question
    shown_as: Question
    color: purple
    meaning: Something to ask or to check.
    effect: nothing
  # No relation: whoever marks the passage names it.
  - label: link
    shown_as: Link
    color: orange
    meaning: The passage ties this document to a node the graph holds.
    effect: edge
```

The last two files open with the same apply comment as the first.

`tests/fixtures/palette_fourth.yaml` is named `lab-notes`, version 1. Its kinds are `keepsake` ("Keepsake", teal, `nothing`, "Kept for later."), `hunch` ("Hunch", orange, `note` with type `hunch`, "A guess to test.") and `rests_on` ("Rests on", blue, `edge` with relation `rests_on`, "The passage rests on a node the graph holds."). None of these words is in any source file. Later tasks use this file as the proof that a palette needs no code.

**The rules,** in this order. The first one broken is the reason given. The text ends with nothing after it, and every number is the bound.

| Rule | Refusal |
|---|---|
| A regular file | `{path} is not a regular file` |
| At most 64 KiB | `the palette file is over 65536 bytes` |
| It parses, with no unknown key | `the palette file does not parse: {serde's reason}` |
| Name: starts with a lowercase letter, then lowercase letters, digits and hyphens, 1 to 64 bytes | `a palette name is 1 to 64 lowercase letters, digits and hyphens, and starts with a letter` |
| Version at least 1 | `a palette version is a whole number from 1` |
| 2 to 7 kinds | `palette '{name}' holds {n} kinds, and a palette holds 2 to 7` |
| Label: starts with a lowercase letter, then lowercase letters, digits and underscores, 1 to 32 bytes | `a label is 1 to 32 lowercase letters, digits and underscores, and starts with a letter: kind {i}` |
| Labels differ | `label '{label}' is there twice` |
| Colors differ | `color '{color}' is on both '{a}' and '{b}'` |
| `shown_as` 1 to 40 bytes, not blank, no control character | `kind '{label}': shown_as is 1 to 40 bytes with no control character` |
| `meaning` 1 to 300 bytes, not blank, no control character | `kind '{label}': meaning is 1 to 300 bytes with no control character` |
| Only its own parameter | `kind '{label}': the effect '{effect}' takes no '{key}'` |
| `field` is there for a `field` kind | `kind '{label}': the effect 'field' names its list, is or is_not` |
| `relation` and `type`: lowercase letters, digits and underscores, 1 to 64 bytes | `kind '{label}': '{key}' is 1 to 64 lowercase letters, digits and underscores` |
| At least one kind with the effect `nothing` | `palette '{name}' has no kind with the effect 'nothing'` |

A color or an effect that is not one of the fixed names fails in the parse, and serde's reason lists the names.

The bound comes before the bytes. `read_file` opens the file, asks its metadata for a regular file, and reads through `take(MAX_FILE_BYTES + 1)`. It never trusts the length in the metadata.

- [ ] **Step 1: Write the files and the failing tests** in `palette/check.rs`:

- `the_three_shipped_files_are_the_designs_table`: read each file with `include_str!` in the test and compare it with a table of `(palette, label, shown_as, color, meaning, effect, parameter)`, written out in the test from the design. 13 rows. It fails when a file drifts from the design.
- `each_rule_refuses_its_file`: one case for each row of the table above from the third on, made by changing one value of the fourth palette. The whole text is compared. It fails when a rule is dropped.
- `a_palette_of_two_kinds_and_one_of_seven_pass`, and one and eight are refused.
- `a_large_file_is_not_read_whole`: a file of 1 MiB in `tempfile` is refused with the size text. A FIFO or a directory is refused with the regular file text.
- `a_label_nobody_knows_passes`: `palette_fourth.yaml` passes.
- `a_palette_reads_back_as_it_was_written`: the value goes through `serde_json` and back, for all four files.

In `mcp_protocol_tests.rs`, `the_shipped_palettes_read_as_a_catalog`: `directive_phrases` finds nothing in any `meaning` or `shown_as` of the three files (design :242).

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-core --lib palette`
Expected: a compile error, no module `palette`.

- [ ] **Step 3: Write the module.** Its crate doc says why the effects and the colors are enums and the labels are not: the code draws a color and carries out an effect, and it only repeats a label.

- [ ] **Step 4: Run** `cargo test -p hades-core --lib palette`, `cargo test -p hades-cli --bin hades shipped_palettes`, then the gates. Expected: all pass.

- [ ] **Step 5: Commit** with the message `Add three palette files and the check of a palette (g10 step 2)`.

---

### Task 2: Palette rows, and `hades schema palette`

A reviewer can accept this alone: an operator applies a palette file to a database, and nothing in HADES removes it again. Waits on Task 1. Uses no Assumes row. The rules are proved locally. The rows are proved in CI.

**Files:**
- Create: `crates/hades-core/src/palette/rows.rs`, `crates/hades-core/tests/palettes.rs`
- Modify: `crates/hades-core/src/dispatch.rs` (`schema_init`, `:7767-7780`, and the doc comment at `:514`)
- Modify: `crates/hades-cli/src/commands/schema.rs:20`, `crates/hades-cli/src/main.rs:796`
- Modify: `scripts/test_isolated_database.py:23` (`palettes` joins `DATABASE_CONTRACTS`), `docs/declarative-schema.md` (section 4), `CHANGELOG.md`

**Interfaces:**
- Consumes: `Palette`, `PaletteError`, `check` of Task 1. `db::transaction::run`, which locks its collections exclusively. `db::query::query_fold` and `FoldLimits` (`db/query.rs:176-203`).
- Produces:

```rust
/// One row of `hades_schema` with `schema_type: "palette"`.
#[derive(Debug, Clone, Serialize)]
pub struct Held { pub palette: Palette, pub default: bool }

pub const MAX_PALETTES: usize = 50;

#[derive(Debug, Clone, Serialize)]
pub struct Applied {
    pub palette: String, pub version: u32,
    /// The row is new.
    pub added: bool,
    /// This row holds the default mark now.
    pub default: bool,
    /// Something was written.
    pub changed: bool,
}
/// Check the palette, then add its row, in one transaction.
pub async fn apply(pool: &ArangoPool, palette: &Palette, make_default: bool) -> Result<Applied, PaletteError>;
/// Every palette of the database: name ascending, then the newest version
/// first. Empty when the database has none, or no `hades_schema`.
pub async fn held(pool: &ArangoPool) -> Result<Vec<Held>, ArangoError>;
/// Pure. What `apply` does, given what is held.
pub(crate) fn decide(held: &[Held], palette: &Palette, make_default: bool) -> Result<Change, PaletteError>;
```

`PaletteError` gains `#[error("{0}")] Database(#[from] ArangoError)`.

**The row.** `_key` is `palette__{name}__{version}`. A name holds no underscore, so two names never share a key. The fields are `schema_type`, `palette`, `version`, `kinds`, `default` and `applied_at`. The largest row is about 7 KiB: seven kinds, each under 1 KiB with every quote escaped. So 50 rows are under 400 KiB.

**What `apply` does.** It runs `check` first, so a bad file opens no transaction. Then, in one transaction over `hades_schema`:

1. Read the palette rows, at most 51, and whether a row with `schema_type: "schema_meta"` is there.
2. Call `decide`.
3. Insert the new row when there is one. When the mark moves, clear it on the row that holds it and set it on the new holder.

| Case | Result |
|---|---|
| Name and version not held | A new row, `added: true` |
| Held with the same kinds in the same order | Nothing is written, `changed: false`. With `--default`, the mark moves |
| Held with other kinds | `palette '{name}' version {n} is held with other kinds. The kinds of a version never change, and a change is a new version` |
| No `hades_schema`, or no `schema_meta` row | `database '{db}' has no schema yet. Its schema is applied first, with hades schema apply` |
| 50 rows are held and this one is new | `database '{db}' holds 50 palettes, the most it can hold` |

The first palette row of a database gets the default mark, with or without the flag. So a database that holds a palette always has a default. A higher version of the default palette does not take the mark by itself.

**The command:** `hades --db <name> schema palette <file> [--default]`. It connects as the login of the config it is run with, as `schema apply` does. For a user's database that is the user's own account (design :238). It is in the CLI only. There is no `DaemonCommand`, so there is no tier and no transport can reach it. The reply is the usual envelope, with the command `schema.palette` and `Applied` as `data`. A refusal ends with a non-zero status and the text above.

**`schema_init --force`.** In place of the truncate, one write query: `FOR d IN hades_schema FILTER d.schema_type != "palette" REMOVE d IN hades_schema`. `documents_replaced` counts what was removed. The comment there says why: a workspace names a palette by name and version, and g10 promises that the row stays.

- [ ] **Step 1: Write the failing local tests** in `rows.rs`:

- `the_first_palette_is_the_default`, `the_flag_moves_the_mark`, `a_new_version_does_not_take_the_mark`: over `decide`.
- `a_held_version_keeps_its_kinds`: a changed meaning, a changed order and an added kind are each refused with the text above.
- `the_same_file_again_changes_nothing`.
- `the_fifty_first_is_refused`, and the same file as a held one still passes at 50.
- `the_largest_list_fits_its_limit`: 50 rows of the largest palette, serialized, are under 1 MiB.
- `a_bad_palette_sends_nothing`: `apply` on a palette with one kind, with `cursor_mock`. The mock saw no request.
- In `schema.rs`: `the_palette_command_parses`, with and without `--default`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib palette::rows`. Expected: a compile error.

- [ ] **Step 3: Write the rows, the command and the change to `schema_init`.** A refusal inside the transaction travels out through a slot beside the closure, because `transaction::run` carries only an `ArangoError`.

- [ ] **Step 4: Write the database tests** in `tests/palettes.rs`, each in `with_temp_db` with `config/schemas/codebase.yaml` applied:

- `a_palette_is_added_and_read_back`: the fourth palette. The list gives its kinds as the file has them.
- `a_refused_file_writes_nothing`: the count of `hades_schema` is the same before and after, for a file that fails the check and for one with other kinds.
- `two_applies_at_once_leave_one_default`: two palettes with `--default` through `tokio::join!`. Exactly one row holds the mark.
- `palettes_do_not_disturb_the_schema`: `RuntimeSchema::load` gives the same edge definitions and graphs before and after.
- `schema_apply_keeps_the_palettes`: apply the schema file again with force.
- `schema_init_with_force_keeps_the_palettes`: the palettes are there after it, the edge definitions are not. It fails with the truncate.
- `a_database_with_no_schema_is_refused`, and `held` on it is empty.

- [ ] **Step 5: Run** `cargo test -p hades-core --lib palette`, `cargo test -p hades-core --test palettes --no-run`, then the gates. The existing test `cli_schema_init_replaces_a_populated_schema_only_with_force` stays as it is and passes in CI.

- [ ] **Step 6: Write the documents.** `docs/declarative-schema.md` gains `### 4.2 Palettes`: the command, the file's keys, the rules, what a version is, the default mark, and that no command removes a palette. The page calls `schema export` and `schema diff` commands, but neither exists. Leave those lines, and see the notes at the end.

- [ ] **Step 7: Commit** with the message `Apply a palette file to a database as a row (g10 step 2)`.

---

### Task 3: `hades user add` gives a new database the three palettes (waits on s35)

A reviewer can accept this alone: a new user's database has three palettes, with `graph-relation` as its default. Waits on Task 2 and s35. Uses rows A1 to A3. The steps are proved locally with the fake. The rows are proved in CI.

**Files:**
- Modify: `crates/hades-cli/src/commands/user_add.rs` (beside `:28`, the arm at `:445`), `crates/hades-cli/src/commands/user_arango.rs` (the trait, `RootArango`, the fake, `Counted`, `METHODS`, `walk`)
- Create: `crates/hades-core/tests/no_compiled_palette.rs`
- Modify: `.github/workflows/ci.yml` (one line that runs the new test, because `--lib --bins` leaves it out), `deploy/systemd/README.md` (the section on users, if s35 has written it), `CHANGELOG.md`

**Interfaces:**
- Consumes: `palette::parse`, `palette::apply`.
- Produces:

```rust
/// The palettes a new database starts with. They are only a seed: after this
/// the rows are the truth, and nothing reads these files again (g10).
const SEED_PALETTES: [&str; 3] = [
    include_str!("../../../../config/palettes/graph-relation.yaml"),
    include_str!("../../../../config/palettes/reading-v1.yaml"),
    include_str!("../../../../config/palettes/content-kind.yaml"),
];
// UserBackend gains
/// The first palette gets the default mark.
async fn apply_palettes(&self, database: &str, palettes: &[Palette]) -> Result<()>;
```

The decisions:

- The call goes into the `Schema` arm, after `apply_schema` and before `self.done(AddStep::Mark)`. No step is added, so the record's format does not change, and a setup that stopped earlier is still readable.
- A run that stopped between the two calls runs both again. Each is safe to repeat.
- `RootArango::apply_palettes` calls `palette::apply` for each file, the first with `make_default: true`.
- All three files are parsed before the first call to ArangoDB, so a broken file stops `add` before it makes anything.
- `METHODS` grows by one. s41 grows it too. Whoever merges second sets the count.

- [ ] **Step 1: Write the failing tests**

- In `user_add.rs`: `add_applies_the_three_palettes_with_one_default` with the fake, which records the names in order. `a_setup_stopped_after_the_schema_applies_the_palettes_on_the_next_run`.
- In `user_arango.rs`: the contract `walk` applies the palettes twice and reads them back. It runs against the fake locally and against the real server in CI, through `server_contract_every_backend_call`.
- In `tests/no_compiled_palette.rs`: `no_source_names_a_palette`. It takes the names from the files in `config/palettes/`. It walks `crates/*/src/**/*.rs` and `crates/hades-frontend/web/*.{js,html,css}`, and fails on any line that holds one, with the file and the line. Two exceptions are written in the test. `user_add.rs` may hold them on the three `include_str!` lines. The part of a Rust file from its first `#[cfg(test)]` on is not searched, and neither are `mcp_protocol_tests.rs` and `web/tests/`. It asserts that it searched more than 50 files, so a wrong path cannot make it pass.

The labels are not searched. `mark`, `new` and `question` are common words. The fourth palette is the proof for labels: none of its words is in the code, and it works in Tasks 2, 4, 6, 8 and 10.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades commands::user`. Expected: a compile error on `apply_palettes`.

- [ ] **Step 3: Write it. Step 4: Run** the same tests, `cargo test -p hades-core --test no_compiled_palette`, and the gates. This last test needs no server, so `ci.yml` runs it beside the script tests. To see that it can fail, add a line with a palette name to `rows.rs`, run, and take the line out by an edit.

- [ ] **Step 5: Commit** with the message `Give a new user's database the three palettes (g10 step 2)`.

---

### Task 4: A workspace names its palette (waits on s39, Tasks 1 to 4)

A reviewer can accept this alone: the store holds a palette for each workspace, reads it for anyone, and changes it for the person only. Waits on Task 2 and s39. Uses rows B1 to B5. The gate and the shapes are proved locally. The store is proved in CI.

**Files:**
- Modify: `crates/hades-core/src/workspace/model.rs`, `crates/hades-core/src/workspace/store.rs`, `crates/hades-core/src/service.rs` (tests)
- Modify: `crates/hades-core/tests/palettes.rs`, `docs/daemon-protocol.md` (the `workspace.` sections), `CHANGELOG.md`

**Interfaces:**
- Consumes: `palette::held`, `palette::Held`.
- Produces:

```rust
// ReadOp gains
Palette { workspace: String },
PaletteList {},
// WriteOp::Create gains
#[serde(default, skip_serializing_if = "Option::is_none")] palette: Option<String>,
#[serde(default, skip_serializing_if = "Option::is_none")] palette_version: Option<u32>,
// DecideOp gains, with the name "palette_set"
PaletteSet {
    workspace: String,
    palette: String,
    #[serde(default, skip_serializing_if = "Option::is_none")] palette_version: Option<u32>,
},
/// On the workspace row, as `#[serde(default)] palette: Option<PaletteRef>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaletteRef { pub name: String, pub version: u32 }
```

| Operation | Command | Tier | Largest row written |
|---|---|---|---|
| `palette`, `palette_list` | `workspace.read` | Agent | None |
| `create` | `workspace.write` | Workspace, as before | The workspace row, about 100 bytes larger |
| `palette_set` | `workspace.decide` | Commit | The workspace row and one event, each under 8 KiB |

**The replies.**

- `palette`: `{workspace, palette, version, kinds}`. A kind has `label`, `shown_as`, `color`, `meaning`, `effect`, and `type`, `relation` or `field` as its effect has one. An `edge` kind that names no relation has `relation: null`.
- `palette_list`: `{palettes: [{palette, version, default, kinds}], database}`. By name, then the newest version first. It is always whole, because a database holds at most 50.
- `view()` gains `palette: {name, version}` or null. So `list` and `state` say it too.
- `create` and `palette_set` add `palette` to their receipts.

**Which palette.**

1. A name and a version: that row.
2. A name alone: the newest version held.
3. Neither, on `create`: the row with the default mark. The workspace stores its name and version, so a later change of the default does not change it.
4. A workspace whose row has no `palette` reads as the default (design :247).
5. A database with no palette: `create` with none named still works and stores null. So `create` works on every database that existed before s54's deploy.

**When the palettes are read.** Before the transaction, through `palette::held`. A palette row never changes and never goes away, so what is read there holds in the transaction. The transaction's collections stay as s39 has them. An agent's account needs only read access to `hades_schema`.

**The refusals.** `InvalidParameter` puts `invalid parameter '{name}': ` in front.

| Case | Code | Text |
|---|---|---|
| A name that is not held | `INVALID_PARAMS`, `palette` | `database '{db}' holds no palette '{name}'. It holds {name} version {n}, ...` |
| A version that is not held | `INVALID_PARAMS`, `palette_version` | `database '{db}' holds palette '{name}' in version {list}, and not in version {n}` |
| A palette is named and none is held | `INVALID_PARAMS`, `palette` | `database '{db}' holds no palette` |
| A name that breaks the name rule | `INVALID_PARAMS`, `palette` | `a palette name is 1 to 64 lowercase letters, digits and hyphens, and starts with a letter` |
| A version and no name | `INVALID_PARAMS`, `palette_version` | `a version belongs to a named palette, and this call names none` |
| `palette` on a workspace with none, in a database with none | `NOT_FOUND` | `database '{db}' holds no palette` |
| A discarded workspace, on `palette_set` | `CONFLICT` | s39's own text |
| An agent's `palette_set` | `ACCESS_DENIED` | `workspace palette_set is held for the credential that owns database '{db}'. This credential is an agent of '{user}'.` |

**`palette_set`** changes the workspace row and appends one event. It changes no entry. It takes no revision: the last change wins, as with `rename`. Setting the palette the workspace already names gives `changed: false` and no event.

**The walls.** The tier check is the only wall for `palette_set`. The palette of a workspace is a field in `hades_ws_workspaces`, and an agent's own account may write that collection (s41). The second wall is ArangoDB's grants. It protects the palettes themselves, because an agent's account holds only `ro` on `hades_schema`. So the refusal below is tested where the tier is checked, and again end to end in Task 6.

- [ ] **Step 1: Write the failing local tests**

- In `workspace_gate_tests`, `an_agent_changes_no_palette`: `refused(agent(), palette_set())` is the text above. `refused` also proves that no request reached the database. The person's call passes the gate and reaches it. It fails if `palette_set` is given another tier.
- `an_agent_reads_a_palette`: both reads pass the gate for `agent()`.
- In `model.rs`: `the_new_operations_have_their_wire_names`. `a_create_with_no_palette_serializes_as_before`: the JSON of the old request is the same byte for byte, so a repeat of an old request id still finds its first result.
- `a_version_needs_a_name`, and `a_bad_name_is_refused_before_any_read`.
- In `store.rs`, over a pure `choose(held: &[Held], name: Option<&str>, version: Option<u32>)`: the five cases of "Which palette" and each refusal text.
- `an_old_workspace_row_still_parses`: a row with no `palette`.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-core --lib workspace`. Expected: a compile error.

- [ ] **Step 3: Write it.** The exhaustive matches show every place an operation is missing.

- [ ] **Step 4: Write the database tests** in `tests/palettes.rs`, with the helpers of `tests/workspace_store.rs`:

- `a_workspace_with_no_pick_gets_the_default`, and it keeps it after `apply --default` of another palette.
- `a_workspace_keeps_the_palette_it_names`: made with `reading-v1`, the read gives its four kinds.
- `a_row_with_no_palette_reads_as_the_default`: take the field off the row in the test, then read.
- `a_database_with_no_palette_still_makes_workspaces`.
- `the_person_changes_the_palette`: one event more, no entry changed, and the same call with a new request id gives `changed: false` with no event.
- `a_name_alone_is_the_newest_version`: versions 1 and 2 of the fourth palette. A workspace made at version 1 stays there.
- `a_discarded_workspace_keeps_its_palette`.
- `a_fourth_palette_needs_no_code`: apply `palette_fourth.yaml`, list it, make a workspace with it, and read its three kinds back.

- [ ] **Step 5: Run** `cargo test -p hades-core --lib`, `cargo test -p hades-core --test palettes --no-run`, then the gates.

- [ ] **Step 6: Commit** with the message `Let a workspace name its palette (g10 step 2)`.

---

### Task 5: The three MCP tools (waits on s39, Tasks 5 and 6)

A reviewer can accept this alone: an MCP client reads the palettes, and the person's client changes one. Waits on Task 4. Uses rows B5 and B6. Its proof is local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (argument types and tools beside s39's, the paragraph `Workspaces:`), `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`
- Modify: `docs/model-operation-vocabulary.md` (the coverage row at `:46`, the tools, the tiers), `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: the operations of Task 4.
- Produces three tools. `workspace_create` gains `palette` and `palette_version`. The catalog grows by three from the count the branch holds.

| Tool | Arguments | Command and operation |
|---|---|---|
| `workspace_palette` | `db`, `workspace` | `workspace.read`, `palette` |
| `workspace_palette_list` | `db` | `workspace.read`, `palette_list` |
| `workspace_palette_set` | `db`, `request_id`, `label`, `workspace`, `palette`, `palette_version` | `workspace.decide`, `palette_set` |

The descriptions, exactly:

`workspace_palette`:

> The palette of one workspace: its name, its version and its kinds. A kind is one way to mark a passage. It has a label (the name a mark stores), shown_as (the words on the page), a color, a meaning, and an effect, which is what a commit of such a mark writes: nothing, a note (with a type when the kind names one), an edge from the document (with the kind's relation, or null when the relation is named as the passage is marked), or a field, which is one statement in the is or is_not list of a note. A workspace that names no palette has the default of its database. Refused: an id that is not a workspace of this database, and a database that holds no palette.

`workspace_palette_list`:

> The palettes a database holds, by name and then the newest version first, each with its kinds as workspace_palette returns them. default is true on the one a workspace gets when none is named. A database holds at most 50, and the list is always whole. A palette comes from a file applied on the backend host, and no tool writes one. The kinds of a version never change. A database with none returns an empty list.

`workspace_palette_set`:

> Changes the palette of one workspace to one the database holds. palette is its name, and palette_version its version, the newest held when absent. Entries keep what they hold. Held for the credential that owns the database, so an agent's credential is refused. Refused: a palette or a version the database does not hold, with the ones it does, and a discarded workspace. The palette the workspace already has returns changed false and leaves no event.

`workspace_create` gains, before `Names are not unique.`:

> palette names the set of kinds its marks take, as workspace_palette_list returns them, and the default of the database applies when it is absent.

The argument texts: `palette` is `A palette's name, as workspace_palette_list returns it.` `palette_version` is `A version of that palette. The newest one held when absent.`

The instructions paragraph gains: `workspace_palette and workspace_palette_list read the kinds of mark a workspace takes. workspace_palette_set is held for the credential that owns the database.`

- [ ] **Step 1: Write the failing tests** in `mcp_protocol_tests.rs`:

- `each_palette_tool_builds_its_command`: the recorded frame holds the command and the operation of the table, and it parses as the request type.
- `a_create_with_no_palette_sends_none`: the frame has no `palette` key.
- `every_agent_facing_text_reads_as_a_catalog_not_directions`: its count goes up by three.
- `the_new_refusals_read_as_a_catalog`: every refusal of Task 4, with values filled in.
- `no_tool_writes_a_palette`: no tool of the catalog has an input named `kinds` or `meaning`. It pins design :243.

- [ ] **Step 2: See them fail.** Run: `cargo test -p hades-cli --bin hades palette`. Expected: tool not found.

- [ ] **Step 3: Write the tools. Step 4: Run** `cargo test -p hades-cli --bin hades commands::mcp_`, then the gates.

- [ ] **Step 5: Write the documents.** The `hades_schema` row of the coverage table names `workspace_palette` and `workspace_palette_list` for palette rows, and stays PARTIAL.

- [ ] **Step 6: Commit** with the message `Serve palettes over MCP (g10 step 2)`.

---

### Task 6: Two credentials, end to end (waits on s39, Task 7)

A reviewer can accept this alone: over real MCP, a person changes a palette, their agent is refused, and nothing of the agent's call is stored. Waits on Task 5. Uses rows B5 and B8. Its proof is CI, on the server with logins on.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs`

**Interfaces:**
- Consumes: the daemon set-up of `account_wall_workspace_over_mcp`, with the credentials `laptop` and `reader`.
- Produces: the test `account_wall_palettes_over_mcp`. The runner picks it up by its `account_wall_` prefix (`scripts/test_isolated_database.py:355-359` on the s35 branch).

- [ ] **Step 1: Write the test.** In order:

1. If the set-up gives the database no schema, apply `config/schemas/codebase.yaml` first. Run the built `hades` binary with `schema palette` for `reading-v1.yaml` with `--default`, and for `palette_fourth.yaml`. Its config logs in as the database owner's own account. This also proves that a user's account can apply one.
2. `laptop` makes a workspace with no palette named. It has `reading-v1`, version 1.
3. `reader` reads it with `workspace_palette`, and sees both palettes with `workspace_palette_list`. The daemon has not been restarted since step 1, so the fourth palette needs no rebuild and no restart.
4. Keep the workspace row and the number of rows in `hades_ws_events`, read by the test's own root client.
5. `reader` calls `workspace_palette_set` with `lab-notes`. The answer is `ACCESS_DENIED` with the exact text of Task 4.
6. The row is equal to the kept one, and the number of events is the same.
7. `laptop` makes the same call. The palette is `lab-notes`, and there is one event more, with `laptop` as its caller.

If s41 is merged, `reader` has an account of its own here. Then add one block after step 6: `reader`'s own login sends an insert to `hades_schema` straight to ArangoDB, and ArangoDB refuses it. That is the second wall for the palettes. If s41 is not merged, leave the block out and say so in the pull request. s54 has that check in its list.

- [ ] **Step 2: Compile it.** Run: `cargo test -p hades-cli --test codebase_lifecycle --no-run`. Expected: it compiles. CI runs it. Step 5 fails if the tier of `palette_set` changes. Step 6 fails if the check moves behind a write.

- [ ] **Step 3: Run the gates and commit** with the message `Prove over MCP that only the person changes a palette (g10 step 2)`.

---

### Task 7: The viewer's workspace calls and routes (waits on s44 and s51, Task 6)

A reviewer can accept this alone: the viewer lists, makes and changes workspaces for the person, through fixed calls that JSON files pin. Waits on Task 5. Uses rows B6, B7, C1 to C4, D1 and D3. The calls are proved locally. The reply shapes are proved in CI.

**Files:**
- Modify: `crates/hades-core/testdata/viewer/calls.json`, `crates/hades-core/tests/viewer_replies.rs`
- Create: `testdata/viewer/replies/workspaces.json`, `workspace.json`, `workspace_palette.json`, `palettes.json`, `workspace_made.json`
- Modify: `crates/hades-frontend/src/calls.rs`, `crates/hades-frontend/src/server.rs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `Calls<E>`, `CallError`, `guard`, the tools of s39 and Task 5.
- Produces, on `Calls<E>`:

```rust
pub async fn workspaces(&self) -> Result<Workspaces, CallError>;
pub async fn workspace(&self, id: &str, after: u64) -> Result<Page, CallError>;
pub async fn workspace_head(&self, id: &str) -> Result<Head, CallError>;
pub async fn workspace_palette(&self, id: &str) -> Result<Palette, CallError>;
pub async fn palettes(&self) -> Result<Vec<Palette>, CallError>;
pub async fn make_workspace(&self, name: &str, palette: Option<PaletteRef>) -> Result<Head, CallError>;
pub async fn set_palette(&self, id: &str, palette: PaletteRef) -> Result<(), CallError>;
pub async fn add_document(&self, id: &str, document: &str) -> Result<(), CallError>;
pub async fn mark_seen(&self, id: &str, entry: &str, revision: u64) -> Result<(), CallError>;
pub async fn remove_entry(&self, id: &str, entry: &str, revision: u64) -> Result<(), CallError>;

pub struct PaletteRef { pub name: String, pub version: u32 }
pub struct Head { pub id: String, pub name: String, pub palette: Option<PaletteRef>, pub discarded: bool, pub event_seq: u64 }
pub struct Workspaces { pub workspaces: Vec<Head>, pub partial: bool }
pub struct Page { pub workspace: Head, pub entries: Vec<Entry>, pub more: Option<u64> }
/// `target` is null on a note. `on` is the entry a note is on. `seen` is null
/// on anything but a pin. `text` is an excerpt, a pin's note or a note's text,
/// cut to 300 characters, and `cut` says so.
pub struct Entry { pub id: String, pub kind: String, pub target: Option<String>, pub on: Option<String>,
    pub text: Option<String>, pub cut: bool, pub seen: Option<bool>, pub revision: u64,
    pub added_by: By, pub added_at: String }
pub struct By { pub name: String, pub role: String, pub user: String }
/// `color` and `effect` are plain text here. The viewer checks neither.
pub struct Palette { pub palette: String, pub version: u32, pub default: Option<bool>, pub kinds: Vec<serde_json::Value> }
```

The structs are the viewer's own. They are not `hades-core`'s. Unknown fields of a reply are ignored, because s40 adds some.

**The routes,** all behind `guard`:

| Route | Body | Gives |
|---|---|---|
| GET `/api/workspaces` | | `Workspaces`, at most 100 |
| GET `/api/workspace?id=&after=N` | | `Page`, at most 500 entries |
| GET `/api/workspace/head?id=` | | `Head` |
| GET `/api/workspace/palette?id=` | | `Palette` |
| GET `/api/palettes` | | every palette held |
| POST `/api/workspace/new` | `{name, palette?: {name, version}}` | `Head` |
| POST `/api/workspace/palette` | `{id, palette: {name, version}}` | `{}` |
| POST `/api/workspace/document` | `{id, document}` | `{}` |
| POST `/api/workspace/seen` | `{id, entry, revision}` | `{}` |
| POST `/api/workspace/remove` | `{id, entry, revision}` | `{}` |

The decisions:

- A body refuses unknown fields and is at most 16 KiB. No body can name a tool, a caller or a database.
- `/api/workspace/document` takes a document key and builds `documents/KEY` itself. The page has no route that adds any other row.
- `workspace_head` is `workspace_state` with `limit: 1`. It is what a poll costs when nothing changed.
- `workspace` asks for the kinds `item`, `pin` and `note`, and never for removed entries. So s53's highlights will not reach this list.
- The viewer makes the `request_id`, `viewer-` and 32 hex digits, new for each press. If s45 has a function for that, use it.
- `CONFLICT` is 412, and `ACCESS_DENIED` is 403. If the table in `calls.rs` has no line for one of them, add it.
- A write whose answer is lost is not sent again by the viewer. The page reads the workspace again and shows what is there.

- [ ] **Step 1: Extend the fixtures.** `calls.json` gains one entry for each of the ten calls. The writes carry the fixed request id `viewer-00000000000000000000000000000000`, which the test passes in. `every_viewer_call_reaches_dispatch_as_written` sends the workspace calls with the person's token of `workspace_router`.

- [ ] **Step 2: Write the failing tests**

- In `calls::tests`: `an_entry_text_is_cut_to_300_characters` with characters of 3 bytes. `a_page_ignores_fields_it_does_not_know`. `a_palette_with_unknown_words_passes_through`: the fourth palette, and one with a color the viewer never saw. It fails if the viewer keeps a list.
- In `server::tests`: the ten routes join `the_api_routes_are_exactly_these` and `no_route_runs_without_the_cookie`. `a_write_needs_its_header_and_origin` for the five POST routes. `a_body_with_an_extra_field_is_refused`, with `db`, `tool` and `caller`. `a_body_over_16_kib_is_refused`. `a_refusal_keeps_its_text`: an `ACCESS_DENIED` reaches the page as 403 with the endpoint's words.
- In `viewer_replies.rs`: the seed gains two palettes and one workspace with a document, a pin and a note. The five new reply files are compared by shape.

- [ ] **Step 3: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer workspace`. Expected: a compile error.

- [ ] **Step 4: Write it. Step 5: Run** the tests, `cargo test -p hades-core --test viewer_replies --no-run`, and the gates.

- [ ] **Step 6: Commit** with the message `Give the viewer the workspace calls (g10 step 2)`.

---

### Task 8: The panel (waits on s44, Task 9)

A reviewer can accept this alone: one script draws a workspace from the routes of Task 7 and tells the page around it what is held. No page loads it yet. Waits on Task 7. Uses row C5. Its proof is local, in Node.

**Files:**
- Create: `crates/hades-frontend/web/panel.js`, `web/panel.css`, `web/tests/panel.test.cjs`
- Modify: `crates/hades-frontend/src/server.rs` (the two static files), `.github/workflows/ci.yml:95-100`, `CHANGELOG.md`

**Interfaces:**
- Consumes: the reply shapes of Task 7, `api(path, params)`, and `post(path, body)`. If s45 has not added `post` to `viewer.js`, Task 9 adds it with the headers `x-hades-workspace: 1` and `x-hades-database`.
- Produces:

```js
const panel = window.hadesPanel.mount(element, {
  api, post,
  address,                  // {get(name), set(name, value)} over the page's address
  open(target),             // the page opens "collection/key"
  title(id),                // a promise of a document's title, or null
  onPalette(palette),       // the palette of the open workspace, or null
});
panel.workspace()           // the id of the open workspace, or null
panel.choose()              // shows the picker. A promise of the id, or null when closed
panel.held()                // Map: row id -> {item: bool, pin: null | "seen" | "unseen"}
panel.onChange(fn)          // fn(held) after each read that changed that map
panel.document(key)         // adds the document to the open workspace
panel.reload()              // reads again now
```

**The four things design :342-346 marks s52:**

| The design's item | Here |
|---|---|
| The id of the open workspace, also in the address | `workspace()`, and `ws=` in the address |
| A way to open or make a workspace | `choose()` |
| The rows held as live items and pins | `held()` |
| A signal when that set changes | `onChange(fn)` |

`held()` holds a row that is both an item and a pin once, with both said. When one row has two pins and one is unseen, it is `unseen`. A note has no row, so it is not in the map.

**What it draws.** The head holds the workspace's name with the picker, a field for a new one with a palette picker, the palette's name and version, and `change`. Under it are the filters `All`, `Documents`, `Items` and `Pins`, and the count of new rows. Then the list, in the order the entries were added.

| Row | Rule |
|---|---|
| `document` | An item whose target is in `documents`. It shows its title, or its key until that is there |
| `item` | Any other item: its target, its excerpt, and who added it |
| `pin` | Its note, who it is from, and `unseen` |
| `note` | A note on the workspace. It is under All and Items |
| Under a row | Each note on that entry |

Who added it reads `added by reader, acting for laptop`, or `added by laptop` when the two are one.

**The palette picker** lists what `/api/palettes` gives, with the default first in a new workspace. `panel.js` holds no palette name, no label and no meaning. It holds the seven color names, as the seven classes `kind-yellow` to `kind-teal` in `panel.css`. A color it does not know gets the plain class, and the words still show. Color is never the only sign: `shown_as` is always there as text. When a higher version of the workspace's palette is held, the head says `Version 2 of this palette is held.` Nothing changes until the person picks it.

**How it reads.**

1. On open, it reads pages from the start and follows `more`. It draws when the last page is in. It keeps the `event_seq` of the first page.
2. Every three seconds, while the page is visible, it reads the head. When `event_seq` moved, it does step 1 again. One read runs at a time, and a late answer for another workspace is dropped.
3. The first page's number is kept, not the last page's. So a change during a long read is seen at the next poll.
4. It compares the new map with the old one, and calls the listeners once if they differ.
5. A row that was not there before and was added by another caller gets a `new` mark. The mark goes when the row is opened or the page is loaded again. The list keeps its scroll place and its order.

**What a press does.** Open calls `open(target)`. A pin is opened first and then marked seen. Remove sends the entry's revision. A 412 reads the workspace again and says `This entry changed. The list is up to date now.` Any other refusal shows the endpoint's words in the panel's status line. A lost answer reads again and says `The answer was lost. The list shows what is stored.`

A workspace in `ws=` that is discarded or not there leaves the panel with none open, and says so. A database with no workspace shows the field for a new one.

- [ ] **Step 1: Write the failing tests** in `panel.test.cjs`, with a small stand-in for the document and a recording `api`, as in `workspace-chat.test.cjs`:

- `documents, items, pins and notes each have their row`, and `a note on an entry shows on its row`.
- `a filter hides rows and sends nothing`.
- `the set is whole over three pages`: 1,200 entries. `held()` has them all, and 200 rows are drawn.
- `the set marks items and pins, seen and unseen`.
- `the signal fires once for a change`, once for the person's own remove, and not at all for a poll with the same `event_seq` or for an added note.
- `an idle poll costs one small request`, and `a hidden page does not poll`.
- `a change during a long read is seen at the next poll`.
- `a late answer for another workspace is dropped`.
- `a row from an agent is new until it is opened`, and the order and the scroll place stay.
- `a pin is opened and then marked seen`.
- `the picker shows a palette nobody knows`: the reply is the fourth palette. Its name, its three `shown_as` words and its meanings are drawn. It fails if the page has a list of its own.
- `a color nobody knows still shows its words`.
- `a new workspace sends the picked palette, and none when none is picked`.
- `a newer version is said and not taken`.
- `choose gives the id once a workspace is open, and null when it is closed`.
- `text with markup stays text`: a name, a title, an excerpt and a meaning with `<img src=x onerror=alert(1)>` add no `img`.
- `a refusal shows its text`, `a stale revision reads again`, `a lost answer is not sent again`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/panel.test.cjs`. Expected: `panel.js` is not found.

- [ ] **Step 3: Write the script and the style.** Add the test to `ci.yml`, and both files to the static routes and to `no_route_runs_without_the_cookie`.

- [ ] **Step 4: Run every Node test and the gates. Step 5: Commit** with the message `Draw a workspace in one panel (g10 step 2)`.

---

### Task 9: The panel on both pages, and the tray out (waits on s44, Task 9, and s51, Tasks 7 to 9)

A reviewer can accept this alone: both pages show the open workspace, and the reference tray is gone. Waits on Task 8. Uses rows B7, C3, C5, D1, D2 and D3. Its proof is local.

**Files:**
- Modify: `web/doc.html`, `doc.js`, `doc.css`, `web/index.html`, `web/viewer.js`, `web/workspace.js`, `web/workspace-model.js`, `web/workspace.css`
- Modify: `web/tests/doc-page.test.cjs`, `workspace.test.cjs`, `viewer-start.test.cjs`, `browser-smoke.cjs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `hadesPanel.mount`.
- Produces: `ws=` in the address of both pages, and `#panel` on both. g11's s58 and g12's s62 build on it.

**The document page.**

- The top line reads `{database} | {workspace} | palette: {name} v{version}` (design :96-121). With no workspace it reads `No workspace open`.
- The palette bar at the foot shows one element for each kind, with its color, `shown_as` and `meaning`. In this step they are not buttons, because there is no highlight to make. s53 turns them into buttons.
- Opening a document with a workspace open adds it as an item, once for each load of the page, by `panel.document(key)`. The store adds nothing when it is held already. A poll never adds it again, so a document the person removes stays out until they open it again.
- `open(target)` goes to `/doc?db=&doc=KEY&ws=` for `documents/KEY`, and to `/?db=&node=ID&ws=` for any other row.

**The graph page.**

- The panel takes the place of the reference tray in the right column.
- `open(target)` is the same as on the document page. "Show on the map" is s58's.
- Every link between the two pages carries `ws=`.
- When `hadesPairing` is there (s45), `panel.reload` is given to `hadesPairing.onRefresh`. Without it, the poll does the work.

**What goes out.** Design :483 says the panel takes the place of `web/workspace.js`. That file also holds the library, the reader, the search and the layout, and none of them is in the panel. So only the tray goes:

- `workspace.js`: `refs`, `renderContext`, and the handlers of `add-context`, `copy-context` and `clear-context` (`:92-118`), and `references` (`:172`).
- `workspace-model.js`: `reference` and `contextPacket` (`:39-67`).
- `index.html`: the `#workspace-references` block (`:150-158`).
- `workspace.css`: `.context-title`, `#context-items` and `.context-card` (`:34`).
- The tests of these in `workspace.test.cjs` and `browser-smoke.cjs`.

From this step until s58 there is no button on the graph page that adds a graph object to a workspace. A document is added by opening it, and an agent can add any row.

- [ ] **Step 1: Write the failing tests**

In `doc-page.test.cjs`:

- `the top line names the workspace and its palette`.
- `the palette bar shows the kinds of the palette it is given`: `reading-v1` gives four, read from the reply file. The fourth palette gives its three. It fails if the page has a list.
- `opening a document adds it once`: one POST on load, and none in the ten polls after the person removes it.
- `no workspace means no write`: with none open, the page sends no POST.
- `two documents opened in one workspace are two rows`.

In `viewer-start.test.cjs`: `links between the pages carry the workspace`, `the tray is gone`: `index.html` holds none of the ids above, and `workspace-model.js` does not export `reference`. `a reload keeps the open workspace`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/doc-page.test.cjs`.

- [ ] **Step 3: Write it. Step 4: Run every Node test and the gates.** Then run `git grep -n "context-items\|contextPacket" crates/hades-frontend`. Expected: no line.

- [ ] **Step 5: Commit** with the message `Show the open workspace on both pages (g10 step 2)`.

---

### Task 10: The whole check, and the documents (waits on Tasks 1 to 9)

A reviewer can accept this alone: the real viewer program passes the hub's check against a fake endpoint, and a script repeats it in a browser. Uses row C6.

**Files:**
- Modify: `crates/hades-frontend/tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs`
- Create: `crates/hades-frontend/web/tests/browser-panel.cjs`
- Modify: `docs/frontend-workspace.md` (`:56-58` and a new section), `docs/viewer-limits.md`, `CHANGELOG.md`

**How each part of the hub's check is proved**

| The check | With no person | By a person |
|---|---|---|
| A workspace made with `reading-v1` shows its four kinds | Task 4 in CI. Task 9, `the palette bar shows the kinds of the palette it is given` | The four colors can be told apart |
| A workspace with no pick has `graph-relation` | Task 3, `add_applies_the_three_palettes_with_one_default`. Task 4, `a_workspace_with_no_pick_gets_the_default` | |
| Two opened documents are two rows | Task 9, and `two_documents_are_two_rows` here | It reads well with real titles |
| A fourth palette shows in the picker with no rebuild | Task 6 step 3 in CI, on a daemon that was not restarted. `a_palette_applied_later_is_in_the_picker` here | The picker, after a reload |
| An agent's change is refused | Task 4 and Task 6 | A real paired session tries it |

- [ ] **Step 1: Write the tests** in `viewer_without_hades.rs`. The fake endpoint keeps workspaces and palettes in memory, and answers in the shapes of the reply files.

- `two_documents_are_two_rows`: make a workspace, add two documents, and read both back.
- `a_palette_applied_later_is_in_the_picker`: read `/api/palettes`, give the fake a palette with made-up words, and read again with the same viewer process. The new one is there.
- `an_agent_credential_in_the_viewer_is_refused_in_words`: the fake answers `ACCESS_DENIED`. The route gives 403 with the text.
- Extend `no_secret_leaves_the_process` with the new routes and files.

Run: `cargo test -p hades-frontend --test viewer_without_hades`. Expected: all pass. To see that the second can fail, keep the first answer of `/api/palettes` by an edit, run, and edit it back.

- [ ] **Step 2: Write `browser-panel.cjs`** on the pattern of `browser-smoke.cjs`, with `page.route` fixtures: make a workspace with `reading-v1`, see four kinds, open two documents, see two rows, add a palette to the fixture, reload, and see it in the picker. It fails on any console error that names the content policy. CI installs no Playwright. If nobody ran it, the pull request says so.

- [ ] **Step 3: Write the documents.** `frontend-workspace.md` replaces the tray with "The workspace panel": the head, the filters, the `new` mark, `ws=`, what Remove does, and how a palette is added on the backend host. `viewer-limits.md` gains 500 entries for a page, 200 rows drawn, 5,000 entries, 300 characters and 16 KiB.

- [ ] **Step 4: Prove the crate stands alone.** Run: `cargo tree -p hades-frontend -e normal,build,dev --prefix none`. Expected: the only line that starts with `hades-` is `hades-frontend`.

- [ ] **Step 5: Run every gate, all Node tests and the script tests. Step 6: Commit** with the message `Prove the panel end to end, and document it (g10 step 2)`.

---

## After the last task

These need a real backend and a person:

1. Apply the three files to a test database that was made before Task 3, with `--default` on `graph-relation`. s54 does this for the databases in use.
2. Do the hub's check in a real browser: a workspace with `reading-v1`, one with no pick, two documents, a fourth palette after a reload.
3. Ask a paired agent to call `workspace_palette_set`, and read the refusal.

## Calls of mine

1. **`db schema init --force` keeps palette rows.** Today it empties the whole collection. The design says that no command removes a palette. An operator with raw AQL still can.
2. **The first palette of a database becomes its default,** with or without the flag. The design names only the flag. Without this rule a database could hold palettes and no default.
3. **`workspace_create` works on a database with no palette,** and stores none. The other way, every database made before s54's deploy would refuse a new workspace.
4. **Only the tray part of `workspace.js` goes out** (Task 9). Taking out the whole file, as design :483 reads, would remove the library, the reader and the search.
5. **A palette named without a version is the newest one held.** The workspace stores the number, so it does not move later.
6. **The bounds the design leaves open:** a file of 64 KiB, a name of 64 bytes, a label of 32, `shown_as` of 40, a meaning of 300, a type of 64, and 50 palettes in a database. None was measured.
7. **The keys `type`, `relation` and `field` stand beside `effect` in the file,** and are not nested. The design gives no layout.
8. **`palette_set` takes no revision.** The last change wins, as with a rename.
9. **A meaning may hold two sentences.** The design says one (:197), and its own text for `mark` has two (:222). The check has a length and no sentence count.
10. **The palette bar only shows the kinds** until s53 can make a highlight.
11. **The poll reads the head, and the whole list only after a change.**

## Decisions for the owner

None. The design ruled on every choice that changes what is built.

## Notes for the pull request

- `CLAUDE.md` says that `hades schema` applies declarative YAML at bootstrap. After this step it also applies a palette, at any time. Its rule 4 names what a new database needs, and a palette could join it.
- `docs/declarative-schema.md` lists `schema export` and `schema diff`. Neither is in the code, and this change adds neither.
- Between this step and s53, the tools describe effects that nothing carries out yet. A workspace can name a palette, and no mark can be made.
- Between this step and s58, the graph page has no button that adds an object to a workspace.
- The tier check is the only wall for a workspace's palette. ArangoDB's grants are a second wall for the palettes themselves, from s41 on.
- A schema file that declares `hades_schema` and seeds rows in it could overwrite a palette row by its key. Only an operator can apply one.

## Not verified

- Nothing was built and no test was run for this plan. Claims about the code come from reading it at the commits named above.
- s39 Tasks 5 to 7, s44 Tasks 4 to 10 and all of s51 were read as plans. Their code may differ in names.
- That a user's own account may write `hades_schema` through the read-write proxy. Task 6 proves it against ArangoDB itself, with no proxy between.
- That the seven colors can be told apart by everyone. The words beside them carry the meaning.
- How long a full read of 5,000 entries takes on a real backend. It is ten requests, one after the other.

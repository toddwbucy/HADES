# g10 step 1: open a stored document in the front end. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A person opens a stored document in the front end. The page shows the stored text, its outline, its figures in place and the original file beside it. An agent reads the same text through one new tool, `db_text`, in parts of a known size.

**Architecture:** `db.text` is a new read command in `hades-core::dispatch`. ArangoDB cuts the part, so no process of ours ever holds a whole text to give a piece of it. The MCP endpoint offers it as `db_text`. Ingest keeps each figure's offset, and both schema files declare an index on `figures.parent_key`. In `hades-frontend`, a new page `/doc` loads the text part by part through fixed routes of the viewer process. The original file comes from the user's own disk and is served only when its hash fits.

**Tech Stack:** Rust 1.98.1, edition 2024. ArangoDB 3.12 through `db::query::query_fold`. `rmcp` and `schemars` for the tool. In the front end: axum 0.8, `rustix` and `sha2` for the original file, plain JavaScript, `node:test`, and the vendored PDF.js 5.4.296.

**Spec:** `docs/superpowers/specs/2026-12-24-g10-document-view-design.md` on branch `docs/g10-document-view-design` at `8aa1c99`. Sections 5.1, 5.2 and 5.10, the s51 checks of section 8, and item 1 of section 9. Approved 2026-12-24.

**Not in this plan:** Workspaces, highlights, proposals, the palette bar and the packet lines (s52 to s54). The panel on the graph page. Taking `web/reading.*` out, which is s54. A search inside a document. Any upload or extraction started from the page. Any deploy.

## Before the first task

| Tasks | What they need | State when this was written |
|---|---|---|
| 1 to 5 | Nothing that is not on `main` | Ready. `db.text` can be built and tested today on any stored document |
| 6, 7, 8 | s44 (g9 step 2), its Tasks 5 to 9 | Planned, not built |
| 9 | s44, s47 Tasks 6 to 9, s48 for the copy, s49 for the key | Planned. The s49 plan was not there |
| 10 | Tasks 1 to 9, and s44 Task 10 | Waits |

This branch carries the plans of s44, s47 and s48 as documents. The code of s44 is not on it. The controller merges each finished step in before the task that needs it.

## Assumes from the step before

The controller checks each row against the finished branch before the task that uses it.

**s44, the viewer over MCP** (`2026-12-24-g9-step2-viewer-mcp.md`)

| Row | What | Used in |
|---|---|---|
| A1 | `testdata/viewer/calls.json`, `testdata/viewer/replies/`, `tests/viewer_replies.rs`, and the test `every_viewer_call_reaches_dispatch_as_written` | 6, 8, 9 |
| A2 | `trait Endpoint { fn database(&self) -> &str; fn call(&self, tool: &'static str, arguments: Value) -> impl Future<Output = Result<Value, ToolError>> + Send }` | 6, 8 |
| A3 | `Calls<E>` with 4 slots, `CallError { status, code, message }`, `Hit { corpus, parent, parent_id, index, title, text }`, and `neighbors(&self, id, graph)` | 6, 7, 8, 9 |
| A4 | `guard(Router, Arc<Access>)`: the cookie on every path, `x-hades-database` on every `/api/` request but `/api/start`, and the policy header | 7, 8, 9 |
| A5 | `router(calls, access)`, `serve(endpoint, identity_dir, bind)`, `payload::BoundedJson` at 16 MiB, 16 connections, 75 s for a route | 7, 9 |
| A6 | `/api/start` lists the database's graphs. `web/viewer.js` has `api(path, params)`. The graph page follows `?db=&graph=&node=` | 7, 8 |
| A7 | `web/vendor/` still holds the three PDF.js files, and nothing serves them | 9 |
| A8 | `tests/support/fake_endpoint.rs` and `tests/viewer_without_hades.rs` | 10 |

**s47, the home map** (`2026-12-24-g13-step1-home-map.md`)

| Row | What | Used in |
|---|---|---|
| B1 | `home_list` takes `folder` (a key), `kind`, `name` (part of a name, case ignored), `limit` and `cursor`. A row has `_key`, `path` and `state`, and the reply has `next` | 9 |
| B2 | A `home_files` row has `parent` and `name`. `db_get` reads it | 9 |
| B3 | `map::home_root(flag: Option<&Path>, home_env: Option<&OsStr>) -> anyhow::Result<PathBuf>` | 9 |
| B4 | `McpClient::call` returns the envelope's `data` and drops any other content block. A reply is at most 4 MiB | 8 |
| B5 | `config/schemas/home.yaml` and the test `home_yaml_carries_the_code_layer_unchanged` (`schema_apply.rs:1203`) | 3. This one is on this branch already |

**s48, own folder and upload** (`2026-12-24-g13-step2-own-folder-upload.md`)

| Row | What | Used in |
|---|---|---|
| C1 | The backend keeps a copy of each chosen file, and `db_figure` may open it for that user only | 8, on a real host only |
| C2 | `rustix` and `sha2` in `hades-frontend/Cargo.toml` | 5. If s48 is not merged, Task 5 adds them |

**s49, read the chosen set.** These rows rest on the g13 design at `7ea7e24`, sections 3 and 7, because the plan did not exist.

| Row | What | Used in |
|---|---|---|
| D1 | A document read from the mapped file `home_files/K` is `documents/K` | 9 |
| D2 | An edge runs from `home_files/K` to `documents/K`, and the graph `home_map` holds it | 8 |
| D3 | `state` is `mapped`, `current`, `drifted` or `gone`, and the handlers keep it | 9 |
| D4 | `db_figure` finds a mapped file's copy through the map | 8, on a real host only |

## Global Constraints

- Work in the worktree `g10-step1` on branch `feat/g10-step1-document-view`. Line numbers are from `b07919b`.
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. Each `cargo` line below stands for one with those two in front.
- A test that needs ArangoDB runs only in CI, through `with_temp_db` and `scripts/test_isolated_database.py`. Locally it is compiled with `--no-run`.
- No test and no task touches the database `Conveyance_KG`. No test reads `$HOME`.
- Every size is checked before the bytes are held. A check after a build is a defect.
- Authority comes from the transport. No request names its caller or its tier.
- `hades-frontend` depends on no other HADES crate, in tests too. The JSON files are the contract.
- Text from the database reaches the page only through `textContent` or a text node.
- Text an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` (`mcp_protocol_tests.rs:350`) is the gate.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`.

## Review Focus

1. **One user never reads another's text.** `db_text` has no rule of its own. The endpoint refuses a database that is not the client's (`held_name`, `mcp_server.rs:435`), and the call runs under the client's own ArangoDB account. Pinned by the new block in `account_wall_over_mcp` (Task 2).
2. **The bound comes before the bytes.** ArangoDB cuts the part. The request carries a memory limit, and the reply is read under a byte limit. Pinned by `db_text_asks_the_server_to_cut` and `a_reply_over_the_limit_is_refused_while_it_is_read` (Task 1).
3. **A long text is read whole.** Pinned by `a_text_over_the_reply_limit_is_read_whole` (Task 1), `the_worst_part_fits_the_reply` (Task 2) and `a text of 3 MiB opens` (Task 7).
4. **Nothing is lost or added.** Pinned by `parts_join_to_the_stored_text` (Task 1) and `the blocks join to the stored text` (Task 4).
5. **No path reaches an agent.** The `db_text` reply holds an id, a hash, numbers and text. Pinned by `the_reply_has_exactly_these_fields` (Task 1). The path on the page comes from `home_list`, which gives it by design.
6. **The original file.** No link is followed, no path leaves the home folder, and no byte is served whose hash was not checked. Pinned by the tests of Task 5.
7. **A changed text while it loads.** The page never joins parts of two readings. Pinned by `a document read again while it loads starts over once` (Task 7).
8. **Browser access.** Every new route and file sits behind `guard`. Pinned by `no_route_runs_without_the_cookie` (Tasks 7 to 9).

## File Structure

| File | Task | What it holds |
|---|---|---|
| `crates/hades-core/src/dispatch.rs` | 1 | `DbTextParams`, `DbText`, `handlers::db_text`, the limits |
| `crates/hades-core/tests/document_text.rs` (new) | 1, 3 | The ArangoDB tests |
| `scripts/test_isolated_database.py:23` | 1 | `document_text` joins `DATABASE_CONTRACTS` |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `commands/testdata/mcp_tools_list.json` | 2 | The tool |
| `crates/hades-cli/tests/codebase_lifecycle.rs` | 2 | The account wall block |
| `crates/hades-core/src/figures.rs`, `config/schemas/home.yaml`, `codebase.yaml` | 3 | The offset and the index |
| `crates/hades-frontend/web/doc-text.js` (new) | 4 | Blocks, outline, byte positions |
| `crates/hades-frontend/src/original.rs` (new) | 5, 9 | The original file from disk |
| `crates/hades-frontend/src/calls.rs`, `testdata/viewer/` | 6, 8, 9 | The viewer's new calls |
| `crates/hades-frontend/src/server.rs` | 7, 8, 9 | The routes |
| `crates/hades-frontend/web/doc.html`, `doc.js`, `doc.css` (new) | 7, 8, 9 | The page |
| `crates/hades-frontend/src/mcp_client.rs` | 8 | A call that keeps the image |
| `crates/hades-frontend/web/tests/doc-text.test.cjs`, `doc-page.test.cjs`, `browser-doc.cjs` (new) | 4, 7 to 10 | The page's tests |

---

### Task 1: The command `db.text`

A reviewer can accept this alone: the daemon returns any stored text in parts. Waits on nothing. Uses no Assumes row. The request is proved locally. The cut is proved in CI.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (params near `:267`, the enum near `:865`, the tier near `:1139`, the arm near `:1340`, the handler after `db_figure` at `:1874`)
- Create: `crates/hades-core/tests/document_text.rs`
- Modify: `scripts/test_isolated_database.py:23`, `docs/daemon-protocol.md` (after `db.get`, `:416`), `CHANGELOG.md`

**Interfaces:**
- Consumes: `query_fold` and `FoldLimits` (`db/query.rs:176-203`), `parse_node_id` (`dispatch.rs:3312`), `CollectionProfile::get("default")`.
- Produces:

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DbTextParams {
    pub document_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u32>,
}
// DaemonCommand::DbText(DbTextParams), wire name "db.text", AccessTier::Agent
pub const MIN_TEXT_PART: u32 = 1_024;
pub const DEFAULT_TEXT_PART: u32 = 32_768;
pub const MAX_TEXT_PART: u32 = 262_144;
```

The reply has exactly six fields: `{document_id, content_hash, total_bytes, offset, next, text}`. `next` is `offset` plus the byte length of `text`, or null at the end. `content_hash` is null when the row holds none.

**The bounds.** A part is at most 256 KiB. The query runs with `FoldLimits { batch_size: 1, response_bytes: 2 MiB, max_rows: 1, server_memory_bytes: 256 MiB }`. So our process holds at most 2 MiB for a call, whatever the document's size. A stored text from ingest is under 16 MiB, because that is the extractor's message limit (`hades-extractor/src/service.rs:57`).

**The query.** All values are bind variables. No request path is built.

```
LET row = DOCUMENT(@id)
LET held = IS_STRING(row.full_text)
LET total = held ? LENGTH(TO_HEX(row.full_text)) / 2 : null
LET want = held ? MIN([@size, total - @offset]) : 0
LET part = want <= 0 ? null : FIRST(
  FOR back IN 0..3
    FILTER back < want
    LET cut = SUBSTRING_BYTES(row.full_text, @offset, want - back)
    FILTER cut != null
    LIMIT 1
    RETURN cut)
RETURN { found: row != null, held, total, part,
  hash: IS_STRING(row.content_hash) AND LENGTH(row.content_hash) <= 128 ? row.content_hash : null }
```

AQL has no byte count for a string, so the total is half the length of the hex form. `SUBSTRING_BYTES` gives null when a cut falls inside a character. A UTF-8 character is at most 4 bytes, so one of four end positions fits. When all four are null, the start is inside a character. An offset equal to the total gives an empty text and a null `next`.

If the CI server refuses either function, stop and report it. The fallback is to read `full_text` through `query_fold` with a 96 MiB reply limit and cut it in Rust. That is still bounded, and it is a change the controller must agree to.

**The refusals.** `InvalidParameter` puts `invalid parameter '{name}': ` in front.

| Case | Code | Text |
|---|---|---|
| Not `documents/KEY`, or a key over 254 bytes | `INVALID_PARAMS`, `document_id` | `a document id has the form documents/KEY` |
| `codebase_files/KEY` | `INVALID_PARAMS`, `document_id` | `a code file row holds no text. Its text is in codebase_chunks, one row for each chunk, found by file_key` |
| `size` outside the limits | `INVALID_PARAMS`, `size` | `a part is 1024 to 262144 bytes` |
| `offset` over the total | `INVALID_PARAMS`, `offset` | `{id} holds {total} bytes of text, and {offset} is past the end` |
| `offset` inside a character | `INVALID_PARAMS`, `offset` | `{offset} is inside a character of {id}. The next value of a reply is always the start of one` |
| The row holds no text | `INVALID_PARAMS`, `document_id` | `{id} holds no stored text` |
| No such row | `NOT_FOUND` | `document not found: documents/{key}` |

A text over 2 MiB is not a refusal. The caller gets its first part, the total and `next`.

- [ ] **Step 1: Write the failing local tests** in `dispatch.rs`, with `cursor_mock::{Mock, Reply}` as at `:8338`:

- `db_text_has_its_wire_name_and_tier`: `{"command":"db.text","params":{"document_id":"documents/a"}}` parses, and the tier is `Agent`. An added `path` field is refused.
- `db_text_asks_the_server_to_cut`: the one `POST cursor` body has `memoryLimit` 268435456, `batchSize` 1, and bind values `documents/a`, 0 and 32768. Its query holds `SUBSTRING_BYTES` and does not return `row.full_text` alone. It fails if the handler fetches the whole text.
- `a_reply_over_the_limit_is_refused_while_it_is_read`: the mock answers with 3 MiB. The result is an error, not a text.
- `a_bad_id_or_size_sends_nothing`: `a`, `chunks/a`, `documents/a/b`, `documents/`, `codebase_files/a`, and sizes 1023 and 262145. Each has the text above, and the mock saw no request.
- `the_reply_has_exactly_these_fields`: the key set is the six names. The mock's row is `{"found":true,"held":true,"total":5,"part":"hello","hash":"h"}`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-core --lib db_text`
Expected: a compile error.

- [ ] **Step 3: Write the command and the handler.** Choose the profile by name, for the reason at `dispatch.rs:1890`.

- [ ] **Step 4: Write the database tests** in `tests/document_text.rs`, each in `with_temp_db` through `dispatch()`:

- `parts_join_to_the_stored_text`: a text of 200,000 bytes that mixes 1, 2, 3 and 4 byte characters, read at sizes 1024, 1025, 1026 and 1027. The parts join to the text byte for byte, and each `offset` equals the `next` before it.
- `a_text_over_the_reply_limit_is_read_whole`: 3 MiB at size 262,144. `total_bytes` is the Rust `len()`.
- `an_offset_inside_a_character_is_refused` and `an_offset_past_the_end_is_refused`, with their exact texts.
- `the_end_is_an_empty_part`: the offset equals the total.
- `an_empty_text_and_no_text_differ`: `""` gives a total of 0. A row with no `full_text` is refused.
- `a_chunk_position_is_a_text_position`: seed a chunk with `start_char` and `end_char`. `db.text` at that start begins with the chunk's text.

- [ ] **Step 5: Run**

Run: `cargo test -p hades-core --lib db_text`, then `cargo test -p hades-core --test document_text --no-run`, then the gates.
Expected: all pass, and the target compiles.

- [ ] **Step 6: Commit** with the message `Add db.text, a stored text in parts (g10 step 1)`.

---

### Task 2: The MCP tool `db_text`

A reviewer can accept this alone: any MCP client reads a long document whole. Waits on Task 1. Uses no Assumes row.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (args near `:1105`, the tool after `db_get`, the assert near `:1438`, the instructions at `:1951`, the counts and the name list near `:3223`, `:3243`, `:3602`)
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs` (counts at `:399`, `:474`, `:489`), `crates/hades-cli/src/commands/testdata/mcp_tools_list.json`, `crates/hades-cli/tests/codebase_lifecycle.rs`
- Modify: `docs/model-operation-vocabulary.md:38-59`, `docs/mcp-deployment.md:16`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `DaemonCommand::DbText`, `MAX_TEXT_PART`.
- Produces: the tool `db_text` with `db`, `document_id`, `offset` and `size`. It answers through `run`, like `db_get`.

The description:

> Read a document's stored text in parts. `document_id` has the form documents/KEY. `offset` and `size` count bytes: offset 0 and size 32768 by default, and a size from 1024 to 262144. Returns document_id, content_hash, total_bytes, offset, next and text. `next` is the offset of the following part, and null at the end. The parts in order join to the whole text, whatever its length. A part ends between characters, so it can be up to 3 bytes under `size`. 32768 bytes of English is roughly 8,000 tokens. A chunk's start_char and end_char are positions in the same text. content_hash names the file version the text came from: two parts with different hashes come from two readings. A code file row holds no text, and codebase_chunks holds it in pieces.

The argument texts are `The document's id, such as documents/lake_report`, `First byte of the part. 0 when absent` and `Longest part in bytes, 1024 to 262144. 32768 when absent`.

The server instructions gain one sentence: `db_text reads a document's whole text in parts, and db_get leaves that field out of its default reply.`

**The size.** The endpoint's limit is measured on the serialized result (`bound_response`, `:97`), where the envelope is JSON inside a JSON string. The worst text byte is a control character, and it becomes 7 bytes. So:

```rust
const _: () = assert!(
    hades_core::dispatch::MAX_TEXT_PART as usize * 7 + 64 * 1024 <= MAX_RESPONSE,
    "db_text's largest part could pass the reply limit"
);
```

The tool count goes up by one from whatever the branch holds. It is 26 at `b07919b`. Read the number when the task starts, because s44, s47, s48 and g8 all change it.

- [ ] **Step 1: Write the failing tests**

- `db_text_reaches_the_dispatcher_with_its_three_values` in `mcp_protocol_tests.rs`: the recorded command is `db.text` with the id, offset 5 and size 2048. A call with only the id sends neither number.
- `the_worst_part_fits_the_reply` in `mcp_server.rs`: a `DaemonResponse` with a text of 262,144 bytes of `\u{1}` goes through `envelope_result` and is not an error. It fails if the part limit or the envelope grows.
- Extend the list `the_new_refusals_read_as_a_catalog` reads with every text of Task 1's table.
- Extend the name list, the counts and the fixture.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-cli --bin hades db_text`
Expected: a compile error.

- [ ] **Step 3: Write the tool and the documents.** In the coverage table, the `documents, codebase_files` row gains `db_text` for `documents`.

- [ ] **Step 4: Add the wall block** in `account_wall_over_mcp` (`codebase_lifecycle.rs:812`). Seed `documents/wall_text` in alpha's database through alpha's own client, with the marker text `alpha keeps this`. Then:

- alpha's `db_text` gives the marker.
- beta's `db_text` with `db` set to alpha's database is refused with `database '{alpha}' is not held for this client (held: {beta})`.
- beta's `db_text` for the same id with no `db` is an error, because it reads beta's own database.
- No result beta received holds the marker. This fails if the tool goes around `call`.

- [ ] **Step 5: Run the gates.** Then `cargo test -p hades-cli --test codebase_lifecycle --no-run`.
Expected: all pass. The wall test runs in CI, in the job that passes `--accounts`.

- [ ] **Step 6: Commit** with the message `Offer db_text over MCP (g10 step 1)`.

---

### Task 3: A figure keeps its offset, and figures get an index

A reviewer can accept this alone: `db_lookup` lists a document's figures, and a new row says where each one sits. Waits on nothing. Uses row B5, which is on this branch.

**Files:**
- Modify: `crates/hades-core/src/figures.rs:290`, `config/schemas/home.yaml`, `config/schemas/codebase.yaml`
- Modify: `crates/hades-core/src/schema_apply.rs` (tests), `crates/hades-core/tests/figures_db.rs`, `tests/document_text.rs`
- Modify: `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `CHANGELOG.md`

**Interfaces:**
- Produces: `figures.text_offset`, an integer count of bytes in `full_text`. It is absent when the extractor gave -1, and absent on a row of kind `file`.
- Produces: in both schema files, after `embeddings`:

```yaml
  - name: figures
    type: document
    lookup_fields: [parent_key]
```

`figures` is an old collection. The document ingest creates it (`crates/hades-cli/src/commands/ingest.rs:117`) and `CollectionProfile` names it. So no collection list in the code, the purge or the tests gains an entry. Only the two schema files name it anew. `figure_embeddings` stays undeclared, because nothing looks it up by field.

A database that exists gets the index when its schema file is applied again with `--force`. `apply` runs `ensure_collection` and `ensure_lookup_index` for each declared collection (`schema_apply.rs:575-600`). That answers one open point of the design.

- [ ] **Step 1: Write the failing tests**

- In `document_figure_rows_number_stored_figures_and_link_passages` (`figures.rs:1781`): `rows[0].0["text_offset"]` is 12 and `rows[1].0["text_offset"]` is 3.
- In `a_figure_with_an_unknown_offset_has_no_chunk_key`: `text_offset` is absent.
- `both_schema_files_index_figures_by_document` in `schema_apply.rs`: in each file `figures` has `lookup_fields` equal to `["parent_key"]`.
- In `a_pdf_figure_is_stored_and_linked_to_its_passage` (`figures_db.rs`): the stored offset is 6, and `PDF_TEXT[6..]` starts with `<!-- image -->`.
- `figures_are_listed_by_document` in `document_text.rs`: create `figures` with one row and no index, apply `codebase.yaml` with force, then `db.lookup` on `parent_key` gives the row. It fails without the schema change, because `db.lookup` refuses a field with no index.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-core --lib -- figure schema_file`
Expected: the first and third fail on their asserts.

- [ ] **Step 3: Write the change.** Then fix any test that counts the collections of a schema file. `tests/home_map.rs` and `tests/common/profiled_provider.rs:145` apply these files.

- [ ] **Step 4: Run the gates**, and `--no-run` for `figures_db`, `document_text` and `home_map`.
Expected: all pass.

- [ ] **Step 5: Commit** with the message `Keep a figure's place in the text and index figures by document (g10 step 1)`.

---

### Task 4: The text model of the page

A reviewer can accept this alone: a pure script turns text parts into styled blocks and finds any byte position. Waits on nothing. Uses no Assumes row. All local, in Node.

**Files:**
- Create: `crates/hades-frontend/web/doc-text.js`, `web/tests/doc-text.test.cjs`
- Modify: `.github/workflows/ci.yml:95-101` (one line)

**Interfaces:**
- Produces, on `window.hadesDocText` in the page and on `module.exports` in Node:

```js
// A block is {kind, text, start, end, level}. start and end are bytes in the stored text.
// kind: "heading", "fence", "list", "quote", "table", "image", "text", "blank".
class TextModel {
  push(text)            // the next part. Returns the blocks that are now complete.
  finish()              // the last blocks.
  blocks                // all blocks, in order
  outline()             // [{level, title, start}] from the heading blocks
  locate(byte)          // {block, unit}: block index and UTF-16 position, or null
}
```

The decisions:

- Blocks are contiguous. The text of all blocks, joined, is the stored text, line ends included.
- A line that is cut by a part's end waits for the next part. A block passes 64 KiB only when one line does, and then it is cut between characters. So one huge line does not become one huge element.
- A heading is a line of 1 to 6 `#` and a space, outside a fence. A fence opens with three or more backticks or tildes, and closes with at least as many of the same.
- An `<!-- image -->` line is a block of its own, so a figure can be put before it.
- A byte position is found by a binary search over blocks, then by counting UTF-8 lengths inside one block.

- [ ] **Step 1: Write the failing tests**

- `the blocks join to the stored text`: a text with every kind, `\r\n`, tabs, a NUL, a 4-byte character and no last line end.
- `the parts can be cut anywhere`: the same text pushed whole, and in pieces of 1, 7 and 1,000 characters, gives equal blocks.
- `a hash line inside a fence is not a heading`.
- `the outline gives each heading its byte`: the stored bytes at each `start` begin with `#`.
- `a byte is found behind characters of every width`: for each character start in a mixed text, `locate` gives the block and unit that encode back to that byte.
- `a long line is cut into small blocks`: a line of 1 MiB gives blocks of at most 64 KiB, and they still join.
- `three MiB take less than two seconds`.

- [ ] **Step 2: See them fail**

Run: `node crates/hades-frontend/web/tests/doc-text.test.cjs`
Expected: the module is not found.

- [ ] **Step 3: Write the script. Step 4: Run it again.** Expected: 7 pass.

- [ ] **Step 5: Commit** with the message `Split a stored text into blocks with byte positions (g10 step 1)`.

---

### Task 5: The original file from the user's disk

A reviewer can accept this alone: one function opens a file below a folder, and gives its bytes only when the hash fits. Waits on nothing. Uses row C2: if s48 is merged, the two dependencies are there.

**Files:**
- Create: `crates/hades-frontend/src/original.rs`
- Modify: `crates/hades-frontend/src/main.rs` (one `mod` line), `crates/hades-frontend/Cargo.toml` and the root `Cargo.toml` (`rustix` with `fs`, `sha2`, `tempfile` for tests, each only if absent)

**Interfaces:**
- Produces:

```rust
pub const MAX_ORIGINAL: u64 = 256 * 1024 * 1024;
#[derive(Debug, PartialEq)]
pub enum Refusal { Path, Missing, NotAFile, TooLarge, Changed, NoHash, Format }
pub struct Original { pub content_type: &'static str, pub len: u64, /* the open file */ }
/// Blocking. The caller runs it in `spawn_blocking`.
pub fn open(root: &Path, relative: &str, want_hash: Option<&str>) -> Result<Original, Refusal>;
impl Original {
    /// Reads the open file again, hashes it again, and ends with an error if it changed.
    pub fn into_body(self) -> axum::body::Body;
}
```

The module carries `#![allow(dead_code)]` with the comment "used from Task 9 on (g10 step 1)". Task 9 removes it.

The order of the checks: the text of the path, the format, the open, the size, the hash.

- The path is relative and not empty. It has no `..`, no `.`, no empty part and no NUL.
- The format comes from the extension, in this closed table: `pdf`, `png`, `jpg` and `jpeg`, `gif`, `webp`. SVG and HTML are not in it, because both can hold script.
- The file is opened one folder at a time from the root with `openat` and `NOFOLLOW`. So a link anywhere below the root is refused, and a folder swapped during the open cannot lead outside. The last open also has `NONBLOCK`, so a pipe does not hang.
- The size is read from the open file before any byte. The hash is computed in 64 KiB pieces. No whole file is held.
- The body is read from the same open file, one 64 KiB piece at a time. It stops after `len` bytes.

- [ ] **Step 1: Write the failing tests**, each in a temporary folder:

- `a_file_with_the_right_hash_is_served`: the body equals the bytes, and the type is `application/pdf`.
- `a_changed_file_is_refused` and `a_document_with_no_hash_is_refused`.
- `a_path_that_leaves_the_root_is_refused`: `/etc/x.pdf`, `../x.pdf`, `a/../../x.pdf`, `a//x.pdf`, `""`.
- `a_link_is_refused_even_inside_the_root`: a linked file and a linked folder.
- `a_pipe_and_a_folder_are_not_files`: both named `x.pdf`, and the call returns within a second.
- `a_file_over_the_limit_is_refused_before_it_is_read`: a sparse file of the limit plus one byte.
- `another_format_is_refused_without_an_open`: `x.svg` that does not exist gives `Format`, not `Missing`.
- `a_file_changed_after_the_check_breaks_the_body`: open, overwrite in place with the same length, then read. The body ends with an error.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-frontend --bin hades-viewer original::`
Expected: a compile error.

- [ ] **Step 3: Write it. Step 4: Run the tests and the gates.** Expected: 8 pass.

- [ ] **Step 5: Commit** with the message `Read an original file only when its hash fits (g10 step 1)`.

---

### Task 6: The viewer's calls for a document (waits on s44, Tasks 5 and 7)

A reviewer can accept this alone: the viewer asks for a document, its text, its figures and a passage, and the JSON files pin each call. Uses rows A1, A2 and A3.

**Files:**
- Modify: `crates/hades-core/testdata/viewer/calls.json`, `crates/hades-core/tests/viewer_replies.rs`, `crates/hades-frontend/src/calls.rs`
- Create: `testdata/viewer/replies/doc.json`, `doc_text.json`, `doc_figures.json`, `doc_passage.json`

**Interfaces:**
- Consumes: `Calls<E>`, `CallError`, the tool of Task 2, the index of Task 3.
- Produces, on `Calls<E>`:

```rust
pub async fn doc(&self, key: &str) -> Result<Doc, CallError>;
pub async fn doc_text(&self, key: &str, offset: u64) -> Result<TextPart, CallError>;
pub async fn doc_figures(&self, key: &str) -> Result<Vec<Figure>, CallError>;
pub async fn doc_passage(&self, key: &str, index: u32) -> Result<Span, CallError>;
pub struct Doc { pub id: String, pub title: Option<String>, pub read_at: Option<String>, pub content_hash: Option<String> }
pub struct TextPart { pub content_hash: Option<String>, pub total_bytes: u64, pub offset: u64, pub next: Option<u64>, pub text: String }
pub struct Figure { pub key: String, pub kind: String, pub index: u32, pub page_no: Option<u32>, pub caption: Option<String>, pub text_offset: Option<u64>, pub chunk_key: Option<String>, pub width: Option<u32>, pub height: Option<u32> }
pub struct Span { pub start: u64, pub end: u64 }
```

The new entries of `calls.json`:

| `name` | `tool` | `arguments` |
|---|---|---|
| `doc` | `db_get` | `{"collection":"documents","key":"paper_a","fields":["_id","title","ingested_at","content_hash"]}` |
| `doc_text` | `db_text` | `{"document_id":"documents/paper_a","offset":0,"size":262144}` |
| `doc_figures` | `db_lookup` | `{"collection":"figures","field":"parent_key","value":"paper_a","limit":100,"fields":["_key","kind","index","page_no","caption","text_offset","chunk_key","width","height"]}` |
| `doc_passage` | `db_get` | `{"collection":"chunks","key":"paper_a_chunk_0","fields":["parent_key","start_char","end_char"]}` |

The decisions:

- 100 figures is the most a document can have (`MAX_DOCUMENT_FIGURES`, `figures.rs:181`). They are sorted by `index`.
- A passage is read by its key and not by s44's lookup. That lookup stops at 1,000 chunks, so a hit deep in a long document would not be found. A row whose `parent_key` is another document is `NOT_FOUND`.
- `doc_figures` treats a refusal for a missing index or collection as an error with the endpoint's text. The page then shows the text without figures.
- A document key passes the id check of s44 before any call.

- [ ] **Step 1: Extend the fixtures and see `every_viewer_call_reaches_dispatch_as_written`, `the_calls_are_the_fixture` and `every_reply_file_is_read` fail.**

Run: `cargo test -p hades-frontend --bin hades-viewer calls::`

- [ ] **Step 2: Add the tests**

- `the_viewers_chunk_key_is_the_ingest_key` in `mcp_protocol_tests.rs`: the fixture's key equals `hades_core::db::keys::chunk_key("paper_a", 0)`.
- `a_passage_of_another_document_is_not_found` in `calls::tests`.
- `figures_come_back_in_order_and_may_lack_a_place` in `calls::tests`.
- In `viewer_replies.rs`, the seed gains `full_text`, `content_hash` and one figure. `the_reply_has_the_shape_of_its_file` then covers four more files in CI.

- [ ] **Step 3: Write the methods. Step 4: Run the gates.** Expected: all pass.

- [ ] **Step 5: Commit** with the message `Ask for a document, its text and its figures (g10 step 1)`.

---

### Task 7: The page `/doc` with text and outline (waits on s44, Tasks 6, 8 and 9)

A reviewer can accept this alone: a hit opens at its passage, an outline entry jumps, and a text of 3 MiB opens. Uses rows A3, A4, A5 and A6.

**Files:**
- Create: `crates/hades-frontend/web/doc.html`, `doc.js`, `doc.css`, `web/tests/doc-page.test.cjs`
- Modify: `crates/hades-frontend/src/server.rs`, `web/viewer.js`, `web/workspace.js`, `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: Task 4's `TextModel`, Task 6's methods.
- Produces the routes, all GET and all behind `guard`:

| Route | Gives |
|---|---|
| `/doc` | `doc.html` |
| `/doc.js`, `/doc-text.js`, `/doc.css` | the static files |
| `/api/doc?doc=KEY` | `Doc` |
| `/api/doc/text?doc=KEY&offset=N` | `TextPart` |
| `/api/doc/passage?doc=KEY&chunk=N` | `Span` |

- Produces the address `/doc?db=NAME&doc=KEY`, with `&chunk=N` for a passage.

**What the page does.**

1. It asks `/api/doc`, then the text from offset 0, one part after the other, and follows `next`. A part is drawn when it arrives. There is no limit on the number of parts. A line shows `{n} of {total} KB` while it loads.
2. Each part must carry the `content_hash` and `total_bytes` of the first. If one differs, the page drops all it has and starts over once. The second time it stops and says `This document is being read again. Reload the page in a moment.`
3. With `chunk`, it asks for the span, and scrolls when the block with that start is drawn. The passage gets a background. Nothing is added to the text.
4. The outline is built from the headings. A click scrolls to the block and puts the focus on it.
5. Each block is one element with one text node and `white-space: pre-wrap`. `content-visibility: auto` keeps a long text quick. Style sheets add no `content` to a block.
6. The top line shows the database, the title or the key, the read date, and the first 8 characters of the hash.
7. In the graph page, a document hit opens `/doc` at its chunk. A document node gets the link `Open the document`. A code hit works as before.

- [ ] **Step 1: Write the failing tests**

In `server::tests`: add the three `/api/` routes to `the_api_routes_are_exactly_these`, and the seven new paths to `no_route_runs_without_the_cookie`. Add `a_text_part_of_the_largest_size_reaches_the_page`: 262,144 bytes of quotes come back equal.

In `doc-page.test.cjs`, with the loader of `viewer-start.test.cjs` and a recording `fetch`:

- `a text of 3 MiB opens`: 12 parts and 12 requests, in order. The joined text nodes of the blocks equal the stored text.
- `a hit opens at its passage`: `chunk=7` gives one passage request, and `scrollIntoView` runs on the block that holds the span's start.
- `an outline entry jumps to its heading`.
- `a document read again while it loads starts over once`: the hash changes at part 2, then at part 2 again. The page shows the sentence above and no text of the first reading.
- `a title and a text with markup stay text`: `<img src=x onerror=alert(1)>` adds no `img` element.
- `every request names its database`.
- `a refusal shows its text`.

In `viewer-start.test.cjs`: `a document hit links to its passage`, and the link is `/doc?db=laptop_kb&doc=paper_a&chunk=7`.

- [ ] **Step 2: See them fail**

Run: `node crates/hades-frontend/web/tests/doc-page.test.cjs`
Expected: `doc.js` is not found.

- [ ] **Step 3: Write the page and the routes. Step 4: Run every Node test and the gates.** Expected: all pass.

- [ ] **Step 5: Commit** with the message `Open a stored document at its passage (g10 step 1)`.

---

### Task 8: Figures in place, and the graph column (waits on s44 and Task 3)

A reviewer can accept this alone: each figure is drawn at its mark, a refusal reads as a caption with a reason, and the column links onward. Uses rows A1 to A6 and B4. Rows C1, D2 and D4 matter only on a real host.

**Files:**
- Modify: `crates/hades-frontend/src/mcp_client.rs`, `calls.rs`, `server.rs`, `web/doc.js`, `doc.css`, `web/tests/doc-page.test.cjs`
- Modify: `crates/hades-core/testdata/viewer/calls.json` (`figure`: `db_figure` with `{"figure_key":"paper_a_fig_0"}`)

**Interfaces:**
- Produces:

```rust
pub struct Picture { pub mime_type: String, pub bytes: Vec<u8> }
// McpClient, and the trait Endpoint
fn call_with_image(&self, tool: &'static str, arguments: Value)
    -> impl Future<Output = Result<(Value, Option<Picture>), ToolError>> + Send;
// Calls<E>
pub async fn figure(&self, key: &str) -> Result<Picture, CallError>;
```

- Produces `/api/doc/figures?doc=KEY` as JSON, and `/api/figure?key=KEY` as the raw JPEG. Only `image/jpeg` is accepted from the endpoint. The 4 MiB limit of the client holds, and the endpoint's own is 2 MiB.

**Where a figure goes.** With a `text_offset`, before the block that holds that byte. Without one, after the block that holds the end of its passage, which is had from `/api/doc/passage`. With neither, at the end. A row of kind `file` is the whole document, so it goes at the top.

**How it loads.** The page fetches a picture with `api`'s header when its box comes within one screen of view. An `<img src>` cannot send the header. The answer becomes a blob address, which is given back when the page closes. At most two pictures load at once, so two of the four call slots stay free. The box has its size from `width` and `height`, so the text does not jump.

**A refusal.** The box shows the caption, `page {n}` and the endpoint's text, such as `changed: ...`. `VIEWER_BUSY` is tried again up to three times, one second apart.

**The graph column.** `IN THE GRAPH` shows the folder (Task 9 fills it), linked notes, linked documents, and the link `Open in the graph`, which is `/?db=NAME&node=documents/KEY`. The page asks `/api/neighbors` for `home_map` and for `notes`, each only when `/api/start` lists it. A neighbor in `documents` is a linked document and links to `/doc`. A neighbor in `home_files` or `home_folders` is left out, because the folder line says it. Any other is a linked note. `notes` is a graph of g8. Until it exists the list says `No links yet.`

- [ ] **Step 1: Write the failing tests**

- `the_image_block_is_kept` in `mcp_client::tests`: a result with a text block and an image block gives both. `call` on the same result still gives the data alone.
- `a_picture_that_is_not_a_jpeg_is_refused` in `calls::tests`.
- `the_figure_route_gives_the_bytes` in `server::tests`: the type is `image/jpeg`. Both routes join the two list tests.
- In `doc-page.test.cjs`: `a figure stands at its mark`, `a figure with no place stands after its passage`, `a refused figure shows caption, page and reason`, `no more than two pictures load at once`, `figures add nothing to the text` (the joined blocks still equal the stored text), `only listed graphs are asked`, `a linked document opens its page`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-frontend --bin hades-viewer image`
Expected: a compile error.

- [ ] **Step 3: Write it. Step 4: Run every Node test and the gates.** Expected: all pass.

- [ ] **Step 5: Commit** with the message `Draw figures in place and link the document onward (g10 step 1)`.

---

### Task 9: The path, the drift notice and the Original pane (waits on s44, s47, s48 and s49)

A reviewer can accept this alone: the page says where the file is, says when it changed, and shows it beside the text. Uses rows A1, A3, A4, A5, A7, B1, B2, B3, D1 and D3. Its proof is local, with a fake endpoint and a temporary folder.

**Files:**
- Modify: `crates/hades-frontend/src/calls.rs`, `server.rs`, `main.rs`, `original.rs`, `web/doc.html`, `doc.js`, `doc.css`, `web/tests/doc-page.test.cjs`
- Modify: `crates/hades-core/testdata/viewer/calls.json` and `replies/` (`doc_place_row`, `doc_place`)

**Interfaces:**
- Consumes: `original::open`, `map::home_root`.
- Produces:

```rust
pub async fn place(&self, key: &str) -> Result<Option<Place>, CallError>;
pub struct Place { pub path: String, pub state: String }
pub fn router<E: Endpoint>(calls: Arc<Calls<E>>, access: Arc<Access>, home: Option<Arc<Path>>) -> Router;
```

- Produces the flag `--root` on `serve`, resolved by `home_root` as `hades-viewer map` does. If s45 has added a parameter to `router`, `home` goes after it.
- Produces the routes `/api/doc/place?doc=KEY`, `/api/original?doc=KEY`, `/vendor/pdf.mjs` and `/vendor/pdf.worker.mjs`.

**The place.** `db_get` on `home_files/KEY` with the fields `parent` and `name`. Then `home_list` with `{"folder": parent, "kind": "file", "name": name, "limit": 2000}`. The row with `_key` equal to KEY carries `path` and `state`. The name filter matches a part of a name, so other rows can come first. It reads at most 5 pages. No row is `None`, which is the normal case for a document that did not come from the map. A document with no place still opens.

**The original.** The route takes a document key and never a path. It gets the place and the document's `content_hash` itself, then calls `original::open` in `spawn_blocking`. Two originals at once, and a third gets `VIEWER_BUSY`. The body is a stream and not JSON, so `BoundedJson` does not apply. Its bound is `MAX_ORIGINAL`, 256 MiB, checked before the first byte.

| Case | Status and `code` | The pane says |
|---|---|---|
| No place, or no such file | 404 `ORIGINAL_MISSING` | `The original file is not on this machine.` |
| `Changed` | 422 `ORIGINAL_CHANGED` | `This file changed on this machine since it was read.` |
| `NoHash` | 422 `ORIGINAL_NO_HASH` | `This document holds no hash, so the file cannot be compared with it.` |
| `Format` | 415 `ORIGINAL_FORMAT` | `This format is not shown here. The file is {path}.` |
| `TooLarge` | 413 `ORIGINAL_TOO_LARGE` | `This file is over 256 MiB. The file is {path}.` |
| `Path`, `NotAFile` | 403 `ORIGINAL_REFUSED` | `This file is not served.` |

**The page.** The header line gains the path. The folder line of the graph column is the path without the name. `[Text] [Original] [Side by side]` switch the panes, and the original is fetched only when a person asks for it. A PDF is drawn on canvas, page by page as it comes into view, with `isEvalSupported: false` as in `web/reading.js:218-235`. An image is shown from a blob. When `state` is `drifted`, the notice reads: `This file changed on this machine after it was read on 2026-12-20. This is the text as it was read.` with the date from `read_at`. For `gone` it reads: `This file is no longer on this machine. This is the text as it was read.`

- [ ] **Step 1: Write the failing tests**

In `calls::tests`: `the_place_is_the_row_with_the_documents_key` (three names that contain each other), `the_place_is_found_on_the_second_page`, `the_place_stops_after_five_pages`, `a_document_outside_the_map_has_no_place`.

In `server::tests`, over a temporary folder:

- `the_original_route_serves_the_file_and_no_path_from_the_page`: an added `path=/etc/passwd` changes nothing.
- `each_original_refusal_has_its_code`: the table above.
- `a_place_with_dots_from_the_endpoint_is_refused`: the fake endpoint names `../x.pdf`. The answer is 403.
- `the_original_goes_to_the_page_only`: the endpoint recorded no call that holds a byte or a hash of the file.
- `serve_without_a_home_folder_still_opens_documents`: `home` is `None`, and the original is 404.
- The two list tests gain the four paths.

In `doc-page.test.cjs`: `a drifted file shows its notice and date`, `a current file shows none`, `the original is asked for only on a click`, `each refusal of the original has its sentence`.

- [ ] **Step 2: See them fail**

Run: `cargo test -p hades-frontend --bin hades-viewer place`
Expected: a compile error.

- [ ] **Step 3: Write it,** and remove the `allow(dead_code)` line in `original.rs`.

- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.

- [ ] **Step 5: Commit** with the message `Show the original file beside the stored text (g10 step 1)`.

---

### Task 10: The whole check, and the documents (waits on Tasks 1 to 9 and s44, Task 10)

A reviewer can accept this alone: the real program passes the hub's check against a fake endpoint, and a browser script repeats it by hand. Uses row A8.

**Files:**
- Modify: `crates/hades-frontend/tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs`
- Create: `crates/hades-frontend/web/tests/browser-doc.cjs`
- Modify: `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `docs/model-operation-vocabulary.md`, `CHANGELOG.md`

**How each part of the hub's check is proved**

| The check | With no person | By a person |
|---|---|---|
| A hit opens at its passage | Task 6, `the_viewers_chunk_key_is_the_ingest_key`. Task 7, `a hit opens at its passage` | It looks right in a real browser |
| An outline entry jumps | Task 7, `an outline entry jumps to its heading` | The same |
| A text over 2 MiB opens | Task 1 in CI, Task 7, and `a_document_of_3_mib_opens` here | One real long document on the real backend |
| Figures in place | Tasks 3 and 8 | A real figure from a mapped file |
| The original beside the text | Tasks 5 and 9 | A real PDF drawn under the policy header |

- [ ] **Step 1: Write the tests** in `viewer_without_hades.rs`:

- `a_document_of_3_mib_opens`: the fake endpoint cuts a generated text as `db_text` does. The test follows `next` over `/api/doc/text` and gets the text back whole.
- `the_original_comes_from_the_given_root`: `--root` is a temporary folder with one file whose hash the fake document holds.
- Extend `no_secret_leaves_the_process` with every new route. Extend its asset list with the new files.

Run: `cargo test -p hades-frontend --test viewer_without_hades`
Expected: all pass. To see that the first can fail, make `doc_text` ignore `offset` by an edit, run, and edit it back.

- [ ] **Step 2: Write `browser-doc.cjs`** on the pattern of `browser-smoke.cjs`, with `page.route` fixtures. It checks five things: the hit's passage is in view, an outline click moves the heading into view, a 3 MiB text reaches its last line, a figure is drawn at its mark, and a small PDF puts pixels on a canvas. It fails on any console error that names the content policy. CI installs no Playwright, so a person or an agent runs it on a build machine that has it. If it was not run, the pull request says so.

- [ ] **Step 3: Write the documents.** `frontend-workspace.md` gains "Read a document": the address, the three panes, the notice, `--root`, and which formats the pane shows. `viewer-limits.md` gains 256 KiB for a part, 100 figures, two pictures at once, two originals at once and 256 MiB for an original.

- [ ] **Step 4: Prove the crate still stands alone**

Run: `cargo tree -p hades-frontend -e normal,build,dev --prefix none`
Expected: the only line that starts with `hades-` is `hades-frontend`.

- [ ] **Step 5: Run every gate, all Node tests and the script tests.** Expected: all pass.

- [ ] **Step 6: Commit** with the message `Prove the document view end to end, and document it (g10 step 1)`.

---

## After the last task

These need a real host and a person. They belong to the owner's check after s50:

1. Apply the schema file again with `--force` on each database that existed before, so `figures` gets its index.
2. Open a search hit, an outline entry, a figure and a PDF original in a real browser.
3. Open one real document with more than 2 MiB of text, and look at how long it takes.

A document read before Task 3 keeps figures with no offset until it is read again.

## Calls of mine

1. **A part is at most 256 KiB, and 32 KiB by default.** The largest is set by the worst text, which grows sevenfold in the reply. The default is set by what a part costs an agent.
2. **ArangoDB cuts the text.** The other way reads the whole text into our process for each part.
3. **`db_text` reads `documents` only.** A code file row holds no text of its own.
4. **The original is served only for PDF and four image formats, up to 256 MiB.** The design says "an image is shown as it is". SVG is left out because it can hold script.
5. **A link is refused anywhere below the home folder,** also one that stays inside. The map does not follow links, so no mapped file is behind one.
6. **A passage is read by its key.** The viewer copies the key rule, and a test against the core pins it.
7. **The page loads the whole text in order.** So the outline is complete and a jump always lands. A hit near the end of a very long text waits for the parts before it.
8. **A changed hash in the middle starts the load over once.**
9. **`figures` goes into both schema files.** Section 5.2 of the design names `home.yaml` and its section 9 names both. A test forces the two to match.
10. **The PDF is drawn without a text layer.** The stored text is beside it, and it is what highlights will use.

## Decisions for the owner

None. The design ruled on every choice that changes what is built.

## Notes for the pull request

- `CLAUDE.md` has no line on `db_text` or on the document page. Its `hades-frontend` bullet is already stale after s44.
- The tool count goes up by one. The number depends on which steps are merged.
- `db_lookup` reads its rows through `query::query`, which has no byte limit, and the reply limit comes after. That is older than this change. The figure list asks for 100 rows of small fields.
- The `notes` graph is g8's. The linked notes stay empty until it exists.

## Not verified

- Nothing was built and no test was run for this plan. Claims about the code come from reading it at `b07919b`.
- `SUBSTRING_BYTES` and `TO_HEX` on the server version in use. The ArangoDB manual describes both and names no first version. The byte count by hex for text beyond ASCII is my reading of it. Task 1's tests settle both in CI.
- The memory and time ArangoDB takes to cut a text near 16 MiB. 256 MiB is an estimate.
- That PDF.js draws every PDF under the viewer's policy header. A PDF with JPEG 2000 images may need WebAssembly, which the policy refuses.
- That the s49 plan keeps rows D1 to D4. It did not exist when this was written.

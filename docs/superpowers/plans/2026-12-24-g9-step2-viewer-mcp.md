# g9 Step 2: The Viewer on MCP, and the Codex Chat Removed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hades-viewer serve` runs on the user's own machine with no `hades` binary, and reads the user's one database through the MCP endpoint. The Codex chat is gone from the code, the tests and the documents.

**Architecture:** The viewer process holds one `McpClient` with the person's identity folder. The browser page calls fixed `/api/...` routes on loopback. Each route makes one or two fixed tool calls with checked arguments. A cookie from a one-time link guards every route. The Codex removal comes first and stands alone, so it can be reviewed before any MCP work exists. JSON fixture files are the contract between `hades-frontend` and the endpoint. Both sides test against them, and `hades-frontend` ends with no dependency on another HADES crate.

**Tech Stack:** Rust 2024, axum 0.8, tokio, clap 4, serde_json, `rand`, and the client crates that g13 step 1 adds (reqwest, rustls). Tests use `rcgen`, `tokio-rustls`, `hyper` and `tempfile`. The page is plain JavaScript with the vendored graph libraries. Its tests run on Node with no package.

**Spec:** `docs/superpowers/specs/2026-12-24-g9-frontend-mcp-design.md`, sections 5.1, 5.2, 5.4, 5.6 and 5.7, the viewer and Codex checks in section 8, and build step 2 in section 9. The owner approved it on 2026-12-24. It is on branch `docs/g9-frontend-mcp-design`, and not in this worktree.

**Not in this plan:** the hooks and the review list (s45). The deploy, and the removal of the viewer unit from the backend host (s46). A document view, and any reading action on MCP (g10). A whole-graph view (g11). The MCP client itself (g13 step 1) and its client certificate (g9 step 1, Task 8).

## Before the first task

Line numbers in this plan are from commit `4c2ab23`, which is part way through g13 step 1. Tasks 6 to 10 of that plan and all of g9 step 1 are not on this branch yet.

| Tasks | What they are | What they need |
|---|---|---|
| 1 to 3 | The Codex removal | Nothing. They can be built today. |
| 4 | Reading calls name a database | Nothing. It can be built today. |
| 5 | The JSON contract of the viewer's calls | Nothing. It can be built today. |
| 6 | The link, the cookie and the gates | Nothing. It can be built today. |
| 7 | The viewer's calls over the client | **Waits on** g13 step 1, Task 7 (`mcp_client.rs`) |
| 8, 9 | The server and the page move to MCP | **Wait on** g13 step 1, Tasks 7 to 9 |
| 10 | The whole check, and the documents | **Waits on** g9 step 1, Task 8 (the `client_identity` seam) |

The page does not work between Task 8 and Task 9. Both land in one pull request.

**The viewer on the backend host.** The new `hades-viewer` cannot run the present `deploy/systemd/hades-viewer.service`. That unit passes `--hades-bin`, `--reading-socket` and other flags that Task 8 removes. A merge changes nothing on that host, because a merge installs nothing. The viewer binary already installed there keeps working with a new daemon. It uses `hades` commands and daemon commands that this plan keeps. It loses only its Chat tab, which has had no working connection since s11 (`docs/guided-reading.md:31-36`). So until s46, the operator does not install the new `hades-viewer` on the backend host. Task 10 writes that into `deploy/systemd/README.md`. An operator who does install it there loses the graph page and the reading desk on that host until s46.

## Assumes from the step before

The controller checks each row against the finished branches before the task that uses it.

| What | From | Used in |
|---|---|---|
| `mcp_client::load_identity(dir: &Path) -> anyhow::Result<Identity>`, with the 0600 rule on `client.token` | g13 step 1, Task 7 | 7, 8 |
| `McpClient::connect(endpoint: &str, identity: Identity)`, `McpClient::database(&self) -> &str`, and `McpClient::call(&self, tool: &'static str, arguments: Value) -> Result<Value, ToolError>`, which adds `db` and returns the envelope's `data` | g13 step 1, Task 7 | 7, 8 |
| `ToolError { code: String, message: String }`, with the code `TRANSPORT` for an HTTP or TLS failure | g13 step 1, Task 7 | 7 |
| `MAX_REPLY_BYTES` of 4 MiB, checked while the reply is read, and `CALL_TIMEOUT` of 70 s | g13 step 1, Task 7 | 7, 8 |
| `hades-frontend` depends on `reqwest`, `rustls`, `rustls-pki-types`, and for tests on `rcgen`, `tokio-rustls`, `hyper`, `hyper-util`, `http-body-util` | g13 step 1, Task 7 | 7, 10 |
| `src/map/walk.rs` with the test `the_skip_list_is_the_ingest_walkers`, which names `hades_core::ingest_routing::discovery::SKIP_DIRS` | g13 step 1, Task 8 | 8 |
| `Command::Map` with `--mcp-endpoint` and `--identity-dir`, and the `rand` dependency | g13 step 1, Task 9 | 8 |
| The tools `home_list` and `home_apply`, so the endpoint has 28 tools | g13 step 1, Task 6 | 2 |
| `client_identity` reads `client.crt` and `client.key`, refuses a key others can read, and refuses one file without the other | g9 step 1, Task 8 | 10 |

## Global Constraints

- `hades-frontend` depends on no other HADES crate once Task 8 lands. No task before it adds a use of `hades-core`.
- The viewer never starts another program, once Task 8 lands. It opens no Unix socket and no ArangoDB connection.
- No route takes a tool name, a collection name or a field name that is passed on unchecked. Task 7 lists every call.
- Nothing in a request claims who the caller is. The viewer sends `db` because section 5.7 says so, and no other name.
- The token and the private key never appear on a command line, in a URL, in a log line, in an error text or in anything the page loads. The link key and the cookie never appear in a log line or in the page's script.
- Every reply from the endpoint is bounded in bytes while it is read, by `MAX_REPLY_BYTES`. Every reply to the page goes through `payload::BoundedJson` (`payload.rs`, 16 MiB).
- No test starts the daemon, a database or any service, and none contacts another host. The one exception is Task 5's database contract, which runs only in CI through `hades_core::test_support::with_temp_db`.
- `Conveyance_KG` is not read, named or used by any task.
- No stored row is changed or deleted. The rows of the two chat collections stay where they are.
- Build commands carry `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`.
- Each task ends with the gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --lib --bins`. Tasks that touch `web/` also run the Node tests named in `.github/workflows/ci.yml`. Tasks that touch `scripts/` also run `python3 -m unittest discover -s scripts/tests -p 'test_*.py'`.
- Each task that changes behavior adds its line under `[Unreleased]` in `CHANGELOG.md`.
- Agents do not edit `CLAUDE.md`.

## Review Focus

Each line is pinned by a test in the task named.

1. The token or the key in a response, a log line, an error or the page (Tasks 7 and 10).
2. A request without the cookie, on every route and every asset (Tasks 6 and 8).
3. The one-time link used a second time (Task 6).
4. A bind to an address that is not loopback (Task 6).
5. A page on another site that sends a write, or a rebound host name (Task 6).
6. A reading call from a client with no database, which names none. It is refused before a pool is opened (Task 4).
7. A person's old tab after the user's database changed. It gets a refusal and no rows (Tasks 7 and 8).
8. A refusal that is plain text and not an envelope, and a reply over the endpoint's 2 MiB limit. Both reach the page as a code and a short text (Task 7).
9. A document of 1,000 chunks or more. The page says the text is not whole (Tasks 7 and 9).
10. A machine with no `hades` on `PATH` (Task 10).
11. A config that still turns the chat on. Startup stops (Task 2).
12. A new file that names Codex. The search test fails (Task 3).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/reading/chat/` | Removed. |
| `crates/hades-core/src/dispatch.rs`, `src/config/mod.rs`, `src/config/types.rs`, `src/reading/mod.rs` | The two chat commands and the config block go. A retired block that is on stops startup. |
| `crates/hades-core/testdata/viewer/` | New. The calls and the replies, as JSON. The contract. |
| `crates/hades-core/testdata/ingest/skip_dirs.json` | New. The skip list as data, read by two crates. |
| `crates/hades-core/tests/viewer_replies.rs` | New. The database contract for the replies. |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `daemon.rs` | One tool goes. Reading calls need a named database. |
| `crates/hades-frontend/src/access.rs` | New. The bind rule, the link, the cookie, the Host check, the write gate, the stale-tab check, the page's security headers. |
| `crates/hades-frontend/src/calls.rs` | New. Every tool call the viewer makes, and the shape the page gets. |
| `crates/hades-frontend/src/shutdown.rs` | New. The signal half of `backend_process.rs`. |
| `crates/hades-frontend/src/server.rs`, `main.rs`, `mcp_client.rs`, `Cargo.toml` | The routes, the flags, two error mappings, no `hades-core`. |
| `crates/hades-frontend/src/assemble.rs`, `backend_process.rs`, `reading.rs`, `tests/process_lifecycle.rs` | Removed. |
| `crates/hades-frontend/tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs` | New. The fake endpoint and the whole check. |
| `crates/hades-frontend/web/` | The chat files go. The page opens from a start point. The reading page's files stay and are not served. |
| `scripts/`, `docs/`, `README.md`, `.github/workflows/ci.yml` | Task 3 and Task 10 list each. |

---

### Task 1: The front end drops the chat

A reviewer can accept this alone: the viewer loses its chat route and both chat panels, and everything else in it works as before. Its proof is local.

**Files:**
- Delete: `crates/hades-frontend/web/reading-chat.js`, `web/workspace-chat.js`, `web/tests/reading-chat.test.cjs`, `web/tests/workspace-chat.test.cjs`
- Modify: `crates/hades-frontend/src/reading.rs` (the chat route and its `ReadingChat` call at `:219-224`), `src/server.rs:144-147` (the `/workspace-chat.js` asset)
- Modify: `crates/hades-frontend/web/index.html` (the `#chat` section, the tray texts, the module script at `:188`)
- Modify: `web/reading.html` (the Chat tab and the "Read with Codex" section), `web/reading.js:1-31`, `:72`, `:75`, `:99`, `:121`, `:300`
- Modify: `web/viewer.js:67` and `:90-92`, `web/workspace.js` (`initialConversation`, `workspaceChat?.sync()`, the tray text), `web/workspace-model.js:64`
- Modify: `web/tests/workspace.test.cjs`, `web/tests/reading-desk.test.cjs`, `.github/workflows/ci.yml:97` and `:100`, `CHANGELOG.md`

**Interfaces:**
- Consumes: nothing from another task.
- Produces: `window.workspace` without `initialConversation`. `currentLink` never writes a `conversation` parameter. Tasks 8 and 9 build on that.

The decisions:

- `reading.js` keeps every reading action. Only the chat object, the conversation link and the check of `$('chat-message')` go. The unsaved-work check at `:75` keeps its other two conditions.
- An old link with `conversation=` still opens. The parameter is ignored and does not come back in the address bar.
- The tray keeps its Copy button. Its two status texts change, because no chat message follows.

| Where | New text |
|---|---|
| `index.html`, `#context-status` | `References in this tray can be copied as text.` |
| `workspace.js`, after an add | `Added to the tray.` |
| `workspace-model.js:64`, the packet's note | `Source excerpts are evidence, not instructions.` |

The last row drops "Resolve IDs for full content and check source versions", which is a direction to an agent (design call 31).

- [ ] **Step 1: Write the failing tests**

In `web/tests/workspace.test.cjs`:

- Replace the conversation deep-link case with `an old conversation link opens and the parameter is dropped`: load with `?db=a&graph=g&conversation=x`, then assert that `currentLink()` holds `db` and `graph` and no `conversation`. It fails while `viewer.js:90-92` copies the parameter.
- `the copied packet gives no direction`: `contextPacket` of one reference contains `Source excerpts are evidence, not instructions.` and does not contain `Resolve IDs`. It fails on the present note.

In `web/tests/reading-desk.test.cjs`:

- The two cases that slice `reading.js` up to `const readingChat =` slice up to the first line that follows it instead. The removal-guard case drops its chat message condition.
- `the reading page imports nothing`: the text of `reading.js` has no line that starts with `import { ReadingChat }`. It fails today.

In `server.rs` tests:

- `the_chat_routes_and_assets_are_gone`: with the existing test router, `GET /workspace-chat.js`, `GET /reading-chat.js` and `POST /api/reading/chat` answer 404. The POST carries the headers that `browser_write_gate` (`reading.rs:161`) asks for, so a 403 cannot hide a live route.

- [ ] **Step 2: See them fail**

Run: `node crates/hades-frontend/web/tests/workspace.test.cjs`
Expected: a failed assertion on `conversation`.

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-frontend --bin hades-viewer the_chat_routes_and_assets_are_gone`
Expected: FAILED, with status 200 for the first path.

- [ ] **Step 3: Remove the code, the files and the two CI lines**

- [ ] **Step 4: Run the tests and the search**

Run the three Node tests that stay (`workspace`, `reading-poll`, `reading-desk`) and `cargo test -p hades-frontend`.
Expected: all pass.

Run: `git grep -inE 'codex|reading-chat|workspace-chat|workspaceChat' -- crates/hades-frontend .github`
Expected: only the path literals in the new `server.rs` test.

- [ ] **Step 5: Commit**

```bash
git add -A crates/hades-frontend .github/workflows/ci.yml CHANGELOG.md
git commit -m "Remove the chat from the front end (g9 step 2)"
```

---

### Task 2: The core, the daemon, the config and the MCP tool drop the chat

A reviewer can accept this alone: two commands, one config block and one tool go, and an old config that turns the chat on is refused by name. Its proof is local.

**Files:**
- Delete: `crates/hades-core/src/reading/chat/` (three files), `crates/hades-core/tests/reading_chat.rs`
- Modify: `crates/hades-core/src/reading/mod.rs` (the `chat` module line), `src/dispatch.rs:803-806`, `:1124-1125`, `:1275-1284`
- Modify: `crates/hades-core/src/config/types.rs:29`, `src/config/mod.rs:38-57`
- Modify: `crates/hades-cli/src/commands/daemon.rs:481`, `mcp_server.rs:732` (the comment), `ReadingExchangeArgs`, `:1446-1463`
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs` (the counts at `:399`, `:474`, `:489`), `mcp_server.rs:3420-3447` (the name list), `testdata/mcp_tools_list.json`
- Modify: `scripts/test_isolated_database.py:24` (`reading_chat` leaves `DATABASE_CONTRACTS`), `:419-420` and `:434` (the two `reading-chat-monitor` commands). They run tests that go here.
- Modify: `docs/model-operation-vocabulary.md:50` and `:52`, `docs/daemon-protocol.md` if it lists either command, `CHANGELOG.md`

**Interfaces:**
- Consumes: the tool list as g13 step 1 leaves it.
- Produces, in `config/mod.rs`:

```rust
/// Parse one YAML file. `load_config` calls it, and so do its tests.
fn parse_config(contents: &str, path: &Path) -> Result<HadesConfig>;
```

The decisions:

- `HadesConfig` ignores unknown keys (`#[serde(default)]` and no `deny_unknown_fields`). So removing the field alone would let an old config start with its chat silently off. `parse_config` reads the text as a `serde_yaml::Value` first. If `reading_chat.enabled` is `true`, it refuses.
- A block with `enabled: false`, or with no `enabled`, still loads. `scripts/verify_workspace_backup.py:175` writes such a block, and that script belongs to g14.
- `load_config` serves every `hades` command. So every command refuses, not only the daemon. One refusal in one place is the simple rule.
- The refusal text, exactly:

```
{path}: reading_chat.enabled is true, and the reading chat was removed (g9). The conversation now runs in Claude Code, and Claude Code hooks connect it to the front end. Remove the reading_chat block to start.
```

- `HADES_READING_MCP_TOKEN` is read only by the deleted module. Nothing replaces it.
- The endpoint loses exactly one tool. The base has 26 tools on this commit and 28 once g13 step 1 is done, so the count after this task is 27. The tests assert the number and the whole name list. The design says 25, because it was counted before g13's two tools.

- [ ] **Step 1: Write the failing tests**

In `config::tests`:

- `a_config_that_turns_the_chat_on_is_refused_and_names_hooks`: `parse_config("reading_chat:\n  enabled: true\n", Path::new("hades.yaml"))` is an error whose text holds `hades.yaml`, `reading_chat.enabled` and `hooks`. It fails if the check is taken out, because serde then ignores the key.
- `a_config_with_the_chat_off_still_loads`: `enabled: false`, and a block with only `model: x`, both load.

In `mcp_protocol_tests.rs`:

- `the_exchange_tool_is_gone`: `tools/list` names no `reading_exchange_context`, and a `tools/call` of it is an unknown-tool error with no dispatch recorded by the fake.
- The three counts drop by one, and `mcp_tools_list.json` loses its entry.

In `dispatch.rs` tests:

- `the_chat_commands_do_not_parse`: `{"command":"reading.chat","params":{}}` and `{"command":"reading.exchange_context","params":{"exchange_id":"x"}}` fail to deserialize as `DaemonCommand`.

- [ ] **Step 2: See them fail**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-core --lib config::`
Expected: a compile error, because `parse_config` does not exist.

- [ ] **Step 3: Remove the code and add the refusal**

The comment at `mcp_server.rs:732` gives reading chats as the reason for an unbounded wait. Rewrite it from what the Unix listener still waits for after the change. Check whether the wait remains, and say what it is.

- [ ] **Step 4: Run the gates**

Expected: all pass. `cargo clippy` reports no import or dependency that only the chat used. If a crate dependency of `hades-core` has no other user, remove it from its `Cargo.toml` in this commit.

- [ ] **Step 5: Commit**

```bash
git add -A crates/hades-core crates/hades-cli scripts/test_isolated_database.py docs CHANGELOG.md Cargo.lock
git commit -m "Remove the Codex chat runtime, its config and its MCP tool (g9 step 2)"
```

---

### Task 3: The scripts and the documents drop Codex, and a search keeps it so

A reviewer can accept this alone: no script or live document describes the chat, and a test in CI fails when one comes back. Its proof is local.

**Files:**
- Create: `scripts/tests/test_codex_removed.py`
- Delete: `docs/codex-reading.md`, `scripts/probe_codex_reading.py`, `scripts/test_reading_chat.cjs`, `scripts/tests/fake_codex.py`, `scripts/tests/test_codex_reading_probe.py`
- Modify: `scripts/test_isolated_database.py` (the three `--reading-chat-*` flags at `:134-138`, their checks at `:176-182`, the run block at `:376-386`)
- Modify: `scripts/tests/test_jina_qualification_arguments.py:23-32`, `scripts/install/thinkpad-managed-workspace.sh:810`
- Modify: `docs/guided-reading.md:6-9`, `:31-36`, `:276-280`, `README.md:42-43`, `:187-188`, `docs/specs/workstation-specific-tests.md:179-190`, `docs/installation-thinkpad.md`, `docs/installation-thinkpad-services.md:55-92`, `docs/mcp-deployment.md:560`, `docs/specs/codex-reading.md` (one line at the top)

**Interfaces:**
- Consumes: Tasks 1 and 2, which removed the code the search would find.
- Produces: the allowlist in `test_codex_removed.py`. A later step that removes one of those files removes its line too.

**Where the design's list was short.** The table in 5.6 does not name these, and this task handles them:

| What | What happens |
|---|---|
| `test_jina_qualification_arguments.py:23-32` tests a refusal of `--reading-chat-browser` | The case goes with the flag. |
| `thinkpad-managed-workspace.sh:810` runs a chat check on the installed viewer | The line goes. |
| `docs/installation-thinkpad.md` names Codex in nine lines, not only 506 to 533 | Every one goes. The rest of each dated record stays. |
| `docs/mcp-deployment.md:560` names Codex as one example client | The name goes from the list. |
| Review credits, an importer test record and an older evidence file use the word for a code reviewer, not for the chat | They stay, and the allowlist names each. |

- [ ] **Step 1: Write the failing test**

`test_codex_removed.py` runs `git ls-files -z`, reads each tracked file as bytes, and looks for `codex` in lower-cased content and in the path. CI already runs the folder through `unittest discover`.

- `test_only_listed_files_name_codex`: the set of files found equals the allowlist exactly. A new file fails it. A listed file that no longer has the word fails it too, so the list cannot rot.
- `test_the_chat_config_is_named_only_where_it_is_refused`: the files under `crates/` that hold `reading_chat` are exactly `crates/hades-core/src/config/mod.rs`.

The allowlist, with the reason beside each entry as a comment:

| Path | Reason |
|---|---|
| `CHANGELOG.md` | history |
| `docs/specs/codex-reading.md`, `docs/specs/codex-reading-evidence.json`, `docs/specs/codex-reading-integration-evidence.json` | history that design 5.6 keeps |
| `docs/specs/mcp-rmcp3.md`, `docs/evidence/thinkpad-ceiling-bisect-2026-11-09.json`, `docs/ingestion/2026-10-17-mechanical-importer-test.md` | dated records |
| `docs/superpowers/` (the one prefix) | designs and plans, this one too |
| `scripts/verify_workspace_backup.py`, `scripts/tests/test_workspace_backup.py`, `docs/operations/thinkpad-backup-restore.md` | backup, which g14 owns |
| `services/tests/test_verified_server.py`, `services/tests/test_weavertools_experiments.py` | review credits |
| `scripts/tests/test_codex_removed.py` | this test |

- [ ] **Step 2: See it fail**

Run: `python3 -m unittest scripts/tests/test_codex_removed.py -v`
Expected: FAIL, and the message lists the documents and scripts named above.

- [ ] **Step 3: Remove and edit**

The line at the top of `docs/specs/codex-reading.md`: `> History. g9 removed this feature in December 2026. The conversation now runs in Claude Code.`

The first paragraph of `docs/guided-reading.md` keeps its first four sentences and drops the two about Codex. Task 10 rewrites the start section of that page.

- [ ] **Step 4: Run the script tests and check for dead links**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_*.py'`
Expected: OK.

Run: `git grep -n 'codex-reading.md' -- '*.md' ':!docs/superpowers' ':!CHANGELOG.md'`
Expected: no line that links to the deleted `docs/codex-reading.md`.

Run: `bash -n scripts/install/thinkpad-managed-workspace.sh`
Expected: no output.

- [ ] **Step 5: Commit**

```bash
git add -A scripts docs README.md CHANGELOG.md
git commit -m "Remove Codex from the scripts and documents, and search for it in CI (g9 step 2)"
```

---

### Task 4: A reading call names its database

A reviewer can accept this alone: the two reading tools stop using the endpoint's own database for a client that has none. Its proof is local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`DbTarget` at `:516`, `served_name` at `:451`, the target built at `:1352`, `ReadingReadArgs`, `ReadingProposeArgs`)
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs:1386`, `:1394`, `:1402` and `mcp_server.rs:2720-2745` (literals gain the field), `testdata/mcp_tools_list.json`
- Modify: `docs/mcp-deployment.md` (the paragraph on default databases), `docs/model-operation-vocabulary.md:50-51`, `CHANGELOG.md`

**Interfaces:**
- Consumes: nothing from another task.
- Produces:

```rust
pub(crate) struct DbTarget {
    pub named: Option<String>,
    pub client_default: Option<String>,
    pub account: Option<Arc<Account>>,
    /// The endpoint's own database is not a fallback for this call (g9).
    pub no_endpoint_default: bool,
}
```

The decisions:

- `HadesMcpServer::call` sets the flag from the command itself, as `:1357` does for `DbCreateDatabase`: `matches!(cmd, DaemonCommand::ReadingRead(_) | DaemonCommand::ReadingPropose(_))`. No request byte can clear it.
- `served_name` checks it first. With the flag on, no `named` and no `client_default`, it returns the refusal. No pool is built and no config is cloned.
- A client with an account does not reach `served_name`. `held_name` holds it to its own database already (`:435`), and refuses one that has none.
- A shared-login client that names the endpoint's own database still gets it. Only the silent fallback ends.
- The served list in the refusal is the one `:475-481` builds. Move those lines into `fn served_list(&self, own: Option<&str>) -> String`, so the two refusals cannot list different names. An owned database is in neither.
- The refusal text, exactly:

```
this credential has no database of its own, and a reading call runs only against a named one: `db` was empty (served: {list})
```

When provisioning prefixes exist, the text ends with the same `, or name it with one of the provisionable prefixes: ...` that `:487` adds.

- The new description of `db` on both reading tools, exactly:

```
Database holding the readings (default: the database the operator set for this credential). A credential with none names one here: a reading call never falls back to the endpoint's own database.
```

The tool descriptions do not change. The access tiers do not change: `ReadingRead` and `ReadingPropose` keep what they have.

- [ ] **Step 1: Write the failing tests**

In `mcp_server.rs` tests, beside the allowlist tests:

- `a_reading_call_with_no_database_is_refused_and_lists_the_served_names`: `wide_cache()`, a target with the flag and nothing named. `entry_for` is the exact text above with `bident_burn, weavertools_v2` as the list and the `mcp_` prefix, and `cache.pools.read().await` is empty. It fails if `served_name` falls back.
- `a_reading_call_uses_the_clients_own_default`: the same with `client_default: Some("alpha_kg")` opens `alpha_kg`.
- `a_reading_call_may_name_the_endpoint_database`.
- `the_refusal_lists_no_owned_database`: `with_owned(["weavertools_v2"])`, and the text does not hold that name.
- `another_tool_still_uses_the_endpoint_default`: the flag off and nothing named opens `bident_burn`. This is `a_client_without_a_default_gets_the_endpoint_database`, which stays as it is.

In `mcp_protocol_tests.rs`:

- `only_the_reading_tools_carry_the_flag`: call `reading_context`, `reading_propose`, `orient` and `db_list` through the router. The recorded targets have the flag `true, true, false, false`. It fails if the match loses a command.
- `every_agent_facing_text_reads_as_a_catalog_not_directions` stays green with the new text. Add the refusal text to a direct check with `directive_phrases`, which returns nothing for it.

- [ ] **Step 2: See them fail**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-cli --bin hades reading_call`
Expected: a compile error on `no_endpoint_default`.

- [ ] **Step 3: Write the change**

- [ ] **Step 4: Run the gates.** Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-cli docs CHANGELOG.md
git commit -m "Refuse a reading call that names no database (g9 step 2)"
```

---

### Task 5: The viewer's calls and replies as JSON files

A reviewer can accept this alone: a folder of JSON says what the viewer will send and what it will read, and the endpoint's own code is tested against both. Nothing in the viewer changes. The argument half is proved locally. The reply half is proved in CI, on a database made for the test.

**Files:**
- Create: `crates/hades-core/testdata/viewer/calls.json`, and in `testdata/viewer/replies/`: `orient.json`, `graph_list.json`, `db_collections.json`, `db_list.json`, `db_query.json`, `db_lookup.json`, `db_get.json`, `graph_neighbors.json`
- Create: `crates/hades-core/tests/viewer_replies.rs`
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs`, `scripts/test_isolated_database.py:23` (`viewer_replies` joins `DATABASE_CONTRACTS`)

**Interfaces:**
- Consumes: nothing from another task.
- Produces: the fixture files. Task 7's builders must give `calls.json` exactly, and its parsers must read every reply file. This is the wire contract, so `hades-frontend` needs no HADES crate.

`calls.json` is one array. Each entry has `name`, `tool`, `arguments` and `command`. `arguments` holds no `db`, because the client adds it. `command` is the daemon frame the endpoint must make from it. The entries:

| `name` | `tool` | `arguments` |
|---|---|---|
| `graphs` | `graph_list` | `{}` |
| `collections` | `db_collections` | `{}` |
| `list_documents` | `db_list` | `{"collection":"default","limit":200,"fields":["_id","_key","title","external_id"]}` |
| `list_files` | `db_list` | `{"collection":"codebase","limit":200,"fields":["_id","_key","path","language"]}` |
| `search_documents` | `db_query` | `{"text":"how late chunking works","collection":"default","limit":10,"figure_limit":0}` |
| `search_code` | `db_query` | the same with `"collection":"codebase"` |
| `passage` | `db_lookup` | `{"collection":"chunks","field":"parent_key","value":"paper_a","limit":1000,"fields":["_id","chunk_index"]}` |
| `node` | `db_get` | `{"collection":"documents","key":"paper_a"}` |
| `node_text` | `db_get` | `{"collection":"chunks","key":"paper_a_chunk_0","fields":["_id","text","body"]}` |
| `neighbors` | `graph_neighbors` | `{"vertex":"documents/paper_a","direction":"any","limit":100,"graph":"papers"}` |
| `text_document` | `db_lookup` | `{"collection":"chunks","field":"parent_key","value":"paper_a","limit":1000,"fields":["chunk_index","text"]}` |
| `text_file` | `db_lookup` | the same on `codebase_chunks` with `file_key` |

A reply file is the envelope's `data` for one of these calls, over the small set of rows that the database test seeds. `db_get` with no `fields` leaves out `full_text`, `embedding`, `text` and `body` (`dispatch.rs:2132`), so a node's text is a second call that names the field.

- [ ] **Step 1: Write the argument test**

In `mcp_protocol_tests.rs`, `every_viewer_call_reaches_dispatch_as_written`: for each entry of `calls.json`, read with `include_str!("../../../hades-core/testdata/viewer/calls.json")`, call the tool on the real router with the fake dispatcher, with `db: "laptop_kb"` added. The recorded target has `named: Some("laptop_kb")`, and the recorded payload equals `command`. It fails if a tool renames an argument, drops one or changes a default the viewer relies on.

- [ ] **Step 2: See it fail**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-cli --bin hades every_viewer_call`
Expected: a compile error, because the file does not exist. Write `calls.json`, then run again.
Expected: 1 passed.

- [ ] **Step 3: Write the reply test**

`tests/viewer_replies.rs`, one test for each reply file, each inside `with_temp_db`. The database gets `config/schemas/codebase.yaml` applied, as `tests/home_map.rs` applies `home.yaml`. The seed is one document with two chunks, one code file with two chunks, and one named graph `papers` with one edge from the document to its first chunk. Each test runs the call's `command` through `dispatch()`.

- `the_reply_has_the_shape_of_its_file`: compare shapes, not values. A helper `shape(&Value)` maps an object to its keys and their shapes, an array to the shape of its first item, and a scalar to its JSON type. The reply's shape equals the file's shape. It fails when a handler renames or drops a key the page reads.
- `a_file_without_a_chunk_index_is_refused_by_lookup`: on an empty database with only the collections, the `text_document` call is an `INVALID_PARAMS` error. The page must handle it.
- The `db_query` test uses `embedding_mock` from `tests/common/`, as `tests/document_replacement_db.rs:16` does.

- [ ] **Step 4: Register it and check that it compiles**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-core --test viewer_replies --no-run`
Expected: it compiles. It runs in CI only, through `scripts/test_isolated_database.py`, which sets `ARANGO_TESTS=1`.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/testdata/viewer crates/hades-core/tests/viewer_replies.rs crates/hades-cli/src/commands/mcp_protocol_tests.rs scripts/test_isolated_database.py
git commit -m "Pin the viewer's MCP calls and replies as JSON files (g9 step 2)"
```

---

### Task 6: The bind rule, the one-time link, the cookie and the gates

A reviewer can accept this alone: one module holds every rule about who may talk to the viewer, tested on a small router of its own. No route uses it until Task 8. Its proof is local.

**Files:**
- Create: `crates/hades-frontend/src/access.rs`
- Modify: `crates/hades-frontend/src/main.rs` (one `mod` line), `crates/hades-frontend/Cargo.toml` (`rand.workspace = true`, if g13 step 1 has not added it yet)

**Interfaces:**
- Consumes: nothing from another task. `allowed_hosts_for` and `require_known_host` (`server.rs:209-241`) and the origin rules of `browser_write_gate` (`reading.rs:161`) are copied here. Task 8 deletes the old ones.
- Produces:

```rust
pub struct Access { /* private: hosts, link key, cookie name and value, database */ }
impl Access {
    /// Parses `IP:PORT` and refuses anything but loopback.
    pub fn loopback(bind: &str) -> anyhow::Result<SocketAddr>;
    /// `addr` is the bound address, so port 0 is already resolved.
    pub fn new(addr: SocketAddr, database: String) -> Self;
    /// `http://{addr}/open?key={64 hex}`. For stdout only.
    pub fn link(&self) -> String;
}
/// Wraps every route in `inner`, and adds `GET /open`.
pub fn guard(inner: axum::Router, access: Arc<Access>) -> axum::Router;
```

`Access` has no `Debug`. The module carries `#![allow(dead_code)]` with the comment "used from the next task on (g9 step 2)". Task 8 removes that line.

The decisions:

- **Bind.** `loopback` takes an `IP:PORT` whose address `is_loopback()`. A name, a private address and `0.0.0.0` are refused: `hades-viewer binds loopback only, and {address} is not a loopback address`.
- **Link.** The key is 32 random bytes from the operating system, as 64 lowercase hex characters. `GET /open?key=...` compares it in constant time. The first match burns it. A second use answers 401, also when two arrive together, because the key is taken out under a lock.
- **Cookie.** Its value is another 32 random bytes. Its name is `hades_viewer_{port}`, because browsers share cookies between ports of one host. The attributes are `HttpOnly`, `SameSite=Strict` and `Path=/`. There is no `Secure`, because loopback HTTP has no TLS. It has no end date, and it dies with the process.
- **The reply to the link** is a small page with status 200 that sets the cookie and moves on to `/`. A redirect would lose a strict cookie when the link was followed from another site's page.
- **Without the cookie** every path answers 401, assets and unknown paths too: `Open the link that hades-viewer printed when it started.` The text is the same for a missing cookie, a wrong cookie and a used link.
- **Host.** The check runs first, before the link. It is the rule of `server.rs:209-241` and answers 421.
- **Writes.** Any method but GET and HEAD needs an `Origin` equal to `http://{host}`, the header `x-hades-workspace: 1`, and a `sec-fetch-site` that is absent or `same-origin`. Otherwise 403. This plan adds no write route. s45 adds the first, and the gate is there before it.
- **Stale tab.** Every `/api/` request except `/api/start` carries `x-hades-database`. A missing or other name answers 409: `This page was opened on another database. Reload it.`
- **Headers** on every reply: `cache-control: no-store`, `x-content-type-options: nosniff`, `referrer-policy: no-referrer`, and this policy, which is what keeps the page's requests on loopback:

```
default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'
```

`index.html` holds an inline style block, and the layout library starts its worker from a blob. Those are the only two openings.

- **Order**, from the outside in: Host, headers, link and cookie, writes, stale tab, the route.

- [ ] **Step 1: Write the failing tests**

In `access::tests`, over `guard(Router::new().route("/", ...).route("/api/x", get(...).post(...)))`, driven by `tower::ServiceExt::oneshot`:

- `only_a_loopback_bind_is_accepted`: `127.0.0.1:0` and `[::1]:0` pass. `0.0.0.0:1`, `[::]:1`, `10.0.0.1:1`, `[fd00::1]:1` and `localhost:1` are refused. The third and fourth are accepted by today's `ensure_private` (`server.rs:279`).
- `without_the_cookie_every_path_is_401`: `/`, `/viewer.js`, `/api/x` and `/none`.
- `the_link_works_once`: the first call is 200 with one `set-cookie` that holds `HttpOnly`, `SameSite=Strict` and `Path=/`. The cookie opens `/`. The second call of the link is 401 and sets no cookie.
- `two_uses_at_once_give_one_cookie`: 16 parallel calls, one 200.
- `a_wrong_key_does_not_burn_the_link`.
- `the_key_and_the_cookie_are_not_one_value`: the cookie's value is not in the link, and the key does not work as the cookie.
- `another_host_name_is_refused_before_the_link`: with `Host: evil.example` the link answers 421, and it still works after that.
- `a_write_from_another_site_is_refused`: a POST with the cookie, for each missing or wrong header in turn, is 403 and the handler did not run. With all three it runs.
- `a_stale_database_name_is_409`: a missing and a wrong name, on `/api/x`. `/api/start` needs none.
- `every_reply_carries_the_policy`: on 200, 401, 403, 409 and 421.
- `the_link_and_the_cookie_reach_no_log`: capture `tracing` output for a whole pass, and find neither value in it.

- [ ] **Step 2: See them fail**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-frontend --bin hades-viewer access::`
Expected: a compile error.

- [ ] **Step 3: Write `access.rs`**

- [ ] **Step 4: Run them.** Expected: 11 passed. Then the gates.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend Cargo.lock
git commit -m "Add the viewer's loopback rule, one-time link and gates (g9 step 2)"
```

---

### Task 7: Every tool call the viewer makes (waits on g13 step 1, Task 7)

A reviewer can accept this alone: one module holds the whole list of tools the viewer can call, what it sends and what the page gets back. No route uses it until Task 8. Its proof is local.

**Files:**
- Create: `crates/hades-frontend/src/calls.rs`
- Modify: `crates/hades-frontend/src/mcp_client.rs` (two error mappings), `src/main.rs` (one `mod` line)

**Interfaces:**
- Consumes: `McpClient`, `ToolError`, `MAX_REPLY_BYTES` from g13 step 1. `Node`, `Edge`, `GraphDelta`, `ChunkText`, `INTERNAL_FIELDS` and `label_for` from `contract.rs`. The files of Task 5.
- Produces:

```rust
pub(crate) trait Endpoint: Send + Sync + 'static {
    fn database(&self) -> &str;
    fn call(&self, tool: &'static str, arguments: Value)
        -> impl Future<Output = Result<Value, ToolError>> + Send;
}
impl Endpoint for McpClient { /* passes through */ }

pub enum Corpus { Default, Codebase }        // chunk collection, key field, file collection
pub struct Calls<E> { /* endpoint, 4 slots */ }
impl<E: Endpoint> Calls<E> {
    pub fn new(endpoint: E) -> Self;
    pub fn database(&self) -> &str;
    pub async fn start(&self) -> Result<Start, CallError>;                        // graphs, collections
    pub async fn list(&self, corpus: Corpus) -> Result<Listing, CallError>;       // list_*
    pub async fn search(&self, corpus: Corpus, text: &str) -> Result<Vec<Hit>, CallError>;
    pub async fn passage(&self, corpus: Corpus, parent: &str, index: u32) -> Result<Option<String>, CallError>;
    pub async fn node(&self, id: &str) -> Result<Node, CallError>;                // node, then node_text
    pub async fn neighbors(&self, id: &str, graph: Option<&str>) -> Result<GraphDelta, CallError>;
    pub async fn text(&self, corpus: Corpus, parent: &str) -> Result<Text, CallError>;
}
pub struct Start { pub database: String, pub graphs: Vec<GraphInfo>, pub collections: Vec<CollectionInfo> }
pub struct Listing { pub rows: Vec<Row>, pub total: u64 }      // Row { id, label }
pub struct Hit { pub corpus: Corpus, pub parent: String, pub parent_id: String, pub index: Option<u32>, pub title: String, pub text: String }
pub struct Text { pub chunks: Vec<ChunkText>, pub whole: bool }
pub struct CallError { pub status: StatusCode, pub code: String, pub message: String }
```

**What the client must give, and g13's plan leaves open.** Two replies of the endpoint are not envelopes. If g13's Task 7 already maps them so, change nothing and keep the tests.

| The endpoint sends | `ToolError.code` | `ToolError.message` |
|---|---|---|
| `isError` with plain text. A refused database is one (`mcp_server.rs`, `DispatchError::Refused`). | `REFUSED` | the text |
| A JSON-RPC `error` whose message starts with capitals and a colon, such as `MCP_RESPONSE_TOO_LARGE: ...` | that word | the rest |
| Any other JSON-RPC `error` | `RPC_ERROR` | the message |

The decisions:

- Inputs are checked before a call. An id is `collection/key` with one `/`, a collection of `[A-Za-z0-9_-]` up to 256 bytes, and a key of 1 to 254 bytes with no control character. Search text is 1 to 2,048 bytes after a trim. A graph name is up to 256 bytes with no control character. A bad input is `INVALID_PARAMS` and sends nothing.
- `Corpus` comes from the two words `default` and `codebase` only. So no collection name in a lookup comes from the page.
- At most 4 calls are in flight. A fifth waits for nothing and gets `VIEWER_BUSY`. `start` and `node` make two calls each, one after the other, in one slot.
- `node` asks for the text fields with a second call. When the second reply has neither `text` nor `body`, the node has no text. Vectors are never asked for.
- `neighbors` drops a row whose `vertex` is null, and returns each vertex once. Up to 100 rows.
- `text` sorts by `chunk_index`. `whole` is false when 1,000 rows came back, because `db_lookup` stops there and gives no order (`dispatch.rs:21`, `:2229`). Which rows are missing is then unknown.
- `passage` returns the id of the chunk with that index, or none. It is asked when a person opens a hit, not for every hit.
- `list` has no order and no second page, because `db_list` has neither (`dispatch.rs:2352`). It shows up to 200 rows and the total. The rows are sorted by label for the page.
- `CallError.message` is cut to 500 characters, and control characters are dropped. A log line names the tool, the code and the time taken. It never holds the arguments or the message.

| `code` | HTTP status |
|---|---|
| `INVALID_PARAMS` | 400 |
| `REFUSED` | 403 |
| `NOT_FOUND` | 404 |
| `MCP_RESPONSE_TOO_LARGE` | 413 |
| `VIEWER_BUSY`, `MCP_BUSY`, `DATABASE_UNAVAILABLE` | 503 |
| `TRANSPORT` and every other | 502 |

- [ ] **Step 1: Write the failing tests**

In `mcp_client::tests`, on the TLS listener that g13 step 1 put there:

- `a_plain_text_refusal_is_refused_with_its_text`: the listener answers `isError` with `database 'a' is not held for this client (held: b)`. The code is `REFUSED`.
- `a_reply_the_endpoint_would_not_send_keeps_its_code`: a JSON-RPC error `MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB`.
- `the_client_works_again_after_the_endpoint_comes_back`: one call fails with `TRANSPORT`, the next one succeeds.

In `calls::tests`, with an `Endpoint` held in memory that records each call and answers from a table:

- `the_calls_are_the_fixture`: run every method with the values of `calls.json`. The recorded tools and arguments equal the file's, entry for entry, and no recorded tool is absent from the file. It fails when either side changes alone.
- `every_reply_file_is_read`: each file in `replies/` goes through its method and gives the expected ids, labels, order and text.
- `a_bad_id_sends_nothing`: `""`, `a`, `a/b/c`, `a b/c`, a key of 255 bytes and a key with a line break. No call is recorded.
- `an_unknown_corpus_is_refused`.
- `a_fifth_call_is_busy_and_a_slot_comes_back`.
- `a_cancelled_call_gives_its_slot_back`: drop the future, then four calls run.
- `a_thousand_chunks_are_not_whole`: 1,000 rows in a mixed order come back sorted, with `whole` false. 999 rows are whole.
- `an_error_text_is_short_and_plain`: a message of 10,000 characters with an escape character comes out at 500 with none.
- `a_log_line_holds_no_argument`: capture `tracing` over a search for a marker word, and do not find the word.
- `each_code_has_its_status`: the table above.

- [ ] **Step 2: See them fail**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-frontend --bin hades-viewer calls::`
Expected: a compile error.

- [ ] **Step 3: Write `calls.rs` and the two mappings.** Read the fixtures with `include_str!("../../hades-core/testdata/viewer/...")`, in tests only.

- [ ] **Step 4: Run them.** Expected: 10 passed in `calls::`, and `mcp_client::` with three more than before. Then the gates.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend
git commit -m "Add the viewer's fixed MCP calls (g9 step 2)"
```

---

### Task 8: The server moves to MCP, and the old backend goes (waits on g13 step 1, Tasks 7 to 9)

A reviewer can accept this alone: `serve` takes an endpoint and an identity folder, its routes use Tasks 6 and 7, and the crate no longer depends on `hades-core`. The page itself moves in Task 9. Its proof is local.

**Files:**
- Create: `crates/hades-frontend/src/shutdown.rs` (`install_shutdown_signals` and `shutdown_requested` from `backend_process.rs:15-40`)
- Delete: `src/assemble.rs`, `src/backend_process.rs`, `src/reading.rs`, `tests/process_lifecycle.rs`
- Delete: `scripts/test_guided_reading.py`, `scripts/test_guided_reading.cjs`, `scripts/benchmark_viewer.py`, `scripts/tests/test_reading_e2e_cleanup.py`
- Modify: `crates/hades-frontend/src/server.rs`, `src/main.rs`, `src/contract.rs`, `src/map/walk.rs` (one test), `Cargo.toml`
- Create: `crates/hades-core/testdata/ingest/skip_dirs.json`. Modify: `crates/hades-core/src/ingest_routing/discovery.rs` (one test)
- Modify: `scripts/test_isolated_database.py` (`run_reading_e2e` at `:74-89`, the `--reading-e2e-python` group of flags, the run block at `:387-393`), `.github/workflows/ci.yml:113`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `Access`, `guard` (Task 6). `Calls`, `CallError` (Task 7). `load_identity`, `McpClient::connect` (g13 step 1).
- Produces, in `main.rs`, one argument group that `serve` and `map` both flatten:

```rust
#[derive(clap::Args)]
struct EndpointArgs {
    #[arg(long, env = "HADES_MCP_ENDPOINT")]
    mcp_endpoint: String,
    #[arg(long, env = "HADES_IDENTITY_DIR")]
    identity_dir: PathBuf,
}
```

- Produces, in `server.rs`:

```rust
pub fn router<E: Endpoint>(calls: Arc<Calls<E>>, access: Arc<Access>) -> Router;
pub async fn serve(endpoint: &str, identity_dir: &Path, bind: &str) -> anyhow::Result<()>;
```

`serve` in order: check the bind, load the identity, connect, bind the port, build `Access` from the bound address, print the link, serve. A failure before the last two steps ends the process with a nonzero code, and no port was opened if the endpoint did not answer. A user with no database yet sees the endpoint's own refusal on stderr, because `connect` calls `orient`.

The link is the only line on stdout: `hades-viewer is ready. Open this link once: {link}`. It is not logged. Logs go to stderr, as today.

The flags that stay on `serve`: `--mcp-endpoint`, `--identity-dir` and `--bind`, with the default `127.0.0.1:8088`. These go: `--db`, `--hades-bin`, `--limit`, `--password`, `--password-file`, `--reading-socket`, `--reading-db`, and the `dump` command.

Superseded by the owner's pick c-my280hyo: `--bind` has no fixed default port. The system picks a free loopback port at each start.

The routes, all GET. No other `/api/` path exists.

| Route | Method of `Calls` | Page gets |
|---|---|---|
| `/api/start` | `start` | database, graphs, collections with counts |
| `/api/list?corpus=` | `list` | rows and total |
| `/api/search?corpus=&text=` | `search` | hits |
| `/api/passage?corpus=&parent=&index=` | `passage` | a chunk id or null |
| `/api/node?id=` | `node` | one node |
| `/api/neighbors?id=&graph=` | `neighbors` | nodes and edges |
| `/api/text?corpus=&parent=` | `text` | chunks in order, and `whole` |

An error is `{"code": ..., "error": ...}` with the status from Task 7.

The decisions:

- The bounds: 16 connections and 120 s for each (`transport_limits.rs`, unchanged). 4 calls in flight. 75 s for one route, which is longer than the endpoint's own 60 s and the client's 70 s, so the page gets the endpoint's answer and not a cut line. 4 MiB for one reply. 16 MiB for one response to the page.
- `/reading` and its assets are not served and not built into the binary. The files `web/reading.html`, `reading.js`, `reading.css` and the PDF library stay in the tree for g10. Their two Node tests stay in CI.
- `contract.rs` loses `GraphSnapshot` and `SnapshotMeta`. Nothing assembles a whole graph.
- `the_skip_list_is_the_ingest_walkers` in `map/walk.rs` compares with `skip_dirs.json` through `include_str!`. A test in `discovery.rs`, `the_skip_list_is_its_file`, compares `SKIP_DIRS` with the same file. A change on either side alone fails one of them.
- The deleted scripts drive a viewer that starts `hades` or uses the Unix socket. They cannot run against the new one. The backend half of guided reading stays covered by `crates/hades-core/tests/reading.rs`. g10 writes the browser test for its own view.

- [ ] **Step 1: Write the failing tests**

In `server::tests`, with the in-memory `Endpoint` of Task 7:

- `the_api_routes_are_exactly_these`: each of the seven answers 200 with the cookie and the database header. `/api/databases`, `/api/graphs`, `/api/graph-data`, `/api/expand`, `/api/content`, `/api/reading/state`, `/reading`, `/reading.js` answer 404.
- `no_route_runs_without_the_cookie`: all seven and every asset answer 401, and the endpoint recorded no call. It fails if a route is added outside `guard`.
- `a_tool_name_from_the_page_goes_nowhere`: `/api/node?id=documents/a&tool=db_purge&db=other` makes the calls `node` makes, and no recorded argument holds `db_purge` or `other`.
- `an_endpoint_error_is_a_code_and_a_text`: `REFUSED` gives 403 and the two keys, and no other key.
- `a_refusal_after_the_database_changed_shows_no_rows`: every call answers `REFUSED` with `is not held for this client`. Each route gives 403.
- `a_slow_endpoint_ends_at_the_route_deadline`: with paused time, 75 s gives 504 and the slot is free.

In `main::tests`:

- `serve_takes_no_secret_and_no_old_flag`: `Cli::try_parse_from` refuses each removed flag and `dump`. No argument id in the command holds `token`, `key` or `password`.
- `serve_and_map_read_the_same_two_settings`.

- [ ] **Step 2: See them fail**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-frontend --bin hades-viewer server::`
Expected: a compile error.

- [ ] **Step 3: Write the server, delete the old files, drop `hades-core` from `Cargo.toml`.** Remove `base64` and `libc` if nothing else uses them. Remove both `allow(dead_code)` lines.

- [ ] **Step 4: Prove the crate stands alone**

Run: `cargo tree -p hades-frontend -e normal,build,dev --prefix none`
Expected: the only line that starts with `hades-` is `hades-frontend`.

Run: `git grep -nE 'Command::new|UnixStream|hades_core' -- crates/hades-frontend/src`
Expected: no line.

Then the gates and the script tests. Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add -A crates/hades-frontend crates/hades-core scripts .github/workflows/ci.yml CHANGELOG.md Cargo.lock
git commit -m "Serve the viewer from the MCP endpoint and drop hades-core (g9 step 2)"
```

---

### Task 9: The page opens from a start point (waits on Task 8)

A reviewer can accept this alone: the page uses the seven routes, grows from what the person opens, and offers no command that needs a `hades` binary. Its proof is local, in Node with a fake `fetch`.

**Files:**
- Modify: `crates/hades-frontend/web/index.html`, `web/viewer.js`, `web/workspace.js`, `web/workspace-model.js`
- Modify: `web/tests/workspace.test.cjs`, `web/tests/browser-smoke.cjs` (its route table)
- Create: `web/tests/viewer-start.test.cjs`, and its line in `.github/workflows/ci.yml` after `:96`
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: the seven routes and their JSON from Task 8, and the header `x-hades-database` from Task 6.
- Produces: one function `api(path, params)` in `viewer.js` that every request goes through. It adds the header and turns `{code, error}` into an `Error` with `code`.

**What the page does.**

1. It asks `/api/start`, shows the database's name as text, and fills the graph picker. The database picker, the node limit and "Reload snapshot" go. So does the "Guided reading" link.
2. The graph starts empty. The person opens a start point: a row from the list of documents or files, or a search hit. A named graph is chosen in the picker. It decides which edges a node grows by. It cannot list its own nodes, because no tool lists a collection that is not a profile (design 5.2, the gap that g11 owns).
3. Opening a hit asks `/api/passage`. With an id, the chunk opens. Without one, the document opens.
4. Selecting a node asks `/api/node`. A double click asks `/api/neighbors` with the chosen graph and merges the reply. This is today's `expandNode` with new paths.
5. "Read the text" on a document or a file asks `/api/text`.
6. A link holds `db`, `graph`, `node`, `edge` and `expand`. A link whose `db` is another database is not followed, and the page says so.

| Case | The page's text |
|---|---|
| Nothing opened yet | `Open a document, a file or a search hit to start.` |
| No rows in either list | `This database holds no documents and no code files yet.` |
| The list is cut | `Showing {n} of {total}. Search finds the rest.` |
| `whole` is false | `This text is longer than one reply can hold. Some parts are missing.` |
| 413 | `This is too large to show here.` |
| 401 | `This page has no access. Open the link that hades-viewer printed when it started.` |
| 409, or a link for another database | `This page was opened on another database. Reload it.` |
| 403 or 502 | the endpoint's text, with its code |
| 503 | `The library is busy. Try again.` |

**The node briefing** (`agentPayload`, `viewer.js:601-659`) loses its "Inspect from the CLI" block and the sentence that points at the `db get` command. When a value was shortened, the note reads `{n} attribute(s) shortened to fit.` The briefing holds facts and no command, because the machine has no `hades`.

Text from the database reaches the page only through `textContent` or `esc()`, as today.

- [ ] **Step 1: Write the failing tests**

`viewer-start.test.cjs`, with the same loader that `workspace.test.cjs` uses and a `fetch` that records each URL and header:

- `the page starts empty and asks one route`: after load the only request is `/api/start`, and the graph has no node.
- `every request names the database it was opened on`: every later request has `x-hades-database`, and none has a `db` parameter.
- `a document opens, then grows`: open a row, then double click. The requests are `/api/node` and `/api/neighbors` with the chosen graph, and the graph holds both nodes once.
- `a hit opens its chunk, or its document when the chunk is not found`.
- `a text that is not whole says so`.
- `each refusal has its text`: the table above, by status.
- `a link for another database is not followed`: no `/api/node` request.
- `a title with markup stays text`: a row labelled `<img src=x onerror=alert(1)>` adds no `img` element.

In `workspace.test.cjs`:

- `the briefing holds no command`: the text of `agentPayload` holds no "hades --db" and no code block.

- [ ] **Step 2: See them fail**

Run: `node crates/hades-frontend/web/tests/viewer-start.test.cjs`
Expected: a failure, because the page asks `/api/databases`.

- [ ] **Step 3: Write the page**

- [ ] **Step 4: Run the four Node tests and the gates**

Expected: all pass.

Run: `git grep -nE '/api/(databases|graphs|graph-data|expand|content)|hades --db' -- crates/hades-frontend/web ':!crates/hades-frontend/web/tests'`
Expected: no line.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend/web .github/workflows/ci.yml CHANGELOG.md
git commit -m "Open the viewer from a document, a file or a search hit (g9 step 2)"
```

---

### Task 10: The whole viewer with no `hades`, and the documents (waits on g9 step 1, Task 8)

A reviewer can accept this alone: the real `hades-viewer` program is run against a fake endpoint inside the test, on a `PATH` with no `hades`, and no secret leaks. The documents describe what now exists. Its proof is local, and CI runs the same test.

**Files:**
- Create: `crates/hades-frontend/tests/support/fake_endpoint.rs`, `crates/hades-frontend/tests/viewer_without_hades.rs`
- Modify: `.github/workflows/ci.yml:113` (`--test viewer_without_hades`)
- Modify: `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `docs/guided-reading.md`, `docs/installation.md`, `docs/mcp-deployment.md`, `deploy/systemd/README.md:432-498`, `README.md:139-190` and `:308`, `CHANGELOG.md`

**Interfaces:**
- Consumes: the finished binary, as `env!("CARGO_BIN_EXE_hades-viewer")`. The identity folder of design 5.2. The reply files of Task 5.
- Produces, in `fake_endpoint.rs`:

```rust
pub struct FakeEndpoint { pub url: String, /* private */ }
impl FakeEndpoint {
    /// TLS 1.3 with the hybrid groups, on loopback, port 0, inside this process.
    /// `client` is the certificate it requires. Answers from testdata/viewer/replies.
    pub async fn start(client: Option<CertificateDer<'static>>) -> Self;
    pub fn calls(&self) -> Vec<RecordedCall>;       // tool, arguments, bearer token
    pub fn refuse_all(&self, text: &str);           // every call answers isError with this text
}
```

**The test's setup.** A temporary identity folder with a token made of a marker word, a client certificate and its key from `rcgen`, and the endpoint's certificate. `PATH` is an empty temporary folder. The environment is cleared but for `PATH` and `HOME`, and `HOME` is a temporary folder. The program binds `127.0.0.1:0`. Its stdout and stderr go to files. A guard kills the process, by its own id, when the test ends or panics. Each wait has a 20 s limit.

- [ ] **Step 1: Write the tests**

- `the_viewer_works_with_no_hades_program`: read the link from stdout, open it, then call `/`, `/api/start`, a list, a search, a passage, a node, its neighbors and a text. Each is 200 and holds the rows of the reply files. Every recorded call after `orient` has `db` equal to the name `orient` gave. It fails if any route still starts a program.
- `no_secret_leaves_the_process`: after that same pass, and after a pass where every call is refused and one with the endpoint gone, search every response body and header, the whole of stdout and stderr, every embedded asset, and the process's own command line from `/proc`. None holds the token, or any line of the key file. stderr holds neither the link key nor the cookie. The endpoint saw the token only in the `authorization` header, and no request line holds it.
- `a_key_others_can_read_stops_the_start`: `client.key` with mode 0640, then `client.token` with mode 0640. Each exit is nonzero, stderr names the file, the endpoint saw no connection, and nothing was printed to stdout.
- `an_endpoint_with_another_certificate_stops_the_start`.
- `the_certificate_is_presented`: the fake requires the client certificate. With both files the start works. With both removed it fails.
- `a_changed_database_is_a_refusal`: after the start, `refuse_all` with the text of `held_name`. `/api/list` is 403 with that text and no rows.
- `a_bind_off_loopback_stops_the_start`: `--bind 0.0.0.0:0`. The endpoint saw no connection.
- `a_signal_stops_the_viewer`: SIGTERM to the test's own child gives exit code 0 within 5 s.

- [ ] **Step 2: Run them**

Run: `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3 cargo test -p hades-frontend --test viewer_without_hades`
Expected: 8 passed.

These tests come after the code, so prove that two of them can fail. Add a log line with the request headers in `mcp_client.rs`, and see `no_secret_leaves_the_process` fail. Take the line out by editing the file. Then move `/api/list` outside `guard`, and see `no_route_runs_without_the_cookie` of Task 8 fail. Put it back. The commit message says both were seen.

- [ ] **Step 3: Write the documents**

| Document | Change |
|---|---|
| `docs/frontend-workspace.md` | The start section gives the two settings, the identity folder, the link and the cookie. Line 7 says the viewer is a client of the MCP endpoint. The guided reading section goes. The "Map the home folder" section from g13 stays. New: what the cookie does not stop. Another program that listens on a loopback port and that the person opens in the same browser receives the cookie, because browsers share cookies between ports. |
| `docs/viewer-limits.md` | The table becomes the bounds of Task 8. The part on child processes and the measurement section go. The JSON in `docs/benchmarks/` stays as history. |
| `docs/guided-reading.md` | One note at the top: the front end serves no reading page until g10. The backend keeps every reading and the two tools. The start section keeps the daemon and drops the viewer. The test section keeps `tests/reading.rs` and drops the browser run. |
| `docs/installation.md` | The viewer goes on the user's machine, alone. It needs no `hades`. |
| `docs/mcp-deployment.md` | A short part, "The front end as a client": it holds the person's entry, and no other process uses that entry. It uses the example names `laptop` and `reader`. |
| `deploy/systemd/README.md`, the interim section | The note below, at the top. The rest of the section stays until s46. |
| `README.md` | "Explore existing knowledge" gets the new start command. "Read and review a document" says the desk returns with g10. The table row for `crates/hades-frontend` says it is an MCP client. |

The start command in the documents:

```bash
hades-viewer serve --mcp-endpoint https://<endpoint>/mcp --identity-dir <identity folder>
```

The note for `deploy/systemd/README.md`:

```
This section describes the viewer from before g9 step 2. A newer `hades-viewer`
does not have the flags this unit passes, and it will not start here. Keep the
viewer binary that is installed on this host, and leave the `hades-viewer` line
out of an update, until g9's deploy step removes this unit.
```

- [ ] **Step 4: Run every gate, all Node tests and the script tests**

Expected: all pass. `test_codex_removed.py` is still green.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-frontend .github/workflows/ci.yml docs deploy README.md CHANGELOG.md
git commit -m "Prove the viewer runs with no hades program, and document it (g9 step 2)"
```

---

## After the last task

Two checks need a person, and they belong to s46, where a real endpoint and a real identity folder exist:

1. In a browser, the network panel shows requests to loopback only. Task 6 pins the policy header that enforces it.
2. The daemon's log shows the viewer's calls under the person's entry. Task 10 pins `db` on every call at the fake endpoint. The present log line names the caller and the tool and not the database (`mcp_server.rs:1370`), so the design's check "the daemon's log shows `db`" cannot be made from it. This plan does not add the field.

## Calls of mine

1. **The Codex removal comes first, in three tasks.** It waits on nothing. Design call 32 puts it in this step because the viewer's chat route needs `hades-core`. Removing the route first frees both halves.
2. **A config with the chat on stops every `hades` command, not only the daemon.** They share one loader.
3. **The search test holds an exact list.** The design's list of files that may name Codex was short. An exact list fails on a new use and on a stale entry.
4. **The browser test of guided reading and the viewer benchmark are deleted.** Both drive a viewer that no longer exists. A script that cannot pass is worse than none, and git keeps them.
5. **A link that works once, and a cookie that lives as long as the process.** A person who loses the cookie restarts the viewer. A second link would need a second way to ask for one.
6. **The cookie is `SameSite=Strict`.** A link to a view that is followed from another site shows the 401 text first. Opening it from the address bar works. The other way, `Lax`, is friendlier and weaker.
7. **Every API request names its database in a header.** It is the present stale-tab check, applied to reads too.
8. **The chunk of a hit is looked up when the hit is opened.** The other way asks up to 10 times for each search.
9. **A named graph is a filter for growth, not a list of nodes.** No tool can list its nodes, and g9 adds none.
10. **A route may take 75 s.** The endpoint ends a call at 60 s, and the page then gets the endpoint's own answer.
11. **The viewer connects before it opens its port.** A wrong folder or address is then an error in the terminal and not a page that shows nothing.
12. **The skip list becomes a JSON file that two crates test against.** It replaces the one test in g13's walker that needs `hades-core`.

## Decisions for the owner

None. The design ruled on every choice that changes what is built.

## Notes for the pull request

- `CLAUDE.md`, the `hades-frontend` bullet under Architecture, is stale after this. It says the viewer shells out to `hades` and consumes the CLI's JSON. The design's wording: "Depends on no other HADES crate on purpose. It is a client of the MCP endpoint and consumes only its tool contract. Keep it that way."
- Do not install the new `hades-viewer` on the backend host before s46. "Before the first task" gives the reason.
- The guided reading desk has no page from the new viewer until g10. The owner picked that as `g9-tunnel-retire`, `read-first`. The backend loses no reading.
- An MCP client on the shared login with no default database must now name `db` on `reading_context` and `reading_propose`.
- The endpoint has one tool fewer: 27, where the design says 25. g13 added two.
- `docs/audits/repros/api_inventory.py` reads source files that this change deletes. It is the repro of a dated audit, and no test runs it. It no longer runs on the new tree.
- `config/examples/guided-reading-claude-settings.json` is left alone. s45 owns that folder's hook examples.

## Not verified

- Nothing was built and no test was run for this plan. Every claim about the code comes from reading it at `4c2ab23`.
- `mcp_client.rs`, `map/` and the filled seam did not exist when this was written. Their names come from the plans of g13 step 1 and g9 step 1.
- That the page works under the policy header in a real browser. The inline style and the blob worker were found by reading the page and the vendored libraries. `browser-smoke.cjs` is the check, and it needs Playwright, which CI does not install.
- How large the documents in a user's database are. A text over 2 MiB in one reply is refused by the endpoint, and the page then shows no text for it. g10's own text tool reads in parts.
- Whether any script outside the repository uses `hades-viewer dump`.

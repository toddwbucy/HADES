# g16: read Claude Code conversations. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hades-viewer conversations` puts the talk of Claude Code sessions into the user's own database, without the secrets it recognizes, linked to files and pull requests.

**Architecture:** `hades-frontend` gets a module `conversations`. It reads the `.jsonl` files, keeps the talk, takes out private paths and secrets, cuts the talk into parts, and sends the parts that changed. `hades-core` gets a module `conversations` with two operations. `conversation_put` stores one part as a row in `documents` with chunks and vectors, and its links. `conversation_forget` removes a conversation, or named parts of it. `db_query` gets a filter on any field that the schema declares.

**Tech Stack:** Rust 1.98.1, edition 2024. ArangoDB 3.12. `regex` (already in the workspace) becomes a dependency of `hades-frontend`. Nothing else is new.

**Spec:** `docs/superpowers/specs/2026-12-29-g16-conversations-design.md` (approved on the hub as q-my8t8sd4, 2026-12-29).

**Check (hub step s64):** a planted password is not in the database, a second run over unchanged files adds nothing, and a conversation links to the files that it changed. The test `account_wall_conversations` (Task 8) is that check, from end to end with logins on.

**Not in this plan:** exports of claude.ai and ChatGPT, a timer, a screen, any deploy, and any reading of real conversations by a test.

## Where this plan differs from the design

| The design says | This plan builds | Why |
| --- | --- | --- |
| A part marked `speaker: helper` can be left out of a search. | Each report of a helper agent is a part of its own, in a second series of numbers. | A mark on a part works only if the part holds nothing else. It also keeps the parts of the talk free of long reports. |
| An exchange is never cut. | An exchange over 100,000 characters is cut between two messages, and a single message over that at a line end. | One request has 60 seconds, and a part must be embedded in that time. The longest exchange of the session I measured has 63,521 characters of talk, so a cut is rare. |
| `db_query` gets a filter for the kind. | A filter on any field that the database's schema declares, for conversations and for every other row. | The owner asked for it on 2026-12-29. One project's conversations could not be searched alone otherwise. |
| `conversation_forget` removes one conversation. | It also takes `parts`, a list of part keys. | When a file becomes private later, single parts have to go, also when the session's file is no longer on the disk. |
| The settings file names secret files and the sessions folder. | Two new entries in the map's `map.yaml`: `secrets` (a list) and `conversations` (one folder). | One settings file is the promise. A second file could disagree with it. |

## Decided by the owner

The final reports of helper agents go in, marked as helper reports (hub c-my8t8sbd, 2026-12-29). The approved design still calls this open.

A search can filter by any declared field. The approved design has only the kind.

## What a session's file holds

I counted record types and field names in one session (versions 2.1.346 to 2.1.358). No text was taken into this plan.

| Wanted | Where it stands |
| --- | --- |
| Typed by the person | `type: user`, `origin.kind: human`. `message.content` is text, or a list whose `text` blocks count |
| Claude's answer | `type: assistant`, blocks with `type: text` |
| Report of a helper agent | `type: user`, `origin.kind: peer`, `origin.handback: true`, text in `origin.handbackReportText` |
| File changed or read | `type: assistant`, block `tool_use` with the name `Edit`, `Write`, `NotebookEdit` (changed) or `Read` (read), path in `input.file_path` or `input.notebook_path` |
| Pull request | `type: pr-link`, fields `prNumber`, `prRepository` |
| Title | the last `custom-title` (`customTitle`), else the last `ai-title` (`aiTitle`) |
| Time, folder, branch, message id | `timestamp`, `cwd`, `gitBranch`, `uuid` |

Left out by rule: `isMeta`, `isCompactSummary`, `isSidechain`, `isVisibleInTranscriptOnly`, `isApiErrorMessage`, blocks of `thinking`, `tool_result` and `image`, other sessions' messages (`origin.kind: peer` without `handback`), notices (`task-notification`), and every other record type.

**Two limits of the links, and the guide names both.** A file that was changed by a shell command has no record with a path, so it gets no link. A link needs a file that is on the map, so a file in a temporary folder, a closed folder or a deleted worktree gets none.

## Global Constraints

- Worktree `s64-build`, branch `feat/g16-conversations-reader`, made from main after PR 310 is merged. Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or the approved design.
- Gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --lib --bins`. On the build machine cargo needs `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`.
- Tests with ArangoDB run only in CI, through `with_temp_db` or `with_temp_accounts`. The embedder is the fake that the tests have.
- **No test and no agent reads the real `~/.claude`.** Fixtures are written by hand, with made-up names.
- **No secret, private path or conversation text is in an error, a log line or the summary on stdout.** `--show` alone prints text. A find is told by its kind and count.
- The order is fixed: private paths out, then secrets out, then cut into parts, then hash, then send. Titles, branch names and repository names go through the same two filters.
- `hades-frontend` names no `hades_core` item outside tests. JSON fixtures in `crates/hades-core/testdata/conversations/` are the contract.
- Both operations are `AccessTier::Provisioning` and `WriteScope::Other`, and are refused with `ACCESS_DENIED` to a client without its own database account, as `home_put` is.
- Every text that an MCP client reads is in catalog voice. `DIRECTIVE_PHRASES` in `mcp_protocol_tests.rs` is the gate.
- Deleting is permanent, and the guide and `--yes` help say so in the words of "Deleting is permanent" in `docs/frontend-workspace.md`.

## Review Focus

1. A secret that is cut by a part's edge, or that stands JSON-escaped, URL-encoded or in base64. Expected: it is gone. (Task 3)
2. A session that is being written while it is read, so its last line is half a record. Expected: the half line is left for the next run, and nothing is refused. (Task 2)
3. A folder that becomes private after its conversations were sent, when the `.jsonl` file is no longer on the disk. Expected: the conversation is removed all the same. (Task 7)
4. A run that is killed between two parts. Expected: the next run sends the rest, and no part is there twice. (Task 7)
5. Two session files that begin with the same messages. Expected: each message is in the graph once. (Task 4)

## File structure

| File | Its one job |
| --- | --- |
| `crates/hades-frontend/src/conversations/mod.rs` | The command: arguments, order of the steps, what is printed |
| `.../conversations/record.rs` | One `.jsonl` file to typed messages. The only place that knows the format |
| `.../conversations/clean.rs` | Private paths and secrets out of a text |
| `.../conversations/parts.rs` | Messages to parts, keys and hashes |
| `.../conversations/state.rs` | The local file that says what was sent |
| `.../conversations/send.rs` | Compare, send, remove |
| `crates/hades-core/src/conversations/{mod,model,put,forget}.rs` | The two operations |
| `config/schemas/home.yaml` | Collections, edge definitions, named graph |

---

### Task 1: Collections and the shape of the two operations

**Files:**
- Modify: `config/schemas/home.yaml`, `crates/hades-core/src/dispatch.rs`, `crates/hades-core/src/service.rs`, `crates/hades-core/src/home/links.rs` (`is_authored`)
- Create: `crates/hades-core/src/conversations/{mod,model}.rs`, `crates/hades-core/testdata/conversations/{put_call,put_reply,forget_call,forget_reply}.json`
- Test: `crates/hades-core/src/conversations/model.rs`, `crates/hades-core/src/schema_apply.rs`

**Interfaces, produced:**

```rust
pub const CONVERSATIONS: &str = "conversations";
pub const PULLS: &str = "pull_requests";
pub const PARTS: &str = "conversation_part_edges";
pub const PART_FILES: &str = "conversation_file_edges";
pub const PART_PULLS: &str = "conversation_pull_edges";
pub const SOURCE: &str = "claude_code";
pub const MAX_PART_BYTES: usize = 512 * 1024;
pub const MAX_PART_LINKS: usize = 1_000;

#[serde(deny_unknown_fields)]
pub struct PutParams {
    pub conversation: String,         // 32 lowercase hexadecimal characters
    pub part: String,                 // t0001.. (talk) or h0001.. (helper), 4 to 6 digits
    pub sha256: String,               // of the canonical JSON of `body`
    pub body: Option<PartBody>,       // absent: only ask whether this hash is held
}
#[serde(deny_unknown_fields)]
pub struct PartBody {
    pub title: String, pub project: String, pub branch: Option<String>,
    pub started_at: String, pub ended_at: String,   // of the part
    pub speaker: Speaker,             // "talk" | "helper"
    pub text: String,
    pub files: Vec<FileLink>,         // key: map key, how: "changed" | "read", count: u32, last_at
    pub pulls: Vec<PullLink>,         // repository, number: u64
}
#[serde(deny_unknown_fields)]
pub struct ForgetParams { pub conversation: String, pub parts: Option<Vec<String>>, pub dry_run: bool }
```

`DaemonCommand::ConversationPut(PutParams)` is `conversation.put` and `ConversationForget(ForgetParams)` is `conversation.forget`. `project` is the name of the folder that the session was started in, such as `HADES`, and never a path. `body` has no path at all. Two folders of the same name are one project in a filter.

- [ ] **Step 1: Tests first.** `a_put_with_an_unknown_field_is_refused`, `a_part_key_has_one_shape` (accepts `t0001`, `h123456`, refuses `t1`, `x0001`, `t0001/`), `the_debug_form_of_a_put_holds_no_text`, `the_fixtures_parse_as_the_calls`, `both_operations_are_provisioning_and_other`, and in `schema_apply.rs` `home_schema_holds_the_conversation_collections` (five collections, three edge definitions, all three in `home_map`, none in `relation_order`).
- [ ] **Step 2:** Run `cargo test -p hades-core --lib conversations`. Expected: does not compile, the module is missing.
- [ ] **Step 3:** Write the schema as in section 4 of the design. In `home.yaml`, `documents` also gets `lookup_fields: [kind, source, project, speaker, branch, started_at]`. The test that compares the code layer with `codebase.yaml` then allows `documents` to declare more there. Write the types, and a `check(&PutParams) -> Result<(), HandlerError>` that bounds sizes before any query. Texts of a refusal name the field and repeat no value. Write `Debug` by hand for `PartBody`: sizes only. `fallback_payload` in `service.rs` returns `None` for a put, as for `home.put`. `is_authored` returns false for the three new edge collections.
- [ ] **Step 4:** Run the same command and `cargo test -p hades-core --lib schema_apply`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: shape of the conversation operations`.

### Task 2: Read one session's file

**Files:** Create `crates/hades-frontend/src/conversations/record.rs` and fixtures `crates/hades-frontend/testdata/conversations/*.jsonl`.

**Interfaces, produced:**

```rust
pub struct Session { pub id: String, pub title: Option<String>, pub messages: Vec<Message>,
                     pub pulls: Vec<Pull>, pub unknown: BTreeMap<String, u64>, pub bytes_read: u64 }
pub struct Message { pub uuid: String, pub at: String, pub cwd: String, pub branch: Option<String>,
                     pub from: From, pub text: String, pub files: Vec<Touched> }
pub enum From { Person, Claude, Helper }
pub struct Touched { pub path: String, pub changed: bool }
pub struct Pull { pub repository: String, pub number: u64, pub at: String }
pub enum Refused { MissingField { kind: &'static str, field: &'static str }, BadLine { line: u64 }, NotAFile, TooLarge }
pub fn read_session(file: std::fs::File) -> Result<Session, Refused>;
```

- [ ] **Step 1: Tests first**, one fixture each: `the_talk_is_kept_and_the_rest_is_left_out` (one record of every row of the table above and one of each kind that is left out; asserts the exact texts), `a_helper_report_is_known_by_handback`, `a_message_of_another_session_stays_out`, `an_unknown_type_is_counted`, `a_known_type_without_its_field_refuses_the_session` (each of `uuid`, `timestamp`, `cwd`, `message`), `a_half_last_line_is_left_for_the_next_run`, `a_broken_line_in_the_middle_refuses_the_session`, `the_same_uuid_twice_counts_once`, `a_tool_result_never_reaches_a_message` (plants a word in a tool result, a thinking block and an image, and looks for it in the `Debug` form of the whole session).
- [ ] **Step 2:** Run `cargo test -p hades-frontend conversations::record`. Expected: does not compile.
- [ ] **Step 3:** Implement line by line with a bounded reader: a line over 64 MiB refuses the session. A file is opened as `map/open.rs` does it, with no link followed. A `user` record without `origin` and with a text (old versions) counts as `Person` only if `promptSource` is present. If not, the record is counted as `user without origin`.
- [ ] **Step 4:** Same command. Expected: PASS. Commit `feat: read a Claude Code session file`.

### Task 3: Take private paths and secrets out

**Files:** Create `.../conversations/clean.rs`. Modify `crates/hades-frontend/src/map/settings.rs` (two entries), `crates/hades-frontend/Cargo.toml` (`regex.workspace = true`).

**Interfaces, produced:**

```rust
// Settings gains: pub secrets: Vec<String>, pub conversations: Option<String>
pub struct Cleaner { /* private */ }
impl Cleaner {
    pub fn new(root: &Path, settings: &Settings) -> anyhow::Result<Self>; // reads the named secret files
    pub fn clean(&self, text: &str) -> (String, Finds);
    pub fn is_withheld(&self, path: &Path) -> bool; // in a private or closed folder
}
pub struct Finds { pub named: u64, pub shapes: u64, pub random: u64, pub private_paths: u64, pub folders: BTreeSet<String> }
```

`folders` holds every path below the home folder that the text names, so that Task 7 can find it when it becomes private later. It stays on this computer.

- [ ] **Step 1: Tests first.** `a_named_secret_is_removed_in_every_form` (as it is, JSON-escaped, URL-encoded, base64 of the value alone), `a_secret_file_with_name_and_value_lines_gives_each_value`, `a_secret_file_that_cannot_be_read_stops_the_run`, `a_secret_shorter_than_eight_characters_stops_the_run`, `known_shapes_go` (table: a private key block, `ghp_`, `github_pat_`, `sk-ant-`, `sk-`, `AKIA`, `xoxb-`, `hf_`, `glpat-`, a JWT, `Authorization: Bearer x`, `https://user:pass@host`, `password: x`, `"token": "x"`, `SECRET=x`), `ordinary_text_stays` (a commit id, a SHA-256, a uuid, "the token expired", "password rules", a key of the map), `a_long_random_string_goes_only_next_to_its_word`, `a_private_path_goes_in_each_spelling` (`/home/ann/Secret/x.md`, `~/Secret/x.md`, `$HOME/Secret/x.md`, `Secret/x.md`), `a_folder_with_a_like_name_stays` (`~/Secrets2`), `a_file_name_alone_stays`, `an_error_names_no_value`.
- [ ] **Step 2:** Run `cargo test -p hades-frontend conversations::clean`. Expected: does not compile.
- [ ] **Step 3:** Implement. Private paths first, then named values (longest first), then shapes, then random strings: 20 or more characters of letters and digits, mixed, within 40 characters after `password`, `passwd`, `secret`, `token`, `api key`, `api_key` or `credential`. Hex of 40 or 64 characters and uuids stay unless the word is directly before them with `:` or `=`. Replacements are `[private file]` and `[secret removed]`. Secret files go through the checks that the token file has in `access.rs` (owner, not writable by others), and a value is held only in memory.
- [ ] **Step 4:** Same command, and `cargo test -p hades-frontend map::settings`. Expected: PASS. Commit `feat: take secrets and private paths out of a conversation`.

### Task 4: Cut into parts

**Files:** Create `.../conversations/parts.rs`.

**Interfaces, consumed:** `Session`, `Message`, `Cleaner`. **Produced:**

```rust
pub const PART_CHARS: usize = 8_000;
pub const EXCHANGE_CHARS: usize = 100_000;
pub struct Part { pub conversation: String, pub part: String, pub sha256: String, pub body: serde_json::Value,
                  pub uuids: Vec<String>, pub folders: BTreeSet<String>, pub finds: Finds }
pub fn conversation_key(session_id: &str) -> String;   // first 32 hex characters of SHA-256("claude_code\0" + id)
pub fn parts_of(session: &Session, owned: &dyn Fn(&str) -> bool, clean: &Cleaner,
                key_of: &dyn Fn(&Path) -> Option<String>) -> Vec<Part>;
```

- [ ] **Step 1: Tests first.** `a_part_ends_after_the_exchange_that_reaches_8000`, `a_grown_session_changes_only_its_last_part` (add one exchange, compare keys and hashes), `helper_reports_have_their_own_series`, `each_text_says_who_speaks_and_when` (a line `Person, 2026-12-29 08:18:` or `Claude, ...` before each message), `an_exchange_over_the_limit_is_cut_between_messages`, `one_message_over_the_limit_is_cut_at_a_line_end`, `a_secret_across_a_cut_is_gone`, `a_message_that_another_session_owns_is_left_out`, `a_file_link_counts_and_says_changed_over_read`, `a_withheld_file_gives_no_link`, `the_hash_does_not_depend_on_map_order`.
- [ ] **Step 2:** Run `cargo test -p hades-frontend conversations::parts`. Expected: does not compile.
- [ ] **Step 3:** Implement. Each message is cleaned whole, before any cut. The body is written with sorted keys, and the hash is over those bytes. A pull request goes to the part whose time range holds its `at`, and once for each part.
- [ ] **Step 4:** Same command. Expected: PASS. Commit `feat: cut a conversation into parts`.

### Task 5: Store and remove a part

**Files:** Create `crates/hades-core/src/conversations/{put,forget}.rs`. Modify `crates/hades-core/src/pipeline/orchestrator.rs`, `crates/hades-core/src/home/apply.rs`. Test: `crates/hades-core/tests/conversations.rs`.

**Interfaces, produced:**

```rust
impl Pipeline { /// Text that is already there: chunk, embed and store, with no extractor.
    pub async fn process_text(&self, text: &str, doc_key: &str, fields: Map<String, Value>,
        chunker: &(dyn ChunkingStrategy + Send + Sync)) -> Result<usize, PipelineError>; }
pub async fn put(pool: &ArangoPool, config: &HadesConfig, params: PutParams) -> Result<Value, HandlerError>;
pub async fn forget(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError>;
```

A part's document key is `cv_<conversation>_<part>`. The reply of a put is `{"held": bool, "stored": bool, "chunks": n, "links": n, "not_on_map": n}`. The reply of a forget is `{"conversation", "parts": n, "links": {<collection>: n}, "removed": bool}`. The document row carries `kind`, `source`, `project`, `speaker`, `branch`, `started_at`, `ended_at`, `title`, `conversation` and `part`. A chunk row is reached through its `parent_key` and carries none of them.

- [ ] **Step 1: Tests first** (they run in CI): `a_part_is_a_document_with_chunks_and_links`, `the_same_hash_again_writes_nothing` (compares `_rev` of every row), `a_changed_part_replaces_its_own_rows` (chunks, vectors, edges of the old text are gone), `a_link_to_a_file_that_is_not_mapped_is_counted_and_not_made`, `a_failed_embedding_leaves_the_old_part`, `forget_leaves_no_row` (reads every collection for the conversation key), `forget_of_named_parts_keeps_the_others`, `a_dry_run_changes_nothing`, `an_authored_link_to_a_part_is_counted`, `a_pull_request_without_parts_goes`, `a_file_that_becomes_private_loses_its_conversation_links` (through `home_apply`), `a_home_read_and_home_forget_leave_conversations_alone`.
- [ ] **Step 2:** Run `cargo test -p hades-core --features test-support --test conversations --no-run`. Expected: does not compile.
- [ ] **Step 3:** Implement. The embedding comes first and outside the transaction. One transaction then writes the document, chunks, vectors, conversation row and edges, and removes what the old part had. The hash on the document row is written in it, so a killed request leaves either the old part or the new one. `process_text` shares `embed_text` and `store` with `process_inner`, by giving them an `ExtractResult` that holds only text. Two puts to one part at once: the later one gets the database's conflict and the client tries again.
- [ ] **Step 4:** Same command compiles, and `cargo test --workspace --lib --bins` passes. Commit `feat: store and remove a conversation part`.

### Task 6: Filter a search by any declared field

It stands alone: it needs no conversation, and it could be merged first.

**Files:** Modify `crates/hades-core/src/schema_apply.rs`, `crates/hades-core/src/dispatch.rs` (`db_query`, `db_lookup`), `crates/hades-core/src/db/vector_rank.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, the CLI's `db query` arguments, `docs/declarative-schema.md`, `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`. Test: `crates/hades-core/tests/search_filter.rs`.

**What a declared field is.** The rule that `db_lookup` has today: the collection has a persistent index that begins with the field, and `lookup_fields` in the schema file makes it. So a new filter needs a line in the schema file and `hades schema apply`, and no new code. A field that holds a list, such as tags, is declared as `tags[*]`. `schema_apply.rs` accepts that one form of array index from now on.

**Interfaces, produced:**

```rust
pub const MAX_FILTERS: usize = 8;
pub const MAX_FILTER_VALUES: usize = 50;
/// `db_query` takes `filter: Option<BTreeMap<String, FilterValue>>`. All of them must hold.
#[serde(untagged)]
pub enum FilterValue {
    Is(Scalar),                                        // "project": "HADES"
    AnyOf(Vec<Scalar>),                                // "project": ["HADES", "WeaverTools"]
    Not { not: Scalar },                               // "speaker": {"not": "helper"}
    Range { from: Option<Scalar>, to: Option<Scalar> } // "started_at": {"from": "2026-12-01"}
}
pub enum Scalar { Text(String), Number(serde_json::Number), Flag(bool) }
/// On the metadata collection of the profile: `documents`, or `codebase_files`.
pub async fn declared_fields(pool: &ArangoPool, collection: &str) -> Result<Vec<String>, HandlerError>;
```

`from` is included and `to` is not. A row that lacks the field matches only a `not`. A declared list field matches when the list holds the value.

- [ ] **Step 1: Tests first.** In CI, on rows written by hand:
  - `one_project_alone`: 200 parts of project A rank above one part of project B, and `project: B` gives that one
  - `two_filters_must_both_hold`, `any_of_two_values`, `a_not_also_gives_rows_without_the_field`, `a_range_of_dates`, `a_declared_list_field_matches_one_of_its_values`
  - `a_field_that_a_schema_declares_later_can_be_used_at_once` (a made-up field `mood`, no code names it)
  - `an_undeclared_field_is_refused_and_the_declared_ones_are_named`
  - `a_filter_on_the_code_profile_uses_the_fields_of_codebase_files`
  - `figures_follow_the_filter`
  - `a_filter_that_matches_nothing_gives_no_result_and_no_error`
  - `without_a_filter_the_request_and_the_answer_are_as_before`

  Without a database: `a_field_name_is_bound_and_never_written_into_the_query` (a name with a quote, a space, `[*]` or a leading `_` is refused before any query), `limits_of_a_filter`.
- [ ] **Step 2:** Run `cargo test -p hades-core --features test-support --test search_filter --no-run`. Expected: does not compile.
- [ ] **Step 3:** Implement. The filter comes first and the ranking after it, never the other way: the rows of the metadata collection that match are found through the declared index, then their vectors through the index on `parent_key` or `file_key`, and those are ranked exactly. The bounds of today's scan hold for them. `ranking_reason` is `filter`. A request with `ranking: index` and a filter is refused with a reason. A database that is bound to a model profile refuses a filter, as it refuses `hybrid`. The reply repeats the filter that was applied in `filter`.
- [ ] **Step 4:** The description of the tool's argument: "Conditions on declared fields of the collection, such as `{\"project\": \"HADES\"}`. A field is declared by an index in the database's schema, and a refusal names the declared ones." On the command line: `hades db query "..." --filter project=HADES`, repeatable, and `--filter-json` for the other forms. `orient` lists the declared fields of each profile, so a client can see them before it searches.
- [ ] **Step 5:** Same command compiles, `cargo test --workspace --lib --bins` passes. Commit `feat: filter a search by any declared field`.

### Task 6b: The two MCP tools and what a hit shows

**Files:** Modify `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `crates/hades-core/src/dispatch.rs`, `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`.

**Interfaces, produced:** tools `conversation_put` and `conversation_forget`. A hit from a conversation carries `kind`, `speaker`, `project`, `title`, `conversation`, `part`, `started_at`, `ended_at`.

- [ ] **Step 1: Tests first.** Both tools in the tool list, unknown fields refused, dispatched frames equal to the fixtures. In CI: `without_a_filter_both_come_by_rank`, `a_hit_of_a_conversation_shows_its_date`, `only_files_with_a_not` (`kind: {"not": "conversation"}`).
- [ ] **Step 2:** Run `cargo test -p hades-cli --bins mcp_protocol`. Expected: FAIL, the tools are missing.
- [ ] **Step 3:** Implement. The description of `db_query` says: "A hit with `kind: conversation` is a record of what was said on its date." Descriptions of the two tools follow `home_put` and `home_forget`, and say that removal is final.
- [ ] **Step 4:** Same command. Expected: PASS. Commit `feat: conversation tools`.

### Task 7: The command

**Files:** Create `.../conversations/{mod,state,send}.rs`. Modify `crates/hades-frontend/src/main.rs`, `crates/hades-frontend/src/map/mod.rs` (make the settings, root and endpoint helpers visible to the new module).

**Interfaces, produced:**

```rust
pub(crate) trait TalkBackend {
    async fn put(&self, arguments: Value) -> Result<Value, ToolError>;
    async fn forget(&self, arguments: Value) -> Result<Value, ToolError>;
    async fn map(&self) -> anyhow::Result<Stored>;
}
// state.rs: <identity folder>/conversations.json, mode 0600, replaced by rename
pub struct State { pub database: String, pub conversations: BTreeMap<String, Known> }
pub struct Known { pub session: String, pub cwd: BTreeSet<String>, pub uuids: BTreeSet<String>, pub parts: BTreeMap<String, KnownPart> }
pub struct KnownPart { pub sha256: String, pub folders: BTreeSet<String> }
```

The commands are those of section 6 of the design. `forget` lists, and removes with `--yes`. `--dry-run` starts no write. The summary on stdout holds numbers only.

- [ ] **Step 1: Tests first**, with a fake backend that records each request: `a_second_run_sends_nothing`, `a_grown_conversation_sends_one_part`, `a_conversation_in_a_private_folder_is_counted_and_not_named`, `a_conversation_that_visits_a_private_folder_is_withheld` (one message with such a `cwd` is enough), `a_folder_made_private_later_removes_its_conversations`, `the_same_when_the_session_file_is_gone`, `a_part_that_names_a_file_made_private_is_sent_again_without_it`, `such_a_part_is_removed_when_the_session_file_is_gone`, `a_run_killed_between_parts_goes_on` (state is written after each part), `a_lost_state_sends_no_body_for_held_parts`, `a_state_of_another_database_is_refused`, `a_session_file_that_is_gone_removes_nothing`, `privacy_comes_before_sending` (every removal precedes the first body), `settings_that_change_during_the_run_stop_it`, `forget_without_yes_only_lists`, `a_forgotten_conversation_stays_away` (its uuids stay in the state with a mark, and only `conversations --again <id>` sends it anew), `dry_run_writes_nothing`, `no_request_and_no_output_holds_the_planted_words`.
- [ ] **Step 2:** Run `cargo test -p hades-frontend conversations`. Expected: does not compile.
- [ ] **Step 3:** Implement in this order: settings, state, sessions sorted by first time and then id, owners of uuids, removals, then puts one after another. A refused session is named by its id and reason, the others go on, and the command ends with an error code. The root of the sessions is `conversations` of the settings, else `<home>/.claude/projects`, and only files `<folder>/<uuid>.jsonl` directly below a project folder are opened, so the step by step records of helper agents are not.
- [ ] **Step 4:** Same command. Expected: PASS. Commit `feat: hades-viewer conversations`.

### Task 8: End to end, and the guide

**Files:** Create `crates/hades-cli/tests/fixtures/conversation_outcomes.rs` (as `home_read_outcomes.rs` is included). Modify `docs/frontend-workspace.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`.

- [ ] **Step 1: Test** `account_wall_conversations`, over the real MCP endpoint with two users and an agent entry: plant a password, a token and a named secret, map a made-up home, send a session, then assert:
  - no planted value in any collection, in the user's folder of copies, or in the captured log of the endpoint
  - a second run sends no body, and no `_rev` changed
  - one more exchange changes one part
  - the part links to the file that was changed, also after the file was renamed and mapped again
  - `db_query` with the filter `project` gives the passage with its date, and the filter for another project does not
  - the second user finds nothing, and the agent's put and forget are refused with `ACCESS_DENIED`
  - `forget --yes` leaves no row, chunk, vector or edge
- [ ] **Step 2:** Run `cargo test -p hades-cli --no-run`. Expected: it compiles. It runs in CI.
- [ ] **Step 3: The guide.** A section "Read your Claude conversations" in `docs/frontend-workspace.md`. Its first paragraph says that taking secrets out is a net and not a promise, and that the settings file is the promise. Then: a first run with `--dry-run` and `--show`, the two settings, what goes in and what stays out, the two limits of the links, private later, forgetting with the link to "Deleting is permanent", and which Claude folders to choose for notes and plans.
- [ ] **Step 4:** All gates. Expected: PASS. Commit `docs: how to read your Claude conversations`.

## Not verified

- The time to embed one part of 100,000 characters on the backend's card within the 60 seconds of a request. The first run after the deploy (s50) measures it. If it is too slow, `EXCHANGE_CHARS` goes down. A part that times out is told as failed and is sent again by the next run.
- Session files of versions other than the three counted. The dry run at the deploy shows how many are refused, before anything is sent.
- How fast a filtered search is when the filter matches very many rows. It then ranks them all, as the scan does today. The evaluation set is run before and after.
- Files have no `project` of their own in this step. A search with `project` gives conversations only. Giving files and code a project needs a rule for a renamed project folder, and that is a step of its own.

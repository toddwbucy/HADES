# g12 Step 2: The Saved Workspace's Vector and the Search List Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A save embeds the workspace's name, purpose and notes as one vector. A search on the `default` profile lists saved workspaces in a list of their own, beside passages and figures.

**Architecture:** The commit of a save builds the text and asks the embedder for one vector before its transaction opens. The transaction then writes the vector row with the node and the edges, or removes the old row when there is no new vector. The `default` collection profile names the two collections, so a workspace vector is only ever compared with a `retrieval.query` vector. `db.query` ranks them through `db::vector_rank::rank`, after the passages and the figures are finished.

**Tech Stack:** Rust 2024, serde, schemars, rmcp 3.x, ArangoDB 3.12 stream transactions, the PE-API v1 embedder over HTTP. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g12-saved-workspaces-design.md` on branch `docs/g12-saved-workspaces-design`, at `f4dca4f`. This plan builds its second build step (hub step s60): part 4, the search half of part 5, and the needs marked s60.

**Not in this plan:** the placement pass (s61). The Save control on the page (s62). A vector for a committed note. A command that rebuilds every saved vector at once.

## Before the first task

This branch was cut from g12 step 1 at `1b8c075`, which held a plan and no code of that step. Merge only `origin/` heads, after a `git fetch`.

| Merge | Before | It must hold |
|---|---|---|
| `origin/feat/g12-step1-save-as-node` | Task 1 | Its Tasks 1 and 2 |
| `origin/feat/s32-vector-index`, or `main` once it holds s32 | Task 2 | `db/vector_rank.rs` and `db/vector_index.rs`. At `69e96db` it does |
| `origin/feat/g12-step1-save-as-node` again | Task 5 | Its Tasks 3 to 6 |
| the same | Task 6 | Its Task 7 |
| the same | Tasks 7 and 8 | Its Tasks 8 to 10 |

The s32 and g8 branches both change `dispatch.rs`. Keep both sides. Tasks 1 to 4 can start before the later tasks of step 1 are done.

## Assumes from the step before

Check each row against the merged code before the task that uses it. Keep the behavior where a name differs.

**From s59** (`2026-12-24-g12-step1-save-as-node.md`, on this branch). No code of it existed when this plan was written.

| What this plan uses | Its task |
|---|---|
| `WorkspaceDraft`, `Held { name, purpose, notes, entries }`, `HeldNote { entry, text, added_by, added_at }` in `workspace/draft.rs` | 1 |
| `SAVED_NODES`, `SAVED_EDGES`, `SAVED_VECTORS`, `SAVED_GRAPH` in `workspace/model.rs`. `node_row(workspace, held, members, not_linked, first_saved_at, saved_at, stamp)` and the bounds in `workspace/save.rs` | 2 |
| `Saved` on the workspace row, and `saved` in its view | 3 |
| `saved_workspace_embeddings` in `config/schemas/home.yaml`. `with_saved(tag, f)` in `tests/saved_workspaces.rs` | 4 |
| `Prepared.save`, `read_save_layout`. The test helpers `setup`, `save` | 5 |
| `Tx::commit_save`, `SaveOutcome`, `stamp(proposal, committed_by, at)`, the check that a row carries the stamp of a save. The test helpers `commit`, `counts`, `row` | 6 |
| `Tx::retract_save`, `RetractOutcome`, `prepare_retract` for a save | 7 |
| `AGENT_READ_GRANTS`, which holds `SAVED_VECTORS` as `ro`. Two tests in `tests/account_wall.rs` | 8 |
| The texts of the workspace tools | 9 |
| `account_wall_saved_workspace_over_mcp`. Ontology part 8.4 and the three coverage rows | 10 |

**From s40**, read at `092e07a` with its Task 4 not yet committed: `decide(pool, request)` and `decide_in` in `workspace/store.rs`, `look_for_commit(pool, id, revision, operation)` and `Draft::prepare_commit(pool)` in `workspace/decide.rs`, `fetch_or_empty`, `db_error`, `Prepared`, `Tx::aql`. `look_for_commit` runs before the transaction and returns an empty `Prepared` for a proposal that is not pending.

**From s32**, read at `69e96db`:

| What this plan uses | Where |
|---|---|
| `rank(pool, cfg, &VectorSource, RankRequest, guard) -> Result<Ranked, RankError>` | `db/vector_rank.rs:233` |
| `VectorSource { collection, key_field, foreign_key }`, `VectorSource::figures`, `vector_sources()` | `db/vector_index.rs:114-160` |
| The figures part of `db_query`: `FigureOutcome`, `figure_budget`, `within_figure_budget`, `rank_figures`, `collection_exists`, `hybrid_rerank`, `error_chain`, `rank_failed` | `dispatch.rs:6221-6640` |

## What a save does with the vector

Steps 1 to 5 run before the transaction, so no lock is held while the embedder works.

| Order | What | Result |
|---|---|---|
| 1 | Is the database model-bound (`embedding_profile::admission::is_managed`) | Yes: no vector, and the embedder is not asked |
| 2 | The node and the vector row as they are | The text, its hash, the count of notes left out, and the model |
| 3 | The text of this save, cut to the length of the stored one | Same hash and same count: the stored vector stands. One look at `/v1/models` finds out whether the model changed |
| 4 | The backend's window, then the text that fits in it | The same hash as in 2 and the same model: the stored vector stands |
| 5 | One `embed` with task `retrieval.passage` | A new vector, or none with the reason |
| 6 | In the transaction, with step 1's other rows | See below |

| What came out | Vector row | Node |
|---|---|---|
| Kept | Untouched. Its hash and its model are read again under the lock | `vector_state: stored` |
| Made | Written by replace | `vector_state: stored` |
| Absent | Removed | `vector_state: absent`, with `vector_reason` |

So a search never lists a workspace by the vector of an older text. The save commits in all three cases.

**What the person sees when the embedder is away.** The commit succeeds. Its receipt says `vector_state: absent` and why. `workspace_list` and `workspace_state` say the same under `saved`. The workspace is not in the search list. The next save asks again, also when nothing changed.

### The rows

`saved_workspaces` gains these fields:

| Field | Meaning |
|---|---|
| `embed_text`, `embed_text_sha256` | The text sent to the embedder, and the sha256 of its UTF-8 bytes in lower-case hex. When the state is `absent`, the whole text with every note |
| `notes_left_out` | Notes that did not fit in the window |
| `vector_state`, `vector_reason` | `stored` and null, or `absent` and the reason |

A `saved_workspace_embeddings` row: `_key` (`<workspace id>_emb`, from `keys::embedding_key`), `workspace_key`, `embedding`, `model`, `dimension`, `task`, `text_sha256`, and `_hades`, the stamp of the save that made it. `model`, `dimension` and `embedding` are the fields that `TopK::insert` checks (`retrieval.rs:63-120`).

### The reasons

Fixed text. The error itself goes to the log and not into the graph, because it can hold a socket path.

| Case | `vector_reason` |
|---|---|
| Connection refused, no socket, or the backend broke off | `the embedder could not be reached` |
| No answer in time | `the embedder did not answer within the time a save gives it` |
| The backend refuses the text at every size tried | `the embedder refused the text` |
| Any other answer that is no vector | `the embedder answered with an error` |
| No ceiling reported, or name and purpose alone do not fit | `the embedder's window does not hold the name and the purpose` |
| Model-bound database | `this database is bound to a model, and a saved workspace has a vector only in a database that is not` |

### The bounds

| Constant, in `workspace/save_vector.rs` | Value | Why |
|---|---|---|
| `EMBED_BUDGET` | 15 s | For the look at the window and the embed call together |
| `COMMIT_RESERVE` | 45 s | What is left of `REQUEST_DEADLINE` for the transaction. The transport ends a request at 60 s (`mcp_server.rs:72`). Step 1's test allows the largest save 45 s |
| `MODEL_LOOK` | 2 s | For the one look at `/v1/models` when the text is unchanged |

- The budget is the smaller of 15 seconds and what is left of the deadline less 45 seconds. With no deadline it is 15 seconds.
- The window is `config.chunking.prechunk.resolve(max_seq_length)`, in bytes, as ingest reads it (`chunking/prechunk.rs:43-70`). No size is written in this code.
- An embedder reply is held to 256 KiB, as a query's is.
- Largest node row: under 288 KiB, up from 192. Largest vector row: about 45 KiB. The transaction of step 1 has about 6 MiB to spare.

## Calls of mine

Each can be overruled before the build starts.

1. **The text is the name, the purpose and each note, joined by an empty line.** No labels, such as "Purpose:". A label would be the same words in every vector.
2. **The oldest notes that fit are kept, and every note after the first that does not fit is left out.** The design says newest first and none cut.
3. **When the backend refuses a text as too long, the save tries again with half the size.** The window is a guess of 2 bytes a token. Ingest retries the same way.
4. **`vector_state` is two fields,** the state and the reason. A client can then test one word.
5. **An `absent` node keeps its whole text.** The design says "the exact text sent", and here nothing was sent. The text is what a later save or a rebuild needs.
6. **A failed embed removes the old vector.** The alternative is a hit whose text says something else.
7. **A members-only save asks `/v1/models` once.** It makes no embed call. The design says that a new model means a new vector at the next save, and this is how the save learns of it. If the look fails, the vector stays.
8. **The mark on the workspace row gains the text hash, the state and the reason.** Step 1 left the hash to this step, and the design's need 6 names it. The commit never trusts it: the agent account can write that row.
9. **15 seconds for the embedder.** A long ingest can hold the GPU longer. The save then has no vector until the next one.
10. **The search runs the workspaces last.** If time or the 1 MiB budget runs out, this list goes first.
11. **`off` wins over `unsupported_profile` on the `codebase` profile.** A model-bound database says `unsupported_profile` either way, as for figures.
12. **An entry shows `score` alone,** without `vector_score` and `keyword_score`. The design lists six fields.
13. **`embed_text` joins the bulk fields** that `db_get`, `graph_neighbors` and the other reads leave out unless they are named. It repeats the name, the purpose and the notes, up to 64 KiB for each workspace that holds a document.
14. **A discarded workspace's node stays in the list.** The design keeps the node in the graph, and the search reads the graph.

## Global Constraints

- The vector of a save is made with the `default` profile's `passage_task`. It is read from `CollectionProfile::get("default")` and never from `default_profile()`, which reads an environment variable.
- Only a save's commit writes `saved_workspace_embeddings`, and only a commit or a retract removes from it. Both are commit tier.
- No embedder call happens inside a transaction.
- Passages and figures are the same, byte for byte, with the workspace list on and off.
- No test contacts a real embedder or a GPU. Every test that commits a save, or searches, sets `config.embedding.service.socket` to a path in its own temporary folder. The compiled-in default is a port that a real embedder can hold.
- Collection names come from the profile or from the constants in `workspace/model.rs`. They reach ArangoDB as `@@name`. No request path is formatted by hand.
- Every read of stored rows is bounded in bytes before it is buffered: `fetch_or_empty`, `Tx::aql`, or `query_fold` with `FoldLimits`.
- Text an agent reads states what is held, how to get it, what it costs and what is refused. `directive_phrases` in `mcp_protocol_tests.rs` finds nothing in it.
- Comments explain why, and cite g12 where the code is new.
- Tests write only to databases made for the test. A proof marked CI runs in the pull request's job "Isolated database contracts". Nobody starts an `arangod` on the build machine.
- Every cargo command runs with `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`. The gates before each commit are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`.
- Each commit message ends with the attribution lines of the session that makes it.

## Review Focus

1. The embedder is stopped, or accepts the call and never answers. The save commits, says why it has no vector, and the search does not list it (Tasks 3 and 5).
2. The text changed and the embedder is away. The old vector is gone, and no hit shows the old text's score (Task 5).
3. A stored workspace vector is broken or from another model. The passages and the figures of the search are unchanged (Task 4).
4. A save is retracted, and the workspace deleted. No row is left in any of the three collections (Task 6).
5. Two saves of one workspace commit at once. The node and the vector row carry the same hash (Task 5).

## File Structure

| File | Change |
|---|---|
| `crates/hades-core/src/workspace/save_vector.rs` | New. The text, the call to the embedder, what comes out of it, the vector row |
| `crates/hades-core/src/workspace/save.rs`, `decide.rs`, `store.rs`, `mod.rs` | The vector in the commit, the retract, the node row, the mark and the receipt |
| `crates/hades-core/src/db/collections.rs`, `db/vector_index.rs` | Two profile fields and their vector source |
| `crates/hades-core/src/persephone/embedding.rs` | `served_model` in `ProviderInfo` |
| `crates/hades-core/src/dispatch.rs` | The `workspaces` list, `workspace_limit`, `embed_text` as a bulk field, `decide` with the config |
| `crates/hades-core/tests/workspace_search.rs` | New. The list, over planted rows |
| `crates/hades-core/tests/saved_workspaces.rs`, `account_wall.rs` | The vector of a commit and a retract |
| `crates/hades-core/tests/common/cursor_mock.rs`, `common/embedding_mock.rs`, `search_admission.rs`, `crates/hades-cli/tests/db_response_shapes.rs` | Fixtures: the new collections are absent, and a text can be refused |
| `scripts/test_isolated_database.py` | `workspace_search` joins `DATABASE_CONTRACTS` |
| `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `db.rs`, `db_search.rs`, `main.rs`, `tests/codebase_lifecycle.rs` | One argument, one flag, tool texts, the end to end test |
| `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`, `docs/codebase-graph-ontology.md`, `docs/bounded-retrieval.md`, `docs/mcp-deployment.md`, `deploy/systemd/README.md`, `CHANGELOG.md` | Documents |

The design lists the schema file under this step. Step 1 already declares the collection there, so nothing changes in it.

**Lists of known collections.** This step makes no collection. It writes the first rows in `saved_workspace_embeddings` and names two collections on a profile:

| List | Do they join it |
|---|---|
| `CollectionProfile` | Yes, on `default` only. Task 2 |
| `known_collections` (`db/collections.rs:201`), which makes `truncate` and `drop-collection` warn | Yes, both. Task 2 |
| `vector_sources` (`db/vector_index.rs:151`): the index step of a tree ingest, `create-index`, `index-status`, `index-verify` | Yes, the vectors. Task 2. No index is built below 2,000 rows |
| The agent account's grants (g8 build 3) | Already there. Step 1 set `ro` by name in `AGENT_READ_GRANTS`. That grant now guards real rows |
| The staged delete of a workspace (g8 build 2, Task 5) | No. A delete is refused while a save is committed, and the retract has removed the vector by then. Task 6 has the test |
| `ensure_document_collections` (`commands/ingest.rs:106`) and the document pipeline | No. Ingest never makes or writes them |
| `db.purge` (`dispatch.rs:2772-2800`) | No. A purge of a document touches no workspace |
| `db.stats`, `orient`, `status` | No. They count a profile's three main collections, and a workspace is not a document |
| `is_data_owned` (`workspace_setup/database.rs:170`) | No. A model-bound database does not hold the layer |
| `relation_order`, graph loading, training export | No |
| Backup and plain export (s33) | Nothing to do. They take every collection |
| g11's list of collections that are never a group on its map | Nothing to do. Its step 1 plan names `saved_workspace_embeddings` already |
| The coverage table in `docs/model-operation-vocabulary.md` | Two rows change, Task 8 |

---

### Task 1: The text of a save (waits on s59's Tasks 1 and 2)

Proof: local. Pure functions, no database and no embedder.

**Files:**
- Create: `crates/hades-core/src/workspace/save_vector.rs`
- Modify: `crates/hades-core/src/workspace/mod.rs`

**Interfaces:**
- Consumes: `Held`, `HeldNote` from `workspace/draft.rs`. The crate `sha2`, which `hades-core` has.
- Produces, `pub(super)`:

```rust
/// What stands for a saved workspace in search (g12).
#[derive(Debug, Clone, PartialEq)]
pub struct EmbedText { pub text: String, pub sha256: String, pub notes_left_out: u64 }

/// The name, the purpose and the notes, oldest first, joined by an empty line.
/// At most `budget` bytes. `None` when the name and the purpose alone pass it.
pub fn embed_text(held: &Held, budget: Option<usize>) -> Option<EmbedText>;
```

- A blank purpose is left out with its empty line. Every other part is as stored, not trimmed.
- Notes are taken in the order of `held.notes`. The first that does not fit ends the text, and it and every note after it count in `notes_left_out`. No note is cut.

- [ ] **Step 1: Write the failing tests** in `save_vector.rs`. `held(name, purpose, notes)` builds a `Held` with no entries.

```rust
#[test]
fn the_text_is_the_name_the_purpose_and_the_notes_oldest_first() {
    let text = embed_text(&held("Reading list", "Why models forget", &["first", "second"]), None).unwrap();
    assert_eq!(text.text, "Reading list\n\nWhy models forget\n\nfirst\n\nsecond");
    assert_eq!(text.notes_left_out, 0);
    assert_eq!(embed_text(&held("Only a name", " ", &[]), None).unwrap().text, "Only a name");
}

#[test]
fn notes_that_do_not_fit_are_left_out_whole_and_newest_first() {
    let held = held("n", "p", &["aaaa", "bbbbbbbb", "c"]);
    // "n\n\np" is 4 bytes, and each note adds 2 bytes and its own length.
    for (budget, text, left_out) in [
        (100, "n\n\np\n\naaaa\n\nbbbbbbbb\n\nc", 0),
        (22, "n\n\np\n\naaaa\n\nbbbbbbbb", 1),
        (20, "n\n\np\n\naaaa\n\nbbbbbbbb", 1),
        (19, "n\n\np\n\naaaa", 2), // "c" would fit, and is newer than one that does not
        (4, "n\n\np", 3),
    ] {
        let got = embed_text(&held, Some(budget)).unwrap();
        assert_eq!((got.text.as_str(), got.notes_left_out), (text, left_out), "{budget}");
    }
    assert_eq!(embed_text(&held, Some(3)), None);
}
```

  Add these:
  - `the_hash_follows_the_text_and_nothing_else`: `embed_text(held("a", "", &[]), None)` has the sha256 of `a`, `ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb`. Two `Held` that differ only in `entries`, or only in a note's author, have one hash.
  - `the_length_of_a_text_gives_the_same_text_back`: for every budget from 4 to 100 on the `Held` above, the text built with its own length as the budget is equal to it, with the same `notes_left_out`. Task 3 leans on this.
  - `a_budget_counts_bytes`: a note of 10 two-byte letters does not fit in a budget that leaves 19 bytes for it.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib workspace::save_vector`. Expected: FAIL to compile, `embed_text` not found.
- [ ] **Step 3: Implement.** Until Task 5 uses the module, it carries `#![cfg_attr(not(test), expect(dead_code))]`, which fails the build once it is stale.
- [ ] **Step 4: Run the gates.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "Build the text a saved workspace is embedded from (g12)"`

---

### Task 2: The profile names the two collections (waits on the s32 merge and s59's Task 2)

Proof: local.

**Files:**
- Modify: `crates/hades-core/src/db/collections.rs` (the struct at `:11-52`, `DEFAULT` at `:62`, `CODEBASE_PROFILE` at `:80`, `known_collections` at `:201`), `crates/hades-core/src/db/vector_index.rs` (`VectorSource`, `vector_sources`, the test `vector_sources_come_from_the_profiles`), `docs/daemon-protocol.md` (`db.create_index`, `:616`), `docs/bounded-retrieval.md`, `deploy/systemd/README.md` (`:260`), `CHANGELOG.md`

**Interfaces:**
- Consumes: `workspace::{SAVED_NODES, SAVED_VECTORS}`.
- Produces:

```rust
// CollectionProfile gains
/// Saved workspaces: one node for each workspace a person saved (g12). `None`
/// for a profile whose queries use another adapter than their vectors.
pub saved_workspaces: Option<&'static str>,
/// One vector for each of [`Self::saved_workspaces`], keyed `{workspace}_emb`
/// and made with this profile's `passage_task`.
pub saved_workspace_embeddings: Option<&'static str>,

impl VectorSource {
    /// The profile's vectors of saved workspaces, when it holds any. A row is
    /// its own parent: there is no document behind it (g12).
    pub fn workspaces(profile: &CollectionProfile) -> Option<Self>;   // key_field and foreign_key: "workspace_key"
}
```

- `default` names both, from the two constants. `codebase` names none. `vector_sources()` gives text, figures and workspaces for each profile, in that order.

- [ ] **Step 1: Write the failing tests.** In `collections.rs`, `saved_workspaces_belong_to_the_default_profile_alone`: `default` names both and `codebase` names none. `is_schema_referenced` is true for both. The `passage_task` of the profile that names them is `retrieval.passage` and its `query_task` is `retrieval.query`. In `vector_index.rs`, `vector_sources_come_from_the_profiles` gains `("saved_workspace_embeddings", "workspace_key", "workspace_key")`.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib db::`. Expected: FAIL to compile, no field `saved_workspaces`.
- [ ] **Step 3: Implement.** The three documents name the fourth vector collection. `daemon-protocol.md` lists it among the names `db.create_index` takes.
- [ ] **Step 4: Run the gates.** The tests that follow `vector_sources()` pass unchanged: `a_failed_build_is_reported_not_raised`, `a_dead_database_never_fails_the_ingest_tail`, `index_status_refuses_a_collection_no_profile_names_before_any_io`. CI: `vector_index_db` and `codebase_lifecycle` pass. A database without the collection reports it as it reports a missing `figure_embeddings`.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Name saved workspaces on the default profile (g12)"`

---

### Task 3: Ask the embedder for one vector (waits on Tasks 1 and 2)

Proof: local, with the mock embedder of the integration tests. No database.

**Files:**
- Modify: `crates/hades-core/src/workspace/save_vector.rs`, `crates/hades-core/src/persephone/embedding.rs` (`ProviderInfo` at `:238`, `info` at `:876-950`), `crates/hades-core/src/lib.rs` (`:31-36`), `crates/hades-core/tests/common/embedding_mock.rs`

**Interfaces:**
- Consumes: Task 1's `EmbedText` and `embed_text`. `EmbeddingClient::{connect_at, with_response_limit, info, embed}`, `EmbeddingError::is_input_refusal`, `PrechunkConfig::resolve`, `dispatch::REQUEST_DEADLINE`, `CollectionProfile::get`.
- Produces:

```rust
// ProviderInfo gains
/// The id of the entry the other fields came from, as the backend names it.
/// `model_name` is only what this client asks for (g12).
#[serde(default)] pub served_model: Option<String>,

// save_vector.rs, pub(super)
pub const EMBED_BUDGET: Duration = Duration::from_secs(15);
pub const COMMIT_RESERVE: Duration = Duration::from_secs(45);
pub const MODEL_LOOK: Duration = Duration::from_secs(2);

/// The text behind the vector that is stored now, and the model that made it.
#[derive(Debug, Clone)]
pub struct StoredText { pub text: EmbedText, pub model: String }

/// What a save knows of its vector before its transaction opens (g12).
#[derive(Debug)]
pub enum SaveVector {
    /// The stored vector stands for this text.
    Kept { text: EmbedText, model: String },
    Made { text: EmbedText, embedding: Vec<f32>, model: String, dimension: u32 },
    /// `text` holds every note.
    Absent { text: EmbedText, reason: &'static str },
}
impl SaveVector {
    pub fn text(&self) -> &EmbedText;
    pub fn state(&self) -> &'static str;            // "stored" or "absent"
    pub fn reason(&self) -> Option<&'static str>;
}

pub fn embed_budget(deadline: Option<tokio::time::Instant>, now: tokio::time::Instant) -> Duration;
/// Never an error: a save commits with or without a vector.
pub async fn ask_embedder(config: &HadesConfig, held: &Held, stored: Option<&StoredText>, budget: Duration) -> SaveVector;
```

- The order in `ask_embedder`:
  1. With `stored`: build the text with the stored text's length as the budget. When hash and `notes_left_out` are both equal, call `info()` for at most `MODEL_LOOK`. A `served_model` that differs from `stored.model` goes on to 2. Anything else, a failed look too, returns `Kept`.
  2. `info()`, then `config.chunking.prechunk.resolve(max_seq_length)`, then `embed_text(held, Some(window.bytes))`. No ceiling, a window that `resolve` refuses, or `None` for the text gives the window reason.
  3. The hash of `stored` with the served model of `stored` returns `Kept`, with the new `notes_left_out`.
  4. `embed(&[text], passage_task, None)`. On `is_input_refusal()`, build the text again with half its length as the budget, while that leaves out one more note. Then `Absent`.
- Steps 2 to 4 run in one `tokio::time::timeout(budget, ..)`. A budget of zero is `Absent` with the time reason and no connection.
- Each `Absent` logs the error at `warn`. The reason is the fixed text of "The reasons": `Connection` and `Io` are "could not be reached". `Timeout` and the budget are the time reason. An input refusal is "refused the text". The rest is "answered with an error".
- `lib.rs` compiles `../tests/common/embedding_mock.rs` for unit tests as `embedding_mock`, beside `cursor_mock`.
- `embedding_mock.rs` gains `start_embedder_refusing_over(socket, count, bytes)`. It answers a text input longer than `bytes` with status 413 and code `PE_INPUT_TOO_LARGE`, counts that as one of `count`, and returns the task and the log as `start_embedder_recording` does.

- [ ] **Step 1: Write the failing tests** in `save_vector.rs`. `config_at(&socket)` is a default config with that embedder socket.

```rust
#[tokio::test]
async fn a_save_asks_for_one_passage_vector() {
    let dir = tempfile::tempdir().unwrap();
    let socket = dir.path().join("embed.sock");
    let (_embedder, log) = start_embedder_recording(&socket, 1, &["text"]).await;
    let held = held("Reading list", "Why models forget", &["first"]);
    let made = ask_embedder(&config_at(&socket), &held, None, EMBED_BUDGET).await;
    let SaveVector::Made { text, embedding, model, dimension } = made else { panic!("{made:?}") };
    assert_eq!((embedding.len(), dimension), (2048, 2048));
    assert_eq!(model, "jinaai/jina-embeddings-v4");
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 1);
    assert_eq!(log[0]["task"], "retrieval.passage");
    assert_eq!(log[0]["input"], json!([text.text]));
    assert!(log[0].get("late_chunk").is_none());
}
```

  Add these:
  - `an_embedder_that_is_away_gives_a_reason_and_no_error` (Review Focus 1): a path with no socket. The state is `absent`, the reason is `the embedder could not be reached`, the text holds every note, and the reason does not hold the path.
  - `an_embedder_that_never_answers_is_given_up` (Review Focus 1): a `UnixListener` that accepts and stays silent, with a budget of 200 ms. The time reason comes back in under 5 seconds. It fails if the client's own 300 seconds are all that ends the call.
  - `an_unchanged_text_makes_no_embed_call`: `stored` is the text and the model of a first call. With the mock up, the result is `Kept` and the log is empty. With no socket at all, the result is `Kept` too.
  - `a_new_model_makes_a_new_vector`: `stored.model` is `/models/jinaai--jina-embeddings-v4`, and the mock serves the registry id. The result is `Made`.
  - `the_window_comes_from_the_backend`: `start_embedder_with_ceiling` with 1,300 tokens. The default prechunk margins leave 1,044 tokens, so 2,088 bytes. Two notes of 1,500 bytes each: one is in the text and `notes_left_out` is 1. With 11,892 tokens both are in. It fails if the size is a constant.
  - `a_window_that_cannot_hold_the_purpose_is_named`: `max_window_tokens: 1001` with an overlap of 1,000 gives 2,002 bytes, and a name of 200 bytes with a purpose of 2,000 does not fit.
  - `a_refused_text_is_tried_at_half_its_size`: `start_embedder_refusing_over` with 1,000 bytes and four notes of 400. The result is `Made` with `notes_left_out` above 0, and each text in the log is shorter than the one before. With a limit of 1 byte the result is `the embedder refused the text`, and the mock's log has at most 5 entries.
  - `a_note_past_the_window_keeps_the_vector`: `stored` left out one note, and the draft has one more note after it. The result is `Kept` with `notes_left_out: 2`, and the log is empty.
  - `the_budget_leaves_the_commit_its_time`: no deadline gives 15 seconds. 60 seconds left gives 15, 50 gives 5, and 45 or less gives zero.
- [ ] **Step 2: Run them.** `cargo test -p hades-core --lib workspace::save_vector`. Expected: FAIL to compile, `ask_embedder` not found.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the gates,** and `cargo test -p hades-core --test embedding_client`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "Ask the embedder for the vector of a save, and say why there is none (g12)"`

---

### Task 4: The `workspaces` list in a search (waits on Task 2 and the s32 merge)

Proof: CI for the database tests. Local for the rest. The tests plant rows, so this task does not wait on a commit.

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (constants at `:24-52`, `DbQuery` at `:833`, its arm at `:1604`, `db_query` at `:5976`, the figure helpers at `:6338-6640`, their tests at `:8620`), `crates/hades-core/tests/common/cursor_mock.rs` (`:105-107`), `crates/hades-core/tests/search_admission.rs` (`:390-402`), `crates/hades-core/tests/profiled_search.rs` (`:231`), `crates/hades-cli/tests/db_response_shapes.rs` (`:47-53`, `:958`), `crates/hades-cli/src/commands/{db.rs, db_search.rs}`, `crates/hades-cli/src/main.rs` (`:887`), `scripts/test_isolated_database.py`, `CHANGELOG.md`
- Create: `crates/hades-core/tests/workspace_search.rs`

**Interfaces:**
- Consumes: `VectorSource::workspaces`, the two profile fields, `vector_rank::rank`, `hybrid_rerank(text, rows) -> (rows, applied)`.
- Produces:

```rust
/// `db.query`'s workspaces list length when the request names none (g12).
pub const DEFAULT_WORKSPACE_LIMIT: u32 = 3;
/// Rejected above, as `figure_limit` is. 0 turns the list off.
pub const MAX_WORKSPACE_LIMIT: u32 = 10;
// DaemonCommand::DbQuery gains
#[serde(default)] workspace_limit: Option<u32>,
// handlers::db_query gains `workspace_limit: u32` after `figure_limit`
```

- `hades db query` gains `--workspace-limit`, with help `Saved workspaces to list beside the passages, ranked by the same query against the note each was saved with (0 to 10. 0 turns the list off).`
- The figure helpers serve both lists. `FigureOutcome` becomes `ListOutcome`, `figure_budget` becomes `list_budget`, and `within_figure_budget(budget, scan)` becomes `within_list_budget(budget, what, scan)`. The message starts `the {what} search ran out of time`, with `figure` or `workspace`. The figures' wording does not change.
- The new phase runs after the figures and touches neither `results` nor `figures`. Its time budget is worked out when it starts. Its rows count with the other two lists against the 1 MiB of the response.
- `rank_workspaces` returns `None` when either collection is missing (`collection_exists`, the vectors first). Else it calls `rank` with the query's own `RankRequest` and `limit: workspace_limit`, and joins:

```aql
FOR item IN @items
  LET node = DOCUMENT(CONCAT(@nodes_col, '/', item.chunk_key))
  FILTER node != null
  RETURN { workspace_key: node._key, name: node.name, purpose: node.purpose,
           member_count: node.member_count, saved_at: node.saved_at,
           text: node.embed_text, score: item.score }
```

  The fold has the figures' limits: one row a page, 1 MiB in all.
- When `hybrid_applied` is true for the passages, `hybrid_rerank` runs on these rows over `text`. Then `text`, `vector_score` and `keyword_score` are taken off. So an entry holds the six fields of the design.
- The response gains:

| Field | When |
|---|---|
| `workspaces`, `workspace_count`, `workspaces_state` | Always |
| `workspaces_ranking`, `workspaces_ranking_reason` | When the state is `ok` |
| `workspaces_error` | When the state is `failed` |

| `workspaces_state` | Case, in this order |
|---|---|
| `unsupported_profile` | A model-bound database |
| `off` | `workspace_limit` is 0 |
| `unsupported_profile` | The `codebase` profile |
| `absent` | A database without the two collections |
| `ok`, `failed` | The list was ranked, or it broke |

- A limit above 10 is `InvalidParameter`, `workspace_limit`: `must be 0..=10, got {n}; 0 turns the workspaces list off`.
- The failure of the size budget reads `workspaces would push the search past its 1 MiB result budget; request fewer results or a smaller workspace_limit`.
- The two request fixtures answer 1203 for `collection/saved_workspace_embeddings/properties` and `collection/saved_workspaces/properties`, as they do for the figures. `up_to_figures` in `search_admission.rs` scripts every probe itself: each of its two cases gains one `absent()` at its end.

- [ ] **Step 1: Write the failing tests** in `workspace_search.rs`. `plant(&pool)` makes `documents`, `chunks`, `embeddings`, `figures`, `figure_embeddings` and the two new collections. It stores 6 passages, 2 figures and 3 saved workspaces, `w1` to `w3`, each with its own one-hot vector, a name and a purpose. `search(&pool, &socket, params)` goes through `handle_request` as an agent. The mock embeds a query `mock-image-query:<x>` on an axis of its own, so a test can plant that vector: it asks the mock for it first.

```rust
/// The hub's check: the passages are the same with the list off.
#[tokio::test]
async fn passages_and_figures_are_the_same_with_the_list_on_and_off() {
    with_temp_db("ws_on_off", Fixtures::Empty, |pool| async move {
        let h = plant(&pool).await;
        for hybrid in [true, false] {
            let ask = |limit: u32| json!({"text": h.query_for("w2"), "hybrid": hybrid, "workspace_limit": limit});
            let off = search(&pool, &h, ask(0)).await;
            let on = search(&pool, &h, ask(3)).await;
            assert_eq!(off["workspaces_state"], "off");
            assert_eq!(on["workspaces_state"], "ok", "{on}");
            assert_eq!(on["workspaces"][0]["workspace_key"], "w2");
            assert_eq!(on["results"].as_array().unwrap().len(), 6);
            assert_eq!(on["figures"].as_array().unwrap().len(), 2);
            // Every other field of the response, not only the passages.
            assert_eq!(without_workspaces(&on), without_workspaces(&off));
        }
    })
    .await;
}
```

  `without_workspaces` removes every key that starts with `workspace`. Add these:
  - `an_entry_names_the_workspace_and_what_matched`: the keys of an entry are exactly the six fields. `workspaces_ranking` is `exact` with the reason `no_index`. The query was embedded once, with `retrieval.query`.
  - `the_blend_runs_on_the_workspaces_when_it_ran_on_the_passages`: two workspaces with equal vectors, and only the later key's `embed_text` holds the query's words. With `hybrid: true` it is first. With `hybrid: false` the order is by key.
  - `the_limit_is_held`: 1 gives one entry, an omitted limit gives three of four, and 11 is `INVALID_PARAMS` with the text above.
  - `each_state_says_why_the_list_is_empty`: a database without the collections is `absent`. With empty ones it is `ok` with `[]`. The `codebase` profile is `unsupported_profile`, and `off` with a limit of 0.
  - `a_broken_workspace_vector_costs_only_its_own_list` (Review Focus 3): a row from `some/other-model`. The state is `failed`, `workspaces_error` holds `incompatible`, and everything else equals the search with the list off.
  - `a_vector_without_its_node_is_not_listed`.
  - `a_workspace_list_past_the_budget_costs_only_itself`: one passage of 1,044,000 bytes, three workspaces with purposes of 2,000 bytes, and `figure_limit: 0`. The state is `failed` with the text above, and the passage is whole.
  - `a_workspace_search_out_of_time_keeps_the_rest`: a request timeout of `FIGURE_DEADLINE_MARGIN`. The passages are there, and `workspaces_error` starts `the workspace search ran out of time`.
  - `the_list_goes_through_its_own_index`: 304 vectors of 2,048 numbers with `min_vectors: 64`, then `vector_index::ensure` on the collection. `workspaces_ranking` is `index`, the entries equal those of `ranking: exact`, and the passages still say `no_index`.

  In `profiled_search.rs`, the managed search has `workspaces: []` and `workspaces_state: "unsupported_profile"`. In `db_response_shapes.rs`, `workspaces_state` is `absent`. In `dispatch.rs`, `workspace_limit_defaults_to_three`, and the budget tests at `:8620` under their new names, with one more case for the word `workspace`.
- [ ] **Step 2: Run.** `cargo test -p hades-core --lib dispatch`. Expected: FAIL to compile, no field `workspace_limit`.
- [ ] **Step 3: Implement.** The compiler names every place that builds `DaemonCommand::DbQuery`. `mcp_server.rs` passes `None` until Task 7.
- [ ] **Step 4: Run the gates,** then `cargo test -p hades-core --test search_admission`, `cargo test -p hades-cli --test db_response_shapes` and `cargo build -p hades-core --tests`. CI: `workspace_search`, `figures_db`, `vector_index_db` and `profiled_search` pass. The figures tests change in no assertion.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "List saved workspaces beside the passages of a search (g12)"`

---

### Task 5: The commit of a save writes the vector (waits on Task 3 and s59's Tasks 3 to 6)

Proof: CI for the store. Local for the rows and the order of requests.

**Files:**
- Modify: `crates/hades-core/src/workspace/{save_vector.rs, save.rs, decide.rs, store.rs, mocks.rs}`, `crates/hades-core/src/dispatch.rs` (`WorkspaceDecide` at `:1457` on g8 step 2), `CHANGELOG.md`
- Test: `save_vector.rs`, `save.rs`, `tests/saved_workspaces.rs`, `tests/workspace_store.rs`, `tests/workspace_proposals.rs`, `tests/account_wall.rs`

**Interfaces:**
- Consumes: Task 3's `ask_embedder`, `embed_budget`, `SaveVector`, `StoredText`. s59's `Tx::commit_save`, `node_row`, `Saved`, `stamp`, `Prepared.save`. `admission::is_managed`, `keys::embedding_key`, `fetch_or_empty`.
- Produces:

```rust
pub async fn decide(pool: &ArangoPool, config: &HadesConfig, request: DecideRequest) -> Result<Value, HandlerError>;
// Draft::prepare_commit(&self, pool, config, workspace: &str), called by look_for_commit(pool, config, id, revision, operation)
// Prepared and Tx gain
pub vector: Option<SaveVector>,

// save_vector.rs, pub(super)
/// Steps 1 to 5 of "What a save does with the vector". An error is the database's and never the embedder's.
pub async fn prepare_vector(pool: &ArangoPool, config: &HadesConfig, workspace: &str, held: &Held) -> Result<SaveVector, HandlerError>;
pub fn vector_row(workspace: &str, text: &EmbedText, embedding: &[f32], model: &str, dimension: u32, task: &str, stamp: Value) -> Value;

// node_row takes `vector: &SaveVector` before `stamp`. Saved gains, each with #[serde(default)]
pub text_sha256: Option<String>, pub vector_state: Option<String>, pub vector_reason: Option<String>,
```

- `prepare_vector` reads the node and the vector row with one statement each through `fetch_or_empty`. The statement on the vector row does not return `embedding`. There is a `StoredText` only when `vector_state` is `stored` and the two hashes are equal. A node from before this step has none, so its next save embeds.
- `prepare_commit` for a save calls `read_save_layout` first, so a database without the layer is refused before the embedder is asked. `writes` gains `SAVED_VECTORS`.
- In `commit_save`, beside step 6 of s59's table and before any write, the vector row under the key is read without its vector:
  - One without the stamp of a save of this workspace refuses the commit, with s59's text for such a row and the id `saved_workspace_embeddings/{id}_emb`.
  - `Kept` with no row, another hash or another model is `Conflict`: `the vector of workspace '{id}' changed while this save was prepared, and nothing was written`. The same commit sent again passes.
- After step 9: `Made` writes the row by `INSERT` with `overwriteMode: "replace"`. `Absent` removes the row by its key. `Kept` writes nothing.
- `saved` in the view gains the three new fields. The receipt gains `vector_state`, `vector_reason` and `notes_left_out`. `created_ids` still holds the node alone. A repeat under a new request id returns what s59 returns.
- `mocks.rs` gains `decide(pool, request)`, which calls the real one with a config whose embedder socket does not exist. The unit tests of `decide.rs` use it unchanged. In `tests/`, each file's own commit helper takes such a config, so that no test of steps 1 to 3 of g8 or of s59 can reach a real embedder.

- [ ] **Step 1: Write the failing tests.** In `saved_workspaces.rs`, `embedder(count)` starts the recording mock in a temporary folder, and `commit_with(&pool, &config, request_id, &proposal, revision)` commits as the person.

```rust
#[tokio::test]
async fn a_commit_writes_one_vector_and_a_change_of_members_makes_no_embed_call() {
    with_saved("saved_vec", |pool| async move {
        let (config, log) = embedder(10).await;
        let ws = setup(&pool).await;                         // two items, a note on the workspace
        save(&pool, person(), "s1", &ws).await.unwrap();
        let receipt = commit_with(&pool, &config, "c1", &format!("{ws}-p1"), 1).await.unwrap();
        assert_eq!((&receipt["vector_state"], &receipt["vector_reason"]), (&json!("stored"), &Value::Null));
        let node = row(&pool, "saved_workspaces", &ws).await;
        let vector = row(&pool, "saved_workspace_embeddings", &format!("{ws}_emb")).await;
        assert_eq!(log.lock().unwrap()[0]["input"], json!([node["embed_text"]]));
        assert_eq!(vector["text_sha256"], node["embed_text_sha256"]);
        assert_eq!(vector["workspace_key"], ws.as_str());
        assert_eq!((&vector["task"], &vector["dimension"]), (&json!("retrieval.passage"), &json!(2048)));
        assert_eq!(vector["_hades"], node["_hades"]);

        remove(&pool, person(), "r1", &format!("{ws}-2")).await;
        save(&pool, person(), "s2", &ws).await.unwrap();
        let second = commit_with(&pool, &config, "c2", &format!("{ws}-p2"), 1).await.unwrap();
        assert_eq!((&second["member_count"], &second["vector_state"]), (&json!(1), &json!("stored")));
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(row(&pool, "saved_workspace_embeddings", &format!("{ws}_emb")).await, vector); // _rev too
    })
    .await;
}
```

  Add these to `saved_workspaces.rs` (CI):
  - `a_save_with_the_embedder_away_commits_and_says_so` (Review Focus 1): no socket. The commit passes with the node and both edges. The receipt, the node and `saved` in `workspace_list` say `absent` and `the embedder could not be reached`. The vector collection is empty, and `db.query` with a mock lists no workspace and says `ok`. A second save with nothing changed and the mock up gives `stored`.
  - `a_changed_text_without_an_embedder_loses_the_old_vector` (Review Focus 2): save, rename, stop the mock, save. The vector row is gone, and the node holds the new text.
  - `a_changed_note_rewrites_the_vector_in_place`: one row before and after, with a new hash and the second proposal in its stamp.
  - `a_node_from_before_this_step_gets_a_vector`: the five new fields are taken off the node and the vector row is removed. The next save embeds.
  - `two_saves_at_once_leave_one_text` (Review Focus 5): two pending saves with one rename between them, and `tokio::join!` of the commits. Whatever each returns, the node's hash equals the vector row's.
  - `a_vector_that_moved_under_a_save_stops_it`: a second save with a member less, through a `UnixListener` that accepts and never answers. The look at the model then takes its 2 seconds and ends as `Kept`. Once the listener has accepted, the test changes the hash on the vector row. The commit is the `Conflict` above, and `counts` do not move.
  - `a_vector_row_no_save_wrote_is_not_replaced`.
  - `a_broken_commit_leaves_the_old_vector`: s59's schema on `hades_ws_events` refuses `commit` for a second save with a new text. The vector row is unchanged, `_rev` included.
  - `a_model_bound_database_takes_no_vector`: a row in a new collection `hades_workspace`. The save commits, the reason is that of the table, and the mock's log is empty.
  - `a_repeat_asks_the_embedder_nothing`: the same request id, then a new one. The log has one entry.
  - `an_agents_commit_does_not_reach_the_embedder`: through `handle_request`, `ACCESS_DENIED`, an empty log and unchanged `counts`.

  Locally, in `save.rs`: `the_rows_of_a_save` gains the fields for `Made` and for `Absent`, as whole values. `the_largest_node_stays_small` takes a full text and its bound becomes 288 KiB. In `save_vector.rs`, with the mock ArangoDB, `the_embedder_is_asked_before_the_transaction_begins`: the embedder is a `UnixListener`. When it accepts, the mock ArangoDB has seen no `POST transaction/begin`. The test then closes the connection and the listener, and the commit goes on with the state `absent`. It fails if the call moves inside the transaction.
- [ ] **Step 2: Run.** `cargo test -p hades-core --lib workspace`. Expected: FAIL to compile, `node_row` takes another number of arguments.
- [ ] **Step 3: Implement.** Take the `expect(dead_code)` line off `save_vector.rs`. In `account_wall.rs`, s59's test plants a row in `saved_workspace_embeddings` before the owner commits. Plant it under a key that is no workspace's vector key, or the new check refuses that commit.
- [ ] **Step 4: Run the gates,** and `cargo build -p hades-core --tests`. CI: `saved_workspaces`, `workspace_proposals`, `workspace_store` and the account wall pass. `the_largest_save_fits_one_transaction` passes with a vector.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Store the vector of a saved workspace with its node (g12)"`

---

### Task 6: A retract leaves no vector (waits on Task 5 and s59's Task 7)

Proof: CI.

**Files:**
- Modify: `crates/hades-core/src/workspace/save.rs` (`retract_save`, `RetractOutcome`), `decide.rs` (`prepare_retract`), `CHANGELOG.md`
- Test: `crates/hades-core/tests/saved_workspaces.rs`

**Interfaces:**
- Consumes: `Tx::retract_save`, `keys::embedding_key`, the stamp check of Task 5.
- Produces: `RetractOutcome.vector_removed: bool`, and `vector_removed` in the receipt of a save's retract.

- `prepare_retract` adds `SAVED_VECTORS` to `writes` when the collection exists.
- The vector row is checked with the node, before any write. One without the stamp of a save of this workspace refuses the retract with s40's text for another stamp. Its own proposal can be older than the node's, because a members-only save keeps the row. So the workspace in the stamp is compared and not the proposal.
- The row goes in the same transaction as the edges and the node. A missing row holds nothing back.
- The retract calls no embedder.

- [ ] **Step 1: Write the failing tests.** `saved_with_vector(&pool)` commits a save with the mock embedder.
  - `a_retracted_save_leaves_no_vector` (Review Focus 4): after the retract, `saved_workspaces`, `saved_holds_edges` and `saved_workspace_embeddings` are empty, and `vector_removed` is true. A search with the workspace's own text lists nothing. It fails if the removal of the vector is left out.
  - `a_vector_kept_by_a_later_save_goes_with_the_retract`: two saves, the second with a member less. The vector's stamp names the first proposal. The retract of the second removes it.
  - `a_deleted_workspace_leaves_no_row_behind` (Review Focus 4): save, retract, discard, delete until `finished` is true. No row that names the workspace is left in the three collections or the four of the store, but the event of the delete.
  - `a_retract_without_a_vector_passes`: a save whose state is `absent`. `vector_removed` is false.
  - `a_broken_retract_keeps_the_vector`: with s59's schema on `hades_ws_events` that refuses `retract`.
  - `a_vector_someone_replaced_is_not_removed`: the row is replaced by one without the stamp. The retract is refused, and the node, the edges and the row are there.
  - `a_discarded_workspace_is_still_listed_by_a_search`: Call 14.
- [ ] **Step 2: Run.** `cargo build -p hades-core --tests`. Expected: FAIL to compile, no field `vector_removed`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the gates.** CI: `saved_workspaces` and `workspace_proposals` pass.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Remove the vector of a save with its node (g12)"`

---

### Task 7: The argument and the tool texts (waits on Tasks 4 and 6 and s59's Task 9)

Proof: local.

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`DbQueryArgs` at `:1160-1206`, `db_query` at `:1841-1870`, three `fields` texts at `:1237`, `:1285`, `:1307`, one at `:1269`, the workspace tools), `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `crates/hades-core/src/dispatch.rs` (`BULK_FIELDS` at `:2140`), `docs/daemon-protocol.md` (`:451`, `:1104`), `CHANGELOG.md`

**Interfaces:**
- Consumes: `DaemonCommand::DbQuery.workspace_limit`, `call_tool`, `ok_fake`, `directive_phrases`.
- Produces: the optional argument `workspace_limit` on `db_query`. No new tool, and the tool count does not change. `BULK_FIELDS` gains `embed_text`.

The texts, exact:

| Where | Text |
|---|---|
| `db_query`, put in before its last sentence, which s32 wrote | The design's text: ``On the `default` profile the result also carries `workspaces`: up to `workspace_limit` saved workspaces (default 3, 0 turns the list off), ranked by the same query vector against the note each workspace was saved with. A hit means the note matched, not the members. An entry gives `workspace_key`, `name`, `purpose`, `member_count`, `saved_at` and `score`. `graph_neighbors` on `workspace_graph` returns what a workspace holds.`` |
| `workspace_limit` | ``Saved workspaces to list beside the passages in `workspaces` (default 3, max 10, 0 turns the list off). Held on the `default` profile alone. `workspaces_state` in the response says why the list holds what it holds: ok, off, absent, unsupported_profile or failed.`` |
| `workspace_commit`, in place of `They are not embedded, so db_query does not find them.` | `A note and a link are not embedded, so db_query does not find them. A save embeds the workspace's name, purpose and notes as one vector, one embedder call when that text changed, and db_query lists it under workspaces. vector_state is stored, or absent with the cause in vector_reason. An absent vector does not stop the save, and the next save of the workspace asks for it again.` |
| `workspace_retract`, in place of `For a save it removes the node and all its edges, and edges_removed counts them.` | `For a save it removes the node, its vector and all its edges, and edges_removed counts the edges.` |
| `workspace_list` and `workspace_state`, after the sentence on `changed_since_save` | `saved.vector_state is stored when db_query can list the workspace, and absent when it cannot.` |
| The four `fields` texts | `embed_text` joins the fields that are left out |

- [ ] **Step 1: Write the failing tests** in `mcp_protocol_tests.rs`.
  - `db_query_forwards_its_workspace_limit`: 5 and 0 reach the frame as sent. An omitted one is null in the frame, so the shared handler chooses the default.
  - `db_query_describes_its_workspaces`: the description holds the design's text word for word, and s32's `db_query_describes_its_ranking` passes unchanged, because its sentence is still the last.
  - `a_save_says_what_its_vector_is`: the commit's text holds `vector_reason`, and no workspace tool says of a save that it is not embedded.
  - In `the_new_refusals_read_as_a_catalog`: the six reasons, the `Conflict` text of Task 5 and the three new `db.query` texts of Task 4.

  In `dispatch.rs`, `a_read_of_a_saved_workspace_leaves_its_embedded_text_out`: with the mock ArangoDB, `db_get` and `graph_neighbors` send `embed_text` under `drop`.
- [ ] **Step 2: Run.** `cargo test -p hades-cli --bin hades commands::mcp_protocol_tests`. Expected: FAIL, no argument `workspace_limit`.
- [ ] **Step 3: Implement.** Make `testdata/mcp_tools_list.json` again the way its test says. Its diff holds only the texts above.
- [ ] **Step 4: Run the gates.** Expected: PASS, with `every_agent_facing_text_reads_as_a_catalog_not_directions` green.
- [ ] **Step 5: Commit,** with a `CHANGELOG.md` line. `git commit -m "Describe the workspaces list and a save's vector over MCP (g12)"`

---

### Task 8: The check over MCP, and the documents (waits on Task 7 and s59's Task 10)

Proof: CI for the test. Local for the documents.

**Files:**
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs` (`Embedder::for_task` at `:51-90`, `account_wall_saved_workspace_over_mcp`), `docs/daemon-protocol.md`, `docs/model-operation-vocabulary.md`, `docs/codebase-graph-ontology.md`, `docs/bounded-retrieval.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`

**Interfaces:**
- Consumes: the fixture embedder, whose vector depends on whether a text holds `sapphire` or `quartz` or neither (`:192-203`).

- [ ] **Step 1: Extend the test.** `for_task("retrieval")` accepts `retrieval.query` and `retrieval.passage` and nothing else. The daemon of this test uses that embedder. Its steps from s59 stay, and their expected receipts gain the new fields. At its end, before the secret check:

| Step | Assert |
|---|---|
| `a` creates and saves three workspaces whose purposes hold `sapphire`, `quartz` and neither | Each `vector_state` is `stored` |
| `a-agent` calls `db_query` with `which stone is a sapphire` | `workspaces[0]` is the first, `workspaces_state` is `ok` |
| `a-agent` sends the same with `workspace_limit: 0` | `results` and `figures` are equal to those of the call before |
| `b` sends the same query in B's database, which has no layer | `workspaces_state` is `absent` |
| The embedder fails (`fail`), and `a` renames the first and saves it | Success, `vector_state: absent`, `vector_reason` is `the embedder answered with an error` |
| The embedder works again. `a-agent` sends the query of the second step | The first workspace is not in the list |
| `a` retracts the second save, and `a-agent` queries `quartz` | It is not in the list, and its vector row is gone |

- [ ] **Step 2: Check that it builds.** `cargo build -p hades-cli --tests`. Without `ARANGO_AUTH_SOCKET` it skips.
- [ ] **Step 3: Write the documents.**
  - `daemon-protocol.md`: `workspace_limit`, the six response fields and the five states under `db.query`. The new fields of a save's commit, of its retract and of `saved`. The reasons.
  - `model-operation-vocabulary.md`: `saved_workspaces` gains `db_query` as a route. `saved_workspace_embeddings` stays PARTIAL, by `db_get` with the key `<workspace id>_emb`, and is no longer empty. The `db.query` row at `:99` gains the argument and the list.
  - `codebase-graph-ontology.md` part 8.4: the new node fields, the vector row, when a vector is made, kept or removed. Part 8.3 still says that authored nodes are not embedded, and names saved workspaces as the exception.
  - `bounded-retrieval.md`: the third list, its order after the figures, and what it costs when it fails.
  - `mcp-deployment.md`: in the wall table, `saved_workspace_embeddings` is written by a commit. After a change of the embedder's model, the list says `failed` until every saved workspace was saved again.
  - No host name, address or home path. Example clients are `laptop` and `reader`.
- [ ] **Step 4: Run the gates,** and `grep -c workspaces_state docs/daemon-protocol.md docs/bounded-retrieval.md`. Expected: both name it. CI: `account-wall-mcp` lists the test as run and passed.
- [ ] **Step 5: Commit.** `git commit -m "Prove the search for a saved workspace over MCP and document it (g12)"`

---

## After the last task

The hub's check runs on the backend host with the real embedder. It needs the owner's go-ahead, and the build does not run it. It uses a check user that is dropped afterwards, and no database that anybody reads. What to look at:

1. Three workspaces are saved with three different purposes, each on a subject of its own. Each commit says `vector_state: stored`.
2. A query says one purpose in other words, and shares no rare word with it. `workspaces[0]` is that workspace. The same holds for the other two. The scores of all three are written down.
3. The same query with `workspace_limit: 0` returns the same `results` and `figures`, in the same order and with the same scores.
4. `workspaces_ranking` is `exact`, with the reason `no_index`.
5. One workspace loses a member and is saved again. The embedder's log shows no new embedding request.
6. The s17 scored run gives the numbers it gave before.
7. The time from the commit to its receipt, with the embedder idle and during an ingest. It says whether 15 seconds is right.

If 2 fails, stop and report the scores. Do not change the text or the limit to make it pass.

## What later steps build on

| Later step | What it uses from here |
|---|---|
| s61, placement | `saved_workspace_embeddings` by `workspace_key`, for `note_score`. Both sides are `retrieval.passage`. A workspace whose state is `absent` has no `note_score` |
| s62, the page | `saved.vector_state` and `vector_reason` beside the Save control |
| g11, the graph view | `workspace_key` of a hit is the node's key in `workspace_graph` |

## Notes for the pull request

- **`CLAUDE.md` lines that go stale,** for the owner to edit:
  - "Ontology is data, not code" lists what `CollectionProfile` holds. After this step the `default` profile also names `saved_workspaces` and `saved_workspace_embeddings`, and the vectors of both kinds use the one task pair.
  - "ArangoDB access" names `db::vector`. s32 replaced it with `db::vector_index` and `db::vector_rank`.
- Every search on the `default` profile now makes up to five more requests to ArangoDB (two looks for the collections, the index list, the ranking, the join), and returns up to three entries of at most about 2.4 KB each. The viewer's search pays for it too and does not show it yet.
- After a change of the embedder's model, one old vector is enough to make the whole `workspaces` list `failed`. The passages of such a database fail already for the same reason. Each workspace gets its new vector at its next save, also with nothing changed.
- Workspaces saved before this step have no vector. They are found after their next save.
- Nothing merges and nothing deploys without the owner.

## Not verified

- No build and no test was run. This branch was read at `1b8c075`, s32 at `69e96db`, and g8 step 2 at `092e07a` with its uncommitted commit code in the worktree. s59 has no code, so its functions were read as a plan. Line numbers are those of the s32 branch unless a line says otherwise.
- That the real backend names itself in `/v1/models` with the same id as in its embed answers. Both come from one setting (`services/embedding/http_server.py:459`, `:650`, `:326`). If they differ, every save embeds again.
- How long one short embed takes on the real card, alone and during an ingest. 15 seconds is a guess.
- Whether a reworded purpose of one or two sentences ranks first by a clear margin. The check on the host is the test.
- Whether an index over workspace vectors is ever built in practice. It needs 2,000 saved workspaces.
- That the agent account can read `collection/<name>/properties` and the index list of a collection it holds `ro` on. A search by that account needs both, and it needs them for the passages already.

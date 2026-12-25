# g12 Step 3: The Placement Pass Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After an ingest, each newly read document gets one suggestion row. The row names the documents, the saved workspaces and the folder it is near. A new read tool lists the rows.

**Architecture:** The pass is the last phase of the ingest job, in the job's own child process. It compares vectors that are already stored, so it needs no embedder and no GPU. It writes one collection, `hades_ws_placements`, and nothing else. The tool `workspace_placements` is a new op of `workspace.read`.

**Tech Stack:** Rust 2024, serde, schemars, rmcp 3.x, ArangoDB 3.12 stream transactions, one TTL index, Python 3 standard library for two scripts. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g12-saved-workspaces-design.md` on branch `docs/g12-saved-workspaces-design`, at `f4dca4f`. This plan builds its third build step (hub step s61): parts 7 to 10, less what the design gives to s62.

**Not in this plan:** `workspace_place`, accept and decline, the counts of rulings, the proof that a row is gone after 30 days, the page, and the file drop. All of these are s62.

## Where this plan differs from the design

| The design says | This plan does | Why |
|---|---|---|
| The exact scan reads the vectors once for the whole pass | It reads them in pages, once for each batch of 2,000 documents | One query of `query_fold` ends after 60 seconds |
| The near set comes from s32's `rank` | It comes from the index half of `rank`, split out as `rank_indexed` | `rank` falls back to a full scan for each document |
| The near set is own chunks plus 40, for every document | A document of more than 960 chunks takes the scan. Over the scan cap it gets no row and is counted in `too_long` | `rank` takes a limit of 1,000 at most |
| The pass runs after s32's index step | Task 8 adds the index step to the home read first | The s49 plan has no index step |
| `hades user` makes the collection | The pass makes it too, on the user's own account | A database made before this step has none |

The s59 plan says the new collection joins `workspace::COLLECTIONS`. It does not. `ensure_collections` runs on every `create`, and an agent's create runs on the agent's login. That login cannot make a collection, so every agent's create would fail in an older database.

## Before the first task

This branch was cut from g12 step 2 at `a6cba33`, which held two plans and no code of those steps. Merge only `origin/` heads, after a `git fetch`.

| Merge | Before | It must hold |
|---|---|---|
| `origin/feat/g12-step2-saved-vector` | Task 1 | s60's Tasks 1 to 6, and s59's Tasks 1 to 8 |
| `origin/feat/s32-vector-index`, or `main` once it holds s32 | Task 3 | `db/vector_rank.rs`, `db/vector_index.rs` |
| `origin/feat/g8-step3-agent-account` | Task 2 | Its Tasks 1, 2 and 7 |
| `origin/feat/g13-step3-read-chosen-set` | Task 8 | Its Tasks 3, 5, 7 and 8 |
| `origin/feat/g12-step2-saved-vector` again | Task 9 | All of it |

Tasks 1 to 7 do not wait on s49. Tasks 8 and 10 do.

## Assumes from the step before

Check each row against the merged code before the task that uses it. Keep the behavior where a name differs.

| What this plan uses | From |
|---|---|
| `SAVED_NODES`, `SAVED_EDGES`, `SAVED_VECTORS`. An edge goes from `saved_workspaces/<id>` to a node | s59, Task 2 |
| `AGENT_READ_GRANTS`: `ro` by name, set only where the collection exists | s59, Task 8 |
| `with_saved(tag, f)`, `setup`, `save`, `commit`, `counts` in `tests/saved_workspaces.rs` | s59, Tasks 4 to 6 |
| A vector row of a workspace: `workspace_key`, `embedding`, `model`. No row when its state is `absent` | s60, Task 5 |
| `choose_path`, `by_index`, `fallback_reason`, `MAX_SCANNED_EMBEDDINGS` (100,000) in `db/vector_rank.rs` | s32, at `77358ba` |
| `index_tail(&db, config)` and `run_unified` in `hades-cli/src/commands/ingest.rs` | s32, same commit |
| `ReadOp`, `ReadRequest::check`, `check_workspace`, `invalid`, `fetch_or_empty`, `Page` in `workspace/` | g8 step 2, at `092e07a` |
| `home_read::run`, `start_home`, `IngestParams`, `ForgetParams`, `links_to`. The document key of a chosen file is the key of its `home_files` row | s49, Tasks 3, 5, 7 |

## The bounds

None of the times or memory figures here is measured. They are arithmetic from the stored sizes.

| Bound | Value | Past it |
|---|---|---|
| Documents in one run | 20,000 | The rest are counted in `left` |
| Documents in one batch | 2,000 | Next batch |
| Time of one run | 30 minutes, checked between pages and between documents | The rest are counted in `left` |
| Vectors kept for one document | The 40 nearest that are not its own | Dropped |
| Near documents weighed, and stored | 10, and 3 | Dropped |
| Workspaces stored | 2 | Dropped |
| Vectors in one page of the scan | 2,000, about 16 MB decoded | Next page |
| Vectors the scan may read | 100,000, s32's cap | State `skipped`, reason `too_many_vectors` |
| Workspace vectors compared | 2,000, in key order | Counted in `notes_left` |
| Link rows read for 100 documents | 50,000 | State `failed`, reason `too_many_links` |
| One stored row | 16 KiB | State `failed`, reason `row_too_large` |
| One title or name in a row | 200 characters | Cut |
| Rows in one transaction | 100 | Next transaction |
| Bytes of one server reply | 256 KiB for vectors, 4 MiB for other reads | The read fails |

Memory for one batch is 16 MB of probes, 16 MB for one page, 16 MB of workspace vectors, and about 4 MB of hits. That is about 52 MB.

A run that leaves documents over is not a failure. A `placement_only` run finishes them.

**Over 100,000 vectors with no ready index** the pass does no work. It returns `skipped` with the reason `too_many_vectors`. The ingest still succeeds.

## The row

Collection `hades_ws_placements`. `_key` is the document key.

| Field | Value |
|---|---|
| `made_by` | `placement` |
| `for_user` | The account the job ran for. Null for the operator |
| `started_by` | The client name that started the job |
| `job`, `made_at` | The job id, and the time in UTC |
| `expires_at` | `made_at` plus 30 days, as `YYYY-MM-DDTHH:MM:SS.000Z` |
| `content_hash` | The document's hash when it was placed |
| `answered_by` | `index` or `exact` |
| `near` | Up to 3 of `{key, title, score, folder}` |
| `workspaces` | Up to 2 of `{key, name, held, note_score, state}`. This step writes only `open` |
| `declined` | Workspace keys declined on the row before. This step writes only what it finds |
| `folder` | `{key, name, count, own}` or null |
| `state` | `open` or `nothing_near`. s62 adds `ruled` |
| `dropped_into` | Null. s62 fills it |

`expires_at` must be a real date string. ArangoDB leaves a malformed value out of a TTL index, and the row would then live for ever. One function writes it, and a test reads it back.

## The report of a pass

The job result gains `placement`:

`{state, reason, documents, placed, nothing_near, left, too_long, unsettled, changed, notes_left, indexed, exact, ms}`

| `state` | When | `reason` |
|---|---|---|
| `ok` | The pass ran, also when `left` is over 0 | null, `time` or `documents` |
| `off` | `placement: false`, or `placement.enabled` is false | `request` or `config` |
| `absent` | The database cannot hold suggestions | `no_workspaces`, `no_vectors`, `model_bound` |
| `skipped` | There was nothing it could do | `no_job`, `no_documents`, `too_many_vectors` |
| `failed` | It stopped on an error | `mixed_models`, `too_many_links`, `row_too_large`, `database` |

`unsettled` counts documents with no stored hash, because the file changed during the read. `changed` counts documents that changed or went away while the pass ran. Neither gets a row.

## Who may start a pass

A pass starts only inside an ingest job. There is no op that starts one alone.

| Caller | Transport | How |
|---|---|---|
| A person's own entry | MCP | `home_ingest` |
| An entry with provisioning and no database account | MCP | `ingest_start` |
| The operator | Unix socket | `ingest.start`, `home.ingest` |
| An agent's entry | MCP | **Refused.** Both commands are Provisioning tier, and it does not hold that tier |

The pass runs on the user's account in the child. It never uses the agent account. A foreground `hades ingest` has no job, so it reports `skipped` with `no_job`.

## Every list that names collections

| List | Does it join | Why |
|---|---|---|
| `workspace::COLLECTIONS` and `AGENT_GRANTS` | No | See the note under the differences table |
| `AGENT_READ_GRANTS` | **Yes**, Task 2 | The agent account reads the rows and cannot write them |
| `is_data_owned` in `workspace_setup/database.rs:165` | **Yes**, Task 2 | A managed setup must not refuse a database that has it |
| `CollectionProfile`, `known_collections`, `vector_sources` | No | It holds no vectors and no ingested content |
| `config/schemas/home.yaml` | No | It is bookkeeping, like the four other `hades_ws_` collections |
| `relation_order`, named graphs | No | It is in no graph |
| `ensure_document_collections` | No | Only the pass and `hades user` make it |
| `db.purge` and `codebase retire` | No | The tool leaves out a row whose document is gone. The row expires |
| Staged delete of a workspace (g8 step 2) | No | It erases what the workspace holds. The tool leaves out a workspace that is no longer saved |
| Retract of a save (s59) | No | The same filter covers it |
| Backup and export (s33) | Nothing to do | Both take every collection. The TTL index is restored with the rest, so old rows expire after a restore |
| `graph_overview` groups and its count (s55, `NEVER_GROUPS`) | Never a group | The prefix `hades_` is excluded there already |
| `MOVING` in `scripts/managed_workspace.py` | No | A managed database is model-bound and is not placed |
| Coverage table in `docs/model-operation-vocabulary.md` | **Yes**, Task 9 | Every stored kind has a row |

## Calls of mine

The owner has not ruled on these.

1. **Only a job places documents.** A foreground CLI ingest does not. The rows need a job id and a caller.
2. **`placement_only` is a job of its own.** It takes one of the two job slots. It opens no file and contacts no service but the database.
3. **A document that a workspace already holds is not offered to that workspace.** Holding its home file counts as holding the document.
4. **The two floors are in the config file.** The values shipped here are guesses. The check on the backend host sets them once.
5. **The CI bars use word-count vectors.** They prove the pass, not the model. The real vectors are checked by hand.
6. **A failed pass never fails the ingest.** The documents are stored by then.

## Global Constraints

- Gates for each task: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --lib --bins`, with `OPENSSL_LIB_DIR=/usr/lib/openssl-3` and `OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`.
- Database tests run only in CI, through `with_temp_db` or `with_temp_accounts` and `scripts/test_isolated_database.py`. Locally, build them and stop.
- `placement::pass` takes no embedder setting, no extractor setting and no `HadesConfig`. The compiler then keeps the embedder out.
- Collection names are bound as `@@name`. No request path is formatted by hand (s37).
- Every read has a byte limit and a row limit before it buffers.
- Texts an agent sees describe, and do not direct.
- `tracing` for logs. A log line holds keys and counts, never a title or a text.
- Each task that changes behavior adds its line to `CHANGELOG.md` under `[Unreleased]`.
- No deliberately broken commit is pushed to see a test fail.

## Review Focus

1. **The write list.** `PASS_WRITES` holds one name. The test in Task 4 compares every write the fake server saw with it.
2. **No embedder.** The signature of `placement::run` holds no address of one. Task 7 runs the real child and proves that no connection was tried.
3. **No scan for each document.** Task 3 counts the scans.
4. **An agent's refused call writes nothing.** Tasks 7, 8 and 10.
5. **The filters of the reading tool.** A gone document, a retracted workspace and an expired row must not show.

## File Structure

| File | Holds |
|---|---|
| `crates/hades-core/src/placement/mod.rs` | New. `PLACEMENTS`, `PASS_WRITES`, the bounds, `run` |
| `crates/hades-core/src/placement/model.rs` | New. The arithmetic. No I/O |
| `crates/hades-core/src/placement/near.rs` | New. Probes and near sets |
| `crates/hades-core/src/placement/store.rs` | New. `ensure_placements`, the write |
| `crates/hades-core/src/placement/read.rs` | New. The tool's reads |
| `crates/hades-core/src/db/index.rs`, `db/vector_rank.rs`, `retrieval.rs` | The TTL helper, `rank_indexed`, a shared cosine |
| `crates/hades-core/src/config/types.rs`, `config/snapshot.rs`, `config/hades.yaml` | The floors, the sealed run |
| `crates/hades-core/src/ingest_jobs/records.rs`, `dispatch.rs`, `service.rs` | Starting a run |
| `crates/hades-cli/src/commands/ingest.rs`, `home_read.rs`, `mcp_server.rs` | The tail of a job, the tool |
| `crates/hades-core/tests/placement_db.rs` | New. Contract `placement_db` |
| `crates/hades-core/tests/fixtures/placement/corpus.json` | New. Made by the script |
| `scripts/make_placement_corpus.py`, `scripts/check_placement.py`, and a test for each in `scripts/tests/` | New |

---

### Task 1: The arithmetic of a placement

**Proof:** given a near set, the choice of documents, workspaces and folder is fixed and tested without a database.

**Files:** create `placement/mod.rs`, `placement/model.rs`. Modify `lib.rs`, `retrieval.rs` (split out the cosine).

**Interfaces.** Consumes nothing. Produces:

```rust
pub const PLACEMENTS: &str = "hades_ws_placements";
pub const PASS_WRITES: [&str; 1] = [PLACEMENTS];

// retrieval.rs, used by TopK and by the pass, so one floor fits both
pub(crate) fn cosine(a: &[f32], a_norm: f64, b: &[f32]) -> Option<f64>;

// placement/model.rs
#[derive(Debug, Clone, PartialEq)]
pub struct Hit { pub parent: Arc<str>, pub chunk: Arc<str>, pub score: f64 }
/// The 40 best foreign hits. Ties go to the lower chunk key.
pub struct NearSet { /* private */ }
impl NearSet { pub fn push(&mut self, hit: Hit); pub fn into_hits(self) -> Vec<Hit>; }

pub struct Probe { sum: Vec<f64>, count: u32 }
impl Probe { pub fn add(&mut self, v: &[f32]) -> Result<(), PlacementError>; pub fn mean(self) -> Option<Vec<f32>>; }

pub struct Floors { pub near: f64, pub note: f64 }
pub struct NearDocument { pub key: Arc<str>, pub score: f64 }
pub fn near_documents(hits: &[Hit], floor: f64) -> Vec<NearDocument>; // up to 10
pub struct Offer { pub key: String, pub held: u32, pub note_score: Option<f64> }
pub fn offers(near: &[NearDocument], held_by: &HashMap<Arc<str>, BTreeSet<String>>,
    notes: &[(String, f64)], leave_out: &BTreeSet<String>, note_floor: f64) -> Vec<Offer>; // up to 2
pub fn near_folder(near: &[NearDocument], parent_of: &HashMap<Arc<str>, String>) -> Option<(String, u32)>;
```

- [ ] **Step 1: Write the failing tests** in `model.rs`:
  - `a_document_scores_by_its_best_chunk`: two hits of `a` at 0.7 and 0.9, one of `b` at 0.8. The order is `a` 0.9, `b` 0.8. Fails if scores are summed.
  - `a_document_under_the_floor_is_not_near`: 0.49 against a floor of 0.5 gives an empty list.
  - `a_workspace_is_offered_for_two_held_or_for_its_notes`: held 2 with no note score is offered. Held 1 with a note score under the floor is not. Held 0 at the floor is.
  - `held_ranks_before_the_note_score`: held 5 at 0.1 comes before held 2 at 0.9.
  - `a_left_out_workspace_is_never_offered`: it has the most held and is absent from the answer.
  - `the_folder_with_most_near_documents_wins`, with a tie that goes to the lower key.
  - `ties_do_not_depend_on_the_order_of_arrival`: the same hits pushed in two orders give the same near set.
  - `a_zero_or_non_finite_vector_has_no_probe`: `mean` returns `None`, and `add` refuses NaN.
  - In `retrieval.rs`, `the_shared_cosine_is_the_one_top_k_uses`: the score of one row through `TopK` equals `cosine`.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib placement::model`. Expected: it does not compile, the names are missing.
- [ ] **Step 3: Write the functions.** `TopK::insert` calls `cosine`. Its checks do not change.
- [ ] **Step 4: Run** the same command and `cargo test -p hades-core --lib retrieval`. Expected: PASS.
- [ ] **Step 5: Commit:** `Placement: choose near documents, workspaces and folder (g12 step 3)`

### Task 2: The collection, its expiry, and who may write it

**Proof:** the collection exists with its TTL index, and the agent account can read it only.

**Files:** create `placement/store.rs`. Modify `db/index.rs` (beside `ensure_lookup_index`, `:155`), `workspace/model.rs` (`AGENT_READ_GRANTS`), `user_arango.rs` (`make_workspace_store`, `:412`), `workspace_setup/database.rs:165`, `test_support.rs` (`make_agent`).

**Interfaces.** Consumes `AGENT_READ_GRANTS`. Produces:

```rust
/// A TTL index that removes a row once the time in `field` has passed.
/// Asks first. Refuses when a TTL index on another field or with another delay is there.
pub async fn ensure_ttl_index(pool: &ArangoPool, collection: &str, field: &str) -> Result<(), ArangoError>;
/// The collection, a lookup index on `job`, a TTL index on `expires_at`.
pub async fn ensure_placements(pool: &ArangoPool) -> Result<(), ArangoError>;
```

- [ ] **Step 1: Write the failing tests** on the cursor mock and `FakeArango`:
  - `the_ttl_index_is_asked_for_before_it_is_made`: with the index listed, no POST is sent. Without it, one POST with `{"type":"ttl","fields":["expires_at"],"expireAfter":0}`.
  - `another_ttl_index_is_refused_and_not_replaced`: an index with `expireAfter` 60 gives an error, and no DELETE is sent.
  - `placements_are_read_only_for_the_agent`: `AGENT_READ_GRANTS` holds the name, and `COLLECTIONS` and `AGENT_GRANTS` do not. Its comment says why.
  - `a_sync_repairs_a_user_made_before_placements`: after `hades user agent sync` on a fake user without the collection, the collection exists and its grant is `ro`.
  - `an_agent_create_still_works_without_the_collection`: `create` on the agent's login asks for the four collections only.
  - `is_data_owned` accepts the name.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib`. Expected: the new tests fail.
- [ ] **Step 3: Write it.** `make_workspace_store` calls `ensure_placements` before the grants are set, because ArangoDB refuses a grant on a missing collection. No lookup index goes on `expires_at`.
- [ ] **Step 4: Add the CI tests** in `tests/placement_db.rs`, and add `placement_db` to `DATABASE_CONTRACTS` in `scripts/test_isolated_database.py:23`. `ensure_placements_twice_makes_one_ttl_index` lists the indexes and finds one of type `ttl`.
- [ ] **Step 5: Run the gates**, and `cargo build -p hades-core --tests`. Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: add the suggestion collection with its expiry and grant (g12 step 3)`

### Task 3: The near set of a batch (waits on the s32 merge)

**Proof:** the index path makes one index query for each document and no scan. The scan path reads the vectors once for each batch.

**Files:** create `placement/near.rs`. Modify `db/vector_rank.rs`.

**Interfaces.** Consumes `NearSet`, `Probe`, `cosine`. Produces:

```rust
// vector_rank.rs: `rank` calls it too, so there is one index query in the code
pub(crate) enum Indexed { Full(Vec<Value>), Short(Vec<Value>) }
pub(crate) async fn rank_indexed<G: Send + 'static>(pool: &ArangoPool, cfg: &VectorIndexConfig,
    source: &VectorSource, request: &RankRequest<'_>, n_lists: u32, trained: u64, guard: G)
    -> Result<Indexed, ArangoError>;

// near.rs
pub(crate) struct Placeable { pub key: String, pub content_hash: String }
pub(crate) struct Near { pub hits: Vec<Hit>, pub answered_by: AnsweredBy } // Index or Exact
pub(crate) enum Found { Near(Near), NoVectors, TooLong }
pub(crate) async fn near_sets(pool: &ArangoPool, cfg: &VectorIndexConfig, path: &Route,
    batch: &[Placeable], deadline: Instant) -> Result<BTreeMap<String, Found>, PlacementError>;
/// Read once at the start of a run, from the index list and the row count.
pub(crate) async fn route(pool: &ArangoPool, cfg: &VectorIndexConfig, dimension: usize) -> Result<Route, PlacementError>;
```

How `near_sets` works:

1. It reads the vectors of 200 documents at a time and keeps only a sum for each. It records the model and the number of chunks.
2. With a ready index, each document of up to 960 chunks asks `rank_indexed` with a limit of its chunks plus 40. Its own chunks are dropped. A short answer is used as it is.
3. An index error for which `fallback_reason` has a reason sends the rest of the batch to the scan. Any other error ends the pass.
4. The scan reads pages of 2,000 rows with `FILTER emb._key > @after SORT emb._key LIMIT @page`. It scores each page against every waiting probe on a blocking thread, and checks the deadline between pages.
5. A scan that did not reach the end gives no answer for its batch. Those documents are counted in `left`.
6. Over 100,000 vectors the scan never starts. A long document is `TooLong`. An index that fails there ends the run with `skipped`, and rows already written stay.

- [ ] **Step 1: Write the failing tests** on the cursor mock:
  - `a_ready_index_answers_each_document_with_one_query`: three documents, three queries with `APPROX_NEAR_COSINE`, no page query.
  - `a_short_index_answer_starts_no_scan`.
  - `a_failed_index_sends_the_rest_to_one_scan`: the second of three index queries answers 1555. The mock then sees one pass of pages, not two.
  - `the_scan_reads_each_page_once_for_the_whole_batch`: 5 probes over 3 pages give 3 page queries.
  - `own_chunks_never_fill_the_near_set`: a document with 50 own chunks still gets 40 foreign hits on both paths.
  - `a_document_of_961_chunks_takes_the_scan`, and with 100,001 vectors it is `TooLong`. It is never `nothing_near`.
  - `a_scan_cut_by_the_deadline_gives_no_answer`: a partial near set is not returned.
  - `a_row_of_another_model_ends_the_pass`: the error is `mixed_models`.
  - The existing tests of `rank` pass unchanged.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib`. Expected: the new tests fail.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Add the CI test** `the_index_and_the_scan_name_the_same_near_documents` to `placement_db.rs`. It plants 300 vectors in 6 tight groups, builds the index with force, and compares the top 3 of 20 documents on both paths. Expected overlap: 54 of 60 or more.
- [ ] **Step 5: Run the gates.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: find near chunks through the index or one paged scan (g12 step 3)`

### Task 4: The pass

**Proof:** the pass writes suggestion rows and nothing else, with no embedder.

**Files:** modify `placement/mod.rs`, `placement/store.rs`, `config/types.rs`, `config/hades.yaml`.

**Interfaces.** Consumes Tasks 1 to 3. Produces:

```rust
/// Sealed into the child's config by the daemon. YAML cannot set it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlacementRun { pub job: String, pub for_user: Option<String>, pub started_by: String,
    pub wanted: bool, pub only: bool }

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlacementConfig { pub enabled: bool, pub near_floor: f64, pub note_floor: f64 }

pub enum Scope { Documents(Vec<String>), Missing }
/// Never returns an error: the report says what happened.
pub async fn run(pool: &ArangoPool, index: &VectorIndexConfig, cfg: &PlacementConfig,
    run: Option<&PlacementRun>, scope: Scope) -> PlacementReport;
```

Defaults: `enabled: true`, `near_floor: 0.5`, `note_floor: 0.5`. Both floors must lie in 0 to 1, or the config is refused at start. The comment in `config/hades.yaml` says the values are not measured yet.

The order of a run:

1. Return early for `no_job`, `off`, `model_bound`, `no_workspaces` (no `hades_workspaces` or no `saved_workspaces`), `no_vectors`, `no_documents`.
2. Call `ensure_placements`. Making the collection is the only other write, and its name is in `PASS_WRITES`.
3. List the documents. `Missing` pages `documents` by key, 2,000 at a time. It keeps a document with no live row, or whose row has another `content_hash`.
4. Read the workspace vectors once. One of another model has no note score, and that is not an error.
5. For each batch call `near_sets`. Then for each 100 documents read the links (`e._to` in the `documents/` and `home_files/` ids), the titles, the parent folders, and the workspaces declined on the old rows. A declined workspace, and one that holds the document, go into `leave_out`.
6. Write the rows.

`held` counts each near document once, also when a workspace holds both its document and its home file. The title is `extractor_metadata.title`, else the `name` of its `home_files` row, else the key.

**The write** is one stream transaction for each 100 rows, through `run_with_reads`. It declares `PASS_WRITES` for writing and `documents` for reading, so ArangoDB itself refuses any other write in it. Inside it:

- read each document's `content_hash` again, and drop a row whose document changed or is gone
- read the old rows, and carry over `declined` and each workspace whose state is `declined`
- leave those workspaces out of the new row
- write with `overwriteMode: "replace"`

The second read of the old rows catches a ruling made after step 5. An offer dropped there is not replaced by the next best.

- [ ] **Step 1: Write the failing tests** on the mock:
  - `the_pass_writes_only_the_named_collections`: run a full pass, then take from `mock.events` every POST, PUT, PATCH and DELETE on `document`, `collection` and `index`, the write and exclusive lists of each `transaction/begin`, and each cursor whose query holds INSERT, UPDATE, REPLACE, REMOVE or UPSERT. The set of names equals `PASS_WRITES`. The test first checks that the set is not empty.
  - `the_write_scan_sees_a_foreign_write`: the same helper, fed one planted event for `saved_holds_edges`, returns that name. Without it the test above could pass by seeing nothing.
  - `a_failed_read_of_links_is_a_failed_pass_not_an_error`.
  - `a_document_changed_since_it_was_read_gets_no_row`: `changed` is 1.
  - `a_declined_workspace_is_not_offered_again`: the old row holds `ws1` declined and `ws1` ranks first. The new row leaves it out and keeps it in `declined`.
  - `a_workspace_that_holds_the_home_file_is_not_offered_the_document`.
  - `an_empty_near_set_says_nothing_near`.
  - `the_expiry_is_30_days_after_made_at_in_the_servers_form`.
  - `a_run_past_its_time_reports_what_is_left`: `state` is `ok`, `reason` is `time`.
  - One test for each early return, each with no write event.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib placement`. Expected: FAIL.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Add the CI tests** to `placement_db.rs`:
  - `a_pass_leaves_every_other_collection_as_it_was`: count and checksum every collection before and after. Only `hades_ws_placements` differs.
  - `missing_places_what_a_stopped_run_left`: delete 3 of 10 rows, change the hash on 1, run `Missing`. It places 4.
  - `the_transaction_cannot_write_an_edge`: an INSERT into `saved_holds_edges` inside the pass's transaction is refused by ArangoDB.
- [ ] **Step 5: Run the gates.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: write one suggestion row for each new document (g12 step 3)`

### Task 5: The corpus of halved documents and its bars

**Proof:** the design's bars are met in CI with no embedder.

**Files:** create `scripts/make_placement_corpus.py`, `scripts/tests/test_make_placement_corpus.py`, `crates/hades-core/tests/fixtures/placement/corpus.json`. Modify `placement_db.rs`.

**The corpus.** The script holds 4 topics of 10 subjects, with a word list and sentence patterns for each, and 10 outside subjects. It writes each document, then cuts it at the middle paragraph. A fixed seed makes the output the same on every run. It reads no file and no network. Each half is 150 to 400 words, so one or two chunks. The output holds `{topics, documents: [{topic, subject, first, second}], outside, purposes}`.

**The vectors in CI.** A function in the test file turns each half into 2,048 numbers. It hashes each word of 4 letters or more with FNV-1a into one of 2,048 places, counts, and normalizes. It lives in the test and nowhere in the library. These vectors show that the pass picks the right rows from good vectors. They say nothing about Jina's vectors.

**The bars**, from part 10 of the design:

| Count over the 40 second halves | At least |
|---|---|
| Its first half is the top near document | 36 |
| Its topic's workspace is the top suggestion | 32 |
| Its topic's workspace is one of the 2 | 38 |
| The folder named is its topic's | 32 |

Of the 10 outside documents, at most 2 may get any workspace suggestion. The design's count of 0 embedder calls is proved in Task 7. Rows in every edge collection and in `saved_workspaces` do not change.

- [ ] **Step 1: Write the failing Python tests.** `the_script_writes_the_committed_file_byte_for_byte`, `there_are_40_documents_in_4_topics_and_10_outside`, `no_half_repeats_a_whole_sentence_of_the_other`. The third stops a corpus that is too easy.
- [ ] **Step 2: Run** `python3 -m unittest discover -s scripts/tests -p 'test_make_placement_corpus.py' -v`. Expected: FAIL, no script.
- [ ] **Step 3: Write the script** and make the fixture with it.
- [ ] **Step 4: Write the CI test** `the_halved_documents_meet_their_bars`. It plants 40 first halves in 4 folders, 4 saved workspaces with their edges and vectors, then 40 second halves and 10 outside documents. It runs the pass over those 50 and prints every count before it asserts. The test has its own floors, as constants with a comment that says they fit word counts only.
- [ ] **Step 5: Set the test's two floors once**, from the first CI run's printed scores. A bar in the table may be changed once, with the reason in the pull request, and only before any floor is tuned to it.
- [ ] **Step 6: Commit:** `Placement: a generated corpus of halved documents and its bars (g12 step 3)`

### Task 6: The `placements` read

**Proof:** `workspace.read` with op `placements` returns a summary or a page of rows, bounded, and never shows a suggestion that no longer holds.

**Files:** create `placement/read.rs`. Modify `workspace/model.rs` (`ReadOp`, `ReadRequest::check`), `workspace/store.rs` (`read`, `:1193`), `command_table.rs` if it lists ops.

**Interfaces.** Produces:

```rust
// a new variant of ReadOp
Placements { job: Option<String>, workspace: Option<String>, state: Option<PlacementFilter>,
    after: Option<String>, limit: Option<u32> }
pub enum PlacementFilter { Open, Ruled, NothingNear }
pub(crate) async fn placements(pool: &ArangoPool, query: PlacementsQuery) -> Result<Value, HandlerError>;
```

Every argument is checked in `ReadRequest::check`, before any query:

| Argument | Limit | Refusal, as an invalid parameter |
|---|---|---|
| `job` | 32 hexadecimal characters | `a job id is 32 hexadecimal characters` |
| `workspace` | 16 hexadecimal characters | The text `check_workspace` has today |
| `state` | `open`, `ruled`, `nothing_near` | serde names the three |
| `after` | A document key, 1 to 254 bytes of ArangoDB's key characters | `after is a document key from a page of placements, at most 254 bytes` |
| `limit` | 1 to 200, 50 when left out | `InvalidLimit`, as for the other reads |
| `after` with no filter | Not taken | `after continues a page of rows. The summary has one page` |

**With no `job`, `workspace` or `state`** the answer is a summary of the newest 20 jobs. For each: `job`, `made_at`, `documents`, `nothing_near`, `workspaces` (top 10 of `{key, name, suggested_for}`), `folders` (top 10 of `{key, name, documents}`), and `more_workspaces`, `more_folders`. The server does the counting. It reads at most 100,000 rows, and `truncated` says when there were more.

**With a filter** the answer is `{placements: [...], next}` in key order. A row holds the fields of "The row" less `for_user`. `next` is null on the last page.

All reads leave out an expired row, a row whose document is gone, and a workspace that is no longer in `saved_workspaces`. A row that loses both its workspaces still shows its near documents. A reply holds at most 1 MiB, and a page ends early before it passes that. A database without the collection gives an empty answer, and the read does not make it.

- [ ] **Step 1: Write the failing tests:**
  - `a_bad_placements_argument_is_refused_before_any_query`: each row of the table, and `mock.events` is empty after each.
  - `a_database_without_placements_answers_empty_and_makes_nothing`.
  - `a_page_ends_before_its_byte_limit_and_names_where_to_go_on`: `next` gives the row that did not fit.
  - `placements_is_an_agent_read`: tier `Agent`, write scope none.
- [ ] **Step 2: Run** `cargo test -p hades-core --lib`. Expected: FAIL.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Add the CI tests** to `placement_db.rs`:
  - `a_retracted_workspace_leaves_the_suggestions`: save, place, retract, read. The row has no workspaces, and the stored row did not change.
  - `a_purged_document_and_an_expired_row_do_not_show`.
  - `the_summary_counts_match_the_rows`: the sums over all pages equal the summary.
- [ ] **Step 5: Run the gates.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: read suggestions by job, workspace or state (g12 step 3)`

### Task 7: The pass at the end of an ingest job

**Proof:** `ingest_start` places what it read. `placement_only` places what has no row, and reads no file.

**Files:** modify `config/snapshot.rs` (`Envelope`), `config/types.rs`, `dispatch.rs` (`IngestStartParams`, `:536`), `service.rs` (`apply_transport_authority`, the ingest path check at `:558`), `ingest_jobs/records.rs`, `hades-cli/src/main.rs`, `commands/ingest.rs`, `mcp_server.rs:1122`.

**Interfaces.** Consumes `placement::run`, `PlacementRun`. Produces:

```rust
pub struct IngestStartParams {
    /// Absent only with `placement_only`.
    pub path: Option<String>,
    pub force: bool,
    pub allow_degraded_enrichment: bool,
    /// `false` leaves the placement pass out.
    pub placement: Option<bool>,
    #[serde(default)] pub placement_only: bool,
    /// Set by the service from the transport, never read from a request.
    #[serde(skip)] pub caller: Option<Caller>,
}
// ingest_jobs/records.rs
pub(crate) async fn start_placement(pool: &ArangoPool, config: &HadesConfig, caller: &Caller) -> Result<Value, HandlerError>;
```

- `HadesConfig` gains `placement: PlacementConfig` and `placement_run: Option<PlacementRun>`. The second is `#[serde(skip)]` and travels in the envelope, as `ingest_binding` does. The envelope version becomes 5, or one above what s49 leaves. Older versions load with no run, which reports `no_job`.
- `start_placement` reserves the relative name `placement/<database>`. It never overlaps a real tree, because those are absolute. A second run over one database is refused by the text admission has today. The job row has `kind: "placement"`.
- In the child, `main.rs` checks `placement_run.only` before it builds any client. An input path beside it is an error.
- `ingest_file` adds `document_key` to its result. The tail passes the keys of documents that succeeded and were not skipped.
- `run_unified` calls the pass right after `index_tail`, on each path that prints the envelope. `run`, for one file, calls the pass and has no index step.

Refusals, all as invalid parameters before a job row is written:

| Request | Text |
|---|---|
| Neither `path` nor `placement_only` | `path is missing. Only placement_only runs without one` |
| `placement_only` with a `path` or `force` | `placement_only reads no file, so it takes no path and no force` |
| `placement_only` with `placement: false` | `placement_only and placement false exclude each other` |

- [ ] **Step 1: Write the failing tests:**
  - `a_sealed_run_survives_the_handoff`, and `yaml_cannot_set_a_placement_run`.
  - `an_ingest_result_names_its_document_key`.
  - `a_skipped_file_is_not_placed`: one stored, one unchanged, and the scope holds one key.
  - `a_failed_pass_leaves_the_ingest_completed`: `outcome` is `completed` and `placement.state` is `failed`.
  - One test for each refusal, with no write event.
  - `a_session_that_restricts_itself_starts_no_pass`: `placement_only` in an agent session is `ACCESS_DENIED`, and the mock saw no request.
  - `a_request_cannot_name_the_caller_of_a_run`: `caller` in the params is refused.
  - The transport tests for `ingest_start` still refuse a path outside the roots.
- [ ] **Step 2: Run** `cargo test --workspace --lib --bins`. Expected: FAIL.
- [ ] **Step 3: Write it.**
- [ ] **Step 4: Add the CI tests** in `crates/hades-cli/tests/placement_job.rs`, contract `placement_job`. Each runs the real binary with a sealed config, over a database with 3 unplaced documents, and expects 3 rows.
  - `a_placement_only_child_works_with_the_embedder_stopped`: both service sockets name paths in a temp folder that holds nothing. The folder is still empty after.
  - `a_placement_only_child_tries_no_connection`: both sockets are listeners that count accepts, and the count is 0. One request to `/v1/models` would make it 1.
- [ ] **Step 5: Update** `docs/daemon-protocol.md` (the params, the `placement` result), and the argument texts:
  - `path`: add `Absent only when placement_only is true.`
  - `placement`: `False leaves out the placement pass, which suggests near documents, saved workspaces and a folder for each newly read document. Default true.`
  - `placement_only`: `True reads no file and places every stored document that has no suggestion yet. Default false.`
- [ ] **Step 6: Run the gates.** Expected: PASS.
- [ ] **Step 7: Commit:** `Placement: run the pass as the last phase of an ingest job (g12 step 3)`

### Task 8: The home read, and what forgetting a file touches (waits on s49's Tasks 5, 7 and 8)

**Proof:** `home_ingest` builds the index, then places. A dry run of `home_forget` names the saved workspaces that hold a file.

**Files:** modify `hades-cli/src/commands/home_read.rs`, s49's `IngestParams`, `start_home`, `links_to` and forget reply, `mcp_server.rs`.

**Interfaces.** Consumes `run_keyed`, `index_tail`, `start_placement`. Produces: `IngestParams` gains `placement` and `placement_only`, with the meaning and texts of Task 7. Each reading in the reply of a dry run gains `saved_in: {total, workspaces: [{key, name}]}`, up to 10.

- `home_read::run` calls `index_tail` after the documents and the code, then the pass with the keys of `KeyedResult` that were read and have no error. Its envelope gains `vector_index` and `placement`. If s49 has added the index step by then, keep its call and add only the pass.
- `placement_only` with `files`, `older_than` or `dry_run` is refused: `placement_only reads no file, so it takes no files, older_than or dry_run`.
- `home_ingest` with `placement_only` calls `start_placement`. It does not need the read lock, the embedder or the extractor.
- `saved_in` looks for edges to `documents/K` and `home_files/K`. It changes nothing about what a forget removes or keeps.

- [ ] **Step 1: Write the failing tests:** `a_home_read_indexes_then_places` checks the order of requests on the mock. `a_failed_home_file_is_not_placed`. `placement_only_starts_with_the_embedder_down`. `a_dry_forget_names_the_workspaces_that_hold_a_file`: 12 workspaces give a total of 12 and 10 names, and the mock saw no write. One test for the refusal.
- [ ] **Step 2: Run** the gates. Expected: the new tests fail.
- [ ] **Step 3: Write it**, with the lines in `docs/daemon-protocol.md`.
- [ ] **Step 4: Add the CI test** to s49's `tests/home_read.rs`: `an_agents_entry_starts_no_placement`. Its `home_ingest` with `placement_only` is `ACCESS_DENIED`. The jobs collection and `hades_ws_placements` have the same count before and after.
- [ ] **Step 5: Run the gates.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: place after a home read, and name saved workspaces in a forget (g12 step 3)`

### Task 9: The tool `workspace_placements`

**Proof:** the tool list has one more tool, its text reads as a catalog, and bad arguments never reach the database.

**Files:** modify `mcp_server.rs`, `mcp_protocol_tests.rs`, `testdata/mcp_tools_list.json`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `docs/mcp-deployment.md`.

The tool text:

> Placement suggestions made after an ingest. For each newly read document: up to 3 near documents, up to 2 saved workspaces, and the folder its near documents sit in, with the scores behind each. Suggestions are held outside the graph and are removed 30 days after they are made. Accepting or declining one is held for the credential that owns the database. With no job, workspace or state, the answer is a summary of the newest jobs.

| Argument | Text |
|---|---|
| `job` | `Job id of an ingest, 32 hexadecimal characters. Limits the rows to that job.` |
| `workspace` | `Saved workspace id, 16 hexadecimal characters. Limits the rows to those that suggest it.` |
| `state` | `open, ruled or nothing_near. nothing_near marks a document with no near document.` |
| `after` | `The next value of the page before, at most 254 bytes.` |
| `limit` | `Rows in one page, 1 to 200. Default 50.` |

- [ ] **Step 1: Write the failing tests:** the count of tools goes up by one from what the merge holds. `workspace_placements_maps_to_the_placements_read` checks each argument. The existing test `every_agent_facing_text_reads_as_a_catalog_not_directions` covers the new texts. `the_placement_refusals_read_as_a_catalog` runs the refusals of Tasks 6 to 8 through the same phrase list.
- [ ] **Step 2: Run** `cargo test -p hades-cli --bins mcp`. Expected: FAIL.
- [ ] **Step 3: Write the tool**, and make the tool list file again the way its test describes.
- [ ] **Step 4: Write the documents.** The coverage table gains one row for `hades_ws_placements`, read by `workspace_placements`. The vocabulary says the pass is a third kind of writer, `placement`, that no request can claim.
- [ ] **Step 5: Run the gates.** Expected: PASS.
- [ ] **Step 6: Commit:** `Placement: add the workspace_placements tool (g12 step 3)`

### Task 10: The check with logins on, and the check with real vectors (waits on Tasks 8 and 9)

**Proof:** two clients over MCP each see only their own suggestions, and ArangoDB itself holds the agent out.

**Files:** modify `crates/hades-cli/tests/account_wall.rs`. Create `scripts/check_placement.py`, `scripts/tests/test_check_placement.py`. Modify `docs/mcp-deployment.md`.

- [ ] **Step 1: Write the CI tests** in `account_wall.rs`:
  - `account_wall_placements_over_mcp`: clients `laptop` and `reader` each have a database and a user. Both databases are planted with different documents and placed. Each client's summary and rows name only its own documents. `reader` naming the database of `laptop` gets the refusal other reads give. Each row has `made_by: "placement"`, its own user in `for_user`, and the job's id.
  - `an_agent_entry_reads_placements_and_starts_none`: the agent of `laptop` reads the rows. Its `home_ingest` and `ingest_start` with `placement_only` are `ACCESS_DENIED`. The counts of every collection are the same before and after.
  - `arangodb_holds_the_agent_account_out_of_placements`: with no tier check in the way, a direct insert, update and remove on the agent's login are each refused with 403.
- [ ] **Step 2: Write `check_placement.py`** with its tests against a fake server. It is modeled on `scripts/check_retrieval_eval.py`: the same connection arguments and the client of `check_mcp_workflow.py`. It has two parts. `--write-tree DIR` writes the corpus as files in topic folders into an empty folder. `--job ID` reads the placements of a finished job over MCP and prints the five counts over documents, each beside its bar, and the scores. It exits 1 when a bar is missed. It never starts an ingest and never writes to the database. Tests: `a_missed_bar_exits_1`, `a_folder_with_files_is_refused`, `every_page_is_read`.
- [ ] **Step 3: Build and run** the gates, `cargo build -p hades-cli --tests`, and `python3 -m unittest discover -s scripts/tests -p 'test_*.py'`. Expected: PASS.
- [ ] **Step 4: Write the section** "Placement suggestions after an ingest" in `docs/mcp-deployment.md`: what the pass does, how to leave it out, the states, what `left` means, and that the rows expire.
- [ ] **Step 5: Commit:** `Placement: prove the walls over MCP and add the corpus check (g12 step 3)`

---

## After the last task

These are checks on the backend host, after a deploy the owner has approved. They need a database made for the check, never one in use.

| Look at | It should show |
|---|---|
| The corpus read with the real embedder, 40 first halves, 4 saves, then the other 50 | The bars of Task 5, from `check_placement.py` |
| The scores that check prints | The gap between topic documents and outside documents. Set `near_floor` and `note_floor` once from it, and write both into `config/hades.yaml` with the date |
| A `placement_only` job with the embedder stopped | State `ok`, and the embedder's log has no request |
| The time in `ms`, and the child's peak memory | Replace the arithmetic in "The bounds" |
| The index list of `hades_ws_placements` | One TTL index, made through the read-write proxy |

## What later steps build on

- **s62** reads the row by document key. It sets `workspaces[].state`, `state: "ruled"`, `declined` and `dropped_into`. It must write in a transaction that takes `hades_ws_placements` exclusively, so that a pass and a ruling cannot cross.
- **s62** proves the 30-day removal with a row whose `expires_at` is in the past.
- **s56 or later** may use `rank_indexed` where one scan for each question is too dear.

## Notes for the pull request

- `CLAUDE.md` does not describe the last phase of an ingest job. Its section "Ingest paths" needs one sentence on the index step and the placement pass. The owner edits that file.
- Name the five differences from the design in the description.
- State that the floors are guesses until the check with real vectors has run.

## Not verified

- No code of s59, s60 or s49 existed when this was written. Their names come from their plans.
- Every time and memory figure is arithmetic. A scan of 100,000 vectors for each 2,000 documents may take most of the 30 minutes at 20,000 documents.
- How slow the probes are in a database without the home map. `home.yaml` gives `embeddings` a lookup index on `parent_key`, and a plain document ingest does not. Without one, each read of 200 probes reads the whole collection. The pass must not add it, because that is a write outside its list.
- Whether the proxies pass a TTL index. The route is the one other indexes use.
- An old report (ArangoDB issue 12807) says a TTL index stopped working beside a persistent index on the same field. This plan puts none on `expires_at`. I did not confirm whether 3.12 still has the fault.
- Whether the word-count vectors meet all bars. Task 5 finds out in CI.

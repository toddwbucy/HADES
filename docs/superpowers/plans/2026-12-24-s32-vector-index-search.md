# s32: Vector-Index Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A collection that holds enough vectors gets an ArangoDB vector index, search goes through it with the exact scan as the fallback, and every response says which one answered.

**Architecture:** Two new modules in `hades-core`. `db::vector_index` holds the rules as pure functions (the bar, the list count, the probe count, the index name, build or keep or rebuild or drop) and the build itself (`ensure`). `db::vector_rank` holds the one ranking function that search and the check command both call. It reads the index list, picks the index or the scan, and folds the rows through the existing `retrieval::TopK` on either path. The tree ingest calls `ensure` as its last step.

**Tech Stack:** Rust 2024, ArangoDB 3.12 vector index (`APPROX_NEAR_COSINE`). No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-24-g14-vector-index-search-design.md`

This plan is written as if Todd picks both recommendations. Task 4 depends on `g14-index-build-trigger` (`ingest-end`). Task 5 depends on `g14-index-below-bar` (`keep-and-report`). Each says what changes with another answer.

## Global Constraints

- The implementers' machine has no Docker and no test ArangoDB. A test that needs a database runs only in CI, in the job **"Isolated database contracts"** (`python3 scripts/test_isolated_database.py --docker`). For such a test the local evidence is two things: the target builds, and running it prints `skipping: ARANGO_SOCKET must name an explicitly isolated test server`. The proof is the CI job.
- Database tests use `hades_core::test_support::with_temp_db`. No test names a real database.
- Start no service. No ssh, sudo, systemctl or docker in Tasks 1 to 5.
- No vector dimension, model name or collection name in non-test Rust. The dimension and model come from stored rows. Collection names come from `CollectionProfile`.
- Managed databases keep the exact scan. `graph_embed.neighbors` is not touched.
- Agent-facing text keeps catalog voice. `every_agent_facing_text_reads_as_a_catalog_not_directions` must keep passing.
- Nothing reads, writes or names the database `Conveyance_KG`.
- `tracing` for logs, `thiserror` in `hades-core`. Comments say why, and cite s32.
- Docs, evidence and the PR body carry no host names, addresses or home paths.
- Before each commit: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings`.

## Review Focus

1. **A true top row sits in a list the search did not probe.** A person expects the same top rows from both paths. Pinned by `index_and_scan_return_the_same_top_rows` (Task 3), and measured on real data by `index-verify` (Task 5).
2. **A `limit` larger than the probed lists hold, up to 1,000.** A person expects a full answer. Pinned by `n_probe_covers_a_large_limit` (Task 1), `a_limit_of_1000_ranks_through_the_index` and `a_short_index_answer_falls_back_to_the_scan` (Task 3).
3. **A row stored after the build.** A person expects it to be found at once. Pinned by `a_row_added_after_the_build_is_found` (Task 3).
4. **A stored row from another model among the candidates.** The scan fails such a search by name, and the index path must too. Pinned by `a_foreign_model_row_among_the_candidates_fails_the_search` (Task 3).
5. **A build that fails, or outlives its call, at the end of an ingest.** A person expects the ingest result to stand and to say what happened. Pinned by `a_failed_build_is_reported_not_raised` (Task 2) and `a_dead_database_never_fails_the_ingest_tail` (Task 4).

---

### Task 1: The rules, as pure functions

**Files:**
- Create: `crates/hades-core/src/db/vector_index.rs`
- Modify: `crates/hades-core/src/db/mod.rs` (add `pub mod vector_index;`)
- Modify: `crates/hades-core/src/db/index.rs:52-67` (`IndexInfo`)
- Modify: `crates/hades-core/src/config/types.rs:454-472` (`VectorIndexConfig`)
- Modify: `config/hades.yaml:112-115`, `crates/hades-core/tests/config_integration.rs:75-77`

**Interfaces:**
- Produces, in `db::vector_index`:
  - `pub const INDEX_NAME_PREFIX: &str = "hades_vec_";` and `pub const VECTOR_FIELD: &str = "embedding";`
  - `pub fn index_name(trained: u64) -> String` and `pub fn trained_count(name: &str) -> Option<u64>`
  - `pub fn n_lists(rows: u64) -> u32`, `pub fn candidates(limit: u32) -> u32`, `pub fn n_probe(n_lists: u32, trained: u64, candidates: u32, probe_percent: u32) -> u32`
  - `#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)] #[serde(rename_all = "lowercase")] pub enum Action { Leave, Build, Keep, Rebuild, Drop }`
  - `pub fn plan(rows: u64, min_vectors: u64, trained: Option<u64>) -> Action`
  - `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub struct VectorSource { pub collection: &'static str, pub key_field: &'static str, pub foreign_key: &'static str }` with `VectorSource::text(profile: &CollectionProfile) -> Self`, `VectorSource::figures(profile: &CollectionProfile) -> Option<Self>` and `pub fn vector_sources() -> Vec<VectorSource>`
- Produces, elsewhere:
  - `VectorIndexConfig { pub min_vectors: u64, pub probe_percent: u32 }`, defaults `2_000` and `25`. The three old fields are removed.
  - `IndexInfo` gains `training_state: Option<String>` (`trainingState`), `error_message: Option<String>` (`errorMessage`) and `is_newly_created: Option<bool>` (`isNewlyCreated`), each `#[serde(default)]`.

- [ ] **Step 1: Write the failing tests** in `vector_index.rs` `tests`:

```rust
#[test]
fn the_name_carries_the_trained_count() {
    assert_eq!(index_name(2048), "hades_vec_2048");
    assert_eq!(trained_count("hades_vec_2048"), Some(2048));
    for other in ["idx_123", "hades_vec_", "hades_vec_12x", "HADES_VEC_5", ""] {
        assert_eq!(trained_count(other), None, "{other}");
    }
}

#[test]
fn lists_are_the_square_root_of_the_rows() {
    for (rows, lists) in [(0, 1), (1, 1), (2, 1), (3, 2), (300, 17), (1024, 32), (2000, 45), (100_000, 316)] {
        assert_eq!(n_lists(rows), lists, "{rows}");
    }
}

#[test]
fn probes_are_a_share_of_the_lists() {
    assert_eq!((candidates(10), candidates(1000)), (26, 1016));
    // (lists, trained, candidates, percent) -> probes
    for ((lists, trained, wanted, percent), probes) in [
        ((16, 1024, 26, 25), 4), // the benchmark pilot's setting
        ((45, 2000, 26, 25), 12),
        ((316, 100_000, 26, 25), 79),
        ((316, 100_000, 26, 0), 4), // the percent is held to 1..=100
        ((316, 100_000, 26, 250), 316),
        ((1, 5, 26, 25), 1),
    ] {
        assert_eq!(n_probe(lists, trained, wanted, percent), probes, "{lists} {trained} {wanted} {percent}");
    }
}

#[test]
fn n_probe_covers_a_large_limit() {
    assert_eq!(n_probe(17, 300, 26, 25), 6);
    assert_eq!(n_probe(45, 2000, 1016, 25), 45);
    assert_eq!(n_probe(316, 100_000, 1016, 25), 79);
}

#[test]
fn the_plan_builds_keeps_rebuilds_and_drops() {
    use Action::*;
    // (rows, bar, rows at the last build) -> action
    for ((rows, bar, trained), action) in [
        ((1999, 2000, None), Leave),
        ((2000, 2000, None), Build),
        ((3999, 2000, Some(2000)), Keep),
        ((4000, 2000, Some(2000)), Rebuild),
        ((2500, 2000, Some(5000)), Rebuild),
        ((1500, 2000, Some(2000)), Keep),
        ((1000, 2000, Some(2000)), Drop),
        ((0, 2000, Some(0)), Drop),
        ((300, 2000, Some(300)), Keep), // built by hand below the bar
        ((600, 2000, Some(300)), Rebuild),
    ] {
        assert_eq!(plan(rows, bar, trained), action, "{rows} {bar} {trained:?}");
    }
}

#[test]
fn vector_sources_come_from_the_profiles() {
    let mut got: Vec<_> = vector_sources().iter().map(|s| (s.collection, s.key_field, s.foreign_key)).collect();
    got.sort();
    assert_eq!(got, [
        ("codebase_embeddings", "chunk_key", "file_key"),
        ("embeddings", "chunk_key", "parent_key"),
        ("figure_embeddings", "figure_key", "parent_key"),
    ]);
}
```

Two more in the same module, since `config/types.rs` and `db/index.rs` have no test module:
  - `vector_index_defaults_and_a_file_with_the_old_keys`: `VectorIndexConfig::default()` is `(2_000, 25)`. The YAML `default_n_probe: 10\nmetric: cosine\nauto_n_lists: true\n` still loads, to the same two values.
  - `index_info_reads_the_training_state`: an index JSON with `"isNewlyCreated": true, "trainingState": "unusable", "errorMessage": "too few rows"` gives `Some(true)`, `Some("unusable")`, `Some("too few rows")`. One with none of the three gives `None` for each.

- [ ] **Step 2: Run them and watch them fail**

Run: `cargo test -p hades-core --lib vector_index`
Expected: compile errors, because `db::vector_index` does not exist and `VectorIndexConfig` has no `min_vectors`.

- [ ] **Step 3: Implement** the Interfaces. The tests do not fix these three rules, so they are given here. All use integer math in `u64`.
  - `n_lists`: the square root of `rows`, rounded to nearest, at least 1.
  - `n_probe`: `share = ceil(n_lists * clamp(percent, 1, 100) / 100)`. `cover = ceil(candidates * 4 * n_lists / max(trained, 1))`, which is the lists that hold four times the candidates at the average list size. The answer is `max(share, cover)` held to `1..=n_lists`.
  - `plan`: with no index, `Build` when `rows >= min_vectors`, else `Leave`. With an index: `Drop` when `rows == 0`. `Rebuild` when `rows >= 2 * trained`. When `2 * rows <= trained`, `Rebuild` if `rows >= min_vectors`, else `Drop`. Otherwise `Keep`.
  - `vector_sources`: for each profile in `CollectionProfile::all()`, its text source (`key_field` `chunk_key`, the profile's `foreign_key`), then its figure source when it names `figure_embeddings` (`key_field` `figure_key`, `foreign_key` `parent_key`).
  - In `config/hades.yaml` replace the three keys with `min_vectors: 2000` and `probe_percent: 25`, each with a one-line comment. Update the three asserts in `config_integration.rs`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-core --lib vector_index && cargo test -p hades-core --test config_integration`
Expected: all pass.

- [ ] **Step 5: Commit** `Add the vector index rules: bar, lists, probes, name, plan (s32)`.

### Task 2: Build the index, and the two operator commands

**Files:**
- Modify: `crates/hades-core/src/db/vector_index.rs`, `crates/hades-core/src/db/index.rs:96-152`, `crates/hades-core/src/db/transport.rs:263`, `crates/hades-core/src/db/error.rs`
- Modify: `crates/hades-core/src/dispatch.rs` (`DbCreateIndexParams` `:411-419`, the arm at `:1417`, `handlers::db_create_index` `:2932-2975`, `test_command_roundtrip_db_create_index`)
- Modify: `crates/hades-cli/src/commands/db.rs:250-263`, `db_write.rs:286-312`, `db_read.rs:355-399`, `crates/hades-cli/src/main.rs:1065`
- Modify: `crates/hades-core/tests/arango_index.rs:65-72`, `crates/hades-core/tests/retrieval_benchmark.rs:103`, `scripts/bident_burn_smoke.sh:222` (drop `--dimension 2048`)
- Create: `crates/hades-core/tests/vector_index_db.rs`
- Modify: `scripts/test_isolated_database.py:18-19` (add `"vector_index_db"` to `DATABASE_CONTRACTS`)

**Interfaces:**
- Consumes: everything Task 1 produces.
- Produces:
  - `ArangoClient::with_request_timeout(self, timeout: Duration) -> Self` and `ArangoError::is_request_timeout(&self) -> bool`, true for the transport's `request timed out` error (`db/transport.rs:389-394`).
  - `pub struct VectorIndexSpec<'a> { pub name: Option<&'a str>, pub field: &'a str, pub dimension: u32, pub n_lists: u32, pub default_n_probe: u32, pub metric: VectorMetric, pub in_background: bool, pub request_timeout: Option<Duration> }` and `index::create_vector_index(pool: &ArangoPool, collection: &str, spec: &VectorIndexSpec<'_>) -> Result<IndexInfo, ArangoError>`. It keeps the `require_legacy` guard. The rows-divided-by-15 rule and its interpolated count query are gone.
  - `pub const BUILD_TIMEOUT: Duration = Duration::from_secs(110);`
  - `#[derive(Debug, Clone, Serialize)] pub struct IndexStatus { pub collection: String, pub present: bool, pub vectors: u64, pub index: Option<String>, pub trained: Option<u64>, pub n_lists: Option<u32>, pub dimension: Option<u64>, pub training_state: Option<String>, pub other_vector_indexes: Vec<String>, pub action: Action }`
  - `#[derive(Debug, Clone, Serialize)] pub struct IndexReport { pub collection: String, pub vectors: u64, pub outcome: &'static str, pub reason: Option<String>, pub index: Option<String>, pub n_lists: Option<u32>, pub duration_ms: u64 }`
  - `pub async fn status(pool: &ArangoPool, cfg: &VectorIndexConfig, collection: &str) -> Result<IndexStatus, ArangoError>`
  - `pub async fn ensure(pool: &ArangoPool, cfg: &VectorIndexConfig, collection: &str, force: bool) -> IndexReport` and `pub async fn ensure_all(pool: &ArangoPool, cfg: &VectorIndexConfig, force: bool) -> Vec<IndexReport>`
  - `DbCreateIndexParams { #[serde(default)] pub collection: Option<String>, #[serde(default)] pub force: bool }` and `handlers::db_create_index(pool, config, collection: Option<&str>, force: bool) -> Result<Value, HandlerError>`, which returns `{"indexes": [IndexReport]}`.
  - CLI: `hades db create-index [-c C] [--force]`. `hades db index-status [-c C]` prints one `IndexStatus` per vector collection under `indexes`.

`ensure` never returns an error. Its outcomes:

| `outcome` | `reason` | When |
|---|---|---|
| `skipped` | `managed_database` or `absent` | A managed database, or the collection does not exist |
| `none` | `below_threshold` | No index, and fewer rows than the bar |
| `built`, `rebuilt`, `kept` | none | |
| `dropped` | `below_threshold` | |
| `pending` | `build_timed_out` | The create call timed out. The server keeps building |
| `failed` | `mixed_rows`, or the error's text | |

- [ ] **Step 1: Write the failing unit tests.** In `vector_index.rs` `tests`, with a pool whose two sockets do not exist (copy `pinned_dead_pool` from `dispatch.rs:8197-8205`):

```rust
#[tokio::test]
async fn a_failed_build_is_reported_not_raised() {
    let (_dir, pool) = dead_pool();
    let report = ensure(&pool, &VectorIndexConfig::default(), "embeddings", false).await;
    assert_eq!(report.outcome, "failed");
    assert!(report.reason.is_some_and(|r| !r.is_empty()));
    assert_eq!(ensure_all(&pool, &VectorIndexConfig::default(), false).await.len(), vector_sources().len());
}
```

Three more:
  - `a_request_timeout_is_told_apart` in `vector_index.rs`: `ArangoError::Request("request timed out after 110s".into()).is_request_timeout()` is true, and the same with `"other"` is false.
  - `test_command_roundtrip_db_create_index` in `dispatch.rs`, replaced: `{"force": true}` parses to `collection: None` and `force: true`. The shape from before s32, `{"collection": "embeddings", "dimension": 2048}`, is an error.
  - `db_create_index_refuses_a_collection_no_profile_names_before_any_io` in `dispatch.rs`: on `pinned_dead_pool`, `handlers::db_create_index(&pool, &config, Some("documents"), false)` is `HandlerError::InvalidParameter` with the name `collection`.

- [ ] **Step 2: Write the database tests** in the new `tests/vector_index_db.rs`. Header and helpers:

```rust
//! s32 contract: the vector index is built by rule, and search through it
//! matches the scan. Disposable database only.
const MODEL: &str = "fixture-model";

/// Clustered, as in `tests/retrieval_benchmark.rs`: eight one-hot centers, and
/// each row is its center plus a small offset of its own. The rows nearest a
/// center share lists, and their order by cosine is strict.
fn row(i: usize, dim: usize, model: &str) -> Value {
    let (center, step) = (i % 8, i / 8);
    let mut v = vec![0.0_f32; dim];
    v[center] = 1.0;
    v[8 + step % (dim - 8)] = 0.01 * (step + 1) as f32;
    json!({"_key": format!("e{i:05}"), "chunk_key": format!("c{i:05}"), "parent_key": format!("p{i:05}"),
           "model": model, "dimension": dim, "embedding": v})
}
fn cfg(min_vectors: u64) -> VectorIndexConfig { VectorIndexConfig { min_vectors, probe_percent: 25 } }
```

Each test runs in `with_temp_db(tag, Fixtures::Empty, ..)`, creates `embeddings`, and uses rows of 16 dimensions with a bar of 64. `names` is the names of the vector indexes on `embeddings`.

| Test | Set-up | Must hold |
|---|---|---|
| `the_bar_decides_and_the_name_carries_the_count` | 63 rows, `ensure`. One more row, `ensure`, `status`, `ensure` | `none` with `below_threshold`. Then `built`, `index` `hades_vec_64`, `n_lists` 8. `status` gives `dimension` 16, `trained` 64, `Action::Keep`. Then `kept` |
| `doubling_rebuilds_and_leaves_one_index` | Build at 64 rows. Add rows up to 128, `ensure` | `rebuilt`, `index` `hades_vec_128`, and `names == ["hades_vec_128"]` |
| `mixed_rows_refuse_the_build_and_a_halved_collection_drops_it` | 64 rows plus one whose model is `other-model`, `ensure`. Remove that row, `ensure`. Remove rows down to 32, `ensure` | `failed` with `mixed_rows`, and `names` is empty. Then `built`. Then `dropped` with `below_threshold`, and `names` is empty |
| `force_builds_below_the_bar_and_replaces_an_index_hades_did_not_name` | 32 rows. An index made with `index::create_vector_index` and `name: None`, `n_lists: 2`. `ensure` without force, then with it | `none`. Then `built`, and `names == ["hades_vec_32"]` |

As in `tests/arango_index.rs:77-88`, a server with the vector index switched off is a panic under `ARANGO_TESTS`.

- [ ] **Step 3: Run and watch them fail**

Run: `cargo test -p hades-core --lib -- vector_index db_create_index`
Expected: compile errors, because `ensure`, `status` and `VectorIndexSpec` do not exist.

- [ ] **Step 4: Implement.**
  - `status`: the row count from `crud::count_collection` (not found means `present: false`), and the index list. "The" index is the vector index on `embedding` with one of our names and the largest trained count. Every other vector index on `embedding` goes into `other_vector_indexes` by id. `action` is `plan(..)`.
  - `ensure`, in this order:
    1. A managed database (`embedding_profile::admission::is_managed`) is `skipped`. An absent collection is `skipped`.
    2. Take `status`. An index of ours whose training state is `unusable` is dropped first, and the plan runs as if there were none. With `force`, `Leave` becomes `Build` and `Keep` becomes `Rebuild`, when the collection holds at least one row.
    3. `Leave` is `none`. `Keep` is `kept`, after dropping anything in `other_vector_indexes`. `Drop` drops our index.
    4. `Build` and `Rebuild` first read the stored shape with one query: `RETURN (FOR e IN @@col COLLECT model = e.model, dimension = e.dimension WITH COUNT INTO rows LIMIT 2 RETURN { model, dimension, rows })`. Anything but one group with a string model and a dimension in `1..=8192` is `failed` with `mixed_rows`, and nothing is touched.
    5. Create with `name: index_name(rows)`, `field: VECTOR_FIELD`, that dimension, `n_lists(rows)`, `default_n_probe: n_probe(lists, rows, candidates(10), cfg.probe_percent)`, cosine, `in_background: true`, `request_timeout: Some(BUILD_TIMEOUT)`.
    6. If the call does not give back a new index while other vector indexes exist on the field (the server handed back an old one, or refused), drop those and create once more. The design lists this server behaviour as not verified, so both cases are handled.
    7. On success, read the index list until the new index shows a training state of `ready` or none, for at most what is left of `BUILD_TIMEOUT`. Still not ready is `pending`. `unusable` is `failed` with the server's `errorMessage`, and that index is dropped. Then drop every other vector index on `embedding`. A timed-out create call (`is_request_timeout`) is `pending`. Any other error is `failed` with its text.
  - `handlers::db_create_index`: `collection`, when given, must be one of `vector_sources()`. Otherwise `InvalidParameter` on `collection`, naming the ones held. Then `ensure` or `ensure_all`.
  - CLI `run_create_index` prints with `print_output_with_success`, false when any report is `failed`, and then exits non-zero.
  - Update the two test callers of `create_vector_index` to the spec form with the values they pass today.

- [ ] **Step 5: Run the tests**

Run: `cargo test -p hades-core --lib -- vector_index db_create_index && cargo test -p hades-core --test vector_index_db && cargo test --workspace --no-run && python3 scripts/test_isolated_database.py --help`
Expected: the unit tests pass. `vector_index_db` builds and each of its tests prints the skip line. Every integration target builds. The script still parses.

- [ ] **Step 6: Commit** `Build the vector index by rule, at the bar and at double (s32)`. Push, and read the "Isolated database contracts" job. The four database tests must pass there.

### Task 3: Search through the index, with the scan as the fallback

**Files:**
- Create: `crates/hades-core/src/db/vector_rank.rs`. Delete: `crates/hades-core/src/db/vector.rs`. Modify: `crates/hades-core/src/db/mod.rs`
- Modify: `crates/hades-core/src/dispatch.rs` (`MAX_SCANNED_EMBEDDINGS` `:77`, `DaemonCommand::DbQuery` `:833-853`, the arm at `:1602-1626`, `handlers::db_query` `:5989-6347`, `rank_figures` `:6460-6500`, the tests that build or call `DbQuery` and `db_query`)
- Modify: `crates/hades-cli/src/commands/db.rs:15-50`, `db_search.rs:47`, `crates/hades-cli/src/main.rs:831-860`, `crates/hades-cli/src/commands/mcp_server.rs:874-918` and `:1528-1555`
- Modify: `crates/hades-core/tests/vector_index_db.rs`

**Interfaces:**
- Consumes: `n_probe`, `candidates`, `trained_count`, `VECTOR_FIELD`, `VectorSource`, `ensure`, `IndexInfo`.
- Produces, in `db::vector_rank`:
  - `pub const MAX_SCANNED_EMBEDDINGS: u64 = 100_000;` (moved from `dispatch.rs`, which now reads it from here)
  - `#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)] #[serde(rename_all = "lowercase")] pub enum Ranking { #[default] Auto, Exact }`
  - `#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum RankPath { Index { n_lists: u32, trained: u64 }, Scan { reason: &'static str } }`
  - `pub fn choose_path(ranking: Ranking, indexes: &[IndexInfo], query_dimension: usize) -> RankPath`
  - `pub fn fallback_reason(error: &ArangoError) -> Option<&'static str>`
  - `pub struct RankRequest<'a> { pub query: &'a [f32], pub model: &'a str, pub limit: u32, pub ranking: Ranking }`
  - `pub struct Ranked { pub items: Vec<Value>, pub ranking: &'static str, pub reason: &'static str }`
  - `pub async fn rank<G: Clone + Send + 'static>(pool: &ArangoPool, cfg: &VectorIndexConfig, source: &VectorSource, request: RankRequest<'_>, guard: G) -> Result<Ranked, ArangoError>`
- Produces, elsewhere:
  - `DaemonCommand::DbQuery` gains `#[serde(default)] ranking: Ranking`. `handlers::db_query` gains a last parameter `ranking: Ranking`.
  - The `db.query` response gains `ranking`, `ranking_reason`, and `figures_ranking` when `figures_state` is `ok`. A managed database answers `"exact"` and `"managed_database"`.
  - CLI: `hades db query --exact`. MCP: `db_query` gains `ranking`.

- [ ] **Step 1: Write the failing unit tests** in `vector_rank.rs` `tests`:

```rust
fn vec_index(name: &str, dimension: u64, metric: &str, state: Option<&str>) -> IndexInfo {
    serde_json::from_value(json!({"id": format!("embeddings/{name}"), "name": name, "type": "vector",
        "fields": ["embedding"], "trainingState": state,
        "params": {"metric": metric, "dimension": dimension, "nLists": 45}})).unwrap()
}

#[test]
fn the_path_is_chosen_from_the_index_list() {
    let primary: IndexInfo = serde_json::from_value(json!({"id": "embeddings/0", "type": "primary", "fields": ["_key"]})).unwrap();
    let ready = vec_index("hades_vec_2000", 2048, "cosine", Some("ready"));
    let index = RankPath::Index { n_lists: 45, trained: 2000 };
    let scan = |reason| RankPath::Scan { reason };
    assert_eq!(choose_path(Ranking::Auto, &[primary.clone(), ready.clone()], 2048), index);
    // A server too old to report a training state lists only trained indexes.
    assert_eq!(choose_path(Ranking::Auto, &[vec_index("hades_vec_2000", 2048, "cosine", None)], 2048), index);
    assert_eq!(choose_path(Ranking::Exact, &[ready.clone()], 2048), scan("requested"));
    assert_eq!(choose_path(Ranking::Auto, &[primary], 2048), scan("no_index"));
    for odd in [
        vec![ready.clone(), vec_index("hades_vec_4000", 2048, "cosine", Some("ready"))],
        vec![vec_index("idx_18", 2048, "cosine", Some("ready"))],
        vec![vec_index("hades_vec_2000", 2048, "l2", Some("ready"))],
        vec![vec_index("hades_vec_2000", 1024, "cosine", Some("ready"))],
    ] {
        assert_eq!(choose_path(Ranking::Auto, &odd, 2048), scan("index_mismatch"), "{odd:?}");
    }
    let training = vec_index("hades_vec_2000", 2048, "cosine", Some("training"));
    assert_eq!(choose_path(Ranking::Auto, &[training], 2048), scan("index_not_ready"));
}

#[test]
fn only_a_server_refusal_of_the_index_query_falls_back() {
    let api = |error_num| ArangoError::Api { status: 400, error_num, message: "m".into(), body: json!({}) };
    assert_eq!(fallback_reason(&api(1555)), Some("index_not_ready"));
    assert_eq!(fallback_reason(&api(1554)), Some("index_failed"));
    assert_eq!(fallback_reason(&api(32)), Some("index_failed"));
    // A stored row that failed its check fails the search, as it does on the scan.
    assert_eq!(fallback_reason(&ArangoError::Request("stored embedding has invalid keys or vector".into())), None);
}
```

One more, in `dispatch.rs` tests, `db_query_ranking_defaults_to_auto_and_refuses_unknown_values`: `db.query` with `{"text": "t"}` parses to `ranking: Ranking::Auto`, with `"ranking": "exact"` to `Ranking::Exact`, and with `"ranking": "index"` it is an error.

- [ ] **Step 2: Write the database tests** in `tests/vector_index_db.rs`. `SOURCE` is `VectorSource::text(CollectionProfile::default_profile())`. `unit(axis, dim)` is a one-hot query. `ask(query, limit, ranking)` calls `rank` with `MODEL` and the guard `()`.

```rust
#[tokio::test]
async fn index_and_scan_return_the_same_top_rows() {
    // 304 rows of 16 dimensions, bar 64, `ensure`. Lists 17, probes 6.
    let by_index = ask(&unit(0, 16), 10, Ranking::Auto).await.unwrap();
    let by_scan = ask(&unit(0, 16), 10, Ranking::Exact).await.unwrap();
    assert_eq!((by_index.ranking, by_index.reason), ("index", "index_ready"));
    assert_eq!((by_scan.ranking, by_scan.reason), ("exact", "requested"));
    assert_eq!(by_index.items, by_scan.items);
    assert_eq!(by_index.items[0]["chunk_key"], "c00000");
}
```

Five more. Each builds at a bar of 64, and the query is `unit(0, dim)`.

| Test | Set-up | Must hold |
|---|---|---|
| `a_row_added_after_the_build_is_found` | 304 rows of 16 dimensions. After the build, insert one row equal to the query, chunk key `c99999` | `Auto` answers `index`, and its first item is `c99999` |
| `a_foreign_model_row_among_the_candidates_fails_the_search` | The same, but the inserted row's model is `other-model` | `Auto` is an error. `Exact` is an error |
| `a_short_index_answer_falls_back_to_the_scan` | Build at 64 rows of 16 dimensions. Remove rows down to 40. Ask with a limit of 50 | `exact`, `index_short`, 40 items |
| `a_limit_of_1000_ranks_through_the_index` | 1,100 rows of 2,048 dimensions, the width in use today. Ask both ways with a limit of 1,000 | `Auto` answers `index` with 1,000 items. Its first 100 items equal the scan's. The rows after the query's own cluster tie at zero, so they are not compared |
| `db_query_says_which_ranking_ran` | Through `handle_request`, with the fixed embedder of `common/embedding_mock.rs`: its query vector is `unit(0, 2048)` and its model is `jinaai/jina-embeddings-v4`. 304 rows with that model, plus `documents` and `chunks` rows as in `tests/search_handler_benchmark.rs:44-56`. `config.vector_index.min_vectors = 64`. The request is `{"text": "fixture", "limit": 5, "hybrid": false, "figure_limit": 0}`, sent before the build, after `ensure_all`, and after it with `"ranking": "exact"` | Before: `ranking` `exact`, `ranking_reason` `no_index`. After: `index` and `index_ready`. With `exact`: `exact` and `requested`. The last two `results` are equal and hold 5 rows |

- [ ] **Step 3: Run and watch them fail**

Run: `cargo test -p hades-core --lib -- vector_rank db_query_ranking`
Expected: compile errors, because `db::vector_rank` does not exist.

- [ ] **Step 4: Implement.**
  - `choose_path` looks only at indexes of type `vector` whose `fields` is `[VECTOR_FIELD]`, and checks in the order of the table in design section 5.4. An index with no `params.nLists` is a mismatch.
  - `rank`:
    1. Unless the request is `Exact`, list the indexes of `source.collection`. A collection that is not found counts as an empty list.
    2. On `Index`: `wanted = candidates(limit)` and `probes = n_probe(n_lists, trained, wanted, cfg.probe_percent)`. Fold this query through `query::query_fold` into `TopK::new(query, model, source.foreign_key, limit)`, with the scan's `FoldLimits` and `max_rows: wanted`:
       `FOR emb IN @@embeddings SORT APPROX_NEAR_COSINE(emb.embedding, @query, { nProbe: @n_probe }) DESC LIMIT @candidates RETURN { chunk_key: emb.<key_field>, <foreign_key>: emb.<foreign_key>, model: emb.model, dimension: emb.dimension, embedding: emb.embedding }`
    3. An error with a `fallback_reason` goes to the scan with that reason. Any other error is returned. Fewer items than `min(limit, trained)` goes to the scan with `index_short`. Otherwise the answer is `index`, `index_ready`.
    4. The scan is today's query (`dispatch.rs:6131-6134`) with `max_rows: MAX_SCANNED_EMBEDDINGS`, and answers `exact`.
    5. Two things only CI can show. If it reports error 1554 with the bound `LIMIT`, write the number into the query text, since it is a number HADES computed. If `a_limit_of_1000_ranks_through_the_index` falls back on the server memory limit, raise `server_memory_bytes` for the index query only, and say why in a comment.
  - `handlers::db_query` and `rank_figures` call `rank` in place of their own scans, with `VectorSource::text(profile)` and `VectorSource::figures(profile)`. They keep their two error contexts. The managed path adds the two response fields.
  - CLI help for `--exact`: `Rank by the exact scan of every stored vector, not through the vector index.`
  - MCP. `DbQueryArgs` gains `ranking: Option<String>`. `auto` and `exact` are held. Another value is refused as invalid parameters, naming those two. The argument's description is exactly:

    ```text
    How the stored vectors are ranked. `auto` (the default) goes through the collection's vector index where one is ready, and reads every stored vector where none is. `exact` reads every stored vector: slower, and refused above 100,000 vectors. `ranking` in the response names which ran (`index` or `exact`) and `ranking_reason` says why.
    ```

    The tool description gains one sentence at its end: `Vectors are ranked through a vector index where the database has one, and by exact scan otherwise.`
  - Delete `db/vector.rs` and its `pub mod` line.

- [ ] **Step 5: Run the tests**

Run: `cargo test -p hades-core --lib -- vector_rank db_query && cargo test -p hades-cli --bins mcp_ && cargo test -p hades-core --test vector_index_db && cargo test --workspace --no-run`
Expected: the unit tests pass, with the catalog voice test among them. The database tests print the skip line. Every integration target builds without `db::vector`.

- [ ] **Step 6: Commit** `Search through the vector index, with the scan as the fallback (s32)`. Push, and read the "Isolated database contracts" job. The six new database tests must pass there.

### Task 4: The tree ingest builds the index as its last step (depends on g14-index-build-trigger)

If Todd picks `operator-only`, skip this task. Task 6 then tells the operator to run `hades db create-index` after an ingest.

**Files:**
- Modify: `crates/hades-cli/src/commands/ingest.rs` (`run_unified`, before the envelope at `:325`)
- Modify: `crates/hades-cli/tests/codebase_lifecycle.rs`

**Interfaces:**
- Consumes: `vector_index::ensure_all`, `IndexReport`, `hades db query --exact`.
- Produces: `async fn index_tail(db: &ArangoPool, config: &HadesConfig) -> Value` in `ingest.rs`, and the envelope field `vector_index`, an array with one `IndexReport` per vector collection.

- [ ] **Step 1: Write the failing unit test** in `ingest.rs` `tests`, with a pool whose sockets do not exist:

```rust
#[tokio::test]
async fn a_dead_database_never_fails_the_ingest_tail() {
    let (_dir, pool) = dead_pool();
    let tail = index_tail(&pool, &HadesConfig::with_database("x")).await;
    let reports = tail.as_array().unwrap();
    assert_eq!(reports.len(), hades_core::db::vector_index::vector_sources().len());
    assert!(reports.iter().all(|r| r["outcome"] == "failed" && r["reason"].is_string()), "{tail}");
}
```

- [ ] **Step 2: Write the database test** in `codebase_lifecycle.rs`, with its own helpers `cli_command`, `cli`, `ingest` and `search`:

```rust
#[tokio::test]
async fn tree_ingest_builds_the_index_over_the_bar_and_search_names_it() {
    // Six small Python files, two each naming quartz, sapphire and neither, in a Fixtures::Codebase database.
    let report = |data: &Value| data["vector_index"].as_array().unwrap().iter()
        .find(|r| r["collection"] == "codebase_embeddings").cloned().unwrap();
    // The default bar is 2,000, so nothing is built and the envelope says so.
    let first = ingest(&pool, &embedder, root).await;
    assert_eq!((report(&first)["outcome"].as_str(), report(&first)["reason"].as_str()), (Some("none"), Some("below_threshold")));
    assert_eq!(search(&pool, &embedder, "quartz").await["ranking"], "exact");
    // A config file outside the tree sets the bar to 2: "vector_index:\n  min_vectors: 2\n".
    // The child gets it as HADES_CONFIG, and the same ingest now builds.
    let second = /* cli_command(.., ["ingest", root]).env("HADES_CONFIG", &bar).output(), parsed */;
    assert_eq!(report(&second["data"])["outcome"], "built", "{second}");
    let found = search(&pool, &embedder, "quartz").await;
    assert_eq!((found["ranking"].as_str(), found["ranking_reason"].as_str()), (Some("index"), Some("index_ready")));
    let exact = cli(&pool, &embedder, &["db", "query", "quartz", "--collection", "codebase", "--limit", "10", "--exact"], true).await;
    assert_eq!(exact["ranking"], "exact");
    assert_eq!(found["results"][0]["parent_key"], exact["results"][0]["parent_key"]);
}
```

If ArangoDB refuses to train on a collection this small in CI, add files. Do not change the rules.

- [ ] **Step 3: Run and watch it fail**

Run: `cargo test -p hades-cli --bins a_dead_database_never_fails_the_ingest_tail`
Expected: compile error, because `index_tail` does not exist.

- [ ] **Step 4: Implement.** `index_tail` returns `json!(ensure_all(db, &config.vector_index, false).await)`. `run_unified` calls it after both phases and before it builds `result_data`, whatever the phases returned, and stores it as `result_data["vector_index"]`. It never changes `success` or the exit code. The comment says why: a search that still works must not turn a finished ingest into a failed one (s32).

- [ ] **Step 5: Run the tests**

Run: `cargo test -p hades-cli --bins a_dead_database_never_fails_the_ingest_tail && cargo test -p hades-cli --test codebase_lifecycle --no-run`
Expected: the unit test passes and the lifecycle target builds.

- [ ] **Step 6: Commit** `Build the vector index as the last step of a tree ingest (s32)`. Push, and read the "Isolated database contracts" job. It runs the lifecycle tests too.

### Task 5: `hades db index-verify`, the index against the scan (depends on g14-index-below-bar)

If Todd picks `drop-the-index`, this task grows: a failed check drops the index and stores a mark that `plan` reads, so the next ingest does not build it again. Stop and ask for that design before building it.

**Files:**
- Modify: `crates/hades-core/src/db/vector_rank.rs`
- Modify: `crates/hades-cli/src/commands/db.rs`, `db_read.rs`, `crates/hades-cli/src/main.rs`
- Modify: `crates/hades-core/tests/vector_index_db.rs`

**Interfaces:**
- Consumes: `rank`, `RankRequest`, `choose_path`, `MAX_SCANNED_EMBEDDINGS`, `VectorSource`.
- Produces:
  - `pub fn overlap(by_index: &[Value], by_scan: &[Value]) -> f64`
  - `#[derive(Debug, Clone, Serialize)] pub struct VerifyReport { pub collection: String, pub vectors: u64, pub index: String, pub probes: u32, pub limit: u32, pub identical: u32, pub fallbacks: u32, pub mean_overlap: f64, pub min_overlap: f64, pub index_ms_median: u64, pub scan_ms_median: u64, pub required_overlap: f64, pub pass: bool }`
  - `#[derive(Debug, thiserror::Error)] pub enum VerifyError { NoIndex { collection: String, reason: &'static str }, AboveScanCap { collection: String, vectors: u64 }, Db(#[from] ArangoError) }`
  - `pub async fn verify(pool: &ArangoPool, cfg: &VectorIndexConfig, source: &VectorSource, probes: u32, limit: u32, required_overlap: f64) -> Result<VerifyReport, VerifyError>`
  - CLI: `hades db index-verify [-c <vector collection>] [--probes 20] [--limit 10] [--min-overlap 0.95]`. `-c` defaults to the default profile's vector collection. `--probes` is held to `1..=200`.

- [ ] **Step 1: Write the failing tests.** In `vector_rank.rs` `tests`:

```rust
#[test]
fn overlap_is_the_share_of_the_scans_rows_the_index_returned() {
    let keys = |ks: &[&str]| ks.iter().map(|k| json!({"chunk_key": k})).collect::<Vec<_>>();
    assert_eq!(overlap(&keys(&["a", "b", "c", "d"]), &keys(&["a", "b", "c", "d"])), 1.0);
    assert_eq!(overlap(&keys(&["a", "b", "x", "y"]), &keys(&["a", "b", "c", "d"])), 0.5);
    assert_eq!(overlap(&keys(&[]), &keys(&["a"])), 0.0);
    assert_eq!(overlap(&keys(&[]), &keys(&[])), 1.0);
}
```

In `tests/vector_index_db.rs`:

```rust
#[tokio::test]
async fn verify_compares_both_paths_and_refuses_when_there_is_no_index() {
    // 304 rows of 16 dimensions, bar 64. Before any build:
    assert!(matches!(verify(&pool, &cfg(64), &SOURCE, 8, 10, 0.95).await, Err(VerifyError::NoIndex { reason: "no_index", .. })));
    // After `ensure`:
    let report = verify(&pool, &cfg(64), &SOURCE, 8, 10, 0.95).await.unwrap();
    assert_eq!((report.probes, report.fallbacks, report.vectors), (8, 0, 304));
    assert!(report.pass && report.mean_overlap >= 0.95, "{report:?}");
}
```

- [ ] **Step 2: Run and watch them fail**

Run: `cargo test -p hades-core --lib overlap_is_the_share`
Expected: compile error, because `overlap` does not exist.

- [ ] **Step 3: Implement.**
  - `verify` refuses a collection above `MAX_SCANNED_EMBEDDINGS` with `AboveScanCap`, whose message says there is no scan to compare with. It refuses with `NoIndex` when `choose_path` for the first probe's dimension is a scan, carrying that reason.
  - The probes are stored rows at the offsets `i * (vectors / probes)` in `_key` order: `FOR e IN @@col SORT e._key LIMIT @offset, 1 RETURN { model: e.model, embedding: e.embedding }`. Each probe is ranked with its own row's model, once as `Auto` and once as `Exact`, and each call is timed.
  - A probe whose `Auto` answer came back `exact` counts in `fallbacks`. `identical` counts probes whose two item lists are equal. `pass` is `mean_overlap >= required_overlap && fallbacks == 0`.
  - The CLI prints the report as `db.index-verify` with `print_output_with_success(.., report.pass)` and exits non-zero when it did not pass. It does not change the index.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p hades-core --lib overlap_is_the_share && cargo test -p hades-core --test vector_index_db && cargo run -q -p hades-cli -- db index-verify --help`
Expected: the unit test passes, the database tests print the skip line, and the help lists the three flags.

- [ ] **Step 5: Commit** `Add hades db index-verify: the index against the scan (s32)`. Push, and read the "Isolated database contracts" job.

### Task 6: Documents, changelog and the backend-host check

**Files:**
- Modify: `docs/bounded-retrieval.md`, `docs/daemon-protocol.md` (`:255-305`, `:589-597`, `:1001`), `docs/model-operation-vocabulary.md:99`, `docs/audits/db-command-contracts.md` (`:44`, `:61`), `docs/benchmarks/retrieval.md:33-35`, `deploy/systemd/README.md` (after `:225`), `CHANGELOG.md`
- Create: `docs/evidence/vector-index-s32-2026-12.json` (the controller, in step 6)

- [ ] **Step 1: Documents.**
  - `docs/bounded-retrieval.md`: the opening says search ranks through a vector index where one is ready and by the exact scan otherwise. Add the path table from design section 5.4. The resource table gains "Index candidates: `limit + 16` rows". Replace the row-check sentence at `:99` with the change in design section 5.9.
  - `docs/daemon-protocol.md`: `db.query` gains the `ranking` parameter and the three response fields. Rewrite `db.create_index` with its new parameters and the outcome table from Task 2. Update the `db index-status` row and add `db index-verify`.
  - `docs/model-operation-vocabulary.md:99`: add `ranking?` to the parameters, and to the description the sentence the MCP tool description gained in Task 3.
  - `docs/audits/db-command-contracts.md`: rewrite the `index-status` and `create-index` rows and add `index-verify`. The note about an interpolated collection name is closed, because the count now goes through the collection count call.
  - `deploy/systemd/README.md`: a short part "Vector index" after the `experimental-vector-index` paragraph. It says what builds the index (design 5.1), the three commands, that a build needs `rw` on the database, the two config keys, and what `pending` means.
  - `docs/benchmarks/retrieval.md`: one line after `:35` that s32 made the index the default path, with the evidence file's name.
- [ ] **Step 2: Changelog**, under `[Unreleased]`.
  - Added: vector-index search, the `ranking` parameter and response fields, `hades db index-verify`, `vector_index` in the ingest envelope, the two config keys.
  - Changed: `db.query` goes through a ready index by default, which reverses the rule in `docs/bounded-retrieval.md`. Stored-row checks cover the returned candidates on the index path. `hades db create-index` and `db.create_index` take `collection` and `force`. `hades db index-status` prints a new shape.
  - Removed: `--dimension` and `--metric`, the three old `vector_index` config keys, `db::vector`.
- [ ] **Step 3: Name the stale `CLAUDE.md` lines in the PR body, for the owner to edit.** Do not edit the file.
  - `CLAUDE.md:129` lists `db::vector` among the call surfaces. After s32 the list is `db::query`, `db::crud`, `db::index`, `db::vector_index`, `db::vector_rank`, `db::cache`.
  - No line says how search ranks. A sentence for the "ArangoDB access" part: "Search ranks through a vector index where a collection has one (`db::vector_rank`) and by exact scan otherwise. The tree ingest builds the index once a collection holds `vector_index.min_vectors` rows."
- [ ] **Step 4: Gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins && cargo test --workspace --no-run`
Expected: every command exits 0. Then commit `Document vector-index search (s32)`, push, and wait for a green "Isolated database contracts" job.

- [ ] **Step 5: The backend-host check.** The controller runs it after the CI job is green.

It runs on the backend host, in the clone with this branch built by `cargo build --release`. `H` is that build's `hades`, run with the daemon's own environment, loaded as in the s30 check and never printed, with `HADES_DATABASE` removed from it. A command with no `--db` then fails instead of reaching the daemon's default database. The only model that runs is the backend's own embedder. The check database is `mcp_s32_check`, named like the s28 one so the MCP endpoint serves it. No command names `Conveyance_KG`.

```bash
# 1. A tree outside /tmp, the check database, and its schema.
TREE=$(mktemp -d -p ~/.cache s32-tree.XXXXXX) && cp -r crates services scripts "$TREE/"
$H db create-database mcp_s32_check
$H --db mcp_s32_check schema apply config/schemas/codebase.yaml

# 2. Ingest. The index is built as the ingest's last step.
$H --db mcp_s32_check ingest "$TREE" > ~/.cache/s32-ingest.json
jq '.data.vector_index[] | select(.collection == "codebase_embeddings")' ~/.cache/s32-ingest.json

# 3. What is on the collection now.
$H --db mcp_s32_check db index-status -c codebase_embeddings \
  | jq '.data.indexes[0] | {vectors, index, trained, n_lists, training_state, action}'

# 4. Five query texts, each down both paths.
for q in "streaming top-K heap for exact vector search" \
         "refuse a request the proxy does not allow" \
         "skip a file whose content hash has not changed" \
         "read the embedder window size from the models listing" \
         "access tier for each daemon command"; do
  for flag in "" "--exact"; do
    $H --db mcp_s32_check db query "$q" -c codebase -n 5 --figure-limit 0 $flag \
      | jq -c '{ranking: .data.ranking, reason: .data.ranking_reason, top: [.data.results[] | [.parent_key, .chunk_index, .score]]}'
  done
done

# 5. Stored vectors down both paths, with timings.
$H --db mcp_s32_check db index-verify -c codebase_embeddings --probes 10 \
  | jq '.data | {vectors, probes, identical, fallbacks, mean_overlap, index_ms_median, scan_ms_median, pass}'
```

What passes:

| Part | Pass |
|---|---|
| 2 | `outcome` is `built`, `vectors` is 2,000 or more, and `index` is `hades_vec_` plus that count |
| 3 | `index` is that name, `action` is `keep`, `training_state` is `ready` or null |
| 4 | Ten lines. They alternate `"ranking":"index"` with `index_ready` and `"ranking":"exact"` with `requested`. In each pair the two `top` lists are equal |
| 5 | `pass` is true, `fallbacks` is 0, and the command exits 0 |

What a miss means:

- Part 2 says `failed` with `vector index feature is not enabled`: stop. Switching it on needs an ArangoDB restart with the option in `deploy/systemd/README.md`, and ArangoDB does not let it be switched off again. That is the owner's call.
- Part 2 says `none` with `below_threshold`: the tree gave fewer than 2,000 code vectors. Record the count, run `$H --db mcp_s32_check db create-index -c codebase_embeddings --force`, and go on. The evidence then says the automatic build was not seen at the default bar.
- Part 2 says `pending`: wait, then run part 3 until the index shows.
- A pair in part 4 differs: the index missed a row. Record it. Raise `vector_index.probe_percent` in a copy of the config, run parts 4 and 5 again, and record the percent at which all five pairs match. The default is then a finding for Todd, not a pass.

Then the daemon. Keep the running binary as `/usr/local/bin/hades.pre-s32`, install the new one and restart the daemon. From the controller's MCP client call `db_query` with `db: mcp_s32_check`, `collection: codebase` and the first text. Pass: the response carries `ranking: "index"`, and the same call with `ranking: "exact"` carries `ranking: "exact"` and the same top results. If the daemon does not come up, put `hades.pre-s32` back and restart.

- [ ] **Step 6: Clean up and record.** Drop `mcp_s32_check` as root on ArangoDB, which Todd authorized for step-check databases, with the password piped in and never printed. Remove `$TREE` and `~/.cache/s32-ingest.json`. Confirm `$H db databases` no longer lists it. Write `docs/evidence/vector-index-s32-2026-12.json` with the ArangoDB version, the vector count, the index name and list count, the ten lines of part 4, the report of part 5, the `probe_percent` used, whether the automatic build was seen, and the MCP result. Scrub it. Commit it as `Record the s32 vector-index check on the backend host (s32)`.

## Changed after the final review

Added on 2026-12-24. The plan above is as it was written. The final review changed one rule: with two vector indexes on a field, a search uses the index when every one of them is valid and ready (the design, 11.1). So the list in Task 3 that expects `index_mismatch` for two ready indexes no longer holds for that pair. The code has the unit tests of `choose_path` in `crates/hades-core/src/db/vector_rank.rs` and the database test `two_ready_indexes_give_the_scans_top_rows` in its place.

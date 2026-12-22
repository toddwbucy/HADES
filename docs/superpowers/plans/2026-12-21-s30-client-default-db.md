# s30: A Default Database per MCP Client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The operator can give each MCP client its own default database in the clients file. A call that names no database runs against it, and only that client can read it.

**Architecture:** An optional `default_db` joins each entry in the s11 clients file. `require_bearer` already attaches the client's server-side `Authority`, and that `Authority` now carries the default next to the policy. The dispatcher receives a `DbTarget` (the database the call named, plus the client's default). `PoolCache::entry_for` resolves it and serves the client's default to that client alone. `hades-core` does not change: the database a call runs against is a transport decision, like the pool lookup that makes it today.

**Tech Stack:** Rust 2024, axum 0.8, rmcp 3.x, serde_yaml. No new dependencies.

**Spec:** hub step s30 under g4, approved as q-mxy11cea:

> Per-client default database: an optional default_db on each mcp-clients.yaml entry, falling back to HADES_DATABASE, served to that client when a call names no database and added to that client's readable set only. Check: two clients with different default_db each get their own database when they name none, a client without one gets HADES_DATABASE, and one client cannot read the other's default unless the endpoint serves it to both.

Todd asked for operator-set per-client defaults on 2026-12-21. A user changing their own default while working is a note on s22 and s23, not this step. There is no separate design doc. Approving this plan approves the decisions below.

## Design decisions

1. **Resolution order.** The database a call names, then the client's `default_db`, then the endpoint's `HADES_DATABASE`.
2. **What a client may read.** The endpoint's set (`HADES_DATABASE`, `--mcp-dbs`, and on a provisioned endpoint any name matching a prefix), plus its own `default_db`. A default adds a database for its own client. It removes nothing, so `HADES_DATABASE` stays readable by every client.
3. **A refusal names only what this client can read.** The "served:" list in the not-served message includes the client's own default. Another client's default appears there only when this client can read it too (the endpoint serves it to all, or both clients name it), because one client's default is not another client's business.
4. **Checked at startup:** the name rule, `[A-Za-z0-9_-]`, 1 to 64 characters (the existing `is_valid_db_name`). A bad entry stops startup with a message naming the client. Whether the database exists is not checked, which matches `HADES_DATABASE`. Observed in check 6: `orient` succeeds naming the resolved database with zero counts, the journal names it when the pool opens, and reads return ArangoDB's `database not found (error 1228)`, which does not name it.
5. **No reload.** It is read with the rest of the clients file at startup, as in s11.
6. **The per-tool `db` description** changes from "default: the endpoint's configured database" to "default: the database the operator set for this credential, else the endpoint's configured database".

## Global Constraints

- Authority comes from the transport, never from request bytes. `default_db` is read only from the clients file and reaches a call only through the `Authority` that `require_bearer` writes.
- `hades-core` does not change. `ConnectionPolicy` gains no field.
- An unknown field in a clients entry stays an error (`deny_unknown_fields`). `default_db` is the one new field and is optional.
- Agent-facing text uses catalog voice. `every_agent_facing_text_reads_as_a_catalog_not_directions` must keep passing.
- The scrub rule applies to docs, evidence and the PR body: no box names, LAN addresses or home paths. Example client names are `laptop` and `reader`.
- `CHANGELOG.md` gets its entry under `[Unreleased]` in the same PR.

## Review Focus

1. **A pool built for one client must not open the database to another.** `entry_for` caches pools by name, so the served check must run before the cache lookup on every call, not only on the first. Pinned by `a_cached_pool_does_not_serve_another_clients_default` (Task 2).
2. **A refusal must not leak other clients' defaults.** Pinned by `a_client_default_is_served_to_that_client_only` (Task 2), which asserts what the served list holds and what it lacks.
3. **A client that names its own default explicitly** (`db: alpha_kg`) is served the same as when it names none. Pinned in Task 2.
4. **A default equal to `HADES_DATABASE`** is served once and listed once. Pinned by `a_default_equal_to_the_endpoint_database_is_listed_once` (Task 2).
5. **A `default_db` naming a database that does not exist** starts fine. `orient` and the journal name the resolved database, and reads return ArangoDB's unnamed error 1228 (observed in check 6). This is not unit-testable without ArangoDB. It is stated in the docs (Task 3) and checked live in Task 4, check 6.

---

### Task 1: `default_db` in the clients file

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_clients.rs` (module doc example, `Client`, `FileEntry`, `ClientSet::load`, tests)
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`is_valid_db_name` becomes `pub(crate)`)

**Interfaces:**
- Produces: `Client { name: String, tier: ClientTier, default_db: Option<String> }`. Test-only `ClientSet::with_default_db(self, client: &str, db: &str) -> Self`, which sets one client's default and leaves `from_entries` unchanged.

- [ ] **Step 1: Write the failing tests** in `mcp_clients.rs` `tests`:

```rust
#[test]
fn a_client_may_name_its_default_database() {
    let body = format!(
        "clients:\n  - name: alpha\n    tier: read\n    token_sha256: {}\n    default_db: alpha_kg\n{}",
        "a".repeat(64),
        entry("beta", "read", &"b".repeat(64)),
    );
    let (_dir, path) = write(&body);
    let set = ClientSet::load(&path).unwrap();
    assert_eq!(set.clients()[0].default_db.as_deref(), Some("alpha_kg"));
    assert_eq!(set.clients()[1].default_db, None);
}

#[test]
fn a_default_db_that_is_not_a_database_name_names_its_client() {
    for bad in ["\"\"", "\"has space\"", "\"dots.not.allowed\"", &"x".repeat(65)] {
        let body = format!(
            "clients:\n  - name: alpha\n    tier: read\n    token_sha256: {}\n    default_db: {bad}\n",
            "a".repeat(64)
        );
        let err = load_err(&body);
        assert!(err.contains("'alpha'") && err.contains("default_db"), "{bad}: {err}");
    }
}
```

`entry(...)` is the existing helper. If its output does not end in a newline, add one in the format string.

- [ ] **Step 2: Run them and watch them fail**

Run: `cargo test -p hades-cli --bins mcp_clients::tests::a_ -- --nocapture`
Expected: compile error, because `Client` has no field `default_db`.

- [ ] **Step 3: Implement.** Add `default_db: Option<String>` to `FileEntry` with `#[serde(default)]`, and add it to `Client`. In `load`, check it with `super::mcp_server::is_valid_db_name` after the name checks. The error is: `MCP client '{name}' in {path}: default_db '{db}' is not a database name: expected [A-Za-z0-9_-], 1 to 64 characters`. Add the commented `default_db` line to the module doc example. Add `with_default_db` under `#[cfg(test)]`.

- [ ] **Step 4: Run the module's tests**

Run: `cargo test -p hades-cli --bins mcp_clients`
Expected: all pass, the 13 from s11 plus the 2 new ones.

- [ ] **Step 5: Commit** `Let each MCP client name a default database (s30)`.

### Task 2: The default reaches the pool lookup, for its own client only

**Files:**
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`Authority`, `ClientPolicies`, `require_bearer`, `Dispatcher`, `ArangoDispatcher`, `PoolCache::entry_for`, `HadesMcpServer::call`, `CannedDispatcher`, `db_field_doc!`, tests)
- Modify: `crates/hades-cli/src/commands/mcp_protocol_tests.rs` (`FakeDispatcher`, `Call`, the two existing `.0` reads at the `orient` and `NestedLearning` tests, `two_client_router`, new test)

**Interfaces:**
- Consumes: `Client.default_db` (Task 1).
- Produces:
  - `#[derive(Debug, Clone, PartialEq, Eq, Default)] pub(crate) struct DbTarget { pub named: Option<String>, pub client_default: Option<String> }`
  - `Authority { pub policy: ConnectionPolicy, pub default_db: Option<String> }`
  - `ClientPolicies::authorize(&self, presented: &str) -> Option<Authority>`, with `ClientPolicies` storing `HashMap<String, Authority>`.
  - `Dispatcher::dispatch(&self, target: DbTarget, policy: ConnectionPolicy, payload: Vec<u8>)`
  - `PoolCache::entry_for(&self, target: &DbTarget) -> Result<DbEntry, String>`
  - In the protocol tests, `type Call = (DbTarget, ConnectionPolicy, Value)`.

- [ ] **Step 1: Write the failing pool tests** in the `mcp_server.rs` tests module, beside `db_allowlist_*`. `test_config()` names `bident_burn`. A pool opens lazily, so no ArangoDB is needed. `fn t(named: Option<&str>, own: Option<&str>) -> DbTarget` is a local helper, and `fn served(err: &str) -> &str` returns the text between `(served: ` and the next `)`.

```rust
#[tokio::test]
async fn a_client_default_is_used_when_a_call_names_no_database() {
    let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
    let (config, _) = cache.entry_for(&t(None, Some("alpha_kg"))).await.unwrap();
    assert_eq!(config.database.name.as_deref(), Some("alpha_kg"));
    let (config, _) = cache.entry_for(&t(Some("alpha_kg"), Some("alpha_kg"))).await.unwrap();
    assert_eq!(config.database.name.as_deref(), Some("alpha_kg"));
}

#[tokio::test]
async fn a_client_without_a_default_gets_the_endpoint_database() {
    let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
    let (config, _) = cache.entry_for(&t(None, None)).await.unwrap();
    assert_eq!(config.database.name.as_deref(), Some("bident_burn"));
}

#[tokio::test]
async fn a_client_default_is_served_to_that_client_only() {
    let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
    let err = cache.entry_for(&t(Some("alpha_kg"), Some("beta_kg"))).await.unwrap_err();
    assert!(err.contains("not served"), "{err}");
    assert_eq!(served(&err), "beta_kg, bident_burn", "{err}");
    // The endpoint's own database stays readable by a client with a default.
    assert!(cache.entry_for(&t(Some("bident_burn"), Some("beta_kg"))).await.is_ok());
}

#[tokio::test]
async fn a_cached_pool_does_not_serve_another_clients_default() {
    let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
    cache.entry_for(&t(None, Some("alpha_kg"))).await.unwrap();
    assert!(cache.entry_for(&t(Some("alpha_kg"), None)).await.is_err());
    assert!(cache.entry_for(&t(Some("alpha_kg"), Some("beta_kg"))).await.is_err());
}

#[tokio::test]
async fn a_default_equal_to_the_endpoint_database_is_listed_once() {
    let cache = PoolCache::new(test_config(), &[], Vec::new()).unwrap();
    let err = cache.entry_for(&t(Some("other"), Some("bident_burn"))).await.unwrap_err();
    assert_eq!(served(&err), "bident_burn", "{err}");
}
```

Update the two existing `db_allowlist_*` tests to call `entry_for(&t(...))` with `own = None`. Their assertions do not change.

- [ ] **Step 2: Write the failing protocol test** in `mcp_protocol_tests.rs`. Give `two_client_router`'s set `.with_default_db("alpha", "alpha_kg").with_default_db("beta", "beta_kg")`. The single-client `router(..)` keeps a client without a default:

```rust
#[tokio::test]
async fn each_credential_carries_its_own_default_database() {
    let fake = ok_fake();
    let router = two_client_router(fake.clone());
    call_tool_as(&router, "Bearer alpha-token", 92, "orient", json!({})).await;
    call_tool_as(&router, "Bearer beta-token", 93, "orient", json!({})).await;
    call_tool_as(&router, "Bearer alpha-token", 94, "orient", json!({"db": "other_kg"})).await;
    let calls = fake.calls();
    assert_eq!(calls[0].0, DbTarget { named: None, client_default: Some("alpha_kg".into()) });
    assert_eq!(calls[1].0, DbTarget { named: None, client_default: Some("beta_kg".into()) });
    assert_eq!(calls[2].0, DbTarget { named: Some("other_kg".into()), client_default: Some("alpha_kg".into()) });
}

#[tokio::test]
async fn a_credential_without_a_default_names_none() {
    let fake = ok_fake();
    let router = router(fake.clone());
    call_tool(&router, 95, "orient", json!({})).await;
    assert_eq!(fake.calls()[0].0, DbTarget::default());
}
```

The existing `each_credential_dispatches_under_its_own_policy` keeps its assertions on `.1`.

- [ ] **Step 3: Run them and watch them fail**

Run: `cargo test -p hades-cli --bins mcp_ 2>&1 | tail -20`
Expected: compile errors, because there is no `DbTarget` and `entry_for` and `with_default_db` have different signatures.

- [ ] **Step 4: Implement** the Interfaces above.
  - `ClientPolicies::new` builds one `Authority { policy: policy_for(..)?, default_db: client.default_db.clone() }` per client. `single()` sets `default_db: None`.
  - `require_bearer` inserts the `Authority` that `authorize` returns.
  - `call` builds `DbTarget { named: db, client_default: authority.default_db }`.
  - `entry_for` resolves the name as in design decision 1. It serves the name if `allowed` contains it, or it equals `client_default`, or it matches a provisioning prefix. This check runs before the pool cache read.
  - The served list is `allowed` plus `client_default`, deduplicated and sorted.
  - Change `db_field_doc!` to design decision 6's wording.
  - Update `FakeDispatcher`, `CannedDispatcher` and the two `.0` reads (`calls[0].0.named`).
  - Comments say why (s30), matching the file's style.

- [ ] **Step 5: Run the MCP tests, then the crate**

Run: `cargo test -p hades-cli --bins mcp_ && cargo test -p hades-cli --lib --bins`
Expected: all pass, including `every_agent_facing_text_reads_as_a_catalog_not_directions` with the new `db` wording.

- [ ] **Step 6: Commit** `Serve a client's default database to that client only (s30)`.

### Task 3: Docs and changelog

**Files:**
- Modify: `docs/mcp-deployment.md` (section "Clients and credentials")
- Modify: `CHANGELOG.md` (`[Unreleased]`, Added)

- [ ] **Step 1: Docs.**
  - Add `default_db: research_kg` to the `laptop` entry of the example.
  - Add bullets with the resolution order, what a client may read (design decision 2), and that a refusal lists only that client's databases.
  - Add a bullet saying existence is not checked at startup, and what a misspelled name looks like: `orient` and the journal name the resolved database, and reads return the unnamed error 1228.
  - Add a bullet saying the `hades` ArangoDB user needs a grant on the database, as for `--mcp-dbs`.
- [ ] **Step 2: Changelog.** Add one entry under Added naming `default_db`, the resolution order, and that a default is readable only by the clients that name it, unless the endpoint serves it to all.
- [ ] **Step 3: Gates**

Run: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --lib --bins && cargo test --workspace --no-run`
Expected: every command exits 0. The last one builds every integration target, which is where the s11 review found a stale call.

- [ ] **Step 4: Commit** `Document per-client default databases (s30)`.

### Task 4: Deploy on the backend host and run the check

Run on the backend host over ssh, with the build pushed to the VM clone as in s11. Tokens are read through `sudo` into a variable and never printed. Root on ArangoDB is used only for the probe database, which Todd authorized for step-check databases.

- [ ] **Step 1: Run the database suites.** `--mcp-authored` and `--cli-lifecycle` through `scripts/test_isolated_database.py` (after `cargo fetch --locked`). Expected: both pass. They exercise the clients file through the fixture daemons.
- [ ] **Step 2: Build and install.** Release build on the VM. Keep the running binary as `/usr/local/bin/hades.pre-s30` and `/etc/hades/mcp-clients.yaml.pre-s30`, then install.
- [ ] **Step 3: Probe database and client.**
  - As root, create `zz_s30_probe` with one collection `s30_marker`, and grant `hades` `ro`.
  - Add a temporary client `s30-check`, tier `read`, `default_db: zz_s30_probe`, with a fresh token.
  - The existing client keeps no default, so it gets `HADES_DATABASE=Conveyance_KG`.
  - Restart the daemon. Expected: the journal shows "MCP clients loaded" with both names.
- [ ] **Step 4: Checks against the endpoint** (its address or an ssh tunnel to it, with the endpoint's CA file). `orient` reports the database it ran against as `data.database`:
  1. Existing client, `orient` with no `db`: `Conveyance_KG`.
  2. `s30-check`, `orient` with no `db`: `zz_s30_probe`.
  3. Existing client, `db: zz_s30_probe`: refused "not served", and the served list lacks `zz_s30_probe`.
  4. `s30-check`, `db: Conveyance_KG`: served, because the endpoint's default is served to both.
  5. The journal has `mcp tool call` lines for both callers.
  6. With `s30-check`'s `default_db` set to `zz_s30_missing`: the daemon starts, `orient` reports `zz_s30_missing` with zero counts, the journal names it, and a read (`db_collections`) returns the unnamed error 1228.
- [ ] **Step 5: Clean up.** Remove `s30-check` from the clients file, drop `zz_s30_probe` as root, restart, and confirm check 1 still passes and the retired token gets 401. Close any tunnel. Confirm that the viewer on the backend host still opens a reading session.
- [ ] **Step 6: Evidence.** Write `docs/evidence/mcp-client-default-db-s30-2026-12.json` with the checks and their results, scrubbed (client names `laptop` and `s30-check`, no addresses or paths). Commit it as `Record the s30 default-database check on the backend host (s30)`.

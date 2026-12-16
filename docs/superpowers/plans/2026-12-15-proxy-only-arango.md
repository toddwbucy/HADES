# Proxy-only ArangoDB access Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** rwproxy passes exactly the extra routes HADES needs and never forwards a cut body, and HADES can be pinned to the two proxy sockets so a proxy that is down fails closed with a named error.

**Architecture:** Two repositories. Part A changes arango-unix-proxy: a parsed-route table for the new rwproxy routes, a body-read failure that answers 413, the request length kept upstream, `_system` and user/admin refusals, refusal headers, and socket mode/group settings. Part B changes HADES: `database.sockets.fallback`, socket resolution with no fallback, two typed errors mapped to `DATABASE_UNAVAILABLE` and `PROXY_REFUSED` across the daemon, CLI and ingest jobs, and the deployment docs. Part C is the by-hand VM 180 runbook and live check, after s12.

**Tech Stack:** Go (the version `go.mod` asks for, 1.23.4 toolchain, user-level from the official go.dev tarball in `~/.local/go`), Rust 1.98.1, hyper-util, thiserror, anyhow.

**Spec:** `docs/specs/proxy-only-arango.md`, approved as q-mxo7vifj with every recommendation: (1) graph delete allowed, (2) rwproxy refuses `_system` writes except database creation, with the keyword scan on `_system` cursor POSTs, (3) `fallback` defaults to `true`, (4) both proxies refuse every method on `/_api/user` and `/_admin`.

## Global Constraints

- New rwproxy routes are matched by method and exact segments after an optional `/_db/{db}`, never by prefix. Query strings are not matched. roproxy gains no routes.
- Refused before any route is tried: `r.URL.RawPath` set, `//`, a `.` or `..` segment, a trailing `/`, a database name outside letters, digits, `_` and `-`.
- New routes, exactly: `POST /_api/gharial` (no further segment). `DELETE /_api/gharial/{graph}` (exactly one segment). `POST /_api/transaction/begin`. `PUT` and `DELETE` on `/_api/transaction/{id}` with `{id}` all digits. `POST /_api/database` only on `_system` or with no prefix, with a body of at most 64 KiB that is one JSON object whose only top-level key is `name` with a string value and no key repeated case-insensitively.
- Stays refused on rwproxy: `POST /_api/transaction`, every other graph route, every other method or sub-path on `/_api/database`, `PUT /_api/cursor/{id}`, `/_api/aqlfunction`, `/_api/tasks`, `/_api/replication`, Foxx, and every write on `_system` except database creation.
- `_system` cursor POSTs on rwproxy get the `ForbiddenAQLKeywords` scan and the duplicate `query` check, with a 1 MiB caching peek. Over 1 MiB gets 413 and nothing upstream. Cursor POSTs on other databases are not read.
- Both proxies refuse every method on `/_api/user` and `/_admin`, GET included.
- Any failed body read answers 413 and forwards nothing. An unread body goes upstream with `upstreamReq.ContentLength = r.ContentLength`.
- Every refusal: status 403, header `X-Arango-Proxy: refused`, body text unchanged. Upstream unreachable: 502 with `X-Arango-Proxy: upstream-unavailable`.
- `LISTEN_SOCKET_MODE` (octal; default roproxy `0660`, rwproxy `0600`) and `LISTEN_SOCKET_GROUP` (group name; a failed chgrp exits naming the group).
- HADES: YAML `database.sockets.fallback`, default `true`. Env `ARANGO_SOCKET_FALLBACK` accepting `true`, `false`, `1`, `0`, `yes`, `no`, anything else a config error. Env beats YAML. No CLI flag.
- With fallback off: reader uses exactly `readonly`, writer exactly `readwrite`, no borrowing, no direct socket, no TCP client, no existence check at build time.
- Startup error messages are the four rows of spec 2.2, verbatim. Runtime messages are the five rows of spec 2.4, verbatim, with "read-only" and `arango-roproxy` for the reader and the "Fallback is off" sentence only when it is off.
- Codes come from the error's source chain, checked before existing arms. No retry on another endpoint, ever.
- Tests never touch a live ArangoDB. The live check uses a scratch database starting `s12b_check` (CLAUDE.md rule 3).
- Proxy lands first. HADES's PR may be reviewed in parallel, but VM 180 runs only a proxy release the owner has merged and tagged. The owner merges and tags.
- HADES conventions from CLAUDE.md: `tracing`, `thiserror` in hades-core, comments explain why, CHANGELOG under `[Unreleased]` in the same commit.

## Review Focus

1. A HADES batch write whose cursor body is 200 KiB through rwproxy: must arrive whole with its `Content-Length`. Pinned in Task A1 (`TestServeHTTP_LargeCursorBodyArrivesWhole`).
2. A daemon started while rwproxy is down, then rwproxy started: the next write succeeds without a daemon restart. Pinned in Task B2 (`pool_recovers_when_socket_appears`).
3. A `403` from ArangoDB itself (missing grant) must not be reported as `PROXY_REFUSED`. Pinned in Task B2 (`arango_403_without_header_stays_api_error`).
4. `ARANGO_SOCKET_FALLBACK=flase` (typo) must stop the command, not quietly leave the fallback on. Pinned in Task B1 (`bad_fallback_value_is_config_error`).
5. A `_system` read query run through the writer (all AQL goes to the writer when sockets differ) must still pass. Pinned in Task A3 (`_system` read cursor rows).

---

## Part A: arango-unix-proxy

Work in a worktree of `/home/todd/git/arango-unix-proxy` on branch `feat/hades-proxy-routes` from `main` (4e7f47a), at `/home/todd/Projects/hades-worktrees/arango-unix-proxy-routes`. Go commands run with `PATH=$HOME/.local/go/bin:$PATH`.

### Task A1: Toolchain and the failing body tests

**Files:**
- Test: `proxy_common_test.go`

**Interfaces:**
- Produces: a test helper `newTestUpstream(t) (socketPath string, received <-chan capturedRequest)` that serves on a Unix socket in `t.TempDir()` and records method, path, headers, `ContentLength`, `TransferEncoding` and body. Later tasks reuse it.

- [ ] **Step 1:** Download the Go tarball named by `go.mod`'s `toolchain` line (`go1.23.4.linux-amd64.tar.gz`) from go.dev, check its SHA-256 against the value published on go.dev/dl, unpack to `~/.local/go`. Run `go version` and `go test ./...` on main: record the output.
- [ ] **Step 2: Write the failing tests:**
  - `TestServeHTTP_LargeCursorBodyArrivesWhole`: rwproxy, `POST /_db/x/_api/cursor` with a 200 KiB valid JSON body and `Content-Length` → upstream receives the same bytes, `ContentLength` equal to the size, no chunked encoding.
  - `TestServeHTTP_UnreadBodyKeepsLength`: `POST /_api/document/c` with `Content-Length` → upstream `ContentLength` equals it. The same request sent chunked (`ContentLength` -1) → forwarded chunked.
  - `TestServeHTTP_FailedBodyReadIs413`: an allow function that peeks past the limit and then returns nil → client gets 413, upstream records nothing.
- [ ] **Step 3:** `go test ./... -run 'TestServeHTTP_'`. Expected: FAIL on all three. Save the output: it goes in the PR description as the before-fix run.
- [ ] **Step 4:** Commit `test: show cut cursor bodies and lost lengths before the fix`.

### Task A2: Never forward a cut body, keep the length

**Files:**
- Modify: `proxy_common.go` (`ServeHTTP`), `rw_proxy.go` (`AllowReadWrite`)

**Interfaces:**
- Consumes: A1's tests.

- [ ] **Step 1:** In `ServeHTTP`, record any body read error in a `bodyReadFailed` flag. After the allow function, if it is set, answer 413 and return before building the upstream request. When the body was not read, set `upstreamReq.ContentLength = r.ContentLength`.
- [ ] **Step 2:** In `AllowReadWrite`, decide cursor POSTs on non-`_system` databases by method and path before calling `AllowReadOnly`, so their bodies are never read. (`_system` handling comes in A3.)
- [ ] **Step 3:** `go test ./...`. Expected: A1's tests PASS, every existing test PASS.
- [ ] **Step 4:** Commit `fix: answer 413 instead of forwarding a cut body, and keep Content-Length upstream`.

### Task A3: The route table, `_system`, users and admin

**Files:**
- Create: `routes.go`, `routes_test.go`
- Modify: `rw_proxy.go`, `ro_proxy.go`, `rw_proxy_test.go`, `ro_proxy_test.go`

**Interfaces:**
- Produces in `routes.go`:
  - `type parsedPath struct { DB string; HasDB bool; Segments []string }`
  - `func parseAPIPath(r *http.Request) (parsedPath, error)`: the hygiene refusals from Global Constraints.
  - `func (p parsedPath) IsSystem() bool`: true when `DB == "_system"` or `!HasDB`.
  - `type route struct { Method string; Match func([]string) bool; Body func([]byte) error }` and `var rwRoutes []route` holding the six new routes.
  - `func checkCreateDatabaseBody(body []byte) error`: the database body rules.
  - `func refuseUserAndAdmin(p parsedPath) error`: refuses any method when the first segment after `/_api/` is `user`, or the path is under `/_admin`. Called first by both `AllowReadOnly` and `AllowReadWrite`.
- `AllowReadWrite` order: user/admin refusal, then parse, then `rwRoutes`, then if `IsSystem()`: GET/HEAD pass through `AllowReadOnly`, a cursor POST gets the 1 MiB scan, everything else is refused. Otherwise today's behaviour (with A2's cursor change).
- The keyword scan and duplicate-`query` check are lifted from `AllowReadOnly` into `func scanReadOnlyCursor(body []byte) error`, used by both, so there is one scanner.

- [ ] **Step 1: Write the failing tests:** one table-driven test per row of spec 4.1, with every allowed and refused case listed there, including graph delete (approved), `_system` writes and the 1 MiB bound (approved), user/admin GETs on both proxies (approved), and path hygiene. Assert every new route is refused on roproxy. Add a comment to `TestAllowReadWrite_AdminEndpoints` saying its empty-body `POST /_api/database` stays refused because the body check refuses it.
- [ ] **Step 2:** `go test ./...`. Expected: FAIL on the new rows.
- [ ] **Step 3:** Implement the Interfaces.
- [ ] **Step 4:** `go test ./...` and `go vet ./...`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: exact routes for graphs, stream transactions and database creation; refuse _system writes, users and admin`.

### Task A4: Refusal headers, socket settings, units and README

**Files:**
- Modify: `proxy_common.go`, `rw_proxy.go`, `ro_proxy.go`, `cmd/roproxy/main.go`, `cmd/rwproxy/main.go` (doc comments), `examples/systemd/*.service`, `examples/systemd/README.md`, `README.md`, `proxy_common_test.go`

**Interfaces:**
- Produces: `func ApplySocketSettings(path string, defaultMode os.FileMode) error` reading `LISTEN_SOCKET_MODE` and `LISTEN_SOCKET_GROUP`, replacing the `EnsureSocketMode` calls. `RunReadOnlyProxy` and `RunReadWriteProxy` return its error.

- [ ] **Step 1: Write the failing tests:** `TestServeHTTP_RefusalHeader` (403 with `X-Arango-Proxy: refused`, body unchanged), `TestServeHTTP_UpstreamUnavailableHeader` (no upstream listening → 502 with `upstream-unavailable`), `TestApplySocketSettings` (mode `0660` and the test process's own group, checked with `os.Stat`; a bad mode string and an unknown group each return an error naming the value).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. Set the roproxy default mode to `0660`.
- [ ] **Step 4:** Units: `RuntimeDirectory=arango-roproxy` / `arango-rwproxy` with `RuntimeDirectoryMode=0755`, `UMask=0077`, `Wants=` instead of `Requires=`, the two new environment lines. README and examples README: clients join the group in `LISTEN_SOCKET_GROUP`, a group member needs `0660`, no client joins the server socket's group or the proxies' own group, and the corrected read-only socket mode wording.
- [ ] **Step 5:** `go test ./...`, `go vet ./...`. Expected: PASS.
- [ ] **Step 6:** Commit `feat: say who refused, make socket mode and group settings, fix the example units`.

After A4: push the branch and open a draft PR in arango-unix-proxy with the A1 before-fix run and a final `go test ./...` run in the description. The owner merges and tags it.

## Part B: HADES

Work in `/home/todd/Projects/hades-worktrees/proxy-only-arango`, branch `docs/proxy-only-arango-design` (PR 266).

### Task B1: The `fallback` setting and its startup checks

**Files:**
- Modify: `crates/hades-core/src/config/types.rs`, `crates/hades-core/src/config/mod.rs` (tests), `crates/hades-core/src/db/error.rs`, `crates/hades-core/src/db/transport.rs` (`from_config` only)

**Interfaces:**
- Produces: `SocketConfig.fallback: bool` with a serde default function returning `true`. `ArangoError::Config(String)`, `kind()` → `ArangoErrorKind::Client`. `fn check_pinned_sockets(config: &HadesConfig) -> Result<(), ArangoError>` called first in `ArangoClient::from_config` when fallback is off.

- [ ] **Step 1: Write the failing tests** in `config/mod.rs`, using its existing env-lock pattern: `fallback_defaults_to_true`, `yaml_fallback_false_parses`, `env_overrides_yaml_both_ways`, `bad_fallback_value_is_config_error` (`maybe` → message listing the six accepted values). In `transport.rs` tests: one test per row of spec 2.2 asserting `ArangoError::Config` with the exact message.
- [ ] **Step 2:** `cargo test -p hades-core --lib config::`, then `cargo test -p hades-core --lib db::transport`. Expected: FAIL.
- [ ] **Step 3:** Implement. Parse the env value the way `HADES_USE_GPU` is parsed at `types.rs:91`.
- [ ] **Step 4:** Same two commands, then `cargo clippy --workspace --all-targets -- -D warnings`. Expected: PASS. `test_client_from_config_defaults` still passes.
- [ ] **Step 5:** Commit `feat(db): database.sockets.fallback, checked at client build (s12b)`.

### Task B2: Resolution without fallback, and the two typed errors

**Files:**
- Modify: `crates/hades-core/src/db/transport.rs`, `crates/hades-core/src/db/error.rs`, `crates/hades-core/src/config/types.rs` (`effective_socket`)

**Interfaces:**
- Consumes: B1's `fallback` and `ArangoError::Config`.
- Produces:
  - `fn resolve_socket_with(config: &HadesConfig, read_only: bool, direct: &Path) -> Option<PathBuf>`. `resolve_socket` calls it with `DIRECT_SOCKET`. With fallback off it returns the configured path without checking existence and never returns `direct`.
  - `effective_socket` does not borrow the other route's socket when fallback is off.
  - `ArangoError::EndpointUnavailable { route: Route, socket: PathBuf, cause: UnavailableCause, fallback_off: bool }` with `kind()` `Unavailable`, and `ArangoError::ProxyRefused { route: Route, socket: PathBuf, method: String, path: String, text: String }` with `kind()` `Forbidden`. `pub enum Route { Reader, Writer }`. `pub enum UnavailableCause { Missing, Refused, PermissionDenied, Upstream(String) }`. `Display` produces the spec 2.4 messages.
  - `request_raw` maps a connect error (walking the hyper error's `source()` chain to `std::io::Error`: `NotFound` → `Missing`, `ConnectionRefused` → `Refused`, `PermissionDenied` → `PermissionDenied`), a 502/503/504 with `X-Arango-Proxy: upstream-unavailable` → `Upstream(text)`, and a 403 with `X-Arango-Proxy: refused` → `ProxyRefused`. Everything else is unchanged.
  - With fallback off, `from_config` builds no TCP client and logs one `info` with `route`, `socket` and `fallback=false`.

- [ ] **Step 1: Write the failing tests** in `transport.rs`, with temp-dir Unix sockets like the existing `bounded_mock`, numbered as spec 4.2 items 3 to 8: `pinned_socket_never_uses_direct` (a live listener at the `direct` path accepts nothing), `missing_socket_is_endpoint_unavailable_and_no_tcp` (a TCP listener at `ARANGO_HOST`/`ARANGO_PORT` accepts nothing), `stale_socket_is_connection_refused`, `unwritable_socket_is_permission_denied` (skipped as root), `proxy_403_with_header_is_proxy_refused`, `arango_403_without_header_stays_api_error`, `upstream_unavailable_502_is_endpoint_unavailable`, `pool_recovers_when_socket_appears`, `fallback_on_behaviour_unchanged`.
- [ ] **Step 2:** `cargo test -p hades-core --lib db::transport`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `cargo test -p hades-core --lib`, clippy. Expected: PASS.
- [ ] **Step 5:** Commit `feat(db): pin to the proxy sockets with no fallback, and name proxy failures (s12b)`.

### Task B3: Codes through the daemon, the CLI and ingest jobs

**Files:**
- Modify: `crates/hades-core/src/service.rs` (`handler_error_code`), `crates/hades-core/src/dispatch.rs` (`db_create_database` around `:1652`), `crates/hades-cli/src/main.rs` (top-level error handler), `crates/hades-cli/src/commands/output.rs` (`error_envelope` gains an `error_code` argument or a sibling), `crates/hades-core/src/ingest_jobs/records.rs` (`error_code` on the outcome)

**Interfaces:**
- Consumes: B2's variants.
- Produces: `fn arango_code_in_chain(e: &(dyn std::error::Error + 'static)) -> Option<&'static str>` in `service.rs`, returning `DATABASE_UNAVAILABLE` or `PROXY_REFUSED`, used by `handler_error_code` before its existing arms and by the CLI over `anyhow::Error::chain()`. The CLI prints `error_code: <CODE>` as the first stderr line of the error and, with `-f json` or `jsonl`, the error envelope on stdout with `error_code`. The ingest outcome reads that line from the stderr tail it already keeps and stores it as `error_code`.

- [ ] **Step 1: Write the failing tests**, per spec 4.2 item 9: `insert_maps_unavailable_and_refused`, `create_database_maps_unavailable_not_service_error`, `graph_create_maps_unavailable_and_refused` (each against a missing socket and a refusing mock proxy, through `handle_request` or the handler), `cli_prints_error_code_line_and_json_envelope` (run the built binary against a missing pinned socket, as other CLI tests run it), `ingest_outcome_stores_error_code_from_stderr_tail`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. `db_create_database` returns `HandlerError::Query` with the `ArangoError` as source for both its connect and its request error.
- [ ] **Step 4:** `cargo test --workspace --lib --bins`, clippy, fmt. Expected: PASS.
- [ ] **Step 5:** Commit `feat: DATABASE_UNAVAILABLE and PROXY_REFUSED across daemon, CLI and ingest jobs (s12b)`.

### Task B4: Route health in status, units, config and docs

**Files:**
- Modify: `crates/hades-core/src/db/pool.rs` (health result gains a `route` object), the `status` and `db.health` handlers that serialize it, `crates/hades-cli/src/commands/daemon.rs` (one health check per route at startup, `warn` on failure, still starts), `services/systemd/hades-daemon.service`, `services/systemd/hades-extractor.service`, `services/systemd/hades-trainer.service`, `config/hades.yaml`, `deploy/systemd/daemon.env.example`, `deploy/systemd/README.md` (new section "Proxy-only ArangoDB"), `docs/daemon-protocol.md`, `docs/installation.md`, `CHANGELOG.md`, `CLAUDE.md` ("ArangoDB access")

**Interfaces:**
- Produces: `route: { fallback: bool, reader: { socket, healthy }, writer: { socket, healthy } }` in the health JSON.

- [ ] **Step 1: Write the failing test:** `health_reports_route_and_fallback` in `pool.rs` (two temp sockets, one listening).
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement the health object and the startup check.
- [ ] **Step 4:** Units: the daemon's `SupplementaryGroups=weaver-admin arango-ro arango-rw`. The extractor and trainer drop `arangodb` and gain nothing. Check the s8 extractor unit on PR 264 too: it already dropped `arangodb`, so whichever PR merges second keeps that. Config: commented proxy-only block in `config/hades.yaml` and `daemon.env.example`, and the old "metis proxy" comment replaced with a pointer to the spec. Runbook section: spec 3.1 to 3.5 as steps, including `systemctl restart user@<uid>` for a user unit. Docs: both codes in the daemon-protocol error table, the setting in installation.md, the no-fallback case in CLAUDE.md's discovery order.
- [ ] **Step 5:** `cargo test --workspace --lib --bins`, clippy, fmt. Expected: PASS.
- [ ] **Step 6:** Commit `docs: proxy-only ArangoDB runbook, units and settings (s12b)`.

## Part C: VM 180, after s12 is done and the proxy release is tagged

### Task C1: Deploy by hand and run the live check

**Files:**
- Create: `docs/evidence/proxy-only-arango-vm180.json`

- [ ] **Step 1:** Follow the runbook from B4 on VM 180: groups, build both proxies from the owner's tag with `CGO_ENABLED=0 go build -trimpath`, install root-owned `0755` in `/usr/local/bin`, units, start. Install the HADES build from Part B and set the 3.4 configuration with `ARANGO_SOCKET_FALLBACK=false`. Record every command.
- [ ] **Step 2:** Confirm the installed 3.12 build accepts `--javascript.transactions false` and that s12's configuration sets it (spec 1.2's second layer). If s12 did not, record it as a finding for the owner rather than changing the ArangoDB install.
- [ ] **Step 3:** Run spec 4.3 steps 1 to 15 in order, against `s12b_check_<date>`. Record each command, its output and pass or fail in the evidence file. Step 5 includes `hades db graph drop` (approved). Step 10 and the `GET /_api/user` part of step 11 apply (both approved).
- [ ] **Step 4:** Leave the scratch database in place and tell the owner the `arangosh` command to drop it as root. HADES and the proxy cannot drop it (#118).
- [ ] **Step 5:** Commit the evidence file `docs: VM 180 proxy-only live check (s12b)`.

### Not in this plan

- Routing read AQL through roproxy, the WeaverTools adapter's Unix-socket client, and moving rwproxy's prefix entries to the route table (the spec's follow-ups).
- Changing the `fallback` default to `false` (open question 3 was answered "true for now").

# Design: proxy-only ArangoDB access (plan step s12b)

Status: design for the operator's approval. Nothing here is built yet.
Implementation starts after approval, in two repositories: arango-unix-proxy
and HADES.

Decisions marked **Planner's call** were made by the planner after a builder
check of this design. They are not open questions, but the operator should
check each one. There are six: the `_system` cursor scan (1.4), the upstream
Content-Length (1.5), typed error codes (2.4), the deliverable scope (3.0),
the Go toolchain and landing order (3.6), and the cited line numbers, which
were checked again against main.

## Why

On the deployment VM (VM 180), ArangoDB will listen only on its Unix socket.
Step s12 installs it that way. Only ArangoDB's own user and the proxies may open
that socket, through its group `arangodb`.
All HADES traffic to ArangoDB then goes through the two arango-unix-proxy
processes. The read-only proxy (roproxy) passes reads. The read-write proxy
(rwproxy) passes reads and a fixed list of writes. Nothing reaches ArangoDB
over the network, and every operation from off the box goes through the MCP
server.

Two things stop this from working today.

1. rwproxy refuses requests HADES needs, such as creating a named graph, a
   stream transaction, and creating a database.
2. HADES quietly falls back to the direct ArangoDB socket, and then to TCP,
   when a configured socket file is missing. A HADES that falls back is no
   longer behind the proxy, so a proxy that is down must make HADES fail, not
   reroute.

This design fixes both, and it lists further gaps found while surveying the
code.

## What HADES calls today

Every HADES request to ArangoDB goes through one function,
`ArangoClient::request_raw` in `crates/hades-core/src/db/transport.rs:289`. It
always builds the path `/_db/{database}/_api/{path}`. Every client is built by
`ArangoClient::from_config` (`transport.rs:105`), directly or through
`ArangoPool::from_config` (`crates/hades-core/src/db/pool.rs:39`). So the
survey below is complete for the Rust code. It was built by listing every call
of `get`, `post`, `put`, `patch`, `delete` and `post_raw` on an ArangoDB client
outside test directories, and reading each path.

"Today" means the proxy at its current main branch (commit 4e7f47a).

| Method | Path after `/_db/{db}` | One call site | roproxy today | rwproxy today |
|---|---|---|---|---|
| GET | `/_api/version` | `db/pool.rs:186` | pass | pass |
| GET | `/_api/database/current`, `/_api/database/user` | `dispatch.rs:2133`, `commands/db_read.rs:412` | pass | pass |
| GET | `/_api/collection...`, `/_api/document/...`, `/_api/index...`, `/_api/gharial...` | many | pass | pass |
| POST | `/_api/cursor` | `db/query.rs:238` | pass if no write keyword | pass |
| POST | `/_api/cursor/{id}` (next batch) | `db/query.rs:267` | pass | pass |
| DELETE | `/_api/cursor/{id}` | `db/query.rs:321` | pass | pass |
| POST, PUT, PATCH, DELETE | `/_api/document/...` | `db/crud.rs:45`, `:56`, `:71`, `:85` | refuse | pass |
| POST | `/_api/import?...` | `db/crud.rs:185`, `schema_apply.rs:739` | refuse | pass |
| POST, DELETE | `/_api/collection`, `/_api/collection/{name}` | `db/crud.rs:490`, `:504` | refuse | pass |
| PUT | `/_api/collection/{name}/truncate`, `/properties` | `db/crud.rs:526`, `dispatch.rs:7008` | refuse | pass |
| POST, DELETE | `/_api/index?collection=...`, `/_api/index/{id}` | `db/index.rs:147`, `:223` | refuse | pass |
| POST | `/_api/gharial` | `dispatch.rs:3259` | refuse | **refuse** |
| POST | `/_api/gharial/{graph}/edge` | `schema_apply.rs`, `extend_graph` | refuse | **refuse** |
| DELETE | `/_api/gharial/{graph}?dropCollections=...` | `dispatch.rs:3537` | refuse | **refuse** |
| POST | `/_api/transaction/begin` | `db/transaction.rs:77` | refuse | **refuse** |
| PUT | `/_api/transaction/{id}` (commit) | `db/transaction.rs:103` | refuse | **refuse** |
| DELETE | `/_api/transaction/{id}` (abort) | `db/transaction.rs:127` | refuse | **refuse** |
| POST | `/_db/_system/_api/database` | `dispatch.rs:1658` | refuse | **refuse** |

HADES does not call the analyzer, view, AQL function, batch, job, user,
replication or `/_admin` APIs. Requests inside a stream transaction carry the
`x-arango-trx-id` header (`transport.rs:302`). They go to the document and
cursor routes, which rwproxy already passes, and the proxy forwards the header
unchanged.

### The gaps the step named

All five are confirmed.

1. `POST /_api/gharial` creates a named graph. Call sites:
   `dispatch.rs:3259` (`db_graph_create`), `dispatch.rs:3711`
   (`graph_materialize`), `schema_apply.rs:699` (schema apply),
   `reading/mod.rs:317` (the reading desk graph) and
   `commands/codebase_ingest.rs:1029` (`ensure_named_graph`).
2. `POST /_api/transaction/begin` starts a stream transaction
   (`db/transaction.rs:77`). Code ingest, the reading desk and chat memory all
   write through `transaction::run`, for example
   `commands/codebase_persist.rs:50` and `reading/mod.rs:133`.
3. `PUT /_api/transaction/{id}` commits it (`db/transaction.rs:103`).
4. `DELETE /_api/transaction/{id}` aborts it (`db/transaction.rs:127`).
5. `POST /_api/database` creates a database. HADES always sends it as
   `/_db/_system/_api/database` with the body `{"name": ...}`. Call sites:
   `dispatch.rs:1658` (`db.create_database`, the Provisioning tier),
   `commands/db_write.rs:270` (`hades db create-database`) and
   `workspace_setup/mod.rs:206` (`hades db setup`).

### Gaps beyond the step

These were found in the survey. The s12 agent found items 3 and 5 on its own
while it prepared the ArangoDB install, and both readings agree. Items 1 to 5
block the deployment. Items 6 to 9 do not, and are recorded so they are not
rediscovered later.

1. **Graph deletion.** `db.graph.drop` (Admin tier) sends
   `DELETE /_api/gharial/{graph}?dropCollections=...` (`dispatch.rs:3537`).
   The step lists only graph creation. See section 1.3 and open question 1.
2. **rwproxy empties cursor bodies over 128 KiB.** Found by reading the
   proxy code. It is not yet reproduced, because no Go toolchain was at hand.
   `AllowReadWrite` first calls `AllowReadOnly`
   (`rw_proxy.go`). For a cursor POST that check reads at most 128 KiB of the
   body. When the body is larger, the read fails, the body is closed, and the
   peeker marks it consumed with an empty cache (`proxy_common.go`,
   `ServeHTTP`). `AllowReadWrite` then allows the request anyway, because it
   is a cursor path. `ServeHTTP` forwards the empty cache as the body, with
   `Content-Length: 0`. HADES can send cursor bodies larger than that. Batch
   writes carry rows in `bindVars`, and a vector search carries a query
   embedding. Those requests would reach ArangoDB empty and fail.
3. **The proxy's socket modes do not let a group member connect.** On Linux,
   connecting to a Unix socket needs write permission on the socket file
   (see `unix(7)`). roproxy sets `0640`, which gives the group read only.
   rwproxy sets `0600`, which gives the owner only. A HADES service running as
   a different user can open neither.
4. **Both example units share one runtime directory.** Both
   `arango-roproxy.service` and `arango-rwproxy.service` declare
   `RuntimeDirectory=arango-proxy`. systemd removes a unit's runtime
   directory when that unit stops, so stopping one proxy deletes the other
   proxy's live socket. HADES hit this same failure with its own units on
   2026-07-20 (see `services/systemd/hades-daemon.service`). The directory is
   also mode `0750` with the proxy's group, so a client outside that group
   cannot reach either socket.
5. **HADES units can open the server socket directly.** All three system
   units set `SupplementaryGroups=weaver-admin arangodb`:
   `services/systemd/hades-daemon.service:24`,
   `services/systemd/hades-extractor.service:17` and
   `services/systemd/hades-trainer.service:17`. The `arangodb` group owns the
   ArangoDB socket, so these services can skip the proxy. The extractor and
   the trainer never talk to ArangoDB at all. The reference configuration
   `config/hades.yaml:34` and `:35` also points both HADES sockets at the
   server socket, `/run/arangodb3/arangodb.sock`.
6. **All AQL goes to the writer when the endpoints differ.** `db/query.rs:146`
   and `:221` send every cursor, reads included, to `pool.writer()` unless the
   reader and writer share one socket. `commands/db_read.rs:267` does the
   same. The comment at `db/query.rs:4` says the read-only proxy cannot
   continue or delete cursors. That is not true of arango-unix-proxy today:
   roproxy passes `POST` and `DELETE` on `/_api/cursor/{id}`. The effect is
   that roproxy sees only GET requests from HADES. This is safe, and it is out
   of scope here. A follow-up can route read AQL through roproxy, once the
   keyword filter's false positives are measured (a read query that names an
   attribute `update` is refused).
7. **Test-only routes.** `POST /_api/explain`
   (`hades-core/tests/retrieval_benchmark.rs:105`) and
   `DELETE /_api/database/{name}` (`test_support.rs:128`, `:166`) are used only
   by tests. Tests run against the isolated test server through
   `ARANGO_SOCKET`, never through a proxy, so nothing changes for them.
8. **The WeaverTools adapter speaks TCP only.**
   `services/adapters/weavertools/write_graph.py:122` connects over TCP,
   because `urllib` cannot use a Unix socket. It also continues cursors with
   `PUT /_api/cursor/{id}` (line 271), which rwproxy refuses. It cannot run on
   VM 180 as written. It is not part of s13, so it is left as a follow-up.
9. **The setup ledger is bound to the endpoint.** `workspace_setup/mod.rs:117`
   hashes the admin client's socket path into the ledger scope. VM 180 starts
   with no ledger, so this has no effect there. On a machine with an existing
   ledger, moving its sockets to the proxies would make setup refuse that
   ledger, by design.

## 1. The proxy change

### 1.1 New read-write routes

The new routes are matched by a parsed route, not by path prefix (see section
5, decision B). The proxy parses `r.URL.Path` once into an optional database
name and the segments after `/_api/`. A route matches only when the method and
every segment match exactly. The query string is not part of the match.

A path is refused before any route is tried when any of these is true.

- The path holds an encoded `/` (`%2F`) or NUL (`%00`) anywhere.
- The path holds any other percent escape in `_db`, the database name, the API
  root, or the handler name after `/_api/`. An escape in a later segment is
  accepted and forwarded unchanged, so `%3A` in a document key or `%20` in a
  collection name passes. (The first version of this rule refused every escape.
  The proxy amended it before `v0.1.0`, its rulings S8 and S10.)
- The path contains `//`, a `.` or `..` segment, or a trailing `/`.
- The database name breaks the existing rule (letters, digits, `_` and `-`).

| Method | Path (optional `/_db/{db}` first) | Extra condition | Why HADES needs it |
|---|---|---|---|
| POST | `/_api/gharial` | no further segments | named graph creation, five call sites in "The gaps the step named" |
| DELETE | `/_api/gharial/{graph}` | exactly one segment after `gharial` | `db.graph.drop`, `dispatch.rs:3537`. Only if open question 1 is answered yes |
| POST | `/_api/transaction/begin` | no further segments | `db/transaction.rs:77` |
| PUT | `/_api/transaction/{id}` | `{id}` is all digits | commit, `db/transaction.rs:103` |
| DELETE | `/_api/transaction/{id}` | `{id}` is all digits | abort, `db/transaction.rs:127` |
| POST | `/_api/database` | database is `_system` or absent. Body checked as in 1.4 | `dispatch.rs:1658`, `commands/db_write.rs:270`, `workspace_setup/mod.rs:206` |

roproxy gains no routes. Every route in this table stays refused there.

### 1.2 Stream transactions and JavaScript transactions

ArangoDB has two transaction APIs on the same prefix.

- Stream transactions use `POST /_api/transaction/begin`, then
  `PUT /_api/transaction/{id}` to commit and `DELETE /_api/transaction/{id}`
  to abort. They run no code on the server. The operations inside are ordinary
  document and cursor requests, which the proxy already filters.
- JavaScript transactions use `POST /_api/transaction` with an `action` field
  in the body. The server runs that JavaScript. It can do anything the
  database user can do, including through APIs the proxy refuses.

The proxy can tell them apart by path alone. A JavaScript transaction is a
POST to exactly `/_api/transaction`. A stream transaction begins with a POST
to exactly `/_api/transaction/begin`. No body read is needed. HADES never
sends a JavaScript transaction.

Recommendation: refuse JavaScript transactions. The exact-match rule does that
on its own, because `POST /_api/transaction` matches no route. A prefix rule
would have let it through, which is the main reason section 5 rejects the
prefix approach. As a second layer, ArangoDB has a server option that turns
JavaScript transactions off (`--javascript.transactions false` in the 3.x
documentation). s12 or s13 should check that the installed 3.12 build has it,
and set it.

`GET /_api/transaction` lists running transactions. It already passes as a
read on both proxies. That is unchanged.

### 1.3 Named graphs: creation and deletion

The graph API has many write routes. HADES uses two of them that are allowed,
and calls one that is refused.

| Route | What it does | HADES uses it | Decision |
|---|---|---|---|
| `POST /_api/gharial` | create a graph | yes | allow |
| `DELETE /_api/gharial/{graph}` | delete a graph, and with `dropCollections=true` its collections | yes, `db.graph.drop` | allow if open question 1 says yes |
| `POST /_api/gharial/{graph}/edge` | add an edge definition | yes, `schema apply --force` on a graph that lacks one; the apply passes and names it as missing | refuse |
| `POST /_api/gharial/{graph}/vertex` | add a vertex collection | no | refuse |
| `PUT /_api/gharial/{graph}/edge/{definition}` | replace an edge definition | no | refuse |
| `DELETE /_api/gharial/{graph}/edge/...`, `/vertex/...` | remove a definition or a collection | no | refuse |
| `POST`, `PATCH`, `PUT`, `DELETE` on `/_api/gharial/{graph}/vertex/{c}/...` and `/edge/{c}/...` | document writes through the graph API | no | refuse |

Creating a graph may create the collections its edge definitions name. That
adds nothing new, because rwproxy already allows `POST /_api/collection`.

Deleting a graph with `dropCollections=true` drops collections. That also adds
nothing new, because rwproxy already allows `DELETE /_api/collection/{name}`.
So refusing graph deletion would not make anything safer, and it would break
`hades db graph drop` on VM 180. The recommendation is to allow it. It is
still open question 1, because the step listed only creation.

### 1.4 Database creation, and nothing else on `_system`

`DELETE /_api/database/{name}` stays refused, prefixed or not. So does every
other method on `/_api/database` and every path below it. A database is
dropped only by an operator, as root, with `arangosh` on the ArangoDB socket.
HADES has no drop command by design (#118).

The body of `POST /_api/database` needs a check. Its `users` field creates
ArangoDB users with passwords and grants them access to the new database.
HADES never sends it. The proxy reads the body (at most 64 KiB) and allows the
request only when all of these hold.

- The body is one JSON object.
- Its only top-level key is `name`, and the value is a string.
- No top-level key appears twice, compared without case. This is the same
  defence as the existing duplicate `query` check in `ro_proxy.go`, for the
  same reason: the proxy and ArangoDB must not read different values.

`options` is refused too. HADES does not send it, and its settings only matter
on a cluster. Adding it later is one line.

Creating a database requires the `hades` ArangoDB user to have write access to
`_system`. That access also reaches everything else in `_system`. So the
recommendation is that rwproxy refuses every write whose database is
`_system`, except this one route. A path with no `/_db/` prefix addresses
`_system`, so it counts. Reads on `_system` still pass. HADES writes to
`_system` only to create databases, so this costs HADES nothing. It does
change rwproxy for any other client that writes to `_system`, which is open
question 2.

**Planner's call: cursor POSTs on `_system` get the write scan.** A cursor POST
cannot simply be refused on `_system`. HADES sends all AQL through the writer
when the reader and writer are split (`db/query.rs:146` and `:221`). So a
read run with `--db _system` arrives at rwproxy as a cursor POST, and refusing
it would break a legitimate read. Instead, if open question 2 is answered yes:

- rwproxy applies the existing `ForbiddenAQLKeywords` scan from `ro_proxy.go`
  to cursor POSTs whose database is `_system`, and only to those. A query with
  a write keyword is refused.
- It reads the body with a bounded peek of 1 MiB that caches the whole body.
  A body above the bound is answered with `413` and never forwarded.
- The duplicate `query` key check applies too, as it does on roproxy.
- Cursor POSTs on every other database keep today's behaviour, with no scan.

This is defence in depth, not a guarantee. The keyword scan is a text filter,
and the `hades` user's `rw` grant on `_system` is still an administrator's
grant. AQL cannot manage users or grants. The real limit on user and grant
management is refusing `/_api/user` and `/_admin` (open question 4, section
1.7).

### 1.5 Fixes the deployment needs

These are not new routes, but VM 180 does not work without them.

1. **Never forward a cut body.** `AllowReadWrite` decides cursor POSTs by
   method and path, before it calls the read-only check, so it no longer reads
   the body for them (except on `_system`, as in 1.4). `ServeHTTP` also
   records whether any body read failed. If one did, it answers `413` and
   forwards nothing, whatever the allow function returned. This closes gap 2
   for every route, not just cursors. The builder check confirmed gap 2 by
   reading the same code: `rw_proxy.go` lines 56 and 67, the
   `peek(128 * 1024)` in `ro_proxy.go` near line 72, and `ServeHTTP` in
   `proxy_common.go` near lines 134 to 208.
2. **Planner's call: keep the request's length upstream.** When the proxy does
   not read the body, it passes `r.Body` to the upstream request without a
   length (`proxy_common.go`, near line 195). Go then sends the body with
   chunked transfer encoding. That already happens today for every unread
   body, such as document writes and imports, and it would happen for cursor
   POSTs once item 1 stops reading them. The fix sets
   `upstreamReq.ContentLength = r.ContentLength`. HADES always sends a
   `Content-Length`, so its requests reach ArangoDB with the same length they
   left with. A client that itself sends chunked (`r.ContentLength` is `-1`)
   is still forwarded chunked.
3. **Socket mode and group are settings.** Two new environment variables.
   - `LISTEN_SOCKET_MODE`, an octal mode. The roproxy default becomes `0660`,
     because `0640` never let a group member connect. The rwproxy default
     stays `0600`.
   - `LISTEN_SOCKET_GROUP`, a group name. After listening, the proxy changes
     the socket's group to it. The process must be a member of that group.
     When the change fails, the proxy exits with an error naming the group.
4. **Refusals say who refused.** Every refusal carries the response header
   `X-Arango-Proxy: refused`. The status stays `403` and the body stays the
   current text. A failure to reach ArangoDB carries
   `X-Arango-Proxy: upstream-unavailable`, with the current `502`. ArangoDB
   itself also answers `403` when a user lacks a grant. The header lets HADES
   tell the two apart (section 2.4). A client that ignores the header sees no
   change.
5. **Separate runtime directories.** The example units move to
   `RuntimeDirectory=arango-roproxy` and `RuntimeDirectory=arango-rwproxy`,
   mode `0755`. The socket mode is the gate. The directory only has to be
   reachable. The units also set `UMask=0077`, so the socket is never open to
   others before the mode is applied.
6. **The examples' README tells clients the safe thing.** Today it says to
   add client users to `arango-proxy`, and the main README says the read-only
   socket is "group read". Both change. Clients join the group named in
   `LISTEN_SOCKET_GROUP`, the socket needs `0660` for a group member to
   connect, and no client joins the server socket's group or the proxies'
   own group.

### 1.6 What stays refused

Through rwproxy, after this change:

- `DELETE` on `/_api/database` and anything below it
- `POST /_api/transaction` (JavaScript transactions)
- every graph route not listed in 1.3
- `/_api/user`, `/_api/aqlfunction`, `/_api/tasks`, `/_api/replication`,
  Foxx, and every non-GET `/_admin` route, as today
- `PUT /_api/cursor/{id}`, as today
- writes on `_system` other than database creation, if open question 2 is
  answered yes
- every method on `/_api/user` and `/_admin`, on both proxies, if open
  question 4 is answered yes (section 1.7)

### 1.7 Narrowing what the `_system` grant allows

s12 plans to grant the `hades` ArangoDB user `rw` on `_system` and nothing
else. ArangoDB has no narrower grant that allows creating a database. A user
that creates a database gets access to it, so HADES can use what it makes.

That grant makes `hades` an administrator in effect. With it, `hades` can
create users and change grants, its own included. ArangoDB cannot narrow it.
The proxy can, because it decides which APIs `hades` reaches at all. These are
the ways to manage users and grants, and what blocks each one after this
design.

| Way in | Blocked by |
|---|---|
| `POST`, `PUT`, `PATCH`, `DELETE` on `/_api/user/...` (users and grants) | rwproxy refuses these today. Kept, with tests |
| `users` field in `POST /_api/database` | the body check in 1.4 |
| JavaScript transactions (`@arangodb/users` runs inside them) | exact routes in 1.2 |
| `POST /_admin/execute`, Foxx install | rwproxy refuses non-GET `/_admin` and Foxx today. Kept, with tests |
| document or AQL writes into `_system`'s collections | the `_system` write rule in 1.4 (open question 2) |

HADES calls none of these. The survey found no call to `/_api/user` or
`/_admin` at all. HADES reads its own identity through
`GET /_api/database/user` and `GET /_api/database/current`, which are other
routes.

The recommendation goes one step further than the writes. Both proxies refuse
every method on `/_api/user` and on `/_admin`, GET included. Today a GET there
passes, which lists users and their grants, and server logs and statistics.
None of it is HADES's business, and an MCP agent should not reach it through
any HADES bug. This changes both proxies for every other client, so it is open
question 4. The tests in 4.1 cover it either way: the write refusals are
asserted now, and the GET refusals are asserted if the answer is yes.

With these rules, the `_system` grant can create databases through the proxy
and do nothing else that manages users. The grant is still an administrator's
grant on the server socket. That is why section 3 keeps every HADES process
out of the socket's group.

## 2. The HADES change

### 2.1 The setting

One new boolean next to the existing socket settings.

```yaml
database:
  sockets:
    readonly: /run/arango-roproxy/readonly.sock
    readwrite: /run/arango-rwproxy/readwrite.sock
    fallback: false
```

- YAML key: `database.sockets.fallback`. Default `true`, which keeps today's
  behaviour everywhere except where it is set.
- Environment: `ARANGO_SOCKET_FALLBACK`, next to `ARANGO_RO_SOCKET` and
  `ARANGO_RW_SOCKET` (`config/types.rs:83`). It accepts `true`, `false`, `1`,
  `0`, `yes` and `no`, parsed like `HADES_USE_GPU`. Any other value is a
  configuration error, so a typo cannot turn the fallback back on.

Priority follows the existing order: environment over YAML over the default.
There is no CLI flag. This is a deployment property, not a per-command choice.

With `fallback: true`, nothing changes. With `fallback: false`:

- the reader uses exactly `database.sockets.readonly`, and the writer uses
  exactly `database.sockets.readwrite`
- neither borrows the other's socket. Today `effective_socket`
  (`config/types.rs:165`, doc comment from `:161`) lets a reader with no socket use the writer's, which
  would quietly give reads the write route
- the direct socket `/run/arangodb3/arangodb.sock` is never tried
  (`DIRECT_SOCKET`, `transport.rs:408`)
- no TCP client is built, and `ARANGO_HOST` and `ARANGO_PORT` are ignored
- the socket file is not checked for existence when the client is built. Today
  `resolve_socket` (`transport.rs:411` to `:432`) checks once and falls back for the life
  of the client. So a daemon that started while a proxy was down kept the
  fallback route until it restarted. With the fallback off, the client keeps
  the configured path, and a proxy that comes back is used at the next request

### 2.2 At startup

`ArangoClient::from_config` checks the configuration before it builds
anything. It returns a new `ArangoError::Config` when any of these is true.

| Condition | Message |
|---|---|
| `readonly` is unset | `database.sockets.fallback is false, so database.sockets.readonly (ARANGO_RO_SOCKET) must name the read-only proxy socket` |
| `readwrite` is unset | `database.sockets.fallback is false, so database.sockets.readwrite (ARANGO_RW_SOCKET) must name the read-write proxy socket` |
| a path is relative | `database.sockets.readonly must be an absolute path when fallback is off, got 'x'` (or `readwrite`) |
| both name the same path | `database.sockets.readonly and readwrite both name 'x'. With fallback off they must be the two proxy sockets` |

Every caller goes through `from_config`, so each of them stops here. That
includes every CLI command, the daemon (`commands/daemon.rs:99`), the MCP
per-database pools (`commands/mcp_server.rs:267`) and the `_system` clients
for database creation and setup. The CLI exits non-zero with the message on
stderr. The daemon refuses to start.

When the configuration is valid, the daemon runs one health check per route at
startup (`ArangoPool::health_check`). A route that fails is logged at `warn`,
with the error from section 2.4. The daemon still starts. The reasons are in
section 5, decision D. Until the proxy is back, every request on that route
fails closed.

`db/transport.rs` logs one `info` line per client, naming the route, the
socket and `fallback=false`. `status` and `db.health` gain a `route` object
with the fallback setting and each socket's path and health. An operator can
then see what HADES is pinned to without reading the configuration.

The existing guard in `hades db setup` (`commands/db_setup.rs:155`) refuses a
fallback for its own reasons. It stays as it is, and it agrees with the new
setting.

### 2.3 Per request

`request_raw` maps failures to two new `ArangoError` variants. Both carry the
route (`reader` or `writer`) and the socket path.

- `EndpointUnavailable` comes from a connection error on the socket. The
  `std::io::Error` is found by walking the hyper error's source chain. It also
  comes from a `502`, `503` or `504` that carries
  `X-Arango-Proxy: upstream-unavailable`. Its `kind()` is `Unavailable`.
- `ProxyRefused` comes from a `403` that carries `X-Arango-Proxy: refused`.
  Its `kind()` is `Forbidden`.

A `403` without that header is ArangoDB's own refusal. It stays
`ArangoError::Api`, as today. A request that times out stays
`ArangoError::Request`, as today. Neither variant ever leads to a retry on
another endpoint, because there is no other endpoint.

### 2.4 Error codes and messages

**Planner's call: codes come from the error's source chain.** Today only
`HandlerError::Query` carries an `ArangoError` as its source
(`dispatch.rs:106`, mapped at `service.rs:442` to `:460`).
`HandlerError::ServiceError` holds a `String` and has no source, so a database
error formatted into it loses its type. So:

- `service::handler_error_code` walks the error's source chain. When it finds
  an `ArangoError` that is `EndpointUnavailable`, the code is
  `DATABASE_UNAVAILABLE`. When it finds `ProxyRefused`, the code is
  `PROXY_REFUSED`. Both checks run before the existing arms. Every other error
  keeps the code it has today.
- Every write path the live check uses keeps the `ArangoError` as a source,
  instead of formatting it into a string:
  - `db.insert` (`dispatch.rs:2274` to `:2279`) already returns
    `HandlerError::Query` with the source. No change.
  - `db.graph.create` (`dispatch.rs:3259` to `:3264`) already does too. No
    change.
  - `db.create_database` (`dispatch.rs:1652` to `:1663`) formats both its
    connect error and its request error into `ServiceError`. For
    `EndpointUnavailable` and `ProxyRefused` both become
    `HandlerError::Query` with the source. Every other `ArangoError` keeps
    the `ServiceError` string, code and text byte for byte (ruling S19,
    after S9).
  - ingest writes run in a child `hades` process that the daemon spawns
    (`ingest.start`, `dispatch.rs:1674`). They are covered by the CLI rule
    below, and the job record picks the code up.
- Other `ServiceError(e.to_string())` call sites (for example around
  `dispatch.rs:5617` to `:6045`) wrap embedder, extractor and catalog errors,
  not database errors. They are left alone.
- The CLI uses `anyhow`, whose chain already keeps every source. The top-level
  error handler in `main.rs` walks `err.chain()` with the same mapping. When a
  code is found, it prints `error_code: <CODE>` as the first stderr line of
  the error. With `-f json` or `-f jsonl` it also prints the error envelope on
  stdout with an `error_code` field (`output::error_envelope`, unused today).
- The ingest job outcome (`ingest_jobs/records.rs:368`) reads the child's
  `error_code:` line from the stderr tail it already keeps, and stores it as
  `error_code` in the job record. `ingest.status` then reports it.

`docs/daemon-protocol.md` gets both codes in its error table.

| Cause | Daemon code | Message |
|---|---|---|
| socket file missing | `DATABASE_UNAVAILABLE` | `the read-write ArangoDB proxy socket /run/arango-rwproxy/readwrite.sock does not exist. Is arango-rwproxy running? Fallback is off, so no other endpoint was tried.` |
| connection refused (stale socket file) | `DATABASE_UNAVAILABLE` | `the read-write ArangoDB proxy socket ... refused the connection. Fallback is off, so no other endpoint was tried.` |
| permission denied | `DATABASE_UNAVAILABLE` | `HADES may not open the read-write ArangoDB proxy socket ... (permission denied). The HADES user must be in the socket's group.` |
| proxy up, ArangoDB not | `DATABASE_UNAVAILABLE` | `the read-write proxy at ... cannot reach ArangoDB: <proxy text>` |
| proxy refusal | `PROXY_REFUSED` | `the read-write proxy refused POST /_db/x/_api/...: <proxy text>` |

The read-only route uses the same messages with "read-only" and
`arango-roproxy`. The "Fallback is off" sentence is always present, because
the named errors occur only when the client is pinned (fallback off). With the
fallback on, nothing changes: failures keep the errors and codes they had
before this step (ruling S9). The CLI prints the same message and exits
non-zero.

The split matters to agents. `DATABASE_UNAVAILABLE` means try again later.
`PROXY_REFUSED` means this request will never pass, so do not retry it. A
caller that cannot tell "not allowed" from "broken" will retry, which
`daemon-protocol.md` already warns about for Provisioning refusals.

### 2.5 Readers, writers and the two proxies

| HADES client | Built by | Proxy | Socket on VM 180 |
|---|---|---|---|
| `pool.reader()` | `from_config(config, true)` | roproxy | `/run/arango-roproxy/readonly.sock` |
| `pool.writer()` | `from_config(config, false)` | rwproxy | `/run/arango-rwproxy/readwrite.sock` |
| `_system` client for database creation and setup | `from_config(system_config, false)` | rwproxy | same as the writer |

With two distinct sockets `ArangoPool::is_shared()` is false. So all AQL,
reads included, runs on the writer (gap 6). roproxy carries the GET traffic:
document, collection, index and graph reads, version and database identity.

Both routes use the same ArangoDB credentials, as today (`db/pool.rs:7`). The
proxy and the ArangoDB grants are two separate gates. The proxy limits which
APIs can be reached. The grants on the `hades` user limit which databases. The
proxy forwards the `Authorization` header unchanged.

### 2.6 Files touched in HADES

- `crates/hades-core/src/config/types.rs`: the `fallback` field, the
  environment variable, and the checks in 2.2.
- `crates/hades-core/src/db/transport.rs`: socket resolution with the fallback
  off, the two error variants, and header and `io::Error` mapping.
- `crates/hades-core/src/db/error.rs`: `Config`, `EndpointUnavailable`,
  `ProxyRefused`.
- `crates/hades-core/src/db/pool.rs`: route details in the health result.
- `crates/hades-core/src/service.rs` and `dispatch.rs`: the two codes, and the
  typed error in `db_create_database`.
- `crates/hades-cli/src/main.rs` and `commands/output.rs`: the error code on
  stderr and in the JSON error envelope.
- `crates/hades-core/src/ingest_jobs/records.rs`: `error_code` in the job
  record.
- `config/hades.yaml`, `deploy/systemd/daemon.env.example`,
  `docs/daemon-protocol.md`, `docs/installation.md`: the setting and the
  codes.
- `deploy/systemd/README.md`: the "Proxy-only ArangoDB" runbook section
  (3.0).
- `services/systemd/hades-extractor.service` and `hades-trainer.service`:
  `arangodb` leaves `SupplementaryGroups`. `hades-daemon.service` is
  unchanged; the new drop-in
  `services/systemd/hades-daemon.service.d/proxy-only.conf` carries the
  proxy-only groups (section 3.4, ruling S18).
- `CHANGELOG.md` and `CLAUDE.md` ("ArangoDB access" describes the discovery
  order, which gains the no-fallback case).

## 3. Deployment on VM 180

This section builds on the layout s12 plans. s12 is blocked tonight on the
operator's choice of ArangoDB build, because the vendor's newest Linux package
is 3.12.4 and HADES needs 3.12.6 or later. Nothing below depends on that
choice except the socket's owner, as the end of this introduction explains.

s12 plans this layout:

- the server socket is `/run/arangodb3/arangodb.sock`, owner and group
  `arangodb`, mode `0660`, in a directory `/run/arangodb3` of mode `0750`
- ArangoDB has no TCP endpoint
- the proxies run as user `arango-proxy`, group `arango-proxy`, and the user
  `arango-proxy` joins the group `arangodb` to reach the server socket (step 2
  of the proxy repository's `examples/systemd/README.md`)
- `server.authentication` and `server.authentication-unix-sockets` are both
  on, so the grants on `hades` apply on the socket
- the `hades` ArangoDB user gets `rw` on `_system` and nothing else (see 1.7)

s12 chose `arangodb`, not `arango-proxy`, as the server socket's group. That
is the right choice. The proxy README tells client applications to join
`arango-proxy` to use the read-only socket. If that group could also open the
server socket, every proxy client could skip the proxy. This design goes
further and moves the clients off `arango-proxy` as well (3.1).

The server may run in a podman container (s12's route C). Then the socket is
bind-mounted to the host, and its owner and group on the host are whatever the
container's user mapping produces. The rule does not change. On the host, the
socket's group must be one that `arango-proxy` is in and no HADES process is
in, and its mode must be `0660`. s12 picks the mapping, and the proxy units
take the resulting group in `SupplementaryGroups`. The live check in 4.3 step 2
proves the rule on the host, whatever the route.

### 3.0 What s12b delivers for the deployment

**Planner's call: the deployment is a runbook run by hand.** The step says to
deploy roproxy and rwproxy on VM 180. s12b delivers that in three parts, and
writes no installer.

1. **The proxy repository** gets corrected example units and README:
   separate runtime directories, the socket mode and group settings, `Wants=`
   in place of `Requires=`, `UMask=0077`, and the group advice in 1.5 item 6.
2. **HADES** gets a short runbook section in `deploy/systemd/README.md`,
   "Proxy-only ArangoDB". It lists the groups (3.1), the socket modes (3.2),
   the unit settings (3.3), the HADES groups and configuration (3.4), and the
   order of steps (3.5).
3. **VM 180** is set up by hand from that runbook during s12b, after s12
   lands. There is no installer script and no `tmpfiles.d` code in this step.
   The commands run are recorded in the evidence file with the live check.

### 3.1 Groups

| Group | Members | What it allows |
|---|---|---|
| `arangodb` | the ArangoDB service user and `arango-proxy` | open the server socket (s12) |
| `arango-proxy` | the `arango-proxy` service user only | nothing beyond being the proxies' own group |
| `arango-ro` | the HADES daemon's user, and any future read-only client | connect to the read-only proxy socket |
| `arango-rw` | the HADES daemon's user | connect to the read-write proxy socket |

No HADES process is in `arangodb` or `arango-proxy`. If one were, it could
skip the proxy. No human account joins them either. Work the proxy refuses,
such as dropping a database, runs as root with `arangosh` on the server
socket.

### 3.2 Socket modes

| Socket | Owner | Group | Mode | Who can connect |
|---|---|---|---|---|
| `/run/arangodb3/arangodb.sock` | `arangodb` | `arangodb` | `0660` | ArangoDB's user and the proxies |
| `/run/arango-roproxy/readonly.sock` | `arango-proxy` | `arango-ro` | `0660` | the proxies' user and `arango-ro` |
| `/run/arango-rwproxy/readwrite.sock` | `arango-proxy` | `arango-rw` | `0660` | the proxies' user and `arango-rw` |

The proxy runtime directories are mode `0755`, so any user can reach the
socket file. The socket's own mode and group are the gate.

### 3.3 Proxy units

Two system units, adapted from the proxy repository's examples, both
`User=arango-proxy` and `Group=arango-proxy`.

| | `arango-roproxy.service` | `arango-rwproxy.service` |
|---|---|---|
| Binary | `/usr/local/bin/roproxy` | `/usr/local/bin/rwproxy` |
| `SupplementaryGroups` | `arangodb arango-ro` | `arangodb arango-rw` |
| `RuntimeDirectory` | `arango-roproxy`, mode `0755` | `arango-rwproxy`, mode `0755` |
| `LISTEN_SOCKET` | `/run/arango-roproxy/readonly.sock` | `/run/arango-rwproxy/readwrite.sock` |
| `LISTEN_SOCKET_GROUP` | `arango-ro` | `arango-rw` |
| `LISTEN_SOCKET_MODE` | `0660` | `0660` |
| `UPSTREAM_SOCKET` | `/run/arangodb3/arangodb.sock` | `/run/arangodb3/arangodb.sock` |

`SupplementaryGroups=arangodb` gives the proxies the server socket's group in
the unit itself. The `usermod -a -G arangodb arango-proxy` that s12 plans
does the same for the account. Either is enough. The unit line keeps the
grant visible next to the rest of the proxy's configuration.

Both units also set `UMask=0077`, `After=` and `Wants=` on s12's ArangoDB
unit, `ReadWritePaths=/run/arangodb3`, and keep the examples' hardening
(`RestrictAddressFamilies=AF_UNIX` and the rest).

They use `Wants=`, not the examples' `Requires=`. With `Requires=`, a stopped
ArangoDB also stops both proxies. HADES would then report a missing socket,
which points at the wrong component. With `Wants=`, the proxies stay up and
answer `502` with `upstream-unavailable`, and HADES says ArangoDB is
unreachable. Either way HADES fails closed.

The binaries are built from the arango-unix-proxy commit that carries section
1, with `CGO_ENABLED=0 go build -trimpath`, and installed root-owned, mode
`0755`. The commit is recorded in the s12b evidence.

### 3.4 HADES

The HADES service user is chosen in s13. Either way the daemon's user gets the
groups `arango-ro` and `arango-rw`, and nothing else from this section.
Ingest jobs are spawned by the daemon (`dispatch.rs`, `ingest.start`), so
they inherit the same groups.

- As system units, the daemon runs with
  `SupplementaryGroups=weaver-admin arango-ro arango-rw`. The shipped
  `services/systemd/hades-daemon.service` keeps `weaver-admin arangodb` for the
  default install, because a unit naming groups a host lacks fails to start
  (216/GROUP); the proxy-only groups come from the drop-in
  `services/systemd/hades-daemon.service.d/proxy-only.conf`, which resets the
  line (ruling S18). The `hades` user also leaves `arangodb`: the operator
  deletes `m hades arangodb` from `/etc/sysusers.d/hades.conf` and runs
  `gpasswd -d hades arangodb`, because systemd gives a service its user's own
  groups too (ruling S20). The extractor and
  trainer units (`hades-extractor.service:17` and `hades-trainer.service:17`)
  drop `arangodb` and gain nothing, because neither talks to ArangoDB. A
  search of `services/extraction` and `services/training` finds no ArangoDB
  client. If `weaver-admin` is no longer needed on VM 180, s13 decides that.
- As a user unit (`deploy/systemd/hades-daemon.service`), the account is added
  with `usermod -aG arango-ro,arango-rw`. The user manager keeps the groups it
  started with, so it must be restarted (`systemctl restart user@<uid>`) or
  the VM rebooted. Running `systemctl --user daemon-reload` is not enough.

The daemon's environment file sets:

```sh
ARANGO_RO_SOCKET=/run/arango-roproxy/readonly.sock
ARANGO_RW_SOCKET=/run/arango-rwproxy/readwrite.sock
ARANGO_SOCKET_FALLBACK=false
ARANGO_USERNAME=hades
```

The operator's own HADES configuration on the VM sets the same three socket
values under `database.sockets`, so an interactive `hades` command takes the
same route as the daemon. The operator's account joins `arango-ro` and
`arango-rw` for that, and stays out of `arangodb`.

The reference configuration `config/hades.yaml:34` and `:35` points both
sockets at the server socket today. On VM 180 that value must not be used,
because it is the route around the proxy. The template keeps the server
socket as its default, because `docs/installation.md` describes a single-user
install with no proxy, and changing that is not this step. It gains a
commented proxy-only block with the two proxy sockets and `fallback: false`,
and its old comment ("metis proxy is planned but not built") is replaced with
a pointer to this document. `deploy/systemd/daemon.env.example` gains the same
block. VM 180's own configuration and environment file use the proxy values.
The live check in 4.3 confirms that the running daemon reports the proxy
sockets, so a copied template cannot slip through.

### 3.5 Order on VM 180

1. s12 is done, with nothing listening on 8529.
2. Create the groups `arango-ro` and `arango-rw`. Build, install and start
   both proxies from the tagged proxy release (3.6). Check the sockets' modes
   and groups against 3.2.
3. Install the HADES build that carries section 2, then set the
   configuration in 3.4, with `ARANGO_SOCKET_FALLBACK=false`.
4. Run the live check in 4.3.

s13 then runs the daemon and the MCP endpoint on top of this.

### 3.6 Go toolchain and landing order

**Planner's call.**

- The proxy tests in 4.1 are written first and shown failing on today's code,
  before any fix. That includes the 200 KiB cursor body regression and the
  `413` on a failed body read. The failing run is recorded in the proxy PR.
- They run with a user-level Go toolchain, unpacked from the official tarball
  on go.dev into the operator's home directory, for example `~/.local/go`.
  No system package is installed. The version is the one the proxy's `go.mod`
  asks for, or newer.
- The proxy change lands first and is tagged. VM 180 runs only that tag.
- The HADES change follows. Its default for `database.sockets.fallback`
  stays `true` until the live check on VM 180 passes. Only VM 180's own
  configuration sets it to `false` (open question 3).

## 4. Tests and the acceptance check

### 4.1 Proxy unit tests

Table-driven, in `rw_proxy_test.go`, `ro_proxy_test.go` and
`proxy_common_test.go`. Each row asserts allow or refuse. Every refusal is
asserted on rwproxy, and every new route is asserted refused on roproxy.

| Route | Allowed cases | Refused cases |
|---|---|---|
| graph create | `POST /_api/gharial`, `POST /_db/x/_api/gharial` | `POST /_api/gharial/g/edge`, `/_api/gharial/g/vertex`, `/_api/gharial/g/vertex/c`, `PUT /_api/gharial/g/edge/e`, `PATCH /_api/gharial/g` |
| graph delete (if approved) | `DELETE /_api/gharial/g`, `DELETE /_db/x/_api/gharial/g?dropCollections=true` | `DELETE /_api/gharial`, `DELETE /_api/gharial/g/vertex/c`, `DELETE /_api/gharial/g/edge/e` |
| transaction begin | `POST /_api/transaction/begin`, with and without a db prefix | `POST /_api/transaction` with an `action` body, the same with an empty body, `POST /_api/transaction/`, `POST /_api/transaction/begin/x`, `PUT /_api/transaction/begin` |
| commit and abort | `PUT` and `DELETE` on `/_api/transaction/123` | `/_api/transaction/abc`, `/_api/transaction/12a`, `/_api/transaction/123/x`, `PATCH /_api/transaction/123` |
| database create | `POST /_db/_system/_api/database` and `POST /_api/database` with `{"name":"x"}` | body with `users`, with `options`, with `name` twice, with `Name` and `name`, `name` not a string, not JSON, a JSON array, over 64 KiB, empty, `POST /_db/other/_api/database`, `POST /_api/database/x` |
| database delete | none | `DELETE /_api/database/x`, `DELETE /_db/_system/_api/database/x`, `PUT` and `PATCH` on `/_api/database` |
| `_system` writes (if approved) | `GET /_db/_system/_api/collection`, `POST /_db/_system/_api/cursor` with a read query, `POST /_api/cursor` with a read query, `POST /_db/other/_api/cursor` with a write query (no scan off `_system`) | `POST /_api/document/c`, `POST /_db/_system/_api/document/c`, `POST /_db/_system/_api/cursor` with a write query, the same with the write query unprefixed, the same with two `query` keys, `DELETE /_api/collection/c` |
| `_system` cursor bound (if approved) | a `_system` read query just under 1 MiB | a `_system` cursor body over 1 MiB gets `413` and the upstream receives nothing |
| users and grants | none | `POST /_api/user`, `PUT /_api/user/hades/database/x`, `PATCH /_api/user/hades`, `DELETE /_api/user/x`, `POST /_admin/execute`, `PUT /_admin/log/level`. If open question 4 is yes, also `GET /_api/user`, `GET /_api/user/hades/database`, `GET /_admin/log`, on both proxies |
| path hygiene | | `//_api/transaction/begin`, `/_api/./transaction/begin`, `/_api/transaction/begin/`, `/_api/transaction%2Fbegin`, `/_db/a.b/_api/gharial` |

Tests on the proxy itself, through `ServeHTTP` with a test upstream on a Unix
socket in a temporary directory:

- a 200 KiB cursor body through rwproxy reaches the upstream whole, with a
  `Content-Length` equal to its size and no chunked encoding. This is the
  regression test for gap 2 and for 1.5 item 2. It must fail on today's code
  before the fix.
- a document POST with a `Content-Length`, which the proxy does not read,
  reaches the upstream with the same `Content-Length`. A client request sent
  chunked is still forwarded chunked.
- an allow function whose body read failed never forwards a body. The client
  gets `413`.
- a refusal carries `X-Arango-Proxy: refused` and status `403`. An unreachable
  upstream gives `502` with `X-Arango-Proxy: upstream-unavailable`.
- the listener applies `LISTEN_SOCKET_MODE` and `LISTEN_SOCKET_GROUP`. The test
  uses the test process's own group, and checks the result with `os.Stat`.

The existing `TestAllowReadWrite_AdminEndpoints` expects `POST /_api/database`
refused. It sends an empty body, which the new route still refuses, so it keeps
passing. A comment there will say why.

The proxy repository has no CI today. The implementing PR records a
`go test ./...` run in its description.

### 4.2 HADES tests, with no live server

In `config/mod.rs` and `db/transport.rs`. They use temporary Unix sockets, as
the existing `bounded_mock` does in `transport.rs`. Tests that set
environment variables follow the existing pattern in `config/mod.rs`.

1. The default is `true`. YAML `fallback: false` parses. The environment
   variable overrides YAML in both directions. A bad value such as `maybe` is
   an error that lists the accepted values.
2. With the fallback off, each row of the table in 2.2 gives
   `ArangoError::Config` with that message, and no client is built.
3. With the fallback off and the configured socket missing, the client's
   `socket_path()` is the configured path and no TCP client exists. To prove
   the direct socket is never used, socket resolution takes the direct socket
   path as a parameter. The test puts a live listener there and asserts it
   accepted no connection.
4. A request with the fallback off and a missing socket gives
   `EndpointUnavailable`. A TCP listener on `127.0.0.1` at a free port, named
   in `ARANGO_HOST` and `ARANGO_PORT`, accepts no connection.
5. A socket file with no listener gives `EndpointUnavailable`, with the
   connection-refused message.
6. A socket file the test user cannot write gives the permission message. It
   is skipped when the tests run as root, because root ignores the mode.
7. A mock proxy answering `403` with `X-Arango-Proxy: refused` gives
   `ProxyRefused`. A `403` with an ArangoDB JSON body and no header stays
   `ArangoError::Api`. A `502` with `upstream-unavailable` gives
   `EndpointUnavailable`.
8. A pool built while the socket is missing recovers. The listener is started
   after the pool is built, and the next request succeeds.
9. `handler_error_code` finds the two variants anywhere in the source chain
   and maps them to `DATABASE_UNAVAILABLE` and `PROXY_REFUSED`. One test per
   path family, each against a missing socket and against a mock proxy that
   refuses:
   - document write: `db.insert`
   - database creation: `db.create_database`, which returns
     `DATABASE_UNAVAILABLE`, not `SERVICE_ERROR`
   - named graph: `db.graph.create`
   - CLI: a failing `hades db insert` prints `error_code: DATABASE_UNAVAILABLE`
     on stderr, and with `-f json` an envelope with that `error_code`
   - ingest job: an `outcome` built from a child stderr tail that holds
     `error_code: PROXY_REFUSED` stores that code in the job record
10. With the fallback on, the current behaviour is unchanged.
    `test_client_from_config_defaults` keeps passing.

All of these join the Rust lib tests in CI. None needs ArangoDB.

### 4.3 Live check on VM 180

The results go into an evidence file, `docs/archive/evidence/proxy-only-arango-vm180.json`.
The check uses a scratch database with a name that starts with `s12b_check`.
Per critical rule 3, it never touches a database someone queries.

Before anything else:

1. `ss -ltnp` shows nothing on 8529. `ss -xlp` shows both proxy sockets.
   `stat` shows the three sockets with the owners, groups and modes in the
   table in 3.2.
2. As the HADES daemon's user, `id` lists `arango-ro` and `arango-rw`, and
   neither `arangodb` nor `arango-proxy`. `curl --unix-socket` on the server
   socket fails with permission denied. The same holds for the extractor's
   and the trainer's users. `/proc/<pid>/status` of each running HADES
   process shows the same groups in its `Groups:` line.

The new routes work:

3. `hades status` reports both routes healthy, `fallback: false`, and the two
   proxy socket paths, from the CLI and over the daemon socket.
4. `hades db create-database s12b_check_<date>` succeeds (database creation).
5. Applying `config/schemas/codebase.yaml` to it succeeds (graph creation and
   import). `hades db graph create` and `hades db graph drop` on a scratch
   graph succeed, the second only if open question 1 is answered yes.
6. A `hades codebase ingest` of a small tree into it succeeds. That runs stream
   transactions (`commands/codebase_persist.rs:50`) and cursor bodies larger
   than 128 KiB.

The refusals hold. Run as the HADES user with `curl` on the read-write proxy
socket, each answers `403` with `X-Arango-Proxy: refused`:

7. `POST /_api/transaction` with an `action` body.
8. `DELETE /_db/_system/_api/database/s12b_check_<date>`.
9. `POST /_db/_system/_api/database` with a `users` field.
10. `POST /_db/_system/_api/document/<any>`, if open question 2 is answered
    yes.
11. `POST /_api/user` and `PUT /_api/user/hades/database/<any>` (user and
    grant changes). `GET /_api/user` too, if open question 4 is answered yes.

HADES fails closed. This is the step's acceptance check:

12. Stop `arango-rwproxy`. A write such as `hades db insert` into the scratch
    database fails with `DATABASE_UNAVAILABLE` and names the read-write
    socket. Under `strace -f -e trace=connect`, the only `connect` is to the
    read-write proxy socket. There is no `AF_INET` connect and no connect to
    the ArangoDB socket.
13. With the daemon running, the same write over the daemon socket returns
    `DATABASE_UNAVAILABLE`. Start `arango-rwproxy` again. The next write
    succeeds without restarting the daemon.
14. Repeat 12 and 13 for `arango-roproxy` with a read that takes the reader
    route, `hades db graph list` and daemon `db.graph.list`. `hades db get`
    runs AQL, which takes the writer route when the sockets differ, so it
    succeeds while roproxy is stopped (evidence check 4.3-14).
15. Stop ArangoDB with both proxies up. A request returns
    `DATABASE_UNAVAILABLE` with "cannot reach ArangoDB". Start ArangoDB again.

Afterwards, the operator drops the scratch database as root with `arangosh` on
the server socket, because neither HADES nor the proxy can (#118).

The live check waits for s12. s12 is blocked on the choice of ArangoDB build,
so none of this can run tonight. Sections 4.1 and 4.2 need no server and can
land first.

## 5. Approaches considered

**A. Where fail-closed lives: in HADES, in the deployment, or both.**
Deployment alone would almost work on VM 180. There is no TCP listener, and
the HADES user cannot open the ArangoDB socket, so every fallback attempt
fails. But it fails with the wrong message, "connection refused on
localhost:8529" instead of "the proxy is down". A daemon that started while a
proxy was down stays pinned to a dead fallback route until it restarts. And
if a later change ever reopens TCP or loosens the socket group, HADES quietly
skips the proxy with nobody told. A HADES setting alone, with no OS boundary,
stops only HADES, and any process could still open the ArangoDB socket.
**Recommendation: both.** The OS boundary (s12 and section 3) is the
enforcement. The HADES setting makes the failure correct, named and
recoverable.

**B. Allowlist by path prefix, by regular expression, or by parsed route.**
Adding entries to the existing prefix list (`AllowedRWAPIPaths` with
`HasAPIPathPrefix`) is the smallest diff. It is also wrong here. A prefix of
`/_api/transaction` admits JavaScript transactions, and a prefix of
`/_api/gharial` admits every graph subroute. A regular expression per route
works, but each one repeats the database-prefix handling and the edge cases
(trailing slash, encoded slash, dot segments), and they drift apart.
**Recommendation: a parsed route.** Parse the path once into the database name
and the segments, refuse bad shapes once, and match a small table of method
and exact segments. The existing prefix entries are left as they are in this
step, to keep the diff reviewable. Moving them to the table is a follow-up.

**C. Telling JavaScript transactions apart: by path or by body.** Looking for
an `action` key needs a body read and a decision about malformed or duplicate
keys. The path already separates the two APIs exactly. **Recommendation: by
path.**

**D. A daemon that starts while a proxy is down: exit, or run and fail each
request.** Exiting looks stricter. But the HADES daemon may be a user unit,
and a user unit cannot order itself after the system proxy units. A restart
loop would add noise, and the daemon would still need to handle a proxy that
goes away later. **Recommendation: run, warn at startup, and fail each request
closed until the proxy is back.** Configuration errors are different: they
stop the daemon at startup, because waiting cannot fix them.

**E. Letting HADES reach the proxy sockets: proxy settings, setgid
directories, or one shared group.** A setgid runtime directory created through
`tmpfiles.d` could give the socket a group with no proxy change. But it splits
the setup across two mechanisms and depends on directory state the proxy does
not control. Putting HADES in the proxy's own group, as the proxy README
suggests for read-only clients, mixes the clients' group with the proxies'.
That is safe only while that group cannot open the server socket. Keeping
clients in groups of their own makes that hold by construction. **Recommendation: `LISTEN_SOCKET_GROUP` and
`LISTEN_SOCKET_MODE` in the proxy, and two client groups.**

**F. The default of `database.sockets.fallback`.** Turning it off by default
would end the silent fallback everywhere. But a machine with no sockets
configured would then stop working until it is configured, and the test
harness and the laptop rely on today's behaviour. **Recommendation: default
`true` for this step, and set `false` on VM 180.** Changing the default is
open question 3.

## 6. Open questions for the operator

1. **Allow graph deletion through rwproxy?** `DELETE /_api/gharial/{graph}`
   with exactly one segment. Recommended yes, because collection deletion
   already passes, so it adds no reach. If no, `hades db graph drop` fails on
   VM 180 with `PROXY_REFUSED`, and the route stays out of the table.
2. **Refuse every rwproxy write on `_system` except database creation?**
   Recommended yes. HADES loses nothing. Any other client that writes to
   `_system` through rwproxy, or sends unprefixed write paths, would be
   refused. Cursor POSTs on `_system` are not refused outright. They get the
   read-only keyword scan with a 1 MiB bound, which is the planner's call in
   section 1.4.
3. **Default of `database.sockets.fallback`.** Recommended `true` now, at
   least until the live check on VM 180 passes (section 3.6), with a later
   step to make `false` the default whenever a socket is configured. If
   `false` now, the laptop configuration and `scripts/install` templates are
   updated in the same PR.
4. **Refuse every method on `/_api/user` and `/_admin`, on both proxies?**
   Recommended yes (section 1.7). HADES calls neither. Writes there are
   already refused, so the change is that reads of users, grants, logs and
   server statistics are refused too. Any other proxy client that reads them
   would break.

## Follow-ups, not in s12b

- Route read AQL through roproxy (gap 6), and correct the comment at
  `db/query.rs:4`.
- Give the WeaverTools adapter a Unix-socket client and POST cursor
  continuation (gap 8).
- Move rwproxy's existing prefix entries to the route table (decision B).

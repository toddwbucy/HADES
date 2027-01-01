# HADES Daemon Protocol Specification

**Version:** 2.0  
**Updated:** 2026-12-31  
**Socket:** `/run/hades/hades.sock` (Unix domain socket, configurable)

## Overview

The HADES daemon exposes the CLI's query, CRUD, and management surface over a
persistent Unix domain socket. Local agents (weaver-tools, Persephone sessions)
connect once and issue commands without fork-per-call overhead.

**83 commands**, gated by a six-tier access model. Eleven have no section of their
own below. They are the eight reading commands (`reading.read`,
`reading.capabilities`, `reading.open`, `reading.open_or_resume`, `reading.upload`,
`reading.extract`, `reading.mutate`, `reading.propose`), `db.create_database`,
`ingest.start` and `ingest.status`.

## Wire Format

Length-prefixed JSON framing. Every message (request and response) is:

```text
[4 bytes: big-endian u32 payload length][JSON payload]
```

- **Maximum payload:** 16 MiB (16,777,216 bytes). Messages exceeding this
  limit are rejected with error code `PAYLOAD_TOO_LARGE` without parsing.
- **Encoding:** UTF-8 JSON. No trailing newline inside the payload.
- **Connection model:** one request, one response, serial per connection.
  Pipelining is reserved for a future version (see `request_id`).
- **Strict validation:** All param structs enforce `deny_unknown_fields`.

### Example (hex)

```text
00 00 00 20 {"command":"orient","params":{}}
```

The 4-byte header `0x00000020` = 32, which is the byte length of the
JSON payload that follows.

## Request Schema

```jsonc
{
  // Optional, echoed in response. Reserved for future pipelining.
  "request_id": "abc-123",

  // Optional. Session type: "admin" (default) or "agent".
  // Controls which commands are accessible.
  "session": "agent",

  // Required. One of the command names defined below.
  "command": "db.query",

  // Required. Command-specific parameters (may be empty object).
  "params": {
    "text": "attention mechanism",
    "limit": 10
  }
}
```

| Field        | Type             | Required | Description                               |
|--------------|------------------|----------|-------------------------------------------|
| `request_id` | `string \| null` | no       | Echoed in response; for client correlation |
| `session`    | `string \| null` | no       | `"admin"` (default) or `"agent"`           |
| `command`    | `string`         | yes      | Command name (dotted namespace)            |
| `params`     | `object`         | yes      | Command-specific parameters                |

## Response Schema

```jsonc
{
  "request_id": "abc-123",
  "success": true,
  "data": { ... },
  "error": null,
  "error_code": null
}
```

| Field        | Type             | Present | Description                           |
|--------------|------------------|---------|---------------------------------------|
| `request_id` | `string \| null` | always  | Echoed from request                   |
| `success`    | `bool`           | always  | Whether the command succeeded          |
| `data`       | `object \| null` | always  | Result payload (null on error)         |
| `error`      | `string \| null` | always  | Error message (null on success)        |
| `error_code` | `string \| null` | always  | Machine-readable code (null on success)|

## Sessions and Access Tiers

The daemon implements six access tiers. Each command is classified
into exactly one tier.

| Session    | Can Execute         | Use Case                    |
|------------|---------------------|-----------------------------|
| `"admin"`  | Agent + Internal + Admin, and Provisioning + Workspace + Commit, which the Unix socket grants | Human operator, CLI, harness |
| `"agent"`  | Agent only on the Unix socket. On the MCP endpoint also the tiers its client's entry grants (see [below](#who-holds-which-tier)) | AI model agents |

The session ceiling is a property of the **transport**, not the request.
Each transport grants its connections a connection policy — the highest
tier any request on that connection may run at:

| Transport                 | Policy ceiling | Default when `session` omitted |
|---------------------------|----------------|--------------------------------|
| Unix socket (local)       | `admin`        | `admin`                        |
| MCP LAN endpoint (`--mcp-bind`) | `agent`, plus what the client's entry grants | `agent`  |

The MCP endpoint is stateless, so it has no session to pin a ceiling to. Its
bearer middleware attaches the policy to each request after it accepts the token,
and every tool reads it from that request. The tool then builds the frame without
a top-level `session`, so the service layer resolves it to the ceiling. Nothing in
the MCP body, `_meta` or headers can raise it, and a call that reaches a tool
without the policy is refused before dispatch. (A guided-reading `session` id
inside a tool's own arguments is a different field and carries no authority.)

The request's `session` field is advisory self-restriction only: a client
may declare `"agent"` to run below its ceiling, but requesting a tier above
the ceiling returns `ACCESS_DENIED` — it is never silently clamped, and no
request content can elevate a connection above what its transport grants.

### Access Tiers

| Tier       | Description                                              |
|------------|----------------------------------------------------------|
| **Agent**  | Safe, bounded reads and task management. No DDL, no raw AQL. `home.list` is one of them, and it reads only the map in the client's own database. |
| **Internal** | System diagnostics and schema introspection.            |
| **Admin**  | Unbounded writes, DDL, raw AQL, schema mutation.         |
| **Provisioning** | `db.create_database`, `db.schema.init`, `ingest.start`, `kg.create`, `kg.add_node`, `kg.add_edge`, `reading.propose`, `home.apply`, `home.choose`, `home.put`, `home.ingest`, `home.forget`, `conversation.put`, `conversation.forget`. Creating and filling a graph, writing the home map, choosing what is read from it, sending and reading the chosen files, forgetting what was read, and storing and removing conversations. |
| **Workspace** | `workspace.write`. Writes that land only in the four workspace collections (g8). |
| **Commit** | `workspace.decide`. Committing, declining and retracting a workspace proposal, and erasing a workspace (g8). A commit and a retract write an authored graph. |

An `"agent"` session attempting an Internal or Admin command receives
error code `ACCESS_DENIED`.

#### Who holds which tier

The transport decides, and on the MCP endpoint the client's entry in the clients
file (see [MCP deployment](mcp-deployment.md#agent-entries)):

| Caller | Agent tier | Workspace tier | Commit tier | Provisioning tier |
|--------|------------|----------------|-------------|-------------------|
| Person: an entry with `arango_user` | yes | yes | yes | with `tier: provision`, except `db.create_database` and `ingest.start` |
| Agent: an entry with `agent_of` | yes, except the commands that write | yes | no | no |
| Shared: an entry with neither | yes | no | no | with `tier: provision` |
| Unix socket | yes | yes | yes | yes |

Only the Unix socket reaches the Internal and Admin tiers. A socket request that
declares `"session": "agent"` gives up every tier but Agent.

**An agent's credential writes only workspaces.** It is refused every command that
writes outside the workspace collections, whatever the tier of that command. Eleven
Agent-tier commands write elsewhere: `task.create`, `task.update`, `task.close`,
`task.start`, `task.review`, `task.approve`, `task.block`, `task.unblock`,
`task.handoff`, `task.dep` and `link_code_smell`. Each gets `ACCESS_DENIED` with
`an agent credential writes only the workspace collections of database '{database}'. '{command}' writes outside them.`
`task.dep` is refused even when it only shows blockers, because the rule reads the
command and not its params.

**One rule holds a client with its own database account to that database.** It covers
`workspace.write`, `workspace.decide`, `home.list` and every Provisioning command but
`db.create_database`, and it holds for a person and for an agent, whose own database is
its user's. The refusal names the command:
`'{command}' runs only in this client's own database '{own}'; '{name}' is not it`, or
`this client holds no database, so '{command}' cannot run in '{name}'`.
On the Unix socket a workspace write lands in the daemon's database.

**Guided reading.** On an endpoint started with `--mcp-guided-reading`, the
guided-reading check refuses the Provisioning commands except `reading.propose`.
`workspace.write` and `workspace.decide` are not Provisioning, so they pass that
check and meet the tier check as on any other endpoint.

**Provisioning is its own tier so a transport can grant exactly it.** An agent
that builds its own graph needs to create a database, seed its schema and ingest
a tree; it does not need `db.aql`, `db.purge` or `db.graph.drop`, and folding
these into Admin would have handed all of them over together. A local Unix peer has it by virtue
of being admin. A network transport has it only when the daemon was started with
both `--mcp-db-prefix` and `--mcp-ingest-root`, and then only within those
bounds:

- a database it creates, seeds, ingests into or writes authored graph rows into
  must begin with one of the permitted prefixes. `db.schema.init`, `ingest.start`
  and all `kg.*` commands are checked against
  the database they would write, including the transport's default, so a
  database served only for reading is never seeded or ingested into (#193).
  Agent-tier task writes are not provisioning and are not held to the prefix,
  and an agent entry is refused them (above).
  A network client with its own database account is held to that account's one
  database instead of the prefixes and creates none, and a database such a client
  owns is refused to every other network client except its own agents (s34, g8).
  An agent entry holds no provisioning at all
- `home.apply`, `home.choose`, `home.put`, `home.ingest`, `home.forget`,
  `conversation.put` and `conversation.forget` are held
  to the same own database, and no prefix opens them: see [Commands — Home map](#commands--home-map) (g13)
- an ingest path must exist and canonicalize to somewhere inside one of the
  permitted roots, so `..` and symlinks cannot walk out. A client with its own
  database account ingests by no path (g13 step 3), and the refusal comes before the
  path is looked at: `a client with its own database account reads its files through
  the home map, and holds no ingest by path. home_ingest starts a read of the chosen
  files`

Empty bounds mean nothing is permitted rather than everything, so a transport
that grants the tier and forgets the bounds has granted no reach. Both refusals
name what was permitted, because a client that cannot tell "not allowed" from
"broken" will retry.

Ingest envelopes and job records include `source_git`: an observed `{commit, dirty}`
for a Git worktree, or explicit null outside Git. Job provenance is captured at
admission; the completed result carries the child's own ingestion envelope. These
observations do not lock the source tree or establish an atomic snapshot. Written
file/document rows retain their ingestion observation; skipped rows keep their
prior provenance. Dirty includes untracked files and submodule changes (#171).

`ingest.start` returns a job id rather than blocking: real ingests run for
minutes and the network transport caps a request at 60 seconds, so a blocking
call would report failure for work that is still succeeding. `ingest.status` is
Agent tier, with a 16 MiB response ceiling and a 16- or 32-character hexadecimal
job ID. New records begin as `starting` and include a random daemon-instance
identity. Startup returns `running` only after recording the child's PID. A
failed PID write stops the child; insertion uncertainty and spawn failure also
attempt a terminal failure record. Completion persistence has three bounded
attempts. Losing the client before spawn cancels startup; a confirmed running
job remains detached from its caller.

An unfinished record without a current in-memory owner is returned as
`recovery_required`, retaining its `recorded_status`. Its process liveness and
final outcome are unknown; a numeric PID is not ownership evidence. Unowned
unfinished records block new ingestion in that database until an administrator
verifies the old work and reconciles its record. Status reads do not mutate it,
and the service never signals a historical PID. Multiple daemon instances are
not a coordinated ingestion scheduler.

Output is retained in the bounded job record, not temporary log files:
`output_storage` is `bounded_job_record`, and `log_path`/`stderr_path` are null.
Stdout is limited to 8 MiB; stderr retains its last 64 KiB and reports truncation.
The provisional runtime ceiling is six hours, followed by group cleanup and
direct-child reaping. The global two-job limit spans this daemon's databases.

A job record finished from the child's exit also carries `error_code`
(`string | null`). It is `DATABASE_UNAVAILABLE` or `PROXY_REFUSED` when a failed
child printed `error_code: <CODE>` on stderr, which a CLI run does when its
error is a pinned proxy failure (`database.sockets.fallback: false`); otherwise
it is `null`, and always `null` for a `completed` job. Only those two codes are
read from the retained stderr tail, and the last such line wins. Failure
records the daemon writes itself (a child it stopped or could not confirm), and
records from before this field, have no `error_code`. Limit: an ingest whose
files fail one by one finishes, reports them in its envelope and exits
non-zero without an `error_code` line, so a proxy that dies partway through a
run leaves `error_code` null; the per-file errors in `result` and `detail`
carry the cause.

Ingestion children inherit a sealed, size-limited memory snapshot of the daemon's
effective configuration, including selected service endpoints and credentials.
They do not reload ambient configuration. The internal descriptor option is
ingestion-only; it places no credentials in command arguments or temporary files.

## Error Codes

| Code                   | Meaning                                                                                                                |
|------------------------|------------------------------------------------------------------------------------------------------------------------|
| `UNKNOWN_COMMAND`      | `command` field not recognized, or `params` that do not parse as that command's: an unknown field, a required field left out, or a value of the wrong type |
| `INVALID_PARAMS`       | Missing, malformed, or out-of-range params, including a collection name or document key that cannot be part of a request path (s37) |
| `INVALID_SESSION`      | `session` field is not `"admin"` or `"agent"`                                                                          |
| `ACCESS_DENIED`        | The connection does not hold the command's tier, the command writes outside what the connection may write, or a request claimed a session above its transport's policy ceiling |
| `MALFORMED_JSON`       | Payload is not valid JSON, or not a JSON object                                                                        |
| `PAYLOAD_TOO_LARGE`    | Payload exceeds 16 MiB limit                                                                                           |
| `NOT_FOUND`            | Requested document/collection/node does not exist                                                                      |
| `QUERY_FAILED`         | ArangoDB query execution error or missing embedding                                                                    |
| `SERVICE_ERROR`        | External service error (embedder, etc.)                                                                                |
| `DATABASE_UNAVAILABLE` | A pinned proxy socket is missing, refusing or cannot reach ArangoDB (`database.sockets.fallback: false`). Retry later. |
| `PROXY_REFUSED`        | The ArangoDB proxy refused the request (403 with `X-Arango-Proxy: refused`). Never retry it.                           |
| `READ_ONLY`            | Write attempted on read-only database                                                                                  |
| `CONFLICT`             | The request would destroy state it was not told to replace, e.g. `db.schema.init` on a populated `hades_schema` (#193), or it does not fit the state of a workspace, e.g. a stale revision (g8), or a `home.apply` batch names a revision the map is not at, or got no turn while two others were applied, or the map kept changing while `home.list` read its pages or `home.put` read the folders above a file, or two walks for `home.list` with `below` were already running, or a `conversation.put` or `conversation.forget` met a lock or a write of another call |
| `CONVERSATION_FORGOTTEN` | `conversation.put` of a conversation that the person forgot, a question too. `conversation.forget` with `mark: lift` ends it. |
| `FIGURE_REFUSED`       | `db.figure` returns no picture. The message starts with the reason and `: `. The reasons are listed under `db.figure`. |
| `UPLOAD_REFUSED`       | `home.put` did not take a part of a file. The message starts with the reason and `: `. The reasons are listed under `home.put`. |
| `READ_REFUSED`         | `home.ingest` started no read, or `home.forget` removed nothing. The message starts with the reason and `: `: `off`, `model_bound`, `busy` or `unavailable`. |
| `INTERNAL`             | Unexpected server-side error or request timeout                                                                        |

---

## Commands — System

### `orient` (Agent)

Metadata-first context orientation for a database.

| Param        | Type     | Default | Description                |
|--------------|----------|---------|----------------------------|
| `collection` | `string` | null    | Focus on specific collection |

Without `collection`, each profile in the reply has `filter_fields`: the declared fields
that `filter` of `db.query` accepts for that profile.

### `status` (Internal)

System status — ArangoDB, embedder, sync, config.

The `arangodb` object carries `route`:
`{fallback, reader: {socket, healthy}, writer: {socket, healthy}}`.
`fallback` is `false` when HADES is pinned to the two proxy sockets
(`database.sockets.fallback: false`), and each `socket` is the path in use (for a TCP client it holds the base URL
instead), so an operator can confirm the route without reading the
configuration.

| Param     | Type   | Default | Description     |
|-----------|--------|---------|-----------------|
| `verbose` | `bool` | false   | Extended output |

---

## Commands — Database Read

### `db.query` (Agent)

Semantic search over documents (vector similarity, with the hybrid rerank by
default where the database supports it).

| Param        | Type     | Default | Description                        |
|--------------|----------|---------|------------------------------------|
| `text`       | `string` | required | Search query text                 |
| `limit`      | `int`    | 10      | Max results. `0` or above 1000 returns `INVALID_PARAMS` rather than clamping |
| `collection` | `string` | null    | Restrict to collection profile    |
| `hybrid`     | `bool`   | see text | Blend vector similarity with keyword term-coverage (not BM25). Omitted: hybrid on an unmanaged database, plain on a managed one. `false` asks for plain. `true` on a managed database returns `INVALID_PARAMS` |
| `rerank`     | `bool`   | false   | **Not available.** Sending `true` returns `INVALID_PARAMS`; the cross-encoder does not ship with HADES. Use `hybrid` and/or `structural` |
| `structural` | `bool`   | false   | Include structural embeddings     |
| `figure_limit` | `int`  | 3       | Figures to list beside the passages, `0` to `10`. `0` turns the list off. Above 10 returns `INVALID_PARAMS` |
| `ranking`    | `string` | `"auto"` | How the stored vectors are ranked (s32). `auto` goes through the collection's vector index where one is ready, and reads every stored vector otherwise. `exact` reads every stored vector, and is refused above 100,000. No other value is accepted, and none forces the index |
| `filter`     | `object` | null    | Conditions on declared fields. See below |

`filter` limits the search to the documents whose fields match (g16). The fields are those
of the profile's metadata collection: `documents`, or `codebase_files` for `codebase`. A
field is declared by a persistent index that begins with it, which `lookup_fields` in a
schema file makes. An undeclared field returns `INVALID_PARAMS`, and the message names the
declared ones. `orient` lists them too.

| Form of a condition | Matches |
|---------------------|---------|
| `"project": "HADES"` | this value: a text, a number or a boolean |
| `"project": ["HADES", "WeaverTools"]` | one of these values, 50 at most |
| `"speaker": {"not": "helper"}` | any other value, and documents without the field |
| `"started_at": {"from": "2026-12-01", "to": "2027-01-01"}` | `from` is included and `to` is not. One of the two is enough |

A search takes up to 8 conditions, and all must hold. A document without the field
matches only `not`. A field declared as `tags[*]` holds a list. It matches when the list
holds the value, and it takes no `from` or `to`. The figures follow the filter too.

The filter comes first and the ranking after it. The matching vectors are always ranked by
the scan, with `ranking_reason` `filter`, and the limit of 100,000 vectors counts only
those. The reply repeats the conditions in `filter`. A managed database refuses a filter.

The response names how the vectors were ranked (s32):

| Field                    | Type     | Description |
|--------------------------|----------|-------------|
| `ranking`                | `string` | `index` or `exact`: which ranked the passages |
| `ranking_reason`         | `string` | Why. `index_ready` with `index`. With `exact`, one of `requested`, `filter`, `managed_database`, `no_index`, `index_mismatch`, `index_not_ready`, `index_failed`, `index_short` |
| `figures_ranking`        | `string` | The same for the figures. Present only when `figures_state` is `ok` |
| `figures_ranking_reason` | `string` | Why, with the same values. Present only when `figures_state` is `ok` |

An `index` answer is approximate: it can miss a row that `exact` returns. The
scores of the rows it does return are computed as on the scan. Over 100,000 vectors
the scan of an unmanaged database fails with `QUERY_FAILED`, or for the figures with
`figures_state` `failed`. If the scan was a fallback, the error also names why the
index was not used. What each reason means is in
[bounded retrieval](bounded-retrieval.md#which-path-a-search-takes).

`hybrid_applied` in the response says whether keyword scoring ran (s20). It is
`true` only when it did. An empty result, or a query with no term of two or more
characters, is ranked by vector alone and reports `false`. The CLI sends
`false` unless `--hybrid` is given, so `hades db query` stays plain by default.

The response lists pictures beside the passages (s15). They are ranked by their
image vectors against the same query vector. Hybrid and structural scoring
change `results` only.

| Field           | Type     | Description |
|-----------------|----------|-------------|
| `figures`       | `array`  | Up to `figure_limit` entries. Each has `figure_key`, `parent_key`, `kind`, `page_no`, `class_name`, `caption`, `ocr_text` (cut to 500 characters), `chunk_key`, `source_rel`, `openable`, `not_openable` and `score`. No entry carries an image or the absolute `source_path`. Fetch a picture with `db.figure` |
| `figure_count`  | `int`    | Length of `figures` |
| `figures_state` | `string` | Why `figures` holds what it holds. See below |
| `figures_error` | `string` | Present only when `figures_state` is `failed`. Names the cause |
| `places_state`  | `string` | Whether the places of home map files are in the rows: `ok`, `cut`, `absent` or `failed` (g13 step 3) |

A hit or a figure that was read from a file of the home map also has `home_file`, the
row key of that file, and `source_rel`, its place in the home folder now. A rename
changes `source_rel` and nothing else. A hit in a part of a
[conversation](#commands--conversations) has the fields named there. All places of one reply hold at most 256 KiB.
After that `places_state` is `cut`, and a later row has `source_rel: null`. So it is when
the reply would pass 1 MiB: the places go before any passage or figure. `absent`
means that no hit was read from a home map, and then nothing was looked up, or that the
database has no home map. The search never fails for a place.

`figures_state` takes one of five values:

- `ok`: the figures were ranked. An empty list means no figure matched.
- `off`: the request set `figure_limit` to `0`.
- `absent`: the database has no figure collections. A database ingested before
  s15 has none, and the `codebase` profile stores no figures.
- `failed`: the figure part failed. The passages in `results` are unchanged,
  and `figures_error` names the cause. This includes a figure search that ran
  out of time: over the daemon or MCP, the figures stop 2 seconds before the
  request's time limit so the finished passages are still returned.
- `unsupported_profile`: the database has a stored embedding profile (a managed
  database). Figures are not stored there yet.

`openable` (s28) says whether the stored rows carry what `db.figure` needs to
check the picture against its source. It is `true` for a `file` figure, and for
a `figure` whose document has a `content_hash`. When it is `false`,
`not_openable` names the cause, `no_content_hash` (a document ingested before
s16). Otherwise `not_openable` is `null`. `openable` reads only the stored
rows. The source file can still be gone, changed or outside this endpoint's
attach roots when `db.figure` runs.

### `db.figure` (Agent)

Fetch one stored figure's picture (s15). MCP exposes `db_figure`. The database
stores a pointer to the picture, never its pixels. So this reads the figure's
source file again, checks it, and returns it as a JPEG.

| Param        | Type     | Default  | Description |
|--------------|----------|----------|-------------|
| `figure_key` | `string` | required | A `figure_key` from the `figures` list of `db.query` |

The response is `{figure_key, parent_key, kind, source_rel, mime_type, width,
height, data_base64}`. `mime_type` is always `image/jpeg`. `width` and `height`
are the size of the returned picture. The long side is at most 1,024 pixels. A
JPEG with an EXIF orientation is turned upright. The response carries
`source_rel` and never the absolute `source_path`. A `source_rel` that is not a
plain relative path (absolute, empty, or with a `..` part) comes back as `null`,
here, in a `FIGURE_REFUSED` reason and in `db.query` figures. Over MCP the tool returns two
content blocks: the envelope as text without `data_base64`, then the picture as
an image block.

**Which files it may read comes from the transport, never from the request.**
The params have no field for it. A request that sends one fails with
`UNKNOWN_COMMAND`. The service sets the scope from the connection policy before
dispatch:

- On the Unix socket, a local admin connection may read any path.
- The MCP endpoint may read only files that canonicalize to somewhere inside an
  `--mcp-attach-root` folder. That list defaults to the `--mcp-ingest-root`
  list. A client with its own folder of uploaded files also gets the pictures in
  that folder (g13 step 2). With neither flag, every other figure is refused.

A picture that cannot be returned fails with `FIGURE_REFUSED`. The message
starts with one of these reasons, then `: `, then the figure key and its
`source_rel`:

| Reason                | Meaning |
|-----------------------|---------|
| `outside_attach_root` | The source path does not resolve inside an attach root. This includes a path that leaves a root through `..` or a symlink |
| `changed`             | The SHA-256 of the file's bytes differs from the one stored at ingest (`image_sha256` for a `file`, the document's `content_hash` for a `figure`). Re-ingest the file. For a `figure` from a source that is not a PDF, also: the file is unchanged but converting it again no longer yields a crop with the stored `image_sha256`, as after an extractor upgrade. A resync skips that file, and an ingest with `force` stores its figures again |
| `unavailable`         | The picture cannot be produced. See the PDF and other-document causes below |
| `missing`             | The file, or its document's `source_path`, is gone |
| `too_large`           | The picture, scaled to 1,024 pixels, would still pass the response cap |

The checks run in that order of reading: resolve the path, check the root,
check the file exists, read and hash it, then decode, scale and encode. Nothing
outside the roots is read. A figure key that matches no stored figure, or a
database without a `figures` collection, gives `NOT_FOUND`.

**A figure of a home map file** has no source path (g13 step 3). Its file is found
through the map, and `source_rel` is its place in the home folder now. The picture is
made from the kept copy in this client's own folder. `missing` says why there is no
copy: no choice covers the file, the file is gone from the home folder, or the next
upload brings one. `changed` means that a newer copy is there and was not read yet.

**A figure inside a PDF** (`kind: "figure"`, s16) is rendered on request. The
database holds its `page_no` and `bbox`, and the extractor renders that region
of the page from the PDF again. The response has the same shape as for a `file`,
with `kind` set to `figure`. The checks run in this order:

1. The attach scope, exactly as for a `file`. A path outside the roots is
   refused before the extractor is contacted.
2. The document has a `content_hash`. Without one the reason is `unavailable`
   and the message says to re-ingest.
3. The figure has a `page_no` above 0 and a `bbox` whose `coord_origin` is
   exactly `TOPLEFT` or `BOTTOMLEFT`. Anything else is `unavailable`, because
   the extractor would otherwise crop a mirrored region.
4. The extractor renders the region, with the `content_hash` as the hash the
   file must match and a long side of at most 1,024 pixels.
5. The render is scaled to at most 1,024 pixels, encoded as JPEG, and checked
   against the response cap.

The extractor's answers map to reasons. A file that no longer hashes to the
`content_hash` is `changed`. A missing file is `missing`. A page out of range,
a file that is not a PDF, an empty or off-page region, an extractor that is
unreachable or busy, and any other extractor error are `unavailable`. The
extractor is the one in `extraction.service.socket`. Connecting is bounded to 5
seconds. The wait for a render ends before the request deadline and gives
`unavailable` (the service is busy). With too little of the request's time left
to render in, the figure is `unavailable` before the extractor is contacted. The two fetch slots that `file` figures
use cover the decode and encode of a render, not the wait for the extractor.

**A figure inside any other document** (`kind: "figure"` from a DOCX, PPTX,
HTML file or archive, s28) is found again in a fresh conversion of its source.
Only a PDF can be rendered by region. A PPTX picture records its slide as
`page_no` and a box on the slide, and those are not used. The checks run in
this order:

1. The attach scope, exactly as for a `file`.
2. The document has a `content_hash`, as for a PDF figure.
3. The figure has an `image_sha256`. Without one the reason is `unavailable`.
4. The source file is read and hashed, holding one of the two fetch slots. A
   hash that differs from the `content_hash` is `changed`, and the extractor
   is not contacted, so an edited file is `changed` even while the extractor
   is down. A read still running at the deadline stops and is `unavailable`
   (reading the source took too long).
5. The extractor converts the file again, with `only_image_sha256` set to the
   figure's `image_sha256`, so it sends only the crop with that hash.
6. HADES hashes each crop it receives and keeps the first that matches. An
   extractor built before s28 ignores the filter and sends every crop, and the
   match still picks the stored picture. No match is `changed`, with the detail
   above. No other picture is ever returned.
7. The crop is scaled to at most 1,024 pixels, encoded as JPEG, and checked
   against the response cap.

The conversion is the whole document's. It shares the render's wait, so a large
document or a busy extractor is `unavailable` (the service is busy) before the
request deadline. The extractor admits a conversion that names one picture
against the render cap, not the `Extract` cap that ingest uses, so figure
requests cannot get an ingest's files refused. A conversion abandoned while it
waits for a worker frees its slot. One that has started runs to its end. An
extractor that cannot read the file is `unavailable` (the service could not
read it).

### `db.get` (Agent)

Fetch a single document by collection and key.

| Param        | Type     | Default  | Description     |
|--------------|----------|----------|-----------------|
| `collection` | `string` | required | Collection name |
| `key`        | `string` | required | Document `_key` |

### `db.lookup` (Agent)

Read-only equality lookup on one field in a named collection. MCP exposes
`db_lookup`; the CLI is `hades db lookup COLLECTION FIELD JSON_VALUE`.
Bare words are rejected as invalid JSON; strings need JSON double quotes inside shell quoting.
For example: `hades --db scratch_173 db lookup wt_assertions ident '"example-slug"' --limit 2 --fields ident,full_text`.

Required parameters are `collection` (string), `field` (string), and `value`
(any JSON value). Optional `limit` defaults to 10, caps at 1000, and rejects zero.
Optional `fields` selects exactly those attributes; omission drops `full_text`,
`embedding`, `text`, and `body`, matching the other vertex read operations.
Results contain `collection`, `documents`, and `count`.

Before opening a query cursor, the handler reads indexes and requires a persistent
index whose **first** field equals `field`. A later field of a compound index,
primary index, or stored-value projection does not qualify. Refusal names the
collection and available persistent leading fields; a missing collection is
`NOT_FOUND`. Fields use dot-separated nested attribute paths. A field that is declared as
`tags[*]` holds a list. It is named `tags` here, and matches when the list holds the value.

The query binds the equality value and field path and forces the selected index
names with `forceIndexHint: true`. If an index disappears or cannot answer the
predicate (for example a sparse index for null), the request fails instead of
falling back to a collection scan. Schema owners declare `lookup_fields` for
`hades schema apply`; lookup creates no indexes and grants no write authority.

### `db.list` (Agent)

List documents in a collection.

| Param        | Type     | Default | Description                |
|--------------|----------|---------|----------------------------|
| `collection` | `string` | null    | Collection name            |
| `limit`      | `int`    | 20      | Max results (max 1000)     |
| `paper`      | `string` | null    | Filter by paper_key        |

### `db.count` (Agent)

Get document count for a collection.

| Param        | Type     | Default  | Description     |
|--------------|----------|----------|-----------------|
| `collection` | `string` | required | Collection name |

### `db.check` (Agent)

Check a specific document's integrity.

| Param         | Type     | Default  | Description       |
|---------------|----------|----------|-------------------|
| `document_id` | `string` | required | Full `_id` string |

### `db.recent` (Agent)

Recently modified documents.

| Param   | Type  | Default | Description         |
|---------|-------|---------|---------------------|
| `limit` | `int` | 10      | Max results (max 1000) |

### `db.aql` (Admin)

Execute raw AQL query.

| Param   | Type     | Default  | Description           |
|---------|----------|----------|-----------------------|
| `aql`   | `string` | required | AQL query string      |
| `bind`  | `object` | `{}`     | Bind variables        |
| `limit` | `int`    | null     | Override result limit |

---

## Commands — Database Write

All write commands are **Admin** tier.

### `db.insert` (Admin)

Insert a document into a collection.

| Param        | Type     | Default  | Description       |
|--------------|----------|----------|-------------------|
| `collection` | `string` | required | Target collection |
| `data`       | `object` | required | Document body     |

### `db.update` (Admin)

Update fields on an existing document.

| Param        | Type     | Default  | Description     |
|--------------|----------|----------|-----------------|
| `collection` | `string` | required | Collection name |
| `key`        | `string` | required | Document `_key` |
| `data`       | `object` | required | Fields to merge |

### `db.delete` (Admin)

Delete a single document.

| Param        | Type     | Default  | Description     |
|--------------|----------|----------|-----------------|
| `collection` | `string` | required | Collection name |
| `key`        | `string` | required | Document `_key` |

### `db.purge` (Admin)

Delete a document and all connected edges.

| Param         | Type     | Default  | Description       |
|---------------|----------|----------|-------------------|
| `document_id` | `string` | required | Full `_id` string |

For a `documents` row, the purge removes the metadata row, its `chunks` and
`embeddings`, and its `figures` and `figure_embeddings` rows, in one query, so
all of it commits or none of it does. A purged image is then gone from the
`db.query` figures list, and `db.figure` answers `NOT_FOUND` for its key.
A database ingested before s15 has no figure collections. Its purge skips them
and reports 0 for each.

`deleted` counts the rows removed from each collection, and `total_deleted` is
their sum:

```json
{
  "document_id": "documents/lake",
  "deleted": {"metadata": 1, "chunks": 0, "embeddings": 0,
              "figures": 1, "figure_embeddings": 1},
  "total_deleted": 3
}
```

A `codebase_files` row reports its symbols and edge collections instead and
has no figure counts.

---

## Commands — Database Infrastructure

### `db.collections` (Agent)

List all collections in the database.

**Params:** `{}` (none)

### `db.stats` (Internal)

Database-level statistics.

**Params:** `{}` (none)

### `db.health` (Internal)

Database health check. The `arangodb` object carries the same `route` object
as `status`.

| Param     | Type   | Default | Description     |
|-----------|--------|---------|-----------------|
| `verbose` | `bool` | false   | Extended output |

### `db.create_collection` (Admin)

Create a new collection.

| Param             | Type     | Default | Description                          |
|-------------------|----------|---------|--------------------------------------|
| `name`            | `string` | required | Collection name                     |
| `collection_type` | `string` | null    | `"document"` (2) or `"edge"` (3)    |

### `db.create_index` (Admin)

Build, rebuild, drop or keep the vector indexes by the size rule (s32). The rule
is in [the deployment notes](../deploy/systemd/README.md#vector-index).

| Param        | Type     | Default | Description |
|--------------|----------|---------|-------------|
| `collection` | `string` | null    | One vector collection: `embeddings`, `figure_embeddings` or `codebase_embeddings`. Every one of them when omitted. Another name returns `INVALID_PARAMS` |
| `force`      | `bool`   | false   | Build now, also below the bar, and replace an index that is there |

`dimension` and `metric` are no longer parameters, and a request that sends one is
refused. The dimension is read from the stored rows and the metric is cosine.

The response is `{indexes: [...]}`, one report per collection:
`{collection, vectors, outcome, reason, index, n_lists, duration_ms}`.

| `outcome` | `reason` | Meaning |
|-----------|----------|---------|
| `skipped` | `managed_database` | The database has a stored embedding profile. Search there always scans |
| `skipped` | `absent` | The collection does not exist |
| `none`    | `below_threshold` | No index of ours, and too few vectors for one. Also the answer for no vectors at all, with or without `force` |
| `built`   | null | There was no index of ours, and now there is one |
| `rebuilt` | null | A new index replaced the old one |
| `kept`    | null | The index fits the collection, or a build this call waited for has finished |
| `dropped` | `below_threshold` | The collection shrank to under the bar, or is empty, and its index is gone |
| `pending` | `build_timed_out` | The wait ended before the build did. The server keeps building |
| `failed`  | the cause | The call did not end with the index the rule calls for. `mixed_rows` when the rows do not all name one model and one usable dimension, `untrained` when the server never trained the index and gave no message, otherwise the text of the error |

A `failed` report is still a successful response: the outcome is in the report.
`hades db create-index` prints `success: false` and exits non-zero for it. A
`pending` report does neither.

**Through the daemon a long build answers with a timeout.** For each collection
one call can take up to 110 seconds for a build it finds, up to 110 to read the model
and dimension of every row, and up to 110 for its own build. The
daemon ends a request at 60 seconds, so the caller then gets `INTERNAL`
(`request timed out`) and not `pending`. A build whose create call was already sent
goes on in the server, and the next call finds that index. Collections the call had not
reached are not started, and neither is its own build if it was still waiting for an
earlier one or still reading the rows. The CLI command and the tree ingest do not go through the daemon.

---

## Commands — Graph

### `db.graph.traverse` (Agent)

Graph traversal from a starting vertex.

| Param       | Type     | Default      | Description                         |
|-------------|----------|--------------|-------------------------------------|
| `start`     | `string` | required     | Starting vertex `_id`               |
| `direction` | `string` | `"outbound"` | `outbound`, `inbound`, or `any`     |
| `min_depth` | `int`    | 1            | Minimum traversal depth             |
| `max_depth` | `int`    | 1            | Maximum traversal depth             |
| `limit`     | `int`    | null         | Max results (max 1000)              |
| `graph`     | `string` | null         | Named graph to traverse             |

### `db.graph.shortest_path` (Agent)

Find shortest path between two vertices.

| Param       | Type     | Default | Description           |
|-------------|----------|---------|-----------------------|
| `source`    | `string` | required | Source vertex `_id`  |
| `target`    | `string` | required | Target vertex `_id`  |
| `direction` | `string` | `"any"` | Direction constraint  |
| `graph`     | `string` | null    | Named graph           |

### `db.graph.neighbors` (Agent)

Direct neighbors of a vertex.

| Param       | Type     | Default | Description                     |
|-------------|----------|---------|---------------------------------|
| `vertex`    | `string` | required | Vertex `_id`                   |
| `direction` | `string` | `"any"` | `outbound`, `inbound`, or `any` |
| `limit`     | `int`    | null    | Max neighbors (max 1000)        |
| `graph`     | `string` | null    | Named graph                     |

### `db.graph.list` (Agent)

List named graphs.

**Params:** `{}` (none)

### `db.graph.create` (Admin)

Create a named graph via the Gharial API.

| Param              | Type     | Default | Description                              |
|--------------------|----------|---------|------------------------------------------|
| `name`             | `string` | required | Graph name                              |
| `edge_definitions` | `array`  | null    | Custom edge defs; falls back to schema   |

### `db.graph.drop` (Admin)

Drop a named graph.

| Param              | Type   | Default | Description                           |
|--------------------|--------|---------|---------------------------------------|
| `name`             | `string` | required | Graph name                          |
| `drop_collections` | `bool` | false   | Also drop edge/vertex collections     |
| `force`            | `bool` | false   | Confirmation flag                     |

### `db.graph.materialize` (Admin)

Materialize edges from implicit cross-reference fields. Reads edge
definitions from `hades_schema`.

| Param      | Type     | Default | Description                                  |
|------------|----------|---------|----------------------------------------------|
| `edge`     | `string` | null    | Filter to single edge definition name        |
| `dry_run`  | `bool`   | false   | Preview mode — count without inserting        |
| `register` | `bool`   | false   | Also create named graphs via Gharial API      |

---

## Commands — Authored knowledge graphs

These commands are Provisioning tier. The target database must match a
configured provisioning prefix on MCP. They are exposed as `kg_create`,
`kg_add_node`, and `kg_add_edge` MCP tools. Each graph uses dedicated
`<name>_nodes` and `<name>_edges` collections; source ingestion never writes
to them. `documents` and `codebase_files` are valid edge endpoints, so a
document processing workflow can attach extracted claims to its stored source.

### `kg.create`

`{"name":"research"}` creates a `research` named graph with
`research_nodes` and `research_edges`. The name starts with a letter and uses
at most 48 ASCII letters, digits, or underscores. An existing graph or
nonempty authored collection is refused. This command does not configure
vector search for authored nodes.

### `kg.add_node`

`{"graph":"research","key":"claim_1","data":{"title":"Claim"}}`
inserts `research_nodes/claim_1`. The key must be stable and unique; `data`
must be an object and cannot set ArangoDB system fields or `_hades`.

### `kg.add_edge`

`{"graph":"research","key":"supports_1","from":"research_nodes/claim_1","to":"documents/paper_1","data":{"relation":"supported_by"}}`
inserts an edge after checking both endpoints exist and belong to the graph.
Duplicate keys are refused. A later ingest may remove an endpoint, leaving
its authored edge dangling; query the graph to inspect those links.

## Commands — Workspace

A workspace is scratch space in a database (g8). It holds entries, and nothing in
it is in the graph. A proposal is a draft of a note or a link that waits there
until the credential that owns the database commits it. Three commands cover
seventeen operations, one MCP tool for each:

| Operation | Command and tier | MCP tool |
|-----------|------------------|----------|
| `list`    | `workspace.read`, Agent | `workspace_list` |
| `state`   | `workspace.read`, Agent | `workspace_state` |
| `history` | `workspace.read`, Agent | `workspace_history` |
| `proposals` | `workspace.read`, Agent | `workspace_proposals` |
| `propose` | `workspace.write`, Workspace | `workspace_propose` |
| `revise`  | `workspace.write`, Workspace | `workspace_revise` |
| `create`  | `workspace.write`, Workspace | `workspace_create` |
| `rename`  | `workspace.write`, Workspace | `workspace_rename` |
| `add`     | `workspace.write`, Workspace | `workspace_add` |
| `change`  | `workspace.write`, Workspace | `workspace_change` |
| `remove`  | `workspace.write`, Workspace | `workspace_remove` |
| `discard` | `workspace.write`, Workspace | `workspace_discard` |
| `restore` | `workspace.write`, Workspace | `workspace_restore` |
| `delete`  | `workspace.decide`, Commit | `workspace_delete` |
| `commit`  | `workspace.decide`, Commit | `workspace_commit` |
| `decline` | `workspace.decide`, Commit | `workspace_decline` |
| `retract` | `workspace.decide`, Commit | `workspace_retract` |

The rows are in four collections: `hades_ws_workspaces`, `hades_ws_entries`,
`hades_ws_proposals` and `hades_ws_events`. `create` makes the ones that are
missing. A read makes none, and a database without them has no workspace.

**A request cannot name its caller.** The service records on each write the name
of the credential, its role and the user it acts for, all from the transport. The
role is `person`, `agent` or `operator`. The user is the person's own
entry, or the entry that `agent_of` names. On the Unix socket the name is `local`,
the role is `operator` and the user is null. A `caller` field in the params is an
unknown field, refused with `UNKNOWN_COMMAND`. The MCP tools have no argument for it.

### `workspace.read` (Agent)

`{"operation": {"op": "state", "workspace": "0123456789abcdef"}}`

| Operation | Param       | Type       | Default  | Description |
|-----------|-------------|------------|----------|-------------|
| `list`    | `discarded` | `bool`     | false    | `true` lists the discarded workspaces in place of the live ones |
| `state`   | `workspace` | `string`   | required | Workspace id, 16 characters of `0-9` and `a-f` |
|           | `kinds`     | `string[]` | `[]`     | `item`, `pin`, `note`. Empty: every kind |
|           | `removed`   | `bool`     | false    | `true` returns the removed entries too |
|           | `after`     | `int`      | null     | The `more` value of the page before |
|           | `limit`     | `int`      | 100      | Rows of one page, 1 to 500 |
| `history` | `workspace`, `after`, `limit` | | | As for `state` |
| `proposals` | `status` | `string` | `pending` | `pending`, `committed`, `declined` or `retracted` |
|           | `workspace` | `string`   | null     | One workspace's. Null: every workspace that is not discarded |
|           | `after`     | `string`   | null     | A proposal id, the `more` value of the page before |
|           | `limit`     | `int`      | 100      | Rows of one page, 1 to 500 |

- `list` returns `{workspaces, partial, database}`, last changed first and at most
  100. `partial` is `true` when more exist, and no param returns the rest. Each has
  `id`, `name`, `purpose`, `discarded`, `created_by`, `created_at`, `updated_at`,
  `live_entries`, `pending_proposals`, `committed_proposals`, `deleting` and
  `event_seq`.
- `state` returns `{workspace, entries, more}`, oldest entry first. Each entry has
  `id`, `format`, `workspace`, `seq`, `kind`, the fields of its kind, `added_by`,
  `label`, `added_at`, `revision`, `removed`, `removed_by`, `removed_at`,
  `changed_by` and `changed_at`. The first page also has `proposals`, up to 100
  pending ones without their drafts, and `proposals_partial`.
- `proposals` returns `{database, proposals, more}`, oldest first. Each has `id`,
  `workspace`, `kind`, `draft`, `evidence` (a copy of each cited entry),
  `revision`, `status`, `proposed_by`, `label`, `proposed_at`, `revised_by`,
  `revised_at`, `drafted_by` (who last changed the draft, null while it is as
  proposed), `revisers` (everybody who revised, each once), `removed_ids`, `decided_by`, `decided_at`, `reason`, `created_ids`,
  `retracted_by` and `retracted_at`.
- `history` returns `{workspace, events, more}`, oldest event first. Each event has
  `_key`, `format`, `workspace`, `sequence`, `operation`, `caller`, `label`, `at`,
  `request`, `request_hash`, `receipt`, `previous_hash` and `event_hash`.
  A deleted workspace has one event, the delete.

A reply ends early at 1 MiB. `list` then says `partial: true`. `state` and
`history` give in `more` the `after` value of the next page, and null on the last.

### `workspace.write` (Workspace)

`{"request_id": "r1", "label": "a model name", "operation": {"op": "create", "name": "Lake papers"}}`

| Param        | Type     | Default  | Description |
|--------------|----------|----------|-------------|
| `request_id` | `string` | required | 1 to 96 ASCII letters, digits, `_` or `-`. Not the frame's own `request_id` |
| `label`      | `string` | null     | Free text, at most 200 bytes. Stored as a label, never as identity |
| `operation`  | `object` | required | One of the operations below |

| Operation | Fields |
|-----------|--------|
| `create`  | `name` (1 to 200 bytes, spaces at its ends dropped), `purpose` (at most 2,000 bytes, default empty) |
| `rename`  | `workspace`, and `name`, `purpose` or both |
| `add`     | `workspace`, `entries` (1 to 100, all or none) |
| `change`  | `workspace`, `entry`, `revision`, and one or more of `excerpt`, `note`, `seen`, `text` |
| `remove`  | `workspace`, `entry`, `revision` |
| `discard` | `workspace` |
| `restore` | `workspace` |
| `propose` | `workspace`, `draft` |
| `revise`  | `proposal`, `revision`, `draft` (the whole new draft) |

A `draft` has a `kind` and holds no key, stamp or author. HADES sets those at commit.

| `kind` | Fields |
|--------|--------|
| `node` | `graph` (default `notes`), `label` (1 to 200 bytes), `text` (at most 12,000 bytes), `is` and `is_not` (up to 20 statements each, `{text, entry}`, `text` 1 to 2,000 bytes), `evidence` (up to 10 entry ids of the workspace), `links` (up to 10, `{to, relation, text}`), `inferred`, `rationale` (at most 2,000 bytes, required when `inferred`) |
| `edge` | `graph`, `from`, `to`, `relation` (1 to 64 letters, digits, `_` or `-`), `text`, `evidence`, `inferred`, `rationale` |

An end is a node of that graph, a row of `documents` or a row of `codebase_files`,
and it exists when the draft is recorded. A draft holds at most 64 KiB and its
evidence at most 128 KiB. A workspace holds at most 500 pending proposals. The
MCP tools take the draft's fields flat, beside `kind`, and the sender's free text
as `sender_label`, because `label` there is the note's label.

An entry of `add` is one of three kinds:

| `kind` | Fields |
|--------|--------|
| `item` | `target`, `excerpt` (at most 12,000 bytes, default null) |
| `pin`  | `target`, `note` (at most 12,000 bytes, default empty). It also has a `seen` flag, `false` at first |
| `note` | `text` (1 to 12,000 bytes), `on` (the id of a live entry of the same workspace, default null) |

`target` is a pointer, `collection/key`, to an existing row of the same database.
The collection's name is at most 256 ASCII letters, digits, `_` and `-`, and does
not start with `_` or `hades_`. A key is at most 254 bytes. A collection or a key
that cannot be a segment of a request path is refused when the pointer is written,
which adds the keys `.` and `..` to what ArangoDB itself refuses. A pointer is
stored as written.

An `item` with no excerpt whose pointer the workspace already holds, live and with
no excerpt, is not added again. A removed entry does not come back: no operation
restores one. A discarded workspace takes no write but `restore`, no decision on
its proposals, and `delete` erases it.

Every write returns `{workspace, sequence, changed}` and:

| Operation | Also returns |
|-----------|--------------|
| `create`  | `name`. `workspace` is the new id |
| `add`     | `entries`, one `{id, seq, added}` for each entry in the order sent. `added` is `false` for an item that was already there |
| `change`, `remove` | `entry`, `revision` (the entry's revision after the call) |
| `propose`, `revise` | `proposal`, `revision` (the proposal's, 1 at first) |

A call that changes nothing returns `changed: false` and writes no event.

**Request ids.** Each call that changes something writes one event, and its
`request_id` is remembered with that event, for the credential that sent it. The
same call again returns the first result. The same id with anything else changed,
the label included, is refused with `CONFLICT`, whichever operation, tool or
workspace it names. A call that changes nothing leaves its id unremembered. A
`delete` erases the workspace's events, so the ids of its earlier writes are
forgotten, and only the delete's own is remembered.

### `workspace.decide` (Commit)

`{"request_id": "r2", "operation": {"op": "delete", "workspace": "0123456789abcdef"}}`

`request_id` and `label` are as for `workspace.write`.

| Operation | Fields | Also returns |
|-----------|--------|--------------|
| `delete`  | `workspace` | `entries_erased`, `proposals_erased`, `events_erased`, `finished` |
| `commit`  | `proposal`, `revision` | `proposal`, `revision`, `created_ids` |
| `decline` | `proposal`, `revision`, `reason` (at most 2,000 bytes, default null) | `proposal`, `revision` |
| `retract` | `proposal`, `revision` (the committed one) | `proposal`, `revision`, `removed_ids`, `already_gone` |

**Statuses.** A proposal is `pending` until it is committed or declined. A
committed one can be retracted. A declined or retracted one is never pending
again.

**Commit** writes the graph in one transaction, all or nothing. A node draft
writes one row of `<graph>_nodes` with the key of the proposal, and one edge of
`<graph>_edges` for each link with the key `{proposal}-l{n}`. An edge draft writes
one edge with the key of the proposal. A row holds the draft's fields, a copy of
the evidence, and the stamp `_hades`: `basis` (`authored`), `source`
(`workspace`), `workspace`, `proposal`, `revision`, `proposed_by`, `revised_by`,
`revisers`,
`committed_by` and `committed_at`. The call names the revision that was read, and
each cited entry is compared with the copy kept with the draft. A second commit of
the same revision returns the same ids and `changed: false`. The rows are not
embedded, so a search does not find them.

**Retract** removes the rows that the commit wrote and no other. It is refused, and
nothing is removed, when a row no longer carries the proposal's stamp or when
another edge of any edge collection ends at one. A row that is gone already is
listed in `already_gone`. A repeat answers the ids that the retract removed.

Each statement of a committed note names in `proposed_by` who wrote the draft that
was committed: the last who changed it, else the proposer. The stamp's
`proposed_by` stays the first proposer. A proposal takes at most 16 revisers, and
a revise by one more is refused with `CONFLICT`.

A note with an edge that `kg_add_edge` made cannot be retracted, and its
workspace cannot be deleted, except after `db.delete` of that edge on the Unix
socket. No MCP tool removes such an edge. An edge that another proposal
committed goes with a retract of that proposal.

**Delete** runs in stages, each one bounded transaction: the entries, the
proposals, the events and then the workspace. A call that did not finish within
30 seconds returns `finished: false`, and the next `delete` of the workspace goes
on, under any request id. A workspace being deleted takes no other write,
`restore` included. A workspace with a committed proposal is not deleted.

**Accounts.** Each operation logs in to ArangoDB as the caller's user. Only the
Commit tier writes a graph row, and only a person's entry and the Unix socket hold
it. `propose` also makes the empty `notes` graph when it is missing.

### Workspace refusals

`ACCESS_DENIED`, checked in this order:

| Case | Message |
|------|---------|
| An agent's `delete`, `commit`, `decline` or `retract` | `workspace {op} is held for the credential that owns database '{database}'. This credential is an agent of '{user}'.` |
| A write or a decision by an entry with neither `arango_user` nor `agent_of` | `workspace writes are held for a credential with its own database account. This credential has none.` |
| A write on the Unix socket under `"session": "agent"` | `Agent session cannot invoke Workspace-tier command on this endpoint`, and `Commit-tier` for a decision |
| Another database than the caller's own | `'{command}' runs only in this client's own database '{own}'; '{name}' is not it` |
| A caller whose user holds no database | `this client holds no database, so '{command}' cannot run in '{name}'` |

Over MCP the last two are a second check. The endpoint refuses the call first, with
`database '{name}' is not held for this client (held: {own})` or
`this client holds no database`, and that applies to reads too.

`INVALID_PARAMS`. All but the last begin `invalid parameter '{param}': `. For an
entry of `add`, `{param}` is `entries[N].{field}`, with N counted from 0:

| Param | Message after the lead-in |
|-------|---------------------------|
| `request` | `one call holds at most 262144 bytes, got {n}` |
| `request_id` | `1 to 96 ASCII letters, digits, underscores or hyphens` |
| `label` | `at most 200 bytes` |
| `workspace` | `a workspace id is 16 hexadecimal characters` |
| `entry`, `entries[N].on` | `an entry id of workspace '{workspace}' is that id, a hyphen and a number` |
| `name` | `1 to 200 bytes` |
| `purpose` | `at most 2000 bytes` |
| `excerpt`, `note`, `text` | `at most 12000 bytes` |
| `text` | `a note holds some text` |
| `operation` (`rename`) | `rename changes a name, a purpose or both, and this call names neither` |
| `operation` (`change`) | `change names no field` |
| `excerpt`, `note`, `seen`, `text` (`change`) | `a {kind} holds no {field}` |
| `entries` | `1 to 100 entries in one call, got {n}` |
| `entries[N].target` | `'{target}' is not collection/key` |
| `entries[N].target` | `collection '{collection}' holds HADES's own records and no entry points into it` |
| `entries[N].target` | `the document key ".." was refused because it is a relative path segment`. Other endings: `it holds '?'`, `it holds '#'`, `it holds a backslash` |
| `entries[N].target` | `no row '{target}' in database '{database}'` |
| `entries[N].on` | `no live entry '{id}' in workspace '{workspace}'` |
| `limit` | The whole message is `limit must be 1..=500, got {limit}` |
| `proposal`, `after` | `a proposal id is a workspace id, -p and a number` |
| `after` | `no proposal '{id}' in database '{database}'` |
| `reason` | `at most 2000 bytes` |
| `draft` | `a draft holds at most 65536 bytes, got {n}` |
| `draft.graph` | the refusal of a graph that is not an authored graph of this database |
| `draft.label`, `draft.is[N].text` | `1 to 200 bytes`, `1 to 2000 bytes` |
| `draft.text` | `at most 12000 bytes` |
| `draft.is`, `draft.is_not` | `at most 20 statements` |
| `draft.is[N].entry` | `'{entry}' is not in this draft's evidence` |
| `draft.evidence` | `at most 10 entries, each named once` |
| `draft.evidence[N]` | `no live entry '{id}' in workspace '{workspace}'` |
| `draft.evidence` | `the evidence holds {n} bytes, and a proposal holds at most 131072` |
| `draft.links` | `at most 10 links` |
| `draft.from`, `draft.to`, `draft.links[N].to` | `expected collection/key`, `collection '{collection}' is not in graph '{graph}'`, `no row '{id}' in database '{database}'` |
| `draft.relation`, `draft.links[N].relation` | `1 to 64 ASCII letters, digits, underscores or hyphens` |
| `draft.links[N].text` | `at most 2000 bytes` |
| `draft.rationale` | `at most 2000 bytes`, `an inferred draft holds a rationale` |

The two MCP draft tools refuse a flat draft before dispatch, with `INVALID_PARAMS`:
`kind is node or edge, not '{kind}'`, `a draft of kind {kind} holds no {field}` or
`a draft of kind {kind}: missing field ...`.

`NOT_FOUND`:

- `document not found: hades_ws_workspaces/{id}`
- `document not found: hades_ws_entries/{id}`
- `document not found: hades_ws_proposals/{id}`

`CONFLICT`:

- `request_id '{id}' was used by this credential with a different payload`
- `workspace '{id}' is discarded and takes no write until it is restored`
- `workspace '{id}' is not discarded, and delete erases only a discarded workspace`
- `entry '{id}' was removed`
- `entry '{id}' is at revision {held}, not {revision}`
- `workspace '{id}' holds {live} live entries and one workspace holds at most 5000. This call adds {n}`
- `workspace '{id}' holds {n} pending proposals and one workspace holds at most 500`
- `workspace '{id}' is being deleted and takes no other write. Another delete of it continues where the last one stopped`
- `workspace '{id}' holds committed proposal '{proposal}', and delete erases no history behind rows in the graph`
- `proposal '{id}' is {status}, and {operation} takes a {wanted} proposal`
- `proposal '{id}' is at revision {held}, not {revision}`
- `proposal '{id}' names '{end}' in {field}, and this database no longer holds that row`
- `proposal '{id}' cites entry '{entry}', which {changed or was removed} after revision {n} was recorded`
- `row '{id}' exists already, and proposal '{proposal}' did not write it`
- `row '{id}' no longer carries the stamp of proposal '{proposal}', and retract removes only rows that do`
- `edge '{edge}' ends at '{row}', and retract removes no row that another edge ends at`
- `collection '{name}' is not a document collection, and the workspace store writes only document collections`

### What later steps build on

- A stored pointer always passes `key_segment`, and its collection passes `collection_segment`: both are asked when it is written, and no operation changes a pointer.
- When a pointer is written, its row existed and its collection's name starts with neither `_` nor `hades_`. Nothing checks it again, so the row can be gone later.
- An event's key is the hash of the credential's name and the request id, so in one database a request id names at most one event for a credential.
- `create` makes the four collections.
- An agent's calls log in to ArangoDB as its user's account. The tier check and the check on what an agent's credential writes are the only wall between an agent and its user's graph.

---

## Commands — Home map

The home map (g13 step 1) holds one row for each folder and each file of one
user's home folder, in that user's own database. A row says where something is
and what it looks like from outside. It holds no file content. Choices on the rows
say which files are read, and the endpoint keeps copies of chosen files on its own
disk, outside the database (g13 step 2). The collections come from
`config/schemas/home.yaml`, applied on the backend host. In a database without
them, the commands fail with `NOT_FOUND` and a message that starts with
`this database holds no home map collections`.

**Who reaches a map.** Only a network client with its own database account, and
an agent of one, and only in that account's one database. An agent reads the map and
the choices on it with `home.list`. It is refused `home.apply`, `home.choose`,
`home.put`, `home.ingest` and `home.forget` by its tier, and by the rule that its
credential writes only workspaces: the map is written, files are chosen, sent and
read, and readings are forgotten, with the person's credential. The access tier is
checked first, so a connection without provisioning gets the tier refusal for these
five, for a dry run too. The other refusals are `ACCESS_DENIED` too. None of them
reads the database or touches the disk:

| The connection | `home.list` | `home.apply`, `home.choose`, `home.put`, `home.ingest`, `home.forget` |
|----------------|-------------|--------------|
| No database account of its own, the local socket included | `the home map is held only for a client with its own database account, and this connection has none` | the same text |
| An account that holds no database | `this client holds no database, so 'home.list' cannot run in '{name}'` | the same text, with `'home.apply'` |
| An account, and the call runs against another database | `'home.list' runs only in this client's own database '{own}'; '{name}' is not it` | the same text, with `'home.apply'` |

The MCP endpoint finds the database of an account client before this check, and
refuses the last two cases there in its own words, which
[mcp-deployment.md](mcp-deployment.md) gives.

On a guided-reading endpoint those five are refused with `guided reading permits
proposals, not direct graph or ingestion writes`.

A field in `params` that is not listed below, or a value of another type, fails
the parse of the request, with the code `UNKNOWN_COMMAND`. For `home.put` the
message is one fixed text, because what was sent can be the content of a file. The
ops of a batch are read later and have refusals of their own.

### `home.list` (Agent)

One page of the stored map. It takes no lock and writes nothing.

| Param        | Type     | Default | Description |
|--------------|----------|---------|-------------|
| `folder`     | `string` | null    | A folder's key, `root` for the home folder. The page holds what is directly in it |
| `path`       | `string` | null    | A path below the home folder, `""` for the home folder itself. It costs one read for each part of the path. One call takes `folder` or `path`, not both |
| `below`      | `bool`   | false   | With a folder: everything below it, not only what is directly in it |
| `kind`       | `string` | null    | `folder` or `file` |
| `name`       | `string` | null    | A part of the name, letter case ignored. It is not a pattern |
| `ext`        | `string` | null    | The whole extension, letter case ignored. It is held in lower case without its dot, so `.md` finds nothing. Files only |
| `state`      | `string` | null    | `mapped`, `current`, `drifted` or `gone`. Files only |
| `date_field` | `string` | null    | `first_seen`, `mtime` or `gone_at`. A row without that date is left out. `mtime` gives files only |
| `from`       | `string` | null    | A time or the start of one, included. It bounds the date that `date_field` names |
| `to`         | `string` | null    | A time or the start of one, not included. It bounds the date that `date_field` names |
| `paths`      | `bool`   | true    | `false` leaves `path` out of every row and saves the queries that make it |
| `chosen`     | `bool`   | false   | `true` gives only the present files that a choice covers, each with `upload` (g13 step 2) |
| `limit`      | `u32`    | 1000    | Rows in a page, 1 to 2,000 |
| `cursor`     | `string` | null    | The `next` of the page before |

A call with neither `folder` nor `path` pages the whole map, with or without
`below`. The home folder's own row is in no page. Rows that are gone are listed
too, with `present` false. A `path` leads only through present rows. A `path`
that names a file gives that one row, whatever the filters say. Only `chosen`
still counts there: a file that no choice covers gives an empty page.

```jsonc
{
  "revision": 4,
  "rows": [
    {
      "_key": "5c0e7a21d9f64b8a93c1e4d6a8b02f75",
      "kind": "file",
      "parent": "3f8a1c5e9b2d4760a1c3e5f7092b4d68",
      "name": "my notes.md",
      "path": "café projects/my notes.md",
      "dev": "66306",
      "ino": "1835044",
      "first_seen": "2026-12-23T08:05:40.104233871Z",
      "present": true,
      "size": 2318,
      "mtime": "2026-12-24T10:11:12.123456789Z",
      "ext": "md",
      "route": "document",
      "state": "mapped",
      "link": false
    }
  ],
  "next": "files:5c0e7a21d9f64b8a93c1e4d6a8b02f75",
  "limits": {"batch_ops": 2000, "list_limit": 2000}
}
```

- `revision` and the rows of a page are read in one query, so they belong
  together. `path` is made by later queries and is not stored. All queries of
  one call read the same revision: when a batch comes in between, the page is
  read again, and after three tries the call gets `CONFLICT`, "the map changed
  each time this page was read". The same call can succeed later. A row whose path
  would pass 4,096 bytes, or whose chain of folders does not end at the home
  folder, has no `path`: one is stated only when it was followed all the way to
  the home folder.
- A path, a page of one folder, and the check of `home.apply` that every parent
  reaches the home folder and that no folder moves into itself, follow the
  `parent` of the rows. A page with `below` follows the edges of
  `home_contains_edges`. `home.apply` writes both in one transaction. Where they
  differ, after a write from elsewhere, `parent` is the one that says where a row
  is.
- A page with `below` walks everything below the folder, under a server memory
  limit of 256 MiB. Two such walks run at once in the daemon, for all clients
  together, and a third call is refused at once with `CONFLICT`. A walk over the
  memory limit fails with `QUERY_FAILED`. Measured in CI on ArangoDB 3.12, a walk
  over 100,000 rows passed under a limit of 32 MiB and was refused under 16 MiB.
  A home of a million rows was not measured. A page whose reading fails part way is
  an error too, and gives no rows. `below` on the home folder is no walk: it
  pages the whole map.
- `rows` holds folders first and then files, each in the order of their keys. A
  row is the stored row with `kind` and `path` added, and without `entry`, `_id`
  and `_rev`.
- `next` is null on the last page. A page also ends before its rows pass 1 MiB,
  so it can hold fewer rows than `limit` while `next` is set. The first row is
  always in the page.
- `limits` are the most ops of one `home.apply` batch and the largest `limit`. For a
  client whose chosen files are kept, `max_file` is the largest file in bytes that
  `home.put` takes.
- With `chosen: true` each row also has `upload`, which says what `home.put` would
  do with the file:

  | `upload`    | Meaning |
  |-------------|---------|
  | `kept`      | A copy is held of the size and the `mtime` that the map shows |
  | `wanted`    | No copy of what the map shows is held |
  | `not_taken` | The file is chosen and never uploaded. `why` holds the reason |

  `why` is on no other row. It is `link` for a link, `media` for sound and video,
  and `unrouted` for a file that no ingest pipeline claims. In a repository, a file
  of up to 1 MiB is taken although no pipeline claims it.
- The choices are applied after a page is read. So a page with `chosen` can hold
  few rows or none while `next` is set.

Before the first batch, a call with neither `folder` nor `path`, and one with
`folder: "root"` or `path: ""`, gives an empty page at revision 0.

| Refused | Code | Message |
|---------|------|---------|
| A `limit` outside 1 to 2,000 | `INVALID_PARAMS` | `limit must be 1..=2000, got {limit}` |
| `folder` and `path` in one call | `INVALID_PARAMS` | `invalid parameter 'path': folder and path name the same thing and one call takes one of them` |
| An unknown `kind`, `state` or `date_field` | `INVALID_PARAMS` | `invalid parameter '{name}': {name} is one of {values}` |
| `from` or `to` without `date_field` | `INVALID_PARAMS` | `invalid parameter '{name}': {name} bounds the date that date_field names, and this call names none` |
| A `cursor` of another shape | `INVALID_PARAMS` | `invalid parameter 'cursor': the cursor is not one this operation returned` |
| A `folder` that names no folder | `NOT_FOUND` | `node not found: home_folders/{folder}` |
| A `path` that names no present row | `NOT_FOUND` | `node not found: home map row at path '{path}'` |
| A `path` of more than 4,096 bytes | `INVALID_PARAMS` | `invalid parameter 'path': a path holds at most 4096 bytes` |
| A `folder` of more than 32 bytes | `INVALID_PARAMS` | `invalid parameter 'folder': the key of a folder holds at most 32 bytes` |
| A `name` of more than 255 bytes | `INVALID_PARAMS` | `invalid parameter 'name': a name holds at most 255 bytes` |
| An `ext` of more than 379 bytes, the longest one a name can give in lower case | `INVALID_PARAMS` | `invalid parameter 'ext': an extension holds at most 379 bytes` |
| `from` or `to` of more than 30 bytes | `INVALID_PARAMS` | `invalid parameter '{name}': a time holds at most 30 bytes` |
| A page with `below` while two walks run | `CONFLICT` | `two walks below a folder are running, and no more than two run at once` |
| The map changed under each of three readings of the page, its paths included | `CONFLICT` | `the map changed each time this page was read` |
| `chosen` with `kind: "folder"` | `INVALID_PARAMS` | `invalid parameter 'chosen': chosen is about files` |
| `chosen`, and the map changed under each of three readings of the page, the folders above the files included | `CONFLICT` | `the map changed each time this page was read` |
| `chosen`, and a stored choice breaks the rules of `home.choose` | `SERVICE_ERROR` | `service error: home_choices holds a row that home_choose does not write: {key}` |

### `home.apply` (Provisioning)

Apply one batch of changes to the map, all of it or none. The batch runs in one
transaction that holds the three collections of the map exclusively.

| Param      | Type    | Default  | Description |
|------------|---------|----------|-------------|
| `revision` | `u64`   | required | The map revision this batch was made against, 0 before the first batch |
| `ops`      | `array` | required | At most 2,000 ops, applied in order. Each op sees what the earlier ones did |

The name of the client is taken from the connection and stored as `applied_by`.
A `caller` in `params` is a field that is not listed, so it is refused.

| `op`     | Other fields | What it does |
|----------|--------------|--------------|
| `add`    | `key`, `parent`, `name`, `node` | Makes a row in the folder `parent`. A key that is already in the map at that place with that kind changes nothing, also when its row is gone: the row stays gone |
| `move`   | `key`, `parent`, `name` | Gives a present row another folder, another name or both. The key stays, and what is below a folder moves with it. The place it already has changes nothing |
| `change` | `key`, `node` | Replaces what was seen of a present row. The values it already has change nothing |
| `gone`   | `key`, `reason` | Takes a row off the map or marks it gone, as below. An unknown key, and a row that is gone already, change nothing. `reason` can be left out. It is `private` or `closed` when the user's own settings take the row off, and then the row and all that was read from it go |
| `back`   | `key`, `node`, `parent`, `name` | Returns a gone row to the place that `parent` and `name` give. Both can be left out, and then it returns to its last place. The key stays, and with it what was read from the file. A present row at that place changes nothing |

`key` is 32 characters of `0-9` and `a-f`, chosen by the client. `parent` is a
folder's key, or `root` for the home folder.

`node` is one of two shapes, told apart by `kind`:

| `kind`   | Fields |
|----------|--------|
| `folder` | `dev`, `ino`, `repo`, and optionally `btime` and `closed` |
| `file`   | `dev`, `ino`, `size`, `mtime`, `link`, and optionally `btime` |

- `dev` and `ino` are text of 1 to 20 digits. `size` is a whole number of 0 or
  more. `repo` and `link` are `true` or `false`.
- A time has the shape `2026-12-24T10:11:12.123456789Z`.
- `closed` says why nothing was read inside a folder: `hidden`, `skip_dir`,
  `ignored`, `other_filesystem`, `unreadable` or `settings`. A folder without
  `closed` is open.
- An op holds no `null`: a field with no value is absent, in ops, stored rows
  and list rows. A `null` sent for `btime` or `closed` is read as absent, and one
  sent for any other field is refused. A `change` or a `back` without `btime` or `closed` takes that
  value off the row.

What follows from an op:

- A file's `ext` and `route` follow its name and its `link` flag. A `move` that
  renames a file and a `change` that flips `link` write them again on that one
  row. The `route` of a link is `unrouted`.
- A new file has the `state` `mapped`: nothing was read from it. A `change` of
  `size` or `mtime` turns `current` into `drifted`. `gone` sets `gone`, and
  `back` turns `gone` into `drifted`. These commands never set `current`.
- `gone` removes the row of a `mapped` file, and of a folder that no row names
  as its parent. Another row is kept with `present` false and `gone_at`, and its
  place is free for another row.
- A `gone` op also removes the kept copy of its file, after the batch is stored,
  unless the row is kept and a choice still covers it (g13 step 2). When not all
  could be removed in time, the batch stands and the reply also has `"copies_left":
  true`. The daemon then tries again in the background, up to five times within
  about seven hours, and after its next start.
- A `gone` op with a `reason` removes the row in every state, also one that was gone
  already, so its name is in the database no more. A folder must hold no rows at all
  then, so what is below it goes first, the rows that are gone too. After the batch is
  stored, the copy of the file goes whatever the choices say, and so does what was read
  from it: the document or code row with its chunks, vectors, pictures, symbols and
  code relations, and the edge that led to it (g13 step 3). An op without a reason
  keeps what was read. The daemon cannot tell a deleted file from one that was made
  private, so the caller says it.
- A link that a person or an agent made to such a reading does not hold it back. The
  link stays with its other end, its note and its time, and is counted. A key of a code
  row or a symbol holds readable parts of the file's path, so that end gets a new key,
  `removed_` with 32 random hex characters, which leads to nothing. Several links to one
  row keep one common end. The same is done in workspaces, their proposals and their
  history, and in saved guided readings. A link whose own key was made from that end, as
  `hades link` makes it, gets a new key too. An event that was changed for it has
  `names_removed: true`, and the hashes of its log are made again from there, so a hash
  noted before then no longer matches. What somebody wrote in free text, for example in
  a note, can still name the file: the daemon cannot know that.

A batch with a reason has `withheld` in its reply:

```json
{"revision": 5, "applied": {"gone": 3}, "unchanged": 0, "withheld": {"rows": 4, "readings": 2, "links_cut": 1}}
```

`rows` counts all rows that went for a reason. `applied.gone` counts of them those
that were on the map until now. `readings` counts the files whose reading is out, and
`links_cut` the links that ended there. When not everything could be removed in time,
or a read of the user's files runs, the batch stands and the reply also has
`"readings_left": true`. The rest has its mark in the database. It is removed at the
end of that read, at the start of the next one, and by the tries for `copies_left`.
The text of all files goes first, and then the names. When a name could not be taken
out of a row that somebody wrote, the reply has `"names_left": true`, and it is tried
again in the same way. One history of a workspace or a saved reading is rewritten in one
transaction of at most 32 MiB of changes and 60 seconds. A longer one is left as it was,
keeps the name, and is reported so each time.
Those tries also remove what a cut off first read had stored of a file that is gone
since, once no read runs.

```json
{"revision": 4, "applied": {"add": 1, "move": 1, "change": 1, "gone": 1, "back": 1}, "unchanged": 0}
```

`applied` counts the ops that changed something, and `unchanged` the ops that had
nothing to do. The revision goes up by one whenever at least one op of the batch
was applied, also when the ops cancel out. The first batch on a database makes
the home folder's row, so it gives revision 1 even with no ops. A later batch in
which every op was unchanged leaves the revision as it is.

An op that gives a row a place needs a parent that reaches the home folder within
4,096 folders, the parent itself counted. This is checked with the ops before it
applied. A chain that is longer, that is broken, or that runs in a ring is
refused, so no batch can hide a ring behind a long chain. A path of 4,096 bytes
holds at most 2,047 folders. A move of a folder under a deep parent can leave rows
deeper than 4,096 folders, and then `home.list` gives such a row no `path`, and
nothing can be added, moved or returned below folder 4,096 of that chain.

A batch that adds, moves or returns a row passes at most 524,288 folders on the
ways up from the folders it names, as the subject of an op or as a parent, and
from those that a `back` returns to. A folder that the batch names is not counted,
and one that several ways share counts about once. A full batch on folders up to
131 deep is always inside that, and so is any batch on a map of up to 460,000
folders.

A refused batch has written nothing. Its message ends with `Nothing was applied`.
A text that is longer than its rule allows is refused before the database is
read. The revision is compared before the other rules of the single ops are
checked:

| Refused | Code | Message |
|---------|------|---------|
| The map is at another revision | `CONFLICT` | `the map is at revision {held} and this batch was made against revision {revision}. Nothing was applied` |
| Two other batches are being applied | `CONFLICT` | `at most 2 batches are applied at once, and no turn came free within 5 seconds. Nothing was applied` |
| Too many ops | `INVALID_PARAMS` | `invalid parameter 'ops': a batch holds at most 2000 ops and this one holds {count}. Nothing was applied` |
| An op of another shape, for example with a field that is not listed | `INVALID_PARAMS` | `invalid parameter 'ops': op {i}: {what is wrong}. Nothing was applied` |
| Too many folders on the ways up | `INVALID_PARAMS` | `invalid parameter 'ops': the ways from the parents of this batch to the home folder pass more than 524288 folders. Nothing was applied` |
| An op that breaks a rule of the map | `INVALID_PARAMS` | `invalid parameter 'ops': op {i} ({op}): {reason}. Nothing was applied` |

`{i}` counts from 0 and names the first op that was refused. The reasons are:

| Ops | `{reason}` |
|-----|------------|
| all | `the key is not 32 lowercase hex characters` |
| `add`, `move`, `back` | `a name is 1 to 255 bytes, is not '.' or '..', and holds no slash and no null byte` |
| `add`, `change`, `back` | `dev and ino are 1 to 20 digits` |
| `add`, `change`, `back` | `a time has the shape 2026-12-24T10:11:12.123456789Z` |
| `add`, `change`, `back` | `closed is one of hidden, skip_dir, ignored, other_filesystem, unreadable, settings` |
| `add` | `key {key} is already in the map at another place`, also for a key held there as the other kind |
| `add`, `move`, `back` | `the key of a parent holds at most 32 bytes` |
| `add`, `move`, `back` | `parent {parent} is not an open folder in the map` |
| `add`, `move`, `back` | `parent {parent} does not reach the home folder within 4096 folders` |
| `add`, `move`, `back` | `'{name}' is already in folder {parent} as {other}` |
| `move`, `change`, `back` | `key {key} is not in the map` |
| `back` | `a back holds both parent and name, or neither` |
| `back` | `key {key} is present at another place` |
| `move`, `change` | `key {key} is gone from the home folder` |
| `move` | `a folder cannot move into itself` |
| `change`, `back` | `key {key} is a folder` or `key {key} is a file`, when `node` is the other kind |
| `gone`, and `change` that closes a folder | `folder {key} still holds present rows` |
| `gone` with a `reason` | `folder {key} still holds rows` |

At most two batches are applied at once in the daemon, for all clients and all
databases together. A call takes its turn once it has the locks of its database,
so calls on one database use one turn between them. A third call, on another
database, waits up to 5 seconds for a turn and is refused with `CONFLICT` when
none comes free. It holds the locks of its own database while it waits. Another
`home.apply` call on that database waits for them meanwhile, and gets
`QUERY_FAILED` when it cannot get them within 5 seconds. `home.list` takes no
locks and is not held up. The number of the ops and the shape of each are checked
before any wait.

A call holds at most 128 MiB of the daemon's memory for its batch while it has its
turn, beside its request, so the two calls with a turn hold at most 256 MiB for
their batches. Both numbers hold for a map whose rows are as `home.apply` stores
them, and not for a document of another shape that an admin stored by hand. Every
other call holds its request while it waits, and a request is at most 16 MiB as
sent and takes more than that once it is read. A query that is still running when
a batch reaches its time limit can hold up to 40 MiB more, for about 30 seconds at
most.

Of two batches made against one revision, only the first is applied. The second
waits for the locks and then gets `CONFLICT`. A call that cannot get the locks
within 5 seconds gets a database error (`QUERY_FAILED`), not `CONFLICT`, and has
written nothing.

Two failures leave the outcome of a batch unknown. One is a database error that
holds `transaction commit outcome uncertain`. The other is `INTERNAL` with
`request timed out`, when the commit was already sent. The `revision` of a
`home.list` page shows whether the map moved on.

### `home.choose` (Provisioning)

Set and remove the choices of what is read, all of them or none, and list the
choices held (g13 step 2). A call with neither `set` nor `remove` changes nothing.

| Param    | Type    | Default | Description |
|----------|---------|---------|-------------|
| `set`    | `array` | `[]`    | Choices to store: `{"node", "rule", "patterns"}`. A choice replaces the one of the same node and rule |
| `remove` | `array` | `[]`    | Choices to remove: `{"node", "rule"}`. Without `rule`, both choices of the node. One that is not held changes nothing |

`node` is the key of a folder or a file, or `root` for the home folder. `rule` is
`include` or `exclude`. `patterns` may be left out, and only a choice on a folder
holds any. One call holds at most 100 entries in both lists together, and what it
removes goes before what it sets. The name of the client is taken from the
connection and stored as `set_by`.

**Which files are chosen.** The nearest place at or above a file that has something
to say about its name decides:

- An `exclude` that applies there takes the file out, also when an `include` stands
  at the same place.
- Otherwise an `include` there decides alone: the file is chosen when it applies,
  and not chosen when it does not.
- An `exclude` that does not apply says nothing, and the next place above is asked.
- A file for which no place decides is not chosen.

A choice without patterns applies to every name. One with patterns applies to a name
that matches one of them: `*` is any run of characters, `?` is one character, and
letter case is ignored.

```json
{
  "choices": [
    {
      "node": "3f8a1c5e9b2d4760a1c3e5f7092b4d68",
      "rule": "include",
      "patterns": ["*.pdf", "*.md"],
      "kind": "folder",
      "path": "café projects",
      "present": true,
      "set_at": "2026-12-24T10:11:12.123456789Z"
    }
  ],
  "more": false
}
```

`choices` is in the order of `node` and then `rule`. An entry has no `path` where
`home.list` would give the row none. `more` is true when the list was cut because it
passes 1 MiB. A choice whose row has left the map covers nothing. It is not listed,
and the next call that changes something drops it.

This command removes no kept copy. The copy of a file that is no longer chosen is
removed later: by a sweep of `home.put`, by a `gone` op of `home.apply`, by the next
`home.ingest`, or by the comparison that the daemon makes after each start. So is the
copy of a chosen file that is no longer taken, for example because it was renamed to
another extension. An unfinished upload of the same file goes with it, and goes as
well when there is no finished copy yet.

A refusal has the code `INVALID_PARAMS` and the message `invalid parameter '{list}':
{reason}. Nothing was changed`, where `{list}` is `set` or `remove`:

| `{list}` | `{reason}` |
|----------|------------|
| `set`, for both lists | `one call holds at most 100 choices and this one holds {count}` |
| both  | `a node is a row key of the home map, or root` |
| `set` | `one choice holds at most 16 patterns` |
| `set` | `a pattern is 1 to 64 bytes and holds no slash and no control character` |
| `set` | `node {node} is set twice with one rule` |
| `set` | `node {node} is not a present row of the home map` |
| `set` | `a choice on a file holds no patterns` |
| `set` | `folder {node} is closed, and the map holds nothing inside it` |
| `set` | `one map holds at most 500 choices and this one would hold {held}` |

A stored choice that breaks these rules gives `SERVICE_ERROR`, as for `home.list`
with `chosen`. The list is read after the change is stored. When only that fails, the
message starts with `the choices were changed as asked, and only the list of them
could not be read`. The locks, and the two failures that leave the outcome unknown,
are as for `home.apply`.

### `home.put` (Provisioning)

Take one part of a chosen file, or say whether its copy is held (g13 step 2). The
params have no field for a path or a folder. The folder of the copies comes from the
connection, and a file is named by the key of its row.

| Param    | Type     | Default  | Description |
|----------|----------|----------|-------------|
| `key`    | `string` | required | The key of the file's row |
| `sha256` | `string` | required | The SHA-256 of the whole file, 64 lowercase hex characters |
| `size`   | `u64`    | required | The size of the whole file, as the map holds it |
| `mtime`  | `string` | required | The time of the file, as the map holds it |
| `offset` | `u64`    | 0        | Where `data` starts in the file. Only together with `data` |
| `data`   | `string` | null     | One part of the file in base64 with padding, 1 byte to 8 MiB before encoding |

**Without `data`** the call asks for the copy. It is held when the bytes under that
key have that size and hash. When they do not, and another copy of the same user has
them, they are copied from it and nothing has to be sent. An empty file is written by
this call.

**With `data`** the parts are sent in order, each at the `offset` where the one
before ended. A part at 0 starts the upload over. With the last part the endpoint
hashes the whole file, and puts it in place of the copy held before only when the hash
is the one named. Until then that copy stays.

```json
{"key": "5c0e7a21d9f64b8a93c1e4d6a8b02f75", "held": true, "received": 5, "part_bytes": 8388608}
```

- `held` says whether the whole copy is in place.
- `received` is how many bytes of the file have arrived: `size` when it is held, and
  0 after a call without `data` when it is not.
- `part_bytes` is the largest part, before encoding.

One copy is held for each file. The row then has `content_hash`, `hashed_size`,
`hashed_mtime` and `kept_at`. Its `state` does not change, because nothing was read.
`kept_at` says that the copy was put in place, and not that it was looked at since.
After each start the daemon compares the rows with the folder. It takes `kept_at` off a
row whose copy is not there with its size, and the file is `wanted` again.

When the first part finds no room, copies that no choice covers are removed for up to
10 seconds, with unfinished uploads older than one hour, and the part is tried once
more.

A value of the right type and the wrong shape gives `INVALID_PARAMS`, and the message
does not repeat it. A file that is not taken gives `UPLOAD_REFUSED`. The message
starts with one of these reasons, then `: `. None of them names the folder on the
backend:

| Reason          | Meaning |
|-----------------|---------|
| `off`           | This endpoint keeps no copies |
| `not_mapped`    | No file with this key is in the map |
| `gone`          | The file is gone from the home folder, as the map has it |
| `not_chosen`    | No choice covers the file |
| `not_taken`     | The file is chosen and never uploaded. The message ends with `(link)`, `(media)` or `(unrouted)`, as `why` in `home.list` |
| `too_large`     | `size` is over the endpoint's limit for one file |
| `changed`       | The map holds another size or time for the file, or its row changed while the file was sent |
| `out_of_order`  | The part does not start where the upload ends. The message says how many bytes are there |
| `hash_mismatch` | The bytes received do not hash to `sha256`. They are not taken as the copy |
| `quota`         | The user's copies are at the most bytes or the most files held for one user |
| `no_space`      | The disk is at the reserve that the endpoint keeps free |
| `busy`          | Another upload of the same user was still being written after 10 seconds, or two calls of that user waited already |
| `unavailable`   | The user's folder on the backend is not usable. The daemon's log has the cause |

Whether the file is chosen is checked before the disk is touched, and again when the
call has the folder to itself. A call refused by the first check makes no folder and
writes nothing.

A call can also fail with `CONFLICT`, when the map changed under each of three readings
of the folders above the file, and with `SERVICE_ERROR`, when a stored choice breaks
the rules of `home.choose`.

### `home.ingest` (Provisioning)

Start a read of the chosen files whose copies are held, or count them (g13 step 3).
The text of the documents and of the code goes into this client's own database,
under keys of the home map. So a file that is moved or renamed keeps its reading.

| Param        | Type       | Default | Description |
|--------------|------------|---------|-------------|
| `dry_run`    | `bool`     | false   | Count, and start and change nothing |
| `older_than` | `string`   | null    | A time. A reading that was made before it is made again |
| `files`      | `string[]` | null    | 1 to 20 row keys of `home_files`, each once. The job reads these and no other file |

The reply is that of `ingest.start`, with `job_id`, `status` and `database`, and
`ingest.status` reports the job. A dry run answers `{dry_run, database, counts}`.
`counts` holds `chosen`, `current`, `documents`, `code_files` and `code_roots` (what
waits), `needs_bytes`, `not_taken`, `cannot_read`, `left`, `unrouted` by extension, and
`complete`, which is false when the time ran out before the whole map was looked at.
One job reads at most 20,000 files.

With `files` the reply also has `not_read`, a list of `{key, reason}`. When no file is
left to read, no job starts: `job_id` is `null` and `status` is `nothing_to_read`. The
reasons:

| `reason`      | Meaning |
|---------------|---------|
| `not_mapped`  | no file with this key is in the map. A key of another user's map gives the same answer |
| `gone`        | the file is gone from the home folder |
| `not_chosen`  | no choice covers it |
| `not_taken`   | it is chosen, and no upload takes it, for example a link or a file that is too large |
| `unrouted`    | nothing here reads such a file |
| `needs_bytes` | the backend holds no copy of the file as the map has it. An upload brings it |
| `current`     | it is read already |

A file that could not be read is tried again when its bytes change, when `files` names
it, or when `older_than` is later than the failure. Until then it counts under
`cannot_read` and not under what waits, so it holds up neither its project nor another
file, and each read names it under `failed`. When the cause was a service or a database
that was away, or the time ran out, nothing is noted and the next read tries again. When
the cause is in doubt, it is tried again after a day.

The `reason` `stopped` means that the reading process itself ended while it was at this
file, for example for lack of memory. When it ended while it made the links between the
files of a project, all waiting files of that project have this reason, and the project
is tried again after a day. When a read was stopped from outside twice at one file, that
file is tried again after a day too. When it was at several files at once, the next read
takes each of them alone, and only the one that ends it again is named.

The job row of a read holds no text of its process, because such a text can name a file.
`detail` has the exit status and fixed sentences. The daemon's log has the job, the exit
code and the signal, and no more.

A read without `files` first removes the copies of files that are no longer chosen.
What was read from them stays.

`READ_REFUSED` has these reasons:

| Reason        | Meaning |
|---------------|---------|
| `off`         | the endpoint keeps no copies of chosen files |
| `model_bound` | the database is bound to a model profile and holds no home map |
| `busy`        | a read of this user's files is running, or the backend runs as many jobs as it takes |
| `unavailable` | this user's folder on the backend is not usable |

When a read is cut off, or a file changes meanwhile:

| What happens | What is left | What the next read does |
| --- | --- | --- |
| The job dies by itself at one file, for example for lack of memory | The old reading, and a mark at the file | Names the file with the reason `stopped`, and reads the others |
| The job is stopped during a document | The old reading, or the new one without its hash. The store is one transaction | Reads it, or records it by its hash with nothing embedded |
| The job is stopped during a code project | Whole files. No file of it is marked as read | Runs the project again. Unchanged files are skipped by hash |
| The daemon dies | The job runs on under its lock, or dies with it. Its row says `running` | Closes the row and removes the job's names for the copies |
| A new upload during the read | The job goes on with the old bytes, and the state is `drifted` | Reads the new bytes |
| The file is edited at home and not mapped yet | `current`, for the bytes that the map knows | The next map run makes it `drifted` |
| The file leaves the map during the read | No reading, and a failed file `left_map` | Nothing |
| The choice is taken back during the read | The reading, and the copy until the next read | Removes the copy. The reading stays |

### `home.forget` (Provisioning)

Remove what was read from files that are gone from the home folder, or that no choice
covers (g13 step 3). Nothing else does: a file that is deleted, or moved to where the
map does not look, keeps its text in the graph until this call. A chosen file is never
touched, and no param names a file.

| Param        | Type     | Default | Description |
|--------------|----------|---------|-------------|
| `dry_run`    | `bool`   | false   | List the readings, and remove nothing |
| `with_links` | `bool`   | false   | Also remove a reading that authored links end at |
| `gone_only`  | `bool`   | false   | Only files that are gone, and not those that are only not chosen |
| `cursor`     | `string` | null    | The `next` of the call before |

```json
{
  "dry_run": true,
  "removed": 0,
  "kept_for_links": 1,
  "next": null,
  "readings": [
    {
      "file": "e91b4d7a06c352f8b4a9d1c70e8f2a36",
      "reading": "documents/e91b4d7a06c352f8b4a9d1c70e8f2a36",
      "name": "a.pdf",
      "why": "gone",
      "links": {"notes_edges": 2},
      "done": false
    }
  ]
}
```

`why` is `gone` or `not_chosen`. `links` counts the links that somebody made to the
reading or to a part of it, by collection. Without `with_links` such a reading stays.
The links themselves are never removed. Once their reading is gone they lead to
nothing, and that end loses the name of the file, as for a `gone` op with a reason. When
that could not be done everywhere, the reply has `"names_left": true`, and the file is
listed again by the next call. One call handles at most 50 readings and starts none after 30 seconds. `next` is
set while more may follow, also after fewer than 50.

With its reading, a gone file leaves the map, and so does each gone folder that then
holds nothing. That raises the map's `revision`. A present file stays with the state
`mapped`. The call holds the lock of a read, so it is refused with `READ_REFUSED` and
`busy` while one runs. Its other reasons are `off` and `unavailable`. The choices are
looked at again right before each file. A choice that comes in the moment after that is
too late for the reading, and the next read makes it again.

### What the map stores

| Collection            | One row for |
|-----------------------|-------------|
| `home_folders`        | each folder, and the home folder itself under the key `root` |
| `home_files`          | each file, links included |
| `home_contains_edges` | each folder or file, under the same key: the edge from its folder to it |
| `home_reading_edges`  | each file that was read, under the key of its row: the edge from it to its row in `documents` or `codebase_files`, with `hash`, `read_at` and `job`, and `failed`, `trying` or `lost` after a read that did not go well |
| `home_choices`        | each choice, under the key `<node>-<rule>`, with `node`, `rule`, `patterns`, `set_at` and `set_by` |

The fields of a folder or file row:

| Field        | On | Holds |
|--------------|----|-------|
| `_key`       | all | the key from the `add`, or `root` |
| `parent`     | all but `root` | the key of the folder it is in |
| `name`       | all | its name, `""` for `root` |
| `entry`      | present rows, but not `root` | `<parent>/<name>`, by which a place is looked up. `home.list` leaves it out |
| `present`    | all | whether it was there when last seen |
| `first_seen` | all | the time of the batch that made the row |
| `gone_at`    | gone rows | the time of the batch that marked it gone |
| `dev`, `ino`, `btime` | all but `root` | as sent in `node`; `btime` only when sent |
| `closed`, `repo` | folders, but not `root` | as sent in `node`; `closed` only when sent |
| `size`, `mtime`, `link` | files | as sent in `node` |
| `ext`        | files | the extension of the name in lower case without its dot, `""` when there is none |
| `route`      | files | the ingest pipeline its name selects: `code`, `document` or `unrouted` |
| `state`      | files | `mapped`, `current`, `drifted` or `gone` |
| `content_hash`, `hashed_size`, `hashed_mtime` | files that were uploaded | the `sha256`, `size` and `mtime` of the last `home.put` that answered `held: true`. They stay when the copy is removed |
| `kept_at`    | files with a kept copy | the time of that answer. It is taken off before the copy is replaced or removed |
| `revision`, `applied_at`, `applied_by` | `root` | the map revision, and the time and client of the last batch that raised it |

A field that these commands do not know, such as one that a reading of the file
adds, stays on the row when an op changes it, and `home.list` shows it.

---

## Commands — Conversations

A client with its own database account can hold its own conversations with an agent in
its database (g16). The front end reads them on the person's machine, takes secrets and
private paths out there, and sends the rest in parts. The backend stores what it gets. It
does not look for secrets.

Both commands need the collections of `config/schemas/home.yaml`. They are refused to
every other connection with `ACCESS_DENIED` and `conversations are held only for a client
with its own database account, and this connection has none`. An agent of the client is
refused by its tier. It finds the stored parts with `db.query`.

A call that does not parse is refused with `UNKNOWN_COMMAND`. For `conversation.put` the
message is one fixed text, because what was sent can be the text of a conversation.

### `conversation.put` (Provisioning)

Store one part, or ask whether it is held.

| Param          | Type     | Default | Description |
|----------------|----------|---------|-------------|
| `conversation` | `string` | required | The key of the conversation, 32 lowercase hexadecimal characters |
| `part`         | `string` | required | `t0001` and on for the talk, `h0001` and on for reports of helper agents. 4 to 6 digits |
| `sha256`       | `string` | required | The SHA-256 of `body` as JSON with sorted keys and no spaces |
| `body`         | `object` | null    | The part. Without it, the call asks |

```json
{
  "conversation": "5d41402abc4b2a76b9719d911017c592",
  "part": "t0001",
  "sha256": "77a8672fb434db2c4ed90ba9515a4a929820d37667a9a6866d0543db2bab4d27",
  "body": {
    "title": "Why the reader keeps a map",
    "project": "demo",
    "branch": "feat/reader",
    "started_at": "2026-12-24T10:11:12.123000000Z",
    "ended_at": "2026-12-24T10:15:00.000000000Z",
    "speaker": "talk",
    "text": "Person, 2026-12-24 10:11:\nWhy do we keep a map?\n\nClaude, 2026-12-24 10:15:\nSo that a renamed file keeps its links.",
    "files": [
      {
        "key": "3f8a1c5e9b2d4760a1c3e5f7092b4d68",
        "how": "changed",
        "count": 2,
        "last_at": "2026-12-24T10:14:00.000000000Z"
      }
    ],
    "pulls": [
      {
        "repository": "example/demo",
        "number": 7
      }
    ]
  }
}
```

`speaker` is `talk` or `helper`. `how` is `changed` or `read`. `branch` can be left out.
`project` is a name and no path. A `body` holds at most 512 KiB in the JSON form that
is hashed, and at most 1,000 links. A name in it holds at most 1,024 bytes.

```json
{"held": false, "stored": true, "chunks": 1, "links": 2, "not_on_map": 0}
```

`held` is true when a part of this name with this hash is stored. Then nothing is
written, with a `body` too. Otherwise the part replaces the one with the same name, with
its passages, vectors and links, in one transaction. A link to a file that is not in the
home map is left out and counted in `not_on_map`. When the embedder does not answer, the
call fails and the old part stays.

A stored part is a row of `documents` with `kind` `conversation`. A hit of `db.query` in
such a row also has `kind`, `speaker`, `project`, `conversation`, `part`, `started_at` and
`ended_at`. It is a record of what was said on that date, and may be out of date.

### `conversation.forget` (Provisioning)

Remove a conversation, or some of its parts. This is final.

| Param          | Type       | Default | Description |
|----------------|------------|---------|-------------|
| `conversation` | `string`   | required | The key of the conversation |
| `parts`        | `string[]` | null    | 1 to 1,000 names of parts. Without it, the whole conversation |
| `dry_run`      | `bool`     | false   | Say what would go, and remove nothing |
| `mark`         | `string`   | null    | `keep` or `lift`, only without `parts`. See below |

A mark is a row of `conversation_forgotten` that holds the key of a conversation and
nothing else. `conversation.put` refuses a marked conversation with
`CONVERSATION_FORGOTTEN`.

- `keep` is the person's forget. The transaction that removes the last part writes the
  mark, also when no part was stored.
- `lift` removes the mark and no part. The person's client sends it for
  `conversations --again`.
- Without `mark` the marks stay as they are. A removal that the settings ask for is sent
  so, and leaves no id behind.

```json
{
  "conversation": "5d41402abc4b2a76b9719d911017c592",
  "parts": 2,
  "keys": [
    "h0001",
    "t0002"
  ],
  "links": {
    "kg_demo_edges": 1
  },
  "removed": false,
  "forgotten": false
}
```

`forgotten` says whether the conversation is marked after the call, also for one that
names parts. A dry run says what is there now. A database from before the marks has no collection for them: it
removes as before, `mark` changes nothing and `forgotten` is false, until the schema file
is applied. A backend from before the marks refuses a call with `mark`.

`parts` counts what was found and `keys` names it. A part that is not stored is no error.
`links` counts by collection the links that somebody made to those parts. These links stay
and then lead to nothing. The parts go in groups of 50, each in one transaction, so a call
that is cut off leaves whole parts.

`conversation.put` and `conversation.forget` answer `CONFLICT` when another call was
quicker: a lock that was not free in time, or a write conflict (ArangoDB errors 18 and
1200). The same call again does it.

## Commands — Schema

Runtime ontology management. Schema definitions are stored per-database
in the `hades_schema` collection.

### `db.schema.init` (Provisioning)

Seed the `hades_schema` collection of a database that has none. A missing or
empty collection is created and seeded; a collection that already holds
documents is refused with `CONFLICT` rather than truncated (#193). On a
provisioned network transport, the target database must match a provisioning
prefix.

| Param   | Type     | Default  | Description                                     |
|---------|----------|----------|-------------------------------------------------|
| `seed`  | `string` | required | `"empty"` (metadata only, no edge definitions); the only seed accepted today |
| `force` | `bool`   | `false`  | Refused on every daemon transport. Replacing a populated schema is done on the host with `hades db schema init --force` |

### `db.schema.list` (Internal)

List all edge definitions and named graphs in the schema.

**Params:** `{}` (none)

### `db.schema.show` (Internal)

Show edge definition(s) or named graph by name. Returns all matching
edge definitions when multiple share a name but differ in `source_field`
(a single edge collection can be the materialization target of more
than one source field).

| Param  | Type     | Default  | Description                              |
|--------|----------|----------|------------------------------------------|
| `name` | `string` | required | Edge definition or named graph name      |

### `db.schema.version` (Internal)

Show schema metadata: version, checksum, relation count, feature dimension.

**Params:** `{}` (none)

---

## Commands — Embedding

### `embed.text` (Agent)

Generate embedding for a text string with the Jina V4 embedder (HTTP).

| Param  | Type     | Default  | Description   |
|--------|----------|----------|---------------|
| `text` | `string` | required | Text to embed |

### `graph_embed.embed` (Agent)

Look up pre-computed structural embedding for a node.

| Param     | Type     | Default  | Description                   |
|-----------|----------|----------|-------------------------------|
| `node_id` | `string` | required | Node `_id` (`collection/key`) |

### `graph_embed.neighbors` (Agent)

Find k-nearest structural neighbors of a node.

| Param     | Type     | Default  | Description                   |
|-----------|----------|----------|-------------------------------|
| `node_id` | `string` | required | Node `_id` (`collection/key`) |
| `limit`   | `int`    | 10       | Number of neighbors           |

---

## Commands — Task Management

All task commands are **Agent** tier. They operate on the Persephone
kanban system in the configured database. An agent entry's credential is refused
the ten that write, listed under [Who holds which tier](#who-holds-which-tier).

### `task.list` (Agent)

| Param       | Type     | Default  | Description                     |
|-------------|----------|----------|---------------------------------|
| `status`    | `string` | `"open"` | `open`, `closed`, or `all`      |
| `task_type` | `string` | null     | `task` or `epic`                |
| `parent`    | `string` | null     | Parent task key                 |
| `limit`     | `int`    | 50       | Max results                     |

### `task.show` (Agent)

| Param | Type     | Default  | Description |
|-------|----------|----------|-------------|
| `key` | `string` | required | Task `_key` |

### `task.create` (Agent)

| Param         | Type       | Default    | Description      |
|---------------|------------|------------|------------------|
| `title`       | `string`   | required   | Task title       |
| `description` | `string`   | null       | Task description |
| `task_type`   | `string`   | `"task"`   | `task` or `epic` |
| `parent`      | `string`   | null       | Parent task key  |
| `priority`    | `string`   | `"medium"` | Priority level   |
| `tags`        | `string[]` | `[]`       | Labels           |

### `task.update` (Agent)

| Param         | Type       | Default  | Description       |
|---------------|------------|----------|-------------------|
| `key`         | `string`   | required | Task `_key`       |
| `title`       | `string`   | null     | New title         |
| `description` | `string`   | null     | New description   |
| `priority`    | `string`   | null     | New priority      |
| `status`      | `string`   | null     | New status        |
| `add_tags`    | `string[]` | `[]`     | Tags to add       |
| `remove_tags` | `string[]` | `[]`     | Tags to remove    |

### `task.close` (Agent)

| Param     | Type     | Default  | Description     |
|-----------|----------|----------|-----------------|
| `key`     | `string` | required | Task `_key`     |
| `message` | `string` | null     | Closing message |

### `task.start` (Agent)

| Param | Type     | Default  | Description |
|-------|----------|----------|-------------|
| `key` | `string` | required | Task `_key` |

### `task.review` (Agent)

| Param     | Type     | Default  | Description      |
|-----------|----------|----------|------------------|
| `key`     | `string` | required | Task `_key`      |
| `message` | `string` | null     | Review message   |

### `task.approve` (Agent)

| Param   | Type     | Default  | Description               |
|---------|----------|----------|---------------------------|
| `key`   | `string` | required | Task `_key`               |
| `human` | `bool`   | false    | Human approval flag       |

### `task.block` (Agent)

| Param     | Type     | Default  | Description        |
|-----------|----------|----------|--------------------|
| `key`     | `string` | required | Task `_key`        |
| `message` | `string` | null     | Block reason       |
| `blocker` | `string` | null     | Blocking task key  |

### `task.unblock` (Agent)

| Param | Type     | Default  | Description |
|-------|----------|----------|-------------|
| `key` | `string` | required | Task `_key` |

### `task.handoff` (Agent)

| Param     | Type     | Default  | Description      |
|-----------|----------|----------|------------------|
| `key`     | `string` | required | Task `_key`      |
| `message` | `string` | null     | Handoff message  |

### `task.handoff_show` (Agent)

| Param | Type     | Default  | Description |
|-------|----------|----------|-------------|
| `key` | `string` | required | Task `_key` |

### `task.context` (Agent)

| Param | Type     | Default  | Description |
|-------|----------|----------|-------------|
| `key` | `string` | required | Task `_key` |

### `task.log` (Agent)

| Param   | Type     | Default  | Description |
|---------|----------|----------|-------------|
| `key`   | `string` | required | Task `_key` |
| `limit` | `int`    | null     | Max entries |

### `task.sessions` (Agent)

| Param | Type     | Default  | Description |
|-------|----------|----------|-------------|
| `key` | `string` | required | Task `_key` |

### `task.dep` (Agent)

| Param    | Type     | Default | Description              |
|----------|----------|---------|--------------------------|
| `key`    | `string` | required | Task `_key`             |
| `add`    | `string` | null    | Dependency key to add    |
| `remove` | `string` | null    | Dependency key to remove |
| `graph`  | `bool`   | false   | Show dependency graph    |

### `task.usage` (Agent)

**Params:** `{}` (none)

### `task.graph_integration` (Agent)

**Params:** `{}` (none)

---

## Commands — Code Quality

### `smell.check` (Admin)

Run code smell / compliance check on a file.

| Param     | Type     | Default  | Description               |
|-----------|----------|----------|---------------------------|
| `path`    | `string` | required | File path to check        |
| `verbose` | `bool`   | false    | Include detailed findings |

### `smell.verify` (Admin)

Verify specific compliance claims.

| Param    | Type       | Default  | Description            |
|----------|------------|----------|------------------------|
| `path`   | `string`   | required | File path to verify    |
| `claims` | `string[]` | `[]`     | Claims to verify       |

### `smell.report` (Admin)

Generate a compliance report.

| Param  | Type     | Default  | Description        |
|--------|----------|----------|--------------------|
| `path` | `string` | required | File path to check |

### `smell.stored_report` (Agent)

Read recorded file-to-smell associations from the selected database. `path` is
an exact stored relative path or `codebase_files/<key>` ID (1–4096 bytes), never
a local filesystem path to resolve. An existing full file ID takes precedence
over an identical stored relative path; otherwise matching uses the stored path.
Repeated paths across roots return distinct
file IDs. Returns `source: "stored_graph"`, `recorded_smells`, and `truncated`;
at most 100 associations are returned, with bounded name/enforcement fields.
No matching associations returns an empty list, not proof that a file is clean.

The MCP `smell_report` tool uses this command. Filesystem scans (`smell.check`,
`smell.verify`, `smell.report`) now require Admin authority, including paths
containing symlinks. Existing trusted local CLI scans retain their behavior.
Agent callers that previously scanned files must use stored graph reports.

### `link_code_smell` (Agent)

Link a code smell to a source node. An agent entry's credential is refused this
command ([Who holds which tier](#who-holds-which-tier)).

| Param         | Type       | Default  | Description            |
|---------------|------------|----------|------------------------|
| `source_id`   | `string`   | required | Source node `_id`      |
| `smell_id`    | `string`   | required | Smell node `_id`       |
| `enforcement` | `string`   | required | Enforcement level      |
| `methods`     | `string[]` | `[]`     | Enforcement methods    |
| `summary`     | `string`   | null     | Summary text           |

---

## Commands — Codebase

### `codebase.stats` (Agent)

Codebase ingestion statistics.

**Params:** `{}` (none)

---

## Commands Not Exposed via Daemon

The daemon has no command of its own for these CLI commands. They are long-running batch operations,
service lifecycle management, or hardware queries that don't suit the
request-response socket model. `ingest`, `link` and `db create-database` are not
in the table: `ingest.start` starts an ingest as a job, `link_code_smell` makes the
edge and `db.create_database` creates a database.

| Command                    | Reason                               |
|----------------------------|--------------------------------------|
| `codebase ingest`          | Batch AST parse, long-running        |
| `codebase update`          | Batch update, long-running           |
| `codebase validate`        | Batch validation                     |
| `graph-embed train`        | GPU training, minutes to hours       |
| `graph-embed update`       | Batch re-embed                       |
| `extract`                  | File I/O, not a query                |
| `db export`                | Batch export to file                 |
| `db setup`                 | Managed-database setup ledger (#225) |
| `db databases`             | Multi-database query (rare)          |
| `db index-status`          | Vector index per collection, and what `db create-index` would do next (rare) |
| `db index-verify`          | Compares the vector index of one collection with the scan (`embeddings` unless `-c` or `HADES_DEFAULT_COLLECTION` names another); one full scan per probe |
| `db search`                | Use `db.query` via daemon instead    |
| `embed service start/stop` | Service lifecycle management         |
| `embed gpu status/list`    | Hardware query                       |

## Connection Lifecycle

1. Client opens Unix stream to `/run/hades/hades.sock`.
2. Client writes a length-prefixed request.
3. Server reads the request, validates session and access tier.
4. Server dispatches to the handler, writes a length-prefixed response.
5. Steps 2-4 repeat for subsequent requests on the same connection.
6. Either side may close the connection at any time.

**Timeouts:**

| Timeout          | Duration | Scope          |
|------------------|----------|----------------|
| Idle timeout     | 30s      | Per-connection |
| Request timeout  | 60s      | Per-request    |
| Client default   | 10s      | Connect + read |

**Concurrency:**
- Each connection is serial: one request at a time, one response.
- The daemon accepts multiple concurrent connections (tokio task per connection).
- All connections share a single `ArangoPool`.

**Client reconnection:**
- Automatic single-retry on `BrokenPipe` or `ConnectionReset`.
- No retry for JSON errors, payload size violations, or other I/O errors.

**Socket lifecycle:**
- Daemon removes any stale socket file before binding (checks for live listener).
- Socket cleaned up on graceful shutdown (SIGTERM/SIGINT).
- Parent directory (`/run/hades/`) created if missing.

## Future Considerations

- **Pipelining:** `request_id` is reserved for a future version where
  multiple requests can be in-flight on a single connection.
- **Streaming:** Large result sets may benefit from chunked streaming
  responses. Not in v2.
- **Memory database bootstrap:** Agents may read their system prompt and
  memory context via daemon queries at session start (see
  `design-agent-memory-and-system-prompt.md`).
- **`--seed memory`:** A memory ontology seed for agent memory databases,
  following the same `hades_schema` pattern as `--seed nl`.

### Vertex field projection

`db.get`, `db.recent`, `db.list`, `db.graph.traverse`, `db.graph.neighbors`, and
`db.graph.shortest_path` exclude `full_text`, `embedding`, `text`, and `body`
from returned vertices unless `params.fields` explicitly names them (#170).
This bounds the default response by metadata rather than whole document bodies.
An explicit field list selects only those fields; `[]` selects none. Recent
results retain their `_collection` annotation. Connecting edges are unchanged.
All these operations retain their existing Agent access tier.

For example, `{"collection":"documents","key":"paper","fields":["_key","full_text"]}`
opts a `db.get` request into its text. MCP `db_get`, `graph_traverse`, and
`graph_neighbors` expose the same optional `fields` list. CLI equivalents include
`hades db get documents paper --fields _key,full_text` and
`hades db graph traverse documents/paper --graph research --fields _key,title`.
`db recent`, graph `neighbors`, and graph `shortest-path` also accept `--fields`.
Raw AQL remains an explicit query interface; search snippets are not vertex reads.

### Explicit degraded enrichment (#179, #185)

`hades ingest <directory> --allow-degraded-enrichment` accepts semantic requests
that still fail after retry. Daemon `ingest.start` and MCP `ingest_start` expose
the optional boolean `allow_degraded_enrichment` (default `false`).
`ingest.start` remains **Provisioning**; `ingest.status` remains **Agent**.

The override applies only to a directory ingest. CLI named-file ingestion
rejects `--allow-degraded-enrichment`; daemon/MCP `ingest.start` rejects
`allow_degraded_enrichment: true` for a file before creating a job. Pass the
directory to use semantic enrichment. Named-file ingestion with the option
omitted or false keeps its document behavior and reports
`enrichment_degraded: false`, `failed_request_count: 0`,
`failed_requests_truncated: false`, and `failed_requests: []`, including in
persisted job results and status. Semantic-request failure messages name the
applicable option: `--allow-analysis-downgrade` for `codebase ingest`,
`--allow-degraded-enrichment` for CLI directory `ingest`, and
`allow_degraded_enrichment` for daemon/MCP jobs.


Without the override these requests make the terminal ingest envelope
`success: false`. With it, an otherwise successful run reports `success: true`
and `data.enrichment_degraded: true`. `data.failed_request_count` is exact;
`data.failed_requests` is one diagnostic sample (file, symbol, request, reason),
bounded to 100 entries and 64 KiB of compact serialized JSON. The same limits
apply at extraction and aggregation. `data.failed_requests_truncated` is true
whenever the retained sample is shorter than the count. Degradation is derived
from the count, so even an empty sample cannot conceal failures.

Unified output retains per-analyzer counts but removes the nested failure lists
and their sampling flags: each retained failure is emitted once, at the top
level. Standalone `codebase ingest` keeps per-analyzer bounded lists, exact
counts and truncation flags. Clean unified runs report zero failures, an empty
sample, and both booleans false. The persisted job records the chosen override
and captures this same envelope in `result`; `ingest_status` / `ingest.status`
return that record.

Like codebase ingest's `--allow-analysis-downgrade`, this explicit acceptance
retains prior affected semantic edges and refreshes eligible content. The new
option accepts request failures only: missing analyzers, storage failures and
other code/document failures still fail the run. It does not authorize a tier
downgrade. Diagnostic samples leave room under the existing 8 MiB job-output
limit; unrelated output/resource failures retain their existing behavior.

Every failure still emits a WARN, which a direct CLI caller can capture from
stderr. Daemon jobs capture only a bounded stderr tail, and successful job
records do not store that tail. The bounded-summary contract does not promise
a complete diagnostic archive for daemon/MCP jobs.

### The vector index step of a tree ingest (s32)

The last step of `hades ingest <directory>`, and so of an `ingest.start` job over a
directory, applies the vector index rule to each vector collection. The envelope
carries the reports as `data.vector_index`: an array with one report per vector
collection, in the shape and with the outcomes of [`db.create_index`](#dbcreate_index-admin).
It is there also when nothing was built. An ingest of named files and
`hades codebase ingest` have no such step.

- `force` is never set in this step, also when the ingest itself ran with `force`.
- The step changes neither `success`, `outcome` nor the exit code. A failed build is
  an entry with `outcome: "failed"`.
- `data.duration_ms` includes it, and each report has its own `duration_ms`. In the
  worst case it adds about 330 seconds for each vector collection.
- It runs on every path that prints the envelope, so also after a phase with failed
  files and after a document phase that could not start. An ingest that ends in an
  error before the envelope, such as a code phase that cannot start, skips it. The
  next tree ingest or `hades db create-index` then applies the rule.

A job stores the whole envelope, so `ingest.status` returns the reports at
`result.data.vector_index`. The envelope is printed after this step. A job that is
stopped during it, by the job time limit of six hours or a service shutdown, is
recorded as `failed` with `result: null`, although its rows are stored. On a
database that is not managed, running the ingest again skips the unchanged files and
applies the rule. On a managed one a file that is already stored fails with
`source already exists` unless the request sets `force`, which ingests it again, and the
step answers `skipped` (`managed_database`).

### Ingest provenance handoff (#186)

Admission records a repository observation and passes it to the ingest child
through version 2 of the internal sealed configuration envelope (version 1
remains readable). It carries no extra public request parameter. The child
shares this observation across code and document ingestion instead of running
another `git status` for that repository. Each new job takes a fresh observation.
The reserved checkpoint at the job's working directory is excluded from dirty
state; checkpoint placement and resume behavior remain unchanged. Distinct
repositories retain distinct observations, and mixed summaries are null when
those observations differ. The handoff retains its 64 KiB limit and sealing.

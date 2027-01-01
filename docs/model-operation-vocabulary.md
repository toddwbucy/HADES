# Model-Facing Operation Vocabulary

**Status:** v1.0
**Date:** 2026-04-07
**Scope:** Closed operation set for AI model agents interacting with HADES over MCP or the daemon socket
**Relates to:** task_6e3f1c (Model-facing operation vocabulary audit), task_149770 (Codebase schema ontology)

---

## 1. Purpose

AI model agents (24-32B Mistral, Qwen, etc.) reach the HADES knowledge graph through the MCP endpoint, or on the host through the daemon socket at `/run/hades/hades.sock`. This document defines the **closed vocabulary** of operations they may invoke.

### Core Principle

> Models never write raw AQL. HADES provides bounded operations that translate internally to database queries. Limited actions = limited damage surface.

The daemon enforces this boundary via `AccessTier` classification on every `DaemonCommand` variant. A model session on the daemon socket is refused every command outside the `Agent` tier. On the MCP endpoint a client may also hold the `Workspace`, `Commit` and `Provisioning` tiers, by its entry in the clients file (section 2).

### The Catalog Voice

HADES is a library, and its MCP endpoint is the library's card catalog. Any agent that connects is a patron, in the same position as a person standing at the catalog. The catalog lets a patron find and retrieve anything the library holds. How the patron researches is the agent's side of RAG, not HADES's (s27).

Every text an agent reads from HADES follows from that: tool descriptions, parameter descriptions, and the server instructions.

- It states what is held, how to retrieve it, what it costs, and what is refused.
- It never directs the agent. There is no "call this first", "start here", "ask only for what you need" or "rather than retrying". A cost is stated as a fact, such as "each call returns one image", and the agent weighs it.
- It carries no history of the code. Why a tool exists belongs in code comments and the CHANGELOG.

`every_agent_facing_text_reads_as_a_catalog_not_directions` in `crates/hades-cli/src/commands/mcp_protocol_tests.rs` fails when any of those texts uses directive phrasing. When a new directive slips past it, add the phrase to `DIRECTIVE_PHRASES`.

### Catalog Coverage

Every kind of thing HADES stores, and the MCP tool that retrieves it, as surveyed for s27 on 2026-12-19, with the four `hades_ws_` rows added for g8. ROUTE means an agent-tier tool returns the documents and the agent can learn the keys it needs from some tool. PARTIAL means only `db_get` or `db_lookup` reach the documents, with a key no tool lists, or only some fields or capped rows come back. NO ROUTE means no tool returns it.

`db_get`, `db_lookup` and `db_count` accept any collection name. `db_list` and `db_query` accept only a profile (`default`, `codebase`), so neither lists the keys of any other collection. That one limit causes most of the PARTIAL rows. `db_collections` names every collection with its type and count.

| Stored kind | MCP route | Status |
| --- | --- | --- |
| `documents`, `codebase_files` | `db_list`, `db_query`, `db_get`, `db_lookup`, `db_count`, `orient` | ROUTE |
| `chunks`, `codebase_chunks` | `db_query` hits, `db_get`, `db_lookup` by parent | ROUTE |
| `embeddings`, `codebase_embeddings` | `db_get` or `db_lookup` with `fields: ["embedding"]` | ROUTE |
| `figures` | `db_query` figures list, `db_figure`, `db_get` | ROUTE |
| `figure_embeddings` | `db_get` or `db_lookup` by key only | PARTIAL |
| `codebase_symbols` and the four code edge collections | `graph_neighbors`, `graph_traverse`, `db_get` | ROUTE |
| `hades_schema` | `graph_list` and `orient` show derived parts, raw documents by key only | PARTIAL |
| Authored graphs `NAME_nodes`, `NAME_edges`, and reading-workspace graphs | `graph_list`, `graph_neighbors`, `graph_traverse`, `db_get` | ROUTE |
| `home_folders`, `home_files`, `home_contains_edges` (g13 step 1, only in the database of a client with its own account) | `home_list`, `db_get`, `db_lookup` (not on `home_contains_edges`), `graph_neighbors`, `graph_traverse` | ROUTE |
| `home_choices` (g13 step 2, the same databases) | `home_choose` with no change, `db_lookup` on `node` | ROUTE |
| `home_reading_edges` (g13 step 3, the same databases) | `graph_neighbors` and `graph_traverse` on the graph `home_map`, `db_get` by the file's key | ROUTE |
| The kept copies of chosen files (g13 step 2, files and not rows) | `db_figure` for a stored picture | PARTIAL |
| `conversations`, `conversation_part_edges`, `conversation_file_edges`, `conversation_pull_edges`, `pull_requests` (g16, the same databases) | `graph_neighbors` and `graph_traverse` on the graph `home_map`, `db_get`. The parts are rows of `documents` | ROUTE |
| `conversation_forgotten` (g16, the same databases): the keys of forgotten conversations | `db_get` by key only. No search and `orient` name a key of it | PARTIAL |
| Graphable `NAME_imports` | `db_get` or `db_lookup` by key only | PARTIAL |
| `hades_ingest_jobs` | `ingest_status` by job id (no list of jobs) | ROUTE |
| `hades_reading_sessions`, `hades_reading_events` | `reading_context`, on the database `db` names or the credential's own default, never the endpoint's by omission | ROUTE |
| `hades_reading_sources` | `reading_context` lists metadata (same database rule), content only through `db_get` | PARTIAL |
| `hades_reading_conversations`, `hades_reading_exchanges` (rows of the reading chat removed in g9 step 2: kept where a database has them, and nothing writes them) | `db_get` by key only | PARTIAL |
| `persephone_tasks` | `task_list`, `task_show` | ROUTE |
| `persephone_logs`, `persephone_handoffs`, `persephone_edges` | `db_get` by key only (TaskLog and TaskHandoffShow are agent-tier commands with no MCP tool) | PARTIAL |
| `smell_specs` | `smell_report` returns the name only | PARTIAL |
| `compliance_edges` | `smell_report`, at most 100 rows, without `methods`, `summary`, `created_at` | PARTIAL |
| `hades_ws_workspaces` | `workspace_list` (at most 100, last changed first: the live ones, or the discarded ones with `discarded: true`. `partial: true` says that more exist, and no argument returns them) | ROUTE |
| `hades_ws_entries` | `workspace_state` | ROUTE |
| `hades_ws_events` | `workspace_history` | ROUTE |
| `hades_ws_proposals` | `workspace_proposals`, and `workspace_state` for the pending ones without their drafts | ROUTE |
| `hades_workspace`, `hades_setup` | `db_get` by key only | PARTIAL |
| `hades_user_mark` | `db_get` by key only | PARTIAL |
| Batch and ingest checkpoint files | none: files on the host, not database rows | NO ROUTE |
| graph-embed checkpoints and model files | none: files on the host (GraphEmbedEmbed and GraphEmbedNeighbors have no MCP tool) | NO ROUTE |

### Naming Alignment

All operation names use vocabulary well-represented in the training distribution of 24-32B parameter models:

- **Standard CRUD**: `get`, `list`, `count`, `check`, `create`, `update`, `close`
- **Standard graph**: `traverse`, `neighbors`, `shortest_path`
- **Standard search**: `query` (semantic/hybrid), `embed` (vector generation)
- **Domain-specific but common**: `orient`, `handoff`, `verify`, `report`

---

## 2. Access Tiers

Every daemon command is classified into exactly one tier:

| Tier | Who | What | Count |
|------|-----|------|-------|
| **Agent** | Model/AI agents | Bounded reads, task management, semantic search, graph traversal, code quality, the home map | 43 |
| **Workspace** | A client with its own database account, and an agent of one | Writes that land only in the four workspace collections | 1 |
| **Commit** | A client with its own database account | Committing, declining and retracting a proposal, and erasing a workspace | 1 |
| **Provisioning** | A `tier: provision` client | Creating a database, seeding its schema, ingest, authored graph writes, reading proposals, writing the home map, choosing, sending and reading its files, forgetting what was read, and storing and removing conversations | 14 |
| **Admin** | Human operators | Raw AQL, schema mutation, unbounded writes, destructive operations | 18 |
| **Internal** | Admin sessions on the daemon socket | System diagnostics, health checks — not part of model vocabulary | 6 |

The Provisioning commands are `db.create_database`, `db.schema.init`, `ingest.start`, `kg.create`, `kg.add_node`, `kg.add_edge`, `reading.propose`, `home.apply`, `home.choose`, `home.put`, `home.ingest`, `home.forget`, `conversation.put` and `conversation.forget`. `home.apply` applies one batch of changes to the home map, `home.choose` changes which of its files are chosen, `home.put` takes the copy of a chosen file, `home.ingest` starts a read of the chosen files, and `home.forget` removes what was read from files that are gone or not chosen. `conversation.put` stores one part of a conversation, and `conversation.forget` removes parts. Only a client with its own database account reaches these seven. `ingest.start` is refused to such a client: it reads by path from folders that all clients share.

The counts are the code's, 83 commands in all (`crates/hades-core/src/command_table.rs`). Sections 3 to 5 describe a part of them. An admin session on the daemon socket holds all six tiers.

**Enforcement**: `DaemonCommand::access_tier()` returns the tier. The daemon rejects a command whose tier the connection does not hold with `ACCESS_DENIED`.

**An agent's credential.** A clients file entry with `agent_of` is an agent of the user it names. It holds the `Agent` and `Workspace` tiers, and it writes nothing outside the workspace collections, whatever the tier of a command (`DaemonCommand::write_scope()`). Of the 50 MCP tools, twenty are refused to it:

- `workspace_delete`, `workspace_commit`, `workspace_decline` and `workspace_retract`, which are `Commit` tier.
- `create_database`, `db_schema_init`, `kg_create`, `kg_add_node`, `kg_add_edge`, `ingest_start`, `reading_propose`, `home_apply`, `home_choose`, `home_put`, `home_ingest`, `home_forget`, `conversation_put` and `conversation_forget`, which are `Provisioning` tier. That holds for a dry run as well.
- `task_create` and `task_update`, which are `Agent` tier and write the task board.

---

## 3. Agent Operations (Model-Safe)

### 3.1 Context & Orientation

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `orient` | `collection?` | Database metadata, collection schemas, sample documents | First call — understand what data exists |
| `codebase.stats` | — | Collection counts for all 8 codebase collections | Codebase graph health at a glance |
| `db.collections` | — | Collections with their types and counts | See what a database holds |
| `db.graph.list` | — | Named graphs and their edge definitions | Find the graph to walk |

### 3.2 Semantic Search

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `db.query` | `text`, `limit?`, `collection?`, `hybrid?`, `figure_limit?`, `ranking?`, `filter?` | Ranked document list with scores, plus a text-only `figures` list. `ranking` and `ranking_reason` name how the vectors were ranked, and `figures_ranking` and `figures_ranking_reason` say the same of the figures | Primary search: vector similarity, with a hybrid of vector and keyword term frequency by default where the database supports it (`hybrid: false` for plain). Vectors are ranked through a vector index where the database has one, and by exact scan otherwise. An index answer is approximate and can miss a row that the scan returns. `ranking: "exact"` reads every stored vector: slower, and refused above 100,000 vectors. `filter` holds conditions on declared fields of the profile's documents or files, and only the matching ones are ranked. `orient` lists the declared fields |
| `embed.text` | `text` | Embedding vector, model name, dimension | Generate embedding for downstream use |

### 3.3 Document Retrieval

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `db.get` | `collection`, `key`, `fields?` | Single document | Fetch by known key |
| `db.figure` | `figure_key` | One picture as a JPEG, after a text block naming the figure | Look at a figure that `db.query` listed. The agent pays for a picture only when it asks for one. Works for a picture file, for a figure inside a PDF, which is rendered from its page and region, and for a figure inside a DOCX, PPTX, HTML file or archive, which is found again by its hash in a fresh conversion of the source. That conversion is the whole document's, so it can take up to the render wait. The transport decides which folders it may read |
| `db.lookup` | `collection`, `field`, `value`, `limit?`, `fields?` | Bounded document array | Equality lookup using a persistent leading-field index; never scans |
| `db.list` | `collection?`, `limit?`, `paper?`, `fields?` | Document array | Browse with pagination |
| `db.count` | `collection` | Integer count | Collection size |
| `db.check` | `document_id` | Existence flag + metadata | Verify document exists before acting |
| `db.recent` | `limit?`, `fields?` | Recently added documents | Discover new content |

### 3.4 Graph Traversal

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `db.graph.traverse` | `start`, `direction?`, `min_depth?`, `max_depth?`, `limit?`, `graph?`, `fields?` | Vertices and edges along paths | Walk the graph from a starting point |
| `db.graph.neighbors` | `vertex`, `direction?`, `limit?`, `graph?`, `fields?` | Adjacent vertices | One-hop exploration |
| `db.graph.shortest_path` | `source`, `target`, `direction?`, `graph?`, `fields?` | Path vertices and edges | Find connection between two nodes |

**Defaults**: `direction=outbound` for traverse, `direction=any` for neighbors/shortest_path, `min_depth=1`, `max_depth=1`.

### 3.5 Structural Embeddings

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `graph_embed.embed` | `node_id` | Embedding vector | Fetch pre-computed GraphSAGE embedding |
| `graph_embed.neighbors` | `node_id`, `limit?` | Structurally similar nodes | Find graph-structure neighbors (not semantic) |

### 3.6 Task Management

Models manage their own work through the full task lifecycle. An agent's credential (section 2) is refused the ten that write: `task.create`, `task.update`, `task.close`, `task.start`, `task.review`, `task.approve`, `task.block`, `task.unblock`, `task.handoff` and `task.dep`.

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `task.list` | `status?`, `type?`, `parent?`, `limit?` | Task array | Browse tasks with filtering |
| `task.show` | `key` | Single task | Read task details |
| `task.create` | `title`, `description?`, `type?`, `parent?`, `priority?`, `tags[]` | Created task | Create new work item |
| `task.update` | `key`, `title?`, `description?`, `priority?`, `status?`, `add_tags[]`, `remove_tags[]` | Updated task | Modify task fields |
| `task.close` | `key`, `message?` | Closed task | Mark work complete |
| `task.start` | `key` | Started task | Begin work |
| `task.review` | `key`, `message?` | Task in review | Request human review |
| `task.approve` | `key`, `human?` | Approved task | Approve completion |
| `task.block` | `key`, `message?`, `blocker?` | Blocked task | Flag impediment |
| `task.unblock` | `key` | Unblocked task | Clear impediment |
| `task.handoff` | `key`, `message?` | Handed-off task | Transfer to another agent |
| `task.handoff_show` | `key` | Handoff metadata | Read handoff context |
| `task.context` | `key` | Task + related info | Full context for a task |
| `task.log` | `key`, `limit?` | Execution log entries | Audit trail |
| `task.sessions` | `key` | Session history | Who worked on this and when |
| `task.dep` | `key`, `add?`, `remove?`, `graph?` | Dependency info | Manage task dependencies |
| `task.usage` | — | Resource usage stats | System-wide task metrics |
| `task.graph_integration` | — | Schema info | Task graph integration metadata |

### 3.7 Code Quality

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `smell.stored_report` | `path` | Recorded smells, at most 100 | Read stored results. No file is scanned |
| `link_code_smell` | `source_id`, `smell_id`, `enforcement`, `methods[]`, `summary?` | Created edge | Link document to smell compliance node. Refused to an agent's credential |

### 3.8 Workspaces

A workspace is scratch space in a database, and nothing in one is in the graph (g8). It holds items (a pointer to a row, with an optional excerpt), pins (a pointer with a note and a seen flag) and notes (text on the workspace or on another entry). A proposal is a draft of a note or a link that reaches the graph only when the credential that owns the database commits it. Each operation has its own MCP tool. The params, limits and refusals are in [daemon-protocol.md](daemon-protocol.md#commands--workspace).

| Command and tier | MCP tools | What they do |
|---------|-----------|---------|
| `workspace.read`, Agent | `workspace_list`, `workspace_state`, `workspace_history`, `workspace_proposals` | The workspaces of a database, the entries of one, the events of one, the proposals by status |
| `workspace.write`, Workspace | `workspace_create`, `workspace_rename`, `workspace_add`, `workspace_change`, `workspace_remove`, `workspace_discard`, `workspace_restore`, `workspace_propose`, `workspace_revise` | Write a workspace and stage drafts in it, in the caller's own database |
| `workspace.decide`, Commit | `workspace_commit`, `workspace_decline`, `workspace_retract`, `workspace_delete` | Write a proposal to the graph, close one, remove what a commit wrote, erase a discarded workspace. All refused to an agent's credential |

- A pointer names an existing row of the same database as `collection/key`. Collections whose names start with `_` or `hades_` are refused, and so is a collection or key that cannot be a request path segment, such as the key `.` or `..`. A pointer is stored as written.
- Each write is recorded with the credential that made it, its role and the user it acts for. No argument sets them.
- One call adds 1 to 100 entries and holds at most 256 KiB. A workspace holds at most 5000 live entries. A read reply ends early at 1 MiB.
- A `request_id` is remembered for the credential with the event of the call, across every workspace tool and every workspace. The same call again returns the first result, and the same id with other arguments is refused with `CONFLICT`. A call that changes nothing leaves its id unremembered. Deleting a workspace forgets the ids of its earlier writes.
- No tool brings a removed entry back.
- A delete runs in stages and says `finished: false` when the same call has to go on. A workspace with a committed proposal is not deleted.
- A workspace holds at most 500 pending proposals.

### 3.9 Home Map

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `home.list` | `folder?`, `path?`, `below?`, `kind?`, `name?`, `ext?`, `state?`, `date_field?`, `from?`, `to?`, `paths?`, `chosen?`, `limit?`, `cursor?` | One page of map rows with their paths, the map revision and the next cursor | Read the stored map of the home folder. Held only for a client with its own database account |

---

## 4. Admin Operations (Human-Only)

These operations are **never** available to model agents:

| Command | Why Admin | Risk |
|---------|----------|------|
| `db.aql` | Arbitrary AQL query injection | Can read/write/delete any data, bypass all guardrails |
| `db.insert` | Unbounded document writes | Can create arbitrary documents in any collection |
| `db.update` | Unbounded field mutations | Can corrupt any document |
| `db.delete` | Document deletion | Data loss |
| `db.purge` | Cascading deletion across collections | Broad data loss |
| `db.create_collection` | Schema mutation | Can create arbitrary collections |
| `db.create_index` | Builds, rebuilds or drops vector indexes by the size rule | Performance impact, schema change. While a new index trains, searches of that collection use the scan |
| `db.graph.create` | Graph lifecycle | Structural schema change |
| `db.graph.drop` | Graph deletion | Destructive, potentially drops collections |
| `smell.check` | Reads files on the host | Reads any file the daemon can read |
| `smell.verify` | Reads files on the host | Reads any file the daemon can read |
| `smell.report` | Reads files on the host | Reads any file the daemon can read |

### Why `db.aql` Is the Critical Exclusion

Raw AQL is the SQL-injection equivalent for graph databases. A model with `db.aql` access can:
- Read any collection regardless of access controls
- Execute `REMOVE` / `UPDATE` / `INSERT` on any data
- Construct queries that scan the entire database
- Bypass the bounded vocabulary entirely

All agent-tier operations translate to AQL **server-side**, with parameterized queries and bounded result sets. The model never sees or constructs AQL.

---

## 5. Internal Operations (System Diagnostics)

Not part of the model vocabulary — models don't need these. A command of the `Internal` tier needs an admin session on the daemon socket:

| Command | Purpose |
|---------|---------|
| `status` | System status, workspace discovery |
| `db.health` | Database connectivity check |
| `db.stats` | Database-wide statistics |
| `db.schema.list` | Read the stored schema: its entries |
| `db.schema.show` | Read the stored schema: one entry |
| `db.schema.version` | Read the stored schema: version and checksum |

---

## 6. Wire Protocol

All commands use the same JSON envelope over the Unix socket:

```json
{
  "command": "db.query",
  "params": {
    "text": "attention mechanism",
    "limit": 10,
    "hybrid": true
  },
  "session": "agent",
  "request_id": "optional-echo-id"
}
```

### Session-Level Enforcement

The optional `"session"` field declares the caller type:

| Value | Meaning | Allowed tiers |
|-------|---------|---------------|
| `"agent"` | AI model agent | `Agent` only |
| *(omitted)* | Human operator (default) | All tiers |

When `"session": "agent"` is set, the daemon rejects any non-`Agent`-tier command with error code `ACCESS_DENIED` **before dispatch**. This is the runtime enforcement of the vocabulary boundary — a model agent cannot invoke `db.aql` even if it constructs the correct JSON.

Response:

```json
{
  "request_id": "optional-echo-id",
  "success": true,
  "data": { ... },
  "error": null,
  "error_code": null
}
```

All parameters use `deny_unknown_fields` — typos and invented parameters are rejected at deserialization.

---

## 7. Naming Audit

### Flagged for Review

| Current Name | Issue | Recommendation | Priority |
|-------------|-------|----------------|----------|
| `orient` | Uncommon verb; models may not auto-complete it | Consider alias `describe` or `context` | Low — functional, documented |
| `task.dep` | Abbreviated; models may try `task.dependency` | Consider alias `task.dependency` | Low — works with documentation |
| `link_code_smell` | Inconsistent separator (underscore vs dot) | Consider `smell.link` for consistency | Medium — breaks dot-namespace pattern |
| `graph_embed.embed` | `graph_embed` uses underscore, not dot | Consider `graph.embed.embed` or leave as-is | Low — established pattern |

### Confirmed Good

All other names use standard vocabulary that models handle well:
- CRUD family: `get`, `list`, `count`, `check`, `insert`, `update`, `delete`, `create`
- Graph family: `traverse`, `neighbors`, `shortest_path`
- Search: `query` (overloaded but universal), `embed`
- Task lifecycle: `show`, `start`, `close`, `review`, `approve`, `block`, `unblock`, `handoff`
- Compound names use dots for namespacing: `db.query`, `task.list`, `smell.check`

### Naming Conventions

1. **Dot-separated namespaces**: `domain.action` (e.g., `db.get`, `task.list`)
2. **Verb-based actions**: operations are verbs or verb phrases
3. **No abbreviations** except established ones (`db`, `aql`, `embed`)
4. **Defaults favor safety**: `direction=outbound` (not `any`), limits always bounded

---

## 8. Implementation Reference

- **Access tier enum**: `hades_core::dispatch::AccessTier` (`Agent`, `Admin`, `Internal`, `Provisioning`, `Workspace`, `Commit`)
- **Classification method**: `DaemonCommand::access_tier()` — exhaustive match on all 83 variants
- **Write scope**: `DaemonCommand::write_scope()` — whether a command writes nothing, only the workspace collections, or anything else. It holds an agent's credential to the workspace collections
- **Convenience method**: `DaemonCommand::is_agent_safe()` — returns `true` for `Agent` tier
- **Wire protocol**: `DaemonCommand` uses `#[serde(tag = "command", content = "params")]`
- **Param validation**: All param structs use `#[serde(deny_unknown_fields)]`
- **Limit enforcement**: `MAX_LIMIT = 1000` enforced on the paginated operations, except the workspace reads, which have limits of their own: a `state` or `history` page holds at most 500 rows, and `list` returns at most 100. `home.list` has `home::LIST_MAX_LIMIT = 2000`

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

### Vector index reports of a directory ingest (s32)

The result of a directory ingest holds `vector_index`: one report per vector
collection, each with `collection`, `vectors`, `outcome`, `reason`, `index`,
`n_lists` and `duration_ms`. `ingest_status` / `ingest.status` return it at
`result.data.vector_index`. The outcomes are `skipped`, `none`, `built`, `rebuilt`,
`kept`, `dropped`, `pending` and `failed`.

The index is built after the files are stored, and does not change the ingest's
`success` or `outcome`. A collection without an index is searched by exact scan.
The build adds to the time the job runs: in the worst case about 330 seconds for
each vector collection.

A job that is stopped during this step is recorded as `failed` with no result,
although its rows are stored. On a database that is not managed, a new ingest of the
same directory skips the unchanged files and applies the index rule. On a managed one a
file that is already stored fails with `source already exists` unless the call sets
`force`, which ingests it again, and no index is built.

### Consistent Git provenance for ingestion (#186)

Each ingest run records one observation per repository top-level. Named-file
batches prepare observations before checkpoint writes; unified ingestion shares
those observations across its code and document phases. Daemon admission passes
its observation to the child in the bounded, sealed configuration handoff, so
job records and results use the same observation. Git subprocesses run outside
async worker threads, and separate runs take fresh observations.

Dirty state covers the worktree except the reserved `.hades-batch-state.json`
at the run's working directory. Other files with that name remain visible.
Checkpoint placement and resume behavior are unchanged. Nested repositories
have separate observations; non-Git inputs carry null. Mixed-repository
summaries carry null when their inputs' observations differ. This records an
observation before ingestion, not an atomic snapshot of source contents.

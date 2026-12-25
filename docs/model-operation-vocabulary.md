# Model-Facing Operation Vocabulary

**Status:** v1.0
**Date:** 2026-04-07
**Scope:** Closed operation set for AI model agents interacting with HADES over the daemon socket
**Relates to:** task_6e3f1c (Model-facing operation vocabulary audit), task_149770 (Codebase schema ontology)

---

## 1. Purpose

AI model agents (24-32B Mistral, Qwen, etc.) interact with the HADES knowledge graph through the daemon socket at `/run/hades/hades.sock`. This document defines the **closed vocabulary** of operations they may invoke.

### Core Principle

> Models never write raw AQL. HADES provides bounded operations that translate internally to database queries. Limited actions = limited damage surface.

The daemon enforces this boundary via `AccessTier` classification on every `DaemonCommand` variant. Commands not in the `Agent` tier are rejected for model sessions.

### The Catalog Voice

HADES is a library, and its MCP endpoint is the library's card catalog. Any agent that connects is a patron, in the same position as a person standing at the catalog. The catalog lets a patron find and retrieve anything the library holds. How the patron researches is the agent's side of RAG, not HADES's (s27).

Every text an agent reads from HADES follows from that: tool descriptions, parameter descriptions, and the server instructions.

- It states what is held, how to retrieve it, what it costs, and what is refused.
- It never directs the agent. There is no "call this first", "start here", "ask only for what you need" or "rather than retrying". A cost is stated as a fact, such as "each call returns one image", and the agent weighs it.
- It carries no history of the code. Why a tool exists belongs in code comments and the CHANGELOG.

`every_agent_facing_text_reads_as_a_catalog_not_directions` in `crates/hades-cli/src/commands/mcp_protocol_tests.rs` fails when any of those texts uses directive phrasing. When a new directive slips past it, add the phrase to `DIRECTIVE_PHRASES`.

### Catalog Coverage

Every kind of thing HADES stores, and the MCP tool that retrieves it, as surveyed for s27 on 2026-12-19. ROUTE means an agent-tier tool returns the documents and the agent can learn the keys it needs from some tool. PARTIAL means only `db_get` or `db_lookup` reach the documents, with a key no tool lists, or only some fields or capped rows come back. NO ROUTE means no tool returns it.

`db_get`, `db_lookup` and `db_count` accept any collection name. `db_list` and `db_query` accept only a profile (`default`, `codebase`), so neither lists the keys of any other collection. That one limit causes most of the PARTIAL rows.

| Stored kind | MCP route | Status |
| --- | --- | --- |
| `documents`, `codebase_files` | `db_list`, `db_query`, `db_get`, `db_text` (the stored text of a `documents` row, in parts), `db_lookup`, `db_count`, `orient` | ROUTE |
| `chunks`, `codebase_chunks` | `db_query` hits, `db_get`, `db_lookup` by parent | ROUTE |
| `embeddings`, `codebase_embeddings` | `db_get` or `db_lookup` with `fields: ["embedding"]` | ROUTE |
| `figures` | `db_query` figures list, `db_figure`, `db_get`, `db_lookup` by `parent_key` (the figures of one document, each with its `text_offset`, a count of bytes in the stored text, when that is known). The lookup returns 10 rows unless `limit` is given, and a document has at most 100 figures. A database that exists gets the index when its schema file is applied again with `--force`. A row written before g10 step 1 has no `text_offset` until its document is read again | ROUTE |
| `figure_embeddings` | `db_get` or `db_lookup` by key only | PARTIAL |
| `codebase_symbols` and the four code edge collections | `graph_neighbors`, `graph_traverse`, `db_get` | ROUTE |
| `hades_schema` | `workspace_palette_list` returns every palette row and `workspace_palette` the one a workspace has (g10 step 2). `graph_list` and `orient` show derived parts of the others, raw documents by key only | PARTIAL |
| Authored graphs `NAME_nodes`, `NAME_edges`, and reading-workspace graphs | `graph_list`, `graph_neighbors`, `graph_traverse`, `db_get` | ROUTE |
| `home_folders`, `home_files`, `home_contains_edges` (g13 step 1, only in the database of a client with its own account) | `home_list`, `db_get`, `db_lookup` (not on `home_contains_edges`), `graph_neighbors`, `graph_traverse` | ROUTE |
| Graphable `NAME_imports` | `db_get` or `db_lookup` by key only | PARTIAL |
| `hades_ingest_jobs` | `ingest_status` by job id (no list of jobs) | ROUTE |
| `hades_reading_sessions`, `hades_reading_events` | `reading_context`, on the database `db` names or the credential's own default, never the endpoint's by omission | ROUTE |
| `hades_reading_sources` | `reading_context` lists metadata (same database rule), content only through `db_get` | PARTIAL |
| `hades_reading_conversations`, `hades_reading_exchanges` (rows of the reading chat removed in g9 step 2: kept where a database has them, and nothing writes them) | `db_get` by key only | PARTIAL |
| `persephone_tasks` | `task_list`, `task_show` | ROUTE |
| `persephone_logs`, `persephone_handoffs`, `persephone_edges` | `db_get` by key only (TaskLog and TaskHandoffShow are agent-tier commands with no MCP tool) | PARTIAL |
| `smell_specs` | `smell_report` returns the name only | PARTIAL |
| `compliance_edges` | `smell_report`, at most 100 rows, without `methods`, `summary`, `created_at` | PARTIAL |
| `hades_workspace`, `hades_setup` | `db_get` by key only | PARTIAL |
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
| **Agent** | Model/AI agents | Bounded reads, task management, semantic search, graph traversal, code quality, the home map | 42 |
| **Provisioning** | A connection that was granted provisioning | What a client needs to build and fill its own graph | 8 |
| **Admin** | Human operators | Raw AQL, schema mutation, unbounded writes, destructive operations | 18 |
| **Internal** | Any caller | System diagnostics, health checks — not part of model vocabulary | 6 |

The counts are those of `DaemonCommand::access_tier()` with g13 step 1 and g9 step 2 both in. The sections below do not list every command.

The Provisioning commands are `db.create_database`, `db.schema.init`, `ingest.start`, `kg.create`, `kg.add_node`, `kg.add_edge`, `reading.propose` and `home.apply`. `home.apply` applies one batch of changes to the home map, and only a client with its own database account reaches it.

**Enforcement**: `DaemonCommand::access_tier()` returns the tier. The daemon rejects `Admin` commands from agent sessions with `WriteDenied`.

---

## 3. Agent Operations (Model-Safe)

### 3.1 Context & Orientation

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `orient` | `collection?` | Database metadata, collection schemas, sample documents | First call — understand what data exists |
| `codebase.stats` | — | Collection counts for all 8 codebase collections | Codebase graph health at a glance |

### 3.2 Semantic Search

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `db.query` | `text`, `limit?`, `collection?`, `hybrid?`, `figure_limit?` | Ranked document list with scores, plus a text-only `figures` list | Primary search: vector similarity, with a hybrid of vector and keyword term frequency by default where the database supports it (`hybrid: false` for plain) |
| `embed.text` | `text` | Embedding vector, model name, dimension | Generate embedding for downstream use |

### 3.3 Document Retrieval

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `db.get` | `collection`, `key`, `fields?` | Single document | Fetch by known key |
| `db.text` | `document_id`, `offset?`, `size?` | One part of a document's stored text, with the total length in bytes and the position of the next part | Read a stored text, 1,024 to 262,144 bytes for each call. A text of more than 16,777,216 characters is refused with `TEXT_TOO_LARGE` and is not available through `db.text`. A shorter one is refused with the same code when the memory limit of the query stops the cut. Only rows of `documents` are read. A code file row is refused, and its text is in `codebase_chunks`, found by `file_key` |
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

Models manage their own work through the full task lifecycle:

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
| `smell.check` | `path`, `verbose?` | Smell violations found | Check file against smell rules |
| `smell.verify` | `path`, `claims[]` | Verification results | Verify compliance claims (CS-NN format) |
| `smell.report` | `path` | Full compliance report | Generate compliance report with embeddings |
| `link_code_smell` | `source_id`, `smell_id`, `enforcement`, `methods[]`, `summary?` | Created edge | Link document to smell compliance node |

### 3.8 Home Map

| Command | Parameters | Returns | Purpose |
|---------|-----------|---------|---------|
| `home.list` | `folder?`, `path?`, `below?`, `kind?`, `name?`, `ext?`, `state?`, `date_field?`, `from?`, `to?`, `paths?`, `limit?`, `cursor?` | One page of map rows with their paths, the map revision and the next cursor | Read the stored map of the home folder. Held only for a client with its own database account |

### 3.9 Workspace Palettes

A palette names the kinds of mark a workspace takes (g10 step 2). Each MCP tool is one operation of a `workspace.` command, and the command decides the tier:

| MCP tool | Command and operation | Tier | Returns |
|----------|-----------------------|------|---------|
| `workspace_palette` | `workspace.read`, `palette` | Agent | The palette of one workspace, with its kinds |
| `workspace_palette_list` | `workspace.read`, `palette_list` | Agent | Every palette of the database, at most 50, never cut |
| `workspace_create`, with `palette` and `palette_version` | `workspace.write`, `create` | Workspace | The new workspace and the palette it names |
| `workspace_palette_set` | `workspace.decide`, `palette_set` | Commit | The receipt of the change |

The Commit tier is held for the credential that owns the database, so an agent of that user is refused `workspace_palette_set`. No tool adds a palette or changes its kinds: `hades schema palette` adds one, on the backend host. The texts and the refusals are in [the daemon protocol](daemon-protocol.md), "Commands — Workspace palettes".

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
| `db.create_index` | Index creation | Performance impact, schema change |
| `db.graph.create` | Graph lifecycle | Structural schema change |
| `db.graph.drop` | Graph deletion | Destructive, potentially drops collections |

### Why `db.aql` Is the Critical Exclusion

Raw AQL is the SQL-injection equivalent for graph databases. A model with `db.aql` access can:
- Read any collection regardless of access controls
- Execute `REMOVE` / `UPDATE` / `INSERT` on any data
- Construct queries that scan the entire database
- Bypass the bounded vocabulary entirely

All agent-tier operations translate to AQL **server-side**, with parameterized queries and bounded result sets. The model never sees or constructs AQL.

---

## 5. Internal Operations (System Diagnostics)

Available to any caller but not part of the model vocabulary — models don't need these:

| Command | Purpose |
|---------|---------|
| `status` | System status, workspace discovery |
| `db.health` | Database connectivity check |
| `db.stats` | Database-wide statistics |
| `db.collections` | List all collections with counts |
| `db.graph.list` | List all named graphs |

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

- **Access tier enum**: `hades_core::dispatch::AccessTier` (`Agent`, `Admin`, `Internal`, `Provisioning`)
- **Classification method**: `DaemonCommand::access_tier()` — exhaustive match on all 74 variants
- **Convenience method**: `DaemonCommand::is_agent_safe()` — returns `true` for `Agent` tier
- **Wire protocol**: `DaemonCommand` uses `#[serde(tag = "command", content = "params")]`
- **Param validation**: All param structs use `#[serde(deny_unknown_fields)]`
- **Limit enforcement**: `MAX_LIMIT = 1000` on paginated operations, and `home::LIST_MAX_LIMIT = 2000` on `home.list`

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

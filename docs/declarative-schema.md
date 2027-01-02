# Declarative schema

A schema file is YAML. It names the collections, the edge definitions, the named graphs
and the first documents of a database, and `hades schema apply` writes them. HADES holds
no domain schema in its code: each database keeps its own in the collection
`hades_schema`, read at run time.

The code is `crates/hades-core/src/schema_apply.rs`. Files to start from:

| File | Holds |
|---|---|
| `config/schemas/codebase.yaml` | the universal code layer and the document collections |
| `seeds/code-context-engineering.yaml` | the code layer with axioms, smells and compliance edges |
| `services/adapters/weavertools/schema.yaml` | a domain layer on top of the code layer |

## Who holds the truth

- **A new database:** the file. Apply it once.
- **A database in use:** the database. It grows by ingest and by single writes, and the
  file then says how it started. HADES has no command that writes a database back to a
  file, and none that compares the two.

There are no migration files. For a rename or a removal, write the change directly.

## Commands

```text
hades --db <name> schema apply <file>             # refuses a database in use
hades --db <name> schema apply <file> --dry-run   # prints the plan and writes nothing
hades --db <name> schema apply <file> --force     # also applies to a database in use
hades --db <name> db schema init --seed empty     # an empty hades_schema, no file
hades --db <name> db schema list                  # edge definitions and named graphs
hades --db <name> db schema show <name>           # one of them
hades --db <name> db schema version               # version, checksum and metadata
```

`--db` is required, or `HADES_DATABASE`. `empty` is the only seed that `init` takes. It
leaves `relation_order` empty, so structural training finds no graph. Apply a file instead
when the database is to be trained.

A start from nothing:

```bash
hades db create-database my_project
hades --db my_project schema apply config/schemas/codebase.yaml
hades --db my_project ingest /path/to/tree
```

## In use

Without `--force`, `schema apply` refuses when a collection that the file declares already
holds a document. The eight `codebase_*` collections do not count, because an ingest may
have filled them first. `hades_schema` does not count either: the apply replaces the rows
that it writes there.

**With `--force`**, a document of the file replaces the stored one with the same `_key`,
whole. Other documents stay. Nothing is deleted.

A named graph that exists is not created again. With `--force`, `schema apply`
adds the edge definitions that the file lists for it and that it lacks. It never
removes or changes an edge definition or a vertex collection of that graph. A
definition with the same edge collection and other vertex collections is left as
it is, and is named in `named_graph_edges_differing`. The ArangoDB proxy of a
proxy-only deployment refuses the adding of a definition; the apply then passes,
names it in `named_graph_edges_missing` and warns that a walk by the graph does
not follow that edge. Without `--force`, the
graph is left alone, and `named_graph_edges_missing` names what it lacks. Both
lists, and `named_graph_edges_added`, hold entries as `graph/collection` and are
left out of the output when empty.

## The file

```yaml
collections:        # collections to create, document or edge
edge_definitions:   # which collections each edge collection joins
named_graphs:       # graphs made of those edge collections
relation_order:     # edge collections that structural training reads, in order
feature_dim:        # width of a node feature, default 2048
model_type:         # rgcn or hetero_sage, default rgcn
<collection>:       # first documents of a declared collection
```

An example:

```yaml
collections:
  - { name: codebase_files, type: document }
  - { name: axioms, type: document }
  - { name: smell_specs, type: document }
  - { name: compliance_edges, type: edge }

axioms:
  - _key: errors-as-data
    name: "Errors are data"
    is: ["Errors propagate through Result types"]
    is_not: ["Silent error swallowing"]

smell_specs:
  - _key: smell-010-bare-unwrap
    smell_id: 10
    name: "CS-10: Bare unwrap in library code"
    tier: static
    forbidden_patterns: [".unwrap()"]
    scope: ".rs"
    related_axiom: errors-as-data

edge_definitions:
  - name: compliance_edges
    from_collections: [codebase_files]
    to_collections: [axioms, smell_specs]
    description: "Code to the axiom or the smell it was checked against"

named_graphs:
  - name: code_compliance
    edges: [compliance_edges]
    description: "Code and the rules it was checked against"
```

Any other top-level key is the name of a collection, and its value is a list of documents.
HADES checks the structure of the file, and not what an `axiom` or any other document of
yours holds.

### Structural training

Three optional top-level keys configure RGCN/GraphSAGE structural embeddings.
They are written verbatim into the `schema_meta` document and read by
`graph-embed train` / `graph-embed update`.

```yaml
relation_order:                 # ordered edge-collection names that train
  - codebase_defines_edges      # index position = stable relation id (append-only)
  - codebase_calls_edges
feature_dim: 2048               # node feature width (Jina V4); default 2048
model_type: hetero_sage         # rgcn | hetero_sage; default rgcn
```

- **`relation_order`** — which edge collections the model trains on, in order.
  Position fixes each relation's stable id, so the list is **append-only**.
  Scope it to *semantic/structural* relations; exclude process/PM edges. Empty
  ⇒ training not yet scoped.
- **`feature_dim`** — input node-feature width. Code nodes get features by
  mean-pooling their chunk embeddings.
- **`model_type`** — the encoder architecture. Validated at `schema apply`
  (an unknown value is rejected before it can reach the GPU service):
  - **`rgcn`** (default) — *transductive*. Trains over a fixed graph; a node
    added afterward needs a full retrain to be embedded.
  - **`hetero_sage`** — *inductive* relational GraphSAGE. Embeds a node added
    after training by a forward pass (`graph-embed update`) on frozen weights —
    no retrain. Use it for continuously-growing graphs (live code ingestion).

  The choice is persisted into the trained checkpoint, so `graph-embed update`
  rebuilds the matching model automatically.

For a growing `hetero_sage` graph, run
`hades --gpu N graph-embed update --new-nodes`. HADES selects graph nodes whose
destination documents lack `structural_embedding`, evaluates only the bounded
incoming neighbourhood needed by the frozen SAGE layers, and writes compact
result rows for those nodes. If every graph node is already embedded, the
command exits successfully without contacting the training service. Omit
`--new-nodes` to retain the full-graph update behavior.

## What is checked first

`schema apply` checks the whole file before its first write, and reports all the faults of
the second kind together.

1. **Form.** A missing field, or an unknown field in a collection, an edge definition or a
   graph, is an error.
2. **Sense.**
   - No collection and no edge definition is declared twice.
   - A list of documents belongs to a declared collection. Each document has a `_key`, and
     no `_key` is there twice in its collection.
   - An edge definition names a declared edge collection, and each end of it a declared
     document collection.
   - A named graph names declared edge definitions.
   - `relation_order` names no collection twice, and no document collection.
   - `model_type` is a known one.
   - `lookup_fields` are well formed.

## What is written, in order

1. `hades_schema` and the declared collections that are missing
2. the lookup indexes
3. the documents of the file, by `_key`
4. the edge definitions, the named graphs and the metadata, as rows of `hades_schema`
5. the named graphs themselves

Each write is confirmed for every document, and an unconfirmed one ends the run with an
error. Earlier steps then stay written. Applying the same file again brings the same
result. A failed first apply can leave documents behind, and the next one then needs
`--force`. HADES has no command that drops a database (#118).

## Smells and compliance edges

The `smell` commands read `smell_specs` and `compliance_edges` under those fixed names.

- A smell is found by its `forbidden_patterns`, a list of plain texts. A line that contains
  one of them is a hit. They are no regular expressions. A smell without the field is not
  scanned for.
- `scope` has no effect yet: every source file under the path is scanned for every smell.
- `tier` comes from the document. A hit of tier `static` fails the check.
- `hades smell check <path>` reports hits and writes nothing.
- `hades link <collection>/<key> --claims CS-10` writes the compliance edge. It finds the
  smell by the start of its `_key`, `smell-010-`, so keep that form.
- `hades smell report` reads the edges.

## Lookup indexes (`lookup_fields`)

A collection may declare fields for Agent-tier `db.lookup` / MCP `db_lookup`. The same
declaration makes a field of `documents` or `codebase_files` usable in the `filter` of
`db.query`. A new field needs a line here and `hades schema apply`, and no new code. A
field that holds a list is declared as `tags[*]`: the index then holds each value.

```yaml
collections:
  - name: wt_assertions
    type: document
    lookup_fields: [ident]
```

`hades schema apply` ensures one non-unique, non-sparse persistent index per
listed field after creating collections and before inserting seeds. Reapplying
reuses equivalent indexes; `--dry-run` reports `ensure_lookup_index` operations
without writing. Existing in-use guards still apply. No live database is migrated
by editing the reference YAML.

Dot-separated nested paths are supported. The one form of array expansion is a
`[*]` at the end of a path, as in `tags[*]`. Empty paths, every other form of array
expansion, and duplicate declarations are rejected before writes. `tags` and
`tags[*]` in one collection count as a duplicate. Where two schema files made both
indexes, a `filter` reads the field as a list. The WeaverTools reference
schema declares `ident` on all eight declared-node collections; `wt_ingest_report`
is an operational report, not a declared-node collection.

Lookup accepts only persistent indexes beginning with the requested field and
forces their use. A second compound-index field alone does not qualify. The
[ArangoDB forced-index contract](https://docs.arango.ai/arangodb/stable/aql/high-level-operations/for/#forceindexhint)
rejects an unusable hint rather than silently scanning. Lookup never creates an
index: eligibility is the schema owner's decision.

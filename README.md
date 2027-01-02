# HADES

**Human Augmented Data Exploration System**

<img src="crates/hades-frontend/web/hades-logo.png" alt="HADES logo" width="560">

[![CI](https://github.com/toddwbucy/HADES/actions/workflows/ci.yml/badge.svg)](https://github.com/toddwbucy/HADES/actions/workflows/ci.yml)

HADES is a personal knowledge workspace for reading sources, building persistent
knowledge graphs, and working with an agent over the same evidence. The human
explores and reviews in a browser. The agent retrieves context and proposes work
through MCP. Rust services and ArangoDB hold the objects, relationships, source
references, and review history behind both interfaces.

The human decides what matters. In guided reading, no interpretive note or
substantive relationship becomes accepted knowledge without human acceptance.
Archiving a source and extracting its structure are separate from accepting an
interpretation of it. IS and IS NOT boundaries state what a node represents and
excludes in its source context; an unstated boundary stays unresolved.

**Status:** active development. This README describes the current source tree.
Guided reading and the recent workspace changes are under
[Unreleased](CHANGELOG.md#unreleased), not a claim about an installed release.
The browser, CLI, MCP, extraction, and embedding components must be configured
for the workflows you use.

## What you can do

| Workflow | Current capability |
| --- | --- |
| Explore a knowledge graph | Open your own database, choose a graph, browse outlines and glossary terms, inspect nodes and edges, search indexed content, and copy exact references for an agent. |
| Read a source with an agent | The reading desk has no page until g10. Saved readings, the `hades reading` commands and the MCP tools `reading_context` and `reading_propose` still work. |
| Compare and correct extraction | Part of the reading desk, which has no page until g10. |
| Import a graphable document | Mechanically map declared headings, glossary terms, keywords, illustrations, and references from Markdown, preserving source versions and repeat-import identities. |
| Create and extend graphs through MCP | Provision an authorized database, create an authored graph, and add nodes or edges through scoped tools. Guided-reading endpoints deliberately restrict agents to proposals. |
| Index documents and code | Extract, chunk, embed, and retrieve source content. Code analysis records symbols and relationships with analyzer provenance. |
| Create a managed database | Register a verified embedding model, create a database bound to it through a recoverable setup ledger, and ingest and search documents under that binding. |

The graph explorer offers Read, Split, and Graph views with Auto, Wide, and
Compact layouts. Agent conversations remain in the agent's
terminal or client.

## Two parts

HADES runs as two parts, and they can be two machines:

- **The backend** holds ArangoDB, the embedder, the extractor and the HADES daemon with
  its MCP endpoint. It wants a GPU.
- **The front end** is `hades-viewer`, on the machine where you work. It needs only the
  endpoint's address and an identity folder. Your agent, such as Claude Code, connects to
  the same endpoint.

To set up a front end for a backend that already runs, go to
[Install the front end on the laptop](deploy/systemd/README.md#install-the-front-end-on-the-laptop).
The rest of this part is about the backend.

## Requirements

- **Linux and ArangoDB** on the backend, for the database and Unix-socket services.
  Configure a database account and the socket paths it can access.
- **Rust via rustup and `protoc`** to build. The compiler, rustfmt, and Clippy
  versions are pinned in [rust-toolchain.toml](rust-toolchain.toml).
- **The extractor and its model assets** for document extraction.
  `hades-extractor` is a Rust binary that links docling.rs; see
  [installation](docs/installation.md#extraction-service-hades-extractor).
- **A Python service and model assets** for embedding. The reference embedder
  uses Jina embeddings v4 through the
  [embedding API contract](docs/persephone-embedding-api.md).
  Managed (model-bound) databases need the verified provider service
  (`python -m embedding.verified_server`, see [deploy/systemd](deploy/systemd/README.md)).
- **A modern browser** on the front end's machine, with WebGL for the graph view.

Graph reads, authored graph writes, and mechanical Markdown import do not need
an embedder. Guided-reading uploads need the extractor. Semantic search embeds
its query, so it needs a working embedder as well as indexed content.

GPU choice, context length, batch size, model paths, and service addresses are
local deployment settings. A model's maximum context is not a guarantee that it
fits on a particular GPU. Measure on the target machine, including single-card
installations, before increasing document limits.

## Build and configure

From a checkout, install the command line tool on the backend and the viewer on the
machine where you work. Both go into Cargo's binary directory. The extractor is installed separately
([installation](docs/installation.md#extraction-service-hades-extractor)).

```bash
cargo install --locked --path crates/hades-cli       # the backend
cargo install --locked --path crates/hades-frontend  # your own machine
```

Ensure Cargo's binary directory is on `PATH`. For development without installing,
use `cargo build --locked --workspace`; binaries are in Cargo's debug target
directory. No JavaScript build step is required for the bundled browser assets.

On the backend, copy the configuration to a local file and review its database sockets, service
endpoints, and resource settings before use:

```bash
install -d -m 700 "$HOME/.config/hades"
cp -n config/hades.yaml "$HOME/.config/hades/hades.yaml"
export HADES_CONFIG="$HOME/.config/hades/hades.yaml"
export ARANGO_USERNAME=hades
read -rsp 'ArangoDB password: ' ARANGO_PASSWORD
export ARANGO_PASSWORD
```

Keep credentials out of YAML and Git. Set the same configuration and credentials
in each terminal or service that launches HADES. Examples below use `research`
as an example database, not a built-in default. Always select the database
explicitly with `--db` (alias for `--database`). CLI output defaults to JSON on
stdout, with logs and progress on stderr.

For ArangoDB account setup and systemd installation, use the
[system installation guide](docs/installation.md), and for the services as they run
today the [systemd guide](deploy/systemd/README.md). `hades user add` then makes a user
with a database of its own and the identity folder for that user's front end: see
[MCP deployment](docs/mcp-deployment.md). For Python environments,
bindings, and service entry points, use [Python services](services/README.md).
Installing Python packages does not download every model or start services.

## Start with a database

If you already have an authorized research database, use its name and inspect it
before changing anything. To create a new one with credentials authorized to do so:

```bash
hades --db _system db create-database research
hades --db research db schema init --seed empty
hades --db research orient
hades --db research db stats
```

Schema initialization above is for a new database. Do not force a schema reset on
an existing corpus. Choose one of the workflows below to populate it.

`db create-database` and the MCP `create_database` tool create legacy databases,
which no embedding model is bound to. A managed database, bound to one verified
provider and its chunking policy, comes only from `hades db setup run`. It needs the
`registered_providers` and `setup` sections in installation configuration (see
[installation](docs/installation.md#5-install-the-system-config)), loads the
provider's model, and takes every policy value as an explicit flag:

```bash
hades db setup run --database research --provider local-jina --operation-id research-1 \
  --generation g1 --chunking conventional --passage-tokens 500 --overlap-tokens 100
```

Repeat the exact command to retry. `hades db setup inspect --operation-id research-1`
prints the receipt, and `hades db setup diagnose --operation-id research-1` prints an
advisory recovery report; neither loads a model. For an operation the ledger does not
hold, both print `"success": false` with a null receipt and exit 1. See
[Managed databases](#managed-model-bound-databases) for the pieces involved.

### Explore existing knowledge

```bash
hades-viewer serve --mcp-endpoint https://<endpoint>/mcp --identity-dir <identity-folder>
```

The viewer runs on your own machine and is a client of the
[MCP endpoint](docs/mcp-deployment.md). It needs no `hades` program there, only the
endpoint's address and an [identity folder](docs/frontend-workspace.md#the-identity-folder)
with its credential. It shows the one database that the credential holds.

Open the link it prints. It opens the page once, and each start prints a new one on a
new port; see [The link](docs/frontend-workspace.md#the-link) and
[The address](docs/frontend-workspace.md#the-address). Then open a document, a code
file or a search hit, and double-click a node to add what it connects to.

The context tray copies bounded node/edge references and excerpts for an agent.
A copied view link reopens a selected object until the viewer restarts on another
port. The graph page only reads. **Choose folders** opens a screen that puts folders
of your home into the graph; see
[Choose your folders](docs/frontend-workspace.md#choose-your-folders-on-the-page).
See [Knowledge workspace](docs/frontend-workspace.md) for controls and limits.

### Read and review a document

The reading desk has no page at present: `hades-viewer` does not serve `/reading`
until g10 brings it back. Saved readings stay, and the `hades reading` commands and
the MCP tools `reading_context` and `reading_propose` work. They need a daemon for the
reading database: see
[guided-reading setup](docs/guided-reading.md#start-a-reading-workspace). With the
desk, a reading goes like this:

1. **Add a document.** The upload picker reflects the extractor's advertised
   formats, including PDF and DOCX. Optional converter dependencies and source
   limits still apply. The original is archived unchanged.
2. **Bound.** State what the source IS and IS NOT. Choose **Save boundaries and
   start reading** to enter Read and enable highlighting.
3. **Read.** Select text in the saved conversion and classify it as New node, IS,
   Explicit IS NOT, or Question. For PDFs, compare the original beside it.
4. **Review and connect.** Share exact focus with the agent, inspect proposed
   notes and relationships, edit them, and accept or reject the reviewed revision.
5. **Outline and export.** Order accepted notes and export an outline or the JSON
   authorship record, including model origin, human edits, and decisions.

Passage corrections create new session revisions. They do not alter the original
file or silently move earlier evidence anchors. Pins, focus, and proposals persist
separately from accepted knowledge. Scoped polling updates the reading desk;
`reading_context` lets an agent retrieve exact references, and `reading_propose`
lets it submit proposals and pins. Neither polling nor copying a reference starts
an agent turn.

This slice accepts originals up to **8 MiB** and converted surfaces up to **4 MiB**.
It does not automatically embed accepted notes or corrections. See
[Guided document reading](docs/guided-reading.md) for recovery, attribution,
stage requirements, and session limits.

### Import an already graphable document

```bash
hades --db research graphable import paper.md --graph theory --dry-run
hades --db research graphable import paper.md --graph theory --create-graph
```

The importer maps declared structure without rewriting the argument or inventing
interpretive relationships. Identical repeats verify stored rows and add only
missing ones; conflicts stop rather than overwrite reviewed content. New source
versions retain earlier versions. This path accepts graphable Markdown, not a
raw PDF or DOCX, and is currently a CLI operation.

See [Graphable document ingestion](docs/graphable-document-ingestion.md) for the
mapping, source archives, unresolved references, and retry behavior.

### Ingest and search source content

With the extractor and embedder configured, ingest a document into the new
schema's document profile:

```bash
hades --db research ingest /path/to/paper.pdf
hades --db research db query "context and memory" -c default -n 5
```

A document's key comes from its path within the ingested directory (or `--root`),
or from its file name when a file is named on its own. The extension and a
one trailing version such as `v2` are dropped, and `.` and `/` become `_`, so
`docs/plan.md` is `docs_plan`. When that is not a legal ArangoDB key, because the
name holds a space, `&` or a non-English letter or is too long, those characters
become `_` too and a short digest of the path is added: `notes/My File.pdf` is
`notes_My_File__c455e3f3833c0ab6`. Ingesting the same tree again finds each
document by this key and skips it when its content is unchanged. `--id` sets the
key yourself: a trailing version is dropped and `.` and `/` become `_` there too,
and the result must be legal.

A name or `--id` ending in two touching versions, such as `ipv6v2.md`, was once
stored with both dropped (`ip`) and is now stored as `ipv6`. A database that
ingested such a file earlier keeps the old copy, which search still finds and
which goes stale. Ingest the tree again, then list the documents with no recorded
source. Rows another tool wrote can match too, so check each one before purging
it. The purge removes its chunks, embeddings and figures as well:

```bash
hades --db research db aql 'FOR d IN documents FILTER d.source_path == null AND d.source_rel == null RETURN { id: d._id, text: LEFT(d.full_text, 80) }'
hades --db research db purge documents/ip --force
```

For a code repository, use the repository root consistently:

```bash
hades --db research codebase ingest /path/to/project
hades --db research db query "configuration loading" -c codebase -n 5
hades --db research codebase validate
```

Rust, Go, Python, and C/C++/CUDA have dedicated analysis paths or integrations,
with Tree-sitter fallbacks and explicit fidelity reporting. Some paths require
rust-analyzer, gopls, or libclang. See the
[code graph ontology](docs/codebase-graph-ontology.md) and
[code identity rules](docs/code-file-identities.md) before incremental updates.

**Mapped, embedded, and searchable are different states.** Authored `kg_*` writes,
mechanical imports, and accepted reading notes are traversable graph content;
they are not automatically embedded for `db_query`. Semantic retrieval searches
the selected collection profile, usually `default` for documents or `codebase`
for code. Inspect `orient` and `db stats` before interpreting an empty result.
The `--rerank` option is not implemented and exits with an error.

Context windows are sized from the running embedder's reported sequence ceiling, not
from a hardcoded length. See [Long-document embedding](docs/long-document-embedding.md)
for windowing, late chunking, and oversized inputs.

### Managed (model-bound) databases

A managed database is bound when it is created to one verified embedding provider and
one chunking policy, so every vector in it comes from the model its profile names.
Four pieces work together:

- **Verified provider.** `python -m embedding.verified_server`, run as
  `hades-embedder-verified.service`, loads one registered model and serves one
  embedding space, late or conventional, on a private Unix socket. `hades status`
  lists it under `verified_providers` without loading the model. See
  [deploy/systemd](deploy/systemd/README.md#verified-provider-unit).
- **Model registry.** `python -m embedding.registry register` copies an approved local
  snapshot into a private registry and records its MD5 manifest. A provider ID stays
  bound to those files.
- **Setup ledger and profile.** `hades db setup run` creates the database through a
  recoverable ledger and saves its profile: model identity, embedding space,
  generation, and chunking policy. An identical retry resumes, and a changed request
  under the same operation ID is refused.
- **Admission.** `hades ingest`, `hades db query`, the daemon, and MCP read the saved
  profile and refuse a provider that does not match it. Managed databases take
  documents only; code ingestion and `graph-embed` refuse them.

Configure the `registered_providers` and `setup` sections as described in
[installation](docs/installation.md#5-install-the-system-config). The design is in
[database embedding profiles](docs/specs/database-embedding-profiles.md),
[recoverable workspace setup](docs/specs/recoverable-workspace-setup.md), and
[the setup door](docs/specs/db-setup-door.md). For operations, read the
[model-bound recovery contract](docs/operations/model-bound-recovery.md). The worked
installation of September to November 2026 on one laptop is a record:
[its runbook](docs/archive/installation-thinkpad.md#managed-workspace-2026-11-xx) and
[its backup procedure](docs/archive/operations/thinkpad-backup-restore.md#managed-workspace).
A restore recovers a managed database's records, not a ready managed
workspace: ownership rebinding is not yet supported.

## Connect an agent through MCP

`hades daemon --mcp-bind` serves `/mcp` over HTTPS. Each client has its own token
from a clients file, and can have its own certificate. The tools search and read,
walk graphs and manage tasks. A client with its own database account also writes
workspaces there. With provisioning on, a `provision` client can also build a graph.
On the shared login it can create a database and ingest a folder. With its own
database account it can instead map its home folder, upload and read chosen files,
and store its Claude conversations.

Provisioning is opt-in and constrained by database prefixes, allowed source roots,
and ArangoDB permissions. Host-side paths passed to ingestion refer to the HADES
server's filesystem. A client with its own database account is held to that
database instead. A general provisioning endpoint can write directly; a
`--mcp-guided-reading` endpoint denies those direct writes and allows proposals
for human acceptance instead.

See [MCP deployment](docs/mcp-deployment.md) for endpoint setup and scope rules,
and [Daemon protocol](docs/daemon-protocol.md) for the wire contracts. Some
operational measurements in those documents describe a particular workstation;
keep your own addresses, tokens, models, and GPU configuration local.

The viewer binds to loopback only and serves plain HTTP there. The page needs the link that the viewer prints.
The MCP server binds to loopback or private LAN addresses. The MCP
endpoint serves only HTTPS (TLS 1.3 with post-quantum key exchange) and gives each client its own credential and
tier from a clients file; see [MCP deployment](docs/mcp-deployment.md#clients-and-credentials).
A merged change does not update a running service: install the intended binaries,
restart the relevant services, and verify their advertised operations.

## Architecture and repository layout

| Component | Responsibility |
| --- | --- |
| `crates/hades-frontend` | `hades-viewer`: a browser graph explorer and a mapper of the home folder. A client of the MCP endpoint that depends on no other HADES crate. |
| `crates/hades-cli` | `hades` commands, daemon entry point, and MCP transport. |
| `crates/hades-core` | Shared operations, graphable import, guided-reading state, configuration, ArangoDB access, analysis, and ingestion pipelines. |
| `crates/hades-proto`, `proto/` | gRPC contracts and generated Rust bindings. |
| `crates/hades-prefetch` | Graph-aware batch preparation for training. |
| `crates/hades-extractor` | Document extraction service: docling.rs behind the extraction gRPC contract. |
| `services/` | Python embedding, training, and adapters. |
| `config/`, `seeds/` | Configuration templates and runtime schema seeds. |
| `docs/` | User and developer documentation, designs, and audit evidence. |
| `scripts/`, `deploy/`, `services/systemd/` | Validation, packaging, and deployment templates. |

ArangoDB stores persistent graph data and reading records. Extraction and
embedding are separate services. Runtime schema data describes collection
profiles and graph structure. Participant labels record attribution; they are
not a substitute for credentials or authorization.

## Development and validation

```bash
cargo build --locked --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --lib --bins
cargo test -p hades-proto --test proto_types
cargo test -p hades-core --test pipeline
cargo test -p hades-core --test config_integration
```

Database-backed tests need explicit isolated fixtures. After fetching Cargo
dependencies, the runner can provision a private server:

```bash
cargo fetch --locked
python3 scripts/test_isolated_database.py --docker
# Or use a local test-server binary:
python3 scripts/test_isolated_database.py --arangod /path/to/arangod
```

See [Test environments](docs/specs/workstation-specific-tests.md) for Python CPU
contracts, analyzers, resource limits, and optional hardware checks. The
[guided-reading validation](docs/guided-reading.md#focused-validation) checks
proposals, human acceptance, recovery and export against a private database. A
fixture or a stand-in takes the place of the extractor, and no browser runs.
Automated write tests must not use research corpora.

Issues and pull requests are welcome. Explain the behavior changed and the
validation performed, and add a categorized entry under `[Unreleased]` in
[CHANGELOG.md](CHANGELOG.md).

## Research and authorship

HADES grew from research into context engineering, agent memory, and
ontology-grounded retrieval. Todd W. Bucy directs the research and architecture
and owns the resulting codebase, with implementation assistance from AI coding
agents. The current workspace makes that division explicit: the agent can offer
analysis, while the human determines what enters accepted knowledge.

The method drafts are not part of this repository.

## License

[Apache License 2.0](LICENSE).

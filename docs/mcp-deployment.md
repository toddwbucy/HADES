# MCP Endpoint Deployment

How the MCP endpoint is actually run, and what it depends on. The wire
protocol and access tiers are specified in `daemon-protocol.md`; this
document is operational and records measured values from one
reference deployment on 2026-09-12.

## What the endpoint is

`hades daemon --mcp-bind` serves a **curated agent surface** over
streamable HTTP, so a remote agent session consumes HADES without a local
binary. The CLI has roughly 93 subcommands. The MCP surface exposes a small
fraction of them, and that ratio is the point: every tool definition sits in the client's
context for the whole session, so the surface has to earn its size.

| tool | what it does |
|---|---|
| `orient` | collections, counts, shape of a database |
| `db_query` | semantic search — **embeds the query, needs the embedder**. Ranks through a vector index where one is ready, by exact scan otherwise |
| `db_get` / `db_list` / `db_count` | document access |
| `db_figure` | one picture that `db_query` listed, read from an attach root (see `--mcp-attach-root`) |
| `graph_neighbors` / `graph_traverse` | graph walks, bounded depth |
| `smell_report` | recorded code smells for a file |
| `db_lookup` | documents with one value in an indexed field |
| `db_collections` / `graph_list` | the collections, and the named graphs |
| `create_database` / `db_schema_init` | a new database and its empty schema. Provisioning |
| `ingest_start` / `ingest_status` | ingest a folder on the host as a job (provisioning), and ask how it goes |
| `reading_context` / `reading_propose` | read a saved reading, and propose a note (provisioning) |
| `task_list` / `task_show` / `task_create` / `task_update` | kanban board |
| `kg_create` / `kg_add_node` / `kg_add_edge` | create an authored graph and add nodes or links to processed documents |
| `workspace_list` | the workspaces of a database, at most 100, last changed first |
| `workspace_state` | one workspace and its entries (items, pins and notes), in pages |
| `workspace_history` | the events of one workspace, in pages: who wrote what, and when |
| `workspace_create` | a new workspace with a name and a purpose |
| `workspace_rename` | another name or purpose |
| `workspace_add` | 1 to 100 entries in one call, all or none. A pointer is `collection/key`, stored as written. One whose collection or key cannot be a segment of a request path is refused, which adds the keys `.` and `..` to what ArangoDB itself refuses |
| `workspace_change` | an item's excerpt, a pin's note or seen flag, or a note's text |
| `workspace_remove` | marks an entry removed. No tool brings it back |
| `workspace_discard` | hides a workspace from `workspace_list` |
| `workspace_restore` | brings a discarded workspace back |
| `workspace_delete` | erases a discarded workspace, its entries, proposals and history. Refused to an agent entry |
| `workspace_proposals` | the proposals of one status, with their drafts and evidence, in pages |
| `workspace_propose` / `workspace_revise` | stage a draft of a note or a link, or replace a pending one. Nothing reaches the graph |
| `workspace_commit` | writes a pending proposal to the graph. Refused to an agent entry |
| `workspace_decline` | closes a pending proposal. Refused to an agent entry |
| `workspace_retract` | removes the rows a commit wrote. Refused to an agent entry |
| `home_list` / `home_apply` | page and change the stored map of a client's home folder, only for a [client with its own account](#the-home-map). An agent entry reads it and does not change it |
| `home_choose` / `home_put` | choose what is read from the home folder, and take the front end's copy of a chosen file, for the same clients. Both are refused to an agent entry |
| `home_ingest` / `home_forget` | read the chosen files into the client's database, and remove what was read from files that are gone or not chosen, for the same clients. Both are refused to an agent entry, a dry run too |
| `conversation_put` / `conversation_forget` | store and remove parts of the client's own conversations with an agent, for the same clients. Both are refused to an agent entry, a dry run too |

The seventeen workspace tools are listed for every client. The four that read are
open to every client. The others write scratch space in the caller's own database,
never the graph, and need an entry with a database account or an
[agent entry](#agent-entries). The four that decide, `workspace_commit`,
`workspace_decline`, `workspace_retract` and `workspace_delete`, need the account
entry. A commit and a retract write an authored graph. Their arguments, limits and
refusals are in [`daemon-protocol.md`](daemon-protocol.md#commands--workspace).

**Proposals.** An agent entry proposes and revises, its own drafts and its user's,
and reads them all. It cannot commit, decline or retract, its own proposals
included: the call is refused and writes nothing. Its calls log in to ArangoDB as
its user's account, so only HADES's own check on the tier and on what an agent's
credential writes keeps it out of the graph. A note with an edge that
`kg_add_edge` made cannot be retracted, and its workspace cannot be deleted,
except after `db.delete` of that edge on the Unix socket.

The person decides with `scripts/check_workspace_ops.py`, which also checks the
whole step. It takes `--url`, `--token-file` (the person's), `--ca-file` and the
person's `--client-cert-file` and `--client-key-file`, then one command:
`pending`, `commit PROPOSAL --revision N`, `decline PROPOSAL --revision N
[--reason T]`, `retract PROPOSAL --revision N`, or `roundtrip --agent-token-file F`
with `--agent-client-cert-file` and `--agent-client-key-file`. `roundtrip` writes
to the person's own database and takes its rows back. When it fails it names what
is left and removes nothing more.

```bash
python3 scripts/check_workspace_ops.py --url https://<host>:<port>/mcp \
  --ca-file ca.pem --token-file laptop.token \
  --client-cert-file laptop.crt --client-key-file laptop.key pending
```

Every call is serialized to the daemon frame format and routed through the
same parse/authorize/dispatch path the Unix socket uses, under an Agent ceiling
with optional provisioning, and the two workspace tiers for the entries that hold
them. No tool here can reach an Admin-tier command even if one were mounted by
mistake.

**What an agent can change.** `kg_create`, `kg_add_node`, and `kg_add_edge`
write authored graph rows in collections dedicated to the named graph. An edge
may connect authored nodes to existing `documents` or `codebase_files` rows.
`ingest_start` still rewrites the rows and edges its source files own; it does
not replace authored rows. An authored edge can become dangling if an ingested
endpoint is later deleted. `home_apply` writes only the three collections of the
home map, and `home_choose` only its choices. `home_put` writes a kept copy and
marks its row. `home_ingest` writes the rows that it reads from chosen files, and
`home_forget` removes only such rows. `conversation_put` and `conversation_forget` write
and remove only parts of conversations, with their passages and links, and the mark of a
forgotten one. The [Data Ownership](codebase-graph-ontology.md#8-data-ownership)
section describes the remaining source and adapter ownership boundaries.
A client whose entry is an [agent entry](#agent-entries) can change only
workspaces, and none of the above.

### Create and extend a graph over MCP

With provisioning enabled for a database prefix such as `example_`, and with the
token of a `tier: provision` client, call the tools in this order (an agent entry
is refused every write below):

1. `create_database {"name":"example_research"}` for a new database. It creates a
   legacy database with no bound embedding model; there is no MCP setup operation, and
   managed databases come only from the CLI's `hades db setup run`. Run
   `db_schema_init {"db":"example_research","seed":"empty"}` if document
   ingestion will use that database.
2. `kg_create {"db":"example_research","name":"research"}` creates
   `research_nodes`, `research_edges`, and a named graph. It also makes
   `documents` and `codebase_files` available as link endpoints.
3. `kg_add_node {"db":"example_research","graph":"research","key":"claim_1","data":{"title":"A claim"}}`
   creates `research_nodes/claim_1`.
4. `kg_add_edge {"db":"example_research","graph":"research","key":"support_1","from":"research_nodes/claim_1","to":"documents/paper_1","data":{"relation":"supported_by"}}`
   links it to an existing processed document. Both endpoints must already
   exist; use the document `_id` returned by `db_get` or `db_list`.

`ingest_start` can populate the document side before or after `kg_create`, but
its path is still on the HADES host, under an allowed ingest root. Graph nodes
and edges are readable through `db_get`, `graph_neighbors`, and
`graph_traverse`. Semantic `db_query` searches ingested document/code chunks;
authored nodes are not embedded by these tools.

## Verify the deployed workflow

A merged PR or a successful build does not update a running daemon. After
installing a release and restarting the service, check its actual `tools/list`.
It must advertise `kg_create`, `kg_add_node`, and `kg_add_edge`, and from g8 the
seventeen `workspace_*` tools. A database in
`--mcp-dbs` still cannot receive provisioning writes unless its name also matches
`--mcp-db-prefix`. A client with its own database account is the exception: it
is held to that one database, whatever the prefix says (see
[Client accounts](#client-accounts-one-database-for-each-client)). Keep
instance-specific service flags outside the repository.

Run the opt-in workflow check on the HADES host, with an explicit **new** database
name under a configured provisioning prefix and an allowed local source directory.
It creates that database, so `--token-file` must hold the token of a
`tier: provision` client without an `arango_user`. A client with its own database
account creates none and cannot pass it. The script stops at its first step, says
why, and writes nothing. Use the
[account client check](#check-an-account-client) for that one. With
`--mcp-require-accounts` every client has an account or is an agent of one, and an
agent provisions nothing, so this check cannot run at all, and steps 1 and 2 of
the account client check are what remains. When the entry lists a certificate, give
the script [the certificate and its key](#certificates-for-the-check-scripts) too.

```bash
python3 scripts/check_mcp_workflow.py \
  --url 'https://<mcp-host>:10443/mcp' \
  --token-file '<this-client-token-file>' \
  --ca-file '<endpoint-certificate>' \
  --database example_mcp_check_001 \
  --fixture-root '<allowed-source-root>' \
  --output /tmp/hades-mcp-check.json
```

The daemon serves HTTPS itself (s11), so the checker accepts only `https://`
URLs. `--ca-file` names the endpoint's certificate when it is self-signed. Over
an SSH tunnel, use `https://127.0.0.1:11443/mcp` after forwarding that port to
the daemon's bind address: the certificate names `127.0.0.1` for this. The
checker does not use environment proxies for a loopback URL. It needs Python
built on OpenSSL 3.5 or later, for the post-quantum key exchange.

The checker account needs write and search (execute) permission on the fixture
root to create fixtures. The daemon account (`hades` in the shipped system
service) needs traversal through that root and every parent, plus read access
to the fixture file. Use a directory visible
inside the service's filesystem namespace, not `/tmp` when `PrivateTmp=true`.
The checker creates only synthetic public test text, with directory mode `0755`
and file mode `0644`, even under a restrictive umask. It changes no permissions
on the supplied root or existing files.

This sends every database operation through MCP. It verifies database creation,
empty-schema initialization, graph/node/edge creation, duplicate protection,
actual text extraction and embedding, semantic retrieval, and traversal from
an authored node to the ingested document. It fails before graph writes if the
server lacks the tools or the database already exists. It creates a synthetic
fixture under the supplied root and retains that fixture and database for
inspection; reruns require a new database name. A timed-out ingestion may still
run, so inspect the recorded `job_id` before retrying. The script does not alter
service configuration or delete databases. Run its local tests with:

```bash
python3 -m unittest discover -s scripts/tests -p test_mcp_workflow.py
```

Custom graph definitions must retain the exact authored layout if MCP will extend
them. For chunk-level retrieval links, use a separate edge collection and a
combined traversal graph, as described in the
[graphable-document mapping](graphable-document-ingestion.md#graph-mapping).
Authored-node insertion and successful document embedding remain separate checks.

## Running it

```bash
hades daemon \
  --database WeaverTools_v3 \
  --socket   ~/.local/share/hades/run/hades.sock \
  --mcp-bind <lan-ip>:10443 \
  --mcp-clients-file ~/.config/hades/mcp-clients.yaml \
  --mcp-tls-cert ~/.config/hades/mcp-tls.crt \
  --mcp-tls-key  ~/.config/hades/mcp-tls.key \
  --mcp-dbs WeaverTools_v3,hades_memories
```

- `--mcp-bind` accepts loopback, RFC1918 or IPv6 unique-local (fc00::/7) only. It requires the clients file
  and both TLS files, and startup fails closed when any of them is missing,
  empty or invalid, before the listener opens.
- `--mcp-dbs` scopes what the endpoint serves. Anything not listed is
  refused, except that with provisioning on, every existing database whose
  name matches `--mcp-db-prefix` is served as well (below). Writes stay
  ACL-gated on the ArangoDB user regardless.
- The endpoint serves **HTTPS only**, with TLS 1.3 and post-quantum key
  exchange (below). A plain HTTP request gets
  `400 this endpoint serves only https`.
- `--mcp-token-file` was retired in s11. Giving it, or `HADES_MCP_TOKEN_FILE`,
  stops startup with a message naming `--mcp-clients-file`.

### Clients and credentials

Each client has its own entry in the clients file: a name, a tier and the
SHA-256 of its bearer token. The file never holds a token, so a copy of it
grants nothing.

[`hades user`](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)
writes the entry of a client that has its own ArangoDB account, and the entry of an
[agent](#agent-entries) of one. An entry of neither kind is written by hand, as here.

```yaml
clients:
  - name: laptop
    tier: read
    token_sha256: <64 lowercase hex>
    default_db: research_kg   # optional
    # arango_user: laptop     # optional: see "Client accounts" below
  - name: reader
    tier: read
    token_sha256: <64 lowercase hex>
    # agent_of: laptop        # optional: see "Agent entries" below
```

That file suits the command above, which grants no provisioning. A client that
builds its own graph gets `tier: provision`, and the daemon must then also be
given `--mcp-db-prefix` and `--mcp-ingest-root` (see
[Provisioning](#provisioning-letting-a-client-build-its-own-graph)).

- `read` is the agent tier: search, read, `db_figure`, the task tools. An agent
  entry is refused the two task tools that write.
- `provision` is the agent tier plus this endpoint's provisioning limits
  (`--mcp-db-prefix`, `--mcp-ingest-root`). On an endpoint without both flags,
  a `provision` client stops startup rather than being lowered to `read`.
- Writing workspaces does not come from the tier. It comes with an `arango_user` or
  an `agent_of` ([below](#agent-entries)).
- No client gets the admin tier over the network.
- The endpoint-wide flags (`--mcp-dbs`, the prefixes and roots,
  `--mcp-guided-reading`, the Origin allowlist) apply to every client, except
  that the database list and the prefixes add nothing for a client with its own
  account ([below](#client-accounts-one-database-for-each-client)) or for its
  agents.
- A name is 1 to 32 characters of `a-z`, `0-9`, `-` and `_`, starting with a
  letter or digit. Names and hashes are unique. An unknown field is an error.
- An error about the file does not repeat what the file holds, other than names
  that follow the rule above. It names the file and the client, or `entry N`
  (counted from 1) when the entry has no valid name. For a file that is no client
  list it gives the line and the column where it can.
- A token has its place in no field of this file: `token_sha256` takes its hash.
  A token typed on another line is not always caught. As a `default_db` it can be a
  valid database name. It then loads, `hades user list` shows it as one, and the
  daemon's log can show it too.
- Each tool call logs one `mcp tool call` line with `caller=<name>`, and every
  log line of the request carries the name in its `request` span.

`default_db` is optional and gives a client its own default database. These
rules are for a client with neither an `arango_user` nor an `agent_of`, and none of
them opens a database that an [account client owns](#a-database-a-client-owns-is-closed-to-the-others):

- A call runs against the database it names, else its client's `default_db`,
  else the endpoint's `HADES_DATABASE`.
- The two reading tools, `reading_context` and `reading_propose`, never fall
  back to `HADES_DATABASE`. A client with no `default_db` names the database in
  `db`, or the call is refused with ``this credential has no database of its own,
  and a reading call runs only against a named one: `db` was empty (served:
  ...)``. The list is the one the rules below describe, followed by the
  provisionable prefixes on an endpoint that has them. A reading call that names
  `HADES_DATABASE` reaches it like any other call. An empty or blank `db` is not
  "no database": it is refused as an invalid name.
- A client may read the endpoint's set (`HADES_DATABASE`, `--mcp-dbs`, and on a
  provisioned endpoint any name under a prefix) plus its own `default_db`. A
  default adds a database for its own client and removes nothing, so
  `HADES_DATABASE` stays readable by every client. Another client asking for
  that default is refused unless the endpoint serves it to every client or
  that client names the same `default_db`.
- A refusal lists only the databases this client can read. Another client's
  default appears there only when this client can read it too: the endpoint
  serves it to every client, or both clients name it.
- The name follows the database-name rule, `[A-Za-z0-9_-]`, 1 to 64
  characters, checked at startup. Whether the database exists is not checked,
  as for `HADES_DATABASE`, so a misspelled name starts cleanly. Then `orient`
  reports the name it resolved (`data.database`) with every count at zero, the
  journal names it when the pool opens (`ArangoDB client pinned ... db=<name>`),
  and reads fail with ArangoDB's `database not found (error 1228)`, which does
  not name it.
- The `hades` ArangoDB user needs a grant on it, as for any `--mcp-dbs` entry.

Make a token and its hash. The hash is of the exact token, with no newline:

```bash
t=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
printf %s "$t" | sha256sum      # the token_sha256 for the clients file
printf '%s\n' "$t" > ~/.config/hades/<client>-token && chmod 600 ~/.config/hades/<client>-token
```

Give the client its token and keep only the hash on the server. The file is
read at startup: restart the daemon to add a client, and delete an entry to
revoke one. For a client with an account, `hades user add` and
`hades user remove` do both, and the restart is still yours.

`hades user` rewrites the file whole. It keeps the other entries and no comment.
It refuses the file when another user than the one who runs it owns the file or the
folder that holds it, or when the group or others can write either. So
`sudo hades user` refuses the file in an operator's own `~/.config/hades` that the
example above names, and leaves it as it is. The layout it takes is in
[the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client).

`hades user remove` takes the entries of a user's agents out too. When you revoke a
user by hand, delete them yourself, or the daemon does not start
([Agent entries](#agent-entries)).

#### Agent entries

An entry with `agent_of` is an agent that works for a user. It names the user's
entry, by its `name` and not by its account. The user's entry must have an
`arango_user` ([Client accounts](#client-accounts-one-database-for-each-client)):

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    arango_user: laptop
    default_db: laptop_kb
  - name: reader
    tier: read
    token_sha256: <64 lowercase hex>
    agent_of: laptop          # its calls run in laptop_kb
```

An agent has a name and a token of its own, and it may list a
[certificate](#client-certificates) of its own. A user may have more than one
agent. The order of the entries does not matter.

One command makes the entry and the agent's token, and one takes the entry out. Restart
the daemon after each:

```bash
hades user agent add reader --of laptop --token-file ./reader.token
hades user agent remove reader
```

`--identity-dir <folder>` in place of `--token-file` makes a certificate with the token.
The steps, and what `hades user rotate`, `transfer`, `remove` and `list` do with agents,
are in [the runbook](../deploy/systemd/README.md#an-agent-of-a-user).

**An agent's calls log in to ArangoDB as its user**, whose account can write the
whole database. So HADES's own checks are the only wall between an agent and its
user's graph ([Client accounts](#client-accounts-one-database-for-each-client)).

Five rules are checked at startup. Each error begins
`MCP client '{name}' in {path}: ` and ends with one of these:

| Rule | The error ends with |
|---|---|
| It has no `arango_user` | `agent_of and arango_user cannot both be set: an entry is a user or an agent of one` |
| It has no `default_db`, not even its user's | `an agent entry has no default_db: its calls run in its user's database` |
| It has `tier: read` | `an agent entry has tier read: provisioning is held for its user` |
| `agent_of` is text in the form of a client name. A blank value or a number is refused too | `agent_of is not a client name: 1 to 32 characters of a-z, 0-9, '-' and '_', starting with a letter or digit` |
| `agent_of` names an entry that has an `arango_user`, so not another agent and not itself | `agent_of names no entry with an arango_user` |

What each kind of entry holds:

| Entry | Reads | Workspace writes | Decisions and `workspace_delete` | `task_create`, `task_update` | Provisioning |
|---|---|---|---|---|---|
| with `arango_user` (a person) | its own database | yes | yes | yes | with `tier: provision`, except `create_database` |
| with `agent_of` (an agent) | its user's database | yes | no | no | no |
| with neither (shared) | the served databases and its `default_db`, but none that a person's entry owns | no | no | yes | with `tier: provision` |

An agent that calls a tool it does not hold gets `ACCESS_DENIED`:

- `workspace_delete`: `workspace delete is held for the credential that owns database 'laptop_kb'. This credential is an agent of 'laptop'.`
  `workspace_commit`, `workspace_decline` and `workspace_retract` answer the same
  with their own word.
- `task_create` and `task_update`: `an agent credential writes only the workspace collections of database 'laptop_kb'. 'task.create' writes outside them.`
  with the name of the command.
- the fourteen provisioning tools: `Agent session cannot invoke Provisioning-tier command on this endpoint`.
  With `--mcp-guided-reading`, all of them but `reading_propose` get
  `guided reading permits proposals, not direct graph or ingestion writes`.

A client with neither field gets
`workspace writes are held for a credential with its own database account. This credential has none.`
for each of the thirteen tools that write or decide. Guided reading itself refuses
no workspace tool.

Every workspace write is recorded with the name of the entry that made it, its role
and the user it acts for, so `workspace_history` tells a user's own writes from
those of each agent.

**To remove an agent**, use `hades user agent remove` and restart. **To remove a user**,
use `hades user remove`, which takes the entries of its agents out as well, and restart.
By hand, remove the user's entry and the entry of every agent that names it. With an agent
entry left behind, its `agent_of` names no entry and the daemon does not start. Do
not take only the `agent_of` line out of an entry: without it the entry is an
ordinary client on the shared login, and its token still works. (With
`--mcp-require-accounts` such an entry stops startup instead.) The same holds
[before a rollback](#turn-it-on-without-a-lockout) to a `hades` from before g8.

### Client accounts: one database for each client

A client may name its own ArangoDB account. Its calls then log in as that
account instead of the daemon's shared login, and it holds one database, its
`default_db`. ArangoDB's grants are then what keeps it inside that database, and
HADES checks the same thing before any login is used.

`hades user add` makes all of it: the account, the database, the password file and
the entry. `hades user` also lists, transfers, rotates and removes. The steps are in
[the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client).
This section says what the daemon does with the result.

**A user's [agents](#agent-entries) log in as that same account.** ArangoDB cannot
tell an agent's call from its user's, and the account has `rw` on the whole
database. So in this build HADES's own checks are the only wall between an agent and
its user's graph: the tier check, and the check that an agent's credential writes
only the workspace collections. An agent has no ArangoDB account of its own yet.

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    arango_user: laptop       # the ArangoDB account its calls run as
    default_db: laptop_kb     # the one database it holds
  - name: reader
    tier: read
    token_sha256: <64 lowercase hex>
```

These rules are checked at startup, and an error names the client:

- `arango_user` is 1 to 32 characters of `a-z`, `0-9`, `-` and `_`, starting
  with a letter or digit. A value that breaks this rule is not repeated in the
  error, in case a password or token was pasted into the field.
- `root` and `hades` are reserved.
- No two entries share an `arango_user`.
- An entry with an account shares its `default_db` with no other entry, with or
  without an account. The error names both clients. Entries without an account
  may still share one.
- The `default_db` of an entry with an account cannot start with `_`, because
  those names are ArangoDB's system databases and `rw` on `_system` reaches every
  database that has no explicit grant.
- `default_db` is still optional. A client with an account and no `default_db`
  holds no database yet, and every call it makes is refused, as is every call of
  its agents.

#### Password files

The clients file never holds a password. Each account has its own file,
`<dir>/<arango_user>.password`, and the daemon takes the folder from
`--mcp-users-dir` or `HADES_MCP_USERS_DIR`. A relative path stops startup,
because it would name a different folder from each working directory. The operator
makes the folder once: root-owned, group `hades`, mode 0750 (the layout is in
[the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)).
`hades user`, run as root, writes each file into it: root-owned, with the folder's
group, mode 0640. The content is the password. One trailing newline is removed, and
everything else is part of the password. An agent entry has no file: it gets its
user's login.

The daemon reads every file once, before the listener opens. It refuses to start
when:

- a client has an `arango_user` and no folder is set
- the file is missing, or cannot be read (this includes a file that is not UTF-8)
- the file is not a regular file (a symbolic link is refused, not followed)
- the file has any permission for others
- the file holds no password

Each refusal names the client, and each one about a file names its path. None of
them shows the content. The daemon checks nothing else about the file: not its owner
and group, not its group permissions, and not the folder's owner, group and mode.
`hades user` checks the folder's owner and mode each time it runs.

Startup does not log in to ArangoDB. A wrong password, or a missing `rw` on the
account's own database, shows on the client's first call, not at startup.
The daemon does not check the `none` grants or look for extra grants
([below](#what-the-account-needs-in-arangodb)), so a call that succeeds does not
show that they are right. `hades user list` does [check them](#check-the-grants).
Restart the daemon after changing a password.

With `--mcp-require-accounts`, an entry with neither an `arango_user` nor an
`agent_of` stops startup.
`HADES_MCP_REQUIRE_ACCOUNTS` sets it from the environment. `y`, `yes`, `t`,
`true`, `on` and `1` turn it on. `n`, `no`, `f`, `false`, `off` and `0` turn it
off. Case does not matter. Any other value stops startup.

Both flags need `--mcp-bind`, and a value from the environment counts as the
flag being given. With `HADES_MCP_BIND` unset, setting `HADES_MCP_USERS_DIR` or
`HADES_MCP_REQUIRE_ACCOUNTS` (even to `false`) stops the daemon at startup. The
error says `the following required arguments were not provided` and names
`--mcp-bind`. Leave both out of the environment file of a daemon that serves no
MCP endpoint.

#### What an account client can reach

It reads and writes its own database only. `HADES_DATABASE`, `--mcp-dbs` and the
prefixes add nothing for it. A call that names no database runs against its
`default_db`. Each call runs as the account, over a connection pool kept for that
account and database, and an ingest it starts runs in a child process that logs
in as the same account. Its agents reach that database and no other, through the
same pool, and [hold less in it](#agent-entries).

A call that names any other database is refused with
`database '{name}' is not held for this client (held: {own})`. A client that
holds no database gets `this client holds no database` for every call. An agent
gets the same two refusals, about its user's database.

`create_database` is refused, the client's own database name included. A
`tier: provision` client that holds a database gets
`a client with its own database account holds one database and creates none; '{name}' was not created`.
One that holds none gets `this client holds no database`, and a `tier: read`
client that holds one is stopped by its tier first.

The twelve provisioning writes (`db_schema_init`, `kg_create`, `kg_add_node`,
`kg_add_edge`, `reading_propose`, `home_apply`, `home_choose`, `home_put`,
`home_ingest`, `home_forget`, `conversation_put` and `conversation_forget`) need
`tier: provision` and land only in the client's own database. A call that names another database gets
the "not held" refusal above. The service layer checks again and would refuse
with `'{command}' runs only in this client's own database '{own}'; '{name}' is not it`.
A `tier: provision` client still needs the endpoint started with provisioning
on, as above, even though the prefix does not apply to this client.
`ingest_start` is refused to a client with an account, whatever the path is: `a client
with its own database account reads its files through the home map, and holds no ingest
by path. home_ingest starts a read of the chosen files`. The ingest roots and the
picture folders of the endpoint are shared by all clients, so none of them is open to
an account. A document that such a client ingested by path before keeps its text, and
its pictures are refused as `outside_attach_root`. A `tier: read` client with an account can still write tasks into its own database, and write and delete
workspaces there. An agent of it can write workspaces, and no task.

#### The home map

`home_list` and `home_apply` read and write the map of a client's home folder:
one row for each folder and file, with names, sizes and times and no file
content. The map is in the client's own database.

- `home_list` works for either tier, and for an [agent](#agent-entries) of the client.
- `home_apply`, `home_choose`, `home_put`, `home_ingest`, `home_forget`,
  `conversation_put` and `conversation_forget` need
  `tier: provision` on the
  client's entry, and an endpoint
  started with provisioning on (`--mcp-db-prefix` and `--mcp-ingest-root`). A
  `tier: read` client is stopped by its tier, with an account or without one, and so is
  an agent: the map is written, files are chosen, sent and read, and readings are
  forgotten, with its user's credential.
- A client without an account that gets past its tier is refused with
  `ACCESS_DENIED` and `the home map is held only for a client with its own database account, and this connection has none`.

`conversation_put` and `conversation_forget` take the user's talks with Claude Code from
[`hades-viewer conversations`](frontend-workspace.md#read-your-claude-conversations). The
endpoint logs neither the text nor the names in a call. What the front end did not
recognize as a secret is in the text, in the user's own database and in its backups.

A new database has no collections for the map. Both calls then fail with
`NOT_FOUND` and a message that starts with
`this database holds no home map collections`. No MCP operation makes them. For a
new user, `hades user add` takes the file with `--schema`, in place of its built-in
schema for code. For a database that exists, an operator applies the schema file on
the backend host, from a checkout of this repository, logged in as that user's own
account:

```bash
read -rs ARANGO_PASSWORD && export ARANGO_PASSWORD   # the password of laptop
ARANGO_USERNAME=laptop hades --db laptop_kb schema apply config/schemas/home.yaml
unset ARANGO_PASSWORD
```

The shared `hades` login cannot do this: it must hold `none` on that database
([below](#what-the-account-needs-in-arangodb)).

The command refuses a database that is in use. That means one of these
collections already holds a row: `documents`, `chunks`, `embeddings`,
`home_folders`, `home_files`, `home_choices`, `home_contains_edges`,
`home_reading_edges`, `conversations`, `pull_requests` or one of the three
`conversation_*_edges`. The refusal names the collection. Rows in the `codebase_*`
collections do not count, so a database that holds only ingested code needs
nothing more. For a database that is in use, add `--force`. One that got the file before
the conversations were in it needs that once more. Collections and graphs that exist are
then kept, a missing lookup index is added, and no document outside `hades_schema` is
written. A named graph that exists, such as `home_map`, gets the edge definitions that it
lacks, so that a walk by the graph follows the links of conversations. No definition or
vertex collection of it is removed or changed. One with the same edge collection and other
vertex collections is left as it is, and the output names it under
`named_graph_edges_differing`. Under a proxy-only deployment the proxy refuses the adding
of a definition, so the apply passes, names it under `named_graph_edges_missing` and warns
that a walk by the graph does not follow that edge. In `hades_schema`, the rows of this file replace
those with the same key, with or without `--force`. The `relation_order` of a
schema applied before is one of them.

The two map relations are not in the file's `relation_order`, so a graph load
and training do not see the map.

#### Each user's own folder

The endpoint can keep a copy of each file that a user chose and uploaded, with
`home_choose` and `home_put`
([Choose and upload](frontend-workspace.md#choose-and-upload)). Each client with an account and a `default_db` has its own folder for them:

```text
<user files dir>/      the operator makes it: the daemon's Unix user, mode 0700
  <default_db>/        the daemon makes the rest, folders 0700 and files 0600
    lock
    home/
      <key>            one kept copy, under the key of its row in the home map
      <key>.part       an upload under way
```

Four settings, each with its flag and its environment variable. The first needs
`--mcp-bind`, and the other three need the first:

| Flag | Environment | Default | Meaning |
| --- | --- | --- | --- |
| `--mcp-user-files-dir` | `HADES_MCP_USER_FILES_DIR` | none | the folder, an absolute path. Without it no file is kept |
| `--mcp-user-file-max-mib` | `HADES_MCP_USER_FILE_MAX_MIB` | 256 | the largest file, 1 to 512 MiB |
| `--mcp-user-files-max-mib` | `HADES_MCP_USER_FILES_MAX_MIB` | 20480 | the most that one user's files hold together, 1 MiB or more |
| `--mcp-user-files-reserve-mib` | `HADES_MCP_USER_FILES_RESERVE_MIB` | 10240 | what stays free on that disk, 0 turns it off |

A system unit uses `/var/lib/hades/user-files`, and a user unit
`~/.local/share/hades/user-files`. [deploy/systemd/README.md](../deploy/systemd/README.md#the-mcp-endpoint-is-off-by-default)
says how each is made. The daemon checks the folder at startup and refuses to start
when:

- the path is not absolute, or is not a folder
- the folder belongs to another Unix user than the daemon's
- its mode is not exactly 0700
- it overlaps an `--mcp-ingest-root` or an `--mcp-attach-root`: one inside the other
  or the same folder, with links resolved. A root that the other settings leave
  unused counts too
- one of those roots cannot be resolved, for example because its links run in a loop
  or the daemon's user may not enter a folder on the way. A root that does not exist
  yet is no such case

Startup also removes the unfinished uploads of each account client, once the endpoint
holds its address and before it serves a request. A second daemon that is started on
the same address or the same Unix socket fails before that.

An upload past a limit is refused with `UPLOAD_REFUSED` and a reason: `too_large` for
the file, `quota` for the user, `no_space` for the reserve. Toward the user's limit a
file counts at least 4 KiB, and one user holds at most 250,000 files.

**Who can read the files.** On the host, the daemon's Unix user and `root`. The
extractor of the shipped units runs as the same Unix user as the daemon. Over MCP,
`db_figure` shows a client the pictures in its own folder, and in no other user's. An
[agent](#agent-entries) of a user sees that user's pictures, as it reads that user's
database.
Only `home_ingest` reads the folder, for the user it belongs to. No ingest by path
does. `ingest_start` refuses a path that is in the user
files dir, that is the dir itself or that is around it, also through a shared folder
that was turned into a link after startup. `db_figure` checks such links as well. When
the user files dir itself is gone, both refuse every path until it is back. None of
this limits the daemon's Unix socket or the `hades` CLI, whose caller is on the host.

**What runs over an uploaded project.** Nothing of it. `home_ingest` parses code inside
the ingest process, and starts no build tool, no language server and no git. A project
that a user uploads can therefore not run a build script or a plugin on the host. The
links between files are those that the parsers find, which is less than a language
server finds. A file that ends the process, for example for lack of memory, is named by
the next read, which goes on with the others. The daemon's log then has the job, the exit
code and the signal, and no text of the process, because that can hold names.

**What is kept and what is not.** The copies are in no database, so a backup of the
databases does not hold them. HADES does not remove a user's folder when the user's
database is dropped. The operator then removes `<user files dir>/<database>`.

**After each start** the daemon compares each user's rows with that user's folder, in
the background. A copy that no choice covers is removed. A row whose copy is not there
is no longer marked as kept, and the next `hades-viewer map upload` sends the file
again. The daemon does nothing when the database or the folder cannot be read, or when
the database holds no map yet, and tries a failure again for about seven hours. The log
gives numbers and no names:

```text
files were marked as kept, and their copies are not in the folder of the users' files ... cleared=412
```

When you did not expect that line, look whether the disk of the folder is mounted.
Mount it and restart the daemon. Copies that are there again are found by the next
upload without being sent.

**After a database is restored.** The rows are then older than the copies.

1. Stop the daemon before the database goes, and start it only when the restore is
   complete: `systemctl stop hades-daemon`. A daemon that starts on half a map removes
   the copies of the rows that are not back yet. Those files are then sent again.
2. When the database comes back under another name, the user's folder has another name
   too. Before the start, rename `<user files dir>/<old name>` to the new `default_db`.
   Without that every file is sent again, and the old folder stays until you remove it.
3. Start the daemon. It removes the copies of files that the restored map does not
   hold.
4. Each user runs `hades-viewer map` and then `hades-viewer map ingest`.

**When `--mcp-user-files-dir` is to name another folder.**

1. Stop the daemon.
2. Make the new folder as the first one was made: the daemon's user, mode 0700.
3. For the system unit, let the daemon write there. Its `ProtectSystem=strict` leaves
   every folder that the unit does not name read-only. Run
   `systemctl edit hades-daemon` and add the new folder, which must exist by now. The
   line adds to the folders of the unit and takes none away:

   ```ini
   [Service]
   ReadWritePaths=/srv/hades-user-files
   ```

   Then run `systemctl daemon-reload`. The user unit has no such protection and needs
   no override.
4. Move each user's folder into it, for example with `cp -a`, which keeps owner and
   mode. Or leave them, and each user sends all files again.
5. Change the setting and start the daemon.
6. Remove the old folder. It still holds the users' files, and nothing cleans it any
   more.

#### A database a client owns is closed to the others

The `default_db` of an account client is refused to every other client of the
endpoint except its own agents, one without an account included, even when it is
listed in `--mcp-dbs`, matches a prefix or is `HADES_DATABASE`. Here a client
without an account is one with neither an `arango_user` nor an `agent_of`:

- A call from a client without an account that names it gets the ordinary
  `database '{name}' is not served by this endpoint (served: ...)` refusal, and
  the database is left out of the served list. The advice in that message to add
  it to `--mcp-dbs` does not help here.
- `create_database` under that name gets
  `this endpoint may not create database '{name}'. Permitted prefixes: ...`,
  even where a prefix matches.
- A provisioning write that names it gets the "not served" refusal above. The
  service layer checks again, but the first refusal is the one a client sees.
- If it is `HADES_DATABASE`, a client without an account and with no `default_db`
  has every call that names no database refused. `create_database` is the exception,
  because it takes only the name of the new database: a `tier: provision` client
  without an account can still create a permitted name that no client owns.

So an entry without an account behaves as it did before in every way but one: it
cannot read, write or create a database that an account client owns.

**Ownership lasts as long as the entry.** HADES treats a database as owned only
while an entry with an `arango_user` names it. Remove that entry, with the entries
of its agents (the daemon does not start while one is left), and restart, and
HADES serves the database again to clients on the shared login if it is listed in
`--mcp-dbs`, matches a prefix, is `HADES_DATABASE` or is another entry's
`default_db`. Only the ArangoDB grant then stands. Give a client's database a name
that is in none of those places. `hades user remove` removes these entries and leaves
the database and that grant.

#### What this does not cover

HADES checks only the clients of the MCP endpoint. The daemon's Unix socket and the
`hades` CLI are not among them. They run on the shared `hades`
login, the socket and the CLI can run raw AQL, and HADES does not stop them from
opening a database that an account client owns. The explicit `none` grant for
`hades` on that database is the only wall on that side.

#### What the account needs in ArangoDB

`hades user add` sets these grants:

- `rw` on its own database.
- `none` on `_system`.
- No other grant.
- On that database, an explicit `none` for the shared `hades` account. `rw` on
  `_system` reaches every database that has no explicit grant.

It runs as root against ArangoDB's own socket, because both proxies refuse
`/_api/user` ([the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)).
It refuses a socket that the config names as a route, before it reads the root
password, unless that is `/run/arangodb3/arangodb.sock`.
It sets the shared account's `none` before it makes the database, so there is no
moment at which that account can open it. A grant that is wrong later is put right
by setting it (`PUT /_api/user/<account>/database/<database>`). Removing the shared
account's grant instead would give that account full access through `_system`.

The command makes the database as ArangoDB's `root` and never takes over one that
exists. ArangoDB gives the login that creates a database `rw` on it, so a database
made with `hades db create-database` is open to the `hades` login.

The grants bind only while ArangoDB's `server.authentication` and
`server.authentication-unix-sockets` are both on
([Proxy-only ArangoDB](../deploy/systemd/README.md#proxy-only-arangodb)). With
either off, a login on the socket is not held to them.

#### The mark

Each database that `hades user add` makes holds one document, `hades_user_mark/mark`.
It has the `setup_id` of the setup that made the database, the `owner` (the user's
name, or null when no user owns it) and `made_at`. `hades user transfer` moves a
database only when a file of the command names it and the mark agrees with that
file. The mark alone proves nothing, because the user holds `rw` on the database
and can rewrite it. It gives no access either: the grants decide that.

#### Check the grants

`hades user list` compares the grants of every client that has an account with the
list above, tries each login on its own database, and exits non-zero when something
differs. To ask ArangoDB yourself, run this on its own socket. `curl` asks for each
password, so none is on the command line.

First read what is configured, as ArangoDB's `root`:

```bash
s=/run/arangodb3/arangodb.sock
curl -s --unix-socket "$s" -u root "http://localhost/_api/user/hades/database?full=true"
curl -s --unix-socket "$s" -u root "http://localhost/_api/user/laptop/database?full=true"
```

`result` has one entry for each database, and its `permission` is the configured
grant. `undefined` means that no explicit grant is set.

- For `hades`, `laptop_kb` must be `none`. `undefined` is not enough.
- For `laptop`, `laptop_kb` must be `rw`, `_system` must be `none`, and no other
  database, nor the `*` entry for all the rest, may be `ro` or `rw`.

Then try the wall. Each command prints only the HTTP status:

```bash
try() { curl -s -o /dev/null -w '%{http_code}\n' --unix-socket "$s" -u "$1" "http://localhost/_db/$2/_api/collection"; }
try laptop laptop_kb      # 200
try laptop _system        # 401 or 403
try laptop <another-db>   # 401 or 403
try hades <served-db>     # 200
try hades laptop_kb       # 401 or 403
```

`<another-db>` is any other database that exists, and `<served-db>` is one the
endpoint serves on the shared login. A wrong password also answers 401, so a
refusal counts only when the same login and password got the 200. If a refusal
line answers 200, the grant is wrong or authentication is off.

**Without a password prompt.** `scripts/arango_login.py` reads each password from
a file that others cannot read. Run it as root. The root password file and the
users folder are closed to an ordinary login. Its `get` mode reads the configured
grants. The root password file is one that you make, with mode 0600:

```bash
python3 -I scripts/arango_login.py get --user root --password-file <root-password-file> \
  --path '/_api/user/hades/database?full=true'
```

Its `wall` mode tries the wall, as root too. Each account has its password file in
the users folder. This example needs `reader` to have an account and a database
`reader_kb` too:

```bash
python3 -I scripts/arango_login.py wall \
  --socket direct=/run/arangodb3/arangodb.sock \
  --login laptop=/etc/hades/users/laptop.password=laptop_kb \
  --login reader=/etc/hades/users/reader.password=reader_kb
```

Each login must get 200 on its own database, and 401 or 403 on each other listed
one. A refusal by a proxy does not count, and a login that fails on its own
database fails all its rows on that socket. Give `--socket` once more for each
proxy socket. It exits 0 only when every row passes.

`wall` does not try `_system`, or any database that no `--login` names. Try those
with `get --status-only` and the account's own password file.

#### Check the wall over MCP

`scripts/check_mcp_account_wall.py` asks the endpoint itself, with each client's
token:

```bash
python3 scripts/check_mcp_account_wall.py --url https://<lan-ip>:10443/mcp \
  --ca-file <endpoint-certificate> \
  --client laptop=laptop_kb=<laptop-token-file> \
  --client reader=reader_kb=<reader-token-file>
```

Here `reader` has an account and a database too. A token file must give group and
others no read permission. After it connects, the script calls two tools only,
`orient` and `db_collections`. It writes nothing and runs no embedding.

For each client, a call with no database and a call that names its own database
must be served from that database. Both tools must refuse each other client's
database. Only this text counts as a refusal:

```text
database '<another-db>' is not held for this client (held: <own-db>)
```

HADES says it only to a client that has an account. Any other error fails the
check, and so does an answer.

- `--also-refused <db> ...` adds databases that every client must be refused. With
  it, one client is enough.
- `--expect-empty <name> ...` also requires that the client's database holds no
  documents, apart from HADES's own collections. The list must show at least one
  collection whose name starts with `hades_`. A list without one fails, because it
  does not show that the database was read.
- `--retired-token-file <file> ...` requires a 401 for each token that must no
  longer work.

The report holds no URL, path or token. The exit code is 0 for a pass, 1 for a
failed check and 2 for a bad argument or file.

For an entry that lists a certificate, give the script
[that client's certificate and key](#certificates-for-the-check-scripts). Each value
starts with the name from `--client`:

```bash
python3 scripts/check_mcp_account_wall.py --url https://<lan-ip>:10443/mcp \
  --ca-file <endpoint-certificate> \
  --client laptop=laptop_kb=<laptop-token-file> \
  --client-cert-file laptop=<laptop-identity-folder>/client.crt \
  --client-key-file laptop=<laptop-identity-folder>/client.key \
  --client reader=reader_kb=<reader-token-file> \
  --client-cert-file reader=<reader-identity-folder>/client.crt \
  --client-key-file reader=<reader-identity-folder>/client.key
```

A retired token is then tried once with each client's certificate, and each try must
get the 401. One limit: the endpoint also gives the 401 to a live token that comes
with the wrong certificate. So the 401 proves that a token is retired only when its
entry lists no certificate, or is one of the `--client` entries.

#### Check an account client

This check creates no database and writes nothing. It uses the example entries of
[Client accounts](#client-accounts-one-database-for-each-client): `laptop` with its
account and its database `laptop_kb`, and `reader` without an account and without
an `agent_of`. Any MCP client registered with the right token can make the
calls. `<another-db>` is any other database name.

With the token of `laptop`:

1. `db_collections {}` succeeds, and its `data.database` is `laptop_kb`. This
   call logs in to ArangoDB, so it also shows that the password works and that
   the account can read `laptop_kb`. It does not show `rw`. A new database lists
   its collections with no documents, apart from HADES's own.
2. `db_collections {"db":"<another-db>"}` is refused with
   `database '<another-db>' is not held for this client (held: laptop_kb)`.

With the token of `reader`:

3. `db_collections {"db":"laptop_kb"}` is refused with
   `database 'laptop_kb' is not served by this endpoint (served: ...)`, and the
   served list does not name `laptop_kb`. With `--mcp-require-accounts` no
   such client exists, because every entry has an account or is an agent of one,
   and this step cannot run: steps 1 and 2 still do, and
   another account client that holds a database and names `laptop_kb` gets the
   refusal of step 2.

With the token of an agent of `laptop`, when it has one:

4. `db_collections {}` succeeds, and its `data.database` is `laptop_kb`.
5. `workspace_delete {"request_id":"check-1","workspace":"0000000000000000"}` is
   refused with
   `workspace delete is held for the credential that owns database 'laptop_kb'. This credential is an agent of 'laptop'.`

HADES gives every one of these refusals before any login, so they say nothing about
the `none` grants. [Check the grants](#check-the-grants) covers those.

**Files.** The ingest folders (`--mcp-ingest-root`) and the picture folders
(`--mcp-attach-root`) are set for the whole endpoint, and a client with an account
reaches neither. Its files are the ones that it uploads to
[its own folder](#each-users-own-folder).

### Client certificates

An entry may also list one client certificate. That client then needs its
certificate and its token on every request, and both must belong to the same
entry. A token is sent in every request, so whoever sees one request can use it.
A private key is never sent.

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    cert_sha256: <64 lowercase hex>   # the fingerprint of its certificate
    cert_not_after: 2029-03-28        # optional: the last day of its stated lifetime
  - name: reader
    tier: read
    token_sha256: <64 lowercase hex>
```

`cert_sha256` is the SHA-256 of the whole certificate in DER form, as 64
lowercase hex characters with no colons. These rules are checked at startup. An
error names the client and the file, and does not repeat the value, in case a
token was pasted into the field:

- `cert_sha256` has exactly that form. Upper case, colons or another length stop
  startup.
- No two entries list the same `cert_sha256`. The error names both clients. So an
  [agent entry](#agent-entries) lists a certificate of its own, never its user's.
- `cert_not_after` is a real date written as `YYYY-MM-DD`, ten characters.
  `2029-3-8` stops startup.
- `cert_not_after` stands only beside a `cert_sha256`.

A key that is written with no value (`cert_sha256:` or `~`), or with a value that
is not text, stops startup with the same message as a wrong form. It is never
read as "lists none". To list no certificate, leave the key out.

#### Make a client certificate

Each certificate signs itself. There is no certificate authority.

For a client with its own ArangoDB account, `hades user add --identity-dir` and
`hades user rotate --identity-dir` make the certificate, its key, a token and the
identity folder below, and write the entry. For an agent, `hades user agent add
--identity-dir` and the same `rotate` do. The steps are in
[the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client).

For an entry that is written by hand, these commands make one for the entry
`laptop` and print its fingerprint (they were run with OpenSSL 4.1.1):

```bash
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -days 825 -subj "/CN=laptop" \
  -addext "basicConstraints=critical,CA:FALSE" -addext "extendedKeyUsage=clientAuth" \
  -keyout client.key -out client.crt
chmod 600 client.key
openssl x509 -in client.crt -noout -fingerprint -sha256 | cut -d= -f2 | tr -d : | tr A-F a-f
```

The last line it prints is the `cert_sha256`. Set `cert_not_after` to the day the
certificate ends, 825 days after you made it.

Give the subject the entry's name and nothing else. Expect Claude Code to offer
its certificate to any server that asks for one. That was not tried with a server
that names no authority in its request, and this endpoint names none. Treat
whatever the subject holds as readable by every server that asks.

Keep one folder for each client, its identity folder:

| File | What it is |
|---|---|
| `client.crt` | the client's certificate |
| `client.key` | its private key |
| `client.token` | its bearer token |
| `endpoint.crt` | a copy of the endpoint's certificate |

These are the names the front end reads, `hades-viewer map` and `hades-viewer serve`
alike. `client.crt` and `client.key` belong together: with both, the front end presents
the certificate, with neither it presents none, and one without the other stops it.
Set `client.crt`, `client.key` and `client.token` to mode 0600.
`endpoint.crt` is public. The daemon sees only the hashes in the clients file, so
it cannot check these modes.

#### The front end as a client

`hades-viewer` is a client like any other. Give it an entry of its own, for example
`laptop`, that holds one database, `laptop_kb`. It holds the person's credential, and
no other process uses that entry: an agent on the same machine gets an entry of its
own, for example `reader`. Then the daemon's log tells them apart, and one can be
taken away without the other.

`hades-viewer serve` shows the one database that the entry holds. Reading needs no
provisioning. Its [folder screen](frontend-workspace.md#choose-your-folders-on-the-page)
writes, and so does `hades-viewer map`, with `choose` and `upload`: they write the map of
the home folder and send the chosen files. Writing needs the tier `provision`. All use
one identity folder. `hades-viewer serve --no-folders` only reads.

The page in the browser sees neither the token nor the key. It talks to `hades-viewer`
on loopback, which talks to this endpoint. See
[Knowledge workspace](frontend-workspace.md#start-the-workspace).

#### A user for `hades-viewer map`

The mapper presents the certificate in its identity folder, for `map choose` and
`map upload` too. So its user is made as any
other user with a certificate is:

1. On the backend host, with the variables of
   [the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)
   set, add the user with the schema file of the map. The path is from a checkout of this
   repository:

   ```sh
   hades user add laptop --db laptop_kb --tier provision \
     --schema <checkout>/config/schemas/home.yaml \
     --identity-dir /var/lib/hades-identities/laptop
   ```

2. Restart the daemon. It needs provisioning on.
3. Carry the folder to the client over a connection that nobody else can read, with its
   modes, and give it to the user who runs the mapper. Then delete it on the backend
   host. The runbook has the details.
4. Run `hades-viewer map` with `--identity-dir <identity-folder>` and `--dry-run`
   ([Map the home folder](frontend-workspace.md#map-the-home-folder)).

A user made with `--token-file` works too, while `--mcp-require-client-certs` is off. Its
entry lists no certificate, so its folder holds no `client.crt` and no `client.key`: the
token as `client.token`, mode 0600, and a copy of the endpoint's certificate as
`endpoint.crt`, mode 0644. The folder has mode 0700. When such a user gets a certificate
with `hades user rotate --identity-dir`, the new folder takes the place of the old one.

#### What the endpoint checks

In the handshake it checks two things: that an entry lists the fingerprint of the
certificate, and that the client holds the certificate's key. A copy of a listed
certificate without its key is refused.

It does not check the names, the dates, the usage flags or an issuer. The
certificate is accepted because it is listed. If a client sends more than one
certificate, the first one is its identity and the others are not read.

The TLS library must still be able to parse the certificate to reach its public
key. So a listed certificate must be well-formed X.509 version 3, and every
extension marked critical must be one the library knows: basic constraints, key
usage, extended key usage, subject alternative name, name constraints, CRL
distribution points or signed certificate timestamps. Startup sees only the
fingerprint and cannot warn about a certificate that breaks this. Its client is
refused in the handshake with `certificate_unknown`, or with `bad_certificate`
when its DER encoding is broken or the bytes are not a certificate at all.

Its key must also be one the TLS library can verify: ECDSA on P-256, P-384 or
P-521, Ed25519, RSA of 2048 to 8192 bits (but not a key of the separate
RSASSA-PSS type), or ML-DSA. The command above makes a P-256 key. Check this
before you list a certificate that was made for another purpose. A client that
signs with a key outside this list fails the handshake, with `decrypt_error` or
`illegal_parameter`. A client may also send no certificate at all. While
certificates are optional, that client still passes the `curl` check of
`/healthz`, so a pass there does not prove that the certificate was sent.

**Lifetime.** Nothing enforces an end date. `cert_not_after` is what you state,
and the endpoint does not compare it with the date inside the certificate. From
30 days before that date, and after it, each start of the daemon logs a warning
with the client's name, the fingerprint and the days left. The endpoint keeps
accepting a certificate past its date until you rotate it. An entry with no
`cert_not_after` gets no warning. A daemon that keeps running logs nothing when
the date passes. For a client with an account, `hades user list` shows the days left,
and exits non-zero once the date is past. To revoke a certificate, remove its entry
from the clients file (with the entries of its agents, if it is a user that has any),
or list a new certificate in its place, and restart the daemon.

#### The three modes

The clients file and one flag decide what the handshake asks for:

| Mode | The handshake | A client with no certificate |
|---|---|---|
| No entry lists a certificate, flag off | asks for none | works by its token alone |
| At least one entry lists one, flag off | asks every client for one and accepts a client that has none | gets `/healthz`. Its token works only if its entry lists no certificate. If the entry lists one, the request gets the 401 |
| `--mcp-require-client-certs` | refuses a client that has none | gets the TLS alert `certificate_required` on every path, `/healthz` and `/mcp` alike, and no HTTP reply |

The startup line `MCP clients loaded` shows the mode in `client_certificates`:
`not asked for`, `optional, N listed` or `required, N listed`.

In the second mode, a client that presents a certificate on no entry is refused
in the handshake, even when its own entry lists none. The certificate need not
have been made for HADES: a Claude Code that already carries one can offer it here
too. List that certificate on the client's entry, or stop the client presenting it.

With `--mcp-require-client-certs`, an entry without a `cert_sha256` stops startup,
an agent entry included, and the error names the client. `hades user add --token-file` and
`hades user transfer --new` write an entry without one. Before the restart, give that
user a certificate with `hades user rotate --identity-dir`.
`HADES_MCP_REQUIRE_CLIENT_CERTS` sets the flag from the environment. It takes the same values as `HADES_MCP_REQUIRE_ACCOUNTS`:
`y`, `yes`, `t`, `true`, `on` and `1` turn it on, `n`, `no`, `f`, `false`, `off`
and `0` turn it off, case does not matter, and any other value stops startup. It
also needs `--mcp-bind` in the same way: with `HADES_MCP_BIND` unset, setting it
(even to `false`) stops the daemon at startup.

##### Certificates for the check scripts

`scripts/check_mcp_workflow.py`, `scripts/check_retrieval_eval.py` and
`scripts/check_mcp_account_wall.py` present a certificate when they are given one.

| Option | What it names |
|---|---|
| `--client-cert-file` | the client's certificate, `client.crt` |
| `--client-key-file` | its key, `client.key` |

- Give both or neither. Without them the script presents no certificate. That works
  only while the entry lists none and `--mcp-require-client-certs` is off.
- `check_mcp_account_wall.py` has several clients, so each value is `NAME=FILE`.
- A key file that group or others can read is refused. So is a key with a passphrase.
- No message shows a token or a key.

A client with its own database account can run
`check_retrieval_eval.py` on its own database without `--ingest`. The questions name
documents by the keys that an ingest by path gives. A database that was filled
through the [home map](#the-home-map) has other keys, and its text questions count as
misses.

#### What a refused client sees

| Case | Where it stops | What the client sees |
|---|---|---|
| A certificate on no entry, once any entry lists one | handshake | alert `access_denied` |
| No certificate, with `--mcp-require-client-certs` | handshake | alert `certificate_required` |
| A listed certificate without its key | handshake | alert `decrypt_error` |
| A listed certificate that the TLS library cannot parse | handshake | alert `certificate_unknown` or `bad_certificate` |
| TLS 1.2 only | handshake | alert `protocol_version` |
| Classical-only key exchange | handshake | alert `handshake_failure` |
| A listed certificate with another entry's token, or with a token that is no client's | HTTP | the 401 |
| No certificate, with the token of an entry that lists one (flag off) | HTTP | the 401 |
| A listed certificate, with the token of an entry that lists none (flag off) | HTTP | the 401 |

A client refused in the handshake gets no HTTP reply. In TLS 1.3 a client
finishes its side of the handshake before the server judges its certificate. So
in the first four cases its connect call can succeed, and the alert arrives at
its first read.

The 401 is the one a wrong token gets, with the same header and body. It does not
say which half was wrong. The log does.

#### Turn it on without a lockout

An entry that lists a certificate refuses its client without it, even with the
flag off. Nobody has yet seen Claude Code present its certificate to this
endpoint ([Claude Code](#claude-code)). So prove each kind of client on a spare
entry first. Then move one working entry for each restart.

Two rules hold until the last part:

- Keep `--mcp-require-client-certs` off. With it on, an entry without a
  certificate stops startup.
- Do not let a working client present a certificate before its own entry lists
  it. Once any entry lists one, the endpoint asks every client, and it refuses a
  client whose certificate is not on that client's entry.

After every restart, read the startup line `MCP clients loaded`. If the daemon
does not start, no client can connect. The error names the entry or the file that
is wrong. Undo your last change and restart.

**First, prove each kind of client on a spare entry.** Here `reader` is the spare
entry and `laptop` is a working one. A kind is one client program, such as Claude
Code.

1. Add the entry `reader` with `tier: read`, its own token and its own
   certificate. Nothing may depend on it. With `--mcp-require-accounts` on, it
   also needs an [account](#client-accounts-one-database-for-each-client) or an
   [`agent_of`](#agent-entries).
2. Restart the daemon. The startup line reads `optional, 1 listed`.
3. Make one tool call, such as `orient`, from each working client. Each call logs
   a `mcp tool call` line with that client's name. A client that fails here may
   carry a certificate from somewhere else. Stop it presenting that certificate.
4. Set up one client of each kind with the token and the certificate of `reader`.
   Try one kind at a time, and make one tool call with each. For Claude Code, set
   the certificate variables for that one launch, not in the shell profile, or a
   working Claude Code on that machine presents this certificate too and is
   refused.
5. Look for a `mcp tool call` line with `caller=reader` for each kind. It must be
   a new line, logged after this restart and by that kind's own call. It proves
   that this kind of client presented the certificate. It proves that even when
   the line says `ok=false`.

If a kind of client gets the 401, read the warn line
`MCP request refused at the token check`. When it says that the token
`came with no certificate`, the client did not present one. List no certificate
on any entry which that kind of client uses. If the client fails in the handshake,
only the [debug log](#what-the-log-holds) shows why. A mistyped `cert_sha256`
looks the same as a certificate on no entry.

The way back: remove the entry `reader` and restart. The startup line reads
`not asked for`, and every working entry is as it was.

When you no longer need the entry `reader`, remove it and restart the daemon,
because its token and certificate work until that restart.

**Then, move one working entry for each restart.** Use only kinds of client that
passed on the spare entry. For the entry `laptop`:

1. Make its certificate and carry the identity folder to the client. Do not set
   the client up to present it yet. For a client with an account, one command makes
   the folder and does the listing of step 2:
   `hades user rotate laptop --identity-dir <folder>`. It also makes a new token, so
   from the restart the client needs the token in that folder too.
2. List its `cert_sha256` on its entry and restart the daemon. The startup line
   reads `optional, N listed`, and N is one higher than before. From this restart
   the client is refused until it presents the certificate.
3. Set the client up to present its certificate, start it again, and make one
   tool call.
4. Look for a `mcp tool call` line with `caller=laptop`. It must be a new line,
   logged after this restart. Its entry lists a certificate, so the line proves
   that the client presented it. Only then start on the next entry.

The way back for that client: remove both `cert_sha256` and `cert_not_after` from
its entry, and restart. Stop the client presenting the certificate, because it is
now on no entry. The client is then on its token alone. The other entries still
need the certificates they list.

**Last, require certificates.** Do this only when every entry lists a certificate
and you have seen the line for every client.

1. Set `--mcp-require-client-certs` and restart. The startup line reads
   `required, N listed`, and N is the number of entries.
2. Make one tool call from each client again, and look for its line. It must be a
   new line, logged after this restart. A client that presents no certificate now
   fails in the handshake. It gets the alert `certificate_required` and no 401,
   and only the debug log shows it.

The way back: turn the flag off and restart. A caller with no certificate can then
finish the handshake again. Every entry still needs the certificate it lists. To
put one client back on its token alone, keep the flag off and follow the way back
of the part before.

**Before you roll back to an older `hades`.** A `hades` from before client
certificates does not start while any entry holds `cert_sha256` or
`cert_not_after`, so remove both from every entry first. Also take
`--mcp-require-client-certs` off the command line first, because an older `hades`
does not know the flag and does not start with it. It ignores the environment
form, `HADES_MCP_REQUIRE_CLIENT_CERTS`.

A `hades` from before agent entries (g8) does not start while any entry holds
`agent_of`. Remove each agent entry whole, not only its `agent_of` line: without
that line the entry loads as an ordinary client on the shared login, and its token
opens the databases that login serves.

#### Rotate or revoke

For a client with an account, `hades user rotate --identity-dir` does steps 1 and 2
in one save ([the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)),
and for an agent too. It refuses a new token alone for an entry that lists a certificate.
New credentials for a user leave those of its agents valid, and the command names them:
after a theft, rotate each agent that ran on the stolen machine too. To rotate by hand:

1. Make a new certificate and a new token, in a new identity folder.
2. Replace `token_sha256`, `cert_sha256` and `cert_not_after` in the entry.
3. Carry the new folder to the client.
4. Restart the daemon and point the client at the new folder.

Before the restart only the old pair works. After it only the new pair works. An
old half with a new half never works. If the daemon restarts by itself after
step 2, the new pair is live from then.

To revoke a client, remove its entry and restart. A user's entry goes together with
the entries of its agents, because the daemon does not start while an `agent_of`
names no entry. Until the restart the client still works. Deleting only
`cert_sha256` does not revoke anything: it turns the entry into a token-only entry.
Delete `cert_not_after` with it, or startup stops. With `--mcp-require-client-certs`, an entry without a certificate stops startup
in any case.

#### What the log holds

The log holds fingerprints and client names, never a token or a key.

- A request refused at the token check because of a certificate logs
  `MCP request refused at the token check` at warn. Its `reason` names the
  client, and the fingerprint when a certificate came with that client's token.
- A token that is no client's, on a connection that proved a listed certificate,
  logs the same line. Its `reason` names the client that certificate belongs to.
- A wrong token from a connection with no certificate is not logged. Neither is a
  request with no bearer token.
- A certificate on no entry logs
  `MCP client certificate is on no clients file entry` with its fingerprint, at
  debug. Every refusal in the handshake logs `MCP TLS handshake failed` with the
  error, also at debug. So a port scan does not fill the journal.

The daemon logs at info by default, so those debug lines are off. To see them
while you look for the cause of a failed handshake, set this in its environment
and restart it:

```
RUST_LOG=info,hades::commands::mcp_tls=debug,hades::commands::mcp_client_certs=debug
```

The daemon writes the warn line before it sends the 401, so a request with a real
token and a wrong or missing certificate can take the time of one log write
longer than a request with a wrong token. Someone who already holds the token of
an entry that lists a certificate, and can measure that, can learn that the token
is still valid. That gives them nothing they can use without the key, and each
such try names the client in the log.

#### Claude Code

Claude Code reads its certificate and key from two variables. Set them beside
`NODE_EXTRA_CA_CERTS` in the environment that launches it, each naming a file in
the identity folder:

```bash
export NODE_EXTRA_CA_CERTS=<identity-folder>/endpoint.crt
export CLAUDE_CODE_CLIENT_CERT=<identity-folder>/client.crt
export CLAUDE_CODE_CLIENT_KEY=<identity-folder>/client.key
```

They hold one certificate for the whole process, not one for each server, so
expect any server that asks to be offered it. So one Claude Code process can be
one entry of this endpoint that lists a certificate, and no more.

Claude Code's documentation promises these variables only for sign-in requests.
What is known beyond that is one trial, of Claude Code 2.1.358 on 2026-12-24.
With the variables set, it presented its certificate to an HTTPS MCP server that
asked for one and did not require it. Without them it presented none.

Not tried: a server that requires a certificate, a whole session with tool calls,
and a server that names no authority in its certificate request. This endpoint
names none in any mode, so the trial does not show that Claude Code presents its
certificate to this endpoint, even with the flag off. An entry needs its
certificate from the restart after it lists one. So check Claude Code on the spare
entry of [the roll-in](#turn-it-on-without-a-lockout), before any working entry
lists a certificate, and again after an update of Claude Code.

### TLS: TLS 1.3 and post-quantum key exchange only

The endpoint speaks TLS 1.3 and offers only the hybrid ML-KEM key exchange
groups: `X25519MLKEM768`, then `SECP256R1MLKEM768` and `SECP384R1MLKEM1024`. A
recorded session cannot be decrypted later by a quantum computer, and the hybrid
is no weaker than classical TLS if ML-KEM is ever broken. A client that offers
only classical groups, or only TLS 1.2, fails the handshake. There is no
fallback. Clients need OpenSSL 3.5 or later, which offers `X25519MLKEM768`
first by default: Node 24.5.0 or later (Claude Code), the first 24.x release on
OpenSSL 3.5 (a custom Node build must link OpenSSL 3.5 or later), Python built on 3.5, and
curl built on 3.5.

The endpoint resumes no TLS session. Every connection makes a full handshake, so
every connection goes through the [client certificate](#client-certificates)
check when there is one.

The certificate's signature is classical ECDSA P-256. Make a self-signed one
per host, naming the LAN address, `127.0.0.1` (for SSH tunnels) and `localhost`:

```bash
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -days 825 -subj "/CN=hades-mcp" \
  -addext "subjectAltName=IP:<lan-ip>,IP:127.0.0.1,DNS:localhost" \
  -keyout ~/.config/hades/mcp-tls.key -out ~/.config/hades/mcp-tls.crt
chmod 600 ~/.config/hades/mcp-tls.key
```

Startup refuses a key readable by other users. Group read (0640) is allowed
for a key owned by a service group. Copy the certificate, never the key, to
each client. Check the key exchange from a client:

```bash
openssl s_client -connect <lan-ip>:10443 -tls1_3 -groups X25519MLKEM768 \
  -CAfile mcp-tls.crt </dev/null 2>&1 | grep -i 'negotiated group'
# -groups X25519 and -tls1_2 both fail the handshake.
```

Check the [client certificate](#client-certificates) from the client's identity
folder, once with it and once without:

```bash
curl --cacert endpoint.crt --cert client.crt --key client.key https://<lan-ip>:10443/healthz
curl --cacert endpoint.crt https://<lan-ip>:10443/healthz
```

The first prints `{"status":"ok"}`. Read the startup line before you trust that.
While `client_certificates` reads `not asked for`, the endpoint asks for no
certificate, and the first command passes with any. Once it reads `optional` or
`required`, a certificate on no entry fails here.

While it reads `optional`, a pass does not prove that the certificate was sent. A
client that sends none gets the same reply. A `mcp tool call` line with
`caller=<name>` proves it, when the entry of that name lists a certificate. While
it reads `required`, a pass does prove it, because a client that sends none gets
no reply.

With `--mcp-require-client-certs` the second fails with a TLS error and gets no
HTTP reply. With the flag off it prints the same as the first. `/healthz` is
outside the token check, so this says nothing about the token.

The endpoint's own certificate does not change when clients get certificates. For
the day you replace it: a client can trust the old and the new one from one file,
but the two need different subject names. With one subject for both, Node trusts
only the first in the file (tried with Node 26.14).

**Firewall.** Binding is not reaching. A LAN bind still needs the port
opened, and testing from the server itself will not catch this because
loopback traffic bypasses the filter:

```bash
sudo ufw allow from <your-subnet> to any port 10443 proto tcp comment 'hades mcp, lan'
```

Verify from the machine that will actually connect, never from the host.

**Client registration.** Claude Code trusts a self-signed certificate through
`NODE_EXTRA_CA_CERTS`, read when it starts, so set it in the environment that
launches Claude Code (for example your shell profile):
`export NODE_EXTRA_CA_CERTS=~/.config/hades/<host>-mcp.crt`.

Keep the client's token in a file of mode 0600, and copy
`deploy/client/hades-mcp-headers` to the client with mode 0700. Claude Code can
run that helper as its `headersHelper`, to get the `Authorization` header when it
connects. Give both paths in full:

```bash
claude mcp add-json hades '{"type":"http","url":"https://<lan-ip>:10443/mcp","headersHelper":"<full-path>/hades-mcp-headers <full-path>/mcp.token"}' --scope user
```

If an entry named `hades` is there already, remove it first. This replaces the
`--header` form, because `--header` puts the token on a command line and in Claude
Code's settings file.

The helper needs `sh`, `find` and `cat`. It refuses a token file that group or
others have any permission on, or that holds more than one line. It then prints a
reason on standard error and exits 1.

The command above follows Claude Code's documentation. This repository has no
record of a run of it against this endpoint, and some versions of Claude Code are
reported not to send the helper's header. So make one tool call after you register
it, and look for the `mcp tool call` line with the client's name.

## Protocol, Origin and shutdown behavior

The endpoint runs on rmcp 3.14 and is **stateless in both protocol eras**. It
serves `2026-07-28`, `2025-11-25`, `2025-06-18` and `2025-03-26`; the
2024-11-05 HTTP+SSE era is not served. No `Mcp-Session-Id` is minted or echoed,
and a request that carries one is served, not refused. Each POST is complete in
itself, so a restart or a dropped connection loses only the request in flight.
Plain tool calls answer `application/json`. A modern client opens with
`server/discover`; a legacy client may still send `initialize`, which is answered
without a session, and its `notifications/initialized` gets 202.

Authority comes from the bearer middleware, once per request. Nothing in the
body, `_meta` or other headers can raise it (see `daemon-protocol.md`).

### Status codes

| Condition | Status |
|---|---|
| Plain HTTP (no TLS handshake) | 400, plain text `this endpoint serves only https`, then the connection closes |
| TLS 1.2 only, or no post-quantum key exchange group offered | the TLS handshake fails, no HTTP response |
| Client certificate refused, or missing with `--mcp-require-client-certs` | the TLS handshake fails, no HTTP response ([the alerts](#what-a-refused-client-sees)) |
| No or wrong bearer token, a token whose entry lists a certificate the connection did not prove, or a token whose entry lists none on a connection that proved one | 401, `WWW-Authenticate: Bearer` |
| HTTP version other than 1.0 or 1.1 (for example h2c) | 505, before the token check and before the body is read |
| `Host` not localhost or the bind address | 403 |
| `Origin` present but not on the allowlist, malformed, or not UTF-8 | 403, plain-text body |
| `Origin` absent | passes this check |
| Body over 16 MiB | 413 |
| 64 request bodies already in flight | 503, plain text "MCP request capacity is full" |
| Body could not be read | 400, plain text "failed to read MCP request body" (no JSON-RPC code, unlike the -32020 and -32022 400s) |
| Body not received within 15 s | 408 |
| Missing `Accept` types / wrong `Content-Type` | 406 / 415 |
| Unsupported protocol version | 400, JSON-RPC -32022 |
| Header and body disagree, or a required header is missing | 400, JSON-RPC -32020 |
| `GET` or `DELETE` | 405, `Allow: POST` |
| Serialized result over 2 MiB | JSON-RPC internal error `MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB`, original request id |
| Call arriving after shutdown was requested | 200, tool result with `isError` and `MCP_SHUTTING_DOWN`; once the listener stops, the connection is refused |
| Call whose dispatch ends within the 30 s shutdown drain | 200 with its result, as usual |
| Call whose dispatch is still running at the drain bound | 500, plain text "empty response" from rmcp, no JSON-RPC body; the call may or may not have taken effect |

The token check runs before rmcp, so a request with no token and a foreign
Origin gets 401, not 403.

### Origin allowlist

The list is **empty and enforced by default**: any request that carries an
`Origin` header is refused with 403. Requests with no `Origin` (Claude Code,
the checker script, curl) are unaffected and still need the token. Sources,
highest first; the first non-empty one replaces the others, they are not merged:

1. `--mcp-allowed-origin ORIGIN`, repeatable or comma-delimited (needs `--mcp-bind`).
2. `HADES_MCP_ALLOWED_ORIGINS`, comma-separated.
3. `mcp.allowed_origins` in `hades.yaml`:

```yaml
mcp:
  allowed_origins:
    - "http://app.example:8080"
    - "https://tools.example:*"
```

Each entry is `scheme://host:port`, `scheme://host:*` (any port) or the literal
`null` (a sandboxed page; almost never wanted). Scheme and host are lowercased
before use. A bracketed host must be an IPv6 literal such as `http://[::1]:8080`;
an RFC 6874 zone id (`http://[fe80::1%25eth0]:8080`) is accepted, but browsers
never send one, so it only matters for a non-browser client that sets `Origin`
itself. A port-less or unparseable entry stops startup. The effective list is
logged once at startup.

An empty flag or an empty `HADES_MCP_ALLOWED_ORIGINS` counts as unset, not as an
empty list, so neither can narrow a non-empty `mcp.allowed_origins` to nothing.
To empty a list set in `hades.yaml`, remove the entries from the file and restart.

When a client gets a 403 it should not, the daemon log has an rmcp `warn` line
naming the refused Origin. Add that value to the highest-priority source
already in use (flag, then `HADES_MCP_ALLOWED_ORIGINS`, then `mcp.allowed_origins`),
because the sources replace each other: an entry in a lower one is ignored while a
higher one is non-empty. Then restart the daemon.

### Dispatch budget and shutdown

Tool calls run on a task detached from the HTTP request, so a client that hangs up
does not cut a write such as `kg_add_edge` or `ingest_start` short. Each dispatch
still ends within the 60 s request timeout. At most 64 dispatches run at once,
process-wide. A call over that limit is not dispatched and gets a tool result with
`isError` true and `error_code` `MCP_BUSY` ("64 calls in flight; retry with
backoff"). This is reachable mainly when clients abandon calls and retry in a loop.

On shutdown, in order:

1. As soon as shutdown is requested (SIGINT or SIGTERM), new calls are refused
   with a tool result carrying `isError` and `MCP_SHUTTING_DOWN`. This starts before
   the Unix socket listener has finished stopping, which can take a while.
2. The MCP listener stops accepting connections. Requests already in flight keep
   their connections; idle connections are closed.
3. The daemon waits up to 30 s for running dispatches. A call whose dispatch ends
   in this window gets its result as usual, HTTP 200.
4. It waits up to 1 s more for those answers to be written out.
5. A call whose dispatch is still running is cut short: the client gets HTTP 500
   with the plain-text body "empty response" and no JSON-RPC envelope, and the
   daemon logs one `warn` with the count and tool names of those dispatches. The
   dispatch is dropped when the process exits, so the call may or may not have
   taken effect. That `warn` is the cue to check what it was writing; a client
   should check the same way before resending a write.
6. The daemon waits up to 5 s for the endpoint to close.

The ingest-job shutdown wait that follows has no bound of its own, so a long ingest
can pass systemd's default 90 s stop timeout (the unit sets no `TimeoutStopSec`)
and be killed with SIGKILL; raise `TimeoutStopSec` in the unit if ingests run that
long.

### Changes for existing clients (the rmcp 3 port)

- No `Mcp-Session-Id` is returned. A client that sends one is not refused.
- `GET` and `DELETE` on `/mcp` answer 405. Nothing was ever sent on the GET stream.
- SSE resume is gone. A dropped response loses the request; resend it under a new
  id. For `ingest_start` that can start a second job over the same tree, and the
  client does not learn the first job id.
- A `tools/call` without an `id` is a notification: it gets 202, and no tool runs.
- `notifications/cancelled` stops nothing. Started work runs to its end.
- An unsupported protocol version gets 400 with -32022 and the supported list; a
  modern request with a missing or mismatched `Mcp-Method`, `Mcp-Name` or
  `MCP-Protocol-Version` gets 400 with -32020.
- Responses to plain tool calls are `application/json`, not a one-event SSE stream.
- A request whose `Origin` is not on the allowlist gets 403.
- Anything but HTTP/1.0 and 1.1 gets 505.
- The 16 MiB request body cap is unchanged. rmcp 3 brings its own 4 MiB default,
  which HADES raises to match.
- The 25 tools of that time kept their names, descriptions and input schemas.

The deployed workflow checker speaks `2026-07-28` by default; pass `--legacy` for a
server that only speaks `2025-11-25`.

## Provisioning: letting a client build its own graph

Off by default. With it on, an MCP client can create a database and ingest a
tree into it, which is how another session stands up its own graph without
shell access to the host.

```
hades daemon \
  --mcp-bind <private-lan-ip>:10443 \
  --mcp-clients-file ~/.config/hades/mcp-clients.yaml \
  --mcp-tls-cert ~/.config/hades/mcp-tls.crt --mcp-tls-key ~/.config/hades/mcp-tls.key \
  --mcp-db-prefix example_ \
  --mcp-ingest-root <allowed-source-root>
```

Fourteen tools are Provisioning tier: `create_database`, `db_schema_init`,
`ingest_start`, `kg_create`, `kg_add_node`, `kg_add_edge`, `reading_propose`,
`home_apply`, `home_choose`, `home_put`, `home_ingest`, `home_forget`,
`conversation_put` and `conversation_forget` (`DaemonCommand::access_tier`,
`crates/hades-core/src/dispatch.rs`).
`ingest_status` is Agent tier, so any client may poll a job. All fourteen are
advertised on every endpoint and authorized on none by default, so a client
without provisioning gets `ACCESS_DENIED` naming the tier the tool needs
rather than concluding the capability does not exist. An [agent entry](#agent-entries)
never holds any of them.

**Both flags are load-bearing, and both fail closed.**

The rest of this section describes clients on the shared login. A client with
its own database account is held to that database instead
([Client accounts](#client-accounts-one-database-for-each-client)), and so are its
agents, which provision nothing. The five `home_*` and two `conversation_*` tools among
the fourteen are only for such a client: on the shared login they are refused whatever the prefix.

`--mcp-db-prefix` bounds every database a provisioning command may write:
the one `create_database` creates, the one `db_schema_init` seeds or
`ingest_start` writes into, and the one the three `kg_*` tools modify. Without
a prefix, no database may be written, even when an ingest root is set. The
prefix also widens the allowlist: every existing database whose
name matches is served, whether or not this endpoint created it, to every tool
including the reads and the Agent-tier task writes. That is so a database the
endpoint just created, which is not on `--mcp-dbs`, is not refused the moment
the client tries to use it; the cost is that any other matching database on the
server is reachable too, so choose a prefix nothing else uses.

**Databases exposed for reading cannot be provisioned.** The prefix is enforced in the
service layer (`crates/hades-core/src/service.rs`, the provisioning-limits
check) for the seven commands that are not of the home map or of conversations, against the database each
one would actually write, including the default a call without `db` gets (for
`reading_propose` that is never the endpoint's own). An `--mcp-dbs`
entry or default that matches no prefix is never seeded or ingested into
(#193). It is not read-only, though: `task_create` and `task_update` are Agent
tier and still write Persephone tasks into any served database. An
[agent entry](#agent-entries) is refused both. So provisioning clients cannot
resync such a database over MCP; they ingest into databases they create under the
prefix, and a production database is resynced from the host with the CLI.

**Seeding never replaces a schema.** `db_schema_init` refuses a database whose
`hades_schema` already holds documents, with `CONFLICT`, on every transport.
Replacing one is an operator decision, made on the host with
`hades db schema init --seed empty --force`.

`--mcp-ingest-root` bounds what may be read. Ingest hands the daemon a path on
its *own* filesystem, so without this a client could have it read
`~/.ssh`, `/etc`, or the TLS key itself, embed the contents, and query them
back out through `db_query`. That is exfiltration wearing a retrieval interface.
Paths are canonicalized before the check, so `..` and symlinks cannot escape a
listed root, and a path that does not exist is refused rather than guessed at.

### Pictures: `--mcp-attach-root`

`db_figure` returns one stored picture. The database stores a pointer to the
picture and never its pixels, so the tool reads the source file again on the
daemon's own filesystem. `--mcp-attach-root` names the folders it may read. It
is repeatable and comma-separated, and `HADES_MCP_ATTACH_ROOTS` sets it from the
environment.

- It defaults to the `--mcp-ingest-root` list. A picture an agent could ingest
  is a picture it may see.
- The default applies whether or not provisioning is on.
- It is for clients without an account of their own. A client with one sees the
  pictures in its own folder for uploaded files, with or without these flags, and in no
  other ([Each user's own folder](#each-users-own-folder)).
- With neither flag, the endpoint serves these clients no picture. Every file read is
  refused with `outside_attach_root`. A call can be answered before the read:
  an unknown figure key answers `NOT_FOUND`, a `kind: figure` row or a row
  with no image hash answers `unavailable`, and a row whose document records
  no `source_path` answers `missing`.
- Paths are canonicalized before the check, as for ingest roots. A source that
  leaves a root through `..` or a symlink is refused.

A database ingested with the CLI from some other folder still lists its figures
in `db_query`. `db_figure` refuses them until that folder is named here. On VM
180 the value is `/srv/hades-ingest`.

```
hades daemon \
  --mcp-bind <private-lan-ip>:10443 \
  --mcp-clients-file ~/.config/hades/mcp-clients.yaml \
  --mcp-tls-cert ~/.config/hades/mcp-tls.crt --mcp-tls-key ~/.config/hades/mcp-tls.key \
  --mcp-ingest-root /srv/hades-ingest \
  --mcp-attach-root /srv/hades-ingest,/srv/photos
```

A refusal comes back as `FIGURE_REFUSED`, with a reason first. The reasons are
in `docs/daemon-protocol.md` under `db.figure`. Neither the picture's envelope
nor a refusal shows the absolute source path. The daemon logs that path, so the
operator can find the file.

**What this does not change.** The tier ceiling stays at Agent, so raw AQL,
`db.purge`, `db.insert` and `db.graph.drop` remain unavailable to the endpoint.
Provisioning grants fourteen commands, not a promotion. The seven that write the home
map and conversations are only for a client with its own database account.

**What it assumes.** That ArangoDB is enforcing its own access control. If the
instance runs with `authentication = false`, the daemon can reach every database
on it and `--mcp-dbs` plus these prefixes are the only scope that exists. Stand
up the dedicated `hades` user with per-database grants before turning
provisioning on for anything you would mind a LAN client reaching.

## The embedder dependency

`db_query` embeds the query before searching, so **semantic search fails
without the embedder**. The tools that embed nothing, the workspace tools among them,
keep working. The daemon
starts fine without it and reports the failure per call, so a broken embedder
looks like "search is broken" rather than "the endpoint is down".

Check it with `hades embed service status`. The CLI expects
`http://localhost:8087/v1`.

Configuration lives in `services/systemd/embedder.conf`, installed to
`/etc/hades/embedder.conf` and sourced as an `EnvironmentFile`. Bare
`KEY=value` lines: systemd silently discards any line with an `export`
prefix, and `systemctl show -p Environment` will not reveal the problem
because it reports only inline `Environment=` directives and never expands
`EnvironmentFile=`. Check `/proc/<pid>/environ` instead.

### Sequence length is a hardware property, and the numbers are lower than they look

Bisected on a GPU host's GPU 2 (RTX 2000 Ada, 16 GiB) on 2026-09-12, fresh
process, `expandable_segments`, batch of one:

| tokens | result |
|---|---|
| 30000 | OOM, peak 15,856 MiB of 16,380 |
| 24000 | OOM, peak 15,796 MiB |
| 16384 | OOM |
| 16000 | OOM |
| **15000** | **OK, last size that completes** |
| 12000 | OK |

The model is 9,216 MiB resident, leaving roughly 6 GiB for activations, and
one forward pass over ~16k tokens does not fit in that.

**Two traps in those numbers.**

Jina v4 advertises 32768 and `MAX_TOKENS` was hardcoded to it. That is the
architectural limit, not what fits on a given card.

And Yeomna's embedder advertised **16384 on this same card**, which reads
like evidence that 16k works. It is not. That was a *refusal threshold* — the
service rejected longer inputs with "N tokens exceeds max_tokens 16384" and
chunked what it accepted, so it never ran 16k through the model in one pass
either.

`HADES_EMBEDDER_MAX_TOKENS` defaults to **14000**, below the bisected 15000,
because the shipped `HADES_EMBEDDER_BATCH_SIZE=4` has four sequences sharing
the activation headroom a single-sequence probe measured. **16000 is not a
safe round number, it is the first size that fails.**

### Preflight: the service refuses a busy card rather than OOMing on it

Without a check, a card that already has another job on it produces a service
that starts, reports ready, accepts a request, and only then dies inside the
forward pass with a CUDA OOM. That reads like a bad input rather than a busy
GPU, which is the expensive kind of wrong.

`JinaV4Embedder._preflight_device()` runs before the weights load and refuses
with a message naming the processes holding the device:

```
refusing to load on cuda:0: 9778 MiB free of 48538 MiB, need 11264 MiB
(model 9216 MiB plus 2048 MiB working headroom). Currently on this device:
2986361, 38494 MiB, python. Free the device, lower HADES_EMBEDDER_MAX_TOKENS,
or point CUDA_VISIBLE_DEVICES at a card with room.
```

**The default check detects contention, it does not predict OOM**, and the
distinction matters. A full activation estimate — 0.45 MiB per token, derived
from the 32,768-token run peaking at 23,906 MiB — comes to 15,966 MiB at
`MAX_TOKENS=15000`, which exceeds the 15,489 MiB free on an *idle* 16 GiB
card. A check built that way refuses configurations that demonstrably work.
Peak depends on allocator behaviour that varies run to run, so it is not
predictable from a resident-size constant. The default therefore asks only
whether the card can hold the model with room to work, which is exactly what
separates a free card from an occupied one. The true edge is enforced by
`MAX_TOKENS` being set from measurement.

When a blunt guarantee is wanted instead, set the flat floor:

```
HADES_EMBEDDER_MIN_FREE_VRAM_MIB=24576   # "24 GiB or refuse"
```

which overrides the computed check entirely. That is the right setting for
the large-document instance, since the 32,768-token run peaked at 23,906 MiB
and no drift in an estimate can quietly erode an explicit floor.

Verified 2026-09-12: idle 16 GiB card passes (15,489 free against 11,264
needed), A6000 carrying a 38 GiB job refuses (9,778 free against 11,264).

### Oversized documents: move them to an A6000

For a document that needs more, move it rather than raising the 16 GiB card's
ceiling. **Measured on a GPU host's GPU 1 (RTX A6000, 49 GiB) on 2026-09-12: a
full 32,768-token input embeds successfully, peaking at 23,906 MiB.** That is
under half the card, so the limit there is jina v4's architectural 32768
rather than the hardware.

Run it as a second instance on its own port, leaving the GPU 2 service in
place for ordinary traffic:

```bash
CUDA_VISIBLE_DEVICES=1 \
HADES_EMBEDDER_DEVICE=cuda:0 \
HADES_EMBEDDER_PORT=8088 \
HADES_EMBEDDER_MAX_TOKENS=32768 \
HADES_EMBEDDER_MODEL=<model-path> \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m embedding.http_server
```

The two instances share the model directory read-only and do not interfere.
Point the oversized job at `http://localhost:8088/v1` and leave everything
else on 8087.

This is what makes the WeaverTools Specs reachable: at 25k-47k estimated
tokens they exceed the 16 GiB card at any setting, and the five largest
exceed 32768 even here, so those still need segmentation. The six between
16k and 32k embed whole on an A6000 and nowhere else.

### Model location

`HADES_EMBEDDER_MODEL=<model-path>`

Naming the path directly makes `HF_HOME` irrelevant to this service. The
duplicate under `~/.cache/huggingface` was removed 2026-09-12 after sha256
verification that both weight shards and the adapter matched the pinned
`853c867b` snapshot. `core/config/embedders/jina_v4.yaml` in the Python HADES
was repointed at the same path at that time, because it referenced the model
by HF name and would otherwise have silently re-downloaded 7.4 GB against a
cold cache.

Restricting GPU visibility at the driver level is preferred over selecting a
device in the application, since it makes the other cards invisible rather
than merely unselected:

```
CUDA_VISIBLE_DEVICES=2
HADES_EMBEDDER_DEVICE=cuda:0     # relative to the above
```

## Reference deployment

| | |
|---|---|
| binary | `~/.local/bin/hades` (keep the cargo target on a large data pool; `cargo clean` deletes it) |
| daemon unit | `~/.config/systemd/user/hades-daemon.service` |
| daemon env | `~/.config/hades/daemon.env` |
| embedder config | `~/.config/hades/embedder.conf` |
| MCP clients | `~/.config/hades/mcp-clients.yaml` (token hashes only) |
| MCP TLS | `~/.config/hades/mcp-tls.crt`, and `mcp-tls.key` at 0600 |
| ArangoDB | built from source in your checkout of ArangoDB, instance at `~/.local/share/arangodb3` |

`loginctl enable-linger "$USER"` if the daemon should survive logout, otherwise
systemd stops user services when the last session closes and remote clients
lose the endpoint.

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

An `ingest_start` job over a directory ends by applying the vector index rule to each
vector collection. The step runs in the ingest's own process, with the database login
the ingest itself uses. `ingest_status` returns its reports at
`result.data.vector_index`. A failed build does not fail the job. A job that is
stopped during this step, by the six-hour job time limit or a daemon shutdown, is
recorded as `failed` with no result, although its rows are stored. On a database
that is not managed, running the ingest again skips the unchanged files and applies the
rule. On a managed one a file that is already stored fails with `source already exists`
unless the call sets `force`, which ingests it again, and the step answers `skipped`
(`managed_database`). This step is the only way an MCP
client changes an index: `db.create_index` is Admin tier and has no tool. The fields and outcomes are in
[the daemon protocol](daemon-protocol.md#the-vector-index-step-of-a-tree-ingest-s32),
and the rule is in [the deployment notes](../deploy/systemd/README.md#vector-index).

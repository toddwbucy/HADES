# Design: workspace operations, the agent proposes and Todd commits (g8)

A workspace is a scratch surface inside a user's database. The person and the agent work on it with one set of operations. Both can collect, mark and propose. Only the person's credential can commit a proposal to the graph.

In this document "the person" is the user who owns the database. "The agent" is a program that works for that person, such as Claude Code.

## What this is for, and why now

The 2026-12-18 vision makes the workspace the product. The person and the agent read, highlight, pin and link with the same tools, and nothing reaches the graph unseen. No such store exists today. The graph viewer's tray holds six references in one browser tab and is lost on reload (`docs/frontend-workspace.md:56`). The reading desk covers one document per session, and its accept step is reachable only on the backend host.

It comes now because the next four goals stand on it. g9 pairs the front end with Claude Code. g10 shows a document with highlights. g11 collects from the graph into a workspace. g12 saves a workspace as a node. Each calls the operations designed here. g7 has settled what a user is, so this design can say who may commit.

The owner's decisions this design rests on:

- 2026-12-18: the agent proposes and Todd commits to the graph. The database is the source of truth.
- 2026-12-18, the sketch: a workspace is scratch by default. One operation set serves the person and the agent. The person's view never moves on its own.
- 2026-12-23: each install is a user that owns one private database. There is no shared database.
- 2026-12-24: where workspaces, highlights and proposals live is designed here (hub choice c-my17ksnv). HADES keeps no sync and no file versions (c-my17ksnu).
- 2026-12-21, a note carried into this step: a user changing their own default database while working.

## Goals, non-goals, anti-goals

### Goals

- A workspace is stored in the database. It survives a reload and a new session.
- One closed set of operations. The person and the agent call the same ones.
- Every operation is recorded with the credential that made it. No caller can name itself.
- A proposal reaches the graph only through a commit. Only the person's credential can commit, decline or undo one.
- A commit writes the graph rows and its own record together, or writes nothing.
- All of it stays inside the user's own database, behind the g7 wall.

### Non-goals

- Any screen. The document view is g10 and graph navigation is g11.
- Hooks, client certificates and the viewer on MCP (g9).
- Saving a workspace as a node, what gets embedded, and placing new files (g12).
- The highlight palette, and whether a highlight alone carries a proposal (g10).
- Changing the reading desk. It stays as built.
- Search over committed notes. A commit writes rows and embeds nothing.
- Graph-embed training over committed links. The loader reads only the collections the schema's `relation_order` names (CLAUDE.md, critical rule 4).
- The task board. CLAUDE.md treats it as deferred work (critical rule 2).
- Sharing a workspace between two users.
- A `hades` CLI group for workspaces. The operations are served over MCP and the Unix socket.
- Sync between machines and versions of files.
- Touching `Conveyance_KG`.

### Anti-goals

- A commit that an agent's credential can make.
- A caller that says who it is in the request and is believed.
- A row in the graph with no record of who proposed it and who committed it.
- A commit that half happens.
- One set of operations for the person and another for the agent.
- Tool text that tells the agent what to do.

## What exists today

- **The reading desk is the nearest thing to a workspace.** A session covers one source and holds highlights, proposals, pins and focus (`reading/model.rs:70`). Each change appends an event with a hash chain, in one transaction with the change (`reading/mod.rs:389`, `reading/mod.rs:432`).
- **Its propose and accept split is by command, not by caller.** `reading.propose` is provisioning tier and lets an agent propose or post pins only (`dispatch.rs:1126`, `reading/model.rs:323`). `reading.mutate` carries accept and is admin tier (`dispatch.rs:1131`). Only the Unix socket reaches admin tier.
- **Who did it is a label the caller types.** `actor` is "attribution, not credentials" (`reading/model.rs:1`, `mcp_server.rs:748`, `docs/guided-reading.md:213`).
- **An accept writes into the session's own graph.** It writes a note node and a basis edge, or one relation edge, into `reading_<id>_nodes` and `reading_<id>_edges`, each stamped `_hades` (`reading/model.rs:533`, `reading/mod.rs:426`).
- **Five `hades_reading_` collections already sit in the graph database** (`reading/mod.rs:14`, `reading/chat/mod.rs:14`).
- **The authoring tools write the graph directly.** `kg_create`, `kg_add_node` and `kg_add_edge` are provisioning tier (`dispatch.rs:1189`). They write `NAME_nodes` and `NAME_edges`. An edge may end at the graph's own nodes, at `documents` or at `codebase_files` (`dispatch.rs:3868`). Each row is stamped `basis: authored` (`dispatch.rs:3900`).
- **One switch for the whole endpoint already means "propose only".** `--mcp-guided-reading` refuses every provisioning command except `reading.propose` (`service.rs:376`).
- **Since s11 each credential has a name, and no handler sees it.** The transport sets `policy.caller` (`service.rs:79`, `mcp_clients.rs:235`). It reaches the log (`mcp_server.rs:1203`). The handler gets the pool, the config and the command (`service.rs:500`).
- **One place already puts transport authority onto a command.** `apply_transport_authority` sets the attach scope on `db.figure`, in a field the wire skips (`service.rs:217`).
- **A command has one tier, and a network client has two choices.** The tier is matched per command (`dispatch.rs:1120`). A client is `read` or `provision`, and neither reaches admin (`mcp_clients.rs:31`).
- **s34, in review, holds a client with an account to its own database.** On branch `feat/s34-mcp-accounts`, `mcp_clients.rs` refuses two entries that share an account, and refuses a second entry on an account's database.
- **`hades_workspace` is a taken name.** It holds a database's embedding profile (`embedding_profile/store.rs:25`).

## Approaches

Three ways to place the workspace.

- **A. In the user's one database.** Four `hades_ws_` collections sit beside the graph. A HADES tier holds the agent back, and ArangoDB collection grants can hold it back too.
- **B. A second database per user.** This is the 2026-12-18 plan: a meta database beside the content database.
- **C. The front end keeps the workspace.** The state lives in the browser or a local file, and only proposals go to the backend. The agent reaches HADES only through MCP on the backend, so it could not read or write the workspace. A reinstall would lose it. It breaks the rule that the database is the source of truth. Not recommended.

What A and B cost:

| | A. In the user's one database | B. A second database per user |
| --- | --- | --- |
| Grants | None new | A second `rw` grant for the user and a second `none` grant for `hades` |
| `hades user` (s35) | Unchanged | `add`, `transfer`, `remove`, `list` and the mark each handle two databases |
| The s34 wall | Unchanged. One client, one database | "Its own database" becomes two names, in the pool lookup and in the write gate |
| Backups (s33) | One dump. Workspace and graph are always in step | Two dumps that must be taken together. A restore of one alone leaves proposals that point at missing graph rows |
| A commit | One transaction, as the reading desk does today (`reading/mod.rs:389`) | Two writes in two databases. ArangoDB cannot join them. A crash between them needs a repair pass |
| Holding the agent back in ArangoDB | Collection grants on four fixed names | Database grants, which are simpler |
| The five `hades_reading_` collections | Stay where they are | Move, or stay split from the rest |
| A graph-only export | Leaves out names that start with `hades_ws_` | The graph database holds only the graph |
| The wall between users | As g7 built it | The same strength, with twice the grants to get right |

The ArangoDB 3.12 manual (Databases) says the collections of one database cannot be accessed from another database. So under B no single transaction can cover a proposal and the graph row it becomes.

I recommend A. g7 built its wall, its admin command and its checks for one database per user. A keeps a commit to one transaction. The one thing B does better is a simple database grant that keeps the agent out of the graph, and A gets the same result with collection grants.

## The design

### 1. Where the data lives (depends on g8-where-data-lives)

Four document collections in the user's own database:

| Collection | One row per |
| --- | --- |
| `hades_ws_workspaces` | workspace: name, purpose, discarded flag |
| `hades_ws_entries` | thing in a workspace: an item, a highlight, a pin or a note |
| `hades_ws_proposals` | proposal: its draft, status, who proposed and who decided |
| `hades_ws_events` | operation: the history |

The names are fixed. The first workspace write makes them, as the reading desk makes its own (`reading/mod.rs:72`). With an agent account, `hades user` makes them instead (part 9).

Each of the four gets a route in the catalog coverage table (`docs/model-operation-vocabulary.md:34`), through the read operations in part 5.

### 2. Who is calling

A user gets two kinds of client entry. The entry g7 made is the person's. A new kind of entry is an agent that works for that user.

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
    agent_of: laptop
```

- `agent_of` names an entry that has `arango_user`. Anything else stops startup.
- An agent entry has `tier: read`. It has no `arango_user` and no `default_db` of its own. Its calls run in its user's database.
- A user may have more than one agent entry. History names each one.
- `--mcp-require-accounts` accepts an agent entry, because it resolves to a user.
- The role comes from the file. `arango_user` means person. `agent_of` means agent. No field in a request sets it.

The service layer puts the caller on each workspace command before dispatch: the client name, the role, and the user it belongs to. It does this where it already puts the attach scope onto `db.figure` (`service.rs:217`). The wire skips the field, so a request cannot supply it. A request may still carry a free text label, such as a model name. It is stored as a label and never as identity.

On the Unix socket the caller is recorded as `local` with the role `operator`.

`hades user` gains `agent add` and `agent remove`. `agent add` writes the entry and a token file, as `user add` does for the person. `rotate` covers an agent's token. `remove` of a user removes its agents. After a `transfer`, agent entries stay with their user.

### 3. Two new tiers

Both are made the way provisioning was: a tier of its own, so that a transport can grant exactly it (`dispatch.rs:1078`).

- **Workspace tier:** writes that land only in the four workspace collections.
- **Commit tier:** deciding a proposal, and erasing a workspace.

| Caller | Reads | Workspace tier | Commit tier | Provisioning tier |
| --- | --- | --- | --- | --- |
| Person entry | yes | yes | yes | if `tier: provision` |
| Agent entry | yes | yes | no | no |
| Entry with no account | yes | no | no | as today |
| Unix socket | yes | yes | yes | yes |

Workspace and commit commands join the six writes that may land only in the caller's own database (`service.rs:427`, and s34's rule for a client with an account).

A refusal states what is held. For an agent's commit it reads like this: "commit, decline, retract and delete are held for the credential that owns database 'laptop_kb'. This credential is an agent of that user."

### 4. A workspace and its entries

A workspace has a name, a purpose and a discarded flag. The purpose is a short note on what the person or the agent was after. g12 may embed it.

An entry is one of four kinds:

| Kind | Holds |
| --- | --- |
| item | A pointer to something the library holds, as `collection/key`, with an optional excerpt |
| highlight | A marked span in a document, or a box on a figure: the anchor, a label, and the document's content hash at that moment |
| pin | A pointer left for the other party, with a note and a seen flag |
| note | Free text, on the workspace or on another entry |

The anchor follows the reading desk's `Anchor` (`reading/model.rs:11`). HADES keeps no file versions (c-my17ksnu), so the content hash is how a highlight on a changed file shows as stale.

Every pointer is `collection/key` in the same database. A pointer that names another database is refused, as the chat context refuses one today (`reading/chat/workspace.rs:26`).

Each entry records who added it. Removing an entry marks it removed. Nothing is erased until the person deletes the workspace.

### 5. The operation set

Seventeen operations on three commands. A command has exactly one tier, so there is one command per tier.

| Operation | Command and tier | What it does | Agent may call |
| --- | --- | --- | --- |
| list | `workspace.read`, agent tier | Every workspace: name, purpose, counts, last activity | yes |
| state | `workspace.read` | One workspace: its entries and its proposals | yes |
| proposals | `workspace.read` | Proposals by status, across all workspaces | yes |
| history | `workspace.read` | The events of one workspace, oldest first, in pages | yes |
| create | `workspace.write`, workspace tier | A new workspace with a name and a purpose | yes |
| rename | `workspace.write` | Change the name or the purpose | yes |
| add | `workspace.write` | Add an entry | yes |
| change | `workspace.write` | Change an entry's label, note or seen flag | yes |
| remove | `workspace.write` | Mark an entry removed | yes |
| discard | `workspace.write` | Hide a workspace from the list | yes |
| restore | `workspace.write` | Bring a discarded workspace back | yes |
| propose | `workspace.write` | Record a draft node or a draft edge | yes |
| revise | `workspace.write` | Replace the draft of a pending proposal | yes |
| commit | `workspace.decide`, commit tier | Write a pending proposal to the graph | no |
| decline | `workspace.decide` | Close a pending proposal, with an optional reason | no |
| retract | `workspace.decide` | Remove what a commit wrote | no |
| delete | `workspace.decide` | Erase a discarded workspace | no |

Rules that hold for every write:

- It carries a request id. The same id with the same payload returns the first result. The same id with a different payload is refused. This is the reading desk's rule (`reading/mod.rs:391`).
- Adding never conflicts. A change to one entry or one proposal names that thing's revision, and a stale revision is refused.
- Every result is bounded. The plan sets the limits, following the reading desk's (`docs/guided-reading.md`, "Bounds and recovery").

Delete erases a discarded workspace, its entries, its history and its proposals that never reached the graph. A workspace with a committed proposal is refused by name. Its history is the record behind rows in the graph.

On MCP the tools are listed for every client. An agent that calls a commit tool is refused by tier, as a `read` client that calls `ingest_start` is today.

### 6. Proposals, and what a commit writes

A proposal is pending, then committed or declined. A committed one can be retracted.

A draft is a node or an edge:

| Draft | Fields |
| --- | --- |
| node | `graph`, `label`, `text`, `is`, `is_not`, `evidence`, `links`, `inferred`, `rationale` |
| edge | `graph`, `from`, `to`, `relation`, `text`, `evidence`, `inferred`, `rationale` |

The fields follow the reading desk's `Draft` (`reading/model.rs:37`), so one review screen fits both. `evidence` lists entries of the same workspace. `links` lets a new node name edges from itself to existing objects. An inferred draft needs a rationale.

`graph` names an authored graph made by `kg_create`. When it is left out, the draft targets the database's default authored graph, `notes`. That graph is made with the workspace collections.

Either party may propose. Either party may revise a pending proposal. Each revision records who made it.

**Commit.** The person's call names the proposal and the revision the person reviewed. One transaction then does all of this (depends on g8-where-data-lives):

1. Checks the draft again. Each end of an edge must still exist, in a collection the graph admits.
2. Writes the row or rows into `<graph>_nodes` and `<graph>_edges`, through the code `kg_add_node` and `kg_add_edge` use (`dispatch.rs:3892`, `dispatch.rs:3905`). Keys come from the proposal id, so a retry cannot write twice.
3. Copies the evidence into each row, so that removing an entry later breaks nothing.
4. Stamps each row: `_hades` holds `basis: authored`, `source: workspace`, the workspace, the proposal and its revision, who proposed, who last revised, who committed and when.
5. Sets the proposal to committed with the ids it created.
6. Appends the event.

A commit adds rows to an authored graph and changes nothing else. It never changes a row that ingest owns. It embeds nothing. `graph_neighbors`, `graph_traverse` and `db_get` return the new rows. `db_query` does not find them.

**Decline** closes the proposal and writes nothing to the graph.

**Retract** removes the rows a commit created, and only those. It checks that each row still carries this proposal's stamp. It refuses when another edge ends at a row it would remove.

### 7. History

Every write and every decision appends one event to `hades_ws_events`, in the same transaction as the change. An event holds the workspace, a sequence number, the operation and its payload, the caller from part 2, the optional label, the time, and the hash of the event before it. This is the reading desk's pattern (`reading/mod.rs:432`).

### 8. The existing tools

| Tool | In g8 |
| --- | --- |
| `kg_create`, `kg_add_node`, `kg_add_edge` | Stay at provisioning tier. An agent entry never holds that tier, so they become the person's tools. A commit writes through the same code |
| `ingest_start`, `db_schema_init` | Stay. An agent entry is refused them |
| `create_database` | Stays. g7 already refuses it for a client with an account |
| `reading_propose`, `reading_context`, `reading_exchange_context` | Stay as built. `reading_propose` is provisioning tier, so an agent entry is refused it |
| `workspace.read`, `workspace.write`, `workspace.decide` | New |

The reading desk and the workspace do not meet in g8. A reading session is opened by `reading.open`, which is admin tier (`dispatch.rs:1127`). Only the Unix socket reaches that tier, and g7 gives the socket's `hades` account no access to a user's database. So no user's database can hold a reading session until g9 or g10 changes that.

### 9. The agent's own ArangoDB account (depends on g8-agent-wall)

Each user gets a second ArangoDB account, shared by that user's agent entries. The user's entry names it:

```yaml
    agent_account: laptop_agent
```

Its password sits in the users folder under the g7 rules. Its grants on the user's database:

| On | Grant |
| --- | --- |
| The database | `ro` |
| Every collection without a grant of its own (`*`) | `ro` |
| Each of the four `hades_ws_` collections | `rw` |
| `_system` | `none` |

The ArangoDB 3.12 manual (User Management) says a document write needs `rw` on the collection and at least `ro` on the database. Creating a collection needs `rw` on the database. A `*` collection grant sets the level for every collection with no grant of its own.

- A call with an agent entry's credential connects as this account, through the seam s34 built (`PoolCache::entry_for`).
- ArangoDB then refuses an agent's write to any graph collection, whatever HADES allowed.
- The account cannot create a collection. So `hades user` makes the four workspace collections and the `notes` graph, and sets the grants. `hades user agent add` makes the account when the user has none.
- `hades user list` shows the account and marks any grant that differs. `transfer` takes the old user's agent account off the database and puts the new user's on it. `remove` deletes the account with its user.
- When a later goal adds a workspace collection, an operator runs one `hades user` command to create and grant it for each user.

This wall stops a HADES bug, such as a write tool given the wrong tier. A HADES gate has failed here before: a schema seed landed in a database that was served only for reading (#193, `service.rs:420`). The wall does not stop an agent that reads the person's token on the same machine. Who can read which file is the environment's business, as in g7.

### 10. Cross-database acceptance

In the 2026-12-18 plan, proposals lived in a meta database and the graph in a content database. Accepting a proposal meant reading one database and writing the other. That is how I read the phrase, from the vision note and the sketch.

With part 1, both sit in one database, and a commit is one transaction. The cross-database part is gone. Three things are left of it:

- The commit is all or nothing. Part 6 and the checks hold it to that.
- A pointer never leaves the database (part 4).
- A link between two users' databases stays out. g7 gives a user one database and no reach into another.

If Todd picks a second database, the phrase comes back in full. See the first decision below.

### 11. A user changing their own default database

This is closed by g7. One user holds one database, so there is nothing to change to. The operator sets it at `hades user add` and moves it with `hades user transfer`. Nothing is remembered per caller.

The same note sits on s23 and falls with it. It returns only if a user is ever given a second database, which no goal plans.

### 12. Documents

- `docs/daemon-protocol.md`: the two tiers and the three commands.
- `docs/model-operation-vocabulary.md`: the tier table, the operations, and four rows in the coverage table.
- `docs/mcp-deployment.md`: `agent_of`, the role, the refusals, and `agent_account`.
- `deploy/systemd/README.md`: the runbook for an agent credential.
- `CHANGELOG.md`.
- CLAUDE.md names four tiers and one kind of client. The owner edits that file. The pull request names the lines that go stale.

## Decisions for Todd

### Where the workspace data lives

On 2026-12-18 the owner put this data in a meta database. On 2026-12-23 the owner gave each user one database and nothing else. Both cannot hold, and the answer sets what `hades user`, the backups and every commit have to handle.

```decision g8-where-data-lives
question: Where do workspaces, entries, proposals and history live?
options:
- own-database: In the user's one database, in four hades_ws_ collections beside the graph. No new grants, one backup, the hades user command is unchanged, and a commit is one transaction.
- second-database: In a second database per user, as the 2026-12-18 sketch had it. Every grant, backup and hades user command handles two databases, and a commit cannot be one transaction.
recommend: own-database
about: s22
```

With `own-database` the design stands as written. With `second-database`:

- Part 1 moves the four collections into a second database per user.
- Part 6 loses the single transaction. A commit writes the graph rows first, then marks the proposal. A repair pass finishes or reports any proposal left between the two.
- s34's rule gains a second name per client, and `hades user` handles two databases.
- Part 9 gets simpler: `rw` on the workspace database and `ro` on the graph database, with no collection grants.
- One more build step is needed, for the second database and the repair pass.

### Whether ArangoDB holds the agent back

A HADES tier check stops an agent's commit either way. The question is whether the database must refuse it too, as g7 chose for the wall between users. Here it costs a second account per user.

```decision g8-agent-wall
question: Should ArangoDB itself refuse an agent's write to the graph, or is the HADES tier check enough?
options:
- agent-account: Each user gets a second ArangoDB account for its agents, read-only on the graph and read-write on the workspace collections. ArangoDB refuses an agent's graph write even when HADES is wrong. It costs a second account and password file per user, and one operator command each time a later goal adds a workspace collection.
- hades-tier-only: Agent calls run as the user's own ArangoDB account, and only the HADES tier check stops a commit. Nothing new on the ArangoDB side. A HADES bug in that check would let an agent write the graph.
recommend: agent-account
about: s22
```

With `agent-account` the design stands as written. With `hades-tier-only`:

- Part 9 and build step 3 are dropped. The `agent_account` field is not added.
- An agent entry connects as its user's account.
- The first workspace write makes the collections and the `notes` graph.
- The last isolated check in "Checks" is dropped.

## Calls of mine

Todd has not ruled on these. Each can be changed before the plan is written.

1. **The person and the agent are two client entries.** CLAUDE.md's rule is that authority comes from the transport, never from request bytes. g7 left separate tokens for one user to g9, and g8 cannot work without them.
2. **An agent entry gets what `--mcp-guided-reading` gives a client today:** no ingest and no direct graph write. Until the front end holds the person's credential, an ingest over MCP uses the person's token.
3. **The person's entry holds the workspace and commit tiers whatever its `tier` says.** `read` and `provision` keep their meaning: ingest, schema and direct graph writes.
4. **A client with no account gets no workspace write.** A workspace belongs to a user's database.
5. **Three commands, one per tier,** with the operation as a field. Whether MCP shows three tools or one per operation is left to the plan.
6. **The prefix is `hades_ws_`.** `hades_workspace` is taken.
7. **The reading desk is not changed.** g10 designs the document view on these operations and decides what becomes of the desk.
8. **A commit lands in an authored graph made by `kg_create`.** The default one is named `notes`. One graph per database keeps a user's projects linkable.
9. **A link ends at a document, a code file or an authored node,** as `kg_create` allows today. A passage is cited as evidence with the document's content hash, because a re-ingest replaces chunks.
10. **No revision check on the whole workspace.** The reading desk's check would make the person and the agent block each other.
11. **Decline, retract and delete go with commit.** Deciding is the person's. Without retract, no MCP tool can undo a wrong commit, and the fix would fall to an operator on the backend host.
12. **One agent account per user, not one per agent entry.** ArangoDB needs to tell the person from the agents. History names the entry.
13. **History keeps the reading desk's hash chain.** The code exists and the cost is small.
14. **The default database note is closed** (part 11).

## Checks

- **Unit tests,** no server: the clients file rules for `agent_of`. The tier each kind of caller holds. A request that carries its own caller field is refused. Each of the seventeen operations lands on the command and tier in part 5.
- **Isolated ArangoDB tests,** on the logins-on test server s34 added:
  - The person and the agent of user A each add an entry to one workspace. History names each credential and its role.
  - User B and B's agent list no workspace of A's.
  - A's agent proposes a note and a link. Its commit is refused and nothing is written.
  - A's commit writes both. `graph_neighbors` returns them. Each row names who proposed and who committed.
  - The same commit sent twice returns the same ids and writes no second row.
  - A commit made to fail after its graph write leaves no graph row and a pending proposal.
  - A commit of revision 1 after the proposal moved to revision 2 is refused.
  - Retract removes the rows the commit wrote and no other.
  - With the HADES tier check bypassed, ArangoDB refuses the agent account's write to `notes_nodes` and accepts its write to `hades_ws_entries` (depends on g8-agent-wall).
- **Catalog tests:** the directive phrase test passes over the new tool text (`mcp_protocol_tests.rs:385`). The coverage table lists the four collections with a route.
- **On VM 180,** with check users dropped after: the isolated checks again over real MCP, with two tokens per user and both proxies in the path.
- **The real user,** last: Claude Code on the laptop holds the `reader` credential. It adds a pin and proposes a link in a workspace. Its commit is refused. A check script that holds the `laptop` credential commits it. `graph_neighbors` shows the link.

## Proposed build steps

1. **Person and agent credentials, and the workspace store.** `agent_of`, the caller stamped on each command, the two tiers, the four collections, the four read operations and the seven write operations that are not proposals. `hades user agent add` and `agent remove` for the entry and token.
   Touches: `crates/hades-cli/src/commands/mcp_clients.rs`, `mcp_server.rs`, the `hades user` module from s35, `crates/hades-core/src/service.rs`, `dispatch.rs`, a new module under `crates/hades-core/src/`, `scripts/test_isolated_database.py`, the documents in part 12.
   Check: on the logins-on test server, the person and the agent of one user each add an entry to one workspace, history names each credential and role, a second user sees none of it, and a request that names its own caller is refused.
2. **Propose, commit, decline and retract.** The proposal store, the commit transaction through the `kg_add_node` and `kg_add_edge` code, the stamp, and a check script for the person's side.
   Touches: the new module, `crates/hades-core/src/dispatch.rs`, `service.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, a new `scripts/check_workspace_ops.py` modeled on `scripts/check_mcp_workflow.py`.
   Check: the agent proposes a note and a link, and its commit is refused and writes nothing. The person's commit writes both, a repeat returns the same ids, and a commit broken part way leaves no row and a pending proposal.
3. **The agent's own ArangoDB account** (depends on g8-agent-wall). The account, its grants, its password file, `agent_account` on the entry, and `hades user` making the workspace collections.
   Touches: the `hades user` module, `crates/hades-cli/src/commands/mcp_accounts.rs` from s34, `mcp_clients.rs`, `deploy/systemd/README.md`, `docs/mcp-deployment.md`, the logins-on tests.
   Check: with the HADES tier check bypassed, ArangoDB refuses the agent account's write to a graph collection and accepts its write to a workspace collection. `hades user list` shows the account and its grants.
4. **Deploy g8 on VM 180 with the laptop's two credentials.** The laptop gets its agent credential, and Claude Code's MCP entry moves to it.
   Touches: the deployment only, and its runbook.
   Check: the last two items of "Checks".

## Assumes from other goals

- **g7 (s34 to s36):** each user has an account, a database and a client entry. `hades user` exists. VM 180 runs with accounts required.
- **g9:** the front end and Claude Code present different credentials. The front end's maps to the person's entry and Claude Code's to an agent entry, whatever form the credential takes. The hook tells the agent which workspace is open and what the person is pointing at. g8 stores neither. When the viewer moves to MCP, the person's reading desk commands (admin tier today, `dispatch.rs:1127`) need the commit tier.
- **g10:** the palette of highlight labels, and whether a highlight alone carries a proposal. Which stored text an anchor is checked against. What becomes of the reading desk.
- **g11:** "add to workspace" is the add operation with an item.
- **g12:** saving a workspace is a new draft kind on the same commit path. What gets embedded. A file dropped into a workspace.
- **g13:** who starts an ingest. In this design an agent's credential cannot. Whether folder and file nodes become ends of a link.
- **g14 (s33):** a backup takes the `hades_ws_` collections with the database, and the plain export names them.

## Not verified

- I ran no build, no test, no database and no service. Every claim about the code comes from reading it at main `60b5c6a`.
- s34 is on a branch in review. I read it there. Its names can change before it merges.
- s35 is not built. The `hades user` commands this design extends do not exist yet.
- The grant rules in part 9 come from the ArangoDB 3.12 manual. Nothing was run to confirm that a stream transaction honors a collection grant, or that a collection grant can be set before the collection exists.
- That the deployed proxies pass a write from an account with `ro` on the database. g7 found that they pass the login header through. It was not tested here.
- Whether the reading desk's hash chain code can be shared as it is.
- Whether `kg_create`'s fixed end collections are enough once g13 adds folder and file nodes.
- The g9 and g13 designs are being written at the same time as this one. I did not see them.

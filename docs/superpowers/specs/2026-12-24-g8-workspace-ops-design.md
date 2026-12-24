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
- 2026-12-24: workspace data lives in the user's one database, and each user's agents get an ArangoDB account of their own. Both picks are under "Decided".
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
- The highlight kind of entry: its fields, its check against the stored text, its palette, and whether a highlight alone carries a proposal (g10). g8 names the kind and builds none of it.
- Changing the reading desk. g8 leaves it alone.
- Search over committed notes. A commit writes rows and embeds nothing.
- Graph-embed training over committed links. The loader reads only the collections the schema's `relation_order` names (CLAUDE.md, critical rule 4).
- The task board. CLAUDE.md treats it as deferred work (critical rule 2).
- Sharing a workspace between two users.
- A user approving kinds of agent writes ahead of time ("always allow" rules). Every agent write to the graph is a proposal.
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
- **s34, on main since 2026-12-24 (pull request 288), holds a client with an account to its own database.** `mcp_clients.rs` refuses two entries that share an account, and refuses a second entry on an account's database.
- **`hades_workspace` is a taken name.** It holds a database's embedding profile (`embedding_profile/store.rs:25`).

## Approaches

Three ways to place the workspace.

- **A. In the user's one database.** Four `hades_ws_` collections sit beside the graph. A HADES tier holds the agent back, and ArangoDB collection grants hold it back too.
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

Todd picked A on 2026-12-24. It was my recommendation. g7 built its wall, its admin command and its checks for one database per user. A keeps a commit to one transaction. The one thing B does better is a simple database grant that keeps the agent out of the graph, and A gets the same result with collection grants.

## The design

### 1. Where the data lives

Four document collections in the user's own database:

| Collection | One row per |
| --- | --- |
| `hades_ws_workspaces` | workspace: name, purpose, discarded flag |
| `hades_ws_entries` | thing in a workspace: an item, a highlight, a pin or a note |
| `hades_ws_proposals` | proposal: its draft, status, who proposed and who decided |
| `hades_ws_events` | operation: the history |

The names are fixed. One function makes the four collections and their indexes. In build steps 1 and 2 the first workspace write calls it, as the reading desk makes its own (`reading/mod.rs:72`). From build step 2 it also makes the `notes` graph (part 6). From build step 3 `hades user` calls it too, because an agent account cannot make a collection (part 9).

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
- An agent acts for its user. Every write an agent makes is recorded with two names: the agent's entry and the user it acts for.

The service layer puts the caller on each workspace command before dispatch: the client name, the role, and the user it belongs to. For a person the user is the person's own entry. For an agent it is the entry that `agent_of` names. The service layer does this where it already puts the attach scope onto `db.figure` (`service.rs:217`). The wire skips the field, so a request cannot supply it. A request may still carry a free text label, such as a model name. It is stored as a label and never as identity.

Every read that returns an entry, a proposal or an event returns the same three with it: the name, the role and the user.

On the Unix socket the caller is recorded as `local` with the role `operator`.

`hades user` gains `agent add` and `agent remove`. s35 builds exactly one ArangoDB account for each user. g8 does not change that, and s35 is built as its plan says. In build step 1, `agent add` writes a clients file entry and a token file, and nothing else. It asks for no ArangoDB root password. `rotate` covers an agent's token. `remove` of a user removes its agent entries in the same rewrite of the file. After a `transfer`, agent entries stay with their user. Build step 3 adds the account part to `agent add` (part 9).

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

Two walls keep an agent's write out of the graph.

- **The first wall is this tier check.** HADES refuses an agent's commit before any write.
- **The second wall is ArangoDB.** An agent's calls log in as the user's agent account, which can write only the workspace collections (part 9).

The second wall does not exist until build step 3 is built and deployed. Until then an agent's calls log in as its user's own account. A write command given the wrong tier would then let an agent write the graph as its user. So the tier check is tested as if it stood alone (see "Checks").

An agent entry is also refused every command that writes outside the workspace collections, whatever tier that command has. Today those are the task board's write commands, which are agent tier. MCP serves two of them, `task_create` and `task_update`. After build step 3 ArangoDB would refuse them for the agent account anyway. HADES refuses them first, and the refusal names the command.

A refusal states what is held. For an agent's commit it reads like this: "commit, decline, retract and delete are held for the credential that owns database 'laptop_kb'. This credential is an agent of that user."

### 4. A workspace and its entries

A workspace has a name, a purpose and a discarded flag. The purpose is a short note on what the person or the agent was after. g12 may embed it.

An entry is one of four kinds:

| Kind | Holds |
| --- | --- |
| item | A pointer to a row the library holds, as `collection/key`, with an optional excerpt |
| highlight | A marked span in a document, or a box on a figure. g10 fixes its fields and builds it (g10 design, 5.3) |
| pin | A pointer left for the other party, with a note and a seen flag |
| note | Free text, on the workspace or on another entry |

g8 builds item, pin and note. The list of kinds can grow. HADES keeps no file versions (c-my17ksnu), so g10's highlight carries the document's content hash at the moment it was marked. That is how a highlight on a changed file shows as stale.

Every pointer is `collection/key` in the same database, in a field named `target`. It has no part that names a database, so it cannot leave this one. It may name any collection of the database except one whose name starts with `_` or `hades_`. Those hold ArangoDB's and HADES's own records. g8 keeps no list of collections. So a folder or a file of the home map (g13), an edge row and a saved workspace (g12) can be pointed at with no change here. The row must exist when the entry is added, and a pointer to a row that is not there is refused. g8 writes this check itself. It uses nothing from the Codex chat (`reading/chat/`), which g9 removes.

One `add` call takes 1 to 100 entries under one request id. It adds all of them or none. An item with no excerpt, whose pointer the workspace already holds as a live item with no excerpt, is not added again. The call returns the entry that exists and says that it added nothing for it. So collecting the same thing twice is safe.

A workspace holds at most 5,000 live entries, so that a save of it (g12) fits in one transaction. Removed entries do not count.

Each entry records who added it: the name, the role and the user (part 2). Removing an entry marks it removed. Nothing is erased until the person deletes the workspace.

### 5. The operation set

Seventeen operations on three commands. A command has exactly one tier, so there is one command per tier.

| Operation | Command and tier | What it does | Agent may call |
| --- | --- | --- | --- |
| list | `workspace.read`, agent tier | Every workspace: name, purpose, counts, last activity | yes |
| state | `workspace.read` | One workspace: its entries, oldest first and in pages, and its proposals | yes |
| proposals | `workspace.read` | Proposals by status, across all workspaces | yes |
| history | `workspace.read` | The events of one workspace, oldest first, in pages | yes |
| create | `workspace.write`, workspace tier | A new workspace with a name and a purpose | yes |
| rename | `workspace.write` | Change the name or the purpose | yes |
| add | `workspace.write` | Add 1 to 100 entries, all or none | yes |
| change | `workspace.write` | Change an item's excerpt, a pin's note or seen flag, or a note's text | yes |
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
- A call that changes nothing appends no event.

The operations of a command can grow. A later goal adds an operation to the command whose tier it needs, and the operation takes that tier.

Delete erases a discarded workspace, its entries, its history and its proposals that never reached the graph. A workspace with a committed proposal is refused by name. Its history is the record behind rows in the graph. A proposal that was committed and then retracted has no rows in the graph, so it does not hold a delete back.

On MCP the tools are listed for every client. An agent that calls a commit tool is refused by tier, as a `read` client that calls `ingest_start` is today.

### 6. Proposals, and what a commit writes

A proposal is pending, then committed or declined. A committed one can be retracted.

A draft is a node or an edge:

| Draft | Fields |
| --- | --- |
| node | `graph`, `label`, `text`, `is`, `is_not`, `evidence`, `links`, `inferred`, `rationale` |
| edge | `graph`, `from`, `to`, `relation`, `text`, `evidence`, `inferred`, `rationale` |

The fields follow the reading desk's `Draft` (`reading/model.rs:37`), so one review screen fits both. `evidence` lists entries of the same workspace. `links` lets a new node name edges from itself to existing objects. An inferred draft needs a rationale.

`is` and `is_not` differ from the reading desk's in one way. Each is a list of statements, on the draft and on the committed note. A statement holds its text, the entry it came from, the proposal that put it there, who proposed it and who committed it. g10 adds a statement to a committed note through a draft kind of its own. With a list from the start, that changes no note that is already stored.

`graph` names an authored graph made by `kg_create`. When it is left out, the draft targets the database's default authored graph, `notes`. That graph is made with the workspace collections.

Either party may propose. Either party may revise a pending proposal. Each revision records who made it.

**Commit.** The person's call names the proposal and the revision the person reviewed. One transaction then does all of this:

1. Checks the draft again. Each end of an edge must still exist, in a collection the graph admits.
2. Writes the row or rows into `<graph>_nodes` and `<graph>_edges`, through the code `kg_add_node` and `kg_add_edge` use (`dispatch.rs:3892`, `dispatch.rs:3905`). Keys come from the proposal id, so a retry cannot write twice.
3. Copies the evidence into each row, so that removing an entry later breaks nothing.
4. Stamps each row: `_hades` holds `basis: authored`, `source: workspace`, the workspace, the proposal and its revision, who proposed, who last revised, who committed and when.
5. Sets the proposal to committed with the ids it created.
6. Appends the event.

For the two draft kinds g8 builds, a commit adds rows to an authored graph and changes nothing else, and it embeds nothing. `graph_neighbors`, `graph_traverse` and `db_get` return the new rows. `db_query` does not find them.

No commit of any kind changes a row that ingest owns. A later goal can add a draft kind with its own commit and its own collections, and g12 adds one. Such a kind names the collections its commit writes, and the agent account gets no write grant on them.

g10 adds the one kind whose commit changes a row: it adds a statement to a committed note. g8 sets three conditions for it. It changes only the `is` and `is_not` lists, on a note that a workspace commit made. Each statement carries its own record of who proposed it and who committed it. A retract of the note is refused while the note holds a statement from another committed proposal.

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
| `reading_propose`, `reading_context` | g8 leaves them as built. `reading_propose` is provisioning tier, so an agent entry is refused it |
| `reading_exchange_context` | g8 neither uses it nor changes it. g9 removes it with the Codex chat, and g8 is the same with or without it |
| `task_create`, `task_update` | Stay at agent tier for every other client. An agent entry is refused them, because they write outside the workspace collections (part 3) |
| `workspace.read`, `workspace.write`, `workspace.decide` | New |

The reading desk and the workspace do not meet in g8. A reading session is opened by `reading.open`, which is admin tier (`dispatch.rs:1127`). Only the Unix socket reaches that tier, and g7 gives the socket's `hades` account no access to a user's database. So no user's database can hold a reading session. g9 does not change that. Its pick `read-first` removes the reading desk with the tunnel viewer until g10.

### 9. The agent's own ArangoDB account

Each user gets a second ArangoDB account. All of that user's agent entries share it. The user's entry names it:

```yaml
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    arango_user: laptop
    default_db: laptop_kb
    agent_account: laptop_agent
```

Its password sits in the users folder under the g7 rules, as `laptop_agent.password`. Its grants:

| On | Grant |
| --- | --- |
| The user's database | `ro` |
| Every collection of it without a grant of its own (`*`) | `ro` |
| Each of the four `hades_ws_` collections, by name | `rw` |
| `_system` | `none` |

The ArangoDB 3.12 manual (User Management) says a document write needs `rw` on the collection and at least `ro` on the database. Creating a collection needs `rw` on the database. A `*` collection grant sets the level for every collection with no grant of its own.

Each grant names its collection. No grant follows the `hades_ws_` prefix. So a later goal can add a workspace collection that the agent account only reads, and g12 adds one.

- A call with an agent entry's credential connects as this account, through the seam s34 built (`PoolCache::entry_for`). A pool is keyed by account and database. So the person and the agents of one user get two pools on one database.
- ArangoDB then refuses an agent's write to any graph collection, whatever HADES allowed.
- The account cannot create a collection. So `hades user` makes the four workspace collections and the `notes` graph, and sets the grants.

**What this adds to s34 and s35.** s34's loader refuses the same `arango_user` on two entries. It also refuses a second entry that names an account's database (on main, `mcp_clients.rs:185` and `mcp_clients.rs:203`). s35 builds one ArangoDB account for each user. All three stay as they are. The agent account is not a second entry on the user's database. It is one more field on the user's own entry. s35 is built as its plan says, and build step 3 adds what follows.

In the clients file loader:

- `agent_account` is accepted only on an entry that has `arango_user`.
- It follows the account name rule, and `root` and `hades` are refused, as for `arango_user`.
- No account name appears twice in the file, counting `arango_user` and `agent_account` together. So an agent account is never also a user's account, and two users never share one.
- An agent entry still names only `agent_of`. It has no `arango_user`, no `default_db` and no `agent_account`, so it never meets the two s34 rules. Its database and its login come from its user's entry.
- `agent_of` must name an entry that has `agent_account`. An agent entry whose user has none stops startup. No mode lets an agent's calls fall back to the user's own account.

In the account set (`mcp_accounts.rs`), the password of each `agent_account` is read from the users folder under the same file rules as a user's password. A missing or unsafe file stops startup and names the user.

In `hades user`:

- `agent add` makes the agent account when the user has none. Its name is the user's account name with `_agent` added. An account name holds at most 32 characters, so a user whose account name is longer than 26 is refused. An ArangoDB account of that name that this command did not make is never adopted, as in s35.
- It then writes the password file, makes the four workspace collections and the `notes` graph, sets the grants in the table, and writes `agent_account` on the user's entry. Last, it writes the agent's entry and the token file. In that order, a file this command wrote never holds an agent entry without an agent account.
- It needs the ArangoDB root password, as `user add` does. In build step 1 it did not.
- The root backend from s35 gains one call, which sets a grant on one collection. s35 sets database grants only.
- `agent remove` removes the entry. When it removes a user's last agent entry, it also deletes the agent account, its password file and the `agent_account` field. No login is left that nothing uses.
- `list` shows the agent account and marks any grant that differs, the collection grants included. `rotate --password` on a user makes a new password for both of its accounts. `transfer` takes the old user's agent account off the database and puts the new user's on it. `remove` deletes the agent account with its user.
- When a later goal adds a workspace collection, an operator runs one `hades user` command to create and grant it for each user. The command reads each collection and its grant from a list in the code, and the later goal adds to that list.

This wall stops a HADES bug, such as a write tool given the wrong tier. A HADES gate has failed here before: a schema seed landed in a database that was served only for reading (#193, `service.rs:420`). The wall does not stop an agent that reads the person's token on the same machine. Who can read which file is the environment's business, as in g7.

### 10. Cross-database acceptance

In the 2026-12-18 plan, proposals lived in a meta database and the graph in a content database. Accepting a proposal meant reading one database and writing the other. That is how I read the phrase, from the vision note and the sketch.

With part 1, both sit in one database, and a commit is one transaction. The cross-database part is gone. Three things are left of it:

- The commit is all or nothing. Part 6 and the checks hold it to that.
- A pointer never leaves the database (part 4).
- A link between two users' databases stays out. g7 gives a user one database and no reach into another.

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

## What later goals ask of the workspace operations

The g10, g11 and g12 designs each list what they need from g8. This table answers each need, by its number in that design. "In g8" means it is in the operation set from the start, because adding it later would change a stored shape or a wire shape. "Theirs to add" means the later goal's own build step adds it, and the last column says what g8 leaves open for that. "Conflicts" means it cannot hold with g8 as designed. The last two rows were settled after this design was approved, and neither is a numbered need.

| Need | Asks | Answer | What g8 does, or leaves open |
| --- | --- | --- | --- |
| Anchor fields on a highlight entry | g10, 1 | Theirs to add | g8 no longer points at the reading desk's anchor and builds no highlight. The list of kinds grows by one, and no highlight is ever stored in another shape |
| `add` checks a highlight against the stored text | g10, 2 | Theirs to add | `add` runs one check for each kind before it writes. A new kind brings its own check, and a check may read other collections |
| The workspace row holds a palette, `create` takes one, and a commit tier operation changes it | g10, 3 | Theirs to add | The workspace row takes new fields, and `create` can gain an argument that is not required. A row with no palette is valid, and g10 says what it means. The operations of `workspace.decide` can grow |
| Two palette reads | g10, 4 | Theirs to add | The operations of `workspace.read` can grow. A read may read `hades_schema` |
| `add` and `change` check a label against the workspace's palette | g10, 5 | Theirs to add | g8 fixes no set of kinds and stores no label. A palette is data. g10's highlight stores the label with the palette's name and version |
| A highlight and its draft in one call | g10, 6 | Theirs to add | An entry and a proposal can each name the other in a new field. Every workspace write is one transaction over the workspace collections, so one call can write both rows. Build step 2 leaves the field names `entry` and `proposal` free |
| A node draft gains a `type` | g10, 7 | Theirs to add | A draft takes new fields that are not required |
| `is` and `is_not` hold a list of statements | g10, 7 | In g8 | Build step 2. From the first committed note on, each of the two fields is a list. A statement holds its text, the entry it came from, the proposal that put it there, who proposed it and who committed it (part 6) |
| A third draft kind, `field`, whose commit adds a statement to a committed note | g10, 7 | Theirs to add | It is the one commit that changes a row. g8 sets three conditions (part 6). It changes only those two lists, on a note that a workspace commit made. Each statement carries its own record of who proposed and who committed. A retract of the note is refused while it holds a statement from another committed proposal |
| `change` attaches a highlight again | g10, 8 | Theirs to add | `change` takes the fields of the entry's kind, and a new kind brings its own. The operation name on an event is plain text |
| A checked read of one document's highlights | g10, 9 | Theirs to add | Every kind that points holds its pointer in `target`, so `state` can take a filter on it. A reply can gain fields |
| A commit checks the anchor | g10, 10 | Theirs to add | The first step of a commit is a list of checks, and a refusal carries its reason. A new kind of evidence adds its check |
| Removing a staged highlight closes its proposal, or takes its words out of a staged note | g10, 11 | Theirs to add | A proposal's list of statuses can grow. One condition from g8: only the proposer's own `remove` closes a proposal. Closing someone else's stays the person's decision |
| Both names on a read | g10, 12 | In g8 | Build step 1 stores the name, the role and the user on each entry and returns them. Build step 2 does the same for a proposal |
| A seen flag on items as well as pins, or on pins only | g10, its panel | Decided here | Pins only. A pin is a message to the other party, and an item is not. The flag can be added to items later as a field that is not required |
| `add` takes up to 100 entries, all or none | g11, 1 | In g8 | Build step 1. `add` takes a list from the start (part 4) |
| An item or a pin may point at any row the map shows | g11, 2 | In g8 | Build step 1. Any collection except the `_` and `hades_` names, and the row must exist (part 4) |
| A stated result for a repeat add | g11, 3 | In g8 | Build step 1. The entry that exists comes back, and nothing is added (part 4) |
| A paged read of pointers only | g11, 4 | Theirs to add | `state` pages its entries from the start and takes a filter by kind. The narrower read is a new operation on `workspace.read` |
| A third draft kind, `workspace` | g12, 1 | Theirs to add | A draft is tagged by kind, and the list of kinds can grow |
| A commit that writes outside an authored graph | g12, 2 | Theirs to add | Part 6 holds its "adds rows and changes nothing else" rule to g8's two kinds. A new kind names the collections its commit writes |
| A commit that rewrites a node | g12, 3 | Theirs to add | The same. Keys from the proposal id are the rule for g8's two kinds |
| One embedder call before the commit's transaction | g12, 4 | Theirs to add | A kind may prepare outside the transaction. g8's two kinds embed nothing |
| Retract of a save | g12, 5 | Theirs to add | Retract is written for each kind and checks the stamp, as in part 6 |
| A `saved` mark, and `changed_since_save` | g12, 6 | Theirs to add | The workspace row takes new fields. Build step 1 keeps the number of the workspace's last event on that row, which is what "changed since" compares |
| Two more operations, `placements` and `place` | g12, 7 | Theirs to add | The operations of a command can grow (part 5) |
| A fifth collection, `hades_ws_placements`, and three saved workspace collections, all read-only for the agent account | g12, 8 | Theirs to add | Each grant names its collection and none follows the prefix. A named `ro` grant sits beside the `*` grant with no change to part 9 |
| A third kind of caller, the placement pass | g12, 9 | Theirs to add | The role is stored as plain text, and the list of roles can grow. Only HADES code builds a caller. No request can |
| The stamp and each event name the user a caller acts for | g12, 10 | In g8 | Build step 1 for events and entries. Build step 2 for the stamp |
| An entry can record where it came from | g12, 11 | Theirs to add | An entry row takes new fields that are not required |
| The workspace's own notes as an ordered list with their authors | g12, 12 | In g8 | Build step 1. `state` returns entries oldest first, takes a filter by kind, and names who added each |
| A limit on live entries in one workspace | g12, 13 | In g8 | Build step 1. 5,000 live entries (part 4) |
| Delete is allowed again after a save is retracted | g12, 14 | In g8 | Part 5 says so for every retracted proposal. Build step 2 |
| The `workspace` line of the hook packet | g9, 5.5 | Theirs to add | g8 sets out no packet line and stores no view. g10's last build (s54) writes the line, inside g9's envelope and rule |
| A commit or a retract marks g11's folder summary as old | g11, call 22 | Theirs to add | The call sits in g8's decide code, after a commit or a retract of any kind. g11's s56 adds it, so s56 waits on s40 |

No need conflicts with g8 as designed. Nine answers are "In g8". Seven of those are in build step 1, and two are in build step 2. Twenty-five are a later goal's to add. The one that came nearest to a conflict is g10's `field` draft, because its commit changes a row. It holds under the three conditions in its row.

## Decided

Todd picked both on the hub on 2026-12-24. No choice of this design's own is open.

| Decision | Question | Pick |
| --- | --- | --- |
| `g8-where-data-lives` | Where do workspaces, entries, proposals and history live? | `own-database`. In the user's one database, in four `hades_ws_` collections beside the graph. A second database for each user was turned down |
| `g8-agent-wall` | Should ArangoDB itself refuse an agent's write to the graph, or is the HADES tier check enough? | `agent-account`. Each user gets a second ArangoDB account for its agents, read-only on the graph and read-write on the workspace collections. Todd confirmed this pick when he was asked a second time. The tier check alone was turned down |

A choice from the plan for build step 1, picked on the hub on 2026-12-24 at 2:41 PM: `g8s1-tool-shape`, how many MCP tools carry the workspace operations. The pick is `one-per-operation`. Three tools with a nested operation argument were turned down.

## Calls of mine

The owner approved this design with these calls in it and ruled on one of them alone, call 5. The plan for build step 1 follows them.

1. **The person and the agent are two client entries.** CLAUDE.md's rule is that authority comes from the transport, never from request bytes. g7 left separate tokens for one user to g9, and g8 cannot work without them.
2. **An agent entry gets what `--mcp-guided-reading` gives a client today:** no ingest and no direct graph write. Until the front end holds the person's credential, an ingest over MCP uses the person's token.
3. **The person's entry holds the workspace and commit tiers whatever its `tier` says.** `read` and `provision` keep their meaning: ingest, schema and direct graph writes.
4. **A client with no account gets no workspace write.** A workspace belongs to a user's database.
5. **Three commands, one per tier,** with the operation as a field. MCP shows one tool for each operation. The plan for build step 1 put that to the owner as `g8s1-tool-shape`, and the pick is under "Decided".
6. **The prefix is `hades_ws_`.** `hades_workspace` is taken.
7. **The reading desk is not changed.** g10 designs the document view on these operations and decides what becomes of the desk.
8. **A commit lands in an authored graph made by `kg_create`.** The default one is named `notes`. One graph per database keeps a user's projects linkable.
9. **A link ends at a document, a code file or an authored node,** as `kg_create` allows today. A passage is cited as evidence with the document's content hash, because a re-ingest replaces chunks.
10. **No revision check on the whole workspace.** The reading desk's check would make the person and the agent block each other.
11. **Decline, retract and delete go with commit.** Deciding is the person's. Without retract, no MCP tool can undo a wrong commit, and the fix would fall to an operator on the backend host.
12. **One agent account per user, not one per agent entry.** ArangoDB needs to tell the person from the agents. History names the entry.
13. **History keeps the reading desk's hash chain.** The code exists and the cost is small.
14. **The default database note is closed** (part 11).
15. **An agent entry is refused every write outside the workspace collections, whatever the command's tier** (part 3). That takes `task_create` and `task_update` away from an agent entry. The agent account could not write the task board in any case.
16. **`agent_account` is a field on the user's entry,** and the account is named after the user's account with `_agent` added (part 9).
17. **From build step 3, an agent entry whose user has no agent account stops startup.** No mode falls back to the user's own account.
18. **The agent account goes when a user's last agent entry is removed.**
19. **g8 builds no highlight.** g10 builds that kind with its own fields and its own check. Then no highlight is ever stored in a shape that g10 has to change.
20. **A pointer's row must exist when it is added,** and a pointer may not name a `_` or `hades_` collection (part 4).
21. **A workspace holds at most 5,000 live entries.** g11 speaks of several thousand items, and g12 asks for a limit. The number was not measured.
22. **`delete` is built in the first step.** It gives the commit tier a real command from the start, so an agent's refused decision is tested with a write that would have erased something. The `proposals` read and `revise` are built with proposals, in the second step.
23. **A call that changes nothing appends no event.** A repeat of a collect leaves no trace in history.
24. **A seen flag stays on pins only.** g10 asked g8 to decide.
25. **`is` and `is_not` are lists of statements from the first committed note on,** so that g10's `field` draft changes no stored note. The three conditions on that draft are in part 6.

## Checks

- **Unit tests,** no server: the clients file rules for `agent_of` and for `agent_account`. The tier each kind of caller holds. A request that carries its own caller field is refused. Each of the seventeen operations lands on the command and tier in part 5.
- **The tier check as a wall,** no server. These hold before the agent account exists:
  - One table in a test names every command HADES has, with its tier and whether it writes. The test reads the full list of commands from the code. A new command with no row fails it.
  - A command that writes outside the workspace collections is never agent tier, except the ones the table lists by name. An agent entry is refused those as well.
  - Through the real request path, an agent's credential is refused every command that writes outside the workspace collections, and every commit tier command. No request reaches the database.
  - A session that restricts itself below its transport's level loses the workspace and commit tiers, as it loses provisioning today.
- **Isolated ArangoDB tests,** on the logins-on test server s34 added:
  - The person and the agent of user A each add an entry to one workspace. History names each credential and its role.
  - User B and B's agent list no workspace of A's.
  - One `add` of 100 entries with one bad pointer adds none. A repeat of an `add` returns the first entries and adds none.
  - A's agent deletes a discarded workspace. It is refused and nothing is erased.
  - A's agent proposes a note and a link. Its commit is refused and nothing is written.
  - A's commit writes both. `graph_neighbors` returns them. Each row names who proposed and who committed.
  - The same commit sent twice returns the same ids and writes no second row.
  - A commit made to fail after its graph write leaves no graph row and a pending proposal.
  - A commit of revision 1 after the proposal moved to revision 2 is refused.
  - Retract removes the rows the commit wrote and no other.
  - With the HADES tier check bypassed, ArangoDB refuses the agent account's write to `notes_nodes` and accepts its write to `hades_ws_entries`.
  - An agent entry whose user has no agent account stops startup.
- **Catalog tests:** the directive phrase test passes over the new tool text (`mcp_protocol_tests.rs:385`). The coverage table lists the four collections with a route.
- **On VM 180,** with check users dropped after: the isolated checks again over real MCP, with two tokens per user and both proxies in the path.
- **The real user,** last: Claude Code on the laptop holds the `reader` credential. It adds a pin and proposes a link in a workspace. Its commit is refused. A check script that holds the `laptop` credential commits it. `graph_neighbors` shows the link.

## Build steps

The owner approved this design on the hub on 2026-12-24 at 2:39 PM. The hub holds the four steps as s39 to s42, and each step below carries its id.

1. **s39. Person and agent credentials, and the workspace store.** `agent_of`, the caller stamped on each command, the two tiers, the four collections, three read operations (list, state and history), the seven write operations that are not proposals, and delete. `hades user agent add` and `agent remove`, for the clients file entry and the token only. An agent's calls log in as its user's account in this step.
   Touches: `crates/hades-cli/src/commands/mcp_clients.rs`, `mcp_server.rs`, the `hades user` module from s35, `crates/hades-core/src/service.rs`, `dispatch.rs`, a new module under `crates/hades-core/src/`, `scripts/test_isolated_database.py`, the documents in part 12.
   Check: on the logins-on test server, the person and the agent of one user each add an entry to one workspace, and history names each credential, its role and its user. A second user sees none of it. A request that names its own caller is refused. The agent's delete is refused and erases nothing. The command table test of "Checks" passes.
2. **s40. Propose, revise, commit, decline and retract.** The proposal store, the `proposals` read, the commit transaction through the `kg_add_node` and `kg_add_edge` code, the stamp, and a check script for the person's side.
   Touches: the new module, `crates/hades-core/src/dispatch.rs`, `service.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, a new `scripts/check_workspace_ops.py` modeled on `scripts/check_mcp_workflow.py`.
   Check: the agent proposes a note and a link, and its commit is refused and writes nothing. The person's commit writes both, a repeat returns the same ids, and a commit broken part way leaves no row and a pending proposal.
3. **s41. The agent's own ArangoDB account.** `agent_account` on the user's entry and its loader rules, the password file, the collection grants, the pool an agent's calls run on, and what `hades user` gains in part 9.
   Touches: the `hades user` module, `crates/hades-cli/src/commands/mcp_accounts.rs` from s34, `mcp_clients.rs`, `mcp_server.rs`, `crates/hades-core/src/test_support.rs`, `deploy/systemd/README.md`, `docs/mcp-deployment.md`, the logins-on tests.
   Check: with the HADES tier check bypassed, ArangoDB refuses the agent account's write to a graph collection and accepts its write to a workspace collection. An agent entry whose user has no agent account stops startup. `hades user list` shows the account and its grants.
4. **s42. Deploy g8 on VM 180 with the laptop's two credentials.** The laptop gets its agent credential, and Claude Code's MCP entry moves to it.
   Touches: the deployment only, and its runbook.
   Check: the last two items of "Checks".

## Assumes from other goals

- **g7 (s34 to s36):** each user has an account, a database and a client entry. `hades user` exists. VM 180 runs with accounts required. s35 builds one ArangoDB account for each user. g8 adds to `hades user` in build steps 1 and 3. Two s35 rules widen in build step 1: `rotate` with a token file accepts an agent entry, and `remove` of a user removes its agent entries too. The owner ruled s35's one choice, the default schema (`s35-default-schema`), as `built-in` on 2026-12-24. Build step 1 does not depend on it.
- **g9:** the front end and Claude Code present different credentials. The front end's maps to the person's entry and Claude Code's to an agent entry, whatever form the credential takes. The hook tells the agent which workspace is open and what the person is pointing at. g8 stores neither. The person's reading desk commands are admin tier today (`dispatch.rs:1127`), and they would need the commit tier to move to MCP. g9 removes the Codex chat: the `reading/chat/` folder, the `reading_exchange_context` tool and the two commands behind it. g8 uses none of them and is the same with or without them. g9 adds a certificate to both kinds of entry, and has `agent add` write a folder of files for the agent's machine. The owner ruled g9's four choices on 2026-12-24. `g9-cert-issuer` is `pinned-self-signed` and `g9-cert-and-token` is `both`, so the folder holds a certificate that signs itself and its key beside the token. `g9-tunnel-retire` is `read-first`: the reading desk goes with the tunnel viewer until g10, so g9 puts no reading desk command on the commit tier. `g9-paired-sessions` is `picked-in-front-end` and changes nothing here.
- **g10:** the highlight kind of entry, with its fields and its check against the stored text. Palettes, which are data in `hades_schema`, with one for each workspace. Whether a highlight alone carries a proposal. The `field` draft kind. The one workspace panel. What becomes of the reading desk.
- **g11:** "add to workspace" is the add operation with items, up to 100 in one call.
- **g12:** saving a workspace is a new draft kind with its own commit. What gets embedded. A file dropped into a workspace. The placement pass as a third kind of caller.
- **g13:** who starts an ingest. In this design an agent's credential cannot. Whether folder and file nodes become ends of a link.
- **g14 (s33):** a backup takes the `hades_ws_` collections with the database, and the plain export names them.

## Not verified

- I ran no build, no test, no database and no service. Every claim about the code comes from reading it at main `60b5c6a`. The two s34 lines in part 9 were read on branch `feat/s34-mcp-accounts` at `5ba05c2`.
- s34 merged into main on 2026-12-24 as `91e312b` (pull request 288). The two lines part 9 cites are the same there. Nothing else of the merged code was read again.
- s35 is being built on another branch. I read its plan and none of its code. The `hades user` commands this design extends do not exist yet.
- That ArangoDB accepts a grant on one collection for an account that holds `ro` on the database, through the call s35's root backend would gain.
- Whether 5,000 live entries fit one save transaction (g12). The number was not measured.
- The g10 design takes up the three conditions on its `field` draft, and the one on its eleventh need, as of `e9f3b6e`. No code holds them yet.
- Whether the `notes` graph of build step 2 depends on the default schema that s35 builds in (ruled `built-in`).
- The grant rules in part 9 come from the ArangoDB 3.12 manual. Nothing was run to confirm that a stream transaction honors a collection grant, or that a collection grant can be set before the collection exists.
- That the deployed proxies pass a write from an account with `ro` on the database. g7 found that they pass the login header through. It was not tested here.
- Whether the reading desk's hash chain code can be shared as it is.
- Whether `kg_create`'s fixed end collections are enough once g13 adds folder and file nodes.
- The g9 and g13 designs were written at the same time as this one and are approved, g9 at `1cba4ca` and g13 at `3769890`. I read g9 as a draft, and of g13 only the lines that name g8. The g10, g11 and g12 designs are drafts. Of g10 (at `5094ac5`), g11 (at `95741ff`) and g12 (at `7576693`) I read the "Needs from g8" sections and the parts they point at. Each was revised after that, g10 at `e9f3b6e`, g11 at `bf1d15f` and g12 at `7496a49`, and can change again. The last two rows of the needs table come from those later commits.

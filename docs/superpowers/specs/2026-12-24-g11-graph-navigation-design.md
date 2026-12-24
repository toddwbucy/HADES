# Design: graph navigation, with a wide view, a dive and collecting (g11)

The backend keeps a small summary of each user's database. For every folder it holds counts of what lies below, and counts of the links between folders. Two new read tools serve the graph in bounded pieces. `graph_overview` returns one group and what it holds. `graph_around` returns what is linked to one node. The viewer opens on the whole home folder, dives one group at a time, and comes back up the same way. What the person picks on the way goes into a workspace through g8's `workspace_add`. An agent calls the same two tools.

In this document "the person" is the user who owns the database. "The agent" is a program that works for that person, such as Claude Code. "The map" is the home folder map of the g13 design. A "group" is a node that holds other nodes: a folder, a file that was read, or a collection. A "link" is an edge that is not containment.

## 1. What this is for, and why now

The 2026-12-18 sketch starts every session here: "Every session starts from the wide view of the graph. Clicking a node drops the user straight into that node's neighborhood. There the user selects items and adds them to the workspace, closes that part of the graph, zooms back out wide, dives into a different region, and adds more." It also keeps two surfaces apart: "The whole graph is where you look. The workspace is where you think."

The viewer today loads one named graph whole, and refuses one of more than 50,000 documents (`assemble.rs:323-336`). Three things end that way of working.

- g13 puts a node for every folder and file of the home folder into the user's database: about 41,600 files with the default skips, and close to a million without them.
- g9 moves the viewer to the user's machine. All graph data then crosses the network, in MCP replies of at most 2 MiB. g9 removes the whole-graph load and names g11 as the owner of that gap (g9 design, 5.2).
- A user's database will hold four named graphs: the map, the code graph, the authored notes and the saved workspaces. The viewer shows one at a time, and no backend call follows a node from one into another.

Decided, and not reopened here:

- The home folder is the backbone of a user's database. "map everything, ingest by choice" (owner, 2026-12-22).
- The first use of the map is asking what is where (pick on `g13-first-use`, 2026-12-24). So the folder tree has to be useful before anything is read.
- Each user has a second ArangoDB account that only agents use. It reads the graph and writes the workspace collections, and ArangoDB refuses its writes to the graph. The HADES tier check is the first wall and that account is the second (pick on `g8-agent-wall`, 2026-12-24).
- The agent proposes and the person commits (2026-12-18). Pins do not move the person's view (`docs/frontend-workspace.md:113`).
- HADES is the library and MCP is its catalog (2026-12-19).
- A browser front end on WebGL. No native app.

## 2. Goals, non-goals, anti-goals

### Goals

- The first screen shows the whole database in one picture of a few hundred nodes at most, whatever the size of the database.
- No reply grows with the size of the database. A count the caller sets bounds each one.
- Every cut result states its order and its total, and gives a way to ask for the rest.
- The person can go down from the whole home folder to one symbol, and back up, and always see where they are.
- The folder tree and the knowledge graph are one picture.
- One gesture puts what is selected into a workspace.
- An agent gets the same overview and the same neighborhood from the catalog, and can tell what the person is looking at.
- The two tools are useful before any new screen exists.

### Non-goals

- The document view, and collecting a passage from inside a document (g10).
- The workspace panel. The g10 design owns it (g10 design, 5.9). What g11 adds to it is in 5.6.
- Saving a workspace as a node (g12).
- Vector-index search (s32). Navigation does not need it. It follows stored rows and edges. A search hit is one way into the map, through `db_query` as today.
- A nested map that shows several levels at once. It can replace the one-level view later with no change to the backend.
- Starting a read (upload and ingest) from the screen.
- Proposing a link by drawing it between two nodes.
- A view of what changed since a date. g13's `home_list` answers that as a list.
- Groups made by clustering, and positions taken from a trained embedding.
- A path between two nodes.
- Changing `graph_neighbors`, `graph_traverse` or the training loader.
- Touching `Conveyance_KG`.

### Anti-goals

- A call that makes the person wait while the backend counts a million rows.
- A count shown as current when it is stale.
- A view that moves because an agent did something.
- A group the person cannot name, such as a cluster with a number.
- A tool that only the viewer can use.
- Tool text that tells the agent what to do.

## 3. What exists today

Viewer files are in `crates/hades-frontend/src/` and `crates/hades-frontend/web/`. `mcp_*.rs`, `db_read.rs`, `graph_embed.rs` and `codebase_ingest.rs` are in `crates/hades-cli/src/commands/`. The rest are in `crates/hades-core/src/` unless a path is given.

**The viewer.**

- It loads one named graph whole: one `hades db export` per vertex collection, then the edges (`assemble.rs:314-382`). The person picks one named graph at a time (`index.html:89`, `viewer.js:131-144`).
- The budget is 32 collections, 50,000 documents and 8 MiB. A graph over it is an error, not a partial picture (`assemble.rs:323-336`, `docs/viewer-limits.md:16`).
- A cap per collection takes the first rows the server yields, with no order (`db_read.rs:253`), and keeps only the edges among them (`assemble.rs:280-296`).
- Nodes start on a circle. ForceAtlas2 runs in a worker for six seconds and stops (`viewer.js:228-240`, `:378-387`). sigma.js 3.0.3 draws every loaded node (`web/vendor/PROVENANCE.md`).
- A click selects a node and dims the rest (`viewer.js:340-350`, `:779`). A double-click adds up to 100 neighbors (`viewer.js:398-432`). A right-click offers a briefing, a link, the source, expand and focus (`index.html:165`). The address bar holds a link to the view (`viewer.js:56-100`).
- The picture only grows. Nothing closes again, and there is no way back up.
- The tray holds six references in the tab's memory (`workspace.js:105`).

**Graph reads on the backend.**

- `graph_neighbors` and `graph_traverse` are agent tier (`dispatch.rs:1147-1149`). Each is one traversal of one named graph with a `LIMIT` and no `SORT` (`dispatch.rs:3475-3478`). `graph_neighbors` is the same call at depth 1 (`dispatch.rs:3570`).
- The ArangoDB 3.12 manual (AQL, Traversals) says the order in which one vertex's edges are followed is undefined. So a cut result has no stated order. The reply gives no total and no way to ask for the rest.
- When a database has more than one named graph, the caller must name one (`dispatch.rs:3394-3433`).
- `db_lookup` reads rows by an indexed field: at most 1,000, with no order and no offset (`dispatch.rs:2229-2231`). `db_list` takes only a profile (`dispatch.rs:2319`).
- `db_collections` and `graph_list` return collection counts and edge definitions (`dispatch.rs:2146`, `:3581`).
- `db.graph.shortest_path` and the two `graph_embed` commands are agent tier and have no MCP tool (`dispatch.rs:1148`, `:1153-1154`, `docs/model-operation-vocabulary.md:59`).
- An MCP call has 60 seconds and its reply is at most 2 MiB (`mcp_server.rs:65`, `:78`).

**What the navigation can use as it is:** `graph_list`, `db_collections`, `db_get` for one node's fields, `db_query` for a way in by search, and `orient` for the database name. `graph_neighbors`, `graph_traverse` and `db_lookup` cannot page, state no order, and do not cross named graphs. So they are not enough.

**What links what.**

- Code: files, symbols and four edge collections, in the named graph `codebase_graph` (`config/schemas/codebase.yaml:75-100`).
- Documents: no edge collection touches `documents`, `chunks` or `figures`. A passage names its document in `parent_key`. A figure names its document and its passage in `parent_key` and `chunk_key` (`db/collections.rs:61-70`, `figures.rs:165`, `:291`).
- Authored notes: `NAME_nodes` and `NAME_edges`. An edge may end at `documents` or `codebase_files` (`dispatch.rs:3868`).
- The map (g13): `home_folders`, `home_files`, containing edges and reading edges, in the named graph `home_map`.
- Saved workspaces (g12): `saved_workspaces` and `saved_holds_edges`, in the named graph `workspace_graph`.

**The training loader.** `graph::load` scans only the edge collections that `relation_order` names, and finds nodes only through those edges (`graph/loader.rs:72-74`, `:98-112`). CLAUDE.md, critical rule 4, says what follows: with an empty `relation_order` it returns no nodes at all. In a user's database `relation_order` holds the four code relations (g13 design, section 2). So the loader never sees a folder, a mapped file, a document or an authored node. It also fetches a vector of 2,048 numbers for every node (`graph/loader.rs:186-209`, `config/schemas/codebase.yaml:34`). This design does not call it.

**`hades-prefetch`.** It writes the loader's output to a safetensors file, splits the edges, and draws negative samples for training (`crates/hades-prefetch/src/lib.rs:1-19`, `tensor.rs:270`). `MappedGraph` maps that file into memory and reads whole tensors (`tensor.rs:709-737`). It has no lookup of a node's neighbors, and its graph holds the trained relations only. It is the wrong tool for an overview.

**Graph embeddings.** `graph-embed train` writes a `structural_embedding` of 128 numbers by default onto each node the loader saw (`graph_embed.rs:16`, `graph/export.rs:1-6`). `graph_embed.neighbors` compares one vector with every row of every document collection, inside AQL (`dispatch.rs:3085-3113`). A user who never trained has no such vector. A user who did has one on code nodes only.

## 4. Approaches

### How the groups are chosen

- **By folder.** Every node gets one place in the home folder tree. The names are the person's own. The owner made that tree the backbone. **Picked.**
- **By collection.** One group for each kind of row. It needs no map. It is the fallback for a database with no map, and for rows that no folder holds.
- **By cluster.** Groups from a community search, or from a trained embedding. A cluster has no name, it moves when it is computed again, and a user who never trained has none. Not used.

### How the overview is computed

| | A. Count when asked | B. A stored summary, made again when writes settle | C. An index in the daemon's memory |
| --- | --- | --- | --- |
| The top of the wide view, default map | Scans about 41,600 file rows | Reads about 30 rows by key | Reads memory |
| The same at a million files | Scans a million rows, on every call | The same 30 rows | Reads memory |
| Links between groups | Follows every link edge under the group to its folder, on every call | Stored as counts | In memory |
| Work at write time | None | One pass over the map and the links | The same pass, and again after every daemon restart |
| How old a count can be | Never old | The quiet time plus the pass | The same |
| What it stores | Nothing | Two small collections in the user's database | Nothing. Memory for each user, in the one daemon |
| How it fails | The first screen gets slower as the map grows | A stale count, which the reply marks | Memory that grows with users, and a wait after a restart |

**I recommend B.** A never keeps the person waiting on a small map and always does on a large one. The g9 design makes the viewer read its open views again after each agent tool call, so the scan would repeat all day. C answers as fast as B, but it keeps each user's tree in the one daemon's memory and loses it at every restart.

Inside B there are two ways to keep the summary right. One changes the counts inside every handler that writes. The other makes the whole summary again after writes go quiet. I pick the second. With the first, one handler that forgets an ancestor leaves a wrong count for good.

## 5. The design

### 5.1 A place for every node

Every row the navigation shows has one place: a chain of groups from the top of the database down to it.

| Row | Its place | Read from |
| --- | --- | --- |
| A folder | The folder that holds it | `parent` (g13) |
| A mapped file | Its folder | `parent` (g13) |
| A document or a code file | The mapped file it was read from | the reading edge (g13) |
| A passage or a figure | Its document | `parent_key` |
| A symbol or a code passage | Its code file | `file_key` |
| Anything else | Its collection | the row's own id |

- "Anything else" is an authored node, a saved workspace, or a document or code file that no mapped file was read into. Each such collection is one group at the top, beside the top folders.
- Containment is place. It is never a link. That covers five relations: a folder holds a file, a file was read into a document or a code file, a file defines a symbol, a document holds a passage, a document holds a figure.
- Every other edge collection of the database's named graphs is a link. Today those are imports, calls, implements and the authored edges. In HADES the name of an edge collection is the relation (`contract.rs:72-74`).
- A saved workspace's hold on a member (g12) is a link. One thing can sit in many workspaces, and a place has to be one.
- A link may end at a folder itself. It counts as an end inside that folder.
- A database with no map has no tree. Its groups are its collections.
- The HADES bookkeeping collections (`hades_schema`, `hades_ws_`, `hades_nav_`, `hades_ingest_jobs`, `hades_reading_`) are never groups.
- The vector collections (`embeddings`, `codebase_embeddings` and g12's `saved_workspace_embeddings`) and `home_choices` are never groups. A vector belongs to the row it was made from. A choice shows as a mark on its folder or file.

### 5.2 The summary

Two collections in the user's own database. `config/schemas/home.yaml` declares them, from step s55 on (g13 design, "What later goals ask of the map"). For a database that exists, the schema file is applied again, which does no harm to rows.

| Collection | One row per | Holds |
| --- | --- | --- |
| `hades_nav_groups` | folder, and one for the top | counts of everything below it |
| `hades_nav_links` | pair of siblings with links between them, per relation | the group that holds both, the two children, the relation, the count |

The counts on a folder's row:

| Count | Meaning |
| --- | --- |
| `folders`, `files`, `bytes` | Everything below it in the map |
| `state` | Files below by g13 state: `mapped`, `current`, `drifted`, `gone` |
| `route` | Files below by route: `code`, `document`, `unrouted` |
| `closed` | Closed folders below |
| `chosen` | Files below that a choice covers |
| `documents`, `code_files`, `passages`, `symbols`, `figures` | What was read from the files below |
| `links_out` | Links with one end below it and one end outside it |

**Where a link is counted.** At the lowest group that holds both of its ends, between the two children of that group that hold them. So each link is counted in one row. A link between two symbols of one file is not stored. It is read live when that file is opened.

**The pass.** It reads each folder and file row, the reading edges, the choices, the number of passages, symbols and figures of each reading, and both ends of every link edge. It builds the tree in memory, adds the counts from the leaves up, and places each link. It writes the rows under a new revision number. Then it changes the one head row that names the current revision. It keeps the rows of the revision before and deletes anything older. So a reader never sees half a summary, and a reader that began on the old revision still finds its rows.

**When it runs.**

- 30 seconds after the last write that changes the map, a reading, a choice or a link.
- At the end of every ingest job.
- When a read by the person's entry finds the summary missing, or older than the data it was made from. That read does not wait for it.

A read by an agent's entry never starts the pass. The agent account cannot write these two collections. It gets the stored summary and the stale mark.

A handler that writes marks the summary as old with one field on the head row. The call sits in five places: the one map write function of s47, `home_choose` and `home_forget`, the end of an ingest job, the direct authored writes `kg_add_node` and `kg_add_edge`, and g8's decide code after a commit or a retract of any kind. So g10's `field` commit and g12's save mark the summary with no call of their own. The mark is in the database, so a write from the CLI on the backend host is seen as well. The summary also records the map's revision and the row count of each collection it read. A read compares those, in case a write left no mark.

**A read never computes.** It answers from the stored summary and says `stale: true` while a newer one is on the way. With no summary yet, the top of the database still answers: it lists the top folders without counts, and says the summary is missing.

The pass runs as the person's ArangoDB account, which owns the database. The endpoint holds that account already (g7 design, "Which login a call uses"). The pass does not run inside a request, and its memory is released when it ends. The plan says whether it runs as a child process, as ingest jobs do.

**What it costs.** These are estimates. Nothing was measured.

| | Default map: 41,600 files, about ten projects read | Skips off: a million files |
| --- | --- | --- |
| Rows the pass reads | about 300,000 | about 1.3 million |
| Rows it writes | under 10,000 | about 150,000 |
| Time of the pass | about a second | under a minute |
| Memory of the pass | tens of MB | 100 to 200 MB |
| One `graph_overview` call | one indexed read of the children, one summary row for each, one indexed read of the links | the same |

The edge figure is one known code graph of 13,000 edges (`config/schemas/codebase.yaml:14`) times ten. The folder count at a million files is a guess. The check of step s55 measures all of it.

The s33 export takes these two collections with the rest. After a restore the pass makes them again.

### 5.3 `graph_overview`

A new daemon command, `db.graph.overview`, and an MCP tool of its own. Agent tier: it is a bounded read and the caller writes no AQL. An agent's entry may call it.

| Parameter | Meaning |
| --- | --- |
| `db` | As on every tool |
| `group` | A folder (`home_folders/KEY`), a file that was read (`home_files/KEY`), or a collection name. Left out: the top of the database |
| `limit` | Children in one reply. Default 100, most 500 |
| `after` | The cursor from the last reply's `more` |
| `link_limit` | Links in one reply. Default 50, most 200 |
| `state` | Keep only files in these states, and folders that hold such a file |

The reply, in short. The keys in the samples of 5.3, 5.4 and 5.7 are cut short. A map key is 32 hex characters, or `root` (g13 design, section 2).

```json
{
  "database": "laptop_kb",
  "grouping": "map",
  "summary": {"revision": 43, "computed_at": "2026-12-24T18:03:11Z", "stale": false},
  "group": {"id": "home_folders/91bc", "kind": "folder", "name": "HADES",
            "place": ["top", "home_folders/77aa"],
            "counts": {"files": 757, "bytes": 48211004, "state": {"mapped": 201, "current": 548, "drifted": 8, "gone": 0}}},
  "groups": {"top": {"name": "laptop_kb"}, "home_folders/77aa": {"name": "Projects"},
             "home_folders/55": {"name": "atlas"}},
  "children": [
    {"id": "home_folders/a1", "kind": "folder", "name": "crates", "choice": "include", "counts": {"files": 412, "symbols": 9120}},
    {"id": "home_files/b3", "kind": "file", "name": "README.md", "state": "current", "route": "document",
     "reading": "documents/b3", "size": 18233, "counts": {"passages": 14, "figures": 1, "links": 6}},
    {"id": "home_files/b4", "kind": "file", "name": "LICENSE", "state": "mapped", "route": "unrouted", "size": 11357}
  ],
  "children_total": 37,
  "order": "folders, then files, each by name",
  "more": null,
  "links": [{"from": "home_folders/a1", "to": "home_folders/a2", "relation": "codebase_imports_edges", "count": 57}],
  "links_total": 9,
  "beside": [{"group": "home_folders/55", "relation": "codebase_imports_edges", "count": 12}],
  "links_out": 340
}
```

- **Counts on a child.** A folder's come from the summary. A file's own counts (symbols, passages, figures, links) are read live for the page. A closed folder carries its reason and no counts.
- **Links read live.** For a code file or a collection, the links among the rows of the page are read live. Nothing is stored for them.
- **Links to groups farther away** than `beside` shows are counted higher up, at the lowest group that holds both ends.
- **A database with no map** answers with `grouping: "collection"`. Each collection is a child with its live count. Each relation is one link with its edge count. It needs no summary.
- **The cursor** is a position in the stated order. It does not depend on the summary. A row added or removed between two calls shows in the later page or not at all.

The tool text, in catalog voice:

> One group of a database and what it holds. With no `group`: the top of the database, which is the top folders and files of the home map and one group for each collection outside the map. A folder holds its folders, then its files, each by name. A file that was read holds its symbols by line, or its passages in order and then its figures. A collection holds its rows by key. Each folder carries counts of everything below it: files by state and by route, bytes, documents, code files, passages, symbols and figures. `links` counts the edges that join two children, by relation, largest first. `beside` counts the edges between this group and each group next to it under the same parent. `links_out` counts every edge that leaves the group. The counts and links come from a stored summary, so a call reads one page of rows whatever the size of the database. The server makes it again after the map, a reading or a link changes, and `summary.stale` is true until then. A database with no home map is grouped by collection, with live counts. `state` keeps only files in the named states, and folders that hold such a file. At most `limit` children per call (default 100, most 500). `children_total` is the full count and `more` is the cursor for the next page. At most `link_limit` links (default 50, most 200), and `links_total` is the full count. `place` lists the groups above this one, top first, and `groups` names them. Refused: a `group` that is not a folder, a file that was read or a collection of this database, a `limit` of 0 or over 500, and a cursor that was not given for this group.

### 5.4 `graph_around`

A new daemon command, `db.graph.around`, and an MCP tool of its own. Agent tier. An agent's entry may call it.

| Parameter | Meaning |
| --- | --- |
| `db` | As on every tool |
| `node` | A row id, as `collection/key` |
| `depth` | 0 to 3. Default 1 |
| `limit` | Nodes in one reply. Default 50, most 500 |
| `relations` | Follow only these edge collections. Left out: all links |
| `direction` | `any` (default), `inbound` or `outbound` |
| `after` | The cursor from the last reply's `more` |
| `fields` | As on `graph_neighbors`: bulk fields come only when named |

The reply, in short:

```json
{
  "node": {"id": "codebase_symbols/abc123", "label": "dispatch", "fields": {"kind": "function", "start_line": 1248},
           "place": ["top", "home_folders/77aa", "home_folders/91bc", "home_folders/a1", "home_folders/c2",
                     "home_folders/c5", "home_files/c9"]},
  "relations": [
    {"relation": "codebase_calls_edges", "direction": "inbound", "total": 312, "returned": 25},
    {"relation": "codebase_calls_edges", "direction": "outbound", "total": 41, "returned": 25}
  ],
  "nodes": [{"id": "codebase_symbols/77f0", "label": "handle_request", "depth": 1, "links": 18,
             "place": ["top", "home_folders/77aa", "home_folders/91bc", "home_folders/a1", "home_folders/c2",
                       "home_folders/c5", "home_files/d2"]}],
  "edges": [{"id": "codebase_calls_edges/5512", "from": "codebase_symbols/77f0", "to": "codebase_symbols/abc123",
             "relation": "codebase_calls_edges"}],
  "groups": {"top": {"name": "laptop_kb"}, "home_folders/77aa": {"name": "Projects"},
             "home_folders/91bc": {"name": "HADES"}, "home_folders/a1": {"name": "crates"},
             "home_folders/c2": {"name": "hades-core"}, "home_folders/c5": {"name": "src"},
             "home_files/c9": {"name": "dispatch.rs", "reading": "codebase_files/c9"},
             "home_files/d2": {"name": "service.rs", "reading": "codebase_files/d2"}},
  "order": "depth, then relation, then edge key",
  "more": "eyJyIjo0Mywi...",
  "unexpanded": []
}
```

- **It crosses named graphs.** A document then shows the notes that cite it, and a code file shows its imports.
- **The cut.** `limit` is shared evenly among the relations at the node, and what one relation leaves goes to the others. So one relation with 3,000 edges does not hide the rest.
- **Asking for more.** At depth 1, `more` is the cursor for the next page. Naming one relation in `relations` pages through that relation alone. A call on a node listed in `unexpanded` continues from there.
- **The link count on a returned node** is what the viewer shows as "+12" on a node whose links are not on screen.
- **`depth` 0** is how the viewer finds where a search hit, a pin or a workspace item sits.
- **A refused relation** comes back with the names of the relations the database holds.

The tool text:

> What is linked to one node. Returns the node, its `place` (the ids of the groups from the top of the database down to it), and the nodes up to `depth` steps away with the edges that reach them. `groups` names each group id once. Edges of every named graph in the database are followed. Containment is reported in `place` and is not followed: a folder holds a file, a file was read into a document or a code file, a file defines a symbol, a document holds a passage or a figure. `relations` names each relation at the node with its direction, its total and the number returned. Nearer nodes come first. At one distance the order is relation name, then edge key, and `limit` is shared evenly among the relations present. At most `limit` nodes per call (default 50, most 500). `more` is the cursor for the next page at depth 1. A deeper call that is cut lists the nodes it did not expand in `unexpanded`. Each returned node carries its own place and a count of its links, counted up to 100. `depth` 0 returns the node, its place and its relation totals. Bulk fields (full_text, embedding, text, body) are left out unless named in `fields`. The cost of a call follows `limit` and the number of relations at the node, not the size of the database. Refused: a node that does not exist, a `depth` over 3, a `limit` of 0 or over 500, and a relation that is not an edge collection of this database.

Each text above is the whole of what the catalog says about its tool. The plan splits it between the tool's description and its parameter descriptions, as the other tools do. The longest tool description today is about 500 characters. Both texts must pass the directive test (`mcp_protocol_tests.rs:349`, `:385`). The coverage table in `docs/model-operation-vocabulary.md` gains a route for the two summary collections, and names both tools on the map's rows.

For a client with an account, both tools run in its own database and no other (s34).

### 5.5 The wide view and the dive

The graph page opens on the top of the database and shows one level at a time. There is no graph picker and no load limit.

**State 1: the wide view.**

```
Home                                    41,612 files   3,480 read   12 drifted
+--------------------------------------------------------------------------+
|                                                                          |
|   (Documents  2,114)-----12-----[notes  86]                              |
|          |                                                               |
|          40                                                              |
|          |                                                               |
|   (Projects  31,870)=====210=====(git  4,022)       (Pictures  1,930)    |
|                                                                          |
|   (Downloads  611)      (Music  902)      ...                            |
+--------------------------------------------------------------------------+
list:  Documents | Downloads | git | Music | Pictures | Projects | notes
```

- One disc for each top folder. Its size follows the files below it. A ring on it shows how much is read, drifted and only mapped. A closed folder is hollow.
- One square for each collection outside the map, such as the authored notes.
- A line between two groups is their links. Its width follows the count.
- The header gives the totals and the time of the summary. It says so when the summary is stale.
- A list at the left holds the same groups by name with their counts. It works by keyboard. The picture and the list are two views of one reply.
- A switch hides everything that holds nothing read.
- Fetched: one `graph_overview` call.

**State 2: inside a folder.** A double-click on a group, or Enter on its row in the list, dives.

```
Home / Projects / HADES                                              [Up]
+--------------------------------------------------------------------------+
| rim:  atlas   garden   ledger   ...                     elsewhere: 340   |
|                                                                          |
|   (crates  412)=====57=====(services  96)       (docs  188)              |
|         \                                                                |
|          14                               o README.md    o Cargo.toml    |
|           \                               . LICENSE   (mapped, not read) |
|        (scripts  61)                                                     |
+--------------------------------------------------------------------------+
```

- The group opens in place. Its members take the stage: folders as discs, files as small nodes. A file that was read is filled. A file that is only mapped is a dot.
- The group's siblings move to the rim, small, with their names. A click on one moves sideways into it. The rim holds at most 24: those with links to the open group first, from `beside`, then by name.
- The breadcrumb names every level above. "elsewhere" counts the links that leave the open group.
- A folder with more members than one page shows the first page and one node that says how many more. A click on it fetches the next page.
- Fetched: one `graph_overview` call for the group.

**State 3: inside a code file, and around a node.**

```
Home / Projects / HADES / crates / hades-core / src / dispatch.rs    [Up]
+--------------------------------------------------------------------------+
|                o validate_direction                                      |
|               /                                                          |
|   * dispatch +---- o db_graph_traverse ---- o resolve_graph              |
|               \                                                          |
|                o db_graph_neighbors (+12)                                |
|                                                                          |
|   from elsewhere:   < handle_request   in service.rs                     |
|                     < "tier rules"     in notes                          |
+--------------------------------------------------------------------------+
*  collected     (+12)  links not on screen     <  a neighbor from elsewhere
```

- A code file opens into its symbols, with the calls among them.
- A click selects a node. The inspector at the right shows its fields from `db_get`, and its relations with their totals.
- A double-click on a node fetches `graph_around` for it. Neighbors that live in the open group are joined to it. A neighbor from elsewhere is drawn outside the group, with its place as its label.
- A double-click on a neighbor from elsewhere is a jump. The view goes to that node's own place.
- A document does not open into passages here. The inspector shows its counts and a control that opens it in the document view (g10).

**What is fetched and what is kept.**

| Step | Fetched | Kept on screen | Dropped |
| --- | --- | --- | --- |
| Open the page | `graph_overview` of the top | | |
| Dive into a group | `graph_overview` of that group | The breadcrumb. The siblings, on the rim | The siblings' links among themselves |
| Expand a node | `graph_around` of that node | Everything | |
| Come up | Nothing, unless the summary has a new revision | The level above, as it was | The level left, with its expansions |
| Jump to a hit, a pin, an item or a link | `graph_around` at depth 0, then `graph_overview` of its group | A "back" that returns | The level left |

The page never draws more than 600 nodes. When an expansion would pass that, the page says so and adds nothing.

**Coming back up.** The breadcrumb, the Up control, the Escape key and the browser's Back each come up one level. Each dive is one entry in the browser's history.

**How the person keeps their bearings.**

- The breadcrumb always shows the whole chain, by name.
- The rim shows what sits beside the open group.
- Positions repeat. The page places groups from their names and a fixed number of layout passes. The same group lands in the same spot each time, as long as its siblings do not change.
- The address bar holds a link to the level and the selected node (`?at=` and `node=`). The `graph=` part of today's link goes away.
- Any node can show its place, and any place is one click away.
- Nothing moves unless the person moves it. After an agent's tool call the page fetches the overview again only when the summary has a new revision, and it stays at the same level.

**How the tree and the knowledge graph appear together.** The tree is the ground and the links are the roads. A folder is where things are. Its ring says how much of it is in the graph. A document, a code file, a symbol and a note are nodes. The lines are imports, calls, authored links and a saved workspace's holds, counted between groups and drawn one by one between nodes. A mapped file and its reading are one node on screen. Passages and figures are not nodes in this view. Their document counts them, and the document view shows them.

**Choosing on the map.** The right-click menu on a folder or a file has "Choose for reading" and "Remove the choice". Each calls g13's `home_choose` through one fixed route, with the person's credential. `home_choose` is at the provisioning tier, which the person's entry holds. The node then shows as chosen and not yet read. Reading still starts from the mapper's command (g13). An agent's entry is refused `home_choose`.

### 5.6 Collect

- **What can be picked.** Any node on screen: a folder, a file, a symbol, an authored node. Also a line between two nodes, which is an edge row. A line between two groups is a count and cannot be picked.
- **The gesture.** A click selects one. Shift-click adds or removes one. Shift-drag draws a box and selects what is inside. The `c` key, the Collect button, or the menu entry "Collect" puts the selection into the open workspace.
- **The call.** The graph page hands the picked ids to the workspace panel. The panel sends one `workspace_add` (g8's `workspace.write`, workspace tier) with one item for each, at most 100 in one call. It goes with the person's credential, and the person's account writes it.
- **What an item points at.** The row's id. A file that was read is collected as its document or code file, since that is the row that links and highlights attach to. A folder, or a file that is only mapped, is collected as its map row.
- **A folder is one item.** It points at the folder. It does not add the files below it.
- **Marks.** A node on screen that the open workspace holds wears a mark. A pinned node wears another.
- **A saved workspace on the map** (g12) is a node. The inspector has a control that opens the workspace of the same id.

**The workspace panel is one component, and the g10 design owns it.** This is the controller's call, for the owner to check. The panel shows a workspace's documents, items, pins and proposals in one list with filters. g11 designs no second panel, and the reference tray on the graph page gives way to g10's (g10 design, 5.9). g11 adds two things to it, in step s58:

1. A "show on the map" action on any entry that points at a row.
2. The panel is the target of a collect.

What the graph page needs from the panel, and the step that builds each:

| The panel gives | The graph page uses it to | Built in |
| --- | --- | --- |
| The id of the open workspace, or none | Know where a collect goes | g10's s52 |
| A way to open or make a workspace when none is open | Finish a collect that began with none open | g10's s52 |
| `collect(ids)`: it sends the one `workspace_add`, and says which were added and which were already held | Collect, with no second g8 client on the page | s58 here |
| The row ids the open workspace holds as live items and pins, each marked item or pin. A pin is also marked seen or unseen. g8 keeps that flag on pins only | Mark collected and pinned nodes | g10's s52 |
| A signal when that set changes, by the person or by an agent | Redraw the marks | g10's s52 |
| "Show on the map" on an entry, which passes the row's id | Jump to that node's place (5.5) | s58 here |

The panel reads that set with `workspace_state` pages until step s58 adds the narrower read, `workspace_pointers` (see "Tools this design adds"). The marks on the map, the jump and the collect gesture are the graph page's side, and step s58 builds them too. So step s58 is the one step that shows a workspace on the map.

### 5.7 The agent's side

**What an agent's credential may call.** g8's two walls decide it (section 1). An agent's entry reads its user's one database and no other. Its calls run as the user's agent account, which reads the whole database, the two summary collections included, and writes only the workspace collections.

| Call | Agent entry | Person's entry |
| --- | --- | --- |
| `graph_overview`, `graph_around`, `workspace_pointers` | yes | yes |
| `workspace_list`, `workspace_state`, and `workspace_add` of an item or a pin (g8) | yes, recorded as this agent, acting for this user | yes |
| `workspace_commit` (g8) | no | yes |
| `home_choose` (g13) | no | yes |

The three tools of this design only read. An agent collects with `workspace_add`. g8 records it as this agent, acting for this user, and the agent account writes it.

**What it gets back.** The same reply as the viewer, byte for byte. That includes the name of every mapped folder and file that is not closed or private (g13 design, section 8).

**How a paired session knows what the person is looking at.** A paired session is one the person picked in the front end. g9 owns the packet's envelope and its rule: an id always, one own name for each thing, and never a path (g9 design, 5.5). g11 owns the graph lines. Its two lines take the place of g9's `graph` line:

```
graph region: home_folders/91bc "HADES", 4 groups and 3 nodes on screen
graph selection: codebase_symbols/abc123 "dispatch", codebase_symbols/77f0 "handle_request"
```

- The region is the open group: its id, and its own name as a quoted JSON string cut to 200 characters. A folder's own name is allowed. A collection group's id is its name, and the line gives it once. At the top it reads `graph region: top of laptop_kb`.
- The selection lists up to five ids, each with its own name, quoted and cut the same way. When more are selected, the line ends with a count of the rest, such as `and 2 more`.
- No line carries a path. `place`, the chain of groups above a node, is never in the packet.
- Both lines fit g9's limit of 4,000 characters for the whole packet, and hold no path separator outside a quoted string or an id.

**How an agent points the person at something.** It adds a pin on a node with `workspace_add`. The workspace panel lists it, and a pinned node on screen wears a mark. The person goes there with "show on the map". The view does not move by itself.

### 5.8 Answer to g13

The g13 design lists what it expects the screens to need (its section 10).

| g13 expects | In this design |
| --- | --- |
| The children of a folder, with counts below it by state and by route, and total size. g13 leaves the counts and the call to g11 | `graph_overview` returns them from the stored summary (5.2, 5.3) |
| For a file: state, route, size, times and its reading edge | On each file child of `graph_overview`, and in `graph_around` |
| Closed folders and their reasons | A closed folder is a hollow group with its reason, and is counted in `closed` |
| What appeared, changed or went since a date | Not in the wide view. `home_list` answers it as a list |
| The choices, and what each covers | A folder with a choice is marked. `chosen` counts the files a choice covers |

What g11 needs from g13 in return. The approved g13 design takes each one (its part "What later goals ask of the map"):

1. The map's revision can be read by the summary code. It is one number on the root folder's row, built in s47.
2. One call marks the summary as old after a map write. Step s55 here adds it. s47 keeps every map write in one function, so the call has one place.
3. `config/schemas/home.yaml` gains the two `hades_nav_` collections, in step s55 here.
4. The code that says which files a set of choices covers can be called from the summary. s48 builds it. Step s58 here waits on s48 and adds the `chosen` count. Until then the count is absent from a reply.
5. The field names in the g13 design's section 1 stay as written: `parent`, `name`, `state`, `route`, `size`, `closed`. A test in s47 pins them.
6. `home_choose` can be called from a route of the viewer. s48 builds the operation, and step s58 here adds the route.

## 6. Decisions for Todd

Decided. Nothing is open.

| Question | Pick | Date |
| --- | --- | --- |
| Does the wide view show one level at a time, or a nested map of several levels at once? (`g11-wide-view-shape`) | `one-level`. The screen shows one group's members as nodes and lines. A breadcrumb and the siblings on the rim say where it sits. | 2026-12-24 |
| Should the map let you choose a folder or a file for reading, or only show what is chosen? (`g11-choose-on-map`) | `choose`. A menu entry on a folder or a file calls g13's `home_choose`. Reading still starts from the mapper's command. | 2026-12-24 |

## 7. Calls of mine

**The controller's call, for the owner to check:** the workspace panel is one component and the g10 design owns it (5.6, and g10 design 5.9).

Todd has not ruled on the rest. Each can be changed before a plan is written. Calls 20 to 25 were made when this design was brought in line with the approved g8, g9 and g13 designs, and each is for the owner to check.

1. **Groups are folders.** Collections are the fallback. Clusters are not used, since a cluster has no name and moves.
2. **Two new tools. `graph_neighbors` and `graph_traverse` stay as they are.** Changing their replies would break their callers.
3. **A stored summary, made whole again when writes settle** (approach B). Counts kept in step by each handler would go wrong for good on one missed write.
4. **The summary lives in the user's database, in two `hades_nav_` collections.** It is made from the rest, so losing it costs one pass.
5. **A read never waits for the pass.** An old count that says it is old is better than a wait of a minute on the first screen.
6. **Only a write, or a read by the person's entry, starts the pass.** The agent account cannot write the summary.
7. **A quiet time of 30 seconds before the pass.** A map run sends many batches, and one pass at the end is enough.
8. **Containment is place and never a link.** One rule for five relations keeps the tree and the links apart.
9. **A file and its reading are one node on screen.** The tools keep them as two rows.
10. **A document is a leaf in the graph view.** No edge touches a passage, so a dive into passages would show nodes with no lines. `graph_overview` still lists them, for an agent.
11. **A trained embedding places nothing.** It covers code nodes only, and a user who never trained has none. So that user loses nothing.
12. **Positions come from names and a fixed number of layout passes.** The six-second worker run gives a new picture each time.
13. **The limits:** 100 and 500 children, 50 and 200 links, 50 and 500 neighbors, depth 3, 100 items in one collect, 24 on the rim, 600 nodes on screen.
14. **Over the limit is refused, not cut down.** This follows the rule for search limits (`dispatch.rs:55-70`).
15. **A collected folder is one item.** Adding every file below it is a different act and can come later.
16. **A collected file that was read points at its document or code file.** Links and highlights attach to that row.
17. **The graph picker and the load limit leave the graph page.** The Outline and Glossary tabs list what is on screen, and the plan of step s57 says whether they stay.
18. **Each dive is one entry in the browser's history.** Back is then the way up that people already know.
19. **Both commands get a CLI form under `hades db graph`,** as traverse and neighbors have. The checks can then be run by hand.
20. **The agent account's `ro` on the two `hades_nav_` collections is asked for by name.** g8's `*` grant gives it already. g12 names its grants, and now all three drafts do.
21. **The vector collections and `home_choices` are never groups.** Without this each would show at the top as a group of rows that mean nothing alone.
22. **The call that marks the summary as old sits in g8's decide code, after a commit or a retract of any kind.** Then a later goal's commit, such as g12's save, needs no call of its own.
23. **Every laptop check is in step s58, which deploys.** Steps s55 to s57 are checked on test databases and fixtures. The draft had laptop checks in steps that deployed nothing.
24. **The fourth need from g8 is its own tool, `workspace_pointers`.** One tool for each operation is the owner's ruling. The name is mine, and the plan sets its page size.
25. **The `chosen` count, and the mark after a choice, come in step s58.** They need s48, and no earlier step here waits on it.

## 8. Checks

**Unit tests,** no server:

- The place of each kind of row in 5.1.
- The pass on a small tree: counts add up from the leaves, and a link lands at the lowest group that holds both ends.
- Pages join with no repeat and no gap. A cursor for another group is refused.
- The share of `limit` among relations.
- Each refusal in 5.3 and 5.4.
- The packet's graph lines pass the directive test. Neither holds a path separator outside a quoted string or an id, which is g9's test.

**Isolated ArangoDB tests,** each in a database made for the test:

1. A map of three levels with known contents: `graph_overview` at each level returns those counts.
2. A folder of 1,200 files pages in name order in three calls.
3. A folder is moved. The next read says stale. After the pass the counts match a direct count.
4. With no summary yet, the top answers without counts and says the summary is missing.
5. A database with no map is grouped by collection, with live counts.
6. A symbol with 300 callers: `graph_around` returns 50 in the stated order with a total of 300. The cursor returns the rest with no repeat.
7. A document that a note cites and that was read from a mapped file: one call returns the note as a link, and the file and its folders as place.
8. With logins on, on the s34 test server: user B is refused user A's group ids.
9. An agent entry of user A gets the same reply as A's own entry. When it reads a stale summary, no pass starts and the reply says stale. The same read by A's own entry starts one.
10. `workspace_pointers` pages the pointers of a workspace's live items and pins, with no repeat and no gap. An agent's entry and the person's get the same pages. A pin carries its seen mark and an item carries none.

**Catalog tests.** The directive test passes over the three tool texts. The coverage table lists both summary collections with a route.

**Scale,** on the backend host, in a generated database that is dropped afterwards: a million files in 150,000 folders, and 200,000 link edges. The check prints the time and the peak memory of the pass. `graph_overview` at the top answers in under one second and under 100 kB. No reply in the run passes 2 MiB.

**The viewer,** as a browser smoke test on fixtures, like `web/tests/browser-smoke.cjs` today: open, dive three levels, come up three levels. Each group is where it was before. Each dive made one call. The page never held more than 600 nodes.

**On the laptop,** the real user, once step s58 has deployed:

1. Claude Code, with the agent credential, is asked which top folder holds the most files. It answers from one `graph_overview` call.
2. The front end opens on the home folder: about 25 groups, in under two seconds.
3. Three dives reach a file. Back comes up one level each time.
4. After a folder is read: the wide view shows lines between folders. A dive reaches a symbol. A double-click shows its callers, each with its place.
5. Three nodes are selected and collected. Claude Code lists the three items from the workspace.
6. Claude Code adds an item on a node that is on screen. The workspace panel lists it and the node wears its mark, within three seconds. The view did not move.
7. In a paired session the next prompt carries the two graph lines, with ids and own names and no path.
8. "Show on the map" on a workspace item jumps to that node's place.
9. A folder chosen on the map shows as chosen and not yet read.

## 9. Build steps

The owner approved this design on the hub on 2026-12-24 at 5:26 PM. The hub holds the four steps as s55 to s58, and each step below carries its id.

Each "Needs" names the hub step it waits on. s39 to s42 are g8's steps, s43 to s46 are g9's, s47 to s50 are g13's, and s52 is g10's panel step.

1. **s55. The folder overview over MCP: the summary's counts, and `graph_overview`.**
   Touches: a new `crates/hades-core/src/nav/`, `dispatch.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `db_graph.rs`, the one map write function of s47 (the call that marks the summary as old), `config/schemas/home.yaml` (the two `hades_nav_` collections), a generator under `scripts/`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `CHANGELOG.md`.
   Needs: s47, which makes the map. s39, which makes agent entries.
   Check: isolated tests 1 to 5, 8 and 9 pass. The scale check passes for counts.
2. **s56. Links over MCP: `graph_around`, and the link counts in the summary.**
   Touches: `nav/`, `dispatch.rs`, `mcp_server.rs`, `mcp_protocol_tests.rs`, `db_graph.rs`, the end of an ingest job, `kg_add_node` and `kg_add_edge`, g8's decide code (the same marking call in each), `scripts/check_mcp_workflow.py`, the same documents.
   Needs: s55. s40, whose commit and retract take the marking call.
   Check: isolated tests 6 and 7 pass. The scale check passes with the link edges.
3. **s57. The wide view and the dive in `hades-viewer`.**
   Touches: `crates/hades-frontend/src/` (two fixed routes), `web/viewer.js`, `web/index.html`, `web/tests/`, `docs/frontend-workspace.md`, `docs/viewer-limits.md`.
   Needs: s44, for the viewer on MCP. s56, which brings s55.
   Check: the viewer smoke test passes on fixtures.
4. **s58. Collect, choosing, the packet's graph lines, then deploy.** It builds the collect gesture and `collect(ids)`, "show on the map" with the marks and the jump, `workspace_pointers`, the route for `home_choose`, the `chosen` count, the marking call in `home_choose` and `home_forget`, and the two graph lines of the packet. Then the deployment: `home.yaml` is applied again to each user's database, and the one `hades user` command grants the two `hades_nav_` collections.
   Touches: `crates/hades-frontend/src/` (the route for choosing, and the view report), `web/viewer.js`, the two additions to g10's workspace panel, g8's workspace module and `mcp_server.rs` (`workspace_pointers`), `nav/`, the `home_choose` and `home_forget` handlers, the packet code from s45, the grant list from s41, the deployment and its runbook, `docs/frontend-workspace.md`.
   Needs: s57. s52, the g10 step that builds the workspace panel. s48, for `home_choose` and the choices code. s45, for the packet. For the deploy: s42, s46 and s50, so that the laptop holds its agent credential, its front end and a database with a map and readings.
   Check: isolated test 10 passes. Laptop checks 1 to 9 pass.

No step of g10 or g12 waits on a step here.

## Needs from g8, and where each is built

The approved g8 design answers each need by its number here (its part "What later goals ask of the workspace operations").

| Need | g8's answer | Built in |
| --- | --- | --- |
| 1. `workspace_add` takes up to 100 entries in one call, under one request id, and adds all or none. A box around 40 nodes is then one call and cannot half happen | In g8 | s39 |
| 2. An item, and a pin, may point at any row the map shows: a folder, a mapped file, a document, a code file, a symbol, a passage, a figure, an authored node, and an edge row of any relation. Today's tray takes edges (`web/workspace-model.js:53`) | In g8. Any collection except the `_` and `hades_` names, and the row must exist | s39 |
| 3. A stated result for adding a pointer the workspace already holds. Collect is then safe to repeat | In g8. The entry that exists comes back, and nothing is added | s39 |
| 4. A read that returns only the pointers of a workspace's live items and pins, in pages. `workspace_state` returns whole entries, and a workspace of several thousand items is many pages of them | Theirs to add, as a new operation on `workspace.read` | s58 here, as `workspace_pointers` |

Navigation does not need: a field for where an item was found, a new operation for a group, or any change to the tiers. A node's place is read from the map when it is shown, so it stays right after a move. g8 returns who added an entry from s39 on, and the panel shows it.

## Tools this design adds

The owner's ruling is one MCP tool for each operation, with flat arguments. g11 adds three tools and removes none.

| Tool | Command and operation | Tier | An agent's entry | Step |
| --- | --- | --- | --- | --- |
| `graph_overview` | `db.graph.overview` | agent | may call it | s55 |
| `graph_around` | `db.graph.around` | agent | may call it | s56 |
| `workspace_pointers` | `workspace.read`, `pointers` | agent | may call it | s58 |

`workspace_pointers` takes a workspace id, a `limit` and a cursor `after`. It returns the `target` of each live item and pin, oldest first, each marked item or pin, and a pin marked seen or unseen. It returns `total` and `more`, as the two graph tools do. No name here is used by g8, g9, g10, g12 or g13.

## Asks of s41

s41 sets the agent account's grants. g11 adds two collections, and the agent account only reads them.

| Collection | Grant for the agent account |
| --- | --- |
| `hades_nav_groups` | `ro`, by name |
| `hades_nav_links` | `ro`, by name |

g8's `*` grant already gives `ro`. Step s58 adds the two lines to the list in the code that g8's part 9 names. It is the first step here that waits on s41.

## Assumes from other goals

- **g7 (s34 to s36).** A client reads its own database and no other. Group and node ids need no further check. The endpoint holds each user's ArangoDB account.
- **g8 (s39 to s42).** Workspace data sits in the user's one database. `workspace_list`, `workspace_create`, `workspace_add`, `workspace_remove` and `workspace_state` exist from s39. A person's entry and an agent's entry both hold the workspace tier, and an agent's entry names its user in `agent_of`. Every write by an agent records the agent and the user it acts for. The agent account can read every collection of the database. g8's decide code is one place where step s56 can put the call that marks the summary as old.
- **g9 (s43 to s46).** The viewer is an MCP client with fixed routes and holds the person's entry. The page reports its view through `POST /api/view`. g9 owns the packet's envelope and its rule: an id, one own name for each thing, never a path. The packet goes to the sessions the person picked. The viewer reads open views again after an agent's tool call. From s44 the tree holds one viewer, which speaks MCP, so g11 changes one viewer and not two.
- **g10.** A document view that opens from a `documents` id. Its "open in graph" control is a link to the graph page with `node=documents/KEY`, and the page opens at that node's place. Collecting a passage is g10's. g10 owns the workspace panel. Its step s52 builds the panel and four of the six things 5.6 lists. Highlight palettes are g10's and touch nothing here.
- **g12.** A saved workspace is one row of `saved_workspaces`. A second save replaces that row. Its holds are rows of `saved_holds_edges`. It shows as a node in a collection group, with its holds as links, with no change here. Placement only suggests and writes no edge, so it adds nothing to the map. The g12 design reads a workspace's links with `graph_neighbors`. `graph_around` returns them too, across named graphs.
- **g13.** The collections, fields, states and choices of its design, its picks in section 1, and the six needs in 5.8.
- **g14.** s32 is not needed. A backup and an export (s33) take the two `hades_nav_` collections with the rest, and nothing depends on that.

## 10. Not verified

- Nothing was run: no build, no test, no database and no service. Every claim about the code comes from reading `main` at `60b5c6a`.
- Every figure in 5.2 and in the approaches table is an estimate. The folder count of a home with a million files is a guess.
- The ArangoDB facts come from the 3.12 manual, read on 2026-12-24: the undefined order of one vertex's edges, and several edge collections in one traversal. Neither was tried.
- The cost of the stated order at a node with very many edges. Each call sorts that node's edges by key.
- Whether the schema file can declare an index on two fields, `parent` and `name`. Without it, a page of a very large folder sorts that folder's rows on each call.
- Whether ForceAtlas2 with a fixed number of passes gives the same picture every time, in the vendored version 0.10.1.
- How sigma 3.0.3 draws groups of very different sizes. It was not tried.
- The reply sizes are arithmetic from the sketches.
- Whether reading a handful of collection counts on each overview call is cheap enough. The plan can hold them for a few seconds.
- The approved designs, as read when this draft was brought in line with them: g8 at `2cfb94a`, g9 at `1cba4ca`, g13 at `3769890`. The g10 and g12 designs are drafts, brought in line at the same time.
- That g8's decide code has one place for a call after a commit or a retract. s40 is not built.
- That the `*` grant lets the agent account read a collection made after the grant was set. The named grants in "Asks of s41" do not depend on it.
- The owner's picks of 2026-12-24, these two included, reached me as a summary. I did not read them on the hub.
- The s32 and s33 designs. I searched them for the words that touch this design and did not read them whole.
- The s34 branch, read at `5ba05c2` for the one function that builds a client's connection.
- The g10 workspace panel is designed (g10 design, 5.9) and not built. The table in 5.6 is what the graph page takes from it.

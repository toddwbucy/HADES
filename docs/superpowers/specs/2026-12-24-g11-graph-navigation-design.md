# Design: graph navigation, with a wide view, a dive and collecting (g11)

The backend keeps a small summary of each user's database. For every folder it holds counts of what lies below, and counts of the links between folders. Two new read tools serve the graph in bounded pieces. `graph_overview` returns one group and what it holds. `graph_around` returns what is linked to one node. The viewer opens on the whole home folder, dives one group at a time, and comes back up the same way. What the person picks on the way goes into a workspace through g8's `add`. An agent calls the same two tools.

In this document "the person" is the user who owns the database. "The agent" is a program that works for that person, such as Claude Code. "The map" is the home folder map of the g13 design. A "group" is a node that holds other nodes: a folder, a file that was read, or a collection. A "link" is an edge that is not containment.

## 1. What this is for, and why now

The 2026-12-18 sketch starts every session here: "Every session starts from the wide view of the graph. Clicking a node drops the user straight into that node's neighborhood. There the user selects items and adds them to the workspace, closes that part of the graph, zooms back out wide, dives into a different region, and adds more." It also keeps two surfaces apart: "The whole graph is where you look. The workspace is where you think."

The viewer today loads one named graph whole and draws every node. It refuses a graph of more than 50,000 documents (`assemble.rs:323-336`). Three things end that way of working.

- The g13 design puts a node for every folder and file of the home folder into the user's database. That is about 41,600 files with the default skips, and close to a million without them.
- The g9 design moves the viewer to the user's machine. Every byte of graph data then crosses the network, in MCP replies of at most 2 MiB. g9 removes the whole-graph load and names g11 as the owner of that gap (g9 design, 5.2).
- A user's database will hold at least three named graphs: the map, the code graph and the authored notes. g12 adds a fourth for saved workspaces. The viewer shows one named graph at a time. No backend call follows a node from one named graph into another.

So after g9 and g13 a person cannot see their database as a whole, and cannot walk from a folder to the code and the notes that hang on it. g8 gives the things found on such a walk a place to go.

Decided, and not reopened here:

- The home folder is the backbone of a user's database. "map everything, ingest by choice" (owner, 2026-12-22).
- The first use of the map is asking what is where (owner's pick on `g13-first-use`, 2026-12-24). So the folder tree has to be useful before anything is read.
- A chosen file is uploaded and the backend keeps one copy (pick on `g13-content-path`, 2026-12-24).
- Workspace data lives in the user's one database (pick on `g8-where-data-lives`, 2026-12-24).
- Each user has a second ArangoDB account that only agents use. It reads the graph and writes the workspace collections, and ArangoDB refuses its writes to the graph. The HADES tier check is the first wall and that account is the second (pick on `g8-agent-wall`, 2026-12-24).
- Only the Claude Code sessions the person picks in the front end receive the view (pick on `g9-paired-sessions`, 2026-12-24).
- The tunnel viewer on the backend host goes as soon as search and the graph work over MCP (pick on `g9-tunnel-retire`, 2026-12-24).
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
- Saving a workspace as a node (g12).
- Vector-index search (s32). Navigation does not need it. It follows stored rows and edges. A search hit is one way into the map, through `db_query` as today.
- Proposing a link by drawing it between two nodes. g8's `propose` exists, and the gesture can come later.
- A view of what changed since a date. g13's `home_list` answers that as a list.
- Groups made by clustering, and positions taken from a trained embedding.
- A path between two nodes.
- Starting a read (upload and ingest) from the screen.
- Changing `graph_neighbors`, `graph_traverse` or the training loader.
- Touching `Conveyance_KG`.

### Anti-goals

- A reply whose size follows the size of the database.
- A call that makes the person wait while the backend counts a million rows.
- A cut list that looks whole.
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
- A cap per collection takes the first rows the server yields, with no order (`db_read.rs:253`). Then it keeps only the edges among those rows (`assemble.rs:280-296`).
- Nodes start on a circle. ForceAtlas2 runs in a worker for six seconds and stops (`viewer.js:228-240`, `:378-387`). sigma.js 3.0.3 draws every loaded node (`web/vendor/PROVENANCE.md`).
- A click selects a node and dims the rest (`viewer.js:340-350`, `:779`). A double-click adds up to 100 neighbors (`viewer.js:398-432`). A right-click offers a briefing to copy, a link, the source, expand and focus (`index.html:165`). The address bar always holds a link to the view (`viewer.js:56-100`).
- The picture only grows. Nothing closes again, and there is no way back up.
- The tray holds six references in the tab's memory (`workspace.js:105`).

**Graph reads on the backend.**

- `graph_neighbors` and `graph_traverse` are agent tier (`dispatch.rs:1147-1149`). Each is one traversal of one named graph with a `LIMIT` and no `SORT` (`dispatch.rs:3475-3478`). `graph_neighbors` is the same call at depth 1 (`dispatch.rs:3570`).
- The ArangoDB 3.12 manual (AQL, Traversals) says a traversal goes depth first by default, and that the order in which one vertex's edges are followed is undefined. So a cut result has no stated order. The reply gives no total and no way to ask for the rest.
- When a database has more than one named graph, the caller must name one (`dispatch.rs:3394-3433`).
- `db_lookup` reads rows by an indexed field: at most 1,000, with no order and no offset (`dispatch.rs:2229-2231`). `db_list` takes only a profile (`dispatch.rs:2319`).
- `db_collections` and `graph_list` return the count of each collection and the edge definitions (`dispatch.rs:2146`, `:3581`).
- `db.graph.shortest_path` and the two `graph_embed` commands are agent tier and have no MCP tool (`dispatch.rs:1148`, `:1153-1154`, `docs/model-operation-vocabulary.md:59`).
- An MCP call has 60 seconds and its reply is at most 2 MiB (`mcp_server.rs:65`, `:78`).

**What the navigation can use as it is:** `graph_list`, `db_collections`, `db_get` for one node's fields, `db_query` for a way in by search, and `orient` for the database name. `graph_neighbors`, `graph_traverse` and `db_lookup` serve a small node inside one named graph. They cannot page, they state no order, and they do not cross named graphs. So they are not enough.

**What links what.**

- Code: files, symbols and four edge collections, in the named graph `codebase_graph` (`config/schemas/codebase.yaml:75-100`).
- Documents: no edge collection touches `documents`, `chunks` or `figures`. A passage names its document in `parent_key`. A figure names its document and its passage in `parent_key` and `chunk_key` (`db/collections.rs:61-70`, `figures.rs:165`, `:291`).
- Authored notes: `NAME_nodes` and `NAME_edges`. An edge may end at `documents` or `codebase_files` (`dispatch.rs:3868`).
- The map, from the g13 draft: `home_folders`, `home_files`, containing edges and reading edges, in the named graph `home_map`.
- Saved workspaces, from the g12 draft: `saved_workspaces` and `saved_holds_edges`, in the named graph `workspace_graph`.

**The training loader.** `graph::load` scans only the edge collections that `relation_order` names. It finds nodes only through those edges (`graph/loader.rs:72-74`, `:98-112`). CLAUDE.md, critical rule 4, says what follows: with an empty `relation_order` it returns no nodes at all. In a user's database `relation_order` holds the four code relations (g13 design, section 2). So the loader never sees a folder, a mapped file, a document or an authored node. It also fetches a vector for every node it found (`graph/loader.rs:186-209`), of 2,048 numbers under `config/schemas/codebase.yaml:34`. It is not a base for an overview, and this design does not call it.

**`hades-prefetch`.** It writes the loader's output to a safetensors file, splits the edges, and draws negative samples for training (`crates/hades-prefetch/src/lib.rs:1-19`, `tensor.rs:270`). `MappedGraph` maps that file into memory and reads whole tensors (`tensor.rs:709-737`). The crate has no lookup of a node's neighbors. Its graph is a flat list of edge pairs from the trained relations only. It is the wrong tool for serving an overview.

**Graph embeddings.** `graph-embed train` writes a `structural_embedding` of 128 numbers by default onto each node the loader saw (`graph_embed.rs:16`, `graph/export.rs:1-6`). `graph_embed.neighbors` compares one vector with every row of every document collection, inside AQL (`dispatch.rs:3085-3113`). A user who never trained has no such vector. In a user's database, a user who did has one on code nodes only.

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

### 5.2 The summary

Two collections in the user's own database. The pass below makes them the first time it runs.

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

A handler that writes marks the summary as old with one field on the head row. The mark is in the database, so a write from the CLI on the backend host is seen as well. The summary also records the map's revision and the row count of each collection it read. A read compares those, in case a write left no mark.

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

The edge figure takes one known code graph of 13,000 edges (`config/schemas/codebase.yaml:14`) times ten. The folder count at a million files is a guess. Step 1's check measures all of it.

The s33 export takes every collection, so it takes these two as well. That does no harm. After a restore the pass makes them again.

### 5.3 `graph_overview`

A new daemon command, `db.graph.overview`, and an MCP tool. Agent tier: it is a bounded read and the caller writes no AQL.

| Parameter | Meaning |
| --- | --- |
| `db` | As on every tool |
| `group` | A folder (`home_folders/KEY`), a file that was read (`home_files/KEY`), or a collection name. Left out: the top of the database |
| `limit` | Children in one reply. Default 100, most 500 |
| `after` | The cursor from the last reply's `more` |
| `link_limit` | Links in one reply. Default 50, most 200 |
| `state` | Keep only files in these states, and folders that hold such a file |

The reply, in short:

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

- **`place` and `groups`.** A place is a list of group ids, top first. `groups` gives the name of each id once.
- **What a group's children are.** The top: the top folders and files of the home folder, then one group for each collection outside the map. A folder: its folders, then its files, each by name. A code file: its symbols by line. A document: its passages in order, then its figures. A collection: its rows by key.
- **Counts on a child.** A folder's come from the summary. A file's own counts (symbols, passages, figures, links) are read live for the page. A closed folder carries its reason and no counts.
- **Links.** The stored counts between two children, largest first. For a code file or a collection, the links among the rows of the page are read live.
- **What is around a group.** `beside` gives the stored links between this group and each group next to it under the same parent, largest first. `links_out` counts every link that leaves the group. Links to groups farther away are counted higher up, at the lowest group that holds both ends.
- **A database with no map** answers with `grouping: "collection"`. Each collection is a child with its live count. Each relation is one link with its edge count. It needs no summary.
- **The cursor** is a position in the stated order. It does not depend on the summary. A row added or removed between two calls shows in the later page or not at all.
- **Refused:** a `group` that is not a folder, a file that was read or a collection of this database. A `limit` of 0 or over 500. A cursor that this tool did not give for this group.

The tool text, in catalog voice:

> One group of a database and what it holds. With no `group`: the top of the database, which is the top folders of the home map and one group for each collection outside the map. A folder holds its folders, then its files, each by name. A file that was read holds its symbols by line, or its passages in order and then its figures. A collection holds its rows by key. Each folder carries counts of everything below it: files by state and by route, bytes, documents, code files, passages, symbols and figures. `links` counts the edges that join two children, by relation, largest first. `beside` counts the edges between this group and each group next to it under the same parent. `links_out` counts every edge that leaves the group. The counts and links come from a stored summary, so a call reads one page of rows whatever the size of the database. The server makes it again after the map, a reading or a link changes, and `summary.stale` is true until then. A database with no home map is grouped by collection, with live counts. `state` keeps only files in the named states, and folders that hold such a file. At most `limit` children per call (default 100, most 500). `children_total` is the full count and `more` is the cursor for the next page. At most `link_limit` links (default 50, most 200), and `links_total` is the full count. `place` lists the groups above this one, top first, and `groups` names them. Refused: a `group` that is not a folder, a file that was read or a collection of this database, a `limit` of 0 or over 500, and a cursor that was not given for this group.

### 5.4 `graph_around`

A new daemon command, `db.graph.around`, and an MCP tool. Agent tier.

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

- **It crosses named graphs.** It follows every link collection of the database in one call. A document then shows the notes that cite it, and a code file shows its imports.
- **Place, not links, carries containment.** The folder of a file, the file of a symbol and the document of a passage are in `place`. `groups` names each id once, as in `graph_overview`.
- **The order when the count is cut.** Nearer nodes come first. At one distance the order is relation name, then edge key. `limit` is shared evenly among the relations at the node, and what one relation leaves goes to the others. So one relation with 3,000 edges does not hide the rest.
- **The total is always stated.** `relations` gives each relation's total and how many came back.
- **Asking for more.** At depth 1, `more` is the cursor for the next page. Naming one relation in `relations` pages through that relation alone. A deeper call that is cut lists the nodes it did not expand in `unexpanded`. A call on one of those nodes continues from there.
- **Each returned node** carries its own place and a count of its links, counted up to 100. The viewer shows that count as "+12" on a node whose links are not on screen.
- **`depth` 0** returns the node, its place and its totals. The viewer uses it to find where a search hit, a pin or a workspace item sits.
- **Refused:** a node that does not exist. A `depth` over 3. A `limit` of 0 or over 500. A relation that is not an edge collection of this database, with the held relations named.

The tool text:

> What is linked to one node. Returns the node, its `place` (the ids of the groups from the top of the database down to it), and the nodes up to `depth` steps away with the edges that reach them. `groups` names each group id once. Edges of every named graph in the database are followed. Containment is reported in `place` and is not followed: a folder holds a file, a file was read into a document or a code file, a file defines a symbol, a document holds a passage or a figure. `relations` names each relation at the node with its direction, its total and the number returned. Nearer nodes come first. At one distance the order is relation name, then edge key, and `limit` is shared evenly among the relations present. At most `limit` nodes per call (default 50, most 500). `more` is the cursor for the next page at depth 1. A deeper call that is cut lists the nodes it did not expand in `unexpanded`. Each returned node carries its own place and a count of its links, counted up to 100. `depth` 0 returns the node, its place and its relation totals. Bulk fields (full_text, embedding, text, body) are left out unless named in `fields`. The cost of a call follows `limit` and the number of relations at the node, not the size of the database. Refused: a node that does not exist, a `depth` over 3, a `limit` of 0 or over 500, and a relation that is not an edge collection of this database.

Each text above is the whole of what the catalog says about its tool. The plan splits it between the tool's description and its parameter descriptions, as the other tools do. The longest tool description today is about 500 characters. Both texts must pass the directive test (`mcp_protocol_tests.rs:349`, `:385`). The coverage table in `docs/model-operation-vocabulary.md` gains a route for the two summary collections, and names both tools on the map's rows.

For a client with an account, both tools run in its own database and no other (s34).

### 5.5 The wide view and the dive

(depends on g11-wide-view-shape)

The graph page opens on the top of the database. There is no graph picker and no load limit.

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
- A click selects a node. The panel at the right shows its fields from `db_get`, and its relations with their totals.
- A double-click on a node fetches `graph_around` for it. Neighbors that live in the open group are joined to it. A neighbor from elsewhere is drawn outside the group, with its place as its label.
- A double-click on a neighbor from elsewhere is a jump. The view goes to that node's own place.
- A document does not open into passages here. Its panel shows its counts and a control that opens it in the document view (g10).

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
- Nothing moves unless the person moves it. After an agent's tool call the page reads the workspace again. It fetches the overview again only when the summary has a new revision, and it stays at the same level.

**How the tree and the knowledge graph appear together.** The tree is the ground and the links are the roads. A folder is where things are. Its ring says how much of it is in the graph. A document, a code file, a symbol and a note are nodes. The lines are imports, calls and authored links, counted between groups and drawn one by one between nodes. A mapped file and its reading are one node on screen. Passages and figures are not nodes in this view. Their document counts them, and the document view shows them.

### 5.6 Collect

- **What can be picked.** Any node on screen: a folder, a file, a symbol, an authored node. Also a line between two nodes, which is an edge row. A line between two groups is a count and cannot be picked.
- **The gesture.** A click selects one. Shift-click adds or removes one. Shift-drag draws a box and selects what is inside. The `c` key, the Collect button, or the menu entry "Collect into" puts the selection into the open workspace.
- **The call.** One g8 `add` (`workspace.write`, workspace tier) with one item for each picked thing, at most 100 in one call. The viewer sends it with the person's credential, through one fixed route behind the write gate (g9 design, 5.2).
- **What an item points at.** The row's id. A file that was read is collected as its document or code file, since that is the row that links and highlights attach to. A folder, or a file that is only mapped, is collected as its map row.
- **A folder is one item.** It points at the folder. It does not add the files below it.
- **With no workspace open,** Collect first shows g8's `list` and a field for a new name, which calls `create`.
- **The panel.** The workspace panel takes the place of the reference tray. It lists the items and the pins from g8's `state`. A click on one jumps to its place. Remove calls g8's `remove`. "Copy context for agent" goes away: the agent reads the workspace itself.
- **Marks.** A node that the open workspace holds wears a mark while that workspace is open.
- **Who did it.** Each entry shows who added it. An entry that an agent added shows both names, such as "reader, acting for laptop". The person's collect is written by the person's account. An agent's is written by the agent account, which can write the workspace collections and nothing else.
- **A saved workspace on the map** (g12) is a node. Its panel has a control that opens the workspace of the same id.

### 5.7 The agent's side

**What an agent's credential may call.** There are two walls, and both are decided.

- HADES decides what an agent may call, from the agent's own MCP entry and its tier. The entry names the user the agent acts for in `agent_of`. The agent reads that user's one database and no other.
- An agent's calls run as the user's agent account in ArangoDB. That account reads the whole database, the two summary collections included. It writes only the workspace collections. ArangoDB refuses anything else it tries to write.

| Call | Agent entry | Person's entry |
| --- | --- | --- |
| `graph_overview`, `graph_around` | yes | yes |
| g8 `list`, `state`, `add`, a pin | yes, recorded as this agent, acting for this user | yes |
| g8 `commit` | no | yes |
| g13 `home_choose` | no | yes |

Navigation fits behind both walls with nothing new. Both tools only read. The summary pass runs as the person's account and never starts for an agent's read. An agent collects through g8's `add`, which writes workspace rows and never the graph.

**What it gets back.** The same reply as the viewer, byte for byte. That includes the name of every mapped folder and file that is not closed or private (g13 design, section 8).

**How a paired session knows what the person is looking at.** A paired session is one the person picked in the front end. The g9 packet has a graph line that g11 owns. It becomes two lines:

```
graph region: home_folders/91bc "HADES", 4 groups and 3 nodes on screen
graph selection: codebase_symbols/abc123 "dispatch", and 2 more
```

- The region is the open group: its id, and its own name as a quoted string cut to 200 characters. At the top it reads `graph region: top of laptop_kb`.
- The selection lists up to five ids, then a count.
- The lines carry no path. The agent can pass the region's id to `graph_overview` and get what the screen shows.

**How an agent points the person at something.** It adds a g8 pin on a node. The panel lists unseen pins, and a pinned node on screen wears a mark. The person clicks the pin to go there. The view does not move by itself.

### 5.8 Answer to g13

The g13 design lists what it expects the screens to need (its section 10).

| g13 expects | In this design |
| --- | --- |
| The children of a folder, with counts below it by state and by route, and total size, computed when asked | `graph_overview` returns them. They are stored, not computed when asked (5.2) |
| For a file: state, route, size, times and its reading edge | On each file child of `graph_overview`, and in `graph_around` |
| Closed folders and their reasons | A closed folder is a hollow group with its reason, and is counted in `closed` |
| What appeared, changed or went since a date | Not in the wide view. `home_list` answers it as a list |
| The choices, and what each covers | A folder with a choice is marked. `chosen` counts the files a choice covers |

What g11 needs from g13 in return:

1. The map's revision can be read by the summary code.
2. Each g13 handler that changes the map, a reading or a choice makes one call that marks the summary as old. g11 writes that call.
3. `config/schemas/home.yaml` gains the two `hades_nav_` collections.
4. The code that says which files a set of choices covers can be called from the summary.
5. The field names in the g13 design's section 1 stay as written: `parent`, `name`, `state`, `route`, `size`, `closed`.

### 5.9 Documents

- `docs/model-operation-vocabulary.md`: the two operations and the coverage rows.
- `docs/daemon-protocol.md`: the two commands.
- `docs/frontend-workspace.md` and `docs/viewer-limits.md`: the wide view, the dive, the limits, and the tray's end.
- `CHANGELOG.md`.

## 6. Decisions for Todd

### The shape of the wide view

This is the first screen of the product, and the part of g11 you will look at most. Both shapes use the same two tools and the same summary, so the backend does not change. Your answer sets how much new drawing code the screen step carries. I recommend one level first. It can be built on the renderer the viewer has, and a nested map can replace it later without a change to the backend.

```decision g11-wide-view-shape
question: Does the wide view show one level at a time, or a nested map of several levels at once?
options:
- one-level: The screen shows one group's members as nodes and lines, like today's graph. A breadcrumb and the siblings on the rim say where it sits. It reuses today's renderer and layout and is the smallest build.
- nested-map: Folders are discs inside their parent's disc, always in the same spot. Diving zooms in, and two or three levels show at once. It costs a packing layout and nested drawing that the viewer does not have, about one more build step.
recommend: one-level
about: s25
```

With `one-level` the design stands as written. With `nested-map`:

- Part 5.5 changes. Positions come from packing children inside their parent. A dive is a zoom. The rim is not needed, since the siblings stay in view.
- Build step 3 splits in two: the layout first, then the dive.
- Parts 5.1 to 5.4, 5.6 and 5.7 do not change.

### Choosing on the map

The map is where you will see what is read and what is not. The g13 design gives choosing to a command in the terminal. Your answer says whether the map is also where you choose, and how far g11 reaches into g13's ground.

```decision g11-choose-on-map
question: Should the map let you choose a folder or a file for reading, or only show what is chosen?
options:
- show-only: The map shows what is chosen, read and drifted. Choosing and reading stay in the mapper's commands from g13. Nothing in g11 waits on g13's choice step.
- choose: A menu entry on a folder or a file calls g13's home_choose, and the map shows it as chosen and not yet read. Reading still starts from the mapper's command. It costs one route, and step 4 waits on g13's second step.
- choose-and-read: As choose, plus a Read control. The viewer runs g13's upload and ingest loop and shows its progress. It costs one more build step, and the viewer holds a long job.
recommend: choose
about: s25
```

The rest of this design assumes `choose`. With `show-only`, the menu entry and its route are not built, and step 4 does not wait on g13's second step. With `choose-and-read`, a fifth step moves g13's loop into the viewer process.

## 7. Calls of mine

Todd has not ruled on these. Each can be changed before a plan is written.

1. **Groups are folders.** Collections are the fallback. Clusters are not used, since a cluster has no name and moves.
2. **Two new tools. `graph_neighbors` and `graph_traverse` stay as they are.** Changing their replies would break their callers. Removing `graph_neighbors` later is its own small step.
3. **A stored summary, made whole again when writes settle** (approach B). Counts kept in step by each handler would go wrong for good on one missed write.
4. **The summary lives in the user's database, in two `hades_nav_` collections.** It is made from the rest, so losing it costs one pass.
5. **A read never waits for the pass.** It answers from what is stored and marks it stale. A wait of a minute on the first screen is worse than an old count that says it is old.
6. **Only a write, or a read by the person's entry, starts the pass. An agent's read never does.** The agent account cannot write the summary, and a read that causes a write as someone else is a surprise.
7. **A quiet time of 30 seconds before the pass.** A map run sends many batches, and one pass at the end is enough.
8. **Containment is place and never a link.** One rule for five relations keeps the tree and the links apart.
9. **A file and its reading are one node on screen.** The tools keep them as two rows and never merge them.
10. **A document is a leaf in the graph view.** No edge touches a passage, so a dive into passages would show nodes with no lines. `graph_overview` still lists them, for an agent.
11. **A trained embedding places nothing.** It covers code nodes only, and a user who never trained has none. So that user loses nothing.
12. **Positions come from names and a fixed number of layout passes.** The six-second worker run gives a new picture each time.
13. **The limits:** 100 and 500 children, 50 and 200 links, 50 and 500 neighbors, depth 3, 600 nodes on screen.
14. **Over the limit is refused, not cut down.** This follows the rule for search limits (`dispatch.rs:55-70`).
15. **A collected folder is one item.** Adding every file below it is a different act and can come later.
16. **A collected file that was read points at its document or code file.** Links and highlights attach to that row.
17. **The tray, the graph picker and the load limit leave the graph page.**
18. **The Outline and Glossary tabs list what is on screen.** They read a whole loaded graph today, and g9 ends that. The step 3 plan says whether they stay.
19. **Each dive is one entry in the browser's history.** Back is then the way up that people already know.
20. **The packet names a region by id and folder name, never by path.** The g9 design keeps paths out of the packet.
21. **Both commands get a CLI form under `hades db graph`,** as traverse and neighbors have. The checks can then be run by hand.

## 8. Checks

**Unit tests,** no server:

- The place of each kind of row in 5.1.
- The pass on a small tree: counts add up from the leaves, and a link lands at the lowest group that holds both ends.
- Pages join with no repeat and no gap. A cursor for another group is refused.
- The share of `limit` among relations.
- Each refusal in 5.3 and 5.4.
- The packet's graph lines pass the directive test.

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

**Catalog tests.** The directive test passes over both tool texts. The coverage table lists both summary collections with a route.

**Scale,** on the backend host, in a generated database that is dropped afterwards: a million files in 150,000 folders, and 200,000 link edges. The check prints the time and the peak memory of the pass. `graph_overview` at the top answers in under one second and under 100 kB. No reply in the run passes 2 MiB.

**The viewer,** as a browser smoke test on fixtures, like `web/tests/browser-smoke.cjs` today: open, dive three levels, come up three levels. Each group is where it was before. Each dive made one call. The page never held more than 600 nodes.

**On the laptop,** the real user:

1. Claude Code, with the agent credential, is asked which top folder holds the most files. It answers from one `graph_overview` call.
2. The front end opens on the home folder: about 25 groups, in under two seconds.
3. Three dives reach a file. Back comes up one level each time.
4. After a folder is read: the wide view shows lines between folders. A dive reaches a symbol. A double-click shows its callers, each with its place.
5. Three nodes are selected and collected. Claude Code lists the three items from the workspace.
6. Claude Code adds an item. The panel shows it within three seconds, as "reader, acting for laptop". The view did not move.
7. In a paired session the next prompt carries the two graph lines.

## 9. Proposed build steps

1. **The folder overview over MCP: the summary's counts, and `graph_overview`.**
   Touches: a new `crates/hades-core/src/nav/`, `dispatch.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, `db_graph.rs`, the g13 map handlers (one call each), `config/schemas/home.yaml`, a generator under `scripts/`, `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `CHANGELOG.md`.
   Needs g13's first step, which makes the map, and g8's first step, which makes agent entries.
   Check: isolated tests 1 to 5, 8 and 9 pass. The scale check passes for counts. Laptop check 1 passes.
2. **Links over MCP: `graph_around`, and the link counts in the summary.**
   Touches: `nav/`, `dispatch.rs`, `mcp_server.rs`, `mcp_protocol_tests.rs`, `db_graph.rs`, the end of an ingest job, the handlers that write authored links, `scripts/check_mcp_workflow.py`, the same documents.
   `graph_around` needs no other goal. The link counts show on the laptop once something is read (g13's third step).
   Check: isolated tests 6 and 7 pass. The scale check passes with the link edges.
3. **The wide view and the dive in `hades-viewer`** (depends on g11-wide-view-shape).
   Touches: `crates/hades-frontend/src/` (two fixed routes), `web/viewer.js`, `web/index.html`, `web/workspace.js`, `web/tests/`, `docs/frontend-workspace.md`, `docs/viewer-limits.md`.
   Needs g9's second step and step 1 here. The folder levels need only step 1. Expanding a node needs step 2.
   Check: the viewer smoke test passes. Laptop checks 2 and 3 pass, and check 4 once a folder is read.
4. **Collect, choosing, and the packet's graph lines** (depends on g11-choose-on-map).
   Touches: `crates/hades-frontend/src/` (routes for collect, workspaces and choose), the workspace panel in `web/`, the packet code from g9's third step, `docs/frontend-workspace.md`.
   Needs g8's first step, g9's third step and g13's second step.
   Check: laptop checks 5 to 7 pass. A folder chosen on the map shows as chosen and not yet read.

## Needs from g8

The g8 draft does not have these. Navigation needs them.

1. **`add` takes up to 100 entries in one call,** under one request id, and adds all or none. A box around 40 nodes is then one call and cannot half happen.
2. **An item, and a pin, may point at any row the map shows:** a folder, a mapped file, a document, a code file, a symbol, a passage, a figure, an authored node, and an edge row of any relation. The draft says "something the library holds" and gives no list. Today's tray takes edges (`web/workspace-model.js:53`).
3. **A stated result for adding a pointer the workspace already holds** as a live item with no excerpt. Navigation needs the call to return the entry that exists and add nothing. Collect is then safe to repeat.
4. **A read that returns only the pointers of a workspace's live items and pins, in pages.** The view marks collected and pinned nodes from it. `state` returns whole entries, and a workspace of several thousand items will not fit one bounded reply.
5. **Each entry that a read returns names who added it:** the entry name, and for an agent the user it acts for. The draft records them (its parts 2 and 4). It does not say the reads return them.

Navigation does not need: a field for where an item was found, a new operation for a group, or any change to the tiers. A node's place is read from the map when it is shown, so it stays right after a move.

## Assumes from other goals

- **g7 (s34 to s36).** A client reads its own database and no other. Group and node ids need no further check. The endpoint holds each user's ArangoDB account.
- **g8.** Workspace data sits in the user's one database. `list`, `create`, `add`, `remove` and `state` exist. A person's entry and an agent's entry both hold the workspace tier, and an agent's entry names its user in `agent_of`. Every write by an agent records the agent and the user it acts for. The agent account can read every collection of the database. A commit, and the direct authored writes, can make the one call that marks the summary as old.
- **g9.** The viewer is an MCP client with fixed routes and holds the person's entry. The page reports its view through `POST /api/view`. The packet has a graph line for g11 to fill, and it goes to the sessions the person picked. The viewer reads open views again after an agent's tool call. The certificate picks do not touch this design. The tunnel viewer is gone before g11's screens are built, so g11 changes one viewer and not two.
- **g10.** A document view that opens from a `documents` id. Its "open in graph" control is a link to the graph page with `node=documents/KEY`, and the page opens at that node's place. Collecting a passage is g10's. g10 builds the list of the open workspace's documents. Step 4 here widens that list to every kind of item and to pins. The two must be one panel.
- **g12.** A saved workspace is a row of `saved_workspaces`, and its holds are rows of `saved_holds_edges`. It then shows as a node in a collection group, with its holds as links, with no change here. The g12 draft reads those links with `graph_neighbors`. `graph_around` returns them too, across named graphs. If placement writes "similar" edges into the graph, they are one more relation among the links, and the page gets a switch that hides a relation (depends on g12-placement-writes).
- **g13.** The collections, fields, states and choices of its draft, its picks in section 1, and the five needs in 5.8.
- **g14.** s32 is not needed. A backup and an export (s33) take the two `hades_nav_` collections with the rest, and nothing depends on that.

## 10. Not verified

- Nothing was run: no build, no test, no database and no service. Every claim about the code comes from reading `main` at `60b5c6a`.
- Every figure in 5.2 and in the approaches table is an estimate. The folder count of a home with a million files is a guess.
- The ArangoDB facts come from the 3.12 manual, read on 2026-12-24: depth first by default, the undefined order of one vertex's edges, and several edge collections in one traversal. None was tried.
- The cost of the stated order at a node with very many edges. Each call sorts that node's edges by key.
- Whether the schema file can declare an index on two fields, `parent` and `name`. Without it, a page of a very large folder sorts that folder's rows on each call.
- Whether ForceAtlas2 with a fixed number of passes gives the same picture every time, in the vendored version 0.10.1.
- How sigma 3.0.3 draws groups of very different sizes. It was not tried.
- The reply sizes are arithmetic from the sketches.
- Whether reading a handful of collection counts on each overview call is cheap enough. The plan can hold them for a few seconds.
- The other drafts, as read: g8 at `e050cfe`, g9 at `e6f18ad`, g12 at `40c5da6`, g13 at `bffe73e`, and g10 as a file not yet committed. None is approved, and each can change.
- The owner's picks of 2026-12-24 reached me as a summary. I did not read them on the hub.
- The s32 and s33 designs. I searched them for the words that touch this design and did not read them whole.
- The s34 branch, read at `5ba05c2` for the one function that builds a client's connection.
- Whether g13's map revision and its choice code can be called from another module. g13 is not built.

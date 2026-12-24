# Design: saved workspaces become graph nodes, and ingest places new material (g12)

A workspace that the person saves becomes one node in the graph, with one edge to each thing it holds. The node is embedded from the note that says what the workspace is for, so a search finds it by meaning. After every ingest, a placement pass suggests which saved workspaces and which documents each new document is close to. The pass reads vectors that are already stored. It writes suggestions and never edges.

In this document "the person" is the user who owns the database. "The agent" is a program that works for that person. Both words are g8's.

## What this is for, and why now

The 2026-12-18 sketch closes the workspace loop here: "A saved workspace becomes a node in the graph. It links to every item it holds, so saving it creates relationships that did not exist before." It also gives ingest two stages: "The first stage says what looks similar. The second says what goes together."

Neither exists today. An authored node has no vector, so no search finds it. A newly ingested document arrives with no edge to anything.

It comes now because the g8 and g13 designs are approved and s32 is being built, and each leaves a part to this goal. g8 leaves the draft kind for a save. g13 leaves what happens after a new file is read. s32 builds the fast search that placement leans on.

This design stands on the approved g8, g9 and g13 designs. The g10 and g11 drafts were brought in line with them at the same time as this one.

What this design rests on:

- 2026-12-18: the agent proposes and Todd commits to the graph.
- 2026-12-18, the sketch: a workspace is scratch by default. "When something good comes out of it, save it."
- 2026-12-18, the sketch: "a workspace built only from graph content will embed close to its own members, so its vector may just echo them. What makes it distinct is the reason behind it, a note on what the user was after. That note is the candidate for what gets embedded."
- 2026-12-18, the sketch, under IS NOT: "Embedder similarity treated as the final word".
- 2026-12-24: no sync and no kept versions of files (hub choice c-my17ksnu).
- 2026-12-24, pick on g8 (`own-database`): workspace data lives in the user's one database.
- 2026-12-24, pick on g8 (`agent-account`): each user gets a second ArangoDB account that only its agents use. It reads the graph and writes the workspace collections. ArangoDB itself refuses its graph writes. The HADES tier check is the first wall and that account is the second.
- 2026-12-24, picks on g13: a chosen file is uploaded and the backend keeps one copy. The first use of the map is asking what is where.
- 2026-12-24, picks on g9: pinned self-signed certificates, a certificate and a token for each client, sessions picked in the front end, and the tunnel viewer retired once reading works over MCP.

## Goals, non-goals, anti-goals

### Goals

- A saved workspace is one node in the graph, with one edge to each thing it holds.
- A search finds the node by meaning, and a hit says what matched.
- The text behind the vector is kept, so the vector can be rebuilt.
- Every newly read document gets a first-pass placement that costs no GPU time.
- Placement puts nothing in the graph. The person rules on it in bulk.
- Every row this design writes records who made it and for which user.
- A number says whether the suggestions are good.

### Non-goals

- A page of its own. The document view is g10 and graph navigation is g11. This design adds two controls and one gesture to g10's workspace panel (part 11).
- The vector index (s32).
- Placement of code files. See "Calls of mine", number 13.
- Grouping new files into suggested new workspaces.
- Search over committed notes in the `notes` graph. They stay without a vector.
- Graph-embed training over the new edges.
- Citations, or symbol names found in documents. Nothing extracts them today.
- Moving or renaming the user's files.
- Sharing a saved workspace between users. Touching `Conveyance_KG`.

### Anti-goals

- A node or an edge that an agent's credential put in the graph.
- A search hit on a workspace that only echoes its members.
- An edge that a similarity score wrote.
- A placement pass that takes GPU time, or that fails an ingest.
- Suggestions that pile up without end, or that become edges unseen.
- A workspace list that changes which passages a search returns.
- A kind of node or edge defined in Rust and not in the schema file.
- Tool text that tells the agent what to do.

## What exists today

A bare file name below is in `crates/hades-core/src`.

- **An authored node has no vector.** `kg_add_node` writes one row into `<graph>_nodes`, stamps it `basis: authored`, and calls no embedder (`dispatch.rs:3892`). The ontology document says the same (`docs/codebase-graph-ontology.md:681`).
- **An authored edge can end in three places only:** the graph's own nodes, `documents` and `codebase_files` (`dispatch.rs:3770`, `dispatch.rs:3918`). A symbol, a figure or a mapped folder cannot be an end.
- **A vector belongs to a profile, and the profile names its adapter.** `default` stores passages with `retrieval.passage` and embeds a query with `retrieval.query`. `codebase` uses `code` on both sides (`db/collections.rs:61`, `db/collections.rs:80`). The adapters do not share a vector space (`db/collections.rs:21`).
- **Figures are the model for a new kind of search result.** They sit in two collections of their own, named on the profile (`db/collections.rs:49`). `db_query` lists them beside the passages, and a failure there never costs the passages (`dispatch.rs:6245`).
- **Search is an exact scan.** `db_query` embeds the query, reads every stored vector and keeps the best (`dispatch.rs:6131`). Above 100,000 vectors the search fails (`dispatch.rs:77`, `db/query.rs:250`). It then blends 0.7 of the vector score with 0.3 of the share of query words found in the passage (`dispatch.rs:6648`). It takes a profile, never a collection (`dispatch.rs:5948`). The index search in `db/vector.rs:47` has no caller outside its own file. s32 replaces it with a search through an index.
- **The embedder returns one vector for one input,** or one vector per chunk of one input with late chunking (`docs/persephone-embedding-api.md:106`). It refuses an input over its ceiling by name (`docs/persephone-embedding-api.md:263`). The client reads the ceiling from the backend (`chunking/prechunk.rs:74`). The model cannot run on CPU (CLAUDE.md, "Embedder load profiles").
- **A document ingest writes rows and no edge.** One `documents` row, its `chunks`, its `embeddings` and its figures, in one transaction (`pipeline/orchestrator.rs:788`, `pipeline/orchestrator.rs:817`). Nothing links the new document to another one.
- **A code file does arrive with edges.** The analyzers write defines, calls, imports and implements (`config/schemas/codebase.yaml:75`).
- **Nothing extracts citations.** An extraction returns text, tables, equations, images and metadata (`persephone/extraction.rs:547`).
- **A mean of chunk vectors already stands in for a whole file.** Graph training builds a code node's features that way (`graph/loader.rs:398`).
- **An ingest over MCP is a child process.** Its JSON result is kept on the job row (`ingest_jobs/records.rs:453`). The result is built in one place (`crates/hades-cli/src/commands/ingest.rs:337`).
- **A new named graph can be made through the proxy. An edge definition cannot be added to a graph that exists** (`docs/specs/proxy-only-arango.md:227`, `docs/specs/proxy-only-arango.md:229`).
- **`Bastion/graph-methodology.md` is not in the repository.** CLAUDE.md and the README point at it. See "Not verified".

## Approaches

### Where a saved workspace lives

| | A. Its own collections, in the schema file | B. A row in the `notes` authored graph | C. A row in `documents` |
| --- | --- | --- | --- |
| Schema | YAML, applied to the database | Fixed in Rust by `kg_create` (`dispatch.rs:3868`) | None new |
| What it can link to | Anything its edge definition lists | The graph's nodes, documents and code files only | Nothing. A document has no edges |
| Vector | A collection of its own, named on the `default` profile | A new collection for every authored node | `chunks` and `embeddings`, as any document |
| In search | A list of its own, as figures have | One list that mixes notes and workspaces | A passage hit that looks like a file |
| Cost | g8's commit gains a second place to write | A workspace cannot hold a symbol, a figure or a mapped folder. Two shapes share one collection | `documents` belongs to ingest (`docs/codebase-graph-ontology.md:563`). A workspace has no source file and no content hash |

I recommend A. It keeps the schema in YAML. A workspace can link to everything it can hold. A workspace hit cannot be taken for a passage of a file.

### What placement leaves behind

- **A. One suggestion row for each new document,** kept beside the workspaces and outside the graph.
- **B. One g8 proposal for each suggestion.** One store and one review path. But 3,000 documents make up to 15,000 pending proposals beside the agent's own, each with a history event, and g8 decides one proposal per call.
- **C. Edges in the graph, marked as machine-made.** The sketch's first stage can be read this way. A large ingest would put thousands of unreviewed edges in the graph.
- **D. Nothing stored.** Nearness is computed for one document when someone asks. It gives up the overview of where a whole ingest landed.

The owner ruled out C and D on 2026-12-24 (`suggest-only`). Between A and B the design takes A. A suggestion is cheap to make again from stored vectors, so it can expire. A proposal is a record of something a party wants in the graph, and it should not expire.

### What stands for a workspace in search

| Option | GPU at each save | What a hit means | Where it misleads |
| --- | --- | --- | --- |
| The note: name, purpose and the notes on the workspace | One short input, the same call a search makes for its query (`dispatch.rs:6116`) | Someone stated this as the reason for the workspace | A workspace with no purpose is found only by its name |
| The note and its members: add member titles and highlight texts | One longer input, up to the backend's ceiling | The note, or a member's title, or a highlight is about this | The hit cannot say which. It partly repeats passages that search already returns |
| Parts: one vector for the note and one for each highlight and note | One late-chunked call over the whole text | This part of the workspace matched, and the hit names the part | More rows and a larger result. Highlight vectors repeat passage vectors |
| Members pooled: the mean of the members' stored vectors | None | The average of its members is near the query | Its members already rank above it. A mixed workspace averages to nothing. Code and document vectors are in different spaces and cannot be averaged |

The owner picked the first on 2026-12-24 (`note`). It is what the sketch names as the candidate.

## The design

### 1. Who acts, and what keeps the graph

Two walls keep an agent from the graph: the HADES tier check, and the agent's own ArangoDB account (owner's pick `agent-account`, 2026-12-24). For this design that means:

- **A save by an agent is a proposal.** The node appears only when the person's credential commits it. The commit runs as the user's own account.
- **Ruling on a suggestion is the person's.** An agent's call is refused by tier.
- **The agent account cannot write any collection this design adds.** "Asks of s41" lists the grant on each and says why.

**Which account the placement pass runs as.** The user's own account. The pass is the last phase of an ingest job, and the job's child process already connects as the user who started it (g7 design, section 3). An agent's credential cannot start an ingest (g8). The pass does not use the agent account, for three reasons:

- That account would need `rw` on `hades_ws_placements`. Then any agent could write or change a suggestion, and a suggestion would no longer be known to come from the pass.
- The pass is part of the ingest. One job writes as one account.
- The agent account cannot make a collection (g8, part 9).

So the second wall does not stand behind the pass. The user's account may write the graph, and only the pass's own code keeps it to suggestion rows. No code path in the pass writes an edge collection or `saved_workspaces`, and a test holds it to that (see "Checks").

Who made each row, and for whom:

| Row | What it records |
| --- | --- |
| Saved node, and each of its edges | Who proposed the save, the user that caller acts for, who committed it, and when |
| Suggestion row | Made by `placement`, for which user, in which ingest job, and which credential started the job |
| Entry added by an accept | Added by the person, from placement, with the job |
| History event for a save, an accept or a decline | The caller and the user it acts for, as g8 records every operation |

### 2. The node and its edges

Three collections and one named graph. They go in the schema file a user database is made from, which is `config/schemas/home.yaml` (g13, s47). Step s59 adds them, and the file is applied again to a database that exists.

```yaml
collections:
  - name: saved_workspaces
    type: document
  - name: saved_workspace_embeddings
    type: document
  - name: saved_holds_edges
    type: edge

edge_definitions:
  - name: saved_holds_edges
    from_collections: [saved_workspaces]
    to_collections: [documents, codebase_files, codebase_symbols, home_files, home_folders, notes_nodes, saved_workspaces]
    description: "A saved workspace holds an item."

named_graphs:
  - name: workspace_graph
    edges: [saved_holds_edges]
    description: "Saved workspaces and what each one holds."
```

`relation_order` does not change. The new edges are not trained.

A `saved_workspaces` row:

| Field | Meaning |
| --- | --- |
| `_key` | The workspace's id. One workspace has one node |
| `name`, `purpose` | As saved |
| `notes` | The notes on the workspace itself, oldest first, each with who wrote it |
| `embed_text`, `embed_text_sha256` | The exact text sent to the embedder, and its hash |
| `vector_state` | `stored`, or `absent` with the reason |
| `member_count` | How many edges the node has |
| `not_linked` | Entries that could not become an edge, each with the reason |
| `first_saved_at`, `saved_at` | When |
| `_hades` | g8's stamp: `basis: authored`, `source: workspace`, the proposal, who proposed, for which user, and who committed |

A `saved_holds_edges` row runs from the node to one thing it holds. Its key is made from the workspace id and the entry id. It carries the entry's kind, who added the entry, and the same stamp. For a document or a code file it carries that file's content hash at the save.

### 3. What a save does

A save is a proposal of a new draft kind, `workspace`, on g8's propose and commit path. Either party may propose one. Only the person's credential commits it. The person's Save button is a propose and a commit together.

The draft holds what the proposer saw: the ids of the live entries to write, and the name, purpose and notes as text. The commit writes what the draft holds. An entry added after the draft was made does not ride along.

The commit does this:

1. Checks that each listed entry is still live and that what it points at still exists. One that fails is left out and named in the result.
2. Builds the embed text (part 4). If its hash differs from the node's, it asks the embedder for one vector. This happens before the transaction.
3. In one transaction: writes the node under the workspace's id. Writes one edge for each listed entry. Removes this node's edges that the draft no longer lists. Writes the vector row. Marks the workspace as saved. Closes the proposal. Appends the event.

What each entry becomes:

| Entry | On the node |
| --- | --- |
| Item that points at a document, code file, symbol, mapped file, mapped folder, authored note or saved workspace | One edge to it |
| Item that points at a chunk or a figure | One edge to its document, with the passage or the figure named on the edge. A re-ingest replaces chunk and figure rows |
| Highlight | One edge to its document, with the fields g10 gives the entry (g10 design, 5.3): the offsets, the marked words, the label with its palette's name and version, and the content hash. A highlight on a figure ends at the figure's document |
| Committed note in the `notes` graph | Not saved by itself. It joins the save only when the workspace holds it as an item, and then it is one edge |
| Note on the workspace | Part of the node's text |
| Note on an entry | Copied onto that entry's edge |
| Pin | Not saved. A pin is a message between the two parties |
| Removed entry | Not saved |
| Item that points anywhere else | Not linked. The save result and the node name it, with the reason |

No edge is written between two members. Two documents held by one workspace are two steps apart through its node, and the node says who made that link and when. That is the provenance the sketch asks for.

After a save:

- The workspace stays open and editable. It is still scratch.
- The node is the workspace as last saved. `workspace_list` and `workspace_state` show `saved` and `changed_since_save`.
- A second save rewrites the same node, its edges and its vector in place. No earlier state of a workspace is kept, as none is kept for a file. History records each save and who made it.
- Retract on the last save removes the node, its edges and its vector. The workspace is unsaved again.
- Discard hides the workspace from the list. Its node stays in the graph.
- Delete is refused while the workspace is saved. This is g8's rule for a workspace with a committed proposal.

Later changes:

| Event | What happens |
| --- | --- |
| The workspace changes | The node does not. `changed_since_save` turns true |
| A held file is edited and read again | The edge stays. Its hash is the old one, so the member shows as changed |
| A held file's reading is removed | The edge stays and shows as missing. The next save names it |
| The embedder's model changes | The next save embeds the stored text again |

### 4. What the node embeds

The node embeds its note. The options are compared under "Approaches".

- **The text** is the name, then the purpose, then the notes on the workspace itself, oldest first. The person or the agent writes them with g8's operations.
- **The bound** is the backend's window, read as ingest reads it (`chunking/prechunk.rs:74`). Notes that do not fit are left out whole, newest first, and the node counts them. No note is cut.
- **The call** is one `embed` with task `retrieval.passage`. It returns one vector of 2,048 numbers.
- **Where it is stored:** `saved_workspace_embeddings`, one row keyed `<workspace id>_emb`, with the vector, the model, the task and the hash of the text.
- **Which profile:** `default`. The profile gains two optional fields that name the two collections, as it names the figure collections today (`db/collections.rs:49`). So the only query vector ever compared with a workspace is one made with `retrieval.query`. The `codebase` profile names none.
- **To rebuild:** embed `embed_text` from the node again. Nothing else is needed.
- **A save that changes only the members makes no embed call.** The text hash is the same.
- **When the embedder cannot be reached,** the save still commits. The node says `vector_state: absent` and why. Search does not list it. The next save tries again.

### 5. How a saved workspace shows up

**In search.** `db_query` on the `default` profile returns a third list, `workspaces`, beside `results` and `figures`.

- Each entry gives `workspace_key`, `name`, `purpose`, `member_count`, `saved_at` and `score`.
- `workspace_limit` sets its length. The default is 3, the most is 10, and 0 turns it off.
- `workspaces_state` is `ok`, `off`, `absent`, `unsupported_profile` or `failed`. A failure is reported beside the unchanged passages, as for figures.
- When the keyword blend ran on the passages, it runs on this list too, over the stored text.
- The list is ranked through s32's search, as the passages are, and `workspaces_ranking` says `index` or `exact`. s32 builds no index below 2,000 vectors in a collection. So this list is ranked by the exact scan until a user holds that many saved workspaces.
- On the `codebase` profile the state is `unsupported_profile`. A query there is a `code` vector.

**In the graph view (g11).** A saved workspace is a node of its own kind in `workspace_graph`. From a document, `graph_neighbors` returns the workspaces that hold it. From a workspace node it returns the members. The node's key is the workspace's id, so a screen can open the workspace from the node.

**To an agent over MCP.**

| What | Route |
| --- | --- |
| Find a workspace by meaning | `db_query`, the `workspaces` list |
| List every workspace, saved or not | `workspace_list`, which now shows `saved` and `changed_since_save` |
| Read one node | `db_get` on `saved_workspaces` |
| Read what it holds | `graph_neighbors` or `graph_traverse` on `workspace_graph` |
| Read its vector | `db_get` on `saved_workspace_embeddings` with key `<workspace id>_emb` |
| Read placement suggestions | `workspace_placements` (part 8) |

Text added to the `db_query` description:

> On the `default` profile the result also carries `workspaces`: up to `workspace_limit` saved workspaces (default 3, 0 turns the list off), ranked by the same query vector against the note each workspace was saved with. A hit means the note matched, not the members. An entry gives `workspace_key`, `name`, `purpose`, `member_count`, `saved_at` and `score`. `graph_neighbors` on `workspace_graph` returns what a workspace holds.

The four new collections get rows in the catalog coverage table (`docs/model-operation-vocabulary.md:34`).

### 6. A file dropped into a workspace

The sketch calls the workspace a front door for a new file. The front end does it with tools that exist in g13 and g8. Each call goes through a fixed route of the viewer process, with the person's credential. Step s62 builds the gesture (part 11).

1. The file must be inside the mapped home. A file outside it is refused by name, because g13 maps nothing outside the home.
2. The front end adds a choice for that one file (`home_choose`), uploads it (`home_put`) and starts the read (`home_ingest`).
3. It adds an item entry to the open workspace that points at the mapped file (`workspace_add`). The entry exists before the read ends, because the mapped file and its later document share one key (g13).
4. The read ends with the placement pass, as any read does. The row records the workspace the file was dropped into, and that workspace is not suggested again.

Nothing here is a new backend operation.

### 7. The placement pass

**When.** It is the last phase of an ingest job, after every file of the job is stored. It runs after the index step that s32 adds at the end of a tree ingest (owner's pick `ingest-end`). So the vectors of this job are in the index, and two files of one job can be found near each other. The job result gains a `placement` object with a state: `ok`, `off`, `absent`, `skipped` or `failed`, with the reason. Placement never changes whether the ingest succeeded.

**For which files.** Each document the job stored new or changed. Not code files. Not files it skipped as unchanged.

**What is computed for each document:**

1. **A probe:** the mean of its chunk vectors, read from stored rows. No embedder call.
2. **A near set:** the 40 nearest stored chunk vectors in `embeddings`, through s32's `db::vector_rank::rank`, called with the probe. That search has no filter for one document's chunks. So the pass asks for 40 more rows than the document has chunks, and drops the document's own. The rest are grouped by document, and a document scores as its best chunk. The top 10 above a floor are the near set.
3. **Near documents:** the top 3 of the near set.
4. **Workspaces:** for each saved workspace, `held` is how many of the near set it holds, read from `saved_holds_edges`. `note_score` is the cosine of the probe and the workspace's vector. The best 2 are offered, by `held` and then by `note_score`. One with `held` under 2 and a `note_score` under its floor is not offered.
5. **A folder:** the folder that holds the most of the near set, with the count, beside the document's own folder. This reads g13's map.

A document with an empty near set gets a row that says `nothing_near`. That is a finding too.

Step 2 compares a mean of passage vectors with passage vectors. The `retrieval` adapter was trained for a query against a passage. Part 10 measures whether this is good enough.

`home_ingest` (g13, s49) and `ingest_start` each take `placement: false` to leave the pass out. Each takes `placement_only: true` to place every stored document that has no row, and read no file.

### 8. Suggestions: where they are kept and how they are ruled on

**Where.** `hades_ws_placements`, a fifth workspace collection in the user's one database. The agent account reads it and cannot write it ("Asks of s41"). One row for each document:

| Field | Meaning |
| --- | --- |
| `_key` | The document's key |
| `made_by`, `for_user`, `started_by` | Always `placement`, then the user it ran for, then the credential that started the job |
| `job`, `made_at`, `expires_at` | Which ingest made it, when, and when it goes |
| `content_hash` | The document's hash when it was placed |
| `answered_by` | `index` or `exact`, as s32's search names its two paths |
| `near` | Up to 3 documents: key, title, score, folder |
| `workspaces` | Up to 2 workspaces: key, name, `held`, `note_score`, and `open`, `accepted` or `declined` |
| `folder` | The folder most of its near set sits in, the count, and its own folder |
| `state` | `open`, `ruled` or `nothing_near` |
| `dropped_into` | The workspace, when the file came in by a drop |

So a document gets at most 2 suggestions to rule on. The near documents and the folder are the evidence for them.

**How the person sees them.** `workspace_placements` is a new MCP tool, for the new operation `placements` on `workspace.read`. It is at agent tier, and an agent's entry may call it. It returns a summary for each job: how many documents each workspace was suggested for, how many sit near each folder, and how many have nothing near. It pages through the rows by job, by workspace or by state. The person and the agent read the same thing. On the page the person reads it in the Placements filter of the workspace panel (part 11).

Its description:

> Placement suggestions made after an ingest. For each newly read document: up to 3 near documents, up to 2 saved workspaces, and the folder its near documents sit in, with the scores behind each. Suggestions are held outside the graph and are removed 30 days after they are made. Accepting or declining one is held for the credential that owns the database.

**How the person rules.** `workspace_place` is a new MCP tool, for the new operation `place` on `workspace.decide`. It is at commit tier, so an agent's entry is refused it.

- **Accept** takes a list of document and workspace pairs, at most 500 a call. Each pair adds one item entry to that workspace, recorded as the person's and marked as from placement. The workspace may be the suggested one or any other.
- **Decline** takes a list of pairs, or everything open in one job.

An agent that calls `workspace_place` is refused in g8's words: the operation is held for the credential that owns the database, and this credential is an agent of that user.

An accept writes workspace rows only. The workspace then shows `changed_since_save`, and the edge appears when the person next saves it. So every edge in `workspace_graph` comes from a save.

**If nobody looks.** A suggestion stays open. It never becomes an entry or an edge on its own. It is replaced when its document changes and is read again. It is removed 30 days after it was made, by a TTL index on `expires_at`. It can be made again with `placement_only`. A declined pair is not offered again while its row lives.

### 9. What placement costs

For an ingest of 3,000 documents into a library of M stored chunk vectors:

| | With the index (s32) | With the scan |
| --- | --- | --- |
| GPU | None | None |
| Searches | 3,000, one for each document | One pass for the whole job |
| Read from the database | Each document's own chunk vectors, then 40 hits | Every stored vector once, about 20 KB each as JSON |
| Comparing | In ArangoDB | 3,000 times M in Rust. At M = 100,000 that is 6 x 10^11 multiply-adds, minutes on one core |
| Memory in the job | Small | 3,000 probes, about 25 MB |
| Rows written | 3,000 small rows | The same |
| Limit | None | Not run when `embeddings` holds more than 100,000 vectors |

The ingest itself still embeds each document on the GPU, as today. Placement adds nothing to that.

The pass learns its path from s32's answer for the first document: `index` or `exact`. On `exact` it does its own scan, one pass for the whole job and not one for each document. Past 100,000 vectors a scan fails, as search does today (`dispatch.rs:77`, `db/query.rs:250`). So without the index the pass does not run there, and the job result says `skipped` with that reason.

One document stores one vector for each chunk. So a library of a few thousand long documents can pass that limit, and in real use placement needs s32's index.

### 10. The measure of good placement

**A test corpus made by cutting documents in half.** No hand labels are needed.

1. Take 40 text documents in 4 topic folders of 10. Cut each into a first half and a second half, as two files.
2. Read the 40 first halves. Save 4 workspaces, one for each topic, each holding its 10 first halves and a one-sentence purpose.
3. Read the 40 second halves, and 10 documents from none of the four topics.

The bars I propose:

| Measure | Bar |
| --- | --- |
| The first half of the same document is the top near document | At least 36 of 40 |
| The topic's workspace is the top workspace suggestion | At least 32 of 40 |
| The topic's workspace is one of the 2 suggestions | At least 38 of 40 |
| The folder named is the topic's folder | At least 32 of 40 |
| An outside document gets any workspace suggestion | At most 2 of 10 |
| Rows in every edge collection and in `saved_workspaces`, before and after the pass | The same |
| Embedder calls during the pass | 0 |

The floors of part 7 are set once from this corpus and written down. If the first run shows a bar is wrong, the bar is reset once, before any tuning.

**In real use.** `workspace_placements` reports, for each job and in total, how many suggestions were accepted and how many were declined. That ratio is the measure on the owner's own library.

### 11. What this design adds to the workspace panel

The g10 design owns the one workspace panel, and its step s52 builds it (g10 design, 5.9). This design builds no page. Step s62 adds two controls and one gesture to that panel.

- **A Save control in the panel's head.** It shows `saved` and `changed_since_save` for the open workspace. A click sends `workspace_propose` with a `workspace` draft and then `workspace_commit`, with the person's credential (part 3). A save that an agent proposed is a row under the panel's Proposals filter, like any proposal.
- **A Placements filter.** It is the screen where the person rules on suggestions. It lists the open suggestions from `workspace_placements`, by ingest job and then by suggested workspace, with the near documents and the folder as evidence. It lists every job, whatever workspace is open. One control accepts a whole group and one declines it, and a row can be ruled on alone. Each sends one `workspace_place`. The head of the panel shows the count of open suggestions.
- **The file drop of part 6.** A file dropped on the panel goes through the fixed routes that part names.

Nothing on the page moves because a suggestion arrived. The count changes, and the list is read when the person opens the filter.

### 12. Documents

- `docs/codebase-graph-ontology.md` section 8: saved rows are owned by the save, and ingest never touches them.
- `docs/model-operation-vocabulary.md`: the two tools, the `workspaces` list and four rows in the coverage table.
- `docs/frontend-workspace.md`: the Save control, the Placements filter and the file drop.
- `docs/daemon-protocol.md`: the `placement` object in the ingest result.
- `docs/persephone-embedding-api.md` is not changed. No new call shape is used.
- `CHANGELOG.md`.
- CLAUDE.md describes the profile's fields and what an ingest writes. The owner edits that file. The pull request names the lines that go stale.

## Decided

The owner picked these on the hub on 2026-12-24. The options and what each would cost are in the hub report `2026-12-24-g12-decisions`.

| Decision | Question | Pick |
| --- | --- | --- |
| `g12-placement-writes` | Does first-pass placement put anything into the graph on its own? | `suggest-only`. Placement stores suggestions outside the graph. A file reaches the graph only when the person puts it in a workspace and saves |
| `g12-save-again` | When a saved workspace is changed and saved again, what happens to its node? | `same-node`. One workspace has one node. A new save rewrites it in place and no earlier state is kept |
| `g12-what-embeds` | What text or vectors stand for a saved workspace in search? | `note`. Its name, its purpose and the notes written on the workspace itself, as one vector |

## Calls of mine

Todd has not ruled on these. Each can be changed before the plan is written. Calls 28 to 34 were made when this design was brought in line with the approved g8, g9 and g13 designs, and each is for the owner to check.

1. **A saved workspace has its own collections, declared in the schema file** (approach A).
2. **The names are `saved_workspaces`, `saved_holds_edges`, `saved_workspace_embeddings` and `workspace_graph`.** `workspace_nodes` would read as an authored graph named `workspace` (`dispatch.rs:3722`).
3. **It has its own named graph.** The proxy refuses a new edge definition on a graph that exists.
4. **The agent may propose a save, and the person's Save is a propose and a commit together.** This answers the sketch's open question by the commit rule.
5. **A save writes the entries its draft lists, whoever added them.** The save is the review.
6. **A link to a passage or a figure ends at its document.** A re-ingest replaces chunk and figure rows, and an edge to one would dangle.
7. **Pins are not saved.** They are messages, not content.
8. **The new edges are not trained.** `relation_order` is append-only, so they can be added later and never removed.
9. **Workspaces are their own list in a search, 3 by default.** A hit on a note is a different kind of thing from a passage of a file.
10. **A save with the embedder down still commits.** Refusing would make a save wait on the GPU during a long ingest.
11. **The node keeps the exact embedded text.** The workspace can change after the save, so it cannot be the source for a rebuild.
12. **Placement runs as the last phase of the ingest job,** not as a second job. One status call covers both, and files of one job can be near each other.
13. **Placement covers documents, not code files.** A code file arrives with its analyzer edges, and one project would make thousands of suggestions about files nobody files one at a time. It is the next thing to add.
14. **The probe is the mean of the stored chunk vectors.** It costs no GPU time. If part 10 fails, the next thing to try is several probes for one document.
15. **No second vector with the `text-matching` adapter.** It would double the GPU time of every ingest.
16. **One row for each document, not one g8 proposal for each suggestion.** The owner picked suggestions outside the graph. Which store holds them is my call.
17. **Only saved workspaces are suggested.** A scratch workspace is not in the graph.
18. **An accept adds an entry. The edge comes with the next save.** One door into `workspace_graph`.
19. **Ruling on a placement is the person's.** It writes workspace rows only, so moving the `place` operation to `workspace.write` would open it to the agent.
20. **At most 2 workspaces and 3 near documents for each document.** More is a list nobody rules on.
21. **A folder is evidence, not something to accept.** HADES moves no file, and g8 has no link that ends at a folder.
22. **Suggestions go after 30 days.** They can be made again from stored vectors.
23. **Without the index, placement does not run past 100,000 vectors.** A partial answer would look like a full one.
24. **A dropped file must be inside the mapped home.**
25. **The pass is recorded as `placement`, acting for the user whose job it is.** It is not the person and not an agent, and the row should say so.
26. **The pass runs as the user's own account, inside the ingest job.** The agent account would need write access that every agent would then share.
27. **The agent account gets `ro` by name on the four new collections,** not only through the default for ungranted collections. A named grant can be checked and cannot drift.
28. **Step s62 owns the screen where placements are ruled on.** It is a Placements filter in g10's workspace panel, beside a Save control and the file drop (part 11). No goal owned that screen. g10 owns the panel, and this design adds to it, as g11 does.
29. **The tool names `workspace_placements` and `workspace_place`.** One tool for each operation is the owner's ruling. The spellings are mine.
30. **A committed note joins a save only when the workspace holds it as an item.** g10 leaves a committed note in the `notes` graph, and a save writes what the draft lists.
31. **The `workspaces` list is ranked through s32's search and names its path in `workspaces_ranking`.** Then every ranked list in a search result says how it was ranked.
32. **The pass runs after s32's index step.** Each design had called its own step the last one of an ingest.
33. **This design adds no line to the hook packet.** The count of open suggestions shows in the panel's head. g9 names no owner for such a line.
34. **Step s61 makes sure the dry run of `home_forget` lists the saved workspaces that hold a file.** g13 gives that to s49 once g12's collections exist, and s49 does not wait for them.

## Checks

- **Unit tests,** no server: the embed text builder, with its order, its bound and its left-out notes. Which entry becomes which edge. The placement arithmetic on made-up vectors: the probe, own chunks dropped, the near set, `held`, the floors and `nothing_near`.
- **Isolated ArangoDB tests,** on the logins-on test server from s34:
  - The agent proposes a save. Its commit is refused by HADES and nothing is written. The proposal names the agent and the user it acts for.
  - With the HADES tier check bypassed, ArangoDB refuses the agent account's write to `saved_workspaces`, `saved_holds_edges`, `saved_workspace_embeddings` and `hades_ws_placements`. It lets that account read all four.
  - The person's commit writes one node, one edge for each listed entry and one vector row. An entry added after the draft is not written. The stamp names who proposed, for which user, and who committed.
  - A second save with one entry removed leaves one node and one edge fewer.
  - A save that changes only the members calls the embedder zero times.
  - A save with the embedder stopped commits, and the node says `vector_state: absent`.
  - Retract removes the node, its edges and its vector. Delete of a saved workspace is refused.
  - The placement pass runs as the user's own account, with the embedder stopped. Every edge collection and `saved_workspaces` have the same row counts before and after. Each row it wrote says `placement`, the user and the job.
  - An accept of 3 pairs adds 3 entries and no edge. After the person saves that workspace, 3 edges exist.
  - The agent's `workspace_place` call is refused, and its `workspace_placements` call returns the rows.
  - A search on the `default` profile reports `workspaces_ranking`.
  - The dry run of `home_forget` on a file that a saved workspace holds names that workspace.
- **Catalog tests:** the directive phrase test passes over the new text (`crates/hades-cli/src/commands/mcp_protocol_tests.rs:385`). The coverage table lists the four collections with a route.
- **On the backend host,** with a check user dropped afterwards:
  - Three workspaces are saved with different purposes. A query that rewords one purpose lists that workspace first in `workspaces`.
  - The passages of that query are the same as with `workspace_limit: 0`. The s17 scored run is unchanged.
  - The corpus of part 10 meets its bars.
  - A job that takes `embeddings` past s32's bar of 2,000 vectors ends with suggestion rows that say `answered_by: index`.
- **Browser test,** on fixtures: the Save control saves the open workspace and then shows `saved`. The Placements filter lists two jobs. One click accepts a group, and its rows leave the list. A dropped file shows as an item before its read ends.
- **The real user,** last: after a read of a folder the owner chose, the Placements filter shows the groups. He accepts one group into a workspace and saves it with the Save control. `graph_neighbors` on that workspace's node returns the new members, and a search for the workspace's purpose lists it.

## Build steps

The owner approved this design on the hub on 2026-12-24 at 5:26 PM. The hub holds the four steps as s59 to s62, and each step below carries its id.

Each "Needs" names the hub step it waits on. s39 to s42 are g8's steps, s43 to s46 are g9's, s47 to s50 are g13's, s32 is the vector index, and s52 is g10's panel step.

1. **s59. Save a workspace as a node.** The schema layer, the `workspace` draft kind, the commit that writes and rewrites the node and its edges, retract, and `saved` in `workspace_list` and `workspace_state`. No vector yet.
   Touches: `config/schemas/home.yaml`, g8's workspace module under `crates/hades-core/src/`, `dispatch.rs`, `service.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, the `hades user` module and its grant list from s41 (the three `ro` grants), `deploy/systemd/README.md`, `docs/codebase-graph-ontology.md`, `docs/model-operation-vocabulary.md`, `CHANGELOG.md`.
   Needs: s40, for propose, commit and retract. s41, for the agent account and its grant list. s47, for `config/schemas/home.yaml` and the map collections the edge definition names.
   Check: the agent's commit of a save is refused. The person's commit writes one node and one edge for each listed entry, each stamped with who proposed, for which user, and who committed. `graph_neighbors` on `workspace_graph` returns them. A second save with one entry removed leaves one node and one edge fewer. Retract removes all of it. With the tier check bypassed, ArangoDB refuses the agent account's write to each of the three collections.
2. **s60. The node's vector and the search list.** The embed text, the vector row, the two profile fields, the `workspaces` list with `workspaces_ranking`, and its tool text.
   Touches: `crates/hades-core/src/db/collections.rs`, `dispatch.rs`, s32's search function, the workspace module, `mcp_server.rs`, `mcp_protocol_tests.rs`, the schema file, `docs/model-operation-vocabulary.md`, `CHANGELOG.md`.
   Needs: s59. s32, for the search function that ranks the list.
   Check: on the backend host, a query that rewords one of three purposes lists that workspace first. The passages are the same as with the list off, and the s17 scored run is unchanged. A save that changes only the members makes no embed call.
3. **s61. The placement pass.** The probe, the near set, the suggestions, `hades_ws_placements`, the tool `workspace_placements`, the `placement` object in the ingest result, the two `placement` arguments on `home_ingest` and `ingest_start`, and the saved workspaces in the dry run of `home_forget`.
   Touches: a new placement module under `crates/hades-core/src/`, `crates/hades-cli/src/commands/ingest.rs`, s32's search function, the `home_ingest` and `home_forget` handlers from s49, `dispatch.rs`, `mcp_server.rs`, the `hades user` module and its grant list (making `hades_ws_placements` and its `ro` grant), a new `scripts/check_placement.py` modeled on `scripts/check_retrieval_eval.py`, `docs/daemon-protocol.md`, `CHANGELOG.md`.
   Needs: s60. s32, for the index and its step at the end of an ingest. s49, for `home_ingest`, `home_forget` and a document that holds its file's map key.
   Check: the pass runs as the user's account with the embedder stopped and changes no edge collection. Each row names `placement`, the user and the job. With the tier check bypassed, ArangoDB refuses the agent account's write to `hades_ws_placements`. The corpus of part 10 meets its bars on the backend host.
4. **s62. Ruling in bulk on the page, and the real library.** The tool `workspace_place`, the accepted and declined counts, the 30-day removal, and the Save control, the Placements filter and the file drop in g10's workspace panel (part 11). Then the deployment, and the first use on the owner's database.
   Touches: the placement module, `dispatch.rs`, `service.rs`, `mcp_server.rs`, `crates/hades-frontend/src/` (the fixed routes) and `web/` (the two additions to g10's panel), `scripts/check_placement.py`, the deployment and its runbook, `deploy/systemd/README.md`, `docs/frontend-workspace.md`, `CHANGELOG.md`.
   Needs: s61. s52, the g10 step that builds the workspace panel. For the deploy: s42, s46 and s50, so that the laptop holds its agent credential, its front end and a database with a map and readings.
   Check: the browser test passes. An accept of one group in one call adds its entries, and the next save adds the edges. An agent's `workspace_place` call is refused. Then the last item of "Checks".

No step of g10 or g11 waits on a step here.

## Needs from g8, and where each is built

The approved g8 design answers each need by its number here (its part "What later goals ask of the workspace operations"). "Theirs to add" means a step of this design builds it, inside g8's workspace module.

| Need | g8's answer | Built in |
| --- | --- | --- |
| 1. A third draft kind, `workspace`, on propose, revise, commit, decline and retract. Its draft holds entry ids and text. It has no `graph`, `from` or `to` | Theirs to add | s59 |
| 2. A commit that writes outside an authored graph: into `saved_workspaces`, `saved_holds_edges` and `saved_workspace_embeddings` | Theirs to add. A new kind names the collections its commit writes | s59, and s60 for the vector row |
| 3. A commit that rewrites. The node's key comes from the workspace id and not from the proposal id. A second save replaces rows and removes edges | Theirs to add | s59 |
| 4. One embedder call inside a commit, before its transaction | Theirs to add. A kind may prepare outside the transaction | s60 |
| 5. Retract of a save removes the node, its edges and its vector. Retract of any save but the last is refused, because a later save replaced it | Theirs to add. Retract is written for each kind and checks the stamp | s59 |
| 6. A `saved` mark on the workspace row: the node, when, who, the entry ids and the text hash. `workspace_list` and `workspace_state` show `saved` and `changed_since_save` | Theirs to add. s39 keeps the number of the workspace's last event on that row, and "changed since" compares it | s59 |
| 7. Two more operations: `placements` on `workspace.read` and `place` on `workspace.decide` | Theirs to add | s61 and s62 |
| 8. A fifth workspace collection, `hades_ws_placements`, and three saved workspace collections, all read-only for the agent account | Theirs to add. A named `ro` grant sits beside the `*` grant with no change to g8's part 9 | s59 and s61 ("Asks of s41") |
| 9. A third kind of caller beside the person and the agent: the system pass, recorded as `placement` with the user it ran for | Theirs to add. The role is plain text, and only HADES code builds a caller | s61 |
| 10. The stamp and each history event name the user that a caller acts for. This design copies that field onto the node, its edges and each suggestion row | In g8 | s39 for events and entries, s40 for the stamp |
| 11. An entry can record where it came from, such as `placement` or `drop`, as a label | Theirs to add | s62 |
| 12. The notes on the workspace itself can be read as an ordered list with their authors | In g8 | s39 |
| 13. A limit on live entries in one workspace, so that a save fits in one transaction | In g8: 5,000 live entries | s39 |
| 14. After a save is retracted, delete of that workspace is allowed again | In g8 | s40 |

## Tools this design adds

The owner's ruling is one MCP tool for each operation, with flat arguments. g12 adds two tools and removes none.

| Tool | Command and operation | Tier | An agent's entry | Step |
| --- | --- | --- | --- | --- |
| `workspace_placements` | `workspace.read`, `placements` | agent | may call it | s61 |
| `workspace_place` | `workspace.decide`, `place` | commit | is refused by tier | s62 |

These tools gain arguments or fields and stay one tool each: `db_query` (the `workspaces` list), `workspace_propose`, `workspace_revise`, `workspace_commit`, `workspace_decline` and `workspace_retract` (the `workspace` draft kind), `workspace_list` and `workspace_state` (`saved` and `changed_since_save`), `home_ingest` and `ingest_start` (`placement` and `placement_only`), and `home_forget` (its dry run). No name here is used by g8, g9, g10, g11 or g13.

## Asks of s41

s41 sets the agent account's grants. This design adds four collections, and the agent account only reads them.

| Collection | Grant for the agent account | Why | Step |
| --- | --- | --- | --- |
| `saved_workspaces`, `saved_holds_edges`, `saved_workspace_embeddings` | `ro`, by name on each | They are graph. Only a save writes them, a save is a commit, and only the person commits. An agent reads them to search and to follow edges | s59 |
| `hades_ws_placements` | `ro`, by name | Only the pass and the person's `workspace_place` write it. An agent reads suggestions and rules on none. This differs from g8's four workspace collections, which the agent account writes | s61 |

Under g8's grants a collection with no grant of its own is already `ro` for the agent account. This design still sets `ro` by name on all four. Then a later change to that default cannot open them, and `hades user list` marks a grant that differs. Each step adds its lines to the list in the code that g8's part 9 names. The one `hades user` command then makes `hades_ws_placements`, with its TTL index on `expires_at`, and sets the grants. `transfer` moves them with the database.

## Needs from s32

The s32 design answers each. It was read on the branch of its build.

| Need | The s32 design's answer |
| --- | --- |
| 1. A search that a job can call with a stored vector and a profile, not only `db_query` with text. It returns the nearest chunk rows with their parent keys and cosine scores | Yes. `db::vector_rank::rank` takes a query vector, a source collection and a limit |
| 2. It says whether the index or the scan answered, and whether a scan stopped at the row limit | It says `index` or `exact`, with a reason. A scan never stops at the limit. Above 100,000 vectors it fails (s32 design, 5.4) |
| 3. A way to leave out one document's own chunks | No filter. The pass asks for more rows and drops its own (part 7) |
| 4. Scores from the index and from the scan that can share one floor | Yes. Rows from either path come back with their vectors and are scored the same way (5.4) |
| 5. Vectors stored by a job can be found through the index as soon as the job has stored them | Yes. ArangoDB puts each new row into the index (5.6). A tree ingest builds or rebuilds the index as its last step (5.1, `ingest-end`), and the pass runs after that step |
| 6. Thousands of searches in a row from one job do not hold interactive searches out | Not answered. The pass makes one search at a time. See "Not verified" |

## Assumes from other goals

- **g8 (s39 to s42).** Its answers in "Needs from g8, and where each is built". Also its `agent_of` entries, its two tiers, its agent account and that account's grants, its `notes` graph, and its rule that delete is refused for a workspace with a committed proposal.
- **g9 (s43 to s46).** The front end holds the person's credential and Claude Code holds an agent's. They are two client entries joined by `agent_of`, each with a certificate and a token. Save and `workspace_place` are calls from the front end, through fixed routes of the viewer process. g9's review list shows an agent's proposed save like any proposal.
- **g10.** A highlight entry carries its offsets, its marked words, its label with the palette's name and version, and the document's content hash (g10 design, 5.3). The save copies the fields an entry holds, so step s59 does not wait for g10's highlight step. A committed note sits in the `notes` graph. g10 owns the workspace panel, and its step s52 builds it.
- **g11.** The graph view draws `saved_workspaces` as a kind of node and reads `workspace_graph` with `graph_neighbors`. Its overview counts this graph. `saved_workspace_embeddings` is never a group on its map. A click on a workspace node can open the workspace of the same id. "Collect" is `workspace_add`. g8's decide code marks g11's summary as old after a save, with no call from this design.
- **g13 (s47 to s50).** A document read from a mapped file has the file's key. A mapped file row names its folder. `home_ingest` runs the same child process as `ingest_start`, so the pass rides on both. The user database is made from `config/schemas/home.yaml`. Step s59 waits on s47 and step s61 on s49, so the map is there when each is built.
- **s32.** Its answers in "Needs from s32".
- **g14 (s33).** A backup takes the new collections with the database.
- **g7 (s35).** `hades user` can apply the schema file again to a user database that exists, as g13 also assumes.

## Not verified

- **`Bastion/graph-methodology.md` is not in the repository.** It is not at main `60b5c6a` and git history holds no such path. CLAUDE.md line 317 and the README point at it. I could not read how it says new material is to be placed or what evidence an edge needs. The evidence rule used here is g8's stamp and section 8 of `docs/codebase-graph-ontology.md`.
- I ran no build, no test, no database, no embedder and no service. Every claim about the code comes from reading it at main `60b5c6a`.
- The approved designs, as read when this draft was brought in line with them: g8 at `2cfb94a`, g9 at `1cba4ca`, g13 at `3769890`. The s32 design and plan were read on the branch of its build, which is not merged. The g10 and g11 designs are drafts, brought in line at the same time.
- The owner's picks of 2026-12-24 on the other goals reached me through the controller of this design work. I did not read them on the hub.
- The grant rules are g8's, taken from the ArangoDB 3.12 manual. Nothing was run to confirm that ArangoDB refuses a write from an account with `ro` on a collection, inside a stream transaction or outside one. g8 lists the same gap.
- Every cost in part 9 is arithmetic. The time of one short embed call, of one index search and of one scan pass was not measured. The 20 KB for a stored vector is an estimate from 2,048 numbers as JSON.
- Whether a mean of passage vectors compared with passage vectors separates topics well. Part 10 is the test.
- The bars in part 10 and the floors in part 7 are proposals. No number here comes from a run.
- That ArangoDB 3.12 accepts a TTL index through the read-write proxy. The proxy document passes index creation. The TTL kind was not tried.
- Whether graph creation accepts an end collection that does not exist yet, and whether `kg_create` then accepts an empty `notes_nodes` that the schema file made. I read the second at `dispatch.rs:3834`.
- Whether a traversal of `workspace_graph` returns an end that sits in a collection the edge definition does not list.
- Whether an edge to a `codebase_symbols` row outlives a re-ingest of its file.
- The largest `limit` that s32's `rank` takes. It bounds how far past its own chunks a long document can ask.
- Whether thousands of searches in a row from one job hold interactive searches out. The s32 design does not say.
- That s32's search can rank `saved_workspace_embeddings`. Its plan names a source by collection, and I did not read how a profile adds one.
- Whether the mapper can add the row of one new file without a full walk. Part 6 needs the dropped file's row before the choice.
- The two additions to g10's panel in part 11. The panel is designed and not built, and nothing here was drawn.

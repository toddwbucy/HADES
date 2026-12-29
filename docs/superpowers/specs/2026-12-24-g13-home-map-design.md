# Design: the home folder is the map of a user's database (g13)

A small mapper in the front end walks the user's home folder. It writes one node for each folder and each file into the user's own database. Nothing is ingested until the user chooses it. A chosen file is uploaded to that user's own folder on the backend, and the ingest that exists today reads it there. A file has one identity whether it is only mapped or also ingested, and it keeps that identity when it moves.

## Why, and why now

g7 gives each install a private, empty database. Nothing can fill it from the user's machine. An ingest started over MCP reads a path on the backend's own disk, and the laptop's files are not on that disk. The owner wants the home folder to be the backbone of the database. This design says how the map is made, how a chosen file gets read, and how the laptop's first database is built.

## Already decided

- The home folder is mapped, and the map is the backbone of the user's database. "map everything, ingest by choice" (owner, 2026-12-22).
- Each front end install keeps its own database. No sync between machines and no kept versions (hub choice c-my17ksnu).
- The front end runs in the user's environment. The backend runs elsewhere and reads only folders on its own host.
- The laptop gets a brand-new database built from its home folder, with selected folders ingested. `Conveyance_KG` is not touched.
- Proposed by the planner and not overruled: a folder is a link to a file and not part of the file's key. A reading is stamped with the file's content hash. After a reset or a move to a new machine the home is mapped again and readings reattach by hash.
- Scale, measured on the laptop on 2026-12-22: about 976,000 files in the home folder. About 41,600 of them are outside hidden folders, caches and build output, in 25 top-level folders.

## Goals

- One front end command maps the home folder into the user's database. A second run sends only what changed.
- Every mapped folder and file is a node that an agent or a screen can read over MCP.
- The user chooses folders, files or patterns to ingest. Only a chosen file has its content sent.
- A mapped file and its reading are one thing. A move or a rename changes no reading, no chunk key and no vector.
- A changed file shows as drifted until it is read again. A deleted file's reading is kept and marked.
- Each user ingests only from its own folder on the backend. This closes the limit g7 carried here (g7 design, "Calls of mine", number 8).
- The laptop's database is built from its home folder, with the folders the owner chooses.

## Non-goals

- Sync between machines, kept versions, or writing anything back into the user's files.
- Screens that show the map (g11). Section 10 lists the data they need.
- Workspace data and the propose and commit rule (g8). The front end on MCP, client certificates and hooks (g9). Vector-index search and backups (g14).
- A watcher that maps changes as they happen.
- Mapping anything outside the home folder.
- Extraction or code analysis on the user's machine.

## Anti-goals

- File content that leaves the machine without a choice by the user.
- A name from inside a closed folder reaching the backend.
- A path inside a request deciding what the backend reads or writes.
- A move that orphans a reading, or re-embeds a file whose bytes did not change.
- Two files that end up as one row, or one file that ends up as two.
- A choice or a reading carried to an unrelated file by a wrong move match.
- One user reading another user's uploaded files.

## What exists today

A bare file name below is in `crates/hades-core/src` or `crates/hades-cli/src/commands`.

- **Ingest reads the backend's disk.** `ingest_start` takes a path "on the daemon's filesystem" (`dispatch.rs:535`). The path must sit inside an endpoint-wide list of folders (`service.rs:94`, `service.rs:176`, `service.rs:477`). Every `provision` client gets the endpoint's whole policy, so all of them share that list (`mcp_clients.rs:216`).
- **Pictures are read back from the source file.** The database keeps a pointer and never the pixels (`figures.rs:3`). `db_figure` opens the file again inside the attach folders, which default to the ingest folders (`service.rs:66`).
- **The extractor takes a path or bytes.** `ExtractRequest.content` carries bytes (`proto/persephone/extraction/extraction.proto:53`), up to 8 MiB (`hades-extractor/src/service.rs:55`). Tree ingest uses paths.
- **A document's key is its path under the ingest root,** with the extension dropped and dots and slashes turned into underscores (`ingest.rs:1006`, `db/keys.rs:25`). The row holds `source_path`, `source_rel` and `content_hash` (`ingest.rs:890`).
- **Two trees can overwrite each other.** A file with the same relative path in two ingest roots gets the same key and the same `source_rel`. The check at `ingest.rs:827` then sees one document, and the second replaces the first. I read this in the code and did not run it.
- **A code file's key is a hash of the ingest root path and the relative path** (`db/keys.rs:103`, `codebase_ingest.rs:231`). The row holds `ingest_root`, `path` and `content_hash` (`codebase_ingest.rs:1831`). A new root path means new keys (`db/keys.rs:101`).
- **One walker serves both ingests.** It honors `.gitignore`, `.ignore` and `.hadesignore`, skips hidden entries and the six folder names in `SKIP_DIRS`, and does not follow links (`ingest_routing/discovery.rs:14`, `discovery.rs:123`). `route_for` sorts each file into code, document or unrouted by its extension (`ingest_routing.rs:71`).
- **Schema is a YAML file applied to a database** (`config/schemas/codebase.yaml`, `docs/declarative-schema.md` section 4). A `lookup_fields` entry makes a field readable through `db_lookup` (`schema_apply.rs:586`). No MCP operation applies a schema file (`mcp_server.rs:1388`).
- **Agents can already read any collection.** `db_get`, `db_lookup` and `db_count` accept any collection name. `db_list` accepts only a profile (`docs/model-operation-vocabulary.md:36`). `graph_neighbors` and `graph_traverse` walk a named graph.
- **The front end is `hades-viewer`,** with two modes, `dump` and `serve` (`hades-frontend/src/main.rs:35`). It shells out to `hades` and uses the daemon's Unix socket (`hades-frontend/src/reading.rs:11`), so it runs on the backend host until g9. The crate depends on `hades-core` (`hades-frontend/Cargo.toml:15`). The workspace has no MCP client: `rmcp` is built with server features only (`Cargo.toml:62`).
- **MCP sizes.** A request is at most 16 MiB and a response at most 2 MiB (`mcp_server.rs:67`, `mcp_server.rs:78`). A request body must arrive within 15 seconds, and a request has 60 seconds to answer (`mcp_server.rs:1879`, `mcp_server.rs:65`). The daemon runs at most two ingest jobs at once (`ingest_jobs.rs:66`).
- **Removal.** `db.purge` deletes a document or a code file with what hangs on it. It is admin tier and not on MCP (`dispatch.rs:1201`, `dispatch.rs:2722`).

## Approaches: how a chosen file's content reaches the backend

The extractor and the embedder run on the backend host. The file is on the user's machine. There are four real ways to bring them together.

| | A. Upload, keep a copy | B. Upload, keep nothing | C. Mount on the backend | D. Extract on the user's machine |
| --- | --- | --- | --- | --- |
| Content that leaves | Chosen files | Chosen files | Whatever the backend reads | Text and picture crops of chosen files |
| At rest on the backend | One copy of each chosen file, plus text and vectors | Text and vectors | Text and vectors | Text and vectors |
| Bytes on the wire | Each chosen file once, plus a third for base64 | The same, and again for every re-read | Each file as it is read | Text only |
| New MCP operations | Upload. Ingest the chosen set. | One upload that feeds ingest directly | None for content | A new ingest that takes extracted text |
| What it gives up | Backend disk. A copy at rest. | Figures cannot be opened. Code gets no cross-file analysis. Files over 8 MiB need new extractor work. A re-read needs the user's machine. | The choice no longer limits what the backend can read. The user's machine must serve files and stay online. Setup differs for each environment. | The laptop stops being front end only. The extractor, its models and the code analyzers run on every user's machine. |

The GPU does the same work in all four. It embeds each passage once. The map itself costs no GPU time.

All four need the same map operations (sections 1 to 3). They differ only in sections 5 and 7.

**The owner picked A** on 2026-12-24. It reuses the whole ingest as it is: extraction by path, code analysis over a tree, figures opened from the source file, and a re-read after an extractor or model change with the laptop switched off. Its new part is small: a folder for each user and one upload operation. That folder also gives each user its own ingest folder, which g7 left open.

A and C meet at one seam: a folder on the backend that holds one user's files, laid out like the home folder. A fills it by upload. An operator whose users keep their homes on a file server could fill it with a mount instead. This design builds A and leaves that door open.

The copy in A is not sync. It goes one way, it holds only chosen files, it is never served back as files, and deleting it loses nothing the laptop does not have. It is still a copy of the owner's files on another host. That is why the choice was the owner's (see "Decided").

## Design

### 1. The mapper

**Where it lives.** A new mode of the front end binary: `hades-viewer map`. It runs one pass over the home folder and exits. A flag can name another root, which the checks use. Three places were possible:

- **A mode of `hades-viewer`.** One install, one binary, one credential. This is the owner's rule for the front end (2026-12-23). **Picked.**
- **A mode of `hades`.** That is the backend's CLI. Putting it on the laptop breaks "front end only".
- **Its own binary.** It could ship without the viewer, but it adds a second program and a second place for the credential.

The mapper is the first part of the front end that speaks MCP. It needs a small MCP client in the `hades-frontend` crate. See "Assumes from other goals".

**What it records.** It reads folder entries and file metadata. It opens no file during a map pass.

| Field | On | Meaning |
| --- | --- | --- |
| `_key` | both | A random id in hex, made by the mapper. It holds no path. The home folder itself has the key `root`. |
| `parent`, `name` | both | The key of the folder that holds it, and its name there. The two are the row's place. No row holds a full path. |
| `entry` | both | The parent's key, a slash and the name, as one text. The backend writes it on a present row, so one indexed read finds a row by its folder and name. The mapper never sends it. |
| `dev`, `ino`, `btime` | both | Device, inode and birth time. They prove a move on one machine. |
| `first_seen`, `gone_at`, `present` | both | When the mapper first saw it, and when it found it missing. |
| `closed` | folder | Why the mapper did not look inside. Absent for an open folder. |
| `repo` | folder | True when the folder holds a `.git` entry. |
| `size`, `mtime`, `ext` | file | Size, modification time, extension. |
| `route` | file | `code`, `document` or `unrouted`. The backend stamps it from `ext` with its own `route_for`, so the map says what this backend can read. |
| `content_hash`, `hashed_size`, `hashed_mtime` | file | SHA-256 of the bytes, and the size and time when it was taken. Absent until the file is hashed. |

**Keys.** A key is 32 lowercase hex characters, from 16 random bytes that the mapper draws. The home folder itself has the key `root`. A key is not made from the name or the path, and it is not a hash of either. So it is a legal ArangoDB key for every name. A space, an `&`, a letter outside ASCII or a name of three dots changes nothing. No rule reads the spelling, so no two spellings can meet in one key. The backend refuses an `add` whose key is already in the map under another parent or name. It also refuses a second present node at one parent and name. A key is stable because the database keeps it. Each run reads the stored map and matches it to the walk, and a matched node keeps its key. The name is stored whole, as a value.

**What it skips by default.** The same things the ingest walker skips: hidden names, the folder names in `SKIP_DIRS`, and anything an ignore file matches. It also stops at another file system mounted inside the home. A skipped folder becomes one closed node with its name and the reason. Nothing inside it is read or sent. A skipped file is not recorded. A link is recorded as a link and never followed.

**How the user changes that.** One settings file on the user's own machine. It can open a hidden folder to the map, close any folder, or mark a folder private. A private folder is not recorded at all, not even its name. `.hadesignore` files inside a tree keep working. The settings stay on the machine because they decide what leaves it.

**When it runs.** On request, and once when the front end starts. A timer is the environment's choice. The runbook gives one example line.

**How it finds what changed.** It is stateless. Each run walks the home, pages the stored map down from the backend, and compares the two. A row's place is its folder and its name. So the comparison goes from the home folder down, one folder at a time, and builds no path.

1. Same folder, name and kind in both: the same node. A different size or time is a `change`.
2. A place that emptied and a place that filled, with the same device, inode and birth time: a `move`. Where the file system gives no birth time, a file must also match in size and time, and a folder is never matched. A doubtful match is treated as a delete and an add, because a wrong match would carry a choice or a reading to an unrelated file.
3. A new place with the same size as a missing file that has a reading: the mapper hashes the new file. An equal hash makes it the same node, so the reading reattaches. This is what a new machine relies on when a file's place changed.
4. Anything left on disk is an `add`. Anything left in the stored map is `gone`.

The mapper sends the result as batches of operations. A `move` of a folder is one operation, and it covers everything below it. Each batch names the map revision the run read, and the backend refuses a batch made against an older one. So two runs cannot interleave.

**When a file is hashed.** Never during a plain map pass. A file is hashed when it is uploaded, and again only when its size or time no longer match the stored stamp. Step 3 above is the one other case.

**What it costs.** On the laptop, a metadata walk of the system folder read 354,649 files in 0.8 seconds on a first run and 0.2 seconds on a second. One core hashed 244 MB in 0.07 seconds with the file in memory. So the walk of 41,600 files is short, and hashing is bound by disk reads and the upload, not by the processor. The first map sends about 10 MB in about 20 calls, at roughly 200 bytes a file. A later run pages down about the same amount and sends only changes. With every skip turned off the map would hold 976,000 files and about 200 MB. The cold-cache walk and the home's total bytes are not measured (see "Not verified").

### 2. The map in the database

A new schema file, `config/schemas/home.yaml`. It carries the code and document layer of `codebase.yaml` and adds:

```yaml
collections:
  - name: home_folders
    type: document
    lookup_fields: [entry, parent]
  - name: home_files
    type: document
    lookup_fields: [entry, parent, content_hash, state]
  - name: home_choices
    type: document
    lookup_fields: [node]
  - name: home_contains_edges
    type: edge
  - name: home_reading_edges
    type: edge

edge_definitions:
  - name: home_contains_edges
    from_collections: [home_folders]
    to_collections: [home_folders, home_files]
    description: "A folder holds a folder or a file."
  - name: home_reading_edges
    from_collections: [home_files]
    to_collections: [documents, codebase_files]
    description: "A mapped file was read into this document or code file."

named_graphs:
  - name: home_map
    edges: [home_contains_edges, home_reading_edges]
    description: "The home folder, its files, and what was read from them."
```

`relation_order` stays as in `codebase.yaml`. The map edges are not trained. They are edge definitions in the named graph `home_map`, and that is what makes the map a graph. `graph_traverse` and `graph_neighbors` run one function, `db_graph_traverse` (`dispatch.rs:3441`). It walks the named graph a call gives it (`dispatch.rs:3476`) and never reads `relation_order`. The graph loader scans only the relations in that list (`graph/loader.rs:98`), so a training load holds no map node. Whether training learns from the folder tree was the owner's choice, and the pick is `not-yet` (see "Decided").

Ownership follows the rule in `docs/codebase-graph-ontology.md` section 8. The mapper owns `home_folders`, `home_files` and `home_contains_edges`: the home folder is the truth and each run brings them in step. The user owns `home_choices`: the database is the truth. Ingest owns `home_reading_edges`.

One handler writes a node and its containing edge from the same record, so `parent`, `entry` and the edge cannot disagree. It refuses a name that is empty, is `.` or `..`, or holds a slash or a null byte. A gone row keeps its `parent` and `name` as its last place and holds no `entry`. So its place is free, and a new file or folder of that name is never refused because of it.

**No row holds a full path.** A row holds its folder's key and its own name, the way a directory entry does. The table says who needs a path and how each one gets it.

| Who | How | Cost |
| --- | --- | --- |
| The mapper's comparison | It needs none. It matches by folder and name, from the home folder down. | Nothing on the backend. It asks for pages without paths. |
| A row in a `home_list` page | The backend makes the path as it reads the page. One query walks up the containing edges from each folder that holds a row of the page. | One walk for a page from one folder. A page of 2,000 rows from 2,000 folders, each ten deep, is 20,000 edge steps in one query. |
| `home_list` by a path | One indexed read on `entry` for each part of the path, from the home folder down. | Ten reads for a path ten deep, whatever the page holds. |
| `home_list` below a folder | A traversal outward from the folder over `home_contains_edges`. | Each page walks the rows below that folder. The cost follows the size of the subtree. |
| g10's viewer, to open a file from its key | The same walk up, for one file. | One walk. |
| `db_figure` and a search hit, for a document read from a mapped file (build step 3) | The document's key is the file's key. The backend makes the path from the map when it needs one. It does not use a path kept on the document row, which says only where the file was when it was read. | One walk for each figure or hit. |
| The stored copies on the backend (build step 2) | They sit under their home path on disk. | A folder move is one rename of one directory. |
| g11 and g12 | They read `parent` and `name`. Neither asks for a stored path. | Nothing. |

Two operations carry the map. Both exist only for a client that holds its own database (g7).

- `home_list` pages the stored map, whole or below one folder. It takes a folder by key or by path. Each row comes with its path below the home folder, made when the page is read. It can filter by part of a name, by extension, by state and by a date range. Agent tier, read only.
- `home_apply` takes a batch of `add`, `move`, `change`, `gone` and `back`. Provisioning tier, own database only.

A map write runs as the person's own ArangoDB account. An agent's entry holds the read tier, so HADES refuses it `home_apply`. The agent account holds read-only rights on the map collections, so ArangoDB refuses the same write (g8). An agent's entry can call `home_list`.

An agent also reads the map with tools it has today: `db_lookup` on `home_files` by `parent` or `entry`, `db_get`, and `graph_neighbors` or `graph_traverse` on `home_map`. Those return stored rows, and a stored row holds no path. `home_list` is the call that gives a path and takes one. `db_lookup` returns at most 1,000 rows, so `home_list` is also the route for a large folder.

### 3. One file, one identity

"Mapped" and "mapped and ingested" are the same node. The second has a reading edge.

- **Documents.** A document read from a mapped file takes the file's key as its own key. `home_files/K` and `documents/K` are the same file seen twice. Chunk, embedding and figure keys follow from `K` as they do today. The single-file path already accepts a given id (`ingest.rs:773`), and a hex key passes through `normalize_document_key` unchanged.
  The path rule of today's document pipeline cannot key every file. `normalize_document_key` changes only dots, slashes and a version suffix (`db/keys.rs:25`). A name with a space, an `&` or a letter outside ASCII then gives a key that ArangoDB refuses, and that file is not ingested. A file read through the map does not meet that rule, because a given id wins over the path (`ingest.rs:1007`) and the id is the map key. So step 3 makes such a file ingestible. A tree ingest gives one id to its whole run today (`ingest.rs:626`), so step 3 passes each file its own key.
- **Code.** A code file row keeps today's key shape. Its namespace is the key of the file's code root folder, not a path on the backend. The code root is the nearest folder above the file marked `repo`. With none, it is the folder the choice was made on. It is recorded at the first read and kept. So neither the backend's storage layout nor a renamed project changes a code key.
- **The edge** runs from `home_files/K` to the document or code row. It carries the hash of the bytes that were read, and the time. No edge means not ingested.

Keys with no path in them also end the overwrite between two trees described under "What exists today".

`state` on a file is kept by the handlers that write the fields behind it:

| State | Meaning |
| --- | --- |
| `mapped` | No reading. |
| `current` | The reading's hash is the file's hash, and the file's size and time match the stamp. |
| `drifted` | The file changed after it was read. |
| `gone` | The file is no longer in the home. Its reading is kept. |

### 4. When a file changes

| Event | The map | The reading |
| --- | --- | --- |
| File renamed or moved | Same key. `parent`, `name`, `entry` and the edge change. | A document is untouched and nothing is embedded. A code file moved inside its project is read again at its new place, as today, because its imports changed. |
| Folder renamed or moved | Same key. Its own row and its own edge change. No row below it is written. | Untouched, for documents and for a whole project. |
| File edited | `size` and `mtime` change. | Kept, stamped with the old hash. The state is `drifted`. The next read replaces it in place. No old version is kept. |
| File deleted, never read | Node removed. | None. |
| File deleted, with a reading | Node kept, `present` false, state `gone`. | Kept until the user removes it (section 6). |
| File copied | A new node. | None. A copy is a new file. |
| Reset or new machine | The walk is matched to the stored map by place, then by hash. | Reattached. Nothing is embedded for a file whose bytes are the same. |

**The move rule.** A move or a rename writes one row and one edge, whatever is below, so a folder of any size moves in one operation and no size is refused. Every row below keeps its key, and its path follows from its folder the next time it is read, so no row is left with an old place. A run that is cut short leaves whole batches behind it, and the next run reads the stored map and sends the rest.

`codebase drift` reads `ingest_root` as a path (`codebase_ingest.rs:1155`). For rows made through the map that field holds a folder key, so drift does not apply to them. The map does that job.

### 5. The user's own folder on the backend

The daemon gets one new setting, `--mcp-user-files-dir`. Each user with an account gets `<that dir>/<database>/home/`, named for its one database. The name comes from the client entry. No request can name it. Named this way, the folder stays with the database through a `hades user transfer`.

- For a client with an account, that folder is its only ingest folder and its only attach folder. The endpoint-wide `--mcp-ingest-root` and `--mcp-attach-root` lists add nothing for it. This is the same move g7 made for databases.
- `ingest_start` by path is refused for such a client, because a file read by path gets a key made from its path and the same file read through the map gets its map key, so one file would be stored twice. The chosen set is the only way in (section 7).
- Files sit there under their home path. That is what lets a code analyzer see a project as a tree.

**`home_put` uploads one file.** Provisioning tier. It runs as the person's account, and an agent's entry is refused it.

- The request names a file key, the SHA-256 and the size. It never names a path. The backend takes the place from the map.
- The file must be mapped, present and chosen. So the folder holds chosen files only.
- A first call with no bytes asks whether the backend already holds that hash for this user. If it does, the backend copies it into place and nothing is sent. This covers a moved file and a touched file.
- Bytes go in parts of at most 8 MiB, base64 inside the 16 MiB request limit. A 20 MB file is three parts and about 27 MB on the wire. A part must arrive within the 15-second body limit, so the front end sends smaller parts on a slow link.
- The file appears in the folder only when the whole of it hashes to the named value. The backend then stamps `content_hash` on the node.
- The operator sets a size limit for one file and for one user's folder. An upload past either is refused by name.

A `move` in `home_apply` renames the stored copy in the same handler. For a folder that is one rename of one directory. If that fails, the copy is only missing, and the next plan asks for it again.

The wall between two users' folders is the daemon's check, as the wall between ingest folders is today. One daemon account can read every user's folder. g7 accepted the same limit for passwords (g7 design, approach A).

### 6. Choosing

A choice is a row in `home_choices`: a folder or file key, `include` or `exclude`, and an optional list of patterns such as `*.pdf`. A file follows the nearest choice at or above it. With none, it is not chosen. A choice names a key, so it follows a renamed folder.

- **By folder:** include a folder. **By file:** include one file. **By rule:** include a folder with patterns, or exclude a folder or pattern below an include.
- `home_choose` sets and removes choices. Provisioning tier, own database only. The front end gets `hades-viewer map choose`.

A change of mind works both ways.

- **Not chosen, then chosen.** Add an include. The next read uploads and ingests the files.
- **Chosen, then not.** Remove the include, or exclude below it. The next read deletes the backend's copy of those files. Their readings stay.
- **Forget.** `home_forget` removes the readings of files that are not chosen or are gone. It is its own request and never a side effect. A dry run reports what would be removed and what hangs on it. It uses the handler behind `db.purge`, limited to this user's own mapped files.

Only files with a route are uploaded. Inside a `repo` folder, small unrouted files travel too, because analyzers read manifests and build files. Audio and video are not uploaded: CLAUDE.md says the extractor refuses them.

### 7. Reading the chosen set

`home_ingest` starts one job. It uses the job records, the child process and `ingest_status` as they are.

- With `dry_run`, it returns the plan and starts nothing: how many files are chosen, how many are current, which need bytes, and the unrouted files by extension.
- The job reads each chosen, present file that has no reading, or whose stored copy has a different hash from its reading. Documents go through the document pipeline under the file's key. Each code root goes through the code pipeline with its folder key as namespace.
- It writes the reading edges and the states. A file that moved and did not change needs nothing from the job. The place of a mapped file is read from the map, by the file's key, each time `db_figure` or a search hit needs it (section 2). Today `db_figure` opens the path kept on the document row (`dispatch.rs:1905`). Build step 3 changes that for a document read from a mapped file.
- A partial result names the failed files, as it does today.

The front end's `hades-viewer map ingest` runs the loop: plan, upload what the plan lists, start the job, report status.

### 8. What leaves the machine

| | What |
| --- | --- |
| Leaves on every map run | For each folder and file that is not skipped: name, size, times, extension, device, inode. For a closed folder: its name and the reason. |
| Leaves by choice | The bytes of chosen files. |
| Never leaves | The content of a file that is not chosen. Anything inside a closed folder. Any trace of a private folder. The path of the home folder itself and the login name. Owners and permissions. The user's settings file. |

The map rests in the user's own database, behind the account wall of g7. An operator with root on the backend host can read it, as with any database there. Any MCP client that holds this user's credential can read every name in the map. So can an agent's entry that acts for this user. Closing a folder is how a user keeps its contents from an agent.

### 9. The laptop's new database

1. **Account and database.** `hades user add` from s35 makes the account, the database, the grants and the token. It applies `config/schemas/home.yaml` in place of `codebase.yaml`. New: the schema file. If the database was made before the file exists, the file is applied on top. Existing collections are skipped and no row outside `hades_schema` is touched (`config/schemas/codebase.yaml:24`).
2. **The user's folder.** The operator sets `--mcp-user-files-dir`, gives the laptop entry tier `provision`, and restarts the daemon. New: the setting.
3. **The credential.** The token goes into a file on the laptop that only the user can read. From s36. After g9's first build step the laptop also holds its own certificate and key, and the clients file pins that certificate's fingerprint.
4. **The first map.** `hades-viewer map`. New: the mapper, `home_list`, `home_apply`.
5. **The first choice.** `hades-viewer map choose <folder>`. New: `home_choose`.
6. **The first read.** `hades-viewer map ingest`. New: `home_put`, `home_ingest`. Existing: extraction, embedding, job status, `db_query`.

The viewer on the backend host cannot open a user's database (g7 design, section 5). This design adds no login for it. The viewer reads the user's database when g9 puts it on MCP with the user's credential. Until then the map is read through MCP and through the `hades-viewer map` commands.

### 10. What the screens will need (g11)

- The children of a folder, with counts below it by state and by route, and total size. g11 keeps these counts in a stored summary of its own and owns the call that returns them (g11 design, 5.2 and 5.3).
- For a file: state, route, size, times, and its reading edge.
- Closed folders and their reasons.
- What appeared, changed or went since a date, from `first_seen`, `mtime` and `gone_at`.
- The choices, and what each one covers.

## Decided

The owner picked the first two on 2026-12-24, and the third on the hub on 2026-12-24 at 2:44 PM.

| Id | Question | Pick |
| --- | --- | --- |
| `g13-content-path` | How should the content of a file you chose reach the backend for extraction and embedding? | `upload-keep-copy`. The front end uploads it and the backend keeps one copy in the user's own folder there. Everything ingest does today keeps working. It costs backend disk and a copy of chosen files at rest. |
| `g13-first-use` | What is the first thing you want to do once your home folder is mapped? | `ask-what-is-where`. Ask Claude Code what a folder holds, or find a file by name, type or date. No file content is sent anywhere. It needs the map only, so build step 1 carries the owner's check. |
| `g13-map-in-training` | Should graph training learn from the folder tree? | `not-yet`. The map can be reached and viewed as a graph, and training ignores it. It can be added at any time. |

**The folder tree in graph training.** The map is a graph either way: it can be walked, and a screen can draw it. The third pick settles only whether a trained model also learns from which folder a file sits in. With `not-yet`, `home.yaml` lists the two map relations under `relation_order` as two comment lines. The other option was `train-on-it`: files in one folder pull together in a trained model. A later move to it takes the comment marks off those two lines, and nothing else in the file changes. A training load then holds every map node, at 8 KiB of memory for each mapped folder and file. For the laptop's 41,600 files that is about 325 MiB of feature memory, before its folders are counted. The check that a training load holds no map node turns into its opposite. The move cannot be taken back once a model is trained on a database.

## Calls of mine

The owner approved this design with these calls in it and ruled on one of them alone, call 15.

1. **"Map everything" means everything outside the default skips.** About 41,600 files, not 976,000. Hidden folders hold keys, mail and browser data, and the user opens one by name if it is wanted.
2. **A skipped folder is recorded as closed.** The map shows that something is there. A private folder is the way to hide even the name.
3. **The mapper is a mode of `hades-viewer`,** not its own binary and not part of `hades`.
4. **The mapper keeps no state on the user's machine.** The database is the truth, so a reset loses nothing. The price is one paged read of the map on each run.
5. **File and folder keys are random and made by the mapper.** A key made from the first path would name an old path forever.
6. **No row holds a full path.** A row holds its folder's key and its own name. A move then writes one row, whatever is below it. The price is that a path is made on read, by a walk up the containing edges (section 2).
7. **A document from the map is keyed by the file's key.** A code file keeps its key shape with a folder key as namespace.
8. **The code root is the nearest `repo` folder above the file,** and otherwise the chosen folder. It is fixed at the first read.
9. **A deleted file's reading is kept.** The database is the truth for authored work, and files are sources. Removal is `home_forget`, on request.
10. **Removing a choice never removes a reading.** It stops re-reads and deletes the backend's copy.
11. **Upload is an MCP operation with base64 parts,** not a separate HTTP route. It reuses the endpoint's checks. The price is a third more bytes.
12. **`ingest_start` by path is refused for a client with an account.** The scored search runs can map a fixture folder with `hades-viewer map --root <dir>`.
13. **The home operations exist only for a client with an account.** Its backend folder is named for its database, so the two stay together.
14. **No interim login for the viewer on the backend host.** It would put a user's secret in a second service for a short time.
15. **The map edges are not trained.** `relation_order` is append-only (`docs/declarative-schema.md:253`), so they can be added later and never removed. The owner's pick `not-yet` for `g13-map-in-training` settles it (under "Decided").
16. **No watcher.** A full walk is fast enough at this size.
17. **The stored copies are not backed up.** They can be rebuilt from the user's machine. g14 backs up databases.
18. **Only files with a route are uploaded,** plus small unrouted files inside a `repo` folder. A large file that nothing can read stays on the user's machine.

## Checks

- **Unit tests,** no server. The comparison of a walk with a stored map: add, rename, folder move, edit, delete, return, a reused inode, a file system with no birth time, and a new machine matched by hash. The skip rules and the settings file. The name rules of section 2. Which files a set of choices covers.
- **Isolated ArangoDB tests,** each in a database made for the test:
  - `home_apply` with the same batch twice changes nothing the second time.
  - Files named with a space, an `&`, a letter outside ASCII and three dots are all stored, each under its own hex key, with the name whole. So are two names that differ only in a dot and an underscore.
  - A folder is moved with far more rows below it than one transaction holds. The call writes one row and one edge. No row below is written, every key below is kept, and a row below then lists at its new path.
  - A traversal over the named graph `home_map` returns a small map's folders, files and containing edges. It goes through `db_graph_traverse`, the function behind `graph_traverse`.
  - `graph::load` on that same database returns the code relations only, with no map node.
  - Two files with the same name in two folders are both stored after a read. This is the overwrite case.
  - A document is moved, mapped and read again. The embedder is called zero times.
  - An edited file shows `drifted`, and `current` after the next read. A deleted file shows `gone` and its reading is still there. `home_forget` removes it.
- **With logins on,** using g7's test server: user A cannot upload into, ingest from or open a figure from user B's folder. `ingest_start` by path is refused for both.
- **On the backend host,** with a check user dropped afterwards: a generated tree of 50,000 files is mapped. The run prints its time and bytes. A second run reports no change. The tree's top folder is then renamed, and the next run sends one `move`.
- **On the laptop:**
  - `hades-viewer map` prints the count it walked and the count stored, and they match. It prints bytes of file content sent: zero.
  - `home_list` with a file's path returns that file's row.
  - After a choice and a read, `db_query` returns a passage from the chosen folder and `db_figure` opens a figure from a PDF in it.
  - A read file is moved. The next map and read report one move and zero files embedded.
  - A folder that holds a read PDF is renamed. After the next map, and with no read in between, `db_figure` opens a figure from that PDF.
- **The owner's check** comes with build step 1. The laptop maps its home. Claude Code then answers what a folder holds, and finds a file by name, type or date, from the map alone.

## Build steps

The owner approved this design on the hub on 2026-12-24 at 2:43 PM. The hub holds the four steps as s47 to s50, and each step below carries its id.

Each step's code builds on main, which holds s34 since pull request 288 merged on 2026-12-24. Each step's live check waits on s36. Step 1 is the largest, and its plan splits the backend operations from the mapper.

1. **s47. The map: schema file, `home_list`, `home_apply`, and `hades-viewer map`, live for the laptop.**
   Touches `config/schemas/home.yaml`, a new `crates/hades-core/src/home/`, `dispatch.rs`, `service.rs`, `db/keys.rs`, `mcp_server.rs`, `crates/hades-frontend/src/` (mapper and MCP client), the `hades user` command from s35 (to apply the schema file), the catalog table in `docs/model-operation-vocabulary.md`, `docs/mcp-deployment.md`, `CHANGELOG.md`.
   Check: the unit tests and the first two database tests pass. On the backend host the 50,000-file tree maps and a second run reports no change. The laptop maps its home, and Claude Code answers "what is in this folder" from the map with no file content sent.
2. **s48. Each user's own folder, choices and upload.**
   Touches `service.rs`, `mcp_clients.rs`, `daemon.rs`, `crates/hades-core/src/home/`, `mcp_server.rs`, `crates/hades-frontend/src/`, `deploy/systemd/README.md`, `CHANGELOG.md`.
   Check: with logins on, user A uploads a chosen file and it lands with the right hash. A is refused B's folder for upload, ingest and figures. An upload of a file that is not chosen is refused.
3. **s49. Read the chosen set under map keys.**
   Touches `crates/hades-core/src/home/`, `crates/hades-cli/src/commands/ingest.rs`, `codebase_ingest.rs`, `ingest_jobs/`, `dispatch.rs`, `mcp_server.rs`, `crates/hades-frontend/src/`, `docs/codebase-graph-ontology.md` section 8, `CHANGELOG.md`.
   Check: the last three database tests pass. A mixed tree of code and documents is chosen and read, and both halves carry reading edges. `db_figure` and a search hit take a mapped file's place from the map, so a renamed folder breaks neither. This step also builds the match by hash (section 1, rule 3), because no file has a reading before it.
4. **s50. Deploy, and build the laptop's database from the folders the owner chooses.**
   Touches the backend host's daemon settings and `deploy/systemd/README.md`. Scripts and documents only.
   Check: the laptop checks above pass on the real home. The owner chooses his folders, the read ends, and a search from Claude Code returns a passage from them.

## Assumes from other goals

- **g7 (s34, s35, s36).** Each client has its own account and reads only its own database. The laptop is a user. `hades user add` can apply a schema file other than `codebase.yaml`, and s35 or step 1 here can apply `home.yaml` to a user database that already exists.
- **g8 (s22).** It defines propose and commit by caller. Decided on 2026-12-24: each user has a second ArangoDB account that only agents use. That account reads the graph and writes the workspace collections, and ArangoDB refuses its graph writes. HADES's tier check is the first wall and that account is the second. HADES decides what an agent may do through the agent's own MCP entry, which names the user it acts for and holds a narrower tier. Every write an agent makes is recorded as the agent acting for that user. So every map write, upload, choice, read and forget in this design runs as the person's account, and an agent's entry can do none of them. How an agent asks for a file to be read is g8's propose and commit rule. Also decided: workspace data lives in the user's own database, beside the map and the choices. I assume g8 can list the authored links on a reading, so `home_forget` can report them.
- **g10 (s24).** A highlight anchors on the document key and the words, never on a chunk key (g10 design, "Assumes from other goals"). A chunk key is a position, and the same key can hold other words after a file is read again. This design gives the document key: it is the file's map key, with no path in it.
- **g9 (s23).** The front end runs in the user's environment and speaks MCP. Decided on 2026-12-24: each client presents a certificate that signs itself, pinned by its fingerprint in the clients file, and its bearer token. The mapper and the viewer share that one identity. If step 1 here is built before g9, it writes the front end's first MCP client with the token alone and one named place for the certificate, and g9 takes it over. The certificate changes nothing else in this design.
- **g11 (s25).** It owns the screens and the overview call. Section 10 is what it can count on.
- **g14 (s33).** Backups cover each user's database. They need not cover the stored copies.

## What later goals ask of the map

Read from the g10 design at `139b32b`, the g11 design at `75e4937` (its section 5.8) and the g12 design at `7576693`. Two rows were corrected after the approval: the path row from g10 at `e9f3b6e`, and the `home_forget` row from g12 at `7496a49`.

| Need | Who asks | Where it lands |
| --- | --- | --- |
| A map revision that other code can read | g11 | Step 1 here. It is one number on the root folder's row. |
| Field names that stay as section 1 gives them: `parent`, `name`, `state`, `route`, `size`, `closed` | g11, g12 | Step 1 here. A test pins them. |
| A file's path below the home folder, from its key | g10 | Step 1 here builds the function that makes it, and `home_list` gives it on every row. g10 reads the path through `home_list` and never as a stored field. It is made on read (section 2). |
| The collection names `home_folders` and `home_files`, as ends of other goals' edges and as group ids | g11, g12 | Step 1 here. |
| The home folder the mapper walks, known to the viewer process | g10 | Step 1 here. One function in the front end resolves it. |
| One call in each map handler that marks g11's summary as old | g11 | g11's first step adds it. Step 1 keeps every map write in one function, so the call has one place. |
| Two `hades_nav_` collections in `home.yaml` | g11 | g11's first step. A schema file is applied again without harm to rows. |
| A `figures` lookup field in `home.yaml` | g10 | g10's first step. |
| Three collections and edge ends for saved workspaces in `home.yaml` | g12 | g12's own step. |
| The code that says which files a set of choices covers, callable from another module | g11 | Step 2 here. |
| `home_choose`, callable from a route of the viewer | g11 | Step 2 here builds the operation. g11 adds the route. |
| A copy of each chosen file that `db_figure` can open | g10 | Step 2 here. |
| A document read from a mapped file takes the file's key | g10, g12 | Step 3 here. |
| The dry run of `home_forget` lists the saved workspaces that hold a file | g12 | g12's s61 takes it. Step 3 here (s49) builds `home_forget` and waits on no g12 step, so it cannot count on g12's collections. |

## Not verified

- Nothing here was run against a database, the daemon, the extractor or the embedder. Every statement about behavior comes from reading the code on `main` at `60b5c6a`.
- The overwrite between two ingest roots is read from `ingest.rs:827`, not reproduced.
- For build step 1 I read the s34 code on its branch at `5ba05c2` (`service.rs`, `mcp_clients.rs`, `mcp_server.rs`). The per-user folder rule in section 5 is not fitted to it yet. s34 merged into main on 2026-12-24 as `91e312b` (pull request 288). Of those three files only `mcp_server.rs` changed in between, and I did not read it again.
- The feature memory of map nodes in a training load is arithmetic from the feature width. No training run over a map was made.
- The cost of making paths on read, and of a page below a large folder. The numbers in section 2 count steps. No query was timed.
- That `db_figure` and search can take a mapped file's place from the map (section 7). I read where `db_figure` takes its path today. The change is build step 3's to design.
- The g10, g11 and g12 designs are drafts and can change. The table of their needs is what they say at the commits named there.
- The walk and hash rates were measured on the system folder with a warm cache, not on the home folder. I did not walk the home. Its cold-cache walk time, its folder count and its total bytes are unknown. Step 1's check measures them.
- The wire sizes are arithmetic from one example record. The size of the map inside ArangoDB is not estimated.
- Whether an ignore file can re-open a hidden folder in the `ignore` crate. The design puts that in the mapper's own settings for this reason.
- Which analysis tier a code project reaches when its tree is uploaded without its toolchain and dependencies. It may be lower than on the user's own machine.
- Whether the extractor unit's sandbox lets it read a folder under the daemon's state directory.
- How large one `home_apply` batch can be inside one ArangoDB transaction and the 60-second request limit.
- Inode and birth time behavior on network homes and on file systems other than the laptop's.
- CLAUDE.md says `hades-frontend` depends on no other HADES crate. Its manifest depends on `hades-core`. I followed the manifest.

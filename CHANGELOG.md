# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the version is `0.x` the API and CLI surface should be considered unstable;
breaking changes may land in any minor bump and are noted under **Changed** when
they affect operator-facing behavior.

## Convention

Every PR adds its entry to the `[Unreleased]` section in the same commit, under
one of: `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`.
When a release ships, the `[Unreleased]` section is renamed to the new version
with the release date, and a fresh `[Unreleased]` is opened above it.

## [Unreleased]

### Added

- The viewer has a folder screen (g13): mark folders of your home for **Map** and
  **Embed**, see what would happen, and press Ingest. Nothing is removed without an
  answer to a question. The Map marks are the lists `mapped` and `not_mapped` of the
  settings file, which `hades-viewer map` follows too. Folders that hold keys cannot be
  marked. `hades-viewer serve --no-folders` leaves the screen out. With `mapped`, a
  folder on another disk needs its own entry: without one, and with none below it, it
  leaves no trace on the map, and what the map held of it is taken off.

### Fixed

- The extractor counts the pages of a PDF whatever its name says, so
  `HADES_EXTRACTOR_MAX_PAGES` holds for one named like another format. The extractor
  now refuses an input over 512 MiB (`MAX_INPUT_BYTES`), takes 32 calls at once on a
  connection, and gives up on scanned detection for a page with over 16 MiB of content
  or 1,024 nested graphics states (that PDF converts with OCR `auto`).

### Security

- Daemon and CLI hardening (g18, issues 329 and 332). The local socket and the MCP
  endpoint each have their own cap of 64 connections. The daemon takes all access
  for "other" users off its socket, and owner and group keep theirs. The endpoint
  keeps no pool for a database name that only matches a provisioning prefix.
  `tools install` checks `--version`, bounds the download and the unpacked size,
  and gives up on a request after ten minutes. A batch checkpoint is not written
  through a link left at its temporary name. The `db aql` guard reads names in
  forward ticks. `db graph materialize` refuses a schema name that cannot be
  quoted. The smell scan reads each folder once, so links in a circle end.
- The embedder, the trainer and the adapter are tighter (#331, #334). The legacy
  embedder loads the model from this machine only, so a first install fetches it
  once by hand ([installation](docs/installation.md#fetch-the-embedding-model-once)),
  and it refuses a request body over 64 MiB with `PE_REQUEST_TOO_LARGE`. The
  trainer unit has its own cache folder and can no longer write under
  `/var/cache/hades`. The services need PyTorch 2.6 or later, and `make install`
  applies the model constraints. The units write no core dumps. The WeaverTools
  adapter ignores proxy settings. Graph files are written through a private temp
  file. An installed host changes by the steps in
  [deploy/systemd](deploy/systemd/README.md#upgrade-a-host-to-the-offline-embedder-and-the-confined-trainer).

### Added

- `hades-viewer map`: an entry of `open` in the settings file also opens a folder on
  another file system, such as a second disk below the home folder. It was always one
  closed row. Below it the map stays on that disk.
- `hades-viewer conversations` (g16): the talk of the user's Claude Code sessions goes into
  the user's own database, as documents that a search finds, with links to the files of
  the home map and to pull requests. Private paths and recognized secrets are taken out
  before anything is sent. Two new entries of the settings file, `secrets` and
  `conversations`, name files whose values are taken out and the folder of the sessions.
  A run sends only what is new, `--dry-run` and `--show` look first, and `forget` takes a
  conversation out for good. A folder that is made private later takes its conversations
  out at the next run. What the settings held back once stays held back when they
  change, until `--again` names the conversation. `--recheck` follows a restore of
  the database.
- A conversation that you forget leaves one row in the database that holds only its id
  (g16). HADES refuses it until `conversations --again` asks for it, also when the record
  on your computer is lost. What the settings take out leaves no row. A database needs
  the schema file applied once more, and `--recheck` then writes the rows of
  conversations that were forgotten before.
- `conversation_put` and `conversation_forget`, two MCP tools and daemon commands (g16).
  Both need the user's own login. `config/schemas/home.yaml` has six more collections for
  them, and a database that holds an older version needs
  `hades schema apply config/schemas/home.yaml --force` once.
- `hades schema apply --force` adds the edge definitions that a named graph which exists
  lacks, so an older database gets the conversation links in its graph `home_map` (g16).
  It removes and changes none. Without `--force` the graph is left alone and the output
  names what is missing.
- A search can filter by any field that the database's schema declares in `lookup_fields`:
  `filter` in `db_query`, and `--filter` and `--filter-json` in `hades db query` (g16). One
  value, any of some values, not, and a range. `orient` lists the fields as
  `filter_fields`. A filtered search ranks every matching vector exactly.
- `lookup_fields` of a schema file takes a list field, written as `tags[*]` (g16).
- Six MCP tools for workspace proposals (g8): `workspace_propose`,
  `workspace_revise` and `workspace_proposals`, which an agent of the user holds
  too, and `workspace_commit`, `workspace_decline` and `workspace_retract`, which
  are held for the credential that owns the database. An agent's commit is
  refused and writes nothing. The texts of `workspace_delete`, `workspace_discard`,
  `workspace_restore`, `workspace_list` and `workspace_state` say what they do
  now.
- `scripts/check_workspace_ops.py` (g8): a person's commands to list, commit,
  decline and retract proposals, and `roundtrip`, which checks with a person's
  and an agent's credential that the agent's commit is refused and writes nothing.
- `home_forget` also takes the name of a removed code file out of the nodes of
  authored graphs (g8, g13). A committed note holds a copy of its evidence, and
  an entry there names the file it points at.
- `delete` of a discarded workspace runs in stages (g8), so no size of workspace
  stops it. Each stage is one bounded transaction, and a delete that broke off or
  ran for 30 seconds goes on with the next `delete` of that workspace, under any
  request id. The receipt counts the entries, proposals and events erased and
  says whether the delete is `finished`. A workspace being deleted takes no other
  write, `restore` included, and no read shows a part of it. A workspace that
  holds a committed proposal is refused by that proposal's id until the proposal
  is retracted.
- `decline` and `retract` of a workspace proposal (g8), held for the credential
  that owns the database. `decline` closes a pending proposal with an optional
  reason of up to 2,000 bytes and writes nothing to the graph. `retract` removes
  the rows a commit wrote and no other. It is refused, and nothing is removed,
  when a row no longer carries the proposal's stamp or when another edge of any
  edge collection ends at one. A row that is gone already is passed over and
  named, and a dropped graph does not hold a retract back.
- `commit` of a workspace proposal (g8), held for the credential that owns the
  database: it writes the note and its links, or the one link, to the authored
  graph the draft names, everything or nothing in one transaction. Each row holds
  who first proposed it, everybody who revised it and who committed it, and its
  own copy of the evidence. A statement of a note names who wrote the draft that
  was committed. The
  call names the revision that was read. It is refused, and nothing is written,
  when the proposal has moved on, when a cited entry has changed or was removed,
  when a row that a link ends at is gone, or when a key is taken. A second commit
  of the same proposal returns the first one's ids.
- `kg_add_edge` looks at the edge's two ends inside the transaction that inserts
  it, so a retract cannot remove an end in between.
- Proposals in a workspace (g8): `propose` stages a draft of a note or a link,
  `revise` replaces the draft of a pending one, and the read `proposals` pages
  them by status, oldest first. A proposal keeps a copy of the evidence it cites
  and names who proposed and who last revised it. A proposal alone reaches no
  graph. The first page of `state` lists up to 100 pending proposals without
  their drafts, and a workspace shows its counts of pending and committed ones.
  A workspace holds at most 500 pending proposals.
- The first workspace of a database also makes an authored graph named `notes`
  (g8), with the collections it links: `notes_nodes`, `notes_edges`, and
  `documents` and `codebase_files` where they are missing. A database where that
  name is taken keeps what it holds and gets no graph. Workspace setup accepts
  the new collections in a managed database.
- The three MCP check scripts present a client certificate (g9 step 4, s46):
  `check_mcp_workflow.py`, `check_retrieval_eval.py` and `check_mcp_account_wall.py`
  take `--client-cert-file` and `--client-key-file`. The account check takes one pair
  for each client, as `NAME=FILE`, and tries a retired token with each of them. A key
  file that group or others can read is refused. A refusal about the certificate is a
  plain message. For a client with its own database account, the workflow check and
  `check_retrieval_eval.py --ingest` stop at their first step and say why.

- Reading the chosen files of a home map into the user's own database (g13 step 3).
  One detached job reads the documents and the code of the kept copies, under keys of
  the home map, so a file that is moved or renamed is not embedded again. Each file has
  an edge from its row to what was read from it, and its state says whether that is
  still what is on the disk. At most 20,000 files are read in one job and one job
  runs for each user. A read of named files reads those alone. Code is read as text: no
  build, no language server and no program of the project is started. A read that was
  cut off is finished by the next one. A file that cannot be read, or at which the
  process ended, is named by each read and holds up no other. New error code:
  `READ_REFUSED`.
- A code file with more than 1,000 levels of nesting is stored as text and not parsed, in
  every code ingest (g13 step 3). Until now a few kilobytes of parentheses could end the
  whole process with a stack overflow. Files are parsed on a thread with a larger stack.
- `home_ingest` and `home_forget`, two MCP tools and daemon commands (g13 step 3). The
  first starts a read of the chosen files, all of them or 1 to 20 by key, and counts
  them with `dry_run`. The second removes what was read from files that are gone or not
  chosen, 50 at a time, and first says what hangs on them. Both need the user's own
  login: an agent of the user is refused, a dry run too.
- `hades-viewer map ingest` (g13 step 3): map, upload and read the chosen files into the
  user's own graph, one job after the other until none is left. It has a dry run, reads
  everything again with `--again`, and names each file that could not be read by its
  place. The job goes on when the program ends.
- `hades-viewer map forget` (g13 step 3): list the files that were read and are gone, by
  their last place, and remove what was read of them with `--yes`. Gone is a file that
  was deleted, or moved or hidden to where the map does not look. `--with-links` and
  `--not-chosen` take more. `hades-viewer map` says at the end of each run how many such
  files there are, because their text is still in the graph, and counts them in
  `gone_and_read`.
- `hades-viewer map` knows a file again by its bytes (g13 step 3). A new file of the size
  of a missing one that the backend has read is hashed on the user's machine. With the
  same hash it keeps its row, its reading and its links, on a new computer too. The hash
  is not sent, and the summary counts such files in `hashed`. `back` in `home.apply` has
  the optional fields `parent` and `name`, for a file that returns at another place.
- A search hit and a figure that were read from the home map say where their file is
  now: `home_file` and `source_rel`, with `places_state` for the whole reply (g13 step
  3). A search with no hit from a home map makes no query for places. `db_figure` makes
  such a picture from the kept copy in the user's own folder.
- A code ingest no longer writes the row of a file that it did not change and whose
  relationships are complete (g13 step 3). Until now each run gave it a new revision.
- `hades-viewer map` takes back what was read of a folder that the settings make private
  or closed now (g13 step 3). It sends the keys of the rows with that reason, and the
  backend removes their names, copies, text, chunks, vectors, symbols, edges and
  pictures. A link that somebody made to such a reading stays, its end gets a key without
  the file's name, and the run says how many. Workspaces and guided readings lose the
  name too, and `names_left` says when that is not done yet. A dry run says how many files would lose their text, and a real run says it
  first when they are many. A file that was only deleted keeps its reading. `gone` in
  `home.apply` has the optional field `reason`, and the reply `withheld` and
  `readings_left`. See `docs/daemon-protocol.md`.
- Choosing what is read from the home folder, and taking the chosen files (g13 step
  2). The daemon command `home.choose` sets, removes and lists choices on folders and
  files, with file name patterns. `home.put` takes a chosen file in parts of at most
  8 MiB, checks its SHA-256 and keeps one copy of it. A file that is not chosen is
  refused before anything is written, with the new code `UPLOAD_REFUSED` and a
  reason. Both are Provisioning tier, and are held only for a client with its own
  database account, in its own database and folder. `home.list` with `chosen` pages
  the chosen files and says of each whether its copy is held. A `gone` op of
  `home.apply` also removes the file's copy, unless the row is kept and a choice
  still covers it. The MCP tools `home_choose` and `home_put` send the two commands,
  and `home_list` takes `chosen`. A malformed upload is answered without repeating
  what was sent, and so is a call whose `arguments` are no object. A `tools/call`
  without an `id` gets 202 and goes no further. A daemon request
  that is a JSON list is refused. See `docs/daemon-protocol.md`.
- `hades-viewer map choose` (g13 step 2): choose folders and files of the home folder
  by their paths, with `--pattern`, `--exclude` and `--remove`, or list the choices.
  A path is turned into the key of its row on the user's machine and is never sent, and
  what the settings make private cannot be chosen. The options of `hades-viewer map`
  stand before or after `choose`. See `docs/frontend-workspace.md`.
- `hades-viewer map upload` (g13 step 2): bring the map in step and send the chosen
  files that the backend does not hold, in parts, with a dry run. The settings file is
  read again before each file and each part, so what became private since is not sent,
  and settings in doubt stop the run, as does a settings file that goes away after the
  run read it. A file is opened only when the run's own walk found it, without following a link, and is not sent when it changed since. Taking a
  file off the map also removes what is there of an unfinished upload of it. The upload
  waits for a busy backend, goes on after a file that the backend cannot take and names
  it at the end, and stops only for what concerns every file. A file over the limit in
  `limits.max_file` of `home_list` is not read.
- The daemon compares each user's kept copies with the home map after each start, in
  the background (g13 step 2). A copy or an unfinished upload that no choice covers is
  removed, and a row whose copy is not there is no longer marked as kept, so the file is sent again. The same
  runs after a removal that failed. The reply of `home.apply` then has `copies_left`,
  and `hades-viewer map` says so. When two uploads of one user wait already, the next
  one is refused as `busy` at once. `docs/mcp-deployment.md` has the steps for a
  restored database and for a changed folder.
- A folder for the files that users upload (g13 step 2). `--mcp-user-files-dir`
  (`HADES_MCP_USER_FILES_DIR`) names it, and each client with its own database
  account has its own part of it, in which `db_figure` shows it the pictures.
  `--mcp-user-file-max-mib` (256, at most 512), `--mcp-user-files-max-mib` (20480)
  and `--mcp-user-files-reserve-mib` (10240) limit one file, one user and what stays
  free on the disk. The daemon refuses to start when the folder does not belong to
  its Unix user, has another mode than 0700, or overlaps an `--mcp-ingest-root` or
  an `--mcp-attach-root`. No ingest by path on the endpoint reads it, and no client
  sees another user's pictures, also when a shared folder is turned into a link that
  leads there. The system unit makes `/var/lib/hades/user-files` for it. See
  `docs/mcp-deployment.md`.
- Workspaces and agent entries (g8): a workspace is scratch space in a user's own
  database, with items, pins and notes, a request id on every write and a
  hash-chained history. Nothing in one is in the graph. The daemon gains
  `workspace.read`, `workspace.write` and `workspace.decide`, the MCP endpoint gains
  eleven `workspace_*` tools, and there are two new access tiers, `Workspace` and
  `Commit`. A clients file entry may name with `agent_of` the user's entry it is an
  agent of. An agent reads its user's database and writes workspaces there, and
  every other write is refused to it, `task_create`, `task_update` and
  `workspace_delete` included. A client with neither an `arango_user` nor an
  `agent_of` only reads workspaces. `--mcp-require-accounts` accepts an agent entry.
  In this build an agent's calls log in to ArangoDB as its user, so HADES's own
  checks are the only wall between an agent and its user's graph. A pointer whose
  collection or key cannot be part of a request path is refused when it is written.
  A `hades` from before this change does not start with an `agent_of` in the
  clients file: remove the whole agent entry before a rollback. The `move-desk` step
  of the ThinkPad installer carries the four workspace collections too. See
  `docs/daemon-protocol.md` and `docs/mcp-deployment.md`.
- `hades user agent add <name> --of <user>` and `hades user agent remove <name>` (g8)
  make and remove the entry of a user's agent, with a token file or an identity folder
  of its own. They need no root password. `hades user rotate` gives an agent new
  credentials. New credentials for a user leave those of its agents valid, and stderr
  and the report (`agents_unchanged`) name these agents.
  `hades user remove` takes a user's agents out with it (`agents_removed`).
  `hades user transfer` leaves each agent with its user, and reports which agents hold
  no database now and which reach the moved one (`agents_without_database`,
  `agents_with_access`). A transfer that stops after the clients file is saved names
  the old owner's agents in its error. `hades user list` has the names in each user's
  `agents` and one row for each agent in its own `agents`, and exits non-zero for an
  agent's certificate past its stated end date. The runbook is in `deploy/systemd/README.md`.
- The home folder map (g13 step 1): one row for each folder and file of a user's
  home folder, in that user's own database, with names, sizes and times and no
  file content. `config/schemas/home.yaml` is the schema file that makes its
  collections and the graph `home_map`. The daemon command `home.list` (Agent
  tier) pages the map with filters and makes each row's path on read.
  `home.apply` (Provisioning tier) applies one batch of changes, whole or not at
  all, against the map revision it names, and puts nothing below a folder that
  does not reach the home folder within 4,096 folders. At most two batches are
  applied at once in one daemon. The MCP tools are
  `home_list` and `home_apply`. Both are held only for a client with its own database account,
  and only in its own database. An agent of that client reads the map and does not
  write it. The map relations are not in the file's
  `relation_order`, so a graph load and training do not see the map. See
  `docs/daemon-protocol.md` and `docs/mcp-deployment.md`.
- `hades-viewer map` (g13 step 1) walks the home folder, compares it with the stored
  map and sends the difference over MCP: names, sizes and times, and no file content.
  A second run sends only what changed, and a renamed folder is one change, also when a
  link stays at its old place. A run that would take more than half of the map off it,
  and at least five entries, stops before it sends anything, unless
  `--allow-large-removal` is given. One that finds an empty folder stops for any number.
  What the settings now make private or closed does not count for that. A folder that
  cannot be read this time keeps what the map holds of it. The
  settings file, `~/.config/hades/map.yaml` by default, lists folders as `private`
  (not even the name is sent), `closed` or `open`. It is the one place that promises
  privacy, and an unclear line in it, an empty file, or one that
  others can write, itself, its folder or
  the folder of a link to it, stops the run. `.hadesignore`, `.ignore` and
  git's ignore files hide things as well, as a help to keep noise out. A folder made
  private later is taken off the map by the next run. `--dry-run` lists what would be
  sent. The command reads its token, its client certificate and
  the endpoint's certificate from the identity folder. See "Map the home folder" in `docs/frontend-workspace.md`.

- `hades user` hands out client certificates (g9). `hades user add --identity-dir`
  makes a folder with a new token, a new certificate, its private key and a copy of the
  endpoint's certificate (`--endpoint-cert` or `HADES_MCP_TLS_CERT`), and lists the
  certificate in the clients file. `hades user rotate --identity-dir` replaces the
  certificate and the token together, or gives a user its first certificate. The old
  pair works until the daemon restarts, and the same command finishes a run that
  stopped. `rotate --token-file` is now refused for an entry that lists a certificate.
  `hades user list` shows `cert_sha256`, `cert_not_after` and `cert_days_left`, and
  exits non-zero for a certificate past its stated end date. An entry without a
  certificate stays valid. A stopped `add` whose entry was given a certificate by hand
  can be finished again, and it leaves that entry as it is. `rcgen` is now part of the
  `hades` binary. The runbook is in `deploy/systemd/README.md`.

- `hades-backup-metrics` writes the state of the backups as a text file for a
  Prometheus node exporter, so that a failed or missing backup shows on a dashboard
  (s33). It is optional: "The dashboard file" in
  `docs/operations/backend-backup-restore.md`. The guide also gives the `/etc/fstab`
  form for a network share, and drill step 8 now asks for the note's text.

- The record of the s36 deploy: the MCP endpoint of the backend host now asks for an
  account per client, and two check users proved the wall between databases
  (`docs/evidence/mcp-accounts-s36-2026-12.json`).
- The record of the s33 install and restore drill on the backend host
  (`docs/evidence/backup-restore-drill-s33-2026-12.json`).
- Tools and a runbook section for moving an MCP endpoint from the shared login to
  accounts (s36). `scripts/arango_login.py` asks ArangoDB with a password from a
  file, tries each login against the others' databases, and drops a check database
  that is on its list. `scripts/check_mcp_account_wall.py` proves over MCP that each
  client reads its own database only. `scripts/trace_user_list.py` shows which
  databases `hades user list` opens, and `scripts/check_runbook_block.py` compares a
  block file with its runbook. The host scripts `deploy/s36/switch.sh`,
  `rollback.sh` and `run.sh` switch a daemon and put it back.
  `deploy/client/hades-mcp-headers` lets Claude Code read its token from a file, and
  the deployment docs now register it that way. The section is "Moving an endpoint
  from the shared login to accounts" in `deploy/systemd/README.md`.
- Nightly backups and a plain export of every database on the backend host (s33):
  `deploy/systemd/hades-backup`, with the subcommands `run`, `list`, `verify`,
  `check`, `export`, `restore`, `init-account` and `alert`. It drives ArangoDB's
  own dump tools on ArangoDB's own socket, as an account that can read every
  database and write to none (`init-account` makes it). The plain export is one
  JSON Lines file per collection. It leaves out vectors, which are lists of 64 or
  more numbers with at least one that is not whole, and names each field left
  out. `hades-backup.timer` runs the backup each night,
  `hades-backup-check.timer` looks each morning for a fresh good one, and
  `hades-backup-alert@.service` reports a failure of either, through the command
  in `HADES_BACKUP_NOTIFY` when one is set. `restore` loads a backup only under a
  new name and compares it. The copy is closed to every account but root and the
  backup account until the operator grants access. `restore` reads those grants
  back from the server, and loads nothing when one is not confirmed. An account or
  database name that cannot be a segment of a request path, such as `..` or one
  with a `/`, is refused before a request with it is sent. When a database is
  deleted, its newest good backup and its export stay until a person removes them,
  and `run` and `check` name it under `gone`. A new database under the same name
  counts as the old one, and its backups replace the old ones in time.
  `scripts/test_isolated_database.py --backup` proves the script in CI on a real
  ArangoDB with logins on. Install, restore and the restore drill are in
  `docs/operations/backend-backup-restore.md`.
- `hades user add`, `list`, `transfer`, `rotate` and `remove` (s35): one ArangoDB
  account and one private database for each MCP client. It is a CLI command only,
  run as root on the backend host against ArangoDB's own socket, and it refuses
  files and folders that anyone else could have written. `add` shuts the shared
  account out before it makes the database, and the same command usually finishes a
  run that stopped. It takes over no account or database that it did not make, and it
  drops no database. In the users folder it writes the password files, a record of
  an unfinished setup and a record of a database whose user was removed. It also
  writes the token file and rewrites the clients file, without its comments.
  `list` exits non-zero when something differs from what ArangoDB holds. A `.lock`
  in the users folder that is not a regular file is refused. So is an
  `--arango-socket` that the config names as a route, with `fallback` on or off,
  unless it is `/run/arangodb3/arangodb.sock`: the root password goes to no proxy
  that the config names. `transfer`, and `remove` when it can use the mark of the
  database, close it to every other user of the clients file, also to one that gets
  in through a grant, `ro` or `rw`, on `*` or on `_system`. The record of an unfinished
  setup holds ArangoDB's id of the database, so a second `add` refuses one that was
  dropped and made again under the name. The runbook is in `deploy/systemd/README.md`.
- Search through an ArangoDB vector index (s32). Once a vector collection holds
  `vector_index.min_vectors` vectors (2,000 by default), the last step of a tree
  ingest builds an index on it, rebuilds it when the collection has doubled or
  halved, and drops it when the collection has halved to under the bar. Such a
  collection can be searched above 100,000 vectors. The index picks the candidates
  and HADES scores them as the scan does. The exact scan stays the fallback, and
  managed databases always use it. During a rebuild a search scans until the new
  index is ready, and then uses the index also while the old one is still there. A
  search whose index list cannot be read scans too (`index_failed`). Of several
  ready indexes that HADES named, every call keeps the newest one, by its id, so calls
  that run at once do not drop each other's index. The rule and its known gaps are in
  `deploy/systemd/README.md`, the choice of path in `docs/bounded-retrieval.md`.
- `ranking` on `db.query` and MCP `db_query`: `auto` (the default) or `exact`, and
  `hades db query --exact` (s32). The response gains `ranking`, `ranking_reason`
  and, when figures were ranked, `figures_ranking` and `figures_ranking_reason`.
- `hades db index-verify` (s32) ranks stored vectors through the index and by the
  scan, reports how far the answers agree, and exits non-zero under
  `--min-overlap` (0.95 by default). It changes nothing.
- `vector_index` in the envelope of `hades ingest <directory>`, and so in the job
  result at `result.data.vector_index` (s32): one report per vector collection. A
  failed build does not fail the ingest. A tree ingest can take longer, in the worst
  case by about 330 seconds for each vector collection. The read of every row's model
  and dimension before a build has a limit of 110 seconds, and not the usual 30.
- Two config keys, `vector_index.min_vectors` and `vector_index.probe_percent` (s32).
- Client certificates on the MCP endpoint (g9): a clients file entry may list
  the SHA-256 fingerprint of one client certificate with `cert_sha256`, and the
  last day of its stated lifetime with `cert_not_after`. That client then needs
  its certificate and its token on every request. While no entry lists one, the
  handshake asks for none. Once one does, a certificate on no entry, or one whose
  key the client does not hold, fails the handshake. A certificate and a token
  that do not belong to the same entry get the 401 that a wrong token gets, and
  so does the token without its certificate while the flag below is off.
  `--mcp-require-client-certs` (`HADES_MCP_REQUIRE_CLIENT_CERTS`) refuses a client
  with no certificate, and refuses to start while an entry lists none. Startup
  warns from 30 days before `cert_not_after`, and nothing enforces that date. See
  `docs/mcp-deployment.md`.
- The front end's MCP client presents the client certificate in its identity
  folder (g9 step 1, s43): `client.crt` and `client.key`, which come together or
  not at all. A key that others can read, a certificate that others can write, a
  link, and a key that is not the certificate's own each stop the load with an
  error that names the file and shows none of its content.
- Client accounts on the MCP endpoint (s34): a clients file entry may name its
  own ArangoDB account with `arango_user`, and that client's calls then log in
  as it. `--mcp-users-dir` (`HADES_MCP_USERS_DIR`) is the folder of password
  files, and `--mcp-require-accounts` (`HADES_MCP_REQUIRE_ACCOUNTS`) refuses to
  start while an entry has no account. An account client reaches only its own
  database, its `default_db`, and creates none. A database that such a client
  owns is closed to every other client of the endpoint, one without an account
  included. An account entry whose `default_db` is a system database (a name that
  starts with `_`) stops startup. A relative `--mcp-users-dir` stops startup. See
  `docs/mcp-deployment.md`.
- `deploy/systemd/hades-viewer.service` (s29): the graph viewer as a system
  unit on the backend host, as user `hades` with the proxy groups, bound to
  `127.0.0.1:8088` and reached from a workstation by ssh tunnel. An interim
  layout until the viewer speaks MCP (g9). Setup is in `deploy/systemd/README.md`.
  The unit and the daemon's `proxy-only.conf` drop-in now `Wants=` both proxies,
  so a disabled proxy no longer leaves them answering `DATABASE_UNAVAILABLE`.
  The proxy-only migration restarts a running viewer after taking `hades` out
  of `arangodb`. Setup is one chain that exits 1 at the first failed step. It
  stops the viewer before writing a new password to a `mktemp` file, renames it
  into place only when generation succeeded, then restarts the viewer and waits
  up to 30 seconds for it to answer on its port. The unit and its setup are
  removed again by g9 step 4, see Removed.
- A default database per MCP client (s30): an optional `default_db` on a
  clients-file entry. A call runs against the database it names, else its
  client's `default_db`, else `HADES_DATABASE`. A default is readable only by
  the clients that name it, unless the endpoint serves it to all. A refusal
  lists only what that client can read, and the name is checked at startup
  with the database-name rule.
- The MCP endpoint serves HTTPS itself (s11): TLS 1.3 only, with post-quantum
  hybrid key exchange only (`X25519MLKEM768`, `SECP256R1MLKEM768`,
  `SECP384R1MLKEM1024`), through rustls on aws-lc-rs. `--mcp-tls-cert` and
  `--mcp-tls-key` (`HADES_MCP_TLS_CERT`, `HADES_MCP_TLS_KEY`) name the PEM pair.
  A classical-only or TLS 1.2 client fails the handshake, and a plain HTTP
  request gets `400 this endpoint serves only https`. Handshakes run
  concurrently under a 10 second timeout, so a silent connection holds up no
  one. Startup refuses a key readable by other users and a mismatched pair.
- One credential per MCP client (s11). `--mcp-clients-file`
  (`HADES_MCP_CLIENTS_FILE`) lists each client's name, tier (`read` or
  `provision`) and the SHA-256 of its token, so the file holds no token. Each
  token dispatches under its own client's tier, compared in constant time, and
  every log line of a request carries `caller=<name>`, with one
  `mcp tool call` line per call. A `provision` client on an endpoint without
  provisioning stops startup. `scripts/check_mcp_workflow.py` and
  `scripts/check_retrieval_eval.py` take `--ca-file` for a self-signed endpoint.

- `scripts/check_retrieval_eval.py` scores figure questions on `db_query`'s
  `figures` list (s17). A figure is named by its document, plus its page when it
  sits inside a PDF, and one figure question outside the top 3 fails the run.
  `docs/evaluation/s17-questions.json` is the new default set: the 19 s14 text
  questions, q20 scored on figures, and eight figure questions. On VM 180 all 9
  figure questions land in the top 3 and the text questions stay at 18 of 19.
- Figures inside PDFs (s16). The `content_hash` change that goes with it is
  under Changed.
  The extractor now reports each picture's `text_offset` (the byte offset of
  its `<!-- image -->` placeholder in `full_text`, -1 when unknown) and, when
  the request sets `include_image_bytes`, a JPEG crop in `image` and
  `mime_type`. Crops are at most 1,024 px on the long side, and one response
  carries at most 8 MiB of them. The client reads `text_offset` only beside a
  crop, because an older extractor sends 0 for every picture and no crop.
  The extractor also serves `RenderRegion`, which renders one region of one PDF
  page to a PNG of at most 1,024 px. The caller passes the stored
  `content_hash` as `expected_sha256`, and a file that no longer hashes to it
  is refused with `FAILED_PRECONDITION` rather than rendered. Renders have
  their own admission cap of one per worker, apart from `Extract`'s, and a
  render whose caller gives up while it waits for a worker gives back its
  slot before any work starts, so figure requests cannot get an ingest's
  files refused.
  Ingest now stores each picture inside a document as a `figure` row with its
  own image vector, beside the passages, in the same transaction. A figure
  carries its `page_no`, `bbox`, class, caption and OCR text, the SHA-256 of
  its crop, and a `chunk_key` naming the passage it sits in when the extractor
  knew where. Logos, signatures, and pictures with no crop bytes are skipped,
  as is anything past 100 figures per document, and a picture that does not
  decode or that the embedder refuses is skipped too. Skips are counted,
  never failures: each document row in the ingest results reports `figures`
  and `figures_skipped`. A backend with no image modality skips every picture
  and stores the text as before, and so does an embedder that fails part way
  through, for every picture it has not yet embedded. A refusal whose PE-API
  code applies to the whole request (`PE_INVALID_TASK`,
  `PE_MULTIMODAL_UNSUPPORTED`, `PE_RECEIPT_MISMATCH` and the like) is such a
  failure, not one bad picture, so the remaining pictures are not sent; only
  `PE_INVALID_IMAGE`, `PE_INPUT_TOO_LARGE` and `PE_REQUEST_TOO_LARGE` skip
  one picture and go on. A document with figures
  but no text is stored with its figures alone.
  `--metadata` can no longer replace `source_path`, the path `db.figure` opens.
  A file that changes while it is ingested is reported failed and stored with no
  `content_hash`, so the next resync re-ingests it.
  `db.figure` (MCP `db_figure`) now returns a figure inside a PDF. It renders
  the stored `page_no` and `bbox` through the extractor, passing the
  document's `content_hash` so a changed file is refused as `changed` rather
  than drawn. A figure with no `content_hash` on its document, no page or
  region, or a `coord_origin` other than `TOPLEFT` or `BOTTOMLEFT` is
  `unavailable`, as is an extractor that cannot be reached. The extractor is
  the one named by `extraction.service.socket`.
- Image figures (s15). A picture is stored as its own row with its own image
  vector, and the database keeps a pointer to its source, never its pixels.
  - The embedder serves images. A `/v1/embeddings` request may carry `images`,
    base64 image bytes, with an empty `input` beside each. Each image is scaled
    to at most 1,024 pixels on its long side before it is embedded. Bytes that
    do not decode as an image are refused with `PE_INVALID_IMAGE`, as is an
    image over 50,000,000 pixels. More than 32 images in one request are
    refused with `PE_INVALID_INPUT`.
  - `GET /v1/models` reports `modalities`, a list of `"text"` and `"image"`.
    The Rust client checks it before it sends an image, and a text-only
    embedder is refused by name (`ImagesUnsupported`).
  - The extractor reports each picture's page, box, class and OCR text.
  - An image file (`.bmp`, `.jpeg`, `.jpg`, `.png`, `.tif`, `.tiff`, `.webp`) is
    stored as a document with exactly one figure in the new `figures` and
    `figure_embeddings` collections. The figure row records `image_sha256`
    over the file's bytes, with the image's width, height and MIME type. Any
    OCR text is also stored as passages. A re-ingest replaces the figure.
  - Ingest turns an image upright by its EXIF orientation before embedding
    it, as `db.figure` does before showing it, so a phone portrait photo is
    not embedded on its side. The recorded width and height are the upright
    ones. The image is embedded with the profile's passage task
    (`retrieval.passage`) whatever `--task` names for the text.
  - `db.purge` of a document also removes its `figures` and
    `figure_embeddings` rows in the same query, and counts them in `deleted`
    and `total_deleted`. A database with no figure collections purges as
    before and reports 0 for each.
  - `db.query` lists figures beside the passages in `figures`, with
    `figure_count`, ranked by image vector against the same query. Each entry
    names a `figure_key` and its `source_rel` and carries no image.
    `figure_limit` (default 3, at most 10, `0` for none) sets how many.
    `figures_state` says why the list holds what it holds: `ok`, `off`,
    `absent`, `failed` (with `figures_error`) or `unsupported_profile`. A
    figure failure never costs the passages. `hades db query` takes
    `--figure-limit`.
  - `db.figure` (MCP `db_figure`), an Agent-tier read, returns one figure's
    picture. It reads the source file again, checks its SHA-256 against
    `image_sha256`, and returns a JPEG at most 1,024 pixels on its long side.
    Over MCP it is a text block naming the figure, then an image block, so an
    agent pays for a picture only when it asks for one. A refusal is
    `FIGURE_REFUSED`, with the reason first: `outside_attach_root`, `changed`,
    `unavailable`, `missing` or `too_large`. Neither the response nor a
    refusal shows the absolute source path. A figure inside a PDF is fetched
    too (s16).
  - `hades daemon --mcp-attach-root` (env `HADES_MCP_ATTACH_ROOTS`, repeatable
    or comma-separated) names the folders `db_figure` may read on the MCP
    endpoint. It defaults to the `--mcp-ingest-root` list. With neither, the
    endpoint serves no picture. The scope comes from the transport and never
    from the request.
  - `db.figure` reads from the `default` profile whatever
    `HADES_DEFAULT_COLLECTION` names. With that set to `codebase`, every fetch
    failed, since the codebase profile stores no figures.
  - `source_rel` is shown to agents only as a plain relative path. An
    absolute path, a path with a `..` component, an empty string or a
    non-string is reported as null in `db.query` figures, in the `db.figure`
    response and in a `FIGURE_REFUSED` reason. `hades ingest --metadata` can
    no longer replace the `source_rel` derived from the tree.
  - A slow figure search no longer turns a finished `db.query` into
    `INTERNAL: request timed out`. Over the daemon or MCP the figures stop 2
    seconds before the request's time limit, and the passages come back with
    `figures: []`, `figures_state: "failed"` and a `figures_error` that says
    the figure search ran out of time.
  - The Rust client checks the model named in every image response, not only
    the first, and refuses a batch whose model changes between images, as the
    text path already did.
- `ingest.status` reports `partial` for a background ingest that stored some
  files and failed others, so a poller can tell it from one that stored
  nothing. The tree envelope carries the same `outcome` field
  (`completed`/`partial`/`failed`). The CLI still exits non-zero when any file
  fails (#166) (s19).
- `scripts/check_retrieval_eval.py` scores retrieval over MCP: it can ingest a
  folder with `ingest_start`, asks each question in
  `docs/evaluation/s14-questions.json` once in plain and once in hybrid mode,
  and reports hit@1, hit@5 and MRR; it succeeds when 15 of the 19 scored
  questions find an accepted passage in the top 5 (s14). The key accepts every
  stored passage that states the fact, since a fact often recurs across an
  abstract, a results section and a LaTeX copy. On VM 180 it scored 18 of 19 in
  both modes (MRR 0.63 plain, 0.77 hybrid), and a Sonnet session given only the
  questions and the read-only MCP tools answered 19 of 19 from stored passages.
  Evidence: `docs/evidence/retrieval-eval-s14-2026-12.json`.
- `hades-extractor` refuses a PDF with more pages than
  `HADES_EXTRACTOR_MAX_PAGES` (default 2000, `0` turns the cap off) with
  `INVALID_ARGUMENT`, "PDF has N pages, over HADES_EXTRACTOR_MAX_PAGES (2000)",
  before it converts or scans the file (s18). A PDF under an extension
  docling.rs does not know, or none, is capped too, since docling.rs reads it
  as a PDF by its bytes. Admitted work is never
  cancelled, and a 200,000-page file held a worker at about 5 cores for 28
  minutes on VM 180 after its client gave up. The count is docling.rs's own;
  a count that fails leaves the conversion to report its own error. A value
  that does not parse stops the service with exit 2.
- A user-level `hades-extractor` unit and env template in `deploy/systemd/`
  (`hades-extractor.service`, `extractor.env.example`), with an install snippet
  in its README (s13). `install-main` in the managed-workspace installer now
  refuses, read-only and before changing anything, when the user unit is
  missing, does not run `hades-extractor`, or sets `HADES_EXTRACTOR_FALLBACK`;
  it still does not build or start the extractor. `docs/installation.md` and
  `docs/installation-thinkpad-services.md` describe the Rust unit in place of
  the superseded Python one. The install guide covers Fedora 45: create
  `/etc/sysusers.d` and `/etc/tmpfiles.d` first, a taken GID 985 is reassigned,
  and the fallback fonts' Fedora package names.

### Security

- **Ingest runs nothing that a source tree names.** Only listed
  `compile_commands.json` flags reach libclang, so a project that depends on
  another flag may show more diagnostics or fewer symbols. Reading a tree's Git
  state ignores the programs its own Git config names. A filter that only the
  repository's config defines is off, so files that need it can read as dirty.
  A repository that sets `filter.<name>.process` where your filter of that name
  has only `clean` is refused.
  This needs Git 2.31 or later, and an older Git is refused. A source file can
  still make libclang leave empty `.pcm` files in the temporary folder.

- `scripts/verify_workspace_backup.py` gives the HADES CLI a random password on each
  run in place of a fixed one. The private server it starts checks no password, so
  the old value opened nothing.

- The messages for a bad MCP clients file no longer repeat what the file holds,
  such as an unknown key, a wrong value or a `default_db` (s35). They name the file,
  the client or the entry's position, and the rule. The daemon writes them to its
  log at startup, and a token may have been pasted into the wrong field. The same
  files load as before.
- Collection names, document keys, document and index ids, and database names
  are checked and percent-encoded before they enter an ArangoDB request path, so
  a caller's `..`, `/`, `?` or `#` cannot change which resource is addressed
  (s37). Names refuse an empty value, `.`, `..`, `/` and ASCII control
  characters; keys also refuse a backslash, `?`, `#` and a space, none of which
  ArangoDB allows in a key. The keys `.` and `..` are refused although ArangoDB
  admits them, because encoding cannot make them safe, HADES never generates
  them, and the allowlist proxies already refuse them. The daemon and the MCP
  endpoint answer `INVALID_PARAMS`, before any request is sent. A bad configured
  database name is instead a configuration error when the client is built, so a
  daemon with one stops at startup. A document whose key is refused fails before
  it is extracted or embedded, and the rest of its batch goes on. A legal key
  holding `%` now addresses its own document.
- A request path that is not a valid URI, such as one built from a task key or
  collection name holding a space or a newline, is an error on a Unix socket.
  It used to panic the request task; TCP already returned the error (s37).
- `services/systemd/hades-extractor.service` is hardened for a service that
  parses untrusted documents: no capabilities, devices, kernel or cgroup knobs,
  namespaces, or syscalls outside `@system-service`, plus
  `MemoryDenyWriteExecute`. `systemd-analyze security` went from 7.5 EXPOSED to
  0.7 SAFE on VM 180 with the same output and no slowdown (s13).
- Both extractor units set `LimitCORE=0` and `TimeoutStopFailureMode=kill`. A
  drain past `TimeoutStopSec` is expected, since admitted work is never
  cancelled, and Fedora's vendor drop-in turned it into a SIGABRT that wrote a
  1.46 GB core holding the documents being converted (s13).
- The design and plan for retiring the Python Docling extractor (s9):
  `docs/specs/retire-python-docling.md` and
  `docs/superpowers/plans/2026-12-16-retire-python-docling.md`. They list what
  goes, what stays and why, the parity losses, and the planner's rulings for
  the owner to confirm.
- `hades-extractor`'s `formats` test gains
  `office_and_text_formats_convert_without_models`, which CI runs: DOCX, PPTX,
  XLSX, HTML, Markdown, text, CSV, AsciiDoc and VTT through gRPC and real
  docling.rs, with no models, because those backends load none. Until s9, CI's
  only real conversion of those formats was the Python
  `test_docling_formats.py`, and the Rust port skipped without models.
  `docling_json_reads_as_text`, `audio_fails_closed` and `video_fails_closed`
  also run without models now, since none of them reaches a model.

- `status` and `db.health` report `arangodb.route`: `fallback` and each route's
  socket and health, so an operator can see HADES is pinned to the proxy
  sockets. A pinned daemon health-checks each route at startup and warns,
  without refusing to start, when one does not answer. Runbook "Proxy-only ArangoDB" in
  `deploy/systemd/README.md`; commented proxy-only blocks in
  `config/hades.yaml` and `deploy/systemd/daemon.env.example`. The shipped
  system daemon unit is unchanged (`weaver-admin arangodb`), because a unit
  naming groups a host lacks fails to start; a proxy-only install adds the new
  drop-in `services/systemd/hades-daemon.service.d/proxy-only.conf`
  (`weaver-admin arango-ro arango-rw`), deletes `m hades arangodb` from its
  sysusers file and runs `gpasswd -d hades arangodb`, as the sysusers comment
  and the runbook say. The extractor and trainer units drop `arangodb` (no
  ArangoDB client). The startup check runs only when pinned; CLAUDE.md and
  `docs/installation.md` document the setting and the `_system` grant ruling.
  `docs/daemon-protocol.md` documents the job record's `error_code`, and that
  an ingest failing per file exits without one. CI runs the service-free
  `hades-cli` test `proxy_error_codes` (s12b).

- `DATABASE_UNAVAILABLE` and `PROXY_REFUSED` error codes for a pinned client,
  found by walking the error's source chain (`service::arango_code_in_chain`)
  before the existing arms. `db.create_database` answers those two codes for
  a pinned proxy failure; every other failure keeps `SERVICE_ERROR` and the
  exact `service error: ...` text it had before. The CLI prints
  `error_code: <CODE>` ahead of the error, and the JSON/JSONL error envelope
  carries `error_code`. Ingest job records store `error_code` read from the
  child's stderr tail, so `ingest.status` reports it (s12b).

- `database.sockets.fallback` (env `ARANGO_SOCKET_FALLBACK`, default `true`).
  With it off, `ArangoClient::from_config` refuses an unset, relative or
  duplicated `readonly`/`readwrite` socket with the new `ArangoError::Config`,
  so HADES can be pinned to the two proxy sockets (s12b).

- With `database.sockets.fallback` off, `ArangoClient::from_config` now uses
  exactly the route's configured socket: unprobed, never the direct ArangoDB
  socket, no TCP client, and `effective_socket` no longer lends a route the
  other route's socket. Each pinned client logs one `info` line naming its
  route, socket and `fallback=false`. A pinned client's failures are named by
  two new `ArangoError` variants: `EndpointUnavailable` (`kind()` `Unavailable`) for a
  missing socket, a stale one refusing connections, a permission-denied
  socket, or a 502/503/504 carrying `X-Arango-Proxy: upstream-unavailable`;
  and `ProxyRefused` (`kind()` `Forbidden`) for a 403 carrying
  `X-Arango-Proxy: refused`. A 403 without that header stays
  `ArangoError::Api`. Because the socket is never probed at build time, a
  daemon started while a proxy was down uses it at the next request once it
  returns. With the fallback on, resolution and every error are unchanged:
  the configured socket may be arangod's own, so nothing is named a proxy
  (s12b).

- Add `hades-extractor` (`crates/hades-extractor`), the Rust gRPC extraction service
  linking docling.rs, and `scripts/install/fetch_docling_models.sh` to provision its
  models (step s8 of `docs/specs/rust-extractor.md`). The script fetches every file in
  `docling-models.sha256` (about 2.1 GB, because that list is the only place the
  exact set the pipeline loads is pinned), verifies each hash, deletes a mismatch,
  and skips what is already verified, so a re-run makes no network calls.
  The service turns ONNX Runtime's CPU memory arena off and trims glibc's heap
  after every conversion: with the arena on, one worker held 15 GiB after two
  passes over the acceptance corpus and kept growing; with both changes it peaks
  at 3.7 GiB and rests at 2.1 GiB. The cost is speed: each conversion is about
  45% slower with the arena off, with identical output, and more workers recover
  the throughput.
- Add `scripts/tests/extractor_acceptance.py`, the operator tool that applies the
  spec's acceptance gates to a running `hades-extractor` through its socket, and
  the VM 180 acceptance record (`docs/evidence/rust-extractor-acceptance-2026-12-14.json`).
  The service's default `HADES_EXTRACTOR_WORKERS` is 3, taken from that record:
  the largest count whose measured peak stays under 12 GiB (10.2 GiB with three
  clients at once).
- Add the design for `hades-extractor`, a Rust gRPC extraction service that links
  docling.rs and replaces the Python Docling service behind the same socket and
  contract (`docs/specs/rust-extractor.md`), and pin the docling.rs model files
  it was measured with (`scripts/install/docling-models.sha256`).
- Add `scripts/install/thinkpad-managed-workspace.sh` (#225), which turns the laptop's
  managed workspace runbook into an installation script both operators can re-run:
  `check` (read-only state), then `install-main`, `register`, `configure`,
  `switch-embedder`, `setup-db`, `backup-1`, `move-desk`, `ingest` and `backup-2`, or
  `all`. Each step tests its postcondition first and reports `already done`, refuses
  in one line when a precondition is missing, and never replaces a file that exists
  with other content; `all` resumes at the first undone step. `--dry-run` prints every
  command with resolved values, `--yes` skips the confirmation of the three
  service-affecting steps, values are overridable by `HADES_MW_*`, and each acting run
  records its evidence in a new private directory under the resolved data directory.
  The script never drops a database; it prints the retirement gate and stops.
  `move-desk` treats the final backup as current, and accepts a resumed restore, only
  when each moving collection's content digest matches as well as its count, since the
  desk's chat reconcile updates records in place without changing counts.
  `install-main` holds the checkout's `services/` at the script's own commit, which
  must contain the main build's commit, since this change itself updates the verified
  server; it refuses local changes under the paths the units run, and, before it
  merges, names and refuses local changes elsewhere to files that commit also changes,
  which `git merge` would otherwise abort on. `ingest` is done only when both query
  gates pass: a missed question leaves it pending, and a re-run asks again without
  ingesting again. Its
  helper `scripts/install/managed_workspace.py` holds the JSON checks and the managed
  backup copy (`add-managed`: the setup ledger and the registry's records and
  referenced artifacts, checked against source inventories and added to the backup
  manifest), so the private backup driver now needs only `--database` and tolerance of
  a database without the reading desk. The runbook section and the managed workspace
  backup procedure now describe the script.

- Add the laptop's managed workspace runbook (#225), a draft for the operator's run, as
  `docs/installation-thinkpad.md` "Managed workspace, 2026-11-xx": install main
  `09df08f` with its gate counts and SHA-256 table, register the Jina snapshot,
  configure `registered_providers` and `setup`, switch to
  `hades-embedder-verified.service`, create `Conveyance_KG_v2` with `hades db setup`,
  move the reading desk into it, ingest the Markdown and text of the repository
  `docs/` tree, and take two combined backups once the private backup driver is
  extended, with a retirement gate for `Conveyance_KG`. The superseded 52d04d4
  deployment section now points to it. Add the "Managed workspace" section to
  `docs/operations/thinkpad-backup-restore.md`: the setup ledger (including `.lock`)
  and the registry's records and referenced artifacts join the artifact, `sessions/`
  excluded, with modes and owners checked against a source inventory, every copied
  file in the manifest, and the driver changes this needs listed.

- Add `hades db setup` (#225), the CLI door for managed (model-bound) databases:
  `run` creates one through the recoverable setup ledger, with every policy value an
  explicit flag (`--generation` and `--chunking` included), and refuses a chunking
  space the provider does not serve from `GET /v1/status` before loading the model;
  `inspect` prints the receipt and `diagnose` the advisory recovery report, neither
  loading a model. A run that stops prints its saved receipt with `success: false`.
  Adds the optional `setup` configuration section (`ledger_root`,
  `installation_id`). `hades status` gains a `verified_providers` list from each
  registered provider's `GET /v1/status`, never loading a model, beside the unchanged
  legacy `embedder` block. Tests: the service-free `db_setup_refusals` target (in CI)
  and the `db_setup_lifecycle` contract (`test_isolated_database.py --contract
  db_setup`).

- Add the verified provider service, `python -m embedding.verified_server` (#225): it
  loads one registered Jina provider in one explicitly selected space
  (`--space conventional|late`), refuses an unsafe socket parent, a socket another
  instance is serving or starting on (an exclusive `<socket>.lock` held from the socket
  check until exit), missing offline mode and CPU fallback before binding, and serves
  the verified HTTP contract on a private Unix socket until SIGTERM, then exits 0 with
  the socket removed. Ships `deploy/systemd/hades-embedder-verified.service`, which
  reads an optional `embedder-verified.env` after the shared `embedder.env` and omits
  `PrivateTmp=` (in a user manager it implies a user namespace whose root-owned
  ancestors the socket check refuses), a
  read-only `GET /v1/status` route reporting model, space and load state, and a `space`
  label on `VerifiedJinaProvider` and `VerifiedJinaLateProvider`.

- Record the accepted design for the first public door into model-bound databases
  (`docs/specs/db-setup-door.md`, #225): a verified-only provider service, a wider
  setup inventory, `hades db setup run|inspect|diagnose` and the laptop runbook.

- Record the verified laptop build of main `52d04d4` and its operator runbook:
  executable hashes, install and rollback order, post-install checks, and when the
  embedder needs a restart (`docs/installation-thinkpad.md`).

- Add internal profile-bound conventional code graph preparation and atomic
  publication. Pin the selected code workload, retain complete source/graph
  provenance, and refuse stale, foreign, edited or downgraded replacements.
  Require indexed owner lookups and data-owned endpoint definitions, bound graph
  size before inference, share bounded record I/O with document storage, and cover
  mixed workloads and symbol retirement refusal. Public code ingestion,
  unchanged-file skipping and symbol retirement remain gated (#225).

- Add an opt-in verified Jina provider for conventional document and specialized
  code embeddings from one registered load. Keep separate workload receipts,
  prompts, adapters, and serving limits; qualify both through fixed retrieval,
  tokenizer, reload, and Rust HTTP checks. Existing document/contextual providers
  retain their contracts; managed code ingestion remains gated (#225).
  Pin independent recounts to the expected workload, keep qualification policies
  within each workload's ceiling, and retain original failures alongside cleanup
  errors through a shared qualification lifecycle.

- Add explicit document/code provider observations for model-bound workspaces,
  with separate capability checks, observed planning limits, and correctly selected
  embedding receipts from one registered model load. Preserve existing document
  providers and explicit ordinary-text code profiles on the original single-space
  protocol. Reject cross-workload receipts; verified code ingestion remains gated
  pending its provider and graph-storage integration (#225).

- Add human passage corrections to guided reading, with save/cancel, revision
  history, before/after changes, and append-only restoration. Preserve original
  extraction and accepted evidence, flag references to changed passages, and
  include correction revisions in MCP context and authorship exports.

- Add persistent Converted, Original PDF, and Side by side view controls to guided
  reading. Wide comparison keeps both surfaces visible with independent scrolling
  and PDF page navigation, preserving passage references and highlights.

- Make the saved Docling conversion the default guided-reading surface for every
  document format, with numbered passages and source-page comparison links. Keep
  original PDF references available without remapping existing anchors.

- Add a human-guided document reading desk with original-byte archives, PDF and
  structured Docling views, classified highlights and figure anchors, shared
  focus/pins, revisioned proposals, atomic human acceptance, contextual node
  boundaries, staged reading, and authorship/outline export. Add guided-only MCP
  authorization, browser write guards, password-file loading, and CLI recovery.
  Preserve source/model/human attribution and keep embedding readiness separate.

- Add reproducible CPU Docling/PDF.js layout probes and document observed anchor
  limits for the guided-reading workflow. Validate cases before loading models or
  creating output, without database or live-service writes.

- Add `hades graphable import` with mechanical mapping in `hades-core`, immutable
  source archives, exact source evidence, version-scoped identities, and atomic,
  retry-safe writes. Preserve unreviewed claims as source text, report unresolved
  definitions and references, and keep embedding a separate operation. Support
  read-only planning and reviewed Markdown extractions with original archives.

- Extend the graph viewer into a reading workspace with document outlines,
  glossary navigation, semantic passage search, source connections, and bounded
  node/edge reference packets for conversation. Preserve CLI-only integration,
  explicit database scope, and read-only operations. Use the HADES logo and offer
  persistent Auto, Wide, and Compact layout preferences for large displays.

- Add an opt-in MCP deployment workflow check covering database creation,
  authored writes, document ingestion, semantic retrieval, and traversal, with
  explicit isolated test inputs and regression checks for false success.

- Document an exercised graphable-document ingestion mapping, including source
  provenance, version-scoped identities, and links from semantic search chunks
  to authored graph sections.

- Add MCP `kg_create`, `kg_add_node`, and `kg_add_edge` provisioning tools for
  direct authored knowledge graphs. Each graph owns separate node and edge
  collections and can link to ingested documents and codebase files without
  putting authored rows under ingest replacement ownership.

- Document the graph's data-ownership contract: ingest owns code and document
  rows, adapters own their domain rows, admin `db` writes are an unvalidated
  escape hatch, and MCP agents can add authored graph rows or ingest source
  files. The MCP server instructions list `db_schema_init` and authored graph
  writes as provisioning-gated; stale section references, the MCP tool count,
  and the `--force` semantic-edge comment are corrected. The provisioning
  prefix bounds all six provisioning commands' database writes (#188).

- Add explicit degraded semantic enrichment acceptance to unified ingest, daemon
  and MCP ingestion, retaining exact failure counts, bounded diagnostic samples,
  explicit truncation flags and the job outcome (#179, #185).

- Add Agent-tier indexed equality lookup across CLI, daemon and MCP, with schema-owned lookup indexes and fail-closed index hints (#173).

- Record observed source Git commit and dirty state on ingested file/document rows,
  ingest envelopes and job records, and the WeaverTools adapter report; non-Git
  inputs explicitly carry null provenance. Missing Git is named explicitly and
  Git diagnostics use the C locale consistently in Rust and Python (#171).
- Include structured token count, ceiling and input index in embedding size
  refusals, with client precedence over legacy prose (#164).

- Pre-chunk document and code inputs with backend-sized, configurable overlapping
  windows, adapt refused inputs using reported token counts, and persist window
  budgets and parent attribution with embeddings.

- Map all seven codebase command contracts and their ingestion, transaction and
  management limitations, completing the native CLI source inventory (#12).

- Trace daemon startup, transport authority, admission and shutdown boundaries
  with remaining private-fixture requirements for epic #12.

- Trace ingestion and schema-application contracts, including checkpoint,
  identity, transaction and acknowledgment limitations (epic #12).
- Document four compliance and linking command contracts, including verdict,
  filesystem, and partial-write limitations for the full audit (#12).

### Changed

- **A client with its own database account ingests by no path** (g13 step 3).
  `ingest_start` is refused to it, and `db_figure` shows it only the pictures in its own
  folder. The ingest and attach folders of the endpoint are shared by all clients, so
  one user could read what another put there. Its files come through `home_ingest`.
- **Breaking:** `hades-viewer serve` is a client of the MCP endpoint (g9 step 2). It
  runs on the user's own machine, with no `hades` binary, no ArangoDB access and no
  ssh tunnel, and reads that user's one database. It takes `--mcp-endpoint` and
  `--identity-dir`, or `HADES_MCP_ENDPOINT` and `HADES_IDENTITY_DIR`, the same two
  settings as `hades-viewer map`. It connects before it opens its port, so a wrong
  address or folder is an error in the terminal. Each run prints one link on stdout,
  which opens the page once. After it, every file needs a cookie and every `/api/`
  route a page key as well, and both end with the process. The page sees neither the
  token nor the key of the certificate. A new viewer does not start from the
  `hades-viewer.service` unit of the backend host, which is removed (see Removed).

- The viewer's page starts empty (g9 step 2). A person opens a document, a code file
  or a search hit, and the map grows from there by the chosen graph. The page can show
  the whole text of a document or a file, with what its passages share shown once. It
  says when a list or a text is cut, and what to do on a refusal. The briefing that it copies holds facts and no command. A
  link for another database is not followed.

- **Breaking:** `hades-viewer serve` with no `--bind` takes a new loopback port at
  each start, where it took `127.0.0.1:8088`, and `--bind` takes loopback addresses
  only (g9 step 2). Another user's program can no longer know the
  port ahead and leave a page there that acts as the viewer's own. After a restart,
  old view links stop working and what the page keeps in the browser starts empty.
  `--bind 127.0.0.1:<port>` sets a fixed port, for a machine only you use. See
  `docs/frontend-workspace.md`.

- **Breaking:** `reading_context` and `reading_propose` no longer fall back to
  the endpoint's own database (g9 step 2). A client on the shared login with no
  `default_db` names a database in `db`, or the call is refused with the list of
  served names. Naming the endpoint's database still works, and every other tool
  keeps its default.
- `vector_index.probe_percent` is 40 by default, not 25 (s32). On the backend host
  two of five questions missed one row in the top five at 25 percent, and all five
  matched the exact scan at 40. Over ten verification probes on 5,752 vectors, the
  median index time was 13 ms at 25 percent and 15 ms at 40.
- **Breaking:** `db.query` ranks through a ready vector index by default (s32),
  where it always ran the exact scan before. An index answer is approximate and can
  miss a row the scan returns. A caller that needs every row considered sends
  `ranking: "exact"`, or `--exact` on the CLI, which is refused above 100,000
  vectors. On the index path only the rows the index returned are checked for their
  model, dimension and vector, so a bad row that is no candidate no longer fails the
  search.
- **Breaking:** `hades db create-index` and the daemon's `db.create_index` apply the
  size rule (s32). They take `collection` and `force`, work on every vector
  collection when none is named, and refuse a collection that is not one. The
  response is `{indexes: [...]}` with a report per collection, and on a managed
  database it says `skipped` where the command failed before. A caller that sent a
  dimension or metric drops them, and one that wants an index below the bar passes
  `--force`. The CLI exits non-zero when a report is `failed`.
- **Breaking:** `hades db index-status` prints another shape (s32): `collection`,
  `present`, `vectors`, `index`, `trained`, `n_lists`, `dimension`,
  `training_state`, `other_vector_indexes` and `action`. A script that read
  `has_vector_index`, `vector_index` or `total_indexes` reads `index` and
  `other_vector_indexes` instead. It covers the figure vectors too, and refuses a
  name that is not a vector collection.
- **Breaking:** in the library, `hades_core::db::index::create_vector_index` takes one
  `VectorIndexSpec` in place of `field`, `dimension`, `n_lists`, `n_probe` and
  `metric` (s32). A caller now gives the list count itself: it is no longer worked out
  when left out. `IndexInfo` has three more public fields, `training_state`,
  `error_message` and `is_newly_created`, which code that builds one by hand must set.
  `list_indexes_with_building` is new, and the index lists no longer fail on an
  `inverted` index.
- A collection that has a vector index refuses vectors of another length, on
  ArangoDB 3.12.11. Since a tree ingest now builds the index, moving a database over
  the bar to an embedder of another dimension takes the steps in
  `deploy/systemd/README.md` (s32).
- The MCP endpoint resumes no TLS session (g9). Every new connection makes a full
  handshake, with or without client certificates.
- With `--mcp-require-client-certs` on, `/healthz` on the MCP endpoint needs a
  client certificate too (g9). It still needs no token.
- **Breaking:** `--mcp-token-file` (`HADES_MCP_TOKEN_FILE`) is retired for
  `--mcp-clients-file` (s11). Giving it stops startup with a message naming the
  replacement. `--mcp-bind` now also requires the TLS pair, and the MCP check
  scripts accept only `https://` URLs. Clients need OpenSSL 3.5 or later (Node
  24.5.0 or later, the first 24.x on OpenSSL 3.5, and Python built on 3.5).

- `kg.create` answers `CONFLICT` for every form of a lost race for one graph
  name (g8): ArangoDB's errors 1210 and 1200 beside 1925. Those two were a
  query failure before.
- MCP tool, parameter and server-instruction text now reads as a library
  catalog (s27). It states what is held, how to retrieve it, what it costs and
  what is refused, and no longer tells the agent what to do. For example,
  `orient` no longer says "Call this first", and `db_figure` no longer says
  "Ask only for a picture you need". A protocol test fails on directive
  phrasing, and the rule is in `docs/model-operation-vocabulary.md`.
  `task_show` no longer claims to include the log and relationships, which it
  never returned. The same doc now lists every kind of stored thing against
  its MCP route.
  The server instructions no longer say every refusal repeats: `MCP_BUSY`,
  `MCP_SHUTTING_DOWN` and `DATABASE_UNAVAILABLE` describe the endpoint at
  that moment, not the request (CodeRabbit on #281).

- Binary files now carry `content_hash`, taken over their raw bytes, so
  unchanged PDFs and images are skipped on resync (s16, with figures inside
  PDFs under Added). A document ingested before this re-ingests once.
  `--metadata` cannot replace or null it.
- `db.query` (and MCP `db_query`) ranks with the hybrid keyword rerank when a
  request leaves `hybrid` out, on a database that supports it, and plain on a
  managed database, which ranks by exact cosine only (s20). Before, an omitted
  `hybrid` meant plain everywhere. The s14 scored run put hybrid at MRR 0.77
  against plain's 0.63, with the same 18 of 19 in the top 5. `hybrid: false`
  still asks for plain, and `hybrid: true` on a managed database is still
  refused. The response gains `hybrid_applied`, `true` only when keyword
  scoring ran, so an empty result or a query with no usable terms reports
  `false`. This applies to raw daemon
  socket clients that omit `hybrid` too. `hades db query` is unchanged: it stays
  plain unless `--hybrid` is given. `scripts/check_retrieval_eval.py` scores a
  third mode, `default`, that sends no `hybrid`.
- An image file with no text is now stored, as a document with one figure
  (s15). Before, it failed as a document with no content. Ingesting an image
  now needs an image-capable embedder and fails by name on a text-only one, so
  an image with OCR text that a text-only embedder used to store as text now
  fails instead. Update the embedder before the client.
- The system `embedder.conf` now carries the measured gpu2 profile for the 16 GiB
  RTX 2000 Ada (32,768 tokens, batch 1) instead of the code default of 15,000
  tokens with batch 4, and sets `TRITON_CACHE_DIR` under `/var/cache/hades`
  (s13). `hades-daemon.service` starts after `network-online.target`, which a
  LAN MCP bind needs at boot, and the proxy-only drop-in after both proxies.

- `services/pyproject.toml` declares `torchvision>=0.29.1` for the embedder.
  Jina V4's remote code builds a Qwen2-VL video processor at load, and
  transformers 4.52.4 raises ImportError without torchvision. Python Docling
  had pulled it in, so removing Docling would have broken a fresh embedder
  install. The CI lock is unchanged: no CPU test needs it. The `pillow`
  comment now says the remote code imports PIL at load (s9).
- The opt-in guided-reading browser flow (`scripts/test_guided_reading.py`)
  starts the `hades-extractor` debug binary instead of
  `python -m extraction.server`, with one worker, OCR off and a private graph
  cache. The runner flag `--reading-model-cache` (a Hugging Face cache) is now
  `--reading-models-dir` (a docling.rs models directory), and the runner
  refuses `--reading-e2e-python` without the node, Playwright, Chromium and
  models paths instead of passing `None` through. The DOCX fixture is written
  with `zipfile`, because python-docx reached the environment only through
  Python Docling, so any Python 3 runs the flow. An extractor that exits at
  startup is reported at once rather than after the 30 s bind wait (s9).
- Documents that describe the current system name `hades-extractor`, not the
  removed Python service: the README component table, `services/README.md`,
  the installation guide (with what a host still running the Python unit must
  change), the frontend-workspace direction (s8 reversed "keep extraction in
  Python"), the Docling recovery runbook (its real-model check now runs the
  opt-in Rust `formats` test), and code comments in `ingest_routing.rs`,
  `persephone/extraction.rs` and the trainer unit. The PDF layout probe says
  to install its Docling pair in a private environment, because the services
  environment no longer has it. The workstation services snapshot marks its
  Python extractor unit superseded. Dated records, audits and evidence keep
  their text (s9).
- `codebase ingest` stops when the named-graph step hits an unavailable proxy
  (`EndpointUnavailable`) instead of warning and carrying on; every later write
  would fail. Other tolerated kinds are unchanged (s12b).
- The extractor unit (`services/systemd/hades-extractor.service`) runs the
  `hades-extractor` binary instead of the Python Docling service. It adds
  `MemoryMax=16G`, `ReadOnlyPaths` for the models directory, and
  `RestrictAddressFamilies=AF_UNIX` with `IPAddressDeny=any`, since the service
  makes no outbound connections; `HF_HOME` and the `/var/cache/hades` write path
  are gone. `extractor.conf` carries the new variables, and OCR, picture OCR and
  formula enrichment are on by default. The unit also sets `TimeoutStopSec=600`,
  so a drain waiting on a long conversion is not killed at the 90 s default;
  `RestartPreventExitStatus=2`, so a configuration error is not restarted in a
  loop; a `-` on the models `ReadOnlyPaths`, so a missing directory reaches the
  binary's named error instead of 226/NAMESPACE; and `CacheDirectory` with
  `DOCLING_RS_GRAPH_CACHE_DIR`, because docling.rs's default graph cache under
  `HOME` is read-only. It drops the `arangodb` group and `LimitMEMLOCK`, which the
  extractor does not use.
- `hades-extractor` writes each upload into a 0700 directory made for that
  request instead of one directory made at startup. systemd-tmpfiles ages `/tmp`
  contents, so after about 10 idle days the startup directory vanished and every
  upload failed until a restart. The LaTeX unpack directory is now 0700 as well;
  tempfile had created both at 0777 less the umask.
- `hades-extractor` resolves relative configured paths, then moves to `/` at
  startup: docling.rs tries `.models/` in the current directory before
  `DOCLING_RS_MODELS_DIR`, so a start directory could replace the pinned models.
- `hades-extractor` admits at most 4 requests per worker at once (12 at the
  default 3 workers), counting queued, converting and passthrough requests
  together until each response is built. One more gets `RESOURCE_EXHAUSTED`
  ("N extraction requests in flight; retry with backoff") before any work is
  detached. Each admitted request held its decoded message, up to 16 MiB, in a
  detached task that a client disconnect does not release, so uploads queued
  behind busy workers were bounded only by the unit's `MemoryMax`. One ingest
  does not reach the cap at any worker count: a model-bound ingest takes at most 4
  files at once, and a legacy ingest defaults to 1. The client does not retry, so
  a refusal fails that one file, and re-running the ingest picks it up.
- `hades-extractor` refuses a passthrough file (`rst` and code) larger than the
  16 MiB message limit by its size, instead of reading it whole and failing at
  encoding. It logs a warning, without the name, for each archive member it skips
  for an unsafe path.
- The installation guide describes building and installing `hades-extractor`,
  its models and fallback fonts, the OpenSSL 3 headers a workspace build needs,
  and that an old `extractor.conf` with `HADES_EXTRACTOR_DEVICE=auto` now refuses
  startup. The managed-workspace installer is not yet wired for it.
- Correct CLAUDE.md's ingest-paths note: it listed eight extractor extensions long
  after `DOCUMENT_EXTENSIONS` grew; that list is now the authority.
- Raise the `gpu2` load profile (RTX 2000 Ada, 16 GiB) from 11,900 to 32,768
  tokens, Jina v4's documented maximum, and set its batch size to 1 (s6). Since the
  embedder stopped holding the logits and layer outputs it discards (#208), 32,760
  tokens pass on the card itself with plain and late chunking (card peak 15,596 of
  16,380 MiB), and page images followed by a 32k text peak at 15,828 MiB. Batch 1
  matches the A6000 profiles at the same ceiling: late chunking packs windows up to
  the ceiling, so a batch of four could need four times the measured activations.
  An installed profile changes only when it is re-copied from the template. The
  template now says that a VM given the card by passthrough sets
  `CUDA_VISIBLE_DEVICES=0`, since the card is the VM's only GPU.
- `scripts/check_mcp_workflow.py` speaks `2026-07-28` by default (s10): it opens with
  `server/discover`, sends `MCP-Protocol-Version`, `Mcp-Method` and, for `tools/call`,
  `Mcp-Name`, and carries the protocol version and client capabilities in `_meta`. The
  new `--legacy` flag keeps the `2025-11-25` `initialize` handshake for older servers.
  Neither mode stores or sends `Mcp-Session-Id`.
- Port the LAN MCP endpoint to rmcp 3.14, stateless in both protocol eras (s10).
  It serves `2026-07-28`, `2025-11-25`, `2025-06-18` and `2025-03-26`; no
  `Mcp-Session-Id` is minted, and a request that carries one is served rather than
  refused. `GET` and `DELETE` on `/mcp` now answer 405, SSE resume is gone, and
  tool responses are `application/json`. The 898-line session layer
  (`mcp_sessions.rs`) is deleted; its 2 MiB response bound moves into
  `mcp_server.rs` as `bound_response`, which returns
  `MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB` for an over-size
  result. The 16 MiB request body cap is unchanged; rmcp 3's own 4 MiB default is
  raised to match.
  The 25 tools keep their names, descriptions and input schemas.
- The MCP endpoint's policy now travels on each request (s10). The bearer
  middleware attaches an `Authority` extension after it accepts the token, and
  every tool reads it from the request rather than from a field set when the
  server was built, so s11 can choose a policy per credential in the middleware
  alone. A call that reaches a tool without one is refused with a JSON-RPC
  internal error and is never dispatched. Tool calls go through a `Dispatcher`
  seam whose production implementation is the pool cache plus
  `service::handle_request`, which lets the new protocol tests
  (`mcp_protocol_tests.rs`) drive the real router without ArangoDB.
- MCP tool calls now dispatch on a task detached from the HTTP request (s10),
  so a client that hangs up cannot cut a write such as
  `kg_add_edge` or `ingest_start` short. rmcp 3.14 only cancels a token that no
  HADES tool reads, and HADES detaches dispatch anyway so that no rmcp change can
  change this; every dispatch still ends within the
  60 s request timeout. A process-wide budget of 64 dispatch permits, taken
  before the pool lookup and held until the dispatch ends, bounds that work: a
  call over it gets a tool result with `isError` true and the envelope code
  `MCP_BUSY` ("64 calls in flight; retry with backoff") without being
  dispatched. Shutdown refuses new calls (`MCP_SHUTTING_DOWN`) from the moment it
  is requested, stops the listener, and waits up to 30 s for running dispatches; a
  call whose dispatch ends in that time gets its result. rmcp has its own
  cancellation token, cancelled only after the drain and a 1 s grace for those
  answers to be written (ruling R7), because cancelling it with the listener
  answered every waiting call with a bodiless 500 while its write could still
  land. A call still running at the bound gets rmcp's plain-text 500, and one
  `warn` names the count and tools left behind. The daemon then waits up to 5 s
  for the endpoint before the ingest-job drain.

### Removed

- **Breaking:** `deploy/systemd/hades-viewer.service` and the runbook's section on the
  viewer on the backend host (g9 step 4, s46). `deploy/systemd/README.md` now says how
  to install the front end on the user's own machine, and how to remove the old viewer
  from a host that ran it.
- **Breaking:** what tied `hades-viewer` to the backend host (g9 step 2): the `dump`
  command, `--db`, `--hades-bin`, `--limit`, `--password`, `--password-file`,
  `--reading-socket` and `--reading-db`, the bind to a private network address, the
  database picker and the load of a whole graph. The guided reading page is not
  served until g10 brings it back. The daemon's reading commands and the two MCP
  reading tools stay, and so does every stored reading. With them go
  `scripts/test_guided_reading.py` and `.cjs`, `scripts/benchmark_viewer.py`, and the
  `--reading-*` flags of `scripts/test_isolated_database.py`, which all drove the old
  viewer.
- The Codex chat in `hades-viewer` (g9 step 2): the chat panel of the graph
  workspace, the Chat tab of the reading page, `POST /api/reading/chat`, and the
  `/workspace-chat.js` and `/reading-chat.js` assets. Guided reading keeps every
  other action. An old link with `conversation=` still opens, and the parameter
  leaves the address bar. The reference tray stays and is copied as text; the
  packet's note now says only that source excerpts are evidence, not
  instructions.
- The Codex chat runtime behind it (g9 step 2): the daemon commands
  `reading.chat` and `reading.exchange_context`, the MCP tool
  `reading_exchange_context` (the endpoint now lists 27 tools, the two of
  the home map included), the `reading_chat` config block and
  `HADES_READING_MCP_TOKEN`. A config with
  `reading_chat.enabled: true` is refused by every `hades` command, with a
  message that names the block to remove. A block that is off still loads and is
  ignored. The rows in `hades_reading_conversations` and
  `hades_reading_exchanges` are not touched, and `db_get` still returns them by
  key.
- The Codex chat's scripts and documents (g9 step 2): `docs/codex-reading.md` and
  three screenshots of the chat, `scripts/probe_codex_reading.py`,
  `scripts/test_reading_chat.cjs`, their fixture and test, and the
  `--reading-chat-*` flags of `scripts/test_isolated_database.py`. The original
  investigation, `docs/specs/codex-reading.md`, stays as history.
  `scripts/tests/test_codex_removed.py` fails when a file outside its list names
  Codex.
- **Breaking:** `--dimension` and `--metric` of `hades db create-index`, and
  `dimension` and `metric` of `db.create_index` (s32). A call that still sends one is
  refused. The dimension is read from the stored rows and the metric is cosine.
- The config keys `vector_index.default_n_probe`, `vector_index.metric` and
  `vector_index.auto_n_lists`, which nothing read (s32). A file that still has them
  loads, and they have no effect.
- **Breaking:** the `hades_core::db::vector` module, which nothing in the workspace
  called (s32). `db::vector_rank` is what search uses.
- The Python Docling extractor (s9). `hades-extractor` (s8) serves the same
  contract on the same socket, and the shipped unit already ran it. Gone:
  `services/extraction/`, its tests (`test_docling_backend.py`,
  `test_docling_formats.py`, `test_extraction_ownership.py`,
  `test_latex_limits.py`, each ported to `crates/hades-extractor` in s8),
  `docling` and `docling-core` from `services/pyproject.toml` and the CI lock,
  and with them 62 more packages the lock held only for Docling (the lock was
  regenerated with its recorded command, and every remaining pin is
  unchanged), and the `install-extractor` make target, which substituted
  `@SERVICES_DIR@` into a unit that now takes `@BIN_DIR@`. The wheel still
  generates the extraction stubs, because `scripts/tests/extractor_acceptance.py`
  calls `hades-extractor` through them. Parity losses, rulings and open
  questions are in `docs/specs/retire-python-docling.md`. A host whose
  user-level unit still runs `python -m extraction.server` must move to
  `hades-extractor` before it pulls this.
- Remove duplicate command-local format definitions, preserving the global
  formatting option, export's documented jsonl default, and `embed text -f raw`,
  which is refused as a usage error on every other command (#164, #186).
- Remove the unused public incoming-call hierarchy method and its dead fixture
  branch; outgoing-call behavior remains covered (#179, #186).

### Fixed

- A document file whose name is no legal ArangoDB key can be ingested (s38). A
  name holding a space, `&`, `#`, `?`, a non-English letter or another character ArangoDB
  does not allow in a key, a path too long for one, and a file named only like
  a version (`v2.pdf`) were refused, or before s37 stopped the request task.
  Such a file now gets a readable key ending in a short digest of its path:
  `notes/My File.pdf` is `notes_My_File__c455e3f3833c0ab6`. A key that a
  document could be stored under is unchanged, so ingesting an existing tree
  again finds each document where it was, with one exception below.
  - Legal keys of 245 to 254 bytes take the digest form too. Not even a picture
    could be stored under one, because `<key>_fig_0_emb` passed 254 bytes. A
    kept key of 240 to 244 bytes can still be too long for a document with
    text or many passages, and fails as before.
  - A name, or an `--id`, that ends in two touching version suffixes
    (`ipv6v2.pdf`, `rev1v2.docx`) is stored under the key it is looked up by,
    `ipv6`. The pipeline stripped the second suffix as well, stored it as `ip`,
    and then failed to record its source; before 2026-09-20 that was only a
    warning.
    **A database that ingested such a file keeps the old copy:** search finds
    it beside the new one, and it goes stale. To remove it, ingest the tree
    again, then list the documents with no recorded source:
    `FOR d IN documents FILTER d.source_path == null AND d.source_rel == null
    RETURN { id: d._id, text: LEFT(d.full_text, 80) }`. Rows another tool
    wrote can match too, so check each one, then run
    `hades db purge documents/<key> --force`, which removes its chunks,
    embeddings and figures as well.
  - A file named on its own whose name is not UTF-8 no longer shares the key
    `unknown` with every other one. Extraction still takes only UTF-8 paths.
  - Without `--root` a document is still keyed by its name alone, so one name in
    two directories is still refused as held by a different file.
- `db_figure` opens pictures stored from documents other than PDFs:
  DOCX, PPTX, HTML and archives (s28). Before, it refused them as
  `unavailable`: they record no page, or, for a PPTX, a slide and box that
  only a PDF region render could use.
  - It checks the source file against its `content_hash`, then converts
    the file again. The new `ExtractRequest.only_image_sha256` asks the
    extractor for only the crop whose hash matches the stored
    `image_sha256`.
  - HADES checks the hash of what comes back, so an older extractor that
    ignores the field still yields the right picture.
  - A picture the source no longer yields is refused as `changed`.
  - Only a PDF is rendered by region. A PDF picture with no region stays
    `unavailable`.
  - The extractor admits such a conversion against its render cap, not the
    `Extract` cap ingest uses, and frees it when the call is dropped while
    queued, so figure requests cannot get an ingest's files refused.
  - The source is hashed before the extractor is contacted, holding a fetch
    slot and stopping at the request deadline.
  - A file that is unchanged but no longer yields its picture, as after an
    extractor upgrade, is refused as `changed` with a detail saying an
    ingest with `force` stores its figures again.
  - Each `db_query` figure entry now carries `openable`, and `not_openable`
    names the reason (`no_content_hash`) when `db_figure` cannot open it.
- The ingest result counts skipped pictures by reason in
  `figures_skipped_reasons`, beside the existing `figures_skipped` total.
- A text-only embedder is no longer sent picture crops it would discard.
- Crop preparation runs on the blocking pool.
- Extractor refusal text in a `db_figure` refusal is cut to 200 characters.
- Corrected comments in `region.rs`: docling refuses a render wider than
  15,000 px rather than capping the page.
- The `cli-lifecycle` database contract passes again. Since s19 a refused
  degraded-enrichment ingest ends as `partial`, but
  `unified_and_remote_degraded_enrichment_is_explicit` still waited for
  `completed` or `failed` and ran into its 60 s timeout. It now accepts
  `partial` and expects it for the refused run.
- A background ingest with any failed file no longer ends on "state file error:
  Read-only file system". Each job checkpoints to its own file under
  `$STATE_DIRECTORY` (the daemon unit now sets `StateDirectory=hades/jobs`), else
  `$XDG_STATE_HOME/hades` or `~/.local/state/hades`, or
  `batch_processing.state_dir`. The file is removed when the job ends, and two
  jobs no longer share one checkpoint (s19).
- `docs/installation.md`: with MCP on, the daemon's default database is served to
  every token holder, so the guide no longer leaves `_system` there, and the
  system embedder install names three requirements found on VM 180: relabel
  copied files for SELinux, name the model directory `jinaai--jina-embeddings-v4`,
  and keep the Triton cache writable (s13, `docs/evidence/vm180-services-2026-12-17.json`).

- `hades-extractor` scanned test `unreadable_page_logs_a_fixed_category` no longer
  flakes (about 6 runs in 40 saw empty log capture). The capture used a
  thread-scoped subscriber, which loses to the tracing callsite-interest cache
  when another test thread reaches the `warn!` first. The test binary now
  installs one global subscriber that writes to a per-thread buffer.

- A pinned client keeps `PROXY_REFUSED` or `DATABASE_UNAVAILABLE` when the body
  of a marked proxy reply (403 `refused`, 502 to 504 `upstream-unavailable`)
  cannot be read (too large, past the deadline, or cut off). The read failure is
  in the error text; the size limit and deadline are unchanged, and unmarked or
  complete replies behave as before (s12b).

- With `database.sockets.fallback` off, `readonly` and `readwrite` naming the
  same socket in different spellings (`/run/x/./a.sock` and `/run/x/a.sock`, or
  doubled separators) are refused as duplicates. The comparison is lexical, so a
  socket that does not exist yet is still accepted (s12b).

- `scripts/check_mcp_workflow.py` now keeps the first 512 bytes of an HTTP error
  response body in its failure message (s10), so a refusal such as an Origin 403 or a
  400 names its cause instead of only "HTTP Error 400: Bad Request".
- Stop the Jina v4 embedder holding two large tensors it discards (#208). Jina's
  forward runs Qwen2.5-VL's generation forward with `output_hidden_states=True`: it
  projects every token onto the 151,936-entry vocabulary and keeps all 37 layer
  outputs, then reads only the last layer. The loader now replaces `lm_head` with an
  identity and binds a copy of `get_last_hidden_states` that returns the generation
  output (now that same final hidden state) without retaining every layer; image
  inputs, the multimodal rope index and LoRA task routing are untouched. Vectors are
  bit-identical on whole documents, code, a query, a padded batch, late chunking and a
  rendered PDF page through the image path, and no weights, parameter names,
  precision digest or embedding-space identity change. Peak allocation at 17,840
  tokens fell from 18,947 to 10,112 MiB; 32,768 tokens now peak at 12,970 MiB and pass
  under an allocator cap simulating the 16 GB RTX 2000 Ada, whose ceiling was 11,900,
  and on the card itself 32,760 tokens pass at a 15,596 MiB card peak of 16,380 MiB
  while the shipped code ran out of memory at 11,892. A model whose head or method is
  not where expected is refused, not served at full cost. Profile ceilings are
  unchanged until bisected with the change.
- Admit the next ingest job over a tree as soon as the previous job's outcome is
  readable (#225). The daemon held the tree's admission until the terminal record's
  write returned, so a client that read `completed` or `failed` and started again at
  once could get "an ingest already owns this tree", with no job ID. The reaped child
  now frees its tree and concurrency slot before that write; shutdown still waits for
  the write. Since finishing jobs sit outside the concurrency limit, the admission
  check for unfinished records asks for one row more than the jobs the service holds,
  so owned records cannot hide one that needs reconciliation. Found as an intermittent
  `profiled_jobs` failure in CI, whose test now prints the whole reply when a start
  returns no job ID.

- Close the db setup follow-ups (#225). `hades db setup run` refuses a bad operation
  ID, database name or ArangoDB username, a `setup.ledger_root` with `..` components,
  and an absent configured database socket before it contacts the provider. Before,
  these surfaced only after `verify` had loaded the model. `db setup diagnose` of an
  operation the ledger does not hold now matches `inspect`: `"success": false`, exit
  1, still carrying the advisory report. A fresh ledger root reads as no operation
  rather than an error, and is not initialized. The `db setup` row of the
  daemon-protocol table of CLI-only commands is aligned with its columns. The
  lifecycle contract proves a refused request leaves the setup ledger byte-identical.
  New unit and contract cases pin the empty graph id in `reading__nodes` and
  `reading__edges` as not data-owned. They also pin a schema that appears inside the
  marker window as held at `needs_reconciliation`, step `marker`.

- Close the verified server follow-ups (#225). A SIGTERM that reached
  `embedding.verified_server` after `serve()` replaced the default action but before
  uvicorn installed its own handlers was ignored, so the unit kept serving after a
  stop; the handler now asks the server to exit. An error probing or removing the
  socket after serving is now one line on stderr, the exit code unchanged, rather than
  a traceback and exit 1; the stale socket is left for the next start's check.
  A server that uvicorn returned from without ever serving now exits 1 with one line
  instead of 0, which systemd read as a deliberate stop. Private paths no longer reach
  the journal: socket refusals name the directory by role or depth, a missing registry
  by its option, a start-time `OSError` by its strerror and file name, and uvicorn's
  "running on unix socket" line shows `<private dir>/` in place of the socket's
  directory. `scripts/qualify_verified_server.py` refuses a checkout with uncommitted
  changes to tracked files, since its report names `HEAD`; requires the status after
  planning to report the space still loaded, and the plan to be non-empty; and refuses
  an existing `--output-dir` in one line instead of a traceback. New tests cover the
  idle monitor staying off from `HADES_EMBEDDER_IDLE_TIMEOUT=0`, the CLI refusing an
  unsafe socket parent, a world-writable ancestor, and a symlinked socket parent.
  `services/README.md` lists which embedder variables the verified server applies and
  which it ignores, and why its unit omits `PrivateTmp=`.

- Tolerate ArangoDB 1200 on concurrent reading graph creation. ArangoDB 3.12 can
  report the losing side of two concurrent opens as a write-write conflict on the
  `_graphs` primary index, which escaped `reading::open` beside the already tolerated
  1925 and 1210 (CI run 42844488455 on #254). The existing definition is still reused
  only when it matches. The test setup proxy can now answer a chosen status and
  errorNum after forwarding the real request.

- Detect enabled embedder instances when `list-unit-files` reports only the
  indirect template. Discover persistent/runtime enablement links independently
  of profile files, validate batched state queries, and report discovery or
  rollback errors instead of assuming missing output means disabled.

- Preserve managed code symbol IDs across line moves and unambiguous declaration
  reordering, keeping authored and cross-file references intact. Validate existing
  symbols before planning; match scoped names, full Rust impl headers, compiler
  identities and declaration roles; permit unique identity upgrades through nested
  owners and allocate fresh keys for new-symbol
  collisions. Refuse ambiguous changes or symbol retirement. Public code ingestion
  remains gated (#225).

- Pin CI's protoc 23.4 archive and checksum instead of relying on release-list
  discovery, which can fail before Rust and database checks begin.

- Preserve each interrupted reading request independently across later saves and
  browser tabs. Open accepted relationships and basis links as edges in the graph
  viewer, with their real endpoint selected.

- Separate reading event keys by the full session/request identity while keeping
  legacy retries valid. Scope interrupted browser actions to their database and
  reject writes from tabs whose database no longer matches the viewer.

- Keep authorship exports at one session revision during concurrent writes, and
  load saved readings and retry controls even when the extractor is unavailable.

- Save boundary drafts before entering Read, keep unsaved fields through failed
  actions and polling, and explain the specific requirement blocking a stage.

- Match extraction RPC limits to the guided-reading upload limit and persist
  malformed or unavailable reading surfaces as recoverable failures. Reject
  empty viewer credentials in every mode, prevent late polls from undoing newer
  state, and clean up the browser-test process group on timeout.

- Align the guided-reading PDF text layer with the rendered page so pointer
  selection targets the visible text. Disable classification during Bound and
  explain how to enter Read before saving highlights.

- Make Docling the primary document converter with pinned 2.126.0/core 2.96.0
  dependencies, complete-status validation, linked captions, formula policy
  metadata, and registry-aligned format routing. Remove automatic PyMuPDF fallback
  and reject legacy degraded responses at the Rust client. Add real-converter
  gRPC tests and explicit inventory/re-extraction guidance, preserving stored
  fallback content unless `ingest --force` elects replacement (#210).


- Keep appended ingestion annotations out of glossary definitions and their
  evidence. Precompute illustration coverage for content and citation mapping,
  avoiding repeated full-entry scans on large graphable documents.

- Count Markdown tabs by indentation column, accept tabs after heading markers,
  and keep quote markers inside outer code fences literal during graphable import.

- Accept indented graphable headings without interpreting blockquoted code as
  graph structure. Keep repeat imports stable when database JSON readback
  represents an exact integral float as an integer, while rejecting value edits.

- Preserve separate unbulleted glossary definitions, accept YAML comments, and
  keep indented fenced examples out of graphable structure. Batch import retry
  comparisons while retaining atomic writes and conflicts on authored edits.

- Preserve parent navigation for semantic hits with missing chunk indices,
  accept legacy numeric-string indices, expand search hits once, preserve newer
  selections during slow loads, and retain library elements during selection.
  Correct the viewer's authentication and database-scope documentation.

- The WeaverTools adapter reads graph records under `experiments/` beside
  `docs/`, and citations from each probe's `code/` as from `crates/`, pruning
  `results/` at any depth the way WeaverTools' census and `.hadesignore` do.
  `schema.yaml` gains `wt_experiments` and `wt_probes`, and `parent`, `asserts`
  and `declared-in` admit them. The writer now refuses, before any write, a node
  kind with no collection (it used to print "skipping" and succeed) and an edge
  outside its relation's endpoint lists or naming an undeclared node (it used to
  land in `wt_assertions`). Citations resolve against assertions only, as the
  census resolves them, so a header naming a crate or term is reported dangling
  rather than written as an edge. Existing graphs need a rebuild into a fresh database
  rather than an in-place refresh: `WeaverTools_v8` should show +21 assertions,
  +21 `asserts`, +1 experiment, +1 probe, +1 `parent` and +71 `cites` over v7
  (#198).

- The WeaverTools adapter no longer falls back to `root` when `ARANGO_PASSWORD`
  is set and `ARANGO_USERNAME` is not: it refuses before sending a request and
  names the missing variable. Backend failures now report the HTTP code and
  `errorNum` (never `errorMessage`, which can quote a query), an authentication
  failure names the user sent, and the CLI prints the cause instead of a bare
  "failed". A non-JSON error body (a proxy's HTML 401) no longer escapes as a
  bare parse error that loses the HTTP code. The adapter README sets
  `ARANGO_USERNAME=hades`, and the rebuild runbook notes it after its verbatim
  record of the 2026-09-22 run (#199).

- `hades codebase drift` no longer reports raw-text rows as stale when the
  ingest's `--unparsed-ext` is omitted: it reads the extensions of rows stored as
  raw text from the graph and discovers them itself, and an explicit
  `--unparsed-ext` adds to that set (#164).

- Retire stale libclang call edges: a C, C++ or CUDA call removed from the
  source now disappears on the next successful re-ingest, because the
  relationship stage replaces the libclang `calls` edges of every file libclang
  analyzed, for targets within the run. A file libclang could not analyze keeps
  its earlier edges, and so does a call into a file outside a partial run
  (#194).

- Recognize WeaverTools front matter by its shape rather than its key syntax: a
  leading `---` block is front matter when a `---` or `...` closer follows within
  200 lines and every non-blank line between could be YAML (a comment, a key, a
  list item, a flow collection or an indented continuation), so blank lines,
  comments and flow styles are recognized, and a leading thematic break followed
  by prose keeps its headings (#189).

- Describe the enforced provisioning boundary: the MCP instructions, CLI help,
  `mcp-deployment.md`, ontology section 8.4 and `daemon-protocol.md` said
  `ingest_start` and `db_schema_init` could write any served database and that
  seeding replaced a schema, which #193 made false. `db.schema.init` is also
  listed under its wire name and Provisioning tier (#193).

- Validate and project db.get on the server with real-database coverage, reject
  malformed orientation attributes as query errors, and recognize BOM/YAML
  front matter, including quoted keys, without suppressing headings after
  thematic breaks (#186).

- Project db.get and orientation samples in AQL before transfer (#170), reuse
  one repository Git observation across admission and all ingest phases (#171, #186), and exclude YAML
  front matter from adapter heading provenance (#174).

- Reject the degraded-enrichment override for named-file ingestion before job
  creation, include explicit clean-enrichment fields in document results, and
  name the applicable override in semantic-request failures (#185).

- Bound degraded enrichment diagnostic samples by entry count and serialized
  bytes, remove duplicated unified failure lists, and preserve exact totals so
  accepted runs do not overflow job capture solely from failure diagnostics (#185).

- Give enrichment ownership of semantic edges by request identity, preserving structural fallback and pruning invalid endpoints after skipped stores; distinguish source macros, explicit cfg module paths, and malformed document-symbol responses (#179).

- Keep analyzer preflight probes executable from a checked-in launcher, avoiding transient text-file-busy failures while preserving process-lifecycle assertions (#179).

- Report and retry failed Rust/Go semantic requests once after the file's other requests; refresh content while retaining affected prior semantic edges, recognize positively proven cfg-inactive NoCalls, and require explicit degraded-enrichment acceptance for remaining failures (#179).

- Parse CLI indexed-lookup values as JSON, preserving strings, numbers and booleans and rejecting malformed JSON (#173).

- Align WeaverTools system identifiers/tags, Rust/CUDA/Python header census,
  and declared relation endpoint collections with Document Format v0.24 (#175).
- Preserve each declared WeaverTools node’s source stanza line and enclosing
  Markdown heading across every adapter node collection (#174).
- Validate inbound-remap and preserved-target cursor snapshots with the common
  completion contract, and warn when clean LSP EOF abandons pending requests (#164).

- Record the fresh scratch rebuild and incremental TOML scope alignment,
  verified live counts except for the documented rust-analyzer calls variance,
  verified edge integrity, assertion-key compatibility warning,
  and inspected configuration locations for the unexecuted cutover/rollback.

- Resolve cross-file edges only to stored primitive symbols, break candidate ties
  deterministically by path and key, and identify missing relationship endpoints.

- Persist LSP enrichment in size-bounded whole-file transaction groups, keeping each
  file’s symbols, outgoing edges, analysis metadata and symbol count atomic under
  the existing 32 MiB transaction cap.

- Keep LSP notification retention bounded without closing pending requests on overflow,
  log transport close reasons, and clarify recovery when relationship endpoints are missing.

- Store document embedding model, model hash, and dimension for strict semantic search
  validation; distinguish missing metadata from incompatible metadata and invalid vectors.
  Existing rows are not upgraded automatically: ordinary ingestion skips unchanged files.
  After upgrading the writer, an owner-authorized rebuild must cover the entire affected
  corpus (for example, `hades --db <database> ingest <corpus-path> --force`), since any
  remaining row without metadata causes search to fail. Corpus rebuilds remain a separate
  operator action; this change performs no migration or backfill.

- Accept complete validated embedding-window retry recovery while retaining
  terminal failures and atomic file-replacement protections (#157).
- Reject malformed prune count acknowledgments and report potentially committed
  earlier deletions instead of successful zero counts (#155).

- Return structured PE-API errors with required codes and safe public messages,
  including oversized inputs and backend OOM failures (#153).
- Correct codebase ingest and drift help to describe content-hash skipping,
  embedding backfill, and guarded Go enrichment instead of stale symbol-hash rules (#12).

- Restrict Python import symbol targets to the requested local module, preventing
  unrelated same-name definitions from becoming resolved graph edges (#149).
- Fail retirement when authored-edge deletion fails or returns an invalid count,
  and disclose potentially committed earlier deletions (#147).

- Reject incomplete, malformed, or mismatched graph-update destination selections
  instead of treating them as successful missing-only no-ops (#144).
- Preserve batch task panics in results, failure progress, and resume checkpoints
  regardless of when the task completes (#141).

- Publish the private LSP deadline test PID marker atomically so CI cannot read
  an empty readiness file before the child writes its identity.
- Fail document ingestion when source metadata cannot be persisted, and retry
  failed checkpoint entries on explicit batch resume (#137).
- Require complete, valid import acknowledgments at every schema application
  stage and disclose potentially committed earlier operations on failure (#135).
- Prevent compliance reports from passing when smell definitions are missing or
  required embedding probes fail; retain evidence diagnostics (#133).

### Added

- Preserve malformed graph-update destination-selection parser reproductions
  for the epic #12 audit.
- Trace graph-embedding command contracts, export/session boundaries, and remaining
  runtime verification gaps for epic #12.

- Record a real private-database reproduction of ingestion reporting success
  after its source metadata patch is rejected (epic #12).

- Preserve private schema-apply acknowledgment failure reproductions (#135).
- Record isolated CLI reproductions of passing compliance reports with missing
  definitions or failed embedding probes (#12).

### Security

- `hades-extractor` refuses to start, with exit 2, when it cannot divert library
  stderr to `/dev/null`. It logged a warning and served anyway, so docling.rs and
  ONNX Runtime output that quotes a document (a sheet name, an epub part, a
  guessed encoding) could reach the journal. Exit 2 is the unit's
  `RestartPreventExitStatus`: the failure is in the environment the unit sets up
  (its sandbox or descriptor limit), and a restart meets it again.
- `hades-extractor` reads a `.json` as text, as it reads code, and never hands
  one to docling.rs. docling.rs's docling-JSON backend read every file a
  picture's `image.uri` named, absolute or relative, despite
  `fetch_images(false)`, and picture OCR put its text into `full_text`: any file
  the service user could read, past the MCP ingest roots, and a `uri` naming
  `/dev/zero` or a FIFO was read without bound. A DoclingDocument, notebook or
  Box Note saved as `.json` now ingests as its raw JSON text rather than as
  structure; Python converted docling JSON, so that is a parity loss. HADES's
  routing and the Capabilities lists keep `.json`, and its reading view is one
  json code block holding the text, under the same 4 MiB cap. JSON that still reaches
  docling.rs (no extension, or one it does not know) is detected by docling.rs's
  own format resolution and refused (INTERNAL, "Unsupported format: docling JSON
  input is not accepted"), and the converter restricts docling.rs to every other
  format, so no path inside a conversion reaches that backend. Notebooks
  (`.ipynb`) and Box Notes still convert; their backends read only the file's
  own bytes.
- `hades-extractor`'s reading view refuses a node reached through two parents as
  a schema error, and checks its 4 MiB cap as blocks accumulate. The walk guarded
  only the ancestor path, so a node shared by two parents was walked once per
  path, exponential for stacked diamonds, and the cap was measured only after the
  whole view was built.
- `hades-extractor` logs an unreadable PDF page during scanned detection by a
  fixed category (`decode`, `decompress` or `cap`) instead of lopdf's error text,
  and no longer bridges library `log` records (lopdf, html5ever, usvg, calamine)
  into the journal. Both can quote bytes from the document.
- The MCP endpoint now enforces `Origin` validation with an empty allowlist by
  default (s10). A request carrying an `Origin` header is refused with 403 unless it
  matches `--mcp-allowed-origin` (repeatable or comma-separated), else
  `HADES_MCP_ALLOWED_ORIGINS`, else `mcp.allowed_origins` in `hades.yaml`; the first
  non-empty source replaces the others. Entries are `scheme://host:port`,
  `scheme://host:*` or `null`; a port-less or unparseable entry stops startup, and the
  effective list is logged once. Validation matches what rmcp 3.14 can match: scheme,
  host and `null` are lowercased and the normalized list is what startup logs; a
  port must be all ASCII digits; empty or `-`-edged host labels are refused; and a
  bracketed host must be an IPv6 literal, with an optional RFC 6874 `%25` zone id, so
  `http://[zz]:80` stops startup instead of being dropped by rmcp. Requests with no
  `Origin` (agents, curl) are unaffected and still need the bearer token.

- The MCP endpoint answers any `/mcp` request that is not HTTP/1.0 or HTTP/1.1
  with 505 HTTP Version Not Supported, before the bearer check and before the
  body is read (s10). Feature unification enables hyper-util's `http2` here, so
  the listener accepted h2c with prior knowledge, and one admitted connection
  could multiplex many requests past the 64-connection cap, each buffering a
  response of up to 2 MiB. Held to HTTP/1.x, a connection is one request at a
  time.
- Restrict provisioning writes to provisionable databases: `ingest.start` and
  `db.schema.init` now refuse any database whose name matches no provisioning
  prefix, named or defaulted, on every transport. Previously the prefix gated
  only `db.create_database`, so one MCP `db_schema_init` with no `db` could wipe
  the endpoint's default production schema. `db.schema.init` also refuses a
  populated `hades_schema` (new error code `CONFLICT`) instead of truncating it;
  only `hades db schema init --force` replaces one (#193).

- Reject WeaverTools adapter HTTP redirects before forwarding credentials or
  graph writes beyond the configured database endpoint (#66).

- Require a scoped ArangoDB signing key in the fresh-VPS harness and installation
  instructions; remove the package-authentication bypass recommendation (#60).

- Enforce atomic detached-ingest admission across served databases and overlapping
  source trees; fail closed on admission errors and retain slots through cleanup (#51).
- Own ingestion process groups through startup, request disconnects, PID-write
  failures, supervision panics and daemon shutdown; reap children before releasing
  admission, with private concurrency and descendant-cleanup contracts (#51).
- Capture ingestion output through bounded asynchronous pipes instead of shared
  temporary files; fail explicitly on overflow, malformed JSON and runtime expiry (#51).
- Persist ingestion phases with per-daemon ownership and bounded retries; report
  unowned unfinished records as requiring reconciliation, including after restart,
  while refreshing completed jobs to avoid a stale-status race (#51).
- Preserve resolved ingestion configuration and credentials through bounded sealed
  descriptors; reject invalid canonical paths before job-record serialization (#51).

- Bound viewer CLI child output and runtime, retain process admission through
  cancellation cleanup, and prevent child diagnostics from entering HTTP errors (#52).
- Bound viewer graph accumulation, JSON serialization, concurrent connections
  and request/socket lifetimes (#52).
- Handle viewer SIGINT/SIGTERM before discovery; cancel and reap owned child
  groups on shutdown, with real private HTTP/disconnect and router contracts (#52).
- Verify viewer cumulative graph budgets, HTTP 503 admission/readmission and
  whole-request deadlines; preserve a resource-limited slow-reader measurement (#52).
- Require Admin authority for filesystem smell scans; route the MCP smell report
  to bounded, database-only recorded associations (#49).

### Documentation

- Add `docs/specs/proxy-only-arango.md`, the design for plan step s12b: the
  arango-unix-proxy routes HADES needs (named graph creation, stream
  transactions, database creation), a `database.sockets.fallback` setting that
  stops the fallback to the direct socket and TCP, and the proxy deployment on
  the deployment VM.
- Add the plan step s10 design `docs/specs/mcp-rmcp3.md`: port the MCP endpoint to
  rmcp 3.14 and the 2026-07-28 specification, stateless for both protocol eras, with
  per-request authority from the HTTP layer and a startup-validated Origin allowlist.
  Its status line and status-code table now describe what was built, including the
  505, 503 and body-read 400 rows and the shutdown outcomes (ruling R7).

- Document the stateless rmcp 3 MCP endpoint (s10): `docs/mcp-deployment.md` now
  covers the protocol eras, the status-code table, the Origin allowlist and how to
  read a refusal, the 64-permit dispatch budget, the shutdown sequence and what a
  client sees at each step, and the list of changes for existing clients. It also
  records that the ingest-job shutdown wait is unbounded, so a long ingest can
  outlast systemd's default 90 s stop timeout, and that an empty flag or
  environment value cannot empty a list set in `hades.yaml`: that takes editing the
  file. `daemon-protocol.md` states that MCP authority is attached per request.

- Refresh the README around the human-agent workspace, guided reading, MCP,
  graphable import, and source retrieval. Separate system installation into its
  own guide and distinguish mapped content from semantic retrieval readiness.

- Document structural-vector provenance and refresh boundaries, including
  ingestion retention differences and remaining audit verification (#12).

- Record private CPU training cancellation and queued-prefetch cleanup
  reproductions, with explicit outcome and scheduling limits (#77).

- Freeze a revision-bound code-search corpus and candidate questions, with private
  Git snapshot contracts, lossless passages and token-budget preflight evidence (#12).

- Verify one actual historical WeaverTools backup in a private bounded restore,
  retaining aggregate results and replay instructions with current-coverage limits (#63).

- Freeze reproducible, hash-bound passages for the private paper-research corpus;
  add a bounded preparation utility and source-offset/privacy contracts (#12).

- Confirm `Bastion/` as the paper-research audit corpus and record the private,
  versioned snapshot protocol without publishing draft contents (#12).

- Define candidate code-search and paper-draft research workloads, version-aware
  evidence judgments and remaining retrieval acceptance requirements (#12).

- Record the live daemon artifact/compiler provenance and explicit source-mapping
  limitation; refresh packaging and additional audit-remediation status (#12).

- Preserve the epic #12 baseline audit reports and reproductions, and add an
  evidence register distinguishing merged fixes, deployment state and remaining
  full-audit acceptance work.

- Map all five crates and Python service/adapter packages to recorded audit
  evidence and remaining API, cancellation and component review scope (#12).
- Record the active database authentication boundary and a private 11-case ACL
  matrix; clarify that reader/writer routes share credentials and permissions (#74).

### Changed

- Fill the README's omissions (#225): the H1 is now "HADES"; a "Managed (model-bound)
  databases" section names the verified provider, model registry, setup ledger and
  profile admission and links their configuration, designs, recovery and backup
  documents and the laptop runbook; the Codex reading desk and long-document embedding
  are linked; and the capability table lists managed databases.

- Tolerate data-owned collections in a managed workspace's setup inventory (#225):
  `hades_schema`, `hades_reading_*`, and the reading desk's `reading_<id>_nodes` and
  `reading_<id>_edges` no longer make identical setup retries fail or `diagnose`
  report `SchemaNotVerified` once the ownership marker exists. Setup never
  validates, counts, indexes or repairs them; any other unknown collection is still
  refused. A database holding any of them before the marker is still refused; when
  one appears between database creation and the marker, the refusal now reads
  "unmarked database contains user collections" in place of "workspace contains
  collections outside the confirmed setup schema".

- Raise the laptop embedder's operating ceiling from 4,096 to 20,000 tokens after a
  real-prose bisection (23,000 passed, 24,000 ran out of memory), recorded in
  `docs/installation-thinkpad.md` with evidence under `docs/evidence/`.

- Managed document writes require persistent `parent_key` indexes on chunks and
  embeddings. Existing workspaces retain search and no-op admission; explicitly
  provision the two non-unique indexes explicitly before further writes, following
  the additive commands in `docs/specs/recoverable-workspace-setup.md`.
  Setup recovers missing indexes at older Verify/Publish checkpoints only while
  all owned data collections are empty, and leaves Ready workspaces untouched.
  The canonical code schema now declares all seven `file_key` indexes (#225).

- Ingest the document portion of mixed trees under documents-only model profiles,
  reporting skipped code in `disabled_by_profile.code` and retaining `profile_pin`
  in managed results. Empty or disabled-only trees validate document policy,
  storage and options before returning a no-op without foreground model services.
  Refuse unsupported code-enabled background trees before creating job history,
  and omit readiness claims when profile revalidation fails (#225).

- Expand H.A.D.E.S. as Human Augmented Data Exploration System in the README and
  workspace branding. Record human-led highlighting, source-contextual IS/IS-NOT
  boundaries, and reviewed connection proposals as the guided-reading direction.

- Build codebase file rows through one schema for semantic, structural and text
  analysis: always include matching `path`/`rel_path`, preserving the existing
  parser-only metrics and raw-file merge behavior (#172).
- Omit bulk text and vectors from get, recent, traversal, neighbor and shortest-path
  vertex results by default; expose explicit `fields` projection through daemon,
  MCP and CLI without changing operation access tiers, and document all six
  selectors in the model operation vocabulary (#170).
- Build resolver candidate ordering once, share Python index construction, and
  require explicit completed cursor acknowledgments across persistence (#164).
- Standardize CLI format selection: **breaking**, `-f` now means format on
  `ingest` and `codebase ingest`; use long-only `--force` for reprocessing.
  Correct missing-database stats, smoke checks, clean LSP EOF logging, and
  expose structural-fusion disposition and missing smell collection context (#164).

- Reconcile epic #12 acceptance evidence after worker, document and analyzer
  fixes, and retain sanitized deployment metadata with explicit provenance limits.

- Refresh epic #12 evidence dispositions, revision-bound coverage and remaining
  independent retrieval, deployment and operational acceptance work.

- Require coordinated trainer/client upgrades for the session-ownership RPC
  contract; legacy unowned requests fail closed (#42).

- Calibrate search admission against full-handler memory pilots; release normal
  MCP request reservations after cleanup acknowledgment, retaining the replay
  window only for cancellation. Add creation-cancellation and body-timeout
  regressions (#22).

- Enforce MCP's 16 MiB body limit before SDK parsing, including chunked requests;
  cap concurrent body handling and apply a 15-second body-read deadline (#22).
  The previous Axum extractor limit did not cover the SDK's raw body collector.

- Share a 64-connection cap across Unix daemon and MCP sockets, limit Unix
  response writes to 15 seconds, and expire MCP TCP connections after five minutes
  without deleting their resumable sessions (#22).

- Exact vector search folds bounded pages into top-K results with shared
  admission and bounded embedding, detail, and structural responses (#22).
  Invalid stored vectors and incompatible model/dimension metadata fail explicitly.

- Code-file keys now include the canonical ingest root and a full path digest,
  preserving distinct dotted, underscored, Unicode, long, and multi-root paths
  (#13). Ingest rejects legacy or conflicting ownership before replacement;
  drift rejects legacy comparisons. Existing corpora require the explicit rebuild
  and rollback procedure in `docs/code-file-identities.md`.

### Added

- Trace seven native embedding/extraction command contracts and explicit
  provider, subprocess and output-file limits (epic #12).

- Trace all 18 task command contracts, including workflow, partial-write and
  session/reviewer limitations (epic #12).

- Retain private actual-CLI reproductions of orientation metadata read failures
  silently returned as empty successful results (epic #12).

- Trace status, orientation and analyzer-management command contracts, including
  failure-status and installation evidence limits (epic #12).

- Retain actual CLI/private-peer reproductions of materialization scan failures
  reported as success in normal and dry-run modes (epic #12).

- Retain an actual CLI/private Unix-peer regression for malformed graph-list
  replies being reported as an empty successful result (epic #12).

- Trace all 33 database CLI leaves through defaults, routing,
  result semantics and explicit validation limits (epic #12).

- Retain an actual CLI/disposable-ArangoDB partial-insert false-success
  reproduction and remediation with document read-back evidence (#120).

- Retain private CLI reproductions of malformed database-list and export responses
  being reported as successful, with separate remediation evidence (#118).
- Verify actual CLI CPU training/checkpoint/export and the distinct training-edge
  versus full-graph update contexts with isolated fixtures (epic #12).

- Retain a private real-CLI reproduction and remediation evidence for training
  session release racing normal runtime shutdown (#115).
- Refresh the audit fixture inventory with all 39 Rust integration targets and
  explicit Python, script, opt-in and workstation execution boundaries (epic #12).

- Verify structural-vector retention after changed parsed and parser-free source
  text using real CLI ingestion and private fixtures (epic #12).
- Record private checkpoint/graph generation and partially persisted export
  experiments for the structural-vector audit (epic #12).

- Add an opt-in private database/CPU training/export alignment contract with
  qualified node identities and reversed subset verification (epic #12).

- Inventory all visible native CLI help paths and trace embedding response-cap
  call sites for epic #12 without executing operational commands.

- Record revision-bound daemon command tiers, curated MCP exposure and transport
  response contracts for epic #12, with a reproducible static inventory, provider
  status/size-limit review and private CPU replay.

- Record the larger full-handler allocation pilot and near-limit MCP slow-reader
  memory measurement, using resource-limited isolated fixtures (#22).

- Add an opt-in disposable-database full-search-handler memory benchmark, including
  maximum result count/query text, hybrid/structural reranking, and serialization;
  cover MCP request/stream overload and session initialization/idle expiry (#22).

- Bound MCP sessions, retained requests, GET/resume streams, and serialized SDK
  messages; preserve active-request resume and clean up cancelled request caches
  independently of HTTP clients (#22). Oversized responses return an explicit
  `MCP_RESPONSE_TOO_LARGE` error. Completed-response replay remains unavailable
  with the installed SDK.

- Database clients can bound each HTTP response before JSON parsing; response
  bodies now share the request deadline instead of waiting indefinitely after
  headers. This supports the bounded retrieval work in #22.

- Gate CPU Python contracts with a hashed dependency lock and database workflows
  with a private resource-limited ArangoDB runner (#20). Replace named-corpus
  fixtures with disposable seeded databases, generate adapter fixtures locally,
  and cover the CLI graph/retrieval lifecycle with partial failure and retry.

- **`config/schemas/codebase.yaml`**, the universal code graph as data. `hades
  ingest` creates its collections and gharial edge definitions directly and leaves
  `hades_schema` holding at most the empty `meta` that `--seed empty` writes, so
  `relation_order` is `[]` and `graph::loader` scans nothing, returning a graph
  with no edges and no nodes. `graph-embed train` fails at the tensor step with
  "graph has no edges" after being handed it; `graph-embed update` fails earlier
  at its checkpoint preflight on a fresh machine, and reports success over the
  empty graph wherever an earlier run left a checkpoint in the shared default
  `--checkpoint-dir`. Neither failure names the schema. That was found in a
  domain graph and applies to every database seeded empty and filled by ingest,
  so the generic layer now has a file of its own.
  `services/adapters/weavertools/schema.yaml` stays as the worked example of a
  domain layer on top of it. Applied to a fresh `bident_v4`: 12 collections, 4 edge
  definitions, one named graph, `num_relations` 4 rather than 0.


- **`extraction.service.socket` in `hades.yaml`.** The extraction endpoint could
  only be named by `HADES_EXTRACTOR_SOCKET` or the compiled-in
  `/run/hades/extractor.sock`, which a user-level deployment cannot write. The
  variable was set in the daemon's unit file, so the daemon reached the extractor
  and a CLI run from a plain shell did not: `hades ingest` over a mixed tree
  finished its code half and returned `document_phase_error: failed to connect to
  extraction service`, with nowhere to send 83 documents. The embedder's endpoint
  has always been configurable; this is the same setting for the other service.
  Env still wins over YAML, an empty value is ignored rather than overwriting a
  working path, and `ExtractionClient::connect_at` takes the resolved value.


- **`services/adapters/weavertools/schema.yaml`**, the WeaverTools graph as data.
  `hades_schema` in that database held nothing but an empty `meta` document, so
  `relation_order` was `[]` and `num_relations` was `0`. `graph::loader` scans
  exactly the collections `relation_order` names, so structural training over a
  graph holding 13,000 edges would have loaded **zero** of them and reported
  success. The file registers all 18 edge definitions, the named graph, and the
  relation order, so the graph is reproducible from the repository and trainable.
  Applying it to the live database moved `num_relations` from 0 to 18.
- `via` and `tag` on the WeaverTools `Edge` record, and `via` in the edge key.
  `weaver-spu --seam--> weaver-harness` is declared three times in one PRD, once
  per contract papering a separate socket seam, and a key built from source,
  relation and target alone collapsed all three into one row. Three real seams
  became one, and the stored total came up two short of the corpus's 665 `edge:`
  declarations, which is how it was found. All 665 are now distinct.


- **Discovery on the MCP surface**, from a session that surveyed a fresh graph and
  reported it as the weakest part. `db_collections` enumerates collections with
  counts and types, and `graph_list` names the graphs with their edge definitions.
  Neither existed, `orient` reports collection *profiles* and so never named
  `codebase_symbols` or any edge collection, and the one call documented to
  enumerate (`db_list` with no collection) returned documents from the default
  profile instead. Both commands existed in the dispatch layer at `Internal` tier,
  which put the only two answers to "what is in this database" out of reach of the
  sessions that need them most; enumeration returns names and counts, never
  bodies, so both are now `Agent` tier.
- `db_list` takes a `fields` projection, and omits bulk text and vector fields by
  default. Three rows of one real corpus came to 53,555 characters because each
  carries the whole document's `full_text`, and eighty-three came to 2.8 million,
  which exceeded the caller's context and made the call unusable for the listing
  it was reached for. The same three rows are now 1,550 characters, and
  `fields: ["_key", "status"]` is 286.
- `db_schema_init` is exposed and moved to the `Provisioning` tier.
  `create_database` told the caller to seed with it next, and at `Admin` tier that
  instruction named a step no MCP client could take, so a provisioned client could
  create a database and not finish it.
- `services/adapters/weavertools/write_graph.py`, the half of the conformance chain
  that reaches a database. The extractor in that package computes assertions,
  terms, axioms and the `cites` edges joining code to the documents claiming it,
  and imports no database driver by design. Nothing consumed it, so `hades ingest`
  produced code nodes and document nodes with no edge between them: a graph that
  can find code and can find prose and cannot ask whether one satisfies the other.
  The writer attaches each `cites` edge to the `codebase_files` node HADES already
  created rather than to a private copy of the source list, so the result is one
  graph instead of three collections sharing a database. Node kinds get one
  collection each and relations one each, which is the notation the 2026-08-08
  graph used. The extractor's notes land in `wt_ingest_report`, because 48 sources
  owing a header and a malformed node id left in a terminal become a graph that
  reads as complete.
- The MCP server's `instructions`, which a client reads on `initialize` before it
  looks at any tool, now carry the three things that otherwise cost a round trip
  each: that `db_query` takes a collection *profile* and code and documents are
  embedded with different adapters, that traversal needs an explicit `graph` name
  because omitting it targets a `default` that will not exist, and that ingest is
  a job to poll rather than a call to wait on. The previous text predated all of
  this and said writes were "governed by database ACLs", which is incomplete now
  that a Provisioning tier exists and misleading on an instance running with
  ArangoDB authentication disabled.
- **An MCP client can build its own graph.** Three tools, `create_database`,
  `ingest_start` and `ingest_status`, behind a new `Provisioning` access tier that
  a transport can grant on its own. A local Unix peer has it by being admin; the
  network endpoint has it only when the daemon is started with both
  `--mcp-db-prefix` and `--mcp-ingest-root`, and then only inside those bounds.
  Empty bounds permit nothing rather than everything, and both refusals name what
  would have been allowed. The ceiling stays at Agent, so `db.aql`, `db.purge`,
  `db.insert` and `db.graph.drop` are still unreachable from the network: this
  grants two commands, not a promotion.
  `ingest_start` returns a job id instead of blocking, because ingests run for
  minutes and the transport caps a request at 60 seconds, so a blocking call
  would report failure for work that was still succeeding. Job rows live in the
  database being built, so they survive a daemon restart, and a row that never
  leaves `running` is reported as orphaned rather than as progress. Ingest paths
  are canonicalized before the bounds check, so `..` and symlinks cannot walk out
  of a permitted root.
- **One ingest command.** `hades ingest <dir>` walks a tree once, routes every
  file by extension through `hades_core::ingest_routing`, runs the code phase and
  the document phase against the same root, and emits a single envelope. Code
  keeps its analyzers, symbols, edges and late-chunked embeddings; documents keep
  extraction and the document profile; both land in one graph from one command.
  Files nothing claims are listed by path and reason under `unrouted` rather than
  silently skipped, which is what `codebase ingest` reporting markdown as "no
  handler for extension" and `hades ingest` handing a `.py` to docling used to
  cost. Document keys come out root-relative for free, since the root is the
  directory given. Naming files explicitly keeps the document-only behaviour,
  which is what a single paper wants, and `codebase ingest` remains for
  tree-level graph operations.
- Per-GPU embedder **load profiles**. The embedder is one templated systemd unit
  instantiated per profile, each naming the card it loads on and fixing that
  card's measured sequence ceiling, batch size and VRAM floor. Every profile
  binds the same port, so switching cards is a stop and a start with no client
  configuration change, and two profiles cannot be live at once because the
  second fails to bind. `GET /v1/models` now reports `profile`, `device` and
  `physical_device` alongside `max_seq_length`, so a client can see which card
  answered and what it will accept. `physical_device` exists because
  `CUDA_VISIBLE_DEVICES` renumbers from zero: a model pinned to the second
  A6000 reports `device: cuda:0`, and an operator reading that concludes GPU 0.
  Templates and a `hades-embedder-profile` switch command are in
  `deploy/systemd/`.
- A non-blocking `stable drift` CI job, weekly and on pushes to `main`, that
  runs fmt and clippy under current stable and warns rather than fails.
  Pinning the toolchain removed the only mechanism that ever told this
  repository a new release wanted changes, which is how CI came to be red
  from the first push and stayed there. This keeps the eventual bump one
  release wide.
- Late chunking on the code ingest path. A file's chunks are grouped into
  windows that fit the embedder's context, each window is encoded in one
  forward pass, and a vector is pooled per AST boundary, so every chunk
  vector carries the surrounding file's context instead of being encoded
  blind. `PE-API` gains an opt-in `late_chunk` request object and per-chunk
  response metadata (`chunk_index`, `token_start`/`token_end`,
  `char_start`/`char_end`). Set `HADES_DISABLE_LATE_CHUNKING=1` to fall back
  to per-chunk embedding.
- `hades-viewer` (`crates/hades-frontend`) — a local WebGL graph viewer for
  any HADES graph, plus a shared-reference channel between a human and an
  agent. Renders a named graph as a force-directed view with styling driven
  by attributes discovered from the data, expands neighborhoods on demand,
  and makes every view addressable (`?db=&graph=&node=`) so an agent can
  hand back a link to the exact node it means; right-click copies a
  briefing with the node's attributes, connections, and runnable `hades`
  commands. Depends on no other HADES crate — it consumes the CLI's
  JSON/jsonl output only. Binds loopback or a private LAN range, validates
  the Host header, and requires `--password` for any non-loopback
  bind. (#182)

- `scripts/install/test/` — container-based install validation harness.
  Builds a fresh Ubuntu 24.04 image with ArangoDB pre-installed, then
  runs the README install steps end-to-end. Catches packaging,
  ordering, and prerequisites issues without requiring a real VPS.
  Two real issues caught and fixed in the README this round: the
  ArangoDB GPG signing key is currently expired upstream, and the
  README's step ordering required the `hades` group before
  `systemd-sysusers` had created it. (#96)

- `AGENTS.md` — a self-contained onboarding guide for an agent that has
  never seen HADES, usable as a Codex `AGENTS.md` entry point or as a
  pasted system prompt. It covers what `--help` cannot say: that `db query`
  searches a collection profile rather than "the database", how the drift
  buckets relate to what ingest actually skips, and which remedies are safe
  to narrow. (#186)

### Changed

- `CLAUDE.md` rewritten against the current tree. It described two ingest
  commands, a hardcoded window budget, an extractor endpoint with no override,
  and three access tiers. It now records the single `hades ingest` front door
  and the routing table behind it, content-hash incrementality as the resync
  mechanism, the window budget read from the backend's `/v1/models`, the per-GPU
  load profiles with their measured 32,768 and 11,900 token ceilings, the
  `Provisioning` tier and the two flags that enable it,
  `HADES_EXTRACTOR_SOCKET`, and the embedding task pair on `CollectionProfile`.

- `codebase ingest` starts one rust-analyzer session per Cargo *workspace*
  rather than per member crate. Grouping keyed on the nearest `Cargo.toml`,
  but rust-analyzer runs `cargo metadata` on startup, which from any member
  directory resolves the whole workspace and returns every member package.
  Each session therefore loaded the entire workspace anyway, with its own
  cold salsa database, and the phase paid that N times sequentially -- five
  times on this repository. Grouping now walks up to the manifest declaring
  `[workspace]`, matching Cargo's own resolution, including a nested crate
  that opts out with an empty `[workspace]` table and a standalone crate
  belonging to no workspace.


- **Breaking (daemon/MCP):** `db.query` rejects `limit: 0` and `limit` above
  1000 with `INVALID_PARAMS` instead of returning an empty success or
  silently clamping. Zero previously produced `{"success": true,
  "result_count": 0}`, which an agent cannot distinguish from "nothing
  matched"; the clamp silently truncated a CLI `-n` that the pre-#187
  implementation honoured. (#187)

- **Breaking (MCP):** the `db_query` tool no longer accepts `rerank`. It is
  absent from the advertised schema and a client that still sends it gets
  `INVALID_PARAMS` naming `hybrid`/`structural` as the alternatives, rather
  than a success whose results were never reranked. (#187)

- `db.query`'s vector search refuses collections holding more than 100,000
  embeddings. The search has no vector index and materializes every stored
  vector to score it, which was the operator's own cost as a one-shot CLI
  and is a shared long-lived process's cost now that the daemon and MCP host
  the same handler. An oversized collection is a clear error rather than a
  60s request timeout that also leaks the ArangoDB cursor. (#187)

- `HADES_DEFAULT_COLLECTION` is read only by the CLI, never by the shared
  handler. Inside the daemon it is a process-wide global spanning every
  database and agent, so an operator's unit-file setting would silently
  redirect an unrelated database's search to collections that do not exist
  there and return zero results as a success. (#187)


- **Breaking (CLI):** `-g` is no longer an alias for `--graph` on
  `db graph traverse`, `db graph shortest-path`, and `db graph neighbors`.
  It collided with the global `--gpu -g`, which made clap's uniqueness
  assertion fire on every invocation of those three commands in debug
  builds. Release builds resolved `-g` to `--graph`, so scripts using the
  short form worked there and now need the long `--graph` form; `-g` is
  the global `--gpu` everywhere. `scripts/cli_audit.sh` updated. (#182)

- README **Install** section rewritten end-to-end. Drop the WIP banner
  (the procedure has been validated via the harness), add prerequisites
  (ArangoDB, Rust toolchain, protoc), fix the step ordering so
  systemd-sysusers runs before any command that references the `hades`
  group, add explicit `mkdir -p /etc/hades` and `sudo` invocations
  where they were missing, and add a verification step at the end. (#96)
- Verified by full bident_burn re-ingest after #110 landed: coverage
  reached 99.95% (2109/2110 chunks embedded). Single outlier is a
  stale chunk record from a deleted file pre-fix; AC for #98 satisfied.

### Removed

- `archive/`, which held one file: `python-hades-requirements.txt`, the dependency
  list for the Python CLI that was retired when the tree went fully native. A
  directory named for what it no longer contains is worse than no directory, and
  the file stays in git history for anyone who needs it.
- `RESEARCH_GOALS.md`, and the two references README.md made to it, one in prose
  and one in the documentation table. Deleting the file without them would have
  left a public repository with two broken links.
- `AGENTS.md`, which had been moved to `/opt/AGENTS.md` outside the repository.
  The copy left here was a second agent-guidance file with no owner, and two of
  those drift apart rather than agree.

### Fixed

- Propagate orientation sample, recent-document and index read failures with
  stage diagnostics while retaining valid empty/not-found results (#128).

- Report accumulated graph materialization execution errors as failure while
  retaining partial-run diagnostics and committed-write semantics (#125).

- Reject malformed graph-list metadata in shared dispatch rather than reporting
  empty success; preserve valid graph discovery and surface CLI/daemon errors (#123).

- Report per-document insert failures through shared CLI/daemon dispatch, with
  partial-completion diagnostics and uncertain-response handling (#120).
- Reject malformed CLI database-list/export responses and invalid cursor state;
  preserve cursor cleanup and signal incomplete streamed exports (#118).

- Await bounded training-session release on graph embedding CLI success and error
  paths before runtime shutdown, preserving primary operation failures (#115).

- Synchronize the training cancellation fixture with server-side cancellation
  before releasing its worker, preventing a client/server completion race in CI.

- Preserve WeaverTools relationship identity with full-tuple versioned keys,
  reject conflicting declarations and legacy layouts before writes, and make
  retained stale-row semantics explicit (#109).

- Reject explicit failed or malformed backend success envelopes in viewer JSON
  parsers before consuming graph data, preserving legacy omission support (#107).

- Publish LSP document-open state only after didOpen is sent; keep failed and
  cancelled reads retryable and order same-URI opens/closes independently (#102).

- Own language-server process groups through normal exit, transport failure and
  cancelled shutdown; stop descendants before reaping the leader (#100).

- Bound analyzer version probes to ten seconds and 64 KiB per output stream;
  keep ingestion probes off the async executor and clean owned process groups
  through timeout or cancellation (#96).

- Bound LSP headers, frame serialization, notification retention and pending
  admission; fail closed on inbound overflow and reject oversized sends before
  writing protocol bytes (#98).

- Apply LSP request deadlines across writer admission, transmission and response;
  clean pending requests on cancellation and close interrupted frames before reuse (#94).

- Retain ordinary and late-chunk embedding workers through cancellation and
  drain admitted work before idle or lifespan model cleanup (#92).

- Keep extraction input files and worker ownership until executor work drains
  after cancellation; reject shutdown admission and defer model cleanup (#90).

- Store document metadata, chunks and embeddings in one transaction so rejected
  replacement writes preserve the prior document (#88).

- Reject malformed stored structural vectors in lookup and neighbor requests;
  exclude invalid candidates before neighbor scoring (#85).

- Fail structural embedding export on rejected or incomplete batches, report
  acknowledged progress and reject invalid export inputs before writes (#83).

- Publish checkpoints and embedding files atomically so failed serialization or
  pre-publication I/O preserves the previous complete artifact (#81).

- Keep training RPC computation off the provider loop and drain interrupted
  operations before discarding their session or admitting a successor (#77).

- Cancel and join owned prefetch sampling jobs during explicit shutdown, with
  cooperative cancellation during edge indexing and candidate generation (#77).

- Fail conformance adapter runs on incomplete scope, incompatible collections,
  import rejections or invalid acknowledgements; report partial persistence (#68).
- Keep WeaverTools node and edge metadata within their own declaration records,
  including adjacent mixed records without blank separators (#70).

- Verify the actual daemon socket and database health in the fresh-install
  harness with bounded framing, response sizes and startup deadlines (#64).

- Select distinct document-research adapter/prompts in offline retrieval
  evaluation and reject oversized prefixed processor inputs before inference;
  record profile and token-count provenance while preserving code defaults (#12).

- Add strict retrieval judgment coverage for representative datasets: preserve
  unjudged rankings, withhold incomplete scores and aggregates, and distinguish
  unsupported no-positive cases while preserving historical seed results (#12).

- Isolate dispatch and authorization unit tests with private cursor mocks; require
  exact allowed-query results and no requests from rejected commands (#47).
- Fence the complete training-provider lifecycle with expiring session ownership;
  reject competing/stale clients and renew/release shared Rust client leases.
  Allow renewal to queue behind long operations while bounding stalled renewals
  and retaining provider-side expiry checks (#42).

- Encode bootstrap credentials safely, keep passwords and responses in memory,
  bound Unix HTTP requests, and preserve existing user grants (#44).

- Run enrichment source rechecks on blocking workers while preserving pre-write
  and pre-commit validation and transaction cancellation responsiveness (#40).

- Stage parsed and fallback file replacements before a serial database
  transaction; retain previous graph state on persistence failure and reject
  stale prepared writes. Independent transaction ownership aborts cancellation
  and callback failures. LSP enrichment commits symbols, edges and metadata
  atomically, rejects stale preparations, and embedding preparation errors retain
  the prior graph. Remap moved symbols' inbound edges in the file transaction;
  remap failures roll back replacement and overlapping moves retain their targets.
  Store cross-file relationship batches atomically, reject stale file revisions
  and missing endpoints, and propagate stage failures with their JSON summary.
  Pending parsed files retry relationships without `--force`; acknowledge stage
  completion only after its transaction commits. Keep unchanged analyzed files
  in relationship resolution with revision guards, and clear pending recovery
  after explicit raw-text downgrade commits. Verify CLI interruption during
  embedding preserves the graph and permits retry. Reject LSP enrichment when
  captured source bytes differ from the stored content hash before analysis or
  during persistence. Verify an abandoned transaction rolls back and releases
  its exclusive lock through server expiry after writer process death. Load
  preserved higher-fidelity symbols as guarded resolution targets without
  replaying their outgoing calls, including explicitly unparsed files whose
  stored language identifies the retained analysis. Preserve JSON summaries on
  Rust enrichment failure and report direct codebase-ingest failure accurately.
  Distinguish failed extraction from empty success and report rewritten files
  affected by partial workspace or file-level enrichment failure. Verify that
  racing replacement and relationship stages cannot both commit from one revision.
  Exercise full-CLI process death after acknowledged transactional chunk writes,
  checking all graph collections after server expiry and successful retry. Cover
  the real operation deadline and ensure purge errors abort before replacement writes.
  Further recovery and cancellation
  coverage remains under audit (#40).

- Build complete Python service wheels with generated RPC bindings, trainer
  modules and adapter resources; include canonical protos in source archives
  and verify installed-wheel imports outside the checkout in CI (#38).

- Allow detail rows up to the aggregate search result budget by paging one row
  with bounded envelope headroom; regenerate vector/metric provenance hashes and
  correct the retrieval seed's training-adjacency excerpt in version 2 (#22).

- Bound plain/gzipped LaTeX source bytes and the complete decompressed tar stream
  before parsing archive headers. Count rejected entries toward the member limit,
  reject duplicate normalized source paths, and read the main member directly
  without materializing archive-controlled paths or permissions. Validate raw
  PAX/GNU header sizes before metadata allocation, including on older Python
  runtimes; bound metadata bytes and count hidden extended headers (#35).

- Convert embedding tensors to detached CPU float32 before NumPy export,
  supporting bfloat16 model output and tensors requiring gradients. Conversion
  to float32 preserves batch shape and ordering, including lists of tensor rows
  (#33); float64 values can round to float32 precision.

- The embedder profile selector now persists exactly one enabled instance,
  reconciles failed/runtime-enabled profiles without restarting an already-selected
  service, validates responder identity, and attempts rollback on switch failure
  (#19). Mocked switch/reboot/failure tests and a maintenance rollback guide cover
  the procedure; matching metadata is explicitly not proof of inference health.

- AQL cursor ownership now survives caller cancellation, including cancellation
  before the first response supplies its ID. Known cursors are deleted after
  completion, malformed payloads, server errors, or timeout. Query execution and
  cleanup have explicit time budgets, with server runtime/TTL fallbacks (#21).

- Bind graph artifacts and checkpoints to versioned semantic contracts (#15):
  relation order, collection indices, feature width/provenance, construction
  policy, and architecture. Reject incompatible or legacy unverified artifacts
  before changing restored weights or graph state; only fresh initialization
  can adapt its feature width. Reserve schema-declared collection indices and
  reject vectors with unknown or mixed model identity. See training evaluation
  documentation for the explicit legacy retraining procedure.

- Correct tied-score ROC-AUC and reject unavailable/nonfinite training metrics
  (#17). Require nonempty splits and samples, propagate dense-graph sampling
  failures, and validate checkpoint selection. Add `graph-embed train --seed`
  for repeatable splits and fixed validation/test negative samples.

- Separate training adjacency from held-out link-prediction targets (#14). Split
  inverse and duplicate endpoint pairs together, serialize and return one shared
  partition, and reject invalid partitions or training on held-out edges.

- Reject embedding responses with duplicate, missing, or invalid input indices,
  nonnumeric or nonfinite vectors, unexpected dimensions, or incompatible model
  identities before associating vectors with chunks (#16). Apply vector and model
  checks to late chunking too; preserve valid out-of-order response handling.

- Training RPCs now await precondition failures and validate graph tensors, sample indices, model configuration, and checkpoint loads before replacing active state (#18). Invalid requests return explicit gRPC statuses; reinitializing a model clears the previous graph. CPU tests exercise these contracts over temporary Unix sockets.

- **A partial re-ingest no longer dangles a dependent's edges** (#9). `symbol_key`
  hashes the definition line, so a comment inserted above a symbol changes its key
  while its name and meaning stay put. The edited file is rewritten under new
  keys, a dependent whose own content did not change is skipped, and its stored
  import or call edge is left naming a key nothing holds. #8 made this fire far
  more often, since comment edits now re-ingest where they used to skip.

  The ingest pairs each old symbol key with the key that replaced it and
  re-points the inbound edges. Pairing is by `(qualified_name, position among
  symbols sharing that name)`, computed inside the rewrite where both sides are
  still knowable -- after the purge a key cannot be reversed into a name. The
  envelope gains `repointed_inbound_edges` beside the existing
  `dangling_inbound_edges`, which now means "renamed or removed" rather than
  "moved or renamed or removed".

  **A name whose count changed is deliberately left unpaired.** Position stops
  identifying a symbol when one of three `Config::new` is deleted, and a wrong
  pairing would silently attach a dependency to a definition nobody wrote --
  worse than the dangling edge it replaced. 618 groups in one real corpus share a
  qualified name within a file, so this is the common shape rather than a corner.
  A rename is likewise not paired: the edge dangles, which is true.

  **The re-point writes the canonical key rather than updating in place.** An
  edge's `_key` is `edge_key(from, kind, to)`, and the analyzer phases re-resolve
  cross-file `calls` and `implements` edges for every file in a run, skipped ones
  included, writing them under the new target's key. Mutating `_to` therefore left
  two documents for one relation, the phase's and a stale-keyed copy, which
  traversals and neighbour counts double -- worse than the dangling edge it
  replaced, because a duplicate is silent where a dangle was reported. Inserting
  at the canonical key collapses with whatever the phase wrote.

  Every read completes before any write, because the remap can chain: two symbols
  sharing a qualified name can move so that one's new key is another's old key.
  Resolving against a collection being written in the same query would drag an
  edge past its own target. That holds across the whole remap and not merely
  within a chunk -- chunking the reads to bound the bind parameter would otherwise
  reintroduce the hazard at the boundary, with the chunk holding `B -> C` finding
  the edge the chunk holding `A -> B` had just moved. For the same reason a key
  being dropped is never a key just written.

  Verified against the reproduction from #9: a comment growing above a symbol now
  reports `repointed: 2, dangling: 0` with one call edge and one import edge, both
  resolving, where it previously reported `dangling: 2` and neither resolved. A
  genuine rename reports `repointed: 0, dangling: 2`, so the guard holds. Six unit
  tests cover the pairing rule with no database, and two live tests cover the
  collapse and the chain.


- **Tree ingest skipped files whose content changed, leaving stale chunks that
  search served as current** (#7). The incremental gate compared `symbol_hash`,
  which `compute_symbol_hash` builds from sorted symbol *names* and nothing else,
  so an edit touching only comments left it identical and the file was reported
  `skipped` with `files_embedded=0`. Its stored chunks kept the old text while
  the symbol half, which rust-analyzer re-reads every run, moved on: the two
  halves of one file disagreed, and only one of them is what `db_query` reads. In
  the reported case a corpus was serving a sentence it had retired, as if current.
  The gate now compares `content_hash`.

  **Not a split gate, though that was the first plan.** The two hashes are not
  independent -- a byte-identical file has identical symbols, so `content_hash`
  unchanged implies `symbol_hash` unchanged, making it strictly stronger. And the
  decision cannot be divided per artifact, chunks on content and symbols on names,
  because `symbol_key` hashes the line number: a comment adding eight lines moves
  every later symbol's key, and chunk documents reference those keys in
  `overlapping_symbols`, so refreshing one without the other points fresh chunks
  at keys that no longer exist. Within a file the two move together.
  `symbol_hash` keeps its genuine cross-file job, deciding whether a file's
  dependents need their edges re-resolved (#183).

  This also makes an existing promise true rather than aspirational: the
  single-file refusal in `main.rs` already told callers "the ingest is
  incremental, so only files whose content hash changed are re-processed".

  Verified end to end in a throwaway database: first ingest embeds, an unchanged
  re-run skips with zero embeddings, a **comment-only** edit re-embeds and the
  stored chunk carries the new text with zero chunks holding the retired
  sentence, and a further unchanged run skips again. Two regression tests, one at
  the gate and one driving `ingest_file` twice and reading the stored chunk text,
  both confirmed to fail against the pre-fix gate.


- **`scripts/bident_burn_smoke.sh` never truncated anything.** The line ran
  `db truncate "$col" --yes`, and the flag is `-y/--force`, so clap rejected it
  and the bare fallback refused without confirmation. Both arms failed silently
  behind `>/dev/null` from the day it was written, which means every run after
  the first asserted against the previous run's rows. It passes `--force` now,
  and the script header no longer compares itself to `bident_burn`.
- **The throwaway-database harness is one definition, not two.** The first fix on
  this branch left the same shape in `hades-cli`'s test module and
  `hades-core/tests/common`, already drifting in signature, naming and fixtures,
  with "kept in step" as the only mechanism, which is the defect this branch
  exists to remove. It lives in `hades_core::test_support` behind a
  `test-support` feature, off by default and enabled through a dev-dependency
  (including a self dev-dependency so hades-core's own `tests/` can reach it),
  so nothing reaches a release build. The fixture collections come from
  `CODEBASE.all_collections()`, the list `ingest` creates from, instead of a
  hand-written copy that a ninth collection would silently outdate, and the
  third copy of the literal edge-type code `3` goes with it. A failed drop is
  now reported rather than discarded, since a leaked database is otherwise
  invisible, and the fixtures are created *inside* the spawned task so a fixture
  that fails to create cannot leak the database it was meant to be isolated in
  (found by CodeRabbit on PR #5; verified by a probe that panics inside the task
  and leaves nothing behind).


- **The critical rules named a database that no longer exists.** `bident_burn`
  held the `persephone_tasks` kanban and was dropped on 2026-09-14 with the other
  superseded databases, while both CLAUDE.md files still told a session to run
  project management against it and to target it for write tests. The replacement
  states a rule rather than an inventory, since a guidance file listing live
  databases goes stale: no database is a default, the `task` commands need a
  database and the four `persephone_*` collections created for them (only the
  smoke script does that today), and a write test creates and owns its own. A
  fourth rule carries finding 35 forward with the mechanism stated: a database
  seeded with `--seed empty` has an empty `relation_order`, over which the loader
  returns no edges and no nodes, `train` fails at the tensor step, and `update`
  fails at its checkpoint preflight or, given a checkpoint from an earlier run in
  the shared default directory, reports success.
- **Write tests get a throwaway database, dropped even on panic.** The
  `codebase_prune` harness had the right shape and is now the only one, in
  `hades_core::test_support` (see the Fixed entry above for why it is there and
  not copied per crate). Per-process name with a counter (two tests in one binary
  share a pid, and the old delete-before-create was dropping a sibling's database
  mid-run), the user from `HADES_TEST_USER`, which needs `rw` on `_system` and now
  says so; refusal to create is a failure under `ARANGO_TESTS=1` rather than a
  silent skip. `arango_cache`, `codebase_retire` and `codebase_prune` run on it.
  `codebase_ingest`'s live tests drop their dead `bident_burn` default and require
  `HADES_TEST_DB`, failing loudly in strict mode rather than skipping green.
- **The `codebase_retire` regression guard for #158 had never run.** It skipped
  whenever its target database lacked the codebase collections, which was always,
  and reported success. On a real database it failed at once: the sweep binds all
  four codebase edge collections and maps ArangoDB's 1203 (collection not found)
  to an empty result, so a fixture without them makes the sweep report nothing.
  The harness creates them. It passes, for the first time.
- On the two failing test targets: they were **already failing before that
  database was dropped**, under `ARANGO_TESTS=1`, on the socket default
  `/run/arangodb3/arangodb.sock`, which a user-level deployment does not have; a
  bare run returned five green skips. `ARANGO_SOCKET` names the socket.
- The README claimed the smoke script "never touches `bident_burn`", true and
  useless once that database was gone, and `cli_audit.sh` is still hardwired to
  it. The README says so. `arango_transport`, `arango_crud`, `arango_index` and
  `arango_query` also still name it and need a seeded `persephone_tasks`; they
  wait for the Persephone pass.


- **The WeaverTools extractor no longer decides its own scope.** It walked a
  hardcoded `docs/` root with a hardcoded `process/` exclusion while `hades ingest`
  walked `.hadesignore`: two implementations of one rule, agreeing by coincidence of
  intent. The failure that makes it matter is a document under `docs/` that declares
  a node and is later added to `.hadesignore` - the ingest stops writing its
  `documents` row, the extractor keeps reading its declarations, and the
  `declared-in` edge names a row that does not exist. `write_graph` checked for
  exactly that and would have caught it, but at build time, after the run, with the
  bad edges already computed. `ingest()` now takes the path sets the graph holds,
  supplied by the caller because the caller is the half with database access, and a
  file out of scope holding declarations or citations is reported by name rather
  than reflected in a count that came out low. The extractor stays a pure function
  over a repository. Verified against `WeaverTools_v5`: every count unchanged
  (413/491/481/13/665/12), so the change removes a failure class without moving
  data. Five tests in `services/tests/test_weavertools_scope.py` construct the
  case, including the invariant that no `declared-in` target lies outside the scope.
- `write_graph` reads each `cites` edge's source key from `codebase_files` instead
  of re-deriving it from the path. Re-deriving a key the ingest owns is what the
  document half was doing before the same class of mismatch was found there.
- **A graph fence must open and close on its own line.** Unanchored, the pattern
  matched an inline ```` ```graph ```` inside a sentence and ran to the next triple
  backtick anywhere in the file, so a document discussing the block grammar opened a
  phantom fence over its own prose. Two stand in this corpus. Both happen to hold no
  record at a line start and so contributed nothing, which is why nothing found them
  until the scope report named the file; a quoted example inside the swallowed
  region would have injected declarations nobody wrote. Measured across the corpus:
  399 fences before and 397 after, the two lost being exactly the phantoms, with 491
  node records and 665 edge records either way.


- **`db.graph.traverse`, `db.graph.neighbors` and `db.graph.shortest_path` no
  longer invent a graph named `default`.** ArangoDB has no default graph, so
  omitting `graph` sent every traversal at a graph no database here has;
  ArangoDB answered "graph not found", and a session reading that failure
  reasonably concluded the vertex had no neighbours and reported a corpus of
  1,635 edges as having none. The graph is resolved instead: one named graph
  needs no argument, several make the error name them, and none says the database
  is unseeded. A wrong default is worse than a required argument because it fails
  as an absence rather than as an error. The MCP tool descriptions said "omit for
  the default graph" and now say what actually happens, pointing at `graph_list`.
- The WeaverTools `declared-in` edge ends at the ingested `documents` row rather
  than at a node minted per markdown file. `wt_documents` held 68 file nodes
  beside the corpus's 13 declared `kind: document` records — two different things
  in one collection, matching neither count — and the file half carried no
  embedding, so every one of those 491 edges ended on a vertex with no features
  for a GNN to read. It is the argument the adapter already made for source
  files: a node duplicating one the ingest created is a join that proves nothing.
- An edge record's `via` and `tag` are read from that record's own lines. The
  block splitter leaves each edge stanza running to the *next* edge record, so 86
  of this corpus's stanzas carry a following `node:` record inside them, and an
  unbounded search read the next node's tag onto the edge — a field that looks
  right, belongs to something else, and no count would catch.


- Errors report their cause instead of restating the request.
  `HandlerError::Query` has always carried its `ArangoError` as `#[source]`, and
  rendered only its own context, so the response was built from a `Display` that
  dropped the reason at the last step: `graph_neighbors` answered "graph traverse
  from 'codebase_files/x'" while the cause it held said `graph 'default' not
  found`. One survey spent six probes establishing a negative that one error could
  have given. A query that failed because something was absent now also reports
  `NOT_FOUND` rather than `QUERY_FAILED`, because "no such collection" ends a
  question while a query failure invites a retry.
- A single source file named directly is refused rather than stored as a document.
  It took the document path regardless of extension, so `hades ingest src/lib.rs`
  landed a code file in `documents` with no symbols, edges or AST chunks. Routing
  it to the code phase needs a root, since a code file's key derives from the
  ingest root and a lone file bases at its parent, so it would write a second node
  under a re-based key instead of updating the first.
- Documents are re-ingested when their content changes. Code file nodes have
  carried `content_hash` from the start, which is what makes that half
  incremental; document rows carried no hash, so the skip keyed on the document
  merely existing and an edited spec was skipped forever, with `--force` over the
  whole corpus the only way to pick it up. Documents now record `content_hash` and
  `ingested_at`, and one `hades ingest <tree>` is a true resync for both halves.
- Late-chunked vectors are mapped back to their chunk by recorded index rather
  than by `first_chunk_index + position`. Skipping a chunk too large for any
  window broke the assumption that a window's boundaries are consecutive in file
  order, so every vector after such a gap was stored under a later chunk's key,
  with the counts still matching and nothing to show it. Each window now carries
  the file-order index of every boundary.
- `ingest.start` refuses a second job over the same tree and caps concurrent jobs
  at two. Nothing was bounded before: a provisioned token could call it in a loop
  and get one full ingest process per call, each running analyzers and a language
  server over the same tree and writing the same keys. A row whose process is gone
  does not count toward the cap, so a daemon restart does not block later jobs.
- Ingest jobs keep their diagnostics. The child's stderr went to `/dev/null`, so a
  failed job reported only "exit status 1" with the reason gone. It is captured,
  its path recorded on the job row, and its tail stored in `detail` on failure.
- `HADES_EXTRACTOR_SOCKET` requires an absolute path after `unix://` as well as
  bare. A relative socket path resolves from the process working directory, so the
  daemon and the CLI would reach different sockets from one configuration value.
- `--unparsed-ext` is refused with named file inputs instead of ignored. It selects
  extensions during a tree walk and there is no walk for named files, so
  `hades ingest Cargo.toml --unparsed-ext toml` looked like it had asked for the
  parser-free path and had not.
- `hades-embedder-profile` reports a failed switch. `curl` without `--fail` treated
  any response including 4xx and 5xx as readiness, and the status helper returned
  zero when nothing was active, so a switch that never came up looked successful
  and the next command ran against no embedder.
- `write_graph.py` refuses to send `ARANGO_PASSWORD` to a non-loopback host, since
  the endpoint is plain HTTP and the credential would cross the network in the
  clear.
- A single chunk larger than the embed window no longer costs its file every
  vector. `AstChunking` caps a chunk at 8,000 characters by splitting at line
  boundaries, but `split_at_lines` emits one whole line when its accumulator is
  empty, so a minified or generated file with one very long line produces a chunk
  of unbounded size. Sent whole to `embed_late_chunked` it exceeds the backend's
  ceiling, is refused, and takes the file's other windows with it because that
  call returns on its first error. Such chunks now take the plain embed path, one
  vector each without surrounding context, and a batched late-chunk failure is
  retried window by window so a bad window costs its own chunks rather than the
  file. Closes the data-loss half of the OOM-retry gap.
- Uniform late-chunking windows no longer report `char_end = 0`. The walk was
  bounded by the count of non-padding tokens, which includes trailing special
  tokens, and those carry `(0, 0)` offsets, so a final window ending on one
  reported an inverted character range that a caller intersecting against symbol
  spans matches nothing from. Bounded now by the last token covering a real
  character. Affects the `chunk_size_tokens` mode only; HADES always sends
  explicit boundaries.
- The PE-API no longer requires a context ceiling its own reference
  implementation cannot meet. Implementation requirement 1 mandated a "32k
  context" capability profile while the reference backend serves 11,900 tokens on
  a 16 GiB card, so a conforming client trusting the advertised figure would send
  inputs that are refused. `max_seq_length` is now specified as the ceiling the
  backend will accept, distinct from the model's architectural maximum.
- The routing table claimed `html`, `htm`, `csv`, `docx`, `pptx` and `xlsx` as
  documents on the assumption that docling's unknown-format fallback would take
  them. `docling_backend.py:122` refuses anything outside `{pdf, txt, text, md}`,
  so 13 `.html` templates in a real corpus were claimed by the walk and then failed
  extraction, turning a readable `unrouted` entry into a failed document in a
  summary. The list is now what the service verifiably accepts: markdown and text
  through the plain-read path, `pdf` through docling, `tex` and `gz` through the
  LaTeX backend. Adding one back means teaching the extractor first.
- The embed window is sized from the backend's reported ceiling instead of a
  constant, so the full context of whichever card the embedder is loaded on gets
  used. `WINDOW_CHARS = 12_000` was justified by a comment claiming dense Rust
  tokenizes at roughly 1.5 characters per token; measured across 285 files of real
  Rust, Python, CUDA and markdown the median is 4.18 and the lowest 2.18. So that
  budget packed about 2,870 tokens against a 32,768-token card and split **134 of
  those 285 files**, producing 672 windows where 313 suffice. Every extra window
  is a seam where a chunk's vector loses the surrounding file, which is what late
  chunking exists to prevent. The budget is now `max_seq_length` from
  `/v1/models` times a measured chars-per-token floor of 2.0, which is 65,536
  characters on the 32,768-token profile and falls back to the old constant when a
  backend reports no ceiling.
- `EmbeddingClient::info` reads the entry the backend actually serves. It matched
  only on the configured model name, and this deployment configures the alias
  `jinaai/jina-embeddings-v4` while the backend serves a local filesystem path, so
  the id never matched and every vendor field came back `None` — including the
  `max_seq_length` the window budget above depends on, which silently fell back to
  the conservative constant on a card holding three times as much. An exact id
  match is still preferred, with the sole entry of a single-model listing as the
  fallback. Finding #14 was this same mismatch reached from the other side.
- The document pipeline creates its own collections. Ingesting into a fresh
  database failed with "collection or view not found: documents" *after*
  extraction and embedding had run, so the expensive work was done and then
  discarded at the store step. `codebase ingest` had always created its nine
  collections and its named graph on the fly; the document path now creates its
  three.
- `hades ingest` keyed documents by file stem, so files sharing a name in
  different directories collided and every one after the first was reported as
  skipped inside a run whose envelope said success. It cost 3 of this
  repository's 17 markdown files on their first ingest, and would have cost 10
  of WeaverTools' 101, where 11 files are named `README.md`. Two changes: a new
  `--root <dir>` derives keys from each input's path relative to that directory,
  the way `codebase ingest` has always keyed files, and a key already held by a
  *different* `source_path` is now an error naming both paths rather than a
  skip. The collision check runs under `--force` too, where the old behaviour
  was worse than skipping: it overwrote a different document.
- `db.query` embedded every query with `retrieval.query`, including searches of
  a `code` corpus, and the Jina task adapters do not share a vector space.
  Measured on this repository's own code graph, 1,453 vectors: separation
  between the top hit and the median was 0.1405 with `retrieval.query` against
  0.2132 with `code` on both sides, and the mismatched search returned an
  unrelated hex-digit assertion at rank one where the matched one returned the
  chunking strategy. The task is now a property of the collection profile,
  `code` for `codebase` and `retrieval.query` for documents, so it cannot drift
  from what the corpus was embedded with. This answers roadmap question R28 for
  the code half: no query/passage split there.
- The embedder silently truncated any input over its sequence ceiling and
  reported success. A 45,183-token document sent to a 32,768-token profile
  returned HTTP 200 with one vector, roughly 12,400 tokens discarded, and
  nothing in the response or the log said so. `_embed_batch_locked` prefers the
  model's own `encode_text`, which truncates at its configured max_length, and
  the fallback arm passed `truncation=True` explicitly, so both paths dropped
  the tail. The vector count matches the input count exactly in that state,
  which is why no count reconciles it. **Breaking**: inputs above
  `max_seq_length` are now refused with `PE_INPUT_TOO_LARGE`, naming the input
  index, its token count and the ceiling, which is what the PE-API error table
  specified from the start. Callers pre-chunk or load a profile on a bigger
  card. The refusal covers both endpoints: the boundaries path reports which
  boundaries fell past what the model saw, and the uniform path refuses rather
  than returning fewer windows than the text warrants. The count is taken with
  special tokens against a ceiling reduced by `PROMPT_RESERVE_TOKENS`, since
  `encode_text` prepends a task prompt that a bare count cannot see and an input
  of exactly `max_seq_length` would otherwise pass the guard and be truncated.
- The measured ceiling for the 16 GiB card was wrong by 25 percent. The
  15,000-token figure came from a synthetic probe; real documents through the
  running service pass at 11,926 tokens repeatedly and fail at 12,196, 12,215,
  12,417 and 13,382, the last of those also as the first request to a freshly
  started process. The profile is corrected to 11,900. On the 48 GiB card a real
  31,871-token document peaks at 27,526 MiB against the 23,906 MiB a probe
  recorded, so its VRAM floor is raised to 28 GiB.
- `MODEL_RESIDENT_MIB` is measured rather than estimated: 7,993 MiB, read from
  `torch.cuda.memory_allocated` after a bare load, of which 7,162 MiB is 3.755B
  fp16 parameters and 686 MiB is 1,518 fp32 LoRA tensors peft keeps unquantized.
  Set to 8,192. The previous 9,216 was an estimate, and an intermediate value of
  12,288 taken from an OOM traceback was wrong in the other direction: that
  reading came from *during* a failing forward pass, so it counted roughly 4 GiB
  of partial activations along with the model, and it would have made the
  contention preflight demand 14,336 MiB free on a card that has about 15,500.
- `codebase ingest` keyed one tree two ways depending on how its root was
  typed. The base was canonicalized while discovered paths were not, so
  `rel_path_for`'s `strip_prefix` missed and fell back to the whole path as
  given: `crates/hades-proto` ingested relatively keyed three files
  `crates_hades-proto_build_rs` and absolutely keyed the same three `build_rs`,
  producing six file nodes with six sets of chunks, symbols and embeddings, both
  halves stamped with the same `ingest_root` so `codebase drift` could not tell
  them apart. The same cause broke rust-analyzer enrichment from the other end:
  the crate-root walk popped a relative path to empty, and a session spawned
  with an empty working directory failed with ENOENT, losing every call and
  implements edge in the run. The ingest root is now resolved and canonicalized
  once, before anything derives from it.
- The extraction client reads `HADES_EXTRACTOR_SOCKET`, which
  `services/extraction/config.py` has always honoured while the Rust side
  hardcoded `/run/hades/extractor.sock`. That directory is created by
  `tmpfiles.d` as root, so a user-level deployment had no reachable extractor
  and `hades ingest` could not process a document at all. `http://`, `https://`,
  `unix:///path` and bare absolute paths are accepted, matching the embedding
  client; a malformed value is an error naming the value rather than a silent
  fall back to the default.
- CI now passes. It had never passed on this repository, including on `main`.
  `rust-toolchain.toml` pinned `channel = "stable"`, which is a moving target
  that resolves per machine, so CI ran 1.98.1 while a workstation ran whatever
  its last `rustup update` fetched. The channel is now pinned to an exact
  version, so the local gate and CI are the same gate.
- `TrainingError::Status` and `ExtractionError::Status` box their
  `tonic::Status`, which is 176 bytes and set the size of every `Result` in
  those modules. **Breaking**: both variants now hold `Box<tonic::Status>`,
  and a manual `From<tonic::Status>` keeps `?` working. This removes 27
  `clippy::result_large_err` errors at the source rather than allowing them.
  The lint is allowed on the four generated modules in `hades-proto`, where
  the signatures come from `tonic-build` and boxing is not available, and on
  one call site in `hades-frontend` whose error is an axum `Response` by
  design. A third allow in `hades-core::training` was made dead by the boxing
  and is removed, along with its comment, which said `TrainingError` is large
  because of `tonic::Status` after that had stopped being true.
- `decode_f32_embeddings` and the tensor readers use `as_chunks::<4>()`
  instead of `chunks_exact(4)`, which drops three `try_into().unwrap()` calls
  that existed only to convert a slice to an array. The two tensor readers
  state the divisibility they assume at the point `as_chunks` discards the
  remainder. safetensors already rejects a mismatched byte range on
  deserialize, so the branch is unreachable today and is a guard on the
  assumption rather than on the file.
- CI actions are pinned to commit SHAs with a `permissions: contents: read`
  block. A tag can be moved and a branch moves by design, so `@v4` or
  `@master` let upstream change what runs here with no change landing in this
  repository, and the drift job hands its token to a third-party action.
- `ci.yml` reads the pinned toolchain from `rust-toolchain.toml` and asserts
  the running `rustc` matches it. It previously asked the action for `@stable`,
  so the pin held only by rustup's per-command override, and anything setting
  `RUSTUP_TOOLCHAIN` would have restored the drift silently.
- The workspace declares `rust-version`, so a build that bypasses rustup gets
  cargo's version diagnostic rather than a missing-method error.
- PE-API `boundaries` are documented as character offsets and the Rust client
  now sends character offsets. It previously sent `TextChunk` byte offsets,
  which the tokenizer's character-indexed offset mapping read as characters,
  so on any file containing a multibyte character every chunk was pooled from
  a span that drifted further from its code through the file. Nothing failed,
  because the pooling was correct over whatever range it was given. The client
  now compares the returned `char_start` against the boundary it sent and
  errors on a drift token alignment cannot explain.
- A late-chunked response missing `chunk_index` is an error rather than a
  default of 0, which previously collapsed every vector of an input onto its
  first chunk when a backend ignored the `late_chunk` field.
- Vector counts are checked against boundary counts on both sides of the wire,
  and a mismatch fails the file rather than storing it with fewer embeddings
  than chunks.
- Spans are paired with the vectors pooled from them in the embedder rather
  than reconciled by list length afterwards, which mislabelled every vector
  after a skipped span.
- `POST /v1/embeddings` rejects `late_chunk.boundaries` alongside multiple
  inputs instead of applying one input's character ranges to all of them.
- The inference lock covers the plain embedding path as well as the
  late-chunked one. Both reach the Rust-backed fast tokenizer, which raises
  "Already borrowed" when two pooled threads touch it at once.
- Embed windows are sliced with `str::get` and skipped when the offsets do not
  land on character boundaries, instead of panicking mid-ingest.
- `EmbedResult` regained the `Debug` and `Clone` derives and the doc comment it
  lost when `LateChunkVector` was inserted between the attribute and the
  struct it decorated.
- `codebase drift` reported one tree's file nodes as `stale` for another,
  on a delete path. File keys are relative to the ingest root, so they
  carry no evidence of which tree produced them, and the graph side of
  the comparison read the whole `codebase_files` collection unfiltered.
  In a database holding two ingested trees, `codebase drift /repo-a`
  therefore listed every node of repo B as stale while those source files
  sat untouched — and `--full` exists to feed exactly that output to
  `codebase retire`, which removes each target's file node, chunks,
  embeddings, symbols and incident edges. The documented pipeline deleted
  the other tree.

  Ingest now records an `ingest_root` on each file node, for every file
  discovered under the root rather than only the ones a run rewrote, so a
  re-ingest attributes an existing graph even where it skips unchanged
  files. Drift compares only nodes carrying its own root and reports the
  rest as `other_roots`. Nodes predating attribution are still compared —
  dropping them would report an entire existing graph as `uningested` —
  but the stale ones among them are listed separately as
  `stale.unattributed_keys` and held out of `stale.keys`, so the documented
  `drift --full | codebase retire` pipeline cannot delete a node this
  command could not prove belongs here. Re-ingesting a root attributes
  every node whose file still exists; a node whose file is already gone is
  never rediscovered and no re-ingest can attribute it, so a graph built
  before this change keeps a residue that only a reviewed retire clears.

  Scope: this makes drift stop mislabelling another tree's nodes. It does
  not separate trees that share a relative path, because `file_key` is
  still purely root-relative and `src/main.py` in two repositories is one
  document. Non-overlapping trees in one database are handled; colliding
  ones need the root folded into the key, which is a migration. (#192)

- `db.query` was advertised over the daemon and MCP but never implemented.
  Dispatch fell through a catch-all arm to `NOT_IMPLEMENTED`, so the MCP
  `db_query` tool — one of the twelve curated agent-tier tools — failed on
  every call while appearing in the tool list. The search pipeline now lives
  in `dispatch::handlers::db_query`, shared by `hades db query`, the daemon
  and MCP, and the catch-all is gone so a future command cannot reach the
  protocol surface without a handler. (#187)

- Go files were permanently pinned against re-ingest. Go has no per-file
  semantic analyzer, so ingest can only produce `analysis_tier: "structural"`,
  but the post-loop gopls phase then stamped the **file node** `"semantic"`
  without rewriting `symbol_hash` — which it cannot, since that digest belongs
  to the per-file analysis. `preserve_higher_fidelity` compares against exactly
  that field and runs ahead of the `--force` check, so from the second run
  onward every `.go` file lost the comparison and returned skipped with
  `higher-fidelity stored analysis preserved`, `--force` included, leaving
  `codebase drift` reporting the same counts forever. The LSP phases no longer
  overwrite the file node's `analysis_tier`/`analyzer` (the enrichment is
  already recorded under `gopls_analyzed` / `ra_analyzed` and their
  companions, and the symbols and edges it writes carry their own tier), and
  the fidelity guard now yields when the gopls phase is scheduled to re-enrich
  the file later in the same run. Existing graphs recover without
  `--allow-analysis-downgrade`, but they do need
  `codebase ingest --force <the original ingest root>`: once the guard yields,
  the unchanged-digest skip fires next, and gopls never rewrote `symbol_hash`,
  so a plain re-ingest still returns early and leaves the old stamp in place.
  The guard is unchanged where it is still load-bearing — it stays in force for
  Rust, whose `semantic` tier comes from `syn` per file rather than from the
  LSP phase, for an incoming raw-text tier, where nothing re-supplies what the
  purge drops, and for a C++ tree re-ingested without its compilation
  database. (#193)

- Operator-facing help text that contradicted the implementation. `db query
  --rerank` advertised itself as "Enable re-ranking of results" while the
  flag exits non-zero without searching, and now says so. `codebase drift`
  still described the pre-#183 output, and now documents `changed`,
  `unhandled`, `changed.unverifiable` and `clean`, including the fact that
  what `symbol_hash` covers depends on the node's `analysis_tier`. The
  `codebase ingest --force` help and the runtime dangling-edge warning both
  told operators to "re-ingest the dependent files", which either no-ops
  (the dependents' own `symbol_hash` is unchanged, so they are skipped) or
  writes duplicate nodes under re-based keys (a narrower path re-bases every
  key beneath it); both now name `--force` and the original ingest root.
  (#186)
- `codebase drift` reported a clean sweep over partially-covered trees.
  Files with no ingest handler fell outside drift's notion of source
  entirely — neither ingested nor reportable — so `stale=0 uningested=0`
  was returned for a tree ingest had only partly read. Drift now reports
  an `unhandled` bucket with a per-file reason, and a `clean` flag that
  is false whenever anything is stale, uningested, changed or
  unverifiable. `unhandled` deliberately does not gate `clean`, since
  every repository contains files no analyzer handles. (#183)
- `codebase drift` could not see content staleness at all. `symbol_hash`
  is name-only for Python and Rust at tier `semantic` (a rewritten body,
  changed signature, or edited comment leaves it identical), and drift
  compared only file
  existence, so an edited file reported clean while its stored chunks and
  embeddings were stale. Ingest now records a full-source `content_hash`
  alongside it and drift reports a `changed` bucket. Files ingested before
  this change are counted as `unverifiable` rather than assumed clean.
  Incremental re-ingest behavior is unchanged — `--force` still refreshes
  such a file. (#183)
- Extensionless scripts were invisible to ingest. `--unparsed-ext` is
  extension-keyed, so a file named `deploy-thing` with a `#!/bin/bash`
  first line could not be named by any flag. Discovery now sniffs the
  shebang of extensionless files: a recognized interpreter selects the
  analyzer (`#!…python3` → Python), and any other shebang routes the file
  to the raw-text path so its content is at least visible. (#183)
- `codebase ingest` gave no signal when a rebuild left inbound edges
  dangling. A rebuild that drops a symbol (rename, re-qualification,
  analyzer change) leaves `codebase_imports_edges` from *other* files
  pointing at nothing, breaking the `imports_edge_endpoints` invariant
  with nothing in the output to say so. Ingest now reports
  `dangling_inbound_edges` in its JSON summary, scoped to the files it
  rebuilt and to targets that genuinely do not resolve, and `--force`
  documents the repair. They are reported rather than deleted: each edge
  records a real dependency, and removing it would erase the only signal
  that the dependent needs re-ingesting — the dependent is unchanged, so
  every later ingest skips it and never re-derives the relation. Re-ingest
  the dependents, or run `codebase prune-orphans` to drop them. (#183)

- Embedding coverage gap during `codebase ingest`. Two root causes:
  the embedder service OOMed on per-file batches whose padded sequence
  lengths exceeded available GPU memory (typically on large source
  files like `dispatch.rs` with 90+ chunks of variable token-length),
  and the ingest code swallowed the resulting HTTP 500 into a
  `warn!` log line that never reached the user-facing JSON output —
  so files appeared ingested successfully while their embeddings
  were silently dropped. Two coordinated fixes:
  - `EmbeddingClient::embed` now splits requests at `batch_size`
    and progressively halves on OOM-shaped errors, recursively down
    to single chunks. Results reassembled by start index regardless
    of completion order.
  - `codebase ingest` surfaces per-file embedding failures via a new
    `embedding_error` field on each file's JSON result, plus a
    `files_with_embedding_failures` count and `embedding_failure_paths`
    list in the top-level summary. Failures are no longer silent.
  Verified on `dispatch.rs` (97 chunks, was 0/97 → now 96/96) and
  on a full re-ingest of `bident_burn`. (#98)

### Added

- Spec doc `docs/specs/workstation-specific-tests.md` codifying the
  skip-or-strict pattern for integration tests that depend on
  workstation-specific resources (live ArangoDB, embedder service,
  specific database state). Convention is the existing practice in
  `tests/graph_loader.rs` and the `arango_*` integration tests: live
  in `tests/`, skip when prerequisites are absent, panic when
  `ARANGO_TESTS=1` is set and prerequisites are still absent. (#93)
- `crates/hades-core/tests/arango_transport.rs` brought in line with
  the spec: previously skipped without honoring `ARANGO_TESTS=1`
  strict mode; now uses the shared `require_socket()` helper that
  panics under strict mode. (#93)

### Changed

- Strip arxiv- and NestedLearning-specific defaults from test fixtures,
  comments, and operator-surface documentation. `NestedLearning` is no longer
  used as a sample database name in tests; `arxiv_metadata` is no longer used
  as a sample collection name. `CLAUDE.md`'s "Production data is sacrosanct"
  paragraph updated to reflect the ArangoDB-ACL-based security model rather
  than the (since-removed) compile-time allowlist. Obsolete write-guard
  assertion removed from `scripts/cli_audit.sh`. (#92)
- README: replace the "Three-tier access control via SO_PEERCRED" claim with
  an accurate description of what the tier dispatch actually does — opt-in
  client self-restriction, useful as a UX guard for AI-agent harnesses.
  Security against malicious clients is enforced at the ArangoDB layer via
  ACL grants on the `hades` user; the daemon's tier dispatch is not a
  security boundary. (#97)

### Added

- `CHANGELOG.md` (this file), with the convention documented above. (#95)

## [0.3.0] - 2026-05-14

This is the baseline release: the state of `main` at the point CHANGELOG
discipline began. Entries are reconstructed from PR history.

### Added

- Python call-graph extraction via AST. `codebase ingest` of Python source
  now populates `codebase_calls_edges` using a rustpython-parser AST walk
  plus a three-strategy resolver (exact qualified-name match, `self.method`
  → `ParentClass.method` rewrite, bare-name fallback). Parallel to the
  existing rust-analyzer-driven path for Rust. (#91)
- `.gitignore` and `.hadesignore` are honored during codebase ingestion.
  Replaces the hand-curated `SKIP_DIRS` const with `ignore::WalkBuilder`,
  which respects standard ignore files plus a custom HADES-specific
  filename for exclusions that don't belong in version control. The hard
  `SKIP_DIRS` floor (`__pycache__`, `node_modules`, `target`, `venv`,
  `dist`, `build`) is preserved for repos with no ignore files. (#90)
- Code smell `_key` convention and `hades_burn_self` self-analysis
  database for dogfooding-driven schema work. (#86)

### Changed

- ArangoDB ACLs replace the compile-time `WRITABLE_DATABASES` allowlist
  for write-safety. HADES now connects as a dedicated `hades` ArangoDB
  user; write restrictions on specific databases are enforced by
  ArangoDB grants on that user, not by a Rust const checking the
  database name. Operator manages per-database access in arangosh.
  Removed 23 in-process call sites of `require_writable_database()`,
  the `WriteDenied` error variant, and 8 tests that exercised the
  removed guard. README install section documents the new bootstrap
  flow. (#89)
- Multiple README revisions clarifying the research-program context,
  the Persephone Embedding API contract, and the schema-as-data
  architectural commitment. (no PR — direct commits)

[Unreleased]: https://github.com/toddwbucy/HADES/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/toddwbucy/HADES/releases/tag/v0.3.0

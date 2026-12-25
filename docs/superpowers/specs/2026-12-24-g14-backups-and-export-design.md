# Design: backups and a plain export for every database (g14, s33)

A nightly job on the backend host copies every database into a backup folder with ArangoDB's own dump tool. From each dump it also writes a plain export: one JSON Lines file per collection, readable with no database. One command restores a backup under a new name, closed and checked. It never writes into a database that exists.

## Why

The owner decided that the database is the source of truth for authored knowledge. Files are sources and can be ingested again. Readings, highlights, proposals and hand-made nodes and edges exist only in the database.

Today the backend host has no backup job. The only procedure is a runbook for one database on a laptop, run by hand (`docs/operations/thinkpad-backup-restore.md`). Its own last lines name what is still open: "Off-device storage, encryption for transport, retention, scheduling, freshness monitoring and recovery objectives" (lines 122-123).

After g7 each user owns one private database. A lost database is then one person's whole library. Backups have to run before real work goes into those databases.

## Goals

- Every database on the backend host is backed up each night. The job asks ArangoDB which databases exist. There is no list to keep.
- A backup restores to a working database: documents, edges, indexes, named graphs and vectors.
- Every database also gets a plain export that a person can read and another tool can load, with no ArangoDB.
- A restore cannot damage a live database.
- A failed, partial or missing backup is reported. It never looks like a good one.
- A user's backup and export are as private as the database itself.
- The nightly job cannot write to any database.

## Non-goals

- Recovery to a moment between two nightly runs. A restore goes back to the last good night.
- Host files: the clients file, password files, certificates and units. The runbook lists the folders to copy by hand.
- Accounts and grants. They live in `_system` and are rebuilt with `hades user` (s35).
- The setup ledger and model registry of a managed database (`docs/operations/model-bound-recovery.md:9-27`). A g7 user database has neither.
- Handing a user their own backup or export over MCP.
- Loading a plain export back into HADES. The backup is the way back in. The export is the way out.
- A `hades` subcommand, and any command that drops a database (#118).
- Encrypting the backup files.

## Anti-goals

- A backup that failed and nobody knew.
- A half-written dump that counts as a backup, or that lets an older good one be deleted.
- A restore that writes into a database that exists.
- A backup file that the shared `hades` account, or any other user, can read.
- A password on a command line, in a log line or in a status file.
- A fixed list of databases, or of "authored" collections, that goes stale.
- Anything that writes to `Conveyance_KG`.

## What exists today

- **The laptop runbook** dumps one database by hand with `arangodump` on a Unix socket (`docs/operations/thinkpad-backup-restore.md:44-57`). It stops the viewer and the daemon first (line 42). `scripts/verify_workspace_backup.py:147-150` restores such a dump into a private server with `arangorestore`. Neither runs on a schedule, finds databases, prunes or reports.
- **The proxies cannot carry a backup.** They refuse database drop (`docs/specs/proxy-only-arango.md:245-248`), `/_api/replication` and `/_api/user` (line 349, and `deploy/systemd/README.md:390-391`). Work the proxies refuse "is the operator's, run as root against the direct server socket" (`deploy/systemd/README.md:263-265`).
- **The server socket** is `/run/arangodb3/arangodb.sock`, group `arangodb`, mode `0660` (`deploy/systemd/README.md:279-283`). Logins are on for Unix sockets (lines 393-394).
- **Account setup** is done as the ArangoDB root user over that socket, with the password taken from the environment and never from a command line (`scripts/install/setup-arangodb-user.sh:28-40`). A wildcard grant is already in use (`docs/installation.md:110`).
- **The newest system unit** is `deploy/systemd/hades-viewer.service`. Its settings sit in `/etc/hades`, and its setup is one chain of commands (`deploy/systemd/README.md:449-487`). New units follow that style.
- **`hades db export`** writes one collection as JSON Lines (`crates/hades-cli/src/commands/db.rs:236-248`). It runs as HADES's own login, one collection at a time, vectors included. After g7 that login cannot open a user's database.
- **Vectors** sit in the field `embedding` (`crates/hades-core/src/dispatch.rs:2955`) of `embeddings`, `codebase_embeddings` and `figure_embeddings` (`crates/hades-core/src/db/collections.rs:64`, `:69`, `:83`).
- **Authored graphs** are collections named `NAME_nodes` and `NAME_edges`, with any name (`docs/model-operation-vocabulary.md:47`). Readings are in five `hades_reading_*` collections (lines 50-52). So no fixed list can name the authored collections.
- **HADES creates two kinds of index,** `persistent` and `vector` (`crates/hades-core/src/db/index.rs:127`, `:165`), and no views.
- **The test server** runs with logins off (`scripts/test_isolated_database.py:246`) from a pinned Docker image (line 21). Step s34 adds a mode with logins on (`--accounts`, branch `feat/s34-mcp-accounts`). It is not on `main` yet.

What ArangoDB's 3.12 documentation says, by page title:

- **"arangodump Examples":** on a single server "the dump is consistent even if write operations are ongoing". The user "needs to have access to the databases you want to dump". Each collection becomes a `.structure.json` file (properties and indexes) and a `.data.json` file, compressed with gzip by default. Named graphs come only with `--include-system-collections true`. The tool's version must match the server's.
- **"arangodump Options":** `--server.endpoint` takes `unix://`. A login is `--server.username` with `--server.password`, or the server's signing key with `--server.jwt-secret-keyfile`.
- **"Configuration":** a value written as `@NAME@` is replaced by the environment variable `NAME`, on a command line too.
- **"arangorestore Examples":** `--server.database` restores into a database with another name. By default existing collections with the same names "are dropped and re-created". Restoring `_system` with its system collections replaces the server's user accounts. Creating the target needs `rw` on `_system`.
- **"User account and access level management":** a wildcard grant covers every database with no grant of its own, and "databases which will be created in the future". A new account starts with no access.
- **"Database HTTP API":** listing all databases needs read access to `_system`.
- **"Vector indexes":** restoring a dump that holds vector indexes needs the vector index startup option on the target server. From 3.12.9 an index can be created before the data.
- **"Backup and Restore":** a hot backup covers the whole server, and "one cannot restore to an older hot backup of a single collection or database".
- **"Features and Capabilities":** from 3.12.5 the Community Edition "includes all Enterprise Edition features", with a dataset limit of 100 GiB. The page does not list what earlier Community versions lack. The 3.10 lists name hot backups and encrypted dumps. This design uses neither, so it works on either edition.

## Approaches

- **A. A script that drives ArangoDB's own dump tools,** one database at a time, from a systemd timer. Each database gets its own dump, so one database can be restored alone and under a new name. The dump is consistent while writes go on, so no service stops. Its cost: every run is a full copy, and the script depends on two ArangoDB tools being installed. **Recommended.**
- **B. Hot backups** (`arangobackup`). Fast, and accounts come with it. But a restore replaces every database on the server at once. Bringing back one user's database would roll back all the others. Not picked.
- **C. A `hades` subcommand** that reads every collection through HADES's own client. It needs no ArangoDB tools. But HADES holds no login that can read a user's database, the proxies refuse the dump routes, and a restore that brings back indexes and named graphs would have to be written from nothing. It would also be the one tool that is broken when `hades` is broken. Not picked.

A snapshot of the whole machine on its hypervisor is a fine extra. It cannot restore one database, and it is not a plain export.

## Design

### 1. The login

The job talks to ArangoDB's own socket, `/run/arangodb3/arangodb.sock`. It does not go through the proxies.

The nightly job logs in as a new ArangoDB account, `hades_backup`. It holds two grants: `ro` on `_system` and `ro` as its wildcard. So it can list every database and read every database, including ones made later, and ArangoDB refuses any write from it. That covers `Conveyance_KG` as well: the job reads it like any other and cannot change it.

Its password is a file, `/etc/hades/backup-password`, owned by root, mode `0600`. The job refuses a password file that anyone else can read. The password reaches ArangoDB in two ways, and never on a command line:

- For its own HTTP calls the job builds the login header in memory.
- For `arangodump` the command line holds the text `@HADES_BACKUP_TOOL_PASSWORD@`. The real value is in that one child process's environment.

One command, `hades-backup init-account`, makes the account, sets the two grants and writes the password file. It runs once, as the ArangoDB root user.

Restore is different. It creates a database and sets grants, so it needs the ArangoDB root user. It is run by a person, never by a timer. The root password comes from `ARANGO_ROOT_PASSWORD` or a file named on the command line, as in the g7 design for `hades user`. It is not stored for the job.

### 2. What one run does

1. Refuse to start if the backup folder is missing or is not a mount point (depends on g14-backup-location), if free space is under 10 GiB, if another run holds the lock, or if the tool and the server differ in version.
2. Ask ArangoDB for every database. Leave out `_system`.
3. For each database, dump it into a folder ending in `.partial`. The dump holds every collection, system collections included, so named graphs come with it.
4. Read the dump back. Count the documents in each collection and take the SHA-256 of each file. Write that as `manifest.json`. Then rename the folder to its final name. A folder without `.partial` is always a complete, readable backup.
5. Write the plain export from the same dump (section 4).
6. Delete old backups (section 5).
7. Write `status.json`: each database, whether it worked, its size and its time.

One failed database does not stop the others. The run exits with an error if any database failed.

### 3. Where files go and who can read them

```
/var/backups/hades/                  root, 0700
  status.json                        the last run
  runs/20261225T091500Z/             one run
    run.json
    laptop_kb/                       one database
      manifest.json
      dump/                          arangodump's files
  export/laptop_kb/                  the newest plain export of that database
```

Every folder is `0700` and every file `0600`, owned by root. No group can read them. The Unix account `hades` runs the daemon, and its ArangoDB account is shut out of user databases by g7. If it could read a dump, that wall would have a hole on disk. Root can already read ArangoDB's own data files, so root-only adds no new reader.

The job runs as a system unit, as root, with no network and with write access to the backup folder only.

### 4. The plain export

The export is made from the dump, not from the live database. So the export and the backup show the same moment, and the database does no extra work.

- One file per collection, `<collection>.jsonl`. Each line is one JSON document as stored, with `_key` and `_id`, and `_from` and `_to` on edges.
- `graphs.json` lists the named graphs: which edge collections join which document collections.
- `manifest.json` lists each file, whether it holds documents or edges, its count and its SHA-256, and each field that was left out.
- `README.txt` explains the format in a few lines.

The export takes every collection. It leaves out only vectors (depends on g14-export-vectors). A vector is recognized by its shape: a list of 64 or more numbers, at least one of them not a whole number. The manifest names each field left out and how often, so nothing goes missing in silence.

Only the newest export of each database is kept. An export of any older kept backup can be made again with `hades-backup export`.

### 5. How many are kept

(depends on g14-backup-retention)

- For each database: the newest good backup of each of the last 7 days that have one, and the newest of each of the last 4 weeks that have one.
- A failed night does not use up a slot. The newest good backup of a database is never deleted.
- A database that no longer exists keeps its backups for 30 days. That is the safety net for a database dropped by mistake. (Changed in the build: [section 10](#10-changes-made-in-the-build).)
- Failed and half-written folders from older runs are deleted.

The job runs each night at 03:15.

### 6. Restore

`hades-backup restore --database laptop_kb --as laptop_kb_check` does this, in this order:

1. Check every file of the chosen backup against its manifest. The newest good backup is the default.
2. Refuse if the target name exists. Refuse `_system`.
3. Create the target database, empty.
4. Close it. Every account except root and `hades_backup` gets an explicit grant of `none` on it. This happens before any data is loaded. Without it the shared `hades` account, which has `rw` on `_system`, could read a copy of a user's private database.
5. Load the dump with `arangorestore`.
6. Compare. The count of every collection must equal the manifest's. System collections are left out of the count, because a new database fills some of them by itself. Every named graph and every index must be there. A missing vector index is a warning, because it can be built again from the vectors. Anything else that differs is a failure, and the copy is left in place, still closed.

The tool creates the target itself and stops if that fails. So `arangorestore` only ever writes into a database made in the same run. The tool never drops anything.

Then the operator looks at the copy and swaps by hand. There are two ways, both in the runbook:

- **Keep the copy.** Grant its owner `rw`. Point the client's `default_db` at the new name. Restart the daemon. The damaged database stays until the operator drops it. No moment without data. This is the one I would use.
- **Keep the name.** Drop the damaged database by hand, as root, on ArangoDB's socket. Restore again with `--as` set to the old name. Grant the owner.

A g7 user database carries its owner mark inside it, so the mark comes back with the restore. `hades user transfer` (s35) can then hand the copy to its user. (Changed in the build: [section 10](#10-changes-made-in-the-build).)

### 7. How a failure is seen

- The job's exit status is the truth. A run where one database failed is a failed unit, with the database named in the journal and in `status.json`.
- A second unit, `hades-backup-check`, runs each morning at 09:00 and after boot. It fails when any database has no good backup younger than 36 hours, or when no run was ever recorded. This catches the job that never started: a disabled timer, a broken unit, a host that was off.
- A database made since the last run is not stale until the next run has passed.
- When either unit fails, systemd starts `hades-backup-alert`. It runs the one command named in `HADES_BACKUP_NOTIFY`, with one line of text: which unit failed, and how many databases failed in the last run. The line holds counts, not database names. It is built from `status.json` alone, so it works when ArangoDB is down. (depends on g14-backup-alarm)

With no notify command set, a failure shows only on the backend host.

### 8. Units and settings

Five files in `deploy/systemd/`: `hades-backup.service` and `.timer`, `hades-backup-check.service` and `.timer`, and `hades-backup-alert@.service`. Settings are in `/etc/hades/backup.conf`. It holds no secret.

| Setting | Default | Meaning |
|---|---|---|
| `HADES_BACKUP_DIR` | `/var/backups/hades` | where everything is written |
| `HADES_BACKUP_SOCKET` | `/run/arangodb3/arangodb.sock` | ArangoDB's own socket |
| `HADES_BACKUP_USER` | `hades_backup` | the read-only account |
| `HADES_BACKUP_PASSWORD_FILE` | `/etc/hades/backup-password` | its password |
| `HADES_BACKUP_KEEP_DAILY` | `7` | days kept |
| `HADES_BACKUP_KEEP_WEEKLY` | `4` | weeks kept |
| `HADES_BACKUP_KEEP_GONE_DAYS` | `30` | days kept after a database is gone (changed in the build: [section 10](#10-changes-made-in-the-build)) |
| `HADES_BACKUP_MAX_AGE_HOURS` | `36` | when the check calls a backup stale |
| `HADES_BACKUP_MIN_FREE_GIB` | `10` | free space needed to start |
| `HADES_BACKUP_REQUIRE_MOUNT` | `1` | refuse if the folder is not a mount point |
| `HADES_BACKUP_EXPORT_VECTORS` | `0` | keep vectors in the export |
| `HADES_BACKUP_NOTIFY` | unset | the command the alert unit runs |
| `HADES_BACKUP_DUMP_TIMEOUT_MIN` | `120` | limit for one database's dump |

### 9. The restore drill

Run on the backend host by the controller, after the build, with the owner's word. It uses a database made for the drill. It never names an existing database as its target. The plan's last task holds the exact commands.

| Step | What is done | Pass |
|---|---|---|
| 1 | Make `s33_drill` with the `hades` CLI: two notes, one edge, a named graph, 64 small vectors and a vector index | each command succeeds |
| 2 | `systemctl start hades-backup.service`, then `hades-backup list --database s33_drill` | exit 0, one good backup, counts 2, 1 and 64, graph `drill_graph` |
| 3 | Read `export/s33_drill/` | the two notes are readable text, and no line holds an `embedding` |
| 4 | `find /var/backups/hades -perm /077`, and list the folder as `hades` | nothing found, and permission denied |
| 5 | Drop `s33_drill` by hand, as root | ArangoDB confirms |
| 6 | `hades-backup restore --database s33_drill --as s33_drill_restored` | exit 0, no differences, closed to `hades` |
| 7 | Read the copy as `hades` | ArangoDB refuses |
| 8 | Grant `hades` `ro` on the copy by hand, then read a note, the graph, the count and the index | the first note's text, `drill_graph`, 64. The index state is recorded |
| 9 | Run step 6 again | refused, because the name exists |
| 10 | `hades-backup check`, then `hades-backup check --max-age-hours 0` | exit 0, then exit 1 with every database named stale |
| 11 | Drop the copy by hand | ArangoDB confirms |

### 10. Changes made in the build

The text above is as it was approved. What was built differs here:

- **The last copy of a deleted database stays (section 5 and the setting `HADES_BACKUP_KEEP_GONE_DAYS`).** The owner's choice of 2026-12-25. When a database is deleted, its newest good backup and its export stay until a person removes them. Its older backups still go 30 days after the newest good one was made. A run and the check name each such database with the date of the kept backup. That is information and no failure. Why: on a new or an empty server, a run could not tell "deleted on purpose" from "not restored yet", and after one night it deleted last copies. The cost: disk for one backup and one export of each deleted database, and private data that stays until somebody removes it. The runbook says how. The limit: only names are compared. A new database under the same name counts as the old one, so the next run replaces the export, and the new backups push the old ones out over about four weeks. Before older backups of a deleted database go, its newest good one is read in full. If that one is damaged, all the older ones stay, also when one of them is whole, and the run fails.
- **`hades user transfer` does not hand a copy to its user (section 6).** The command, as s35 built it, opens only a database that the clients file or a record of its own names. A copy has a new name. The operator sets the owner's grant by hand, and the mark in the copy then agrees with the clients file.
- **On a new host, accounts are made by hand and not with `hades user` (non-goals, and call 7).** `hades user add` makes a new, empty database with each account, and refuses a name that the clients file holds. The runbook has the steps.
- **A vector index does come back from a restore (open under "Not verified").** CI shows it on a small collection: the index has its old name, the server trains it again, and it answers a search. The time on a large collection is not measured.

## Decisions for Todd

**Where the backups are kept.** A backup on the same disk as the database survives a mistake but not the disk. Only you know what storage sits under the backend host and what you can add.

```decision g14-backup-location
question: Where are the backup files kept?
options:
- same-disk: A folder on the disk that holds the database. Nothing to add. It covers a bad write, a dropped database and a failed upgrade. A lost disk or a lost machine takes the backups too.
- second-disk: A second disk on the backend host, mounted at the backup folder. You add and mount it. It also covers the loss of the database disk, if the second disk sits on other physical storage. A lost host still takes both.
- other-host: As above, plus a copy to another machine after each run. It covers the loss of the whole host. It costs one more build step, a login key kept on the backend host and a machine to receive the files.
recommend: second-disk
about: s33
```

What changes: with `same-disk`, `HADES_BACKUP_REQUIRE_MOUNT` defaults to `0` and the free-space limit is the only guard for the database's own disk. With `second-disk`, the job refuses to run when nothing is mounted, so a missing mount cannot fill the system disk. With `other-host`, a copy step and its failure report are added as one more task. The backup is plain files in one folder, so any copy tool can take it off the host later with no change here.

**How long backups are kept.** A longer reach costs disk. Each kept backup is a full copy, vectors included. Sizes are not measured yet. The first run reports them.

```decision g14-backup-retention
question: How many backups of each database are kept?
options:
- seven-daily: The last 7 nights. About 7 full copies. A mistake found after 8 days cannot be undone.
- seven-daily-four-weekly: The last 7 nights and one per week for 4 weeks. About 10 full copies. A mistake can be undone for a month.
- fourteen-daily-eight-weekly: The last 14 nights and one per week for 8 weeks. About 20 full copies. Two months of reach at twice the disk.
recommend: seven-daily-four-weekly
about: s33
```

What changes: two defaults in section 8. Nothing else.

**Whether the export carries vectors.** Vectors are most of a database's size, and no person reads them. They can be rebuilt from the sources, at the cost of GPU time. The backup always holds them.

```decision g14-export-vectors
question: Does the plain export carry the embedding vectors?
options:
- no-vectors: The export holds every document and edge and leaves the vectors out. It stays small and readable. To search it elsewhere, the sources are ingested again, which costs GPU time.
- with-vectors: The export holds the vectors too. It grows to about the size of a backup. Another tool can search at once, but only with the same embedding model.
recommend: no-vectors
about: s33
```

What changes: the default of `HADES_BACKUP_EXPORT_VECTORS`, and two lines of `README.txt`.

**Where a failure shows up.** A failed backup that sits in a log on a host nobody opens is a silent failure. Only you know where you will see a message.

```decision g14-backup-alarm
question: Where must a failed or missing backup show up?
options:
- host-only: A failed unit and a daily check on the backend host. Nothing leaves the host. You learn of a failure only when you or an agent looks there.
- notify-command: The same, plus the host runs one command you name when a backup fails or goes stale, such as a mail or a post to a service you use. You pick the receiver. Until you name one it behaves like host-only.
- orient-field: The same as host-only, plus every MCP orient answer carries the age of the last good backup, so each agent session sees a stale one. It costs one more build step in Rust and puts backup state in front of agents.
recommend: notify-command
about: s33
```

What changes: with `host-only`, the alert unit and the two `OnFailure=` lines are left out. With `orient-field`, a Rust task is added: the job writes a small status file the daemon can read, and `orient` reports it.

## Calls of mine

1. **A script, not a `hades` subcommand.** A backup must work when `hades` is broken or half upgraded. It needs a login that HADES does not hold. It also leaves Rust alone while s32, s34 and s35 are in flight.
2. **Python, standard library only, one file:** `deploy/systemd/hades-backup`. Scripts with fake-tool tests are the pattern here (`deploy/systemd/hades-embedder-profile`, `scripts/tests/test_embedder_profile.py`).
3. **A read-only account for the nightly job, not root.** Then ArangoDB itself, not the script, is what stops a write. If CI shows that read-only access cannot dump, the job uses root from the same kind of file. That change is one setting, and I would bring it to you first.
4. **One new account can read every database.** That is what a backup of every database means. It exists only on the backend host, its password is root-only, and it cannot write.
5. **The job runs as Unix root, locked down.** A service account would have to join the `arangodb` group, which the proxy runbook keeps to ArangoDB and the proxies.
6. **Each database is dumped on its own,** not with `--all-databases`. One failure then stays one failure, and each restore has one folder.
7. **`_system` is not dumped.** It holds accounts and grants. Restoring it replaces every account on the server. Accounts are rebuilt with `hades user`.
8. **A backup holds everything, vectors included.** A restore then searches at once. Rebuilding vectors needs the GPU and the source files, which may be on another machine.
9. **The export is made from the dump.** One moment in time for both, and no second read of the live database.
10. **The export takes every collection.** A list of authored collections would go stale when g8 decides where that data lives. A stale list loses the one thing the export is for.
11. **A vector is recognized by shape, not by field name.** New vector fields are then left out with no code change, and a long list of whole numbers is kept.
12. **No service stops for a backup.** ArangoDB documents a single-server dump as consistent under writes. A backup taken in the middle of an ingest holds the files stored so far. Running the ingest again fills the rest.
13. **Every database is backed up.** There is no skip list, so check databases are backed up too until they are dropped.
14. **A restored database is closed to everyone but root.** This follows the rule that every database HADES did not create gets an explicit `hades` grant (CLAUDE.md, critical rule 1).
15. **Restore never drops and never overwrites.** The swap is two or three commands by the operator.
16. **A missing vector index after a restore is a warning.** s32 builds the index from stored vectors, so it is not lost data.
17. **Nightly at 03:15, checked at 09:00, stale after 36 hours.**
18. **The alert line holds counts, not database names.** It may go to an outside service.
19. **The backup files are not encrypted.** They sit on the host that holds the database in the clear. If they leave the host, the copy tool encrypts them.

## Checks

- **Unit tests, no server.** A fake `arangodump`, a fake `arangorestore` and a fake ArangoDB on a Unix socket. They cover: every database found, one failure not stopping the rest, a half-written dump never counted, private file modes, the password in no command line or output, the retention rules, the stale check, every restore refusal, and the export's vector rule.
- **CI, on an ArangoDB with logins on.** The read-only account backs up two databases it was never told about, and a third made after its grants. ArangoDB refuses a write from it. A restore under a new name matches every count, brings back the index and the named graph, and is closed to an account with `rw` on `_system`. A restore onto an existing name changes nothing.
- **On the backend host:** the drill in section 9.

## Proposed build steps

1. **The backup tool: back up every database, write the export, prune, check and restore under a new name.** Touches `deploy/systemd/hades-backup`, `scripts/tests/`, `scripts/test_isolated_database.py`, `.github/workflows/ci.yml`. Check: the CI contract above passes.
2. **Units, timers and the runbook.** Touches `deploy/systemd/`, `docs/operations/`, `CHANGELOG.md`. Check: the unit tests pass, and the runbook holds the install steps and the drill.
3. **Install on the backend host and run the restore drill.** Touches the host, and one evidence file under `docs/evidence/`. Check: every row of section 9 passes.

The plan covers steps 1 and 2 and writes the commands for step 3.

## Not verified

- **That read-only access is enough for `arangodump`.** The documentation says only that the user "needs to have access". The CI contract proves it or stops the build. See call 3.
- **The exact form of a line in a dump's data file.** The documentation calls each line "a document insertion/update or deletion marker" and shows no example. The reader accepts a bare document or a marker that wraps one, and fails by name on anything else.
- **Whether a vector index comes back from a restore.** The documentation says the target needs the vector index option. It does not say whether the index is built before or after the data is loaded. The drill records what happens.
- **A password that holds `@`.** The tools read `@` as the start of a placeholder. The job refuses such a password by name.
- **Everything about the backend host.** I could not reach it. Not checked: that `arangodump` and `arangorestore` are installed and match the server, which edition runs, how much disk is free, how large the databases are, where the root password is kept, and whether any managed database lives there.
- **The pinned CI image holds the two tools.** The official image ships them. I did not run it.
- **That a Unix socket in a bound folder can be shared by two containers,** as the CI contract needs.
- **`PrivateNetwork=true` with a Unix socket.** A socket with a path is not part of the network namespace, so it should work. The first run on the host shows it.
- **The logins-on test server.** It is on the s34 branch (commit `41bc349`), not on `main`. The plan's CI task waits for it.
- **The 100 GiB dataset limit** of the Community Edition counts a restored check copy too. On a host near the limit, drop the copy soon.

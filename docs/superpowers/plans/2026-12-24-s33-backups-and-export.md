# s33: Backups and a Plain Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One script on the backend host backs up every ArangoDB database each night, writes a plain export of each, prunes old backups, reports a failed or stale backup, and restores a backup under a new name without touching a database that exists.

**Architecture:** `deploy/systemd/hades-backup` is one Python file with subcommands. It talks to ArangoDB's own Unix socket over HTTP for listing, grants and counts, and it runs ArangoDB's `arangodump` and `arangorestore` for the data. The nightly run logs in as a read-only ArangoDB account, so the server itself refuses any write. Two systemd timers run it and check it. No Rust changes.

**Tech Stack:** Python 3 standard library, ArangoDB 3.12 client tools (`arangodump`, `arangorestore`), systemd units and timers, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-24-g14-backups-and-export-design.md`. Read it first. Section numbers below refer to it. It answers hub step s33 under g14: design and build backups and a plain export for every database on the backend host, checked by a restore drill there that brings a database back from the last backup.

Execution is subagent-driven: a fresh implementer and a fresh reviewer for each task.

## Decisions this plan assumes

The owner has not answered these yet. The plan is written for the recommended answer. If he picks another, the named tasks change before they are built.

| Decision | Assumed | Tasks that change |
|---|---|---|
| `g14-backup-location` | `second-disk` | 1 (mount guard default), 6 (unit and conf), 7 (runbook). `other-host` adds a task |
| `g14-backup-retention` | `seven-daily-four-weekly` | 3 (defaults), 6 (conf) |
| `g14-export-vectors` | `no-vectors` | 2 (default and `README.txt`) |
| `g14-backup-alarm` | `notify-command` | 3 (`alert`), 6 (alert unit). `orient-field` adds a Rust task |

## Order and one dependency

Build tasks 1 to 4 on `main` as it is. Task 5 needs the test server with logins on, which s34 adds to `scripts/test_isolated_database.py` as `--accounts` (PR 288). Before Task 5, merge `main` into this branch once PR 288 has landed. If it has not landed, do tasks 6 and 7, then stop and report that Task 5 waits.

## Global Constraints

- No Rust file changes. `hades` gains no command.
- No command, flag or helper that drops a database, here or in the script (#118). The script never sends an HTTP `DELETE`.
- Python 3 standard library only. No new dependency.
- The build machine has no Docker, no ArangoDB and no ArangoDB tools. Local tests use the fakes from Task 1. Database proof runs only in CI.
- Never run a live `systemctl`. Every test's `PATH` starts with the fakes folder, which holds a `systemctl` stub. A test fails if the stub was called.
- A write test writes only to databases it created. No test, fixture, example or drill names `Conveyance_KG`.
- A password never appears in a command line, a log line, an error, stdout, or any file the script writes except the password file itself.
- Everything the script writes under the backup folder: folders `0700`, files `0600`.
- Output: one JSON envelope `{success, command, data, timestamp}` on stdout. Logs go to stderr.
- Exit codes: `0` done, `1` the work failed, `2` refused to start.
- Docs, evidence and the PR body hold no host names, addresses or home paths. Example databases are `alpha_kb` and `beta_kb`. Example clients are `laptop` and `reader`.
- Comments say why and cite s33, as the codebase does.
- `CHANGELOG.md` gets its entry under `[Unreleased]` in the same PR (Task 7).

## Review Focus

1. **A database with no collections.** A user database made a minute ago is empty. Its dump holds no data files. That is a good backup, not a failure. Pinned by `test_an_empty_database_is_a_good_backup` (Task 1).
2. **A database or collection name with a space, a slash or dots.** It must not leave the backup folder or collide with another name. Pinned by `test_odd_names_stay_inside_the_backup_folder` (Task 1) and `test_an_odd_collection_name_gets_a_safe_file` (Task 2).
3. **A dump that stops halfway:** the tool is killed, the disk fills, the time limit passes. It must never count as a backup, and pruning must not delete an older good one because of it. Pinned by `test_a_dump_that_cannot_be_read_back_is_not_a_good_backup` (Task 1) and `test_failed_nights_do_not_cost_the_newest_good_backup` (Task 3).
4. **A long list of whole numbers** (offsets, page numbers) is authored data, not a vector. It must stay in the export. Pinned by `test_a_long_list_of_whole_numbers_is_kept` (Task 2).
5. **A database made after the last run.** The morning check must not call it stale, or the alarm cries wolf after every `hades user add`. Pinned by `test_a_database_made_after_the_last_run_is_not_stale` (Task 3).

---

### Task 1: A run backs up every database

**Proof:** local. (depends on g14-backup-location for the default of `HADES_BACKUP_REQUIRE_MOUNT`)

**Files:**
- Create: `deploy/systemd/hades-backup` (mode `0755`, first line `#!/usr/bin/env python3`)
- Create: `scripts/tests/backup_fakes.py`
- Create: `scripts/tests/test_hades_backup.py`

**Interfaces:**
- Produces, in `deploy/systemd/hades-backup`:
  - `class Refused(Exception)`. `main` turns it into exit `2`, with `data: {"refused": <text>}` and the text on stderr.
  - `@dataclass(frozen=True) class Config` with fields `dir: Path, socket: Path, user: str, password_file: Path, keep_daily: int, keep_weekly: int, keep_gone_days: int, max_age_hours: int, min_free_gib: int, require_mount: bool, export_vectors: bool, notify: str | None, dump_timeout_min: int`.
  - `load_config(environ: Mapping[str, str]) -> Config`. Settings and defaults are the table in design section 8. It also reads `KEY=value` lines from the file named by `HADES_BACKUP_CONF` (default `/etc/hades/backup.conf`, missing is fine). The environment wins.
  - `read_password(path: Path) -> str`
  - `class Arango` with `__init__(self, socket: Path, user: str, password: str)` and `request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]`. HTTP over the Unix socket with a Basic login header, as `scripts/install/setup-arangodb-user.sh:57-66` does it.
  - `list_databases(arango: Arango) -> list[str]`: `GET /_api/database`, minus `_system`, sorted.
  - `safe_name(name: str) -> str`: `urllib.parse.quote(name, safe="")`. Raises `Refused` for `""`, `"."` and `".."`.
  - `run_tool(tool: str, args: list[str], cfg: Config, user: str, password: str, database: str, timeout_s: int) -> subprocess.CompletedProcess`
  - `read_dump(dump_dir: Path) -> dict[str, dict]`: collection name to `{"type": int, "indexes": list[dict], "files": list[Path]}`.
  - `iter_documents(files: list[Path]) -> Iterator[dict]`
  - `@dataclass(frozen=True) class Backup` with `run: str, database: str, path: Path, ok: bool, finished: datetime | None`, and `backups(cfg: Config) -> list[Backup]`. `ok` means the folder has no `.partial` ending and holds `manifest.json`. With a manifest, `database` and `finished` come from it. Without one, `database` is the folder name unquoted and `finished` is the folder's change time.
  - `envelope(command: str, success: bool, data: dict) -> None`
  - `main(argv: list[str]) -> int`, with the subcommand `run`.
- Produces, in `scripts/tests/backup_fakes.py`:
  - `load_tool()`: the script loaded as a module (it has no `.py` ending, so use `importlib.machinery.SourceFileLoader`).
  - `ALPHA` and `BETA`: two database fixtures of the form `{"collections": {name: {"type", "docs", "indexes"}}, "graphs": [...]}`. `ALPHA` holds `notes` (type 2) with `{"_key": "n1", "text": "first"}` and `{"_key": "n2", "text": "second", "embedding": [0.5] * 64}` and a persistent index on `["text"]`, the edge collection `links` (type 3) with `{"_key": "e1", "_from": "notes/n1", "_to": "notes/n2"}`, and the graph `{"_key": "notes_graph", "edgeDefinitions": [{"collection": "links", "from": ["notes"], "to": ["notes"]}], "orphanCollections": []}`. `BETA` holds `pages` with 3 documents and no graph.
  - `class Fixture(databases: dict | None = None)`, default `{"alpha_kb": ALPHA, "beta_kb": BETA}`. It makes a temp folder, starts a fake ArangoDB on a Unix socket in a thread, and writes fake `arangodump`, `arangorestore` and `systemctl` into `bin/`. Attributes: `root`, `backup_dir`, `password`, `root_password`, `password_file`, `root_password_file`, `env`. Methods: `plan(database: str, outcome: str)`, `run(*args: str, env: dict | None = None) -> subprocess.CompletedProcess`, `calls() -> list[dict]`, `requests() -> list[dict]`, `grants() -> dict[tuple[str, str], str]`, `latest(database: str) -> Path`, `data(done) -> dict`, `close()`.
  - `Fixture.env` sets `PATH` to `bin/` then `/usr/bin:/bin`, and `HADES_BACKUP_DIR`, `HADES_BACKUP_SOCKET`, `HADES_BACKUP_USER=hades_backup`, `HADES_BACKUP_PASSWORD_FILE`, `HADES_BACKUP_REQUIRE_MOUNT=0`, `HADES_BACKUP_MIN_FREE_GIB=0` and `HADES_BACKUP_CONF=/nonexistent`. `run` merges its `env` argument over it.
  - `Fixture.close()` fails the test if any fake `systemctl` call or any HTTP `DELETE` was recorded.

What the fakes do, so every later task can rely on it:

- The fake `arangodump` records its `argv` and environment. For `--version` it prints `3.12.14`. Otherwise it writes the database named by `--server.database` into `--output-directory`, as `<collection>_<md5 of name>.structure.json` and `<collection>_<md5 of name>.data.json.gz`, one bare JSON document per line with `_id` and `_rev` added as ArangoDB does, plus `dump.json`. It writes two system collections, `_graphs` (the fixture's graphs) and an empty `_analyzers`, only when `--include-system-collections true` is in its arguments. A real empty database has system collections too. Outcomes set by `plan`: `ok`, `fail` (exit 1), `truncate` (cuts one `.gz` file in half and exits 0), `hang` (sleeps 600 seconds), `envelope` (each line is `{"type": 2300, "data": <document>}`).
- The fake `arangorestore` records its call and stores what it "loaded" for the target database in a state file that the fake server reads. Outcomes: `ok`, `fail`, `short` (one document fewer in the first collection), `novector` (leaves out indexes of type `vector`).
- The fake server checks the Basic login against the two known passwords and answers 401 otherwise. Routes: `GET /_api/version`, `GET` and `POST /_api/database` (409 if the name exists), `GET` and `POST /_api/user`, `PATCH /_api/user/{user}`, `PUT /_api/user/{user}/database/{db}`, and for a restored database `GET /_db/{db}/_api/collection/{name}/count`, `GET /_db/{db}/_api/gharial` and `GET /_db/{db}/_api/index?collection={name}`. It records every request with the user, the body and the time.

- [ ] **Step 1: Write the fakes and the failing tests.** In `test_hades_backup.py`, a base class builds a `Fixture` in `setUp` and closes it with `addCleanup`.

```python
def test_every_database_is_backed_up_without_being_named(self):
    done = self.fx.run("run")
    self.assertEqual(done.returncode, 0, done.stderr)
    status = json.loads((self.fx.backup_dir / "status.json").read_text())
    self.assertEqual(sorted(status["databases"]), ["alpha_kb", "beta_kb"])   # _system is left out
    manifest = json.loads((self.fx.latest("alpha_kb") / "manifest.json").read_text())
    self.assertEqual(manifest["collections"]["notes"]["documents"], 2)
    self.assertEqual(manifest["collections"]["links"]["type"], 3)
    self.assertEqual(manifest["collections"]["notes"]["indexes"][0]["fields"], ["text"])
    self.assertEqual(manifest["graphs"], ["notes_graph"])
    for name, digest in manifest["files"].items():
        raw = (self.fx.latest("alpha_kb") / name).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)

def test_the_password_reaches_the_tool_by_environment_only(self):
    done = self.fx.run("run", env={"ARANGO_ROOT_PASSWORD": "not-for-the-tool"})
    dumps = [c for c in self.fx.calls() if c["tool"] == "arangodump" and "--version" not in c["argv"]]
    self.assertEqual(len(dumps), 2)
    for call in dumps:
        self.assertNotIn(self.fx.password, " ".join(call["argv"]))
        self.assertIn("@HADES_BACKUP_TOOL_PASSWORD@", call["argv"])
        self.assertEqual(call["env"]["HADES_BACKUP_TOOL_PASSWORD"], self.fx.password)
        self.assertNotIn("ARANGO_ROOT_PASSWORD", call["env"])     # the caller's environment stays behind
    written = "".join(p.read_text(errors="replace") for p in self.fx.backup_dir.rglob("*.json"))
    self.assertNotIn(self.fx.password, done.stdout + done.stderr + written)

def test_one_failed_database_does_not_stop_the_rest(self):
    self.fx.plan("beta_kb", "fail")
    done = self.fx.run("run")
    self.assertEqual(done.returncode, 1)
    data = self.fx.data(done)
    self.assertTrue(data["databases"]["alpha_kb"]["ok"])
    self.assertFalse(data["databases"]["beta_kb"]["ok"])
    self.assertIn("arangodump exited 1", data["databases"]["beta_kb"]["error"])
    self.assertTrue((self.fx.latest("alpha_kb") / "manifest.json").is_file())

def test_a_dump_that_cannot_be_read_back_is_not_a_good_backup(self):
    self.fx.plan("alpha_kb", "truncate")
    done = self.fx.run("run")
    self.assertEqual(done.returncode, 1)
    tool = load_tool()
    good = [b for b in tool.backups(tool.load_config(self.fx.env)) if b.ok]
    self.assertEqual([b.database for b in good], ["beta_kb"])
```

  Also write these, each with the assertion given:

  | Test | Assertion |
  |---|---|
  | `test_an_empty_database_is_a_good_backup` | a `Fixture` with `{"empty_kb": {"collections": {}, "graphs": []}}`: exit 0, `"ok": true` for it, `manifest["graphs"] == []`, and every name in `manifest["collections"]` starts with `_` |
  | `test_odd_names_stay_inside_the_backup_folder` | `safe_name("a b/c") == "a%20b%2Fc"`. `safe_name("..")` raises `Refused`. A database named `has space` is backed up into a folder named `has%20space`, and its manifest says `"database": "has space"` |
  | `test_a_marker_line_is_read_as_its_document` | outcome `envelope`: the counts equal those of outcome `ok` |
  | `test_a_tool_that_runs_too_long_is_stopped` | outcome `hang`: `tool.run_tool("arangodump", [...], cfg, user, password, "alpha_kb", timeout_s=1)` raises `subprocess.TimeoutExpired` within 10 seconds, and `run` records such a database with an error that holds `timed out` |
  | `test_everything_written_is_private` | every path under `backup_dir`: folders `0o700`, files `0o600` |
  | `test_a_password_file_others_can_read_is_refused` | mode `0o644`: exit 2, no `arangodump` call |
  | `test_a_password_with_an_at_sign_is_refused` | exit 2, the text says `@` |
  | `test_a_folder_that_is_not_a_mount_point_is_refused` | `HADES_BACKUP_REQUIRE_MOUNT=1`: exit 2, `is not a mount point`, nothing written |
  | `test_a_missing_folder_is_refused` | `HADES_BACKUP_DIR` names no folder: exit 2, and the folder is not made |
  | `test_too_little_free_space_is_refused` | `HADES_BACKUP_MIN_FREE_GIB=999999`: exit 2, no `arangodump` call |
  | `test_a_setting_that_is_not_a_number_is_refused` | `HADES_BACKUP_KEEP_DAILY=many`: exit 2, the text names the setting |
  | `test_a_tool_of_another_version_is_refused` | the fake prints `3.11.0`: exit 2, the text names both versions |
  | `test_a_wrong_password_is_refused` | exit 2, `ArangoDB refused the login for hades_backup`, and `status.json` says `"ok": false` with that text under `error` |
  | `test_a_second_run_at_the_same_time_is_refused` | the test holds `fcntl.flock` on `backup_dir/.lock`: exit 2 |

- [ ] **Step 2: Run them and watch them fail**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: every test errors, because `deploy/systemd/hades-backup` does not exist.

- [ ] **Step 3: Implement `run`.** The parts the tests do not decide:

  - `read_password` refuses a file that is missing, empty, not owned by the user running the script, or readable or writable by group or others. It strips one trailing newline. It refuses a password that holds `@`, a space or a control character, because the ArangoDB tools read `@NAME@` as a placeholder (documentation page "Configuration").
  - `run_tool` runs this command, with the environment `{"PATH": <inherited>, "LANG": "C", "HADES_BACKUP_TOOL_PASSWORD": password}` and nothing else. It kills the whole process group at the time limit.

    ```
    <tool> --configuration none --server.endpoint unix://<cfg.socket>
      --server.username <user> --server.password @HADES_BACKUP_TOOL_PASSWORD@
      --server.database <database> --threads 2 <args...>
    ```

  - For a dump, `args` is `--include-system-collections true --compress-output true --output-directory <folder>/dump`.
  - Before any dump, in this order, each a `Refused`: the folder is missing. `require_mount` is on and `os.path.ismount` is false. Free space is under `min_free_gib`. The lock `dir/.lock` is held (`fcntl.flock`, non-blocking). The password file fails `read_password`. `GET /_api/version` gets no answer (`ArangoDB did not answer on <socket>`) or 401. The first two numbers of `arangodump --version` and of the server version differ.
  - The run id is the UTC start time as `%Y%m%dT%H%M%SZ`. If `runs/<id>` exists, wait one second and take the time again.
  - For each database: make `runs/<run>/<safe_name>.partial/`, dump into it, call `read_dump`, count each collection with `iter_documents`, hash every file, write `manifest.json`, then rename the folder to drop `.partial`. Any error leaves the `.partial` folder and records the database as failed.
  - `read_dump` pairs files by name: for `X.structure.json`, the data files are those named `X.data.json`, `X.data.json.gz`, or `X.<number>.data.json.gz`. The collection name and type come from `parameters` inside the structure file. Indexes of type `primary` and `edge` are left out.
  - `iter_documents` accepts a line that is a JSON object with `_key`, or an object with `type` 2300 and an object `data` that has `_key`. Any other line raises an error that names the file. A gzip file that ends early raises too.
  - `manifest.json`: `{"format": "hades-backup/1", "database", "run", "started", "finished", "server_version", "tool_version", "bytes", "collections": {name: {"type", "documents", "indexes"}}, "graphs": [names from the _graphs collection, sorted], "files": {path relative to the database folder: sha256}}`.
  - `run.json` and `status.json` hold the same object: `{"format": "hades-backup-status/1", "run", "started", "finished", "ok", "server_version", "tool_version", "databases": {name: {"ok", "error"?, "bytes", "documents", "seconds"}}}`. A refusal after the lock is taken (password file, login, version) writes only `status.json`, with `"run": null`, `"ok": false`, `"error"` and no databases. An earlier refusal writes nothing.
  - Set `os.umask(0o077)` first.

- [ ] **Step 4: Run the tests**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: all pass.

- [ ] **Step 5: Commit** `Back up every database through ArangoDB's own socket (s33)`.

### Task 2: The plain export

**Proof:** local. (depends on g14-export-vectors for the default)

**Files:**
- Modify: `deploy/systemd/hades-backup`
- Modify: `scripts/tests/test_hades_backup.py`

**Interfaces:**
- Consumes: `Config`, `read_dump`, `iter_documents`, `safe_name`, `backups`, `Refused`, `Fixture` (Task 1).
- Produces:
  - `is_vector(value) -> bool`: a `list` of 64 or more items, every item an `int` or `float` and not a `bool`, and at least one a `float` that is not a whole number.
  - `strip_vectors(doc: dict, keep: bool) -> tuple[dict, dict[str, int]]`: the document without vector fields, and a count for each dotted path left out. It looks inside nested objects, not inside lists.
  - `write_export(cfg: Config, database: str, db_dir: Path, out_dir: Path) -> dict`: writes the export and returns its manifest.
  - Subcommand `export --database NAME [--run ID] --out DIR`. The newest good backup is the default.
  - `run` calls `write_export` for each good database, into `cfg.dir / "export" / safe_name(name)`, and records `export_ok` for it. A failed export makes the run exit `1`.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_export_is_one_readable_file_per_collection(self):
    self.fx.run("run")
    out = self.fx.backup_dir / "export" / "alpha_kb"
    self.assertEqual(sorted(p.name for p in out.iterdir()),
                     ["README.txt", "graphs.json", "links.jsonl", "manifest.json", "notes.jsonl"])
    notes = [json.loads(line) for line in (out / "notes.jsonl").read_text().splitlines()]
    self.assertEqual([n["_key"] for n in notes], ["n1", "n2"])
    self.assertEqual(notes[0]["text"], "first")
    edge = json.loads((out / "links.jsonl").read_text())
    self.assertEqual((edge["_from"], edge["_to"]), ("notes/n1", "notes/n2"))
    self.assertEqual(json.loads((out / "graphs.json").read_text())[0]["_key"], "notes_graph")

def test_vectors_are_left_out_and_counted(self):
    self.fx.run("run")
    out = self.fx.backup_dir / "export" / "alpha_kb"
    self.assertNotIn("embedding", (out / "notes.jsonl").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    self.assertEqual(manifest["format"], "hades-plain-export/1")
    self.assertEqual(manifest["with_vectors"], False)
    self.assertEqual(manifest["collections"]["notes"],
                     {"kind": "document", "file": "notes.jsonl", "documents": 2,
                      "sha256": hashlib.sha256((out / "notes.jsonl").read_bytes()).hexdigest(),
                      "left_out": {"embedding": 1}})
    self.assertEqual(manifest["collections"]["links"]["kind"], "edge")
    self.assertEqual(manifest["skipped"], ["_analyzers"])

def test_a_long_list_of_whole_numbers_is_kept(self):
    tool = load_tool()
    doc = {"_key": "k", "offsets": list(range(200)), "scores": [1.0] * 64,
           "embedding": [0.25] * 64, "nested": {"late": [0.5] * 2048}}
    kept, left_out = tool.strip_vectors(doc, keep=False)
    self.assertEqual(sorted(kept), ["_key", "nested", "offsets", "scores"])
    self.assertEqual(kept["nested"], {})
    self.assertEqual(left_out, {"embedding": 1, "nested.late": 1})
```

  Also:

  | Test | Assertion |
  |---|---|
  | `test_keeping_vectors_is_a_setting` | `HADES_BACKUP_EXPORT_VECTORS=1`: `notes.jsonl` holds `embedding`, `with_vectors` is `true`, `left_out` is `{}` |
  | `test_an_odd_collection_name_gets_a_safe_file` | a collection named `my notes`: the file is `my%20notes.jsonl`, and the manifest key is `my notes` |
  | `test_an_export_of_a_named_run` | one run, then `export --database alpha_kb --run <its id> --out <new folder>`: exit 0, and `manifest["source_run"]` is that id. A run id that does not exist: exit 2 |
  | `test_export_refuses_a_folder_that_is_not_empty` | `--out` names a folder with a file in it: exit 2, the file is untouched |
  | `test_a_failed_export_keeps_the_last_one` | after one good run, call `write_export` on a database folder whose data file was cut short: it raises, and `export/alpha_kb/notes.jsonl` still holds the old two lines |
  | `test_the_readme_is_the_fixed_text` | `README.txt` equals the text in step 3 |

- [ ] **Step 2: Run them and watch them fail**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: the new tests fail. `strip_vectors` does not exist and no `export` folder is written.

- [ ] **Step 3: Implement.**

  - Build the export in a hidden folder beside the target (`.<name>.new`). Swap it in only when every file is written: rename the old one aside, rename the new one in, delete the old one.
  - A collection whose name starts with `_` gets no file. `_graphs` becomes `graphs.json`, a JSON list of its documents. The others are listed in `skipped`.
  - The export manifest: `{"format": "hades-plain-export/1", "database", "source_run", "server_version", "created", "with_vectors", "collections": {name: {"kind": "document" or "edge", "file", "documents", "sha256", "left_out"}}, "skipped": [...]}`. `kind` is `edge` for type 3.
  - `README.txt` is exactly this. With `export_vectors` on, the last two lines become the one line `Vectors (embeddings) are included.`

    ```
    This folder is a plain export of one HADES database.
    It needs no database software to read.

    Each .jsonl file is one collection. Each line is one JSON document.
    _key is the name of a document inside its collection.
    _id is the collection name, a slash, and the _key.
    In an edge file, _from and _to hold the _id of the two documents the edge joins.
    graphs.json lists the named graphs: which edge files join which document files.
    manifest.json lists every file with its document count and its SHA-256.

    Vectors (embeddings) are left out. They are rebuilt by ingesting the sources again.
    manifest.json names each field that was left out, and how many times.
    ```

- [ ] **Step 4: Run the tests**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: all pass.

- [ ] **Step 5: Commit** `Write a plain JSON Lines export from each backup (s33)`.

### Task 3: Retention, list, verify, check and alert

**Proof:** local. (depends on g14-backup-retention for two defaults, and on g14-backup-alarm for `alert`)

**Files:**
- Modify: `deploy/systemd/hades-backup`
- Modify: `scripts/tests/test_hades_backup.py`

**Interfaces:**
- Consumes: `Backup`, `backups`, `Config`, `Arango`, `list_databases`, `Fixture` (Task 1).
- Produces:
  - `plan_prune(items: list[Backup], existing: set[str], now: datetime, keep_daily: int, keep_weekly: int, keep_gone_days: int) -> list[Backup]`: the backups to delete. It deletes nothing itself.
  - Subcommands `list [--database NAME]`, `verify --database NAME [--run ID]`, `check [--max-age-hours N]` and `alert UNIT`.
  - `run` calls `plan_prune` after the dumps and exports, deletes what it returns, removes each run folder that holds no database folder any more, and records `"pruned": <count>` in `run.json`.

- [ ] **Step 1: Write the failing tests.** `night(tool, database, when, ok=True)` is a local helper that returns a `tool.Backup` with `finished=when`.

```python
SUNDAY = datetime(2026, 12, 27, 3, 15, tzinfo=timezone.utc)

def test_seven_days_and_four_weeks_are_kept(self):
    tool = load_tool()
    nights = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n)) for n in range(40)]
    gone = tool.plan_prune(nights, {"alpha_kb"}, SUNDAY + timedelta(hours=1), 7, 4, 30)
    kept = sorted(b.finished.date().isoformat() for b in nights if b not in gone)
    self.assertEqual(kept, ["2026-12-06", "2026-12-13", "2026-12-20", "2026-12-21", "2026-12-22",
                            "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27"])

def test_failed_nights_do_not_cost_the_newest_good_backup(self):
    tool = load_tool()
    good = night(tool, "alpha_kb", SUNDAY - timedelta(days=20))
    failed = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n), ok=False) for n in range(10)]
    gone = tool.plan_prune([good, *failed], {"alpha_kb"}, SUNDAY, 7, 4, 30)
    self.assertNotIn(good, gone)
    self.assertEqual(sorted(b.finished for b in gone), sorted(b.finished for b in failed[1:]))

def test_a_database_that_is_gone_keeps_its_backups_for_thirty_days(self):
    tool = load_tool()
    last = night(tool, "dropped_kb", SUNDAY - timedelta(days=29))
    self.assertEqual(tool.plan_prune([last], set(), SUNDAY, 7, 4, 30), [])
    self.assertEqual(tool.plan_prune([last], set(), SUNDAY + timedelta(days=2), 7, 4, 30), [last])

def test_a_database_made_after_the_last_run_is_not_stale(self):
    self.fx.run("run")
    self.fx.add_database("gamma_kb", BETA)        # the fake server now lists a third database
    done = self.fx.run("check")
    self.assertEqual(done.returncode, 0, done.stdout)
    self.assertEqual(self.fx.data(done)["stale"], [])
    late = self.fx.run("check", "--max-age-hours", "0")
    self.assertEqual(late.returncode, 1)
    self.assertEqual(self.fx.data(late)["stale"], ["alpha_kb", "beta_kb", "gamma_kb"])
```

  `Fixture.add_database(name, fixture)` is added to `backup_fakes.py` in this task.

  Also:

  | Test | Assertion |
  |---|---|
  | `test_check_names_a_database_with_no_fresh_backup` | after one run, set `finished` in the manifest of `beta_kb` to three days ago: exit 1, `stale == ["beta_kb"]` |
  | `test_check_reports_a_failed_night_without_calling_it_stale` | run once, then `plan("beta_kb", "fail")` and run again: exit 0, `stale == []`, `last_run_ok` is `false` |
  | `test_check_fails_when_no_run_was_ever_made` | an empty backup folder: exit 1, `data["newest_run"]` is `null` |
  | `test_check_cannot_reach_the_server` | a socket path with no server: exit 2 |
  | `test_a_run_prunes_the_half_written_folder_of_an_older_run` | run with `plan("beta_kb", "fail")`, then `plan("beta_kb", "ok")` and run again: no `.partial` folder is left, each database has a good backup, and the newest `run.json` has a `pruned` count of 1 or more |
  | `test_list_shows_each_kept_backup` | `data["backups"]` has one entry for each database with `run`, `database`, `ok`, `finished`, `bytes`, `documents`, `collections` (name to count, so `{"_analyzers": 0, "_graphs": 1, "links": 1, "notes": 2}` for `alpha_kb`) and `graphs` (`["notes_graph"]`) |
  | `test_verify_finds_a_changed_file` | flip one byte in a dump file: exit 1, `data["changed"]` names the file. Untouched: exit 0 |
  | `test_alert_sends_one_line_with_counts_and_no_names` | after a run where `beta_kb` failed, `HADES_BACKUP_NOTIFY` is a script that copies stdin to a file: the file holds `hades-backup.service`, `1 of 2`, and neither `alpha_kb` nor `beta_kb` |
  | `test_alert_after_a_refused_run_says_so` | after a run with a wrong password: the line holds `refused before it started` and not the refusal text |
  | `test_alert_without_a_command_prints_the_line` | no `HADES_BACKUP_NOTIFY`: exit 0, the line is on stderr |
  | `test_alert_fails_when_the_command_fails` | the command exits 3: exit 1 |

- [ ] **Step 2: Run them and watch them fail**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: the new tests fail. `plan_prune` does not exist and the subcommands are unknown.

- [ ] **Step 3: Implement.** The rules of `plan_prune`, for each database on its own:

  1. Good backups are grouped by the UTC date of `finished`. Keep the newest of each of the `keep_daily` most recent dates that have one.
  2. Good backups are grouped by ISO year and week. Keep the newest of each of the `keep_weekly` most recent weeks that have one.
  3. Delete every other good backup.
  4. Delete every backup that is not good, except those of the newest run of all. They stay for a look at what went wrong.
  5. If the database is not in `existing` and its newest good backup is older than `keep_gone_days`, delete all of its backups.

  `check` lists the databases, then calls one stale when it has no good backup younger than the limit. A database that the newest `run.json` does not list is not stale while that run is younger than the limit. `check` reads the run folders, not `status.json`. It also fails when no `run.json` exists. It reports `last_run_ok` and does not fail on it, because a failed night is the backup unit's own failure (design section 7). Its data is `{"ok", "checked", "stale", "newest_run", "last_run_ok", "max_age_hours"}`.

  `alert` reads only `status.json`. It makes no call to ArangoDB, so it works when the server is down. The line is `HADES backup: <unit> failed. Last run <run>: <failed> of <total> databases failed. Run "hades-backup check" on the backend host.` With no `status.json` the middle sentence is `No run is recorded.` When `status.json` has `"run": null`, it is `The last run was refused before it started.` It runs `shlex.split(cfg.notify)` with the line on stdin and a limit of 60 seconds.

- [ ] **Step 4: Run the tests**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: all pass.

- [ ] **Step 5: Commit** `Prune old backups, check for stale ones and send an alert (s33)`.

### Task 4: The two root commands: init-account and restore

**Proof:** local.

**Files:**
- Modify: `deploy/systemd/hades-backup`
- Modify: `scripts/tests/test_hades_backup.py`

**Interfaces:**
- Consumes: everything from Task 1, and `backups` to find the newest good backup.
- Produces:
  - Subcommand `init-account [--root-password-file FILE]`.
  - Subcommand `restore --database NAME --as NEW [--run ID] [--root-password-file FILE]`.
  - `root_password(args, environ) -> str`: from `ARANGO_ROOT_PASSWORD`, else from the file through `read_password`. Neither: `Refused("no root password: set ARANGO_ROOT_PASSWORD or name --root-password-file")`. There is no flag that takes the password itself.
  - Restore data: `{"database", "restored_as", "run", "collections": {name: {"expected", "found"}}, "differences": [...], "warnings": [...], "closed_to": [...]}`.

- [ ] **Step 1: Write the failing tests.** `self.restore(*extra, as_name="alpha_check")` runs `restore --database alpha_kb --as <as_name> --root-password-file <fx.root_password_file>` plus `extra`, after one good `run`.

```python
def test_restore_under_a_new_name_matches_every_count(self):
    done = self.restore()
    self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
    data = self.fx.data(done)
    self.assertEqual(data["collections"]["notes"], {"expected": 2, "found": 2})
    self.assertEqual(data["differences"], [])
    call = [c for c in self.fx.calls() if c["tool"] == "arangorestore"][-1]
    argv = call["argv"]
    self.assertEqual(argv[argv.index("--server.database") + 1], "alpha_check")
    self.assertEqual(argv[argv.index("--create-database") + 1], "false")
    self.assertEqual(argv[argv.index("--include-system-collections") + 1], "true")
    self.assertNotIn(self.fx.root_password, " ".join(argv))

def test_a_restored_database_is_closed_before_any_data_is_loaded(self):
    done = self.restore()
    grants = self.fx.grants()
    self.assertEqual(grants[("hades", "alpha_check")], "none")
    self.assertEqual(grants[("laptop", "alpha_check")], "none")
    self.assertNotIn(("root", "alpha_check"), grants)
    self.assertNotIn(("hades_backup", "alpha_check"), grants)
    self.assertEqual(sorted(self.fx.data(done)["closed_to"]), ["hades", "laptop"])
    load = [c for c in self.fx.calls() if c["tool"] == "arangorestore"][-1]["time"]
    closing = [r["time"] for r in self.fx.requests() if r["method"] == "PUT" and "alpha_check" in r["path"]]
    self.assertTrue(closing and max(closing) < load)

def test_restore_onto_a_name_that_exists_changes_nothing(self):
    done = self.restore(as_name="beta_kb")
    self.assertEqual(done.returncode, 2)
    self.assertIn("exists", self.fx.data(done)["refused"])
    self.assertEqual([c for c in self.fx.calls() if c["tool"] == "arangorestore"], [])
    self.assertEqual([r for r in self.fx.requests() if r["method"] in ("POST", "PUT")], [])

def test_a_count_that_differs_fails_and_leaves_the_copy_closed(self):
    self.fx.plan("alpha_check", "short")
    done = self.restore()
    self.assertEqual(done.returncode, 1)
    self.assertEqual(self.fx.data(done)["differences"],
                     [{"collection": "notes", "expected": 2, "found": 1}])
    self.assertEqual(self.fx.grants()[("hades", "alpha_check")], "none")
```

  The fake server's account list for these tests is `root`, `hades`, `hades_backup` and `laptop`.

  Also:

  | Test | Assertion |
  |---|---|
  | `test_a_name_taken_between_the_check_and_the_create_is_refused` | the fake answers 409 to `POST /_api/database`: exit 2, no `arangorestore` call |
  | `test_a_changed_backup_file_is_refused_before_any_write` | flip one byte in the dump: exit 2, no `POST`, no `arangorestore` call |
  | `test_system_and_bad_names_are_refused` | `--as _system`, `--database _system`, `--as "bad name"` and `--as` of 65 letters: each exit 2. The name rule is `[A-Za-z0-9_-]`, 1 to 64 characters, as `is_valid_db_name` (`crates/hades-cli/src/commands/mcp_server.rs:705`) |
  | `test_a_missing_vector_index_is_a_warning` | `ALPHA` with a `vector` index and outcome `novector`: exit 0, the index is named in `warnings`, `differences` is `[]` |
  | `test_a_missing_persistent_index_fails` | the fake drops the `persistent` index: exit 1 |
  | `test_a_missing_named_graph_fails` | the fake loads no `_graphs`: exit 1, `differences` names `notes_graph` |
  | `test_a_failed_load_leaves_the_copy_and_says_so` | outcome `fail`: exit 1, the error names `alpha_check`, and it stays closed |
  | `test_restore_needs_the_root_password` | no file and no variable: exit 2 with the text above |
  | `test_init_account_makes_a_read_only_account_and_a_private_file` | `init-account` on a server with no `hades_backup`: one `POST /_api/user`, then `PUT` grants `ro` on `_system` and on `*`. The password file is `0o600`, and a `run` with it then exits 0 |
  | `test_init_account_resets_an_account_that_exists` | a second `init-account`: a `PATCH /_api/user/hades_backup`, a new password in the file, the same two grants |
  | `test_init_account_refuses_root_and_hades` | `HADES_BACKUP_USER=root`, then `hades`: each exit 2 |
  | `test_no_root_command_prints_a_password` | neither password is in the stdout or stderr of `init-account` or `restore` |

- [ ] **Step 2: Run them and watch them fail**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: the new tests fail, because the two subcommands are unknown.

- [ ] **Step 3: Implement.**

  `init-account`, in this order:
  1. Make a password with `secrets.token_urlsafe(32)`. Write it to a temp file beside the password file, mode `0600`.
  2. As root: `POST /_api/user {"user", "passwd", "active": true}`. On 409, `PATCH /_api/user/<user> {"passwd"}`.
  3. `PUT /_api/user/<user>/database/_system {"grant": "ro"}` and `PUT /_api/user/<user>/database/%2A {"grant": "ro"}`. The wildcard is spelled `%2A` in the path, as `scripts/verify_database_acl.py:116` does.
  4. Rename the temp file onto the password file. If step 2 or 3 fails, remove the temp file.

  `restore`, in the order of design section 6. The points the tests do not decide:
  - The list of databases is read as root with `GET /_api/database`.
  - Accounts come from `GET /_api/user`. Every account except `root` and `cfg.user` gets `PUT /_api/user/<name>/database/<new> {"grant": "none"}`.
  - The load is `run_tool("arangorestore", ["--create-database", "false", "--include-system-collections", "true", "--input-directory", <backup>/dump], cfg, "root", <root password>, <new>, ...)`.
  - The count and index comparison covers the collections whose name does not start with `_`. A new database fills some system collections by itself, so their counts prove nothing. Named graphs are compared by name through `GET /_db/<new>/_api/gharial`.
  - An index is the same when its `type` and its `fields` are the same.
  - On success, stderr gets three lines: the copy's name, that only root can open it, and that the owner is granted by hand or with `hades user transfer`.

- [ ] **Step 4: Run the tests**

Run: `python3 -m unittest discover -s scripts/tests -p test_hades_backup.py -v`
Expected: all pass.

- [ ] **Step 5: Commit** `Restore a backup under a new name, closed and checked (s33)`.

### Task 5: The contract on a real ArangoDB with logins on

**Proof:** CI. The local part is a compile check and one unit test. Needs s34 on `main` (see "Order and one dependency").

**Files:**
- Create: `scripts/tests/backup_contract.py`
- Modify: `scripts/test_isolated_database.py`
- Modify: `scripts/tests/test_isolated_runner.py`
- Modify: `.github/workflows/ci.yml`
- Modify: `docs/specs/workstation-specific-tests.md`

**Interfaces:**
- Consumes: the finished script, and from s34 the runner's logins-on server: the `--accounts` flag, `root_password`, `first_contact()`, and the variables `ARANGO_AUTH_SOCKET`, `ARANGO_AUTH_ROOT_PASSWORD`, `ARANGO_AUTH_TESTS`. If a name differs on `main`, follow `main`.
- Produces:
  - Runner flag `--backup`, in the same exclusive group as `--accounts`.
  - `tool_wrapper(tool: str, root: Path, image: str, uid: int, gid: int) -> str` in the runner.
  - CI step "Backup, export and restore contract with logins on".

How the test reaches the dump tools. They exist only inside the pinned ArangoDB image. In `--docker` mode the runner writes two wrapper scripts, `arangodump` and `arangorestore`, into `<root>/bin` and puts that folder first on `PATH`. Each wrapper runs its tool in a new container that shares the private socket through the same bound folder:

```sh
#!/bin/sh
exec docker run --rm --network none --user <uid>:<gid> --read-only --tmpfs /tmp:rw,size=64m \
  --cpus 1 --memory 512m --pids-limit 64 \
  --mount type=bind,src=<root>,dst=<root> --env HADES_BACKUP_TOOL_PASSWORD \
  --entrypoint <tool> <image> "$@"
```

The folder is bound at the same path inside and outside, so the socket path and the output folder need no translation. `--env NAME` with no value passes the variable through, so the password is on no command line here either. In `--arangod` mode there is no wrapper: the runner puts the folder that holds `arangodump` first on `PATH` (the folder of `arangod`, else its sibling `bin`), and fails with a clear message if the tool is in neither.

- [ ] **Step 1: Write the failing runner test** in `scripts/tests/test_isolated_runner.py`:

```python
def test_a_tool_wrapper_shares_the_folder_and_names_no_secret(self):
    text = runner.tool_wrapper("arangodump", Path("/tmp/hades-tests-x"), "arangodb@sha256:abc", 1000, 1000)
    self.assertIn("--network none", text)
    self.assertIn("--mount type=bind,src=/tmp/hades-tests-x,dst=/tmp/hades-tests-x", text)
    self.assertIn("--env HADES_BACKUP_TOOL_PASSWORD ", text)
    self.assertNotIn("HADES_BACKUP_TOOL_PASSWORD=", text)
    self.assertIn("--entrypoint arangodump arangodb@sha256:abc", text)
    self.assertTrue(text.rstrip().endswith('"$@"'))
```

Run: `python3 -m unittest discover -s scripts/tests -p test_isolated_runner.py -v`
Expected: FAIL, the runner has no `tool_wrapper`.

- [ ] **Step 2: Add the `--backup` mode to the runner.**
  - `--backup` starts the same server as `--accounts`. Wherever s34 tests `args.accounts` to set up that server, test `args.accounts or args.backup`.
  - After the server is ready, when `args.backup`: write the wrappers (Docker mode) or find the tool folder (`--arangod` mode). Make `<root>/backup-contract/`. Then run `python3 scripts/tests/backup_contract.py` as a child with the runner's `env` plus `ARANGO_AUTH_SOCKET`, `ARANGO_AUTH_ROOT_PASSWORD`, `ARANGO_AUTH_TESTS=1`, `HADES_BACKUP_CONTRACT_ROOT=<root>/backup-contract` and the new `PATH`.
  - Start the child with `start_new_session=True` and `preexec_fn=lower_priority`, as the server launch does for Docker (`scripts/test_isolated_database.py:267`). Do not use `bounded_process`: the wrappers start the Docker client.
  - Send the child's output to `<root>/backup-contract.log`. Record `results["backup-contract"]`. Stop its process group in a `finally`, as `run_reading_e2e` does. Then return.
  - The CI artifact patterns are `/tmp/hades-tests-*/*.log` and `results.json`. The dumps and the password files sit one folder deeper, so they are not uploaded. Keep it that way.

- [ ] **Step 3: Write `scripts/tests/backup_contract.py`.** A `unittest` file that fails (does not skip) when `ARANGO_AUTH_TESTS=1` and a variable is missing. It loads the script with `backup_fakes.load_tool()` to reuse `Arango`, and it runs the script itself as a subprocess. Names carry the process id, such as `bk<pid>_a`. All setup is done as root with the root password from the environment. Checks, in one ordered test method so the server state carries over:

  1. Create databases `bk<pid>_a` and `bk<pid>_b`. In `_a`: a document collection `notes` with 200 documents, each with an `embedding` of 64 floats, a persistent index on `text`, an edge collection `links` with 50 edges, and a named graph `notes_graph` made through `POST /_db/<a>/_api/gharial`. In `_b`: one collection with 3 documents.
  2. Create an account `bk<pid>_shared` with `rw` on `_system`. It stands in for the shared `hades` account.
  3. Run `init-account` with `HADES_BACKUP_USER=bk<pid>_backup`. Expect exit 0 and a password file of mode `0600`.
  4. Run `run`. Expect exit 0. Both databases are in `status.json` and `_system` is not. The manifest of `_a` says 200, 50 and `notes_graph`.
  5. As the backup account, `POST /_db/<a>/_api/document/notes` answers 403. As the backup account, `POST /_api/database` answers 403.
  6. Create a third database `bk<pid>_c` now, after the grants. Run `run` again. Expect it in `status.json`. This proves the wildcard grant covers a database made later.
  7. The export of `_a` holds `notes.jsonl` with 200 lines and no `embedding`, and `links.jsonl` with 50 lines.
  8. Neither password is in the output of any command above, nor in any `.json` file under the backup folder.
  9. Run `restore --database bk<pid>_a --as bk<pid>_r` with the root password in `ARANGO_ROOT_PASSWORD`. Expect exit 0 and `differences == []`. As root, the count of `notes` in `_r` is 200, the persistent index is there, and `GET /_db/<r>/_api/gharial` lists `notes_graph`.
  10. As `bk<pid>_shared`, `GET /_db/<r>/_api/collection` is refused (401 or 403). Before the restore, the same account could read `_a`, which shows the check is real.
  11. Run the same restore again. Expect exit 2, and the count of `notes` in `_r` is still 200.
  12. `check` exits 0. `check --max-age-hours 0` exits 1.
  13. In `tearDownClass`: as root, drop the four databases and delete the two accounts with raw HTTP calls made by this test file. These `DELETE` calls live only in the test.

  If check 4 or 5 shows that a read-only account cannot dump, stop and report. Do not grant it more. The design's fallback, root, needs the owner's word (design, call 3).

- [ ] **Step 4: Local checks**

Run: `python3 -m py_compile scripts/tests/backup_contract.py scripts/test_isolated_database.py && python3 -m unittest discover -s scripts/tests -p test_isolated_runner.py -v && python3 scripts/test_isolated_database.py --help | grep -- --backup`
Expected: no compile error, the runner tests pass, and one line of help names `--backup`.

- [ ] **Step 5: CI and docs.** Add this step to `.github/workflows/ci.yml`, after "Account wall contracts with logins on":

```yaml
      # The dump tools exist only inside the pinned image. The runner wraps
      # them in one-shot containers on the same private socket (s33).
      - name: Backup, export and restore contract with logins on
        run: python3 scripts/test_isolated_database.py --docker --backup
```

  In `docs/specs/workstation-specific-tests.md`, under "Run database contracts", add a subsection "Backup contract, with logins on": the two commands (`--arangod ... --backup` and `--docker --backup`), what it proves (the list above in four lines), and how it reaches the tools.

- [ ] **Step 6: Commit and push for CI** `Prove backup and restore on an ArangoDB with logins on (s33)`.

Expected in CI: the new step passes, and `backup-contract.log` in the artifact shows `OK`.

### Task 6: Units, timers and the settings file

**Proof:** local, by reading the unit files as text. No systemd tool is run. (depends on g14-backup-location, g14-backup-retention and g14-backup-alarm)

**Files:**
- Create: `deploy/systemd/hades-backup.service`
- Create: `deploy/systemd/hades-backup.timer`
- Create: `deploy/systemd/hades-backup-check.service`
- Create: `deploy/systemd/hades-backup-check.timer`
- Create: `deploy/systemd/hades-backup-alert@.service`
- Create: `deploy/systemd/backup.conf.example`
- Create: `scripts/tests/test_backup_units.py`

**Interfaces:**
- Consumes: the subcommands `run`, `check` and `alert UNIT`, and the settings of design section 8.

- [ ] **Step 1: Write the failing tests.** `unit(name)` reads a file from `deploy/systemd/` with `configparser.ConfigParser(interpolation=None, strict=False)` and `optionxform = str`.

```python
def test_the_backup_unit_is_private_and_cannot_reach_the_network(self):
    service = unit("hades-backup.service")["Service"]
    self.assertEqual(service["Type"], "oneshot")
    self.assertEqual(service["ExecStart"], "/usr/local/bin/hades-backup run")
    self.assertEqual(service["UMask"], "0077")
    self.assertEqual(service["ProtectSystem"], "strict")
    self.assertEqual(service["PrivateNetwork"], "true")
    self.assertEqual(service["RestrictAddressFamilies"], "AF_UNIX")
    self.assertEqual(service["ReadWritePaths"], "/var/backups/hades")
    self.assertNotIn("User", service)                      # root: only root reads a backup
    self.assertNotIn("PASSWORD=", Path(DEPLOY / "hades-backup.service").read_text())

def test_a_failed_run_or_check_starts_the_alert(self):
    for name in ("hades-backup.service", "hades-backup-check.service"):
        self.assertEqual(unit(name)["Unit"]["OnFailure"], "hades-backup-alert@%n.service")
    alert = unit("hades-backup-alert@.service")["Service"]
    self.assertEqual(alert["ExecStart"], "/usr/local/bin/hades-backup alert %i")
    self.assertNotIn("PrivateNetwork", alert)              # the notify command may need the network

def test_the_timers_run_nightly_and_catch_up(self):
    backup = unit("hades-backup.timer")
    self.assertEqual(backup["Timer"]["OnCalendar"], "*-*-* 03:15:00")
    self.assertEqual(backup["Timer"]["Persistent"], "true")
    self.assertEqual(backup["Install"]["WantedBy"], "timers.target")
    check = unit("hades-backup-check.timer")["Timer"]
    self.assertEqual((check["OnCalendar"], check["OnBootSec"]), ("*-*-* 09:00:00", "20min"))

def test_the_settings_example_matches_the_script_defaults(self):
    tool = load_tool()
    example = {}
    for line in (DEPLOY / "backup.conf.example").read_text().splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            example[key] = value
    config = tool.load_config({"HADES_BACKUP_CONF": "/nonexistent", **example})
    self.assertEqual(config, tool.load_config({"HADES_BACKUP_CONF": "/nonexistent"}))
    self.assertNotIn("HADES_BACKUP_NOTIFY", example)       # it is there as a comment only
```

Run: `python3 -m unittest discover -s scripts/tests -p test_backup_units.py -v`
Expected: every test errors, because the files do not exist.

- [ ] **Step 2: Write the files.** `hades-backup.service`, under a header comment in the style of `deploy/systemd/hades-viewer.service:1-21` that says what it does, that it uses ArangoDB's own socket and why, where the password is, and the two install lines:

```ini
[Unit]
Description=HADES backup of every ArangoDB database
After=arangodb3.service
RequiresMountsFor=/var/backups/hades
OnFailure=hades-backup-alert@%n.service

[Service]
Type=oneshot
EnvironmentFile=-/etc/hades/backup.conf
ExecStart=/usr/local/bin/hades-backup run
UMask=0077
Nice=10
IOSchedulingClass=idle
TimeoutStartSec=6h
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
PrivateNetwork=true
RestrictAddressFamilies=AF_UNIX
ReadWritePaths=/var/backups/hades
StandardOutput=journal
StandardError=journal
SyslogIdentifier=hades-backup
```

  - Add the same `Documentation=` line as `deploy/systemd/hades-viewer.service:25`.
  - `hades-backup-check.service`: the same, with `Description=HADES backup freshness check`, `ExecStart=/usr/local/bin/hades-backup check`, `TimeoutStartSec=5min`, no `ReadWritePaths`, no `RequiresMountsFor`, no `Nice` and no `IOSchedulingClass`.
  - `hades-backup-alert@.service`: `Description=Report a failed HADES backup unit (%i)`, `Type=oneshot`, the same `EnvironmentFile`, `ExecStart=/usr/local/bin/hades-backup alert %i`, `NoNewPrivileges=true`, `ProtectSystem=strict`, `ProtectHome=true`, `PrivateTmp=true`, `SyslogIdentifier=hades-backup-alert`.
  - The two timers hold what the tests name, plus a `Description`.
  - `backup.conf.example`: every setting of design section 8 with its default, one comment line above each. `HADES_BACKUP_NOTIFY` is a commented example. The top comment says the file holds no secret, and that `EnvironmentFile` wants bare `KEY=value` (`deploy/systemd/daemon.env.example:2-5`).
  - A comment beside each choice says why, citing s33.

- [ ] **Step 3: Run the tests**

Run: `python3 -m unittest discover -s scripts/tests -p test_backup_units.py -v`
Expected: all pass.

- [ ] **Step 4: Commit** `Add the backup units, timers and settings file (s33)`.

### Task 7: Documents, changelog and the restore drill

**Proof:** local gates. The drill itself is run later by the controller on the backend host, with the owner's go-ahead. Do not run it.

**Files:**
- Create: `docs/operations/backend-backup-restore.md`
- Modify: `deploy/systemd/README.md` (the table at lines 8-18, and a new section before "Not covered here")
- Modify: `docs/operations/thinkpad-backup-restore.md` (one line under the title)
- Modify: `docs/installation.md` (one pointer at the end of step 2)
- Modify: `CHANGELOG.md` (`[Unreleased]`, Added)

- [ ] **Step 1: `docs/operations/backend-backup-restore.md`.** Sections, in this order:
  1. **What is backed up, and what is not.** Design sections 2 and 4 in short, and the non-goals that an operator must know: `_system`, host files under `/etc/hades`, managed-database ledgers.
  2. **Install.** One chain in the style of the viewer setup (`deploy/systemd/README.md:449-487`): install the script to `/usr/local/bin`, mount the second disk at `/var/backups/hades` and make the folder `0700` (depends on g14-backup-location), copy `backup.conf.example` to `/etc/hades/backup.conf`, run `hades-backup init-account` with the root password from a root-only file, install the five units, `systemctl daemon-reload`, enable both timers, start `hades-backup.service` once, and read `hades-backup list`.
  3. **Each day.** `hades-backup check`, `hades-backup list`, `systemctl status hades-backup`, and how to set `HADES_BACKUP_NOTIFY` (depends on g14-backup-alarm).
  4. **Restore one database.** The six steps of design section 6, then the two ways to swap, with the grant commands for each. Say which accounts can open the copy at each point.
  5. **A new host.** Install ArangoDB and HADES, make accounts with `hades user`, copy the backup folder over, and restore each database under its own name, which does not exist yet on a new host.
  6. **The drill.** The commands of step 2 below.
  7. **Limits.** Each run is a full copy. A restore goes back to the last good night. The files are not encrypted. A restored check copy counts toward the Community Edition's 100 GiB dataset limit.

- [ ] **Step 2: Write the drill into section 6,** exactly as below. `$ROOT_PW` is a root-only file that holds the ArangoDB root password. The operator names it. The `hades` commands run in a shell set up as in `docs/installation.md` step 8.

```sh
D=s33_drill
rootcurl() {
  sudo sh -c 'printf "user = \"root:%s\"\n" "$(cat "$0")" | curl -sS -K - --unix-socket /run/arangodb3/arangodb.sock "$@"' "$ROOT_PW" "$@"
}

# 1. Make the check database, as the shared hades account.
hades --db _system db create-database $D
hades --db $D db schema init --seed empty
hades --db $D db create drill_notes
hades --db $D db create drill_links -t edge
hades --db $D db create embeddings
hades --db $D db insert drill_notes --data '[{"_key":"n1","text":"the first note"},{"_key":"n2","text":"the second note"}]'
hades --db $D db insert drill_links --data '[{"_key":"e1","_from":"drill_notes/n1","_to":"drill_notes/n2"}]'
hades --db $D db graph create drill_graph --edge-definitions '[{"collection":"drill_links","from":["drill_notes"],"to":["drill_notes"]}]'
V=$(mktemp)
python3 -c 'import json, random
random.seed(33)
print(json.dumps([{"_key": "v%d" % i, "embedding": [random.random() for _ in range(64)]} for i in range(64)]))' > "$V"
hades --db $D db insert embeddings -i "$V"
hades --db $D db create-index -c embeddings --dimension 64 --metric cosine

# 2. Back up every database with the real unit.
sudo systemctl start hades-backup.service
sudo hades-backup list --database $D

# 3. The plain export.
sudo ls /var/backups/hades/export/$D
sudo cat /var/backups/hades/export/$D/drill_notes.jsonl
sudo grep -c embedding /var/backups/hades/export/$D/embeddings.jsonl

# 4. The files are private.
sudo find /var/backups/hades -perm /077 | wc -l
sudo -u hades ls /var/backups/hades

# 5. Lose the database. The one destructive step, on the database made in step 1.
rootcurl -X DELETE http://localhost/_api/database/$D

# 6. Bring it back under a check name.
sudo hades-backup restore --database $D --as ${D}_restored --root-password-file "$ROOT_PW"

# 7. The copy is closed.
hades --db ${D}_restored db collections

# 8. Open it to the shared account for reading, and read it.
rootcurl -X PUT http://localhost/_api/user/hades/database/${D}_restored -d '{"grant":"ro"}'
hades --db ${D}_restored db get drill_notes n1
hades --db ${D}_restored db graph list
hades --db ${D}_restored db count embeddings
hades --db ${D}_restored db index-status -c embeddings

# 9. A second restore onto the same name.
sudo hades-backup restore --database $D --as ${D}_restored --root-password-file "$ROOT_PW"

# 10. The check and the alarm.
sudo hades-backup check
sudo hades-backup check --max-age-hours 0
sudo hades-backup alert hades-backup.service

# 11. Clean up.
rootcurl -X DELETE http://localhost/_api/database/${D}_restored
rm -f "$V"
```

  What output means pass, as a table in the runbook:

  | Step | Pass |
  |---|---|
  | 1 | every command prints `"success": true` |
  | 2 | `systemctl start` returns 0. `list` shows one backup with `"ok": true`. Under `collections` it has `drill_notes` 2, `drill_links` 1 and `embeddings` 64, and under `graphs` it has `drill_graph` |
  | 3 | `ls` shows at least `drill_notes.jsonl`, `drill_links.jsonl`, `embeddings.jsonl`, `graphs.json`, `manifest.json` and `README.txt`. `cat` shows both notes as text. `grep -c` prints `0` |
  | 4 | `0`, then `Permission denied` |
  | 5 | `{"error":false,"code":200,"result":true}` |
  | 6 | exit 0, `"success": true`, `"differences": []`, `hades` in `closed_to`. `drill_notes` is 2 of 2, `drill_links` 1 of 1, `embeddings` 64 of 64. A vector index named under `warnings` is recorded and is not a failure |
  | 7 | the command fails, and the error is ArangoDB's refusal (401 or 403) |
  | 8 | `the first note`, `drill_graph`, `64`. Record what `index-status` says |
  | 9 | exit 2, and the text says the name exists |
  | 10 | exit 0. Then exit 1 with every database under `stale`. Then one line that names `hades-backup.service` |
  | 11 | `{"error":false,"code":200,"result":true}` |

  Before writing the drill into the runbook, check each `hades` command in it against the help of a build from this branch, such as `cargo run -q -p hades-cli -- db insert --help`. Fix a flag that differs. Change nothing else.

  After the table, say: the controller writes the results, scrubbed, to `docs/evidence/backup-restore-drill-s33-2026-12.json` and commits it as `Record the s33 restore drill on the backend host (s33)`. The backups of `s33_drill` age out after 30 days.

- [ ] **Step 3: The other documents.**
  - `deploy/systemd/README.md`: add rows for the script, the five units and `backup.conf.example` to the table. Add a section "Backups and the plain export" with five lines: what runs when, that it uses ArangoDB's own socket and a read-only account, where the files go and who can read them, and a link to the runbook.
  - `docs/operations/thinkpad-backup-restore.md`: one line under the title that says the backend host's backups are in `backend-backup-restore.md`.
  - `docs/installation.md`: at the end of step 2, one sentence with a link to the runbook's install section.
  - `CHANGELOG.md`, under Added: one entry that names `deploy/systemd/hades-backup` and its subcommands, the read-only account, the plain export and its vector rule, the two timers and the alert, the restore under a new name that is closed until the operator grants access, and the `--backup` runner mode.

- [ ] **Step 4: Name the `CLAUDE.md` lines for the owner** in the PR body. Do not edit that file. No line becomes false. Three places now say less than the whole truth:
  - Line 202, the ArangoDB row of "External services": the backup job reaches ArangoDB at its own socket, beside the proxies.
  - Lines 244-246, critical rule 1, "HADES connects as the dedicated `hades` ArangoDB user": the backup job logs in as `hades_backup`, read-only, and a restore as root.
  - Lines 35-44, the test paragraph: the runner has a `--backup` mode with logins on.

- [ ] **Step 5: Gates**

Run: `python3 -m unittest discover -s scripts/tests -p 'test_*.py' -v && cargo fmt --all -- --check && ! grep -rl Conveyance_KG deploy/systemd/hades-backup* deploy/systemd/backup.conf.example scripts/tests/*backup* docs/operations/backend-backup-restore.md`
Expected: the whole line exits 0. The tests pass, `cargo fmt` finds nothing, and no new file names the set-aside database.

- [ ] **Step 6: Commit** `Document backups, the plain export and the restore drill (s33)`.

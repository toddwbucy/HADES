"""hades-backup against a real ArangoDB with logins on (s33).

scripts/test_isolated_database.py --backup starts a private server and runs this
file. It is not named test_*.py, so the ordinary discovery of this folder, which
has no server, does not load it.

The fakes behind test_hades_backup.py cannot show that a read-only account can
dump, that a grant refuses anything, or what the real tools write and accept.
Each check below settles a piece of that. Its number is in its log line and in
its failure text. CI uploads that log, so no password may get into it: every
failure text goes through masked(), and a check on a secret has a fixed text.

Everything on the server is made here, under names that start with bk<pid>_.
"""
import contextlib
import http.client
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys
import time
import traceback
import unittest
from unittest import mock

from backup_fakes import SCRIPT, load_tool

NEEDED = ("ARANGO_AUTH_SOCKET", "ARANGO_AUTH_ROOT_PASSWORD", "HADES_BACKUP_CONTRACT_ROOT")
MARK = {"made_by": "hades-backup"}
# For one start of the script. Longer than all its dumps at their own limit.
COMMAND_SECONDS = 600


def what_is_missing():
    """Why the contract cannot run here, or None."""
    absent = [name for name in NEEDED if not os.environ.get(name)]
    if absent:
        return "not set: " + ", ".join(absent)
    absent = [tool for tool in ("arangodump", "arangorestore") if shutil.which(tool) is None]
    return "not on PATH: " + ", ".join(absent) if absent else None


class BackupContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = what_is_missing()
        if missing:
            if os.environ.get("ARANGO_AUTH_TESTS") == "1":
                raise RuntimeError(f"ARANGO_AUTH_TESTS=1 needs a test server and its tools; {missing}")
            raise unittest.SkipTest(f"needs scripts/test_isolated_database.py --backup; {missing}")
        cls.socket = Path(os.environ["ARANGO_AUTH_SOCKET"])
        cls.folder = Path(os.environ["HADES_BACKUP_CONTRACT_ROOT"])
        # `run` dumps every database it finds. The runner puts the socket of its
        # private server beside this folder; any other socket may be a live one.
        if cls.socket.parent != cls.folder.parent:
            raise RuntimeError("the socket is not the private server's of this run, so nothing was started")

        prefix = f"bk{os.getpid()}_"
        cls.a, cls.b, cls.c, cls.copy_a, cls.copy_b, cls.owned, cls.copy_owned, cls.never = (
            prefix + name for name in ("a", "b", "c", "r", "rb", "owned", "ro", "never"))
        cls.backup_user, cls.shared_user, cls.person = (prefix + name for name in ("backup", "shared", "person"))
        cls.shared_password, cls.person_password = (
            f"fake-{role}-{secrets.token_urlsafe(16)}" for role in ("shared", "person"))
        root_password = os.environ["ARANGO_AUTH_ROOT_PASSWORD"]
        # Every password that was ever valid here, for masked() and check 8.
        cls.secrets = {root_password, cls.shared_password, cls.person_password}
        cls.outputs = []

        cls.backups = cls.folder / "backups"
        cls.private = cls.folder / "private"
        for path in (cls.backups, cls.private):
            path.mkdir(mode=0o700)
        cls.password_file = cls.private / "backup-password"

        cls.Arango = load_tool().Arango
        cls.root = cls.Arango(cls.socket, "root", root_password)

    @classmethod
    def tearDownClass(cls):
        # These and the ones in checks 13 and 14 are the only DELETE calls of s33 (#118),
        # all on names made above. A name that was never made answers 404.
        # Trouble is told and not raised, as with_temp_accounts does it: the
        # server is thrown away after this, and the checks have already said
        # what matters.
        paths = [f"/_api/database/{name}" for name in (cls.a, cls.b, cls.c, cls.copy_a, cls.copy_b,
                                                       cls.owned, cls.copy_owned, cls.never)]
        paths += [f"/_api/user/{name}" for name in (cls.backup_user, cls.shared_user, cls.person)]
        for path in paths:
            try:
                status, _ = cls.root.request("DELETE", path)
            except (OSError, http.client.HTTPException) as error:
                status = type(error).__name__
            if status not in (200, 202, 404):
                print(f"warning: DELETE {path} answered {status}", flush=True)

    # --- helpers

    @classmethod
    def masked(cls, text):
        for secret in sorted(cls.secrets, key=len, reverse=True):
            text = text.replace(secret, "***")
        return text

    @contextlib.contextmanager
    def check(self, number, what, needed=False):
        """One numbered check. The others go on after a failure, unless they need this one.

        A round in CI takes long, so one run should show as much as it can.
        """
        try:
            yield
        except Exception as error:
            # The line in this file, because the original traceback is not
            # shown: its texts have not been through masked().
            line = max((frame.lineno for frame in traceback.extract_tb(error.__traceback__)
                        if frame.filename == __file__ and frame.name.startswith("test_")), default=0)
            text = self.masked(f"check {number}: {what}: line {line}: {type(error).__name__}: {error}")
            print(text, flush=True)
            self.failures.append(text)
            if needed:
                self.stop()
        else:
            print(f"check {number} ok: {what}", flush=True)

    def stop(self):
        raise AssertionError("\n".join(self.failures)) from None

    def ask(self, client, method, path, body=None, expected=(200,)):
        """One HTTP call. Its real status goes into the log: the fakes only guess it."""
        begun = time.monotonic()
        status, answer = client.request(method, path, body)
        print(f"    {client.user}: {method} {path} -> {status} in {time.monotonic() - begun:.1f}s", flush=True)
        self.assertIn(status, expected, f"{method} {path} as {client.user}: {answer.get('errorMessage')}")
        return answer

    def count(self, database, collection):
        return self.ask(self.root, "GET", f"/_db/{database}/_api/collection/{collection}/count")["count"]

    def environment(self, as_root, settings):
        """Built from nothing, so no setting and no file of this host is read."""
        env = {"PATH": os.environ["PATH"],
               "HADES_BACKUP_CONF": str(self.folder / "backup.conf"),
               "HADES_BACKUP_DIR": str(self.backups),
               "HADES_BACKUP_SOCKET": str(self.socket),
               "HADES_BACKUP_USER": self.backup_user,
               "HADES_BACKUP_PASSWORD_FILE": str(self.password_file),
               "HADES_BACKUP_REQUIRE_MOUNT": "0",
               "HADES_BACKUP_MIN_FREE_GIB": "0",
               # Shorter than COMMAND_SECONDS, so the script itself stops a tool that hangs.
               "HADES_BACKUP_DUMP_TIMEOUT_MIN": "2", **settings}
        if as_root:
            env["ARANGO_ROOT_PASSWORD"] = os.environ["ARANGO_AUTH_ROOT_PASSWORD"]
        return env

    def backup(self, *args, expected=0, as_root=False, **settings):
        """Run the script as a person or a timer would, and return its data."""
        env = self.environment(as_root, settings)
        done = subprocess.run([sys.executable, str(SCRIPT), *args], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=COMMAND_SECONDS, check=False)
        with contextlib.suppress(FileNotFoundError):
            # Not an empty one: that would be found in every text.
            self.secrets |= {self.password_file.read_text().strip()} - {""}
        said = done.stdout + done.stderr
        self.outputs.append((args[0], said))
        print(f"    hades-backup {' '.join(args)} -> exit {done.returncode}", flush=True)
        self.assertEqual(done.returncode, expected, f"hades-backup {args[0]} said: {self.masked(said)}")
        return json.loads(done.stdout)["data"]

    def cut_off_restore(self, database):
        """Restore a database under its own name, stopped after the load and before the comparison.

        In this process, because no signal could be timed to land there.
        """
        tool = load_tool()
        out, err = io.StringIO(), io.StringIO()
        mask = os.umask(0o077)
        try:
            with mock.patch.object(tool, "compare_copy", side_effect=KeyboardInterrupt), \
                    mock.patch.dict(os.environ, self.environment(True, {}), clear=True), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = tool.main(["restore", "--database", database, "--as", database])
        finally:
            os.umask(mask)
        said = out.getvalue() + err.getvalue()
        self.outputs.append(("restore", said))
        print(f"    a cut off restore of {database} -> exit {code}", flush=True)
        self.assertEqual(code, 1, f"the cut off restore said: {self.masked(said)}")
        return json.loads(out.getvalue())["data"]

    def newest(self, database):
        """The folder and manifest of the newest finished backup."""
        folder = max((self.backups / "runs").glob(f"*/{database}"))
        return folder, json.loads((folder / "manifest.json").read_text())

    def vector_index(self, database, wait=120):
        """The vector index of `embeddings`, once the server says it is trained."""
        deadline, seen = time.monotonic() + wait, []
        while True:
            _, answer = self.root.request("GET", f"/_db/{database}/_api/index?collection=embeddings&withHidden=true")
            found = [index for index in answer.get("indexes", []) if index["type"] == "vector"]
            state = [index.get("trainingState") for index in found]
            if state not in seen:
                seen.append(state)
            if state == ["ready"] or time.monotonic() >= deadline:
                print(f"    the vector index of {database} went through {seen}", flush=True)
                self.assertEqual(state, ["ready"], f"the server says {found}")
                return found[0]
            time.sleep(0.25)

    def nearest(self, client, database, vector):
        """The key of the nearest row, found through the vector index."""
        query = ("FOR e IN embeddings SORT APPROX_NEAR_COSINE(e.embedding, @q, {nProbe: 8}) DESC "
                 "LIMIT 1 RETURN e._key")
        return self.ask(client, "POST", f"/_db/{database}/_api/cursor",
                        {"query": query, "bindVars": {"q": vector}}, (201,))["result"]

    def mark(self):
        return self.ask(self.root, "GET", f"/_api/user/{self.backup_user}").get("extra")

    def no_password_shows(self):
        for command, said in self.outputs:
            self.assertFalse(any(secret in said for secret in self.secrets),
                             f"a password is in the output of {command}")
        files = [path for path in self.backups.rglob("*.json") if path.is_file()]
        self.assertIn(self.backups / "status.json", files)
        for path in files:
            text = path.read_text(errors="replace")
            self.assertFalse(any(secret in text for secret in self.secrets),
                             f"a password is in {path.relative_to(self.backups)}")

    # --- the contract, in one method because the server's state carries over

    def test_backup_export_and_restore(self):
        self.failures = []
        root = self.root

        with self.check(1, "root makes two databases and opens them", needed=True):
            for name in (self.a, self.b):
                self.ask(root, "POST", "/_api/database", {"name": name}, (201,))
            # What a restore meets when somebody makes its target just before it.
            self.ask(root, "POST", "/_api/database", {"name": self.a}, (409,))
            for database, name, kind in ((self.a, "notes", 2), (self.a, "links", 3),
                                         (self.b, "pages", 2), (self.b, "empty", 2)):
                self.ask(root, "POST", f"/_db/{database}/_api/collection", {"name": name, "type": kind})
            self.ask(root, "POST", f"/_db/{self.a}/_api/index?collection=notes",
                     {"type": "persistent", "name": "by_text", "fields": ["text"]}, (201,))
            notes = [{"_key": f"n{i}", "text": f"note {i}", "embedding": [(i + j) / 7 for j in range(64)]}
                     for i in range(200)]
            one_note = notes[7]
            links = [{"_key": f"e{i}", "_from": f"notes/n{i}", "_to": f"notes/n{i + 1}"} for i in range(50)]
            pages = [{"_key": f"p{i}", "title": f"page {i}"} for i in range(3)]
            for database, name, documents in ((self.a, "notes", notes), (self.a, "links", links),
                                              (self.b, "pages", pages)):
                self.ask(root, "POST", f"/_db/{database}/_api/document/{name}", documents, (201, 202))
                # A list of documents answers 202 even when some were refused.
                self.assertEqual(self.count(database, name), len(documents))
            self.ask(root, "POST", f"/_db/{self.a}/_api/gharial",
                     {"name": "notes_graph",
                      "edgeDefinitions": [{"collection": "links", "from": ["notes"], "to": ["notes"]}]}, (201, 202))

        shared = self.Arango(self.socket, self.shared_user, self.shared_password)
        with self.check(2, "an account with rw on _system stands for the shared one", needed=True):
            self.ask(root, "POST", "/_api/user",
                     {"user": self.shared_user, "passwd": self.shared_password, "active": True}, (201,))
            self.ask(root, "PUT", f"/_api/user/{self.shared_user}/database/_system", {"grant": "rw"})

        with self.check("2a", "it can read a database that has no grant for it, before any restore"):
            self.ask(shared, "GET", f"/_db/{self.a}/_api/collection")

        with self.check(3, "init-account makes the backup account and a private file", needed=True):
            made = self.backup("init-account", as_root=True)
            self.assertEqual((made["user"], made["created"]), (self.backup_user, True))
            self.assertEqual(made["grants"], {"_system": "ro", "*": "ro"})
            self.assertEqual(oct(stat.S_IMODE(self.password_file.stat().st_mode)), oct(0o600))

        with self.check("3a", "init-account twice more keeps the mark and sets another password each time"):
            self.assertEqual(self.mark(), MARK)
            seen = {self.password_file.read_text()}
            for number in (2, 3):
                self.assertIs(self.backup("init-account", as_root=True)["created"], False)
                self.assertEqual(self.mark(), MARK)
                self.assertEqual(oct(stat.S_IMODE(self.password_file.stat().st_mode)), oct(0o600))
                seen.add(self.password_file.read_text())
                self.assertTrue(len(seen) == number, "init-account wrote a password it had written before")

        with self.check("3b", "init-account leaves an account alone that it did not make"):
            self.ask(root, "POST", "/_api/user",
                     {"user": self.person, "passwd": self.person_password, "active": True}, (201,))
            # So that a login of this account shows as a 200.
            self.ask(root, "PUT", f"/_api/user/{self.person}/database/{self.a}", {"grant": "ro"})
            other_file = self.private / "person-password"
            refused = self.backup("init-account", as_root=True, expected=2, HADES_BACKUP_USER=self.person,
                                  HADES_BACKUP_PASSWORD_FILE=str(other_file))["refused"]
            self.assertIn("was not made by init-account", refused)
            self.assertFalse(other_file.exists(), "a password file was written for a refused account")
            person = self.Arango(self.socket, self.person, self.person_password)
            self.ask(person, "GET", f"/_db/{self.a}/_api/collection")
            wrong = self.Arango(self.socket, self.person, "fake-wrong-password")
            self.ask(wrong, "GET", f"/_db/{self.a}/_api/collection", expected=(401,))

        with self.check(4, "the read-only account backs up both databases, with the last password", needed=True):
            status = self.backup("run")
            print(f"    server {status['server_version']}, arangodump {status['tool_version']}", flush=True)
            self.assertEqual(json.loads((self.backups / "status.json").read_text()), status)
            self.assertIs(status["ok"], True)
            self.assertNotIn("_system", status["databases"])
            for name in (self.a, self.b):
                self.assertIn(name, status["databases"])
            _, manifest = self.newest(self.a)
            found = manifest["collections"]
            self.assertEqual((found["notes"]["documents"], found["links"]["documents"]), (200, 50))
            self.assertEqual((found["notes"]["type"], found["links"]["type"]), (2, 3))
            self.assertEqual([(i["type"], i["fields"]) for i in found["notes"]["indexes"]], [("persistent", ["text"])])
            self.assertEqual(manifest["graphs"], ["notes_graph"])

        with self.check("4a", "an empty collection is a good backup and an empty file in the export"):
            folder, manifest = self.newest(self.b)
            print("    arangodump wrote for it: "
                  + ", ".join(sorted(path.name for path in (folder / "dump").glob("empty_*"))), flush=True)
            self.assertEqual({name: c["documents"] for name, c in manifest["collections"].items()
                              if not name.startswith("_")}, {"pages": 3, "empty": 0})
            self.assertEqual((self.backups / "export" / self.b / "empty.jsonl").read_bytes(), b"")

        with self.check(5, "ArangoDB refuses a write from the backup account"):
            reader = self.Arango(self.socket, self.backup_user, self.password_file.read_text().strip())
            # It is logged in and can read, so the two answers below are the grants'.
            self.ask(reader, "GET", f"/_db/{self.a}/_api/document/notes/n0")
            self.ask(reader, "POST", f"/_db/{self.a}/_api/document/notes", {"text": "no"}, (403,))
            self.ask(reader, "POST", "/_api/database", {"name": self.never}, (403,))
            self.assertEqual(self.count(self.a, "notes"), 200)

        with self.check(6, "a database made after the grants is backed up too"):
            self.ask(root, "POST", "/_api/database", {"name": self.c}, (201,))
            self.ask(root, "POST", f"/_db/{self.c}/_api/collection", {"name": "late", "type": 2})
            self.ask(root, "POST", f"/_db/{self.c}/_api/document/late", {"_key": "l1"}, (201, 202))
            self.backup("run")
            databases = json.loads((self.backups / "status.json").read_text())["databases"]
            self.assertIn(self.c, databases)
            self.assertIs(databases[self.c]["ok"], True)
            self.assertEqual(self.newest(self.c)[1]["collections"]["late"]["documents"], 1)

        with self.check(7, "the plain export holds every document and no vector"):
            export = self.backups / "export" / self.a
            text = (export / "notes.jsonl").read_text()
            notes = [json.loads(line) for line in text.splitlines()]
            self.assertEqual(len(notes), 200)
            self.assertNotIn("embedding", {name for note in notes for name in note})
            self.assertIn({"_key": "n7", "_id": "notes/n7", "text": "note 7"},
                          [{name: note.get(name) for name in ("_key", "_id", "text")} for note in notes])
            links = [json.loads(line) for line in (export / "links.jsonl").read_text().splitlines()]
            self.assertEqual(len(links), 50)
            self.assertIn(("notes/n7", "notes/n8"), [(link["_from"], link["_to"]) for link in links])
            manifest = json.loads((export / "manifest.json").read_text())
            self.assertEqual(manifest["collections"]["notes"]["left_out"], {"embedding": 200})

        with self.check(8, "no password is in any output or JSON file so far"):
            self.no_password_shows()

        with self.check(9, "a restore under a new name brings everything back"):
            result = self.backup("restore", "--database", self.a, "--as", self.copy_a, as_root=True)
            self.assertEqual((result["differences"], result["warnings"]), ([], []))
            self.assertEqual(result["collections"], {"links": {"expected": 50, "found": 50},
                                                     "notes": {"expected": 200, "found": 200}})
            self.assertEqual(sorted(result["closed_to"]), sorted([self.shared_user, self.person]))
            # Asked here too, so that this does not rest on the script's own comparison.
            self.assertEqual(self.count(self.copy_a, "notes"), 200)
            # A count says nothing about content. The vector too: only the export leaves it out.
            back = self.ask(root, "GET", f"/_db/{self.copy_a}/_api/document/notes/{one_note['_key']}")
            self.assertEqual({name: back.get(name) for name in one_note}, one_note)
            indexes = self.ask(root, "GET", f"/_db/{self.copy_a}/_api/index?collection=notes")["indexes"]
            self.assertIn(("persistent", ["text"]), [(index["type"], index["fields"]) for index in indexes])
            graphs = self.ask(root, "GET", f"/_db/{self.copy_a}/_api/gharial")["graphs"]
            self.assertEqual([graph["name"] for graph in graphs], ["notes_graph"])

        with self.check("9a", "a restore with an empty collection compares clean"):
            result = self.backup("restore", "--database", self.b, "--as", self.copy_b, as_root=True)
            self.assertEqual((result["differences"], result["warnings"]), ([], []))
            self.assertEqual(result["collections"], {"empty": {"expected": 0, "found": 0},
                                                     "pages": {"expected": 3, "found": 3}})

        with self.check(10, "the copy is closed to the account with rw on _system"):
            self.ask(shared, "GET", f"/_db/{self.copy_a}/_api/collection", expected=(401, 403))
            # The same login still opens the original, so it is the grant that refuses.
            self.ask(shared, "GET", f"/_db/{self.a}/_api/collection")

        with self.check(11, "a restore onto a name that exists is refused and changes nothing"):
            # A second load of the same dump would leave 200 documents as well. It
            # would not leave this one, which the dump does not hold.
            self.ask(root, "POST", f"/_db/{self.copy_a}/_api/document/notes", {"_key": "marker"}, (201, 202))
            refused = self.backup("restore", "--database", self.a, "--as", self.copy_a,
                                  as_root=True, expected=2)["refused"]
            self.assertIn("exists", refused)
            self.assertEqual(self.count(self.copy_a, "notes"), 201)
            self.ask(root, "GET", f"/_db/{self.copy_a}/_api/document/notes/marker")

        with self.check(12, "check passes now, and fails when nothing counts as fresh"):
            # The two copies were made after the last run, so they are not stale.
            self.assertEqual(self.backup("check")["stale"], [])
            stale = self.backup("check", "--max-age-hours", "0", expected=1)["stale"]
            self.assertEqual(stale, sorted([self.a, self.b, self.c, self.copy_a, self.copy_b]))

        with self.check(13, "a run leaves the good backup alone after a restore that was cut off"):
            before, manifest = self.newest(self.c)
            self.assertEqual(manifest["collections"]["late"]["documents"], 1)
            self.ask(root, "DELETE", f"/_api/database/{self.c}")
            self.assertIn("stopped before it finished", self.cut_off_restore(self.c)["error"])
            # The load did run, so only the mark tells this copy from the database.
            self.assertEqual(self.count(self.c, "late"), 1)
            status = self.backup("run", expected=1)
            self.assertIs(status["databases"][self.c]["ok"], False)
            self.assertIn("did not finish", status["databases"][self.c]["error"])
            self.assertIs(status["databases"][self.a]["ok"], True)
            # Of one date with that run, so it would have been replaced.
            self.assertEqual(self.newest(self.c), (before, manifest))
            self.assertEqual(self.backup("verify", "--database", self.c)["run"], before.parent.name)

        with self.check(14, "a database that is gone keeps its last backup and fails neither run nor check"):
            before, manifest = self.newest(self.c)
            self.ask(root, "DELETE", f"/_api/database/{self.c}")
            # No day of grace, so that only the rule for the last one keeps it.
            status = self.backup("run", HADES_BACKUP_KEEP_GONE_DAYS="0")
            self.assertEqual((status["ok"], status["gone"]), (True, {self.c: manifest["finished"]}))
            self.assertEqual(self.backup("check")["gone"], {self.c: manifest["finished"]})
            self.assertEqual(self.newest(self.c), (before, manifest))
            self.assertTrue((self.backups / "export" / self.c / "manifest.json").is_file())

        # What `hades user add` (s35) leaves on the server, in its order: the shared
        # account shut out before the database is there, the mark, and the grants.
        person = self.Arango(self.socket, self.person, self.person_password)
        user_mark = {"_key": "mark", "format": "hades-user-database-v1", "setup_id": "fake-setup-id",
                     "owner": self.person, "made_at": "2026-12-25T00:00:00Z"}
        rows = []
        for i in range(256):        # eight centers, each row with a small offset of its own
            vector = [0.0] * 16
            vector[i % 8], vector[8 + i // 8 % 8] = 1.0, 0.01 * (i // 8 + 1)
            rows.append({"_key": f"v{i}", "embedding": vector})
        index = {"type": "vector", "name": "hades_vec_256_0123abcd", "fields": ["embedding"], "inBackground": True,
                 "params": {"metric": "cosine", "dimension": 16, "nLists": 8, "defaultNProbe": 8}}

        with self.check(15, "a user's database that the shared account cannot read is backed up", needed=True):
            self.ask(root, "PUT", f"/_api/user/{self.shared_user}/database/{self.owned}", {"grant": "none"})
            self.ask(root, "POST", "/_api/database", {"name": self.owned}, (201,))
            for name in ("hades_user_mark", "embeddings"):
                self.ask(root, "POST", f"/_db/{self.owned}/_api/collection", {"name": name, "type": 2})
            self.ask(root, "POST", f"/_db/{self.owned}/_api/document/hades_user_mark", user_mark, (201, 202))
            self.ask(root, "POST", f"/_db/{self.owned}/_api/document/embeddings", rows, (201, 202))
            self.assertEqual(self.count(self.owned, "embeddings"), 256)
            self.ask(root, "POST", f"/_db/{self.owned}/_api/index?collection=embeddings", index, (200, 201, 202))
            self.vector_index(self.owned)
            self.ask(root, "PUT", f"/_api/user/{self.person}/database/{self.owned}", {"grant": "rw"})
            self.ask(root, "PUT", f"/_api/user/{self.person}/database/_system", {"grant": "none"})
            self.ask(shared, "GET", f"/_db/{self.owned}/_api/collection", expected=(401, 403))
            self.assertEqual(self.nearest(person, self.owned, rows[9]["embedding"]), ["v9"])
            status = self.backup("run")
            self.assertIs(status["databases"][self.owned]["ok"], True)
            found = self.newest(self.owned)[1]["collections"]
            self.assertEqual((found["hades_user_mark"]["documents"], found["embeddings"]["documents"]), (1, 256))
            self.assertEqual([i["type"] for i in found["embeddings"]["indexes"]], ["vector"])

        with self.check("15a", "its restore brings the mark of hades user back and closes every account out", needed=True):
            result = self.backup("restore", "--database", self.owned, "--as", self.copy_owned, as_root=True)
            print(f"    warnings: {result['warnings']}", flush=True)
            self.assertEqual((result["differences"], result["warnings"]), ([], []))
            self.assertEqual(sorted(result["closed_to"]), sorted([self.shared_user, self.person]))
            back = self.ask(root, "GET", f"/_db/{self.copy_owned}/_api/document/hades_user_mark/mark")
            self.assertEqual({name: back.get(name) for name in user_mark}, user_mark)
            # The owner too: no grant comes out of a backup.
            for client in (shared, person):
                self.ask(client, "GET", f"/_db/{self.copy_owned}/_api/collection", expected=(401, 403))

        with self.check("15b", "one grant gives the copy to its owner, and the shared account stays out"):
            self.ask(root, "PUT", f"/_api/user/{self.person}/database/{self.copy_owned}", {"grant": "rw"})
            self.ask(person, "GET", f"/_db/{self.copy_owned}/_api/document/hades_user_mark/mark")
            self.ask(shared, "GET", f"/_db/{self.copy_owned}/_api/collection", expected=(401, 403))

        with self.check(16, "the vector index comes back with the restore and answers a search"):
            restored = self.vector_index(self.copy_owned)
            # The name holds the row count that the rule of s32 goes by.
            self.assertEqual((restored["name"], restored["fields"]), (index["name"], index["fields"]))
            self.assertEqual({name: restored["params"].get(name) for name in index["params"]}, index["params"])
            self.assertEqual(self.nearest(root, self.copy_owned, rows[9]["embedding"]), ["v9"])

        with self.check("16a", "no password is in any output or JSON file of the whole contract"):
            self.no_password_shows()

        if self.failures:
            self.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)

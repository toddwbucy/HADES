"""Fakes for the hades-backup tests: an ArangoDB, its two tools and systemctl (s33).

Nothing here can reach a real server or a real unit. The fake ArangoDB is a
thread on a Unix socket inside a temp folder. The fake tools sit first on PATH,
and the fixture refuses to start the script when one of them is missing,
because the script would then find a real tool further down PATH.
"""
from __future__ import annotations

import base64
import contextlib
import http.server
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable
from unittest import mock
from urllib.parse import parse_qs, quote, unquote, urlsplit

SCRIPT = Path(__file__).resolve().parents[2] / "deploy/systemd/hades-backup"
TOOLS = ("arangodump", "arangorestore", "systemctl")
OUTCOMES = {
    "ok", "fail", "leak",                       # both tools
    "truncate", "nodata", "hang", "envelope",   # arangodump
    "short", "novector",                        # arangorestore
    "shortnotes", "extra", "nocollection", "nographs",   # arangorestore: other things a load can get wrong
    "morecollection", "otherkind", "moregraph",  # arangorestore: more than the dump holds, or another type
    "noindex", "otherfields","othertype",      # arangorestore: the first persistent index of each collection
}

ALPHA = {
    "collections": {
        "notes": {
            "type": 2,
            "docs": [
                {"_key": "n1", "text": "first"},
                {"_key": "n2", "text": "second", "embedding": [0.5] * 64},
            ],
            "indexes": [
                {"id": "101", "type": "persistent", "name": "by_text", "fields": ["text"],
                 "unique": False, "sparse": False},
            ],
        },
        "links": {
            "type": 3,
            "docs": [{"_key": "e1", "_from": "notes/n1", "_to": "notes/n2"}],
            "indexes": [],
        },
    },
    "graphs": [
        {"_key": "notes_graph",
         "edgeDefinitions": [{"collection": "links", "from": ["notes"], "to": ["notes"]}],
         "orphanCollections": []},
    ],
}
BETA = {
    "collections": {
        "pages": {
            "type": 2,
            "docs": [{"_key": f"p{n}", "title": f"page {n}"} for n in (1, 2, 3)],
            "indexes": [],
        },
    },
    "graphs": [],
}

# One source for all three tools; the name it is started under picks the part.
# It finds its state from its own path, because the script hands a tool no
# environment beyond PATH, LANG and the password.
FAKE_TOOL = r'''
import gzip, hashlib, json, os, pathlib, subprocess, sys, time

me = pathlib.Path(sys.argv[0])
root = me.resolve().parent.parent
argv = sys.argv[1:]
# os.environ is not what the caller passed: Python adds LC_CTYPE under LANG=C.
raw = pathlib.Path("/proc/self/environ").read_bytes().split(b"\0")
env = dict(item.decode(errors="replace").split("=", 1) for item in raw if b"=" in item)
with open(root / "calls.jsonl", "a") as log:
    log.write(json.dumps({"tool": me.name, "argv": argv, "env": env, "time": time.time()}) + "\n")

if me.name == "systemctl":
    sys.exit("fake systemctl: no test may call systemctl")
if "--version" in argv:
    print((root / "tool_version").read_text())
    sys.exit(0)


def option(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def load(name):
    return json.loads((root / name).read_text())


database = option("--server.database")
outcome = load("plan.json").get(database, "ok")
system = option("--include-system-collections") == "true"
databases = load("databases.json")

if outcome == "leak":
    sys.exit("could not log in with password " + os.environ["HADES_BACKUP_TOOL_PASSWORD"])
if outcome == "hang":
    # The grandchild shows whether the whole process group is stopped.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(root / "pids", "a") as pids:
        pids.write(f"{os.getpid()}\n{child.pid}\n")
    time.sleep(600)


def dump():
    if database not in databases:
        sys.exit("ERROR database not found")
    out = pathlib.Path(option("--output-directory"))
    if out.exists() and any(out.iterdir()):
        sys.exit("ERROR output directory is not empty")
    out.mkdir(exist_ok=True)
    content = databases[database]
    collections = dict(content["collections"])
    if system:
        collections["_graphs"] = {"type": 2, "docs": content["graphs"], "indexes": []}
        collections["_analyzers"] = {"type": 2, "docs": [], "indexes": []}
    (out / "dump.json").write_text(json.dumps({"database": database, "lastTickAtDumpStart": "1"}))
    written = {}
    for number, (name, collection) in enumerate(collections.items()):
        stem = name + "_" + hashlib.md5(name.encode()).hexdigest()
        indexes = [{"id": "0", "type": "primary", "name": "primary", "fields": ["_key"]}]
        if collection["type"] == 3:
            indexes.append({"id": "1", "type": "edge", "name": "edge", "fields": ["_from", "_to"]})
        (out / (stem + ".structure.json")).write_text(json.dumps({
            "parameters": {"name": name, "type": collection["type"], "isSystem": name[0] == "_"},
            "indexes": indexes + collection["indexes"],
        }))
        if outcome == "fail":
            sys.exit("ERROR the dump was cut short")
        lines = []
        for doc in collection["docs"]:
            doc = {**doc, "_id": name + "/" + doc["_key"], "_rev": "_fake" + str(number)}
            if outcome == "envelope":
                doc = {"type": 2300, "data": doc}
            lines.append(json.dumps(doc) + "\n")
        written[name] = out / (stem + ".data.json.gz")
        written[name].write_bytes(gzip.compress("".join(lines).encode()))
    if outcome in ("truncate", "nodata"):
        own = [name for name in written if name[0] != "_"] or list(written)
        path = written[own[0]]
        if outcome == "nodata":
            path.unlink()
        else:
            path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


def restore():
    # As the real tool: it never makes its target, so the script has to.
    if database not in databases:
        sys.exit("ERROR database not found")
    if outcome == "fail":
        sys.exit("ERROR the restore was cut short")
    source = pathlib.Path(option("--input-directory"))
    loaded = {"collections": {}, "graphs": []}
    for path in sorted(source.glob("*.structure.json")):
        structure = json.loads(path.read_text())
        name = structure["parameters"]["name"]
        if name[0] == "_" and not system:
            continue
        stem = path.name[: -len(".structure.json")]
        docs = []
        for data in sorted(source.glob("*.data.json*")):
            if data.name.startswith(stem + "."):
                body = data.read_bytes()
                body = gzip.decompress(body) if data.suffix == ".gz" else body
                docs += [json.loads(line) for line in body.splitlines()]
        docs = [doc if "_key" in doc else doc["data"] for doc in docs]
        if name == "_graphs":
            loaded["graphs"] = docs
        elif name[0] != "_":
            skipped = {"primary", "edge"} | ({"vector"} if outcome == "novector" else set())
            loaded["collections"][name] = {
                "type": structure["parameters"]["type"],
                "docs": docs,
                "indexes": [i for i in structure["indexes"] if i["type"] not in skipped],
            }
    if outcome == "short":
        next(c for c in loaded["collections"].values() if c["docs"])["docs"].pop()
    if outcome == "shortnotes":
        loaded["collections"]["notes"]["docs"].pop()
    if outcome == "extra":
        loaded["collections"]["notes"]["docs"].append({"_key": "stranger"})
    if outcome == "nocollection":
        del loaded["collections"]["notes"]
    if outcome == "nographs":
        loaded["graphs"] = []
    if outcome == "morecollection":
        loaded["collections"]["strangers"] = {"type": 2, "docs": [], "indexes": []}
    if outcome == "otherkind":
        loaded["collections"]["links"]["type"] = 2
    if outcome == "moregraph":
        loaded["graphs"].append({"_key": "stranger_graph", "edgeDefinitions": [], "orphanCollections": []})
    for collection in loaded["collections"].values():
        for index in [i for i in collection["indexes"] if i["type"] == "persistent"][:1]:
            if outcome == "noindex":
                collection["indexes"].remove(index)
            if outcome == "otherfields":
                index["fields"] = ["another"]
            if outcome == "othertype":
                index["type"] = "ttl"
    databases[database] = loaded
    fresh = root / "databases.json.tool"
    fresh.write_text(json.dumps(databases))
    os.replace(fresh, root / "databases.json")


dump() if me.name == "arangodump" else restore()
'''


def run_and_stop(argv: list[str], env: dict, seconds: float, grace: float = 60) -> subprocess.CompletedProcess:
    """subprocess.run(), but past its time the command is asked to stop before it is killed.

    The script starts its tools in sessions of their own and stops them when it
    gets SIGTERM. After a SIGKILL they would go on, on a server that is in use.
    """
    with subprocess.Popen(argv, env=env, text=True, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            stdout, stderr = process.communicate(timeout=seconds)
        except BaseException:
            process.terminate()
            try:
                process.communicate(timeout=grace)
            finally:
                process.kill()      # does nothing to one that has ended
            raise
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def load_tool():
    """The script as a module. It has no .py ending, so the loader is named."""
    loader = importlib.machinery.SourceFileLoader("hades_backup", str(SCRIPT))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("hades_backup", loader))
    # Before exec: the dataclasses look their string annotations up in sys.modules.
    sys.modules["hades_backup"] = module
    # No __pycache__ folder next to a script that is installed by copying.
    with mock.patch.object(sys, "dont_write_bytecode", True):
        loader.exec_module(module)
    return module


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    fixture: "Fixture"


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, code: int, body: dict) -> None:
        raw = json.dumps({"error": code >= 400, "code": code, **body}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def handle_any(self) -> None:
        fx = self.server.fixture
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.loads(raw) if raw else None
        scheme, _, token = self.headers.get("Authorization", "").partition(" ")
        user, _, password = base64.b64decode(token).decode().partition(":")
        with fx.lock:
            fx.request_log.append({"method": self.command, "path": self.path, "user": user,
                                   "body": body, "time": time.time()})
            known = fx.users.get(user)
            if scheme != "Basic" or known is None or known != password:
                return self.answer(401, {"errorMessage": "not authorized to execute this request"})
            arrived = fx.on_request.get((self.command, self.path))
            if arrived is not None:
                arrived()
            forced = fx.forced.get((self.command, self.path))
            if forced is not None:
                return self.answer(*forced)
            url = urlsplit(self.path)
            parts = [unquote(part) for part in url.path.split("/")[1:]]
            code, answer = self.route(fx, user, parts, parse_qs(url.query), body or {})
            if (self.command, self.path) in fx.unanswered:
                # The work is done and nobody hears of it.
                self.close_connection = True
                return
        self.answer(code, answer)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = handle_any

    def route(self, fx, user, parts, query, body) -> tuple[int, dict]:
        method = self.command
        # As the real account: read-only, and user management needs an administrator.
        if user != "root" and (method != "GET" or parts[:2] == ["_api", "user"]):
            return 403, {"errorMessage": "forbidden"}
        if parts == ["_api", "version"] and method == "GET":
            return 200, {"server": "arango", "license": "community", "version": fx.server_version}
        if parts == ["_api", "database"]:
            databases = fx.databases()
            if method == "GET":
                return 200, {"result": ["_system", *databases]}
            if method == "POST":
                if body["name"] == "_system" or body["name"] in databases:
                    return 409, {"errorMessage": "duplicate database name"}
                databases[body["name"]] = {"collections": {}, "graphs": []}
                fx.write_state("databases.json", databases)
                return 201, {"result": True}
        if parts == ["_api", "user"]:
            if method == "GET":
                return 200, {"result": [{"user": name, "active": True, "extra": {}} for name in fx.users]}
            if method == "POST":
                if body["user"] in fx.users:
                    return 409, {"errorMessage": "duplicate user"}
                fx.users[body["user"]] = body.get("passwd", "")
                fx.extras[body["user"]] = body.get("extra", {})
                return 201, {"user": body["user"], "active": True}
        if parts[:2] == ["_api", "user"] and len(parts) >= 3:
            if parts[2] not in fx.users:
                return 404, {"errorMessage": "user not found"}
            if len(parts) == 3 and method == "GET":
                return 200, {"user": parts[2], "active": True, "extra": fx.extras.get(parts[2], {})}
            if len(parts) == 3 and method == "PATCH":
                if "passwd" in body:
                    fx.users[parts[2]] = body["passwd"]
                return 200, {"user": parts[2], "active": True}
            if len(parts) == 5 and parts[3] == "database" and method == "PUT":
                if (parts[2], parts[4]) not in fx.ignored_grants:
                    fx.grant_map[(parts[2], parts[4])] = body["grant"]
                return 200, {parts[4]: body["grant"]}
            if len(parts) == 5 and parts[3] == "database" and method == "GET":
                # The account's own grant on the database, else its wildcard.
                wildcard = fx.grant_map.get((parts[2], "*"), "none")
                return 200, {"result": fx.grant_map.get((parts[2], parts[4]), wildcard)}
        if parts[0] == "_db" and len(parts) >= 4 and method == "GET":
            content = fx.databases().get(parts[1])
            if content is None:
                return 404, {"errorMessage": "database not found"}
            return self.read_database(content, parts[2:], query)
        return 404, {"errorMessage": "unknown path"}

    @staticmethod
    def read_database(content, parts, query) -> tuple[int, dict]:
        collections = content["collections"]
        if parts == ["_api", "gharial"]:
            return 200, {"graphs": [{**graph, "name": graph["_key"]} for graph in content["graphs"]]}
        if parts == ["_api", "collection"]:
            system = {name: 2 for name in ("_graphs", "_analyzers")}
            kinds = {**system, **{name: c["type"] for name, c in collections.items()}}
            return 200, {"result": [{"name": name, "type": kind, "status": 3, "isSystem": name[0] == "_"}
                                    for name, kind in kinds.items()]}
        if parts[:2] == ["_api", "collection"] and len(parts) == 4 and parts[3] == "count":
            if parts[2] in collections:
                return 200, {"name": parts[2], "count": len(collections[parts[2]]["docs"])}
        if parts == ["_api", "index"]:
            name = query.get("collection", [""])[0]
            if name in collections:
                own = [{"id": f"{name}/0", "type": "primary", "name": "primary", "fields": ["_key"]}]
                if collections[name]["type"] == 3:
                    own.append({"id": f"{name}/1", "type": "edge", "name": "edge",
                                "fields": ["_from", "_to"]})
                return 200, {"indexes": own + collections[name]["indexes"]}
        return 404, {"errorMessage": "collection or view not found"}


class Fixture:
    """One temp folder holding a fake ArangoDB, the fake tools and a backup folder.

    `users` maps each account to its password (None: it cannot log in). A test
    may change it, `server_version`, or the tools' version (`set_tool_version`).
    """

    def __init__(self, databases: dict | None = None):
        self.root = Path(tempfile.mkdtemp(prefix="hades-backup-test-"))
        self.bin = self.root / "bin"
        self.backup_dir = self.root / "backups"
        self.socket = self.root / "arangodb.sock"
        self.password = "fake-backup-password-1"
        self.root_password = "fake-root-password-1"
        self.password_file = self.root / "backup-password"
        self.root_password_file = self.root / "root-password"
        self.server_version = "3.12.14"
        self.users = {"root": self.root_password, "hades_backup": self.password,
                      "hades": None, "laptop": None}
        self.grant_map: dict[tuple[str, str], str] = {}
        self.request_log: list[dict] = []
        # The `extra` of an account, for those that have one.
        self.extras: dict[str, object] = {"hades_backup": {"made_by": "hades-backup"}}
        # What the server says to one method and path in place of its real answer,
        # as (status, body), and the calls it carries out but never answers.
        self.forced: dict[tuple[str, str], tuple[int, dict]] = {}
        self.unanswered: set[tuple[str, str]] = set()
        # What a test does when a call arrives, before the server works on it.
        self.on_request: dict[tuple[str, str], Callable[[], None]] = {}
        # Grants, as (account, database), that it says it set and does not.
        self.ignored_grants: set[tuple[str, str]] = set()
        self.lock = threading.RLock()

        self.bin.mkdir(mode=0o700)
        self.backup_dir.mkdir(mode=0o700)
        for path, text in ((self.password_file, self.password),
                           (self.root_password_file, self.root_password)):
            path.write_text(text + "\n")
            path.chmod(0o600)
        for name in TOOLS:
            (self.bin / name).write_text(f"#!{sys.executable}\n{FAKE_TOOL}")
            (self.bin / name).chmod(0o755)
        self.write_state("databases.json",
                         {"alpha_kb": ALPHA, "beta_kb": BETA} if databases is None else databases)
        self.write_state("plan.json", {})
        self.set_tool_version("3.12.14")

        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HADES_BACKUP_DIR": str(self.backup_dir),
            "HADES_BACKUP_SOCKET": str(self.socket),
            "HADES_BACKUP_USER": "hades_backup",
            "HADES_BACKUP_PASSWORD_FILE": str(self.password_file),
            "HADES_BACKUP_REQUIRE_MOUNT": "0",
            "HADES_BACKUP_MIN_FREE_GIB": "0",
            "HADES_BACKUP_CONF": "/nonexistent",
        }
        self.server = _Server(str(self.socket), _Handler)
        self.server.fixture = self
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02},
                                       daemon=True)   # a test that never closes must not hang the suite
        self.thread.start()

    # State the tools and the server share, as files: the tools are other processes.

    def write_state(self, name: str, value) -> None:
        fresh = self.root / (name + ".fresh")
        fresh.write_text(json.dumps(value))
        os.replace(fresh, self.root / name)

    def databases(self) -> dict:
        return json.loads((self.root / "databases.json").read_text())

    def add_database(self, name: str, fixture: dict) -> None:
        """A database made after the last run: the server lists it from now on."""
        with self.lock:
            self.write_state("databases.json", {**self.databases(), name: fixture})

    def plan(self, database: str, outcome: str) -> None:
        if outcome not in OUTCOMES:
            raise ValueError(f"no such outcome: {outcome}")
        plan = json.loads((self.root / "plan.json").read_text())
        self.write_state("plan.json", {**plan, database: outcome})

    def set_tool_version(self, text: str) -> None:
        (self.root / "tool_version").write_text(text)

    # Starting the script.

    def guard(self, env: dict) -> None:
        """Raise unless everything the script can reach is a fake (fail closed)."""
        for name in TOOLS:
            if not os.access(self.bin / name, os.X_OK):
                raise RuntimeError(f"the fake {name} is missing; a real one could be started")
        if env.get("PATH", "").split(":")[0] != str(self.bin):
            raise RuntimeError("the fakes are not first on PATH")
        for name in ("HADES_BACKUP_DIR", "HADES_BACKUP_SOCKET", "HADES_BACKUP_PASSWORD_FILE", "HADES_BACKUP_CONF"):
            value = env.get(name, "/")
            if name == "HADES_BACKUP_CONF" and value == "/nonexistent":
                continue
            # Without its `..`, as the script takes it: root/../x is not in root.
            if not Path(os.path.abspath(value)).is_relative_to(os.path.abspath(self.root)):
                raise RuntimeError(f"{name} is outside the test folder")

    def start(self, *args: str, env: dict | None = None) -> subprocess.Popen:
        merged = {**self.env, **(env or {})}
        self.guard(merged)
        return subprocess.Popen([sys.executable, str(SCRIPT), *args], env=merged, text=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def run(self, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
        with self.start(*args, env=env) as process:
            try:
                stdout, stderr = process.communicate(timeout=60)
            except BaseException:
                process.kill()
                raise
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)

    @contextlib.contextmanager
    def in_process(self, env: dict | None = None):
        """For calls into load_tool()'s module that can start a tool or open a socket.

        The script takes PATH and its settings from the process environment, so
        without this an in-process call would search the real PATH.
        """
        merged = {**self.env, **(env or {})}
        self.guard(merged)
        mask = os.umask(0o077)
        try:
            with mock.patch.dict(os.environ, merged, clear=True):
                yield
        finally:
            os.umask(mask)

    # What happened.

    def calls(self) -> list[dict]:
        path = self.root / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def requests(self) -> list[dict]:
        with self.lock:
            return list(self.request_log)

    def grants(self) -> dict[tuple[str, str], str]:
        with self.lock:
            return dict(self.grant_map)

    def latest(self, database: str) -> Path:
        name = quote(database, safe="").replace(".", "%2E")
        found = sorted((self.backup_dir / "runs").glob("*/" + name))
        if not found:
            raise AssertionError(f"no finished backup of {database}")
        return found[-1]

    def data(self, done) -> dict:
        return json.loads(done.stdout)["data"]

    def running(self) -> list[int]:
        """Processes a hanging fake tool started that are still alive."""
        path = self.root / "pids"
        alive = []
        for pid in path.read_text().split() if path.exists() else []:
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
            except (FileNotFoundError, ProcessLookupError):
                continue
            if state not in "ZX":
                alive.append(int(pid))
        return alive

    def close(self) -> None:
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        deadline = time.monotonic() + 5
        while self.running() and time.monotonic() < deadline:
            time.sleep(0.02)
        left = self.running()
        for pid in left:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        units = [call["argv"] for call in self.calls() if call["tool"] == "systemctl"]
        deletes = [r["path"] for r in self.requests() if r["method"] == "DELETE"]
        shutil.rmtree(self.root)
        if units:
            raise AssertionError(f"systemctl was called: {units}")
        if deletes:
            raise AssertionError(f"an HTTP DELETE was sent: {deletes}")
        if left:
            raise AssertionError(f"tool processes were left running: {left}")

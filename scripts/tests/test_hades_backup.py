"""hades-backup against a fake ArangoDB and fake tools; no server, no real unit (s33)."""
import contextlib
from datetime import datetime, timedelta, timezone
import errno
import fcntl
import gzip
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import unittest
from unittest import mock
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backup_fakes import ALPHA, BETA, Fixture, load_tool, run_and_stop  # noqa: E402


class BackupTest(unittest.TestCase):
    def setUp(self):
        self.fx = self.fixture()

    def fixture(self, databases=None):
        fx = Fixture(databases)
        self.addCleanup(fx.close)
        return fx

    def status(self):
        return json.loads((self.fx.backup_dir / "status.json").read_text())

    def dumps(self):
        return [c for c in self.fx.calls() if c["tool"] == "arangodump" and "--version" not in c["argv"]]

    def assert_refused(self, done, text, command="run"):
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        envelope = json.loads(done.stdout)
        self.assertEqual((envelope["success"], envelope["command"]), (False, command))
        self.assertIn(text, envelope["data"]["refused"])
        self.assertIn(text, done.stderr)
        self.assertEqual(self.dumps(), [])

    def run_here(self, tool, *args):
        """main() in this process, for a test that has to change the script's parts."""
        args = list(args) or ["run"]
        out, err = io.StringIO(), io.StringIO()
        with self.fx.in_process(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = tool.main(args)
        return subprocess.CompletedProcess(args, code, out.getvalue(), err.getvalue())

    def run_record(self):
        return json.loads(
            (self.fx.backup_dir / "runs" / self.status()["run"] / "run.json").read_text())

    def written(self):
        return sorted(p.name for p in self.fx.backup_dir.iterdir())

    def change(self, path, **values):
        path.write_text(json.dumps({**json.loads(path.read_text()), **values}))

    def date(self, folder, when):
        self.change(folder / "manifest.json", finished=when.strftime("%Y-%m-%dT%H:%M:%SZ"))

    def add_backup(self, database, when, ok=True):
        """A backup of another night, as small as one that counts as good can be."""
        run = self.fx.backup_dir / "runs" / when.strftime("%Y%m%dT%H%M%SZ")
        name = quote(database, safe="").replace(".", "%2E")
        folder = run / (name if ok else name + ".partial")
        for path in (run.parent, run, folder, folder / "dump"):
            path.mkdir(mode=0o700, exist_ok=True)
        (folder / "dump" / "data").write_text("data")
        if ok:
            (folder / "manifest.json").write_text(json.dumps(
                {"database": database, "finished": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "files": {"dump/data": hashlib.sha256(b"data").hexdigest()}}))
        return folder


class RunTest(BackupTest):
    def test_every_database_is_backed_up_without_being_named(self):
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        status = json.loads((self.fx.backup_dir / "status.json").read_text())
        self.assertEqual(sorted(status["databases"]), ["alpha_kb", "beta_kb"])   # _system is left out
        manifest = json.loads((self.fx.latest("alpha_kb") / "manifest.json").read_text())
        self.assertEqual(manifest["collections"]["notes"]["documents"], 2)
        self.assertEqual(manifest["collections"]["links"]["type"], 3)
        self.assertEqual(manifest["collections"]["notes"]["indexes"][0]["fields"], ["text"])
        self.assertEqual(manifest["collections"]["links"]["indexes"], [])        # primary and edge left out
        self.assertEqual(manifest["graphs"], ["notes_graph"])
        self.assertIn("dump/dump.json", manifest["files"])
        for name, digest in manifest["files"].items():
            raw = (self.fx.latest("alpha_kb") / name).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)

    def test_the_run_and_its_status_say_the_same(self):
        done = self.fx.run("run")
        envelope = json.loads(done.stdout)
        self.assertEqual(sorted(envelope), ["command", "data", "success", "timestamp"])
        self.assertTrue(envelope["success"])
        status = self.status()
        self.assertEqual(envelope["data"], status)
        self.assertEqual(status, json.loads(
            (self.fx.backup_dir / "runs" / status["run"] / "run.json").read_text()))
        self.assertEqual((status["format"], status["ok"]), ("hades-backup-status/1", True))
        self.assertEqual((status["server_version"], status["tool_version"]), ("3.12.14", "3.12.14"))
        self.assertGreater(status["databases"]["alpha_kb"]["bytes"], 0)
        self.assertEqual([p for p in self.fx.backup_dir.rglob("*") if "tmp" in p.name], [])

    def test_the_password_reaches_the_tool_by_environment_only(self):
        done = self.fx.run("run", env={"ARANGO_ROOT_PASSWORD": "not-for-the-tool"})
        dumps = self.dumps()
        self.assertEqual(len(dumps), 2)
        for call in dumps:
            self.assertNotIn(self.fx.password, " ".join(call["argv"]))
            self.assertIn("@HADES_BACKUP_TOOL_PASSWORD@", call["argv"])
            self.assertEqual(call["env"]["HADES_BACKUP_TOOL_PASSWORD"], self.fx.password)
            self.assertNotIn("ARANGO_ROOT_PASSWORD", call["env"])     # the caller's environment stays behind
            self.assertEqual(sorted(call["env"]), ["HADES_BACKUP_TOOL_PASSWORD", "LANG", "PATH"])
        versions = [c for c in self.fx.calls() if "--version" in c["argv"]]
        self.assertEqual([sorted(c["env"]) for c in versions], [["LANG", "PATH"]])
        written = "".join(p.read_text(errors="replace") for p in self.fx.backup_dir.rglob("*.json"))
        self.assertNotIn(self.fx.password, done.stdout + done.stderr + written)

    def test_a_password_the_tool_prints_is_masked(self):
        self.fx.plan("beta_kb", "leak")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1)
        status = self.status()
        self.assertIn("***", status["databases"]["beta_kb"]["error"])
        files = [self.fx.backup_dir / "status.json",
                 self.fx.backup_dir / "runs" / status["run"] / "run.json"]
        for text in (done.stdout, done.stderr, *(p.read_text() for p in files)):
            self.assertNotIn(self.fx.password, text)

    def test_one_failed_database_does_not_stop_the_rest(self):
        # alpha_kb comes first, so its good backup alone would not prove much.
        self.fx = self.fixture({"alpha_kb": self.fx.databases()["alpha_kb"],
                                "beta_kb": self.fx.databases()["beta_kb"],
                                "gamma_kb": self.fx.databases()["beta_kb"]})
        self.fx.plan("beta_kb", "fail")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1)
        data = self.fx.data(done)
        self.assertTrue(data["databases"]["alpha_kb"]["ok"])
        self.assertFalse(data["databases"]["beta_kb"]["ok"])
        self.assertTrue(data["databases"]["gamma_kb"]["ok"])
        self.assertIn("arangodump exited 1", data["databases"]["beta_kb"]["error"])
        self.assertTrue((self.fx.latest("alpha_kb") / "manifest.json").is_file())
        status = self.status()
        self.assertIs(status["ok"], False)
        self.assertTrue(status["databases"]["alpha_kb"]["ok"])
        self.assertFalse(status["databases"]["beta_kb"]["ok"])
        self.assertNotIn("error", status)       # the run finished; only one database failed
        self.assertEqual(self.run_record(), status)
        self.assertFalse(json.loads(done.stdout)["success"])

    def test_a_dump_that_cannot_be_read_back_is_not_a_good_backup(self):
        self.fx.plan("alpha_kb", "truncate")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1)
        tool = load_tool()
        good = [b for b in tool.backups(tool.load_config(self.fx.env)) if b.ok]
        self.assertEqual([b.database for b in good], ["beta_kb"])
        status = self.status()
        self.assertIs(status["ok"], False)
        self.assertIs(status["databases"]["alpha_kb"]["ok"], False)
        self.assertIn("notes_", status["databases"]["alpha_kb"]["error"])
        self.assertIs(status["databases"]["beta_kb"]["ok"], True)

    def test_a_collection_without_a_data_file_is_not_a_good_backup(self):
        self.fx.plan("alpha_kb", "nodata")
        self.assertEqual(self.fx.run("run").returncode, 1)
        status = self.status()
        self.assertIs(status["ok"], False)
        self.assertIn("'notes' has no data file", status["databases"]["alpha_kb"]["error"])
        tool = load_tool()
        self.assertEqual([(b.database, b.ok) for b in tool.backups(tool.load_config(self.fx.env))],
                         [("alpha_kb", False), ("beta_kb", True)])

    def test_a_name_with_an_at_sign_never_reaches_a_tool(self):
        name = "@HADES_BACKUP_TOOL_PASSWORD@"
        self.fx = self.fixture({name: {"collections": {}, "graphs": []},
                                "beta_kb": self.fx.databases()["beta_kb"]})
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1)
        databases = self.status()["databases"]
        self.assertIs(databases[name]["ok"], False)
        self.assertIn("its name holds @", databases[name]["error"])
        self.assertIs(databases["beta_kb"]["ok"], True)
        self.assertEqual([c["argv"][c["argv"].index("--server.database") + 1] for c in self.dumps()],
                         ["beta_kb"])

    def test_a_run_with_nothing_to_back_up_says_so(self):
        self.fx = self.fixture({})
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.status()["ok"], self.status()["databases"]), (True, {}))
        self.assertEqual(done.stderr, "no user database was found, so nothing was backed up\n")

    def test_a_full_disk_does_not_leave_the_last_good_status(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        old = self.status()
        self.fx.plan("beta_kb", "fail")
        tool = load_tool()
        real = tool.write_json

        def full(path, value):
            # The disk fills during the first dump, after the run marked its start.
            if value.get("error") != "the run did not finish":
                raise OSError(errno.ENOSPC, "No space left on device")
            real(path, value)

        with mock.patch.object(tool, "write_json", full):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        status = self.status()
        self.assertNotEqual(status["run"], old["run"])
        self.assertEqual((status["ok"], status["error"], status["databases"], status["finished"]),
                         (False, "the run did not finish", {}, None))

    def test_the_status_is_written_when_the_run_record_cannot_be(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        old = self.status()
        tool = load_tool()
        real = tool.write_json

        def no_record(path, value):
            if path.name == "run.json":
                raise OSError(errno.ENOSPC, "No space left on device")
            real(path, value)

        with mock.patch.object(tool, "write_json", no_record):
            done = self.run_here(tool)
        # Every dump worked, but exit 1 and an "ok" status would contradict each other.
        self.assertEqual(done.returncode, 1)
        status = self.status()
        self.assertNotEqual(status["run"], old["run"])
        self.assertIs(status["ok"], False)
        self.assertIn("run.json", status["error"])
        self.assertEqual(sorted(status["databases"]), ["alpha_kb", "beta_kb"])

    def test_an_empty_database_is_a_good_backup(self):
        self.fx = self.fixture({"empty_kb": {"collections": {}, "graphs": []}})
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIs(self.status()["databases"]["empty_kb"]["ok"], True)
        manifest = json.loads((self.fx.latest("empty_kb") / "manifest.json").read_text())
        self.assertEqual(manifest["graphs"], [])
        self.assertEqual([n for n in manifest["collections"] if not n.startswith("_")], [])

    def test_odd_names_stay_inside_the_backup_folder(self):
        tool = load_tool()
        self.assertEqual(tool.safe_name("a b/c"), "a%20b%2Fc")
        self.assertEqual(tool.safe_name("x.partial"), "x%2Epartial")
        for name in ("", ".", ".."):
            with self.assertRaises(tool.Refused):
                tool.safe_name(name)
        self.fx = self.fixture({"has space": {"collections": {}, "graphs": []}})
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        folder = self.fx.latest("has space")
        self.assertEqual(folder.name, "has%20space")
        self.assertEqual(json.loads((folder / "manifest.json").read_text())["database"], "has space")

    def test_a_marker_line_is_read_as_its_document(self):
        def counts():
            self.assertEqual(self.fx.run("run").returncode, 0)
            manifest = json.loads((self.fx.latest("alpha_kb") / "manifest.json").read_text())
            return manifest["graphs"], {n: c["documents"] for n, c in manifest["collections"].items()}
        bare = counts()
        self.fx.plan("alpha_kb", "envelope")
        self.assertEqual(counts(), bare)

    def test_a_tool_that_runs_too_long_is_stopped(self):
        self.fx.plan("alpha_kb", "hang")
        tool = load_tool()
        cfg = tool.load_config(self.fx.env)
        begun = time.monotonic()
        with self.fx.in_process(), self.assertRaises(subprocess.TimeoutExpired):
            tool.run_tool("arangodump", ["--output-directory", str(self.fx.root / "x")], cfg,
                          cfg.user, self.fx.password, "alpha_kb", timeout_s=1)
        self.assertLess(time.monotonic() - begun, 10)

        real, limits = tool.run_tool, []

        def one_second(*args, timeout_s, **rest):
            limits.append(timeout_s)
            return real(*args, timeout_s=1, **rest)

        with mock.patch.object(tool, "run_tool", one_second):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(self.fx.data(done), self.status())
        self.assertIs(self.status()["ok"], False)
        databases = self.status()["databases"]
        self.assertIn("timed out", databases["alpha_kb"]["error"])
        self.assertTrue(databases["beta_kb"]["ok"])
        self.assertEqual(limits, [120 * 60, 120 * 60])
        # Fixture.close() checks that the tool and its own child are gone.
        self.assertTrue((self.fx.root / "pids").exists())

    def test_a_stopped_run_stops_its_tool_and_says_so(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.fx.plan("beta_kb", "hang")
        with self.fx.start("run") as process:
            deadline = time.monotonic() + 30
            while not self.fx.running() and time.monotonic() < deadline:
                time.sleep(0.02)
            # What a kill or a power loss at this point would leave behind.
            during = self.status()
            process.send_signal(signal.SIGTERM)
            stdout, _ = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 1)
        self.assertFalse(json.loads(stdout)["success"])
        # Last night's "ok" must not stand for a run that was cut off.
        self.assertEqual((during["run"], during["ok"], during["error"], during["databases"]),
                         (self.status()["run"], False, "the run did not finish", {}))
        self.assertIs(self.status()["ok"], False)
        self.assertIn("stopped", self.status()["error"])

    def test_everything_written_is_private(self):
        old = os.umask(0)
        try:
            self.assertEqual(self.fx.run("run").returncode, 0)
        finally:
            os.umask(old)
        paths = list(self.fx.backup_dir.rglob("*"))
        self.assertGreater(len(paths), 10)
        for path in paths:
            mode = stat.S_IMODE(path.lstat().st_mode)
            self.assertEqual(mode, 0o700 if path.is_dir() else 0o600, path)

    def test_an_unexpected_error_is_one_envelope_and_a_failed_status(self):
        tool = load_tool()
        with mock.patch.object(tool, "make_run_folder", side_effect=RuntimeError("a fake fault")):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        envelope = json.loads(done.stdout)
        self.assertFalse(envelope["success"])
        self.assertEqual(envelope["data"]["error"], "RuntimeError: a fake fault")
        self.assertNotIn("Traceback", done.stderr)
        self.assertIs(self.status()["ok"], False)


class RefusalTest(BackupTest):
    def test_a_password_file_others_can_read_is_refused(self):
        self.fx.password_file.chmod(0o644)
        self.assert_refused(self.fx.run("run"), "backup-password")
        self.assertEqual(self.fx.requests(), [])

    def test_a_password_with_an_at_sign_is_refused(self):
        self.fx.password_file.write_text("fake@password\n")
        done = self.fx.run("run")
        self.assert_refused(done, "@")
        self.assertNotIn("fake@password", done.stdout + done.stderr)

    def test_other_bad_password_files_are_refused(self):
        tool = load_tool()
        for raw in (b"", b"\n", b"fake password\n", b"fake\tpassword\n", b"fake\n\n", b"fake\xffpassword\n"):
            with self.subTest(raw=raw):
                self.fx.password_file.write_bytes(raw)
                with self.assertRaises(tool.Refused) as caught:
                    tool.read_password(self.fx.password_file)
                self.assertNotIn("0xff", str(caught.exception))
        with self.assertRaises(tool.Refused):
            tool.read_password(self.fx.root / "absent")
        self.fx.password_file.write_text("fake-password")
        self.assertEqual(tool.read_password(self.fx.password_file), "fake-password")
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1), \
                self.assertRaises(tool.Refused):
            tool.read_password(self.fx.password_file)

    def test_a_folder_that_is_not_a_mount_point_is_refused(self):
        self.assert_refused(self.fx.run("run", env={"HADES_BACKUP_REQUIRE_MOUNT": "1"}),
                            "is not a mount point")
        self.assertEqual(self.written(), [])

    def test_a_missing_folder_is_refused(self):
        missing = self.fx.root / "missing"
        self.assert_refused(self.fx.run("run", env={"HADES_BACKUP_DIR": str(missing)}), str(missing))
        self.assertFalse(missing.exists())

    def test_a_backup_folder_others_can_open_is_refused(self):
        self.fx.backup_dir.chmod(0o755)
        self.assert_refused(self.fx.run("run"), "0700")
        self.assertEqual(self.written(), [])

    def test_a_backup_folder_of_another_user_is_refused(self):
        tool = load_tool()
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1):
            done = self.run_here(tool)
        self.assert_refused(done, "the backup folder")
        self.assertEqual(self.written(), [])

    def test_a_runs_folder_that_leads_elsewhere_is_refused(self):
        elsewhere = self.fx.root / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        runs = self.fx.backup_dir / "runs"
        runs.symlink_to(elsewhere)
        self.assert_refused(self.fx.run("run"), "runs is not a folder of its own")
        self.assertEqual((self.written(), list(elsewhere.iterdir())), (["runs"], []))
        (elsewhere / "20200101T000000Z" / "alpha_kb").mkdir(parents=True)
        tool = load_tool()
        self.assertEqual(tool.backups(tool.load_config(self.fx.env)), [])
        runs.unlink()
        runs.write_text("not a folder")
        self.assert_refused(self.fx.run("run"), "runs is not a folder of its own")

    def test_too_little_free_space_is_refused(self):
        self.assert_refused(self.fx.run("run", env={"HADES_BACKUP_MIN_FREE_GIB": "999999"}), "999999 GiB")
        # After the lock, so the last good night's status must not stand (s33).
        self.assertEqual(self.written(), [".lock", "status.json"])
        status = self.status()
        self.assertEqual((status["run"], status["ok"]), (None, False))
        self.assertIn("999999 GiB", status["error"])

    def test_a_setting_that_is_not_a_number_is_refused(self):
        self.assert_refused(self.fx.run("run", env={"HADES_BACKUP_KEEP_DAILY": "many"}),
                            "HADES_BACKUP_KEEP_DAILY")

    def test_a_tool_of_another_version_is_refused(self):
        self.fx.set_tool_version("3.11.0")
        done = self.fx.run("run")
        self.assert_refused(done, "3.11.0")
        self.assertIn("3.12.14", done.stderr)

    def test_a_version_is_found_inside_longer_text(self):
        self.fx.set_tool_version("arangodump 3.12.9\n\narchitecture: 64bit\nboost-version: 1.78.0\n")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.status()["tool_version"], "3.12.9")

    def test_a_wrong_password_is_refused(self):
        self.fx.password_file.write_text("fake-wrong-password\n")
        text = "ArangoDB refused the login for hades_backup"
        done = self.fx.run("run")
        self.assert_refused(done, text)
        status = self.status()
        self.assertIs(status["ok"], False)
        self.assertIn(text, status["error"])
        self.assertEqual((status["run"], status["databases"]), (None, {}))
        self.assertNotIn("fake-wrong-password", done.stdout + done.stderr + json.dumps(status))

    def test_a_server_that_is_not_there_is_refused(self):
        absent = str(self.fx.root / "absent.sock")
        self.fx.env["HADES_BACKUP_SOCKET"] = absent
        tool = load_tool()
        waits, clock = self.waiting(tool)
        with clock:
            self.assert_refused(self.run_here(tool), f"ArangoDB did not answer on {absent}")
        # One try each few seconds, for the stated minute and no longer.
        self.assertEqual(sum(waits), 60)
        self.assertGreater(len(waits), 9)
        # Nothing else waits.
        done = self.run_here(tool, "check")
        self.assert_refused(done, "did not answer", "check")

    def waiting(self, tool, act=lambda count: None):
        """Let the script's waits take no time. Returns them, and the patch."""
        waits = []

        def sleep(seconds):
            waits.append(seconds)
            act(len(waits))

        return waits, mock.patch.object(tool, "time", mock.Mock(sleep=sleep, monotonic=lambda: sum(waits)))

    def test_a_run_waits_for_a_server_that_is_starting(self):
        tool = load_tool()
        away = self.fx.root / "not-yet.sock"
        self.fx.socket.rename(away)

        def arrive(count):
            if count == 3:
                away.rename(self.fx.socket)
                # As ArangoDB while it starts: it answers, and does not serve yet.
                self.fx.forced[("GET", "/_api/version")] = (503, {})
            if count == 5:
                self.fx.forced.clear()

        waits, clock = self.waiting(tool, arrive)
        with clock:
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(len(waits), 5)
        self.assertIs(self.status()["ok"], True)
        self.assertEqual(done.stderr.count("does not answer yet"), 1)

    def test_a_refused_login_is_not_waited_for(self):
        self.fx.password_file.write_text("fake-wrong-password\n")
        tool = load_tool()
        waits, clock = self.waiting(tool)
        with clock:
            self.assert_refused(self.run_here(tool), "ArangoDB refused the login")
        self.assertEqual(waits, [])

    def test_a_second_run_at_the_same_time_is_refused(self):
        with open(self.fx.backup_dir / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # The lock comes before the free-space check, and a refusal at the
            # lock leaves the status to the run that holds it.
            self.assert_refused(self.fx.run("run", env={"HADES_BACKUP_MIN_FREE_GIB": "999999"}), "another run")
        self.assertEqual(self.written(), [".lock"])

    def test_a_short_password_is_refused_by_its_rule(self):
        for password in ("s", "Q" * 15):
            self.fx.password_file.write_text(password + "\n")
            for command in ("run", "check"):
                with self.subTest(length=len(password), command=command):
                    done = self.fx.run(command)
                    self.assert_refused(done, "is shorter than 16 characters", command)
                    # Masked in its own refusal, a short one could be guessed.
                    self.assertFalse("Q" in done.stdout or "***" in done.stdout, "the refusal shows the password")
        self.fx.password_file.write_text("Q" * 16 + "\n")
        self.fx.users["hades_backup"] = "Q" * 16
        self.assertEqual(self.fx.run("run").returncode, 0)

    def test_a_settings_file_others_could_have_written_is_refused(self):
        conf = self.fx.root / "backup.conf"
        conf.write_text("HADES_BACKUP_KEEP_DAILY=3\n")
        env = {"HADES_BACKUP_CONF": str(conf)}
        for mode in (0o620, 0o602):
            conf.chmod(mode)
            with self.subTest(mode=oct(mode)):
                self.assert_refused(self.fx.run("run", env=env), "can be written by others")
        conf.chmod(0o644)       # it holds no secret, so reading it is fine
        tool = load_tool()
        self.assertEqual(tool.load_config(env).keep_daily, 3)
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1), \
                self.assertRaisesRegex(tool.Refused, "not owned by"):
            tool.load_config(env)
        conf.unlink()
        conf.mkdir()
        with self.assertRaisesRegex(tool.Refused, "is not a file"):
            tool.load_config(env)

    def test_a_setting_the_tools_would_expand_is_refused(self):
        tool = load_tool()
        for name, value in (("DIR", "/x/@HOME@"), ("SOCKET", "/x/@HOME@"), ("USER", "@HOME@")):
            with self.subTest(name=name), self.assertRaisesRegex(tool.Refused, f"HADES_BACKUP_{name} holds an @"):
                tool.load_config({"HADES_BACKUP_CONF": "/nonexistent", "HADES_BACKUP_" + name: value})


class WritingTest(BackupTest):
    def test_json_output_masks_a_password_by_itself(self):
        tool = load_tool()
        secret = tool.read_password(self.fx.password_file)
        value = {"a": f"x {secret} y", "b": [{"c": secret}], "n": 1, "none": None}
        masked = {"a": "x *** y", "b": [{"c": "***"}], "n": 1, "none": None}
        path = self.fx.root / "value.json"
        tool.write_json(path, value)
        self.assertEqual(json.loads(path.read_text()), masked)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            tool.envelope("run", True, value)
        self.assertEqual(json.loads(out.getvalue())["data"], masked)

    def test_a_json_file_is_replaced_in_one_step(self):
        tool = load_tool()
        path = self.fx.backup_dir / "status.json"
        tool.write_json(path, {"night": 1})
        with mock.patch.object(tool.os, "replace", side_effect=OSError("a fake fault")), \
                self.assertRaises(OSError):
            tool.write_json(path, {"night": 2})
        self.assertEqual(self.status(), {"night": 1})
        self.assertEqual(self.written(), ["status.json"])


class ReadingTest(BackupTest):
    def test_the_settings_have_the_defaults_of_the_design(self):
        tool = load_tool()
        cfg = tool.load_config({"HADES_BACKUP_CONF": "/nonexistent"})
        self.assertEqual(cfg, tool.Config(
            dir=Path("/var/backups/hades"), socket=Path("/run/arangodb3/arangodb.sock"),
            user="hades_backup", password_file=Path("/etc/hades/backup-password"),
            keep_daily=7, keep_weekly=4, keep_gone_days=30, max_age_hours=36, min_free_gib=10,
            require_mount=True, export_vectors=False, notify=None, dump_timeout_min=120))

    def test_the_settings_file_is_read_and_the_environment_wins(self):
        tool = load_tool()
        conf = self.fx.root / "backup.conf"
        conf.touch(mode=0o600)
        conf.write_text("# a comment\n\nHADES_BACKUP_KEEP_DAILY=3\nHADES_BACKUP_KEEP_WEEKLY=9\n"
                        'HADES_BACKUP_NOTIFY="/usr/local/bin/tell-me --now"\n')
        cfg = tool.load_config({"HADES_BACKUP_CONF": str(conf), "HADES_BACKUP_KEEP_WEEKLY": "2"})
        self.assertEqual((cfg.keep_daily, cfg.keep_weekly, cfg.notify),
                         (3, 2, "/usr/local/bin/tell-me --now"))
        for bad in ("HADES_BACKUP_DIR=", "HADES_BACKUP_DIR=relative", "HADES_BACKUP_REQUIRE_MOUNT=yes",
                    "HADES_BACKUP_DUMP_TIMEOUT_MIN=0", "HADES_BACKUP_KEEP_DAILY=-1", "no equals sign"):
            with self.subTest(bad=bad), self.assertRaises(tool.Refused):
                conf.write_text(bad + "\n")
                tool.load_config({"HADES_BACKUP_CONF": str(conf)})

    def test_links_and_broken_manifests_are_not_backups(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        cfg = tool.load_config(self.fx.env)
        alpha = self.fx.latest("alpha_kb")
        (alpha.parent / "linked_kb").symlink_to(alpha)
        (alpha.parent.parent / "20200101T000000Z").symlink_to(alpha.parent)
        self.assertEqual([b.database for b in tool.backups(cfg)], ["alpha_kb", "beta_kb"])
        for text in ("{", "[]", "{}"):
            (alpha / "manifest.json").write_text(text)
            found = {b.database: b for b in tool.backups(cfg)}
            self.assertFalse(found["alpha_kb"].ok, text)
            self.assertIsNone(found["alpha_kb"].finished, text)     # not known, so never pruned
            self.assertTrue(found["beta_kb"].ok)
        partial = alpha.with_name("beta_kb.partial")
        self.fx.latest("beta_kb").rename(partial)
        self.assertEqual([(b.database, b.ok) for b in tool.backups(cfg)],
                         [("alpha_kb", False), ("beta_kb", False)])

    def test_data_that_cannot_be_read_names_its_file(self):
        tool = load_tool()
        whole = gzip.compress(b'{"_key": "a"}\n')
        for raw in (b"", whole[:-6], whole[:-4] + b"\0\0\0\0", gzip.compress(b'{"_key": "a"}\n{"x": 1}\n'),
                    gzip.compress(b"\n"), gzip.compress(b'{"type": 2302, "data": {"_key": "a"}}\n')):
            path = self.fx.root / "notes_0.data.json.gz"
            path.write_bytes(raw)
            with self.subTest(raw=raw), self.assertRaisesRegex(Exception, "notes_0.data.json.gz"):
                list(tool.iter_documents([path]))

    def test_split_data_files_are_joined_and_strays_are_refused(self):
        tool = load_tool()
        dump = self.fx.root / "dump"
        dump.mkdir()
        (dump / "n_0.structure.json").write_text(
            '{"parameters": {"name": "n", "type": 2}, "indexes": []}')
        for number in (0, 1):
            (dump / f"n_0.{number}.data.json.gz").write_bytes(gzip.compress(b'{"_key": "a"}\n'))
        found = tool.read_dump(dump)
        self.assertEqual(len(list(tool.iter_documents(found["n"]["files"]))), 2)
        (dump / "m_1.data.json.gz").write_bytes(gzip.compress(b""))
        with self.assertRaisesRegex(Exception, "m_1.data.json.gz"):
            tool.read_dump(dump)
        for path in dump.iterdir():
            path.unlink()
        with self.assertRaisesRegex(Exception, "no collection"):
            tool.read_dump(dump)


README = """This folder is a plain export of one HADES database.
It needs no database software to read.

Each .jsonl file is one collection. Each line is one JSON document.
_key is the name of a document inside its collection.
_id is the collection name, a slash, and the _key.
In an edge file, _from and _to hold the _id of the two documents the edge joins.
graphs.json lists the named graphs: which edge files join which document files.
manifest.json lists every file with its document count and its SHA-256.

Vectors (embeddings) are left out. They are rebuilt by ingesting the sources again.
manifest.json names each field that was left out, and how many times.
"""
FILES = ["README.txt", "graphs.json", "links.jsonl", "manifest.json", "notes.jsonl"]


class ExportTest(BackupTest):
    def exported(self, database="alpha_kb"):
        return self.fx.backup_dir / "export" / database

    def lines(self, path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def backed_up(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        return tool, tool.load_config(self.fx.env)

    def cut(self, collection):
        data = next((self.fx.latest("alpha_kb") / "dump").glob(collection + "_*.data.json.gz"))
        data.write_bytes(data.read_bytes()[: data.stat().st_size // 2])

    def export(self, *args, out, env=None):
        return self.fx.run("export", "--database", "alpha_kb", *args, "--out", str(out), env=env)

    def test_the_export_is_one_readable_file_per_collection(self):
        self.fx.run("run")
        out = self.exported()
        self.assertEqual(sorted(p.name for p in out.iterdir()), FILES)
        notes = self.lines(out / "notes.jsonl")
        self.assertEqual([n["_key"] for n in notes], ["n1", "n2"])
        self.assertEqual(notes[0]["text"], "first")
        edge = json.loads((out / "links.jsonl").read_text())
        self.assertEqual((edge["_from"], edge["_to"]), ("notes/n1", "notes/n2"))
        self.assertEqual(json.loads((out / "graphs.json").read_text())[0]["_key"], "notes_graph")
        self.assertIs(self.status()["databases"]["alpha_kb"]["export_ok"], True)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["graphs"],
                         {"file": "graphs.json", "count": 1,
                          "sha256": hashlib.sha256((out / "graphs.json").read_bytes()).hexdigest()})

    def test_vectors_are_left_out_and_counted(self):
        self.fx.run("run")
        out = self.exported()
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
        self.assertEqual((manifest["database"], manifest["source_run"], manifest["server_version"]),
                         ("alpha_kb", self.status()["run"], "3.12.14"))
        self.assertRegex(manifest["created"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    def test_a_long_list_of_whole_numbers_is_kept(self):
        tool = load_tool()
        doc = {"_key": "k", "offsets": list(range(200)), "scores": [1.0] * 64,
               "embedding": [0.25] * 64, "nested": {"late": [0.5] * 2048}}
        kept, left_out = tool.strip_vectors(doc, keep=False)
        self.assertEqual(sorted(kept), ["_key", "nested", "offsets", "scores"])
        self.assertEqual(kept["nested"], {})
        self.assertEqual(left_out, {"embedding": 1, "nested.late": 1})
        self.assertEqual(tool.strip_vectors(doc, keep=True), (doc, {}))

    def test_what_counts_as_a_vector(self):
        tool = load_tool()
        self.assertTrue(tool.is_vector([0] * 63 + [0.5]))
        for value in ([0.5] * 63, [True] * 63 + [0.5], ["a"] * 63 + [0.5], [None] + [0.5] * 64,
                      [[0.5] * 64] * 64, (0.5,) * 64, "x" * 64, None):
            self.assertFalse(tool.is_vector(value), str(value)[:40])
        # Lists are not searched: a list of records stays as it was stored.
        doc = {"chunks": [{"embedding": [0.5] * 64}]}
        self.assertEqual(tool.strip_vectors(doc, keep=False), (doc, {}))

    def test_keeping_vectors_is_a_setting(self):
        self.assertEqual(self.fx.run("run", env={"HADES_BACKUP_EXPORT_VECTORS": "1"}).returncode, 0)
        out = self.exported()
        self.assertEqual(self.lines(out / "notes.jsonl")[1]["embedding"], [0.5] * 64)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertIs(manifest["with_vectors"], True)
        self.assertEqual(manifest["collections"]["notes"]["left_out"], {})
        head = README.split("Vectors (embeddings)")[0]
        self.assertEqual((out / "README.txt").read_text(), head + "Vectors (embeddings) are included.\n")

    def test_the_readme_is_the_fixed_text(self):
        self.fx.run("run")
        self.assertEqual((self.exported() / "README.txt").read_text(), README)

    def test_an_odd_collection_name_gets_a_safe_file(self):
        content = {"type": 2, "docs": [{"_key": "a"}], "indexes": []}
        names = {"my notes": "my%20notes.jsonl", "manifest": "manifest.jsonl",
                 "v1.graphs": "v1%2Egraphs.jsonl"}
        self.fx = self.fixture({"alpha_kb": {"collections": {n: content for n in names}, "graphs": []}})
        self.assertEqual(self.fx.run("run").returncode, 0)
        manifest = json.loads((self.exported() / "manifest.json").read_text())
        self.assertEqual({n: c["file"] for n, c in manifest["collections"].items()}, names)
        self.assertEqual(sorted(p.name for p in self.exported().iterdir()),
                         sorted([*names.values(), "README.txt", "graphs.json", "manifest.json"]))
        self.assertEqual(json.loads((self.exported() / "graphs.json").read_text()), [])

    def test_text_is_written_as_utf8_and_stored_data_is_not_masked(self):
        docs = [{"_key": "a", "text": "caf\u00e9 " + self.fx.password},
                {"_key": "b", "text": "half a pair \ud800"}]
        self.fx = self.fixture({"alpha_kb": {"collections": {
            "notes": {"type": 2, "docs": docs, "indexes": []}}, "graphs": []}})
        self.assertEqual(self.fx.run("run").returncode, 0)
        raw = (self.exported() / "notes.jsonl").read_bytes()
        self.assertIn("caf\u00e9 ".encode("utf-8"), raw)
        self.assertEqual([d["text"] for d in self.lines(self.exported() / "notes.jsonl")],
                         [d["text"] for d in docs])

    def test_an_export_of_a_named_run(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        first = self.status()["run"]
        # Another date, or the second run would prune it.
        self.date(self.fx.latest("alpha_kb"), datetime.now(timezone.utc) - timedelta(days=1))
        databases = self.fx.databases()
        databases["alpha_kb"]["collections"]["notes"]["docs"].pop()
        self.fx.write_state("databases.json", databases)
        self.assertEqual(self.fx.run("run").returncode, 0)
        second = self.status()["run"]
        # The export reads a dump on disk: no login, no server.
        self.fx.password_file.unlink()
        asked = len(self.fx.requests())

        out = self.fx.root / "old"
        done = self.export("--run", first, out=out)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads((out / "manifest.json").read_text())["source_run"], first)
        self.assertEqual(len(self.lines(out / "notes.jsonl")), 2)
        self.assertEqual((self.fx.data(done)["source_run"], json.loads(done.stdout)["command"]),
                         (first, "export"))

        done = self.export(out=self.fx.root / "newest")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.fx.data(done)["source_run"], second)
        self.assertEqual(len(self.lines(self.fx.root / "newest" / "notes.jsonl")), 1)
        self.assertEqual(len(self.fx.requests()), asked)

        done = self.export("--run", "20000101T000000Z", out=self.fx.root / "never")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("no good backup", self.fx.data(done)["refused"])
        self.assertFalse((self.fx.root / "never").exists())

    def test_the_newest_good_backup_is_the_default(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        good = self.status()["run"]
        self.fx.plan("alpha_kb", "truncate")
        self.assertEqual(self.fx.run("run").returncode, 1)
        done = self.export(out=self.fx.root / "out")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.fx.data(done)["source_run"], good)

    def test_export_refuses_a_folder_that_is_not_empty(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        out = self.fx.root / "mine"
        out.mkdir()
        out.chmod(0o755)
        (out / "notes.jsonl").write_text("mine")
        done = self.export(out=out)
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("is not empty", self.fx.data(done)["refused"])
        self.assertEqual([p.name for p in out.iterdir()], ["notes.jsonl"])
        self.assertEqual(((out / "notes.jsonl").read_text(), stat.S_IMODE(out.stat().st_mode)),
                         ("mine", 0o755))
        self.assertEqual(list(self.fx.root.glob(".mine*")), [])

    def test_export_takes_only_an_empty_folder_of_its_own(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        real = self.fx.root / "real"
        real.mkdir()
        (self.fx.root / "link").symlink_to(real)
        (self.fx.root / "file").write_text("mine")
        for name, text in (("link", "link is not a folder of its own"),
                           ("file", "file is not a folder of its own"),
                           ("absent/out", "No such file"), ("/", "mount point")):
            with self.subTest(name=name):
                done = self.export(out=self.fx.root / name)
                self.assertEqual(done.returncode, 2, done.stdout)
                self.assertIn(text, self.fx.data(done)["refused"])
        self.assertEqual((list(real.iterdir()), (self.fx.root / "file").read_text()), ([], "mine"))
        tool = load_tool()
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1), \
                self.assertRaisesRegex(tool.Refused, "not owned"):
            tool.claim_out_folder(tool.load_config(self.fx.env), real)
        # A person's own empty folder is taken, and closed to everyone else.
        real.chmod(0o755)
        done = self.export(out=real)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sorted(p.name for p in real.iterdir()), FILES)
        self.assertEqual(stat.S_IMODE(real.stat().st_mode), 0o700)
        self.assertEqual(list(self.fx.root.glob(".real*")), [])

    def test_export_refuses_a_folder_it_cannot_replace(self):
        tool = load_tool()
        cfg = tool.load_config(self.fx.env)
        out = self.fx.root / "out"
        out.mkdir()
        # Renamed over, the folder a shell stands in would look empty to it.
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(out)
        with self.assertRaisesRegex(tool.Refused, "the folder you are in"):
            tool.claim_out_folder(cfg, Path("."))
        os.chdir(self.fx.root)
        with mock.patch.object(tool.os.path, "ismount", return_value=True), \
                self.assertRaisesRegex(tool.Refused, "mount point"):
            tool.claim_out_folder(cfg, out)

    def test_export_leaves_a_persons_neighbour_folders_alone(self):
        # The swap works in .<name>.new and .<name>.old. Beside a person's
        # folder those names may be theirs.
        self.assertEqual(self.fx.run("run").returncode, 0)
        out = self.fx.root / "mine"
        for name in (".mine.new", ".mine.old"):
            theirs = self.fx.root / name
            theirs.mkdir()
            (theirs / "my-own-data.jsonl").write_text("mine")
            with self.subTest(name=name):
                done = self.export(out=out)
                self.assertEqual(done.returncode, 2, done.stdout)
                self.assertIn(str(theirs), self.fx.data(done)["refused"])
                self.assertEqual((theirs / "my-own-data.jsonl").read_text(), "mine")
                self.assertFalse(out.exists())
            (theirs / "my-own-data.jsonl").unlink()
            theirs.rmdir()

    def test_export_refuses_a_folder_inside_the_backup_folder(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        run = self.fx.latest("alpha_kb").parent
        before = sorted(self.fx.backup_dir.rglob("*"))
        # Both sides are made absolute and plain first, or the last three get in.
        around = self.fx.root / "bin" / ".." / "backups"
        for out, env in ((self.fx.backup_dir, None), (run / "stray", None),
                         (self.fx.backup_dir / "export" / "copy", None), (around / "stray", None),
                         (f"/{self.fx.backup_dir}/stray", None),
                         (self.fx.backup_dir / "stray", {"HADES_BACKUP_DIR": str(around)})):
            with self.subTest(out=out, env=env):
                done = self.export(out=out, env=env)
                self.assertEqual(done.returncode, 2, done.stdout)
                self.assertIn("inside the backup folder", self.fx.data(done)["refused"])
        tool = load_tool()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.fx.backup_dir)
        done = self.run_here(tool, "export", "--database", "alpha_kb", "--out", "stray")
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("inside the backup folder", self.fx.data(done)["refused"])
        self.assertEqual(sorted(self.fx.backup_dir.rglob("*")), before)

    def test_an_export_is_private_whatever_the_umask(self):
        tool, cfg = self.backed_up()
        out = self.fx.root / "out"
        with self.fx.in_process():
            os.umask(0)     # in_process() puts the old mask back
            tool.write_export(cfg, "alpha_kb", self.fx.latest("alpha_kb"), out)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
        for path in out.iterdir():
            self.assertEqual(stat.S_IMODE(path.lstat().st_mode), 0o600, path)

    def test_a_failed_export_keeps_the_last_one(self):
        tool, cfg = self.backed_up()
        self.cut("notes")
        with self.assertRaisesRegex(tool.DumpError, "notes_"):
            tool.write_export(cfg, "alpha_kb", self.fx.latest("alpha_kb"), self.exported())
        self.assertEqual([n["_key"] for n in self.lines(self.exported() / "notes.jsonl")], ["n1", "n2"])
        self.assertEqual(sorted(p.name for p in self.exported().parent.iterdir()), ["alpha_kb", "beta_kb"])

    def test_a_crash_in_the_swap_does_not_lose_the_last_export(self):
        tool, cfg = self.backed_up()
        folder = self.exported().parent
        # Killed between the two renames: the last good export is aside, the
        # half-written one is beside it.
        self.exported().rename(folder / ".alpha_kb.old")
        (folder / ".alpha_kb.new").mkdir(mode=0o700)
        for name in ("links.jsonl", ".manifest.json.tmp"):
            (folder / ".alpha_kb.new" / name).write_text("half")
        self.cut("notes")
        with self.assertRaises(tool.DumpError):
            tool.write_export(cfg, "alpha_kb", self.fx.latest("alpha_kb"), self.exported())
        self.assertEqual(len(self.lines(self.exported() / "notes.jsonl")), 2)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["alpha_kb", "beta_kb"])
        # Killed after the swap, before the old one was deleted.
        (folder / ".alpha_kb.old").mkdir(mode=0o700)
        (folder / ".alpha_kb.old" / "notes.jsonl").write_text("older")
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["alpha_kb", "beta_kb"])

    def test_a_swap_that_cannot_finish_puts_the_last_export_back(self):
        tool, cfg = self.backed_up()
        before = (self.exported() / "manifest.json").read_bytes()
        real = os.rename

        def no_way_in(source, target, **folders):
            if os.fspath(source).endswith(".new"):
                raise OSError(errno.EIO, "a fake fault")
            return real(source, target, **folders)

        with mock.patch.object(tool.os, "rename", no_way_in), self.assertRaisesRegex(OSError, "a fake fault"):
            tool.write_export(cfg, "alpha_kb", self.fx.latest("alpha_kb"), self.exported())
        self.assertEqual((self.exported() / "manifest.json").read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.exported().parent.iterdir()), ["alpha_kb", "beta_kb"])

    def test_a_failed_export_fails_the_run_and_keeps_the_backup(self):
        (self.fx.backup_dir / "export").mkdir(mode=0o700)
        self.exported().write_text("in the way")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertFalse(json.loads(done.stdout)["success"])
        status = self.status()
        self.assertEqual(status, self.run_record())
        self.assertIs(status["ok"], False)
        alpha, beta = status["databases"]["alpha_kb"], status["databases"]["beta_kb"]
        self.assertEqual((alpha["ok"], alpha["export_ok"]), (True, False))
        self.assertIn("is left alone", alpha["export_error"])
        self.assertEqual((beta["ok"], beta["export_ok"]), (True, True))
        self.assertEqual(self.exported().read_text(), "in the way")
        tool = load_tool()
        self.assertEqual([(b.database, b.ok) for b in tool.backups(tool.load_config(self.fx.env))],
                         [("alpha_kb", True), ("beta_kb", True)])

    def test_a_stop_during_an_export_keeps_the_backups_line(self):
        tool = load_tool()
        with mock.patch.object(tool, "write_export", side_effect=KeyboardInterrupt):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        status = self.status()
        self.assertIs(status["ok"], False)
        self.assertIs(status["databases"]["alpha_kb"]["ok"], True)
        self.assertNotIn("export_ok", status["databases"]["alpha_kb"])

    def test_nothing_outside_an_export_is_ever_deleted(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        folder = self.exported().parent
        elsewhere = self.fx.root / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        (elsewhere / "notes.jsonl").write_text("keep me")

        def link(path):
            path.symlink_to(elsewhere)

        def stranger(path):
            path.mkdir(mode=0o700)
            (path / "thesis.txt").write_text("keep me")

        def folder_inside(path):
            (path / "notes.jsonl").mkdir(parents=True, mode=0o700)
            path.chmod(0o700)

        for name in (".alpha_kb.new", ".alpha_kb.old"):
            for plant in (link, stranger, folder_inside):
                with self.subTest(name=name, plant=plant.__name__):
                    plant(folder / name)
                    before = sorted(p.name for p in (folder / name).iterdir())
                    self.assertEqual(self.fx.run("run").returncode, 1)
                    self.assertIs(self.status()["databases"]["alpha_kb"]["export_ok"], False)
                    self.assertEqual(sorted(p.name for p in (folder / name).iterdir()), before)
                    self.assertEqual((elsewhere / "notes.jsonl").read_text(), "keep me")
                    if (folder / name).is_symlink():
                        (folder / name).unlink()
                    else:
                        for path in (folder / name).iterdir():
                            path.rmdir() if path.is_dir() else path.unlink()
                        (folder / name).rmdir()

    def test_an_export_folder_that_leads_elsewhere_is_refused(self):
        elsewhere = self.fx.root / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        export = self.fx.backup_dir / "export"
        export.symlink_to(elsewhere)
        self.assert_refused(self.fx.run("run"), "export is not a folder of its own")
        self.assertEqual((self.written(), list(elsewhere.iterdir())), (["export"], []))
        export.unlink()
        export.write_text("not a folder")
        self.assert_refused(self.fx.run("run"), "export is not a folder of its own")

    def names(self):
        return sorted(p.name for p in self.exported().parent.iterdir())

    def source_run(self, database="alpha_kb"):
        return json.loads((self.exported(database) / "manifest.json").read_text())["source_run"]

    def victim(self):
        """A folder outside the backup folder, with the names an export has."""
        folder = self.fx.root / "victim"
        folder.mkdir(mode=0o700)
        for name in FILES:
            (folder / name).write_text("keep me")
        return folder

    def assert_untouched(self, victim):
        self.assertEqual({p.name: p.read_text() for p in victim.iterdir()},
                         dict.fromkeys(FILES, "keep me"))

    def test_a_link_where_the_export_folder_should_be_is_refused(self):
        victim = self.victim()
        (self.fx.backup_dir / "export").mkdir(mode=0o700)
        self.exported().symlink_to(victim)
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1, done.stderr)
        databases = self.status()["databases"]
        self.assertEqual((databases["alpha_kb"]["ok"], databases["alpha_kb"]["export_ok"]), (True, False))
        self.assertIn("alpha_kb is not a folder of its own", databases["alpha_kb"]["export_error"])
        self.assertIs(databases["beta_kb"]["export_ok"], True)
        self.assert_untouched(victim)

        empty = self.fx.root / "empty"
        empty.mkdir(mode=0o700)
        for target in (victim, empty):
            with self.subTest(target=target.name):
                out = self.fx.root / ("to-" + target.name)
                out.symlink_to(target)
                done = self.export(out=out)
                self.assertEqual(done.returncode, 2, done.stdout)
                self.assertTrue(out.is_symlink())
        self.assert_untouched(victim)
        self.assertEqual(list(empty.iterdir()), [])

    def test_a_link_inside_an_export_is_removed_as_a_link(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        victim = self.victim()
        for name, target in (("notes.jsonl", victim / "notes.jsonl"), ("to-a-folder", victim)):
            with self.subTest(name=name):
                link = self.exported() / name
                link.unlink(missing_ok=True)
                link.symlink_to(target)
                done = self.fx.run("run")
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(sorted(p.name for p in self.exported().iterdir()), FILES)
                self.assertFalse(any(p.is_symlink() for p in self.exported().iterdir()))
                self.assertEqual(len(self.lines(self.exported() / "notes.jsonl")), 2)
                self.assertEqual(self.names(), ["alpha_kb", "beta_kb"])
                self.assert_untouched(victim)

    def test_a_folder_swapped_after_the_check_is_not_followed(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        victim = self.victim()
        aside, moved = self.exported().parent / ".alpha_kb.old", self.fx.root / "moved"
        tool = load_tool()
        real = os.unlink

        def swap_first(path, *args, **folders):
            # The old export is open, checked and listed; its first file goes now.
            if aside.is_dir() and not moved.exists():
                aside.rename(moved)
                aside.symlink_to(victim)
            return real(path, *args, **folders)

        with mock.patch.object(tool.os, "unlink", swap_first):
            done = self.run_here(tool)
        self.assertTrue(moved.exists(), "the hook never ran")
        self.assert_untouched(victim)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIs(self.status()["databases"]["alpha_kb"]["export_ok"], False)
        self.assertEqual(self.source_run(), self.status()["run"])    # the new one is whole and in place
        self.assertTrue(aside.is_symlink())

    def test_a_stop_during_the_swap_ends_the_run(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        real = os.rename
        # The stop lands just after the old export went aside, then just after
        # the new one came in.
        for moved, new_one_stays in (("alpha_kb", False), (".alpha_kb.new", True)):
            with self.subTest(moved=moved):
                before = self.source_run()
                tool = load_tool()

                def stop(source, target, **folders):
                    real(source, target, **folders)
                    if os.path.basename(source) == moved:
                        raise KeyboardInterrupt

                with mock.patch.object(tool.os, "rename", stop):
                    done = self.run_here(tool)
                self.assertEqual(done.returncode, 1)
                status = self.status()
                self.assertEqual((status["ok"], status["error"]), (False, "stopped before it finished"))
                self.assertEqual(list(status["databases"]), ["alpha_kb"])     # no work after a stop
                self.assertEqual(self.source_run(), status["run"] if new_one_stays else before)
                self.assertEqual(self.names(), ["alpha_kb", "beta_kb"])

    def test_a_stranded_export_is_back_before_the_first_dump(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        folder = self.exported().parent
        before = self.source_run()
        self.exported().rename(folder / ".alpha_kb.old")
        (folder / ".alpha_kb.new").mkdir(mode=0o700)
        (folder / ".alpha_kb.new" / "notes.jsonl").write_text("half")
        # Not an export, so it stays, and it must not stop the run.
        (folder / ".thesis.old").mkdir(mode=0o700)
        (folder / ".thesis.old" / "thesis.txt").write_text("keep me")
        self.fx.plan("alpha_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertIs(self.status()["databases"]["alpha_kb"]["ok"], False)
        self.assertEqual(self.names(), [".thesis.old", "alpha_kb", "beta_kb"])
        self.assertEqual(self.source_run(), before)
        self.assertEqual((folder / ".thesis.old" / "thesis.txt").read_text(), "keep me")

    def test_the_last_good_export_outlives_a_stray_in_its_place(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        aside = self.exported().parent / ".alpha_kb.old"
        self.exported().rename(aside)
        self.exported().write_text("in the way")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertIs(self.status()["databases"]["alpha_kb"]["export_ok"], False)
        self.assertEqual(sorted(p.name for p in aside.iterdir()), FILES)
        self.assertEqual(self.exported().read_text(), "in the way")

    def test_export_refuses_a_backup_disk_that_is_not_there(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        missing = str(self.fx.root / "missing")
        for env, text in (({"HADES_BACKUP_DIR": missing}, f"the backup folder {missing} does not exist"),
                          ({"HADES_BACKUP_REQUIRE_MOUNT": "1"}, "is not a mount point")):
            with self.subTest(text=text):
                done = self.export(out=self.fx.root / "out", env=env)
                self.assertEqual(done.returncode, 2, done.stdout)
                self.assertIn(text, self.fx.data(done)["refused"])
                self.assertFalse((self.fx.root / "out").exists())

    def test_a_loop_of_links_is_refused(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        loop = self.fx.root / "loop"
        loop.symlink_to(loop)
        for out, text in ((loop, "loop is not a folder of its own"), (loop / "out", "loop is a link")):
            with self.subTest(out=out.name):
                done = self.export(out=out)
                self.assertEqual(done.returncode, 2, done.stdout)
                self.assertIn(text, self.fx.data(done)["refused"])
                self.assertIn("name the real folder", self.fx.data(done)["refused"])

    def test_a_failed_export_says_what_it_did_to_the_out_folder(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.cut("notes")
        out = self.fx.root / "mine"
        out.mkdir()
        out.chmod(0o755)
        done = self.export(out=out)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertEqual((list(out.iterdir()), stat.S_IMODE(out.stat().st_mode)), ([], 0o700))
        self.assertIn(f"{out} is still empty, and its mode is now 0700", done.stderr)

    def test_the_good_export_aside_outlives_one_without_a_manifest(self):
        folder = self.fx.backup_dir / "export"
        aside = folder / ".alpha_kb.old"
        for stray in (None, "notes.jsonl", "manifest.json"):
            with self.subTest(stray=stray):
                self.fx.plan("alpha_kb", "ok")
                self.assertEqual(self.fx.run("run").returncode, 0)
                before = self.source_run()
                self.exported().rename(aside)
                self.exported().mkdir(mode=0o700)
                if stray == "manifest.json":        # a link is no manifest
                    (self.exported() / stray).symlink_to(aside / stray)
                elif stray:
                    (self.exported() / stray).write_text("half")
                # The dump fails, so no new export can hide the loss.
                self.fx.plan("alpha_kb", "fail")
                self.assertEqual(self.fx.run("run").returncode, 1)
                self.assertEqual(sorted(p.name for p in self.exported().iterdir()), FILES)
                self.assertEqual((self.source_run(), self.names()), (before, ["alpha_kb", "beta_kb"]))

    def test_an_out_folder_is_closed_before_it_is_trusted(self):
        # In a folder that others could write, a file may arrive after the first look.
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        cfg = tool.load_config(self.fx.env)
        out = self.fx.root / "shared"
        out.mkdir()
        out.chmod(0o777)
        real = os.fchmod

        def file_arrives(handle, mode):
            (out / "theirs.jsonl").write_text("keep me")
            return real(handle, mode)

        with mock.patch.object(tool.os, "fchmod", file_arrives), \
                self.assertRaisesRegex(tool.Refused, "is not empty"):
            tool.claim_out_folder(cfg, out)
        self.assertEqual((out / "theirs.jsonl").read_text(), "keep me")


class TrustTest(BackupTest):
    """What root must not do in, or through, a folder that somebody else can change."""

    def move_backups(self, mode):
        """The backup folder inside a folder of that mode."""
        parent = self.fx.root / "parent"
        parent.mkdir(exist_ok=True)
        parent.chmod(mode)
        inner = parent / "backups"
        inner.mkdir(exist_ok=True)
        inner.chmod(0o700)
        return parent, inner, {"HADES_BACKUP_DIR": str(inner)}

    def opened(self, path):
        handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, handle)
        return handle

    def test_a_parent_others_can_write_is_refused(self):
        for mode in (0o777, 0o720, 0o702):
            with self.subTest(mode=oct(mode)):
                parent, inner, env = self.move_backups(mode)
                self.assert_refused(self.fx.run("run", env=env), f"{parent} can be written by others")
                self.assertEqual((list(inner.iterdir()), self.fx.calls()), ([], []))

        self.assertEqual(self.fx.run("run").returncode, 0)
        shared = self.fx.root / "shared"
        (shared / "mine").mkdir(parents=True)
        # Directly in a sticky folder is refused too: the export is renamed there.
        for mode, out in ((0o777, shared / "out"), (0o777, shared / "mine" / "out"),
                          (0o1777, shared / "out")):
            with self.subTest(mode=oct(mode), out=out):
                shared.chmod(mode)
                done = self.fx.run("export", "--database", "alpha_kb", "--out", str(out))
                self.assertEqual(done.returncode, 2, done.stdout)
                refused = self.fx.data(done)["refused"]
                self.assertIn(f"{shared} can be written by others", refused)
                self.assertIn("name a folder inside a folder that only you can write", refused)
                self.assertFalse(out.exists())

    @unittest.skipIf(os.geteuid() == 0, "needs a folder on the path that is not root's")
    def test_a_sticky_parent_is_allowed_when_the_folder_is_ours(self):
        _, inner, env = self.move_backups(0o1777)
        done = self.fx.run("run", env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        tool = load_tool()
        with tool.open_checked(inner) as (path, handle):
            self.assertEqual(path, inner.resolve())
            self.assertTrue(os.path.samestat(os.fstat(handle), inner.stat()))
        places = [*reversed(inner.resolve().parents), inner.resolve()]
        first = next(p for p in places if p.stat().st_uid != 0)
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1), \
                self.assertRaisesRegex(tool.Refused, f"{first} is not owned by"):
            with tool.open_checked(inner):
                self.fail("a folder of another user was opened")

    def test_a_link_on_the_way_is_refused(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        dumps = len(self.dumps())
        real = self.fx.root / "real"
        (real / "backups").mkdir(parents=True)
        for folder in (real, real / "backups"):
            folder.chmod(0o700)
        closed, shared = self.fx.root / "closed", self.fx.root / "shared"
        for folder, mode in ((closed, 0o700), (shared, 0o777)):
            folder.mkdir()
            folder.chmod(mode)
            (folder / "link").symlink_to(real)
            (folder / "last").symlink_to(real / "backups")
        # In the shared folder anybody can point the link at another place.
        for folder, text in ((closed, "is a link; name the real folder"),
                             (shared, f"{shared} can be written by others")):
            for way in (folder / "link" / "backups", folder / "last"):
                with self.subTest(way=way):
                    done = self.fx.run("run", env={"HADES_BACKUP_DIR": str(way)})
                    self.assertEqual(done.returncode, 2, done.stdout)
                    self.assertIn(text, self.fx.data(done)["refused"])
                    done = self.fx.run("export", "--database", "alpha_kb", "--out", str(way / "out"))
                    self.assertEqual(done.returncode, 2, done.stdout)
                    self.assertIn(text, self.fx.data(done)["refused"])
        self.assertEqual(sorted(real.rglob("*")), [real / "backups"])
        self.assertEqual(len(self.dumps()), dumps)
        done = self.fx.run("run", env={"HADES_BACKUP_DIR": str(closed / "link" / "backups")})
        self.assertIn(f"{closed / 'link'} is a link", self.fx.data(done)["refused"])

    def test_only_a_private_folder_of_our_own_is_worked_in(self):
        tool = load_tool()
        root = self.opened(self.fx.root)
        box = self.fx.root / "box"
        box.mkdir(mode=0o700)
        with tool.open_folder(root, "box") as handle:
            self.assertTrue(os.path.samestat(os.fstat(handle), box.stat()))
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1), \
                self.assertRaisesRegex(tool.FolderError, "box is not owned by"):
            with tool.open_folder(root, "box"):
                self.fail("a folder of another user was opened")
        for mode in (0o750, 0o701):
            box.chmod(mode)
            with self.assertRaisesRegex(tool.FolderError, "box is open to others"):
                with tool.open_folder(root, "box"):
                    self.fail("an open folder was opened")
        (self.fx.root / "link").symlink_to(box)
        for name in ("link", "tool_version", "box/../box", "..", ".", ""):
            with self.subTest(name=name), self.assertRaises(tool.FolderError):
                with tool.open_folder(root, name):
                    self.fail("it was opened")

    @unittest.skipIf(os.geteuid() == 0, "needs to run as a user other than root")
    def test_a_backup_folder_of_root_is_refused_for_another_user(self):
        # The folders above may be root's. The backup folder must be our own.
        tool = load_tool()
        real, ours = os.fstat, self.fx.backup_dir.stat()

        def owned_by_root(handle):
            info = real(handle)
            if os.path.samestat(info, ours):
                info = os.stat_result([*info[:4], 0, *info[5:]])
            return info

        with mock.patch.object(tool.os, "fstat", owned_by_root):
            done = self.run_here(tool)
        self.assert_refused(done, "must be owned by the user running this script")
        self.assertEqual(self.written(), [])

    def test_runs_and_export_must_be_private(self):
        for name in ("runs", "export", "unfinished-restores"):
            folder = self.fx.backup_dir / name
            folder.mkdir()
            folder.chmod(0o770)
            self.assert_refused(self.fx.run("run"), f"{name} is open to others")
            folder.rmdir()

    def test_removing_a_backup_does_not_follow_a_link(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        victim = self.fx.root / "victim"
        (victim / "dump").mkdir(parents=True, mode=0o700)
        victim.chmod(0o700)
        for name in ("manifest.json", "dump/data"):
            (victim / name).write_text("keep me")
        alpha, beta = self.fx.latest("alpha_kb"), self.fx.latest("beta_kb")
        run = self.opened(alpha.parent)

        (alpha.parent / "linked_kb").symlink_to(victim)
        with self.assertRaisesRegex(tool.FolderError, "linked_kb is not a folder of its own"):
            tool.remove_tree(run, "linked_kb")
        (alpha / "dump" / "file-link").symlink_to(victim / "manifest.json")
        (alpha / "dump" / "folder-link").symlink_to(victim)
        tool.remove_tree(run, "alpha_kb")
        self.assertFalse(alpha.exists())
        tool.remove_tree(run, "beta_kb")
        self.assertFalse(beta.exists())
        self.assertEqual([(victim / n).read_text() for n in ("manifest.json", "dump/data")], ["keep me"] * 2)
        for name in ("..", ".", "", "../" + alpha.parent.name):
            with self.subTest(name=name), self.assertRaises(tool.FolderError):
                tool.remove_tree(run, name)
        with mock.patch.object(tool.os, "geteuid", return_value=os.geteuid() + 1), \
                self.assertRaisesRegex(tool.FolderError, "not owned"):
            tool.remove_tree(self.opened(self.fx.root), "victim")
        self.assertTrue((victim / "dump" / "data").exists())

    def test_a_folder_of_another_user_inside_a_backup_stops_its_removal(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        alpha = self.fx.latest("alpha_kb")
        before = sorted(p.name for p in (alpha / "dump").iterdir())
        me = os.geteuid()
        # Asked once for the backup folder, then once for its dump folder.
        with mock.patch.object(tool.os, "geteuid", side_effect=[me, me + 1]), \
                self.assertRaisesRegex(tool.FolderError, "dump is not owned by"):
            tool.remove_tree(self.opened(alpha.parent), "alpha_kb")
        self.assertEqual(sorted(p.name for p in (alpha / "dump").iterdir()), before)

    def test_a_tree_that_is_too_deep_is_not_a_crash(self):
        tool = load_tool()
        deep = self.fx.root / "deep"
        deep.joinpath(*["d"] * 100).mkdir(parents=True)
        limit = sys.getrecursionlimit()
        # A low limit instead of a thousand folders, which shutil could not clear up.
        sys.setrecursionlimit(len(inspect.stack()) + 60)
        try:
            with self.assertRaisesRegex(tool.FolderError, "too deep"):
                tool.remove_tree(self.opened(self.fx.root), "deep")
        finally:
            sys.setrecursionlimit(limit)

    def test_a_backup_swapped_during_its_removal_is_not_followed(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        real = os.unlink
        # The backup folder itself, then the dump folder inside one.
        for database, inner in (("alpha_kb", ""), ("beta_kb", "dump")):
            with self.subTest(database=database):
                backup = self.fx.latest(database)
                swapped, moved = backup / inner, self.fx.root / ("moved-" + database)
                victim = self.fx.root / ("victim-" + database)
                victim.mkdir(mode=0o700)
                names = [p.name for p in swapped.iterdir() if p.is_file()]
                for name in names:
                    (victim / name).write_text("keep me")

                def swap_first(path, *args, **folders):
                    if not moved.exists() and not (inner and path == "manifest.json"):
                        swapped.rename(moved)
                        swapped.symlink_to(victim)
                    return real(path, *args, **folders)

                with mock.patch.object(tool.os, "unlink", swap_first), self.assertRaises(OSError):
                    tool.remove_tree(self.opened(backup.parent), database)
                self.assertTrue(moved.exists(), "the hook never ran")
                self.assertEqual({p.name: p.read_text() for p in victim.iterdir()},
                                 dict.fromkeys(names, "keep me"))

    def test_a_removal_cut_short_does_not_leave_a_good_backup(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        alpha = self.fx.latest("alpha_kb")
        real, real_scandir, gone = os.unlink, os.scandir, []

        def folders_first(folder):
            # The order of a listing is up to the file system. This is the bad one.
            return contextlib.nullcontext(sorted(real_scandir(folder), key=lambda e: e.is_file()))

        def stop(path, *args, **folders):
            if gone:
                raise KeyboardInterrupt
            gone.append(path)
            return real(path, *args, **folders)

        with mock.patch.object(tool.os, "unlink", stop), \
                mock.patch.object(tool.os, "scandir", folders_first), self.assertRaises(KeyboardInterrupt):
            tool.remove_tree(self.opened(alpha.parent), "alpha_kb")
        found = {b.database: b.ok for b in tool.backups(tool.load_config(self.fx.env))}
        self.assertEqual(found, {"alpha_kb": False, "beta_kb": True})

    def test_a_new_file_is_never_an_old_one(self):
        tool = load_tool()
        victim = self.fx.root / "victim"
        victim.write_text("keep me")
        (self.fx.backup_dir / "there").write_text("keep me")
        (self.fx.backup_dir / "link").symlink_to(victim)
        (self.fx.backup_dir / "dangling").symlink_to(self.fx.root / "absent")
        folder = self.opened(self.fx.backup_dir)
        for name in ("there", "link", "dangling"):
            with self.subTest(name=name), self.assertRaises(FileExistsError):
                tool.create_file(folder, name, iter([b"new"]))
        with self.assertRaises(tool.FolderError):
            tool.create_file(folder, "../new", iter([b"new"]))
        self.assertEqual((victim.read_text(), (self.fx.backup_dir / "there").read_text()), ("keep me",) * 2)
        self.assertFalse((self.fx.root / "absent").exists())

    def test_a_private_file_is_written_through_the_folder(self):
        tool = load_tool()
        victim = self.fx.root / "victim"
        victim.write_text("keep me")
        path = self.fx.backup_dir / "secret"
        path.symlink_to(victim)
        (self.fx.backup_dir / ".secret.tmp").symlink_to(victim)
        folder = self.opened(self.fx.backup_dir)
        old = os.umask(0)
        try:
            with tool.private_file(folder, "secret", b"one"):
                self.assertTrue(path.is_symlink())      # not in place before the caller is done
                temp = (self.fx.backup_dir / ".secret.tmp").lstat()
                self.assertEqual((stat.S_IFMT(temp.st_mode), stat.S_IMODE(temp.st_mode)), (stat.S_IFREG, 0o600))
        finally:
            os.umask(old)
        self.assertFalse(path.is_symlink())
        self.assertEqual((path.read_bytes(), stat.S_IMODE(path.stat().st_mode)), (b"one", 0o600))
        self.assertEqual(victim.read_text(), "keep me")

        with self.assertRaisesRegex(OSError, "a fake fault"), tool.private_file(folder, "secret", b"two"):
            raise OSError("a fake fault")
        self.assertEqual(self.written(), ["secret"])    # now: the next call would clear a leftover
        with mock.patch.object(tool.os, "fsync", side_effect=OSError("a fake fault")), \
                self.assertRaisesRegex(OSError, "a fake fault"), tool.private_file(folder, "secret", b"two"):
            self.fail("the file was not on disk yet")
        with mock.patch.object(tool.os, "replace", side_effect=OSError("a fake fault")), \
                self.assertRaisesRegex(OSError, "a fake fault"), tool.private_file(folder, "secret", b"two"):
            pass
        self.assertEqual((path.read_bytes(), self.written()), (b"one", ["secret"]))
        # The leftover it would clear for this "name" is somebody's y.tmp.
        (self.fx.backup_dir / ".x").mkdir()
        (self.fx.backup_dir / "y.tmp").write_text("keep me")
        with self.assertRaises(tool.FolderError), tool.private_file(folder, "x/../y", b"two"):
            self.fail("a path was taken for a name")
        self.assertEqual((self.fx.backup_dir / "y.tmp").read_text(), "keep me")

    def test_a_private_file_says_which_state_a_failure_leaves(self):
        # Task 4 sets an account's password in the body. After it, the file must
        # be the new one, or the error must say which one it is.
        tool = load_tool()
        folder, path = self.opened(self.fx.backup_dir), self.fx.backup_dir / "secret"
        with tool.private_file(folder, "secret", b"one"):
            pass
        with self.assertRaisesRegex(OSError, "secret was not changed.*a fake fault"), \
                mock.patch.object(tool.os, "replace", side_effect=OSError("a fake fault")), \
                tool.private_file(folder, "secret", b"two"):
            pass
        self.assertEqual((path.read_bytes(), self.written()), (b"one", ["secret"]))
        # The first init-account: there is no old file to speak of.
        with self.assertRaisesRegex(OSError, "first was not changed.*a fake fault"), \
                mock.patch.object(tool.os, "replace", side_effect=OSError("a fake fault")), \
                tool.private_file(folder, "first", b"one"):
            pass
        self.assertEqual(self.written(), ["secret"])

        real = os.fsync

        def no_folder(handle):
            if stat.S_ISDIR(os.fstat(handle).st_mode):
                raise OSError("a fake fault")
            real(handle)

        with self.assertRaisesRegex(OSError, "secret is the new file.*a fake fault"), \
                mock.patch.object(tool.os, "fsync", no_folder), tool.private_file(folder, "secret", b"two"):
            pass
        self.assertEqual((path.read_bytes(), self.written()), (b"two", ["secret"]))

        # A stop just before the move, and just after it.
        real_replace = os.replace
        for data, moved_first in ((b"three", False), (b"four", True)):
            calls = []

            def stop(*args, **folders):
                calls.append(args)
                if len(calls) > 1 or moved_first:
                    real_replace(*args, **folders)
                if len(calls) == 1:
                    raise KeyboardInterrupt

            with self.subTest(data=data), self.assertRaises(KeyboardInterrupt), \
                    mock.patch.object(tool.os, "replace", stop), tool.private_file(folder, "secret", data):
                pass
            self.assertEqual((path.read_bytes(), self.written()), (data, ["secret"]))

    def test_a_json_file_does_not_go_into_a_folder_others_can_write(self):
        # An OSError, not a refusal: by now the run has done its work.
        tool = load_tool()
        self.fx.backup_dir.chmod(0o770)
        with self.assertRaisesRegex(OSError, "can be written by others"):
            tool.write_json(self.fx.backup_dir / "status.json", {})
        self.assertEqual(self.written(), [])

    def test_every_change_goes_through_an_open_folder(self):
        """No create, rename or removal by path, and no open that follows a link."""
        tool = load_tool()
        seen = set()

        def watched(name, real):
            def call(*args, **options):
                if args[0] == os.devnull:       # subprocess, for the tool's stdin
                    return real(*args, **options)
                if name != "open" or args[1] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR):
                    seen.add(name)
                    folders = [v for k, v in options.items() if k.endswith("dir_fd")]
                    self.assertTrue(folders and None not in folders, (name, args))
                    self.assertEqual(len(folders), 2 if name in ("rename", "replace") else 1)
                if name == "open" and args[0] not in (self.fx.password_file, Path("/nonexistent")):
                    self.assertTrue(args[1] & os.O_NOFOLLOW and args[1] & os.O_CLOEXEC, args)
                return real(*args, **options)
            return call

        def by_handle(name, real):
            def call(target, *args, **options):
                seen.add(name)
                self.assertIsInstance(target, int, (name, target))      # never a path
                return real(target, *args, **options)
            return call

        (self.fx.root / "out").mkdir()      # one that exists, so that its mode is set
        # Something for each way of pruning.
        self.add_backup("alpha_kb", datetime.now(timezone.utc) - timedelta(days=1), ok=False)
        self.add_backup("beta_kb", datetime.now(timezone.utc) - timedelta(days=1))
        for age in (90, 91):
            self.add_backup("dropped_kb", datetime.now(timezone.utc) - timedelta(days=age))
        names = ("open", "mkdir", "rename", "replace", "unlink", "rmdir")
        with contextlib.ExitStack() as stack:
            for name in names:
                stack.enter_context(mock.patch.object(tool.os, name, watched(name, getattr(os, name))))
            for name in ("chmod", "fchmod", "chown", "truncate"):
                stack.enter_context(mock.patch.object(tool.os, name, by_handle(name, getattr(os, name))))
            for args in (["run"], ["run"],
                         ["export", "--database", "alpha_kb", "--out", str(self.fx.root / "out")]):
                done = self.run_here(tool, *args)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(seen, {*names, "fchmod"})

    def test_no_descriptor_is_left_open(self):
        def opened():
            # Files and folders only: the fake server's sockets come and go.
            found = []
            for entry in os.listdir("/proc/self/fd"):
                with contextlib.suppress(FileNotFoundError):
                    found.append(os.readlink(f"/proc/self/fd/{entry}"))
            return sorted(p for p in found if p.startswith("/") and not p.startswith("/proc/"))

        tool = load_tool()
        before = opened()
        self.assertEqual(self.run_here(tool).returncode, 0)
        folder = self.fx.backup_dir / "export"
        (folder / ".alpha_kb.new").mkdir(mode=0o700)
        (folder / ".alpha_kb.new" / "thesis.txt").write_text("keep me")
        (folder / ".beta_kb.old").symlink_to(self.fx.root)
        self.assertEqual(self.run_here(tool).returncode, 1)
        (self.fx.root / "full").mkdir()
        (self.fx.root / "full" / "file").write_text("mine")
        for out in ("full", "bin/arangodump", "absent/out"):
            args = ("export", "--database", "alpha_kb", "--out", str(self.fx.root / out))
            self.assertEqual(self.run_here(tool, *args).returncode, 2)
        self.fx.env.update(self.move_backups(0o777)[2])
        self.assertEqual(self.run_here(tool).returncode, 2)
        self.assertEqual(opened(), before)


SUNDAY = datetime(2026, 12, 27, 3, 15, tzinfo=timezone.utc)


def night(tool, database, when, ok=True):
    run = when.strftime("%Y%m%dT%H%M%SZ")
    return tool.Backup(run, database, Path("/none") / run / database, ok, when)


class PlanTest(unittest.TestCase):
    """The pruning rules on their own. Nothing is deleted here."""

    def kept(self, nights, gone):
        return sorted(b.finished.date().isoformat() for b in nights if b not in gone)

    def test_seven_days_and_four_weeks_are_kept(self):
        tool = load_tool()
        nights = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n)) for n in range(40)]
        gone = tool.plan_prune(nights, {"alpha_kb"}, SUNDAY + timedelta(hours=1), 7, 4, 30)
        self.assertEqual(self.kept(nights, gone), [
            "2026-12-06", "2026-12-13", "2026-12-20", "2026-12-21", "2026-12-22",
            "2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27"])

    def test_failed_nights_do_not_cost_the_newest_good_backup(self):
        tool = load_tool()
        good = night(tool, "alpha_kb", SUNDAY - timedelta(days=20))
        failed = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n), ok=False) for n in range(10)]
        gone = tool.plan_prune([good, *failed], {"alpha_kb"}, SUNDAY, 7, 4, 30)
        self.assertNotIn(good, gone)
        self.assertEqual(sorted(b.finished for b in gone), sorted(b.finished for b in failed[1:]))

    def test_a_database_that_is_gone_keeps_its_older_backups_for_thirty_days(self):
        tool = load_tool()
        older, last = (night(tool, "dropped_kb", SUNDAY - timedelta(days=days)) for days in (30, 29))
        for items in ([older, last], [last, older]):
            self.assertEqual(tool.plan_prune(items, set(), SUNDAY, 7, 4, 30), [])
            self.assertEqual(tool.plan_prune(items, set(), SUNDAY + timedelta(days=2), 7, 4, 30), [older])
            # The same age is nothing to a database that exists.
            self.assertEqual(tool.plan_prune(items, {"dropped_kb"}, SUNDAY + timedelta(days=2), 7, 4, 30), [])

    def test_the_newest_good_backup_of_a_gone_database_stays_at_any_age(self):
        tool = load_tool()
        nights = [night(tool, "dropped_kb", SUNDAY - timedelta(days=n)) for n in range(3)]
        for days in (31, 400, 4000):
            for gone_days in (30, 0):
                self.assertEqual(
                    tool.plan_prune(nights, {"alpha_kb"}, SUNDAY + timedelta(days=days), 7, 4, gone_days), nights[1:])

    def test_a_failed_backup_does_not_make_a_gone_database_look_recent(self):
        tool = load_tool()
        older, good = (night(tool, "dropped_kb", SUNDAY - timedelta(days=days)) for days in (32, 31))
        failed, other = (night(tool, name, SUNDAY - timedelta(days=days), ok=ok)
                         for name, days, ok in (("dropped_kb", 1, False), ("alpha_kb", 0, True)))
        self.assertEqual(tool.plan_prune([older, good, failed, other], {"alpha_kb"}, SUNDAY, 7, 4, 30),
                         [older, failed])

    def test_failed_nights_use_up_no_slot(self):
        tool = load_tool()
        good = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n)) for n in range(10, 13)]
        failed = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n), ok=False) for n in range(10)]
        gone = tool.plan_prune([*good, *failed], {"alpha_kb"}, SUNDAY, 3, 0, 30)
        self.assertEqual([b for b in gone if b.ok], [])

    def test_of_two_backups_on_one_date_the_newer_is_kept(self):
        tool = load_tool()
        early, late = night(tool, "alpha_kb", SUNDAY), night(tool, "alpha_kb", SUNDAY + timedelta(hours=9))
        for items in ([early, late], [late, early]):
            self.assertEqual(tool.plan_prune(items, {"alpha_kb"}, SUNDAY + timedelta(days=1), 7, 4, 30), [early])

    def test_the_newest_good_backup_stays_when_nothing_else_is_to_be_kept(self):
        tool = load_tool()
        nights = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n)) for n in range(3)]
        for existing in ({"alpha_kb"}, set()):
            self.assertEqual(tool.plan_prune(nights, existing, SUNDAY, 0, 0, 30), nights[1:])

    def test_a_backup_from_a_clock_that_ran_ahead_takes_no_slot(self):
        tool = load_tool()
        ahead = night(tool, "alpha_kb", SUNDAY + timedelta(days=1500))
        nights = [night(tool, "alpha_kb", SUNDAY - timedelta(days=n)) for n in range(3)]
        # Counted as the newest, it would have tonight's real backup deleted.
        self.assertEqual(tool.plan_prune([ahead, *nights], {"alpha_kb"}, SUNDAY, 1, 1, 30), nights[1:])

    def test_a_backup_that_could_not_be_read_is_never_deleted(self):
        tool = load_tool()
        unread = tool.Backup("20261201T031500Z", "dropped_kb", Path("/none/x"), False, None)
        old = night(tool, "dropped_kb", SUNDAY - timedelta(days=90))
        self.assertEqual(tool.plan_prune([old, unread, night(tool, "alpha_kb", SUNDAY)], {"alpha_kb"},
                                         SUNDAY, 7, 4, 30), [])

    def test_each_database_has_slots_of_its_own(self):
        tool = load_tool()
        old = night(tool, "alpha_kb", SUNDAY - timedelta(days=60))
        others = [night(tool, "beta_kb", SUNDAY - timedelta(days=n)) for n in range(2)]
        self.assertEqual(tool.plan_prune([old, *others], {"alpha_kb", "beta_kb"}, SUNDAY, 2, 1, 30), [])

    def test_a_week_that_spans_two_years_is_one_week(self):
        tool = load_tool()
        nights = [night(tool, "alpha_kb", datetime(*day, 3, tzinfo=timezone.utc))
                  for day in ((2026, 12, 20), (2026, 12, 27), (2026, 12, 31), (2027, 1, 1))]
        gone = tool.plan_prune(nights, {"alpha_kb"}, datetime(2027, 1, 2, tzinfo=timezone.utc), 0, 2, 30)
        self.assertEqual(self.kept(nights, gone), ["2026-12-27", "2027-01-01"])


class PruneTest(BackupTest):
    """A run deletes what the plan names, as root, and says what it could not."""

    def setUp(self):
        super().setUp()
        self.today = datetime.now(timezone.utc).replace(microsecond=0)

    def ago(self, days):
        return self.today - timedelta(days=days)

    def runs(self):
        return sorted(p.name for p in (self.fx.backup_dir / "runs").iterdir())

    def test_a_run_prunes_the_half_written_folder_of_an_older_run(self):
        self.fx.plan("beta_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertEqual(len(list(self.fx.backup_dir.glob("runs/*/beta_kb.partial"))), 1)
        self.fx.plan("beta_kb", "ok")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(list(self.fx.backup_dir.glob("runs/*/*.partial")), [])
        tool = load_tool()
        good = {b.database for b in tool.backups(tool.load_config(self.fx.env)) if b.ok}
        self.assertEqual(good, {"alpha_kb", "beta_kb"})
        self.assertGreaterEqual(self.run_record()["pruned"], 1)
        self.assertEqual(self.run_record()["prune_errors"], [])

    def test_a_failed_folder_of_this_run_stays_for_a_look(self):
        # The later id is from a clock that ran ahead; it is still an older run.
        self.add_backup("beta_kb", self.ago(-400))
        self.fx.plan("beta_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertTrue((self.fx.backup_dir / "runs" / self.status()["run"] / "beta_kb.partial").is_dir())

    def test_a_run_deletes_old_backups_and_the_run_folders_they_leave_empty(self):
        for days in range(1, 61):
            self.add_backup("alpha_kb", self.ago(days))
        shared = self.add_backup("beta_kb", self.ago(60))       # its only good one so far
        self.fx.plan("beta_kb", "fail")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1)
        self.assertEqual(self.status()["prune_errors"], [])
        self.assertTrue((shared / "manifest.json").exists())
        kept = len(list(self.fx.backup_dir.glob("runs/*/alpha_kb")))
        # Seven days, and the two or three weekly ones that are not among them.
        self.assertIn(kept, (9, 10))
        self.assertEqual(self.status()["pruned"], 61 - kept)
        self.assertEqual(len(self.runs()), kept + 1)            # and the one that beta_kb still needs

    def test_the_newest_run_folder_stays_when_it_is_empty(self):
        self.fx = self.fixture({})
        self.assertEqual(self.fx.run("run").returncode, 0)
        first = self.status()["run"]
        self.assertEqual(self.runs(), [first])
        # Refused after the lock: no newer run took its place, so it stays.
        self.assertEqual(self.fx.run("run", env={"HADES_BACKUP_MIN_FREE_GIB": "999999"}).returncode, 2)
        self.assertEqual(self.runs(), [first])
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertNotEqual(self.status()["run"], first)
        self.assertEqual(self.runs(), [self.status()["run"]])

    def test_pruning_does_not_follow_a_link(self):
        victim = self.fx.root / "victim"
        for inner in ("backup/dump", "run/alpha_kb.partial/dump"):
            (victim / inner).mkdir(parents=True, mode=0o700)
            (victim / inner / "data").write_text("keep me")
        # Both would be deleted if they were what their names say.
        old = self.add_backup("alpha_kb", self.ago(80)).parent
        shutil.rmtree(old / "alpha_kb")
        (old / "alpha_kb.partial").symlink_to(victim / "backup")
        other = old.parent / "20260101T031500Z"
        other.symlink_to(victim / "run")
        done = self.fx.run("run")
        for inner in ("backup/dump", "run/alpha_kb.partial/dump"):
            self.assertEqual((victim / inner / "data").read_text(), "keep me")
        self.assertTrue((old / "alpha_kb.partial").is_symlink() and other.is_symlink())
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertFalse(json.loads(done.stdout)["success"])
        for record in (self.status(), self.run_record()):
            self.assertIs(record["ok"], False)
            self.assertEqual(len(record["prune_errors"]), 2, record["prune_errors"])
            self.assertIn(f"runs/{other.name}", record["prune_errors"][0])
            self.assertIn(f"runs/{old.name}", record["prune_errors"][1])
            self.assertIn("alpha_kb.partial", record["prune_errors"][1])
            self.assertTrue(all(d["ok"] and d["export_ok"] for d in record["databases"].values()))

    def test_a_backup_replaced_by_a_link_after_the_plan_is_not_followed(self):
        victim = self.fx.root / "victim"
        victim.mkdir(mode=0o700)
        (victim / "data").write_text("keep me")
        self.add_backup("beta_kb", self.ago(1))
        doomed = self.add_backup("dropped_kb", self.ago(90))
        self.add_backup("dropped_kb", self.ago(80))
        tool = load_tool()
        real = tool.plan_prune

        def swap(*args):
            plan = real(*args)
            self.assertEqual([b.path for b in plan], [doomed])
            shutil.rmtree(doomed)
            doomed.symlink_to(victim)
            return plan

        with mock.patch.object(tool, "plan_prune", swap):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        self.assertEqual((victim / "data").read_text(), "keep me")
        self.assertIn("not a folder of its own", self.status()["prune_errors"][0])

    def test_a_failed_deletion_fails_the_run_and_the_rest_goes_on(self):
        self.add_backup("beta_kb", self.ago(1))
        first, second, _ = (self.add_backup("dropped_kb", self.ago(days)) for days in (91, 90, 89))
        tool = load_tool()
        real = tool.remove_tree

        def stuck(parent, name, *depth):
            if name == "dropped_kb" and first.exists() and os.path.samestat(os.fstat(parent), first.parent.stat()):
                raise OSError(errno.EIO, "a fake fault")
            return real(parent, name, *depth)

        with mock.patch.object(tool, "remove_tree", stuck):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        self.assertEqual((first.exists(), second.exists()), (True, False))
        for record in (self.status(), self.run_record(), self.fx.data(done)):
            self.assertEqual((record["ok"], record["pruned"]), (False, 1))
            self.assertEqual(len(record["prune_errors"]), 1)
            self.assertIn(f"runs/{first.parent.name}/dropped_kb: ", record["prune_errors"][0])
            self.assertIn("a fake fault", record["prune_errors"][0])
            self.assertNotIn("error", record)       # the run did finish
        self.assertIn("a fake fault", done.stderr)

    def test_a_runs_folder_that_cannot_be_listed_fails_only_the_pruning(self):
        tool = load_tool()
        with mock.patch.object(tool, "backups", side_effect=OSError(errno.EIO, "a fake fault")):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        status = self.status()
        self.assertEqual(len(status["prune_errors"]), 1, status["prune_errors"])
        self.assertTrue(all(d["ok"] and d["export_ok"] for d in status["databases"].values()))

    def test_a_manifest_that_cannot_be_read_is_reported_and_its_backup_stays(self):
        folder = self.add_backup("alpha_kb", self.ago(90))
        (folder / "manifest.json").unlink()
        (folder / "manifest.json").mkdir()      # a read error, also for root
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1)
        self.assertTrue((folder / "dump" / "data").exists())
        self.assertIn(f"runs/{folder.parent.name}/alpha_kb: ", self.status()["prune_errors"][0])
        # No manifest at all is a removal that was cut short, and that one goes.
        (folder / "manifest.json").rmdir()
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertFalse(folder.parent.exists())

    def damage(self, folder, **change):
        """Break the manifest of a finished backup: all of it, or the named values."""
        if change:
            self.change(folder / "manifest.json", **change)
        else:
            (folder / "manifest.json").write_text('{"database": "al')

    def assert_kept_and_told(self, done, *folders):
        self.assertEqual(done.returncode, 1, done.stderr)
        for record in (self.status(), self.run_record()):
            self.assertIs(record["ok"], False)
            self.assertEqual([text.partition(": ")[0] for text in record["prune_errors"]],
                             sorted(f"runs/{f.parent.name}/{f.name}" for f in folders))
        for folder in folders:
            self.assertEqual((folder / "dump" / "data").read_text(), "data")

    def test_the_only_backup_stays_when_its_manifest_is_damaged_and_the_dump_fails(self):
        folder = self.add_backup("alpha_kb", self.ago(1))
        self.damage(folder)
        self.fx.plan("alpha_kb", "fail")
        self.assert_kept_and_told(self.fx.run("run"), folder)
        self.assert_kept_and_told(self.fx.run("run"), folder)       # each night, until a person looks

    def test_a_gone_database_keeps_a_backup_whose_manifest_is_damaged(self):
        last = self.add_backup("dropped_kb", self.ago(90))
        self.damage(last)
        self.assert_kept_and_told(self.fx.run("run"), last)
        # Nor does an older good one go: the damaged one may be the newest.
        older = self.add_backup("dropped_kb", self.ago(95))
        self.assert_kept_and_told(self.fx.run("run"), last)
        self.assertTrue(older.exists())

    def test_a_backup_without_a_usable_time_stays(self):
        when = self.ago(90)
        text = when.strftime("%Y-%m-%dT%H:%M:%S")
        no_z = self.add_backup("alpha_kb", when)
        self.damage(no_z, finished=text)
        self.assert_kept_and_told(self.fx.run("run"), no_z)
        folders = [no_z]
        for days, finished in enumerate((None, 5, "", text + "+00:00", "2026-1-1T3:1:5Z"), 91):
            folders.append(self.add_backup("dropped_kb", self.ago(days)))
            self.damage(folders[-1], finished=finished)
        self.assert_kept_and_told(self.fx.run("run"), *folders)

    def test_a_backup_whose_manifest_names_another_database_stays(self):
        folders = []
        for days, name in enumerate(("other_kb", "alpha", "", None, 5), 90):
            folders.append(self.add_backup("dropped_kb", self.ago(days)))
            self.damage(folders[-1], database=name)
        self.assert_kept_and_told(self.fx.run("run"), *folders)

    def test_a_manifest_damaged_during_its_own_run_is_told(self):
        tool = load_tool()
        real = tool.try_export

        def damage_after(cfg, database, run):
            result = real(cfg, database, run)
            if database == "alpha_kb":
                self.damage(run / database)
            return result

        with mock.patch.object(tool, "try_export", damage_after):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 1)
        self.assertIn("/alpha_kb: ", self.status()["prune_errors"][0])
        self.assertTrue((self.fx.backup_dir / "runs" / self.status()["run"] / "alpha_kb" / "dump").exists())

    def test_what_was_never_finished_or_half_removed_still_goes(self):
        half_removed = self.add_backup("alpha_kb", self.ago(1))
        (half_removed / "manifest.json").unlink()
        plain, damaged, unread = (self.add_backup("alpha_kb", self.ago(days), ok=False) for days in (2, 3, 4))
        self.damage(damaged)
        (unread / "manifest.json").mkdir()
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([f for f in (half_removed, plain, damaged, unread) if f.exists()], [])
        self.assertEqual((self.status()["pruned"], self.status()["prune_errors"]), (4, []))

    def test_names_that_look_alike_are_kept_apart(self):
        self.fx = self.fixture({"alpha_kb": BETA, "x": BETA})
        gone = [self.add_backup(name, self.ago(90)) for name in ("alpha", "x.partial", "a.b")]
        last = [self.add_backup(name, self.ago(85)) for name in ("alpha", "x.partial", "a.b")]
        half = self.add_backup("x", self.ago(90), ok=False)
        self.assertEqual((gone[1].name, half.name), ("x%2Epartial", "x.partial"))
        stay = [self.add_backup(name, self.ago(80)) for name in ("alpha_kb", "x")]
        exports = self.fx.backup_dir / "export"
        exports.mkdir(mode=0o700)
        for folder in (*gone, *stay):
            (exports / folder.name).mkdir(mode=0o700)
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([f for f in (*gone, half) if f.exists()], [])
        self.assertEqual([f for f in (*stay, *last) if not f.exists()], [])
        self.assertEqual(self.status()["pruned"], 4)
        self.assertEqual(sorted(self.status()["gone"]), ["a.b", "alpha", "x.partial"])
        self.assertEqual(sorted(p.name for p in exports.iterdir()), ["a%2Eb", "alpha", "alpha_kb", "x", "x%2Epartial"])

    def test_a_full_disk_is_cleared_by_the_next_run(self):
        self.fx.plan("beta_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.fx.plan("beta_kb", "ok")
        # What a killed run leaves of an export takes room as well.
        unfinished = self.fx.backup_dir / "export" / ".alpha_kb.new"
        unfinished.mkdir(mode=0o700)
        (unfinished / "notes.jsonl").write_text("{}\n")
        tool = load_tool()
        readings = []

        def usage(path):
            left = [*self.fx.backup_dir.glob("runs/*/*.partial"), *self.fx.backup_dir.glob("export/.*")]
            readings.append(len(left))
            return mock.Mock(free=0 if left else 2 * 1024 ** 3)

        self.fx.env["HADES_BACKUP_MIN_FREE_GIB"] = "1"
        with mock.patch.object(tool.shutil, "disk_usage", usage):
            done = self.run_here(tool)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(readings, [0])
        self.assertIs(self.status()["ok"], True)
        self.assertGreaterEqual(self.status()["pruned"], 1)

    def gone_database(self):
        """beta_kb is backed up and exported, and dropped. Its good backups are 31 and 40 days old."""
        self.assertEqual(self.fx.run("run").returncode, 0)
        shutil.rmtree(self.fx.latest("beta_kb"))
        databases = self.fx.databases()
        del databases["beta_kb"]
        self.fx.write_state("databases.json", databases)
        export = self.fx.backup_dir / "export"
        for name in (".beta_kb.old", ".beta_kb.new"):
            (export / name).mkdir(mode=0o700)
        return [self.add_backup("beta_kb", self.ago(days)) for days in (31, 40)], export

    def assert_last_copies_stay(self, exports, **newest):
        """Each named database that is gone still has its newest good backup and its export."""
        gone = {name: json.loads((folder / "manifest.json").read_text())["finished"]
                for name, folder in newest.items()}
        for name in newest:
            self.assertTrue((exports / name / "manifest.json").exists(), name)
        # A person is told of them each time, by run and by check.
        self.assertEqual(self.status()["gone"], gone)
        checked = self.fx.run("check")
        self.assertEqual(self.fx.data(checked)["gone"], gone)
        for name, finished in gone.items():
            self.assertIn(f"{name!r} is not on this server", checked.stderr)
            self.assertIn(finished, checked.stderr)
        return checked

    def test_a_gone_database_keeps_its_newest_backup_and_its_export(self):
        (newest, older), exports = self.gone_database()
        for _ in range(2):
            done = self.fx.run("run")
            self.assertEqual(done.returncode, 0, done.stderr)       # it is news, not a failure
            self.assertIn("'beta_kb' is not on this server", done.stderr)
            self.assertEqual((newest.exists(), older.exists()), (True, False))
            self.assertEqual(self.assert_last_copies_stay(exports, beta_kb=newest).returncode, 0)
        # However long it takes until a person comes.
        ancient = self.add_backup("beta_kb", self.ago(3000))
        shutil.rmtree(newest)
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertEqual(self.assert_last_copies_stay(exports, beta_kb=ancient).returncode, 0)

    def test_a_damaged_last_copy_does_not_cost_the_older_ones(self):
        for harm in ("missing", "changed", "no list"):
            with self.subTest(harm=harm):
                self.fx = self.fixture()
                (newest, older), _ = self.gone_database()
                if harm == "missing":
                    (newest / "dump" / "data").unlink()
                elif harm == "changed":
                    (newest / "dump" / "data").write_text("dat4")
                else:
                    self.change(newest / "manifest.json", files={})
                for _ in range(2):
                    self.assertEqual(self.fx.run("run").returncode, 1)
                    self.assertEqual((newest.exists(), older.exists()), (True, True))
                    [error] = self.status()["prune_errors"]
                    self.assertIn(f"runs/{newest.parent.name}/beta_kb: ", error)
                # A person looked, and took the damaged one away.
                shutil.rmtree(newest)
                self.assertEqual(self.fx.run("run").returncode, 0)
                self.assertTrue(older.exists())

    def test_a_whole_middle_backup_does_not_stand_in_for_a_damaged_newest_one(self):
        # The weekly slots keep the middle one too, and it is whole. The rule still
        # looks at the newest alone: nothing older goes until a person has looked.
        self.gone_database()
        shutil.rmtree(self.fx.backup_dir / "runs" / self.ago(31).strftime("%Y%m%dT%H%M%SZ"))
        shutil.rmtree(self.fx.backup_dir / "runs" / self.ago(40).strftime("%Y%m%dT%H%M%SZ"))
        newest, middle, oldest = (self.add_backup("beta_kb", self.ago(days)) for days in (2, 9, 16))
        (newest / "dump" / "data").write_text("dat4")
        env = {"HADES_BACKUP_KEEP_DAILY": "1", "HADES_BACKUP_KEEP_WEEKLY": "2"}
        for _ in range(2):
            done = self.fx.run("run", env=env)
            self.assertEqual(done.returncode, 1)
            self.assertEqual([b.exists() for b in (newest, middle, oldest)], [True] * 3)
            [error] = self.status()["prune_errors"]
            self.assertIn(f"runs/{newest.parent.name}/beta_kb: ", error)
            self.assertIn("'beta_kb': all its older backups stay, because the newest one is damaged", done.stderr)
        # Whole again: the slots count as before, and a damaged middle one has no say.
        (newest / "dump" / "data").write_text("data")
        (middle / "dump" / "data").write_text("dat4")
        self.assertEqual(self.fx.run("run", env=env).returncode, 0)
        self.assertEqual([b.exists() for b in (newest, middle, oldest)], [True, True, False])

    def test_what_is_new_is_on_disk_before_what_is_old_is_deleted(self):
        # A folder's own sync says nothing of its name in the folder above.
        (old, _), _ = self.gone_database()
        shutil.rmtree(self.fx.backup_dir / "export")
        tool, synced, seen = load_tool(), {}, []
        real_sync, real_remove = os.fsync, tool.remove_tree

        def sync(handle):
            real_sync(handle)
            if stat.S_ISDIR(os.fstat(handle).st_mode):
                synced[os.fstat(handle).st_ino] = set(os.listdir(handle))

        def remove(*args):
            top, runs = self.fx.backup_dir, self.fx.backup_dir / "runs"
            seen.append((synced.get(top.stat().st_ino, set()) >= {"runs", "export"},
                         self.runs()[-1] in synced.get(runs.stat().st_ino, set())))
            real_remove(*args)

        with mock.patch.object(tool.os, "fsync", sync), mock.patch.object(tool, "remove_tree", remove):
            self.assertEqual(self.run_here(tool).returncode, 0)
        self.assertTrue(old.exists())
        self.assertTrue(seen)
        self.assertEqual(set(seen), {(True, True)})

    def test_a_first_run_syncs_each_folder_it_makes(self):
        tool, synced = load_tool(), []
        real = os.fsync

        def sync(handle):
            real(handle)
            synced.append(os.fstat(handle).st_ino)

        with self.fx.in_process():
            cfg = tool.load_config(self.fx.env)
            with mock.patch.object(tool.os, "fsync", sync):
                run, _ = tool.make_run_folder(cfg)
        self.assertEqual(synced, [self.fx.backup_dir.stat().st_ino, run.parent.stat().st_ino])

    def test_a_new_export_is_on_disk_before_a_killed_runs_old_one_goes(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        exports = self.fx.backup_dir / "export"
        shutil.copytree(exports / "alpha_kb", exports / ".alpha_kb.old")     # killed after the two renames
        tool, events = load_tool(), []
        real_sync, real_unlink = os.fsync, os.unlink

        def sync(handle):
            real_sync(handle)
            events.append(os.fstat(handle).st_ino == exports.stat().st_ino)

        def unlink(*args, **more):
            self.assertIn(True, events, "deleted before the swap was on disk")
            real_unlink(*args, **more)

        with self.fx.in_process():
            cfg = tool.load_config(self.fx.env)
            with mock.patch.object(tool.os, "fsync", sync), mock.patch.object(tool.os, "unlink", unlink):
                tool.settle_exports(cfg)
        self.assertEqual(sorted(p.name for p in exports.iterdir()), ["alpha_kb", "beta_kb"])

    def test_what_a_person_removed_is_no_longer_told(self):
        backups, exports = self.gone_database()
        for folder in (*backups, exports / "beta_kb"):
            shutil.rmtree(folder)
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertEqual(self.assert_last_copies_stay(exports).returncode, 0)

    def lost_host(self, databases):
        """Two databases with backups 35 and 45 days old and an export, on a server that has others."""
        self.assertEqual(self.fx.run("run").returncode, 0)
        for name in ("alpha_kb", "beta_kb"):
            shutil.rmtree(self.fx.latest(name))
        self.fx.write_state("databases.json", databases)
        return ({name: [self.add_backup(name, self.ago(days)) for days in (35, 45)] for name in ("alpha_kb", "beta_kb")},
                self.fx.backup_dir / "export")

    def test_a_new_database_on_a_new_host_costs_no_last_copy(self):
        old, exports = self.lost_host({"new_kb": BETA})
        newest = {name: folders[0] for name, folders in old.items()}
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertEqual([f for folders in old.values() for f in folders if not f.exists()], [])
        self.assertEqual(self.assert_last_copies_stay(exports, **newest).returncode, 1)
        # From the second night new_kb has an earlier backup, and the guard lets go.
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertEqual([[f.exists() for f in folders] for folders in old.values()], [[True, False]] * 2)
        self.assertEqual(self.assert_last_copies_stay(exports, **newest).returncode, 0)

    def test_a_failed_restore_on_a_new_host_costs_no_last_copy(self):
        old, exports = self.gone_database()
        alpha = self.fx.latest("alpha_kb")      # whole, so that a restore starts to load it
        self.fx.write_state("databases.json", {})
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertEqual([f for f in (alpha, *old) if not f.exists()], [])
        self.fx.plan("alpha_kb", "fail")
        restored = self.fx.run("restore", "--database", "alpha_kb", "--as", "alpha_kb",
                               "--root-password-file", str(self.fx.root_password_file))
        self.assertEqual(restored.returncode, 1, restored.stdout)
        for _ in range(2):
            self.assertEqual(self.fx.run("run").returncode, 1)      # for the mark of alpha_kb
            self.assertEqual([f.exists() for f in (alpha, *old)], [True, True, False])
            self.assertTrue((exports / "alpha_kb" / "manifest.json").exists())
            self.assert_last_copies_stay(exports, beta_kb=old[0])

    def test_an_old_name_made_again_on_an_empty_server_costs_no_last_copy(self):
        old, exports = self.lost_host({"alpha_kb": {"collections": {}, "graphs": []}})
        for _ in range(2):
            self.assertEqual(self.fx.run("run").returncode, 0)
            self.assertEqual(self.assert_last_copies_stay(exports, beta_kb=old["beta_kb"][0]).returncode, 0)

    def test_a_run_that_was_stopped_does_not_hide_that_every_database_is_gone(self):
        self.lost_host({"new_kb": BETA})
        tool = load_tool()
        # Stopped after new_kb has a backup, and before the pruning looks.
        with mock.patch.object(tool, "prune_old", side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_here(tool).returncode, 1)
        self.assertIsNone(self.run_record()["all_gone"])
        done = self.fx.run("check")
        self.assertEqual((done.returncode, self.fx.data(done)["all_gone"]), (1, True))

    def test_the_check_does_not_fail_for_good_when_few_backups_are_kept(self):
        # Then each run deletes the backup before its own, and the kept ones of the
        # database that is gone are all that is left from earlier runs.
        self.gone_database()
        self.fx.env.update(HADES_BACKUP_KEEP_DAILY="0", HADES_BACKUP_KEEP_WEEKLY="0")
        for _ in range(2):
            self.assertEqual(self.fx.run("run").returncode, 0)
            self.assertIs(self.status()["all_gone"], False)
            done = self.fx.run("check")
            self.assertEqual((done.returncode, self.fx.data(done)["all_gone"]), (0, False), done.stderr)

    def assert_none_deleted(self, folders, export):
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1, done.stdout)
        [error] = self.status()["prune_errors"]
        self.assertIn("none of the databases that have a backup is on this server", error)
        self.assertEqual(self.status()["pruned"], 0)
        self.assertEqual([p for p in folders if not p.exists()], [])
        self.assertTrue((export / "manifest.json").exists())
        data = self.fx.data(self.fx.run("check"))
        self.assertEqual((data["ok"], data["all_gone"]), (False, True))

    def test_a_server_that_knows_none_of_the_databases_deletes_nothing(self):
        for databases in ({}, {"new_kb": BETA}):
            with self.subTest(databases=list(databases)):
                self.fx = self.fixture()
                old, exports = self.gone_database()
                shutil.rmtree(self.fx.latest("alpha_kb"))
                old += [self.add_backup("alpha_kb", self.ago(days)) for days in (35, 45)]
                self.fx.write_state("databases.json", databases)
                self.assert_none_deleted(old, exports / "beta_kb")

    def test_fresh_backups_do_not_hide_that_every_database_is_gone(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        kept = [self.fx.latest(name) for name in ("alpha_kb", "beta_kb")]
        self.fx.write_state("databases.json", {})
        done = self.fx.run("check")     # before any run has seen it
        self.assertEqual((done.returncode, self.fx.data(done)["all_gone"]), (1, True))
        self.assertIn("none of the databases that have a backup is on this server", done.stderr)
        self.assert_none_deleted(kept, self.fx.backup_dir / "export" / "alpha_kb")

    def test_one_known_database_is_enough_to_prune_the_others(self):
        (newest, older), _ = self.gone_database()       # alpha_kb is still there
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertEqual((newest.exists(), older.exists()), (True, False))
        self.assertIs(self.fx.data(self.fx.run("check"))["all_gone"], False)

    def test_an_export_without_a_good_backup_is_not_deleted(self):
        old, export = self.gone_database()
        for folder in old:
            (folder / "manifest.json").unlink()
        self.assertEqual(self.fx.run("run").returncode, 0)
        # Its backups were damaged, so this may be the last copy there is.
        self.assertTrue((export / "beta_kb" / "manifest.json").exists())
        # The same when the damaged one is still there for the second pruning.
        damaged = self.add_backup("beta_kb", self.ago(40), ok=False)
        tool = load_tool()
        with mock.patch.object(tool, "prune_failed"):
            self.assertEqual(self.run_here(tool).returncode, 0)
        self.assertFalse(damaged.exists())
        self.assertTrue((export / "beta_kb" / "manifest.json").exists())


class CheckTest(BackupTest):
    def check(self, *args, code=0):
        done = self.fx.run("check", *args)
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        self.assertEqual(json.loads(done.stdout)["success"], code == 0)
        return self.fx.data(done)

    def move_run(self, when):
        """Give the last run the id of another time."""
        old = self.fx.backup_dir / "runs" / self.status()["run"]
        return old.rename(old.with_name(when.strftime("%Y%m%dT%H%M%SZ")))

    def test_a_database_made_after_the_last_run_is_not_stale(self):
        self.fx.run("run")
        self.fx.add_database("gamma_kb", BETA)        # the fake server now lists a third database
        done = self.fx.run("check")
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(self.fx.data(done)["stale"], [])
        late = self.fx.run("check", "--max-age-hours", "0")
        self.assertEqual(late.returncode, 1)
        self.assertEqual(self.fx.data(late)["stale"], ["alpha_kb", "beta_kb", "gamma_kb"])

    def test_check_says_what_it_looked_at(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        (self.fx.backup_dir / "status.json").rename(self.fx.root / "status.json")    # it is not read
        run = json.loads((self.fx.root / "status.json").read_text())["run"]
        self.assertEqual(self.check(), {"ok": True, "checked": 2, "stale": [], "all_gone": False, "gone": {}, "newest_run": run,
                                        "last_run_ok": True, "max_age_hours": 36})
        self.assertEqual(self.check("--max-age-hours", "5")["max_age_hours"], 5)

    def test_check_names_a_database_with_no_fresh_backup(self):
        self.fx.run("run")
        self.date(self.fx.latest("beta_kb"), datetime.now(timezone.utc) - timedelta(days=3))
        self.assertEqual(self.check(code=1)["stale"], ["beta_kb"])

    def test_check_reports_a_failed_night_without_calling_it_stale(self):
        self.fx.run("run")
        self.fx.plan("beta_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        data = self.check()
        self.assertEqual((data["stale"], data["last_run_ok"]), ([], False))
        self.assertEqual(data["newest_run"], self.status()["run"])

    def test_a_database_that_never_had_a_good_backup_is_stale(self):
        self.fx.plan("beta_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertEqual(self.check(code=1)["stale"], ["beta_kb"])

    def test_check_fails_when_no_run_was_ever_made(self):
        self.assertEqual(self.fx.data(self.fx.run("check"))["newest_run"], None)
        data = self.check(code=1)
        self.assertEqual((data["newest_run"], data["last_run_ok"]), (None, None))
        # With no database nothing is stale, and it still has to fail.
        self.fx = self.fixture({})
        self.assertEqual(self.check(code=1)["stale"], [])

    def test_a_job_that_stopped_running_is_seen(self):
        self.fx.run("run")
        self.move_run(datetime.now(timezone.utc) - timedelta(days=3))
        self.fx.add_database("gamma_kb", BETA)
        self.assertEqual(self.check(code=1)["stale"], ["gamma_kb"])

    def test_check_cannot_reach_the_server(self):
        done = self.fx.run("check", env={"HADES_BACKUP_SOCKET": str(self.fx.root / "absent.sock")})
        self.assert_refused(done, "did not answer", "check")

    def test_check_refuses_a_disk_that_is_not_there(self):
        done = self.fx.run("check", env={"HADES_BACKUP_REQUIRE_MOUNT": "1"})
        self.assert_refused(done, "is not a mount point", "check")

    def test_a_backup_dated_in_the_future_is_not_fresh(self):
        self.fx.run("run")
        ahead = datetime.now(timezone.utc) + timedelta(days=900)
        self.date(self.fx.latest("beta_kb"), ahead)
        # Else one night with a wrong clock would silence this check for years.
        self.assertEqual(self.check(code=1)["stale"], ["beta_kb"])
        moved = self.move_run(ahead)
        self.assertIsNone(self.check(code=1)["newest_run"])
        self.assertTrue(moved.exists())

    def test_a_run_that_was_cut_off_excuses_no_database(self):
        self.fx.run("run")
        record = self.fx.backup_dir / "runs" / self.status()["run"] / "run.json"
        # Stopped before beta_kb: it is not in the record, and it is not new.
        self.change(record, ok=False, error="stopped before it finished",
                    databases={"alpha_kb": {"ok": True, "export_ok": True}})
        shutil.rmtree(self.fx.latest("beta_kb"))
        data = self.check(code=1)
        self.assertEqual((data["stale"], data["last_run_ok"]), (["beta_kb"], False))

    def test_a_run_that_left_no_record_is_the_newest_run(self):
        self.fx.run("run")
        self.move_run(datetime.now(timezone.utc) - timedelta(hours=20))
        self.assertIs(self.check()["last_run_ok"], True)
        killed = self.add_backup("alpha_kb", datetime.now(timezone.utc) - timedelta(hours=1), ok=False).parent
        self.fx.add_database("gamma_kb", BETA)
        # Fresh backups, so exit 0. But the last run did not end well.
        data = self.check()
        self.assertEqual((data["newest_run"], data["last_run_ok"], data["stale"]), (killed.name, False, []))
        for text in ("{", "[]", '{"databases": []}'):
            (killed / "run.json").write_text(text)
            data = self.check()
            self.assertEqual((data["newest_run"], data["last_run_ok"]), (killed.name, False), text)
        # From a clock that ran ahead: passed over, as a backup of that date is.
        (killed / "run.json").unlink()
        ahead = datetime.now(timezone.utc) + timedelta(days=900)
        killed.rename(killed.with_name(ahead.strftime("%Y%m%dT%H%M%SZ")))
        self.assertIs(self.check()["last_run_ok"], True)

    def test_a_first_run_that_left_no_record_fails_the_check(self):
        # No database, so nothing is stale: only the missing record can fail it.
        self.fx = self.fixture({})
        killed = self.add_backup("alpha_kb", datetime.now(timezone.utc) - timedelta(hours=1), ok=False).parent
        data = self.check(code=1)
        self.assertEqual((data["newest_run"], data["last_run_ok"], data["stale"]), (killed.name, False, []))

    def test_check_leaves_the_lock_alone(self):
        self.fx.run("run")
        with open(self.fx.backup_dir / ".lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.check()
        tool = load_tool()
        with mock.patch.object(tool, "hold_lock", side_effect=AssertionError), \
                mock.patch.object(tool.fcntl, "flock", side_effect=AssertionError):
            self.assertEqual(self.run_here(tool, "check").returncode, 0)

    def test_a_damaged_manifest_is_not_a_fresh_backup(self):
        self.fx.run("run")
        manifest = self.fx.latest("beta_kb") / "manifest.json"
        self.change(manifest, finished=json.loads(manifest.read_text())["finished"][:-1])
        self.assertEqual(self.check(code=1)["stale"], ["beta_kb"])

    def test_a_damaged_run_record_is_passed_over(self):
        self.fx.run("run")
        first = self.status()["run"]
        for number, text in enumerate(("{", "[]", '{"databases": []}', "[" * 100000)):
            folder = self.fx.backup_dir / "runs" / f"2026010{number + 1}T031500Z"
            folder.mkdir(mode=0o700)
            (folder / "run.json").write_text(text)
        (self.fx.backup_dir / "runs" / "20269999T999999Z").mkdir(mode=0o700)
        self.assertEqual(self.check()["newest_run"], first)
        (self.fx.backup_dir / "runs" / first / "run.json").write_text("{")
        data = self.check(code=1)       # no record at all is left
        self.assertEqual((data["newest_run"], data["last_run_ok"]), (first, False))

    def test_the_age_must_be_a_whole_number(self):
        for text in ("-1", "x", "1.5", "9" * 12):
            with self.subTest(text=text):
                done = self.fx.run("check", f"--max-age-hours={text}")
                self.assertEqual((done.returncode, done.stdout), (2, ""))
                self.assertIn("hades-backup check: error: the arguments could not be read", done.stderr)
        self.assertIn("whole number", self.fx.run("check", "--help").stdout)


class ArgumentTest(BackupTest):
    """A password typed in the wrong place must not come back on the screen or in a journal (s33)."""

    TYPED = "fake-typed-secret-7"

    def assert_not_shown(self, where, *args):
        done = self.fx.run(*args)
        self.assertEqual((done.returncode, done.stdout), (2, ""))
        self.assertFalse(self.TYPED in done.stderr, "what was typed is shown")
        self.assertIn(f"\n{where}: error: the arguments could not be read", done.stderr)
        self.assertTrue(done.stderr.startswith(f"usage: {where} [-h]"), done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertEqual((self.fx.requests(), self.fx.calls()), ([], []))

    def test_a_password_after_a_flag_that_does_not_exist_is_not_shown(self):
        for args in (["init-account"], ["restore", "--database", "alpha_kb", "--as", "alpha_check"]):
            for typed in (["--root-password", self.TYPED], [f"--root-password={self.TYPED}"], [self.TYPED]):
                with self.subTest(args=args, typed=len(typed)):
                    self.assert_not_shown("hades-backup " + args[0], *args, *typed)
                    self.assert_not_shown("hades-backup " + args[0], args[0], *typed, *args[1:])

    def test_no_subcommand_shows_what_does_not_fit(self):
        for args in (["check", "--max-age-hours", self.TYPED], ["check", f"--max-age-hours={self.TYPED}"],
                     ["run", self.TYPED], ["run", "--password", self.TYPED], ["list", f"--password={self.TYPED}"],
                     ["alert", "hades-backup.service", self.TYPED], ["verify", "--database"],
                     ["export", "--database", self.TYPED], ["restore", "--as", self.TYPED]):
            with self.subTest(command=args[0], count=len(args)):
                self.assert_not_shown("hades-backup " + args[0], *args)

    def assert_file_not_shown(self, typed, text, commands=("init-account", "restore")):
        """Refused for the file named with --root-password-file, whose name is not shown."""
        rest = {"init-account": [], "restore": ["--database", "alpha_kb", "--as", "alpha_check"]}
        for command in commands:
            with self.subTest(command=command, text=text):
                done = self.fx.run(command, *rest[command], "--root-password-file", str(typed))
                self.assertEqual(done.returncode, 2)
                self.assertFalse(self.TYPED in done.stdout + done.stderr, "what was typed is shown")
                refused = self.fx.data(done)["refused"]
                self.assertIn("the file named with --root-password-file", refused)
                self.assertIn(text, refused)
                self.assertEqual((self.fx.requests(), self.fx.calls()), ([], []))

    def test_a_password_in_the_place_of_its_file_is_not_shown(self):
        self.assert_file_not_shown(self.TYPED, "cannot be read: No such file or directory")
        self.assert_file_not_shown(f"{self.TYPED}/{self.TYPED}", "cannot be read: No such file or directory")
        self.assert_file_not_shown(self.TYPED * 20, "cannot be read: File name too long")

    def test_a_root_password_file_is_refused_without_its_name(self):
        path = self.fx.root / self.TYPED
        path.touch(mode=0o600)
        for raw, text in ((b"fake@root\n", "holds an @"), (b"fake root\n", "a space or a control character"),
                          (b"\n", "is empty"), (b"fake\xffroot\n", "is not UTF-8 text")):
            path.write_bytes(raw)
            self.assert_file_not_shown(path, text)
        path.write_text("fake-root\n")
        path.chmod(0o644)
        self.assert_file_not_shown(path, "its mode must be 0600")
        self.assert_file_not_shown(path / "x", "cannot be read: Not a directory")
        path.unlink()
        path.mkdir()
        self.assert_file_not_shown(path, "cannot be read: Is a directory")
        path.rmdir()
        path.symlink_to(path)
        self.assert_file_not_shown(path, "cannot be read: Too many levels of symbolic links")

    def test_the_root_password_file_as_the_new_password_file_is_not_shown(self):
        path = self.fx.root / self.TYPED
        path.touch(mode=0o600)
        path.write_text(self.fx.root_password)
        self.fx.env["HADES_BACKUP_PASSWORD_FILE"] = str(path)
        self.assert_file_not_shown(path, "HADES_BACKUP_PASSWORD_FILE", ["init-account"])

    def test_the_backup_password_file_is_still_named(self):
        # Its path comes from the settings.
        self.fx.password_file.chmod(0o644)
        self.assertIn(f"the password file {self.fx.password_file} is open to others",
                      self.fx.data(self.fx.run("run"))["refused"])

    def test_a_subcommand_that_does_not_exist_is_not_shown(self):
        for args in ([self.TYPED], ["--root-password", self.TYPED, "init-account"], []):
            with self.subTest(count=len(args)):
                self.assert_not_shown("hades-backup", *args)
        # Here the subcommand is found, and the unknown argument stands before it.
        self.assert_not_shown("hades-backup init-account", f"--root-password={self.TYPED}", "init-account")


class LookTest(BackupTest):
    """list and verify. Neither needs a login."""

    def setUp(self):
        super().setUp()
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.fx.password_file.unlink()
        self.seen = len(self.fx.requests())
        self.addCleanup(lambda: self.assertEqual(len(self.fx.requests()), self.seen))

    def verify(self, *args, code=0):
        done = self.fx.run("verify", "--database", "alpha_kb", *args)
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        return self.fx.data(done)

    def test_list_shows_each_kept_backup(self):
        done = self.fx.run("list")
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = self.fx.data(done)["backups"]
        self.assertEqual([row["database"] for row in rows], ["alpha_kb", "beta_kb"])
        manifest = json.loads((self.fx.latest("alpha_kb") / "manifest.json").read_text())
        self.assertEqual(rows[0], {
            "run": self.status()["run"], "database": "alpha_kb", "ok": True,
            "finished": manifest["finished"], "bytes": manifest["bytes"], "documents": 4,
            "collections": {"_analyzers": 0, "_graphs": 1, "links": 1, "notes": 2},
            "graphs": ["notes_graph"]})
        only = self.fx.data(self.fx.run("list", "--database", "beta_kb"))["backups"]
        self.assertEqual([row["database"] for row in only], ["beta_kb"])
        self.assertEqual(self.fx.data(self.fx.run("list", "--database", "absent_kb"))["backups"], [])

    def test_list_does_not_call_a_damaged_backup_good(self):
        when = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.add_backup("alpha_kb", when)               # a manifest without its facts
        self.add_backup("beta_kb", when, ok=False)
        unread = self.add_backup("gamma_kb", when) / "manifest.json"
        unread.unlink()
        unread.mkdir()
        done = self.fx.run("list")
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = self.fx.data(done)["backups"][:3]
        self.assertEqual([(r["database"], r["ok"], r["bytes"], r["collections"]) for r in rows],
                         [(name, False, None, None) for name in ("alpha_kb", "beta_kb", "gamma_kb")])
        self.assertIsNone(rows[2]["finished"])
        # Killed just before the last rename: its manifest is whole, it is not.
        good = self.fx.latest("beta_kb")
        good.rename(good.with_name("beta_kb.partial"))
        self.assertIs(self.fx.data(self.fx.run("list", "--database", "beta_kb"))["backups"][-1]["ok"], False)

    def test_a_backup_with_a_damaged_manifest_is_never_picked(self):
        run = self.status()["run"]
        older = self.add_backup("alpha_kb", datetime(2026, 1, 1, tzinfo=timezone.utc))
        manifest = self.fx.latest("alpha_kb") / "manifest.json"
        manifest.write_text(manifest.read_text()[:-20])
        rows = self.fx.data(self.fx.run("list", "--database", "alpha_kb"))["backups"]
        self.assertEqual(rows[-1], {"run": run, "database": "alpha_kb", "ok": False, "finished": None,
                                    "bytes": None, "documents": None, "collections": None, "graphs": None})
        tool = load_tool()
        cfg = tool.load_config(self.fx.env)
        self.assertEqual(tool.find_backup(cfg, "alpha_kb", None).path, older)
        for args in (["verify"], ["export", "--out", str(self.fx.root / "out")]):
            done = self.fx.run(*args, "--database", "alpha_kb", "--run", run)
            self.assertEqual(done.returncode, 2)
            self.assertIn("no good backup", self.fx.data(done)["refused"])

    def test_verify_finds_a_changed_file(self):
        data = self.verify()
        self.assertEqual((data["database"], data["run"]), ("alpha_kb", self.status()["run"]))
        self.assertEqual((data["changed"], data["missing"], data["extra"]), ([], [], []))
        self.assertGreater(data["files"], 5)
        path = next((self.fx.latest("alpha_kb") / "dump").glob("notes_*.data.json.gz"))
        raw = bytearray(path.read_bytes())
        raw[len(raw) // 2] ^= 1
        path.write_bytes(raw)
        data = self.verify(code=1)
        self.assertEqual(data["changed"], ["dump/" + path.name])
        self.assertEqual((data["missing"], data["extra"]), ([], []))

    def test_verify_finds_missing_extra_and_linked_files(self):
        dump = self.fx.latest("alpha_kb") / "dump"
        (dump / "dump.json").unlink()
        # A restore would load it, though no manifest vouches for it.
        (dump / "stray.data.json").write_text("{}")
        path = next(dump.glob("notes_*.data.json.gz"))
        shutil.move(path, self.fx.root / "moved")
        path.symlink_to(self.fx.root / "moved")
        (dump / "folder").symlink_to(self.fx.root)
        data = self.verify(code=1)
        self.assertEqual((data["missing"], data["extra"], data["changed"]),
                         (["dump/dump.json"], ["dump/folder", "dump/stray.data.json"], ["dump/" + path.name]))

    def test_verify_does_not_pass_a_manifest_that_lists_no_files(self):
        folder = self.add_backup("alpha_kb", datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.change(folder / "manifest.json", files={})
        done = self.fx.run("verify", "--database", "alpha_kb", "--run", "20260101T000000Z")
        self.assertEqual(done.returncode, 1)
        self.assertIn("lists no files", self.fx.data(done)["error"])

    def test_verify_takes_the_newest_good_backup_or_the_named_one(self):
        self.verify("--run", self.status()["run"])
        when = datetime.now(timezone.utc) + timedelta(days=900)
        ahead = self.add_backup("alpha_kb", when)
        # From a clock that ran ahead: not the newest, but it can be named.
        self.assertEqual(self.verify()["run"], self.status()["run"])
        self.assertEqual(self.verify("--run", ahead.parent.name)["run"], ahead.parent.name)
        for args in (("absent_kb",), ("alpha_kb", "--run", "20200101T000000Z")):
            done = self.fx.run("verify", "--database", *args)
            self.assertEqual(done.returncode, 2)
            self.assertIn("no good backup", self.fx.data(done)["refused"])


class AlertTest(BackupTest):
    UNIT = "hades-backup.service"

    def setUp(self):
        super().setUp()
        self.sent = self.fx.root / "sent"
        self.notify('import sys; open(sys.argv[1], "w").write(sys.stdin.read())', str(self.sent))

    def notify(self, source, *args):
        script = self.fx.root / "notify"
        script.write_text(f"#!{sys.executable}\n{source}\n")
        script.chmod(0o700)
        self.fx.env["HADES_BACKUP_NOTIFY"] = " ".join([str(script), *args])

    def alert(self, unit=UNIT, code=0):
        self.sent.unlink(missing_ok=True)
        done = self.fx.run("alert", unit)
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        return done

    def assert_check_tells_of_a_failed_run(self):
        done = self.fx.run("check")
        data = self.fx.data(done)
        self.assertEqual((done.returncode, data["stale"], data["last_run_ok"]), (0, [], False))

    def assert_refused_at_the_mount(self, command):
        done = self.fx.run(command, env={"HADES_BACKUP_REQUIRE_MOUNT": "1"})
        self.assertEqual(done.returncode, 2)
        self.assertIn("is not a mount point", self.fx.data(done)["refused"])

    def middle(self):
        """The one sentence that depends on the last run, from the line that was sent."""
        self.alert()
        line = self.sent.read_text()
        head, tail = f"HADES backup: {self.UNIT} failed. ", ' Run "hades-backup check" on the backend host.\n'
        self.assertTrue(line.startswith(head) and line.endswith(tail) and line.count("\n") == 1, line)
        return line[len(head):-len(tail)]

    def test_alert_sends_one_line_with_counts_and_no_names(self):
        self.fx.plan("beta_kb", "fail")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertEqual(self.middle(), f"Last run {self.status()['run']}: 1 of 2 databases failed.")
        line = self.sent.read_text()
        self.assertIn("hades-backup.service", line)
        self.assertNotIn("alpha_kb", line)
        self.assertNotIn("beta_kb", line)

    def test_a_failed_export_counts_as_a_failed_database(self):
        (self.fx.backup_dir / "export").mkdir(mode=0o700)
        (self.fx.backup_dir / "export" / "beta_kb").write_text("not a folder")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertIn(": 1 of 2 databases failed.", self.middle())
        self.assert_check_tells_of_a_failed_run()
        results = {"a": {"ok": True, "export_ok": False}, "b": {"ok": False, "export_ok": True},
                   "c": {"ok": False}, "d": {"ok": True, "export_ok": True}}
        (self.fx.backup_dir / "status.json").write_text(
            json.dumps({"run": self.status()["run"], "databases": results}))
        self.assertIn(": 3 of 4 databases failed.", self.middle())

    def test_a_failed_pruning_is_no_failed_database(self):
        self.add_backup("alpha_kb", datetime(2026, 1, 1, tzinfo=timezone.utc)).with_name("x").symlink_to("/none")
        self.assertEqual(self.fx.run("run").returncode, 1)
        status = self.status()
        self.assertEqual(self.middle(), f"Last run {status['run']}: 0 of 2 databases failed, "
                                        "and old backups could not be removed.")
        for text in ("alpha_kb", "'x'", *status["prune_errors"]):       # it may name a database or a path
            self.assertNotIn(text, self.sent.read_text())
        self.assert_check_tells_of_a_failed_run()
        status["databases"]["beta_kb"]["ok"] = False
        (self.fx.backup_dir / "status.json").write_text(json.dumps(status))
        self.assertIn(": 1 of 2 databases failed, and old backups could not be removed.", self.middle())

    def test_a_run_that_is_not_ok_never_reads_as_a_clean_one(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        good = self.status()
        self.assertEqual(self.middle(), f"Last run {good['run']}: 0 of 2 databases failed.")
        absent = {key: value for key, value in good.items() if key not in ("ok", "prune_errors")}
        for status in ({**good, "ok": False}, absent, {**good, "ok": "true"},
                       *({**good, "ok": False, "prune_errors": odd} for odd in (None, 5, "alpha_kb", {"alpha_kb": 1}))):
            with self.subTest(status=status):
                (self.fx.backup_dir / "status.json").write_text(json.dumps(status))
                self.assertEqual(self.middle(), f"Last run {good['run']} did not finish cleanly.")

    def test_alert_after_a_refusal_before_the_lock_counts_the_run_before(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        before = self.status()
        self.assert_refused_at_the_mount("run")
        # It may not write in a folder it refused. That the unit failed is in the line.
        self.assertEqual(self.status(), before)
        self.assertEqual(self.middle(), f"Last run {before['run']}: 0 of 2 databases failed.")
        self.assert_refused_at_the_mount("check")

    def test_alert_after_a_refused_run_says_so(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.fx.password_file.write_text("fake-wrong-password\n")
        self.assertEqual(self.fx.run("run").returncode, 2)
        self.assertEqual(self.middle(), "The last run was refused before it started.")
        self.assertNotIn("login", self.sent.read_text())

    def test_alert_after_a_run_that_did_not_finish_says_so(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        good = self.status()
        for change in ({"error": "the run did not finish", "databases": {}},
                       {"error": "stopped before it finished"}, {"error": "run.json could not be written"},
                       # Counts, or a pruning that failed, must not hide that it was cut off.
                       {"error": "stopped before it finished", "databases": {"alpha_kb": {"ok": False}}},
                       {"error": "stopped before it finished", "prune_errors": ["runs: a fake fault"]}):
            with self.subTest(change=change):
                (self.fx.backup_dir / "status.json").write_text(json.dumps({**good, "ok": False, **change}))
                self.assertEqual(self.middle(), f"Last run {good['run']} did not finish cleanly.")

    def test_alert_after_a_run_was_stopped_says_so(self):
        self.fx.plan("alpha_kb", "hang")
        with self.fx.start("run") as process:
            deadline = time.monotonic() + 30
            while not self.fx.running() and time.monotonic() < deadline:
                time.sleep(0.02)
            try:
                self.assertIn("did not finish cleanly.", self.middle())     # as a kill would leave it
            finally:
                process.send_signal(signal.SIGTERM)     # or a failure here would wait for the tool
                process.communicate(timeout=30)
        self.assertIn("did not finish cleanly.", self.middle())

    def test_alert_speaks_when_everything_else_is_gone(self):
        self.assertEqual(self.middle(), "No run is recorded.")
        self.fx.password_file.unlink()
        self.fx.backup_dir.rmdir()
        self.fx.env.update(HADES_BACKUP_SOCKET=str(self.fx.root / "absent.sock"), HADES_BACKUP_REQUIRE_MOUNT="1")
        self.assertEqual(self.middle(), "No run is recorded.")
        self.fx.backup_dir.write_text("not a folder")
        self.assertEqual(self.middle(), "The status file cannot be read.")
        self.assertEqual((self.fx.requests(), self.fx.calls()), ([], []))

    def test_no_status_file_can_stop_the_alert(self):
        path = self.fx.backup_dir / "status.json"
        run = '"run": "20261225T031500Z"'
        for text in ("", "{", "[]", "null", "{}", "[" * 100000, '{"run": 5}', "{%s}" % run,
                     "{%s, \"databases\": []}" % run, "{%s, \"databases\": {\"alpha_kb\": 1}}" % run,
                     '{"run": "alpha_kb leaks", "databases": {}}', '{"run": "20261225T031500Z\\n", "databases": {}}',
                     '{"run": ' + "9" * 5000 + "}"):
            with self.subTest(text=text[:60]):
                path.write_text(text)
                self.assertEqual(self.middle(), "The status file cannot be read.")
        path.write_bytes(b"\xff\xfe")
        self.assertEqual(self.middle(), "The status file cannot be read.")
        for make in (path.mkdir, lambda: os.mkfifo(path), lambda: path.symlink_to(path)):
            path.rmdir() if path.is_dir() else path.unlink()
            make()
            self.assertEqual(self.middle(), "The status file cannot be read.")

    def test_a_disk_that_hangs_does_not_hold_up_the_alert(self):
        """The read of the status never returns, and a kill does not end it either.

        That is a process in a disk wait. In a process of its own, because the
        alert has to end too, and with it the pipes of whoever started it.
        """
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        self.assertLessEqual(tool.STATUS_SECONDS, 10)
        driver = self.fx.root / "driver.py"
        driver.write_text(
            "import os, sys, time\n"
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "from backup_fakes import load_tool\n"
            "tool, real = load_tool(), os.open\n"
            "def hang(path, *args, **more):\n"
            "    if str(path).endswith('status.json'):\n"
            f"        with open({str(self.fx.root / 'pids')!r}, 'w') as out:\n"
            "            out.write(str(os.getpid()))\n"
            "        time.sleep(600)\n"
            "    return real(path, *args, **more)\n"
            "os.open, tool.STATUS_SECONDS = hang, 1\n"
            "if sys.argv[1] == 'deaf':\n"
            "    os.kill = lambda *args: None\n"
            "sys.exit(tool.main(['alert', sys.argv[2]]))\n")
        for kind, left in (("deaf", 1), ("killed", 0)):
            with self.subTest(kind=kind):
                self.sent.unlink(missing_ok=True)
                done = subprocess.run([sys.executable, str(driver), kind, self.UNIT], env=self.fx.env, text=True,
                                      stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
                self.assertEqual(done.returncode, 0, done.stderr)
                line = (f"HADES backup: {self.UNIT} failed. The status file could not be read in time. "
                        'Run "hades-backup check" on the backend host.\n')
                self.assertEqual((self.sent.read_text(), done.stderr), (line, line))
                deadline = time.monotonic() + 5
                while len(self.fx.running()) > left and time.monotonic() < deadline:
                    time.sleep(0.02)
                stuck = self.fx.running()
                self.assertEqual(len(stuck), left)
                for pid in stuck:
                    os.kill(pid, signal.SIGKILL)

    def test_a_status_reader_that_dies_does_not_silence_the_alert(self):
        tool = load_tool()
        with mock.patch.object(tool, "last_run_sentence", side_effect=KeyboardInterrupt):
            done = self.run_here(tool, "alert", self.UNIT)
        self.assertEqual(done.returncode, 0)
        self.assertIn(" failed. The status file cannot be read. ", self.sent.read_text())
        with mock.patch.object(tool.os, "fork", side_effect=OSError("a fake fault")):
            done = self.run_here(tool, "alert", self.UNIT)
        self.assertEqual(done.returncode, 0)
        self.assertIn(" failed. The status file cannot be read. ", self.sent.read_text())

    def test_a_wrong_setting_does_not_silence_the_alert(self):
        conf = self.fx.root / "backup.conf"
        conf.touch(mode=0o600)
        self.fx.env["HADES_BACKUP_CONF"] = str(conf)
        for line in ("HADES_BACKUP_KEEP_DAILY=many", "HADES_BACKUP_EXPORT_VECTORS=yes", "no equals sign"):
            with self.subTest(line=line):
                conf.write_text(line + "\n")
                self.assertEqual(self.fx.run("run").returncode, 2)      # this is what has to be told
                self.assertEqual(self.middle(), "No run is recorded.")

    def test_a_wrong_backup_folder_setting_reads_no_status(self):
        # Another folder's status would tell of runs that are not the ones that failed.
        self.fx.env["HADES_BACKUP_DIR"] = str(self.fx.root / "@HOME@")
        self.assertEqual(self.fx.run("run").returncode, 2)
        self.assertEqual(self.middle(), "The status file cannot be read.")      # and it was sent
        tool = load_tool()
        conf = self.fx.root / "backup.conf"
        conf.touch(mode=0o600)
        with contextlib.redirect_stderr(io.StringIO()):
            for value in ("relative", "", "/x/@HOME@"):
                conf.write_text(f"HADES_BACKUP_DIR={value}\nHADES_BACKUP_NOTIFY=/x/tell\n")
                cfg = tool.load_config({"HADES_BACKUP_CONF": str(conf)}, lenient=True)
                with mock.patch.object(tool.os, "open", side_effect=AssertionError):
                    self.assertEqual(tool.last_run_sentence(cfg), "The status file cannot be read.")
                self.assertEqual((cfg.dir_refused, cfg.notify), (True, "/x/tell"))

    def test_refused_settings_leave_the_line_and_run_no_command(self):
        conf = self.fx.root / "backup.conf"
        command = self.fx.env.pop("HADES_BACKUP_NOTIFY")
        conf.write_text(f"HADES_BACKUP_NOTIFY={command}\nfake-inside\n")
        self.fx.env["HADES_BACKUP_CONF"] = str(conf)
        conf.chmod(0o600)
        self.assertEqual(self.middle(), "No run is recorded.")      # the command does work
        conf.chmod(0o602)
        # A status that is there is not read: the refused file may have named another folder.
        self.assertEqual(self.fx.run("run", env={"HADES_BACKUP_CONF": "/nonexistent"}).returncode, 0)
        # systemd may have read the same file into the environment.
        for env in ({}, {"HADES_BACKUP_NOTIFY": command}):
            with self.subTest(env=env):
                self.fx.env.update(env)
                done = self.alert(code=2)
                self.assertFalse(self.sent.exists())
                refusal = f"the settings file {conf} can be written by others"
                self.assertEqual(done.stderr, f"HADES backup: {self.UNIT} failed. The status file cannot be read. "
                                 f'Run "hades-backup check" on the backend host.\nrefused: {refusal}\n')
                self.assertEqual(self.fx.data(done), {"refused": refusal})

    def test_alert_without_a_command_prints_the_line(self):
        del self.fx.env["HADES_BACKUP_NOTIFY"]
        done = self.alert()
        self.assertIn('HADES backup: hades-backup.service failed. No run is recorded. '
                      'Run "hades-backup check" on the backend host.\n', done.stderr)
        self.assertIs(self.fx.data(done)["sent"], False)

    def test_alert_fails_when_the_command_fails(self):
        self.notify('import sys; sys.exit("a fake fault")', "fake-token")
        for command, text in ((None, "exited 1"), (str(self.fx.root / "absent") + " fake-token", "cannot be started"),
                              ("'fake-token", "cannot be started"), ("''", "cannot be started")):
            with self.subTest(command=command):
                if command:
                    self.fx.env["HADES_BACKUP_NOTIFY"] = command
                done = self.alert(code=1)
                self.assertIn(text, self.fx.data(done)["error"])
                self.assertIn("HADES backup: ", done.stderr)        # the journal has it all the same
                self.assertNotIn("fake-token", done.stdout + done.stderr)
        self.notify("import sys; sys.exit(3)")
        self.assertIn("exited 3", self.fx.data(self.alert(code=1))["error"])

    def test_the_command_is_run_without_a_shell(self):
        self.notify("import json, os, sys; json.dump([sys.argv[1:], sorted(os.environ)], open(%r, 'w'))"
                    % str(self.sent), "'two words'", "$HOME", ";", "id")
        self.fx.env["ARANGO_ROOT_PASSWORD"] = "not-for-the-command"
        self.alert()
        argv, names = json.loads(self.sent.read_text())
        self.assertEqual(argv, ["two words", "$HOME", ";", "id"])
        self.assertNotIn("ARANGO_ROOT_PASSWORD", names)

    def test_a_command_that_hangs_is_stopped(self):
        pids = self.fx.root / "pids"
        self.notify("import os, subprocess, sys, time\n"
                    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
                    f"open({str(pids)!r}, 'w').write(f'{{os.getpid()}}\\n{{child.pid}}\\n')\n"
                    "time.sleep(600)", "fake-token")
        tool = load_tool()
        self.assertEqual(tool.NOTIFY_SECONDS, 60)
        with mock.patch.object(tool, "NOTIFY_SECONDS", 1):
            done = self.run_here(tool, "alert", self.UNIT)
        self.assertEqual(done.returncode, 1)
        self.assertIn("did not end within 1 seconds", self.fx.data(done)["error"])
        self.assertNotIn("fake-token", done.stdout + done.stderr)
        self.assertTrue(pids.exists())      # Fixture.close() checks that both are gone

    def test_an_odd_unit_name_is_refused(self):
        for unit in ("", "a b", "a\nb", "a\n", 'a"b', "a/b", "ä", "a" * 257):
            with self.subTest(unit=unit[:10]):
                self.assert_refused(self.alert(unit, code=2), "unit", "alert")
                self.assertFalse(self.sent.exists())
        for unit in ("hades-backup-alert@x.service", "a\\x2db:c_d", "a" * 256):
            self.alert(unit)
            self.assertIn(f" {unit} failed. ", self.sent.read_text())


class SegmentTest(unittest.TestCase):
    """A name in a request path: the rule of crates/hades-core/src/db/segment.rs (s37)."""

    class Recorder:
        """In the place of Arango: it keeps what would be sent, and opens nothing."""

        user = "root"

        def __init__(self):
            self.paths = []

        def request(self, method, path, body=None):
            self.paths.append(path)
            return 200, {"result": [{"name": "x&y %", "type": 2}] if path.endswith("collection") else "none",
                         "graphs": [], "indexes": [], "count": 0}

    def setUp(self):
        self.tool = load_tool()

    def test_a_name_that_cannot_be_a_segment_is_refused(self):
        for name, reason in (("", "it is empty"), (".", "it is a relative path segment"),
                             ("..", "it is a relative path segment"), ("a/b", "it holds '/'"), ("/", "it holds '/'"),
                             ("a\nb", "it holds a control character"), ("a\x00b", "it holds a control character"),
                             ("a\x1fb", "it holds a control character"), ("a\x7fb", "it holds a control character"),
                             ("a\ud800", "it is not UTF-8 text")):
            with self.subTest(name=name):
                with self.assertRaises(self.tool.Refused) as caught:
                    self.tool.path_segment("account", name)
                self.assertEqual(str(caught.exception),
                                 f"the account name {name!r} cannot be used in a request: {reason}")

    def test_every_other_name_is_encoded(self):
        for name, encoded in (("plain_Name-1", "plain_Name-1"), ("a b", "a%20b"), ("50%", "50%25"), ("%2F", "%252F"),
                              ("\u00e4", "%C3%A4"), ("a.b", "a.b"), (".a", ".a"), ("...", "..."), ("*", "%2A"),
                              ("a?b#c&d=e+f\\", "a%3Fb%23c%26d%3De%2Bf%5C")):
            with self.subTest(name=name):
                self.assertEqual(self.tool.path_segment("collection", name), encoded)

    def calls(self, root, new):
        """Each function that puts the name of the copy into a path."""
        manifest = {"collections": {"x&y %": {"type": 2, "documents": 0, "indexes": []}}, "graphs": []}
        return {"set": lambda: self.tool.set_grant(root, "someone", new, "none"),
                "confirm": lambda: self.tool.confirm_closed(root, new, ["someone"], []),
                "collections": lambda: self.tool.user_collections(root, new),
                "graphs": lambda: self.tool.named_graphs(root, new),
                "compare": lambda: self.tool.compare_copy(root, new, manifest)}

    def test_the_name_of_the_copy_is_encoded_in_every_path(self):
        copy, grant = "/_db/a%20b%25/_api/", "/_api/user/someone/database/a%20b%25"
        wanted = {"set": [grant], "confirm": [grant], "collections": [copy + "collection"],
                  "graphs": [copy + "gharial"],
                  "compare": [copy + "collection", copy + "collection/x%26y%20%25/count",
                              copy + "index?collection=x%26y%20%25", copy + "gharial"]}
        for name, paths in wanted.items():
            with self.subTest(call=name):
                root = self.Recorder()
                self.calls(root, "a b%")[name]()
                self.assertEqual(root.paths, paths)

    def test_a_copy_that_no_request_can_name_is_refused_before_anything_is_sent(self):
        for new in ("", ".", "..", "a/b", "a\nb"):
            root = self.Recorder()
            for name, call in self.calls(root, new).items():
                with self.subTest(new=new, call=name):
                    with self.assertRaisesRegex(self.tool.Refused, "the database name "):
                        call()
                    self.assertEqual(root.paths, [])

    def test_a_collection_that_no_request_can_name_is_never_asked_for(self):
        # check_backup() refuses it long before. The path has the rule all the same.
        root = self.Recorder()
        manifest = {"collections": {"..": {"type": 2, "documents": 0, "indexes": []}}, "graphs": []}
        with self.assertRaisesRegex(self.tool.Refused, "the collection name '..' "):
            self.tool.compare_copy(root, "copy", manifest)
        self.assertEqual(root.paths, ["/_db/copy/_api/collection"])


class RootCommandTest(BackupTest):
    """What init-account and restore share: a person, and the root password."""

    WRITES = ("POST", "PUT", "PATCH", "DELETE")

    def writes(self):
        return [(r["method"], r["path"]) for r in self.fx.requests() if r["method"] in self.WRITES]

    def loads(self):
        return [c for c in self.fx.calls() if c["tool"] == "arangorestore" and "--version" not in c["argv"]]

    def assert_untouched(self, done, text, command="restore"):
        """Refused, and before any write: no tool ran and the server was not asked to change."""
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        envelope = json.loads(done.stdout)
        self.assertEqual((envelope["success"], envelope["command"]), (False, command))
        self.assertIn(text, envelope["data"]["refused"])
        self.assertEqual((self.writes(), self.loads()), ([], []))

    def error(self, done):
        """The text of a command that began and failed."""
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        envelope = json.loads(done.stdout)
        self.assertFalse(envelope["success"])
        self.assertIn(envelope["data"]["error"], done.stderr)
        return envelope["data"]["error"]


class RestoreTest(RootCommandTest):
    CREATE = ("POST", "/_api/database")

    def restore(self, *extra, as_name="alpha_check", database="alpha_kb", tool=None):
        """One restore, after one good run. With a tool it runs in this process."""
        if not (self.fx.backup_dir / "runs").exists():
            self.assertEqual(self.fx.run("run").returncode, 0)
        args = ["restore", "--database", database, "--as", as_name,
                "--root-password-file", str(self.fx.root_password_file), *extra]
        return self.run_here(tool, *args) if tool else self.fx.run(*args)

    def assert_copy_is_left(self, text, closed=True):
        """The copy is there, the text names it and says who removes it, and nothing was dropped."""
        self.assertIn("alpha_check", self.fx.databases())
        self.assertIn("'alpha_check'", text)
        self.assertIn("a person removes it by hand", text)
        self.assertEqual("is closed to every account but root" in text, closed, text)
        self.assertEqual("was not closed to every account" in text, not closed, text)
        if closed:
            for account in ("hades", "laptop"):
                self.assertEqual(self.fx.grants()[(account, "alpha_check")], "none")
        self.assertEqual([r for r in self.fx.requests() if r["method"] == "DELETE"], [])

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

    def test_a_restore_says_what_it_did(self):
        done = self.restore()
        data = self.fx.data(done)
        run = self.status()["run"]
        self.assertEqual(data, {
            "database": "alpha_kb", "restored_as": "alpha_check", "run": run,
            "collections": {"links": {"expected": 1, "found": 1}, "notes": {"expected": 2, "found": 2}},
            "differences": [], "warnings": [], "closed_to": ["hades", "laptop"]})
        self.assertEqual(done.stderr.splitlines(), [
            f"'alpha_kb' from run {run} is restored as 'alpha_check'.",
            "Only root can open it, and hades_backup can read it.",
            "No grant comes out of a backup, so give its owner access by hand. The backup runbook says how, "
            'also for a database that "hades user" made.'])
        self.assertEqual(self.fx.databases()["alpha_check"]["graphs"][0]["_key"], "notes_graph")

    def test_the_load_is_one_call_that_cannot_make_drop_or_overwrite(self):
        self.restore()
        [call] = self.loads()
        self.assertEqual(call["argv"], [
            "--configuration", "none", "--server.endpoint", f"unix://{self.fx.socket}",
            "--server.username", "root", "--server.password", "@HADES_BACKUP_TOOL_PASSWORD@",
            "--server.database", "alpha_check", "--threads", "2",
            "--create-database", "false", "--include-system-collections", "true",
            "--input-directory", str(self.fx.latest("alpha_kb") / "dump")])
        self.assertEqual(call["env"], {"HADES_BACKUP_TOOL_PASSWORD": self.fx.root_password,
                                       "LANG": "C", "PATH": self.fx.env["PATH"]})
        self.assertEqual({r["user"] for r in self.fx.requests() if r["method"] in self.WRITES}, {"root"})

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

    def test_an_account_with_an_odd_name_is_closed_out_too(self):
        self.fx.users["a b c%"] = None
        self.assertEqual(self.restore().returncode, 0)
        self.assertEqual(self.fx.grants()[("a b c%", "alpha_check")], "none")
        self.assertIn(("PUT", "/_api/user/a%20b%20c%25/database/alpha_check"), self.writes())

    BAD_NAMES = ("", ".", "..", "a/b", "a\nb", "a\x00b", "a\x7fb", "a\ud800")

    def test_an_account_that_no_request_can_name_is_refused_before_any_write(self):
        for name in self.BAD_NAMES:
            with self.subTest(name=name):
                self.fx = self.fixture()
                self.fx.users[name] = None
                done = self.restore()
                self.assert_untouched(done, f"the account name {name!r} cannot be used in a request")
                self.assertNotIn("\n", self.fx.data(done)["refused"])
                # A refusal leaves no empty copy for a person to remove.
                self.assertNotIn("alpha_check", self.fx.databases())
                self.assertEqual(self.marks(), [])

    def test_every_account_that_no_request_can_name_is_told(self):
        self.fx.users.update({"..": None, "a/b": None})
        done = self.restore()
        self.assert_untouched(done, "the account name '..' cannot be used in a request")
        self.assertIn("the account name 'a/b' cannot be used in a request", self.fx.data(done)["refused"])

    def after(self, tool, part, act):
        """Do something as soon as one part of the script has done its work."""
        real = getattr(tool, part)

        def call(*args, **options):
            result = real(*args, **options)
            act()
            return result
        return mock.patch.object(tool, part, call)

    def test_a_bad_account_made_after_the_check_stops_the_restore(self):
        for name in self.BAD_NAMES:
            with self.subTest(name=name):
                self.fx = self.fixture()
                tool = load_tool()
                with self.after(tool, "create_copy", lambda: self.fx.users.update({name: None})):
                    done = self.restore(tool=tool)
                text = self.error(done)
                self.assertTrue(text.startswith(f"'alpha_check' could not be closed to {name!r}: "), text)
                self.assertNotIn("\n", text)
                # Nothing was sent for it, and the others still got their grant.
                self.assertEqual(self.writes(), [self.CREATE, ("PUT", "/_api/user/hades/database/alpha_check"),
                                                 ("PUT", "/_api/user/laptop/database/alpha_check")])
                self.assert_copy_is_left(text, closed=False)
                self.assertEqual(self.loads(), [])

    def test_an_account_made_during_the_load_is_closed_out_too(self):
        tool = load_tool()
        self.fx.grant_map[("guest", "*")] = "rw"
        with self.after(tool, "load_dump", lambda: self.fx.users.update({"guest": None})):
            done = self.restore(tool=tool)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.fx.grants()[("guest", "alpha_check")], "none")
        self.assertEqual(self.fx.data(done)["closed_to"], ["guest", "hades", "laptop"])
        # Only the new one is asked for again.
        self.assertEqual(self.writes()[-1], ("PUT", "/_api/user/guest/database/alpha_check"))
        self.assertEqual(self.writes().count(("PUT", "/_api/user/hades/database/alpha_check")), 1)

    def test_a_late_account_that_cannot_be_closed_out_fails_the_restore(self):
        tool = load_tool()
        self.fx.grant_map[("guest", "*")] = "rw"
        self.fx.ignored_grants.add(("guest", "alpha_check"))
        with self.after(tool, "load_dump", lambda: self.fx.users.update({"guest": None})):
            text = self.error(self.restore(tool=tool))
        self.assertIn("ArangoDB did not confirm that 'alpha_check' is closed to 'guest'", text)
        self.assertIn("It is loaded and is not confirmed as closed to 'guest'", text)
        self.assertNotIn("is closed to every account but", text)
        self.assertEqual(self.marks(), ["alpha_check"])

    def test_a_list_of_accounts_that_fails_after_the_load_fails_the_restore(self):
        tool = load_tool()
        broken = {("GET", "/_api/user"): (500, {})}
        with self.after(tool, "load_dump", lambda: self.fx.forced.update(broken)):
            text = self.error(self.restore(tool=tool))
        self.assertIn("is closed to every account but root and hades_backup", text)
        self.assertIn("an account made after the load began was not looked for", text)

    def test_only_an_account_that_init_account_made_keeps_its_access(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        for extra in ({}, {"made_by": "somebody"}, None, "hades-backup"):
            with self.subTest(extra=extra):
                self.fx.extras["hades_backup"] = extra
                done = self.restore()
                self.assert_untouched(done, "HADES_BACKUP_USER")
                self.assertIn("was not made by init-account", self.fx.data(done)["refused"])
        self.fx.extras["hades_backup"] = {"made_by": "hades-backup"}
        self.fx.env["HADES_BACKUP_USER"] = "laptop"
        self.assert_untouched(self.restore(), "the account laptop")
        self.assertNotIn("alpha_check", self.fx.databases())

    def marks(self):
        folder = self.fx.backup_dir / "unfinished-restores"
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []

    def test_restore_onto_a_name_that_exists_changes_nothing(self):
        done = self.restore(as_name="beta_kb")
        self.assertEqual(done.returncode, 2)
        self.assertIn("exists", self.fx.data(done)["refused"])
        self.assertEqual([c for c in self.fx.calls() if c["tool"] == "arangorestore"], [])
        self.assertEqual([r for r in self.fx.requests() if r["method"] in ("POST", "PUT")], [])

    def test_a_name_taken_between_the_check_and_the_create_is_refused(self):
        self.fx.forced[self.CREATE] = (409, {"errorMessage": "duplicate database name"})
        done = self.restore()
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("'alpha_check' exists", self.fx.data(done)["refused"])
        self.assertEqual((self.writes(), self.loads()), ([self.CREATE], []))

    def test_only_a_database_this_call_made_is_loaded_into(self):
        # 200 is no "created" either. And an answer that never came may hide a
        # database, so the person is told to look.
        self.fx.forced[self.CREATE] = (400, {"errorMessage": "illegal name"})
        refused = self.fx.data(self.restore())["refused"]
        self.assertIn("ArangoDB answered 400 to the creation of 'alpha_check', so nothing was made", refused)
        for code in (200, 500):
            self.fx.forced[self.CREATE] = (code, {})
            with self.subTest(code=code):
                text = self.error(self.restore())
                self.assertIn(f"ArangoDB answered {code}", text)
                self.assertIn("'alpha_check' may be there, empty and closed to nobody", text)
        self.fx.forced.clear()
        self.fx.unanswered.add(self.CREATE)
        text = self.error(self.restore())
        self.assertIn("'alpha_check' may be there, empty and closed to nobody", text)
        self.assertIn("a person removes it by hand", text)
        self.assertEqual((set(self.writes()), self.loads()), ({self.CREATE}, []))

    def test_a_stop_during_the_create_names_the_copy(self):
        tool = load_tool()
        real = tool.Arango.request

        def stopped(arango, method, path, body=None):
            if (method, path) == self.CREATE:
                real(arango, method, path, body)
                raise KeyboardInterrupt
            return real(arango, method, path, body)

        with mock.patch.object(tool.Arango, "request", stopped):
            text = self.error(self.restore(tool=tool))
        self.assertIn("'alpha_check' may be there", text)
        self.assertEqual(self.loads(), [])

    def test_a_stop_right_after_the_create_names_the_copy(self):
        tool = load_tool()
        real = tool.create_copy

        def stopped(*args):
            real(*args)
            raise KeyboardInterrupt

        with mock.patch.object(tool, "create_copy", stopped):
            text = self.error(self.restore(tool=tool))
        self.assertIn("alpha_check", self.fx.databases())
        self.assertIn("stopped before it finished", text)
        self.assertIn("'alpha_check' may be there, empty and closed to nobody", text)
        self.assertIn("a person removes it by hand", text)
        self.assertEqual(self.loads(), [])

    def test_a_changed_backup_file_is_refused_before_any_write(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        path = next(self.fx.latest("alpha_kb").glob("dump/notes_*.data.json.gz"))
        whole = path.read_bytes()
        path.write_bytes(whole[:-1] + bytes([whole[-1] ^ 1]))
        self.assert_untouched(self.restore(), path.name)
        path.unlink()
        self.assert_untouched(self.restore(), path.name)
        path.write_bytes(whole)
        extra = path.with_name("extra.structure.json")
        extra.write_text("{}")
        self.assert_untouched(self.restore(), extra.name)
        extra.unlink()
        self.assertEqual(self.restore().returncode, 0)

    def test_a_manifest_without_its_facts_is_refused_before_any_write(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        path = self.fx.latest("alpha_kb") / "manifest.json"
        whole = path.read_text()
        good = {"type": 2, "documents": 1, "indexes": []}
        for change in (
                       {"collections": {"notes": {"documents": 1, "indexes": []}}},
                       {"collections": {"notes": {**good, "type": "2"}}},
{"files": None}, {"files": {}}, {"files": []},
                       {"collections": None}, {"collections": {}}, {"collections": ["notes"]},
                       {"collections": {"notes": None}}, {"collections": {"notes": {"type": 2, "indexes": []}}},
                       {"collections": {"notes": {**good, "documents": "2"}}},
                       {"collections": {"notes": {"type": 2, "documents": 1}}},
                       {"collections": {"notes": {**good, "indexes": [{"type": "persistent"}]}}},
                       {"graphs": None}, {"graphs": "notes_graph"}, {"graphs": [1]}):
            with self.subTest(change=change):
                path.write_text(json.dumps({**json.loads(whole), **change}))
                self.assert_untouched(self.restore(), "manifest")

    def test_a_collection_that_no_request_can_name_is_refused_before_any_write(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        path = self.fx.latest("alpha_kb") / "manifest.json"
        whole = json.loads(path.read_text())
        for name in ("", ".", "..", "a/b", "a\nb", "a\x00b", "a\x7fb", "a\ud800"):
            with self.subTest(name=name):
                collections = {**whole["collections"], name: {"type": 2, "documents": 0, "indexes": []}}
                path.write_text(json.dumps({**whole, "collections": collections}))
                done = self.restore()
                self.assert_untouched(done, f"the collection name {name!r} cannot be used in a request")
                refused = self.fx.data(done)["refused"]
                self.assertIn(str(path.parent), refused)
                self.assertNotIn("\n", refused)
                self.assertNotIn("alpha_check", self.fx.databases())

    def test_system_and_bad_names_are_refused(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        for name in ("_system", "bad name", "a" * 65, "", "a/b", "a@b", "name\n", "n\u00e4me"):
            with self.subTest(name=name):
                self.assert_untouched(self.restore(as_name=name), "--as")
        self.assert_untouched(self.restore(database="_system"), "_system is never backed up")
        self.assertEqual(self.restore(as_name="Az09_-" + "a" * 58).returncode, 0)

    def test_a_backup_that_is_not_there_is_refused(self):
        self.assert_untouched(self.restore(database="absent_kb"), "no good backup")
        self.assert_untouched(self.restore("--run", "20200101T000000Z"), "no good backup")
        self.assert_untouched(self.fx.run(
            "restore", "--database", "alpha_kb", "--as", "alpha_check",
            env={"HADES_BACKUP_REQUIRE_MOUNT": "1", "ARANGO_ROOT_PASSWORD": self.fx.root_password}),
            "is not a mount point")

    def test_a_named_run_is_the_one_restored(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        # A night earlier: of two on one date, pruning keeps the newer.
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        first = yesterday.strftime("%Y%m%dT%H%M%SZ")
        self.date(self.fx.latest("alpha_kb"), yesterday)
        folder = self.fx.backup_dir / "runs" / self.status()["run"]
        folder.rename(folder.with_name(first))
        self.fx.add_database("alpha_kb", BETA)
        self.assertEqual(self.fx.run("run").returncode, 0)
        newest = self.fx.data(self.restore())
        self.assertEqual((newest["run"], sorted(newest["collections"])), (self.status()["run"], ["pages"]))
        named = self.fx.data(self.restore("--run", first, as_name="alpha_old"))
        self.assertEqual((named["run"], sorted(named["collections"])), (first, ["links", "notes"]))

    def test_a_missing_tool_is_refused_before_the_copy_is_made(self):
        tool = load_tool()
        # Not by taking the fake away: a real one could then be found on PATH.
        with mock.patch.object(tool, "run_child", side_effect=FileNotFoundError("a fake fault")) as child:
            self.assert_untouched(self.restore(tool=tool), "arangorestore cannot be started")
        self.assertEqual(child.call_args.args[0], ["arangorestore", "--version"])

    def test_a_load_tool_of_another_version_is_refused_before_any_write(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.fx.set_tool_version("arangorestore 3.11.8\n\nboost-version: 1.78.0\n")
        self.assert_untouched(self.restore(), "arangorestore is version 3.11.8 and the server is version 3.12.14")
        self.fx.set_tool_version("no number")
        self.assert_untouched(self.restore(), "arangorestore --version gave no version")
        self.fx.set_tool_version("3.12.9")
        self.fx.server_version = "unknown"
        self.assert_untouched(self.restore(), "ArangoDB gave no version")
        self.fx.server_version = "3.12.14"
        self.assertEqual(self.restore().returncode, 0)

    def test_the_shared_account_is_never_left_open_as_the_backup_account(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.fx.env["HADES_BACKUP_USER"] = "hades"
        self.assert_untouched(self.restore(), "HADES_BACKUP_USER")

    def test_a_failed_grant_stops_the_restore_before_any_data(self):
        self.fx.forced[("PUT", "/_api/user/hades/database/alpha_check")] = (500, {})
        text = self.error(self.restore())
        self.assertIn("could not be closed to 'hades'", text)
        self.assertNotIn("'laptop'", text)
        self.assertEqual(self.fx.grants(), {("laptop", "alpha_check"): "none"})     # the rest was tried
        self.assert_copy_is_left(text, closed=False)
        self.assertEqual(self.loads(), [])

    def test_a_grant_without_an_answer_stops_the_restore(self):
        self.fx.unanswered.add(("PUT", "/_api/user/laptop/database/alpha_check"))
        text = self.error(self.restore())
        self.assertIn("could not be closed to 'laptop'", text)
        self.assert_copy_is_left(text, closed=False)
        self.assertEqual(self.loads(), [])

    def held_grant(self, account, database="alpha_check"):
        return "GET", f"/_api/user/{account}/database/{database}"

    def assert_not_confirmed(self, done, open_to, closed_to=()):
        """Stopped before the load. Only what the server confirmed is called closed."""
        text = self.error(done)
        names = ", ".join(map(repr, open_to))
        self.assertTrue(text.startswith(f"ArangoDB did not confirm that 'alpha_check' is closed to {names}. "), text)
        self.assertIn("The copy 'alpha_check' is left as it is. It is empty and is not confirmed as closed "
                      "to every account", text)
        self.assertIn("a person removes it by hand", text)
        self.assertNotIn("is closed to every account but", text)
        confirmed = ", ".join(map(repr, closed_to))
        self.assertEqual(f"the server confirms only {confirmed};" in text, bool(closed_to), text)
        self.assertEqual("confirms only" in text, bool(closed_to), text)
        self.assertNotIn("closed_to", self.fx.data(done))
        self.assertEqual(self.loads(), [])
        self.assertEqual(self.fx.databases()["alpha_check"], {"collections": {}, "graphs": []})
        self.assertEqual([r for r in self.fx.requests() if r["method"] == "DELETE"], [])
        for secret in (self.fx.root_password, self.fx.password):
            self.assertFalse(secret in done.stdout + done.stderr, "a password was printed")

    def test_grants_the_server_did_not_apply_stop_the_restore(self):
        for account in ("hades", "laptop"):
            self.fx.grant_map[(account, "*")] = "rw"
            self.fx.ignored_grants.add((account, "alpha_check"))
        self.assert_not_confirmed(self.restore(), ["hades", "laptop"])
        self.assertIn(("PUT", "/_api/user/hades/database/alpha_check"), self.writes())

    def test_only_the_account_the_server_confirms_is_called_closed(self):
        self.fx.grant_map[("hades", "*")] = "rw"
        self.fx.ignored_grants.add(("hades", "alpha_check"))
        # hades comes first, so laptop is asked for after a failure.
        self.assert_not_confirmed(self.restore(), ["hades"], ["laptop"])

    def test_a_grant_that_cannot_be_read_back_stops_the_restore(self):
        for status in (500, 404, 401):
            with self.subTest(status=status):
                self.fx = self.fixture()
                # An error with a `result` of none is still an error.
                self.fx.forced[self.held_grant("laptop")] = (status, {"result": "none", "errorMessage": "fake detail"})
                done = self.restore()
                self.assert_not_confirmed(done, ["laptop"], ["hades"])
                self.assertNotIn("fake detail", done.stdout + done.stderr)
        self.fx = self.fixture()
        self.fx.unanswered.add(self.held_grant("laptop"))
        self.assert_not_confirmed(self.restore(), ["laptop"], ["hades"])

    def test_a_read_back_without_a_usable_grant_stops_the_restore(self):
        for answer in ({}, {"result": None}, {"result": "ro"}, {"result": "undefined"}, {"result": ["none"]},
                       {"result": {"alpha_check": "none"}}, {"alpha_check": "none"}, {"result": "None"}):
            with self.subTest(answer=answer):
                self.fx = self.fixture()
                self.fx.forced[self.held_grant("laptop")] = (200, answer)
                self.assert_not_confirmed(self.restore(), ["laptop"], ["hades"])

    def test_a_stop_during_the_read_back_does_not_call_the_copy_closed(self):
        tool = load_tool()
        real = tool.Arango.request

        def stopped(arango, method, path, body=None):
            if (method, path) == self.held_grant("laptop"):
                raise KeyboardInterrupt
            return real(arango, method, path, body)

        with mock.patch.object(tool.Arango, "request", stopped):
            text = self.error(self.restore(tool=tool))
        self.assertIn("stopped before it finished", text)
        self.assertIn("is empty and is not confirmed as closed to every account; the server confirms only 'hades';",
                      text)
        self.assertEqual(self.loads(), [])

    def test_every_grant_is_set_then_read_back_then_the_dump_is_loaded(self):
        self.fx.users["a b c%"] = None
        done = self.restore()
        self.assertEqual(done.returncode, 0, done.stdout)
        accounts = ["a%20b%20c%25", "hades", "laptop"]
        about = [r for r in self.fx.requests() if r["path"].endswith("/database/alpha_check")]
        self.assertEqual([(r["method"], r["path"]) for r in about],
                         [(method, f"/_api/user/{account}/database/alpha_check")
                          for method in ("PUT", "GET") for account in accounts])
        [load] = self.loads()
        self.assertLess(max(r["time"] for r in about), load["time"])
        held = [account for (account, database), grant in self.fx.grants().items()
                if database == "alpha_check" and grant == "none"]
        self.assertEqual(self.fx.data(done)["closed_to"], sorted(held))
        self.assertEqual(sorted(held), ["a b c%", "hades", "laptop"])

    def test_a_list_of_accounts_that_cannot_be_used_stops_the_restore(self):
        for number, answer in enumerate(((500, {}), (200, {}), (200, {"result": []}),
                                         (200, {"result": [{"user": "root"}, {"name": "laptop"}]}),
                                         (200, {"result": [{"user": "hades"}, {"user": "laptop"}]}))):
            with self.subTest(answer=answer):
                self.fx = self.fixture()
                self.fx.forced[("GET", "/_api/user")] = answer
                self.assert_untouched(self.restore(), "ArangoDB")
                # The same when it was good before the create.
                del self.fx.forced[("GET", "/_api/user")]
                tool = load_tool()
                broken = {("GET", "/_api/user"): answer}
                with self.after(tool, "create_copy", lambda: self.fx.forced.update(broken)):
                    text = self.error(self.restore(tool=tool))
                self.assert_copy_is_left(text, closed=False)
                self.assertEqual(self.loads(), [])

    def test_a_count_that_differs_fails_and_leaves_the_copy_closed(self):
        self.fx.plan("alpha_check", "shortnotes")
        done = self.restore()
        self.assertEqual(done.returncode, 1)
        self.assertEqual(self.fx.data(done)["differences"],
                         [{"collection": "notes", "expected": 2, "found": 1}])
        self.assertEqual(self.fx.grants()[("hades", "alpha_check")], "none")

    def differences(self, outcome, warnings=()):
        self.fx.plan("alpha_check", outcome)
        done = self.restore()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertFalse(json.loads(done.stdout)["success"])
        self.assertEqual(self.fx.data(done)["warnings"], list(warnings))
        self.assertIn("differs from the backup", done.stderr)
        self.assertNotIn("Give its owner access", done.stderr)
        self.assert_copy_is_left(done.stderr)
        return self.fx.data(done)["differences"]

    def test_more_documents_than_the_backup_holds_is_a_difference(self):
        self.assertEqual(self.differences("extra"), [{"collection": "notes", "expected": 2, "found": 3}])

    def test_a_missing_collection_fails(self):
        self.assertEqual(self.differences("nocollection"),
                         [{"collection": "notes", "expected": 2, "found": None}])

    def test_a_collection_the_backup_does_not_list_fails(self):
        self.assertEqual(self.differences("morecollection"), [{"extra_collection": "strangers"}])

    def test_a_collection_the_manifest_lost_fails(self):
        # The files are hashed, the manifest is not: here it is what is wrong.
        self.assertEqual(self.fx.run("run").returncode, 0)
        path = self.fx.latest("alpha_kb") / "manifest.json"
        collections = json.loads(path.read_text())["collections"]
        del collections["links"]
        self.change(path, collections=collections)
        self.assertEqual(self.differences("ok"), [{"extra_collection": "links"}])

    def test_a_collection_of_another_type_fails(self):
        self.assertEqual(self.differences("otherkind"),
                         [{"collection": "links", "expected_type": 3, "found_type": 2}])

    def test_a_named_graph_the_backup_does_not_list_fails(self):
        self.assertEqual(self.differences("moregraph"), [{"extra_graph": "stranger_graph"}])

    def test_the_backup_account_is_named_only_when_it_is_there(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        del self.fx.users["hades_backup"]
        done = self.restore()
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(done.stderr.splitlines()[1], "Only root can open it.")
        self.fx.plan("alpha_short", "short")
        text = self.restore(as_name="alpha_short").stderr
        self.assertIn("is closed to every account but root;", text)

    def test_a_missing_persistent_index_fails(self):
        self.assertEqual(self.differences("noindex"), [
            {"collection": "notes", "missing_index": {"name": "by_text", "type": "persistent", "fields": ["text"]}}])

    def test_an_index_of_another_kind_or_field_is_not_the_same(self):
        for outcome in ("otherfields", "othertype"):
            with self.subTest(outcome=outcome):
                self.fx = self.fixture()
                self.assertEqual([d["missing_index"]["name"] for d in self.differences(outcome)], ["by_text"])

    def test_one_of_two_indexes_on_the_same_field_is_missed(self):
        index = ALPHA["collections"]["notes"]["indexes"][0]
        self.fx = self.fixture({"alpha_kb": self.with_index({**index, "id": "102", "name": "unique_text",
                                                             "unique": True})})
        self.assertEqual(len(self.differences("noindex")), 1)

    def with_index(self, index):
        """ALPHA with one more index on its notes."""
        notes = ALPHA["collections"]["notes"]
        return {**ALPHA, "collections": {**ALPHA["collections"],
                                         "notes": {**notes, "indexes": [*notes["indexes"], index]}}}

    def test_a_missing_named_graph_fails(self):
        self.assertEqual(self.differences("nographs"), [{"missing_graph": "notes_graph"}])

    def test_a_missing_vector_index_is_a_warning(self):
        vector = {"id": "103", "type": "vector", "name": "by_embedding", "fields": ["embedding"],
                  "params": {"dimension": 64, "metric": "cosine", "nLists": 1}}
        self.fx = self.fixture({"alpha_kb": self.with_index(vector)})
        self.fx.plan("alpha_check", "novector")
        done = self.restore()
        self.assertEqual(done.returncode, 0, done.stdout)
        data = self.fx.data(done)
        self.assertEqual(data["differences"], [])
        self.assertEqual(data["warnings"], [
            {"collection": "notes",
             "missing_index": {"name": "by_embedding", "type": "vector", "fields": ["embedding"]}}])
        self.assertEqual(self.fx.data(self.restore(as_name="alpha_full"))["warnings"], [])

    def test_an_odd_collection_name_is_compared(self):
        odd = "a b&c#d%\u00e4"
        self.fx = self.fixture({"alpha_kb": {"collections": {odd: ALPHA["collections"]["notes"]}, "graphs": []}})
        done = self.restore()
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(self.fx.data(done)["collections"], {odd: {"expected": 2, "found": 2}})

    def test_a_comparison_that_cannot_be_made_is_a_failure(self):
        for number, path in enumerate(("_api/collection", "_api/collection/notes/count",
                                       "_api/index?collection=notes", "_api/gharial")):
            name = f"alpha_check{number}"
            self.fx.forced[("GET", f"/_db/{name}/{path}")] = (500, {})
            with self.subTest(path=path):
                text = self.error(self.restore(as_name=name))
                self.assertIn(f"ArangoDB answered 500 to GET /_db/{name}/{path}", text)
                self.assertIn(f"The copy '{name}' is left", text)
                self.assertIn("is closed to every account but root", text)

    def test_an_answer_that_says_nothing_is_no_match(self):
        # request() gives {} for a body that is not JSON.
        tool = load_tool()
        listed, graphs = {"result": [{"name": "notes", "type": 2}]}, {"graphs": []}
        root = mock.Mock()
        root.request = lambda method, path: (200, listed if path.endswith("/collection") else
                                             graphs if path.endswith("/gharial") else {})
        manifest = {"collections": {"notes": {"type": 2, "documents": 0,
                                              "indexes": [{"type": "persistent", "fields": ["text"]}]}},
                    "graphs": ["notes_graph"]}
        # With nothing expected, no list must not pass for an empty one.
        for name, bad in (("listed", {}), ("listed", {"result": [{"name": "notes"}]}), ("listed", {"result": None}),
                          ("graphs", {}), ("graphs", {"graphs": None}), ("graphs", {"graphs": [{}]})):
            good = listed, graphs
            listed, graphs = (bad, graphs) if name == "listed" else (listed, bad)
            with self.subTest(name=name, bad=bad), self.assertRaisesRegex(tool.DumpError, "sent no list of the"):
                tool.compare_copy(root, "alpha_check", {**manifest, "graphs": []})
            listed, graphs = good
        self.assertEqual(tool.compare_copy(root, "alpha_check", manifest)["differences"], [
            {"collection": "notes", "expected": 0, "found": None},
            {"collection": "notes", "missing_index": {"name": None, "type": "persistent", "fields": ["text"]}},
            {"missing_graph": "notes_graph"}])

    def test_a_failed_load_leaves_the_copy_and_says_so(self):
        self.fx.plan("alpha_check", "fail")
        text = self.error(self.restore())
        self.assertIn("arangorestore exited 1: ERROR the restore was cut short", text)
        self.assert_copy_is_left(text)

    def test_a_load_that_takes_too_long_is_stopped_and_says_so(self):
        tool = load_tool()
        real = tool.run_child
        self.fx.plan("alpha_check", "hang")
        self.assertEqual(self.fx.run("run").returncode, 0)
        limits = []

        def soon(argv, env, timeout_s, *given):
            if "--version" in argv:
                return real(argv, env, timeout_s, *given)
            limits.append(timeout_s)
            return real(argv, env, 1, *given)

        with mock.patch.object(tool, "run_child", soon):
            text = self.error(self.restore(tool=tool))
        self.assertEqual(limits, [120 * 60])
        self.assertIn("arangorestore timed out", text)
        self.assert_copy_is_left(text)
        self.assertEqual(self.fx.running(), [])

    def hanging(self):
        """A restore whose load does not end, started as its own process."""
        self.fx.plan("alpha_check", "hang")
        if not (self.fx.backup_dir / "runs").exists():
            self.assertEqual(self.fx.run("run").returncode, 0)
        process = self.fx.start("restore", "--database", "alpha_kb", "--as", "alpha_check",
                                "--root-password-file", str(self.fx.root_password_file))
        deadline = time.monotonic() + 30
        while len(self.fx.running()) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        return process

    def hangup(self, action):
        """What a child inherits for SIGHUP: nohup leaves it ignored."""
        self.addCleanup(signal.signal, signal.SIGHUP, signal.signal(signal.SIGHUP, action))

    def assert_stopped(self, process):
        stdout, stderr = process.communicate(timeout=30)
        text = self.error(subprocess.CompletedProcess([], process.returncode, stdout, stderr))
        self.assertIn("stopped before it finished", text)
        self.assert_copy_is_left(text)
        self.assertEqual(self.fx.running(), [])
        self.assertEqual(self.marks(), ["alpha_check"])

    def test_a_stopped_restore_names_the_copy(self):
        self.hangup(signal.SIG_DFL)
        for number in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=number.name):
                self.fx = self.fixture()
                with self.hanging() as process:
                    process.send_signal(number)
                    self.assert_stopped(process)

    def test_a_second_hangup_does_not_cut_the_clearing_up_short(self):
        # A closed terminal can send two: one from the shell, one from the kernel.
        self.hangup(signal.SIG_DFL)
        with self.hanging() as process:
            for _ in range(20):
                process.send_signal(signal.SIGHUP)
            self.assert_stopped(process)

    def test_a_restore_under_nohup_goes_on_after_a_hangup(self):
        self.hangup(signal.SIG_IGN)
        with self.hanging() as process:
            process.send_signal(signal.SIGHUP)
            with self.assertRaises(subprocess.TimeoutExpired):
                process.wait(timeout=1)
            self.assertEqual(len(self.fx.running()), 2)
            process.send_signal(signal.SIGTERM)
            self.assert_stopped(process)

    def test_a_hangup_is_told_on_stdout_when_the_terminal_is_gone(self):
        self.hangup(signal.SIG_DFL)
        with self.hanging() as process:
            process.stderr.close()
            process.send_signal(signal.SIGHUP)
            stdout = process.stdout.read()
            process.wait(timeout=30)
        self.assertEqual(process.returncode, 1)
        self.assert_copy_is_left(json.loads(stdout)["data"]["error"])
        self.assertEqual(self.fx.running(), [])

    def test_restore_needs_the_root_password(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        args = ("restore", "--database", "alpha_kb", "--as", "alpha_check")
        text = "no root password: set ARANGO_ROOT_PASSWORD or name --root-password-file"
        self.assert_untouched(self.fx.run(*args), text)
        self.assert_untouched(self.fx.run(*args, env={"ARANGO_ROOT_PASSWORD": ""}), text)
        self.assert_untouched(self.fx.run(*args, env={"ARANGO_ROOT_PASSWORD": "fake-wrong-password"}),
                              "refused the login for root")
        # The variable comes before the file.
        self.fx.root_password_file.write_text("fake-wrong-password\n")
        done = self.fx.run(*args, "--root-password-file", str(self.fx.root_password_file),
                           env={"ARANGO_ROOT_PASSWORD": self.fx.root_password})
        self.assertEqual(done.returncode, 0, done.stdout)

    def test_a_root_password_the_tools_would_misread_is_refused(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        args = ("restore", "--database", "alpha_kb", "--as", "alpha_check")
        for bad in ("fake@root", "fake root", "fake\troot", "fake\udcffroot"):
            with self.subTest(bad=bad):
                done = self.fx.run(*args, env={"ARANGO_ROOT_PASSWORD": bad})
                self.assert_untouched(done, "ARANGO_ROOT_PASSWORD")
                self.assertFalse(bad in done.stdout + done.stderr or "udcff" in done.stdout + done.stderr,
                                 "a root password was printed")
        self.fx.root_password_file.write_text("fake@root\n")
        self.assert_untouched(self.restore(), "placeholder")
        self.fx.root_password_file.write_text(self.fx.root_password)
        self.fx.root_password_file.chmod(0o644)
        self.assert_untouched(self.restore(), "0600")

    def test_no_root_command_drops_anything(self):
        for number, outcome in enumerate(("ok", "fail", "short", "nographs")):
            self.fx.plan(f"copy{number}", outcome)
            self.restore(as_name=f"copy{number}")
        self.fx.forced[("PUT", "/_api/user/hades/database/copy9")] = (500, {})
        self.restore(as_name="copy9")
        self.fx.forced[("PUT", "/_api/user/hades_backup/database/_system")] = (500, {})
        self.fx.extras["hades_backup"] = {"made_by": "hades-backup"}
        self.fx.run("init-account", env={"ARANGO_ROOT_PASSWORD": self.fx.root_password})
        self.assertIn(("PATCH", "/_api/user/hades_backup"), self.writes())
        self.assertEqual(sorted(self.fx.databases()),
                         ["alpha_kb", "beta_kb", "copy0", "copy1", "copy2", "copy3", "copy9"])
        self.assertLessEqual({r["method"] for r in self.fx.requests()}, {"GET", "POST", "PUT", "PATCH"})


class UnfinishedTest(RootCommandTest):
    """A copy that no comparison has passed never takes the place of a good backup (s33)."""

    def restore(self, *extra, as_name="alpha_kb"):
        return self.fx.run("restore", "--database", "alpha_kb", "--as", as_name,
                           "--root-password-file", str(self.fx.root_password_file), *extra)

    def drop(self, name):
        """As a person does by hand. The script never does."""
        with self.fx.lock:
            databases = self.fx.databases()
            del databases[name]
            self.fx.write_state("databases.json", databases)

    def lost(self):
        """alpha_kb was backed up, and then it was lost. Returns its one good backup."""
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.drop("alpha_kb")
        return self.fx.latest("alpha_kb")

    def mark(self, name="alpha_kb"):
        return self.fx.backup_dir / "unfinished-restores" / name

    def good(self, name="alpha_kb"):
        return sorted(p for p in self.fx.backup_dir.glob(f"runs/*/{name}"))

    def assert_run_leaves(self, backup):
        """The next run fails, says why, and leaves the good backup and its export."""
        export = (self.fx.backup_dir / "export" / "alpha_kb" / "manifest.json").read_text()
        before, dumps = self.good("beta_kb"), len(self.dumps())
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 1, done.stdout)
        result = self.status()["databases"]["alpha_kb"]
        self.assertIs(result["ok"], False)
        self.assertIn("restore into 'alpha_kb' did not finish", result["error"])
        self.assertIn(str(self.mark()), result["error"])
        self.assertIs(self.status()["databases"]["beta_kb"]["ok"], True)
        self.assertEqual(self.good(), [backup])
        self.assertEqual((self.fx.backup_dir / "export" / "alpha_kb" / "manifest.json").read_text(), export)
        self.assertNotIn("alpha_kb", [c["argv"][c["argv"].index("--server.database") + 1]
                                      for c in self.dumps()[dumps:]])
        # The same date: the older backup of beta_kb did go, so this one would have.
        self.assertEqual([p.exists() for p in before], [False])

    def assert_second_try_is_whole(self, backup):
        self.drop("alpha_kb")
        self.fx.plan("alpha_kb", "ok")
        done = self.restore()
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(self.fx.data(done)["run"], backup.parent.name)
        self.assertEqual(self.fx.data(done)["collections"]["notes"], {"expected": 2, "found": 2})
        self.assertFalse(self.mark().exists())
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertIs(self.status()["databases"]["alpha_kb"]["ok"], True)

    def test_a_failed_copy_under_the_old_name_replaces_no_backup(self):
        for outcome in ("fail", "short"):
            with self.subTest(outcome=outcome):
                self.fx = self.fixture()
                backup = self.lost()
                self.fx.plan("alpha_kb", outcome)
                done = self.restore()
                self.assertEqual(done.returncode, 1)
                self.assertIn("each run counts it as failed", done.stderr)
                info = self.mark().stat()
                self.assertEqual((stat.S_IMODE(info.st_mode), stat.S_IMODE(self.mark().parent.stat().st_mode)),
                                 (0o600, 0o700))
                self.fx.plan("alpha_kb", "ok")      # the dump would work
                self.assert_run_leaves(backup)
                self.assert_second_try_is_whole(backup)

    def test_a_restore_killed_before_the_load_replaces_no_backup(self):
        backup = self.lost()
        path = ("PUT", "/_api/user/hades/database/alpha_kb")
        started = []

        def kill():
            started[0].kill()
            started[0].wait()

        self.fx.on_request[path] = kill
        self.fx.unanswered.add(path)
        with self.fx.lock:      # no request is worked on before the process is known here
            started.append(self.fx.start("restore", "--database", "alpha_kb", "--as", "alpha_kb",
                                         "--root-password-file", str(self.fx.root_password_file)))
        with started[0] as process:
            process.communicate(timeout=30)
        self.assertEqual(process.returncode, -signal.SIGKILL)
        self.assertEqual((self.fx.databases()["alpha_kb"], self.loads()), ({"collections": {}, "graphs": []}, []))
        self.fx.on_request.clear()
        self.fx.unanswered.clear()
        self.assert_run_leaves(backup)
        self.assert_second_try_is_whole(backup)

    def test_nothing_of_an_unfinished_name_is_pruned(self):
        backup = self.lost()
        today = datetime.now(timezone.utc)
        kept = [self.add_backup("alpha_kb", today - timedelta(days=days)) for days in range(1, 40)]
        failed = self.add_backup("alpha_kb", today - timedelta(days=50), ok=False)
        self.fx.plan("alpha_kb", "short")
        self.assertEqual(self.restore("--run", backup.parent.name).returncode, 1)
        self.fx.plan("alpha_kb", "ok")
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertEqual([p for p in (backup, *kept, failed) if not p.exists()], [])

    def test_a_clean_restore_leaves_no_mark(self):
        backup = self.lost()
        done = self.restore()
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertEqual(list(self.mark().parent.iterdir()), [])
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.assertNotEqual(self.good(), [backup])      # a proven copy is backed up as any database

    def test_a_mark_goes_when_its_database_is_gone(self):
        self.lost()
        self.fx.plan("alpha_check", "fail")
        self.assertEqual(self.restore(as_name="alpha_check").returncode, 1)
        self.assertTrue(self.mark("alpha_check").exists())
        self.drop("alpha_check")
        done = self.fx.run("run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse(self.mark("alpha_check").exists())
        self.assertNotIn("alpha_check", self.status()["databases"])

    def test_a_mark_that_cannot_be_removed_fails_the_run(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        self.mark("gone_kb").mkdir(parents=True, mode=0o700)
        self.mark().parent.chmod(0o700)
        self.assertEqual(self.fx.run("run").returncode, 1)
        self.assertIn("unfinished-restores/gone_kb: ", self.status()["prune_errors"][0])

    def test_a_person_who_keeps_the_copy_removes_the_mark(self):
        self.lost()
        self.fx.plan("alpha_kb", "short")
        self.assertEqual(self.restore().returncode, 1)
        self.fx.plan("alpha_kb", "ok")
        self.mark().unlink()
        self.assertEqual(self.fx.run("run").returncode, 0)

    def test_a_restore_that_made_nothing_leaves_no_mark(self):
        self.lost()
        self.fx.forced[("POST", "/_api/database")] = (409, {})
        self.assertEqual(self.restore().returncode, 2)
        self.assertEqual(list(self.mark().parent.iterdir()), [])

    def test_a_refused_second_restore_leaves_the_mark(self):
        self.lost()
        self.fx.plan("alpha_kb", "fail")
        self.assertEqual(self.restore().returncode, 1)
        self.assertEqual(self.restore().returncode, 2)      # the name exists
        self.assertTrue(self.mark().exists())

    def test_a_mark_that_cannot_be_written_stops_the_restore_before_the_create(self):
        self.lost()
        self.mark().mkdir(parents=True, mode=0o700)
        self.mark().parent.chmod(0o700)
        self.assert_untouched(self.restore(), "unfinished-restores")

    def test_a_mark_that_stays_after_a_clean_restore_is_told(self):
        self.lost()
        tool = load_tool()
        with mock.patch.object(tool, "clear_mark", side_effect=OSError(errno.EIO, "a fake fault")):
            text = self.error(self.run_here(tool, "restore", "--database", "alpha_kb", "--as", "alpha_kb",
                                            "--root-password-file", str(self.fx.root_password_file)))
        self.assertIn("'alpha_kb' is restored and matches the backup", text)
        self.assertIn(str(self.mark()), text)
        self.assertNotIn("removes it by hand", text)

    def test_a_run_that_meets_a_restore_says_so_and_the_check_goes_by_age(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        before = self.status()
        self.fx.plan("alpha_check", "hang")
        with self.fx.start("restore", "--database", "alpha_kb", "--as", "alpha_check",
                           "--root-password-file", str(self.fx.root_password_file)) as process:
            deadline = time.monotonic() + 30
            while len(self.fx.running()) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            skipped = self.fx.run("run")
            second = self.restore(as_name="alpha_other")
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=30)
        self.assertEqual(skipped.returncode, 2, skipped.stdout)
        self.assertIn("a restore is going on", self.fx.data(skipped)["refused"])
        self.assertEqual(second.returncode, 2)
        self.assertIn("a restore is going on", self.fx.data(second)["refused"])
        self.assertNotIn("alpha_other", self.fx.databases())
        # The skipped run left no record, so only the age can speak, and it does.
        self.assertEqual(self.status(), before)
        self.assertEqual(self.fx.run("check").returncode, 0)
        old = datetime.now(timezone.utc) - timedelta(hours=37)
        for name in ("alpha_kb", "beta_kb"):
            self.date(self.fx.latest(name), old)
        late = self.fx.run("check")
        self.assertEqual((late.returncode, self.fx.data(late)["stale"]), (1, ["alpha_kb", "beta_kb"]))

    def test_a_restore_that_meets_a_run_is_refused(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        with open(self.fx.backup_dir / ".lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assert_untouched(self.restore(as_name="alpha_check"), "another run holds the lock")


class InitAccountTest(RootCommandTest):
    MAKE = ("POST", "/_api/user")
    RESET = ("PATCH", "/_api/user/hades_backup")
    SYSTEM = ("PUT", "/_api/user/hades_backup/database/_system")
    ALL = ("PUT", "/_api/user/hades_backup/database/%2A")
    MARK = {"made_by": "hades-backup"}

    def setUp(self):
        super().setUp()
        # The account that is there was made by an earlier init-account.
        self.fx.extras["hades_backup"] = self.MARK

    def init(self, *extra, tool=None):
        args = ["init-account", "--root-password-file", str(self.fx.root_password_file), *extra]
        return self.run_here(tool, *args) if tool else self.fx.run(*args)

    def new_server(self):
        """As before the first init-account: no account and no password file."""
        del self.fx.users["hades_backup"], self.fx.extras["hades_backup"]
        self.fx.password_file.unlink()

    def files(self):
        return sorted(p.name for p in self.fx.root.iterdir() if "password" in p.name)

    def test_init_account_makes_a_read_only_account_and_a_private_file(self):
        self.new_server()
        done = self.init()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.writes(), [self.MAKE, self.SYSTEM, self.ALL])
        bodies = [r["body"] for r in self.fx.requests() if r["method"] in self.WRITES]
        password = self.fx.password_file.read_text().strip()
        self.assertTrue(bodies[0] == {"user": "hades_backup", "passwd": password, "active": True,
                                      "extra": {"made_by": "hades-backup"}},
                        "the account was not made with the password in the file")
        self.assertEqual(bodies[1:], [{"grant": "ro"}, {"grant": "ro"}])
        self.assertEqual(self.fx.grants(), {("hades_backup", "_system"): "ro", ("hades_backup", "*"): "ro"})
        self.assertGreaterEqual(len(password), 43)
        self.assertEqual(stat.S_IMODE(self.fx.password_file.lstat().st_mode), 0o600)
        self.assertEqual(self.files(), ["backup-password", "root-password"])
        self.assertEqual(self.fx.data(done), {"user": "hades_backup", "created": True,
                                              "grants": {"_system": "ro", "*": "ro"},
                                              "password_file": str(self.fx.password_file)})
        self.assertEqual(self.fx.run("run").returncode, 0)

    def assert_not_reset(self, account, text):
        """Refused after the 409, which wrote nothing: no reset, no grant, and the old file."""
        old, users = self.fx.password_file.read_text(), dict(self.fx.users)
        self.fx.request_log.clear()
        self.fx.env["HADES_BACKUP_USER"] = account
        done = self.init()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        refused = self.fx.data(done)["refused"]
        self.assertIn(text, refused)
        self.assertNotIn("new password", refused)
        self.assertEqual((self.writes(), self.fx.grants()), ([self.MAKE], {}))
        self.assertTrue(self.fx.users == users, "a password on the server was changed")
        self.assertTrue(self.fx.password_file.read_text() == old, "the password file was changed")
        self.assertEqual(self.files(), ["backup-password", "root-password"])
        return refused

    def test_an_account_that_init_account_did_not_make_is_refused(self):
        self.fx.users["laptop"] = "fake-laptop-password"
        text = self.assert_not_reset("laptop", "the account laptop exists and was not made by init-account")
        self.assertIn("HADES_BACKUP_USER", text)
        self.assertIn("remove that one by hand", text)

    def test_an_account_with_another_mark_is_refused(self):
        for extra in ({"made_by": "somebody"}, {"made_by": None}, {"name": "hades-backup"}, "hades-backup",
                      ["made_by"], [["made_by", "hades-backup"]], None):
            with self.subTest(extra=extra):
                self.fx.extras["laptop"] = extra
                self.assert_not_reset("laptop", "was not made by init-account")

    def test_an_account_that_cannot_be_looked_at_is_refused(self):
        path = ("GET", "/_api/user/hades_backup")
        for code in (404, 500):
            with self.subTest(code=code):
                self.fx.forced[path] = (code, {"extra": self.MARK})
                self.assert_not_reset("hades_backup", f"ArangoDB answered {code} to GET /_api/user/hades_backup")
        self.fx.forced[path] = (200, {})
        self.assert_not_reset("hades_backup", "was not made by init-account")
        self.fx.forced.clear()
        self.fx.unanswered.add(path)
        self.assert_not_reset("hades_backup", "ArangoDB did not answer")

    def test_init_account_resets_an_account_that_exists(self):
        self.new_server()
        self.assertEqual(self.init().returncode, 0)
        first = self.fx.password_file.read_text()
        self.fx.request_log.clear()
        self.fx.grant_map.clear()
        done = self.init()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.writes(), [self.MAKE, self.RESET, self.SYSTEM, self.ALL])
        password = self.fx.password_file.read_text()
        self.assertFalse(password == first, "the password is still the old one")
        [reset] = [r["body"] for r in self.fx.requests() if r["method"] == "PATCH"]
        self.assertTrue(reset == {"passwd": password.strip(), "active": True},
                        "the account was not reset with the password in the file")
        self.assertEqual(self.fx.grants(), {("hades_backup", "_system"): "ro", ("hades_backup", "*"): "ro"})
        self.assertFalse(self.fx.data(done)["created"])
        self.assertEqual(self.fx.run("run").returncode, 0)

    def test_init_account_refuses_root_and_hades(self):
        for user in ("root", "hades"):
            with self.subTest(user=user):
                self.fx.env["HADES_BACKUP_USER"] = user
                self.assert_untouched(self.init(), user, "init-account")
        self.assertEqual(self.fx.requests(), [])

    def test_init_account_refuses_a_name_that_no_request_can_hold(self):
        self.new_server()
        conf = self.fx.root / "backup.conf"
        for name in (".", "..", "a/b", "a\nb", "a\x7fb", "a\x00b", os.fsdecode(b"a\xff")):
            with self.subTest(name=name):
                if "\x00" in name:
                    # No environment can hold it, but the settings file can.
                    del self.fx.env["HADES_BACKUP_USER"]
                    conf.write_text(f"HADES_BACKUP_USER={name}\n")
                    conf.chmod(0o600)
                    self.fx.env["HADES_BACKUP_CONF"] = str(conf)
                else:
                    self.fx.env["HADES_BACKUP_USER"] = name
                done = self.init()
                self.assert_untouched(done, f"the account name {name!r} cannot be used in a request", "init-account")
                self.assertNotIn("\n", self.fx.data(done)["refused"])
                self.assertEqual(self.files(), ["root-password"])
                self.assertFalse(self.fx.root_password in done.stdout + done.stderr, "a password was printed")
        self.assertEqual(self.fx.requests(), [])

    def test_init_account_refuses_an_empty_name(self):
        self.new_server()
        self.fx.env["HADES_BACKUP_USER"] = ""
        self.assert_untouched(self.init(), "HADES_BACKUP_USER must be an account name", "init-account")
        self.assertEqual((self.fx.requests(), self.files()), ([], ["root-password"]))

    def test_init_account_refuses_before_any_write(self):
        old = self.fx.password_file.read_text()
        text = "no root password: set ARANGO_ROOT_PASSWORD or name --root-password-file"
        self.assert_untouched(self.fx.run("init-account"), text, "init-account")
        self.assert_untouched(self.fx.run("init-account", env={"ARANGO_ROOT_PASSWORD": "fake-wrong-password"}),
                              "refused the login for root", "init-account")
        self.assertEqual(self.fx.password_file.read_text(), old)
        for place, text in (("absent/password", "absent"), ("bin", "bin is not a file")):
            self.fx.env["HADES_BACKUP_PASSWORD_FILE"] = str(self.fx.root / place)
            with self.subTest(place=place):
                self.assert_untouched(self.init(), text, "init-account")
        (self.fx.root / "open").mkdir()
        (self.fx.root / "open").chmod(0o777)
        self.fx.env["HADES_BACKUP_PASSWORD_FILE"] = str(self.fx.root / "open" / "password")
        self.assert_untouched(self.init(), "can be written by others", "init-account")
        self.assertEqual(self.files(), ["backup-password", "root-password"])

    def test_init_account_does_not_replace_the_root_password_file(self):
        for place in (self.fx.root_password_file, self.fx.root / "linked"):
            self.fx.env["HADES_BACKUP_PASSWORD_FILE"] = str(place)
            with self.subTest(place=place.name):
                self.assert_untouched(self.init(), "holds the root password", "init-account")
            (self.fx.root / "linked").unlink(missing_ok=True)
            (self.fx.root / "linked").symlink_to(self.fx.root_password_file)
        self.assertEqual(self.fx.root_password_file.read_text().strip(), self.fx.root_password)

    def test_a_full_disk_leaves_the_account_alone(self):
        tool = load_tool()
        old = self.fx.password_file.read_text()
        with mock.patch.object(tool.os, "fsync", side_effect=OSError(errno.ENOSPC, "a fake full disk")):
            text = self.error(self.init(tool=tool))
        self.assertIn("a fake full disk", text)
        self.assertNotIn("init-account again", text)
        self.assertNotIn("new password", text)
        self.assertEqual((self.writes(), self.fx.password_file.read_text()), ([], old))

    def assert_told_to_run_again(self, done):
        """The server has, or may have, a password that is in no file."""
        text = self.error(done)
        self.assertIn("not in the password file", text)
        self.assertIn("Run init-account again", text)
        self.assertEqual(self.files(), ["backup-password", "root-password"])
        for secret in (self.fx.root_password, self.fx.password, self.fx.users["hades_backup"]):
            self.assertFalse(secret in done.stdout + done.stderr, "a password was printed")
        return text

    def test_a_failure_after_the_password_was_set_says_run_it_again(self):
        old = self.fx.password_file.read_text()
        for call in (self.SYSTEM, self.ALL):
            for forced in (True, False):
                with self.subTest(call=call, forced=forced):
                    self.fx.forced = {call: (500, {})} if forced else {}
                    self.fx.unanswered = set() if forced else {call}
                    text = self.assert_told_to_run_again(self.init())
                    self.assertIn("the account hades_backup has a new password", text)
                    self.assertEqual(self.fx.password_file.read_text(), old)
        self.fx.forced, self.fx.unanswered = {}, set()
        self.assertEqual(self.init().returncode, 0)
        self.assertEqual(self.fx.run("run").returncode, 0)

    def test_a_password_that_may_have_been_set_says_run_it_again(self):
        self.fx.unanswered.add(self.RESET)
        self.assertIn("may have a new password", self.assert_told_to_run_again(self.init()))
        self.fx.unanswered.clear()
        self.fx.forced[self.RESET] = (500, {})
        self.assertIn("may have a new password", self.assert_told_to_run_again(self.init()))
        self.fx.forced = {self.MAKE: (500, {})}
        text = self.assert_told_to_run_again(self.init())
        self.assertIn("may have a new password", text)
        self.assertIn("ArangoDB answered 500 to POST /_api/user", text)

    def test_a_file_that_cannot_be_moved_in_says_run_it_again(self):
        tool = load_tool()
        with mock.patch.object(tool.os, "replace", side_effect=OSError("a fake fault")):
            text = self.assert_told_to_run_again(self.init(tool=tool))
        self.assertIn("backup-password was not changed", text)
        self.assertIn("a fake fault", text)

    def test_a_file_that_is_in_place_but_not_synced_is_not_called_lost(self):
        tool = load_tool()
        real = os.fsync

        def no_folder(handle):
            if stat.S_ISDIR(os.fstat(handle).st_mode):
                raise OSError("a fake fault")
            real(handle)

        with mock.patch.object(tool.os, "fsync", no_folder):
            text = self.error(self.init(tool=tool))
        self.assertIn("backup-password is the new file", text)
        self.assertNotIn("not in the password file", text)
        self.assertEqual(self.fx.run("run").returncode, 0)

    def test_a_stop_after_the_password_was_set_says_run_it_again(self):
        tool = load_tool()
        real = tool.Arango.request

        def stopped(arango, method, path, body=None):
            if (method, path) == self.SYSTEM:
                raise KeyboardInterrupt
            return real(arango, method, path, body)

        with mock.patch.object(tool.Arango, "request", stopped):
            text = self.assert_told_to_run_again(self.init(tool=tool))
        self.assertIn("stopped before it finished", text)

    def test_a_link_in_the_place_of_the_password_file_is_replaced(self):
        victim = self.fx.root / "victim"
        victim.write_text("keep me")
        self.fx.password_file.unlink()
        self.fx.password_file.symlink_to(victim)
        self.assertEqual(self.init().returncode, 0)
        self.assertFalse(self.fx.password_file.is_symlink())
        self.assertEqual(victim.read_text(), "keep me")

    def test_an_error_that_quotes_a_password_is_masked(self):
        # Neither password has been near a tool here, so run_tool() has not named it.
        tool = load_tool()

        def quoting(arango, method, path, body=None):
            if method == "POST":
                raise OSError(f"a fake fault: {self.fx.root_password} {body['passwd']}")
            return 200, {"result": [{"user": "root"}]}

        self.fx.env["ARANGO_ROOT_PASSWORD"] = self.fx.root_password
        out, err = io.StringIO(), io.StringIO()
        with self.fx.in_process(), mock.patch.object(tool.Arango, "request", quoting), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(tool.main(["init-account"]), 1)
        for text in (out.getvalue(), err.getvalue()):
            self.assertTrue("a fake fault: *** ***." in text, "a password was printed")

    def test_no_root_command_prints_a_password(self):
        seen = [self.init()]
        self.assertEqual(self.fx.run("run").returncode, 0)
        seen.append(self.init())
        new = self.fx.password_file.read_text().strip()
        for name, outcome in (("copy_ok", "ok"), ("copy_leak", "leak"), ("copy_short", "short")):
            self.fx.plan(name, outcome)
            seen.append(self.fx.run("restore", "--database", "alpha_kb", "--as", name,
                                    env={"ARANGO_ROOT_PASSWORD": self.fx.root_password}))
        self.assertEqual([done.returncode for done in seen], [0, 0, 0, 1, 1])
        self.assertIn("could not log in with password ***", self.fx.data(seen[3])["error"])
        text = "".join(done.stdout + done.stderr for done in seen)
        lines = json.dumps([call["argv"] for call in self.fx.calls()])
        for secret in (self.fx.root_password, self.fx.password, new):
            self.assertFalse(secret in text, "a password was printed")
            self.assertFalse(secret in lines, "a password was on a command line")


class FakesTest(BackupTest):
    def test_a_missing_fake_stops_the_test_before_the_script(self):
        for name in ("arangodump", "arangorestore", "systemctl"):
            fx = self.fixture()
            (fx.bin / name).unlink()
            with self.subTest(name=name), mock.patch("subprocess.Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, name):
                    fx.run("run")
                with self.assertRaisesRegex(RuntimeError, name), fx.in_process():
                    self.fail("the guard let an in-process call through")
                popen.assert_not_called()

    def test_a_real_path_stops_the_test_before_the_script(self):
        for env in ({"PATH": "/usr/bin:/bin"}, {"HADES_BACKUP_SOCKET": "/run/arangodb3/arangodb.sock"}):
            with self.subTest(env=env), mock.patch("subprocess.Popen") as popen:
                with self.assertRaises(RuntimeError):
                    self.fx.run("run", env=env)
                popen.assert_not_called()

    def test_a_path_that_climbs_out_stops_the_test_before_the_script(self):
        # The script takes the `..` out of a path, so the guard has to as well.
        outside = f"{self.fx.root}/../elsewhere"
        for name in ("HADES_BACKUP_DIR", "HADES_BACKUP_SOCKET", "HADES_BACKUP_PASSWORD_FILE", "HADES_BACKUP_CONF"):
            with self.subTest(name=name), mock.patch("subprocess.Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, name):
                    self.fx.run("run", env={name: outside})
                popen.assert_not_called()
        self.fx.guard({**self.fx.env, "HADES_BACKUP_DIR": f"{self.fx.root}/x/../backups"})

    def test_a_command_past_its_time_can_clean_up_before_it_is_killed(self):
        script, note = self.fx.root / "slow.py", self.fx.root / "note"
        for source, code in (("def end(*_):\n    open(sys.argv[1], 'w').write('cleaned up')\n    sys.exit(3)\n", 3),
                             ("end = signal.SIG_IGN\n", -signal.SIGKILL)):
            script.write_text(f"import signal, sys, time\n{source}signal.signal(signal.SIGTERM, end)\n"
                              "print('ready', flush=True)\ntime.sleep(600)\n")
            with self.subTest(code=code):
                started = []
                real = subprocess.Popen

                def popen(*args, **more):
                    started.append(real(*args, **more))
                    return started[-1]

                with mock.patch("subprocess.Popen", popen), self.assertRaises(subprocess.TimeoutExpired):
                    run_and_stop([sys.executable, str(script), str(note)], dict(os.environ), seconds=2, grace=2)
                self.assertEqual(started[0].returncode, code)
        self.assertEqual(note.read_text(), "cleaned up")
        script.write_text("import sys\nprint('out')\nprint('err', file=sys.stderr)\nsys.exit(4)\n")
        done = run_and_stop([sys.executable, str(script)], dict(os.environ), seconds=30, grace=1)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (4, "out\n", "err\n"))

    def test_the_tripwires_fail_a_test(self):
        fx = Fixture()
        subprocess.run([str(fx.bin / "systemctl"), "stop", "x"], env=fx.env, capture_output=True)
        with self.assertRaisesRegex(AssertionError, "systemctl"):
            fx.close()
        tool = load_tool()
        fx = Fixture()
        with fx.in_process():
            tool.Arango(fx.socket, "root", fx.root_password).request("DELETE", "/_api/database/alpha_kb")
        with self.assertRaisesRegex(AssertionError, "DELETE"):
            fx.close()

    def test_the_restore_fake_loads_a_dump_the_server_can_describe(self):
        self.assertEqual(self.fx.run("run").returncode, 0)
        tool = load_tool()
        cfg = tool.load_config(self.fx.env)
        dump = str(self.fx.latest("alpha_kb") / "dump")
        with self.fx.in_process():
            root = tool.Arango(self.fx.socket, "root", self.fx.root_password)

            def restore(name, outcome):
                self.fx.plan(name, outcome)
                self.assertEqual(root.request("POST", "/_api/database", {"name": name})[0], 201)
                done = tool.run_tool("arangorestore", ["--include-system-collections", "true",
                                                       "--input-directory", dump],
                                     cfg, "root", self.fx.root_password, name, timeout_s=30)
                count = root.request("GET", f"/_db/{name}/_api/collection/links/count")
                return done.returncode, count[1].get("count")

            missing = tool.run_tool("arangorestore", ["--input-directory", dump], cfg, "root",
                                    self.fx.root_password, "never_made", timeout_s=30)
            self.assertEqual(missing.returncode, 1)
            self.assertNotIn("never_made", self.fx.databases())
            self.assertEqual(restore("copy_a", "ok"), (0, 1))
            self.assertEqual(restore("copy_b", "short"), (0, 0))
            self.assertEqual(restore("copy_c", "fail"), (1, None))
            self.assertEqual(root.request("POST", "/_api/database", {"name": "copy_a"})[0], 409)
            graphs = root.request("GET", "/_db/copy_a/_api/gharial")[1]["graphs"]
            self.assertEqual([g["name"] for g in graphs], ["notes_graph"])
            indexes = root.request("GET", "/_db/copy_a/_api/index?collection=notes")[1]["indexes"]
            self.assertEqual([i["type"] for i in indexes], ["primary", "persistent"])
            self.assertEqual(root.request("POST", "/_api/user", {"user": "reader", "passwd": "x"})[0], 201)
            self.assertEqual(root.request("PATCH", "/_api/user/reader", {"passwd": "y"})[0], 200)
            self.assertEqual(root.request(
                "PUT", "/_api/user/reader/database/copy_a", {"grant": "none"})[0], 200)
            names = [u["user"] for u in root.request("GET", "/_api/user")[1]["result"]]
        self.assertIn("reader", names)
        self.assertEqual(self.fx.grants(), {("reader", "copy_a"): "none"})


if __name__ == "__main__":
    unittest.main()

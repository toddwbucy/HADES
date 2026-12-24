"""hades-backup against a fake ArangoDB and fake tools; no server, no real unit (s33)."""
import contextlib
import errno
import fcntl
import gzip
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backup_fakes import Fixture, load_tool  # noqa: E402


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

    def assert_refused(self, done, text):
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        envelope = json.loads(done.stdout)
        self.assertEqual((envelope["success"], envelope["command"]), (False, "run"))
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
        self.assertEqual(self.written(), [])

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
        self.assert_refused(self.fx.run("run", env={"HADES_BACKUP_SOCKET": absent}),
                            f"ArangoDB did not answer on {absent}")

    def test_a_second_run_at_the_same_time_is_refused(self):
        with open(self.fx.backup_dir / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assert_refused(self.fx.run("run"), "another run")
        self.assertEqual(self.written(), [".lock"])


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
            self.assertIsNotNone(found["alpha_kb"].finished)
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
        for name in ("runs", "export"):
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
        with self.assertRaisesRegex(OSError, "secret is still the old file.*a fake fault"), \
                mock.patch.object(tool.os, "replace", side_effect=OSError("a fake fault")), \
                tool.private_file(folder, "secret", b"two"):
            pass
        self.assertEqual((path.read_bytes(), self.written()), (b"one", ["secret"]))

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
                if name == "open" and args[0] != self.fx.password_file:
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

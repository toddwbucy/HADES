"""Process cleanup contracts; only subprocess groups created by these tests."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import signal

spec = importlib.util.spec_from_file_location("runner", Path(__file__).parents[1] / "test_isolated_database.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class CleanupTests(unittest.TestCase):
    def test_exited_leader_does_not_skip_live_descendant(self):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            program = "import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); open(sys.argv[1],'w').close()"
            child = subprocess.Popen([sys.executable, "-c", program, str(ready)], start_new_session=True)
            try:
                self.assertEqual(child.wait(timeout=5), 0)
                self.assertTrue(ready.exists())
                self.assertTrue(runner.group_running(child.pid))
                runner.stop_group(child)
                self.assertFalse(runner.group_running(child.pid))
            finally:
                runner.stop_group(child)

    def test_live_group_escalates_after_leader_exits(self):
        child = mock.Mock(pid=12345)
        child.poll.return_value = 0
        with mock.patch.object(runner.os, "killpg") as kill, \
             mock.patch.object(runner, "group_running", side_effect=[True, False]), \
             mock.patch.object(runner.time, "monotonic", side_effect=[0, 0, 21, 21, 21]), \
             mock.patch.object(runner.time, "sleep"):
            runner.stop_group(child)
        self.assertEqual(kill.call_args_list, [mock.call(12345, signal.SIGTERM), mock.call(12345, signal.SIGKILL)])

    def test_already_gone_group_is_clean(self):
        child = mock.Mock(pid=12345)
        with mock.patch.object(runner.os, "killpg", side_effect=ProcessLookupError):
            runner.stop_group(child)
        child.wait.assert_called_once_with(timeout=1)


FAKE_SERVER = """import http.server, json, os, socketserver, sys
endpoint = sys.argv[sys.argv.index("--server.endpoint") + 1].removeprefix("unix://")

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"version": "fake"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def address_string(self):
        return "unix"

socketserver.UnixStreamServer(endpoint, Handler).serve_forever()
"""

# It fails the stages whose arguments hold a word of FAILS, and sleeps for one of HANGS.
FAKE_CARGO = """import os, sys, time
if "ARANGO_SOCKET" not in os.environ:
    print("ARANGO_TESTS requires ARANGO_SOCKET")
    raise SystemExit(101)
if any(word in sys.argv for word in HANGS):
    time.sleep(60)
raise SystemExit(101 if any(word in sys.argv for word in FAILS) else 0)
"""


class StageTests(unittest.TestCase):
    """The whole runner with a stand-in for the server and one for cargo."""

    def run_all(self, fails=(), hangs=(), limit=30):
        """The exit code, what it said, and results.json."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        for name, program in (("arangod", FAKE_SERVER),
                              ("cargo", f"FAILS, HANGS = {fails!r}, {hangs!r}\n{FAKE_CARGO}")):
            path = folder / name
            path.write_text(f"#!{sys.executable}\n{program}")
            path.chmod(0o755)
        done = subprocess.run([sys.executable, str(Path(runner.__file__)), "--arangod", str(folder / "arangod"),
                               "--command-timeout", str(limit)], capture_output=True, text=True, timeout=120,
                              env={"PATH": f"{folder}:/usr/bin:/bin", "HOME": str(folder)})
        root = Path(done.stdout.splitlines()[0].removeprefix("Isolated test artifacts: "))
        self.assertTrue(root.name.startswith("hades-tests-"), done.stdout)
        self.addCleanup(shutil.rmtree, root)
        return done.returncode, done.stdout + done.stderr, runner.json.loads((root / "results.json").read_text())

    def test_a_run_goes_on_after_a_failed_stage_and_stays_failed(self):
        code, said, results = self.run_all(fails=("home_read", "commands::codebase_"))
        self.assertNotEqual(code, 0)
        self.assertIn("failed stages: database-contracts, codebase", said)
        passed = {name: result["passed"] for name, result in results.items()}
        self.assertEqual(passed, {"strict-prerequisite": True, "graphable-unit": True,
                                  "database-contracts": False, "codebase": False, "cli-lifecycle": True})
        for result in results.values():
            self.assertIn("--no-fail-fast", result["command"])

    def test_a_run_without_a_failure_passes(self):
        code, said, results = self.run_all()
        self.assertEqual((code, len(results)), (0, 5), said)

    def test_a_failed_last_stage_alone_fails_the_run(self):
        code, said, _ = self.run_all(fails=("codebase_lifecycle",))
        self.assertNotEqual(code, 0)
        self.assertIn("failed stages: cli-lifecycle", said)

    def test_a_stage_that_runs_out_of_time_ends_the_run_with_the_names_until_then(self):
        code, said, results = self.run_all(fails=("graphable",), hangs=("home_read",), limit=3)
        self.assertNotEqual(code, 0)
        self.assertIn("stopped in database-contracts", said)
        self.assertIn("failed before it: graphable-unit", said)
        self.assertNotIn("codebase", results)
        self.assertIs(results["database-contracts"]["passed"], False)


class BackupModeTests(unittest.TestCase):
    """The --backup mode's own parts (s33). No server and no container is started."""

    def folder(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_a_tool_wrapper_shares_the_folder_and_names_no_secret(self):
        text = runner.tool_wrapper("arangodump", Path("/tmp/hades-tests-x"), "arangodb@sha256:abc", 1000, 1000)
        self.assertIn("--network none", text)
        self.assertIn("--mount type=bind,src=/tmp/hades-tests-x,dst=/tmp/hades-tests-x", text)
        self.assertIn("--env HADES_BACKUP_TOOL_PASSWORD ", text)
        self.assertNotIn("HADES_BACKUP_TOOL_PASSWORD=", text)
        self.assertIn("--entrypoint arangodump arangodb@sha256:abc", text)
        self.assertTrue(text.rstrip().endswith('"$@"'))

    def test_a_tool_wrapper_passes_arguments_and_password_through_unchanged(self):
        # A stand-in for the docker client: it shows what the wrapper gave it.
        folder = self.folder()
        client = folder / "fake docker"
        client.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                          "print(json.dumps([sys.argv[1:], os.environ.get('HADES_BACKUP_TOOL_PASSWORD')]))\n")
        client.chmod(0o755)
        wrapper = folder / "arangodump"
        wrapper.write_text(runner.tool_wrapper("arangodump", folder, "arangodb@sha256:abc", 1000, 1001, str(client)))
        wrapper.chmod(0o700)
        given = ["--server.password", "@HADES_BACKUP_TOOL_PASSWORD@", "two words", "$HOME", ""]
        # The environment the script builds for a tool, and nothing beyond it.
        done = subprocess.run([str(wrapper), *given], capture_output=True, text=True, timeout=30, check=True,
                              env={"PATH": "/usr/bin:/bin", "LANG": "C", "HADES_BACKUP_TOOL_PASSWORD": "fake-pw"})
        argv, password = runner.json.loads(done.stdout)
        self.assertEqual(argv[-len(given):], given)
        self.assertEqual(argv[argv.index("--user") + 1], "1000:1001")
        self.assertEqual(password, "fake-pw")

    def test_both_wrappers_can_be_started_and_name_the_client_by_its_path(self):
        root = self.folder()
        with self.assertRaisesRegex(RuntimeError, "docker client"):
            runner.write_tool_wrappers(root, str(root))
        client = root / "docker"
        client.touch(mode=0o755)
        folder = runner.write_tool_wrappers(root, str(root))
        for tool in ("arangodump", "arangorestore"):
            self.assertEqual(shutil.which(tool, path=str(folder)), str(folder / tool))
            text = (folder / tool).read_text()
            self.assertIn(f"exec {client} run ", text)
            self.assertIn(f"--entrypoint {tool} {runner.IMAGE} ", text)

    def test_the_tools_are_found_beside_the_server_or_in_its_sibling_bin(self):
        folder = self.folder()
        (folder / "sbin").mkdir()
        (folder / "bin").mkdir()
        server = folder / "sbin/arangod"
        server.touch(mode=0o755)
        with self.assertRaisesRegex(RuntimeError, "arangodump and arangorestore"):
            runner.tool_folder(server)
        (folder / "bin/arangodump").touch(mode=0o755)
        with self.assertRaisesRegex(RuntimeError, "arangodump and arangorestore"):
            runner.tool_folder(server)
        (folder / "bin/arangorestore").touch(mode=0o755)
        self.assertEqual(runner.tool_folder(server), folder.resolve() / "bin")
        for name in ("arangodump", "arangorestore"):
            (folder / "sbin" / name).touch(mode=0o755)
        self.assertEqual(runner.tool_folder(server), folder.resolve() / "sbin")

    def run_contract(self, root, program, results, timeout=30):
        """The runner's part around a stand-in for the contract. Returns what it recorded."""
        contract = root / "contract.py"
        contract.write_text(program)
        env = {"PATH": "/usr/bin:/bin"}
        with mock.patch.object(runner, "BACKUP_CONTRACT", contract), \
             mock.patch.object(runner, "lower_priority"), mock.patch("builtins.print"):
            try:
                runner.run_backup_contract(root, env, Path("/the/tools"), "fake-root-pw", timeout, results)
            finally:
                # The docker client is called with env, so the password stays out of it.
                self.assertEqual(env, {"PATH": "/usr/bin:/bin"})
        return results["backup-contract"]

    def test_the_contract_gets_its_settings_and_its_own_log(self):
        root = self.folder()
        result = self.run_contract(root, "import os, stat\n"
                                   "for name in sorted(os.environ): print(name, os.environ[name], sep='=')\n"
                                   "folder = os.environ['HADES_BACKUP_CONTRACT_ROOT']\n"
                                   "print('mode', oct(stat.S_IMODE(os.stat(folder).st_mode)))\n", {})
        self.assertIs(result["passed"], True)
        said = (root / "backup-contract.log").read_text().splitlines()
        for line in (f"ARANGO_AUTH_SOCKET={root}/arango.sock", "ARANGO_AUTH_ROOT_PASSWORD=fake-root-pw",
                     "ARANGO_AUTH_TESTS=1", f"HADES_BACKUP_CONTRACT_ROOT={root}/backup-contract",
                     "PATH=/the/tools:/usr/bin:/bin", "mode 0o700"):
            self.assertIn(line, said)

    def test_a_failed_contract_is_recorded_and_fails_the_run(self):
        results = {}
        with self.assertRaisesRegex(RuntimeError, "backup-contract.log"):
            self.run_contract(self.folder(), "raise SystemExit(1)\n", results)
        # results.json is what a person reads after the run, so it must agree.
        recorded = results["backup-contract"]
        self.assertEqual((recorded["passed"], recorded["exit_code"]), (False, 1))

    def test_a_contract_that_runs_out_of_time_is_recorded_and_stopped(self):
        results = {}
        with mock.patch.object(runner, "stop_group", side_effect=runner.stop_group) as stop, \
             self.assertRaises(subprocess.TimeoutExpired):
            self.run_contract(self.folder(), "import time\ntime.sleep(60)\n", results, timeout=0.3)
        recorded = results["backup-contract"]
        self.assertIs(recorded["passed"], False)
        self.assertIn("timed out", recorded["error"])
        self.assertFalse(runner.group_running(stop.call_args.args[0].pid))

    def test_backup_is_a_mode_of_its_own(self):
        # Refused by the argument parser, so nothing is made or started. The
        # two patches fail the test if that ever stops being true.
        with mock.patch.object(sys, "argv", ["runner", "--docker", "--accounts", "--backup"]), \
             mock.patch.object(runner.tempfile, "mkdtemp", side_effect=AssertionError("made a folder")), \
             mock.patch.object(runner.subprocess, "Popen", side_effect=AssertionError("started a process")), \
             mock.patch("sys.stderr") as stderr, self.assertRaises(SystemExit) as stopped:
            runner.main()
        self.assertEqual(stopped.exception.code, 2)
        said = "".join(str(call.args[0]) for call in stderr.write.call_args_list)
        self.assertIn("argument --backup: not allowed with argument --accounts", said)


if __name__ == "__main__":
    unittest.main()

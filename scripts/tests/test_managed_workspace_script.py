"""End-to-end tests for scripts/install/thinkpad-managed-workspace.sh.

Each test runs the script against scratch git repositories, a scratch data directory
and stub commands: a fake `hades` that answers from files, and a `systemctl` that
fails, first on PATH, so no run can reach a live unit, database or provider.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "install" / "thinkpad-managed-workspace.sh"
HELPER = SCRIPT.with_name("managed_workspace.py")

FAKE_HADES = """#!/usr/bin/env python3
\"\"\"Answer `ingest` and `db query` as the CLI would, logging every call.\"\"\"
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["FAKE_HADES_LOG"], "a") as log:
    log.write(" ".join(args) + "\\n")
ingested = Path(os.environ["FAKE_HADES_INGESTED"])
if "ingest" in args:
    files = args[args.index("--root") + 2:]
    if ingested.exists():
        # The managed path refuses an existing source without --force.
        data = {"completed": 0, "failed": len(files), "skipped": 0}
        print(json.dumps({"success": False, "command": "ingest", "data": data}))
        sys.exit(1)
    ingested.write_text("yes")
    data = {"completed": len(files), "failed": 0, "skipped": 0,
            "embedding_profile_state": "ready"}
    print(json.dumps({"success": True, "command": "ingest", "data": data}))
elif "query" in args:
    # The hits file maps each question (by a word unique to it) to its results.
    answers = json.loads(Path(os.environ["FAKE_HADES_HITS"]).read_text())
    hits = answers["inventory" if "inventory" in " ".join(args) else "ceiling"]
    print(json.dumps({"success": True, "command": "db.query", "data": {"results": hits}}))
else:
    sys.exit(2)
"""

STUB_SYSTEMCTL = """#!/bin/sh
echo "systemctl $*" >> "$STUB_SYSTEMCTL_LOG"
exit 1
"""

# Per-question results: a pass and a miss for each of the two first-ingest questions.
GOOD_INVENTORY = [{"source_id": "relative-file:specs/db-setup-door.md"}]
GOOD_CEILING = [{"source_id": "relative-file:installation-thinkpad.md"}]
BAD_HITS = [{"source_id": "relative-file:unrelated.md"}]


def answers(inventory, ceiling):
    """Serialize what each question returns, for the fake hades to read."""
    return json.dumps({"inventory": inventory, "ceiling": ceiling})


class ScriptRun(unittest.TestCase):
    """A scratch home for one script run: data, config, stub binaries and git identity."""

    def setUp(self):
        """Create the scratch directories and the environment every run shares."""
        self.root = Path(tempfile.mkdtemp(prefix="mw-script-"))
        os.chmod(self.root, 0o700)
        self.data = self.root / "data"
        self.state = self.data / "managed-workspace" / "state"
        self.state.mkdir(parents=True)
        self.config = self.root / "config"
        self.config.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        stub = self.root / "stub"
        stub.mkdir()
        self.executable(stub / "systemctl", STUB_SYSTEMCTL)
        self.env = {
            "PATH": f"{stub}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.root),
            "STUB_SYSTEMCTL_LOG": str(self.root / "systemctl.log"),
            "HADES_MW_DATA": str(self.data),
            "HADES_MW_CONFIG_DIR": str(self.config),
            "HADES_MW_UNIT_DIR": str(self.root / "units"),
            "HADES_MW_BIN_DIR": str(self.bin),
            "HADES_MW_YAML": str(self.config / "hades.yaml"),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }

    def tearDown(self):
        """Remove the scratch tree."""
        shutil.rmtree(self.root)

    def executable(self, path, text):
        """Write an executable file and return its path."""
        path.write_text(text)
        path.chmod(0o755)
        return path

    def git(self, repo, *argv):
        """Run git in REPO with the scratch identity and return its stdout."""
        return subprocess.run(["git", "-C", str(repo), *argv], env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self, repo, files):
        """Write FILES (relative path to text) into REPO, commit them, return the SHA."""
        for relative, text in files.items():
            path = repo / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", "fixture")
        return self.git(repo, "rev-parse", "HEAD")

    def run_script(self, *argv, script=SCRIPT, **env):
        """Run the installer with the scratch environment; return (exit code, output)."""
        result = subprocess.run(["bash", str(script), *argv], env={**self.env, **env},
                                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                timeout=60)
        return result.returncode, result.stdout + result.stderr


class CheckoutFixture(ScriptRun):
    """A scratch checkout and installer repository for install-main runs."""

    def setUp(self):
        """Build a repository whose installer commit changes services/ after main."""
        super().setUp()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git(self.repo, "init", "-q", "-b", "main")
        self.main_commit = self.commit(self.repo, {
            "services/embedding/verified_server.py": "main\n",
            "scripts/check_daemon_ready.py": "ready\n",
            "scripts/install/managed_workspace.py": HELPER.read_text(),
            "scripts/install/thinkpad-managed-workspace.sh": SCRIPT.read_text(),
        })
        self.installer_commit = self.commit(self.repo, {
            "services/embedding/verified_server.py": "main plus the SIGTERM fix\n",
        })
        self.script = self.repo / "scripts/install/thinkpad-managed-workspace.sh"
        self.checkout = self.root / "checkout"
        self.git(self.root, "clone", "-q", str(self.repo), str(self.checkout))
        # The executables count as installed, so only the checkout decides the state.
        (self.state / "install-main.checked").write_text("backup\n")
        self.env.update(HADES_MW_CHECKOUT=str(self.checkout),
                        HADES_MW_MAIN_COMMIT=self.main_commit)
        # install-main now checks the extractor unit whenever it has work to do.
        units = self.root / "units"
        units.mkdir()
        (units / "hades-extractor.service").write_text(
            "[Service]\nExecStart=%h/.local/bin/hades-extractor\n")


class CheckoutPin(CheckoutFixture):
    """install-main holds the checkout's services tree at the installer's own commit."""

    def head(self):
        """Return the checkout's HEAD commit."""
        return self.git(self.checkout, "rev-parse", "HEAD")

    def install_main(self, *flags):
        """Run install-main from the scratch repository's copy of the script."""
        return self.run_script(*flags, "install-main", script=self.script)

    def test_a_checkout_at_main_is_brought_to_the_installer_commit(self):
        """A checkout at main lacks this PR's services/ and is fast-forwarded to it."""
        self.git(self.checkout, "reset", "-q", "--hard", self.main_commit)
        code, out = self.install_main("--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn("== install-main (", out)
        self.assertNotIn("already done", out)
        code, out = self.install_main()
        self.assertEqual(code, 0, out)
        self.assertIn("install-main: done", out)
        self.assertEqual(self.head(), self.installer_commit)

    def test_a_checkout_at_the_installer_commit_is_done(self):
        """A checkout equal to the installer's commit, with main as ancestor, passes."""
        code, out = self.install_main()
        self.assertEqual(code, 0, out)
        self.assertIn("install-main: already done", out)

    def test_local_changes_outside_the_pinned_paths_do_not_block(self):
        """An uncommitted installer copy in the checkout does not stop the merge."""
        self.git(self.checkout, "reset", "-q", "--hard", self.main_commit)
        (self.checkout / "scripts/install/managed_workspace.py").write_text("# edited\n")
        code, out = self.install_main()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.head(), self.installer_commit)

    def test_a_local_change_the_installer_commit_also_changes_is_refused_by_name(self):
        """A local edit to a file the sync would rewrite is named, kept, and not merged."""
        helper = "scripts/install/managed_workspace.py"
        self.installer_commit = self.commit(self.repo, {helper: "# the installer's\n"})
        self.git(self.checkout, "reset", "-q", "--hard", self.main_commit)
        (self.checkout / helper).write_text("# edited\n")
        (self.checkout / "notes.txt").write_text("untracked, unrelated\n")
        code, out = self.install_main()
        self.assertEqual(code, 1, out)
        self.assertIn(f"local changes to files this script's commit changes: {helper}", out)
        self.assertNotIn("notes.txt", out)
        self.assertEqual(self.head(), self.main_commit)
        self.assertEqual((self.checkout / helper).read_text(), "# edited\n")
        self.assertEqual(self.git(self.checkout, "stash", "list"), "")

    def test_local_changes_under_services_are_refused(self):
        """An uncommitted change to the checkout's services/ is a refusal, not a merge."""
        self.git(self.checkout, "reset", "-q", "--hard", self.main_commit)
        (self.checkout / "services/embedding/verified_server.py").write_text("local\n")
        code, out = self.install_main()
        self.assertEqual(code, 1, out)
        self.assertIn("local changes under services/", out)
        self.assertEqual(self.head(), self.main_commit)

    def test_an_installer_without_main_is_blocked(self):
        """An installer commit that lacks main's commit cannot pin services/."""
        self.git(self.repo, "checkout", "-q", "-b", "side", self.main_commit)
        side = self.commit(self.repo, {"unrelated.txt": "x\n"})
        self.git(self.repo, "checkout", "-q", "main")
        code, out = self.run_script("install-main", script=self.script,
                                    HADES_MW_MAIN_COMMIT=side)
        self.assertEqual(code, 1, out)
        self.assertIn("does not contain", out)

    def test_local_changes_in_the_installer_services_are_blocked(self):
        """The installer's services/ must be committed, since its commit is the pin."""
        (self.repo / "services/embedding/verified_server.py").write_text("uncommitted\n")
        code, out = self.install_main()
        self.assertEqual(code, 1, out)
        self.assertIn("local changes", out)


class IngestGates(ScriptRun):
    """ingest is done only once both query gates pass, and a re-run never re-ingests."""

    def setUp(self):
        """Stage a finished desk move, a clean corpus and the fake hades."""
        super().setUp()
        (self.state / "move-desk.done").write_text("record\n")
        (self.config / "daemon.env").write_text("")
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.git(self.corpus, "init", "-q", "-b", "main")
        self.commit(self.corpus, {"specs/db-setup-door.md": "door\n",
                                  "installation-thinkpad.md": "laptop\n"})
        self.hits = self.root / "hits.json"
        self.log = self.root / "hades.log"
        self.executable(self.bin / "hades", FAKE_HADES)
        self.env.update(HADES_MW_CHECKOUT=str(self.root),
                        HADES_MW_CORPUS=str(self.corpus),
                        FAKE_HADES_LOG=str(self.log), FAKE_HADES_HITS=str(self.hits),
                        FAKE_HADES_INGESTED=str(self.root / "ingested"))

    def calls(self, verb):
        """Count the fake hades calls whose arguments include VERB."""
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return sum(verb in line.split() for line in lines)

    def test_a_failed_gate_leaves_ingest_undone_and_a_rerun_only_requeries(self):
        """A missed question keeps ingest pending, and the re-run only asks again."""
        self.hits.write_text(answers(BAD_HITS, BAD_HITS))
        code, out = self.run_script("ingest")
        self.assertEqual(code, 1, out)
        self.assertFalse((self.state / "ingest.done").exists(), out)
        self.assertEqual(self.calls("ingest"), 1)

        code, out = self.run_script("--dry-run", "ingest")
        self.assertIn("== ingest (ingested, query gates not passed)", out)

        self.hits.write_text(answers(GOOD_INVENTORY, GOOD_CEILING))
        code, out = self.run_script("ingest")
        self.assertEqual(code, 0, out)
        self.assertIn("ingest: done", out)
        self.assertTrue((self.state / "ingest.done").exists())
        self.assertEqual(self.calls("ingest"), 1)
        self.assertEqual(self.calls("query"), 4)

    def assert_one_gate_alone_blocks(self, inventory, ceiling):
        """With only one question answered, ingest stays pending and is not repeated."""
        self.hits.write_text(answers(inventory, ceiling))
        code, out = self.run_script("ingest")
        self.assertEqual(code, 1, out)
        self.assertFalse((self.state / "ingest.done").exists(), out)
        self.assertEqual(self.calls("query"), 2)

        code, out = self.run_script("ingest")
        self.assertEqual(code, 1, out)
        self.assertFalse((self.state / "ingest.done").exists(), out)
        self.assertEqual(self.calls("ingest"), 1)
        self.assertEqual(self.calls("query"), 4)

    def test_inventory_passing_while_the_ceiling_fails_blocks_ingest(self):
        """The ceiling gate holds on its own when the inventory question passes."""
        self.assert_one_gate_alone_blocks(GOOD_INVENTORY, BAD_HITS)

    def test_ceiling_passing_while_the_inventory_fails_blocks_ingest(self):
        """The inventory gate holds on its own when the ceiling question passes."""
        self.assert_one_gate_alone_blocks(BAD_HITS, GOOD_CEILING)


class ExtractorUnitCheck(CheckoutFixture):
    """install-main refuses before acting unless the user extractor unit runs the Rust binary."""

    GOOD = "[Service]\nEnvironmentFile=%h/.config/hades/extractor.env\n" \
           "ExecStart=%h/.local/bin/hades-extractor\n"

    def setUp(self):
        """Start from a checkout with no recorded install-main state."""
        super().setUp()
        (self.state / "install-main.checked").unlink()
        (self.root / "units" / "hades-extractor.service").unlink()
        # Executables that hash as the prior build make install-main pending, not
        # blocked, so the run reaches the step's first action.
        hashes = {}
        for name in ("hades", "hades-viewer"):
            (self.bin / name).write_text(f"#!/bin/sh\n# {name}\n")
            hashes[name] = hashlib.sha256((self.bin / name).read_bytes()).hexdigest()
        self.env.update(HADES_MW_PRIOR_HADES_SHA256=hashes["hades"],
                        HADES_MW_PRIOR_VIEWER_SHA256=hashes["hades-viewer"])

    def unit(self, text):
        """Install TEXT as the scratch user hades-extractor.service."""
        units = self.root / "units"
        units.mkdir(exist_ok=True)
        (units / "hades-extractor.service").write_text(text)

    def check(self):
        """Run install-main with no recorded state; return (exit code, output)."""
        code, out = self.run_script("install-main", script=self.script)
        # No run may reach a live unit: the stub systemctl would log any call.
        self.assertFalse((self.root / "systemctl.log").exists(), out)
        return code, out

    def test_a_missing_unit_is_refused_naming_the_template(self):
        """No user unit: the message names the template and the install snippet."""
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("hades-extractor.service is missing", out)
        self.assertIn("deploy/systemd/hades-extractor.service", out)

    def test_a_python_unit_is_refused(self):
        """A `-m extraction.server` unit does not run the Rust binary."""
        self.unit("[Service]\nExecStart=/x/.venv/bin/python -m extraction.server\n")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("does not run hades-extractor", out)

    def test_the_fallback_variable_in_the_unit_is_refused(self):
        """HADES_EXTRACTOR_FALLBACK in an Environment= line is a startup error."""
        self.unit(self.GOOD + "Environment=HADES_EXTRACTOR_FALLBACK=1\n")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("HADES_EXTRACTOR_FALLBACK", out)

    def test_the_fallback_variable_in_the_env_file_is_refused(self):
        """The check follows EnvironmentFile=, expanding %h to the home directory."""
        env = self.root / ".config" / "hades"
        env.mkdir(parents=True)
        (env / "extractor.env").write_text("HADES_EXTRACTOR_FALLBACK=true\n")
        self.unit(self.GOOD)
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("extractor.env sets HADES_EXTRACTOR_FALLBACK", out)

    def test_a_good_unit_passes_the_check(self):
        """A Rust unit with a clean env file gets past the check (and fails later)."""
        env = self.root / ".config" / "hades"
        env.mkdir(parents=True)
        (env / "extractor.env").write_text("# HADES_EXTRACTOR_FALLBACK is not set\n")
        self.unit(self.GOOD)
        code, out = self.check()
        self.assertNotIn("does not run", out)
        self.assertNotIn("is missing; install", out)

    def dropin(self, text, name="10-local.conf"):
        """Install TEXT as a drop-in of the scratch extractor unit."""
        directory = self.root / "units" / "hades-extractor.service.d"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text)

    def test_a_dropin_that_sets_the_fallback_variable_is_refused(self):
        """A drop-in's Environment= counts toward the effective unit."""
        self.unit(self.GOOD)
        self.dropin("[Service]\nEnvironment=HADES_EXTRACTOR_FALLBACK=1\n")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("HADES_EXTRACTOR_FALLBACK", out)

    def test_a_dropin_that_replaces_execstart_is_refused(self):
        """An empty ExecStart= resets the base value; the replacement is judged."""
        self.unit(self.GOOD)
        self.dropin("[Service]\nExecStart=\nExecStart=/x/python -m extraction.server\n")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("does not run hades-extractor", out)

    def test_a_dropin_that_resets_environment_clears_the_fallback_variable(self):
        """An empty Environment= drops the base unit's assignment, so the unit passes."""
        self.unit(self.GOOD + "Environment=HADES_EXTRACTOR_FALLBACK=1\n")
        self.dropin("[Service]\nEnvironment=\n")
        code, out = self.check()
        self.assertNotIn("HADES_EXTRACTOR_FALLBACK", out)
        self.assertNotIn("does not run", out)

    def test_a_marker_does_not_skip_the_check_when_the_checkout_needs_sync(self):
        """A recorded install-main still refuses a Python unit before syncing."""
        (self.state / "install-main.checked").write_text("backup\n")
        self.git(self.checkout, "reset", "-q", "--hard", self.main_commit)
        self.unit("[Service]\nExecStart=/x/python -m extraction.server\n")
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn("does not run hades-extractor", out)
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), self.main_commit)


if __name__ == "__main__":
    sys.exit(unittest.main())

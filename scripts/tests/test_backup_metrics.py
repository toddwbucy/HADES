"""The metrics file of the backups, written by the real script from a fake hades-backup (s33)."""
import configparser
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy" / "systemd"
SCRIPT = DEPLOY / "hades-backup-metrics"
NEW, OLD = "2026-12-02T00:00:00Z", "2026-12-01T00:00:00Z"
NEW_SECONDS = "1796169600"
RUN = "hades_backup_last_success_timestamp_seconds"


def backup(database, finished=NEW, ok=True, size=5):
    return {"database": database, "finished": finished, "ok": ok, "bytes": size}


class BackupMetricsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "out"
        self.out.mkdir()

    def run_script(self, backups=None, check=None, check_exit=0):
        """The metrics as a dict. A report of None makes that command fail with no output."""
        tool = self.root / "hades-backup"
        tool.write_text("#!/usr/bin/python3\nimport json, sys\n"
                        f"reports = {({'list': backups and {'backups': backups}, 'check': check})!r}\n"
                        "report = reports[sys.argv[1]]\n"
                        "if report is None: sys.exit(2)\n"
                        "print(json.dumps({'data': report}))\n"
                        f"sys.exit({check_exit} if sys.argv[1] == 'check' else 0)\n")
        tool.chmod(0o755)
        env = dict(os.environ, HADES_BACKUP_BIN=str(tool), HADES_BACKUP_METRICS_DIR=str(self.out),
                   HADES_BACKUP_METRICS_STATE=str(self.root / "state.json"))
        done = subprocess.run([sys.executable, "-I", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        text = (self.out / "hades_backup.prom").read_text()
        return dict(line.rsplit(" ", 1) for line in text.splitlines() if not line.startswith("#"))

    def test_the_newest_good_backup_counts_and_a_failed_one_does_not(self):
        found = self.run_script([backup("a", OLD, size=1), backup("a", NEW, size=2),
                                 backup("a", "2026-12-03T00:00:00Z", ok=False)], {"stale": [], "gone": {}})
        self.assertEqual(found[RUN + '{database="a"}'], NEW_SECONDS)
        self.assertEqual(found['hades_backup_last_size_bytes{database="a"}'], "2")

    def test_a_database_that_never_had_a_good_backup_is_zero(self):
        # A stale backup makes the check exit with 1, and its report still counts.
        found = self.run_script([backup("a")], {"stale": ["never"], "gone": {}}, check_exit=1)
        self.assertEqual(found[RUN + '{database="never"}'], "0")
        self.assertNotIn('hades_backup_last_size_bytes{database="never"}', found)

    def test_a_deleted_database_drops_out(self):
        found = self.run_script([backup("a"), backup("old")], {"stale": [], "gone": {"old": "x"}})
        self.assertIn(RUN + '{database="a"}', found)
        self.assertNotIn(RUN + '{database="old"}', found)

    def test_what_cannot_be_read_is_left_out_and_the_rest_is_written(self):
        self.run_script([backup("a")], {"stale": [], "gone": {}})
        found = self.run_script(None, None)
        self.assertFalse([name for name in found if "database=" in name])
        self.assertIn("hades_backup_metrics_timestamp_seconds", found)
        self.assertIn("hades_backup_share_mounted", found)

    def test_the_file_is_open_to_the_exporter_and_no_part_file_stays(self):
        self.run_script([backup("a")], {"stale": [], "gone": {}})
        self.assertEqual([path.name for path in self.out.iterdir()], ["hades_backup.prom"])
        self.assertEqual((self.out / "hades_backup.prom").stat().st_mode & 0o777, 0o644)
        json.loads((self.root / "state.json").read_text())

    def test_a_name_cannot_break_out_of_its_label(self):
        found = self.run_script([backup('a"} 1\nb')], {"stale": [], "gone": {}})
        self.assertIn(RUN + '{database="a\\"} 1\\nb"}', found)

    def test_the_drop_in_reports_success_and_failure_and_keeps_the_alert(self):
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        parser.read_string((DEPLOY / "hades-backup-metrics.conf").read_text())
        # systemd adds the values of a drop-in to those of the unit, so the alert stays.
        self.assertEqual(dict(parser["Unit"]), {"OnSuccess": "hades-backup-metrics.service",
                                                "OnFailure": "hades-backup-metrics.service"})


if __name__ == "__main__":
    unittest.main()

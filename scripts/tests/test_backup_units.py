"""The backup units, timers and settings file, read as text; no systemd tool is run (s33)."""
import configparser
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backup_fakes import load_tool  # noqa: E402

DEPLOY = Path(__file__).resolve().parents[2] / "deploy" / "systemd"
SERVICES = ("hades-backup.service", "hades-backup-check.service", "hades-backup-alert@.service")
UNITS = SERVICES + ("hades-backup.timer", "hades-backup-check.timer",
                    "hades-backup-metrics.service", "hades-backup-metrics.timer")
# Design section 8. HADES_BACKUP_NOTIFY is the thirteenth, and has no default.
SETTINGS = ("DIR", "SOCKET", "USER", "PASSWORD_FILE", "KEEP_DAILY", "KEEP_WEEKLY", "KEEP_GONE_DAYS",
            "MAX_AGE_HOURS", "MIN_FREE_GIB", "REQUIRE_MOUNT", "EXPORT_VECTORS", "DUMP_TIMEOUT_MIN")


def unit(name):
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read_string((DEPLOY / name).read_text())
    return parser


def lines(name):
    """Every line, because the parser keeps only the last of a repeated key."""
    return [line.strip() for line in (DEPLOY / name).read_text().splitlines()]


class BackupUnitsTest(unittest.TestCase):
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

    def test_the_settings_example_names_every_setting_under_its_own_comment(self):
        # The comparison with the defaults above also passes for an empty file.
        example = lines("backup.conf.example")
        keys = [line.partition("=")[0] for line in example if line and not line.startswith("#")]
        self.assertEqual(sorted(keys), sorted("HADES_BACKUP_" + name for name in SETTINGS))
        for number, line in enumerate(example):
            if line.startswith("HADES_BACKUP_"):
                self.assertTrue(example[number - 1].startswith("# "), line)
        self.assertTrue(any(line.startswith("# HADES_BACKUP_NOTIFY=") for line in example))

    def test_the_settings_example_holds_only_bare_assignments(self):
        # The script's reader takes a value as it stands, so the example shows none that needs more.
        for line in (DEPLOY / "backup.conf.example").read_text().splitlines():
            if line and not line.startswith("#"):
                self.assertRegex(line, r"\AHADES_BACKUP_[A-Z_]+=[^\s\"'\\]*\Z")

    def test_the_check_unit_is_as_closed_as_the_backup_unit(self):
        backup = dict(unit("hades-backup.service")["Service"])
        for key in ("ReadWritePaths", "Nice", "IOSchedulingClass"):
            backup.pop(key)
        backup.update(ExecStart="/usr/local/bin/hades-backup check", TimeoutStartSec="5min")
        self.assertEqual(dict(unit("hades-backup-check.service")["Service"]), backup)
        head = dict(unit("hades-backup.service")["Unit"])
        head.pop("RequiresMountsFor")
        head.update(Description="HADES backup freshness check", After=head["After"] + " hades-backup.service")
        self.assertEqual(dict(unit("hades-backup-check.service")["Unit"]), head)
        for key in ("NoNewPrivileges", "ProtectHome", "PrivateTmp"):
            self.assertEqual(backup[key], "true", key)
        alert = unit("hades-backup-alert@.service")["Service"]
        self.assertEqual(alert["ProtectSystem"], "strict")
        for key in ("NoNewPrivileges", "ProtectHome", "PrivateTmp"):
            self.assertEqual(alert[key], "true", key)
        # A oneshot has no limit by itself, and reading a hung disk has none either (s33).
        self.assertEqual(alert["TimeoutStartSec"], "5min")

    def test_the_alert_raises_no_alert_of_its_own_and_keeps_the_network(self):
        keys = [line.partition("=")[0].strip() for line in lines("hades-backup-alert@.service")]
        self.assertNotIn("OnFailure", keys)                    # no alert about an alert
        self.assertNotIn("RestrictAddressFamilies", keys)      # the notify command may need the network
        self.assertNotIn("PrivateNetwork", keys)

    def test_no_unit_repeats_a_section_or_a_key(self):
        # unit() keeps the last of a repeated key, while systemd adds to a list such
        # as ReadWritePaths=: a wider line above the right one would pass unseen (s33).
        for name in UNITS:
            parser = configparser.ConfigParser(interpolation=None, strict=True)
            parser.optionxform = str
            parser.read_string((DEPLOY / name).read_text())

    def test_the_settings_have_one_reader_and_it_is_the_script(self):
        # systemd would load the file without its owner and mode check, and the
        # environment wins over the file in the script (s33).
        found = sorted(path.name for path in DEPLOY.glob("hades-backup*") if path.suffix in (".service", ".timer"))
        self.assertEqual(found, sorted(UNITS))
        for name in found:
            for line in lines(name):
                self.assertNotRegex(line, r"\AEnvironmentFile\s*=", name)
                self.assertNotRegex(line, r"\AEnvironment\s*=.*HADES_BACKUP_", name)

    def test_a_check_waits_for_a_backup_that_is_running(self):
        after = unit("hades-backup-check.service")["Unit"]["After"].split()
        self.assertEqual(after, ["arangodb3.service", "hades-backup.service"])

    def test_the_units_are_oneshots_and_the_backup_waits_for_its_disk(self):
        for name in SERVICES:
            self.assertEqual(unit(name)["Service"]["Type"], "oneshot", name)
        self.assertEqual(unit("hades-backup.service")["Unit"]["RequiresMountsFor"], "/var/backups/hades")
        self.assertEqual(unit("hades-backup-check.timer")["Install"]["WantedBy"], "timers.target")

    def test_no_unit_hides_the_real_owners_of_the_folders(self):
        # In a private user namespace root has no capabilities on the host, so it could
        # no longer pass file modes, for example on ArangoDB's socket (s33).
        for name in UNITS:
            self.assertFalse([line for line in lines(name) if line.startswith("PrivateUsers")], name)

    def test_the_check_and_the_alert_work_without_the_backup_disk(self):
        for name in ("hades-backup-check.service", "hades-backup-alert@.service"):
            for key in ("RequiresMountsFor", "ReadWritePaths"):
                self.assertFalse([line for line in lines(name) if line.startswith(key)], f"{name}: {key}")

    def test_no_file_holds_a_password(self):
        for name in UNITS + ("backup.conf.example",):
            for number, line in enumerate(lines(name), 1):
                # A fixed message: a failure must not print the line.
                self.assertFalse(re.search(r"PASSWORD=\s*\S", line), f"{name} line {number}")

    def test_the_units_run_these_four_commands_and_nothing_else(self):
        commands = [line for name in UNITS for line in lines(name) if line.startswith("Exec")]
        self.assertEqual(commands, ["ExecStart=/usr/local/bin/hades-backup run",
                                    "ExecStart=/usr/local/bin/hades-backup check",
                                    "ExecStart=/usr/local/bin/hades-backup alert %i",
                                    "ExecStart=/usr/local/bin/hades-backup-metrics"])


if __name__ == "__main__":
    unittest.main()

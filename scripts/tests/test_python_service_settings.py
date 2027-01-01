"""Shipped settings of the Python GPU services (#331). No service is started."""

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = ROOT / "services/systemd"
USER = ROOT / "deploy/systemd"
EMBEDDER_SETTINGS = [SYSTEM / "embedder.conf",
                     *(USER / f"embedder-profile-gpu{n}.conf.example" for n in range(3))]


def settings(path):
    """Every KEY=value of a unit or environment file, comments dropped."""
    found = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "[")) and "=" in line:
            key, value = line.split("=", 1)
            found.setdefault(key, []).append(value)
    return found


class EmbedderSettings(unittest.TestCase):
    def test_shipped_settings_are_offline(self):
        for path in EMBEDDER_SETTINGS:
            with self.subTest(path=path.name):
                found = settings(path)
                self.assertEqual(found.get("HF_HUB_OFFLINE"), ["1"])
                self.assertEqual(found.get("TRANSFORMERS_OFFLINE"), ["1"])


class TrainerUnit(unittest.TestCase):
    def setUp(self):
        self.unit = settings(SYSTEM / "hades-trainer.service")

    def test_no_weaver_group(self):
        self.assertNotIn("SupplementaryGroups", self.unit)

    def test_cache_folder_is_its_own(self):
        self.assertEqual(self.unit["CacheDirectory"], ["hades-trainer"])
        embedder = Path("/var/cache") / settings(
            SYSTEM / "hades-embedder.service")["CacheDirectory"][0]
        for line in self.unit["ReadWritePaths"]:
            for path in line.split():
                self.assertFalse(embedder.is_relative_to(path), path)
                self.assertFalse(Path(path).is_relative_to(embedder), path)
        for entry in self.unit["Environment"]:
            self.assertIn("=/var/cache/hades-trainer", entry)

    def test_keeps_the_paths_the_cli_hands_over(self):
        self.assertEqual(self.unit["ReadWritePaths"], ["/run/hades /tmp"])
        self.assertNotIn("PrivateTmp", self.unit)


class Sandbox(unittest.TestCase):
    def test_system_units(self):
        for name in ("hades-trainer.service", "hades-embedder.service"):
            with self.subTest(unit=name):
                unit = settings(SYSTEM / name)
                self.assertEqual(unit.get("LimitCORE"), ["0"])
                self.assertEqual(unit.get("CapabilityBoundingSet"), [""])
                self.assertEqual(unit.get("AmbientCapabilities"), [""])
                self.assertEqual(unit.get("RestrictSUIDSGID"), ["true"])
                self.assertEqual(unit.get("LockPersonality"), ["true"])

    def test_user_units_write_no_core(self):
        for name in ("hades-embedder@.service", "hades-embedder-verified.service"):
            with self.subTest(unit=name):
                self.assertEqual(settings(USER / name).get("LimitCORE"), ["0"])


class Dependencies(unittest.TestCase):
    def test_floors_and_declarations(self):
        project = tomllib.loads((ROOT / "services/pyproject.toml").read_text())["project"]
        self.assertIn("torch>=2.6,<3.0", project["dependencies"])
        self.assertIn("safetensors>=0.4", project["dependencies"])

    def test_make_install_applies_the_model_constraints(self):
        makefile = (ROOT / "services/Makefile").read_text()
        self.assertIn("pip install -c constraints-jina-v4.txt -e .", makefile)


if __name__ == "__main__":
    unittest.main()

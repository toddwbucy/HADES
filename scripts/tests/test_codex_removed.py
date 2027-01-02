"""The Codex chat left HADES in g9 step 2, and this search keeps it from coming back."""
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]

# Every tracked file that may still use the word, and why. An entry that ends in "/"
# is a prefix. The list equals what the search finds, so a step that removes one of
# these files, or its last use of the word, removes the line here too.
ALLOWED = {
    # History.
    "CHANGELOG.md",
    "docs/archive/specs/codex-reading.md",
    "docs/archive/specs/codex-reading-evidence.json",
    "docs/archive/specs/codex-reading-integration-evidence.json",
    # The picture that the integration evidence names.
    "docs/archive/screenshots/codex-reading.png",
    # Dated records.
    "docs/archive/specs/mcp-rmcp3.md",
    "docs/archive/evidence/thinkpad-ceiling-bisect-2026-11-09.json",
    "docs/archive/ingestion/2026-10-17-mechanical-importer-test.md",
    # Designs and plans.
    "docs/superpowers/",
    "docs/archive/superpowers/",
    # The backup of the old transcripts, which g14 owns.
    "scripts/verify_workspace_backup.py",
    "scripts/tests/test_workspace_backup.py",
    "docs/archive/operations/thinkpad-backup-restore.md",
    # Review credits: the word names a code reviewer there, not the chat.
    "services/tests/test_verified_server.py",
    "services/tests/test_weavertools_experiments.py",
    # This test.
    "scripts/tests/test_codex_removed.py",
}


def tracked_files():
    """Yield each tracked file's path and lower-cased content, from any start directory."""
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                            capture_output=True).stdout
    for name in filter(None, listed.split(b"\0")):
        path = os.fsdecode(name)
        file = ROOT / path
        try:
            # git tracks a link as its target's name, and services/proto links to a
            # directory, which cannot be read as a file.
            content = os.fsencode(os.readlink(file)) if file.is_symlink() else file.read_bytes()
        except FileNotFoundError:
            # Deleted in the working tree and not yet committed: it is already gone.
            continue
        yield path, content.lower()


def entry_for(path):
    """The allowlist entry that covers a path, or the path itself when none does."""
    prefixes = (entry for entry in ALLOWED if entry.endswith("/"))
    return next((prefix for prefix in prefixes if path.startswith(prefix)), path)


class CodexRemoved(unittest.TestCase):
    """The word is a cheap stand-in for the feature: no live file has a reason to use it."""

    def test_only_listed_files_name_codex(self):
        """A new use fails, and so does a listed file that no longer has the word."""
        found = {entry_for(path) for path, content in tracked_files()
                 if b"codex" in content or "codex" in path.lower()}
        self.assertEqual(
            (sorted(found - ALLOWED), sorted(ALLOWED - found)), ([], []),
            "first list: files that name Codex and are not allowed to; "
            "second list: allowlist entries that no longer name it")

    def test_the_chat_config_is_named_only_where_it_is_refused(self):
        """The config loader refuses the old block by name. Nothing else reads it."""
        found = [path for path, content in tracked_files()
                 if path.startswith("crates/") and b"reading_chat" in content]
        self.assertEqual(found, ["crates/hades-core/src/config/mod.rs"])


if __name__ == "__main__":
    unittest.main()

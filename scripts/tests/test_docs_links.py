"""A link in a document that names a file of this repository leads to one."""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"(?:\]\(|^\[[^\]]+\]: *)<?([^)\s>]+)", re.M)
CODE = re.compile(r"^ *(```|~~~).*?^ *\1|`[^`\n]*`", re.M | re.S)


def broken_links(root, names):
    """Yield (document, link) for each relative link whose target does not exist."""
    for name in names:
        path = root / name
        if not path.is_file():
            # Deleted in the working tree and not yet committed.
            continue
        for link in LINK.findall(CODE.sub("", path.read_text(encoding="utf-8"))):
            target = link.split("#")[0]
            if target and not re.match(r"[a-zA-Z][\w+.-]*:|/", target):
                if not (path.parent / target).exists():
                    yield name, link


class DocsLinks(unittest.TestCase):
    """Files move to docs/archive, and the links to them have to follow."""

    def test_every_relative_link_leads_to_a_file(self):
        """Archived documents count too: a record with dead links is a poor record."""
        names = subprocess.run(["git", "ls-files", "-z", "*.md"], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.split("\0")
        names = [name for name in names if name]
        self.assertGreater(len(names), 50)
        self.assertEqual(list(broken_links(ROOT, names)), [])

    def test_a_dead_link_is_found_and_code_is_not_read(self):
        """The search itself: one dead link, one good one, one in a code block."""
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.md").write_text(
                "[x](gone.md#part) [y](a.md) [z](https://example.test/)\n"
                "```\n[code](gone2.md)\n```\n")
            self.assertEqual(list(broken_links(root, ["a.md"])), [("a.md", "gone.md#part")])


if __name__ == "__main__":
    unittest.main()

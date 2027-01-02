"""A link in a document that names a file of this repository leads to one."""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
# A target stands in <> or bare, and a bare one may hold balanced parentheses.
LINK = re.compile(r"(?:\]\(\s*|^\[[^\]]+\]: *)(?:<([^>\n]+)>|((?:[^()\s]|\([^()\s]*\))+))", re.M)
# A fence ends at a line with only the same character, at least as many times.
CODE = re.compile(r"^ *((`|~)\2{2,})(?!\2).*?(?:^ *\1\2*[ \t]*$|\Z)|`[^`\n]*`", re.M | re.S)


def broken_links(root, names):
    """Yield (document, link) for each relative link whose target does not exist."""
    for name in names:
        path = root / name
        if not path.is_file():
            # Deleted in the working tree and not yet committed.
            continue
        for quoted, bare in LINK.findall(CODE.sub("", path.read_text(encoding="utf-8"))):
            link = quoted or bare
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

    def test_the_forms_of_a_link_and_of_a_fence(self):
        """A space before the target, parentheses in it, and a fence inside a longer one."""
        import tempfile
        cases = {
            "[x]( missing.md)": ["missing.md"],
            "[x](missing.md)": ["missing.md"],
            "[x](guide(v2).md)": [],
            "[x](guide(v3).md)": ["guide(v3).md"],
            "[x](<missing.md>)": ["missing.md"],
            "~~~~\n~~~\n[x](missing.md)\n~~~~\n": [],
            "```\n``` text\n[x](missing.md)\n```\n[y](gone.md)": ["gone.md"],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "guide(v2).md").write_text("")
            for text, expected in cases.items():
                with self.subTest(text):
                    (root / "a.md").write_text(text)
                    self.assertEqual([link for _, link in broken_links(root, ["a.md"])], expected)


if __name__ == "__main__":
    unittest.main()

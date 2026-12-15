"""fetch_docling_models.sh against a stub curl and a tiny fixture release.

The real release is about 2.1 GB, so nothing here touches the network: a stub
curl copies from a fixture directory and records every call, and a failing
systemctl stub sits first on PATH so no test can ever reach a real one.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "install/fetch_docling_models.sh"

# local path in the models dir -> asset name on the release (upstream's
# download_dependencies.sh at v2.100.1 renames code_formula/* with a cf_ prefix
# and flattens tableformer/*).
FILES = {
    "layout_heron_int8.onnx": "layout_heron_int8.onnx",
    "tableformer/decoder.onnx.data": "decoder.onnx.data",
    "code_formula/vision.onnx": "cf_vision.onnx",
    "code_formula/tokenizer.json": "cf_tokenizer.json",
}

STUB_CURL = r'''#!/bin/sh
# Records the call, then copies the fixture named by the URL basename to -o.
echo "$@" >> "$STUB_CALLS"
out=""
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    --retry|--proto|--connect-timeout) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
src="$STUB_FIXTURES/${url##*/}"
[ -f "$src" ] || { echo "stub curl: 404 $url" >&2; exit 22; }
cp "$src" "$out"
'''

STUB_SYSTEMCTL = '#!/bin/sh\necho "systemctl must not be called" >&2\nexit 99\n'


class FetchDoclingModels(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.fixtures = root / "release"
        self.fixtures.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()
        self.target = root / "models"
        self.calls = root / "calls.log"
        self.calls.touch()
        for name, body in (("curl", STUB_CURL), ("systemctl", STUB_SYSTEMCTL)):
            p = self.bin / name
            p.write_text(body)
            p.chmod(0o755)
        lines = []
        for rel, asset in FILES.items():
            data = f"content of {rel}\n".encode()
            (self.fixtures / asset).write_bytes(data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
        self.pinned = root / "pinned.sha256"
        self.pinned.write_text("\n".join(lines) + "\n")

    def tearDown(self):
        self._tmp.cleanup()

    def run_script(self):
        env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "STUB_CALLS": str(self.calls),
            "STUB_FIXTURES": str(self.fixtures),
            "DOCLING_RS_MODELS_URL": "https://example.invalid/models-v1",
            "DOCLING_RS_MODELS_SHA256": str(self.pinned),
        }
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.target)],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_fetches_and_verifies_pinned_files(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        for rel in FILES:
            self.assertEqual(
                (self.target / rel).read_text(), f"content of {rel}\n", rel
            )
        # Every download went through a temporary name; none is left behind.
        leftovers = [p for p in self.target.rglob("*") if p.name.startswith(".")]
        self.assertEqual(leftovers, [])
        self.assertEqual(len(self.calls.read_text().splitlines()), len(FILES))

    def test_refuses_hash_mismatch(self):
        (self.fixtures / "cf_vision.onnx").write_bytes(b"corrupted")
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("code_formula/vision.onnx", r.stderr)
        self.assertFalse((self.target / "code_formula/vision.onnx").exists())
        leftovers = [p for p in self.target.rglob("*") if p.name.startswith(".")]
        self.assertEqual(leftovers, [])

    def test_is_idempotent(self):
        self.assertEqual(self.run_script().returncode, 0)
        self.calls.write_text("")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.calls.read_text(), "")

    def test_replaces_a_file_with_the_wrong_hash(self):
        bad = self.target / "layout_heron_int8.onnx"
        bad.parent.mkdir(parents=True)
        bad.write_bytes(b"truncated")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(bad.read_text(), "content of layout_heron_int8.onnx\n")

    def test_installed_models_are_world_readable(self):
        self.target = self.target.parent / "fresh" / "models"
        old = os.umask(0o077)  # restored in finally; proves the mode is not umask-derived
        try:
            r = self.run_script()
        finally:
            os.umask(old)
        self.assertEqual(r.returncode, 0, r.stderr)
        for rel in FILES:
            self.assertEqual((self.target / rel).stat().st_mode & 0o777, 0o644, rel)
        for d in (self.target, self.target / "code_formula", self.target / "tableformer"):
            self.assertEqual(d.stat().st_mode & 0o777, 0o755, str(d))

    def test_rerun_repairs_mode_of_existing_files(self):
        self.assertEqual(self.run_script().returncode, 0)
        for rel in FILES:
            (self.target / rel).chmod(0o600)
        self.calls.write_text("")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.calls.read_text(), "")
        for rel in FILES:
            self.assertEqual((self.target / rel).stat().st_mode & 0o777, 0o644, rel)

    def _stub_chmod(self, exit_code):
        p = self.bin / "chmod"
        p.write_text(
            '#!/bin/sh\necho "$@" >> "$STUB_CHMOD_CALLS"\n'
            + ("exit 1\n" if exit_code else 'exec /usr/bin/chmod "$@"\n')
        )
        p.chmod(0o755)
        self.chmod_calls = Path(self._tmp.name) / "chmod.log"
        self.chmod_calls.touch()
        os.environ["STUB_CHMOD_CALLS"] = str(self.chmod_calls)
        self.addCleanup(os.environ.pop, "STUB_CHMOD_CALLS", None)

    def test_rerun_tolerates_files_it_cannot_chmod(self):
        self.assertEqual(self.run_script().returncode, 0)
        # Already 0644: chmod is never invoked.
        self._stub_chmod(exit_code=False)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.chmod_calls.read_text(), "")
        # Wrong mode and chmod fails (not the owner): warn, name it, exit 0.
        for rel in FILES:
            (self.target / rel).chmod(0o600)
        self._stub_chmod(exit_code=True)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("warning: code_formula/vision.onnx", r.stderr)
        self.assertIn("service user", r.stderr)
        self.assertEqual(self.calls.read_text().count("-o"), len(FILES))  # first run only

    def test_missing_target_argument_fails(self):
        r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()

"""Tests for scripts/install/managed_workspace.py, the installer's JSON and backup helper.

Everything runs on synthetic files: no ArangoDB, provider, systemd unit or live path.
"""
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "install"))
import managed_workspace as mw  # noqa: E402


def sha(path):
    """Return the SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def envelope(data, success=True):
    """Return a HADES CLI envelope around DATA as JSON text."""
    return json.dumps({"success": success, "command": "x", "data": data,
                       "timestamp": "2026-11-10T00:00:00Z"})


class Scratch(unittest.TestCase):
    """A private scratch directory that is removed even when it holds frozen files."""

    def setUp(self):
        """Create a private scratch directory."""
        self.root = Path(tempfile.mkdtemp(prefix="mw-test-"))
        os.chmod(self.root, 0o700)

    def tearDown(self):
        """Make frozen files writable again, then remove the scratch tree."""
        subprocess.run(["chmod", "-R", "u+w", str(self.root)], check=True)
        shutil.rmtree(self.root)

    def write(self, relative, text, mode=0o600):
        """Write TEXT at a scratch-relative path with MODE and return the path."""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(mode)
        return path

    def call(self, *argv):
        """Run the helper's main() and return (exit code, stdout and stderr)."""
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            try:
                code = mw.main([str(a) for a in argv])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue()


class ManagedBackup(Scratch):
    """The ledger and registry copy, its inventory comparison and the manifest."""

    def setUp(self):
        """Build a ledger, a registry with a frozen artifact, and a database backup."""
        super().setUp()
        self.ledger = self.root / "data/setup-ledger"
        self.ledger.mkdir(parents=True, mode=0o700)
        self.write("data/setup-ledger/.lock", "")
        self.write("data/setup-ledger/operations/op.json", '{"op": 1}')
        self.registry = self.root / "data/model-registry"
        for name in ("records", "artifacts", "sessions"):
            (self.registry / name).mkdir(parents=True, mode=0o700)
        self.registry.chmod(0o700)
        self.write("data/model-registry/.lock", "")
        self.write("data/model-registry/records/laptop-jina.json",
                   json.dumps({"snapshot": "model_aa", "manifest_md5": "m"}))
        frozen = self.write("data/model-registry/artifacts/model_aa/model.bin", "w", 0o400)
        frozen.parent.chmod(0o500)
        self.write("data/model-registry/artifacts/model_unreferenced/x", "u")
        self.write("data/model-registry/sessions/s1/x", "s")
        self.backup = self.root / "backups/workspace-1"
        dump = self.write("backups/workspace-1/dump/dump.json", '{"database": "DB2"}')
        self.write("backups/workspace-1/manifest.json", json.dumps({
            "database": "DB2", "collections": {}, "provider_transcripts": [],
            "excluded": ["raw live RocksDB files"],
            "files": {"dump/dump.json": sha(dump)}}))

    def add(self, **kwargs):
        """Run add_managed on the scratch backup for database DB2."""
        return mw.add_managed(self.backup, "DB2", self.ledger, self.registry, **kwargs)

    def test_copies_ledger_and_referenced_artifacts_only(self):
        """Only the ledger, records and referenced artifacts are copied, modes kept."""
        self.add()
        copied = {str(p.relative_to(self.backup)) for p in self.backup.rglob("*")
                  if p.is_file()}
        self.assertIn("setup-ledger/.lock", copied)
        self.assertIn("setup-ledger/operations/op.json", copied)
        self.assertIn("model-registry/records/laptop-jina.json", copied)
        self.assertIn("model-registry/artifacts/model_aa/model.bin", copied)
        self.assertFalse(any(p.startswith(("model-registry/sessions",
                                           "model-registry/artifacts/model_unref"))
                             for p in copied), copied)
        self.assertNotIn("model-registry/.lock", copied)
        mode = (self.backup / "model-registry/artifacts/model_aa/model.bin").stat().st_mode
        self.assertEqual(stat.S_IMODE(mode), 0o400)

    def test_manifest_lists_every_file_and_passes_the_verifier_file_check(self):
        """Every copied file is manifested, so the verifier's file check passes."""
        summary = self.add()
        manifest = json.loads((self.backup / "manifest.json").read_text())
        self.assertEqual(manifest["managed_workspace"]["snapshots"], ["model_aa"])
        self.assertIn("model-registry/sessions/", " ".join(manifest["excluded"]))
        self.assertEqual(summary["snapshots"], ["model_aa"])
        code, out = self.call("check-manifest", self.backup, "DB2")
        self.assertEqual(code, 0, out)
        self.assertIn("files verified", out)

    def test_wrong_database_is_refused_before_copying(self):
        """A backup of another database is refused before anything is copied."""
        manifest = self.backup / "manifest.json"
        manifest.write_text(manifest.read_text().replace('"DB2"', '"DB1"', 1))
        with self.assertRaisesRegex(mw.Refused, "backs up DB1, not DB2"):
            self.add()
        self.assertFalse((self.backup / "setup-ledger").exists())

    def test_a_second_add_is_refused(self):
        """A backup that already holds a managed copy is refused."""
        self.add()
        with self.assertRaisesRegex(mw.Refused, "already holds"):
            self.add()

    def test_a_mode_changed_in_the_copy_is_rejected(self):
        """A copy whose mode drifts is rejected before the manifest changes."""
        def drifting_copy(source, target):
            """Copy as usual, then loosen one ledger file's mode in the copy."""
            mw.copy_tree(source, target)
            if target.name == "setup-ledger":
                (target / "operations/op.json").chmod(0o644)

        with self.assertRaisesRegex(mw.Refused, "REJECT: ledger-source-before:ledger-copy"):
            self.add(copy=drifting_copy)
        manifest = json.loads((self.backup / "manifest.json").read_text())
        self.assertNotIn("managed_workspace", manifest)

    def test_unmanifested_file_fails_the_manifest_check(self):
        """A file in the backup that the manifest does not list fails the check."""
        self.add()
        self.write("backups/workspace-1/stray.txt", "x")
        code, out = self.call("check-manifest", self.backup, "DB2")
        self.assertEqual(code, 1)
        self.assertIn("unmanifested backup files", out)


class StateChecks(Scratch):
    """The small JSON checks the installer runs between commands."""

    def test_json_field(self):
        """json-field prints a present field and refuses an absent one."""
        dump = self.write("dump.json", json.dumps({"database": "DB1"}))
        self.assertEqual(self.call("json-field", dump, "database"), (0, "DB1\n"))
        self.assertEqual(self.call("json-field", dump, "other")[0], 1)

    def test_register_state(self):
        """register-state tells an absent record from a matching or different MD5."""
        registry = self.root / "registry"
        self.assertEqual(self.call("register-state", registry, "p", "abc")[1], "absent\n")
        self.write("registry/records/p.json", json.dumps({"manifest_md5": "abc"}))
        self.assertEqual(self.call("register-state", registry, "p", "abc")[1], "match\n")
        self.assertEqual(self.call("register-state", registry, "p", "def")[1], "differ\n")

    def test_check_register(self):
        """check-register accepts the qualified MD5 and names a different one."""
        record = self.write("r.json", json.dumps({"manifest_md5": "abc", "files": 9,
                                                  "loaded_verified": False}))
        self.assertEqual(self.call("check-register", record, "abc")[0], 0)
        code, out = self.call("check-register", record, "def")
        self.assertEqual(code, 1)
        self.assertIn("manifest MD5", out)

    def test_text_state(self):
        """text-state reports absent, match and differ for a YAML section."""
        block = self.write("block", "\nsetup:\n  ledger_root: /x\n")
        yaml = self.write("hades.yaml", "database:\n  name: x\n")
        self.assertEqual(self.call("text-state", yaml, block, "setup", "registered_providers")[1],
                         "absent\n")
        yaml.write_text("database:\n  name: x\n\nsetup:\n  ledger_root: /x\n")
        self.assertEqual(self.call("text-state", yaml, block, "setup")[1], "match\n")
        yaml.write_text("database:\n  name: x\nsetup:\n  ledger_root: /y\n")
        self.assertEqual(self.call("text-state", yaml, block, "setup")[1], "differ\n")

    def test_status_and_verify(self):
        """check-status needs a loaded model; check-verify needs the pinned ceiling."""
        status = self.write("s.json", json.dumps({"model": "jinaai/jina-embeddings-v4",
                                                  "space": "late", "loaded": True}))
        self.assertEqual(self.call("check-status", status, "jinaai/jina-embeddings-v4",
                                   "late")[0], 0)
        status.write_text(json.dumps({"model": "jinaai/jina-embeddings-v4", "space": "late",
                                      "loaded": False}))
        self.assertEqual(self.call("check-status", status, "jinaai/jina-embeddings-v4",
                                   "late")[0], 1)
        verify = self.write("v.json", json.dumps({
            "model": {"revision": "r", "manifest_md5": "m"},
            "capabilities": {"late_chunking": True, "tokenizer_offsets": True,
                             "max_input_tokens": 20000},
            "receipt": {"space_id": "space-1"}}))
        code, out = self.call("check-verify", verify, "r", "m", 20000)
        self.assertEqual((code, out), (0, "verified; space space-1\n"))
        self.assertEqual(self.call("check-verify", verify, "r", "m", 4096)[0], 1)

    def receipt(self, status="ready", step="complete", sha="h"):
        """Return a setup receipt with the given status, step and request hash."""
        return {"operation_id": "op", "database": "DB2", "request_sha256": sha,
                "status": status, "step": step, "diagnostic": None}

    def test_receipt_state(self):
        """receipt-state reads none, ready, held or error, refusing another database."""
        missing = self.write("i0.json", envelope({"operation_id": "op", "receipt": None},
                                                 success=False))
        self.assertEqual(self.call("receipt-state", missing, "op", "DB2")[1], "none\n")
        ready = self.write("i1.json", envelope({"operation_id": "op",
                                                "receipt": self.receipt()}))
        self.assertEqual(self.call("receipt-state", ready, "op", "DB2")[1], "ready\n")
        held = self.write("i2.json", envelope({"operation_id": "op", "receipt": self.receipt(
            "needs_reconciliation", "marker")}, success=False))
        self.assertEqual(self.call("receipt-state", held, "op", "DB2")[1],
                         "needs_reconciliation\n")
        other = self.write("i3.json", envelope({"operation_id": "op", "receipt": dict(
            self.receipt(), database="Other")}))
        self.assertEqual(self.call("receipt-state", other, "op", "DB2")[0], 1)
        self.assertEqual(self.call("receipt-state", self.write("e.json", ""), "op",
                                   "DB2")[1], "error\n")

    def test_check_receipt(self):
        """check-receipt passes matching run and inspect, and names a request mismatch."""
        # Shapes as the CLI prints them; the db_setup contract checks the real binary's
        # envelopes and is the authority. `run` prints the receipt itself as `data`.
        run = self.write("run.json", envelope(self.receipt()))
        inspect = self.write("inspect.json", envelope({"operation_id": "op",
                                                       "receipt": self.receipt()}))
        diagnose = self.write("diagnose.json", envelope({"action": "none",
                                                         "receipt": self.receipt()}))
        self.assertEqual(self.call("check-receipt", run, inspect, diagnose, "op", "DB2")[0], 0)
        inspect.write_text(envelope({"operation_id": "op", "receipt": self.receipt(sha="x")}))
        code, out = self.call("check-receipt", run, inspect, diagnose, "op", "DB2")
        self.assertEqual(code, 1)
        self.assertIn("request_sha256", out)
        self.assertEqual(self.call("diagnose-action", diagnose)[1], "none\n")

    def test_moving_lists(self):
        """The live listing and the dump agree on what moves; the rest stays."""
        names = ["hades_reading_sessions", "reading_ab_nodes", "reading_ab_edges",
                 "documents", "_graphs", "hades_schema", "reading_notes"]
        aql = self.write("names.json", envelope({"results": [names]}))
        code, out = self.call("moving-aql", aql)
        self.assertEqual(out, "hades_reading_sessions\nreading_ab_edges\nreading_ab_nodes\n")
        dump = self.root / "dump"
        for name in names:
            self.write(f"dump/{name}_x.structure.json",
                       json.dumps({"parameters": {"name": name}}))
        self.assertEqual(self.call("moving-dump", dump)[1], out)
        moving = self.write("moving.txt", out)
        self.assertEqual(self.call("staying", aql, moving)[1],
                         '["documents", "hades_schema", "reading_notes"]\n')
        self.assertEqual(json.loads(self.call("names-bind", moving)[1]),
                         {"names": out.split()})

    def test_the_workspace_collections_move(self):
        """The four collections of the workspace store move, and no other name does."""
        model = Path(__file__).resolve().parents[2] / "crates/hades-core/src/workspace/model.rs"
        store = re.findall(r'^pub const \w+: &str = "(hades_ws_\w+)";', model.read_text(),
                           re.MULTILINE)
        self.assertEqual(len(store), 4)
        names = [*store, "hades_ws_other", "hades_ws_", "my_hades_ws_entries", "documents"]
        aql = self.write("names.json", envelope({"results": [names]}))
        out = self.call("moving-aql", aql)[1]
        self.assertEqual(out.split(), sorted(store))
        for name in names:
            self.write(f"dump/{name}_x.structure.json",
                       json.dumps({"parameters": {"name": name}}))
        self.assertEqual(self.call("moving-dump", self.root / "dump")[1], out)
        moving = self.write("moving.txt", out)
        self.assertEqual(json.loads(self.call("staying", aql, moving)[1]), names[4:])

    def test_check_graphs(self):
        """check-graphs refuses an unlisted collection and a non-reading graph."""
        moving = self.write("moving.txt", "reading_ab_edges\nreading_ab_nodes\n")
        good = {"_key": "reading_ab", "orphanCollections": [], "edgeDefinitions": [
            {"collection": "reading_ab_edges", "from": ["reading_ab_nodes"],
             "to": ["reading_ab_nodes"]}]}
        graphs = self.write("g.json", envelope({"results": [good]}))
        self.assertEqual(self.call("check-graphs", graphs, moving)[1], "graphs ok: 1\n")
        stray = dict(good, orphanCollections=["documents"])
        graphs.write_text(envelope({"results": [stray]}))
        self.assertEqual(self.call("check-graphs", graphs, moving)[0], 1)
        graphs.write_text(envelope({"results": [dict(good, _key="other")]}))
        self.assertEqual(self.call("check-graphs", graphs, moving)[0], 1)

    def test_results_and_desk(self):
        """results prints the AQL rows; desk drops the database name and sorts keys."""
        rows = self.write("r.json", envelope({"results": [["a", 1]]}))
        self.assertEqual(self.call("results", rows)[1], '[["a", 1]]\n')
        desk = self.write("d.json", envelope({"database": "DB", "b": 1, "a": 2}))
        self.assertEqual(self.call("desk", desk)[1], '{"a": 2, "b": 1}\n')

    def test_check_providers(self):
        """check-providers needs the provider listed, late and loaded."""
        entry = {"id": "laptop-jina", "model": "m", "space": "late", "loaded": True}
        status = self.write("st.json", envelope({"verified_providers": [entry]}))
        self.assertEqual(self.call("check-providers", status, "laptop-jina"),
                         (0, "verified_providers: laptop-jina late loaded\n"))
        status.write_text(envelope({"verified_providers": [
            {"id": "laptop-jina", "error": "connection refused"}]}))
        self.assertEqual(self.call("check-providers", status, "laptop-jina")[0], 1)
        status.write_text(envelope({"embedder": {}}))
        self.assertEqual(self.call("check-providers", status, "laptop-jina")[0], 1)

    def test_manifest_counts_match_the_live_counts_format(self):
        """manifest-counts prints backup counts in the live counts query's format."""
        manifest = self.write("manifest.json", json.dumps({"collections": {
            "reading_ab_nodes": {"count": 3}, "hades_reading_sessions": {"count": 1},
            "documents": {"count": 9}}}))
        moving = self.write("moving.txt", "hades_reading_sessions\nreading_ab_nodes\n")
        live = self.write("live.json", envelope({"results": [["hades_reading_sessions", 1],
                                                             ["reading_ab_nodes", 3]]}))
        self.assertEqual(self.call("manifest-counts", manifest, moving)[1],
                         self.call("results", live)[1])

    def aql_file(self, name, docs, *, pretty=True, count=None, success=True):
        """An AQL envelope as `hades db aql -f json` prints it: sorted keys, pretty."""
        value = {"command": "db.aql", "success": success, "timestamp": "t",
                 "data": {"count": len(docs) if count is None else count, "results": docs}}
        return self.write(name, json.dumps(value, indent=2 if pretty else None,
                                           sort_keys=True, ensure_ascii=False))

    def manifest_sha(self, docs):
        """The backup driver's per-collection digest of the same projection."""
        return hashlib.sha256(json.dumps(docs, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False).encode()).hexdigest()

    def test_collection_digest_matches_the_backup_manifest(self):
        """The streamed digest equals the backup driver's digest, across chunk splits."""
        docs = [{"_key": "a", "_id": "c/a", "text": "caf\u00e9 \"q\" ]}", "n": [1, 2.5]},
                {"_key": "b", "_id": "c/b", "nested": {"z": 1, "a": None}}]
        path = self.aql_file("c.raw.json", docs)
        # A tiny chunk forces documents and tokens to straddle reads.
        self.assertEqual(mw.collection_digest(path, chunk_size=3), (self.manifest_sha(docs), 2))
        self.assertEqual(self.call("collection-digest", path)[1], self.manifest_sha(docs) + "\n")

    def test_collection_digest_ignores_key_order_and_rev(self):
        """Key order and _rev do not change a collection's digest."""
        docs = [{"_key": "a", "_id": "c/a", "v": 1, "w": 2}]
        reordered = [{"w": 2, "v": 1, "_id": "c/a", "_key": "a", "_rev": "_hX1"}]
        self.assertEqual(mw.collection_digest(self.aql_file("1.json", docs)),
                         mw.collection_digest(self.aql_file("2.json", reordered, pretty=False)))

    def test_collection_digest_changes_with_one_field(self):
        """One changed field changes the digest although the count stays the same."""
        docs = [{"_key": "a", "v": 1}, {"_key": "b", "state": "open"}]
        changed = [{"_key": "a", "v": 1}, {"_key": "b", "state": "closed"}]
        self.assertNotEqual(mw.collection_digest(self.aql_file("1.json", docs)),
                            mw.collection_digest(self.aql_file("2.json", changed)))

    def test_empty_collection_digest_is_stable(self):
        """An empty collection digests as the hash of [], pretty-printed or not."""
        empty = hashlib.sha256(b"[]").hexdigest()
        self.assertEqual(mw.collection_digest(self.aql_file("1.json", [])), (empty, 0))
        self.assertEqual(mw.collection_digest(self.aql_file("2.json", [], pretty=False)),
                         (empty, 0))

    def test_collection_digest_refuses_a_partial_or_failed_result(self):
        """An envelope with a wrong count, failed, cut short or resultless is refused."""
        docs = [{"_key": "a"}]
        for path in (self.aql_file("count.json", docs, count=2),
                     self.aql_file("failed.json", docs, success=False),
                     self.write("cut.json", self.aql_file("whole.json", docs).read_text()[:-20]),
                     self.write("none.json", envelope({"count": 0}))):
            with self.subTest(path=path.name), self.assertRaises(mw.Refused):
                mw.collection_digest(path)

    def test_collection_digests_pair_with_manifest_digests(self):
        """collection-digests and manifest-digests print the same pairs for equal data."""
        rows = {"hades_reading_sessions": [{"_key": "s", "open": True}],
                "reading_ab_nodes": []}
        moving = self.write("moving.txt", "hades_reading_sessions\nreading_ab_nodes\n")
        for name, docs in rows.items():
            self.aql_file(f"contents-source-{name}.raw.json", docs)
        manifest = self.write("manifest.json", json.dumps({"collections": {
            name: {"count": len(docs), "sha256": self.manifest_sha(docs)}
            for name, docs in rows.items()}}))
        live = self.call("collection-digests", moving, self.root / "contents-source-")
        self.assertEqual(live[0], 0, live[1])
        self.assertEqual(live[1], self.call("manifest-digests", manifest, moving)[1])
        self.assertEqual(json.loads(live[1])[0][0], "hades_reading_sessions")

    def test_a_filesystem_error_is_a_one_line_refusal(self):
        """An OSError from add-managed is one line on stderr, with no traceback or path."""
        backup = self.root / "b"
        self.write("b/manifest.json", json.dumps({"database": "DB2", "files": {}}))
        self.write("registry/records/p.json", json.dumps({"snapshot": "s"}))
        (self.root / "ledger").mkdir()
        # Raised where add-managed first reads the ledger, past every Refused check.
        denied = PermissionError(errno.EACCES, "Permission denied",
                                 str(self.root / "ledger" / "op.json"))
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(mw, "inventory", side_effect=denied), \
                redirect_stdout(out), redirect_stderr(err):
            code = mw.main(["add-managed", str(backup), "DB2", str(self.root / "ledger"),
                            str(self.root / "registry")])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(),
                         "managed_workspace add-managed: Permission denied: op.json\n")

    def test_a_missing_ledger_is_refused_before_the_backup_changes(self):
        """A ledger path that is not a directory is a refusal, and the backup is untouched."""
        backup = self.root / "b"
        self.write("b/manifest.json", json.dumps({"database": "DB2", "files": {}}))
        self.write("registry/records/p.json", json.dumps({"snapshot": "s"}))
        code, out = self.call("add-managed", backup, "DB2", self.root / "no-ledger",
                              self.root / "registry")
        self.assertEqual(code, 1)
        self.assertIn("no-ledger is not a directory", out)
        self.assertNotIn("Traceback", out)
        self.assertEqual(sorted(p.name for p in backup.iterdir()), ["manifest.json"])

    def test_verifier_dir(self):
        """verifier-dir accepts the expected recovery directory and refuses another."""
        log = self.write("v.log", "Private recovery artifacts: /tmp/hades-recovery-ab12\n{}\n")
        self.assertEqual(self.call("verifier-dir", log)[1], "/tmp/hades-recovery-ab12\n")
        log.write_text("Private recovery artifacts: /var/x\n")
        self.assertEqual(self.call("verifier-dir", log)[0], 1)

    def test_check_ingest(self):
        """check-ingest needs completed to equal the file count."""
        ok = self.write("i.json", envelope({"completed": 3, "failed": 0,
                                            "embedding_profile_state": "ready"}))
        self.assertEqual(self.call("check-ingest", ok, 3), (0, "ingested 3 documents\n"))
        self.assertEqual(self.call("check-ingest", ok, 4)[0], 1)

    def test_query_sources(self):
        """query-sources matches an expected path behind the relative-file: scheme."""
        # Managed search names a root-relative file as relative-file:<path>
        # (profiled_documents/files.rs), so the match must look past the scheme.
        hits = [{"source_id": "relative-file:operations/x.md"},
                {"source_id": "relative-file:specs/db-setup-door.md"}]
        result = self.write("q.json", envelope({"results": hits}))
        code, out = self.call("query-sources", result, "specs/db-setup-door.md")
        self.assertEqual(code, 0, out)
        self.assertEqual(out, "1. relative-file:operations/x.md\n"
                              "2. relative-file:specs/db-setup-door.md\nPASS\n")
        code, out = self.call("query-sources", result, "specs/other.md")
        self.assertEqual(code, 1)
        self.assertTrue(out.endswith("FAIL: none of specs/other.md\n"))


if __name__ == "__main__":
    unittest.main()

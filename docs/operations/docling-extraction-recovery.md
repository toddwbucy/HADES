# Docling extraction and explicit recovery

The extraction service is `hades-extractor`, a Rust binary that links docling.rs.
It replaced the Python Docling service, which was removed in s9. Its design,
formats and settings are in [the extractor spec](../specs/rust-extractor.md), and
the retirement and its parity losses are in
[the s9 spec](../specs/retire-python-docling.md). This runbook covers finding and
re-extracting documents that a degraded extractor stored. The source files remain
unchanged.

## Conversion policy

The service fails closed. A conversion that is not a complete success returns an
INTERNAL gRPC error, which becomes a failed document in the Rust ingest envelope.
There is no automatic text-only fallback. `HADES_EXTRACTOR_FALLBACK` set to any
value refuses startup. The Rust client also rejects `pymupdf_fallback` responses,
the marker an old Python service wrote when it fell back, and the pipeline keeps a
stored document with that marker until a forced re-ingest.

OCR, picture OCR and formula enrichment are on by default. A request whose
per-request OCR contradicts the service policy fails. Metadata records the
settings, `extractor = "docling-rs"`, `docling_rs_version` and the completed
conversion status.

## Inventory before recovery

Use the existing supported read operations. Select the database explicitly and
provide credentials through the usual environment/configuration, never in commands.
Run `hades --db DATABASE db databases`, then `db stats` and `db collections` for
each authorized database. Identify the metadata collection of each document profile.

Count recorded fallback rows and distinguish missing provenance:

```bash
hades --db DATABASE db aql '
FOR d IN @@collection
  COLLECT extractor = NOT_NULL(d.extractor_metadata.extractor,
                              d.metadata.extractor, "unknown") WITH COUNT INTO n
  RETURN {extractor, count: n}' \
  --bind '{"@collection":"documents"}'
```

List exact recovery candidates without extracting their text:

```bash
hades --db DATABASE db aql '
FOR d IN @@collection
  FILTER d.extractor_metadata.extractor == "pymupdf_fallback"
      OR d.metadata.extractor == "pymupdf_fallback"
  RETURN KEEP(d, "_key", "_id", "_rev", "source_path", "source_rel",
                 "content_hash", "extractor_metadata", "metadata")' \
  --bind '{"@collection":"documents"}'
```

A zero fallback count proves only that no rows explicitly carry that marker.
Missing metadata cannot establish which extractor ran. Check the actual deployed
unit and retained journal as a separate evidence source.

## Explicit re-extraction

1. Review candidates, the original files, and their database/profile identities.
   Archive the old document/chunks/embeddings with supported `db export` or the
   existing backup procedure before replacement. Derived text and vectors change.
2. Check the extraction service with the real models, as "Reproduce the
   real-model check" below describes, and assert
   `metadata.extractor == "docling-rs"`, the value `hades-extractor`
   reports. Rows from the removed Python service carry `"docling"`. That
   check converts generated fixtures. The option to point a test at an
   operator's own PDF went with the Python test in s9. To check one, ingest
   that single file into a scratch database created for the check and read
   its metadata row with `db get`. Verify the configured embedder is
   available.
3. Check the deployed service as well. Step 2 tests a private copy on a private
   socket, and says nothing about the unit that step 4 will use. Confirm that
   the deployed unit runs `hades-extractor` and does not set
   `HADES_EXTRACTOR_FALLBACK`, which makes the service refuse to start:

   ```bash
   systemctl --user cat hades-extractor.service | grep -E 'ExecStart|HADES_EXTRACTOR_FALLBACK'
   systemctl --user show hades-extractor.service -p Environment
   ```

   Drop `--user` for a system unit. `ExecStart` must name `hades-extractor`, and
   `HADES_EXTRACTOR_FALLBACK` must appear in neither output.

   The unit check does not prove that `hades ingest` reaches that unit: the CLI
   takes its extractor socket from `HADES_EXTRACTOR_SOCKET` or
   `extraction.service.socket`, which can name another service. So also ingest
   one file into a scratch database created for the check, from the same shell
   and with the same environment and config that step 4 will use, and read
   `metadata.extractor` from its row with `db get`. It must be `docling-rs`.
   HADES has no drop command (#118), so an ArangoDB administrator removes the
   scratch database afterwards.
4. For one reviewed candidate, use its original source path, exact key, profile,
   and original root when `source_rel` was recorded:

   ```bash
   hades --db DATABASE ingest /original/root/paper.pdf \
     --collection PROFILE --id STORED_KEY --root /original/root --force
   ```

   For a standalone source without `source_rel`, omit `--root`. Missing or ambiguous
   source identities require operator resolution. Do not invent a new key or blindly
   process every row. The source identity collision guard remains active under force.
5. Inspect the per-document ingest envelope and read the same metadata row with
   `db get`. Confirm Docling provenance and expected chunks, then run semantic
   retrieval with the correct profile. Successful extraction alone is not indexing.

Without explicit `--force`, transaction-level replacement preserves a stored
fallback document and reports the required election. The replacement transaction
covers metadata, chunks, and embeddings, including deletion of obsolete derived
rows. A failed replacement leaves that prior data intact. This operation does not
retain earlier derived versions automatically, does not repair authored references,
and never rewrites authored interpretation or graphable-import collections. Source
metadata updates still occur after the content transaction, so inspect any reported
post-commit metadata failure before retrying.

## Reproduce the real-model check

Fetch the pinned models into a private directory with
`scripts/install/fetch_docling_models.sh`. The opt-in formats test then starts a
private `hades-extractor` service on a private socket, with the real models, and
converts generated Office, text and PDF fixtures through the HADES client. It
checks `extractor = "docling-rs"`, that each source file is unchanged, and that a
truncated PDF fails closed. It does not ingest or restart services, and it makes
no network request.

```bash
HADES_TEST_DOCLING_MODELS=/private/docling-models \
  cargo test -p hades-extractor --test formats -- --test-threads=1
```

Without `HADES_TEST_DOCLING_MODELS`, only the model-free Office and text case
runs, and the rest print a skip note. A missing or incomplete models directory
fails the test rather than selecting another extractor.

## Read-only deployed audit, 2026-10-17

This record predates `hades-extractor`. It audited the Python service.

At reviewed main revision `35a628e`, the installed versions matched the pin. The
user-level unit was `hades-extractor.service`. Neither inspected journal exposed
retained entries, so no historical fallback event count can be established.

The supported CLI enumerated 45 accessible databases. Every nonempty non-system
document collection was inspected for current and legacy extractor metadata. No
row explicitly recorded `pymupdf_fallback`; 651 source/provenance-bearing rows
had no named extractor. This does not prove that they used Docling.

A real PDF sent to the deployed service failed with `Docling failed and PyMuPDF
not available for fallback`. The same original PDF succeeded through the fixed
private CPU gRPC service with the pinned converter pair. Its source hash was
unchanged. No production re-ingestion, package upgrade, or service restart was
performed. Deployment and any reviewed recovery remain operator steps.

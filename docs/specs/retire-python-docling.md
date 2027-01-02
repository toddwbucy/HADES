# Retire the Python Docling extractor

Status: done, merged in PR 268. The text below is the design. Plan step s9 under goal g3.
Date: 2026-12-16.

## Merge precondition

Do not merge this change until every host whose user-level `hades-extractor`
unit runs `python -m extraction.server` has been switched to the
`hades-extractor` binary. Such a unit fails at its next start once its
checkout has this change. The workstation snapshot in
`docs/archive/installation-thinkpad-services.md` records one, and the managed-workspace
installer's own check (`systemctl --user is-active ... hades-extractor`) would
then fail on that host too. Step s13 switches the dev VM. This change edits no
host and no unit. It adds a note to that snapshot and to the installation
guide.

## Open questions

Each one was settled the conservative way, keep rather than delete, so the
build could go on. The owner can reverse any of them in review.

1. **The PDF layout probe.** `scripts/probe_pdf_layout.py` calls Python
   Docling directly. With it come `scripts/probe_pdf_layout.cjs`,
   `scripts/tests/test_probe_pdf_layout.py` and `docs/archive/pdf-layout-probe.md`.
   It is a dated experiment for guided reading, not part of the extraction
   path. It is kept, and its doc now says to install the pinned Docling pair
   in a private environment, because the services environment no longer has
   it. Delete it instead?
2. **Hosts that still run the Python service.** Settled: it is the merge
   precondition above, not a code change.
3. **Audit repros.** `docs/archive/audits/repros/extraction_cancellation.py` and
   `extraction_message_boundaries.py` import the removed module, so they no
   longer run. They are kept unchanged with the rest of `docs/archive/audits/`, as
   dated records whose hashes name the files they measured. Delete them?

## Intent

Step s8 (PR 264) replaced the Python gRPC extractor with `hades-extractor`, a
Rust service on docling.rs. It serves the same contract on the same socket,
and `services/systemd/hades-extractor.service` already runs it. The Python
service under `services/extraction` stayed in the tree until this step.

This step removes the Python extractor, its tests, and the Python
dependencies that only it used. Python stays for the embedder, the trainer and
the adapters.

Why now:

- Two implementations of one contract drift apart. A fix in one is not a fix
  in the other.
- The Python service's dependencies are 64 of the 111 packages in the CI lock,
  among them pandas, scipy, OpenCV and torchvision. CI installs all of them
  for tests of a service nothing runs.
- A stale Python path invites a silent fallback, which s8 named an anti-goal.

## What goes

| Path | Why it goes |
|---|---|
| `services/extraction/` (server, config, Docling and LaTeX backends, README) | The service itself |
| `services/tests/test_docling_backend.py` | Tests the Python backend |
| `services/tests/test_docling_formats.py` | Ported to `crates/hades-extractor/tests/formats.rs` in s8 |
| `services/tests/test_extraction_ownership.py` | Ported to the service and contract tests in s8 |
| `services/tests/test_latex_limits.py` | Ported to `crates/hades-extractor/src/archive.rs` in s8 |
| `docling` and `docling-core` in `services/pyproject.toml` | Only the service imported them |
| `docling` and `docling-core` in `services/requirements-ci.in`, and the 62 packages the lock held only for them | Only the four tests above imported them |
| `install-extractor` in `services/Makefile` | It substitutes `@SERVICES_DIR@`, which the Rust unit no longer has, so it installs a unit with a literal `@BIN_DIR@`. `docs/installation.md` installs the Rust unit |
| `extraction.server` in the import list of `scripts/test_python_distribution.py` | The module is gone |

Each dropped package was checked: no tracked Python file imports it, apart
from the removed files and the two cases below. The full suite then ran in a
fresh environment built from the new lock.

- `scripts/probe_pdf_layout.py` imports `docling`. See open question 1.
- `scripts/test_guided_reading.py` imported `docx` (python-docx), which came
  only through Docling. It now writes its DOCX fixture with the standard
  library. See "The check".

Every Python test that goes has a Rust counterpart from s8:

| Python test | Rust test |
|---|---|
| `test_latex_limits.py` | `archive.rs` tests: source, member, stream, PAX and header limits, safe extraction |
| `test_extraction_ownership.py` | `service.rs` and `tests/contract.rs`: admission, drain, cancellation, upload cleanup, 8 MiB upload and 12 MiB response |
| `test_docling_formats.py` | `tests/formats.rs` |
| `test_docling_backend.py` | `mapping.rs`, `reading.rs`, `route.rs` tests, and `tests/contract.rs` `document_extensions_are_all_supported` for the routing pin |

## What stays, and why

- **The Python extraction stubs.** `services/setup.py` and `make proto-gen`
  still generate `persephone/extraction` bindings.
  `scripts/tests/extractor_acceptance.py`, the s8 acceptance gate, is a Python
  gRPC client of `hades-extractor` and reads them from `services/generated`.
  `grpcio` and `protobuf` stay for the trainer anyway.
- **`proto/persephone/extraction/extraction.proto`.** It is the contract.
- **The `pymupdf_fallback` refusals** in `persephone/extraction.rs`, the
  profiled file path and the orchestrator. The orchestrator one protects
  documents already stored with that marker. The client one costs nothing and
  keeps the contract closed.
- **`transformers`** in the CI lock. The Jina tests import it. Its comment
  moves, because it sat under the Docling heading.
- **`pillow`** in `services/pyproject.toml`. Jina V4's remote modeling code
  imports PIL at load, so any model load needs it, not only image inputs. Only
  the CI lock drops it, because no CPU test imports it.
- **`torchvision`**, now declared in `services/pyproject.toml` (floor 0.29.1,
  the version the CI lock last resolved). Jina V4's remote code builds its
  processor at load, and the processor's Qwen2-VL video processor raises
  ImportError without torchvision under the pinned transformers 4.52.4. Docling
  had pulled it in transitively, so dropping Docling would have broken a fresh
  embedder install. The CI lock does not take it, because no CPU test needs it.
- **`start-extraction` and `stop-extraction`** in `services/Makefile`. They
  call `systemctl` on the unit name, which is the same for the Rust service.
- **Dated records.** The CHANGELOG history, `docs/archive/audits/`,
  `docs/archive/evidence/`, earlier specs and plans, and the workstation snapshots
  keep their text. They describe what was true when written. The workstation
  services snapshot gets a short note (open question 2).

## The check

"The extraction tests pass against docling.rs."

These run in CI and exercise docling.rs or the service around it:

- `cargo test -p hades-extractor --test contract --test scanned --test socket
  --test binary --test formats`.
- The crate's unit tests in `cargo test --workspace --lib --bins`, which
  convert Markdown through real docling.rs without models.
- `cargo test -p hades-core --test extraction_client`.

One gap needed closing. In CI, `test_docling_formats.py` ran the real Python
converters for DOCX, PPTX, XLSX, HTML, Markdown, text, CSV, AsciiDoc and VTT
over gRPC, with no models. Its Rust port, `office_and_text_formats_convert`,
needs `HADES_TEST_DOCLING_MODELS` and skips on the runner. Deleting the Python
test would leave CI with no real conversion of those formats. So
`formats.rs` gains `office_and_text_formats_convert_without_models`. It runs
the same fixtures through the same gRPC harness, with a models directory that
does not exist. These formats use declarative backends, so docling.rs never
opens a model for them. For the same reason, `docling_json_reads_as_text`,
`audio_fails_closed` and `video_fails_closed` now use that harness and run in
CI too: a `.json` is read as text before docling.rs, and audio and video are
refused by format. Only `office_and_text_formats_convert` (the production
config) and `truncated_pdf_fails_closed` still need models.

Tests that ran against the Python service and are repointed:

- **`scripts/test_guided_reading.py`**, the opt-in guided-reading browser
  flow. It started `python -m extraction.server`. It now starts the
  `hades-extractor` debug binary next to `hades` and `hades-viewer`, with
  `DOCLING_RS_MODELS_DIR` and one worker. The runner flag
  `--reading-model-cache` (a Hugging Face cache) becomes `--reading-models-dir`
  (a docling.rs models directory). The DOCX fixture is written with
  `zipfile`, so the interpreter needs no third-party package. The flow itself
  was not run, but the fixture was converted once through the model-free
  docling.rs converter: it gives the title, the passage the browser selects,
  and the one-row table, and its reading view builds.
- **The real-PDF check** in `docs/operations/docling-extraction-recovery.md`
  ran `test_docling_formats.py`. It now runs the opt-in Rust formats test.

No CI job started the Python service. `python-contracts` imported its modules
in-process, and those tests go with it.

## Parity losses, accepted

s8 accepted most of these. s9 makes them final, because no Python path is
left to fall back to.

- **Docling JSON is read as text, not converted into structure.** The s8
  security fix F1.
- **No GPU extraction.** Python accepted `HADES_EXTRACTOR_DEVICE=auto` or
  `cuda`. The Rust service runs on the CPU only and refuses any other device.
- **The Python regex LaTeX parser** is gone. docling.rs's LaTeX backend reads
  the main `.tex`.
- **Formats that Python converted only with optional upstream extras** (legacy
  Office through LibreOffice, XBRL, audio through ASR) are not verified on
  docling.rs. Audio and video fail closed, as they did without the extras.
- **The metadata keys `docling_version` and `docling_core_version`** are gone.
  No client reads them. `docling_rs_version` replaces them.
- **No rollback by configuration.** Going back to Python means reverting this
  change or deploying an earlier tag.

## Approaches

- **A. Remove every Python-extraction-only file and dependency in one change.
  Keep the generated stubs for the acceptance script. (Picked.)** It finishes
  s8 and leaves one implementation.
- **B. Remove the service, keep Docling in the dependencies for the probe.**
  It keeps 64 packages installed in CI for an experiment script.
- **C. Keep `services/extraction` as an unmaintained fallback and drop it
  from CI only.** Untested code that can still be started is the silent
  fallback s8 named an anti-goal.
- **D. Also drop the Python extraction stubs and port the acceptance script
  to Rust.** It changes the tool that measured s8 on VM 180, which is outside
  this step.

## Risks

- **A host still runs the Python service** from a checkout that pulls this
  change. Its next start fails with a missing module. Open question 2.
- **A dropped package was used indirectly.** The grep covers direct imports
  only. The CI suite run in a fresh environment from the new lock covers the
  rest.
- **The embedder leaned on a package only Docling installed.** The review
  read the pinned Jina V4 remote code. torchvision is required, as above, and
  is now declared. pandas, OpenCV, timm and einops are not imported by that
  code. The full static import set is covered. A lazy import deeper in the
  forward path would show only in a real model load, which needs the model
  and a GPU, so this change does not run it.
- **The lock drifts.** It was regenerated with the command recorded in
  `requirements-ci.in`. uv kept every remaining pin, so the diff only deletes
  lines.
- **The model-free formats test passes for the wrong reason,** for example by
  reading a format as text. It asserts `extractor == docling-rs` and the
  fixture sentence in `full_text`, and the fixtures are binary ZIP packages
  for the Office formats, so a text read would not contain the sentence.

## Rulings

Ruling (planner call, owner to confirm): every Python test that goes has a
Rust counterpart from s8. The table under "What goes" is the evidence.

Ruling (planner call, owner to confirm): the Python extraction stubs stay,
because the s8 acceptance script uses them.

Ruling (planner call, owner to confirm): the `pymupdf_fallback` refusals stay
in the Rust client and pipeline.

Ruling (planner call, owner to confirm): `install-extractor` is removed from
`services/Makefile` rather than fixed. The installation guide owns the Rust
unit's install, and a second copy in the Python Makefile would drift.

Ruling (planner call, owner to confirm): a model-free formats test is added to
CI, so CI keeps a real conversion of the Office and text formats.

Ruling (planner call, owner to confirm): the guided-reading flag
`--reading-model-cache` is renamed to `--reading-models-dir`, because its
meaning changed. A kept name would accept a Hugging Face cache and fail late.

Ruling (planner call, owner to confirm): dated records keep their text. Only
documents that describe the current system are edited. The one exception is the
`[Unreleased]` CHANGELOG line from s8 saying the Python extractor stays until
s9. It is deleted, because the same release now removes it.

Ruling (planner call, owner to confirm): the comments in `crates/hades-extractor`
that say which Python file a module was ported from stay. They record
provenance, and git history holds the files.

Ruling (planner call, owner to confirm): `docs/frontend-workspace.md` said to
keep extraction in the Python service. That direction was reversed by s8, and
the paragraph now says so.

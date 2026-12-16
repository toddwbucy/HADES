# Retire the Python Docling extractor: implementation plan

**Goal:** Remove the Python extractor under `services/extraction`, its tests
and the dependencies only it used, and keep CI proving extraction against
docling.rs.

**Spec:** `docs/specs/retire-python-docling.md`. Read it first. Its rulings
decide what goes and what stays.

**Environment for every Rust command:**

```bash
export OPENSSL_LIB_DIR=<OpenSSL 3 lib dir> OPENSSL_INCLUDE_DIR=<OpenSSL 3 include dir> \
  RUSTFLAGS="-C link-arg=-Wl,-rpath,<OpenSSL 3 lib dir>" CARGO_TARGET_DIR=<private target dir>
```

Only where the system OpenSSL is not version 3. See the OpenSSL note in
`docs/installation.md`.

**Python test environment:** a scratch venv on Python 3.12, built from the
hashed lock exactly as the `python-contracts` CI job does. Never the system
Python, never a running service's venv.

Every commit updates `CHANGELOG.md` under `[Unreleased]` in the same commit.

---

### Task 1: Spec and plan

- [ ] Commit the spec and this plan.
- Verify: `grep -nP '[^\x00-\x7F]' docs/specs/retire-python-docling.md docs/superpowers/plans/2026-12-16-retire-python-docling.md` prints nothing.

### Task 2: A model-free formats test in CI

Files: `crates/hades-extractor/tests/formats.rs`, `.github/workflows/ci.yml`
(comment only), `docs/specs/workstation-specific-tests.md`.

- [ ] Split `harness(models)` into a harness that takes a `Config`.
- [ ] Add `office_and_text_formats_convert_without_models`: the same fixtures
  and assertions as `office_and_text_formats_convert`, with a `Config` whose
  models directory does not exist, so it runs without `HADES_TEST_DOCLING_MODELS`.
- [ ] Share the per-fixture loop between both tests.
- Verify: `cargo test -p hades-extractor --test formats -- --test-threads=1`
  runs the new test (not a skip note) and passes.

### Task 3: Repoint the guided-reading browser flow

Files: `scripts/test_guided_reading.py`, `scripts/test_isolated_database.py`,
`docs/guided-reading.md`.

- [ ] Start `$CARGO_TARGET_DIR/debug/hades-extractor` instead of
  `python -m extraction.server`, with `DOCLING_RS_MODELS_DIR`, one worker and
  OCR off. Drop `HF_HOME` and `HF_HUB_OFFLINE`.
- [ ] Rename `--model-cache` to `--models-dir`, and the runner's
  `--reading-model-cache` to `--reading-models-dir`.
- [ ] Write the DOCX fixture with `zipfile`, so python-docx is not needed.
- [ ] Update the guided-reading doc: build three binaries, fetch models, no
  Python stubs needed to run a reading workspace.
- Verify: `python3 -m unittest discover -s scripts/tests -p 'test_*.py'`
  passes, `python3 -m py_compile scripts/test_guided_reading.py` passes, and
  the generated DOCX opens with `zipfile` and carries the passage text. The
  browser flow itself needs ArangoDB, Chromium and models (not run locally).

### Task 4: Remove the service, its tests and its dependencies

Files: `services/extraction/`, four `services/tests/test_*.py`,
`services/pyproject.toml`, `services/requirements-ci.in`,
`services/requirements-ci.txt`, `services/Makefile`,
`scripts/test_python_distribution.py`.

- [ ] `git rm -r services/extraction` and the four tests.
- [ ] Drop `docling` and `docling-core` from `pyproject.toml` and from
  `requirements-ci.in`. Move the `transformers` line under its own comment.
- [ ] Regenerate the lock with the command recorded in `requirements-ci.in`.
  The diff must only delete lines.
- [ ] Remove `install-extractor` from the Makefile.
- [ ] Drop `extraction.server` from the distribution test's import list.
- Verify:
  - `diff` of old and new lock package names shows deletions only.
  - In a fresh venv from the new lock: `python -m pip install --require-hashes --only-binary=:all: ... -r services/requirements-ci.txt`, then
    `make -C services proto-gen PROTO_DIR=../proto PYTHON=...` and
    `python -m pytest services/tests -v` pass.
  - `python scripts/test_python_distribution.py` passes, or what it cannot
    do offline is named.

### Task 5: Documents that describe the current system

Files: `CLAUDE.md`, `README.md`, `services/README.md`,
`docs/installation.md`, `docs/operations/docling-extraction-recovery.md`,
`docs/pdf-layout-probe.md`, `docs/frontend-workspace.md`,
`docs/specs/workstation-specific-tests.md`,
`docs/installation-thinkpad-services.md`,
`crates/hades-core/src/ingest_routing.rs` and
`crates/hades-core/src/persephone/extraction.rs` (comments),
`services/systemd/hades-trainer.service` (comment).

- [ ] Replace descriptions of the Python service with the Rust one, or remove
  them.
- [ ] Leave dated records alone (spec ruling).
- Verify: `cargo fmt --all -- --check`, and a grep for `services/extraction`,
  `extraction.server`, `docling_backend`, `latex_backend`, `docling==` and
  `docling-core` outside dated records prints nothing unexpected.

### Task 6: Full verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace --lib --bins`
- [ ] `cargo test -p hades-extractor`
- [ ] The CI `cargo test` service-free targets that touch extraction:
  `cargo test -p hades-core --test extraction_client`.
- [ ] The Python CPU contract suite as CI runs it.
- [ ] `python3 -m unittest discover -s scripts/tests -p 'test_*.py' -v`
- [ ] The leftover-reference grep.

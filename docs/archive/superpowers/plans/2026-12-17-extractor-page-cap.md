# Extractor Page Cap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `hades-extractor` refuses a PDF with more pages than `HADES_EXTRACTOR_MAX_PAGES` (default 2,000) with `INVALID_ARGUMENT`, before it converts or scans the file.

**Architecture:** `Config` gains `max_pages: Option<usize>`. In `service.rs`, the `Route::DoclingPdf` arm counts pages with `docling::pdf_page_count` on the file's bytes and refuses over the cap, before `detect_scanned` and the converter. Today every failure past admission is a `Failure(String)` mapped to `INTERNAL`; `Failure` gains a `tonic::Code` so this one refusal can be `INVALID_ARGUMENT`.

**Tech Stack:** Rust 1.98.1, docling 2.100.1 (`pdf` feature), tonic, lopdf (test fixtures).

**Spec:** `docs/superpowers/specs/2026-12-16-extractor-page-cap-design.md`

## Global Constraints

- Setting name `HADES_EXTRACTOR_MAX_PAGES`, default `2000`, `0` turns the cap off.
- A value that does not parse as a non-negative integer is `ConfigError::Invalid { key: "HADES_EXTRACTOR_MAX_PAGES", .. }`, so the binary exits 2 (`EXIT_CONFIG`) and names the setting.
- Refusal: gRPC `INVALID_ARGUMENT`, message exactly `PDF has {n} pages, over HADES_EXTRACTOR_MAX_PAGES ({cap})`, numbers without separators (`PDF has 2001 pages, over HADES_EXTRACTOR_MAX_PAGES (2000)`).
- A page count that fails (garbage, encrypted, truncated) is not a refusal: the conversion runs as today and reports its own error.
- Only `Route::DoclingPdf` is capped. Archives, images and passthrough are untouched.
- Every other failure keeps its `INTERNAL` code and its message, byte for byte.
- No time budget (`document_timeout`): ruled out in hub choice c-mxqz94gv.
- `CHANGELOG.md` entry under `[Unreleased]` in the same commit as the behaviour.
- Comments explain why, citing the VM 180 bomb run (`docs/evidence/extractor-deployment-checks-2026-12-17.json`).

## Review Focus

1. A PDF sent as upload bytes (`content`, not `file_path`) is capped the same way. Test in Task 2.
2. A refusal frees its worker lease and removes its upload: the next request converts, and the upload root is empty. Test in Task 2.
3. A file of exactly the cap converts (the boundary is "over", not "at"). Test in Task 2.
4. A PDF whose count fails still converts with auto OCR (`undetectable_pdf_converts_with_auto_ocr` must pass unchanged). Task 2, Step 4.
5. `-1`, ` 2000` and `2k` are refused at startup, not read as 0 or as the default. Test in Task 1.

---

### Task 1: The setting

**Files:**
- Modify: `crates/hades-extractor/src/config.rs` (struct `Config`, `from_lookup`, tests)
- Modify: `crates/hades-extractor/tests/binary.rs` (one new test)
- Modify: `services/systemd/extractor.conf`, `deploy/systemd/extractor.env.example`, `docs/specs/rust-extractor.md` (Configuration table, around line 318)

**Interfaces:**
- Produces: `pub const DEFAULT_MAX_PAGES: usize = 2000;` and `Config::max_pages: Option<usize>` (`None` = no cap). Task 2 reads `self.config.max_pages`.

- [x] **Step 1: Write the failing config tests** in `config.rs`'s test module, using its `load_with` helper:

```rust
#[test]
fn max_pages_defaults_to_2000() {
    let d = models_dir();
    assert_eq!(load_with(&d, &[]).unwrap().max_pages, Some(2000));
}

#[test]
fn max_pages_zero_means_no_cap() {
    let d = models_dir();
    let c = load_with(&d, &[("HADES_EXTRACTOR_MAX_PAGES", "0")]).unwrap();
    assert_eq!(c.max_pages, None);
}

#[test]
fn max_pages_must_be_a_plain_number() {
    let d = models_dir();
    for bad in ["-1", " 2000", "2k", ""] {
        assert!(
            matches!(
                load_with(&d, &[("HADES_EXTRACTOR_MAX_PAGES", bad)]),
                Err(ConfigError::Invalid { key: "HADES_EXTRACTOR_MAX_PAGES", .. })
            ),
            "{bad:?} must be refused"
        );
    }
}
```

- [x] **Step 2: Write the failing binary test** in `tests/binary.rs`: `bad_max_pages_exits_2`. Run the built binary (as the other tests there do, via `env!("CARGO_BIN_EXE_hades-extractor")`) with `DOCLING_RS_MODELS_DIR` set to `fake_models()`, a socket under a tempdir, and `HADES_EXTRACTOR_MAX_PAGES=2k`. Assert exit code `Some(2)` within 10 s and that stderr contains `HADES_EXTRACTOR_MAX_PAGES`.

- [x] **Step 3: Run them to see them fail**

Run: `cargo test -p hades-extractor --lib config:: && cargo test -p hades-extractor --test binary bad_max_pages`
Expected: compile error, no field `max_pages`; the binary test exits 0 or is killed, not 2.

- [x] **Step 4: Implement** `DEFAULT_MAX_PAGES` and `max_pages` with `parse_num::<usize>`, mapping `0` to `None` as `idle_timeout` does. The why-comment cites the 200,000-page file that held a worker for 28 minutes on VM 180.

- [x] **Step 5: Document the setting.** In `extractor.conf` and `extractor.env.example`, after `HADES_EXTRACTOR_WORKERS`, add a two-line comment and `HADES_EXTRACTOR_MAX_PAGES=2000`. Comment text: `# A PDF with more pages is refused (INVALID_ARGUMENT) before conversion. 0 turns the cap off.` In `rust-extractor.md`, add the table row `| HADES_EXTRACTOR_MAX_PAGES | 2000 | a PDF over this many pages is refused before conversion, 0 no cap |` (with backticks as the other rows) and a line under "The service refuses to start if:" for a value that does not parse.

- [x] **Step 6: Run to verify**

Run: `cargo test -p hades-extractor --lib config:: && cargo test -p hades-extractor --test binary bad_max_pages`
Expected: PASS.

- [x] **Step 7: Commit** `Add HADES_EXTRACTOR_MAX_PAGES, default 2000 (s18)`. No CHANGELOG yet: the setting does nothing until Task 2, which writes the entry.

### Task 2: The refusal

**Files:**
- Modify: `crates/hades-extractor/src/service.rs` (`Failure`, `internal`, the `Route::DoclingPdf` arm of `process`, the `extract` handler's error map)
- Modify: `crates/hades-extractor/tests/contract.rs` (new tests)
- Modify: `docs/specs/rust-extractor.md` ("Concurrency and lifecycle": a refused PDF is never admitted to the converter)
- Modify: `CHANGELOG.md` (`[Unreleased]` / `### Added`)

**Interfaces:**
- Consumes: `Config::max_pages: Option<usize>` from Task 1.
- Produces: `struct Failure { code: tonic::Code, msg: String }`, `fn internal(msg) -> Failure` (code `Internal`, unchanged callers), `fn invalid_argument(msg) -> Failure`. The handler maps it with `Status::new(f.code, f.msg)`. Keep `Failure` small: `tonic::Code` is a fieldless enum, so `clippy::result_large_err` still holds.

- [x] **Step 1: Write the failing contract tests** in `tests/contract.rs`, with `build_pdf`/`write_pdf` from `tests/common/pdf_fixture.rs` and `vec![PageSpec::letter(); n]`:

```rust
#[tokio::test]
async fn pdf_over_the_page_cap_is_refused_before_conversion() {
    let h = harness(&[]).await;
    let pages = vec![PageSpec::letter(); 2001];
    let path = write_pdf(h.work.path(), "long.pdf", &pages);
    let s = status(h.client.extract_file(&path, ExtractOptions::all()).await.unwrap_err());
    assert_eq!(s.code(), tonic::Code::InvalidArgument);
    assert_eq!(s.message(), "PDF has 2001 pages, over HADES_EXTRACTOR_MAX_PAGES (2000)");
    assert!(h.shared.calls().is_empty(), "the converter must not run");

    // Uploads are capped too, and a refusal frees its lease and its upload.
    let s = status(
        h.client.extract_bytes("long.pdf", build_pdf(&pages), ExtractOptions::all())
            .await.unwrap_err(),
    );
    assert_eq!(s.code(), tonic::Code::InvalidArgument);
    assert!(h.upload_dir_is_empty());
    let ok = write_pdf(h.work.path(), "ok.pdf", &vec![PageSpec::letter(); 2000]);
    let r = h.client.extract_file(&ok, ExtractOptions::all()).await.unwrap();
    assert_eq!(r.metadata["format"], "pdf");
    assert_eq!(h.shared.calls().len(), 1);
}

#[tokio::test]
async fn page_cap_zero_converts_any_length() {
    let h = harness(&[("HADES_EXTRACTOR_MAX_PAGES", "0")]).await;
    let path = write_pdf(h.work.path(), "long.pdf", &vec![PageSpec::letter(); 2001]);
    h.client.extract_file(&path, ExtractOptions::all()).await.unwrap();
    assert_eq!(h.shared.calls().len(), 1);
}
```

Adjust helper names to what the file has if they differ (`extract_bytes`, `upload_dir_is_empty`, `status` exist today).

- [x] **Step 2: Run them to see them fail**

Run: `cargo test -p hades-extractor --test contract page_cap`
Expected: FAIL, the 2,001-page file converts.

- [x] **Step 3: Implement.** Convert `Failure` and the handler's map as in Interfaces. In `process`, the `Route::DoclingPdf` arm becomes: `ocr_policy()?`, then the cap, then `detect_scanned`. The cap order matters: `detect_scanned` walks every page with lopdf, so it must not run on a file the cap refuses. The cap reads the file with `std::fs::read`, calls `docling::pdf_page_count(&bytes, None)`, and drops the bytes before conversion. `Ok(n)` over the cap returns `invalid_argument(...)` with the exact message and logs `tracing::warn!(pages = n, cap, "PDF refused: over the page cap")`. `Err(_)` logs at debug and falls through. Skip the read entirely when `max_pages` is `None`.

- [x] **Step 4: Run the whole crate**

Run: `cargo test -p hades-extractor && cargo clippy -p hades-extractor --all-targets -- -D warnings && cargo fmt --all -- --check`
Expected: all pass, including the unchanged `undetectable_pdf_converts_with_auto_ocr` and every existing `INTERNAL` message assertion.

- [x] **Step 5: CHANGELOG and spec.** Entry under `[Unreleased]` / `### Added`: the extractor refuses a PDF over `HADES_EXTRACTOR_MAX_PAGES` (default 2,000, `0` off) with `INVALID_ARGUMENT` before conversion, after a 200,000-page file held a worker for 28 minutes on VM 180. One sentence in `rust-extractor.md` "Concurrency and lifecycle" after "A request is never cancelled midway": a PDF over the cap is refused before it reaches a converter, so the no-cancel rule never holds a worker on it.

- [x] **Step 6: Commit** `Refuse a PDF over the page cap before conversion (s18)`.

### Task 3: Check on VM 180 (controller, not a subagent)

**Files:**
- Create: `docs/evidence/extractor-page-cap-2026-12-17.json`

- [x] **Step 1:** Build `cargo build --release --locked -p hades-extractor`, copy to VM 180, install to `/usr/local/bin/hades-extractor` (keep the soaked binary as `.pre-s18`), `systemctl restart hades-extractor`. `/etc/hades/extractor.conf` gets no new line: the default applies.
- [x] **Step 2:** Send `/srv/hades-check` 200,000-page bomb by path with a 30 s client deadline. Expected: `INVALID_ARGUMENT`, message `PDF has 200000 pages, over HADES_EXTRACTOR_MAX_PAGES (2000)`, wall time under 1 s, `NRestarts` unchanged.
- [x] **Step 3:** Run the 12-file corpus as in the 2026-12-17 checks. Expected: 12/12 ok, each `full_text` sha256 equal to the pre-s18 binary's run on the same files.
- [x] **Step 4:** Write the evidence JSON (bomb row, corpus hashes both ways, binary sha256s), commit `Record the page-cap check on VM 180 (s18)`.

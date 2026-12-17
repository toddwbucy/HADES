
# Design: a page cap for hades-extractor (s18)

A PDF with more pages than `HADES_EXTRACTOR_MAX_PAGES` is refused by name before conversion. The default is 2,000. The count comes from docling.rs itself, so the cap sees the same document the conversion would.

## Why

On VM 180, a 28 MB PDF of 200,000 blank pages held one of three workers at about 5 cores for 28 minutes. The client had given up at 900 s. The service never cancels admitted work, so three such files would stop all extraction. The owner picked the page cap in hub choice c-mxqwgfez.

## Design

- **Setting.** `HADES_EXTRACTOR_MAX_PAGES`, default `2000`. `0` turns the cap off, as `0` does for `HADES_EXTRACTOR_IDLE_TIMEOUT`. A value that does not parse stops the service with exit 2, and the journal names the setting.
- **Count.** `docling::pdf_page_count(bytes, None)`, run on the bytes the conversion reads. It opens the document with the object model the conversion uses, and renders nothing.
- **Where.** In the `DoclingPdf` route, inside the blocking task, before the converter runs. Also on the generic `Docling` route when docling.rs would read the file as a PDF: an extension its table does not know, or none, with bytes that sniff as PDF (added in review, 2026-12-17). Archives and images are untouched: LaTeX and METS archives hold no PDFs this route reads.
- **Refusal.** gRPC `INVALID_ARGUMENT`, with the message "PDF has N pages, over HADES_EXTRACTOR_MAX_PAGES (2000)". The HADES client fails that one file, and the ingest goes on to the next.
- **A count that fails.** The conversion runs as today and reports its own parse error. The cap adds no new failure for a damaged file.
- **Files.** `crates/hades-extractor/src/config.rs`, `service.rs`, `services/systemd/extractor.conf`, `deploy/systemd/extractor.env.example`, `docs/specs/rust-extractor.md` (its Configuration table), `CHANGELOG.md`.

## Checks

- Unit tests: a 2,001-page PDF is refused with `INVALID_ARGUMENT` and the page count in the message. A 2,000-page PDF converts. With the cap at `0`, the 2,001-page PDF converts. A bad value exits 2.
- On VM 180: the 200,000-page file from `scripts/tests/make_pdf_bombs.py` is refused in under a second. The 12-file corpus still converts with the same output.

## Not in this step

docling.rs also has a time budget per document (`document_timeout`). It stops between pages and returns the pages it finished as a partial result. The page cap does not bound a short PDF whose pages are each very slow. The time budget would. It is a little more code, but a cut-off document is stored with missing pages, so ingest has to report it as partial. The owner ruled on it separately.

**Ruling (2026-12-17):** cap only (hub choice c-mxqz94gv). The time budget is out of this step. The only slow case measured was the many-page file, and partial documents need their own reporting work.

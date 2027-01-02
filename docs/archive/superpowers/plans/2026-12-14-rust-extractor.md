# Rust extractor service (docling.rs) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `hades-extractor`, a Rust gRPC service that links docling.rs 2.100.1 and serves the existing `persephone.extraction` contract on the existing socket, replacing the Python Docling service.

**Architecture:** A new workspace crate, `crates/hades-extractor`, implements the `ExtractionService` trait that `hades-proto` already generates. Conversion sits behind a `Converter` trait, so every contract test runs with a fake. The real converter builds one `docling::DocumentConverter` per worker, each with its own `WarmPipeline`. All response mapping and the reading view are computed from `DoclingDocument::export_to_json_value()`, the DoclingDocument JSON schema, because the Rust `DoclingDocument` is a flat node list that cannot be deserialized and has no per-table Markdown export.

**Tech Stack:** Rust 1.98.1 (edition 2024), tonic/prost 0.13, tokio, `docling = "=2.100.1"` (`default-features = false`, features `preserve-order`, `pdf`), `lopdf = "0.45"` (already in the tree through docling-pdf), `tar`, `flate2`, `tempfile`.

**Spec:** `docs/specs/rust-extractor.md` (approved on the hub, q-mxnu7ts8). Read it before starting. This plan argues from it.

## Global Constraints

- Contract unchanged: `proto/persephone/extraction/extraction.proto` is not edited. Socket default `/run/hades/extractor.sock`, overridable by `HADES_EXTRACTOR_SOCKET`. 16 MiB max message each way.
- CPU only. `gpu_available = false`. No `cuda`, `coreml` or `directml` feature. `HADES_EXTRACTOR_DEVICE` set to anything but `cpu` refuses startup.
- No network. The `docling` dependency is `default-features = false`, so `fetch-images`, `fetch-url`, `asr`, `vlm`, `ner`, `youtube` and `heif` are absent. `cargo tree -p hades-extractor -e normal | grep -E 'ureq|reqwest'` must print nothing.
- Defaults (hub q-mxnojrnn): OCR on (engine `ppocr`, language `en`), picture OCR on, formula enrichment on, picture classification on, INT8 models (docling.rs's default when the INT8 files are present), table structure on, forced full-page OCR when the PDF is detected as scanned.
- Fail closed. No text from a weaker path after a docling.rs failure. No truncation of `full_text` or the reading view.
- `metadata["extractor"] = "docling-rs"`. Never `pymupdf_fallback`.
- Workspace rules: every dependency version in the root `Cargo.toml` `[workspace.dependencies]`, crates use `dep.workspace = true`. `thiserror` in library modules, `anyhow` only in `main.rs`. `tracing` for logs, never `println!`. Comments explain why.
- Every commit passes `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`. `CHANGELOG.md` gets its entry under `[Unreleased]` in the PR.
- Archive limits, copied from `services/extraction/latex_backend.py`: 500 members, 200 MiB expanded, 201 MiB decompressed stream, 1 MiB per extended header, 4 MiB extended metadata in total, 200 MiB of source.
- Reading view at most 4 MiB (`4 * 1024 * 1024` bytes), else an error.
- Model checksums: `scripts/install/docling-models.sha256` (committed with the spec) is the only source of truth for model files.
- Memory: unit `MemoryMax=16G`. Default worker count is measured on VM 180 against a 12 GiB peak (Task 8).

## Review Focus

1. **An upload whose `file_path` is hostile** (`../../etc/x.pdf`, an absolute path, or no extension) must be written only inside the service's private temporary directory, keeping only the final extension. Test in Task 5.
2. **A path request for a missing file, a directory or an unreadable file** must return gRPC `INTERNAL` with "File not found" or "not a regular file" or the read error, never a panic and never success. Test in Task 5.
3. **A corrupt, encrypted or truncated PDF** must return an error status, not success with empty text. Test with the fake in Task 5, and with a truncated real PDF in Task 8.
4. **A client that disconnects mid-conversion** must not cancel the work. The temporary upload is removed after the work ends, and the in-flight count returns to zero. Test in Task 5.
5. **Scanned detection that cannot parse a PDF** (encrypted, malformed) must not block conversion. The PDF converts with OCR mode `auto`, `metadata["scanned"] = "unknown"`, and a warning is logged. Test in Task 3 for the detector and Task 5 for the metadata.

---

### Task 1: Crate, dependencies and configuration

**Files:**
- Modify: `Cargo.toml` (workspace members and `[workspace.dependencies]`)
- Create: `crates/hades-extractor/Cargo.toml`
- Create: `crates/hades-extractor/src/lib.rs`
- Create: `crates/hades-extractor/src/config.rs`
- Test: `crates/hades-extractor/src/config.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Produces:
  - `pub struct Config { pub socket: PathBuf, pub ocr: bool, pub picture_ocr: bool, pub formula_enrichment: bool, pub idle_timeout: Option<Duration>, pub workers: usize, pub models_dir: PathBuf }`
  - `impl Config { pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Config, ConfigError> }`. `main` passes `|k| std::env::var(k).ok()`.
  - `#[derive(thiserror::Error, Debug)] pub enum ConfigError { Device(String), Fallback, MissingModelsDir, ModelsDirAbsent(PathBuf), MissingModel(PathBuf), Invalid { key: &'static str, value: String } }`
  - `pub const REQUIRED_MODELS: &[&str]` lists the files the defaults load: `layout_heron_int8.onnx`, `tableformer/encoder_fp16.onnx`, `tableformer/decoder_int8.onnx`, `ocr_det.onnx`, `ocr_rec_en.onnx`, `picture_classifier.onnx`, `code_formula/vision.onnx`, `code_formula/embed.onnx`, `code_formula/decoder_kv_int8.onnx`, `code_formula/tokenizer.json`.

- [ ] **Step 1: Add the crate and dependencies.** Workspace member `crates/hades-extractor`. Root `[workspace.dependencies]`: `docling = { version = "=2.100.1", default-features = false, features = ["preserve-order", "pdf"] }`, `lopdf = "0.45"`, `tar = "0.4"`. The crate depends on `hades-proto`, `docling`, `lopdf`, `tar`, `flate2`, `tempfile`, `tonic`, `prost`, `tokio`, `futures`, `serde_json`, `thiserror`, `anyhow`, `tracing`, `tracing-subscriber`, all `workspace = true`. `[[bin]] name = "hades-extractor"`.
- [ ] **Step 2: Write the failing tests** in `config.rs`:
  - `defaults_with_models_dir_only`: lookup with only `DOCLING_RS_MODELS_DIR` set to a temp dir that contains every `REQUIRED_MODELS` file (empty files). Assert `socket == "/run/hades/extractor.sock"`, `ocr && picture_ocr && formula_enrichment`, `idle_timeout == Some(Duration::from_secs(900))`, `workers == 2`.
  - `idle_timeout_zero_means_never`: `HADES_EXTRACTOR_IDLE_TIMEOUT=0` gives `None`.
  - `device_other_than_cpu_is_refused`: `HADES_EXTRACTOR_DEVICE=cuda` gives `Err(ConfigError::Device(_))`. `cpu` is accepted.
  - `any_fallback_setting_is_refused`: `HADES_EXTRACTOR_FALLBACK=` (empty) gives `Err(ConfigError::Fallback)`.
  - `missing_models_dir_is_refused`: unset gives `MissingModelsDir`, nonexistent gives `ModelsDirAbsent`, a dir lacking `ocr_det.onnx` gives `MissingModel(p)` with `p` ending in `ocr_det.onnx`.
  - `booleans_parse_strictly`: `HADES_EXTRACTOR_OCR=maybe` gives `Invalid { key: "HADES_EXTRACTOR_OCR", .. }`. Accept `true`, `false`, `1`, `0`.
  - `workers_must_be_positive`: `HADES_EXTRACTOR_WORKERS=0` gives `Invalid`.
- [ ] **Step 3: Run** `cargo test -p hades-extractor config` and confirm the tests fail to compile or fail.
- [ ] **Step 4: Implement `Config::from_lookup`** with the variables and defaults in the spec's Configuration table.
- [ ] **Step 5: Run** `cargo test -p hades-extractor config`. All pass. The first build downloads ONNX Runtime (the `ort` build script). That is expected.
- [ ] **Step 6: Verify no network crates:** `cargo tree -p hades-extractor -e normal | grep -E 'ureq|reqwest'` prints nothing.
- [ ] **Step 7: Run** fmt and clippy, then commit: `git commit -m "Add hades-extractor crate and its configuration (s8)"`.

### Task 2: Bounded LaTeX archive path

**Files:**
- Create: `crates/hades-extractor/src/archive.rs`
- Test: `crates/hades-extractor/src/archive.rs` (`mod tests`, archives built in-test with `tar` and `flate2`)

**Interfaces:**
- Produces:
  - `pub struct ArchiveLimits { pub members: usize, pub expanded_bytes: u64, pub stream_bytes: u64, pub header_bytes: u64, pub metadata_bytes: u64, pub source_bytes: u64 }` with `impl Default` set to the Global Constraints values.
  - `pub enum ArchiveKind { Mets, Latex }`
  - `pub fn probe(path: &Path, limits: &ArchiveLimits) -> Result<ArchiveKind, ArchiveError>`. `Mets` when the bounded member listing contains at least one `*.tif` or `*.tiff` and at least one `*.hocr` or `*.html`. Otherwise `Latex`. A plain gzip that is not a tar is `Latex`.
  - `pub struct UnpackedSource { pub dir: tempfile::TempDir, pub main_tex: PathBuf }`
  - `pub fn unpack_latex(path: &Path, limits: &ArchiveLimits) -> Result<UnpackedSource, ArchiveError>`
  - `#[derive(thiserror::Error, Debug)] pub enum ArchiveError`, with Display strings that contain the Python messages: "expanded stream exceeds limit", "expanded size exceeds limit", "member count exceeds limit", "duplicate source paths", "extended header exceeds byte limit", "metadata exceeds byte limit", "Source expanded size exceeds limit", "no main .tex file", "unsafe member path".

Approach: decompress through `flate2::read::MultiGzDecoder` into memory, stopping with "expanded stream exceeds limit" past `stream_bytes`. Then walk the 512-byte ustar headers in that buffer yourself, counting members and checking typeflags `x`, `g`, `X`, `L` and `K` against `header_bytes` and `metadata_bytes`. Only then hand the buffer to `tar::Archive`. The pre-scan is what makes a forged 1 GiB extended header fail before the `tar` crate tries to read it. Members are written with `create_new` under the temp dir after path normalization. `..`, absolute paths, and symlinks or hard links that leave the dir are skipped as unsafe, and still counted. A plain `.gz` that is not a tar decompresses to `main.tex` under `source_bytes`. The main file is the single `.tex` that contains `\documentclass`. If none does and exactly one `.tex` exists, use it. If several contain `\documentclass`, choose the shortest relative path, then the lexicographically first, and say so in a comment. If none qualifies, return "no main .tex file".

- [ ] **Step 1: Write the failing tests**, ported from `services/tests/test_latex_limits.py`:
  - `source_byte_limit_is_checked_before_decode` for both a plain `.gz` and a `.tar.gz`, with `source_bytes = 10` and an 11-byte source. The error contains "Source expanded size exceeds limit".
  - `member_limit_counts_rejected_paths`: `members = 2`, with three members of which one is `../x.tex`. Contains "member count exceeds limit".
  - `expanded_stream_limit_precedes_tar_parsing`: `stream_bytes = 1024` and a 4 KiB tar. Contains "expanded stream exceeds limit".
  - `payload_budget_and_safe_extraction`: members `nested/main.tex` ("hello world") and `../outside.tex`. `main_tex` ends with `nested/main.tex`. Nothing is written outside `dir`. With `expanded_bytes = 10`, contains "expanded size exceeds limit".
  - `concatenated_gzip_members_share_source_budget`: two gzip members whose sum exceeds `source_bytes` fail.
  - `duplicate_normalized_paths_fail_closed`: `main.tex` and `./main.tex`. Contains "duplicate source paths".
  - `forged_extended_header_rejected_before_payload_read`, for each typeflag `x`, `g`, `X`, `L` and `K`, with a header claiming 1 GiB. Contains "extended header exceeds byte limit".
  - `pax_metadata_has_aggregate_budget`: five 1 MiB PAX headers. Contains "metadata exceeds byte limit".
  - `main_tex_prefers_documentclass`: `a.tex` (no documentclass) and `paper.tex` (with one). Gives `paper.tex`.
  - `probe_detects_mets`: tar with `p1.tif` and `p1.hocr` gives `Mets`. A tar with only `.tex` gives `Latex`.
- [ ] **Step 2: Run** `cargo test -p hades-extractor archive` and confirm they fail.
- [ ] **Step 3: Implement** `probe` and `unpack_latex`.
- [ ] **Step 4: Run** `cargo test -p hades-extractor archive`. All pass.
- [ ] **Step 5: Run** fmt and clippy, then commit: `git commit -m "Port the bounded LaTeX archive path to Rust (s8)"`.

### Task 3: Scanned-PDF detection

**Files:**
- Create: `crates/hades-extractor/src/scanned.rs`
- Test: `crates/hades-extractor/src/scanned.rs` (`mod tests`, PDFs built in-test with `lopdf`)

**Interfaces:**
- Produces:
  - `pub struct ScanVerdict { pub pages: usize, pub scanned_pages: usize }` with `impl ScanVerdict { pub fn scanned(&self) -> bool { self.scanned_pages * 2 > self.pages } }`
  - `pub fn detect(path: &Path) -> Result<ScanVerdict, ScanError>`
  - `#[derive(thiserror::Error, Debug)] pub enum ScanError { Parse(String), Encrypted }`

Rule, from the spec: a page is scanned when one image XObject drawn on it covers at least 90% of the page's MediaBox area, and every text-showing operator (`Tj`, `TJ`, `'`, `"`) runs under text render mode 3 (`3 Tr`), or the page shows no text. Track the CTM through `q`, `Q` and `cm`. An image's area is the unit square transformed by the CTM at its `Do`, intersected with the MediaBox. Follow Form XObjects one level deep, applying their `/Matrix`. Read structure only, never render.

- [ ] **Step 1: Write the failing tests**:
  - `full_page_image_with_invisible_text_is_scanned`: one page, image drawn `612 0 0 792 0 0 cm /Im0 Do`, text `3 Tr (hello) Tj`. `pages == 1`, `scanned_pages == 1`, `scanned()`.
  - `full_page_image_without_text_is_scanned`
  - `visible_text_page_is_not_scanned`: `0 Tr (hello) Tj`, no image.
  - `half_page_image_is_not_scanned`: image `612 0 0 396 0 0 cm` with invisible text.
  - `image_with_visible_text_is_not_scanned`
  - `majority_rule`: three pages with two scanned gives `scanned()`. Two pages with one scanned does not.
  - `image_inside_form_xobject_counts`: a form with `/Matrix [612 0 0 792 0 0]` drawing the image in the unit square.
  - `garbage_bytes_are_a_parse_error`: `detect` on `b"not a pdf"` gives `Err(ScanError::Parse(_))`.
- [ ] **Step 2: Run** `cargo test -p hades-extractor scanned` and confirm they fail.
- [ ] **Step 3: Implement `detect`** with `lopdf::Document::load` and `lopdf::content::Content::decode`.
- [ ] **Step 4: Run** `cargo test -p hades-extractor scanned`. All pass.
- [ ] **Step 5: Run** fmt and clippy, then commit: `git commit -m "Detect scanned PDFs from page structure (s8)"`.

### Task 4: Document mapping and the reading view

**Files:**
- Create: `crates/hades-extractor/src/mapping.rs`
- Create: `crates/hades-extractor/src/reading.rs`
- Create: `crates/hades-extractor/tests/fixtures/doc-small.json`
- Test: `crates/hades-extractor/src/mapping.rs` and `crates/hades-extractor/src/reading.rs` (`mod tests`)

**Interfaces:**
- Consumes: `hades_proto::extraction::{Table, Equation, ImageRef}`.
- Produces:
  - `pub struct MapOptions { pub extract_tables: bool, pub extract_equations: bool, pub extract_images: bool, pub include_reading_document: bool, pub formula_enrichment: bool }`
  - `pub struct Mapped { pub tables: Vec<Table>, pub equations: Vec<Equation>, pub images: Vec<ImageRef>, pub num_pages: usize, pub reading_document_json: String }`
  - `pub fn map_document(doc: &serde_json::Value, opts: &MapOptions) -> Result<Mapped, MapError>` (in `mapping.rs`)
  - `pub fn table_markdown(table: &serde_json::Value) -> String` (in `mapping.rs`, used by the reading view)
  - `pub const MAX_READING_BYTES: usize = 4 * 1024 * 1024;`
  - `pub fn reading_document(doc: &serde_json::Value) -> Result<String, MapError>` (in `reading.rs`)
  - `#[derive(thiserror::Error, Debug)] pub enum MapError { Schema(String), ReadingTooLarge(usize) }`

`full_text` is not produced here. The converter produces it with `export_to_markdown_with_options` and `traverse_pictures = true` (Task 6).

`doc-small.json` is a hand-written DoclingDocument JSON with:
- a `title` and a `section_header` (level 1)
- a `text` paragraph
- a `list` group holding two `list_item` texts
- a 2x2 `table` with a `caption` and one cell spanning both columns of row 0
- a `picture` with a caption and one child `text` ("Memory Agent")
- a `formula` with text `E = mc^2`
- a second `formula` with empty text
- `prov` entries with `page_no` and `bbox` on each item
- two `pages`

Copy the shape from a docling.rs JSON export, such as `docling-rs --to json` on any PDF.

Table grid: build `num_rows x num_cols` from `data.table_cells` by `start_row_offset_idx`, `end_row_offset_idx`, `start_col_offset_idx` and `end_col_offset_idx`. A spanning cell's text fills every position it covers, as Python's `data.grid` does. `table_markdown` renders a GitHub table with row 0 as the header. A caption is the `text` of each ref in `captions`, joined by a single space.

- [ ] **Step 1: Write the failing tests:**
  - `tables_map_markdown_and_caption`: one `Table` with `index == 0`, the fixture caption, and `content` starting with `| ` whose header row repeats the spanning cell's text twice.
  - `equations_carry_latex_only_with_enrichment`: with `formula_enrichment: true`, `equations[0].latex == "E = mc^2"` and `text == "E = mc^2"`. With `false`, `latex == ""`. `is_inline` is `false` throughout. Indexes are 0 and 1.
  - `images_map_uri_and_caption`: one `ImageRef` with the caption and `path == ""`, because the fixture has no uri.
  - `flags_off_give_empty_lists`
  - `num_pages_counts_pages`, which gives 2.
  - `reading_view_shape`: parse the output and check:
    - `format == "docling-blocks-v1"` and `page_count == 2`.
    - The blocks run in reading order: title, section_header, text, list_item, list_item, table, picture, the picture's child text, formula, formula.
    - Group items are absent, but the list items sit one level deeper than the paragraph.
    - The table block has `rows` (2x2) and `caption`, and its `text` equals `table_markdown`.
    - The picture block has `image_available == false` and `text == caption`.
    - `locations[0]` has `page` and `box`.
    - `warnings` contains, in order and without duplicates: "This is a derived reading view. Compare tables, equations, and images with the unchanged original.", "Some figures may be represented by their caption only. Open the original to inspect them." and "At least one equation has no extracted text. Inspect the original."
  - `reading_view_over_4_mib_is_an_error`: a fixture with one 5 MiB text gives `Err(MapError::ReadingTooLarge(_))`.
- [ ] **Step 2: Run** `cargo test -p hades-extractor mapping reading` and confirm they fail.
- [ ] **Step 3: Implement** `map_document`, `table_markdown` and `reading_document`. Walk `body.children` refs (`#/texts/N`, `#/tables/N`, `#/pictures/N`, `#/groups/N`) depth first. A child of `body` has level 1. Groups add one level and emit no block. A picture's children are walked, as `traverse_pictures` does.
- [ ] **Step 4: Run** the tests. All pass.
- [ ] **Step 5: Run** fmt and clippy, then commit: `git commit -m "Map DoclingDocument JSON to the extraction response and reading view (s8)"`.

### Task 5: Routing, the service and its lifecycle

**Files:**
- Create: `crates/hades-extractor/src/converter.rs` (trait and fake)
- Create: `crates/hades-extractor/src/route.rs`
- Create: `crates/hades-extractor/src/service.rs`
- Test: `crates/hades-extractor/tests/contract.rs`
- Modify: `crates/hades-extractor/Cargo.toml` (dev-dependency `hades-core`, for its `ExtractionClient`)

**Interfaces:**
- Consumes: `Config` (Task 1), `archive::{probe, unpack_latex, ArchiveKind, ArchiveLimits}` (Task 2), `scanned::detect` (Task 3), `mapping::{map_document, MapOptions}` (Task 4).
- Produces:
  - `pub struct ConvertRequest { pub path: PathBuf, pub full_page_ocr: bool }`
  - `pub struct Converted { pub markdown: String, pub document: serde_json::Value, pub num_pages: usize }`
  - `pub trait Converter: Send + Sync + 'static { fn convert(&self, req: &ConvertRequest) -> Result<Converted, ConvertError>; fn unload(&self); fn version(&self) -> &'static str; }`
  - `#[derive(thiserror::Error, Debug)] #[error("{0}")] pub struct ConvertError(pub String);`
  - `pub enum Route { Docling, DoclingPdf, Passthrough, LatexArchive, MetsArchive }`
  - `pub fn route(path: &Path) -> Route`, by lowercase extension:
    - `pdf` gives `DoclingPdf`.
    - `rst` and the code extensions in today's `supported_extensions` (`py`, `rs`, `cu`, `cpp`, `c`, `js`, `ts`, `go`, `java`) give `Passthrough`.
    - `gz`, `tgz` and `.tar.gz` give `LatexArchive`, which `probe` may turn into `MetsArchive`.
    - Everything else gives `Docling`.
  - `pub struct ExtractorService<C: Converter> { .. }` with `pub fn new(config: Config, workers: Vec<C>) -> Self`, `pub fn stop_admission(&self)`, `pub async fn drain_and_unload(&self)`, and `pub async fn idle_monitor(self: Arc<Self>)`. It implements `hades_proto::extraction::extraction_service_server::ExtractionService`.
  - `pub const READING_EXTENSIONS: &[&str]`: Docling 2.126.0's registry plus `.markdown`, exactly these 75, generated from the pinned Python environment on 2026-12-14: `.aac .adoc .asc .asciidoc .avi .bmp .boxnote .csv .dclg .dclg.xml .dclx .doc .docm .docx .dot .dotm .dotx .ebc .ebcdic .eml .epub .flac .htm .html .jpeg .jpg .json .latex .m4a .markdown .md .mkv .mov .mp3 .mp4 .msg .nxml .odp .ods .odt .ogg .otp .ots .ott .pages .pdf .png .pot .potm .potx .pps .ppsm .ppsx .ppt .pptm .pptx .qmd .rmd .tar.gz .tex .text .tif .tiff .txt .vtt .wav .webm .webp .xbrl .xhtml .xls .xlsm .xlsx .xlt .xml`.
  - `pub fn capabilities(config: &Config) -> ExtractorInfo`:
    - `reading_extensions` is `READING_EXTENSIONS`.
    - `supported_extensions` is `READING_EXTENSIONS` plus `.pdf .tex .gz .tar.gz .tgz .md .markdown .txt .text .rst .py .rs .cu .cpp .c .js .ts .go .java`, sorted and deduplicated.
    - `supported_types` is PDF, LATEX, CODE, MARKDOWN and TEXT.
    - `features` is `["tables", "equations", "images", "ocr", "latex", "docling-fail-closed", "formula-enrichment:<bool>", "picture-ocr:<bool>", "extractor:docling-rs"]`.
    - `gpu_available` is `false`.

Each request runs `spawn_blocking` on a worker taken from a pool of `Config::workers` converters (a `tokio::sync::Mutex<Vec<C>>` plus a `Semaphore`). The request future awaits a detached `tokio::spawn`ed task. Client cancellation therefore cannot stop admitted work, and accounting runs when the task ends. Bytes are written to a `tempfile::Builder::new().suffix(<final extension>)` file inside a service-private `TempDir`. The name in `file_path` is never used as a path. A request whose `use_ocr` is `true` while `Config::ocr` is `false` is refused with `INVALID_ARGUMENT` "per-request OCR differs from the service policy", as Python's check at `services/extraction/docling_backend.py:125` does. Read that check and copy its exact condition.

Metadata keys, from the spec's table: `source`, `format`, `extractor`, `docling_rs_version`, `ocr`, `ocr_mode`, `scanned`, `picture_ocr`, `formula_enrichment`, `conversion_status` and `num_pages`. `scanned` is `"unknown"` when detection errs (Review Focus 5). Passthrough responses carry `source`, `format`, `extractor` and `conversion_status`.

- [ ] **Step 1: Write the failing tests** in `tests/contract.rs`. A `FakeConverter` returns fixed markdown and the `doc-small.json` value, records each `ConvertRequest`, and can fail or block on a `Barrier`. The server runs on a temp UDS, as in `crates/hades-core/tests/extraction_client.rs:103`.
  - `extract_maps_every_field_the_client_reads`. Through `hades_core::persephone::extraction::ExtractionClient`, `extract_file` on a `.md` path returns `full_text` from the fake, tables, equations and images from the fixture, `metadata["extractor"] == "docling-rs"`, and `source_type == MARKDOWN`. With `include_reading_document`, the reading view parses with `format == "docling-blocks-v1"`.
  - `pdf_route_passes_scanned_verdict`. A generated scanned PDF (reuse Task 3's builder, exposed as `#[cfg(test)] pub fn` or duplicated in the test) reaches the fake with `full_page_ocr == true`, and metadata says `scanned == "true"` and `ocr_mode == "full_page"`. A visible-text PDF gives `false` and `auto`.
  - `undetectable_pdf_converts_with_auto_ocr`: a `.pdf` of garbage bytes reaches the fake with `full_page_ocr == false`, and `scanned == "unknown"`. (Review Focus 5.)
  - `rst_and_code_pass_through_without_converter`: a non-UTF-8 `.rst` returns text with U+FFFD, and the fake records no call.
  - `latex_archive_converts_main_tex`: a `.tar.gz` holding `paper.tex` reaches the fake with a path ending `paper.tex`, and the unpacked dir is gone afterwards.
  - `hostile_upload_name_stays_in_private_dir`: `content` with `file_path = "../../etc/evil.pdf"` reaches the fake with a path inside the service temp dir and a `.pdf` suffix. (Review Focus 1.)
  - `missing_directory_and_unreadable_paths_fail`: each gives `Status::internal`, with a message containing "File not found", "not a regular file" or "Permission denied". (Review Focus 2.)
  - `converter_error_is_internal_not_success`: the fake errs, so the client gets an error and no `full_text`. (Review Focus 3.)
  - `client_disconnect_does_not_cancel_work`: the fake blocks, the client future is dropped, then the barrier is released. The fake records completion, the temp upload is gone, and the in-flight count is 0. (Review Focus 4.)
  - `admission_closes_and_drain_waits`: after `stop_admission`, a new request gets `UNAVAILABLE`, and `drain_and_unload` returns only after the blocked request ends, then calls `unload` once per worker.
  - `idle_monitor_unloads_only_when_idle`: with `idle_timeout = 1s`, a running request prevents unload. After it ends, `unload` is called.
  - `ocr_policy_mismatch_is_refused`
  - `full_8_mib_upload_and_12_mib_response_succeed`
  - `capabilities_report_the_pinned_lists`: `features` contains `"extractor:docling-rs"`, `gpu_available == false`, and `reading_extensions` equals `READING_EXTENSIONS`.
  - `document_extensions_are_all_supported`, ported from `test_pinned_registry_and_rust_routing_agree`: every `hades_core::ingest_routing` document extension appears in `supported_extensions`. Expose a `pub fn document_extensions() -> &'static [&'static str]` from `hades-core` if none exists. That is a one-line public accessor over `DOCUMENT_EXTENSIONS`.
- [ ] **Step 2: Run** `cargo test -p hades-extractor --test contract` and confirm they fail.
- [ ] **Step 3: Implement** `converter.rs` (trait and `ConvertError` only), `route.rs` and `service.rs`.
- [ ] **Step 4: Run** `cargo test -p hades-extractor`. All pass.
- [ ] **Step 5: Run** fmt and clippy, then commit: `git commit -m "Serve the extraction contract with routing, drain and idle unload (s8)"`.

### Task 6: The docling.rs converter and the binary

**Files:**
- Create: `crates/hades-extractor/src/docling_converter.rs`
- Create: `crates/hades-extractor/src/main.rs`
- Test: `crates/hades-extractor/tests/socket.rs`, and `crates/hades-extractor/tests/formats.rs` (opt-in)

**Interfaces:**
- Consumes: `Converter`, `ConvertRequest` and `Converted` (Task 5), and `Config` (Task 1).
- Produces:
  - `pub struct DoclingConverter { .. }` with `pub fn new(config: &Config) -> Self`, implementing `Converter`.
  - `pub fn bind_socket(path: &Path) -> Result<tokio::net::UnixListener, SocketError>` (in `lib.rs` or `socket.rs`).

`DoclingConverter` holds its own `docling::WarmPipeline`. It builds two `DocumentConverter`s from that one pipeline: `full_page = false` and `full_page = true`. Force-full-page OCR is a per-conversion setting, not a pipeline switch, so both share the loaded models. The builder chain:

```
DocumentConverter::new().warm_pipeline(&warm).ocr_engine("ppocr").ocr_lang("en")
  .no_ocr(!config.ocr).do_picture_ocr(config.picture_ocr)
  .do_formula_enrichment(config.formula_enrichment).do_picture_classification(true)
  .force_full_page_ocr(full_page).fetch_images(false)
```

Set `DOCLING_RS_MODELS_DIR` from `Config::models_dir` before the first conversion. `convert` uses `SourceDocument::from_file`, rejects any `ConversionStatus` other than success (naming `errors`), and fills `Converted` from:
- `export_to_markdown_with_options` with `traverse_pictures: true` and the other fields at default
- `export_to_json_value()`
- the page count

`unload` drops the pipeline by replacing the `WarmPipeline`. `version()` returns `"2.100.1"`.

`main.rs`:
1. Initialize tracing.
2. Run `Config::from_lookup`. On error, exit with status 2 and the error on stderr.
3. Build `workers` × `DoclingConverter`.
4. Bind the socket:
   - Create its parent directory.
   - Remove an existing path only if it is a socket. Any other file is an error, "exists but is not a socket; refusing to remove".
   - `chmod 0770`, aborting on failure.
5. Serve with `max_decoding_message_size` and `max_encoding_message_size` of 16 MiB.
6. On SIGTERM or SIGINT, call `stop_admission`, then `drain_and_unload`, then remove the socket file.

- [ ] **Step 1: Write the failing tests:**
  - `tests/socket.rs`:
    - `stale_socket_is_replaced`
    - `regular_file_at_socket_path_is_refused`, whose message contains "not a socket"
    - `socket_mode_is_0770`
  - `tests/formats.rs`, each test returning early with a skip note unless `HADES_TEST_DOCLING_MODELS` names a models dir:
    - `office_and_text_formats_convert`, ported from `test_docling_formats.py`. Generate docx, pptx, xlsx, json, html, md, txt, csv, adoc and vtt fixtures containing the sentence `HADES format parity sentence`. Docx, pptx and xlsx are built in-test as minimal zip packages, or are small committed fixtures under `tests/fixtures/formats/` if building them is unreasonable. Each converts with non-empty `markdown` containing the sentence.
    - `audio_fails_closed`: a `.wav` returns `Err`.
    - `truncated_pdf_fails_closed`: the first 2 KiB of a real PDF returns `Err`. (Review Focus 3.)
- [ ] **Step 2: Run** `cargo test -p hades-extractor --test socket` and confirm they fail.
- [ ] **Step 3: Implement** `DoclingConverter`, `bind_socket` and `main.rs`.
- [ ] **Step 4: Run** `cargo test -p hades-extractor`. The socket tests pass and the format tests skip.
- [ ] **Step 5: Run** fmt and clippy, then commit: `git commit -m "Link docling.rs and add the hades-extractor binary (s8)"`.

### Task 7: Models, unit, configuration and docs

**Files:**
- Create: `scripts/install/fetch_docling_models.sh`
- Test: `scripts/tests/test_fetch_docling_models.py`
- Modify: `services/systemd/hades-extractor.service`, `services/systemd/extractor.conf`, `CLAUDE.md` (the "Ingest paths" extension sentence, the External services table row for the extractor), `CHANGELOG.md`

**Interfaces:**
- Consumes: `scripts/install/docling-models.sha256` (committed), and `REQUIRED_MODELS` (Task 1).
- Produces: `fetch_docling_models.sh <target-dir>`. It fetches each file listed in `docling-models.sha256` that `REQUIRED_MODELS` names, plus their `.data` sidecars, from `https://github.com/docling-project/docling.rs/releases/download/models-v1/`. Map release asset names the way upstream's `download_dependencies.sh` does: `cf_vision.onnx` becomes `code_formula/vision.onnx`, and so on. Read that mapping from upstream's script at tag `v2.100.1`. The script verifies each file's sha256 against the pinned file, refuses and deletes the file on mismatch, and skips a file already present with the right hash. The base URL is overridable by `DOCLING_RS_MODELS_URL` for tests.

- [ ] **Step 1: Write the failing tests** in `test_fetch_docling_models.py`. Put a stub `curl` first on `PATH` that copies from a local fixture dir, and also put a failing `systemctl` stub first on `PATH`.
  - `fetches_and_verifies_pinned_files`: a correct fixture gives exit 0, with files in place.
  - `refuses_hash_mismatch`: one corrupted file gives a non-zero exit, the file is removed, and stderr names it.
  - `is_idempotent`: a second run does not call `curl`, because the stub records its calls.
- [ ] **Step 2: Run** `services/.venv/bin/python -m pytest -q scripts/tests/test_fetch_docling_models.py` and confirm they fail.
- [ ] **Step 3: Implement** the script.
- [ ] **Step 4: Run** the tests. All pass.
- [ ] **Step 5: Update the unit.**
  - `ExecStart=@BIN_DIR@/hades-extractor`.
  - Remove `HF_HOME` and the `/var/cache/hades` write path.
  - Add `ReadOnlyPaths=/var/lib/hades/docling-models`, `MemoryMax=16G`, `RestrictAddressFamilies=AF_UNIX` and `IPAddressDeny=any`.
  - Keep `User=hades`, `UMask=0007`, `PrivateTmp`, `ProtectSystem=strict` and `ProtectHome=read-only`.
- [ ] **Step 6: Update `extractor.conf`** with the spec's variables and `DOCLING_RS_MODELS_DIR=/var/lib/hades/docling-models`.
- [ ] **Step 7: Update `CLAUDE.md`'s "Ingest paths" sentence.** It should say that `DOCUMENT_EXTENSIONS` is the list, and that `hades-extractor` converts what docling.rs reads except audio and video. Update the extractor row to "Extractor (docling.rs, `hades-extractor`)".
- [ ] **Step 8: Add the `CHANGELOG.md` entries.** **Added:** `hades-extractor`. **Changed:** the extractor unit runs the Rust binary. OCR, picture OCR and formula enrichment are on by default.
- [ ] **Step 9: Run** fmt and clippy, then commit: `git commit -m "Provision pinned docling.rs models and run hades-extractor under systemd (s8)"`.

### Task 8: Acceptance on VM 180 and the worker count

**Files:**
- Create: `scripts/tests/extractor_acceptance.py`
- Create: `docs/evidence/rust-extractor-acceptance-<date>.json`
- Modify: `crates/hades-extractor/src/config.rs` (the measured default `workers`, with a comment citing the evidence file), and its test from Task 1

**Interfaces:**
- Consumes: the `hades-extractor` binary, a running instance on a socket, `pdftotext` on `PATH`, and the corpus dir named in the spec.
- Produces: `extractor_acceptance.py --socket <path> --corpus <dir> --out <json>`. It calls `Extract` through gRPC, using the Python stubs `services/` already generates, and applies every gate in the spec's "Acceptance gates" section, using the exact tokenizer, recall and glued-word definitions written there. For the glued-word baseline it runs `docling-rs --no-ocr` on Latour in the same run. It exits non-zero on any failed gate and writes a JSON record with per-file recall, glued counts, `scanned`, the image strings found, the archive result, elapsed seconds and peak RSS (from `/proc/<pid>/status` `VmHWM` of the service).

- [ ] **Step 1: Write** `extractor_acceptance.py`, with gate thresholds copied from the spec's tables.
- [ ] **Step 2: Build release on VM 180.** Fetch the models with Task 7's script, and start the service with `workers=1`. Run the acceptance script. All gates pass. If one fails, stop and report the gate and values. Do not loosen a gate.
- [ ] **Step 3: Measure workers.** Restart with `workers=2`, then `3`, running the corpus with two concurrent clients each time. Record peak `VmHWM` per setting. The default is the largest setting whose peak stays under 12 GiB.
- [ ] **Step 4: Run the opt-in format tests on VM 180:** `HADES_TEST_DOCLING_MODELS=<dir> cargo test -p hades-extractor --test formats`. All pass.
- [ ] **Step 5: Run the existing client tests against the binary:** `cargo test -p hades-core --test extraction_client`.
- [ ] **Step 6: Set the default `workers`,** update Task 1's `defaults_with_models_dir_only` assertion, and write the evidence file. Commit: `git commit -m "Accept hades-extractor on VM 180 and set the measured worker default (s8)"`.

# s16: Figures inside PDFs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each picture inside a PDF becomes a figure of kind `figure`, with its own image vector, linked to its document and to the passage it sits in. `db_figure` renders it from the PDF on request.

**Architecture:**
- **Extractor (ingest).** The extractor reports each picture's crop, scaled and JPEG-encoded, and the byte offset of its placeholder in `full_text`.
- **Ingest.** It stores one figure per kept picture in the same transaction as the passages.
- **Extractor (fetch).** `db_figure` asks the extractor for a fresh render of the picture's page region (new RPC `RenderRegion`).
- **Hashing.** Every file gets a byte hash, so unchanged PDFs and images are skipped on resync and a changed PDF is refused.

**Tech Stack:**
- Rust: hades-extractor (docling.rs =2.100.1, `docling::render_pdf_pages`), tonic and prost, the `image` 0.25 crate, hades-core, hades-cli.
- ArangoDB 3.12 contracts on a private arangod.

**Spec:** `docs/superpowers/specs/2026-12-18-g6-figures-design.md`, sections 3, 4, 6 and 8 (approved q-mxt4adpe). s15 (PR 276, merged d75473f) built whole image files. This plan builds on it.

## Global Constraints

- **The extractor stays CPU only.** ArangoDB is reached only through the proxies. There is no domain schema in Rust.
- **Pointer, not pixels.** No image bytes are stored in ArangoDB.
- **Proto numbering.** Existing proto field numbers are unchanged. New `ImageRef` fields: `int64 text_offset = 9` (-1 when unknown), `bytes image = 10`, `string mime_type = 11`. New `ExtractRequest` field: `bool include_image_bytes = 9`.
- **Crop size and format.** Crops are scaled so the long side is at most 1,024 px, and JPEG-encoded at quality 85 (`mime_type` `image/jpeg`).
- **Crop budget.** One extraction carries at most 8 MiB of crop bytes (`IMAGE_BYTES_BUDGET`). A picture past the budget is reported with empty `image`. Responses stay under `MAX_MESSAGE_BYTES` (16 MiB).
- **Skipped pictures.** Picture classes skipped at ingest: `logo` and `signature`. At most 100 figures are stored per document (`MAX_DOCUMENT_FIGURES`). Pictures past the cap are skipped and counted, never failed.
- **Figure keys.** A figure's `_key` is `{doc_key}_fig_{index}`, where `index` counts stored figures in picture order. Its `kind` is `"figure"`.
- **`image_sha256`.** For a PDF figure, this is the SHA-256 of the crop bytes the extractor sent. `width`, `height` and `mime_type` describe the image as embedded (after `prepare_image`).
- **Embedding task.** Figures are embedded with `profile.passage_task` (`retrieval.passage`) through `EmbeddingClient::embed_images`.
- **`content_hash`.** This is the lowercase hex SHA-256 of the file's raw bytes. For a UTF-8 file it equals the value `compute_content_hash(text)` gave before, so no existing text document re-ingests.
- **`db_figure` for a `figure`.** Check order:
  1. attach scope (as for `file`)
  2. a `content_hash` is present (else `unavailable`, naming a re-ingest)
  3. `page_no` > 0 and `bbox` present (else `unavailable`)
  4. `RenderRegion` with `expected_sha256 = content_hash` and `max_side = 1024`
  5. JPEG at most 1,024 px, then the `FIGURE_BASE64_BUDGET` check.
- **`RenderRegion` errors and the `db_figure` reasons they map to:**
  - `NOT_FOUND` (missing file): `missing`
  - `FAILED_PRECONDITION` (the bytes read do not hash to `expected_sha256`): `changed`
  - `INVALID_ARGUMENT` (not a PDF, page out of range, empty or off-page bbox): `unavailable`
  - extractor unreachable or busy: `unavailable`
- **Docs.** Doc lines added are ASCII only, with no em-dashes and no semicolons. Each task adds its CHANGELOG lines under `[Unreleased]`, inside one s16 entry.
- **Laptop build env.** Use `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`.
- **DB contracts.** These run on VM 180 against a private throwaway arangod: `SRC=<worktree> NAME=s16 /tmp/claude-1000/s/660516759558/scratchpad/vm-dbtest.sh <contract>`. Nothing touches the live server.

## Review Focus

1. **A PDF whose `<!-- image -->` placeholders do not pair one-to-one with its body pictures.** Every picture gets `text_offset` -1 and is stored without a `chunk_key`. It is never linked to the wrong passage. (Task 2, `offsets_are_all_unknown_when_placeholders_and_pictures_disagree`)
2. **A figure-heavy PDF over the 8 MiB crop budget.** Later pictures arrive without bytes and are skipped and counted. Ingest succeeds, and the response stays under 16 MiB. (Task 2, `crops_past_the_budget_are_sent_empty`, and Task 5, `pictures_without_bytes_are_skipped_and_counted`)
3. **A PDF re-saved after ingest, or swapped between the daemon's check and the extractor's read.** `db_figure` answers `changed` and never renders the new file. (Task 3, `render_refuses_bytes_that_do_not_match_the_expected_hash`, and Task 6, `a_changed_pdf_figure_is_refused_as_changed`)
4. **A PDF ingested before s16, so its `content_hash` is null.** `db_figure` answers `unavailable` and says to re-ingest. A resync re-ingests it once, then skips it. (Task 1, `binary_files_get_a_content_hash`, Task 6, `a_pdf_figure_without_a_content_hash_is_unavailable`, and Task 7 step 4)
5. **A bbox partly off the page, of zero area, or a `page_no` past the last page.** The result is `INVALID_ARGUMENT`, mapped to `unavailable`. There is no panic and no blank image. (Task 3, `crop_rect_rejects_empty_and_clamps_partial_boxes`)

---

### Task 1: Hash every file over its bytes

**Files:**
- Modify: `crates/hades-cli/src/commands/ingest.rs:799-806` (the `content_hash` computation)
- Test: the unit tests in `ingest.rs`. The skip decision at `ingest.rs:840` already compares hashes and needs no change. Task 7 step 4 checks the resync skip end to end.

**Interfaces:**
- Produces: `fn file_content_hash(path: &Path) -> Option<String>` in `ingest.rs`. It returns the hex SHA-256 of the raw bytes, and `None` only when the file cannot be read. The `documents.content_hash` that Task 6 reads is set from it.

- [ ] **Step 1: Write the failing tests**
  - `binary_files_get_a_content_hash`: a file holding the bytes `[0x25,0x50,0x44,0x46,0xff,0xfe]` gets `Some(hex)`, where `hex` equals the SHA-256 of those 6 bytes.
  - `a_utf8_file_keeps_its_old_hash`: for a file with text `"héllo\n"`, `file_content_hash` equals `hades_core::code::compute_content_hash("héllo\n")`.
  - `a_changed_binary_file_gets_a_different_hash`: changing one byte of the PDF-like file changes the hash.
- [ ] **Step 2: Run them and see them fail**
  - Run: `cargo test -p hades-cli --bin hades binary_files_get_a_content_hash`
  - Expected: FAIL (the function is not defined).
- [ ] **Step 3: Implement `file_content_hash`.** Use `std::fs::read` plus `sha2::Sha256`, and use it at the call site. Rewrite the comment above it to say why binary files now hash: a PDF and an image are skipped on resync, and `db_figure` checks a PDF figure against this value.
- [ ] **Step 4: Run them and see them pass.**
  - `cargo test -p hades-cli --bin hades content_hash`
  - Expected: PASS.
- [ ] **Step 5: Commit.** Add a CHANGELOG line: binary files now carry `content_hash`, so unchanged PDFs and images are skipped on resync, and a document ingested before this re-ingests once.

### Task 2: The extractor reports crops and placeholder offsets

**Files:**
- Modify: `proto/persephone/extraction/extraction.proto` (the `ImageRef` fields 9 to 11, and `ExtractRequest.include_image_bytes = 9`)
- Modify: `crates/hades-extractor/src/mapping.rs` (`MapOptions.include_image_bytes`, crop decoding and scaling, `picture_offsets`)
- Modify: `crates/hades-extractor/src/service.rs` (pass `include_image_bytes` through to `MapOptions`, and hand the markdown to the offset mapping)
- Modify: `crates/hades-core/src/persephone/extraction.rs` (`ExtractOptions.include_image_bytes`, sent in both `extract_file` and `extract_bytes`. `ExtractOptions::all()` leaves it `false`.)
- Test: `mapping.rs` unit tests, `crates/hades-extractor/tests/contract.rs`

**Interfaces:**
- Consumes: docling JSON `pictures[i].image.uri`, a `data:<mime>;base64,<...>` URI that is kept by default (`keep_picture_images` is true in 2.100.1). `pictures[i].self_ref` is `"#/pictures/i"`. The body tree lists `{"$ref": "#/pictures/i"}` in reading order.
- Produces:
  - `pub fn picture_offsets(markdown: &str, document: &Value) -> Vec<i64>`. It returns one entry per `pictures[i]`.
  - `pub const IMAGE_BYTES_BUDGET: usize = 8 * 1024 * 1024`.
  - `ImageRef.image` and `ImageRef.mime_type` are filled only when the request sets `include_image_bytes`.

- [ ] **Step 1: Write the failing tests** (mapping unit tests, on fixture JSON)
  - `offsets_point_at_each_pictures_placeholder`:
    - markdown `"intro\n\n<!-- image -->\n\nmiddle\n\n<!-- image -->\n"`
    - the body references `#/pictures/1` before `#/pictures/0`.
    - Expect `picture_offsets` to be `[31, 7]`: picture 1 comes first in reading order and pairs with the placeholder at byte 7, picture 0 with the one at byte 31.
  - `offsets_are_all_unknown_when_placeholders_and_pictures_disagree`: 2 pictures and 1 placeholder give `[-1, -1]`.
  - `crops_are_scaled_to_1024_and_sent_as_jpeg`: a picture whose data URI is a 2048x512 PNG maps to `mime_type == "image/jpeg"`, and its decoded size is 1024x256.
  - `crops_past_the_budget_are_sent_empty`: with three 3 MiB-equivalent crops (use a noise image large enough to exceed the budget after JPEG), the third has empty `image`.
  - `no_bytes_without_include_image_bytes`: with `include_image_bytes: false`, `image` is empty and `text_offset` is still set.
  - Add a contract test in `tests/contract.rs`: an `Extract` with `include_image_bytes` set, through the fake converter, returns `text_offset` and a non-empty `image` for its one picture.
- [ ] **Step 2: Run them and see them fail**
  - Run: `cargo test -p hades-extractor --lib mapping`
  - Expected: FAIL (`picture_offsets` and the fields are not defined).
- [ ] **Step 3: Implement the mapping.**
  - Walk `body` depth-first collecting `#/pictures/N` refs, and find `<!-- image -->` byte offsets in the markdown. Pair them in order only when both counts match, otherwise all -1.
  - Decode the data URI with `base64`, scale it with the same filter s15's `prepare_image` uses, and encode JPEG quality 85.
  - Stop filling `image` once the running total would pass `IMAGE_BYTES_BUDGET`.
- [ ] **Step 4: Run them and see them pass.**
  - Run: `cargo test -p hades-extractor` and `cargo test -p hades-core --test extraction_client`
  - Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 3: `RenderRegion` in the extractor

**Files:**
- Modify: `proto/persephone/extraction/extraction.proto`
  - `rpc RenderRegion(RenderRegionRequest) returns (RenderRegionResponse)`
  - `RenderRegionRequest { string file_path = 1; uint32 page_no = 2; BoundingBox bbox = 3; uint32 max_side = 4; string expected_sha256 = 5; }`
  - `RenderRegionResponse { bytes png = 1; uint32 width = 2; uint32 height = 3; }`
- Modify: `crates/hades-extractor/src/converter.rs`. Add `fn render_page(&self, pdf: &[u8], page_no: usize, scale: f32) -> Result<PageImage, ConvertError>` to `Converter`, where `PageImage { png: Vec<u8>, width: u32, height: u32 }` is a struct of our own (not docling's `RenderedPage`, so the fake converter needs no docling type).
- Modify: `crates/hades-extractor/src/docling_converter.rs`. Implement it with `docling::render_pdf_pages(bytes, None, Some((page_no, page_no)), scale)`, holding the converter's lock: pdfium is not thread-safe.
- Create: `crates/hades-extractor/src/region.rs`. It holds `pub fn crop_rect(bbox: &BoundingBox, page_w_px: u32, page_h_px: u32, scale: f32) -> Result<(u32, u32, u32, u32), RegionError>` and `pub fn render_scale(bbox: &BoundingBox, max_side: u32) -> f32`.
- Modify: `crates/hades-extractor/src/service.rs`. The handler runs these checks in order:
  1. `check_input`
  2. read the bytes with `read_passthrough` (limit `MAX_SCAN_PDF_BYTES`)
  3. SHA-256 must equal `expected_sha256` (else `FAILED_PRECONDITION`)
  4. the PDF page cap (`check_page_cap`)
  5. `page_no` in range
  6. render, crop, scale to at most `min(max_side, 1024)`, encode PNG.

  The blocking work runs in `spawn_blocking`, under the same worker lease `Extract` uses.
- Test: `region.rs` unit tests, `tests/contract.rs`

**Interfaces:**
- Produces: the `RenderRegion` RPC that Task 4's client calls.
- Bbox conventions:
  - The bbox is in page points.
  - With `coord_origin == "BOTTOMLEFT"` (docling's PDF default): `top_px = (page_h_pt - t) * scale` and `bottom_px = (page_h_pt - b) * scale`.
  - With `"TOPLEFT"`: `top_px = t * scale`.
  - `page_h_pt = page_h_px / scale`.
- Render scale: `render_scale = (max_side / max(r - l, |t - b|)).clamp(1.0, 4.0)`.

- [ ] **Step 1: Write the failing tests**
  - `crop_rect_handles_both_origins`: page 612x792 pt at scale 2.0 (1224x1584 px).
    - Bbox `{l:72, r:272, t:720, b:520, BOTTOMLEFT}` gives `(144, 144, 400, 400)` as (x, y, w, h).
    - The same box given as `TOPLEFT` with `t:72, b:272` gives the same rect.
  - `crop_rect_rejects_empty_and_clamps_partial_boxes`:
    - a zero-width box gives `Err`
    - a box wholly off the page gives `Err`
    - a box running 50 pt past the right edge is clamped to the page.
  - `render_scale_targets_the_long_side`: a 200x100 pt box with max_side 1024 gives 4.0 (clamped). A 600x300 pt box gives about 1.707.
  - Contract tests, with the fake converter returning a known 1224x1584 PNG page:
    - `render_returns_the_cropped_region`
    - `render_refuses_bytes_that_do_not_match_the_expected_hash`, which gives `FAILED_PRECONDITION`
    - `render_refuses_a_page_past_the_last`, which gives `INVALID_ARGUMENT`
    - `render_of_a_missing_file_is_not_found`.
- [ ] **Step 2: Run them and see them fail**
  - Run: `cargo test -p hades-extractor region`
  - Expected: FAIL (the module is not defined).
- [ ] **Step 3: Implement the region math, the trait method, the docling implementation and the handler.** The fake converter in the contract tests gets a `render_page` returning its fixture page.
- [ ] **Step 4: Run them and see them pass.**
  - Run: `cargo test -p hades-extractor`
  - Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 4: The core client can ask for a region

**Files:**
- Modify: `crates/hades-core/src/persephone/extraction.rs`
- Test: `crates/hades-core/tests/extraction_client.rs`

**Interfaces:**
- Consumes: the `RenderRegion` RPC (Task 3).
- Produces:
  - `pub async fn render_region(&self, req: RegionRequest) -> Result<RenderedRegion, ExtractionError>`, where:
    - `RegionRequest { file_path: PathBuf, page_no: u32, bbox: BoundingBox, max_side: u32, expected_sha256: String }`
    - `RenderedRegion { png: Vec<u8>, width: u32, height: u32 }`
  - New `ExtractionError` variants: `RegionChanged` (from `FAILED_PRECONDITION`), `RegionMissing` (`NOT_FOUND`) and `RegionInvalid(String)` (`INVALID_ARGUMENT`). Other statuses keep their existing mapping.

- [ ] **Step 1: Write the failing tests.** In `extraction_client.rs`, against the mock server, each status maps to its variant, and an OK reply returns the bytes and size:
  - `render_region_maps_failed_precondition_to_changed`
  - `render_region_maps_not_found_to_missing`
  - `render_region_returns_the_png`
- [ ] **Step 2: Run them and see them fail.**
  - Run: `cargo test -p hades-core --test extraction_client render_region`
  - Expected: FAIL.
- [ ] **Step 3: Implement it.** The request goes over the same channel and the same timeout as `extract_file`.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit.**

### Task 5: Ingest stores PDF figures linked to their passages

**Files:**
- Modify: `crates/hades-core/src/figures.rs`
  - `pub fn chunk_for_offset(chunks: &[TextChunk], offset: i64) -> Option<usize>`
  - `pub fn document_figure_rows(doc_key: &str, images: &[ImageRef], chunks: &[TextChunk], prepared: &[Option<PreparedImage>], vectors: &[Vec<f32>], model: &str) -> Vec<(Value, Value)>`
  - `pub fn keep_picture(img: &ImageRef) -> bool` (false for class `logo` or `signature`, or for empty `image`)
  - `pub const MAX_DOCUMENT_FIGURES: usize = 100`
- Modify: `crates/hades-core/src/pipeline/orchestrator.rs`
  - The document path sets `include_image_bytes` when the profile names figure collections.
  - Kept pictures, up to the cap, go through `prepare_image(&img.image)` and then `embed_images(.., &profile.passage_task)`.
  - Their rows go into `store(..., figure_rows, ...)`, in the same transaction as the passages.
  - An image that fails `prepare_image` is skipped and counted, not failed.
  - The `ProcessingResult` (or its JSON) reports `figures` stored and `figures_skipped`.
- Test: `figures.rs` unit tests, `crates/hades-core/tests/figures_db.rs`

**Interfaces:**
- Consumes:
  - `ImageRef.text_offset`, `.image` and `.mime_type` (Task 2)
  - s15's `prepare_image`, `PreparedImage` and `keys::figure_key`
  - `keys::chunk_key(doc_key, chunk_index)`.
- Produces: `figures` rows with:
  - `kind: "figure"`, `page_no`, `bbox: {l,t,r,b,coord_origin}`
  - `class_name` and `class_confidence` when non-empty
  - `caption`, `ocr_text`
  - `chunk_key` (absent when the offset is unknown)
  - `image_sha256` of the crop bytes, `width`, `height`, `mime_type`.

  Task 6 reads `page_no`, `bbox` and `kind`.

- [ ] **Step 1: Write the failing tests**
  - `chunk_for_offset_picks_the_containing_chunk`:
    - chunks `[0..100, 100..200]`
    - offset 150 gives `Some(1)`, offset 0 gives `Some(0)`
    - offset 200, the end of the text, gives `Some(1)`
    - offset -1 gives `None`.
  - `logos_and_signatures_are_not_kept`
  - DB test `a_pdf_figure_is_stored_and_linked_to_its_passage`: the mock extractor returns text `"intro <!-- image --> more"` split into two chunks and one picture with `text_offset` inside chunk 1 and JPEG bytes. Expect one `figures` row with:
    - `kind == "figure"`
    - `chunk_key == {doc}_chunk_1`, in the `keys::chunk_key` form
    - `page_no` and `bbox` as sent
    - one `figure_embeddings` row
    - the image request carrying `task == "retrieval.passage"`.
  - DB test `pictures_without_bytes_are_skipped_and_counted`: three pictures, one with empty `image` and one classed `logo`. Exactly one figure is stored, and the result reports `figures_skipped == 2`.
  - DB test `reingesting_a_pdf_replaces_its_figures`: a second ingest with one picture fewer leaves exactly the new set.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `cargo test -p hades-core --lib figures` and `SRC=$PWD NAME=s16 /tmp/claude-1000/s/660516759558/scratchpad/vm-dbtest.sh figures_db`
  - Expected: FAIL.
- [ ] **Step 3: Implement the functions and the orchestrator branch.**
- [ ] **Step 4: Run them and see them pass.** Also run `document_replacement_db` and `profiled_search`.
- [ ] **Step 5: Commit.** Add a CHANGELOG line about PDF figures stored and linked to their passages, with the skip rules.

### Task 6: `db_figure` renders a PDF figure

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs`. In `handlers::db_figure`, add the `Some("figure")` branch, replacing s15's "arrive in s16" refusal.
- Modify: `crates/hades-core/src/figures.rs`. Add `pub async fn fetch_document_figure(client: &ExtractionClient, source_path: &Path, scope: &AttachScope, content_hash: &str, page_no: u32, bbox: BoundingBox, max_base64_bytes: usize) -> Result<FetchedFigure, FigureRefusal>`. It reuses the s15 attach-scope resolution, maps errors per Global Constraints, and re-encodes the PNG to JPEG at most 1,024 px.
- Modify: `docs/daemon-protocol.md` (the `db.figure` section: PDF figures and their refusals), `docs/model-operation-vocabulary.md` (the `db.figure` row)
- Test: `crates/hades-core/tests/figures_db.rs`. The mock extractor gains `RenderRegion`.

**Interfaces:**
- Consumes: Task 4's `render_region`, Task 5's row fields, Task 1's `documents.content_hash`, and `config.extraction.service.socket` for the client.
- Produces: the `db.figure` response for a `figure`, in the same shape as for a `file`: `{figure_key, parent_key, kind, source_rel, mime_type, width, height, data_base64}`.

- [ ] **Step 1: Write the failing tests** (DB, mock extractor)
  - `a_pdf_figure_is_rendered_on_request`: the response has `kind == "figure"`, `mime_type == "image/jpeg"`, and a long side of at most 1024. The mock saw `expected_sha256` equal to the document's `content_hash`, plus the stored `page_no` and `bbox`.
  - `a_changed_pdf_figure_is_refused_as_changed`: the mock answers `FAILED_PRECONDITION`, giving `FIGURE_REFUSED` and reason `changed`.
  - `a_pdf_figure_without_a_content_hash_is_unavailable`: the reason is `unavailable`, and the text names a re-ingest.
  - `a_pdf_figure_outside_the_attach_roots_is_refused_before_any_render`: the mock records no call.
  - `a_down_extractor_makes_a_pdf_figure_unavailable`
- [ ] **Step 2: Run them and see them fail.**
  - Run: `SRC=$PWD NAME=s16 /tmp/claude-1000/s/660516759558/scratchpad/vm-dbtest.sh figures_db`
  - Expected: FAIL.
- [ ] **Step 3: Implement the branch and `fetch_document_figure`.** The process-wide 2-fetch semaphore from s15 covers this path too.
- [ ] **Step 4: Run them and see them pass.** Also run `cargo test --workspace --lib --bins`, clippy and fmt.
- [ ] **Step 5: Commit.** Add the CHANGELOG line and the doc updates.

### Task 7: VM 180 check

No code. This task runs after the branch is reviewed.

- [ ] **Step 1: Deploy.** Build `hades` and `hades-extractor` from the branch on VM 180, then install and restart, keeping backups. Pause `nvidia-gpu-metrics.timer` and sample `nvidia-smi` each second.
- [ ] **Step 2: Ingest the s14 folder** over MCP into a fresh `mcp_s16_check` with `scripts/check_retrieval_eval.py --ingest`. Expected:
  - 12 of 12 stored
  - text 18 of 19 in plain, hybrid and default modes
  - card peak under 16,380 MiB.
- [ ] **Step 3: Figures.**
  - Figure 4 of the Tapered PDF and the agent diagram in 2607.08716 are each stored as a `figure` with a `chunk_key` whose passage text mentions them.
  - `db_figure` returns each one as a JPEG under 2 MiB that shows the figure. Look at both.
- [ ] **Step 4: Resync.** Run the same ingest again. All 12 files are skipped as unchanged.
- [ ] **Step 5: Record.** Write `docs/evidence/figures-s16-2026-12.json`, update the PR body, undraft, request CodeRabbit, and set hub s16 to "in review".

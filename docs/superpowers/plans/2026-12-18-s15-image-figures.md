# s15: Image Files Become Figures, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A whole image file is stored as one figure with its own image vector, `db_query` lists figures beside passages, and `db_figure` returns one figure's picture on request.

**Architecture:** The embedder serves Jina v4's image path behind the existing `images` field. On the legacy document path, ingest writes `figures` and `figure_embeddings` rows in the same transaction as chunks. Search scans `figure_embeddings` with the query vector it already computed. `db_figure` is an Agent-tier daemon command whose readable folders come from the transport, never from the request.

**Tech Stack:** Rust 2024 (hades-core, hades-cli, hades-extractor, hades-proto), `image` 0.25 (already in Cargo.lock), Python FastAPI embedder with Pillow, ArangoDB 3.12 via `with_temp_db`.

**Spec:** `docs/superpowers/specs/2026-12-18-g6-figures-design.md` (approved, hub q-mxt4adpe). s15 covers its sections 1, 2, 3 (fields only), 4, 5, 7, and 8 (`file` figures only).

## Global Constraints

- Long side of every embedded or returned image: at most 1,024 px.
- Images go one per forward pass. Text batching is unchanged.
- `figure_limit`: default 3, maximum 10, `0` turns the figures list off.
- `ocr_text` in a search result: first 500 characters.
- MCP response cap: 2 MiB (`MAX_RESPONSE`, `mcp_server.rs:71`).
- Figure key `{doc_key}_fig_{index}`. Figure embedding key `{figure_key}_emb`.
- Image extensions: png, jpg, jpeg, bmp, tif, tiff, webp.
- `db_figure` refusal reasons, exact strings: `outside_attach_root`, `changed`, `unavailable`, `missing`, `too_large`.
- New embedder error code: `PE_INVALID_IMAGE` (400). `/v1/models` reports `modalities: ["text", "image"]`.
- Managed databases unchanged: `figures: []`, `figures_state: "unsupported_profile"`.
- No image bytes in ArangoDB. No domain schema in Rust.
- Laptop builds need `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3`.
- Database tests run only through `python3 scripts/test_isolated_database.py`, never against the live server.
- GPU work happens only on VM 180's RTX 2000 Ada (its cuda:0). Never the A6000s.
- CHANGELOG entry under `[Unreleased]` in the same branch. Comments explain why.

## Decisions this plan makes (spec left them open or implied)

- **s15 proto fields.** s15 adds `page_no`, `bbox`, `class_name`, `class_confidence`, `ocr_text` to `ImageRef`. `text_offset`, `image`, `mime_type` and `include_image_bytes` wait for s16, which is the first step that uses them.
- **`image_sha256` is the hash of the source file's bytes.** The vector comes from those bytes, and `db_figure` can check the file against it without re-scaling. `width`, `height` and `mime_type` describe the source image.
- **The client scales before sending.** The Rust client sends a PNG scaled to 1,024 px, so a 20 MB photo does not become a 27 MB JSON body. The embedder scales again, as the spec requires.
- **Text plus image in one input is refused** with `PE_MULTIMODAL_UNSUPPORTED`. The spec defines only the image-alone case.
- **No CLI `db figure` command.** The spec makes it optional. `hades db query` prints the figures list because it prints the whole envelope.
- **`db_figure` on a `figure` (PDF) row in s15** refuses with `unavailable` and a message naming s16.

## Review Focus

1. A source file replaced by a different image of the same name: `db_figure` must refuse with `changed`, never return the new picture. Pinned in Task 6.
2. A symlink or `..` path that resolves outside the attach roots: refused with `outside_attach_root`. Pinned in Task 6.
3. An image so large that even the 1,024 px JPEG passes 2 MiB once base64-encoded: refused with `too_large`, never an MCP transport error. Pinned in Task 6.
4. Re-ingesting an image whose bytes changed: the old figure vector is gone, not left beside the new one. Pinned in Task 4.
5. A database created before s15, with no `figures` collection: `db_query` still answers, with `figures: []`. Pinned in Task 5.

---

### Task 1: The embedder serves images

**Files:**
- Modify: `services/embedding/http_server.py` (`EmbedRequest.images`, `create_embeddings` near `:454`, `ModelInfo` and `list_models` near `:408`)
- Modify: `services/embedding/jina_v4.py` (new `embed_images` beside `embed_texts` at `:554`)
- Modify: `services/tests/test_embedding_ownership.py:246` (the `images` row now expects `PE_INVALID_IMAGE`)
- Create: `services/tests/test_embedding_images.py`
- Modify: `docs/persephone-embedding-api.md` (Multimodal section and the error table)

**Interfaces:**
- Produces: `POST /v1/embeddings` with `input: [""]` and `images: [<base64>]` returns one 2048-float vector per image. `GET /v1/models` `data[0].modalities == ["text", "image"]`.
- Produces: `JinaV4Embedder.embed_images(images: list[PIL.Image.Image], task: str = "retrieval.passage") -> np.ndarray`.

- [ ] **Step 1: Write the failing tests** in `services/tests/test_embedding_images.py`. Reuse the `server` fixture pattern from `test_embedding_ownership.py:17-68`, and give the fake backend `embed_images(images, task)` that records each `PIL` image's `.size` and returns one vector per image.

```python
def test_image_only_input_is_embedded_once_scaled(server):      # PNG 2000x500, input [""] -> 200, 1 vector, fake saw (1024, 256)
def test_non_image_bytes_are_refused(server):                    # images [b64(b"not an image")] -> 400, code PE_INVALID_IMAGE, param "images"
def test_text_with_an_image_is_refused(server):                  # input ["a caption"], images [png] -> 400 PE_MULTIMODAL_UNSUPPORTED
def test_images_must_match_inputs(server):                       # input ["", ""], images [png] -> 400 PE_INPUT_IMAGES_LENGTH_MISMATCH
def test_late_chunking_with_images_is_refused(server):           # late_chunk set + images -> 400 PE_INVALID_INPUT
def test_models_report_both_modalities(server):                  # GET /v1/models -> data[0]["modalities"] == ["text", "image"]
def test_jina_embeds_one_image_per_pass(monkeypatch):            # embedder with a fake loaded model: 2 images -> encode_image called twice, task="retrieval", each with one image
```

Also change `test_embedding_ownership.py:246` to `('images', dict(body(), input=[''], images=['synthetic']), 400, 'PE_INVALID_IMAGE')`.

- [ ] **Step 2: Run them and watch them fail**

Run: `cd services && python -m pytest tests/test_embedding_images.py tests/test_embedding_ownership.py -q`
Expected: the new tests FAIL. The ownership row fails with `PE_MULTIMODAL_UNSUPPORTED`.

- [ ] **Step 3: Implement.**
  - In `create_embeddings`, decode each `images[i]` from base64 and open it with `PIL.Image.open(...).convert("RGB")`. Any failure is `PEError(400, "PE_INVALID_IMAGE", ..., "images")`.
  - Scale with `Image.thumbnail((1024, 1024))`.
  - Check the request in this order: images with late chunking, then length mismatch, then a non-empty `input[i]`, then decoding.
  - Run `state.embedder.embed_images(...)` through `state.run_work`, as text is run today.
  - `embed_images` takes `_infer_lock` and calls the loaded model's `encode_image(images=[img], task=_TASK_TO_ADAPTER.get(task, "retrieval"))` once per image. It returns `_to_numpy` of the stacked results.
  - `ModelInfo` gains `modalities: list[str] = ["text", "image"]`.

- [ ] **Step 4: Run them and watch them pass**

Run: `cd services && python -m pytest tests/ -q`
Expected: all pass, the same skip count as on main.

- [ ] **Step 5: Document.** In `docs/persephone-embedding-api.md`:
  - `input[i]` may be `""` when `images[i]` is given, and is then embedded as the image alone;
  - text plus an image in one input is refused;
  - images are scaled to 1,024 px;
  - add a `PE_INVALID_IMAGE` row to the error table;
  - `/v1/models` reports `modalities`.

- [ ] **Step 6: Commit**

```bash
git add services/embedding/http_server.py services/embedding/jina_v4.py services/tests/test_embedding_images.py services/tests/test_embedding_ownership.py docs/persephone-embedding-api.md
git commit -m "Serve image inputs from the embedder (s15)"
```

### Task 2: The Rust client embeds images

**Files:**
- Modify: `crates/hades-core/src/persephone/embedding.rs` (`ProviderInfo` at `:182`, new `embed_images`, `EmbeddingError`)
- Modify: `crates/hades-core/tests/common/embedding_mock.rs` (report `modalities`, answer an `images` request with one vector per image)
- Test: `crates/hades-core/tests/embedding_client.rs`

**Interfaces:**
- Produces: `ProviderInfo.modalities: Vec<String>` (`#[serde(default)]`, empty when the backend does not say).
- Produces: `EmbeddingClient::embed_images(&self, images: &[Vec<u8>], task: &str) -> Result<EmbedResult, EmbeddingError>`.
- Produces: `EmbeddingError::ImagesUnsupported`, whose message names the backend's model and says it reports no `image` modality.
- Produces: `start_embedder_with_modalities(socket, count, modalities: &[&str])` in the mock. `start_embedder` keeps its signature and reports `["text", "image"]`.

- [ ] **Step 1: Write the failing tests** in `crates/hades-core/tests/embedding_client.rs`:

```rust
#[tokio::test] async fn embed_images_sends_one_empty_input_per_image()
// mock records each POST body: input == [""], images == [BASE64_STANDARD.encode(bytes)], task == "retrieval.passage"; two images -> two requests, result.embeddings.len() == 2
#[tokio::test] async fn embed_images_refuses_a_text_only_backend()
// mock modalities [] -> Err(EmbeddingError::ImagesUnsupported), and no POST was made
```

- [ ] **Step 2: Run and watch them fail**

Run: `cargo test -p hades-core --test embedding_client embed_images`
Expected: compile error, `embed_images` not found.

- [ ] **Step 3: Implement.** `embed_images` first calls `info()` and checks for `"image"` in `modalities`. It then sends one request per image, base64 standard alphabet, and concatenates the vectors. Report `model` and `dimension` from the first response.

- [ ] **Step 4: Run and watch them pass**

Run: `cargo test -p hades-core --test embedding_client`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/persephone/embedding.rs crates/hades-core/tests/common/embedding_mock.rs crates/hades-core/tests/embedding_client.rs
git commit -m "Add embed_images to the embedding client (s15)"
```

### Task 3: The extractor describes each picture, and empty extraction is typed

**Files:**
- Modify: `proto/persephone/extraction/extraction.proto:122` (`ImageRef`, new `BoundingBox` message)
- Modify: `crates/hades-extractor/src/mapping.rs:239-249` and its test module
- Modify: `crates/hades-core/src/persephone/extraction.rs:316-325` (`ExtractionError`)

**Interfaces:**
- Produces in `ImageRef`: `uint32 page_no = 4`, `BoundingBox bbox = 5`, `string class_name = 6`, `float class_confidence = 7`, `string ocr_text = 8`. Proto: `message BoundingBox { float l = 1; float t = 2; float r = 3; float b = 4; string coord_origin = 5; }`.
- Produces: `ExtractionError::NoContent`. Its `Display` keeps today's text, "extraction returned no content (empty text, no tables, equations, or images)".

- [ ] **Step 1: Write the failing tests.**
  - In `mapping.rs` tests, `picture_fields_come_from_prov_and_meta` maps a docling JSON with one picture: `prov: [{page_no: 2, bbox: {l: 10, t: 20, r: 110, b: 220, coord_origin: "BOTTOMLEFT"}}]`, `meta.classification.predictions: [{class_name: "bar_chart", confidence: 0.4}, {class_name: "pie_chart", confidence: 0.9}]`, `meta.description.text: "Q3 revenue"`. It asserts `page_no == 2`, the bbox values, `class_name == "pie_chart"` (the highest confidence), `class_confidence == 0.9`, and `ocr_text == "Q3 revenue"`.
  - `a_picture_without_prov_or_meta_maps_to_zero_and_empty` asserts `page_no == 0`, `bbox == None`, and empty strings.
  - In `crates/hades-core/tests/extraction_client.rs` (or the module test beside `:316`), `empty_extraction_is_no_content` asserts `matches!(err, ExtractionError::NoContent)` against a stub extractor that returns nothing.

  Check the real docling.rs 2.100.1 JSON shape for `meta.description` before writing the fixture. If it is a plain string, not `{text}`, use what it is and say so in the commit message.

- [ ] **Step 2: Run and watch them fail**

Run: `cargo test -p hades-extractor mapping::tests::picture && cargo test -p hades-core --test extraction_client`
Expected: compile errors on the new fields and variant.

- [ ] **Step 3: Implement** the mapping from `pic["prov"][0]` and `pic["meta"]`, and the `NoContent` variant at the existing check.

- [ ] **Step 4: Run and watch them pass**

Run: `cargo test -p hades-extractor && cargo test -p hades-core --lib persephone`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add proto crates/hades-extractor/src/mapping.rs crates/hades-core/src/persephone/extraction.rs crates/hades-core/tests/extraction_client.rs
git commit -m "Report picture page, box, class and OCR text from the extractor (s15)"
```

### Task 4: Ingest an image file as a document with one figure

**Files:**
- Modify: `Cargo.toml` `[workspace.dependencies]`: `image = { version = "0.25", default-features = false, features = ["png", "jpeg", "bmp", "tiff", "webp"] }`. Then `crates/hades-core/Cargo.toml`: `image.workspace = true`.
- Modify: `crates/hades-core/src/db/collections.rs` (`CollectionProfile` gains `figures`, `figure_embeddings`)
- Modify: `crates/hades-core/src/db/keys.rs` (`figure_key`, `figure_embedding_key`)
- Modify: `crates/hades-core/src/ingest_routing.rs` (`IMAGE_EXTENSIONS`, `is_image_file`)
- Create: `crates/hades-core/src/figures.rs` (registered in `lib.rs`)
- Modify: `crates/hades-core/src/pipeline/orchestrator.rs` (`process_inner` at `:316`, `chunk_embed_store`, `store` at `:391`, the overwrite delete at `:474`)
- Modify: `crates/hades-cli/src/commands/ingest.rs:89-104` (`ensure_document_collections` creates the figure collections)
- Create: `crates/hades-core/tests/figures_db.rs`, registered in `scripts/test_isolated_database.py`'s contract list as `figures_db`

**Interfaces:**
- Consumes: `EmbeddingClient::embed_images` (Task 2), `ExtractionError::NoContent` and the `ImageRef` fields (Task 3).
- Produces: `CollectionProfile { figures: Option<&'static str>, figure_embeddings: Option<&'static str>, .. }`. `default`: `Some("figures")`, `Some("figure_embeddings")`. `codebase`: `None`, `None`.
- Produces: `keys::figure_key(doc_key: &str, index: usize) -> String` and `keys::figure_embedding_key(figure_key: &str) -> String`.
- Produces: `ingest_routing::is_image_file(path: &Path) -> bool`. It is case-insensitive over `IMAGE_EXTENSIONS`.
- Produces in `figures.rs`:
  - `pub struct PreparedImage { pub embed_png: Vec<u8>, pub mime_type: &'static str, pub width: u32, pub height: u32, pub sha256: String }`
  - `pub fn prepare_image(bytes: &[u8]) -> Result<PreparedImage, FigureError>`: decode, scale to a long side of at most 1,024 px, re-encode PNG. `sha256` is lowercase hex over `bytes`. `mime_type` is the source format's.
  - `pub fn file_figure_rows(profile: &CollectionProfile, doc_key: &str, image: &PreparedImage, picture: Option<&ImageRef>, vector: &[f32], model: &str, dimension: u32) -> (Value, Value)`. It returns the `figures` row and the `figure_embeddings` row with exactly the spec's section-4 fields. `kind: "file"`, `index: 0`. There is no `page_no`, `bbox` or `chunk_key`. `caption`, `class_*` and `ocr_text` come from `picture` when it is `Some`.
  - `FigureError::Undecodable(String)`, whose message names the file.

- [ ] **Step 1: Write the failing unit tests.**
  - In `figures.rs`:
    - `prepare_image_scales_the_long_side_to_1024` takes a 3000x1000 PNG. The decoded `embed_png` is 1024x341, `width == 3000`, `height == 1000`, `mime_type == "image/png"`.
    - `prepare_image_leaves_a_small_image_its_size`.
    - `prepare_image_refuses_bytes_that_are_not_an_image`.
    - `file_figure_rows_carry_the_spec_fields` asserts `_key == "doc_fig_0"`, emb `_key == "doc_fig_0_emb"`, `parent_key == "doc"`, `kind == "file"`, and no `page_no` key.
  - In `ingest_routing.rs`: `image_extensions_are_recognised_in_any_case` covers `a.PNG`, `b.webp` and `c.tif`, but not `d.pdf`.

- [ ] **Step 2: Run and watch them fail**

Run: `cargo test -p hades-core --lib figures && cargo test -p hades-core --lib ingest_routing`
Expected: compile errors.

- [ ] **Step 3: Implement** `figures.rs`, the keys, the profile fields and the routing helper. Use a `Lanczos3` resize.

- [ ] **Step 4: Run and watch them pass**

Run: `cargo test -p hades-core --lib`
Expected: PASS.

- [ ] **Step 5: Write the failing DB tests** in `crates/hades-core/tests/figures_db.rs`. Follow `document_replacement_db.rs` for the stub extractor, the embedding mock and `with_temp_db`:

```rust
async fn an_image_file_with_no_text_is_stored_with_one_figure()
// stub extractor returns no content; process_document on photo.jpg -> success, chunk_count 0;
// documents/<key> exists with chunk_count 0; figures has exactly 1 row (kind "file", image_sha256 == sha256(file));
// figure_embeddings has 1 row with figure_key == "<key>_fig_0" and a 2048-length vector
async fn an_image_with_ocr_text_also_stores_passages()
// stub returns full_text "Quarterly revenue chart" and one ImageRef{class_name "bar_chart"} -> chunks >= 1 and the figure row's class_name == "bar_chart"
async fn reingesting_a_changed_image_replaces_its_figure()
// ingest, overwrite the file with other bytes, ingest with overwrite -> still exactly 1 figure and 1 figure embedding, image_sha256 is the new hash
async fn an_undecodable_image_fails_by_name()
// photo.png containing b"not a png" -> success false, error contains "photo.png", nothing stored
```

- [ ] **Step 6: Run and watch them fail**

Run: `python3 scripts/test_isolated_database.py --docker --contract figures_db`
Expected: FAIL. Today the image fails with "extraction returned no content".

- [ ] **Step 7: Implement in the orchestrator.**
  - `process_inner` branches on `is_image_file`.
  - Read the bytes and `prepare_image` them. Extract with `extract_images: true`, and turn `NoContent` into an empty `ExtractResult`.
  - Chunk and embed text only when `full_text.trim()` is not empty.
  - Call `embed_images(&[prepared.embed_png], &config.embed_task)`.
  - Store everything in the one transaction `store` already runs. `store` takes the text part as optional and the figure rows as a slice. The metadata row's `embedding_model` comes from whichever embed ran, and `chunk_count` is 0 without text.
  - The overwrite delete loop also clears `profile.figures` and `profile.figure_embeddings` when named, so a re-ingested PDF drops stale figures too.
  - The transaction's write collections include them.
  - Non-image documents keep today's behaviour, `EmptyChunks` included.

- [ ] **Step 8: Run and watch them pass**

Run: `python3 scripts/test_isolated_database.py --docker --contract figures_db && python3 scripts/test_isolated_database.py --docker --contract document_replacement_db && cargo test --workspace --lib --bins`
Expected: PASS for all three.

- [ ] **Step 9: Commit**

```bash
git add Cargo.toml Cargo.lock crates/hades-core crates/hades-cli/src/commands/ingest.rs scripts/test_isolated_database.py
git commit -m "Store an image file as a document with one figure (s15)"
```

### Task 5: `db_query` lists figures

**Files:**
- Modify: `crates/hades-core/src/dispatch.rs` (`DbQueryParams`, handler `db_query` at `:5574`, legacy branch through `:5815`, managed branch)
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (`DbQueryArgs` gains `figure_limit`) and `testdata/mcp_tools_list.json`
- Modify: the CLI `db query` args, wherever `hybrid` is declared for it (add `--figure-limit`)
- Test: `crates/hades-core/tests/figures_db.rs`, `crates/hades-core/tests/profiled_search.rs`

**Interfaces:**
- Consumes: the Task 4 profile fields and rows.
- Produces: `DbQueryParams.figure_limit: Option<u32>`. `db_query(..., figure_limit: u32)`, validated to `0..=10` with `InvalidParameter { name: "figure_limit" }`.
- Produces in the response: `figures: [{figure_key, parent_key, kind, page_no, class_name, caption, ocr_text, chunk_key, source_rel, score}]` and `figure_count`. Managed responses add `figures_state: "unsupported_profile"`.

- [ ] **Step 1: Write the failing DB tests** in `figures_db.rs`. Seed by ingesting two images and one text document through the pipeline from Task 4. The embedding mock returns a distinct vector per image, keyed by its bytes, so ranking is deterministic.

```rust
async fn a_search_returns_figures_beside_passages()
// db_query(text, limit 5, figure_limit 3) -> "results" non-empty, "figures".len() == 2, figure_count == 2,
// figures[0].figure_key is the image whose vector matches the query, each entry has source_rel and no source_path
async fn figure_limit_caps_and_zero_turns_it_off()
// figure_limit 1 -> 1 figure; figure_limit 0 -> figures == [] and figure_count == 0; 11 -> InvalidParameter "figure_limit"
async fn a_database_without_figure_collections_returns_no_figures()
// drop figures and figure_embeddings, then search -> success, figures == []
async fn ocr_text_in_a_result_is_cut_to_500_characters()
```

In `crates/hades-core/tests/profiled_search.rs`, add one assertion to an existing managed search: `figures == []` and `figures_state == "unsupported_profile"`.

- [ ] **Step 2: Run and watch them fail**

Run: `python3 scripts/test_isolated_database.py --docker --contract figures_db`
Expected: the new tests FAIL. `figures` is absent.

- [ ] **Step 3: Implement.**
  - After the text top-K, if `figure_limit > 0` and both collections exist, run a second `query_fold` over `figure_embeddings` into `TopK::new(query_vec.clone(), model, "parent_key", figure_limit)`.
  - Use the same `FoldLimits` and admission. `chunk_key` in the fetch AQL is `emb.figure_key`, so `TopK` keeps its row shape.
  - Join the figure rows and `DOCUMENT(@metadata_col, parent_key).source_rel`.
  - Hybrid re-scoring touches `results` only.
  - The 1 MiB result-budget check covers `results` and `figures` together.

- [ ] **Step 4: Run and watch them pass**

Run: `python3 scripts/test_isolated_database.py --docker --contract figures_db && cargo test --workspace --lib --bins`
Expected: PASS. The MCP fixture test `tool_list_matches_pre_port_fixture` passes after `testdata/mcp_tools_list.json` is updated.

- [ ] **Step 5: Commit**

```bash
git add crates/hades-core/src/dispatch.rs crates/hades-cli testdata/mcp_tools_list.json crates/hades-core/tests/figures_db.rs
git commit -m "List figures beside passages in db_query (s15)"
```

### Task 6: `db_figure` returns one picture

**Files:**
- Modify: `crates/hades-core/src/service.rs` (`ConnectionPolicy.attach_roots`, `permits_attach_path`, scope injection before dispatch near `:395`)
- Modify: `crates/hades-core/src/dispatch.rs` (`DaemonCommand::DbFigure`, `AccessTier::Agent`, a handler arm beside `DbGet` at `:1255`)
- Modify: `crates/hades-core/src/figures.rs` (`fetch_file_figure`)
- Modify: `crates/hades-cli/src/main.rs` (`--mcp-attach-root`, env `HADES_MCP_ATTACH_ROOTS`, comma-delimited), `crates/hades-cli/src/commands/daemon.rs:205-245`
- Modify: `crates/hades-cli/src/commands/mcp_server.rs` (tool `db_figure`, image block) and `testdata/mcp_tools_list.json`
- Modify: `docs/model-operation-vocabulary.md`, `docs/daemon-protocol.md`, `docs/mcp-deployment.md`
- Test: `figures.rs` unit tests, `service.rs` tests, and `figures_db.rs`

**Interfaces:**
- Consumes: the figure rows (Task 4), `documents.source_path` and `source_rel`.
- Produces: `pub enum AttachScope { Unrestricted, Roots(Vec<PathBuf>) }`. Its `Default` is `Roots(vec![])`, so a scope nobody set permits nothing.
- Produces: `DbFigureParams { figure_key: String, #[serde(skip)] scope: AttachScope }`. `service::handle_request` sets `scope` from the policy after parsing, so request bytes never carry authority.
- Produces: `ConnectionPolicy.attach_roots: Vec<PathBuf>`. `local_admin()` maps to `Unrestricted` when the list is empty. Every other policy maps to `Roots(attach_roots)`.
- Produces: `pub async fn fetch_file_figure(source_path: &Path, expected_sha256: &str, scope: &AttachScope) -> Result<FetchedFigure, FigureRefusal>`.
  - `FetchedFigure { jpeg: Vec<u8>, width: u32, height: u32 }`.
  - `FigureRefusal` is `OutsideAttachRoot`, `Changed`, `Unavailable(String)`, `Missing` or `TooLarge`. `as_str()` returns the exact global-constraint strings.
- Produces: the handler response `{figure_key, parent_key, kind, source_rel, mime_type: "image/jpeg", width, height, data_base64}`. A refusal is `HandlerError::InvalidParameter { name: "figure_key", reason: "<as_str()>: <detail>" }`. Use a new `HandlerError` variant instead if one maps to a clearer stable code, and say which.
- Produces: the MCP tool `db_figure(db, figure_key)`. It returns `CallToolResult::success(vec![ContentBlock::text(<envelope without data_base64>), ContentBlock::image(data_base64, "image/jpeg")])`, passed through `bound_response`.

- [ ] **Step 1: Write the failing unit tests.**
  - In `figures.rs` (tempdir files):
    - `a_file_figure_is_returned_as_a_scaled_jpeg` (a 2000x2000 PNG gives a JPEG with long side 1024);
    - `a_changed_file_is_refused` (`Changed`);
    - `a_missing_file_is_refused` (`Missing`);
    - `a_path_outside_the_roots_is_refused` (`OutsideAttachRoot`);
    - `a_symlink_out_of_a_root_is_refused` (a link inside the root pointing outside, `OutsideAttachRoot`);
    - `an_image_too_large_for_the_response_is_refused`. Generate 1024x1024 random noise, so the JPEG's base64 passes 2 MiB, and expect `TooLarge`.
  - In `service.rs`:
    - `db_figure_scope_comes_from_the_policy_not_the_request` (a payload with a `scope` field still gets the policy's roots);
    - `attach_roots_default_to_the_ingest_roots` (in the daemon policy builder);
    - `db_figure_is_agent_tier`.

- [ ] **Step 2: Run and watch them fail**

Run: `cargo test -p hades-core --lib figures && cargo test -p hades-core --lib service && cargo test -p hades-cli daemon`
Expected: compile errors.

- [ ] **Step 3: Implement.**
  - The handler reads the figure and its document. A `kind: "figure"` row gives `Unavailable("PDF figures arrive in s16")`.
  - The JPEG quality is the builder's choice. Record it in a comment.
  - The `--mcp-attach-root` default is the `--mcp-ingest-root` list, resolved in `daemon.rs` where `ProvisioningLimits` is built. It applies to the agent-only policy too.

- [ ] **Step 4: Write the failing DB and MCP tests.**
  - In `figures_db.rs`, `db_figure_returns_the_ingested_image`: ingest an image, call the handler with `AttachScope::Roots(vec![tempdir])`, and get `mime_type == "image/jpeg"` and `source_rel` with no `source_path` key.
  - In the `mcp_server.rs` tests, `db_figure_answers_with_text_then_an_image_block`: drive the tool through a stub dispatcher that returns the handler envelope. The result has 2 content blocks, the second an image with mime `image/jpeg`, and the text block has no `data_base64`.

- [ ] **Step 5: Run them all and watch them pass**

Run: `python3 scripts/test_isolated_database.py --docker --contract figures_db && cargo test --workspace --lib --bins && cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all -- --check`
Expected: all PASS, clippy clean, fmt clean.

- [ ] **Step 6: Document.**
  - Add `db_figure` to `docs/model-operation-vocabulary.md` and to `docs/daemon-protocol.md`'s command table (Agent tier).
  - Add `--mcp-attach-root` to `docs/mcp-deployment.md`.
  - Add the CHANGELOG `[Unreleased]` entries for Tasks 1 to 6: Added (image figures, `figures` list, `db_figure`, `--mcp-attach-root`, embedder image path) and Changed (an image file with no text is now stored).

- [ ] **Step 7: Commit**

```bash
git add crates docs CHANGELOG.md testdata/mcp_tools_list.json
git commit -m "Add db_figure: one picture on request, read from an attach root (s15)"
```

### Task 7: VM 180 check

**Files:**
- Create: `docs/evidence/image-figures-s15-2026-12.json`
- Modify: the PR body

Hold this task until Todd merges PR 275 (s19). The ingest runs as a daemon job and needs s19's state folder. If PR 275 is still open, build from this branch rebased on it, and say so in the evidence.

- [ ] **Step 1: Deploy on VM 180.**
  - Build `hades` and `hades-extractor` there, release and `--locked`, in `~/Projects/hades-targets/s15`. Copy the source over with `git archive`.
  - Install them, keeping `.pre-s15` copies of both binaries.
  - Update the embedder's service code from this branch and restart the embedder, extractor and daemon units.
  - Add `--mcp-attach-root /srv/hades-ingest` only if the ingest-root default does not already cover it.
  - Pause `nvidia-gpu-metrics.timer` for the memory reading, and resume it afterwards.
- [ ] **Step 2: Ingest and check.**
  - Open the SSH tunnel and run `scripts/check_retrieval_eval.py --ingest /srv/hades-ingest/s14-corpus` into a fresh `mcp_s15_check`.
  - Expected: job `completed` with 12 of 12 stored, the photo included. Text scores are 18 of 19 plain and 18 of 19 hybrid.
- [ ] **Step 3: Query the figures.**
  - Over MCP, `db_query("a photograph of a lake", figure_limit 3)` puts `photo-lake.jpg`'s figure first.
  - `db_figure` on it returns an image block under 2 MiB.
  - `db_figure` on a figure whose file was copied aside and replaced refuses with `changed`. Restore the file after.
  - Record the card peak from `nvidia-smi --query-gpu=memory.used` sampled during the ingest. Expected: under 16,380 MiB.
- [ ] **Step 4: Record.**
  - Write the evidence JSON: binary hashes, unit drop-ins, job result, scores, figure rank, card peak.
  - Scrub it: no `thinkpad`, `olympus`, `192.168`, `/home`, `/dbpool` or `/bulk-store`.
  - Commit, push, update the PR body, undraft, and request CodeRabbit.
  - Set hub s15 to "in review".

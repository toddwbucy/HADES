# Design: images and figures as their own search list (g6)

A picture becomes something HADES stores and finds in its own right. That covers a whole image file and a figure inside a PDF. Each one gets an image vector, its text, its picture type and a pointer to where it lives. Every search returns two lists: the best passages and the best figures. An agent that wants to see a figure asks for it, and HADES reads the picture fresh from its source file.

## Why

The goal is a multi-modal Semantic Graph RAG. In s14, HADES found charts, diagrams and a page image only through the text read off them. The lake photo has no text, so it could not be stored or found at all (q20, unscored). g6 closes that gap: a text question must find a picture by what it shows.

## Decisions the owner made (2026-12-18, in chat)

- **Pointer, not pixels.** The database keeps a description and a pointer to the source file. It does not keep image bytes.
- **The agent fetches the picture when it wants it.** A search lists figures as text. A second tool returns one figure's picture, read from its source at that moment (hub choice c-mxt3yljx, which refined the first idea of attaching pictures to every answer).
- **A separate figures list (option B).** Figures get their own collections and their own ranking. The owner first picked one mixed list (A), then switched to B.

Calls of mine the owner saw and did not change: 3 figures listed per search by default, pictures scaled to about 1,024 px on the long side. Whole image files come first (s15), figures inside PDFs second (s16).

## Approaches

- **A. One mixed list.** Figures become extra rows in `chunks` and `embeddings`. It is the least code, but image and text vectors score on different scales even in Jina's shared space, so pictures would be crowded out. It also breaks the managed search path, which refuses the whole search when any row is not a text passage (`pipeline/profiled_documents/storage.rs:232`). Not picked.
- **B. A separate figures list.** New `figures` and `figure_embeddings` collections, scanned with the same query vector and ranked on their own. Text rows and their checks are untouched. **Picked.**
- **C. Pictures as text.** A vision model describes each image and only the description is embedded. It needs a second model on a full card, and the photo depends on description quality. Ruled out.

## Goals

- A whole image file (png, jpg, jpeg, bmp, tif, tiff, webp) is stored as one figure with its own image vector, even when it has no text.
- A figure inside a PDF is stored as its own figure, linked to its document and to the passage it sits in (s16).
- `db_query` returns a `figures` list beside `results`. `db_figure` returns one figure's picture on request.
- The s14 text scores do not drop: 18 of 19 in plain and in hybrid mode.

## Non-goals

- Storing image bytes in ArangoDB.
- Describing pictures with a vision model.
- A re-ranker. Hybrid keyword scoring for figures.
- Figures in managed databases (those with a stored embedding profile). See "Managed databases" below.
- Audio and video.

## Anti-goals

- An image ingest that stores nothing and reports success.
- Any drop in the s14 text scores.
- Pictures in the context of an agent that did not ask for them.
- An MCP response over the 2 MiB cap (`mcp_server.rs:71`).
- The MCP endpoint reading a file outside the folders it may ingest from.

## Constraints

- The embedder card is the 16 GB RTX 2000 Ada, batch 1. A page image cost about 334 MiB on that card next to a 32k text (commit 5bf14c6). Images are scaled before encoding so that cost stays bounded.
- The extractor stays CPU only.
- ArangoDB is reached only through the proxies.
- The ontology rule holds: no domain schema in Rust. `figures` and `figure_embeddings` are generic storage, like `chunks` and `embeddings`.

## Design

### 1. Embedder: serve the image path (s15)

`services/embedding/http_server.py` refuses `images` today (`:454`). It will serve them as `docs/persephone-embedding-api.md` already specifies.

- `input[i]` may be the empty string when `images[i]` is given. That input is embedded as the image alone.
- Images are encoded through Jina v4's own image path with the `retrieval` adapter. The patched forward in `jina_v4.py` (`_last_hidden_state_only`) already keeps `pixel_values` and `image_grid_thw`.
- Each image is scaled so its long side is at most 1,024 px before encoding. That bounds the vision tokens and so the memory.
- Images go one per forward pass. Text batching is unchanged.
- `GET /v1/models` reports `modalities: ["text", "image"]`, so a client can tell an image-capable backend from a text-only one.
- A non-image or undecodable `images[i]` is a 400 with a new code, `PE_INVALID_IMAGE`.

### 2. Rust embedding client (s15)

`crates/hades-core/src/persephone/embedding.rs` gains `embed_images(images: &[Vec<u8>], task: &str) -> Result<EmbedResult, EmbeddingError>`. It sends `input` as one empty string per image, `images` as base64, and the passage task. It reads `modalities` from `/v1/models`. A text-only backend gives a typed error, not a silent text embedding.

### 3. Extractor: describe each picture (s15 fields, s16 crops)

`ImageRef` in `proto/persephone/extraction/extraction.proto` gains fields. Existing fields keep their numbers.

- `page_no` (1-based, 0 when the format has no pages)
- `bbox` as a message `{l, t, r, b, coord_origin}`
- `class_name` and `class_confidence`, the top prediction from `pictures[i].meta.classification.predictions`
- `ocr_text`, from `pictures[i].meta.description`
- `text_offset`, the byte offset in `full_text` where this picture's `<!-- image -->` placeholder sits, or -1
- `image` (bytes) and `mime_type`, the cropped picture. These are sent only when the new request flag `include_image_bytes` is set. Docling.rs already keeps picture images (`keep_picture_images` defaults to true in 2.100.1). The extractor scales the crop to at most 1,024 px on the long side before sending.

`crates/hades-extractor/src/mapping.rs` fills these from the docling JSON it already holds (`prov`, `meta`, `image`).

### 4. Storage: `figures` and `figure_embeddings` (s15)

`CollectionProfile` gains `figures: Option<&str>` and `figure_embeddings: Option<&str>`. The `default` profile names `figures` and `figure_embeddings`. The `codebase` profile names none. `ensure_document_collections` creates both when the profile names them.

A `figures` row:

| Field | Meaning |
|---|---|
| `_key` | `{doc_key}_fig_{index}` |
| `parent_key` | the document key |
| `kind` | `file` (a whole image file) or `figure` (a picture inside a document) |
| `index` | position among the document's figures |
| `page_no`, `bbox` | where it sits. Absent for `file` |
| `class_name`, `class_confidence` | picture type, when the classifier ran |
| `caption`, `ocr_text` | text attached to or read from the picture |
| `chunk_key` | the passage it sits in. Absent for `file` |
| `image_sha256` | hash of the bytes that were embedded |
| `width`, `height`, `mime_type` | of the embedded image |

A `figure_embeddings` row: `_key` `{figure_key}_emb`, `figure_key`, `parent_key`, `embedding`, `model`, `dimension`.

The source path stays where it is today, on the `documents` row (`source_path`, `source_rel`). Re-ingesting a document deletes its figures and figure vectors by `parent_key`, as chunks are deleted today (`orchestrator.rs:477`).

### 5. Ingest of an image file (s15)

For a routed image file, the client reads the file bytes itself and asks the extractor for text and picture fields as today. Then:

- the document row is written with whatever text OCR found, possibly none;
- text chunks are written only when there is text;
- one figure of kind `file` is written, with the image vector from the file bytes and the class and OCR fields when the extractor reported one picture.

An image file yields exactly one figure. Pictures docling finds inside an image file (a chart on a page render, say) are not stored as figures of their own: their text is already in the document text, and a second figure from the same file would crowd the top of the figures list. (My call, after the builder check.)

"Extraction returned no content" and `EmptyChunks` no longer fail an image file. A document with no text and one figure is a stored document. An image file that cannot be decoded still fails, by name.

### 6. Figures inside PDFs (s16)

**First, hash binary files.** `content_hash` is computed with `read_to_string` (`crates/hades-cli/src/commands/ingest.rs:758`), so it is null for every PDF and image. Every resync re-extracts and re-embeds them, and nothing can tell whether a PDF changed since ingest. s16 hashes every file over its bytes. That is what CLAUDE.md already promises ("Ingest is incremental by content hash"): an unchanged PDF or image is then skipped on resync. `db_figure` checks a PDF figure against this hash. (My call, after the builder check.)

Ingest sets `extract_images` and `include_image_bytes`. Each picture becomes a figure of kind `figure`. Its `chunk_key` is the chunk whose `start_char`..`end_char` holds the picture's `text_offset`. Picture types the classifier marks as `logo` or `signature` are skipped: they add noise and no answers.

### 7. Search (s15)

On the legacy path, `db_query` embeds the query once. After the text search it scans `figure_embeddings` with the same vector into its own top-K, then joins the figure rows and their documents' `source_rel`.

- New argument `figure_limit`, default 3, maximum 10. `0` turns the figures list off.
- The response gains `figures`: `figure_key`, `parent_key`, `kind`, `page_no`, `class_name`, `caption`, `ocr_text` (first 500 characters), `chunk_key`, `source_rel` and `score`. It also gains `figure_count`.
- Hybrid mode re-scores passages only. Figures are ranked by vector alone.
- A database without the collections returns `figures: []`.

### 8. Fetching a picture: `db_figure` (s15 for files, s16 for PDF figures)

`db_query` never carries images. Its `figures` list is text, and each entry has a `figure_key`. A new read-only MCP tool, `db_figure(db, figure_key)`, returns that one picture as a `ContentBlock::image` after a short text block naming the figure. The agent pays for a picture only when it asks for one. (Owner pick, hub choice c-mxt3yljx. It replaces "attach up to 3 on every search", which would have put pictures into every text question's context.) `db_figure` is an `Agent`-tier command, like `db_get`.

- **A `file` figure.** Read `documents.source_path`, check its SHA-256 against `image_sha256`, scale to 1,024 px on the long side, and encode as JPEG.
- **A PDF `figure`.** Ask the extractor for the region: a new RPC `RenderRegion(file_path, page_no, bbox, max_side)` returns PNG bytes (s16).
- **Which folders may be read.** A new repeatable flag `--mcp-attach-root` names them. It defaults to the `--mcp-ingest-root` folders. On VM 180 it is `/srv/hades-ingest`. A database ingested from somewhere else gets its figures listed, but `db_figure` refuses them until its folder is named. (My call, after the builder check: reading only from the ingest roots would have refused every database ingested with the CLI.)
- **Network agents see `source_rel`, never the absolute `source_path`.**
- **Refusals** come back as a typed error naming the reason, never as a wrong picture:
  - `outside_attach_root`: the source path does not resolve under an attach root.
  - `changed`: for a `file`, the image hash differs. For a PDF `figure`, the file's `content_hash` differs.
  - `unavailable`: the extractor could not render the region.
  - `missing`: the file is gone.
  - `too_large`: the scaled image would still pass the 2 MiB response cap.

### 9. Managed databases

The managed path validates every row it reads against a stored plan, and its ingest is strict about fields (`profiled_storage.rs:58-66`). g6 leaves it unchanged: images ingest there as they do today, and `db_query` returns `figures: []` with `figures_state: "unsupported_profile"`. MCP-created databases use the legacy path (s14 reported `legacy_unverified`), so every g6 check runs on that path. Figures for managed databases would be a later step.

## Checks

- **s15.**
  - Unit tests: the embedder accepts an image-only input and refuses a non-image. The client refuses a text-only backend by name. An image file with no text is stored with one figure, and re-ingest replaces it. `db_query` returns `figures` with `figure_limit` honored. `db_figure` refuses a source outside the attach roots, a changed file and a missing file, each by name.
  - On VM 180: re-ingest the s14 folder into a fresh database. The lake photo is stored. "a photograph of a lake" puts it first in `figures`. Card peak stays under 16,380 MiB.
- **s16.**
  - Unit tests on fixture JSON for the new `ImageRef` fields and the passage link.
  - On VM 180: Figure 4 of the Tapered PDF and the agent diagram in 2607.08716 are stored as figures linked to their passages.
- **s17.**
  - The question set gains figure questions scored on the `figures` list. q20 becomes scored, and the PDF figures get questions.
  - Pass: every figure question finds its figure in the top 3 figures, and the text questions still score 18 of 19.
  - A Sonnet session over MCP answers the figure questions and names the figure it used.

## Left to the builder

- The JPEG quality and the exact scaling filter.
- What the CLI shows for figures (`hades db query` prints the list. A CLI `db figure` that writes the image to a file is optional).
- The error code `db_figure` uses when the extractor is down or busy.
- Whether the s16 skip list holds more classes than `logo` and `signature`, from what the 12-file set shows.
- How `RenderRegion` renders: docling.rs page rendering, or the PDF library it links.
- Pictures in DOCX and PPTX come out of docling.rs the same way. They are included if the mapping is generic, and need no page or bbox.

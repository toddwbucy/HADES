# Rust extractor service (docling.rs)

Status: built as `crates/hades-extractor`. The text below is the design. Plan step s8 under goal g3. Date: 2026-12-14.

## Intent

HADES extracts documents through a Python gRPC service that wraps Python
Docling 2.126.0. This design replaces it with `hades-extractor`, a Rust
service that links docling.rs, the official Rust port of Docling. The new
service serves the same gRPC contract on the same Unix socket, so the HADES
client does not change.

Why:

- Speed. On VM 180, docling.rs extracted our papers 2 to 60 times faster at
  the same quality. Tapered with formulas took 28 s against 1,741 s.
- OCR that works. HADES's Python install has no OCR engine, so OCR silently
  read nothing. docling.rs ships its own OCR models.
- One language. The rest of HADES is Rust. Python stays only for the GPU
  embedder and trainer.
- Footprint. The Python extractor peaked at 7.9 GB. docling.rs peaks at
  1.5 to 7 GB, depending on the features in use.

Evidence: the hub report "Rust Docling against Python Docling, and 32k context
on the RTX 2000 Ada" (2026-12-14), and the s7 measurements on VM 180.

## Goals

1. `hades-extractor` serves `persephone.extraction` (`Extract`, `Capabilities`)
   on the existing socket. Every field the client reads keeps its meaning.
2. These defaults, approved on the hub (q-mxnojrnn):
   - OCR on (ppocr), with picture OCR.
   - Formula enrichment and picture classification on, using the INT8 models.
   - Forced full-page OCR for a PDF that HADES detects as scanned.
3. It runs on the CPU only.
4. It keeps the Python service's safety behaviour:
   - It fails closed.
   - It refuses a per-request OCR mismatch.
   - Archives are bounded.
   - It drains on shutdown.
   - It unloads its models when idle.
   - It only removes an old socket if the file is a socket.
   - It sets the socket to mode 0770, or aborts.

## Non-goals

- No new document extensions. `DOCUMENT_EXTENSIONS` and the Capabilities lists
  stay as they are today. Giving images their own graph nodes and image
  vectors is goal g6.
- No removal of the Python service. That is step s9, after this one lands.
- No re-extraction of documents already ingested. Ingest is incremental by
  content hash. VM 180 starts with an empty database, so nothing is mixed.
- No GPU support. See Constraints.

## Anti-goals

These make the work a failure even if it runs:

- A silent fallback, such as returning text from a weaker path after docling.rs
  fails, or truncating a document.
- Any use of the RTX 2000 Ada. Jina v4 at 32k leaves about 550 MiB free on the
  card (measured on 2026-12-14). An extractor on the GPU would take that
  memory and break the 32k ceiling.
- A change the client can see: the request or response fields, the
  socket path, the message size limits, or the error codes.

## Constraints

- **Contract.** It is defined in `proto/persephone/extraction/extraction.proto`.
  The client reads:
  - `full_text`, which is chunked and embedded.
  - `metadata`, stored as `extractor_metadata`.
    `extractor == "pymupdf_fallback"` is rejected.
  - `source_type`. `CODE` is rejected on the profiled path.
  - `reading_document_json`, which must have `format == "docling-blocks-v1"`,
    a `blocks` array, and be at most 4 MiB.
  - From Capabilities: `reading_extensions` and `features`.
  - `health_check`, which calls Capabilities with a 5 s timeout.
- **Inputs.** A request carries a file path (legacy ingest) or up to 8 MiB of
  bytes (profiled ingest and reading upload). The message limit is 16 MiB each
  way.
- **Dependency.** The `docling` crate at `=2.100.1`, MIT licensed, the version
  measured on VM 180. Its sibling crates pin each other at the same version.
  It uses edition 2021 with MSRV 1.92, which is compatible with our 1.98.1
  toolchain.
- **ONNX Runtime.** The default `ort` feature downloads and statically links
  ONNX Runtime at build time. That needs network access at build and glibc
  2.38 or later. Fedora 45 and the CI runners meet that.
- **Models.** About 1.5 GB of ONNX models, located by `DOCLING_RS_MODELS_DIR`.
  They are release assets, checked against the release's `SHA256SUMS`.
- **Workspace rules.** Every dependency version lives in the root `Cargo.toml`.
  `thiserror` in libraries, `anyhow` in binaries. `tracing` for logs.
  A `CHANGELOG.md` entry in the same PR.

## Approaches

Three were considered. The owner picked A on the hub (c-mxnp6ity).

- **A. A new Rust gRPC service linking docling.rs (picked).** It serves the
  existing stubs from `hades-proto` on the same socket. Python leaves the
  extraction path. It is the most code, because the routing, the archive
  path, the reading-view builder and the lifecycle are ported to Rust.
- **B. A gRPC shim in front of `docling-rs serve`.** Concurrency, readiness and
  idle unload come free. But it needs two services and a loopback TCP port,
  which conflicts with the socket-only layout of goal g5. The shim would still
  own the archive path and the reading view.
- **C. Keep the Python server and swap its backend.** It is the least change,
  but Python stays in the path. The CLI route reloads the models for every
  file. The PyPI route's compatibility with our `docling_core` calls is
  unverified.

## Design

### Crate and binary

- A new workspace member, `crates/hades-extractor`, builds the binary
  `hades-extractor`.
- It depends on `hades-proto` for the server stubs, which `build_server(true)`
  already generates, and on `docling`, `tonic` and `tokio`.
- It does not depend on `hades-core`. The service needs none of the database
  or pipeline code, and a smaller crate builds faster.
- Conversion sits behind a small `Converter` trait. Production uses docling.rs.
  Tests use a fake, so contract tests run without the models.

### Formats

`DOCUMENT_EXTENSIONS` in `crates/hades-core/src/ingest_routing.rs` already
sends Office files, HTML, CSV, AsciiDoc, VTT, JSON, XML, email, EPUB, images,
audio and video to the extractor, not only PDF, text and LaTeX. The rule for
s8 is parity:

- **Every format the Python service converts today keeps converting,** except
  docling JSON, which is read as text (below). The gate is
  `services/tests/test_docling_formats.py`, ported to Rust: docx, pptx, xlsx,
  html, md, txt, csv, adoc and vtt, each through gRPC, each with non-empty
  `full_text` that contains the fixture sentence.
- **`.json` is read as text, never parsed by docling.rs** (security fix F1).
  docling.rs's docling-JSON backend reads every file a picture's `image.uri`
  names, absolute or relative to the JSON, and ignores `fetch_images(false)`;
  picture OCR then puts that file's text into `full_text`. So a caller's JSON
  could read any file the service user can, past the MCP ingest roots, and a
  `uri` naming a FIFO or `/dev/zero` was read without bound.
  - A `.json` takes the passthrough read (routing rule 3), with its size cap.
    A DoclingDocument, a notebook or a Box Note saved as `.json` therefore
    ingests as its raw JSON text, not as structure. Python converted docling
    JSON into structure; that is the one parity loss. `DOCUMENT_EXTENSIONS`
    and the Capabilities lists keep `.json`.
  - `.json` stays in `reading_extensions`, so when the reading view is asked
    for, the service builds it itself: the same `docling-blocks-v1` schema
    with one block, `kind` `code` and `language` `json`, holding the text, under
    the same 4 MiB cap. hades-core marks a source without a reading view
    failed.
  - JSON that still reaches docling.rs, with no extension or one docling.rs
    does not know, is detected from its bytes. The service refuses any input
    whose docling.rs format is `JsonDocling`, by the format
    `SourceDocument::from_file` resolves, with INTERNAL "Docling extraction
    failed: Unsupported format: docling JSON input is not accepted". It also
    restricts docling.rs to every other format, so nothing inside a
    conversion reaches that backend.
  - `.ipynb` and `.boxnote` still convert, because their backends read only
    the file's own bytes.
- **docling.rs output may differ from Python's in wording and layout.**
  That is not a contract change. The contract is the fields and their
  meaning, not byte-identical Markdown.
- **Images** convert through docling.rs's image pipeline with OCR, so a
  picture with text now returns that text. Python returned nothing, because
  it had no OCR engine.
- **Audio and video** fail closed, as they do today. The binary is built
  without docling.rs's ASR and video features, so there are no ASR models
  and no ffmpeg. The request returns an error naming the format.
- **No network access.** Remote image fetching (`fetch-images`), URL sources
  (`fetch-url`) and any other outbound fetch are compiled out or disabled.
  The service reads only the file it was given. The unit adds
  `RestrictAddressFamilies=AF_UNIX` and `IPAddressDeny=any` so a mistake
  cannot reach the network either.

### Routing, by file extension

1. **PDF.**
   - Run scanned-PDF detection (below).
   - A scanned PDF converts with full-page OCR. Any other PDF converts with OCR
     mode `auto`.
2. **`md`, `markdown`, `txt`, `text`, `tex`.** Convert with docling.rs. Today
   these go through Python Docling too.
3. **`rst`, the code extensions Capabilities lists today** (`py`, `rs`, `cu`
   and the rest), **and `json`.** Read as UTF-8 with replacement, passed
   through as `full_text`. Same as the Python `_extract_text`. `json` is here
   so docling.rs never parses it (Formats, above).
4. **`gz`, `tgz`, `tar.gz`.**
   - A METS-GBS archive (hOCR and TIFF page pairs) goes to docling.rs, which
     reads that format itself.
   - Anything else takes the LaTeX archive path, which unpacks the archive
     with bounds and converts its main `.tex` with docling.rs. docling.rs
     refuses an arXiv archive directly (tested on VM 180), but it converts the
     unpacked `paper.tex` in 0.35 s with headings, prose and formulas.
5. **Any other extension.** Try docling.rs, as the Python service does today.
   It fails closed.

### LaTeX archive path

- The limits are ported from `services/extraction/latex_backend.py`, with the
  same values:
  - 500 members
  - 200 MiB expanded
  - 1 MiB for each extended header
  - 4 MiB of metadata
  - 200 MiB of source
- Members with unsafe paths are skipped, as Python skipped them: absolute
  paths and `..` components. The rest of the archive still converts. Each
  skip logs a warning without the member's name, which is caller data.
- Links and special files are never created or followed.
- It unpacks into a private (0700) temporary directory, which is removed on
  every exit path.
- The main file is the `.tex` file that contains `\documentclass`. If there
  is more than one, the builder chooses a deterministic tie-break and states
  it in a code comment.
- A plain `.gz` holding one `.tex` file is decompressed under the same source
  limit, then converted.
- The Python regex LaTeX parser is not ported. docling.rs's LaTeX backend
  replaces it.

### Scanned-PDF detection

- A page is scanned when both hold:
  - One raster image covers at least 90% of the page area.
  - Every text-showing operator on the page uses render mode 3 (invisible),
    or the page has no text.
- A PDF is scanned when more than half of its pages are scanned.
- The detector reads the PDF structure only. It never renders a page.
- Acceptance:
  - `Latour_Mixing.pdf` is detected as scanned.
  - The six born-digital test papers are not.
- The builder chooses the implementation: the `docling-pdf` crate's own
  parser, if it exposes images and text render modes, or else `lopdf`.

### Conversion options

- **Defaults:**
  - OCR engine ppocr, language `en`.
  - Picture OCR on.
  - Formula enrichment and picture classes on.
  - INT8 models.
  - Table structure on.
- **`full_text`** is the Markdown export with picture text included, as
  docling.rs's `--traverse-pictures` renders it. Text found inside figures is
  then searchable until goal g6 gives figures their own nodes.
- **Tables:** `content` is the table's Markdown export, plus `caption` and
  `index`.
- **Equations:** each formula item gives `latex` (filled when formula
  enrichment is on), `text`, `index`, and `is_inline = false`.
- **Images:** each picture gives `path` (its `uri`, which may be empty),
  `caption` and `index`.

### Metadata

These keys are written to `metadata`:

| Key | Value |
|---|---|
| `source` | the path |
| `format` | the extension |
| `extractor` | `docling-rs` |
| `docling_rs_version` | the version string |
| `ocr` | `true` or `false` |
| `ocr_mode` | `auto` or `full_page` |
| `scanned` | `true` or `false` |
| `picture_ocr` | `true` or `false` |
| `formula_enrichment` | `true` or `false` |
| `conversion_status` | `success` |
| `num_pages` | the page count |

`docling_version` and `docling_core_version` go away. No client code reads them.

### Reading view (`reading_document_json`)

- The `docling-blocks-v1` shape stays as `docling_backend.py:reading_document`
  builds it today:
  - Each block has `id`, `kind`, `level`, `text`, and `locations` (page and
    box).
  - Tables add `caption`, Markdown `text` and `rows`.
  - Pictures add `caption`, and `image_available = false`.
  - `warnings` is deduplicated, in order.
  - `page_count` is the page count.
- It is built by walking the document tree in reading order, which is the
  equivalent of `iterate_items`, with the same levels.
- The result must stay within 4 MiB. Over that, the service returns an error
  rather than a truncated view. The cap is checked as each block is added, so
  the walk stops at the block that passes it.
- docling's tree gives each node one parent. A node reached a second time,
  through any parent, is a schema error, so a shared node cannot make the walk
  exponential (security fix F2).

### Capabilities

- **`supported_extensions` and `reading_extensions`** are pinned lists, equal
  to what the Python service reports today:
  - `reading_extensions` is Docling 2.126.0's registry plus `.markdown`.
  - `supported_extensions` adds the archive, text and code extensions to that.
  - The test that pins `DOCUMENT_EXTENSIONS` moves to Rust and checks against
    these lists. A pinned list means changing the extractor does not change
    what HADES accepts.
- **`features`:** `tables`, `equations`, `images`, `ocr`, `latex`,
  `docling-fail-closed`, `formula-enrichment:<bool>`, `picture-ocr:<bool>`,
  and `extractor:docling-rs`.
- **`gpu_available`:** `false`.

### Configuration

All settings are environment variables, read from `/etc/hades/extractor.conf`
for the system unit, or from the user unit's environment.

| Variable | Default | Meaning |
|---|---|---|
| `HADES_EXTRACTOR_SOCKET` | `/run/hades/extractor.sock` | listen path |
| `HADES_EXTRACTOR_OCR` | `true` | OCR on or off |
| `HADES_EXTRACTOR_PICTURE_OCR` | `true` | picture OCR |
| `HADES_EXTRACTOR_FORMULA_ENRICHMENT` | `true` | formula LaTeX |
| `HADES_EXTRACTOR_IDLE_TIMEOUT` | `900` | seconds before models unload, `0` never |
| `HADES_EXTRACTOR_WORKERS` | `3` | conversions at once, measured on VM 180 (see "Memory budget") |
| `HADES_EXTRACTOR_MAX_PAGES` | `2000` | a PDF over this many pages is refused before conversion, `0` no cap |
| `DOCLING_RS_MODELS_DIR` | none, required | model directory |

- The service refuses to start if:
  - `HADES_EXTRACTOR_DEVICE` is set to anything but `cpu`.
  - `HADES_EXTRACTOR_FALLBACK` is set at all. This is a hard error today.
  - The models directory is missing, or a required model is absent.
  - A numeric setting does not parse, `HADES_EXTRACTOR_MAX_PAGES` included
    (`2k`, `-1`, empty). Exit 2, with the setting named.
  - Library stderr cannot be diverted to `/dev/null`. docling.rs and ONNX
    Runtime write document content to stderr, which is the journal. Exit 2.
- A request whose `use_ocr` differs from the service's OCR setting is refused,
  as it is today.

### Concurrency and lifecycle

- docling.rs's converter is synchronous. Each conversion runs in
  `spawn_blocking`, under a semaphore of `HADES_EXTRACTOR_WORKERS`.
- A request is never cancelled midway. Work already admitted runs to the end
  even when the client goes away, matching `_wait_owned`.
- A PDF over `HADES_EXTRACTOR_MAX_PAGES` is refused with `INVALID_ARGUMENT`
  before it reaches a converter or the scanned-page check, so the no-cancel
  rule never holds a worker on it (s18). Every other failure past admission is
  `INTERNAL`.
- At most 4 requests per worker are admitted at once, queued and running
  together, passthrough files included. Each holds its decoded message until
  it ends. A request over the cap gets `RESOURCE_EXHAUSTED` before any work
  starts.
- On SIGTERM or SIGINT:
  1. New requests get `UNAVAILABLE`.
  2. Admitted work drains.
  3. The models unload.
  4. The socket file is removed.
- Idle unload drops the converter after the idle timeout. The next request
  loads it again.
- **Socket:**
  - The service creates the socket's parent directory.
  - An existing path is removed only if it is a socket.
  - The socket is set to 0770, or startup aborts.

### Models

- A provisioning script, `scripts/install/fetch_docling_models.sh`, fetches the
  `models-v1` release assets the defaults need into a target directory.
- **The checksums are pinned in the repo,** in
  `scripts/install/docling-models.sha256`. They are the exact files VM 180
  measured with on 2026-12-14. upstream's `models-v1` is a rolling release, so
  its own `SHA256SUMS` only proves a file matches today's release. The script
  refuses any file whose hash is not in the pinned list. If upstream replaces
  an asset, the fetch fails, and moving to the new asset is a deliberate,
  re-measured change.
- The assets:
  - layout
  - TableFormer
  - OCR det and rec
  - picture classifier
  - CodeFormula INT8 decoder, vision and embed
  - tokenizer
- The script is idempotent and never runs at build time.
- It replaces `HF_HOME` in the extractor unit.
- docling.rs looks for `.models/` in the current directory before
  `DOCLING_RS_MODELS_DIR`. So the service resolves its relative configured
  paths, then moves to `/` before it loads anything. A start directory that
  holds a `.models/` cannot replace the pinned set.

### Memory budget on VM 180

VM 180 has 64 GiB of RAM. The extractor's share is 16 GiB:

| Process | Budget |
|---|---|
| ArangoDB | about 24 GiB, most of it RocksDB block cache |
| Embedder host process | about 8 GiB |
| Extractor | 16 GiB, `MemoryMax=16G` in the unit |
| Daemon, MCP endpoint, OS, page cache | the rest |

- Measured peaks for one conversion, each on a fresh process with ONNX
  Runtime's CPU arena on: 1.5 GB for text-layer PDFs, about 6 GB with formula
  enrichment, about 7 GB with full-page OCR. With the arena off, as the
  service runs, the full-page OCR paper peaked at about 3.3 GiB.
- Each worker loads its own model set. A docling.rs `WarmPipeline` runs one
  conversion at a time, so workers sharing one would not convert in
  parallel. At the measured rate each worker adds about 3.4 GiB.
- The default worker count is the largest that keeps the measured peak under
  12 GiB, leaving 4 GiB of margin under `MemoryMax`. The builder measures it
  on VM 180 with the acceptance corpus and records it. If one worker is all
  that fits, the default is 1.
- Measured on 2026-12-14: the default is 3. Two passes over the corpus peaked
  at 3.8 GiB with 1 worker, 6.6 GiB with 2, and 10.2 GiB with 3 serving three
  clients. That holds only with ONNX Runtime's CPU arena off. With it on, one
  worker kept 15 GiB after two passes. See
  `docs/archive/evidence/rust-extractor-acceptance-2026-12-14.json`.
- **The arena costs speed.** With the arena off, each conversion is about
  45% slower, with identical output: the same recall and token counts on
  every file. One worker took 387 s and 362 s per pass, against 259 s with
  the arena on. More workers recover the throughput within the budget. Do
  not turn the arena back on for speed without measuring memory over
  several passes. One pass looks fine; the growth shows after it.

### Unit

- `services/systemd/hades-extractor.service` runs the binary instead of
  Python.
- It keeps `User=hades`, `UMask=0007`, `PrivateTmp`, `ProtectSystem=strict`
  and `ProtectHome=read-only`, because the service reads callers' files by
  path.
- It lists the models directory in `ReadOnlyPaths`, prefixed with `-`. A
  missing directory then reaches the binary's named error, not systemd's
  226/NAMESPACE.
- `TimeoutStopSec=600`, because a drain waits for admitted conversions and
  one took 161 s.
- `RestartPreventExitStatus=2`: a configuration error exits 2, and a restart
  cannot fix it.
- `CacheDirectory=hades-extractor` with `DOCLING_RS_GRAPH_CACHE_DIR`, because
  docling.rs caches optimized graphs under `$HOME/.cache` by default, and
  `HOME` is read-only under `ProtectSystem=strict`.
- Each upload goes to a 0700 directory made for that request, under the
  unit's private `/tmp`. systemd-tmpfiles ages `/tmp` contents, so no
  directory made at startup is relied on.
- Deploying the unit on VM 180 belongs to goal g5, step s13.

## Tests

- **Service-free:**
  - routing by extension
  - archive limits (ported from `test_latex_limits.py`)
  - unsafe archive paths
  - main-`.tex` selection
  - scanned detection, on small generated PDFs
  - the reading-view builder, on a fixture DoclingDocument
  - the metadata keys
  - the config refusals
  - the OCR-mismatch refusal
  - the drain and cancel semantics
- **Contract:**
  - An in-process tonic client against the server with the fake `Converter`.
  - Every field the HADES client reads is asserted.
  - `crates/hades-core/tests/extraction_client.rs` passes against it.
- **With models, opt in:** `HADES_TEST_DOCLING_MODELS=<dir>`. Not in CI, because
  the models are about 1.5 GB.
- **Acceptance on VM 180**, through the gRPC socket with real models. A script,
  `scripts/tests/extractor_acceptance.py`, takes the corpus directory as an
  argument and writes its record to `docs/archive/evidence/`. The corpus is not
  committed, because two of the papers are copyrighted. It lives on VM 180
  with the s7 runs:
  - **PDFs:** `Tapered_Language_Models_2606.23670v1.pdf`,
    `Geometric_Signatures_of_Reasoning_2607.01571v1.pdf`, `2607.08716v1.pdf`,
    `2608.17528v1.pdf`, `2611.06500v1.pdf`, `Latour_Mixing.pdf` (scanned) and
    `BourdieuTechandTech.pdf`.
  - **Images:** `chart-tapered-p9.png`, `diagram-agent.png`,
    `page-render-tapered-p2.png` and `photo-lake.jpg`.
  - **Archive:** the arXiv source of 2606.23670v1, `tapered.tar.gz`.

#### Acceptance gates

**Text recall.** Tokens are lowercase `[a-z0-9]+` runs of 2 or more
characters, counted as a multiset. Recall is the share of the `pdftotext`
tokens of the same PDF that appear in `full_text`. Each paper must reach its
s7 value minus 0.005:

| PDF | s7 recall |
|---|---|
| 2607.08716v1 | 0.997 |
| 2608.17528v1 | 0.954 |
| 2611.06500v1 | 0.851 |
| BourdieuTechandTech | 0.961 |
| Geometric_Signatures | 0.948 |
| Latour_Mixing | 0.884 (full-page OCR) |
| Tapered_Language_Models | 0.975 |

The s7 values are docling.rs 2.100.1 with the INT8 models and OCR off, except
Latour, which used full-page OCR. The new defaults add OCR text, so recall can
only rise.

**Glued words.** The vocabulary is the set of `pdftotext` tokens of the same
PDF. A glued word is a token of 5 or more characters that is not in the
vocabulary but splits into two vocabulary words. On Latour, the service's
output must have at most 10% of the glued words that a text-layer-only
conversion (`--no-ocr`) has in the same run. In s7 that was 30 against 388.

**Scanned detection.** Latour is `scanned=true`. The other six are
`scanned=false`.

**Images.**
- The diagram's `full_text` contains "Memory Agent" and "Should trigger?".
- The chart's contains "Relative Layer Depth".
- The photo returns success, with empty or near-empty text.

**Archive.** The Tapered source archive returns `full_text` that contains the
paper's title and at least one formula.

**Formats.** The ported format tests pass.
- `cargo fmt`, `clippy -D warnings`, and the workspace tests stay green.

## Left to the builder

- Crate internals and module layout.
- The scanned-detection implementation (`docling-pdf` or `lopdf`).
- The tie-break when an archive has several main `.tex` files.
- The default worker count on VM 180's 12 vCPUs. Answered: 3, measured on
  2026-12-14. See "Memory budget on VM 180".
- Where the user-level unit and the models directory live for a user-level
  deployment. Follow the embedder's pattern in `deploy/systemd/`.

## Also in this change

- CLAUDE.md's "Ingest paths" section says the extraction service accepts only
  `md`, `markdown`, `txt`, `text`, `rst`, `pdf`, `tex` and `gz`. That has been
  out of date since `DOCUMENT_EXTENSIONS` grew. Correct it in the same PR.

## Calls made by the planner

These were settled without the owner, after the builder check. Check them
while reading:

1. **Format parity.** Every format Python converts today keeps converting.
   docling.rs wording may differ. Audio and video keep failing closed.
2. **No network.** The service makes no outbound fetches, enforced at build
   and in the unit.
3. **Pinned model checksums.** The model files are pinned to the ones VM 180
   measured with, not to upstream's rolling release.
4. **Memory budget.** The extractor gets 16 GiB of VM 180's 64 GiB. The worker
   count is measured against a 12 GiB peak.
5. **Acceptance gates.** The s7 recall per paper minus 0.005. A relative
   glued-word gate on Latour. Named strings in the images.

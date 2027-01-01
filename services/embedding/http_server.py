"""Persephone Embedding Service — OpenAI-compatible HTTP server.

Wraps `JinaV4Embedder` behind a FastAPI app exposing the OpenAI
`/v1/embeddings` and `/v1/models` endpoints. Replaces the prior gRPC
server (`server.py`) — same inference layer, different transport.

Listens on TCP `127.0.0.1:8000` by default. HADES's embedding client
already speaks OpenAI shape (post-refactor), so configuration is just a
matter of pointing it at this service's URL.

The `task` field on the request body is a HADES/Jina vendor extension:
it routes to the right LoRA adapter (`retrieval.query`,
`retrieval.passage`, `text-matching`, `code`). OpenAI clients that
don't send it default to `retrieval.passage`.

Usage:
    python -m embedding.http_server
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
import warnings
from contextlib import asynccontextmanager
from typing import Any, Optional, Union

# Offline unless the operator says otherwise (#331). Jina's own code loads more
# files by itself, which `local_files_only` on our calls does not reach, and
# huggingface_hub reads these once, when it is first imported. Only when this
# file is the program: verified_server imports from it and must keep refusing to
# start when its operator has not set them.
if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import uvicorn
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field

from .config import EmbeddingConfig
from .jina_v4 import (
    EMBEDDING_DIM, MAX_TOKENS, SUPPORTED_TASKS, JinaV4Embedder,
    InputTooLargeError, BackendOutOfMemoryError,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request / response models (OpenAI-compatible shapes)
# ---------------------------------------------------------------------------


class EmbedRequest(BaseModel):
    """OpenAI-compatible request body for `POST /v1/embeddings`.

    `task` and `batch_size` are non-standard vendor extensions used by
    Jina V4 (LoRA adapter routing) and HADES (server-side batching hint).
    Engines that don't recognize them ignore them.
    """

    model: str
    input: Union[str, list[str]]
    encoding_format: str = "float"
    images: Optional[list[str]] = Field(
        default=None,
        description=(
            "PE-API multimodal inputs: base64 image bytes, one per input. "
            "`input[i]` must be empty when `images[i]` is given, because an "
            "image is embedded alone. Text paired with an image is refused "
            "rather than silently dropped."
        ),
    )
    # Vendor extensions
    task: Optional[str] = Field(
        default="retrieval.passage",
        description="Jina V4 LoRA adapter selector",
    )
    batch_size: Optional[int] = Field(
        default=None,
        description="Server-side batch size override",
    )
    late_chunk: Optional["LateChunkSpec"] = Field(
        default=None,
        description=(
            "Enable late chunking. Each input is encoded in ONE pass and then "
            "pooled per chunk, so every chunk vector is conditioned on the "
            "surrounding document. Returns N vectors per input rather than 1."
        ),
    )


class LateChunkSpec(BaseModel):
    """Late-chunking parameters.

    Pooling happens server-side on purpose. Token-level embeddings are
    seq_len x 2048, so a 15,000-token document is roughly 120 MB in float32
    before pooling, which cannot sensibly cross the wire as JSON. Sending the
    text and receiving pooled chunk vectors keeps the response small and puts
    the arithmetic next to the model that produced the tokens.
    """

    chunk_size_tokens: int = Field(default=500, gt=0)
    overlap_tokens: int = Field(default=200, ge=0)
    boundaries: Optional[list[tuple[int, int]]] = Field(
        default=None,
        description=(
            "Character ranges over the input to pool at, e.g. AST definition "
            "spans or document sections. Keeps chunks aligned to meaningful "
            "units instead of arbitrary token windows. Omit for uniform "
            "windows of chunk_size_tokens."
        ),
    )


class EmbedItem(BaseModel):
    object: str = "embedding"
    embedding: list[float]
    index: int
    # Late chunking only. `index` stays the input's position so OpenAI-shaped
    # clients keep working; these say which chunk of that input this is and
    # which token range it covers.
    chunk_index: Optional[int] = None
    token_start: Optional[int] = None
    token_end: Optional[int] = None
    # Character range over the original input. Callers need this to intersect
    # a chunk with symbol spans; token indices cannot express that.
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0


class EmbedResponse(BaseModel):
    object: str = "list"
    data: list[EmbedItem]
    model: str
    usage: Usage


class ModelInfo(BaseModel):
    """Single entry in `/v1/models` response.

    The OpenAI-standard fields are `id`, `object`, `created`, `owned_by`.
    `dimension`, `max_seq_length`, `supported_tasks`, `device` and `profile`
    are vendor extensions HADES surfaces so clients can discover model
    capabilities in one round-trip.

    `max_seq_length` is the load profile's measured ceiling, not the model's
    architectural maximum. The same weights served 11,900 tokens on a 16 GiB
    card and 32,768 on a 48 GiB one before #208, so a client that wants to know what fits has to ask
    the running service rather than read the model card. `profile` and `device`
    say which card answered, so a switch between cards is visible in a log
    rather than inferred from the ceiling changing.
    """

    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "hades"
    # Vendor extensions
    dimension: int = EMBEDDING_DIM
    max_seq_length: int = MAX_TOKENS
    supported_tasks: list[str] = Field(default_factory=lambda: list(SUPPORTED_TASKS))
    device: str = ""
    # The card as the driver numbers it, not as this process sees it.
    # CUDA_VISIBLE_DEVICES renumbers from zero, so a profile pinned to the
    # second A6000 reports device "cuda:0", and an operator reading that in a
    # log concludes the job is on GPU 0. Both are reported so neither has to be
    # inferred.
    physical_device: str = ""
    profile: str = ""
    # What this backend embeds. "image" is served since s15 / g6: a figure is
    # an image file, embedded alone and never paired with caption text.
    modalities: list[str] = Field(default_factory=lambda: ["text", "image"])


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


# ---------------------------------------------------------------------------
# Shared application state
# ---------------------------------------------------------------------------


class AppState:
    """State held across requests: the embedder, request bookkeeping,
    and the idle-monitor task."""

    def __init__(self, config: EmbeddingConfig, *, embedder=None) -> None:
        """Own either the default backend or an explicitly supplied internal provider."""
        self.config = config
        # Eager construction; the underlying model loads lazily on first embed.
        self.embedder = embedder if embedder is not None else JinaV4Embedder(
            model_name=config.model_name,
            device=config.device,
            use_fp16=config.use_fp16,
            batch_size=config.batch_size,
        )
        self.last_request_time = time.time()
        self.active_requests = 0
        self._operations: set[asyncio.Task] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._closing = False
        self._close_task: asyncio.Task | None = None
        self._idle_monitor_task: Optional[asyncio.Task[None]] = None

    @staticmethod
    async def _wait_owned(operation):
        """Drain admitted work before propagating repeated caller cancellation."""
        interrupted = False
        while not operation.done():
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                interrupted = True
            except BaseException:
                break
        if interrupted:
            if not operation.cancelled():
                operation.exception()
            raise asyncio.CancelledError
        return operation.result()

    async def run_work(self, function):
        """Own executor work independently of the HTTP request task."""
        if self._closing:
            raise PEError(503, "PE_SERVICE_CLOSING", "Embedding service is closing")
        self.active_requests += 1
        self._idle.clear()
        operation = asyncio.create_task(self._run_work(function))
        self._operations.add(operation)
        operation.add_done_callback(self._operations.discard)
        return await self._wait_owned(operation)

    async def _run_work(self, function):
        try:
            return await asyncio.get_running_loop().run_in_executor(None, function)
        finally:
            self.active_requests -= 1
            self.last_request_time = time.time()
            if self.active_requests == 0:
                self._idle.set()

    def unload_model(self):
        """Allow idle/shutdown cleanup only after all admitted workers drain."""
        if self.active_requests:
            raise RuntimeError("cannot unload model while embedding workers are active")
        if self.embedder.is_loaded:
            self.embedder.unload()

    async def close(self):
        """Reject new inference and drain workers; threads are not preemptible."""
        self._closing = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._drain_and_unload())
        await self._wait_owned(self._close_task)

    async def _drain_and_unload(self):
        await self.stop_idle_monitor()
        await self._idle.wait()
        self.unload_model()

    async def start_idle_monitor(self) -> None:
        if self.config.idle_timeout_seconds > 0:
            self._idle_monitor_task = asyncio.create_task(
                self._idle_monitor(), name="embedder-idle-monitor"
            )

    async def stop_idle_monitor(self) -> None:
        if self._idle_monitor_task is not None:
            self._idle_monitor_task.cancel()
            try:
                await self._idle_monitor_task
            except asyncio.CancelledError:
                pass

    async def _idle_monitor(self) -> None:
        """Unload the model from VRAM after the configured idle window.

        Mirrors the behavior of the prior gRPC server: poll on a bounded
        cadence, only unload when no requests are in flight, only when the
        model is actually loaded, and only when the last request is older
        than the threshold.
        """
        poll_interval = min(60, max(1, int(self.config.idle_timeout_seconds)))
        while True:
            await asyncio.sleep(poll_interval)
            if (
                self.active_requests == 0
                and self.embedder.is_loaded
                and (time.time() - self.last_request_time)
                > self.config.idle_timeout_seconds
            ):
                logger.info(
                    "Embedder idle for %.0fs — unloading model to free GPU memory",
                    self.config.idle_timeout_seconds,
                )
                self.unload_model()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: build state, run, tear down cleanly."""
    config = EmbeddingConfig.from_env()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    state = AppState(config)
    app.state.app_state = state
    await state.start_idle_monitor()
    logger.info(
        "Embedding service ready (model=%s, device=%s, idle_timeout=%.0fs, listen=%s:%d)",
        config.model_name,
        config.device,
        config.idle_timeout_seconds,
        config.host,
        config.port,
    )
    try:
        yield
    finally:
        logger.info("Shutting down embedding service")
        await state.close()
        logger.info("Embedding service stopped")


app = FastAPI(
    title="HADES Persephone Embedding Service",
    description="OpenAI-compatible /v1/embeddings server backed by Jina V4",
    version="0.3.0",
    lifespan=lifespan,
)


class PEError(HTTPException):
    """An intentional, public-safe PE-API failure."""

    def __init__(self, status, code, message, param=None, **fields):
        super().__init__(status_code=status, detail=message)
        self.code = code
        self.param = param
        self.fields = fields


def error_response(status, message, code=None, param=None, headers=None, fields=None):
    return JSONResponse(status_code=status, headers=headers, content={"error": {
        "message": message,
        "type": "invalid_request_error" if 400 <= status < 500 else "server_error",
        "param": param,
        "code": code,
        **(fields or {}),
    }})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request, exc):
    if isinstance(exc, PEError):
        return error_response(exc.status_code, exc.detail, exc.code, exc.param, exc.headers, exc.fields)
    # Framework errors must not reflect arbitrary exception details.
    return error_response(exc.status_code, "Request rejected" if exc.status_code < 500
                          else "Service unavailable", headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    # Validation details may include full input values; never serialize them.
    return error_response(422, "Request fields do not match the embedding API schema",
                          "PE_INVALID_REQUEST")


@app.exception_handler(Exception)
async def unexpected_error_handler(request, exc):
    logger.error("Unhandled embedding API failure", exc_info=(type(exc), exc, exc.__traceback__))
    return error_response(500, "Embedding service failed", "PE_BACKEND_ERROR")


class BodyCap:
    """Refuse a request body over the configured size before anything parses it.

    Counted as it arrives, because a chunked request declares no length (#331).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        cap = scope["app"].state.app_state.config.max_body_bytes
        body, more = bytearray(), True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return  # the client left before the body was complete
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > cap:
                response = error_response(
                    413, f"Request body exceeds {cap} bytes", "PE_REQUEST_TOO_LARGE",
                    headers={"connection": "close"})
                return await response(scope, receive, send)
        pending = [{"type": "http.request", "body": bytes(body), "more_body": False}]

        async def replay():
            return pending.pop() if pending else await receive()

        await self.app(scope, replay, send)


app.add_middleware(BodyCap)


def _state(app: FastAPI) -> AppState:
    return app.state.app_state  # type: ignore[no-any-return]


def _physical_device(device: str) -> str:
    """Map an in-process device string back to the driver's own numbering.

    `CUDA_VISIBLE_DEVICES=1` makes the second card appear as `cuda:0` inside
    the process, so the in-process name cannot say which card is loaded.
    Returns an empty string when the mapping is not derivable, rather than
    guessing.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or not device.startswith("cuda:"):
        return ""
    try:
        ordinal = int(device.split(":", 1)[1])
    except ValueError:
        return ""
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    if ordinal >= len(entries):
        return ""
    return f"cuda:{entries[ordinal]}"


MAX_IMAGES_PER_REQUEST = 32
MAX_IMAGE_PIXELS = 50_000_000


def _decode_image(index: int, raw: str):
    """Decode one base64 image to RGB, scaled so neither side exceeds 1,024 px.

    The cap bounds activation memory on the 16 GiB card, and a figure that
    large is already past what the vision tower resolves usefully (s15 / g6).
    The pixel count is read from the header and refused before any pixel is
    decoded, so a small payload cannot expand into a huge bitmap. Scaling
    happens before the RGB conversion for the same reason.
    """
    try:
        with warnings.catch_warnings():
            # Pillow warns above ~89M pixels while opening, before our own
            # check can name the count. The limit below is far lower, so the
            # warning is silenced here and the explicit refusal always wins.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(base64.b64decode(raw, validate=True)))
            pixels = image.size[0] * image.size[1]
            if pixels > MAX_IMAGE_PIXELS:
                raise PEError(400, "PE_INVALID_IMAGE",
                              f"images[{index}] has {pixels} pixels; limit is {MAX_IMAGE_PIXELS}",
                              "images")
            # JPEG can decode at a reduced size; other formats ignore this.
            image.draft("RGB", (1024, 1024))
            image.thumbnail((1024, 1024))
            image = image.convert("RGB")
    except PEError:
        raise
    except Exception as exc:
        raise PEError(400, "PE_INVALID_IMAGE",
                      f"images[{index}] is not a decodable image", "images") from exc
    return image


@app.get("/v1/models", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    """OpenAI `/v1/models` — single entry for the configured Jina V4 model."""
    state = _state(app)
    return ModelsResponse(
        data=[
            ModelInfo(
                id=state.config.model_name,
                device=state.config.device,
                physical_device=_physical_device(state.config.device),
                profile=state.config.profile,
            )
        ]
    )


# `response_model_exclude_none` keeps the plain response byte-for-byte
# OpenAI-shaped. Without it FastAPI serializes the five late-chunk fields as
# explicit nulls on every request, including ones that never asked for late
# chunking, which is the opposite of what the opt-in design promises and what
# the spec says this endpoint returns.
@app.post(
    "/v1/embeddings", response_model=EmbedResponse, response_model_exclude_none=True
)
async def create_embeddings(req: EmbedRequest) -> EmbedResponse:
    """OpenAI `/v1/embeddings` — embeds one or more inputs as 2048-dim vectors.

    The `task` vendor-extension field selects the Jina V4 LoRA adapter.
    Defaults to `retrieval.passage` if absent. Unknown tasks are rejected
    (400) rather than silently routed to a wrong adapter.
    """
    state = _state(app)

    # Normalize input (single string or list of strings)
    texts: list[str] = [req.input] if isinstance(req.input, str) else list(req.input)

    if not texts:
        raise PEError(400, "PE_INVALID_INPUT", "Input must be non-empty", "input")

    # The spec makes these MUSTs, and this service is its reference
    # implementation, so a backend author reading the document gets what it
    # describes. All three previously returned 200.
    if req.encoding_format != "float":
        raise PEError(400, "PE_UNSUPPORTED_ENCODING_FORMAT",
                      "Only float encoding is supported", "encoding_format")

    # Checked in this order so each refusal names the real problem: late
    # chunking has no meaning for an image, the counts must pair up, and an
    # image is embedded alone (text beside it would be silently ignored).
    use_images = bool(req.images)
    if use_images:
        if len(req.images) > MAX_IMAGES_PER_REQUEST:
            raise PEError(400, "PE_INVALID_INPUT",
                          f"At most {MAX_IMAGES_PER_REQUEST} images per request", "images")
        if req.late_chunk is not None:
            raise PEError(400, "PE_INVALID_INPUT",
                          "late_chunk cannot be combined with images", "late_chunk")
        if len(req.images) != len(texts):
            raise PEError(400, "PE_INPUT_IMAGES_LENGTH_MISMATCH",
                          "images must have one entry per input", "images")
        if any(t != "" for t in texts):
            raise PEError(400, "PE_MULTIMODAL_UNSUPPORTED",
                          "Text paired with an image is not supported; send input \"\"", "input")

    # `model` is deliberately NOT validated against the served model. The Rust
    # client sends a configured alias ("jinaai/jina-embeddings-v4") while this
    # backend reports the local path it loaded from, so a strict check would
    # refuse every request HADES makes. Making it real needs the client to read
    # the served name from GET /v1/models at connect, which is a change on the
    # other side of the wire. The spec records this rather than claiming an
    # enforcement that does not exist.

    task = req.task or "retrieval.passage"
    if task not in SUPPORTED_TASKS:
        raise PEError(400, "PE_INVALID_TASK", "Unsupported embedding task", "task")

    if req.batch_size is not None and req.batch_size < 0:
        raise PEError(400, "PE_INVALID_BATCH_SIZE",
                      "Batch size must be non-negative", "batch_size")
    batch_override = (
        req.batch_size if (req.batch_size is not None and req.batch_size > 0) else None
    )

    started = time.time()
    try:
        # Inference is sync (PyTorch); run in the default executor pool to
        # avoid blocking the event loop. Don't share a future across requests
        # — each call creates its own.
        if use_images:
            late_meta = None

            def _images():
                # Decoded lazily, one at a time, inside the worker: the event
                # loop never decodes, at most one bitmap is alive, and the
                # admitted-work accounting covers the decode. A PEError raised
                # here is an HTTPException, so it stays a 400.
                for i, raw in enumerate(req.images):
                    yield _decode_image(i, raw)

            vectors = await state.run_work(
                lambda: state.embedder.embed_images(_images(), task=task),
            )
        elif req.late_chunk is not None:
            # Late chunking: one forward pass per input, pooled per chunk, so
            # each vector carries the surrounding document's context. Inputs
            # are handled one at a time because each yields its own number of
            # chunks and its own token spans.
            lc = req.late_chunk

            # `boundaries` describes one input. Applying the same character
            # ranges to every element of a multi-input request would pool
            # input 0's spans out of inputs 1 and 2, silently, whenever the
            # later documents happen to be long enough to contain them.
            if lc.boundaries is not None and len(texts) > 1:
                raise PEError(400, "PE_INVALID_BOUNDARIES",
                              "Explicit boundaries require exactly one input", "late_chunk.boundaries")

            def _late() -> tuple[list, list]:
                vecs: list = []
                meta: list = []
                for i, text in enumerate(texts):
                    try:
                        m, spans = state.embedder.embed_late_chunked(
                            text,
                            task=task,
                            chunk_size_tokens=lc.chunk_size_tokens,
                            overlap_tokens=lc.overlap_tokens,
                            boundaries=lc.boundaries,
                        )
                    except InputTooLargeError as exc:
                        exc.index = i  # The backend sees one input; expose its request index (#164).
                        raise
                    if len(spans) != len(m):
                        raise RuntimeError(
                            f"input {i}: {len(m)} vectors for {len(spans)} spans"
                        )
                    for c, (s, e, cs, ce) in enumerate(spans):
                        vecs.append(m[c])
                        meta.append((i, c, s, e, cs, ce))
                return vecs, meta

            vectors, late_meta = await state.run_work(_late)
        else:
            late_meta = None
            vectors = await state.run_work(
                lambda: state.embedder.embed_texts(
                    texts, task=task, batch_size=batch_override
                ),
            )
    except HTTPException:
        # Request validation raised inside this block already carries the right
        # status. Without this the broad handler below rewrapped a deliberate
        # 400 as a 500, which tells a client to retry something that will never
        # succeed.
        raise
    except InputTooLargeError as e:
        raise PEError(400, "PE_INPUT_TOO_LARGE",
                      f"Input {e.index} has {e.n_tokens} tokens; ceiling is {e.max_tokens}",
                      "input", reported_tokens=e.n_tokens,
                      ceiling=e.max_tokens, input_index=e.index) from e
    except BackendOutOfMemoryError as e:
        logger.exception("Embedding backend exhausted memory")
        raise PEError(503, "PE_BACKEND_OOM", "Embedding backend exhausted memory") from e
    except ValueError as e:
        logger.exception("Embedding input rejected")
        raise PEError(400, "PE_INVALID_INPUT", "Embedding input or chunk parameters are invalid", "input") from e
    except Exception as e:
        logger.exception("Embedding failed")
        raise PEError(500, "PE_BACKEND_ERROR", "Embedding backend failed") from e

    duration_ms = int((time.time() - started) * 1000)
    logger.info(
        "Embed: %d texts, task=%s, %dms", len(texts), task, duration_ms
    )

    if late_meta is not None:
        # `index` stays the input's position so OpenAI-shaped clients still
        # read it correctly; chunk_index and the token span say which slice of
        # that input this vector covers.
        items = [
            EmbedItem(
                embedding=row.tolist(),
                index=inp_i,
                chunk_index=chunk_i,
                token_start=ts,
                token_end=te,
                char_start=cs,
                char_end=ce,
            )
            for row, (inp_i, chunk_i, ts, te, cs, ce) in zip(vectors, late_meta)
        ]
    else:
        items = [
            EmbedItem(embedding=row.tolist(), index=i)
            for i, row in enumerate(vectors)
        ]
    return EmbedResponse(
        data=items,
        model=state.embedder.model_name,
        usage=Usage(),  # OpenAI sends real token counts; we don't track them yet.
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run uvicorn against this app, configured from env vars.

    Single-process by design: each worker would load its own copy of the
    Jina V4 model into VRAM, exhausting the GPU. If you need higher
    throughput, use larger batches via `batch_size` in the request body.
    """
    config = EmbeddingConfig.from_env()
    uvicorn.run(
        "embedding.http_server:app",
        host=config.host,
        port=config.port,
        log_level="info",
        reload=False,
        workers=1,
    )


if __name__ == "__main__":
    main()

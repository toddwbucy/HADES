"""Embedding service configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class EmbeddingConfig:
    """Configuration for the embedding service.

    The HTTP server binds to (host, port). Unix-domain-socket binding was
    supported by an earlier gRPC implementation; that path is intentionally
    omitted now — HADES's latency margin is generous enough that TCP
    localhost is fine, and the simpler config surface is worth more than
    UDS would buy here.
    """

    host: str = "127.0.0.1"
    port: int = 8000
    device: str = "cuda:2"
    # Load-profile name, e.g. "gpu1". Names which measured profile this process
    # was started under, so a client can see which card and which ceiling it is
    # talking to rather than inferring it from max_seq_length.
    profile: str = ""
    model_name: str = "jinaai/jina-embeddings-v4"
    use_fp16: bool = True
    batch_size: int = 128
    idle_timeout_seconds: float = 900.0  # 15 min — unload model after idle
    # Largest request body the HTTP server reads (#331). The HADES client sends
    # one image a request, so this is far above what it needs.
    max_body_bytes: int = 64 * 1024 * 1024

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        raw_batch = os.environ.get("HADES_EMBEDDER_BATCH_SIZE", "")
        raw_idle = os.environ.get("HADES_EMBEDDER_IDLE_TIMEOUT", "")
        raw_port = os.environ.get("HADES_EMBEDDER_PORT", "")

        try:
            batch_size = int(raw_batch) if raw_batch else cls.batch_size
        except ValueError:
            raise ValueError(
                f"HADES_EMBEDDER_BATCH_SIZE must be an integer, got {raw_batch!r}"
            ) from None

        try:
            idle_timeout = float(raw_idle) if raw_idle else cls.idle_timeout_seconds
        except ValueError:
            raise ValueError(
                f"HADES_EMBEDDER_IDLE_TIMEOUT must be a number, got {raw_idle!r}"
            ) from None

        try:
            port = int(raw_port) if raw_port else cls.port
        except ValueError:
            raise ValueError(
                f"HADES_EMBEDDER_PORT must be an integer, got {raw_port!r}"
            ) from None

        raw_body = os.environ.get("HADES_EMBEDDER_MAX_BODY_BYTES", "")
        try:
            max_body = int(raw_body) if raw_body else cls.max_body_bytes
            if max_body <= 0:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"HADES_EMBEDDER_MAX_BODY_BYTES must be a positive integer, got {raw_body!r}"
            ) from None

        return cls(
            host=os.environ.get("HADES_EMBEDDER_HOST", cls.host),
            port=port,
            device=os.environ.get("HADES_EMBEDDER_DEVICE", cls.device),
            profile=os.environ.get("HADES_EMBEDDER_PROFILE", cls.profile),
            model_name=os.environ.get(
                "HADES_EMBEDDER_MODEL", cls.model_name
            ),
            use_fp16=os.environ.get(
                "HADES_EMBEDDER_FP16", str(cls.use_fp16)
            ).lower()
            in ("1", "true", "yes"),
            batch_size=batch_size,
            idle_timeout_seconds=idle_timeout,
            max_body_bytes=max_body,
        )

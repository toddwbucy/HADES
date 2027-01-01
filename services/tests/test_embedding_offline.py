"""The legacy embedder starts offline, and caps the request body (#331)."""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from test_embedding_images import server  # noqa: F401 - fixture

SERVICES = Path(__file__).resolve().parents[1]
ENTRY = """
import os, runpy, uvicorn
uvicorn.run = lambda *args, **kwargs: None
runpy.run_module("embedding.http_server", run_name="__main__")
from huggingface_hub import constants
print("RESULT", os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE"),
      constants.HF_HUB_OFFLINE)
"""


@pytest.mark.parametrize("given,expected", [
    (None, "RESULT 1 1 True"),
    ("0", "RESULT 0 0 False"),
])
def test_entry_point_is_offline_unless_told_otherwise(given, expected):
    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    if given is not None:
        env.update(HF_HUB_OFFLINE=given, TRANSFORMERS_OFFLINE=given)
    env["PYTHONPATH"] = str(SERVICES)
    done = subprocess.run([sys.executable, "-c", ENTRY], env=env, capture_output=True,
                          text=True, timeout=120)
    assert expected in done.stdout, done.stderr


def send(server, content):  # noqa: F811 - the module under test
    """Post raw content to an app capped at 200 bytes."""
    async def run():
        config = server.EmbeddingConfig(device="cpu", model_name="fixture", max_body_bytes=200)
        state = server.AppState(config)
        server.app.state.app_state = state
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            response = await client.post("/v1/embeddings", content=content,
                                         headers={"content-type": "application/json"})
        return response, state.embedder
    return asyncio.run(run())


BIG = b'{"model":"fixture","input":"' + b"x" * 400 + b'"}'


async def pieces():
    """A body with no Content-Length: only counting the stream can refuse it."""
    for start in range(0, len(BIG), 64):
        yield BIG[start:start + 64]


@pytest.mark.parametrize("content", [BIG, pieces()], ids=["declared", "streamed"])
def test_body_over_the_cap_is_refused_before_the_model(server, content):  # noqa: F811
    response, backend = send(server, content)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "PE_REQUEST_TOO_LARGE"
    assert backend.text_calls == 0


def test_body_under_the_cap_is_served(server):  # noqa: F811
    response, backend = send(server, b'{"model":"fixture","input":"small"}')
    assert response.status_code == 200
    assert backend.text_calls == 1
    assert len(response.json()["data"]) == 1


def test_cap_setting(monkeypatch):
    from embedding.config import EmbeddingConfig
    assert EmbeddingConfig.from_env().max_body_bytes == 64 * 1024 * 1024
    monkeypatch.setenv("HADES_EMBEDDER_MAX_BODY_BYTES", "1000")
    assert EmbeddingConfig.from_env().max_body_bytes == 1000
    for bad in ("0", "-1", "many"):
        monkeypatch.setenv("HADES_EMBEDDER_MAX_BODY_BYTES", bad)
        with pytest.raises(ValueError, match="HADES_EMBEDDER_MAX_BODY_BYTES"):
            EmbeddingConfig.from_env()

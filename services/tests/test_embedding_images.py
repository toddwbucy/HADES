"""Image inputs on /v1/embeddings (s15 / g6 figures). Only inference is faked."""
import asyncio
import base64
import importlib.util
import io
from pathlib import Path
import sys
import threading
import types

import httpx
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def png(width, height):
    buf = io.BytesIO()
    Image.new('RGBA', (width, height), (10, 20, 30, 255)).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def server(monkeypatch):
    class Backend:
        def __init__(self, **kwargs):
            self.model_name = kwargs['model_name']
            self.is_loaded = True
            self.seen = []
            self.modes = []
            self.text_calls = 0
        def embed_texts(self, texts, **kwargs):
            self.text_calls += 1
            return np.ones((len(texts), 2048), dtype=np.float32)
        def embed_images(self, images, task='retrieval.passage'):
            images = list(images)  # consumes the lazy decoder, which may raise
            self.calls = getattr(self, 'calls', 0) + 1  # counts only passes that got images
            self.seen.extend(i.size for i in images)
            self.modes.extend(i.mode for i in images)
            return np.ones((len(images), 2048), dtype=np.float32)
        def unload(self):
            self.is_loaded = False
    model = types.ModuleType('embedding.jina_v4')
    class InputTooLargeError(ValueError):
        pass
    class BackendOutOfMemoryError(RuntimeError):
        pass
    model.InputTooLargeError = InputTooLargeError
    model.BackendOutOfMemoryError = BackendOutOfMemoryError
    model.JinaV4Embedder = Backend
    model.EMBEDDING_DIM = 2048
    model.MAX_TOKENS = 2048
    model.SUPPORTED_TASKS = ['retrieval.passage']
    monkeypatch.setitem(sys.modules, 'embedding.jina_v4', model)
    name = 'embedding._images_http_server'
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / 'embedding/http_server.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def call(server, method, path, **kwargs):
    async def run():
        state = server.AppState(server.EmbeddingConfig(device='cpu', model_name='fixture', idle_timeout_seconds=60))
        server.app.state.app_state = state
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url='http://fixture') as client:
            response = await client.request(method, path, **kwargs)
        return response, state.embedder
    return asyncio.run(run())


def post(server, **fields):
    return call(server, 'POST', '/v1/embeddings', json=dict({'model': 'fixture'}, **fields))


def test_image_only_input_is_embedded_once_scaled(server):
    response, backend = post(server, input=[''], images=[png(2000, 500)])
    assert response.status_code == 200
    data = response.json()['data']
    assert len(data) == 1 and len(data[0]['embedding']) == 2048
    assert backend.seen == [(1024, 256)]
    assert backend.modes == ['RGB']


def test_non_image_bytes_are_refused(server):
    response, _ = post(server, input=[''], images=[base64.b64encode(b'not an image').decode()])
    error = response.json()['error']
    assert response.status_code == 400
    assert error['code'] == 'PE_INVALID_IMAGE' and error['param'] == 'images'


def test_text_with_an_image_is_refused(server):
    response, _ = post(server, input=['a caption'], images=[png(8, 8)])
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'PE_MULTIMODAL_UNSUPPORTED'


def test_images_must_match_inputs(server):
    response, _ = post(server, input=['', ''], images=[png(8, 8)])
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'PE_INPUT_IMAGES_LENGTH_MISMATCH'


def test_late_chunking_with_images_is_refused(server):
    response, _ = post(server, input=[''], images=[png(8, 8)],
                       late_chunk={'chunk_size_tokens': 2, 'overlap_tokens': 0})
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'PE_INVALID_INPUT'


def test_models_report_both_modalities(server):
    response, _ = call(server, 'GET', '/v1/models')
    assert response.json()['data'][0]['modalities'] == ['text', 'image']


def test_an_image_over_the_pixel_limit_is_refused_before_decoding(server):
    # A solid-colour PNG compresses to a few KB but claims 10,000 x 10,000.
    response, backend = post(server, input=[''], images=[png(10000, 10000)])
    error = response.json()['error']
    assert response.status_code == 400
    assert error['code'] == 'PE_INVALID_IMAGE' and error['param'] == 'images'
    assert '100000000' in error['message'] and '50000000' in error['message']
    assert getattr(backend, 'calls', 0) == 0


def test_more_than_32_images_are_refused(server):
    one = png(2, 2)
    response, backend = post(server, input=[''] * 33, images=[one] * 33)
    error = response.json()['error']
    assert response.status_code == 400
    assert error['code'] == 'PE_INVALID_INPUT' and error['param'] == 'images'
    assert getattr(backend, 'calls', 0) == 0


def test_image_decoding_runs_in_the_worker(server, monkeypatch):
    # Honest observable: decoding must not run on the event loop thread, and
    # must run while the request is admitted (active_requests counts it, so
    # shutdown drains it).
    seen = {}
    real = server._decode_image
    main = threading.get_ident()
    def spy(index, raw):
        seen['thread'] = threading.get_ident()
        seen['active'] = server.app.state.app_state.active_requests
        return real(index, raw)
    monkeypatch.setattr(server, '_decode_image', spy)
    response, _ = post(server, input=[''], images=[png(8, 8)])
    assert response.status_code == 200
    assert seen['thread'] != main
    assert seen['active'] > 0


def test_a_bad_image_inside_the_worker_is_still_a_400(server):
    response, _ = post(server, input=['', ''], images=[png(8, 8), base64.b64encode(b'junk').decode()])
    assert response.status_code == 400
    assert response.json()['error']['code'] == 'PE_INVALID_IMAGE'


def test_jina_embeds_one_image_per_pass(monkeypatch):
    jina = pytest.importorskip('embedding.jina_v4')
    calls = []
    class FakeModel:
        def encode_image(self, images, task):
            calls.append((len(images), task))
            return np.ones((len(images), 2048), dtype=np.float32)
    embedder = jina.JinaV4Embedder.__new__(jina.JinaV4Embedder)
    import threading
    embedder._infer_lock = threading.Lock()
    embedder._registration = None  # skips the artifact guard, no registered snapshot here
    monkeypatch.setattr(jina.JinaV4Embedder, 'model', property(lambda self: FakeModel()))
    images = [Image.new('RGB', (4, 4)), Image.new('RGB', (4, 4))]
    out = embedder.embed_images(images, task='retrieval.passage')
    assert out.shape == (2, 2048)
    assert calls == [(1, 'retrieval'), (1, 'retrieval')]

# Python service distribution

The `hades-services` wheel includes embedding, training, generated RPC bindings,
and the existing WeaverTools adapter with its `schema.yaml` resource. The adapter
remains project-specific; see `adapters/weavertools/README.md`.

Document extraction is not here. It is the Rust `hades-extractor` binary; see
[installation](../docs/installation.md#extraction-service-hades-extractor). The
Python Docling service was removed in s9. The generated bindings still include
the extraction contract, because `scripts/tests/extractor_acceptance.py` calls
`hades-extractor` through them.

## Build and install

From a fresh repository checkout, build in a dedicated environment:

```bash
python -m pip wheel --no-deps ./services --wheel-dir /tmp/hades-wheels
python -m pip install /tmp/hades-wheels/hades_services-0.1.0-py3-none-any.whl
```

The isolated build installs the pinned setuptools and gRPC code generator from
`pyproject.toml`. It generates RPC modules directly into wheel build output from
canonical `../proto` sources. Missing proto inputs fail the build. No manual
`make proto-gen` step is needed for wheels. Source archives created with
`python -m build --sdist services` include the same four proto inputs under
`_proto/`, so rebuilding does not depend on the parent repository.

Generated code requires `grpcio>=1.84.0` and `protobuf>=7.35.1,<8`; these floors
match the pinned generator's emitted runtime checks. The generator is a build
and development dependency, not an inference runtime requirement. Runtime ML
libraries remain declared in `pyproject.toml`; model weights are separate assets.

For source development, install `./services[dev]` in editable mode in a dedicated
venv. The editable build generates sibling `services/generated/` bindings; `make -C
services proto-gen PROTO_DIR=../proto PYTHON=/path/to/venv/bin/python` can regenerate
them after protocol edits. Launch modules with `python -m training.server`, `python -m
embedding.http_server` (legacy TCP), or `python -m embedding.verified_server`
(verified provider on a private Unix socket, for managed databases) using explicit
service configuration. Installing a wheel does not provision
systemd units or start services.

The verified server takes its model from the registry (`--registry`, `--provider`),
not from the environment. Of the shared embedder variables it applies:

- `HADES_EMBEDDER_DEVICE` and `HADES_EMBEDDER_FP16`;
- `HADES_EMBEDDER_IDLE_TIMEOUT`, where 0 disables the idle unload. A verified unit
  needs 0, because an unload invalidates every receipt a client holds;
- `HADES_EMBEDDER_MAX_TOKENS`, the ceiling `/v1/verify` reports;
- `HADES_EMBEDDER_MIN_FREE_VRAM_MIB`, the free-VRAM floor checked before the load.

It ignores `HADES_EMBEDDER_MODEL`, because the registered model ID decides. It ignores
`HADES_EMBEDDER_BATCH_SIZE`, because it runs one input per forward pass, and it
ignores `HADES_EMBEDDER_PROFILE`. It also ignores `HADES_EMBEDDER_HOST` and
`HADES_EMBEDDER_PORT`: it listens only on `--uds`. A malformed integer in an ignored
variable still fails the start, because the shared parser reads it. The
[systemd unit template](../deploy/systemd/README.md) omits `PrivateTmp=`. In a user
manager it implies a user namespace in which root-owned ancestors read as uid 65534,
and the server refuses such a socket parent.

The legacy HTTP server loads the model from this machine only, because the model
ships Python that the server runs. Fetch it once first, see
[installation](../docs/installation.md#fetch-the-embedding-model-once). It reads
at most 64 MiB of request body (`HADES_EMBEDDER_MAX_BODY_BYTES`).

For the Jina v4 snapshot `853c867b65b749f3c3c72a06868140d842e04f06`, apply the
validated model constraints when installing from the repository root:

```bash
python -m pip install -c services/constraints-jina-v4.txt -e './services[dev]'
python scripts/install/check_jina_model.py --model /path/to/pinned/snapshot --device cuda:0
```

The check compares every task-adapter tensor with the checkpoint and runs a
short embedding. It refuses an unavailable CUDA device instead of accepting CPU
fallback. It does not validate the maximum context window. See the
[ThinkPad installation record](../docs/archive/installation-thinkpad.md) for the dependency
mismatch that prompted these constraints and the measured installation results.

## Distribution contracts

With the hashed CPU CI dependencies installed, run:

```bash
python scripts/test_python_distribution.py
```

This uses an isolated PEP 517 frontend to resolve declared build dependencies
and build a fresh wheel and standalone source archive in temporary directories,
installs both direct and rebuilt wheels into temporary targets, and imports service
and generated RPC modules from outside the checkout with isolated Python paths.
It checks the adapter schema resource. Each wheel is also installed normally
with its declared dependencies in a fresh virtual environment, constrained to
the locked CPU PyTorch build. `pip check` and generated-binding imports verify
that wheel metadata supplies compatible RPC dependencies; the clean-environment
probe does not import ML libraries, load models or start services. These normal
installs need network access and additional temporary disk space.
CI runs this before source-tree contract tests, so editable imports cannot hide
missing wheel files. Use isolated environments for installation tests; do not
install into an active service's virtual environment.

The build command extensions follow the [setuptools extension API](https://setuptools.pypa.io/en/latest/userguide/extension.html).

# System installation (Linux)

For the project overview and user-level build, see the [README](../README.md).
This guide covers the system daemon, database account, and optional Python services.
The browser viewer does not go on this host. It is a client of the MCP endpoint, goes on
the user's own machine alone, and needs no `hades` there. To install it, see
[Install the front end on the laptop](../deploy/systemd/README.md#install-the-front-end-on-the-laptop).
To use it, see [Knowledge workspace](frontend-workspace.md). For reading sessions see
[Guided document reading](guided-reading.md).

The repository includes an Ubuntu 24.04 container harness in
`scripts/install/test/`. It starts the daemon manually, so passing that harness
is not evidence that systemd, GPU services, or a complete guided-reading install
works on a fresh host. Review service users, supplementary groups, filesystem
paths, and model configuration for the destination machine before enabling units.
Run commands below from the repository root unless a step says otherwise.

For the first verified installation outside Olympus, see the
[ThinkPad installation record](archive/installation-thinkpad.md). It records CachyOS
source-build prerequisites, local service configuration, GPU measurements, and
successful ingestion/retrieval checks. It is a machine-specific record to use
when developing a portable installation recipe.

## 0. Prerequisites

These system-install steps target Ubuntu 24.04 and require root. Other
distributions need their own package and service setup.

**Install ArangoDB** following the [official docs](https://docs.arangodb.com/3.12/operations/installation/linux/).
The short version for Debian/Ubuntu:

```bash
# Stop if fetching, converting, or authenticating the repository fails.
set -e
key_file=$(mktemp)
curl -fsSL https://download.arangodb.com/arangodb312/DEBIAN/Release.key -o "$key_file"
sudo install -d -m 0755 /etc/apt/keyrings
sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/arangodb.gpg "$key_file"
rm -f "$key_file"
sudo chmod 0644 /etc/apt/keyrings/arangodb.gpg
echo 'deb [signed-by=/etc/apt/keyrings/arangodb.gpg] https://download.arangodb.com/arangodb312/DEBIAN/ /' \
  | sudo tee /etc/apt/sources.list.d/arangodb.list
sudo apt-get -o APT::Update::Error-Mode=any update && sudo apt-get install -y arangodb3
```

If APT reports an expired, missing, or invalid signing key, stop and consult
ArangoDB's current download instructions for the supported repository and key.
Do not disable signature verification to continue an installation. The keyring
must be readable by APT and explicitly selected by the source's `signed-by` option.

During `apt-get install` you'll be prompted to set a root password
for ArangoDB — note it, you'll use it in step 2.

HADES also needs a reachable Unix socket. Configure ArangoDB to expose the
socket named in `database.sockets` before continuing; installing the package
alone does not establish that endpoint. The
[ArangoDB configuration example](../deploy/systemd/arangod.conf.example) shows
the endpoint syntax. Adapt its paths and permissions rather than copying another
machine's storage layout.

**Install rustup.** The checkout selects its compiler through
[`rust-toolchain.toml`](../rust-toolchain.toml):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
. ~/.cargo/env
```

**Install `protoc`** (needed by `hades-proto`'s build script):

```bash
sudo apt-get install -y protobuf-compiler
```

**Install the OpenSSL 3 headers.** The `hades` binary links OpenSSL 3, so a
workspace build needs them. So does `cargo test -p hades-extractor`, through
its `hades-core` dev-dependency. The `hades-extractor` binary alone does not
link OpenSSL.

```bash
sudo apt-get install -y libssl-dev pkg-config
```

Fedora 45 ships OpenSSL 4. There, install `openssl3-devel`, or point
`OPENSSL_LIB_DIR` and `OPENSSL_INCLUDE_DIR` at an OpenSSL 3 installation.

## 1. Build the binary

From a checkout of this repo:

```bash
cargo build --release --locked
```

This produces `hades` and `hades-viewer` in the release target directory
(`target/release` unless Cargo configuration overrides it). `hades-viewer` is for a
user's machine and not for this host. Do not install it here. The
[front end install steps](../deploy/systemd/README.md#install-the-front-end-on-the-laptop)
build it on that machine.

## 2. Create the ArangoDB user

HADES connects to ArangoDB as a dedicated `hades` user (not `root`).
Write restrictions on specific databases are enforced by ArangoDB
ACLs on this user. MCP adds its own database scopes, which do
not replace those ACLs. Bootstrap
with arangosh, using the root password you set during install:

```bash
arangosh --server.endpoint unix:///run/arangodb3/arangodb.sock \
         --server.username root
# (enter root password at the prompt, then in the arangosh REPL:)
> const users = require("@arangodb/users");
> users.save("hades", "<pick-a-password>");
> users.grantDatabase("hades", "_system", "rw");
> users.grantDatabase("hades", "*", "rw");   // default for new DBs
> // Tighten specific production databases as needed:
> // users.grantDatabase("hades", "<production-db-name>", "ro");
```

Note the password you set for `hades` — you'll use it in step 5.

Nightly backups use a read-only ArangoDB account of their own, which their
[install section](operations/backend-backup-restore.md#2-install) makes.

The `hades` account is the daemon's own. An MCP client can have its own: once the
MCP endpoint is set up, `hades user add` makes one ArangoDB account and one private
database for a client, and shuts `hades` out of that database. The steps are in
[the runbook](../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client).

## 3. Install the systemd users + tmpfiles

These create the Unix `hades` user and group, plus the `/run/hades`
runtime directory. They must run **before** step 4 because the config
file's group ownership references `hades`.

```bash
# A minimal Fedora 45 install has neither folder yet (VM 180, 2026-12-16).
sudo install -d -m 755 /etc/sysusers.d /etc/tmpfiles.d
sudo install -m 644 services/systemd/hades-sysusers.conf  /etc/sysusers.d/hades.conf
sudo install -m 644 services/systemd/hades-tmpfiles.conf  /etc/tmpfiles.d/hades.conf
sudo systemd-sysusers
sudo systemd-tmpfiles --create
```

After this, `getent group hades` should show the group exists. The file asks
for UID and GID 985. Where another group already holds GID 985, as
`arango-rw` does on a proxy-only host, `systemd-sysusers` says so and picks a
free GID. Nothing in HADES depends on the number.

## 4. Install the binary

```bash
sudo install -m 755 target/release/hades /usr/local/bin/hades
mkdir -p ~/.local/bin && install -m 755 target/release/hades ~/.local/bin/hades
```

The systemd daemon execs `/usr/local/bin/hades`; interactive shells
usually pick up `~/.local/bin/hades` first. If you only update one,
the other will silently run an older build.

## 5. Install the system config

```bash
sudo mkdir -p /etc/hades
sudo install -m 640 -o root -g hades config/hades.yaml /etc/hades/hades.yaml
```

Set `HADES_CONFIG=/etc/hades/hades.yaml` in the daemon environment explicitly;
the username (`hades`) and socket paths live there. Passwords are
never stored in YAML — they come from the daemon's env (step 6). The
username can also be overridden out-of-band with the `ARANGO_USERNAME`
env var, parallel to `ARANGO_PASSWORD` / `ARANGO_HOST` / `ARANGO_PORT` /
`ARANGO_RO_SOCKET` / `ARANGO_RW_SOCKET`.

**Proxy-only ArangoDB (optional).** `database.sockets.fallback` (default `true`,
env `ARANGO_SOCKET_FALLBACK` taking `true`, `false`, `1`, `0`, `yes`, `no`)
pins HADES to the two proxy sockets. With it `false`, the reader uses exactly
`database.sockets.readonly` and the writer exactly `database.sockets.readwrite`;
HADES never tries the direct socket or TCP, and refuses to start if either
socket is unset, relative, or the same path as the other. A down proxy then
fails closed with `DATABASE_UNAVAILABLE`, and a refused request with
`PROXY_REFUSED`. Neither is retried on another endpoint. The setup (groups,
socket modes, units) is in `deploy/systemd/README.md`, "Proxy-only ArangoDB".
Leave it at `true` for a single-user install with no proxy.

Managed (model-bound) databases need two optional sections, shown commented in
`config/hades.yaml`. `hades db setup` refuses to run without either one, by name:

```yaml
registered_providers:
  registry_root: /absolute/private/model-registry
  providers:
    - id: local-jina
      socket: /absolute/private/run/embedder/provider.sock
setup:
  ledger_root: /absolute/private/setup-ledger
  installation_id: my-installation
```

- The verified unit's socket, the registry root and the ledger root are absolute,
  resolved paths with no symlink ancestor. The socket's parent and the ledger root are
  0700 directories owned by the account running `hades`; setup never creates the
  ledger root.
- The ArangoDB endpoint settings (host, port and socket) are frozen for a ledger's
  lifetime, because the ledger scope hashes the `_system` client's socket path and
  base URL. A changed host, port or socket needs a new `ledger_root`; keep the old
  ledger for the operations it records. When the configured socket is absent, as
  during an ArangoDB restart, `hades db setup` refuses rather than fall back to
  another endpoint; retry once the socket is back.
- The ledger owner is the ArangoDB username `hades` connects as, so two users on one
  installation hold separate operations.

## 6. Set the daemon environment

`/etc/hades/daemon.conf` is sourced by `hades-daemon.service` via
`EnvironmentFile=`. Create it with:

```bash
sudo tee /etc/hades/daemon.conf <<'CONF'
HADES_CONFIG=/etc/hades/hades.yaml
ARANGO_PASSWORD=<password-you-set-for-the-hades-user>
HADES_DATABASE=_system
ARANGO_RO_SOCKET=/run/arangodb3/arangodb.sock
ARANGO_RW_SOCKET=/run/arangodb3/arangodb.sock
HADES_EMBEDDER_SOCKET=http://localhost:8087/v1
CONF
sudo chown root:hades /etc/hades/daemon.conf
sudo chmod 640 /etc/hades/daemon.conf
```

For a proxy-only install (see step 5), replace the two socket lines and add the
fallback switch. Environment values override the YAML, so leaving the direct
socket on both lines would give both routes the same path, and startup refuses
that when the fallback is off:

```bash
ARANGO_RO_SOCKET=/run/arango-roproxy/readonly.sock
ARANGO_RW_SOCKET=/run/arango-rwproxy/readwrite.sock
ARANGO_SOCKET_FALLBACK=false
```

The daemon needs an explicit database at startup. `_system` is used here for
administration, not as a research destination. The Unix daemon serves that one
database. For guided reading, run a daemon against the chosen reading database. The optional MCP
transport has separate allowlist and provisioning rules.

**With MCP on, do not use `_system`.** The MCP endpoint serves the daemon's
default database (`HADES_DATABASE`) to every client that has no database account of
its own, whatever `HADES_MCP_DBS` lists. So `_system` would be open to all of them.
Create an empty
database for the endpoint before the daemon starts, and set `HADES_DATABASE` to it in `/etc/hades/daemon.conf` in place of the `_system` line
above. VM 180 uses `mcp_home`, under its provisioning prefix `mcp_`:

```bash
HADES_DATABASE=mcp_home
```

The commands below connect to ArangoDB directly, so give them the daemon's
settings: the installed config, the password, and on a proxy-only install the
three socket lines above. Your account must be in the `hades` group to read
`/etc/hades/hades.yaml` (`root:hades`, mode `0640`), and on a proxy-only install
in `arango-ro` and `arango-rw`:

```bash
export HADES_CONFIG=/etc/hades/hades.yaml
export ARANGO_PASSWORD='<password-you-set-for-the-hades-user>'
# Proxy-only install only:
# export ARANGO_RO_SOCKET=/run/arango-roproxy/readonly.sock
# export ARANGO_RW_SOCKET=/run/arango-rwproxy/readwrite.sock
# export ARANGO_SOCKET_FALLBACK=false
hades --database _system db create-database mcp_home
hades --database mcp_home db schema init --seed empty
```

## 7. Enable and start the daemon

Review the unit before installation. Its `SupplementaryGroups` includes
`weaver-admin` and `arangodb`; remove unused groups or supply the corresponding
local groups and socket permissions. A missing group prevents systemd startup.

```bash
sudo install -m 644 services/systemd/hades-daemon.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now hades-daemon.service
sudo systemctl status hades-daemon.service --no-pager
```

You should see `Active: active (running)` and a log line like
`daemon listening socket="/run/hades/hades.sock"`.

**Proxy-only ArangoDB (optional, see step 6).** Leave the unit as shipped and
install the drop-in `services/systemd/hades-daemon.service.d/proxy-only.conf`
instead. It resets `SupplementaryGroups` to `weaver-admin arango-ro arango-rw`,
so the daemon is no longer in `arangodb`, the group that would let it open the
server socket and skip the proxies. A drop-in also survives an upgrade that
reinstalls the unit. Install it only once the `arango-ro` and `arango-rw` groups
exist, because a missing group prevents systemd startup:

```bash
sudo install -d -m 755 /etc/systemd/system/hades-daemon.service.d
sudo install -m 644 services/systemd/hades-daemon.service.d/proxy-only.conf \
    /etc/systemd/system/hades-daemon.service.d/
sudo systemctl daemon-reload
sudo systemctl restart hades-daemon.service
```

The `hades` user itself must also leave `arangodb` (the sysusers file adds it),
as the runbook in `deploy/systemd/README.md`, "Proxy-only ArangoDB", step 4
describes.

## 8. Verify

`hades db stats` opens its own ArangoDB connection (it doesn't proxy
through the daemon socket), so the CLI needs the `hades` user's
password in its environment:

```bash
export ARANGO_PASSWORD='<password-you-set-for-the-hades-user>'
hades --db _system db stats
```

A clean JSON response listing the `_system` database means
authentication works and your CLI can reach ArangoDB. The
`ARANGO_PASSWORD` export takes precedence over anything in
`hades.yaml`; keep it in your shell environment (or in a profile
file restricted to your user) for ongoing CLI use.

The `hades-embedder.service` and `hades-extractor.service` units cover
the optional embedder (Jina V4) and the extractor. Document ingestion and
guided-reading uploads require extraction. Embedding and semantic search
require the embedder. The embedder needs Python dependencies and model assets;
see [Python services](../services/README.md). The extractor is a Rust binary
and needs no Python; see the next section. The supplied units are templates.
Measure context and batch limits on the target hardware. A running process
alone does not verify extraction or embedding.

Installing the embedder as the system unit, three things the unit's sandbox and
the client require (VM 180, 2026-12-17):

- **SELinux.** A venv or model copied out of a home directory keeps its
  `user_home_t` label, and systemd then cannot execute the interpreter (status
  `203/EXEC`, "Permission denied"). Run `sudo restorecon -R` on the copies.
- **Model directory name.** Name the snapshot directory
  `jinaai--jina-embeddings-v4`. The client accepts a served model path as Jina v4
  only under that name; any other name fails every embedding as an incompatible
  model.
- **Triton cache.** Set `TRITON_CACHE_DIR` under `/var/cache/hades`. Its default
  is under the `hades` user's home, which `ProtectSystem=strict` makes
  read-only. The shipped `embedder.conf` sets it.

Then check the model as the service user before starting the unit, with
`scripts/install/check_jina_model.py` (see [Python services](../services/README.md)).

### Fetch the embedding model once

The embedder runs Python that ships with the model, so it loads the model from
this machine only and never downloads while it serves. A first install has to
put the files there, once and on purpose, with network access. Run this from the
repository root after the Python packages are installed in `services/.venv`. The
revision is the one HADES was validated with.

```bash
sudo install -d -o hades -g hades /var/lib/hades/models
sudo -u hades env HF_HUB_OFFLINE=0 HF_HOME=/var/lib/hades/models/.hf \
  "$PWD/services/.venv/bin/python" -c 'from huggingface_hub import snapshot_download
snapshot_download("jinaai/jina-embeddings-v4",
                  revision="853c867b65b749f3c3c72a06868140d842e04f06",
                  local_dir="/var/lib/hades/models/jinaai--jina-embeddings-v4")'
```

Then set the folder in `/etc/hades/embedder.conf` (a load profile of the user
unit has the same setting):

```ini
HADES_EMBEDDER_MODEL=/var/lib/hades/models/jinaai--jina-embeddings-v4
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

A model that is not there fails at the first embedding request, and the
embedder's journal says that it could not load it from this machine.

## Extraction service (hades-extractor)

`hades-extractor` links docling.rs. It replaced the Python Docling service
behind the same socket and gRPC contract, and that service was removed in s9.
See [its retirement](specs/retire-python-docling.md). The design is in
[the extractor spec](specs/rust-extractor.md).

1. Build the binary:

   ```bash
   cargo build --release --locked -p hades-extractor
   ```

   The first build downloads ONNX Runtime and links it statically, unless
   Cargo already has it cached. The download is checked against a pinned
   hash. The build and the binary need glibc 2.38 or later.

2. Install the binary, the unit and the configuration. Replace `@BIN_DIR@`
   in the unit with the directory that holds the binary:

   ```bash
   sudo install -m 755 target/release/hades-extractor /usr/local/bin/
   sed 's|@BIN_DIR@|/usr/local/bin|' services/systemd/hades-extractor.service \
     | sudo tee /etc/systemd/system/hades-extractor.service >/dev/null
   sudo install -m 640 -o root -g hades services/systemd/extractor.conf \
     /etc/hades/extractor.conf
   ```

3. Fetch the pinned models, about 2.1 GB. The script checks every file
   against `scripts/install/docling-models.sha256` and leaves the files
   readable by the service user:

   ```bash
   sudo scripts/install/fetch_docling_models.sh /var/lib/hades/docling-models
   ```

4. Install a fallback font: Liberation or DejaVu. Without one, docling.rs
   draws text that has no embedded font as boxes, which can hurt full-page
   OCR. docling.rs warns about it on stderr, but the service sends library
   stderr to `/dev/null`, so the journal never shows the warning. To use
   fonts from another place, set `DOCLING_RS_FONT_DIRS` in
   `/etc/hades/extractor.conf`.

   ```bash
   sudo apt-get install -y fonts-liberation fonts-dejavu-core   # Debian, Ubuntu
   sudo dnf install -y liberation-sans-fonts liberation-serif-fonts \
     liberation-mono-fonts dejavu-sans-fonts                   # Fedora
   ```

5. Start it:

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now hades-extractor.service
   ```

An `/etc/hades/extractor.conf` kept from the Python service can stop the new
binary. `HADES_EXTRACTOR_DEVICE=auto` is now refused at startup: set it to
`cpu`, or remove it. Any `HADES_EXTRACTOR_FALLBACK` value is refused too. A
refused setting exits with status 2, which the unit does not restart, and the
journal names the setting.

This section installs the system unit. For a user-level install, use
`deploy/systemd/hades-extractor.service` and `extractor.env.example`; the steps
are in [deploy/systemd/README.md](../deploy/systemd/README.md#extraction-service).
The managed-workspace installer (`scripts/install/`) does not install the
extractor, but its `install-main` step refuses to run until the user-level
`hades-extractor.service` exists, runs the `hades-extractor` binary and sets no
`HADES_EXTRACTOR_FALLBACK`. A unit that still runs `python -m extraction.server`
fails at its next start once its checkout has the s9 removal.

## Updating the daemon's ArangoDB password

1. Rotate the password in arangosh:

```javascript
require("@arangodb/users").replace("hades", "<new-password>");
```

2. Edit `/etc/hades/daemon.conf` and replace the `ARANGO_PASSWORD=` value
(file is `root:hades 640`, so use `sudoedit` or `sudo $EDITOR`).
3. Restart the daemon:

```bash
sudo systemctl restart hades-daemon.service
sudo systemctl status hades-daemon.service --no-pager
```

For interactive CLI use (outside the daemon), export `ARANGO_PASSWORD` in your
shell — it takes precedence over anything in YAML.


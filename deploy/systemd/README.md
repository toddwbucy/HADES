# deploy/systemd — running HADES as a service

Templates for the daemon, the embedder, and an ArangoDB instance. Copy the
`.example` files, edit, install. **Nothing deployment-specific is stored in
this repository**: addresses, paths and credentials all come from the
environment at execution time.

| template | install to | configures |
|---|---|---|
| `hades-daemon.service` | `~/.config/systemd/user/` | daemon and optional MCP endpoint |
| `daemon.env.example` | `~/.config/hades/daemon.env` | ArangoDB connection, MCP exposure |
| `hades-embedder@.service` | `~/.config/systemd/user/` | legacy TCP embedder, one instance per load profile |
| `hades-embedder-verified.service` | `~/.config/systemd/user/` | verified provider for managed databases, one space on a private Unix socket |
| `embedder-profile-gpu*.conf.example` | `~/.config/hades/embedder-profiles/<name>.conf` | one load profile per GPU: card, ceiling, batch, VRAM floor |
| `hades-embedder-profile` | anywhere on `PATH` | switch the embedder between profiles |
| `hades-extractor.service` | `~/.config/systemd/user/` | document extraction (Rust `hades-extractor`, docling.rs), CPU only |
| `extractor.env.example` | `~/.config/hades/extractor.env` | extractor socket, model directory, OCR and worker settings |
| `arangod.conf.example` | your ArangoDB instance directory | storage, endpoints, vector index |
| `hades-backup` | `/usr/local/bin/`, on the backend host | back up, export, check and restore databases |
| `hades-backup.service` | `/etc/systemd/system/` | one backup of every database, as root |
| `hades-backup.timer` | `/etc/systemd/system/` | starts the backup each night |
| `hades-backup-check.service` | `/etc/systemd/system/` | fails when a database has no fresh good backup |
| `hades-backup-check.timer` | `/etc/systemd/system/` | starts the check each morning and after a boot; enable it last |
| `hades-backup-alert@.service` | `/etc/systemd/system/` | reports a failed backup or check |
| `hades-backup-metrics` | `/usr/local/bin/`, on the backend host | writes the state of the backups for a Prometheus node exporter |
| `hades-backup-metrics.service`, `.timer` | `/etc/systemd/system/` | start it every 15 minutes |
| `hades-backup-metrics.conf` | `metrics.conf` in `hades-backup.service.d/` and `hades-backup-check.service.d/` | starts it after each backup and check |
| `backup.conf.example` | `/etc/hades/backup.conf` | backup folder, retention, notify command; no secret |

```bash
systemctl --user daemon-reload
systemctl --user enable --now hades-daemon
```

## Extraction service

The user-level extractor runs the Rust binary. The managed-workspace installer
(`scripts/install/thinkpad-managed-workspace.sh install-main`) checks, read-only,
that this unit exists, runs `hades-extractor` and sets no
`HADES_EXTRACTOR_FALLBACK`; it does not install or start it, because the build
takes minutes and the model fetch is 2.1 GB.

The extractor reads any path a request names that its account can read, so
membership of its socket's group (`hades` for the system unit) is full trust.

```bash
cargo build --release --locked -p hades-extractor
install -d ~/.local/bin
install -m 755 target/release/hades-extractor ~/.local/bin/
scripts/install/fetch_docling_models.sh ~/.local/share/hades/docling-models  # pinned, 2.1 GB
install -d ~/.config/systemd/user ~/.config/hades ~/.local/share/hades/run
cp deploy/systemd/hades-extractor.service ~/.config/systemd/user/
cp deploy/systemd/extractor.env.example ~/.config/hades/extractor.env
$EDITOR ~/.config/hades/extractor.env            # absolute paths; no %h or ~
systemctl --user daemon-reload
systemctl --user enable --now hades-extractor
```

## Load profiles: the ceiling is a property of the card

The embedder is one templated unit instantiated per load profile, named for the
card it loads on. The profile fixes the device, the sequence ceiling, the batch
size and the VRAM floor, and every ceiling in the examples is a measurement on
that card rather than a preference.

```bash
hades-embedder-profile list     # profiles and their ceilings
hades-embedder-profile gpu1     # switch and persist; waits for matching metadata
hades-embedder-profile          # what is active, as the service reports it
```

**Every profile binds the same port.** That is the point: switching cards is a
stop and a start, and no client configuration changes, because clients read the
ceiling back from `GET /v1/models` (`max_seq_length`, plus `profile` and
`physical_device`). It also means two profiles cannot be live at once, since the
shared endpoint cannot host two listeners. This is not a GPU allocation guard:
use the selector to stop the previous instance before starting another.

## Persistent selection and maintenance procedure

The single persistently enabled `hades-embedder@NAME.service` is the saved
selection. The selector removes other persistent and runtime enablement links,
including failed instances, and enables the selected profile for the next user
manager boot. Selecting the already-active profile reconciles links without
restarting it. A lock prevents overlapping selector runs; do not run competing
manual `systemctl` commands during a switch. Multiple active instances cause a
refusal requiring operator review.

Discovery combines valid profile filenames with instance links in `.wants` and
`.requires` directories throughout the running user manager's `UnitPath`. This
includes persistent, runtime and global user-unit directories, so deleting a
profile file does not hide its boot selection. The selector reads `UnitPath`
through `busctl --user --json=short` and checks concrete units in one
`systemctl --user is-enabled` call per snapshot; it does not depend on template
instances appearing in `list-unit-files`. See systemd's
[unit-path documentation](https://www.freedesktop.org/software/systemd/man/latest/systemd-analyze.html#unit-paths).
`busctl` is required alongside Bash, systemctl, Python 3, curl and flock.

Empty, partial, unknown or inconsistent enablement responses abort selection.
An unreadable rollback snapshot reports `ROLLBACK INCOMPLETE`. Global enablement
that user-level `disable` cannot remove prevents successful convergence; reconcile
those links with the administrator. Profile names use letters, digits, `_` or
`-`; `list` and discovery exclude other `.conf` filenames.

Switching still runs the service's normal device/VRAM preflight. The selector
requires an active unit and matching `/v1/models` profile metadata with positive
dimension and context limits. Metadata is **not an inference test**. Its wait is
120 seconds by default (`HADES_PROFILE_READY_TIMEOUT=SECONDS`, 1–999); each HTTP
attempt can add up to three seconds. Review unit journals if startup fails.

A failed switch or caught interruption attempts to restore previous enablement
and the previous active unit. Failure returns nonzero even when restoration
succeeds. `ROLLBACK INCOMPLETE` requires manual recovery; prior inference health
is not implied by successful `systemctl start`. If the prior boot configuration
already enabled multiple profiles, rollback restores that known-bad snapshot:
review and rerun the selector before rebooting. SIGKILL or power loss can interrupt
any transition; inspect active units and enablement before recovery.

For a running server, schedule and carry out these steps explicitly:

1. Record current active/enabled instances using `hades-embedder-profile show`
   and save the installed selector, template, and profile files privately. Confirm
   the chosen card's resource budget and keep the previous profile available.
2. Install the reviewed selector. Installing it does not change any service.
   Pause inference-dependent work for an actual profile change; selecting the
   already-active profile only reconciles boot enablement.
3. Run `hades-embedder-profile NAME`. Verify exactly one active instance and one
   persistently enabled instance. Inspect its journal for preflight failures and
   perform an agreed small inference request before resuming clients.
4. During a separate maintenance reboot, confirm the same single profile starts;
   check both metadata and inference again. Mocked reboot tests establish the
   selection logic, not this machine's full boot environment.
5. If verification fails, select the previous profile with the reviewed selector
   and repeat health checks. If rollback is incomplete, explicitly stop the failed
   target before starting the prior unit; restore exactly one boot selection.
   Preserve logs and revert the installed script/template if needed.

Deployment validation must name the host and date; an old GPU-selection report
does not establish the current running configuration. The first
[ThinkPad installation](../../docs/archive/installation-thinkpad-services.md) uses a
standalone `hades-embedder.service` with `embedder.env`. The selector manages the
`hades-embedder@NAME.service` template deployment described here. Moving a
standalone installation to profiles requires the maintenance procedure above.

Run the isolated selector regressions (fake systemctl/busctl/curl, temporary
enablement links, no GPU/network):

```bash
python3 -m unittest discover -s scripts/tests -p test_embedder_profile.py -v
```

**Measure the ceiling on your own hardware, with your own documents.** The
example numbers are from olympus and two of them were wrong before they were
measured properly. A synthetic probe put the 16 GiB card at 15,000 tokens, and
real documents through the running service put it between 11,926 (passes
repeatedly) and 12,196 (out of memory). A synthetic probe put the 48 GiB card's
32,768-token peak at 23,906 MiB, and a real 31,871-token document peaked at
27,526 MiB. Real inputs cost more than probes, in both directions that matter:
the small card admits less and the large card needs a higher floor.

An input above the ceiling is refused with `PE_INPUT_TOO_LARGE`, naming its token
count, rather than truncated. Pre-chunking oversized inputs is the caller's job.

## Verified provider unit

`hades-embedder-verified.service` runs `python -m embedding.verified_server`: one
registered provider, one embedding space, one model load, served on a private Unix
socket. Managed (model-bound) databases use only this service; the templated
`hades-embedder@.service` and its profiles serve the legacy TCP contract and are not
used by managed databases. Stop every legacy embedder before starting it, because two
loads of the model do not share a card.

Replace the placeholders before installing: `@SERVICES_DIR@` (the `services/`
directory holding `.venv`), `@REGISTRY_ROOT@` (the model registry root),
`@PROVIDER_ID@` (the registered provider ID) and `@SOCKET_PATH@` (the socket). The
socket must be an absolute path with no symlink ancestor, inside a 0700 directory
owned by the service account; the service refuses to start otherwise, as the HADES
provider catalog would refuse the socket later. Beside the socket the service keeps
`<socket>.lock`, held from its socket check until it exits, so a second start on the
same path is refused even while the first is still loading; leave the file in place.
The unit deliberately omits `PrivateTmp=`: in a user manager it implies a user
namespace in which root-owned ancestors read as uid 65534, which the socket check
refuses, and the socket's private directory makes it unnecessary.
Change `--space late` to `--space
conventional` only for a conventional managed database; one process serves one space.

The unit reads the same `embedder.env` as the legacy embedder, then the optional
`~/.config/hades/embedder-verified.env`, whose values win. `HADES_EMBEDDER_DEVICE`,
`HADES_EMBEDDER_FP16` and `HADES_EMBEDDER_MAX_TOKENS` apply; `HADES_EMBEDDER_HOST` and
`HADES_EMBEDDER_PORT` are ignored, because the service listens only on the socket. Put
`HADES_EMBEDDER_IDLE_TIMEOUT=0` in `embedder-verified.env`: an idle unload invalidates
every receipt a client holds, and the next query then pays a full re-verify and reload.
The legacy `embedder.env` usually sets an idle timeout for the legacy embedder, and a
drop-in `Environment=` line cannot override it, because systemd lets
`EnvironmentFile=` settings win over `Environment=`. CPU fallback is
refused; the service exits if the configured device is unavailable. `GET /v1/status`
reports model, space and load state without touching the model.

`loginctl enable-linger $USER` if the daemon should survive logout. Otherwise
systemd stops user services when your last session closes, and any remote
client loses the endpoint.

## Upgrade a host to the offline embedder and the confined trainer

A new checkout changes the embedder's code at its next restart. Installed unit
files and settings change only by these steps (#331). The commands are for the
system units, as root, from the repository root. A host without the trainer
skips its lines.

1. **The model must be on the machine before the embedder restarts.** It no
   longer downloads anything.

   ```sh
   grep -E '^(HADES_EMBEDDER_MODEL|HF_HOME)=' /etc/hades/embedder.conf
   ```

   With `HADES_EMBEDDER_MODEL` set to a folder that holds the model, go on.
   Without it, the file
   `<HF_HOME>/hub/models--jinaai--jina-embeddings-v4/refs/main` must exist. If
   neither holds, do
   [Fetch the embedding model once](../../docs/installation.md#fetch-the-embedding-model-once).

2. **Settings.** Add these two lines to `/etc/hades/embedder.conf` with an
   editor. Do not run `make install-embedder` or `make install-trainer` over an
   edited host: each replaces its file in `/etc/hades`.

   ```ini
   HF_HUB_OFFLINE=1
   TRANSFORMERS_OFFLINE=1
   ```

3. **Packages.** The trainer needs PyTorch 2.6 or later.

   ```sh
   services/.venv/bin/python -c 'import torch; print(torch.__version__)'
   ```

   For an older version run `make -C services install`, which needs network
   access.

4. **Checkpoint folders.** The trainer can no longer write under
   `/var/cache/hades`. Move a `--checkpoint-dir` or a script that points there.

5. **Units.** Keep the old files for a way back. Drop-ins stay as they are. An
   edit made in an installed unit file itself, for example a second path in
   `ReadWritePaths`, has to be made again: compare the saved file with the new one.

   ```sh
   for unit in hades-embedder hades-trainer; do
     cp -a /etc/systemd/system/$unit.service /root/$unit.service.before-331
     sed "s|@SERVICES_DIR@|$PWD/services|g" services/systemd/$unit.service \
       > /etc/systemd/system/$unit.service
   done
   systemctl daemon-reload
   systemctl try-restart hades-embedder hades-trainer
   ```

6. **Check.** Both units are `active`. One embedding request loads the model on
   the card, which is the check that counts. Then run one training or
   `graph-embed update` as you normally do.

   ```sh
   systemctl is-active hades-embedder hades-trainer
   curl -sS http://127.0.0.1:8087/v1/embeddings -H 'content-type: application/json' \
     -d '{"model":"jinaai/jina-embeddings-v4","input":"check"}' | head -c 200; echo
   journalctl -u hades-embedder -u hades-trainer --since -10min --no-pager
   ```

The trainer unit no longer asks for the `weaver-admin` group. systemd still gives
a service every group of its user, so the running trainer keeps it while `hades`
is a member (`hades-sysusers.conf`).

For the way back, copy the two saved files over the installed ones, run
`systemctl daemon-reload` and restart.

**User units.** Add the same two lines to each file in
`~/.config/hades/embedder-profiles/` and to `~/.config/hades/embedder.env`,
install the new `hades-embedder@.service` with `@SERVICES_DIR@` replaced (and the
verified unit, where installed, with all its placeholders), then
`systemctl --user daemon-reload` and select the profile again with
`hades-embedder-profile NAME` after stopping the running instance.

## The MCP endpoint is off by default

`HADES_MCP_BIND` is unset in the template. With no bind address the daemon
serves its Unix socket and opens **no network listener at all**. Leave it
there unless you need remote access.

If you do enable it, three things are true and none is obvious.

**The endpoint serves only HTTPS, and it needs three more files.** A bind
also requires `HADES_MCP_CLIENTS_FILE` (each client's name, tier and token
hash) and the TLS pair `HADES_MCP_TLS_CERT` and `HADES_MCP_TLS_KEY`, and the
daemon refuses to start without them. The endpoint speaks TLS 1.3 with
post-quantum key exchange only, so clients need OpenSSL 3.5 or later. Making
the certificate and the hashes is in
[MCP deployment](../../docs/mcp-deployment.md#clients-and-credentials).
To give clients their own ArangoDB accounts, `HADES_MCP_USERS_DIR` names the
folder of password files and `HADES_MCP_REQUIRE_ACCOUNTS` stops startup while any
entry has neither an account nor a user it is an agent of; set neither without
`HADES_MCP_BIND`, and see
[Client accounts](../../docs/mcp-deployment.md#client-accounts-one-database-for-each-client).
`hades user` makes the accounts and the files
([Users](#users-one-account-and-one-database-for-each-client)).
`HADES_MCP_REQUIRE_CLIENT_CERTS` requires a client certificate on every
connection, `/healthz` included, and stops startup while any client in the clients
file lists none; do not set it without `HADES_MCP_BIND` either, and see
[Client certificates](../../docs/mcp-deployment.md#client-certificates).

**Uploaded files need a folder.** `HADES_MCP_USER_FILES_DIR` names it,
and without it the endpoint keeps no file. The folder must exist, belong to the
daemon's Unix user and have mode 0700, or the daemon refuses to start.

- System unit (`services/systemd/hades-daemon.service`): use
  `/var/lib/hades/user-files`. The unit's `StateDirectory` makes it with that owner
  and mode. The unit's `ProtectSystem=strict` leaves other places read-only for the
  daemon, so another folder needs a `ReadWritePaths=` override:
  [docs/mcp-deployment.md](../../docs/mcp-deployment.md) has the steps.
- User unit: make `~/.local/share/hades/user-files` by hand, and write its path out
  in full in `daemon.env`, where neither `~` nor `%h` is expanded:

  ```bash
  install -d -m 700 ~/.local/share/hades/user-files
  ```

Do not put it under `/tmp`. The system unit of the extractor has its own private
`/tmp` and would not see the files there. The limits, the layout and who can read the
files are in
[Each user's own folder](../../docs/mcp-deployment.md#each-users-own-folder). The
copies are in no database, so a backup of the databases does not hold them.

**An agent of a user gets its own entry.** `hades user agent add` makes it, with a token
or an identity folder of its own ([An agent of a user](#an-agent-of-a-user)). The agent's
calls log in to ArangoDB as its user, so HADES's own checks are all that keep it from
writing the user's graph. See
[Agent entries](../../docs/mcp-deployment.md#agent-entries).

**Binding is not reaching.** If the host runs a firewall, a bind to a
non-loopback address still needs that port opened, and testing from the server
will not tell you — loopback traffic bypasses the filter, so the endpoint
answers locally while every other machine times out. Open it for your local
subnet only, never globally, with whatever your distribution provides (`ufw`,
`firewall-cmd`, `nft`). Then verify from the machine that will actually
connect, not from the server.

## Users: one account and one database for each client

`hades user` gives an MCP client its own ArangoDB account and its own database, and
writes the files the daemon reads for it. Each user has exactly one account and holds
one database at most. What the daemon does with them is in
[Client accounts](../../docs/mcp-deployment.md#client-accounts-one-database-for-each-client).

| Command | What it does |
|---|---|
| `hades user add` | makes a user: the account, the database, the files |
| `hades user list` | shows every user, and what differs from what ArangoDB holds |
| `hades user transfer` | gives a user's database to another user |
| `hades user rotate` | gives a user a new token, or a new certificate with its token. Also a new password |
| `hades user remove` | deletes a user, and the entries of its agents. Its database stays |
| `hades user agent add` | makes an agent of a user: an entry with its own token or certificate |
| `hades user agent remove` | takes an agent's entry out. Its user stays |

These are manual steps. They are CLI commands only: the daemon and the MCP endpoint
have none of them.

**Who runs it, and against what.** Run it as root, on the backend host, against
ArangoDB's own socket. That is `/run/arangodb3/arangodb.sock` unless `--arango-socket`
names another. A socket that the config names as `database.sockets.readonly` or
`database.sockets.readwrite` (or `ARANGO_RO_SOCKET`, `ARANGO_RW_SOCKET`) is refused
before the root password is read, with `fallback` on or off, because it may be a
proxy's. A link to one is refused too. Only `/run/arangodb3/arangodb.sock`, or a link to
it, may be named there and still be used here. If ArangoDB's own socket is somewhere else
and the config names it, run the command with a config that does not. The command cannot tell a proxy
that the config does not name: it sends the root password to whatever listens on the
socket and does not check who owns it. Both proxies refuse `/_api/user`, and the command
then tells you to give ArangoDB's own socket. The grants it sets
bind only while ArangoDB's logins are on for the socket (see **Order** in
[Proxy-only ArangoDB](#proxy-only-arangodb)).

**Files and folders it trusts.** What these files say decides which account is deleted
and which database is opened, so the command refuses to run when somebody else could
have written them:

| Path | Owner and group | Mode | Refused when |
|---|---|---|---|
| the folder that holds the clients file, here `/etc/hades` | `root`, any group | `0750` or `0755` | root does not own it, or its group or others can write it (`0770`, `0775`) |
| the clients file, here `/etc/hades/mcp-clients.yaml` | `root:hades` | `0640` | the same, or it is a link |
| the users folder, `/etc/hades/users` | `root:hades` | `0750` | the same, or others have any permission, or it is a link |

The daemon runs as `hades`, so with mode `0750` the group of `/etc/hades` must be
`hades`. The command does not check the folders above these. Root must own them too,
and nobody else may write them.

Everything belongs to the user who runs the command. That is root here. A daemon that
runs as an ordinary user works too, when that user also owns the files, runs
`hades user` and can open ArangoDB's own socket. A mix does not: `sudo hades user`
refuses files that an ordinary user owns. An ordinary user who runs the command on
root's files is refused too. The message ends in `run this command as root`, or says
that the folder `cannot be read` when its mode keeps that user out.

**Set up once.**

1. Look at the folder of the clients file, before the first `hades user add`:

   ```sh
   stat -c '%U:%G %a' /etc/hades
   ```

   If root does not own it, run `chown root /etc/hades`. If its group or others can
   write it, run `chmod g-w,o-w /etc/hades`.

   If the daemon reads a clients file in another place today, move that file to
   `/etc/hades/mcp-clients.yaml` now, and do step 3 before the daemon starts again.
   Without the move, the first `hades user add` makes a new file, and after the restart
   the daemon refuses every client that is only in the old one. Read every entry in a
   file that is there already, then give it `chown root:hades` and `chmod 0640`. If
   there is none anywhere, the first `hades user add` makes it.

2. Make the users folder. The command never makes it:

   ```sh
   install -d -o root -g hades -m 0750 /etc/hades/users
   ```

3. In the daemon's environment file, beside `HADES_MCP_BIND` and the rest of the MCP
   settings:

   ```sh
   HADES_MCP_CLIENTS_FILE=/etc/hades/mcp-clients.yaml
   HADES_MCP_USERS_DIR=/etc/hades/users
   ```

   Add `HADES_MCP_REQUIRE_ACCOUNTS=true` once every entry of the clients file has an
   account. With it, one entry without an `arango_user` stops the daemon at startup.

**Before each use, open one root shell** (`bash`) and stay in it, because `sudo` does not
normally pass exported variables on. Name the config, so that a `hades.yaml` in the
folder you stand in is not read instead of it. If `/etc/hades/hades.yaml` does not
exist, leave that line out and stand in a folder that holds no `hades.yaml`:

```sh
export HADES_CONFIG=/etc/hades/hades.yaml
```

Give the root password without leaving it in the shell history. `read` shows nothing
while you type:

```sh
IFS= read -rs ARANGO_ROOT_PASSWORD
export ARANGO_ROOT_PASSWORD
```

Or name a file that holds it with `--root-password-file`. The file must give group and
others no permission (mode `0600`). Give one of the two: both together are refused. A
password typed as an argument is refused too, and then has to be changed, because it is
in the history. Run `unset ARANGO_ROOT_PASSWORD` when you are done.

**Add a user.** Stand in a folder that only root can write, because the token file is
written there:

```sh
hades user add laptop --db laptop_kb --tier provision --token-file ./laptop.token --clients-file /etc/hades/mcp-clients.yaml --users-dir /etc/hades/users
```

Every `hades user` command needs the two path flags. These variables stand in for them,
and the commands below leave the flags out:

```sh
export HADES_MCP_CLIENTS_FILE=/etc/hades/mcp-clients.yaml
export HADES_MCP_USERS_DIR=/etc/hades/users
```

This makes a token alone. To give the client a certificate too, see
**A user with a client certificate** below.

- The name is the client's name and the account's name. It is 1 to 32 characters of
  `a-z`, `0-9`, `-` and `_`, starting with a letter or digit. `root`, `hades` and the
  shared account are refused.
- `--db` must be typed. `HADES_DATABASE` is not used here. A database name starts with a
  letter and is 1 to 64 characters of `A-Z`, `a-z`, `0-9`, `-` and `_`.
- `--tier` is `read` unless you give it. A `provision` user stops the daemon at startup
  on an endpoint without `--mcp-db-prefix` and `--mcp-ingest-root`.
- The database gets the built-in schema for code. `--schema` names another schema file.
- `--service-account` names the ArangoDB account the daemon itself uses, when that is
  not `hades`. Give it to every `hades user` command then: it is the account that is
  shut out of the new database.

It makes these, in this order:

1. The ArangoDB account, with a random password.
2. The password file, `/etc/hades/users/laptop.password`.
3. An explicit `none` for the shared account on `laptop_kb`, and only then the database.
   The shared account holds `rw` on `_system`, which in ArangoDB 3.12 reaches every
   database without an explicit grant, so the other order would leave it open for a
   moment.
4. The schema.
5. The mark, a document in the database that says this command made it and for whom
   ([The mark](../../docs/mcp-deployment.md#the-mark)).
6. The grants: `none` for the shared account again, `rw` for the user on its database
   and `none` on `_system`. It then reads them back, and stops if one is not right.
7. The token file or the identity folder, then the user's entry in the clients file.

It never takes over an account or a database that it did not make. One that is there
already is refused, and nothing is changed. So is a name that the clients file holds
already. To make a user of a client that is on the shared login today, take its entry
out of the clients file by hand first. If it was the only entry, leave the line
`clients: []` or delete the file: a file with nothing in it is refused. The client gets
a new token and a new, empty database.

The token file is the only copy of the token, because the clients file holds a hash.
Carry it to the client, then delete it. Then restart the daemon, which reads these
files only when it starts (`systemctl --user` for a user unit):

```sh
systemctl restart hades-daemon
```

An entry made with `--token-file` lists no certificate. A daemon with
`HADES_MCP_REQUIRE_CLIENT_CERTS` on refuses to start with such an entry, and `add` says
so on stderr. `transfer --new` makes such an entry too. Give the user a certificate
before the restart: `hades user rotate <name> --identity-dir <folder>`.

**A user with a client certificate.** Read
[Client certificates](../../docs/mcp-deployment.md#client-certificates) first: from the
restart on, the client is refused until it presents the certificate. `--identity-dir`
stands in place of `--token-file`, and one of the two must be given:

```sh
install -d -o root -g root -m 0700 /var/lib/hades-identities
export HADES_MCP_TLS_CERT=/etc/hades/mcp-tls.crt    # the same file as in the daemon's settings
hades user add reader --db reader_kb --identity-dir /var/lib/hades-identities/reader
```

It makes the folder with everything the client needs, and writes both hashes and the end
date into the entry:

| File | Mode | What it is |
|---|---|---|
| `client.crt` | `0600` | the client's certificate. It names the client and nothing else, and states a lifetime of 825 days |
| `client.key` | `0600` | its private key. The backend host keeps no other copy |
| `client.token` | `0600` | the bearer token that belongs to the certificate |
| `endpoint.crt` | `0644` | a copy of the endpoint's certificate |

- `--endpoint-cert <file>` or `HADES_MCP_TLS_CERT` names the endpoint's certificate. A
  file that also holds a private key is refused, because the copy leaves this host.
- The folder itself is mode `0700` and must not exist. The one it goes in must exist,
  and it is not made. Only the user who runs the command may be able to write there.
  Use a place that root owns all the way up, as above: the command checks only the
  folder directly above, not the ones above that.
- A filesystem that keeps no file modes, such as vfat, is refused. So a USB stick with
  one is no place for the folder.
- Everything in the folder belongs to the user who ran the command, normally root.
  Carry it to the client as root, over a connection that nobody else can read, and give
  the copy there to the user who runs the client, with the same modes. Then delete the
  folder on this host. The clients file holds hashes only, so a lost folder cannot be
  made again: rotate.
- A command that is killed while it writes the folder can leave
  `.<name>.<16 hex digits>.new` beside it. That may hold a key and a token that no entry
  lists, so they open nothing. No command removes it. Delete it by hand.

**An `add` that stopped.** Run the same command again. The setup record in the users
folder says what is done, and the second run finishes the rest. Give it the same
database, tier, schema and shared account: another one is refused, and the message
gives the database, tier and shared account it was started with.

If the first run had made the token file or the identity folder, the second one uses it.
An `endpoint.crt` in the folder that is not a copy of the certificate given now is
replaced. No other file there ever is.

If the token file or the folder is gone, the second run makes a new pair, and the first
one stops working at the next restart of the daemon. So do not carry the folder to the
user's machine before the command has ended well.

If the certificate fields of the new entry were changed by hand before the second run,
that run leaves the entry as it is, finishes the setup and makes no token and no
certificate. The report then shows the fields of the entry, with `token_file` and
`identity_dir` null, and stderr says it too.

The record also holds the id that ArangoDB gave the database. A database that was dropped
and made again under the same name has another id. The second run refuses it, writes
nothing into it and says that it `is not the one that this setup made`. The message also
gives the command that clears the setup. Keep that database: this setup did not make it.

One stop cannot be finished that way: the first run asked ArangoDB for the account or
the database and never recorded the answer, or it could not read the id of the new
database, and the account or database exists now. The second run then says
`It exists now, and this command cannot tell who made it.` Clear the setup. Run this
only when a message tells you to, because the same command also deletes a finished user:

```sh
hades user remove laptop --force
```

Most other refusals of a second run that need this say so and print the command.
`exists and this command did not make it` does not: something else has taken that name
since. Clear the setup the same way, keep what has the name, and use another one.

The clearing drops no database. Its report names under `left_for_the_operator` what it
could not prove to be the setup's. An entry has one of four forms:

- `account 'x' holds ... on database 'y'` is about a grant. The account belongs to
  another user. **Never delete it.** Set the grant to `none` (see **Put a grant right**
  below). A `transfer` that stopped may have left it. If that user is to have the
  database, run that transfer again after this: it sets the grant itself. It is refused
  when it cannot use the mark of the database, and then the grant stays `none`.
- `account 'x' reaches database 'y': it holds ...` is also about another user's account.
  **Never delete it.** It has no grant on the database itself and gets in through its
  grant on `*` or on `_system`. Either one, `ro` or `rw`, covers every database without
  its own. No `hades user` command gives such a grant. Set `none` for the account on
  this one database, in the same way.
- `account 'x'` is an account that the stopped setup may have made.
- `database 'y'` is a database that the stopped setup may have made.

For the last two, find out whose it is before you do anything. **Nothing proves that the
setup made it.** You can only find signs that it did not. First look in the clients
file: when an entry has the account as its `arango_user`, or the database as its
`default_db`, keep it. Then ask ArangoDB. These lines only read, and `curl` asks for
root's password.

The grants of the account:

```sh
curl -s --unix-socket /run/arangodb3/arangodb.sock -u root "http://localhost/_api/user/<account>/database?full=true"
```

The setup stopped before it set a grant for the account. So each `permission` directly
under a database or under `*` must be `undefined` or `none`. With an `rw` or `ro`
there, somebody uses the account: keep it.

The mark and the collections of the database:

```sh
curl -s --unix-socket /run/arangodb3/arangodb.sock -u root "http://localhost/_db/<database>/_api/document/hades_user_mark/mark"
curl -s --unix-socket /run/arangodb3/arangodb.sock -u root "http://localhost/_db/<database>/_api/collection"
```

The first must answer with code 404. A mark that is there is not this setup's: keep the
database. In the second, look at each `name`. What it must show depends on the reason
that stderr gives for the entry:

- `Nothing proves that the stopped setup ... made it`: the setup stopped before the
  schema, so every name starts with `_`. With any other name there, keep the database.
- `It carries no valid mark of the stopped setup ...`: `hades_schema`, `hades_user_mark`
  and the collections that the schema file names may be there too. Without `--schema`,
  that file is `config/schemas/codebase.yaml` of the repository. With any other name, or
  with documents in one that the schema file names, keep the database.
  (`hades_schema` holds some by itself.) This line counts the documents of one
  collection:

  ```sh
  curl -s --unix-socket /run/arangodb3/arangodb.sock -u root "http://localhost/_db/<database>/_api/collection/<collection>/count"
  ```

An empty answer is no proof either: somebody may have made the thing a moment ago. When
in doubt, keep it, and run `add` with another name. A delete cannot be undone. HADES never
runs the next two lines itself, and no HADES command drops a database. Only when you know
that the stopped setup made the thing, delete it as ArangoDB's root:

```sh
curl -s --unix-socket /run/arangodb3/arangodb.sock -u root -X DELETE "http://localhost/_api/user/<account>"
curl -s --unix-socket /run/arangodb3/arangodb.sock -u root -X DELETE "http://localhost/_api/database/<database>"
```

If the database is somebody else's, keep it. The stopped run may have set `none` for the
shared account on it. If the daemon needs that database, set the grant it must have
(see **Put a grant right** below).

Delete the token file of the cleared setup, if there is one, before you run `add` again:
a token file that is there already is refused. If the database is still there,
`add` refuses its name until you drop it. When the report has it in `database_left`,
a `transfer` can also give it to a user.

**List the users.**

```sh
hades user list
```

It changes nothing and takes no lock. It opens only the databases that the entries with
an account name. `--files-only` checks the files alone and needs no root password, but
it needs the same user as the other commands. The report holds:

| Field | What it holds |
|---|---|
| `users` | each user's name, tier, account and database, its `cert_sha256`, `cert_not_after` and `cert_days_left` (null when the entry lists none), the names of its `agents`, and `differs` |
| `agents` | each agent's name, the user it is an agent of (`agent_of`), the same three certificate fields, and `differs`, which holds only a certificate past its date |
| `other_clients` | the entries with neither an account nor an `agent_of`, which this command does not manage |
| `unfinished_setups` | setups that stopped, or that are running now |
| `ownerless_databases` | databases whose user was removed |
| `problems` | a missing clients file, or a record in the users folder that cannot be used |
| `arango_checked` | `false` with `--files-only` |

Each line in `differs` is one thing that is not as it must be. A `transfer` or a
`remove` that stopped leaves lines of several kinds. If one did, run the same command
again and list again, before you set a grant or a password by hand. The usual lines:

| The line says | What it means |
|---|---|
| `holds ..., expected ...` | a grant is wrong. For the shared account on a user's database, that means the database is open to the daemon's own login. If no `transfer` stopped, put the grant right, below |
| `login refused with the password in ...` | the password in that file is wrong, or the account has no access to its database. If a `holds` line says that the account does not hold `rw` there, put that right first: a new password does not help. If not, `hades user rotate <name> --password` makes a new one |
| `password file ... is missing`, or cannot be used | the daemon will not start with it. The same `rotate` writes a new file |
| `account ... does not exist` | a `remove` stopped, or the account was deleted outside this command. `remove` clears the rest of the user, and a `transfer` can then give its database to a new one |
| `the mark of ...`, or `carries no user mark` | the mark names somebody else or nobody, is missing or cannot be read. If no command stopped, see below |
| `certificate past its stated end date ...` | the endpoint still accepts the certificate, and nothing stops it. `hades user rotate <name> --identity-dir <folder>` makes a new one. `cert_days_left` is below zero from the day after that date |

A line about the mark that no stopped command explains usually has one of two causes. The
database was dropped by hand: then `hades user remove <name> --force` clears the user. Or
the user, who holds `rw`, changed the mark. That gives nobody access, but a `transfer` can
refuse the database. When the mark only names the wrong owner or none, root can set its
`owner` back to the user's name. No `hades user` command repairs a mark that is missing or
cannot be read.

The command exits with 0 only when the listing is complete and every `differs` and
`problems` is empty. An unfinished setup or a database without an owner alone does not
change that. In every other case the exit code is not 0, so a script can go by it:

- It found something: the report is on stdout, with `success: false` in the JSON formats.
- It could not begin: nothing is on stdout, and the reason is on stderr. That is so with
  a missing or wrong root password, a socket that does not answer, that is a proxy's or
  that the config names as a route, and a users folder that is missing or refused.
- It stopped while listing, as at a clients file that is refused: the report on stdout
  holds only `error`, and the reason is on stderr too.

`-f table` prints the `users` rows only. Every difference, problem, unfinished setup and
database without an owner is also one line on stderr, in every format. For the
`other_clients`, and for the certificates of the `agents`, use `-f json`.

An unfinished setup is not always a stopped one. A `hades user add` or a
`hades user transfer --new` that is running now shows the same way. Check that none is
running before you clear it. A user that holds no database gets no login check.

**Put a grant right.** Set it as ArangoDB's root. This one shuts the shared account out
of `laptop_kb` again:

```sh
curl -s --unix-socket /run/arangodb3/arangodb.sock -u root -X PUT -H 'Content-Type: application/json' -d '{"grant":"none"}' "http://localhost/_api/user/hades/database/laptop_kb"
```

The path names the account, then the database. `hades` is the shared account here: with
another `--service-account`, put that name there. The other grants are `ro` and `rw`.
Where a line says `expected no grant`, set `none`. An explicit `none` on one database
closes it also to an account that gets in through a grant on `*` or on `_system`.
Always set a grant and never remove the shared account's: without an explicit grant it
has full access through `_system`.

**A new machine takes over.** This makes the user `desk` and gives it the database of
`laptop`. Without `--tier` the new user gets `read`:

```sh
hades user transfer --db laptop_kb --to desk --new --tier provision --token-file ./desk.token
```

Then carry the token over, delete the file and restart the daemon, as after `add`. The
new user is made first. Then the old one loses its access before the new one gets any.
The old user keeps its account and its entry and holds no database, so every call it
makes is refused. Remove it when it is no longer needed. Any other user in the clients
file whose account reaches the database gets an explicit `none` on it.
Leave out `--new`, `--tier` and `--token-file` when `desk` is already a user that holds
no database.

An agent stays with its user and does not move with the database. An agent of `laptop`
keeps its entry and its token, and reaches nothing, as `laptop` does. It would reach the
next database that `laptop` gets. An agent of `desk` reads `laptop_kb` from the restart
on, and writes workspaces in it. The report names both kinds, in
`agents_without_database` and `agents_with_access`, and each has a line on stderr.

`transfer` opens only a database that the clients file gives to a user, or that a
left-database record names (see **Remove a user**). For any other it says
`so this command does not open it. Nothing was changed.`

A transfer that stopped is finished by the same command, with one exception. With
`--new`, it can stop while the account is being made. The second run then says
`It exists now, and this command cannot tell who made it.` The database has not moved.
Clear the setup with `hades user remove desk --force`. That leaves the account `desk`,
and the name is refused while it is there. Check it as under **An `add` that stopped**,
or run the transfer with another new name.

If the transfer stopped at the mark, the message says who holds the database now. Where
the move can be taken back it gives the command: `To take the move back, run ...`.

**An entry written by hand counts as a user.** `remove` and `rotate` do not ask who wrote
an entry with an `arango_user`: they delete that account, or change its password. They
refuse `root`, `hades` and the account that `--service-account` names. A shared account
under any other name is not protected.

**A user that has agents.** An agent's token and certificate are its own. New ones for the
user do not change them, and they stay valid. stderr says so and names the agents, and
the report has the names in `agents_unchanged`. A new password reaches the agents too:
their calls log in with it from the restart on.

**After a theft**, rotate the user, and each agent that ran on the stolen machine:
`hades user rotate <agent> --identity-dir <folder>`, or `--token-file` for an agent
without a certificate. `hades user agent remove <agent>` ends one that is not needed any
more. Then restart the daemon at once: until then the old tokens still work.

**A lost token, or a reinstalled client.** This makes a new token. It needs no root
password:

```sh
hades user rotate laptop --token-file ./laptop-2.token
```

Carry the new token over, delete the file and restart the daemon, as after `add`. Until
the restart the old token works and the new one does not, so after a theft restart at
once. This is refused for a user whose entry lists a certificate: its token and its
certificate change together.

**A new certificate, or the first one.** This makes a new token and a new certificate,
in a new folder with the four files above. It needs no root password. It also needs
`HADES_MCP_TLS_CERT` or `--endpoint-cert`:

```sh
hades user rotate laptop --identity-dir /var/lib/hades-identities/laptop-2
```

1. Rotate. Both hashes change in the clients file at once.
2. Carry the new folder to the client. Do not point the client at it yet.
3. Restart the daemon. Before the restart only the old pair works, and after it only the
   new one. An old half with a new half never works.
4. Point the client at the new folder. It is refused between steps 3 and 4.
5. Delete the folder on this host, and the old one on the client.

**One limit.** A daemon that restarts by itself after step 1 makes the new pair live at
that moment, before the folder is carried. So do the steps in one go. After a theft,
restart right after step 1.

A user whose entry lists no certificate gets its first one in the same way. The old token
works until the restart, without a certificate.

A rotation that stopped is finished by the same command. The entry holds the old pair
until the clients file is saved. The second run uses the folder of the first and says so:
`resumed` is `true` in the report, and stderr says that the certificate and token are not
new. Only the folder of a stopped rotation is used. A folder that a client uses is
refused, and so is the folder of a pair that was rotated out, which never comes back into
force. A new token, or another folder, gives up the folder of a stopped rotation: delete
it then.

**A new password.** The client gets nothing new, because only the daemon uses the
password:

```sh
hades user rotate laptop --password
```

Restart the daemon right after it. ArangoDB takes only the new password, and the daemon
logs in with the old one until it restarts, so the user's calls, and those of its agents,
fail until then.

`--password` works in one run with `--token-file` or with `--identity-dir`, and the
password goes first. In the report, `password_rotated` and `token_rotated` are `true`,
`false` or `"unknown"`. With an identity folder, `token_rotated` is about the certificate
too, and `identity_dir`, `cert_sha256` and `cert_not_after` say what was made. `"unknown"`
means that the old secret may no longer work and that the new one may be lost. Run the
same command again, then restart the daemon. If the message names a token file to delete,
delete it first. A user whose setup is unfinished is refused.

The password is changed before the identity folder is written. So a disk that is full or
read-only, or a filesystem that keeps no modes, can stop the run with a new password and
the old certificate. Repair the cause, run the same command again without `--password`,
then restart the daemon.

**Remove a user.**

```sh
hades user remove laptop --force
```

Without `--force` it refuses, and says what it would delete. The ArangoDB account goes
first, then the password file and the entry. The entries of the user's agents go in the
same save, and `agents_removed` in the report names them. A removal that stopped is
finished by the
same command. Do not restart the daemon before it is finished: with the password file
gone and the entry still there, the daemon does not start, for any client. Then restart
the daemon. If no client is left, it does not start until one is added.

HADES drops no database. `laptop_kb` stays with no owner, the shared account keeps its
`none`, and only ArangoDB's root reaches it until a `transfer` gives it to a user,
unless the report names another account that does. The report does not name the account
of the nightly backups, which can read every database. When another user in the clients file
reaches it, the command sets an explicit `none` for that account on this one database,
also when the access comes from a grant, `ro` or `rw`, on `*` or on `_system`. It does so
only when it can read the mark and the mark names no other owner. If not, the report
names the account. The grants on `*` and `_system` are not changed, and `list` shows them
under `differs`. The command looks at no account that the clients file does not name. It
writes
`/etc/hades/users/laptop_kb.left.json`, the left-database record. It is how `transfer`
and `list` find the database later, so do not delete it while the database is there. If
you drop the database by hand, delete the record too, or `list` goes on naming it.

`remove` can finish and still leave something to you. Read these fields of its report.
Each one also has a line on stderr:

| Field | What it means when it is not empty |
|---|---|
| `left_for_the_operator` | accounts, databases or grants it did not touch, because nothing proves they were this user's. Check each as under **An `add` that stopped**, before you delete anything |
| `mark_not_written` | ArangoDB refused to change the mark of this database, so it still names the removed user. Root must repair the collection `hades_user_mark` there before a `transfer` |
| `mark_write_unknown` | ArangoDB answered that write with a server error, so the mark may still name the removed user. `transfer` can move the database whether or not the write was stored. If the transfer stops at the mark too, root must repair that collection first |
| `unreadable_mark` | the mark of this database is not one of this command's. `transfer` does not move it |
| `named_by_no_file` | no file names this database any more, so `transfer` does not open it |

**What it writes.**

| File | Mode | How long it stays |
|---|---|---|
| `<users folder>/<account>.password` | `0640`, the folder's group | until `remove` |
| `<users folder>/<name>.setup.json` | `0600` | until the setup is finished or cleared. It holds the id of the database that the setup made, and no secret |
| `<users folder>/<name>.rotate.json` | `0600` | while a rotation with `--identity-dir` runs, or after it stopped, until one is finished or the user or agent is removed. It holds hashes and a date, and no secret |
| `<users folder>/<database>.left.json` | `0600` | until a `transfer` of that database |
| `<users folder>/.lock` | `0600` | always. A second `hades user` command that changes something is refused while the first one runs. Anything else with that name, such as a link or a folder, is refused too: if no `hades user` command is running, remove it by hand |
| the clients file | `0640` and the users folder's group when it is new, else as it was | always |
| the token file | `0600` | until you delete it |
| the identity folder | `0700` | until you delete it. Its files are listed under **A user with a client certificate** |

A record that another user owns, or that group or others can write, is refused by name.
Do not trust it. Find out who wrote it, then remove it by hand. After that no command
knows what it named. For a setup record without a client entry, `add` refuses the names
that exist and `remove` finds no user: look at the account and the database with the
reads under **An `add` that stopped**. The signs there do not settle it here, because
this setup may have stopped at a later step, with its grants and its mark in place. When
in doubt, keep both. Without a rotation record, `rotate` does not use the folder of a
rotation that stopped: delete the folder and rotate again. For a left-database record, `transfer` does not open the
database any more.

The clients file is written whole each time. Entries made by hand are kept, with their
`agent_of` and certificate fields. Comments are not. Do not edit the file while a `hades user` command
runs, because the edit can be lost.

### An agent of a user

An agent is a client of its own that works for one user. It reads the user's database
and writes workspaces there, and nothing else. Neither command needs a root password,
because an agent has no ArangoDB account. They change files alone:

```sh
hades user agent add reader --of laptop --token-file ./reader.token
hades user agent add reader --of laptop --identity-dir /var/lib/hades-identities/reader
hades user agent remove reader
```

The first two are the two ways to add one, and one of the two flags must be given. The
rules for the token file and for the identity folder are those of `hades user add`: carry
it to the agent, delete it here, and restart the daemon. With
`HADES_MCP_REQUIRE_CLIENT_CERTS` on, use the identity folder.

- `add` is refused when the name is in the clients file, when `--of` does not name a user
  with an account, while the setup of either name is unfinished, and when something is at
  the path. A run that is refused, or whose save of the clients file fails, leaves no new
  token and no new key. A run that was killed can leave them. They open nothing: delete
  them, and run the command again.
- `remove` takes the entry out. The agent's token works until the restart, so after a
  theft restart at once.
- `hades user rotate reader --token-file` or `--identity-dir` gives an agent new
  credentials, as for a user. `--password` is refused, because an agent has none.
- `hades user remove` and `hades user transfer --to` refuse the name of an agent.

## Moving an endpoint from the shared login to accounts

This is for an endpoint whose clients are all on the shared login today. Each one becomes
a user, as [above](#users-one-account-and-one-database-for-each-client), and then
`--mcp-require-accounts` goes on. The old clients file is not edited. The users are made
into a new one, for example `/etc/hades/mcp-clients.new.yaml`, in the same folder.

**Why a new file.**

- The daemon reads the clients file only when it starts. A file that it does not read can
  be filled while it runs.
- A daemon with no users folder in its settings does not start with an entry that has an
  `arango_user`. With users in the live file, any restart before the switch would stop it.
- `hades user add` refuses a name that the file already holds. A client of today can keep
  its name in the new file.

Nothing copies the old entries over. After the switch their tokens get a 401, and each
client needs its new token.

**The order.**

1. Install the new binary beside the old one, under another name.
2. Keep a copy of the binary, the settings file (the daemon's environment file), the
   clients file and the revision file.
3. Make the users folder.
4. Make the users with the new binary, with `--clients-file` naming the new file. The
   first `add` makes the file. `hades user list` on it must then exit with 0. It exits
   non-zero when it finds a difference. Record each check database with
   `record-check-db` right after its `add`. After `remove` it cannot be recorded any
   more.
5. Prove the wall on the sockets, with each user's own login.
6. Carry each token to its client as a file of mode 0600, then delete it on the server.
7. Switch.
8. Prove the wall over MCP
   ([Check the wall over MCP](../../docs/mcp-deployment.md#check-the-wall-over-mcp)).
9. Remove the check users, then restart the daemon. These are users that you made only
   for steps 5 and 8.

A `hades user rotate` in the new file before the switch needs no restart of its own,
because the switch restarts the daemon. After the switch, restart the daemon after each
`rotate`. The new token does not count before that.

**The switch is four changes and one restart:**

- the new binary replaces the old one
- the users' clients file replaces the live one
- the settings file gets `HADES_MCP_USERS_DIR` and `HADES_MCP_REQUIRE_ACCOUNTS=true`
- the revision file gets the new revision

With `--mcp-require-accounts`, an entry without an `arango_user` stops the daemon at
startup, and the error names the client. The Unix socket is down with it.

A restart of the daemon ends an ingest that a client started. Wait for a running ingest
to end before each restart.

**The rollback puts the same four files back**, from the copies of step 2. Put the clients
file back first and the binary after it, so that the old binary never starts with the
users' clients file. After a rollback each client needs its old token again, so keep the
old tokens until you no longer need the way back.

Run `systemctl reset-failed hades-daemon` before the restart, in the switch and in the
rollback. The shipped unit allows three starts in five minutes, and a daemon that used
them up is refused a manual start too.

**The scripts.** `deploy/s36/switch.sh`, `deploy/s36/rollback.sh` and the launcher
`deploy/s36/run.sh` do the switch and the rollback for the deploy that
[its runbook](../../docs/superpowers/plans/2026-12-24-s36-deploy-g7.md) describes. They
name fixed paths, expect copies ending in `.pre-s36` and use `restorecon`. Read them
before you use them anywhere else. The first two run only inside a transient unit that
`run.sh` starts, so a dropped session does not stop them.
`scripts/check_runbook_block.py` only reads. It says whether a file is equal to one block
of a runbook at a named commit.

**`scripts/arango_login.py`** talks to ArangoDB with a login whose password is in a file.
Run it with `python3 -I`. It has four modes:

| Mode | What it does |
|---|---|
| `get` | sends one GET. It exits 0 for any HTTP answer, a refusal too, so read the answer |
| `wall` | tries every login you list against the database of every login you list, on every socket you list |
| `record-check-db` | adds a check database and the id from its mark to a list file |
| `drop-check-db` | drops one check database that is on that list, as ArangoDB's `root` |

A password is on no command line and in no environment. Where `curl` runs, the password
reaches it only on standard input. `drop-check-db` sends its last check of the mark and
its DELETE itself, from Python, over one connection. Only a 200 with the revision that it
read before lets the DELETE go.

You give the database with `--name`, and that name must be on the list. The name starts
with `zz_`, the mark has no owner, and the id in the mark is the one on the list. So
`hades user remove` comes before the drop. Record each check database right after its
`add`: `record-check-db` needs a mark that names the user, and after `remove` the mark
names nobody. A database that was not recorded cannot be dropped with this script.
Start a new list for each run, because the script cannot tell an old line from a new one.
Run it once with `--dry-run` and read the report. ArangoDB has no conditional drop, so a
change of the mark between the last check and the DELETE is not seen. If the DELETE gets
no answer, look whether the database is still there.

**`scripts/trace_user_list.py --hades <binary>`** runs `hades user list` of that binary
against a fake ArangoDB on a socket in a temp folder. It reports which databases the
command opened, and fails when the command opens one that no entry names. It reaches no
ArangoDB.

**Afterwards.** `hades user remove` leaves the database, and the `hades` command drops no
database. After a drop of a check database, delete its left-database record, or
`hades user list` goes on naming it. `add` shuts the shared account out before it makes
the database, so a new database is never open to it. Finish or remove an `add` that
stopped before you leave. Both are described
[above](#users-one-account-and-one-database-for-each-client).

## Configuration traps worth knowing before you hit them

**`EnvironmentFile` wants bare `KEY=value`.** systemd silently discards any
line carrying an `export` prefix, and `systemctl show -p Environment` will not
reveal the problem, because it reports only inline `Environment=` directives
and never expands `EnvironmentFile=`. Check `/proc/<pid>/environ` instead. Keep
a separate shell-sourced file with `export` lines if you want one for
interactive use.

**`experimental-vector-index = true`** must be set in `arangod.conf` or the
faiss-backed vector index is unavailable. Without it HADES reports each build as
`failed` with the server's message, search stays on the exact scan, and a search of
more than 100,000 vectors is refused. ArangoDB 3.12.11 still accepts this spelling
and logs at startup that the option has been renamed to `vector-index`. The template
here and the test runner use the old spelling. The
[install notes](../../docs/archive/installation-thinkpad.md#database-initialization) for a
3.12.12.1 build use `vector-index`, and so does `scripts/verify_workspace_backup.py`.
Which release brought the new one is not recorded here. The s32 plan says that
ArangoDB does not let the option be switched off again once it is on. HADES has not tested that.

**The embedder's token ceiling is hardware, not preference.** See
`services/embedding/jina_v4.py` for the measurements. jina v4 advertises
32768, which is an architectural limit rather than what fits on a given card,
and batch size multiplies activation pressure. An OOM during ingest usually
means lower the batch size rather than doubt the ceiling.
`HADES_EMBEDDER_MIN_FREE_VRAM_MIB` sets a flat floor when you want a busy GPU
refused up front rather than discovered mid-request.

**Restrict GPU visibility at the driver level** rather than selecting a device
in the application, so other cards are invisible instead of merely unselected:

```
CUDA_VISIBLE_DEVICES=2
HADES_EMBEDDER_DEVICE=cuda:0    # relative to the above
```

## Vector index

Search goes through an ArangoDB vector index once a collection holds enough vectors
(s32). There is one index per vector collection (`embeddings`, `figure_embeddings`,
`codebase_embeddings`), on the field `embedding`, with the cosine metric. Its
dimension is read from the stored rows. Its name is `hades_vec_` plus the row count
at the build, then `_` and eight hex digits drawn for that one build, as in
`hades_vec_2048_5f0c91ab`. An index whose name ends after the row count, from an earlier
version, counts as HADES's own too. What a search does with it is in
[bounded retrieval](../../docs/bounded-retrieval.md#which-path-a-search-takes).

**Who builds it.** The last step of a tree ingest (`hades ingest <directory>`, and an
MCP `ingest_start` job over one) applies this rule to every vector collection, with
the login the ingest uses. `hades db create-index` applies it by hand. An ingest of
named files and `hades codebase ingest` do not. A managed database is skipped.

| State of the collection | What happens |
|---|---|
| No index, fewer rows than `vector_index.min_vectors` | Nothing |
| No index, that many rows or more | Build |
| Twice the rows of the last build, or more | Rebuild |
| Half the rows of the last build or fewer, still at or over the bar | Rebuild |
| Half the rows of the last build or fewer, under the bar | Drop |
| No rows | Drop |
| Anything else | Keep, and drop any other vector index on the field |

A vector index that HADES did not name does not count as an index here. It is
replaced at the next build, and until then searches scan with `index_mismatch`.

| Command | What it does |
|---|---|
| `hades db create-index [-c C] [--force]` | Applies the rule to one vector collection, or to all. `--force` builds now, also under the bar, but never over zero rows |
| `hades db index-status [-c C]` | Shows for each collection the rows, the index, the rows it was trained on, its lists, dimension and training state, any other vector index on the field, and the action the rule would take. Changes nothing |
| `hades db index-verify [-c C] [--probes N] [-n N] [--min-overlap X]` | Ranks stored vectors of one collection both ways and compares the answers. Without `-c` that is `embeddings`, see below. Changes nothing |

| Config key | Default | Meaning |
|---|---|---|
| `vector_index.min_vectors` | 2000 | The bar: vectors one collection must hold before it gets an index |
| `vector_index.probe_percent` | 40 | Least share of the index's lists a query probes, held to 1-100. A large limit on a small collection probes more |

**Access.** The create and drop calls go through the read-write route. The s32 design
quotes the ArangoDB documentation: creating an index needs Administrate access to the
database, which is the `rw` grant.

**`pending`.** A call waits up to 110 seconds for a build. When the build takes longer
the report says `pending`, and the server keeps building. `hades db index-status`
shows the training state. If there was an older index, it stays beside the new one
until `hades db create-index` runs again or the next tree ingest ends.

**One collection can take about 330 seconds.** A call that finds an unfinished build
waits for it first, for up to 110 seconds. Before its own build it reads the model and
the dimension of every row, for up to 110 seconds more. Then it waits up to 110 seconds
for that build. When the read takes longer than its 110 seconds, the report is `failed`
with `request timed out after 110s`, and no build starts.

**An index listed as `unusable` is not yet a failure.** ArangoDB 3.12.11 lists every
new index that way at first (one to two seconds in the test runs), with the message
`not enough training data for vector index`, and then trains it by itself.
HADES waits it out. An index that a later call finds, waits for, and still sees as `unusable` at the end of its wait is dropped,
and the report is `failed` with the server's message, or `untrained` without one.

**`--force` can leave a time with no index.** The definition of an index is its list
count, its default probe count, the metric and the dimension. The row count is not part
of it. So a forced rebuild can ask for the definition of the old index again, at an
unchanged row count and also after a small change of it. When the server hands back the old
index in place of a new one, HADES drops the old one and asks again. Searches then scan
until the new one is ready, and over 100,000 vectors they are refused. If that second
build fails, there is no index. When the new definition differs, the old index stays
until the new one is ready. A refused build leaves it in place.

**Several calls at once.** When more than one index that HADES named is ready, every call
keeps the same one, the one with the greatest number in its id, and drops the others. So
two calls do not each drop what the other keeps. A build can end after a newer one of
another call. Then its own index goes, and its report names the index that stays, also
when the other call has dropped it already. An index
that is still being built is left to the call that builds it. When its request fails, a
build drops only what that request left behind, which it knows by the name, and not an
index that is ready. Two ready indexes can be left for a time. Searches use them, and the
next `hades db create-index` or tree ingest keeps one. When the server answers a request
with the index another build has just made, the report names that index.

**Known limit: a clean-up can meet an index that has just become ready.** A call drops an
index that is still untrained at its deadline, or that a failed request left behind.
ArangoDB cannot be asked to drop an index only while it is untrained. So the index can
become ready between the last look and the drop. If another call drops the older index in
that same moment, the collection has no vector index. Search then compares every vector,
and over 100,000 vectors it is refused. No stored vector is lost. Run
`hades db create-index`, or the next tree ingest, to build the index again. To avoid it,
do not run two builds on one collection at once.

**`index-status` does not look at whether the database is managed.** There it can show
the action `build` where `create-index` answers `skipped`.

**`index-verify`** takes stored vectors, spread evenly in key order, as queries, so it
needs no embedder. It checks one collection per call. When `-c` is left out that is
`embeddings`, or the text vectors of the profile that `HADES_DEFAULT_COLLECTION` names
(`codebase_embeddings` for `codebase`). `--probes` is 1 to 200
(default 20) and is cut to the number of vectors. `--limit` is 1 to 1,000 (default 10). `--min-overlap` is 0.0 to 1.0 (default
0.95). Each probe costs one index query and one full scan. It exits non-zero when the
mean overlap is under the bar, or when the scan answered for the index on any probe,
and it leaves the index as it is. It is refused for a managed database
(`managed_database`), an empty collection (`no_vectors`), more than 100,000 vectors,
and a collection with no index a search would use, with the reason a search gives.
After the last probe it reads the index list again. When the vector indexes on the field
are not the ones it began with, it ends with an error that says the index changed during
the check, and gives no numbers. Run it again then.

**Known gap: searches scan while a new index trains.** During a rebuild both indexes
are listed. A search scans (`index_not_ready`) until the new one is ready. Over 100,000
vectors it is refused for that time. A scan that does not end in 60 seconds fails too, so
search can stop below 100,000 vectors. The size where that starts is not measured. When
both indexes are ready, searches use the index again, also while the old one is still
there.

**Known gap: the rule sees the row count, not the vectors.** After a change to another
model of the same vector length and a forced re-ingest, the rule answers `kept`, and
`hades db create-index --force` retrains the index on the new vectors. Until then a
search through the index may miss more rows, and the answer does not say so.

**Known gap: an index fixes the vector length.** On ArangoDB 3.12.11 a collection with
a vector index refuses a row whose vector has another length. So after a change to an
embedder of another dimension, `hades ingest --force` fails on those rows, the stored
rows stay, and the index is reported `kept`. `create-index --force` rebuilds at the
stored dimension. No command only drops the index.

**Look for an index HADES did not name first, while the rows are still there.** The
steps below drop only an index that HADES named. `hades db index-status -c <collection>`
lists the others in `other_vector_indexes`. If it lists any, run
`hades db create-index -c <collection> --force`. That builds an index of HADES's own and
drops every other vector index that was on the field. Go on when `index-status` shows an
index and an empty `other_vector_indexes`. On an empty collection no HADES command drops
an index HADES did not name, also not with `--force`. Only ArangoDB's own tools remove
it there, and until then step 3 fails on the new length.

What the commands do today:

1. `hades db truncate <collection> --force` deletes every row of the vector collection
   and leaves the index. It is a CLI command, with no daemon command or MCP tool.
2. `hades db create-index -c <collection>` then drops the index HADES named, because
   there are no rows.
3. `hades ingest <directory> --force` stores vectors of the new length. Without
   `--force` the unchanged files are skipped.

This holds for each vector collection apart. Searches of it find nothing from step 1
until its rows are back, and the vectors of a source that is no longer on disk are not
rebuilt. A database test truncates a collection, applies the rule as step 2 does, and
writes one row of another length. No test runs the three commands against a server.

## Proxy-only ArangoDB

By default HADES reaches ArangoDB directly. This section pins it to two proxy
sockets instead, so a compromised or mistaken `hades` can do only what the
proxies allow. The design and its reasons are in
`docs/specs/proxy-only-arango.md`. The proxies live in a separate repository
and are built and installed from its tagged release. These are manual steps,
run as root; nothing here is automated.

**Why the grants matter.** In ArangoDB 3.12, `rw` on `_system` is admin over
every database that has no explicit grant for the user. A wildcard `*` grant of
`none` does not stop it, and an explicit per-database `none` blocks reads but
the user can still drop that database through `_system`. `ro` on `_system` reads
every database that has no explicit grant for the user, and a `*` grant of `none`
does not stop that either. So give every database
HADES did not create an explicit `hades` grant (`ro` or `none`) when that
database is created. What stops `hades` dropping a database is the proxy
refusing database drop and every user or grant change, not the grant itself.

1. **Groups.** Create `arango-ro` and `arango-rw`. The proxy user
   (`arango-proxy`) joins `arangodb`, to open the server socket, and nothing
   else. No HADES process and no human account joins `arangodb` or
   `arango-proxy`: either would let it skip the proxy. Work the proxy refuses
   (dropping a database, user and grant changes, the web UI) is the operator's,
   run as root against the direct server socket.

   | Group | Members | Allows |
   |---|---|---|
   | `arangodb` | the ArangoDB service user and `arango-proxy` | open the server socket |
   | `arango-proxy` | the proxy user only | nothing beyond being the proxies' own group |
   | `arango-ro` | the HADES daemon (system unit: granted by the drop-in's `SupplementaryGroups=`, the account is not a member; user unit: the account), any read-only client | connect to the read-only proxy socket |
   | `arango-rw` | the HADES daemon (same rule as `arango-ro`) | connect to the read-write proxy socket |

2. **Socket modes.** The server socket is `0660` and group `arangodb`; each
   proxy socket is owned by `arango-proxy`, mode `0660`, with group `arango-ro`
   or `arango-rw`. The proxy runtime directories are `0755`, so the socket's own
   mode and group are the gate.

   | Socket | Group | Mode |
   |---|---|---|
   | `/run/arangodb3/arangodb.sock` | `arangodb` | `0660` |
   | `/run/arango-roproxy/readonly.sock` | `arango-ro` | `0660` |
   | `/run/arango-rwproxy/readwrite.sock` | `arango-rw` | `0660` |

3. **Proxy units.** Two system units, `arango-roproxy.service` and
   `arango-rwproxy.service`, adapted from the proxy repository's examples.
   These are the settings HADES depends on (spec 3.3):

   | | `arango-roproxy.service` | `arango-rwproxy.service` |
   |---|---|---|
   | `User=` / `Group=` | `arango-proxy` / `arango-proxy` | `arango-proxy` / `arango-proxy` |
   | `SupplementaryGroups=` | `arangodb arango-ro` | `arangodb arango-rw` |
   | `RuntimeDirectory=` | `arango-roproxy`, `RuntimeDirectoryMode=0755` | `arango-rwproxy`, `RuntimeDirectoryMode=0755` |
   | `LISTEN_SOCKET` | `/run/arango-roproxy/readonly.sock` | `/run/arango-rwproxy/readwrite.sock` |
   | `LISTEN_SOCKET_GROUP` | `arango-ro` | `arango-rw` |
   | `LISTEN_SOCKET_MODE` | `0660` | `0660` |
   | `UPSTREAM_SOCKET` | `/run/arangodb3/arangodb.sock` | `/run/arangodb3/arangodb.sock` |

   Both also set `UMask=0077`, `ReadWritePaths=/run/arangodb3`, `After=` and
   `Wants=` on the ArangoDB unit, and keep the examples' hardening
   (`RestrictAddressFamilies=AF_UNIX` and the rest). Use `Wants=`, not
   `Requires=`: with `Requires=` a stopped ArangoDB also stops the proxies and
   HADES then reports a missing socket, which names the wrong component. With
   `Wants=` the proxies answer `502` and HADES says ArangoDB is unreachable.

4. **HADES groups.** System units: leave the shipped
   `services/systemd/hades-daemon.service` as it is (it keeps
   `SupplementaryGroups=weaver-admin arangodb` for the default install) and
   install the drop-in `services/systemd/hades-daemon.service.d/proxy-only.conf`,
   which resets the line to `weaver-admin arango-ro arango-rw`. A drop-in
   survives an upgrade that reinstalls the unit, and the shipped unit cannot
   name the proxy groups because a host without them would fail to start the
   daemon (`216/GROUP`). Install it after step 1 has created the groups:

   ```sh
   install -d -m 755 /etc/systemd/system/hades-daemon.service.d
   install -m 644 services/systemd/hades-daemon.service.d/proxy-only.conf \
       /etc/systemd/system/hades-daemon.service.d/
   ```

   The drop-in takes `arangodb` out of the unit, not out of the `hades` user,
   and systemd also gives a service its user's own groups. The shipped
   `services/systemd/hades-sysusers.conf` adds `m hades arangodb` for the
   default install, so for proxy-only delete that line from
   `/etc/sysusers.d/hades.conf`, then take the user out of the group and
   restart:

   ```sh
   gpasswd -d hades arangodb
   systemctl daemon-reload
   systemctl restart hades-daemon
   ```

   A host that still runs the old `hades-viewer` unit must
   [remove it](#remove-the-old-viewer-from-the-backend-host) too. It runs as `hades`,
   and a running process keeps the groups it started with, so a viewer started
   before the group removal could still open the server socket.

   The extractor and trainer units carry no ArangoDB group in any install,
   because neither has an ArangoDB client. On a host that ran the older units,
   which listed `arangodb`, a running process keeps the groups it started with
   and the daemon restart does not reach it, so it could still open the server
   socket and bypass the proxies. The extractor reads untrusted documents, so
   install the current unit files and restart both if they are running:

   ```sh
   install -m 644 services/systemd/hades-extractor.service \
       services/systemd/hades-trainer.service /etc/systemd/system/
   systemctl daemon-reload
   systemctl try-restart hades-extractor hades-trainer
   ```

   User unit: add the account with
   `usermod -aG arango-ro,arango-rw <user>` and take it out of `arangodb`
   (`gpasswd -d <user> arangodb`). The user manager keeps the groups it started
   with, so run `systemctl restart user@<uid>` (or reboot).
   `systemctl --user daemon-reload` is not enough. Ingest jobs are spawned by
   the daemon and inherit its groups. The operator's own account joins
   `arango-ro` and `arango-rw` so interactive `hades` commands take the same
   route, and stays out of `arangodb`.

5. **HADES configuration.** In the daemon's environment file (see
   `daemon.env.example`), and the same three values under `database.sockets` in
   the operator's `hades.yaml`:

   ```sh
   ARANGO_RO_SOCKET=/run/arango-roproxy/readonly.sock
   ARANGO_RW_SOCKET=/run/arango-rwproxy/readwrite.sock
   ARANGO_SOCKET_FALLBACK=false
   ```

   With fallback off HADES uses exactly those two sockets: no borrowing, no
   direct socket, no TCP, and no existence check when the client is built, so a
   proxy that returns is used at the next request. An unset, relative or
   duplicated socket stops the daemon and every CLI command at startup. The
   daemon health-checks each route at startup and logs a `warn` for one that
   does not answer, but still starts.

**Proxy facts the HADES side relies on** (the proxy repository is
authoritative):

- A refusal is a `403` with header `X-Arango-Proxy: refused`; an unreachable
  ArangoDB is a `502` with `X-Arango-Proxy: upstream-unavailable`. HADES maps
  them to `PROXY_REFUSED` and `DATABASE_UNAVAILABLE`. A `403` without the header
  is ArangoDB's own and stays an ordinary API error.
- On `_system` the only write is database creation.
- Graph and stream-transaction writes need a `/_db/{db}` prefix. HADES always
  sends one.
- Every method on `/_api/user` and `/_admin` is refused on both proxies.
  Operators use the server socket for the web UI and for user and grant changes.

**Order.** ArangoDB is up with nothing on TCP, and `server.authentication` and
`server.authentication-unix-sockets` are on so grants apply on the socket.
Create the groups. Install, enable and start both proxies, then check the socket modes
and groups against step 2. Install the HADES build, set the configuration, and
restart the daemon.

**Check.** `hades status` (or `db.health`) reports
`arangodb.route`: `fallback` is `false` and each `socket` is the proxy path. A
copied template that still names the server socket shows there. Errors name the
cause: `DATABASE_UNAVAILABLE` means the socket is missing, refusing, or the
proxy cannot reach ArangoDB (retry later); `PROXY_REFUSED` means the proxy will
never allow that request (do not retry). For a system-unit install, also:

- `id hades` does not list `arangodb`. It need not list `arango-ro` or
  `arango-rw`: the drop-in grants those to the daemon process, not the account.
- The daemon's own groups include both proxy groups. `Groups:` holds numeric
  GIDs, so resolve them:

  ```sh
  pid=$(systemctl show -p MainPID --value hades-daemon)
  grep '^Groups:' /proc/$pid/status
  getent group arango-ro arango-rw
  ```

- No running extractor or trainer process holds the `arangodb` GID. For each
  of `hades-extractor` and `hades-trainer` that is running, repeat the `pid=` and
  `grep` lines with that unit name and compare the `Groups:` line with
  `getent group arangodb`.
- `systemctl show -p SupplementaryGroups hades-daemon` prints
  `SupplementaryGroups=weaver-admin arango-ro arango-rw`, with no `arangodb`.

**Known limit: per-file ingest failures carry no code.** An ingest that fails
as a whole (the run cannot start, or a step that stops it fails) prints
`error_code: <CODE>`, and `ingest.status` reports it. An ingest whose files
fail one by one finishes, reports the failures in its envelope, and exits
non-zero without an `error_code` line. So a proxy that dies partway through a
run leaves the job record failed but without `DATABASE_UNAVAILABLE`. Read
the per-file errors in the run's output for the cause.

## Install the front end on the laptop

`hades-viewer` runs on your own machine. It is a client of the MCP endpoint. That
machine needs no `hades` program, no ArangoDB and no ssh tunnel. The backend host
runs no viewer.

The steps are in an order that locks nobody out. A person's entry lists a
certificate only once the front end on that machine can present it.

Before you start:

- The backend's MCP endpoint listens on an address that the laptop can reach
  (`--mcp-bind`, see [MCP deployment](../../docs/mcp-deployment.md)).
- You are a [user](#users-one-account-and-one-database-for-each-client) with your own
  account and database. The examples use the user `laptop` and its agent `reader`.

### 1. Build and install the viewer, on the laptop

It needs [rustup](https://rustup.rs), a C compiler, `pkg-config` and the OpenSSL 3
headers ([Build the binary](../../docs/installation.md#1-build-the-binary) and the
steps before it). From a checkout of this repository:

```bash
cargo install --path crates/hades-frontend --locked
```

It installs `hades-viewer` alone, into Cargo's `bin` folder. To update, check out the
newer code and run the same command.

### 2. Make the identity folders, on the backend host

Each client gets its own folder, with its own certificate, key and token. Claude
Code gets an agent entry, and never your own entry. Run these as root, with the
variables of [the runbook](#users-one-account-and-one-database-for-each-client) set:

```sh
export HADES_MCP_TLS_CERT=/etc/hades/mcp-tls.crt   # the certificate the daemon serves
install -d -o root -g root -m 0700 /var/lib/hades-identities
hades user agent add reader --of laptop --identity-dir /var/lib/hades-identities/reader
```

Restart the daemon. Carry the `reader` folder to the laptop as step 3 says, set up Claude
Code with it (step 5) and make one tool call. The entry is new, so nothing that works today depends on it. This also
shows that Claude Code presents its certificate to this endpoint.

Then make your own folder. It gives your entry a new token too, so whatever uses the
old token stops at the restart:

```sh
hades user rotate laptop --identity-dir /var/lib/hades-identities/laptop
```

Restart the daemon again. From now on your entry is refused without its certificate.
Read [Turn it on without a lockout](../../docs/mcp-deployment.md#turn-it-on-without-a-lockout)
for what each restart should show and the way back. Then carry the `laptop` folder over.

### 3. Carry the folders to the laptop

This is done twice: the `reader` folder before the test in step 2, and the `laptop`
folder after your entry got its new token.

Use a connection that nobody else can read. Keep the two folders apart. Give each to
your own user, with mode `0700`. `client.crt`, `client.key` and `client.token` have
mode `0600`. Delete a folder on the backend host once its client was seen to work.

### 4. Start the viewer

```bash
hades-viewer serve --mcp-endpoint https://<backend-host>:10443/mcp \
  --identity-dir <laptop-identity-folder>
```

It prints one link. Open it in a browser on the laptop. `HADES_MCP_ENDPOINT` and
`HADES_IDENTITY_DIR` give the same two settings. There is no unit file for it: each
start prints a new link. See
[Knowledge workspace](../../docs/frontend-workspace.md#start-the-workspace).

### 5. Set up Claude Code

Claude Code uses the agent's folder, not yours.

- Set `NODE_EXTRA_CA_CERTS`, `CLAUDE_CODE_CLIENT_CERT` and `CLAUDE_CODE_CLIENT_KEY`
  to `endpoint.crt`, `client.crt` and `client.key`
  ([Claude Code](../../docs/mcp-deployment.md#claude-code)).
- Register the endpoint with the headers helper
  [`deploy/client/hades-mcp-headers`](../client/hades-mcp-headers), and give it the
  agent's `client.token`:

  ```bash
  claude mcp add-json hades '{"type":"http","url":"https://<backend-host>:10443/mcp","headersHelper":"<checkout>/deploy/client/hades-mcp-headers <agent-identity-folder>/client.token"}' --scope user
  ```

Both folders belong to your user on the laptop. Two entries stop an accident and a
confused agent. They do not stop a hostile program that runs as you.

### 6. Check both

Make one tool call from Claude Code, and open a document in the viewer. The backend's
log shows a `mcp tool call` line with `caller=reader` and one with `caller=laptop`.

When every entry of the clients file lists a certificate and each client was seen to
work, turn on `--mcp-require-client-certs`
([the last part of the roll-in](../../docs/mcp-deployment.md#turn-it-on-without-a-lockout)).

### Remove the old viewer from the backend host

Skip this on a host that never ran `hades-viewer.service`. Do it after the viewer on
the laptop works. As root:

```sh
systemctl disable --now hades-viewer &&
  rm -f /etc/systemd/system/hades-viewer.service /usr/local/bin/hades-viewer \
    /etc/hades/viewer.conf /etc/hades/viewer-password &&
  systemctl daemon-reload
ss -ltn 'sport = :8088'
```

The last command must list no socket. On the laptop, end the old
`ssh -L 127.0.0.1:8088:...` command and take it out of any script that starts it.

## Backups and the plain export

- **When.** Two system timers on the backend host: `hades-backup` copies every
  database at 03:15, and `hades-backup-check` looks at 09:00 and after a boot for a
  fresh good backup of each. When either fails, `hades-backup-alert@` reports it.
- **How.** The job uses ArangoDB's own socket and not the proxies. It logs in as
  `hades_backup`, an account that can read every database and write to none.
- **Where.** `/var/backups/hades`, on a disk of its own by default: the dumps
  under `runs/`, and the newest plain export of each database under `export/`. A
  file under `unfinished-restores/` marks a restore that did not end well. No run
  backs that database up or deletes its older backups while the mark is there.
- **Who can read them.** Only root. Folders are `0700` and files `0600`.
- **After a database is deleted.** Its newest good backup and its export stay until a
  person removes them. That holds for the database of a removed user too. **Do not use
  the name again before you have what you need from them.** A new database under the
  same name, also one that `hades user add` makes, counts as the old one: the next run
  replaces the export, and the new backups push the old ones out.
- **Runbook.** Install, daily use, restore and the drill are in
  [Backups and restore on the backend host](../../docs/operations/backend-backup-restore.md).

## Not covered here

Building ArangoDB. If your distribution packages a recent enough version, use
it. Building from source against a very new toolchain needs local patches —
`docs/mcp-deployment.md` records the obstacles encountered and what each one
turned out to be.

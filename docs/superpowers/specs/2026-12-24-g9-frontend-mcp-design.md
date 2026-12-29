# Design: the local front end on MCP, paired with Claude Code by hooks (g9)

`hades-viewer` moves to the user's own machine and becomes a client of the MCP endpoint. Every MCP client proves itself with a certificate as well as a token. A Claude Code session on the same machine learns what the person has open through hooks. The Codex chat is removed.

## 1. What this is for, and why now

Today the viewer must run on the backend host. It starts the `hades` binary for every graph read, and it uses the daemon's Unix socket for guided reading. Neither crosses the network. So the laptop reaches the viewer through an ssh tunnel (s29), and the viewer works as the shared `hades` account with the admin ceiling.

g7 gives each user an account and one database. After g7 the viewer on the backend host cannot open a user's database at all (g7 design, section 5). So a user's own database has no front end until the viewer speaks MCP as that user. That is why g9 comes now.

Chat is the second reason. The chat tab drives a local Codex process from the daemon. It accepts only a plain HTTP loopback address for MCP, and the endpoint has served only HTTPS since s11 (`docs/codex-reading.md:11-16`). So it has no backend to talk to.

Already decided, and not reopened here:

- The front end is a separate binary that runs in the user's own userspace. That install is one user with one database (2026-12-23).
- The laptop runs the front end only (2026-12-21).
- Chat happens in Claude Code. The hooks live with the front end and read it locally (2026-12-18).
- The agent proposes and Todd commits (2026-12-18).
- HADES is the library and MCP is its catalog. Nothing in this repository coaches the agent (2026-12-19).
- A browser front end, not a native app. The CLI stays. The Codex chat runtime is retired.
- `Conveyance_KG` is set aside. Nothing here reads it, moves it or depends on it.
- The four choices of this design, picked on 2026-12-24 (section 6).

## 2. Goals, non-goals, anti-goals

**Goals**

- `hades-viewer` runs on the user's machine with no `hades` binary, no ArangoDB access and no ssh tunnel.
- The viewer is an MCP client. It reads its user's own database and no other.
- The credential stays in the local viewer process. The browser page never holds it.
- Every MCP client presents a certificate. The post-quantum key exchange stays as it is.
- The front end holds the person's credential and Claude Code holds an agent's.
- A paired Claude Code session is told what is open in the front end, as facts.
- A proposal the agent records shows in the front end within seconds.
- The Codex chat is gone: code, tests, flags and documents.
- No reading call falls back to the endpoint's default database.

**Non-goals**

- Workspace operations, the person and agent entries, who may commit, and where workspace data lives (g8).
- The document view, how a document's bytes reach the page, and what becomes of the reading desk (g10).
- The whole-graph overview and graph navigation (g11).
- The home folder mapper (g13).
- OAuth, single sign-on, or keys held in hardware.
- Reloading the clients file without a restart.

**Anti-goals**

- A token, key or password that reaches the browser page, a URL, a log line or a hook's output.
- Hook text that tells the agent what to do.
- A Claude Code session that receives reading context nobody paired it with.
- A hook that slows or blocks a prompt when the front end is closed.
- A certificate rollout that locks out a client that works today.
- A weaker key exchange to make client certificates easier.
- Tools built only for the viewer that g8, g10 or g11 then build again.

## 3. What exists today

Short file names below mean this. Viewer files are in `crates/hades-frontend/src/` and `crates/hades-frontend/web/`. `mcp_*.rs` and `daemon.rs` are in `crates/hades-cli/src/commands/`. The rest are in `crates/hades-core/src/`.

**The viewer.** `crates/hades-frontend` builds `hades-viewer`.

- Graph reads start one `hades` child process per call, at most four at once, 30 seconds each (`backend_process.rs:12`, `:70-82`). All ten call shapes are in `assemble.rs`.
- Guided reading does not use the CLI. The crate links `hades-core` and speaks to the daemon's Unix socket (`Cargo.toml:15`, `reading.rs:11-15`). A Unix socket peer gets the admin ceiling.
- So the rule in `CLAUDE.md` lines 64 to 66 is already untrue. It says the crate depends on no other HADES crate and consumes only the CLI's JSON.
- The page is static files compiled into the binary (`server.rs:302`). It calls only same-origin `/api/...` routes (`server.rs:188-194`, `reading.rs:144-153`).
- Guards: a private-address bind (`server.rs:279-300`), a Host check (`server.rs:224-239`), a Basic password that is required off loopback (`server.rs:98-105`), a same-origin write gate (`reading.rs:161-183`), and a stale-tab database check (`reading.rs:185-199`).

**The interim.** `deploy/systemd/hades-viewer.service` runs the viewer as `hades` on the backend host, on loopback port 8088. The laptop reaches it by ssh forward (`deploy/systemd/README.md:432-494`).

**The MCP endpoint.**

- HTTPS only, TLS 1.3 only, and only the three hybrid ML-KEM key exchange groups (`mcp_tls.rs:49-57`, `:91`).
- The server asks for no client certificate (`mcp_tls.rs:93`).
- Each request carries a bearer token. Its SHA-256 picks one entry in the clients file: a name, a tier and a default database (`mcp_clients.rs:49-57`, `:192-201`, `mcp_server.rs:193-218`).
- The clients file is read once at startup. Deleting an entry revokes it (`mcp_clients.rs:14-17`).
- It serves 26 tools (`mcp_server.rs:1274-1804`). A call may last 60 seconds, send 16 MiB and receive 2 MiB (`mcp_server.rs:65-78`).
- A request that carries an `Origin` header is refused unless the operator listed that origin (`mcp_server.rs:2125-2130`). So no browser page calls it today.
- Since s34 merged into main (pull request 288, 2026-12-24), an entry can name an ArangoDB account. That client then reaches only its own database, and two entries cannot share an account.

**Guided reading.**

- Three collections hold a reading: `hades_reading_sessions`, `hades_reading_events`, `hades_reading_sources` (`reading/mod.rs:14-16`). Two hold chat: `hades_reading_conversations`, `hades_reading_exchanges` (`reading/chat/mod.rs:14-15`).
- There are ten daemon commands (`dispatch.rs:803-822`). Three are MCP tools: `reading_context`, `reading_exchange_context`, `reading_propose` (`mcp_server.rs:1276-1336`).
- The person's own actions are admin tier (`dispatch.rs:1127-1131`). Only the Unix socket reaches them.
- No reading request carries a database name (`reading/model.rs:180-208`). The Unix socket serves the daemon's one database. The viewer checks the name in each reply (`reading.rs:48-66`).
- After g7 the shared `hades` account cannot open a user's database (g7 design, section 5). So nothing can open a reading session in a user's database: not the socket, and not an MCP client.

**Chat.** `crates/hades-core/src/reading/chat/` is 1,969 lines in three files. The daemon starts a Codex process for each conversation (`chat/runtime.rs`). The config block is `reading_chat` (`config/types.rs:27`), and its MCP address must be plain HTTP on loopback (`chat/mod.rs:52-62`).

**Claude Code today.** It connects with a bearer header and trusts the endpoint's certificate through `NODE_EXTRA_CA_CERTS` (`docs/mcp-deployment.md:259-267`). The repository configures no hook anywhere.

## 4. Approaches

- **A. A local viewer process is the MCP client.** The browser page talks to `hades-viewer serve` on loopback, as it does today. That process makes the MCP calls and holds the credential. Hooks reach the same process over a local socket. The cost is a rewrite of the viewer's backend seam, about 1,700 lines in `assemble.rs` and `backend_process.rs`. **Recommended.**
- **B. The page is the MCP client.** The endpoint already has an Origin allowlist that would permit it. The token would sit in page script and the certificate in the browser's own store. The owner's rule is that the credential never sits in the page. A hook also cannot read a browser tab, so a local process would be needed anyway.
- **C. The viewer keeps calling the `hades` CLI, and the CLI learns a remote mode.** It keeps the `CLAUDE.md` rule as written. It costs a remote mode for a CLI of about 93 subcommands when the endpoint serves 26 tools (`docs/mcp-deployment.md:12`). It puts a `hades` binary on the laptop, which the owner ruled out. It keeps one child process per call.

A is the only one that keeps the credential out of the page and gives the hooks something local to read.

## 5. The design

### 5.1 What runs where

| Where | What | What it holds | What it talks to |
| --- | --- | --- | --- |
| User's machine | `hades-viewer serve` | The person's identity folder: certificate, key, token and a copy of the endpoint's certificate. The current view. The list of Claude Code sessions. | The page, on loopback HTTP. Hooks, on a Unix socket. The MCP endpoint, on HTTPS. |
| User's machine | The browser page | Nothing secret | The viewer process only |
| User's machine | Claude Code | An agent's identity folder, with the same four files | The MCP endpoint, on HTTPS |
| User's machine | `hades-viewer hook`, started by Claude Code | Nothing | The viewer's Unix socket |
| Backend host | `hades daemon` with the MCP endpoint | Its own certificate and key. The clients file, which lists each client's token hash and certificate fingerprint. | ArangoDB |

The backend never learns about pairing. It sees two clients of one user.

### 5.2 The viewer as an MCP client

**The process and the page.**

- The viewer process is the only MCP client on the front end side. It holds the credential, which it reads from its identity folder (below).
- The page keeps calling same-origin `/api/...` routes. Each route makes one kind of tool call with checked arguments. No route passes an arbitrary tool call through.
- No route returns a credential. An endpoint error reaches the page as a code and a short message.
- The Host check, the same-origin write gate and the stale-tab database check stay.
- The viewer binds loopback only. Other local users can open a loopback port, so the page must hold a cookie that the viewer sets from a one-time link it prints at start. Without the cookie every route answers 401.

**The front end's one MCP client.** One module in `hades-frontend` reaches the endpoint, for every mode of `hades-viewer`. The first build step of g13 writes it for the mapper, as `mcp_client.rs`. g9 owns its rules, which are these, and builds no second client. Step 2 here puts the viewer's routes on it.

It takes two settings, the same for `serve` and for `map`:

| Flag | Also read from | What it is |
| --- | --- | --- |
| `--mcp-endpoint <URL>` | `HADES_MCP_ENDPOINT` | The endpoint's address. It must start with `https://`. |
| `--identity-dir <DIR>` | `HADES_IDENTITY_DIR` | The identity folder of this install. |

No flag and no variable takes a token or a key.

The identity folder holds what one client entry needs. `hades user` writes it on the backend host (5.3), and the operator carries it over.

| File | What it is |
| --- | --- |
| `client.token` | The bearer token, on one line. |
| `client.crt`, `client.key` | The client's certificate and its key, in PEM. |
| `endpoint.crt` | The endpoint's own certificate, in PEM. Every certificate in this file is a pin. |

- `client.token` and `client.key` are refused when group or others can read them, as `mcp_tls.rs:65-78` refuses the server key.
- `client.crt` and `client.key` come together. With both, the client presents the certificate. With neither it presents none, and that works only while its entry lists none. One without the other stops the start.
- The g13 step leaves the reading of `client.crt` and `client.key` as a seam named `client_identity`, which returns nothing. Step 1 here fills it. Step 2 adds nothing there.

**How the front end checks the endpoint.** TLS 1.3 only, and the same three hybrid groups as `mcp_tls.rs:49-57`. The front end pins the endpoint's certificate with a check of its own. It is the mirror of the endpoint's check in 5.3.

1. The certificate the server sent must equal, byte for byte, a certificate in `endpoint.crt`. Any other ends the handshake.
2. rustls then hands the check the server's handshake signature. The check passes it to the rustls function the standard verifier uses, with the key in that certificate. A server that presents the pinned certificate without its key fails here.
3. Nothing else is read: no name, no date, no flag and no system root.

The second part must never be left out. The endpoint's certificate is public, so a check of the bytes alone accepts anyone who has a copy. The scratch program showed it: with the signature check taken out, a server without the key was served. So the client's tests hold that case by name: a server that presents the pinned certificate without its key is refused.

**Why a pin, and not the standard check.** The endpoint's certificate is marked as an authority, because the command in `docs/mcp-deployment.md:232` makes it so. The standard rustls check refuses such a certificate when a server presents it. There were two ways out.

- **A pin, as above. Chosen.** It works with the certificate as it stands, so nothing changes for Claude Code or for the check scripts that trust the present file. It is one rule in both directions: the listed bytes, and proof of the key. That is the owner's pick. The front end may dial any address the endpoint answers on. The cost is a second small check of our own, in the front end.
- **Make the endpoint's certificate again without the mark.** The standard check then accepts it as its own root. It costs a new file on every client at one moment. It ties the front end to the names and the end date inside the certificate. Node accepts such a certificate. Claude Code itself was not tried with one.

**What replaces the end date.** The front end enforces none, as the endpoint enforces none for a client. A change of the endpoint's certificate is a change of the pin.

- During the change, `endpoint.crt` holds the old certificate and the new one. The front end accepts either. Then the endpoint restarts with the new pair, and the old certificate is taken out of the file.
- Claude Code reads the same file through `NODE_EXTRA_CA_CERTS`. It is a standard client, so it still checks the name and the end date of the endpoint's certificate by itself. That certificate keeps the right names, and it is replaced before its end date, as today.
- For a standard client the old and the new certificate need different subject names. With one subject for both, Node trusts only the first in the file. The documented command writes the fixed subject `hades-mcp`, so the runbook for a change gives the new certificate another.

**One database.** The viewer has no database picker. At start it calls `orient`, which names the caller's database (`dispatch.rs:4742`). It sends that name as `db` on every call. A user with no database yet sees the endpoint's own refusal.

**Every call the viewer makes today, and what covers it over MCP.**

| What the viewer does today | Where | Over MCP | Status |
| --- | --- | --- | --- |
| Lists databases: `db databases` on `_system` | `assemble.rs:34` | No tool. `orient` names the caller's one database. | Not needed |
| Lists named graphs: `db graph list` | `assemble.rs:170` | `graph_list` | Covered |
| Counts collections: `db collections` | `assemble.rs:175` | `db_collections` | Covered |
| Searches: `db query` | `assemble.rs:88` | `db_query` | Covered |
| Finds the chunk id of each hit: `db aql` | `assemble.rs:145` | `db_lookup` on the chunk collection by its parent key | Covered where the schema file declares the index (`config/schemas/codebase.yaml:47`, `:70`) |
| Reads a node's neighbors: `db graph neighbors` | `assemble.rs:190` | `graph_neighbors` | Covered. Text fields come only when named. |
| Reads one node: `db get` | `assemble.rs:227` | `db_get` | Covered |
| Reads a file's text in order: `db aql` | `assemble.rs:245` | `db_lookup` by `file_key`, sorted by the viewer | Covered up to 1,000 chunks (`dispatch.rs:21`) |
| Loads a whole graph: `db export` per collection, then `db aql` for the edges inside the set | `assemble.rs:280`, `:299`, `:314` | No tool lists a collection that is not a profile. Raw AQL is admin tier. | **Gap. g11 owns it.** |
| Reads reading sessions, state and the list of sources: daemon `ReadingRead` | `reading.rs:231` | `reading_context` | Covered while the reply fits in 2 MiB |
| Reads a source's reading surface or its original bytes: daemon `ReadingRead` with a source hash | `reading.rs:231`, `:259` | None. The tool never sends a source hash (`mcp_server.rs:1309`). An original can be 8 MiB. | **Gap. g10 owns it.** |
| Asks which formats can be uploaded: daemon `ReadingCapabilities` | `reading.rs:228` | None | **Gap. g10 owns it.** |
| Uploads, extracts, opens a reading, and every action of the person (bound, highlight, correct, accept, reject, change stage): five daemon commands | `reading.rs:234-258` | None. All five are admin tier, and no network client gets admin. Extraction can run ten minutes and an MCP call ends at 60 seconds. | **Gap. The g8 design gives these its commit tier. g10 decides what becomes of the desk.** |
| Chat: daemon `ReadingChat` | `reading.rs:219` | None | Removed (5.6) |

**What g9 builds from that table.**

- The graph rows marked "Covered" move to MCP. g9 adds no tool for the viewer.
- The graph page opens from a start point: a named graph, a list of documents or files (`db_list`), or a search hit. It grows by `graph_neighbors`. This page is a stopgap. The g11 design replaces it with its wide view, and the whole-graph load comes back there.
- The reading desk does not move. A user's database holds no reading session, because nothing can open one there (section 3). So the desk would have nothing to list. The viewer stops serving the reading page. Its web files stay in the tree. The g10 design reuses some of them, and its last step deletes the rest.
- `hades-viewer dump`, `--hades-bin`, `--reading-socket`, `--reading-db`, `--password` and the private-address bind are removed. `backend_process.rs` and `reading.rs` are removed.

**The rule in `CLAUDE.md`.** Lines 64 to 66 say the viewer depends on no other HADES crate, shells out to `hades` and consumes the CLI's JSON, and to keep it that way. After g9 the first part becomes true again, because the crate drops `hades-core`. The rest is stale. Only the owner edits that file. Wording he could use: "Depends on no other HADES crate on purpose. It is a client of the MCP endpoint and consumes only its tool contract. Keep it that way." The same stale claim sits in `docs/frontend-workspace.md:7` and `docs/viewer-limits.md:3-4`, which the build step edits.

### 5.3 Client certificates on the MCP endpoint

**What a certificate adds.** A bearer token is sent in every request. Anything that sees one request can replay it: a log line, a config file, a debug dump. A private key is never sent. Once certificates are required, the server also turns away a stranger during the TLS handshake, before any HTTP is parsed.

**Who issues it.** Each certificate signs itself. There is no authority and no authority key to guard. The clients file lists the SHA-256 fingerprint of each client's certificate. A certificate is accepted because its fingerprint is listed, and for no other reason. It works like a line in an SSH `authorized_keys` file.

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    cert_sha256: <64 lowercase hex>
    cert_not_after: 2029-03-28
```

- `cert_sha256` is the SHA-256 of the whole certificate in DER form, as 64 lowercase hex characters. It is the value `openssl x509 -fingerprint -sha256` prints, without the colons and in lower case.
- A fingerprint in upper case, with colons, or of another length stops startup. The message names the client and the form. It does not repeat the value, in case a token was pasted there.
- No two entries may list one fingerprint. That stops startup and names both clients.
- `cert_not_after` is the last day of the certificate's stated lifetime. It is optional, and it is allowed only beside `cert_sha256`.

**The check in the handshake.** The endpoint installs a certificate check of its own in rustls. HADES owns this code, so it is kept small. This is all of it.

1. It takes the SHA-256 of the certificate the client sent, over every byte.
2. It looks that fingerprint up in the list from the clients file. A fingerprint that is not listed ends the handshake.
3. rustls then hands the check the client's handshake signature. The check passes it to the same rustls function the standard verifier uses, with the public key from that certificate. A copy of a listed certificate without its key fails here.
4. Only after both does rustls record the certificate on the connection. The endpoint reads it from there, once for each connection.

**Why the whole certificate, and not its public key.**

- An operator can check it by hand with a stock tool.
- It covers every byte, the dates and the name included. So the holder of the key cannot make a second certificate that also passes.
- The check decides without reading any field inside the certificate. A client controls those fields.
- A key fingerprint would survive a new certificate on the old key. Rotation makes a new key each time, so nothing needs that.

**What is deliberately not checked.**

| Not checked | Why |
| --- | --- |
| The certificate's own signature | The listed bytes are trusted as they are. A signature by the certificate's own key proves nothing that the handshake signature does not. |
| An issuer or a chain | There is none. Further certificates a client sends are not read. |
| Names inside the certificate | The entry is found by the fingerprint. A name in a certificate grants nothing. |
| Usage flags and the authority flag | The same reason. A certificate made by hand with `openssl req -x509` can be listed. |
| The dates inside the certificate | See "Lifetime" below. |
| A revocation list | The clients file is the list. |

**Lifetime.** Nothing in the handshake enforces an end date. The owner's pick named that cost. The design does this about it:

- A certificate has a stated lifetime of 825 days, like the endpoint's own.
- `hades user` writes that end date into the certificate, and the same day into `cert_not_after`.
- `hades user list` shows the days left for each entry.
- The daemon logs a warning at startup for each entry with 30 days or fewer left, and for each one past its date.
- The front end reads no date. The stated date is the backend's, and its operator sees the warning.
- A certificate past its date keeps working until it is rotated or removed.

The reason it is not enforced: the library that parses certificates for rustls does not hand out the dates. It checks them only inside a full chain check, which a self-signed certificate on a list does not go through. Enforcing the date from the clients file would be a second end date that can disagree with the certificate. A hard end date can be added later as one comparison beside the lookup.

**What a refused client sees.**

| Case | Where it stops | What the client sees |
| --- | --- | --- |
| A certificate that is on no entry | Handshake | TLS alert `access_denied`. No HTTP reply. |
| No certificate, and certificates are required | Handshake | TLS alert `certificate_required`. No HTTP reply. |
| A listed certificate without its key | Handshake | TLS alert `decrypt_error`. No HTTP reply. |
| TLS 1.2 only, or a classical-only key exchange | Handshake, before any certificate is read | As today: `protocol_version` or `handshake_failure` |
| A listed certificate with another entry's token | HTTP | The same 401 as a wrong token |
| The right token with no certificate, when its entry lists one | HTTP | The same 401 |
| A listed certificate with the token of an entry that lists none | HTTP | The same 401 |

- In TLS 1.3 a client finishes its side of the handshake before the server reads the client's certificate. So the client's connect call can succeed, and the alert arrives at its first read.
- Every unlisted certificate gets the same alert. The alert says nothing about which entries exist.
- The daemon logs the refused fingerprint at debug level, like every other failed handshake, so a port scan cannot fill the journal.

**Certificate and token select the same entry.**

- A connection carries at most one certificate, and no two entries list one fingerprint. So a certificate selects at most one entry.
- The token selects an entry as it does today.
- A request is accepted when both select the same entry. A connection with no certificate selects none. That is accepted only when the token's entry lists no certificate.
- Everything else gets the 401 a wrong token gets: the same status, header and body. The reply does not say which half failed. The daemon's log does, with the client's name and the fingerprint. It never holds a token.
- The rule runs on every request. One connection cannot carry a second entry's token.
- The seam is `TlsListener` (`mcp_tls.rs:118-192`) and `require_bearer` (`mcp_server.rs:193-218`).

**Rolling it in without a lockout.**

- While no entry lists a certificate, the endpoint asks for none. The handshake is what it is today.
- Once one entry lists a certificate, the endpoint asks every client for one and accepts a client that has none. An entry that lists `cert_sha256` must present that certificate. An entry that lists none works by token alone, as today.
- A client that presents some other certificate is refused in the handshake, even when its entry lists none. Any certificate can be listed, so the cure is to list it.
- `--mcp-require-client-certs` makes the handshake refuse a client with no certificate, and stops startup when any entry lists none. The deployed backend sets it once every client connects with one.
- With that flag on, `/healthz` also needs a certificate.

**The key exchange does not change.** `server_provider()` stays as it is. Certificates are ECDSA P-256, as the endpoint's own is today (`docs/mcp-deployment.md:228`). A recorded session is protected by the key exchange, which is post-quantum. A signature cannot be broken after the fact, so a classical signature is acceptable for now.

**No session resumption.** The endpoint keeps no TLS session to resume. Every connection makes a full handshake, so every connection goes through the check and proves its key. The cost is one full handshake for each new connection.

**Rotation.** `hades user rotate <name> --identity-dir <new folder>` makes a new key, a new certificate and a new token. It replaces both hashes and the date in the entry in one write of the clients file. An entry holds one fingerprint at a time.

- Until the daemon restarts, it accepts the old pair and refuses the new one.
- From the restart on, it accepts the new pair and refuses the old one.
- At no time does it accept both, and at no time neither.
- A mixed pair fails. The new certificate with the old token gets the 401. The old certificate with the new token fails the handshake.

The order for the operator: rotate, carry the folder to the user's machine, restart the daemon, point the client at the new folder. The client is down for the restart and no longer. One limit: if the daemon restarts by itself between the first step and the third, the new pair is live early and the client waits for its folder. A rotated token in s35 has the same limit.

**Revocation.** Remove the entry or rotate it, then restart the daemon. Deleting only the `cert_sha256` line does not revoke anything. It turns the entry into a token-only entry, and with `--mcp-require-client-certs` it stops startup.

**How `hades user` issues one.** s35 builds `hades user add` and `rotate` with `--token-file`. g9 adds `--identity-dir <DIR>` beside it, and one of the two is given. With `--identity-dir` the command runs the steps in the g7 design. Then it makes a key and a self-signed certificate for the entry and writes the fingerprint and the date into the entry. It makes the identity folder of 5.2, mode 0700. The three secret files are mode 0600. Nothing in them is printed.

```
laptop/
  client.crt
  client.key
  client.token
  endpoint.crt
```

- The certificate's subject is the entry's name and nothing else. Claude Code offers its certificate to any server that asks, so the certificate names no person, host or project.
- `endpoint.crt` is a copy of the certificate the daemon serves. `hades user` is told where that is by `--endpoint-cert` or `HADES_MCP_TLS_CERT`. It is public.
- The command that adds an agent entry in the g8 design writes the same folder for that entry.
- Until `hades user` can do this, an operator makes a certificate with `openssl req -x509` and puts its fingerprint in the clients file by hand.

**On the user's machine.**

- The viewer is started with `--mcp-endpoint` and `--identity-dir` (5.2).
- Claude Code reads its certificate and key from `CLAUDE_CODE_CLIENT_CERT` and `CLAUDE_CODE_CLIENT_KEY`, and trusts the endpoint's certificate through `NODE_EXTRA_CA_CERTS`. All three name files in the agent's identity folder.
- Claude Code 2.1.358 was tried on 2026-12-24. With those two variables set it presented the certificate on every request to an HTTPS MCP server that asked for one. Without them it presented none. Its documentation promises this only for sign-in requests.
- The variables hold one certificate for the whole Claude Code process. So one Claude Code process can be one entry of this endpoint and no more. It also offers that certificate to every other server that asks for one.
- A Claude Code that already carries a certificate for another purpose lists that certificate's fingerprint in its agent entry.
- `hades-viewer claude-setup` prints the block of Claude Code settings for all of this: the MCP entry with its bearer header, those three variables, the hooks in 5.5, and a deny rule for the person's folder. It prints. It does not edit Claude Code's files. The hook matcher follows the name the MCP entry has in Claude Code, and printing both keeps them the same.

**If a later Claude Code stops presenting its certificate.** With `--mcp-require-client-certs` on, that Claude Code fails the handshake and shows its HADES server as not connected. The operator then removes the flag and the `cert_sha256` line of the agent's entry, and restarts the daemon. The agent's entry is on its token alone until Claude Code can present a certificate again, or until the agent's calls go through the local viewer process. That costs two things. The agent's token alone is enough to act as the agent. A stranger can finish a handshake and reach the HTTP layer. The person's entry keeps its certificate through all of this.

**Checked against the libraries.** The calls this section leans on were read in the sources of rustls 0.23.49, tokio-rustls 0.26.4 and axum 0.8.8, the versions in `Cargo.lock`. A scratch program outside the repository, built on those versions, ran each handshake case in the table above and showed the alerts listed there. The three HTTP cases are a rule of ours and are not built yet. It also showed these:

- A check of our own compiles against rustls with the three hybrid groups and TLS 1.3 only, and the negotiated group is still `X25519MLKEM768`.
- A listed certificate whose own end date is past is served.
- With resumption turned off, a second connection from the same client makes a full handshake.
- axum hands the connection's certificate to a request as a request extension.
- A rustls client with the standard check refuses a server certificate marked as an authority when that certificate is its only root.
- The front end's check in 5.2 accepts a pinned certificate that is marked as an authority, one that is past its own end date, and one that names another host. It refuses another certificate. It refuses the pinned one from a server without the key. With two pins it accepts both servers.

These were tried with stock tools on scratch files. The command in `docs/mcp-deployment.md:232` marks its certificate as an authority (OpenSSL 4.1.1). Through `NODE_EXTRA_CA_CERTS`, Node 26.14 accepts a self-signed server certificate with the mark and one without it. With two certificates in that file it accepts both when their subject names differ, and only the first when they are the same.

### 5.4 Which credential each process holds

The g7 design left one question to g9: whether the front end and Claude Code need separate credentials for one user. They do. The g8 design defines the two kinds of entry (g8 design, part 2), and g9 follows it. A user has one person entry. An agent entry names its user with `agent_of`. g9 defines no second shape. It adds the certificate fields to both kinds of entry and says which process holds which.

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    cert_sha256: <64 lowercase hex>
    cert_not_after: 2029-03-28
    arango_user: laptop
    default_db: laptop_kb
  - name: reader
    tier: read
    token_sha256: <64 lowercase hex>
    cert_sha256: <64 lowercase hex>
    cert_not_after: 2029-03-28
    agent_of: laptop
```

- One user, two entries. Each entry has its own key, its own certificate fingerprint and its own token. Nothing is shared between them.
- The viewer process holds the person's entry. In the g8 design only that entry may commit.
- Claude Code holds an agent entry.
- Two processes never use one entry. The agent entry comes with g8's first step. Until then Claude Code keeps the person's entry, as it does today, and the viewer is not deployed beside it (section 9, step 4).
- What an agent may do is decided by HADES, through the agent's own entry. g9 needs nothing more than that from g8.
- The limit of this wall: both folders belong to the same OS user. Two entries stop an accident and a confused agent. They do not stop a hostile process that runs as that user and reads the person's key. `docs/guided-reading.md:57-58` states the same limit today.

### 5.5 The hook pairing

**What paired means.** One Claude Code session on the user's machine has been picked in the front end. From then on, each prompt in that session carries the facts of what is open in the front end. Each HADES tool the session calls makes the front end read its open views again.

**Which sessions.** The hooks are installed once for the user, in Claude Code's user settings file, so they run in every folder. Every session shows in a list in the front end. Only the sessions the person picks there get the view.

**The local channel.** The viewer process listens on a Unix socket in the user's runtime directory, mode 0600. One line of JSON goes in and one comes out. The file's permission is the lock, so there is no secret to hand to a hook. Nothing new listens on TCP.

**The hooks.** They are command hooks that run `hades-viewer hook`. It reads the hook's JSON on standard input and looks at `hook_event_name`.

| Event | What the hook does | What it prints |
| --- | --- | --- |
| `SessionStart` | Tells the viewer the session exists: its id, folder and title. After a clear or a compaction it also makes the viewer forget what this session was last sent. | Nothing |
| `UserPromptSubmit` | Asks the viewer for the packet. | The packet, or nothing |
| `PostToolUse`, matcher `mcp__hades__.*` | Tells the viewer which HADES tool the session just called. Runs in the background. | Nothing |
| `SessionEnd` | Tells the viewer the session is gone. | Nothing |

```json
{
  "hooks": {
    "SessionStart":     [{ "hooks": [{ "type": "command", "command": "hades-viewer hook", "timeout": 2 }] }],
    "UserPromptSubmit": [{ "hooks": [{ "type": "command", "command": "hades-viewer hook", "timeout": 2 }] }],
    "PostToolUse":      [{ "matcher": "mcp__hades__.*",
                           "hooks": [{ "type": "command", "command": "hades-viewer hook", "async": true }] }],
    "SessionEnd":       [{ "hooks": [{ "type": "command", "command": "hades-viewer hook", "timeout": 1 }] }]
  }
}
```

**The hook never blocks.** It always exits 0. It waits 300 ms for the viewer and then prints nothing. With the front end closed, a prompt runs as if no hook were installed.

**How the session learns what is open.** The page tells the viewer process whenever the view changes: `POST /api/view`, behind the same-origin gate. The process keeps the view of the tab that last had focus, in memory only. On `UserPromptSubmit` the hook prints the packet when both are true: the session is paired, and the view has changed since that session last got it. Claude Code adds what a `UserPromptSubmit` hook prints to the agent's context.

**The packet.** It is the only thing a hook may put into the agent's context. g9 owns its envelope: the first line, the database line, the rules below and the size limit. Each other goal owns the lines for its own screen.

```
HADES front end, view at 2026-12-24T18:03:11Z
database: laptop_kb
graph: codebase_graph, node codebase_symbols/abc123 "dispatch"
```

- The packet states what is open. It gives ids, names, positions and counts.
- It holds no direction, no tool name and no credential.
- It is at most 4,000 characters. A line appears only when the front end has that thing open.
- Text that comes from the user's data is written as a quoted JSON string on one line. A name is cut to 200 characters and a selection to 1,200.
- The fixed words of every line pass the directive-phrase test that MCP text passes today (`mcp_protocol_tests.rs:349`, `:377`).
- The front end shows the last packet word for word, with the session it went to.

**What the packet may say about where the person is.** The packet goes to a model, and so to the model's provider. This rule holds for every goal's lines.

| What | In the packet | Why |
| --- | --- | --- |
| An id: a collection and a key | Always | It is what the catalog serves. The agent's own entry decides what it gets for that id. |
| The thing's own name: a document's title, a folder's or a file's own name, a symbol's name, a workspace's name | Yes, one name for each thing | It is what the person sees for the thing they opened. It comes from the user's database, which the paired agent's entry reads too. One name does not say where a thing is on disk, and it names nothing the person did not open. |
| A path: on the user's machine, or as a chain of folder names in the map | Never | A path names every folder above the thing, which the person did not open. On the user's machine it is an address the session's own file tools can open, around the library. The g13 design keeps the home folder's path and the login name on the machine, and a packet must not carry them out. |

A name can say anything, because it comes from the user's files. That is why it is quoted and cut, like a selection.

**Who owns which lines.**

| Lines | Owner | Where they are set out |
| --- | --- | --- |
| The first line and `database` | g9 | Here |
| `graph`: the named graph and the selected node or edge | g9, until g11 | Here. The g11 design replaces it with a region line and a selection line (its 5.7). Its region line carries the open folder's id and own name, which the rule above allows. |
| `workspace` and the count of proposals that wait | g10 | The g10 design, 5.7 and its call 30. Its last build (s54) writes the line. The g8 design sets none out. |
| The open document, the selection and the highlights | g10 | The g10 design, 5.7. A selection is a range of bytes of the stored text with the content hash. There are no blocks. |

**How something the agent proposes shows up.**

1. The agent records the proposal through MCP with its own credential. In the g8 design that is the `propose` operation, and the proposal is a row in the user's database.
2. The `PostToolUse` hook tells the viewer that the session called a HADES tool, and which one. The front end's session list shows the tool's name and the time.
3. The viewer reads the pending proposals with the person's credential and tells the page.
4. The page lists them under "Waiting for review", each with who proposed it and its draft.
5. The person commits or declines there. The viewer sends g8's `commit` or `decline` with the person's credential. The same call from Claude Code is refused by tier.

The proposal never travels through the hook. The database is the truth, and the hook only says when to look. Without the hook the list still finds the change at its next poll. It polls every three seconds, as the reading page does today (`web/reading.js:372`).

### 5.6 Codex removal

**Removed.**

| Kind | What |
| --- | --- |
| Core code | `crates/hades-core/src/reading/chat/` (all three files). `DaemonCommand::ReadingChat` and `ReadingExchangeContext` with their handlers (`dispatch.rs:803-806`, `:1275-1284`). The chat shutdown call (`daemon.rs:466`). |
| Config | The `reading_chat` block (`config/types.rs:27`) and the `HADES_READING_MCP_TOKEN` variable. A config that still sets `reading_chat.enabled: true` stops startup with a message that names hooks. |
| MCP | The `reading_exchange_context` tool (`mcp_server.rs:1276-1293`). 26 tools become 25. |
| Viewer | The `/api/reading/chat` route, `web/reading-chat.js`, `web/workspace-chat.js`, the Chat tab in `web/reading.html` and the "Explore with Codex" panel in `web/index.html:149`. |
| Tests | `crates/hades-core/tests/reading_chat.rs`. `web/tests/reading-chat.test.cjs` and `workspace-chat.test.cjs`, with their lines in `.github/workflows/ci.yml` (97 and 100). |
| Scripts | `scripts/probe_codex_reading.py`, `scripts/test_reading_chat.cjs`, `scripts/tests/fake_codex.py`, `scripts/tests/test_codex_reading_probe.py`. In `scripts/test_isolated_database.py`: the `reading_chat` contract and the three `--reading-chat-*` flags. |
| Documents | `docs/codex-reading.md`. The Codex parts of `docs/guided-reading.md` (lines 6-9, 31-36, 276-280), `README.md` (42-43, 187-188), `docs/specs/workstation-specific-tests.md` (147-156), `docs/installation-thinkpad.md` (506-533) and `docs/installation-thinkpad-services.md` (55-92). The chat collections and `reading_exchange_context` in the catalog table of `docs/model-operation-vocabulary.md` (lines 50 and 52). |

The g8 design lists `reading_exchange_context` as staying. g9 owns its removal, and it goes here with the chat.

**What in guided reading survives g9.** Everything on the backend that is not chat.

- Sources, extraction, sessions and the event history with its hash chain.
- The stages, boundaries, highlights, corrections, pins and focus.
- Proposals through `reading_propose`, and acceptance by the person.
- `reading_context` and the export.

The backend keeps all of it. The viewer stops serving the reading page (5.2). The g10 design's last step then removes the two tools `reading_context` and `reading_propose`, and the page files it did not reuse. That removal is g10's.

**What replaces the chat's parts.**

- The conversation: Claude Code's own session.
- "Context sent with this message": the packet in 5.5, shown in the front end.
- The approval prompts for tool calls: Claude Code's own permission settings.

**Left alone.** No database is changed. Rows already written to the two chat collections stay where they are, and `db_get` still reads them by key. `docs/specs/codex-reading.md` and its two evidence files stay as history, with one line at the top that says g9 retired the feature. The backup scripts that name Codex transcript paths belong to g14.

### 5.7 Reading calls name a database

The carried note says a guided-reading request names no database and uses the daemon default, so the viewer cannot choose its reading database. With one database per user it settles this way.

1. The viewer stops using the Unix socket. That path, and its "daemon default", no longer serves any front end.
2. Over MCP a reading call runs against the caller's own database. For a client with an account, s34 already holds every call to that one database and refuses any other name.
3. No reading tool uses the endpoint's `HADES_DATABASE`. A caller with no database of its own must name one in `db`, or the call is refused with the names it may use. This closes the fallback at `mcp_server.rs:317` for the reading tools.
4. The viewer sends `db` on every call, reading or not. If an operator points the user at another database, the stale viewer gets a refusal. It does not read the new database without knowing.
5. Every reading reply keeps naming the database it ran against (`reading/mod.rs:471-473`).
6. Whichever goal moves the person's reading actions onto MCP follows the same rule. Each call takes `db`, and none falls back.

There is nothing for the user to choose, so the viewer has no picker. The g8 design closes the note about a user changing their own default database (its part 11).

## 6. Decided

The owner picked all four on the hub on 2026-12-24. The design above says one thing for each.

| Question | Id | Pick | Date |
| --- | --- | --- | --- |
| Who issues the client certificates for the MCP endpoint? | `g9-cert-issuer` | `pinned-self-signed`: each certificate signs itself and only its fingerprint is listed | 2026-12-24 |
| Does a client present both a certificate and a bearer token, or does the certificate replace the token? | `g9-cert-and-token` | `both`: every client presents both, and both must pick the same entry | 2026-12-24 |
| Which Claude Code sessions on the machine receive what is open in the front end? | `g9-paired-sessions` | `picked-in-front-end`: the hooks are installed once, and only the sessions the person picks get the view | 2026-12-24 |
| When is the tunnel viewer on the backend host removed, and what happens to the reading desk? | `g9-tunnel-retire` | `read-first`: it goes as soon as search and the graph work over MCP, and the reading desk goes with it until g10 | 2026-12-24 |

The first pick was not the draft's recommendation. The draft recommended a private authority. Section 5.3 was written again for the pick.

A choice from the plan for step 1, picked on the hub on 2026-12-24 at 2:41 PM: `g9s1-key-origin`, where a client's private key is made. The pick is `backend-makes-folder`. `hades user` makes the key, the certificate and the token on the backend host and writes one folder to carry.

## 7. Calls of mine

The owner approved this design with these calls in it and ruled on one of them alone, call 21.

1. **The viewer process is the MCP client, not the page** (approach A).
2. **`hades-frontend` drops `hades-core` and speaks MCP as JSON over HTTPS.** One contract, and a small separate binary.
3. **Fixed routes only.** The page shows text from documents. A bad script in the page must not reach every tool.
4. **Loopback only, with a cookie from a one-time link.** The viewer now holds a credential, so a network bind would hand the person's entry to the network.
5. **No database picker.** One user has one database.
6. **g9 adds no tool for the viewer.** Each gap goes to the goal that owns it.
7. **`hades-viewer dump` is removed.** Its job was to prove the CLI contract, which ends.
8. **g9 follows g8's person and agent entries.** Two designs must not define one file twice. One user has two entries, and two processes never use one entry.
9. **The fingerprint covers the whole certificate, not the key.** The reasons are in 5.3.
10. **The check reads no field inside a certificate.** No name, no date, no flag. The less of a client's bytes our own code reads, the less there is to get wrong.
11. **An old certificate is reported, not refused.** The pick named this cost. A hard end date is one comparison to add later, and it would bring a lockout that arrives by calendar.
12. **An unlisted certificate fails the handshake even while certificates are optional.** One rule in both modes. The other way is to treat it as no certificate, which is a second rule in the security path.
13. **One fingerprint for each entry.** A second fingerprint during a rotation would be a time when both certificates work.
14. **A rotation changes the certificate and the token together.** The user's machine then swaps one whole folder and never mixes old and new.
15. **No TLS session resumption on the endpoint.** Every connection then goes through the check. It costs one full handshake for each connection.
16. **The certificate check is optional until `--mcp-require-client-certs`.** It is the same pattern as `--mcp-require-accounts`, and no working client is locked out.
17. **The front end pins the endpoint's certificate with a check of its own.** The reasons, and the way not taken, are in 5.2.
18. **`endpoint.crt` may hold more than one pin.** A change of the endpoint's certificate then cuts off no client.
19. **The front end has one MCP client, and g13's first step writes it.** g9 owns its flags, its folder and its checks, so two goals do not each build one.
20. **One folder holds everything an install needs but the address.** `hades user` writes it, and the viewer and Claude Code read it.
21. **`hades user` makes the keys on the backend host.** The other way is to make the key on the user's machine and send only the certificate. That keeps the key at home and costs two trips. The plan for step 1 put this to the owner as `g9s1-key-origin`, and the pick is under "Decided".
22. **`hades user` makes certificates with `rcgen`.** It is in the build today for tests only, and it uses the same crypto library as the endpoint. It becomes part of the `hades` binary. The other way is to run the `openssl` program, which is one more thing the backend host must have.
23. **Command hooks and a Unix socket.** A file permission is the lock, and it works on every event. An HTTP hook needs a secret and cannot run on `SessionStart`. A state file cannot carry the refresh signal back.
24. **The packet is sent only when the view changed.** A view that did not change costs no tokens.
25. **The packet carries ids and one own name for each thing, and never a path.** The table in 5.5 gives the reasons.
26. **The selected text rides in the packet.** It comes from a document, so it can say anything. It is capped and quoted. The other choice is ids only, which costs the agent one call and loses a selection that was never saved.
27. **HADES keeps no record of what a hook sent.** Claude Code's transcript holds it. The exchange journal goes with Codex.
28. **`reading_exchange_context` is removed, and g9 owns that.** Nothing writes an exchange any more, and a tool must earn its place in every agent's context.
29. **The "Waiting for review" list is g9's.** It is where a proposal shows up, which this goal was asked to design. It is one list and two buttons on g8's operations.
30. **`claude-setup` prints and does not write.** Claude Code's settings files belong to the person.
31. **The tray's copy packet loses one sentence.** It says "Resolve IDs for full content and check source versions" (`web/workspace-model.js:64`). That is a direction to an agent.
32. **The whole Codex chat goes in the step that moves the viewer.** The viewer's chat route needs `hades-core`, which that step drops.

## 8. Checks

**Certificates.**

- With the right certificate and token, a call works.
- The right token with no certificate is refused with 401. So is the right token with another entry's certificate.
- A certificate that is on no entry fails the handshake. So does a listed certificate without its key.
- A classical-only key exchange and TLS 1.2 still fail, with the commands at `docs/mcp-deployment.md:243-246` plus a client certificate.
- With `--mcp-require-client-certs`, a client with no certificate fails the handshake, and an entry with no fingerprint stops startup by name.
- Two entries with one fingerprint stop startup. So does a fingerprint in upper case.
- After `hades user rotate`, and before the daemon restarts, the old pair works and the new one is refused. After the restart it is the other way round.
- Claude Code, started with its certificate variables, lists the tools on a test endpoint that requires a certificate.

**The viewer on MCP.**

- On a machine with no `hades` binary and no ssh forward, `hades-viewer serve` shows the user's database. A search returns hits. A hit opens its node, its text and its neighbors.
- The browser's network panel shows requests to loopback only.
- A test holds a known token and key. It asserts that no route's response, no log line and no error carries either.
- A request without the cookie gets 401. A bind to any address but loopback stops startup.
- The front end refuses an endpoint that presents another certificate. It refuses one that presents the pinned certificate without its key.
- The daemon's log shows `db` on every call from the viewer.
- After the operator changes the user's database and restarts, the open viewer gets a refusal, not rows from the new database.
- A reading call with no `db`, from a client with no database of its own, is refused and lists what it may name.

**Codex.**

- A search of the tree for "codex", without regard to case, finds only the changelog, the history files named in 5.6 and the backup scripts.
- CI passes without the chat tests.
- A config with `reading_chat.enabled: true` stops startup and names hooks.
- `tools/list` holds 25 tools.

**Pairing.**

- In a paired session, the person selects a node and sends a prompt. The session's transcript holds the packet. The front end shows the same words.
- A second prompt with no change to the view adds nothing.
- A session that was not picked gets nothing.
- With the viewer stopped, a prompt is not delayed and nothing is added.
- The paired session calls a HADES tool. The session list in the front end shows the tool's name within two seconds.
- Once g8's second step has landed: the agent proposes a note. It shows under "Waiting for review" within two seconds. The person commits it there. The same commit from Claude Code is refused.
- A test fails if the packet's fixed words contain a directive phrase.
- A test fails if a packet line holds a path separator outside a quoted string or an id.

## 9. Build steps

The owner approved this design on the hub on 2026-12-24 at 2:39 PM. The hub holds the four steps as s43 to s46, and each step below carries its id.

1. **s43. Client certificates on the MCP endpoint, issued by `hades user`, presented by the front end.**
   Touches `crates/hades-cli/src/commands/mcp_tls.rs`, `mcp_clients.rs`, `mcp_server.rs`, `daemon.rs`, the `hades user` command from s35, the `client_identity` seam in `crates/hades-frontend/src/mcp_client.rs`, `docs/mcp-deployment.md`, `deploy/systemd/README.md`.
   The endpoint half comes first and needs only s34. The `hades user` half needs s35. The front end half needs the MCP client from g13's first build (s47).
   Check: on a test endpoint, the certificate checks in section 8 pass. The last one is run by hand with Claude Code against an endpoint that requires a certificate.

2. **s44. `hades-viewer serve` speaks MCP through that client and runs on the user's machine, and the Codex chat is removed.**
   Touches `crates/hades-frontend/` (source, `web/`, `Cargo.toml`), the reading tools in `mcp_server.rs`, every file in the table in 5.6, `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `docs/guided-reading.md`.
   Check: the viewer checks and the Codex checks in section 8 pass on a machine with no `hades` binary.

3. **s45. Pair the front end with Claude Code by hooks.**
   Touches `crates/hades-frontend/` (the socket, the `hook` and `claude-setup` commands, the session list and the review list in `web/`), `config/examples/`, `docs/frontend-workspace.md`.
   Check: the pairing checks in section 8 pass.

4. **s46. Deploy g9, and retire the tunnel viewer.**
   Touches `deploy/systemd/hades-viewer.service` (removed), `deploy/systemd/README.md` (the interim section goes, a front end install section comes), `docs/installation.md`, and the two check scripts `scripts/check_mcp_workflow.py` and `scripts/check_retrieval_eval.py`. Those reach the endpoint with a token and the endpoint's certificate file (`check_mcp_workflow.py:58`). They present no certificate today, and they need one before the flag is set.
   Check: the backend runs with `--mcp-require-client-certs`. The laptop's front end and Claude Code each connect with their own entry and their own certificate. The backend host runs no viewer unit and nothing listens on its port 8088. The laptop holds no ssh forward.

Step 1 does not need g8. It adds a certificate to every kind of entry that exists when it is built. Its endpoint half and g13's first step touch different crates, so they can be built in either order with no rework. Its last task fills the seam in g13's client, so it comes after both. One rule holds for every deploy: a person's entry lists a certificate only once the front end on that machine can present it. Step 2 (s44) needs step 1 and the front end's MCP client, which g13's first build (s47) makes, so the viewer is written once against the final credential. So s44 waits on s47 as well as on s43. Its checks use the person's entry alone. Step 3 needs step 2. Its review list needs g8's second build (s40), and the rest of step 3 does not. Step 4 (s46) needs g8's first build (s39), because that step brings the agent entry that Claude Code moves to. So s46 waits on s39.

## Assumes from other goals

- **g7 (s34, s35, s36).** A client entry names an account and a database. `hades user add`, `rotate`, `remove` and `list` exist, with a users folder. g9 adds certificates to that command and that file.
- **g8.** Its person and agent entries (`agent_of`), and the command that adds an agent entry. What an agent may do is decided by HADES through the agent's own entry. Its commit tier, which only the person's entry holds. Its `propose`, `proposals`, `commit` and `decline` operations. The workspace id and name that the packet shows. That one user holds one database, so the viewer needs no picker. Its deploy step moves Claude Code to the agent entry.
- **g10.** It decides what becomes of the reading desk, and until then the front end has none. It reads a document's text in parts through its own tool, and the original never crosses the network. It owns the packet's lines for an open document, and its last build (s54) writes the `workspace` line. Its last step removes the reading page files g9 leaves, and the `reading_context` and `reading_propose` tools.
- **g11.** It replaces the graph page g9 builds, and brings back the whole-graph view with a server-side overview. It owns the packet's graph lines, under the rule in 5.5.
- **g13.** Its first build step writes the front end's one MCP client, with the flags, the folder and the pin of 5.2. Where that step names one of them otherwise, it changes to match. Its mapper is a mode of `hades-viewer` and holds the person's entry: the token, and the certificate once step 1 here fills the seam. Its `home.yaml` keeps the lookup fields of `codebase.yaml`, which two rows in 5.2 need. Every name the front end can show comes from the user's database, and a private folder is never recorded there.
- **g14.** It owns the backup scripts that name Codex transcript paths.

## 10. Not verified

- **Claude Code and its certificate, beyond one trial.** The trial is in 5.3: version 2.1.358, an HTTPS MCP server that asked for a certificate and did not require one. The server answered 404, so no tool call was seen. Not tried: a server that requires the certificate, a whole session with tool calls, a key with a passphrase, a second server in the same process, other versions. The behavior is not in Claude Code's documentation, so an update can change it. Step 1 tries it against the real endpoint with a required certificate.
- **The endpoint certificate that is deployed today.** I did not read it. The author of the g13 plan read a client's copy and found it marked as an authority. The pin in 5.2 works for both kinds.
- **The front end's check of the endpoint.** It was tried in the scratch program, not in `hades-frontend`. The g13 plan that builds the client was read at `da89497`. It was revised after that, at `657a59f`.
- **Claude Code and the endpoint's certificate.** Claude Code was tried only with an endpoint certificate that is marked as an authority, in one file with one certificate. A file with two certificates was tried with Node, not with Claude Code.
- **The hook facts.** They come from Claude Code's public hooks page as read on 2026-12-24: the event names, that a `UserPromptSubmit` hook's output is added to context, the cap of 10,000 characters, command hooks on `SessionStart`, the `mcp__<server>__.*` matcher, and `async` for command hooks. The last part of that page was not read. No hook was run.
- **s34.** Its endpoint files were read on its branch at commit 5ba05c2: `mcp_tls.rs`, `mcp_clients.rs`, `mcp_server.rs`, `daemon.rs` and `main.rs`. It merged into main on 2026-12-24 as 91e312b (pull request 288). Of those five files only `mcp_server.rs` changed in between, and it was not read again.
- **s35.** `hades user` is not built. Two of its files are, at `869827d`. The `--identity-dir` flag here is written against its plan.
- **The other designs.** g8 was read at e050cfe, for the shape of its entries only. g13 was read at b82de82, for what leaves the machine. Both were approved after that, g8 at 2cfb94a and g13 at 3769890. g10 was read at 139b32b and g11 at 95741ff, for their packet lines and what they assume from g9. Both are drafts and were revised after that, g10 at e9f3b6e and g11 at bf1d15f. The `workspace` row in 5.5 comes from g10 at e9f3b6e.
- **What was run.** No build and no test of the repository. One scratch program outside it, and `openssl` and Node on scratch files (5.2 and 5.3). Every other claim about the code comes from reading files at commit 60b5c6a. `db_lookup` returning a file's chunks in a user database is read from the schema file, not tried.

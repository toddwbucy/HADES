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
- On the s34 branch an entry can name an ArangoDB account. That client then reaches only its own database, and two entries cannot share an account.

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
| User's machine | `hades-viewer serve` | The person's certificate, key and token. The current view. The list of Claude Code sessions. | The page, on loopback HTTP. Hooks, on a Unix socket. The MCP endpoint, on HTTPS. |
| User's machine | The browser page | Nothing secret | The viewer process only |
| User's machine | Claude Code | An agent's certificate, key and token | The MCP endpoint, on HTTPS |
| User's machine | `hades-viewer hook`, started by Claude Code | Nothing | The viewer's Unix socket |
| Backend host | `hades daemon` with the MCP endpoint | The clients file and the authority's certificate | ArangoDB, as the caller's account |

The backend never learns about pairing. It sees two clients of one user.

### 5.2 The viewer as an MCP client

**The process and the page.**

- The viewer process is the only MCP client on the front end side. It loads its certificate, key and token from files that only the user can read. It refuses a key or token file that others can read, as `mcp_tls.rs:65-78` does for the server key.
- The page keeps calling same-origin `/api/...` routes. Each route makes one kind of tool call with checked arguments. No route passes an arbitrary tool call through.
- No route returns a credential. An endpoint error reaches the page as a code and a short message.
- The Host check, the same-origin write gate and the stale-tab database check stay.
- The viewer binds loopback only. Other local users can open a loopback port, so the page must hold a cookie that the viewer sets from a one-time link it prints at start. Without the cookie every route answers 401.

**TLS on the viewer's side.** TLS 1.3 only. The same three hybrid groups as `mcp_tls.rs:49-57`. It trusts one file, the authority's certificate (depends on g9-cert-issuer). It presents the person's certificate.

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

**What g9 builds from that table** (depends on g9-tunnel-retire).

- The graph rows marked "Covered" move to MCP. g9 adds no tool for the viewer.
- The graph page opens from a start point: a named graph, a list of documents or files (`db_list`), or a search hit. It grows by `graph_neighbors`. The whole-graph load comes back with g11.
- The reading desk does not move. A user's database holds no reading session, because nothing can open one there (section 3). So the desk would have nothing to list. The viewer stops serving the reading page. Its web files stay in the tree for g10 to reuse or delete.
- `hades-viewer dump`, `--hades-bin`, `--reading-socket`, `--reading-db`, `--password` and the private-address bind are removed. `backend_process.rs` and `reading.rs` are removed.

**The rule in `CLAUDE.md`.** Lines 64 to 66 say the viewer depends on no other HADES crate, shells out to `hades` and consumes the CLI's JSON, and to keep it that way. After g9 the first part becomes true again, because the crate drops `hades-core`. The rest is stale. Only the owner edits that file. Wording he could use: "Depends on no other HADES crate on purpose. It is a client of the MCP endpoint and consumes only its tool contract. Keep it that way." The same stale claim sits in `docs/frontend-workspace.md:7` and `docs/viewer-limits.md:3-4`, which the build step edits.

### 5.3 Client certificates on the MCP endpoint

**What a certificate adds.** A bearer token is sent in every request. Anything that sees one request can replay it: a log line, a config file, a debug dump. A private key is never sent. The server also turns away a stranger during the TLS handshake, before any HTTP is parsed.

**Who issues it** (depends on g9-cert-issuer). A small private authority, kept by the operator on the backend host.

- `hades user` makes the authority the first time it needs one. Its key is readable by root only. It sits beside the users folder from s34.
- The daemon reads only the authority's certificate, named by `--mcp-client-ca`. The daemon cannot read the authority's key, so a daemon that has been broken into cannot issue a certificate.
- The endpoint checks a client certificate with the standard verifier in rustls. HADES writes no certificate check of its own inside the handshake.
- The clients file still pins each certificate by its SHA-256, in a new field `cert_sha256`. A certificate the authority signed is refused unless its fingerprint is listed. So a stolen authority key alone connects to nothing.

**How it maps to the client and its tier.** The handshake's certificate gives a fingerprint. The fingerprint picks the entry. The entry gives the name, the tier, the account and the database, as the token does today. The seam is `TlsListener` (`mcp_tls.rs:118-192`) and `require_bearer` (`mcp_server.rs:193-218`).

**With the token** (depends on g9-cert-and-token). Both are needed, and both must pick the same entry. A right token with no certificate, or with another entry's certificate, gets the same 401 as a wrong token. The reply does not say which half failed.

**Rolling it in without a lockout.**

- Without a new flag the server asks for a certificate and accepts a client that has none. An entry that lists `cert_sha256` must present that certificate. An entry that lists none works by token alone, as today.
- A certificate the authority did not sign fails the handshake.
- `--mcp-require-client-certs` makes the handshake refuse a client with no certificate, and stops startup when any entry lists none. The deployed backend sets it once every client connects with one.
- With that flag on, `/healthz` also needs a certificate.

**The key exchange does not change.** `server_provider()` stays as it is. Certificates are ECDSA P-256, as the endpoint's own is today (`docs/mcp-deployment.md:228`). A recorded session is protected by the key exchange, which is post-quantum. A signature cannot be broken after the fact, so a classical signature is acceptable for now.

**Rotation and revocation.**

- Revoke: delete the fingerprint or the entry and restart the daemon. There is no revocation list. The pin is the list.
- Rotate: `hades user rotate <name>` issues a new key, certificate and token for that entry, and replaces the hashes. The old ones stop at the next restart.
- Expiry: 825 days, like the endpoint's certificate. `hades user list` shows the days left for each entry. The viewer shows a warning under 30 days.

**How `hades user` issues one.** `hades user add` runs the steps in the g7 design. Then it makes a key and a certificate for the entry, signs the certificate, and writes its hash into the entry. It writes one folder for the operator to carry to the user's machine. Every file is mode 0600 in a folder of mode 0700. Nothing in it is printed.

```
laptop/
  authority.crt
  client.crt
  client.key
  client.token
```

The command that adds an agent entry in the g8 design writes the same folder for that entry.

**On the user's machine.**

- The viewer is started with the endpoint's address and the person's folder.
- Claude Code reads its certificate and key from `CLAUDE_CODE_CLIENT_CERT` and `CLAUDE_CODE_CLIENT_KEY`, and trusts the authority through `NODE_EXTRA_CA_CERTS`. Those are its documented settings. They point into the agent's folder.
- `hades-viewer claude-setup` prints the block of Claude Code settings for all of this: the MCP entry, those three variables, the hooks in 5.5, and a deny rule for the person's folder. It prints. It does not edit Claude Code's files. The hook matcher follows the name the MCP entry has in Claude Code, and printing both keeps them the same.

### 5.4 Which credential each process holds

The g7 design left one question to g9: whether the front end and Claude Code need separate credentials for one user. The g8 design needs the answer for its commit rule, and it defines the entries (g8 design, part 2). A user has one person entry. An agent entry names its user with `agent_of`. g9 defines no second shape. It adds one field to both kinds of entry and says which process holds which.

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    cert_sha256: <64 lowercase hex>
    arango_user: laptop
    default_db: laptop_kb
  - name: reader
    tier: read
    token_sha256: <64 lowercase hex>
    cert_sha256: <64 lowercase hex>
    agent_of: laptop
```

- The viewer process holds the person's entry. In the g8 design only that entry may commit.
- Claude Code holds an agent entry.
- Each entry has its own key, certificate and token.
- Until g8's first step lands, a user has one entry. The viewer and Claude Code then both use it.
- The limit of this wall: both folders belong to the same OS user. Two entries stop an accident and a confused agent. They do not stop a hostile process that runs as that user and reads the person's key. `docs/guided-reading.md:57-58` states the same limit today.

### 5.5 The hook pairing

**What paired means.** One Claude Code session on the user's machine has been picked in the front end (depends on g9-paired-sessions). From then on, each prompt in that session carries the facts of what is open in the front end. Each HADES tool the session calls makes the front end read its open views again.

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

The block goes in Claude Code's user settings file, so it applies in every folder (depends on g9-paired-sessions).

**The hook never blocks.** It always exits 0. It waits 300 ms for the viewer and then prints nothing. With the front end closed, a prompt runs as if no hook were installed.

**How the session learns what is open.** The page tells the viewer process whenever the view changes: `POST /api/view`, behind the same-origin gate. The process keeps the view of the tab that last had focus, in memory only. On `UserPromptSubmit` the hook prints the packet when both are true: the session is paired, and the view has changed since that session last got it. Claude Code adds what a `UserPromptSubmit` hook prints to the agent's context.

**What a hook may put into the agent's context.** Only the packet below. It is at most 4,000 characters. A field appears only when the front end has that thing open.

```
HADES front end, view at 2026-12-24T18:03:11Z
database: laptop_kb
workspace: ws_41 "Attention papers"
document: documents/lost_in_the_middle "Lost in the Middle", source sha256 9f2c...
selection: block b_0042, characters 118 to 402
selection_text: "the quoted passage, as a JSON string"
graph: codebase_graph, node codebase_symbols/abc123
proposals waiting for review: 2
```

- The packet states what is open. It gives ids, titles, positions and counts.
- It holds no direction, no tool name, no credential and no path on the user's machine.
- The only text from a document is its title, cut to 200 characters, and the selection, cut to 1,200 characters. Both are written as quoted JSON strings on one line.
- The fixed words of the packet pass the directive-phrase test that MCP text passes today (`mcp_protocol_tests.rs:349`, `:377`).
- The workspace and proposals lines are g8's, the document and selection lines are g10's, and the graph line is g11's. g9 builds the packet with the fields the viewer has when it is built: the database, the named graph, and the selected node or edge.
- The front end shows the last packet word for word, with the session it went to.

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

**What in guided reading survives.** Everything on the backend that is not chat.

- Sources, extraction, sessions and the event history with its hash chain.
- The stages, boundaries, highlights, corrections, pins and focus.
- Proposals through `reading_propose`, and acceptance by the person.
- `reading_context` and the export.

The backend keeps all of it. The viewer stops serving the reading page until g10 (5.2).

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

## 6. Decisions for Todd

**Who issues a client certificate.** This fixes what the operator must guard and how much certificate code HADES owns. It is hard to change once certificates are handed out.

```decision g9-cert-issuer
question: Who issues the client certificates for the MCP endpoint?
options:
- private-authority: hades user signs each certificate with an authority key kept root-only on the backend host. The endpoint uses the standard verifier and still pins each fingerprint. It costs one more root-only secret.
- pinned-self-signed: Each certificate signs itself and only its fingerprint is listed. There is no authority key to guard. It costs a certificate check of HADES's own inside the TLS handshake, and nothing enforces an end date.
recommend: private-authority
about: s23
```

With `pinned-self-signed`: in 5.3 the authority, `--mcp-client-ca` and the signing step go away, and the endpoint gets its own verifier. The viewer trusts the endpoint's certificate file directly. The `cert_sha256` field and everything else stay.

**Certificate with the token, or instead of it.** This sets how many secrets each client carries. It also decides whether the token check that runs today stays as a second wall.

```decision g9-cert-and-token
question: Does a client present both a certificate and a bearer token, or does the certificate replace the token?
options:
- both: Every client presents a certificate and a token, and both must pick the same entry. Two independent checks. It costs two secrets to issue and rotate for each entry.
- certificate-replaces-token: An entry with a certificate needs no token. One secret for each entry and no token in Claude Code's config. It costs the second check, and it rests on Claude Code presenting its certificate on every call, which is not verified.
recommend: both
about: s23
```

With `certificate-replaces-token`: `token_sha256` becomes optional for an entry that lists a certificate, the folder loses its token file, and `claude-setup` prints no header.

**Which Claude Code sessions get the view.** The person may run several sessions at once, most of them on unrelated code. This decides whether those sessions carry reading context and pay tokens for it.

```decision g9-paired-sessions
question: Which Claude Code sessions on the machine receive what is open in the front end?
options:
- picked-in-front-end: The hooks are installed once for the user. Every session shows in a list in the front end, and only the sessions the person picks get the view. It costs a small list and one click for each session.
- one-folder: The hooks sit in one folder's project settings. Every session started there is paired and no other ever is. Nothing to pick. It costs chatting about the library from that one folder only.
- every-session: Every session on the machine gets the view. Nothing to build or pick. It costs unrelated sessions carrying reading context.
recommend: picked-in-front-end
about: s23
```

With `one-folder`: the pick goes away, and `claude-setup` prints a project settings file. With `every-session`: the pick goes away and the hook prints the packet for any session. The list of sessions stays in both, as a display.

**When the tunnel viewer goes, and the reading desk with it.** After g7 the tunnel viewer shows only the database that is set aside. The reading desk works only there. It does not come to the laptop with the viewer, because every action in it is admin tier and no network client gets admin.

```decision g9-tunnel-retire
question: When is the tunnel viewer on the backend host removed, and what happens to the reading desk?
options:
- read-first: It goes as soon as search and the graph work over MCP, and the reading desk goes with it until g10 brings the document view. Smallest g9, and it matches the hub note. It costs having no reading desk anywhere until g10.
- retire-last: The same build, but the backend host keeps today's viewer until g10 lands. The reading desk stays in use through the tunnel. It costs g9 staying open, an old viewer binary that main can no longer build, and a plan that leans on the database that is set aside.
- desk-in-g9: g9 also moves the reading desk onto MCP, then removes the tunnel. It needs g8's commit tier, upload in parts, extraction as a job and source bytes in ranges. It costs one more build step, and g10 may rebuild the same screens.
recommend: read-first
about: s23
```

With `retire-last`: step 4 below splits. Its deploy part runs after step 3, and its removal part waits for g10. The two viewers need different local ports. With `desk-in-g9`: a fifth step comes before step 4 and after g8's first step. The reading page stays in the viewer, and the three reading gaps in the table in 5.2 are built here.

## 7. Calls of mine

Each can be overruled before the plan is written.

1. **The viewer process is the MCP client, not the page** (approach A).
2. **`hades-frontend` drops `hades-core` and speaks MCP as JSON over HTTPS.** One contract, and a small separate binary.
3. **Fixed routes only.** The page shows text from documents. A bad script in the page must not reach every tool.
4. **Loopback only, with a cookie from a one-time link.** The viewer now holds a credential, so a network bind would hand the person's entry to the network.
5. **No database picker.** One user has one database.
6. **g9 adds no tool for the viewer.** Each gap goes to the goal that owns it.
7. **`hades-viewer dump` is removed.** Its job was to prove the CLI contract, which ends.
8. **g9 follows g8's person and agent entries.** Two designs must not define one file twice. The viewer holds the person's entry, because only the person commits.
9. **The certificate check is optional until `--mcp-require-client-certs`.** It is the same pattern as `--mcp-require-accounts`, and no working client is locked out.
10. **The authority also signs the endpoint's own certificate.** Each client then trusts one file, and a new endpoint certificate needs no copy to each client.
11. **The authority's certificate is limited to the backend's own names, if the tools allow it.** Claude Code trusts that file for every connection it makes.
12. **`hades user` makes the keys on the backend host.** The other way is a signing request made on the user's machine. That keeps the key at home and costs two trips.
13. **Command hooks and a Unix socket.** A file permission is the lock, and it works on every event. An HTTP hook needs a secret and cannot run on `SessionStart`. A state file cannot carry the refresh signal back.
14. **The packet is sent only when the view changed.** A view that did not change costs no tokens.
15. **The selected text rides in the packet.** It comes from a document, so it can say anything. It is capped and quoted. The other choice is ids only, which costs the agent one call and loses a selection that was never saved.
16. **HADES keeps no record of what a hook sent.** Claude Code's transcript holds it. The exchange journal goes with Codex.
17. **`reading_exchange_context` is removed.** Nothing writes an exchange any more, and a tool must earn its place in every agent's context. The g8 design lists this tool as staying.
18. **The "Waiting for review" list is g9's.** It is where a proposal shows up, which this goal was asked to design. It is one list and two buttons on g8's operations.
19. **`claude-setup` prints and does not write.** Claude Code's settings files belong to the person.
20. **The tray's copy packet loses one sentence.** It says "Resolve IDs for full content and check source versions" (`web/workspace-model.js:64`). That is a direction to an agent.
21. **The whole Codex chat goes in the step that moves the viewer.** The viewer's chat route needs `hades-core`, which that step drops.

## 8. Checks

**Certificates.**

- With the right certificate and token, a call works.
- The right token with no certificate is refused with 401. So is the right token with another entry's certificate.
- A certificate the authority did not sign fails the handshake.
- A classical-only key exchange and TLS 1.2 still fail, with the commands at `docs/mcp-deployment.md:243-246` plus a client certificate.
- With `--mcp-require-client-certs`, a client with no certificate fails the handshake, and an entry with no fingerprint stops startup by name.
- After `hades user rotate`, the old certificate is refused and the new one works.
- Claude Code, started with its certificate variables, lists the tools.

**The viewer on MCP.**

- On a machine with no `hades` binary and no ssh forward, `hades-viewer serve` shows the user's database. A search returns hits. A hit opens its node, its text and its neighbors.
- The browser's network panel shows requests to loopback only.
- A test holds a known token and key. It asserts that no route's response, no log line and no error carries either.
- A request without the cookie gets 401. A bind to any address but loopback stops startup.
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

## 9. Proposed build steps

1. **Client certificates on the MCP endpoint, issued by `hades user`.**
   Touches `crates/hades-cli/src/commands/mcp_tls.rs`, `mcp_clients.rs`, `mcp_server.rs`, `daemon.rs`, the `hades user` command from s35, `docs/mcp-deployment.md`, `deploy/systemd/README.md`.
   Its first task is to confirm that Claude Code presents its certificate on tool calls (see "Not verified").
   Check: on a test endpoint, the certificate checks in section 8 pass.

2. **`hades-viewer` speaks MCP and runs on the user's machine, and the Codex chat is removed.**
   Touches `crates/hades-frontend/` (source, `web/`, `Cargo.toml`), the reading tools in `mcp_server.rs`, every file in the table in 5.6, `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `docs/guided-reading.md`.
   Check: the viewer checks and the Codex checks in section 8 pass on a machine with no `hades` binary.

3. **Pair the front end with Claude Code by hooks.**
   Touches `crates/hades-frontend/` (the socket, the `hook` and `claude-setup` commands, the session list and the review list in `web/`), `config/examples/`, `docs/frontend-workspace.md`.
   Check: the pairing checks in section 8 pass.

4. **Deploy g9, and retire the tunnel viewer** (depends on g9-tunnel-retire).
   Touches `deploy/systemd/hades-viewer.service` (removed), `deploy/systemd/README.md` (the interim section goes, a front end install section comes), `docs/installation.md`.
   Check: the backend runs with `--mcp-require-client-certs`. The laptop's front end and Claude Code each connect with their own certificate. The backend host runs no viewer unit and nothing listens on its port 8088. The laptop holds no ssh forward.

Step 1 needs s35. It does not need g8. It adds a certificate to every kind of entry that exists when it is built. Step 2 needs step 1, so the viewer is written once against the final credential. Step 3 needs step 2. Its review list needs g8's second step, and the rest of step 3 does not.

## Assumes from other goals

- **g7 (s34, s35, s36).** A client entry names an account and a database. `hades user add`, `rotate`, `remove` and `list` exist, with a users folder. g9 adds certificates to that command and that file.
- **g8.** Its person and agent entries (`agent_of`), and the command that adds an agent entry. Its commit tier, which only the person's entry holds. Its `propose`, `proposals`, `commit` and `decline` operations. The workspace id and name that the packet shows. That one user holds one database, so the viewer needs no picker.
- **g10.** It decides what becomes of the reading desk, and until then the front end has none. It says how a document's text and bytes reach the page from another machine: originals of up to 8 MiB against a 2 MiB reply, and extraction of up to ten minutes against a 60 second call. It gives the document id and the selection anchor that the packet names.
- **g11.** It brings back the whole-graph view with a server-side overview. It gives the graph focus that the packet names.
- **g13.** Its mapper is a mode of `hades-viewer` and shares the viewer's MCP client and the person's credential. Its `home.yaml` keeps the lookup fields of `codebase.yaml`, which two rows in 5.2 need. If g13's first step is built before step 2 here, it writes that MCP client and step 2 takes it over.
- **g14.** It owns the backup scripts that name Codex transcript paths.

## 10. Not verified

- **Whether Claude Code presents its client certificate on MCP tool calls.** Its public network page says the certificate variables apply to the sign-in requests it sends to a remote MCP server. I found no statement about tool calls. If it does not, the agent's entry stays on its token. `--mcp-require-client-certs` then waits until Claude Code can present one, or until the agent's calls go through the local viewer process.
- **Whether a rustls client accepts the endpoint certificate that is deployed today.** The documented `openssl req -x509` command may mark that certificate as an authority, which rustls refuses for a server. Call 10 replaces that certificate in any case.
- **The exact rustls 0.23 calls** for an optional client certificate, and how axum 0.8 hands the handshake's certificate to `require_bearer` through `TlsListener`. I wrote both from memory of those libraries.
- **Whether name limits on the authority's certificate** work in rcgen, rustls and Node together (call 11).
- **The hook facts.** They come from Claude Code's public hooks page as read on 2026-12-24: the event names, that a `UserPromptSubmit` hook's output is added to context, the cap of 10,000 characters, command hooks on `SessionStart`, the `mcp__<server>__.*` matcher, and `async` for command hooks. I did not read the last part of that page. No hook was run.
- **The s34 branch.** I read its change to `mcp_clients.rs` only, at commit c66a4c2. It is in review and may change.
- **The g8 and g13 designs.** I read both drafts, at commits e050cfe and bffe73e. Neither is approved, and both can change. The g10 and g11 designs were not written.
- **Nothing was run.** Every claim about the code comes from reading files at commit 60b5c6a. `db_lookup` returning a file's chunks in a user database is read from the schema file, not tried.

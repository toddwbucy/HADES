# Design: the MCP endpoint on rmcp 3.x, stateless, with Origin validation (plan step s10)

Status: approved and built on branch `docs/mcp-rmcp3-design` (PR 265). Where the
built code differs from the first draft, this file records what was built and
why: section 2 items 4 to 6 (dispatch detachment, HTTP/1-only, and the shutdown
order of ruling R7) and the section 3 status table.

Plan position: goal g4, "MCP endpoint on the 2026-07-28 spec (rmcp 3.x)". Step s10
ports the endpoint. Step s11 adds OAuth authorization and runs `ingest_start` as an
MCP Task. This design leaves room for s11 and does not build it.

Authority: CLAUDE.md, the section "One dispatch layer, two front doors" with its
"Provisioning" subsection, and rules 1 to 4. Related documents are
[daemon-protocol.md](../../daemon-protocol.md),
[model-operation-vocabulary.md](../../model-operation-vocabulary.md),
[mcp-deployment.md](../../mcp-deployment.md) and the
[test matrix](../../specs/workstation-specific-tests.md).

## Sources and versions relied on

- MCP specification revision 2026-07-28. The pages read were the
  [changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog),
  [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http),
  [Versioning and Compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning),
  [Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)
  and the [Tasks extension overview](https://modelcontextprotocol.io/extensions/tasks/overview).
- The previous revision, 2025-11-25, is the newest one HADES speaks today.
- rmcp 3.14.0, published on crates.io on 2026-12-14. Its source and CHANGELOG.md
  were read from the published crate. Its MSRV is 1.88, below the pinned 1.98.1.
  The 3.x line began with 3.0.0 on 2026-07-28. The GitHub repository is
  modelcontextprotocol/rust-sdk.
- rmcp 2.2.0, the version in `Cargo.lock` today, read the same way for comparison.

Every claim this design makes about rmcp 3.14 behavior was **read from source,
not run**. Section 2 opens the implementation with a spike that runs them, and
names the fallback for each one that fails.

Decisions marked **the planner's call** were made in this design, not by the
operator. They are the ones to check while reading.

## 1. Today

> Section 1 is the state before s10. `--mcp-token-file` was removed in s11. See
> [MCP deployment](../../mcp-deployment.md#clients-and-credentials).

### Transport

`hades daemon --mcp-bind ADDR --mcp-token-file FILE` serves MCP over Streamable
HTTP on one TCP address. `ensure_private_bind` refuses anything but loopback,
RFC 1918 or IPv6 unique-local. The axum router has two routes. `/healthz` is open.
`/mcp` sits behind two middleware layers. `require_bearer` checks
`Authorization: Bearer` against the token file in constant time and answers 401.
`enforce_body_limit` caps a body at 16 MiB, reads it within 15 seconds, and admits
at most 64 bodies at once. Below that is rmcp 2.2's `StreamableHttpService`.
`AdmittedListener` caps the endpoint at 64 TCP connections, each with a 300-second
lifetime.

rmcp 2.2 validates the `Host` header. HADES gives it `localhost`, `127.0.0.1`,
`::1` and the bind address. rmcp 2.2 can also validate `Origin`, but only when its
`allowed_origins` list is non-empty. HADES never sets that list, so **the endpoint
does not validate Origin today**.

### Sessions

The endpoint is stateful. rmcp's `stateful_mode` defaults to true, so `initialize`
mints an `Mcp-Session-Id` and every later request must carry it. HADES wraps rmcp's
`LocalSessionManager` in its own `BoundedSessionManager`
(`crates/hades-cli/src/commands/mcp_sessions.rs`, 898 lines). It caps sessions at
32, retained requests at 64 and SSE streams at 64. It keeps a request's admission
alive through SSE resume and cancellation, and it rewrites any response over 2 MiB
into a small `MCP_RESPONSE_TOO_LARGE` error that keeps the request id. Most of that
file exists only because sessions exist.

### How the agent-tier policy is applied

`daemon.rs` builds one `ConnectionPolicy` at startup from the flags. It is
`ConnectionPolicy::agent_only()` by default. The service factory captures it, so
every `HadesMcpServer` instance holds the same policy. Each tool builds a
`DaemonCommand`, and `HadesMcpServer::run` serializes it to the daemon frame
format and calls `service::handle_request` with that policy. The serialized frame
never carries a `session` field, so the service layer resolves the session to the
policy ceiling, which is Agent. The tier check, the provisioning limits and
dispatch all happen in `hades-core::service`, exactly as for the Unix socket. The
result goes back as one text content block holding the HADES envelope, with
`isError` set when `success` is false.

### Provisioning flags

`--mcp-db-prefix` and `--mcp-ingest-root` turn on the Provisioning tier only when
both are given. One alone logs a warning and leaves it off. An empty prefix stops
startup. With both, the policy is `agent_with_provisioning(limits)`. The ceiling
stays at Agent. `--mcp-guided-reading` grants provisioning with prefixes but no
ingest roots, and the service layer then allows only `reading_propose`. The
prefixes also widen `PoolCache`, the per-database allowlist that scopes reads.

## 2. The port

### What "stateless" means here

The 2026-07-28 revision removes protocol-level sessions and the `Mcp-Session-Id`
header (SEP-2567). It removes the `initialize` handshake (SEP-2575). Every request
carries its protocol version, client capabilities and client info in `_meta`, and
the HTTP POST repeats the version in `MCP-Protocol-Version`. The new
`server/discover` method is mandatory for servers. The GET stream, SSE resume with
`Last-Event-ID`, and `ping` are gone. On HTTP, closing a response stream is the
cancellation signal. A server that speaks only this revision should answer GET and
DELETE with 405 and should ignore an `Mcp-Session-Id` header without minting or
echoing one.

In rmcp 3.x the switch is `StreamableHttpServerConfig::legacy_session_mode`, which
3.0 renamed from `stateful_mode`. Requests at 2026-07-28 are always served
statelessly, whatever the setting. With the setting false, rmcp also serves legacy
requests statelessly. It answers a legacy `initialize` without minting a session
ID, and it serves later legacy requests with no session at all. Each POST builds a
fresh handler from the service factory and runs one request. GET and DELETE get
405. So "stateless" in this design means three things. No session ID is minted or
read. No request depends on an earlier one. The only state shared between requests
is process state that does not belong to any client: the per-database pool cache
and the admission budgets.

### Decision: one stateless server for both protocol eras (the planner's call)

The spec calls a server that answers both modern and legacy clients "dual-era".
HADES will be dual-era and stateless in both eras. A modern client gets
2026-07-28 behavior. A legacy client that sends `initialize` gets an answer with
no session ID, and its later requests are served one at a time. The 2025-11-25
revision already allowed a server not to assign a session, so this is legal for
legacy clients. It keeps today's clients working while removing all session code.

Supported versions, overriding `ServerHandler::supported_protocol_versions`:
2026-07-28, 2025-11-25, 2025-06-18 and 2025-03-26. The 2024-11-05 HTTP+SSE era is
not served, as today.

### First step: a spike that runs the rmcp claims

**The planner's call.** The implementation PR starts with a throwaway spike. It
proves the rmcp 3.14 behavior this design relies on before any HADES code moves.
The spike serves a stub `ServerHandler` with one tool through
`StreamableHttpService` and the configuration below. It drives that stub with two
real clients. The legacy client is rmcp 3.14's client pinned to 2025-11-25, and
the repository's Python checker in legacy mode. The modern client is rmcp 3.14's
client at 2026-07-28.

The table lists each claim, where this design got it, and the fallback if the
spike shows it false.

| Claim | Read from source | Fallback if the spike fails it |
|---|---|---|
| With `legacy_session_mode(false)`, a legacy `initialize` is answered with no `Mcp-Session-Id` | The stateless branch of `handle_post` in `transport/streamable_http_server/tower.rs` | Modern-only. Drop the legacy versions and tell legacy clients to upgrade. |
| Legacy follow-up requests with no session ID are served | The same branch, through `NegotiatingStatelessHttpService` | Modern-only, as above. |
| `Extension<http::request::Parts>` is present on every stateless path, modern and legacy | Both `serve_negotiated_request_directly` and the legacy stateless path insert `Parts` into the request extensions | Keep the policy on the server struct for s10, as today, and move it onto the request in s11. |
| `with_max_request_body_bytes` raises the 4 MiB default to 16 MiB | `DEFAULT_MAX_REQUEST_BODY_BYTES` and `expect_json` | Keep HADES's outer 16 MiB layer and record 4 MiB as the new MCP limit, under Changed. |
| A listed Origin passes. An unlisted, `null` or malformed one gets 403. A missing one passes. An empty list with `enforce_origin_validation()` refuses every present Origin. | `validate_origin_header` and `origin_is_allowed` | Write the Origin check as HADES's own tower layer, the alternative in section 5. |
| `NeverSessionManager` never mints a session ID, and GET and DELETE get 405 | `session/never.rs` and `StreamableHttpService::handle` | Stop and re-plan. This is the core of the port. |

The spike's evidence goes in the implementation PR description. Its code is not
merged.

### API changes, file by file

| File | Change |
|---|---|
| `Cargo.toml` | `rmcp = { version = "3.14", features = ["server", "transport-streamable-http-server"] }`. The feature names are unchanged. Refresh `Cargo.lock`. |
| `crates/hades-cli/src/commands/mcp_server.rs` | The bulk of the work. Detailed below. |
| `crates/hades-cli/src/commands/mcp_sessions.rs` | Delete. Its response-size bound moves into `mcp_server.rs`. Remove `mod mcp_sessions` from `commands/mod.rs`. |
| `crates/hades-cli/src/commands/mcp_memory_benchmark.rs` | Keep the opt-in, ignored benchmark, retargeted at stateless JSON responses. It is included from `mcp_server.rs` instead of `mcp_sessions.rs`. |
| `crates/hades-cli/src/commands/transport_limits.rs` | Behavior unchanged. Rewrite the `MCP_CONNECTION_LIFETIME` comment, which explains the lifetime in terms of sessions. |
| `crates/hades-cli/src/commands/daemon.rs` | Pass the resolved Origin allowlist and rmcp's own shutdown token into `build_app`, and the listener token into `serve_app`. Stop admitting when shutdown is requested, then stop and drain as described below. |
| `crates/hades-cli/src/main.rs` | New `--mcp-allowed-origin` flag. See section 3. |
| `crates/hades-core/src/config/types.rs` | New optional `mcp` section holding `allowed_origins`, with `#[serde(default)]` so existing YAML still loads. |
| `config/hades.yaml` | Commented example of the `mcp` section. |
| `scripts/check_mcp_workflow.py` and its tests | Speak 2026-07-28 by default, keep a `--legacy` switch, and stop expecting a session ID. |
| `docs/mcp-deployment.md`, `docs/daemon-protocol.md`, `docs/specs/workstation-specific-tests.md` | Document statelessness, Origin, and the new test module. |
| `CHANGELOG.md` | Entries under Changed and Security. |

Inside `mcp_server.rs`:

1. **Server config.** The service is built with the session manager type
   `NeverSessionManager` and this configuration:

   ```rust
   StreamableHttpServerConfig::default()
       .with_legacy_session_mode(false)
       .with_json_response(true)
       .with_allowed_hosts(allowed_hosts)
       .with_allowed_origins(allowed_origins)
       .enforce_origin_validation()
       .with_max_request_body_bytes(MAX_BODY)
       .with_cancellation_token(rmcp_shutdown)
   ```

   `rmcp_shutdown` is rmcp's own token, not a child of the token axum's
   listener watches (ruling R7, item 6 below).

   `json_response` makes a plain tool call return `application/json`. rmcp falls
   back to SSE on its own if a handler emits a notification first. rmcp 3.x
   enforces its own body cap with a 4 MiB default, so it must be raised to the
   documented 16 MiB or bodies between 4 and 16 MiB would start failing.
   `stateless_protocol_metadata_required` stays false, because true would reject
   every legacy request.

2. **Renamed types.** `ServerInfo` is deprecated in favor of `ServerConfig`.
   `get_info` returns `ServerConfig` with the same capabilities, identity and
   instructions. rmcp copies the instructions into the `server/discover` result.
   CI runs Clippy with `-D warnings`, so every deprecated name has to go.

3. **Authority from the HTTP layer.** See the next subsection.

4. **Dispatch detached from the HTTP request.** rmcp 3.14 runs each handler on its
   own task, and a client hang-up only cancels the request's cancellation token,
   which no HADES tool reads. rmcp therefore does not cut a write short by itself,
   and no rmcp change, nor any future tool that reads that token, may do so either.
   (The first draft of this design assumed rmcp cancelled the handler, after rmcp
   #857. The ported code showed otherwise.) The Unix transport has no such token:
   `handle_request` runs to its timeout whatever the peer does. HADES detaches
   dispatch anyway, so the guarantee is HADES's own and does not rest on rmcp:
   `run` spawns `handle_request` on its own task and awaits the join handle.
   Dropping the HTTP future then drops only the wait, as the test
   `dropped_run_future_does_not_cancel_dispatch` shows. An agent that gives up on a
   slow `kg_add_edge` or on `ingest_start` while it records the child leaves no
   write half done. Every dispatch still ends within the 60-second
   `REQUEST_TIMEOUT`. The in-flight budget and shutdown are described next.

5. **The in-flight budget.** **The planner's call.** A process-wide semaphore of
   64 dispatch permits bounds the spawned tasks. It replaces the request budget that
   `mcp_sessions.rs` held. `run` takes a permit first, before
   `PoolCache::entry_for`, so a refused call costs nothing, not even a pool lookup.
   The permit moves into the spawned task and is released only when the dispatch
   ends, whether or not anyone is still waiting for it.

   Three limits of 64 then apply, and they count different things. The listener
   cap counts open TCP connections. The body permit in `enforce_body_limit` is held
   across `next.run`, so it counts HTTP requests on `/mcp` that have not returned a
   response. The dispatch permit counts dispatches that have not finished. In this build axum's
   `serve` also accepts HTTP/2 with prior knowledge (h2c), because feature unification
   enables hyper-util's `http2`. Left alone, one admitted connection could multiplex
   many requests past the 64-connection cap, each buffering up to 2 MiB. So `/mcp`
   answers 505 to anything but HTTP/1.0 and 1.1, before the bearer check and before
   the body is read, and a connection carries one request at a time.
   While every client stays connected, the first two limits keep dispatches at 64
   or fewer, and the third never refuses. It refuses only when clients abandon
   dispatches. A client that disconnects frees its connection and body permit at
   once, but its dispatch runs on to completion. A client that disconnects and
   retries in a loop can therefore fill the 64 dispatch permits while holding few
   connections. So the busy refusal is reachable, and it is the limit that stops
   that loop from piling up work.

   A busy refusal is a tool result, not a JSON-RPC error, in the existing tool
   error style: `isError` is true and the text is the HADES envelope with
   `success: false`, the stable code `MCP_BUSY`, and a message that says the
   endpoint has 64 calls in flight and to retry with backoff. The dispatcher is
   never called.

6. **Shutdown drains in-flight dispatches.** **The planner's call; order fixed by
   ruling R7.** Before this step `daemon.rs` cancelled the MCP token and waited 5
   seconds for the serve task. Detached dispatch tasks would outlive that wait. So
   the spawned tasks are tracked in a `tokio_util::task::TaskTracker`.

   The first build handed rmcp a child of the listener's token, so one cancel
   stopped both. That cut every waiting call short: rmcp answers a request whose
   handler has not replied with a bodiless plain-text 500 ("empty response") the
   moment its token fires, while the detached dispatch could still commit during
   the drain. A client then saw a failure over a write that landed. rmcp now gets
   its own token, and `EndpointShutdown::stop` runs in this order:

   1. Stop admitting. A shared flag flips, and any call that arrives after it gets a
      tool result with `isError` true and the code `MCP_SHUTTING_DOWN`. The daemon
      flips it as soon as shutdown is requested, not when the Unix listener has
      finished stopping, because that waits on reading chats without a bound. The
      flag is flipped again here, which is harmless.
   2. Cancel the listener token. axum stops accepting connections and closes idle
      ones; a request already in flight on an HTTP/1 connection runs on and its
      connection closes after the response.
   3. Close the tracker and wait for it, bounded by **30 seconds**. Each dispatch
      holds its permit until it ends, so the wait ends when the last one does. A
      call whose dispatch ends in this window is answered with its result as
      usual. If 30 seconds pass, log one `warn` with the number of dispatches
      still running and the tool name of each.
   4. Wait up to **1 second** for the serve task with rmcp still waiting. The drain
      returns the moment the last dispatch task ends, before the tool has handed
      its result to rmcp, and rmcp's wait is an unbiased `select!` against its
      token; cancelling straight after the drain still turned a finished call
      into a 500 every time in testing. With every dispatch finished the serve
      task ends here at once.
   5. Cancel rmcp's token. A call whose dispatch is still running gets rmcp's
      plain-text 500. The tokio runtime drops that dispatch when the daemon exits,
      cut short exactly as one that reaches its own timeout, and the `warn` is how
      an operator knows to check what it was writing.
   6. Wait up to **5 seconds** for the serve task.

   The bound is shorter than the 60-second request timeout on purpose. With the
   1-second grace, the 5-second serve wait and the ingest-job drain that already
   follows, the daemon still stops inside systemd's default 90-second stop timeout.
   The daemon unit sets no `TimeoutStopSec` of its own. One pre-existing gap
   remains: the ingest-job shutdown wait has no bound of its own, so after the MCP
   stop (at most 30 + 1 + 5 seconds) a long ingest can still run past that
   90-second timeout and be killed by SIGKILL. This design does not change that.

7. **Response bound.** `run` measures the serialized result against the same
   2 MiB limit and, when it is over, returns the same JSON-RPC internal error with
   the message `MCP_RESPONSE_TOO_LARGE: serialized response exceeds 2 MiB`. A
   client sees the same error as today.

8. **A dispatcher seam.** `run` calls a small `Dispatcher` trait instead of
   `PoolCache` plus `service::handle_request`. The production implementation is
   exactly those two. Tests supply a fake that records the policy and payload it
   was given. This is what lets the protocol tests in section 4 run without
   ArangoDB.

The `#[tool]`, `#[tool_router]` and `#[tool_handler]` macros, `Parameters`,
`ToolRouter`, `CallToolResult::success` and `CallToolResult::error` all exist in
3.14 with the same shape. A tool that returns `Result<CallToolResult, McpError>`
still converts through `IntoCallToolResult`. The 25 tool functions change only by
gaining the authority argument.

### Stateless mode and the per-request ConnectionPolicy

Today the policy is a field on `HadesMcpServer`, copied in by the service factory.
That works in stateless mode as it stands, because rmcp calls the factory once per
request and the policy is the same for every request. But it cannot carry anything
that differs between requests, and s11 needs exactly that: a policy derived from
each request's access token.

So s10 moves the policy onto the request. The authentication middleware, which is
`require_bearer` today, inserts an `Authority` value into the HTTP request's
extensions after it accepts the token. In s10 that value holds the startup policy.
rmcp places the request's `http::request::Parts`, extensions included, into the
handler's request context on every stateless path. Each tool reads `Authority` from
there with the `Extension<http::request::Parts>` extractor and passes its policy to
`run`.

```rust
#[derive(Clone)]
struct Authority {
    policy: ConnectionPolicy,
}
```

If the extension is missing, `run` refuses the call with an internal error and
never reaches the dispatcher. That fails closed if a future change mounts `/mcp`
without the middleware. `HadesMcpServer` keeps only the pool cache and the tool
router, neither of which is per client.

### "The transport gives authority, never request bytes" without sessions

With sessions, a policy could be pinned to a session at `initialize`. Without them,
every request has to establish its authority again, and a stateless request is
full of fields a client controls: the JSON-RPC body, `_meta` with its client info
and capabilities, the protocol version, `Mcp-Method`, `Mcp-Name` and any other
header. The rule is that none of these can raise authority. Only two things can.
One is the daemon's startup flags, which set the ceiling. The other is the
credential the middleware verified, which in s10 only admits the request and in
s11 will select a policy at or below that ceiling.

Concretely:

- The `Authority` extension is written only by the middleware. It is never parsed
  from the body or from `_meta`. A client cannot add an HTTP extension, because
  extensions are server-side request state, not headers.
- `run` builds the daemon frame from the typed tool arguments. The authority
  field is the top-level `session` on the frame, beside `command` and `params`.
  `run` never sets it, so the service layer resolves the session to the policy
  ceiling.
- Two tools do take an argument named `session`, and it is a different thing.
  `reading_context` (`ReadingReadArgs`, optional) and `reading_propose`
  (`ReadingProposeArgs`, required) take a guided-reading session id. It goes into
  the command's own parameters, `ReadRequest.session` and `Mutation.session`,
  which `DaemonCommand` serializes under `params`. The service layer reads
  authority only from the frame's top-level `session`, so a reading-session id can
  never be read as an authority claim, whatever its value.
- `clientInfo` and `clientCapabilities` from `_meta` are labels. HADES may log
  them. It never uses them to authorize anything.
- The tier check and the provisioning limits stay in `hades-core::service`,
  unchanged. Both transports still share one parse, authorize and dispatch path.

### The tool list and schemas

The tool surface carries over unchanged: the same 25 tools with the same names,
descriptions and input schemas, which come from the same `schemars` types.
rmcp 3.x uses schemars 1.x, as HADES already does. The 2026-07-28 revision loosened
`inputSchema` to any JSON Schema 2020-12 keyword, so the existing schemas,
including the nested `ReadingAgentAction` with `$defs`, stay valid. rmcp sorts
`tools/list` by name, which meets the new advice to return tools in a deterministic
order. It also fills the new `ttlMs` and `cacheScope` hints with `0` and `private`.
That is right for HADES, because in s11 the list may differ by caller and so must
never be cached by a shared intermediary.

Three things the new revision allows are deliberately left out of s10. Tool
annotations such as `readOnlyHint` and `destructiveHint` change how some clients
approve calls, and the reading desk's Codex runtime runs its own approval flow.
`structuredContent` with an `outputSchema` would change what clients receive. No
tool needs `x-mcp-header`. Keeping the list identical makes a regression easy to
see. A test compares the tool list before and after the port.

Errors keep their shapes. A HADES refusal is still a tool result with `isError`
true and the envelope as text. Protocol failures are JSON-RPC errors from rmcp.
The new protocol-reserved codes are -32020 for a header mismatch and -32022 for an
unsupported protocol version. HADES serves no resources, so the move of
resource-not-found from -32002 to -32602 does not affect it. JSON-RPC batching was
already removed in 2025-06-18. The new revision restates that a POST body holds
exactly one request, and rmcp rejects anything else.

### Breaking changes for existing MCP clients

- No `Mcp-Session-Id` is ever returned. Conforming legacy clients already treat it
  as optional. A client that sends one is not refused. The header is ignored.
- GET and DELETE on `/mcp` return 405. HADES never sent anything on the GET stream,
  so only the method changes.
- SSE resume is gone. A dropped response loses the request, and the client has to
  send it again under a new id. For `ingest_start` that can start a second job over
  the same tree. Content-hash incremental ingest makes the second run cheap, but
  the client does not learn the first job id. s11's Task handle is the fix.
  `reading_propose` is already idempotent by `request_id`.
- `notifications/cancelled` no longer stops anything. Modern clients cancel by
  closing the stream, and legacy notifications get 202 and are ignored. Because of
  the detached dispatch above, neither stops work that has started. That matches
  the Unix transport.
- A request with a protocol version HADES does not support gets 400 with -32022 and
  the supported list. A modern request with missing or mismatched `Mcp-Method`,
  `Mcp-Name` or `MCP-Protocol-Version` gets 400 with -32020.
- Responses to plain tool calls become `application/json` instead of a one-event
  SSE stream. Both forms were always allowed, and the repository's checker reads
  both.
- A request whose `Origin` is not on the allowlist gets 403. Section 3 covers who
  that can affect.

## 3. Origin validation

### What the spec requires

The Streamable HTTP page says servers MUST validate the `Origin` header on all
incoming connections to prevent DNS rebinding. If the header is present and
invalid, the server MUST answer 403 Forbidden, and the body MAY be a JSON-RPC error
with no id. The page sets no rule for a request without an Origin header. It also
says servers SHOULD bind only to localhost when running locally and SHOULD
authenticate every connection.

### Requests with no Origin header are allowed

The spec's MUST is conditioned on the header being present. A request with no
Origin is not from a browser page. Browsers attach `Origin` to every POST, and
every MCP message is a POST, so the attack the check exists for always carries the
header. The clients HADES is known to serve are agent processes such as Claude
Code and Codex, the repository's checker, and curl. As far as this design knows,
none of them sends `Origin`. Open question 1 asks the operator to confirm that for
the builds in use. Refusing a missing header would lock these clients out and
block no browser. rmcp 3.x behaves the same way: a missing Origin passes and a
present one must match.

### The allowlist

Three sources, highest priority first, following the HADES configuration order:

1. `--mcp-allowed-origin ORIGIN`, repeatable and comma-delimited, which needs
   `--mcp-bind`.
2. The environment variable `HADES_MCP_ALLOWED_ORIGINS`, comma-separated, read by
   the same clap argument.
3. `mcp.allowed_origins` in `hades.yaml`.

A higher source replaces a lower one. Lists are not merged, so the operator can
always see the effective list in one place. The daemon logs that list once at
startup.

**The planner's call:** the default is an empty list, enforced from the first
release, and an empty list refuses every present Origin. That is what rmcp's
`enforce_origin_validation()` does. Without that call rmcp treats an empty list as
"validation off", which is today's state. rmcp logs each refusal at `warn` with
the refused Origin's value. That log line is how an operator learns what to add to
the list when a client starts getting 403. The implementation PR checks that the
line carries the value and adds a HADES log line if it does not.

A warn-only first release, which logs a would-be refusal but serves the request,
was considered and rejected. The spec's rule is a MUST, so warn-only would ship a
release that is knowingly out of spec on the one check this step exists to add.
And the refusal is cheap to undo: the operator adds the logged Origin to the list
and restarts.

Each entry is an RFC 6454 origin: a scheme, a host and an explicit port, or `:*`
for any port. The literal `null` matches a sandboxed page's `Origin: null` and
should almost never be listed. HADES validates every entry at startup and refuses
to start on a bad one. A bracketed host must be an IPv6 literal, optionally with an
RFC 6874 `%25` zone id, which `http::Uri` also parses. rmcp silently skips entries
it cannot parse, and treats a port-less entry as "any port" with only a
deprecation warning. A typo would
otherwise quietly narrow or widen the list. This check sits beside the existing
bind, token and prefix checks in `daemon.rs`.

### Status codes

| Condition | Status | Source |
|---|---|---|
| No or wrong bearer token | 401 with `WWW-Authenticate: Bearer` | HADES middleware, unchanged |
| HTTP version other than 1.0 or 1.1 (for example h2c) | 505, before the token check and before the body is read | HADES middleware (ruling R6) |
| `Host` not on the host list | 403 | rmcp, unchanged |
| `Origin` present but not on the list, malformed, or not UTF-8 | 403, plain-text body | rmcp |
| `Origin` absent | passes this check | rmcp |
| Body over 16 MiB | 413 | HADES middleware and rmcp |
| 64 request bodies already in flight | 503, plain text "MCP request capacity is full" | HADES middleware |
| Body could not be read | 400, plain text "failed to read MCP request body", no JSON-RPC code | HADES middleware |
| Body not received within 15 s | 408 | HADES middleware |
| Missing `Accept` types | 406. Wrong `Content-Type`: 415 | rmcp |
| Unsupported protocol version | 400, JSON-RPC -32022 | rmcp |
| Header and body disagree, or a required header is missing | 400, JSON-RPC -32020 | rmcp |
| GET or DELETE | 405 with `Allow: POST` | rmcp |
| Call arriving after shutdown was requested | 200, tool result with `isError` and `MCP_SHUTTING_DOWN`; once the listener stops, new connections are refused | HADES |
| Call whose dispatch ends within the 30 s shutdown drain | 200 with its result | HADES and rmcp (ruling R7) |
| Call whose dispatch is still running at the drain bound | 500, plain text "empty response", no JSON-RPC body; the write may or may not have landed | rmcp |

The bearer check runs before rmcp, so a request with neither a token nor a valid
Origin gets 401, not 403. That order does not weaken anything. A browser page
cannot attach the token, which lives in the agent's configuration and not in a
cookie. A request that does carry a valid token is checked for Origin before any
handler runs.

### The LAN bind and the firewall

Origin is one layer among several, and it is worth being exact about what it adds
on this endpoint. In order, a request passes these checks:

1. The bind is a private address only.
2. The host firewall opens the port only to named client machines.
3. The Host header must be localhost or the bind address.
4. The Origin header, if present, must be on the list.
5. The bearer token must be valid.
6. The Agent tier ceiling and the provisioning limits apply.
7. ArangoDB's grants on the `hades` user apply.

The firewall admits a machine, not a program. A browser on a named client machine
is inside it. Classic DNS rebinding, where a hostile name is re-pointed at the
endpoint's address, already fails the Host check, because the browser sends the
hostile name. A page that posts straight to the endpoint's IP passes the Host
check, but it lacks the token. So on today's endpoint Origin is defense in depth,
not the only barrier. It becomes the main barrier in two cases. One is an endpoint
bound to loopback, where a local browser page can reach it. The other is any future
credential a browser holds on its own. The spec requires the check in any case.

An SSH tunnel to `127.0.0.1` keeps working: the Host is loopback and agent clients
send no Origin. An HTTPS reverse proxy in front of the daemon keeps working if it
does not add an `Origin` header. If it serves a browser-based client, that client's
origin has to be on the list.

## 4. Tests

### Protocol tests without ArangoDB

They live in a new file, `crates/hades-cli/src/commands/mcp_protocol_tests.rs`,
included from `mcp_server.rs` as a `#[cfg(test)]` module, the same pattern as the
existing test files beside their modules. They drive the real axum router through
`tower::ServiceExt::oneshot` with raw HTTP requests, so they can assert exact
status codes and headers. Tool calls reach the fake dispatcher from section 2,
which records the policy and payload and returns a canned envelope. No ArangoDB,
embedder or network is involved.

Each case states what it proves:

- **Discover and initialize.** `server/discover` returns 200, lists 2026-07-28 and
  the three legacy versions, advertises tools and carries the instructions. A
  legacy `initialize` at 2025-11-25 returns 200, negotiates that version, and has
  no `Mcp-Session-Id` header.
- **tools/list.** A modern request returns the 25 tools, sorted, with schemas that
  match a fixture generated from today's server, with no session header. A legacy
  `tools/list` with no session ID also succeeds.
- **Tool call.** A modern `tools/call` to `orient` reaches the fake once. The
  recorded policy equals the startup policy, and the payload is the expected
  daemon frame with no `session` field. A refusal from the fake comes back as
  `isError` with the envelope intact.
- **Authority comes from the transport.** This case uses `orient`, which has no
  argument named `session`, never a reading tool. An `orient` call that adds an
  unknown `"session": "admin"` argument, extra `_meta` keys and an
  `X-Hades-Session: admin` header still records the startup policy, and the
  recorded frame has no top-level `session`. A router built without the authority
  middleware refuses the call and the fake records nothing.
- **A reading-session id is not authority.** A `reading_context` call with
  `"session": "admin"` records the startup policy. The value appears only as
  `params.session` in the recorded frame, never as the top-level `session`.
- **Origin.** A disallowed Origin with a valid token gets 403 and the fake is never
  called. So do `Origin: null` and a malformed Origin. An allowed Origin gets 200.
  No Origin gets 200. With the default empty list, any Origin gets 403. Startup
  rejects a port-less entry and an unparseable one.
- **No session state across requests.** A request with a made-up `Mcp-Session-Id`
  is served normally, where a stateful server would answer 404. GET and DELETE get
  405. Two calls with different `clientInfo` both succeed with no handshake between
  them.
- **Version negotiation.** `MCP-Protocol-Version: 1900-01-01` gets 400 with -32022
  and a `supported` list. A header that disagrees with `_meta` gets 400 with
  -32020. A modern `tools/call` without `Mcp-Name` gets 400 with -32020.
- **Bounds.** A dispatch result over 2 MiB becomes the `MCP_RESPONSE_TOO_LARGE`
  error with the original id. A dropped HTTP future does not cancel a dispatch the
  fake is still running.
- **Busy.** The test holds the fake's dispatches open and fills a budget sized to
  2 for the test. The next `tools/call` returns HTTP 200 with a tool result whose
  `isError` is true and whose text is an envelope with `error_code` `MCP_BUSY`. It
  is not a JSON-RPC error, and the fake records no third call. Releasing one
  dispatch lets the next call through.
- **Shutdown.** After the admission flag flips, a call gets `isError` with
  `MCP_SHUTTING_DOWN` and the fake records nothing; the flag flips when the
  shutdown signal fires. A drain over a dispatch that ends in time returns at once.
  A drain over one that never ends returns at the bound, which the test shortens,
  and logs the warning with the tool name. Over a real loopback listener, a call
  whose held dispatch is released inside the drain gets HTTP 200 with its result,
  and one still held at a shortened bound gets rmcp's plain-text 500 while the
  shutdown still finishes inside its bounds (ruling R7).

The tests already in `mcp_server.rs` stay: bearer 401, Host 403, body 413 and 408,
`/healthz`, token-file parsing, the bind policy and the database allowlist. The
`mcp_sessions.rs` tests go with that file.

The two tests built on the ArangoDB HTTP mock (`cursor_mock`),
`mcp_smell_report_dispatches_database_only_under_agent_policy` and
`mcp_lookup_forwards_indexed_query_at_network_agent_ceiling`, also stay, so one
path still runs the real service layer under the agent policy without a database.
**The planner's call:** they keep calling the tool methods directly and do not move
to the router. The tool methods now take `Extension<http::request::Parts>`, so a
small test helper builds `Parts` with an `Authority` for `agent_only()` in its
extensions and passes it in. That is the test request context. `HadesMcpServer::new`
takes the production dispatcher built from the mocked pool cache and no longer
takes a policy. The router-level path is already
covered by the fake-dispatcher tests above.

### How CI runs them

They are unit tests in the `hades` binary, so the existing CI step
`cargo test --workspace --lib --bins` runs them with no new job and no services.
The matrix in `workstation-specific-tests.md` gets one sentence under the
service-free contracts naming the module. The Python checker's own unit tests
already run in the CI step for `scripts/tests`.

### After the port, on a real deployment

The opt-in live checks prove that a real client works. They are not CI gates.
`scripts/check_mcp_workflow.py` runs against the restarted daemon once in modern
mode and once with `--legacy`. The opt-in reading-desk check runs Codex through
the real viewer, daemon and MCP path. Both use databases created for the check,
per CLAUDE.md rule 3.

## 5. Approaches considered

### Stateless now, or keep sessions until s11

Keeping sessions would mean porting `BoundedSessionManager` to 3.x's changed
`SessionManager` trait (rmcp 3.0 added a distributed event store and several
session fixes since) while the protocol it serves is being retired. The 2026-07-28
behavior is stateless whatever HADES does, so a stateful port would carry two
models at once. s11 needs the stateless shape too, because Task polling and
per-request OAuth both assume each request stands alone. Going stateless deletes
about 900 lines of the hardest code in the crate and turns its budgets into one
semaphore. The cost is that legacy clients lose SSE resume and session-scoped
cancellation, which section 2 covers.

**Recommendation, the planner's call: stateless now.**

### Modern-only, or dual-era

Modern-only is simpler to reason about and is what the spec's new sections
describe. But a legacy client that meets a modern-only server fails with 400 and
has no way forward. Client support for 2026-07-28 was still rolling out when the
spec shipped, and nothing in this repository shows which version the agent clients
on the client machines speak. Dual-era costs nothing extra in rmcp: it is the same
configuration with legacy versions left in the supported list. A later change can
drop the legacy versions once the clients are known to be modern.

**Recommendation, the planner's call: dual-era, stateless in both eras.**

### rmcp's Origin check, or our own tower layer

rmcp's check is the spec's semantics, maintained upstream. It matches RFC 6454
tuples, handles default ports and `null`, logs refusals, and has had two fixes this
year (rmcp 3.4.0 and 3.5.0). Its weak points are that it skips unparseable entries
silently and that it runs after HADES's bearer layer. A layer of our own could run
first and also cover `/healthz`. But it would duplicate the matcher, and two
matchers can disagree. `/healthz` returns a constant and needs no protection.

**Recommendation, the planner's call: rmcp's built-in check**, with HADES validating the list at
startup and passing `enforce_origin_validation()` so that an empty list is strict.

### Policy on the server struct, or on the request

Leaving the policy on `HadesMcpServer` is the smallest port. But s11 would then
have to rebuild the factory and touch every tool anyway. Moving it to a request
extension now is mechanical, adds one fail-closed check, and makes s11 a change
to the middleware only.

**Recommendation, the planner's call: on the request, in s10.**

### Honor client disconnect, or detach dispatch

Honoring disconnect is what rmcp does by default and what the new spec describes
as cancellation. It would free resources sooner on long reads. But HADES handlers
were written for a transport that never cancels them, and a write dropped midway
leaves partial state with no record. Detaching matches the Unix transport. Real
cancellation for long work arrives in s11 as `tasks/cancel`, which is explicit and
reaches the job, not the HTTP request.

**Recommendation, the planner's call: detach, bounded by the dispatch budget, the existing timeout and the shutdown drain.**

## 6. What s11 needs, and where it plugs in

### OAuth authorization

- **Plug point.** The authentication middleware and the `Authority` extension.
  s11 replaces token-file lookup with access-token validation and puts a
  per-token policy in the extension. No tool changes.
- **Resource server duties from the Authorization page.** Serve OAuth 2.0
  Protected Resource Metadata (RFC 9728) at a well-known path. Answer 401 with
  `WWW-Authenticate: Bearer resource_metadata="..."` and the required `scope`.
  Validate that each token was issued for this server's canonical URI (RFC 8707).
  Answer an insufficient scope with 403 and `error="insufficient_scope"`. Never
  pass a token through to anything else.
- **Mapping scopes to policy.** A scope may select a policy at or below the
  startup ceiling and never above it. For example, a read scope gives
  `agent_only()`, and a provisioning scope gives `agent_with_provisioning` with the
  limits from the flags. The flags stay the ceiling, so a token cannot grant what
  the operator did not.
- **Principal.** `Authority` gains a principal, the token subject. s11 needs it to
  bind Tasks to their owner.
- **Status code clash.** Both an insufficient scope and a bad Origin give 403. The
  two are told apart by `WWW-Authenticate`, which only the scope refusal carries.

### ingest_start as an MCP Task

- **Advertise.** Add `io.modelcontextprotocol/tasks` to the capability
  `extensions`, which `server/discover` reports.
- **Create.** When a request's `_meta` client capabilities include the tasks
  extension, `ingest_start` returns a `CreateTaskResult` with
  `resultType: "task"`. Otherwise it returns the job id as today. The spec says
  never to return a task to a client that did not declare support.
- **Task id.** The ingest job id. It is already server-minted, random, 16 or 32
  hex characters, and durable in ArangoDB before `ingest.start` returns. That
  meets the rule that a task exists before its handle is returned.
- **tasks/get.** Dispatches `ingest.status` and maps its states. `starting` and
  `running` become `working`. `completed` and `failed` map directly.
  `recovery_required` becomes `failed` with a HADES code, because the spec has no
  state for "needs an administrator".
- **tasks/cancel.** Needs a new `DaemonCommand::IngestCancel` at the Provisioning
  tier, with a handler in `hades-core::ingest_jobs` that stops the child and
  records `cancelled`. It does not exist today. It is the largest new piece of s11.
- **Ownership.** Job records gain the owning principal, and `tasks/get` and
  `tasks/cancel` check it. Without that, any token holder who learns a job id
  could cancel it.
- **Not rmcp's TaskManager.** rmcp 3.x ships an in-memory `TaskManager`. It lives
  in one process's memory, so a daemon restart forgets every task, and the HADES
  job record already does its job durably. s11 overrides `get_task` and
  `cancel_task` on the server handler instead.
- **Polling, not notifications.** `subscriptions/listen` with `notifications/tasks`
  is optional. Polling is the default and needs no long-lived stream.

## 7. Open questions for the operator

1. **What do the clients in use actually send?** This covers the Claude Code
   installs on the client machines, the Codex build behind the reading desk, and
   anything else pointed at `/mcp`. There are two parts.
   - Protocol version. The design is dual-era. If every client already speaks
     2026-07-28, s10 can be modern-only. That drops the legacy versions, the legacy
     tests and the checker's `--legacy` mode. If any client is legacy, dual-era
     stays.
   - Origin header. Does any client send `Origin` to `/mcp`? Candidates are a
     browser-hosted client, MCP Inspector, or an Electron-based Codex. With the
     empty default allowlist, such a client gets 403 after the upgrade.

   Recommendation: keep dual-era. Keep Origin enforcement on with an empty
   default, and rely on the `warn` line that names each refused Origin so the
   operator can add it. A warn-only first release would knowingly break the
   spec's MUST.
2. **Should a client disconnect cancel read-only calls?** The design detaches
   every dispatch, so nothing a client abandons is cut short. Cancelling
   Agent-tier reads on disconnect would free capacity sooner, but it would need a
   per-command list of what is safe to drop, which has to be kept current.
   Recommendation: detach everything in s10 and revisit only if the 64-dispatch
   budget is seen to fill.
3. **Tool annotations in s10, or later?** Adding `readOnlyHint`,
   `destructiveHint` and `idempotentHint` to the 25 tools is small, and clients
   use them for approval prompts. It also changes how Codex treats tool calls on
   the reading desk. Recommendation: a separate small step after s10, so a change
   in approval behavior is not mixed into the transport port.

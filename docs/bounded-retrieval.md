# Bounded retrieval

`db.query` ranks stored vectors through the collection's vector index where one
is ready, and by an exact scan of every stored vector otherwise (s32). The index
only picks candidates. On both paths HADES scores the rows itself with one
streaming top-K heap, which retains keys/scores for at most the requested K and
hydrates only those results. Equal scores use stable chunk/parent-key ordering.
Every response names the path that ran in `ranking` (`index` or `exact`), and why
in `ranking_reason`. The two engines are measured in
[the benchmark](archive/benchmarks/retrieval.md).

## Which path a search takes

The first row that applies decides:

| What the search finds | Path | `ranking_reason` |
|---|---|---|
| The database has a stored embedding profile (a managed database) | scan | `managed_database` |
| The request has a `filter`. Only the matching vectors are read and counted | scan | `filter` |
| The request says `ranking: "exact"` (`hades db query --exact`) | scan | `requested` |
| No vector index on the field `embedding` | scan | `no_index` |
| A vector index on that field that HADES did not name, or whose metric is not cosine, whose dimension is not the query's, or whose listing has no list count. One such index is enough, also beside a good one | scan | `index_mismatch` |
| The server lists a vector index on that field in a state other than `ready`, or refuses the index query with error 1555 (not trained) | scan | `index_not_ready` |
| The index list cannot be read, or the server answers the index query with any other error | scan | `index_failed` |
| The index returns fewer rows than the limit, or than the rows it was trained on when that is less | scan | `index_short` |
| None of the above | index | `index_ready` |

A managed database refuses a `filter`, so that row is about unmanaged ones. There the
index list is read on every search that did not ask for
`exact` and has no filter. A managed database is searched without a look at it. An index of another kind
on the collection, such as an `inverted` one, does not matter. The figure vectors have their own collection and their own index, so a search ranks
them separately and reports `figures_ranking` and `figures_ranking_reason`.

A fallback scan starts afresh: nothing the index returned is carried over. A search
that found a vector index and did not use it is logged at `warn`, unless the request
asked for `exact`. An index list that cannot be read is logged the same way. An index
query falls back only on an error answer from the server. A lost connection, an index
query that times out, or a returned row that fails its check, fails the search (for the figures,
`figures_state` is `failed` and the passages stay). When the fallback scan itself fails,
the error text names why the index was not used, for example
`; the vector index was not used (index_mismatch)`.

**The index is approximate.** HADES asks it for `limit + 16` rows from a share of the
index's lists: `vector_index.probe_percent` of them (40 by default), or more when
a large limit on a small collection needs more lists to fill it. A true top row in
a list that was not probed is missed. `ranking: "exact"` misses none, up to the
scan's limits of 100,000 vectors and 60 seconds. No request value forces the index.

**Known gap: searches scan while a new index trains.** On ArangoDB 3.12.11 a new
vector index is in the index list from the start of its build. While an index is
rebuilt the collection therefore shows two. Searches scan with `index_not_ready` until
the new one is ready. Over 100,000 vectors they are refused for that time (for the
figure vectors, `figures_state` is `failed` and the passages are still returned).
A scan that does not end in 60 seconds fails too, so search can stop below 100,000
vectors. The size where that starts is not measured.

**Two ready indexes do not stop search.** A rebuild that ends as `pending` leaves both
indexes until the next tree ingest or `hades db create-index` drops the old one. When
the new one is ready, searches use the index again. ArangoDB picks which of the two
answers. The query probes at least as many lists as the rule gives for either one.

What builds an index, and when, is in
[the deployment notes](../deploy/systemd/README.md#vector-index).

## Resource controls

| Control | Current bound |
|---|---:|
| Query text | 64 KiB UTF-8 |
| Results requested | 1–1,000 |
| Query vector width | 1–8,192 |
| Exact scan work | 100,000 returned embedding rows |
| Index candidates | `limit + 16` rows |
| Vector/structural cursor page | 4 rows, at most 256 KiB HTTP body |
| Detail cursor page | 1 row, at most 1 MiB + 64 KiB cursor envelope |
| Single-query embedding response | 256 KiB HTTP body |
| Hydrated result data | 1 MiB total, checked again after reranking |
| Structural vector width | 2,048 |
| Server AQL memory request | 32 MiB per search cursor |
| Cursor lifetime / cleanup attempt | 60 seconds / 2 seconds |
| Process-wide admission accounting | 512 MiB, 128 MiB reserved per search |

The admission reservation currently permits four simultaneous searches across
all databases/profiles in one process. Further requests receive
`SEARCH_OVERLOADED`; callers can retry with bounded backoff. A timed-out caller
retains its cursor reservation until the independent owner finishes cleanup.
The existing service timeout envelope remains `INTERNAL` with `request timed out`.
Standalone CLI processes have separate admission accounting.

The Unix daemon and the MCP listener each have their own cap of 64 open
connections, retaining slots through response writes, so MCP peers cannot use up
the local socket. Excess connections close before request parsing;
clients must reconnect with bounded backoff. Unix writes have a 15-second deadline,
including framing and flushing. MCP TCP connections have a five-minute absolute
lifetime, including stalled reads/writes and SSE streams. Clients reconnect using
their existing session and Last-Event-ID; a socket expiry does not delete the
session. MCP additionally admits 32 sessions, 64 retained request owners, and
64 concurrent GET/resume streams per process. A request reservation survives HTTP
cancellation and remains held through explicit SDK cache cleanup and any queued
response stream. Session slots return only after the worker has exited and both
manager maps are cleaned. These operational count limits are tested at saturation
and constrain retained work; they are not process RSS guarantees.

MCP request bodies are collected through an explicit 16 MiB byte limit before
SDK parsing, including chunked bodies with no Content-Length. Body reads have a
15-second deadline and a process-wide cap of 64 simultaneous admitted requests.
Bearer authorization runs first. This explicit middleware is required because
the SDK does not use Axum's body extractors.

Messages entering MCP SDK queues are limited to 2 MiB of serialized JSON, measured
without allocating an extra serialized copy. Oversized responses become terminal
`MCP_RESPONSE_TOO_LARGE` errors with their original request IDs; oversized
non-responses terminate the transport. Handler-side allocations still need their
own limits. SDK channel/cache capacity remains 16 messages.

An isolated test verifies reconnecting an active request using Last-Event-ID.
The installed rmcp 2.2 implementation removes normal terminal-response caches
immediately; completed-response replay therefore fails, despite its exposed
completed-cache TTL setting. Do not promise late replay after completion. Cancelled
requests use a conservative 60-second retention window followed by explicit cache
removal. Normal terminal responses release their owner after cleanup acknowledgment;
any response stream still queued to HTTP retains its own reservation reference.
Clients should back off on admission errors and reinitialize after session expiry.

Wire limits apply before JSON parsing, including chunked responses. Row count is
only a work limit, not an estimate of memory use. The reservations are conservative
accounting, not an OS RSS limit: transport buffers, JSON allocation, runtime
state, unrelated commands, and database caches have separate costs.

Keep the measured handler policy at **128 MiB per search and 512 MiB total**.
Full-handler pilots with 1,000 results, 64 KiB queries, and maximum-width structural
reranking peaked at 30.8–31.7 MiB for one request and 68.4–72.1 MiB for four.
Growing the corpus from 1,024 to 4,096 vectors increased latency without increasing
retained memory. The reservation is over four times the observed single-request
process peak, retaining headroom for allocator, input, and model-width variation.
This is a conservative admission decision, not a measured worst-case guarantee.

MCP response retention is separate: 64 unread near-2 MiB responses peaked at
273–288 MiB in loopback fixtures including clients. Its count and message-size limits
must not be described as part of the 512 MiB handler pool. At the configured caps,
32 sessions can retain up to 512 common-channel messages (1 GiB of serialized
payload at 2 MiB each); active request channels and parsing have additional costs.
Maximum-size request bodies alone can occupy 1 GiB across 64 admitted readers.
Those simultaneous extremes were not measured by the response pilot. Budget
host/cgroup capacity for the full command mix and SDK queues before deployment;
never set a daemon memory ceiling to 512 MiB on the strength of search accounting.
[Reproduction and captured measurements](archive/benchmarks/retrieval.md) state their scope. The server's AQL accounting likewise does not bound
its process RSS. Keep OS-level capacity planning separate.

Known cursors are deleted on success, failure, and cancellation. If an oversized
or failed creation response prevents learning the cursor ID, server runtime/TTL
bounds remain the fallback; see [cursor ownership](database-cursors.md). Cleanup
cannot execute after process termination. Errors return no partial result list.

## Existing corpora and rollout

Search rejects a stored row with a missing/mismatched `model` or `dimension`,
malformed vector values, or a zero vector. One such row among the passage vectors
fails the whole search, on either path, with an error that says what is wrong but not
which row. Among the figure vectors it gives `figures_state` `failed`, and the
passages are still returned. What differs is which rows are looked at. The scan checks
every row on every search. The index path checks the rows the index returned
(s32), so a bad row that is never a candidate does not fail the search. A build
reads the `model` and `dimension` of every row, and builds nothing over a
collection that holds more than one pair (`mixed_rows`). It does not check the
vector values. Do not repair metadata by guessing
or relabeling a vector: rebuild the affected corpus using the intended model and
profile, then verify representative query results in an isolated database.

Do not replace the active server's binary or modify its corpus as part of audit
validation. Follow the isolated rebuild/cutover/rollback process in
[code-file identities](code-file-identities.md), retain the prior binary and
corpus, and establish a maintenance window for an eventual deployment. An older
binary may silently skip invalid vectors; restoring it does not fix corrupt data.
If response limits reject large chunks or high result counts, reduce K or review
chunking in an isolated rebuild. Limits never silently truncate text or rankings.

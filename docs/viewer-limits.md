# Viewer resource limits

`hades-viewer serve` asks the [MCP endpoint](mcp-deployment.md) and starts no other
program. These bounds hold in the viewer's process. The endpoint has its own, and the
smaller one counts.

| Boundary | Value |
|---|---|
| Requests of the page at the endpoint at one time | 4. One more gets HTTP 503 at once |
| One route | 75 seconds, then HTTP 504. One call to the endpoint has 70 seconds |
| One reply of the endpoint | 4 MiB. The endpoint's own limit is 2 MiB, which the page gets as HTTP 413 |
| One JSON answer to the page | 16 MiB, enforced while it is written |
| Accepted connections of the browser | 16. More are closed before anything is parsed |
| Lifetime of one connection | 120 seconds, stalled writes included. With the folder screen, 360 seconds for every connection |
| A list | 200 rows, with the full number beside it |
| A search | 10 hits, and a text of at most 2,048 bytes |
| The neighbors of a node | 100 connections, counted as the endpoint sends them |
| The text of a document or file | 1,000 passages |
| An original PDF | 256 MiB, and two are read at one time. Its SHA-256 must be the one of the file that Ingest read |
| Embedding vectors | never sent to the page |
| After SIGINT or SIGTERM | answers under way get 3 seconds, then the process ends with code 0. While an Ingest runs it first waits for the run to end, which it does before its next request to the endpoint |

The folder screen has its own bounds: a request body of 1 MiB, 2,000 marks in it, and
300 seconds for one route. One Ingest runs at a time.

A list or a text that is cut says so in the page. A neighborhood that reached 100
connections says that there may be more, because the endpoint does not tell whether it
stopped there. A slot is free again when its answer is there, when the route's time is
over, and when the browser goes away.

Connection admission stays with the socket through response writes. It does not end
when a handler returns. These are limits of this program and no promise about its
memory.

[The recorded pilot](archive/benchmarks/viewer-slow-readers.json) measured the viewer from
before g9 step 2, which started `hades` processes. It stays as a record. The script
that made it is gone with that viewer.

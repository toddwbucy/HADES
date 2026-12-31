# Design: search through a vector index, with the scan as the fallback (g14, s32)

Once a collection holds enough vectors, HADES builds an ArangoDB vector index on it and search goes through that index. The index picks the candidates. HADES then scores those candidates itself, with the same code the scan uses. The scan stays for small databases, for a caller that asks for it, and for any time the index cannot answer. Every response says which one answered.

## 1. What this is for, and why now

Today every search reads every stored vector out of ArangoDB and scores it in HADES (`crates/hades-core/src/dispatch.rs:6129-6165`). The cost grows with the database. The benchmark pilot measured 1,160 ms for 1,024 vectors of 2,048 dimensions on one CPU (`docs/benchmarks/retrieval.md:37-38`). Above 100,000 vectors the search is refused (`dispatch.rs:77`).

g7 gives every install its own database, and g13 maps the home folder into it. Those databases will pass 100,000 vectors. Long before that, one search will use most of the 60 second request limit. The same pilot answered through an index in 2.9 ms.

## 2. Goals, non-goals, anti-goals

**Goals**

- A collection over the bar gets an index without anyone asking. (depends on g14-index-build-trigger)
- Search uses a ready index and falls back to the scan when the index cannot answer.
- A database with more than 100,000 vectors can be searched.
- For the rows returned, scores, tie order and stored-row checks are the same on both paths.
- Every response names the path that answered, and why.
- One command compares the two paths on a real database.

**Non-goals**

- Managed databases, the ones with a stored embedding profile. Their search refuses the whole result when any row fails its check (`crates/hades-core/src/pipeline/profiled_documents/storage.rs:219-270`). Only a full scan can keep that promise, so they keep the scan.
- `graph_embed.neighbors`. It ranks a different vector, `structural_embedding` (`dispatch.rs:3050-3160`).
- Filtered vector search. No search filters the vector scan today.
- Tuning for databases far above 100,000 vectors. Nothing here was measured there.
- Backups. That is s33.

**Anti-goals**

- A search that returns weaker results and does not say so.
- An index build that fails an ingest, or that stops an empty database from taking its first ingest.
- A vector dimension, a model name or a collection name written into Rust.
- A second scoring path whose scores differ from the scan's.
- A build that needs the shared `hades` account to reach a user's database. g7 takes that reach away.

## 3. What exists today

- **The scan.** `handlers::db_query` embeds the query, then streams every row of the profile's vector collection through `retrieval::TopK` (`dispatch.rs:6129-6165`). `TopK` checks each row's keys, model, dimension and vector. One bad row fails the search by name (`crates/hades-core/src/retrieval.rs:67`). Figures are ranked the same way over `figure_embeddings` (`dispatch.rs:6460-6500`).
- **The cap.** `MAX_SCANNED_EMBEDDINGS` is 100,000 (`dispatch.rs:77`). Over it the fold errors and the search returns `QUERY_FAILED` with no partial result (`crates/hades-core/src/db/query.rs:248-250`, `crates/hades-core/src/service.rs:519-545`).
- **Filters.** The scan has no `FILTER`. The profile picks which collection is scanned. The figure join drops a vector whose figure row is gone, after ranking (`dispatch.rs:6505-6510`).
- **Index code.** `crates/hades-core/src/db/index.rs:101-152` creates a vector index. It takes the dimension from the caller and sets the list count to the row count divided by 15. The operator command `hades db create-index --dimension D` reaches it (`crates/hades-cli/src/commands/db_write.rs:286-312`, `dispatch.rs:2932-2975`). `hades db index-status` lists it (`crates/hades-cli/src/commands/db_read.rs:355-399`). Nothing builds an index by itself. One smoke script calls the command (`scripts/bident_burn_smoke.sh:222`).
- **Search never uses an index.** `docs/bounded-retrieval.md:5-7` states that as a rule. `crates/hades-core/src/db/vector.rs` holds an index query that nothing calls.
- **Config.** `vector_index` has three keys (`crates/hades-core/src/config/types.rs:454-472`). Only a config test reads them.
- **The proxies.** Creating and dropping an index already passes the read-write proxy, and listing indexes passes both (`docs/specs/proxy-only-arango.md:62`). A search through an index is an ordinary cursor. `/_api/explain` is refused on both proxies (same file, gap 7). No proxy change is needed.
- **Accounts.** ArangoDB wants Administrate on the database to create an index (its page "User account and access level management"). In g7 a user's account has `rw` on its own database, and the shared `hades` account has `none` there (g7 design, section 4).
- **The ingest child.** An ingest started over MCP runs `hades ingest` as a child with the caller's config (`crates/hades-cli/src/main.rs:412-424`, `:507`). The tree ingest builds its envelope at `crates/hades-cli/src/commands/ingest.rs:325-345`.
- **Tests.** CI starts ArangoDB with the vector index switched on (`scripts/test_isolated_database.py:247`). `crates/hades-core/tests/arango_index.rs:38-113` builds and drops one. `crates/hades-core/tests/retrieval_benchmark.rs:58-61` queries one with 4 and with 16 probes of 16 lists. Both settings matched the exact top 10 on its fixture (`docs/benchmarks/retrieval.md:38-39`).
- **The benchmark's own warning.** It says more sizes and a real query evaluation are needed before an index path is recommended (`docs/benchmarks/retrieval.md:33-35`). The backend check in section 8 is that evaluation.

What the ArangoDB 3.12 documentation says:

| Fact | Page |
|---|---|
| An index is trained on the rows present at the build. Rows added later join the existing lists, and quality drifts as the data changes. | Vector indexes |
| The list count cannot be larger than the row count. | Vector indexes |
| The query is a vector function in `SORT`, then `LIMIT`. It can return fewer rows than `LIMIT`. | Vector search functions in AQL |
| With two vector indexes on one field, which one answers is undefined. | Vector search functions in AQL |
| A vector function with no usable index fails with error 1554. An untrained index fails with 1555. | Error codes |
| A request the client gave up on keeps running on the server. | HTTP request handling |

## 4. Approaches

- **A. The index picks candidates, HADES scores them.** Search asks the index for a few more rows than the caller wants. Those rows go through the same `TopK` the scan uses. Scores, tie order and row checks stay as they are. It costs one read of the index list per search, and it can miss a true top row that sits in a list the index did not probe. **Recommended**, because it is the only one that is fast and keeps one scoring path.
- **B. Exact scoring inside ArangoDB.** Replace the stream with `COSINE_SIMILARITY` in AQL and no index. It stays exact and stops moving vectors over the wire. It still reads every vector, so it still grows with the database, and the row checks move into AQL or are lost. It is not what the step asks for.
- **C. Return the index's own answer.** The smallest change. Scores become the index's own, tie order differs from the scan, and no stored row is checked. A caller could not compare an index answer with a scan answer.

## 5. The design

### 5.1 Who builds the index, and when (depends on g14-index-build-trigger)

The tree ingest builds it as its last step. `hades ingest <folder>` is that ingest, and it is also what MCP `ingest_start` runs. It already connects as the account that owns the database, so no other account needs to reach in.

After its two phases, the ingest looks at each vector collection the profiles name. It reads the row count and the index list. It then builds, rebuilds, drops or leaves the index by the rule in 5.3. The result goes into the ingest envelope as `vector_index`. A build that fails never fails the ingest. The envelope says what happened.

An empty database has no rows, so nothing is built and its first ingest is not held up.

The command `hades db create-index` runs the same rule by hand.

### 5.2 What "enough" is

The bar is 2,000 vectors in one collection. It is the config key `vector_index.min_vectors`.

The number comes from two facts. FAISS, which the ArangoDB index is built on, wants at least 39 training rows per list (its wiki FAQ on the clustering warning). With the list count in 5.3, that needs 1,521 rows. And below 2,000 rows the scan costs about 2 seconds at the pilot's rate. So under the bar an index would be poorly trained, and the scan is still cheap.

Below the bar there is no index. Search scans, and says `ranking: "exact"` with the reason `no_index`.

### 5.3 The shape of the index

One index per vector collection, on the field `embedding`.

| Setting | Value | Where it comes from |
|---|---|---|
| Metric | cosine | The exact scoring is cosine. |
| Dimension | read from the stored rows | Every row carries `model` and `dimension` (`crates/hades-core/src/pipeline/orchestrator.rs:1146-1167`). |
| List count | square root of the row count | 5.2. |
| Name | `hades_vec_<row count at the build>` | It is the only state. This was built differently: see 11.3. |
| Built in the background | yes | The collection stays writable. |

The name tells HADES two things from the index list alone: the index is its own, and how many rows it was trained on. No state document is needed.

The build first reads which models and dimensions the collection holds. If there is more than one pair, it builds nothing and reports `mixed_rows`. The scan refuses every search on such a collection today, and an index must not hide that.

The rule, given the row count now and the count at the last build:

| State | What happens |
|---|---|
| No index, rows under the bar | Nothing. |
| No index, rows at or over the bar | Build. |
| Rows have doubled since the build | Rebuild. |
| Rows have halved and are still over the bar | Rebuild. |
| Rows have halved and are under the bar | Drop. |
| Anything else | Keep. |

A rebuild makes the new index first and drops the old one after. Between those two calls a collection has two indexes, and search scans (5.4). Above 100,000 vectors a search in that moment is refused, as every search there is today. This was built differently: see 11.1.

The build call waits 110 seconds. The proxy cuts a request at 120. If the call times out, ArangoDB keeps building, and the result is reported as `pending`. The next ingest or the next run of the command finds the finished index.

After the create call answers, HADES reads the index list until the new index reports ready, inside the same 110 seconds. An index that reports unusable is dropped, and the build is reported as `failed` with the server's reason.

### 5.4 How a search picks its path

Each search reads the collection's index list once. It is one small GET.

| What the search finds | Path | `ranking_reason` |
|---|---|---|
| The caller sent `ranking: "exact"` | scan | `requested` |
| The database is managed | scan | `managed_database` |
| No vector index on `embedding` | scan | `no_index` |
| More than one, or one HADES did not name, or not cosine, or not the query's dimension | scan | `index_mismatch` |
| The index reports a training state other than ready, or the server answers 1555 | scan | `index_not_ready` |
| The server refuses or fails the index query | scan | `index_failed` |
| The index returns fewer rows than asked | scan | `index_short` |
| Otherwise | index | `index_ready` |

The first case of the fourth row, "more than one", was built differently: see 11.1.

The index query asks for `limit + 16` rows. It probes 25 percent of the lists (`vector_index.probe_percent`). A large `limit` on a small collection raises that share, up to every list, so the probed lists can hold what was asked for. The share was changed after the build: see 11.4.

The rows come back with their vectors and go through `TopK`. A stored row from another model, or with a broken vector, fails the search by name, on either path.

When the scan is the fallback above 100,000 vectors, the search fails as it does today.

### 5.5 What a caller sees

| Field | Values |
|---|---|
| `ranking` (response) | `index` or `exact` |
| `ranking_reason` (response) | the last column of the table in 5.4 |
| `figures_ranking` (response) | `index` or `exact`, when figures were ranked |
| `ranking` (request) | `auto` (the default) or `exact` |

The CLI flag is `hades db query --exact`. The MCP tool `db_query` gains the `ranking` argument. Its text states what each value does and what `exact` costs. The plan carries the exact words.

### 5.6 After the build

ArangoDB puts each new row into the existing lists. The index keeps answering and finds those rows. Its lists fit the data less well as the collection grows, so HADES rebuilds at double the size (5.3). The check command in 5.8 can be run at any time to see how the index is doing.

### 5.7 The commands

| Command | What it does |
|---|---|
| `hades db create-index [-c C] [--force]` | Runs the rule in 5.3 on one vector collection, or on all of them. `--force` builds now, also below the bar. `--dimension` and `--metric` go away. |
| `hades db index-status [-c C]` | Shows rows, the index name, the rows it was trained on, its lists, its state, and what the rule would do next. |
| `hades db index-verify [-c C]` | New. See 5.8. |
| `hades db query --exact` | Ranks by the scan. |

The daemon command `db.create_index` (Admin) changes the same way as the CLI command.

### 5.8 Checking the index against the scan (depends on g14-index-below-bar)

`hades db index-verify` takes stored vectors, spread through the collection, as queries. It needs no embedder. It runs each one down both paths and compares the top rows. It reports the mean overlap, how many lists were identical, and the median time of each path. Under 0.95 mean overlap it prints the gap and exits 1. The index stays in place.

Above 100,000 vectors it is refused by name, because there is no scan to compare with.

For real query texts, `hades db query` is run twice, once with `--exact`. That is the step's own check on the backend host.

### 5.9 What changes in the stated guarantees

- `docs/bounded-retrieval.md:5-7` says the handler never switches to an index by itself. That rule is reversed, and the document is rewritten to say so.
- **Row checks.** With the scan, every row is checked on every search. With the index, the rows the index returns are checked on every search, and the whole collection is checked once at each build. A bad row that is never a candidate no longer fails every search. What a build checks is narrower than this reads: see 11.2.
- **Completeness.** The index path can miss a true top row. `ranking` tells the caller which path ran, and `ranking: "exact"` gets the old promise back under the cap.

## 6. Decisions for Todd

**Who builds the index.** The index has to be built by an account with `rw` on the database. After g7 that is the user's own account, and the shared `hades` account has no reach. The answer decides whether a database gets fast search by itself or waits for a person.

```decision g14-index-build-trigger
question: Who builds and rebuilds the vector index once a collection holds enough vectors?
options:
- ingest-end: The tree ingest does it as its last step, as the account that ingested, and the command stays for hand use. An ingest that crosses the bar runs longer by the build time.
- operator-only: Only `hades db create-index` does it. A database stays on the scan until someone runs it, search is refused above 100,000 vectors until then, and after g7 that someone needs each user's own account.
- daemon-timer: The daemon checks every database it serves on a timer. It needs a new background task that walks every user's account, and builds start at times nobody chose.
recommend: ingest-end
about: s32
```

With `operator-only`, section 5.1 shrinks to the command, plan Task 4 is dropped and the runbook gains a step. With `daemon-timer`, 5.1 becomes a new background task that depends on the s34 account lookup, and s32 grows by a build step.

**What happens when the index is found weak.** The index is approximate. The check command can show that it misses rows the scan finds. The answer decides whether HADES then prefers fast and weaker, or slow and complete.

```decision g14-index-below-bar
question: When the check finds that the index misses top results the scan finds, does search keep using that index?
options:
- keep-and-report: Search keeps using it, and the check prints the gap and exits 1. A person raises `probe_percent` or rebuilds. Results stay weaker until someone acts.
- drop-the-index: The check drops the index, so search goes back to the scan. Searches are slow again, and there is no search at all above 100,000 vectors.
recommend: keep-and-report
about: s32
```

With `drop-the-index`, section 5.8 and plan Task 5 change: the check drops the index, and HADES must store a mark so the next ingest does not build it again.

## 7. Calls of mine

- The bar is 2,000 vectors per collection, and it is a config key. Reason: 5.2, and the scan's speed on the backend host is not measured.
- The list count is the square root of the row count. Reason: it keeps 39 or more training rows per list from the bar up, and it is a plain number that every 3.12 release with vector indexes accepts. The old rule, rows divided by 15, leaves 15 rows per list.
- Search probes 25 percent of the lists, and it is a config key. Reason: it is the pilot setting that matched the exact top 10, 4 lists of 16. The share was changed after the build: see 11.4.
- Search asks the index for `limit + 16` rows. Reason: room for ties and rounding at the cut.
- HADES scores the candidates again with `TopK`. Reason: one scoring path.
- Rebuild at double or at half. Reason: the total rebuild work stays under twice the last build.
- The index name carries the trained row count. Reason: no state document to keep in step.
- With more than one vector index on the field, search scans. Reason: ArangoDB says the choice between two is undefined. This was built differently: see 11.1.
- An agent may send `ranking: "exact"`. Reason: it is today's behaviour, with today's cap.
- The index list is read on every search and not cached. Reason: a cache would have to hear about every rebuild.
- The build call waits 110 seconds and then reports `pending`. Reason: the proxy's limit is 120 seconds and the server keeps building.
- A vector index that HADES did not name is replaced at the next build. Reason: the old command made those with the old list rule.
- Only the tree ingest builds. The single-file and code-only ingests leave it to the next tree ingest or the command. Reason: one place, and it is the one MCP uses.
- Cosine only. `--metric` and `--dimension` leave the command. Reason: the exact scoring is cosine, and the dimension is read from the rows.
- The three old `vector_index` config keys go. Reason: nothing read them, and a key that looks live and is not is a trap. A file that still has them loads.
- `db/vector.rs` is deleted. Reason: nothing calls it.
- The check uses stored vectors as queries, and its bar is 0.95 mean overlap of the top 10, set by a flag. Reason: it needs no embedder, and one miss in twenty still reads as the same list.
- The check is not run after every build. Reason: each probe costs a full scan.
- There is no request value that forces the index. Reason: an index with no fallback has no use yet.

## 8. Checks

- `cargo test --workspace --lib --bins` passes with the new unit tests for the rules.
- The CI job "Isolated database contracts" passes with the new test file in its list. In it: both paths return the same top rows, a row added after the build is found, a row from another model among the candidates fails the search, and a rebuild leaves one index.
- On the backend host, in a check database made for the purpose: a tree ingest ends with `vector_index` showing `built`. `hades db index-status` shows the index. A fixed list of query texts returns the same top 5 with and without `--exact`, and the two responses say `index` and `exact`. `hades db index-verify` passes. The check database is dropped after.
- The check never names `Conveyance_KG`.

## 9. Proposed build steps

s32 can stay one step with one plan. If it is split on the hub, these are the cuts.

1. **Build the index by rule.** Touches `crates/hades-core/src/db/` (new `vector_index.rs`, `index.rs`, `transport.rs`), `crates/hades-core/src/config/types.rs`, `crates/hades-cli/src/commands/` (`db.rs`, `db_write.rs`, `db_read.rs`, `ingest.rs`), `scripts/test_isolated_database.py`. Check: in CI, a collection that crosses the bar gets one index named for its row count, and doubling it leaves one index.
2. **Search through it.** Touches `crates/hades-core/src/db/` (new `vector_rank.rs`, `vector.rs` removed), `crates/hades-core/src/dispatch.rs`, `crates/hades-cli/src/commands/` (`db.rs`, `db_search.rs`, `mcp_server.rs`). Check: in CI, a search answers `ranking: "index"` with the same top rows as `ranking: "exact"`.
3. **Check command, documents and the backend check.** Touches `crates/hades-cli/src/commands/db_read.rs`, `docs/`, `deploy/systemd/README.md`, `CHANGELOG.md`. Check: on the backend host a search uses the index and returns the same top results as the scan.

## 10. Not verified

- The exact 3.12 release of the CI image, and whether it reports a training state on an index.
- What ArangoDB does when a row with the wrong dimension, or with no vector, is written to a collection that has an index.
- Whether a second vector index can be made on a field that has one, or whether the server hands back the first. The build handles both.
- Whether rows added after a build are found. The documentation implies it. A CI test pins it.
- Whether a background build answers before training ends, and what an unusable index looks like. The build waits for a ready state either way.
- Whether a bound `LIMIT` keeps the index in use. The benchmark used a plain number.
- Build time, build memory and query time at 100,000 vectors of 2,048 dimensions. No number here was measured on the backend host.
- Server memory for an index query that returns 1,016 rows with their vectors. A CI test covers it at 1,100 rows.
- Whether the vector index is switched on in the backend host's ArangoDB. The deploy notes say it must be (`deploy/systemd/README.md:223`). The plan's check looks first.
- How ArangoDB resolves a g7 user account's grants for index creation with logins on. The CI server runs with logins off.
- That the tree used for the backend check yields 2,000 code vectors. The count is my estimate from the repository's size.
- That the MCP endpoint on the backend host serves a database named with the `mcp_` prefix. The name follows the s28 plan.
- The FAISS figure of 39 rows per list is from its wiki FAQ. I did not read the FAISS source.

## 11. Changed in the build

Added on 2026-12-24, after the final review of the build (pull request 296). The text above is as the owner approved it. Three things were built differently, and a default was changed after the check on the backend host (11.4). Each place above points here.

### 11.1 Two indexes on one field

Sections 5.3 and 5.4 and one call in section 7 say that a search scans while a collection has more than one vector index.

What is built: a search uses the index when every vector index on the field was named by HADES, is cosine, has the query's dimension and reports ready. While one of them is still training, the search scans with `index_not_ready`. One that fails the other checks gives `index_mismatch`, as before.

Why: the final review found that a rebuild on a large collection switched search off. Above 100,000 vectors a scan is refused. So every search was refused from the start of a rebuild until the old index was dropped, and a build that stopped in between left it so until someone ran a command.

What it costs: ArangoDB does not say which of two indexes answers. The search sends a probe count that is enough for either one. It is worked out from the larger list count and the smaller trained row count. What the server does when that count is larger than the list count of the index it picks is not proven. If the server refuses, the search scans with `index_failed`. HADES scores every candidate itself, so either index gives a correct order of the rows it returns.

This is a ruling of the build's controller, not of the owner. It is listed for the owner in pull request 296.

### 11.2 What a build checks

Section 5.9 says that the whole collection is checked once at each build. A build reads the model and the dimension of every row, and goes on only when all rows name one model and one usable dimension. It does not read a row's keys or its vector. So on the index path a row with a bad key or a bad vector is found only when the index returns it as a candidate.

### 11.3 The name of an index, and which one stays

Section 5.3 gives the name as `hades_vec_<row count at the build>`.

What is built: the name is `hades_vec_<rows>_<8 hex>`. The hex digits are drawn once for each build. A name without them still counts as HADES's own.

Why: two builds over the same rows wanted one name. When one of them failed, its cleanup dropped the index the other had just made. With a name of its own, a failed build drops only what its own request left behind, and not even that when the index is ready.

Which one stays: of the ready indexes that HADES named, every call keeps the one with the greatest number in its id. The name decides when the numbers do not. Nothing that changes between two calls is part of this choice, so no two calls keep different ones of the same list. A call that tidies drops a ready index of HADES only when the same fresh list shows a ready one that ranks higher. Two other drops do not wait for that. When the collection is empty, or its rows have halved since the build and are below the bar of 5.3, every index of HADES goes. And when the server answers a forced rebuild with the old index, the old one goes first, so the field has no index until the new one is ready. That can happen when the list count, the default probe count, the metric and the dimension are the same as before, so also after a small change of the row count. The rule of 5.3 is applied to the index that stays. When it no longer fits the rows, a new one is built and takes its place.

What it rests on: a forced rebuild wins over the index it replaces only when ArangoDB gives a later index a greater id. A database test checks that.

This is a ruling of the build's controller, not of the owner. It is listed for the owner in pull request 296.

### 11.4 The share of the index a search reads

Sections 5.4 and 7 give 25 percent of the lists.

What is built: `vector_index.probe_percent` is 40 by default.

Why: the check on the backend host asked five questions through the index and by the scan, over 5,752 code vectors. From 10 to 30 percent, two of the five missed one row in the top five, at place 4 or 5. At 40 and 50 percent all five matched. Over ten stored vectors the median search took 13 ms at 25 percent and 15 ms at 40, and the scan took about 2,300 ms. The record is `docs/evidence/vector-index-s32-2026-12.json`. More vectors and more questions were not measured.

This is the owner's pick on 2026-12-24.

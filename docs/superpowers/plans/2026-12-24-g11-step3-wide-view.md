# g11 step 3: the wide view and the dive in the viewer. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The graph page opens on the whole home folder as one picture. The person dives one group at a time and comes back up the same way, with a breadcrumb above and the sibling groups on the rim. This is hub step s57.

**Architecture:** The viewer process gains two fixed routes, one for `graph_overview` and one for `graph_around`. In the page, one pure script holds the levels and the limit of 600 nodes, and one gives each node its position from its id. A third draws, and a fourth ties them to the mouse, the keyboard and the browser's history. The tests of the page run in a real Chrome with no server and no package: a small driver answers every request from fixtures.

**Tech Stack:** Rust 1.98.1, axum 0.8. Plain JavaScript with the vendored graphology 0.26.0, sigma 3.0.3 and ForceAtlas2 0.10.1. `node:test`, and Chrome over its debugging pipe. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-24-g11-graph-navigation-design.md` on branch `docs/g11-graph-navigation-design` at `ca721df`. Section 5.5, item 3 of section 9, the viewer check of section 8, and calls 9, 10, 12, 13, 17 and 18. The owner's pick `one-level` holds. "Design" below is that file.

**Not in this plan:**

- Collecting, box selection, marks for a workspace's items and pins, "Show on the map" in the panel, choosing for reading, and the graph lines of the hook packet. All are s58.
- Any deploy. That is s58 too.
- A change to either MCP tool.
- Passages and figures as nodes. A document is a leaf (design call 10).

## Global Constraints

- Work in the worktree `g11-step3` on branch `feat/g11-step3-wide-view`, cut from `feat/g11-step2-links` at `743ffb9`. Viewer line numbers are from `feat/g9-step2` at `9a0e22a`.
- In every path of this plan, `src/`, `web/` and `tests/` are under `crates/hades-frontend/`, and `testdata/` and `viewer_replies.rs` are under `crates/hades-core/` (`testdata/`, `tests/viewer_replies.rs`).
- Commit after each task. Do not push. Do not edit `CLAUDE.md`, `AGENTS.md` or an approved design or plan. No broken commit is made to see a test fail.
- The gates are `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace --lib --bins`. Each `cargo` line stands for one with `OPENSSL_LIB_DIR=/usr/lib/openssl-3 OPENSSL_INCLUDE_DIR=/usr/include/openssl-3` in front. A task that touches `web/` also runs every Node test named in `.github/workflows/ci.yml`.
- A test that needs ArangoDB runs only in CI, through `with_temp_db`. No test starts the viewer, the daemon or a database, and none contacts a host. No test touches the database `Conveyance_KG`.
- `hades-frontend` depends on no other HADES crate, in tests too. The JSON files in `crates/hades-core/testdata/viewer/` are the contract.
- **The page never holds more than 600 nodes.** `Held` in `map-model.js` is the only place that adds a node. No other script adds one to the graph.
- **Every request to `/api/` goes through `api()` of `viewer.js`,** which sends the page key and the database's name. This step adds no EventSource, no image address and no worker, so no request goes around it.
- **No route passes a tool call through.** Each names its tool and checks every argument before the call.
- The content policy (`access.rs`, `POLICY`) does not change. No inline script, no new origin, no file from a network.
- Text from the database reaches the page only through `textContent` or the canvas.
- Nothing rests on the page's address or on browser storage that outlives a start of the viewer. This step writes nothing to `localStorage`.
- Nothing moves on the picture unless the person moves it.
- Each task adds its line to `CHANGELOG.md` under `[Unreleased]`.

## Before the first task

1. `git fetch origin`. Merge the finished s44 and the finished s56, or `origin/main` when they have landed there. Tasks 1 to 3 need neither.
2. Check each row of the next section against the merged tree.
3. An implementer gets the task with "Global Constraints", "The bounds", "The words" and "Calls of mine". Tasks 5 to 8 also get "What a level is" and "The address and the history".

| Task | Waits on |
| --- | --- |
| 1, 2, 3 | nothing |
| 4 | s44 Tasks 5 to 8, s55 and s56 finished |
| 5 | s44 Task 9, and Tasks 1 to 4 |
| 6, 7, 8 | the task before it |
| 9 | Task 8, and s44 Task 10 |

**Three other steps touch this page and may land first or later.** This plan needs none of them.

| Step | If it is on the branch | If it is not |
| --- | --- | --- |
| s51, the document page | A document's inspector has the link `Open the document`, to `/doc?db=NAME&doc=KEY` | The control is s44's "Read the text" |
| s52, the workspace panel | `#panel` and its script stay as they are. Every address this step writes keeps `ws=` | The reference tray stays as it is, and its scope sends `graph: null` |
| s45, the pairing | Task 8 joins the refresh to `hadesPairing.onRefresh` and changes one part of `pairing.js` | That part of Task 8 is left out, and the pull request says so |

The page is not whole between Task 5 and Task 8. All land in one pull request.

## Assumes from the step before

None of the s55 or s56 code exists yet. Those rows are read from their plans.

| What | Made by | Used in |
| --- | --- | --- |
| The reply of `graph_overview`: `database`, `grouping`, `summary {revision, computed_at, stale}` or `{missing: true}`, `reason`, `group {id, kind, name, place, counts, closed}`, `groups`, `children`, `children_total`, `order`, `more` | s55 Tasks 4 and 5 | 1, 4 to 8 |
| Its child kinds: `folder`, `file`, `collection`, `symbol`, `passage`, `figure`, `row`, with the fields of the reply tables there | s55 Tasks 4 and 5 | 1, 4 to 8 |
| `links`, `links_total`, `beside`, `beside_total`, `links_out`, `counts.links`, `links_partial`, `summary.links_reason` | s56 Task 9 | 1, 5 to 8 |
| With no map, an entry of `links` has `from_groups` and `to_groups`, not `from` and `to`. Elsewhere a folder can stand as its own `from` or `to` | s55 Task 5, s56 "For s57" | 1, 5 |
| The reply of `graph_around`: `node {id, label, fields, place}`, `relations`, `nodes`, `edges`, `groups`, `more`, `unexpanded`, a node with `missing: true`, a `place` of null, a relation with `unindexed: true` | s56 Task 4 | 1, 4, 7 |
| `unexpanded` is empty at depth 0 and 1. This step asks for no other depth | s56 Task 4 | 7 |
| The tools `graph_overview` and `graph_around` with their arguments | s55 Task 8, s56 Task 7 | 4 |
| `nav::remake` for a test database, and `home::apply` | s55 Task 3, s47 | 4 |
| `testdata/viewer/calls.json`, `replies/`, `tests/viewer_replies.rs`, and the tests `every_viewer_call_reaches_dispatch_as_written`, `the_calls_are_the_fixture`, `every_reply_file_is_read` | s44 Task 5 (built), Task 7 | 4 |
| `Endpoint`, `Calls<E>` with 4 slots, `CallError {status, code, message}`, the id check | s44 Task 7 | 4 |
| `router(calls, access)`, `/api/start`, `/api/node`, `/api/neighbors`, `/api/text`, `/api/search`, `/api/list`, the tests `the_api_routes_are_exactly_these` and `no_route_runs_without_the_cookie`, 75 s for one route | s44 Task 8 | 4, 5 |
| `guard`: the cookie on every path, `x-hades-page-key` on every path under `/api/`, `x-hades-database` on all of them but `/api/start` | s44 Task 6 (built, `access.rs`) | 3, 4 |
| `open.js` keeps the page key in `localStorage` as `hades.viewer.pageKey` | s44 Task 6 (built) | 3 |
| `api(path, params)` in `viewer.js`. It sends both headers and throws an `Error` with `code` and `status`. s44's plan names only `code` | s44 Task 9 | 5 to 8 |
| The page's refusal texts by status, and the fact that a link for another database is not followed | s44 Task 9 | 5, 6 |
| `tests/viewer_without_hades.rs` and its fake endpoint | s44 Task 10 | 9 |

## The bounds

| What | Bound | Where it is enforced |
| --- | --- | --- |
| Nodes the page holds, all levels, rims and neighbors together | 600 | `Held` (Task 1) |
| Children in one reply | 100, asked for by the route and checked in the reply | `Calls::overview` (Task 4) |
| Link counts in one reply | 200, the same way | `Calls::overview` |
| Edges, and nodes, in one reply about a node | 50, the same way | `Calls::around` |
| Entries on the rim | 24 | `Held` |
| `group` from the page | 511 bytes, one of four forms | `Calls::overview` |
| `node` from the page | the id check of s44 | `Calls::around` |
| `after` for a group | 4,096 bytes of `[A-Za-z0-9_-]` | `Calls::overview` |
| `after` for a node | 32,768 bytes of the same letters | `Calls::around` |
| One reply of the endpoint, one response to the page | s44's 4 MiB and 16 MiB | s44 |
| Layout | 200 passes over at most 600 nodes, on the page's own thread | `map-layout.js` (Task 2) |
| Reads for one refresh, or to read a forgotten level again | 6, since 6 pages fill the page | `map.js` (Task 8) |

**What counts as a node:** each member of a level, each neighbor from elsewhere, the "more" node, and each entry of the rim, in the open level and in every level kept above it.

**How the bound works.** A dive adds at most 125: 100 children, one "more" node and 24 on the rim. When the page has no room, `Held` first forgets kept levels, starting with the one farthest above. A forgotten level keeps only its id, its name, its first cursor and its number of pages. Coming up to it reads it again. Its places come out the same, but a dragged node is back where it was and the zoom is the start view. Only the open level can fill the page by itself. Then nothing is added and the page says so.

## What a level is

One open group with what is on screen in it. Tasks 1 and 5 to 8 share these rules.

| Thing | On the page |
| --- | --- |
| A folder | A disc. Its radius follows the files below it. Its ring shows the shares of read, drifted and mapped files. It opens |
| A closed folder | A hollow disc. It does not open |
| A collection outside the map | A square. It opens |
| A file read as code | A filled small disc. It opens into its symbols |
| A file read as a document | A filled small disc. It does not open |
| A file that is only mapped | A dot |
| A folder or file that is gone | The same shape, gray, with `gone` in the list |
| A symbol, an authored node, any other row | A small disc |
| Rows past the page | One dashed ring, the "more" node |
| A neighbor from elsewhere | A small disc outside the group, with its place in its label |

- **A file and its reading are one node** (design call 9). Its id on the page is the file's id, `home_files/KEY`. `row` is the reading's id when there is one. Every request about the node sends `row`.
- **A line** joins two nodes, whatever the number of relations and directions between them. Its width follows the sum of the counts. A click on it lists the relations.
- **Where a node belongs.** `target()` gives the group to open and the node to select:

| The row | Group | Node |
| --- | --- | --- |
| `home_folders/root` | `top` | none |
| Any other row of `home_folders` or `home_files` | the last of its `place` | itself |
| A symbol whose last place is a file | that file | itself |
| Any other row whose last place is a file: a document, a code file, a passage, a figure | the group before that file | that file |
| A row whose last place is its own collection | that collection | itself |
| A row whose last place is another collection | that collection | the row there named by its field `parent_key` or `file_key`, else none |
| `place` is null | none | none |

## The address and the history

| Part | Meaning |
| --- | --- |
| `db=` | The database, as s44 has it |
| `at=` | The open group's id. Left out at the top |
| `node=` | The selected node's `row` |
| `ws=` | s52's. Carried along, never read here |

- `graph=`, `edge=`, `expand=` and `limit=` of an old link are ignored and do not come back.
- **Each dive, jump and sideways move adds one entry** to the browser's history, after its reply is in. A selection replaces the entry's address.
- The entry's state is `{at, trail}`. `trail` lists the groups that were open in the entries before it, oldest first, at most the last 50.
- **Coming up** by the breadcrumb, the Up button or Escape: when `trail` holds the wanted group, the page calls `history.go` back to its last place there. Else it adds an entry. So Back never leads down again.
- **After a reload** the page comes back to the same group and the same selected node, from the address, and to the entry's `trail`, from the browser's history. Expansions and dragged positions are gone.
- **After a new start of the viewer** the old tab has no valid page key and shows s44's 401 text. The new link opens the top. Nothing is remembered from the start before. A copied link works only while the same start runs.

| The link | What opens |
| --- | --- |
| Neither `at=` nor `node=` | The top |
| `at=` alone | That group |
| `node=` alone (g10's "Open in the graph") | The node's place, with the node selected |
| Both | The group. The node is selected when its place is that group |
| A group or node that is refused | The top, and the text for it |

## The words

Every text of this step. Numbers have a comma at each thousand. `{time}` is local, as `2026-12-24 18:03`.

| Where | Text |
| --- | --- |
| First crumb, in a database with a map | `Home` |
| First crumb, without a map | the database's name |
| Up button | `Up` |
| Header, a folder or the top of a map | `{files} files`, `{read} read`, `{drifted} drifted` |
| Header, any other group | `{n} symbols`, `{n} rows`, and `{n} collections` at the top without a map |
| Header, the summary | `Counted {time}` |
| Header, `stale` | `Counted {time}. Changes since then are not in the counts yet.` |
| Header, `missing` | `The counts are not made yet.` |
| Header, `reason` or `links_reason` | that text of the endpoint |
| Button beside the last four | `Read again` |
| Rim, its name | `Beside this group` |
| Rim, at its end | `Links to elsewhere: {n}` |
| List, its name | `In this group` |
| List row, folder | `{files} files, {read} read` |
| List row, folder without counts | `folder` |
| List row, closed folder | `closed: {reason}` |
| List row, file | `read`, `changed since it was read`, `mapped, not read` or `gone` |
| List row, collection | `{n} rows` |
| List row, symbol | `{symbol_kind}, line {n}` |
| List row, from elsewhere | `in {place}`, or `no place on the map` |
| The "more" node and its list row | `{n} more`, or `More` when no total is known |
| Switch | `Only what was read` |
| Under the list, with the switch on | `{n} hidden` |
| Empty top | `This database holds nothing yet.` |
| Empty group | `This group holds nothing.` |
| An empty page that has a next one | `Nothing on this page. There is more.` |
| While a group is read | `Opening {name}...` |
| While links are read | `Reading links...` |
| After an expansion | `{n} nodes added.` |
| No links, or no more | `No more links to show.` |
| Neighbors whose row is gone | `{n} linked rows are gone.` |
| An `unindexed` relation | `{relation} was not read. Its index is missing.` |
| A cursor too long for the route | `The rest of these links cannot be shown here.` |
| Links that end at the folder itself | `{n} links end at this folder itself.` |
| Link counts without a line | `{n} link counts have no line here.` |
| `links_partial` | `Some rows have more than 200 links. Not all are drawn.` |
| Page full, more rows | `This page holds at most 600 nodes. Nothing was added.` with the buttons `Show the next 100 only` and, after its use, `Show the first page` |
| Page full, links | `This page holds at most 600 nodes. Nothing was added.` |
| Double-click on a closed folder | `{name} is closed: {reason}` |
| A node with no place | `This node has no place on the map.` |
| A link that is refused | `That place is not there any more. This is the top.` |
| A group that went away | `{name} is not there any more.` |
| Badge after a name | `(+{n})`, and `(100 or more links)` at the cap |
| Under the picture | `Click to select. Double-click to open. Escape goes up.` |
| Menu | `Open`, `Show its links`, `Copy node briefing`, `Copy link`, `Read the text`, `Focus` |
| Legend | `read`, `changed since it was read`, `mapped, not read`, `gone`, `closed`, `outside the map` |

Every other refusal shows s44's text for its status.

## Calls of mine

The owner has not ruled on these.

1. **The 600 count everything the page holds, not only what it draws.** The design says "never draws". The hub title says "never holds", and that is the stricter one. So levels far above are forgotten when the page is full, and coming up to one costs a read.
2. **A full page offers the next 100 alone.** The design says only that nothing is added. Without this, the files of a large folder past the sixth page could not be reached on the map.
3. **The rim is a row of buttons over the picture, not nodes in it.** They work by keyboard, and names stay readable. They count toward the 600.
4. **After a jump the rim holds only the groups in `beside`.** The level above was not read, and the design's table allows no call for it. The same holds when the level above was forgotten.
5. **Links pull nodes together only inside a file or a collection.** Among folders a position comes from the ids alone. Else a new link would move a folder, and the design says that a group stays put while its siblings do not change.
6. **A node's position comes from its id, not its name.** Two children of a group can share a name.
7. **No animation on a dive.** The picture changes at once.
8. **The Outline, Glossary and All tabs go.** The list of the open group takes their place. They showed two kinds of authored node, and a level of the map holds other things.
9. **The styling controls go:** color by, size by, edge color, emphasis, the collection filters and the layout button. The design fixes what size and color mean. A legend stays.
10. **The page opens in the Graph view,** not Split. The reader is one click away.
11. **"Only what was read" hides on the page and asks nothing.** The tool's `state` would find read files on later pages, but it drops the collections and needs a summary.
12. **A single click waits 300 ms before it reads.** So a double-click makes one call and not three.
13. **An old summary is not polled.** The page says that it is old and has a button.
14. **The page tests run in a real Chrome without Playwright.** No package is on the build machine or in CI. Chrome speaks its debugging protocol over a pipe, and about 120 lines of Node are enough.
15. **`/api/list` goes.** Nothing asks it once the page opens on the map.

## Review Focus

1. **A picture that moves by itself.** The next page, a refresh, an expansion and a resize must leave every node where it is. Pinned by `later nodes move nothing` (Task 2) and `the next page and a refresh move nothing` (Task 8).
2. **A late answer.** The person dives twice before the first reply, or goes up during a dive. Pinned by `a late reply opens nothing` (Task 6).
3. **Back and Up that disagree,** after a sideways move, a jump or a reload. Pinned by `up never makes back go down` (Task 6).
4. **A person who changed the zoom.** Coming up must restore the camera of that level. Pinned by the hub test (Task 9), which compares places on the screen.
5. **A hostile name:** markup, 255 characters, line breaks, a right-to-left mark. Pinned by `a hostile name stays text` (Task 5).
6. **A group that went away** between the picture and the dive. Pinned by `a group that is gone leaves the picture as it was` (Task 6).

## File Structure

| File | Task | What it holds |
| --- | --- | --- |
| `web/map-model.js` (new) | 1 | The levels, the limit, where a node belongs, the words |
| `web/map-layout.js` (new) | 2 | Positions |
| `web/tests/chrome.cjs`, `web/tests/map-world.cjs` (new) | 3 | The browser driver, the fixtures |
| `src/calls.rs`, `src/server.rs`, `testdata/viewer/`, `viewer_replies.rs` | 4 | The two routes and their contract |
| `web/map-draw.js` (new) | 5 | sigma and the canvas marks |
| `web/map.js` (new) | 5 to 8 | Navigation, list, crumbs, rim, history |
| `web/index.html`, `viewer.js`, `workspace.js`, `workspace-model.js`, `workspace.css` | 5 to 8 | What goes, and the new places |
| `web/tests/map-model.test.cjs`, `map-layout.test.cjs`, `map-page.test.cjs`, `browser-map.test.cjs` (new) | 1, 2, 5 to 8, 9 | |
| `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `docs/specs/workstation-specific-tests.md` | 9 | |



---

### Task 1: The levels and the limit of 600

A reviewer can accept this alone: one script with no page around it decides what is held. **Waits on:** nothing. **Proof:** local, in Node.

**Files:**
- Create: `web/map-model.js`, `web/tests/map-model.test.cjs`
- Modify: `.github/workflows/ci.yml` (the step "Frontend workspace projections"), `CHANGELOG.md`

**Interfaces:**
- Consumes: the reply shapes in "Assumes".
- Produces, as `module.exports` and as `window.HadesMapModel`, in the way of `workspace-model.js:70`:

```js
const LIMIT = 600, PAGE = 100, RIM = 24;
opens(child)                    // boolean, by the table "What a level is"
rowOf(child)                    // child.reading || child.id
target(node, groups)            // {group, select} by the table "Where a node belongs". null without a place
radius(child)                   // folder: min(28, 8 + 1.25 * log2(1 + files)). collection: the same from rows. read file 7, symbol and row 6, dot 3
ring(counts)                    // [{state: "read"|"drifted"|"mapped"|"gone", share}] with shares that sum to 1. [] without files
words                           // one function for each row of "The words" that has a number or a name in it

class Held {
  constructor(limit = LIMIT)
  count                         // nodes held now
  peak                          // the highest count ever
  open                          // the open Level, or null
  levels                        // top first. Each is a Level or a Forgotten
  enter(reply)                  // open a group. Returns the Level
  addPage(reply)                // false, and nothing changed, when it does not fit
  replaceWith(reply, start)     // the open level shows this page alone
  addAround(row, reply)         // {nodes, gone, unindexed, more} or null when it does not fit
  addMember(node, groups)       // the one node of a jump that no page held. Same rule
  up(id)                        // drop every level below `id`. Returns the Level or the Forgotten there
  fits(n)                       // would n more nodes fit after forgetting levels
}
// Level: {id, name, kind, grouping, place: [{id, name}], counts, summary, total, more, start, pages,
//         nodes: Map(id -> node), lines: Map(key -> line), rim: [{id, name, links}], linksOut, notes: [text], camera, reach}
// node:  {id, row, name, kind, counts, state, closed, gone, elsewhere: null | place name, badge, x, y}
// line:  {a, b, relations: [{relation, from, to, count, rows: [edge id]}], count}
// Forgotten: {id, name, start, pages, forgotten: true}
```

The rules:

- **`enter`.** When the new group's parent is the open level, the level stays above it. When it is a sibling, the open level is dropped first. Else all levels are dropped, and one Forgotten stands for each id of `place`, with its name from `groups`, no cursor and one page. So the crumbs are whole after a jump.
- **The rim** of a new level: the groups of `beside`, counts of one group added up, largest first. Then the parent's members that open, by name, when the parent is held. Never the open group itself. At most 24. A `beside` entry that the held parent knows as a document is left out.
- **`lines`** are made new from all link entries and all edges held, after each change. An entry whose end is not on the page draws nothing and is counted in a note. An entry that names the open group itself is counted in its own note. An edge joins the line of its pair, and the line's count is the larger of the counted number and the number of its edges.
- **Without a map,** an entry joins each of `from_groups` with each of `to_groups`. A pair of one collection with itself draws nothing.
- **`addAround`** maps each neighbor with `target`. When its group is the open one, the neighbor is a member. Else it is from elsewhere. A neighbor that is on the page already is not added again. A `missing` one is counted and not added.
- **Badge.** For a returned neighbor, `links` less the edges on the page. For the node asked about, the sum of the totals less the edges returned so far. None at 0.
- **Room.** `fits` forgets nothing. `enter`, `addPage`, `addAround` and `addMember` forget kept levels from the top down, only as many as they need, and only when the result fits.
- A level's own `nodes` never holds two entries with one id.

- [ ] **Step 1: Write the failing tests** in `map-model.test.cjs`, on small literal replies:

- `a node belongs where its place says`: one case for each row of the table "Where a node belongs".
- `what opens`: a folder, a closed one, a collection, a code file, a document, a mapped file, a symbol.
- `a dive keeps the level above as it was`: the node objects of the first level are the same objects after `enter` and `up`, with their `x` and `y`.
- `a sideways move keeps the parent and drops the sibling`.
- `a jump leaves names in the crumbs and no nodes`.
- `the rim takes linked groups first and stops at 24`: 30 siblings, two of them in `beside`, one of those twice.
- `the limit holds over all levels`:

```js
const held = new Held();
held.enter(folder('top', 100, {total: 1000}));
for (let i = 0; i < 3; i++) assert.equal(held.addPage(page(100)), true);
held.enter(folder('a', 100, {parent: 'top', total: 1000}));
assert.ok(!held.levels[0].forgotten);
assert.equal(held.addPage(page(100)), true);          // the top is forgotten to make room
assert.deepEqual(held.levels[0], {id: 'top', name: 'laptop_kb', start: null, pages: 4, forgotten: true});
for (let i = 0; i < 3; i++) held.addPage(page(100));
const before = held.count;
assert.equal(held.addPage(page(100)), false);
assert.equal(held.count, before);
assert.ok(held.peak <= 600);
```

- `nothing is forgotten when it would not help`: the open level holds 560 and a kept one 30. An expansion of 50 is null, and the kept level is still there.
- `an expansion that does not fit changes nothing`.
- `a next page alone keeps its start`: `replaceWith`, then a dive that forgets it. The Forgotten names that cursor.
- `two relations and two directions are one line`, `an edge joins the counted line`, `an end that is not here is a note`, `a link to the folder itself is a note`, `a relation of many groups joins each pair`.
- `a badge counts what is not on the page`.
- `the texts are the table's`: each function of `words`, compared with a literal.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-model.test.cjs`. Expected: `map-model.js` is not found.
- [ ] **Step 3: Write the script.** Its head comment says why every add goes through `Held`.
- [ ] **Step 4: Run it.** The same command. Expected: all pass. Add the line to `ci.yml`.
- [ ] **Step 5: Commit** with the message `Hold the map's levels within 600 nodes (g11, s57)`.

---

### Task 2: A position from an id

A reviewer can accept this alone: the same ids give the same picture, and later nodes move none. **Waits on:** nothing. **Proof:** local, in Node, with the vendored libraries.

**Files:**
- Create: `web/map-layout.js`, `web/tests/map-layout.test.cjs`
- Modify: `.github/workflows/ci.yml`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `window.graphology` and `window.HadesFA2.forceAtlas2.assign(graph, {iterations, settings})`. That is the function that runs on the caller's thread (`vendor/fa2.bundle.min.js`). The worker is not used.
- Produces, as `window.HadesMapLayout` and `module.exports`:

```js
const PASSES = 200;
reach(total)                                // half the side of the level's square: 40 * sqrt(clamp(total ?? 100, 12, 500))
place(fresh, settled, {reach, pull})        // Map(id -> {x, y}) for `fresh` only
// fresh: [{id, kind}]. settled: [{id, kind, x, y}]. pull: [[id, id]], empty among folders
outside(id, taken, reach)                   // {x, y} for a neighbor from elsewhere. taken: Set of slot numbers, changed by the call
```

The rules:

- **Seed.** Two FNV-1a hashes of 32 bits over the id, the second with a leading `\u0001`. The first gives the angle, the second the distance, as `reach * sqrt(h / 2^32)`. So seeds spread evenly over a disc.
- `fresh` is sorted by id first, so the order of a reply does not matter.
- **The size used for spacing depends on the kind alone:** folder and collection 28, any other 10. It is never the drawn radius, so a new count moves nothing.
- One temporary graph with settled nodes marked `fixed: true`. The library does not move those (`fa2.bundle.min.js`, the tenth number of a node). Settings: `adjustSizes: true`, `barnesHutOptimize: false`, `gravity: 1`, `scalingRatio: 10`, `slowDown: 1`.
- After the passes, x and y of each fresh node are cut to `[-reach, reach]`.
- **`outside`.** 48 slots go round the square at `1.15 * reach`, from the lower left corner. The first try is the first hash modulo 48, then the next free slot. When all 48 are taken, the next round is `0.1 * reach` farther out.

If `the groups of a home folder do not overlap` fails with these settings, change the numbers of the settings, `PASSES` or the 40 of `reach`. Never add an input.

- [ ] **Step 1: Write the failing tests** in `map-layout.test.cjs`. Node has no `window`, so load the two vendored files with `vm.runInNewContext`, as `workspace.test.cjs` loads scripts.

- `the same ids give the same places`: twice, and with the input in another order. Compared with `assert.deepEqual`, no tolerance.
- `one more sibling is another picture, and that is allowed`: no assertion on places, only that all are inside the square.
- `later nodes move nothing`: 100 placed, then 100 more with the first as settled. The result names only the new ones, and the settled input is unchanged.
- `a count moves nothing`: `place` ignores every field but `id` and `kind`.
- `the groups of a home folder do not overlap`: 25 folders. Each pair is at least 28 apart.
- `a link pulls only when it is given`.
- `neighbors from elsewhere are outside and apart`: 120 of them. Each is outside the square and no two share a place.
- `600 nodes take under two seconds`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-layout.test.cjs`. Expected: `map-layout.js` is not found.
- [ ] **Step 3: Write the script**
- [ ] **Step 4: Run it.** The same command. Expected: 8 passed. Add the line to `ci.yml`.
- [ ] **Step 5: Commit** with the message `Place the map's nodes by their ids (g11, s57)`.

---

### Task 3: The page in a real browser, with no server

A reviewer can accept this alone: a test opens the viewer's page in Chrome, every request is answered by the test, and nothing leaves the machine. **Waits on:** nothing. **Proof:** local and CI.

**Files:**
- Create: `web/tests/chrome.cjs`, `web/tests/map-world.cjs`, `web/tests/chrome.test.cjs`
- Modify: `.github/workflows/ci.yml` (a step "Frontend in a browser" with `HADES_BROWSER_TESTS: 1`), `docs/specs/workstation-specific-tests.md`, `CHANGELOG.md`

**Interfaces:**
- Produces:

```js
// chrome.cjs
findBrowser()                   // CHROMIUM_PATH, else google-chrome, chromium or chromium-browser on PATH, else null
async open({answer, path = '/', width = 1440, height = 900})   // a Page
// answer({path, params, headers}) -> {status = 200, json}, or a promise of it. Called for /api/ requests only
page.eval(expression)           // the value, by JSON
page.until(expression, ms = 5000)
page.click(x, y) / page.doubleClick(x, y) / page.rightClick(x, y) / page.drag(x, y, toX, toY)
page.key('Escape')              // also 'Enter', 'Tab', 'ArrowDown', 'ArrowUp', ' '
page.back() / page.reload() / page.go(path)
page.requests                   // [{path, params, headers}] of /api/ requests, in order
page.errors                     // exceptions, console errors and content policy reports
async page.close()

// map-world.cjs
world({map = true, files = 1200, revision = 43, stale = false, missing = false})
// .answer      for `open`. It serves /api/start, /api/overview, /api/around and /api/node
// .remove(id), .setRevision(n), .fail(path, status, json), .hold(path) -> release()
```

The rules:

- **Chrome.** Started with `child_process.spawn` and `--headless=new --remote-debugging-pipe --user-data-dir={temporary} --no-first-run --no-sandbox --disable-background-networking --host-resolver-rules=MAP * ~NOTFOUND --use-angle=swiftshader --enable-unsafe-swiftshader`. The protocol runs on file descriptors 3 and 4, as JSON messages that end with a zero byte. No port is opened.
- **`--no-sandbox`** is there because CI's machine does not let Chrome make its own sandbox. The only pages it opens are ours.
- **Every request is caught** with `Fetch.enable` and answered with `Fetch.fulfillRequest`. The page's address is `http://viewer.invalid/`. A path in `web/` gives that file. Any other path gives 404 and an entry in `page.errors`.
- **Every answer carries the viewer's own policy header.** `chrome.cjs` reads the constant `POLICY` out of `src/access.rs` and joins its lines. A test fails when it cannot find it. So the tests run under the real policy.
- **The gates are real.** Before each load the driver puts a page key into `localStorage` under `hades.viewer.pageKey`. An `/api/` request without that key in `x-hades-page-key` gets 401. One without the database's name in `x-hades-database` gets 409, except `/api/start`.
- With no browser, each test is skipped with the reason. With `HADES_BROWSER_TESTS=1` it fails.
- `close` ends the process by its own id and removes the temporary folder, also after a failed test.

**The world.** Built from numbers, with no file of a real home. The top has 25 folders, 3 files and the collection `notes_nodes`. `Projects` holds 40 folders, `Projects/HADES` holds 12 folders and 8 files, `HADES/src` holds one code file `dispatch.rs`, one document `guide.md` and 60 mapped files. `dispatch.rs` holds 40 symbols. `Downloads` holds `files` files. One folder is closed, one is gone. The symbol `dispatch` has 120 callers: 30 in its own file, 80 in `service.rs`, 9 notes and one whose row is gone. Cursors are real: a page follows from the one before. One folder's name is `<img src=x onerror=alert(1)>`, and one name is 255 characters.

- [ ] **Step 1: Write the failing tests** in `chrome.test.cjs`:

- `a page opens under the viewer's policy`: `open` with `path: '/tests-blank'`, a page of the driver itself. An inline script that is added by `eval` does not run, and `page.errors` names the policy.
- `a request without the key is refused`, and `a request without the database is refused`.
- `nothing leaves the machine`: a `fetch` to `https://example.com/` from the page fails, and the driver saw no request for it that was let through.
- `a missing browser is a skip here and a failure in CI`: `findBrowser` with an empty `PATH`, for both values of the variable.
- `the world pages by cursor`: 1,200 files in 12 calls, each once.
- `the browser is gone after close`.

- [ ] **Step 2: See them fail.** Run: `mkdir -p "$TMPDIR" && node crates/hades-frontend/web/tests/chrome.test.cjs`, with `TMPDIR` set to a folder that is not on `/tmp`. Expected: `chrome.cjs` is not found.
- [ ] **Step 3: Write the two files**
- [ ] **Step 4: Run it.** The same command. Expected: 7 passed. `docs/specs/workstation-specific-tests.md` gains the browser tests, what they need and the variable.
- [ ] **Step 5: Commit** with the message `Open the viewer's page in Chrome from a test (g11, s57)`.

---

### Task 4: Two fixed routes

A reviewer can accept this alone: the viewer asks for a group and for the links of a node, with checked arguments. **Waits on:** s44 Tasks 5 to 8, s55, s56. **Proof:** local for the calls, CI for the reply shapes.

**Files:**
- Modify: `src/calls.rs`, `src/server.rs`, `testdata/viewer/calls.json`, `crates/hades-core/tests/viewer_replies.rs`, `web/tests/map-world.cjs`, `web/tests/map-model.test.cjs`, `CHANGELOG.md`
- Create: in `testdata/viewer/replies/`: `overview_top.json`, `overview_folder.json`, `overview_code_file.json`, `overview_no_map.json`, `around_place.json`, `around_links.json`

**Interfaces:**
- Consumes: `Calls<E>`, `Endpoint`, `CallError`, `guard`, and the id check of s44.
- Produces:

```rust
impl<E: Endpoint> Calls<E> {
    /// One page of one group. `None` is the top.
    pub async fn overview(&self, group: Option<&str>, after: Option<&str>) -> Result<Value, CallError>;
    /// A node's place, fields and relation totals. No neighbor.
    pub async fn place(&self, node: &str) -> Result<Value, CallError>;
    /// One page of what is linked to a node.
    pub async fn around(&self, node: &str, after: Option<&str>) -> Result<Value, CallError>;
}
```

| Route, GET | Calls | Tool and fixed arguments |
| --- | --- | --- |
| `/api/overview?group=&after=` | `overview` | `graph_overview`, `limit: 100`, `link_limit: 200` |
| `/api/around?node=&depth=0` | `place` | `graph_around`, `depth: 0` |
| `/api/around?node=&after=` | `around` | `graph_around`, `depth: 1`, `limit: 50` |

The decisions:

- **`group`** is `top`, `home_folders/KEY`, `home_files/KEY` or a collection name of `[A-Za-z0-9_-]`, 1 to 256 bytes. The ids go through s44's id check. `top` and a missing `group` send no `group`.
- **`depth`** is `0` or is left out. Any other value is `INVALID_PARAMS`. `after` with `depth=0` is too.
- `after` is checked by its letters and its length ("The bounds"). An empty one counts as left out.
- No other parameter is read. `limit`, `fields`, `relations`, `direction` and `state` from the page go nowhere.
- **The page gets the tool's `data` as it is,** after one check: `children` at most 100, `links` at most 200, `nodes` and `edges` at most 50. A reply over that is 502 with the code `VIEWER_REPLY` and the text `the endpoint returned more rows than were asked for`.
- When `more` of a node is over 32,768 bytes, the route sets it to null and adds `more_too_long: true`. An address has a length limit, and the page could not send it back.
- Both routes stand inside `guard`, so each needs the cookie, the page key and the database's name.
- `/api/list` stays until Task 5, which removes the page's last use.

- [ ] **Step 1: Extend the fixtures.** `calls.json` gains `overview_top`, `overview_group` (`home_folders/` and 32 hex characters), `overview_next` (with `after`), `around_place`, `around_links` and `around_next` (with `after`). The two with `after` have no reply file, because a cursor of a file is not one of the test's database.

- [ ] **Step 2: Write the failing tests**

In `calls::tests`:
- `the_calls_are_the_fixture` and `every_reply_file_is_read` cover the new entries.
- `a_bad_group_sends_nothing`: an empty key, `documents/a`, `home_folders/a/b`, a name of 257 bytes, one with a space. No call is recorded.
- `a_bad_cursor_sends_nothing`: `a b`, `a+b`, and one byte over each limit.
- `too_many_rows_are_refused`: a reply with 101 children, and one with 51 nodes.
- `a_cursor_too_long_for_an_address_is_said`.

In `server::tests`:
- The two routes join `the_api_routes_are_exactly_these` and `no_route_runs_without_the_cookie`.
- `the_map_routes_need_the_page_key`: with the cookie alone, 401, and the endpoint saw no call.
- `a_page_cannot_choose_a_tool_or_a_limit`: `/api/overview?limit=500&tool=db_purge&state=mapped&db=other`. The recorded arguments equal those of `overview_top`.
- `a_depth_of_2_is_refused`.

In `viewer_replies.rs`: a second seed, `seed_map`, on a database with `home.yaml`: two folders deep, one code file with three symbols and one call, one document with one passage, one mapped file, one closed folder, one note that cites the document. It runs `home::apply` for the folders and files, writes the other rows, and calls `nav::remake`. The six files are compared by shape. `overview_no_map.json` uses the seed that s44 made.

In `map-model.test.cjs`: `the world has the shape of the pinned replies`: for each kind of child, each `links` entry, `summary`, `group`, and each part of an `around` reply, the keys in the world's answer equal the keys in the pinned file. It fails when the fixtures of the page tests drift from the endpoint.

- [ ] **Step 3: See them fail.** Run: `cargo test -p hades-frontend --bin hades-viewer overview`. Expected: a compile error.
- [ ] **Step 4: Write it**
- [ ] **Step 5: Run them.** Run: `cargo test -p hades-frontend --bin hades-viewer`, `cargo test -p hades-cli --bin hades every_viewer_call`, `cargo test -p hades-core --test viewer_replies --no-run` and `node crates/hades-frontend/web/tests/map-model.test.cjs`. Expected: all pass, and it compiles. CI: `python3 scripts/test_isolated_database.py --docker --contract viewer_replies`.
- [ ] **Step 6: Commit** with the message `Give the viewer the overview and the links of a node (g11, s57)`.

---

### Task 5: The first screen

A reviewer can accept this alone: the page opens on the top of the database as one picture, with its header and its list. **Waits on:** Task 4, s44 Task 9. **Proof:** local and CI, in Chrome.

**Files:**
- Create: `web/map-draw.js`, `web/map.js`, `web/tests/map-page.test.cjs`
- Modify: `web/index.html`, `viewer.js`, `workspace.js`, `workspace-model.js`, `workspace.css`, `web/tests/workspace.test.cjs`, `viewer-start.test.cjs`
- Modify: `src/server.rs` (the four new scripts are served, and `/api/list` goes), `src/calls.rs`, `testdata/viewer/`, `viewer_replies.rs` (`list` goes), `tests/viewer_without_hades.rs` if it is there, `.github/workflows/ci.yml`, `CHANGELOG.md`
- Delete: `web/tests/browser-smoke.cjs`

**Interfaces:**
- Consumes: `Held`, `words`, `radius`, `ring`, `target` (Task 1), `reach`, `place`, `outside` (Task 2), `api` of `viewer.js`, `open` and `world` (Task 3).
- Produces:

```js
// map-draw.js, window.HadesMapDraw
mount(container, {onClick(id), onDouble(id), onLine(key), onStage(), onMenu(id, x, y), onMoved(id, x, y)})
draw.show(level, {hidden: Set, selected})   // draws this level and nothing else
draw.camera() / draw.setCamera(state)       // state null: the start view
draw.at(id)                                 // {x, y} on the page, for the tests and the menu
draw.focus(id)

// map.js, window.hadesMap
hadesMap.view()        // {group: {id, name}, groups, nodes, held, peak, selected: {id, name} | null}
hadesMap.places()      // [{id, x, y, screenX, screenY}] of the open level
hadesMap.onView(fn)    // fn(view()) after the open group or the selection changed. s58 builds on it
hadesMap.selectedItem() // the selected node or line, for the reader and the inspector
hadesMap.held          // the one `Held`. The hub test counts its nodes from outside
```

**The page.** Over the picture stand two rows of a fixed height, so the picture's size never changes: the crumbs with the Up button, then the rim. Both are empty at the top but for the first crumb. The header line is in `#stats`. The list takes the place of `#library`. `#notice` under the picture holds the messages and has `role="status"`. The first screen shows a legend in the left column.

**What goes:** the graph picker, s44's lists of documents and files, `#library-tabs`, `#library-filter`, `#graph-settings`, `buildGraph`, `buildControls`, `resetViewState`, the color and size functions, `runLayout` and the worker, `expandNode`, `mergeDelta`, `library` in `workspace-model.js`, and the tests of these. The view tabs, the reader, the search, the layout picker, the inspector, the text button, the briefing, the clipboard and the right column stay. The briefing loses its `graph` line.

**The picture.**

- One sigma renderer for the life of the page. A level is shown by filling one graph from `level.nodes` and `level.lines`. No other code adds to that graph.
- `renderer.setCustomBBox({x: [-1.3 * reach, 1.3 * reach], y: the same})` for the level. Without it sigma fits the picture to its nodes, and each new node would move the rest on the screen.
- sigma draws the discs, the lines and the names, and finds what is under the mouse. A canvas layer named `marks` draws the rest: rings, squares, hollow and dashed shapes. It is made with `renderer.createCanvasContext('marks', {beforeLayer: 'labels'})` and one `renderer.resize(true)`. It draws on `afterRender`, at `framedGraphToViewport(getNodeDisplayData(id))`, with `scaleSize(size)`. All of these are in the vendored 3.0.3.
- Line width is `min(8, 1 + log2(count) / 2)`. A line has one color.
- Names in the picture are cut to 40 characters, with three dots. The list shows them whole.
- A node can be dragged. Its level keeps the new place.

**Positions.** When a level is entered or gains nodes, `map.js` calls `place` for those without one. `pull` gets the lines only when the open group is a file or a collection.

**The list** has one button for each node of the level, in the reply's order. Click and Space select. Enter does what a double-click does. The arrow keys move. The switch hides folders with nothing read below them, and files that were not read. It never hides a collection, a folder without counts, or the "more" node.

- [ ] **Step 1: Write the failing tests** in `map-page.test.cjs`:

- `the page opens on the whole home folder`: the requests are `/api/start` and one `/api/overview` with no `group`. The view holds 29 nodes. The list has 29 rows, and the header reads the literal of "The words".
- `every request carries the key and the database`.
- `a folder, a closed one, a collection, a read file and a mapped one look different`: pixels are read from the canvases at the places `draw.at` gives.
- `the switch hides what holds nothing read`: the picture and the list agree, `{n} hidden` is right, no request was made, and no place changed.
- `a stale summary and a missing one are said`, each with its text and the button.
- `a database with no map shows its collections`: the first crumb is the database's name.
- `an empty database says so`.
- `a hostile name stays text`: no `img` element, no error, and the list shows all 255 characters of the long name.
- `the picture keeps its places when the window changes`: graph places are equal after a resize.
- `the old controls are gone`: none of the ids above is in `index.html`, and `web/` holds no `FA2Layout(`.
- From the deleted smoke test: `wide, compact and narrow layouts fit the window`.
- In `server::tests`: `every_file_the_page_names_is_served`: each `src` and `href` of `index.html` that starts with `/` answers 200 with the cookie.

`viewer-start.test.cjs` loses the cases of the empty start and of growth. Its cases on the header, the refusals and a link for another database stay.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-page.test.cjs`. Expected: no `/api/overview` request.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Then run `git grep -nE "/api/list|browser-smoke|graph-picker|FA2Layout\(" -- crates .github docs ':!docs/superpowers' ':!CHANGELOG.md' ':!crates/hades-frontend/web/vendor'`. Expected: no line, but for `docs/frontend-workspace.md`, which Task 9 rewrites. When s51 or s52 names `browser-smoke.cjs` as a pattern in a comment, change the comment.
- [ ] **Step 5: Commit** with the message `Open the graph page on the whole home folder (g11, s57)`.

---

### Task 6: The dive and the way back

A reviewer can accept this alone: a double-click opens a group, and four ways lead back up to the same picture. **Waits on:** Task 5. **Proof:** local and CI, in Chrome.

**Files:**
- Modify: `web/map.js`, `map-draw.js`, `index.html`, `workspace.css`, `viewer.js` (`deepLink`, `currentLink`, `syncUrl`), `web/tests/map-page.test.cjs`, `workspace.test.cjs` (its case on an old link), `CHANGELOG.md`

**Interfaces:**
- Consumes: Task 5, `Held.enter`, `Held.up`.
- Produces: `hadesMap.open(groupId)`, a promise of `true` when the group is open.

The rules:

- **A dive** is one `/api/overview` call. The picture stays as it is until the reply is in, with `Opening {name}...`. Then the level is entered, the camera goes to the start view, and one history entry is added.
- **Coming up** makes no call when the level is held and its `summary.revision` is the newest that any reply has shown. Else the level is read again (Task 8 has the rule for a new revision. In this task a Forgotten is read again, and a held one is shown as it is). The level's camera, places, selection and expansions come back as they were.
- **One navigation at a time.** Each one takes a number, and a reply with an old number is dropped, for an error too.
- **A refused dive** changes nothing: not the picture, not the history. A 404 shows `{name} is not there any more.` Any other shows s44's text.
- **`popstate`:** a held level of that id is come up to. Else the group is read and entered. When that read fails, the entry's address is replaced with the open group's.
- **Escape** first closes an open menu or dialog. It comes up only when the focus is on the picture, the list, the crumbs, the rim or nothing. So it never takes the person away from a field or from the panel.
- The crumbs are `<nav>` with a button for each level above, and the open group as text with `aria-current`. The rim is a list of buttons, at the top empty.
- After a dive by keyboard the focus is on the first row of the list. After coming up it is on the row of the group that was left.
- A document's group, reached by a rim entry or a typed address, is not shown as a level. When the reply's children are passages or figures, the page opens the group above and selects the file.

- [ ] **Step 1: Write the failing tests:**

- `a dive makes one call and names the way`: a real double-click on `Projects`. One request in all, with its id. The crumbs read `Home`, `Projects`.
- `the rim holds the siblings`: linked ones first, 24 at most. A click on one makes one call and moves sideways. `Links to elsewhere: {n}` is there.
- `up, escape, a crumb and back each come up one level`: four dives and returns. No request on the way up, and all places and the camera are equal.
- `a crumb two levels up goes there at once`.
- `up never makes back go down`: dive to `Projects`, to `HADES`, sideways to a sibling, then Up. Back leads to the top, not to a group below.
- `enter on a row opens it`, and the focus rule both ways.
- `escape in the search field stays`.
- `a late reply opens nothing`: the reply of the first dive is held, the person dives elsewhere, then the first arrives.
- `a group that is gone leaves the picture as it was`: 404. `history.length` is unchanged.
- `a closed folder does not open`: its text, and no request.
- `a reload comes back to the same group`: the address has `at=`. The history still leads up.
- `an old link opens and its old parts are dropped`: `graph`, `edge`, `expand`, `limit`. `ws` stays.
- `a link to a place that is gone opens the top and says so`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-page.test.cjs`. Expected: the double-click makes no request.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Dive into a group and come back up the same way (g11, s57)`.

---

### Task 7: One node: its fields, its links, and a jump to it

A reviewer can accept this alone: the person reads a node, sees what is linked to it, and lands on a node from a search or a link. **Waits on:** Task 6. **Proof:** local and CI, in Chrome.

**Files:**
- Modify: `web/map.js`, `index.html` (the menu), `viewer.js` (inspector, briefing, menu), `workspace.js` (reader, search hits), `web/tests/map-page.test.cjs`, `viewer-start.test.cjs`, `CHANGELOG.md`

**Interfaces:**
- Consumes: `/api/around`, `/api/node`, `Held.addAround`, `Held.addMember`, `target`.
- Produces: `hadesMap.jump(rowId)`, a promise of `true` when the node is selected at its place. g10's "Open in the graph" and s58's "Show on the map" use it.

The rules:

- **A click selects.** The mark, the list and the address change at once. 300 ms later the page asks `/api/node`, then `/api/around` with `depth=0`, one after the other. A new selection or a dive before that stops it. A late reply is dropped.
- **The inspector** shows the fields, then each relation with its direction and total, `at least 10,000` when `total_is_least` is set. A group also shows its counts and the link counts that touch it, from the level. A collection has no row, so nothing is asked for it. For a document it shows its counts and the control of "Before the first task".
- **A click on a line** lists its relations, each with its direction and count. It asks nothing.
- **A double-click** on a node that opens is a dive. On a neighbor from elsewhere it is a jump. On any other node it asks `/api/around` and adds the reply. A second double-click asks for the next page with the cursor.
- **A neighbor from elsewhere** has the label `{name}, in {place}`, with the name of the last of its place's groups that is not the node itself.
- "Show its links" in the menu does the same for a folder or a code file, which a double-click would open.
- **A jump** asks `/api/around` with `depth=0`, then `/api/overview` of the group that `target` names. When the node is not among the first 100, `addMember` puts it there from the first reply. The place of the parents comes from `groups`. A jump inside the open group makes only the first call. `Back` returns.
- **A search hit:** a hit in code jumps to its file, by `parent_id`. A document hit does the same, or opens the document page when s51 is on the branch.
- After this task no script asks `/api/passage` unless s51 does. If none does, remove the route, its call and its fixtures, as Task 5 did with `/api/list`.

- [ ] **Step 1: Write the failing tests:**

- `a double-click makes one call and not three`.
- `a click shows the fields and the totals`: the two requests carry the reading's id for a read file.
- `quick clicks read only the last node`.
- `a line lists its relations and asks nothing`.
- `an expansion joins what is here and puts the rest outside`: `dispatch`, first page. Members are inside the square, the others outside. `handle_request, in service.rs` is a label. No node that was there moved.
- `the badge counts down to nothing`: three pages. Then `No more links to show.` No edge came twice, and `1 linked rows are gone.` was said.
- `a double-click on a neighbor from elsewhere goes there`, and Back returns.
- `coming up drops the expansion`: the level below is read anew on the next dive, without the neighbors.
- `a link from the document page lands on the file`: `/?db=laptop_kb&node=documents/KEY` opens the folder with `guide.md` selected.
- `a jump to a node past the first page shows it`: the last file of `Downloads`.
- `a node with no place is said`.
- `a code hit jumps to its file`, and `a late search opens nothing after a newer choice`, from the deleted smoke test.
- `a relation without its index is named`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-page.test.cjs`. Expected: the first new test fails.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Show a node's links and jump to its place (g11, s57)`.

---

### Task 8: More rows, a full page, and a new summary

A reviewer can accept this alone: a large folder opens page by page, the page stops at 600, and new counts change no place. **Waits on:** Task 7. **Proof:** local and CI, in Chrome.

**Files:**
- Modify: `web/map.js`, `map-model.js` (`Held.update`), `web/tests/map-model.test.cjs`, `map-page.test.cjs`, `CHANGELOG.md`. With s45 on the branch, also `web/pairing.js` and `web/tests/pairing.test.cjs`

**Interfaces:**
- Consumes: `Held.fits`, `addPage`, `replaceWith`.
- Produces: `hadesMap.refresh()`, and in `map-model.js`:

```js
held.update(replies)   // the pages of the open level, read again, in order. Returns {added, removed}, or null and no change when it does not fit
```

The rules:

- **A click on the "more" node** asks for the next page when `fits(min(100, what is left))` is true. Else it asks nothing and shows the full text with its button.
- **"Show the next 100 only"** asks for the next page and calls `replaceWith`. The square keeps its size. The new rows get their places with nothing settled. "Show the first page" does the same from the start.
- **A forgotten level** is read from its `start`, as many pages as it had, at most 6. The same ids in the same pages give the same places.
- **A refresh** reads the open level's pages again, from its `start`. In a database with a map, when the first reply has the revision and the `stale` mark that the level has, the page stops there and changes nothing. Else it reads the rest and calls `update`: rows that are gone leave, new ones get a place, the others keep theirs and take their new counts. The selection, the camera and the expansions stay. When a page fails, nothing changes.
- **`Read again`** in the header is a refresh.
- **Coming up** to a held level whose revision is older than the newest seen shows it at once and then refreshes it.
- **With s45,** `hadesPairing.onRefresh(hadesMap.refresh)`. `pairing.js` loses its own request to `/api/neighbors` and its merge, since the page has no such function now. The view it posts has `graph: null`, `edge: null` and the selected node's `row` and name, from `hadesMap.onView`. The two graph lines are s58's.

- [ ] **Step 1: Write the failing tests:**

- `the next page and a refresh move nothing`: `Downloads`, pages 2 and 3. Then a new revision with one file removed and one added. Every place of the others is equal, on the screen too.
- `a large folder stops at 600`: click "more" until it says it is full. `peak` is at most 600. The last click made no request.
- `the next 100 alone go on to the last file`: every one of the 1,200 names was in the list at some time.
- `a full page still opens a group`: from there a jump, then Back. The folder comes back with the same places, after as many reads as it had pages.
- `an expansion on a full page adds nothing and says so`.
- `the same revision changes nothing`: one request, and the graph's objects are the same.
- `a refresh keeps the level, the selection and the camera`.
- `an empty page with more says so`.
- `coming up to an older summary reads it again`: the level is there before the reply.
- With s45: `a tool call of a paired session refreshes the open group`, and no request to `/api/neighbors`.

In `map-model.test.cjs`: `an update keeps places and drops what is gone`, `an update that does not fit changes nothing`.

- [ ] **Step 2: See them fail.** Run: `node crates/hades-frontend/web/tests/map-page.test.cjs`. Expected: the "more" node makes no request.
- [ ] **Step 3: Write it**
- [ ] **Step 4: Run every Node test and the gates.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Page through a large folder and stop at 600 nodes (g11, s57)`.

---

### Task 9: The hub's check, and the documents

A reviewer can accept this alone: one test is the hub's sentence, word for word, and the documents say what the page now does. **Waits on:** Task 8, s44 Task 10. **Proof:** local and CI.

**Files:**
- Create: `web/tests/browser-map.test.cjs`
- Modify: `crates/hades-frontend/tests/support/fake_endpoint.rs`, `tests/viewer_without_hades.rs`, `.github/workflows/ci.yml`, `docs/frontend-workspace.md`, `docs/viewer-limits.md`, `CHANGELOG.md`

**Interfaces:** Consumes everything above. Produces nothing new.

- [ ] **Step 1: Write the hub's test,** `three levels down and three levels up`:

```js
// The person has zoomed and dragged a node at the top before the first dive.
const seen = [];
for (const name of ['Projects', 'HADES', 'src']) {
  seen.push(await snapshot(page));            // group, crumbs, rim, and each id with its place on the screen
  const calls = page.requests.length;
  await doubleClickOn(page, name);
  await page.until(`hadesMap.view().group.name === ${JSON.stringify(name)}`);
  assert.equal(page.requests.length, calls + 1);
}
assert.deepEqual(await crumbs(page), ['Home', 'Projects', 'HADES', 'src']);
const calls = page.requests.length;
for (const up of [() => page.back(), () => page.key('Escape'), () => clickUp(page)]) {
  const before = seen.pop();
  await up();
  await page.until(`hadesMap.view().group.id === ${JSON.stringify(before.group)}`);
  samePlaces(await snapshot(page), before);   // every id, within half a pixel. Crumbs and rim are equal
}
assert.equal(page.requests.length, calls);
assert.ok(await page.eval('hadesMap.view().peak') <= 600);
assert.deepEqual(page.errors, []);
```

The bound is also counted from outside. After each step the test adds up the nodes of all of `hadesMap.held.levels` and their rims, and compares the sum with `hadesMap.view().held`. The graph's own `order` equals the open level's nodes.

A second test, `the same walk through large folders`: a world where each of the three groups holds 700 files, and the test loads pages until the page is full before each dive. The peak is at most 600, and each level comes back with the same places.

- [ ] **Step 2: Run it.** Run: `node crates/hades-frontend/web/tests/browser-map.test.cjs`. Expected: 2 passed. These tests come after the code. To see that the first can fail, take out the `setCustomBBox` line by an edit, run, and edit it back. The commit message says that it was seen.

- [ ] **Step 3: Extend the program test.** `the_viewer_works_with_no_hades_program` opens `/api/overview`, a group and both forms of `/api/around` through the real viewer program. `no_secret_leaves_the_process` covers the new routes and files.

- [ ] **Step 4: Write the documents**

| Document | Change |
| --- | --- |
| `docs/frontend-workspace.md` | "Read, search, and share references" loses the outline, the glossary and the graph list. A new section, "The map": the first screen, the dive, the four ways up, the rim, the list by keyboard, links, a jump, the address, and what a reload and a new start do. "Focused validation" names the browser tests and `CHROMIUM_PATH`, and no Playwright for the graph page |
| `docs/viewer-limits.md` | The table "The bounds" of this plan. The line on 50,000 documents is gone since s44. If it is still there, it goes |

- [ ] **Step 5: Run the gates, every Node test and** `cargo test -p hades-frontend --test viewer_without_hades`. Expected: all pass. Run `cargo tree -p hades-frontend -e normal,build,dev --prefix none`. Expected: the only line that starts with `hades-` is `hades-frontend`.
- [ ] **Step 6: Commit** with the message `Prove the dive three levels down and up, and document the map (g11, s57)`.

---

## After the last task

Nothing is deployed. A person looks at these in a browser, with the fixtures or, after s58, with the real home folder:

| Look at | It is right when |
| --- | --- |
| The first screen with about 25 folders | Each name can be read, and no two discs cover each other |
| The rings | Read, drifted and mapped can be told apart, also at the smallest disc |
| A closed folder, a collection, a mapped file | Each is known at a glance from the legend |
| A dive and a return | It is clear where you are and where you came from, with no animation |
| The rim with 24 long names | It stays one row, scrolls sideways and does not cover the picture |
| A symbol with its first 50 callers | The ones from elsewhere are clearly outside, and their places can be read |
| A folder at 600 nodes | The message is seen, and the picture still moves smoothly |
| The list with a screen reader and with keys alone | The dive and the return work without the mouse |

## Notes for the pull request

- **The hub's check** is `three levels down and three levels up` in `browser-map.test.cjs`. It runs in a real Chrome in CI.
- **Where this differs from the design.** The 600 count what the page holds, not only what it draws (call 1). A refresh has to ask before it can know that a revision is new, so an agent's tool call costs one read. The design says that the page fetches only when the summary is new.
- **Do not install this viewer before the backend has s55 and s56.** The graph page needs both tools. s58 deploys them together.
- **`CLAUDE.md`.** No line goes stale through this step. s44 reports the line on the viewer's CLI contract.
- **The policy could be tighter.** The page starts no worker from a blob any more. `worker-src` could lose `blob:` once g10 confirms that its PDF worker comes from a file. This step leaves it.
- **`browser-smoke.cjs` is gone.** Its cases that still hold run in Chrome in `map-page.test.cjs`. s51 and s52 have browser scripts that need Playwright. They could use `chrome.cjs`.
- **Outline and Glossary are gone from the graph page** (call 8). Authored notes show as the rows of their collection.
- **For s58.** `hadesMap.jump`, `hadesMap.onView`, `hadesMap.view` with the two numbers of the region line, and `selectedItem`. A line between two nodes holds the ids of its edge rows, which are what a collect needs. `Held` counts any node that s58 adds. Selecting more than one node is not here.
- **For g10.** `/?db=NAME&node=documents/KEY` lands on the document's file in its folder.

## Not verified

- Nothing was built and no test was run. The viewer's code was read at `9a0e22a`, with s44's Tasks 7 to 10 still to come. s51, s52 and s45 were read as plans.
- That the machine of the CI job has Chrome. I believe GitHub's Ubuntu images carry it. If not, the step fails by name, and the choice is an install step in CI or a hand run like the other browser scripts.
- That headless Chrome draws sigma's WebGL with the software renderer. The flags are those of the present smoke script. Reading pixels back may need `preserveDrawingBuffer`, which sigma turns off. Then the test takes a screenshot over the protocol.
- That ForceAtlas2 with these numbers keeps 25 groups apart. It holds no random number and moves no fixed node. I read that in the vendored file. The rest is for Task 2's tests.
- That a canvas layer added after sigma's start gets its size from `resize(true)`. I read it in the minified file.
- The time of 200 passes over 600 nodes. It is about 36 million pairs.
- That one disc of 28 pixels beside a dot of 3 looks right.
- That `Clear-Site-Data` and the history state do what is said here after a restart on the same port. No test covers a second start.

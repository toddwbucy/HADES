# g13: the folder screen. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a page in `hades-viewer` where the owner marks folders with Map and Embed, and one button brings the database in step.

**Architecture:** Two new lists in the settings file turn the map from "all but" into "only". A run object in the viewer process chains the code of `map`, `map choose`, `map ingest` and `map forget`. Five local routes and one page sit on top. The backend does not change.

**Tech Stack:** Rust 1.98.1, edition 2024, axum, plain JavaScript. No new dependency.

**Spec:** `docs/superpowers/specs/2027-01-01-g13-folder-screen-design.md` (PR 353, hub q-myd5ak6q).

## Global Constraints

- The repository is public: made-up names only, no host name, home path or address.
- No test and no agent walks the real home folder, reads `~/.config/hades`, or calls a real endpoint. Tests use temporary trees and the in-memory backend of `map/run.rs`.
- An unmarked folder is in no request, no log and no error text. An error names an entry by its list and number.
- A settings file without `mapped` behaves exactly as before. Every test of today stays as it is.
- `private` wins over every mark. The page cannot change `private`, `closed`, `open`, `secrets` or `conversations`.
- The `conversations` mode does not look at `mapped` or `not_mapped`.
- Gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --features hades-core/test-support -- -D warnings`, `cargo test --workspace --lib --bins`, and the Node tests that `ci.yml` names.

## Review Focus

1. A mark inside a folder without one: only the names on the way go, no file and no sibling of them. (Task 1)
2. A folder that is unmarked while the run is at the upload: its files stay here. (Task 1, the gate)
3. A mark of a folder that was deleted or renamed since. The run must not stop for ever: the page shows the mark as missing and it can be taken off. (Tasks 1, 3)
4. A file name or folder name with markup, a quote or a line break in it: the page shows it as text. (Task 2)
5. Two tabs: the second Ingest gets the running job and starts none. (Task 3)

## The contract between page and server

All are `POST` with a JSON body, so that no folder name is in an address. They stand behind the guard of `access.rs` with the headers `x-hades-page-key`, `x-hades-database` and `x-hades-workspace: 1`. A refusal is `{"code": ..., "error": ...}`. A place is a path below the home folder with `/` and no leading slash.

| Route | Body | Answer |
|---|---|---|
| `/api/folders/marks` | `{}` | `{"marks": Marks, "missing": [place], "by_type": [place], "run": Run or null}` |
| `/api/folders/list` | `{"at": place or "", "hidden": bool}` | `{"at": place, "rows": [Row], "files": n, "left_out": n}` |
| `/api/folders/plan` | `{"marks": Marks}` | `Plan` |
| `/api/folders/ingest` | `{"plan": id, "confirmed": bool, "remove_gone": bool}` | `{"run": Run}` |
| `/api/folders/run` | `{}` | `{"run": Run or null}` |

```text
Marks { "mapped": [place], "not_mapped": [place], "embedded": [place], "not_embedded": [place] }
Row   { "name", "place", "lock": null | "private" | "keys" | "closed" | "skipped" | "unreadable",
        "hidden": bool, "other_disk": bool, "has_folders": bool, "files": n,
        "stored": null | "way" | "mapped" | "embedded", "waiting": n }
Plan  { "plan": id, "map": {"add": n, "take_off": n}, "embed": {"files": n, "bytes": n},
        "remove": {"unmapped": n, "not_embedded": n, "gone": n}, "way": [place], "notes": [text] }
Run   { "running": bool, "part": "map" | "choose" | "send" | "read" | "remove" | "done",
        "done": n, "total": n or null, "failed": [{"place", "why"}], "failed_total": n,
        "kept_for_links": n, "links_cut": n, "error": null | text, "summary": text }
```

**How marks combine.** For a place, the nearest place at or above it that is in `mapped` or `not_mapped` decides Map, and with none it is off. The same for `embedded` and `not_embedded`, and Embed is on only where Map is. A hidden folder takes no mark from above: only a mark on itself, or one between it and the place, counts.

`by_type` names places whose choice was made by a command with a file pattern. The page shows them with the word "by type" and does not change them.

`confirmed` must be true when `remove.unmapped + remove.not_embedded` is above 0, else `CONFIRM`. An id that is not of the last plan, or a disk, settings file or stored map that changed since, gives `PLAN_OLD`.

### The contract, settled after Task 2

Where this differs from the text above, this counts.

1. **A settings file without `mapped`.** The answer of `marks` has `"first": bool`, true in that case. The marks then say what the stored map holds now: its open folders at the top are in `mapped`, and the folders with a choice are in `embedded`. With an empty map there are no marks. The page says "Your first Ingest here makes the map follow these marks."
2. **The question** comes whenever a folder is taken off the map or a file is removed. `confirmed` must be true when `map.take_off`, `remove.unmapped` or `remove.not_embedded` is above 0, or `remove_gone` or `with_links` is true.
3. **Linked documents.** The backend tells of links only for what no choice covers any more, so the count is there after the run that took the mark off. `Plan.remove` has `"linked": n`: documents that no mark covers and that stay because of a link. The body of `ingest` has `"with_links": bool`. The page lists them with a checkbox of its own in the question, which is off. `linked` above 0 makes Ingest available, as `gone` does. The question also says: "A document that somebody linked to stays, and is listed here afterwards. Taking a folder off the map removes it with its links."
4. **A folder on another disk** takes no mark from above, as a hidden one. So for `hidden` and `other_disk` rows an entry that says the same as the one above is kept. The server uses the same rule.
5. **`by_type`** places are not in `embedded` or `not_embedded`, and the run leaves their choices alone while the folder is mapped.
6. **Folders above a key folder** may be marked. With `mapped`, the walk itself leaves out the key folders of the list, whatever the settings say, so the promise does not depend on the page. The two places in `.claude` are the exception. `list` shows a key folder with the lock `keys`. For a key folder below a mark that is a real folder, and not a link, the server also writes an entry of `not_mapped`, so that a renamed one stops the run (13 below). While the folder is there, `marks` does not give that entry to the page. The server knows it by its place alone.
7. **`--no-folders`.** `/api/start` has `"folders": bool`. The link on the first page is hidden until it is true.
8. `Run` has `"notes": [text]`. `Row` has `"failed": n`, the files below it that could not be read, as far as the stored map tells.
9. `map.add` and `map.take_off` count folders. All of `embed.files` and `remove` count files.
10. A refusal always has its `code`. `PLAN_OLD` and `RUNNING` are 409, `CONFIRM` and `BAD_PLACE` are 400. `plan` may take up to five minutes, and the page sets no shorter limit of its own.
11. `other_disk` is true only for the folder where the other disk starts. The answer of `marks` has `"other_disks": [place]`: those of the marked places, and of the folders above one, that start another disk. So the page keeps their entries before it has listed them.
12. `Plan` has `"linked": [place]`, the first 100 of the documents that `remove.linked` counts. The page lists them in the question, and says how many more there are.
13. **A `not_mapped` entry in doubt stops the run.** An entry of `not_mapped` that names nothing, or a link at its last part, while any `mapped` entry above it is an existing folder, stops the run before anything is sent: a renamed or moved folder, or a mistyped entry, would go on the map under a marked parent. So does one in another letter case or Unicode form. A plain file is allowed. For a link the error says that the entry must name the real folder. The error names it by list and number. The same holds wherever the settings are read again during a run. With every marked folder above gone, or no mark above, it stops nothing. An entry of `mapped` that names nothing stays lenient, and one of `not_mapped` that names a file keeps the file here. `marks` lists such a place in `missing`. `plan` and `ingest` refuse with `MARK_MISSING` (409) and name no place. The same holds for every entry, whoever wrote it. The server never drops one by itself. When an entry for a key folder is stale, `marks` gives it in `not_mapped` and in `missing`, so the page shows it with its button.

14. **A page changes only what it was given.** `marks` has `"state": id`, which stands for the two lists and the choices as they are, and for what of the lists the page does not get. `plan` takes `{"marks": Marks, "from": id}`. Where `from` is not the present state, `plan` and `ingest` answer `MARKS_OLD` (409). The page then loads the marks again, drops its unsaved ones and says "The marks were changed somewhere else. Here they are as saved." When it loads them again for another reason and keeps its unsaved ones, it keeps them only while the state is the same.
15. `Plan.map` has `"files": n` (file names that come on), `"files_off": n` (names that go because the files are gone from the disk) and `"other": n` (all else in which the map will differ). `Plan.save` is true when the run changes the two lists of a file that has them. Ingest is on while any of these is not zero or false.
16. With `mapped`, a folder on another disk with no entry of its own and none below it leaves no trace on the map, whatever `open` says. What the map holds of it is taken off, with what was read.
17. `Plan.remove` counts what the backend will list, also a file whose read failed. A file that was sent and never read can be counted too. `Plan.remove.gone_linked` are the documents of `linked` whose files are gone. The backend removes those only with the gone files, so the page shows both boxes, and `ingest` with one of the two where it would do nothing answers `BOTH_BOXES` (400).
18. An `ingest` whose answer cannot reach the page does not start: nothing is written and nothing sent. At most one plan is worked out at a time. A newer request stops an older one, which is answered `PLAN_STOPPED` (409).
19. On the first Ingest, a folder at the top that the settings list as `closed` and whose name the map shows gets an entry of `mapped`, and stays as a closed row. A closed folder with a hidden name gets no entry: it does go at the first Ingest, as everything hidden without a mark does.
20. More than 500 choices are refused by `plan` with `TOO_MANY_CHOICES` (400), before anything is sent.
21. `summary` names only what is not zero: the folders and files that came on the map, the ones that left it (a file that the settings take off is not counted), the files that were read (`read` and `unchanged` of the job), and the files whose reading was removed, by the map pass, by the job and by `home_forget` together. When fewer were removed than the question said, it adds `The question said N:` with the reason: stays because of a link, not removed, or not there any more. With nothing to name it says `Nothing had to change.`, or `No file was read.` when files failed.
22. `home_forget` takes no list and no bound. So the run lists each page directly before it writes it, and writes it only when each file that the write would take was counted by the plan and by the run's own dry run. A page with another file ends the removal. Open: a file that becomes loose between the two calls of one page, and falls on that page, goes with it; the run says so and stops there. A bound in the backend is a step of its own.

    *Note, 2027-01-01:* the gap is closed (s76). `home_forget` takes `files`, a list of at most 2000 row keys, and removes no other file. The run sends the confirmed files and no longer lists each page before it writes it. Against a backend without `files` it removes nothing.
23. The job says no more than that it runs. During the read part `done` counts the files that waited at its start and are `current` in `home_list` now, and at the end of each job those that it could not read. `total` is `documents` plus `code_files` of a dry run of `home_ingest`, and `null` when that did not look at the whole map. A count that fails keeps the last number.

---

### Task 1: The settings and the walk

**Files:** `src/map/{settings,walk,open,diff,report,choose}.rs`, tests in each.

**Produces:**

```rust
// Settings
pub mapped: Option<Vec<String>>,   // None: the map of today
pub not_mapped: Vec<String>,
/// What the lists mapped and not_mapped say of a folder. Always `On` without `mapped`.
pub(crate) enum Place { On, Way, Off }
impl Settings { pub(crate) fn place(&self, rel: &str) -> Place; }
```

- [ ] `mapped:` and `not_mapped:` parse with the escapes and refusals of `private`. `not_mapped` without `mapped` is refused. `mapped` with no value is refused, `mapped: []` is valid.
- [ ] `verdict` gives `Private` for a folder that is `Off`, so that walk, gate, comparison and removal treat it as one that leaves no trace. A `Way` folder is an open one that shows only what goes further down, as `Folder::way` does for hidden folders today. An entry of `mapped` opens a hidden folder and one on another disk, as an entry of `open` does. Skipped, ignored and `closed` folders stay closed rows.
- [ ] With `mapped`, files directly in the home folder are not recorded.
- [ ] An entry of `mapped` that names no folder maps nothing and does not stop the run. One of `not_mapped` that names nothing, or a link, stops the run when a marked folder above it is there (13 below), and a `not_mapped` folder is known by its identity too, as a private one is. Folders in a letter case or Unicode form that differs are not matched.
- [ ] A row of the stored map that is `Off` now is taken off as one of a private folder is today, with what was read of it. Unlike a private one, it counts for the large-removal stop: one misspelled entry of `mapped` would otherwise remove all that was read. On the command line `--allow-large-removal` accepts it, and on the page the confirmed question does.
- [ ] `report.rs` names the two lists by their counts. `choose` refuses an `Off` place as it refuses a private one.
- [ ] Tests, beside one for each line above: `a_folder_without_a_mark_is_in_no_request` over the in-memory backend, searching every recorded call for the name and for a name inside it. `a_mark_deep_down_sends_only_the_way`. `a_file_of_a_folder_that_lost_its_mark_is_withheld` at the gate. `a_file_without_mapped_gives_the_walk_of_before`.

### Task 2: The page

**Files:** `web/folders.html`, `web/folders.css`, `web/folders.js`, `web/folders-model.js`, `web/tests/folders.test.cjs`, a link in `web/index.html`, a line in `.github/workflows/ci.yml`.

- [ ] `folders-model.js` is pure: `effective(marks, place, hidden)` gives `{map, embed, own}`, and `setMark(marks, place, kind, on)` gives new marks with no entry that says what the place above says already, and with the entries below the place taken out. Embed on marks Map. Map off takes Embed off.
- [ ] The tree loads a folder when it is opened. Two checkboxes for each row, with a name for a screen reader. Rows with a lock have a word and no checkbox. Names are set with `textContent` only.
- [ ] After a change the page asks for a plan, at most once in 400 ms, and drops an answer that is older than the last change. The line "To do" is built from the plan. Ingest is off while a plan is missing, and when there is nothing to do.
- [ ] With something to remove, the button opens a question in the page (no `confirm()`), with the number of files and "This is permanent. Only a backup brings it back." `gone` files have a checkbox of their own there, which is off.
- [ ] While a run goes, the page asks every second, shows part, count and failures, and the marks are locked. A page that is opened during a run shows it.
- [ ] `PLAN_OLD` makes a new plan and says so. Other refusals show their text. A 401 says to open the link again.
- [ ] Large, legible type, works in dark as the viewer does, works with the keyboard alone.
- [ ] Node tests with a fake server for all of the above.

### Task 3: The run and the routes

**Files:** `src/folders/{mod,marks,plan,run}.rs` (new), `src/server.rs`, `src/main.rs`, and what of `src/map/mod.rs` must be shared.

- [ ] `marks.rs` reads the settings file and the choices into `Marks`, and writes the two lists back: the other lines of the file stay byte for byte, the former file is kept as `map.yaml.before`, mode 0600, replaced by rename. A file that it cannot change without doubt is refused with a text that says what to do.
- [ ] Key folders are refused on the server too, by name and by identity: `.ssh`, `.gnupg`, `.aws`, `.kube`, `.password-store`, `.local/share/keyrings`, `.mozilla`, `.config/hades`, `.claude`, and every folder above them as an Embed mark that would reach them. `.claude/plans` and `.claude/projects/<name>/memory` may be marked.
- [ ] `plan.rs` walks with the new marks in memory, compares with the stored map, and counts. It writes nothing and sends no name of a folder that is not marked.
- [ ] `run.rs` holds at most one run. Parts in the order of the design. What `map` prints goes through the same report functions into `notes` and `summary`. A document with links stays and is counted in `kept_for_links`.
- [ ] The walk runs off the async threads. A run goes on when the page is closed. A signal ends it between two requests.
- [ ] `serve --no-folders` leaves the routes and the page out.
- [ ] Tests with the in-memory backend and a made-up home, one for each line of "Checks" in the design, and the guard tests of `server.rs` over the five routes.

### Task 4: The whole, and the guide

- [ ] A test with the real binary and the stand-in of `tests/support`: mark, plan, ingest, take off, over HTTP. A browser run by hand over a made-up home.
- [ ] `docs/frontend-workspace.md`: a section "Choose your folders on the page", before the commands. The sentence "The page reads and never writes" is corrected. CHANGELOG under `[Unreleased]`, `Added`.
- [ ] All gates.

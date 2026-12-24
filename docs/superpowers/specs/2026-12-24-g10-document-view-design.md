# Design: the document view, with highlights as proposals (g10)

A document opens inside a workspace in the browser front end. The person reads its stored text, which is the same text the agent reads. Either of them marks a passage with one of a small set of kinds. A mark that says something about the graph is a staged proposal. It reaches the graph only when the person commits it, on the page, while reading.

In this document "the person" is the user who owns the database. "The agent" is a program that works for that person, such as Claude Code. "Stored text" is the text that ingest extracted from a file and keeps on the document's row.

## 1. What this is for, and why now

The 2026-12-18 sketch lists this as the third piece of the workspace: "Document view with highlights stored as staged proposals." Its rule is: "Highlights are proposals. They sit in staging until accepted, so the read itself is the review and nothing reaches the graph unseen."

No screen does this today. The graph page shows one node's text at a time. The reading desk shows a whole document with highlights, but it reads its own copy of a file and not the ingested one. After g7 and g9 no front end can use it in a user's database.

It comes now because its three foundations are drafted. g8 gives the workspace, the highlight entry, the proposal and the commit. g9 puts the front end on the user's machine and pairs it with Claude Code. g13 fills the user's database from the home folder and gives each file a key that survives a move.

The three designs are drafts. On 2026-12-24 the owner picked some of their choices, and those picks are in the list below. Two are still open. One is when the tunnel viewer goes (g9-tunnel-retire). This design is written as if g9's recommendation holds, and each part that depends on it is marked. The other is whether ArangoDB also holds an agent back (g8-agent-wall). This design holds under either answer.

Already decided, and not reopened here:

- The agent proposes and Todd commits (2026-12-18).
- One set of operations serves the person and the agent. The person's view never moves on its own (the sketch).
- No sync and no kept versions. A reading is stamped with the file's content hash, so drift is visible (hub choice c-my17ksnu).
- HADES is the library and MCP is its catalog. Nothing here directs the agent (2026-12-19).
- A browser front end. The credential never sits in the page (g9 draft).
- Highlight colors stand for labels from a versioned palette. A text label shows with every color (2026-10-17, `docs/frontend-workspace.md:138`).
- A missing or ambiguous anchor stays visible. It is never moved silently (2026-10-17, `docs/frontend-workspace.md:174`).
- Workspace data lives in the user's one database (hub choice c-my1xvbgf, 2026-12-24).
- A chosen file is uploaded, and the backend keeps one copy of it (hub choice c-my1xvbey, 2026-12-24).
- Only the Claude Code sessions the person picks in the front end are told what is open (g9-paired-sessions, picked 2026-12-24).

## 2. Goals, non-goals, anti-goals

**Goals**

- Any ingested document opens in a workspace: its text, its figures, its outline and its place in the graph.
- The person and the agent read the same stored text. A highlight by either lands on the same words.
- A highlight survives a reload, a moved file and a re-ingest. When its words are gone, the person is told.
- A fixed palette of kinds. Each kind has one meaning and one outcome at commit.
- An agent's highlight shows on the open page within seconds, and the view does not move.
- Every mark an agent makes shows both names: the agent, and the user it acts for.
- The person commits, edits or declines a staged highlight without leaving the document.
- A paired Claude Code session is told which document is open and what is selected, as facts.

**Non-goals**

- The graph view and moving through the graph (g11).
- Saving a workspace as a node, and placing new files (g12).
- Code files in this view. See "Calls of mine", number 11.
- Typeset equations, table grids, video and audio. Text is shown as stored.
- Highlights made on the original PDF page. The original is there to compare with.
- A box drawn inside a figure. A figure is marked whole.
- Correcting extracted text by hand, which the reading desk allows.
- A palette the user can extend. See "Calls of mine", number 3.
- Editing a file, sync between machines, and versions of files.
- Converting old reading sessions, or touching `Conveyance_KG`.

**Anti-goals**

- A highlight that moves to other words without the person seeing it.
- A highlight that writes to the graph without a commit.
- An agent's mark that scrolls or changes the person's view.
- An agent's mark that looks like the person's own.
- Text on the page that differs from the text the agent reads.
- Words from HADES that tell the agent what to do.
- A way for the agent's credential to commit through the page.
- A file's bytes or a credential reaching anything but the user's own browser and the backend.

## 3. What exists today

Viewer files are under `crates/hades-frontend/`. Other short names are under `crates/hades-core/src/`.

**The front end.**

- `hades-viewer` is an axum server. Its pages are static files compiled into the binary (`src/server.rs:302-314`, `src/reading.rs:81-143`). They are plain JavaScript with no framework and no build step.
- Its libraries are vendored and pinned: sigma and graphology for the graph, PDF.js 5.4.296 for PDF pages (`web/vendor/PROVENANCE.md`).
- The graph page shows one node's stored text as literal text (`web/workspace.js:56`). It shows a code file by joining its chunks (`src/assemble.rs:245`, `web/viewer.js:849`).
- Its tray holds six references in one tab's memory (`docs/frontend-workspace.md:56-58`).

**The reading desk** (`/reading`) is the nearest thing to this design.

- It reads its own archive, not the ingested document. An upload is kept as base64 in `hades_reading_sources`, up to 8 MiB, keyed by its SHA-256 (`reading/mod.rs:118-142`). Extraction adds a block list, `docling-blocks-v1`, up to 4 MiB, and never replaces it (`reading/mod.rs:193-199`, `:207-222`). None of it is embedded or searchable (`reading/mod.rs:139`).
- A session covers one source and has four stages: bound, read, connect, outline (`reading/model.rs:70`, `:571`). It takes no highlight until the person has written what the source IS and IS NOT (`reading/model.rs:369`).
- An anchor is the source hash, a block id, the exact words, and up to 500 bytes before and after (`reading/model.rs:11-26`, `:389-391`). The backend accepts a highlight only when prefix, words and suffix occur exactly once in the block (`reading/mod.rs:403-411`).
- A palette exists. It is `reading/v1` with the labels `node`, `is`, `is_not` and `question` (`reading/model.rs:229-233`). The page shows them as New node, IS, Explicit IS NOT and Question (`web/reading.html:6`). The backend sends the palette to the page (`reading/mod.rs:113`).
- A highlight writes nothing to the graph. A proposal is a separate thing that must cite a live highlight (`reading/model.rs:246`). Accepting one writes a note node and a basis edge, or one relation edge, into the session's own graph (`reading/model.rs:533-549`).
- The page polls every three seconds (`web/reading.js:372`). It captures a selection with 100 characters of context on each side (`web/reading.js:270-289`), and it reveals an anchor only on a unique match (`web/reading.js:293`).
- Chat ran through Codex (`docs/codex-reading.md`). The g9 draft removes it.

**What ingest stores for a document.**

| Stored | Where | Reference |
| --- | --- | --- |
| The whole extracted text, `full_text`. For PDF and Office files it is the converter's Markdown | The `documents` row | `pipeline/orchestrator.rs:734-745`, `crates/hades-extractor/src/service.rs:951` |
| The SHA-256 of the file's bytes, `content_hash`, and `source_path` | The `documents` row | `crates/hades-cli/src/commands/ingest.rs:890-903` |
| Passages: `text`, `chunk_index`, and `start_char` and `end_char`, which are byte offsets into `full_text` | `chunks` | `pipeline/orchestrator.rs:1109-1117`, `chunking/mod.rs:26-32` |
| Figures: `page_no`, `bbox`, `caption`, `ocr_text`, a class, `image_sha256`, and the key of the passage the figure sits in | `figures` | `figures.rs:245-303` |
| The picture itself | Not stored. `db_figure` reads it again from the source file | `figures.rs:1-9` |
| A block list with headings, table grids and a page for each block | Not stored. Only the reading desk asks the extractor for it | `persephone/extraction.rs:538`, `reading/mod.rs:177` |
| The original file | Not in the database. It sits at `source_path` on the backend | `ingest.rs:893` |

Each picture leaves an `<!-- image -->` mark in `full_text`, and the extractor reports the mark's byte offset (`crates/hades-extractor/src/mapping.rs:45`, `proto/persephone/extraction/extraction.proto:165-173`). Ingest uses the offset to find the figure's passage and then drops it (`figures.rs:290`).

A code file's row holds no text (`crates/hades-cli/src/commands/codebase_ingest.rs:1831-1857`). Its text is in `codebase_chunks`, and runs of blank space between chunks are not kept (`code/chunking.rs:60-66`).

**What a re-ingest does.**

- A changed file is read again under the same document key. The `documents` row is replaced. Its chunks, vectors and figures are deleted and written again (`pipeline/orchestrator.rs:830-859`).
- Chunk keys and figure keys are positions: `<doc>_chunk_<n>` and `<doc>_fig_<n>` (`db/keys.rs:51`, `:74`). After a re-ingest the same key can hold other words or another picture.
- So three things are stable enough to anchor to: the document key, the content hash, and the words themselves.

**How a document is read over MCP.**

- `db_get` returns `full_text` only when the caller names the field (`dispatch.rs:1809-1811`, `:2132`). A reply over 2 MiB is refused (`crates/hades-cli/src/commands/mcp_server.rs:78`, `:97-101`). No tool reads a text in parts.
- `db_lookup` returns a document's chunks by `parent_key` (`config/schemas/codebase.yaml:68-70`). `figures` has no lookup index. The figures of one document can be reached only by trying the keys `<doc>_fig_0`, `<doc>_fig_1` and so on.
- `db_figure` returns one JPEG for each call, at most 1,024 pixels on its long side (`mcp_server.rs:1599-1617`).
- An authored graph's edges may end at its own nodes, at `documents` or at `codebase_files` (`dispatch.rs:3868`). A figure or a passage cannot be the end of a link.

## 4. Approaches

The question is what the person reads and marks.

- **A. The stored text.** The page shows `full_text`. That is the text that passages, search and the agent already use. A highlight is the marked words plus their byte offsets in that text. The original file is shown beside it to compare. It costs one read tool, two small changes to ingest and schema, and a page. Tables and equations show as stored text, and no page number is known for a passage. **Recommended.**
- **B. Blocks stored at ingest.** Ingest also asks the extractor for the block list the reading desk uses, and stores it for every document. The page shows blocks, with table grids and a page for each block. It costs a second copy of each document's text in the database, up to 4 MiB each. It also makes two position systems. A highlight would sit in a block, while passages, search hits and the agent's text sit in `full_text`, and every anchor would need a map between the two.
- **C. The original first.** The page draws the PDF and the person marks its text layer, as the desk's Original view does. That text exists only in a browser. The backend cannot check it (`docs/guided-reading.md:139-140`), and an agent cannot place a mark in it. Only PDFs have such a view. It ends the rule of one text for both parties.

I recommend A. A search hit, a figure, a passage and a highlight then share one set of positions, and the agent's mark and the person's mark are checked the same way. The reading desk made the same choice of a converted text for reading with the original beside it (`docs/guided-reading.md:123-127`). B's page numbers can be added later as a display aid without moving one anchor.

## 5. The design

### 5.1 The screen

The view is its own page of the front end, `/doc`, with the workspace and the document in the address.

```
top     database | workspace (a picker) | paired session, or "not paired"

left    IN THIS WORKSPACE   the documents it holds, the open one marked
        OUTLINE             the headings of the open document
        FIGURES             each figure: number, page, caption

middle  title | path below the home folder | read on 2026-12-20 | hash 9f2c41d0
        [Text] [Original] [Side by side]
        a notice line, only when there is drift
        the stored text, with figures in place and highlights painted
        palette bar, fixed at the foot: Mark  Question  New  Matches  Conflicts

right   STAGED              one card for each: kind, words, who, what a commit writes
                            [Commit] [Edit] [Decline]
        COMMITTED           a count that opens to a list
        NO LONGER MATCHES   highlights whose words are gone
        IN THE GRAPH        folder, linked notes, linked documents, "open in graph"
```

- A document is reached from a search hit, from the workspace's list, from a link in another document's right column, and from the graph view (g11). A search hit opens at its passage, which is the chunk's `start_char`.
- Opening a document in a workspace adds it there as an item when it is not one yet (g8 `add`).
- Color means kind, and a text label shows with it. A staged highlight has a dashed outline. A committed one is filled.
- A mark by an agent shows both names, such as "reader, for laptop". The person's own marks show the person's name alone.
- The page calls the same g8 operations an agent calls. The only ones it has that an agent lacks are those of g8's commit tier.

### 5.2 What is rendered from stored data, and what is new

| Part of the view | Comes from | New backend work |
| --- | --- | --- |
| Title, dates, hash | The `documents` row, by `db_get` | None |
| Path and file state | `home_files` (g13) | None |
| Text | `full_text` | `db_text`, a read in parts |
| Outline | Markdown heading lines in the text. The page finds them | None. No page number is stored for a heading |
| Jump from a search hit | `chunks.start_char` | None |
| Figures | `figures` rows. Each picture by one `db_figure` call, when it scrolls into view | A lookup index on `figures.parent_key`. The figure's offset in the text, kept on its row |
| Tables and equations | Inside the text, as stored | None |
| The original file | The user's own disk, read by the viewer process | None |
| In the graph | `graph_neighbors` on the document, in the `notes` graph (g8) and the `home_map` graph (g13) | None |
| Highlights and proposals | g8 `workspace.read` | See "Needs from g8" |

The page reaches all of this through fixed routes of the viewer process, as g9 sets out. Each route makes one kind of call: a part of the text, the figure list, one picture, the original, and g8's workspace commands.

**`db_text`.** One new read tool, at agent tier. It takes a document id, a start offset and a size. It returns that part of `full_text`, cut on a character boundary, with the total size, the next offset and the document's `content_hash`. One part fits the 2 MiB reply limit. It serves the page and any agent alike. It is also the catalog's first route to the whole text of a long document.

**Two small changes to ingest and schema.** Ingest keeps `text_offset` on each figure row. It holds the number already (`figures.rs:290`). The schema file a user's database gets declares `lookup_fields: [parent_key]` on `figures`. A figure row written before the change has no offset, and its figure is drawn after its passage.

**The page shows the stored text character for character.** Headings, lists and code blocks get a style. No character is added and none is dropped. So a position on the page is a position in the stored text. The `<!-- image -->` mark stays in the text, and its figure is drawn at that place.

**Figure pictures.** `db_figure` opens the backend's copy of the chosen file, which g13 keeps in the user's own folder there. A refusal shows on the page as the caption, the page number and the refusal's reason. One reason is `changed`, which is drift made visible once more.

**The original comes from the user's own disk.** The front end runs where the file lives. The viewer process finds the file from the home folder it maps and the file's `path` in the map (g13). It serves the file to the page only when all of these hold: the path is relative, it has no `..`, it resolves inside the home folder, and the file's SHA-256 equals the document's `content_hash`. A PDF is drawn with the vendored PDF.js. An image is shown as it is. Any other format gets one line with its path. When the hash differs, the pane says the file has changed on this machine since it was read. No file bytes cross the network for this.

This settles what g9 left to g10. The text reaches the page in parts through `db_text`. The original never crosses the network. The page starts no extraction, because a document arrives through g13's choice and ingest.

### 5.3 A highlight

A highlight is a g8 workspace entry of kind `highlight`. This design fixes what it holds.

| Field | Holds |
| --- | --- |
| `target` | `documents/<key>`. For a figure, `figures/<key>` |
| `start`, `end` | Byte offsets in the stored text when it was marked. The same unit as `chunks.start_char` |
| `exact` | The marked words, at most 12,000 bytes, which is the reading desk's limit |
| `prefix`, `suffix` | Up to 500 bytes on each side, cut by the backend from the stored text |
| `content_hash` | The document's `content_hash` when it was marked |
| `image_sha256` | For a figure only: the figure row's value when it was marked |
| `label` | A kind from the palette, with the palette's version |
| `note` | Optional words from whoever made it |
| Who and when | The credential's name, its role and the time. For an agent, two names: the agent's entry and the user it acts for |

Rules when a highlight is added:

- The caller sends the target, the words, and either a start offset or the words around them. The page sends an offset. An agent can send words alone.
- The backend finds the words in the stored text. With an offset, the text at that offset must equal the words. Without one, prefix, words and suffix together must occur exactly once. None, or more than one, is refused, and the refusal gives the count. This is the reading desk's rule (`reading/mod.rs:409-410`).
- The backend writes the offsets, the context and the content hash itself. A caller cannot supply the stamp.
- The backend writes who made it from the credential. A caller cannot supply a name.
- A highlight stays inside one document. It may cross passages.

The document key holds across a move or a rename. Under g13 it is the file's map key, which has no path in it.

### 5.4 When the file changes

There are two kinds of drift, and each one is shown.

**The file changed and was not read again.** The map says `drifted` (g13). The stored text is still the old text, and every highlight still fits it. The view shows one notice: "This file changed on this machine after it was read on 2026-12-20. This is the text as it was read."

**The file was read again.** The row now holds new text and a new hash. The old text is gone. For each highlight on the open document, the backend checks the anchor against the text as it is now and reports one of three results.

| Result | Test | What the person sees |
| --- | --- | --- |
| In place | The words are at the stored offsets | The highlight, as before. If the content hash differs from the stamp, a small mark that says the file changed since this was marked |
| Found elsewhere | Not at the offsets. Prefix, words and suffix occur exactly once | The highlight at the new place, with the same mark. One click confirms the new place. That writes new offsets and a new stamp, as a recorded change |
| No longer matches | Anything else: gone, changed, or more than one match | Nothing is painted. The right column lists it under NO LONGER MATCHES, with its stored words, its kind, who made it and when. The person can remove it, or attach it again by selecting new words |

- A read never rewrites a stored anchor. Only the confirm step and the attach-again step change one, and each is an event in the workspace history.
- The same test covers a new extraction that changes the text of a file whose bytes did not change.
- A highlight keeps its own copy of the marked words. So a highlight that no longer matches still shows what was marked.
- A figure highlight is found again by `image_sha256` among the document's figures. With no match it goes in the same list.
- A committed note keeps the words and the hash it was made from, copied onto its row (g8, part 6). It does not change when its highlight drifts. The right column then says the note was made from text this file no longer has.
- After a reset or a move to a new machine, g13 matches files to the stored map by path and then by hash. The document keeps its key, so its highlights stay attached.

### 5.5 The palette (depends on g10-palette)

The sketch says colors "encode meaning for both parties, for example matches an existing node, new concept, or conflicts with the graph". The recommended palette uses those words. It is named `workspace/v1`.

| Kind | Shown as | Means | Carries a draft | A commit writes |
| --- | --- | --- | --- | --- |
| `mark` | Mark, yellow | Worth coming back to. It says nothing about the graph | No | Nothing |
| `question` | Question, purple | Something to ask or to check | No | Nothing. It stays in the workspace, where the other party sees it |
| `new` | New, blue | An idea the graph does not hold yet | A node | One note node in the `notes` graph, and one edge from it to the document with the relation `found_in` |
| `matches` | Matches, green | The passage is about a node the graph holds | An edge | One edge from the document to that node, with the relation `matches` |
| `conflicts` | Conflicts, red | The passage disagrees with a node the graph holds | An edge | One edge from the document to that node, with the relation `conflicts_with` |

- Each draft is a g8 draft with g8's fields. Its `evidence` is the highlight. A note's `text` starts as the marked words, and its `label` as their first words. `is` and `is_not` are open fields on the draft, as in g8.
- `matches` and `conflicts` need a target. On the page the person picks one from the open workspace's items, or from a search on the marked words. A target is an authored node, another document or a code file. Those are the ends an authored graph admits (`dispatch.rs:3868`).
- The palette is one constant beside g8's operations, as `reading/v1` is a constant today. The backend serves it, so the page and an agent read the same kinds and meanings. Its text states what each kind means and what a commit of it writes.
- A highlight records the palette version it was made with.
- Changing a highlight's kind is a g8 `change`. When the highlight carries a pending proposal, its draft is replaced to fit the new kind.
- g10 adds no collection and no relation to a schema file. So it adds nothing to set up for a user, whichever way g8-agent-wall goes.

### 5.6 Highlights as proposals

The rule is the sketch's: "They sit in staging until accepted." In g8's terms it works out like this.

1. A highlight is a workspace entry first. A workspace is scratch (g8). Nothing in it is in the graph.
2. A highlight of kind `new`, `matches` or `conflicts` carries one pending proposal, made in the same call. That is what "a highlight is a proposal" means here: one entry and one proposal, each naming the other.
3. Either party can also propose from a highlight that is already there, with g8's `propose`. Its card then hangs on that highlight. This is how an agent answers a document the person marked first.
4. All of this holds for the person and the agent alike. The person's own highlight is staged too. The person may commit, but a mark made while reading is not yet a decision, and throwing a workspace away must leave the graph as it was.
5. Commit is the person's act. The page can make it because the front end holds the person's credential. It commits one staged highlight, or all of the person's own staged highlights on this document. The second is a loop of single commits. One that fails stays staged and says why. An agent's highlights are committed one at a time.
6. A commit is g8's commit. It checks the draft, writes the rows in one transaction, copies the evidence onto them, and stamps who proposed and who committed. When an agent proposed, the stamp holds the agent's name and the user it acts for. For a highlight the commit also checks the anchor again. A highlight that no longer matches is refused, with that reason.
7. Decline closes the proposal. The highlight stays as a declined mark. It is not painted, and the right column lists it. Retract undoes a commit, and the highlight goes back to a plain mark.
8. `mark` and `question` never reach the graph. Either party can change one to another kind later. That stages it.
9. Either party may edit a staged draft (g8 `revise`). A commit names the revision the person saw. An edit made in between makes the commit stale, and the card loads again.

**What holds an agent back.** HADES decides what an agent may do, through the agent's own client entry and its tier. That entry names the user the agent acts for. It holds the workspace tier and not the commit tier, so HADES refuses an agent's commit, decline, retract and delete before any write. Whether ArangoDB also refuses an agent's graph write is settled in g8 (g8-agent-wall). Nothing in this design leans on that. Under either answer, every highlight and proposal an agent makes records two names: the agent, and the user it acts for. The page shows both, and a committed row keeps both.

### 5.7 Review while reading

**What the agent is told.** g9's hook packet takes these lines from g10. They are present only while a document is open. They go only to the sessions the person picked in the front end (g9).

```
workspace: ws_41 "Attention papers"
document: documents/7c1e09 "Lost in the Middle", content hash 9f2c41d0, stored text 48,211 bytes
selection: bytes 11,818 to 12,102
selection_text: "the quoted passage, as a JSON string"
highlight in focus: e_17, kind matches, staged, added by reader for laptop
highlights on this document: 3 staged, 4 committed, 1 declined, 1 no longer matches
```

- Every line is a fact about the front end. None names a tool or an action.
- A new selection, a highlight in focus, another document and a changed count each change the packet. Scrolling does not.
- The selection is cut and quoted as g9 sets out. The fixed words pass the directive phrase test (`crates/hades-cli/src/commands/mcp_protocol_tests.rs:349`).
- g9's sample packet gives the selection as a block id and the document's hash as `source sha256`. The stored text has no blocks. So the selection line gives bytes of the stored text, and the document line gives the content hash.

**What the agent can read.** Everything, by id, through MCP with its own credential: the text (`db_text`), the passages and figures, the workspace's entries and proposals (g8 `state` and `proposals`), the palette, and the graph. A decline reason the person typed is on the proposal.

**What the agent can write.** The g8 workspace operations: a highlight with or without a draft, a pin, a note, and a revision of a pending draft. HADES records each one as that agent, acting for its user.

**How it shows up.** g9's `PostToolUse` hook tells the viewer process that the session called a HADES tool. The viewer reads the open workspace again, and the page paints what is new. With no hook, the page's own poll finds it within three seconds.

**The view does not move.** New marks are painted where they belong. The page does not scroll, open a card or change the selection. The right column shows a count, such as "3 new from reader". Next and Previous step through them in document order. A pin from the agent waits in the right column until the person opens it.

**Deciding in place.** A staged highlight's card sits in the right column beside the text. It shows the kind, the words, who proposed it and for whom, the rationale when the draft is inferred, and the exact rows a commit would write. Commit, Edit and Decline are on the card, and each has a key. Decline takes an optional reason. After a decision the page stays where it is. A proposal that hangs on no highlight of the open document stays in g9's "Waiting for review" list.

### 5.8 What becomes of the reading desk

| Part of the desk | In g10 |
| --- | --- |
| Page code: capturing a selection with its context, the unique-match rule, the three-second poll, retry of an interrupted write, PDF.js | Reused in the new page |
| Text labels with colors, and a versioned palette served by the backend | Reused |
| The source archive: an upload kept as base64 in the database | Replaced. A document arrives through the map and ingest (g13) |
| The block list as the reading text | Replaced by the stored text |
| One session for each source, with a graph of its own | Replaced by the workspace and the `notes` graph (g8) |
| The four stages and the Bound gate | Dropped (depends on g10-bound-step) |
| The `reading/v1` labels | Replaced by `workspace/v1` (depends on g10-palette) |
| Correcting a passage by hand, and the outline export | Not carried over |
| The `hades_reading_` collections and the `reading.*` commands in core | Left alone. No database is changed and nothing is converted |
| The desk's web files, and the `reading_context` and `reading_propose` tools | Removed in the last build step, once the new view passes its checks (depends on g9-tunnel-retire) |

An old session's anchors point at a source hash and block ids. They do not fit the stored text, so old sessions are not converted. No user's database holds one (g8, part 8).

With `read-first`, g9 stops serving the `/reading` page and leaves its web files in the tree for g10 to reuse or delete. g10's last step deletes what it did not reuse, and the two tools. With `retire-last`, the tunnel viewer keeps the desk until that step and goes with it. With `desk-in-g9`, g9 would first move the desk onto MCP, and g10 would then replace those screens.

### 5.9 Documents

- `docs/frontend-workspace.md`: the document view, and the palette.
- `docs/guided-reading.md`: one line at the top that says the document view replaced the desk.
- `docs/model-operation-vocabulary.md`: `db_text`, and the figures row of the coverage table.
- `docs/mcp-deployment.md`: `db_text` in the tool list.
- `CHANGELOG.md`.

## Needs from g8

The g8 draft leaves the palette, the anchor's text and the link between a highlight and a proposal to this design. These are the changes g8's operations and data need for it. None of them depends on how g8-agent-wall is settled. They are built in g10 step 2, inside g8's module, unless g8's plan takes them first.

1. **Anchor fields.** g8 says the anchor follows the reading desk's `Anchor`. That one points at `hades_reading_sources` by source hash and block id, and an ingested document has neither. A highlight entry needs the fields in 5.3: `target`, `start`, `end`, `exact`, `prefix`, `suffix`, `content_hash`, and `image_sha256` for a figure.
2. **`add` checks a highlight.** It finds the words in `full_text`, refuses none or several, and writes the offsets, the context and `content_hash` itself, in the same transaction as the entry. The call reads `documents` and writes only workspace collections.
3. **The palette.** `add` and `change` accept only a `label` that is in `workspace/v1`, and store the version. One read operation returns the palette: each kind, its meaning, and what a commit of it writes.
4. **A highlight and its draft in one call.** `add` takes an optional `draft`. It writes the entry and a pending proposal together, and each row names the other. `state` returns the pair.
5. **`change` can attach a highlight again.** It takes new words, or a confirmed new place, and writes a new stamp as an event. In the draft, `change` covers the label, the note and the seen flag.
6. **A checked read of one document's highlights.** `state` takes a `target`. For that document it returns each highlight with the result in 5.4, the new offsets when found elsewhere, and whether the content hash differs from the stamp.
7. **Commit checks the anchor.** A commit whose evidence is a highlight that no longer matches is refused, with that reason.
8. **Removing a staged highlight.** `remove` of a highlight with a pending proposal closes that proposal in the same transaction, with a status that says its proposer withdrew it. An agent cannot decline, so without this it cannot take back its own staged mark.
9. **Both names on a read.** `state` and `proposals` return who made each entry and each proposal. For an agent that is two names: the agent's entry and the user it acts for. The page shows both.

## 6. Decisions for Todd

### The palette

The sketch asked what the highlight color vocabulary is. Two answers exist: the sketch's examples say how a passage relates to the graph, and the reading desk ships four labels built around a note's boundaries. The kinds set what a commit writes, so a builder cannot choose them.

```decision g10-palette
question: Which set of highlight kinds does a person or an agent pick from while reading?
options:
- graph-relation: Mark, Question, New, Matches, Conflicts. Each kind says how the passage relates to the graph, in the sketch's words. New commits a note node, and Matches and Conflicts commit an edge to a node the graph holds. It costs a target picker for those two kinds.
- reading-v1: New node, IS, IS NOT, Question, as the reading desk has today. Nothing new to learn. No kind links a passage to an existing node, so a link is a second step, and IS and IS NOT need a note to attach to.
- content-kind: Claim, Definition, Question, Link. Each kind says what the passage is. Claim and Definition commit a typed note node, and Link commits an edge. It does not show whether the graph already holds the idea, and notes need a type field.
recommend: graph-relation
about: s24
```

With `graph-relation` the design stands as written. With `reading-v1`:

- The table in 5.5 becomes New node, IS, IS NOT and Question. New node commits a note node. IS and IS NOT fill the `is` and `is_not` fields of a note the person picks, and write nothing alone.
- No kind makes an edge. A link to an existing node is made with g8's `propose`, and the target picker moves there.
- Need 4 changes: an IS or IS NOT highlight attaches to another highlight's proposal.

With `content-kind`:

- The table in 5.5 becomes Claim, Definition, Question and Link. Claim and Definition commit a note node with a type. Link commits an edge with a relation the person names.
- g8's node draft gains a `type` field. That is one more need from g8.
- The page cannot show at a glance what is new to the graph and what is already in it.

### The Bound step

Today the reading desk takes no highlight until the person has written what the source IS and IS NOT. Guided reading shipped that way in October (`docs/guided-reading.md:66`). The sketch describes reading with no stages, and a pass where the agent marks a document before the person has read it, so both cannot hold.

```decision g10-bound-step
question: Must a person write what a document IS and IS NOT before anyone can highlight it?
options:
- no-gate: No stages. Either party highlights as soon as a document is open. IS and IS NOT stay as fields on each note, and what the source is can be written as a note on the document at any time. It gives up the forced first step.
- bound-first: A document takes no highlight in a workspace until the person has saved its IS and IS NOT there. It keeps the desk's method. It costs a gate in the backend and a panel on the page, and the agent cannot mark a document the person has not bounded.
recommend: no-gate
about: s24
```

With `no-gate` the design stands as written. With `bound-first`:

- 5.1 gains a Bound panel above the text.
- 5.3 gains a rule: `add` of a highlight is refused until the workspace holds a boundary note on that document, written with the person's credential. That is one more need from g8.
- 5.7 changes: the agent's first pass waits for the person.
- Build step 2 grows by the gate and the panel.

## 7. Calls of mine

The owner has not ruled on these. Each can be changed before a plan is written.

1. **The person's own highlight is staged, not committed at once.** The sketch says highlights sit in staging until accepted. One action commits all of the person's own.
2. **The person reads the stored text, not the original** (approach A).
3. **The palette is fixed. Nobody extends it in this build.** The sketch asked who can. A label is a string with a palette version, so kinds made by the user can come later without changing a stored row.
4. **`mark` and `question` write nothing at commit.** A question for the graph to keep is a `new` note.
5. **The relation names are `found_in`, `matches` and `conflicts_with`.** They are values on edges in the `notes` graph. No schema file changes, and nothing is trained on them (g8 non-goal).
6. **Offsets are bytes of the stored text.** That is the unit chunks use, so a search hit and a highlight line up.
7. **The backend finds the words and writes the stamp.** An agent can then mark a passage it knows only as words.
8. **A read never moves an anchor.** A found-elsewhere highlight waits for the person's click.
9. **The original comes from the user's own disk, checked by hash.** It needs no backend work. Serving it from the backend's copy would need a new read in parts, since an original can be far larger than one reply.
10. **Highlights are made on the text only.** Anchors in the PDF's text layer are not carried over. An agent cannot see that layer and the backend cannot check it.
11. **Code files are not in the first build.** A code file has no single stored text, since blank runs between its chunks are dropped. The graph page still shows code. The anchor fields fit code once its stored text is settled.
12. **No Markdown library.** A library adds and drops characters, and positions would stop matching.
13. **A figure is marked whole.** Its link ends at the document, since a figure cannot be the end of a link.
14. **Only the open workspace's highlights are painted.** Committed notes from any workspace show under IN THE GRAPH, because they are in the graph.
15. **`db_text` is a tool for every client,** not a route for the viewer alone. g9 asks for no viewer-only tools.
16. **Scrolling does not change the hook packet.** It would cost tokens on every prompt.
17. **One document is open at a time.** Two side by side can come later.
18. **The reading desk's web files and its two MCP tools go in the last step. Its data and its core commands stay.** No front end can reach the desk in a user's database after g7 and g9. Removing the core module is a later choice.
19. **Tables and equations show as stored text.** The Original pane shows them as printed.
20. **An agent's marks are committed one at a time.** There is no "commit all" for them, so each one is seen.

## 8. Checks

- **Unit tests,** no server:
  - Finding words in a text: once, never, more than once, in text with characters of more than one byte, and with an offset that does not match.
  - The three results of 5.4.
  - Each palette kind gives the draft in 5.5.
  - The page's styling adds and drops no character: the styled text reads back equal to the stored text.
  - The packet's fixed words pass the directive phrase test.
- **Isolated ArangoDB tests,** each in a database made for the test, on the logins-on server s34 added:
  - `db_text` returns a text in parts that join to `full_text`. A text over the reply limit is read whole.
  - A highlight sent as words alone lands on the right offsets. Words that occur twice are refused, with the count.
  - A fixture file is edited and read again. One highlight is in place with the file-changed mark. One is found elsewhere. One no longer matches. No stored anchor has changed.
  - A commit of `new` writes one node and one edge. A commit of `matches` writes one edge. Each row holds the evidence and names who proposed and who committed.
  - A commit of a highlight that no longer matches is refused and writes nothing.
  - The agent's credential adds a highlight with a draft. The entry, the proposal and the event each hold the agent's name and the user it acts for. A request that carries its own name is refused.
  - The agent's commit is refused by the HADES tier check, and no row is written. The same commit with the person's credential writes the row, and its stamp names the agent as proposer, the user it acts for, and the person as committer.
- **Browser test,** run the way the reading desk's is today (`docs/guided-reading.md:257-266`): open a document, highlight, reload, commit, change the file, read it again, and see the three results.
- **On the deployed backend,** with a check user dropped afterwards: the browser steps again over real MCP, with the person's and the agent's credentials.
- **The real user,** last: the owner opens a document of their own with a paired Claude Code session. The agent marks it. The owner commits one highlight and declines one, on the page.

## 9. Proposed build steps

1. **Open a stored document in the front end.** `db_text`, the figure offset, the `figures` lookup field, and the `/doc` page with text, outline, figures, the Original pane and the graph column. No highlights yet.
   Touches: `crates/hades-core/src/dispatch.rs`, `figures.rs`, `pipeline/orchestrator.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, the schema file a user's database gets (`config/schemas/home.yaml` from g13, and `codebase.yaml`), `crates/hades-frontend/src/` and `web/`, `docs/model-operation-vocabulary.md`, `CHANGELOG.md`.
   Needs: g9 step 2.
   Check, in a browser: search for a phrase and open the hit. The page opens at that passage. An outline entry jumps to its heading. Figures show in place. The original PDF opens beside the text. A document with more than 2 MiB of text opens.
2. **Highlights with the palette, and commit on the page.** The nine needs from g8, the palette, the anchor check, the three results, the cards, commit, edit and decline.
   Touches: g8's workspace module under `crates/hades-core/src/`, `dispatch.rs`, `mcp_server.rs`, `crates/hades-frontend/src/` and `web/`, `scripts/test_isolated_database.py`, `docs/frontend-workspace.md`.
   Needs: g8 steps 1 and 2.
   Check, in a browser: mark one passage as New and one as Matches with a target. Reload, and both are there, staged. Commit both, and `graph_neighbors` on the document shows the note and the edge. Edit the file and read it again. A highlight on unchanged words shows the file-changed mark. One whose words were removed is listed under NO LONGER MATCHES.
3. **Review while reading.** The document and selection lines of the hook packet, the refresh on the hook's signal, both names on an agent's mark, the count of new marks with Next and Previous, and keys for the card.
   Touches: `crates/hades-frontend/src/` and `web/`, the packet test.
   Needs: g9 step 3.
   Check, in a browser: pair a Claude Code session, select a passage and send a prompt. The transcript holds the document and selection lines. The agent adds three highlights through MCP. They show within three seconds, each with "reader, for laptop", and the page does not scroll. Commit one, edit and commit one, and decline one with a reason, all from the keyboard. The agent's own commit call is refused.
4. **Deploy g10, and remove what is left of the reading desk's page** (depends on g9-tunnel-retire).
   Touches: the deployment and its runbook, `crates/hades-frontend/web/reading.*` (removed), the two reading tools in `mcp_server.rs`, `docs/guided-reading.md`.
   Check, in a browser: the last item of "Checks" on the laptop. `/reading` answers 404, and `tools/list` no longer names the two reading tools.

## Assumes from other goals

- **g7 (s34 to s36).** Each user has an account, one database and a client entry.
- **g8.** The workspace, its entries and its proposals sit in the user's one database. A commit can be made only with the person's credential. An agent has its own client entry with `agent_of` and holds the workspace tier only. Every write by an agent records the agent and the user it acts for. Whether an agent also gets an ArangoDB account of its own is g8's to settle, and this design is the same under both answers. The `notes` graph, the evidence copied onto committed rows, the request id and revision rules, and history are as drafted. Beyond that, the nine needs above.
- **g9.** The viewer process is the MCP client. It holds the person's entry and serves the page over loopback through fixed routes. Claude Code holds an agent entry. The page posts its view, the hook prints the packet to paired sessions, and `PostToolUse` makes the viewer read again. g9 builds the packet and its "Waiting for review" list. g10 supplies the document and selection lines. The certificate choices do not touch this design.
- **g11.** The graph view, and the wide view of a whole workspace. "Open in graph" in the right column is a link to g11's view with the document as its start. "Add to workspace" from the graph is g8's `add`. g10 builds only the list of the open workspace's documents.
- **g12.** Saving a workspace as a node. A committed row already carries its workspace in its stamp (g8), so g12 can link them. Placement edges made at ingest show under IN THE GRAPH when they exist. A file dropped into a workspace opens in this view once it is ingested.
- **g13.** A document's key is its file's map key. `home_files` gives the path below the home folder and the file state. The viewer process knows the home folder it maps. Documents arrive by choice and ingest, and the backend keeps a copy that `db_figure` can open. `config/schemas/home.yaml` takes the `figures` lookup field. g13 assumes highlights anchor on document and chunk keys. They anchor on document keys only, because a chunk key is a position.
- **g14 (s33).** A backup takes the workspace collections with the database.

## 10. Not verified

- I ran no build, no test, no database and no service. Every claim about the code comes from reading it at main `60b5c6a`.
- The three drafts can still change. I read g8 at `e050cfe`, g9 at `e6f18ad` and g13 at `bffe73e`. The owner's picks of 2026-12-24 reached me as a summary. I did not read them on the hub. The pick on g8-agent-wall was not settled when I wrote this.
- That `chunks.start_char` is an exact offset into `full_text` for a chunk that went through the oversize partition path (`chunking/prechunk.rs`). I read the code and ran nothing.
- What the converter's Markdown looks like for headings in real PDFs. An outline from heading lines may be thin for some files.
- How often picture offsets are known. The extractor reports none for a document whose pictures and marks do not pair up (`crates/hades-extractor/src/mapping.rs:398`).
- Whether applying a schema file adds a lookup index to a `figures` collection that already exists.
- Browser cost: painting several hundred highlights over a text of several megabytes, and turning byte offsets into page positions. Not measured.
- PDF.js drawing a file that the viewer process reads from local disk. Today's route serves bytes from the database (`crates/hades-frontend/src/reading.rs:259-301`).
- The time to hash a large local file on each open.
- That `db_figure` can open the copy g13 keeps. g13 makes the user's folder the attach folder. That is designed and not built.
- Whether g8's commit can hold the anchor check inside its one transaction. The reading desk does the like (`reading/mod.rs:389`).
- The hook behavior. Those facts are g9's, and g9 lists them as not verified.
- `Bastion/graph-methodology.md` is named in CLAUDE.md and is not in this checkout. I could not read what it says about the Bound step.

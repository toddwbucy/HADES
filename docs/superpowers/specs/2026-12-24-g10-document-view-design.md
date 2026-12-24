# Design: the document view, with highlights as proposals (g10)

A document opens inside a workspace in the browser front end. The person reads its stored text, which is the same text the agent reads. Either of them marks a passage with a kind from the workspace's palette. A mark that says something about the graph is a staged proposal. It reaches the graph only when the person commits it, on the page, while reading.

In this document "the person" is the user who owns the database. "The agent" is a program that works for that person, such as Claude Code. "Stored text" is the text that ingest extracted from a file and keeps on the document's row.

## 1. What this is for, and why now

The 2026-12-18 sketch lists this as the third piece of the workspace: "Document view with highlights stored as staged proposals." Its rule is: "Highlights are proposals. They sit in staging until accepted, so the read itself is the review and nothing reaches the graph unseen."

No screen does this today. The graph page shows one node's text at a time. The reading desk shows a whole document with highlights, but it reads its own copy of a file and not the ingested one. After g7 and g9 no front end can use it in a user's database.

It comes now because its three foundations are drafted. g8 gives the workspace, the highlight entry, the proposal and the commit. g9 puts the front end on the user's machine and pairs it with Claude Code. g13 fills the user's database from the home folder and gives each file a key that survives a move.

The three designs are drafts. On 2026-12-24 the owner picked every choice they raised, and both choices this design raised. Those picks are in the list below.

Already decided, and not reopened here:

- The agent proposes and Todd commits (2026-12-18).
- One set of operations serves the person and the agent. The person's view never moves on its own (the sketch).
- No sync and no kept versions. A reading is stamped with the file's content hash, so drift is visible (hub choice c-my17ksnu).
- HADES is the library and MCP is its catalog. Nothing here directs the agent (2026-12-19).
- A browser front end. The credential never sits in the page (g9 draft).
- Highlight colors stand for labels from a versioned palette. A text label shows with every color (2026-10-17, `docs/frontend-workspace.md:138`).
- A missing or ambiguous anchor stays visible. It is never moved silently (2026-10-17, `docs/frontend-workspace.md:174`).
- Workspace data lives in the user's one database (hub choice c-my1xvbgf, 2026-12-24).
- Each user has a second ArangoDB account that only agents use. It reads the graph and writes the workspace collections, and ArangoDB refuses its writes to the graph. The HADES tier check is the first wall and that account is the second (hub choice c-my1xvbgf-2, `agent-account`, 2026-12-24).
- A chosen file is uploaded, and the backend keeps one copy of it (hub choice c-my1xvbey, 2026-12-24).
- Only the Claude Code sessions the person picks in the front end are told what is open (g9-paired-sessions, 2026-12-24).
- The tunnel viewer goes once search and the graph work over MCP. The reading desk goes with it until this view lands (g9-tunnel-retire, `read-first`, 2026-12-24).
- A palette is data. Three palettes are built, and each workspace uses one (g10-palette, 2026-12-24, section 6).
- Nothing has to be written before a document can be highlighted (g10-bound-step, `no-gate`, 2026-12-24).

## 2. Goals, non-goals, anti-goals

**Goals**

- Any ingested document opens in a workspace: its text, its figures, its outline and its place in the graph.
- The person and the agent read the same stored text. A highlight by either lands on the same words.
- A highlight survives a reload, a moved file and a re-ingest. When its words are gone, the person is told.
- Three palettes of kinds, held as data. Each workspace uses one. Each kind has one meaning and one effect at commit.
- A fourth palette can be added with no code change.
- An agent's highlight shows on the open page within seconds, and the view does not move.
- Every mark an agent makes shows both names: the agent, and the user it acts for.
- The person commits, edits or declines a staged highlight without leaving the document.
- A paired Claude Code session is told which document is open and what is selected, as facts.
- One workspace panel serves the document page and the graph page.

**Non-goals**

- The graph view and moving through the graph (g11).
- Saving a workspace as a node, and placing new files (g12).
- Code files in this view. See "Calls of mine".
- Typeset equations, table grids, video and audio. Text is shown as stored.
- Highlights made on the original PDF page. The original is there to compare with.
- A box drawn inside a figure. A figure is marked whole.
- Correcting extracted text by hand, which the reading desk allows.
- A screen for making or editing a palette. A palette is a file that is applied.
- Two palettes offered on one page. The owner chose against it.
- Editing a file, sync between machines, and versions of files.
- Converting old reading sessions, or touching `Conveyance_KG`.

**Anti-goals**

- A highlight that moves to other words without the person seeing it.
- A highlight that writes to the graph without a commit.
- An agent's mark that scrolls or changes the person's view.
- An agent's mark that looks like the person's own.
- A change of palette that rewrites or hides a highlight that was already made.
- An agent, or the page, changing what a kind commits.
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

**Schema as data.**

- Each database keeps its edge definitions and named graphs as rows of `hades_schema`. A row says what it is in `schema_type` (`graph/runtime_schema.rs:217`). The loader skips a row of a type it does not know (`graph/runtime_schema.rs:238`).
- `hades schema apply` writes those rows from a YAML file. It is for a new database. It refuses one that is in use unless `--force` is given (`crates/hades-cli/src/commands/schema.rs:22-37`).
- An authored edge keeps the fields its caller sends (`dispatch.rs:336-342`, `:3951-3956`). So a relation is a value on the row, and a new relation needs no schema change.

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
top     database | workspace (a picker) | palette: graph-relation v1 | paired session, or "not paired"

left    WORKSPACE           the workspace panel (5.9): documents, items, pins, proposals
        OUTLINE             the headings of the open document
        FIGURES             each figure: number, page, caption

middle  title | path below the home folder | read on 2026-12-20 | hash 9f2c41d0
        [Text] [Original] [Side by side]
        a notice line, only when there is drift
        the stored text, with figures in place and highlights painted
        palette bar, fixed at the foot, with the kinds of this workspace's palette:
                            Mark  Question  New  Matches  Conflicts

right   STAGED              one card for each: kind, words, who, what a commit writes
                            [Commit] [Edit] [Decline]
        COMMITTED           a count that opens to a list
        NO LONGER MATCHES   highlights whose words are gone
        IN THE GRAPH        folder, linked notes, linked documents, "open in graph"
```

- A document is reached from a search hit, from the workspace panel, from a link in another document's right column, and from the graph view (g11). A search hit opens at its passage, which is the chunk's `start_char`.
- Opening a document in a workspace adds it there as an item when it is not one yet (g8 `add`).
- The top line names the palette this workspace uses. The palette bar shows that palette's kinds and no others.
- Color means kind, and a text label shows with it. A staged highlight has a dashed outline. A committed one is filled.
- A mark by an agent shows both names, such as "reader, acting for laptop". The person's own marks show the person's name alone.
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
| The palette | Rows of `hades_schema` in the user's database | The palette files, the command that applies one, and two reads (5.5) |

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
| `label`, `palette`, `palette_version` | The kind, and the name and version of the palette it was made with |
| `note` | Optional words from whoever made it |
| Who and when | The credential's name, its role and the time. For an agent, two names: the agent's entry and the user it acts for |

Rules when a highlight is added:

- The caller sends the target, the words, and either a start offset or the words around them. The page sends an offset. An agent can send words alone.
- The backend finds the words in the stored text. With an offset, the text at that offset must equal the words. Without one, prefix, words and suffix together must occur exactly once. None, or more than one, is refused, and the refusal gives the count. This is the reading desk's rule (`reading/mod.rs:409-410`).
- The backend writes the offsets, the context and the content hash itself. A caller cannot supply the stamp.
- The backend writes who made it from the credential. A caller cannot supply a name.
- The label is a kind of the workspace's palette. Any other label is refused, and the refusal names that palette and its labels.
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

### 5.5 Palettes

The owner's pick: a palette is data, a named list of highlight kinds. Three are built. Each workspace uses one.

**What a palette is.** A name, a version and a list of kinds. Each kind has five parts.

| Part | Holds |
| --- | --- |
| `label` | The name stored on a highlight, such as `matches` |
| `shown_as` | The words on the page, such as Matches |
| `color` | One of seven names the page can draw: yellow, purple, blue, green, red, orange, teal |
| `meaning` | One sentence. Both parties read it |
| `effect` | One of the four commit effects below, with its parameter |

```yaml
palette: graph-relation
version: 1
kinds:
  - label: matches
    shown_as: Matches
    color: green
    meaning: The passage is about a node the graph holds.
    effect: edge
    relation: matches
```

**The four commit effects.** The code knows these four and no others. A palette picks among them.

| Effect | Parameter in the palette | What a highlight of it carries | What a commit writes |
| --- | --- | --- | --- |
| `nothing` | None | No draft | Nothing. The highlight stays in the workspace, where the other party sees it |
| `note` | `type`, optional | A node draft | One note node in the `notes` graph, with the type when the kind names one. One edge from the note to the document, with the relation `found_in` |
| `edge` | `relation`, optional | An edge draft that ends at a node the graph holds | One edge from the document to that node, with the kind's relation. When the kind names none, whoever marks the passage names it |
| `field` | `field`, which is `is` or `is_not` | The note it belongs to | The marked words, added to that field of that note |

- Each draft is a g8 draft with g8's fields. Its `evidence` is the highlight. A note's `text` starts as the marked words, and its `label` as their first words. The edge from a note to its document is one of the draft's `links`.
- An `edge` kind needs a target. On the page the person picks one from the workspace panel, or from a search on the marked words. A target is an authored node, another document or a code file. Those are the ends an authored graph admits (`dispatch.rs:3868`).
- A relation that is named when the passage is marked is a short name: lowercase letters, digits and underscores, at most 64 bytes.
- A `field` kind needs a note. While that note is still staged in this workspace, the words join its draft, and they reach the graph when the note is committed. The highlight then carries no proposal of its own.
- When the note is already committed, a `field` highlight carries a proposal of its own. Its commit adds the words to that field on the note's row. This is the one effect that changes a row. Every other commit only adds rows.
- The three palettes need no effect outside these four. Two things go past g8's draft, and both are in "Needs from g8": a `type` on a note, and the `field` effect on a committed note.

**The three palettes.** Each ships as a file, at version 1.

`graph-relation` says how the passage relates to the graph. Its kinds are the sketch's own examples.

| Label | Shown as | Meaning | Effect |
| --- | --- | --- | --- |
| `mark` | Mark, yellow | Worth coming back to. It says nothing about the graph. | `nothing` |
| `question` | Question, purple | Something to ask or to check. | `nothing` |
| `new` | New, blue | An idea the graph does not hold yet. | `note` |
| `matches` | Matches, green | The passage is about a node the graph holds. | `edge`, relation `matches` |
| `conflicts` | Conflicts, red | The passage disagrees with a node the graph holds. | `edge`, relation `conflicts_with` |

`reading-v1` holds the reading desk's four labels (`reading/model.rs:229-233`). That name is the set's name. Its version is a separate number.

| Label | Shown as | Meaning | Effect |
| --- | --- | --- | --- |
| `node` | New node, blue | An idea worth a note of its own. | `note` |
| `is` | IS, green | The passage says what a note is. | `field`, `is` |
| `is_not` | IS NOT, red | The passage says what a note is not. | `field`, `is_not` |
| `question` | Question, purple | Something to ask or to check. | `nothing` |

`content-kind` says what the passage is.

| Label | Shown as | Meaning | Effect |
| --- | --- | --- | --- |
| `claim` | Claim, blue | The passage asserts something that can be checked. | `note`, type `claim` |
| `definition` | Definition, green | The passage says what a term means. | `note`, type `definition` |
| `question` | Question, purple | Something to ask or to check. | `nothing` |
| `link` | Link, orange | The passage ties this document to a node the graph holds. | `edge`, relation named when marked |

**Where palette data lives.** In the user's own database, as rows of `hades_schema` with `schema_type: palette`. There is one row for each name and version. That collection is where the database keeps its edge definitions and named graphs today, and the loader skips a row type it does not know (section 3).

- The source of a row is a YAML file. The three shipped files sit under `config/palettes/`.
- One command on the backend host applies a file to a database. It checks the file and writes one row. It is a command of its own beside `hades schema apply`, which is for a new database and refuses one in use. The plan settles its spelling. A fitting one is `hades --db <name> schema palette <file>`.
- `hades user` applies the three files when it makes a user's database. For a database that exists, the deploy step applies them.
- The check: a name, a version, and two to seven kinds. Labels differ. Colors differ, and each is one of the seven. Each effect is one of the four, with only its own parameter. At least one kind has the effect `nothing`, so a passage can always be kept without proposing anything.
- A file that fails the check is refused whole, with the reason. Nothing is written.
- The kinds of a row never change. A change to a palette is a new version, which is a new row. Applying a file again under a name and version the database holds is accepted only when the kinds are the same. No command removes a row. So the palette that a highlight names is always there to read.
- The palette is read through two new read operations beside g8's (see "Needs from g8"). The page and an agent get the same kinds and meanings. The texts of the three shipped files state what each kind means, and they pass the directive phrase test.

**A fourth palette, with no code change.** Write a file with a new name, whose kinds use the four effects. Apply it. The palette list then returns it, the page offers it for a workspace, and a commit follows its effects. The page draws a palette from the data. It has no list of palettes or kinds of its own.

**Who can add one.** The owner, on the backend host. The page cannot, and an agent cannot. A palette sets what a commit writes. Both walls hold this. HADES has no MCP operation that writes a palette. The agent account cannot write `hades_schema`.

**One palette for each workspace.**

- The workspace row holds `palette`: a name and a version.
- `create` takes a palette. When it is left out, the workspace gets the database's default.
- The default is `graph-relation`. It is the set made from the sketch's own examples. Each of its kinds that reaches the graph says whether the idea is new or already held, and a review needs to see that first. It asks for nothing before a mark: `reading-v1` needs a note for IS and IS NOT, and `content-kind` needs a choice of type.
- The default is data too. One palette row holds a default mark. The command that applies a file sets the mark with a flag, and `hades user` sets it on `graph-relation`.
- The person can change a workspace's palette at any time. An agent cannot.
- A person reads the same document with another set by opening it in another workspace. The page paints only the open workspace's highlights, so the second reading starts clean.

**When a workspace's palette is changed.** Nothing stored on a highlight changes. Each highlight keeps its label, and the name and version of the palette it was made with.

What the page shows:

- The top line and the palette bar show the new palette. New marks use its kinds only.
- A highlight made with the workspace's palette is painted in its kind's color.
- A highlight made with another palette is painted gray. Its own label and its palette's name show as text, such as "IS, reading-v1". It keeps its dashed or filled outline, its card, and its place in the right column.
- Gray is no kind's color. The page never shows the colors of two palettes together.
- The right column says how many there are, such as "12 highlights here were made with reading-v1".
- A highlight made with an older version of the same palette keeps its color when the present version still holds that kind with the same effect. Otherwise it is gray.

What a commit of a gray highlight does: it writes what its draft holds. The draft was built from the kind's effect when the highlight was made, and the card shows the exact rows. The workspace's present palette plays no part. A highlight whose kind had the effect `nothing` still writes nothing.

What else can be done with one:

- Decline, edit the draft, and remove work as before.
- Changing its kind moves it to the workspace's palette. The person or the agent picks one of the present kinds. The highlight takes that label and that palette, and its draft is replaced to fit.
- It cannot be given another kind of its old palette.

**A newer version.** Applying a file with a higher version adds a row and changes no workspace. The panel then says that a newer version is held. Moving to it is a palette change like any other.

### 5.6 Highlights as proposals

The rule is the sketch's: "They sit in staging until accepted." In g8's terms it works out like this.

1. A highlight is a workspace entry first. A workspace is scratch (g8). Nothing in it is in the graph.
2. A highlight whose kind has the effect `note` or `edge` carries one pending proposal, made in the same call. That is what "a highlight is a proposal" means here: one entry and one proposal, each naming the other. A `field` kind joins a staged note's proposal, or carries its own when the note is committed (5.5).
3. Either party can also propose from a highlight that is already there, with g8's `propose`. Its card then hangs on that highlight. This is how an agent answers a document the person marked first.
4. All of this holds for the person and the agent alike. The person's own highlight is staged too. The person may commit, but a mark made while reading is not yet a decision, and throwing a workspace away must leave the graph as it was.
5. Commit is the person's act. The page can make it because the front end holds the person's credential. It commits one staged highlight, or all of the person's own staged highlights on this document. The second is a loop of single commits. One that fails stays staged and says why. An agent's highlights are committed one at a time.
6. A commit is g8's commit. It checks the draft, writes the rows in one transaction, copies the evidence onto them, and stamps who proposed and who committed. When an agent proposed, the stamp holds the agent's name and the user it acts for. For a highlight the commit also checks the anchor again. A highlight that no longer matches is refused, with that reason.
7. Decline closes the proposal. The highlight stays as a declined mark. It is not painted, and the right column lists it. Retract undoes a commit, and the highlight goes back to a plain mark.
8. A kind with the effect `nothing` never reaches the graph. Either party can change such a highlight to another kind later. That stages it.
9. Either party may edit a staged draft (g8 `revise`). A commit names the revision the person saw. An edit made in between makes the commit stale, and the card loads again.

**What holds an agent back.** Two walls.

- The first is HADES. An agent has its own client entry, which names the user it acts for. That entry holds the workspace tier and not the commit tier. So HADES refuses an agent's commit, decline, retract, delete and palette change before any write.
- The second is ArangoDB. An agent's calls run as the user's agent account. That account reads the graph and writes only the workspace collections. ArangoDB refuses its write to a graph collection and to `hades_schema`.
- Everything an agent does in this design is a read, or a write to a workspace collection. So it fits behind both walls, and g10 asks for no new grant.
- Every highlight and proposal an agent makes records two names: the agent, and the user it acts for. The page shows both, and a committed row keeps both.

### 5.7 Review while reading

**What the agent is told.** g9 owns the packet's envelope. g10 owns what the packet says about an open document: a byte range of the stored text and the content hash, not a block id. These lines are present only while a document is open. They go only to the sessions the person picked in the front end.

```
workspace: ws_41 "Attention papers"
palette: graph-relation, version 1
document: documents/7c1e09 "Lost in the Middle", content hash 9f2c41d0, stored text 48,211 bytes
selection: bytes 11,818 to 12,102
selection_text: "the quoted passage, as a JSON string"
highlight in focus: e_17, kind matches, staged, added by reader, acting for laptop
highlights on this document: 3 staged, 4 committed, 1 declined, 1 no longer matches
```

- Every line is a fact about the front end. None names a tool or an action.
- A new selection, a highlight in focus, another document and a changed count each change the packet. Scrolling does not.
- The selection is cut and quoted as g9 sets out. The fixed words pass the directive phrase test (`crates/hades-cli/src/commands/mcp_protocol_tests.rs:349`).

**What the agent can read.** Everything, by id, through MCP with its own credential: the text (`db_text`), the passages and figures, the workspace's entries and proposals (g8 `state` and `proposals`), the workspace's palette, and the graph. A decline reason the person typed is on the proposal.

**What the agent can write.** The g8 workspace operations: a highlight with or without a draft, a pin, a note, and a revision of a pending draft. A highlight's label is a kind of the workspace's palette. HADES records each write as that agent, acting for its user.

**How it shows up.** g9's `PostToolUse` hook tells the viewer process that the session called a HADES tool. The viewer reads the open workspace again, and the page paints what is new. With no hook, the page's own poll finds it within three seconds.

**The view does not move.** New marks are painted where they belong. The page does not scroll, open a card or change the selection. The right column shows a count, such as "3 new from reader". Next and Previous step through them in document order. A pin from the agent waits in the workspace panel until the person opens it.

**Deciding in place.** A staged highlight's card sits in the right column beside the text. It shows the kind, the words, who proposed it and for whom, the rationale when the draft is inferred, and the exact rows a commit would write. Commit, Edit and Decline are on the card, and each has a key. Decline takes an optional reason. After a decision the page stays where it is. A proposal that hangs on no highlight of the open document is in the workspace panel, under Proposals (5.9).

### 5.8 What becomes of the reading desk

| Part of the desk | In g10 |
| --- | --- |
| Page code: capturing a selection with its context, the unique-match rule, the three-second poll, retry of an interrupted write, PDF.js | Reused in the new page |
| Text labels with colors, and a versioned palette served by the backend | Reused. The palette becomes data |
| The `reading/v1` labels | Kept, as the palette `reading-v1` (5.5) |
| The source archive: an upload kept as base64 in the database | Replaced. A document arrives through the map and ingest (g13) |
| The block list as the reading text | Replaced by the stored text |
| One session for each source, with a graph of its own | Replaced by the workspace and the `notes` graph (g8) |
| The four stages and the Bound gate | Dropped (g10-bound-step, `no-gate`). What a source is can be written as a note on the document at any time |
| Correcting a passage by hand, and the outline export | Not carried over |
| The `hades_reading_` collections and the `reading.*` commands in core | Left alone. No database is changed and nothing is converted |
| The desk's web files, and the `reading_context` and `reading_propose` tools | Removed in the last build step, once the new view passes its checks |

An old session's anchors point at a source hash and block ids. They do not fit the stored text, so old sessions are not converted. No user's database holds one (g8, part 8).

g9 stops serving the `/reading` page and leaves its web files in the tree for g10 to reuse or delete. g10's last step deletes what it did not reuse, and the two tools.

### 5.9 The workspace panel

One component shows what a workspace holds. The document page and the graph page both use it, and g10 owns its design. That is the controller's call (see "Calls of mine").

```
WORKSPACE  Attention papers  (a picker)        palette graph-relation v1  [change]
[All] [Documents] [Items] [Pins] [Proposals]                  3 new from reader
  document  Lost in the Middle           3 staged, 4 committed, 1 no longer matches
  document  Attention Is All You Need    no highlights
  item      codebase_symbols/abc123      added by reader, acting for laptop
  pin       "see section 4"              from reader, acting for laptop, unseen
  proposal  edge, matches, to notes/n_12 by reader, acting for laptop
                                         [Commit] [Edit] [Decline]
```

**What it shows.**

- **One list.** It holds every live entry of the open workspace that is not a highlight, and every pending proposal. A document is an item that points at `documents`. A note on the workspace is a row among the items. A note on another entry shows on that entry's row.
- **Highlights are not rows.** Each document's row counts its highlights by state. The document view lists them.
- **Filters.** All, Documents, Items, Pins, Proposals. A filter hides rows. It changes nothing that is stored.
- **A row shows** its kind, a title, who added it and when. An entry that an agent added shows both names, such as "reader, acting for laptop". A pin shows its note and whether it was seen. A proposal shows what a commit of it would write.
- **The head** names the workspace and its palette. The workspace picker and the field for a new workspace are there (g8 `list` and `create`), with a palette picker for a new one. The person changes the palette of the open workspace there.

**What a row can do.**

- **Open.** A document opens in the document view. A pin opens the thing it points at, and is then marked seen (g8 `change`). A proposal that hangs on a highlight opens its document at that highlight. Any other proposal opens its card in the panel, with Commit, Edit and Decline.
- **Show on the map.** Every row that points at a row of the database has it. It is the first of the two things g11 adds.
- **Remove** calls g8's `remove`.
- **The plain click.** On the document page a plain click on a row is Open. On the graph page it is "show on the map". The rows, the filters and every other action are the same on both pages.

**How it behaves.**

- **Nothing moves by itself.** A row that an agent added appears in its place with a "new" mark, and the head counts such rows. The list does not scroll and does not reorder. The "new" mark lasts until the person opens the row or reloads the page. Only a pin has a seen flag that is stored.
- **Reads.** g8's `state`, read again after the hook's signal or at the three-second poll. A workspace too large for one reply is read in pages. The g11 design asks g8 for that read.
- **What it replaces.** Today's reference tray (`docs/frontend-workspace.md:56-58`). g9's "Waiting for review" list is this panel's Proposals filter, and g9's third step builds its first form.

**What the panel gives the page that holds it.** The g11 design lists six things the graph page needs (its 5.6). The panel gives all six. The document page uses the same six.

| The panel gives | How |
| --- | --- |
| The id of the open workspace, or none | The panel holds it. It is also in the page's address, so a reload keeps it |
| A way to open or make a workspace when none is open | The head's picker and its field for a new name. A page can ask the panel to show them, and is told the id once a workspace is open |
| `collect(ids)` | The second thing g11 adds. The panel sends one g8 `add` with one item for each id, at most 100, with the person's credential. It answers with the ids that were added and the ids the workspace already held. With no workspace open it first asks for one, and adds nothing if the person closes that |
| The rows the open workspace holds as live items and pins | A set of row ids. Each is marked item or pin, and a pin is marked seen or unseen. The panel fills it from g8's paged read of pointers |
| A signal when that set changes | One event from the panel after each read that changed the set. It fires for the person's change and for an agent's alike |
| "Show on the map" on an entry | The action passes the row's id to the page. On the graph page the page jumps to that node's place. On the document page it is a link to the graph page with `node=` set to that id |

- One part is narrower than g11's table. An item has no seen flag in g8, so the set marks seen or unseen for pins only.
- The panel is the only g8 client on a page. A page calls no workspace operation of its own for items and pins.
- `collect(ids)` and the set rest on four things the g11 design asks of g8: an `add` of up to 100 entries, a pointer at any row the map shows, a stated result for a pointer the workspace already holds, and the paged read of pointers.
- A passage is collected by marking it. Every palette holds a kind that writes nothing (5.5), so that never proposes anything.

### 5.10 Documents

- `docs/frontend-workspace.md`: the document view, the workspace panel and the palettes.
- `docs/declarative-schema.md`: palette rows in `hades_schema`, the palette file and the command that applies one.
- `docs/guided-reading.md`: one line at the top that says the document view replaced the desk.
- `docs/model-operation-vocabulary.md`: `db_text`, the two palette reads, and the figures row of the coverage table.
- `docs/mcp-deployment.md`: `db_text` in the tool list.
- `CHANGELOG.md`.

## Needs from g8

The g8 draft leaves the palette, the anchor's text and the link between a highlight and a proposal to this design. These are the changes g8's operations and data need for it. All of them fit the agent account: an agent's part in each is a read, or a write to a workspace collection. They are built in g10's steps 2 and 3, inside g8's module, unless g8's plan takes them first.

1. **Anchor fields.** g8 says the anchor follows the reading desk's `Anchor`. That one points at `hades_reading_sources` by source hash and block id, and an ingested document has neither. A highlight entry needs the fields in 5.3: `target`, `start`, `end`, `exact`, `prefix`, `suffix`, `content_hash`, and `image_sha256` for a figure.
2. **`add` checks a highlight.** It finds the words in `full_text`, refuses none or several, and writes the offsets, the context and `content_hash` itself, in the same transaction as the entry. The call reads `documents` and writes only workspace collections.
3. **The workspace row holds its palette.** A `palette` field with a name and a version. `create` takes a palette, and uses the database's default when it is left out. One new operation changes a workspace's palette. It is on `workspace.decide`, at commit tier, so only the person's credential can call it.
4. **Two palette reads,** on `workspace.read`. One returns the palette of one workspace: its name, its version, and each kind's label, shown-as words, color, meaning, effect and parameter. The other lists the palettes the database holds, with the default marked. Both read the palette rows of `hades_schema`.
5. **`add` and `change` check the label against the workspace's palette.** A label that is not one of its kinds is refused, and the refusal names the palette and its labels. The entry stores the label with the palette's name and version.
6. **A highlight and its draft in one call.** `add` takes an optional `draft`. The backend checks it against the kind's effect: a node draft for `note`, an edge draft for `edge`, none for `nothing`. It writes the entry and a pending proposal together, and each row names the other. `state` returns the pair.
7. **Two changes to drafts.** The node draft gains an optional `type`. A third kind of draft, the field draft, holds `graph`, `node`, `field`, `text` and `evidence`. Its commit adds one statement to the `is` or `is_not` field of a committed note, and a retract takes that statement out again. So those two fields hold a list of statements, each with the entry it came from. For a note that is still staged, `add` of a `field` highlight names the note's proposal and revises its draft in the same transaction.
8. **`change` can attach a highlight again.** It takes new words, or a confirmed new place, and writes a new stamp as an event. In the draft, `change` covers the label, the note and the seen flag.
9. **A checked read of one document's highlights.** `state` takes a `target`. For that document it returns each highlight with the result in 5.4, the new offsets when found elsewhere, and whether the content hash differs from the stamp.
10. **Commit checks the anchor.** A commit whose evidence is a highlight that no longer matches is refused, with that reason.
11. **Removing a staged highlight.** `remove` of a highlight with a pending proposal closes that proposal in the same transaction, with a status that says its proposer withdrew it. `remove` of a `field` highlight on a staged note takes its words out of that note's draft. An agent cannot decline, so without this it cannot take back its own staged mark.
12. **Both names on a read.** Every read that returns an entry or a proposal returns who made it. For an agent that is two names: the agent's entry and the user it acts for. The panel shows them. The g11 design leaves this need to g10.

## 6. Decisions for Todd

This design raised two decisions. Both are decided, and none is open.

| Decision | Question | Pick | Date |
| --- | --- | --- | --- |
| `g10-palette` | Which set of highlight kinds does a person or an agent pick from while reading? | None of the three sets alone. All three palettes, one for each workspace | 2026-12-24 |
| `g10-bound-step` | Must a person write what a document IS and IS NOT before anyone can highlight it? | `no-gate` | 2026-12-24 |

On the palette the owner first picked none of the three sets and wrote: "So why can't those be options for different ways of searching for the same answer?" Asked what that meant, the owner chose the option "all three palettes, one for each workspace". Its words: "A palette is data, a named list of highlight kinds. All three sets are built. Each workspace uses one, picked when the workspace is made, and it can be changed. A person reads the same document with a different set by opening it in another workspace." The owner chose against a switch that mixes palettes on one page. Part 5.5 is built on this.

## 7. Calls of mine

The owner has not ruled on these. Each can be changed before a plan is written.

1. **The person's own highlight is staged, not committed at once.** The sketch says highlights sit in staging until accepted. One action commits all of the person's own.
2. **The person reads the stored text, not the original** (approach A).
3. **Palette rows live in `hades_schema`, not in a collection of their own.** It is where this project keeps schema as data. The agent account cannot write there, the map in g11 already leaves that collection out, and no new grant is needed.
4. **A palette is added by applying a file on the backend host. The page and an agent cannot add or change one.** A palette sets what a commit writes.
5. **The kinds of a palette row never change. A change is a new version.** A highlight names its palette by name and version, so its meaning and its effect cannot shift under it.
6. **The default palette is `graph-relation`.** The reasons are in 5.5.
7. **Only the person changes a workspace's palette.** It changes how every mark on the person's page looks, and that page must not change by an agent's act.
8. **A highlight made with another palette is painted gray with its own label, and it commits what its draft holds.** Nothing that was made is hidden or rewritten, and the page still shows one palette's colors.
9. **Every palette holds at least one kind that writes nothing.** That is how a passage is collected without proposing anything. The g11 design leaves collecting a passage to g10.
10. **The `field` effect reaches a committed note as well as a staged one.** A note is most often sharpened by a second reading, and the owner's pick describes that reading. It costs the one commit that changes a row.
11. **The `note` effect always links the note to its document with `found_in`. An `edge` kind's relation is in the palette.** Relations are values on edges in the `notes` graph. No schema file changes, and nothing is trained on them (g8 non-goal).
12. **Seven colors, and at most seven kinds in a palette.** Each color must be told apart from the others and from gray.
13. **The panel's "new" mark is kept by the page, not stored.** g8 keeps a seen flag on pins only, and one more stored flag for every entry is not worth its writes.
14. **Offsets are bytes of the stored text.** That is the unit chunks use, so a search hit and a highlight line up.
15. **The backend finds the words and writes the stamp.** An agent can then mark a passage it knows only as words.
16. **A read never moves an anchor.** A found-elsewhere highlight waits for the person's click.
17. **The original comes from the user's own disk, checked by hash.** It needs no backend work. Serving it from the backend's copy would need a new read in parts, since an original can be far larger than one reply.
18. **Highlights are made on the text only.** Anchors in the PDF's text layer are not carried over. An agent cannot see that layer and the backend cannot check it.
19. **Code files are not in the first build.** A code file has no single stored text, since blank runs between its chunks are dropped. The graph page still shows code. The anchor fields fit code once its stored text is settled.
20. **No Markdown library.** A library adds and drops characters, and positions would stop matching.
21. **A figure is marked whole.** Its link ends at the document, since a figure cannot be the end of a link.
22. **Only the open workspace's highlights are painted.** Committed notes from any workspace show under IN THE GRAPH, because they are in the graph.
23. **`db_text` is a tool for every client,** not a route for the viewer alone. g9 asks for no viewer-only tools.
24. **Scrolling does not change the hook packet.** It would cost tokens on every prompt.
25. **One document is open at a time.** Two side by side can come later.
26. **The reading desk's web files and its two MCP tools go in the last step. Its data and its core commands stay.** No front end can reach the desk in a user's database after g7 and g9. Removing the core module is a later choice.
27. **Tables and equations show as stored text.** The Original pane shows them as printed.
28. **An agent's marks are committed one at a time.** There is no "commit all" for them, so each one is seen.

**The controller's call, for the owner to check.** This one is not mine and not the owner's. The controller of this design work made it. The workspace panel is one component, and g10 owns its design: a workspace's documents, items, pins and proposals in one list with filters (5.9). The g11 design adds only two things to it: a "show on the map" action, and being the target of a collect.

## 8. Checks

- **Unit tests,** no server:
  - Finding words in a text: once, never, more than once, in text with characters of more than one byte, and with an offset that does not match.
  - The three results of 5.4.
  - The check of a palette file: each rule in 5.5 refuses a file that breaks it, and the three shipped files pass.
  - Each of the four effects gives its draft. Each kind of the three palettes gives the effect in its table.
  - The page's styling adds and drops no character: the styled text reads back equal to the stored text.
  - The packet's fixed words, and the meanings in the three shipped files, pass the directive phrase test.
  - The panel, with a stand-in for g8: `collect(ids)` answers with the added and the already held, the set marks items and pins, and the signal fires once for a change.
- **Isolated ArangoDB tests,** each in a database made for the test, on the logins-on server s34 added:
  - `db_text` returns a text in parts that join to `full_text`. A text over the reply limit is read whole.
  - A highlight sent as words alone lands on the right offsets. Words that occur twice are refused, with the count.
  - A fixture file is edited and read again. One highlight is in place with the file-changed mark. One is found elsewhere. One no longer matches. No stored anchor has changed.
  - A workspace made with no palette gets the default. A label outside the workspace's palette is refused, and the refusal names the palette and its labels.
  - A commit of a `note` kind writes one node and one edge, with the type when the kind names one. A commit of an `edge` kind writes one edge with the kind's relation, or with the caller's when the kind names none. Each row holds the evidence and names who proposed and who committed.
  - A `field` highlight on a staged note writes nothing alone, and the note's commit holds its words. A `field` highlight on a committed note adds its words to the row at commit, and a retract takes them out.
  - A fourth palette file is applied to the test database. The palette list returns it, a workspace uses it, and a commit follows its effects. No code was built for it.
  - A file that would change the kinds of a held name and version is refused.
  - A workspace's palette is changed. No highlight row has changed. A staged highlight of the old palette commits what its draft holds. Its kind can be changed to a kind of the new palette, and to no other.
  - A commit of a highlight that no longer matches is refused and writes nothing.
  - The agent's credential adds a highlight with a draft. The entry, the proposal and the event each hold the agent's name and the user it acts for. A request that carries its own name is refused.
  - The first wall: the agent's commit and its palette change are refused by the HADES tier check, and no row is written. The same commit with the person's credential writes the row, and its stamp names the agent as proposer, the user it acts for, and the person as committer.
  - The second wall, with the tier check bypassed: ArangoDB refuses the agent account's write to `hades_schema` and to a graph collection. It accepts that account's write of a highlight.
- **Browser test,** run the way the reading desk's is today (`docs/guided-reading.md:257-266`): make a workspace with a palette, open a document, highlight, reload, commit, change the palette, change the file, read it again, and see the three results.
- **On the deployed backend,** with a check user dropped afterwards: the browser steps again over real MCP, with the person's and the agent's credentials.
- **The real user,** last: the owner opens a document of their own with a paired Claude Code session. The agent marks it. The owner commits one highlight and declines one, on the page.

## 9. Proposed build steps

1. **Open a stored document in the front end.** `db_text`, the figure offset, the `figures` lookup field, and the `/doc` page with text, outline, figures, the Original pane and the graph column. No workspace and no highlights yet.
   Touches: `crates/hades-core/src/dispatch.rs`, `figures.rs`, `pipeline/orchestrator.rs`, `crates/hades-cli/src/commands/mcp_server.rs`, `mcp_protocol_tests.rs`, the schema file a user's database gets (`config/schemas/home.yaml` from g13, and `codebase.yaml`), `crates/hades-frontend/src/` and `web/`, `docs/model-operation-vocabulary.md`, `CHANGELOG.md`.
   Needs: g9 step 2.
   Check, in a browser: search for a phrase and open the hit. The page opens at that passage. An outline entry jumps to its heading. Figures show in place. The original PDF opens beside the text. A document with more than 2 MiB of text opens.
2. **Palettes as data, and the workspace panel.** The three palette files, the command that applies one and its check, the two palette reads, the palette on a workspace and its change, and the panel with documents, items and pins and the six things in 5.9. This is the step g11's fourth step waits for.
   Touches: `config/palettes/` (new), g8's workspace module under `crates/hades-core/src/`, `crates/hades-cli/src/commands/schema.rs`, `dispatch.rs`, `mcp_server.rs`, `mcp_protocol_tests.rs`, the `hades user` module from s35, `crates/hades-frontend/src/` and `web/` (the panel takes the place of `web/workspace.js`), `scripts/test_isolated_database.py`, `docs/declarative-schema.md`, `docs/frontend-workspace.md`.
   Needs: g8 step 1, and step 1 here. The second wall's check needs g8 step 3.
   Check, in a browser: make a workspace and pick `reading-v1` for it. The top line names it, and the palette bar shows its four kinds. Open two documents. Both are rows in the panel. Make a second workspace with no pick. It shows `graph-relation`. Apply a fourth palette file on the test backend. After a reload the picker offers it, with no rebuild.
3. **Highlights and commit on the page.** The anchor fields and their check, the three results, the four effects, the cards with commit, edit and decline, the Proposals filter of the panel, and gray for a highlight of another palette.
   Touches: g8's workspace module, `dispatch.rs`, `mcp_server.rs`, `crates/hades-frontend/src/` and `web/`, `scripts/test_isolated_database.py`, `docs/frontend-workspace.md`.
   Needs: g8 step 2.
   Check, in a browser: in a `graph-relation` workspace, mark one passage as New and one as Matches with a target. Reload, and both are there, staged. Commit the first, and `graph_neighbors` on the document shows the note. Change the workspace's palette to `content-kind`. Both marks turn gray and keep their labels. Commit the gray Matches mark, and the edge is there with the relation `matches`. Mark a passage as Claim and commit it. The note holds the type `claim`. Edit the file and read it again. A highlight on unchanged words shows the file-changed mark. One whose words were removed is listed under NO LONGER MATCHES.
4. **Review while reading, then deploy.** The palette, document and selection lines of the hook packet, the refresh on the hook's signal, both names on an agent's mark, the count of new marks with Next and Previous, and keys for the card. Then the deployment, and the removal of what is left of the reading desk's page.
   Touches: `crates/hades-frontend/src/` and `web/`, the packet test, the deployment and its runbook, `crates/hades-frontend/web/reading.*` (removed), the two reading tools in `mcp_server.rs`, `docs/guided-reading.md`.
   Needs: g9 step 3.
   Check, in a browser: pair a Claude Code session, select a passage and send a prompt. The transcript holds the palette, document and selection lines. The agent adds three highlights through MCP. They show within three seconds, each with "reader, acting for laptop", and the page does not scroll. Commit one, edit and commit one, and decline one with a reason, all from the keyboard. The agent's own commit call is refused. Then, on the laptop, the last item of "Checks". `/reading` answers 404, and `tools/list` no longer names the two reading tools.

## Assumes from other goals

- **g7 (s34 to s36).** Each user has an account, one database and a client entry. `hades user` makes the database, and can apply files to it.
- **g8.** The workspace, its entries and its proposals sit in the user's one database. A commit can be made only with the person's credential. An agent has its own client entry with `agent_of` and holds the workspace tier only. Its calls run as the user's agent account, which reads the graph and writes only the workspace collections. Every write by an agent records the agent and the user it acts for. The `notes` graph, the evidence copied onto committed rows, the request id and revision rules, and history are as drafted. Beyond that, the twelve needs above, and the four needs of the g11 design that the panel rests on (5.9).
- **g9.** The viewer process is the MCP client. It holds the person's entry and serves the page over loopback through fixed routes. Claude Code holds an agent entry. The page posts its view, the hook prints the packet to the sessions the person picked, and `PostToolUse` makes the viewer read again. g9 owns the packet's envelope. Its third step builds the first form of the review list, which becomes the Proposals filter of the workspace panel. It stops serving `/reading` before g10 starts.
- **g11.** The graph view. "Open in graph" in the right column is a link to the graph page with `node=documents/KEY`. g11 designs no second panel. It adds two things to this one: the "show on the map" action, and collect. Its fourth step waits for step 2 here. g11 leaves `hades_schema` off the map, so palette rows never show there.
- **g12.** Saving a workspace as a node. A committed row already carries its workspace in its stamp (g8), so g12 can link them. Placement edges made at ingest show under IN THE GRAPH when they exist. A file dropped into a workspace opens in this view once it is ingested.
- **g13.** A document's key is its file's map key. `home_files` gives the path below the home folder and the file state. The viewer process knows the home folder it maps. Documents arrive by choice and ingest, and the backend keeps a copy that `db_figure` can open. `config/schemas/home.yaml` takes the `figures` lookup field. g13 assumes highlights anchor on document and chunk keys. They anchor on document keys only, because a chunk key is a position.
- **g14 (s33).** A backup takes the workspace collections and `hades_schema` with the database.

## 10. Not verified

- I ran no build, no test, no database and no service. Every claim about the code comes from reading it at main `60b5c6a`.
- The four drafts can still change. I read g8 at `e050cfe`, g9 at `e6f18ad`, g11 at `95741ff` and g13 at `bffe73e`. The g8 and g9 files had not been revised for the owner's picks when I read them.
- The owner's picks of 2026-12-24, and the owner's words on the palette, reached me through the controller of this design work. I did not read them on the hub.
- What `hades schema apply`, with its in-use check, and `schema export` and `schema diff` make of palette rows in `hades_schema`. I read only the loader, which skips them (`graph/runtime_schema.rs:238`).
- That the agent account's grants leave `hades_schema` read-only. g8 describes the account, and it is not built.
- How g8's node draft holds `is` and `is_not`. The reading desk holds one string each (`reading/model.rs:40-41`). Need 7 asks for a list.
- That `hades user` can apply a file when it makes a database. That command is s35's, and I did not read it.
- That one script can serve as the panel on both pages. Only the graph page loads today's tray scripts (`crates/hades-frontend/web/index.html:185`, `:187`).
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

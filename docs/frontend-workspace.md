# Knowledge workspace

H.A.D.E.S. stands for **Human Augmented Data Exploration System**.

The `hades-frontend` crate provides a local reading workspace over one HADES
database. It combines lists of documents and code files, a source reader, graph
exploration, and semantic search. `hades-viewer` is a client of the
[MCP endpoint](mcp-deployment.md). It runs on your own machine, and needs no `hades`
program, no ArangoDB access and no ssh tunnel there.

## Start the workspace

Build the viewer, or install it with `cargo install --path crates/hades-frontend`:

```bash
cargo build -p hades-frontend
```

The whole setup of a new machine, with Claude Code, is in
[Install the front end on the laptop](../deploy/systemd/README.md#install-the-front-end-on-the-laptop).

It needs two things from the backend's operator: the endpoint's address, and an
[identity folder](#the-identity-folder). Then:

```bash
hades-viewer serve --mcp-endpoint https://<endpoint>/mcp --identity-dir <identity-folder>
```

`HADES_MCP_ENDPOINT` and `HADES_IDENTITY_DIR` give the same two settings, for
`hades-viewer map` too. No option and no variable takes a token or a key.

The viewer connects first. A wrong address, folder or certificate is an error in the
terminal, and no page is served. Then it prints one line with a link. Open that link
in a browser on the same machine.

There is no choice of database: the page shows the one that your credential holds.
The database that you start with is the one the page keeps. After a change on the
backend the page gets a refusal and no rows. Restart the viewer then.

### The link

The link opens the page **once**, in one browser. The next use of it answers "This
link was already used." The browser holds two proofs after it, and both end with the
viewer:

- a cookie, which every request needs. No script can read it.
- a page key in the browser's storage for this address, which every request for data
  needs as well.

A second tab in the same browser works without a new link. Another browser, or a
browser that lost either proof, needs a restart of the viewer. Nothing asks for a
second link.

The link is printed to stdout and never logged. If stdout is a file, the link is in
that file. If it cannot be written, the viewer stops.

What this does not stop:

- **A program that runs as you** can read the terminal, the browser's profile and the
  identity folder. Root can as well.
- **The cookie alone.** Browsers send a cookie to every port of one host. Another
  program that listens on a loopback port, and that you open in the same browser,
  gets the cookie. It cannot read the page key, and without that key it gets the
  page's own files and no data.
- **The link before you use it.** Whoever uses it first has the page. If you start a
  browser with the link on its command line, other users can see it in the process list
  until it is used. If your own first use is refused, stop the viewer.
- **Another user who holds the connection slots.** Any user of the machine can open
  connections to the port and so block the page. They cannot read it.

### The address

With no `--bind`, the system picks a free loopback port at each start, and the link
holds it. The port is new because a browser treats one address as one place, whoever
serves it. Another user's program cannot know the port ahead and put a page there
first. `--bind` takes loopback addresses only.

A new port has two effects after a restart:

- A saved or shared view link stops working, because it holds the old port.
- What the page keeps in the browser starts empty, because a browser keeps it per
  port. That is the **Layout** choice, the theme, and the widths and folds of the columns.

`--bind 127.0.0.1:<port>` sets a fixed port. These choices then last over a
restart, and so does a saved view link once the new link of that start has been
opened. A fixed port is for a machine only you use. On a shared machine it leaves
this open: another user's program can serve a page on that port while the viewer is
down. That page can stay in the browser, in an open tab or as a service worker. Once
you open the new link in that browser, the page can use the viewer as if it were the
viewer's own page.

## Read, search, and share references

- **A PDF is shown as it is.** A document that came from your home folder opens as its
  original PDF, and a search hit opens it at the page that holds the passage. **Show the text
  that the agent sees** changes to the stored text. The file is read from the home folder of
  the machine that runs the viewer. If it was moved, deleted or changed since the last Ingest,
  the reader says so and shows the stored text. A viewer started with `--no-folders` shows the
  text alone.
- **The map starts empty.** Open a start point: a row from **Documents** or **Code
  files**, or a search hit. A list shows at most 200 rows and says when it is cut.
- **Double-click** a node, or choose **Show what it connects to**, to add its
  neighbors: up to 100 connections at a time. At 100 the map says that there may be
  more. The graph picker decides which edges count. A change of the graph leaves the
  map as it is, and nodes can grow again by the other graph's edges. When nothing
  comes, the map names the graph that was asked.
- **Read the text** shows the stored text of a whole document or code file. From one
  passage, **Read the whole document** goes to the document around it. A text that is
  too long for one reply says that parts are missing, or that it is too large. The
  text is put together from the stored passages. A note under it says where that is
  not exact, and a quotation from it carries the note.
- **On the map** lists what you opened. **Outline** there follows `contains` edges
  between nodes with `attrs.type` equal to `document` or `section`. Source positions
  order siblings when available. **Glossary** lists `concept` and `unresolved_keyword`
  nodes. Equal labels do not merge distinct objects.
- **Read**, **Split**, and **Graph** change the central view. The reader displays
  stored text literally, including Markdown and equations. It does not execute
  source HTML or fetch referenced illustration files.
- **Layout** offers Auto, Wide, and Compact. Wide places the reader and graph
  beside each other and gives the context pane more room on large displays,
  including 3840-by-2400 monitors. The preference survives reloads in this browser,
  and a restart only with a [fixed port](#the-address).
  Smaller windows retain the responsive layout, including when display scaling
  reduces the browser's usable width.
- **Search** covers the documents (`default`) or the code (`codebase`) of the whole
  database, not just the map. It needs stored embeddings and a working embedder on the
  backend. An authored graph node is not found by search.
- A search hit opens the passage that matched. If the backend does not find that
  passage, the hit opens its document or file.
- Select an object or inspect a relationship, then add it to the context tray.
  Selecting text in the reader first supplies that exact excerpt. Copy the packet
  into an agent conversation. It includes database, graph, object IDs, edge
  endpoints, and available source versions, hashes, and locations.

The tray holds at most six references, each with an excerpt of up to 1,200
characters, and caps the serialized packet at 12,000 characters. Truncation is
explicit. The tray lives only in the tab's memory. A copied view link restores
the selected node or edge, subject to current access and existence. It works in a
browser that has opened the viewer, until the viewer restarts on another port. A link
that names another database is not followed.

## Guided document reading

The viewer serves no reading page now. It comes back with g10. Every saved reading is
in the database and stays, and the daemon and the two MCP tools work as before. See
[Guided document reading](guided-reading.md).

## Current graph-workspace boundaries

The reading page never writes. Only [the folder screen](#choose-your-folders-on-the-page)
does. Editing in the graph, durable
conversation sessions, automatic agent notifications, and live change subscriptions
remain future work. Copying a reference does not trigger agent execution. Reload the
page to see changes made elsewhere; the map then starts from the address bar's object.

A graph cannot be opened as a whole, and the nodes of a graph that is neither
documents nor code cannot be listed, because no tool of the endpoint does either. Such
nodes are reached as neighbors. Search hits in code carry the key of their file as a
title until the list of code files was opened once.

What the page and the viewer hold at most is in [Viewer resource
limits](viewer-limits.md). The page's texts for a refusal:

| Text | What to do |
|---|---|
| This page has no access. | open the link of this start in this browser, or restart the viewer |
| This page was opened on another database. Reload it. | a link names another database, or the viewer was restarted on another one |
| The library is busy. Try again. | the endpoint or the viewer has no free slot at this moment |
| This database has no index for finding the passages of a document or file. | the operator applies a schema file to the database, `config/schemas/codebase.yaml` or, with a home map, `config/schemas/home.yaml`. Until then a search hit opens its document, and no text can be read |
| This is too large to show here. | the reply is over the endpoint's limit |
| a text with a code in brackets, such as `(REFUSED)` | the endpoint's own answer. Ask the backend's operator |

## Choose your folders on the page

This page is for choosing what goes into your graph. You do not need the commands
below for it.

**Open it**

1. Start the viewer and open the link, as in [Start the workspace](#start-the-workspace).
2. Press **Choose folders**, at the top of the page.

You see the folders of your home folder. Press **▶** to see the folders inside one.
Tick **Show hidden folders** to see the ones whose name starts with a dot.

**Mark**

Each folder has two boxes.

- **Map** puts the names into your graph. No file content is sent.
- **Embed** also sends the files and reads them, so that search finds them.

A mark counts for all that is inside the folder. You can take one folder out again:
untick its box. A hidden folder, and a folder on another disk, takes no mark from
above. Tick it on its own. Without its own tick, and with no tick inside it, not
even its name goes in. With a tick only inside it, its name goes in, and not the
files directly in it.

Nothing happens while you tick. The line at the bottom, **To do**, says what would
happen.

Your first Ingest makes the map hold **only** what you marked. What was on the map
before and has no mark comes off it. The page asks you first. A folder that your
settings file lists as `closed` keeps its name there. One whose name starts with a
dot does not: it comes off too.

**Ingest**

Press **Ingest**. When something would be removed, a question opens.

The number of files in the question can be a little too high, never too low.

The viewer removes only the files that the question counted, and your backend holds
it to that list. A file that becomes removable while Ingest runs stays, and so does
one that you or somebody else chose again. The line at the end says so. A backend that
is older than this cannot be held to a list: nothing is removed then, and the line
tells you to update it. `hades-viewer map forget` still removes what it lists on such a
backend.

- **No, go back** changes nothing.
- **Yes, ingest and remove** does it. **It is permanent. Only a backup brings it back.**
  See [Deleting is permanent](#deleting-is-permanent).

The question can have two more boxes. Both are off until you tick them.

- **Remove the gone files too**: files that you deleted on your disk, and that the
  database still holds.
- **Remove these documents too, with their links**: documents that stay because
  somebody linked to them. When the file of such a document is gone from your disk,
  tick **both** boxes.

You can close the page while Ingest runs. It goes on while the viewer runs.
While the files are read, it shows how many are done, such as **12 of 38**. A file
that cannot be read is counted only at the end.
If the viewer is stopped in the middle, look at the **Embed** marks again before
the next Ingest.

**At the end**

A line says what happened, for example: **Mapped 12 folders and 6 files. Read 3
files.** When less was removed than the question said, the line says why.

**Marks that changed somewhere else**

The page may say **The marks were changed somewhere else**. Another tab, a command or
your settings file saved them after this page loaded. The page now shows what is saved.
Your ticks that were not saved are gone. Tick again.

**Too many choices**

One database holds at most 500 **Embed** choices. Tick a folder higher up, and untick
fewer folders inside it.

**A mark on a folder that is not there**

The page lists it. If it is on a disk that is not connected, connect it first.
Else press **Take the mark off**.

**Folders that you cannot mark**

- A folder that your settings file names as `private` or `closed`.
- A folder that holds keys: `.ssh`, `.gnupg`, `.aws`, `.kube`, `.password-store`,
  `.local/share/keyrings`, `.mozilla` and `.config/hades`.
- `.claude`, except its `plans` folder and the `memory` folder of each project.
- Build output and ignored folders, such as `node_modules`.
- A folder that cannot be read.

One limit: a folder with keys that was never under a mark, and that you rename or
move into a marked folder, is not recognised.

**Where your marks are kept**

The **Map** marks are two lists in your [settings file](#what-is-private-the-settings-file):
`mapped` and `not_mapped`. The page writes them at Ingest and keeps the file of
before as `map.yaml.before`. `hades-viewer map` follows the same two lists. The
**Embed** marks are kept in your database, as with `map choose`.

**To leave this screen out**, start with `hades-viewer serve --no-folders`.

## Map the home folder

`hades-viewer map` brings a map of your home folder in step with the disk. The map
is in your own database on the backend: one row for each folder and file, with its
name, size and times. It sends no file content: only
[`hades-viewer map upload`](#send-the-chosen-files) and
[`hades-viewer map ingest`](#read-and-forget) do, for the files that you chose.
One run makes one pass and ends. The next run sends only what changed.

```bash
hades-viewer map --mcp-endpoint https://<endpoint>/mcp \
  --identity-dir <identity-folder> --dry-run
```

`--dry-run` shows what a run would send and changes nothing. Take it away to send.
A dry run connects to the endpoint too, because it reads the stored map.

| Option | What it is |
|---|---|
| `--mcp-endpoint` | the endpoint's address, its path included. `HADES_MCP_ENDPOINT` gives it too |
| `--identity-dir` | your [identity folder](#the-identity-folder). `HADES_IDENTITY_DIR` gives it too |
| `--root` | the folder to map. The default is the home folder. A database holds one map, so another folder here **replaces** the map of the one before |
| `--settings` | the settings file. The default is `~/.config/hades/map.yaml`, which may be absent. A file that this option names must be there |
| `--dry-run` | show, and change nothing |
| `--allow-large-removal` | go on when the run takes [more than half of the map](#when-a-run-stops) off it |

No option and no variable takes a token or a key. The backend needs an entry with
the tier `provision` and its own database account, and a database that holds the
collections of `config/schemas/home.yaml`. See
[MCP deployment](mcp-deployment.md#the-home-map).

To map once a day, a timer of your system can start the same command. Name the
settings file there: the run then stops when the file is missing, and does not map
with nothing private. For cron, with the two variables set in the crontab:

```text
0 7 * * * hades-viewer map --settings "$HOME/.config/hades/map.yaml"
```

The default place is always below `$HOME`. `XDG_CONFIG_HOME` is not followed for the
settings file.

### What is private: the settings file

**Only the settings file promises privacy.** What it lists as private or closed is
never sent as described below, and an unclear line in it stops the run. Ignore files
hide things too, but only as a help to keep noise out of the map.

```yaml
# Nothing is sent, not even the name.
private:
- Diary
- Documents/letters
# The name is sent, and nothing from inside.
closed:
- Photos
# A hidden folder, or one on another disk, that is mapped all the same.
open:
- .config/app
```

`private` wins over `closed`, and `closed` wins over `open`.

**Only `private` hides a name.** A closed, hidden, ignored or skipped folder is sent
as one closed row with its own name and the reason.

The file belongs to you or to root, and nobody else can write it (mode 0644 or
stricter). Others may read it. The same holds for the folder that it is in, also when
the file is absent: whoever can write the folder can take the file away. The file, or a
folder on the way to it, can be a link. Then the folder that holds the link must be as
safe, because whoever can write it chooses the file, and a link that leads nowhere stops
the run. Other folders on the way are not checked. If the folder of the file does not
exist, that is a first run without settings. An empty file and a list without a
value stop the run. If no folder is private, write `private: []`.

How an entry is written:

- It is the path of one folder below the mapped folder, with `/` between the parts.
  It is the exact name on disk and not a pattern. `~/Diary`, `$HOME/Diary` and
  `Diar*` stop the run.
- A name that holds one of `* ? [ ] { }` or a backslash has a backslash before that
  character, as in `\[old\]`. So has a `$` at the start, and a first part that is
  only `~`.
- Each entry stands on one line. A comment stands on a line of its own, or after a
  value in quotes.
- A name goes in quotes when it begins with `!` or `&`, holds a space and `#`, or
  ends in a space. YAML drops a space at the end of a name without quotes. The
  run then stops, unless a folder with the shorter name is there too.
- Each entry of `private` and `closed` must name a real folder, in the letters it
  has on disk. A link, a file or a missing folder stops the run. Take the entry of a
  deleted folder off the list. An entry of `open` that names nothing opens nothing.
- `private` and `closed` take no `.git` folder and no `.git/info`, also not under another
  name, because the rules in them hide other names. List the folder that holds the `.git`.
- When a name exists in two Unicode forms on disk, an entry hides the one it spells.

A message about an entry gives its list and its number, and not its name. A private
name is shown in one place: the list of a dry run on a terminal. When that output
goes to a file, it gives the number of private folders only.

What the promise does not cover:

- A private or closed folder is also known by its device and inode, so another name
  for the same folder is hidden too. A copy, a snapshot, or a folder inside it that
  is mounted elsewhere is another folder. So is a hard link to a file inside it that lies
  in another folder: that name is mapped, and the file is sent when it is chosen there. A
  private folder that you may not look at, such as another user's mount, is known by its
  name alone.
- A link elsewhere that points at a private folder is sent as a link, by the link's
  own name and without its target.
- **A folder that you make private after it was mapped** is in the database until the
  next run. That run takes its rows off the map, with everything below it. However many
  they are, they need no `--allow-large-removal`. But a run that stops for another reason
  sends nothing, so look at its message. A backup
  of the database that was made before still holds the names. What was read
  of such a file goes too, as [below](#when-you-make-a-folder-private-or-closed-later).

### What leaves the machine

| | What |
|---|---|
| On every run that finds a change | For a new or changed file: its name, size and times, its device and inode numbers, and whether it is a link. For a folder: its name, birth time and numbers, and whether it is a repository. For a closed folder: the reason too. For a file or folder that is gone: the key of its row |
| Only with `map choose` | The keys of the rows that you name, and your patterns. No path |
| Only with `map upload` and `map ingest` | What is in each chosen file, its SHA-256, and the key of its row |
| Never | What is in any other file. A link's target. Anything inside a closed folder. Any trace of a private folder. The path of the mapped folder and its name, which can be your login name. Owners and permissions. The settings file, and the notices below |

Every client that holds your credential can read every name in the map, an agent's
entry included. So can an operator with root on the backend host, who can also read the
copies of the files that you uploaded.

### What is skipped without a setting

- Hidden folders are closed, and hidden files are left out. Only `open` in the
  settings opens a hidden folder. No ignore file does. With `.config/app` opened,
  `.config` is mapped too and shows nothing but `app`.
- `__pycache__`, `node_modules`, `target`, `venv`, `dist` and `build` are closed.
- A folder on another file system, such as a second disk, is closed, unless `open` names
  that folder itself. With the list `mapped`, as the [folder screen](#choose-your-folders-on-the-page)
  writes it, such a folder needs its own entry there: without one, and with none below
  it, not even its name goes. A btrfs subvolume counts as one. Below such a folder the map stays
  on its disk, so a disk that is mounted deeper down needs an entry of its own.
  **While an opened disk is not mounted, its folder is empty**, and a run takes what it
  held off the map, or stops when that is [more than half of the map](#when-a-run-stops).
- A folder that cannot be read is closed. If the map holds something of it from an
  earlier run, [that stays](#a-folder-that-cannot-be-read-this-time).
- A link is one row and is not followed.
- A name that is not UTF-8 or is longer than 255 bytes, a pipe, a socket and a
  device are counted and not mapped.

### Ignore files: a help and no promise

Three kinds of file hide names: `.hadesignore`, `.ignore`, and git's files. An
ignored file is left out. An ignored folder is one closed row with its name. A name
is ignored when one kind says so, and a `!` takes back only what its own kind hides.
Git's files count only in a repository that is found from the mapped folder down:
`.gitignore`, `.git/info/exclude`, and git's global ignore file.

Do not rely on them for a secret. A rule file in a downloaded folder can take back
what an outer file of its kind hides. What must not be sent goes under `private`.

What the rules do and do not do:

- A line of `.hadesignore` that is in doubt closes the folder that holds the file. At
  the top it stops the run. Such lines are `./x`, `../x`, `a//b`, `~/x`, `$HOME/x`,
  the full path of the mapped folder, white space at the start, `x # comment`, a name
  in quotes, and braces with a `/`, an empty part, or white space beside a brace or
  a comma. A real name of that kind is written with a backslash.
- In `.ignore` and in git's files, `./x`, `~/x`, white space at the start and
  `x # comment` are taken as they stand and hide nothing, as in git.
- `{a,b}` means "a or b" in `.hadesignore` and `.ignore`, at most eight deep. In git's
  files a brace is a plain character.
- A rule matches one Unicode form of a name, the one it spells. Letter case always
  counts.
- A rule file that is a link, a folder, a pipe, a socket or a device, that is over
  1 MiB, or that cannot be read closes the folder that holds it. At the top it stops
  the run. A `.git/info` that is a link or a file does the same.

Where the map differs from git:

- A `.gitignore` in no repository does nothing, and a notice says so. A `.git` or a
  rule file above the mapped folder decides nothing.
- Any entry named `.git` makes git's rules count and marks the folder as a
  repository. Only a `.git` file, or a `.git` folder with a `HEAD`, ends the rules
  from above.
- `info/exclude` is not read when `.git` is a file, as in a worktree or a submodule,
  or a link.
- Git's global ignore file is the one that `excludesFile` names in `~/.gitconfig` or
  `~/.config/git/config`, or else `~/.config/git/ignore`. `XDG_CONFIG_HOME` and
  `GIT_CONFIG_GLOBAL` are followed. Without `HOME` and both of these there are no
  global rules.
- `excludesFile` stands on a line of its own under `[core]`, with a path from `/` or
  `~/` and no comment after it. Any other line with that word stops the run. So does
  a file that it names and that is absent, and a file of these that cannot be read.
- `include` and `includeIf` are not followed, and a notice says so. `excludesFile` in a
  repository's own configuration or in the system's is not read.
- A file that git tracks and a rule matches is left out of the map.
- These lines are left out and counted, where git reads them: one that is not UTF-8,
  one with a class such as `[[:space:]]` or a backslash inside `[...]`, one that ends
  in a tab, one with a NUL or a carriage return inside, and one that ends in an
  escaped space and one more space.
- A `[` that nothing closes is a plain character in the map. In git such a rule
  matches nothing.

As in git, `Secret/*` leaves `Secret` open and sends the names of the folders in it.
`Secret/` closes it.

### A folder that cannot be read this time

A missing right, or a doubtful line in a `.hadesignore`, can keep a run out of a folder
that an earlier run mapped. The map then keeps what it holds of that folder, nothing is
sent about it, and a line on stderr says so. The next run that can read it brings it up
to date. If the folder itself was renamed, its new name is sent.

Privacy goes first. What the settings now list as private inside such a folder leaves
the map all the same, and so does what is inside a folder that is closed now. The run
decides that by the names in the map, because it cannot look into the folder. If you
renamed a private folder inside a folder that you have no right to enter, the run cannot
know, and the old name stays in the map until a run can read that folder.

The same holds when you moved a folder into a private one, and a new folder at its old
place cannot be read. The run does not look inside private folders, so the old names stay
on the map until the new folder can be read.

### Files that the command opens

The map needs names and metadata only. The command opens these files for their
content, and no other file of the tree. `map upload` and `map ingest` also open the
chosen files that the backend does not hold:

- a new file that has the size of a file that the backend has read and that is missing
  now, as [below](#a-file-at-a-new-place),
- the settings file and the files of the identity folder,
- `.hadesignore`, `.ignore` and, in a repository, `.gitignore`, in each open folder,
- `.git/info/exclude`, which is one file inside a hidden folder,
- git's configuration and git's global ignore file, also when their folder is private,
  closed or hidden in the map.

### A file at a new place

A file keeps its row, and with it what was read from it and every link to it, when it is
found again at another place. The run knows a file by its place first, then by the
numbers that the disk gives it. Those change on a new computer, and when a file was
copied and the old one deleted. So a run then compares bytes: it opens each new file
that has exactly the size of a missing one that the backend has read, and makes its
SHA-256 on this computer. With the same hash it is the same file. Its row moves, and
nothing is read again.

The hash is not sent. `hashed` in the summary counts these files and their bytes. A dry
run opens none of them, and counts how many a run would open. An empty file is never
matched this way, and neither is a file that your settings make private or closed now:
what was read of it goes, also when there is a copy of it somewhere else. When several
files have the same bytes, those with the same name belong together first.

### What you are told

Before the first connection the command writes to stderr which settings file was
read or that there was none, how many entries are in force, what was walked, and a
notice for each rule file that may not do what it is meant to do. A notice gives a
place and a line number and never the text of the line. It stays on the machine. At
most 100 are shown. The summary goes to stdout as one JSON object that holds numbers
and no names. Its `content_bytes_sent` is always 0. An upload has a count of its own.
`copies_left` is true when the backend could not yet remove all [copies](#send-the-chosen-files)
of files that left the map. `taken_back` and `readings_left` say the same of what the
backend had read, as below.

### When you make a folder private or closed later

**This deletes from the system, and [it is permanent](#deleting-is-permanent).** The next `hades-viewer map` takes back what the backend has of it, without another
command: the names of all rows below it, the kept copies, and the text, chunks,
vectors, symbols and pictures that were read from its files. For a private folder its
own name goes too. That also holds for a file in it that you had deleted before, and
whose reading was still there. The command sends the keys of the rows and the word
`private` or `closed`, and no name.

`taken_back.readings` is the number of files whose content the backend had read, and
`taken_back.links_cut` the number of links that a person or an agent had made to them.
Those links stay, with their notes. Their end at the file gets a key without a name and
leads to nothing. Workspaces and guided readings lose the name in the same way. **What you
or an agent wrote yourselves can still name the file or quote it**, for example the text of
a link, a note or a node. HADES cannot know that, so look there yourself. `readings_left` is true when the backend could not
remove everything yet, for example because it was reading. It goes on by itself.
`names_left` is there and true when the text is out and a part of a file's name is still
in something that you or an agent wrote. That is tried again too. A very long history of a
workspace cannot be rewritten at once, and keeps the name.

A slip in the settings can take back a lot. A dry run says how many files that were read
would lose their text (`would_take_back`). A real run says it before it sends, when it is
100 files or more, or most of what was read. It does not stop for that: private always
wins.

What was read of a file stays when the file was only deleted, or is not chosen any
more. An ignore rule, and a hidden folder that you take off `open`, take names off the
map and are no promise of privacy: only `private` and `closed` in the settings file are.

**When you move a file into a private folder, its name and its text stay in the graph.**
The run does not look into that folder, so for the map the file is deleted. The run tells
you: at its end `hades-viewer map` says how many files that were read are gone, whether
they were deleted, moved or hidden. The number is `gone_and_read` in the summary, and it
is told on every run until you decide. [`hades-viewer map forget`](#read-and-forget) lists
just these files by name, and `hades-viewer map forget --yes` removes their names and
their text. Or make the old place of the file private for one run: then the run takes it
back by itself.

A dry run adds the folders directly in the mapped folder:

```text
Settings: read from /home/reader/.config/hades/map.yaml.
  Entries: 2 private, 1 closed, 0 open.
Walked: 8 folders (4 closed), 4 files (0 links).
What the map holds of each top folder once a run is through:
  closed   .config            its name only: a hidden folder
  open     Documents          its name, and 1 folder and 2 files below it
  closed   Photos             its name only: closed in your settings
  open     notes              its name, and 1 folder and 1 file below it
  open     old                its name, and 1 folder and 0 files below it
  private  Diary              nothing, not even its name
  private  Documents/letters  nothing, not even its name
  And the names of 1 file beside these folders.
With each name the map holds size, times and the two numbers by which the disk knows the file. `hades-viewer map` never sends what is in a file. `hades-viewer map upload` sends the files that you chose.
Database: laptop.
The stored map holds 18 entries now. A run would make these changes to it:
        0 new       not on the map yet
        0 moved     renamed, or in another folder now
        1 changed   edited, or closed or opened since
        6 gone      taken off the map: no longer found, or no longer allowed on it
        0 returned  was gone, and is there again
This was a dry run. Nothing was sent, and no run changes a file on this computer.
```

### When a run stops

The exit code is 0 only when the run finished. A run that is cut short leaves a valid
map, and the next run sends the rest.

- **The run would take more than half of the entries off the map**, and at least five,
  or the mapped folder is empty and the map is not. Likely causes are a disk or network
  folder that is not mounted, a `--root` that is not the folder mapped before, or a large
  folder that was deleted or is ignored now. Nothing is sent. Look with `--dry-run`,
  which says that a real run would stop. When new files have the size of missing ones
  that were read, only a real run opens them to see whether they are the same. The dry
  run then says that the stop depends on it (`stop_depends_on_bytes`). If it is meant,
  add `--allow-large-removal`. Entries that leave because the settings now make them, or a folder above them, private
  or closed are not counted. The half is half of the others. A
  wrong folder that holds half of the old map or more is not noticed.
- **A folder of the map went away during the walk**, because it was moved, replaced or
  deleted. Start the run again. A temporary folder that is not on the map stops nothing.
- **The system refuses to show an entry**, for example another user's mount. In the
  mapped folder itself this stops the run, and the message names the entry. Deeper, it
  closes the folder that holds the entry, and a notice says so. What the map holds of that
  folder stays as it is. List the mount under
  `private` to map the rest.
- **A folder gives another error**, for example a dead mount or a path that is too
  long. The run stops, because a map without that folder would report as gone what is
  still there. A network folder that does not answer can block the walk without end.
- **One folder is met at two places.** The tree changed during the walk, or the folder
  is mounted twice.
- **A private or closed folder was replaced during the walk.** Start the run again.
- **The backend refused three batches in turn**, or the stored map changed each time it
  was read. Another run may be under way.

After a restart some file systems have another device number. The next run then sends
one change for each entry, and no key changes.

### The identity folder

It is the folder that
[MCP deployment](mcp-deployment.md#client-certificates) describes. The `map` command,
with `choose` and `upload`, reads all four files from it, and `serve` and
`conversations` do the same. With `client.crt` and
`client.key` the front end presents the certificate. With neither it presents none, which
works only while the backend's entry lists none.
[A user for the mapper](mcp-deployment.md#a-user-for-hades-viewer-map) has the steps.
Before it connects, it checks:

| What | It must be | If not |
|---|---|---|
| the folder | a folder that belongs to you or to root, and that nobody else can write | someone else could put another `endpoint.crt` there and receive your token. Set mode 0700 |
| `client.token` | a regular file of yours or root's, no link, with no permission for group or others, at most 8 KiB, one line of printable ASCII without spaces | the token could be read or replaced. Set mode 0600 |
| `endpoint.crt` | a regular file of yours or root's, no link, that nobody else can write, with at least one certificate in PEM form | another server could be trusted. Set mode 0644 |
| `client.crt` and `client.key` | both or neither. Regular files of yours or root's, no links. Nobody else can write the certificate, and the key has no permission for group or others. The first certificate is the one made for the key | the key could be read, or another client's certificate presented. Set mode 0600 |

The folders above the identity folder are not checked. The connection is TLS 1.3 to a
server that proves it holds the key of a certificate in `endpoint.crt`. No error shows
the token or the key.

## Choose and upload

Choosing says which files of the map are to be read. `hades-viewer map choose` stores
your choices in your own database:

```bash
hades-viewer map choose ~/Papers                                 # everything below it
hades-viewer map choose ~/Documents --pattern '*.pdf' --pattern '*.md'
hades-viewer map choose ~/Documents/old --exclude
hades-viewer map choose ~/Documents/old --remove                 # take the choice back
hades-viewer map choose                                          # list the choices
```

It takes the [options of `map`](#map-the-home-folder), before or after `choose`, but no
`--dry-run` and no `--allow-large-removal`. The list goes to stdout as one JSON object.

- A path is a folder or a file that is in the stored map, so run `hades-viewer map`
  first. The command finds its row on this machine and sends the key of the row. **The
  path is never sent.** When one path is refused, nothing is sent.
- A path is taken as text. One with `..`, or outside the mapped folder, is refused, and
  a link in it is not followed.
- What your settings make private cannot be chosen. A choice from before can be taken
  back with `--remove`.
- A pattern is matched against file names, with `*` and `?` and without regard to letter
  case. Put it in quotes, or the shell expands it. Only a choice on a folder takes any,
  at most 16.
- A choice belongs to the folder or the file and not to its path. It stays when you
  rename it, and it covers what is added to the folder later.
- `--remove` takes both rules off a path. A new choice replaces the one with the same rule.

The nearest place at or above a file that says something about its name decides:

| At that place | The file is |
|---|---|
| an `--exclude` with no pattern, or with one that matches | not chosen |
| else a choice with no pattern, or with one that matches | chosen |
| else a choice whose patterns do not match | not chosen |
| else only an `--exclude` whose patterns do not match | decided by the next place above |

A file for which no place decides is not chosen.

### Send the chosen files

```bash
hades-viewer map upload --dry-run     # how many files and bytes a run would send
hades-viewer map upload
```

A run first brings the map in step, as `hades-viewer map` does. Then it sends each
chosen file that the backend does not hold yet, one after the other, in parts of at most
8 MiB. The backend checks the SHA-256 of the whole file before it keeps the copy. A
second run sends only what is new or changed. It takes the options of `map`.

**The settings file counts at the moment that a file is read.** It is read again before
each file is opened and before each part is sent. When a folder has become private,
closed or hidden since the file was chosen, nothing more of its files is sent, and the
run says how many it kept back. When the settings are in doubt then, or the file is
gone after the run has read it once, the run stops. What the run had sent already of
such a folder is on the backend until the next `hades-viewer map`. That takes its rows
off the map, and the backend removes the copies right after. For a private or closed
folder it also removes what it read of them. What it read of a hidden one stays.
When it could not remove them all, the run says so on
stderr and its summary has `copies_left: true`. The backend then tries again by itself,
for about seven hours, and at each of its starts. The ignore files count only for the
map pass at the start.

Only a file that this run found is opened, whatever the backend asks for, and only by
going down from the mapped folder without taking a link. When the file or a folder above
it was replaced or edited since, it is not sent, and the next run sends it.

The backend compares its copies with the map after each start. When a copy was lost, for
example with a disk, the file is wanted again and the next upload sends it.

What is not taken: links, sound and video files, files of a type that HADES cannot read,
and files over the endpoint's limit. The backend's copy of a file that is no longer
chosen is removed later, when room is needed, and not at once.

The summary goes to stdout as one JSON object that holds numbers and no names:

| Field | What it counts |
|---|---|
| `map` | the summary of the map pass |
| `chosen`, `kept_before` | the chosen files, and those that the backend held before the run |
| `sent` | `files` and their `bytes`, and the `calls` that were made |
| `taken_without_bytes` | files whose bytes the backend held already, and empty files |
| `not_taken` | files that the backend does not take |
| `changed`, `not_here`, `unreadable` | wanted files that changed during the run, that this run did not find, and that cannot be read |
| `withheld` | wanted files that your settings came to keep here during the run |
| `failed` | wanted files that the backend did not take, for a reason of its own |
| `content_bytes_sent` | every byte of a file that left the machine |
| `would_send` | in a dry run only: `files` and `bytes` at the most. New files that are not on the map yet are not in it |

The exit code is 0 only when the run finished and the five counts from `changed` to
`failed` are 0. In a dry run they do not matter. The files that changed, that cannot be
read and that failed are named on stderr at the end, up to 20 of each, also when the run
stopped. A name that your settings made private during the run is not among them.

While the backend is busy, a call is made again after 2, 5, 10 and 20 seconds. A file
that it then still does not take is counted as `failed`, and the run goes on with the
next one. A run stops only for what concerns every file: no room for the user, no copies
kept, no access, a backend that does not know the call, no connection in four tries, no database, settings in doubt, or five
files in a row that failed. The next run goes on from there.

### Read and forget

```bash
hades-viewer map ingest --dry-run     # what a run would send, and what it would read
hades-viewer map ingest
hades-viewer map ingest --again       # read every chosen file again
```

A run does what `map upload` does. Then it asks the backend to read the chosen files into
the graph, waits for the end, and starts the next job while files are left. The backend
reads in a job of its own. A line on stderr names the job. When you stop the program, the
job goes on, and a later run reads what is left. When the connection fails, the program
asks again, five times in a row at most, and then ends with the name of the job.

Only what is new or changed is read. `--again` reads everything once more, for example
after the backend got a better reader. Nothing is read when the upload stopped, for
example because there is no room. While another read of your files runs, the backend
answers `busy`, and the run stops.

The summary is one JSON object. `upload` is the summary of `map upload`, and `read` holds:

| Field | What it says |
|---|---|
| `rounds` | how many jobs ran |
| `documents`, `code` | files that were `read`, and files that were `unchanged` because the graph held their content already |
| `failed`, `failed_total` | the files that could not be read, each with its `key`, `reason`, `detail` and `place` in your home folder. This computer adds the place. A file that your settings came to hide during the run has none |
| `needs_bytes`, `left` | after the last job: files whose bytes the backend does not hold, and files that still wait |
| `drifted`, `not_read` | files that changed, or that were taken back, while a job ran. The next run reads them if they are still chosen |
| `copies_removed` | copies of files that are no longer chosen |
| `withheld` | what your settings made private or closed during a job, and the backend removed at its end |

In a dry run `would_read` stands in place of `read`, with the backend's counts. The exit
code is 0 only when every chosen file was sent and read. Files that failed are named on
stderr too, up to 20.

A file that could not be read is named again by each `map ingest`, and the exit code stays
1. It is tried again when it changes, or with `--again`. A file that failed because a
service was away is tried again by the next run. The reason `stopped` means that the
reading process ended at this file, for example for lack of memory. When it ended while
it made the links between the files of a project, that is said, and the project is tried
again after a day.

```bash
hades-viewer map forget                # list, and remove nothing
hades-viewer map forget --yes          # remove what was listed
```

`map forget` is for what stays in the graph after its file is gone: deleted, moved to
where the map does not look, or hidden from it by a rule. These are the files that
`hades-viewer map` counts at its end. The list names each with its last place. With `--yes`
their text, chunks, vectors, symbols and pictures go, and their names leave the map. It
never asks, and [it is permanent](#deleting-is-permanent). Run `hades-viewer map` first,
because `map forget` knows only what the last run saw.

| Option | What it does |
|---|---|
| `--yes` | remove, in place of listing |
| `--with-links` | also remove what a person or an agent has made a link to. Without it such a file is listed and stays. The links are kept and lead to nothing, and the name of a gone file goes out of them |
| `--not-chosen` | also take the files that are still there and that no choice covers any more |

A chosen file that is there is never touched. Only your own login can read and forget. An
agent of yours is refused.

### Deleting is permanent

**What HADES deletes from the system is gone for good. There is no undo and no trash. The
only way to get it back is a backup of the system that was made before the deletion.
Without a backup it cannot be recovered.**

These delete:

- `hades-viewer map forget --yes`. It does not ask again.
- A file or folder that you make `private` or `closed` in the settings file. The next
  `hades-viewer map` takes it out by itself, and does not ask. The next
  `hades-viewer conversations` does the same with your
  [conversations](#read-your-claude-conversations) in that folder.
- `hades-viewer conversations forget <id> --yes`. It does not ask again.

Look first. `hades-viewer map forget` without `--yes` lists what would go, and
`hades-viewer map --dry-run` says how many files that were read would lose their text.

- **Your own files are never touched.** HADES deletes what it holds: the text, the
  vectors, the kept copy and the names. A file that is still on your computer can be read
  again when it is on the map and chosen. If you deleted the file too, HADES held the last
  copy, and only a backup has it.
- **Links do not come back.** A link that you or an agent made to the file stays, with its
  end leading to nothing. Reading the file again does not connect it.
- **A backup that was made before still holds what you deleted,** also a file that you
  made private. It is there until that backup is removed. Ask the person who runs the
  backend how long backups are kept, and whether there is one.
- **A backup brings back a whole database, not one file.** It is restored beside the
  current one, under a new name. The [backup guide](operations/backend-backup-restore.md#4-restore-one-database)
  says how.

## Read your Claude conversations

`hades-viewer conversations` puts your talks with Claude Code into your own database. A
search then finds why something was decided, and when. **It takes secrets out of the text,
and that is a net and not a promise.** A password in plain words, such as "my password is
the name of my dog", stays in the text. **The settings file is the promise.** Nothing is
sent of a conversation that was in a folder which you made private there.

### The first run

Your own database needs the collections of `config/schemas/home.yaml`, and `hades-viewer
map` should have run. Then look before you send:

```bash
hades-viewer conversations --dry-run        # how much would be sent of each session
hades-viewer conversations --show <id>      # the clean text of one, on your screen
hades-viewer conversations                  # send
```

`<id>` is the id of the session, as the dry run shows it. `--show` asks no backend and
changes nothing. Read one or two conversations that way, best those in which you set up
an account.

A second run sends only what is new. When a conversation grew, only the parts that changed
are sent. Nothing runs by itself: a conversation is in the database after you start the
command.

`--mcp-endpoint`, `--identity-dir`, `--root` and `--settings` are the same as for
[`hades-viewer map`](#map-the-home-folder).

### The two settings

They stand in the [settings file](#what-is-private-the-settings-file) of the map, beside
`private`, `closed` and `open`:

```yaml
private:
- Diary
# Files that hold secrets. Their values are taken out of every conversation.
secrets:
- ~/.config/app/token
- /etc/app/key
# Where Claude Code keeps its sessions. This is the default.
conversations: ~/.claude/projects
```

- A file in `secrets` holds one secret on each line, or lines such as `NAME=value`. It is
  read at each run. Its values are not sent, shown or stored.
- Quotes, a comment and a `;` around a value do no harm. Of a line in another form each
  word of 8 or more characters is taken for a secret, and goes out of your talks too. So
  keep ordinary words out of such a file.
- A line can hold several values, as a list, a `DSN` or an `export` line does. Each one
  behind a name such as `password` is taken.
- The file belongs to you or to root, nobody else can write it, and it is no link. It
  has at most 64 KiB. A file in JSON form is refused.
- A named file that cannot be read stops the run. So does a value of fewer than 8
  characters, because it would take ordinary words out, and a value that is only a word
  such as `password`, or in a list the name of a secret such as `DB_PASSWORD`, because it
  cannot be protected. The message names the line and not
  the value.

### What goes in, and what stays out

| Goes in | Stays out |
|---|---|
| what you typed | the output of commands, and what is in files |
| the written answers of Claude | the inner notes of Claude ("thinking") and pictures |
| the last report of each helper agent, marked as a helper report | the other steps of helper agents |
| the title, the project, the branch and the times | messages of other sessions, notices and summaries made by the program |
| links to files on the map that were changed or read, and to pull requests | the paths of those files |

What you or Claude wrote *about* a file or an output is text, and goes in.

These are taken out of the text, the titles and the branch names:

- **Names of private and closed folders**, and the paths below them. `[private file]`
  stands there. Nobody can see where a file name with spaces ends. So **the rest of the
  line goes too**, up to a closing quote or one of the signs `` ` `` `<` `>` `|`. Ordinary
  words behind such a path are lost.
- **The values of the files in `secrets`**, also in the forms that JSON, HTML, a shell, web
  addresses, base64 and hexadecimal give them. `[secret removed]` stands there.
- **Secrets of a known shape:** private key blocks, tokens of well known services,
  passwords in web addresses, `Authorization` and `Cookie` lines, and passwords in the
  calls of common programs such as `mysql -p` and `curl -u`.
- **What stands after words** such as `password:`, `DB_PASS=`, `pw` or `token is`, also on
  the lines below them, in a list, or in that column of a table. Without a sign or a quote
  between them it goes only when it has letters and digits.
- **Long random strings** close to such a word.

A sentence about a secret stays, as in "Secrets: we keep them in files". A path, a small
number behind a name such as `max_tokens`, and code such as `config.password` stay too. A
word with letters and digits in such a sentence goes.

These stay, because nothing shows what they are:

- a password in plain words with no sign such as `:` or `=` before it, as in "the password
  is sunshine", and one in a sentence, as in "password: sunshine for the test server"
- the second one of two passwords in one sentence
- every word but the first of a password with spaces, unless it stands in quotes or on a
  short line that begins with `Password:`, `wifi password:` or `DB_PASSWORD:`
- a secret whose word comes only after it, as in "New one: …, that is the root password"
- a password that looks like code, such as `config.password` or a word with something in
  brackets at its end
- a random string with no such word near it, as in `KEY=…` or a program's `-p…`, a short
  code such as a PIN, and a secret that is spread over two messages
- a cookie outside a `Cookie:` line
- a secret that no file in `secrets` holds, written in base64 or as in a web address

Some names of private folders stay too:

- the name of the folder alone, as in `cd Secret` or in what `ls` prints
- a file name alone, as in `cd ~/Secret` and then `cat tax.md`
- a path that begins at another folder, such as `../Secret/x.md`
- a folder in braces or put together by a program, such as `~/{Secret,demo}` or
  `join(home, "Secret")`
- a path as Windows writes it, with backslashes
- a name with two spaces in place of one, or broken over two lines
- another name of the folder, by a link or a mount, when it stands in a text
- a name in which a letter such as `é` is stored in another way than in the settings file
- when you make a folder private later: a name of more than five words

If you know that a secret was in a talk, put its file into `secrets`, or keep the
conversation out.

Sometimes too much goes: a name behind `token:` in a line of code, or an example such as
`password: changeme`.

### Which conversations are kept out

A conversation stays on your computer when it was in a private or closed folder, even for
one message. The same holds for a hidden folder that `open` does not name. A private
folder that a mount shows at another place is known too, but not a mount of a folder deeper
inside it. The run says how many it kept out, and not which.

### What was held back stays held back

A change of your settings never sends what they held back before. You can take a folder
off the list because it is gone or has a new name, and you can change a secret in its
file. The old words stay on your computer all the same.

- A conversation that was kept out stays out. The run says how many there are.
- A secret or a path that was taken out of a message stays out of it. The program keeps
  the place in the message, and not the secret.
- If the text of such a message changed since, the whole message is left out and counted.

`hades-viewer conversations --again <id>` ends this for one conversation. It then goes by
your settings of now. `<id>` is the name of the session file without `.jsonl`.

This holds for what a run has seen. If you change a secret, or take a folder off the list,
before the first run, the program cannot know the old one. A talk that names the old one
later is new too.

### The links to files

A link says that a part of a talk changed or read a file. It has two limits:

- A file that a shell command changed gets no link. The session holds no path for it.
- The file has to be on the map. A file in a temporary folder, a closed folder or a
  deleted copy of a project gets none.

The link leads to the file and not to its name. It stays when you rename the file and run
`hades-viewer map`. When you put a new file at the old place, new messages link to the new
file. The old messages keep their link to the old one.

### Search in one project

A search can take a filter. `project` is the name of the folder in which the conversation
began. The tool `db_query` takes `{"project": "demo"}`, and
`{"kind": "conversation"}` for conversations only. `{"speaker": "talk"}` leaves the
reports of helper agents out. Each hit shows its date. Two folders of the same name
count as one project.

### When you make a folder private later

The next `hades-viewer conversations` takes out what it sent before, and it does so before
it sends anything. `hades-viewer map` does not do this.

- Conversations that were in the folder go, also when their session files are deleted.
- A part that only names the folder is removed and sent again without the name. When its
  session file is gone, the part is removed and stays away.

[It is permanent](#deleting-is-permanent). A file that you add to `secrets` later works in
the same way: a part with the secret in it is removed first, and then sent again without
it. That works only for sessions whose files are still there. For an older conversation,
use `forget`.

### Take a conversation out

```bash
hades-viewer conversations forget <id>          # say what is there, and remove nothing
hades-viewer conversations forget <id> --yes    # remove it
hades-viewer conversations --again <id>         # send it anew
```

`<id>` is the id of the session, or the `conversation` that a search hit shows. `--yes`
removes the text, the passages, the vectors and the links. It does not ask again, and
[it is permanent](#deleting-is-permanent). Later runs leave the conversation out. It comes
back only with `--again`, and only while its session file is there.

The database keeps a mark of it: one row that holds the id of the conversation, with no
text, title, project or date of yours. (The database gives every row a revision number of
its own, from which the time of writing can be worked out.) HADES refuses the
conversation as long as the row is there, also when
[the record on your computer](#the-record-on-this-computer) is lost, and `--again`
removes the row before it sends. What your settings take out leaves no row, and
neither does `forget` for a conversation that your settings keep on this computer. A database
from before this has no place for the mark: the command says so, and then
`hades --db <database> schema apply config/schemas/home.yaml --force` on the backend
host and `conversations --recheck` write it.

A session that goes on from it holds the same messages again, up to the last one. The next
run takes that one out too, and names it. `--again` with its id sends the rest of it. When
the file of such a session is gone, the program cannot see that, and you have to use
`forget` for it. A session that branched off earlier stays, and so does one that was there
before.

Claude Code deletes old session files by itself after some time. That removes nothing from
your database, which then holds the last copy.

### The record on this computer

`conversations.json` in your [identity folder](#the-identity-folder) says what was sent. It
holds ids, hashes, folders, places in messages and short pieces of cleaned text around
paths. No secret that was taken out is in it. Only you can read it. It never goes to the
backend. Leave it where it is.

When it is lost, the next run asks the backend what is there, and sends nothing twice.
It learns from the marks what you took out, and does not send it. A session that goes on
from such a conversation is taken out too. One that the database holds, and that does not
go on from it, keeps the messages that they share. Parts that it cannot check stay in the
database, and the run says how many. Three things are lost with the record:

- What was held back before. **The next run knows only your settings of now.** A secret or
  a folder that they no longer name is sent. So put the old entries back first, where you
  can.
- What the program knew of conversations whose session files are gone. A folder that you
  make private after that does not take them out. Use `forget`.
- Links to files that were renamed since. Their parts are sent again without them.

After that, a link of yours to a part can lead to other text of the same talk.

The record belongs to one database. With another database, use another identity folder.

### After a restore

The record on this computer knows nothing of a restore. When your database came back from
a backup, or was emptied, run this once:

```bash
hades-viewer conversations --recheck
```

It asks the database about every conversation. What you took out or made private since the
backup is removed again, and what is missing is sent. The marks of what you took out on
this computer are written again. A mark that the backup holds and that you lifted since is
kept: that conversation stays out until you run `--again` once more. A session whose file is gone cannot
be sent. The run says how many parts it cannot check. Nothing does this by itself.

`--recheck` also works when the database came back under a new name.

### When something goes wrong

- **One session cannot be read.** It is named with the reason, the others go on, and the
  exit code is 1.
- **A session file lost messages that the database holds.** It is named, and what is
  stored stays as it is. To replace it, use `forget --yes` and then `--again`.
- **One part fails.** The others go on, and the next run tries it again, after the new
  ones. After three failures in a row in one conversation, the run goes on to the next
  conversation. After five conversations in a row that failed, the run stops.
- **The database or the connection is away.** The run stops. Start it again later.
- **A removal fails.** Every other removal is still tried, and the next run tries it again.
- **The map cannot be read.** What has to go is removed all the same. Nothing is sent, and
  the exit code is 1.
- **The settings file changes during a run.** The run stops. Start it again.

The summary goes to stdout as one JSON object. It holds numbers and no names.

### Notes and plans of Claude

These are ordinary files, and `hades-viewer map` brings them in. Their folders are hidden,
so name them under `open`:

```yaml
open:
- .claude/plans
- .claude/projects/<project>/memory
```

Then run `hades-viewer map`, and choose the same folders with
[`hades-viewer map choose`](#choose-and-upload). Name these folders and not `.claude`
itself, which holds your login too.

## Focused validation

```bash
cargo test -p hades-frontend
cargo clippy -p hades-frontend --all-targets -- -D warnings
node crates/hades-frontend/web/tests/workspace.test.cjs
```

`cargo test` runs the real program against a stand-in for the endpoint, with no
`hades` on its `PATH`. The Node tests run the real page against a fake network:

```bash
node crates/hades-frontend/web/tests/viewer-start.test.cjs
node crates/hades-frontend/web/tests/open.test.cjs
```

The browser test is optional and needs Chromium and Node 22 or later, and no package.
It starts the program, the stand-in and a headless browser with a new profile folder,
and opens the printed link. It checks the click paths, the page's policy header, the
layouts, and that every request goes to the viewer. `BROWSER_SHOTS` names an existing
folder for pictures:

```bash
CHROMIUM_PATH=/usr/bin/chromium cargo test -p hades-frontend \
  --test viewer_without_hades the_page_works_in_a_browser -- --ignored --nocapture
```

## Adopted direction: guided reading

Owner decisions recorded on 2026-10-17. This section retains the adopted design
and original implementation sequence. The current implementation and its limits
are recorded in [Guided document reading](guided-reading.md). These decisions
supersede the previous embedded-chat recommendation.

The workspace supports deliberate reading and development of theory. Claude Code
runs in its own terminal. HADES supplies shared references, durable pin sets,
reviewable proposals, and current focus. Pins do not move the user's view.
No interpretive note or substantive relationship becomes accepted knowledge
without user acceptance. Mechanical source archiving, extraction, and indexing
are allowed.

### Human-led reading and node boundaries

The [PDF layout probe](archive/pdf-layout-probe.md) records the initial extraction and
browser-selection evidence, remaining anchor work, and reproduction commands.

The human identifies important passages by highlighting and classifying them.
The agent may then propose connections to existing graph objects, showing the
source passages, proposed relationship, and any inference or uncertainty. A
proposal becomes accepted knowledge only after the human reviews it.

IS and IS-NOT boundaries are general node semantics, not a Bastion-only rule.
Each node states what it represents and excludes in the context of its source.
Store the source revision and evidence with each boundary statement, preserving
whether it is source-stated or proposed and whether the human accepted it.
An unstated boundary remains explicitly unresolved; do not invent an exclusion
to complete a field. A source's candidate or qualification remains visible.
Cross-document equivalence requires comparing these contextual boundaries,
not just matching labels. Existing imported nodes require review, not an
automatic rewrite to satisfy this new convention.

Highlight colors express semantic labels defined by a versioned palette. Show
text labels as well as color. Creating, recoloring, or removing a highlight
records a new event. The proposed node or relationship is a separate revisioned
object, and the human reviews its endpoints and evidence before acceptance.
The event history retains the human selection, model draft, human edits, and
acceptance as distinct contributions. Acceptance does not erase model origin.

### Architecture and ownership

New importer and workspace operation logic belongs in `hades-core`. The CLI stays
as a thin interface, including administration and recovery. A HADES service owns
pins, proposals, and focus. The viewer will use the daemon's Unix-socket protocol
instead of launching a CLI process per poll. This deliberately supersedes the
CLI-only integration rule for that future work. The current Unix daemon serves
one database, so guided reading initially uses the theory database. Start with
scoped polling; common-write-layer change publication comes later.

Extraction moved to the Rust `hades-extractor` in s8, reversing the earlier
direction to keep it in the Python Docling service, which s9 removed. Layout
preservation will be an additive change to `hades-extractor`'s reading view and
the extraction proto. Do not add agent hosting, credentials, and chat execution
to the viewer. Version the pin, focus, and proposal formats for later ODE integration.

### Source and review contracts

Own graphable documents use a mechanical importer for headings, glossary,
keywords, illustrations, and declared references. The October 16 script is a
fixture, not the importer. Exclude interpretive assertions unless supplied and
reviewed. Follow `docs/graphable-document-ingestion.md` for revision-scoped
identities and source preservation. Mapped, embedded, and searchable are distinct
states.

External PDFs use guided reading. For text, anchor accepted notes to the immutable
source hash, page, exact quote, and surrounding text from the browser's PDF text
layer, following the W3C Web Annotation selector approach. Docling boxes assist
outlines and spoken-reference resolution; accepted text notes do not depend on
an extractor's element numbering. Figures use page, box, and caption. Ambiguous
or missing matches must remain visible rather than silently moving an anchor.

A proposal has its own revision. Acceptance writes exactly the reviewed revision,
is retry-safe, returns created IDs, and preserves model origin and reviewer
attribution. Guided-reading Claude Code permission settings deny
`mcp__hades__kg_add_node` and `mcp__hades__kg_add_edge`: the agent proposes, and the
HADES service performs the accepted write. This guards against accidents, not
hostile processes. Persistent pins and decisions remain separate from accepted
knowledge; the persistence backend is still open.

Before shipping browser write routes, require a custom header and an Origin
check, use restrictive CORS, and check `Sec-Fetch-Site` where present. Plain-HTTP
LAN browsers may omit Fetch Metadata. Read the viewer password directly from a
file. Native MCP authorization remains separate from browser-origin checks.

### Implementation order and completion criteria

1. Correct the stale server security comment and merge the tested reading
   workspace after addressing its outstanding review findings.
2. Implement the mechanical importer in `hades-core`. Verify identical input
   adds nothing, a new version preserves old rows, conflicting content under an
   existing identity is reported, and interrupted imports resume safely. Run
   end to end on one real graphable document in an isolated database.
3. Only after step 2 completes, compare Docling boxes with pdf.js text selection
   on a two-column paper, an equation-heavy page, and a figure with a split caption.

Pins, focus, and the PDF reader follow this weekend's work. Favor installation,
resource use, and recovery that work for early student users on unfamiliar
machines, including a single RTX 3090. Keep deployment-specific settings local.

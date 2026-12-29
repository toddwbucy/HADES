# Knowledge workspace

H.A.D.E.S. stands for **Human Augmented Data Exploration System**.

The `hades-frontend` crate provides a local reading workspace over existing HADES
graphs. It combines a document outline, glossary, source reader, graph exploration,
and semantic search. It calls the `hades` CLI and depends on no other HADES crate.

## Start the workspace

Build the viewer and provide an explicit database:

```bash
cargo build -p hades-frontend
hades-viewer serve --db research --hades-bin hades --bind 127.0.0.1:8088
```

Run the built binary from Cargo's configured target directory, or install it with
`cargo install --path crates/hades-frontend`. The CLI inherits the server process's
configuration and credentials. Set `HADES_CONFIG` explicitly when using a checkout
configuration and supply credentials through the existing environment.

Open `http://127.0.0.1:8088/?db=research&graph=workspace`. Replace the example
database and graph with existing names. Repeat `--db` to allow additional databases.
The existing viewer authentication and host restrictions apply to every API route.
Omitting all `--db` flags discovers the databases accessible to the configured
credentials at startup. An explicit repeated list keeps a chosen default first
and limits the picker to those databases. Launch settings stay local.

## Read, search, and share references

- **Outline** follows `contains` edges between nodes with `attrs.type` equal to
  `document` or `section`. Source positions order siblings when available.
- **Glossary** lists `concept` and `unresolved_keyword` nodes. Equal labels do not
  merge distinct objects. **All objects** also exposes other node types.
- **Read**, **Split**, and **Graph** change the central view. The reader displays
  stored text literally, including Markdown and equations. It does not execute
  source HTML or fetch referenced illustration files.
- **Layout** offers Auto, Wide, and Compact. Wide places the reader and graph
  beside each other and gives the context pane more room on large displays,
  including 3840-by-2400 monitors. The preference survives reloads in this browser.
  Smaller windows retain the responsive layout, including when display scaling
  reduces the browser's usable width.
- **Search** selects the Documents (`default`) or Code (`codebase`) retrieval
  profile. Search covers that profile in the selected database, not just the
  displayed graph. It requires completed embeddings and a working embedder.
  Saving an authored graph node alone does not make it searchable.
- A search result resolves its actual stored chunk ID. Its connections can lead
  back to source sections when ingestion created those links. If no unique chunk
  resolves, the result opens its parent document or file.
- Select an object or inspect a relationship, then add it to the context tray.
  Selecting text in the reader first supplies that exact excerpt. Copy the packet
  into an agent conversation. It includes database, graph, object IDs, edge
  endpoints, and available source versions, hashes, and locations.

The tray holds at most six references, each with an excerpt of up to 1,200
characters, and caps the serialized packet at 12,000 characters. Truncation is
explicit. The tray lives only in the tab's memory. A copied view link restores
the selected node or edge in the workspace, subject to current access and existence.

## Guided document reading

The separate `/reading` desk now implements guided reading through a scoped daemon
connection. See [Guided document reading](guided-reading.md) for setup, controls,
format fidelity, persistence, and validation. The graph workspace described above
retains its CLI-backed read-only API. Its copied tray is separate from the reading
desk's durable focus and pins.

## Current graph-workspace boundaries

This slice is read-only. Editing, embedding submission, job progress, durable
conversation sessions, automatic agent notifications, and live change subscriptions
remain future work. Copying a reference does not trigger agent execution. Use
**Reload** to refresh changes made through MCP or the CLI.

The library and connected-object lists describe the loaded graph slice. Partial
snapshots remain labeled. Expand nodes or increase the load limit to see more.
Late search and expansion responses are discarded after database or graph changes.

## Map the home folder

`hades-viewer map` brings a map of your home folder in step with the disk. The map
is in your own database on the backend: one row for each folder and file, with its
name, size and times. It sends no file content: only
[`hades-viewer map upload`](#send-the-chosen-files) does, for the files that you chose.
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
| `--identity-dir` | the folder with your token and the endpoint's certificate. `HADES_IDENTITY_DIR` gives it too |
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
# A hidden folder that is mapped all the same.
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
  of the database that was made before still holds the names. A later step of this
  work lets you read files into the database. The row of a file that was read is
  kept and marked as gone, with its name. Today no file is read that way, so no row
  is kept.

### What leaves the machine

| | What |
|---|---|
| On every run that finds a change | For a new or changed file: its name, size and times, its device and inode numbers, and whether it is a link. For a folder: its name, birth time and numbers, and whether it is a repository. For a closed folder: the reason too. For a file or folder that is gone: the key of its row |
| Only with `map choose` | The keys of the rows that you name, and your patterns. No path |
| Only with `map upload` | What is in each chosen file, its SHA-256, and the key of its row |
| Never | What is in any other file. A link's target. Anything inside a closed folder. Any trace of a private folder. The path of the mapped folder and its name, which can be your login name. Owners and permissions. The settings file, and the notices below |

Every client that holds your credential can read every name in the map, an agent's
entry included. So can an operator with root on the backend host, who can also read the
copies of the files that you uploaded.

### What is skipped without a setting

- Hidden folders are closed, and hidden files are left out. Only `open` in the
  settings opens a hidden folder. No ignore file does. With `.config/app` opened,
  `.config` is mapped too and shows nothing but `app`.
- `__pycache__`, `node_modules`, `target`, `venv`, `dist` and `build` are closed.
- A folder on another file system is closed. A btrfs subvolume counts as one.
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
content, and no other file of the tree. `map upload` also opens the chosen files that
the backend does not hold:

- the settings file, `client.token` and `endpoint.crt`,
- `.hadesignore`, `.ignore` and, in a repository, `.gitignore`, in each open folder,
- `.git/info/exclude`, which is one file inside a hidden folder,
- git's configuration and git's global ignore file, also when their folder is private,
  closed or hidden in the map.

### What you are told

Before the first connection the command writes to stderr which settings file was
read or that there was none, how many entries are in force, what was walked, and a
notice for each rule file that may not do what it is meant to do. A notice gives a
place and a line number and never the text of the line. It stays on the machine. At
most 100 are shown. The summary goes to stdout as one JSON object that holds numbers
and no names. Its `content_bytes_sent` is always 0. An upload has a count of its own.
`copies_left` is true when the backend could not yet remove all [copies](#send-the-chosen-files)
of files that left the map.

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
  which says that a real run would stop. If it is meant, add `--allow-large-removal`.
  Entries that leave because the settings now make them, or a folder above them, private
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
[MCP deployment](mcp-deployment.md#client-certificates) describes. The `map` command
reads `client.token` and `endpoint.crt` from it. It does not read `client.crt` and
`client.key` yet, so an entry that lists a client certificate refuses it.
[A user for the mapper](mcp-deployment.md#a-user-for-hades-viewer-map) has the steps that
work until then. Before it connects, it checks:

| What | It must be | If not |
|---|---|---|
| the folder | a folder that belongs to you or to root, and that nobody else can write | someone else could put another `endpoint.crt` there and receive your token. Set mode 0700 |
| `client.token` | a regular file of yours or root's, no link, with no permission for group or others, at most 8 KiB, one line of printable ASCII without spaces | the token could be read or replaced. Set mode 0600 |
| `endpoint.crt` | a regular file of yours or root's, no link, that nobody else can write, with at least one certificate in PEM form | another server could be trusted. Set mode 0644 |

The folders above the identity folder are not checked. The connection is TLS 1.3 to a
server that proves it holds the key of a certificate in `endpoint.crt`. No error shows
the token.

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
gone, the run stops. What the run had sent already of such a folder is on the backend
until the next `hades-viewer map`. That takes its rows off the map, and the backend
removes the copies right after. When it could not remove them all, the run says so on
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
kept, no access, no connection in four tries, no database, settings in doubt, or five
files in a row that failed. The next run goes on from there.

Reading the copies into the graph is a later step. Today they are kept and not read.

## Focused validation

```bash
cargo test -p hades-frontend
cargo clippy -p hades-frontend --all-targets -- -D warnings
node crates/hades-frontend/web/tests/workspace.test.cjs
```

The optional browser smoke test requires Playwright and Chromium plus a running
viewer. It intercepts every API request with synthetic fixtures and writes no data:

```bash
WORKSPACE_URL=http://127.0.0.1:8088/ \
  node crates/hades-frontend/web/tests/browser-smoke.cjs
```

`PLAYWRIGHT_MODULE` and `CHROMIUM_PATH` can select existing local installations.
For a password-protected preview, `WORKSPACE_PASSWORD_FILE` supplies a local
credential file and `WORKSPACE_USERNAME` optionally selects the username.
Coverage includes literal source rendering, quotations, edge deep links, source
navigation, database-switch races, failure states, and mobile overflow. Live
read-only checks should separately verify semantic retrieval and source connections
against an explicitly selected, already-ingested corpus.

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

The [PDF layout probe](pdf-layout-probe.md) records the initial extraction and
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

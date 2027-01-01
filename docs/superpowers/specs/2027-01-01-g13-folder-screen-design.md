# g13: the folder screen

**In one line:** a page in the viewer shows the folders of your home as a tree. You mark what goes on the map and what is embedded, press one button, and the database follows.

Step s75, hub q-myd58u56. It stands on `2026-12-24-g13-home-map-design.md`, whose engine it uses.

## What the owner asked for

> "the ability to look at a directory tree and mark and unmark directories for mapping and then of those directories we select for mapping we select those we want embedded. That should be part of the frontend, then once slected we could have a ingest button that moves everything from there to create the graph. latter we can come back to that screen to add and remove directories form the database"

The reason: choosing by typed commands and a settings file is no way to look at what one has.

## The screen

```
 Folders                                        Map   Embed
 v Documents                                    [x]   [x]
     v papers                                   [x]   [x]
         old                                    [x]   [ ]
         old-2                                  [x]   [ ]
 > git                                          [x]   [ ]
 > Projects          another disk               [x]   [ ]
 > Pictures                                     [ ]   [ ]
   Diary             private in your settings    -     -

 [ ] Show hidden folders

 To do: map 3 folders, embed 45 files (54 MB), remove nothing
                                                [ Ingest ]
```

- It is a page of its own in the viewer, with a link from the first page and back.
- The tree opens one folder at a time. It shows folders, and the number of loose files in each.
- **Map** puts the names of a folder, its folders and its files into the graph.
- **Embed** also reads the files, so that they are found by search. It needs Map, so marking Embed marks Map too, and taking Map off takes Embed off.
- A mark holds for everything inside, also for what is added later. A mark further down wins.
- Nothing happens until Ingest. Until then the line "To do" says what the button would do.
- A folder whose state in the database differs from its mark is shown so: "waits", "in the graph", "3 files could not be read".

## The rules

1. **No mark, no trace.** A folder without a mark is not in the database, and neither is its name. One exception follows from a tree: when you mark a folder inside one without a mark, the names of the folders on the way down go in, and nothing else of them. The screen says so at that moment.
2. **New folders.** Inside a marked folder they go in with the next Ingest. At the top of the home folder they wait for a mark.
3. **Loose files at the top of the home folder** stay out.
4. **Hidden folders** are shown only on request, and a mark above does not reach them: each needs its own. Folders that hold keys cannot be marked here at all: `.ssh`, `.gnupg`, `.aws`, `.kube`, `.password-store`, `.local/share/keyrings`, `.mozilla`, `.config/hades`, and `.claude` itself. Its `plans` and the `memory` of a project can.
5. **`private` in the settings file is stronger than any mark.** Such a folder is shown with a lock and without marks.
6. **Build output** (`node_modules`, `target`, `venv` and the like) and what an ignore file names stay closed rows, as today.

## What Ingest does

One run, in this order. Each part exists today as a command.

| Part | What it does | Today |
|---|---|---|
| 1 | writes the Map marks to the settings file | by hand |
| 2 | brings the map in step, which also takes unmarked folders and all that was read of them out | `map` |
| 3 | sets the Embed marks | `map choose` |
| 4 | sends the files and has them read | `map ingest` |
| 5 | removes what was read of folders that lost their Embed mark | `map forget --not-chosen` |

- **Before anything is removed, the page asks**, with the number of files and the words "This is permanent. Only a backup brings it back." With nothing to remove there is no question.
- The question also counts the documents that somebody made a link to. With Embed off they stay unless the owner says yes to them too. With Map off they go, and their links are cut, because no trace may stay.
- Files that were deleted from the disk keep their text in the database until the owner says otherwise, as today. The page lists them apart from the rest, and does not remove them with the other ones unless that is marked.
- While it runs, the page shows the part, the count and the files that failed with the reason. Closing the page stops nothing. Only one run goes at a time.
- When the viewer is stopped in the middle, the database stays valid, and the next Ingest does the rest.
- The marks that the run works with are fixed when the button is pressed. If the disk or the settings file changed since the line "To do" was made, the page shows the new line and asks for the button again.

## Where the marks live

- **Map marks: in the settings file on the laptop**, `~/.config/hades/map.yaml`, because they decide what leaves it. Two new lists:

```yaml
mapped:            # only these go on the map, each with all that is inside
- Documents
- Projects
not_mapped:        # but for these
- Documents/letters
```

- A file without `mapped` works as it does now: all but the blacklist. With `mapped`, all stays out but what it names. `mapped: []` maps nothing. An entry of `mapped` also opens a folder on another disk and a hidden one.
- `not_mapped` leaves no trace on the map. It does not touch the conversations reader. `private` does both, and stays a list that the person writes.
- The page rewrites only these two lists. It keeps the others, and keeps the former file beside it as `map.yaml.before`.
- **Embed marks: in the database**, as the choices of today. So the commands and the page show the same.

## How it is built

- All of it is in `hades-viewer`. **The backend does not change**, so this needs no deploy, only a new install on the laptop.
- Four calls of the page to its own local server: list one folder, say what would be done, start, and say how far it is.
- The walk, the comparison, the gate for files, the upload and the removal are the code of today. What they print for a terminal becomes something that the page can show too.

## Safety

- The page could only read until now. These are its first writes. They stand behind the guard of today: the one-time link, the cookie, the page key, and the check that a write comes from the page itself.
- **What grows:** somebody who got hold of the open page could have files of the home read into the database, and then read them there. Rule 4 keeps the key folders out of reach. `hades-viewer serve --no-folders` turns the screen off for a computer that others use too.
- The server takes names of folders from the page only as a place below the home folder. It follows no link, and refuses `..`.
- Names and texts of files go in no log.

## Approaches

| | What | For | Against |
|---|---|---|---|
| **A. A page in the viewer (picked)** | the viewer reads the disk, the page shows it | no backend change, reuses the whole engine | the local server learns to write |
| B. A page from the backend | the backend shows the tree | one place for all | the backend cannot see the laptop's disk |
| C. A tree in the terminal | marks with the keyboard | the smallest build | not in the front end, which is what was asked for |

## Not in this build

Marks on single files or by file type (the commands do that), a picture of the map as a graph (g11), more than one computer, a timer, the claude.ai archive and the conversations.

## Checks

- In a browser test over a made-up home: mark two folders, one with Embed, press Ingest, and find a document by search. A folder without a mark is in no request at all, with its name or a name from inside.
- Take Embed off: the page asks with the number, the text is gone, and the names stay. Take Map off: the names are gone too.
- Mark a folder inside one without a mark: only the names on the way are in the requests.
- A new folder at the top stays out of the next run. One inside a marked folder goes in.
- A private folder and a key folder cannot be marked, also not by a made-up request.
- The page closed in the middle and opened again shows the running job.
- An old settings file gives the same map as before.
- By hand with the owner: the real home, `~/Documents` without `papers/old` and `papers/old-2`, and 45 files on the line "To do".

## For the owner

Recommended as written. Three points to look at:

1. **Without a mark not even the name goes in.** The other way would be the name alone, which lets you see in the graph that a folder exists.
2. **Loose files at the top of your home stay out.**
3. **Removing is permanent**, and the page asks every time.

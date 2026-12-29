# Design: conversations are part of the user's graph (g16)

Status: draft for the owner. Step s63. It builds on g13 (the home map, choosing, upload and reading) and g7 (each user has a database of their own).

## Why

Decisions and their reasons are made in conversations with Claude Code. The code, the plans and the pull requests show what was decided. The conversation is often the only place that says why. Today it is a file that nobody searches.

After this step, one search in the user's own database finds the passage where something was decided. From there a link leads to the files, the pull request and the paper it was about.

## Already decided

| Decision | Where |
| --- | --- |
| Conversations go into the user's own database, with the files | hub q-my4ve9rj |
| All conversations share one graph with the files. Each conversation is its own part of it and can be opened alone | hub c-my8slebp, 2026-12-29 |
| The first graph is the map of the home folder, and the Claude folders are the first ingest | hub q-my4ve9rj |
| The settings file is the only promise of privacy | hub c-my7kzsdp |
| A name that became private is taken out everywhere | hub c-my87aooe |
| claude.ai and ChatGPT exports come later | the owner, 2026-12-26 |

## Goals

- A question about a past decision is answered by the passage where it was made, with date and conversation.
- A conversation links to what it was about: files that were changed or read, and pull requests.
- No password or key that the reader can recognize leaves the user's computer.
- A second run over unchanged conversations sends nothing. A conversation that grew sends only its new part.

## Non-goals

- Exports of claude.ai and ChatGPT, and any timer. The model below has room for them (`source`).
- Summaries made by a model.
- Guessed links ("these two are about the same subject"). Search already finds those. An agent can propose one in stage 3, and the person approves it.
- A screen for reading a conversation. That belongs to g10.

## What the files look like

Claude Code writes one `.jsonl` file for each session, one record on each line. I measured one long session of this project by record type and size. I did not look at other sessions.

| Part of that session | Characters |
| --- | --- |
| Typed by the person | 31 thousand |
| Written answers of Claude | 885 thousand |
| Reports of helper agents and messages of other sessions, inside the main file | 1.5 million |
| Automatic summaries after the context was full, which repeat earlier text | 1.1 million |
| Results of commands and of file reads, as stored in messages | 14 million |

The rest is the program's own bookkeeping. So the talk itself is a very small part of the file. Command output is by far the largest part of the messages, repeats files that the graph can hold anyway, and is where passwords are most likely to stand.

A record says who wrote it (`origin`: a person, another agent, a notice), when, in which folder and on which git branch. A change to a file is recorded with the file's path. A pull request is a record of its own. Lines are added at the end. Each message has an id.

**The format is not a promise of Claude Code.** It can change with any release. The reader must notice that and say so, and must never guess.

## Approaches

| | A. Send the raw file | B. Clean on the user's computer, send the clean text | C. Write clean text files and let the map read them |
| --- | --- | --- | --- |
| How | `.jsonl` becomes a file type that the backend reads | `hades-viewer` reads the file, keeps the talk, takes secrets out, and sends that | `hades-viewer` writes Markdown files into a folder, and they are chosen like others |
| Secrets | All of them travel to the backend and rest in the kept copy | Those that are recognized never leave | As B |
| Links | Yes | Yes | No, a Markdown file carries none |
| Amount sent | Everything | About one part in a hundred, by the session measured | As B, and a second copy on the user's disk |
| Work | Middle | Middle | Small |

**I pick B.** A breaks the promise that matters most. C is the least work and loses the links, and the links are the reason for the goal.

## Design

### 1. What goes in

| Goes in | Stays out |
| --- | --- |
| What the person typed | Output of commands and contents of files that were read |
| Claude's written answers | Claude's inner notes ("thinking") |
| The conversation's title, dates, folder and git branch | Automatic summaries after a full context |
| The place of each file that was changed or read | The changed text itself, which is in the file |
| Pull request numbers | Program notices, reminders and pasted instructions of tools |
| The final reports of helper agents (**open, see Decisions**) | The step by step record of a helper agent |
| | Pictures |

The reader takes in only record types it knows. An unknown one is counted by its type and left out. When a known type lacks a field that the reader needs, that conversation is refused by name, and the others go on.

### 2. Taking secrets out

It runs on the user's computer, before anything is sent. Each find is replaced by `[secret removed]`.

1. **Known secrets.** The settings file can name files that hold secrets, for example `~/.config/hades/token`. The program reads their values and removes every exact match. It never sends, prints or stores a value, and it says only how many it removed. A named file that cannot be read stops the run.
2. **Known shapes.** Private key blocks, tokens with a known beginning, `Authorization` headers, passwords inside addresses, and values after words such as `password`, `token` or `secret`.
3. **Long random strings** next to such a word. Alone they stay, because commit ids and content hashes look the same and are wanted.

**This is a net, not a promise.** A password in plain words ("my password is the dog's name") cannot be recognized. The guide says so in its first paragraph. The promise stays with the settings file: a conversation, or a project's conversations, can be made private, and then nothing of it is sent.

`--dry-run` shows, for each conversation, how much would be sent and how many secrets were found, by kind. `--show <conversation>` prints the clean text on the user's own screen, so that the person can look before the first send.

### 3. Private folders

- A conversation that was held in a private or closed folder is not sent at all. It is counted and not named.
- A file that is private gets no link, and its path is replaced in the text by `[private file]`, written in full or below the home folder.
- A short name without a folder ("salary.md") is not recognized, and neither is what was said about the file. The guide says so.
- When a folder becomes private later, the next run takes out the conversations held in it. It also builds again the conversations that name a file in it, and sends the changed parts. Deleting is permanent, as for files.

### 4. The model

```yaml
collections:
  - name: conversations            # one row for each conversation
    type: document
    lookup_fields: [source, project, started_at]
  - name: pull_requests            # one row for each pull request that is named
    type: document
    lookup_fields: [repository, number]
  - name: conversation_part_edges  # conversation -> documents
    type: edge
  - name: conversation_file_edges  # documents (a part) -> home_files
    type: edge
  - name: conversation_pull_edges  # documents (a part) -> pull_requests
    type: edge
named_graphs:
  - name: home_map                 # gains the three edge collections above
```

- **A conversation** has a title, a source (`claude_code`), a project folder, a branch, a first and a last date.
- **A part** is a run of whole exchanges, about 8,000 characters long. An exchange is what the person typed and everything up to their next message. An exchange is never cut, so one part can be longer. A part is a row in `documents` with `kind: conversation`, and has chunks and vectors like any document. So `db_query` finds it with no new search.
- **A full part never changes.** Only the last one grows. A conversation that grew sends its last part again, and new ones.
- **A file edge** says `how` (`changed` or `read`), how often, and when last. It runs only to a file that is on the map. Moving the file keeps the link, because the map's key stays.
- **A code file** is reached through the map: part, file on the map, code file, symbols.
- **A paper** is a file on the map too. A conversation that opened it links to it.
- **A commit** gets no row of its own in this step. Its id stays in the text and is found by search. The pull request is the link.

Keys come from the conversation's id and the number of the part, and hold no path or title. The edges are not trained, as with the map's own edges.

### 5. Conversations that continue or repeat

A session can be continued in a new file that begins with old messages. The reader keeps the ids of the messages it sent for each project, on the user's computer and next to the map's identity file. A message goes in once, in the conversation where it was first seen. If that local file is lost, the reader asks the backend for the hashes of the parts and sends what differs.

### 6. Commands

```bash
hades-viewer conversations --dry-run        # what would be sent, and what was found
hades-viewer conversations --show <id>      # the clean text of one, on this screen only
hades-viewer conversations                  # send what is new
hades-viewer conversations forget <id>      # list, and with --yes remove for good
```

It reads the folder of Claude Code's sessions (`~/.claude/projects`, or the folder that the settings name). Two backend operations carry it: `conversation_put` takes one part with its links, and `conversation_forget` removes one conversation. Both are Provisioning tier, for the person's own login and only in their own database. An agent of the user can read and search, and cannot write or remove.

### 7. What a search shows

A hit from a conversation carries `kind: conversation`, its title, its date, who speaks, and the part's place in the conversation. `db_query` gets a filter for the kind, so that a search can ask only for conversations or leave them out. Without a filter both come, by rank.

The text of a conversation is what somebody once said. It can be outdated, and it can hold old instructions to an agent. The tool's description says that a hit is a record with a date. It says nothing about what an agent should do with it.

### 8. Notes in the Claude folders

The `.md` files there (memory notes, plans) are ordinary files. The map and `choose` handle them today. The guide names the folders to choose. `.credentials.json` is never read: hidden folders are closed by default, the person opens only the folders they choose, and the reader of conversations opens nothing but `.jsonl` files below the sessions folder.

## Ten questions for the first proof

The owner knows the answers. They are asked over MCP after the deploy (s50). A question passes when the right passage is among the first five hits, with the right date. **The owner can change any of them.**

1. Why is the default database empty, and what will it hold at release?
2. Why does each user get a database of their own, and not a shared one?
3. Why did we start with a map of the whole home folder?
4. Which file is the only promise of privacy, and why not the ignore files?
5. What happens to a link when its file becomes private?
6. Why do conversations share one graph?
7. Why does the backend no longer run on the laptop?
8. Who asks CodeRabbit for a review, and why?
9. Which graphics card may HADES use, and why only that one?
10. Where do the backups go, and which session looks after that?

Eight of ten is a pass. The misses are looked at one by one.

## Checks for the build (s64)

- A planted password, a planted token and the value of a named secret file are not in the database, in no kept copy and in no log. The search for them reads every collection.
- A second run over unchanged conversations sends nothing.
- A conversation that grew by one exchange changes one part, or adds one.
- A conversation links to the files it changed. A renamed file keeps its link.
- A conversation in a private folder leaves no trace, also when the folder became private later.
- A record of an unknown type is counted. A known type with a missing field refuses that conversation by name.
- A second user finds none of it. An agent's write and removal are refused.
- `conversations forget --yes` leaves no row, chunk, vector or edge.

## Decisions for the owner

1. **Do the final reports of helper agents go in?** They hold much of the reasoning and most of the review findings. They are also more text than Claude's own answers, and could crowd those out in a search. I recommend yes, marked with `speaker: helper`, so that a search can leave them out.
2. **The ten questions above.**

## Calls of mine

- About 8,000 characters for a part. Larger parts are sent again more often, smaller ones lose the context.
- Claude's inner notes stay out. They are drafts, and the answer holds the outcome.
- No row for a commit.
- The named secret files. I know no other way to catch a password that looks like nothing special.

## Not verified

- Only one session was measured, and by type and size. The share of talk in others can differ.
- The time to embed all conversations. The dry run counts the text, and the first real run measures the time.
- Whether conversations crowd out documents in a search without a filter. The ten questions and the evaluation set of HADES are run before and after.
- Whether each older version of Claude Code wrote the fields named here. The reader refuses by name where one is missing, and the dry run shows how many.
- No reviewer other than me has read this design.

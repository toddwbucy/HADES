# Design: conversations from a claude.ai export (g16)

Status: draft for the owner. Step s67. It adds a second source to the [conversations design](2026-12-29-g16-conversations-design.md) (s63, built in s64). What is not named here stays as it is there.

## Why

Many decisions were made in claude.ai and not in Claude Code. The export holds them, with dates and titles. After this step the same search finds both.

## What an export looks like

I measured one export of one account, by field names and counts. I did not read its text.

- One JSON file holds all conversations. It can be larger than 500 MB.
- A conversation has an id, a title, dates and messages. **It names no project and no folder.**
- A message has an id, a sender, a date and the id of the message before it. When a message was edited or an answer was made again, the conversation has branches.
- More than 90 in 100 messages are on the path that ends in the newest message.
- About half of the data is input and output of tools. There are also inner notes, prompts that the program added, and voice notes.
- An attachment often holds its text. An uploaded file is there by name only.

The format is not a promise. As in s63, unknown kinds are counted and left out, and a missing field refuses that conversation by name.

## Design

### 1. What goes in

| Goes in | Stays out |
| --- | --- |
| What the person typed or said | Input and output of tools, results of searches |
| Claude's written answers | Inner notes, prompts and notes that the program added |
| Title and dates | The summary that claude.ai made |
| The name of an attachment or upload | The text of an attachment. It is a document, and belongs in the graph as a file |
| The newest path through the messages | Branches that were left |

### 2. Which conversations go in

In Claude Code, a private folder keeps a conversation out. Here there is no folder, and a personal conversation looks like any other. So the person decides on conversations and not on folders.

The first command writes a list on the person's own computer, one line for each conversation: a mark, the date, the size, the title and the id. The person sets the marks in an editor, or many at once by a word in the title or by a range of dates. Only a conversation marked `yes` is sent. A new one in a later export starts as `new` and is not sent until it is marked. Changing `yes` to `no` removes the conversation with the next run.

The list holds titles, so it stays beside the state file with the same rights and is never sent.

### 3. Secrets and private paths

The cleaning of s64 runs without a change, also on titles and names of attachments. What was held back once stays held back. The guide says first that this is a net and not a promise.

### 4. The model

No new collection. A conversation has `source: claude_ai`. The parts, the search filters and `forget` are those of s64. A pull request that is named by its address gets its link. A file gets no link: a path in the text of claude.ai does not say which file on this computer it was.

### 5. A second export

- The ids of conversations and messages decide what is known. A second run over the same export sends nothing.
- A conversation that grew sends its last part and new ones. One that got a new branch sends the parts from there on, and the parts of the left branch go.
- A conversation that is missing in a newer export stays in the database, and the run tells how many. An export can cover a shorter time, so a missing one does not mean that it was deleted.

### 6. Commands

```bash
hades-viewer conversations --export <folder> --list      # write or update the list
hades-viewer conversations --export <folder> --dry-run   # what would be sent
hades-viewer conversations --export <folder>             # send what is marked yes
```

The folder is the unpacked export. The reader takes one conversation at a time into memory, and not the whole file. The export itself is never sent. The guide says to keep it in a private folder and to list that folder as `private` in the settings, so that the map does not carry it.

## Not in this step

- The documents of claude.ai projects. They can be written to a folder and chosen like other files, in a step of their own.
- Channels and transcripts of Claude Code in the cloud, design chats, artifacts and memories.
- ChatGPT, and the routine that fetches an export each month.

## Checks for the build

- A planted password in a message, a title and an attachment name is in no collection, log or state file.
- A second run over the same export sends nothing.
- A conversation marked `no`, or not marked, is not sent. One that changes to `no` leaves no row, chunk, vector or edge.
- A left branch is not found by a search. A new branch replaces the parts behind it.
- An export of 500 MB is read with less than 500 MB of memory.
- Tool output, inner notes and added prompts of a made-up export are in no collection.
- The runs over Claude Code sessions send nothing new because of this step.

## Decision for the owner

**How do conversations get in?** Section 2 is written for the first answer.

1. **Only those that you mark.** Nothing personal goes in by accident. You mark the first list once, by words and dates. I recommend this one: it is your rule for files, "map everything, ingest by choice".
2. **All, but those that you take off.** Less work, and new ones go in by themselves. A personal conversation that you miss goes in too.

## Not verified

- Whether ids stay the same from one export to the next. I have seen one export. The build tests with made-up ones, and the second real export shows it.
- Whether each message with the sender `human` was typed by the person. Some follow each other directly and can come from a program. The build looks at that first.
- The time to embed everything. The dry run counts the text.
- No reviewer other than me has read this design.

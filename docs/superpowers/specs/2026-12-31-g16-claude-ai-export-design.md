# Design: conversations from a claude.ai export (g16)

Status: draft for the owner. Step s67. The question of section 2 is decided. It adds a second source to the [conversations design](2026-12-29-g16-conversations-design.md) (s63, built in s64). What is not named here stays as it is there.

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

The owner decided on 2026-12-31: **all go in, but those that the person takes off.** In Claude Code, a private folder keeps a conversation out. Here there is no folder, so the person takes off conversations.

- `--list` writes a list on the person's own computer, one line for each conversation: a mark, the date, the size, the title and the id. Each line starts with the mark `yes`. The person changes a mark to `no` in an editor, or many at once by a word in the title or by a range of dates.
- **The first run sends nothing without a list.** It writes the list, says so and stops. So there is one chance to take conversations off before anything leaves the computer.
- A new conversation in a later export goes in by itself. The run names the count and the titles of the new ones, and `--dry-run` shows them before.
- Changing `yes` to `no` removes the conversation with the next run. It stays out until `--again <id>`, also when the list is lost.
- A rule stays for later exports: `no` for a word in the title also holds for new conversations with that word.
- A damaged line, or two marks for one id, stops the run by line number. An unclear mark never counts as `yes`.

A personal conversation that the person misses goes in too. The guide says this first, and says how `forget` takes it out.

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
hades-viewer conversations --export <folder>             # send all that is not marked no
```

The folder is the unpacked export. The reader takes one conversation at a time into memory, and not the whole file. The export itself is never sent. The guide says to keep it in a private folder and to list that folder as `private` in the settings, so that the map does not carry it.

## Not in this step

- The documents of claude.ai projects. They can be written to a folder and chosen like other files, in a step of their own.
- Channels and transcripts of Claude Code in the cloud, design chats, artifacts and memories.
- ChatGPT, and the routine that fetches an export each month.

## Checks for the build

- A planted password in a message, a title and an attachment name is in no collection, log or state file.
- A second run over the same export sends nothing.
- The first run without a list sends nothing. A conversation marked `no`, or named by a `no` rule, is not sent. One that changes to `no` leaves no row, chunk, vector or edge, and a lost list does not bring it back.
- A left branch is not found by a search. A new branch replaces the parts behind it.
- An export of 500 MB is read with less than 500 MB of memory.
- Tool output, inner notes and added prompts of a made-up export are in no collection.
- The runs over Claude Code sessions send nothing new because of this step.

## Decided by the owner

"All, but those that I take off" was picked on 2026-12-31. The other option was to send only marked conversations, which I had recommended. It asks for more work with each export.

## Not verified

- Whether ids stay the same from one export to the next. I have seen one export. The build tests with made-up ones, and the second real export shows it.
- Whether each message with the sender `human` was typed by the person. Some follow each other directly and can come from a program. The build looks at that first.
- The time to embed everything. The dry run counts the text.
- No reviewer other than me has read this design.

## Added after the approval

2026-12-31, from the review of the pull request. The text above is unchanged.

- **A new title.** Ids decide which conversation it is. The title is part of what is compared. So a conversation that got another title is sent again whole, in place of the old one, and a search shows the new title. The rules of the list look at the new title too.
- **A check more for the build:** the same conversation with another title replaces its parts, and the old title is in no collection.
- **Not verified:** whether claude.ai changes titles or dates by itself between two exports. If it does, each export sends those conversations again. The comparison with a second export counts them.

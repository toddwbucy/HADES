//! What `hades-viewer map` tells the person on stderr (g13 step 1).
//!
//! These lines are the command's own report and no log lines. None of them goes
//! into a request, and none enters the summary on stdout.
//!
//! A private name is in one place only: the list of a dry run, on a terminal.
//! Everywhere else stderr can be a file or a timer's log.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::diff::Kept;
use super::forget::{Forgotten, Reading};
use super::ingest::{Failed, ReadSummary};
use super::run::{self, Summary, Walked};
use super::settings::Settings;
use super::upload::{NotSent, UploadSummary};
use super::walk::{Kind, Notice, NoticeKind, Walk, Why};

/// Where the settings came from.
#[derive(Debug, PartialEq, Eq)]
pub enum Source {
    Read(PathBuf),
    /// No flag named a file, and there is none at the default place.
    Absent(PathBuf),
}

/// What is told before anything is sent: which settings are in force, what the
/// walk met, and every rule file that the person has to know about.
pub fn before_sending(source: &Source, settings: &Settings, walk: &Walk) -> Vec<String> {
    let mut lines = Vec::new();
    let lists = [&settings.private, &settings.closed, &settings.open].map(Vec::len);
    match source {
        Source::Absent(path) => {
            lines.push(format!("Settings: no file at {}.", plain_path(path)));
            lines.push("  No folder is private, and none is closed or opened by you.".into());
        }
        Source::Read(path) => {
            lines.push(format!("Settings: read from {}.", plain_path(path)));
            lines.push(if lists == [0; 3] && settings.mapped.is_none() {
                "  The file lists nothing: no folder is private, and none is closed or opened \
                 by you."
                    .into()
            } else if lists == [0; 3] {
                "  No folder is private, and none is closed or opened by you.".into()
            } else {
                let [private, closed, open] = lists;
                format!("  Entries: {private} private, {closed} closed, {open} open.")
            });
        }
    }

    if let Some(mapped) = &settings.mapped {
        lines.push(format!(
            "  Only what is marked goes on the map: {} mapped, {} not_mapped.",
            mapped.len(),
            settings.not_mapped.len()
        ));
    }

    let walked = Walked::of(walk);
    lines.push(format!(
        "Walked: {} ({} closed), {} ({}).",
        count(walked.folders, "folder"),
        walked.closed,
        count(walked.files, "file"),
        count(walked.links, "link"),
    ));
    let skipped = &walk.skipped;
    for (number, what) in [
        (skipped.not_utf8, "a name that is not UTF-8"),
        (skipped.name_too_long, "a name of more than 255 bytes"),
        (skipped.special, "neither a file, a folder nor a link"),
        (skipped.vanished, "gone before it was read"),
    ] {
        if number > 0 {
            lines.push(format!("  Not on the map: {number}, {what}."));
        }
    }

    lines.extend(notices(walk));
    lines
}

/// What the person must know about their rule files.
pub fn notices(walk: &Walk) -> Vec<String> {
    let mut lines = Vec::new();
    if !walk.notices.is_empty() {
        lines.push("Rule files that do not do what they may be meant to do:".into());
        lines.extend(walk.notices.iter().map(notice));
    }
    if walk.notices_left_out > 0 {
        lines.push(format!("  And {} more.", walk.notices_left_out));
    }
    if walk.rules_left_out > 0 {
        lines.push(format!(
            "  Lines not read as a rule: {}. What must not be sent goes under private in the \
             settings.",
            walk.rules_left_out
        ));
    }
    lines
}

fn notice(notice: &Notice) -> String {
    let place = plain(&notice.place);
    let line = notice
        .line
        .map_or(String::new(), |line| format!(", line {line}"));
    let text = match notice.kind {
        NoticeKind::LineLeftOut => "not read as a rule, so it hides nothing",
        NoticeKind::GitignoreOutsideRepository => "lies in no repository, so it hides nothing",
        NoticeKind::IncludeNotFollowed => "includes other files, and those are not read",
        NoticeKind::EntryRefused => {
            "may not be looked at, so the folder that holds it is closed. List it under private \
             to map the rest"
        }
        NoticeKind::FolderClosed(why) => match why {
            Why::Link => "is a link, so the folder that holds it is closed",
            Why::NotAFile => "is no regular file, so the folder that holds it is closed",
            Why::TooLarge => "is too large, so the folder that holds it is closed",
            Why::CannotBeRead => "cannot be read, so the folder that holds it is closed",
            Why::LineNotParsed => {
                "it is not certain what this line hides, so the folder that holds the file is \
                 closed"
            }
        },
    };
    format!("  {place}{line}: {text}.")
}

/// The list of a dry run: each folder directly in the mapped one, and what the
/// map holds of it once a run is through. The private folders follow, by name only when `terminal`
/// says that a person reads it and no file does.
pub fn folders(settings: &Settings, walk: &Walk, terminal: bool) -> Vec<String> {
    let entries = &walk.entries;
    // What is below each folder of the first level. A parent comes first.
    let mut top = vec![0; entries.len()];
    let mut below = vec![(0_u64, 0_u64); entries.len()];
    // Of those folders, the ones that could not be read. What the map keeps of
    // them is known only after the comparison, and is in no count here.
    let mut unread = vec![0_u64; entries.len()];
    let mut names = Vec::new();
    let mut files = 0;
    for (at, entry) in entries.iter().enumerate() {
        let Some(parent) = entry.parent else {
            continue;
        };
        let folder = matches!(entry.kind, Kind::Folder { .. });
        if parent == 0 {
            top[at] = at;
            match folder {
                true => names.push(at),
                false => files += 1,
            }
            continue;
        }
        top[at] = top[parent];
        let (folders, files) = &mut below[top[at]];
        *(if folder { folders } else { files }) += 1;
        let closed = Some("unreadable");
        if matches!(entry.kind, Kind::Folder { closed: why, .. } if why == closed) {
            unread[top[at]] += 1;
        }
    }

    let mut rows = Vec::new();
    for at in names {
        let Kind::Folder { closed, .. } = entries[at].kind else {
            continue;
        };
        let (folders, files) = below[at];
        let (word, what) = match closed {
            None => (
                "open",
                format!(
                    "its name, and {} and {} below it{}",
                    count(folders, "folder"),
                    count(files, "file"),
                    match unread[at] {
                        0 => String::new(),
                        number => format!(
                            ", and what the map held before of {} that cannot be read now",
                            count(number, "folder")
                        ),
                    }
                ),
            ),
            Some("unreadable") => (
                "closed",
                "its name, and what the map held of it before: it cannot be read now".to_owned(),
            ),
            Some(reason) => ("closed", format!("its name only: {}", in_words(reason))),
        };
        rows.push((word, plain(&entries[at].name), what));
    }
    const PRIVATE: &str = "nothing, not even its name";
    match terminal {
        true => {
            let private = settings.private.iter();
            rows.extend(private.map(|path| ("private", plain(path), PRIVATE.to_owned())));
        }
        false if settings.private.is_empty() => {}
        false => rows.push((
            "private",
            format!("({} listed)", settings.private.len()),
            format!("{PRIVATE}. The names are shown on a terminal only"),
        )),
    }

    let width = rows
        .iter()
        .map(|(_, name, _)| name.chars().count())
        .max()
        .unwrap_or(0)
        // One long name must not push every other line off the screen.
        .min(40);
    let mut lines = vec!["What the map holds of each top folder once a run is through:".to_owned()];
    for (word, name, what) in rows {
        lines.push(format!("  {word:<8} {name:<width$}  {what}"));
    }
    lines.push(format!(
        "  And the names of {} beside these folders.",
        count(files, "file")
    ));
    lines.push(
        "With each name the map holds size, times and the two numbers by which the disk knows \
         the file. `hades-viewer map` never sends what is in a file. `hades-viewer map upload` \
         sends the files that you chose."
            .into(),
    );
    lines
}

/// The folders that keep their rows, because this run could not read them, what the
/// backend took back for the settings, and whether anything is left there.
pub fn kept(summary: &Summary) -> Vec<String> {
    let line = |kept: &Kept| {
        format!(
            "Not read this time: {}. The map keeps what it holds of it ({}), and a later run \
             that can read it brings it up to date.",
            plain(&kept.place),
            count(kept.rows, "entry")
        )
    };
    let sentence = |text: &str| format!("T{}.", &text[1..]);
    let copies = summary.copies_left.then(|| sentence(run::COPIES_LEFT));
    let taken = &summary.taken_back;
    let back = (taken.readings > 0).then(|| {
        let links = match taken.links_cut {
            0 => String::new(),
            cut => format!(
                " {} that a person or an agent had made to it now leads to nothing.",
                count(cut, "link")
            ),
        };
        format!(
            "Your settings make {} private or closed now, and the backend removed what it had \
             read there.{links}",
            count(taken.readings, "file")
        )
    });
    let readings = summary.readings_left.then(|| sentence(run::READINGS_LEFT));
    let names = summary.names_left.then(names_left);
    let gone = (summary.gone_and_read > 0).then(|| {
        format!(
            "{} that the backend has read: deleted, or moved or hidden to where the map does not \
             look. The text of each is still in the graph. `hades-viewer map forget` lists them, \
             and `hades-viewer map forget --yes` removes them.",
            match summary.gone_and_read {
                1 => "1 file is gone".to_owned(),
                number => format!("{number} files are gone"),
            }
        )
    });
    let lines = summary.kept_in.iter().map(line);
    let lines = lines.chain(back).chain(copies).chain(readings).chain(names);
    lines.chain(gone).collect()
}

/// What a dry run found when it compared the walk with the stored map.
pub fn compared(summary: &Summary) -> Vec<String> {
    let Some(ops) = &summary.would_send else {
        return Vec::new();
    };
    let mut lines = vec![format!(
        "The stored map holds {} now. A run would make these changes to it:",
        count(summary.stored, "entry")
    )];
    for (number, word, what) in [
        (ops.add, "new", "not on the map yet"),
        (ops.moves, "moved", "renamed, or in another folder now"),
        (ops.change, "changed", "edited, or closed or opened since"),
        (
            ops.gone,
            "gone",
            "taken off the map: no longer found, or no longer allowed on it",
        ),
        (ops.back, "returned", "was gone, and is there again"),
    ] {
        lines.push(format!("  {number:>7} {word:<8}  {what}"));
    }
    if summary.hashed.files > 0 {
        lines.push(format!(
            "A run would first open {} here, new and of the size of a missing one that the \
             backend has read. One with the same bytes is moved or returned, and not new and gone.",
            count(summary.hashed.files, "file")
        ));
    }
    if let Some(files) = summary.would_take_back.filter(|files| *files > 0) {
        lines.push(format!(
            "A run would remove what the backend has read of {}, because your settings make them \
             private or closed now. That is permanent: there is no undo, and only a backup made \
             before can bring it back.",
            count(files, "file")
        ));
    }
    if summary.would_stop == Some(true) {
        lines.push(format!(
            "A real run would stop here and send nothing, because it would {}.",
            summary.stop_text
        ));
    }
    if summary.stop_depends_on_bytes {
        lines.push(format!(
            "Whether a real run would stop here depends on the files that it opens first, and a \
             dry run opens none. When they are not the missing ones at a new place, it would \
             stop and send nothing, because it would {}.",
            summary.stop_text
        ));
    }
    lines.push(
        "This was a dry run. Nothing was sent, and no run changes a file on this computer.".into(),
    );
    lines
}

/// The most failed files that are told by name. All of them are in the summary.
const MAX_FAILED: usize = 20;

/// What the jobs of a read left unread.
pub fn read(summary: &ReadSummary) -> Vec<String> {
    let line = |file: &Failed| {
        let place = file.place.as_deref();
        format!(
            "Not read: {}: {}.",
            place.map_or_else(|| format!("the file with the key {}", file.key), plain),
            plain(match file.detail.as_str() {
                "" => &file.reason,
                detail => detail,
            })
        )
    };
    let mut lines: Vec<String> = summary.failed.iter().take(MAX_FAILED).map(line).collect();
    let more = summary.failed_total.saturating_sub(lines.len() as u64);
    lines.extend(summary.names_left.then(names_left));
    if more > 0 {
        lines.push(format!("Not read: {}.", count(more, "more file")));
    }
    if summary.left > 0 {
        lines.push(format!(
            "Still to be read: {}. Run `hades-viewer map ingest` again.",
            count(summary.left, "file")
        ));
    }
    lines
}

/// What a dry run says of the read, from the backend's counts.
pub fn would_read(counts: &Value) -> Vec<String> {
    let number = |field: &str| counts[field].as_u64().unwrap_or(0);
    let mut lines = vec![format!(
        "Of what the backend holds now, a run would read {} and {}.",
        count(number("documents"), "document"),
        count(number("code_files"), "code file")
    )];
    if number("needs_bytes") > 0 {
        lines.push(format!(
            "{} would be sent first, and read then.",
            count(number("needs_bytes"), "more chosen file")
        ));
    }
    lines
}

/// Each reading that `map forget` lists or removed, by its place.
pub fn forgotten(told: &Forgotten) -> Vec<String> {
    let line = |reading: &Reading| {
        let place = plain(reading.place.as_ref().unwrap_or(&reading.name));
        let why = match reading.why.as_str() {
            "gone" => "gone",
            _ => "there, and not chosen",
        };
        let links = reading.links.values().sum::<u64>();
        let links = match links {
            0 => String::new(),
            links => format!(", with {} to it", count(links, "link")),
        };
        let stays = !reading.done && links_hold(told, reading);
        format!(
            "  {place} ({why}{links}){}",
            if stays { ": stays" } else { "" }
        )
    };
    if told.readings.is_empty() {
        return vec!["There is nothing to forget.".into()];
    }
    let mut lines = vec![match told.dry_run {
        true => "Read, and still in the graph:".to_owned(),
        false => format!(
            "Removed from the graph: what was read of {}.",
            count(told.removed, "file")
        ),
    }];
    lines.extend(told.readings.iter().map(line));
    if told.kept_for_links > 0 {
        lines.push(format!(
            "What was read of {} stays, because a person or an agent made a link to it. Add \
             --with-links to remove that too. The links then lead to nothing.",
            count(told.kept_for_links, "file")
        ));
    }
    if told.names_left {
        lines.push(names_left());
    }
    if told.dry_run {
        lines.push(
            "Nothing was removed. Add --yes to remove it. That is permanent: there is no undo, \
             and only a backup made before can bring it back. A file that is still on this \
             computer can be chosen and read again."
                .into(),
        );
    }
    lines
}

fn names_left() -> String {
    format!("T{}.", &run::NAMES_LEFT[1..])
}

/// Whether a reading that was not removed stays for its links.
fn links_hold(told: &Forgotten, reading: &Reading) -> bool {
    told.kept_for_links > 0 && reading.links.values().any(|links| *links > 0)
}

/// What the person has to know of an upload beside its numbers. A file that the
/// settings withheld is counted and not named, because its name can be private now.
pub fn uploaded(summary: &UploadSummary) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(would) = &summary.would_send {
        lines.push(format!(
            "A run would send at most {} ({} bytes). Files that are not on the map yet are \
             not counted.",
            count(would.files, "chosen file"),
            would.bytes
        ));
        return lines;
    }
    for note in &summary.notes {
        let why = match &note.why {
            NotSent::Changed => "it changed while the run went on, and the next run sends it",
            NotSent::Unreadable => "it cannot be read",
            NotSent::Failed(why) => &format!("the backend did not take it. {}", plain(why)),
        };
        lines.push(format!("Not sent: {}: {why}.", plain(&note.path)));
    }
    let all = summary.changed + summary.unreadable + summary.failed;
    let more = all.saturating_sub(summary.notes.len() as u64);
    if more > 0 {
        lines.push(format!(
            "Not sent, because they changed, cannot be read or were not taken: {more} more."
        ));
    }
    if summary.not_here > 0 {
        lines.push(format!(
            "Not sent: {} that this run did not find on the disk.",
            count(summary.not_here, "chosen file")
        ));
    }
    if summary.withheld > 0 {
        lines.push(format!(
            "Not sent: {} that your settings came to keep on this computer while the run went \
             on. Run `hades-viewer map` to take their names off the map.",
            count(summary.withheld, "chosen file")
        ));
    }
    lines
}

fn in_words(reason: &str) -> &str {
    match reason {
        "hidden" => "a hidden folder",
        "skip_dir" => "a folder of build output or caches",
        "ignored" => "an ignore rule matches it",
        "other_filesystem" => "another file system is mounted there",
        "settings" => "closed in your settings",
        other => other,
    }
}

fn count(number: u64, what: &str) -> String {
    match (number, what.strip_suffix('y')) {
        (1, _) => format!("1 {what}"),
        (_, Some(stem)) => format!("{number} {stem}ies"),
        _ => format!("{number} {what}s"),
    }
}

fn plain_path(path: &Path) -> String {
    plain(&path.to_string_lossy())
}

/// A name as it can be put on a terminal. A downloaded folder can hold one that
/// moves the cursor or writes over the line above. A quote mark and a backslash
/// stay as they are, because a message says how an entry has to be written.
pub fn plain(name: &str) -> String {
    name.escape_debug()
        .to_string()
        .replace("\\'", "'")
        .replace("\\\"", "\"")
        .replace("\\\\", "\\")
}

/// Takes the path of every private folder out of a message. Git's
/// configuration or the identity folder can lie in one, and an error about such
/// a file names its path.
pub fn without_private(message: &str, roots: &[&Path], settings: &Settings) -> String {
    let mut message = message.to_owned();
    for root in roots {
        for entry in &settings.private {
            let path = root.join(entry);
            if let Some(path) = path.to_str() {
                message = message.replace(path, "(a private folder)");
            }
        }
    }
    message
}

/// The same for a folder of `not_mapped`. Apart from [`without_private`], because the
/// reader of conversations does not look at that list.
///
/// A folder that simply has no mark has no entry to find it by. The walk names none.
pub fn without_unmapped(message: &str, roots: &[&Path], settings: &Settings) -> String {
    let mut message = message.to_owned();
    for root in roots {
        for entry in &settings.not_mapped {
            if let Some(path) = root.join(entry).to_str() {
                message = message.replace(path, "(a folder that is not mapped)");
            }
        }
    }
    message
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_upload_names_what_it_left_and_no_file_that_was_withheld() {
        let mut summary = UploadSummary {
            changed: 2,
            not_here: 1,
            withheld: 1,
            notes: vec![Note {
                entry: 1,
                path: "a/x\u{1b}[2J.md".into(),
                why: NotSent::Changed,
            }],
            ..UploadSummary::default()
        };
        let lines = uploaded(&summary);
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(lines[0].starts_with("Not sent: a/x\\u{1b}[2J.md: it changed"));
        assert!(lines[1].contains("1 more"));
        assert!(lines[2].contains("1 chosen file that this run did not find"));
        assert!(lines[3].contains("your settings"));
        assert!(uploaded(&UploadSummary::default()).is_empty());
        summary.failed = 1;
        summary.notes[0].why = NotSent::Failed("INTERNAL: a text".into());
        let lines = uploaded(&summary);
        assert!(
            lines[0].ends_with("did not take it. INTERNAL: a text."),
            "{lines:?}"
        );
        assert!(lines[1].contains("2 more"), "{lines:?}");
        summary.would_send = Some(super::super::upload::WouldSend { files: 2, bytes: 9 });
        assert!(uploaded(&summary)[0].contains("at most 2 chosen files (9 bytes)"));
    }

    use super::super::run::Ops;
    use super::super::testing::put;
    use super::super::upload::Note;
    use super::super::walk::walk_for_tests;
    use super::*;

    fn settings(private: &[&str], closed: &[&str]) -> Settings {
        let list = |entries: &[&str]| entries.iter().map(|entry| entry.to_string()).collect();
        Settings {
            private: list(private),
            closed: list(closed),
            open: Vec::new(),
            ..Settings::default()
        }
    }

    fn tree() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Documents/a.md", "");
        put(root, "Documents/letters/b.md", "");
        put(root, "Documents/papers/c.pdf", "");
        put(root, "Diary/may.txt", "");
        put(root, "Photos/1.jpg", "");
        put(root, "build/out.o", "");
        put(root, ".cache/x", "");
        put(root, "notes.txt", "");
        dir
    }

    #[test]
    fn copies_that_are_left_are_told() {
        let mut summary = Summary::default();
        assert!(kept(&summary).is_empty());
        summary.copies_left = true;
        let lines = kept(&summary);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].starts_with("The backend could not remove"),
            "{lines:?}"
        );
        assert!(lines[0].ends_with("at its next start."), "{lines:?}");
    }

    #[test]
    fn what_was_taken_back_is_told_in_numbers() {
        let mut summary = Summary::default();
        summary.taken_back.readings = 2;
        assert_eq!(
            kept(&summary),
            [
                "Your settings make 2 files private or closed now, and the backend removed what it \
              had read there."
            ]
        );
        summary.taken_back.links_cut = 1;
        summary.readings_left = true;
        let lines = kept(&summary);
        assert!(
            lines[0]
                .ends_with("1 link that a person or an agent had made to it now leads to nothing.")
        );
        assert!(lines[1].starts_with("The backend could not yet remove"));
    }

    #[test]
    fn files_that_are_gone_and_read_are_told_last_with_the_way_to_remove_them() {
        let mut summary = Summary {
            gone_and_read: 2,
            readings_left: true,
            ..Summary::default()
        };
        let lines = kept(&summary);
        let last = lines.last().unwrap();
        assert!(last.starts_with("2 files are gone that the backend has read"));
        for part in ["still in the graph", "map forget`", "map forget --yes`"] {
            assert!(last.contains(part), "{last}");
        }
        summary.gone_and_read = 1;
        assert!(kept(&summary)[1].starts_with("1 file is gone that"));
        summary.gone_and_read = 0;
        assert_eq!(kept(&summary).len(), 1);
        summary.names_left = true;
        assert!(kept(&summary)[1].starts_with("The text of the files is out of the graph"));
    }

    #[test]
    fn what_was_not_read_is_told_by_its_place() {
        let failed = |place: Option<&str>, detail: &str| Failed {
            key: "k".into(),
            reason: "not_utf8".into(),
            detail: detail.into(),
            place: place.map(String::from),
        };
        let summary = ReadSummary {
            failed: vec![
                failed(Some("a/x\u{1b}[2J.md"), "it is not text in UTF-8"),
                failed(None, ""),
            ],
            failed_total: 3,
            left: 1,
            ..ReadSummary::default()
        };
        assert_eq!(
            read(&summary),
            [
                "Not read: a/x\\u{1b}[2J.md: it is not text in UTF-8.",
                "Not read: the file with the key k: not_utf8.",
                "Not read: 1 more file.",
                "Still to be read: 1 file. Run `hades-viewer map ingest` again.",
            ]
        );
        assert!(read(&ReadSummary::default()).is_empty());
    }

    #[test]
    fn a_forget_names_each_file_and_says_what_stays() {
        let reading = |place: &str, links: u64, done: bool| Reading {
            file: "k".into(),
            reading: Some("documents/k".into()),
            name: "x.md".into(),
            place: Some(place.into()),
            why: "gone".into(),
            links: (links > 0)
                .then(|| ("notes".to_owned(), links))
                .into_iter()
                .collect(),
            done,
        };
        let mut told = Forgotten {
            names_left: false,
            dry_run: true,
            removed: 0,
            kept_for_links: 1,
            readings: vec![reading("a/x.md", 0, false), reading("b/x.md", 2, false)],
        };
        let lines = forgotten(&told);
        assert_eq!(lines[0], "Read, and still in the graph:");
        assert_eq!(lines[1], "  a/x.md (gone)");
        assert_eq!(lines[2], "  b/x.md (gone, with 2 links to it): stays");
        assert!(lines[3].contains("--with-links") && lines[4].contains("--yes"));
        assert!(lines[4].contains("permanent") && lines[4].contains("only a backup"));
        (told.dry_run, told.removed, told.readings[0].done) = (false, 1, true);
        let lines = forgotten(&told);
        assert!(lines[0].starts_with("Removed from the graph: what was read of 1 file"));
        assert_eq!(lines.len(), 4);
        assert_eq!(forgotten(&Forgotten::default()).len(), 1);
    }

    #[test]
    fn a_dry_run_lists_open_closed_and_private_folders() {
        let dir = tree();
        let settings = settings(&["Diary", "Documents/letters"], &["Photos"]);
        let walk = walk_for_tests(dir.path(), &settings).unwrap();
        assert_eq!(
            folders(&settings, &walk, true),
            [
                "What the map holds of each top folder once a run is through:",
                "  closed   .cache             its name only: a hidden folder",
                "  open     Documents          its name, and 1 folder and 2 files below it",
                "  closed   Photos             its name only: closed in your settings",
                "  closed   build              its name only: a folder of build output or caches",
                "  private  Diary              nothing, not even its name",
                "  private  Documents/letters  nothing, not even its name",
                "  And the names of 1 file beside these folders.",
                "With each name the map holds size, times and the two numbers by which the disk \
                 knows the file. `hades-viewer map` never sends what is in a file. \
                 `hades-viewer map upload` sends the files that you chose.",
            ]
        );
        // A file or a log gets no private name.
        let lines = folders(&settings, &walk, false).join("\n");
        assert!(!lines.contains("Diary") && !lines.contains("letters"));
        assert!(lines.contains("private  (2 listed)"), "{lines}");
    }

    /// The rows that stay there are known only after the comparison.
    #[test]
    fn a_folder_that_cannot_be_read_deeper_down_is_told_in_the_list() {
        let dir = tree();
        put(dir.path(), "Documents/papers/.hadesignore", "./x\n");
        let none = Settings::default();
        let walk = walk_for_tests(dir.path(), &none).unwrap();
        let lines = folders(&none, &walk, true).join("\n");
        let told = "2 folders and 2 files below it, and what the map held before of 1 folder \
                    that cannot be read now";
        assert!(lines.contains(told), "{lines}");
    }

    /// Rows S6 and S7: an empty settings file and a wrong default path are told.
    #[test]
    fn the_person_is_told_which_settings_were_read() {
        let dir = tree();
        let none = Settings::default();
        let walk = walk_for_tests(dir.path(), &none).unwrap();
        let first = |source: Source, settings: &Settings| {
            before_sending(&source, settings, &walk)[..2].join("\n")
        };
        let at = || PathBuf::from("/home/reader/.config/hades/map.yaml");
        assert_eq!(
            first(Source::Absent(at()), &none),
            "Settings: no file at /home/reader/.config/hades/map.yaml.\n  No folder is \
             private, and none is closed or opened by you."
        );
        assert_eq!(
            first(Source::Read(at()), &none),
            "Settings: read from /home/reader/.config/hades/map.yaml.\n  The file lists \
             nothing: no folder is private, and none is closed or opened by you."
        );
        let two = settings(&["Diary"], &["Photos"]);
        let told = first(Source::Read(at()), &two);
        assert!(told.ends_with("Entries: 1 private, 1 closed, 0 open."));
        assert!(!told.contains("Diary"), "{told}");
    }

    #[test]
    fn every_notice_is_told_without_the_text_of_a_line() {
        let dir = tree();
        put(dir.path(), "Documents/.gitignore", "x\n");
        put(dir.path(), "Photos/.hadesignore", "./marker\n");
        put(dir.path(), "proj/.ignore", "[z-a]marker\n");
        let none = Settings::default();
        let mut walk = walk_for_tests(dir.path(), &none).unwrap();
        walk.notices_left_out = 3;
        let source = Source::Absent("/none".into());
        let lines = before_sending(&source, &none, &walk)[2..].join("\n");
        assert_eq!(
            lines,
            "Walked: 8 folders (3 closed), 5 files (0 links).\n\
             Rule files that do not do what they may be meant to do:\n  \
             Documents/.gitignore: lies in no repository, so it hides nothing.\n  \
             Photos/.hadesignore, line 1: it is not certain what this line hides, so the \
             folder that holds the file is closed.\n  \
             proj/.ignore, line 1: not read as a rule, so it hides nothing.\n  \
             And 3 more.\n  \
             Lines not read as a rule: 1. What must not be sent goes under private in the \
             settings."
        );
    }

    #[test]
    fn a_dry_run_explains_its_numbers_and_says_when_a_real_run_would_stop() {
        let ops = Ops {
            change: 1,
            gone: 8,
            ..Ops::default()
        };
        let mut summary = Summary {
            stored: 9,
            would_send: Some(ops),
            would_stop: Some(true),
            stop_text: "take 8 of 9. Add --allow-large-removal".into(),
            ..Summary::default()
        };
        let lines = compared(&summary);
        assert_eq!(
            lines[..6],
            [
                "The stored map holds 9 entries now. A run would make these changes to it:",
                "        0 new       not on the map yet",
                "        0 moved     renamed, or in another folder now",
                "        1 changed   edited, or closed or opened since",
                "        8 gone      taken off the map: no longer found, or no longer allowed on it",
                "        0 returned  was gone, and is there again",
            ]
        );
        assert!(lines[6].contains("would stop here"), "{}", lines[6]);
        assert!(lines[6].contains("--allow-large-removal"), "{}", lines[6]);
        (summary.would_stop, summary.stop_depends_on_bytes) = (None, true);
        let lines = compared(&summary);
        assert!(lines[6].contains("depends on the files"), "{}", lines[6]);
        assert!(!lines[6].contains("would stop here and"), "{}", lines[6]);
        summary.stop_depends_on_bytes = false;
        summary.would_stop = Some(false);
        assert_eq!(compared(&summary).len(), 7);
        summary.would_take_back = Some(0);
        assert_eq!(compared(&summary).len(), 7);
        summary.would_take_back = Some(12);
        let lines = compared(&summary);
        assert!(
            lines[6].contains("read of 12 files, because your settings"),
            "{}",
            lines[6]
        );
        assert!(lines[6].contains("permanent") && lines[6].contains("only a backup"));
        // A real run has its summary and no such list.
        assert!(compared(&Summary::default()).is_empty());
    }

    #[test]
    fn a_folder_that_kept_its_rows_is_named() {
        let kept_in = vec![Kept {
            place: "Docs/a".into(),
            rows: 1,
        }];
        let summary = Summary {
            kept_in,
            ..Summary::default()
        };
        let lines = kept(&summary);
        assert!(lines[0].starts_with("Not read this time: Docs/a. "));
        assert!(lines[0].contains("(1 entry)"), "{}", lines[0]);
        // Its name is for the screen, and the summary is not.
        assert!(!serde_json::to_string(&summary).unwrap().contains("Docs"));
    }

    #[test]
    fn a_name_cannot_write_to_the_terminal() {
        assert_eq!(plain("caf\u{e9} Todd's \"x\""), "caf\u{e9} Todd's \"x\"");
        assert_eq!(plain(r"('\[old\]')"), r"('\[old\]')");
        assert_eq!(plain("a\u{1b}[2Kb\nc\u{202e}"), "a\\u{1b}[2Kb\\nc\\u{202e}");
    }

    #[test]
    fn a_path_in_a_private_folder_is_taken_out_of_a_message() {
        let settings = settings(&["Diary"], &[]);
        let roots = [Path::new("/home/reader"), Path::new("/data/reader")];
        let message = "/home/reader/Diary/ignore and /data/reader/Diary cannot be read";
        assert_eq!(
            without_private(message, &roots, &settings),
            "(a private folder)/ignore and (a private folder) cannot be read"
        );
    }

    #[test]
    fn the_two_lists_of_marks_are_named_by_their_counts() {
        let source = Source::Read("/made/up/map.yaml".into());
        let walk = super::super::diff::tests::walk_of(Vec::new());
        let list = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect::<Vec<_>>();
        let settings = Settings {
            mapped: Some(list(&["Diary", "Letters"])),
            not_mapped: list(&["Diary/old"]),
            ..Settings::default()
        };
        let lines = before_sending(&source, &settings, &walk);
        assert_eq!(
            lines[1..3],
            [
                "  No folder is private, and none is closed or opened by you.",
                "  Only what is marked goes on the map: 2 mapped, 1 not_mapped.",
            ]
        );
        assert!(!lines.join("\n").contains("Diary"));
    }

    #[test]
    fn a_message_does_not_name_a_folder_that_is_not_mapped() {
        let settings = Settings {
            mapped: Some(Vec::new()),
            not_mapped: vec!["Diary".into()],
            ..Settings::default()
        };
        let roots = [Path::new("/made/up")];
        assert_eq!(
            without_unmapped("/made/up/Diary/id cannot be read", &roots, &settings),
            "(a folder that is not mapped)/id cannot be read"
        );
        assert_eq!(
            without_private("/made/up/Diary/id", &roots, &settings),
            "/made/up/Diary/id"
        );
    }
}

//! One session file of Claude Code, as typed messages (g16).
//!
//! The only place that knows the format, which is no promise of Claude Code. A record
//! of a type that is not known is counted and left out. A known one without a field
//! that is needed refuses the session, so that a new format is told and not guessed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use chrono::{DateTime, SecondsFormat};
use rustix::fs::{AtFlags, CWD, Mode, OFlags, openat, statat};
use rustix::io::Errno;
use serde_json::Value;

/// The longest line that is read. A longer one refuses the session.
const MAX_LINE: u64 = 64 * 1024 * 1024;

/// The talk of one session.
///
/// `Debug` is there for tests alone, here and below: it would print a conversation.
#[cfg_attr(test, derive(Debug))]
#[derive(Default)]
pub(crate) struct Session {
    /// The name of its file. A session that goes on in a new file repeats records
    /// that hold the id of the old one, so the id is not taken from a record.
    pub(crate) id: String,
    /// In the order of the file.
    pub(crate) titles: Vec<Title>,
    pub(crate) messages: Vec<Message>,
    pub(crate) pulls: Vec<Pull>,
    /// Every folder that a record says it was in, also one that is left out.
    pub(crate) cwds: BTreeSet<String>,
    /// What was left out because it is not known, by its kind.
    pub(crate) unknown: BTreeMap<String, u64>,
    /// Up to the end of the last whole line.
    pub(crate) bytes_read: u64,
}

/// A title that the conversation was given.
#[cfg_attr(test, derive(Debug))]
#[derive(Clone)]
pub(crate) struct Title {
    /// How many messages stand before it.
    pub(crate) after: usize,
    pub(crate) by_person: bool,
    pub(crate) text: String,
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone)]
pub(crate) struct Message {
    pub(crate) uuid: String,
    /// As `2026-12-24T10:11:12.123456789Z`.
    pub(crate) at: String,
    pub(crate) cwd: String,
    pub(crate) branch: Option<String>,
    pub(crate) from: From,
    /// Empty when Claude only used tools.
    pub(crate) text: String,
    pub(crate) files: Vec<Touched>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum From {
    Person,
    Claude,
    /// The final report of a helper agent.
    Helper,
}

#[cfg_attr(test, derive(Debug, PartialEq))]
#[derive(Clone)]
pub(crate) struct Touched {
    pub(crate) path: String,
    pub(crate) changed: bool,
}

#[cfg_attr(test, derive(Debug, PartialEq))]
#[derive(Clone)]
pub(crate) struct Pull {
    pub(crate) repository: String,
    pub(crate) number: u64,
    pub(crate) at: String,
}

impl Session {
    /// The title that was in force after so many messages. One that the person gave wins
    /// over one that was made up. Before the first title it is that first one.
    ///
    /// Not simply the last title: a new title would then change every part that was
    /// sent before.
    pub(crate) fn title_after(&self, messages: usize) -> Option<&str> {
        let until = || self.titles.iter().filter(|title| title.after <= messages);
        let title = until()
            .rfind(|title| title.by_person)
            .or_else(|| until().next_back())
            .or_else(|| self.titles.first())?;
        Some(&title.text)
    }
}

/// Why a session is not read. It repeats nothing of what the file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refused {
    MissingField {
        kind: &'static str,
        field: &'static str,
    },
    BadLine {
        line: u64,
    },
    NotAFile,
    TooLarge,
    /// The system does not give it to this user.
    Unreadable,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingField { kind, field } => write!(
                f,
                "a record of the type {kind} has no {field} that this version can read"
            ),
            Self::BadLine { line } => write!(f, "line {line} is not a JSON object"),
            Self::NotAFile => write!(f, "it is not a regular file, or it is a link"),
            Self::TooLarge => write!(f, "a line is longer than {MAX_LINE} bytes"),
            Self::Unreadable => write!(f, "it cannot be read"),
        }
    }
}

/// Open a session file. No link is taken for its last name, and a pipe in its place
/// opens at once and is then refused.
pub(crate) fn open_session(path: &Path) -> Result<File, Refused> {
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
    match openat(CWD, path, flags, Mode::empty()) {
        Ok(file) => Ok(File::from(file)),
        Err(Errno::LOOP | Errno::NXIO | Errno::NODEV) => Err(Refused::NotAFile),
        Err(_) => match statat(CWD, path, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => Err(Refused::Unreadable),
            Err(_) => Err(Refused::NotAFile),
        },
    }
}

/// Read the talk out of a session file. `id` is the name of the file.
///
/// Claude Code can be writing the file now. What stands behind the last line end is
/// left for the next run.
pub(crate) fn read_session(file: File, id: &str) -> Result<Session, Refused> {
    let meta = file.metadata().map_err(|_| Refused::Unreadable)?;
    if !meta.is_file() {
        return Err(Refused::NotAFile);
    }
    let mut session = Session {
        id: id.to_string(),
        ..Session::default()
    };
    let mut seen = BTreeSet::new();
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    for line in 1.. {
        bytes.clear();
        let mut limited = reader.by_ref().take(MAX_LINE + 1);
        let read = limited
            .read_until(b'\n', &mut bytes)
            .map_err(|_| Refused::Unreadable)?;
        if read as u64 > MAX_LINE {
            return Err(Refused::TooLarge);
        }
        if bytes.last() != Some(&b'\n') {
            break;
        }
        session.bytes_read += read as u64;
        if bytes.trim_ascii().is_empty() {
            continue;
        }
        let record: Value =
            serde_json::from_slice(&bytes).map_err(|_| Refused::BadLine { line })?;
        if !record.is_object() {
            return Err(Refused::BadLine { line });
        }
        take(&record, &mut session, &mut seen)?;
    }
    Ok(session)
}

fn take(record: &Value, session: &mut Session, seen: &mut BTreeSet<String>) -> Result<(), Refused> {
    if let Some(cwd) = record["cwd"].as_str() {
        session.cwds.insert(cwd.to_string());
    }
    match record["type"].as_str() {
        Some("custom-title") => {
            let title = text_of(record, "custom-title", "customTitle")?;
            add_title(session, title, true);
        }
        Some("ai-title") => {
            add_title(session, text_of(record, "ai-title", "aiTitle")?, false);
        }
        Some("pr-link") => {
            let number = record["prNumber"].as_u64().ok_or(Refused::MissingField {
                kind: "pr-link",
                field: "prNumber",
            })?;
            let repository = text_of(record, "pr-link", "prRepository")?.to_string();
            // Without a time of its own it goes with what was said before it. Empty
            // sorts before every time.
            let at = match record["timestamp"].is_null() {
                true => session
                    .messages
                    .last()
                    .map_or(String::new(), |m| m.at.clone()),
                false => time_of(record, "pr-link")?,
            };
            session.pulls.push(Pull {
                repository,
                number,
                at,
            });
        }
        Some("user") => {
            if let Some(message) = said_to_claude(record, session)? {
                keep(message, session, seen);
            }
        }
        Some("assistant") => {
            if let Some(message) = said_by_claude(record, session)? {
                keep(message, session, seen);
            }
        }
        Some(other) => count(session, other),
        None => count(session, "no type"),
    }
    Ok(())
}

fn add_title(session: &mut Session, title: &str, by_person: bool) {
    session.titles.push(Title {
        after: session.messages.len(),
        by_person,
        text: title.to_string(),
    });
}

fn keep(message: Message, session: &mut Session, seen: &mut BTreeSet<String>) {
    let empty = message.text.is_empty() && message.files.is_empty();
    if !empty && seen.insert(message.uuid.clone()) {
        session.messages.push(message);
    }
}

/// Count what is not known. Its name comes from the file, so only a plain word of
/// letters, digits and dashes is repeated.
fn count(session: &mut Session, name: &str) {
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ' ');
    let name = match name.len() <= 40 && name.chars().all(plain) {
        true => name,
        false => "another",
    };
    *session.unknown.entry(name.to_string()).or_default() += 1;
}

fn text_of<'a>(
    record: &'a Value,
    kind: &'static str,
    field: &'static str,
) -> Result<&'a str, Refused> {
    let missing = Refused::MissingField { kind, field };
    record[field].as_str().ok_or(missing)
}

fn time_of(record: &Value, kind: &'static str) -> Result<String, Refused> {
    let field = "timestamp";
    let time = DateTime::parse_from_rfc3339(text_of(record, kind, field)?)
        .map_err(|_| Refused::MissingField { kind, field })?;
    let time = time.to_utc();
    Ok(time.to_rfc3339_opts(SecondsFormat::Nanos, true))
}

fn flag(record: &Value, name: &str) -> bool {
    record[name].as_bool() == Some(true)
}

/// A record of the talk with the fields that each has, and with no text yet.
fn message(record: &Value, kind: &'static str, from: From) -> Result<Message, Refused> {
    let content = &record["message"]["content"];
    if !content.is_string() && !content.is_array() {
        let field = "message";
        return Err(Refused::MissingField { kind, field });
    }
    let branch = record["gitBranch"].as_str().filter(|name| !name.is_empty());
    Ok(Message {
        uuid: text_of(record, kind, "uuid")?.to_string(),
        at: time_of(record, kind)?,
        cwd: text_of(record, kind, "cwd")?.to_string(),
        branch: branch.map(str::to_string),
        from,
        text: String::new(),
        files: Vec::new(),
    })
}

/// A `user` record: the person, a helper's report, or one of the many things that
/// Claude Code writes in the person's place.
fn said_to_claude(record: &Value, session: &mut Session) -> Result<Option<Message>, Refused> {
    const KIND: &str = "user";
    if flag(record, "isSidechain") {
        return Ok(None);
    }
    let origin = &record["origin"];
    let from = origin["kind"].as_str();
    // Before the marks below: whether a report bears one says nothing about it.
    if from == Some("peer") && flag(origin, "handback") {
        let mut message = message(record, KIND, From::Helper)?;
        let report = text_of(origin, "helper report", "handbackReportText")?;
        message.text = report.trim().to_string();
        return Ok(Some(message));
    }
    let marks = ["isMeta", "isCompactSummary", "isVisibleInTranscriptOnly"];
    if marks.iter().any(|mark| flag(record, mark)) {
        return Ok(None);
    }
    let mut message = message(record, KIND, From::Person)?;
    message.text = without_notices(&talk(&record["message"]["content"], session));
    if message.text.is_empty() {
        return Ok(None);
    }
    match from {
        Some("human") => Ok(Some(message)),
        Some("peer" | "task-notification") => Ok(None),
        Some(_) => {
            count(session, "user of another origin");
            Ok(None)
        }
        // Older versions name no origin. They say how a prompt was given.
        None if !record["promptSource"].is_null() => Ok(Some(message)),
        None => {
            count(session, "user without origin");
            Ok(None)
        }
    }
}

fn said_by_claude(record: &Value, session: &mut Session) -> Result<Option<Message>, Refused> {
    let marks = [
        "isSidechain",
        "isMeta",
        "isVisibleInTranscriptOnly",
        "isApiErrorMessage",
    ];
    if marks.iter().any(|mark| flag(record, mark)) {
        return Ok(None);
    }
    let mut message = message(record, "assistant", From::Claude)?;
    let content = &record["message"]["content"];
    message.text = talk(content, session);
    for block in content.as_array().into_iter().flatten() {
        if block["type"] != "tool_use" {
            continue;
        }
        let (field, changed) = match block["name"].as_str() {
            Some("Edit" | "Write") => ("file_path", true),
            Some("NotebookEdit") => ("notebook_path", true),
            Some("Read") => ("file_path", false),
            _ => continue,
        };
        // A call that Claude got wrong can lack its path. It touched nothing.
        if let Some(path) = block["input"][field].as_str() {
            message.files.push(Touched {
                path: path.to_string(),
                changed,
            });
        }
    }
    Ok(Some(message))
}

/// The text blocks of a message, and nothing of the other ones.
fn talk(content: &Value, session: &mut Session) -> String {
    if let Some(text) = content.as_str() {
        return text.trim().to_string();
    }
    let mut texts = Vec::new();
    for block in content.as_array().into_iter().flatten() {
        match block["type"].as_str() {
            Some("text") => texts.extend(block["text"].as_str().map(str::trim)),
            Some("thinking" | "redacted_thinking" | "tool_use" | "tool_result" | "image") => {}
            _ => count(session, "block of another type"),
        }
    }
    texts.retain(|text| !text.is_empty());
    texts.join("\n\n")
}

/// Claude Code puts reminders and the output of commands into what the person typed,
/// between marks of its own. A mark that nothing closes is a word of the person's.
fn without_notices(text: &str) -> String {
    const MARKS: [&str; 6] = [
        "system-reminder",
        "local-command-stdout",
        "local-command-stderr",
        "local-command-caveat",
        "bash-stdout",
        "bash-stderr",
    ];
    let mut text = text.to_string();
    for mark in MARKS {
        let (open, close) = (format!("<{mark}>"), format!("</{mark}>"));
        while let Some(start) = text.find(&open) {
            let Some(length) = text[start..].find(&close) else {
                break;
            };
            text.replace_range(start..start + length + close.len(), "");
        }
    }
    text.trim().to_string()
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use serde_json::json;

    use super::*;

    const TALK: &str = include_str!("../../testdata/conversations/talk.jsonl");

    fn read(text: &str) -> Result<Session, Refused> {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(text.as_bytes()).unwrap();
        std::io::Seek::rewind(&mut file).unwrap();
        read_session(file, "one")
    }

    fn lines(records: &[Value]) -> String {
        records.iter().map(|record| format!("{record}\n")).collect()
    }

    fn person(uuid: &str, text: &str) -> Value {
        json!({"type": "user", "uuid": uuid, "timestamp": "2026-12-24T10:11:12.123Z",
            "cwd": "/home/ann/demo", "origin": {"kind": "human"},
            "message": {"content": text}})
    }

    #[test]
    fn the_talk_is_kept_and_the_rest_is_left_out() {
        let session = read(TALK).unwrap();
        let said: Vec<_> = session
            .messages
            .iter()
            .map(|message| (message.from, message.text.as_str()))
            .collect();
        assert_eq!(
            said,
            [
                (From::Person, "Why a map?"),
                (From::Person, "And a list?\n\nYes."),
                (From::Claude, "Because names change."),
                (From::Claude, ""),
                (From::Helper, "Helper report one."),
                (From::Person, "Typed by an old version."),
                (From::Person, "Go on."),
            ]
        );
        let touched = |path: &str, changed| Touched {
            path: format!("/home/ann/demo/{path}"),
            changed,
        };
        assert_eq!(
            session.messages[3].files,
            [
                touched("a.rs", true),
                touched("b.rs", true),
                touched("c.ipynb", true),
                touched("d.md", false),
            ]
        );
        assert_eq!(session.id, "one");
        assert_eq!(session.title_after(99), Some("Why a map"));
        assert_eq!(session.pulls.len(), 1);
        assert_eq!(session.pulls[0].repository, "example/demo");
        assert_eq!(session.pulls[0].at, "2026-12-24T10:00:11.000000000Z");
        let first = &session.messages[0];
        assert_eq!(first.at, "2026-12-24T10:00:01.123000000Z");
        assert_eq!(first.branch.as_deref(), Some("feat/map"));
        assert_eq!(session.bytes_read, TALK.len() as u64);
    }

    #[test]
    fn a_tool_result_never_reaches_a_message() {
        assert!(TALK.contains("planted-word"));
        let shown = format!("{:?}", read(TALK).unwrap());
        assert!(!shown.contains("planted-word"), "{shown}");
    }

    #[test]
    fn a_helper_report_is_known_by_handback() {
        let mut report = person("a", "");
        report["origin"] = json!({"kind": "peer", "handback": true, "handbackReportText": "Done."});
        report["isMeta"] = json!(true);
        let session = read(&lines(&[report.clone()])).unwrap();
        assert_eq!(session.messages[0].from, From::Helper);
        assert_eq!(session.messages[0].text, "Done.");
        report["origin"]["handbackReportText"].take();
        let refused = read(&lines(&[report])).unwrap_err();
        let field = "handbackReportText";
        assert!(matches!(refused, Refused::MissingField { field: f, .. } if f == field));
    }

    #[test]
    fn a_message_of_another_session_stays_out() {
        let mut other = person("a", "Not the person.");
        for origin in [
            json!({"kind": "peer"}),
            json!({"kind": "peer", "handback": false}),
        ] {
            other["origin"] = origin;
            assert!(read(&lines(&[other.clone()])).unwrap().messages.is_empty());
        }
    }

    #[test]
    fn an_unknown_type_is_counted() {
        let mut origin = person("a", "x");
        origin["origin"]["kind"] = json!("a new one");
        let session = read(&lines(&[
            json!({"type": "new-type"}),
            json!({"type": "new-type"}),
            json!({"type": "a path /home/ann/x"}),
            json!({"kind": 1}),
            origin,
        ]))
        .unwrap();
        let counted: Vec<_> = session
            .unknown
            .iter()
            .map(|(k, n)| (k.as_str(), *n))
            .collect();
        assert_eq!(
            counted,
            [
                ("another", 1),
                ("new-type", 2),
                ("no type", 1),
                ("user of another origin", 1)
            ]
        );
        assert_eq!(read(TALK).unwrap().unknown["user without origin"], 1);
    }

    #[test]
    fn a_known_type_without_its_field_refuses_the_session() {
        for kind in ["user", "assistant"] {
            for field in ["uuid", "timestamp", "cwd", "message"] {
                let mut record = person("a", "x");
                record["type"] = json!(kind);
                record.as_object_mut().unwrap().remove(field);
                let refused = read(&lines(&[person("b", "y"), record])).unwrap_err();
                assert_eq!(refused, Refused::MissingField { kind, field });
            }
        }
        let refused = read(&lines(&[json!({"type": "pr-link", "prNumber": 7})])).unwrap_err();
        assert!(refused.to_string().contains("prRepository"), "{refused}");
        let pull = json!({"type": "pr-link", "prNumber": 7, "prRepository": "example/demo"});
        let session = read(&lines(&[person("a", "x"), pull])).unwrap();
        assert_eq!(session.pulls[0].at, session.messages[0].at);
    }

    #[test]
    fn a_half_last_line_is_left_for_the_next_run() {
        let whole = lines(&[person("a", "one")]);
        let next = lines(&[person("b", "two")]);
        for cut in [1, next.len() / 2, next.len() - 1] {
            let session = read(&format!("{whole}{}", &next[..cut])).unwrap();
            assert_eq!(session.messages.len(), 1);
            assert_eq!(session.bytes_read, whole.len() as u64);
        }
        assert_eq!(read(&format!("{whole}{next}")).unwrap().messages.len(), 2);
    }

    #[test]
    fn a_broken_line_in_the_middle_refuses_the_session() {
        let whole = lines(&[person("a", "one")]);
        for broken in ["{\"type\": \"user\"", "[1]", "word"] {
            let refused = read(&format!("{whole}{broken}\n{whole}")).unwrap_err();
            assert_eq!(refused, Refused::BadLine { line: 2 });
        }
    }

    #[test]
    fn the_same_uuid_twice_counts_once() {
        let twice = lines(&[person("a", "one"), person("a", "one"), person("b", "two")]);
        assert_eq!(read(&twice).unwrap().messages.len(), 2);
    }

    #[test]
    fn a_folder_of_a_record_that_is_left_out_is_known() {
        let mut record = person("a", "x");
        record["isMeta"] = json!(true);
        record["cwd"] = json!("/home/ann/Secret");
        let session = read(&lines(&[record])).unwrap();
        assert!(session.messages.is_empty());
        assert!(session.cwds.contains("/home/ann/Secret"));
    }

    #[test]
    fn a_mark_that_nothing_closes_stays() {
        let text = "What does <system-reminder> mean?";
        let session = read(&lines(&[person("a", text)])).unwrap();
        assert_eq!(session.messages[0].text, text);
    }

    #[test]
    fn a_part_has_the_title_of_its_time() {
        let ai = |text: &str| json!({"type": "ai-title", "aiTitle": text});
        let own = |text: &str| json!({"type": "custom-title", "customTitle": text});
        let session = read(&lines(&[
            person("a", "x"),
            ai("made up"),
            person("b", "x"),
            own("given"),
            ai("made up again"),
            person("c", "x"),
        ]))
        .unwrap();
        let titles = [0, 1, 2, 3].map(|after| session.title_after(after).unwrap());
        assert_eq!(titles, ["made up", "made up", "given", "given"]);
        assert_eq!(Session::default().title_after(1), None);
    }

    #[test]
    fn no_link_and_no_pipe_is_a_session() {
        let dir = tempfile::tempdir().unwrap();
        let (file, link, pipe) = (
            dir.path().join("a.jsonl"),
            dir.path().join("b.jsonl"),
            dir.path().join("c.jsonl"),
        );
        std::fs::write(&file, TALK).unwrap();
        std::os::unix::fs::symlink(&file, &link).unwrap();
        crate::map::testing::make_pipe(&pipe);
        assert!(open_session(&file).is_ok());
        assert_eq!(open_session(&link).unwrap_err(), Refused::NotAFile);
        let refused = open_session(&pipe).and_then(|file| read_session(file, "c"));
        assert_eq!(refused.err(), Some(Refused::NotAFile));
        let refused = open_session(&dir.path().join("gone")).unwrap_err();
        assert_eq!(refused, Refused::NotAFile);
    }
}

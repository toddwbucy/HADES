//! A conversation in parts: whole exchanges, each part with its key, hash and links
//! (g16).
//!
//! The parts are cut in the order of the talk, and what comes later never moves an
//! earlier cut. So a conversation that grew changes its last part and adds new ones.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::clean::{AROUND_PATH, Cleaner, Cut, Finds, widened};
use super::record::{From, Message, Pull, Session};
use super::state::Known;

/// A part ends after the exchange that reaches so many characters.
pub(crate) const PART_CHARS: usize = 8_000;
/// The most characters of one part. A longer exchange is cut, because the backend has
/// to embed a part within one request.
pub(crate) const EXCHANGE_CHARS: usize = 100_000;
/// The most bytes that the text of a part has as JSON. The backend takes 512 KiB with
/// the links.
const TEXT_BYTES: usize = 256 * 1024;
/// The most links of one part, files and pull requests together.
const MAX_LINKS: usize = 1_000;
/// The most bytes of a title or a name.
const LABEL_BYTES: usize = 300;
/// The most bytes of `owner/name`.
const REPOSITORY_BYTES: usize = 140;

/// One part, clean and ready to be sent.
pub(crate) struct Part {
    /// The key of the conversation.
    pub(crate) conversation: String,
    /// `t0001` and on, or `h0001` and on for reports of helper agents.
    pub(crate) part: String,
    pub(crate) sha256: String,
    pub(crate) body: Value,
    /// The messages that it holds, whole or in part.
    pub(crate) uuids: Vec<String>,
    /// See [`Finds::folders`].
    pub(crate) folders: BTreeSet<String>,
    pub(crate) finds: Finds,
    /// What the settings took out, as [`Known::cuts`] keeps it.
    pub(crate) cuts: BTreeMap<String, Cut>,
    /// The settings took out something that the database can hold.
    pub(crate) newly_cut: bool,
}

/// Cleans the texts of one session, with what earlier runs took out of them.
struct Texts<'a> {
    clean: &'a Cleaner,
    known: Option<&'a Known>,
    /// Some part has no answer, so any text can be stored.
    unsure: bool,
}

/// What the settings took out of the texts of a part.
#[derive(Default)]
struct Cuts {
    all: BTreeMap<String, Cut>,
    newly: bool,
}

impl Texts<'_> {
    fn message(&self, message: &Message, cuts: &mut Cuts) -> (String, Finds) {
        let held = self.known.and_then(|known| known.cuts.get(&message.uuid));
        let (text, finds, cut) = self.clean.clean_again(&message.text, held);
        let is_known = |known: &Known| self.unsure || known.uuids.contains(&message.uuid);
        if !cut.is_empty() {
            cuts.newly |= held != Some(&cut) && self.known.is_some_and(is_known);
            cuts.all.insert(message.uuid.clone(), cut);
        }
        (text, finds)
    }

    /// A title or a name. It has no id, so what is kept of it is found by its hash.
    fn label(&self, text: &str, cuts: &mut Cuts) -> (String, Finds) {
        let held = self.known.and_then(|known| {
            let labels = known.cuts.iter().filter(|(name, cut)| **name == cut.rest);
            labels.map(|(_, cut)| cut).find(|cut| cut.fits(text))
        });
        let (text, finds, cut) = self.clean.clean_again(text, held);
        if !cut.is_empty() {
            cuts.newly |= held != Some(&cut) && self.known.is_some();
            cuts.all.insert(cut.rest.clone(), cut);
        }
        (text, finds)
    }
}

/// The key of a conversation. It holds nothing that can be read back.
pub(crate) fn conversation_key(session_id: &str) -> String {
    hex(&Sha256::digest(format!("claude_code\0{session_id}")))[..32].to_string()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The hash that the backend checks: over the JSON with sorted keys and no spaces.
fn hash_of(body: &Value) -> String {
    hex(&Sha256::digest(sorted(body).as_bytes()))
}

/// This `serde_json` keeps the order in which fields were put in, so they are sorted
/// here.
fn sorted(value: &Value) -> String {
    match value {
        Value::Array(values) => {
            let values: Vec<String> = values.iter().map(sorted).collect();
            format!("[{}]", values.join(","))
        }
        Value::Object(fields) => {
            let fields: BTreeMap<&String, &Value> = fields.iter().collect();
            let fields: Vec<String> = fields
                .into_iter()
                .map(|(name, value)| format!("{}:{}", Value::from(name.as_str()), sorted(value)))
                .collect();
            format!("{{{}}}", fields.join(","))
        }
        scalar => scalar.to_string(),
    }
}

/// What a part is made of, while it is put together.
#[derive(Default)]
struct Open<'a> {
    text: String,
    chars: usize,
    /// The size of the text as JSON.
    bytes: usize,
    messages: Vec<&'a Message>,
    /// Where its last message stands in the session.
    last: usize,
    finds: Finds,
    cuts: Cuts,
}

/// The parts of a session, without the messages that another session `owned` before.
/// `known` is what this computer keeps of the conversation.
///
/// `key_of` gives the key of a file on the map. A file that is withheld is not asked
/// for.
pub(crate) fn parts_of(
    session: &Session,
    owned: &dyn Fn(&str) -> bool,
    clean: &Cleaner,
    known: Option<&Known>,
    key_of: &dyn Fn(&Message, &Path) -> Option<String>,
) -> Vec<Part> {
    let mut parts = known.into_iter().flat_map(|known| known.parts.values());
    let texts = Texts {
        clean,
        known,
        unsure: parts.any(|part| part.sha256.is_empty()),
    };
    let mut talk: Vec<Open> = Vec::new();
    let mut reports: Vec<Open> = Vec::new();
    let mut repeats = false;
    for (index, message) in session.messages.iter().enumerate() {
        if owned(&message.uuid) {
            repeats = true;
            continue;
        }
        let list = match message.from {
            From::Helper => &mut reports,
            _ => &mut talk,
        };
        let ends = match message.from {
            From::Helper => true,
            From::Person => list.last().is_some_and(|part| part.chars >= PART_CHARS),
            From::Claude => false,
        };
        if ends || list.is_empty() {
            list.push(Open::default());
        }
        // Whole, before any cut: a cut could hide the half of a secret.
        let mut cuts = Cuts::default();
        let (text, mut finds) = texts.message(message, &mut cuts);
        // Which of them a part names is found below, for each part alone.
        finds.folders.clear();
        let named = clean.pieces_with_a_path(&text);
        for (at, (piece, place)) in pieces(message, &text).into_iter().enumerate() {
            let (chars, bytes) = (piece.chars().count(), json_bytes(&piece));
            let full = |part: &Open| {
                !part.text.is_empty()
                    && (part.chars + chars > EXCHANGE_CHARS || part.bytes + bytes > TEXT_BYTES)
            };
            if at > 0 || list.last().is_some_and(full) {
                list.push(Open::default());
            }
            let Some(part) = list.last_mut() else {
                continue;
            };
            if !piece.is_empty() {
                if !part.text.is_empty() {
                    part.text.push_str("\n\n");
                }
                part.text.push_str(&piece);
                part.chars += chars + 2;
                part.bytes += bytes + 4;
            }
            part.messages.push(message);
            part.last = index;
            part.cuts.newly |= cuts.newly;
            part.cuts.all.append(&mut cuts.all);
            part.finds += std::mem::take(&mut finds);
            let first = named.partition_point(|named| named.end <= place.start);
            let here = named[first..]
                .iter()
                .take_while(|named| named.start < place.end);
            // A path that the cut goes through is known to both parts.
            let around = widened(&text, &place, AROUND_PATH);
            part.finds.folders.extend(here.map(|named| {
                text[named.start.max(around.start)..named.end.min(around.end)].to_string()
            }));
        }
    }
    // Only a session that begins with calls of tools has a part without a text.
    talk.retain(|part| !part.text.is_empty());
    reports.retain(|part| !part.text.is_empty());

    let mut names = Cuts::default();
    let project = project_of(session, &texts, &mut names);
    let mut pulls = pulls_of(session, &talk, repeats, &texts, &mut names);
    let mut parts = Vec::new();
    for (letter, list) in [('t', talk), ('h', reports)] {
        let lasts: Vec<usize> = list.iter().map(|part| part.last).collect();
        for (index, open) in list.into_iter().enumerate() {
            let pulls = match letter {
                't' => std::mem::take(&mut pulls[index]),
                _ => BTreeSet::new(),
            };
            // Up to the last part a title counts until the next part begins, so that a
            // later one does not change a part that is full.
            let until = match lasts.get(index + 1) {
                Some(_) => open.last + 1,
                None => usize::MAX,
            };
            let about = About {
                name: format!("{letter}{:04}", index + 1),
                title: session.title_after(until),
                project: &project,
                pulls,
            };
            parts.push(close(session, open, about, &texts, key_of));
        }
    }
    if let Some(first) = parts.first_mut() {
        first.newly_cut |= names.newly;
        first.cuts.append(&mut names.all);
    }
    parts
}

/// What a part has beside its messages.
struct About<'a> {
    name: String,
    title: Option<&'a str>,
    project: &'a str,
    pulls: BTreeSet<(String, u64)>,
}

fn close(
    session: &Session,
    open: Open,
    about: About,
    texts: &Texts,
    key_of: &dyn Fn(&Message, &Path) -> Option<String>,
) -> Part {
    let mut finds = open.finds;
    let mut cuts = open.cuts;
    let mut label = |text: &str| {
        let (text, found) = texts.label(text, &mut cuts);
        finds += found;
        short(&text)
    };
    let title = about
        .title
        .map(&mut label)
        .filter(|title| !title.is_empty());
    let branch = open
        .messages
        .iter()
        .find_map(|message| message.branch.as_deref());
    let branch = branch.map(&mut label).filter(|branch| !branch.is_empty());

    let mut files: BTreeMap<String, (bool, u32, &str)> = BTreeMap::new();
    let mut uuids: Vec<String> = Vec::new();
    for message in &open.messages {
        if uuids.last() == Some(&message.uuid) {
            continue;
        }
        uuids.push(message.uuid.clone());
        for file in &message.files {
            let path = Path::new(&file.path);
            let Some(key) = (!texts.clean.is_withheld(path))
                .then(|| key_of(message, path))
                .flatten()
            else {
                continue;
            };
            let link = files.entry(key).or_insert((false, 0, ""));
            link.0 |= file.changed;
            link.1 = link.1.saturating_add(1);
            link.2 = link.2.max(&message.at);
        }
    }
    let mut files: Vec<_> = files.into_iter().collect();
    // The changed files stay before the ones that were only read.
    files.sort_by_key(|(_, (changed, ..))| !changed);
    files.truncate(MAX_LINKS.saturating_sub(about.pulls.len()));
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let files: Vec<Value> = files
        .into_iter()
        .map(|(key, (changed, count, last_at))| {
            let how = if changed { "changed" } else { "read" };
            json!({"count": count, "how": how, "key": key, "last_at": last_at})
        })
        .collect();
    let pulls: Vec<Value> = about
        .pulls
        .into_iter()
        .take(MAX_LINKS)
        .map(|(repository, number)| json!({"number": number, "repository": repository}))
        .collect();

    let times = || open.messages.iter().map(|message| message.at.as_str());
    let speaker = match open.messages.first().map(|message| message.from) {
        Some(From::Helper) => "helper",
        _ => "talk",
    };
    let mut body = json!({
        "ended_at": times().max(),
        "files": files,
        "project": about.project,
        "pulls": pulls,
        "speaker": speaker,
        "started_at": times().min(),
        "text": open.text,
        "title": title.as_deref().unwrap_or(about.project),
    });
    if let Some(branch) = branch {
        body["branch"] = json!(branch);
    }
    Part {
        conversation: conversation_key(&session.id),
        part: about.name,
        sha256: hash_of(&body),
        body,
        uuids,
        folders: std::mem::take(&mut finds.folders),
        finds,
        cuts: cuts.all,
        newly_cut: cuts.newly,
    }
}

/// The name of the folder that the session was started in. The home folder bears the
/// name of its user, so it is `home`.
fn project_of(session: &Session, texts: &Texts, cuts: &mut Cuts) -> String {
    let started = session
        .messages
        .first()
        .map(|message| Path::new(&message.cwd));
    let name = started
        .filter(|cwd| !texts.clean.is_home(cwd))
        .and_then(Path::file_name)
        .map(|name| short(&texts.label(&name.to_string_lossy(), cuts).0));
    name.filter(|name| !name.is_empty())
        .unwrap_or_else(|| "home".into())
}

/// The pull requests of each part of the talk: those that were named from its first
/// message on and before the next part.
fn pulls_of(
    session: &Session,
    talk: &[Open],
    repeats: bool,
    texts: &Texts,
    cuts: &mut Cuts,
) -> Vec<BTreeSet<(String, u64)>> {
    let mut pulls = vec![BTreeSet::new(); talk.len()];
    let starts: Vec<&str> = talk
        .iter()
        .map(|part| part.messages.first().map_or("", |message| &message.at))
        .collect();
    for Pull {
        repository,
        number,
        at,
    } in &session.pulls
    {
        let before = starts.partition_point(|start| *start <= at.as_str());
        // What stands before the first part belongs to the session that held those
        // messages first.
        if before == 0 && repeats {
            continue;
        }
        // Anything else than `owner/name` can be a text that was put there.
        let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
        let is_name = repository.len() <= REPOSITORY_BYTES
            && repository.split('/').count() == 2
            && repository
                .split('/')
                .all(|name| !name.is_empty() && name.chars().all(plain));
        if !is_name || texts.label(repository, cuts).0 != *repository {
            continue;
        }
        if let Some(part) = pulls.get_mut(before.saturating_sub(1)) {
            part.insert((repository.clone(), *number));
        }
    }
    pulls
}

/// A message with its first line, in pieces that each fit in a part, and where each
/// stands in the text. A message without a text is one empty piece: it still has its
/// files.
fn pieces(message: &Message, text: &str) -> Vec<(String, Range<usize>)> {
    let mut at = text.len() - text.trim_start().len();
    let text = text.trim();
    if text.is_empty() {
        return vec![(String::new(), 0..0)];
    }
    let who = match message.from {
        From::Person => "Person",
        From::Claude => "Claude",
        From::Helper => "Helper agent",
    };
    let time = message
        .at
        .get(..16)
        .unwrap_or(&message.at)
        .replace('T', " ");
    let mut pieces = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let goes_on = if pieces.is_empty() { "" } else { ", continued" };
        let head = format!("{who}, {time}{goes_on}:\n");
        let (piece, behind) = rest.split_at(fits(rest, EXCHANGE_CHARS - head.len()));
        let whole = format!("{head}{}", piece.trim_end_matches('\n'));
        pieces.push((whole, at..at + piece.len()));
        at += piece.len();
        rest = behind;
    }
    pieces
}

/// How much of a text fits in a part: all of it, or up to the last line end before the
/// limit. A single line that is longer is cut where the limit is.
fn fits(text: &str, chars: usize) -> usize {
    let limit = TEXT_BYTES - 1_024;
    let mut bytes = 0;
    let mut line_end = 0;
    for (count, (at, c)) in text.char_indices().enumerate() {
        bytes += escaped(c);
        if count >= chars || bytes > limit {
            return if line_end > 0 { line_end } else { at };
        }
        if c == '\n' {
            line_end = at + 1;
        }
    }
    text.len()
}

/// How many bytes a character takes in JSON.
fn escaped(c: char) -> usize {
    match c {
        '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
        c if c < ' ' => 6,
        c => c.len_utf8(),
    }
}

fn json_bytes(text: &str) -> usize {
    text.chars().map(escaped).sum()
}

/// A title or a name on one line, and not longer than a label may be.
fn short(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut text = words.join(" ");
    let mut end = LABEL_BYTES.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversations::record::{Title, Touched};
    use crate::map::settings::Settings;

    fn cleaner() -> Cleaner {
        let settings = Settings {
            private: vec!["Secret".into()],
            ..Settings::default()
        };
        Cleaner::new(Path::new("/home/ann"), &settings).unwrap()
    }

    /// A message at this minute, with a uuid made of it.
    fn said(minute: usize, from: From, text: &str) -> Message {
        Message {
            uuid: format!("u{minute}"),
            at: format!(
                "2026-12-24T{:02}:{:02}:00.000000000Z",
                minute / 60,
                minute % 60
            ),
            cwd: "/home/ann/demo".into(),
            branch: Some("main".into()),
            from,
            text: text.into(),
            files: Vec::new(),
        }
    }

    fn session(messages: Vec<Message>) -> Session {
        Session {
            id: "one".into(),
            titles: vec![Title {
                after: 0,
                by_person: true,
                text: "Why".into(),
            }],
            messages,
            ..Session::default()
        }
    }

    /// Exchanges of a question and an answer with this many characters.
    fn exchanges(count: usize, answer: usize) -> Vec<Message> {
        let pair = |at: usize| {
            [
                said(2 * at, From::Person, "And now?"),
                said(2 * at + 1, From::Claude, &"word ".repeat(answer / 5)),
            ]
        };
        (0..count).flat_map(pair).collect()
    }

    /// A map that holds every file below `/home/ann/demo`.
    fn key_of(path: &Path) -> Option<String> {
        let name = path.strip_prefix("/home/ann").ok()?.to_str()?;
        Some(crate::conversations::parts::hex(&Sha256::digest(name))[..32].to_string())
    }

    fn cut(session: &Session) -> Vec<Part> {
        parts_of(session, &|_| false, &cleaner(), None, &|_, path| {
            key_of(path)
        })
    }

    fn text(part: &Part) -> &str {
        part.body["text"].as_str().unwrap()
    }

    fn names(parts: &[Part]) -> Vec<&str> {
        parts.iter().map(|part| part.part.as_str()).collect()
    }

    fn touched(path: &str, changed: bool) -> Touched {
        Touched {
            path: path.into(),
            changed,
        }
    }

    #[test]
    fn a_part_ends_after_the_exchange_that_reaches_8000() {
        let parts = cut(&session(exchanges(5, 3_000)));
        assert_eq!(names(&parts), ["t0001", "t0002"]);
        assert_eq!(parts[0].uuids, ["u0", "u1", "u2", "u3", "u4", "u5"]);
        assert_eq!(parts[1].uuids, ["u6", "u7", "u8", "u9"]);
        assert_eq!(
            parts[0].body["started_at"],
            "2026-12-24T00:00:00.000000000Z"
        );
        assert_eq!(parts[0].body["ended_at"], "2026-12-24T00:05:00.000000000Z");
        assert_eq!(parts[0].conversation, conversation_key("one"));
        assert_eq!(parts[0].conversation.len(), 32);
    }

    #[test]
    fn a_grown_session_changes_only_its_last_part() {
        let mut grown = session(exchanges(12, 3_000));
        let full = cut(&grown);
        let hashes = |parts: &[Part]| -> Vec<String> {
            parts.iter().map(|part| part.sha256.clone()).collect()
        };
        for length in (1..24).rev() {
            grown.messages.truncate(length);
            let parts = cut(&grown);
            let closed = parts.len() - 1;
            assert_eq!(
                hashes(&parts)[..closed],
                hashes(&full)[..closed],
                "{length}"
            );
        }
        // A new title is the title of what comes behind it.
        let mut renamed = session(exchanges(12, 3_000));
        renamed.titles.push(Title {
            after: 24,
            by_person: true,
            text: "Another".into(),
        });
        let renamed = cut(&renamed);
        let last = full.len() - 1;
        assert_eq!(hashes(&renamed)[..last], hashes(&full)[..last]);
        assert_eq!(renamed[last].body["title"], "Another");
    }

    #[test]
    fn helper_reports_have_their_own_series() {
        let mut messages = exchanges(1, 100);
        messages.insert(1, said(70, From::Helper, "Report one."));
        messages.push(said(71, From::Helper, "Report two."));
        let parts = cut(&session(messages));
        assert_eq!(names(&parts), ["t0001", "h0001", "h0002"]);
        assert!(!text(&parts[0]).contains("Report"));
        assert_eq!(parts[0].body["speaker"], "talk");
        assert_eq!(parts[1].body["speaker"], "helper");
        assert_eq!(
            text(&parts[2]),
            "Helper agent, 2026-12-24 01:11:\nReport two."
        );
    }

    #[test]
    fn each_text_says_who_speaks_and_when() {
        let parts = cut(&session(vec![
            said(498, From::Person, "Why?"),
            said(499, From::Claude, "Because."),
        ]));
        assert_eq!(
            text(&parts[0]),
            "Person, 2026-12-24 08:18:\nWhy?\n\nClaude, 2026-12-24 08:19:\nBecause."
        );
    }

    #[test]
    fn an_exchange_over_the_limit_is_cut_between_messages() {
        let mut messages = vec![said(0, From::Person, "Go.")];
        messages.extend((1..=5).map(|at| said(at, From::Claude, &"word ".repeat(8_000))));
        let parts = cut(&session(messages));
        let uuids: Vec<_> = parts.iter().map(|part| part.uuids.clone()).collect();
        assert_eq!(
            uuids,
            [vec!["u0", "u1", "u2"], vec!["u3", "u4"], vec!["u5"]]
        );
        for part in &parts {
            assert!(text(part).chars().count() <= EXCHANGE_CHARS);
        }
    }

    #[test]
    fn one_message_over_the_limit_is_cut_at_a_line_end() {
        let line = format!("{}\n", "ä".repeat(999));
        let long = line.repeat(250);
        let parts = cut(&session(vec![
            said(0, From::Person, "Go."),
            said(1, From::Claude, &long),
        ]));
        assert!(parts.len() >= 3);
        let mut kept = 0;
        for part in &parts {
            assert!(text(part).chars().count() <= EXCHANGE_CHARS);
            let lines = text(part).lines().filter(|line| line.starts_with('ä'));
            kept += lines
                .inspect(|line| assert_eq!(line.chars().count(), 999))
                .count();
        }
        assert_eq!(kept, 250);
        // Without a line end it is cut all the same, and nothing is lost.
        let parts = cut(&session(vec![said(0, From::Claude, &"x".repeat(250_000))]));
        let kept: usize = parts
            .iter()
            .map(|part| text(part).matches('x').count())
            .sum();
        assert_eq!(kept, 250_000);
    }

    /// What counts is the size as JSON, where one character can take six bytes.
    #[test]
    fn no_part_is_larger_than_a_request_may_be() {
        for character in ["\u{1}", "語", "\""] {
            let mut messages = vec![said(0, From::Claude, &character.repeat(300_000))];
            messages[0].files = (0..3_000)
                .map(|at| touched(&format!("/home/ann/demo/{at}"), at % 2 == 0))
                .collect();
            for part in cut(&session(messages)) {
                let links = part.body["files"].as_array().unwrap().len();
                assert!(links <= MAX_LINKS);
                assert!(part.body.to_string().len() <= 512 * 1024);
            }
        }
    }

    /// So that a folder made private later takes out each part that names it, and no other.
    #[test]
    fn each_part_of_a_long_message_knows_its_own_paths() {
        let clean = |folder: &str| {
            let settings = Settings {
                private: vec![folder.into()],
                ..Settings::default()
            };
            Cleaner::new(Path::new("/home/ann"), &settings).unwrap()
        };
        let words = |count: usize| "word ".repeat(count / 5);
        // In lines, and in one line with a path that the cut goes through.
        let head = "Person, 2026-12-24 00:01:\n".len();
        let before = "x".repeat(EXCHANGE_CHARS - head - 8);
        let lines = format!(
            "~/first/a.md\n{}\n~/second/b.md\n{}\n~/first/c.md",
            words(EXCHANGE_CHARS - 50),
            words(EXCHANGE_CHARS - 55)
        );
        for (text, folder, named) in [
            (&lines, "first", vec![true, false, true]),
            (&lines, "second", vec![false, true, false]),
            (
                &format!("{before} ~/second/b.md {}", words(500)),
                "second",
                vec![true, true],
            ),
        ] {
            let session = session(vec![said(1, From::Person, text)]);
            let parts = cut(&session);
            let clean = clean(folder);
            let found: Vec<bool> = parts
                .iter()
                .map(|part| part.folders.iter().any(|text| clean.names_private(text)))
                .collect();
            assert_eq!(found, named, "{folder}");
            let long = parts.iter().flat_map(|part| &part.folders);
            assert!(long.map(String::len).max().unwrap() < 2_000);
        }
    }

    #[test]
    fn a_secret_across_a_cut_is_gone() {
        let secret = ["gh", "p_", &"a1b2c3d4".repeat(4)].concat();
        for before in 99_900..99_990 {
            let long = format!("{} {secret} {}", "x".repeat(before), "y".repeat(50));
            let parts = cut(&session(vec![said(0, From::Claude, &long)]));
            assert!(
                parts.iter().all(|part| !text(part).contains("b2c3")),
                "{before}"
            );
            assert_eq!(parts.iter().map(|part| part.finds.shapes).sum::<u64>(), 1);
        }
    }

    #[test]
    fn a_message_that_another_session_owns_is_left_out() {
        let mut again = session(exchanges(2, 100));
        let pull = |at: usize, number| Pull {
            repository: "example/demo".into(),
            number,
            at: said(at, From::Person, "").at,
        };
        again.pulls = vec![pull(1, 1), pull(3, 2)];
        let owned = |uuid: &str| matches!(uuid, "u0" | "u1");
        let parts = parts_of(&again, &owned, &cleaner(), None, &|_, path| key_of(path));
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].uuids, ["u2", "u3"]);
        assert_eq!(
            parts[0].body["pulls"],
            json!([{"number": 2, "repository": "example/demo"}])
        );
        assert!(parts_of(&again, &|_| true, &cleaner(), None, &|_, path| key_of(path)).is_empty());
    }

    #[test]
    fn a_file_link_counts_and_says_changed_over_read() {
        let mut messages = exchanges(1, 100);
        messages[1].files = vec![
            touched("/home/ann/demo/a.rs", false),
            touched("/home/ann/demo/b.rs", false),
        ];
        let mut only_files = said(2, From::Claude, "");
        only_files.files = vec![touched("/home/ann/demo/a.rs", true)];
        messages.push(only_files);
        let parts = cut(&session(messages));
        let link = |path: &str, how: &str, count: u32, minute: usize| {
            let at = said(minute, From::Person, "").at;
            json!({"count": count, "how": how, "key": key_of(Path::new(path)), "last_at": at})
        };
        let mut expected = vec![
            link("/home/ann/demo/a.rs", "changed", 2, 2),
            link("/home/ann/demo/b.rs", "read", 1, 1),
        ];
        expected.sort_by_key(|link| link["key"].to_string());
        assert_eq!(parts[0].body["files"], json!(expected));
        assert_eq!(parts[0].uuids.len(), 3);
    }

    #[test]
    fn a_withheld_file_gives_no_link() {
        let mut messages = exchanges(1, 100);
        messages[1].files = vec![
            touched("/home/ann/Secret/a.md", true),
            touched("/tmp/not-on-the-map", true),
        ];
        assert_eq!(cut(&session(messages))[0].body["files"], json!([]));
    }

    #[test]
    fn a_pull_request_goes_to_the_part_of_its_time_once() {
        let mut talk = session(exchanges(4, 9_000));
        let pull = |minute: usize, repository: &str| Pull {
            repository: repository.into(),
            number: 7,
            at: said(minute, From::Person, "").at,
        };
        talk.pulls = vec![
            pull(3, "example/demo"),
            pull(3, "example/demo"),
            pull(5, "example/demo"),
            pull(5, "not a repository"),
        ];
        let pulls: Vec<usize> = cut(&talk)
            .iter()
            .map(|part| part.body["pulls"].as_array().unwrap().len())
            .collect();
        assert_eq!(pulls, [0, 1, 1, 0]);
    }

    #[test]
    fn titles_and_branches_are_cleaned_too() {
        let mut talk = session(exchanges(1, 100));
        talk.titles[0].text = "About ~/Secret/x.md\nand password: x".into();
        talk.messages[0].branch = Some("Secret/x".into());
        let part = &cut(&talk)[0];
        let title = "About [private file] and password: [secret removed]";
        assert_eq!(part.body["title"], title);
        assert_eq!(part.body["branch"], "[private file]");
        assert_eq!(part.finds.private_paths, 2);
        assert_eq!(part.body["project"], "demo");
    }

    #[test]
    fn the_home_folder_as_a_project_does_not_name_its_user() {
        let mut talk = session(exchanges(1, 100));
        talk.messages[0].cwd = "/home/ann".into();
        talk.titles.clear();
        let part = &cut(&talk)[0];
        assert_eq!(part.body["project"], "home");
        assert_eq!(part.body["title"], "home");
    }

    #[test]
    fn the_hash_does_not_depend_on_map_order() {
        let with = |order: [&str; 2]| {
            let mut messages = exchanges(1, 100);
            messages[1].files = order.map(|path| touched(path, true)).to_vec();
            cut(&session(messages))[0].sha256.clone()
        };
        let (a, b) = ("/home/ann/demo/a.rs", "/home/ann/demo/b.rs");
        assert_eq!(with([a, b]), with([b, a]));
        // The backend reads the same bytes: its own example has this hash.
        let example = include_str!("../../../hades-core/testdata/conversations/put_call.json");
        let example: Value = serde_json::from_str(example).unwrap();
        assert_eq!(hash_of(&example["body"]), example["sha256"]);
    }
}

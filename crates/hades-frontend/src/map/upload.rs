//! Sending the chosen files of the map (g13 step 2).
//!
//! The endpoint says which files are chosen, by the keys of their rows. A key can
//! only stand for a file that this run's walk recorded, and [`Gate`] decides at each
//! step whether that file may leave.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::open::{Gate, NotOpened, path_of};
use super::run::{MapBackend, Summary, read_whole_map};
use super::settings::Settings;
use super::walk::{Kind, Walk};
use super::wire::entries_by_key;
use crate::mcp_client::{REFUSED, RPC_ERROR, TRANSPORT, ToolError};

const MIB: usize = 1024 * 1024;

/// The first part of a file. The endpoint gives a request 15 seconds to arrive, and
/// how fast the line is shows only on the way.
const FIRST_PART: usize = MIB;

/// The most that is held of a file at a time, whatever the endpoint would take.
const LARGEST_PART: usize = 8 * MIB;

const SMALLEST_PART: usize = MIB / 4;

/// A part that took less time than this doubles the next one.
const QUICK: Duration = Duration::from_secs(3);

/// How often one file is started while the connection fails, before the run stops.
const MAX_TRIES: u32 = 4;

/// The waits before each new try of a call that met a busy backend.
const BUSY_WAITS: [Duration; 4] = [
    Duration::from_secs(2),
    Duration::from_secs(5),
    Duration::from_secs(10),
    Duration::from_secs(20),
];

/// How many files the backend may fail to take in a row before the run stops. A
/// cause that lies in one file does not come so often.
const MAX_FAILED: u32 = 5;

/// The most files that the person is told by name, for each reason.
const MAX_NOTES: usize = 20;

/// What a run did, in numbers. It is the command's output on stdout, and holds no
/// name.
#[derive(Debug, Default, Serialize)]
pub struct UploadSummary {
    pub map: Summary,
    /// The present files that a choice covers.
    pub chosen: u64,
    /// Of these, the ones whose copy the endpoint held already.
    pub kept_before: u64,
    pub sent: Sent,
    /// The endpoint had the bytes, of another file or from before, or the file is
    /// empty.
    pub taken_without_bytes: u64,
    /// Chosen, and of a kind or a size that the endpoint does not take.
    pub not_taken: u64,
    /// Changed on the disk or in the map while the run went on. The next one sends
    /// them.
    pub changed: u64,
    /// In the stored map, and not among what this run walked.
    pub not_here: u64,
    pub unreadable: u64,
    /// The settings came to keep them on this machine while the run went on.
    pub withheld: u64,
    /// The backend did not take them, for a reason of its own.
    pub failed: u64,
    /// Every byte of a file that was sent, also of one that was then not finished.
    pub content_bytes_sent: u64,
    /// Only in a dry run: what a real one would have sent at the most.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub would_send: Option<WouldSend>,
    pub dry_run: bool,
    /// The files that were not sent, for the person's screen.
    #[serde(skip)]
    pub notes: Vec<Note>,
}

/// A file that was not sent, by its path.
#[derive(Debug, PartialEq)]
pub struct Note {
    pub(super) entry: usize,
    pub path: String,
    pub why: NotSent,
}

#[derive(Debug, PartialEq)]
pub enum NotSent {
    Changed,
    Unreadable,
    /// With the backend's own words.
    Failed(String),
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Sent {
    pub files: u64,
    /// The sizes of these files.
    pub bytes: u64,
    /// Every `home_put`, a refused one included.
    pub calls: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct WouldSend {
    pub files: u64,
    pub bytes: u64,
}

impl UploadSummary {
    /// Of an upload that follows this map pass and has not begun.
    pub fn after(map: Summary) -> Self {
        Self {
            dry_run: map.dry_run,
            map,
            ..Self::default()
        }
    }

    /// How many wanted files a finished run did not bring over.
    pub fn left(&self) -> u64 {
        match self.dry_run {
            true => 0,
            false => self.changed + self.not_here + self.unreadable + self.withheld + self.failed,
        }
    }

    fn not_opened(&mut self, why: NotOpened, walk: &Walk, entry: usize) {
        match why {
            NotOpened::Changed => self.not_sent(NotSent::Changed, walk, entry),
            NotOpened::Unreadable => self.not_sent(NotSent::Unreadable, walk, entry),
            // Its name can be private now.
            NotOpened::Withheld => self.withheld += 1,
        }
    }

    fn not_sent(&mut self, why: NotSent, walk: &Walk, entry: usize) {
        *match why {
            NotSent::Changed => &mut self.changed,
            NotSent::Unreadable => &mut self.unreadable,
            NotSent::Failed(_) => &mut self.failed,
        } += 1;
        let kind = std::mem::discriminant(&why);
        let same = |note: &&Note| std::mem::discriminant(&note.why) == kind;
        if self.notes.iter().filter(same).count() < MAX_NOTES {
            let path = path_of(walk, entry);
            self.notes.push(Note { entry, path, why });
        }
    }
}

/// One row of `home_list` with `chosen`.
#[derive(Debug, Deserialize)]
struct Chosen {
    #[serde(rename = "_key")]
    key: String,
    upload: State,
    content_hash: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum State {
    Kept,
    Wanted,
    NotTaken,
}

/// Every chosen file, to the last page, and the largest one that the endpoint takes.
async fn read_chosen<B: MapBackend>(backend: &B) -> anyhow::Result<(Vec<Chosen>, u64)> {
    #[derive(Deserialize)]
    struct Page {
        rows: Vec<Chosen>,
        next: Option<String>,
        limits: Limits,
    }
    #[derive(Deserialize)]
    struct Limits {
        /// Not there when the endpoint keeps no files, which `home_put` then says.
        max_file: Option<u64>,
    }
    let mut chosen = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let page = backend.chosen(cursor.clone()).await.context("home_list")?;
        // The parser's own error can repeat a name of the map.
        let page: Page = serde_json::from_value(page)
            .ok()
            .context("a page of the chosen files has another shape than this program reads")?;
        // A page can be empty while more follow.
        chosen.extend(page.rows);
        if page.next.is_none() {
            return Ok((chosen, page.limits.max_file.unwrap_or(u64::MAX)));
        }
        anyhow::ensure!(page.next != cursor, "home_list gave the same page twice");
        cursor = page.next;
    }
}

/// The chosen files that the endpoint never takes, by their keys, and the largest
/// file that it takes.
pub(crate) async fn never_taken<B: MapBackend>(
    backend: &B,
) -> anyhow::Result<(HashSet<String>, u64)> {
    let (chosen, max_file) = read_chosen(backend).await?;
    let never = chosen
        .into_iter()
        .filter(|row| row.upload == State::NotTaken);
    Ok((never.map(|row| row.key).collect(), max_file))
}

/// Sends the chosen files whose copy the endpoint does not hold, one at a time.
///
/// `walk` is the one that the map pass just used, and `summary` begins with what that
/// pass did. `settings` reads the settings file again. In a dry run no file is opened.
///
/// A file that the backend fails to take is counted and named, and the run goes on
/// with the next one. An error is what concerns every file. `summary` then holds what
/// was done until there.
pub async fn upload<B: MapBackend>(
    backend: &B,
    root: &Path,
    walk: &Walk,
    settings: &dyn Fn() -> anyhow::Result<Settings>,
    summary: &mut UploadSummary,
) -> anyhow::Result<()> {
    let stored = read_whole_map(backend).await?;
    let entries: HashMap<String, usize> = entries_by_key(walk, &stored);
    drop(stored);
    let gate = Gate::new(root, walk, settings)?;
    let told = send_wanted(backend, &gate, walk, &entries, summary).await;
    // A file can have been noted before its folder became private.
    summary.notes.retain(|note| gate.may_be_named(note.entry));
    told
}

async fn send_wanted<B: MapBackend>(
    backend: &B,
    gate: &Gate<'_>,
    walk: &Walk,
    entries: &HashMap<String, usize>,
    summary: &mut UploadSummary,
) -> anyhow::Result<()> {
    let mut would_send = WouldSend::default();
    let mut failed = 0;
    let (chosen, max_file) = read_chosen(backend).await?;
    for row in chosen {
        summary.chosen += 1;
        match row.upload {
            State::Kept => summary.kept_before += 1,
            State::NotTaken => summary.not_taken += 1,
            State::Wanted => {
                let Some(&entry) = entries.get(&row.key) else {
                    summary.not_here += 1;
                    continue;
                };
                let size = match walk.entries[entry].kind {
                    Kind::File { size, .. } => size,
                    Kind::Folder { .. } => 0,
                };
                // It would be read to its end for its hash, and then refused.
                if size > max_file {
                    summary.not_taken += 1;
                    continue;
                }
                if summary.dry_run {
                    would_send.files += 1;
                    would_send.bytes += size;
                    continue;
                }
                let sending = Sending {
                    backend,
                    gate,
                    row: &row,
                    entry,
                };
                match sending.send(walk, summary).await? {
                    Outcome::Sent(size) => {
                        summary.sent.files += 1;
                        summary.sent.bytes += size;
                        failed = 0;
                    }
                    Outcome::Held => {
                        summary.taken_without_bytes += 1;
                        failed = 0;
                    }
                    Outcome::Failed(why) => {
                        failed += 1;
                        let stops = failed == MAX_FAILED;
                        let last = stops.then(|| why.clone());
                        summary.not_sent(NotSent::Failed(why), walk, entry);
                        if let Some(last) = last {
                            anyhow::bail!(
                                "the backend failed to take {MAX_FAILED} files in a row, the last \
                                 one with: {last}"
                            );
                        }
                    }
                    Outcome::NotTaken => summary.not_taken += 1,
                    Outcome::NotOpened(why) => summary.not_opened(why, walk, entry),
                }
            }
        }
    }
    summary.would_send = summary.dry_run.then_some(would_send);
    Ok(())
}

enum Outcome {
    Sent(u64),
    Held,
    NotTaken,
    NotOpened(NotOpened),
    /// The backend failed on this file, and the next one can go well.
    Failed(String),
}

/// Why one try at a file ended early.
enum Ended {
    /// The file has its outcome, and the run goes on.
    File(Outcome),
    /// The connection failed, and the file is started again.
    Transport(ToolError),
    OutOfOrder(ToolError),
    /// The backend has no time for the call now, and the same call can go well later.
    Busy(ToolError),
    /// The run stops.
    Run(anyhow::Error),
}

impl From<anyhow::Error> for Ended {
    fn from(error: anyhow::Error) -> Self {
        Self::Run(error)
    }
}

impl From<NotOpened> for Ended {
    fn from(why: NotOpened) -> Self {
        Self::File(Outcome::NotOpened(why))
    }
}

/// What a refused `home_put` means for the run.
fn ended(error: ToolError) -> Ended {
    let reason = match error.code.as_str() {
        TRANSPORT => return Ended::Transport(error),
        // `CONFLICT`: the map changed each time the folders above the file were read.
        "MCP_BUSY" | "CONFLICT" | DATABASE_UNAVAILABLE => return Ended::Busy(error),
        "UPLOAD_REFUSED" => error.message.split(':').next().unwrap_or_default(),
        // The login has no access, or the endpoint does not know the call.
        "ACCESS_DENIED" | REFUSED | RPC_ERROR | "MCP_NO_AUTHORITY" | "MCP_SHUTTING_DOWN"
        | "PROXY_REFUSED" => {
            return stops(error);
        }
        _ => "",
    };
    match reason {
        "changed" | "gone" | "not_mapped" | "not_chosen" | "hash_mismatch" => {
            NotOpened::Changed.into()
        }
        "too_large" | "not_taken" => Ended::File(Outcome::NotTaken),
        "out_of_order" => Ended::OutOfOrder(error),
        "busy" => Ended::Busy(error),
        "quota" | "no_space" | "off" => stops(error),
        _ => Ended::File(Outcome::Failed(error.to_string())),
    }
}

/// What the endpoint answers when it reaches no database.
const DATABASE_UNAVAILABLE: &str = "DATABASE_UNAVAILABLE";

/// The end of the run for a refusal that every other file would meet too.
fn stops(error: ToolError) -> Ended {
    Ended::Run(anyhow::Error::new(error).context("home_put"))
}

/// What `home_put` answers.
#[derive(Deserialize)]
struct Answer {
    held: bool,
    received: u64,
    part_bytes: usize,
}

/// One wanted file on its way.
struct Sending<'a, B> {
    backend: &'a B,
    gate: &'a Gate<'a>,
    row: &'a Chosen,
    entry: usize,
}

/// The fields of the file that every call names.
struct Named {
    sha256: String,
    size: u64,
    mtime: String,
}

impl<B: MapBackend> Sending<'_, B> {
    async fn send(&self, walk: &Walk, summary: &mut UploadSummary) -> anyhow::Result<Outcome> {
        let mut file = match self.gate.open(self.entry)? {
            Ok(file) => file,
            Err(why) => return Ok(Outcome::NotOpened(why)),
        };
        let Kind::File { size, mtime, .. } = &walk.entries[self.entry].kind else {
            return Ok(Outcome::NotOpened(NotOpened::Changed));
        };
        let sha256 = match hash(&mut file, *size, &|| false) {
            Ok(Some(sha256)) => sha256,
            Ok(None) => return Ok(Outcome::NotOpened(NotOpened::Changed)),
            Err(_) => return Ok(Outcome::NotOpened(NotOpened::Unreadable)),
        };
        let named = Named {
            sha256,
            size: *size,
            mtime: mtime.clone(),
        };
        let mut first_part = FIRST_PART;
        let (mut tries, mut out_of_order) = (1, false);
        loop {
            match self.start(&mut file, &named, first_part, summary).await {
                Ok(outcome) | Err(Ended::File(outcome)) => return Ok(outcome),
                Err(Ended::Run(error)) => return Err(error),
                Err(Ended::OutOfOrder(error)) => {
                    if std::mem::replace(&mut out_of_order, true) {
                        return Ok(Outcome::Failed(format!(
                            "Another run may be sending it too: {error}"
                        )));
                    }
                }
                Err(Ended::Busy(error)) if error.code == DATABASE_UNAVAILABLE => {
                    return Err(anyhow::Error::new(error).context("home_put"));
                }
                Err(Ended::Busy(error)) => {
                    let tries = BUSY_WAITS.len() + 1;
                    return Ok(Outcome::Failed(format!("{tries} tries: {error}")));
                }
                Err(Ended::Transport(error)) => {
                    if tries == MAX_TRIES {
                        let what = format!("home_put failed {MAX_TRIES} times for one file");
                        // Whether the way is cut, or only this file does not get
                        // through.
                        let page = json!({"limit": 1, "paths": false});
                        return match self.backend.list(page).await {
                            Err(lost) if lost.code == TRANSPORT => {
                                Err(anyhow::Error::new(error).context(what))
                            }
                            _ => Ok(Outcome::Failed(format!("{what}: {error}"))),
                        };
                    }
                    tries += 1;
                    first_part = (first_part / 2).max(SMALLEST_PART);
                }
            }
        }
    }

    /// The whole file from its start, in parts that begin at this size.
    async fn start(
        &self,
        file: &mut File,
        named: &Named,
        mut part: usize,
        summary: &mut UploadSummary,
    ) -> Result<Outcome, Ended> {
        let mut largest = LARGEST_PART;
        // For a small new file the question would cost as much as the file. An
        // empty one is only a question.
        let known = self.row.content_hash.as_ref() == Some(&named.sha256);
        if named.size == 0 || named.size > MIB as u64 || known {
            let answer = self.put(named, None, summary).await?;
            if answer.held {
                return Ok(Outcome::Held);
            }
            largest = largest.min(answer.part_bytes);
        }
        file.rewind().map_err(|_| NotOpened::Unreadable)?;
        let mut offset = 0;
        let mut bytes = Vec::new();
        while offset < named.size {
            bytes.clear();
            let wanted = (named.size - offset).min(part.min(largest) as u64);
            let read = file.by_ref().take(wanted).read_to_end(&mut bytes);
            if read.map_err(|_| NotOpened::Unreadable)? as u64 != wanted {
                return Err(NotOpened::Changed.into());
            }
            let began = Instant::now();
            let answer = self.put(named, Some((offset, &bytes)), summary).await?;
            if answer.held {
                return Ok(Outcome::Sent(named.size));
            }
            offset += wanted;
            if answer.received != offset {
                return Err(other_shape().into());
            }
            largest = LARGEST_PART.min(answer.part_bytes);
            if began.elapsed() < QUICK {
                part = part.saturating_mul(2).min(LARGEST_PART);
            }
        }
        // Every byte is there and the copy is not in place.
        Err(other_shape().into())
    }

    /// One `home_put`, and the same one again after a wait while the backend is busy.
    async fn put(
        &self,
        named: &Named,
        part: Option<(u64, &[u8])>,
        summary: &mut UploadSummary,
    ) -> Result<Answer, Ended> {
        // A call that was refused for that has written nothing.
        for wait in BUSY_WAITS {
            match self.put_once(named, part, summary).await {
                Err(Ended::Busy(_)) => tokio::time::sleep(wait).await,
                done => return done,
            }
        }
        self.put_once(named, part, summary).await
    }

    /// One `home_put`, after the gate has let the file pass once more. The file can
    /// have become private since the last call, or have changed under the read.
    async fn put_once(
        &self,
        named: &Named,
        part: Option<(u64, &[u8])>,
        summary: &mut UploadSummary,
    ) -> Result<Answer, Ended> {
        self.gate.open(self.entry)??;
        let mut arguments = json!({
            "key": self.row.key, "sha256": named.sha256, "size": named.size,
            "mtime": named.mtime,
        });
        if let Some((offset, bytes)) = part {
            arguments["offset"] = json!(offset);
            arguments["data"] = Value::String(STANDARD.encode(bytes));
            summary.content_bytes_sent += bytes.len() as u64;
        }
        summary.sent.calls += 1;
        let answer = self.backend.put(arguments).await.map_err(ended)?;
        let answer = Answer::deserialize(&answer).ok();
        let answer = answer.filter(|answer| answer.part_bytes > 0);
        Ok(answer.ok_or_else(other_shape)?)
    }
}

fn other_shape() -> anyhow::Error {
    anyhow::anyhow!("the answer of home_put has another shape than this program reads")
}

/// The SHA-256 of a file as lowercase hex, or `None` when it does not hold this many
/// bytes.
pub(super) fn hash(
    file: &mut File,
    size: u64,
    stop: &dyn Fn() -> bool,
) -> io::Result<Option<String>> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; MIB / 4];
    let mut held = 0;
    loop {
        if stop() {
            return Ok(None);
        }
        let read = match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        held += read as u64;
        // It grows, perhaps without end.
        if held > size {
            return Ok(None);
        }
        hasher.update(&buffer[..read]);
    }
    let digest = hasher.finalize();
    let text = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    Ok((held == size).then_some(text))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::super::run::tests::{InMemory, map_with};
    use super::super::testing::{Locked, is_superuser, put};
    use super::super::walk::walk_for_tests;
    use super::*;

    fn settings(private: &[&str]) -> Settings {
        Settings {
            private: private.iter().map(|entry| entry.to_string()).collect(),
            ..Settings::default()
        }
    }

    /// Walk, map pass and upload, with the settings of the moment from `now`.
    async fn try_run(
        backend: &InMemory,
        root: &Path,
        now: &dyn Fn() -> anyhow::Result<Settings>,
    ) -> anyhow::Result<UploadSummary> {
        let start = Settings::default();
        let map = map_with(backend, root, &start).await;
        let walk = walk_for_tests(root, &start).unwrap();
        let (summary, told) = go(backend, root, &walk, now, map).await;
        told.map(|()| summary)
    }

    /// The upload alone, with what it did until it stopped.
    async fn go(
        backend: &InMemory,
        root: &Path,
        walk: &Walk,
        now: &dyn Fn() -> anyhow::Result<Settings>,
        map: Summary,
    ) -> (UploadSummary, anyhow::Result<()>) {
        let mut summary = UploadSummary::after(map);
        let told = upload(backend, root, walk, now, &mut summary).await;
        (summary, told)
    }

    async fn run(backend: &InMemory, root: &Path) -> UploadSummary {
        try_run(backend, root, &|| Ok(Settings::default()))
            .await
            .unwrap()
    }

    /// Maps the tree and puts these states on its files.
    async fn chosen(root: &Path, states: &[(&str, &str)]) -> InMemory {
        let backend = InMemory::new();
        map_with(&backend, root, &Settings::default()).await;
        for (path, state) in states {
            backend.set_upload(path, state);
        }
        backend
    }

    /// Bytes that differ from place to place, so a part in the wrong place shows.
    fn content(size: usize) -> Vec<u8> {
        (0..size).map(|at| (at / 251 + at % 251) as u8).collect()
    }

    fn data_of(call: &Value) -> Vec<u8> {
        STANDARD.decode(call["data"].as_str().unwrap()).unwrap()
    }

    fn refused(code: &str, message: &str) -> ToolError {
        ToolError {
            code: code.into(),
            message: message.into(),
        }
    }

    /// What the endpoint answers, as the two sides agreed on it.
    #[test]
    fn the_reply_fixtures_are_read() {
        let page: Value = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/chosen_reply.json"
        ))
        .unwrap();
        let rows: Vec<Chosen> = serde_json::from_value(page["rows"].clone()).unwrap();
        let states: Vec<State> = rows.iter().map(|row| row.upload).collect();
        assert_eq!(states, [State::NotTaken, State::Kept, State::Wanted]);
        assert!(rows[1].content_hash.is_some() && rows[2].content_hash.is_none());
        let answer: Answer = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/put_reply.json"
        ))
        .unwrap();
        assert!(answer.held);
        assert_eq!((answer.received, answer.part_bytes), (5, LARGEST_PART));
    }

    #[tokio::test]
    async fn only_wanted_files_are_opened() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["wanted", "kept", "not_taken", "not_listed"] {
            put(dir.path(), &format!("a/{name}.md"), name);
        }
        let states = [
            ("a/wanted.md", "wanted"),
            ("a/kept.md", "kept"),
            ("a/not_taken.md", "not_taken"),
        ];
        let backend = chosen(dir.path(), &states).await;
        let _locked = ["kept", "not_taken", "not_listed"]
            .map(|name| Locked::new(dir.path().join(format!("a/{name}.md"))));
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.chosen, summary.unreadable), (3, 0));
        assert_eq!((summary.kept_before, summary.not_taken), (1, 1));
        assert_eq!(
            summary.sent,
            Sent {
                files: 1,
                bytes: 6,
                calls: 1
            }
        );
        assert_eq!(summary.left(), 0);
        assert_eq!(backend.copy("a/wanted.md"), b"wanted");
    }

    /// The endpoint cannot make this program open a file that it names.
    #[tokio::test]
    async fn a_key_the_walk_did_not_see_is_never_opened() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "Diary/x.md", "a secret");
        put(dir.path(), "a/x.md", "text");
        // Mapped and chosen before it was private.
        let backend = chosen(dir.path(), &[("Diary/x.md", "wanted")]).await;
        let private = settings(&["Diary"]);
        let walk = walk_for_tests(dir.path(), &private).unwrap();
        let now = || Ok(settings(&["Diary"]));
        let (summary, told) = go(&backend, dir.path(), &walk, &now, Summary::default()).await;
        told.unwrap();
        assert_eq!((summary.chosen, summary.not_here), (1, 1));
        assert!(backend.puts.borrow().is_empty());
        assert!(summary.notes.is_empty());
        assert_eq!(summary.left(), 1);
    }

    #[tokio::test]
    async fn the_requests_match_the_put_fixture() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "caf\u{e9} projects/my notes.md", "hello");
        let path = "caf\u{e9} projects/my notes.md";
        let backend = chosen(dir.path(), &[(path, "wanted")]).await;
        run(&backend, dir.path()).await;
        let sent = backend.puts.borrow().clone();
        let mut call: Value = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/put_call.json"
        ))
        .unwrap();
        call["key"] = json!(backend.model.borrow().key(path));
        call["mtime"] = sent[0]["mtime"].clone();
        assert_eq!(sent, [call]);
    }

    #[tokio::test]
    async fn a_large_file_goes_in_parts_that_grow_to_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let whole = content(20 * MIB);
        std::fs::write(dir.path().join("large.md"), &whole).unwrap();
        let backend = chosen(dir.path(), &[("large.md", "wanted")]).await;
        let summary = run(&backend, dir.path()).await;
        let sent = backend.puts.borrow().clone();
        // The question comes first.
        assert!(sent[0].get("data").is_none() && sent[0].get("offset").is_none());
        let parts: Vec<Vec<u8>> = sent[1..].iter().map(data_of).collect();
        let sizes: Vec<usize> = parts.iter().map(|part| part.len() / MIB).collect();
        assert_eq!(sizes, [1, 2, 4, 8, 5]);
        assert!(parts.concat() == whole);
        assert!(backend.copy("large.md") == whole);
        assert_eq!(summary.sent.calls, 6);
        assert_eq!(summary.content_bytes_sent, whole.len() as u64);

        // An endpoint that takes less at a time is obeyed.
        let mut backend = chosen(dir.path(), &[("large.md", "wanted")]).await;
        backend.part_bytes = 3 * MIB;
        run(&backend, dir.path()).await;
        let largest = backend.puts.borrow()[1..]
            .iter()
            .map(|call| data_of(call).len())
            .max();
        assert_eq!(largest, Some(3 * MIB));
    }

    #[tokio::test]
    async fn a_held_file_sends_no_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let whole = content(2 * MIB);
        for name in ["first.md", "same.md"] {
            std::fs::write(dir.path().join(name), &whole).unwrap();
        }
        let backend = chosen(dir.path(), &[("first.md", "wanted")]).await;
        run(&backend, dir.path()).await;
        backend.puts.borrow_mut().clear();
        backend.set_upload("same.md", "wanted");
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.taken_without_bytes, summary.sent.files), (1, 0));
        assert_eq!(summary.content_bytes_sent, 0);
        assert_eq!(backend.puts.borrow().len(), 1);

        // Touched and not edited: small, and the row holds its hash.
        put(dir.path(), "small.md", "small");
        run(&backend, dir.path()).await;
        backend.set_upload("small.md", "wanted");
        run(&backend, dir.path()).await;
        backend.set_upload("small.md", "wanted");
        let summary = run(&backend, dir.path()).await;
        assert_eq!(
            (summary.taken_without_bytes, summary.content_bytes_sent),
            (1, 0)
        );
    }

    #[tokio::test]
    async fn a_small_new_file_is_one_call() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.md"), content(MIB)).unwrap();
        let backend = chosen(dir.path(), &[("a.md", "wanted")]).await;
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.sent.files, summary.sent.calls), (1, 1));
        assert_eq!(backend.puts.borrow()[0]["offset"], 0);
    }

    #[tokio::test]
    async fn an_empty_file_is_one_question() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "empty.md", "");
        let backend = chosen(dir.path(), &[("empty.md", "wanted")]).await;
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.taken_without_bytes, summary.sent.calls), (1, 1));
        assert!(backend.puts.borrow()[0].get("data").is_none());
        assert_eq!(backend.copy("empty.md"), b"");
    }

    #[tokio::test]
    async fn a_transport_error_starts_the_file_again_with_smaller_parts() {
        let dir = tempfile::tempdir().unwrap();
        let whole = content(3 * MIB);
        std::fs::write(dir.path().join("a.md"), &whole).unwrap();
        let backend = chosen(dir.path(), &[("a.md", "wanted")]).await;
        // The question passes, and so does the first part.
        backend
            .answers
            .borrow_mut()
            .extend([None, None, Some(refused(TRANSPORT, "cut off"))]);
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.sent.files, summary.left()), (1, 0));
        assert!(backend.copy("a.md") == whole);
        let sent = backend.puts.borrow().clone();
        let starts: Vec<usize> = sent
            .iter()
            .filter(|call| call["offset"] == 0)
            .map(|call| data_of(call).len())
            .collect();
        assert_eq!(starts, [MIB, MIB / 2]);
        assert!(summary.content_bytes_sent > whole.len() as u64);
    }

    #[tokio::test]
    async fn a_lost_connection_stops_the_run_and_a_file_that_cannot_pass_does_not() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "a");
        put(dir.path(), "b.md", "b");
        let backend = chosen(dir.path(), &[("a.md", "wanted"), ("b.md", "wanted")]).await;
        let lost = || Some(refused(TRANSPORT, "cut off"));
        backend.answers.borrow_mut().extend((0..4).map(|_| lost()));
        // Only this file does not get through: the endpoint answers a small call.
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.failed, summary.sent.files), (1, 1));
        assert_eq!(summary.left(), 1);
        assert!(matches!(&summary.notes[0].why, NotSent::Failed(why) if why.contains("4 times")));

        let backend = chosen(dir.path(), &[("a.md", "wanted"), ("b.md", "wanted")]).await;
        backend.answers.borrow_mut().extend((0..4).map(|_| lost()));
        let now = || {
            // From the first file on.
            backend.lists_fail.replace(true);
            Ok(Settings::default())
        };
        let error = try_run(&backend, dir.path(), &now).await.unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("4 times") && error.contains("cut off"),
            "{error}"
        );
        assert_eq!(backend.puts.borrow().len(), 4);
    }

    #[tokio::test]
    async fn out_of_order_starts_the_file_again_once() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "a");
        let out = || Some(refused("UPLOAD_REFUSED", "out_of_order: 5 bytes are there"));
        for (times, failed) in [(1, 0), (2, 1)] {
            let backend = chosen(dir.path(), &[("a.md", "wanted")]).await;
            backend
                .answers
                .borrow_mut()
                .extend((0..times).map(|_| out()));
            assert_eq!(run(&backend, dir.path()).await.failed, failed);
            assert_eq!(backend.puts.borrow().len(), 2);
        }
    }

    #[tokio::test]
    async fn a_file_that_grows_while_it_is_read_is_counted_as_changed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.md");
        std::fs::write(&path, content(3 * MIB)).unwrap();
        put(dir.path(), "b.md", "b");
        let backend = chosen(dir.path(), &[("a.md", "wanted"), ("b.md", "wanted")]).await;
        // After the first part of a.md, whichever of the two comes first.
        backend.on_put(move |call| {
            if call["offset"] == 0 && call["size"] == json!(3 * MIB) {
                use std::io::Write;
                let mut file = File::options().append(true).open(&path).unwrap();
                file.write_all(b"more").unwrap();
            }
        });
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.changed, summary.sent.files), (1, 1));
        assert_eq!(summary.notes.len(), 1);
        assert_eq!(
            (&*summary.notes[0].path, &summary.notes[0].why),
            ("a.md", &NotSent::Changed)
        );
        let last = backend.puts.borrow().clone();
        let parts = last.iter().filter(|call| call["size"] == json!(3 * MIB));
        assert_eq!(parts.count(), 2, "the question and one part");
        assert_eq!(summary.left(), 1);
    }

    #[tokio::test]
    async fn a_full_quota_stops_the_run_and_a_refused_file_does_not() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.md", "b.md"] {
            put(dir.path(), name, name);
        }
        let states = [("a.md", "wanted"), ("b.md", "wanted")];
        for (reason, changed, not_taken) in [
            ("changed", 1, 0),
            ("gone", 1, 0),
            ("not_mapped", 1, 0),
            ("not_chosen", 1, 0),
            ("hash_mismatch", 1, 0),
            ("too_large", 0, 1),
            ("not_taken", 0, 1),
        ] {
            let backend = chosen(dir.path(), &states).await;
            let error = refused("UPLOAD_REFUSED", &format!("{reason}: a text"));
            backend.answers.borrow_mut().push_back(Some(error));
            let summary = run(&backend, dir.path()).await;
            assert_eq!((summary.changed, summary.not_taken), (changed, not_taken));
            assert_eq!(summary.sent.files, 1, "{reason}");
        }
        // The backend's own trouble with one file.
        for (code, message) in [
            ("UPLOAD_REFUSED", "unavailable: a text"),
            ("UPLOAD_REFUSED", "new: a text"),
            ("INTERNAL", "request timed out"),
            ("INVALID_PARAMS", "a text"),
        ] {
            let backend = chosen(dir.path(), &states).await;
            backend
                .answers
                .borrow_mut()
                .push_back(Some(refused(code, message)));
            let summary = run(&backend, dir.path()).await;
            assert_eq!((summary.failed, summary.sent.files), (1, 1), "{message}");
            let why = NotSent::Failed(format!("{code}: {message}"));
            assert_eq!(summary.notes[0].why, why);
            assert_eq!(summary.left(), 1);
        }
        let stops = ["quota", "no_space", "off"]
            .map(|reason| refused("UPLOAD_REFUSED", &format!("{reason}: a text")));
        let others = [
            refused("ACCESS_DENIED", "changed: no"),
            refused("MCP_SHUTTING_DOWN", ""),
            refused(
                REFUSED,
                "database 'a' is not held for this client (held: b)",
            ),
            refused(RPC_ERROR, "tool not found"),
            refused("MCP_NO_AUTHORITY", ""),
        ];
        for error in stops.into_iter().chain(others) {
            let backend = chosen(dir.path(), &states).await;
            let text = format!("home_put: {error}");
            backend.answers.borrow_mut().push_back(Some(error));
            let now = || Ok(Settings::default());
            let told = try_run(&backend, dir.path(), &now).await.unwrap_err();
            assert_eq!(format!("{told:#}"), text);
            assert_eq!(backend.puts.borrow().len(), 1);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_busy_backend_is_asked_again_and_then_the_next_file_goes() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.md", "b.md"] {
            put(dir.path(), name, name);
        }
        let states = [("a.md", "wanted"), ("b.md", "wanted")];
        let busy = [
            refused("UPLOAD_REFUSED", "busy: a text"),
            refused("MCP_BUSY", "a text"),
            refused("CONFLICT", "a text"),
        ];
        for error in busy {
            let again = || {
                let (code, message) = (&error.code, &error.message);
                Some(refused(code, message))
            };
            for (times, sent, failed) in [(4, 2, 0), (5, 1, 1)] {
                let backend = chosen(dir.path(), &states).await;
                let answers = (0..times).map(|_| again());
                backend.answers.borrow_mut().extend(answers);
                let began = tokio::time::Instant::now();
                let summary = run(&backend, dir.path()).await;
                assert_eq!((summary.sent.files, summary.failed), (sent, failed));
                assert_eq!(began.elapsed().as_secs(), 37);
            }
        }

        // A database that stays away concerns every file.
        let backend = chosen(dir.path(), &states).await;
        let away = (0..5).map(|_| Some(refused("DATABASE_UNAVAILABLE", "a text")));
        backend.answers.borrow_mut().extend(away);
        let now = || Ok(Settings::default());
        assert!(try_run(&backend, dir.path(), &now).await.is_err());
        assert_eq!(backend.puts.borrow().len(), 5);
    }

    /// Each of a thousand files would be hashed and refused.
    #[tokio::test]
    async fn five_failed_files_in_a_row_stop_the_run_and_are_named() {
        let dir = tempfile::tempdir().unwrap();
        let names: Vec<String> = (0..8).map(|n| format!("{n}.md")).collect();
        for name in &names {
            put(dir.path(), name, name);
        }
        let states: Vec<_> = names.iter().map(|name| (name.as_str(), "wanted")).collect();
        let fails = || Some(refused("INTERNAL", "a text"));
        // One that goes well in between begins the count again.
        for (well, failed, sent, stopped) in [(4, 7, 1, false), (8, 5, 0, true)] {
            let backend = chosen(dir.path(), &states).await;
            let answers = (0..8).map(|n| fails().filter(|_| n != well));
            backend.answers.borrow_mut().extend(answers);
            let walk = walk_for_tests(dir.path(), &Settings::default()).unwrap();
            let now = || Ok(Settings::default());
            let (summary, told) = go(&backend, dir.path(), &walk, &now, Summary::default()).await;
            assert_eq!(told.is_err(), stopped);
            assert_eq!((summary.sent.files, summary.failed), (sent, failed));
            assert_eq!(summary.notes.len() as u64, failed);
        }
    }

    #[tokio::test]
    async fn a_file_over_the_limit_is_not_opened() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "large.md", "123456");
        put(dir.path(), "fits.md", "12345");
        let states = [("large.md", "wanted"), ("fits.md", "wanted")];
        let mut backend = chosen(dir.path(), &states).await;
        backend.max_file = Some(5);
        let _locked = Locked::new(dir.path().join("large.md"));
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.not_taken, summary.unreadable), (1, 0));
        assert_eq!((summary.sent.files, summary.left()), (1, 0));
    }

    /// The names at the end are held to the last settings, not to those of the
    /// moment at which a file was noted.
    #[tokio::test]
    async fn a_noted_file_whose_folder_became_private_is_not_named() {
        let dir = tempfile::tempdir().unwrap();
        let paths = ["Diary/x.md", "Letters/x.md", "Notes/x.md"];
        for path in paths {
            put(dir.path(), path, path);
        }
        let backend = chosen(dir.path(), &paths.map(|path| (path, "wanted"))).await;
        let keys = paths.map(|path| backend.model.borrow().key(path));
        let fails = || Some(refused("INTERNAL", "a text"));
        backend.answers.borrow_mut().extend((0..3).map(|_| fails()));
        // The keys are random, so any of the three can come first. The folder of that
        // one becomes private once its file has failed.
        let first = || {
            let sent = backend.puts.borrow();
            let call = sent.first()?;
            keys.iter().position(|key| call["key"] == *key)
        };
        let now = || {
            Ok(match first() {
                Some(at) => settings(&[paths[at].split('/').next().unwrap()]),
                None => Settings::default(),
            })
        };
        let summary = try_run(&backend, dir.path(), &now).await.unwrap();
        assert_eq!(summary.failed, 3);
        let named: Vec<&str> = summary.notes.iter().map(|note| &*note.path).collect();
        assert_eq!(named.len(), 2, "{named:?}");
        assert!(!named.contains(&paths[first().unwrap()]), "{named:?}");
    }

    #[tokio::test]
    async fn a_dry_run_opens_nothing_and_sends_nothing() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.md", "b.md", "gone.md"] {
            put(dir.path(), name, "12345");
        }
        let names = ["a.md", "b.md", "gone.md"].map(|name| (name, "wanted"));
        let backend = chosen(dir.path(), &names).await;
        std::fs::remove_file(dir.path().join("gone.md")).unwrap();
        let _locked = Locked::new(dir.path().join("a.md"));
        let batches = backend.applies.borrow().len();
        let walk = walk_for_tests(dir.path(), &Settings::default()).unwrap();
        let map = Summary {
            dry_run: true,
            ..Summary::default()
        };
        let now = || panic!("no file is opened, so nothing is asked");
        let (summary, told) = go(&backend, dir.path(), &walk, &now, map).await;
        told.unwrap();
        let would = WouldSend {
            files: 2,
            bytes: 10,
        };
        assert_eq!(summary.would_send, Some(would));
        assert_eq!((summary.not_here, summary.unreadable), (1, 0));
        assert!(backend.puts.borrow().is_empty());
        assert_eq!(backend.applies.borrow().len(), batches);
        assert_eq!(summary.left(), 0);
    }

    #[tokio::test]
    async fn a_second_run_sends_no_content() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x.md", "x");
        put(dir.path(), "a/y.md", "y");
        let states = [("a/x.md", "wanted"), ("a/y.md", "wanted")];
        let mut backend = chosen(dir.path(), &states).await;
        // Pages that hold no chosen file come first.
        backend.page_rows = 1;
        assert_eq!(run(&backend, dir.path()).await.sent.files, 2);
        backend.puts.borrow_mut().clear();
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.kept_before, summary.content_bytes_sent), (2, 0));
        assert!(backend.puts.borrow().is_empty());
    }

    #[tokio::test]
    async fn a_file_that_may_not_be_read_is_counted_and_the_run_goes_on() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "a");
        put(dir.path(), "b.md", "b");
        let backend = chosen(dir.path(), &[("a.md", "wanted"), ("b.md", "wanted")]).await;
        let _locked = Locked::new(dir.path().join("a.md"));
        let summary = run(&backend, dir.path()).await;
        assert_eq!((summary.unreadable, summary.sent.files), (1, 1));
        assert_eq!(summary.left(), 1);
    }

    /// The owner's rule: the settings count at the moment a file is read, and not
    /// only when it was chosen or walked.
    #[tokio::test]
    async fn a_folder_that_became_private_after_the_walk_is_not_sent() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "Diary/x.md", "a secret");
        put(dir.path(), "a/x.md", "text");
        let states = [("Diary/x.md", "wanted"), ("a/x.md", "wanted")];
        let backend = chosen(dir.path(), &states).await;
        let now = || Ok(settings(&["Diary"]));
        let summary = try_run(&backend, dir.path(), &now).await.unwrap();
        assert_eq!((summary.withheld, summary.sent.files), (1, 1));
        assert_eq!(summary.left(), 1);
        // Neither its hash nor its name went anywhere.
        let key = backend.model.borrow().key("Diary/x.md");
        assert!(backend.puts.borrow().iter().all(|call| call["key"] != *key));
        assert!(summary.notes.is_empty());
    }

    #[tokio::test]
    async fn a_folder_that_becomes_private_between_two_parts_stops_the_file() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "Diary/x", "");
        std::fs::write(dir.path().join("Diary/x.md"), content(3 * MIB)).unwrap();
        let backend = chosen(dir.path(), &[("Diary/x.md", "wanted")]).await;
        let private = Rc::new(RefCell::new(false));
        let turn = private.clone();
        backend.on_put(move |call| {
            if call.get("data").is_some() {
                *turn.borrow_mut() = true;
            }
        });
        let now = || {
            Ok(match *private.borrow() {
                true => settings(&["Diary"]),
                false => Settings::default(),
            })
        };
        let summary = try_run(&backend, dir.path(), &now).await.unwrap();
        assert_eq!((summary.withheld, summary.sent.files), (1, 0));
        assert_eq!(backend.puts.borrow().len(), 2, "the question and one part");
    }

    #[tokio::test]
    async fn settings_in_doubt_stop_the_run() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "a");
        let backend = chosen(dir.path(), &[("a.md", "wanted")]).await;
        let now = || anyhow::bail!("line 2 is in doubt");
        let error = try_run(&backend, dir.path(), &now).await.unwrap_err();
        assert!(format!("{error:#}").contains("line 2 is in doubt"));
        // An entry that names no folder.
        let now = || Ok(settings(&["Dairy"]));
        assert!(try_run(&backend, dir.path(), &now).await.is_err());
        assert!(backend.puts.borrow().is_empty());
    }

    #[test]
    fn a_large_file_is_left_in_the_middle_when_the_hashing_is_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big");
        std::fs::write(&path, vec![0; 3 * MIB]).unwrap();
        let mut file = File::open(&path).unwrap();
        let asked = std::cell::Cell::new(0);
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > 2
        };
        let told = hash(&mut file, 3 * MIB as u64, &stop).unwrap();
        assert_eq!(told, None);
        assert!(std::io::Seek::stream_position(&mut file).unwrap() < MIB as u64);
    }
}

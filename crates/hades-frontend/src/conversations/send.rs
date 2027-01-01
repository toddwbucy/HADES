//! One run of the reader (g16): compare the sessions with what is known here, take out
//! what must go, and then send what is new.
//!
//! The order is a promise: whatever became private leaves the database before the first
//! text of this run is sent. One session, one removal or one part that fails keeps no
//! other from its turn, and the run then ends with an error.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use serde::Serialize;
use serde_json::{Value, json};

use super::clean::{Cleaner, Finds};
use super::parts::{Part, conversation_key, parts_of};
use super::record::{Message, Session, open_session, read_session};
use super::state::{Known, KnownPart, Mark, State, StateFile};
use crate::map::settings::Settings;
use crate::map::wire::{ROOT_KEY, RowKind, Stored};
use crate::mcp_client::{McpClient, TRANSPORT, ToolError};

/// The waits before each new try of a call that met a busy backend.
const BUSY_WAITS: [Duration; 5] = [
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(5),
    Duration::from_secs(10),
    Duration::from_secs(20),
];

/// How many parts of one conversation may fail in a row before the run goes on to the
/// next one. The next run tries them again.
const MAX_FAILED_PARTS: u32 = 3;

/// How many conversations may fail in a row before the run stops. A cause that lies in
/// one part does not come so often.
const MAX_FAILED_TALKS: u32 = 5;

/// The most parts that one call names.
const NAMED_PARTS: usize = 1_000;

/// The code of a `conversation_put` for a conversation that the database marks as forgotten.
const FORGOTTEN: &str = "CONVERSATION_FORGOTTEN";

/// The code of a call that an older backend cannot read.
const OLD_BACKEND: &str = "BACKEND_OLD";

/// A backend from before the marks refuses the field `mark`, as a fault of the protocol.
/// That would end the run before the removals that the settings ask for. So it is one
/// failed call, which says what to do.
fn older_backend(error: ToolError) -> ToolError {
    if error.code != crate::mcp_client::RPC_ERROR || !error.message.contains("unknown field `mark`")
    {
        return error;
    }
    ToolError {
        code: OLD_BACKEND.into(),
        message: "the backend is older than this program and keeps no mark of a forgotten \
                  conversation. Update the backend and run this again"
            .into(),
    }
}

/// What the person is told when a forgotten conversation left no mark.
pub(crate) const NO_MARK: &str = "The database keeps no mark of it, because it has no collection \
    for that. Apply config/schemas/home.yaml on the backend host, and then run \
    `conversations --recheck`.";

/// Whether a call was refused because the conversation is marked as forgotten.
fn is_refused(why: &Ended) -> bool {
    matches!(why, Ended::Failed(error) if error.code == FORGOTTEN)
}

/// The calls that a run makes.
pub(crate) trait TalkBackend {
    /// The arguments of one `conversation_put`.
    async fn put(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The arguments of one `conversation_forget`.
    async fn forget(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The whole stored map of the home folder.
    async fn map(&self) -> anyhow::Result<Stored>;
}

impl TalkBackend for McpClient {
    async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("conversation_put", arguments).await
    }

    async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("conversation_forget", arguments)
            .await
            .map_err(older_backend)
    }

    async fn map(&self) -> anyhow::Result<Stored> {
        crate::map::read_whole_map(self).await
    }
}

/// What a run did, in numbers. It is the command's output on stdout, and holds no name.
#[derive(Debug, Default, PartialEq, Serialize)]
pub(crate) struct Summary {
    pub(crate) dry_run: bool,
    /// The session files that are there.
    pub(crate) sessions: u64,
    /// Of these, the ones that the settings keep on this computer, or kept once.
    pub(crate) withheld: u64,
    /// Of these, the ones that the person took out before, and what repeats them.
    pub(crate) forgotten: u64,
    /// Of these, the ones that could not be read.
    pub(crate) refused: u64,
    /// Folders of sessions that could not be looked into.
    pub(crate) unread_folders: u64,
    /// Messages that differ from the ones out of which something was taken.
    pub(crate) withheld_messages: u64,
    /// Records that this version does not know, and left out.
    pub(crate) unknown_records: u64,
    pub(crate) unchanged_parts: u64,
    /// Of a dry run: what a run would send.
    pub(crate) sent: Sent,
    /// Parts that the database held already, as an answer said.
    pub(crate) held_parts: u64,
    /// Parts in the database that are not made any more and that this computer has no
    /// record of. They stay.
    pub(crate) unchecked_parts: u64,
    pub(crate) removed_parts: u64,
    /// Links of the person or an agent that ended at a removed part.
    pub(crate) links_to_removed: u64,
    /// What was taken out of the parts that are counted in `sent`.
    pub(crate) taken_out: TakenOut,
    pub(crate) failed: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub(crate) struct Sent {
    pub(crate) conversations: u64,
    pub(crate) parts: u64,
    /// Of the parts as JSON.
    pub(crate) bytes: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub(crate) struct TakenOut {
    pub(crate) named_secrets: u64,
    pub(crate) known_shapes: u64,
    pub(crate) random_strings: u64,
    pub(crate) private_paths: u64,
}

impl TakenOut {
    fn add(&mut self, finds: &Finds) {
        self.named_secrets += finds.named;
        self.known_shapes += finds.shapes;
        self.random_strings += finds.random;
        self.private_paths += finds.private_paths;
    }

    fn told(&self) -> String {
        format!(
            "taken out: {} named secrets, {} of a known shape, {} random strings, {} private paths",
            self.named_secrets, self.known_shapes, self.random_strings, self.private_paths
        )
    }
}

impl Summary {
    /// What the person has to know at the end, or nothing.
    pub(crate) fn whole(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.refused + self.unread_folders + self.failed == 0,
            "the run finished. {} sessions and {} folders could not be read, and {} calls failed",
            self.refused,
            self.unread_folders,
            self.failed
        );
        Ok(())
    }
}

/// What the person asked for.
#[derive(Default)]
pub(crate) struct Asked {
    pub(crate) dry_run: bool,
    /// The key of a conversation that was held back or taken out, and is to come back.
    pub(crate) again: Option<String>,
}

/// Where a run reads.
pub(crate) struct Place<'a> {
    /// The home folder.
    pub(crate) root: &'a Path,
    /// The folder of the sessions.
    pub(crate) sessions: &'a Path,
    pub(crate) settings: &'a Settings,
    /// The settings as they are at this moment.
    pub(crate) now: &'a dyn Fn() -> anyhow::Result<Settings>,
}

/// The sessions that are on the disk.
#[derive(Default)]
pub(crate) struct Found {
    /// By the time of the first message, and then by id.
    pub(crate) sessions: Vec<Session>,
    /// The id and the reason.
    pub(crate) refused: Vec<(String, String)>,
    pub(crate) unread_folders: u64,
}

/// The session files: `<folder>/<uuid>.jsonl`, and nothing deeper. The step by step
/// records of helper agents are deeper. No link is followed.
pub(crate) fn session_files(folder: &Path) -> anyhow::Result<(Vec<(String, PathBuf)>, u64)> {
    let list = std::fs::read_dir(folder)
        .with_context(|| format!("the folder of the sessions, {}", folder.display()))?;
    let mut files = Vec::new();
    let mut unread = 0;
    for project in list {
        let Ok((project, kind)) = project.and_then(|one| Ok((one.path(), one.file_type()?))) else {
            unread += 1;
            continue;
        };
        if !kind.is_dir() {
            unread += u64::from(kind.is_symlink());
            continue;
        }
        let Ok(list) = std::fs::read_dir(&project) else {
            unread += 1;
            continue;
        };
        for file in list {
            let Ok(file) = file else {
                unread += 1;
                continue;
            };
            let name = file.file_name();
            let id = name.to_str().and_then(|name| name.strip_suffix(".jsonl"));
            if let Some(id) = id.filter(|id| is_session_id(id)) {
                files.push((id.to_owned(), file.path()));
            }
        }
    }
    files.sort();
    Ok((files, unread))
}

/// Whether this is a uuid as Claude Code writes it.
pub(crate) fn is_session_id(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(at, byte)| match at {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => matches!(byte, b'0'..=b'9' | b'a'..=b'f'),
        })
}

pub(crate) fn read_sessions(folder: &Path) -> anyhow::Result<Found> {
    let (files, unread_folders) = session_files(folder)?;
    let mut found = Found {
        unread_folders,
        ..Found::default()
    };
    let mut read: BTreeMap<String, Session> = BTreeMap::new();
    for (id, path) in files {
        match open_session(&path).and_then(|file| read_session(file, &id)) {
            Ok(mut session) => match read.get_mut(&id) {
                None => {
                    read.insert(id, session);
                }
                // The same session under two folders. The longer one is taken, and the
                // folders of both count.
                Some(other) => {
                    if session.bytes_read > other.bytes_read {
                        std::mem::swap(other, &mut session);
                    }
                    other.cwds.append(&mut session.cwds);
                }
            },
            Err(why) => found.refused.push((id, why.to_string())),
        }
    }
    found.sessions = read.into_values().collect();
    let first = |session: &Session| session.messages.first().map(|message| message.at.clone());
    found
        .sessions
        .sort_by_cached_key(|session| (first(session), session.id.clone()));
    Ok(found)
}

/// Whether the settings keep a conversation of these folders on this computer. One
/// private folder among them is enough.
fn is_kept_back(cwds: &BTreeSet<String>, clean: &Cleaner) -> bool {
    cwds.iter().any(|cwd| clean.is_withheld(Path::new(cwd)))
}

/// Whether a session goes on from another one: it holds the last message of that one, and
/// nothing up to there was its own before. One that holds less of it is a branch.
fn goes_on_from(
    session: &Session,
    known: Option<&Known>,
    is_last: impl Fn(&String) -> bool,
) -> bool {
    let mut uuids = session.messages.iter().map(|message| &message.uuid);
    let Some(at) = uuids.position(is_last) else {
        return false;
    };
    let mut until = session.messages.iter().take(at + 1);
    !known.is_some_and(|known| until.any(|message| known.uuids.contains(&message.uuid)))
}

/// What becomes of each session, and the parts of those that may be sent.
#[derive(Default)]
pub(crate) struct Built<'a> {
    pub(crate) talks: Vec<(&'a Session, Vec<Part>)>,
    /// The keys of what the settings or the person keep here, or kept once.
    withheld: BTreeSet<String>,
    forgotten: BTreeSet<String>,
    /// The ids of sessions that go on from a forgotten one, and were not forgotten yet.
    repeating: Vec<String>,
    /// The ids of sessions whose file lost messages that the database holds.
    shorter: Vec<String>,
    withheld_messages: u64,
    /// By their keys: the sessions that may be sent, and the ones that may not.
    open: Vec<(String, &'a Session)>,
    back: Vec<(String, &'a Session)>,
}

/// Which sessions may be sent. No part is made yet.
pub(crate) fn sort_out<'a>(sessions: &'a [Session], state: &State, clean: &Cleaner) -> Built<'a> {
    let mut built = Built::default();
    let mut last_ones: HashSet<&String> = HashSet::new();
    for (key, known) in &state.conversations {
        if known.mark == Mark::Forgotten {
            built.forgotten.insert(key.clone());
            // Not when another conversation had it first.
            last_ones.extend(known.uuids.get(&known.last));
        } else if known.mark == Mark::Withheld || is_kept_back(&known.cwd, clean) {
            built.withheld.insert(key.clone());
        }
    }
    for session in sessions {
        let key = conversation_key(&session.id);
        let known = state.conversations.get(&key);
        let asked_for = known.is_some_and(|known| known.mark == Mark::Again);
        if !built.forgotten.contains(&key) {
            if !asked_for && goes_on_from(session, known, |uuid| last_ones.contains(uuid)) {
                built.repeating.push(session.id.clone());
                built.withheld.remove(&key);
                built.forgotten.insert(key.clone());
            } else if is_kept_back(&session.cwds, clean) {
                built.withheld.insert(key.clone());
            }
        }
        if built.keeps(&key) {
            built.back.push((key, session));
        } else if known.is_some_and(|known| {
            let there: HashSet<&String> = session.messages.iter().map(|m| &m.uuid).collect();
            !known.parts.is_empty() && !known.uuids.iter().all(|uuid| there.contains(uuid))
        }) {
            // Parts made of what is left would replace the ones that hold more. As when
            // the file is gone, what is stored stays.
            built.shorter.push(session.id.clone());
        } else {
            built.open.push((key, session));
        }
    }
    built
}

/// The files of the map, by their place.
#[derive(Default)]
pub(crate) struct MapFiles {
    roots: Vec<PathBuf>,
    /// The present rows: the key of the folder and the name.
    places: HashMap<(String, String), (String, RowKind)>,
    /// Every row, also a gone one.
    keys: BTreeSet<String>,
}

impl MapFiles {
    pub(crate) fn new(root: &Path, stored: Stored) -> Self {
        let mut files = Self::default();
        files.roots.push(root.into());
        files.roots.extend(root.canonicalize());
        for row in stored.rows {
            files.keys.insert(row.key.clone());
            if row.present {
                files
                    .places
                    .insert((row.parent, row.name), (row.key, row.kind));
            }
        }
        files
    }

    fn parts_of(
        &self,
        session: &Session,
        left_out: &dyn Fn(&str) -> bool,
        clean: &Cleaner,
        known: Option<&Known>,
    ) -> Vec<Part> {
        let key_of = |message: &Message, path: &Path| self.key_of(message, path, known);
        parts_of(session, left_out, clean, known, &key_of)
    }

    /// The key of the file that a message names. A message that is in the database keeps
    /// the file it was linked to, also when that was renamed since, as long as the map
    /// holds it. Another one takes the file that is at the place now. When there is none,
    /// the map can be older than the talk, and a later run finds it.
    fn key_of(&self, message: &Message, path: &Path, known: Option<&Known>) -> Option<String> {
        let before = || {
            let files = known?.files.get(path.to_str()?)?;
            let (_, key) = files.range(..=message.at.clone()).next_back()?;
            self.keys.contains(key).then(|| key.clone())
        };
        let is_known = known.is_some_and(|known| known.uuids.contains(&message.uuid));
        is_known.then(before).flatten().or_else(|| self.at(path))
    }

    /// The key of the file at this place.
    fn at(&self, path: &Path) -> Option<String> {
        let below = self
            .roots
            .iter()
            .find_map(|root| path.strip_prefix(root).ok())?;
        let mut at = (ROOT_KEY, RowKind::Folder);
        for part in below.components() {
            let std::path::Component::Normal(name) = part else {
                return None;
            };
            let place = (at.0.to_owned(), name.to_str()?.to_owned());
            let (key, kind) = self.places.get(&place)?;
            at = (key, *kind);
        }
        (at.1 == RowKind::File).then(|| at.0.to_owned())
    }
}

/// How one call ended that gave no answer.
enum Ended {
    /// For this call alone.
    Failed(ToolError),
    /// Every other call would end so too.
    Run(ToolError),
}

fn ended(error: ToolError) -> Ended {
    match error.code.as_str() {
        "ACCESS_DENIED"
        | crate::mcp_client::REFUSED
        | crate::mcp_client::RPC_ERROR
        | "MCP_NO_AUTHORITY"
        | "MCP_SHUTTING_DOWN"
        | "PROXY_REFUSED"
        // Also after the waits.
        | "DATABASE_UNAVAILABLE"
        // The collections are not there.
        | "NOT_FOUND" => Ended::Run(error),
        _ => Ended::Failed(error),
    }
}

/// One call, tried again as long as the backend is busy. Each of them can be made twice.
async fn patiently<T>(call: impl AsyncFn() -> Result<T, ToolError>) -> Result<T, Ended> {
    // `CONFLICT`: another call held a lock or wrote the same rows.
    let busy = |error: &ToolError| {
        matches!(
            error.code.as_str(),
            "MCP_BUSY" | "CONFLICT" | "DATABASE_UNAVAILABLE"
        )
    };
    for wait in BUSY_WAITS {
        match call().await {
            Err(error) if busy(&error) => tokio::time::sleep(wait).await,
            done => return done.map_err(ended),
        }
    }
    call().await.map_err(ended)
}

/// One call that changes nothing. It is quick, so no answer twice means that there is no
/// connection.
async fn question(call: impl AsyncFn() -> Result<Value, ToolError>) -> Result<Value, Ended> {
    let is_lost = |why: &Ended| matches!(why, Ended::Failed(error) if error.code == TRANSPORT);
    match patiently(&call).await {
        Err(why) if is_lost(&why) => patiently(&call).await.map_err(|why| match why {
            Ended::Failed(error) if error.code == TRANSPORT => Ended::Run(error),
            other => other,
        }),
        done => done,
    }
}

/// One run on its way.
pub(crate) struct Run<'a, B> {
    pub(crate) backend: &'a B,
    pub(crate) place: Place<'a>,
    pub(crate) state: &'a mut State,
    /// `None` in a dry run.
    pub(crate) file: Option<&'a StateFile>,
    pub(crate) summary: &'a mut Summary,
    /// A line for the person.
    pub(crate) tell: &'a dyn Fn(&str),
}

impl<B: TalkBackend> Run<'_, B> {
    pub(crate) async fn all(mut self, asked: &Asked) -> anyhow::Result<()> {
        self.summary.dry_run = asked.dry_run;
        let clean = Cleaner::new(self.place.root, self.place.settings)?;
        let found = read_sessions(self.place.sessions)?;
        self.told_of(&found);
        if let Some(key) = &asked.again {
            self.release(key, &found, &clean, asked.dry_run).await?;
        }
        let mut built = sort_out(&found.sessions, self.state, &clean);
        self.told_of_kept(&found, &built, &clean);
        self.mark_kept(&built);
        // What must go and is known already waits for no question. A run that is killed or
        // ends goes on with these marks.
        let mut failed = BTreeSet::new();
        let private = private_ones(self.state, &built, &clean);
        self.save_and_take_out(&mut failed, &private).await?;
        let map = async || self.backend.map().await.map_err(without_context);
        let (files, no_map) = match patiently(map).await {
            Ok(stored) => (MapFiles::new(self.place.root, stored), None),
            Err(Ended::Failed(error) | Ended::Run(error)) => (MapFiles::default(), Some(error)),
        };
        let asked_for = match no_map {
            None => match self.look(&built, asked.again.as_deref()).await {
                Ok((mut stored, marked)) => {
                    let mut learned = Ok(());
                    // Before the first question about a part, which claims messages.
                    if !marked.is_empty() {
                        learned = self
                            .learn(&marked, &stored, &found, &built, &clean, &files)
                            .await;
                        stored.retain(|key, _| !marked.contains(key));
                        let before = std::mem::take(&mut built.repeating);
                        built = sort_out(&found.sessions, self.state, &clean);
                        self.mark_kept(&built);
                        self.count_kept(&found, &built);
                        for id in built.repeating.iter().filter(|id| !before.contains(id)) {
                            self.tell_of_repeating(id);
                        }
                    }
                    match learned {
                        Ok(()) => {
                            let first = self.first_ones(&built, &stored, &clean, &files).await;
                            first.map(|first| (stored, first))
                        }
                        Err(error) => Err(error),
                    }
                }
                Err(error) => Err(error),
            },
            Some(_) => Ok(Default::default()),
        };
        let (stored, first) = match asked_for {
            Ok(found) => found,
            Err(error) => {
                self.mark_folders(&clean);
                let private = private_ones(self.state, &built, &clean);
                self.save_and_take_out(&mut failed, &private).await?;
                return Err(error);
            }
        };
        built.make_parts(self.state, &clean, &files, &first);
        self.summary.withheld_messages = built.withheld_messages;
        if built.withheld_messages > 0 {
            (self.tell)(&format!(
                "{} messages are left out: something was taken out of them before, and their text \
                 is another one now",
                built.withheld_messages
            ));
        }
        self.mark_folders(&clean);
        self.mark_parts(&built);
        let unknown = stored.values().filter(|names| !names.is_empty()).count();
        let swept = self.sweep(&built, stored).await;
        let private = private_ones(self.state, &built, &clean);
        self.save_and_take_out(&mut failed, &private).await?;
        swept?;
        // What needs no map is done by now.
        if let Some(error) = no_map {
            return Err(anyhow::Error::new(error).context("the map of the home folder"));
        }
        if asked.dry_run {
            if unknown > 0 {
                (self.tell)(&format!(
                    "The database holds parts of {unknown} conversations that this computer has \
                     no record of, so parts that are there already are counted too."
                ));
            }
            return self.would_do(&built).await;
        }
        self.send(&built, &files).await
    }

    /// The person asks by its name for what was held back of a conversation. A mark in
    /// the database is lifted first, also one that this computer knows nothing of.
    async fn release(
        &mut self,
        key: &str,
        found: &Found,
        clean: &Cleaner,
        dry_run: bool,
    ) -> anyhow::Result<()> {
        let reply = self.held(key).await.map_err(as_error)?;
        let marked = reply["forgotten"] == true;
        let known = self.state.conversations.get(key);
        let is_held = known.is_some_and(|known| {
            matches!(known.mark, Mark::Withheld | Mark::Forgotten) || !known.cuts.is_empty()
        });
        anyhow::ensure!(
            is_held || marked,
            "nothing of this conversation was held back or taken out"
        );
        let is_it = |session: &&Session| conversation_key(&session.id) == key;
        let session = found.sessions.iter().find(is_it);
        let session =
            session.context("the session file of this conversation is gone or cannot be read")?;
        anyhow::ensure!(
            !is_kept_back(&session.cwds, clean)
                && !known.is_some_and(|known| is_kept_back(&known.cwd, clean)),
            "the settings of now keep this conversation on this computer"
        );
        if marked && !dry_run {
            let call = json!({"conversation": key, "mark": "lift", "dry_run": false});
            let lift = async || self.backend.forget(call.clone()).await;
            patiently(lift).await.map_err(as_error)?;
        }
        let known = self.state.known(key);
        // The database holds nothing of one that it marks.
        if marked {
            known.is_away();
        }
        let is_away = matches!(known.mark, Mark::Withheld | Mark::Forgotten);
        if is_away && !known.away {
            // No answer says whether the removal went through.
            known.doubt();
        }
        known.session.clone_from(&session.id);
        known.mark = Mark::Again;
        known.away = false;
        known.cuts.clear();
        self.save()
    }

    /// Note that the database marks this conversation as forgotten.
    fn keep_out(&mut self, key: &str, session: Option<&Session>) {
        let known = self.state.known(key);
        known.mark = Mark::Forgotten;
        known.is_away();
        if let Some(session) = session {
            known.session.clone_from(&session.id);
            known.cwd.extend(session.cwds.iter().cloned());
            known.last = last_of(session);
        }
        let name = known.named(key).to_owned();
        (self.tell)(&format!(
            "Kept out: {name}: the database says that it was forgotten. \
             `conversations --again {name}` asks for it again"
        ));
    }

    /// The same, where a call about one of its parts was refused.
    fn refused(&mut self, session: &Session) {
        let key = conversation_key(&session.id);
        self.keep_out(&key, Some(session));
        claim(self.state, &[(key, session)]);
        self.summary.forgotten += 1;
    }

    /// Take over the marks that the database told of, and note whose the messages are
    /// that a marked conversation shares with others, as [`forget`] does: a stored one
    /// that does not go on from it keeps them. Here the database has to show that it
    /// holds them, because a branch that was sent after the forget left them out.
    async fn learn(
        &mut self,
        marked: &BTreeSet<String>,
        stored: &BTreeMap<String, Vec<String>>,
        found: &Found,
        built: &Built<'_>,
        clean: &Cleaner,
        files: &MapFiles,
    ) -> anyhow::Result<()> {
        let mut taken: Vec<(String, &Session)> = Vec::new();
        for key in marked {
            let is_it = |session: &&Session| conversation_key(&session.id) == *key;
            let session = found.sessions.iter().find(is_it);
            self.keep_out(key, session);
            taken.extend(session.map(|session| (key.clone(), session)));
            // Parts beside a mark, which a restore by hand can leave, are removed.
            if stored.get(key).is_some_and(|names| !names.is_empty()) {
                self.state.known(key).away = false;
            }
        }
        let uuids = taken.iter().flat_map(|(_, session)| &session.messages);
        let uuids: HashSet<&String> = uuids.map(|message| &message.uuid).collect();
        for (key, session) in &built.open {
            let is_stored = stored.get(key).is_some_and(|names| !names.is_empty());
            if marked.contains(key) || !is_stored || !shares(session, &uuids) {
                continue;
            }
            let known = self.state.conversations.get(key);
            let goes_on = taken.iter().any(|(_, marked)| {
                let last = last_of(marked);
                goes_on_from(session, known, |uuid| *uuid == last)
            });
            if goes_on {
                continue;
            }
            // Part by part: one that is not stored shows nothing of its messages.
            for part in &files.parts_of(session, &|_| false, clean, known) {
                if !part.uuids.iter().any(|uuid| uuids.contains(uuid)) {
                    continue;
                }
                match self.is_stored(part).await {
                    Ok(true) => claim_messages(self.state, &[(key.clone(), part.uuids.clone())]),
                    Ok(false) => {}
                    Err(why) if is_refused(&why) => {
                        self.refused(session);
                        break;
                    }
                    Err(why) => {
                        self.failed(why, &session.id)?;
                        break;
                    }
                }
            }
        }
        claim(self.state, &taken);
        Ok(())
    }

    /// How many of the sessions that are here stay here.
    fn count_kept(&mut self, found: &Found, built: &Built) {
        let here = |keys: &BTreeSet<String>| {
            let here = |session: &&Session| keys.contains(&conversation_key(&session.id));
            found.sessions.iter().filter(here).count() as u64
        };
        self.summary.withheld = here(&built.withheld);
        self.summary.forgotten = here(&built.forgotten);
    }

    fn tell_of_repeating(&self, id: &str) {
        (self.tell)(&format!(
            "Kept out: {id}: it goes on from a conversation that was taken out. \
             `conversations --again {id}` sends the rest of it"
        ));
    }

    fn told_of_kept(&mut self, found: &Found, built: &Built, clean: &Cleaner) {
        self.count_kept(found, built);
        self.summary.refused += built.shorter.len() as u64;
        for id in &built.shorter {
            (self.tell)(&format!(
                "Not read: {id}: its file no longer holds messages that the database holds or can hold. What \
                 is stored stays as it is"
            ));
        }
        for id in &built.repeating {
            self.tell_of_repeating(id);
        }
        let still = built.back.iter().filter(|(key, session)| {
            let known = self.state.conversations.get(key);
            let cwds = known.map(|known| &known.cwd);
            built.withheld(key)
                && !is_kept_back(&session.cwds, clean)
                && !cwds.is_some_and(|cwds| is_kept_back(cwds, clean))
        });
        let still = still.count();
        if still > 0 {
            (self.tell)(&format!(
                "{still} conversations stay on this computer, because the settings held them back \
                 before. `conversations --again <id>` sends one"
            ));
        }
    }

    fn told_of(&mut self, found: &Found) {
        self.summary.sessions = (found.sessions.len() + found.refused.len()) as u64;
        self.summary.refused = found.refused.len() as u64;
        self.summary.unread_folders = found.unread_folders;
        for (id, why) in &found.refused {
            (self.tell)(&format!("Not read: {id}: {why}"));
        }
        let mut unknown: BTreeMap<&str, u64> = BTreeMap::new();
        for session in &found.sessions {
            for (kind, count) in &session.unknown {
                *unknown.entry(kind).or_default() += count;
            }
        }
        self.summary.unknown_records = unknown.values().sum();
        for (kind, count) in unknown {
            (self.tell)(&format!(
                "Left out, because it is not known: {count} of {kind}"
            ));
        }
    }

    fn save(&self) -> anyhow::Result<()> {
        self.file.map_or(Ok(()), |file| file.write(self.state))
    }

    /// Note what is held back.
    fn mark_kept(&mut self, built: &Built) {
        claim(self.state, &built.first_owners(self.state));
        for (key, session) in &built.back {
            let known = self.state.known(key);
            if known.last.is_empty() {
                known.last = last_of(session);
            }
        }
        let marks = [
            (&built.withheld, Mark::Withheld),
            (&built.forgotten, Mark::Forgotten),
        ];
        for (keys, mark) in marks {
            for key in keys {
                self.state.known(key).mark = mark;
            }
        }
    }

    /// Mark the stored parts that name a folder which is private now.
    fn mark_folders(&mut self, clean: &Cleaner) {
        for known in self.state.conversations.values_mut() {
            for part in known.parts.values_mut() {
                part.goes |= part.folders.iter().any(|text| clean.names_private(text));
            }
        }
    }

    /// Mark the stored parts that are not made any more, or that can hold what the
    /// settings take out since. Without the map each link is missing, so there a part can
    /// go that differs by its links alone. The next run sends it again.
    fn mark_parts(&mut self, built: &Built) {
        for (session, parts) in &built.talks {
            let key = conversation_key(&session.id);
            if !self.state.conversations.contains_key(&key)
                && parts.iter().all(|part| part.cuts.is_empty())
            {
                continue;
            }
            let known = self.state.known(&key);
            known.session.clone_from(&session.id);
            // Also when nothing new is sent of it: a folder that it went to since can
            // become private when the file is gone.
            known.cwd.extend(session.cwds.iter().cloned());
            known.last = last_of(session);
            known
                .cuts
                .extend(parts.iter().flat_map(|part| part.cuts.clone()));
            let made: BTreeMap<&str, &Part> =
                parts.iter().map(|part| (&*part.part, part)).collect();
            // A text that shrinks moves what is behind it into earlier parts. So of what
            // was stored, each changed part from the first new cut on can hold it.
            let cut_from = |letter: &str| {
                let of_letter = |part: &&Part| part.newly_cut && part.part.starts_with(letter);
                parts.iter().find(of_letter).map(|part| &*part.part)
            };
            let cut_from = [cut_from("t"), cut_from("h")];
            for (name, held) in &mut known.parts {
                match made.get(name.as_str()) {
                    // Made anew by the settings of now, and the same as what is stored.
                    Some(part) if part.sha256 == held.sha256 => held.goes = false,
                    Some(_) => {
                        let mut from = cut_from.iter().flatten();
                        held.goes |=
                            from.any(|from| name.get(..1) == from.get(..1) && **from <= **name);
                    }
                    None => held.goes = true,
                }
            }
        }
    }

    /// What the database holds of each conversation that it was not asked about, because
    /// the record on this computer is new, was lost, or is in doubt. And which of them had
    /// the messages first that they share.
    async fn look(
        &mut self,
        built: &Built<'_>,
        again: Option<&str>,
    ) -> anyhow::Result<(BTreeMap<String, Vec<String>>, BTreeSet<String>)> {
        let open = built.open.iter().map(|(key, session)| (key, &session.id));
        let known = &self.state.conversations;
        let known = known.iter().filter(|(key, _)| !built.keeps(key));
        // Also one whose file is gone.
        let known = known.map(|(key, known)| (key, &known.session));
        let ids: BTreeMap<String, String> = known
            .chain(open)
            .filter(|(key, _)| !self.has_looked(key))
            .map(|(key, id)| (key.clone(), id.clone()))
            .collect();
        let mut stored = BTreeMap::new();
        let mut marked = BTreeSet::new();
        for (key, id) in ids {
            match self.held(&key).await {
                Ok(reply) => {
                    // A dry run of `--again` lifts no mark, and shows what would be sent.
                    if reply["forgotten"] == true && again != Some(key.as_str()) {
                        marked.insert(key.clone());
                    }
                    stored.insert(key, names_in(&reply));
                }
                Err(why) => self.failed(why, &id)?,
            }
        }
        Ok((stored, marked))
    }

    fn has_looked(&self, key: &str) -> bool {
        let known = self.state.conversations.get(key);
        known.is_some_and(|known| known.looked)
    }

    /// After a lost state: the conversations that had the messages which they share with
    /// others, as the database shows it. One whose first part is stored as it is made
    /// alone comes before one of which only something is stored.
    async fn first_ones(
        &mut self,
        built: &Built<'_>,
        stored: &BTreeMap<String, Vec<String>>,
        clean: &Cleaner,
        files: &MapFiles,
    ) -> anyhow::Result<Vec<String>> {
        let is_stored = |key: &String| stored.get(key).is_some_and(|names| !names.is_empty());
        let open: Vec<_> = built
            .open
            .iter()
            .filter(|(key, _)| is_stored(key))
            .collect();
        let mut first = Vec::new();
        for (key, session) in &open {
            let Some(begin) = session.messages.first().map(|message| &message.uuid) else {
                continue;
            };
            let repeats = |(other, session): &(String, &Session)| {
                other != key
                    && session
                        .messages
                        .iter()
                        .any(|message| message.uuid == *begin)
            };
            if !built.open.iter().any(repeats) {
                continue;
            }
            let known = self.state.conversations.get(key);
            let alone = files.parts_of(session, &|_| false, clean, known);
            let Some(part) = alone.first() else { continue };
            match self.is_stored(part).await {
                Ok(true) => first.push(key.clone()),
                Ok(false) => {}
                Err(why) if is_refused(&why) => self.refused(session),
                Err(why) => self.failed(why, &session.id)?,
            }
        }
        first.extend(open.into_iter().map(|(key, _)| key.clone()));
        Ok(first)
    }

    /// Of what `look` found, mark what the settings of now would not send. A part that is
    /// not made any more cannot be checked, and it can be the last copy, so it stays.
    async fn sweep(
        &mut self,
        built: &Built<'_>,
        mut stored: BTreeMap<String, Vec<String>>,
    ) -> anyhow::Result<()> {
        for (session, parts) in &built.talks {
            let key = conversation_key(&session.id);
            let Some(mut names) = stored.remove(&key) else {
                continue;
            };
            let known = self.state.conversations.get(&key);
            let hash = |name: &String| Some(&known?.parts.get(name)?.sha256);
            names.retain(|name| hash(name).is_none_or(|hash| hash.is_empty()));
            let mut whole = true;
            let mut claimed = Vec::new();
            for part in parts {
                let count = names.len();
                names.retain(|name| *name != part.part);
                if names.len() == count {
                    continue;
                }
                match self.is_stored(part).await {
                    Ok(true) => claimed.extend(part.uuids.iter().cloned()),
                    Ok(false) if part.cuts.is_empty() => {}
                    Ok(false) => {
                        let known = self.state.known(&key);
                        known.parts.entry(part.part.clone()).or_default().goes = true;
                    }
                    Err(why) if is_refused(&why) => {
                        self.refused(session);
                        break;
                    }
                    Err(why) => {
                        self.failed(why, &session.id)?;
                        whole = false;
                    }
                }
            }
            self.state.known(&key).session.clone_from(&session.id);
            self.tell_of_unknown(&key, names);
            let known = self.state.known(&key);
            known.looked = whole;
            // The database is not asked again whose a shared message is. A record with
            // links is no new one: there a message counts as known when it is sent. A part
            // that is not stored as it is has no claim: another session can be private by
            // then.
            if whole && known.files.is_empty() {
                known.uuids.extend(claimed);
            }
        }
        // No part is made of these: the file is gone or is shorter.
        for (key, names) in stored {
            self.tell_of_unknown(&key, names);
            self.state.known(&key).looked = true;
        }
        Ok(())
    }

    fn tell_of_unknown(&mut self, key: &str, mut names: Vec<String>) {
        let known = self.state.known(key);
        names.retain(|name| !known.parts.contains_key(name));
        if names.is_empty() {
            return;
        }
        self.summary.unchecked_parts += names.len() as u64;
        (self.tell)(&format!(
            "{}: the database holds {} parts that this computer has no record of and cannot \
             check. They stay. `forget --yes` removes them, and `--again` then sends what the \
             session file has",
            known.named(key),
            names.len()
        ));
    }

    /// Whether the database holds this part as it is.
    async fn is_stored(&self, part: &Part) -> Result<bool, Ended> {
        let asked = asked_of(part);
        let ask = async || self.backend.put(asked.clone()).await;
        Ok(question(ask).await?["held"] == true)
    }

    /// What is marked to go: by conversation, and `None` for all of it.
    fn removals(&self) -> BTreeMap<String, Option<BTreeSet<String>>> {
        let mut removals = BTreeMap::new();
        for (key, known) in &self.state.conversations {
            if matches!(known.mark, Mark::Withheld | Mark::Forgotten) {
                if !known.away {
                    removals.insert(key.clone(), None);
                }
                continue;
            }
            let names = known.parts.iter().filter(|(_, part)| part.goes);
            let names: BTreeSet<String> = names.map(|(name, _)| name.clone()).collect();
            if !names.is_empty() {
                removals.insert(key.clone(), Some(names));
            }
        }
        removals
    }

    async fn would_do(&mut self, built: &Built<'_>) -> anyhow::Result<()> {
        for (key, names) in self.removals() {
            let count = match names {
                Some(names) => names.len(),
                None => match self.held(&key).await {
                    Ok(reply) => names_in(&reply).len(),
                    Err(why) => {
                        self.failed(why, &key)?;
                        continue;
                    }
                },
            };
            self.summary.removed_parts += count as u64;
        }
        for (session, parts) in &built.talks {
            let mut sent = Sent::default();
            let mut taken = TakenOut::default();
            for part in parts {
                if self.is_known(part) {
                    self.summary.unchanged_parts += 1;
                    continue;
                }
                sent.parts += 1;
                sent.bytes += part.body.to_string().len() as u64;
                taken.add(&part.finds);
                self.summary.taken_out.add(&part.finds);
            }
            if sent.parts == 0 {
                continue;
            }
            (self.tell)(&format!(
                "{}: {} parts, {} bytes; {}",
                session.id,
                sent.parts,
                sent.bytes,
                taken.told()
            ));
            self.summary.sent.conversations += 1;
            self.summary.sent.parts += sent.parts;
            self.summary.sent.bytes += sent.bytes;
        }
        Ok(())
    }

    fn is_known(&self, part: &Part) -> bool {
        let known = self.state.conversations.get(&part.conversation);
        known
            .and_then(|known| known.parts.get(&part.part))
            .is_some_and(|known| known.sha256 == part.sha256)
    }

    /// Tell of a failed call and go on, or end the run when every other call would fail
    /// too.
    fn failed(&mut self, why: Ended, name: &str) -> anyhow::Result<()> {
        self.summary.failed += 1;
        match why {
            Ended::Run(error) => Err(error.into()),
            Ended::Failed(error) => {
                (self.tell)(&format!("Failed: {name}: {error}"));
                Ok(())
            }
        }
    }

    /// Save the marks, and carry out each removal that is due and is not among the ones
    /// that `failed` in this run. One that fails keeps no other from its turn, however
    /// many they are.
    ///
    /// A removal of what the person forgot keeps a mark in the database. One that the
    /// settings ask for keeps none, and neither does one of a `private` conversation,
    /// whose id is not to stay there.
    async fn save_and_take_out(
        &mut self,
        failed: &mut BTreeSet<String>,
        private: &BTreeSet<String>,
    ) -> anyhow::Result<()> {
        if self.file.is_none() {
            return Ok(());
        }
        self.save()?;
        for (key, names) in self.removals() {
            if failed.contains(&key) {
                continue;
            }
            let is_forgotten = |known: &Known| known.mark == Mark::Forgotten;
            let mark = names.is_none()
                && !private.contains(&key)
                && self.state.conversations.get(&key).is_some_and(is_forgotten);
            let calls: Vec<Value> = match &names {
                None if mark => {
                    vec![json!({"conversation": key, "mark": "keep", "dry_run": false})]
                }
                None => vec![json!({"conversation": key, "dry_run": false})],
                Some(names) => {
                    let names: Vec<&String> = names.iter().collect();
                    let one = |names: &[&String]| json!({"conversation": key, "parts": names, "dry_run": false});
                    names.chunks(NAMED_PARTS).map(one).collect()
                }
            };
            for call in calls {
                let reply = match self.remove(&key, &call).await {
                    Ok(reply) => reply,
                    Err(why) => {
                        failed.insert(key.clone());
                        let id = self.state.known(&key).named(&key).to_owned();
                        self.failed(why, &id)?;
                        continue;
                    }
                };
                if mark && reply["forgotten"] != true {
                    let id = self.state.known(&key).named(&key).to_owned();
                    (self.tell)(&format!("{id}: {NO_MARK}"));
                }
                self.summary.removed_parts += reply["parts"].as_u64().unwrap_or(0);
                self.summary.links_to_removed += links_in(&reply);
                let known = self.state.known(&key);
                match call["parts"].as_array() {
                    None => known.is_away(),
                    Some(names) => {
                        for name in names.iter().filter_map(Value::as_str) {
                            known.parts.remove(name);
                        }
                    }
                }
                self.save()?;
            }
        }
        Ok(())
    }

    /// What the database holds of this conversation.
    async fn held(&self, key: &str) -> Result<Value, Ended> {
        held(self.backend, key).await
    }

    async fn remove(&self, key: &str, call: &Value) -> Result<Value, Ended> {
        match patiently(async || self.backend.forget(call.clone()).await).await {
            // Only this one takes too long, or there is no connection.
            Err(Ended::Failed(error)) if error.code == TRANSPORT => {
                self.held(key).await?;
                Err(Ended::Failed(error))
            }
            done => done,
        }
    }

    async fn send(&mut self, built: &Built<'_>, files: &MapFiles) -> anyhow::Result<()> {
        // What failed in a run before comes last, so that it holds up nothing else.
        let failed_before = |part: &Part| {
            let known = self.state.conversations.get(&part.conversation);
            let known = known.and_then(|known| known.parts.get(&part.part));
            known.is_some_and(|known| known.failed)
        };
        let mut talks = Vec::new();
        for (session, parts) in &built.talks {
            // No answer said what the database holds of it, so its turn is the next run.
            if !self.has_looked(&conversation_key(&session.id)) {
                continue;
            }
            let mut new: Vec<&Part> = parts.iter().filter(|part| !self.is_known(part)).collect();
            new.sort_by_key(|part| failed_before(part));
            talks.push((session, parts, new));
        }
        talks.sort_by_key(|(_, _, new)| new.first().is_some_and(|part| failed_before(part)));
        let mut failed_talks = 0;
        for (session, parts, new) in talks {
            self.summary.unchanged_parts += (parts.len() - new.len()) as u64;
            let Some(first) = new.first() else {
                continue;
            };
            // Before the first of them: whatever happens from here on, this computer
            // knows which folders the database may hold something about.
            let key = &first.conversation;
            let known = self.state.conversations.entry(key.clone()).or_default();
            known.session.clone_from(&session.id);
            known.cwd.extend(session.cwds.iter().cloned());
            if known.parts.is_empty() {
                // Nothing of it is stored, so what its file lost is held nowhere.
                let there: HashSet<&String> = session.messages.iter().map(|m| &m.uuid).collect();
                known.uuids.retain(|uuid| there.contains(uuid));
            }
            let mut unsure: BTreeSet<&str> = BTreeSet::new();
            for part in &new {
                let held = known.parts.entry(part.part.clone()).or_default();
                held.folders.extend(part.folders.iter().cloned());
                // Until an answer comes, either text can be stored.
                if std::mem::take(&mut held.sha256).is_empty() {
                    unsure.insert(&part.part);
                }
            }
            let before = known.clone();
            let linked: BTreeSet<&str> = new
                .iter()
                .flat_map(|part| part.body["files"].as_array().into_iter().flatten())
                .filter_map(|file| file["key"].as_str())
                .collect();
            // The file of each message, by time, so that one that took the place of
            // another has the messages after it.
            let mut named: BTreeMap<&String, BTreeMap<&String, String>> = BTreeMap::new();
            for message in &session.messages {
                for file in &message.files {
                    let held = before.files.get(&file.path);
                    let key = files.key_of(message, Path::new(&file.path), Some(&before));
                    // Without a file here, the one before it must not count for this
                    // message either.
                    let Some(key) = key.or_else(|| held.map(|_| String::new())) else {
                        continue;
                    };
                    if key.is_empty()
                        || linked.contains(key.as_str())
                        || held.is_some_and(|held| held.values().any(|held| *held == key))
                    {
                        named
                            .entry(&file.path)
                            .or_default()
                            .insert(&message.at, key);
                    }
                }
            }
            for (path, keys) in named {
                let mut changes: BTreeMap<String, String> = BTreeMap::new();
                for (at, key) in keys {
                    if changes.values().next_back() != Some(&key) {
                        changes.insert(at.clone(), key);
                    }
                }
                known.files.insert(path.clone(), changes);
            }
            self.save()?;
            let mut sent = 0;
            let mut went_through = false;
            let mut failed_parts = 0;
            for part in new {
                let stored = match self.one(part, unsure.contains(&*part.part)).await? {
                    Ok(stored) => stored,
                    Err(why) if is_refused(&why) => {
                        self.refused(session);
                        self.save()?;
                        went_through = true;
                        break;
                    }
                    Err(why) => {
                        let name = format!("{} {}", session.id, part.part);
                        // The cause lies elsewhere when this ends the run.
                        self.failed(why, &name)?;
                        let known = self.state.conversations.get_mut(key);
                        if let Some(held) = known.and_then(|known| known.parts.get_mut(&part.part))
                        {
                            held.failed = true;
                        }
                        self.save()?;
                        failed_parts += 1;
                        if failed_parts < MAX_FAILED_PARTS {
                            continue;
                        }
                        (self.tell)(&format!(
                            "{}: {MAX_FAILED_PARTS} parts failed in a row, so the run went on \
                             to the next conversation",
                            session.id
                        ));
                        break;
                    }
                };
                failed_parts = 0;
                went_through = true;
                if stored {
                    sent += 1;
                    self.summary.sent.parts += 1;
                    self.summary.sent.bytes += part.body.to_string().len() as u64;
                    self.summary.taken_out.add(&part.finds);
                } else {
                    self.summary.held_parts += 1;
                }
                let known = self.state.conversations.entry(key.clone()).or_default();
                let now = KnownPart {
                    sha256: part.sha256.clone(),
                    folders: part.folders.clone(),
                    failed: false,
                    goes: false,
                };
                known.parts.insert(part.part.clone(), now);
                self.save()?;
            }
            self.summary.sent.conversations += u64::from(sent > 0);
            failed_talks = if went_through { 0 } else { failed_talks + 1 };
            anyhow::ensure!(
                failed_talks < MAX_FAILED_TALKS,
                "{MAX_FAILED_TALKS} conversations failed in a row, so the run stopped"
            );
        }
        Ok(())
    }

    /// Store one part. The answer says whether it was new to the database. When this
    /// computer is `unsure` whether it is there, it asks first.
    async fn one(&mut self, part: &Part, unsure: bool) -> anyhow::Result<Result<bool, Ended>> {
        // Someone can have made a folder private while the run goes on.
        let now = (self.place.now)()?;
        anyhow::ensure!(
            now == *self.place.settings,
            "the settings file changed while the run went on. Nothing more was sent, and the \
             next run goes by the new settings"
        );
        let is_there = match unsure {
            true => match self.is_stored(part).await {
                Ok(is_there) => is_there,
                Err(why) => return Ok(Err(why)),
            },
            false => false,
        };
        // It can be stored from here on without an answer that says so, and no other
        // conversation may take its messages then. A part that has no turn claims none.
        let known = self.state.known(&part.conversation);
        let before = known.uuids.len();
        known.uuids.extend(part.uuids.iter().cloned());
        if is_there {
            return Ok(Ok(false));
        }
        if known.uuids.len() > before {
            self.save()?;
        }
        let mut whole = asked_of(part);
        whole["body"] = part.body.clone();
        let put = async || self.backend.put(whole.clone()).await;
        Ok(match patiently(put).await {
            Ok(reply) if reply["held"] == true => Ok(false),
            Ok(reply) if reply["stored"] == true => Ok(true),
            Ok(_) => Err(Ended::Failed(ToolError {
                code: "SHAPE".into(),
                message: "the endpoint gave an answer of another shape".into(),
            })),
            // No answer: the part can be stored all the same, or only this one takes too
            // long, or the way is cut.
            Err(Ended::Failed(error)) if error.code == TRANSPORT => {
                match self.is_stored(part).await {
                    Ok(true) => Ok(true),
                    Err(Ended::Run(lost)) => Err(Ended::Run(lost)),
                    _ => Err(Ended::Failed(error)),
                }
            }
            Err(why) => Err(why),
        })
    }
}

impl<'a> Built<'a> {
    /// Whose the messages are that nobody has yet: first of what the settings withhold.
    /// And a conversation that is stored has the ones of its file before a forgotten one
    /// that shares some with it.
    fn first_owners(&self, state: &State) -> Vec<(String, &'a Session)> {
        let is_forgotten = |(key, _): &&(String, &Session)| self.forgotten(key);
        let (forgotten, withheld): (Vec<_>, Vec<_>) = self.back.iter().partition(is_forgotten);
        let uuids = forgotten.iter().flat_map(|(_, session)| &session.messages);
        let uuids: HashSet<&String> = uuids.map(|message| &message.uuid).collect();
        let stored = self.open.iter().filter(|(key, session)| {
            let known = state.conversations.get(key);
            known.is_some_and(|known| !known.parts.is_empty()) && shares(session, &uuids)
        });
        let all = withheld.into_iter().chain(stored).chain(forgotten);
        all.cloned().collect()
    }

    /// Make the parts. The keys in `first` had the messages that they share before.
    pub(crate) fn make_parts(
        &mut self,
        state: &State,
        clean: &Cleaner,
        files: &MapFiles,
        first: &[String],
    ) {
        // A message belongs to one conversation: to the one that this computer knows it
        // by, else to one that is kept here, so that no other session that repeats it
        // sends it, else to one that the database holds, and else to the earliest.
        let mut owners: HashMap<&str, &str> = HashMap::new();
        for (key, known) in &state.conversations {
            for uuid in &known.uuids {
                owners.entry(uuid).or_insert(key);
            }
        }
        let held = first
            .iter()
            .filter_map(|key| self.open.iter().find(|(open, _)| open == key));
        let before = self.first_owners(state);
        for (key, session) in before.iter().chain(held).chain(&self.open) {
            for message in &session.messages {
                owners.entry(&message.uuid).or_insert(key);
            }
        }
        for (key, session) in &self.open {
            let known = state.conversations.get(key);
            // Something was taken out of such a message, and nobody knows where it is now.
            let has_changed = |message: &&Message| {
                let cut = known.and_then(|known| known.cuts.get(&message.uuid));
                cut.is_some_and(|cut| !cut.fits(&message.text))
            };
            let changed = session.messages.iter().filter(has_changed);
            let changed: HashSet<&str> = changed.map(|message| &*message.uuid).collect();
            self.withheld_messages += changed.len() as u64;
            let left_out = |uuid: &str| {
                changed.contains(uuid) || owners.get(uuid).is_some_and(|owner| owner != key)
            };
            let parts = files.parts_of(session, &left_out, clean, known);
            self.talks.push((session, parts));
        }
    }

    pub(crate) fn withheld(&self, key: &str) -> bool {
        self.withheld.contains(key)
    }

    pub(crate) fn forgotten(&self, key: &str) -> bool {
        self.forgotten.contains(key)
    }

    pub(crate) fn is_shorter(&self, key: &str) -> bool {
        self.shorter.iter().any(|id| conversation_key(id) == key)
    }

    fn keeps(&self, key: &str) -> bool {
        self.withheld(key) || self.forgotten(key)
    }
}

/// The keys of what the settings of now hold as private or closed, by a folder that it
/// was in.
fn private_ones(state: &State, built: &Built, clean: &Cleaner) -> BTreeSet<String> {
    let back = built.back.iter();
    let here = back.filter(|(_, session)| is_kept_back(&session.cwds, clean));
    let known = state.conversations.iter();
    let before = known.filter(|(_, known)| is_kept_back(&known.cwd, clean));
    let here = here.map(|(key, _)| key.clone());
    here.chain(before.map(|(key, _)| key.clone())).collect()
}

/// Whether the settings keep this one conversation on this computer, by the folders of
/// its session file and those that the record knows.
pub(crate) fn is_private(key: &str, sessions: &[Session], state: &State, clean: &Cleaner) -> bool {
    let here = sessions
        .iter()
        .filter(|one| conversation_key(&one.id) == key);
    let known = state.conversations.get(key).map(|known| &known.cwd);
    here.map(|one| &one.cwds)
        .chain(known)
        .any(|cwds| is_kept_back(cwds, clean))
}

fn as_error(why: Ended) -> anyhow::Error {
    let (Ended::Failed(error) | Ended::Run(error)) = why;
    anyhow::Error::new(error).context("conversation_forget")
}

/// The id of its last message.
fn last_of(session: &Session) -> String {
    let last = session.messages.last();
    last.map(|message| message.uuid.clone()).unwrap_or_default()
}

fn shares(session: &Session, uuids: &HashSet<&String>) -> bool {
    let mut messages = session.messages.iter();
    messages.any(|message| uuids.contains(&message.uuid))
}

/// What the database holds of a conversation.
async fn held<B: TalkBackend>(backend: &B, key: &str) -> Result<Value, Ended> {
    let call = json!({"conversation": key, "dry_run": true});
    question(async || backend.forget(call.clone()).await).await
}

/// The question whether the database holds this part.
fn asked_of(part: &Part) -> Value {
    json!({"conversation": part.conversation, "part": part.part, "sha256": part.sha256})
}

/// The names of the parts in an answer about a conversation.
fn names_in(reply: &Value) -> Vec<String> {
    let names = reply["keys"].as_array().into_iter().flatten();
    names.filter_map(Value::as_str).map(str::to_owned).collect()
}

/// The call that failed below an error of the map.
fn without_context(error: anyhow::Error) -> ToolError {
    error.downcast().unwrap_or_else(|error| ToolError {
        code: "MAP".into(),
        message: format!("{error:#}"),
    })
}

/// The links that somebody made to what a removal took.
pub(crate) fn links_in(reply: &Value) -> u64 {
    let links = reply["links"].as_object();
    links.map_or(0, |links| links.values().filter_map(Value::as_u64).sum())
}

/// Note the messages of each session as the ones of its conversation, without those that
/// another one has already.
fn claim(state: &mut State, sessions: &[(String, &Session)]) {
    let of = |(key, session): &(String, &Session)| {
        let uuids = session.messages.iter().map(|message| message.uuid.clone());
        (key.clone(), uuids.collect())
    };
    let messages: Vec<(String, Vec<String>)> = sessions.iter().map(of).collect();
    claim_messages(state, &messages);
}

/// The same for the named messages of each conversation.
fn claim_messages(state: &mut State, messages: &[(String, Vec<String>)]) {
    let mut owners: HashMap<String, String> = HashMap::new();
    for (key, known) in &state.conversations {
        for uuid in &known.uuids {
            owners.insert(uuid.clone(), key.clone());
        }
    }
    for (key, uuids) in messages {
        let known = state.known(key);
        for uuid in uuids {
            let owner = owners.entry(uuid.clone());
            if owner.or_insert_with(|| key.clone()) == key {
                known.uuids.insert(uuid.clone());
            }
        }
    }
}

/// The conversations that keep the messages which they share with the one that is to be
/// forgotten: they are stored, and do not go on from it.
async fn that_stay<'a, B: TalkBackend>(
    backend: &B,
    state: &State,
    key: &str,
    session: &Session,
    sessions: &'a [Session],
) -> Result<Vec<(String, &'a Session)>, Ended> {
    let uuids: HashSet<&String> = session.messages.iter().map(|m| &m.uuid).collect();
    let last = last_of(session);
    let is_stored = async |key: &str| match state.conversations.get(key) {
        Some(known) if !known.parts.is_empty() => Ok(true),
        // Also one that was looked at: it can hold parts that are not known here.
        _ => Ok(!names_in(&held(backend, key).await?).is_empty()),
    };
    let mut stay = Vec::new();
    for other in sessions {
        let its_key = conversation_key(&other.id);
        let known = state.conversations.get(&its_key);
        let is_away = |known: &Known| matches!(known.mark, Mark::Withheld | Mark::Forgotten);
        if its_key == key
            || known.is_some_and(is_away)
            || !shares(other, &uuids)
            || !is_stored(&its_key).await?
        {
            continue;
        }
        // When nothing is stored of the one that goes, the other had the messages first.
        let goes_on = goes_on_from(other, known, |uuid| *uuid == last);
        if !(goes_on && is_stored(key).await?) {
            stay.push((its_key, other));
        }
    }
    Ok(stay)
}

/// Take one conversation out for good, or say what would go. `sessions` are the ones that
/// are here: another one can share its messages.
///
/// The mark that it stays out comes before the removal. A run that ends between the two
/// is finished by the next one, and never brings the conversation back.
///
/// One that the settings hold as `private` leaves no mark in the database, as in a run.
pub(crate) async fn forget<B: TalkBackend>(
    backend: &B,
    key: &str,
    sessions: &[Session],
    private: bool,
    write: Option<(&mut State, &StateFile)>,
) -> anyhow::Result<Value> {
    // A look carries no field that an older backend does not know.
    let call = match write {
        Some(_) if private => json!({"conversation": key, "dry_run": false}),
        Some(_) => json!({"conversation": key, "mark": "keep", "dry_run": false}),
        None => json!({"conversation": key, "dry_run": true}),
    };
    let make = async || backend.forget(call.clone()).await;
    let told = |ended| {
        let (Ended::Failed(error) | Ended::Run(error)) = ended;
        anyhow::Error::new(error).context("conversation_forget")
    };
    let Some((state, file)) = write else {
        return patiently(make).await.map_err(told);
    };
    let session = sessions
        .iter()
        .find(|session| conversation_key(&session.id) == key);
    let mut owners = match session {
        Some(session) => that_stay(backend, state, key, session, sessions)
            .await
            .map_err(told)
            .context("nothing was taken out, because a question before that had no answer")?,
        None => Vec::new(),
    };
    let known = state.known(key);
    known.mark = Mark::Forgotten;
    known.away = false;
    if let Some(session) = session {
        known.session.clone_from(&session.id);
        known.cwd.extend(session.cwds.iter().cloned());
        known.last = last_of(session);
        owners.push((key.to_owned(), session));
        claim(state, &owners);
    }
    file.write(state)?;
    let reply = patiently(make).await.map_err(told)?;
    state.known(key).is_away();
    file.write(state)?;
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::conversations::state;
    use crate::map::testing::put as write;
    use crate::map::wire::StoredRow;

    const ONE: &str = "11111111-1111-4111-8111-111111111111";
    const TWO: &str = "22222222-2222-4222-8222-222222222222";
    const THREE: &str = "33333333-3333-4333-8333-333333333333";
    const DB: &str = "laptop_kb";

    /// The two operations as `docs/daemon-protocol.md` states them, held in memory.
    #[derive(Default)]
    struct Fake {
        held: RefCell<BTreeMap<(String, String), Value>>,
        /// The tool and its arguments, in the order of the calls.
        calls: RefCell<Vec<(&'static str, Value)>>,
        rows: RefCell<Vec<StoredRow>>,
        /// Called with each call before it is answered.
        #[allow(clippy::type_complexity)]
        on: RefCell<Option<Box<dyn FnMut(&str, &Value) -> Option<ToolError>>>>,
        /// Store, and then lose the answer.
        lose_answers: RefCell<u32>,
        /// The conversations that the database marks as forgotten.
        marks: RefCell<BTreeSet<String>>,
    }

    impl Fake {
        fn met(&self, tool: &'static str, call: &Value) -> Result<(), ToolError> {
            self.calls.borrow_mut().push((tool, call.clone()));
            let error = self.on.borrow_mut().as_mut().and_then(|on| on(tool, call));
            error.map_or(Ok(()), Err)
        }

        /// The calls since the last look: `?` a question, `+` a body, `-` a removal, `d` a
        /// dry removal, `^` a lift of a mark, each with its part.
        fn told(&self) -> Vec<String> {
            let one = |(tool, call): (&str, Value)| {
                let sign = match tool {
                    "put" if call["body"].is_null() => "?",
                    "put" => "+",
                    _ if call["mark"] == "lift" => "^",
                    _ if call["dry_run"] == true => "d",
                    _ => "-",
                };
                let parts = match (call["part"].as_str(), call["parts"].as_array()) {
                    (Some(part), _) => part.to_owned(),
                    (_, Some(parts)) => {
                        let parts = parts.iter().map(|part| part.as_str().unwrap());
                        parts.collect::<Vec<_>>().join(",")
                    }
                    _ => "all".into(),
                };
                format!("{sign}{parts}")
            };
            self.calls.borrow_mut().drain(..).map(one).collect()
        }

        fn text(&self, id: &str, part: &str) -> String {
            let held = self.held.borrow();
            let body = &held[&(conversation_key(id), part.to_owned())];
            body["text"].as_str().unwrap().to_owned()
        }

        fn parts(&self, id: &str) -> usize {
            let key = conversation_key(id);
            self.held
                .borrow()
                .keys()
                .filter(|(of, _)| *of == key)
                .count()
        }

        fn fails(&self, on: impl FnMut(&str, &Value) -> Option<ToolError> + 'static) {
            *self.on.borrow_mut() = Some(Box::new(on));
        }
    }

    fn error(code: &str) -> ToolError {
        ToolError {
            code: code.into(),
            message: "no".into(),
        }
    }

    impl TalkBackend for Fake {
        async fn put(&self, call: Value) -> Result<Value, ToolError> {
            self.met("put", &call)?;
            let name = |field: &str| call[field].as_str().unwrap().to_owned();
            if self.marks.borrow().contains(&name("conversation")) {
                return Err(error(FORGOTTEN));
            }
            let place = (name("conversation"), name("part"));
            let mut held = self.held.borrow_mut();
            let hash = held.get(&place).map(|body| body["sha256"].clone());
            let is_held = hash.is_some_and(|hash| hash == call["sha256"]);
            let stored = !is_held && call["body"].is_object();
            if stored {
                let mut body = call["body"].clone();
                body["sha256"] = call["sha256"].clone();
                held.insert(place, body);
            }
            if call["body"].is_object() && *self.lose_answers.borrow() > 0 {
                *self.lose_answers.borrow_mut() -= 1;
                return Err(error(TRANSPORT));
            }
            Ok(json!({"held": is_held, "stored": stored, "chunks": 1, "links": 0, "not_on_map": 0}))
        }

        async fn forget(&self, call: Value) -> Result<Value, ToolError> {
            self.met("forget", &call)?;
            let conversation = call["conversation"].as_str().unwrap().to_owned();
            if call["mark"] == "lift" {
                self.marks.borrow_mut().remove(&conversation);
                return Ok(json!({"conversation": conversation, "parts": 0, "keys": [],
                    "links": {}, "removed": false, "forgotten": false}));
            }
            let named = call["parts"].as_array();
            let goes = |(key, part): &(String, String)| {
                call["conversation"] == json!(key)
                    && named.is_none_or(|parts| parts.contains(&json!(part)))
            };
            let mut held = self.held.borrow_mut();
            let keys: Vec<_> = held.keys().filter(|place| goes(place)).cloned().collect();
            let removed = call["dry_run"] == false && !keys.is_empty();
            if removed {
                held.retain(|place, _| !goes(place));
            }
            let names: Vec<&String> = keys.iter().map(|(_, part)| part).collect();
            if call["mark"] == "keep" && call["dry_run"] == false {
                self.marks.borrow_mut().insert(conversation.clone());
            }
            let forgotten = self.marks.borrow().contains(&conversation);
            Ok(
                json!({"conversation": conversation, "parts": names.len(), "keys": names,
                      "links": {"kg_a_edges": names.len()}, "removed": removed,
                      "forgotten": forgotten}),
            )
        }

        async fn map(&self) -> anyhow::Result<Stored> {
            // Not among the calls that `told` gives.
            if let Some(error) = self
                .on
                .borrow_mut()
                .as_mut()
                .and_then(|on| on("map", &json!({})))
            {
                return Err(error.into());
            }
            Ok(Stored {
                revision: 1,
                rows: self.rows.borrow().clone(),
                batch_ops: 1,
            })
        }
    }

    /// A made-up home with sessions, a folder for the state and the fake backend.
    struct Home {
        dir: tempfile::TempDir,
        identity: tempfile::TempDir,
        backend: Fake,
        settings: Settings,
    }

    impl Home {
        fn new() -> Self {
            let identity = tempfile::tempdir().unwrap();
            std::fs::set_permissions(identity.path(), PermissionsExt::from_mode(0o700)).unwrap();
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(dir.path().join("sessions")).unwrap();
            Self {
                dir,
                identity,
                backend: Fake::default(),
                settings: Settings::default(),
            }
        }

        fn root(&self) -> &Path {
            self.dir.path()
        }

        /// A session file, with a line for each message: its number, who, the folder below
        /// home and the text.
        fn session(&self, id: &str, messages: &[(u32, &str, &str, &str)]) {
            let lines: Vec<String> = messages
                .iter()
                .map(|(n, who, folder, text)| self.line(*n, who, folder, text, None))
                .collect();
            write(
                self.root(),
                &format!("sessions/p/{id}.jsonl"),
                &lines.concat(),
            );
        }

        fn line(&self, n: u32, who: &str, folder: &str, text: &str, file: Option<&str>) -> String {
            let mut record = json!({
                "type": who, "uuid": format!("uuid-{n}"), "cwd": self.root().join(folder),
                "timestamp": format!("2026-12-24T10:{:02}:{:02}.000Z", n / 60, n % 60),
                "gitBranch": "main",
            });
            let mut content = vec![json!({"type": "text", "text": text})];
            if let Some(file) = file {
                content.push(json!({"type": "tool_use", "name": "Edit",
                    "input": {"file_path": self.root().join(file)}}));
            }
            record["message"] = json!({"role": who, "content": content});
            if who == "user" {
                record["origin"] = json!({"kind": "human"});
            }
            format!("{record}\n")
        }

        fn row(&self, key: &str, parent: &str, name: &str, kind: &str) {
            let row = json!({"_key": key, "kind": kind, "parent": parent, "name": name,
                "present": true});
            self.backend
                .rows
                .borrow_mut()
                .push(serde_json::from_value(row).unwrap());
        }

        async fn run_as(
            &self,
            asked: Asked,
            now: Settings,
        ) -> (anyhow::Result<()>, Summary, String) {
            let lines = RefCell::new(String::new());
            let mut summary = Summary::default();
            let file = (!asked.dry_run).then(|| StateFile::lock(self.identity.path()).unwrap());
            let mut state = state::read(self.identity.path(), DB).unwrap();
            let text = serde_yaml_of(&now);
            let told = Run {
                backend: &self.backend,
                place: Place {
                    root: self.root(),
                    sessions: &self.root().join("sessions"),
                    settings: &self.settings,
                    now: &|| Ok(settings_of(&text)),
                },
                state: &mut state,
                file: file.as_ref(),
                summary: &mut summary,
                tell: &|line| {
                    lines.borrow_mut().push_str(line);
                    lines.borrow_mut().push('\n');
                },
            }
            .all(&asked)
            .await;
            let told = told.and_then(|()| summary.whole());
            (told, summary, lines.into_inner())
        }

        /// A run that finds nothing wrong.
        async fn run(&self) -> Summary {
            let now = settings_of(&serde_yaml_of(&self.settings));
            let (told, summary, lines) = self.run_as(Asked::default(), now).await;
            told.unwrap_or_else(|error| panic!("{error:#}\n{lines}"));
            summary
        }

        fn state(&self) -> State {
            state::read(self.identity.path(), DB).unwrap()
        }

        fn lose_the_state(&self) {
            std::fs::remove_file(self.identity.path().join("conversations.json")).unwrap();
        }

        fn delete(&self, id: &str) {
            let file = self.root().join(format!("sessions/p/{id}.jsonl"));
            std::fs::remove_file(file).unwrap();
        }

        /// Name `app/secrets.env` as a file of secrets, with this text.
        fn name_secrets(&mut self, text: &str) {
            write(self.root(), "app/secrets.env", text);
            let path = self.root().join("app/secrets.env");
            std::fs::set_permissions(path, PermissionsExt::from_mode(0o600)).unwrap();
            self.settings.secrets = vec!["app/secrets.env".into()];
        }

        /// The run of `--again`.
        async fn again(&self, id: &str) -> anyhow::Result<()> {
            let asked = Asked {
                again: Some(conversation_key(id)),
                ..Asked::default()
            };
            let now = settings_of(&serde_yaml_of(&self.settings));
            self.run_as(asked, now).await.0
        }

        fn make_private(&mut self, folder: &str) {
            std::fs::create_dir_all(self.root().join(folder)).unwrap();
            self.settings.private.push(folder.into());
        }
    }

    /// `Settings` has no `Clone`, and the check compares two that were read apart.
    fn serde_yaml_of(settings: &Settings) -> String {
        json!({"private": settings.private, "closed": settings.closed, "open": settings.open,
               "secrets": settings.secrets})
        .to_string()
    }

    fn settings_of(text: &str) -> Settings {
        serde_json::from_str(text).unwrap()
    }

    const LONG: usize = 9_000;

    /// Two full parts and a short one.
    fn long_talk(home: &Home, id: &str) {
        let long = "word ".repeat(LONG / 5);
        home.session(
            id,
            &[
                (1, "user", "demo", "First question"),
                (2, "assistant", "demo", &long),
                (3, "user", "demo", "Second question"),
                (4, "assistant", "demo", &long),
                (5, "user", "demo", "Third question"),
                (6, "assistant", "demo", "Third answer"),
            ],
        );
    }

    #[tokio::test]
    async fn a_second_run_sends_nothing() {
        let home = Home::new();
        long_talk(&home, ONE);
        let first = home.run().await;
        assert_eq!((first.sent.parts, first.sent.conversations), (3, 1));
        assert_eq!(
            home.backend.told(),
            [
                "dall", "?t0001", "+t0001", "?t0002", "+t0002", "?t0003", "+t0003"
            ]
        );
        let second = home.run().await;
        assert!(home.backend.told().is_empty());
        assert_eq!((second.sent.parts, second.unchanged_parts), (0, 3));
    }

    #[tokio::test]
    async fn a_grown_conversation_sends_one_part() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend.told();
        let path = home.root().join(format!("sessions/p/{ONE}.jsonl"));
        let mut text = std::fs::read_to_string(&path).unwrap();
        text += &home.line(7, "user", "demo", "Fourth question", None);
        std::fs::write(&path, text).unwrap();
        assert_eq!(home.run().await.sent.parts, 1);
        assert_eq!(home.backend.told(), ["+t0003"]);
        assert!(home.backend.text(ONE, "t0003").contains("Fourth question"));
    }

    #[tokio::test]
    async fn a_conversation_in_a_private_folder_is_counted_and_not_named() {
        let mut home = Home::new();
        home.make_private("Secret");
        home.session(ONE, &[(1, "user", "Secret/x", "planted")]);
        home.session(TWO, &[(2, "user", "demo", "Hello")]);
        let settings = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, lines) = home.run_as(Asked::default(), settings).await;
        told.unwrap();
        assert_eq!((summary.withheld, summary.sessions), (1, 2));
        assert!(!lines.contains(ONE) && !lines.contains("Secret"), "{lines}");
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 1));
        // Its key is kept, and not where it was held.
        let state = home.identity.path().join("conversations.json");
        let state = std::fs::read_to_string(state).unwrap();
        assert!(state.contains(&conversation_key(ONE)) && !state.contains("Secret"));
        // Only the first run asks for a removal of what it does not know.
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
    }

    #[tokio::test]
    async fn a_conversation_that_visits_a_private_folder_is_withheld() {
        let mut home = Home::new();
        home.make_private("Secret");
        home.session(
            ONE,
            &[
                (1, "user", "demo", "Hello"),
                (2, "assistant", "Secret", "planted"),
            ],
        );
        // A session that repeats the harmless half does not bring it in either.
        home.session(
            TWO,
            &[(1, "user", "demo", "Hello"), (3, "user", "demo", "Other")],
        );
        let summary = home.run().await;
        assert_eq!((summary.withheld, home.backend.parts(ONE)), (1, 0));
        let text = home.backend.text(TWO, "t0001");
        assert!(text.contains("Other") && !text.contains("Hello"), "{text}");
    }

    #[tokio::test]
    async fn a_folder_made_private_later_removes_its_conversations() {
        for file_is_gone in [false, true] {
            let mut home = Home::new();
            home.session(ONE, &[(1, "user", "Secret/x", "Hello")]);
            home.session(TWO, &[(2, "user", "demo", "Other")]);
            home.run().await;
            home.backend.told();
            home.make_private("Secret");
            if file_is_gone {
                home.delete(ONE);
            }
            let summary = home.run().await;
            assert_eq!((summary.removed_parts, summary.links_to_removed), (1, 1));
            assert_eq!(home.backend.told(), ["-all"]);
            assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 1));
            home.run().await;
            assert!(home.backend.told().is_empty());
            // The folder is gone, and so is its entry. What was held back stays so, until
            // the person asks for it by name.
            home.settings = Settings::default();
            let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
            told.unwrap();
            assert!(home.backend.told().is_empty());
            assert_eq!(summary.withheld, u64::from(!file_is_gone));
            assert_eq!(lines.contains("--again"), !file_is_gone, "{lines}");
            assert!(!lines.contains(ONE), "{lines}");
            assert_eq!(home.again(ONE).await.is_ok(), !file_is_gone);
            assert_eq!(home.backend.parts(ONE), usize::from(!file_is_gone));
        }
    }

    /// The new folder is known also when nothing new is sent.
    #[tokio::test]
    async fn a_folder_that_was_visited_without_a_word_is_known() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        home.run().await;
        let path = home.root().join(format!("sessions/p/{ONE}.jsonl"));
        let mut text = std::fs::read_to_string(&path).unwrap();
        let cwd = home.root().join("Secret");
        text += &json!({"type": "system", "uuid": "uuid-2", "cwd": cwd,
            "timestamp": "2026-12-24T10:00:02.000Z"})
        .to_string();
        std::fs::write(&path, text + "\n").unwrap();
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
        home.delete(ONE);
        home.make_private("Secret");
        home.run().await;
        assert_eq!(home.backend.told(), ["-all"]);
    }

    #[tokio::test]
    async fn a_part_that_names_a_file_made_private_is_sent_again_without_it() {
        for file_is_gone in [false, true] {
            let mut home = Home::new();
            let long = format!("See ~/Papers/a.md.\n{}", "word ".repeat(LONG / 5));
            home.session(
                ONE,
                &[
                    (1, "user", "demo", &long),
                    (2, "user", "demo", "Nothing here"),
                ],
            );
            home.run().await;
            home.backend.told();
            home.make_private("Papers");
            if file_is_gone {
                home.delete(ONE);
            }
            home.run().await;
            if file_is_gone {
                assert_eq!(home.backend.told(), ["-t0001"]);
                assert_eq!(home.backend.parts(ONE), 1);
            } else {
                assert_eq!(home.backend.told(), ["-t0001", "?t0001", "+t0001"]);
                let text = home.backend.text(ONE, "t0001");
                assert!(text.contains("[private file]") && !text.contains("Papers"));
            }
            home.run().await;
            assert!(home.backend.told().is_empty());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_run_killed_between_parts_goes_on() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.backend.fails(|_, call| {
            (call["part"] == "t0002" && call["body"].is_object()).then(|| error("ACCESS_DENIED"))
        });
        let (told, _, _) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.unwrap_err().to_string().contains("ACCESS_DENIED"));
        *home.backend.on.borrow_mut() = None;
        home.backend.told();
        assert_eq!(home.run().await.sent.parts, 2);
        assert_eq!(
            home.backend.told(),
            ["?t0002", "+t0002", "?t0003", "+t0003"]
        );
        assert_eq!(home.backend.parts(ONE), 3);
    }

    #[tokio::test]
    async fn a_lost_state_sends_no_body_for_held_parts() {
        let mut home = Home::new();
        long_talk(&home, ONE);
        home.session(TWO, &[(20, "user", "Secret", "Hello")]);
        home.run().await;
        home.lose_the_state();
        // Both were true when it was lost: the talk is shorter now, and a folder is private.
        home.session(ONE, &[(1, "user", "demo", "First question")]);
        home.make_private("Secret");
        home.backend.told();
        home.run().await;
        // What this computer cannot check stays.
        assert_eq!(
            home.backend.told(),
            ["-all", "dall", "?t0001", "?t0001", "+t0001"]
        );
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (3, 0));

        home.lose_the_state();
        let now = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, lines) = home.run_as(Asked::default(), now).await;
        told.unwrap();
        assert_eq!((summary.held_parts, summary.sent.parts), (1, 0));
        assert_eq!(summary.unchecked_parts, 2);
        assert!(lines.contains("2 parts"), "{lines}");
        assert!(!home.backend.told().iter().any(|call| call.starts_with('+')));
        assert_eq!(home.run().await.unchecked_parts, 0);
    }

    #[tokio::test]
    async fn a_session_file_that_is_gone_removes_nothing() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend.told();
        home.delete(ONE);
        home.run().await;
        assert!(home.backend.told().is_empty());
        assert_eq!(home.backend.parts(ONE), 3);
    }

    /// Not one that is shorter now: it would replace what the database holds alone.
    #[tokio::test]
    async fn a_session_file_that_lost_messages_removes_nothing() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend.told();
        let short = [
            (5, "user", "demo", "Third question"),
            (7, "user", "demo", "New"),
        ];
        home.session(ONE, &short);
        let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        assert_eq!((summary.refused, home.backend.parts(ONE)), (1, 3));
        assert!(
            lines.contains(ONE) && home.backend.told().is_empty(),
            "{lines}"
        );
        // The way out of it.
        take_out(&home, ONE).await.unwrap();
        let again = Asked {
            again: Some(conversation_key(ONE)),
            ..Asked::default()
        };
        home.run_as(again, Settings::default()).await.0.unwrap();
        home.run().await;
        assert_eq!(home.backend.parts(ONE), 1);
        assert!(home.backend.text(ONE, "t0001").contains("New"));
    }

    /// Without the private paths the talk fills one part less.
    #[tokio::test]
    async fn a_part_that_is_no_more_is_removed() {
        let mut home = Home::new();
        let paths = "See ~/Papers/letters/of/the/year/a.md now. ".repeat(200);
        home.session(
            ONE,
            &[(1, "user", "demo", &paths), (2, "user", "demo", "Other")],
        );
        home.run().await;
        assert_eq!(home.backend.parts(ONE), 2);
        home.backend.told();
        home.make_private("Papers");
        home.run().await;
        assert_eq!(home.backend.told(), ["-t0001,t0002", "?t0001", "+t0001"]);
        assert!(home.backend.text(ONE, "t0001").contains("Other"));
        assert_eq!(home.backend.parts(ONE), 1);
    }

    #[tokio::test]
    async fn privacy_comes_before_sending() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "Secret", "Hello")]);
        home.session(TWO, &[(2, "user", "demo", "See ~/Papers/a.md")]);
        home.run().await;
        home.backend.told();
        home.make_private("Secret");
        home.make_private("Papers");
        home.session(THREE, &[(0, "user", "demo", "New")]);
        home.run().await;
        let told = home.backend.told();
        let first_send = told.iter().position(|call| call.starts_with('+')).unwrap();
        let last_removal = told.iter().rposition(|call| call.starts_with('-')).unwrap();
        assert!(last_removal < first_send, "{told:?}");
        assert_eq!(told.iter().filter(|call| call.starts_with('-')).count(), 2);
    }

    #[tokio::test]
    async fn settings_that_change_during_the_run_stop_it() {
        let home = Home::new();
        long_talk(&home, ONE);
        let now = Settings {
            private: vec!["demo".into()],
            ..Settings::default()
        };
        let (told, summary, _) = home.run_as(Asked::default(), now).await;
        assert!(
            told.unwrap_err()
                .to_string()
                .contains("settings file changed")
        );
        assert_eq!((summary.sent.parts, home.backend.parts(ONE)), (0, 0));
    }

    #[tokio::test]
    async fn forget_without_yes_only_lists() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend.told();
        let key = conversation_key(ONE);
        let reply = forget(&home.backend, &key, &[], false, None).await.unwrap();
        assert_eq!(
            (&reply["parts"], &reply["removed"]),
            (&json!(3), &json!(false))
        );
        assert_eq!(home.backend.told(), ["dall"]);
        assert_eq!(home.backend.parts(ONE), 3);
    }

    async fn take_out(home: &Home, id: &str) -> anyhow::Result<Value> {
        let file = StateFile::lock(home.identity.path()).unwrap();
        let mut state = home.state();
        let sessions = read_sessions(&home.root().join("sessions")).unwrap();
        let key = conversation_key(id);
        let clean = Cleaner::new(home.root(), &home.settings).unwrap();
        forget(
            &home.backend,
            &key,
            &sessions.sessions,
            is_private(&key, &sessions.sessions, &state, &clean),
            Some((&mut state, &file)),
        )
        .await
    }

    #[tokio::test]
    async fn a_forgotten_conversation_stays_away() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        assert_eq!(take_out(&home, ONE).await.unwrap()["removed"], true);
        assert_eq!(home.backend.parts(ONE), 0);
        home.backend.told();
        // One that goes on from it goes with it. One that left it before its last message
        // sends what is its own.
        let old = [(1, "user", "demo", "First question")];
        let new = [
            (6, "assistant", "demo", "Third answer"),
            (9, "user", "demo", "Something new"),
        ];
        home.session(TWO, &[old[0], new[0], new[1]]);
        home.session(THREE, &[old[0], (12, "user", "demo", "A branch")]);
        let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap();
        assert_eq!((summary.forgotten, home.backend.parts(ONE)), (2, 0));
        assert_eq!((home.backend.parts(TWO), home.backend.parts(THREE)), (0, 1));
        assert!(!home.backend.text(THREE, "t0001").contains("First"));
        assert!(lines.contains(TWO) && lines.contains("--again"), "{lines}");
        let (.., lines) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(!lines.contains(TWO), "told once: {lines}");

        assert!(home.again(THREE).await.is_err());
        home.again(TWO).await.unwrap();
        let text = home.backend.text(TWO, "t0001");
        assert!(text.contains("Something new") && !text.contains("Third answer"));
        home.run().await;
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 1));
        home.again(ONE).await.unwrap();
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (3, 1));
    }

    /// The first conversation holds a message that no run has seen, and so does its copy.
    #[tokio::test]
    async fn a_forgotten_copy_takes_nothing_from_the_first_conversation() {
        for (own, lost) in [(true, false), (false, false), (true, true), (false, true)] {
            let home = Home::new();
            let said = [
                (1, "user", "demo", "Hello"),
                (2, "user", "demo", "More"),
                (3, "user", "demo", "Copied"),
            ];
            home.session(TWO, &said[..1]);
            home.run().await;
            home.session(TWO, &said[..2]);
            let copy = [said[0], said[1], said[2]];
            home.session(ONE, if own { &copy } else { &copy[..2] });
            if lost {
                home.lose_the_state();
            }
            take_out(&home, ONE).await.unwrap();
            for _ in 0..2 {
                let summary = home.run().await;
                assert_eq!((summary.removed_parts, summary.forgotten), (0, 1));
                let text = home.backend.text(TWO, "t0001");
                assert!(text.contains("Hello") && text.contains("More"), "{text}");
                assert!(!text.contains("Copied"));
            }
        }
    }

    /// Also one that was sent before.
    #[tokio::test]
    async fn a_continuation_is_forgotten_with_its_beginning() {
        let home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        let both = [(1, "user", "demo", "Hello"), (2, "user", "demo", "More")];
        home.session(TWO, &both);
        // This one stood before, and does not go.
        home.session(THREE, &[(0, "user", "demo", "Zero")]);
        for lost in [false, true] {
            home.run().await;
            assert_eq!(home.backend.parts(TWO), 1);
            if lost {
                home.lose_the_state();
            }
            take_out(&home, ONE).await.unwrap();
            assert_eq!(home.run().await.removed_parts, 1);
            assert_eq!((home.backend.parts(TWO), home.backend.parts(THREE)), (0, 1));
            home.again(ONE).await.unwrap();
            home.again(TWO).await.unwrap();
        }
    }

    /// The part is stored, and no answer said so. The copy is in a private folder.
    #[tokio::test(start_paused = true)]
    async fn a_part_without_an_answer_keeps_its_messages() {
        let mut home = Home::new();
        let said = [(1, "user", "demo", "Hello")];
        home.session(TWO, &said);
        *home.backend.lose_answers.borrow_mut() = 1;
        let mut asked = 0;
        home.backend.fails(move |tool, call| {
            asked += i32::from(tool == "put" && call["body"].is_null());
            (asked > 1).then(|| error(TRANSPORT))
        });
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        assert_eq!(home.backend.parts(TWO), 1);
        *home.backend.on.borrow_mut() = None;
        home.session(ONE, &[said[0], (2, "user", "Secret", "Hide me")]);
        home.make_private("Secret");
        assert_eq!(home.run().await.removed_parts, 0);
        assert!(home.backend.text(TWO, "t0001").contains("Hello"));
    }

    /// A put that never went through leaves the message to its own conversation.
    #[tokio::test(start_paused = true)]
    async fn a_message_that_failed_is_sent_later_by_its_own_conversation() {
        let home = Home::new();
        let said = [(1, "user", "demo", "Hello"), (2, "user", "demo", "More")];
        home.session(TWO, &said[..1]);
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("SERVICE_ERROR")));
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        *home.backend.on.borrow_mut() = None;
        home.session(ONE, &said);
        home.run().await;
        assert!(home.backend.text(TWO, "t0001").contains("Hello"));
        assert!(!home.backend.text(ONE, "t0001").contains("Hello"));
        // And the copy goes with it, as one that goes on from it.
        take_out(&home, TWO).await.unwrap();
        home.run().await;
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 0));
    }

    /// This computer looked at it, and cannot name what is there.
    #[tokio::test]
    async fn a_forget_asks_what_is_stored_of_the_others() {
        let home = Home::new();
        let said = [(1, "user", "demo", "Hello"), (2, "user", "demo", "More")];
        home.session(TWO, &said);
        home.run().await;
        let mut state = home.state();
        let known = state.known(&conversation_key(TWO));
        known.parts.clear();
        known.uuids.clear();
        assert!(known.looked);
        let file = StateFile::lock(home.identity.path()).unwrap();
        file.write(&state).unwrap();
        drop(file);
        home.session(ONE, &said);
        take_out(&home, ONE).await.unwrap();
        assert_eq!(home.run().await.removed_parts, 0);
        assert!(home.backend.text(TWO, "t0001").contains("Hello"));
    }

    /// The run ends before its turn, and nothing of it is stored. So a session that shares
    /// its message and is private by then keeps the message here.
    #[tokio::test]
    async fn a_conversation_that_was_only_looked_at_claims_no_message() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "First")]);
        home.session(TWO, &[(2, "user", "demo", "Hello")]);
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("ACCESS_DENIED")));
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.unwrap_err().to_string().contains("ACCESS_DENIED"));
        assert!(home.state().known(&conversation_key(TWO)).looked);
        *home.backend.on.borrow_mut() = None;
        let copy = [
            (2, "user", "demo", "Hello"),
            (3, "user", "Secret", "Hide me"),
        ];
        home.session(THREE, &copy);
        home.make_private("Secret");
        home.run().await;
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (1, 0));
    }

    /// One part is stored and the next one is not. After a lost state and a run that is
    /// cut off, only the stored one keeps its message from a private session.
    #[tokio::test]
    async fn a_part_that_is_not_stored_claims_no_message() {
        let mut home = Home::new();
        let long = "Hello ".repeat(3_000);
        let said = [(2, "user", "demo", &*long), (3, "user", "demo", "Shared")];
        home.session(TWO, &said[..1]);
        home.run().await;
        home.lose_the_state();
        home.session(ONE, &[(1, "user", "demo", "First")]);
        home.session(TWO, &said);
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("ACCESS_DENIED")));
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        *home.backend.on.borrow_mut() = None;
        home.session(THREE, &[said[1], (4, "user", "Secret", "Hide me")]);
        home.make_private("Secret");
        home.run().await;
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (1, 1));
        assert!(!home.backend.text(TWO, "t0001").contains("Shared"));
    }

    /// The stored part has another text than the one that is made now, so nobody can say
    /// which of its messages are stored. The new one stays with the private session.
    #[tokio::test]
    async fn a_part_that_grew_claims_no_message() {
        let mut home = Home::new();
        let said = [(2, "user", "demo", "Hello"), (3, "user", "demo", "Shared")];
        home.session(TWO, &said[..1]);
        home.run().await;
        home.lose_the_state();
        home.session(ONE, &[(1, "user", "demo", "First")]);
        home.session(TWO, &said);
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("ACCESS_DENIED")));
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        assert!(home.state().known(&conversation_key(TWO)).looked);
        *home.backend.on.borrow_mut() = None;
        home.session(THREE, &[said[1], (4, "user", "Secret", "Hide me")]);
        home.make_private("Secret");
        home.run().await;
        let stored = home.backend.text(TWO, "t0001");
        assert!(stored.contains("Hello"));
        assert!(!stored.contains("Shared"));
    }

    /// The run ends at the first of two new parts. What the second one holds was sent
    /// nowhere, so it stays here with a session that is private by then.
    #[tokio::test]
    async fn a_part_that_had_no_turn_claims_no_message() {
        let mut home = Home::new();
        let long = "Hello ".repeat(3_000);
        let said = [(2, "user", "demo", &*long), (3, "user", "demo", "Shared")];
        home.session(TWO, &said);
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("ACCESS_DENIED")));
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        let claimed = home.state().known(&conversation_key(TWO)).uuids.clone();
        assert_eq!(claimed.into_iter().collect::<Vec<_>>(), ["uuid-2"]);
        *home.backend.on.borrow_mut() = None;
        home.session(THREE, &[said[1], (4, "user", "Secret", "Hide me")]);
        home.make_private("Secret");
        home.run().await;
        assert_eq!(home.backend.parts(TWO), 1);
        assert!(!home.backend.text(TWO, "t0001").contains("Shared"));
    }

    /// Wherever the run ends, the next one leaves the database as it was.
    #[tokio::test]
    async fn a_run_that_is_cut_off_after_a_lost_state_keeps_whose_a_message_is() {
        let home = Home::new();
        let both = [(1, "user", "demo", "Hello"), (2, "user", "demo", "More")];
        home.session(TWO, &both[..1]);
        home.run().await;
        home.session(ONE, &both);
        home.run().await;
        let before = home.backend.held.borrow().clone();
        let mut looked = 0;
        for answers in 0.. {
            home.lose_the_state();
            let mut asked = 0;
            home.backend.fails(move |_, _| {
                asked += 1;
                (asked > answers).then(|| error("ACCESS_DENIED"))
            });
            let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
            *home.backend.on.borrow_mut() = None;
            if told.is_ok() {
                break;
            }
            looked += i32::from(home.state().known(&conversation_key(TWO)).looked);
            home.run().await;
            assert_eq!(
                *home.backend.held.borrow(),
                before,
                "after {answers} answers"
            );
        }
        // Also after the questions and before the first conversation.
        assert!(looked > 0);
    }

    /// The copy got the message that both hold, because a run came to it first.
    #[tokio::test]
    async fn a_conversation_that_was_there_first_is_no_continuation() {
        let home = Home::new();
        let said = [(1, "user", "demo", "Hello"), (2, "user", "demo", "More")];
        home.session(TWO, &said[..1]);
        home.run().await;
        home.session(TWO, &said);
        home.session(ONE, &said);
        home.run().await;
        assert!(home.backend.text(ONE, "t0001").contains("More"));
        take_out(&home, ONE).await.unwrap();
        assert_eq!(home.run().await.removed_parts, 0);
        assert!(home.backend.text(TWO, "t0001").contains("Hello"));
    }

    /// Parts that this computer cannot check go with all of it.
    #[tokio::test]
    async fn a_whole_removal_is_due_until_it_is_confirmed() {
        for forgets in [true, false] {
            let mut home = Home::new();
            long_talk(&home, ONE);
            home.run().await;
            home.lose_the_state();
            home.session(ONE, &[(1, "user", "demo", "First question")]);
            home.run().await;
            // As if no part of now was stored.
            let mut state = home.state();
            state.known(&conversation_key(ONE)).parts.clear();
            let file = StateFile::lock(home.identity.path()).unwrap();
            file.write(&state).unwrap();
            drop(file);
            if forgets {
                home.backend
                    .fails(|tool, _| (tool == "forget").then(|| error(TRANSPORT)));
                take_out(&home, ONE).await.unwrap_err();
            } else {
                home.make_private("demo");
            }
            *home.backend.on.borrow_mut() = None;
            home.run().await;
            assert_eq!(home.backend.parts(ONE), 0, "{forgets}");
            home.backend.told();
            home.run().await;
            assert!(home.backend.told().is_empty());
        }
    }

    /// The removal went through and its answer was lost.
    #[tokio::test]
    async fn what_was_taken_out_without_an_answer_comes_back_when_asked_for() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend
            .fails(|tool, _| (tool == "forget").then(|| error(TRANSPORT)));
        take_out(&home, ONE).await.unwrap_err();
        home.backend.held.borrow_mut().clear();
        *home.backend.on.borrow_mut() = None;
        home.again(ONE).await.unwrap();
        assert_eq!(home.backend.parts(ONE), 3);
    }

    /// Whatever ends the run after that.
    #[tokio::test(start_paused = true)]
    async fn known_removals_come_before_the_first_question() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "Secret", "Hello")]);
        home.session(TWO, &[(2, "user", "demo", "See ~/Papers/a.md")]);
        home.run().await;
        home.make_private("Secret");
        home.make_private("Papers");
        home.session(THREE, &[(3, "user", "demo", "New")]);
        let new = conversation_key(THREE);
        home.backend
            .fails(move |_, call| (call["conversation"] == *new).then(|| error("ACCESS_DENIED")));
        let now = settings_of(&serde_yaml_of(&home.settings));
        let (told, ..) = home.run_as(Asked::default(), now).await;
        assert!(told.unwrap_err().to_string().contains("ACCESS_DENIED"));
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 0));
        *home.backend.on.borrow_mut() = None;
        home.run().await;
        assert_eq!((home.backend.parts(TWO), home.backend.parts(THREE)), (1, 1));
    }

    /// The database is another one than the one that this computer remembers.
    #[tokio::test]
    async fn a_recheck_follows_a_restore() {
        let mut home = Home::new();
        long_talk(&home, ONE);
        home.session(TWO, &[(20, "user", "demo", "Forget me")]);
        home.session(THREE, &[(21, "user", "Secret", "Hide me")]);
        home.run().await;
        let backup = home.backend.held.borrow().clone();
        take_out(&home, TWO).await.unwrap();
        home.make_private("Secret");
        home.run().await;
        let after = home.backend.held.borrow().clone();
        // What `--recheck` begins with.
        let recheck = async |home: &Home| {
            let state = state::read_in_doubt(home.identity.path(), DB).unwrap();
            let file = StateFile::lock(home.identity.path()).unwrap();
            file.write(&state).unwrap();
            drop(file);
            let now = settings_of(&serde_yaml_of(&home.settings));
            home.run_as(Asked::default(), now).await
        };

        *home.backend.held.borrow_mut() = backup;
        // The backup is older than the mark too.
        home.backend.marks.borrow_mut().clear();
        home.run().await;
        assert_eq!(home.backend.held.borrow().len(), 5);
        let (told, summary, _) = recheck(&home).await;
        told.unwrap();
        assert_eq!((summary.removed_parts, summary.sent.parts), (2, 0));
        assert_eq!(*home.backend.held.borrow(), after);
        assert_eq!(marked(&home), [conversation_key(TWO)]);

        // One that is empty, and one that lacks a part of a talk.
        home.backend.held.borrow_mut().clear();
        let (told, summary, _) = recheck(&home).await;
        told.unwrap();
        assert_eq!((summary.removed_parts, summary.sent.parts), (0, 3));
        assert_eq!(*home.backend.held.borrow(), after);
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());

        // What is stored of a session whose file is gone is told when it is not known.
        home.delete(ONE);
        let extra = (conversation_key(ONE), "t0009".to_owned());
        home.backend.held.borrow_mut().insert(extra, json!({}));
        let (told, summary, lines) = recheck(&home).await;
        told.unwrap();
        assert_eq!((summary.unchecked_parts, summary.removed_parts), (1, 0));
        assert!(lines.contains(ONE), "{lines}");
    }

    /// The mark comes first, so a removal that fails is made up for.
    #[tokio::test(start_paused = true)]
    async fn a_forget_that_was_cut_off_is_finished_by_the_next_run() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend
            .fails(|tool, _| (tool == "forget").then(|| error(TRANSPORT)));
        take_out(&home, ONE).await.unwrap_err();
        assert_eq!(home.backend.parts(ONE), 3);
        *home.backend.on.borrow_mut() = None;
        assert_eq!(home.run().await.removed_parts, 3);
        assert_eq!(home.backend.parts(ONE), 0);

        // Also when this computer knew nothing of it.
        home.session(TWO, &[(40, "user", "demo", "Other")]);
        home.run().await;
        home.lose_the_state();
        home.delete(TWO);
        home.backend
            .fails(|tool, _| (tool == "forget").then(|| error(TRANSPORT)));
        take_out(&home, TWO).await.unwrap_err();
        *home.backend.on.borrow_mut() = None;
        home.run().await;
        assert_eq!(home.backend.parts(TWO), 0);
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
    }

    #[tokio::test]
    async fn dry_run_writes_nothing() {
        let mut home = Home::new();
        long_talk(&home, ONE);
        home.session(TWO, &[(8, "user", "Secret", "Hello")]);
        let dry = || Asked {
            dry_run: true,
            again: None,
        };
        let (told, summary, lines) = home.run_as(dry(), Settings::default()).await;
        told.unwrap();
        assert_eq!((summary.sent.parts, summary.sent.conversations), (4, 2));
        assert!(lines.contains(&format!("{ONE}: 3 parts")), "{lines}");
        assert_eq!(home.backend.told(), ["dall", "dall"]);
        assert_eq!(std::fs::read_dir(home.identity.path()).unwrap().count(), 0);

        home.run().await;
        home.backend.told();
        let before = home.state();
        home.make_private("Secret");
        let settings = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, lines) = home.run_as(dry(), settings).await;
        told.unwrap();
        assert_eq!((summary.removed_parts, summary.sent.parts), (1, 0));
        assert!(!lines.contains(TWO), "{lines}");
        assert_eq!(home.backend.told(), ["dall"]);
        assert_eq!(home.state(), before);

        // Without the state it asks what a run would remove.
        home.lose_the_state();
        let settings = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, lines) = home.run_as(dry(), settings).await;
        told.unwrap();
        assert_eq!(summary.removed_parts, 1);
        assert!(lines.contains("no record"), "{lines}");
        assert_eq!(
            home.backend.told(),
            ["dall", "?t0001", "?t0002", "?t0003", "dall"]
        );
        assert!(!home.identity.path().join("conversations.json").exists());
    }

    /// The stored part is newer than what this computer has an answer for.
    #[tokio::test(start_paused = true)]
    async fn a_part_without_an_answer_is_not_taken_for_the_old_one() {
        let mut home = Home::new();
        let old = [(1, "user", "demo", "Hello")];
        home.session(ONE, &old);
        home.run().await;
        home.session(ONE, &[(1, "user", "demo", "See ~/Papers/a.md")]);
        *home.backend.lose_answers.borrow_mut() = 1;
        home.backend.fails(|tool, call| {
            (tool == "put" && call["body"].is_null()).then(|| error(TRANSPORT))
        });
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_err();
        assert!(home.backend.text(ONE, "t0001").contains("Papers"));
        *home.backend.on.borrow_mut() = None;
        // Made anew it is the old text again.
        home.session(ONE, &old);
        home.make_private("Papers");
        home.run().await;
        assert!(!home.backend.text(ONE, "t0001").contains("Papers"));
    }

    /// The settings follow a secret that was rotated or a folder that is gone. That brings
    /// nothing back.
    #[tokio::test]
    async fn what_the_settings_took_out_stays_out() {
        let mut home = Home::new();
        home.make_private("Papers");
        home.name_secrets("KEY=planted-value-1\n");
        let title = json!({"type": "custom-title", "customTitle": "On planted-value-1"});
        let text = "It is planted-value-1.\nSee ~/Papers/a.md\nand go on";
        let path = format!("sessions/p/{ONE}.jsonl");
        let lines = home.line(1, "user", "demo", text, None) + &format!("{title}\n");
        write(home.root(), &path, &lines);
        home.run().await;
        home.backend.told();

        home.name_secrets("KEY=other-value-22\n");
        home.settings.private.clear();
        home.run().await;
        assert!(home.backend.told().is_empty());
        home.settings.secrets.clear();
        let more = home.line(2, "user", "demo", "More", None);
        write(home.root(), &path, &(lines.clone() + &more));
        home.run().await;
        let clean = |home: &Home, more: &str| {
            let held = json!(home.backend.held.borrow().values().collect::<Vec<_>>()).to_string();
            assert!(
                !held.contains("planted") && !held.contains("Papers"),
                "{held}"
            );
            assert!(held.contains(more), "{held}");
        };
        clean(&home, "More");
        let state = home.identity.path().join("conversations.json");
        let state = std::fs::read_to_string(state).unwrap();
        assert!(!state.contains("planted") && !state.contains("Papers"));

        // The message is not the one that the places are about.
        let moved = lines.replace("It is planted", "Now it is planted");
        write(home.root(), &path, &(moved + &more));
        let summary = home.run().await;
        assert_eq!(summary.withheld_messages, 1);
        clean(&home, "More");

        write(home.root(), &path, &(lines + &more));
        home.run().await;
        home.again(ONE).await.unwrap();
        assert!(home.backend.text(ONE, "t0001").contains("planted-value-1"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_part_with_a_newly_named_secret_goes_before_it_is_sent() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "It is planted-value-1")]);
        home.run().await;
        home.name_secrets("KEY=planted-value-1\n");
        home.backend.told();
        home.backend
            .fails(|tool, _| (tool == "forget").then(|| error("SERVICE_ERROR")));
        let now = || settings_of(&serde_yaml_of(&home.settings));
        home.backend.fails(|_, call| {
            (call["body"].is_object() || call["dry_run"] == false).then(|| error("SERVICE_ERROR"))
        });
        home.run_as(Asked::default(), now()).await.0.unwrap_err();
        // The removal is tried again as long as the part is there.
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("SERVICE_ERROR")));
        home.run_as(Asked::default(), now()).await.0.unwrap_err();
        assert_eq!(home.backend.parts(ONE), 0);
        *home.backend.on.borrow_mut() = None;
        home.run().await;
        assert!(!home.backend.text(ONE, "t0001").contains("planted"));

        // The same when the state is lost.
        let text = "And planted-value-2 too";
        home.session(TWO, &[(2, "user", "demo", text)]);
        home.run().await;
        home.lose_the_state();
        home.name_secrets("A=planted-value-1\nB=planted-value-2\n");
        // Without an answer to its question nothing is decided, and it is asked again.
        let now = settings_of(&serde_yaml_of(&home.settings));
        home.backend
            .fails(|tool, _| (tool == "put").then(|| error("SERVICE_ERROR")));
        home.run_as(Asked::default(), now).await.0.unwrap_err();
        assert_eq!(home.backend.parts(TWO), 1);
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("SERVICE_ERROR")));
        let now = settings_of(&serde_yaml_of(&home.settings));
        home.run_as(Asked::default(), now).await.0.unwrap_err();
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (1, 0));
    }

    /// Each conversation is looked at once, also one that could not be read before.
    #[tokio::test]
    async fn a_conversation_that_was_not_there_after_a_lost_state_is_looked_at_later() {
        for broken in [true, false] {
            let mut home = Home::new();
            home.session(ONE, &[(1, "user", "Secret", "Hello")]);
            home.run().await;
            home.lose_the_state();
            home.make_private("Secret");
            if broken {
                write(home.root(), &format!("sessions/p/{ONE}.jsonl"), "x\n");
            } else {
                home.delete(ONE);
            }
            let now = settings_of(&serde_yaml_of(&home.settings));
            let (told, ..) = home.run_as(Asked::default(), now).await;
            assert_eq!(told.is_err(), broken);
            assert_eq!(home.backend.parts(ONE), 1);
            home.session(ONE, &[(1, "user", "Secret", "Hello")]);
            home.run().await;
            assert_eq!(home.backend.parts(ONE), 0);
        }
    }

    /// Its id comes first in the order, and the other one was sent first.
    #[tokio::test]
    async fn after_a_lost_state_a_message_stays_in_its_conversation() {
        let home = Home::new();
        let both = [(1, "user", "demo", "Hello"), (2, "user", "demo", "More")];
        home.session(TWO, &both[..1]);
        home.run().await;
        home.session(ONE, &both);
        home.run().await;
        let before = home.backend.held.borrow().clone();
        home.lose_the_state();
        home.run().await;
        assert_eq!(*home.backend.held.borrow(), before);
        // A new one does not take it from the one that the database holds.
        home.lose_the_state();
        take_out(&home, ONE).await.unwrap();
        home.lose_the_state();
        home.run().await;
        assert!(home.backend.text(TWO, "t0001").contains("Hello"));
        // The mark keeps the one that was taken out from coming back.
        assert_eq!(home.backend.parts(ONE), 0);
    }

    /// The map is older than the talk.
    #[tokio::test]
    async fn a_new_message_does_not_link_to_a_file_that_was_renamed() {
        let home = Home::new();
        home.row("k1", "root", "todo.md", "file");
        let path = format!("sessions/p/{ONE}.jsonl");
        let old = home.line(1, "assistant", "demo", "First", Some("todo.md"));
        write(home.root(), &path, &old);
        home.run().await;
        home.backend.rows.borrow_mut()[0].name = "old.md".into();
        let new = home.line(2, "user", "demo", &"word ".repeat(LONG / 5), None)
            + &home.line(3, "user", "demo", "Second", None)
            + &home.line(4, "assistant", "demo", "Changed", Some("todo.md"));
        write(home.root(), &path, &(old + &new));
        home.run().await;
        let keys = |part: &str| {
            let held = home.backend.held.borrow();
            let files = &held[&(conversation_key(ONE), part.to_owned())]["files"];
            let files = files.as_array().unwrap().iter();
            files
                .map(|file| file["key"].to_string())
                .collect::<String>()
        };
        assert_eq!((&*keys("t0001"), &*keys("t0002")), ("\"k1\"", ""));
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
        home.row("k2", "root", "todo.md", "file");
        home.run().await;
        assert_eq!((&*keys("t0001"), &*keys("t0002")), ("\"k1\"", "\"k2\""));
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn removals_need_no_map() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "Secret", "Hello")]);
        home.run().await;
        home.make_private("Secret");
        home.session(TWO, &[(2, "user", "demo", "Other")]);
        home.backend
            .fails(|tool, _| (tool == "map").then(|| error("SERVICE_ERROR")));
        let now = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, _) = home.run_as(Asked::default(), now).await;
        assert!(told.unwrap_err().to_string().contains("map"));
        assert_eq!((summary.removed_parts, summary.sent.parts), (1, 0));
        let mut left = 3;
        home.backend.fails(move |tool, _| {
            left -= i32::from(tool == "map" && left > 0);
            (tool == "map" && left > 0).then(|| error("MCP_BUSY"))
        });
        assert_eq!(home.run().await.sent.parts, 1);

        // Without the map a part differs by its links. It goes too when it stands behind
        // a new cut, and otherwise it stays.
        home.row("f0", "root", "demo", "folder");
        home.row("k1", "f0", "a.md", "file");
        let long = "word ".repeat(LONG / 5);
        let text = format!("planted-value-1 {long}");
        let lines = home.line(3, "user", "demo", &text, None)
            + &home.line(4, "user", "demo", "Behind it", None)
            + &home.line(5, "assistant", "demo", "Changed", Some("demo/a.md"));
        write(home.root(), &format!("sessions/p/{THREE}.jsonl"), &lines);
        home.run().await;
        assert_eq!(home.backend.parts(THREE), 2);
        home.name_secrets("KEY=planted-value-1\n");
        home.backend
            .fails(|tool, _| (tool == "map").then(|| error("SERVICE_ERROR")));
        home.backend.told();
        let now = settings_of(&serde_yaml_of(&home.settings));
        home.run_as(Asked::default(), now).await.0.unwrap_err();
        assert_eq!(home.backend.told(), ["-t0001,t0002"]);
        *home.backend.on.borrow_mut() = None;
        home.run().await;
        assert_eq!(home.backend.parts(THREE), 2);
    }

    /// The map cannot be read in the run that takes the value out, and the setting is gone
    /// after it. The text gets shorter, so the second value moves into the first part, and the
    /// part that is stored with it has nothing to take out any more.
    #[tokio::test(start_paused = true)]
    async fn what_was_taken_out_without_a_map_stays_out() {
        let mut home = Home::new();
        let long = "word ".repeat(LONG / 5);
        let one = "planted-value-1-".repeat(6);
        let first = format!("{one} ").repeat(LONG / 97);
        let said = [
            (1, "user", "demo", &*first),
            (2, "user", "demo", "And planted-value-2"),
            (3, "assistant", "demo", &*long),
            (4, "user", "demo", "Behind it"),
        ];
        home.session(ONE, &said);
        home.run().await;
        assert_eq!(home.backend.parts(ONE), 3);
        assert!(home.backend.text(ONE, "t0002").contains("planted-value-2"));
        home.name_secrets(&format!("A={one}\nB=planted-value-2\n"));
        home.backend
            .fails(|tool, _| (tool == "map").then(|| error("SERVICE_ERROR")));
        let now = settings_of(&serde_yaml_of(&home.settings));
        home.run_as(Asked::default(), now).await.0.unwrap_err();
        let held = json!(home.backend.held.borrow().values().collect::<Vec<_>>());
        assert!(!held.to_string().contains("planted"), "{held}");
        *home.backend.on.borrow_mut() = None;
        home.settings.secrets.clear();
        home.run().await;
        assert_eq!(home.backend.parts(ONE), 2);
        let held = json!(home.backend.held.borrow().values().collect::<Vec<_>>());
        assert!(!held.to_string().contains("planted"), "{held}");
    }

    /// Of a private folder, a secret and a file of secrets, in each place of a session.
    #[tokio::test]
    async fn no_request_and_no_output_holds_the_planted_words() {
        let mut home = Home::new();
        home.make_private("Hushhush");
        write(home.root(), "app/planted.env", "KEY=planted-value-1\n");
        std::fs::set_permissions(
            home.root().join("app/planted.env"),
            PermissionsExt::from_mode(0o600),
        )
        .unwrap();
        home.settings.secrets.push("app/planted.env".into());
        let text = "It is planted-value-1 in ~/Hushhush/a.md, and password: planted-value-2";
        let mut lines = home.line(1, "user", "demo", text, None);
        lines += &home.line(2, "assistant", "demo", "Done", Some("Hushhush/b.md"));
        lines += &json!({"type": "custom-title", "customTitle": text}).to_string();
        lines += "\n{\"type\": \"planted type!\"}\n";
        lines = lines.replace("\"main\"", &json!(text).to_string());
        write(home.root(), &format!("sessions/p/{ONE}.jsonl"), &lines);
        write(
            home.root(),
            &format!("sessions/p/{TWO}.jsonl"),
            "planted-value-1\n",
        );
        let settings = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, lines) = home.run_as(Asked::default(), settings).await;
        // The broken file is told, and the other one went in.
        assert_eq!((summary.refused, summary.sent.parts), (1, 1));
        assert!(lines.contains(&format!("Not read: {TWO}")), "{lines}");
        assert!(summary.taken_out.named_secrets >= 1 && summary.taken_out.private_paths >= 1);
        let calls = json!(home.backend.calls.borrow().clone()).to_string();
        let summary = serde_json::to_string(&summary).unwrap();
        let state = std::fs::read_to_string(home.identity.path().join("conversations.json"));
        for output in [
            calls,
            lines,
            summary,
            state.unwrap(),
            format!("{:#}", told.unwrap_err()),
        ] {
            assert!(!output.contains("planted-value"), "{output}");
            assert!(!output.contains("Hushhush"), "{output}");
        }
    }

    #[tokio::test]
    async fn a_link_outlives_a_renamed_file_and_not_one_that_left_the_map() {
        let home = Home::new();
        home.row("f0", "root", "demo", "folder");
        home.row("k1", "f0", "a.rs", "file");
        let line = home.line(1, "assistant", "demo", "Changed", Some("demo/a.rs"));
        write(home.root(), &format!("sessions/p/{ONE}.jsonl"), &line);
        home.run().await;
        let files = |home: &Home| {
            let held = home.backend.held.borrow();
            held.values().next().unwrap()["files"].clone()
        };
        assert_eq!(files(&home)[0]["key"], "k1");
        home.backend.told();

        home.backend.rows.borrow_mut()[1].name = "b.rs".into();
        home.run().await;
        assert!(home.backend.told().is_empty());
        home.backend.rows.borrow_mut()[1].present = false;
        home.run().await;
        assert!(home.backend.told().is_empty());

        home.backend.rows.borrow_mut().pop();
        home.run().await;
        assert_eq!(home.backend.told(), ["+t0001"]);
        assert_eq!(files(&home), json!([]));
    }

    #[tokio::test(start_paused = true)]
    async fn a_part_that_fails_keeps_no_other_from_its_turn() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.session(TWO, &[(9, "user", "demo", "Other")]);
        home.backend.fails(|_, call| {
            (call["part"] == "t0002" && call["body"].is_object()).then(|| error("SERVICE_ERROR"))
        });
        let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.unwrap_err().to_string().contains("1 calls failed"));
        assert_eq!((summary.failed, summary.sent.parts), (1, 3));
        assert!(
            lines.contains(&format!("Failed: {ONE} t0002: SERVICE_ERROR")),
            "{lines}"
        );
        // What did not go in is not taken for held.
        *home.backend.on.borrow_mut() = None;
        assert_eq!(home.run().await.sent.parts, 1);
    }

    /// The id of a conversation of this number.
    fn numbered(n: u32) -> String {
        format!("4444444{n}-4444-4444-8444-444444444444")
    }

    /// Six full parts that fail the same way on every run.
    #[tokio::test(start_paused = true)]
    async fn parts_that_always_fail_do_not_hold_up_a_newer_conversation() {
        let home = Home::new();
        let long = "word ".repeat(LONG / 5);
        let said: Vec<(u32, &str, &str, &str)> = (0..6)
            .flat_map(|n| {
                [
                    (2 * n, "user", "demo", "And now?"),
                    (2 * n + 1, "assistant", "demo", &*long),
                ]
            })
            .collect();
        home.session(ONE, &said);
        home.session(TWO, &[(50, "user", "demo", "Other")]);
        let bad = conversation_key(ONE);
        home.backend.fails(move |_, call| {
            (call["conversation"] == *bad && call["body"].is_object())
                .then(|| error("SERVICE_ERROR"))
        });
        let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.is_err());
        assert_eq!(summary.failed, u64::from(MAX_FAILED_PARTS));
        assert!(
            lines.contains(&format!("{ONE}: {MAX_FAILED_PARTS} parts")),
            "{lines}"
        );
        assert_eq!(home.backend.parts(TWO), 1);
        // The next run begins with the parts that had no turn.
        let of_bad = |calls: Vec<String>| calls.into_iter().filter(|call| call.starts_with('+'));
        assert_eq!(
            of_bad(home.backend.told()).collect::<Vec<_>>(),
            ["+t0001", "+t0002", "+t0003", "+t0001"]
        );
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.is_err());
        assert_eq!(
            of_bad(home.backend.told()).collect::<Vec<_>>(),
            ["+t0004", "+t0005", "+t0006"]
        );
        home.session(THREE, &[(51, "user", "demo", "New")]);
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.is_err());
        assert_eq!(home.backend.parts(THREE), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn several_conversations_that_fail_in_a_row_stop_the_run() {
        let home = Home::new();
        for n in 0..MAX_FAILED_TALKS + 2 {
            home.session(&numbered(n), &[(n, "user", "demo", "Other")]);
        }
        home.backend
            .fails(|tool, _| (tool == "put").then(|| error("SERVICE_ERROR")));
        let (told, summary, _) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.unwrap_err().to_string().contains("in a row"));
        assert_eq!(summary.failed, u64::from(MAX_FAILED_TALKS));
        // When only the first ones go on to fail, the next run has the others before them.
        let bad: Vec<String> = (0..MAX_FAILED_TALKS)
            .map(|n| conversation_key(&numbered(n)))
            .collect();
        home.backend.fails(move |tool, call| {
            (tool == "put" && bad.iter().any(|key| call["conversation"] == **key))
                .then(|| error("SERVICE_ERROR"))
        });
        let (told, summary, _) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.is_err());
        assert_eq!(summary.sent.conversations, 2);
    }

    /// Also a part that was stored before and changed since is behind the others then.
    #[tokio::test(start_paused = true)]
    async fn a_changed_part_that_failed_comes_last() {
        let home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        home.run().await;
        home.session(
            ONE,
            &[(1, "user", "demo", "Hello"), (2, "user", "demo", "More")],
        );
        home.backend
            .fails(|_, call| call["body"].is_object().then(|| error("SERVICE_ERROR")));
        let (told, ..) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(told.is_err());
        *home.backend.on.borrow_mut() = None;
        home.session(TWO, &[(9, "user", "demo", "Other")]);
        home.backend.told();
        home.run().await;
        let calls = home.backend.calls.borrow();
        assert_eq!(calls[0].1["conversation"], conversation_key(TWO));
        assert_eq!(
            calls.last().unwrap().1["conversation"],
            conversation_key(ONE)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn each_removal_is_tried_and_new_talks_are_sent() {
        let mut home = Home::new();
        for n in 0..9 {
            home.session(&numbered(n), &[(n, "user", "Diary", "Dear diary")]);
        }
        home.run().await;
        home.make_private("Diary");
        home.session(ONE, &[(30, "user", "demo", "Other")]);
        home.backend.told();
        // The last one that is asked for is the only one that goes.
        let mut left = 8;
        home.backend.fails(move |tool, call| {
            let fails = tool == "forget" && call["dry_run"] == false && left > 0;
            left -= i32::from(fails);
            fails.then(|| error("SERVICE_ERROR"))
        });
        let now = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, _) = home.run_as(Asked::default(), now).await;
        assert!(told.unwrap_err().to_string().contains("8 calls failed"));
        assert_eq!((summary.removed_parts, summary.sent.parts), (1, 1));
        *home.backend.on.borrow_mut() = None;
        assert_eq!(home.run().await.removed_parts, 8);
    }

    /// What every other call would meet too.
    #[tokio::test(start_paused = true)]
    async fn a_run_ends_when_the_database_or_the_connection_is_away() {
        for (code, tool, calls) in [
            ("DATABASE_UNAVAILABLE", "put", BUSY_WAITS.len() + 1),
            ("DATABASE_UNAVAILABLE", "forget", BUSY_WAITS.len() + 1),
            ("ACCESS_DENIED", "put", 1),
            (TRANSPORT, "put", 2),
            (TRANSPORT, "forget", 3),
        ] {
            let mut home = Home::new();
            for n in 0..3 {
                home.session(&numbered(n), &[(n, "user", "Diary", "Hello")]);
            }
            if tool == "forget" {
                home.run().await;
                home.make_private("Diary");
            } else {
                home.session(ONE, &[(8, "user", "demo", "Hello")]);
            }
            home.backend.told();
            home.backend
                .fails(move |called, _| (called == tool).then(|| error(code)));
            let now = settings_of(&serde_yaml_of(&home.settings));
            let (told, ..) = home.run_as(Asked::default(), now).await;
            assert!(
                told.unwrap_err().to_string().contains(code),
                "{code} {tool}"
            );
            let sign = |call: &&(&str, Value)| call.0 == tool;
            assert_eq!(
                home.backend.calls.borrow().iter().filter(sign).count(),
                calls
            );
        }
    }

    /// The server answers so when another call held a lock or wrote the same rows.
    #[tokio::test(start_paused = true)]
    async fn a_conflict_is_tried_again_after_a_short_wait() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "Diary", "Hello")]);
        let once = |tool: &'static str| {
            let mut left = 1;
            move |called: &str, call: &Value| {
                let writes = call["body"].is_object() || call["dry_run"] == false;
                let fails = called == tool && writes && left > 0;
                left -= i32::from(fails);
                fails.then(|| error("CONFLICT"))
            }
        };
        let start = tokio::time::Instant::now();
        home.backend.fails(once("put"));
        assert_eq!(home.run().await.sent.parts, 1);
        home.make_private("Diary");
        home.backend.fails(once("forget"));
        assert_eq!(home.run().await.removed_parts, 1);
        assert_eq!(start.elapsed().as_secs(), 2);
        // One that does not end is a failure of this call alone.
        home.session(TWO, &[(2, "user", "demo", "a")]);
        home.session(THREE, &[(3, "user", "demo", "b")]);
        let bad = conversation_key(TWO);
        home.backend
            .fails(move |_, call| (call["conversation"] == *bad).then(|| error("CONFLICT")));
        let now = settings_of(&serde_yaml_of(&home.settings));
        let (told, summary, _) = home.run_as(Asked::default(), now).await;
        assert!(told.is_err());
        assert_eq!((summary.failed, summary.sent.parts), (1, 1));
    }

    /// `todo.md` is renamed and a new `todo.md` is made: what was said before belongs to
    /// the old file, and what is said now to the new one, also in one part.
    #[tokio::test]
    async fn a_new_file_at_an_old_place_gets_the_new_links() {
        for (length, parts) in [(LONG, 2), (10, 1)] {
            let home = Home::new();
            home.row("k1", "root", "todo.md", "file");
            let path = format!("sessions/p/{ONE}.jsonl");
            let old = home.line(1, "user", "demo", "First", None)
                + &home.line(
                    2,
                    "assistant",
                    "demo",
                    &"word ".repeat(length / 5),
                    Some("todo.md"),
                );
            write(home.root(), &path, &old);
            home.run().await;
            home.backend.rows.borrow_mut()[0].name = "old.md".into();
            home.row("k2", "root", "todo.md", "file");
            home.backend.told();
            // A part that was sent keeps its link.
            home.run().await;
            assert!(home.backend.told().is_empty());

            let new = home.line(3, "user", "demo", "Second", None)
                + &home.line(4, "assistant", "demo", "Changed", Some("todo.md"));
            write(home.root(), &path, &(old + &new));
            home.run().await;
            let sent = home.backend.told();
            assert!(
                sent.iter()
                    .all(|call| call.ends_with(&format!("t000{parts}"))),
                "{sent:?}"
            );
            let held: Vec<Vec<String>> = (home.backend.held.borrow().values())
                .map(|body| {
                    let files = body["files"].as_array().unwrap().iter();
                    files
                        .map(|file| file["key"].as_str().unwrap().to_owned())
                        .collect()
                })
                .collect();
            let whole = if parts == 2 {
                json!([["k1"], ["k2"]])
            } else {
                json!([["k1", "k2"]])
            };
            assert_eq!(json!(held), whole);
            home.run().await;
            assert!(home.backend.told().is_empty());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_busy_backend_and_a_lost_answer_are_waited_out() {
        let home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        let mut left = 3;
        home.backend.fails(move |tool, _| {
            left -= i32::from(tool == "put" && left > 0);
            (tool == "put" && left > 0).then(|| error("MCP_BUSY"))
        });
        *home.backend.lose_answers.borrow_mut() = 1;
        assert_eq!(home.run().await.sent.parts, 1);
        assert_eq!(
            home.backend.told(),
            ["dall", "?t0001", "?t0001", "?t0001", "+t0001", "?t0001"]
        );
    }

    #[tokio::test]
    async fn two_sessions_with_the_same_messages_send_each_once() {
        let home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        home.session(
            TWO,
            &[(1, "user", "demo", "Hello"), (2, "user", "demo", "More")],
        );
        home.run().await;
        let held = json!(home.backend.held.borrow().values().collect::<Vec<_>>()).to_string();
        assert_eq!(held.matches("Hello").count(), 1);
        assert_eq!(held.matches("More").count(), 1);
        // The state keeps it so when the first file is gone.
        home.delete(ONE);
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
    }

    #[test]
    fn only_session_files_of_a_project_folder_are_opened() {
        let home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        write(home.root(), &format!("sessions/{TWO}.jsonl"), "x");
        write(
            home.root(),
            &format!("sessions/p/{ONE}/subagents/{TWO}.jsonl"),
            "x",
        );
        write(home.root(), "sessions/p/notes.jsonl", "x");
        write(home.root(), &format!("sessions/p/{TWO}.json"), "x");
        write(home.root(), &format!("elsewhere/{THREE}.jsonl"), "x");
        std::os::unix::fs::symlink(
            home.root().join("elsewhere"),
            home.root().join("sessions/q"),
        )
        .unwrap();
        let (files, unread) = session_files(&home.root().join("sessions")).unwrap();
        let ids: Vec<&str> = files.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!((ids, unread), (vec![ONE], 1));
    }

    /// The same session under two folders: the longer one counts, and the folders of both.
    #[tokio::test]
    async fn a_session_in_two_folders_is_one() {
        let mut home = Home::new();
        home.session(
            ONE,
            &[(1, "user", "demo", "Hello"), (2, "user", "demo", "More")],
        );
        let copy = home.line(1, "user", "Secret", "Hello", None);
        write(home.root(), &format!("sessions/q/{ONE}.jsonl"), &copy);
        assert_eq!(home.run().await.sent.parts, 1);
        assert!(home.backend.text(ONE, "t0001").contains("More"));
        home.make_private("Secret");
        home.run().await;
        assert_eq!(home.backend.parts(ONE), 0);
    }

    fn marked(home: &Home) -> Vec<String> {
        home.backend.marks.borrow().iter().cloned().collect()
    }

    /// The owner's ruling: one row with the id, for the forget that the person asked for,
    /// and for nothing that the settings take out.
    #[tokio::test]
    async fn only_a_forget_of_the_person_leaves_a_mark() {
        let mut home = Home::new();
        long_talk(&home, ONE);
        home.session(TWO, &[(20, "user", "Secret/x", "Hello")]);
        home.run().await;
        take_out(&home, ONE).await.unwrap();
        home.make_private("Secret");
        home.run().await;
        assert_eq!(home.backend.parts(TWO), 0);
        assert_eq!(marked(&home), [conversation_key(ONE)]);
    }

    /// Private comes first: the id of such a conversation stays nowhere but here.
    #[tokio::test]
    async fn a_forget_of_a_private_conversation_leaves_no_mark() {
        let mut home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.make_private("demo");
        take_out(&home, ONE).await.unwrap();
        home.run().await;
        assert_eq!((home.backend.parts(ONE), marked(&home)), (0, vec![]));
        assert_eq!(
            home.state().conversations[&conversation_key(ONE)].mark,
            Mark::Forgotten
        );
    }

    /// A session that goes on from a forgotten one goes with it, and gets a mark too,
    /// unless the settings hold it as private.
    #[tokio::test]
    async fn a_continuation_is_marked_unless_it_is_private() {
        let mut home = Home::new();
        home.session(ONE, &[(1, "user", "demo", "Hello")]);
        home.run().await;
        take_out(&home, ONE).await.unwrap();
        home.make_private("Secret");
        let hello = (1, "user", "demo", "Hello");
        home.session(TWO, &[hello, (2, "user", "demo", "More")]);
        home.session(THREE, &[hello, (3, "user", "Secret", "planted")]);
        home.run().await;
        let mut both = [conversation_key(ONE), conversation_key(TWO)];
        both.sort();
        assert_eq!(marked(&home), both);
    }

    #[tokio::test]
    async fn after_a_lost_state_a_forgotten_conversation_is_not_sent() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        take_out(&home, ONE).await.unwrap();
        home.lose_the_state();
        // One that goes on from it, and was never sent.
        home.session(
            TWO,
            &[
                (6, "assistant", "demo", "Third answer"),
                (9, "user", "demo", "Something new"),
            ],
        );
        home.backend.told();
        let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_or_else(|error| panic!("{error:#}\n{lines}"));
        assert_eq!((summary.forgotten, summary.sent.parts), (2, 0));
        // No question about its parts, which would claim messages for it.
        let calls = home.backend.told();
        assert!(
            !calls.iter().any(|call| call.starts_with(['?', '+'])),
            "{calls:?}"
        );
        assert!(lines.contains(ONE) && lines.contains("--again"), "{lines}");
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 0));
        let (.., lines) = home.run_as(Asked::default(), Settings::default()).await;
        assert!(
            !lines.contains(ONE) && home.backend.told().is_empty(),
            "{lines}"
        );
    }

    /// A branch that was sent after the forget holds none of the forgotten messages, and
    /// gets none after a lost state.
    #[tokio::test]
    async fn after_a_lost_state_a_branch_takes_no_forgotten_message() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        take_out(&home, ONE).await.unwrap();
        let old = (1, "user", "demo", "First question");
        home.session(TWO, &[old, (12, "user", "demo", "A branch")]);
        home.run().await;
        home.lose_the_state();
        home.session(
            TWO,
            &[
                old,
                (12, "user", "demo", "A branch"),
                (13, "user", "demo", "It grew"),
            ],
        );
        home.run().await;
        let text = home.backend.text(TWO, "t0001");
        assert!(
            text.contains("It grew") && !text.contains("First"),
            "{text}"
        );
    }

    /// Only the first part of it is stored, which shows nothing of what came later.
    #[tokio::test]
    async fn after_a_lost_state_a_part_that_is_not_stored_keeps_no_forgotten_message() {
        let home = Home::new();
        long_talk(&home, ONE);
        let long = "x ".repeat(LONG);
        let own = (20, "user", "demo", long.as_str());
        home.session(TWO, &[own]);
        home.run().await;
        take_out(&home, ONE).await.unwrap();
        home.lose_the_state();
        let old = (1, "user", "demo", "First question");
        home.session(TWO, &[own, old, (21, "user", "demo", "Something new")]);
        home.run().await;
        let parts = home.backend.parts(TWO);
        let texts = (1..=parts).map(|n| home.backend.text(TWO, &format!("t{n:04}")));
        let text: String = texts.collect();
        assert!(text.contains("Something new") && !text.contains("First question"));
    }

    #[tokio::test]
    async fn again_lifts_the_mark_and_then_sends() {
        for state_is_lost in [false, true] {
            let home = Home::new();
            long_talk(&home, ONE);
            home.run().await;
            take_out(&home, ONE).await.unwrap();
            if state_is_lost {
                home.lose_the_state();
            }
            home.backend.told();
            home.again(ONE).await.unwrap();
            let calls = home.backend.told();
            let lift = calls.iter().position(|call| call == "^all").unwrap();
            let body = calls.iter().position(|call| call.starts_with('+')).unwrap();
            assert!(lift < body, "{calls:?}");
            assert_eq!(home.backend.parts(ONE), 3);
            assert!(marked(&home).is_empty());
        }
    }

    #[tokio::test]
    async fn a_dry_run_lifts_no_mark() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        take_out(&home, ONE).await.unwrap();
        home.backend.told();
        let asked = Asked {
            dry_run: true,
            again: Some(conversation_key(ONE)),
        };
        let (told, summary, _) = home.run_as(asked, Settings::default()).await;
        told.unwrap();
        assert_eq!(summary.sent.parts, 3);
        assert_eq!(home.backend.told(), ["dall"]);
        assert_eq!(marked(&home), [conversation_key(ONE)]);
    }

    /// The mark can come from another computer, after this one asked what is stored.
    #[tokio::test]
    async fn a_refused_put_is_taken_as_forgotten() {
        let home = Home::new();
        long_talk(&home, ONE);
        home.run().await;
        home.backend.held.borrow_mut().clear();
        home.backend
            .marks
            .borrow_mut()
            .insert(conversation_key(ONE));
        let path = home.root().join(format!("sessions/p/{ONE}.jsonl"));
        let mut text = std::fs::read_to_string(&path).unwrap();
        text += &home.line(7, "user", "demo", "Fourth question", None);
        std::fs::write(&path, text).unwrap();
        home.session(TWO, &[(20, "user", "demo", "Other")]);
        let (told, summary, lines) = home.run_as(Asked::default(), Settings::default()).await;
        told.unwrap_or_else(|error| panic!("{error:#}\n{lines}"));
        assert_eq!((summary.failed, summary.forgotten), (0, 1));
        assert_eq!(lines.matches("Kept out").count(), 1, "{lines}");
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (0, 1));
        let state = home.state();
        assert_eq!(
            state.conversations[&conversation_key(ONE)].mark,
            Mark::Forgotten
        );
        home.backend.told();
        home.run().await;
        assert!(home.backend.told().is_empty());
    }

    /// An older backend refuses the field, and says so as a fault of the protocol, which
    /// would end the run before the other removals.
    #[test]
    fn an_older_backend_is_told_clearly() {
        let refused = older_backend(ToolError {
            code: crate::mcp_client::RPC_ERROR.into(),
            message: "failed to deserialize parameters: unknown field `mark`, expected one of"
                .into(),
        });
        assert!(refused.message.contains("older"), "{refused}");
        assert!(matches!(ended(refused), Ended::Failed(_)));
        let other = older_backend(error(crate::mcp_client::RPC_ERROR));
        assert!(matches!(ended(other), Ended::Run(_)));
    }
}

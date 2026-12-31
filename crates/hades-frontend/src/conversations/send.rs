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
use super::state::{Known, KnownPart, State, StateFile};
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
        self.call("conversation_forget", arguments).await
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
    /// Of these, the ones that the settings keep on this computer.
    pub(crate) withheld: u64,
    /// Of these, the ones that the person took out before.
    pub(crate) forgotten: u64,
    /// Of these, the ones that could not be read.
    pub(crate) refused: u64,
    /// Folders of sessions that could not be looked into.
    pub(crate) unread_folders: u64,
    /// Records that this version does not know, and left out.
    pub(crate) unknown_records: u64,
    pub(crate) unchanged_parts: u64,
    /// Of a dry run: what a run would send.
    pub(crate) sent: Sent,
    /// Parts that the database held already, as an answer said.
    pub(crate) held_parts: u64,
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
    /// The key of a conversation that was taken out and is to come back.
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

/// The session of this conversation, if its file is here and can be read.
pub(crate) fn one_session(folder: &Path, key: &str) -> Option<Session> {
    let (files, _) = session_files(folder).ok()?;
    let of_key = files
        .into_iter()
        .filter(|(id, _)| conversation_key(id) == key);
    let read = of_key.filter_map(|(id, path)| read_session(open_session(&path).ok()?, &id).ok());
    read.max_by_key(|session| session.bytes_read)
}

/// Whether the settings keep a conversation of these folders on this computer. One
/// private folder among them is enough.
fn is_kept_back(cwds: &BTreeSet<String>, clean: &Cleaner) -> bool {
    cwds.iter().any(|cwd| clean.is_withheld(Path::new(cwd)))
}

/// The conversations of the sessions that may be sent, each with its parts.
pub(crate) struct Built<'a> {
    pub(crate) talks: Vec<(&'a Session, Vec<Part>)>,
    /// The keys of what the settings or the person keep here.
    withheld: BTreeSet<String>,
    forgotten: BTreeSet<String>,
    /// The ids of sessions whose file lost messages that the database holds.
    shorter: Vec<String>,
}

pub(crate) fn build<'a>(
    sessions: &'a [Session],
    state: &State,
    clean: &Cleaner,
    files: &MapFiles,
) -> Built<'a> {
    let mut withheld: BTreeSet<String> = BTreeSet::new();
    let mut forgotten: BTreeSet<String> = BTreeSet::new();
    for (key, known) in &state.conversations {
        if known.forgotten {
            forgotten.insert(key.clone());
        } else if is_kept_back(&known.cwd, clean) {
            withheld.insert(key.clone());
        }
    }
    let mut open = Vec::new();
    let mut back = Vec::new();
    let mut shorter = Vec::new();
    for session in sessions {
        let key = conversation_key(&session.id);
        if !forgotten.contains(&key) && is_kept_back(&session.cwds, clean) {
            withheld.insert(key.clone());
        }
        if forgotten.contains(&key) || withheld.contains(&key) {
            back.push((key, session));
        } else if state.conversations.get(&key).is_some_and(|known| {
            let there: HashSet<&String> = session.messages.iter().map(|m| &m.uuid).collect();
            !known.parts.is_empty() && !known.uuids.iter().all(|uuid| there.contains(uuid))
        }) {
            // Parts made of what is left would replace the ones that hold more. As when
            // the file is gone, what is stored stays.
            shorter.push(session.id.clone());
        } else {
            open.push((key, session));
        }
    }
    // A message belongs to one conversation: to the one that this computer knows it by,
    // else to one that is kept here, so that no other session that repeats it sends it,
    // and else to the earliest.
    let mut owners: HashMap<&str, &str> = HashMap::new();
    for (key, known) in &state.conversations {
        for uuid in &known.uuids {
            owners.entry(uuid).or_insert(key);
        }
    }
    for (key, session) in back.iter().chain(&open) {
        for message in &session.messages {
            owners.entry(&message.uuid).or_insert(key);
        }
    }
    let talks = open.iter().map(|(key, session)| {
        let known = state.conversations.get(key);
        let owned = |uuid: &str| owners.get(uuid).is_some_and(|owner| owner != key);
        let key_of = |message: &Message, path: &Path| files.key_of(message, path, known);
        (*session, parts_of(session, &owned, clean, &key_of))
    });
    let talks = talks.collect();
    Built {
        talks,
        withheld,
        forgotten,
        shorter,
    }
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

    /// The key of the file that a message names. A message that is in the database keeps
    /// the file it was linked to, also when that was renamed since, as long as the map
    /// holds it. Another one takes the file that is at the place now.
    fn key_of(&self, message: &Message, path: &Path, known: Option<&Known>) -> Option<String> {
        let before = || {
            let files = known?.files.get(path.to_str()?)?;
            let (_, key) = files.range(..=message.at.clone()).next_back()?;
            self.keys.contains(key).then(|| key.clone())
        };
        if known.is_some_and(|known| known.uuids.contains(&message.uuid)) {
            before().or_else(|| self.at(path))
        } else {
            self.at(path).or_else(before)
        }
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

/// One call, tried again as long as the backend is busy. Both calls can be made twice.
async fn patiently(call: impl AsyncFn() -> Result<Value, ToolError>) -> Result<Value, Ended> {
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
            let known = self.state.conversations.get_mut(key);
            let known = known.filter(|known| known.forgotten);
            let known = known.context("this conversation is not one that was taken out")?;
            let is_there = |session: &Session| conversation_key(&session.id) == *key;
            anyhow::ensure!(
                found.sessions.iter().any(is_there),
                "the session file of this conversation is gone or cannot be read"
            );
            known.forgotten = false;
        }
        let files = self
            .backend
            .map()
            .await
            .context("the map of the home folder")?;
        let files = MapFiles::new(self.place.root, files);
        let built = build(&found.sessions, self.state, &clean, &files);
        let is_here = |keys: &BTreeSet<String>| {
            let here = |session: &&Session| keys.contains(&conversation_key(&session.id));
            found.sessions.iter().filter(here).count() as u64
        };
        self.summary.withheld = is_here(&built.withheld);
        self.summary.forgotten = is_here(&built.forgotten);
        self.summary.refused += built.shorter.len() as u64;
        for id in &built.shorter {
            (self.tell)(&format!(
                "Not read: {id}: its file no longer holds messages that are in the database. What \
                 is stored stays as it is"
            ));
        }
        let removals = self.removals(&built, &clean);
        if asked.dry_run {
            self.would_do(&built, &removals);
            return Ok(());
        }
        // Before the first call: a run that is killed goes on with these marks.
        for session in &found.sessions {
            let key = conversation_key(&session.id);
            // Also when nothing new is sent of it: a folder that it went to since can
            // become private when the file is gone.
            if let Some(known) = self.state.conversations.get_mut(&key) {
                known.cwd.extend(session.cwds.iter().cloned());
            }
            if built.forgotten.contains(&key) {
                claim(self.state, &key, session);
            }
        }
        self.save()?;
        self.take_out(&built, removals).await?;
        self.send(&built, &files).await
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

    /// What this computer knows to be in the database and must go: by conversation, and
    /// `None` for all of it.
    fn removals(
        &self,
        built: &Built,
        clean: &Cleaner,
    ) -> BTreeMap<String, Option<BTreeSet<String>>> {
        let mut removals = BTreeMap::new();
        let parts = built.names();
        for (key, known) in &self.state.conversations {
            if built.keeps(key) {
                if !known.parts.is_empty() {
                    removals.insert(key.clone(), None);
                }
                continue;
            }
            let goes = |(name, part): &(&String, &KnownPart)| {
                let now = parts.get(key).map(|names| names.get(name.as_str()));
                // Made anew by the settings of now, and the same as what is stored.
                if now.flatten().is_some_and(|sha256| *sha256 == part.sha256) {
                    return false;
                }
                now.is_some_and(|now| now.is_none())
                    || part.folders.iter().any(|text| clean.names_private(text))
            };
            let names: BTreeSet<String> = known
                .parts
                .iter()
                .filter(goes)
                .map(|(name, _)| name.clone())
                .collect();
            if !names.is_empty() {
                removals.insert(key.clone(), Some(names));
            }
        }
        removals
    }

    fn would_do(&mut self, built: &Built, removals: &BTreeMap<String, Option<BTreeSet<String>>>) {
        for (key, names) in removals {
            let known = &self.state.conversations[key];
            let count = names.as_ref().map_or(known.parts.len(), BTreeSet::len);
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

    /// Everything that must go, before anything is sent. A removal that fails keeps no
    /// other from its turn, however many they are.
    async fn take_out(
        &mut self,
        built: &Built<'_>,
        mut removals: BTreeMap<String, Option<BTreeSet<String>>>,
    ) -> anyhow::Result<()> {
        let mut whole = true;
        // This file is new, or it was lost. Then the database can hold what is not known
        // here: a conversation that became private, or more parts than there are now.
        if !self.state.swept {
            for key in built.withheld.iter().chain(&built.forgotten) {
                removals.insert(key.clone(), None);
            }
            let names = built.names();
            for (session, _) in &built.talks {
                let key = conversation_key(&session.id);
                let held = match self.held(&key).await {
                    Ok(reply) => reply,
                    Err(why) => {
                        self.failed(why, &session.id)?;
                        whole = false;
                        continue;
                    }
                };
                let held = held["keys"].as_array().into_iter().flatten();
                let old: BTreeSet<String> = held
                    .filter_map(Value::as_str)
                    .filter(|name| {
                        names
                            .get(&key)
                            .is_some_and(|names| !names.contains_key(name))
                    })
                    .map(str::to_owned)
                    .collect();
                if !old.is_empty() {
                    let all = removals.entry(key).or_insert_with(|| Some(BTreeSet::new()));
                    if let Some(names) = all {
                        names.extend(old);
                    }
                }
            }
        }
        for (key, names) in removals {
            let calls: Vec<Value> = match &names {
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
                        let known = self.state.conversations.get(&key);
                        let id = known.map_or(&key, |known| &known.session).clone();
                        self.failed(why, &id)?;
                        whole = false;
                        continue;
                    }
                };
                self.summary.removed_parts += reply["parts"].as_u64().unwrap_or(0);
                self.summary.links_to_removed += links_in(&reply);
                if let Some(known) = self.state.conversations.get_mut(&key) {
                    match call["parts"].as_array() {
                        None => {
                            known.parts.clear();
                            known.files.clear();
                        }
                        Some(names) => {
                            for name in names.iter().filter_map(Value::as_str) {
                                known.parts.remove(name);
                            }
                        }
                    }
                }
                self.save()?;
            }
        }
        if whole && !self.state.swept {
            self.state.swept = true;
            self.save()?;
        }
        Ok(())
    }

    /// What the database holds of this conversation.
    async fn held(&self, key: &str) -> Result<Value, Ended> {
        let call = json!({"conversation": key, "dry_run": true});
        question(async || self.backend.forget(call.clone()).await).await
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
            for part in &new {
                let held = known.parts.entry(part.part.clone()).or_default();
                held.folders.extend(part.folders.iter().cloned());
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
                    let Some(key) = files.key_of(message, Path::new(&file.path), Some(&before))
                    else {
                        continue;
                    };
                    let held = before.files.get(&file.path);
                    if linked.contains(key.as_str())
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
                let stored = match self.one(part).await? {
                    Ok(stored) => stored,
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
                known.uuids.extend(part.uuids.iter().cloned());
                let now = KnownPart {
                    sha256: part.sha256.clone(),
                    folders: part.folders.clone(),
                    failed: false,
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

    /// Store one part. The answer says whether it was new to the database.
    async fn one(&self, part: &Part) -> anyhow::Result<Result<bool, Ended>> {
        // Someone can have made a folder private while the run goes on.
        let now = (self.place.now)()?;
        anyhow::ensure!(
            now == *self.place.settings,
            "the settings file changed while the run went on. Nothing more was sent, and the \
             next run goes by the new settings"
        );
        let asked = json!({
            "conversation": part.conversation, "part": part.part, "sha256": part.sha256,
        });
        let ask = async || self.backend.put(asked.clone()).await;
        let known = self.state.conversations.get(&part.conversation);
        let known = known.and_then(|known| known.parts.get(&part.part));
        if known.is_none_or(|known| known.sha256.is_empty()) {
            match question(&ask).await {
                Ok(reply) if reply["held"] == true => return Ok(Ok(false)),
                Ok(_) => {}
                Err(why) => return Ok(Err(why)),
            }
        }
        let mut whole = asked.clone();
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
            Err(Ended::Failed(error)) if error.code == TRANSPORT => match question(&ask).await {
                Ok(reply) if reply["held"] == true => Ok(true),
                Err(Ended::Run(lost)) => Err(Ended::Run(lost)),
                _ => Err(Ended::Failed(error)),
            },
            Err(why) => Err(why),
        })
    }
}

impl Built<'_> {
    pub(crate) fn withheld(&self, key: &str) -> bool {
        self.withheld.contains(key)
    }

    pub(crate) fn forgotten(&self, key: &str) -> bool {
        self.forgotten.contains(key)
    }

    fn keeps(&self, key: &str) -> bool {
        self.withheld(key) || self.forgotten(key)
    }

    /// The names of the parts of each conversation, with their hashes.
    fn names(&self) -> HashMap<String, BTreeMap<&str, &str>> {
        let mut names = HashMap::new();
        for (session, parts) in &self.talks {
            let of = parts
                .iter()
                .map(|part| (part.part.as_str(), part.sha256.as_str()))
                .collect();
            names.insert(conversation_key(&session.id), of);
        }
        names
    }
}

/// The links that somebody made to what a removal took.
pub(crate) fn links_in(reply: &Value) -> u64 {
    let links = reply["links"].as_object();
    links.map_or(0, |links| links.values().filter_map(Value::as_u64).sum())
}

/// Note the messages of a session as the ones of this conversation, without those that
/// another one has already.
fn claim(state: &mut State, key: &str, session: &Session) {
    let others = state
        .conversations
        .iter()
        .filter(|(other, _)| *other != key);
    let others: HashSet<&String> = others.flat_map(|(_, known)| &known.uuids).collect();
    let uuids = session.messages.iter().map(|message| &message.uuid);
    let own: Vec<String> = uuids
        .filter(|uuid| !others.contains(uuid))
        .cloned()
        .collect();
    let known = state.conversations.entry(key.to_owned()).or_default();
    known.uuids.extend(own);
}

/// Take one conversation out for good, or say what would go.
///
/// The mark that it stays out comes before the removal. A run that ends between the two
/// is finished by the next one, and never brings the conversation back.
pub(crate) async fn forget<B: TalkBackend>(
    backend: &B,
    key: &str,
    session: Option<&Session>,
    write: Option<(&mut State, &StateFile)>,
) -> anyhow::Result<Value> {
    let call = json!({"conversation": key, "dry_run": write.is_none()});
    let make = async || backend.forget(call.clone()).await;
    let told = |ended| {
        let (Ended::Failed(error) | Ended::Run(error)) = ended;
        anyhow::Error::new(error).context("conversation_forget")
    };
    let Some((state, file)) = write else {
        return patiently(make).await.map_err(told);
    };
    let known = state.conversations.entry(key.to_owned()).or_default();
    known.forgotten = true;
    if let Some(session) = session {
        known.session.clone_from(&session.id);
        known.cwd.extend(session.cwds.iter().cloned());
        claim(state, key, session);
    }
    file.write(state)?;
    let reply = patiently(make).await.map_err(told)?;
    if let Some(known) = state.conversations.get_mut(key) {
        known.parts.clear();
        known.files.clear();
    }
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
    }

    impl Fake {
        fn met(&self, tool: &'static str, call: &Value) -> Result<(), ToolError> {
            self.calls.borrow_mut().push((tool, call.clone()));
            let error = self.on.borrow_mut().as_mut().and_then(|on| on(tool, call));
            error.map_or(Ok(()), Err)
        }

        /// The calls since the last look: `?` a question, `+` a body, `-` a removal, `d` a
        /// dry removal, each with its part.
        fn told(&self) -> Vec<String> {
            let one = |(tool, call): (&str, Value)| {
                let sign = match tool {
                    "put" if call["body"].is_null() => "?",
                    "put" => "+",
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
            Ok(
                json!({"conversation": call["conversation"], "parts": names.len(), "keys": names,
                      "links": {"kg_a_edges": names.len()}, "removed": removed}),
            )
        }

        async fn map(&self) -> anyhow::Result<Stored> {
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
        assert!(
            !home
                .state()
                .conversations
                .contains_key(&conversation_key(ONE))
        );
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
            // Open again: it comes back when its file is there.
            home.settings = Settings::default();
            home.run().await;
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
        // The two removals come in the order of the keys, which are hashes.
        let mut told = home.backend.told();
        told[1..3].sort();
        assert_eq!(told, ["dall", "-all", "-t0002,t0003", "?t0001", "+t0001"]);
        assert_eq!((home.backend.parts(ONE), home.backend.parts(TWO)), (1, 0));

        home.lose_the_state();
        let summary = home.run().await;
        assert_eq!((summary.held_parts, summary.sent.parts), (1, 0));
        assert!(!home.backend.told().iter().any(|call| call.starts_with('+')));
        assert!(home.state().swept);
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
        let reply = forget(&home.backend, &key, None, None).await.unwrap();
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
        let key = conversation_key(id);
        let session = one_session(&home.root().join("sessions"), &key);
        forget(
            &home.backend,
            &key,
            session.as_ref(),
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
        // Another session goes on from it and repeats its messages.
        home.session(
            TWO,
            &[
                (1, "user", "demo", "First question"),
                (9, "user", "demo", "Something new"),
            ],
        );
        let summary = home.run().await;
        assert_eq!((summary.forgotten, home.backend.parts(ONE)), (1, 0));
        let text = home.backend.text(TWO, "t0001");
        assert!(text.contains("Something new") && !text.contains("First"));

        let again = |id: &str| Asked {
            dry_run: false,
            again: Some(conversation_key(id)),
        };
        let (told, ..) = home.run_as(again(TWO), Settings::default()).await;
        assert!(told.unwrap_err().to_string().contains("taken out"));
        let (told, ..) = home.run_as(again(ONE), Settings::default()).await;
        told.unwrap();
        assert_eq!(home.backend.parts(ONE), 3);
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
        assert!(home.backend.told().is_empty());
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
        assert!(home.backend.told().is_empty());
        assert_eq!(home.state(), before);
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
}

//! One run of the mapper against the backend (g13 step 1): read the stored map,
//! compare it with the walk, and send the difference in batches.

use std::collections::HashMap;

use anyhow::Context;
use serde::Serialize;
use serde_json::{Value, json};

use super::diff::{Kept, Plan, diff, hash_candidates};
use super::open::{open_entry, open_root};
use super::settings::Settings;
use super::upload::hash;
use super::walk::{Kind, Skipped, Walk};
use super::wire::{RowKind, Stored, StoredRow, read_page};
use crate::mcp_client::{McpClient, ToolError};

/// Rows in one page: the most that `home_list` gives.
const PAGE_ROWS: u32 = 2_000;

/// How often a run meets a map that another run has changed before it stops.
const MAX_CONFLICTS: u32 = 3;

/// How many rows a run can always take off the map. A map with a handful of
/// entries may lose most of them without a question.
const SMALL_REMOVAL: u64 = 4;

/// Whether a run takes so much off the map that it is more likely a mistake: more
/// than half of it, or anything at all when the mapped folder is empty.
///
/// Both numbers are without the rows that the settings make private or closed.
/// Privacy wins over this stop: a name that is private now must not stay because
/// nobody reads the log of a timer. A row that only loses its mark counts.
fn is_large_removal(gone: u64, present: u64, empty: bool) -> bool {
    (gone > SMALL_REMOVAL && gone > present / 2) || (empty && gone > 0)
}

/// Whether the settings take back so much that it can be a slip in them: more than half
/// of the files that were read, or this many.
///
/// The person is told, and the run goes on: privacy wins over a question.
fn is_large_taking_back(files: u64, read: u64) -> bool {
    const MANY: u64 = 100;
    files >= MANY || is_large_removal(files, read, false)
}

/// What a plan takes away, of which the large removal is judged: the rows that go
/// for another reason than private and closed, and the present rows without those.
fn judged_removal(plan: &Plan, stored: &Stored) -> (u64, u64) {
    let present = stored.rows.iter().filter(|row| row.present).count() as u64;
    let mut ops = Ops::default();
    ops.count(&plan.ops);
    let gone = ops.gone - plan.by_settings - plan.gone_before;
    (gone, present - plan.by_settings)
}

/// Whether a run with this plan stops before it sends anything, unless the large
/// removal is accepted.
pub(crate) fn would_stop(walk: &Walk, plan: &Plan, stored: &Stored) -> bool {
    let (gone, present) = judged_removal(plan, stored);
    // One entry is the mapped folder itself.
    is_large_removal(gone, present, walk.entries.len() <= 1)
}

/// What the person is told then, after "it would".
fn large_removal(gone: u64, present: u64, by_settings: u64) -> String {
    let others = match by_settings {
        0 => String::new(),
        _ => format!(
            " (and {by_settings} more that your settings make private or closed, which alone \
             would stop nothing)"
        ),
    };
    format!(
        "take {gone} of the {present} folders and files off the stored map{others}. That is \
         right only if they are meant to go. Likely causes: a disk or a network folder that is \
         not mounted now, a --root that is not the folder mapped before, a large folder that \
         was deleted or is ignored now, or an entry of mapped that is misspelled. If it is meant, add --allow-large-removal"
    )
}

/// The calls of this module. A trait, so that a test sees every request.
pub(crate) trait MapBackend {
    /// The arguments of one `home_list`.
    async fn list(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The arguments of one `home_apply`.
    async fn apply(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The arguments of one `home_choose`.
    async fn choose(&self, arguments: Value) -> Result<Value, ToolError>;
    /// One page of the chosen files.
    async fn chosen(&self, cursor: Option<String>) -> Result<Value, ToolError>;
    /// The arguments of one `home_put`.
    async fn put(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The arguments of one `home_ingest`.
    async fn ingest(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The state of a job, from `ingest_status`.
    async fn job(&self, job_id: &str) -> Result<Value, ToolError>;
    /// The arguments of one `home_forget`.
    async fn forget(&self, arguments: Value) -> Result<Value, ToolError>;
}

impl MapBackend for McpClient {
    async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_list", arguments).await
    }

    async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_apply", arguments).await
    }

    async fn choose(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_choose", arguments).await
    }

    async fn chosen(&self, cursor: Option<String>) -> Result<Value, ToolError> {
        let mut arguments = json!({"chosen": true, "limit": PAGE_ROWS, "paths": false});
        if let Some(cursor) = cursor {
            arguments["cursor"] = json!(cursor);
        }
        self.call("home_list", arguments).await
    }

    async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_put", arguments).await
    }

    async fn ingest(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_ingest", arguments).await
    }

    async fn job(&self, job_id: &str) -> Result<Value, ToolError> {
        self.call("ingest_status", json!({"job_id": job_id})).await
    }

    async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_forget", arguments).await
    }
}

/// What a run did, in numbers. It is the command's output on stdout, and holds
/// no name.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Summary {
    pub walked: Walked,
    pub skipped: SkippedCounts,
    pub rules: Rules,
    /// The present rows of the stored map after the run.
    pub stored: u64,
    pub sent: Sent,
    /// Only in a dry run: the ops that a real one would have sent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub would_send: Option<Ops>,
    /// Only in a dry run: whether a real one would stop, because it would take
    /// too much off the map.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub would_stop: Option<bool>,
    /// Only in a dry run: a real one would stop, unless enough of the files that it
    /// opens first are missing ones at a new place. A dry run opens none, so
    /// `would_stop` is left out then.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub stop_depends_on_bytes: bool,
    /// Only in a dry run: how many files that the backend has read would lose what was
    /// read of them, because the settings make them private or closed now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub would_take_back: Option<u64>,
    /// Why it would, for the person's screen.
    #[serde(skip)]
    pub stop_text: String,
    /// The rows that stay as they are, because their folder could not be read.
    pub kept: u64,
    /// The folders that hold them. They have names, so they go to the person's
    /// screen and not to stdout.
    #[serde(skip)]
    pub kept_in: Vec<Kept>,
    /// The files that were read on this computer, to know a file again that is at a
    /// new place.
    pub hashed: Hashed,
    /// Whether the backend may still hold copies of files that this run took off the
    /// map. It goes on removing them by itself.
    pub copies_left: bool,
    /// What the backend removed because the settings make it private or closed now.
    pub taken_back: TakenBack,
    /// How many files the backend has read that are gone for the map: deleted, or moved
    /// or hidden to where it does not look. What was read of them stays in the graph
    /// until the person runs `map forget`.
    pub gone_and_read: u64,
    /// Whether it may still hold something that it read from such a file. It goes on
    /// removing it by itself.
    pub readings_left: bool,
    /// Whether what somebody wrote about such a file may still hold a part of its name.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub names_left: bool,
    /// Bytes of file content. The map pass sends none, so nothing adds to it. An
    /// upload has a count of its own.
    pub content_bytes_sent: u64,
    pub revision: u64,
    pub dry_run: bool,
}

/// What a run hashed. The hashes stay on this computer.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Hashed {
    /// In a dry run, which opens no file, how many a real one would open.
    pub files: u64,
    pub bytes: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct TakenBack {
    /// Files of which the backend had read the content.
    pub readings: u64,
    /// Links that a person or an agent had made to them. They point at nothing now.
    pub links_cut: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Walked {
    /// Without the mapped folder itself, closed ones included.
    pub folders: u64,
    /// Links included.
    pub files: u64,
    pub links: u64,
    pub closed: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct SkippedCounts {
    pub not_utf8: u64,
    pub special: u64,
    pub vanished: u64,
    pub name_too_long: u64,
}

/// Rule lines that were not read as a rule, and what the person was told.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Rules {
    pub left_out: u64,
    pub notices: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct Ops {
    pub add: u64,
    #[serde(rename = "move")]
    pub moves: u64,
    pub change: u64,
    pub gone: u64,
    pub back: u64,
}

impl Ops {
    fn count(&mut self, ops: &[Value]) {
        for op in ops {
            match op["op"].as_str() {
                Some("add") => self.add += 1,
                Some("move") => self.moves += 1,
                Some("change") => self.change += 1,
                Some("gone") => self.gone += 1,
                Some("back") => self.back += 1,
                _ => {}
            }
        }
    }
}

/// Folders and files of the applied ops. A file that the settings take off goes
/// with a folder or with a rule, and is not counted.
#[derive(Debug, Default, PartialEq)]
pub struct Kinds {
    pub folders_on: u64,
    pub files_on: u64,
    pub folders_off: u64,
    pub files_off: u64,
}

impl Kinds {
    fn count(&mut self, ops: &[Value], rows: &HashMap<&str, &StoredRow>) {
        for op in ops {
            let row = op["key"].as_str().and_then(|key| rows.get(key));
            let folder = row.map(|row| row.kind == RowKind::Folder);
            let count = match op["op"].as_str() {
                Some("add") if op["node"]["kind"] == "folder" => &mut self.folders_on,
                Some("add") => &mut self.files_on,
                Some("back") if folder == Some(true) => &mut self.folders_on,
                Some("back") => &mut self.files_on,
                Some("gone") if !row.is_some_and(|row| row.present) => continue,
                Some("gone") if folder == Some(true) => &mut self.folders_off,
                Some("gone") if op.get("reason").is_none() => &mut self.files_off,
                _ => continue,
            };
            *count += 1;
        }
    }
}

/// The ops of the batches that were applied.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Sent {
    #[serde(flatten)]
    pub ops: Ops,
    pub batches: u64,
    /// The arguments of every `home_apply`, a refused one included.
    pub bytes: u64,
    /// What came on the map and left it, which the folder screen says.
    #[serde(skip)]
    pub kinds: Kinds,
}

impl Walked {
    pub fn of(walk: &Walk) -> Self {
        let mut walked = Self::default();
        for entry in walk.entries.iter().filter(|entry| entry.parent.is_some()) {
            match &entry.kind {
                Kind::Folder { closed, .. } => {
                    walked.folders += 1;
                    walked.closed += u64::from(closed.is_some());
                }
                Kind::File { link, .. } => {
                    walked.files += 1;
                    walked.links += u64::from(*link);
                }
            }
        }
        walked
    }
}

impl SkippedCounts {
    fn of(skipped: &Skipped) -> Self {
        Self {
            not_utf8: skipped.not_utf8,
            special: skipped.special,
            vanished: skipped.vanished,
            name_too_long: skipped.name_too_long,
        }
    }
}

/// What the person asked of a run.
#[derive(Debug, Default, Clone, Copy)]
pub struct Asked {
    /// Only say what it would take.
    pub dry_run: bool,
    /// Go on when it takes much of the map away.
    pub allow_large_removal: bool,
    /// Gets a line for the person before something is sent.
    pub tell: Option<fn(&str)>,
    /// The most that may go, for a person who was told before. A run that would
    /// take more stops before it sends anything.
    pub no_more_than: Option<Removal>,
}

/// What a run takes off the map: the rows that go, and the files that were read and
/// lose their text for the settings.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Removal {
    pub gone: u64,
    pub read: u64,
}

/// Brings the stored map in step with `walk`.
///
/// A run that is cut short leaves whole batches behind it, and the next run
/// sends the rest.
pub async fn run<B: MapBackend>(
    backend: &B,
    walk: &Walk,
    settings: &Settings,
    asked: Asked,
) -> anyhow::Result<Summary> {
    let mut summary = Summary {
        walked: Walked::of(walk),
        skipped: SkippedCounts::of(&walk.skipped),
        rules: Rules {
            left_out: walk.rules_left_out,
            notices: walk.notices.len() as u64 + walk.notices_left_out,
        },
        dry_run: asked.dry_run,
        ..Summary::default()
    };
    match passes(backend, walk, settings, asked, &mut summary).await {
        // Told also when the run stops after it.
        Err(mut error) => {
            if summary.copies_left {
                error = error.context(COPIES_LEFT);
            }
            if summary.readings_left {
                error = error.context(READINGS_LEFT);
            }
            if summary.names_left {
                error = error.context(NAMES_LEFT);
            }
            Err(error)
        }
        Ok(()) => Ok(summary),
    }
}

/// What the person is told when copies may be left.
pub(crate) const COPIES_LEFT: &str = "the backend could not remove all its copies of files that \
     left the map. It tries again by itself, and at its next start";

/// What the person is told when something that was read from a file may be left which
/// their settings make private or closed now (g13 step 3).
pub(crate) const READINGS_LEFT: &str = "the backend could not yet remove everything that it read \
     from files that your settings make private or closed now. It tries again by itself, at the \
     next read and at its next start";

/// The same for a name.
pub(crate) const NAMES_LEFT: &str = "the text of the files is out of the graph, and links, \
     workspaces or saved readings can still hold a part of the name of one. The backend tries \
     again by itself, at the next read and at its next start. When this comes back each time, a \
     history there is too long to be rewritten at once, and keeps the name";

/// The work of [`run`]: again from the start whenever another run was faster.
async fn passes<B: MapBackend>(
    backend: &B,
    walk: &Walk,
    settings: &Settings,
    asked: Asked,
    summary: &mut Summary,
) -> anyhow::Result<()> {
    let mut conflicts = 0;
    let mut hashes = HashMap::new();
    loop {
        let Some(stored) = read_map(backend).await? else {
            conflicts += 1;
            anyhow::ensure!(conflicts < MAX_CONFLICTS, NEVER_AT_REST);
            continue;
        };
        let mut plan = diff(walk, settings, &stored, &hashes, &mut new_key)?;
        let candidates = hash_candidates(walk, &plan, &stored);
        if asked.dry_run {
            summary.hashed.files = candidates.len() as u64;
        } else if hash_all(walk, &candidates, &mut hashes, &mut summary.hashed, &|| {
            false
        })? {
            plan = diff(walk, settings, &stored, &hashes, &mut new_key)?;
        }
        let present = stored.rows.iter().filter(|row| row.present).count() as u64;
        let mut ops = Ops::default();
        ops.count(&plan.ops);
        // One entry is the mapped folder itself.
        let empty = walk.entries.len() <= 1;
        let by_settings = plan.by_settings;
        let (gone, others) = judged_removal(&plan, &stored);
        let stops = !asked.allow_large_removal && would_stop(walk, &plan, &stored);
        let takes = Removal {
            gone: ops.gone,
            read: plan.taken_back,
        };
        let stop_text = large_removal(gone, others, by_settings);
        summary.kept = plan.kept.iter().map(|kept| kept.rows).sum();
        summary.kept_in = plan.kept;
        summary.gone_and_read = plan.gone_and_read;
        if asked.dry_run {
            // At most each of these files is a missing one at a new place.
            let fewer = gone.saturating_sub(candidates.len() as u64);
            summary.stop_depends_on_bytes = stops && !is_large_removal(fewer, others, empty);
            summary.would_stop = (!summary.stop_depends_on_bytes).then_some(stops);
            summary.would_take_back = Some(plan.taken_back);
            summary.stop_text = stop_text;
            summary.would_send = Some(ops);
            summary.stored = present;
            summary.revision = stored.revision;
            return Ok(());
        }
        anyhow::ensure!(
            !stops,
            "this run stopped before it sent these changes, because it would {stop_text}. Add \
             --dry-run to look first"
        );
        // The bound holds for the whole run, also for what was sent before a conflict.
        let (gone, read) = (summary.sent.ops.gone, summary.taken_back.readings);
        if asked
            .no_more_than
            .is_some_and(|most| gone + takes.gone > most.gone || read + takes.read > most.read)
        {
            let sent = match summary.sent.batches {
                0 => "sent anything".to_owned(),
                1 => "sent the rest, and one batch is sent already".to_owned(),
                batches => format!("sent the rest, and {batches} batches are sent already"),
            };
            anyhow::bail!(
                "this run stopped before it {sent}, because more would go than was said. \
                 Look again at what it would do"
            );
        }
        let read = stored.rows.iter().filter(|row| row.is_read()).count() as u64;
        if let Some(tell) = asked.tell
            && is_large_taking_back(plan.taken_back, read)
        {
            tell(&format!(
                "Your settings make {} of the {read} files that the backend has read private or \
                 closed now. It removes what it had read of them.",
                plan.taken_back
            ));
        }
        match send(backend, &stored, &plan.ops, present, summary).await? {
            Outcome::Applied { revision, present } => {
                summary.revision = revision;
                summary.stored = present;
                // The count comes from the backend's answers. It can differ only
                // when the two sides read a rule in two ways.
                anyhow::ensure!(
                    present == plan.present_after,
                    "the stored map holds {present} entries, and {} were expected",
                    plan.present_after
                );
                return Ok(());
            }
            // The map is at another revision, or no turn came free at the
            // backend. To read it again is right for both.
            Outcome::Conflict(error) => {
                conflicts += 1;
                if conflicts == MAX_CONFLICTS {
                    return Err(anyhow::Error::new(error).context(format!(
                        "the backend refused {MAX_CONFLICTS} batches in turn. Another run may be \
                         under way"
                    )));
                }
            }
        }
    }
}

/// Hashes the files that may be known again by their bytes, and says whether there is
/// a new hash. It reads them on this computer and sends nothing.
///
/// One that cannot be opened, or that is not what the walk recorded any more, gets no
/// hash. It is a new file then. Once `stop` says so no more is read, and what is not
/// hashed then says nothing about the files.
pub(crate) fn hash_all(
    walk: &Walk,
    candidates: &[usize],
    hashes: &mut HashMap<usize, String>,
    hashed: &mut Hashed,
    stop: &dyn Fn() -> bool,
) -> anyhow::Result<bool> {
    let left = candidates.iter().filter(|at| !hashes.contains_key(at));
    let left: Vec<usize> = left.copied().collect();
    if left.is_empty() {
        return Ok(false);
    }
    let root = open_root(&walk.root)?;
    let before = hashes.len();
    for at in left {
        if stop() {
            break;
        }
        let Kind::File { size, .. } = walk.entries[at].kind else {
            continue;
        };
        let Ok(mut file) = open_entry(&root, walk, at) else {
            continue;
        };
        if let Ok(Some(hash)) = hash(&mut file, size, stop) {
            hashes.insert(at, hash);
            hashed.files += 1;
            hashed.bytes += size;
        }
    }
    Ok(hashes.len() > before)
}

const NEVER_AT_REST: &str =
    "the stored map changed each time it was read. Another run may be under way";

/// The whole stored map, for a caller that sends no batch against its revision.
pub(crate) async fn read_whole_map<B: MapBackend>(backend: &B) -> anyhow::Result<Stored> {
    for _ in 0..MAX_CONFLICTS {
        if let Some(stored) = read_map(backend).await? {
            return Ok(stored);
        }
    }
    anyhow::bail!(NEVER_AT_REST)
}

/// The whole stored map, or `None` when it changed between two pages.
async fn read_map<B: MapBackend>(backend: &B) -> anyhow::Result<Option<Stored>> {
    let mut stored: Option<Stored> = None;
    let mut cursor: Option<String> = None;
    loop {
        // No other field: the mapper reads no path, and with `paths` the backend
        // would make one for every row.
        let mut arguments = json!({"limit": PAGE_ROWS, "paths": false});
        if let Some(cursor) = &cursor {
            arguments["cursor"] = json!(cursor);
        }
        let page = backend.list(arguments).await.context("home_list")?;
        let (revision, rows, next, batch_ops) = read_page(&page)?;
        let map = stored.get_or_insert_with(|| Stored {
            revision,
            batch_ops,
            ..Stored::default()
        });
        if map.revision != revision {
            return Ok(None);
        }
        map.rows.extend(rows);
        if next.is_none() {
            return Ok(stored);
        }
        anyhow::ensure!(next != cursor, "home_list gave the same page twice");
        cursor = next;
    }
}

enum Outcome {
    Applied { revision: u64, present: u64 },
    Conflict(ToolError),
}

/// Sends the ops, each batch against the revision that the one before made.
/// `present` is the count of present rows, which the answers move.
async fn send<B: MapBackend>(
    backend: &B,
    stored: &Stored,
    ops: &[Value],
    mut present: u64,
    summary: &mut Summary,
) -> anyhow::Result<Outcome> {
    let mut revision = stored.revision;
    let sent = &mut summary.sent;
    let rows: HashMap<&str, &StoredRow> = stored
        .rows
        .iter()
        .map(|row| (row.key.as_str(), row))
        .collect();
    for batch in ops.chunks(stored.batch_ops) {
        let arguments = json!({"revision": revision, "ops": batch});
        sent.bytes += arguments.to_string().len() as u64;
        let reply = match backend.apply(arguments).await {
            Ok(reply) => reply,
            Err(error) if error.code == "CONFLICT" => return Ok(Outcome::Conflict(error)),
            Err(error) => return Err(anyhow::Error::new(error).context("home_apply")),
        };
        sent.batches += 1;
        sent.ops.count(batch);
        sent.kinds.count(batch, &rows);
        summary.copies_left |= reply["copies_left"] == true;
        summary.readings_left |= reply["readings_left"] == true;
        summary.names_left |= reply["names_left"] == true;
        let count = |field: &str| reply["withheld"][field].as_u64().unwrap_or(0);
        summary.taken_back.readings += count("readings");
        summary.taken_back.links_cut += count("links_cut");
        let applied = |op: &str| reply["applied"][op].as_u64();
        let counts = (applied("add"), applied("back"), applied("gone"));
        let (Some(next), (Some(add), Some(back), Some(gone))) =
            (reply["revision"].as_u64(), counts)
        else {
            anyhow::bail!("the answer of home_apply has another shape than this mapper reads");
        };
        revision = next;
        present = (present + add + back).saturating_sub(gone);
    }
    Ok(Outcome::Applied { revision, present })
}

/// 16 random bytes as 32 lowercase hex characters. A key is made from no name
/// and no path, so it tells nothing and never has to change.
pub fn new_key() -> String {
    format!("{:032x}", rand::random::<u128>())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::path::Path;

    use super::super::model::{BATCH_OPS, Model};
    use super::super::testing::{Locked, is_superuser, put};
    use super::super::walk::walk_for_tests;
    use super::*;

    /// The backend's rules in memory, with every request that came in.
    #[derive(Default)]
    pub(in crate::map) struct InMemory {
        pub(in crate::map) model: RefCell<Model>,
        pub(in crate::map) lists: RefCell<Vec<Value>>,
        pub(in crate::map) applies: RefCell<Vec<Value>>,
        pub(in crate::map) chooses: RefCell<Vec<Value>>,
        pub(in crate::map) puts: RefCell<Vec<Value>>,
        /// The error of each of the next `home_put` calls, or `None` for a call
        /// that is answered by the rules.
        pub(in crate::map) answers: RefCell<VecDeque<Option<ToolError>>>,
        pub(in crate::map) part_bytes: usize,
        /// Called after each `home_put` that is taken.
        on_put: RefCell<Option<OnPut>>,
        /// By the key of its row: `upload`, and the `content_hash`.
        uploads: RefCell<HashMap<String, (String, Option<String>)>>,
        copies: RefCell<HashMap<String, Vec<u8>>>,
        unfinished: RefCell<HashMap<String, Vec<u8>>>,
        /// What another writer stores after the next batch that is taken, which
        /// makes the batch after it conflict.
        pub(in crate::map) other_writer: RefCell<Option<Value>>,
        /// How many of the next batches find that another run was faster.
        conflicts: RefCell<u32>,
        /// The same, from the first batch that is applied on.
        later_conflicts: RefCell<u32>,
        /// Whether the map changes between any two pages.
        restless: bool,
        /// The backend cannot be reached for anything but `chosen` and `home_put`.
        pub(in crate::map) lists_fail: RefCell<bool>,
        /// Whether the answer to a batch says that copies are left.
        pub(in crate::map) copies_left: bool,
        /// What it says of the readings that a batch took back.
        pub(in crate::map) taken_back: Option<Value>,
        pub(in crate::map) max_file: Option<u64>,
        pub(in crate::map) page_rows: usize,
        /// The bodies of `home_ingest` and `home_forget`, the jobs that were asked
        /// for, and the next answer of each.
        pub(in crate::map) ingests: RefCell<Vec<Value>>,
        pub(in crate::map) forgets: RefCell<Vec<Value>>,
        pub(in crate::map) asked: RefCell<Vec<String>>,
        pub(in crate::map) ingest_replies: RefCell<VecDeque<Result<Value, ToolError>>>,
        pub(in crate::map) jobs: RefCell<VecDeque<Result<Value, ToolError>>>,
        pub(in crate::map) forget_replies: RefCell<VecDeque<Result<Value, ToolError>>>,
        /// The names of the calls, in their order.
        pub(in crate::map) log: RefCell<Vec<&'static str>>,
    }

    type OnPut = Box<dyn FnMut(&Value)>;

    impl InMemory {
        pub(in crate::map) fn new() -> Self {
            Self {
                page_rows: 2_000,
                part_bytes: 8 << 20,
                ..Self::default()
            }
        }

        /// Puts a file in the list of the chosen ones, or changes its state there.
        pub(in crate::map) fn set_upload(&self, path: &str, state: &str) {
            let key = self.model.borrow().key(path);
            self.uploads.borrow_mut().entry(key).or_default().0 = state.into();
        }

        pub(in crate::map) fn on_put(&self, then: impl FnMut(&Value) + 'static) {
            *self.on_put.borrow_mut() = Some(Box::new(then));
        }

        pub(in crate::map) fn copy(&self, path: &str) -> Vec<u8> {
            self.copies.borrow()[&self.model.borrow().key(path)].clone()
        }

        /// The rules of `home.put` as `docs/daemon-protocol.md` states them.
        fn take(&self, call: &Value) -> Result<Value, ToolError> {
            use base64::Engine as _;
            use sha2::Digest;
            let sha = |bytes: &[u8]| -> String {
                let digest = sha2::Sha256::digest(bytes);
                digest.iter().map(|byte| format!("{byte:02x}")).collect()
            };
            let refused = |text: &str| {
                Err(ToolError {
                    code: "UPLOAD_REFUSED".into(),
                    message: text.into(),
                })
            };
            let key = call["key"].as_str().unwrap().to_owned();
            let (hash, size) = (call["sha256"].as_str().unwrap(), call["size"].as_u64());
            let stored = self.model.borrow().stored();
            let Some(row) = stored.rows.iter().find(|row| row.key == key) else {
                return refused("not_mapped: no such file");
            };
            let mut uploads = self.uploads.borrow_mut();
            let Some(upload) = uploads.get_mut(&key) else {
                return refused("not_chosen: no choice");
            };
            if row.size != size || row.mtime.as_deref() != call["mtime"].as_str() {
                return refused("changed: another size or time");
            }
            let mut copies = self.copies.borrow_mut();
            let mut unfinished = self.unfinished.borrow_mut();
            let whole = if let Some(data) = call["data"].as_str() {
                let data = base64::engine::general_purpose::STANDARD.decode(data);
                let data = data.unwrap();
                assert!(!data.is_empty() && data.len() <= self.part_bytes);
                let held = unfinished.entry(key.clone()).or_default();
                let offset = call["offset"].as_u64().unwrap() as usize;
                if offset == 0 {
                    held.clear();
                }
                if held.len() != offset {
                    return refused("out_of_order: another number of bytes is there");
                }
                held.extend(data);
                assert!(held.len() as u64 <= size.unwrap());
                (held.len() as u64 == size.unwrap()).then(|| held.clone())
            } else {
                assert!(call.get("offset").is_none());
                let same = copies.values().find(|copy| sha(copy) == hash).cloned();
                same.or_else(|| (size == Some(0)).then(Vec::new))
            };
            let received = match &whole {
                Some(whole) => whole.len(),
                None if call.get("data").is_none() => 0,
                None => unfinished[&key].len(),
            };
            let held = whole.is_some();
            if let Some(whole) = whole {
                if sha(&whole) != hash {
                    return refused("hash_mismatch: other bytes");
                }
                copies.insert(key.clone(), whole);
                *upload = ("kept".into(), Some(hash.to_owned()));
            }
            Ok(json!({"key": key, "held": held, "received": received,
                      "part_bytes": self.part_bytes}))
        }

        pub(in crate::map) fn bodies(&self) -> Vec<Value> {
            let all = [
                &self.lists,
                &self.applies,
                &self.chooses,
                &self.puts,
                &self.ingests,
                &self.forgets,
            ];
            all.iter().flat_map(|sent| sent.borrow().clone()).collect()
        }
    }

    impl MapBackend for InMemory {
        async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("home_list");
            self.lists.borrow_mut().push(arguments.clone());
            if *self.lists_fail.borrow() {
                return Err(ToolError {
                    code: crate::mcp_client::TRANSPORT.into(),
                    message: "no route".into(),
                });
            }
            let mut model = self.model.borrow_mut();
            if self.restless && arguments["cursor"].is_string() {
                model.revision += 1;
            }
            Ok(model.page(&arguments, self.page_rows))
        }

        async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("home_apply");
            self.applies.borrow_mut().push(arguments.clone());
            let refused = |code: &str, message: &str| {
                Err(ToolError {
                    code: code.into(),
                    message: message.into(),
                })
            };
            let mut model = self.model.borrow_mut();
            if *self.conflicts.borrow() > 0 {
                *self.conflicts.borrow_mut() -= 1;
                model.revision += 1;
            }
            let revision = arguments["revision"].as_u64().unwrap();
            if revision != model.revision {
                return refused("CONFLICT", "the map is at another revision");
            }
            let ops = arguments["ops"].as_array().unwrap();
            model
                .apply_batch(revision, ops)
                .or_else(|why| refused("INVALID_PARAMS", &why))
                .map(|mut reply| {
                    *self.conflicts.borrow_mut() += self.later_conflicts.take();
                    if let Some(op) = self.other_writer.take() {
                        let revision = model.revision;
                        model.apply_batch(revision, &[op]).unwrap();
                    }
                    if self.copies_left {
                        reply["copies_left"] = json!(true);
                    }
                    if let Some(taken) = &self.taken_back {
                        reply["withheld"] = taken.clone();
                        reply["readings_left"] = json!(true);
                        reply["names_left"] = json!(true);
                    }
                    reply
                })
        }

        /// It keeps the request. What a choice covers is the backend's to say.
        async fn choose(&self, arguments: Value) -> Result<Value, ToolError> {
            self.chooses.borrow_mut().push(arguments);
            Ok(json!({"choices": [], "more": false}))
        }

        /// Pages over all rows, as the backend does, so one can hold no chosen file.
        async fn chosen(&self, cursor: Option<String>) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("home_list chosen");
            let from: usize = cursor.map_or(0, |cursor| cursor.parse().unwrap());
            let stored = self.model.borrow().stored();
            let uploads = self.uploads.borrow();
            let page = stored.rows.iter().skip(from).take(self.page_rows);
            let rows = page.filter_map(|row| {
                let (upload, hash) = uploads.get(&row.key).filter(|_| row.present)?;
                Some(json!({"_key": row.key, "kind": "file", "name": row.name,
                            "upload": upload, "content_hash": hash}))
            });
            let after = from + self.page_rows;
            let next = (after < stored.rows.len()).then(|| after.to_string());
            Ok(
                json!({"revision": stored.revision, "rows": rows.collect::<Vec<_>>(),
                      "next": next, "limits": {"batch_ops": BATCH_OPS, "list_limit": 2000,
                                               "max_file": self.max_file}}),
            )
        }

        async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("home_put");
            self.puts.borrow_mut().push(arguments.clone());
            if let Some(Some(error)) = self.answers.borrow_mut().pop_front() {
                return Err(error);
            }
            let answer = self.take(&arguments)?;
            if let Some(then) = self.on_put.borrow_mut().as_mut() {
                then(&arguments);
            }
            Ok(answer)
        }

        async fn ingest(&self, arguments: Value) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("home_ingest");
            self.ingests.borrow_mut().push(arguments);
            let reply = self.ingest_replies.borrow_mut().pop_front();
            reply.expect("no other job is started")
        }

        async fn job(&self, job_id: &str) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("ingest_status");
            self.asked.borrow_mut().push(job_id.into());
            let reply = self.jobs.borrow_mut().pop_front();
            reply.expect("no other answer is asked for")
        }

        async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
            self.log.borrow_mut().push("home_forget");
            self.forgets.borrow_mut().push(arguments);
            let reply = self.forget_replies.borrow_mut().pop_front();
            reply.expect("no other page is asked for")
        }
    }

    /// Walks a tree that a test made, with no git configuration of the machine.
    fn walk(root: &Path, settings: &Settings) -> Walk {
        walk_for_tests(root, settings).unwrap()
    }

    const REAL: Asked = Asked {
        dry_run: false,
        allow_large_removal: false,
        tell: None,
        no_more_than: None,
    };
    const DRY: Asked = Asked {
        dry_run: true,
        allow_large_removal: false,
        tell: None,
        no_more_than: None,
    };

    pub(in crate::map) async fn map_with(
        backend: &InMemory,
        root: &Path,
        settings: &Settings,
    ) -> Summary {
        let walk = walk(root, settings);
        run(backend, &walk, settings, REAL).await.unwrap()
    }

    pub(in crate::map) async fn map(backend: &InMemory, root: &Path) -> Summary {
        map_with(backend, root, &Settings::default()).await
    }

    #[tokio::test]
    async fn a_run_pages_the_map_and_chains_the_revisions() {
        let dir = tempfile::tempdir().unwrap();
        for n in 0..4_500 {
            put(dir.path(), &format!("d/{n:04}"), "");
        }
        let backend = InMemory::new();
        let first = map(&backend, dir.path()).await;
        assert_eq!((first.stored, first.revision), (4_501, 3));
        assert_eq!((first.sent.ops.add, first.sent.batches), (4_501, 3));
        let revisions: Vec<_> = backend
            .applies
            .borrow()
            .iter()
            .map(|body| body["revision"].clone())
            .collect();
        assert_eq!(revisions, [0, 1, 2]);

        backend.lists.borrow_mut().clear();
        let second = map(&backend, dir.path()).await;
        let cursors: Vec<_> = backend
            .lists
            .borrow()
            .iter()
            .map(|body| body.get("cursor").cloned())
            .collect();
        assert_eq!(
            cursors,
            [None, Some(json!("row:2000")), Some(json!("row:4000"))]
        );
        assert_eq!(second.sent, Sent::default(), "a second run sends nothing");
        assert_eq!((second.stored, second.revision), (4_501, 3));
    }

    #[tokio::test]
    async fn a_conflict_starts_the_read_again_and_a_third_one_stops() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "");
        let backend = InMemory::new();
        *backend.conflicts.borrow_mut() = 2;
        let summary = map(&backend, dir.path()).await;
        assert_eq!((summary.stored, summary.sent.batches), (2, 1));
        assert_eq!(backend.lists.borrow().len(), 3);
        assert_eq!(backend.applies.borrow().len(), 3);

        let backend = InMemory::new();
        *backend.conflicts.borrow_mut() = 3;
        let walk = walk(dir.path(), &Settings::default());
        let error = format!(
            "{:#}",
            run(&backend, &walk, &Settings::default(), REAL)
                .await
                .unwrap_err()
        );
        assert!(
            error.contains("CONFLICT") && error.contains("3 batches"),
            "{error}"
        );
        assert_eq!(backend.applies.borrow().len(), 3);
        assert_eq!(backend.model.borrow().present(), 0);
    }

    #[tokio::test]
    async fn a_map_that_changes_between_its_pages_is_read_again() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "");
        let mut backend = InMemory::new();
        map(&backend, dir.path()).await;
        backend.lists.borrow_mut().clear();
        (backend.restless, backend.page_rows) = (true, 1);
        let walk = walk(dir.path(), &Settings::default());
        let error = run(&backend, &walk, &Settings::default(), REAL)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("changed each time"), "{error}");
        assert_eq!(backend.lists.borrow().len(), 6);
    }

    #[tokio::test]
    async fn another_refusal_stops_the_run_with_its_code_and_text() {
        struct Refuses;
        impl MapBackend for Refuses {
            async fn list(&self, _: Value) -> Result<Value, ToolError> {
                Err(ToolError {
                    code: "ACCESS_DENIED".into(),
                    message: "this client holds no database".into(),
                })
            }
            async fn choose(&self, _: Value) -> Result<Value, ToolError> {
                unreachable!("a map run chooses nothing")
            }
            async fn chosen(&self, _: Option<String>) -> Result<Value, ToolError> {
                unreachable!("a map run asks for no chosen file")
            }
            async fn put(&self, _: Value) -> Result<Value, ToolError> {
                unreachable!("a map run sends no file")
            }
            async fn ingest(&self, _: Value) -> Result<Value, ToolError> {
                unreachable!("a map run reads nothing")
            }
            async fn job(&self, _: &str) -> Result<Value, ToolError> {
                unreachable!("a map run reads nothing")
            }
            async fn forget(&self, _: Value) -> Result<Value, ToolError> {
                unreachable!("a map run forgets nothing")
            }
            async fn apply(&self, _: Value) -> Result<Value, ToolError> {
                unreachable!("nothing is sent after a refused read")
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let walk = walk(dir.path(), &Settings::default());
        let error = format!(
            "{:#}",
            run(&Refuses, &walk, &Settings::default(), REAL)
                .await
                .unwrap_err()
        );
        assert_eq!(
            error,
            "home_list: ACCESS_DENIED: this client holds no database"
        );
    }

    #[tokio::test]
    async fn a_dry_run_sends_no_apply() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "");
        put(dir.path(), "a/y", "");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        backend.applies.borrow_mut().clear();
        std::fs::remove_file(dir.path().join("a/x")).unwrap();
        put(dir.path(), "b", "");
        let walk = walk(dir.path(), &Settings::default());
        let summary = run(&backend, &walk, &Settings::default(), DRY)
            .await
            .unwrap();
        assert!(backend.applies.borrow().is_empty());
        assert_eq!(summary.sent, Sent::default());
        let would_send = summary.would_send.unwrap();
        assert_eq!((would_send.add, would_send.gone), (1, 1));
        // What is stored now, and not what would be.
        assert_eq!((summary.stored, summary.revision), (3, 1));
        assert!(summary.dry_run);
    }

    fn sha(text: &str) -> String {
        use sha2::Digest;
        let digest = sha2::Sha256::digest(text);
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Three files of one size are missing or new, and one of them was read.
    fn read_and_copied(root: &Path, backend: &InMemory) {
        let mut model = backend.model.borrow_mut();
        model.set_read_of("a/paper.md", &sha("the text"));
        drop(model);
        std::fs::remove_dir_all(root.join("a")).unwrap();
        put(root, "b/copy.md", "the text");
        put(root, "b/other.md", "not this");
    }

    #[tokio::test]
    async fn only_candidates_are_opened() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "a/paper.md", "the text");
        put(root, "long.md", "a longer text");
        put(root, "same size.md", "8 bytes.");
        let backend = InMemory::new();
        map(&backend, root).await;
        read_and_copied(root, &backend);
        put(root, "b/new and long.md", "another longer text");
        let key = backend.model.borrow().key("a/paper.md");
        // What is opened of these stops nothing, so the count is what tells.
        let shut = ["long.md", "same size.md", "b/new and long.md"];
        let _locked = shut.map(|path| Locked::new(root.join(path)));

        let settings = Settings::default();
        let dry = run(&backend, &walk(root, &settings), &settings, DRY).await;
        assert_eq!(dry.unwrap().hashed, Hashed { files: 2, bytes: 0 });
        // Two are of the right size, and one of them has the bytes.
        let summary = map(&backend, root).await;
        assert_eq!(
            summary.hashed,
            Hashed {
                files: 2,
                bytes: 16
            }
        );
        assert_eq!(backend.model.borrow().key("b/copy.md"), key);
        let ops = summary.sent.ops;
        assert_eq!((ops.moves, ops.change, ops.back), (1, 1, 0));
        assert_eq!(map(&backend, root).await.hashed, Hashed::default());
    }

    /// Six files that were read are gone, and there are six new ones.
    async fn six_replaced(root: &Path, new: impl Fn(usize) -> String) -> InMemory {
        let text = |n: usize| format!("the text {n}");
        for n in 0..6 {
            put(root, &format!("old/{n}.md"), &text(n));
        }
        let backend = InMemory::new();
        map(&backend, root).await;
        for n in 0..6 {
            let mut model = backend.model.borrow_mut();
            model.set_read_of(&format!("old/{n}.md"), &sha(&text(n)));
        }
        std::fs::remove_dir_all(root.join("old")).unwrap();
        for n in 0..6 {
            put(root, &format!("new/n{n}.md"), &new(n));
        }
        backend
    }

    #[tokio::test]
    async fn a_dry_run_of_moved_files_says_that_the_stop_depends_on_their_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let backend = six_replaced(dir.path(), |n| format!("the text {n}")).await;
        let settings = Settings::default();
        let walk = walk(dir.path(), &settings);
        let dry = run(&backend, &walk, &settings, DRY).await.unwrap();
        assert_eq!((dry.would_stop, dry.stop_depends_on_bytes), (None, true));
        assert_eq!(dry.hashed, Hashed { files: 6, bytes: 0 });
        // And a real run finds them again.
        let real = run(&backend, &walk, &settings, REAL).await.unwrap();
        assert_eq!((real.sent.ops.moves, real.sent.ops.gone), (6, 1));
    }

    #[tokio::test]
    async fn a_dry_run_of_unrelated_files_says_that_a_real_one_would_stop() {
        let settings = Settings::default();
        // Of another size, so no file has to be opened to know it.
        let dir = tempfile::tempdir().unwrap();
        let backend = six_replaced(dir.path(), |n| format!("something else {n}")).await;
        let seen = walk(dir.path(), &settings);
        let dry = run(&backend, &seen, &settings, DRY).await.unwrap();
        assert_eq!(
            (dry.would_stop, dry.stop_depends_on_bytes),
            (Some(true), false)
        );
        assert!(run(&backend, &seen, &settings, REAL).await.is_err());

        // One of the same size cannot make up for the five others. All six could, and
        // then only their bytes tell.
        for (same, firm) in [(1, true), (6, false)] {
            let dir = tempfile::tempdir().unwrap();
            let new = |n| {
                if n < same {
                    format!("not that {n}")
                } else {
                    "x".into()
                }
            };
            let backend = six_replaced(dir.path(), new).await;
            let seen = walk(dir.path(), &settings);
            let dry = run(&backend, &seen, &settings, DRY).await.unwrap();
            assert_eq!(dry.would_stop, firm.then_some(true), "{same}");
            assert_eq!(dry.stop_depends_on_bytes, !firm, "{same}");
            assert!(run(&backend, &seen, &settings, REAL).await.is_err());
        }
    }

    #[tokio::test]
    async fn a_candidate_that_cannot_be_read_is_a_new_file() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "a/paper.md", "the text");
        put(root, "x", "");
        let backend = InMemory::new();
        map(&backend, root).await;
        read_and_copied(root, &backend);
        let _locked = Locked::new(root.join("b/copy.md"));
        let summary = map(&backend, root).await;
        assert_eq!(summary.hashed, Hashed { files: 1, bytes: 8 });
        assert_eq!((summary.sent.ops.add, summary.sent.ops.moves), (3, 0));
    }

    #[tokio::test]
    async fn no_request_holds_the_hash() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "a/paper.md", "the text");
        let backend = InMemory::new();
        map(&backend, root).await;
        read_and_copied(root, &backend);
        let summary = map(&backend, root).await;
        assert_eq!(summary.hashed.files, 2);
        let summary = serde_json::to_value(&summary).unwrap();
        for body in backend.bodies().iter().chain([&summary]) {
            let text = body.to_string();
            for hash in [sha("the text"), sha("not this")] {
                assert!(!text.contains(&hash), "{text}");
            }
        }
    }

    /// The home folder was copied to another machine, and one file was moved there.
    #[tokio::test]
    async fn a_new_machine_keeps_every_key() {
        let old = tempfile::tempdir().unwrap();
        let files = [
            ("Papers/a.md", "one"),
            ("Papers/old/b.md", "two two"),
            ("app/main.py", "three"),
            ("moved.md", "the text"),
        ];
        for (path, text) in files {
            put(old.path(), path, text);
        }
        let backend = InMemory::new();
        map(&backend, old.path()).await;
        let mut keys = Vec::new();
        for (path, text) in files {
            backend.model.borrow_mut().set_read_of(path, &sha(text));
            keys.push(backend.model.borrow().key(path));
        }
        let new = tempfile::tempdir().unwrap();
        for (path, text) in files {
            put(new.path(), &path.replace("moved", "app/moved"), text);
        }
        let settings = Settings::default();
        let mut walk = walk(new.path(), &settings);
        for entry in &mut walk.entries {
            // Only on the way to a file that is hashed has the disk to agree.
            if entry.name != "app" && entry.name != "moved.md" && entry.parent.is_some() {
                entry.dev += 1;
            }
        }
        let summary = run(&backend, &walk, &settings, REAL).await.unwrap();
        let ops = &summary.sent.ops;
        assert_eq!((ops.add, ops.gone, ops.moves), (0, 0, 1));
        assert_eq!(summary.hashed.files, 1);
        for ((path, _), key) in files.iter().zip(keys) {
            let path = path.replace("moved", "app/moved");
            assert_eq!(backend.model.borrow().key(&path), key, "{path}");
        }
    }

    /// The whole of what leaves the machine, field by field.
    #[tokio::test]
    async fn every_request_holds_only_listed_fields() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Documents/a.md", "the text of a file");
        put(root, "Documents/letters/b.md", "the text of a file");
        put(root, "proj/.git/HEAD", "the text of a file");
        put(root, "proj/.gitignore", "marker-of-a-rule\n[z-a]\n");
        put(root, "Big/data", "the text of a file");
        put(root, "marker-private/marker-inside", "the text of a file");
        std::os::unix::fs::symlink("marker-link-target", root.join("link")).unwrap();
        let settings = Settings {
            private: vec!["marker-private".into(), "Documents/letters".into()],
            closed: vec!["Big".into()],
            ..Settings::default()
        };
        let backend = InMemory::new();
        let seen = walk(root, &settings);
        assert_eq!(seen.notices.len(), 1);
        run(&backend, &seen, &settings, REAL).await.unwrap();
        // A second run with a changed tree, for the other ops.
        std::fs::rename(root.join("Documents"), root.join("Papers")).unwrap();
        std::fs::remove_file(root.join("link")).unwrap();
        put(root, "Papers/a.md", "the longer text of a file");
        let settings = Settings {
            private: vec!["marker-private".into(), "Papers/letters".into()],
            ..settings
        };
        let summary = map_with(&backend, root, &settings).await;
        let ops = &summary.sent.ops;
        assert_eq!((ops.moves, ops.change, ops.gone), (1, 1, 1));

        let within = |value: &Value, allowed: &[&str]| {
            for field in value.as_object().unwrap().keys() {
                assert!(allowed.contains(&field.as_str()), "{field} in {value}");
            }
        };
        for body in backend.applies.borrow().iter() {
            within(body, &["revision", "ops"]);
            for op in body["ops"].as_array().unwrap() {
                within(op, &["op", "key", "parent", "name", "node"]);
                if let Some(node) = op.get("node") {
                    within(
                        node,
                        &[
                            "kind", "dev", "ino", "btime", "size", "mtime", "link", "closed",
                            "repo",
                        ],
                    );
                }
            }
        }
        for body in backend.lists.borrow().iter() {
            within(body, &["limit", "cursor", "paths"]);
            assert_eq!(body["paths"], json!(false));
        }
        for body in backend.bodies() {
            let text = body.to_string();
            for marker in ["text of a file", "marker-", "letters", "data", "z-a"] {
                assert!(!text.contains(marker), "{marker} in {text}");
            }
        }
        let summary = serde_json::to_string(&summary).unwrap();
        for name in ["marker", "Papers", "Big", "letters"] {
            assert!(!summary.contains(name), "{summary}");
        }
    }

    /// S21: a folder is mapped, then listed as private. The next run takes its
    /// rows off the map, and names it in no request.
    #[tokio::test]
    async fn a_folder_made_private_later_leaves_no_row() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "diary/2026/may", "");
        put(dir.path(), "x", "");
        let backend = InMemory::new();
        assert_eq!(map(&backend, dir.path()).await.stored, 4);
        backend.applies.borrow_mut().clear();
        backend.lists.borrow_mut().clear();
        let settings = Settings {
            private: vec!["diary".into()],
            ..Settings::default()
        };
        let summary = map_with(&backend, dir.path(), &settings).await;
        assert_eq!((summary.sent.ops.gone, summary.stored), (3, 1));
        let rows = backend.model.borrow().stored().rows;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "x");
        for body in backend.bodies() {
            assert!(!body.to_string().contains("diary"), "{body}");
        }
    }

    #[tokio::test]
    async fn an_unreadable_file_is_mapped_without_being_opened() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "shut", "12345");
        let _locked = Locked::new(dir.path().join("shut"));
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        let applies = backend.applies.borrow();
        assert_eq!(applies[0]["ops"][0]["node"]["size"], json!(5));
    }

    #[tokio::test]
    async fn the_root_path_never_leaves() {
        let dir = tempfile::Builder::new()
            .prefix("marker-root")
            .tempdir()
            .unwrap();
        put(dir.path(), "a/x", "");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        for body in backend.bodies() {
            assert!(!body.to_string().contains("marker-root"), "{body}");
        }
    }

    #[tokio::test]
    async fn a_tree_of_20000_files_maps_in_bounded_batches() {
        let dir = tempfile::tempdir().unwrap();
        for folder in 0..100 {
            let folder = dir.path().join(format!("d{folder:02}"));
            std::fs::create_dir(&folder).unwrap();
            for file in 0..200 {
                std::fs::File::create(folder.join(format!("{file:03}"))).unwrap();
            }
        }
        let backend = InMemory::new();
        let summary = map(&backend, dir.path()).await;
        assert_eq!(summary.stored, 20_100);
        assert_eq!(
            summary.stored,
            summary.walked.folders + summary.walked.files
        );
        let sizes: Vec<_> = backend
            .applies
            .borrow()
            .iter()
            .map(|body| body["ops"].as_array().unwrap().len())
            .collect();
        assert_eq!(sizes.iter().max(), Some(&BATCH_OPS));
        assert_eq!(sizes.len(), 11);
    }

    #[tokio::test]
    async fn copies_that_the_backend_could_not_remove_are_told() {
        let dir = tempfile::tempdir().unwrap();
        for n in 0..=BATCH_OPS {
            put(dir.path(), &format!("{n}.md"), "");
        }
        let settings = Settings::default();
        let walk = walk(dir.path(), &settings);
        for (copies_left, later_conflicts) in [(false, 0), (true, 0), (true, 9)] {
            let backend = InMemory {
                copies_left,
                later_conflicts: RefCell::new(later_conflicts),
                ..InMemory::new()
            };
            let told = run(&backend, &walk, &settings, REAL).await;
            if later_conflicts == 0 {
                assert_eq!(told.unwrap().copies_left, copies_left);
            } else {
                // The first batch was stored, and the run stopped after it.
                let error = format!("{:#}", told.unwrap_err());
                assert!(error.starts_with(COPIES_LEFT), "{error}");
                assert!(error.contains("CONFLICT"), "{error}");
            }
        }
    }

    /// What a person does to make a file private: they move it to where the map does not
    /// look. Then its name and its text are still in the graph, and they are told.
    #[tokio::test]
    async fn files_that_were_read_and_left_the_map_are_counted() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for path in ["moved.md", "ignored.md", "deleted.md", "never read.md"] {
            put(root, path, path);
        }
        for path in ["diary/x.md", "stays/y.md", "shut/z.md"] {
            put(root, path, path);
        }
        let backend = InMemory::new();
        map(&backend, root).await;
        for path in [
            "moved.md",
            "ignored.md",
            "deleted.md",
            "diary/x.md",
            "stays/y.md",
        ] {
            backend.model.borrow_mut().set_read(path);
        }
        std::fs::create_dir_all(root.join(".hidden")).unwrap();
        std::fs::create_dir_all(root.join("Safe")).unwrap();
        std::fs::rename(root.join("moved.md"), root.join("Safe/moved.md")).unwrap();
        std::fs::remove_file(root.join("deleted.md")).unwrap();
        std::fs::remove_file(root.join("never read.md")).unwrap();
        put(root, ".hadesignore", "ignored.md\n");
        // The settings take back what was read below the diary, so it is not counted.
        let settings = Settings {
            private: vec!["Safe".into(), "diary".into()],
            ..Settings::default()
        };
        let summary = map_with(&backend, root, &settings).await;
        assert_eq!(summary.gone_and_read, 3);
        // It is told until the person has decided, and a file that is back is not.
        put(root, "deleted.md", "back");
        let dry = run(&backend, &walk(root, &settings), &settings, DRY).await;
        assert_eq!(dry.unwrap().gone_and_read, 2);
        assert_eq!(map_with(&backend, root, &settings).await.gone_and_read, 2);
        assert_eq!(map_with(&backend, root, &settings).await.gone_and_read, 2);
    }

    /// A slip in the settings takes text out of the graph. A dry run says how much, and a
    /// real one says it before it sends, and goes on.
    #[tokio::test]
    async fn what_the_settings_would_take_back_is_told_first() {
        thread_local! {
            static TOLD: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(vec![]) };
        }
        let tell: fn(&str) = |line| TOLD.with_borrow_mut(|told| told.push(line.into()));
        let real = Asked {
            tell: Some(tell),
            ..REAL
        };
        for (closed, large) in [(2, false), (6, true)] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let backend = InMemory::new();
            let place = |n: usize| match n < closed {
                true => format!("Taxes/{n}.md"),
                false => format!("Notes/{n}.md"),
            };
            for n in 0..10 {
                put(root, &place(n), "");
            }
            put(root, "Taxes/never read.md", "");
            map(&backend, root).await;
            for n in 0..10 {
                backend.model.borrow_mut().set_read(&place(n));
            }
            let settings = Settings {
                private: vec!["Taxes".into()],
                ..Settings::default()
            };
            let now = walk(root, &settings);
            let dry = run(&backend, &now, &settings, DRY).await.unwrap();
            assert_eq!(dry.would_take_back, Some(closed as u64));
            assert!(TOLD.with_borrow(Vec::is_empty));
            let done = run(&backend, &now, &settings, real).await.unwrap();
            assert_eq!(done.would_take_back, None);
            assert!(done.sent.ops.gone > 0);
            let told = TOLD.take();
            assert_eq!(told.len(), usize::from(large), "{told:?}");
            assert!(
                told.iter()
                    .all(|line| line.contains("make 6 of the 10 files"))
            );
        }
        assert!(is_large_taking_back(100, 100_000) && !is_large_taking_back(99, 100_000));
    }

    /// Two batches, and the numbers of both are told (g13 step 3).
    #[tokio::test]
    async fn what_the_backend_took_back_is_counted() {
        let dir = tempfile::tempdir().unwrap();
        for n in 0..=BATCH_OPS {
            put(dir.path(), &format!("{n}.md"), "");
        }
        let backend = InMemory {
            taken_back: Some(json!({"rows": 3, "readings": 2, "links_cut": 1})),
            ..InMemory::new()
        };
        let summary = map(&backend, dir.path()).await;
        let told = TakenBack {
            readings: 4,
            links_cut: 2,
        };
        assert_eq!(summary.taken_back, told);
        assert!(summary.readings_left && summary.names_left);
    }

    #[tokio::test]
    async fn the_summary_counts_what_was_walked_and_sent() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "a/x", "12");
        put(root, ".hidden/x", "");
        put(root, "proj/.git/HEAD", "");
        put(root, "proj/.gitignore", "[z-a]\n");
        std::os::unix::fs::symlink("a", root.join("link")).unwrap();
        super::super::testing::make_pipe(&root.join("pipe"));
        let summary = map(&InMemory::new(), root).await;
        let bytes = summary.sent.bytes;
        assert!(bytes > 0);
        let expected = json!({
            "walked": {"folders": 4, "files": 2, "links": 1, "closed": 2},
            "skipped": {"not_utf8": 0, "special": 1, "vanished": 0, "name_too_long": 0},
            "rules": {"left_out": 1, "notices": 1},
            "stored": 6, "kept": 0, "hashed": {"files": 0, "bytes": 0}, "copies_left": false,
            "taken_back": {"readings": 0, "links_cut": 0}, "gone_and_read": 0,
            "readings_left": false,
            "sent": {"add": 6, "move": 0, "change": 0, "gone": 0, "back": 0,
                     "batches": 1, "bytes": bytes},
            "content_bytes_sent": 0, "revision": 1, "dry_run": false,
        });
        assert_eq!(serde_json::to_value(&summary).unwrap(), expected);
    }

    /// Nine rows: `Media`, `Work` with six files, and a file.
    fn nine(root: &Path) {
        put(root, "Media/a", "");
        for n in 0..5 {
            put(root, &format!("Work/{n}"), "");
        }
        put(root, "x", "");
    }

    /// A missing mount, or one try of `--root` with another folder.
    #[tokio::test]
    async fn a_run_that_would_empty_the_map_stops_before_it_sends() {
        let dir = tempfile::tempdir().unwrap();
        nine(dir.path());
        let backend = InMemory::new();
        assert_eq!(map(&backend, dir.path()).await.stored, 9);
        backend.applies.borrow_mut().clear();
        let none = Settings::default();

        let empty = tempfile::tempdir().unwrap();
        let media = dir.path().join("Media");
        for (root, gone) in [(empty.path(), 9), (media.as_path(), 8)] {
            let walk = walk(root, &none);
            let error = run(&backend, &walk, &none, REAL).await.unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains(&format!("{gone} of the 9 ")), "{error}");
            assert!(error.contains("--allow-large-removal"), "{error}");
            let summary = run(&backend, &walk, &none, DRY).await.unwrap();
            assert_eq!(summary.would_stop, Some(true));
            assert_eq!(summary.would_send.unwrap().gone, gone);
        }
        assert!(backend.applies.borrow().is_empty());

        let meant = Asked {
            allow_large_removal: true,
            ..REAL
        };
        let walk = walk(&media, &none);
        let summary = run(&backend, &walk, &none, meant).await.unwrap();
        assert_eq!((summary.sent.ops.gone, summary.stored), (8, 1));
    }

    #[tokio::test]
    async fn an_empty_folder_always_stops_and_a_small_map_may_shrink() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a", "b", "c", "d"] {
            put(dir.path(), name, "");
        }
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        for name in ["a", "b", "c"] {
            std::fs::remove_file(dir.path().join(name)).unwrap();
        }
        assert_eq!(map(&backend, dir.path()).await.stored, 1);
        std::fs::remove_file(dir.path().join("d")).unwrap();
        let none = Settings::default();
        let walk = walk(dir.path(), &none);
        assert!(run(&backend, &walk, &none, REAL).await.is_err());
        // With nothing on the map there is nothing to lose.
        assert!(run(&InMemory::new(), &walk, &none, REAL).await.is_ok());
    }

    /// Privacy wins over the stop: the first run after an entry is written takes
    /// the names off the map, and nobody has to look at a timer's log for it.
    #[tokio::test]
    async fn what_the_settings_take_off_the_map_stops_no_run() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for n in 0..8 {
            put(root, &format!("Diary/{n}"), "");
        }
        put(root, "x", "");
        let private = Settings {
            private: vec!["Diary".into()],
            ..Settings::default()
        };
        let closed = Settings {
            closed: vec!["Diary".into()],
            ..Settings::default()
        };
        for (settings, stored) in [(&closed, 2), (&private, 1)] {
            let backend = InMemory::new();
            assert_eq!(map(&backend, root).await.stored, 10);
            assert_eq!(map_with(&backend, root, settings).await.stored, stored);
        }

        // The folder holds nothing but what is private, and so did the map.
        let backend = InMemory::new();
        std::fs::remove_file(root.join("x")).unwrap();
        map(&backend, root).await;
        assert_eq!(map_with(&backend, root, &private).await.stored, 0);
    }

    /// The label of the row says "ignored", because that check comes first. The
    /// settings close the folder all the same.
    #[tokio::test]
    async fn a_closed_folder_that_a_rule_ignores_too_stops_no_run() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for n in 0..8 {
            put(root, &format!("Big/{n}"), "");
        }
        put(root, "x", "");
        let backend = InMemory::new();
        map(&backend, root).await;
        put(root, ".hadesignore", "Big\n");
        let closed = Settings {
            closed: vec!["Big".into()],
            ..Settings::default()
        };
        let seen = walk(root, &closed);
        let error = run(&backend, &seen, &Settings::default(), REAL).await;
        assert_eq!(error.unwrap().stored, 2, "the walk knows the closed folder");
        let rows = backend.model.borrow().stored().rows;
        assert!(
            rows.iter()
                .any(|row| row.closed.as_deref() == Some("ignored"))
        );

        // The rule alone still stops the run.
        let backend = InMemory::new();
        std::fs::remove_file(root.join(".hadesignore")).unwrap();
        map(&backend, root).await;
        put(root, ".hadesignore", "Big\n");
        let none = Settings::default();
        assert!(
            run(&backend, &walk(root, &none), &none, REAL)
                .await
                .is_err()
        );
    }

    /// A missing disk is not hidden by a private entry.
    #[tokio::test]
    async fn the_rest_of_the_map_still_counts_beside_a_private_folder() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for n in 0..20 {
            put(root, &format!("Diary/{n}"), "");
        }
        for n in 0..5 {
            put(root, &format!("Work/{n}"), "");
        }
        put(root, "x", "");
        let backend = InMemory::new();
        assert_eq!(map(&backend, root).await.stored, 28);
        backend.applies.borrow_mut().clear();
        let private = Settings {
            private: vec!["Diary".into()],
            ..Settings::default()
        };
        // Six of the seven others, which are few beside the 28.
        std::fs::remove_dir_all(root.join("Work")).unwrap();
        let seen = walk(root, &private);
        let error = run(&backend, &seen, &private, REAL).await.unwrap_err();
        assert!(error.to_string().contains("6 of the 7 "), "{error}");
        // And with nothing but the private folder there.
        std::fs::remove_file(root.join("x")).unwrap();
        let seen = walk(root, &private);
        let error = run(&backend, &seen, &private, REAL).await.unwrap_err();
        assert!(error.to_string().contains("7 of the 7 "), "{error}");
        assert!(error.to_string().contains("21 more"), "{error}");
        assert!(backend.applies.borrow().is_empty());
        let dry = run(&backend, &seen, &private, DRY).await.unwrap();
        assert_eq!(dry.would_stop, Some(true));
        assert!(dry.stop_text.contains("7 of the 7 "), "{}", dry.stop_text);
    }

    #[tokio::test]
    async fn half_of_the_map_may_go() {
        let dir = tempfile::tempdir().unwrap();
        for n in 0..10 {
            put(dir.path(), &format!("{n}"), "");
        }
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        for n in 0..5 {
            std::fs::remove_file(dir.path().join(format!("{n}"))).unwrap();
        }
        assert_eq!(map(&backend, dir.path()).await.stored, 5);
    }

    /// Both ways in which a folder is not read, on a real tree.
    #[tokio::test]
    async fn a_folder_that_cannot_be_read_once_keeps_its_keys() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Docs/a/b", "");
        put(root, "Docs/diary/may", "");
        put(root, "x", "");
        let backend = InMemory::new();
        map(&backend, root).await;
        let before = backend.model.borrow().stored().rows;
        backend.applies.borrow_mut().clear();

        put(root, "Docs/.hadesignore", "./a\n");
        let summary = map(&backend, root).await;
        assert!(backend.applies.borrow().is_empty());
        assert_eq!((summary.stored, summary.kept), (6, 4));
        assert_eq!(summary.kept_in[0].place, "Docs");
        std::fs::remove_file(root.join("Docs/.hadesignore")).unwrap();
        if !is_superuser() {
            let _locked = Locked::new(root.join("Docs"));
            assert_eq!(map(&backend, root).await.kept, 4);
        }
        assert_eq!(map(&backend, root).await.sent, Sent::default());
        assert_eq!(backend.model.borrow().stored().rows, before);

        put(root, "Docs/.hadesignore", "./a\n");
        let private = Settings {
            private: vec!["Docs/diary".into()],
            ..Settings::default()
        };
        let summary = map_with(&backend, root, &private).await;
        assert_eq!((summary.sent.ops.gone, summary.kept), (2, 2));
        let paths = backend.model.borrow().paths();
        assert_eq!(paths, ["Docs", "Docs/a", "Docs/a/b", "x"]);
    }

    #[tokio::test]
    async fn a_folder_moved_with_a_link_left_behind_keeps_its_keys() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Media/a", "");
        put(root, "proj/src/main", "");
        put(root, "proj/b", "");
        let backend = InMemory::new();
        map(&backend, root).await;
        std::fs::rename(root.join("proj"), root.join("Media/proj")).unwrap();
        std::os::unix::fs::symlink("Media/proj", root.join("proj")).unwrap();
        let ops = map(&backend, root).await.sent.ops;
        assert_eq!((ops.moves, ops.add, ops.gone), (1, 1, 0));
    }

    #[test]
    fn a_new_key_is_32_lowercase_hex_and_two_are_never_equal() {
        let keys: std::collections::HashSet<String> = (0..1_000).map(|_| new_key()).collect();
        assert_eq!(keys.len(), 1_000);
        for key in keys {
            let hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
            assert!(key.len() == 32 && key.bytes().all(hex), "{key}");
        }
    }

    fn marked(mapped: &[&str], not_mapped: &[&str]) -> Settings {
        let list = |entries: &[&str]| entries.iter().map(|e| e.to_string()).collect::<Vec<_>>();
        Settings {
            mapped: Some(list(mapped)),
            not_mapped: list(not_mapped),
            ..Settings::default()
        }
    }

    fn assert_in_no_request(backend: &InMemory, names: &[&str]) {
        let bodies = backend.bodies();
        assert!(!bodies.is_empty());
        for body in bodies {
            let text = body.to_string();
            for name in names {
                assert!(!text.contains(name), "{name} in {text}");
            }
        }
    }

    #[tokio::test]
    async fn a_folder_without_a_mark_is_in_no_request() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Docs/a.md", "text");
        put(root, "Docs/unmarked-sub/unmarked-inside", "text");
        put(root, "Docs/.unmarked-hidden/unmarked-deep", "text");
        put(root, "unmarked-folder/unmarked-file", "text");
        put(root, "unmarked-loose", "text");
        let settings = marked(&["Docs"], &["Docs/unmarked-sub"]);
        let backend = InMemory::new();
        let summary = map_with(&backend, root, &settings).await;
        assert_eq!(summary.stored, 2);
        // And again after a change, for the other calls.
        put(root, "Docs/b.md", "text");
        put(root, "unmarked-folder/unmarked-more", "text");
        let summary = map_with(&backend, root, &settings).await;
        assert_eq!(summary.sent.ops.add, 1);
        assert_in_no_request(&backend, &["unmarked"]);
        let summary = serde_json::to_string(&summary).unwrap();
        assert!(!summary.contains("unmarked"), "{summary}");
    }

    #[tokio::test]
    async fn a_mark_deep_down_sends_only_the_way() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "way/further/marked/x.md", "text");
        put(root, "way/unmarked-file", "text");
        put(root, "way/unmarked-sibling/unmarked-inside", "text");
        put(root, "way/further/unmarked-file", "text");
        let backend = InMemory::new();
        let summary = map_with(&backend, root, &marked(&["way/further/marked"], &[])).await;
        assert_eq!(summary.stored, 4);
        for path in ["way", "way/further", "way/further/marked/x.md"] {
            backend.model.borrow().key(path);
        }
        assert_in_no_request(&backend, &["unmarked"]);
    }

    /// As a folder that was made private, what was read of it goes too and is no
    /// deleted file. It counts for the stop, which a private one does not.
    #[tokio::test]
    async fn a_folder_that_lost_its_mark_leaves_no_row() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for number in 0..9 {
            put(root, &format!("gone/f{number}"), "text");
        }
        put(root, "gone/.cache/x", "text");
        put(root, "kept/a", "text");
        put(root, "top", "text");
        let backend = InMemory::new();
        map(&backend, root).await;
        backend.model.borrow_mut().set_read("gone/f0");
        backend.applies.borrow_mut().clear();
        let settings = marked(&["kept"], &[]);
        let dry = run(&backend, &walk(root, &settings), &settings, DRY)
            .await
            .unwrap();
        assert_eq!(dry.would_stop, Some(true));
        assert!(dry.would_take_back > Some(0));
        let accepted = Asked {
            allow_large_removal: true,
            ..REAL
        };
        let seen = walk(root, &settings);
        let summary = run(&backend, &seen, &settings, accepted).await.unwrap();
        assert_eq!(summary.stored, 2);
        assert_eq!(summary.gone_and_read, 0);
        let stored = backend.model.borrow().stored();
        let mut names: Vec<_> = stored.rows.iter().map(|row| row.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, ["a", "kept"]);
        for body in backend.applies.borrow().iter() {
            for op in body["ops"].as_array().unwrap() {
                assert_eq!(op["reason"], "private", "{op}");
            }
        }
    }

    /// A folder that is now only the way to a mark keeps its name. Its files go as
    /// those of a private folder, also one that an entry of `mapped` names.
    #[tokio::test]
    async fn a_folder_that_became_the_way_loses_its_files() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "a/b/kept.md", "text");
        put(root, "a/named.md", "text");
        put(root, "a/other.md", "text");
        let backend = InMemory::new();
        map_with(&backend, root, &marked(&["a"], &[])).await;
        backend.model.borrow_mut().set_read("a/named.md");
        backend.applies.borrow_mut().clear();
        let settings = marked(&["a/b", "a/named.md"], &[]);
        let summary = map_with(&backend, root, &settings).await;
        assert_eq!((summary.stored, summary.gone_and_read), (3, 0));
        let applies = backend.applies.borrow();
        let ops: Vec<&Value> = applies
            .iter()
            .flat_map(|body| body["ops"].as_array().unwrap())
            .filter(|op| op["op"] == "gone")
            .collect();
        assert_eq!(ops.len(), 2);
        assert!(ops.iter().all(|op| op["reason"] == "private"), "{ops:?}");
    }

    /// A folder that is not mapped and that was renamed is not listed any more, and
    /// its rows still know it. What was read of it goes, and stays no gone file.
    #[tokio::test]
    async fn a_row_of_a_folder_that_is_not_mapped_goes_by_its_identity() {
        for made_again in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            put(root, "Docs/before/x.md", "text");
            let backend = InMemory::new();
            let settings = marked(&["Docs"], &[]);
            map_with(&backend, root, &settings).await;
            backend.model.borrow_mut().set_read("Docs/before/x.md");
            std::fs::rename(root.join("Docs/before"), root.join("Docs/after")).unwrap();
            if made_again {
                put(root, "Docs/before/y.md", "text");
            }
            backend.applies.borrow_mut().clear();
            let settings = marked(&["Docs"], &["Docs/after"]);
            let summary = map_with(&backend, root, &settings).await;
            assert_eq!(summary.gone_and_read, 0, "{made_again}");
            let stored = backend.model.borrow().stored();
            assert!(
                !stored.rows.iter().any(|row| row.name == "x.md"),
                "{made_again}"
            );
            assert_in_no_request(&backend, &["after"]);
        }
    }

    #[tokio::test]
    async fn what_is_stored_below_a_folder_that_cannot_be_read_stays_on_the_way() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/b/c/x.md", "text");
        let backend = InMemory::new();
        let settings = marked(&["a/b/c"], &[]);
        map_with(&backend, dir.path(), &settings).await;
        backend.model.borrow_mut().set_read("a/b/c/x.md");
        let _locked = Locked::new(dir.path().join("a/b"));
        let summary = map_with(&backend, dir.path(), &settings).await;
        assert_eq!((summary.sent.ops.gone, summary.stored), (0, 4));
    }

    /// A misspelled entry of `mapped` would take all that was read, and for good.
    #[tokio::test]
    async fn rows_that_lose_their_mark_count_for_the_large_removal_stop() {
        let dir = tempfile::tempdir().unwrap();
        for number in 0..9 {
            put(dir.path(), &format!("Documents/f{number}"), "text");
        }
        put(dir.path(), "kept/a", "text");
        let backend = InMemory::new();
        map_with(&backend, dir.path(), &marked(&["Documents", "kept"], &[])).await;
        backend.model.borrow_mut().set_read("Documents/f0");
        backend.applies.borrow_mut().clear();
        for settings in [
            marked(&["Documnets", "kept"], &[]),
            marked(&["Documents", "kept"], &["Documents"]),
        ] {
            let seen = walk(dir.path(), &settings);
            let dry = run(&backend, &seen, &settings, DRY).await.unwrap();
            assert_eq!(dry.would_stop, Some(true));
            let error = run(&backend, &seen, &settings, REAL).await.unwrap_err();
            assert!(
                error.to_string().contains("--allow-large-removal"),
                "{error}"
            );
            assert!(backend.applies.borrow().is_empty());
        }
        // Private ones stop nothing, as before.
        let settings = Settings {
            private: vec!["Documents".into()],
            ..marked(&["Documents", "kept"], &[])
        };
        let summary = map_with(&backend, dir.path(), &settings).await;
        assert_eq!(summary.stored, 2);
    }

    #[tokio::test]
    async fn a_run_takes_no_more_than_was_said() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "text");
        put(dir.path(), "a/y", "text");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        std::fs::remove_file(dir.path().join("a/x")).unwrap();
        std::fs::remove_file(dir.path().join("a/y")).unwrap();
        backend.applies.borrow_mut().clear();
        let settings = Settings::default();
        let seen = walk(dir.path(), &settings);
        let asked = Asked {
            no_more_than: Some(Removal { gone: 1, read: 0 }),
            ..REAL
        };
        let error = run(&backend, &seen, &settings, asked).await.unwrap_err();
        assert!(error.to_string().contains("more would go"), "{error}");
        assert!(backend.applies.borrow().is_empty());
        let asked = Asked {
            no_more_than: Some(Removal { gone: 2, read: 0 }),
            ..REAL
        };
        run(&backend, &seen, &settings, asked).await.unwrap();
    }

    /// What was mapped before a folder turned out to hold keys goes with what was
    /// read of it, and stops no run.
    #[tokio::test]
    async fn rows_of_a_folder_that_holds_keys_go_as_private_ones_do() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for number in 0..9 {
            put(root, &format!("d/ssh/f{number}"), "text");
        }
        put(root, "d/a", "text");
        let backend = InMemory::new();
        let settings = marked(&["d"], &[]);
        map_with(&backend, root, &settings).await;
        backend.model.borrow_mut().set_read("d/ssh/f0");
        std::os::unix::fs::symlink("d/ssh", root.join(".ssh")).unwrap();
        backend.applies.borrow_mut().clear();
        let summary = map_with(&backend, root, &settings).await;
        assert_eq!(summary.stored, 2);
        let ops: Vec<Value> = backend
            .applies
            .borrow()
            .iter()
            .flat_map(|batch| batch["ops"].as_array().unwrap().clone())
            .collect();
        assert!(ops.iter().all(|op| op["reason"] == "private"), "{ops:?}");
    }

    /// Of `.claude` under a second name only the plans and the memory stay.
    #[tokio::test]
    async fn rows_of_claude_under_a_second_name_go_but_for_plans_and_memory() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for file in [
            "todos/t",
            "plans/p",
            "projects/n/memory/m",
            "projects/n/t",
            "s",
        ] {
            put(root, &format!("d/claude/{file}"), "text");
        }
        let backend = InMemory::new();
        let settings = marked(&["d"], &[]);
        map_with(&backend, root, &settings).await;
        std::os::unix::fs::symlink("d/claude", root.join(".claude")).unwrap();
        map_with(&backend, root, &settings).await;
        let stored = backend.model.borrow().stored();
        let present = stored.rows.iter().filter(|row| row.present);
        let mut names: Vec<&str> = present.map(|row| row.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            ["claude", "d", "m", "memory", "n", "p", "plans", "projects"]
        );
    }

    /// The folder went to `.claude` and a new one took its place: what was mapped
    /// there goes as private, but for the plans and the memory of a project.
    #[tokio::test]
    async fn rows_of_a_folder_that_became_claude_are_taken_back() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for file in [
            "todos/t",
            "plans/p",
            "projects/n/memory/m",
            "projects/n/t",
            "s",
        ] {
            put(root, &format!("d/claude/{file}"), "text");
        }
        let backend = InMemory::new();
        let settings = marked(&["d"], &[]);
        map_with(&backend, root, &settings).await;
        std::fs::rename(root.join("d/claude"), root.join(".claude")).unwrap();
        std::fs::create_dir(root.join("d/claude")).unwrap();
        let before = backend.model.borrow().stored();
        backend.applies.borrow_mut().clear();
        let accepted = Asked {
            allow_large_removal: true,
            ..REAL
        };
        let seen = walk(root, &settings);
        run(&backend, &seen, &settings, accepted).await.unwrap();
        let applies = backend.applies.borrow();
        let ops = applies
            .iter()
            .flat_map(|batch| batch["ops"].as_array().unwrap());
        let mut said: Vec<(&str, &str)> = ops
            .filter(|op| op["op"] == "gone")
            .map(|op| {
                let row = before
                    .rows
                    .iter()
                    .find(|row| op["key"] == *row.key)
                    .unwrap();
                (row.name.as_str(), op["reason"].as_str().unwrap_or(""))
            })
            .collect();
        said.sort_unstable();
        let private = |name| (name, "private");
        assert_eq!(
            said,
            [
                ("m", ""),
                ("memory", ""),
                ("n", "private"),
                ("p", ""),
                ("plans", ""),
                private("projects"),
                private("s"),
                private("t"),
                private("t"),
                private("todos"),
            ]
        );
    }

    #[tokio::test]
    async fn a_file_that_became_the_way_leaves_with_what_was_read_of_it() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/s.md", "text");
        put(dir.path(), "a/x.md", "text");
        let backend = InMemory::new();
        map_with(&backend, dir.path(), &marked(&["a"], &[])).await;
        backend.model.borrow_mut().set_read("a/s.md");
        let settings = marked(&["a", "a/s.md/child"], &["a/s.md"]);
        let summary = map_with(&backend, dir.path(), &settings).await;
        assert_eq!(backend.model.borrow().paths(), ["a", "a/x.md"]);
        assert_eq!((summary.gone_and_read, summary.stored), (0, 2));
    }

    /// The bound of a run holds over what it reads again after a conflict.
    #[tokio::test]
    async fn the_bound_of_what_goes_holds_over_the_whole_run() {
        let dir = tempfile::tempdir().unwrap();
        for n in 0..=BATCH_OPS {
            put(dir.path(), &format!("{n}.md"), "");
        }
        put(dir.path(), "kept", "");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        for n in 0..=BATCH_OPS {
            std::fs::remove_file(dir.path().join(format!("{n}.md"))).unwrap();
        }
        // After the first batch another writer adds a row, and the next one conflicts.
        backend.other_writer.borrow_mut().replace(json!({
            "op": "add", "key": new_key(), "parent": "root", "name": "other",
            "node": {"kind": "folder", "dev": "1", "ino": "1", "btime": null,
                     "closed": null, "repo": false},
        }));
        let asked = Asked {
            allow_large_removal: true,
            no_more_than: Some(Removal {
                gone: BATCH_OPS as u64 + 1,
                read: 0,
            }),
            ..REAL
        };
        let walk = walk(dir.path(), &Settings::default());
        let error = run(&backend, &walk, &Settings::default(), asked)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("more would go than was said"),
            "{error}"
        );
        assert!(error.to_string().contains("sent already"), "{error}");
        // The second batch of the first pass, which was refused, and nothing after it.
        assert_eq!(backend.model.borrow().present(), 3);
    }

    /// A page that is closed, or a newer plan, ends the reading of files.
    #[test]
    fn hashing_ends_when_it_is_stopped() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a", "text");
        put(dir.path(), "b", "text");
        let walk = walk(dir.path(), &Settings::default());
        let candidates: Vec<usize> = (1..walk.entries.len()).collect();
        let mut hashes = HashMap::new();
        let asked = std::cell::Cell::new(0);
        let stop = || {
            asked.set(asked.get() + 1);
            // The first file, and the end of its reading.
            asked.get() > 3
        };
        let mut hashed = Hashed::default();
        hash_all(&walk, &candidates, &mut hashes, &mut hashed, &stop).unwrap();
        assert_eq!(hashes.len(), 1);
    }
}

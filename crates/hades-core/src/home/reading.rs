//! Which chosen files a read takes, and what it records of each (g13 step 3).
//!
//! One rule, [`judge`], decides about one file. The dry run, the plan of a job and
//! the answer for a named file all come from it, so they cannot differ.
//!
//! What was read from a file hangs on one edge, `home_reading_edges/<file key>`:
//! a document under the file's key, or a code file under a key made of its code
//! root and its place below it. The edge is written before the reading is stored,
//! see [`intend`]. So whatever a read that was cut off left behind can be found
//! from the file, by the next read, by a forget and by the rule of privacy.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::choice::Choices;
use super::choose::statement;
use super::covered::{Road, Upload, roads, upload_of};
use super::fault::Fault;
use super::list::{SERVER_BYTES, folders_of, parent_of, read_error};
use super::rules::{now_stamp, stamp_before};
use super::{
    FILES, MAX_CODE_BYTES, MAX_NAME_BYTES, READ_MAX_FILES, READING, ROOT_KEY, VIEW_MAX_DEPTH,
    VIEW_MAX_PATH, choices, in_transaction,
};
use crate::db::collections::CODEBASE;
use crate::db::keys::scoped_file_key;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// Where a document's row is: the default profile's collection.
pub(crate) const DOCUMENTS: &str = "documents";
/// Rows of the map that are held at once.
const PAGE: usize = 2_000;
/// Rows in one response, and the largest such response. A row is under 5 KB, as in
/// `put.rs`, and its edge adds under 2 KB.
const ROWS_AT_ONCE: u32 = 100;
const ROWS_BYTES: usize = 800 * 1024;
/// The longest text of one failure, in characters.
pub const MAX_DETAIL: usize = 300;
/// Where a text that is short in every good row is cut, one more than a hash has.
const CUT: usize = 65;
/// Where an id is cut. The longest is a code key: 101 characters, and the
/// collection.
const CUT_ID: usize = 200;
/// Edges that are marked with one statement.
const MARKS_AT_ONCE: usize = 1_000;
/// Old readings that one edge may name. Each is one move of a code file whose old
/// row could not be removed.
pub const MAX_OLD: usize = 16;
/// Extensions that the counts name. The rest is counted as [`OTHER`].
const MAX_EXTENSIONS: usize = 100;
const OTHER: &str = "other";
/// Files that a plan names as failed. It counts the others.
pub const MAX_FAILED: usize = 200;
/// Edges that are written in one transaction.
const INTENTS: usize = 500;

/// One chosen file that a read takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToRead {
    pub key: String,
    /// Its place: the names of the folders below the code root and its own, and for
    /// a document its own name alone.
    pub names: Vec<String>,
    pub content_hash: String,
    pub size: u64,
    /// A read died while it was at this file and others, so it is read alone.
    pub alone: bool,
}

/// The files of one code root.
#[derive(Debug, Default)]
pub struct CodeRoot {
    /// The key of a folder, or [`ROOT_KEY`].
    pub root: String,
    /// The files to read.
    pub files: Vec<ToRead>,
    /// Files that are read already. The files to read are linked to them, and they
    /// are never stored again.
    pub context: Vec<ToRead>,
}

/// What one job reads.
#[derive(Debug, Default)]
pub struct ReadPlan {
    pub documents: Vec<ToRead>,
    pub code: Vec<CodeRoot>,
    pub counts: Counts,
    /// The named files that are not read. Empty when no file was named.
    pub not_read: Vec<NotRead>,
    /// At most [`MAX_FAILED`] of the files that no read can take, with those that an
    /// earlier read could not take as they are.
    pub failed: Vec<Unreadable>,
    /// How many of `counts.cannot_read` are documents.
    pub failed_documents: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct Counts {
    pub chosen: u64,
    pub current: u64,
    /// Documents that wait.
    pub documents: u64,
    /// Code files that wait.
    pub code_files: u64,
    /// Code roots with such a file.
    pub code_roots: u64,
    pub needs_bytes: u64,
    pub not_taken: u64,
    /// Files that wait and do not fit into this job.
    pub left: u64,
    /// Files that no read can take: too large, too deep, in a root too large, or
    /// failed in an earlier read with the bytes that they still have.
    pub cannot_read: u64,
    /// Files that nothing here reads, by extension.
    pub unrouted: BTreeMap<String, u64>,
    /// Whether the whole map was looked at.
    pub complete: bool,
}

/// Which files a read is about.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Which {
    /// The row keys that a request names. `None` is the whole chosen set.
    pub only: Option<Vec<String>>,
    /// Readings made before this time are made again.
    pub older_than: Option<String>,
}

/// How long a failure stands whose cause may not be the file. An extractor that lacks
/// a model says the same of each file as one that cannot read it.
const DOUBT_LASTS: Duration = Duration::from_secs(24 * 60 * 60);

/// What a look at the map is asked for.
#[derive(Debug, Default)]
struct Asked<'a> {
    older_than: Option<&'a str>,
    /// The request names the file, so it is tried again whatever happened to it.
    named: bool,
    /// A failure in doubt from before this time is tried again.
    doubt_until: String,
}

impl<'a> Asked<'a> {
    fn new(older_than: Option<&'a str>, named: bool) -> Self {
        Self {
            older_than,
            named,
            doubt_until: stamp_before(DOUBT_LASTS),
        }
    }

    /// Whether the failure on the edge stands for a file with this content.
    fn stands(&self, failed: &Value, hash: &str) -> bool {
        let before = |time: &str| failed["at"].as_str().is_none_or(|at| at < time);
        failed["hash"] == hash
            && !self.named
            && !self.older_than.is_some_and(before)
            && !(failed["doubt"] == true && before(&self.doubt_until))
    }
}

/// A named file that is not read, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NotRead {
    pub key: String,
    pub reason: &'static str,
}

/// A file, or for `root_too_large` a folder, that no read can take.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Unreadable {
    pub key: String,
    pub reason: &'static str,
    pub detail: String,
}

// ---------------------------------------------------------------------------
// The rule
// ---------------------------------------------------------------------------

/// Where a file's reading belongs.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Place {
    Document { name: String },
    Code { root: String, names: Vec<String> },
}

impl Place {
    fn id(&self, key: &str) -> String {
        match self {
            Self::Document { .. } => document_id(key),
            Self::Code { root, names } => code_id(root, names),
        }
    }
}

/// The id of the document that is read from a file.
pub fn document_id(file: &str) -> String {
    format!("{}/{file}", DOCUMENTS)
}

/// The id of the code file at this place below a code root.
pub fn code_id(root: &str, names: &[String]) -> String {
    let key = scoped_file_key(root, &names.join("/"));
    format!("{}/{key}", CODEBASE.files)
}

/// What a read does with one file.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    NotMapped,
    Gone,
    NotChosen,
    /// Step 2 does not take such a file.
    NotTaken,
    /// Nothing here reads it.
    Unrouted,
    NeedsBytes,
    /// No read can take it, for this reason.
    Unreadable(&'static str),
    /// An earlier read could not take these bytes.
    Failed(&'static str, String),
    Current(Place),
    Read(Place),
}

/// Decide about one file: `row` is its row, `reading` its edge and whether the row
/// at its end is there and whole, `road` the folders above it.
fn judge(
    row: &Value,
    reading: &Value,
    road: Option<&Road>,
    choices: &Choices,
    asked: &Asked<'_>,
) -> Verdict {
    if row.is_null() {
        return Verdict::NotMapped;
    }
    if row["present"] != true {
        return Verdict::Gone;
    }
    let route = row["route"].as_str().unwrap_or("unrouted");
    match upload_of(row, road.map(|road| &road.above), choices) {
        Upload::Unknown | Upload::NotChosen => return Verdict::NotChosen,
        Upload::NotTaken("unrouted") => return Verdict::Unrouted,
        Upload::NotTaken(_) => return Verdict::NotTaken,
        // The Makefile of a project is taken along, and no parser here reads it.
        Upload::Wanted | Upload::Kept if !matches!(route, "document" | "code") => {
            return Verdict::Unrouted;
        }
        Upload::Wanted => return Verdict::NeedsBytes,
        Upload::Kept => {}
    }
    let (Some(road), Some(key), Some(name), Some(hash)) = (
        road,
        row["_key"].as_str(),
        row["name"].as_str(),
        row["content_hash"].as_str(),
    ) else {
        return Verdict::NeedsBytes;
    };
    let place = if route == "document" {
        Place::Document { name: name.into() }
    } else if row["size"]
        .as_u64()
        .is_none_or(|size| size > MAX_CODE_BYTES)
    {
        return Verdict::Unreadable("too_large");
    } else {
        match code_place(road, key, name, reading["root"].as_str(), choices) {
            Some((root, names)) => Place::Code { root, names },
            None => return Verdict::Unreadable("too_deep"),
        }
    };
    let failed = &reading["failed"];
    let stopped = failed["reason"] == STOPPED;
    let old = asked
        .older_than
        .is_some_and(|than| reading["read_at"].as_str().is_none_or(|at| at < than));
    let current = reading["whole"] == true
        && reading["hash"] == hash
        && reading["to"] == place.id(key).as_str()
        && !old;
    // A file that ended a read is not parsed for the links of others either.
    if (stopped || !current) && asked.stands(failed, hash) {
        let detail = failed["detail"].as_str().unwrap_or_default();
        Verdict::Failed(reason_text(&failed["reason"]), detail.into())
    } else if current {
        Verdict::Current(place)
    } else {
        Verdict::Read(place)
    }
}

/// The reason of a file at which a read died.
const STOPPED: &str = "stopped";
const STOPPED_LINKING: &str = "a read ended while it made the links between the files of its \
     project. The project is tried again after a day, when one of them has other bytes, with \
     --again, and when a request names one";
const STOPPED_DOUBT: &str = "two reads were ended from outside while they were at this file. It \
     is tried again after a day, when it has other bytes, with --again, and when a request \
     names it";
const STOPPED_DETAIL: &str = "the read of it ended the whole job. It is tried again when it \
     has other bytes, with --again, and when a request names it";

/// The one spelling of a stored reason.
fn reason_text(stored: &Value) -> &'static str {
    ["extract", "embed", "not_utf8", STOPPED]
        .into_iter()
        .find(|reason| stored == reason)
        .unwrap_or("store")
}

/// The code root of a file and its place below it.
///
/// The root that is recorded stays while it is above the file: a folder that
/// becomes a repository later must not give every file below it a new key.
/// Otherwise it is the nearest repository, and otherwise the folder of the choice.
///
/// `None` when the root is so far up that no tree can hold the file.
fn code_place(
    road: &Road,
    file: &str,
    name: &str,
    recorded: Option<&str>,
    choices: &Choices,
) -> Option<(String, Vec<String>)> {
    // How many of the steps lie below a folder. The home folder lies above all.
    let below = |key: &str| {
        if key == ROOT_KEY {
            return (!road.cut()).then_some(road.steps.len());
        }
        road.steps.iter().position(|step| step.key == key)
    };
    let kept = recorded.filter(|root| *root == ROOT_KEY || below(root).is_some());
    let root = match kept {
        Some(root) => root,
        None => match road.steps.iter().find(|step| step.repo) {
            Some(repo) => &repo.key,
            // A repository further up than the tree is deep.
            None if road.in_repo() => return None,
            None => {
                let chosen = choices.chosen_at(file, name, road.nodes())?;
                let folder = || road.steps.first().map_or(ROOT_KEY, |step| &step.key);
                if chosen == file { folder() } else { chosen }
            }
        },
    };
    let steps = road.steps.get(..below(root)?)?;
    let mut names: Vec<String> = steps.iter().rev().map(|step| step.name.clone()).collect();
    names.push(name.into());
    let bytes = names.iter().map(|name| name.len() + 1).sum::<usize>() - 1;
    (steps.len() <= VIEW_MAX_DEPTH && bytes <= VIEW_MAX_PATH).then(|| (root.into(), names))
}

/// What the map says about a file's content: the state that a row and the hash of
/// its reading give.
pub fn state_of(row: &Value, reading_hash: Option<&str>) -> &'static str {
    if row["present"] != true {
        return "gone";
    }
    let Some(hash) = reading_hash else {
        return "mapped";
    };
    let same = |a: &str, b: &str| !row[a].is_null() && row[a] == row[b];
    let current =
        row["content_hash"] == hash && same("size", "hashed_size") && same("mtime", "hashed_mtime");
    if current { "current" } else { "drifted" }
}

// ---------------------------------------------------------------------------
// The walk over the map
// ---------------------------------------------------------------------------

/// One file as a walk gives it, with what was decided.
struct Seen {
    key: String,
    row: Value,
    verdict: Verdict,
    /// See [`ToRead::alone`].
    alone: bool,
}

impl Seen {
    fn to_read(&self, place: &Place) -> ToRead {
        ToRead {
            key: self.key.clone(),
            names: match place {
                Place::Document { name } => vec![name.clone()],
                Place::Code { names, .. } => names.clone(),
            },
            content_hash: self.row["content_hash"].as_str().unwrap_or_default().into(),
            size: self.row["size"].as_u64().unwrap_or_default(),
            alone: self.alone,
        }
    }
}

/// Which rows a walk looks at.
enum Part<'a> {
    /// Every present file.
    All,
    /// The present code files.
    Code,
    /// Those of them with a reading below one of these code roots.
    Roots(&'a [String]),
}

/// What a query gives of the file row `d` and its edge `e`, bounded whatever is
/// stored, as in `put.rs`. `whole` says that the row at the end of the edge is
/// there, that a code file does not wait for its links, and that it is of this file: at one
/// place there can be one file after another.
fn seen_aql() -> String {
    let text = |of: &str, field: &str, cut: usize| {
        format!("IS_STRING({of}.{field}) ? LEFT({of}.{field}, {cut}) : null")
    };
    let number = |field: &str| format!("{field}: IS_NUMBER(d.{field}) ? d.{field} : null");
    let mut row: Vec<String> = [
        "_key",
        "parent",
        "ext",
        "route",
        "mtime",
        "content_hash",
        "hashed_mtime",
        "kept_at",
    ]
    .iter()
    .map(|field| format!("{field}: {}", text("d", field, CUT)))
    .collect();
    row.extend([
        format!("name: {}", text("d", "name", MAX_NAME_BYTES + 1)),
        number("size"),
        number("hashed_size"),
        "link: d.link != false".into(),
        "present: d.present == true".into(),
    ]);
    let (documents, files) = (DOCUMENTS, CODEBASE.files);
    format!(
        "{{ row: d == null ? null : {{ {row} }}, reading: e == null ? null : {{ \
           to: {to}, hash: {hash}, root: {root}, read_at: {read_at}, lost: {lost}, \
           failed: e.failed == null ? null : {{ {failed} }}, \
           whole: LENGTH(FOR x IN {documents} FILTER x._id == e._to LIMIT 1 RETURN 1) \
             + LENGTH(FOR x IN {files} FILTER x._id == e._to \
                 AND x.relationships_pending != true AND x.home_file == e._key \
                 LIMIT 1 RETURN 1) > 0 }} }}",
        row = row.join(", "),
        to = text("e", "_to", CUT_ID),
        hash = text("e", "hash", CUT),
        root = text("e", "root", CUT),
        read_at = text("e", "read_at", CUT),
        lost = text("e", "lost", CUT),
        failed = [
            format!("hash: {}", text("e.failed", "hash", CUT)),
            format!("reason: {}", text("e.failed", "reason", CUT)),
            format!("detail: {}", text("e.failed", "detail", MAX_DETAIL)),
            format!("at: {}", text("e.failed", "at", CUT)),
            "doubt: e.failed.doubt == true".into(),
        ]
        .join(", "),
    )
}

fn page_limits(rows: usize) -> FoldLimits {
    FoldLimits {
        batch_size: ROWS_AT_ONCE,
        response_bytes: ROWS_BYTES,
        max_rows: rows as u64,
        server_memory_bytes: SERVER_BYTES,
    }
}

async fn rows(pool: &ArangoPool, aql: &str, bind: Value) -> Result<Vec<Value>, HandlerError> {
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    query::query_fold(pool, aql, bind, page_limits(PAGE), Vec::new(), keep, ())
        .await
        .map_err(read_error)
}

/// Decide about each of `found`, and hand it on. `Ok(false)` when the time is over
/// or `each` wants no more.
///
/// It holds the page, 2,000 rows of 9 KB, and the roads of 256 folders, 6 MiB.
async fn decide(
    pool: &ArangoPool,
    choices: &Choices,
    asked: &Asked<'_>,
    found: Vec<Value>,
    deadline: Option<Instant>,
    each: &mut (dyn FnMut(Seen) + Send),
) -> Result<bool, HandlerError> {
    let mut readings: BTreeMap<String, Value> = BTreeMap::new();
    let mut waiting = VecDeque::new();
    for mut entry in found {
        let row = entry["row"].take();
        if let Some(key) = row["_key"].as_str() {
            readings.insert(key.into(), entry["reading"].take());
            waiting.push_back(row);
        }
    }
    while !waiting.is_empty() {
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Ok(false);
        }
        let folders = folders_of(&waiting);
        let roads = roads(pool, &folders, choices).await?;
        while let Some(row) = waiting.pop_front_if(|row| folders.contains(parent_of(row))) {
            let key = row["_key"].as_str().unwrap_or_default().to_owned();
            let reading = readings.remove(&key).unwrap_or_default();
            let road = roads.get(parent_of(&row));
            let verdict = judge(&row, &reading, road, choices, asked);
            let alone = !reading["lost"].is_null() && reading["lost"] == row["content_hash"];
            each(Seen {
                key,
                row,
                verdict,
                alone,
            });
            // As in `keep_chosen`: a name against 8,000 patterns takes a while.
            tokio::task::yield_now().await;
        }
    }
    Ok(true)
}

/// Look at every present file of the part, in the order of the keys. `Ok(false)`
/// when the deadline ended it.
async fn walk(
    pool: &ArangoPool,
    choices: &Choices,
    part: Part<'_>,
    asked: &Asked<'_>,
    deadline: Option<Instant>,
    each: &mut (dyn FnMut(Seen) + Send),
) -> Result<bool, HandlerError> {
    let (route, root) = match part {
        Part::All => ("", ""),
        Part::Code => (" AND d.route == \"code\"", ""),
        Part::Roots(_) => (" AND d.route == \"code\"", " FILTER e.root IN @roots"),
    };
    let aql = format!(
        "FOR d IN {FILES} FILTER d._key > @after AND d.present == true{route} SORT d._key \
           LET e = DOCUMENT(CONCAT(\"{READING}/\", d._key)){root} LIMIT {PAGE} RETURN {}",
        seen_aql()
    );
    let mut after = String::new();
    loop {
        let mut bind = json!({"after": after});
        if let Part::Roots(roots) = part {
            bind["roots"] = json!(roots);
        }
        let found = rows(pool, &aql, bind).await?;
        let more = found.len() == PAGE;
        if let Some(key) = found.last().and_then(|last| last["row"]["_key"].as_str()) {
            after = key.into();
        }
        if !decide(pool, choices, asked, found, deadline, each).await? {
            return Ok(false);
        }
        if !more {
            return Ok(true);
        }
    }
}

// ---------------------------------------------------------------------------
// The plan
// ---------------------------------------------------------------------------

/// How many files a code root holds, and how many of them wait.
#[derive(Debug, Default, Clone, Copy)]
struct Root {
    files: usize,
    waiting: u64,
}

/// What a walk gathers.
#[derive(Default)]
struct Tally {
    counts: Counts,
    /// The first documents that wait, `limit` of them.
    documents: Vec<ToRead>,
    /// A home folder has as many code roots as repositories and choices.
    roots: BTreeMap<String, Root>,
    failed: Vec<Unreadable>,
    failed_documents: u64,
}

impl Tally {
    fn fail(&mut self, files: u64, key: String, reason: &'static str, detail: String) {
        self.counts.cannot_read += files;
        if self.failed.len() < MAX_FAILED {
            self.failed.push(Unreadable {
                key,
                reason,
                detail,
            });
        }
    }

    fn unrouted(&mut self, ext: &str) {
        let unrouted = &mut self.counts.unrouted;
        let room = unrouted.contains_key(ext) || unrouted.len() < MAX_EXTENSIONS;
        let name = if room { ext } else { OTHER };
        *unrouted.entry(name.into()).or_default() += 1;
    }

    fn take(&mut self, seen: Seen, limit: usize) {
        if !matches!(
            seen.verdict,
            Verdict::NotMapped | Verdict::Gone | Verdict::NotChosen
        ) {
            self.counts.chosen += 1;
        }
        match &seen.verdict {
            Verdict::NotMapped | Verdict::Gone | Verdict::NotChosen => {}
            Verdict::NotTaken => self.counts.not_taken += 1,
            Verdict::Unrouted => self.unrouted(seen.row["ext"].as_str().unwrap_or_default()),
            Verdict::NeedsBytes => self.counts.needs_bytes += 1,
            Verdict::Unreadable(reason) => {
                let detail = match *reason {
                    "too_large" => {
                        format!("a code file of more than {MAX_CODE_BYTES} bytes is not read")
                    }
                    _ => format!(
                        "it lies more than {VIEW_MAX_DEPTH} folders or {VIEW_MAX_PATH} bytes \
                         below its code root"
                    ),
                };
                self.fail(1, seen.key, reason, detail);
            }
            Verdict::Failed(reason, detail) => {
                self.failed_documents += u64::from(seen.row["route"] == "document");
                let (reason, detail) = (*reason, detail.clone());
                self.fail(1, seen.key, reason, detail);
            }
            Verdict::Current(place) => {
                self.counts.current += 1;
                if let Place::Code { root, .. } = place {
                    self.roots.entry(root.clone()).or_default().files += 1;
                }
            }
            Verdict::Read(place @ Place::Document { .. }) => {
                self.counts.documents += 1;
                if self.documents.len() < limit {
                    self.documents.push(seen.to_read(place));
                }
            }
            Verdict::Read(Place::Code { root, .. }) => {
                self.counts.code_files += 1;
                let root = self.roots.entry(root.clone()).or_default();
                root.files += 1;
                root.waiting += 1;
            }
        }
    }

    /// Choose what fits into one job: whole code roots in the order of their keys,
    /// and then documents. What does not fit is left for the next job.
    fn fit(&mut self, limit: usize) -> Vec<String> {
        let waiting: Vec<(String, Root)> = std::mem::take(&mut self.roots)
            .into_iter()
            .filter(|(_, root)| root.waiting > 0)
            .collect();
        self.counts.code_roots = waiting.len() as u64;
        let mut room = limit;
        let mut taken = Vec::new();
        for (key, root) in waiting {
            if root.files > limit {
                let detail = format!(
                    "this folder holds {} chosen code files that belong together, and one read \
                     takes {limit}",
                    root.files
                );
                self.fail(root.waiting, key, "root_too_large", detail);
            } else if root.files > room {
                self.counts.left += root.waiting;
            } else {
                room -= root.files;
                taken.push(key);
            }
        }
        self.documents.truncate(room);
        self.counts.left += self.counts.documents - self.documents.len() as u64;
        taken
    }
}

/// What the next job reads. `budget`: end the look at the map after it, which
/// `counts.complete` then says. A job gives none.
///
/// It holds the plan, at most 20,000 files with a place of at most 3,000 bytes and
/// so 60 MiB in the worst case and 10 MiB in a usual one, and one page.
pub async fn plan(
    pool: &ArangoPool,
    which: &Which,
    budget: Option<Duration>,
) -> Result<ReadPlan, HandlerError> {
    plan_within(pool, which, budget, READ_MAX_FILES).await
}

/// [`plan`] with another number of files, so that a test needs few of them.
#[doc(hidden)]
pub async fn plan_within(
    pool: &ArangoPool,
    which: &Which,
    budget: Option<Duration>,
    limit: usize,
) -> Result<ReadPlan, HandlerError> {
    let deadline = budget.map(|budget| Instant::now() + budget);
    let older_than = which.older_than.as_deref();
    let asked = Asked::new(older_than, false);
    let choices = choices(pool).await?;
    let mut tally = Tally::default();
    let mut not_read = Vec::new();
    // The named code files, by root. A walk gives the others.
    let mut code: BTreeMap<String, CodeRoot> = BTreeMap::new();

    if let Some(keys) = &which.only {
        for seen in look_at(pool, &choices, keys, older_than).await? {
            if let Some(reason) = reason_of(&seen.verdict) {
                not_read.push(NotRead {
                    key: seen.key.clone(),
                    reason,
                });
            }
            if let Verdict::Read(place @ Place::Code { root, .. }) = &seen.verdict {
                let file = seen.to_read(place);
                code.entry(root.clone()).or_default().files.push(file);
            }
            tally.take(seen, limit);
        }
        // Counted again: the walk below finds every file that is read already, the
        // named ones among them.
        tally.roots.clear();
        let roots: Vec<String> = code.keys().cloned().collect();
        let mut named = BTreeSet::new();
        for (key, root) in &code {
            named.extend(root.files.iter().map(|file| file.key.clone()));
            let files = root.files.len();
            let waiting = files as u64;
            tally.roots.insert(key.clone(), Root { files, waiting });
        }
        tally.counts.complete = true;
        if !roots.is_empty() {
            let mut each = |seen: Seen| {
                if let Verdict::Current(place @ Place::Code { root, .. }) = &seen.verdict
                    && !named.contains(&seen.key)
                    && let Some(code) = code.get_mut(root)
                {
                    let held = tally.roots.entry(root.clone()).or_default();
                    held.files += 1;
                    if held.files <= limit {
                        code.context.push(seen.to_read(place));
                    }
                }
            };
            // `older_than` is about the named files alone.
            tally.counts.complete = walk(
                pool,
                &choices,
                Part::Roots(&roots),
                &Asked::new(None, false),
                deadline,
                &mut each,
            )
            .await?;
        }
        let taken: BTreeSet<String> = tally.fit(limit).into_iter().collect();
        code.retain(|root, _| taken.contains(root));
    } else {
        let mut each = |seen| tally.take(seen, limit);
        tally.counts.complete =
            walk(pool, &choices, Part::All, &asked, deadline, &mut each).await?;
        let taken = tally.fit(limit);
        code.extend(taken.into_iter().map(|root| (root, CodeRoot::default())));
        if !code.is_empty() && tally.counts.complete {
            let room = limit - tally.documents.len();
            tally.counts.left += gather(pool, &choices, &asked, &mut code, room).await?;
        }
    }
    let code = code
        .into_iter()
        .map(|(root, code)| CodeRoot { root, ..code });
    Ok(ReadPlan {
        documents: tally.documents,
        code: code.collect(),
        counts: tally.counts,
        not_read,
        failed: tally.failed,
        failed_documents: tally.failed_documents,
    })
}

/// Fill the code roots that were taken with their files.
///
/// The map can have grown since they were counted. A root with only a part of its
/// files would lose links, so one that does not fit any more is left out whole, and
/// the number of its waiting files is given back.
async fn gather(
    pool: &ArangoPool,
    choices: &Choices,
    asked: &Asked<'_>,
    code: &mut BTreeMap<String, CodeRoot>,
    limit: usize,
) -> Result<u64, HandlerError> {
    let mut held = 0;
    let mut dropped: BTreeMap<String, u64> = BTreeMap::new();
    let mut each = |seen: Seen| {
        let (place, waits) = match &seen.verdict {
            Verdict::Read(place) => (place, true),
            Verdict::Current(place) => (place, false),
            _ => return,
        };
        let Place::Code { root, .. } = place else {
            return;
        };
        if let Some(left) = dropped.get_mut(root) {
            *left += u64::from(waits);
            return;
        }
        let Some(files) = code.get_mut(root) else {
            return;
        };
        if held == limit {
            let left = files.files.len() as u64 + u64::from(waits);
            held -= files.files.len() + files.context.len();
            code.remove(root);
            dropped.insert(root.clone(), left);
            return;
        }
        held += 1;
        let file = seen.to_read(place);
        if waits {
            files.files.push(file);
        } else {
            files.context.push(file);
        }
    };
    walk(pool, choices, Part::Code, asked, None, &mut each).await?;
    code.retain(|_, root| !root.files.is_empty());
    Ok(dropped.values().sum())
}

/// The counts of [`plan`] alone. It holds no names of files but those of the
/// documents that would be read.
pub async fn count(
    pool: &ArangoPool,
    older_than: Option<&str>,
    budget: Option<Duration>,
) -> Result<Counts, HandlerError> {
    let deadline = budget.map(|budget| Instant::now() + budget);
    let choices = choices(pool).await?;
    let mut tally = Tally::default();
    let mut each = |seen| tally.take(seen, READ_MAX_FILES);
    let asked = Asked::new(older_than, false);
    let complete = walk(pool, &choices, Part::All, &asked, deadline, &mut each).await?;
    tally.fit(READ_MAX_FILES);
    tally.counts.complete = complete;
    Ok(tally.counts)
}

/// Which of the named files are to be read, and why each other one is not. It reads
/// their rows alone.
pub async fn named(
    pool: &ArangoPool,
    keys: &[String],
    older_than: Option<&str>,
) -> Result<(Vec<String>, Vec<NotRead>), HandlerError> {
    let choices = choices(pool).await?;
    let (mut read, mut not_read) = (Vec::new(), Vec::new());
    for seen in look_at(pool, &choices, keys, older_than).await? {
        match reason_of(&seen.verdict) {
            Some(reason) => not_read.push(NotRead {
                key: seen.key,
                reason,
            }),
            None => read.push(seen.key),
        }
    }
    Ok((read, not_read))
}

/// Why a named file is not read. A file that no read can take is no such file: it
/// starts the job, which names it as failed and says why.
fn reason_of(verdict: &Verdict) -> Option<&'static str> {
    match verdict {
        Verdict::NotMapped => Some("not_mapped"),
        Verdict::Gone => Some("gone"),
        Verdict::NotChosen => Some("not_chosen"),
        Verdict::NotTaken => Some("not_taken"),
        Verdict::Unrouted => Some("unrouted"),
        Verdict::NeedsBytes => Some("needs_bytes"),
        Verdict::Current(_) => Some("current"),
        Verdict::Unreadable(_) | Verdict::Failed(..) | Verdict::Read(_) => None,
    }
}

/// Decide about the files with these keys, which a request names, in the order of the
/// keys as given.
async fn look_at(
    pool: &ArangoPool,
    choices: &Choices,
    keys: &[String],
    older_than: Option<&str>,
) -> Result<Vec<Seen>, HandlerError> {
    let aql = format!(
        "FOR d IN {FILES} FILTER d._key IN @keys \
           LET e = DOCUMENT(CONCAT(\"{READING}/\", d._key)) LIMIT {PAGE} RETURN {}",
        seen_aql()
    );
    let found = rows(pool, &aql, json!({"keys": keys})).await?;
    let mut seen: BTreeMap<String, Seen> = BTreeMap::new();
    let mut each = |one: Seen| {
        seen.insert(one.key.clone(), one);
    };
    let asked = Asked::new(older_than, true);
    decide(pool, choices, &asked, found, None, &mut each).await?;
    let missing = |key: &String| Seen {
        key: key.clone(),
        row: Value::Null,
        verdict: Verdict::NotMapped,
        alone: false,
    };
    Ok(keys
        .iter()
        .map(|key| seen.remove(key).unwrap_or_else(|| missing(key)))
        .collect())
}

// ---------------------------------------------------------------------------
// The record
// ---------------------------------------------------------------------------

/// A reading that is about to be stored, or was.
#[derive(Debug, Clone)]
pub struct Reading {
    /// The key of the file's row.
    pub file: String,
    /// The id of the document or the code file.
    pub to: String,
    /// The hash of the bytes that were read.
    pub hash: String,
    /// The code root, for a code file.
    pub root: Option<String>,
    pub job: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recorded {
    /// The reading is of the bytes that the map shows.
    Current,
    /// It is recorded, and the file changed since, or left the home folder and kept
    /// its row.
    Drifted,
    /// The file has no row any more. Nothing was recorded, and the caller removes
    /// what it stored.
    LeftTheMap,
    /// The edge names [`MAX_OLD`] old readings already.
    TooManyOldRows,
}

/// The ids that an edge names beside `to`: its old ones, its last target and what a
/// read that was cut off was about to store.
fn others(edge: &Value, to: &str) -> Vec<String> {
    let old = edge["old"].as_array().into_iter().flatten();
    let ids = old.chain([&edge["_to"], &edge["next"]]);
    let ids: BTreeSet<&str> = ids.filter_map(Value::as_str).collect();
    ids.into_iter()
        .filter(|id| *id != to)
        .map(String::from)
        .collect()
}

/// The edge that says what is about to be stored, `None` when the stored one says
/// it already. `Err` when it would name too many old readings.
fn intended(edge: &Value, reading: &Reading) -> Result<Option<Value>, Recorded> {
    let others = others(edge, &reading.to);
    if others.len() > MAX_OLD {
        return Err(Recorded::TooManyOldRows);
    }
    if edge.is_null() {
        let mut edge = edge_of(reading);
        edge["hash"] = Value::Null;
        return Ok(Some(edge));
    }
    let mut next = edge.clone();
    let to = edge["_to"].as_str().unwrap_or_default();
    // What hangs on the edge stays there until the new reading is stored.
    let old: Vec<&String> = others.iter().filter(|id| *id != to).collect();
    next["old"] = json!(old);
    next["next"] = if to == reading.to {
        Value::Null
    } else {
        json!(reading.to)
    };
    let same = edge["next"] == next["next"] && (edge["old"] == next["old"] || old.is_empty());
    Ok((!same).then_some(next))
}

fn edge_of(reading: &Reading) -> Value {
    let mut edge = json!({
        "_key": reading.file, "_from": format!("{FILES}/{}", reading.file), "_to": reading.to,
        "hash": reading.hash, "job": reading.job, "old": [],
    });
    if let Some(root) = &reading.root {
        edge["root"] = json!(root);
    }
    edge
}

/// The row and the edge of each file, in the order of the keys, as the transaction
/// sees them. An edge is under 4 KiB and the fields of a row under 1 KiB.
async fn read_both(db: &ArangoPool, keys: &[&str]) -> Result<Vec<Value>, ArangoError> {
    let aql = format!(
        "FOR k IN @keys \
           LET d = DOCUMENT(CONCAT(\"{FILES}/\", k)) LET e = DOCUMENT(CONCAT(\"{READING}/\", k)) \
           RETURN {{key: k, row: d == null ? null : KEEP(d, \"present\", \"state\", \"size\", \
             \"mtime\", \"content_hash\", \"hashed_size\", \"hashed_mtime\"), \
             edge: e == null ? null : UNSET(e, \"_id\", \"_rev\")}}"
    );
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    let limits = page_limits(keys.len());
    let found = query::query_fold(
        db,
        &aql,
        json!({"keys": keys}),
        limits,
        Vec::new(),
        keep,
        (),
    )
    .await?;
    if found.len() != keys.len() {
        return Err(ArangoError::Request("a reading was not looked up".into()));
    }
    Ok(found)
}

/// Say on the edges what is about to be stored. It gives, for each reading that must
/// not be stored, why: the file left the map, or its edge names too many old rows.
///
/// This comes before the reading, so a read that is killed leaves nothing in the
/// database that the file does not lead to.
pub async fn intend(
    pool: &ArangoPool,
    readings: &[Reading],
) -> Result<BTreeMap<String, Recorded>, HandlerError> {
    let mut refused = BTreeMap::new();
    for group in readings.chunks(INTENTS) {
        let group = group.to_vec();
        let mut found = in_transaction(
            pool,
            &[READING],
            &[FILES],
            "recording what a read is about to store",
            move |db| async move {
                let keys: Vec<&str> = group.iter().map(|r| r.file.as_str()).collect();
                let both = read_both(&db, &keys).await?;
                let mut edges = Vec::new();
                let mut refused = BTreeMap::new();
                for (reading, both) in group.iter().zip(&both) {
                    if both["row"].is_null() || both["edge"]["leaving"] == true {
                        refused.insert(reading.file.clone(), Recorded::LeftTheMap);
                        continue;
                    }
                    match intended(&both["edge"], reading) {
                        Ok(edge) => edges.extend(edge),
                        Err(why) => {
                            refused.insert(reading.file.clone(), why);
                        }
                    }
                }
                write_edges(&db, &edges).await?;
                Ok(refused)
            },
        )
        .await?;
        refused.append(&mut found);
    }
    Ok(refused)
}

async fn write_edges(db: &ArangoPool, edges: &[Value]) -> Result<(), ArangoError> {
    if edges.is_empty() {
        return Ok(());
    }
    let aql =
        format!("FOR e IN @edges INSERT e INTO {READING} OPTIONS {{overwriteMode: \"replace\"}}");
    statement(db, &aql, json!({"edges": edges})).await?;
    Ok(())
}

/// Record a reading that is stored: the edge, and the state of the row.
///
/// The row is read again here. A code file also gets the key of the file it is the
/// reading of: at one place there can be one file after another, and only the last
/// one's reading may be removed with it.
pub async fn record(pool: &ArangoPool, reading: Reading) -> Result<Recorded, HandlerError> {
    let code = reading.root.is_some();
    let written: &[&str] = if code {
        &[FILES, READING, CODEBASE.files]
    } else {
        &[FILES, READING]
    };
    in_transaction(
        pool,
        written,
        &[],
        "recording a reading",
        move |db| async move {
            let both = read_both(&db, &[&reading.file]).await?;
            let (row, edge) = (&both[0]["row"], &both[0]["edge"]);
            if row.is_null() || edge["leaving"] == true {
                return Ok(Recorded::LeftTheMap);
            }
            let old = others(edge, &reading.to);
            if old.len() > MAX_OLD {
                return Ok(Recorded::TooManyOldRows);
            }
            let mut next = edge_of(&reading);
            next["old"] = json!(old);
            next["read_at"] = json!(now_stamp());
            write_edges(&db, &[next]).await?;
            let state = state_of(row, Some(&reading.hash));
            let aql = format!("UPDATE {{_key: @key, state: @state}} IN {FILES}");
            statement(&db, &aql, json!({"key": reading.file, "state": state})).await?;
            if code {
                let files = CODEBASE.files;
                let aql = format!(
                    "FOR f IN {files} FILTER f._id == @id AND f.home_file != @key \
                   UPDATE f WITH {{home_file: @key}} IN {files}"
                );
                statement(&db, &aql, json!({"id": reading.to, "key": reading.file})).await?;
            }
            Ok(if state == "current" {
                Recorded::Current
            } else {
                Recorded::Drifted
            })
        },
    )
    .await
}

/// What is written of the files at which a read died. `doubt`: it did not die by itself.
fn stopped_note(doubt: bool) -> Value {
    let detail = if doubt { STOPPED_DOUBT } else { STOPPED_DETAIL };
    json!({"reason": STOPPED, "detail": detail, "at": now_stamp(), "doubt": doubt})
}

/// Write to the edges of the files of `filter` what `with` says, an AQL object. A field
/// that is null goes. The object has a name in the statement, because AQL reads the `IN`
/// after a `a ? b : c` as the operator.
async fn mark(
    pool: &ArangoPool,
    filter: &str,
    with: &str,
    bind: Value,
) -> Result<(), HandlerError> {
    let aql = format!(
        "FOR e IN {READING} FILTER {filter} LET marked = {with} UPDATE e WITH marked IN {READING} \
           OPTIONS {{mergeObjects: false, keepNull: false}}"
    );
    statement(pool, &aql, bind).await.map_err(read_error)?;
    Ok(())
}

/// Keep on its edge why a file could not be read. These bytes do not wait any more, so
/// they hold up no other file, and each read names them with this reason.
pub async fn note_failure(
    pool: &ArangoPool,
    file: &ToRead,
    reason: &'static str,
    detail: &str,
    fault: Fault,
) -> Result<(), HandlerError> {
    if fault == Fault::Outside {
        // An older failure that was tried again on request does not stand any more.
        let with = "{failed: null, trying: null, lost: null}";
        return mark(pool, "e._key == @file", with, json!({"file": file.key})).await;
    }
    let detail: String = detail.chars().take(MAX_DETAIL).collect();
    let failed = json!({
        "hash": file.content_hash, "reason": reason, "detail": detail, "at": now_stamp(),
        "doubt": fault == Fault::Doubt,
    });
    mark(
        pool,
        "e._key == @file AND e.leaving != true",
        "{failed: @failed, trying: null, lost: null}",
        json!({"file": file.key, "failed": failed}),
    )
    .await
}

/// Say on its edge that this file is worked on now, and take that off the one before
/// it. A parser that uses up its stack or the memory ends the process, and then this
/// mark is all that tells the next read which file it was.
pub async fn trying(
    pool: &ArangoPool,
    before: Option<&str>,
    file: &str,
    hash: &str,
    job: &str,
) -> Result<(), HandlerError> {
    mark(
        pool,
        "e._key IN [@file, @before]",
        "{trying: e._key == @file ? {hash: @hash, job: @job} : null, \
           lost: e._key == @file ? e.lost : null}",
        json!({"file": file, "before": before, "hash": hash, "job": job}),
    )
    .await
}

/// Say on the edges of these files, with their hashes, that the links between them are
/// made now. That step works on a project as a whole, so when the process dies there, all
/// of them are named and the next read goes on with other projects.
pub async fn linking(
    pool: &ArangoPool,
    files: &[(&str, &str)],
    job: &str,
) -> Result<(), HandlerError> {
    let aql = format!(
        "FOR f IN @files FOR e IN {READING} FILTER e._key == f[0] \
           UPDATE e WITH {{trying: {{hash: f[1], job: @job, linking: true}}}} IN {READING} \
           OPTIONS {{mergeObjects: false}}"
    );
    for group in files.chunks(MARKS_AT_ONCE) {
        let bind = json!({"files": group, "job": job});
        statement(pool, &aql, bind).await.map_err(read_error)?;
    }
    Ok(())
}

/// This file is not worked on any more, and the read of it did not die.
pub async fn untry(pool: &ArangoPool, file: &str) -> Result<(), HandlerError> {
    let with = "{trying: null, lost: null}";
    mark(pool, "e._key == @file", with, json!({"file": file})).await
}

/// A read that ended by itself, and perhaps could not take its last mark off.
pub async fn ended(pool: &ArangoPool, job: &str) -> Result<(), HandlerError> {
    let bind = json!({"job": job});
    mark(pool, "e.trying.job == @job", "{trying: null}", bind).await
}

/// What becomes of a mark when its read has died: the file is blamed when `blamed`
/// holds, and otherwise the next read takes it alone.
fn judged(blamed: &str) -> String {
    format!(
        "({blamed}) \
           ? {{failed: MERGE(@stopped, {{hash: e.trying.hash}}, \
               e.trying.linking == true ? {{detail: @linking, doubt: true}} : {{}}), trying: null, lost: null}} \
           : {{lost: e.trying.hash, trying: null}}"
    )
}

/// A read that somebody ended from outside: the backend stopped, or the time of the job
/// was over. The files it was at are not blamed. One at which a read was ended before is
/// in doubt now: perhaps it takes too long each time. It is tried again after a day.
pub async fn ended_from_outside(pool: &ArangoPool, job: &str) -> Result<(), HandlerError> {
    let with = judged("e.lost == e.trying.hash");
    let bind = json!({"job": job, "stopped": stopped_note(true), "linking": STOPPED_LINKING});
    mark(pool, "e.trying.job == @job", &with, bind).await
}

/// Blame the file at which the last read died. When that read was at several files, no
/// one can tell which it was, and each is read alone now. When it made the links of a
/// project, that is all files of the project, and they are in doubt: a kill proves nothing
/// of a single one. For whoever holds the read lock, at the start.
pub async fn blame_the_last(pool: &ArangoPool) -> Result<(), HandlerError> {
    let found = rows(
        pool,
        &format!(
            "FOR e IN {READING} FILTER e.trying != null \
               COLLECT linking = e.trying.linking == true WITH COUNT INTO n \
               RETURN {{linking, n}}"
        ),
        json!({}),
    )
    .await?;
    if found.is_empty() {
        return Ok(());
    }
    let at_files = found.iter().find(|one| one["linking"] == false);
    let one = at_files.is_some_and(|one| one["n"] == 1);
    let with = judged("@one OR e.trying.linking == true OR e.lost == e.trying.hash");
    let bind = json!({"one": one, "stopped": stopped_note(false), "linking": STOPPED_LINKING});
    mark(pool, "e.trying != null", &with, bind).await
}

/// Bring `state` in step with the edges and the stamps, and give the number of rows
/// that changed. `only`: these files and no other.
///
/// It is what makes a touched file, and one that came back, current again: nothing
/// is read for them. A row that changed since it was looked at is passed over.
pub async fn settle(pool: &ArangoPool, only: Option<&[String]>) -> Result<u64, HandlerError> {
    let named = if only.is_some() {
        " AND e._key IN @only"
    } else {
        ""
    };
    let aql = format!(
        "FOR e IN {READING} FILTER e._key > @after{named} SORT e._key LIMIT {PAGE} \
           LET d = DOCUMENT(CONCAT(\"{FILES}/\", e._key)) \
           RETURN {{key: e._key, hash: IS_STRING(e.hash) ? LEFT(e.hash, {CUT}) : null, \
             row: d == null ? null : KEEP(d, \"_rev\", \"present\", \"state\", \"size\", \
               \"mtime\", \"content_hash\", \"hashed_size\", \"hashed_mtime\")}}"
    );
    let write = format!(
        "LET done = (FOR c IN @changes FOR d IN {FILES} \
           FILTER d._key == c.key AND d._rev == c.rev \
           UPDATE d WITH {{state: c.state}} IN {FILES} RETURN 1) RETURN LENGTH(done)"
    );
    let mut after = String::new();
    let mut changed = 0;
    loop {
        let mut bind = json!({"after": after});
        if let Some(only) = only {
            bind["only"] = json!(only);
        }
        let found = rows(pool, &aql, bind).await?;
        let changes: Vec<Value> = found.iter().filter_map(change_of).collect();
        if !changes.is_empty() {
            let done = statement(pool, &write, json!({"changes": changes}))
                .await
                .map_err(read_error)?;
            changed += done.as_u64().unwrap_or(0);
        }
        match found.last().and_then(|last| last["key"].as_str()) {
            Some(key) if found.len() == PAGE => after = key.into(),
            _ => return Ok(changed),
        }
    }
}

/// The state that a row should have, when it has another.
fn change_of(found: &Value) -> Option<Value> {
    let row = &found["row"];
    if row.is_null() {
        return None;
    }
    let state = state_of(row, found["hash"].as_str());
    (row["state"] != state)
        .then(|| json!({"key": found["key"], "rev": row["_rev"], "state": state}))
}

#[cfg(test)]
mod tests {
    use super::super::choice::{Choice, Rule};
    use super::super::covered::Step;
    use super::*;

    const T1: &str = "2026-12-24T10:11:12.123456789Z";
    const T2: &str = "2026-12-25T10:11:12.123456789Z";
    const T3: &str = "2026-12-26T10:11:12.123456789Z";

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    fn hash(n: usize) -> String {
        format!("{n:064x}")
    }

    fn include(nodes: &[&str]) -> Choices {
        Choices::new(nodes.iter().map(|node| Choice {
            node: node.to_string(),
            rule: Rule::Include,
            patterns: vec![],
        }))
    }

    /// A road from its folders, nearest first: number, name, repository or not.
    fn road(choices: &Choices, folders: &[(usize, &str, bool)]) -> Road {
        let steps = folders.iter().map(|(n, name, repo)| Step {
            key: key(*n),
            name: name.to_string(),
            repo: *repo,
        });
        Road::for_test(choices, steps.collect())
    }

    /// A kept file with the content `hash(1)`.
    fn row(n: usize, name: &str, route: &str) -> Value {
        json!({
            "_key": key(n), "parent": key(1), "name": name, "present": true, "link": false,
            "ext": name.rsplit('.').next(), "route": route, "size": 5, "mtime": T1,
            "content_hash": hash(1), "hashed_size": 5, "hashed_mtime": T1, "kept_at": T1,
        })
    }

    fn reading(to: String, hash: String, root: Option<String>) -> Value {
        json!({"to": to, "hash": hash, "root": root, "read_at": T2, "whole": true})
    }

    fn with(mut row: Value, changes: Value) -> Value {
        for (name, value) in changes.as_object().unwrap() {
            row[name] = value.clone();
        }
        row
    }

    /// A code root that grew after it was counted.
    #[tokio::test]
    async fn a_root_that_grew_leaves_the_plan_within_its_limit() {
        use crate::cursor_mock::{Mock, Reply};
        let page = |rows: Value| Reply::page(json!({"result": rows, "hasMore": false}));
        let at_home = |n, name, route| {
            json!({"row": with(row(n, name, route), json!({"parent": ROOT_KEY})),
                "reading": null})
        };
        let (a, b) = (at_home(1, "a.py", "code"), at_home(2, "b.py", "code"));
        let paper = at_home(3, "c.md", "document");
        let chosen = json!([{"key": "root-include", "node": "root", "rule": "include",
            "patterns": []}]);
        let mock = Mock::new(vec![
            page(chosen),
            page(json!([a, paper])),
            page(json!([a, b])),
        ])
        .await;
        let plan = plan_within(&mock.pool, &Which::default(), None, 2)
            .await
            .unwrap();
        let code: usize = plan.code.iter().map(|root| root.files.len()).sum();
        assert_eq!((plan.documents.len(), code), (1, 0));
        assert_eq!(plan.counts.left, 2);
    }

    #[test]
    fn a_file_is_read_for_each_reason_and_for_no_other() {
        let choices = include(&[&key(1)]);
        let road = road(&choices, &[(1, "Papers", false)]);
        let row = row(9, "a.md", "document");
        let read = reading(document_id(&key(9)), hash(1), None);
        for (case, reading, older_than, is_read) in [
            ("no edge", Value::Null, None, true),
            (
                "only planned",
                with(read.clone(), json!({"hash": null})),
                None,
                true,
            ),
            (
                "its document is gone",
                with(read.clone(), json!({"whole": false})),
                None,
                true,
            ),
            (
                "other bytes",
                with(read.clone(), json!({"hash": hash(2)})),
                None,
                true,
            ),
            (
                "another id",
                with(read.clone(), json!({"to": "codebase_files/x"})),
                None,
                true,
            ),
            ("an older reading", read.clone(), Some(T3), true),
            ("a newer reading", read.clone(), Some(T1), false),
            ("read at that very time", read.clone(), Some(T2), false),
            ("current", read.clone(), None, false),
        ] {
            let asked = Asked {
                older_than,
                ..Asked::default()
            };
            let verdict = judge(&row, &reading, Some(&road), &choices, &asked);
            assert_eq!(
                matches!(verdict, Verdict::Read(_)),
                is_read,
                "{case}: {verdict:?}"
            );
            assert_eq!(matches!(verdict, Verdict::Current(_)), !is_read, "{case}");
        }
    }

    /// The same bytes wait no more, so they hold up neither their project nor another file.
    #[test]
    fn a_file_that_failed_waits_only_when_it_can_go_well() {
        let choices = include(&[&key(1)]);
        let road = road(&choices, &[(1, "app", true)]);
        let row = row(9, "a.py", "code");
        let (root, names) = code_place(&road, &key(9), "a.py", None, &choices).unwrap();
        let whole = reading(code_id(&root, &names), hash(1), Some(root));
        let unread = with(whole.clone(), json!({"hash": null, "whole": false}));
        let failed = |edge: &Value, hash: String, reason: &str, doubt: bool| {
            let failed = json!({"hash": hash, "reason": reason, "detail": "d", "at": T2,
                "doubt": doubt});
            with(edge.clone(), json!({"failed": failed}))
        };
        let asked = |older_than, named, doubt_until: &str| Asked {
            older_than,
            named,
            doubt_until: doubt_until.into(),
        };
        let usual = || asked(None, false, T1);
        for (case, edge, asked, stands) in [
            (
                "as it was",
                failed(&unread, hash(1), "embed", false),
                usual(),
                true,
            ),
            (
                "other bytes",
                failed(&unread, hash(2), "embed", false),
                usual(),
                false,
            ),
            (
                "named",
                failed(&unread, hash(1), "embed", false),
                asked(None, true, T1),
                false,
            ),
            (
                "again",
                failed(&unread, hash(1), "embed", false),
                asked(Some(T3), false, T1),
                false,
            ),
            (
                "since",
                failed(&unread, hash(1), "embed", false),
                asked(Some(T2), false, T1),
                true,
            ),
            (
                "in doubt",
                failed(&unread, hash(1), "store", true),
                usual(),
                true,
            ),
            (
                "a day on",
                failed(&unread, hash(1), "store", true),
                asked(None, false, T3),
                false,
            ),
            (
                "sure, a day on",
                failed(&unread, hash(1), "embed", false),
                asked(None, false, T3),
                true,
            ),
            // A reading that is there is used for the links of others, unless it ends the
            // process.
            (
                "read before",
                failed(&whole, hash(1), "embed", false),
                usual(),
                false,
            ),
            (
                "it ends a read",
                failed(&whole, hash(1), STOPPED, false),
                usual(),
                true,
            ),
        ] {
            let verdict = judge(&row, &edge, Some(&road), &choices, &asked);
            assert_eq!(
                matches!(verdict, Verdict::Failed(..)),
                stands,
                "{case}: {verdict:?}"
            );
        }

        let edge = failed(&unread, hash(1), "embed", false);
        let verdict = judge(&row, &edge, Some(&road), &choices, &usual());
        let mut tally = Tally::default();
        tally.take(
            Seen {
                key: key(9),
                row,
                verdict,
                alone: false,
            },
            10,
        );
        assert!(tally.fit(10).is_empty());
        assert_eq!((tally.counts.cannot_read, tally.counts.code_files), (1, 0));
        assert_eq!(
            (tally.failed[0].reason, &*tally.failed[0].detail),
            ("embed", "d")
        );
        assert_eq!(tally.failed_documents, 0);
    }

    #[test]
    fn a_moved_document_is_not_read_and_a_moved_code_file_is() {
        let choices = include(&[&key(1)]);
        let before = road(&choices, &[(2, "src", false), (1, "app", true)]);
        let after = road(&choices, &[(3, "lib", false), (1, "app", true)]);
        let document = reading(document_id(&key(9)), hash(1), None);
        let names = ["src".to_string(), "a.py".into()];
        let code = reading(code_id(&key(1), &names), hash(1), Some(key(1)));
        let verdict = |row: &Value, reading: &Value, road: &Road| {
            judge(row, reading, Some(road), &choices, &Asked::default())
        };
        let note = row(9, "a.md", "document");
        let source = row(8, "a.py", "code");
        assert!(matches!(
            verdict(&note, &document, &before),
            Verdict::Current(_)
        ));
        assert!(matches!(
            verdict(&note, &document, &after),
            Verdict::Current(_)
        ));
        assert!(matches!(
            verdict(&source, &code, &before),
            Verdict::Current(_)
        ));
        let Verdict::Read(Place::Code { root, names }) = verdict(&source, &code, &after) else {
            panic!("a moved code file is read")
        };
        assert_eq!((root, names), (key(1), vec!["lib".into(), "a.py".into()]));
    }

    #[test]
    fn the_code_root_is_the_nearest_repo_then_the_choice() {
        let at = |choices: &Choices, folders: &[(usize, &str, bool)]| {
            code_place(&road(choices, folders), &key(9), "a.py", None, choices).unwrap()
        };
        let top = include(&[&key(3)]);
        let repos = [(1, "c", false), (2, "b", true), (3, "a", true)];
        assert_eq!(at(&top, &repos), (key(2), vec!["c".into(), "a.py".into()]));
        let plain = [(1, "c", false), (2, "b", false), (3, "a", false)];
        let below = vec!["b".into(), "c".into(), "a.py".into()];
        assert_eq!(at(&top, &plain), (key(3), below));
        // A choice on the file itself gives the folder that holds it.
        let own = include(&[&key(9)]);
        assert_eq!(at(&own, &plain), (key(1), vec!["a.py".into()]));
        assert_eq!(at(&own, &[]), (ROOT_KEY.into(), vec!["a.py".into()]));
        let all = include(&[ROOT_KEY]);
        assert_eq!(
            at(&all, &plain[2..]),
            (ROOT_KEY.into(), vec!["a".into(), "a.py".into()])
        );
    }

    #[test]
    fn a_recorded_root_is_kept_while_it_is_above_the_file() {
        let choices = include(&[&key(3)]);
        let recorded = |folders: &[(usize, &str, bool)]| {
            let road = road(&choices, folders);
            code_place(&road, &key(9), "a.py", Some(&key(3)), &choices)
                .unwrap()
                .0
        };
        let new_repo = [(1, "c", true), (2, "b", false), (3, "a", false)];
        assert_eq!(recorded(&new_repo), key(3));
        // Moved out of that root, below another choice.
        let choices = include(&[&key(4)]);
        let road = road(&choices, &[(1, "c", false), (4, "d", false)]);
        let place = code_place(&road, &key(9), "a.py", Some(&key(3)), &choices);
        assert_eq!(place.unwrap().0, key(4));
    }

    #[test]
    fn a_renamed_project_keeps_every_code_key() {
        let choices = include(&[&key(1)]);
        let id = |name| {
            let road = road(&choices, &[(2, "src", false), (1, name, true)]);
            let (root, names) = code_place(&road, &key(9), "a.py", None, &choices).unwrap();
            code_id(&root, &names)
        };
        assert_eq!(id("app"), id("renamed"));
    }

    #[test]
    fn a_place_no_tree_can_hold_is_not_read() {
        let choices = include(&[ROOT_KEY]);
        let deep = |levels: usize, name: &str| {
            let folders: Vec<_> = (1..=levels).map(|n| (n, name, false)).collect();
            code_place(&road(&choices, &folders), &key(999), "a.py", None, &choices)
        };
        assert!(deep(VIEW_MAX_DEPTH, "d").is_some());
        assert!(deep(VIEW_MAX_DEPTH + 1, "d").is_none());
        assert!(deep(VIEW_MAX_DEPTH + 40, "d").is_none());
        // 11 folders of 255 bytes and slashes, one of n bytes, and `/a.py`.
        let long = |n: usize| {
            let (wide, last) = ("d".repeat(255), "e".repeat(n));
            let mut folders: Vec<_> = (1..=11).map(|n| (n, wide.as_str(), false)).collect();
            folders.push((12, &last, false));
            code_place(&road(&choices, &folders), &key(999), "a.py", None, &choices)
        };
        let fits = VIEW_MAX_PATH - 11 * 256 - 5;
        assert!(long(fits).is_some());
        assert!(long(fits + 1).is_none());
    }

    #[test]
    fn state_of_follows_presence_then_reading_then_stamp() {
        let whole = row(9, "a.md", "document");
        for (case, row, reading, state) in [
            (
                "not present",
                with(whole.clone(), json!({"present": false})),
                Some(1),
                "gone",
            ),
            ("not read", whole.clone(), None, "mapped"),
            ("read as it is", whole.clone(), Some(1), "current"),
            ("other bytes", whole.clone(), Some(2), "drifted"),
            (
                "another time",
                with(whole.clone(), json!({"mtime": T2})),
                Some(1),
                "drifted",
            ),
            (
                "another size",
                with(whole.clone(), json!({"size": 6})),
                Some(1),
                "drifted",
            ),
            (
                "the copy is removed",
                with(whole.clone(), json!({"kept_at": null})),
                Some(1),
                "current",
            ),
            (
                "no stamp",
                with(whole, json!({"hashed_size": null, "size": null})),
                Some(1),
                "drifted",
            ),
        ] {
            let reading = reading.map(hash);
            assert_eq!(state_of(&row, reading.as_deref()), state, "{case}");
        }
    }

    #[test]
    fn each_named_file_that_is_not_read_has_the_first_reason_that_fits() {
        let choices = include(&[&key(1)]);
        let inside = road(&choices, &[(1, "app", true)]);
        let outside = road(&choices, &[(2, "app", true)]);
        let file = row(9, "a.md", "document");
        let read = reading(document_id(&key(9)), hash(1), None);
        let loose = json!({"name": "Makefile", "ext": "", "route": "unrouted"});
        for (row, road, reason) in [
            (Value::Null, &inside, Some("not_mapped")),
            (
                with(file.clone(), json!({"present": false})),
                &outside,
                Some("gone"),
            ),
            // An old copy is still there.
            (
                with(file.clone(), json!({"link": true})),
                &outside,
                Some("not_chosen"),
            ),
            (
                with(file.clone(), json!({"link": true})),
                &inside,
                Some("not_taken"),
            ),
            (
                with(file.clone(), json!({"ext": "mp3"})),
                &inside,
                Some("not_taken"),
            ),
            (with(file.clone(), loose), &inside, Some("unrouted")),
            (
                with(file.clone(), json!({"mtime": T2})),
                &inside,
                Some("needs_bytes"),
            ),
            (
                with(file.clone(), json!({"kept_at": null})),
                &inside,
                Some("needs_bytes"),
            ),
            (file, &inside, Some("current")),
        ] {
            let verdict = judge(&row, &read, Some(road), &choices, &Asked::default());
            assert_eq!(reason_of(&verdict), reason, "{row}");
        }
    }

    #[test]
    fn a_code_file_over_the_limit_is_named_and_makes_no_root_run() {
        let choices = include(&[&key(1)]);
        let road = road(&choices, &[(1, "app", true)]);
        let size = MAX_CODE_BYTES + 1;
        let row = with(
            row(9, "a.py", "code"),
            json!({"size": size, "hashed_size": size}),
        );
        let verdict = judge(&row, &Value::Null, Some(&road), &choices, &Asked::default());
        assert_eq!(verdict, Verdict::Unreadable("too_large"));
        let mut tally = Tally::default();
        tally.take(
            Seen {
                key: key(9),
                row,
                verdict,
                alone: false,
            },
            10,
        );
        assert!(tally.fit(10).is_empty());
        assert_eq!((tally.counts.cannot_read, tally.counts.chosen), (1, 1));
        assert_eq!(tally.failed[0].reason, "too_large");
    }

    #[test]
    fn a_job_takes_whole_roots_and_then_documents() {
        let mut tally = Tally::default();
        for (root, files, waiting) in [("a", 3, 1), ("b", 9, 2), ("c", 4, 4), ("d", 2, 0)] {
            tally.roots.insert(root.into(), Root { files, waiting });
        }
        let file = |n| ToRead {
            key: key(n),
            names: vec!["a.md".into()],
            content_hash: hash(1),
            size: 1,
            alone: false,
        };
        tally.documents = (0..5).map(file).collect();
        tally.counts.documents = 5;
        // `b` alone holds more than one job takes, and `c` does not fit beside `a`.
        assert_eq!(tally.fit(6), ["a"]);
        assert_eq!(tally.documents.len(), 3);
        assert_eq!(tally.counts.left, 4 + 2);
        assert_eq!(tally.counts.cannot_read, 2);
        assert_eq!(tally.failed[0].reason, "root_too_large");
        assert_eq!(tally.counts.code_roots, 3);
    }

    #[test]
    fn the_counts_name_100_extensions_and_other() {
        let mut tally = Tally::default();
        for n in 0..150 {
            tally.unrouted(&format!("x{n:03}"));
        }
        tally.unrouted("x000");
        let unrouted = &tally.counts.unrouted;
        assert_eq!(unrouted.len(), 101);
        assert_eq!((unrouted["x000"], unrouted[OTHER]), (2, 50));
    }

    #[test]
    fn an_edge_names_what_is_stored_and_what_is_about_to_be() {
        let to = |to: &str| Reading {
            file: key(9),
            to: to.into(),
            hash: hash(1),
            root: Some(key(1)),
            job: "j".into(),
        };
        let first = intended(&Value::Null, &to("codebase_files/a"))
            .unwrap()
            .unwrap();
        assert_eq!(first["_to"], "codebase_files/a");
        assert!(first["hash"].is_null());
        // The same again writes nothing.
        assert_eq!(intended(&first, &to("codebase_files/a")).unwrap(), None);

        // A new id does not take the edge off the reading that is there.
        let read = with(first, json!({"hash": hash(1)}));
        let moved = intended(&read, &to("codebase_files/b")).unwrap().unwrap();
        assert_eq!(
            (&moved["_to"], &moved["next"]),
            (&read["_to"], &json!("codebase_files/b"))
        );
        assert_eq!(moved["hash"], hash(1));
        // Cut off, and moved once more: all three are named.
        let again = intended(&moved, &to("codebase_files/c")).unwrap().unwrap();
        assert_eq!(again["old"], json!(["codebase_files/b"]));
        assert_eq!(
            others(&again, "codebase_files/c"),
            ["codebase_files/a", "codebase_files/b"]
        );
        // Back at its first place.
        let back = intended(&again, &to("codebase_files/a")).unwrap().unwrap();
        assert!(back["next"].is_null());
        assert_eq!(back["old"], json!(["codebase_files/b", "codebase_files/c"]));

        let full: Vec<String> = (0..MAX_OLD)
            .map(|n| format!("codebase_files/{n}"))
            .collect();
        let full = with(read, json!({"old": full}));
        let refused = intended(&full, &to("codebase_files/z"));
        assert_eq!(refused.unwrap_err(), Recorded::TooManyOldRows);
    }

    #[test]
    fn a_settled_row_is_written_only_when_its_state_differs() {
        let current = with(
            row(9, "a.md", "document"),
            json!({"state": "current", "_rev": "r"}),
        );
        let found = |row: &Value| json!({"key": key(9), "hash": hash(1), "row": row});
        assert_eq!(change_of(&found(&current)), None);
        assert_eq!(change_of(&found(&Value::Null)), None);
        let drifted = with(current, json!({"state": "drifted"}));
        let change = json!({"key": key(9), "rev": "r", "state": "current"});
        assert_eq!(change_of(&found(&drifted)), Some(change));
    }

    #[test]
    fn a_road_keeps_the_nearest_folders_and_says_that_it_was_cut() {
        let choices = include(&[&key(70)]);
        let folders: Vec<_> = (1..=70).map(|n| (n, "d", n == 69)).collect();
        let road = road(&choices, &folders);
        assert_eq!(road.steps.len(), super::super::covered::ROAD_STEPS);
        assert!(road.cut() && road.in_repo());
        assert_eq!(road.nodes().collect::<Vec<_>>(), [key(70)]);
        // The repository is above what was kept, so nothing says how far.
        assert_eq!(code_place(&road, &key(9), "a.py", None, &choices), None);
    }
}

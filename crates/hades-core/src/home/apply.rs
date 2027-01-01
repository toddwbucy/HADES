//! The one function that writes the home folder map (g13 step 1). Only the stamp
//! of a kept copy, four fields of a file row, is `home::put`'s (g13 step 2).
//!
//! A batch is read, checked and written in one transaction that holds the three
//! map collections exclusively. The reads are a few queries, however many ops
//! there are. The checks run op by op against a [`Map`] in memory, so an op sees
//! what the earlier ones did, and all of them come before the first write. Only
//! the difference between the rows as read and the rows as checked is written.
//!
//! The daemon is shared by all users, and any client with an entry can store
//! rows. So every read here is a stream of small responses, and what is kept of
//! it is bounded: see [`APPLY_HELD_BYTES`].

use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

use serde_json::{Map as Fields, Value, json};
use tokio::sync::{Semaphore, SemaphorePermit};

use super::files::UserFiles;
use super::links::{Leaving, TakenOut, Tried, take_out};
use super::model::{ApplyParams, Node, Op};
use super::put::{SWEEP_BUDGET, sweep_within};
use super::reconcile::ReconcileLater;
use super::rules::{
    entry_of, ext_of, kept_when_gone, name_refusal, now_stamp, route_of, state_after_back,
    state_after_change, valid_key, valid_number, valid_time,
};
use super::{
    APPLIES_AT_ONCE, APPLY_HELD_BYTES, APPLY_TURN_WAIT, CLOSED_REASONS, CONTAINS, FILES, FOLDERS,
    KEY_BYTES, MAX_BATCH_OPS, MAX_DEPTH, MAX_NAME_BYTES, MAX_WALK_FOLDERS, READING, ROOT_KEY, Stop,
    TIME_BYTES, database_error, in_transaction,
};
use crate::conversations::{self, PART_FILES};
use crate::db::query::{self, ExecutionTarget, FoldLimits};
use crate::db::{ArangoError, ArangoPool, crud};
use crate::dispatch::{HandlerError, REQUEST_DEADLINE};

/// The collections a batch writes, and so the ones it locks.
const WRITTEN: [&str; 3] = [FOLDERS, FILES, CONTAINS];
/// Those of a batch with something that the user's settings take back (g13 step 3).
const WRITTEN_WITH_READINGS: [&str; 4] = [FOLDERS, FILES, CONTAINS, READING];

/// What the removal of copies leaves of a request's time, for the reply. Making
/// and sending it takes milliseconds.
const REPLY_RESERVE: Duration = Duration::from_secs(2);

const MIB: usize = 1024 * 1024;
/// The largest single response of the database. The transport cuts it off there,
/// before the rest is read.
const RESPONSE_BYTES: usize = MIB;
/// Rows of the map in one response. A row that this module can store is under
/// 5 KiB of JSON: see [`ROW_TEXT`].
const ROWS_AT_ONCE: u32 = 100;
/// What the server may hold for one read.
const SERVER_BYTES: u64 = 64 * MIB as u64;
/// How many folders up one climb goes. Most home folders are less deep.
const CLIMB_STEP: usize = 16;
/// Climbs in one query and in one response: 256 x 16 keys are 0.14 MiB of JSON.
const CLIMBS_AT_ONCE: usize = 256;

/// The fields of a row that an op reads or writes. The rest of a row is not
/// read, so a field that a later writer adds costs nothing here, and no op
/// changes it. That holds for the stamp of a kept copy too (g13 step 2): it says
/// what lies on the disk, and only `put.rs` changes that.
const FIELDS: [&str; 18] = [
    "_key", "parent", "name", "entry", "present", "gone_at", "dev", "ino", "btime", "closed",
    "repo", "size", "mtime", "ext", "route", "state", "link", "revision",
];

/// The rows that a batch holds: one for each op, one more for the parent that an
/// op names or returns to, and the home folder.
const ROWS_HELD: usize = 2 * MAX_BATCH_OPS + 1;
/// The rows that a batch writes.
const ROWS_WRITTEN: usize = MAX_BATCH_OPS + 1;
/// The links that a batch holds: one for each climb. A climb starts above a row
/// that was read, or goes on from one that passed [`CLIMB_STEP`] folders, and the
/// budget is looked at after each query.
const LINKS_HELD: usize = ROWS_HELD + MAX_WALK_FOLDERS / CLIMB_STEP + CLIMBS_AT_ONCE;
/// The most a parsed row costs, its texts among it. A file has at most 16 of the
/// [`FIELDS`]: a map of two leaves of 632 bytes and an inner node of 728, 32
/// bytes for each field name, and 1.4 KB for the values with the longest name,
/// 3.9 KB in all.
const PARSED_ROW: usize = 4_096;
/// The most a row costs in `taken` and `inside`: its place at most twice, its
/// key and its parent, and a share of tables that are half empty.
const PLACE: usize = 1_536;
/// The most a link costs: two keys of 48 bytes with the allocator's part, and 57
/// bytes in a table that is half empty and is copied when it grows.
const LINK: usize = 320;
/// The most a write holds beside the row itself: the object around it, and the
/// write of its edge.
const WRITE: usize = 3_072;
/// The most that one written row is as JSON, with the object around it. The
/// largest one has a name of `a.` and 253 control characters, each of them six
/// bytes, and holds them in its name, its place and its extension.
const ROW_TEXT: usize = 5_120;

// The sum behind `APPLY_HELD_BYTES`, for rows as this module and the other g13
// writers store them:
//   the rows as read and the working copy: 2 x 4,001 x 4,096   31.3 MiB
//   the places and the counts of the working copy               5.9 MiB
//   the links of the walk: 37,025 x 320                        11.3 MiB
//   the writes: 2,001 x (4,096 + 3,072)                        13.7 MiB
//   the largest write request, parsed: 2,001 x (4,096 + 1,024)  9.8 MiB
//   its text, three times (a buffer that doubles, and the
//     copy that is sent): 3 x 2,001 x 5,120                    29.3 MiB
//   one response, its body twice                                2.0 MiB
//   what 100 rows of that response cost parsed                  0.4 MiB
//                                                             103.7 MiB
// The reads are over before the writes begin. What only they hold is less than
// what only the writes hold: the bind variables, at most 2,000 places in the
// same three forms.
//
// The assertion keeps the terms under the constant. It cannot tell whether a
// term is missing. The request itself is not in the sum.
//
// With kept copies (g13 step 2) the keys of the `gone` ops are held beside the
// batch: 2,000 x 72, 0.1 MiB. The copies are removed after the commit, when all
// of the above is gone, and that holds under 20 MiB (see `put::sweep`).
//
// A document of another shape breaks the sum, as it does for `home_list` (see
// `list.rs`). Its text is bounded all the same, by `RESPONSE_BYTES` for each
// response. No MCP client can store one: `Op` refuses a field it does not know.
const _: () = assert!(
    ROWS_HELD * (2 * PARSED_ROW + PLACE)
        + LINKS_HELD * LINK
        + ROWS_WRITTEN * (PARSED_ROW + WRITE)
        + ROWS_WRITTEN * (PARSED_ROW + 1_024)
        + 3 * ROWS_WRITTEN * ROW_TEXT
        + 2 * RESPONSE_BYTES
        + ROWS_AT_ONCE as usize * PARSED_ROW
        <= APPLY_HELD_BYTES
);

/// Apply one batch of changes to the map, all of it or none.
///
/// The batch names the revision it was made against. The exclusive locks are
/// held from before that revision is read until the commit, so of two batches
/// made against one revision only the first is applied.
pub async fn apply(pool: &ArangoPool, params: ApplyParams) -> Result<Value, HandlerError> {
    apply_in_turn(pool, params, &APPLY_TURNS, APPLY_TURN_WAIT).await
}

/// The turns of the whole daemon (g13 step 1). Every `home.apply` comes through
/// [`apply()`], so this counts all of them. Today they come from the network
/// endpoint: the service refuses the home commands on the local Unix socket.
static APPLY_TURNS: Semaphore = Semaphore::const_new(APPLIES_AT_ONCE);

/// Wait for one of `turns`, and refuse the batch when none came free in time.
///
/// It is a `Conflict`, as the refusal of a third walk is (`list.rs`): the same
/// batch can be applied later, if the map has not changed.
async fn take_turn(
    turns: &'static Semaphore,
    wait: Duration,
) -> Result<SemaphorePermit<'static>, HandlerError> {
    match tokio::time::timeout(wait, turns.acquire()).await {
        Ok(Ok(turn)) => Ok(turn),
        // Out of time. The other error is a closed semaphore, and nothing closes
        // this one.
        Err(_) | Ok(Err(_)) => Err(HandlerError::Conflict(format!(
            "at most {APPLIES_AT_ONCE} batches are applied at once, and no turn came free \
             within {} seconds. Nothing was applied",
            APPLY_TURN_WAIT.as_secs()
        ))),
    }
}

/// Run `work` in a turn. It is called with the locks of the database held.
///
/// Calls on one database so queue on its locks without a turn, and use one turn
/// between them. Taken before the locks, both turns could wait for the locks of
/// one busy database, and one client would keep every other one out.
///
/// The turn is the first local of this future, so it is dropped after `work` and
/// all that `work` holds: when the batch returns, is refused or fails, when it
/// panics, and when it is dropped at the time limit of the transaction or of the
/// service. A client that hangs up does not drop its batch, because the endpoint
/// runs each call on a task of its own to its end. What a batch holds are locals
/// of `work`, with one exception: a query that is under way when `work` is dropped
/// belongs to a task of its own (`db::query`), and keeps its request and the rows
/// of that one read until the server has answered or 30 seconds are over.
async fn in_turn<T>(
    turns: &'static Semaphore,
    wait: Duration,
    work: impl Future<Output = Result<T, Stop>>,
) -> Result<T, Stop> {
    let _turn = take_turn(turns, wait).await.map_err(Stop::Refused)?;
    work.await
}

/// [`apply()`] with the turns and the wait given, so a test has turns of its own.
async fn apply_in_turn(
    pool: &ArangoPool,
    params: ApplyParams,
    turns: &'static Semaphore,
    wait: Duration,
) -> Result<Value, HandlerError> {
    let count = params.ops.len();
    if count > MAX_BATCH_OPS {
        return Err(refused(format!(
            "a batch holds at most {MAX_BATCH_OPS} ops and this one holds {count}"
        )));
    }
    let mut ops = Vec::with_capacity(count);
    for (i, raw) in params.ops.into_iter().enumerate() {
        let op: Op = serde_json::from_value(raw).map_err(|error| {
            // The text repeats a word it does not know, and that may be 16 MiB.
            let text: String = error.to_string().chars().take(300).collect();
            refused(format!("op {i}: {text}"))
        })?;
        check_lengths(&op)
            .map_err(|reason| refused(format!("op {i} ({}): {reason}", op_name(&op))))?;
        ops.push(op);
    }
    let caller = params.caller.unwrap_or_else(|| "local".into());
    let revision = params.revision;
    let gone = gone_keys(&ops, false);
    let withheld = gone_keys(&ops, true);
    let files = params.files;
    let cut_talk = !gone.is_empty() && has_talk(pool).await?;

    // Armed before the commit. A batch whose outcome gets lost, and one whose request
    // is cut off, can be stored too, and its copies must not stay for that.
    let later = files
        .as_ref()
        .filter(|_| !gone.is_empty())
        .map(|files| ReconcileLater::new(pool, files));
    let mut written = if withheld.is_empty() {
        WRITTEN.to_vec()
    } else {
        WRITTEN_WITH_READINGS.to_vec()
    };
    if cut_talk {
        written.push(PART_FILES);
    }

    let applied = in_transaction(
        pool,
        &written,
        &[],
        "applying a batch to the home map",
        // A call that waits, for its locks or then for its turn, holds its parsed
        // request and nothing else. The bytes of `APPLY_HELD_BYTES` are held only
        // by a call that has its turn.
        move |db| async move {
            in_turn(
                turns,
                wait,
                run_batch(&db, revision, &ops, &caller, cut_talk),
            )
            .await
        },
    )
    .await;
    let mut reply = match applied {
        Ok(reply) => reply,
        Err(error) => {
            // Any other error is a refusal, and then nothing was stored.
            if let Some(later) = later
                && !matches!(error, HandlerError::Query { .. })
            {
                later.not_needed();
            }
            return Err(error);
        }
    };
    // The turn is free again: what follows holds little (see above).
    let start = tokio::time::Instant::now();
    let budget = time_left();
    let mut all_removed = true;
    if let Some(files) = files.as_ref().filter(|_| !gone.is_empty())
        && !remove_copies(pool, files, &gone, budget).await
    {
        reply["copies_left"] = json!(true);
        all_removed = false;
    }
    if !withheld.is_empty() {
        let budget = budget.saturating_sub(start.elapsed());
        let out = remove_readings(pool, files.as_ref(), &withheld, budget).await;
        reply["withheld"]["readings"] = json!(out.readings);
        reply["withheld"]["links_cut"] = json!(out.links_cut);
        if !out.finished {
            reply["readings_left"] = json!(true);
            all_removed = false;
        }
        if out.names_left {
            reply["names_left"] = json!(true);
            all_removed = false;
        }
    }
    if let Some(later) = later
        && all_removed
    {
        later.not_needed();
    }
    Ok(reply)
}

/// Whether this database has a collection for the links of conversations.
async fn has_talk(pool: &ArangoPool) -> Result<bool, HandlerError> {
    let collections = crud::list_collections(pool, true)
        .await
        .map_err(|error| database_error(error, "applying a batch to the home map"))?;
    Ok(collections.iter().any(|one| one.name == PART_FILES))
}

/// The keys that the batch takes off, or those of them that the user's settings do.
fn gone_keys(ops: &[Op], only_withheld: bool) -> Vec<String> {
    let gone = ops.iter().filter_map(|op| match op {
        Op::Gone { key, reason } if reason.is_some() || !only_withheld => Some(key.clone()),
        _ => None,
    });
    gone.collect()
}

/// What the removals after a commit may take. The batch is stored, so its request must
/// not run out of time here, which would tell the caller that it failed. Outside the
/// service there is no deadline.
fn time_left() -> Duration {
    REQUEST_DEADLINE
        .try_with(|deadline| deadline.saturating_duration_since(tokio::time::Instant::now()))
        .map_or(SWEEP_BUDGET, |left| {
            left.saturating_sub(REPLY_RESERVE).min(SWEEP_BUDGET)
        })
}

/// Take the readings of files out of the graph that the batch marked (g13 step 3). As
/// for the copies, the batch is stored whatever happens here, and what is left has its
/// mark and is finished by [`ReconcileLater`] or by the next read.
///
/// Links that a person or an agent made to them do not hold them back: the user's own
/// settings are the one promise of privacy, and the number of cut links is reported.
async fn remove_readings(
    pool: &ArangoPool,
    files: Option<&UserFiles>,
    keys: &[String],
    budget: Duration,
) -> TakenOut {
    let mut out = TakenOut::default();
    let marked = Leaving::Marked(keys);
    let mut tried = Tried::default();
    let work = take_out(
        pool,
        files,
        None,
        marked,
        Some(budget),
        &mut out,
        &mut tried,
    );
    let why = match tokio::time::timeout(budget, work).await {
        Ok(Ok(())) => return out,
        Ok(Err(error)) => error.to_string(),
        Err(_) => "it took too long".into(),
    };
    tracing::warn!(%why, "the readings of files that were made private were not all removed");
    out
}

/// Remove the kept copies of files that a batch took off the map, once it is
/// committed (g13 step 2), and say whether that was done. What is not removed here
/// is left to [`ReconcileLater`].
///
/// The batch is stored whatever happens here, so a failure is only logged, and a
/// slow disk or database is left behind when the time is up: a call that is cut
/// off would tell the mapper that its batch failed. The text of the error names
/// no path.
async fn remove_copies(
    pool: &ArangoPool,
    files: &UserFiles,
    gone: &[String],
    budget: Duration,
) -> bool {
    let sweep = sweep_within(pool, files, Some(gone), Some(budget));
    let why = match tokio::time::timeout(budget, sweep).await {
        Ok(Ok(swept)) if swept.finished => {
            tracing::debug!(swept.removed, "removed the copies of files that are gone");
            return true;
        }
        Ok(Err(error)) => error.to_string(),
        Ok(Ok(_)) | Err(_) => "it took too long".into(),
    };
    tracing::warn!(%why, "the copies of files that are gone were not all removed");
    false
}

fn refused(reason: String) -> HandlerError {
    HandlerError::InvalidParameter {
        name: "ops".into(),
        reason: format!("{reason}. Nothing was applied"),
    }
}

/// Everything between the locks and the commit.
async fn run_batch(
    db: &ArangoPool,
    revision: u64,
    ops: &[Op],
    caller: &str,
    cut_talk: bool,
) -> Result<Value, Stop> {
    let now = now_stamp();

    let mut stored = read_rows(db, named_keys(ops)).await?;
    let held = stored
        .get(ROOT_KEY)
        .and_then(|root| root.fields["revision"].as_u64())
        .unwrap_or(0);
    if held != revision {
        return Err(Stop::Refused(HandlerError::Conflict(format!(
            "the map is at revision {held} and this batch was made against revision {revision}. \
             Nothing was applied"
        ))));
    }

    // Before the working copy is filled and before `read_around`, which counts
    // every row in `stored` there and leaves it out of its own query.
    let parents = unread_parents(ops, &stored);
    if !parents.is_empty() {
        let parents = read_rows(db, parents).await?;
        stored.extend(parents);
    }

    let mut map = Map::default();
    for (key, row) in &stored {
        map.put(key, Some(row.clone()));
    }
    read_around(db, ops, &stored, &mut map).await?;
    let ways = ways_out(ops, &stored);
    let fetch = |starts| read_climbs(db, starts);
    map.links = climb(ways, &stored, MAX_WALK_FOLDERS, fetch).await?;

    // Making the root row is a change of the map in itself, so a first batch
    // with nothing in it still gives revision 1.
    let mut changed = false;
    if !stored.contains_key(ROOT_KEY) {
        map.put(ROOT_KEY, Some(new_root(&now)));
        changed = true;
    }

    let mut applied = json!({"add": 0, "move": 0, "change": 0, "gone": 0, "back": 0});
    let mut unchanged = 0_u64;
    let mut withheld = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let kind = op_name(op);
        let was_gone = map.rows.get(op_key(op)).is_some_and(|row| !row.present());
        match map.step(op, &now) {
            Ok(true) => {
                changed = true;
                if let Op::Gone {
                    key,
                    reason: Some(_),
                } = op
                {
                    withheld.push(key);
                    // `gone` counts the rows that were present until now, so that a
                    // caller can add up how many are.
                    if was_gone {
                        continue;
                    }
                }
                applied[kind] = json!(applied[kind].as_u64().unwrap_or(0) + 1);
            }
            Ok(false) => unchanged += 1,
            Err(reason) => {
                return Err(Stop::Refused(refused(format!("op {i} ({kind}): {reason}"))));
            }
        }
    }

    let mut current = held;
    if changed {
        current += 1;
        if let Some(root) = map.rows.get_mut(ROOT_KEY) {
            root.set("revision", json!(current));
            root.set("applied_at", json!(now));
            root.set("applied_by", json!(caller));
        }
        write(db, &stored, &map.rows).await?;
        if !withheld.is_empty() {
            // In the same transaction, so there is no moment at which the row is gone
            // and nothing says that its reading must go.
            let aql = format!(
                "FOR e IN {READING} FILTER e._key IN @keys \
                   UPDATE e WITH {{leaving: true}} IN {READING}"
            );
            let bind = json!({"keys": withheld});
            query::query(db, &aql, Some(&bind), None, false, ExecutionTarget::Writer).await?;
        }
        if cut_talk {
            // A link of a conversation leads to a row of the map or to nothing (g16). What
            // the text says of a private file goes with the next run of the reader of
            // conversations, which knows the names.
            conversations::cut_file_links(db, &left_files(ops, &map.rows)).await?;
        }
    }
    let mut reply = json!({"revision": current, "applied": applied, "unchanged": unchanged});
    if !withheld.is_empty() {
        reply["withheld"] = json!({"rows": withheld.len()});
    }
    Ok(reply)
}

/// The keys that the batch takes off and that end with no row of a file. A key can
/// come back as a folder, and then no file is where a link to it leads.
fn left_files<'a>(ops: &'a [Op], rows: &HashMap<String, Row>) -> Vec<&'a str> {
    let file = |key: &str| rows.get(key).is_some_and(|row| row.kind == Kind::File);
    ops.iter()
        .filter(|op| matches!(op, Op::Gone { .. }) && !file(op_key(op)))
        .map(op_key)
        .collect()
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Add { .. } => "add",
        Op::Move { .. } => "move",
        Op::Change { .. } => "change",
        Op::Gone { .. } => "gone",
        Op::Back { .. } => "back",
    }
}

fn op_key(op: &Op) -> &str {
    match op {
        Op::Add { key, .. }
        | Op::Move { key, .. }
        | Op::Change { key, .. }
        | Op::Gone { key, .. }
        | Op::Back { key, .. } => key,
    }
}

// ---------------------------------------------------------------------------
// The working copy
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Folder,
    File,
}

impl Kind {
    fn of(node: &Node) -> Self {
        match node {
            Node::Folder { .. } => Self::Folder,
            Node::File { .. } => Self::File,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Folder => "folder",
            Self::File => "file",
        }
    }

    fn collection(self) -> &'static str {
        match self {
            Self::Folder => FOLDERS,
            Self::File => FILES,
        }
    }
}

/// One row, with those of its stored fields that are in [`FIELDS`]. A write names
/// only the fields that an op changed, so every other field stays as it is.
#[derive(Debug, Clone, PartialEq)]
struct Row {
    kind: Kind,
    fields: Fields<String, Value>,
}

impl Row {
    fn text(&self, field: &str) -> &str {
        self.fields.get(field).and_then(Value::as_str).unwrap_or("")
    }

    fn set(&mut self, field: &str, value: Value) {
        self.fields.insert(field.into(), value);
    }

    /// Set a field, or take it off the row: an absent value is never `null`.
    fn set_or_drop(&mut self, field: &str, value: Option<&String>) {
        match value {
            Some(value) => self.set(field, json!(value)),
            None => {
                self.fields.remove(field);
            }
        }
    }

    fn present(&self) -> bool {
        self.fields.get("present") == Some(&Value::Bool(true))
    }

    /// The folder this row is in, `None` for the home folder itself.
    fn parent(&self) -> Option<&str> {
        self.fields.get("parent").and_then(Value::as_str)
    }

    fn is_at(&self, parent: &str, name: &str) -> bool {
        self.parent() == Some(parent) && self.text("name") == name
    }

    fn set_place(&mut self, parent: &str, name: &str) {
        self.set("parent", json!(parent));
        self.set("name", json!(name));
        self.set("entry", json!(entry_of(parent, name)));
    }

    /// Take over what the mapper saw. Returns whether size or time changed.
    fn refresh(&mut self, node: &Node) -> bool {
        match node {
            Node::Folder {
                dev,
                ino,
                btime,
                closed,
                repo,
            } => {
                self.set("dev", json!(dev));
                self.set("ino", json!(ino));
                self.set_or_drop("btime", btime.as_ref());
                self.set_or_drop("closed", closed.as_ref());
                self.set("repo", json!(repo));
                false
            }
            Node::File {
                dev,
                ino,
                btime,
                size,
                mtime,
                link,
            } => {
                let (size, mtime) = (json!(size), json!(mtime));
                let differs = self.fields.get("size") != Some(&size)
                    || self.fields.get("mtime") != Some(&mtime);
                self.set("dev", json!(dev));
                self.set("ino", json!(ino));
                self.set_or_drop("btime", btime.as_ref());
                self.set("size", size);
                self.set("mtime", mtime);
                self.set("link", json!(link));
                differs
            }
        }
    }

    /// Make `ext` and `route` again after the name or `link` may have changed,
    /// so that they never disagree with the name.
    fn derive(&mut self) {
        if self.kind == Kind::File {
            let link = self.fields.get("link") == Some(&Value::Bool(true));
            let ext = ext_of(self.text("name"));
            let route = route_of(self.text("name"), link);
            self.set("ext", json!(ext));
            self.set("route", json!(route));
        }
    }

    /// The edge that says where this row is: its two ends.
    fn edge(&self, key: &str) -> Option<(String, String)> {
        let parent = self.parent()?;
        Some((
            format!("{FOLDERS}/{parent}"),
            format!("{}/{key}", self.kind.collection()),
        ))
    }
}

fn new_root(now: &str) -> Row {
    let mut root = Row {
        kind: Kind::Folder,
        fields: Fields::new(),
    };
    root.set("_key", json!(ROOT_KEY));
    root.set("name", json!(""));
    root.set("present", json!(true));
    root.set("first_seen", json!(now));
    root
}

/// How many rows name a folder as `parent`, and how many of them are present.
#[derive(Debug, Default, Clone, Copy)]
struct Inside {
    rows: usize,
    present: usize,
}

/// The part of the map a batch touches, as the ops so far have left it.
#[derive(Debug, Default)]
struct Map {
    /// Every row an op names, as its subject or as a parent.
    rows: HashMap<String, Row>,
    /// Who holds each `entry` an op would take.
    taken: HashMap<String, String>,
    /// What each folder that goes or closes holds. For another folder the count
    /// covers only the rows in `rows`, and nothing asks for it.
    inside: HashMap<String, Inside>,
    /// The way up through the stored folders that are in no op, made by
    /// [`climb`]: from a folder, a folder above it and how many steps that is. A
    /// folder in `rows` is newer than any link, so no link passes over one.
    links: HashMap<String, (String, usize)>,
}

/// Where the way up from a folder ends.
#[derive(Debug, PartialEq)]
enum Way {
    Home,
    /// At the folder that is to move there.
    Itself,
    /// Not at the home folder within [`MAX_DEPTH`]: it is too long, it is a ring,
    /// or a folder on it is missing.
    Nowhere,
}

impl Map {
    /// Put a row in place of the one at `key`, or take that one away. The only
    /// way a row's place changes, so `taken` and `inside` cannot fall behind.
    fn put(&mut self, key: &str, row: Option<Row>) {
        if let Some(old) = self.rows.remove(key) {
            let entry = old.text("entry");
            if self.taken.get(entry).is_some_and(|holder| holder == key) {
                self.taken.remove(entry);
            }
            if let Some(inside) = old.parent().and_then(|p| self.inside.get_mut(p)) {
                inside.rows -= 1;
                inside.present -= usize::from(old.present());
            }
        }
        if let Some(row) = row {
            if row.fields.contains_key("entry") {
                self.taken.insert(row.text("entry").into(), key.into());
            }
            if let Some(parent) = row.parent() {
                let inside = self.inside.entry(parent.into()).or_default();
                inside.rows += 1;
                inside.present += usize::from(row.present());
            }
            self.rows.insert(key.into(), row);
        }
    }

    fn inside(&self, folder: &str) -> Inside {
        self.inside.get(folder).copied().unwrap_or_default()
    }

    fn check_place(&self, parent: &str, name: &str) -> Result<(), String> {
        let open = self.rows.get(parent).is_some_and(|row| {
            row.kind == Kind::Folder && row.present() && !row.fields.contains_key("closed")
        });
        if !open {
            return Err(format!("parent {parent} is not an open folder in the map"));
        }
        match self.taken.get(&entry_of(parent, name)) {
            Some(other) => Err(format!("'{name}' is already in folder {parent} as {other}")),
            None => Ok(()),
        }
    }

    /// Follow the folders up from `parent`, for a row `key` that is to be in it.
    ///
    /// Only the home folder is a good end. A walk that stops anywhere else has
    /// not shown that there is no ring, so it is no reason to accept the op.
    fn way_home(&self, parent: &str, key: &str) -> Way {
        let mut at = parent;
        let mut passed = 0;
        while at != ROOT_KEY {
            if at == key {
                return Way::Itself;
            }
            let above = match self.rows.get(at) {
                Some(row) => row
                    .parent()
                    .filter(|_| row.kind == Kind::Folder)
                    .map(|above| (above, 1)),
                None => self.links.get(at).map(|(above, n)| (above.as_str(), *n)),
            };
            let Some((above, steps)) = above else {
                return Way::Nowhere;
            };
            // Every link is a step at least, so this ends a ring as well.
            passed += steps;
            if passed > MAX_DEPTH as usize {
                return Way::Nowhere;
            }
            at = above;
        }
        Way::Home
    }

    /// Whether a row `key` can be at this place.
    fn check_new_place(&self, key: &str, parent: &str, name: &str) -> Result<(), String> {
        let way = self.way_home(parent, key);
        // Before the place: for a folder moved into itself, "not an open folder"
        // or "already in" would name a lesser reason. Only a folder on the map
        // can move, so an add below its own key has another reason.
        let moves = |row: &Row| row.kind == Kind::Folder && row.present();
        if way == Way::Itself && self.rows.get(key).is_some_and(moves) {
            return Err("a folder cannot move into itself".into());
        }
        self.check_place(parent, name)?;
        if way != Way::Home {
            return Err(format!(
                "parent {parent} does not reach the home folder within {MAX_DEPTH} folders"
            ));
        }
        Ok(())
    }

    fn row(&self, key: &str) -> Result<&Row, String> {
        self.rows
            .get(key)
            .ok_or_else(|| format!("key {key} is not in the map"))
    }

    /// Apply one op. `Ok(false)` is an op that had nothing to do, `Err` holds
    /// the reason it is refused, and a refused op has changed nothing here.
    fn step(&mut self, op: &Op, now: &str) -> Result<bool, String> {
        let key = op_key(op);
        if !valid_key(key) {
            return Err(KEY_TEXT.into());
        }
        match op {
            Op::Add {
                parent, name, node, ..
            } => {
                check_name(name)?;
                check_node(node)?;
                if let Some(row) = self.rows.get(key) {
                    if row.kind == Kind::of(node) && row.is_at(parent, name) {
                        return Ok(false);
                    }
                    return Err(format!("key {key} is already in the map at another place"));
                }
                self.check_new_place(key, parent, name)?;
                let mut row = Row {
                    kind: Kind::of(node),
                    fields: Fields::new(),
                };
                row.set("_key", json!(key));
                row.set_place(parent, name);
                row.set("first_seen", json!(now));
                row.set("present", json!(true));
                row.refresh(node);
                row.derive();
                if row.kind == Kind::File {
                    row.set("state", json!("mapped"));
                }
                self.put(key, Some(row));
            }
            Op::Move { parent, name, .. } => {
                check_name(name)?;
                let mut row = self.row(key)?.clone();
                if !row.present() {
                    return Err(gone_text(key));
                }
                if row.is_at(parent, name) {
                    return Ok(false);
                }
                self.check_new_place(key, parent, name)?;
                row.set_place(parent, name);
                row.derive();
                self.put(key, Some(row));
            }
            Op::Change { node, .. } => {
                check_node(node)?;
                let old = self.row(key)?;
                if !old.present() {
                    return Err(gone_text(key));
                }
                check_kind(key, old, node)?;
                let closes = matches!(node, Node::Folder { closed, .. } if closed.is_some());
                if closes && self.inside(key).present > 0 {
                    return Err(holds_text(key));
                }
                let mut row = old.clone();
                let differs = row.refresh(node);
                row.derive();
                if row.kind == Kind::File {
                    let state = state_after_change(row.text("state"), differs);
                    row.set("state", json!(state));
                }
                if row == *old {
                    return Ok(false);
                }
                self.put(key, Some(row));
            }
            Op::Gone {
                reason: Some(_), ..
            } => {
                let Some(old) = self.rows.get(key) else {
                    return Ok(false);
                };
                // No row stays for later here, present or gone: it holds the name.
                if old.kind == Kind::Folder && self.inside(key).rows > 0 {
                    return Err(format!("folder {key} still holds rows"));
                }
                self.put(key, None);
            }
            Op::Gone { reason: None, .. } => {
                let Some(old) = self.rows.get(key).filter(|row| row.present()) else {
                    return Ok(false);
                };
                let kept = match old.kind {
                    Kind::File => kept_when_gone(old.text("state")),
                    Kind::Folder => {
                        let inside = self.inside(key);
                        if inside.present > 0 {
                            return Err(holds_text(key));
                        }
                        inside.rows > 0
                    }
                };
                let row = kept.then(|| {
                    let mut row = old.clone();
                    row.set("present", json!(false));
                    row.set("gone_at", json!(now));
                    row.fields.remove("entry");
                    if row.kind == Kind::File {
                        row.set("state", json!("gone"));
                    }
                    row
                });
                self.put(key, row);
            }
            Op::Back {
                parent, name, node, ..
            } => {
                let place = back_place(parent.as_deref(), name.as_deref())?;
                check_node(node)?;
                let old = self.row(key)?;
                check_kind(key, old, node)?;
                if old.present() {
                    return match place {
                        Some((parent, name)) if !old.is_at(parent, name) => {
                            Err(format!("key {key} is present at another place"))
                        }
                        _ => Ok(false),
                    };
                }
                let (parent, name) = place.unwrap_or((old.text("parent"), old.text("name")));
                self.check_new_place(key, parent, name)?;
                let mut row = old.clone();
                row.set_place(parent, name);
                row.set("present", json!(true));
                row.fields.remove("gone_at");
                row.refresh(node);
                row.derive();
                if row.kind == Kind::File {
                    let state = state_after_back(row.text("state"));
                    row.set("state", json!(state));
                }
                self.put(key, Some(row));
            }
        }
        Ok(true)
    }
}

const KEY_TEXT: &str = "the key is not 32 lowercase hex characters";

fn gone_text(key: &str) -> String {
    format!("key {key} is gone from the home folder")
}

fn holds_text(key: &str) -> String {
    format!("folder {key} still holds present rows")
}

fn check_name(name: &str) -> Result<(), String> {
    name_refusal(name).map_or(Ok(()), |text| Err(text.into()))
}

/// The place that a `back` names, if it names one.
fn back_place<'a>(
    parent: Option<&'a str>,
    name: Option<&'a str>,
) -> Result<Option<(&'a str, &'a str)>, String> {
    match (parent, name) {
        (Some(parent), Some(name)) => {
            check_name(name)?;
            Ok(Some((parent, name)))
        }
        (None, None) => Ok(None),
        _ => Err("a back holds both parent and name, or neither".into()),
    }
}

fn check_kind(key: &str, row: &Row, node: &Node) -> Result<(), String> {
    if row.kind == Kind::of(node) {
        Ok(())
    } else {
        Err(format!("key {key} is a {}", row.kind.name()))
    }
}

/// The texts of a node: `dev` and `ino`, its times, and why it is closed.
fn node_texts(node: &Node) -> ([&String; 2], [Option<&String>; 2], Option<&String>) {
    match node {
        Node::Folder {
            dev,
            ino,
            btime,
            closed,
            ..
        } => ([dev, ino], [btime.as_ref(), None], closed.as_ref()),
        Node::File {
            dev,
            ino,
            btime,
            mtime,
            ..
        } => ([dev, ino], [btime.as_ref(), Some(mtime)], None),
    }
}

/// The parent and the name that an op names itself.
fn place_texts(op: &Op) -> (Option<&str>, Option<&str>) {
    match op {
        Op::Add { parent, name, .. } | Op::Move { parent, name, .. } => (Some(parent), Some(name)),
        Op::Back { parent, name, .. } => (parent.as_deref(), name.as_deref()),
        Op::Change { .. } | Op::Gone { .. } => (None, None),
    }
}

/// Refuse a text that is longer than any value a row can hold.
///
/// The rules of an op are checked in [`Map::step`], after the reads. By then the
/// texts are in bind variables and in the working copy, and a request may be
/// 16 MiB. So the length alone is checked before any query, with the text of the
/// rule that is broken, which does not repeat the value.
fn check_lengths(op: &Op) -> Result<(), String> {
    if op_key(op).len() > KEY_BYTES {
        return Err(KEY_TEXT.into());
    }
    let (parent, name) = place_texts(op);
    // Not the refusal of an unknown parent, which names it.
    if parent.is_some_and(|parent| parent.len() > KEY_BYTES) {
        return Err(format!(
            "the key of a parent holds at most {KEY_BYTES} bytes"
        ));
    }
    if let Some(name) = name.filter(|name| name.len() > MAX_NAME_BYTES) {
        check_name(name)?;
    }
    let (Op::Add { node, .. } | Op::Change { node, .. } | Op::Back { node, .. }) = op else {
        return Ok(());
    };
    let (numbers, times, closed) = node_texts(node);
    let too_long = numbers.iter().any(|text| text.len() > 20)
        || times.iter().flatten().any(|time| time.len() > TIME_BYTES)
        || closed.is_some_and(|reason| CLOSED_REASONS.iter().all(|r| r.len() < reason.len()));
    // No rule lets a longer value through, so this names the one that is broken.
    if too_long { check_node(node) } else { Ok(()) }
}

fn check_node(node: &Node) -> Result<(), String> {
    let ([dev, ino], times, closed) = node_texts(node);
    if !valid_number(dev) || !valid_number(ino) {
        return Err("dev and ino are 1 to 20 digits".into());
    }
    if !times.into_iter().flatten().all(|time| valid_time(time)) {
        return Err("a time has the shape 2026-12-24T10:11:12.123456789Z".into());
    }
    if closed.is_some_and(|reason| !CLOSED_REASONS.contains(&reason.as_str())) {
        return Err(format!("closed is one of {}", CLOSED_REASONS.join(", ")));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The reads
// ---------------------------------------------------------------------------

/// The limits of a read of at most `max_rows` rows, `batch_size` in a response.
fn limits(batch_size: u32, max_rows: usize) -> FoldLimits {
    FoldLimits {
        batch_size,
        response_bytes: RESPONSE_BYTES,
        max_rows: max_rows as u64,
        server_memory_bytes: SERVER_BYTES,
    }
}

/// Run a query and keep its rows.
///
/// `query_fold` ends the cursor before it returns, so none is open inside the
/// transaction when the next statement or the commit is sent.
async fn read(
    db: &ArangoPool,
    aql: &str,
    bind: Value,
    limits: FoldLimits,
) -> Result<Vec<Value>, ArangoError> {
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    query::query_fold(db, aql, bind, limits, Vec::new(), keep, ()).await
}

/// Who holds each of `places`, for those that are held.
///
/// The server may take two texts for equal that differ in their bytes, such as
/// the two spellings of an accented letter, and on Linux those are two names. So
/// the query compares the bytes as well, before it takes one row, and a row of
/// other bytes is dropped here as it arrives: what is kept is one entry for each
/// place at most, whatever the server returns.
async fn read_holders(
    db: &ArangoPool,
    places: BTreeSet<String>,
) -> Result<HashMap<String, String>, ArangoError> {
    let held = |collection: &str| {
        format!(
            "(FOR d IN {collection} FILTER d.entry == p FILTER TO_HEX(d.entry) == TO_HEX(p) \
             LIMIT 1 RETURN [d.entry, d._key])"
        )
    };
    let aql = format!(
        "FOR p IN @places FOR held IN APPEND({}, {}) RETURN held",
        held(FOLDERS),
        held(FILES)
    );
    let bind = json!({"places": places});
    let limits = limits(ROWS_AT_ONCE, 2 * places.len());
    let keep = move |holders: &mut HashMap<String, String>, row| {
        let (entry, key): (String, String) = serde_json::from_value(row)
            .map_err(|_| ArangoError::Request("a home map read returned no pair".into()))?;
        if places.contains(&entry) {
            holders.insert(entry, key);
        }
        Ok(())
    };
    query::query_fold(db, &aql, bind, limits, HashMap::new(), keep, ()).await
}

/// The keys of the first read: the root, and every key an op names as its
/// subject or as a parent.
fn named_keys(ops: &[Op]) -> BTreeSet<String> {
    let mut keys = BTreeSet::from([ROOT_KEY]);
    for op in ops {
        keys.insert(op_key(op));
        keys.extend(place_texts(op).0);
    }
    // Text that is no key names no row. Its op is refused in its turn.
    keys.retain(|key| *key == ROOT_KEY || valid_key(key));
    keys.into_iter().map(String::from).collect()
}

/// The keys of the second read: the parents that only a stored row names.
///
/// A `back` that names no parent returns the row to its last place, so the folder
/// there is checked like any other parent, and [`Map::check_place`] takes a row
/// that was not read for one that is not in the map.
fn unread_parents(ops: &[Op], stored: &HashMap<String, Row>) -> BTreeSet<String> {
    ops.iter()
        .filter(|op| matches!(op, Op::Back { parent: None, .. }))
        .filter_map(|op| stored.get(op_key(op))?.parent())
        .filter(|parent| !stored.contains_key(*parent))
        .map(String::from)
        .collect()
}

/// The rows of these keys, from both collections.
async fn read_rows(
    db: &ArangoPool,
    keys: BTreeSet<String>,
) -> Result<HashMap<String, Row>, ArangoError> {
    let mut rows = HashMap::new();
    for kind in [Kind::Folder, Kind::File] {
        let found = read(
            db,
            "FOR d IN @@rows FILTER d._key IN @keys RETURN KEEP(d, @fields)",
            json!({"@rows": kind.collection(), "keys": keys, "fields": FIELDS}),
            limits(ROWS_AT_ONCE, keys.len()),
        )
        .await?;
        for value in found {
            let Value::Object(fields) = value else {
                return Err(ArangoError::Request("a home map row is no object".into()));
            };
            let row = Row { kind, fields };
            rows.insert(row.text("_key").to_owned(), row);
        }
    }
    Ok(rows)
}

/// What the checks of a place need beyond the named rows: who holds it, and what
/// each closing folder holds.
async fn read_around(
    db: &ArangoPool,
    ops: &[Op],
    stored: &HashMap<String, Row>,
    map: &mut Map,
) -> Result<(), ArangoError> {
    let is_folder = |key: &str| stored.get(key).is_some_and(|row| row.kind == Kind::Folder);
    let mut places = BTreeSet::new();
    let mut closing = BTreeSet::new();
    for op in ops {
        if let (Some(parent), Some(name)) = place_texts(op) {
            places.insert(entry_of(parent, name));
            continue;
        }
        match op {
            Op::Add { .. } | Op::Move { .. } => {}
            Op::Change { key, node } => {
                if is_folder(key) && matches!(node, Node::Folder { closed, .. } if closed.is_some())
                {
                    closing.insert(key.as_str());
                }
            }
            Op::Gone { key, .. } => {
                if is_folder(key) {
                    closing.insert(key.as_str());
                }
            }
            Op::Back { key, .. } => {
                if let Some(row) = stored.get(key)
                    && let Some(parent) = row.parent()
                {
                    places.insert(entry_of(parent, row.text("name")));
                }
            }
        }
    }

    if !places.is_empty() {
        map.taken.extend(read_holders(db, places).await?);
    }

    if !closing.is_empty() {
        // The rows already in the working copy are left out: the ops before may
        // have moved or removed them, so they are counted there. `put` has done
        // that for each of them as stored.
        let known: BTreeSet<&String> = stored.keys().collect();
        let found = read(
            db,
            "FOR f IN @closing \
               LET rows = LENGTH(FOR d IN @@folders \
                   FILTER d.parent == f AND d._key NOT IN @read LIMIT 1 RETURN 1) \
                 + LENGTH(FOR d IN @@files \
                   FILTER d.parent == f AND d._key NOT IN @read LIMIT 1 RETURN 1) \
               LET present = LENGTH(FOR d IN @@folders \
                   FILTER d.parent == f AND d.present == true AND d._key NOT IN @read \
                   LIMIT 1 RETURN 1) \
                 + LENGTH(FOR d IN @@files \
                   FILTER d.parent == f AND d.present == true AND d._key NOT IN @read \
                   LIMIT 1 RETURN 1) \
               RETURN {key: f, rows, present}",
            json!({"@folders": FOLDERS, "@files": FILES, "closing": closing, "read": known}),
            limits(ROWS_AT_ONCE, closing.len()),
        )
        .await?;
        for held in found {
            let count = |field: &str| usize::from(held[field].as_u64().unwrap_or(0) > 0);
            let key = held["key"].as_str().unwrap_or_default();
            let inside = map.inside.entry(key.into()).or_default();
            inside.rows += count("rows");
            inside.present += count("present");
        }
    }

    Ok(())
}

/// The folders at which the ways up leave the rows that were read: the unread
/// parent of every folder that was read, one for each at most.
///
/// It is every folder, and not only the parents that the ops name. A climb ends
/// at a row that was read, and that row may be there for a `change` or a `move`
/// of its own, so the way has to go on from it. A folder that an op moves goes to
/// a parent that was read too, so the ways of every state in the middle of the
/// batch are made of the same pieces.
fn ways_out(ops: &[Op], stored: &HashMap<String, Row>) -> BTreeSet<String> {
    // Only these ops give a row a place, and only a place needs a way home.
    let places = |op: &Op| matches!(op, Op::Add { .. } | Op::Move { .. } | Op::Back { .. });
    if !ops.iter().any(places) {
        return BTreeSet::new();
    }
    stored
        .values()
        .filter(|row| row.kind == Kind::Folder)
        .filter_map(Row::parent)
        // A text that is no key leads nowhere, and neither does this way.
        .filter(|parent| valid_key(parent) && !stored.contains_key(*parent))
        .map(String::from)
        .collect()
}

/// Follow `ways` up through the folders that were not read, and give a link for
/// each climb: see [`Map::links`]. A folder from which no home was found has no
/// link, which [`Map::way_home`] takes for no way.
///
/// A climb ends where another one started, so folders that ways share are passed
/// about once and a ring is passed once. `fetch` takes the folders to climb from,
/// and gives for each the keys of the [`CLIMB_STEP`] folders above it.
async fn climb<F, Fut>(
    ways: BTreeSet<String>,
    stored: &HashMap<String, Row>,
    budget: usize,
    mut fetch: F,
) -> Result<HashMap<String, (String, usize)>, Stop>
where
    F: FnMut(Vec<String>) -> Fut,
    Fut: Future<Output = Result<Vec<Value>, ArangoError>>,
{
    let mut links = HashMap::new();
    let mut passed = 0;
    let mut heads = ways;
    // After this many rounds every way within the bound is home. A climb that
    // ends at another one loses nothing: that one is as far or farther.
    for _ in 0..(MAX_DEPTH as usize).div_ceil(CLIMB_STEP) {
        let round: Vec<String> = heads.iter().cloned().collect();
        let mut next = BTreeSet::new();
        for starts in round.chunks(CLIMBS_AT_ONCE) {
            for answer in fetch(starts.to_vec()).await? {
                let (start, above): (String, Vec<Option<String>>) = serde_json::from_value(answer)
                    .map_err(|_| ArangoError::Request("a home map climb gave no keys".into()))?;
                let mut steps = 0;
                // `null` is a folder that is missing, and the end of this way.
                for at in above.into_iter().map_while(|key| key) {
                    steps += 1;
                    let ends = at == ROOT_KEY
                        || stored.contains_key(&at)
                        || heads.contains(&at)
                        || links.contains_key(&at);
                    if !ends && steps < CLIMB_STEP {
                        continue;
                    }
                    if !ends {
                        next.insert(at.clone());
                    }
                    links.insert(start, (at, steps));
                    break;
                }
                passed += steps;
            }
            if passed > budget {
                return Err(Stop::Refused(refused(format!(
                    "the ways from the parents of this batch to the home folder pass more than \
                     {budget} folders"
                ))));
            }
        }
        heads = next;
        if heads.is_empty() {
            break;
        }
    }
    Ok(links)
}

/// Ask for the keys of the [`CLIMB_STEP`] folders above each of `starts`.
///
/// It follows `parent`, which is one value, and not the containing edges: two
/// edges that end at one folder would make a walk fan out. Each step is one read
/// by key.
async fn read_climbs(db: &ArangoPool, starts: Vec<String>) -> Result<Vec<Value>, ArangoError> {
    let mut steps = String::new();
    let mut keys = Vec::new();
    let mut at = "k".to_owned();
    for n in 0..CLIMB_STEP {
        // "-" is the key of no row. It keeps a missing parent from making an id
        // without a key.
        steps.push_str(&format!(
            " LET p{n} = DOCUMENT(CONCAT(\"{FOLDERS}/\", NOT_NULL({at}, \"-\"))).parent"
        ));
        keys.push(format!(
            "(IS_STRING(p{n}) AND LENGTH(p{n}) <= {KEY_BYTES} ? p{n} : null)"
        ));
        at = format!("p{n}");
    }
    let aql = format!(
        "WITH {FOLDERS} FOR k IN @starts{steps} RETURN [k, [{}]]",
        keys.join(", ")
    );
    let bind = json!({"starts": starts});
    read(db, &aql, bind, limits(CLIMBS_AT_ONCE as u32, starts.len())).await
}

// ---------------------------------------------------------------------------
// The writes
// ---------------------------------------------------------------------------

/// What one collection needs to go from the stored rows to the checked ones.
#[derive(Debug, Default, PartialEq)]
struct Writes {
    remove: Vec<Value>,
    update: Vec<Value>,
    insert: Vec<Value>,
}

/// The writes for [`WRITTEN`], in its order.
fn writes(stored: &HashMap<String, Row>, rows: &HashMap<String, Row>) -> [Writes; 3] {
    let [mut folders, mut files, mut edges] = <[Writes; 3]>::default();
    // Sorted, so that one batch always sends the same requests.
    let keys: BTreeSet<&String> = stored.keys().chain(rows.keys()).collect();
    for key in keys {
        let (old, new) = (stored.get(key), rows.get(key));
        if old == new {
            continue;
        }
        match (old, new) {
            (Some(old), Some(new)) if old.kind == new.kind => {
                let patch = patch(&old.fields, &new.fields);
                let writes = match new.kind {
                    Kind::Folder => &mut folders,
                    Kind::File => &mut files,
                };
                writes.update.push(json!({"key": key, "patch": patch}));
            }
            // A key taken off the map and added again in one batch may come back
            // as the other kind, which is another collection.
            (old, new) => {
                match old.map(|row| row.kind) {
                    Some(Kind::Folder) => folders.remove.push(json!(key)),
                    Some(Kind::File) => files.remove.push(json!(key)),
                    None => {}
                }
                if let Some(new) = new {
                    let doc = Value::Object(new.fields.clone());
                    match new.kind {
                        Kind::Folder => folders.insert.push(doc),
                        Kind::File => files.insert.push(doc),
                    }
                }
            }
        }
        let edge = |row: Option<&Row>| row.and_then(|row| row.edge(key));
        match (edge(old), edge(new)) {
            (Some(old), Some(new)) if old == new => {}
            (Some(_), Some((from, to))) => edges
                .update
                .push(json!({"key": key, "patch": {"_from": from, "_to": to}})),
            (None, Some((from, to))) => edges
                .insert
                .push(json!({"_key": key, "_from": from, "_to": to})),
            (Some(_), None) => edges.remove.push(json!(key)),
            (None, None) => {}
        }
    }
    [folders, files, edges]
}

/// The fields that differ. `null` stands for a field to drop, which `keepNull:
/// false` does. The server's own fields start with `_` and are left alone.
fn patch(old: &Fields<String, Value>, new: &Fields<String, Value>) -> Fields<String, Value> {
    let mut patch = Fields::new();
    for (field, value) in new {
        if !field.starts_with('_') && old.get(field) != Some(value) {
            patch.insert(field.clone(), value.clone());
        }
    }
    for field in old.keys() {
        if !field.starts_with('_') && !new.contains_key(field) {
            patch.insert(field.clone(), Value::Null);
        }
    }
    patch
}

/// Send the writes. AQL and not the Document API's arrays: an array request
/// reports a failed row inside a successful answer, and a failed AQL statement
/// is an error, which aborts the transaction.
async fn write(
    db: &ArangoPool,
    stored: &HashMap<String, Row>,
    rows: &HashMap<String, Row>,
) -> Result<(), ArangoError> {
    for (collection, writes) in WRITTEN.into_iter().zip(writes(stored, rows)) {
        for (aql, docs) in [
            ("FOR k IN @docs REMOVE k IN @@collection", writes.remove),
            (
                "FOR d IN @docs UPDATE d.key WITH d.patch IN @@collection \
                 OPTIONS {keepNull: false}",
                writes.update,
            ),
            ("FOR d IN @docs INSERT d INTO @@collection", writes.insert),
        ] {
            if docs.is_empty() {
                continue;
            }
            let mut bind = json!({"@collection": collection});
            // Moved in. `json!` would copy the documents, and hold them twice.
            bind["docs"] = Value::Array(docs);
            query::query(db, aql, Some(&bind), None, false, ExecutionTarget::Writer).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::transaction;
    use crate::home::model::Withheld;

    const NOW: &str = "2026-12-24T10:11:12.123456789Z";
    const LATER: &str = "2026-12-24T10:11:13.000000000Z";

    fn key(n: u32) -> String {
        format!("{n:032x}")
    }

    fn folder(closed: Option<&str>) -> Node {
        Node::Folder {
            dev: "1".into(),
            ino: "2".into(),
            btime: None,
            closed: closed.map(String::from),
            repo: false,
        }
    }

    fn file(size: u64) -> Node {
        Node::File {
            dev: "1".into(),
            ino: "3".into(),
            btime: None,
            size,
            mtime: NOW.into(),
            link: false,
        }
    }

    fn add(n: u32, parent: &str, name: &str, node: Node) -> Op {
        Op::Add {
            key: key(n),
            parent: parent.into(),
            name: name.into(),
            node,
        }
    }

    fn move_to(n: u32, parent: &str, name: &str) -> Op {
        Op::Move {
            key: key(n),
            parent: parent.into(),
            name: name.into(),
        }
    }

    fn gone(n: u32) -> Op {
        Op::Gone {
            key: key(n),
            reason: None,
        }
    }

    /// A `back`, at its last place when none is given.
    fn back_to(n: u32, place: Option<(&str, &str)>, node: Node) -> Op {
        Op::Back {
            key: key(n),
            parent: place.map(|(parent, _)| parent.into()),
            name: place.map(|(_, name)| name.into()),
            node,
        }
    }

    fn withheld(n: u32) -> Op {
        Op::Gone {
            key: key(n),
            reason: Some(Withheld::Private),
        }
    }

    /// What the user makes private leaves no row, whatever was read of it and also
    /// when the disk lost it before: a row holds the name (g13 step 3).
    #[test]
    fn what_is_withheld_leaves_no_row() {
        let ops = [
            add(1, "root", "Work", folder(None)),
            add(2, &key(1), "a.md", file(5)),
            add(3, &key(1), "b.md", file(5)),
        ];
        let mut map = map(&ops);
        for n in [2, 3] {
            let row = map.rows.get_mut(&key(n)).unwrap();
            row.set("state", json!("current"));
        }
        // A deleted file that was read keeps its row.
        assert_eq!(map.step(&gone(2), NOW), Ok(true));
        assert!(map.rows.contains_key(&key(2)));

        let refused = map.step(&withheld(1), NOW).unwrap_err();
        assert_eq!(refused, format!("folder {} still holds rows", key(1)));
        assert_eq!(map.step(&withheld(3), NOW), Ok(true));
        // A row that is gone and stays is a row that holds a name too.
        assert!(map.step(&withheld(1), NOW).is_err());
        assert_eq!(map.step(&withheld(2), NOW), Ok(true));
        assert_eq!(map.step(&withheld(1), NOW), Ok(true));
        assert_eq!(map.step(&withheld(1), NOW), Ok(false));
        assert_eq!(map.rows.keys().collect::<Vec<_>>(), ["root"]);
    }

    /// A link of a conversation leads to a file, so a folder under the same key keeps
    /// none (g16).
    #[test]
    fn a_key_that_ends_without_a_file_has_left() {
        let mut map = map(&[
            add(1, "root", "a.md", file(5)),
            add(2, "root", "b.md", file(5)),
            add(3, "root", "c.md", file(5)),
        ]);
        let ops = [
            withheld(1),
            add(1, "root", "Work", folder(None)),
            withheld(2),
            add(2, "root", "d.md", file(5)),
            withheld(3),
        ];
        for op in &ops {
            assert_eq!(map.step(op, LATER), Ok(true), "{op:?}");
        }
        let left: BTreeSet<&str> = left_files(&ops, &map.rows).into_iter().collect();
        assert_eq!(left, BTreeSet::from([key(1).as_str(), key(3).as_str()]));
    }

    /// Only the two reasons are known, and an op without one is sent as before.
    #[test]
    fn a_reason_is_private_or_closed() {
        let op = |reason: Value| json!({"op": "gone", "key": key(1), "reason": reason});
        for reason in ["private", "closed"] {
            let read: Op = serde_json::from_value(op(json!(reason))).unwrap();
            assert_eq!(json!(read), op(json!(reason)));
        }
        assert!(serde_json::from_value::<Op>(op(json!("deleted"))).is_err());
        assert_eq!(json!(gone(1)), json!({"op": "gone", "key": key(1)}));
    }

    /// A map with the root and what `ops` add, every op having applied.
    fn map(ops: &[Op]) -> Map {
        let mut map = Map::default();
        map.put(ROOT_KEY, Some(new_root(NOW)));
        for op in ops {
            assert_eq!(map.step(op, NOW), Ok(true), "{op:?}");
        }
        map
    }

    /// Run ops on a working copy that holds only the rows which the reads of a
    /// batch fetch from `store`, as `run_batch` does.
    fn step_on_what_is_read(store: &Map, ops: &[Op]) -> Vec<Result<bool, String>> {
        let mut map = read_from(store, ops, MAX_WALK_FOLDERS).unwrap();
        ops.iter().map(|op| map.step(op, LATER)).collect()
    }

    /// What the climb query answers for `starts` on this store.
    fn climbs_in(store: &Map, starts: &[String]) -> Vec<Value> {
        let climb = |start: &String| {
            let mut at = Some(start.as_str());
            let mut above = Vec::new();
            for _ in 0..CLIMB_STEP {
                let row = at.and_then(|at| store.rows.get(at));
                at = row.filter(|r| r.kind == Kind::Folder).and_then(Row::parent);
                above.push(at);
            }
            json!([start, above])
        };
        starts.iter().map(climb).collect()
    }

    /// [`climb`] with answers that come from no database.
    fn climb_on(
        ways: BTreeSet<String>,
        stored: &HashMap<String, Row>,
        budget: usize,
        mut answers: impl FnMut(&[String]) -> Vec<Value>,
    ) -> Result<HashMap<String, (String, usize)>, String> {
        let fetch = |starts: Vec<String>| std::future::ready(Ok(answers(&starts)));
        futures::executor::block_on(climb(ways, stored, budget, fetch)).map_err(|stop| match stop {
            Stop::Refused(error) => error.to_string(),
            Stop::Database(error) => panic!("{error}"),
        })
    }

    /// The working copy that a batch makes of `store`, or its refusal.
    fn read_from(store: &Map, ops: &[Op], budget: usize) -> Result<Map, String> {
        let fetch = |keys: BTreeSet<String>| -> HashMap<String, Row> {
            keys.into_iter()
                .filter_map(|key| store.rows.get(&key).cloned().map(|row| (key, row)))
                .collect()
        };
        let mut stored = fetch(named_keys(ops));
        let parents = fetch(unread_parents(ops, &stored));
        stored.extend(parents);
        let ways = ways_out(ops, &stored);
        let mut map = Map {
            links: climb_on(ways, &stored, budget, |starts| climbs_in(store, starts))?,
            ..Default::default()
        };
        for (key, row) in stored {
            map.put(&key, Some(row));
        }
        Ok(map)
    }

    fn change(n: u32, node: Node) -> Op {
        Op::Change { key: key(n), node }
    }

    /// A batch may name a folder that lies on the way up from another op's
    /// parent. The climb from below ends there, so the way has to go on from it.
    #[test]
    fn a_batch_may_name_any_folder_on_the_way_up() {
        let store = chain(4);
        let into_4 = || add(9, &key(4), "f", file(1));
        let repo = |n| {
            let mut node = folder(None);
            if let Node::Folder { repo, .. } = &mut node {
                *repo = true;
            }
            change(n, node)
        };
        let up = |n| move_to(n, ROOT_KEY, "moved");
        let refused: Vec<&str> = [
            ("add in 4", vec![into_4()]),
            ("change 2, add in 4", vec![repo(2), into_4()]),
            ("add in 4, change 2", vec![into_4(), repo(2)]),
            ("add in 4, move 2", vec![into_4(), up(2)]),
            ("move 2, add in 4", vec![up(2), into_4()]),
            (
                "change 1, change 2, add in 4",
                vec![repo(1), repo(2), into_4()],
            ),
        ]
        .into_iter()
        .filter(|(_, ops)| step_on_what_is_read(&store, ops) != vec![Ok(true); ops.len()])
        .map(|(batch, _)| batch)
        .collect();
        assert!(refused.is_empty(), "refused: {refused:?}");

        // A batch that places no row needs no way, and so meets no budget.
        let stored = HashMap::from([(key(3), store.rows[&key(3)].clone())]);
        assert!(ways_out(&[repo(3), gone(3)], &stored).is_empty());
        assert_eq!(
            ways_out(&[repo(3), into_4()], &stored),
            BTreeSet::from([key(2)])
        );
    }

    /// The ways to make a ring, most of them in a batch that also names a folder
    /// between the moved one and its new parent.
    #[test]
    fn no_ring_is_accepted_when_the_batch_names_a_folder_on_the_way() {
        let mut store = chain(60);
        put_folder(&mut store, 100, ROOT_KEY);
        // Damage: a ring of 40 folders, 40 that hang from a missing one, and a
        // folder 500 that is gone and whose last place is below itself.
        for n in 200..240 {
            put_folder(&mut store, n, &key(if n == 200 { 239 } else { n - 1 }));
            put_folder(&mut store, 100 + n, &key(99 + n));
        }
        put_folder(&mut store, 500, &key(540));
        for n in 501..=540 {
            put_folder(&mut store, n, &key(n - 1));
        }
        let row = store.rows.get_mut(&key(500)).unwrap();
        row.set("present", json!(false));
        row.fields.remove("entry");

        let read = |n| change(n, folder(None));
        let into = |n, parent: u32| move_to(n, &key(parent), "x");
        let back = back_to(500, None, folder(None));
        let itself = || Some(Err("a folder cannot move into itself".to_string()));
        for (ops, refusal) in [
            (vec![into(1, 1)], itself()),
            (vec![read(30), into(1, 60)], itself()),
            (vec![into(1, 60), read(30)], itself()),
            (vec![read(45), into(30, 60)], itself()),
            (vec![into(100, 60), into(1, 100)], itself()),
            (
                vec![add(9_000, &key(60), "x", folder(None)), into(1, 9_000)],
                itself(),
            ),
            (vec![read(520), back], Some(too_far(540))),
            (vec![read(220), into(100, 210)], Some(too_far(210))),
            (vec![read(320), into(100, 339)], Some(too_far(339))),
            // The same shape without a ring.
            (vec![read(30), into(100, 60)], None),
        ] {
            let results = step_on_what_is_read(&store, &ops);
            let first = results.into_iter().find(Result::is_err);
            assert_eq!(first, refusal, "{ops:?}");
        }
    }

    /// A sound tree for mixed batches. The trunk is a chain of folders 1 to
    /// `depth`. In each trunk folder n are a folder 10,000 + n with a folder
    /// 20,000 + n in it, a file 30,000 + n, a file 40,000 + n that was read and
    /// is gone, and in 20,000 + n a file 50,000 + n of the same kind.
    fn sound_tree(depth: u32) -> Map {
        let mut store = chain(depth);
        for n in 1..=depth {
            put_folder(&mut store, 10_000 + n, &key(n));
            put_folder(&mut store, 20_000 + n, &key(10_000 + n));
            // By hand and not with `step`, which walks home for each of them.
            for (n, parent, state) in [
                (30_000 + n, n, "mapped"),
                (40_000 + n, n, "gone"),
                (50_000 + n, 20_000 + n, "gone"),
            ] {
                let mut row = Row {
                    kind: Kind::File,
                    fields: Fields::new(),
                };
                row.set("_key", json!(key(n)));
                row.set_place(&key(parent), &format!("f{n}"));
                row.set("present", json!(state != "gone"));
                row.set("state", json!(state));
                if state == "gone" {
                    row.fields.remove("entry");
                }
                store.put(&key(n), Some(row));
            }
        }
        store
    }

    /// Numbers that look mixed and are the same in every run.
    struct Mixed(u64);

    impl Mixed {
        fn below(&mut self, end: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005);
            self.0 = self.0.wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) % u64::from(end)) as u32
        }

        /// An op of any kind, on a row at any depth.
        fn op(&mut self, depth: u32, fresh: u32) -> Op {
            // Half of them near the bottom, where a move can pass the bound.
            let level = |mixed: &mut Self| match mixed.below(2) {
                0 => 1 + mixed.below(depth),
                _ => depth - mixed.below(4),
            };
            let n = level(self);
            // A folder of the tree, or one that this batch may have added.
            let folder_at = |mixed: &mut Self| match mixed.below(4) {
                3 => key(90_000 + mixed.below(12)),
                side => key(side * 10_000 + level(mixed)),
            };
            let name = format!("new{fresh}");
            match self.below(9) {
                0 => add(fresh, &folder_at(self), &name, file(1)),
                1 => add(fresh, &folder_at(self), &name, folder(None)),
                2 => move_to(30_000 + n, &folder_at(self), &name),
                3 => move_to(self.below(3) * 10_000 + n, &folder_at(self), &name),
                4 => change(self.below(3) * 10_000 + n, folder(None)),
                5 => change(30_000 + n, file(2)),
                6 => gone(30_000 + n),
                7 => gone(self.below(3) * 10_000 + n),
                _ => {
                    let row = 40_000 + self.below(2) * 10_000 + n;
                    let elsewhere = self.below(2) == 0;
                    let parent = elsewhere.then(|| folder_at(self));
                    let place = parent.as_deref().map(|parent| (parent, name.as_str()));
                    back_to(row, place, file(3))
                }
            }
        }
    }

    /// A batch sees only the rows it reads and the links between them. This runs
    /// mixed batches on that and on the whole map, in which each way up is there
    /// folder by folder, and every op has to get the same answer from both.
    #[test]
    fn mixed_batches_get_the_answers_of_the_whole_map() {
        let mut mixed = Mixed(2_026);
        let (mut applied, mut rings, mut too_deep) = (0, 0, 0);
        // The second tree has parents on both sides of the bound.
        for (depth, batches, size) in [(70, 1_500, 12), (4_096, 10, 60)] {
            let store = sound_tree(depth);
            for batch in 0..batches {
                let ops: Vec<Op> = (0..size).map(|i| mixed.op(depth, 90_000 + i)).collect();
                let mut part = read_from(&store, &ops, MAX_WALK_FOLDERS).unwrap();
                // What `read_around` finds is not what is tested here.
                part.taken = store.taken.clone();
                part.inside = store.inside.clone();
                let mut whole = Map::default();
                for (key, row) in &store.rows {
                    whole.put(key, Some(row.clone()));
                }
                for (i, op) in ops.iter().enumerate() {
                    let expected = whole.step(op, LATER);
                    match &expected {
                        Ok(true) => applied += 1,
                        Err(text) if text.contains("into itself") => rings += 1,
                        Err(text) if text.contains("does not reach") => {
                            assert!(depth > 4_000, "{text}");
                            too_deep += 1;
                        }
                        _ => {}
                    }
                    let result = part.step(op, LATER);
                    assert_eq!(
                        result, expected,
                        "depth {depth}, batch {batch}, op {i}: {ops:?}"
                    );
                }
            }
        }
        // The batches were worth running.
        assert!(applied > 7_000, "{applied} ops applied");
        assert!(rings > 100, "{rings} rings");
        assert!(too_deep > 5, "{too_deep} too deep");
    }

    /// The server may take two texts for equal that differ in their bytes. Only
    /// a holder of a place that was asked about is kept.
    #[tokio::test]
    async fn a_holder_of_other_bytes_is_not_kept() {
        let place = |name: &str| format!("root/{name}");
        let (asked, other) = (place("\u{e9}.md"), place("e\u{301}.md"));
        let held = vec![json!([asked, key(1)]), json!([other, key(2)])];
        let mock = Mock::new(vec![answer(held)]).await;
        let mut map = Map::default();
        let ops = [add(9, ROOT_KEY, "\u{e9}.md", file(1))];
        let read = read_around(&mock.pool, &ops, &HashMap::new(), &mut map).await;
        assert!(read.is_ok());
        assert_eq!(map.taken, HashMap::from([(asked, key(1))]));
    }

    /// docs/sub/ with a read file 3 that is gone and a file 4, and folder 5
    /// there, gone and kept.
    fn deep_store() -> Map {
        let mut store = map(&[
            add(1, "root", "docs", folder(None)),
            add(2, &key(1), "sub", folder(None)),
            add(3, &key(2), "read.md", file(1)),
            add(4, &key(2), "b.md", file(1)),
            add(5, &key(2), "old", folder(None)),
            add(6, &key(5), "read too.md", file(1)),
        ]);
        for n in [3, 6] {
            let row = store.rows.get_mut(&key(n)).unwrap();
            row.set("state", json!("current"));
        }
        for n in [3, 6, 5] {
            assert_eq!(store.step(&gone(n), NOW), Ok(true));
        }
        store
    }

    #[test]
    fn a_back_alone_in_a_batch_finds_the_folder_it_returns_to() {
        let store = deep_store();
        let back = |n, node| back_to(n, None, node);
        assert_eq!(
            step_on_what_is_read(&store, &[back(3, file(1))]),
            [Ok(true)]
        );
        assert_eq!(
            step_on_what_is_read(&store, &[back(5, folder(None)), back(6, file(1))]),
            [Ok(true), Ok(true)]
        );
        // Read, and gone: this one is still refused, and now for a true reason.
        assert_eq!(
            step_on_what_is_read(&store, &[back(6, file(1))]),
            [Err(format!(
                "parent {} is not an open folder in the map",
                key(5)
            ))]
        );
    }

    /// A file with a reading that the front end knows again at a new place, by the hash
    /// of its bytes (g13 step 3).
    #[test]
    fn back_to_another_place_checks_that_place() {
        let store = deep_store();
        let (sub, old) = (key(2), key(5));
        let back = |parent: &str, name: &str| back_to(3, Some((parent, name)), file(1));
        for (op, refusal) in [
            (back(&sub, "b.md"), "is already in folder"),
            (back(&old, "read.md"), "is not an open folder in the map"),
            (
                back(&key(77), "read.md"),
                "is not an open folder in the map",
            ),
            (back(&sub, "a/b"), "name"),
        ] {
            let mut whole = Map::default();
            for (key, row) in &store.rows {
                whole.put(key, Some(row.clone()));
            }
            let told = whole.step(&op, LATER).unwrap_err();
            assert!(told.contains(refusal), "{op:?}: {told}");
        }
        // The folder at its last place is not asked for.
        let elsewhere = back_to(6, Some((ROOT_KEY, "new.md")), file(1));
        assert_eq!(step_on_what_is_read(&store, &[elsewhere]), [Ok(true)]);

        let mut store = store;
        assert_eq!(store.step(&back(ROOT_KEY, "new.md"), NOW), Ok(true));
        let row = &store.rows[&key(3)];
        assert!(row.is_at(ROOT_KEY, "new.md") && row.present());
        assert_eq!(row.text("entry"), entry_of(ROOT_KEY, "new.md"));
        // The same op again has nothing to do, and one for another place is no move.
        assert_eq!(store.step(&back(ROOT_KEY, "new.md"), NOW), Ok(false));
        let other = store.step(&back(ROOT_KEY, "other.md"), NOW).unwrap_err();
        assert!(other.contains("present at another place"), "{other}");
    }

    #[test]
    fn back_with_only_a_name_is_refused() {
        let mut store = deep_store();
        for (parent, name) in [(None, Some("x.md")), (Some(key(2)), None)] {
            let op = Op::Back {
                key: key(3),
                parent,
                name: name.map(String::from),
                node: file(1),
            };
            let told = store.step(&op, NOW).unwrap_err();
            assert_eq!(told, "a back holds both parent and name, or neither");
        }
        let long = back_to(3, Some((ROOT_KEY, &"x".repeat(256))), file(1));
        assert!(check_lengths(&long).is_err());
        let long = back_to(3, Some((&"a".repeat(33), "x")), file(1));
        assert!(check_lengths(&long).is_err());
    }

    #[test]
    fn an_op_on_a_row_deep_in_the_map_needs_no_other_row_named() {
        let store = deep_store();
        for op in [
            gone(4),
            move_to(4, "root", "b.md"),
            move_to(2, "root", "sub"),
            Op::Change {
                key: key(4),
                node: file(2),
            },
            add(7, &key(2), "c.md", file(1)),
        ] {
            let result = step_on_what_is_read(&store, std::slice::from_ref(&op));
            assert_eq!(result, [Ok(true)], "{op:?}");
        }
    }

    /// Put a folder into a store by hand, wherever `parent` leads.
    fn put_folder(store: &mut Map, n: u32, parent: &str) {
        let mut row = Row {
            kind: Kind::Folder,
            fields: Fields::new(),
        };
        row.set("_key", json!(key(n)));
        row.set_place(parent, &format!("d{n}"));
        row.set("present", json!(true));
        store.put(&key(n), Some(row));
    }

    /// Folders 1 to `depth`, 1 in the home folder and each in the one before.
    fn chain(depth: u32) -> Map {
        let mut store = map(&[]);
        put_folder(&mut store, 1, ROOT_KEY);
        for n in 2..=depth {
            put_folder(&mut store, n, &key(n - 1));
        }
        store
    }

    fn too_far(parent: u32) -> Result<bool, String> {
        Err(format!(
            "parent {} does not reach the home folder within 4096 folders",
            key(parent)
        ))
    }

    #[test]
    fn a_parent_4096_folders_deep_is_the_last_one_accepted() {
        let mut store = chain(4_097);
        for (n, parent) in [(5_001, 4_096), (5_002, 4_097)] {
            assert_eq!(
                store.step(&add(n, "root", &n.to_string(), file(1)), NOW),
                Ok(true)
            );
            // Read once and then gone, at its place in the deep folder.
            let row = store.rows.get_mut(&key(n)).unwrap();
            row.set("state", json!("gone"));
            row.set("present", json!(false));
            row.set("parent", json!(key(parent)));
            row.fields.remove("entry");
        }
        let back = |n| back_to(n, None, file(1));
        put_folder(&mut store, 6_000, ROOT_KEY);
        for op in [
            add(9_000, &key(4_096), "x", folder(None)),
            add(9_000, &key(4_096), "x", file(1)),
            move_to(6_000, &key(4_096), "x"),
            back(5_001),
        ] {
            let result = step_on_what_is_read(&store, std::slice::from_ref(&op));
            assert_eq!(result, [Ok(true)], "{op:?}");
        }
        for op in [
            add(9_000, &key(4_097), "x", folder(None)),
            add(9_000, &key(4_097), "x", file(1)),
            move_to(6_000, &key(4_097), "x"),
            back(5_002),
        ] {
            let result = step_on_what_is_read(&store, std::slice::from_ref(&op));
            assert_eq!(result, [too_far(4_097)], "{op:?}");
        }
        // The folders that the batch itself makes count as well.
        let ops = [
            add(9_000, &key(4_095), "x", folder(None)),
            add(9_001, &key(9_000), "x", folder(None)),
            add(9_002, &key(9_001), "x", folder(None)),
        ];
        assert_eq!(
            step_on_what_is_read(&store, &ops),
            [Ok(true), Ok(true), too_far(9_001)]
        );
    }

    #[test]
    fn a_ring_is_refused_however_far_below_the_moved_folder_the_parent_is() {
        let itself = Err("a folder cannot move into itself".to_string());
        let store = chain(9_000);
        for (moved, parent, expected) in [
            (1, 4_096, itself.clone()),
            (200, 4_200, itself.clone()),
            (1, 4_097, itself),
            // Folder 1 is not met within the bound.
            (1, 4_098, too_far(4_098)),
            (1, 9_000, too_far(9_000)),
        ] {
            assert_eq!(
                step_on_what_is_read(&store, &[move_to(moved, &key(parent), "x")]),
                [expected],
                "{moved} into {parent}"
            );
        }
    }

    #[test]
    fn a_way_up_that_is_broken_is_refused() {
        let mut store = map(&[add(1, "root", "a", folder(None))]);
        // A folder in one that is not stored, a ring of 20, and one in itself.
        put_folder(&mut store, 10, &key(99));
        for n in 100..120 {
            put_folder(&mut store, n, &key(if n == 100 { 119 } else { n - 1 }));
        }
        put_folder(&mut store, 200, &key(200));
        put_folder(&mut store, 201, &key(200));
        for parent in [10, 100, 110, 200, 201] {
            for op in [
                add(2, &key(parent), "x", file(1)),
                move_to(1, &key(parent), "x"),
            ] {
                let result = step_on_what_is_read(&store, std::slice::from_ref(&op));
                assert_eq!(result, [too_far(parent)], "{op:?}");
            }
        }
    }

    /// The answer to a query, all in one page.
    fn answer(rows: Vec<Value>) -> Reply {
        Reply::page(json!({"error": false, "hasMore": false, "result": rows}))
    }

    /// The answers to a batch that needs every read there is, in their order. A
    /// last op without a key refuses it, so nothing is written.
    fn all_reads() -> (Vec<Vec<Value>>, Vec<Value>) {
        let folder = |n: u32, parent: &str| {
            json!({"_key": key(n), "parent": parent, "name": format!("d{n}"),
                   "entry": format!("{parent}/d{n}"), "present": true, "repo": false})
        };
        let reads = vec![
            // The named rows, folders and then files.
            vec![
                json!({"_key": "root", "name": "", "present": true, "revision": 1}),
                folder(2, "root"),
                folder(4, "root"),
                folder(5, &key(6)),
            ],
            vec![
                json!({"_key": key(3), "parent": key(8), "name": "f", "present": false,
                        "state": "gone"}),
            ],
            // The folder that the back returns to.
            vec![folder(8, "root")],
            vec![],
            // The places, what the closing folder holds, and the way up from 6.
            vec![],
            vec![json!({"key": key(2), "rows": 0, "present": 0})],
            vec![json!([key(6), ["root"]])],
        ];
        let node = json!({"kind": "file", "dev": "1", "ino": "3", "size": 1, "mtime": NOW,
                          "link": false});
        let ops = vec![
            json!({"op": "back", "key": key(3), "node": node}),
            json!({"op": "gone", "key": key(2)}),
            json!({"op": "move", "key": key(4), "parent": key(5), "name": "x"}),
            json!({"op": "gone", "key": "x"}),
        ];
        (reads, ops)
    }

    async fn apply_on(replies: Vec<Reply>, ops: Vec<Value>) -> (Mock, HandlerError) {
        let begun = json!({"result": {"id": "123", "status": "running"}});
        // The collections come first: a database without conversations.
        let mut all = vec![Reply::page(json!({"result": []})), Reply::page(begun)];
        all.extend(replies);
        let mock = Mock::new(all).await;
        let params = ApplyParams {
            revision: 1,
            ops,
            caller: None,
            files: None,
        };
        let error = apply(&mock.pool, params).await.unwrap_err();
        (mock, error)
    }

    #[tokio::test]
    async fn every_read_of_a_batch_carries_its_limits() {
        let (reads, ops) = all_reads();
        let count = reads.len();
        let replies = reads.into_iter().map(answer).collect();
        let (mut mock, error) = apply_on(replies, ops).await;
        assert_eq!(
            error.to_string(),
            "invalid parameter 'ops': op 3 (gone): the key is not 32 lowercase hex characters. \
             Nothing was applied"
        );
        mock.event("GET collection").await;
        mock.event("POST transaction/begin").await;
        for read in 0..count {
            let sent = mock.event("POST cursor").await;
            assert_eq!(sent["memoryLimit"], json!(64 * 1024 * 1024), "read {read}");
            assert_eq!(sent["options"]["stream"], json!(true), "read {read}");
        }
        mock.event("DELETE transaction/123").await;
    }

    #[tokio::test]
    async fn an_answer_over_its_limit_ends_the_batch() {
        let count = all_reads().0.len();
        for (too_much, refusal) in [
            (vec![json!("x".repeat(1024 * 1024))], "length limit"),
            (vec![json!(0); 10_000], "row budget exceeded"),
        ] {
            for read in 0..count {
                let (mut reads, ops) = all_reads();
                reads[read] = too_much.clone();
                reads.truncate(read + 1);
                let replies = reads.into_iter().map(answer).collect();
                let (mut mock, error) = apply_on(replies, ops).await;
                let HandlerError::Query { source, .. } = &error else {
                    panic!("read {read}: {error:?}");
                };
                let text = source.to_string();
                assert!(text.contains(refusal), "read {read}: {text}");
                // Nothing was asked after it, and the transaction was given up.
                mock.event("GET collection").await;
                mock.event("POST transaction/begin").await;
                for _ in 0..=read {
                    mock.event("POST cursor").await;
                }
                mock.event("DELETE transaction/123").await;
            }
        }
    }

    #[tokio::test]
    async fn a_text_that_is_too_long_is_refused_before_any_query() {
        const NAME: &str =
            "a name is 1 to 255 bytes, is not '.' or '..', and holds no slash and no null byte";
        const TIME: &str = "a time has the shape 2026-12-24T10:11:12.123456789Z";
        const NUMBER: &str = "dev and ino are 1 to 20 digits";
        const KEY: &str = "the key is not 32 lowercase hex characters";
        const PARENT: &str = "the key of a parent holds at most 32 bytes";
        const CLOSED: &str =
            "closed is one of hidden, skip_dir, ignored, other_filesystem, unreadable, settings";
        let (digits, long) = ("1".repeat(20), "1".repeat(21));
        let name = "n".repeat(255);
        let node = |dev: &str, ino: &str, btime: &str, mtime: &str| Node::File {
            dev: dev.into(),
            ino: ino.into(),
            btime: Some(btime.into()),
            size: 1,
            mtime: mtime.into(),
            link: false,
        };
        let longest = node(&digits, &digits, NOW, NOW);
        let closed = |reason: &str| add(2, "root", "c", folder(Some(reason)));
        // The longest value of each is applied.
        map(&[
            add(1, "root", "p", folder(None)),
            add(3, &key(1), &name, longest),
            move_to(3, &key(1), &"m".repeat(255)),
            closed("other_filesystem"),
        ]);

        let late = format!("{NOW}0");
        let with_node = |node: Node| add(3, "root", "f", node);
        for (op, reason) in [
            (
                Op::Gone {
                    key: "0".repeat(33),
                    reason: None,
                },
                KEY,
            ),
            (add(3, &"0".repeat(33), "f", file(1)), PARENT),
            (move_to(3, &"0".repeat(33), "f"), PARENT),
            (add(3, "root", &"n".repeat(256), file(1)), NAME),
            (move_to(3, "root", &"n".repeat(256)), NAME),
            (with_node(node(&long, "1", NOW, NOW)), NUMBER),
            (with_node(node("1", &long, NOW, NOW)), NUMBER),
            (with_node(node("1", "1", &late, NOW)), TIME),
            (with_node(node("1", "1", NOW, &late)), TIME),
            (closed("other_filesystems"), CLOSED),
        ] {
            let kind = op_name(&op);
            let ops = vec![json!(gone(1)), serde_json::to_value(op).unwrap()];
            let mut mock = Mock::new(vec![]).await;
            let params = ApplyParams {
                revision: 1,
                ops,
                caller: None,
                files: None,
            };
            let error = apply(&mock.pool, params).await.unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("invalid parameter 'ops': op 1 ({kind}): {reason}. Nothing was applied")
            );
            assert!(mock.events.try_recv().is_err(), "a request was sent");
        }
        // A word that is no op is named, but not all 16 MiB of it.
        let ops = vec![json!({"op": "e".repeat(10_000), "key": key(1)})];
        let params = ApplyParams {
            revision: 1,
            ops,
            caller: None,
            files: None,
        };
        let mock = Mock::new(vec![]).await;
        let text = apply(&mock.pool, params).await.unwrap_err().to_string();
        assert!(text.contains("op 0: unknown variant"), "{text}");
        assert!(text.len() < 400, "{} bytes", text.len());
    }

    /// Turns that belong to one test. The other tests of this module take those
    /// of the daemon, so a test that holds these does not hold them up.
    fn own_turns() -> &'static Semaphore {
        Box::leak(Box::new(Semaphore::new(APPLIES_AT_ONCE)))
    }

    /// The turn of a caller that was dropped comes back a moment later, when the
    /// task that owns the transaction has seen it.
    async fn all_turns_are_free(turns: &'static Semaphore, after: &str) {
        let all = turns.acquire_many(APPLIES_AT_ONCE as u32);
        let all = tokio::time::timeout(Duration::from_secs(2), all).await;
        assert!(all.is_ok(), "a turn was not given back after {after}");
    }

    fn batch(ops: Vec<Value>) -> ApplyParams {
        ApplyParams {
            revision: 1,
            ops,
            caller: None,
            files: None,
        }
    }

    fn begun() -> Value {
        json!({"result": {"id": "123", "status": "running"}})
    }

    /// The answers to a batch without ops on a map at `revision`.
    fn no_ops_at(revision: u64) -> Vec<Reply> {
        let root = json!({"_key": "root", "name": "", "present": true, "revision": revision});
        vec![Reply::page(begun()), answer(vec![root]), answer(vec![])]
    }

    fn committed() -> Reply {
        Reply::page(json!({"result": {"id": "123", "status": "committed"}}))
    }

    const SHORT: Duration = Duration::from_millis(50);
    const LONG: Duration = Duration::from_secs(5);

    #[tokio::test]
    async fn a_third_batch_is_refused_after_its_wait_and_reads_nothing() {
        let turns = own_turns();
        let _held = turns.acquire_many(2).await.unwrap();
        let mut mock = Mock::new(vec![Reply::page(begun())]).await;
        let call = apply_in_turn(&mock.pool, batch(vec![]), turns, SHORT);
        let error = tokio::time::timeout(LONG, call)
            .await
            .expect("the wait ends")
            .unwrap_err();
        assert_eq!(crate::service::handler_error_code(&error), "CONFLICT");
        assert_eq!(
            error.to_string(),
            "at most 2 batches are applied at once, and no turn came free within 5 seconds. \
             Nothing was applied"
        );
        // It asked for its transaction and gave it up, and nothing between.
        mock.event("POST transaction/begin").await;
        mock.event("DELETE transaction/123").await;
        // A batch that no turn could help is refused for what is wrong with it.
        let call = apply_in_turn(&mock.pool, batch(vec![json!({})]), turns, LONG);
        let error = tokio::time::timeout(Duration::from_secs(1), call)
            .await
            .expect("no turn is waited for")
            .unwrap_err();
        assert_eq!(crate::service::handler_error_code(&error), "INVALID_PARAMS");
        assert!(mock.events.try_recv().is_err(), "a request was sent");
    }

    /// The mock takes no locks. The server answers a begin only when it has them,
    /// so a call that waits for them is a call whose begin is not answered yet.
    #[tokio::test]
    async fn calls_on_one_database_use_one_turn_between_them() {
        let turns = own_turns();
        let (read, locks) = (
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(tokio::sync::Notify::new()),
        );
        let root = json!({"_key": "root", "name": "", "present": true, "revision": 1});
        let first_read = json!({"error": false, "hasMore": false, "result": [root]});
        let mut replies = vec![
            Reply::page(begun()),
            Reply::blocked(first_read, read.clone()),
            Reply::blocked(begun(), locks.clone()),
            answer(vec![]),
            committed(),
        ];
        // What the second call reads, once it has its locks.
        replies.extend(no_ops_at(1).into_iter().skip(1));
        replies.push(committed());
        let mut mock = Mock::new(replies).await;
        let start = |pool: &ArangoPool| {
            let pool = pool.clone();
            tokio::spawn(async move { apply_in_turn(&pool, batch(vec![]), turns, SHORT).await })
        };

        let first = start(&mock.pool);
        mock.event("POST transaction/begin").await;
        mock.event("POST cursor").await;
        let second = start(&mock.pool);
        mock.event("POST transaction/begin").await;
        assert_eq!(turns.available_permits(), 1, "the waiting call has a turn");

        // A call on another database gets that turn and goes through.
        let mut replies = no_ops_at(1);
        replies.push(committed());
        let other = Mock::new(replies).await;
        let reply = start(&other.pool).await.unwrap().unwrap();
        assert_eq!(reply["revision"], 1);

        read.notify_one();
        assert_eq!(first.await.unwrap().unwrap()["revision"], 1);
        locks.notify_one();
        assert_eq!(second.await.unwrap().unwrap()["revision"], 1);
        all_turns_are_free(turns, "three batches").await;
    }

    #[tokio::test]
    async fn a_third_batch_is_applied_when_a_turn_comes_free_while_it_waits() {
        let turns = own_turns();
        let first = turns.acquire().await.unwrap();
        let _second = turns.acquire().await.unwrap();
        let mut replies = no_ops_at(1);
        replies.push(committed());
        let mut mock = Mock::new(replies).await;
        let pool = mock.pool.clone();
        let mut call = Box::pin(apply_in_turn(&pool, batch(vec![]), turns, LONG));
        let early = tokio::time::timeout(SHORT, &mut call).await;
        assert!(early.is_err(), "it did not wait: {early:?}");
        mock.event("POST transaction/begin").await;
        assert!(mock.events.try_recv().is_err(), "a read was sent");
        drop(first);
        assert_eq!(call.await.unwrap()["revision"], 1);
    }

    #[tokio::test]
    async fn every_call_of_apply_takes_a_turn_of_the_daemon() {
        // The only test that holds these. Another test that applies a batch at
        // this moment waits, far less than the 5 seconds it has.
        let held = APPLY_TURNS.acquire_many(2).await.unwrap();
        let mut mock = Mock::new(vec![Reply::page(begun())]).await;
        let early = tokio::time::timeout(SHORT, apply(&mock.pool, batch(vec![]))).await;
        drop(held);
        assert!(early.is_err(), "it did not wait: {early:?}");
        mock.event("POST transaction/begin").await;
        mock.event("DELETE transaction/123").await;
    }

    #[tokio::test]
    async fn a_turn_is_given_back_however_the_call_ends() {
        let failure = || Reply {
            status: 500,
            body: json!({"error": true, "code": 500, "errorNum": 4,
                         "errorMessage": "fixture"}),
            gate: None,
        };
        let mut success = no_ops_at(1);
        success.push(committed());
        for (end, replies, code) in [
            ("a commit", success, None),
            ("a refusal", no_ops_at(2), Some("CONFLICT")),
            ("a failed begin", vec![failure()], Some("QUERY_FAILED")),
            (
                "a failed read",
                vec![Reply::page(begun()), failure()],
                Some("QUERY_FAILED"),
            ),
        ] {
            let turns = own_turns();
            let mock = Mock::new(replies).await;
            let result = apply_in_turn(&mock.pool, batch(vec![]), turns, LONG).await;
            let error = result.as_ref().err();
            assert_eq!(
                error.map(crate::service::handler_error_code),
                code,
                "{end}: {result:?}"
            );
            all_turns_are_free(turns, end).await;
        }

        // No answer of the mock makes a batch panic, so this work does.
        let turns = own_turns();
        let work = async move {
            assert_eq!(turns.available_permits(), 1);
            panic!("fixture")
        };
        let mock = Mock::new(vec![Reply::page(begun())]).await;
        let run = transaction::run(&mock.pool, vec![FOLDERS.into()], move |_| async move {
            let done: Result<(), Stop> = in_turn(turns, LONG, work).await;
            done.map_err(|_| ArangoError::Request("no panic".into()))
        });
        let error = run.await.unwrap_err();
        assert!(error.to_string().contains("panicked"), "{error}");
        all_turns_are_free(turns, "a panic").await;
    }

    #[tokio::test]
    async fn a_dropped_call_gives_its_turn_back_and_aborts() {
        let turns = own_turns();
        // The first read is never answered, so the batch is dropped inside it.
        let never = Arc::new(tokio::sync::Notify::new());
        let replies = vec![Reply::page(begun()), Reply::blocked(json!({}), never)];
        let mut mock = Mock::new(replies).await;
        let pool = mock.pool.clone();
        let call =
            tokio::spawn(async move { apply_in_turn(&pool, batch(vec![]), turns, LONG).await });
        mock.event("POST transaction/begin").await;
        mock.event("POST cursor").await;
        assert_eq!(turns.available_permits(), 1);
        call.abort();
        assert!(call.await.unwrap_err().is_cancelled());
        mock.event("DELETE transaction/123").await;
        all_turns_are_free(turns, "a dropped call").await;

        // One that is dropped while it waits for a turn takes none along.
        let held = turns.acquire_many(2).await.unwrap();
        let mut mock = Mock::new(vec![Reply::page(begun())]).await;
        let call = apply_in_turn(&mock.pool, batch(vec![]), turns, LONG);
        assert!(tokio::time::timeout(SHORT, call).await.is_err());
        mock.event("POST transaction/begin").await;
        mock.event("DELETE transaction/123").await;
        drop(held);
        all_turns_are_free(turns, "a dropped wait").await;
    }

    #[test]
    fn a_batch_sees_its_own_earlier_ops() {
        let mut map = map(&[
            add(1, "root", "x", folder(None)),
            add(2, "root", "y", folder(None)),
            add(3, &key(1), "f", file(1)),
        ]);
        assert_eq!(
            map.step(&gone(1), NOW),
            Err(format!("folder {} still holds present rows", key(1)))
        );
        assert_eq!(map.step(&move_to(1, &key(2), "x"), NOW), Ok(true));
        assert_eq!(
            map.step(&move_to(2, &key(1), "y"), NOW),
            Err("a folder cannot move into itself".into())
        );
        // The place it left is free, and the one it took is not.
        assert_eq!(map.step(&add(4, "root", "x", file(1)), NOW), Ok(true));
        assert_eq!(
            map.step(&add(5, &key(2), "x", file(1)), NOW),
            Err(format!("'x' is already in folder {} as {}", key(2), key(1)))
        );
        // Emptied, the folder goes, and its row with it.
        assert_eq!(map.step(&gone(3), NOW), Ok(true));
        assert_eq!(map.step(&gone(1), NOW), Ok(true));
        assert!(!map.rows.contains_key(&key(1)));
        assert_eq!(map.step(&gone(1), NOW), Ok(false));
    }

    #[test]
    fn a_move_is_checked_through_the_stored_folders_above() {
        // Only folder 1 is in the batch. 3 is in 2, and 2 is in 1.
        let mut map = map(&[
            add(1, "root", "a", folder(None)),
            add(3, "root", "c", folder(None)),
        ]);
        map.rows
            .get_mut(&key(3))
            .unwrap()
            .set("parent", json!(key(2)));
        map.links.insert(key(2), (key(1), 1));
        assert_eq!(
            map.step(&move_to(1, &key(3), "a"), NOW),
            Err("a folder cannot move into itself".into())
        );
        // Rows damaged into a ring end the walk with a refusal, not a hang.
        map.links.insert(key(2), (key(3), 1));
        assert_eq!(map.step(&move_to(1, &key(3), "a"), NOW), too_far(3));
    }

    /// Climbs from many depths meet on one trunk, some of it past the bound. The
    /// links have to give each parent the depth that it has.
    #[test]
    fn ways_that_share_folders_are_told_apart_and_walked_once() {
        let mut store = chain(4_200);
        let mut ops = Vec::new();
        let mut expected = Vec::new();
        for n in 0..2_000 {
            // Two folders below the trunk, so the named one is no trunk folder
            // and the one between is in no op. 2.1 folders apart, up to 4,198.
            let trunk = 1 + n * 21 / 10;
            put_folder(&mut store, 10_000 + n, &key(trunk));
            put_folder(&mut store, 20_000 + n, &key(10_000 + n));
            ops.push(add(30_000 + n, &key(20_000 + n), "f", file(1)));
            expected.push(if trunk + 2 <= 4_096 {
                Ok(true)
            } else {
                too_far(20_000 + n)
            });
        }
        assert!(expected.contains(&Ok(true)) && expected.contains(&too_far(21_999)));
        // The trunk, the 2,000 folders, and 16 for each start that meets it.
        let mut map = read_from(&store, &ops, 4_200 + 2_000 + 16 * 2_000).unwrap();
        let results: Vec<_> = ops.iter().map(|op| map.step(op, NOW)).collect();
        assert_eq!(results, expected);
    }

    #[test]
    fn a_batch_that_passes_too_many_folders_is_refused_and_a_smaller_one_is_not() {
        // Three folders, each at the end of 20 others that no way shares. The
        // folder just above the named one is where its climb starts.
        let mut store = map(&[]);
        for way in 1..=3 {
            put_folder(&mut store, way * 100, ROOT_KEY);
            for n in 1..=20 {
                put_folder(&mut store, way * 100 + n, &key(way * 100 + n - 1));
            }
        }
        let ops: Vec<Op> = (1..=3)
            .map(|way| add(way, &key(way * 100 + 20), "f", file(1)))
            .collect();
        assert_eq!(
            read_from(&store, &ops, 59).unwrap_err(),
            "invalid parameter 'ops': the ways from the parents of this batch to the home \
             folder pass more than 59 folders. Nothing was applied"
        );
        assert!(read_from(&store, &ops, 60).is_ok());
        // The same ops in two batches.
        for ops in [&ops[..2], &ops[2..]] {
            let mut map = read_from(&store, ops, 59).unwrap();
            for op in ops {
                assert_eq!(map.step(op, NOW), Ok(true));
            }
        }
    }

    /// A map in which no way shares a folder with another and none ends: the
    /// worst there is for what the walk keeps.
    #[test]
    fn the_walk_keeps_no_more_links_than_the_sum_counts() {
        let mut asked = 0;
        let mut fresh = 1_000_000;
        let ways = (0..2_000).map(key).collect();
        let result = climb_on(ways, &HashMap::new(), MAX_WALK_FOLDERS, |starts| {
            asked += starts.len();
            let answer = |start| {
                fresh += 16;
                json!([start, (0..16).map(|n| key(fresh + n)).collect::<Vec<_>>()])
            };
            starts.iter().map(answer).collect()
        });
        let text = result.unwrap_err();
        assert!(text.contains("pass more than 524288 folders"), "{text}");
        // Each climb leaves one link at most.
        assert!(asked <= LINKS_HELD, "{asked} climbs");
    }

    /// The tree shapes that the bound promises, with ways that share nothing: a
    /// full batch into 2,000 folders that lie 262 deep, and one that also moves
    /// or changes 2,000 folders, all of them 131 deep.
    #[test]
    fn a_full_batch_passes_on_ways_that_share_nothing() {
        for (ways, depth) in [(2_000, 262), (4_000, 131)] {
            separate_ways(ways, depth);
        }
    }

    fn separate_ways(count: u32, depth: u32) {
        let way = |n: u32| {
            let steps = (1..=16).map(move |step| {
                // A key says which way it is on and how deep: 1 is the top one.
                let (way, depth) = (n / 1_000, n % 1_000);
                (depth > step).then(|| way * 1_000 + depth - step)
            });
            let mut above: Vec<Option<String>> = steps.map(|n| n.map(key)).collect();
            if let Some(end) = above.iter_mut().find(|key| key.is_none()) {
                *end = Some(ROOT_KEY.into());
            }
            above
        };
        let ways = (0..count).map(|n| key(n * 1_000 + depth)).collect();
        let links = climb_on(ways, &HashMap::new(), MAX_WALK_FOLDERS, |starts| {
            let answer =
                |start: &String| json!([start, way(u32::from_str_radix(start, 16).unwrap())]);
            starts.iter().map(answer).collect()
        });
        let map = Map {
            links: links.unwrap(),
            ..Default::default()
        };
        for n in 0..count {
            assert_eq!(map.way_home(&key(n * 1_000 + depth), "x"), Way::Home);
        }
    }

    /// A row as large as `home::apply` can store it, against the numbers that
    /// the sum of [`APPLY_HELD_BYTES`] counts with.
    #[test]
    fn the_largest_row_stays_under_the_terms_of_the_sum() {
        // Every control character is six bytes of JSON, and the row holds these
        // three times: in its name, its place and its extension.
        let name = format!("a.{}", "\u{1}".repeat(MAX_NAME_BYTES - 2));
        let mut store = map(&[add(1, "root", "p", folder(None))]);
        let node = Node::File {
            dev: "1".repeat(20),
            ino: "1".repeat(20),
            btime: Some(NOW.into()),
            size: u64::MAX,
            mtime: NOW.into(),
            link: false,
        };
        assert_eq!(store.step(&add(2, &key(1), &name, node), NOW), Ok(true));
        let row = &store.rows[&key(2)];
        let fields = row.fields.len();
        assert!(fields <= FIELDS.len(), "{fields} fields");
        let text = json!({"key": key(2), "patch": row.fields}).to_string();
        assert!(text.len() <= ROW_TEXT, "{} bytes", text.len());
        // A response holds a page of them.
        assert!(ROWS_AT_ONCE as usize * text.len() <= RESPONSE_BYTES);
    }

    #[test]
    fn a_folder_is_kept_only_for_the_gone_rows_in_it() {
        let mut map = map(&[
            add(1, "root", "d", folder(None)),
            add(2, &key(1), "read", file(1)),
        ]);
        map.rows
            .get_mut(&key(2))
            .unwrap()
            .set("state", json!("current"));
        assert_eq!(map.step(&gone(2), NOW), Ok(true));
        assert_eq!(map.step(&gone(1), LATER), Ok(true));
        let row = &map.rows[&key(1)];
        assert!(!row.present());
        assert_eq!(row.text("gone_at"), LATER);
        assert!(!row.fields.contains_key("entry"));
        // The file cannot be back before the folder it is in.
        let back = |n, node| back_to(n, None, node);
        assert_eq!(
            map.step(&back(2, file(1)), LATER),
            Err(format!(
                "parent {} is not an open folder in the map",
                key(1)
            ))
        );
        assert_eq!(map.step(&back(1, folder(None)), LATER), Ok(true));
        assert_eq!(map.step(&back(2, file(1)), LATER), Ok(true));
        assert_eq!(map.rows[&key(2)].text("state"), "drifted");
        assert!(!map.rows[&key(2)].fields.contains_key("gone_at"));
    }

    #[test]
    fn ext_and_route_follow_the_name_and_the_link() {
        let mut map = map(&[add(1, "root", "a.txt", file(1))]);
        assert_eq!(map.step(&move_to(1, "root", "a.rs"), NOW), Ok(true));
        assert_eq!(map.rows[&key(1)].text("ext"), "rs");
        assert_eq!(map.rows[&key(1)].text("route"), "code");
        let link = Node::File {
            dev: "1".into(),
            ino: "3".into(),
            btime: None,
            size: 1,
            mtime: NOW.into(),
            link: true,
        };
        let change = Op::Change {
            key: key(1),
            node: link,
        };
        assert_eq!(map.step(&change, NOW), Ok(true));
        assert_eq!(map.rows[&key(1)].text("route"), "unrouted");
        assert_eq!(map.step(&change, NOW), Ok(false));
    }

    #[test]
    fn values_out_of_shape_are_refused_with_their_text() {
        let mut map = map(&[]);
        let bad = |dev: &str, mtime: &str| Node::File {
            dev: dev.into(),
            ino: "3".into(),
            btime: None,
            size: 1,
            mtime: mtime.into(),
            link: false,
        };
        for (op, reason) in [
            (
                Op::Gone {
                    key: "root".into(),
                    reason: None,
                },
                "the key is not 32 lowercase hex characters",
            ),
            (
                add(1, "root", "..", file(1)),
                "a name is 1 to 255 bytes, is not '.' or '..', and holds no slash and no null byte",
            ),
            (
                add(1, "root", "a", bad("x", NOW)),
                "dev and ino are 1 to 20 digits",
            ),
            (
                add(1, "root", "a", bad("1", "2026-12-24")),
                "a time has the shape 2026-12-24T10:11:12.123456789Z",
            ),
            (
                add(1, "root", "a", folder(Some("bored"))),
                "closed is one of hidden, skip_dir, ignored, other_filesystem, unreadable, settings",
            ),
        ] {
            assert_eq!(map.step(&op, NOW), Err(reason.into()));
        }
    }

    #[test]
    fn a_folder_move_writes_one_row_and_one_edge_only() {
        let mut map = map(&[
            add(1, "root", "a", folder(None)),
            add(2, "root", "z", folder(None)),
            add(3, &key(1), "f", file(1)),
        ]);
        let stored = map.rows.clone();
        assert_eq!(map.step(&move_to(1, &key(2), "a2"), NOW), Ok(true));
        let [folders, files, edges] = writes(&stored, &map.rows);
        assert_eq!(
            folders.update,
            [json!({"key": key(1), "patch": {
                "parent": key(2), "name": "a2", "entry": format!("{}/a2", key(2)),
            }})]
        );
        assert_eq!(files, Writes::default());
        assert_eq!(
            edges.update,
            [json!({"key": key(1), "patch": {
                "_from": format!("home_folders/{}", key(2)),
                "_to": format!("home_folders/{}", key(1)),
            }})]
        );
        assert!(folders.insert.is_empty() && folders.remove.is_empty());
        assert!(edges.insert.is_empty() && edges.remove.is_empty());
    }

    #[test]
    fn a_dropped_field_is_written_as_null_and_an_unknown_one_is_left() {
        let mut map = map(&[add(1, "root", "f", file(1))]);
        let row = map.rows.get_mut(&key(1)).unwrap();
        row.set("state", json!("current"));
        row.set("content_hash", json!("abc"));
        row.set("_rev", json!("r1"));
        let stored = map.rows.clone();
        assert_eq!(map.step(&gone(1), LATER), Ok(true));
        let [_, files, edges] = writes(&stored, &map.rows);
        assert_eq!(
            files.update,
            [json!({"key": key(1), "patch": {
                "present": false, "gone_at": LATER, "state": "gone", "entry": null,
            }})]
        );
        assert_eq!(edges, Writes::default());
    }

    #[test]
    fn a_key_that_comes_back_as_the_other_kind_changes_collection() {
        let mut map = map(&[add(1, "root", "x", file(1))]);
        let stored = map.rows.clone();
        assert_eq!(map.step(&gone(1), NOW), Ok(true));
        assert_eq!(map.step(&add(1, "root", "x", folder(None)), NOW), Ok(true));
        let [folders, files, edges] = writes(&stored, &map.rows);
        assert_eq!(files.remove, [json!(key(1))]);
        assert_eq!(folders.insert.len(), 1);
        assert_eq!(
            edges.update,
            [json!({"key": key(1), "patch": {
                "_from": "home_folders/root", "_to": format!("home_folders/{}", key(1)),
            }})]
        );
    }
}

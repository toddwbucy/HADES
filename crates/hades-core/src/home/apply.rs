//! The one function that writes the home folder map (g13 step 1). Only the stamp
//! of a kept copy, four fields of a file row, is `home::put`'s (g13 step 2).
//!
//! A batch is read, checked and written in one transaction that holds the three
//! map collections exclusively. The reads are a few queries, however many ops
//! there are. The checks run op by op against a [`Map`] in memory, so an op sees
//! what the earlier ones did, and all of them come before the first write. Only
//! the difference between the rows as read and the rows as checked is written.

use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

use serde_json::{Map as Fields, Value, json};

use super::files::UserFiles;
use super::model::{ApplyParams, Node, Op};
use super::put::{SWEEP_BUDGET, sweep};
use super::rules::{
    entry_of, ext_of, kept_when_gone, name_refusal, now_stamp, route_of, state_after_back,
    state_after_change, valid_key, valid_number, valid_time,
};
use super::{
    CLOSED_REASONS, CONTAINS, FILES, FOLDERS, MAX_BATCH_OPS, MAX_DEPTH, ROOT_KEY, Stop,
    in_transaction,
};
use crate::db::query::{self, ExecutionTarget};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::{HandlerError, REQUEST_DEADLINE};

/// The collections a batch writes, and so the ones it locks.
const WRITTEN: [&str; 3] = [FOLDERS, FILES, CONTAINS];

/// What the removal of copies leaves of a request's time, for the reply. Making
/// and sending it takes milliseconds.
const REPLY_RESERVE: Duration = Duration::from_secs(2);

/// Apply one batch of changes to the map, all of it or none.
///
/// The batch names the revision it was made against. The exclusive locks are
/// held from before that revision is read until the commit, so of two batches
/// made against one revision only the first is applied.
pub async fn apply(pool: &ArangoPool, params: ApplyParams) -> Result<Value, HandlerError> {
    let count = params.ops.len();
    if count > MAX_BATCH_OPS {
        return Err(refused(format!(
            "a batch holds at most {MAX_BATCH_OPS} ops and this one holds {count}"
        )));
    }
    let mut ops = Vec::with_capacity(count);
    for (i, raw) in params.ops.into_iter().enumerate() {
        let op: Op =
            serde_json::from_value(raw).map_err(|error| refused(format!("op {i}: {error}")))?;
        ops.push(op);
    }
    let caller = params.caller.unwrap_or_else(|| "local".into());
    let revision = params.revision;
    let copies = params.files.map(|files| (files, gone_keys(&ops)));

    let reply = in_transaction(
        pool,
        &WRITTEN,
        &[],
        "applying a batch to the home map",
        move |db| async move { run_batch(&db, revision, &ops, &caller).await },
    )
    .await?;
    if let Some((files, gone)) = copies
        && !gone.is_empty()
    {
        remove_copies(pool, &files, &gone).await;
    }
    Ok(reply)
}

fn gone_keys(ops: &[Op]) -> Vec<String> {
    let gone = ops.iter().filter_map(|op| match op {
        Op::Gone { key } => Some(key.clone()),
        _ => None,
    });
    gone.collect()
}

/// Remove the kept copies of files that a batch took off the map, once it is
/// committed (g13 step 2). What is not removed here is for the next full sweep.
///
/// The batch is stored whatever happens here, so a failure is only logged, and a
/// slow disk or database is left behind when the time is up: a call that is cut
/// off would tell the mapper that its batch failed. The text of the error names
/// no path.
async fn remove_copies(pool: &ArangoPool, files: &UserFiles, gone: &[String]) {
    // The batch is stored. Its request must not run out of time here, which would
    // tell the caller that it failed. Outside the service there is no deadline.
    let budget = REQUEST_DEADLINE
        .try_with(|deadline| deadline.saturating_duration_since(tokio::time::Instant::now()))
        .map_or(SWEEP_BUDGET, |left| {
            left.saturating_sub(REPLY_RESERVE).min(SWEEP_BUDGET)
        });
    let sweep = sweep(pool, files, Some(gone), Some(budget));
    match tokio::time::timeout(budget, sweep).await {
        Ok(Ok(removed)) => tracing::debug!(removed, "removed the copies of files that are gone"),
        Ok(Err(error)) => {
            tracing::warn!(%error, "the copies of files that are gone were not all removed");
        }
        Err(_) => tracing::warn!("removing the copies of files that are gone took too long"),
    }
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

    // Making the root row is a change of the map in itself, so a first batch
    // with nothing in it still gives revision 1.
    let mut changed = false;
    if !stored.contains_key(ROOT_KEY) {
        map.put(ROOT_KEY, Some(new_root(&now)));
        changed = true;
    }

    let mut applied = json!({"add": 0, "move": 0, "change": 0, "gone": 0, "back": 0});
    let mut unchanged = 0_u64;
    for (i, op) in ops.iter().enumerate() {
        let kind = op_name(op);
        match map.step(op, &now) {
            Ok(true) => {
                changed = true;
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
    }
    Ok(json!({"revision": current, "applied": applied, "unchanged": unchanged}))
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
        | Op::Gone { key }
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

/// One row, with every stored field. A field this module does not know, such as
/// one that a reading of the file adds, is carried along and never written.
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
    /// The stored folder above a folder, for the folders above each place that a
    /// folder moves to. A row in `rows` is newer and is asked first.
    above: HashMap<String, String>,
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

    /// Whether `folder` is `key`, or lies below it.
    fn is_within(&self, folder: &str, key: &str) -> bool {
        // Bounded, because rows damaged into a ring would never reach the home
        // folder. Such a ring counts as within: the move is refused.
        let mut at = folder;
        for _ in 0..=self.rows.len() + self.above.len() {
            if at == key {
                return true;
            }
            let above = match self.rows.get(at) {
                Some(row) => row.parent(),
                None => self.above.get(at).map(String::as_str),
            };
            match above {
                Some(parent) => at = parent,
                None => return false,
            }
        }
        true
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
            return Err("the key is not 32 lowercase hex characters".into());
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
                self.check_place(parent, name)?;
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
                // Before the place: for a folder moved into itself, "not an open
                // folder" or "already in" would name a lesser reason.
                if row.kind == Kind::Folder && self.is_within(parent, key) {
                    return Err("a folder cannot move into itself".into());
                }
                self.check_place(parent, name)?;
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
            Op::Gone { .. } => {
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
            Op::Back { node, .. } => {
                check_node(node)?;
                let old = self.row(key)?;
                check_kind(key, old, node)?;
                if old.present() {
                    return Ok(false);
                }
                let (parent, name) = (old.text("parent"), old.text("name"));
                self.check_place(parent, name)?;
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

fn gone_text(key: &str) -> String {
    format!("key {key} is gone from the home folder")
}

fn holds_text(key: &str) -> String {
    format!("folder {key} still holds present rows")
}

fn check_name(name: &str) -> Result<(), String> {
    name_refusal(name).map_or(Ok(()), |text| Err(text.into()))
}

fn check_kind(key: &str, row: &Row, node: &Node) -> Result<(), String> {
    if row.kind == Kind::of(node) {
        Ok(())
    } else {
        Err(format!("key {key} is a {}", row.kind.name()))
    }
}

fn check_node(node: &Node) -> Result<(), String> {
    let (dev, ino, times, closed) = match node {
        Node::Folder {
            dev,
            ino,
            btime,
            closed,
            ..
        } => (dev, ino, [btime.as_ref(), None], closed.as_ref()),
        Node::File {
            dev,
            ino,
            btime,
            mtime,
            ..
        } => (dev, ino, [btime.as_ref(), Some(mtime)], None),
    };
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

/// Run a query that returns one value. Each read below puts all it found in that
/// one value, so no read leaves a cursor open inside the transaction.
async fn one(db: &ArangoPool, aql: &str, bind: Value) -> Result<Value, ArangoError> {
    query::query_single(db, aql, Some(&bind), ExecutionTarget::Writer)
        .await?
        .ok_or_else(|| ArangoError::Request("a home map read returned no value".into()))
}

fn list(mut value: Value) -> Result<Vec<Value>, ArangoError> {
    match value.take() {
        Value::Array(rows) => Ok(rows),
        _ => Err(ArangoError::Request(
            "a home map read returned no list".into(),
        )),
    }
}

/// The keys of the first read: the root, and every key an op names as its
/// subject or as a parent.
fn named_keys(ops: &[Op]) -> BTreeSet<String> {
    let mut keys = BTreeSet::from([ROOT_KEY]);
    for op in ops {
        keys.insert(op_key(op));
        if let Op::Add { parent, .. } | Op::Move { parent, .. } = op {
            keys.insert(parent);
        }
    }
    // Text that is no key names no row. Its op is refused in its turn.
    keys.retain(|key| *key == ROOT_KEY || valid_key(key));
    keys.into_iter().map(String::from).collect()
}

/// The keys of the second read: the parents that only a stored row names.
///
/// A `back` names no parent. It returns the row to its last place, so the folder
/// there is checked like any other parent, and [`Map::check_place`] takes a row
/// that was not read for one that is not in the map.
fn unread_parents(ops: &[Op], stored: &HashMap<String, Row>) -> BTreeSet<String> {
    ops.iter()
        .filter(|op| matches!(op, Op::Back { .. }))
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
    let mut found = one(
        db,
        "LET folders = (FOR d IN @@folders FILTER d._key IN @keys RETURN d) \
         LET files = (FOR d IN @@files FILTER d._key IN @keys RETURN d) \
         RETURN {folders, files}",
        json!({"@folders": FOLDERS, "@files": FILES, "keys": keys}),
    )
    .await?;
    let mut rows = HashMap::new();
    for (field, kind) in [("folders", Kind::Folder), ("files", Kind::File)] {
        for value in list(found[field].take())? {
            let Value::Object(fields) = value else {
                return Err(ArangoError::Request("a home map row is no object".into()));
            };
            let row = Row { kind, fields };
            rows.insert(row.text("_key").to_owned(), row);
        }
    }
    Ok(rows)
}

/// What the checks need beyond the named rows: who holds each place, what each
/// closing folder holds, and what lies above each folder's new parent.
async fn read_around(
    db: &ArangoPool,
    ops: &[Op],
    stored: &HashMap<String, Row>,
    map: &mut Map,
) -> Result<(), ArangoError> {
    let is_folder = |key: &str| stored.get(key).is_some_and(|row| row.kind == Kind::Folder);
    let mut added_folders = BTreeSet::new();
    let mut places = BTreeSet::new();
    let mut closing = BTreeSet::new();
    let mut climbs = BTreeSet::new();
    let mut folder_moves = false;
    for op in ops {
        match op {
            Op::Add {
                key,
                parent,
                name,
                node,
            } => {
                places.insert(entry_of(parent, name));
                if Kind::of(node) == Kind::Folder {
                    added_folders.insert(key.as_str());
                    // A later move may go below this new folder, and the way up
                    // from there runs through its parent.
                    climbs.insert(parent.as_str());
                }
            }
            Op::Move { key, parent, name } => {
                places.insert(entry_of(parent, name));
                if is_folder(key) || added_folders.contains(key.as_str()) {
                    folder_moves = true;
                    climbs.insert(parent.as_str());
                }
            }
            Op::Change { key, node } => {
                if is_folder(key) && matches!(node, Node::Folder { closed, .. } if closed.is_some())
                {
                    closing.insert(key.as_str());
                }
            }
            Op::Gone { key } => {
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
        let found = one(
            db,
            "LET folders = (FOR d IN @@folders FILTER d.entry IN @places RETURN [d.entry, d._key]) \
             LET files = (FOR d IN @@files FILTER d.entry IN @places RETURN [d.entry, d._key]) \
             RETURN APPEND(folders, files)",
            json!({"@folders": FOLDERS, "@files": FILES, "places": places}),
        )
        .await?;
        for (entry, key) in pairs(found)? {
            map.taken.insert(entry, key);
        }
    }

    if !closing.is_empty() {
        // The rows already in the working copy are left out: the ops before may
        // have moved or removed them, so they are counted there. `put` has done
        // that for each of them as stored.
        let read: BTreeSet<&String> = stored.keys().collect();
        let found = one(
            db,
            "LET held = (FOR f IN @closing \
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
               RETURN {key: f, rows, present}) \
             RETURN held",
            json!({"@folders": FOLDERS, "@files": FILES, "closing": closing, "read": read}),
        )
        .await?;
        for held in list(found)? {
            let count = |field: &str| usize::from(held[field].as_u64().unwrap_or(0) > 0);
            let key = held["key"].as_str().unwrap_or_default();
            let inside = map.inside.entry(key.into()).or_default();
            inside.rows += count("rows");
            inside.present += count("present");
        }
    }

    if folder_moves {
        // A folder that is not stored yet has nothing stored above it.
        let starts: Vec<String> = climbs
            .into_iter()
            .filter(|key| *key != ROOT_KEY && is_folder(key))
            .map(|key| format!("{FOLDERS}/{key}"))
            .collect();
        if !starts.is_empty() {
            let found = one(
                db,
                "WITH @@folders \
                 LET above = (FOR s IN @starts \
                   FOR v, e IN 1..@depth INBOUND s @@contains \
                   RETURN DISTINCT [e._to, e._from]) \
                 RETURN above",
                json!({
                    "@folders": FOLDERS, "@contains": CONTAINS,
                    "starts": starts, "depth": MAX_DEPTH,
                }),
            )
            .await?;
            let key = |id: String| match id.split_once('/') {
                Some((_, key)) => key.to_owned(),
                None => id,
            };
            for (folder, parent) in pairs(found)? {
                map.above.insert(key(folder), key(parent));
            }
        }
    }
    Ok(())
}

fn pairs(found: Value) -> Result<Vec<(String, String)>, ArangoError> {
    list(found)?
        .into_iter()
        .map(|pair| {
            serde_json::from_value(pair)
                .map_err(|_| ArangoError::Request("a home map read returned no pair".into()))
        })
        .collect()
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
            let bind = json!({"@collection": collection, "docs": docs});
            query::query(db, aql, Some(&bind), None, false, ExecutionTarget::Writer).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        Op::Gone { key: key(n) }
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
        let fetch = |keys: BTreeSet<String>| -> HashMap<String, Row> {
            keys.into_iter()
                .filter_map(|key| store.rows.get(&key).cloned().map(|row| (key, row)))
                .collect()
        };
        let mut stored = fetch(named_keys(ops));
        let parents = fetch(unread_parents(ops, &stored));
        stored.extend(parents);
        let mut map = Map::default();
        for (key, row) in stored {
            map.put(&key, Some(row));
        }
        ops.iter().map(|op| map.step(op, LATER)).collect()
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
        let back = |n, node| Op::Back { key: key(n), node };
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
        map.above.insert(key(2), key(1));
        assert_eq!(
            map.step(&move_to(1, &key(3), "a"), NOW),
            Err("a folder cannot move into itself".into())
        );
        // Rows damaged into a ring end the walk with a refusal, not a hang.
        map.above.insert(key(2), key(3));
        assert_eq!(
            map.step(&move_to(1, &key(3), "a"), NOW),
            Err("a folder cannot move into itself".into())
        );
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
        let back = |n, node| Op::Back { key: key(n), node };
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
                Op::Gone { key: "root".into() },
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

//! Taking a chosen file, and removing the copies that no choice covers (g13
//! step 2).
//!
//! [`put`] decides whether a file is taken, stores one part of it, and stamps its
//! row when the copy is whole. [`sweep`] removes copies. Both decide with
//! [`upload_of`], as the list of chosen files does, and only `home::files` touches
//! the disk.
//!
//! A row may say less than the disk holds, and never more. So a stamp is taken
//! off before the bytes it names are replaced or removed, and it is set after the
//! new ones are in place. Wherever the work stops in between, a copy without a
//! stamp is left. The next question for its hash finds it, or a sweep takes it.
//!
//! A stamp can wait on the server until after this process gave up on it, and the
//! folder is free by then. So it is made for one revision of the row, and whoever
//! replaces or removes a copy first moves the row to another, also when the row
//! says nothing of a copy. A stamp that comes too late then finds no row.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use super::choice::Choices;
use super::choose::{statement, statement_within};
use super::covered::{Upload, above, upload_of};
use super::files::{LOCK_WAIT, MapKey, OpenHome, PART_BYTES, Progress, Refusal, UserFiles};
use super::list::{SERVER_BYTES, folders_of, parent_of, read_error};
use super::model::PutParams;
use super::rules::{now_stamp, valid_time};
use super::{FILES, MAX_NAME_BYTES, choices, database_error};
use crate::db::ArangoPool;
use crate::db::query::{self, FoldLimits};
use crate::dispatch::HandlerError;

/// How long a sweep that somebody waits for goes on to start new groups.
pub const SWEEP_BUDGET: Duration = Duration::from_secs(10);
/// How many copies a sweep looks at while it holds the folder.
const SWEEP_KEYS: usize = 2_000;
/// The age at which a sweep removes an unfinished upload.
const UNFINISHED_AGE: Duration = Duration::from_secs(60 * 60);
/// The length of a full part in base64. One byte more can have the same length,
/// so the part is measured again when it is decoded.
const ENCODED_PART: usize = PART_BYTES.div_ceil(3) * 4;
/// Where a text that is short in every good row is cut, in characters. One more
/// than the longest of them, a hash, so a cut text never passes for a whole one.
const CUT: usize = 65;
/// How many seconds the server gives a write. Less than the 30 s for which the
/// client waits, so that a write seldom lands when nobody waits for it any more.
const WRITE_SECONDS: u32 = 25;
/// Rows in one response of a sweep, and the largest such response. A row has 256
/// characters of name and 7 texts of at most [`CUT`], and JSON writes a character
/// in at most 6 bytes. Its key and its revision need no escapes. With its field
/// names it is under 5 KB.
const ROWS_AT_ONCE: u32 = 100;
const ROWS_BYTES: usize = 512 * 1024;

impl From<Refusal> for HandlerError {
    fn from(refusal: Refusal) -> Self {
        let Refusal { reason, detail } = refusal;
        Self::UploadRefused { reason, detail }
    }
}

fn refused(reason: &'static str, detail: String) -> HandlerError {
    HandlerError::UploadRefused { reason, detail }
}

/// A call that has the right shape, its part decoded.
struct Ask {
    key: MapKey,
    sha256: String,
    size: u64,
    mtime: String,
    offset: u64,
    /// `None` for a call that asks whether the copy is held.
    part: Option<Vec<u8>>,
}

/// Take one part of a chosen file, or say whether its copy is held.
///
/// The check that the file is chosen is made twice. The first time nothing on the
/// disk has been touched, so a refused call leaves no trace there. The second time
/// this call has the folder to itself, and a choice taken back in between is seen.
///
/// What one call holds in this process, at the most:
///
/// ```text
/// decoding: the part in base64, 10.7 MiB, and decoded, 8 MiB   18.7 MiB
/// deciding: the part, and reading the choices, 12 MiB          20   MiB
/// making room: the part, and a sweep, 41 MiB (see `sweep`)     49   MiB
/// ```
///
/// No file is held whole. The request as its transport hands it to the service
/// comes on top, 10.7 MiB for a full part, and so does what the transport keeps of
/// it besides. The service keeps no copy of its own. The database server holds at
/// most what `home::choices` and one step of `covered::above` allow a query, 64
/// MiB.
///
/// The largest write is the stamp: four fields, under 250 bytes, on one row. Its
/// body is under 3 KiB, with a name in which JSON writes each byte in six. Before
/// it, one field may be taken off the same row.
pub async fn put(pool: &ArangoPool, params: PutParams) -> Result<Value, HandlerError> {
    let mut params = params;
    let files = params.files.take();
    let ask = Arc::new(check(params)?);
    let files = files.ok_or_else(|| {
        refused(
            "off",
            "this endpoint keeps no copies of chosen files".into(),
        )
    })?;
    paired(pool, &files)?;
    let (max, size) = (files.limits().max_file, ask.size);
    if size > max {
        return Err(refused(
            "too_large",
            format!("one file holds at most {max} bytes here and this one holds {size}"),
        ));
    }
    decide(pool, &ask).await?;

    let stored = match locked(pool, &files, &ask).await {
        Err(HandlerError::UploadRefused {
            reason: "quota" | "no_space",
            ..
        }) if ask.offset == 0 => {
            // The folder is free again here, which the sweep needs. When the sweep
            // fails, the second try still gives the reason that counts.
            if let Err(error) = sweep(pool, &files, None, Some(SWEEP_BUDGET)).await {
                tracing::warn!(%error, "no room was made for an upload");
            }
            locked(pool, &files, &ask).await?
        }
        other => other?,
    };
    Ok(reply(&ask, stored))
}

/// Refuse a folder that belongs to another database than `pool`. No row there
/// knows its copies, so a sweep would remove every one of them.
pub(super) fn paired(pool: &ArangoPool, files: &UserFiles) -> Result<(), HandlerError> {
    if files.belongs_to(pool.database()) {
        return Ok(());
    }
    Err(HandlerError::ServiceError(
        "the folder of copies given belongs to another database".into(),
    ))
}

fn reply(ask: &Ask, stored: Progress) -> Value {
    let (held, received) = match stored {
        Progress::Kept => (true, ask.size),
        Progress::Received(bytes) => (false, bytes),
    };
    json!({
        "key": ask.key.as_str(), "held": held, "received": received, "part_bytes": PART_BYTES,
    })
}

/// Refuse a call that is out of shape. No refusal repeats what was sent: it can be
/// a path, and of any length.
fn check(params: PutParams) -> Result<Ask, HandlerError> {
    let invalid = |name: &str, reason: String| HandlerError::InvalidParameter {
        name: name.into(),
        reason,
    };
    let key = MapKey::parse(&params.key).ok_or_else(|| {
        invalid(
            "key",
            "a file is named by its row key in the home map".into(),
        )
    })?;
    let hex = |b: u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    if params.sha256.len() != 64 || !params.sha256.bytes().all(hex) {
        return Err(invalid(
            "sha256",
            "a hash is 64 lowercase hex characters".into(),
        ));
    }
    if !valid_time(&params.mtime) {
        return Err(invalid(
            "mtime",
            "a time has the shape 2026-12-24T10:11:12.123456789Z".into(),
        ));
    }
    if params.offset.is_some() && params.data.is_none() {
        return Err(invalid(
            "offset",
            "an offset is where data starts, and this call has no data".into(),
        ));
    }
    let offset = params.offset.unwrap_or(0);
    let part = match params.data {
        None => None,
        Some(data) => {
            let length = || invalid("data", format!("a part holds 1 byte to {PART_BYTES} bytes"));
            // Before it is decoded, which takes as much memory again.
            if data.is_empty() || data.len() > ENCODED_PART {
                return Err(length());
            }
            let part = STANDARD
                .decode(&data)
                .map_err(|_| invalid("data", "data is base64 with padding".into()))?;
            if part.len() > PART_BYTES {
                return Err(length());
            }
            let end = offset.checked_add(part.len() as u64);
            if end.is_none_or(|end| end > params.size) {
                return Err(invalid("data", "the part ends after the size named".into()));
            }
            Some(part)
        }
    };
    Ok(Ask {
        key,
        sha256: params.sha256,
        size: params.size,
        mtime: params.mtime,
        offset,
        part,
    })
}

/// What a query gives of a file row `d`: what [`upload_of`] and the stamp ask for,
/// and of that a bounded part, whatever is stored.
///
/// A value that is no text becomes `null`, because `LEFT` would turn it into text.
/// A name that is cut stays over [`MAX_NAME_BYTES`], for which nothing is decided.
fn row_aql() -> String {
    let text = |field: &str, cut: usize| {
        format!("{field}: IS_STRING(d.{field}) ? LEFT(d.{field}, {cut}) : null")
    };
    let number = |field: &str| format!("{field}: IS_NUMBER(d.{field}) ? d.{field} : null");
    let fields = [
        text("_key", CUT),
        text("_rev", CUT),
        text("parent", CUT),
        text("name", MAX_NAME_BYTES + 1),
        text("ext", CUT),
        text("route", CUT),
        text("mtime", CUT),
        text("content_hash", CUT),
        text("hashed_mtime", CUT),
        text("kept_at", CUT),
        number("size"),
        number("hashed_size"),
        "link: d.link != false".into(),
        "present: d.present == true".into(),
    ];
    format!("{{ {} }}", fields.join(", "))
}

/// The row of a file that is taken, as it is now. Everything else is refused.
///
/// It costs one row, the choices, and one climb: about 130 small queries for the deepest
/// path there can be, and one or two for most.
async fn decide(pool: &ArangoPool, ask: &Ask) -> Result<Value, HandlerError> {
    let key = ask.key.as_str();
    let aql = format!(
        "FOR d IN {FILES} FILTER d._key == @key LIMIT 1 RETURN {}",
        row_aql()
    );
    let row = statement(pool, &aql, json!({"key": key}))
        .await
        .map_err(read_error)?;
    if row.is_null() {
        return Err(refused(
            "not_mapped",
            format!("no file with key {key} is in the home map"),
        ));
    }
    if row["present"] != true {
        return Err(refused(
            "gone",
            format!("file {key} is gone from the home folder"),
        ));
    }

    let choices = choices(pool).await?;
    let folder = BTreeSet::from([parent_of(&row).to_owned()]);
    let above = above(pool, &folder, &choices).await?;
    match upload_of(&row, above.get(parent_of(&row)), &choices) {
        Upload::Unknown | Upload::NotChosen => Err(refused(
            "not_chosen",
            format!("no choice covers file {key}"),
        )),
        Upload::NotTaken(why) => Err(refused(
            "not_taken",
            format!("file {key} is chosen and not uploaded ({why})"),
        )),
        Upload::Wanted | Upload::Kept => {
            if row["size"].as_u64() == Some(ask.size) && row["mtime"] == ask.mtime {
                Ok(row)
            } else {
                Err(changed(key))
            }
        }
    }
}

fn changed(key: &str) -> HandlerError {
    refused(
        "changed",
        format!("the map holds another size or time for file {key}"),
    )
}

/// The refusal when a write finds the row at another revision, or not at all.
fn moved_on(key: &str) -> HandlerError {
    refused(
        "changed",
        format!("the map's row of file {key} changed while the file was sent"),
    )
}

/// Take the folder, decide again, and do the work.
async fn locked(
    pool: &ArangoPool,
    files: &UserFiles,
    ask: &Arc<Ask>,
) -> Result<Progress, HandlerError> {
    let home = files.open_in_turn(true, LOCK_WAIT).await?.ok_or_else(|| {
        refused(
            "unavailable",
            "this user's folder on the backend is not usable".into(),
        )
    })?;
    let row = decide(pool, ask).await?;
    // A task of its own. A request that is cut off drops this future, and the work
    // must still get from the bytes to their stamp with the folder locked.
    tokio::spawn(store(pool.clone(), home, row, ask.clone()))
        .await
        .map_err(|_| HandlerError::ServiceError("the upload ended early".into()))?
}

/// Everything that changes the disk or the row, `row` being the row as decided on.
async fn store(
    pool: ArangoPool,
    mut home: OpenHome,
    mut row: Value,
    ask: Arc<Ask>,
) -> Result<Progress, HandlerError> {
    let mut from = None;
    if ask.part.is_none() {
        let asked = ask.clone();
        let work = move |home: &OpenHome| home.holds(&asked.key, asked.size, &asked.sha256);
        let (same, held) = home.run(work).await?;
        home = same;
        if held? {
            stamp(&pool, &row, &ask).await?;
            return Ok(Progress::Kept);
        }
        // An empty file has no part to send, so it is written right here.
        if ask.size > 0 {
            from = same_bytes(&pool, &ask).await?;
            if from.is_none() {
                return Ok(Progress::Received(0));
            }
        }
    }

    let part = ask.part.as_deref().unwrap_or_default();
    let replaces = from.is_some() || ask.offset + part.len() as u64 == ask.size;
    let stamped = !row["kept_at"].is_null();
    if replaces && !(stamped && row["content_hash"] == ask.sha256) {
        // A copy without a stamp may have one on the way, for the bytes that are
        // there now.
        let asked = ask.clone();
        let (same, there) = home.run(move |home| home.has(&asked.key)).await?;
        home = same;
        if there? || stamped {
            row["_rev"] = clear_stamps(&pool, &[ask.key.as_str()], Some(&row["_rev"])).await?;
            if row["_rev"].is_null() {
                return Err(moved_on(ask.key.as_str()));
            }
        }
    }
    let asked = ask.clone();
    let (home, stored) = home
        .run(move |home| match &from {
            Some(from) => match home.copy_from(from, &asked.key, &asked.sha256) {
                Ok(true) => Ok(Progress::Kept),
                Ok(false) => Ok(Progress::Received(0)),
                // The first part that is sent then makes room.
                Err(full) if matches!(full.reason, "quota" | "no_space") => {
                    Ok(Progress::Received(0))
                }
                Err(refusal) => Err(refusal),
            },
            None => home.write_part(
                &asked.key,
                asked.offset,
                asked.part.as_deref().unwrap_or_default(),
                asked.size,
                &asked.sha256,
            ),
        })
        .await?;
    let stored = stored?;
    if stored == Progress::Kept {
        stamp(&pool, &row, &ask).await?;
    }
    // Only now: the stamp belongs to what lies there while the folder is locked.
    drop(home);
    Ok(stored)
}

/// Another file of this user whose copy has the same bytes. It reads the caller's
/// own database only, so nothing is told of what another user holds.
async fn same_bytes(pool: &ArangoPool, ask: &Ask) -> Result<Option<MapKey>, HandlerError> {
    let aql = format!(
        "FOR d IN {FILES} FILTER d.content_hash == @sha256 AND d.hashed_size == @size \
           AND d.kept_at != null AND d._key != @key LIMIT 1 RETURN d._key"
    );
    let bind = json!({"sha256": ask.sha256, "size": ask.size, "key": ask.key.as_str()});
    let found = statement(pool, &aql, bind).await.map_err(read_error)?;
    Ok(found.as_str().and_then(MapKey::parse))
}

/// Say on the row that its copy is held, when the row is still the one that was
/// decided on: the choice was looked up for that place and that name. The
/// revision keeps a stamp that comes late off a row whose copy has changed since.
///
/// It is not synced: when a power cut takes it back, the copy only has no stamp.
async fn stamp(pool: &ArangoPool, row: &Value, ask: &Ask) -> Result<(), HandlerError> {
    let aql = format!(
        "FOR d IN {FILES} FILTER d._key == @key AND d._rev == @rev AND d.present == true \
           AND d.parent == @parent AND d.name == @name \
           AND d.size == @size AND d.mtime == @mtime \
         UPDATE d WITH {{ content_hash: @sha256, hashed_size: @size, hashed_mtime: @mtime, \
           kept_at: @now }} IN {FILES} RETURN 1"
    );
    let bind = json!({
        "key": ask.key.as_str(), "rev": row["_rev"],
        "parent": row["parent"], "name": row["name"],
        "size": ask.size, "mtime": ask.mtime, "sha256": ask.sha256, "now": now_stamp(),
    });
    let stamped = statement_within(pool, &aql, bind, WRITE_SECONDS)
        .await
        .map_err(write_error)?;
    if stamped.is_null() {
        return Err(moved_on(ask.key.as_str()));
    }
    Ok(())
}

/// Say on the rows of these keys that no copy is held, and give the new revision
/// of the first of them, `null` when none has a row. A key without a row is passed
/// over. The largest body is 2,000 keys, 70 KB.
///
/// With `rev` only a row at that revision is written. The new revision lets a stamp
/// through, so an upload must not get one for a row it did not decide on.
///
/// A row without a stamp is written too, because only its new revision stops a
/// stamp that is on the way. The write is synced: the bytes change next, and after
/// a power cut the old stamp must not be back over them.
async fn clear_stamps(
    pool: &ArangoPool,
    keys: &[&str],
    rev: Option<&Value>,
) -> Result<Value, HandlerError> {
    let mut bind = json!({"keys": keys});
    let mut as_decided = "";
    if let Some(rev) = rev {
        bind["rev"] = rev.clone();
        as_decided = "AND d._rev == @rev ";
    }
    let aql = format!(
        "LET cleared = (FOR d IN {FILES} FILTER d._key IN @keys {as_decided}\
           UPDATE d WITH {{ kept_at: null }} IN {FILES} \
           OPTIONS {{ keepNull: false, waitForSync: true }} RETURN NEW._rev) \
         RETURN FIRST(cleared)"
    );
    statement_within(pool, &aql, bind, WRITE_SECONDS)
        .await
        .map_err(write_error)
}

fn write_error(source: crate::db::ArangoError) -> HandlerError {
    database_error(source, "recording a kept copy in the home map")
}

/// Delete the copies that no choice covers, and give their number. What was read
/// from them stays.
///
/// An unfinished upload of such a file goes with it, however fresh it is.
///
/// `only` limits it to these keys. Without it, every unfinished upload that is older
/// than [`UNFINISHED_AGE`] goes as well. It starts no new group after `budget`, and
/// does not wait for the folder beyond it. With a budget it starts at any of the
/// keys and goes round, so that no copy is always out of its reach.
///
/// The folder is locked for one group at a time, so uploads get their turn in
/// between, and a copy that is being written is never looked at.
///
/// What it holds in this process, at the most:
///
/// ```text
/// the keys of all copies, which only the disk can give (`OpenHome::keys`)  21 MiB
/// and for one group, whose rows are gone before the next one is read:
///   the choices                                                           1.5 MiB
///   2,000 rows, 3.1 KiB of text and 4.1 KiB parsed                       14.1 MiB
///   the ways up of 256 folders, and one response (`covered.rs`)           4.1 MiB
///   the keys that the first decision names                                0.2 MiB
///                                                      21 + 19.9, so under 41 MiB
/// ```
///
/// Reading the choices, 12 MiB, comes before the rows. The server holds
/// [`SERVER_BYTES`] for a query.
pub async fn sweep(
    pool: &ArangoPool,
    files: &UserFiles,
    only: Option<&[String]>,
    budget: Option<Duration>,
) -> Result<u64, HandlerError> {
    let swept = sweep_within(pool, files, only, budget).await?;
    Ok(swept.removed)
}

/// What a sweep did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Swept {
    pub removed: u64,
    /// Whether every key was looked at. Not when the budget ran out before.
    pub finished: bool,
}

/// [`sweep`], which also says whether it came to its end.
pub(super) async fn sweep_within(
    pool: &ArangoPool,
    files: &UserFiles,
    only: Option<&[String]>,
    budget: Option<Duration>,
) -> Result<Swept, HandlerError> {
    paired(pool, files)?;
    let start = Instant::now();
    let left = || budget.map(|budget| budget.saturating_sub(start.elapsed()));
    let wait = || left().map_or(LOCK_WAIT, |left| left.min(LOCK_WAIT));

    let mut keys: Vec<MapKey> = match only {
        Some(keys) => {
            let keys: BTreeSet<MapKey> = keys.iter().filter_map(|key| MapKey::parse(key)).collect();
            keys.into_iter().collect()
        }
        None => {
            let Some(home) = files.open_in_turn(false, wait()).await? else {
                return Ok(Swept {
                    removed: 0,
                    finished: true,
                });
            };
            let (_, keys) = home
                .run(|home| {
                    home.clear_unfinished(UNFINISHED_AGE)?;
                    home.keys()
                })
                .await?;
            keys?
        }
    };

    if budget.is_some() && !keys.is_empty() {
        let first = rand::random_range(0..keys.len());
        keys.rotate_left(first);
    }

    let mut removed = 0;
    for group in keys.chunks(SWEEP_KEYS) {
        if left().is_some_and(|left| left.is_zero()) {
            return Ok(Swept {
                removed,
                finished: false,
            });
        }
        let Some(home) = files.open_in_turn(false, wait()).await? else {
            break;
        };
        // The first decision takes a query for each step up, and by its end the
        // choices it read can be old. So those few keys are decided on again, with
        // the choices as they are now. A choice made after that second read is
        // still missed. Its file then has no stamp and no copy, so it is listed as
        // wanted and sent again.
        let mut gone = uncovered(pool, group).await?;
        if !gone.is_empty() {
            gone = uncovered(pool, &gone).await?;
        }
        if gone.is_empty() {
            continue;
        }
        let names: Vec<&str> = gone.iter().map(MapKey::as_str).collect();
        clear_stamps(pool, &names, None).await?;
        let (_, count) = home
            .run(move |home| {
                gone.iter().try_fold(0, |count, key| {
                    home.remove(key)
                        .map(|was_there| count + u64::from(was_there))
                })
            })
            .await?;
        removed += count?;
    }
    Ok(Swept {
        removed,
        finished: true,
    })
}

/// Take the stamp off every row whose copy is not in the folder with the size that
/// the row names, and count these rows in `cleared`. An upload then sends the file
/// again, where the stamp would have it held (g13 step 2).
///
/// A folder that is not there holds no copy. One that cannot be opened or looked
/// at is an error, and so is a read of the rows that fails. Nothing is taken off on
/// what such a read gave.
///
/// The rows are read first and the folder is looked at after them. A copy that is
/// put in place in between moves its row to another revision, and only a row at the
/// revision that was read is written.
///
/// It holds one group of rows at a time, under 1 MiB.
pub(super) async fn clear_lost_stamps(
    pool: &ArangoPool,
    files: &UserFiles,
    cleared: &mut u64,
) -> Result<(), HandlerError> {
    paired(pool, files)?;
    let mut after = String::new();
    loop {
        let rows = stamped_after(pool, &after).await?;
        let Some(last) = rows.last() else {
            return Ok(());
        };
        after = last.key.clone();
        let more = rows.len() == SWEEP_KEYS;
        // The folder stays locked until the rows are written, so no upload decides
        // on a stamp that is about to go.
        let (_home, lost) = match files.open_in_turn(false, LOCK_WAIT).await? {
            Some(home) => {
                let (home, lost) = home.run(move |home| lost_among(Some(home), rows)).await?;
                (Some(home), lost?)
            }
            None => (None, lost_among(None, rows)?),
        };
        if !lost.is_empty() {
            *cleared += clear_read_stamps(pool, &lost).await?;
        }
        if !more {
            return Ok(());
        }
    }
}

/// A row that says that its copy is held.
struct Stamped {
    key: String,
    rev: String,
    /// The size of the copy, `None` when the row does not name one.
    size: Option<u64>,
}

/// Those of `rows` whose copy is not in the folder, `None` being a folder that is
/// not there. A key that no copy can have was put there by hand and is passed over.
fn lost_among(home: Option<&OpenHome>, rows: Vec<Stamped>) -> Result<Vec<Stamped>, Refusal> {
    let mut lost = Vec::new();
    for row in rows {
        let Some(key) = MapKey::parse(&row.key) else {
            continue;
        };
        let there = match (home, row.size) {
            (Some(home), Some(size)) => home.has_copy(&key, size)?,
            _ => false,
        };
        if !there {
            lost.push(row);
        }
    }
    Ok(lost)
}

/// The next [`SWEEP_KEYS`] rows with a stamp, in the order of their keys.
async fn stamped_after(pool: &ArangoPool, after: &str) -> Result<Vec<Stamped>, HandlerError> {
    let aql = format!(
        "FOR d IN {FILES} FILTER d._key > @after AND d.kept_at != null \
           SORT d._key LIMIT {SWEEP_KEYS} \
           RETURN {{ key: d._key, rev: d._rev, \
             size: IS_NUMBER(d.hashed_size) ? d.hashed_size : null }}"
    );
    let limits = FoldLimits {
        batch_size: ROWS_AT_ONCE,
        response_bytes: ROWS_BYTES,
        max_rows: SWEEP_KEYS as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    let keep = |rows: &mut Vec<Stamped>, row: Value| {
        let text = |field: &str| row[field].as_str().map(str::to_owned);
        let (Some(key), Some(rev)) = (text("key"), text("rev")) else {
            let error = "a kept copy was listed without its key";
            return Err(crate::db::ArangoError::Request(error.into()));
        };
        let size = row["size"].as_u64();
        rows.push(Stamped { key, rev, size });
        Ok(())
    };
    query::query_fold(
        pool,
        &aql,
        json!({"after": after}),
        limits,
        Vec::new(),
        keep,
        (),
    )
    .await
    .map_err(read_error)
}

/// Take the stamp off these rows, where they are still as they were read, and give
/// the number of them.
async fn clear_read_stamps(pool: &ArangoPool, lost: &[Stamped]) -> Result<u64, HandlerError> {
    let aql = format!(
        "LET cleared = (FOR d IN {FILES} \
           FILTER d._key IN @keys AND d._rev == @revs[d._key] \
           UPDATE d WITH {{ kept_at: null }} IN {FILES} \
           OPTIONS {{ keepNull: false }} RETURN 1) \
         RETURN LENGTH(cleared)"
    );
    let keys: Vec<&str> = lost.iter().map(|row| row.key.as_str()).collect();
    let revs: BTreeMap<&str, &str> = lost
        .iter()
        .map(|row| (row.key.as_str(), row.rev.as_str()))
        .collect();
    let bind = json!({"keys": keys, "revs": revs});
    let cleared = statement_within(pool, &aql, bind, WRITE_SECONDS)
        .await
        .map_err(write_error)?;
    Ok(cleared.as_u64().unwrap_or(0))
}

/// Those of `group` that have no row, or a row that is not chosen or not taken.
///
/// Whether the file is still in the home folder does not count: the row of one that
/// was read is kept, and while a choice covers it so is the copy. A row for which
/// nothing can be decided keeps its copy too, because nobody took its choice back.
async fn uncovered(pool: &ArangoPool, group: &[MapKey]) -> Result<Vec<MapKey>, HandlerError> {
    // First, so that a choice which cannot be read ends the sweep.
    let choices: Choices = choices(pool).await?;
    let names: Vec<&str> = group.iter().map(MapKey::as_str).collect();
    let aql = format!(
        "FOR d IN {FILES} FILTER d._key IN @keys LIMIT {SWEEP_KEYS} RETURN {}",
        row_aql()
    );
    let limits = FoldLimits {
        batch_size: ROWS_AT_ONCE,
        response_bytes: ROWS_BYTES,
        max_rows: group.len() as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    let keep = |rows: &mut VecDeque<Value>, row| {
        rows.push_back(row);
        Ok(())
    };
    let bind = json!({"keys": names});
    let mut waiting = query::query_fold(pool, &aql, bind, limits, VecDeque::new(), keep, ())
        .await
        .map_err(read_error)?;

    let mut gone: BTreeSet<&str> = names.into_iter().collect();
    while !waiting.is_empty() {
        let folders = folders_of(&waiting);
        let above = above(pool, &folders, &choices).await?;
        while let Some(row) = waiting.pop_front_if(|row| folders.contains(parent_of(row))) {
            match upload_of(&row, above.get(parent_of(&row)), &choices) {
                Upload::NotChosen | Upload::NotTaken(_) => {}
                Upload::Unknown | Upload::Wanted | Upload::Kept => {
                    gone.remove(row["_key"].as_str().unwrap_or_default());
                }
            }
            // As in `covered::keep_chosen`: one name against 8,000 patterns takes a
            // while, and other calls run on this thread.
            tokio::task::yield_now().await;
        }
    }
    let gone = group.iter().filter(|key| gone.contains(key.as_str()));
    Ok(gone.cloned().collect())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;

    use sha2::{Digest, Sha256};
    use tempfile::TempDir;
    use tokio::sync::Notify;

    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::keys::hex_digest;
    use crate::dispatch::REQUEST_DEADLINE;
    use crate::home::apply;
    use crate::home::files::FileLimits;
    use crate::home::list::CLIMBS_AT_ONCE;
    use crate::home::model::ApplyParams;
    use crate::home::reconcile::will_be_tried_again;
    use crate::service::handler_error_code;

    const T1: &str = "2026-12-24T10:11:12.123456789Z";
    const LIMITS: FileLimits = FileLimits {
        max_file: 1_000,
        max_user: 1 << 20,
        reserve: 0,
    };

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    fn sha(bytes: &[u8]) -> String {
        hex_digest(&Sha256::digest(bytes))
    }

    /// The files dir as the operator makes it, whatever the umask of the test is.
    fn files_dir() -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        dir
    }

    /// The folder that belongs to the database of the mock.
    fn user(dir: &TempDir, limits: FileLimits) -> UserFiles {
        UserFiles::for_database(dir.path(), "fixture", limits).unwrap()
    }

    /// Lay `count` copies of nothing, under the keys from 1.
    fn lay_empty(files: &UserFiles, count: usize) {
        drop(files.open().unwrap());
        for n in 1..=count {
            fs::write(files.home().join(key(n)), b"").unwrap();
        }
    }

    /// Lay a copy of `bytes` under key `n`.
    fn lay(files: &UserFiles, n: usize, bytes: &[u8]) {
        let home = files.open().unwrap();
        let key = MapKey::parse(&key(n)).unwrap();
        home.write_part(&key, 0, bytes, bytes.len() as u64, &sha(bytes))
            .unwrap();
    }

    fn names(files: &UserFiles) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(files.home())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    fn page(rows: Vec<Value>) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }

    /// The choice of everything in the home folder but the logs.
    fn chosen() -> Reply {
        page(vec![
            json!({"key": "root-exclude", "node": "root", "rule": "exclude", "patterns": ["*.log"]}),
            json!({"key": "root-include", "node": "root", "rule": "include", "patterns": []}),
        ])
    }

    /// A file in the home folder as the query answers it, five bytes and no copy.
    fn row(n: usize) -> Value {
        json!({
            "_key": key(n), "_rev": "_read", "parent": "root", "name": "a.md", "ext": "md",
            "route": "document", "link": false, "size": 5, "mtime": T1, "present": true, "content_hash": null,
            "hashed_size": null, "hashed_mtime": null, "kept_at": null,
        })
    }

    /// [`row`] with the stamp of a copy of `bytes`.
    fn kept(n: usize, bytes: &[u8]) -> Value {
        let mut row = row(n);
        row["content_hash"] = json!(sha(bytes));
        row["hashed_size"] = json!(5);
        row["hashed_mtime"] = json!(T1);
        row["kept_at"] = json!(T1);
        row
    }

    /// A call for file 1 with its whole content.
    fn send(files: &UserFiles, bytes: &[u8]) -> PutParams {
        PutParams {
            key: key(1),
            sha256: sha(bytes),
            size: 5,
            mtime: T1.into(),
            offset: Some(0),
            data: Some(STANDARD.encode(bytes)),
            files: Some(files.clone()),
        }
    }

    fn reason(error: &HandlerError) -> &'static str {
        assert_eq!(handler_error_code(error), "UPLOAD_REFUSED", "{error:?}");
        match error {
            HandlerError::UploadRefused { reason, .. } => reason,
            other => panic!("{other:?}"),
        }
    }

    /// The next query sent. The server refuses one that names a variable it was
    /// not given, and one that was given a variable it does not name.
    async fn sent(mock: &mut Mock) -> Value {
        let body = mock.event("POST cursor").await;
        let aql = body["query"].as_str().unwrap();
        let named: BTreeSet<&str> = aql
            .split('@')
            .skip(1)
            .map(|rest| {
                let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                &rest[..end.unwrap_or(rest.len())]
            })
            .collect();
        let bound = body["bindVars"].as_object().unwrap();
        let bound: BTreeSet<&str> = bound.keys().map(String::as_str).collect();
        assert_eq!(named, bound, "{aql}");
        for (open, close) in [('(', ')'), ('{', '}'), ('[', ']')] {
            assert_eq!(aql.matches(open).count(), aql.matches(close).count());
        }
        assert!(body["memoryLimit"].as_u64().unwrap() > 0);
        body
    }

    /// The next query, which is the one that takes stamps off.
    async fn cleared(mock: &mut Mock) -> Value {
        let clear = sent(mock).await;
        let aql = clear["query"].as_str().unwrap();
        assert!(aql.contains("UPDATE d WITH { kept_at: null }"), "{aql}");
        assert!(aql.contains("keepNull: false, waitForSync: true"), "{aql}");
        assert!(aql.contains("RETURN NEW._rev"), "{aql}");
        // It moves the revision of a row that has no stamp as well.
        assert!(!aql.contains("kept_at !="), "{aql}");
        assert_eq!(clear["options"]["maxRuntime"], 25);
        clear
    }

    fn nothing_more_was_sent(mock: &mut Mock) {
        assert!(mock.events.try_recv().is_err(), "one more query was sent");
    }

    #[test]
    fn put_params_never_print_their_data() {
        let dir = files_dir();
        let files = UserFiles::for_database(dir.path(), "laptop_kb", LIMITS).unwrap();
        let params = send(&files, b"hello");
        let shown = format!("{params:?}");
        assert!(shown.contains("data_characters: Some(8)"), "{shown}");
        for hidden in ["aGVsbG8=", "laptop_kb", dir.path().to_str().unwrap()] {
            assert!(!shown.contains(hidden), "{shown}");
        }
    }

    #[test]
    fn the_put_fixtures_parse() {
        let call = include_str!("../../testdata/home/put_call.json");
        let params: PutParams = serde_json::from_str(call).unwrap();
        assert!(params.files.is_none());
        let ask = check(params).unwrap();
        assert_eq!(ask.part.as_deref(), Some(&b"hello"[..]));
        assert_eq!(ask.sha256, sha(b"hello"));

        let fixture: Value =
            serde_json::from_str(include_str!("../../testdata/home/put_reply.json")).unwrap();
        assert_eq!(reply(&ask, Progress::Kept), fixture);
        let part = reply(&ask, Progress::Received(3));
        assert_eq!(
            (&part["held"], &part["received"]),
            (&json!(false), &json!(3))
        );

        // A request cannot name the folder.
        for field in ["files", "path", "caller"] {
            let mut extra: Value = serde_json::from_str(call).unwrap();
            extra[field] = json!("x");
            assert!(serde_json::from_value::<PutParams>(extra).is_err());
        }
    }

    #[tokio::test]
    async fn a_call_out_of_shape_is_refused_before_any_query() {
        type Change = fn(&mut PutParams);
        let bytes_text = "'data': a part holds 1 byte to 8388608 bytes";
        let cases: [(Change, &str); 12] = [
            (
                |p| p.key = "../x".into(),
                "'key': a file is named by its row key in the home map",
            ),
            (
                |p| p.sha256 = "A".repeat(64),
                "'sha256': a hash is 64 lowercase hex characters",
            ),
            (
                |p| p.sha256 = "a".repeat(63),
                "'sha256': a hash is 64 lowercase hex characters",
            ),
            (
                |p| p.mtime = "2026-12-24".into(),
                "'mtime': a time has the shape 2026-12-24T10:11:12.123456789Z",
            ),
            (
                |p| p.data = None,
                "'offset': an offset is where data starts, and this call has no data",
            ),
            (|p| p.data = Some(String::new()), bytes_text),
            // No base64 at all, so its length was looked at first.
            (|p| p.data = Some("!".repeat(ENCODED_PART + 1)), bytes_text),
            // The same length in base64 as a full part.
            (
                |p| p.data = Some(STANDARD.encode(vec![0; PART_BYTES + 1])),
                bytes_text,
            ),
            (
                |p| p.data = Some("aGVsbG8".into()),
                "'data': data is base64 with padding",
            ),
            (|p| p.size = 4, "'data': the part ends after the size named"),
            (
                |p| p.offset = Some(1),
                "'data': the part ends after the size named",
            ),
            (
                |p| p.offset = Some(u64::MAX),
                "'data': the part ends after the size named",
            ),
        ];
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        let mut mock = Mock::new(vec![]).await;
        for (change, text) in cases {
            let mut params = send(&files, b"hello");
            change(&mut params);
            let error = put(&mock.pool, params).await.unwrap_err();
            assert_eq!(handler_error_code(&error), "INVALID_PARAMS");
            assert_eq!(error.to_string(), format!("invalid parameter {text}"));
        }

        let off = PutParams {
            files: None,
            ..send(&files, b"hello")
        };
        let error = put(&mock.pool, off).await.unwrap_err();
        assert_eq!(reason(&error), "off");
        assert_eq!(
            error.to_string(),
            "off: this endpoint keeps no copies of chosen files"
        );
        let large = PutParams {
            size: 1_001,
            ..send(&files, b"hello")
        };
        let error = put(&mock.pool, large).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "too_large: one file holds at most 1000 bytes here and this one holds 1001"
        );
        nothing_more_was_sent(&mut mock);
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn a_file_that_is_not_chosen_makes_no_folder_and_no_write() {
        let mut nameless = row(1);
        nameless["name"] = Value::Null;
        for (stored, choices) in [
            (row(1), page(vec![])),
            // Nothing can be decided about this one.
            (nameless, chosen()),
        ] {
            let dir = files_dir();
            let mut mock = Mock::new(vec![page(vec![stored]), choices]).await;
            let error = put(&mock.pool, send(&user(&dir, LIMITS), b"hello"))
                .await
                .unwrap_err();
            assert_eq!(reason(&error), "not_chosen");
            assert_eq!(
                error.to_string(),
                format!("not_chosen: no choice covers file {}", key(1))
            );
            for _ in 0..2 {
                assert!(
                    !sent(&mut mock).await["query"]
                        .to_string()
                        .contains("UPDATE")
                );
            }
            nothing_more_was_sent(&mut mock);
            assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
        }
    }

    #[tokio::test]
    async fn a_choice_taken_back_before_the_lock_is_seen_after_it() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        let mut mock = Mock::new(vec![
            page(vec![row(1)]),
            chosen(),
            page(vec![row(1)]),
            page(vec![]),
        ])
        .await;
        let error = put(&mock.pool, send(&files, b"hello")).await.unwrap_err();
        assert_eq!(reason(&error), "not_chosen");
        for _ in 0..4 {
            sent(&mut mock).await;
        }
        nothing_more_was_sent(&mut mock);
        assert_eq!(names(&files), [""; 0]);
    }

    /// The answers of the two checks of one call, for a file that is chosen.
    fn checked_twice(stored: &Value) -> Vec<Reply> {
        let once = || [page(vec![stored.clone()]), chosen()];
        once().into_iter().chain(once()).collect()
    }

    fn row_changed() -> String {
        format!(
            "changed: the map's row of file {} changed while the file was sent",
            key(1)
        )
    }

    #[tokio::test]
    async fn the_stamp_names_all_that_the_check_was_made_for() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        let mut replies = checked_twice(&row(1));
        replies.push(page(vec![json!(1)]));
        // The second call finds the copy without a stamp, and then that the row is
        // another one by now.
        replies.extend(checked_twice(&row(1)));
        replies.extend([page(vec![json!("_cleared")]), page(vec![])]);
        let mut mock = Mock::new(replies).await;

        let reply = put(&mock.pool, send(&files, b"hello")).await.unwrap();
        assert_eq!(
            reply,
            json!({"key": key(1), "held": true, "received": 5, "part_bytes": PART_BYTES})
        );
        for _ in 0..4 {
            sent(&mut mock).await;
        }
        let stamp = sent(&mut mock).await;
        let mut bound = stamp["bindVars"].clone();
        assert!(valid_time(bound["now"].take().as_str().unwrap()));
        assert_eq!(
            bound,
            json!({
                "key": key(1), "parent": "root", "name": "a.md", "size": 5, "mtime": T1,
                "sha256": sha(b"hello"), "now": null, "rev": "_read",
            })
        );
        let aql = stamp["query"].as_str().unwrap();
        for condition in [
            "d._key == @key",
            "d._rev == @rev",
            "d.present == true",
            "d.parent == @parent",
            "d.name == @name",
            "d.size == @size",
            "d.mtime == @mtime",
        ] {
            assert!(aql.contains(condition), "{aql}");
        }
        assert_eq!(stamp["options"]["maxRuntime"], 25);

        let error = put(&mock.pool, send(&files, b"hello")).await.unwrap_err();
        assert_eq!(error.to_string(), row_changed());
        for _ in 0..4 {
            sent(&mut mock).await;
        }
        cleared(&mut mock).await;
        assert_eq!(sent(&mut mock).await["bindVars"]["rev"], "_cleared");
        assert_eq!(names(&files), [key(1)]);
    }

    #[tokio::test]
    async fn a_call_that_is_cut_off_leaves_no_stamp_of_other_bytes() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        lay(&files, 1, b"older");
        let copy = files.home().join(key(1));

        let gate = Arc::new(Notify::new());
        let mut replies = checked_twice(&kept(1, b"older"));
        let done = json!({"result": ["_cleared"], "hasMore": false});
        replies.push(Reply::blocked(done, gate.clone()));
        replies.push(page(vec![json!(1)]));
        let mut mock = Mock::new(replies).await;
        let (pool, params) = (mock.pool.clone(), send(&files, b"newer"));
        let call = tokio::spawn(async move { put(&pool, params).await });
        for _ in 0..4 {
            sent(&mut mock).await;
        }
        // The stamp of the old bytes goes before the bytes do.
        let clear = cleared(&mut mock).await;
        assert_eq!(clear["bindVars"], json!({"keys": [key(1)], "rev": "_read"}));
        assert_eq!(fs::read(&copy).unwrap(), b"older");

        call.abort();
        assert!(call.await.unwrap_err().is_cancelled());
        // The folder is still taken, so no other call comes in between.
        let short = Duration::from_millis(50);
        let busy = files.open_in_turn(false, short).await.err().unwrap();
        assert_eq!(busy.reason, "busy");
        gate.notify_one();
        let stamp = sent(&mut mock).await;
        assert_eq!(stamp["bindVars"]["sha256"], json!(sha(b"newer")));
        assert_eq!(stamp["bindVars"]["rev"], "_cleared");
        assert_eq!(fs::read(&copy).unwrap(), b"newer");
        let open = files.open_in_turn(false, Duration::from_secs(2)).await;
        assert!(open.unwrap().is_some());
    }

    #[tokio::test]
    async fn a_copy_without_a_stamp_is_replaced_after_its_row_moved_on() {
        // Its stamp may still be on the way, and must not name the new bytes. The
        // hash in the row is of a copy from before.
        let mut unstamped = kept(1, b"newer");
        unstamped["kept_at"] = Value::Null;
        for (revision, bytes) in [(json!("_cleared"), b"newer"), (Value::Null, b"older")] {
            let dir = files_dir();
            let files = user(&dir, LIMITS);
            lay(&files, 1, b"older");
            let mut replies = checked_twice(&unstamped);
            replies.extend([page(vec![revision.clone()]), page(vec![json!(1)])]);
            let mut mock = Mock::new(replies).await;
            let result = put(&mock.pool, send(&files, b"newer")).await;
            for _ in 0..4 {
                sent(&mut mock).await;
            }
            // Only the row that was decided on: it can be private by now.
            let clear = cleared(&mut mock).await;
            assert_eq!(clear["bindVars"]["rev"], "_read");
            let aql = clear["query"].as_str().unwrap();
            assert!(aql.contains("AND d._rev == @rev "), "{aql}");
            if revision.is_null() {
                // The row went or changed, so nothing is written over the copy.
                assert_eq!(result.unwrap_err().to_string(), row_changed());
            } else {
                assert_eq!(result.unwrap()["held"], true);
                assert_eq!(sent(&mut mock).await["bindVars"]["rev"], "_cleared");
            }
            nothing_more_was_sent(&mut mock);
            assert_eq!(fs::read(files.home().join(key(1))).unwrap(), bytes);
        }
    }

    #[tokio::test]
    async fn a_folder_of_another_database_is_refused_before_any_work() {
        let dir = files_dir();
        let other = UserFiles::for_database(dir.path(), "reader_kb", LIMITS).unwrap();
        let mut mock = Mock::new(vec![]).await;
        let mut errors = vec![put(&mock.pool, send(&other, b"hello")).await.unwrap_err()];
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());

        lay(&other, 1, b"hello");
        let one = [key(1)];
        for only in [None, Some(&one[..])] {
            errors.push(sweep(&mock.pool, &other, only, None).await.unwrap_err());
        }
        for error in errors {
            assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
            let text = error.to_string();
            assert!(text.contains("another database"), "{text}");
            assert!(!text.contains(dir.path().to_str().unwrap()), "{text}");
        }
        assert_eq!(names(&other), [key(1)]);
        nothing_more_was_sent(&mut mock);
    }

    #[tokio::test]
    async fn a_copy_is_held_only_with_the_size_and_the_hash() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        lay(&files, 1, b"hello");
        let question = |sha256: String, size: u64| PutParams {
            sha256,
            size,
            offset: None,
            data: None,
            ..send(&files, b"hello")
        };
        // The bytes are there and the row knows nothing of them.
        let mut replies = checked_twice(&row(1));
        replies.push(page(vec![json!(1)]));
        // Another hash, which no other file of the user has.
        replies.extend(checked_twice(&row(1)));
        replies.push(page(vec![]));
        // The right hash and a size that the bytes do not have.
        let mut six = row(1);
        six["size"] = json!(6);
        replies.extend(checked_twice(&six));
        replies.push(page(vec![]));
        let mut mock = Mock::new(replies).await;

        let held = put(&mock.pool, question(sha(b"hello"), 5)).await.unwrap();
        assert_eq!(
            (&held["held"], &held["received"]),
            (&json!(true), &json!(5))
        );
        for (hash, size) in [(sha(b"other"), 5), (sha(b"hello"), 6)] {
            let reply = put(&mock.pool, question(hash, size)).await.unwrap();
            assert_eq!(
                (&reply["held"], &reply["received"]),
                (&json!(false), &json!(0))
            );
        }
        for _ in 0..15 {
            sent(&mut mock).await;
        }
        nothing_more_was_sent(&mut mock);
    }

    #[tokio::test]
    async fn a_first_part_without_room_sweeps_once_and_tries_again() {
        let small = FileLimits {
            max_user: 4_096,
            ..LIMITS
        };
        // The old copy has no row in the first case, and is still chosen in the
        // second.
        for (old_row, freed) in [(vec![], true), (vec![kept(2, b"older")], false)] {
            let dir = files_dir();
            let files = user(&dir, small);
            lay(&files, 2, b"older");
            let mut replies = checked_twice(&row(1));
            replies.extend([chosen(), page(old_row)]);
            if freed {
                replies.extend([chosen(), page(vec![]), page(vec![Value::Null])]);
            }
            replies.extend([page(vec![row(1)]), chosen(), page(vec![json!(1)])]);
            let mut mock = Mock::new(replies).await;
            let result = put(&mock.pool, send(&files, b"hello")).await;
            if freed {
                assert_eq!(result.unwrap()["held"], true);
                assert_eq!(names(&files), [key(1)]);
            } else {
                assert_eq!(reason(&result.unwrap_err()), "quota");
                assert_eq!(names(&files), [key(2)]);
            }
            for _ in 0..if freed { 12 } else { 8 } {
                sent(&mut mock).await;
            }
            nothing_more_was_sent(&mut mock);
        }
    }

    #[tokio::test]
    async fn a_sweep_removes_what_two_decisions_name_and_clears_the_stamp_first() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        for n in 1..=6 {
            lay(&files, n, b"hello");
        }
        let with = |n: usize, field: &str, value: Value| {
            let mut row = kept(n, b"hello");
            row[field] = value;
            row
        };
        let gate = Arc::new(Notify::new());
        let done = json!({"result": [], "hasMore": false});
        let mut mock = Mock::new(vec![
            chosen(),
            // 4 has no row.
            page(vec![
                with(1, "name", json!("a.log")),
                with(2, "name", Value::Null),
                with(3, "parent", Value::Null),
                with(5, "link", json!(true)),
                with(6, "present", json!(false)),
            ]),
            // Nothing covers 5 the first time, and a choice does the second time.
            chosen(),
            page(vec![with(1, "name", json!("a.log")), kept(5, b"hello")]),
            Reply::blocked(done, gate.clone()),
        ])
        .await;
        let (pool, user) = (mock.pool.clone(), files.clone());
        let call = tokio::spawn(async move { sweep(&pool, &user, None, None).await });
        sent(&mut mock).await;
        let rows = sent(&mut mock).await;
        assert_eq!(
            rows["bindVars"]["keys"],
            json!((1..=6).map(key).collect::<Vec<_>>())
        );
        sent(&mut mock).await;
        let again = sent(&mut mock).await;
        assert_eq!(again["bindVars"]["keys"], json!([key(1), key(4), key(5)]));
        let clear = cleared(&mut mock).await;
        assert_eq!(clear["bindVars"]["keys"], json!([key(1), key(4)]));
        assert_eq!(names(&files).len(), 6, "a copy went before its stamp");
        gate.notify_one();
        assert_eq!(call.await.unwrap().unwrap(), 2);
        assert_eq!(names(&files), [key(2), key(3), key(5), key(6)]);
        nothing_more_was_sent(&mut mock);
    }

    #[tokio::test]
    async fn a_sweep_removes_nothing_on_a_choice_it_cannot_read() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        let bad = || page(vec![json!({"key": "bad"})]);
        let mut mock = Mock::new(vec![bad(), chosen(), page(vec![]), bad()]).await;
        // No folder, so nothing to ask.
        assert_eq!(sweep(&mock.pool, &files, None, None).await.unwrap(), 0);
        nothing_more_was_sent(&mut mock);
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());

        lay(&files, 1, b"hello");
        // The first decision cannot read it, and then the second one.
        for queries in [1, 3] {
            let error = sweep(&mock.pool, &files, None, None).await.unwrap_err();
            assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
            assert_eq!(names(&files), [key(1)]);
            for _ in 0..queries {
                sent(&mut mock).await;
            }
        }
        // A budget that is used up starts no group.
        let none = Some(Duration::ZERO);
        assert_eq!(sweep(&mock.pool, &files, None, none).await.unwrap(), 0);
        // Text that is no key names no copy.
        let odd = ["../x".to_owned()];
        assert_eq!(
            sweep(&mock.pool, &files, Some(&odd), None).await.unwrap(),
            0
        );
        nothing_more_was_sent(&mut mock);
    }

    #[tokio::test]
    async fn a_sweep_of_more_copies_than_one_group_reaches_them_all() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        lay_empty(&files, SWEEP_KEYS + 1);
        // No key has a row.
        let group = || {
            [
                chosen(),
                page(vec![]),
                chosen(),
                page(vec![]),
                page(vec![Value::Null]),
            ]
        };
        let mut mock = Mock::new(group().into_iter().chain(group()).collect()).await;
        let removed = sweep(&mock.pool, &files, None, None).await.unwrap();
        assert_eq!(removed, SWEEP_KEYS as u64 + 1);
        assert_eq!(names(&files), [""; 0]);
        for keys in [
            (1..=SWEEP_KEYS).map(key).collect::<Vec<_>>(),
            vec![key(SWEEP_KEYS + 1)],
        ] {
            for _ in 0..2 {
                sent(&mut mock).await;
                assert_eq!(sent(&mut mock).await["bindVars"]["keys"], json!(keys));
            }
            assert_eq!(cleared(&mut mock).await["bindVars"]["keys"], json!(keys));
        }
        nothing_more_was_sent(&mut mock);
    }

    #[tokio::test]
    async fn a_sweep_decides_the_files_of_more_folders_than_one_climb_takes() {
        const FILES: usize = 300;
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        lay_empty(&files, FILES);
        let folder = |n: usize| key(1_000 + n);
        // One log in the first group of folders, and one in the second.
        let logs = [10, 290];
        let stored = |n: usize| {
            let mut row = kept(n, b"");
            row["parent"] = json!(folder(n));
            if logs.contains(&n) {
                row["name"] = json!("a.log");
            }
            row
        };
        let ways = |numbers: &[usize]| {
            let way = |n: &usize| {
                json!({
                    "key": folder(*n), "above": [[folder(*n), false], ["root", false]],
                    "next": null, "revision": 1,
                })
            };
            page(numbers.iter().map(way).collect())
        };
        let all: Vec<usize> = (1..=FILES).collect();
        let (first, second) = all.split_at(CLIMBS_AT_ONCE);
        let rows = |numbers: &[usize]| page(numbers.iter().map(|n| stored(*n)).collect());
        let mut mock = Mock::new(vec![
            chosen(),
            rows(&all),
            ways(first),
            ways(second),
            chosen(),
            rows(&logs),
            ways(&logs),
            page(vec![json!("_cleared")]),
        ])
        .await;
        assert_eq!(sweep(&mock.pool, &files, None, None).await.unwrap(), 2);
        for _ in 0..2 {
            sent(&mut mock).await;
        }
        for group in [first, second] {
            let folders: Vec<String> = group.iter().map(|n| folder(*n)).collect();
            assert_eq!(sent(&mut mock).await["bindVars"]["keys"], json!(folders));
        }
        for _ in 0..3 {
            sent(&mut mock).await;
        }
        let clear = cleared(&mut mock).await;
        assert_eq!(clear["bindVars"]["keys"], json!([key(10), key(290)]));
        let left: Vec<String> = all
            .iter()
            .filter(|n| !logs.contains(n))
            .map(|n| key(*n))
            .collect();
        assert_eq!(names(&files), left);
        nothing_more_was_sent(&mut mock);
    }

    #[tokio::test]
    async fn a_sweep_with_a_budget_starts_anywhere_and_goes_round() {
        let dir = files_dir();
        let files = user(&dir, LIMITS);
        lay_empty(&files, 40);
        let sorted: Vec<String> = (1..=40).map(key).collect();
        // Rows that cannot be read end the sweep, once it has named its keys.
        let once = || [chosen(), Reply::page(json!({"result": "none"}))];
        let mut mock = Mock::new((0..21).flat_map(|_| once()).collect()).await;
        let mut starts = BTreeSet::new();
        for run in 0..21 {
            let budget = (run > 0).then_some(SWEEP_BUDGET);
            sweep(&mock.pool, &files, None, budget).await.unwrap_err();
            sent(&mut mock).await;
            let rows = sent(&mut mock).await;
            let mut keys: Vec<String> =
                serde_json::from_value(rows["bindVars"]["keys"].clone()).unwrap();
            if budget.is_none() {
                assert_eq!(keys, sorted);
                continue;
            }
            starts.insert(keys[0].clone());
            let turned = sorted.iter().position(|key| *key == keys[0]).unwrap();
            keys.rotate_right(turned);
            assert_eq!(keys, sorted);
        }
        // Twenty times the same place would be one chance in 40 to the 19th.
        assert!(starts.len() > 1, "{starts:?}");
        assert_eq!(names(&files), sorted);
    }

    /// The answers to a batch that takes file 1 out of the map.
    fn batch_replies() -> Vec<Reply> {
        let mut stored = row(1);
        stored["state"] = json!("mapped");
        stored["entry"] = json!("root/a.md");
        let root = json!({"_key": "root", "name": "", "present": true, "revision": 1});
        vec![
            // The collections: this database holds conversations.
            page(vec![json!({"name": "conversation_file_edges", "type": 3})]),
            Reply::page(json!({"result": {"id": "1", "status": "running"}})),
            // The folders of the batch and its files, then three writes and the links of
            // conversations.
            page(vec![root]),
            page(vec![stored]),
            page(vec![]),
            page(vec![]),
            page(vec![]),
            page(vec![]),
            Reply::page(json!({"result": {"id": "1", "status": "committed"}})),
        ]
    }

    fn batch(files: &UserFiles) -> ApplyParams {
        ApplyParams {
            revision: 1,
            ops: vec![json!({"op": "gone", "key": key(1)})],
            caller: None,
            files: Some(files.clone()),
        }
    }

    #[tokio::test]
    async fn a_stored_batch_is_answered_within_the_time_of_its_request() {
        for (millis, asked) in [(1_000, false), (3_000, true)] {
            let dir = files_dir();
            let files = user(&dir, LIMITS);
            lay(&files, 1, b"hello");
            let mut replies = batch_replies();
            // A server that never gives the choices.
            let never = Arc::new(Notify::new());
            replies.push(Reply::blocked(json!({"result": []}), never));
            let mut mock = Mock::new(replies).await;
            let deadline = tokio::time::Instant::now() + Duration::from_millis(millis);
            let work = apply(&mock.pool, batch(&files));
            let reply = REQUEST_DEADLINE.scope(deadline, work).await.unwrap();
            assert_eq!(reply["applied"]["gone"], 1);
            assert_eq!(reply["copies_left"], true);
            assert!(tokio::time::Instant::now() < deadline);
            assert_eq!(names(&files), [key(1)]);

            mock.event("GET collection").await;
            mock.event("POST transaction/begin").await;
            for _ in 0..6 {
                mock.event("POST cursor").await;
            }
            mock.event("PUT transaction/1").await;
            if asked {
                sent(&mut mock).await;
            }
            nothing_more_was_sent(&mut mock);
        }
    }

    /// The commit is sent and its answer never comes, or comes to nobody. The rows
    /// can be gone then, and their copies must go too.
    #[tokio::test]
    async fn a_batch_of_unknown_outcome_leaves_its_copies_to_the_background() {
        for (sent, again) in [(true, true), (false, false)] {
            let dir = files_dir();
            let files = user(&dir, LIMITS);
            lay(&files, 1, b"hello");
            let mut replies = batch_replies();
            let commit = replies.pop().unwrap();
            replies.push(Reply::blocked(commit.body, Arc::new(Notify::new())));
            let mut mock = Mock::new(replies).await;
            let mut params = batch(&files);
            if !sent {
                // Refused: nothing was stored, and nothing has to be done.
                params.revision = 7;
            }
            let call = apply(&mock.pool, params);
            let told = tokio::time::timeout(Duration::from_millis(300), call).await;
            assert_eq!(told.is_err(), sent);
            assert_eq!(will_be_tried_again(&files), again);
            mock.event("GET collection").await;
            mock.event("POST transaction/begin").await;
        }
    }

    #[tokio::test]
    async fn a_batch_is_applied_also_when_its_sweep_fails() {
        for usable in [true, false] {
            let dir = files_dir();
            let files = user(&dir, LIMITS);
            for n in [1, 2] {
                lay(&files, n, b"hello");
            }
            let mode = if usable { 0o700 } else { 0o755 };
            fs::set_permissions(files.home(), PermissionsExt::from_mode(mode)).unwrap();
            let mut replies = batch_replies();
            // The sweep: twice the choices and no row for the key, and the stamp.
            if usable {
                replies.extend([chosen(), page(vec![]), chosen(), page(vec![])]);
                replies.push(page(vec![Value::Null]));
            }
            let mut mock = Mock::new(replies).await;
            let reply = apply(&mock.pool, batch(&files)).await.unwrap();
            assert_eq!(reply["applied"]["gone"], 1);
            // Said only when it is so.
            let left = (!usable).then_some(Value::Bool(true));
            assert_eq!(reply.get("copies_left"), left.as_ref());
            assert_eq!(will_be_tried_again(&files), !usable);
            // Only the copy that the batch is about is looked at.
            let left = if usable {
                vec![key(2)]
            } else {
                vec![key(1), key(2)]
            };
            assert_eq!(names(&files), left);
            mock.event("GET collection").await;
            mock.event("POST transaction/begin").await;
            for _ in 0..5 {
                mock.event("POST cursor").await;
            }
            let cut = mock.event("POST cursor").await;
            assert_eq!(cut["bindVars"]["files"], json!([key(1)]));
            mock.event("PUT transaction/1").await;
            if usable {
                for _ in 0..2 {
                    sent(&mut mock).await;
                    let rows = sent(&mut mock).await;
                    assert_eq!(rows["bindVars"]["keys"], json!([key(1)]));
                }
                cleared(&mut mock).await;
            }
            nothing_more_was_sent(&mut mock);
        }
    }
}

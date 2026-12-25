//! The pass that counts the whole map into a stored summary (g11, s55).
//!
//! It reads the folders, the files and the readings once each, sums them in a
//! [`Tree`], and stores one row for each folder. The rows carry a number of their
//! own, and readers use the number that the head row names. So a summary becomes
//! current in one statement, and one that was not finished is never seen.
//!
//! Two passes are kept apart by a lease on the head row. If the pass is dropped,
//! because its caller or the daemon went away, nothing here gives the lease back.
//! It ends by itself after [`LEASE`], and the next pass removes the rows.

use std::time::Duration;

use serde_json::{Value, json};
use tokio::time::{Instant, sleep, timeout, timeout_at};
use tracing::{debug, warn};

use super::mark::{UNIQUE_VIOLATED, WRITE_CONFLICT};
use super::model::{Counts, number_aql};
use super::tree::Tree;
use super::{
    GROUPS, HEAD, LINKS, MAX_FOLDERS, PASS_DELETE_ROWS, PASS_READING_WINDOW, PASS_RESPONSE_ROWS,
    PASS_SECONDS, PASS_WINDOW, PASS_WRITE_ROWS, RESPONSE_BYTES, SERVER_BYTES, WATCHED,
};
use crate::db::crud::CollectionInfo;
use crate::db::query::{self, ExecutionTarget, FoldLimits};
use crate::db::{ArangoError, ArangoPool, crud};
use crate::home::rules::known_state;
use crate::home::{FILES, FOLDERS, ROOT_KEY};

/// How long a lease holds without being renewed.
const LEASE: Duration = Duration::from_secs(180);
/// The age at which the lease is renewed, before the next window or write. One
/// query takes 62 seconds at most, so a pass that runs renews in time.
const RENEW_AFTER: Duration = Duration::from_secs(30);
/// The time for giving the lease back. A pass that failed because the server is
/// slow must not hang on it a second time.
const GIVE_BACK_LIMIT: Duration = Duration::from_secs(5);
/// How often a statement is tried when another write got in its way, a mark on
/// the head row for example.
const TRIES: u32 = 5;
/// The wait between two of those tries.
const TRY_AGAIN_AFTER: Duration = Duration::from_millis(100);

pub(super) const READINGS: &str = "home_reading_edges";
pub(super) const DOCUMENTS: &str = "documents";
pub(super) const CODE_FILES: &str = "codebase_files";

/// The shape of a map key, as [`valid_key`](crate::home::rules::valid_key) has it.
pub(super) const KEY_SHAPE: &str = "^[0-9a-f]{32}$";
/// The characters that are read of a parent: one more than a key has, so that a
/// longer text stays a bad key.
pub(super) const PARENT_CHARS: usize = 33;
/// The characters that are read of a state or a route. The longest has eight.
const WORD_CHARS: usize = 16;

// The longest row of a window is that of a file. A character takes at most six
// bytes of JSON (`\u0001`), and 80 bytes hold the key, the size, the flag, the
// quotes and the commas.
const _: () = assert!(
    PASS_RESPONSE_ROWS as usize * (6 * (PARENT_CHARS + 2 * WORD_CHARS) + 80) < RESPONSE_BYTES
);

/// What became of a pass.
#[derive(Debug, Clone, PartialEq)]
pub enum PassOutcome {
    Published {
        revision: u64,
        stats: PassStats,
    },
    /// The map changed while it was read. Nothing was published.
    MapChanged,
    /// Another pass holds the lease, or took it over.
    Busy,
    /// The map has this many folders, more than [`MAX_FOLDERS`].
    TooManyFolders(u64),
}

/// What a published pass read and wrote.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PassStats {
    /// Folder rows with a map key, the home folder's own not among them.
    pub folders: u64,
    /// File rows with a map key.
    pub files: u64,
    /// Readings of those files.
    pub readings: u64,
    /// Rows that are in no count of the top, or that name something that is not
    /// there. Each is one of these:
    /// - a folder or a file whose key is no map key
    /// - a folder that does not lead to the home folder (see `tree.rs`)
    /// - a file, or the reading of a file, in a folder that is not in the map
    /// - a reading whose document or code file is not there
    /// - a reading whose file is not in the map
    pub unplaced: u64,
    pub rows_written: u64,
    pub elapsed: Duration,
}

/// The points at which a test can look at a pass, or stop it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stage {
    /// It holds the lease and its number.
    Claimed,
    /// Everything is read and summed, and nothing is written.
    Counted,
    /// Every row is written, and none is published.
    Written,
}

/// Count the map and publish the counts as the new summary.
pub async fn remake(pool: &ArangoPool) -> Result<PassOutcome, ArangoError> {
    // Only a hook that answers `false` gives no outcome.
    run(pool, LEASE, |_| async { true })
        .await?
        .ok_or_else(|| ArangoError::Request("a pass ended without an outcome".into()))
}

/// [`remake`] with another lease. `hook` runs after each stage, and `false` stops
/// the pass dead, as a killed daemon would.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub async fn remake_for_test<H, Fut>(
    pool: &ArangoPool,
    lease: Duration,
    hook: H,
) -> Result<Option<PassOutcome>, ArangoError>
where
    H: FnMut(Stage) -> Fut + Send,
    Fut: Future<Output = bool> + Send,
{
    run(pool, lease, hook).await
}

/// Why a pass ended before it published.
enum Stop {
    Error(ArangoError),
    /// The head row carries another pass, or none.
    Lost,
    MapChanged,
    /// The refusal is written and the lease given back.
    TooManyFolders(u64),
    /// A hook ended it.
    Dead,
}

impl From<ArangoError> for Stop {
    fn from(error: ArangoError) -> Self {
        Self::Error(error)
    }
}

async fn run<H, Fut>(
    pool: &ArangoPool,
    lease: Duration,
    hook: H,
) -> Result<Option<PassOutcome>, ArangoError>
where
    H: FnMut(Stage) -> Fut + Send,
    Fut: Future<Output = bool> + Send,
{
    let started = Instant::now();
    let end = started + Duration::from_secs(PASS_SECONDS);
    let mut pass = Pass {
        pool,
        id: format!("{:032x}", rand::random::<u128>()),
        lease,
        renewed: started,
        number: None,
    };
    let result = timeout_at(end, pass.publish(hook))
        .await
        .unwrap_or_else(|_| {
            Err(Stop::Error(ArangoError::Request(format!(
                "a pass over the home map takes at most {PASS_SECONDS} seconds, and this one was ended"
            ))))
        });
    let outcome = match result {
        Ok(published) => {
            // The summary is out, so nothing from here on is a failure of the pass.
            if let Some(number) = published.leftover {
                match timeout_at(end, forget(pool, number)).await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        warn!(%error, number, "an old summary stays until the next pass")
                    }
                    Err(_) => warn!(number, "no time to remove an old summary in this pass"),
                }
            }
            let stats = PassStats {
                elapsed: started.elapsed(),
                ..published.stats
            };
            debug!(revision = published.revision, ?stats, "a summary was made");
            PassOutcome::Published {
                revision: published.revision,
                stats,
            }
        }
        Err(Stop::MapChanged) => {
            pass.give_back().await;
            PassOutcome::MapChanged
        }
        Err(Stop::Lost) => {
            // Only rows of its own number. Without one it wrote nothing, and the
            // next number may be the one that the other pass writes under.
            if let Some(number) = pass.number {
                match timeout_at(end, remove_all(pool, number)).await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        warn!(%error, number, "the rows of a pass that lost its lease stay")
                    }
                    Err(_) => warn!(number, "no time to remove the rows of a lost pass"),
                }
            }
            PassOutcome::Busy
        }
        Err(Stop::TooManyFolders(folders)) => PassOutcome::TooManyFolders(folders),
        Err(Stop::Dead) => return Ok(None),
        Err(Stop::Error(error)) => {
            pass.give_back().await;
            return Err(error);
        }
    };
    Ok(Some(outcome))
}

struct Published {
    revision: u64,
    stats: PassStats,
    /// The summary that nothing reads any more.
    leftover: Option<u64>,
}

/// A pass that holds the lease, or is about to take it.
struct Pass<'a> {
    pool: &'a ArangoPool,
    /// What it writes into the head row to say that the lease is its own.
    id: String,
    lease: Duration,
    renewed: Instant,
    /// The number of its rows, once it is claimed.
    number: Option<u64>,
}

impl Pass<'_> {
    async fn publish<H, Fut>(&mut self, mut hook: H) -> Result<Published, Stop>
    where
        H: FnMut(Stage) -> Fut + Send,
        Fut: Future<Output = bool> + Send,
    {
        let number = self.claim().await?;
        if !hook(Stage::Claimed).await {
            return Err(Stop::Dead);
        }

        let held = watched(&collections(self.pool).await?);
        let before = State::read(self.pool, &held).await?;
        let Some(places) = places(before.folders()) else {
            let folders = before.folders();
            self.set_head(refuse(folders, &before)).await?;
            return Err(Stop::TooManyFolders(folders));
        };
        let mut counting = self.count(&held, places).await?;
        let (top, unplaced) = counting.tree.sum();
        if !hook(Stage::Counted).await {
            return Err(Stop::Dead);
        }

        // Mixed counts are never published. The mark is newer now, or will be, so
        // the summary that stands reads as old.
        if State::read(self.pool, &held).await?.revision != before.revision {
            return Err(Stop::MapChanged);
        }
        let rows_written = self.write(number, &top, &counting.tree).await?;
        if !hook(Stage::Written).await {
            return Err(Stop::Dead);
        }

        let outside = json!({
            DOCUMENTS: before.count(DOCUMENTS).saturating_sub(counting.documents),
            CODE_FILES: before.count(CODE_FILES).saturating_sub(counting.code_files),
        });
        let old = self
            .set_head(make_current(number, &before, &outside))
            .await?;
        Ok(Published {
            revision: number,
            leftover: old["leftover"].as_u64(),
            stats: PassStats {
                folders: counting.folders,
                files: counting.files,
                readings: counting.readings,
                unplaced: unplaced + counting.unplaced + counting.unread(&before),
                rows_written,
                elapsed: Duration::ZERO,
            },
        })
    }

    /// Take the lease, remove what no reader uses, and take the next number.
    async fn claim(&mut self) -> Result<u64, Stop> {
        change(self.pool, &make_head()).await?;
        // Another write to the head row at this moment counts as another pass, so
        // this one statement is not tried again.
        let (aql, bind) = take_lease(&self.id, self.lease);
        let taken = query::query_single(self.pool, &aql, Some(&bind), ExecutionTarget::Writer);
        let head = match taken.await {
            Ok(Some(head)) => head,
            Ok(None)
            | Err(ArangoError::Api {
                error_num: WRITE_CONFLICT,
                ..
            }) => return Err(Stop::Lost),
            Err(error) => return Err(error.into()),
        };
        self.renewed = Instant::now();

        let next = head["next"].as_u64().ok_or_else(|| {
            ArangoError::Request("the head row of the summary has no next number".into())
        })?;
        if let Some(leftover) = head["leftover"].as_u64() {
            self.clean(Numbered::Exactly(leftover)).await?;
        }
        // A database restored from a backup may hold rows that are newer than its
        // head row. They would mix with the rows of this pass.
        self.clean(Numbered::From(next)).await?;
        self.set_head(take_number(next)).await?;
        self.number = Some(next);
        Ok(next)
    }

    async fn clean(&mut self, which: Numbered) -> Result<(), Stop> {
        for collection in [GROUPS, LINKS] {
            loop {
                self.keep().await?;
                if !remove_some(self.pool, collection, which).await? {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Renew the lease when it is due. Called before each window and each write,
    /// so that a pass which lost it does not write under another one's eyes.
    async fn keep(&mut self) -> Result<(), Stop> {
        if self.renewed.elapsed() < RENEW_AFTER {
            return Ok(());
        }
        self.set_head(renew(self.lease)).await?;
        self.renewed = Instant::now();
        Ok(())
    }

    /// Change the head row while the lease is ours, or stop with [`Stop::Lost`].
    async fn set_head(&self, new: Fields) -> Result<Value, Stop> {
        change(self.pool, &set_own_head(&self.id, new))
            .await?
            .ok_or(Stop::Lost)
    }

    /// Let the next pass start at once. A failure is only logged: the lease ends
    /// by itself, and the caller gets the reason why the pass stopped.
    async fn give_back(&self) {
        let given = self.set_head(end_lease());
        match timeout(GIVE_BACK_LIMIT, given).await {
            // `Lost`: the pass never had the lease, or has it no longer.
            Ok(Ok(_) | Err(Stop::Lost)) => {}
            Ok(Err(Stop::Error(error))) => debug!(%error, "the lease of a pass was not given back"),
            _ => debug!("the lease of a pass was not given back in time"),
        }
    }

    /// Read the folders, the files and the readings into a tree with room for
    /// `places` folders.
    async fn count(&mut self, held: &[&str], places: usize) -> Result<Counting, Stop> {
        let mut counting = Counting::new(places);
        if held.contains(&FOLDERS) {
            loop {
                let query = folders_window(&counting.last);
                counting = self.window(query, counting, Counting::take_folder).await?;
                // The map gained folders after they were counted. The next pass
                // counts them again, and tells whether they are too many.
                if counting.full {
                    return Err(Stop::MapChanged);
                }
                if counting.window < PASS_WINDOW {
                    break;
                }
            }
        }
        counting.tree.seal();
        counting.last.clear();
        if held.contains(&FILES) {
            loop {
                let query = files_window(held, &counting.last);
                counting = self.window(query, counting, Counting::take_file).await?;
                let ended = counting.window < PASS_WINDOW;
                let read = std::mem::take(&mut counting.read);
                for files in read.chunks(PASS_READING_WINDOW as usize) {
                    // A file is read into one row, so more than 50,000 readings of
                    // 2,000 files are a damaged map. The pass ends with an error.
                    counting = self
                        .window(
                            readings_window(held, files),
                            counting,
                            Counting::take_reading,
                        )
                        .await?;
                }
                if ended {
                    break;
                }
            }
        }
        Ok(counting)
    }

    /// Run one query of at most [`PASS_WINDOW`] rows and give each to `take`.
    async fn window(
        &mut self,
        (aql, bind): Query,
        mut counting: Counting,
        take: fn(&mut Counting, Value) -> Result<(), ArangoError>,
    ) -> Result<Counting, Stop> {
        self.keep().await?;
        counting.window = 0;
        let limits = FoldLimits {
            batch_size: PASS_RESPONSE_ROWS,
            response_bytes: RESPONSE_BYTES,
            max_rows: PASS_WINDOW.into(),
            server_memory_bytes: SERVER_BYTES,
        };
        Ok(query::query_fold(self.pool, &aql, bind, limits, counting, take, ()).await?)
    }

    /// Store one row for the top and one for each folder of the tree.
    async fn write(&mut self, number: u64, top: &Counts, tree: &Tree) -> Result<u64, Stop> {
        let mut rows = std::iter::once((ROOT_KEY.to_owned(), top))
            .chain(tree.rows())
            .map(|(folder, counts)| summary_row(number, &folder, counts));
        let mut written = 0;
        loop {
            let batch: Vec<Value> = rows.by_ref().take(PASS_WRITE_ROWS).collect();
            if batch.is_empty() {
                return Ok(written);
            }
            self.keep().await?;
            crud::insert_documents(self.pool, GROUPS, &batch, true).await?;
            written += batch.len() as u64;
        }
    }
}

/// The room to make for this many folders, `None` when they are too many.
fn places(folders: u64) -> Option<usize> {
    usize::try_from(folders).ok().filter(|n| *n <= MAX_FOLDERS)
}

fn summary_row(number: u64, folder: &str, counts: &Counts) -> Value {
    json!({
        "_key": format!("{number}_{folder}"),
        "revision": number,
        "counts": counts.to_json(),
    })
}

// ---------------------------------------------------------------------------
// What is kept while the map is read
// ---------------------------------------------------------------------------

struct Counting {
    tree: Tree,
    /// More folders came than the tree has room for.
    full: bool,
    /// The rows of the window that is being read.
    window: u32,
    /// The last key of that window. The next one goes on after it.
    last: String,
    /// The files of that window that something was read from.
    read: Vec<u128>,
    folders: u64,
    files: u64,
    readings: u64,
    /// Files and readings that were read and are in no folder of the tree, and
    /// readings of what is not there.
    unplaced: u64,
    /// Rows of `documents` and of `codebase_files` that a mapped file was read into.
    documents: u64,
    code_files: u64,
}

impl Counting {
    fn new(places: usize) -> Self {
        Self {
            tree: Tree::with_capacity(places),
            full: false,
            window: 0,
            last: String::new(),
            read: Vec::new(),
            folders: 0,
            files: 0,
            readings: 0,
            unplaced: 0,
            documents: 0,
            code_files: 0,
        }
    }

    fn begin(&mut self, row: &Value) -> Result<(), ArangoError> {
        let key = row[0].as_str().ok_or_else(|| {
            ArangoError::Request("a row of the home map came without a key".into())
        })?;
        self.window += 1;
        self.last.clear();
        self.last.push_str(key);
        Ok(())
    }

    /// `[key, parent, present, closed]`
    fn take_folder(&mut self, row: Value) -> Result<(), ArangoError> {
        self.begin(&row)?;
        self.folders += 1;
        let parent = row[1].as_str().unwrap_or_default();
        let pushed = self
            .tree
            .push(&self.last, parent, row[2] == true, row[3] == true);
        self.full |= pushed.is_err();
        Ok(())
    }

    /// `[key, parent, size, state, route, read]`
    fn take_file(&mut self, row: Value) -> Result<(), ArangoError> {
        self.begin(&row)?;
        self.files += 1;
        let text = |at: usize| row[at].as_str().unwrap_or_default();
        let counts = file_counts(row[2].as_u64().unwrap_or(0), text(3), text(4));
        self.unplaced += u64::from(!self.tree.add(text(1), &counts));
        if row[5] == true {
            let key = u128::from_str_radix(&self.last, 16).map_err(|_| {
                ArangoError::Request("a file of the home map has no map key".into())
            })?;
            self.read.push(key);
        }
        Ok(())
    }

    /// `[parent of its file, document?, code file?, passages, symbols, figures]`
    fn take_reading(&mut self, row: Value) -> Result<(), ArangoError> {
        self.readings += 1;
        let (document, code_file) = (row[1] == true, row[2] == true);
        if !document && !code_file {
            self.unplaced += 1;
            return Ok(());
        }
        self.documents += u64::from(document);
        self.code_files += u64::from(code_file);
        let mut counts = Counts::default();
        counts.0[Counts::DOCUMENTS] = u64::from(document);
        counts.0[Counts::CODE_FILES] = u64::from(code_file);
        for (at, count) in [
            (3, Counts::PASSAGES),
            (4, Counts::SYMBOLS),
            (5, Counts::FIGURES),
        ] {
            counts.0[count] = row[at].as_u64().unwrap_or(0);
        }
        let parent = row[0].as_str().unwrap_or_default();
        self.unplaced += u64::from(!self.tree.add(parent, &counts));
        Ok(())
    }

    /// The rows that no window gave: folders and files whose key is no map key,
    /// and readings of no such file. They are the difference to the server's
    /// count, because no window can give them (see [`folders_window`]).
    fn unread(&self, state: &State) -> u64 {
        state.folders().saturating_sub(self.folders)
            + state.count(FILES).saturating_sub(self.files)
            + state.count(READINGS).saturating_sub(self.readings)
    }
}

/// One file by itself. A state nobody writes counts as the map reads it, and an
/// unknown route as unrouted, so that the states and the routes each add up to
/// the files.
fn file_counts(size: u64, state: &str, route: &str) -> Counts {
    let mut counts = Counts::default();
    counts.0[Counts::FILES] = 1;
    counts.0[Counts::BYTES] = size;
    let state = match known_state(state) {
        "mapped" => Counts::MAPPED,
        "current" => Counts::CURRENT,
        "gone" => Counts::GONE,
        _ => Counts::DRIFTED,
    };
    let route = match route {
        "code" => Counts::CODE,
        "document" => Counts::DOCUMENT,
        _ => Counts::UNROUTED,
    };
    counts.0[state] = 1;
    counts.0[route] = 1;
    counts
}

/// What a summary is made from, at one moment.
struct State {
    mark: u64,
    /// The revision of the map, 0 before its first batch.
    revision: u64,
    /// Whether the home folder has its own row, which is counted with the folders.
    root: bool,
    /// The number of rows of each of [`WATCHED`], as the server counts them.
    rows: Value,
}

impl State {
    async fn read(pool: &ArangoPool, held: &[&str]) -> Result<Self, ArangoError> {
        let limits = FoldLimits {
            batch_size: 1,
            response_bytes: RESPONSE_BYTES,
            max_rows: 1,
            server_memory_bytes: SERVER_BYTES,
        };
        let keep = |found: &mut Value, value| {
            *found = value;
            Ok(())
        };
        let (aql, bind) = state_query(held);
        let mut found = query::query_fold(pool, &aql, bind, limits, Value::Null, keep, ()).await?;
        Ok(Self {
            mark: found["mark"].as_u64().unwrap_or(0),
            revision: found["revision"].as_u64().unwrap_or(0),
            root: found["root"].as_u64().unwrap_or(0) > 0,
            rows: found["rows"].take(),
        })
    }

    fn count(&self, collection: &str) -> u64 {
        self.rows[collection].as_u64().unwrap_or(0)
    }

    /// The folders without the home folder's own row.
    fn folders(&self) -> u64 {
        self.count(FOLDERS).saturating_sub(self.root.into())
    }
}

/// The collections of this database, ArangoDB's own not among them.
pub(super) async fn collections(pool: &ArangoPool) -> Result<Vec<CollectionInfo>, ArangoError> {
    let limited = pool.reader().clone().with_response_limit(RESPONSE_BYTES)?;
    let limited = ArangoPool::new(limited.clone(), limited);
    crud::list_collections(&limited, true).await
}

/// Those of [`WATCHED`] that are there. A query that names a missing collection
/// fails whole, so each query of a summary is made for the ones that are held.
pub(super) fn watched(there: &[CollectionInfo]) -> Vec<&'static str> {
    WATCHED
        .into_iter()
        .filter(|name| there.iter().any(|c| c.name == *name))
        .collect()
}

// ---------------------------------------------------------------------------
// The statements
// ---------------------------------------------------------------------------

/// A statement and its bind variables. The server refuses one that is declared
/// and not used, and one that is used and not declared.
pub(super) type Query = (String, Value);

fn millis(time: Duration) -> u64 {
    time.as_millis() as u64
}

/// Which rows of a summary: those of one number, or of that number and higher.
#[derive(Debug, Clone, Copy)]
enum Numbered {
    Exactly(u64),
    From(u64),
}

/// The number is always given. A null would match the head row, which has no
/// `revision`.
fn remove_query(collection: &str, which: Numbered) -> Query {
    let (test, number) = match which {
        Numbered::Exactly(number) => ("==", number),
        Numbered::From(number) => (">=", number),
    };
    (
        format!(
            "LET removed = (FOR d IN @@rows FILTER d.revision {test} @number LIMIT @most \
               REMOVE d IN @@rows RETURN 1) \
             RETURN LENGTH(removed)"
        ),
        json!({"@rows": collection, "number": number, "most": PASS_DELETE_ROWS}),
    )
}

/// Remove one batch. Returns whether there may be another.
async fn remove_some(
    pool: &ArangoPool,
    collection: &str,
    which: Numbered,
) -> Result<bool, ArangoError> {
    let removed = change(pool, &remove_query(collection, which)).await?;
    Ok(removed.and_then(|n| n.as_u64()) == Some(PASS_DELETE_ROWS.into()))
}

/// Remove every row of one summary, without a lease.
async fn remove_all(pool: &ArangoPool, number: u64) -> Result<(), ArangoError> {
    for collection in [GROUPS, LINKS] {
        while remove_some(pool, collection, Numbered::Exactly(number)).await? {}
    }
    Ok(())
}

/// Remove a summary that nothing reads, and its number from the head row.
async fn forget(pool: &ArangoPool, number: u64) -> Result<(), ArangoError> {
    remove_all(pool, number).await?;
    change(pool, &clear_leftover(number)).await?;
    Ok(())
}

fn clear_leftover(number: u64) -> Query {
    (
        format!(
            "FOR h IN {GROUPS} FILTER h._key == \"{HEAD}\" FILTER h.leftover == @number \
             UPDATE h WITH {{leftover: null}} IN {GROUPS}"
        ),
        json!({"number": number}),
    )
}

/// Make the head row when no map write has made it. A row that is there stays.
fn make_head() -> Query {
    (
        format!(
            "INSERT {{_key: \"{HEAD}\", mark: 0, next: 1}} INTO {GROUPS} \
             OPTIONS {{overwriteMode: \"ignore\"}}"
        ),
        json!({}),
    )
}

/// The server's clock decides, so two hosts with different clocks agree.
fn take_lease(id: &str, lease: Duration) -> Query {
    (
        format!(
            "FOR h IN {GROUPS} FILTER h._key == \"{HEAD}\" \
             FILTER h.pass == null OR h.pass.until < DATE_NOW() \
             UPDATE h WITH {{pass: {{id: @id, until: DATE_NOW() + @lease}}}} IN {GROUPS} \
             RETURN KEEP(NEW, \"next\", \"leftover\")"
        ),
        json!({"id": id, "lease": millis(lease)}),
    )
}

/// What a pass sets on the head row, and the bind variables for it. `@id` is added
/// by [`set_own_head`].
type Fields = (&'static str, Value);

fn renew(lease: Duration) -> Fields {
    (
        "{pass: {id: @id, until: DATE_NOW() + @lease}}",
        json!({"lease": millis(lease)}),
    )
}

fn end_lease() -> Fields {
    ("{pass: null}", json!({}))
}

/// Until the summary is published its number is the leftover one, so that the
/// next pass removes its rows if this one does not get there.
fn take_number(number: u64) -> Fields {
    (
        "{leftover: @number, next: @after}",
        json!({"number": number, "after": number + 1}),
    )
}

fn refuse(folders: u64, state: &State) -> Fields {
    (
        "{pass: null, refused: {folders: @folders, mark: @mark, map_revision: @map_revision}}",
        json!({"folders": folders, "mark": state.mark, "map_revision": state.revision}),
    )
}

/// The one moment at which readers change over. They may still be reading the
/// summary before, so that one stays, and the one before it goes.
fn make_current(number: u64, state: &State, outside: &Value) -> Fields {
    (
        "{current: @number, previous: h.current, leftover: h.previous, \
          pass: null, refused: null, made_mark: @mark, map_revision: @map_revision, \
          rows: @rows, outside: @outside, computed_at: DATE_ISO8601(DATE_NOW())}",
        json!({
            "number": number, "mark": state.mark, "map_revision": state.revision,
            "rows": state.rows, "outside": outside,
        }),
    )
}

/// Every change of the head row by a pass that holds the lease. No row comes back
/// when the lease is not its own.
fn set_own_head(id: &str, (set, mut bind): Fields) -> Query {
    bind["id"] = json!(id);
    (
        // Without `mergeObjects: false` a field of the old `rows`, `outside` or
        // `refused` would stay beside the new ones.
        format!(
            "FOR h IN {GROUPS} FILTER h._key == \"{HEAD}\" FILTER h.pass.id == @id \
             UPDATE h WITH {set} IN {GROUPS} OPTIONS {{mergeObjects: false}} \
             RETURN {{leftover: NEW.leftover}}"
        ),
        bind,
    )
}

/// Run a statement that writes, again when another write got in its way. The
/// server did nothing in that case, so a second try cannot do it twice.
async fn change(pool: &ArangoPool, (aql, bind): &Query) -> Result<Option<Value>, ArangoError> {
    let mut tries = 1;
    loop {
        match query::query_single(pool, aql, Some(bind), ExecutionTarget::Writer).await {
            Err(ArangoError::Api {
                error_num: WRITE_CONFLICT | UNIQUE_VIOLATED,
                ..
            }) if tries < TRIES => {
                tries += 1;
                sleep(TRY_AGAIN_AFTER).await;
            }
            result => return result,
        }
    }
}

/// The map's revision as a number, null before its first batch.
pub(super) fn revision_number() -> String {
    format!(
        "FIRST(FOR r IN {FOLDERS} FILTER r._key == \"{ROOT_KEY}\" RETURN {})",
        number_aql("r.revision")
    )
}

/// The map's revision, whether it has a home folder, and the number of rows of
/// each of [`WATCHED`], as fields of an object. A pass stores them and a reader
/// compares them, so both ask in these words. A collection that is missing is 0.
pub(super) fn state_fields(held: &[&str]) -> String {
    let rows = WATCHED.map(|name| {
        if held.contains(&name) {
            format!("{name}: LENGTH({name})")
        } else {
            format!("{name}: 0")
        }
    });
    let (revision, root) = if held.contains(&FOLDERS) {
        (
            revision_number(),
            format!("LENGTH(FOR r IN {FOLDERS} FILTER r._key == \"{ROOT_KEY}\" RETURN 1)"),
        )
    } else {
        ("0".into(), "0".into())
    };
    format!(
        "revision: {revision}, root: {root}, rows: {{{}}}",
        rows.join(", ")
    )
}

fn state_query(held: &[&str]) -> Query {
    let fields = state_fields(held);
    // A damaged mark must not stop the pass that mends the head row.
    let mark = number_aql("h.mark");
    (
        format!(
            "RETURN {{{fields}, \
               mark: FIRST(FOR h IN {GROUPS} FILTER h._key == \"{HEAD}\" RETURN {mark})}}"
        ),
        json!({}),
    )
}

/// The rows of one window over a collection of the map, by key.
///
/// It gives only rows whose key is a map key, so `root` is left out here. That is
/// also what makes the next window start in the right place. The server may order
/// keys by their bytes, from its index, and compare them as text, by language
/// rules, and the two differ for keys with capitals or marks. For keys of 32
/// characters of `0-9a-f` they agree. A row with another key is found by
/// [`Counting::unread`].
///
/// Each text is cut, so that a damaged row cannot fill a response and stop every
/// summary.
fn window_aql(collection: &str, values: &str) -> String {
    format!(
        "FOR d IN {collection} FILTER d._key > @after FILTER REGEX_TEST(d._key, @shape) \
         SORT d._key LIMIT @most RETURN [d._key, LEFT(d.parent, {PARENT_CHARS}), {values}]"
    )
}

fn window_bind(after: &str) -> Value {
    json!({"after": after, "shape": KEY_SHAPE, "most": PASS_WINDOW})
}

pub(super) fn folders_window(after: &str) -> Query {
    let values = "d.present == true, d.closed != null";
    (window_aql(FOLDERS, values), window_bind(after))
}

/// The files, each with whether something was read from it.
pub(super) fn files_window(held: &[&str], after: &str) -> Query {
    let read = if held.contains(&READINGS) {
        format!(
            "LENGTH(FOR e IN {READINGS} FILTER e._from == CONCAT(\"{FILES}/\", d._key) \
             LIMIT 1 RETURN 1) > 0"
        )
    } else {
        "false".into()
    };
    let values = format!(
        "IS_NUMBER(d.size) ? d.size : 0, LEFT(d.state, {WORD_CHARS}), \
         LEFT(d.route, {WORD_CHARS}), {read}"
    );
    (window_aql(FILES, &values), window_bind(after))
}

/// What the document or code file with the id `id` holds: statements that set `d`
/// and `c`, and then the values `document?, code file?, passages, symbols, figures`.
///
/// `d` and `c` are null when no such row is there. The test for null keeps a
/// passage without an owner out of the counts.
pub(super) fn reading_aql(held: &[&str], id: &str) -> (String, String) {
    let target = |collection: &str| {
        if held.contains(&collection) {
            format!("FIRST(FOR t IN {collection} FILTER t._id == {id} RETURN t._key)")
        } else {
            "null".into()
        }
    };
    let inside = |collection: &str, field: &str, owner: &str| {
        if held.contains(&collection) {
            format!(
                "LENGTH(FOR r IN {collection} FILTER {owner} != null \
                 FILTER r.{field} == {owner} RETURN 1)"
            )
        } else {
            "0".into()
        }
    };
    (
        format!(
            "LET d = {} LET c = {}",
            target(DOCUMENTS),
            target(CODE_FILES)
        ),
        format!(
            "d != null, c != null, {passages} + {code_passages}, {symbols}, {figures}",
            passages = inside("chunks", "parent_key", "d"),
            code_passages = inside("codebase_chunks", "file_key", "c"),
            symbols = inside("codebase_symbols", "file_key", "c"),
            figures = inside("figures", "parent_key", "d"),
        ),
    )
}

/// The readings of these files, and what each document or code file holds.
///
/// They are found by their file and not by their own keys, which may be anything:
/// then no order of those keys can make a window skip or repeat one.
pub(super) fn readings_window(held: &[&str], files: &[u128]) -> Query {
    let (targets, holds) = reading_aql(held, "e._to");
    let aql = format!(
        "FOR k IN @files \
           LET parent = FIRST(FOR f IN {FILES} FILTER f._key == k RETURN LEFT(f.parent, {PARENT_CHARS})) \
           FOR e IN {READINGS} FILTER e._from == CONCAT(\"{FILES}/\", k) \
             {targets} RETURN [parent, {holds}]"
    );
    let files: Vec<String> = files.iter().map(|key| format!("{key:032x}")).collect();
    (aql, json!({"files": files}))
}

/// ArangoDB refuses a statement that declares a bind variable without using it
/// (error 1552), and one that uses it without declaring it (error 1551).
#[cfg(test)]
pub(super) fn assert_binds((aql, bind): &Query) {
    use std::collections::BTreeSet;

    let name = regex::Regex::new(r"@(@?[a-z0-9_]+)").unwrap();
    let used: BTreeSet<&str> = name
        .captures_iter(aql)
        .map(|found| found.get(1).unwrap().as_str())
        .collect();
    let declared: BTreeSet<&str> = bind
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(used, declared, "{aql}");
}

#[cfg(test)]
mod tests {
    use super::super::PASS_ROW_BYTES;
    use super::*;

    fn key(n: u32) -> String {
        format!("{n:032x}")
    }

    /// Every statement of a pass, for a database that holds `held`.
    fn statements(held: &[&str]) -> Vec<Query> {
        let state = State {
            mark: 1,
            revision: 1,
            root: true,
            rows: json!({}),
        };
        vec![
            make_head(),
            take_lease("a", LEASE),
            set_own_head("a", renew(LEASE)),
            set_own_head("a", end_lease()),
            set_own_head("a", take_number(1)),
            set_own_head("a", refuse(1, &state)),
            set_own_head("a", make_current(1, &state, &json!({}))),
            remove_query(GROUPS, Numbered::Exactly(1)),
            remove_query(LINKS, Numbered::From(1)),
            clear_leftover(1),
            state_query(held),
            folders_window(""),
            files_window(held, ""),
            readings_window(held, &[1, 2]),
        ]
    }

    #[test]
    fn every_statement_uses_what_it_declares_and_declares_what_it_uses() {
        for held in [&WATCHED[..], &[]] {
            statements(held).iter().for_each(assert_binds);
        }
    }

    #[test]
    fn no_statement_names_a_collection_that_is_not_held() {
        let (state, _) = state_query(&[]);
        assert!(!state.contains(" IN home_folders"), "{state}");
        assert!(!state.contains("LENGTH(home_"), "{state}");
        for (aql, _) in [files_window(&[FILES], ""), readings_window(&[FILES], &[1])] {
            for missing in ["documents", "codebase_", "chunks", "figures"] {
                assert!(!aql.contains(missing), "{aql}");
            }
        }
        assert!(!files_window(&[FILES], "").0.contains(READINGS));
    }

    #[test]
    fn a_file_counts_in_one_state_and_one_route() {
        use Counts as C;
        for (state, route, at) in [
            ("mapped", "unrouted", [C::MAPPED, C::UNROUTED]),
            ("current", "document", [C::CURRENT, C::DOCUMENT]),
            ("drifted", "code", [C::DRIFTED, C::CODE]),
            ("gone", "document", [C::GONE, C::DOCUMENT]),
            // Values that nobody writes.
            ("", "", [C::DRIFTED, C::UNROUTED]),
        ] {
            let mut expected = Counts::default();
            expected.0[C::FILES] = 1;
            expected.0[C::BYTES] = 7;
            for at in at {
                expected.0[at] = 1;
            }
            assert_eq!(file_counts(7, state, route), expected, "{state} {route}");
        }
    }

    #[test]
    fn the_home_folder_does_not_count_toward_the_most_folders() {
        let state = |rows: u64, root| State {
            mark: 0,
            revision: 0,
            root,
            rows: json!({FOLDERS: rows}),
        };
        let most = MAX_FOLDERS as u64;
        assert_eq!(places(state(most + 1, true).folders()), Some(MAX_FOLDERS));
        assert_eq!(places(state(most + 2, true).folders()), None);
        assert_eq!(places(state(most + 1, false).folders()), None);
        assert_eq!(places(state(0, false).folders()), Some(0));
    }

    #[test]
    fn a_folder_that_came_after_the_count_is_noticed() {
        let mut counting = Counting::new(1);
        counting
            .take_folder(json!([key(1), "root", true, false]))
            .unwrap();
        assert!(!counting.full);
        counting
            .take_folder(json!([key(2), "root", true, false]))
            .unwrap();
        assert!(counting.full);
        assert_eq!((counting.window, counting.last), (2, key(2)));
    }

    #[test]
    fn what_has_no_place_is_counted_as_unplaced() {
        let mut counting = Counting::new(1);
        counting
            .take_folder(json!([key(1), "root", true, false]))
            .unwrap();
        counting.tree.seal();
        for (n, parent, read) in [(10, key(1), true), (11, key(9), true), (12, key(1), false)] {
            counting
                .take_file(json!([key(n), parent, 5, "current", "document", read]))
                .unwrap();
        }
        assert_eq!(counting.read, [10, 11]);
        for row in [
            // Good, no such document, and a file in a folder that is not there.
            json!([key(1), true, false, 3, 0, 1]),
            json!([key(1), false, false, 0, 0, 0]),
            json!([key(9), false, true, 2, 4, 0]),
        ] {
            counting.take_reading(row).unwrap();
        }
        // The file in folder 9 and two of the readings.
        assert_eq!(counting.unplaced, 3);
        assert_eq!((counting.documents, counting.code_files), (1, 1));

        // The server counted two folders, four files and six readings.
        let state = State {
            mark: 0,
            revision: 0,
            root: true,
            rows: json!({FOLDERS: 3, FILES: 4, READINGS: 6}),
        };
        assert_eq!(counting.unread(&state), 1 + 1 + 3);

        let (top, unplaced) = counting.tree.sum();
        assert_eq!(unplaced, 0);
        assert_eq!(top.0, [1, 2, 10, 0, 0, 2, 0, 0, 0, 2, 0, 1, 0, 3, 0, 1]);
    }

    #[test]
    fn a_row_without_a_key_is_an_error() {
        let mut counting = Counting::new(1);
        assert!(
            counting
                .take_folder(json!([null, "root", true, false]))
                .is_err()
        );
        assert!(counting.take_file(json!({})).is_err());
    }

    #[test]
    fn the_longest_row_that_is_written_fits_its_limit() {
        let row = summary_row(u64::MAX, &key(1), &Counts([u64::MAX; 16]));
        assert!(row.to_string().len() <= PASS_ROW_BYTES, "{row}");
    }
}

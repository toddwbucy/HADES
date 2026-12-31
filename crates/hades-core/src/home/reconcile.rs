//! Bringing the rows of a user's map and the kept copies in step again (g13 step 2).
//!
//! `home::put` and `home::apply` keep the two in step while nothing goes wrong. A
//! daemon that stops between a commit and the removal of a copy, a folder that was
//! changed, a disk that was lost and a database that was restored leave them apart:
//! a copy that no row wants stays, or a row names a copy that is not there.
//!
//! So each user's rows are compared with that user's folder after every start, and
//! again after a removal that failed. It runs in the background and holds up neither
//! the start nor a call for longer than one group of a sweep.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::runtime::Handle;
use tokio::sync::Semaphore;

use super::files::UserFiles;
use super::links::{Leaving, TakenOut, Tried, take_out};
use super::put::{clear_lost_stamps, sweep_within};
use super::{COLLECTION_NOT_FOUND, revision};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// The waits before each new try. When they are used up, the next start of the
/// daemon tries again, and so does the next removal that fails.
const WAITS: &[Duration] = &[
    Duration::from_secs(30),
    Duration::from_secs(2 * 60),
    Duration::from_secs(10 * 60),
    Duration::from_secs(60 * 60),
    Duration::from_secs(6 * 60 * 60),
];
/// The time that one try has. A full folder of 250,000 copies is 125 groups.
const TRY_TIME: Duration = Duration::from_secs(15 * 60);
/// One try runs at a time, whatever the number of users, so that a start costs the
/// memory of one sweep and the database gets the queries of one.
static TRIES: Semaphore = Semaphore::const_new(1);
/// The folders for which a task runs, each with whether it was asked for again
/// since that task began its last try. So one user has one task at most.
static TASKS: Mutex<BTreeMap<PathBuf, bool>> = Mutex::new(BTreeMap::new());

fn tasks() -> MutexGuard<'static, BTreeMap<PathBuf, bool>> {
    // Each use is one insert or one remove, so a panic leaves nothing half done.
    TASKS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Compare the rows of `pool`'s database with the copies in `files`, now and in the
/// background, with a few more tries when that fails. For the start of the daemon.
///
/// Outside a runtime it does nothing.
pub fn reconcile_in_background(pool: ArangoPool, files: UserFiles) {
    spawn(pool, files, true, WAITS);
}

/// Starts [`reconcile_in_background`] with a first wait when it is dropped, unless
/// it was not needed. A call that is cut off drops it too.
pub(super) struct ReconcileLater(Option<(ArangoPool, UserFiles)>);

impl ReconcileLater {
    pub fn new(pool: &ArangoPool, files: &UserFiles) -> Self {
        Self(Some((pool.clone(), files.clone())))
    }

    pub fn not_needed(mut self) {
        self.0 = None;
    }
}

impl Drop for ReconcileLater {
    fn drop(&mut self) {
        if let Some((pool, files)) = self.0.take() {
            spawn(pool, files, false, WAITS);
        }
    }
}

fn spawn(pool: ArangoPool, files: UserFiles, at_once: bool, waits: &'static [Duration]) {
    let Ok(runtime) = Handle::try_current() else {
        return;
    };
    let folder = files.home();
    {
        let mut tasks = tasks();
        if let Some(again) = tasks.get_mut(&folder) {
            *again = true;
            return;
        }
        tasks.insert(folder.clone(), false);
    }
    runtime.spawn(async move {
        let entry = Entry(folder);
        tries(&pool, &files, &entry, at_once, waits).await;
    });
}

/// The folder of a running task in [`TASKS`]. Only that task has one.
struct Entry(PathBuf);

impl Entry {
    /// What is asked for from here on may be missed by the try that begins.
    fn begins(&self) {
        tasks().insert(self.0.clone(), false);
    }

    /// End the task, unless it was asked for again. In one step, so that whoever
    /// asks either is seen here or starts a task.
    fn ends(&self) -> bool {
        let mut tasks = tasks();
        let again = tasks.get(&self.0) == Some(&true);
        if !again {
            tasks.remove(&self.0);
        }
        !again
    }

    fn gives_up(&self) {
        tasks().remove(&self.0);
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        // At its end the task has removed it, and it can be another task's by now.
        if std::thread::panicking() {
            self.gives_up();
        }
    }
}

async fn tries(
    pool: &ArangoPool,
    files: &UserFiles,
    entry: &Entry,
    at_once: bool,
    waits: &'static [Duration],
) {
    let mut left = waits.iter();
    let mut wait = if at_once { None } else { left.next() };
    loop {
        if let Some(wait) = wait {
            tokio::time::sleep(*wait).await;
        }
        let why = {
            // Nothing closes it.
            let _one = TRIES.acquire().await;
            entry.begins();
            match tokio::time::timeout(TRY_TIME, reconcile(pool, files)).await {
                Ok(Ok(())) => None,
                Ok(Err(error)) => Some(error.to_string()),
                Err(_) => Some("it took too long".into()),
            }
        };
        let Some(why) = why else {
            if entry.ends() {
                return;
            }
            left = waits.iter();
            wait = left.next();
            continue;
        };
        wait = left.next();
        if wait.is_none() {
            entry.gives_up();
            tracing::warn!(
                %why,
                "a user's kept copies could not be compared with the home map, and this was the \
                 last try before the next start of the daemon"
            );
            return;
        }
        tracing::warn!(
            %why,
            "a user's kept copies could not be compared with the home map yet. It is tried again"
        );
    }
}

/// One comparison: remove the copies that no choice covers, take the stamps off the
/// rows whose copy is not there, and remove the readings that the user's settings took
/// back and those that a cut off read left of a gone file (g13 step 3).
///
/// A database without a map, or with one that was never written, is in doubt: it can
/// be one that is only being restored. Then nothing is done. The same holds for all
/// that cannot be read, on either side.
///
/// The log says how many, and never which.
pub async fn reconcile(pool: &ArangoPool, files: &UserFiles) -> Result<(), HandlerError> {
    match revision(pool).await {
        Ok(0) => return Ok(()),
        Err(HandlerError::Query {
            source:
                ArangoError::Api {
                    error_num: COLLECTION_NOT_FOUND,
                    ..
                },
            ..
        }) => return Ok(()),
        read => read?,
    };
    let swept = sweep_within(pool, files, None, None).await;
    if let Ok(swept) = &swept
        && swept.removed > 0
    {
        tracing::info!(swept.removed, "removed kept copies that no choice covers");
    }
    // Also when the sweep failed: a stored choice that breaks the rules would stop
    // it every time, and the stamps do not depend on the choices.
    let mut cleared = 0;
    let stamps = clear_lost_stamps(pool, files, &mut cleared).await;
    if cleared > 0 {
        tracing::warn!(
            cleared,
            "files were marked as kept, and their copies are not in the folder of the users' \
             files. The next upload sends them again. Is the disk of that folder mounted?"
        );
    }
    // What the user's settings took back, and could not be removed at once.
    let mut out = TakenOut::default();
    let mut tried = Tried::default();
    let all = Leaving::AllMarked;
    let taken = take_out(pool, Some(files), None, all, None, &mut out, &mut tried).await;
    if out.readings > 0 {
        tracing::info!(
            out.readings,
            out.links_cut,
            "removed readings of files that were made private or closed"
        );
    }
    // And what a first read had stored when it was cut off, of a file that was deleted
    // then. The map has no name for it any more, so nobody could be asked about it.
    let mut lost = TakenOut::default();
    let unrecorded = take_out(
        pool,
        Some(files),
        None,
        Leaving::Unrecorded,
        None,
        &mut lost,
        &mut tried,
    )
    .await;
    if lost.readings > 0 {
        tracing::info!(
            lost.readings,
            lost.links_cut,
            "removed what cut off reads had stored of files that are gone"
        );
    }
    swept?;
    stamps?;
    taken?;
    unrecorded?;
    if out.names_left || lost.names_left {
        Err(HandlerError::Conflict(
            "the names of files that are out are still in rows that others wrote".into(),
        ))
    } else if out.finished && lost.finished {
        Ok(())
    } else {
        Err(HandlerError::Conflict(
            "a read of this user runs, and can still store what is to go".into(),
        ))
    }
}

/// Whether a task runs for this folder.
#[cfg(test)]
pub(super) fn will_be_tried_again(files: &UserFiles) -> bool {
    tasks().contains_key(&files.home())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use tempfile::TempDir;

    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::keys::hex_digest;
    use crate::home::files::{FileLimits, MapKey};

    const T1: &str = "2026-12-24T10:11:12.123456789Z";
    const LIMITS: FileLimits = FileLimits {
        max_file: 1_000,
        max_user: 1 << 20,
        reserve: 0,
    };
    const SOON: &[Duration] = &[Duration::from_millis(20); 2];

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    fn files_dir() -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), PermissionsExt::from_mode(0o700)).unwrap();
        dir
    }

    /// The folder that belongs to the database of the mock.
    fn user(dir: &TempDir) -> UserFiles {
        UserFiles::for_database(dir.path(), "fixture", LIMITS).unwrap()
    }

    fn lay(files: &UserFiles, n: usize, bytes: &[u8]) {
        let hash = hex_digest(&Sha256::digest(bytes));
        let home = files.open().unwrap();
        let key = MapKey::parse(&key(n)).unwrap();
        home.write_part(&key, 0, bytes, bytes.len() as u64, &hash)
            .unwrap();
    }

    fn holds(files: &UserFiles, n: usize) -> bool {
        files.home().join(key(n)).exists()
    }

    fn page(rows: Vec<Value>) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }

    fn fails(status: u16, number: u32) -> Reply {
        let body = json!({"error": true, "code": status, "errorNum": number,
                          "errorMessage": "no"});
        Reply {
            status,
            body,
            gate: None,
        }
    }

    fn at_revision(revision: u64) -> Reply {
        page(vec![json!(revision)])
    }

    /// Everything in the home folder is chosen.
    fn chosen() -> Reply {
        page(vec![
            json!({"key": "root-include", "node": "root", "rule": "include", "patterns": []}),
        ])
    }

    /// The row of a file as the sweep reads it.
    fn row(n: usize) -> Value {
        json!({
            "_key": key(n), "_rev": "_read", "parent": "root", "name": "a.md", "ext": "md",
            "route": "document", "link": false, "size": 5, "mtime": T1, "present": true,
            "content_hash": null, "hashed_size": 5, "hashed_mtime": T1, "kept_at": T1,
        })
    }

    /// The row of a file as the second half reads it.
    fn stamped(n: usize, size: u64) -> Value {
        json!({"key": key(n), "rev": format!("_r{n}"), "size": size})
    }

    async fn queries(mock: &mut Mock, count: usize) -> Vec<Value> {
        let mut sent = Vec::new();
        for _ in 0..count {
            sent.push(mock.event("POST cursor").await);
        }
        assert!(mock.events.try_recv().is_err(), "one more query was sent");
        sent
    }

    /// Wait until no task runs for the folder.
    async fn ended(files: &UserFiles) {
        let ended = async {
            while will_be_tried_again(files) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), ended)
            .await
            .expect("the task goes on");
    }

    #[tokio::test]
    async fn a_copy_without_a_row_goes_and_a_stamp_without_its_copy_is_cleared() {
        let dir = files_dir();
        let files = user(&dir);
        lay(&files, 1, b"hello");
        lay(&files, 2, b"hello");
        // Its row names a copy of another size.
        lay(&files, 3, b"longer");
        let mut mock = Mock::new(vec![
            at_revision(4),
            chosen(),
            page(vec![row(1), row(3)]),
            chosen(),
            page(vec![]),
            page(vec![Value::Null]),
            page(vec![stamped(1, 5), stamped(3, 5), stamped(4, 5)]),
            page(vec![json!(2)]),
            page(vec![]),
            page(vec![]),
        ])
        .await;
        reconcile(&mock.pool, &files).await.unwrap();
        assert!(holds(&files, 1) && !holds(&files, 2) && holds(&files, 3));
        let sent = queries(&mut mock, 10).await;
        assert_eq!(sent[5]["bindVars"]["keys"], json!([key(2)]));
        assert_eq!(sent[6]["bindVars"], json!({"after": ""}));
        // Only the rows whose copy is not there, and only as they were read.
        assert_eq!(
            sent[7]["bindVars"],
            json!({"keys": [key(3), key(4)], "revs": {key(3): "_r3", key(4): "_r4"}})
        );
        let aql = sent[7]["query"].as_str().unwrap();
        assert!(aql.contains("d._rev == @revs[d._key]"), "{aql}");
        assert!(aql.contains("UPDATE d WITH { kept_at: null }"), "{aql}");
        assert!(aql.contains("keepNull: false"), "{aql}");
    }

    /// As after a removal that ran out of time: a file is gone, and all there is of
    /// it is an upload that began a moment ago.
    #[tokio::test]
    async fn a_fresh_unfinished_upload_goes_when_no_choice_covers_its_file() {
        let dir = files_dir();
        let files = user(&dir);
        let home = files.open().unwrap();
        for n in [1, 2] {
            let key = MapKey::parse(&key(n)).unwrap();
            home.write_part(&key, 0, b"he", 5, &"a".repeat(64)).unwrap();
        }
        drop(home);
        let mut mock = Mock::new(vec![
            at_revision(4),
            chosen(),
            page(vec![row(1)]),
            chosen(),
            page(vec![]),
            page(vec![Value::Null]),
            page(vec![]),
            // What was read of files that are gone: nothing.
            page(vec![]),
            page(vec![]),
        ])
        .await;
        reconcile(&mock.pool, &files).await.unwrap();
        let part = |n| files.home().join(format!("{}.part", key(n))).exists();
        assert!(part(1), "an upload under way was cut off");
        assert!(!part(2));
        let sent = queries(&mut mock, 9).await;
        assert_eq!(sent[5]["bindVars"]["keys"], json!([key(2)]));
    }

    /// The setting names another folder now, and the user has none in it.
    #[tokio::test]
    async fn a_folder_that_is_not_there_holds_no_copy_and_is_not_made() {
        let dir = files_dir();
        let files = user(&dir);
        let mut mock = Mock::new(vec![
            at_revision(4),
            page(vec![stamped(1, 5)]),
            page(vec![json!(1)]),
            page(vec![]),
            page(vec![]),
        ])
        .await;
        reconcile(&mock.pool, &files).await.unwrap();
        let sent = queries(&mut mock, 5).await;
        assert_eq!(sent[2]["bindVars"]["keys"], json!([key(1)]));
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn doubt_removes_nothing_and_clears_nothing() {
        // The replies, one for each query, whether it is a failure, and how the folder is
        // spoiled.
        let none = || page(vec![]);
        let half = || Reply::page(json!({"result": [stamped(1, 5), {}], "hasMore": false}));
        let cases: Vec<(Vec<Reply>, bool, &str)> = vec![
            // No map, or one that was never written.
            (vec![fails(404, 1203)], false, ""),
            (vec![at_revision(0)], false, ""),
            (vec![fails(500, 4)], true, ""),
            // The choices cannot be read, then the rows of the sweep, and then the
            // rows with a stamp cannot be read or are read in part. After each of them
            // the two looks for readings that are to go follow.
            (
                vec![at_revision(4), fails(500, 4), fails(500, 4), none(), none()],
                true,
                "",
            ),
            (
                vec![
                    at_revision(4),
                    chosen(),
                    fails(500, 4),
                    half(),
                    none(),
                    none(),
                ],
                true,
                "",
            ),
            // The folder is open to others, and then the folder of all users is gone.
            (
                vec![at_revision(4), page(vec![stamped(1, 5)]), none(), none()],
                true,
                "open",
            ),
            (
                vec![at_revision(4), page(vec![stamped(1, 5)]), none(), none()],
                true,
                "away",
            ),
        ];
        for (at, (replies, failed, spoiled)) in cases.into_iter().enumerate() {
            let dir = files_dir();
            let root = dir.path().join("files");
            fs::create_dir(&root).unwrap();
            fs::set_permissions(&root, PermissionsExt::from_mode(0o700)).unwrap();
            let files = UserFiles::for_database(&root, "fixture", LIMITS).unwrap();
            lay(&files, 1, b"hello");
            let away = dir.path().join("away");
            match spoiled {
                "open" => {
                    fs::set_permissions(files.home(), PermissionsExt::from_mode(0o755)).unwrap();
                }
                "away" => fs::rename(&root, &away).unwrap(),
                _ => {}
            }
            let count = replies.len();
            let mut mock = Mock::new(replies).await;
            let result = reconcile(&mock.pool, &files).await;
            assert_eq!(result.is_err(), failed, "case {at}: {result:?}");
            // No write among them.
            for sent in queries(&mut mock, count).await {
                let aql = sent["query"].as_str().unwrap();
                assert!(!aql.contains("UPDATE"), "case {at}: {aql}");
            }
            if spoiled == "away" {
                fs::rename(&away, &root).unwrap();
            }
            assert!(holds(&files, 1), "case {at}");
        }
    }

    #[tokio::test]
    async fn it_is_tried_again_after_a_failure_and_comes_to_an_end() {
        // A failure, and then all is well.
        let dir = files_dir();
        let files = user(&dir);
        let mut mock = Mock::new(vec![fails(500, 4), at_revision(4), page(vec![])]).await;
        spawn(mock.pool.clone(), files.clone(), true, SOON);
        ended(&files).await;
        queries(&mut mock, 3).await;

        // Failures only: the first try, and one more after each wait.
        let mut mock = Mock::new((0..3).map(|_| fails(500, 4)).collect()).await;
        spawn(mock.pool.clone(), files.clone(), true, SOON);
        ended(&files).await;
        queries(&mut mock, 3).await;
    }

    #[tokio::test]
    async fn one_task_runs_for_a_user_and_looks_again_when_asked() {
        let dir = files_dir();
        let files = user(&dir);
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let mut mock = Mock::new(vec![
            Reply::blocked(json!({"result": [0], "hasMore": false}), gate.clone()),
            at_revision(0),
        ])
        .await;
        spawn(mock.pool.clone(), files.clone(), true, SOON);
        // In the middle of its try, a removal fails, and another one.
        mock.event("POST cursor").await;
        for _ in 0..2 {
            spawn(mock.pool.clone(), files.clone(), false, SOON);
        }
        gate.notify_one();
        ended(&files).await;
        queries(&mut mock, 1).await;
    }

    #[tokio::test]
    async fn what_is_dropped_starts_a_task_and_what_is_not_needed_does_not() {
        let dir = files_dir();
        let files = user(&dir);
        let mock = Mock::new(vec![]).await;
        ReconcileLater::new(&mock.pool, &files).not_needed();
        assert!(!will_be_tried_again(&files));
        drop(ReconcileLater::new(&mock.pool, &files));
        // It waits first, so nothing was asked.
        assert!(will_be_tried_again(&files));
    }
}

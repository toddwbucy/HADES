//! Taking readings out of the graph, and the authored links that end at them (g13
//! step 3).
//!
//! A reading is a document or a code file. It goes only through [`purge_reading`],
//! and only when its row says that it was read from that file: a row that a daemon
//! cannot prove to be of this map stays, and it is an ingest's or a person's.
//!
//! A person or an agent can have linked something to a reading. Such a link is
//! theirs, so it is never removed: when its reading goes it leads to nothing, and
//! `names` takes the name of the file out of it. So the links are counted first. What a
//! reading loses to the user's own privacy settings goes with links or without, and the
//! count is reported.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::choose::statement;
use super::files::UserFiles;
use super::list::{SERVER_BYTES, read_error};
pub use super::names::Tried;
use super::names::names_left;
use super::reading::{DOCUMENTS, document_id};
use super::rules::valid_key;
use super::view::ReadLock;
use super::{CONTAINS, HOME_SOURCE, READING, ROOT_KEY};
use crate::conversations::{PART_FILES, PART_PULLS, PARTS};
use crate::db::collections::{CODEBASE, CollectionProfile};
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoErrorKind, ArangoPool, crud};
use crate::dispatch::{HandlerError, Held, purge_document, purge_document_while};

/// Readings that are handled together: one query for each edge collection covers
/// them.
pub const READINGS_AT_ONCE: usize = 50;
/// The type number of an edge collection.
pub(super) const EDGES: u32 = 3;
/// Links that are counted for one reading in one collection. More are this many.
const MAX_LINKS: u64 = 10_000;
/// "collection or view not found".
pub(super) const GONE: u32 = super::COLLECTION_NOT_FOUND;

/// The edges that the pipelines, the map and the reader of conversations write. They go
/// with their reading, or with their part of a conversation.
pub(crate) fn is_authored(collection: &str) -> bool {
    ![
        CODEBASE.defines_edges,
        CODEBASE.calls_edges,
        CODEBASE.implements_edges,
        CODEBASE.imports_edges,
        CONTAINS,
        READING,
        PARTS,
        PART_FILES,
        PART_PULLS,
    ]
    .contains(&collection)
}

/// Authored edges that end at each reading or at a part of it, counted by
/// collection. A part is a chunk or a figure of a document, or a symbol or a chunk
/// of a code file. A reading without such edges is not in the answer.
///
/// A query that fails ends it, because whoever asks is about to remove: an answer
/// that lacks a collection would look like no links.
pub async fn links_to(
    pool: &ArangoPool,
    readings: &[String],
) -> Result<HashMap<String, BTreeMap<String, u64>>, HandlerError> {
    let mut found: HashMap<String, BTreeMap<String, u64>> = HashMap::new();
    if readings.is_empty() {
        return Ok(found);
    }
    let collections = crud::list_collections(pool, true)
        .await
        .map_err(read_error)?;
    let exists = |name: &str| collections.iter().any(|one| one.name == name);
    let (documents, code): (Vec<&String>, Vec<&String>) = readings
        .iter()
        .partition(|id| id.starts_with(&format!("{DOCUMENTS}/")));

    let documents_parts = CollectionProfile::find_by_metadata(DOCUMENTS)
        .into_iter()
        .flat_map(|profile| [Some(profile.chunks), profile.figures])
        .flatten()
        .map(|name| (name, "parent_key"))
        .collect::<Vec<_>>();
    let code_parts = vec![
        (CODEBASE.symbols, "file_key"),
        (CODEBASE.chunks, "file_key"),
    ];
    for (ids, parts) in [(documents, documents_parts), (code, code_parts)] {
        if ids.is_empty() {
            continue;
        }
        // Names of this program, and no text of a caller.
        let parts: Vec<String> = parts
            .into_iter()
            .filter(|(name, _)| exists(name))
            .map(|(name, field)| format!("(FOR p IN {name} FILTER p.{field} == k RETURN p._id)"))
            .collect();
        let aql = format!(
            "FOR r IN @readings LET k = PARSE_KEY(r) LET ids = UNION([r], [], {parts}) \
               LET n = LENGTH(FOR e IN @@edges FILTER e._from IN ids OR e._to IN ids \
                 LIMIT {MAX_LINKS} RETURN 1) \
               FILTER n > 0 RETURN [r, n]",
            parts = if parts.is_empty() {
                "[]".to_owned()
            } else {
                parts.join(", ")
            },
        );
        let edges = collections
            .iter()
            .filter(|one| one.collection_type == EDGES && is_authored(&one.name));
        for collection in edges {
            let bind = json!({"readings": ids, "@edges": collection.name});
            let rows = match small_rows(pool, &aql, bind, ids.len()).await {
                Ok(rows) => rows,
                // It went between the list and the query, and its edges with it.
                Err(ArangoError::Api {
                    error_num: GONE, ..
                }) => continue,
                Err(error) => return Err(read_error(error)),
            };
            for row in rows {
                if let (Some(id), Some(count)) = (row[0].as_str(), row[1].as_u64()) {
                    let counts = found.entry(id.to_owned()).or_default();
                    counts.insert(collection.name.clone(), count);
                }
            }
        }
    }
    Ok(found)
}

/// Rows of a few ids and numbers.
async fn small_rows(
    pool: &ArangoPool,
    aql: &str,
    bind: Value,
    rows: usize,
) -> Result<Vec<Value>, ArangoError> {
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    let limits = FoldLimits {
        batch_size: 100,
        response_bytes: 1024 * 1024,
        max_rows: rows as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    query::query_fold(pool, aql, bind, limits, Vec::new(), keep, ()).await
}

/// What became of a reading that was to go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Purged {
    /// It was removed. Its number of authored links, which lead to nothing now.
    Removed(u64),
    /// There was none.
    Absent,
    /// Nothing says that it was read from this file, so it stays.
    NotOurs,
    /// It stays, because these authored links end at it.
    Linked(BTreeMap<String, u64>),
    /// It stays, because what the caller decided by is not so any more. Only
    /// [`purge_reading_while`] gives it.
    Outdated,
}

/// Take the reading `id` of the file `file` out of the graph, with all its parts.
/// Without `with_links`, a reading that authored links end at stays.
pub async fn purge_reading(
    pool: &ArangoPool,
    file: &str,
    id: &str,
    with_links: bool,
) -> Result<Purged, HandlerError> {
    purge_reading_while(pool, file, id, with_links, None).await
}

/// [`purge_reading`], which with `held` removes only while that still holds at the
/// removal itself.
pub(super) async fn purge_reading_while(
    pool: &ArangoPool,
    file: &str,
    id: &str,
    with_links: bool,
    held: Option<&Held<'_>>,
) -> Result<Purged, HandlerError> {
    match whose(pool, file, id).await? {
        Whose::Nobodys => return Ok(Purged::Absent),
        Whose::Anothers => return Ok(Purged::NotOurs),
        Whose::Ours => {}
    }
    let links = links_to(pool, &[id.to_owned()]).await?.remove(id);
    let links = links.unwrap_or_default();
    if !with_links && !links.is_empty() {
        return Ok(Purged::Linked(links));
    }
    match held {
        None => {
            purge_document(pool, id).await?;
        }
        Some(held) => {
            if !purge_document_while(pool, id, held).await? {
                return Ok(Purged::Outdated);
            }
        }
    }
    Ok(Purged::Removed(links.values().sum()))
}

enum Whose {
    Ours,
    Anothers,
    /// There is no such row.
    Nobodys,
}

/// Whether the row at `id` says that it was read from `file`.
///
/// A document has the key of its file and the source that only a home read writes.
/// A code row is below a folder of the map and names its file.
async fn whose(pool: &ArangoPool, file: &str, id: &str) -> Result<Whose, HandlerError> {
    let code = id.starts_with(&format!("{}/", CODEBASE.files));
    if !valid_key(file) || !(code || id == document_id(file)) {
        return Ok(Whose::Anothers);
    }
    let aql = "LET d = DOCUMENT(@id) RETURN d == null ? null \
               : KEEP(d, \"source\", \"ingest_root\", \"home_file\")";
    let row = statement(pool, aql, json!({"id": id}))
        .await
        .map_err(read_error)?;
    if row.is_null() {
        return Ok(Whose::Nobodys);
    }
    let ours = if code {
        let root = row["ingest_root"].as_str().unwrap_or_default();
        (root == ROOT_KEY || valid_key(root)) && row["home_file"] == file
    } else {
        row["source"] == HOME_SOURCE
    };
    Ok(if ours { Whose::Ours } else { Whose::Anothers })
}

/// The errors of a pass over many files. One that is about a single file is kept for the
/// end, so that the files behind it have their turn. One that each file would meet ends
/// the pass.
#[derive(Default)]
struct Failures {
    first: Option<HandlerError>,
    count: u64,
    timeouts: u32,
}

impl Failures {
    /// A single file can be too large for the time of one request. After so many of them
    /// it is the database that does not answer.
    const TIMEOUTS: u32 = 3;

    fn note(&mut self, error: HandlerError) -> Result<(), HandlerError> {
        if let HandlerError::Query { source, .. } = &error {
            let timeout = source.is_request_timeout();
            self.timeouts += u32::from(timeout);
            // 1228: the database is gone, which is a 404 like a missing collection.
            let away = matches!(
                source,
                ArangoError::Transport(_)
                    | ArangoError::Config(_)
                    | ArangoError::Api {
                        error_num: 1228,
                        ..
                    }
            ) || matches!(
                source.kind(),
                ArangoErrorKind::Unavailable
                    | ArangoErrorKind::Unauthorized
                    | ArangoErrorKind::Forbidden
            );
            if away || (timeout && self.timeouts == Self::TIMEOUTS) {
                return Err(error);
            }
        }
        self.count += 1;
        self.first.get_or_insert(error);
        Ok(())
    }

    fn end(self) -> Result<(), HandlerError> {
        self.first.map_or(Ok(()), Err)
    }
}

/// What [`purge_old`] left.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OldLeft {
    /// Old readings that stay for the links that end at them.
    pub kept_for_links: u64,
    /// Whether other rows still hold a name of one that is out. It is tried again.
    pub names_left: bool,
}

/// Purge what the edges name as old, and take the names of it out of other rows: after
/// this the edge does not know them any more. `only`: the edges of these files and no
/// other.
///
/// For whoever holds the read lock.
pub async fn purge_old(
    pool: &ArangoPool,
    only: Option<&[String]>,
    tried: &mut Tried,
) -> Result<OldLeft, HandlerError> {
    let (mut out, mut failures) = (OldLeft::default(), Failures::default());
    let mut after = String::new();
    let named = if only.is_some() {
        " AND e._key IN @only"
    } else {
        ""
    };
    let aql = format!(
        "FOR e IN {READING} FILTER e._key > @after AND LENGTH(e.old) > 0 \
           AND e.leaving != true{named} SORT e._key LIMIT {READINGS_AT_ONCE} RETURN [e._key, e.old]"
    );
    loop {
        let mut bind = json!({"after": after});
        if let Some(only) = only {
            bind["only"] = json!(only);
        }
        let rows = small_rows(pool, &aql, bind, READINGS_AT_ONCE)
            .await
            .map_err(read_error)?;
        // By file: what is out, and what another file has.
        let mut removed: Vec<(String, Vec<String>)> = Vec::new();
        let mut anothers: Vec<Vec<&str>> = Vec::new();
        for row in &rows {
            let file = row[0].as_str().unwrap_or_default();
            after = file.into();
            let (mut gone, mut not_ours) = (Vec::new(), Vec::new());
            for id in row[1].as_array().into_iter().flatten() {
                let Some(id) = id.as_str() else { continue };
                match purge_reading(pool, file, id, false).await {
                    Ok(Purged::Linked(_)) => out.kept_for_links += 1,
                    Ok(Purged::Removed(_) | Purged::Absent) => gone.push(id.to_owned()),
                    Ok(Purged::NotOurs) => not_ours.push(id),
                    Ok(Purged::Outdated) => {}
                    // The edge keeps the id for the next try.
                    Err(error) => failures.note(error)?,
                }
            }
            removed.push((file.into(), gone));
            anothers.push(not_ours);
        }
        let left = names_left(pool, &removed, tried).await;
        out.names_left |= !left.is_empty();
        for ((file, gone), not_ours) in removed.iter().zip(anothers) {
            let mut gone: Vec<&str> = gone.iter().map(String::as_str).collect();
            if left.contains(file.as_str()) {
                gone.clear();
            }
            gone.extend(not_ours);
            if !gone.is_empty() {
                let aql = format!(
                    "FOR e IN {READING} FILTER e._key == @key \
                       UPDATE e WITH {{old: MINUS(e.old, @gone)}} IN {READING}"
                );
                if let Err(error) = statement(pool, &aql, json!({"key": file, "gone": gone})).await
                {
                    failures.note(read_error(error))?;
                }
            }
        }
        if rows.len() < READINGS_AT_ONCE {
            failures.end()?;
            return Ok(out);
        }
    }
}

/// Which edges a [`take_out`] is about.
#[derive(Debug, Clone, Copy)]
pub enum Leaving<'a> {
    /// Those that a batch marked for these files.
    Marked(&'a [String]),
    /// Every marked one.
    AllMarked,
    /// Those of a first read that was cut off, whose file left the map since. The
    /// edge says that nothing was recorded, so the reading was never whole. A read that
    /// runs has such edges too, so they are left alone without the read lock.
    Unrecorded,
}

/// What a [`take_out`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TakenOut {
    /// Files whose reading is out.
    pub readings: u64,
    /// Authored links that ended at them, and lead to nothing now.
    pub links_cut: u64,
    /// Whether all that was read is out.
    pub finished: bool,
    /// Whether other rows still hold a name of what is out. The edges of these files
    /// stay, and it is tried again with them.
    pub names_left: bool,
}

/// Take the readings of these edges out of the graph, and then the edges.
///
/// The text of all files goes first, and then their names out of what others wrote: a
/// row there that cannot be written must not keep the text of the files behind it.
///
/// The edge goes last, and only while no read runs. A read that runs can be about to
/// store what this has just removed, and then the edge is what leads to it.
///
/// A file that fails does not keep the others: its edge stays, and the error comes at the
/// end. See [`Failures`].
///
/// `out` counts while it works, so that a caller that stops waiting knows the numbers.
pub async fn take_out(
    pool: &ArangoPool,
    files: Option<&UserFiles>,
    held: Option<&ReadLock>,
    which: Leaving<'_>,
    budget: Option<Duration>,
    out: &mut TakenOut,
    tried: &mut Tried,
) -> Result<(), HandlerError> {
    let start = Instant::now();
    (out.finished, out.names_left) = (false, false);
    let filter = match which {
        Leaving::Marked(_) => "e.leaving == true AND e._key IN @files",
        Leaving::AllMarked => "e.leaving == true",
        Leaving::Unrecorded => {
            "e.hash == null AND e.leaving != true \
             AND DOCUMENT(CONCAT(\"home_files/\", e._key)) == null"
        }
    };
    let aql = |more: &str| {
        format!(
            "FOR e IN {READING} FILTER e._key > @after AND {filter}{more} \
           SORT e._key LIMIT {READINGS_AT_ONCE} \
           RETURN [e._key, UNIQUE(REMOVE_VALUE(UNION([e._to, e.next], NOT_NULL(e.old, [])), null))]"
        )
    };
    let mut quiet_all = true;
    let mut failures = Failures::default();
    for with_names in [false, true] {
        let mut after = String::new();
        loop {
            if budget.is_some_and(|budget| start.elapsed() >= budget) {
                return failures.end();
            }
            let mut bind = json!({"after": after});
            if let Leaving::Marked(files) = which {
                bind["files"] = json!(files);
            }
            let mut rows = small_rows(pool, &aql(""), bind.clone(), READINGS_AT_ONCE)
                .await
                .map_err(read_error)?;
            if rows.is_empty() {
                if after.is_empty() {
                    out.finished = quiet_all && failures.first.is_none();
                    return failures.end();
                }
                break;
            }
            after = rows
                .last()
                .and_then(|row| row[0].as_str())
                .unwrap_or_default()
                .into();
            // One group at a time, so that a read waits for one at most.
            let lock = match (held, files) {
                // No folder, so no read can run.
                (Some(_), _) | (None, None) => None,
                (None, Some(files)) => {
                    let files = files.clone();
                    let lock = tokio::task::spawn_blocking(move || files.read_lock()).await;
                    lock.ok().and_then(Result::ok).flatten()
                }
            };
            let quiet = held.is_some() || files.is_none() || lock.is_some();
            if matches!(which, Leaving::Unrecorded) {
                if !quiet {
                    return failures.end();
                }
                // Before this had the lock, a file can have come back and a read can have
                // recorded it.
                if lock.is_some() {
                    bind["again"] = rows.iter().map(|row| row[0].clone()).collect();
                    let again = aql(" AND e._key IN @again");
                    rows = small_rows(pool, &again, bind, READINGS_AT_ONCE)
                        .await
                        .map_err(read_error)?;
                }
            }
            // Also in the second round: a read that ran since can have stored it again.
            let mut removed: Vec<(String, Vec<String>)> = Vec::new();
            for row in &rows {
                let file = row[0].as_str().unwrap_or_default();
                let failed = failures.count;
                let (gone, taken) = purge_all(pool, file, &row[1], out, &mut failures).await?;
                out.readings += u64::from(taken);
                if failures.count == failed {
                    removed.push((file.into(), gone));
                }
            }
            if with_names {
                quiet_all &= quiet;
                let left = names_left(pool, &removed, tried).await;
                out.names_left |= !left.is_empty();
                let mut done: Vec<&str> = removed.iter().map(|(file, _)| file.as_str()).collect();
                done.retain(|file| !left.contains(file));
                if quiet && !done.is_empty() {
                    let aql = format!(
                        "FOR k IN @keys REMOVE k IN {READING} OPTIONS {{ignoreErrors: true}}"
                    );
                    if let Err(error) = statement(pool, &aql, json!({"keys": done})).await {
                        failures.note(read_error(error))?;
                    }
                }
            }
            drop(lock);
        }
    }
    out.finished = quiet_all && failures.first.is_none();
    failures.end()
}

/// Purge all readings of one file, whatever ends at them. It gives the ids that no row
/// has now, and whether there was one.
async fn purge_all(
    pool: &ArangoPool,
    file: &str,
    ids: &Value,
    out: &mut TakenOut,
    failures: &mut Failures,
) -> Result<(Vec<String>, bool), HandlerError> {
    let (mut gone, mut taken) = (Vec::new(), false);
    for id in ids.as_array().into_iter().flatten() {
        let Some(id) = id.as_str() else { continue };
        match purge_reading(pool, file, id, true).await {
            Ok(Purged::Removed(links)) => {
                out.links_cut += links;
                taken = true;
            }
            // Perhaps a try before this one removed it, and stopped then.
            Ok(Purged::Absent) => {}
            Ok(Purged::NotOurs | Purged::Linked(_) | Purged::Outdated) => continue,
            Err(error) => {
                failures.note(error)?;
                continue;
            }
        }
        gone.push(id.to_owned());
    }
    Ok((gone, taken))
}

/// Remove the edges that lead to nothing: a read said on them what it was about to
/// store, and stored nothing. One that says why a file failed stays. For whoever holds
/// the read lock, at the end.
pub async fn drop_empty(pool: &ArangoPool) -> Result<(), HandlerError> {
    let aql = format!(
        "FOR e IN {READING} FILTER e.hash == null AND e.leaving != true \
           AND e.failed == null AND e.lost == null AND e.next == null AND LENGTH(e.old) == 0 \
           AND DOCUMENT(e._to) == null \
           REMOVE e IN {READING}"
    );
    statement(pool, &aql, json!({})).await.map_err(read_error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    /// The edges of the pipelines go with a reading. All others are somebody's.
    #[test]
    fn only_the_edges_of_the_pipelines_and_the_map_are_no_authored_ones() {
        for own in [
            "codebase_defines_edges",
            "codebase_calls_edges",
            "codebase_implements_edges",
            "codebase_imports_edges",
            "home_contains_edges",
            "home_reading_edges",
        ] {
            assert!(!is_authored(own), "{own}");
        }
        assert!(is_authored("cites"));
    }

    /// A document under another key, another collection and a file that is no key are
    /// refused before the database is asked.
    #[tokio::test]
    async fn a_reading_under_another_key_is_not_ours() {
        let mut mock = Mock::new(vec![]).await;
        let file = "0a".repeat(16);
        for (file, id) in [
            (file.as_str(), format!("documents/{}", "0b".repeat(16))),
            (&file, format!("chunks/{file}")),
            (&file, format!("home_files/{file}")),
            ("a_paper", "documents/a_paper".to_owned()),
        ] {
            let purged = purge_reading(&mock.pool, file, &id, true).await.unwrap();
            assert_eq!(purged, Purged::NotOurs, "{id}");
        }
        assert!(mock.events.try_recv().is_err());
    }

    fn page_of(rows: Value) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }

    /// The database's answer to a statement about one file, or to every statement.
    fn fails(status: u16, number: u32) -> Reply {
        Reply {
            status,
            body: json!({"error": true, "code": status, "errorNum": number,
                "errorMessage": "no"}),
            gate: None,
        }
    }

    async fn sent(mock: &mut Mock, count: usize) -> Vec<Value> {
        let mut sent = Vec::new();
        for _ in 0..count {
            sent.push(mock.event("POST cursor").await);
        }
        assert!(mock.events.try_recv().is_err(), "one more was sent");
        sent
    }

    #[tokio::test]
    async fn a_file_that_fails_keeps_no_other_from_its_removal() {
        let [bad, good] = ["0a", "0b"].map(|part| part.repeat(16));
        let id = |file: &str| format!("documents/{file}");
        let edges = || page_of(json!([[bad, [id(&bad)]], [good, [id(&good)]]]));
        let none = || page_of(json!([null]));

        // The old readings: the second file is done, and the first one is told at the end.
        let mut mock = Mock::new(vec![edges(), fails(500, 32), none(), none()]).await;
        let told = purge_old(&mock.pool, None, &mut Tried::default()).await;
        assert!(told.is_err());
        let last = sent(&mut mock, 4).await.pop().unwrap();
        assert_eq!(last["bindVars"], json!({"key": good, "gone": [id(&good)]}));

        // Those that the settings took back, in both rounds.
        let round = || [edges(), fails(500, 32), none()];
        let mut answers: Vec<Reply> = round().into_iter().collect();
        answers.push(page_of(json!([])));
        answers.extend(round());
        answers.extend([none(), page_of(json!([]))]);
        let mut mock = Mock::new(answers).await;
        let mut out = TakenOut::default();
        let (all, mut tried) = (Leaving::AllMarked, Tried::default());
        let told = take_out(&mock.pool, None, None, all, None, &mut out, &mut tried);
        assert!(told.await.is_err() && !out.finished);
        // Its edge stays for the next try.
        assert_eq!(
            sent(&mut mock, 9).await[7]["bindVars"],
            json!({"keys": [good]})
        );

        // A database that is away says it of each file. The spare answers let a pass that
        // goes on be seen.
        for reply in [fails(503, 0), fails(401, 11), fails(404, 1228)] {
            let mut mock = Mock::new(vec![edges(), reply, none(), none()]).await;
            let told = purge_old(&mock.pool, None, &mut Tried::default()).await;
            assert!(told.is_err());
            sent(&mut mock, 2).await;
        }
    }

    /// The file came back and a read recorded it, before this had the lock.
    #[tokio::test]
    async fn an_edge_is_looked_at_again_under_the_lock() {
        use crate::home::files::FileLimits;
        let dir = tempfile::tempdir().unwrap();
        let private = std::os::unix::fs::PermissionsExt::from_mode(0o700);
        std::fs::set_permissions(dir.path(), private).unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1 << 20,
            reserve: 0,
        };
        let files = UserFiles::for_database(dir.path(), "fixture", limits).unwrap();
        let file = "0a".repeat(16);
        let edge = page_of(json!([[file, [format!("documents/{file}")]]]));
        let none = || page_of(json!([]));
        let mut mock = Mock::new(vec![edge, none(), none(), none()]).await;
        let mut out = TakenOut::default();
        let lost = Leaving::Unrecorded;
        let mut tried = Tried::default();
        take_out(
            &mock.pool,
            Some(&files),
            None,
            lost,
            None,
            &mut out,
            &mut tried,
        )
        .await
        .unwrap();
        assert_eq!((out.readings, out.finished), (0, true));
        let sent = sent(&mut mock, 4).await;
        assert_eq!(sent[1]["bindVars"], json!({"after": "", "again": [file]}));
        assert!(
            sent[1]["query"]
                .as_str()
                .unwrap()
                .contains("e.hash == null")
        );
    }

    /// A row that another ingest stored is left alone, whatever its key.
    #[tokio::test]
    async fn a_row_that_does_not_name_the_file_stays() {
        let file = "0a".repeat(16);
        let code = format!("codebase_files/{}", "x".repeat(20));
        for (id, row) in [
            (format!("documents/{file}"), json!({"source": "/corpus"})),
            (format!("documents/{file}"), json!({})),
            (
                code.clone(),
                json!({"ingest_root": "/srv/tree", "home_file": file}),
            ),
            (code.clone(), json!({"ingest_root": "0c".repeat(16)})),
            (
                code,
                json!({"ingest_root": "0c".repeat(16), "home_file": "0d".repeat(16)}),
            ),
        ] {
            let answer = Reply::page(json!({"result": [row], "hasMore": false}));
            let mut mock = Mock::new(vec![answer]).await;
            let purged = purge_reading(&mock.pool, &file, &id, true).await.unwrap();
            assert_eq!(purged, Purged::NotOurs, "{row}");
            mock.event("POST cursor").await;
            assert!(mock.events.try_recv().is_err(), "{row}");
        }
    }
}

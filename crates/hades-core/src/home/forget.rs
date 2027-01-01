//! Taking what was read out of the graph, on the person's own word (g13 step 3).
//!
//! What was read from a file stays when the file is deleted, moved to where the map
//! does not look, or not chosen any more: the database is the truth, and a file is only
//! a source. This is the one way out for those readings. It never touches a chosen
//! file. A request names files only to narrow what may go (`files`): it cannot ask for
//! a reading that would not go without its list.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
#[cfg(feature = "test-support")]
use std::future::Future;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::choice::Choices;
use super::choose::{choices, choices_held, statement};
use super::covered::{Upload, above, upload_of};
use super::links::{Purged, READINGS_AT_ONCE, links_to, purge_reading_while};
use super::list::{SERVER_BYTES, folders_of, parent_of, read_error};
use super::model::ForgetParams;
use super::names::{Tried, names_left};
use super::put::paired;
use super::rules::valid_key;
use super::{
    CHOICES, CONTAINS, FILES, FOLDERS, MAX_BATCH_OPS, MAX_NAME_BYTES, READING, ROOT_KEY,
    database_error, in_transaction,
};
use crate::conversations;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoPool, crud};
use crate::dispatch::{HandlerError, Held};
use crate::ingest_jobs::records;

/// Readings that one call handles.
pub const FORGET_PAGE: usize = 50;
/// Files that one call looks at to find them.
const LOOKED_AT: usize = 2_000;
/// No new reading is started after this.
const BUDGET: Duration = Duration::from_secs(30);
/// How often one file is looked at again because the choices changed under its
/// removal. After that it stays for a later call.
const LOOKS: u32 = 3;
/// A cleanup holds the read lock for a moment too.
const LOCK_WAIT: Duration = Duration::from_secs(5);

/// A file whose reading may go.
struct Loose {
    key: String,
    name: Option<String>,
    /// `gone` or `not_chosen`.
    why: &'static str,
    /// The ids on its edge, the present reading first.
    readings: Vec<String>,
}

/// Remove the readings of files that are gone, or that no choice covers, one page of
/// them. With `dry_run`, say which they are and what hangs on them.
///
/// With `files`, take only those. The call that reaches the end of them also says in
/// `others` how many more a call without the list would remove.
pub async fn forget(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
    // An empty one is the start: the time was over before the first file.
    if let Some(cursor) = &params.cursor
        && !(cursor.is_empty() || valid_key(cursor))
    {
        return Err(HandlerError::InvalidParameter {
            name: "cursor".into(),
            reason: "a cursor is the `next` of the call before".into(),
        });
    }
    if let Some(files) = &params.files {
        check_list(files)?;
    }
    let listed = params.files.as_deref();
    let files = params.user_files.ok_or_else(|| HandlerError::ReadRefused {
        reason: "off",
        detail: "this endpoint keeps no copies of chosen files, so nothing was read from any"
            .into(),
    })?;
    paired(pool, &files)?;
    let start = Instant::now();
    // A dry run writes nothing, and the lock is a file.
    let _lock = if params.dry_run {
        None
    } else {
        let folder = files.clone();
        let lock = tokio::task::spawn_blocking(move || folder.read_lock_within(LOCK_WAIT)).await;
        let lock = lock.ok().and_then(Result::ok);
        let lock = lock.ok_or_else(|| HandlerError::ReadRefused {
            reason: "unavailable",
            detail: "this user's folder on the backend is not usable".into(),
        })?;
        Some(lock.ok_or_else(records::read_runs)?)
    };

    let after = params.cursor.unwrap_or_default();
    let (loose, mut next) = page(pool, &after, params.gone_only, listed, FORGET_PAGE).await?;
    let ids: Vec<String> = loose.iter().flat_map(|one| one.readings.clone()).collect();
    let mut links = HashMap::new();
    for group in ids.chunks(READINGS_AT_ONCE) {
        links.extend(links_to(pool, group).await?);
    }

    let (mut removed, mut kept_for_links) = (0_u64, 0_u64);
    let (mut some_names_left, mut tried) = (false, Tried::default());
    let mut readings = Vec::with_capacity(loose.len());
    let mut forgotten = Vec::new();
    let mut last = after;
    for one in loose {
        if start.elapsed() >= BUDGET {
            next = Some(last);
            break;
        }
        let mut hang: BTreeMap<String, u64> = BTreeMap::new();
        for (collection, count) in one.readings.iter().filter_map(|id| links.get(id)).flatten() {
            *hang.entry(collection.clone()).or_default() += count;
        }
        let mut kept = !hang.is_empty() && !params.with_links;
        let mut out_of_graph = Vec::new();
        if !params.dry_run && !kept {
            let Some(purged) = purge_loose(pool, &one, params.with_links).await? else {
                last.clone_from(&one.key);
                continue;
            };
            out_of_graph = purged.out_of_graph;
            // Links made after they were counted.
            if !purged.linked.is_empty() {
                kept = true;
                hang.extend(purged.linked);
            }
        }
        kept_for_links += u64::from(kept);
        let done = !params.dry_run && !kept;
        if done {
            // The edge is all that knows the old names, so it stays until they are out.
            let out_of_graph = [(one.key.clone(), out_of_graph)];
            if names_left(pool, &out_of_graph, &mut tried).await.is_empty() {
                let_go(pool, &one.key).await?;
            } else {
                only_names(pool, &one.key).await?;
                some_names_left = true;
            }
            removed += 1;
            forgotten.push(one.key.clone());
        }
        last.clone_from(&one.key);
        readings.push(json!({
            "file": one.key, "reading": one.readings.first(), "name": one.name,
            "why": one.why, "links": hang, "done": done,
        }));
    }
    // A gone file keeps its copy while its row is there and a choice covers it.
    if !forgotten.is_empty()
        && let Err(error) = super::sweep(pool, &files, Some(&forgotten), Some(LOCK_WAIT)).await
    {
        tracing::warn!(%error, "the copies of forgotten files go with the next read");
    }
    let mut reply = json!({
        "dry_run": params.dry_run, "removed": removed, "kept_for_links": kept_for_links,
        "next": next, "readings": readings,
    });
    if some_names_left {
        reply["names_left"] = json!(true);
    }
    if let Some(listed) = listed
        && next.is_none()
    {
        // What is out is out: a count that fails must not take the reply with it.
        match count_others(pool, params.gone_only, params.with_links, listed, start).await {
            Ok((others, partial)) => {
                reply["others"] = json!(others);
                if partial {
                    reply["others_partial"] = json!(true);
                }
            }
            Err(error) => {
                tracing::warn!(%error, "what lies outside the list was not counted");
                reply["others_partial"] = json!(true);
            }
        }
    }
    Ok(reply)
}

/// The shape of a list. It comes before any query, and no text repeats a value.
fn check_list(files: &[String]) -> Result<(), HandlerError> {
    let invalid = |reason: String| HandlerError::InvalidParameter {
        name: "files".into(),
        reason,
    };
    if !(1..=MAX_BATCH_OPS).contains(&files.len()) {
        return Err(invalid(format!(
            "files names 1 to {MAX_BATCH_OPS} row keys of home_files. This call names {}",
            files.len()
        )));
    }
    let mut seen = HashMap::new();
    for (i, key) in files.iter().enumerate() {
        if !valid_key(key) {
            return Err(invalid(format!(
                "files[{i}] is not a row key of home_files. A key is 32 lowercase \
                 hexadecimal characters"
            )));
        }
        if let Some(first) = seen.insert(key, i) {
            return Err(invalid(format!(
                "files names the same row key twice, at {first} and at {i}"
            )));
        }
    }
    Ok(())
}

/// How many files outside `listed` a call without the list would remove, and whether
/// the time ran out before all were counted.
async fn count_others(
    pool: &ArangoPool,
    gone_only: bool,
    with_links: bool,
    listed: &[String],
    start: Instant,
) -> Result<(u64, bool), HandlerError> {
    let listed: HashSet<&str> = listed.iter().map(String::as_str).collect();
    let (mut others, mut after) = (0_u64, String::new());
    loop {
        let (mut loose, next) = page(pool, &after, gone_only, None, usize::MAX).await?;
        loose.retain(|one| !listed.contains(one.key.as_str()));
        let mut links = HashMap::new();
        if !with_links {
            let ids: Vec<String> = loose.iter().flat_map(|one| one.readings.clone()).collect();
            for group in ids.chunks(READINGS_AT_ONCE) {
                links.extend(links_to(pool, group).await?);
            }
        }
        let linked = |one: &Loose| one.readings.iter().any(|id| links.contains_key(id));
        others += loose.iter().filter(|one| !linked(one)).count() as u64;
        match next {
            None => return Ok((others, false)),
            Some(_) if start.elapsed() >= BUDGET => return Ok((others, true)),
            Some(next) => after = next,
        }
    }
}

/// What [`purge_loose`] did with the readings of one file.
#[derive(Default)]
struct PurgedFile {
    /// The ids that no row has now.
    out_of_graph: Vec<String>,
    /// The authored links that kept a reading.
    linked: BTreeMap<String, u64>,
}

/// Remove the readings of a file, only while it is as loose as the page found it.
/// `None` when it is not: then it stays.
///
/// `choose` does not wait for a whole call, so the person can choose the file at any
/// moment of it. Each removal is therefore held to the choices that the last look read,
/// in the query that removes. When they changed, the file is looked at again.
async fn purge_loose(
    pool: &ArangoPool,
    one: &Loose,
    with_links: bool,
) -> Result<Option<PurgedFile>, HandlerError> {
    let mut purged = PurgedFile::default();
    let (mut why, mut rows) = loose_now(pool, &one.key).await?;
    let mut looks = 1;
    let mut ids = one.readings.iter().peekable();
    while why == Some(one.why) {
        let Some(id) = ids.peek() else {
            return Ok(Some(purged));
        };
        let held = Held {
            collection: CHOICES,
            rows: &rows,
        };
        match purge_reading_while(pool, &one.key, id, with_links, Some(&held)).await? {
            Purged::Outdated if looks == LOOKS => break,
            Purged::Outdated => {
                (why, rows) = loose_now(pool, &one.key).await?;
                looks += 1;
                continue;
            }
            Purged::Linked(new) => purged.linked.extend(new),
            Purged::Removed(_) | Purged::Absent => purged.out_of_graph.push((*id).clone()),
            Purged::NotOurs => {}
        }
        ids.next();
    }
    // Some of its readings can be out already.
    if !purged.out_of_graph.is_empty() {
        unread(pool, &one.key).await?;
    }
    Ok(None)
}

/// The removal of one reading with `between` run after the choices were looked at, so
/// that a test against a database can change them there.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub async fn purge_after_for_test(
    pool: &ArangoPool,
    file: &str,
    id: &str,
    between: impl Future<Output = ()>,
) -> Result<Purged, HandlerError> {
    let (_, rows) = choices_held(pool).await?;
    between.await;
    let held = Held {
        collection: CHOICES,
        rows: &rows,
    };
    purge_reading_while(pool, file, id, false, Some(&held)).await
}

/// Take the hash off the edge of a file that stays and has lost a reading, so that the
/// next read reads it.
async fn unread(pool: &ArangoPool, file: &str) -> Result<(), HandlerError> {
    let file = file.to_owned();
    in_transaction(
        pool,
        &[FILES, READING],
        &[],
        "marking a file to be read again",
        move |db| async move {
            let edge = format!(
                "FOR e IN {READING} FILTER e._key == @key UPDATE e WITH {{hash: null}} IN {READING}"
            );
            statement(&db, &edge, json!({"key": file})).await?;
            statement(&db, &no_text(), json!({"key": file})).await?;
            Ok(())
        },
    )
    .await
}

/// Say on the edge of a file whose reading is out that no text is there. It keeps the ids
/// as old ones, for the names that are still to go: `links::purge_old` tries them again.
async fn only_names(pool: &ArangoPool, file: &str) -> Result<(), HandlerError> {
    let file = file.to_owned();
    in_transaction(
        pool,
        &[FILES, READING],
        &[],
        "keeping the names of a forgotten file",
        move |db| async move {
            let edge = format!(
                "FOR e IN {READING} FILTER e._key == @key \
                   LET ids = UNION_DISTINCT(NOT_NULL(e.old, []), [e._to, e.next]) \
                   UPDATE e WITH {{hash: null, next: null, failed: null, lost: null, trying: null, \
                     old: REMOVE_VALUE(ids, null)}} \
                   IN {READING}"
            );
            statement(&db, &edge, json!({"key": file})).await?;
            statement(&db, &no_text(), json!({"key": file})).await?;
            Ok(())
        },
    )
    .await
}

/// A present file whose reading is out is only mapped again.
fn no_text() -> String {
    format!(
        "FOR d IN {FILES} FILTER d._key == @key AND d.present == true \
           UPDATE d WITH {{state: \"mapped\"}} IN {FILES}"
    )
}

/// Why the reading of this file may go, by its row and the choices as they are now, and
/// the rows of those choices.
async fn loose_now(
    pool: &ArangoPool,
    file: &str,
) -> Result<(Option<&'static str>, Value), HandlerError> {
    let (choices, held) = choices_held(pool).await?;
    let aql = format!("FOR k IN @keys {}", loose_aql());
    let mut rows = rows_of(pool, &aql, json!({"keys": [file]})).await?;
    let ways = above(pool, &folders_of(&rows), &choices).await?;
    let row = rows.pop_front().unwrap_or_default();
    Ok((why_loose(&row, ways.get(parent_of(&row)), &choices), held))
}

/// What decides about the file with the key `k`, and the ids on its edge.
fn loose_aql() -> String {
    let text = |field: &str, cut: usize| {
        format!("{field}: IS_STRING(d.{field}) ? LEFT(d.{field}, {cut}) : null")
    };
    format!(
        "LET d = DOCUMENT(CONCAT(\"{FILES}/\", k)) \
           LET e = DOCUMENT(CONCAT(\"{READING}/\", k)) \
           RETURN {{_key: k, there: d != null, present: d.present == true, {}, {}, {}, {}, \
             size: IS_NUMBER(d.size) ? d.size : null, link: d.link != false, \
             readings: e == null ? [] : UNIQUE(REMOVE_VALUE( \
               UNION([e._to, e.next], NOT_NULL(e.old, [])), null))}}",
        text("name", MAX_NAME_BYTES + 1),
        text("parent", 33),
        text("ext", 33),
        text("route", 33),
    )
}

async fn rows_of(
    pool: &ArangoPool,
    aql: &str,
    bind: Value,
) -> Result<VecDeque<Value>, HandlerError> {
    let limits = FoldLimits {
        batch_size: 100,
        response_bytes: 1024 * 1024,
        max_rows: LOOKED_AT as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    let keep = |rows: &mut VecDeque<Value>, row| {
        rows.push_back(row);
        Ok(())
    };
    query::query_fold(pool, aql, bind, limits, VecDeque::new(), keep, ())
        .await
        .map_err(read_error)
}

/// The first `room` loose files after the key `after`, of `listed` when there is a
/// list, and where to go on.
async fn page(
    pool: &ArangoPool,
    after: &str,
    gone_only: bool,
    listed: Option<&[String]>,
    room: usize,
) -> Result<(Vec<Loose>, Option<String>), HandlerError> {
    let choices = choices(pool).await?;
    // A gone file without an edge has nothing left but its name, which goes too. An
    // edge that is `leaving` goes by itself (see `links::take_out`).
    // The same files, with or without a list. The list is part of the query, so that
    // no page of it comes back empty while one of its files is left.
    let mut rows = match listed {
        None => {
            let aql = format!(
                "LET read = (FOR e IN {READING} FILTER e._key > @after AND e.leaving != true \
                     SORT e._key LIMIT {LOOKED_AT} RETURN e._key) \
                 LET gone = (FOR d IN {FILES} FILTER d._key > @after AND d.present != true \
                     SORT d._key LIMIT {LOOKED_AT} RETURN d._key) \
                 FOR k IN UNION_DISTINCT(read, gone) SORT k LIMIT {LOOKED_AT} \
                   {}",
                loose_aql()
            );
            rows_of(pool, &aql, json!({"after": after})).await?
        }
        Some(files) => {
            let aql = format!(
                "FOR k IN @files FILTER k > @after \
                   LET edge = DOCUMENT(CONCAT(\"{READING}/\", k)) \
                   LET file = DOCUMENT(CONCAT(\"{FILES}/\", k)) \
                   FILTER (edge != null AND edge.leaving != true) \
                     OR (file != null AND file.present != true) \
                   SORT k LIMIT {LOOKED_AT} \
                   {}",
                loose_aql()
            );
            rows_of(pool, &aql, json!({"after": after, "files": files})).await?
        }
    };
    let more = rows.len() == LOOKED_AT;

    let mut loose: Vec<Loose> = Vec::new();
    let mut last = after.to_owned();
    while !rows.is_empty() {
        let folders = folders_of(&rows);
        let ways = above(pool, &folders, &choices).await?;
        while let Some(row) = rows.pop_front_if(|row| folders.contains(parent_of(row))) {
            if loose.len() == room {
                return Ok((loose, Some(last)));
            }
            last = row["_key"].as_str().unwrap_or_default().to_owned();
            let why = why_loose(&row, ways.get(parent_of(&row)), &choices);
            if let Some(why) = why.filter(|why| !gone_only || *why == "gone") {
                let readings = row["readings"].as_array().into_iter().flatten();
                loose.push(Loose {
                    key: last.clone(),
                    name: row["name"].as_str().map(String::from),
                    why,
                    readings: readings
                        .filter_map(|id| id.as_str().map(String::from))
                        .collect(),
                });
            }
            tokio::task::yield_now().await;
        }
    }
    Ok((loose, more.then_some(last)))
}

/// Why the reading of this file may go, `None` when it must stay. In doubt it stays.
fn why_loose(
    row: &Value,
    above: Option<&super::covered::Above>,
    choices: &Choices,
) -> Option<&'static str> {
    if row["there"] != true || row["present"] != true {
        return Some("gone");
    }
    // `Unknown` is no answer: the way up of a file can be broken for other reasons.
    (upload_of(row, above, choices) == Upload::NotChosen).then_some("not_chosen")
}

/// Remove the edge of a file whose reading is out. A present file is only mapped again.
/// A gone one leaves the map, and so do the gone folders that held nothing else: a name
/// that leads to nothing is only a name.
async fn let_go(pool: &ArangoPool, file: &str) -> Result<(), HandlerError> {
    // A database that is older than conversations has no links of theirs, and a
    // transaction cannot lock a collection that is not there.
    let collections = crud::list_collections(pool, true)
        .await
        .map_err(|error| database_error(error, "looking for the links of conversations"))?;
    let talk = collections
        .iter()
        .any(|one| one.name == conversations::PART_FILES);
    let mut written = vec![FOLDERS, FILES, CONTAINS, READING];
    written.extend(talk.then_some(conversations::PART_FILES));
    let file = file.to_owned();
    in_transaction(
        pool,
        &written,
        &[],
        "forgetting a file of the home map",
        move |db| async move {
            let key = json!({"key": file});
            let edge = format!("REMOVE @key IN {READING} OPTIONS {{ignoreErrors: true}}");
            statement(&db, &edge, key.clone()).await?;
            statement(&db, &no_text(), key.clone()).await?;
            // Under the lock that `conversation.put` takes too, so that no link can be
            // made between this cut and the removal of the row (g16). The parts stay.
            if talk {
                conversations::cut_file_links(&db, &[&file]).await?;
            }
            let remove = |rows: &str, more: &str| {
                format!(
                    "FOR d IN {rows} FILTER d._key == @key AND d.present != true {more} \
                       REMOVE d IN {rows} RETURN OLD.parent"
                )
            };
            let mut above = statement(&db, &remove(FILES, ""), key.clone()).await?;
            if above.is_null() {
                return Ok(());
            }
            let contains = format!("REMOVE @key IN {CONTAINS} OPTIONS {{ignoreErrors: true}}");
            statement(&db, &contains, key).await?;
            let empty = format!(
                "FILTER LENGTH(FOR e IN {CONTAINS} FILTER e._from == d._id LIMIT 1 RETURN 1) == 0"
            );
            // It ends: each step removes a row.
            while let Some(folder) = above.as_str().filter(|folder| *folder != ROOT_KEY) {
                let key = json!({"key": folder});
                let parent = statement(&db, &remove(FOLDERS, &empty), key.clone()).await?;
                if parent.is_null() {
                    break;
                }
                statement(&db, &contains, key).await?;
                above = parent;
            }
            // So that a map run in progress reads the map again.
            let revision = format!(
                "FOR d IN {FOLDERS} FILTER d._key == \"{ROOT_KEY}\" \
                   UPDATE d WITH {{revision: d.revision + 1}} IN {FOLDERS}"
            );
            statement(&db, &revision, json!({})).await?;
            Ok(())
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::home::choice::{Choice, Rule};
    use crate::home::files::{FileLimits, UserFiles};

    #[test]
    fn a_file_in_doubt_is_not_loose() {
        let choices = Choices::new([Choice {
            node: ROOT_KEY.into(),
            rule: Rule::Include,
            patterns: vec![],
        }]);
        let row = |there: bool, present: bool| {
            json!({"_key": "0a".repeat(16), "name": "a.md", "ext": "md", "route": "document",
                "size": 1, "link": false, "there": there, "present": present})
        };
        // The way up is not known, so nobody can say that no choice covers it.
        assert_eq!(why_loose(&row(true, true), None, &choices), None);
        assert_eq!(why_loose(&row(true, false), None, &choices), Some("gone"));
        assert_eq!(why_loose(&row(false, false), None, &choices), Some("gone"));
    }

    #[tokio::test]
    async fn a_call_out_of_shape_reaches_no_database() {
        let mut mock = Mock::new(vec![]).await;
        for (params, text) in [
            (json!({"cursor": "../x"}), "a cursor is the `next`"),
            (json!({}), "off: this endpoint keeps no copies"),
        ] {
            let params: ForgetParams = serde_json::from_value(params).unwrap();
            let error = forget(&mock.pool, params).await.unwrap_err().to_string();
            assert!(error.contains(text), "{error}");
            assert!(!error.contains("../x"), "{error}");
        }
        assert!(mock.events.try_recv().is_err());
        for refused in [json!({"file": "x"}), json!({"user_files": {"dir": "/"}})] {
            assert!(serde_json::from_value::<ForgetParams>(refused).is_err());
        }
    }

    #[test]
    fn the_forget_fixtures_parse() {
        let call = include_str!("../../testdata/home/forget_call.json");
        let params: ForgetParams = serde_json::from_str(call).unwrap();
        assert!(params.dry_run && params.gone_only && !params.with_links);
        let reply = include_str!("../../testdata/home/forget_reply.json");
        let reply: Value = serde_json::from_str(reply).unwrap();
        assert_eq!(reply["readings"][0]["why"], "gone");
    }

    fn page_of(rows: Value) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }

    /// `next` is empty when the time was over before the first file.
    #[tokio::test]
    async fn the_cursor_of_a_call_that_came_to_no_file_is_taken() {
        let mock = Mock::new(vec![]).await;
        let asked = |cursor: &str| {
            let params = ForgetParams {
                cursor: Some(cursor.into()),
                ..ForgetParams::default()
            };
            forget(&mock.pool, params)
        };
        let error = asked("").await.unwrap_err();
        assert!(
            matches!(error, HandlerError::ReadRefused { reason: "off", .. }),
            "{error}"
        );
        let error = asked("x").await.unwrap_err();
        assert!(
            matches!(error, HandlerError::InvalidParameter { .. }),
            "{error}"
        );
    }

    /// A put of a conversation that runs between a cut outside the transaction and the
    /// removal of the row would leave a link to a row that is gone (g16).
    #[tokio::test]
    async fn the_links_of_conversations_are_cut_in_the_transaction_that_removes_the_row() {
        let older = [FILES, READING];
        let newer = [FILES, READING, conversations::PART_FILES];
        for there in [&older[..], &newer[..]] {
            let talk = there.contains(&conversations::PART_FILES);
            let listed: Vec<Value> = (there.iter())
                .map(|name| json!({"name": name, "type": 3}))
                .collect();
            // The edge, the state, the cut where there is one, and no row to remove.
            let statements = 3 + usize::from(talk);
            let mut replies = vec![
                Reply::page(json!({"result": listed})),
                Reply::page(json!({"result": {"id": "123"}})),
            ];
            replies.extend((0..statements).map(|_| page_of(json!([]))));
            replies.push(Reply::page(json!({"result": {"status": "committed"}})));
            let mut mock = Mock::new(replies).await;
            let_go(&mock.pool, &"0a".repeat(16)).await.unwrap();

            mock.event("GET collection").await;
            let begun = mock.event("POST transaction/begin").await;
            let locked = begun["collections"]["exclusive"].as_array().unwrap();
            assert_eq!(locked.contains(&json!(conversations::PART_FILES)), talk);
            let mut sent = Vec::new();
            for _ in 0..statements {
                let statement = mock.event("POST cursor").await;
                sent.push(statement["query"].as_str().unwrap().to_owned());
            }
            let cuts = sent
                .iter()
                .filter(|aql| aql.contains(conversations::PART_FILES));
            assert_eq!(cuts.count(), usize::from(talk), "{sent:?}");
            mock.event("PUT transaction/123").await;
        }
    }

    /// The person chose the file again after the page was read.
    #[tokio::test]
    async fn a_file_that_was_chosen_meanwhile_keeps_its_reading() {
        let dir = tempfile::tempdir().unwrap();
        let private = std::os::unix::fs::PermissionsExt::from_mode(0o700);
        std::fs::set_permissions(dir.path(), private).unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1 << 20,
            reserve: 0,
        };
        let key = "0a".repeat(16);
        let id = format!("documents/{key}");
        let row = json!({"_key": key, "there": true, "present": true, "name": "a.md",
            "parent": ROOT_KEY, "ext": "md", "route": "document", "size": 5, "link": false,
            "readings": [id]});
        let chosen = json!({"key": "root-include", "node": "root", "rule": "include",
            "patterns": []});
        let mut mock = Mock::new(vec![
            page_of(json!([])),
            page_of(json!([row])),
            // No collection of links.
            Reply::page(json!({"result": []})),
            page_of(json!([chosen])),
            page_of(json!([row])),
        ])
        .await;
        let params = ForgetParams {
            user_files: Some(UserFiles::for_database(dir.path(), "fixture", limits).unwrap()),
            ..ForgetParams::default()
        };
        let told = forget(&mock.pool, params).await.unwrap();
        assert_eq!(
            (&told["removed"], &told["readings"]),
            (&json!(0), &json!([])),
            "{told}"
        );
        assert_eq!(told["next"], Value::Null);
        for event in [
            "POST cursor",
            "POST cursor",
            "GET collection",
            "POST cursor",
        ] {
            mock.event(event).await;
        }
        let again = mock.event("POST cursor").await;
        assert_eq!(again["bindVars"], json!({"keys": [key]}));
        assert!(mock.events.try_recv().is_err());
    }

    fn choice_row(rule: &str, rev: &str) -> Value {
        json!({"key": format!("root-{rule}"), "node": "root", "rule": rule, "patterns": [],
            "rev": rev})
    }

    fn value(row: Value) -> Reply {
        Reply::page(json!({"result": [row], "hasMore": false}))
    }

    /// What one purge of a document asks before its own query: whose it is, and what
    /// hangs on it. The mock answers by itself that there are no figure collections.
    fn before_a_purge() -> Vec<Reply> {
        vec![
            value(json!({"source": crate::home::HOME_SOURCE})),
            Reply::page(json!({"result": []})),
        ]
    }

    async fn purge_query(mock: &mut Mock) -> Value {
        for event in ["POST cursor", "GET collection"] {
            mock.event(event).await;
        }
        mock.event("POST cursor").await
    }

    fn fixture(dir: &tempfile::TempDir) -> ForgetParams {
        let private = std::os::unix::fs::PermissionsExt::from_mode(0o700);
        std::fs::set_permissions(dir.path(), private).unwrap();
        let limits = FileLimits {
            max_file: 1_000,
            max_user: 1 << 20,
            reserve: 0,
        };
        ForgetParams {
            user_files: Some(UserFiles::for_database(dir.path(), "fixture", limits).unwrap()),
            ..ForgetParams::default()
        }
    }

    /// The person chooses the file after the last look at the choices, when the
    /// delete is already on its way. The delete itself has to see it.
    #[tokio::test]
    async fn a_choice_made_just_before_the_delete_keeps_the_reading() {
        let dir = tempfile::tempdir().unwrap();
        let key = "0a".repeat(16);
        let id = format!("documents/{key}");
        let row = json!({"_key": key, "there": true, "present": true, "name": "a.md",
            "parent": ROOT_KEY, "ext": "md", "route": "document", "size": 5, "link": false,
            "readings": [id]});
        let excluded = choice_row("exclude", "r1");
        let mut replies = vec![
            page_of(json!([excluded])),
            page_of(json!([row])),
            Reply::page(json!({"result": []})),
            // The last look: still not chosen.
            page_of(json!([excluded])),
            page_of(json!([row])),
        ];
        replies.extend(before_a_purge());
        replies.extend([
            // The person chose it: the delete finds other choices and removes nothing.
            value(json!({"same": false, "metadata": 0, "chunks": 0, "embeddings": 0})),
            page_of(json!([choice_row("include", "r2")])),
            page_of(json!([row])),
        ]);
        let mut mock = Mock::new(replies).await;
        let told = forget(&mock.pool, fixture(&dir)).await.unwrap();
        assert_eq!(
            (&told["removed"], &told["readings"]),
            (&json!(0), &json!([])),
            "{told}"
        );
        for event in [
            "POST cursor",
            "POST cursor",
            "GET collection",
            "POST cursor",
            "POST cursor",
        ] {
            mock.event(event).await;
        }
        let purge = purge_query(&mut mock).await;
        let aql = purge["query"].as_str().unwrap();
        // It reads the choices, writes to their collection so that `choose` waits for
        // it, and every removal depends on what it read.
        assert!(aql.contains("REMOVE k IN @@held"), "{aql}");
        assert_eq!(
            aql.matches("FILTER same REMOVE ").count() + 1,
            aql.matches(" REMOVE ").count(),
            "{aql}"
        );
        assert_eq!(purge["bindVars"]["@held"], "home_choices");
        assert_eq!(purge["bindVars"]["rows"], json!([["root-exclude", "r1"]]));
        for event in ["POST cursor", "POST cursor"] {
            mock.event(event).await;
        }
        assert!(mock.events.try_recv().is_err());
    }

    /// A file with two readings is chosen after the first is out. The second stays,
    /// and the edge no longer says that the file was read.
    #[tokio::test]
    async fn a_choice_between_two_deletes_leaves_the_file_to_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let key = "0a".repeat(16);
        let id = format!("documents/{key}");
        let row = json!({"_key": key, "there": true, "present": true, "name": "a.md",
            "parent": ROOT_KEY, "ext": "md", "route": "document", "size": 5, "link": false,
            "readings": [id, id]});
        let mut replies = vec![
            page_of(json!([])),
            page_of(json!([row])),
            Reply::page(json!({"result": []})),
            page_of(json!([])),
            page_of(json!([row])),
        ];
        replies.extend(before_a_purge());
        replies.push(value(json!({"same": true, "metadata": 1})));
        replies.extend(before_a_purge());
        replies.extend([
            value(json!({"same": false, "metadata": 0})),
            page_of(json!([choice_row("include", "r2")])),
            page_of(json!([row])),
            // The transaction that takes the hash off the edge.
            Reply::page(json!({"result": {"id": "123"}})),
            value(Value::Null),
            value(Value::Null),
            Reply::page(json!({"result": {"status": "committed"}})),
        ]);
        let mut mock = Mock::new(replies).await;
        let told = forget(&mock.pool, fixture(&dir)).await.unwrap();
        assert_eq!(told["removed"], 0, "{told}");
        for event in [
            "POST cursor",
            "POST cursor",
            "GET collection",
            "POST cursor",
            "POST cursor",
        ] {
            mock.event(event).await;
        }
        purge_query(&mut mock).await;
        purge_query(&mut mock).await;
        for event in ["POST cursor", "POST cursor", "POST transaction/begin"] {
            mock.event(event).await;
        }
        let edge = mock.event("POST cursor").await;
        assert!(edge["query"].as_str().unwrap().contains("hash: null"));
        mock.event("POST cursor").await;
        mock.event("PUT transaction/123").await;
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_list_out_of_shape_is_refused_before_any_query() {
        let mut mock = Mock::new(vec![]).await;
        let good = "0a".repeat(16);
        let long: Vec<String> = (0..2_001).map(|n| format!("{n:032x}")).collect();
        let shape = "files[1] is not a row key of home_files. A key is 32 lowercase hexadecimal \
                     characters";
        for (files, text) in [
            (
                vec![],
                "files names 1 to 2000 row keys of home_files. This call names 0",
            ),
            (
                long,
                "files names 1 to 2000 row keys of home_files. This call names 2001",
            ),
            (vec![good.clone(), "secret.md".into()], shape),
            (
                vec![good.clone(), good.clone()],
                "files names the same row key twice, at 0 and at 1",
            ),
        ] {
            let params: ForgetParams = serde_json::from_value(json!({"files": files})).unwrap();
            let error = forget(&mock.pool, params).await.unwrap_err();
            assert!(
                matches!(&error, HandlerError::InvalidParameter { name, .. } if name == "files"),
                "{error}"
            );
            assert!(error.to_string().contains(text), "{error}");
            assert!(!error.to_string().contains("secret"), "{error}");
        }
        assert!(mock.events.try_recv().is_err());
    }

    fn gone_row(key: &str) -> Value {
        json!({"_key": key, "there": true, "present": false, "name": "a.md",
            "parent": ROOT_KEY, "ext": "md", "route": "document", "size": 5, "link": false,
            "readings": []})
    }

    /// The list is part of the query, so that no page of a part comes back empty
    /// while one of its files is left. What the call leaves alone is counted.
    #[tokio::test]
    async fn only_the_files_of_the_list_are_selected_and_the_others_are_counted() {
        let dir = tempfile::tempdir().unwrap();
        let (named, other) = ("0a".repeat(16), "0b".repeat(16));
        let mut mock = Mock::new(vec![
            // The choices and the page of the list.
            page_of(json!([])),
            page_of(json!([gone_row(&named)])),
            // The count: the choices, and every loose file.
            page_of(json!([])),
            page_of(json!([gone_row(&named), gone_row(&other)])),
        ])
        .await;
        let mut params = fixture(&dir);
        params.files = Some(vec![named.clone()]);
        params.dry_run = true;
        let told = forget(&mock.pool, params).await.unwrap();
        assert_eq!(told["others"], 1, "{told}");
        assert_eq!(told["next"], Value::Null);
        assert_eq!(told["readings"].as_array().unwrap().len(), 1, "{told}");
        assert_eq!(told["readings"][0]["file"], json!(named));
        assert!(told.get("others_partial").is_none(), "{told}");
        mock.event("POST cursor").await;
        let selected = mock.event("POST cursor").await;
        assert!(
            selected["query"]
                .as_str()
                .unwrap()
                .contains("FOR k IN @files"),
            "{selected}"
        );
        assert_eq!(selected["bindVars"]["files"], json!([named]));
    }

    /// A file that was chosen again since the person was asked stays, named or not.
    #[tokio::test]
    async fn a_named_file_that_is_chosen_stays() {
        let dir = tempfile::tempdir().unwrap();
        let key = "0a".repeat(16);
        let row = json!({"_key": key, "there": true, "present": true, "name": "a.md",
            "parent": ROOT_KEY, "ext": "md", "route": "document", "size": 5, "link": false,
            "readings": [format!("documents/{key}")]});
        let chosen = json!({"key": "root-include", "node": "root", "rule": "include",
            "patterns": []});
        let mock = Mock::new(vec![
            page_of(json!([chosen])),
            page_of(json!([row])),
            page_of(json!([chosen])),
            page_of(json!([row])),
        ])
        .await;
        let mut params = fixture(&dir);
        params.files = Some(vec![key]);
        let told = forget(&mock.pool, params).await.unwrap();
        assert_eq!(
            (&told["removed"], &told["others"], &told["readings"]),
            (&json!(0), &json!(0), &json!([])),
            "{told}"
        );
    }
}

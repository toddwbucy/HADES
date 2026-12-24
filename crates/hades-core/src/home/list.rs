//! Reading the stored map: pages of rows, the paths of folders, the revision
//! (g13 step 1).
//!
//! Nothing here writes or takes a lock. Text that a caller gave reaches the
//! database only as a bind variable: every query below is put together from
//! constants.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Map as Fields, Value, json};

use super::model::ListParams;
use super::rules::{child_path, entry_of, valid_key};
use super::{
    CONTAINS, FILES, FOLDERS, LIST_DEFAULT_LIMIT, LIST_MAX_LIMIT, LIST_PAGE_BYTES, MAX_BATCH_OPS,
    MAX_DEPTH, ROOT_KEY, STATES, database_error,
};
use crate::db::query::{self, ExecutionTarget};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

const FOLDER: &str = "folder";
const FILE: &str = "file";
const DATE_FIELDS: [&str; 3] = ["first_seen", "mtime", "gone_at"];

/// One page of the map, filtered, with the revision it was read at.
pub async fn list(pool: &ArangoPool, params: ListParams) -> Result<Value, HandlerError> {
    let limit = check(&params)?;
    let mut folder = params.folder.clone();
    if let Some(path) = &params.path {
        match find_path(pool, path).await? {
            Place::Folder(key) => folder = Some(key),
            Place::File { revision, row } => {
                return reply(pool, &params, limit, revision, vec![(FILE, row)]).await;
            }
        }
    }
    let unknown = |key: &str| HandlerError::NodeNotFound(format!("{FOLDERS}/{key}"));
    if let Some(key) = &folder
        && !is_folder_key(key)
    {
        return Err(unknown(key));
    }

    let (aql, bind) = page_query(&params, folder.as_deref(), limit);
    let mut found = one(pool, &aql, &bind).await?;
    if let Some(key) = &folder
        && found["known"] == json!(false)
    {
        return Err(unknown(key));
    }
    // One row more than the page holds, which tells whether another page exists.
    let mut rows = Vec::new();
    for (field, kind) in [("folders", FOLDER), ("files", FILE)] {
        rows.extend(array(found[field].take())?.into_iter().map(|d| (kind, d)));
    }
    rows.truncate(limit + 1);
    let revision = found["revision"].as_u64().unwrap_or(0);
    reply(pool, &params, limit, revision, rows).await
}

/// The path below the home folder of each folder key given, made on read.
///
/// The home folder's own path is `""`, before the first batch too. A key that
/// names no folder has no entry in the result.
pub async fn paths(
    pool: &ArangoPool,
    folders: &[String],
) -> Result<HashMap<String, String>, HandlerError> {
    let mut paths = HashMap::new();
    let mut keys = BTreeSet::new();
    for key in folders {
        if key == ROOT_KEY {
            paths.insert(key.clone(), String::new());
        } else if valid_key(key) {
            keys.insert(key);
        }
    }
    if keys.is_empty() {
        return Ok(paths);
    }
    // One containing edge ends at each folder, so breadth first gives the names
    // from the folder up to the home folder.
    let aql = format!(
        "WITH {FOLDERS} FOR k IN @keys \
           RETURN {{ key: k, names: ( \
             FOR v IN 0..@max_depth INBOUND CONCAT(\"{FOLDERS}/\", k) {CONTAINS} \
               OPTIONS {{ order: \"bfs\" }} \
               RETURN v.name ) }}"
    );
    let bind = json!({"keys": keys, "max_depth": MAX_DEPTH});
    let found = query::query(
        pool,
        &aql,
        Some(&bind),
        None,
        false,
        ExecutionTarget::Reader,
    )
    .await
    .map_err(read_error)?;
    for mut chain in found.results {
        let key = chain["key"].as_str().unwrap_or_default().to_owned();
        // A chain that does not end at the home folder, whose name is empty, is
        // no path. An unknown key gives no chain at all.
        let names: Option<Vec<String>> = serde_json::from_value(chain["names"].take()).ok();
        match names.filter(|names| names.last().is_some_and(String::is_empty)) {
            Some(names) => {
                paths.insert(key, path_of_chain(&names));
            }
            None => tracing::warn!(key, "no way up from this home map folder"),
        }
    }
    Ok(paths)
}

/// The map revision, 0 before the first batch.
pub async fn revision(pool: &ArangoPool) -> Result<u64, HandlerError> {
    let aql = format!("RETURN {}", revision_aql());
    Ok(one(pool, &aql, &json!({})).await?.as_u64().unwrap_or(0))
}

/// A stored row as a reply shows it. Without a folder path it has no `path`.
pub(crate) fn row(kind: &str, stored: Value, folder_path: Option<&str>) -> Value {
    let mut row = stored;
    if let Some(fields) = row.as_object_mut() {
        for hidden in ["_id", "_rev", "entry"] {
            fields.remove(hidden);
        }
        if let Some(folder_path) = folder_path {
            let name = fields.get("name").and_then(Value::as_str).unwrap_or("");
            let path = child_path(folder_path, name);
            fields.insert("path".into(), json!(path));
        }
        fields.insert("kind".into(), json!(kind));
    }
    row
}

/// The path of a folder from the names on the way up, the home folder's empty
/// name among them.
pub(crate) fn path_of_chain(names_upward: &[String]) -> String {
    let names: Vec<&str> = names_upward
        .iter()
        .rev()
        .map(String::as_str)
        .filter(|name| !name.is_empty())
        .collect();
    names.join("/")
}

/// Cut rows to one page, and say whether any were left over.
///
/// `budget` is the size of the page's rows as one JSON array. The first row is
/// always kept: a page without one would give no cursor to go on from.
pub(crate) fn take_page(rows: Vec<Value>, limit: usize, budget: usize) -> (Vec<Value>, bool) {
    let mut used = "[]".len();
    let mut kept = 0;
    for row in rows.iter().take(limit) {
        used += row.to_string().len() + usize::from(kept > 0);
        if kept > 0 && used > budget {
            break;
        }
        kept += 1;
    }
    let more = kept < rows.len();
    let mut page = rows;
    page.truncate(kept);
    (page, more)
}

/// The two parts of a cursor: `folders` or `files`, and the last key of a page.
pub(crate) fn parse_cursor(text: &str) -> Option<(&str, &str)> {
    text.split_once(':')
        .filter(|(part, key)| matches!(*part, "folders" | "files") && valid_key(key))
}

fn cursor_after(row: &Value) -> Option<String> {
    let part = if row["kind"] == FOLDER {
        "folders"
    } else {
        "files"
    };
    Some(format!("{part}:{}", row["_key"].as_str()?))
}

fn is_folder_key(key: &str) -> bool {
    key == ROOT_KEY || valid_key(key)
}

fn read_error(source: ArangoError) -> HandlerError {
    database_error(source, "reading the home map")
}

/// Run a query that returns one value.
async fn one(pool: &ArangoPool, aql: &str, bind: &Value) -> Result<Value, HandlerError> {
    query::query_single(pool, aql, Some(bind), ExecutionTarget::Reader)
        .await
        .and_then(|value| {
            value.ok_or_else(|| ArangoError::Request("a home map read returned no value".into()))
        })
        .map_err(read_error)
}

fn array(value: Value) -> Result<Vec<Value>, HandlerError> {
    match value {
        Value::Array(rows) => Ok(rows),
        _ => Err(read_error(ArangoError::Request(
            "a home map read returned no list".into(),
        ))),
    }
}

/// Refuse what no page can answer, and give the page size.
fn check(params: &ListParams) -> Result<usize, HandlerError> {
    let invalid = |name: &str, reason: String| {
        Err(HandlerError::InvalidParameter {
            name: name.into(),
            reason,
        })
    };
    let limit = params.limit.unwrap_or(LIST_DEFAULT_LIMIT);
    if !(1..=LIST_MAX_LIMIT).contains(&limit) {
        return Err(HandlerError::InvalidLimit {
            limit,
            max: LIST_MAX_LIMIT,
        });
    }
    if params.folder.is_some() && params.path.is_some() {
        return invalid(
            "path",
            "folder and path name the same thing and one call takes one of them".into(),
        );
    }
    for (name, given, known) in [
        ("kind", &params.kind, &[FOLDER, FILE][..]),
        ("state", &params.state, STATES),
        ("date_field", &params.date_field, &DATE_FIELDS[..]),
    ] {
        if given.as_ref().is_some_and(|g| !known.contains(&g.as_str())) {
            return invalid(name, format!("{name} is one of {}", known.join(", ")));
        }
    }
    for (name, given) in [("from", &params.from), ("to", &params.to)] {
        if given.is_some() && params.date_field.is_none() {
            return invalid(
                name,
                format!("{name} bounds the date that date_field names, and this call names none"),
            );
        }
    }
    if let Some(cursor) = &params.cursor
        && parse_cursor(cursor).is_none()
    {
        return invalid(
            "cursor",
            "the cursor is not one this operation returned".into(),
        );
    }
    Ok(limit as usize)
}

/// The revision as an AQL expression, to stand in the query that reads the rows.
fn revision_aql() -> String {
    format!("FIRST(FOR r IN {FOLDERS} FILTER r._key == \"{ROOT_KEY}\" RETURN r.revision)")
}

/// The query for one page, and its bind variables.
///
/// The revision is read in the same query as the rows, and one query reads one
/// snapshot (g13 step 1). The mapper pages the whole map, starts again when two
/// pages name different revisions, and then sends a batch that names this one.
/// `home::apply` refuses a batch only when the stored revision differs, so rows
/// older than the revision they come with would let a batch made from stale rows
/// through.
///
/// The server refuses a bind variable that the query does not use, so each is
/// added together with the text that names it.
fn page_query(params: &ListParams, folder: Option<&str>, limit: usize) -> (String, Value) {
    let cursor = params.cursor.as_deref().and_then(parse_cursor);
    let files_only = params.ext.is_some()
        || params.state.is_some()
        || params.date_field.as_deref() == Some("mtime");
    let read_folders = params.kind.as_deref() != Some(FILE)
        && !files_only
        && !cursor.is_some_and(|(part, _)| part == "files");
    let read_files = params.kind.as_deref() != Some(FOLDER);
    // A folder cannot match a filter about files, so a call may ask for neither.
    let reads = read_folders || read_files;

    let mut bind = Fields::new();
    // Everything below the home folder is the whole map, and reading that in key
    // order needs no walk.
    let below = params.below == Some(true);
    let folder = folder.filter(|key| !(below && *key == ROOT_KEY));
    let (with, source, inside) = match folder {
        Some(key) if below && reads => {
            bind.insert("start".into(), json!(format!("{FOLDERS}/{key}")));
            bind.insert("max_depth".into(), json!(MAX_DEPTH));
            (
                format!("WITH {FOLDERS}, {FILES} "),
                Some(format!("1..@max_depth OUTBOUND @start {CONTAINS}")),
                "",
            )
        }
        Some(_) => (String::new(), None, " FILTER d.parent == @folder"),
        None => (String::new(), None, ""),
    };
    // The home folder is there before its row is: the first batch makes the row.
    let known = match folder {
        Some(key) => {
            bind.insert("folder".into(), json!(key));
            format!(
                "(@folder == \"{ROOT_KEY}\" \
                 OR LENGTH(FOR d IN {FOLDERS} FILTER d._key == @folder RETURN 1) > 0)"
            )
        }
        None => "true".into(),
    };

    let mut filters = String::new();
    let mut file_filters = String::new();
    if reads {
        // An empty text is part of every name.
        if let Some(name) = params.name.as_deref().filter(|name| !name.is_empty()) {
            // CONTAINS and not LIKE, which reads `%`, `_` and `\` as a pattern.
            filters.push_str(" FILTER CONTAINS(LOWER(d.name), LOWER(@name))");
            bind.insert("name".into(), json!(name));
        }
        if let Some(field) = &params.date_field {
            // A row without the date sorts before every text, so `to` alone
            // would let it in.
            filters.push_str(" FILTER d.@date != null");
            bind.insert("date".into(), json!(field));
            for (name, given, test) in [("from", &params.from, ">="), ("to", &params.to, "<")] {
                if let Some(time) = given {
                    filters.push_str(&format!(" FILTER d.@date {test} @{name}"));
                    bind.insert(name.into(), json!(time));
                }
            }
        }
    }
    if read_files {
        if let Some(ext) = &params.ext {
            // Stored in lowercase, see `rules::ext_of`.
            file_filters.push_str(" FILTER d.ext == @ext");
            bind.insert("ext".into(), json!(ext.to_lowercase()));
        }
        if let Some(state) = &params.state {
            file_filters.push_str(" FILTER d.state == @state");
            bind.insert("state".into(), json!(state));
        }
    }

    let mut part = |read: bool, collection: &str, name: &str, own: &str| {
        if !read {
            return "[]".to_owned();
        }
        bind.insert("n".into(), json!(limit + 1));
        let (from, only) = match &source {
            Some(walk) => (
                walk.as_str(),
                format!(" FILTER IS_SAME_COLLECTION(\"{collection}\", d)"),
            ),
            None => (collection, String::new()),
        };
        let after = match cursor {
            Some((part, key)) if part == name => {
                bind.insert("after".into(), json!(key));
                " FILTER d._key > @after"
            }
            _ => "",
        };
        format!(
            "(FOR d IN {from}{only}{inside}{own}{filters}{after} \
             SORT d._key LIMIT @n RETURN d)"
        )
    };
    let folders = part(
        read_folders,
        FOLDERS,
        "folders",
        &format!(" FILTER d._key != \"{ROOT_KEY}\""),
    );
    let files = part(
        read_files,
        FILES,
        "files",
        // No file is read while folders fill the page.
        &format!(" FILTER LENGTH(folders) < @n{file_filters}"),
    );
    let revision = revision_aql();
    let aql = format!(
        "{with}LET revision = {revision} LET known = {known} \
         LET folders = {folders} LET files = {files} \
         RETURN {{revision, known, folders, files}}"
    );
    (aql, Value::Object(bind))
}

/// What a path names.
enum Place {
    Folder(String),
    File { revision: u64, row: Value },
}

/// Follow a path from the home folder down, one indexed read for each part.
///
/// The walk ends at the first part that names no row, so a long path that leads
/// nowhere costs no more than the part of it that exists.
async fn find_path(pool: &ArangoPool, path: &str) -> Result<Place, HandlerError> {
    let mut folder = ROOT_KEY.to_owned();
    if path.is_empty() {
        return Ok(Place::Folder(folder));
    }
    let mut parts = path.split('/').peekable();
    while let Some(part) = parts.next() {
        // Only a present row has an `entry`. The file comes with the revision of
        // the same moment, for the reason given at `page_query`.
        let files = if parts.peek().is_none() {
            format!("(FOR d IN {FILES} FILTER d.entry == @entry RETURN d)")
        } else {
            "[]".into()
        };
        let revision = revision_aql();
        let aql = format!(
            "LET folders = (FOR d IN {FOLDERS} FILTER d.entry == @entry \
               RETURN KEEP(d, \"_key\", \"name\")) \
             LET files = {files} LET revision = {revision} \
             RETURN {{revision, folders, files}}"
        );
        let bind = json!({"entry": entry_of(&folder, part)});
        let mut found = one(pool, &aql, &bind).await?;
        // Compared here once more: an index may order text by language rules,
        // and two spellings of one accented letter are two names on Linux.
        let mut named = |field: &str| -> Result<Option<Value>, HandlerError> {
            let rows = array(found[field].take())?;
            Ok(rows.into_iter().find(|row| row["name"] == part))
        };
        if let Some(row) = named("folders")? {
            folder = row["_key"].as_str().unwrap_or_default().to_owned();
        } else if let Some(row) = named("files")? {
            let revision = found["revision"].as_u64().unwrap_or(0);
            return Ok(Place::File { revision, row });
        } else {
            return Err(HandlerError::NodeNotFound(format!(
                "home map row at path '{path}'"
            )));
        }
    }
    Ok(Place::Folder(folder))
}

/// Make the reply from stored rows that were read together with `revision`.
///
/// The paths come from a second query, so a folder moved in between shows its
/// new path beside the older revision. The mapper asks for no paths.
async fn reply(
    pool: &ArangoPool,
    params: &ListParams,
    limit: usize,
    revision: u64,
    stored: Vec<(&'static str, Value)>,
) -> Result<Value, HandlerError> {
    let parent = |row: &Value| row["parent"].as_str().unwrap_or_default().to_owned();
    let paths = if params.paths == Some(false) {
        HashMap::new()
    } else {
        let parents: BTreeSet<String> = stored.iter().map(|(_, row)| parent(row)).collect();
        let parents: Vec<String> = parents.into_iter().collect();
        self::paths(pool, &parents).await?
    };
    let rows = stored
        .into_iter()
        .map(|(kind, stored)| {
            let folder_path = paths.get(&parent(&stored)).map(String::as_str);
            row(kind, stored, folder_path)
        })
        .collect();
    let (rows, more) = take_page(rows, limit, LIST_PAGE_BYTES);
    let next = rows.last().filter(|_| more).and_then(cursor_after);
    Ok(json!({
        "revision": revision,
        "rows": rows,
        "next": next,
        "limits": {"batch_ops": MAX_BATCH_OPS, "list_limit": LIST_MAX_LIMIT},
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn take_page_stops_at_the_byte_budget_and_keeps_one_row_at_least() {
        // Each row is 10 bytes: `{"a":1234}`.
        let rows = |n: usize| vec![json!({"a": 1234}); n];
        let size = |rows: &[Value]| serde_json::to_string(rows).unwrap().len();

        let (page, more) = take_page(rows(5), 10, 1_000);
        assert_eq!((page.len(), more), (5, false));
        // The limit, met exactly and passed.
        let (page, more) = take_page(rows(5), 5, 1_000);
        assert_eq!((page.len(), more), (5, false));
        let (page, more) = take_page(rows(5), 4, 1_000);
        assert_eq!((page.len(), more), (4, true));
        // Three rows are 34 bytes, the brackets and commas counted.
        assert_eq!(size(&rows(3)), 34);
        let (page, more) = take_page(rows(5), 10, 34);
        assert_eq!((page.len(), more), (3, true));
        let (page, more) = take_page(rows(5), 10, 33);
        assert_eq!((page.len(), more), (2, true));
        // One row is larger than the budget.
        let (page, more) = take_page(rows(2), 10, 1);
        assert_eq!((page.len(), more), (1, true));
        let (page, more) = take_page(rows(1), 10, 1);
        assert_eq!((page.len(), more), (1, false));
        let (page, more) = take_page(vec![], 10, 1);
        assert_eq!((page.len(), more), (0, false));
    }

    #[test]
    fn a_cursor_round_trips_and_a_bad_one_is_refused() {
        for (kind, part) in [(FOLDER, "folders"), (FILE, "files")] {
            let cursor = cursor_after(&json!({"kind": kind, "_key": KEY})).unwrap();
            assert_eq!(cursor, format!("{part}:{KEY}"));
            assert_eq!(parse_cursor(&cursor), Some((part, KEY)));
        }
        for bad in [
            "".to_string(),
            KEY.to_string(),
            "folders:".to_string(),
            "folders:root".to_string(),
            format!("folder:{KEY}"),
            format!("files:{KEY}0"),
            format!("files:{KEY}:"),
            format!(" files:{KEY}"),
        ] {
            assert_eq!(parse_cursor(&bad), None, "{bad:?}");
            let params = ListParams {
                cursor: Some(bad),
                ..Default::default()
            };
            assert_eq!(
                check(&params).unwrap_err().to_string(),
                "invalid parameter 'cursor': the cursor is not one this operation returned"
            );
        }
    }

    #[test]
    fn a_chain_of_names_becomes_a_path() {
        let path = |names: &[&str]| {
            let names: Vec<String> = names.iter().map(|name| name.to_string()).collect();
            path_of_chain(&names)
        };
        assert_eq!(path(&["c d", "b", "a", ""]), "a/b/c d");
        assert_eq!(path(&[""]), "");
    }

    #[test]
    fn rows_match_the_reply_fixture() {
        let reply: Value =
            serde_json::from_str(include_str!("../../testdata/home/list_reply.json")).unwrap();
        let rows = reply["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        for expected in rows {
            // The fixture is a reply, so the stored row is made from it.
            let (kind, name) = (
                expected["kind"].as_str().unwrap(),
                expected["name"].as_str().unwrap(),
            );
            let folder_path = expected["path"]
                .as_str()
                .unwrap()
                .strip_suffix(name)
                .unwrap()
                .trim_end_matches('/');
            let mut stored = expected.clone();
            let fields = stored.as_object_mut().unwrap();
            fields.remove("kind");
            fields.remove("path");
            let key = expected["_key"].as_str().unwrap();
            fields.insert("_id".into(), json!(format!("home_{kind}s/{key}")));
            fields.insert("_rev".into(), json!("_kF2a---"));
            let entry = entry_of(expected["parent"].as_str().unwrap(), name);
            fields.insert("entry".into(), json!(entry));

            assert_eq!(&row(kind, stored.clone(), Some(folder_path)), expected);
            let mut without = expected.clone();
            without.as_object_mut().unwrap().remove("path");
            assert_eq!(row(kind, stored, None), without);
        }
        let last = cursor_after(&rows[3]).unwrap();
        assert_eq!(reply["next"], json!(last));
    }

    #[test]
    fn parameters_out_of_their_lists_are_refused_with_their_names() {
        let text = |params: Value| {
            let params: ListParams = serde_json::from_value(params).unwrap();
            check(&params).unwrap_err().to_string()
        };
        for (params, refusal) in [
            (json!({"limit": 0}), "limit must be 1..=2000, got 0"),
            (json!({"limit": 2001}), "limit must be 1..=2000, got 2001"),
            (
                json!({"folder": KEY, "path": ""}),
                "invalid parameter 'path': folder and path name the same thing and one call \
                 takes one of them",
            ),
            (
                json!({"kind": "folders"}),
                "invalid parameter 'kind': kind is one of folder, file",
            ),
            (
                json!({"state": "new"}),
                "invalid parameter 'state': state is one of mapped, current, drifted, gone",
            ),
            (
                json!({"date_field": "btime"}),
                "invalid parameter 'date_field': date_field is one of first_seen, mtime, gone_at",
            ),
            (
                json!({"from": "2026"}),
                "invalid parameter 'from': from bounds the date that date_field names, \
                 and this call names none",
            ),
            (
                json!({"to": "2026"}),
                "invalid parameter 'to': to bounds the date that date_field names, \
                 and this call names none",
            ),
        ] {
            assert_eq!(text(params), refusal);
        }
        let check = |params: Value| check(&serde_json::from_value(params).unwrap()).unwrap();
        assert_eq!(check(json!({})), 1_000);
        assert_eq!(check(json!({"limit": 1})), 1);
        assert_eq!(check(json!({"limit": 2000})), 2_000);
    }

    /// The server refuses a query that names a variable it was not given, and
    /// one that was given a variable it does not name.
    #[test]
    fn a_page_query_names_exactly_the_variables_it_binds() {
        let options = |name: &str, values: &[Value]| -> Vec<(String, Option<Value>)> {
            std::iter::once(None)
                .chain(values.iter().cloned().map(Some))
                .map(|value| (name.to_owned(), value))
                .collect()
        };
        let mut calls = vec![json!({})];
        for choices in [
            options("below", &[json!(true)]),
            options("kind", &[json!(FOLDER), json!(FILE)]),
            options("name", &[json!(""), json!("@a%_\\\"")]),
            options("ext", &[json!("MD")]),
            options("state", &[json!("mapped")]),
            options("date_field", &[json!("mtime"), json!("gone_at")]),
            options("from", &[json!("2026")]),
            options("to", &[json!("2027")]),
            options(
                "cursor",
                &[
                    json!(format!("folders:{KEY}")),
                    json!(format!("files:{KEY}")),
                ],
            ),
        ] {
            calls = calls
                .iter()
                .flat_map(|call| {
                    choices.iter().map(move |(name, value)| {
                        let mut call = call.clone();
                        if let Some(value) = value {
                            call[name] = value.clone();
                        }
                        call
                    })
                })
                .collect();
        }
        for call in calls {
            let params: ListParams = serde_json::from_value(call.clone()).unwrap();
            if check(&params).is_err() {
                continue;
            }
            for folder in [None, Some(ROOT_KEY), Some(KEY)] {
                let (aql, bind) = page_query(&params, folder, 10);
                let named: BTreeSet<&str> = aql
                    .split('@')
                    .skip(1)
                    .map(|rest| {
                        let end = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                        &rest[..end.unwrap_or(rest.len())]
                    })
                    .collect();
                let bound: BTreeSet<&str> = bind
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect();
                assert_eq!(named, bound, "{call} {folder:?}: {aql}");
                assert_eq!(aql.matches('(').count(), aql.matches(')').count(), "{aql}");
            }
        }
    }

    #[test]
    fn a_page_query_reads_only_the_kinds_the_call_can_return() {
        let reads = |params: Value, folder: Option<&str>| {
            let params: ListParams = serde_json::from_value(params).unwrap();
            let (aql, _) = page_query(&params, folder, 10);
            (
                !aql.contains("LET folders = []"),
                !aql.contains("LET files = []"),
                aql.contains("OUTBOUND"),
            )
        };
        assert_eq!(reads(json!({}), None), (true, true, false));
        assert_eq!(reads(json!({"kind": "folder"}), None), (true, false, false));
        for files_only in [
            json!({"kind": "file"}),
            json!({"ext": ""}),
            json!({"state": "gone"}),
            json!({"date_field": "mtime"}),
            json!({"cursor": format!("files:{KEY}")}),
        ] {
            assert_eq!(reads(files_only, None), (false, true, false));
        }
        let below = json!({"below": true});
        assert_eq!(reads(below.clone(), Some(KEY)), (true, true, true));
        // Everything below the home folder is the whole map.
        assert_eq!(reads(below.clone(), Some(ROOT_KEY)), (true, true, false));
        assert_eq!(reads(below, None), (true, true, false));
    }
}

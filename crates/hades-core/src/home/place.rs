//! From a reading back to its file in the home folder (g13 step 3).
//!
//! A reading is keyed by the map and stores no place, so a renamed folder changes no
//! reading. Whoever shows one, a picture or a hit of a search, asks here where its
//! file is now.

use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path};

use serde_json::{Value, json};

use super::choose::choices;
use super::covered::{Upload, above, upload_of};
use super::files::{MapKey, UserFiles};
use super::list::{SERVER_BYTES, read_error};
use super::reading::DOCUMENTS;
use super::rules::valid_key;
use super::view::NamedCopy;
use super::{COLLECTION_NOT_FOUND, FILES, MAX_NAME_BYTES, READING};
use crate::db::collections::CODEBASE;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// The text of all places in one reply of a search.
pub const PLACE_BYTES: usize = 256 * 1024;
/// The folders whose paths are asked for together: 256 KiB at the most.
const FOLDERS_AT_ONCE: usize = 64;

/// The mapped file behind one reading, found by the id of the reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub file: String,
    pub name: String,
    pub ext: String,
    pub present: bool,
    /// Whether a choice covers it and an upload would take it.
    pub chosen: bool,
    /// The place in the home folder. A file that is gone has its last one.
    pub place: Option<String>,
}

/// The files that lead to these readings, at most `most` of them. Where two files name
/// one reading, the present one comes first. A code row says itself whose it is: at one
/// place there can be one file after another.
async fn files_of(
    pool: &ArangoPool,
    readings: &BTreeSet<&str>,
    most: usize,
) -> Result<Vec<Value>, ArangoError> {
    let aql = format!(
        "FOR e IN {READING} FILTER e._to IN @ids AND e.leaving != true \
           LET d = DOCUMENT(e._from) FILTER d != null AND IS_SAME_COLLECTION(\"{FILES}\", d) \
           FILTER NOT STARTS_WITH(e._to, \"{code}/\") OR DOCUMENT(e._to).home_file == d._key \
           SORT d.present DESC, d._key LIMIT @most \
           RETURN {{reading: e._to, _key: d._key, \
             name: IS_STRING(d.name) ? LEFT(d.name, {}) : null, \
             parent: IS_STRING(d.parent) ? LEFT(d.parent, 33) : null, \
             ext: IS_STRING(d.ext) ? LEFT(d.ext, 33) : null, \
             route: IS_STRING(d.route) ? LEFT(d.route, 33) : null, \
             size: IS_NUMBER(d.size) ? d.size : null, link: d.link != false, \
             present: d.present == true}}",
        MAX_NAME_BYTES + 1,
        code = CODEBASE.files,
    );
    let limits = FoldLimits {
        batch_size: 100,
        response_bytes: 1024 * 1024,
        max_rows: most as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    let bind = json!({"ids": readings, "most": most});
    query::query_fold(pool, &aql, bind, limits, Vec::new(), keep, ()).await
}

/// The place of a file, `None` for one that would lead out of the home folder. No walk
/// stores such a name, but a row can be written by hand, and agents get this text.
fn joined(folder: &str, name: &str) -> Option<String> {
    let place = if folder.is_empty() {
        name.into()
    } else {
        format!("{folder}/{name}")
    };
    let inside = |part| matches!(part, Component::Normal(_) | Component::CurDir);
    Path::new(&place).components().all(inside).then_some(place)
}

/// The file that the document `document` was read from. `None` when no file of the map
/// leads to it.
pub async fn source_of(pool: &ArangoPool, document: &str) -> Result<Option<Source>, HandlerError> {
    let found = files_of(pool, &BTreeSet::from([document]), 1).await;
    let Some(row) = found.map_err(read_error)?.pop() else {
        return Ok(None);
    };
    let text = |field: &str| row[field].as_str().unwrap_or_default().to_owned();
    let (parent, name) = (text("parent"), text("name"));
    let folders = BTreeSet::from([parent.clone()]);
    let choices = choices(pool).await?;
    let ways = above(pool, &folders, &choices).await?;
    let chosen = matches!(
        upload_of(&row, ways.get(&parent), &choices),
        Upload::Wanted | Upload::Kept
    );
    let paths = super::paths(pool, std::slice::from_ref(&parent)).await?;
    Ok(Some(Source {
        file: text("_key"),
        ext: text("ext"),
        present: row["present"] == true,
        chosen,
        place: paths.get(&parent).and_then(|folder| joined(folder, &name)),
        name,
    }))
}

impl Source {
    /// Why the backend has no copy of this file.
    pub(crate) fn why_no_copy(&self) -> &'static str {
        if !self.present {
            "the backend holds no copy, because its file is gone from the home folder"
        } else if self.chosen {
            // The stamp of a lost copy is taken off at the start of the daemon, and until
            // then an upload skips the file.
            "the backend holds no copy, though the file is chosen. An upload brings one, for a \
             copy that was lost only after the next start of the daemon"
        } else {
            "the backend holds no copy, because no choice covers its file"
        }
    }

    /// The kept copy under a name with the file's extension, by which the extractor
    /// tells what it is. The name goes when the answer is dropped. `Err` when the
    /// user's folder cannot be used, or is not the one of this database.
    pub(crate) async fn copy(
        &self,
        pool: &ArangoPool,
        files: Option<&UserFiles>,
    ) -> Result<Option<NamedCopy>, ()> {
        let files = files.filter(|files| files.belongs_to(pool.database()));
        let (Some(files), Some(key)) = (files.cloned(), MapKey::parse(&self.file)) else {
            return Err(());
        };
        let ext = self.ext.clone();
        let named = tokio::task::spawn_blocking(move || files.named_copy(&key, &ext)).await;
        match named {
            Ok(Ok(copy)) => Ok(copy),
            Ok(Err(error)) => {
                tracing::warn!(%error, "a kept copy could not be opened for a picture");
                Err(())
            }
            Err(_) => Err(()),
        }
    }
}

/// Whether the row can have been read from a file of a home map. Most databases have
/// no map, and a search there makes no query for one.
///
/// Such a document has the key of its file. A code file has a key that tells nothing,
/// but its row names the file in `home_file`, and the search brings that along. The
/// name is taken off the row here: only the map says which file it is now.
fn may_be_mapped(row: &mut Value, collection: &str) -> bool {
    let named = row.as_object_mut().and_then(|row| row.remove("home_file"));
    let is_key = |value: Option<&Value>| value.and_then(Value::as_str).is_some_and(valid_key);
    is_key(named.as_ref()) || (collection == DOCUMENTS && is_key(row.get("parent_key")))
}

/// Add `home_file` and `source_rel` to the rows whose `parent_key` is a reading in
/// `collection`, best first, until [`PLACE_BYTES`] are used. A later row keeps its
/// `home_file` and has `source_rel: null`.
///
/// The answer is `ok`, `cut` when the budget ended it, `absent` when no row can be of a
/// home map or the database has none, or `failed`. A search never fails for its places.
pub(crate) async fn add_places(
    pool: &ArangoPool,
    mut rows: Vec<&mut Value>,
    collection: &str,
) -> &'static str {
    rows.retain_mut(|row| may_be_mapped(row, collection));
    if rows.is_empty() {
        return "absent";
    }
    match places(pool, rows, collection).await {
        Ok(false) => "ok",
        Ok(true) => "cut",
        Err(HandlerError::Query {
            source:
                ArangoError::Api {
                    error_num: COLLECTION_NOT_FOUND,
                    ..
                },
            ..
        }) => "absent",
        Err(error) => {
            tracing::warn!(%error, "the places of search hits could not be read");
            "failed"
        }
    }
}

async fn places(
    pool: &ArangoPool,
    mut rows: Vec<&mut Value>,
    collection: &str,
) -> Result<bool, HandlerError> {
    let ids: Vec<Option<String>> = rows
        .iter()
        .map(|row| {
            let key = row["parent_key"].as_str()?;
            Some(format!("{collection}/{key}"))
        })
        .collect();
    let wanted: BTreeSet<&str> = ids.iter().flatten().map(String::as_str).collect();
    // A reading has one file, and two only while a place changes hands.
    let most = wanted.len() * 2;
    let found = files_of(pool, &wanted, most).await.map_err(read_error)?;
    let mut files: HashMap<&str, &Value> = HashMap::new();
    for file in &found {
        files
            .entry(file["reading"].as_str().unwrap_or_default())
            .or_insert(file);
    }
    let file_of = |i: usize| ids[i].as_deref().and_then(|id| files.get(id).copied());
    let parent_of = |file: &Value| file["parent"].as_str().unwrap_or_default().to_owned();

    let (mut held, mut cut) = (0, false);
    let mut known: HashMap<String, Option<String>> = HashMap::new();
    for i in 0..rows.len() {
        let Some(file) = file_of(i) else { continue };
        let parent = parent_of(file);
        if !known.contains_key(&parent) && !cut {
            // The folders of the next rows, so that one group serves many of them.
            let mut group = BTreeSet::new();
            for next in (i..rows.len()).filter_map(file_of) {
                let folder = parent_of(next);
                if !known.contains_key(&folder) {
                    group.insert(folder);
                }
                if group.len() == FOLDERS_AT_ONCE {
                    break;
                }
            }
            let group: Vec<String> = group.into_iter().collect();
            let mut paths = super::paths(pool, &group).await?;
            for folder in group {
                let path = paths.remove(&folder);
                known.insert(folder, path);
            }
        }
        let name = file["name"].as_str().unwrap_or_default();
        let folder = known.get(&parent).cloned().flatten();
        let mut place = folder.filter(|_| !cut).and_then(|path| joined(&path, name));
        if let Some(text) = &place {
            if held + text.len() > PLACE_BYTES {
                (place, cut) = (None, true);
            } else {
                held += text.len();
            }
        }
        rows[i]["home_file"] = file["_key"].clone();
        rows[i]["source_rel"] = json!(place);
    }
    Ok(cut)
}

/// Take places off these rows, the last ones first, until the text of the rows is `over`
/// bytes shorter. A row keeps its `home_file` as long as that is enough.
pub(crate) fn drop_places(mut rows: Vec<&mut Value>, mut over: usize) {
    let size = |row: &Value| row.to_string().len();
    rows.retain(|row| row.get("home_file").is_some());
    for whole in [false, true] {
        for row in rows.iter_mut().rev() {
            if over == 0 {
                return;
            }
            let before = size(row);
            match row.as_object_mut() {
                Some(fields) if whole => {
                    fields.remove("home_file");
                    fields.remove("source_rel");
                }
                _ => row["source_rel"] = Value::Null,
            }
            over = over.saturating_sub(before.saturating_sub(size(row)));
        }
    }
}

/// [`add_places`] for the tests against a real server.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub async fn add_places_for_test(
    pool: &ArangoPool,
    rows: &mut [Value],
    collection: &str,
) -> &'static str {
    add_places(pool, rows.iter_mut().collect(), collection).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    /// A search in a database without a map makes no query for its places.
    #[tokio::test]
    async fn rows_that_no_map_file_can_have_cost_no_query() {
        let mock = Mock::new(vec![]).await;
        let paper = json!({"parent_key": "2501_12345", "score": 1.0});
        let code = json!({"parent_key": format!("f2_a_py__{}", "0a".repeat(32))});
        for (collection, row) in [(DOCUMENTS, paper), ("codebase_files", code)] {
            // As the search brings it: the row of the hit names no file.
            let mut hit = row.clone();
            hit["home_file"] = Value::Null;
            assert_eq!(
                add_places(&mock.pool, vec![&mut hit], collection).await,
                "absent"
            );
            assert_eq!(hit, row);
        }
        assert_eq!(add_places(&mock.pool, vec![], DOCUMENTS).await, "absent");
    }

    #[tokio::test]
    async fn a_failed_lookup_leaves_the_rows_as_they_are() {
        let key = "0a".repeat(16);
        for (status, number, state) in [(404, 1203, "absent"), (500, 4, "failed")] {
            let body = json!({"error": true, "code": status, "errorNum": number,
                "errorMessage": "x"});
            let reply = Reply {
                status,
                ..Reply::page(body)
            };
            let mut mock = Mock::new(vec![reply]).await;
            let paper = json!({"parent_key": "2501_12345"});
            // One of another row's file, and that file is not in the answer.
            let mut hits = [json!({"parent_key": key}), paper.clone()];
            let told = add_places(&mock.pool, hits.iter_mut().collect(), DOCUMENTS).await;
            assert_eq!(told, state);
            assert_eq!(hits, [json!({"parent_key": key}), paper]);
            // Only the row that can be of a map is asked for.
            let sent = mock.event("POST cursor").await;
            assert_eq!(sent["bindVars"]["ids"], json!([format!("documents/{key}")]));
        }
    }

    /// A name that was put there by hand can hold what no walk stores.
    #[test]
    fn a_place_never_leaves_the_home_folder() {
        assert_eq!(joined("Papers", "a.md"), Some("Papers/a.md".into()));
        assert_eq!(joined("", "a..md"), Some("a..md".into()));
        for (folder, name) in [
            ("", "/etc/passwd"),
            ("", ".."),
            ("Papers", "../../x"),
            ("..", "x"),
            ("Papers/../..", "x"),
        ] {
            assert_eq!(joined(folder, name), None, "{folder} {name}");
        }
    }

    #[test]
    fn places_make_room_from_the_last_row_on() {
        let row = |n: usize| {
            json!({"text": "t", "home_file": format!("{n:032x}"),
                "source_rel": "\u{1}".repeat(100)})
        };
        let other = json!({"text": "of no map", "source_rel": "x/y"});
        let dropped = |over: usize| {
            let mut rows = [row(1), other.clone(), row(2)];
            let size = |rows: &[Value]| json!(rows).to_string().len();
            let before = size(&rows);
            drop_places(rows.iter_mut().collect(), over);
            assert!(before - size(&rows) >= over, "{over}");
            assert_eq!(rows[1], other);
            [0, 2].map(|at: usize| {
                (
                    rows[at]["source_rel"].is_string(),
                    rows[at].get("home_file").is_some(),
                )
            })
        };
        assert_eq!(dropped(0), [(true, true), (true, true)]);
        // As JSON each of these characters is six bytes.
        assert_eq!(dropped(500), [(true, true), (false, true)]);
        assert_eq!(dropped(700), [(false, true), (false, true)]);
        assert_eq!(dropped(1_250), [(false, true), (false, false)]);
    }

    /// The row can still say that a lost copy is held, and then an upload skips the file.
    #[test]
    fn a_lost_copy_is_not_promised_for_the_next_upload() {
        let mut source = Source {
            file: "0a".repeat(16),
            name: "a.md".into(),
            ext: "md".into(),
            present: true,
            chosen: true,
            place: None,
        };
        let told = source.why_no_copy();
        assert!(
            !told.contains("next upload") && told.contains("next start"),
            "{told}"
        );
        source.chosen = false;
        assert!(source.why_no_copy().contains("no choice"));
    }

    #[test]
    fn a_code_hit_is_known_by_the_file_that_its_row_names() {
        let mut hit = json!({"parent_key": "f2_a", "home_file": "0a".repeat(16)});
        assert!(may_be_mapped(&mut hit, "codebase_files"));
        assert_eq!(hit, json!({"parent_key": "f2_a"}));
    }
}

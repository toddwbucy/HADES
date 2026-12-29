//! Taking the name of a removed code file out of what other rows say about it (g13
//! step 3).
//!
//! The key of a code file holds the first 32 characters of its place, and the keys of
//! its symbols, chunks and edges begin with that key. So a row that somebody made about
//! such a file keeps a part of its name after the reading is gone: a link, an entry of
//! a workspace, a proposal of a guided reading.
//!
//! Nothing that somebody made is deleted for it. Each such key becomes `removed_` and
//! 32 random characters. A hash of the old key would not do, because whoever guesses the
//! place could compute it. The same old key gets the same new one within one call, so
//! links that ended at one symbol still end at one place.
//!
//! The key of a code file ends with a whole SHA-256, so a text that holds it is about
//! that file and no other. The key of a link can hold a part of it that was cut off: see
//! [`Names::cut_key`]. Free text that names the file in another way is not found. The
//! documents of the map have random keys, which say nothing.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use super::choose::statement;
use super::fault::{Fault, fixed_text};
use super::history;
use super::links::{EDGES, GONE, is_authored};
use super::list::{SERVER_BYTES, read_error};
use super::{Stop, in_transaction};
use crate::db::collections::CODEBASE;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool, crud};
use crate::dispatch::HandlerError;
use crate::workspace;

/// Rows that are read and written together. One request stores rows of up to 2 MiB, and
/// a transaction holds 32 MiB of changes, the old rows and the new ones.
pub(super) const ROWS_AT_ONCE: usize = 4;
const ROWS_BYTES: usize = 16 * 1024 * 1024;
/// Keys that one look at a collection gives.
const KEYS_AT_ONCE: usize = 1_000;
/// Files whose names are looked for together.
const FILES_AT_ONCE: usize = 50;
/// What each key of a code file begins with.
const CODE_KEY: &str = "f2_";

/// The keys of removed code files, and what stands for each key that was found.
#[derive(Debug, Clone, Default)]
pub(super) struct Names {
    files: Vec<String>,
    new: HashMap<String, String>,
}

impl Names {
    fn stand_in(&mut self, key: &str) -> String {
        self.new
            .entry(key.to_owned())
            .or_insert_with(|| format!("removed_{:032x}", rand::random::<u128>()))
            .clone()
    }

    /// The text without these files' keys, `None` when it has none.
    fn text(&mut self, text: &str) -> Option<String> {
        // What `keys::symbol_key` and the keys made from it consist of.
        let of_key = |c: char| c.is_ascii_alphanumeric() || "_-.@+=;$!*%".contains(c);
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = self.files.iter().filter_map(|key| rest.find(key)).min() {
            let end = rest[at..]
                .find(|c| !of_key(c))
                .map_or(rest.len(), |len| at + len);
            out.push_str(&rest[..at]);
            out.push_str(&self.stand_in(&rest[at..end]));
            rest = &rest[end..];
        }
        (!out.is_empty()).then(|| out + rest)
    }

    fn clean(&mut self, value: &mut Value) {
        match value {
            Value::String(text) => {
                if let Some(clean) = self.text(text) {
                    *text = clean;
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| self.clean(item)),
            Value::Object(fields) => {
                for (name, mut value) in std::mem::take(fields) {
                    self.clean(&mut value);
                    fields.insert(self.text(&name).unwrap_or(name), value);
                }
            }
            _ => {}
        }
    }

    /// The row without these names, as it is stored. `None` for a row that has none.
    pub(super) fn cleaned(&mut self, row: &Value) -> Option<Value> {
        let mut old = row.clone();
        // One is made from the key, and the other is the database's.
        let fields = old.as_object_mut()?;
        fields.remove("_id");
        fields.remove("_rev");
        let mut new = old.clone();
        self.clean(&mut new);
        for end in ["_from", "_to"] {
            if new[end] != old[end]
                && let (Some(key), Some(end)) = (new["_key"].as_str(), old[end].as_str())
                && let Some(key) = self.cut_key(key, end)
            {
                new["_key"] = json!(key);
            }
        }
        (new != old).then_some(new)
    }

    /// Another key for a link whose own key holds the start of the key of its end `end`,
    /// as `keys::compliance_edge_key` makes them: it cuts what can be read at 40
    /// characters. The short hash behind it goes too, because it is of the same names.
    ///
    /// Such a key is looked for from now on, because an entry of a workspace can point at
    /// the link.
    fn cut_key(&mut self, key: &str, end: &str) -> Option<String> {
        let (_, end) = end.split_once('/')?;
        let shared = |at: usize| {
            let both = key[at..].bytes().zip(end.bytes());
            both.take_while(|(a, b)| a == b).count()
        };
        let (at, _) = key
            .match_indices(CODE_KEY)
            .find(|(at, _)| shared(*at) > CODE_KEY.len())?;
        let cut = key[at..].to_owned();
        let new = format!("{}{}", &key[..at], self.stand_in(&cut));
        self.files.push(cut);
        Some(new)
    }

    /// For [`HOLDS`]. The keys have letters, digits, `_` and `-`, and those cut from them
    /// what a key can have beside.
    pub(super) fn pattern(&self) -> String {
        let mut pattern = String::new();
        for (n, key) in self.files.iter().enumerate() {
            if n > 0 {
                pattern.push('|');
            }
            for c in key.chars() {
                if !c.is_ascii_alphanumeric() && c != '_' && c != '-' {
                    pattern.push('\\');
                }
                pattern.push(c);
            }
        }
        pattern
    }
}

/// Whether the row `d` holds one of the names anywhere. One expression over the row
/// alone, so that the server tests each row while it scans, and collects no large rows.
pub(super) const HOLDS: &str = "REGEX_TEST(JSON_STRINGIFY(d), @names)";

/// Take the names of these removed code files out of every row that HADES wrote for
/// somebody. Ids of other collections are left out: their keys say nothing.
///
/// For ids whose rows are gone: another file can have the place of a removed one, and
/// then its links are its own.
///
/// It can be called again for the same files. So whoever removes a row keeps its id on
/// the edge of its file until this went well. An error at one row does not keep it from
/// the others, and the first one is given back.
pub async fn forget_names(pool: &ArangoPool, ids: &[String]) -> Result<(), HandlerError> {
    let code = format!("{}/", CODEBASE.files);
    let files: Vec<&str> = ids
        .iter()
        .filter_map(|id| id.strip_prefix(&code))
        // Never an empty text or a short one, which would be in every row.
        .filter(|key| key.len() > 64)
        .collect();
    if files.is_empty() {
        return Ok(());
    }
    let collections = crud::list_collections(pool, true)
        .await
        .map_err(read_error)?;
    let exists = |name: &str| collections.iter().any(|one| one.name == name);
    let entries = [workspace::ENTRIES, workspace::PROPOSALS];
    let rows: Vec<&str> = collections
        .iter()
        .filter(|one| one.collection_type == EDGES && is_authored(&one.name))
        .map(|one| one.name.as_str())
        .chain(entries.into_iter().filter(|name| exists(name)))
        .collect();

    let mut first = Ok(());
    for files in files.chunks(FILES_AT_ONCE) {
        let mut names = Names {
            files: files.iter().map(|key| (*key).to_owned()).collect(),
            new: HashMap::new(),
        };
        // Edges of other files to a symbol that was gone before this file was. A purge
        // finds only those to the symbols that are there.
        for edges in [
            CODEBASE.imports_edges,
            CODEBASE.calls_edges,
            CODEBASE.implements_edges,
            CODEBASE.defines_edges,
        ] {
            if exists(edges) {
                first = first.and(remove_derived(pool, edges, files).await);
            }
        }
        for collection in &rows {
            first = first.and(clean_collection(pool, collection, &mut names).await);
        }
        // The history of workspaces and saved readings. This call is all there is of it.
        first = first.and(history::clean(pool, &exists, &mut names).await);
    }
    first
}

/// [`forget_names`] for whoever goes on when it fails: the files, of those given with
/// their removed ids, whose names are still somewhere.
pub(super) async fn names_left<'a>(
    pool: &ArangoPool,
    removed: &'a [(String, Vec<String>)],
) -> HashSet<&'a str> {
    let all: Vec<String> = removed.iter().flat_map(|(_, ids)| ids.clone()).collect();
    let every = || removed.iter().map(|(file, _)| file.as_str()).collect();
    let Err(error) = forget_names(pool, &all).await else {
        return HashSet::new();
    };
    let error = anyhow::Error::from(error);
    // No text of the database: it can hold a key.
    tracing::warn!(why = %fixed_text(&error), "the names of removed files are still in other rows");
    if removed.len() < 2 || Fault::of(&error) == Fault::Outside {
        return every();
    }
    let mut left = HashSet::new();
    for (file, ids) in removed {
        if forget_names(pool, ids).await.is_err() {
            left.insert(file.as_str());
        }
    }
    left
}

async fn remove_derived(
    pool: &ArangoPool,
    edges: &str,
    files: &[&str],
) -> Result<(), HandlerError> {
    let starts: Vec<String> = [CODEBASE.symbols, CODEBASE.files]
        .iter()
        .flat_map(|name| files.iter().map(move |key| format!("{name}/{key}")))
        .collect();
    let aql = format!(
        "FOR e IN {edges} FILTER STARTS_WITH(e._to, @starts, 1) \
           OR STARTS_WITH(e._from, @starts, 1) REMOVE e IN {edges}"
    );
    statement(pool, &aql, json!({"starts": starts}))
        .await
        .map_err(read_error)?;
    Ok(())
}

/// Rows of up to 2 MiB, [`ROWS_AT_ONCE`] of them, or short values.
pub(super) async fn page(
    db: &ArangoPool,
    aql: &str,
    bind: Value,
    most: usize,
) -> Result<Vec<Value>, ArangoError> {
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    let limits = FoldLimits {
        batch_size: 1_000,
        response_bytes: ROWS_BYTES,
        max_rows: most as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    query::query_fold(db, aql, bind, limits, Vec::new(), keep, ()).await
}

/// The rows with these keys.
pub(super) async fn rows_of(
    db: &ArangoPool,
    collection: &str,
    keys: &[String],
) -> Result<Vec<Value>, ArangoError> {
    let aql = "FOR d IN @@rows FILTER d._key IN @keys RETURN d";
    let bind = json!({"@rows": collection, "keys": keys});
    page(db, aql, bind, keys.len()).await
}

/// Nothing that was tried changed this row, and trying again would not end.
pub(super) fn unchanged(collection: &str) -> HandlerError {
    HandlerError::Conflict(format!(
        "a row of {collection} still holds the name of a removed file after it was rewritten"
    ))
}

async fn clean_collection(
    pool: &ArangoPool,
    collection: &str,
    names: &mut Names,
) -> Result<(), HandlerError> {
    let aql = format!("FOR d IN @@rows FILTER {HOLDS} LIMIT {KEYS_AT_ONCE} RETURN d._key");
    let mut seen = HashSet::new();
    loop {
        let bind = json!({"@rows": collection, "names": names.pattern()});
        let found = match page(pool, &aql, bind, KEYS_AT_ONCE).await {
            Ok(found) => found,
            // It went meanwhile, and its rows with it.
            Err(ArangoError::Api {
                error_num: GONE, ..
            }) => return Ok(()),
            Err(error) => return Err(read_error(error)),
        };
        if found.is_empty() {
            return Ok(());
        }
        let keys: Vec<String> = found
            .iter()
            .filter_map(|key| key.as_str().map(String::from))
            .collect();
        for key in &keys {
            if !seen.insert(key.clone()) {
                return Err(unchanged(collection));
            }
        }
        let mut first = Ok(());
        for group in keys.chunks(ROWS_AT_ONCE) {
            let written = rewrite(pool, collection, group, names).await;
            if written.is_ok() || group.len() == 1 {
                first = first.and(written);
                continue;
            }
            // One that cannot be written does not keep the others.
            for key in group {
                let one = std::slice::from_ref(key);
                first = first.and(rewrite(pool, collection, one, names).await);
            }
        }
        first?;
    }
}

/// Rewrite the rows with these keys.
async fn rewrite(
    pool: &ArangoPool,
    collection: &str,
    keys: &[String],
    names: &mut Names,
) -> Result<(), HandlerError> {
    let (name, keys, mut new) = (collection.to_owned(), keys.to_vec(), names.clone());
    *names = in_transaction(
        pool,
        &[collection],
        &[],
        "taking the name of a removed file out of other rows",
        move |db| async move {
            let rows = rows_of(&db, &name, &keys).await?;
            let changed: Vec<(Value, Value)> = rows
                .into_iter()
                .filter_map(|row| new.cleaned(&row).map(|clean| (row["_key"].clone(), clean)))
                .collect();
            write(&db, &name, changed).await?;
            Ok::<_, Stop>(new)
        },
    )
    .await?;
    Ok(())
}

/// Store these rows in place of those with the old keys. A whole row and not its new
/// fields, because a field whose name held a key must go. One whose key changes is stored
/// under the new one.
pub(super) async fn write(
    db: &ArangoPool,
    collection: &str,
    rows: Vec<(Value, Value)>,
) -> Result<(), ArangoError> {
    let (moved, kept): (Vec<_>, Vec<_>) = rows.into_iter().partition(|(key, r)| r["_key"] != *key);
    let (removed, inserted): (Vec<Value>, Vec<Value>) = moved.into_iter().unzip();
    let kept: Vec<Value> = kept.into_iter().map(|(_, row)| row).collect();
    for (aql, rows) in [
        ("FOR r IN @rows REPLACE r._key WITH r IN @@c", kept),
        ("FOR r IN @rows INSERT r INTO @@c", inserted),
        ("FOR k IN @rows REMOVE k IN @@c", removed),
    ] {
        if !rows.is_empty() {
            statement(db, aql, json!({"rows": rows, "@c": collection})).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::keys::{chunk_key, compliance_edge_key, scoped_file_key, symbol_key};

    pub(in crate::home) fn names_of(place: &str) -> (Names, String) {
        let key = scoped_file_key(&"0a".repeat(16), place);
        let names = Names {
            files: vec![key.clone()],
            new: HashMap::new(),
        };
        (names, key)
    }

    #[test]
    fn a_link_keeps_all_but_the_name_of_its_end() {
        let (mut names, key) = names_of("salary/main.py");
        let symbol = symbol_key(&key, "Raise::next", 3);
        let link = json!({
            "_key": format!("codebase_symbols__{symbol}__CS_01__ab"), "_id": "cites/x",
            "_rev": "r", "_from": "documents/paper", "_to": format!("codebase_symbols/{symbol}"),
            "note": "mine", "at": 1.5, "seen": [{"id": format!("see {key}, and more")}],
        });
        let new = names.cleaned(&link).unwrap();
        let text = new.to_string();
        assert!(
            !text.contains("salary") && !text.contains("Raise"),
            "{text}"
        );
        for kept in ["_from", "note", "at"] {
            assert_eq!(new[kept], link[kept], "{kept}");
        }
        assert!(new.get("_rev").is_none() && new.get("_id").is_none());
        let to = new["_to"].as_str().unwrap();
        let end = to.strip_prefix("codebase_symbols/removed_").unwrap();
        assert!(end.len() == 32 && end.bytes().all(|b| b.is_ascii_hexdigit()));
        let seen = new["seen"][0]["id"].as_str().unwrap();
        assert!(seen.starts_with("see removed_") && seen.ends_with(", and more"));
        let own = new["_key"].as_str().unwrap();
        assert!(own.starts_with("codebase_symbols__removed_"));

        // Another link to the same symbol ends at the same place, and one to a chunk at
        // another.
        let again = json!({"_from": format!("codebase_symbols/{symbol}")});
        assert_eq!(names.cleaned(&again).unwrap()["_from"], to);
        let chunk = json!({"_to": format!("codebase_chunks/{}", chunk_key(&key, 0))});
        assert_ne!(names.cleaned(&chunk).unwrap()["_to"], to);
        // Each call makes its own ones, so nobody can compute them.
        let (mut other, _) = names_of("salary/main.py");
        assert_ne!(other.cleaned(&again).unwrap()["_from"], to);
        // A file whose place begins in the same way.
        let near = scoped_file_key(&"0a".repeat(16), "salary/main.py2");
        assert_eq!(names.cleaned(&json!({"_to": near})), None);
    }

    /// `keys::compliance_edge_key` cuts the key of the end, so the whole key of the file is
    /// not in it, and the start of its place is.
    #[test]
    fn a_link_whose_own_key_was_cut_from_its_end_gets_another_one() {
        let (mut names, key) = names_of("salary/raise 2026.py");
        let symbol = symbol_key(&key, "next", 3);
        for (collection, end) in [("codebase_files", &key), ("codebase_symbols", &symbol)] {
            let own = compliance_edge_key(collection, end, "CS_01");
            assert!(own.contains("f2_salary") && !own.contains(&key), "{own}");
            let link = json!({"_key": own, "_from": format!("{collection}/{end}"),
                "_to": "smell_specs/CS_01", "summary": "kept"});
            let new = names.cleaned(&link).unwrap();
            assert!(!new.to_string().contains("salary"), "{new}");
            let hash = own.rsplit("__").next().unwrap();
            assert!(!new.to_string().contains(hash), "{new}");
            assert_eq!(
                (&new["_to"], &new["summary"]),
                (&link["_to"], &link["summary"])
            );
            // An entry of a workspace that points at the link follows it.
            let entry = json!({"target": format!("compliance_edges/{own}")});
            let moved = names.cleaned(&entry).unwrap();
            let id = format!("compliance_edges/{}", new["_key"].as_str().unwrap());
            assert_eq!(moved["target"], id);
        }
        // Keys that somebody chose, and that say nothing of the file.
        for own in ["f2_x", "mine", "f2_"] {
            let link = json!({"_key": own, "_to": format!("codebase_files/{key}")});
            assert_eq!(names.cleaned(&link).unwrap()["_key"], own);
        }
    }

    /// A name can be in the name of a field, at any depth. The old field goes.
    #[test]
    fn a_field_that_is_named_by_a_file_gets_another_name() {
        let (mut names, key) = names_of("salary.py");
        let row = json!({"_key": "k", &*key: 1, "attrs": {&*key: {"a": 2}}});
        let new = names.cleaned(&row).unwrap();
        assert!(!new.to_string().contains("salary"), "{new}");
        assert_eq!(new.as_object().unwrap().len(), 3);
        assert_eq!(names.cleaned(&new), None);
    }

    /// A row that a pass did not change would be found for ever.
    #[tokio::test]
    async fn a_row_that_stays_as_it_is_ends_with_an_error() {
        let page = |rows: Value| Reply::page(json!({"result": rows, "hasMore": false}));
        let step = || Reply::page(json!({"result": {"id": "1", "status": "running"}}));
        let found = || page(json!(["a"]));
        let ended = Reply::page(json!({"result": {"id": "1", "status": "committed"}}));
        let answers = vec![found(), step(), page(json!([])), ended, found()];
        let mock = Mock::new(answers).await;
        let (mut names, _) = names_of("salary.py");
        let error = clean_collection(&mock.pool, "cites", &mut names).await;
        assert!(matches!(error, Err(HandlerError::Conflict(_))), "{error:?}");
    }

    /// A document has a random key, and a short text would be in every row.
    #[tokio::test]
    async fn an_id_that_says_nothing_asks_nothing() {
        let mut mock = Mock::new(vec![]).await;
        let ids = ["documents/x", "codebase_files/", "codebase_files/a"].map(String::from);
        forget_names(&mock.pool, &ids).await.unwrap();
        assert!(mock.events.try_recv().is_err());
    }
}

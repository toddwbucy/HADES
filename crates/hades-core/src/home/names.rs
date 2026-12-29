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
//! that file and no other. Free text that names the file in another way is not found.
//! The documents of the map have random keys, which say nothing.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use super::choose::statement;
use super::links::{EDGES, GONE, is_authored};
use super::list::{SERVER_BYTES, read_error};
use super::{Stop, in_transaction};
use crate::db::collections::CODEBASE;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool, crud};
use crate::dispatch::HandlerError;
use crate::reading;
use crate::workspace::{self, event_hash};

/// Rows that are rewritten together.
const ROWS_AT_ONCE: usize = 50;
/// The most that one page of rows holds.
const PAGE_BYTES: usize = 16 * 1024 * 1024;

/// A log in which each event holds the hash of the one before it, and the row that holds
/// the hash of the last one.
struct Log {
    events: &'static str,
    heads: &'static str,
    /// The field of an event that names its log.
    of: &'static str,
    /// Where the head holds the hash of the last event, as a JSON pointer.
    last: &'static str,
}

const LOGS: [Log; 2] = [
    Log {
        events: workspace::EVENTS,
        heads: workspace::WORKSPACES,
        of: "workspace",
        last: "/last_event_hash",
    },
    Log {
        events: reading::EVENTS,
        heads: reading::SESSIONS,
        of: "session",
        last: "/state/last_event_hash",
    },
];

/// The keys of removed code files, and what stands for each key that was found.
#[derive(Debug, Clone, Default)]
struct Names {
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

    /// The fields of a row that these names are in, without them. `None` for a row that
    /// has none.
    fn changes(&mut self, row: &Value) -> Option<Map<String, Value>> {
        let mut clean = row.clone();
        // It is made from the key.
        clean.as_object_mut()?.remove("_id");
        self.clean(&mut clean);
        let changed = differs(row, &clean);
        (!changed.is_empty()).then_some(changed)
    }
}

/// The fields of `new` that are not as in `old`.
fn differs(old: &Value, new: &Value) -> Map<String, Value> {
    new.as_object()
        .into_iter()
        .flatten()
        .filter(|(name, value)| old.get(name.as_str()) != Some(value))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

fn with(row: &Value, changes: &Map<String, Value>) -> Value {
    let mut new = row.clone();
    if let Some(fields) = new.as_object_mut() {
        fields.extend(changes.clone());
    }
    new
}

/// Whether the row `d` with the text `t` holds one of `@files` anywhere.
const HOLDS: &str = "LENGTH(FOR k IN @files FILTER CONTAINS(t, k) LIMIT 1 RETURN 1) > 0";

/// Take the names of these removed code files out of every row that HADES wrote for
/// somebody. Ids of other collections are left out: their keys say nothing.
///
/// For ids whose rows are gone: another file can have the place of a removed one, and
/// then its links are its own.
///
/// It can be called again for the same files. So it comes before the edges that lead to
/// them go, and a stop in between leaves nothing behind.
pub async fn forget_names(pool: &ArangoPool, ids: &[String]) -> Result<(), HandlerError> {
    let code = format!("{}/", CODEBASE.files);
    let files: Vec<String> = ids
        .iter()
        .filter_map(|id| id.strip_prefix(&code))
        // Never an empty text or a short one, which would be in every row.
        .filter(|key| key.len() > 64)
        .map(String::from)
        .collect();
    if files.is_empty() {
        return Ok(());
    }
    let mut names = Names {
        files,
        new: HashMap::new(),
    };
    let collections = crud::list_collections(pool, true)
        .await
        .map_err(read_error)?;
    let exists = |name: &str| collections.iter().any(|one| one.name == name);

    // Edges of other files to a symbol that was gone before this file was. A purge finds
    // only those to the symbols that are there.
    for edges in [
        CODEBASE.imports_edges,
        CODEBASE.calls_edges,
        CODEBASE.implements_edges,
        CODEBASE.defines_edges,
    ] {
        if exists(edges) {
            remove_derived(pool, edges, &names.files).await?;
        }
    }
    let links = collections
        .iter()
        .filter(|one| one.collection_type == EDGES && is_authored(&one.name))
        .map(|one| one.name.as_str());
    let entries = [workspace::ENTRIES, workspace::PROPOSALS];
    for collection in links.chain(entries.into_iter().filter(|name| exists(name))) {
        while holds(pool, collection, &names.files).await? {
            names = rewrite(pool, collection, names).await?;
        }
    }
    for log in &LOGS {
        if exists(log.events) && exists(log.heads) {
            names = rewrite_log(pool, log, names).await?;
        }
    }
    Ok(())
}

async fn remove_derived(
    pool: &ArangoPool,
    edges: &str,
    files: &[String],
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

async fn holds(
    pool: &ArangoPool,
    collection: &str,
    files: &[String],
) -> Result<bool, HandlerError> {
    let aql =
        format!("FOR d IN @@rows LET t = JSON_STRINGIFY(d) FILTER {HOLDS} LIMIT 1 RETURN true");
    match statement(pool, &aql, json!({"@rows": collection, "files": files})).await {
        Ok(found) => Ok(found == true),
        // It went meanwhile, and its rows with it.
        Err(ArangoError::Api {
            error_num: GONE, ..
        }) => Ok(false),
        Err(error) => Err(read_error(error)),
    }
}

async fn page(db: &ArangoPool, aql: &str, bind: Value) -> Result<Vec<Value>, ArangoError> {
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    let limits = FoldLimits {
        batch_size: 10,
        response_bytes: PAGE_BYTES,
        max_rows: ROWS_AT_ONCE as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    query::query_fold(db, aql, bind, limits, Vec::new(), keep, ()).await
}

/// Write changed fields. A row whose key changes is stored again under the new one.
async fn write(
    db: &ArangoPool,
    collection: &str,
    rows: &[(Value, Map<String, Value>)],
) -> Result<(), ArangoError> {
    let (mut kept, mut inserted, mut removed) = (Vec::new(), Vec::new(), Vec::new());
    for (row, changes) in rows {
        if !changes.contains_key("_key") {
            kept.push(json!({"key": row["_key"], "changes": changes}));
            continue;
        }
        let mut new = with(row, changes);
        if let Some(new) = new.as_object_mut() {
            new.remove("_id");
            new.remove("_rev");
        }
        inserted.push(new);
        removed.push(row["_key"].clone());
    }
    for (aql, rows) in [
        (
            "FOR r IN @rows UPDATE r.key WITH r.changes IN @@c OPTIONS {mergeObjects: false}",
            kept,
        ),
        ("FOR r IN @rows INSERT r INTO @@c", inserted),
        ("FOR k IN @rows REMOVE k IN @@c", removed),
    ] {
        if !rows.is_empty() {
            statement(db, aql, json!({"rows": rows, "@c": collection})).await?;
        }
    }
    Ok(())
}

/// Rewrite one page of the rows of a collection that hold a name.
async fn rewrite(
    pool: &ArangoPool,
    collection: &str,
    mut names: Names,
) -> Result<Names, HandlerError> {
    let name = collection.to_owned();
    in_transaction(
        pool,
        &[collection],
        &[],
        "taking the name of a removed file out of other rows",
        move |db| async move {
            let aql = format!(
                "FOR d IN @@rows LET t = JSON_STRINGIFY(d) FILTER {HOLDS} \
                   LIMIT {ROWS_AT_ONCE} RETURN d"
            );
            let found = page(&db, &aql, json!({"@rows": name, "files": names.files})).await?;
            let changed: Vec<_> = found
                .into_iter()
                .filter_map(|row| names.changes(&row).map(|changes| (row, changes)))
                .collect();
            write(&db, &name, &changed).await?;
            Ok::<_, Stop>(names)
        },
    )
    .await
}

/// Rewrite the events that hold a name, and seal their log again from the first of them
/// on. Such an event says `names_removed`, which its new hash covers. So a log checks as
/// whole, and a hash of its end that somebody noted before shows that it was changed.
async fn rewrite_log(
    pool: &ArangoPool,
    log: &'static Log,
    mut names: Names,
) -> Result<Names, HandlerError> {
    // Only heads: an event without its head belongs to nothing that can be read.
    let aql = format!(
        "LET events = (FOR d IN {events} LET t = JSON_STRINGIFY(d) FILTER {HOLDS} \
           FILTER DOCUMENT(CONCAT(\"{heads}/\", d.{of})) != null LIMIT 1 RETURN d.{of}) \
         LET heads = (FOR d IN {heads} LET t = JSON_STRINGIFY(d) FILTER {HOLDS} \
           LIMIT 1 RETURN d._key) \
         RETURN FIRST(APPEND(events, heads))",
        events = log.events,
        heads = log.heads,
        of = log.of,
    );
    loop {
        let found = statement(pool, &aql, json!({"files": names.files}))
            .await
            .map_err(read_error)?;
        let Some(which) = found.as_str().map(String::from) else {
            break;
        };
        names = in_transaction(
            pool,
            &[log.events, log.heads],
            &[],
            "taking the name of a removed file out of a log",
            move |db| async move {
                seal_again(&db, log, &which, &mut names).await?;
                Ok::<_, Stop>(names)
            },
        )
        .await?;
    }
    // The events of a workspace that was deleted.
    while holds(pool, log.events, &names.files).await? {
        names = rewrite(pool, log.events, names).await?;
    }
    Ok(names)
}

async fn seal_again(
    db: &ArangoPool,
    log: &Log,
    which: &str,
    names: &mut Names,
) -> Result<(), ArangoError> {
    let aql = format!(
        "FOR d IN {} FILTER d.{} == @which AND d.sequence > @after \
           SORT d.sequence LIMIT {ROWS_AT_ONCE} RETURN d",
        log.events, log.of
    );
    // The new hash of the last event, once one was changed.
    let mut last: Option<String> = None;
    let mut after = json!(0);
    loop {
        let events = page(db, &aql, json!({"which": which, "after": after})).await?;
        let count = events.len();
        let mut changed = Vec::new();
        for event in events {
            after = event["sequence"].clone();
            if let Some(changes) = sealed(&event, last.as_deref(), names) {
                last = changes["event_hash"].as_str().map(String::from);
                changed.push((event, changes));
            }
        }
        write(db, log.events, &changed).await?;
        if count < ROWS_AT_ONCE {
            break;
        }
    }
    let aql = format!("FOR d IN {} FILTER d._key == @which RETURN d", log.heads);
    for head in page(db, &aql, json!({"which": which})).await? {
        let mut new = with(&head, &names.changes(&head).unwrap_or_default());
        if let (Some(hash), Some(place)) = (&last, new.pointer_mut(log.last)) {
            *place = json!(hash);
        }
        let changes = differs(&head, &new);
        if !changes.is_empty() {
            write(db, log.heads, &[(head, changes)]).await?;
        }
    }
    Ok(())
}

/// What changes in an event that holds a name, or that comes after one that did.
fn sealed(event: &Value, before: Option<&str>, names: &mut Names) -> Option<Map<String, Value>> {
    let own = names.changes(event);
    if own.is_none() && before.is_none() {
        return None;
    }
    let held = own.is_some();
    let mut changes = own.unwrap_or_default();
    if held {
        changes.insert("names_removed".into(), json!(true));
    }
    if let Some(before) = before {
        changes.insert("previous_hash".into(), json!(before));
    }
    let hash = event_hash(&with(event, &changes));
    changes.insert("event_hash".into(), json!(hash));
    Some(changes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::Mock;
    use crate::db::keys::{chunk_key, scoped_file_key, symbol_key};

    fn names_of(place: &str) -> (Names, String) {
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
        let changes = names.changes(&link).unwrap();
        let text = json!(changes).to_string();
        assert!(
            !text.contains("salary") && !text.contains("Raise"),
            "{text}"
        );
        for kept in ["_from", "note", "at", "_rev", "_id"] {
            assert!(!changes.contains_key(kept), "{kept}");
        }
        let to = changes["_to"].as_str().unwrap();
        let new = to.strip_prefix("codebase_symbols/removed_").unwrap();
        assert!(new.len() == 32 && new.bytes().all(|b| b.is_ascii_hexdigit()));
        let seen = changes["seen"][0]["id"].as_str().unwrap();
        assert!(seen.starts_with("see removed_") && seen.ends_with(", and more"));
        let own = changes["_key"].as_str().unwrap();
        assert!(own.starts_with("codebase_symbols__removed_"));

        // Another link to the same symbol ends at the same place, and one to a chunk at
        // another.
        let again = json!({"_from": format!("codebase_symbols/{symbol}")});
        assert_eq!(names.changes(&again).unwrap()["_from"], to);
        let chunk = json!({"_to": format!("codebase_chunks/{}", chunk_key(&key, 0))});
        assert_ne!(names.changes(&chunk).unwrap()["_to"], to);
        // Each call makes its own ones, so nobody can compute them.
        let (mut other, _) = names_of("salary/main.py");
        assert_ne!(other.changes(&again).unwrap()["_from"], to);
        // A file whose place begins in the same way.
        let near = scoped_file_key(&"0a".repeat(16), "salary/main.py2");
        assert_eq!(names.changes(&json!({"_to": near})), None);
    }

    #[test]
    fn a_log_checks_as_whole_after_a_name_went() {
        let (mut names, key) = names_of("salary.py");
        let targets = [
            "documents/a".to_owned(),
            format!("codebase_files/{key}"),
            "documents/b".to_owned(),
        ];
        let mut before = String::new();
        let mut events = Vec::new();
        for (n, target) in targets.iter().enumerate() {
            let mut event = json!({"_key": n.to_string(), "_rev": "r", "sequence": n + 1,
                "request": {"target": target}, "request_hash": "h", "previous_hash": before});
            before = event_hash(&event);
            event["event_hash"] = json!(before);
            events.push(event);
        }
        let mut last: Option<String> = None;
        let mut before = json!("");
        for (n, event) in events.iter().enumerate() {
            let changes = sealed(event, last.as_deref(), &mut names);
            assert_eq!(changes.is_some(), n > 0);
            let new = with(event, &changes.unwrap_or_default());
            if n > 0 {
                last = new["event_hash"].as_str().map(String::from);
            }
            assert_eq!(new["names_removed"] == true, n == 1);
            assert_eq!(new["previous_hash"], before);
            assert_eq!(new["event_hash"], event_hash(&new));
            assert!(!new.to_string().contains("salary"), "{new}");
            // So a request that is sent again is still known.
            assert_eq!(new["request_hash"], "h");
            before = new["event_hash"].clone();
        }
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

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
//! Only two things are ever replaced. One is the whole key of a removed code file, with
//! its SHA-256, which is of its project too: so a file of the same place in another
//! project is not hit. The other is the whole id of a link that got a new key itself: see
//! [`Names::new_key`]. Free text that names the file in another way is not found. The
//! documents of the map have random keys, which say nothing.
//!
//! The links go last. Until then each has its new key in a field, so a run that was
//! stopped in between is finished by the next one with the same keys.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use super::choose::statement;
use super::fault::fixed_text;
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
/// The most rows of one collection in one pass.
const MAX_ROWS: usize = 100_000;
/// Rows can be written while a collection is cleaned, and then there is another pass.
const MAX_PASSES: usize = 5;
/// Links that get their new key with one statement.
const LINKS_AT_ONCE: usize = 1_000;
/// Files whose names are looked for together.
const FILES_AT_ONCE: usize = 50;
/// What each key of a code file begins with.
const CODE_KEY: &str = "f2_";
/// Where a link has the key that it is about to get.
const NEW_KEY: &str = "hades_new_key";
/// What a key can hold beside letters and digits.
const IN_KEYS: &str = "_-:.@()+,=;$!*'%";

fn in_key(c: char) -> bool {
    c.is_ascii_alphanumeric() || IN_KEYS.contains(c)
}

/// Whether this is the whole key of a code file, as `keys::scoped_file_key` makes it.
fn is_file_key(key: &str) -> bool {
    let hash = key.rsplit_once("__").map(|(_, hash)| hash);
    key.starts_with(CODE_KEY)
        && key.chars().all(in_key)
        && hash.is_some_and(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_new(end: &str) -> bool {
    let random = end.strip_prefix("removed_");
    random.is_some_and(|text| text.len() == 32 && text.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// The logs that could not be rewritten. Each is tried once in a read, because a history
/// that is too long would cost the same work each time.
#[derive(Debug, Default)]
pub struct Tried(pub(super) HashSet<(&'static str, String)>);

/// The keys of removed code files, and what stands for each key that was found.
#[derive(Debug, Clone, Default)]
pub(super) struct Names {
    files: Vec<String>,
    new: HashMap<String, String>,
    /// The ids of links that get another key, and the ids that they get.
    links: HashMap<String, String>,
}

impl Names {
    /// The same files without any link.
    pub(super) fn of_files(&self) -> Self {
        Self {
            files: self.files.clone(),
            ..Self::default()
        }
    }

    fn stand_in(&mut self, key: &str) -> String {
        self.new
            .entry(key.to_owned())
            .or_insert_with(|| format!("removed_{:032x}", rand::random::<u128>()))
            .clone()
    }

    /// The text without these files' keys and with the new ids of links, `None` when it
    /// has none of them.
    fn text(&mut self, text: &str) -> Option<String> {
        let moved = self.moved(text);
        let clean = self.without_keys(moved.as_deref().unwrap_or(text));
        clean.or(moved)
    }

    /// The text with the new id in place of each whole old id of a link.
    fn moved(&self, text: &str) -> Option<String> {
        if self.links.is_empty() {
            return None;
        }
        let of_name = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        let (mut out, mut done) = (String::new(), 0);
        for (slash, _) in text.match_indices('/') {
            let before = text[..slash].trim_end_matches(of_name);
            let after = text[slash + 1..].trim_start_matches(in_key);
            let (start, end) = (before.len(), text.len() - after.len());
            if start < done || before.ends_with('/') || after.starts_with('/') {
                continue;
            }
            if let Some(new) = self.links.get(&text[start..end]) {
                out.push_str(&text[done..start]);
                out.push_str(new);
                done = end;
            }
        }
        (done > 0).then(|| out + &text[done..])
    }

    fn without_keys(&mut self, text: &str) -> Option<String> {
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

    /// The row of this collection without these names, as it is stored. `None` for a row
    /// that has none.
    pub(super) fn cleaned(&mut self, collection: &str, row: &Value) -> Option<Value> {
        let mut old = row.clone();
        // One is made from the key, and the other is the database's.
        let fields = old.as_object_mut()?;
        fields.remove("_id");
        fields.remove("_rev");
        let mut new = old.clone();
        self.clean(&mut new);
        let id = format!("{collection}/{}", old["_key"].as_str().unwrap_or_default());
        if let Some((_, key)) = self.links.get(&id).and_then(|id| id.split_once('/')) {
            new["_key"] = json!(key);
            new.as_object_mut()?.remove(NEW_KEY);
        }
        (new != old).then_some(new)
    }

    /// The new key of a link whose own key holds the key of a removed file, or the start of
    /// it: `keys::compliance_edge_key` cuts what can be read at 40 characters. A start says
    /// nothing alone, because a file of another project can have the same place. So it
    /// counts only when an end of this very link has the whole key. What follows it goes
    /// too, because the short hash there is of the same names.
    ///
    /// With it, whether the link has that key noted already, and the files.
    fn new_key(&self, link: &Value) -> Option<(String, bool, Vec<String>)> {
        let key = link["_key"].as_str()?;
        let ends: Vec<&str> = ["_from", "_to"]
            .iter()
            .filter_map(|end| link[end].as_str()?.split_once('/').map(|(_, key)| key))
            .collect();
        let whole = self.files.iter().filter_map(|file| key.find(file.as_str()));
        let of_removed = ends
            .iter()
            .filter(|end| self.files.iter().any(|file| end.starts_with(file.as_str())));
        let cut = of_removed.filter_map(|end| {
            let shared = |at: usize| {
                let both = key[at..].bytes().zip(end.bytes());
                both.take_while(|(a, b)| a == b).count()
            };
            let mut starts = key.match_indices(CODE_KEY).map(|(at, _)| at);
            starts.find(|at| shared(*at) > CODE_KEY.len())
        });
        let at = whole.chain(cut).min()?;
        let held =
            |file: &&String| key.contains(*file) || ends.iter().any(|end| end.contains(*file));
        let files = self.files.iter().filter(held).cloned().collect();
        let noted = link[NEW_KEY]
            .as_str()
            .filter(|new| new.strip_prefix(&key[..at]).is_some_and(is_new));
        Some(match noted {
            Some(new) => (new.to_owned(), true, files),
            None => {
                let new = format!("{}removed_{:032x}", &key[..at], rand::random::<u128>());
                (new, false, files)
            }
        })
    }

    /// For [`HOLDS`]: the keys, and whatever can be the id of a link that got a new key. It
    /// can find too much, and [`Self::cleaned`] decides.
    pub(super) fn pattern(&self) -> String {
        // Letters, digits, `_` and `-`, so nothing in it means something else.
        let mut pattern = self.files.join("|");
        let of: BTreeSet<&str> = self
            .links
            .keys()
            .filter_map(|id| id.split_once('/').map(|(collection, _)| collection))
            .collect();
        if !of.is_empty() {
            let of: Vec<&str> = of.into_iter().collect();
            pattern += &format!(
                "|(?:{})\\\\?/[A-Za-z0-9_:.@()+,=;$!*'%-]*{CODE_KEY}",
                of.join("|")
            );
        }
        pattern
    }
}

/// Whether the row `d` holds one of the names anywhere. One expression over the row
/// alone, so that the server tests each row while it scans, and collects no large rows.
pub(super) const HOLDS: &str = "REGEX_TEST(JSON_STRINGIFY(d), @names)";

/// Which of these names rows still hold: whole keys of files, and keys of links that got
/// a new one. `None` when nobody can tell.
pub(super) type Held = Option<HashSet<String>>;

/// What is still held in a collection, or in the part of it where the field `of` has one of
/// the values `which`, but for the links with the ids in `without`. It can name a link too
/// much, and then the link waits.
pub(super) async fn still_held(
    pool: &ArangoPool,
    collection: &str,
    part: Option<(&str, Vec<Value>)>,
    names: &Names,
    without: &HashSet<String>,
) -> Held {
    let of_links = names.links.keys().filter_map(|id| id.split_once('/'));
    let needles: Vec<&str> = names
        .files
        .iter()
        .map(String::as_str)
        .chain(of_links.map(|(_, key)| key))
        .collect();
    let mut bind = json!({"@rows": collection, "names": names.pattern(), "needles": needles});
    let mut only = String::new();
    if !without.is_empty() {
        only = " AND d._id NOT IN @without".into();
        bind["without"] = json!(without);
    }
    if let Some((of, which)) = part {
        only += &format!(" AND d.{of} IN @which");
        bind["which"] = json!(which);
    }
    let aql = format!(
        "FOR d IN @@rows FILTER {HOLDS}{only} LET t = JSON_STRINGIFY(d) \
           FOR k IN @needles FILTER CONTAINS(t, k) RETURN DISTINCT k"
    );
    let found = page(pool, &aql, bind, needles.len()).await.ok()?;
    Some(
        found
            .iter()
            .filter_map(|key| key.as_str().map(String::from))
            .collect(),
    )
}

/// No text of the database: it can hold a key.
pub(super) fn say_why(error: HandlerError) {
    let error = anyhow::Error::from(error);
    tracing::warn!(why = %fixed_text(&error), "the names of removed files are still in other rows");
}

/// Take the names of removed code files out of every row that HADES wrote for somebody.
/// `removed` has each file with the ids of its readings that are gone, and the answer is
/// the files whose names are still somewhere. Ids of other collections are left out:
/// their keys say nothing.
///
/// For ids whose rows are gone: another file can have the place of a removed one, and
/// then its links are its own.
///
/// It can be called again for the same files. So whoever removes a row keeps its id on
/// the edge of its file until this went well. An error at one row does not keep it from
/// the others.
pub(super) async fn names_left<'a>(
    pool: &ArangoPool,
    removed: &'a [(String, Vec<String>)],
    tried: &mut Tried,
) -> HashSet<&'a str> {
    let code = format!("{}/", CODEBASE.files);
    let key_of = |id: &'a String| id.strip_prefix(&code).filter(|key| is_file_key(key));
    let keys: BTreeSet<&str> = removed
        .iter()
        .flat_map(|(_, ids)| ids.iter().filter_map(key_of))
        .collect();
    if keys.is_empty() {
        return HashSet::new();
    }
    let keys: Vec<&str> = keys.into_iter().collect();
    let mut left: HashSet<String> = HashSet::new();
    match crud::list_collections(pool, true).await {
        Ok(collections) => {
            for keys in keys.chunks(FILES_AT_ONCE) {
                left.extend(clean_all(pool, &collections, keys, tried).await);
            }
        }
        Err(error) => {
            say_why(read_error(error));
            left.extend(keys.iter().map(|key| (*key).to_owned()));
        }
    }
    let is_left = |ids: &'a [String]| ids.iter().filter_map(key_of).any(|key| left.contains(key));
    removed
        .iter()
        .filter(|(_, ids)| is_left(ids))
        .map(|(file, _)| file.as_str())
        .collect()
}

/// A link that is to get another key.
struct Moving {
    new: String,
    files: Vec<String>,
}

/// What must wait: files whose names are somewhere, and links whose old ids are.
#[derive(Default)]
struct Waiting {
    files: HashSet<String>,
    links: HashSet<String>,
}

impl Waiting {
    fn take(&mut self, held: Held, names: &Names) {
        let is_held = |key: &str| held.as_ref().is_none_or(|held| held.contains(key));
        let files = names.files.iter().filter(|key| is_held(key));
        self.files.extend(files.cloned());
        self.take_links(held, names);
    }

    fn take_links(&mut self, held: Held, names: &Names) {
        let is_held = |key: &str| held.as_ref().is_none_or(|held| held.contains(key));
        let of_held = |id: &&String| id.split_once('/').is_some_and(|(_, key)| is_held(key));
        self.links
            .extend(names.links.keys().filter(of_held).cloned());
    }
}

/// Clean every collection of these names, and give the files that are not done.
async fn clean_all(
    pool: &ArangoPool,
    collections: &[crud::CollectionInfo],
    files: &[&str],
    tried: &mut Tried,
) -> HashSet<String> {
    let exists = |name: &str| collections.iter().any(|one| one.name == name);
    let mut names = Names {
        files: files.iter().map(|key| (*key).to_owned()).collect(),
        ..Names::default()
    };
    let mut waiting = Waiting::default();
    // Edges of other files to a symbol that was gone before this file was. A purge finds
    // only those to the symbols that are there.
    for edges in [
        CODEBASE.imports_edges,
        CODEBASE.calls_edges,
        CODEBASE.implements_edges,
        CODEBASE.defines_edges,
    ] {
        if exists(edges)
            && let Err(error) = remove_derived(pool, edges, files).await
        {
            say_why(error);
            waiting.take(None, &names);
        }
    }

    // 1. Which links get another key. Each has it noted before anything points at it.
    let mut links = Vec::new();
    let mut moving: HashMap<String, Moving> = HashMap::new();
    let authored = collections
        .iter()
        .filter(|one| one.collection_type == EDGES && is_authored(&one.name));
    for collection in authored.map(|one| one.name.as_str()) {
        match note_new_keys(pool, collection, &names).await {
            Ok(found) => {
                links.push(collection);
                moving.extend(found);
            }
            Err(error) => {
                say_why(error);
                waiting.take(None, &names);
            }
        }
    }
    let ids = moving
        .iter()
        .map(|(id, link)| (id.clone(), link.new.clone()));
    names.links = ids.collect();

    // 2. Whether each such link, and each row that points at one, can be written. One that
    // cannot keeps its link where it is, and then no other row may get the new id. Only
    // a database that fails between this and the end of 5 can leave such a row. The next
    // run finishes it, with the keys that were noted.
    let all: HashSet<String> = moving.keys().cloned().collect();
    let entries = [workspace::ENTRIES, workspace::PROPOSALS];
    let entries = entries.into_iter().filter(|name| exists(name));
    // The nodes of an authored graph: a commit copies the evidence of a note into it,
    // and an entry there names what it points at (g8).
    let nodes = collections.iter().filter(|one| {
        let graph = one.name.strip_suffix("_nodes");
        one.collection_type != EDGES && graph.is_some_and(|g| exists(&format!("{g}_edges")))
    });
    let entries = entries.chain(nodes.map(|one| one.name.as_str()));
    let holders: Vec<&str> = entries.chain(links.iter().copied()).collect();
    if !names.links.is_empty() {
        let none = HashSet::new();
        for &collection in &holders {
            let mut stuck = Vec::new();
            let tried = clean_collection(pool, collection, &mut names, &none, Some(&mut stuck));
            if let Err(error) = tried.await {
                say_why(error);
                let held = match stuck.is_empty() {
                    // It could not even be looked at.
                    true => None,
                    false => {
                        let part = Some(("_key", stuck));
                        still_held(pool, collection, part, &names, &none).await
                    }
                };
                waiting.take_links(held, &names);
            }
        }
        names.links.retain(|id, _| !waiting.links.contains(id));
    }

    // 3. The history of workspaces and saved readings. This call is all there is of it. It
    // comes before the rest, because it is the likeliest to fail, and then no entry points
    // at the new id of a link that must wait.
    let held = history::clean(pool, &exists, &mut names, tried).await;
    waiting.take(held, &names);
    names.links.retain(|id, _| !waiting.links.contains(id));

    // 4. Everything but those links, so that nothing points at an old id when it goes.
    for collection in holders {
        if let Err(error) = clean_collection(pool, collection, &mut names, &all, None).await {
            say_why(error);
            let held = still_held(pool, collection, None, &names, &all).await;
            waiting.take(held, &names);
        }
    }
    names.links.retain(|id, _| !waiting.links.contains(id));

    // 5. The links, but for those whose old id is still somewhere.
    let of: HashSet<&str> = all
        .iter()
        .filter_map(|id| id.split_once('/').map(|(collection, _)| collection))
        .collect();
    for collection in links.into_iter().filter(|name| of.contains(name)) {
        if let Err(error) =
            clean_collection(pool, collection, &mut names, &waiting.links, None).await
        {
            say_why(error);
            let held = still_held(pool, collection, None, &names, &HashSet::new()).await;
            waiting.take(held, &names);
        }
    }
    let of_links = waiting.links.iter().filter_map(|id| moving.get(id));
    waiting
        .files
        .extend(of_links.flat_map(|link| link.files.clone()));
    waiting.files
}

/// Find the links of a collection that must get another key, and note it on each. Two runs
/// at once use the same keys: a note is written only on the link as it was read, and a
/// key counts only when it was read back.
async fn note_new_keys(
    pool: &ArangoPool,
    collection: &str,
    names: &Names,
) -> Result<Vec<(String, Moving)>, HandlerError> {
    let find = format!(
        "FOR d IN @@rows FILTER {HOLDS} \
           RETURN KEEP(d, \"_key\", \"_rev\", \"_from\", \"_to\", \"{NEW_KEY}\")"
    );
    let note = format!(
        "FOR l IN @links UPDATE {{_key: l.key, _rev: l.rev}} WITH {{{NEW_KEY}: l.new}} IN @@c \
           OPTIONS {{ignoreRevs: false, ignoreErrors: true}}"
    );
    for _ in 0..MAX_PASSES {
        let bind = json!({"@rows": collection, "names": names.pattern()});
        let found = match page(pool, &find, bind, MAX_ROWS).await {
            Ok(found) => found,
            // It went meanwhile, and its rows with it.
            Err(ArangoError::Api {
                error_num: GONE, ..
            }) => return Ok(Vec::new()),
            Err(error) => return Err(read_error(error)),
        };
        let (mut moving, mut notes) = (Vec::new(), Vec::new());
        for link in &found {
            let Some((new, noted, files)) = names.new_key(link) else {
                continue;
            };
            if !noted {
                notes.push(json!({"key": link["_key"], "rev": link["_rev"], "new": new}));
            }
            let id = format!("{collection}/{}", link["_key"].as_str().unwrap_or_default());
            let new = format!("{collection}/{new}");
            moving.push((id, Moving { new, files }));
        }
        if notes.is_empty() {
            return Ok(moving);
        }
        for links in notes.chunks(LINKS_AT_ONCE) {
            statement(pool, &note, json!({"links": links, "@c": collection}))
                .await
                .map_err(read_error)?;
        }
    }
    Err(unchanged(collection))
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

/// Clean the rows of a collection, but for the links with the ids in `without`. With
/// `stuck` each row is written and taken back, and it gets the keys of those that cannot
/// be written.
async fn clean_collection(
    pool: &ArangoPool,
    collection: &str,
    names: &mut Names,
    without: &HashSet<String>,
    mut stuck: Option<&mut Vec<Value>>,
) -> Result<(), HandlerError> {
    let only_try = stuck.is_some();
    let aql = format!("FOR d IN @@rows FILTER {HOLDS} LIMIT {MAX_ROWS} RETURN d._key");
    for _ in 0..MAX_PASSES {
        let bind = json!({"@rows": collection, "names": names.pattern()});
        let found = match page(pool, &aql, bind, MAX_ROWS).await {
            Ok(found) => found,
            // It went meanwhile, and its rows with it.
            Err(ArangoError::Api {
                error_num: GONE, ..
            }) => return Ok(()),
            Err(error) => return Err(read_error(error)),
        };
        let keys: Vec<String> = found
            .iter()
            .filter_map(|key| key.as_str().map(String::from))
            .filter(|key| !without.contains(&format!("{collection}/{key}")))
            .collect();
        let (mut changed, mut first) = (0, Ok(()));
        for group in keys.chunks(ROWS_AT_ONCE) {
            let written = rewrite(pool, collection, group, names, only_try).await;
            let alone = match written {
                Ok(rows) => {
                    changed += rows;
                    continue;
                }
                Err(error) if group.len() == 1 => {
                    first = first.and(Err(error));
                    if let Some(stuck) = &mut stuck {
                        stuck.push(json!(group[0]));
                    }
                    continue;
                }
                // One that cannot be written does not keep the others.
                Err(_) => group.chunks(1),
            };
            for one in alone {
                match rewrite(pool, collection, one, names, only_try).await {
                    Ok(rows) => changed += rows,
                    Err(error) => {
                        first = first.and(Err(error));
                        if let Some(stuck) = &mut stuck {
                            stuck.push(json!(one[0]));
                        }
                    }
                }
            }
        }
        first?;
        if changed == 0 {
            return Ok(());
        }
    }
    Err(unchanged(collection))
}

/// Rewrite the rows with these keys that hold a name, and say how many changed. With
/// `only_try` none does.
async fn rewrite(
    pool: &ArangoPool,
    collection: &str,
    keys: &[String],
    names: &mut Names,
    only_try: bool,
) -> Result<usize, HandlerError> {
    let tried = Arc::new(AtomicBool::new(false));
    let all_written = tried.clone();
    let (name, keys, mut new) = (collection.to_owned(), keys.to_vec(), names.clone());
    let written = in_transaction(
        pool,
        &[collection],
        &[],
        "taking the name of a removed file out of other rows",
        move |db| async move {
            let mut changed: Vec<(Value, Value)> = Vec::new();
            for row in rows_of(&db, &name, &keys).await? {
                let Some(clean) = new.cleaned(&name, &row) else {
                    continue;
                };
                if new.cleaned(&name, &clean).is_some() {
                    return Err(Stop::Refused(unchanged(&name)));
                }
                changed.push((row["_key"].clone(), clean));
            }
            let count = changed.len();
            write(&db, &name, changed).await?;
            if only_try {
                // An error is what takes a transaction back.
                all_written.store(true, Ordering::Relaxed);
                return Err(Stop::Refused(HandlerError::Conflict("only tried".into())));
            }
            Ok::<_, Stop>((new, count))
        },
    )
    .await;
    if tried.load(Ordering::Relaxed) {
        return Ok(0);
    }
    let (new, count) = written?;
    *names = new;
    Ok(count)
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
            ..Names::default()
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
        let new = names.cleaned("cites", &link).unwrap();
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
        assert_eq!(names.cleaned("cites", &again).unwrap()["_from"], to);
        let chunk = json!({"_to": format!("codebase_chunks/{}", chunk_key(&key, 0))});
        assert_ne!(names.cleaned("cites", &chunk).unwrap()["_to"], to);
        // Each call makes its own ones, so nobody can compute them.
        let (mut other, _) = names_of("salary/main.py");
        assert_ne!(other.cleaned("cites", &again).unwrap()["_from"], to);
        // A file whose place begins in the same way.
        let near = scoped_file_key(&"0a".repeat(16), "salary/main.py2");
        assert_eq!(names.cleaned("cites", &json!({"_to": near})), None);
    }

    /// The names with the new ids of these links, as `clean_all` makes them.
    fn with_links(mut names: Names, collection: &str, links: &[&Value]) -> Names {
        for link in links {
            if let Some((new, _, _)) = names.new_key(link) {
                let id = format!("{collection}/{}", link["_key"].as_str().unwrap());
                names.links.insert(id, format!("{collection}/{new}"));
            }
        }
        names
    }

    /// `keys::compliance_edge_key` cuts the key of the end, so the whole key of the file is
    /// not in it, and the start of its place is.
    #[test]
    fn a_link_whose_own_key_was_cut_from_its_end_gets_another_one() {
        let (names, key) = names_of("salary/raise 2026.py");
        let symbol = symbol_key(&key, "next", 3);
        for (collection, end) in [("codebase_files", &key), ("codebase_symbols", &symbol)] {
            let own = compliance_edge_key(collection, end, "CS_01");
            assert!(own.contains("f2_salary") && !own.contains(&key), "{own}");
            let mut link = json!({"_key": own, "_from": format!("{collection}/{end}"),
                "_to": "smell_specs/CS_01", "summary": "kept"});
            let mut names = with_links(names.clone(), "compliance_edges", &[&link]);
            // What a run noted that was stopped is what the next one uses.
            let id = format!("compliance_edges/{own}");
            let noted = names.links[&id].split_once('/').unwrap().1.to_owned();
            link[NEW_KEY] = json!(noted);
            assert_eq!(
                names.new_key(&link).unwrap(),
                (noted.clone(), true, vec![key.clone()])
            );

            let new = names.cleaned("compliance_edges", &link).unwrap();
            assert_eq!(new["_key"], noted);
            assert_eq!(new.as_object().unwrap().len(), 4, "{new}");
            assert!(!new.to_string().contains("salary"), "{new}");
            let hash = own.rsplit("__").next().unwrap();
            assert!(!new.to_string().contains(hash), "{new}");
            assert_eq!(
                (&new["_to"], &new["summary"]),
                (&link["_to"], &link["summary"])
            );
            // An entry of a workspace that points at the link follows it.
            let entry = json!({"target": id, "note": format!("see {id} there")});
            let moved = names.cleaned("hades_ws_entries", &entry).unwrap();
            assert_eq!(moved["target"], format!("compliance_edges/{noted}"));
            assert_eq!(moved["note"], format!("see compliance_edges/{noted} there"));
        }
        // Keys that somebody chose, and that say nothing of the file.
        for own in ["f2_x", "mine", "f2_"] {
            let link = json!({"_key": own, "_to": format!("codebase_files/{key}")});
            assert_eq!(names.new_key(&link), None, "{own}");
        }
        // Somebody's own field with this name is not taken for a key.
        let link = json!({"_key": "of-f2_salary", "_to": format!("codebase_files/{key}"),
            NEW_KEY: "mine"});
        let (new, noted, _) = names.new_key(&link).unwrap();
        assert!(new.starts_with("of-removed_") && !noted, "{new}");
    }

    /// Another project can have a file at the same place, and somebody's link to the removed
    /// one can be named so that the start of both keys is in it.
    #[test]
    fn what_is_of_a_file_of_the_same_place_in_another_project_stays() {
        let (names, key) = names_of("src/main.rs");
        let other = scoped_file_key(&"0b".repeat(16), "src/main.rs");
        let link = json!({"_key": "paper-f2_src_main_rs", "_from": "documents/paper",
            "_to": format!("codebase_files/{key}")});
        let mut names = with_links(names, "cites", &[&link]);
        assert_eq!(names.links.len(), 1);
        for text in [
            format!("codebase_files/{other}"),
            other.clone(),
            symbol_key(&other, "main", 1),
            compliance_edge_key("codebase_files", &other, "CS_01"),
            "f2_src_main_rs".into(),
            "paper-f2_src_main_rs".into(),
            // Ids that only begin or end like the one of the link.
            "cites/paper-f2_src_main_rs__2".into(),
            "cites/paper-f2_src_main_rs.b".into(),
            "my_cites/paper-f2_src_main_rs".into(),
            "a/cites/paper-f2_src_main_rs".into(),
            "cites/paper-f2_src_main_rs/b".into(),
        ] {
            let row = json!({"_key": "e", "target": text, &*text: {"at": [text]}});
            assert_eq!(names.cleaned("hades_ws_entries", &row), None, "{text}");
        }
        let same_key = json!({"_key": "paper-f2_src_main_rs", "_from": "documents/paper",
            "_to": format!("codebase_files/{other}")});
        assert_eq!(names.new_key(&same_key), None);
        assert_eq!(names.cleaned("other_edges", &same_key), None);
        let entry = json!({"target": "cites/paper-f2_src_main_rs"});
        let moved = names.cleaned("hades_ws_entries", &entry).unwrap();
        assert_eq!(moved["target"], names.links["cites/paper-f2_src_main_rs"]);
    }

    /// A name can be in the name of a field, at any depth. The old field goes.
    #[test]
    fn a_field_that_is_named_by_a_file_gets_another_name() {
        let (mut names, key) = names_of("salary.py");
        let row = json!({"_key": "k", &*key: 1, "attrs": {&*key: {"a": 2}}});
        let new = names.cleaned("cites", &row).unwrap();
        assert!(!new.to_string().contains("salary"), "{new}");
        assert_eq!(new.as_object().unwrap().len(), 3);
        assert_eq!(names.cleaned("cites", &new), None);
    }

    /// The database finds a row that only looks like one with the id of a link. It is not
    /// written, and it does not start another pass.
    #[tokio::test]
    async fn a_row_that_holds_no_name_is_not_written() {
        let page = |rows: Value| Reply::page(json!({"result": rows, "hasMore": false}));
        let step = |status: &str| Reply::page(json!({"result": {"id": "1", "status": status}}));
        let row = json!({"_key": "a", "target": "cites/of-f2_b"});
        let answers = vec![
            page(json!(["a"])),
            step("running"),
            page(json!([row])),
            step("committed"),
        ];
        let mut mock = Mock::new(answers).await;
        let (mut names, _) = names_of("salary.py");
        let none = HashSet::new();
        clean_collection(&mock.pool, "hades_ws_entries", &mut names, &none, None)
            .await
            .unwrap();
        for event in ["POST cursor", "POST transaction/begin", "POST cursor"] {
            mock.event(event).await;
        }
        mock.event("PUT transaction/1").await;
        assert!(mock.events.try_recv().is_err());
    }

    /// Whether a row can be written is told by writing it and taking that back.
    #[tokio::test]
    async fn a_row_that_is_only_tried_is_not_changed() {
        let page = |rows: Value| Reply::page(json!({"result": rows, "hasMore": false}));
        let step = |status: &str| Reply::page(json!({"result": {"id": "1", "status": status}}));
        let (mut names, key) = names_of("salary.py");
        let row = json!({"_key": "a", "target": format!("codebase_files/{key}")});
        let refused = || Reply {
            status: 400,
            ..Reply::page(json!({"error": true, "code": 400, "errorNum": 1620,
                "errorMessage": "x"}))
        };
        let keys = ["a".to_owned()];
        for (answer, can) in [(page(json!([])), true), (refused(), false)] {
            let mut mock = Mock::new(vec![
                step("running"),
                page(json!([row])),
                answer,
                step("aborted"),
            ])
            .await;
            let told = rewrite(&mock.pool, "hades_ws_entries", &keys, &mut names, true);
            assert_eq!(told.await.ok(), can.then_some(0));
            for event in ["POST transaction/begin", "POST cursor", "POST cursor"] {
                mock.event(event).await;
            }
            mock.event("DELETE transaction/1").await;
        }
    }

    /// A document has a random key, and a short text would be in every row.
    #[tokio::test]
    async fn an_id_that_says_nothing_asks_nothing() {
        let mut mock = Mock::new(vec![]).await;
        let ids = ["documents/x", "codebase_files/", "codebase_files/a"].map(String::from);
        let removed = [("a".to_owned(), ids.to_vec())];
        let left = names_left(&mock.pool, &removed, &mut Tried::default()).await;
        assert!(left.is_empty());
        assert!(mock.events.try_recv().is_err());
    }
}

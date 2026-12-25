//! One bounded read of a group and one page of what it holds (g11, s55).
//!
//! Nothing here writes. The counts of folders come from the stored summary, and
//! [`Freshness`] says whether it still fits the map. Everything else is read live,
//! in small responses.
//!
//! Every text of a stored row is cut by the query that reads it, and a stored
//! number comes back only when it is one, because any client with an entry can
//! store rows. A cut must not make two rows look like one to a cursor: so the
//! queries order by the value as it was cut or checked, and then by the key, and
//! the cursor carries exactly those two.
//!
//! A call takes several queries, and the map can change between them. So a last
//! query looks at the map again, and [`verdict`] says whether the reply stands. A
//! database with no map has no summary that could be old, and no last look.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Value, json};

use super::model::{
    Asked, CURSOR_REFUSED, Counts, Cursor, Group, Part, add_reading, check, file_child,
    folder_child, is_edge, may_be_group, place_json,
};
use super::overview_aql::{
    FIGURES, Held, Inside, MOST_WHOLE, PASSAGES, SYMBOLS, above_query, collections_page,
    counts_query, files_page, folders_page, group_query, home_key, inside_page, last_look,
    readings_query, rows_page,
};
use super::pass::{self, CODE_FILES, DOCUMENTS, Query, READINGS};
use super::{
    GROUPS, HELD_ELSEWHERE, LINKS, MAX_FOLDERS, OVERVIEW_TRIES, OverviewParams, RESPONSE_BYTES,
    RESPONSE_ROWS, SCAN_ROWS, SERVER_BYTES, WATCHED, relations,
};
use crate::db::crud::CollectionInfo;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;
use crate::home::rules::valid_key;
use crate::home::{FILES, FOLDERS, MAX_PATH_BYTES, ROOT_KEY, database_error};

/// ArangoDB's "resource limit exceeded": a query met its memory limit.
const RESOURCE_LIMIT: u32 = 32;
/// The collections that one query counts.
const COLLECTIONS_AT_ONCE: usize = 100;

/// The answer to one call.
#[derive(Debug, Clone)]
pub struct Overview {
    pub reply: Value,
    /// The summary is missing or old, and a new one could be made.
    pub wants_pass: bool,
}

/// Open one group: what it is, where it lies, and one page of what it holds.
pub async fn overview(pool: &ArangoPool, params: OverviewParams) -> Result<Overview, HandlerError> {
    let asked = check(&params)?;
    for left in (0..OVERVIEW_TRIES).rev() {
        if let Some(overview) = attempt(pool, &asked, left == 0).await? {
            return Ok(overview);
        }
    }
    Err(HandlerError::Conflict(format!(
        "the map or its summary changed while this group was read, in each of {OVERVIEW_TRIES} \
         tries, and nothing was returned"
    )))
}

/// What the first two reads of a try gave.
struct Look {
    /// Every collection of the database.
    there: Vec<CollectionInfo>,
    held: Held,
    /// The answer to [`group_query`], null in a database without `home_folders`.
    found: Value,
    /// Without one the database is grouped by its collections.
    has_map: bool,
    fresh: Freshness,
}

/// Read the group once. `None` when the map changed meanwhile and what was read
/// cannot be shown.
async fn attempt(
    pool: &ArangoPool,
    asked: &Asked,
    last: bool,
) -> Result<Option<Overview>, HandlerError> {
    let there = pass::collections(pool).await.map_err(read_error)?;
    // A name of a request reaches a statement only from here on: it is the name of
    // a collection that is there and may be shown.
    if let Group::Collection(name) = &asked.group {
        let shown = |c: &CollectionInfo| c.name == *name && may_be_group(name, is_edge(c));
        if !there.iter().any(shown) {
            return Err(invalid(
                "group",
                "this database shows no group of that name. A group is a folder, a file that \
                 was read, or a collection"
                    .into(),
            ));
        }
    }

    let held = Held {
        watched: pass::watched(&there),
        groups: there.iter().any(|c| c.name == GROUPS),
        links: there.iter().any(|c| c.name == LINKS),
    };
    let found = if held.has(FOLDERS) {
        one(pool, group_query(&held, asked)).await?
    } else {
        Value::Null
    };
    let look = Look {
        there,
        held,
        // The first batch of the map makes the row of the home folder.
        has_map: found["root"].as_u64().unwrap_or(0) > 0,
        fresh: Freshness::of(&found),
        found,
    };
    match &asked.group {
        Group::Folder(_) | Group::File(_) if !look.has_map || look.found["own"].is_null() => {
            return Err(HandlerError::NodeNotFound(asked.group.id()));
        }
        // The document or code file that it was read into can be gone too. The
        // file shows no reading then, and holds nothing.
        Group::File(_) if look.found["holds"].is_null() => {
            return Err(invalid(
                "group",
                format!(
                    "{} is mapped and was not read, so it holds nothing",
                    asked.group.id()
                ),
            ));
        }
        _ => {}
    }
    if asked.states.is_some() && !(look.has_map && look.fresh.current.is_some()) {
        return Err(HandlerError::Conflict(
            "state keeps folders by the stored summary, and this database has none yet".into(),
        ));
    }
    if look.has_map {
        return in_map(pool, asked, look, last).await;
    }
    Ok(Some(Overview {
        reply: page(pool, asked, &look, Vec::new()).await?,
        wants_pass: false,
    }))
}

/// A group of a database with a map.
async fn in_map(
    pool: &ArangoPool,
    asked: &Asked,
    look: Look,
    last: bool,
) -> Result<Option<Overview>, HandlerError> {
    let read = match above(pool, asked, &look.found).await? {
        Some(above) => Some(page(pool, asked, &look, above).await?),
        None => None,
    };
    let now = one(pool, last_look(&look.held)).await?;
    let mut fresh = look.fresh;
    match verdict(&look.found, &now, read.is_some(), last) {
        Verdict::Stands => {}
        Verdict::Old => fresh.outdate(),
        Verdict::Again | Verdict::Nothing => return Ok(None),
    }
    let Some(mut reply) = read else {
        return Err(invalid(
            "group",
            format!(
                "the folders above {} do not reach the home folder within {MAX_PATH_BYTES} \
                 bytes of path",
                asked.group.id()
            ),
        ));
    };
    reply["summary"] = fresh.to_json();
    Ok(Some(Overview {
        reply,
        wants_pass: fresh.wants_pass(look.held.groups && look.held.links),
    }))
}

/// What becomes of what a try read.
#[derive(Debug, PartialEq)]
enum Verdict {
    /// All of it is of one map, and its counts are of a summary that is kept.
    Stands,
    /// Read the group once more.
    Again,
    /// The last try: shown, with its summary as old.
    Old,
    /// The last try, and nothing of it can be shown.
    Nothing,
}

/// Compare the first read of a try with its last one.
///
/// A new summary alone is no change: the one before it is kept, and its counts are
/// still those of this map. Once that one is gone too, the pages after that moment
/// found no counts. `complete` is false when the folders above did not lead home,
/// which may be true only of two moments mixed.
fn verdict(found: &Value, now: &Value, complete: bool, last: bool) -> Verdict {
    let number = |value: &Value| value.as_u64().unwrap_or(0);
    let head = &found["head"];
    let same = number(&found["revision"]) == number(&now["revision"])
        && number(&head["mark"]) == number(&now["mark"]);
    let kept = head["current"].as_u64().is_none_or(|used| {
        [&now["current"], &now["previous"]]
            .iter()
            .any(|number| number.as_u64() == Some(used))
    });
    match (same && kept, last) {
        (true, _) => Verdict::Stands,
        (false, false) => Verdict::Again,
        (false, true) if kept && complete => Verdict::Old,
        (false, true) => Verdict::Nothing,
    }
}

/// The reply without its `summary`. `above` is what [`above`] gave.
async fn page(
    pool: &ArangoPool,
    asked: &Asked,
    look: &Look,
    mut above: Vec<(String, String)>,
) -> Result<Value, HandlerError> {
    let parts = parts(asked, look);
    // A file that was read again can hold another kind of rows than the page before.
    if let Some(cursor) = &asked.after
        && !parts.contains(&cursor.part)
    {
        return Err(invalid("after", CURSOR_REFUSED.into()));
    }
    let found = &look.found;
    let by_collection = asked.group == Group::Top && !look.has_map;
    // First, because the definitions of the graphs are the largest thing that a
    // call holds, and they are dropped before the children are read.
    let links = if by_collection {
        Some(links(pool, &look.there, asked.link_limit).await?)
    } else {
        None
    };

    let top = ("top".to_owned(), pool.database().to_owned());
    let mut outside = Vec::new();
    let (mut group, total) = match &asked.group {
        Group::Top if by_collection => {
            outside = groups_of(&look.there)
                .map(|name| (name.to_owned(), None))
                .collect();
            let group = json!({"id": top.0, "kind": "top", "name": top.1});
            (group, Some(outside.len() as u64))
        }
        Group::Top | Group::Folder(_) => {
            // Files are kept by their state, and a collection has none.
            if asked.group == Group::Top && asked.states.is_none() {
                outside = outside_the_map(pool, look).await?;
            }
            let counts = Counts::from_list(&found["counts"]);
            let group = if let Group::Folder(key) = &asked.group {
                folder_of(key, &found["own"], counts.as_ref())
            } else {
                let mut group = json!({"id": top.0, "kind": "top", "name": top.1});
                if let Some(counts) = counts {
                    group["counts"] = counts.to_json();
                }
                group
            };
            let rows = |of: &str| found[of].as_u64().unwrap_or(0);
            let total = rows("folders") + rows("files") + outside.len() as u64;
            (group, Some(total))
        }
        Group::File(_) => {
            let (id, counts) = reading_row(&found["holds"]).map_err(read_error)?;
            let mut group = file_child(&found["own"]);
            add_reading(&mut group, &id, counts);
            let [passages, symbols, figures] = counts;
            let total = if parts.contains(&Part::Symbols) {
                symbols
            } else {
                passages + figures
            };
            (group, Some(total))
        }
        Group::Collection(name) => {
            let rows = if look.has_map && is_read_into(name) {
                look.counted_outside(name)
            } else {
                Some(count(pool, &[name]).await?[0])
            };
            (collection_child(name, rows), rows)
        }
    };
    if asked.group != Group::Top {
        above.push(top);
        above.reverse();
    }
    let (place, groups) = place_json(&above);
    group["place"] = place;

    let (mut children, more) = children(pool, asked, look, parts, &outside).await?;
    if by_collection {
        // Only those of the page are counted.
        let names: Vec<&str> = children.iter().filter_map(|c| c["id"].as_str()).collect();
        let counts = count(pool, &names).await?;
        for (child, rows) in children.iter_mut().zip(counts) {
            child["counts"] = json!({"rows": rows});
        }
    }

    let order = match (&asked.group, parts) {
        (Group::Top, _) if by_collection => "collections by name",
        (Group::Top, _) => "folders, then files, then collections, each by name",
        (Group::Folder(_), _) => "folders, then files, each by name",
        (Group::File(_), [Part::Symbols]) => "symbols by line",
        (Group::File(_), _) => "passages in order, then figures by page",
        (Group::Collection(_), _) => "rows by key",
    };
    let mut reply = json!({
        "database": pool.database(),
        "grouping": if look.has_map { "map" } else { "collection" },
        "order": order,
        "more": more,
    });
    if let Some(total) = total {
        reply["children_total"] = json!(total);
    }
    // Moved in. `json!` would copy them, and hold the page twice.
    reply["group"] = group;
    reply["groups"] = groups;
    reply["children"] = Value::Array(children);
    if let Some((links, total)) = links {
        reply["links"] = Value::Array(links);
        reply["links_total"] = json!(total);
    }
    Ok(reply)
}

/// What the group holds, one part after the other.
fn parts(asked: &Asked, look: &Look) -> &'static [Part] {
    match &asked.group {
        Group::Top if !look.has_map => &[Part::Collections],
        Group::Top => &[Part::Folders, Part::Files, Part::Collections],
        Group::Folder(_) => &[Part::Folders, Part::Files],
        // The third value says that a code file was found.
        Group::File(_) if look.found["holds"][2] == true => &[Part::Symbols],
        Group::File(_) => &[Part::Passages, Part::Figures],
        Group::Collection(_) => &[Part::Rows],
    }
}

/// The first relations of a database with no map, and how many there are.
async fn links(
    pool: &ArangoPool,
    there: &[CollectionInfo],
    limit: usize,
) -> Result<(Vec<Value>, usize), HandlerError> {
    let graphs = relations::graphs(pool).await.map_err(read_error)?;
    let relations = relations::relations(graphs, there);
    let names: Vec<&str> = relations.iter().map(|r| r.name(there)).collect();
    let counts = count(pool, &names).await?;
    let total = relations.len();
    Ok((relations::links(relations, &counts, there, limit)?, total))
}

// ---------------------------------------------------------------------------
// The summary
// ---------------------------------------------------------------------------

/// What a reader can say about the stored summary: the `summary` part of a reply.
#[derive(Debug, PartialEq)]
pub(crate) struct Freshness {
    /// The number of the summary that readers use, `None` when there is none.
    pub current: Option<u64>,
    /// Something changed since it was made.
    pub stale: bool,
    computed_at: Value,
    /// Why no pass can make a new one, for the map as it is now.
    reason: Option<String>,
}

impl Freshness {
    /// From the answer to [`group_query`].
    ///
    /// Three things are compared, and one that differs is enough: the mark, the
    /// map's revision, and the number of rows of each collection that a summary is
    /// made from. So a mark that was lost, or a write that leaves none, is noticed.
    /// The counts of rows are the server's own on both sides, the home folder's own
    /// row among them.
    fn of(found: &Value) -> Self {
        let head = &found["head"];
        // A pass stores 0 where there is nothing yet.
        let number = |value: &Value| value.as_u64().unwrap_or(0);
        let (mark, revision) = (number(&head["mark"]), number(&found["revision"]));
        let current = head["current"].as_u64();
        let refused = &head["refused"];
        let reason = (refused["mark"].as_u64() == Some(mark)
            && refused["map_revision"].as_u64() == Some(revision))
        .then(|| {
            format!(
                "the map holds {} folders, and a summary is made of at most {MAX_FOLDERS}",
                number(&refused["folders"])
            )
        });
        Self {
            current,
            stale: current.is_none()
                || mark != number(&head["made_mark"])
                || revision != number(&head["map_revision"])
                || WATCHED
                    .iter()
                    .any(|name| found["rows"][name].as_u64() != head["rows"][name].as_u64()),
            computed_at: head["computed_at"].clone(),
            reason,
        }
    }

    /// The map changed after this was read. A refusal was for the map before.
    fn outdate(&mut self) {
        self.stale = true;
        self.reason = None;
    }

    /// `can_store` is whether the collections of a summary are there.
    fn wants_pass(&self, can_store: bool) -> bool {
        self.stale && can_store && self.reason.is_none()
    }

    fn to_json(&self) -> Value {
        let mut summary = match self.current {
            Some(revision) => json!({
                "revision": revision,
                "computed_at": self.computed_at,
                "stale": self.stale,
            }),
            None => json!({"missing": true}),
        };
        if let Some(reason) = &self.reason {
            summary["reason"] = json!(reason);
        }
        summary
    }
}

// ---------------------------------------------------------------------------
// The groups above
// ---------------------------------------------------------------------------

/// The folders above the group, nearest first, without the top. `None` when they do
/// not lead home.
///
/// It follows `parent`, which is one value, and not the containing edges: two edges
/// that end at one folder would make a walk fan out. More folders than one query
/// climbs take more than one, so a folder that is moved meanwhile can give
/// a way that never was. [`verdict`] finds that, and also when this gives `None`.
async fn above(
    pool: &ArangoPool,
    asked: &Asked,
    found: &Value,
) -> Result<Option<Vec<(String, String)>>, HandlerError> {
    let mut above = Above::default();
    if matches!(asked.group, Group::Top | Group::Collection(_)) {
        return Ok(Some(above.groups));
    }
    let mut next = found["own"]["parent"].as_str().map(str::to_owned);
    while let Some(key) = next.as_deref().filter(|key| *key != ROOT_KEY) {
        next = if valid_key(key) {
            above.step(&one(pool, above_query(key)).await?)
        } else {
            None
        };
    }
    Ok(next.map(|_| above.groups))
}

#[derive(Default)]
struct Above {
    /// The id and the name of each, nearest first.
    groups: Vec<(String, String)>,
    /// The bytes of their names, and a slash for each.
    path: usize,
}

impl Above {
    /// Take one answer to [`above_query`]. Returns the folder to go on from, which
    /// is [`ROOT_KEY`] at the end, or `None` when the way does not lead home.
    ///
    /// Each folder adds two bytes at least, so a ring ends as a long path does.
    fn step(&mut self, answer: &Value) -> Option<String> {
        for level in answer["chain"].as_array()? {
            let key = level[0].as_str()?;
            if key == ROOT_KEY {
                return Some(key.into());
            }
            if !valid_key(key) {
                return None;
            }
            let name = level[1].as_str().unwrap_or_default();
            self.path += name.len().max(1) + 1;
            // The last name has no slash after it.
            if self.path > MAX_PATH_BYTES + 1 {
                return None;
            }
            self.groups
                .push((format!("{FOLDERS}/{key}"), name.to_owned()));
        }
        answer["next"].as_str().map(str::to_owned)
    }
}

// ---------------------------------------------------------------------------
// The children
// ---------------------------------------------------------------------------

/// A child on its way into the page.
struct Row {
    /// Its place in the order, for the cursor after it.
    at: Cursor,
    child: Value,
    /// What the file was read into, when an edge says so.
    reading: Option<String>,
}

/// The page after the cursor, and the cursor of the next one.
async fn children(
    pool: &ArangoPool,
    asked: &Asked,
    look: &Look,
    parts: &'static [Part],
    outside: &[(String, Option<u64>)],
) -> Result<(Vec<Value>, Option<String>), HandlerError> {
    let held = &look.held;
    let folder = home_key(&asked.group);
    let states = asked.states.as_deref();
    let mut rows = Vec::new();
    // Where the page goes on when it looked at all the rows it may, and at no more.
    let mut looked_up_to = None;
    for (part, after) in parts_after(parts, asked.after.as_ref()) {
        // One more than the page holds tells whether there is a next one.
        let room = asked.limit + 1 - rows.len();
        if room == 0 {
            break;
        }
        rows.extend(match part {
            Part::Folders => {
                let query = folders_page(folder, look.fresh.current, states, after, room);
                read(pool, query, room, folder_row).await?
            }
            Part::Files if held.has(FILES) => {
                let query = files_page(folder, held.has(READINGS), states, after, room);
                read(pool, query, room, file_row).await?
            }
            Part::Collections if !outside.is_empty() => {
                let names: Vec<&str> = outside.iter().map(|(name, _)| name.as_str()).collect();
                let query = collections_page(&names, after, room);
                let names = read(pool, query, room, Ok).await?;
                collection_rows(&names, outside)
            }
            Part::Symbols => inside(pool, look, &SYMBOLS, after, room).await?,
            Part::Passages => inside(pool, look, &PASSAGES, after, room).await?,
            Part::Figures => inside(pool, look, &FIGURES, after, room).await?,
            Part::Rows => {
                let name = asked.group.id();
                let unread = look.has_map && is_read_into(&name) && held.has(READINGS);
                let page = one(pool, rows_page(&name, unread, after, room)).await?;
                if unread && page["looked"].as_u64() == Some(SCAN_ROWS.into()) {
                    looked_up_to = page["last"].as_str().map(row_at);
                }
                collection_page_rows(&name, page).map_err(read_error)?
            }
            _ => Vec::new(),
        });
    }
    let more = cut(&mut rows, asked.limit)
        .or(looked_up_to)
        .map(|last| last.encode(&asked.group));

    let ids: BTreeSet<&str> = rows.iter().filter_map(|r| r.reading.as_deref()).collect();
    let holds: HashMap<String, [u64; 3]> = if ids.is_empty() {
        HashMap::new()
    } else {
        let most = ids.len();
        let query = readings_query(&held.watched, &ids);
        read(pool, query, most, |row| reading_row(&row))
            .await?
            .into_iter()
            .collect()
    };
    let children = rows
        .into_iter()
        .map(|mut row| {
            // As in a pass, a reading whose document is not there counts as none.
            if let Some((id, counts)) = row.reading.and_then(|id| holds.get_key_value(&id)) {
                add_reading(&mut row.child, id, *counts);
            }
            row.child
        })
        .collect();
    Ok((children, more))
}

/// The parts that a page reads, in order, and the cursor for the first of them.
fn parts_after<'a>(
    parts: &'static [Part],
    after: Option<&'a Cursor>,
) -> impl Iterator<Item = (Part, Option<&'a Cursor>)> {
    parts
        .iter()
        .copied()
        .skip_while(move |part| after.is_some_and(|cursor| cursor.part != *part))
        .map(move |part| (part, after.filter(|cursor| cursor.part == part)))
}

/// The rows of one kind inside the document or code file that the opened file was
/// read into.
async fn inside(
    pool: &ArangoPool,
    look: &Look,
    what: &'static Inside,
    after: Option<&Cursor>,
    room: usize,
) -> Result<Vec<Row>, HandlerError> {
    let id = look.found["holds"][0].as_str().unwrap_or_default();
    match id.split_once('/') {
        Some((_, owner)) if look.held.has(what.collection) => {
            let query = inside_page(what, owner, after, room);
            read(pool, query, room, |row| inside_row(what, row)).await
        }
        _ => Ok(Vec::new()),
    }
}

/// A symbol, a passage or a figure. A text or a place that the row does not have
/// is left out.
fn inside_row(what: &Inside, mut row: Value) -> Result<Row, ArangoError> {
    let key = key_of(&row)?;
    let at = whole(&row["at"]);
    let mut child = json!({"id": format!("{}/{key}", what.collection), "kind": what.kind});
    for (shown, _, _) in what.texts {
        if row[shown].is_string() {
            child[shown] = row[shown].take();
        }
    }
    if !at.is_null() {
        child[what.place_name] = at.clone();
    }
    Ok(Row {
        at: Cursor {
            part: what.part,
            at,
            key,
        },
        child,
        reading: None,
    })
}

/// A checked number as an integer. The server can write a whole number that is
/// stored as a double in a form that JSON reads as one, and a cursor holds none.
fn whole(value: &Value) -> Value {
    match (value.as_i64(), value.as_f64()) {
        (Some(whole), _) => json!(whole),
        (None, Some(double)) if double.fract() == 0.0 && double.abs() <= MOST_WHOLE as f64 => {
            json!(double as i64)
        }
        _ => Value::Null,
    }
}

/// The rows of a page of a collection, from the answer to [`rows_page`]. A row
/// without a text to name it has its key.
fn collection_page_rows(collection: &str, mut page: Value) -> Result<Vec<Row>, ArangoError> {
    let Value::Array(rows) = page["rows"].take() else {
        return Err(ArangoError::Request(
            "a page of a collection came without its rows".into(),
        ));
    };
    rows.into_iter()
        .map(|row| {
            let key = key_of(&row)?;
            let name = row["name"].as_str().unwrap_or(&key);
            Ok(Row {
                child: json!({"id": format!("{collection}/{key}"), "kind": "row", "name": name}),
                at: row_at(&key),
                reading: None,
            })
        })
        .collect()
}

/// The place of a row of a collection, which is ordered by its key alone.
fn row_at(key: &str) -> Cursor {
    Cursor {
        part: Part::Rows,
        at: json!(key),
        key: key.into(),
    }
}

fn key_of(row: &Value) -> Result<String, ArangoError> {
    row["key"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| ArangoError::Request("a row of a group came without a key".into()))
}

/// Cut the rows to the page. Returns the place of its last row when some are left.
fn cut(rows: &mut Vec<Row>, limit: usize) -> Option<Cursor> {
    if rows.len() <= limit {
        return None;
    }
    rows.truncate(limit);
    rows.last().map(|row| row.at.clone())
}

fn cursor_of(part: Part, row: &Value) -> Result<Cursor, ArangoError> {
    match (&row["name"], row["key"].as_str()) {
        (Value::String(name), Some(key)) => Ok(Cursor {
            part,
            at: json!(name),
            key: key.into(),
        }),
        _ => Err(ArangoError::Request(
            "a row of the home map came without a name or a key".into(),
        )),
    }
}

/// A folder as a child or as the opened group, from a row that a query cut.
fn folder_of(key: &str, row: &Value, counts: Option<&Counts>) -> Value {
    let name = row["name"].as_str().unwrap_or_default();
    folder_child(
        key,
        name,
        row["present"] == true,
        row["closed"].as_str(),
        counts,
    )
}

fn folder_row(row: Value) -> Result<Row, ArangoError> {
    let at = cursor_of(Part::Folders, &row)?;
    let counts = Counts::from_list(&row["counts"]);
    Ok(Row {
        child: folder_of(&at.key, &row, counts.as_ref()),
        at,
        reading: None,
    })
}

fn file_row(row: Value) -> Result<Row, ArangoError> {
    Ok(Row {
        at: cursor_of(Part::Files, &row)?,
        child: file_child(&row),
        reading: row["reading"].as_str().map(str::to_owned),
    })
}

/// `[id, document?, code file?, passages, symbols, figures]`
fn reading_row(row: &Value) -> Result<(String, [u64; 3]), ArangoError> {
    let id = row[0]
        .as_str()
        .ok_or_else(|| ArangoError::Request("a reading came without its id".into()))?;
    Ok((
        id.to_owned(),
        [3, 4, 5].map(|at| row[at].as_u64().unwrap_or(0)),
    ))
}

/// A collection as a child or as the opened group.
fn collection_child(name: &str, rows: Option<u64>) -> Value {
    let mut child = json!({"id": name, "kind": "collection", "name": name});
    if let Some(rows) = rows {
        child["counts"] = json!({"rows": rows});
    }
    child
}

fn collection_rows(names: &[Value], outside: &[(String, Option<u64>)]) -> Vec<Row> {
    names
        .iter()
        .filter_map(|name| outside.iter().find(|(known, _)| name == known))
        .map(|(name, rows)| Row {
            at: Cursor {
                part: Part::Collections,
                at: json!(name),
                key: name.clone(),
            },
            child: collection_child(name, *rows),
            reading: None,
        })
        .collect()
}

/// The collections that may be shown as groups.
fn groups_of(there: &[CollectionInfo]) -> impl Iterator<Item = &str> {
    there
        .iter()
        .filter(|collection| may_be_group(&collection.name, is_edge(collection)))
        .map(|collection| collection.name.as_str())
}

/// Whether the mapper reads files into this collection. Beside a map it holds only
/// the rows that no mapped file was read into.
fn is_read_into(collection: &str) -> bool {
    [DOCUMENTS, CODE_FILES].contains(&collection)
}

impl Look {
    /// The number of rows beside the map, which only a pass counts. Before the
    /// first one nobody knows it.
    fn counted_outside(&self, collection: &str) -> Option<u64> {
        self.fresh.current?;
        self.found["head"]["outside"][collection].as_u64()
    }
}

/// The collections at the top that hold something outside the map, each with its
/// number of rows, if that is known.
async fn outside_the_map(
    pool: &ArangoPool,
    look: &Look,
) -> Result<Vec<(String, Option<u64>)>, HandlerError> {
    let (read_into, names): (Vec<&str>, Vec<&str>) = groups_of(&look.there)
        .filter(|name| !HELD_ELSEWHERE.contains(name))
        .partition(|name| is_read_into(name));
    let mut outside = Vec::new();
    for name in read_into {
        let counted = look.counted_outside(name);
        let rows = counted.or(look.found["rows"][name].as_u64());
        if rows.unwrap_or(0) > 0 {
            outside.push((name.to_owned(), counted));
        }
    }
    for (name, rows) in names.iter().zip(count(pool, &names).await?) {
        if rows > 0 {
            outside.push(((*name).to_owned(), Some(rows)));
        }
    }
    Ok(outside)
}

/// The number of rows of each of these collections, read in steps of
/// [`COLLECTIONS_AT_ONCE`].
async fn count(pool: &ArangoPool, names: &[&str]) -> Result<Vec<u64>, HandlerError> {
    let mut counts = Vec::with_capacity(names.len());
    for names in names.chunks(COLLECTIONS_AT_ONCE) {
        let found = one(pool, counts_query(names)).await?;
        counts.extend((0..names.len()).map(|at| found[at].as_u64().unwrap_or(0)));
    }
    Ok(counts)
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// Run a query of at most `most` rows, and keep what `take` makes of each.
async fn read<T: Send + 'static>(
    pool: &ArangoPool,
    (aql, bind): Query,
    most: usize,
    mut take: impl FnMut(Value) -> Result<T, ArangoError> + Send + 'static,
) -> Result<Vec<T>, HandlerError> {
    let limits = FoldLimits {
        batch_size: RESPONSE_ROWS,
        response_bytes: RESPONSE_BYTES,
        max_rows: most as u64,
        server_memory_bytes: SERVER_BYTES,
    };
    let keep = move |rows: &mut Vec<T>, row| {
        rows.push(take(row)?);
        Ok(())
    };
    query::query_fold(pool, &aql, bind, limits, Vec::new(), keep, ())
        .await
        .map_err(read_error)
}

/// Run a query that returns one value.
async fn one(pool: &ArangoPool, query: Query) -> Result<Value, HandlerError> {
    let row = read(pool, query, 1, Ok).await?.pop();
    row.ok_or_else(|| {
        read_error(ArangoError::Request(
            "a read of the overview returned no value".into(),
        ))
    })
}

fn invalid(name: &str, reason: String) -> HandlerError {
    HandlerError::InvalidParameter {
        name: name.into(),
        reason,
    }
}

/// A database error of an overview.
///
/// The memory limit can be met by the first request of a stream or by a later one.
/// `query_fold` sends both through the same transport, which makes an
/// [`ArangoError::Api`] of any HTTP error that carries a number.
fn read_error(source: ArangoError) -> HandlerError {
    match source {
        ArangoError::Api {
            error_num: RESOURCE_LIMIT,
            ..
        } => HandlerError::Conflict(format!(
            "one page of this group needs more than {} MiB on the database server, and none \
             was returned",
            SERVER_BYTES / (1024 * 1024)
        )),
        source => database_error(source, "reading the overview"),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use super::super::model::sent;
    use super::super::overview_aql::{CLIMB_STEP, TITLE_CHARS};
    use super::super::{AFTER_BYTES, CHILD_BYTES, PLACE_GROUPS, ROW_BYTES};
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::service::handler_error_code;

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    /// The answer to `group_query` for a summary that fits its map.
    fn found() -> Value {
        let rows: Map<String, Value> = WATCHED
            .iter()
            .enumerate()
            .map(|(n, name)| (name.to_string(), json!(n)))
            .collect();
        json!({
            "revision": 7, "root": 1, "rows": rows,
            "head": {
                "current": 3, "mark": 5, "made_mark": 5, "map_revision": 7, "rows": rows,
                "computed_at": "2026-12-24T18:03:11.000Z", "refused": null,
            },
        })
    }

    #[test]
    fn a_summary_is_old_when_one_thing_differs() {
        let fresh = Freshness::of(&found());
        assert_eq!((fresh.current, fresh.stale), (Some(3), false));
        assert!(!fresh.wants_pass(true));
        assert_eq!(
            fresh.to_json(),
            json!({"revision": 3, "computed_at": "2026-12-24T18:03:11.000Z", "stale": false})
        );

        let mut changes = vec!["/revision".to_owned(), "/head/mark".to_owned()];
        changes.extend(WATCHED.iter().map(|name| format!("/rows/{name}")));
        for change in changes {
            let mut found = found();
            *found.pointer_mut(&change).unwrap() = json!(99);
            let fresh = Freshness::of(&found);
            assert!(fresh.stale, "{change}");
            assert!(fresh.wants_pass(true), "{change}");
            assert!(!fresh.wants_pass(false), "{change}");
            assert_eq!(fresh.to_json()["stale"], true);
        }
    }

    #[test]
    fn a_reply_stands_while_its_map_and_its_summary_do() {
        use Verdict::{Again, Nothing, Old, Stands};
        let now = |revision: u64, mark: u64, current: u64, previous: u64| json!({"revision": revision, "mark": mark, "current": current, "previous": previous});
        // `found` is of revision 7, mark 5 and summary 3. The verdict before the
        // last try and in it, for a try that read all and for one that lost its way.
        for (now, before, in_last, lost) in [
            (now(7, 5, 3, 2), Stands, Stands, Stands),
            (now(7, 5, 4, 3), Stands, Stands, Stands),
            (now(7, 5, 5, 4), Again, Nothing, Nothing),
            (now(8, 5, 3, 2), Again, Old, Nothing),
            (now(7, 6, 3, 2), Again, Old, Nothing),
            (now(8, 6, 4, 3), Again, Old, Nothing),
            (now(8, 6, 5, 4), Again, Nothing, Nothing),
            // The head row is gone.
            (json!({"revision": 7}), Again, Nothing, Nothing),
        ] {
            assert_eq!(verdict(&found(), &now, true, false), before, "{now}");
            assert_eq!(verdict(&found(), &now, false, false), before, "{now}");
            assert_eq!(verdict(&found(), &now, true, true), in_last, "{now}");
            assert_eq!(verdict(&found(), &now, false, true), lost, "{now}");
        }

        // Without a summary there is no number that could go.
        let mut none = found();
        none["head"] = json!({"mark": 5});
        assert_eq!(verdict(&none, &now(7, 5, 1, 0), true, true), Stands);
        assert_eq!(verdict(&none, &now(8, 6, 2, 1), true, true), Old);
    }

    #[test]
    fn a_map_that_changed_is_old_and_its_refusal_is_over() {
        let mut found = found();
        found["head"]["refused"] = json!({"folders": 500_001, "mark": 5, "map_revision": 7});
        let mut fresh = Freshness::of(&found);
        assert!(fresh.reason.is_some());
        fresh.outdate();
        assert!(fresh.stale);
        assert!(fresh.wants_pass(true));
        assert!(fresh.to_json().get("reason").is_none());
    }

    #[test]
    fn a_missing_summary_wants_a_pass() {
        for head in [Value::Null, json!({"mark": 1, "next": 1})] {
            let mut found = found();
            found["head"] = head;
            let fresh = Freshness::of(&found);
            assert_eq!(fresh.current, None);
            assert_eq!(fresh.to_json(), json!({"missing": true}));
            assert!(fresh.wants_pass(true));
            assert!(!fresh.wants_pass(false));
        }
    }

    #[test]
    fn a_refused_map_wants_no_pass_until_it_changes() {
        let mut found = found();
        found["head"]["mark"] = json!(6);
        found["head"]["refused"] = json!({"folders": 500_001, "mark": 6, "map_revision": 7});
        let fresh = Freshness::of(&found);
        assert!(fresh.stale);
        assert!(!fresh.wants_pass(true));
        assert_eq!(
            fresh.to_json()["reason"],
            "the map holds 500001 folders, and a summary is made of at most 500000"
        );
        for changed in ["/revision", "/head/mark"] {
            let mut found = found.clone();
            *found.pointer_mut(changed).unwrap() = json!(8);
            let fresh = Freshness::of(&found);
            assert!(fresh.wants_pass(true), "{changed}");
            assert!(fresh.to_json().get("reason").is_none(), "{changed}");
        }
    }

    /// Follow `parents` from folder 1, with this name for each, as `above` does.
    /// Returns how many folders lie above, `None` when they do not lead home.
    fn climb(name: &str, parent: impl Fn(usize) -> Option<String>) -> Option<usize> {
        let mut above = Above::default();
        let mut next = key(1);
        for _ in 0..1_000 {
            if next == ROOT_KEY {
                return Some(above.groups.len());
            }
            let mut chain = Vec::new();
            let mut at = Some(next);
            for _ in 0..CLIMB_STEP {
                let row = match at.as_deref() {
                    None => json!([null, ""]),
                    Some(key) => json!([key, name]),
                };
                chain.push(row);
                at = at
                    .and_then(|key| usize::from_str_radix(&key, 16).ok())
                    .and_then(&parent);
            }
            next = above.step(&json!({"chain": chain, "next": at.unwrap_or_default()}))?;
            if next.is_empty() {
                return None;
            }
        }
        panic!("the climb did not end");
    }

    #[test]
    fn a_climb_ends_at_the_home_folder_or_at_the_path_limit() {
        let chain = |folders: usize| {
            move |n: usize| {
                Some(if n < folders {
                    key(n + 1)
                } else {
                    ROOT_KEY.into()
                })
            }
        };
        for folders in [1, 15, 16, 17, 40] {
            assert_eq!(climb("abc", chain(folders)), Some(folders));
        }
        // 2,048 names of one byte and the slashes between them are 4,095 bytes.
        assert_eq!(climb("a", chain(PLACE_GROUPS)), Some(PLACE_GROUPS));
        assert_eq!(climb("a", chain(PLACE_GROUPS + 1)), None);
        // A name that is missing counts as one byte, so it cannot climb for ever.
        assert_eq!(climb("", chain(PLACE_GROUPS + 1)), None);
        // 16 names of 255 bytes and 15 slashes are 4,095 bytes.
        let long = "a".repeat(255);
        assert_eq!(climb(&long, chain(16)), Some(16));
        assert_eq!(climb(&long, chain(17)), None);
        // 17 names of 240 bytes and 16 slashes are 4,096 bytes, the most there may be.
        assert_eq!(climb(&"a".repeat(240), chain(17)), Some(17));
        assert_eq!(climb(&"a".repeat(241), chain(17)), None);
        // A ring of two, a folder that is its own parent, and a missing parent.
        assert_eq!(climb("a", |n| Some(key(3 - n))), None);
        assert_eq!(climb("a", |n| Some(key(n))), None);
        assert_eq!(climb("a", |_| None), None);
    }

    fn row(part: Part, name: &str) -> Row {
        Row {
            at: Cursor {
                part,
                at: json!(name),
                key: key(1),
            },
            child: json!(name),
            reading: None,
        }
    }

    #[test]
    fn a_page_has_a_cursor_only_when_a_row_is_left() {
        let rows = |names: &[&str]| -> Vec<Row> {
            names.iter().map(|name| row(Part::Files, name)).collect()
        };
        let mut page = rows(&["a", "b"]);
        assert_eq!(cut(&mut page, 2), None);
        assert_eq!(page.len(), 2);
        let mut page = rows(&["a", "b", "c"]);
        assert_eq!(cut(&mut page, 2), Some(row(Part::Files, "b").at));
        assert_eq!(page.len(), 2);
        assert_eq!(cut(&mut Vec::new(), 1), None);
    }

    #[test]
    fn a_page_goes_on_in_the_part_of_its_cursor() {
        let parts = |after: Option<&Cursor>| -> Vec<(Part, bool)> {
            parts_after(&[Part::Folders, Part::Files, Part::Collections], after)
                .map(|(part, after)| (part, after.is_some()))
                .collect()
        };
        let (folders, files, collections) = (Part::Folders, Part::Files, Part::Collections);
        assert_eq!(
            parts(None),
            [(folders, false), (files, false), (collections, false)]
        );
        assert_eq!(
            parts(Some(&row(folders, "a").at)),
            [(folders, true), (files, false), (collections, false)]
        );
        assert_eq!(
            parts(Some(&row(files, "a").at)),
            [(files, true), (collections, false)]
        );
        assert_eq!(
            parts(Some(&row(collections, "a").at)),
            [(collections, true)]
        );
    }

    fn failure(status: u16, number: u32) -> Reply {
        Reply {
            status,
            body: json!({
                "error": true, "code": status, "errorNum": number, "errorMessage": "fixture"
            }),
            gate: None,
        }
    }

    #[tokio::test]
    async fn the_memory_limit_has_one_text_on_the_first_page_and_on_a_later_one() {
        let first = || Reply::page(json!({"id": "123", "result": [1], "hasMore": true}));
        for replies in [vec![failure(500, 32)], vec![first(), failure(500, 32)]] {
            let mock = Mock::new(replies).await;
            let error = read(&mock.pool, counts_query(&["a"]), 5, Ok)
                .await
                .unwrap_err();
            assert_eq!(handler_error_code(&error), "CONFLICT");
            assert_eq!(
                error.to_string(),
                "one page of this group needs more than 64 MiB on the database server, and \
                 none was returned"
            );
        }
        let mock = Mock::new(vec![failure(500, 4)]).await;
        let error = read(&mock.pool, counts_query(&["a"]), 5, Ok)
            .await
            .unwrap_err();
        assert_eq!(handler_error_code(&error), "QUERY_FAILED");
    }

    /// What the last query of a try answers, when nothing changed since `found`.
    fn unchanged() -> Value {
        json!({"revision": 7, "mark": 5, "current": 3, "previous": 2})
    }

    /// Call `overview` with these answers to the queries of each try. Returns what it
    /// answered, and how many requests it made.
    async fn scripted(
        params: Value,
        tries: Vec<Vec<Value>>,
    ) -> (Result<Overview, HandlerError>, usize) {
        let there = json!({"result": [
            {"name": FOLDERS, "type": 2}, {"name": GROUPS, "type": 2}, {"name": LINKS, "type": 2},
        ]});
        let mut replies = Vec::new();
        for queries in tries {
            replies.push(Reply::page(there.clone()));
            replies.extend(
                queries
                    .into_iter()
                    .map(|rows| Reply::page(json!({"result": rows, "hasMore": false}))),
            );
        }
        let mut mock = Mock::new(replies).await;
        let params = serde_json::from_value(params).unwrap();
        let answer = overview(&mock.pool, params).await;
        let mut requests = 0;
        while mock.events.try_recv().is_ok() {
            requests += 1;
        }
        (answer, requests)
    }

    fn child(name: &str) -> Value {
        json!({"key": key(1), "name": name, "present": true, "closed": null, "counts": null})
    }

    /// One try at the top: the state, a page with one folder, and the last look.
    fn at_top(name: &str, now: Value) -> Vec<Value> {
        vec![json!([found()]), json!([child(name)]), json!([now])]
    }

    fn with(field: &str, value: u64) -> Value {
        let mut now = unchanged();
        now[field] = json!(value);
        now
    }

    #[tokio::test]
    async fn a_page_is_read_again_when_the_map_or_its_summary_changed_meanwhile() {
        let (answer, requests) = scripted(json!({}), vec![at_top("a", unchanged())]).await;
        assert_eq!(answer.unwrap().reply["children"][0]["name"], "a");
        assert_eq!(requests, 4);

        // Two passes were published, so the number in use is not kept any more.
        let mut replaced = with("current", 5);
        replaced["previous"] = json!(4);
        for now in [with("revision", 8), with("mark", 6), replaced] {
            let tries = vec![at_top("a", now.clone()), at_top("b", unchanged())];
            let (answer, requests) = scripted(json!({}), tries).await;
            let answer = answer.unwrap();
            assert_eq!(answer.reply["children"][0]["name"], "b", "{now}");
            assert_eq!(answer.reply["summary"]["stale"], false);
            assert_eq!(requests, 8);
        }
        // One pass was: the number in use is the one before.
        let mut once = with("current", 4);
        once["previous"] = json!(3);
        let (answer, requests) = scripted(json!({}), vec![at_top("a", once)]).await;
        assert!(answer.is_ok());
        assert_eq!(requests, 4);
    }

    #[tokio::test]
    async fn a_map_that_changes_in_every_try_is_shown_as_old_or_not_at_all() {
        let tries = |now: Value| (0..3).map(|_| at_top("a", now.clone())).collect();
        let (answer, requests) = scripted(json!({}), tries(with("revision", 8))).await;
        let answer = answer.unwrap();
        assert_eq!(answer.reply["summary"]["stale"], true);
        assert!(answer.wants_pass);
        assert_eq!(requests, 12);

        let mut replaced = with("current", 5);
        replaced["previous"] = json!(4);
        let (answer, requests) = scripted(json!({}), tries(replaced)).await;
        let error = answer.unwrap_err();
        assert_eq!(handler_error_code(&error), "CONFLICT");
        assert_eq!(error.to_string(), CHANGED);
        assert_eq!(requests, 12);
    }

    #[tokio::test]
    async fn a_climb_that_fails_is_refused_only_when_nothing_changed() {
        let params = json!({"group": format!("{FOLDERS}/{}", key(1))});
        let mut state = found();
        state["own"] = child("a");
        state["own"]["parent"] = json!(key(2));
        let lost = json!([{"chain": [[null, ""]], "next": ""}]);
        let at = |now: Value| vec![json!([state]), lost.clone(), json!([now])];

        let (answer, requests) = scripted(params.clone(), vec![at(unchanged())]).await;
        let error = answer.unwrap_err();
        assert_eq!(handler_error_code(&error), "INVALID_PARAMS");
        assert!(error.to_string().contains("do not reach the home folder"));
        assert_eq!(requests, 4);

        let moved = with("revision", 8);
        let home = json!([{"chain": [[key(2), "b"], [ROOT_KEY, ""]], "next": ""}]);
        let good = vec![json!([state]), home, json!([]), json!([unchanged()])];
        let (answer, _) = scripted(params.clone(), vec![at(moved.clone()), good]).await;
        let place = &answer.unwrap().reply["group"]["place"];
        assert_eq!(*place, json!(["top", format!("{FOLDERS}/{}", key(2))]));

        let tries = (0..3).map(|_| at(moved.clone())).collect();
        let (answer, _) = scripted(params, tries).await;
        let error = answer.unwrap_err();
        assert_eq!(handler_error_code(&error), "CONFLICT");
        assert_eq!(error.to_string(), CHANGED);
    }

    const CHANGED: &str = "the map or its summary changed while this group was read, in each of 3 \
                           tries, and nothing was returned";

    #[tokio::test]
    async fn what_a_database_without_a_map_does_not_hold_is_refused() {
        let file = format!("home_files/{}", key(1));
        let folder = format!("home_folders/{}", key(1));
        let no_group = "invalid parameter 'group': this database shows no group of that name. A \
                        group is a folder, a file that was read, or a collection";
        for (group, code, text) in [
            ("nothing_here", "INVALID_PARAMS", no_group),
            ("notes_edges", "INVALID_PARAMS", no_group),
            ("hades_schema", "INVALID_PARAMS", no_group),
            (&file, "NOT_FOUND", &format!("node not found: {file}")),
            (&folder, "NOT_FOUND", &format!("node not found: {folder}")),
        ] {
            let there = json!({"result": [
                {"name": "notes_edges", "type": 3}, {"name": "hades_schema", "type": 2},
            ]});
            let mock = Mock::new(vec![Reply::page(there)]).await;
            let params = serde_json::from_value(json!({"group": group})).unwrap();
            let error = overview(&mock.pool, params).await.unwrap_err();
            assert_eq!(handler_error_code(&error), code, "{group}");
            assert_eq!(error.to_string(), text, "{group}");
        }
    }

    /// Call `overview` for a database with these collections, of which the ones in
    /// `edges` hold edges. `replies` answer the requests after the first. Returns
    /// what it answered, and the request and body of each of them.
    async fn asked_of(
        rows: &[&str],
        edges: &[&str],
        params: Value,
        replies: Vec<Value>,
    ) -> (Result<Overview, HandlerError>, Vec<(String, Value)>) {
        let list = |names: &[&str], kind: u32| -> Vec<Value> {
            names
                .iter()
                .map(|name| json!({"name": name, "type": kind}))
                .collect()
        };
        let there = [list(rows, 2), list(edges, 3)].concat();
        let replies = std::iter::once(json!({"result": there}))
            .chain(replies)
            .map(Reply::page)
            .collect();
        let mut mock = Mock::new(replies).await;
        let answer = overview(&mock.pool, serde_json::from_value(params).unwrap()).await;
        let mut events = Vec::new();
        while let Ok(event) = mock.events.try_recv() {
            events.push(event);
        }
        assert_eq!(events.remove(0).0, "GET collection");
        (answer, events)
    }

    fn rows(rows: Value) -> Value {
        json!({"result": rows, "hasMore": false})
    }

    #[tokio::test]
    async fn the_top_without_a_map_reads_relations_before_it_reads_children() {
        let graphs = json!({"graphs": [{"name": "g", "edgeDefinitions": [
            {"collection": "a_edges", "from": ["b"], "to": ["a"]},
            {"collection": "b_edges", "from": ["a"], "to": ["a"]},
        ]}]});
        let replies = vec![
            graphs,
            rows(json!([[2, 5]])),
            rows(json!(["a", "b"])),
            rows(json!([[7]])),
        ];
        let params = json!({"limit": 1, "link_limit": 1});
        let (answer, sent) = asked_of(
            &["b", "a", "chunks", "embeddings"],
            &["a_edges", "b_edges"],
            params,
            replies,
        )
        .await;
        let answer = answer.unwrap();
        assert!(!answer.wants_pass);
        let after = row(Part::Collections, "a").at;
        let after = Cursor {
            key: "a".into(),
            ..after
        };
        assert_eq!(
            answer.reply,
            json!({
                "database": "fixture", "grouping": "collection",
                "group": {"id": "top", "kind": "top", "name": "fixture", "place": []},
                "groups": {},
                "children": [
                    {"id": "a", "kind": "collection", "name": "a", "counts": {"rows": 7}},
                ],
                "children_total": 3, "order": "collections by name",
                "more": after.encode(&Group::Top),
                "links": [
                    {"relation": "b_edges", "from_groups": ["a"], "to_groups": ["a"], "count": 5},
                ],
                "links_total": 2,
            })
        );
        assert_eq!(sent[0].0, "GET gharial");
        let bound: Vec<&Value> = sent[1..]
            .iter()
            .map(|(_, body)| &body["bindVars"])
            .collect();
        assert_eq!(*bound[0], json!({"@c0": "a_edges", "@c1": "b_edges"}));
        assert_eq!(*bound[1], json!({"names": ["b", "a", "chunks"], "n": 2}));
        // Only the collection of the page is counted.
        assert_eq!(*bound[2], json!({"@c0": "a"}));
    }

    #[tokio::test]
    async fn many_collections_are_counted_in_steps() {
        let names: Vec<String> = (0..250).map(|n| format!("c{n}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let counts = |from: usize, to: usize| rows(json!([(from..to).collect::<Vec<_>>()]));
        let replies = vec![
            json!({"graphs": []}),
            rows(json!(names)),
            counts(0, 100),
            counts(100, 200),
            counts(200, 250),
        ];
        let (answer, sent) = asked_of(&names, &[], json!({"limit": 500}), replies).await;
        let reply = answer.unwrap().reply;
        for at in [0, 99, 100, 249] {
            assert_eq!(reply["children"][at]["counts"]["rows"], at);
        }
        assert_eq!(sent.len(), 5);
    }

    const MAPPED: [&str; 9] = [
        FOLDERS,
        FILES,
        GROUPS,
        LINKS,
        DOCUMENTS,
        CODE_FILES,
        "chunks",
        "figures",
        "codebase_symbols",
    ];

    /// The answer to `group_query` for file 1, which lies in the home folder and
    /// was read into this document or code file.
    fn file_found(holds: Value) -> Value {
        let mut found = found();
        found["own"] = json!({
            "key": key(1), "parent": ROOT_KEY, "name": "a.md", "state": "current",
            "route": "document", "size": 7, "mtime": null, "link": false,
        });
        found["holds"] = holds;
        found
    }

    async fn asked_of_file(
        params: Value,
        holds: Value,
        pages: Vec<Value>,
    ) -> (Result<Overview, HandlerError>, Vec<Value>) {
        let mut params = params;
        params["group"] = json!(format!("{FILES}/{}", key(1)));
        let replies = std::iter::once(json!([file_found(holds)]))
            .chain(pages)
            .chain([json!([unchanged()])])
            .map(rows)
            .collect();
        let (answer, sent) = asked_of(&MAPPED, &[READINGS], params, replies).await;
        let bound = sent
            .into_iter()
            .map(|(_, mut body)| body["bindVars"].take())
            .collect();
        (answer, bound)
    }

    #[tokio::test]
    async fn a_document_goes_on_from_its_passages_into_its_figures() {
        let holds = json!(["documents/doc", true, false, 2, 0, 3]);
        let passage = |key: &str, at: u32| json!({"key": key, "at": at});
        let figure = |key: &str, at: Value| json!({"key": key, "at": at, "name": null});
        let (answer, _) = asked_of_file(
            json!({"limit": 2}),
            holds.clone(),
            vec![
                json!([passage("p0", 0), passage("p1", 1)]),
                json!([figure("f0", Value::Null)]),
            ],
        )
        .await;
        let first = answer.unwrap().reply;
        assert_eq!(first["children_total"], 5);
        assert_eq!(first["order"], "passages in order, then figures by page");
        assert_eq!(first["group"]["reading"], "documents/doc");
        assert_eq!(first["group"]["place"], json!(["top"]));
        assert_eq!(
            first["children"],
            json!([
                {"id": "chunks/p0", "kind": "passage", "index": 0},
                {"id": "chunks/p1", "kind": "passage", "index": 1},
            ])
        );

        let (answer, bound) = asked_of_file(
            json!({"limit": 2, "after": first["more"]}),
            holds.clone(),
            vec![
                json!([]),
                json!([
                    figure("f0", Value::Null),
                    figure("f1", Value::Null),
                    // A whole number that is written as a double.
                    figure("f2", json!(4.0)),
                ]),
            ],
        )
        .await;
        assert_eq!(
            bound[1],
            json!({"owner": "doc", "n": 3, "at": 1, "key": "p1"})
        );
        assert_eq!(bound[2], json!({"owner": "doc", "n": 3}));
        let second = answer.unwrap().reply;
        assert_eq!(
            second["children"][1],
            json!({"id": "figures/f1", "kind": "figure"})
        );

        // The figure without a page is the place where the last page goes on.
        let (answer, bound) = asked_of_file(
            json!({"limit": 2, "after": second["more"]}),
            holds,
            vec![json!([figure("f2", json!(4.0))])],
        )
        .await;
        assert_eq!(
            bound[1],
            json!({"owner": "doc", "n": 3, "at": null, "key": "f1"})
        );
        let last = answer.unwrap().reply;
        assert_eq!(
            last["children"],
            json!([{"id": "figures/f2", "kind": "figure", "page": 4}])
        );
        assert_eq!(last["more"], Value::Null);
    }

    #[tokio::test]
    async fn a_file_whose_document_is_gone_is_refused_as_not_read() {
        let (answer, bound) = asked_of_file(json!({}), Value::Null, vec![]).await;
        assert_eq!(
            answer.unwrap_err().to_string(),
            format!(
                "invalid parameter 'group': home_files/{} is mapped and was not read, so it \
                 holds nothing",
                key(1)
            )
        );
        assert_eq!(bound.len(), 1);
    }

    #[tokio::test]
    async fn a_cursor_of_symbols_is_refused_once_the_file_is_a_document() {
        let symbol = Cursor {
            part: Part::Symbols,
            at: json!(3),
            key: "a".into(),
        };
        let after = symbol.encode(&Group::File(key(1)));
        let (answer, bound) = asked_of_file(
            json!({"after": after}),
            json!(["documents/doc", true, false, 2, 0, 3]),
            vec![],
        )
        .await;
        assert_eq!(
            answer.unwrap_err().to_string(),
            "invalid parameter 'after': the cursor was not given for this group"
        );
        assert_eq!(bound.len(), 1);
    }

    #[tokio::test]
    async fn a_page_that_looked_at_all_it_may_goes_on_from_there() {
        let mut state = found();
        state["head"]["outside"] = json!({DOCUMENTS: 12});
        for (looked, given, more) in [
            // Short, and empty, with more keys to look at.
            (5_000, vec!["a"], Some("k")),
            (5_000, vec![], Some("k")),
            // Full: it goes on after its own last row.
            (5_000, vec!["a", "b", "c"], Some("b")),
            // The collection ended.
            (4_999, vec!["a"], None),
        ] {
            let page: Vec<Value> = given
                .iter()
                .map(|key| json!({"key": key, "name": null}))
                .collect();
            let replies = vec![
                rows(json!([state])),
                rows(json!([{"looked": looked, "last": "k", "rows": page}])),
                rows(json!([unchanged()])),
            ];
            let params = json!({"group": DOCUMENTS, "limit": 2});
            let (answer, sent) = asked_of(&MAPPED, &[READINGS], params, replies).await;
            let reply = answer.unwrap().reply;
            let group = Group::Collection(DOCUMENTS.into());
            let expected = more.map(|key| row_at(key).encode(&group));
            assert_eq!(reply["more"], json!(expected), "{looked} {given:?}");
            assert_eq!(
                reply["children"].as_array().unwrap().len(),
                given.len().min(2)
            );
            assert_eq!(reply["children_total"], 12);
            assert_eq!(reply["group"]["counts"], json!({"rows": 12}));
            assert_eq!(sent[1].1["bindVars"]["scan"], 5_000);
        }
    }

    #[tokio::test]
    async fn a_collection_beside_a_map_is_read_again_when_the_map_changed() {
        let attempt = |now: Value| {
            vec![
                rows(json!([found()])),
                rows(json!([[1]])),
                rows(json!([{"looked": 1, "last": "a", "rows": [{"key": "a", "name": "n"}]}])),
                rows(json!([now])),
            ]
        };
        let there = json!({"result": [
            {"name": FOLDERS, "type": 2}, {"name": "notes_nodes", "type": 2},
        ]});
        let replies = [
            attempt(with("revision", 8)),
            vec![there],
            attempt(unchanged()),
        ]
        .concat();
        let params = json!({"group": "notes_nodes"});
        let (answer, sent) = asked_of(&[FOLDERS, "notes_nodes"], &[], params, replies).await;
        let reply = answer.unwrap().reply;
        assert_eq!(sent.len(), 9);
        assert_eq!(reply["grouping"], "map");
        assert_eq!(reply["summary"]["stale"], false);
        assert_eq!(
            reply["children"],
            json!([{"id": "notes_nodes/a", "kind": "row", "name": "n"}])
        );
        assert_eq!(reply["children_total"], 1);
        // Only `documents` and `codebase_files` are looked at for readings.
        assert!(sent[2].1["bindVars"].get("name").is_none());
    }

    #[test]
    fn only_a_whole_number_is_a_place() {
        for (value, place) in [
            (json!(3), json!(3)),
            (json!(-2), json!(-2)),
            (json!(3.0), json!(3)),
            (json!(-0.0), json!(0)),
            (json!(1.5), Value::Null),
            (json!(1e300), Value::Null),
            (json!("3"), Value::Null),
            (Value::Null, Value::Null),
        ] {
            let place_of = whole(&value);
            assert_eq!(place_of, place, "{value}");
            // The cursor takes what comes out, whatever went in.
            let cursor = Cursor {
                part: Part::Symbols,
                at: place_of,
                key: "a".into(),
            };
            let group = Group::File(key(1));
            let text = cursor.encode(&group);
            assert_eq!(Cursor::decode(&text, &group), Some(cursor), "{value}");
        }
    }

    /// The longest child of each kind, from the longest value that a query lets
    /// through. A control character is seven bytes as MCP sends it, and a quote,
    /// which the name of a collection may hold, is four.
    #[test]
    fn the_largest_row_of_each_kind_fits_its_limit() {
        let key = "k".repeat(254);
        for what in [&SYMBOLS, &PASSAGES, &FIGURES] {
            let mut row = json!({"key": key, "at": -MOST_WHOLE});
            for (shown, _, chars) in what.texts {
                row[shown] = json!("\u{1}".repeat(*chars));
            }
            let child = inside_row(what, row).unwrap().child;
            assert_eq!(child.as_object().unwrap().len(), 3 + what.texts.len());
            assert!(sent(&child) <= CHILD_BYTES, "{} bytes", sent(&child));
        }

        let collection = "\"".repeat(256);
        let rows = json!([{"key": key, "name": "\u{1}".repeat(TITLE_CHARS)}]);
        let page = collection_page_rows(&collection, json!({"rows": rows})).unwrap();
        let bytes = sent(&page[0].child);
        println!("the largest row of a collection is {bytes} bytes");
        assert!((CHILD_BYTES..=ROW_BYTES).contains(&bytes), "{bytes} bytes");
        let child = collection_child(&collection, Some(u64::MAX));
        assert!(sent(&child) <= CHILD_BYTES, "{} bytes", sent(&child));
        let more = page[0].at.encode(&Group::Collection(collection));
        assert!(more.len() <= AFTER_BYTES, "{} bytes", more.len());
    }

    /// The ways to read without a limit on the bytes that are buffered.
    fn unlimited(source: &str) -> Vec<String> {
        let code = source.split("\nmod tests {").next().unwrap();
        let code: String = code.split_whitespace().collect();
        let mut found = Vec::new();
        for way in ["query::query(", "list_collections(pool", "pool.writer()"] {
            found.extend(code.matches(way).map(str::to_owned));
        }
        // A statement that writes returns one small value.
        for call in code.split("query_single(").skip(1) {
            let mut open = 1;
            let end = call.find(|c| {
                open += i32::from(c == '(') - i32::from(c == ')');
                open == 0
            });
            let arguments = &call[..end.unwrap()];
            if !arguments.ends_with("ExecutionTarget::Writer") {
                found.push(format!("query_single({arguments})"));
            }
        }
        for client in code.split("pool.reader()").skip(1) {
            if !client.starts_with(".clone().with_response_limit(RESPONSE_BYTES)") {
                found.push("pool.reader()".into());
            }
        }
        found
    }

    #[test]
    fn no_read_of_nav_is_unlimited() {
        let files = [
            ("overview.rs", include_str!("overview.rs")),
            ("overview_aql.rs", include_str!("overview_aql.rs")),
            ("relations.rs", include_str!("relations.rs")),
            ("pass.rs", include_str!("pass.rs")),
            ("mark.rs", include_str!("mark.rs")),
        ];
        let found: Vec<_> = files
            .into_iter()
            .map(|(name, source)| (name, unlimited(source)))
            .filter(|(_, ways)| !ways.is_empty())
            .collect();
        assert!(found.is_empty(), "{found:?}");
        for (easy, ways) in [
            ("query::query(pool, aql)", 1),
            ("crud::list_collections(pool, true)", 1),
            (
                "query::query_single(pool, f(a), None, ExecutionTarget::Reader)",
                1,
            ),
            (
                "query::query_single(\n  pool,\n  ExecutionTarget::Writer)",
                0,
            ),
            ("pool.reader().get(path)", 1),
            ("pool.writer().get(path)", 1),
        ] {
            assert_eq!(unlimited(easy).len(), ways, "{easy}");
        }
    }
}

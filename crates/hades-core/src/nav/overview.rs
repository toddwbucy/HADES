//! One bounded read of a group and one page of what it holds (g11, s55).
//!
//! Nothing here writes. The counts of folders come from the stored summary, and
//! [`Freshness`] says whether it still fits the map. Everything else is read live,
//! in small responses.
//!
//! Every text of a stored row is cut by the query that reads it, and a stored
//! number comes back only when it is one, because any client with an entry can
//! store rows. A cut must not make two rows look like one
//! to a cursor: so the queries order by the cut name and then by the key, and the
//! cursor carries exactly those two.
//!
//! A call takes several queries, and the map can change between them. So a last
//! query looks at the map again, and [`verdict`] says whether the reply stands.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Map, Value, json};

use super::model::{
    Asked, Counts, Cursor, Group, Part, add_reading, check, file_child, folder_child, may_be_group,
    number_aql, place_json,
};
use super::pass::{
    self, CODE_FILES, DOCUMENTS, KEY_SHAPE, PARENT_CHARS, Query, READINGS, reading_aql,
    revision_number, state_fields,
};
use super::{
    GROUPS, HEAD, HELD_ELSEWHERE, LINKS, MAX_FOLDERS, OVERVIEW_TRIES, OverviewParams,
    RESPONSE_BYTES, RESPONSE_ROWS, SERVER_BYTES, WATCHED,
};
use crate::db::crud::CollectionInfo;
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;
use crate::home::rules::valid_key;
use crate::home::{
    FILES, FOLDERS, MAX_NAME_BYTES, MAX_PATH_BYTES, ROOT_KEY, STATES, database_error,
};

/// ArangoDB's "resource limit exceeded": a query met its memory limit.
const RESOURCE_LIMIT: u32 = 32;
/// The characters that are read of a name. A name of at most [`MAX_NAME_BYTES`]
/// bytes has no more characters than that, so only a damaged one is cut. A cut
/// name takes no more room as JSON than the longest good one: a character is at
/// most four bytes, or six as `\u0001`.
const NAME_CHARS: usize = MAX_NAME_BYTES;
/// The characters that are read of `closed`. The longest reason has 16.
pub(super) const CLOSED_CHARS: usize = 16;
/// The characters that are read of a time. The one shape has 30.
const TIME_CHARS: usize = 31;
/// The characters that are read of what a reading ends at. `codebase_files/` and
/// the longest key are 269, so an id that is cut names nothing.
const READING_CHARS: usize = 270;
/// How many folders up one query climbs. Most home folders are less deep.
const CLIMB_STEP: usize = 16;
/// The collections that one query counts.
const COLLECTIONS_AT_ONCE: usize = 100;

// The longest row of a page. A character takes at most six bytes of JSON, and
// 1,024 bytes hold a key, 16 counts of at most 24 bytes, the field names and the
// rest.
const _: () = assert!(
    RESPONSE_ROWS as usize * (6 * (NAME_CHARS + CLOSED_CHARS + TIME_CHARS + READING_CHARS) + 1_024)
        < RESPONSE_BYTES
);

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

/// Read the group once. `None` when the map changed meanwhile and what was read
/// cannot be shown.
async fn attempt(
    pool: &ArangoPool,
    asked: &Asked,
    last: bool,
) -> Result<Option<Overview>, HandlerError> {
    let there = pass::collections(pool).await.map_err(read_error)?;
    if let Group::Collection(name) = &asked.group {
        let shown = |c: &CollectionInfo| c.name == *name && may_be_group(name, is_edge(c));
        return Err(if there.iter().any(shown) {
            not_opened(&asked.group)
        } else {
            invalid(
                "group",
                "this database shows no group of that name. A group is a folder, a file that \
                 was read, or a collection"
                    .into(),
            )
        });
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
    // The first batch of the map makes the row of the home folder.
    let has_map = found["root"].as_u64().unwrap_or(0) > 0;
    match &asked.group {
        Group::Top if !has_map => Err(not_opened(&asked.group)),
        Group::Folder(_) | Group::File(_) if !has_map || found["own"].is_null() => {
            Err(HandlerError::NodeNotFound(asked.group.id()))
        }
        Group::File(_) if found["own"]["read"] != true => Err(invalid(
            "group",
            format!(
                "{} is mapped and was not read, so it holds nothing",
                asked.group.id()
            ),
        )),
        Group::File(_) | Group::Collection(_) => Err(not_opened(&asked.group)),
        Group::Top | Group::Folder(_) => folder(pool, asked, &there, &held, &found, last).await,
    }
}

/// The refusal of a group that exists and that the next change opens (g11, s55).
/// It is an error, so that nobody reads it as a group that holds nothing.
fn not_opened(group: &Group) -> HandlerError {
    HandlerError::ServiceError(format!(
        "graph_overview opens the folders of a home map, and not yet this group: {}",
        group.id()
    ))
}

/// The top of a map, or one of its folders.
async fn folder(
    pool: &ArangoPool,
    asked: &Asked,
    there: &[CollectionInfo],
    held: &Held,
    found: &Value,
    last: bool,
) -> Result<Option<Overview>, HandlerError> {
    let mut fresh = Freshness::of(found);
    if asked.states.is_some() && fresh.current.is_none() {
        return Err(HandlerError::Conflict(
            "state keeps folders by the stored summary, and this database has none yet".into(),
        ));
    }

    let read = match above(pool, asked, found).await? {
        Some(above) => Some(page(pool, asked, there, held, found, &fresh, above).await?),
        None => None,
    };
    let now = one(pool, last_look(held)).await?;
    match verdict(found, &now, read.is_some(), last) {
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
        wants_pass: fresh.wants_pass(held.groups && held.links),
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
    there: &[CollectionInfo],
    held: &Held,
    found: &Value,
    fresh: &Freshness,
    mut above: Vec<(String, String)>,
) -> Result<Value, HandlerError> {
    let counts = Counts::from_list(&found["counts"]);
    let top = ("top".to_owned(), pool.database().to_owned());
    let mut group = if let Group::Folder(key) = &asked.group {
        above.push(top);
        above.reverse();
        folder_of(key, &found["own"], counts.as_ref())
    } else {
        let mut group = json!({"id": top.0, "kind": "top", "name": top.1});
        if let Some(counts) = counts {
            group["counts"] = counts.to_json();
        }
        group
    };
    let (place, groups) = place_json(&above);
    group["place"] = place;

    // Files are kept by their state, and a collection has none.
    let outside = if asked.group == Group::Top && asked.states.is_none() {
        outside_the_map(pool, there, found, fresh).await?
    } else {
        Vec::new()
    };
    let total = found["folders"].as_u64().unwrap_or(0)
        + found["files"].as_u64().unwrap_or(0)
        + outside.len() as u64;
    let (children, more) = children(pool, asked, held, fresh.current, &outside).await?;

    let order = match asked.group {
        Group::Top => "folders, then files, then collections, each by name",
        _ => "folders, then files, each by name",
    };
    let mut reply = json!({
        "database": pool.database(),
        "grouping": "map",
        "children_total": total,
        "order": order,
        "more": more,
    });
    // Moved in. `json!` would copy them, and hold the page twice.
    reply["group"] = group;
    reply["groups"] = groups;
    reply["children"] = Value::Array(children);
    Ok(reply)
}

/// The collections that the statements of a call may name.
pub(super) struct Held {
    watched: Vec<&'static str>,
    groups: bool,
    links: bool,
}

impl Held {
    fn has(&self, name: &str) -> bool {
        self.watched.contains(&name)
    }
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
/// that end at one folder would make a walk fan out. More than [`CLIMB_STEP`]
/// folders take more than one query, so a folder that is moved meanwhile can give
/// a way that never was. [`verdict`] finds that, and also when this gives `None`.
async fn above(
    pool: &ArangoPool,
    asked: &Asked,
    found: &Value,
) -> Result<Option<Vec<(String, String)>>, HandlerError> {
    let mut above = Above::default();
    if asked.group == Group::Top {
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

/// The keys and names of [`CLIMB_STEP`] folders, the first one `@key`, and the
/// parent of the last. Each step is one read by key.
pub(super) fn above_query(key: &str) -> Query {
    let mut steps = String::new();
    let mut chain = Vec::new();
    let mut parent = "@key".to_owned();
    for n in 0..CLIMB_STEP {
        // "-" is the key of no row. It keeps a missing parent from making an id
        // without a key.
        steps.push_str(&format!(
            "LET d{n} = DOCUMENT(CONCAT(\"{FOLDERS}/\", NOT_NULL({parent}, \"-\"))) "
        ));
        chain.push(format!("[d{n}._key, LEFT(d{n}.name, {NAME_CHARS})]"));
        parent = format!("d{n}.parent");
    }
    (
        format!(
            "{steps}RETURN {{chain: [{}], next: LEFT({parent}, {PARENT_CHARS})}}",
            chain.join(", ")
        ),
        json!({"key": key}),
    )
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
    held: &Held,
    summary: Option<u64>,
    outside: &[(String, Option<u64>)],
) -> Result<(Vec<Value>, Option<String>), HandlerError> {
    let folder = home_key(&asked.group);
    let states = asked.states.as_deref();
    let mut rows = Vec::new();
    for (part, after) in parts_after(asked.after.as_ref()) {
        // One more than the page holds tells whether there is a next one.
        let room = asked.limit + 1 - rows.len();
        if room == 0 {
            break;
        }
        rows.extend(match part {
            Part::Folders => {
                let query = folders_page(folder, summary, states, after, room);
                read(pool, query, room, folder_row).await?
            }
            Part::Files if held.has(FILES) => {
                let query = files_page(folder, held.has(READINGS), states, after, room);
                read(pool, query, room, file_row).await?
            }
            Part::Collections if !outside.is_empty() => {
                let query = collections_page(outside, after, room);
                let names = read(pool, query, room, Ok).await?;
                collection_rows(&names, outside)
            }
            _ => Vec::new(),
        });
    }
    let more = cut(&mut rows, asked.limit).map(|last| last.encode(&asked.group));

    let ids: BTreeSet<&str> = rows.iter().filter_map(|r| r.reading.as_deref()).collect();
    let holds: HashMap<String, [u64; 3]> = if ids.is_empty() {
        HashMap::new()
    } else {
        let most = ids.len();
        let query = readings_query(&held.watched, &ids);
        read(pool, query, most, reading_row)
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
fn parts_after(after: Option<&Cursor>) -> impl Iterator<Item = (Part, Option<&Cursor>)> {
    [Part::Folders, Part::Files, Part::Collections]
        .into_iter()
        .skip_while(move |part| after.is_some_and(|cursor| cursor.part != *part))
        .map(move |part| (part, after.filter(|cursor| cursor.part == part)))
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
fn reading_row(row: Value) -> Result<(String, [u64; 3]), ArangoError> {
    let id = row[0]
        .as_str()
        .ok_or_else(|| ArangoError::Request("a reading came without its id".into()))?;
    Ok((
        id.to_owned(),
        [3, 4, 5].map(|at| row[at].as_u64().unwrap_or(0)),
    ))
}

fn collection_rows(names: &[Value], outside: &[(String, Option<u64>)]) -> Vec<Row> {
    let row = |(name, rows): &(String, Option<u64>)| {
        let mut child = json!({"id": name, "kind": "collection", "name": name});
        if let Some(rows) = rows {
            child["counts"] = json!({"rows": rows});
        }
        Row {
            at: Cursor {
                part: Part::Collections,
                at: json!(name),
                key: name.clone(),
            },
            child,
            reading: None,
        }
    };
    names
        .iter()
        .filter_map(|name| outside.iter().find(|(known, _)| name == known))
        .map(row)
        .collect()
}

/// The collections at the top that hold something outside the map, each with its
/// number of rows.
///
/// `documents` and `codebase_files` show the rows that no mapped file was read
/// into, which only a pass counts. Before the first one they show no number.
async fn outside_the_map(
    pool: &ArangoPool,
    there: &[CollectionInfo],
    found: &Value,
    fresh: &Freshness,
) -> Result<Vec<(String, Option<u64>)>, HandlerError> {
    let mut outside = Vec::new();
    let mut names = Vec::new();
    for collection in there {
        let name = collection.name.as_str();
        if !may_be_group(name, is_edge(collection)) || HELD_ELSEWHERE.contains(&name) {
            continue;
        }
        if name != DOCUMENTS && name != CODE_FILES {
            names.push(name);
            continue;
        }
        let counted = fresh
            .current
            .and_then(|_| found["head"]["outside"][name].as_u64());
        if counted.or(found["rows"][name].as_u64()).unwrap_or(0) > 0 {
            outside.push((name.to_owned(), counted));
        }
    }
    for names in names.chunks(COLLECTIONS_AT_ONCE) {
        let counts = one(pool, counts_query(names)).await?;
        for (at, name) in names.iter().enumerate() {
            let rows = counts[at].as_u64().unwrap_or(0);
            if rows > 0 {
                outside.push(((*name).to_owned(), Some(rows)));
            }
        }
    }
    Ok(outside)
}

fn is_edge(collection: &CollectionInfo) -> bool {
    collection.collection_type != CollectionInfo::DOCUMENT_TYPE
}

// ---------------------------------------------------------------------------
// The statements
// ---------------------------------------------------------------------------

/// The key that the children of this group have as their parent.
fn home_key(group: &Group) -> &str {
    match group {
        Group::Folder(key) | Group::File(key) => key,
        Group::Top | Group::Collection(_) => ROOT_KEY,
    }
}

/// The rows directly in a folder, one for each good key.
///
/// A row with another key is left out of the page and of the total, as it is left
/// out of every count of a summary: it has no id that a call could open.
fn inside(collection: &str) -> String {
    format!(
        "FOR d IN {collection} FILTER d.parent == @folder FILTER REGEX_TEST(d._key, \"{KEY_SHAPE}\")"
    )
}

/// The row of the folder `d` in the summary with this number.
fn in_summary(number: &str) -> String {
    format!("LET s = DOCUMENT(CONCAT(\"{GROUPS}/\", {number}, \"_\", d._key))")
}

/// Keeps the folders with a file in one of the states somewhere below.
const HOLDS_STATE: &str =
    "FILTER LENGTH(FOR x IN @states FILTER s.counts.state[x] > 0 RETURN 1) > 0";

/// The state of the file `d`. One that nobody writes is `drifted`, as
/// `home::rules::known_state` reads it for the counts of a summary. So the filter,
/// the child and the counts agree.
fn known_state() -> String {
    format!(
        "LET state = d.state IN {} ? d.state : \"drifted\"",
        json!(STATES)
    )
}

/// What a reader needs of the head row `h`. Each number is named, so nothing else
/// that may stand there comes back.
fn head_fields() -> String {
    let numbers = |of: &str, names: &[&str]| {
        let fields: Vec<String> = names
            .iter()
            .map(|name| format!("{name}: {}", number_aql(&format!("{of}.{name}"))))
            .collect();
        fields.join(", ")
    };
    format!(
        "{}, refused: {{{}}}, rows: {{{}}}, outside: {{{}}}, \
         computed_at: LEFT(h.computed_at, {TIME_CHARS})",
        numbers("h", &["current", "mark", "made_mark", "map_revision"]),
        numbers("h.refused", &["folders", "mark", "map_revision"]),
        numbers("h.rows", &WATCHED),
        numbers("h.outside", &[DOCUMENTS, CODE_FILES]),
    )
}

/// The last query of a try: what [`verdict`] compares with the first one.
pub(super) fn last_look(held: &Held) -> Query {
    let head = if held.groups {
        format!("FIRST(FOR d IN {GROUPS} FILTER d._key == \"{HEAD}\" RETURN d)")
    } else {
        "null".into()
    };
    let fields = ["mark", "current", "previous"]
        .map(|name| format!("{name}: {}", number_aql(&format!("h.{name}"))));
    (
        format!(
            "LET h = {head} RETURN {{revision: {}, {}}}",
            revision_number(),
            fields.join(", ")
        ),
        json!({}),
    )
}

/// The state of the summary, the group's own row, and how much it holds: one
/// query, so all of it is of one moment.
pub(super) fn group_query(held: &Held, asked: &Asked) -> Query {
    let states = asked.states.is_some();
    let (head, stored) = if held.groups {
        (
            format!(
                "FIRST(FOR h IN {GROUPS} FILTER h._key == \"{HEAD}\" RETURN {{{}}})",
                head_fields()
            ),
            format!("DOCUMENT(CONCAT(\"{GROUPS}/\", head.current, \"_\", @folder))"),
        )
    } else {
        ("null".into(), "null".into())
    };
    let own = match &asked.group {
        Group::File(_) if !held.has(FILES) => "null".into(),
        Group::File(_) => {
            let read = if held.has(READINGS) {
                format!(
                    "LENGTH(FOR e IN {READINGS} FILTER e._from == CONCAT(\"{FILES}/\", d._key) \
                     LIMIT 1 RETURN 1) > 0"
                )
            } else {
                "false".into()
            };
            format!("FIRST(FOR d IN {FILES} FILTER d._key == @folder RETURN {{read: {read}}})")
        }
        _ => format!(
            "FIRST(FOR d IN {FOLDERS} FILTER d._key == @folder RETURN {{\
               parent: LEFT(d.parent, {PARENT_CHARS}), {}}})",
            folder_fields()
        ),
    };
    let folders = match (states, held.groups) {
        (false, _) => format!("LENGTH({} RETURN 1)", inside(FOLDERS)),
        (true, true) => format!(
            "LENGTH({} {} {HOLDS_STATE} RETURN 1)",
            inside(FOLDERS),
            in_summary("head.current")
        ),
        // Without a summary the call is refused.
        (true, false) => "0".into(),
    };
    let files = if !held.has(FILES) {
        "0".into()
    } else if states {
        format!(
            "LENGTH({} {} FILTER state IN @states RETURN 1)",
            inside(FILES),
            known_state()
        )
    } else {
        format!("LENGTH({} RETURN 1)", inside(FILES))
    };
    let aql = format!(
        "LET head = {head} LET stored = {stored} RETURN {{{}, head, own: {own}, \
           counts: {}, folders: {folders}, files: {files}}}",
        state_fields(&held.watched),
        Counts::aql("stored.counts")
    );
    let mut bind = json!({"folder": home_key(&asked.group)});
    if let Some(states) = asked.states.as_ref().filter(|_| aql.contains("@states")) {
        bind["states"] = json!(states);
    }
    (aql, bind)
}

/// What is read of a folder besides its key.
fn folder_fields() -> String {
    format!(
        "name: LEFT(d.name, {NAME_CHARS}), present: d.present == true, \
         closed: d.closed == null ? null : LEFT(d.closed, {CLOSED_CHARS})"
    )
}

/// The part of a page query that puts it behind the cursor.
///
/// `name` is the cut name, which the query also sorts by. So two long names that
/// are cut to one text are told apart by their keys, and a name that was cut is
/// found again by the text in the cursor. Both filters are needed: the server can
/// find two different names neither smaller nor larger, and then too the key
/// decides, in the sort and here.
fn behind(after: Option<&Cursor>, bind: &mut Map<String, Value>) -> &'static str {
    let Some(cursor) = after else { return "" };
    bind.insert("name".into(), cursor.at.clone());
    bind.insert("key".into(), json!(cursor.key));
    "FILTER name >= @name FILTER name > @name OR d._key > @key"
}

/// One page of the folders in a folder, by name. The sort keeps `n` rows, so its
/// memory does not grow with the folder. Its time does.
pub(super) fn folders_page(
    folder: &str,
    summary: Option<u64>,
    states: Option<&[String]>,
    after: Option<&Cursor>,
    n: usize,
) -> Query {
    let mut bind = Map::from_iter([("folder".into(), json!(folder)), ("n".into(), json!(n))]);
    let behind = behind(after, &mut bind);
    let mut summary_row = String::new();
    if let Some(number) = summary {
        bind.insert("summary".into(), json!(number));
        summary_row = in_summary("@summary");
    }
    let counts = if summary.is_some() {
        Counts::aql("s.counts")
    } else {
        "null".into()
    };
    // The summary row is read before the sort only when it decides which folders
    // stay: else one read for each row of the page is enough.
    let (first, last) = match states {
        Some(states) if summary.is_some() => {
            bind.insert("states".into(), json!(states));
            (format!("{summary_row} {HOLDS_STATE}"), String::new())
        }
        _ => (String::new(), summary_row),
    };
    let aql = format!(
        "{} LET name = LEFT(d.name, {NAME_CHARS}) {behind} {first} \
         SORT name, d._key LIMIT @n {last} RETURN {{key: d._key, {}, counts: {counts}}}",
        inside(FOLDERS),
        folder_fields()
    );
    (aql, Value::Object(bind))
}

/// One page of the files in a folder, by name, each with what it was read into.
pub(super) fn files_page(
    folder: &str,
    readings: bool,
    states: Option<&[String]>,
    after: Option<&Cursor>,
    n: usize,
) -> Query {
    let mut bind = Map::from_iter([("folder".into(), json!(folder)), ("n".into(), json!(n))]);
    let behind = behind(after, &mut bind);
    let mut in_states = "";
    if let Some(states) = states {
        bind.insert("states".into(), json!(states));
        in_states = "FILTER state IN @states";
    }
    // A file is read into one row.
    let reading = if readings {
        format!(
            "FIRST(FOR e IN {READINGS} FILTER e._from == CONCAT(\"{FILES}/\", d._key) \
             LIMIT 1 RETURN LEFT(e._to, {READING_CHARS}))"
        )
    } else {
        "null".into()
    };
    let aql = format!(
        "{} LET name = LEFT(d.name, {NAME_CHARS}) {behind} {} {in_states} \
         SORT name, d._key LIMIT @n RETURN {{key: d._key, name, state, \
           route: d.route IN [\"code\", \"document\"] ? d.route : \"unrouted\", \
           size: IS_NUMBER(d.size) ? d.size : 0, mtime: LEFT(d.mtime, {TIME_CHARS}), \
           link: d.link == true, reading: {reading}}}",
        inside(FILES),
        known_state()
    );
    (aql, Value::Object(bind))
}

/// What the documents and code files with these ids hold now. An id that names no
/// row gives none.
pub(super) fn readings_query(held: &[&str], ids: &BTreeSet<&str>) -> Query {
    let (targets, holds) = reading_aql(held, "id");
    (
        format!("FOR id IN @ids {targets} FILTER d != null OR c != null RETURN [id, {holds}]"),
        json!({"ids": ids}),
    )
}

/// The number of rows of each of these collections, in one list.
pub(super) fn counts_query(names: &[&str]) -> Query {
    let counts: Vec<String> = (0..names.len())
        .map(|n| format!("LENGTH(@@c{n})"))
        .collect();
    let bind = names
        .iter()
        .enumerate()
        .map(|(n, name)| (format!("@c{n}"), json!(name)))
        .collect();
    (
        format!("RETURN [{}]", counts.join(", ")),
        Value::Object(bind),
    )
}

/// One page of these names. The server sorts them, so that collections stand in
/// the same kind of order as folders and files. The bytes decide between two names
/// that it finds equal.
pub(super) fn collections_page(
    outside: &[(String, Option<u64>)],
    after: Option<&Cursor>,
    n: usize,
) -> Query {
    let names: Vec<&str> = outside.iter().map(|(name, _)| name.as_str()).collect();
    let mut bind = json!({"names": names, "n": n});
    let mut behind = "";
    if let Some(cursor) = after {
        bind["name"] = cursor.at.clone();
        behind = "FILTER name >= @name FILTER name > @name OR TO_HEX(name) > TO_HEX(@name)";
    }
    (
        format!("FOR name IN @names {behind} SORT name, TO_HEX(name) LIMIT @n RETURN name"),
        bind,
    )
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// Run a query of at most `most` rows, and keep what `take` makes of each.
async fn read<T: Send + 'static>(
    pool: &ArangoPool,
    (aql, bind): Query,
    most: usize,
    take: fn(Value) -> Result<T, ArangoError>,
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
    use super::super::PLACE_GROUPS;
    use super::super::pass::assert_binds;
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::service::handler_error_code;

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    fn asked(params: Value) -> Asked {
        check(&serde_json::from_value(params).unwrap()).unwrap()
    }

    fn held(watched: &[&'static str], summaries: bool) -> Held {
        Held {
            watched: watched.to_vec(),
            groups: summaries,
            links: summaries,
        }
    }

    /// Every statement of a call, in every form, for a database that holds `held`.
    fn statements(held: &Held) -> Vec<Query> {
        let states = ["gone".to_owned()];
        let after = Cursor {
            part: Part::Folders,
            at: json!("a"),
            key: key(1),
        };
        let mut queries = vec![
            above_query(&key(1)),
            last_look(held),
            readings_query(&held.watched, &BTreeSet::from(["documents/a"])),
            counts_query(&["a", "b"]),
        ];
        for params in [
            json!({}),
            json!({"state": ["gone"]}),
            json!({"group": format!("home_folders/{}", key(1))}),
            json!({"group": format!("home_folders/{}", key(1)), "state": ["gone"]}),
            json!({"group": format!("home_files/{}", key(1))}),
        ] {
            queries.push(group_query(held, &asked(params)));
        }
        for after in [None, Some(&after)] {
            queries.push(collections_page(&[("a".into(), None)], after, 1));
            for states in [None, Some(&states[..])] {
                queries.push(files_page("root", held.has(READINGS), states, after, 1));
                for summary in [None, Some(1)] {
                    queries.push(folders_page("root", summary, states, after, 1));
                }
            }
        }
        queries
    }

    #[test]
    fn every_statement_uses_what_it_declares_and_declares_what_it_uses() {
        for watched in [&WATCHED[..], &[FOLDERS]] {
            for summaries in [true, false] {
                let held = held(watched, summaries);
                statements(&held).iter().for_each(assert_binds);
            }
        }
    }

    #[test]
    fn no_statement_names_a_collection_that_is_not_held() {
        let held = held(&[FOLDERS], false);
        for params in [
            json!({}),
            json!({"state": ["gone"]}),
            json!({"group": format!("home_files/{}", key(1))}),
        ] {
            let (aql, _) = group_query(&held, &asked(params));
            assert!(!aql.contains(GROUPS), "{aql}");
            for missing in WATCHED.iter().filter(|name| **name != FOLDERS) {
                assert!(!aql.contains(&format!("IN {missing}")), "{aql}");
                assert!(!aql.contains(&format!("LENGTH({missing}")), "{aql}");
            }
        }
        let (aql, _) = files_page("root", false, None, None, 1);
        assert!(!aql.contains(READINGS), "{aql}");
        let (aql, _) = folders_page("root", None, None, None, 1);
        assert!(!aql.contains(GROUPS), "{aql}");
    }

    /// A stored value of any length would fill the response, and then the call
    /// fails and cannot ask for the pass that mends it.
    #[test]
    fn a_stored_number_leaves_the_server_only_as_a_number() {
        let guarded = regex::Regex::new(r"IS_NUMBER\(([a-z_.]+)\) \? ([a-z_.]+) : null").unwrap();
        for (aql, _) in statements(&held(&WATCHED, true)) {
            let rest = guarded.replace_all(&aql, |found: &regex::Captures| {
                assert_eq!(found[1], found[2], "{aql}");
                ""
            });
            let rest = rest
                .replace("s.counts.state[x] > 0", "")
                .replace("LEFT(h.computed_at", "")
                .replace("h._key", "");
            for whole in ["h.", "s.counts", ".counts", "r.revision"] {
                let names = regex::Regex::new(&format!(r"(^|[^a-z_]){}", regex::escape(whole)));
                assert!(!names.unwrap().is_match(&rest), "{whole} in {rest}");
            }
        }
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
            parts_after(after)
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
}

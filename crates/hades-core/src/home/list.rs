//! Reading the stored map: pages of rows, the paths of folders, the revision
//! (g13 step 1).
//!
//! Nothing here writes or takes a lock. Text that a caller gave reaches the
//! database only as a bind variable: every query below is put together from
//! constants.

//!
//! The daemon is shared by all users, and any client with an entry can store
//! rows. So every read here is a stream of small responses, and what is kept of
//! it is bounded before it is kept: see [`LIST_HELD_BYTES`].

use std::collections::{BTreeSet, HashMap, VecDeque};

use serde_json::{Map as Fields, Value, json};

use super::model::ListParams;
use super::rules::{child_path, entry_of, valid_key};
use super::{
    CONTAINS, FILES, FOLDERS, LIST_DEFAULT_LIMIT, LIST_HELD_BYTES, LIST_MAX_LIMIT, LIST_PAGE_BYTES,
    MAX_BATCH_OPS, MAX_DEPTH, MAX_NAME_BYTES, MAX_PATH_BYTES, ROOT_KEY, STATES, database_error,
};
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

const FOLDER: &str = "folder";
const FILE: &str = "file";
const DATE_FIELDS: [&str; 3] = ["first_seen", "mtime", "gone_at"];

const MIB: usize = 1024 * 1024;
/// The largest single response of the database. The transport cuts it off there,
/// before the rest is read.
const RESPONSE_BYTES: usize = MIB;
/// Rows of the map in one response. A row that `home::apply` can store is under
/// 4 KiB of JSON, with a name in which every byte is written as `\u0001`.
const ROWS_AT_ONCE: u32 = 100;
/// How many folders are climbed from together.
const CLIMBS_AT_ONCE: usize = 256;
/// How many folders up one query climbs. Most home folders are less deep.
const CLIMB_STEP: usize = 16;
/// Climbs in one response: 32 climbs of 16 names, each at most 1,530 bytes as
/// JSON, are 0.75 MiB.
const CLIMBS_IN_RESPONSE: u32 = 32;
/// How often a climb starts again when the map changes under it.
const CLIMB_TRIES: usize = 3;
/// What the server may hold for a query, the walk below a folder aside.
const SERVER_BYTES: u64 = 64 * MIB as u64;
/// What the server may hold for the walk below a folder. It is large because a
/// folder may hold a million rows, and a walk that needs more is refused.
const SERVER_BYTES_BELOW: u64 = 512 * MIB as u64;

// The sum behind `LIST_HELD_BYTES`. A parsed field costs about 160 bytes beside
// its text, and a row has at most 20.
//   the rows of a page, as text, their paths among them     1.0 MiB
//   the same rows parsed: 2,000 rows x 20 fields x 160      6.1 MiB
//   the paths that are being made: 256 x 4,096 bytes        1.0 MiB
//   one response, as bytes and parsed                       2.0 MiB
//   the fields of 100 parsed rows in that response          0.3 MiB
// The rows are those `home::apply` can store. For any other document the text is
// bounded the same way, and only its parsed form can be larger.
const _: () = assert!(
    LIST_PAGE_BYTES
        + LIST_MAX_LIMIT as usize * 20 * 160
        + CLIMBS_AT_ONCE * MAX_PATH_BYTES
        + 2 * RESPONSE_BYTES
        + ROWS_AT_ONCE as usize * 20 * 160
        <= LIST_HELD_BYTES
);

/// One page of the map, filtered, with the revision it was read at.
pub async fn list(pool: &ArangoPool, params: ListParams) -> Result<Value, HandlerError> {
    let limit = check(&params)?;
    let mut folder = params.folder.clone();
    if let Some(path) = &params.path {
        match find_path(pool, path).await? {
            Place::Folder(key) => folder = Some(key),
            Place::File {
                revision,
                row: file,
            } => {
                let mut page = Page::new(limit, LIST_PAGE_BYTES);
                page.push(row(FILE, file, None));
                return reply(pool, &params, limit, revision, page).await;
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
    let limits = FoldLimits {
        batch_size: ROWS_AT_ONCE,
        response_bytes: RESPONSE_BYTES,
        // The first row of the answer is no row of the map, and the last one
        // only tells whether another page exists.
        max_rows: limit as u64 + 2,
        server_memory_bytes: if aql.contains("OUTBOUND") {
            SERVER_BYTES_BELOW
        } else {
            SERVER_BYTES
        },
    };
    let fetched = Fetched::new(limit, LIST_PAGE_BYTES);
    let fetched = query::query_fold(pool, &aql, bind, limits, fetched, Fetched::take, ())
        .await
        .map_err(read_error)?;
    if let Some(key) = &folder
        && !fetched.known
    {
        return Err(unknown(key));
    }
    reply(pool, &params, limit, fetched.revision, fetched.page).await
}

/// The path below the home folder of each folder key given, made on read.
///
/// The home folder's own path is `""`, before the first batch too. A key that
/// names no folder has no entry in the result, and neither has a folder whose
/// path is longer than [`MAX_PATH_BYTES`] or does not end at the home folder.
/// The result holds at most that many bytes for each key given.
pub async fn paths(
    pool: &ArangoPool,
    folders: &[String],
) -> Result<HashMap<String, String>, HandlerError> {
    let keys: Vec<&String> = BTreeSet::from_iter(folders).into_iter().collect();
    let mut paths = HashMap::new();
    for keys in keys.chunks(CLIMBS_AT_ONCE) {
        let wanted = keys.iter().map(|key| key.to_string()).collect();
        for (key, path) in climb(pool, &wanted).await? {
            match path {
                Some(path) => {
                    paths.insert(key, path);
                }
                None => tracing::warn!(key, "no path for this home map folder"),
            }
        }
    }
    Ok(paths)
}

/// Follow the folders above each of `wanted` up to the home folder. Every one of
/// them is in the result, `None` for one that has no path.
async fn climb(
    pool: &ArangoPool,
    wanted: &BTreeSet<String>,
) -> Result<HashMap<String, Option<String>>, HandlerError> {
    let aql = climb_query();
    // A path made from two moments may be one that never was, so a climb that
    // needs more than one query starts again when the map changed in between.
    for _ in 0..CLIMB_TRIES {
        let mut climbs = Climbs::new(wanted.clone());
        while !climbs.moved {
            let heads = climbs.heads();
            if heads.is_empty() {
                return Ok(climbs.finish());
            }
            let asked = heads.len();
            let limits = FoldLimits {
                batch_size: CLIMBS_IN_RESPONSE,
                response_bytes: RESPONSE_BYTES,
                max_rows: asked as u64,
                server_memory_bytes: SERVER_BYTES,
            };
            let bind = json!({"keys": heads, "max_name": MAX_NAME_BYTES});
            climbs.answered = 0;
            climbs = query::query_fold(pool, &aql, bind, limits, climbs, Climbs::step, ())
                .await
                .map_err(read_error)?;
            if climbs.answered != asked {
                return Err(read_error(ArangoError::Request(
                    "a home map climb was not answered".into(),
                )));
            }
        }
    }
    Err(HandlerError::Conflict(
        "the map changed each time the paths of this page were read".into(),
    ))
}

/// The names of [`CLIMB_STEP`] folders up from each of `@keys`.
///
/// It follows `parent`, which is one value, and not the containing edges: two
/// edges that end at one folder would make a walk fan out. Each step is one read
/// by key, so a ring costs no more than any other chain. Only the home folder
/// gives an empty name, and `null` stands for a folder or a name that is none.
/// `LENGTH` counts characters, and the bytes are counted in [`Climbs::step`].
fn climb_query() -> String {
    let mut steps = String::new();
    let mut names = Vec::new();
    let mut above = "k".to_owned();
    for n in 0..CLIMB_STEP {
        // "-" is the key of no row. It keeps a missing parent from making an id
        // without a key.
        steps.push_str(&format!(
            " LET d{n} = DOCUMENT(CONCAT(\"{FOLDERS}/\", NOT_NULL({above}, \"-\")))"
        ));
        names.push(format!(
            "(d{n}._key == \"{ROOT_KEY}\" ? \"\" : (IS_STRING(d{n}.name) \
             AND LENGTH(d{n}.name) > 0 AND LENGTH(d{n}.name) <= @max_name ? d{n}.name : null))"
        ));
        above = format!("d{n}.parent");
    }
    let names = names.join(", ");
    let revision = revision_aql();
    format!(
        "LET revision = {revision} FOR k IN @keys{steps} \
         RETURN {{key: k, names: [{names}], \
           next: (IS_STRING({above}) AND LENGTH({above}) <= 32 ? {above} : null), revision}}"
    )
}

/// The way up from one folder, as far as it was followed.
struct Climb {
    wanted: String,
    /// The next folder to read, `None` at the end.
    head: Option<String>,
    /// The path from below `head` down to `wanted`, `None` when there is none.
    path: Option<String>,
}

/// The climbs of one group, which share the folders above them.
struct Climbs {
    climbs: Vec<Climb>,
    /// The revision that the first query read.
    revision: Option<Value>,
    /// Whether a later query read another one.
    moved: bool,
    answered: usize,
}

impl Climbs {
    fn new(wanted: BTreeSet<String>) -> Self {
        let climbs = wanted
            .into_iter()
            .map(|wanted| Climb {
                head: valid_key(&wanted).then(|| wanted.clone()),
                path: is_folder_key(&wanted).then(String::new),
                wanted,
            })
            .collect();
        Self {
            climbs,
            revision: None,
            moved: false,
            answered: 0,
        }
    }

    fn heads(&self) -> BTreeSet<String> {
        self.climbs
            .iter()
            .filter_map(|climb| climb.head.clone())
            .collect()
    }

    /// Take the answer for one head: go on with every climb that waits there.
    fn step(&mut self, answer: Value) -> Result<(), ArangoError> {
        self.answered += 1;
        let revision = self
            .revision
            .get_or_insert_with(|| answer["revision"].clone());
        if *revision != answer["revision"] {
            self.moved = true;
        }
        let malformed = || ArangoError::Request("a home map climb returned no names".into());
        let head = answer["key"].as_str().ok_or_else(malformed)?;
        let mut upward = Vec::new();
        let (mut at_home, mut broken) = (false, false);
        for name in answer["names"].as_array().ok_or_else(malformed)? {
            match name.as_str() {
                Some("") => at_home = true,
                Some(name) => {
                    upward.push(name.to_owned());
                    continue;
                }
                None => broken = true,
            }
            break;
        }
        let above = path_of_chain(&upward);
        let next = answer["next"].as_str().filter(|key| is_folder_key(key));
        for climb in &mut self.climbs {
            if climb.head.as_deref() != Some(head) {
                continue;
            }
            let path = match climb.path.take() {
                Some(path) if path.is_empty() => above.clone(),
                Some(path) if above.is_empty() => path,
                Some(path) => child_path(&above, &path),
                None => String::new(),
            };
            // Each folder adds two bytes at least, so this ends a ring as well.
            let refused = broken || path.len() > MAX_PATH_BYTES || (!at_home && next.is_none());
            climb.path = (!refused).then_some(path);
            climb.head = next
                .filter(|key| !refused && !at_home && *key != ROOT_KEY)
                .map(String::from);
        }
        Ok(())
    }

    fn finish(self) -> HashMap<String, Option<String>> {
        self.climbs
            .into_iter()
            .map(|climb| (climb.wanted, climb.path))
            .collect()
    }
}

/// The map revision, 0 before the first batch.
pub async fn revision(pool: &ArangoPool) -> Result<u64, HandlerError> {
    let aql = format!("RETURN {}", revision_aql());
    Ok(one(pool, &aql, json!({})).await?.as_u64().unwrap_or(0))
}

/// A stored row as a reply shows it. Without a folder path it has no `path`, and
/// neither has a row whose path would be longer than [`MAX_PATH_BYTES`].
pub(crate) fn row(kind: &str, stored: Value, folder_path: Option<&str>) -> Value {
    let mut row = stored;
    if let Some(fields) = row.as_object_mut() {
        for hidden in ["_id", "_rev", "entry"] {
            fields.remove(hidden);
        }
        if let Some(folder_path) = folder_path {
            let name = fields.get("name").and_then(Value::as_str).unwrap_or("");
            let path = child_path(folder_path, name);
            if path.len() <= MAX_PATH_BYTES {
                fields.insert("path".into(), json!(path));
            }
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

/// The rows of one page, taken one at a time until it is full.
///
/// `budget` is the size of the page's rows as one JSON array. The first row is
/// always kept: a page without one would give no cursor to go on from.
struct Page {
    rows: Vec<Value>,
    limit: usize,
    budget: usize,
    used: usize,
    /// Whether a row was left out. Every later one is left out too.
    more: bool,
}

impl Page {
    fn new(limit: usize, budget: usize) -> Self {
        Self {
            rows: Vec::new(),
            limit,
            budget,
            used: "[]".len(),
            more: false,
        }
    }

    fn push(&mut self, row: Value) {
        if self.more {
            return;
        }
        let first = self.rows.is_empty();
        let used = self.used + row.to_string().len() + usize::from(!first);
        if self.rows.len() == self.limit || (!first && used > self.budget) {
            self.more = true;
            return;
        }
        self.used = used;
        self.rows.push(row);
    }
}

/// What is kept of the answer to [`page_query`] while it is read.
struct Fetched {
    revision: u64,
    known: bool,
    /// How many of the coming rows are folders, `None` before the first row.
    folders: Option<u64>,
    page: Page,
}

impl Fetched {
    fn new(limit: usize, budget: usize) -> Self {
        Self {
            revision: 0,
            known: false,
            folders: None,
            page: Page::new(limit, budget),
        }
    }

    fn take(&mut self, answer: Value) -> Result<(), ArangoError> {
        let kind = match &mut self.folders {
            None => {
                self.revision = answer["revision"].as_u64().unwrap_or(0);
                self.known = answer["known"] == json!(true);
                self.folders = Some(answer["folders"].as_u64().ok_or_else(|| {
                    ArangoError::Request("a home map page has no first row".into())
                })?);
                return Ok(());
            }
            Some(0) => FILE,
            Some(folders) => {
                *folders -= 1;
                FOLDER
            }
        };
        self.page.push(row(kind, answer, None));
        Ok(())
    }
}

/// Adds the paths to the rows of a page, a group of folders at a time.
///
/// The rows are cut to the page before this, and here once more with their
/// paths. Nothing is asked for a row after the one that fills the page.
struct Paging {
    waiting: VecDeque<Value>,
    page: Page,
}

impl Paging {
    fn new(rows: Vec<Value>, limit: usize, budget: usize) -> Self {
        Self {
            waiting: rows.into(),
            page: Page::new(limit, budget),
        }
    }

    /// The folders of the next rows, `None` when no row waits.
    fn wants(&self) -> Option<BTreeSet<String>> {
        let mut wanted = BTreeSet::new();
        for row in &self.waiting {
            if wanted.len() == CLIMBS_AT_ONCE {
                break;
            }
            wanted.insert(parent_of(row).to_owned());
        }
        (!wanted.is_empty()).then_some(wanted)
    }

    /// Finish the rows whose folder is in `paths`, up to the first that is not.
    fn fill(&mut self, paths: &HashMap<String, Option<String>>) {
        while let Some(folder_path) = self.waiting.front().and_then(|r| paths.get(parent_of(r))) {
            let Some(waiting) = self.waiting.pop_front() else {
                return;
            };
            let kind = if waiting["kind"] == FOLDER {
                FOLDER
            } else {
                FILE
            };
            let row = row(kind, waiting, folder_path.as_deref());
            if row.get("path").is_none() {
                let key = row["_key"].as_str().unwrap_or_default();
                tracing::warn!(key, "no path for this home map row");
            }
            self.page.push(row);
            if self.page.more {
                self.waiting.clear();
            }
        }
    }
}

fn parent_of(row: &Value) -> &str {
    row["parent"].as_str().unwrap_or_default()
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
async fn one(pool: &ArangoPool, aql: &str, bind: Value) -> Result<Value, HandlerError> {
    let limits = FoldLimits {
        batch_size: 1,
        response_bytes: RESPONSE_BYTES,
        max_rows: 1,
        server_memory_bytes: SERVER_BYTES,
    };
    let keep = |found: &mut Option<Value>, value| {
        *found = Some(value);
        Ok(())
    };
    query::query_fold(pool, aql, bind, limits, None, keep, ())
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
             SORT d._key LIMIT @n RETURN UNSET(d, \"_id\", \"_rev\", \"entry\"))"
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
    // One row of the answer for each row of the map, so that a response holds a
    // few of them and not the page. The first one belongs to the whole page.
    bind.insert("rows".into(), json!(limit + 2));
    let revision = revision_aql();
    let aql = format!(
        "{with}LET revision = {revision} LET known = {known} \
         LET folders = {folders} LET files = {files} \
         FOR row IN APPEND([{{revision, known, folders: LENGTH(folders)}}], \
           APPEND(folders, files)) LIMIT @rows RETURN row"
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
            format!("(FOR d IN {FILES} FILTER d.entry == @entry LIMIT 16 RETURN d)")
        } else {
            "[]".into()
        };
        let revision = revision_aql();
        // One row holds an entry. The limits are for a map that was damaged.
        let aql = format!(
            "LET folders = (FOR d IN {FOLDERS} FILTER d.entry == @entry LIMIT 16 \
               RETURN KEEP(d, \"_key\", \"name\")) \
             LET files = {files} LET revision = {revision} \
             RETURN {{revision, folders, files}}"
        );
        let bind = json!({"entry": entry_of(&folder, part)});
        let mut found = one(pool, &aql, bind).await?;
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
    mut page: Page,
) -> Result<Value, HandlerError> {
    if params.paths != Some(false) {
        let mut paging = Paging::new(page.rows, limit, LIST_PAGE_BYTES);
        while let Some(wanted) = paging.wants() {
            let paths = climb(pool, &wanted).await?;
            paging.fill(&paths);
        }
        paging.page.more |= page.more;
        page = paging.page;
    }
    let next = page
        .rows
        .last()
        .filter(|_| page.more)
        .and_then(cursor_after);
    let mut reply = json!({
        "revision": revision,
        "next": next,
        "limits": {"batch_ops": MAX_BATCH_OPS, "list_limit": LIST_MAX_LIMIT},
    });
    // Moved in. `json!` would copy the rows, and hold the page twice.
    reply["rows"] = Value::Array(page.rows);
    Ok(reply)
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

    fn take_page(rows: Vec<Value>, limit: usize, budget: usize) -> (Vec<Value>, bool) {
        let mut page = Page::new(limit, budget);
        for row in rows {
            page.push(row);
        }
        (page.rows, page.more)
    }

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    /// The folders of a stored map: the name and the parent of each key.
    type Store = HashMap<String, (Value, Value)>;

    fn put(store: &mut Store, n: usize, parent: &str, name: &str) {
        store.insert(key(n), (json!(name), json!(parent)));
    }

    /// `depth` folders with one-byte names, 1 in the home folder, each in the
    /// one before.
    fn deep_store(depth: usize) -> Store {
        let mut store = Store::new();
        put(&mut store, 1, ROOT_KEY, "d");
        for n in 2..=depth {
            put(&mut store, n, &key(n - 1), "d");
        }
        store
    }

    /// What the climb query answers for one head.
    fn answer(store: &Store, head: &str) -> Value {
        let mut names = Vec::new();
        let mut at = json!(head);
        for _ in 0..CLIMB_STEP {
            let (name, parent) = match at.as_str() {
                Some(ROOT_KEY) => (json!(""), Value::Null),
                // The query gives an empty name for the home folder only.
                Some(key) => match store.get(key).cloned().unwrap_or_default() {
                    (name, parent) if name == "" => (Value::Null, parent),
                    found => found,
                },
                None => Default::default(),
            };
            names.push(name);
            at = parent;
        }
        json!({"key": head, "names": names, "next": at, "revision": 1})
    }

    /// Climb to the end, and give the most bytes of path text held on the way.
    fn climb_all(
        store: &Store,
        wanted: BTreeSet<String>,
    ) -> (HashMap<String, Option<String>>, usize) {
        let mut climbs = Climbs::new(wanted);
        let mut held = 0;
        // Every folder adds two bytes, so a path is full after 2,048 of them.
        for _ in 0..=MAX_PATH_BYTES / 2 / CLIMB_STEP + 1 {
            let heads = climbs.heads();
            if heads.is_empty() {
                return (climbs.finish(), held);
            }
            for head in heads {
                climbs.step(answer(store, &head)).unwrap();
            }
            let paths = climbs.climbs.iter().filter_map(|climb| climb.path.as_ref());
            held = held.max(paths.map(String::len).sum());
        }
        panic!("the climb does not end");
    }

    fn path_in(store: &Store, folder: usize) -> Option<String> {
        let (mut paths, _) = climb_all(store, BTreeSet::from([key(folder)]));
        paths.remove(&key(folder)).unwrap()
    }

    #[test]
    fn a_page_of_rows_at_the_largest_depth_stays_under_the_constant() {
        // 2,000 folders in the deepest of 2,045, and one file in each: the path
        // of a file is 4,095 bytes, and all of them would be 8 MiB.
        let mut store = deep_store(2_045);
        let mut rows = Vec::new();
        for n in 0..2_000 {
            put(&mut store, 10_000 + n, &key(2_045), &format!("{n:03x}"));
            rows.push(json!({
                "_key": key(20_000 + n), "kind": FILE, "name": "f", "parent": key(10_000 + n),
            }));
        }
        let mut held = 0;
        let mut rounds = 0;
        let mut paging = Paging::new(rows, 2_000, LIST_PAGE_BYTES);
        while let Some(wanted) = paging.wants() {
            assert!(wanted.len() <= CLIMBS_AT_ONCE);
            rounds += 1;
            let (paths, path_bytes) = climb_all(&store, wanted);
            paging.fill(&paths);
            let rows = paging.waiting.iter().chain(&paging.page.rows);
            let rows: usize = rows.map(|row| row.to_string().len()).sum();
            held = held.max(rows + path_bytes);
        }
        let page = paging.page;
        assert!(page.more);
        // The page was full after the first group, so the paths of the rows
        // that did not fit were never asked for.
        assert_eq!(rounds, 1);
        assert!(page.rows.len() > 200 && page.rows.len() < CLIMBS_AT_ONCE);
        for row in &page.rows {
            assert_eq!(row["path"].as_str().unwrap().len(), 4_095);
        }
        let size = Value::Array(page.rows).to_string().len();
        assert!(size <= LIST_PAGE_BYTES, "{size}");
        assert!(held + 2 * RESPONSE_BYTES < LIST_HELD_BYTES, "{held}");
    }

    #[test]
    fn a_path_over_4096_bytes_is_no_path() {
        // 4,095 bytes, and one folder more is 4,097.
        let store = deep_store(2_049);
        assert_eq!(path_in(&store, 2_048).unwrap().len(), 4_095);
        assert_eq!(path_in(&store, 2_049), None);
        // Bytes and not characters: 16 folders of 255 bytes are 4,095.
        let mut store = Store::new();
        let long = format!("{}n", "\u{e9}".repeat(127));
        assert_eq!(long.len(), 255);
        put(&mut store, 1, ROOT_KEY, &long);
        for n in 2..=17 {
            put(&mut store, n, &key(n - 1), &long);
        }
        assert_eq!(path_in(&store, 16).unwrap().len(), 4_095);
        assert_eq!(path_in(&store, 17), None);

        // The row's own name counts too.
        let file = |name: &str| json!({"_key": KEY, "name": name, "parent": KEY});
        let folder = "p".repeat(4_094);
        let fits = row(FILE, file("f"), Some(&folder));
        assert_eq!(fits["path"].as_str().unwrap().len(), 4_096);
        let over = row(FILE, file("ff"), Some(&folder));
        assert!(over.get("path").is_none());
        assert_eq!(over["_key"], KEY);
    }

    #[test]
    fn a_broken_chain_ends_and_is_no_path() {
        let mut store = deep_store(40);
        // A ring of two, a ring of one, a parent that is not there, a folder
        // without a name, and one whose parent is no key.
        put(&mut store, 101, &key(102), "a");
        put(&mut store, 102, &key(101), "b");
        put(&mut store, 103, &key(103), "c");
        put(&mut store, 104, &key(999), "d");
        put(&mut store, 105, ROOT_KEY, "");
        put(&mut store, 106, &key(105), "e");
        store.insert(key(107), (json!("f"), json!(7)));
        // A ring as long as one query climbs: the next head is the last one.
        for n in 0..CLIMB_STEP {
            let above = 200 + (n + 1) % CLIMB_STEP;
            put(&mut store, 200 + n, &key(above), "r");
        }
        for n in [101, 102, 103, 104, 106, 107, 200, 999] {
            assert_eq!(path_in(&store, n), None, "{n}");
        }
        // The folders beside them keep theirs, in the same climb.
        let wanted = [ROOT_KEY.to_string(), key(40), key(101), "no key".into()];
        let (paths, _) = climb_all(&store, wanted.into());
        assert_eq!(paths.len(), 4);
        assert_eq!(paths[ROOT_KEY].as_deref(), Some(""));
        assert_eq!(paths[&key(40)], Some(["d"; 40].join("/")));
        assert_eq!(paths[&key(101)], None);
        assert_eq!(paths["no key"], None);
    }

    #[test]
    fn a_climb_across_two_revisions_is_not_used() {
        let store = deep_store(40);
        let mut climbs = Climbs::new([key(40)].into());
        climbs.step(answer(&store, &key(40))).unwrap();
        assert!(!climbs.moved);
        let head = climbs.heads().pop_first().unwrap();
        let mut later = answer(&store, &head);
        later["revision"] = json!(2);
        climbs.step(later).unwrap();
        assert!(climbs.moved);
    }

    #[test]
    fn the_climb_query_reads_one_parent_for_each_step() {
        let aql = climb_query();
        assert_eq!(aql.matches("DOCUMENT(").count(), CLIMB_STEP);
        assert_eq!(aql.matches('(').count(), aql.matches(')').count(), "{aql}");
        assert!(!aql.contains(CONTAINS), "{aql}");
    }

    #[test]
    fn a_page_is_taken_from_the_stream_of_its_query() {
        let mut fetched = Fetched::new(3, LIST_PAGE_BYTES);
        let stored = |n: usize| json!({"_key": key(n), "name": "n", "parent": ROOT_KEY});
        fetched
            .take(json!({"revision": 7, "known": true, "folders": 2}))
            .unwrap();
        for n in 1..=4 {
            fetched.take(stored(n)).unwrap();
        }
        assert_eq!((fetched.revision, fetched.known), (7, true));
        let kinds: Vec<&Value> = fetched.page.rows.iter().map(|row| &row["kind"]).collect();
        assert_eq!(kinds, [FOLDER, FOLDER, FILE]);
        assert!(fetched.page.more);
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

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
use tokio::sync::{Semaphore, SemaphorePermit};

use super::choice::Choices;
use super::covered::keep_chosen;
use super::model::ListParams;
use super::rules::{child_path, entry_of, valid_key};
use super::{
    CONTAINS, FILES, FOLDERS, KEY_BYTES, LIST_DEFAULT_LIMIT, LIST_HELD_BYTES, LIST_MAX_LIMIT,
    LIST_PAGE_BYTES, MAX_BATCH_OPS, MAX_DEPTH, MAX_NAME_BYTES, MAX_PATH_BYTES, ROOT_KEY, STATES,
    TIME_BYTES, choices, database_error,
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
pub(super) const CLIMBS_AT_ONCE: usize = 256;
/// How many folders up one query climbs. Most home folders are less deep.
pub(super) const CLIMB_STEP: usize = 16;
/// Climbs in one response: 32 climbs of 16 names, each at most 1,530 bytes as
/// JSON, are 0.75 MiB.
const CLIMBS_IN_RESPONSE: u32 = 32;
/// How often a climb, or a page, starts again when the map changes under it.
const TRIES: usize = 3;
/// What the server may hold for a query, the walk below a folder aside.
pub(super) const SERVER_BYTES: u64 = 64 * MIB as u64;
/// What the server may hold for the walk below a folder: the `memory-limit` that
/// docs/archive/installation-thinkpad-services.md:130 sets for any one query. The line
/// after it sets 1 GiB for all queries together, so the walks that
/// [`BELOW_WALKS`] lets in leave half of that to everything else.
///
/// Measured in CI on ArangoDB 3.12: a walk over 100,000 rows passed with a limit
/// of 32 MiB and was refused with 16 MiB. A home of a million rows was not
/// measured.
const SERVER_BYTES_BELOW: u64 = 256 * MIB as u64;

/// The walks below a folder that run at once in this daemon. The network
/// endpoint lets 64 calls in, and each walk may take [`SERVER_BYTES_BELOW`].
static BELOW_WALKS: Semaphore = Semaphore::const_new(2);

/// The longest extension a row can hold, in bytes. A name of 255 bytes leaves
/// 253 after one letter and the dot, and a letter grows by half at most when it
/// is put in lower case, as the extension is.
const MAX_EXT_BYTES: usize = (MAX_NAME_BYTES - 2) * 3 / 2;
/// The most a parsed row costs beside its text. A row of `home::apply` has at
/// most 17 fields, and this has room for 22, for the writers that come later. The
/// map of 22 fields is at worst three leaves of 632 bytes and an inner node of
/// 728, and the allocator adds up to 48 bytes for the name and the text of each
/// field: 3.7 KB.
pub(super) const PARSED_ROW: usize = 4_096;
/// The most that is kept for one folder in a climb beside its path: its key at
/// most four times, and its places in the sets and maps.
pub(super) const CLIMB_KEYS: usize = 512;
/// The text that is held while the paths of a page are made: the rows of the
/// page, the rows that still wait for a path, and the paths of one group.
const HELD_TEXT: usize = LIST_PAGE_BYTES + LIST_PAGE_BYTES + CLIMBS_AT_ONCE * MAX_PATH_BYTES;

// The sum behind `LIST_HELD_BYTES`, for rows as `home::apply` and the other g13
// writers store them:
//   the finished rows, as text, their paths among them      1.0 MiB
//   the rows that wait for a path, as text                  1.0 MiB
//   the paths of one group: 256 x 4,096 bytes               1.0 MiB
//   what both kinds of rows cost parsed: 2,000 x 4,096      7.8 MiB
//   one response: its body twice while the transport joins
//     it, and then its body and its parsed text             2.0 MiB
//   what 100 rows of that response cost parsed              0.4 MiB
//   the keys of one group                                   0.1 MiB
//                                                          13.3 MiB
// The assertion keeps the terms under the constant. It cannot tell whether a
// term is missing: `a_page_of_rows_at_the_largest_depth_stays_under_the_constant`
// measures the text terms. The request itself is not in the sum, and neither is
// the envelope that the service writes from the reply.
//
// A document of another shape breaks the sum. Its text is bounded all the same,
// by `RESPONSE_BYTES` and `LIST_PAGE_BYTES`. Parsed, `{"a":{"a":...}}` takes up
// to 128 times its text, so a page of such documents can take about 260 MiB. An
// admin can store one, or someone who holds the password of the database
// account, and no MCP client can: `home_apply` takes typed ops only, and refuses
// a field it does not know.
pub(super) const PAGE_HELD_BYTES: usize = HELD_TEXT
    + LIST_MAX_LIMIT as usize * PARSED_ROW
    + 2 * RESPONSE_BYTES
    + ROWS_AT_ONCE as usize * PARSED_ROW
    + CLIMBS_AT_ONCE * CLIMB_KEYS;
const _: () = assert!(PAGE_HELD_BYTES <= LIST_HELD_BYTES);

/// One page of the map, filtered, with the revision it was read at.
pub async fn list(pool: &ArangoPool, params: ListParams) -> Result<Value, HandlerError> {
    list_within(pool, params, SERVER_BYTES_BELOW).await
}

/// [`list()`] with another server memory limit for the walk below a folder, so a
/// database test can measure what a walk needs.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub async fn list_with_below_limit_for_test(
    pool: &ArangoPool,
    params: ListParams,
    below_bytes: u64,
) -> Result<Value, HandlerError> {
    list_within(pool, params, below_bytes).await
}

/// A place for one walk below a folder, or the refusal when both are taken.
///
/// It does not wait, as a search does not (`dispatch::SEARCH_BYTES`): a walk may
/// run for a minute, and a queue of 64 callers would hold the endpoint's places.
/// The refusal is a `Conflict`, the code that already stands for "the same call
/// can succeed later" here. `SearchOverloaded` has a fixed text about searches.
fn below_permit() -> Result<SemaphorePermit<'static>, HandlerError> {
    BELOW_WALKS.try_acquire().map_err(|_| {
        HandlerError::Conflict(
            "two walks below a folder are running, and no more than two run at once".into(),
        )
    })
}

async fn list_within(
    pool: &ArangoPool,
    params: ListParams,
    below_bytes: u64,
) -> Result<Value, HandlerError> {
    let limit = check(&params)?;
    // Before the page: a choice that cannot be read stops the call, and what it
    // takes to read them is gone when the rows come.
    let chosen = match params.chosen {
        Some(true) => Some(choices(pool).await?),
        _ => None,
    };
    let chosen = chosen.as_ref();
    // A page takes several queries: the way to `path`, the rows, the folders above
    // them, and their paths. A batch between two of them would mix two states of
    // the map in one reply.
    for _ in 0..TRIES {
        if let Some(reply) = try_list(pool, &params, chosen, limit, below_bytes).await? {
            return Ok(reply);
        }
    }
    Err(HandlerError::Conflict(
        "the map changed each time this page was read".into(),
    ))
}

/// [`list()`] once. `None` when two of its queries read two revisions.
async fn try_list(
    pool: &ArangoPool,
    params: &ListParams,
    chosen: Option<&Choices>,
    limit: usize,
    below_bytes: u64,
) -> Result<Option<Value>, HandlerError> {
    let mut folder = params.folder.clone();
    let mut found_at = None;
    if let Some(path) = &params.path {
        let Some(found) = find_path(pool, path).await? else {
            return Ok(None);
        };
        found_at = found.revision;
        match found.place {
            Place::Folder(key) => folder = Some(key),
            Place::File(file) => {
                let mut page = Page::new(limit, LIST_PAGE_BYTES);
                page.push(row(FILE, file, None));
                return reply(pool, params, chosen, limit, found_at.unwrap_or(0), page).await;
            }
        }
    }
    let unknown = |key: &str| HandlerError::NodeNotFound(format!("{FOLDERS}/{key}"));
    if let Some(key) = &folder
        && !is_folder_key(key)
    {
        return Err(unknown(key));
    }

    let (aql, bind) = page_query(params, folder.as_deref(), limit);
    // The query holds the permit until its cursor is gone, also when the caller
    // has left before that.
    let (permit, server_memory_bytes) = if aql.contains("OUTBOUND") {
        (Some(below_permit()?), below_bytes)
    } else {
        (None, SERVER_BYTES)
    };
    let limits = FoldLimits {
        batch_size: ROWS_AT_ONCE,
        response_bytes: RESPONSE_BYTES,
        // The first row of the answer is no row of the map, and the last one
        // only tells whether another page exists.
        max_rows: limit as u64 + 2,
        server_memory_bytes,
    };
    let fetched = Fetched::new(limit, LIST_PAGE_BYTES);
    let fetched = query::query_fold(pool, &aql, bind, limits, fetched, Fetched::take, permit)
        .await
        .map_err(read_error)?;
    // Before the next check: a folder that went in between is no unknown one.
    if found_at.is_some_and(|revision| revision != fetched.revision) {
        return Ok(None);
    }
    if let Some(key) = &folder
        && !fetched.known
    {
        return Err(unknown(key));
    }
    let (revision, page) = (fetched.revision, fetched.page);
    reply(pool, params, chosen, limit, revision, page).await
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
        let Some(climbed) = climb(pool, &wanted, None).await? else {
            return Err(HandlerError::Conflict(
                "the map changed each time these paths were read".into(),
            ));
        };
        for (key, path) in climbed {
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
///
/// With `at`, the paths are those of that revision. There is no result at all when
/// the map is at another one, or when it changes during each of [`TRIES`] climbs.
async fn climb(
    pool: &ArangoPool,
    wanted: &BTreeSet<String>,
    at: Option<u64>,
) -> Result<Option<Climbed>, HandlerError> {
    let aql = &climb_query();
    climb_with(wanted, at, |heads, climbs| async move {
        let limits = FoldLimits {
            batch_size: CLIMBS_IN_RESPONSE,
            response_bytes: RESPONSE_BYTES,
            max_rows: heads.len() as u64,
            server_memory_bytes: SERVER_BYTES,
        };
        let bind = json!({"keys": heads, "max_name": MAX_NAME_BYTES});
        query::query_fold(pool, aql, bind, limits, climbs, Climbs::step, ())
            .await
            .map_err(read_error)
    })
    .await
}

/// What was gathered for each folder that was asked for, its path by default.
pub(super) type Climbed<W = String> = HashMap<String, Option<W>>;

/// [`climb`] without the database: `fetch` takes the folders to climb from and
/// gives the climbs back with an answer for each.
pub(super) async fn climb_with<W, F, Fut>(
    wanted: &BTreeSet<String>,
    at: Option<u64>,
    mut fetch: F,
) -> Result<Option<Climbed<W>>, HandlerError>
where
    W: Way,
    F: FnMut(BTreeSet<String>, Climbs<W>) -> Fut,
    Fut: Future<Output = Result<Climbs<W>, HandlerError>>,
{
    // A path made from two moments may be one that never was, so a climb that
    // needs more than one query starts again when the map changed in between. A
    // revision that is over does not come back, so with `at` one try is enough.
    let tries = if at.is_some() { 1 } else { TRIES };
    for _ in 0..tries {
        let mut climbs = Climbs::new(wanted.clone());
        climbs.revision = at;
        while !climbs.moved {
            let heads = climbs.heads();
            if heads.is_empty() {
                return Ok(Some(climbs.finish()));
            }
            let asked = heads.len();
            climbs.answered = 0;
            climbs = fetch(heads, climbs).await?;
            if climbs.answered != asked {
                return Err(read_error(ArangoError::Request(
                    "a home map climb was not answered".into(),
                )));
            }
        }
    }
    Ok(None)
}

/// The names of [`CLIMB_STEP`] folders up from each of `@keys`.
///
/// It follows `parent`, which is one value, and not the containing edges: two
/// edges that end at one folder would make a walk fan out. Each step is one read
/// by key, so a ring costs no more than any other chain. Only the home folder
/// gives an empty name, and `null` stands for a folder or a name that is none.
/// `LENGTH` counts characters, and the bytes are counted in [`Climbs::step`].
fn climb_query() -> String {
    climb_aql("names", |d| {
        format!(
            "({d}._key == \"{ROOT_KEY}\" ? \"\" : (IS_STRING({d}.name) \
             AND LENGTH({d}.name) > 0 AND LENGTH({d}.name) <= @max_name ? {d}.name : null))"
        )
    })
}

/// The query of a climb, which gives in `field` what `of_folder` makes of each
/// folder on the way.
pub(super) fn climb_aql(field: &str, of_folder: impl Fn(&str) -> String) -> String {
    let mut steps = String::new();
    let mut folders = Vec::new();
    let mut above = "k".to_owned();
    for n in 0..CLIMB_STEP {
        // "-" is the key of no row. It keeps a missing parent from making an id
        // without a key.
        steps.push_str(&format!(
            " LET d{n} = DOCUMENT(CONCAT(\"{FOLDERS}/\", NOT_NULL({above}, \"-\")))"
        ));
        folders.push(of_folder(&format!("d{n}")));
        above = format!("d{n}.parent");
    }
    let folders = folders.join(", ");
    let revision = revision_aql();
    format!(
        "LET revision = {revision} FOR k IN @keys{steps} \
         RETURN {{key: k, {field}: [{folders}], \
           next: (IS_STRING({above}) AND LENGTH({above}) <= 32 ? {above} : null), revision}}"
    )
}

/// What a climb gathers of the folders it passes: their path here, and what the
/// choices need of them in `covered.rs` (g13 step 2).
pub(super) trait Way: Default + Send + 'static {
    /// This, below what was gathered further up. `None` when that is more than a
    /// path of [`MAX_PATH_BYTES`] can hold, which ends a ring as well.
    fn under(self, above: &Self) -> Option<Self>;
}

impl Way for String {
    fn under(self, above: &Self) -> Option<Self> {
        let path = if self.is_empty() {
            above.clone()
        } else if above.is_empty() {
            self
        } else {
            // As `child_path` does it, but `join` allocates the exact size and
            // `format!` may take twice that.
            [above.as_str(), self.as_str()].join("/")
        };
        // Each folder adds two bytes at least, so a ring gets here too.
        (path.len() <= MAX_PATH_BYTES).then_some(path)
    }
}

/// The way up from one folder, as far as it was followed.
struct Climb<W> {
    wanted: String,
    /// The next folder to read, `None` at the end.
    head: Option<String>,
    /// What lies from below `head` down to `wanted`, `None` when there is no way.
    way: Option<W>,
}

/// The climbs of one group, which share the folders above them.
pub(super) struct Climbs<W = String> {
    climbs: Vec<Climb<W>>,
    /// The revision that every query must read: the given one, or else that of the
    /// first query.
    revision: Option<u64>,
    /// Whether a query read another one.
    moved: bool,
    answered: usize,
}

impl<W: Way> Climbs<W> {
    fn new(wanted: BTreeSet<String>) -> Self {
        let climbs = wanted
            .into_iter()
            .map(|wanted| Climb {
                head: valid_key(&wanted).then(|| wanted.clone()),
                way: is_folder_key(&wanted).then(W::default),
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
    ///
    /// `above` is what the answer gives of the folders from the head up. They end
    /// at the home folder with `at_home`, and at what is no folder with `broken`.
    pub(super) fn take(
        &mut self,
        answer: &Value,
        above: &W,
        at_home: bool,
        broken: bool,
    ) -> Result<(), ArangoError> {
        self.answered += 1;
        let revision = revision_in(answer);
        self.moved |= *self.revision.get_or_insert(revision) != revision;
        let head = answer["key"]
            .as_str()
            .ok_or_else(|| ArangoError::Request("a home map climb returned no key".into()))?;
        let next = answer["next"].as_str().filter(|key| is_folder_key(key));
        let ends = at_home || next.is_some();
        for climb in &mut self.climbs {
            if climb.head.as_deref() != Some(head) {
                continue;
            }
            let way = climb.way.take().filter(|_| !broken && ends);
            climb.way = way.and_then(|way| way.under(above));
            climb.head = next
                .filter(|key| climb.way.is_some() && !at_home && *key != ROOT_KEY)
                .map(String::from);
        }
        Ok(())
    }

    fn finish(self) -> HashMap<String, Option<W>> {
        self.climbs
            .into_iter()
            .map(|climb| (climb.wanted, climb.way))
            .collect()
    }

    /// What is held of every way, for the tests that count it.
    #[cfg(test)]
    pub(super) fn ways(&self) -> impl Iterator<Item = &W> {
        self.climbs.iter().filter_map(|climb| climb.way.as_ref())
    }
}

impl Climbs {
    fn step(&mut self, answer: Value) -> Result<(), ArangoError> {
        let mut upward = Vec::new();
        let (mut at_home, mut broken) = (false, false);
        for name in answer["names"]
            .as_array()
            .ok_or_else(|| ArangoError::Request("a home map climb returned no names".into()))?
        {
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
        self.take(&answer, &path_of_chain(&upward), at_home, broken)
    }
}

/// The limits that a client has to know. `max_file` is there only for a client whose
/// chosen files are kept, so that it need not hash a file that is then refused.
pub(super) fn limits(max_file: Option<u64>) -> Value {
    let mut limits = json!({"batch_ops": MAX_BATCH_OPS, "list_limit": LIST_MAX_LIMIT});
    if let Some(max_file) = max_file {
        limits["max_file"] = json!(max_file);
    }
    limits
}

/// The revision that an answer was read at, 0 before the first batch.
fn revision_in(answer: &Value) -> u64 {
    answer["revision"].as_u64().unwrap_or(0)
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
pub(super) struct Page {
    pub(super) rows: Vec<Value>,
    limit: usize,
    budget: usize,
    used: usize,
    /// Whether a row was left out. Every later one is left out too.
    pub(super) more: bool,
}

impl Page {
    pub(super) fn new(limit: usize, budget: usize) -> Self {
        Self {
            rows: Vec::new(),
            limit,
            budget,
            used: "[]".len(),
            more: false,
        }
    }

    pub(super) fn push(&mut self, row: Value) {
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

    /// The cursor after the last row, when a row after it was left out.
    fn next(&self) -> Option<String> {
        self.rows
            .last()
            .filter(|_| self.more)
            .and_then(cursor_after)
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
                self.revision = revision_in(&answer);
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
        let wanted = folders_of(&self.waiting);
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

/// The folders of the first of `rows`, as many as are climbed from together.
pub(super) fn folders_of(rows: &VecDeque<Value>) -> BTreeSet<String> {
    let mut folders = BTreeSet::new();
    for row in rows {
        if folders.len() == CLIMBS_AT_ONCE {
            break;
        }
        folders.insert(parent_of(row).to_owned());
    }
    folders
}

pub(super) fn parent_of(row: &Value) -> &str {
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

pub(super) fn read_error(source: ArangoError) -> HandlerError {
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
    // Checked before any query: each part of a path costs one, a query holds
    // several copies of the others, and a request may be 16 MiB. The text does
    // not repeat the value for the same reason. No stored value is longer than
    // its limit, so a longer one could find nothing. The texts that are not here
    // are taken only from a list or in one shape, below.
    for (name, given, what, most) in [
        ("folder", &params.folder, "the key of a folder", KEY_BYTES),
        ("path", &params.path, "a path", MAX_PATH_BYTES),
        ("name", &params.name, "a name", MAX_NAME_BYTES),
        ("ext", &params.ext, "an extension", MAX_EXT_BYTES),
        ("from", &params.from, "a time", TIME_BYTES),
        ("to", &params.to, "a time", TIME_BYTES),
    ] {
        if given.as_ref().is_some_and(|given| given.len() > most) {
            return invalid(name, format!("{what} holds at most {most} bytes"));
        }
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
    if params.chosen == Some(true) && params.kind.as_deref() == Some(FOLDER) {
        return invalid("chosen", "chosen is about files".into());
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
    let chosen = params.chosen == Some(true);
    let files_only = chosen
        || params.ext.is_some()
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
        if chosen {
            file_filters.push_str(" FILTER d.present == true");
        }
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
    File(Value),
}

struct Found {
    place: Place,
    /// The revision that every part of the path was read at. `None` for the home
    /// folder, which no query has to look for.
    revision: Option<u64>,
}

/// Follow a path from the home folder down, one indexed read for each part.
///
/// The walk ends at the first part that names no row, so a long path that leads
/// nowhere costs no more than the part of it that exists. `None` when the map
/// changed on the way: then the parts may never have been one path.
async fn find_path(pool: &ArangoPool, path: &str) -> Result<Option<Found>, HandlerError> {
    let mut folder = ROOT_KEY.to_owned();
    let mut revision = None;
    if path.is_empty() {
        let place = Place::Folder(folder);
        return Ok(Some(Found { place, revision }));
    }
    // An index may order text by language rules, and two spellings of one accented
    // letter are two names on Linux. So the bytes are compared before the limit,
    // as in `apply::read_holders`: one row holds an entry.
    let held = "FILTER d.entry == @entry FILTER TO_HEX(d.entry) == TO_HEX(@entry) LIMIT 1";
    let mut parts = path.split('/').peekable();
    while let Some(part) = parts.next() {
        // Only a present row has an `entry`. The file comes with the revision of
        // the same moment, for the reason given at `page_query`.
        let files = if parts.peek().is_none() {
            format!("(FOR d IN {FILES} {held} RETURN d)")
        } else {
            "[]".into()
        };
        let revision_now = revision_aql();
        let aql = format!(
            "LET folders = (FOR d IN {FOLDERS} {held} \
               RETURN KEEP(d, \"_key\", \"name\")) \
             LET files = {files} LET revision = {revision_now} \
             RETURN {{revision, folders, files}}"
        );
        let bind = json!({"entry": entry_of(&folder, part)});
        let mut found = one(pool, &aql, bind).await?;
        let now = revision_in(&found);
        if *revision.get_or_insert(now) != now {
            return Ok(None);
        }
        // Compared here once more, for a row whose `entry` and `name` disagree.
        let mut named = |field: &str| -> Result<Option<Value>, HandlerError> {
            let rows = array(found[field].take())?;
            Ok(rows.into_iter().find(|row| row["name"] == part))
        };
        if let Some(row) = named("folders")? {
            folder = row["_key"].as_str().unwrap_or_default().to_owned();
        } else if let Some(row) = named("files")? {
            let place = Place::File(row);
            return Ok(Some(Found { place, revision }));
        } else {
            return Err(HandlerError::NodeNotFound(format!(
                "home map row at path '{path}'"
            )));
        }
    }
    let place = Place::Folder(folder);
    Ok(Some(Found { place, revision }))
}

/// Make the reply from stored rows that were read together with `revision`.
///
/// The paths, and the folders above a chosen file, come from later queries. `None`
/// when one of them read another revision: a folder moved in between would show its
/// new path beside the older revision. The mapper asks for no paths.
///
/// With the choices in `chosen`, only the rows they cover stay (g13 step 2). The
/// next page begins after the last row that was read, so a page may show no row
/// and still have a next one. When what is added to the rows cuts the page once
/// more, it begins after the last row shown.
async fn reply(
    pool: &ArangoPool,
    params: &ListParams,
    chosen: Option<&Choices>,
    limit: usize,
    revision: u64,
    mut page: Page,
) -> Result<Option<Value>, HandlerError> {
    let mut next = page.next();
    if let Some(choices) = chosen {
        let Some(kept) = keep_chosen(pool, page.rows, limit, choices, revision).await? else {
            return Ok(None);
        };
        page = kept;
        next = page.next().or(next);
    }
    if params.paths != Some(false) {
        let mut paging = Paging::new(page.rows, limit, LIST_PAGE_BYTES);
        while let Some(wanted) = paging.wants() {
            let Some(paths) = climb(pool, &wanted, Some(revision)).await? else {
                return Ok(None);
            };
            paging.fill(&paths);
        }
        page = paging.page;
        next = page.next().or(next);
    }
    let mut reply = json!({
        "revision": revision,
        "next": next,
        "limits": limits(params.max_file),
    });
    // Moved in. `json!` would copy the rows, and hold the page twice.
    reply["rows"] = Value::Array(page.rows);
    Ok(Some(reply))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::super::rules::{ext_of, now_stamp};
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::service::handler_error_code;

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
            let paths = climbs.ways();
            // What is allocated, and not only what is used of it.
            held = held.max(paths.map(String::capacity).sum());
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
        let text = |paging: &Paging| -> usize {
            let rows = paging.waiting.iter().chain(&paging.page.rows);
            rows.map(|row| row.to_string().len()).sum()
        };
        while let Some(wanted) = paging.wants() {
            rounds += 1;
            let asked = wanted.len();
            let waiting = text(&paging);
            let (paths, path_bytes) = climb_all(&store, wanted);
            paging.fill(&paths);
            held = held.max(path_bytes + waiting.max(text(&paging)));
            // Only the text: what the rows cost parsed is in the sum alone.
            assert!(held <= HELD_TEXT, "{held} bytes of text were held");
            assert!(asked <= CLIMBS_AT_ONCE);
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
    }

    /// Climb from folder 40 while each query, up to the `moves`-th, meets a map
    /// that has changed. Gives the result and the number of queries.
    async fn climb_while_moving(moves: usize, at: Option<u64>) -> (Option<Option<String>>, usize) {
        let store = deep_store(40);
        let mut queries = 0;
        let result = climb_with(&[key(40)].into(), at, |heads, mut climbs| {
            queries += 1;
            let revision = queries.min(moves);
            for head in heads {
                let mut answer = answer(&store, &head);
                answer["revision"] = json!(revision);
                climbs.step(answer).unwrap();
            }
            std::future::ready(Ok(climbs))
        })
        .await;
        let path = result
            .unwrap()
            .map(|mut paths| paths.remove(&key(40)).unwrap());
        (path, queries)
    }

    #[tokio::test]
    async fn a_climb_ends_after_three_tries_on_a_moving_map() {
        // 40 folders are three queries, and each try meets a change in its
        // second.
        let (result, queries) = climb_while_moving(usize::MAX, None).await;
        assert_eq!((result, queries), (None, 6));
        // Two tries met a change, and the third did not.
        let (result, queries) = climb_while_moving(4, None).await;
        assert_eq!(queries, 2 + 2 + 3);
        let path = Some(["d"; 40].join("/"));
        assert_eq!(result, Some(path.clone()));
        // At a given revision there is one try, and the first query can end it.
        assert_eq!(climb_while_moving(1, Some(1)).await, (Some(path), 3));
        assert_eq!(climb_while_moving(1, Some(9)).await, (None, 1));
    }

    /// One answer of each kind of query, at a revision. The page holds one file in
    /// folder 1, and folder 1 is `name` in the home folder.
    fn page_at(revision: u64) -> Reply {
        Reply::page(json!({"hasMore": false, "result": [
            {"revision": revision, "known": true, "folders": 0},
            {"_key": key(2), "name": "f", "parent": key(1)},
        ]}))
    }

    fn climb_at(revision: u64, name: &str) -> Reply {
        Reply::page(json!({"hasMore": false, "result": [
            {"key": key(1), "names": [name, ""], "next": null, "revision": revision},
        ]}))
    }

    fn found_at(revision: u64) -> Reply {
        Reply::page(json!({"hasMore": false, "result": [
            {"folders": [{"_key": key(1), "name": "docs"}], "files": [], "revision": revision},
        ]}))
    }

    /// A batch renamed the folder after the page was read.
    #[tokio::test]
    async fn a_page_whose_paths_are_from_another_revision_is_read_again() {
        let replies = vec![
            page_at(7),
            climb_at(8, "new"),
            page_at(8),
            climb_at(8, "new"),
        ];
        let mock = Mock::new(replies).await;
        let reply = list(&mock.pool, ListParams::default()).await.unwrap();
        assert_eq!(reply["revision"], 8);
        assert_eq!(reply["rows"][0]["path"], "new/f");

        // The folder that a path led to, and the page of it.
        let replies = vec![found_at(7), page_at(8), found_at(8), page_at(8)];
        let mock = Mock::new(replies).await;
        let params = ListParams {
            path: Some("docs".into()),
            paths: Some(false),
            ..Default::default()
        };
        assert_eq!(list(&mock.pool, params).await.unwrap()["revision"], 8);
    }

    #[tokio::test]
    async fn a_page_on_a_map_that_never_rests_is_a_conflict() {
        let replies = (0..3).flat_map(|n| [page_at(2 * n), climb_at(2 * n + 1, "d")]);
        let mut mock = Mock::new(replies.collect()).await;
        let error = list(&mock.pool, ListParams::default()).await.unwrap_err();
        assert_eq!(handler_error_code(&error), "CONFLICT");
        assert_eq!(
            error.to_string(),
            "the map changed each time this page was read"
        );
        for _ in 0..6 {
            mock.event("POST cursor").await;
        }
        assert!(mock.events.try_recv().is_err(), "it asked again");
    }

    /// An index can take many spellings of one name for equal, and the limit must
    /// not cut off the one that was asked for.
    #[tokio::test]
    async fn a_path_is_compared_by_its_bytes_before_the_limit() {
        let mut mock = Mock::new(vec![found_at(7), page_at(7)]).await;
        let params = ListParams {
            path: Some("docs".into()),
            paths: Some(false),
            ..Default::default()
        };
        list(&mock.pool, params).await.unwrap();
        let sent = mock.event("POST cursor").await;
        let aql = sent["query"].as_str().unwrap();
        let exact = "FILTER TO_HEX(d.entry) == TO_HEX(@entry) LIMIT ";
        assert_eq!(aql.matches(exact).count(), 2, "{aql}");
        assert_eq!(aql.matches("LIMIT").count(), 2, "{aql}");
    }

    fn page_below(folder: usize) -> ListParams {
        ListParams {
            folder: Some(key(folder)),
            below: Some(true),
            paths: Some(false),
            ..Default::default()
        }
    }

    /// The tests that count the permits of the walk run one after the other.
    static WALKS_IN_TEST: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn a_third_walk_below_a_folder_is_refused_at_once_and_asks_nothing() {
        let _serial = WALKS_IN_TEST.lock().await;
        let page = json!({"hasMore": false, "result": [
            {"revision": 7, "known": true, "folders": 0},
            {"_key": key(2), "name": "f", "parent": key(1)},
        ]});
        // One answer, for the one call that may ask.
        let mut mock = Mock::new(vec![Reply::page(page)]).await;
        let held = (below_permit().unwrap(), below_permit().unwrap());

        let second = Duration::from_secs(1);
        let error = tokio::time::timeout(second, list(&mock.pool, page_below(1)))
            .await
            .expect("the refusal does not wait")
            .unwrap_err();
        assert_eq!(handler_error_code(&error), "CONFLICT");
        assert_eq!(
            error.to_string(),
            "two walks below a folder are running, and no more than two run at once"
        );
        assert!(mock.events.try_recv().is_err(), "a query was sent");

        // A call without `below` needs no permit.
        let params = ListParams {
            below: None,
            ..page_below(1)
        };
        let reply = tokio::time::timeout(second, list(&mock.pool, params))
            .await
            .expect("a page of one folder does not wait for a walk")
            .unwrap();
        assert_eq!(reply["rows"][0]["_key"], key(2));
        mock.event("POST cursor").await;
        drop(held);
    }

    #[tokio::test]
    async fn a_walk_that_fails_part_way_is_an_error_and_no_page() {
        let _serial = WALKS_IN_TEST.lock().await;
        let first = json!({"id": "123", "hasMore": true, "result": [
            {"revision": 7, "known": true, "folders": 0},
            {"_key": key(2), "name": "f", "parent": key(1)},
        ]});
        let failure = Reply {
            status: 500,
            body: json!({"error": true, "code": 500, "errorNum": 32,
                         "errorMessage": "query would use more memory than allowed"}),
            gate: None,
        };
        let mut mock = Mock::new(vec![Reply::page(first), failure]).await;
        let error = list(&mock.pool, page_below(1)).await.unwrap_err();
        assert_eq!(handler_error_code(&error), "QUERY_FAILED");
        assert_eq!(error.to_string(), "reading the home map");
        let sent = mock.event("POST cursor").await;
        assert_eq!(sent["memoryLimit"], json!(256 * MIB));
        mock.event("POST cursor/123").await;
        mock.released().await;
        // The failed walk gave its permit back.
        assert!(below_permit().is_ok_and(|_one| below_permit().is_ok()));
    }

    #[tokio::test]
    async fn a_path_argument_over_the_limit_is_refused_before_any_query() {
        let path = |bytes: usize| ListParams {
            path: Some("p".repeat(bytes)),
            ..Default::default()
        };
        assert!(check(&path(MAX_PATH_BYTES)).is_ok());
        let mut mock = Mock::new(vec![]).await;
        let error = list(&mock.pool, path(MAX_PATH_BYTES + 1))
            .await
            .unwrap_err();
        assert_eq!(handler_error_code(&error), "INVALID_PARAMS");
        // The text holds the limit and not the path.
        assert_eq!(
            error.to_string(),
            "invalid parameter 'path': a path holds at most 4096 bytes"
        );
        assert!(mock.events.try_recv().is_err(), "a query was sent");
    }

    /// Every text of a call, at the longest that is taken and one byte over it.
    #[tokio::test]
    async fn an_argument_over_its_limit_is_refused_before_any_query() {
        let with = |name: &str, bytes: usize| {
            let mut params = json!({"date_field": "mtime"});
            params[name] = json!("0".repeat(bytes));
            serde_json::from_value::<ListParams>(params).unwrap()
        };
        for (name, longest, reason) in [
            ("folder", 32, "the key of a folder holds at most 32 bytes"),
            ("name", 255, "a name holds at most 255 bytes"),
            ("ext", 379, "an extension holds at most 379 bytes"),
            ("from", 30, "a time holds at most 30 bytes"),
            ("to", 30, "a time holds at most 30 bytes"),
        ] {
            assert!(check(&with(name, longest)).is_ok(), "{name}");
            let mut mock = Mock::new(vec![]).await;
            let error = list(&mock.pool, with(name, longest + 1)).await.unwrap_err();
            assert_eq!(handler_error_code(&error), "INVALID_PARAMS");
            assert_eq!(
                error.to_string(),
                format!("invalid parameter '{name}': {reason}")
            );
            assert!(mock.events.try_recv().is_err(), "a query was sent");
        }

        // The longest cursor is the one after a folder, and only that shape is
        // taken, so a longer text is no cursor.
        let last = json!({"kind": FOLDER, "_key": "f".repeat(32)});
        let cursor = cursor_after(&last).unwrap();
        assert_eq!(cursor.len(), 40);
        assert!(check(&with_cursor(cursor.clone())).is_ok());
        let mut mock = Mock::new(vec![]).await;
        let error = list(&mock.pool, with_cursor(cursor + "f")).await;
        assert_eq!(
            error.unwrap_err().to_string(),
            "invalid parameter 'cursor': the cursor is not one this operation returned"
        );
        assert!(mock.events.try_recv().is_err(), "a query was sent");
    }

    fn with_cursor(cursor: String) -> ListParams {
        ListParams {
            cursor: Some(cursor),
            ..Default::default()
        }
    }

    /// The limits of `ext` and of the times come from what a row can hold.
    #[test]
    fn no_stored_extension_or_time_is_longer_than_its_limit() {
        // Some letters are longer in lower case, by half at most.
        let longest = (0..=char::MAX as u32).filter_map(char::from_u32);
        for c in longest {
            let lower: usize = c.to_lowercase().map(char::len_utf8).sum();
            assert!(2 * lower <= 3 * c.len_utf8(), "{c:?}");
        }
        // The longest name that ends in such letters: 1 + 1 + 126 x 2 + 1.
        let name = format!("x.{}y", "\u{23a}".repeat(126));
        assert_eq!(name.len(), MAX_NAME_BYTES);
        assert_eq!(ext_of(&name).len(), MAX_EXT_BYTES);
        assert_eq!(now_stamp().len(), TIME_BYTES);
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
            options("chosen", &[json!(true)]),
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
            json!({"chosen": true}),
            json!({"date_field": "mtime"}),
            json!({"cursor": format!("files:{KEY}")}),
        ] {
            assert_eq!(reads(files_only, None), (false, true, false));
        }
        // A chosen file is one that is there.
        for (chosen, present) in [(json!(true), true), (json!(false), false)] {
            let params = serde_json::from_value(json!({"chosen": chosen})).unwrap();
            let (aql, _) = page_query(&params, None, 10);
            assert_eq!(aql.contains(" FILTER d.present == true"), present, "{aql}");
        }
        let below = json!({"below": true});
        assert_eq!(reads(below.clone(), Some(KEY)), (true, true, true));
        // Everything below the home folder is the whole map.
        assert_eq!(reads(below.clone(), Some(ROOT_KEY)), (true, true, false));
        assert_eq!(reads(below, None), (true, true, false));
    }
}

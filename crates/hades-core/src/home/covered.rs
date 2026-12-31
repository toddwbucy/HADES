//! Whether a stored file is chosen, and what an upload of it would do (g13
//! step 2).
//!
//! The list of chosen files, the upload and the removal of copies all decide
//! with [`above`] and [`upload_of`], so that they cannot differ about one file.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use serde_json::{Value, json};

use super::choice::{Choices, not_taken};
use super::list::{
    CLIMB_KEYS, CLIMBS_AT_ONCE, Climbs, PAGE_HELD_BYTES, PARSED_ROW, Page, SERVER_BYTES, Way,
    climb_aql, climb_with, folders_of, parent_of, read_error,
};
use super::rules::valid_key;
use super::{
    LIST_HELD_BYTES, LIST_MAX_LIMIT, LIST_PAGE_BYTES, MAX_CHOICES, MAX_NAME_BYTES, MAX_PATH_BYTES,
    ROOT_KEY, VIEW_MAX_DEPTH,
};
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// The most folders above each other in one path: each name is a byte at least,
/// and a slash stands between two.
const MOST_FOLDERS: usize = MAX_PATH_BYTES.div_ceil(2);
/// The largest answer of the database to one step of a group. A key is cut to 33
/// characters, so one climb of 16 folders is under 900 bytes, and 256 of them are
/// 0.22 MiB.
const RESPONSE_BYTES: usize = 512 * 1024;
/// The nodes that the ways up of one group hold. Each is a pointer to the one
/// copy of its key: 500 keys of its own for each of 256 folders would be 9 MiB.
const WAYS_BYTES: usize = CLIMBS_AT_ONCE * (MAX_CHOICES + 1) * size_of::<Arc<str>>();
/// What the choices of one map cost parsed: 8,000 patterns, and 500 places with
/// their keys, 1.2 MiB. A pattern of 64 bytes can be 96 when it is folded, a
/// character of two bytes having one of three, and 128 with its allocation.
const CHOICES_BYTES: usize = 3 * 512 * 1024;
/// The answer of one step parsed: 16 folders of 200 bytes for each climb.
const PARSED_RESPONSE: usize = 1024 * 1024;

// What one `home_list` call with `chosen` holds in the daemon. Its parts follow
// each other, and the largest one counts:
//   reading the choices, before any row is read (`home::choices`)   12 MiB
//   reading the page and making its paths: the sum in `list.rs`,
//     13.3 MiB, and the choices                                   14.8 MiB
//   deciding the rows, which is between those two:
//     the choices                                                  1.5 MiB
//     the rows of the page, as text                                1.0 MiB
//     what they cost parsed: 2,000 x 4,096                         7.8 MiB
//     the ways up of one group: 256 x 501 x 16                     2.0 MiB
//     the keys of one group: 256 x 512                             0.1 MiB
//     one response: its body twice while the transport joins it    1.0 MiB
//     that response parsed                                         1.0 MiB
//                                                                 14.4 MiB
// The ways up are the part that 500 choices above each other make large. The next
// group is read after the ways up of the last one are gone, so 2,000 rows in
// 2,000 folders hold no more than 256 rows in 256 folders do.
//
// As in `list.rs`, the sum is for rows as `home::apply` and the other g13
// writers store them, and a document of another shape breaks it: a page of them
// can take about 260 MiB parsed. Such a row can also hold a `parent` of any
// length. The group of folders and the climbs each hold a copy of it, so the
// copies of one group are at most twice the text of the page, 2 MiB more. Only
// an admin or the holder of the account's password can store one.
//
// The server runs one query at a time for the call and holds at most the memory
// limit of that query: 32 MiB for the choices, 64 MiB for the page (256 MiB for a
// walk below a folder), and 64 MiB for a step of a climb. The largest single
// stored row comes on top, because a row is loaded before a limit acts.
const _: () = assert!(
    CHOICES_BYTES
        + LIST_PAGE_BYTES
        + LIST_MAX_LIMIT as usize * PARSED_ROW
        + WAYS_BYTES
        + CLIMBS_AT_ONCE * CLIMB_KEYS
        + 2 * RESPONSE_BYTES
        + PARSED_RESPONSE
        <= LIST_HELD_BYTES
);
const _: () = assert!(PAGE_HELD_BYTES + CHOICES_BYTES <= LIST_HELD_BYTES);

/// What the folders above a file say about it. No other folder can change the
/// answer of [`Choices::covers`] or of [`not_taken`].
#[derive(Debug, Default)]
pub(crate) struct Above {
    /// The folders that hold a choice, nearest first and the home folder last.
    nodes: Vec<Arc<str>>,
    /// Whether one of the folders is a repository. The row of the home folder
    /// does not record that.
    repo: bool,
    /// How many folders were passed, the home folder aside.
    depth: usize,
}

impl Way for Above {
    fn under(mut self, above: &Self) -> Option<Self> {
        self.depth += above.depth;
        self.repo |= above.repo;
        // To the exact size: `extend` may take twice that.
        self.nodes.reserve_exact(above.nodes.len());
        self.nodes.extend(above.nodes.iter().cloned());
        // A map holds no more choices than that, so a longer way passes one of
        // them twice and is a ring.
        (self.depth <= MOST_FOLDERS && self.nodes.len() <= MAX_CHOICES).then_some(self)
    }
}

/// A folder on the way up from a file (g13 step 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Step {
    pub key: String,
    pub name: String,
    pub repo: bool,
}

/// [`Above`], with the nearest folders themselves: a file that is read needs its
/// place below its code root (g13 step 3).
///
/// Only [`ROAD_STEPS`] folders are kept. A root that is further up makes a tree
/// that no read builds, so such a file is never read, whatever its root is.
#[derive(Debug, Default)]
pub(super) struct Road {
    pub above: Above,
    /// The folders above the file, nearest first. The home folder is not one.
    pub steps: Vec<Step>,
}

/// One more than the levels of a named tree: the code root itself has no level.
pub(super) const ROAD_STEPS: usize = VIEW_MAX_DEPTH + 1;
/// The largest answer to one step of a group of roads: 32 climbs of 16 folders,
/// a name of 255 control characters being 1,530 bytes, are 0.8 MiB.
const ROAD_BYTES: usize = 1024 * 1024;
const ROADS_IN_RESPONSE: u32 = 32;

impl Way for Road {
    fn under(mut self, above: &Self) -> Option<Self> {
        self.above = self.above.under(&above.above)?;
        let room = ROAD_STEPS - self.steps.len();
        self.steps.extend(above.steps.iter().take(room).cloned());
        Some(self)
    }
}

impl Road {
    /// Whether folders further up than [`ROAD_STEPS`] were left out.
    pub fn cut(&self) -> bool {
        self.above.depth > self.steps.len()
    }

    /// The keys that can hold a choice, for [`Choices::chosen_at`].
    pub fn nodes(&self) -> impl Iterator<Item = &str> {
        self.above.nodes.iter().map(|node| &**node)
    }

    pub fn in_repo(&self) -> bool {
        self.above.repo
    }

    /// The road through these folders, made step by step as a climb makes it.
    #[cfg(test)]
    pub fn for_test(choices: &Choices, folders: Vec<Step>) -> Self {
        let nodes = nodes_of(choices);
        let mut road = Self::default();
        for step in folders {
            let above = Above {
                nodes: nodes.get(step.key.as_str()).cloned().into_iter().collect(),
                repo: step.repo,
                depth: 1,
            };
            let steps = vec![step];
            road = road.under(&Self { above, steps }).expect("a way up");
        }
        road.above.nodes.extend(nodes.get(ROOT_KEY).cloned());
        road
    }
}

/// [`above`] with the folders of each way, for at most [`CLIMBS_AT_ONCE`] folders.
///
/// What it holds beside the ways of `above`: 65 folders for each of 256 ways, each
/// with a name of at most 255 bytes and a key, so 6 MiB, and a response of 1 MiB,
/// twice as text and once parsed.
pub(super) async fn roads(
    pool: &ArangoPool,
    folders: &BTreeSet<String>,
    choices: &Choices,
) -> Result<HashMap<String, Road>, HandlerError> {
    if folders.len() > CLIMBS_AT_ONCE {
        return Err(too_many(folders.len()));
    }
    let aql = &road_query();
    let nodes = nodes_of(choices);
    let fetch = |heads: BTreeSet<String>, climbs| {
        let nodes = nodes.clone();
        async move {
            let limits = FoldLimits {
                batch_size: ROADS_IN_RESPONSE,
                response_bytes: ROAD_BYTES,
                max_rows: heads.len() as u64,
                server_memory_bytes: SERVER_BYTES,
            };
            let bind = json!({"keys": heads, "max_name": MAX_NAME_BYTES});
            let pass = move |climbs: &mut Climbs<Road>, answer| climbs.pass_road(&nodes, answer);
            query::query_fold(pool, aql, bind, limits, climbs, pass, ())
                .await
                .map_err(read_error)
        }
    };
    let ways = climb_with(folders, None, fetch)
        .await?
        .ok_or_else(never_at_rest)?;
    let found = ways.into_iter().filter_map(|(folder, way)| {
        let mut road = way?;
        // As in `above_with`.
        road.above.nodes.extend(nodes.get(ROOT_KEY).cloned());
        Some((folder, road))
    });
    Ok(found.collect())
}

/// [`above_query`], and the name of each folder. A name that is none ends the way
/// as a folder that is not there does.
fn road_query() -> String {
    climb_aql("above", |d| {
        format!(
            "({d} == null ? null : [LEFT({d}._key, 33), {d}.repo == true, \
               IS_STRING({d}.name) AND LENGTH({d}.name) <= @max_name ? {d}.name : null])"
        )
    })
}

fn too_many(folders: usize) -> HandlerError {
    HandlerError::ServiceError(format!(
        "the ways up of {folders} folders were asked for at once, and one group holds \
         {CLIMBS_AT_ONCE}"
    ))
}

/// What an upload would do with a stored file row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Upload {
    /// Nothing can be decided: the row's key or name is no text, the name is over
    /// [`MAX_NAME_BYTES`], or its folder has no way up. An upload is refused as
    /// for a file that is not chosen, and a list leaves the row out. A copy that
    /// is held stays, because nobody took the choice of it back.
    Unknown,
    /// No choice covers the file.
    NotChosen,
    /// Chosen, and never uploaded: `link`, `media` or `unrouted`.
    NotTaken(&'static str),
    /// Chosen, and no copy of what the map shows is held.
    Wanted,
    /// Chosen, and the copy held has the size and the time that the map shows.
    Kept,
}

type Nodes = HashSet<Arc<str>>;

fn nodes_of(choices: &Choices) -> Arc<Nodes> {
    Arc::new(choices.nodes().map(Arc::from).collect())
}

/// What the choices need to know of the way up from each folder key.
///
/// A folder has no entry when its way up does not end at the home folder, is
/// broken, or is longer than any path can be. [`upload_of`] then answers
/// [`Upload::Unknown`].
///
/// Every way is read at one revision of the map: a file that moves from one
/// folder without a choice to another must not look chosen in between. The row
/// of the file is not read here. Its `parent` may be older than the ways, and
/// whoever writes on this answer has to see that the row still names it.
///
/// More than [`CLIMBS_AT_ONCE`] folders are an error and are not read: the result
/// for that many is up to 2 MiB. A caller with more rows decides one group of
/// them before it asks for the next, see [`folders_of`].
pub(crate) async fn above(
    pool: &ArangoPool,
    folders: &BTreeSet<String>,
    choices: &Choices,
) -> Result<HashMap<String, Above>, HandlerError> {
    above_at(pool, folders, choices, None)
        .await?
        .ok_or_else(never_at_rest)
}

fn never_at_rest() -> HandlerError {
    HandlerError::Conflict("the map changed each time the folders above a file were read".into())
}

/// [`above`] at the revision `at`, as the rows of a page were read. `None` when the
/// map is at another one, or changed each time.
async fn above_at(
    pool: &ArangoPool,
    folders: &BTreeSet<String>,
    choices: &Choices,
    at: Option<u64>,
) -> Result<Option<HashMap<String, Above>>, HandlerError> {
    if folders.len() > CLIMBS_AT_ONCE {
        return Err(too_many(folders.len()));
    }
    let aql = &above_query();
    let nodes = nodes_of(choices);
    above_with(folders, &nodes, at, |heads, climbs| {
        let nodes = nodes.clone();
        async move {
            let limits = FoldLimits {
                batch_size: CLIMBS_AT_ONCE as u32,
                response_bytes: RESPONSE_BYTES,
                max_rows: heads.len() as u64,
                server_memory_bytes: SERVER_BYTES,
            };
            let pass = move |climbs: &mut Climbs<Above>, answer| climbs.pass(&nodes, answer);
            query::query_fold(pool, aql, json!({"keys": heads}), limits, climbs, pass, ())
                .await
                .map_err(read_error)
        }
    })
    .await
}

/// [`above_at`] without the database, as [`climb_with`] is.
async fn above_with<F, Fut>(
    folders: &BTreeSet<String>,
    nodes: &Nodes,
    at: Option<u64>,
    fetch: F,
) -> Result<Option<HashMap<String, Above>>, HandlerError>
where
    F: FnMut(BTreeSet<String>, Climbs<Above>) -> Fut,
    Fut: Future<Output = Result<Climbs<Above>, HandlerError>>,
{
    let Some(ways) = climb_with(folders, at, fetch).await? else {
        return Ok(None);
    };
    let found = ways.into_iter().filter_map(|(folder, way)| {
        let mut above = way?;
        // Every way ends there, and a climb does not always read its row.
        if let Some(root) = nodes.get(ROOT_KEY) {
            above.nodes.reserve_exact(1);
            above.nodes.push(root.clone());
        }
        Some((folder, above))
    });
    Ok(Some(found.collect()))
}

/// The key of each folder on the way, and whether it is a repository. `null`
/// stands for a folder that is not there.
fn above_query() -> String {
    climb_aql("above", |d| {
        format!("({d} == null ? null : [LEFT({d}._key, 33), {d}.repo == true])")
    })
}

impl Climbs<Above> {
    /// Take the answer of [`above_query`] for one head.
    fn pass(&mut self, nodes: &Nodes, answer: Value) -> Result<(), ArangoError> {
        let mut above = Above::default();
        let (mut at_home, mut broken) = (false, false);
        for folder in answer["above"]
            .as_array()
            .ok_or_else(|| ArangoError::Request("a home map climb returned no folders".into()))?
        {
            match folder[0].as_str() {
                Some(ROOT_KEY) => at_home = true,
                Some(key) if valid_key(key) => {
                    above.depth += 1;
                    above.repo |= folder[1] == true;
                    above.nodes.extend(nodes.get(key).cloned());
                    continue;
                }
                _ => broken = true,
            }
            break;
        }
        self.take(&answer, &above, at_home, broken)
    }
}

impl Climbs<Road> {
    /// Take the answer of [`road_query`] for one head.
    fn pass_road(&mut self, nodes: &Nodes, answer: Value) -> Result<(), ArangoError> {
        let mut road = Road::default();
        let (mut at_home, mut broken) = (false, false);
        for folder in answer["above"]
            .as_array()
            .ok_or_else(|| ArangoError::Request("a home map climb returned no folders".into()))?
        {
            match (folder[0].as_str(), folder[2].as_str()) {
                (Some(ROOT_KEY), _) => at_home = true,
                (Some(key), Some(name)) if valid_key(key) => {
                    let repo = folder[1] == true;
                    road.above.depth += 1;
                    road.above.repo |= repo;
                    road.above.nodes.extend(nodes.get(key).cloned());
                    road.steps.push(Step {
                        key: key.into(),
                        name: name.into(),
                        repo,
                    });
                    continue;
                }
                _ => broken = true,
            }
            break;
        }
        self.take(&answer, &road, at_home, broken)
    }
}

/// What an upload would do with a stored file row, `above` being the entry of
/// its folder.
///
/// Whether the file is present is not looked at. A field that is missing or of
/// another type never makes the answer [`Upload::Kept`], and a row that does not
/// say that it is no link counts as one.
pub(crate) fn upload_of(row: &Value, above: Option<&Above>, choices: &Choices) -> Upload {
    let text = |field: &str| row[field].as_str();
    // Bounded before it is matched. A stored name can be put there by hand and be
    // of any length, and 8,000 patterns on 1 MiB would run for minutes without a
    // pause in which a time limit could end them.
    let name = text("name").filter(|name| name.len() <= MAX_NAME_BYTES);
    let (Some(above), Some(key), Some(name)) = (above, text("_key"), name) else {
        return Upload::Unknown;
    };
    if !choices.covers(key, name, above.nodes.iter().map(|node| &**node)) {
        return Upload::NotChosen;
    }
    let size = row["size"].as_u64();
    if let Some(why) = not_taken(
        text("ext").unwrap_or_default(),
        text("route").unwrap_or("unrouted"),
        row["link"] != false,
        size.unwrap_or(u64::MAX),
        above.repo,
    ) {
        return Upload::NotTaken(why);
    }
    let same = size.is_some()
        && size == row["hashed_size"].as_u64()
        && text("mtime").is_some()
        && text("mtime") == text("hashed_mtime");
    if same && text("kept_at").is_some() {
        Upload::Kept
    } else {
        Upload::Wanted
    }
}

/// The rows of a page that are present and that a choice covers, each with what
/// an upload would do.
///
/// `rows` is a page already, and what is added to a row can make it too long. So
/// it is cut once more, and `more` tells whether a row that belongs in it was
/// left out.
///
/// `revision` is that of the rows. `None` when the map is at another one: a file
/// must not be decided by folders that stood above it at another moment.
pub(super) async fn keep_chosen(
    pool: &ArangoPool,
    rows: Vec<Value>,
    limit: usize,
    choices: &Choices,
    revision: u64,
) -> Result<Option<Page>, HandlerError> {
    let mut page = Page::new(limit, LIST_PAGE_BYTES);
    let mut waiting = VecDeque::from(rows);
    while !waiting.is_empty() {
        let folders = folders_of(&waiting);
        let Some(above) = above_at(pool, &folders, choices, Some(revision)).await? else {
            return Ok(None);
        };
        while let Some(row) = waiting.pop_front_if(|row| folders.contains(parent_of(row))) {
            let upload = upload_of(&row, above.get(parent_of(&row)), choices);
            // The query asks for present rows, and a row found by its path came
            // another way.
            if row["present"] == true
                && let Some(row) = shown(row, upload)
            {
                page.push(row);
                if page.more {
                    return Ok(Some(page));
                }
            }
            // One name against 8,000 patterns takes a while. Other calls run on
            // this thread, and the time limit of this one can act only here.
            tokio::task::yield_now().await;
        }
    }
    Ok(Some(page))
}

/// The row as a `chosen` page shows it, `None` when no choice covers it.
fn shown(mut row: Value, upload: Upload) -> Option<Value> {
    let (upload, why) = match upload {
        Upload::Unknown | Upload::NotChosen => return None,
        Upload::NotTaken(why) => ("not_taken", Some(why)),
        Upload::Wanted => ("wanted", None),
        Upload::Kept => ("kept", None),
    };
    row["upload"] = json!(upload);
    if let Some(why) = why {
        row["why"] = json!(why);
    }
    Some(row)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::choice::{Choice, Rule};
    use super::super::list::{CLIMB_STEP, limits, list, row};
    use super::super::model::ListParams;
    use super::super::rules::entry_of;
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::service::handler_error_code;

    const T1: &str = "2026-12-24T10:11:12.123456789Z";
    const T2: &str = "2026-12-24T10:11:12.123456780Z";

    fn key(n: usize) -> String {
        format!("{n:032x}")
    }

    fn choice(node: &str, rule: Rule, patterns: &[&str]) -> Choice {
        Choice {
            node: node.into(),
            rule,
            patterns: patterns.iter().map(|p| p.to_string()).collect(),
        }
    }

    fn include(nodes: impl IntoIterator<Item = String>) -> Choices {
        Choices::new(
            nodes
                .into_iter()
                .map(|node| choice(&node, Rule::Include, &[])),
        )
    }

    fn way(nodes: &[&str], repo: bool) -> Above {
        Above {
            nodes: nodes.iter().map(|node| Arc::from(*node)).collect(),
            repo,
            depth: 1,
        }
    }

    #[test]
    fn upload_of_follows_choice_then_kind_then_stamp() {
        let choices = Choices::new([
            choice(&key(1), Rule::Include, &[]),
            choice(&key(1), Rule::Exclude, &["*.log"]),
        ]);
        let plain = json!({
            "_key": key(9), "name": "a.md", "ext": "md", "route": "document",
            "size": 5, "mtime": T1, "link": false,
        });
        let kept = json!({"kept_at": T1, "hashed_size": 5, "hashed_mtime": T1});
        let with = |changes: &[Value]| {
            let mut row = plain.clone();
            for change in changes {
                for (name, value) in change.as_object().unwrap() {
                    row[name] = value.clone();
                }
            }
            row
        };
        let folder = key(1);
        let (inside, in_repo) = (way(&[&folder], false), way(&[&folder], true));
        let outside = way(&[], true);
        let loose = json!({"name": "Makefile", "ext": "", "route": "unrouted"});
        for (case, changes, above, upload) in [
            ("a chosen file", vec![], Some(&inside), Upload::Wanted),
            ("no choice above", vec![], Some(&outside), Upload::NotChosen),
            ("no way up", vec![kept.clone()], None, Upload::Unknown),
            (
                "a name over the limit",
                vec![kept.clone(), json!({"name": "n".repeat(256)})],
                Some(&inside),
                Upload::Unknown,
            ),
            (
                "the longest name",
                vec![json!({"name": "n".repeat(255)})],
                Some(&inside),
                Upload::Wanted,
            ),
            (
                "a name that is no text",
                vec![json!({"name": 7})],
                Some(&inside),
                Upload::Unknown,
            ),
            (
                "a key that is no text",
                vec![json!({"_key": 7})],
                Some(&inside),
                Upload::Unknown,
            ),
            (
                "excluded by its name, kept or not",
                vec![kept.clone(), json!({"name": "a.log"})],
                Some(&inside),
                Upload::NotChosen,
            ),
            (
                "a row without a name",
                vec![json!({"name": null})],
                Some(&inside),
                Upload::Unknown,
            ),
            (
                "a link, before its stamp",
                vec![kept.clone(), json!({"link": true})],
                Some(&inside),
                Upload::NotTaken("link"),
            ),
            (
                "a row that does not say it is no link",
                vec![json!({"link": null})],
                Some(&inside),
                Upload::NotTaken("link"),
            ),
            (
                "media",
                vec![json!({"ext": "mp3"})],
                Some(&in_repo),
                Upload::NotTaken("media"),
            ),
            (
                "a loose file",
                vec![loose.clone()],
                Some(&inside),
                Upload::NotTaken("unrouted"),
            ),
            (
                "a loose file in a repository",
                vec![loose.clone()],
                Some(&in_repo),
                Upload::Wanted,
            ),
            (
                "a loose file of no size in a repository",
                vec![loose, json!({"size": null})],
                Some(&in_repo),
                Upload::NotTaken("unrouted"),
            ),
            ("kept", vec![kept.clone()], Some(&inside), Upload::Kept),
            (
                "another time",
                vec![kept.clone(), json!({"mtime": T2})],
                Some(&inside),
                Upload::Wanted,
            ),
            (
                "another size",
                vec![kept.clone(), json!({"size": 6})],
                Some(&inside),
                Upload::Wanted,
            ),
            (
                "hashed and not kept",
                vec![kept.clone(), json!({"kept_at": null})],
                Some(&inside),
                Upload::Wanted,
            ),
            (
                "two sizes that are none are not equal",
                vec![kept, json!({"size": null, "hashed_size": null})],
                Some(&inside),
                Upload::Wanted,
            ),
        ] {
            assert_eq!(
                upload_of(&with(&changes), above, &choices),
                upload,
                "{case}"
            );
        }
    }

    #[test]
    fn the_chosen_fixture_has_the_rows_a_reply_gives() {
        let parse = |text| serde_json::from_str::<Value>(text).unwrap();
        let reply = parse(include_str!("../../testdata/home/chosen_reply.json"));
        let plain = parse(include_str!("../../testdata/home/list_reply.json"));
        let fields =
            |value: &Value| -> Vec<String> { value.as_object().unwrap().keys().cloned().collect() };
        assert_eq!(fields(&reply), fields(&plain));
        assert_eq!(reply["limits"], plain["limits"]);
        assert_eq!(reply["limits"], limits(Some(256 << 20)));
        assert_eq!(limits(None).get("max_file"), None);

        let choices = include([ROOT_KEY.to_owned()]);
        let above = way(&[ROOT_KEY], false);
        let mut uploads = Vec::new();
        let rows = reply["rows"].as_array().unwrap();
        for expected in rows {
            let name = expected["name"].as_str().unwrap();
            let (key, parent) = (&expected["_key"], expected["parent"].as_str().unwrap());
            let mut stored = expected.clone();
            let fields = stored.as_object_mut().unwrap();
            for made in ["kind", "path", "upload", "why"] {
                fields.remove(made);
            }
            fields.insert("_id".into(), json!(format!("home_files/{key}")));
            fields.insert("_rev".into(), json!("_kF2a---"));
            fields.insert("entry".into(), json!(entry_of(parent, name)));

            // The same three steps as in a call.
            let read = row("file", stored, None);
            let upload = upload_of(&read, Some(&above), &choices);
            let shown = shown(read, upload).unwrap();
            let folder = expected["path"].as_str().unwrap().strip_suffix(name);
            let folder = folder.unwrap().trim_end_matches('/');
            assert_eq!(&row("file", shown, Some(folder)), expected);
            uploads.push(expected["upload"].as_str().unwrap());
        }
        assert_eq!(uploads, ["not_taken", "kept", "wanted"]);
        // The last row read is one that no choice covers.
        assert!(rows.iter().all(|row| {
            reply["next"] != json!(format!("files:{}", row["_key"].as_str().unwrap()))
        }));
    }

    /// The folders of a stored map: the parent of each key, and whether it is a
    /// repository.
    type Store = HashMap<String, (Value, bool)>;

    /// `depth` folders, `first` in the home folder, each in the one before.
    fn chain(store: &mut Store, first: usize, depth: usize) {
        store.insert(key(first), (json!(ROOT_KEY), false));
        for n in first + 1..first + depth {
            store.insert(key(n), (json!(key(n - 1)), false));
        }
    }

    /// What the query answers for one head.
    fn answer(store: &Store, head: &str, revision: usize) -> Value {
        let mut above = Vec::new();
        let mut at = json!(head);
        for _ in 0..CLIMB_STEP {
            let key = at.as_str().unwrap_or("-");
            let (folder, parent) = match store.get(key) {
                _ if key == ROOT_KEY => (json!([key, false]), Value::Null),
                Some((parent, repo)) => (json!([key, repo]), parent.clone()),
                None => (Value::Null, Value::Null),
            };
            above.push(folder);
            at = parent;
        }
        json!({"key": head, "above": above, "next": at, "revision": revision})
    }

    /// `above` on a stored map, with the number of queries and the most bytes
    /// that the climbs held. Up to the `moves`-th query the map changes each time.
    async fn above_in(
        store: &Store,
        folders: impl IntoIterator<Item = String>,
        choices: &Choices,
        moves: usize,
    ) -> (Result<HashMap<String, Above>, HandlerError>, usize, usize) {
        let nodes = nodes_of(choices);
        let (mut queries, mut held) = (0, 0);
        let folders = folders.into_iter().collect();
        let result = above_with(&folders, &nodes, None, |heads, mut climbs| {
            queries += 1;
            for head in heads {
                let answer = answer(store, &head, queries.min(moves));
                climbs.pass(&nodes, answer).unwrap();
            }
            held = held.max(
                climbs
                    .ways()
                    .map(|way| way.nodes.capacity() * size_of::<Arc<str>>())
                    .sum(),
            );
            std::future::ready(Ok(climbs))
        })
        .await
        .and_then(|found| found.ok_or_else(never_at_rest));
        (result, queries, held)
    }

    fn nodes(above: &Above) -> Vec<&str> {
        above.nodes.iter().map(|node| &**node).collect()
    }

    #[tokio::test]
    async fn a_way_up_holds_the_folders_with_a_choice_nearest_first() {
        let mut store = Store::new();
        chain(&mut store, 1, 40);
        chain(&mut store, 101, 40);
        store.get_mut(&key(3)).unwrap().1 = true;
        let choices = include([key(40), key(20), key(2), key(999), ROOT_KEY.into()]);
        let folders = [key(40), key(19), key(1), key(140), ROOT_KEY.into()];
        let (found, queries, _) = above_in(&store, folders, &choices, 0).await;
        let found = found.unwrap();
        assert_eq!(queries, 3);
        assert_eq!(found.len(), 5);
        let (k40, k20, k2) = (key(40), key(20), key(2));
        assert_eq!(nodes(&found[&key(40)]), [&k40, &k20, &k2, ROOT_KEY]);
        assert_eq!(nodes(&found[&key(19)]), [&k2, ROOT_KEY]);
        for one in [key(1), key(140), ROOT_KEY.into()] {
            assert_eq!(nodes(&found[&one]), [ROOT_KEY], "{one}");
        }
        // Folder 3 is above two of them.
        for (one, repo) in [(40, true), (19, true), (1, false), (140, false)] {
            assert_eq!(found[&key(one)].repo, repo, "{one}");
        }

        // Without a choice on the home folder it is on no way up.
        let (found, _, _) = above_in(&store, [key(1)], &include([key(2)]), 0).await;
        assert_eq!(nodes(&found.unwrap()[&key(1)]), [""; 0]);
    }

    #[tokio::test]
    async fn a_folder_without_a_way_up_has_no_entry() {
        let mut store = Store::new();
        // As deep as a path of one-byte names can go, and one folder more.
        chain(&mut store, 1, MOST_FOLDERS + 1);
        let at = |n: usize| 10_000 + n;
        // A ring of two and one of `CLIMB_STEP`, a parent that is not there, one
        // that is no key and one that is no text.
        store.insert(key(at(1)), (json!(key(at(2))), true));
        store.insert(key(at(2)), (json!(key(at(1))), false));
        for n in 0..CLIMB_STEP {
            let above = at(100 + (n + 1) % CLIMB_STEP);
            store.insert(key(at(100 + n)), (json!(key(above)), false));
        }
        store.insert(key(at(3)), (json!(key(at(9))), false));
        store.insert(key(at(4)), (json!("odd"), false));
        store.insert("odd".into(), (json!(ROOT_KEY), false));
        store.insert(key(at(5)), (json!(7), false));

        // Each of them holds a choice, and so does the home folder.
        let bad = [1, 2, 3, 4, 5, 100].map(|n| key(at(n)));
        let all = bad.iter().cloned().chain([ROOT_KEY.into(), key(5)]);
        let choices = include(all);
        let folders = bad.iter().cloned().chain([
            key(MOST_FOLDERS),
            key(MOST_FOLDERS + 1),
            key(at(9)),
            "no key".into(),
            String::new(),
        ]);
        let (found, queries, _) = above_in(&store, folders, &choices, 0).await;
        let found = found.unwrap();
        let keys: Vec<&String> = found.keys().collect();
        assert_eq!(keys, [&key(MOST_FOLDERS)]);
        assert_eq!(nodes(&found[&key(MOST_FOLDERS)]), [&key(5), ROOT_KEY]);
        assert!(queries <= MOST_FOLDERS / CLIMB_STEP + 1, "{queries}");
    }

    #[tokio::test]
    async fn a_way_up_read_across_a_change_is_read_again() {
        let mut store = Store::new();
        chain(&mut store, 1, 40);
        let choices = include([key(1)]);
        // 40 folders are three queries, and two tries meet a change.
        let (found, queries, _) = above_in(&store, [key(40)], &choices, 4).await;
        assert_eq!(queries, 2 + 2 + 3);
        assert_eq!(nodes(&found.unwrap()[&key(40)]), [&key(1)]);
        let (found, queries, _) = above_in(&store, [key(40)], &choices, usize::MAX).await;
        assert_eq!(queries, 6);
        let error = found.unwrap_err();
        assert_eq!(handler_error_code(&error), "CONFLICT");
        assert_eq!(
            error.to_string(),
            "the map changed each time the folders above a file were read"
        );
    }

    #[tokio::test]
    async fn the_ways_up_of_one_group_stay_under_their_part_of_the_sum() {
        // A full group of folders, 1,901 deep, with all 500 choices on every
        // way up.
        let mut store = Store::new();
        chain(&mut store, 1, 1_900);
        let ends: Vec<usize> = (10_000..10_000 + CLIMBS_AT_ONCE).collect();
        for &n in &ends {
            store.insert(key(n), (json!(key(1_900)), false));
        }
        let choices = include((1..=MAX_CHOICES).map(key));
        let folders = ends.iter().map(|n| key(*n));
        let (found, _, held) = above_in(&store, folders, &choices, 0).await;
        let found = found.unwrap();
        assert_eq!(found.len(), CLIMBS_AT_ONCE);
        assert!(found.values().all(|above| above.nodes.len() == MAX_CHOICES));
        assert!(held <= WAYS_BYTES, "{held}");
        // The bound is met by what this test makes, so the test is the worst case.
        assert!(held >= CLIMBS_AT_ONCE * MAX_CHOICES * size_of::<Arc<str>>());
    }

    #[test]
    fn the_query_reads_one_parent_for_each_step_and_cuts_each_key() {
        let aql = above_query();
        assert_eq!(aql.matches("DOCUMENT(").count(), CLIMB_STEP);
        assert_eq!(aql.matches("LEFT(").count(), CLIMB_STEP);
        for (open, close) in [('(', ')'), ('[', ']'), ('{', '}')] {
            assert_eq!(aql.matches(open).count(), aql.matches(close).count());
        }
        assert_eq!(aql.matches('@').count(), 1, "only @keys is bound: {aql}");
    }

    fn result(rows: Vec<Value>) -> Reply {
        Reply::page(json!({"hasMore": false, "result": rows}))
    }

    /// The stored choice to include what matches `patterns` below folder 1.
    fn choices_reply(patterns: Value) -> Reply {
        let node = key(1);
        result(vec![json!({
            "key": format!("{node}-include"), "node": node, "rule": "include",
            "patterns": patterns,
        })])
    }

    /// The answer to the page query for `files`: the key, the folder and the name.
    fn files_reply(files: impl IntoIterator<Item = (usize, String, String)>) -> Reply {
        let mut rows = vec![json!({"revision": 7, "known": true, "folders": 0})];
        rows.extend(files.into_iter().map(|(n, parent, name)| {
            json!({
                "_key": key(n), "parent": parent, "name": name, "ext": "md",
                "route": "document", "size": 5, "mtime": T1, "link": false, "present": true,
            })
        }));
        result(rows)
    }

    fn chosen(limit: u32) -> ListParams {
        ListParams {
            chosen: Some(true),
            limit: Some(limit),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn a_page_goes_on_after_the_last_row_read_and_not_the_last_row_shown() {
        let mut store = Store::new();
        chain(&mut store, 1, 1);
        let file = |n: usize, parent: &str| (n, parent.to_owned(), format!("{n}.md"));
        let mut mock = Mock::new(vec![
            choices_reply(json!([])),
            files_reply([
                file(11, &key(1)),
                file(12, ROOT_KEY),
                file(13, ROOT_KEY),
                file(14, &key(1)),
            ]),
            result(vec![answer(&store, &key(1), 7)]),
            result(vec![json!({
                "key": key(1), "names": ["d", ""], "next": null, "revision": 7,
            })]),
        ])
        .await;
        let reply = list(&mock.pool, chosen(3)).await.unwrap();
        let rows = reply["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 1, "{reply}");
        assert_eq!(rows[0]["_key"], json!(key(11)));
        assert_eq!(rows[0]["path"], "d/11.md");
        assert_eq!(rows[0]["upload"], "wanted");
        assert_eq!(reply["next"], json!(format!("files:{}", key(13))));

        // The choices once, the page, the ways up, and the path of the one row
        // that stays.
        let sent = mock.event("POST cursor").await;
        assert!(
            sent["query"]
                .as_str()
                .unwrap()
                .contains(super::super::CHOICES)
        );
        mock.event("POST cursor").await;
        for _ in 0..2 {
            let sent = mock.event("POST cursor").await;
            assert_eq!(sent["bindVars"]["keys"], json!([key(1)]));
        }
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_page_whose_folders_are_from_another_revision_is_decided_again() {
        // Folder 1 is chosen, and the file is in it at revision 7. A batch puts
        // folder 1 elsewhere and the file into folder 2 before the ways up are
        // read. The rows of 7 are not decided by the folders of 8.
        let mut store = Store::new();
        chain(&mut store, 1, 1);
        chain(&mut store, 2, 1);
        let page = |revision: u64, folder: usize| {
            result(vec![
                json!({"revision": revision, "known": true, "folders": 0}),
                json!({
                    "_key": key(11), "parent": key(folder), "name": "a.md", "ext": "md",
                    "route": "document", "size": 5, "mtime": T1, "link": false, "present": true,
                }),
            ])
        };
        let chosen_folder = result(vec![json!({
            "key": format!("{}-include", key(1)), "node": key(1), "rule": "include",
            "patterns": [],
        })]);
        let mut mock = Mock::new(vec![
            chosen_folder,
            page(7, 1),
            result(vec![answer(&store, &key(1), 8)]),
            page(8, 2),
            result(vec![answer(&store, &key(2), 8)]),
        ])
        .await;
        let params = ListParams {
            paths: Some(false),
            ..chosen(10)
        };
        let reply = list(&mock.pool, params).await.unwrap();
        assert_eq!(
            (&reply["revision"], &reply["rows"]),
            (&json!(8), &json!([]))
        );
        for _ in 0..5 {
            mock.event("POST cursor").await;
        }
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_page_cut_by_its_paths_goes_on_after_its_last_row() {
        // The path of folder 1 is 3,839 bytes, so about 260 rows fill a page.
        // Every other row is chosen, and one row more was read than the limit.
        let mut store = Store::new();
        chain(&mut store, 1, 1);
        let name = |n: usize| format!("{n}.{}", if n % 2 == 1 { "md" } else { "log" });
        let files = (1_001..=1_900).map(|n| (n, key(1), name(n)));
        let mut names = vec!["n".repeat(255); 15];
        names.push(String::new());
        let mock = Mock::new(vec![
            choices_reply(json!(["*.md"])),
            files_reply(files),
            result(vec![answer(&store, &key(1), 7)]),
            result(vec![json!({
                "key": key(1), "names": names, "next": null, "revision": 7,
            })]),
        ])
        .await;
        let reply = list(&mock.pool, chosen(899)).await.unwrap();
        let rows = reply["rows"].as_array().unwrap();
        assert!(rows.len() > 200 && rows.len() < 300, "{}", rows.len());
        assert!(reply["rows"].to_string().len() <= LIST_PAGE_BYTES);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["_key"], json!(key(1_001 + 2 * i)));
        }
        // From here on nothing was shown, the rows that were read included.
        let last = key(1_001 + 2 * (rows.len() - 1));
        assert_eq!(reply["next"], json!(format!("files:{last}")));
    }

    #[tokio::test]
    async fn a_page_cut_by_what_is_added_goes_on_after_its_last_row() {
        // 2,000 rows of 514 bytes are 20 KB under the page's bytes, and `upload`
        // adds 18 bytes to each. Files in the home folder need no climb.
        let rows = |numbers: std::ops::Range<usize>| -> Vec<Value> {
            let row = |n| {
                let mut row = json!({
                    "_key": key(n), "parent": ROOT_KEY, "name": "a", "ext": "md", "kind": "file",
                    "route": "document", "size": 5, "mtime": T1, "link": false, "present": true,
                    "btime": "",
                });
                row["btime"] = json!("0".repeat(514 - row.to_string().len()));
                row
            };
            numbers.map(row).collect()
        };
        let mut first = vec![json!({"revision": 7, "known": true, "folders": 0})];
        first.extend(rows(0..1_000));
        let mock = Mock::new(vec![
            include_all_reply(),
            Reply::page(json!({"id": "123", "hasMore": true, "result": first})),
            result(rows(1_000..2_000)),
        ])
        .await;
        let params = ListParams {
            paths: Some(false),
            ..chosen(1_999)
        };
        let reply = list(&mock.pool, params).await.unwrap();
        let shown = reply["rows"].as_array().unwrap().len();
        assert!(shown > 1_900 && shown < 1_999, "{shown}");
        assert!(reply["rows"].to_string().len() <= LIST_PAGE_BYTES);
        assert_eq!(reply["next"], json!(format!("files:{}", key(shown - 1))));
    }

    /// The choices reply for an include of everything.
    fn include_all_reply() -> Reply {
        result(vec![json!({
            "key": "root-include", "node": ROOT_KEY, "rule": "include", "patterns": [],
        })])
    }

    #[tokio::test]
    async fn a_page_with_more_folders_than_one_group_keeps_all_its_rows() {
        let folders = 1..=CLIMBS_AT_ONCE + 1;
        let mut store = Store::new();
        for n in folders.clone() {
            chain(&mut store, n, 1);
        }
        let ways = |numbers: std::ops::RangeInclusive<usize>| {
            result(numbers.map(|n| answer(&store, &key(n), 7)).collect())
        };
        let files = folders.map(|n| (1_000 + n, key(n), format!("{n}.md")));
        let mock = Mock::new(vec![
            include_all_reply(),
            files_reply(files),
            ways(1..=CLIMBS_AT_ONCE),
            ways(CLIMBS_AT_ONCE + 1..=CLIMBS_AT_ONCE + 1),
        ])
        .await;
        let params = ListParams {
            paths: Some(false),
            ..chosen(1_000)
        };
        let reply = list(&mock.pool, params).await.unwrap();
        let rows = reply["rows"].as_array().unwrap();
        assert_eq!(rows.len(), CLIMBS_AT_ONCE + 1);
        assert_eq!(rows[CLIMBS_AT_ONCE]["_key"], json!(key(1_257)));
        assert_eq!(reply["next"], Value::Null);
    }

    #[tokio::test]
    async fn more_folders_than_one_group_are_refused_and_not_read() {
        let mut mock = Mock::new(vec![]).await;
        let folders = (0..=CLIMBS_AT_ONCE).map(key).collect();
        let error = above(&mock.pool, &folders, &include([key(1)]))
            .await
            .unwrap_err();
        assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
        assert!(mock.events.try_recv().is_err(), "a query was sent");
    }

    #[tokio::test]
    async fn a_time_limit_can_end_a_page_between_two_rows() {
        // Files in the home folder need no query, so only the pause between two
        // rows hands the thread back. A time limit is looked at only then.
        let mock = Mock::new(vec![]).await;
        let row = |n| json!({"_key": key(n), "parent": ROOT_KEY, "name": "a", "present": true});
        let choices = include([ROOT_KEY.to_owned()]);
        let rows = vec![row(1), row(2)];
        let mut page = std::pin::pin!(keep_chosen(&mock.pool, rows, 10, &choices, 7));
        let paused =
            std::future::poll_fn(|cx| std::task::Poll::Ready(page.as_mut().poll(cx).is_pending()));
        assert!(paused.await, "the page was decided in one go");
        assert_eq!(page.await.unwrap().unwrap().rows.len(), 2);
    }

    #[tokio::test]
    async fn a_choice_that_cannot_be_read_stops_the_call_before_the_page() {
        let mut mock = Mock::new(vec![choices_reply(Value::Null)]).await;
        let error = list(&mock.pool, chosen(10)).await.unwrap_err();
        assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
        mock.event("POST cursor").await;
        assert!(mock.events.try_recv().is_err(), "a second query was sent");
    }

    #[tokio::test]
    async fn chosen_with_folders_is_refused_before_any_query() {
        let mut mock = Mock::new(vec![]).await;
        let params = ListParams {
            kind: Some("folder".into()),
            ..chosen(10)
        };
        let error = list(&mock.pool, params).await.unwrap_err();
        assert_eq!(handler_error_code(&error), "INVALID_PARAMS");
        assert_eq!(
            error.to_string(),
            "invalid parameter 'chosen': chosen is about files"
        );
        assert!(mock.events.try_recv().is_err(), "a query was sent");
    }
}

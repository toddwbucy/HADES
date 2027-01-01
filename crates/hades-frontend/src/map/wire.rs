//! The shapes of `home_list` and `home_apply`, as the mapper reads and writes
//! them (g13 step 1). The contract is `docs/daemon-protocol.md`, "Commands —
//! Home map", and the two fixtures in `hades-core/testdata/home`.
//!
//! What a request can hold is decided here: an op is built from an [`Entry`],
//! which has no path, no link target, no owner and no mode.

use std::collections::HashMap;

use anyhow::Context;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::walk::{Entry, Kind, Walk};

/// The `parent` of what lies directly in the home folder.
pub const ROOT_KEY: &str = "root";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RowKind {
    Folder,
    File,
}

impl RowKind {
    pub fn of(entry: &Entry) -> Self {
        match entry.kind {
            Kind::Folder { .. } => Self::Folder,
            Kind::File { .. } => Self::File,
        }
    }
}

/// One stored row, with the fields that the comparison reads. The mapper asks
/// for no paths, and a field that it does not know is left out.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct StoredRow {
    #[serde(rename = "_key")]
    pub key: String,
    pub kind: RowKind,
    pub parent: String,
    pub name: String,
    pub present: bool,
    #[serde(default)]
    pub dev: String,
    #[serde(default)]
    pub ino: String,
    pub btime: Option<String>,
    pub closed: Option<String>,
    #[serde(default)]
    pub repo: bool,
    pub size: Option<u64>,
    pub mtime: Option<String>,
    #[serde(default)]
    pub link: bool,
    /// Of a file: `mapped` as long as nothing was read from it.
    pub state: Option<String>,
    /// The SHA-256 of the bytes that the endpoint last had of a file.
    pub content_hash: Option<String>,
}

impl StoredRow {
    /// Whether the endpoint has read the content of this file.
    pub fn is_read(&self) -> bool {
        self.kind == RowKind::File && self.state.as_deref().is_some_and(|state| state != "mapped")
    }

    /// Whether the row holds what the walk saw of `entry`.
    pub fn is_as(&self, entry: &Entry) -> bool {
        let same = self.dev == entry.dev.to_string()
            && self.ino == entry.ino.to_string()
            && self.btime == entry.btime;
        same && match &entry.kind {
            Kind::Folder { closed, repo } => {
                self.kind == RowKind::Folder
                    && self.closed.as_deref() == *closed
                    && self.repo == *repo
            }
            Kind::File { size, mtime, link } => {
                self.kind == RowKind::File
                    && self.size == Some(*size)
                    && self.mtime.as_ref() == Some(mtime)
                    && self.link == *link
            }
        }
    }
}

/// The whole stored map at one revision, the home folder's own row left out.
#[derive(Debug, Default, Clone)]
pub struct Stored {
    pub revision: u64,
    pub rows: Vec<StoredRow>,
    /// The most ops that one `home_apply` takes.
    pub batch_ops: usize,
}

/// One page of `home_list`: its revision, its rows, the cursor of the next page
/// and the most ops of a batch.
pub fn read_page(data: &Value) -> anyhow::Result<(u64, Vec<StoredRow>, Option<String>, usize)> {
    #[derive(Deserialize)]
    struct Page {
        revision: u64,
        rows: Vec<StoredRow>,
        next: Option<String>,
        limits: Limits,
    }
    #[derive(Deserialize)]
    struct Limits {
        batch_ops: usize,
    }
    // The parser's own error can repeat a name of the map.
    let page = Page::deserialize(data)
        .ok()
        .context("a page of home_list has another shape than this mapper reads")?;
    anyhow::ensure!(
        page.limits.batch_ops > 0,
        "the endpoint takes no op in a batch"
    );
    Ok((page.revision, page.rows, page.next, page.limits.batch_ops))
}

/// The key of the present row at these names, walked down from the root (g13 step
/// 2). No name at all is the home folder itself.
pub(crate) fn key_at(stored: &Stored, names: &[String]) -> Option<String> {
    let mut at = ROOT_KEY;
    for name in names {
        let row = stored
            .rows
            .iter()
            .find(|row| row.present && row.parent == at && row.name == *name)?;
        at = &row.key;
    }
    Some(at.to_owned())
}

/// The walk's file for each present key, matched from the root down (g13 step 2).
/// A row that the walk did not record has none.
pub(crate) fn entries_by_key(walk: &Walk, stored: &Stored) -> HashMap<String, usize> {
    let rows = stored.rows.iter().filter(|row| row.present);
    let places: HashMap<_, _> = rows
        .map(|row| {
            (
                (row.parent.as_str(), row.name.as_str(), row.kind),
                &*row.key,
            )
        })
        .collect();
    // A parent comes before what it holds, so its key is known by then.
    let mut keys: Vec<Option<&str>> = Vec::with_capacity(walk.entries.len());
    let mut files = HashMap::new();
    for (index, entry) in walk.entries.iter().enumerate() {
        let key = match entry.parent {
            None => Some(ROOT_KEY),
            Some(parent) => keys[parent].and_then(|parent| {
                let place = (parent, entry.name.as_str(), RowKind::of(entry));
                places.get(&place).copied()
            }),
        };
        keys.push(key);
        if let (Some(key), Kind::File { .. }) = (key, &entry.kind) {
            files.insert(key.to_owned(), index);
        }
    }
    files
}

/// What the walk saw of one entry. An absent value is left out, never `null`.
fn node(entry: &Entry) -> Value {
    let mut node = Map::new();
    node.insert("dev".into(), json!(entry.dev.to_string()));
    node.insert("ino".into(), json!(entry.ino.to_string()));
    if let Some(btime) = &entry.btime {
        node.insert("btime".into(), json!(btime));
    }
    match &entry.kind {
        Kind::Folder { closed, repo } => {
            node.insert("kind".into(), json!("folder"));
            node.insert("repo".into(), json!(repo));
            if let Some(closed) = closed {
                node.insert("closed".into(), json!(closed));
            }
        }
        Kind::File { size, mtime, link } => {
            node.insert("kind".into(), json!("file"));
            node.insert("size".into(), json!(size));
            node.insert("mtime".into(), json!(mtime));
            node.insert("link".into(), json!(link));
        }
    }
    Value::Object(node)
}

pub fn add_op(key: &str, parent: &str, entry: &Entry) -> Value {
    json!({"op": "add", "key": key, "parent": parent, "name": entry.name, "node": node(entry)})
}

pub fn move_op(key: &str, parent: &str, name: &str) -> Value {
    json!({"op": "move", "key": key, "parent": parent, "name": name})
}

pub fn change_op(key: &str, entry: &Entry) -> Value {
    json!({"op": "change", "key": key, "node": node(entry)})
}

/// `reason` is for what the settings take off the map: `private` or `closed`. Then
/// the backend removes what it read of it as well (g13 step 3).
pub fn gone_op(key: &str, reason: Option<&str>) -> Value {
    match reason {
        Some(reason) => json!({"op": "gone", "key": key, "reason": reason}),
        None => json!({"op": "gone", "key": key}),
    }
}

/// `place` is the folder's key and the name, for a row that comes back at another
/// place than its last one (g13 step 3).
pub fn back_op(key: &str, place: Option<(&str, &str)>, entry: &Entry) -> Value {
    match place {
        Some((parent, name)) => {
            json!({"op": "back", "key": key, "parent": parent, "name": name, "node": node(entry)})
        }
        None => json!({"op": "back", "key": key, "node": node(entry)}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    fn entry(name: &str, ino: u64, btime: Option<&str>, kind: Kind) -> Entry {
        Entry {
            parent: Some(0),
            name: name.to_owned(),
            dev: 66306,
            ino,
            btime: btime.map(str::to_owned),
            kind,
        }
    }

    #[test]
    fn the_ops_match_the_call_fixture() {
        let call = fixture(include_str!(
            "../../../hades-core/testdata/home/apply_call.json"
        ));
        let folder = entry(
            "caf\u{e9} projects",
            1835021,
            Some("2026-12-23T08:02:11.482915300Z"),
            Kind::Folder {
                closed: None,
                repo: true,
            },
        );
        let edited = entry(
            "my notes.md",
            1835044,
            None,
            Kind::File {
                size: 2318,
                mtime: "2026-12-24T10:11:12.123456789Z".into(),
                link: false,
            },
        );
        let link = entry(
            "link.pdf",
            1835102,
            Some("2026-12-22T17:40:00.000000000Z"),
            Kind::File {
                size: 31,
                mtime: "2026-12-22T17:40:00.000000000Z".into(),
                link: true,
            },
        );
        let returned = entry(
            "report.md",
            1835120,
            None,
            Kind::File {
                size: 4096,
                mtime: "2026-12-24T10:11:12.123456789Z".into(),
                link: false,
            },
        );
        let place = ("3f8a1c5e9b2d4760a1c3e5f7092b4d68", "report.md");
        let ops = json!([
            add_op("3f8a1c5e9b2d4760a1c3e5f7092b4d68", ROOT_KEY, &folder),
            move_op(
                "b7d20e94c1a84f3e8d5602a9f4c7b138",
                "3f8a1c5e9b2d4760a1c3e5f7092b4d68",
                "old notes.md"
            ),
            change_op("5c0e7a21d9f64b8a93c1e4d6a8b02f75", &edited),
            gone_op("e91b4d7a06c352f8b4a9d1c70e8f2a36", None),
            back_op("0a6f3b8c2e1d49f5a7c4b9e8d2f10563", None, &link),
            back_op("d4c81f60a7e24b39856f1b0c3ea9d752", Some(place), &returned),
        ]);
        assert_eq!(ops, call["ops"]);
    }

    #[test]
    fn the_reply_fixture_is_read() {
        let reply = fixture(include_str!(
            "../../../hades-core/testdata/home/list_reply.json"
        ));
        let (revision, rows, next, batch_ops) = read_page(&reply).unwrap();
        assert_eq!((revision, rows.len(), batch_ops), (4, 4, 2000));
        assert_eq!(
            next.as_deref(),
            Some("files:5c0e7a21d9f64b8a93c1e4d6a8b02f75")
        );
        assert_eq!(rows[1].closed.as_deref(), Some("hidden"));
        assert!(rows[2].link && rows[2].kind == RowKind::File);
        assert_eq!(rows[3].size, Some(2318));
        assert!(rows[0].is_as(&entry(
            "caf\u{e9} projects",
            1835021,
            Some("2026-12-23T08:02:11.482915300Z"),
            Kind::Folder {
                closed: None,
                repo: true
            },
        )));
    }

    #[test]
    fn a_page_of_another_shape_is_refused_without_its_text() {
        for page in [
            json!({"revision": 1, "rows": [{"_key": "k", "name": "diary"}], "next": null,
                   "limits": {"batch_ops": 1}}),
            json!({"revision": 1, "rows": [], "next": null, "limits": {"batch_ops": 0}}),
            json!({"rows": []}),
        ] {
            let error = format!("{:#}", read_page(&page).unwrap_err());
            assert!(!error.contains("diary"), "{error}");
        }
    }
}

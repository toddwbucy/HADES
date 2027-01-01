//! The backend's map for the tests of the mapper (g13 step 1): the rules of
//! `home.apply` as `docs/daemon-protocol.md` states them, held in memory.
//!
//! It is a second copy of `hades-core/src/home/apply.rs` on purpose. This crate
//! speaks to the backend by its contract, and the real handler needs a server:
//! `hades-core/tests/home_map.rs` tests that one in CI.

use std::collections::{BTreeMap, HashSet};

use serde_json::{Value, json};

use super::wire::{ROOT_KEY, RowKind, Stored, StoredRow};

pub const BATCH_OPS: usize = 2_000;

#[derive(Debug, Clone)]
struct Held {
    row: StoredRow,
}

#[derive(Debug, Default, Clone)]
pub struct Model {
    pub revision: u64,
    rows: BTreeMap<String, Held>,
    /// The places of the present rows: the folder's key and the name.
    taken: HashSet<(String, String)>,
}

impl Model {
    /// The map as the mapper reads it.
    pub fn stored(&self) -> Stored {
        Stored {
            revision: self.revision,
            rows: self.rows.values().map(|held| held.row.clone()).collect(),
            batch_ops: BATCH_OPS,
        }
    }

    /// One page of `home_list`, from the cursor that the arguments name.
    pub fn page(&self, arguments: &Value, page_rows: usize) -> Value {
        let from = arguments["cursor"].as_str().map_or(0, |cursor| {
            cursor.strip_prefix("row:").unwrap().parse().unwrap()
        });
        let stored = self.stored();
        let rows: Vec<Value> = stored
            .rows
            .iter()
            .skip(from)
            .take(page_rows)
            .map(|row| {
                json!({
                    "_key": row.key, "kind": match row.kind {
                        RowKind::Folder => "folder",
                        RowKind::File => "file",
                    },
                    "parent": row.parent, "name": row.name, "present": row.present,
                    "dev": row.dev, "ino": row.ino, "btime": row.btime,
                    "closed": row.closed, "repo": row.repo, "size": row.size,
                    "mtime": row.mtime, "link": row.link, "state": row.state,
                    "content_hash": row.content_hash,
                    "first_seen": "2026-12-24T10:11:12.000000000Z",
                })
            })
            .collect();
        let after = from + rows.len();
        let next = (after < stored.rows.len()).then(|| format!("row:{after}"));
        json!({
            "revision": stored.revision, "rows": rows, "next": next,
            "limits": {"batch_ops": BATCH_OPS, "list_limit": 2000},
        })
    }

    pub fn present(&self) -> usize {
        self.rows.values().filter(|held| held.row.present).count()
    }

    /// The path of each present row, in the order of their bytes.
    pub fn paths(&self) -> Vec<String> {
        let present = self.rows.values().filter(|held| held.row.present);
        let mut paths: Vec<String> = present.map(|held| self.path(&held.row)).collect();
        paths.sort();
        paths
    }

    fn path(&self, row: &StoredRow) -> String {
        match self.rows.get(&row.parent) {
            Some(above) => format!("{}/{}", self.path(&above.row), row.name),
            None => row.name.clone(),
        }
    }

    pub fn key(&self, path: &str) -> String {
        self.rows
            .values()
            .find(|held| self.path(&held.row) == path)
            .unwrap_or_else(|| panic!("no row at {path}"))
            .row
            .key
            .clone()
    }

    pub fn set_read(&mut self, path: &str) {
        let key = self.key(path);
        read(&mut self.rows.get_mut(&key).unwrap().row);
    }

    /// The same, of these bytes.
    pub fn set_read_of(&mut self, path: &str, hash: &str) {
        self.set_read(path);
        let key = self.key(path);
        self.rows.get_mut(&key).unwrap().row.content_hash = Some(hash.into());
    }

    /// As after `home.put`: the row says which bytes the backend has.
    pub fn set_bytes(&mut self, key: &str) {
        let held = self.rows.get_mut(key).unwrap();
        held.row.content_hash = Some(super::diff::tests::hash_of(1));
    }

    /// As after `home.forget`: nothing that was read of the file is held. The row
    /// keeps the hash of the copy, as on the backend. A gone row leaves.
    pub fn unread(&mut self, key: &str) {
        let Some(held) = self.rows.get_mut(key) else {
            return;
        };
        if held.row.present {
            held.row.state = Some("mapped".into());
        } else {
            self.rows.remove(key);
        }
    }

    /// Marks the present file at this place in the order of the keys, if there
    /// is one.
    pub fn set_read_at(&mut self, at: usize) {
        let mut files = self
            .rows
            .values_mut()
            .filter(|held| held.row.present && held.row.kind == RowKind::File);
        if let Some(held) = files.nth(at) {
            read(&mut held.row);
        }
    }

    pub fn copy_gone_row(&mut self, name: &str, key: String) {
        let found = self.rows.values().find(|held| held.row.name == name);
        let mut held = found.unwrap().clone();
        assert!(!held.row.present);
        held.row.key.clone_from(&key);
        self.rows.insert(key, held);
    }

    /// One batch, all of it or none.
    pub fn apply_batch(&mut self, revision: u64, ops: &[Value]) -> Result<Value, String> {
        assert_eq!(revision, self.revision, "the caller checks the revision");
        if ops.len() > BATCH_OPS {
            return Err("too many ops".into());
        }
        let mut next = self.clone();
        let mut applied = json!({"add": 0, "move": 0, "change": 0, "gone": 0, "back": 0});
        let mut unchanged = 0;
        for op in ops {
            let key = op["key"].as_str().unwrap_or_default();
            let was_gone = next.rows.get(key).is_some_and(|held| !held.row.present);
            if next.apply(op)? {
                // The counts are of present rows, so a row that was gone is in none.
                if op["op"] == "gone" && was_gone {
                    continue;
                }
                let count = &mut applied[op["op"].as_str().unwrap()];
                *count = json!(count.as_u64().unwrap() + 1);
            } else {
                unchanged += 1;
            }
        }
        next.revision += 1;
        *self = next;
        Ok(json!({"revision": self.revision, "applied": applied, "unchanged": unchanged}))
    }

    /// One op. `Ok(false)` is an op that had nothing to do.
    pub fn apply(&mut self, op: &Value) -> Result<bool, String> {
        let text = |field: &str| op[field].as_str().unwrap_or_default().to_owned();
        let (key, parent, name) = (text("key"), text("parent"), text("name"));
        let hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
        if key.len() != 32 || !key.bytes().all(hex) {
            return Err("the key is not 32 lowercase hex characters".into());
        }
        match text("op").as_str() {
            "add" => {
                if self.rows.contains_key(&key) {
                    return Err("the key is in the map".into());
                }
                self.check_place(&key, &parent, &name)?;
                let row = row_of(&key, &parent, &name, &op["node"]);
                self.taken.insert((parent, name));
                self.rows.insert(key, Held { row });
            }
            "move" => {
                let held = self.present_row(&key)?;
                if held.row.parent == parent && held.row.name == name {
                    return Ok(false);
                }
                self.check_place(&key, &parent, &name)?;
                let row = &mut self.rows.get_mut(&key).unwrap().row;
                self.taken.remove(&(row.parent.clone(), row.name.clone()));
                self.taken.insert((parent.clone(), name.clone()));
                (row.parent, row.name) = (parent, name);
            }
            "change" => {
                let old = self.present_row(&key)?.row.clone();
                let mut row = row_of(&key, &old.parent, &old.name, &op["node"]);
                if row.kind != old.kind {
                    return Err("another kind".into());
                }
                (row.state, row.content_hash) = (old.state.clone(), old.content_hash.clone());
                if row.state.as_deref() == Some("current")
                    && (row.size, &row.mtime) != (old.size, &old.mtime)
                {
                    row.state = Some("drifted".into());
                }
                if row.closed.is_some() && self.holds(&key, true) {
                    return Err("the folder still holds present rows".into());
                }
                if row == old {
                    return Ok(false);
                }
                self.rows.get_mut(&key).unwrap().row = row;
            }
            "gone" if op.get("reason").is_some() => {
                let reason = text("reason");
                if !matches!(reason.as_str(), "private" | "closed") {
                    return Err("an unknown reason".into());
                }
                let Some(held) = self.rows.get(&key) else {
                    return Ok(false);
                };
                if self.holds(&key, false) {
                    return Err("the folder still holds rows".into());
                }
                if held.row.present {
                    self.taken
                        .remove(&(held.row.parent.clone(), held.row.name.clone()));
                }
                self.rows.remove(&key);
            }
            "gone" => {
                let Some(held) = self.rows.get(&key).filter(|held| held.row.present) else {
                    return Ok(false);
                };
                let kept = match held.row.kind {
                    RowKind::File => held.row.is_read(),
                    RowKind::Folder if self.holds(&key, true) => {
                        return Err("the folder still holds present rows".into());
                    }
                    RowKind::Folder => self.holds(&key, false),
                };
                self.taken
                    .remove(&(held.row.parent.clone(), held.row.name.clone()));
                if kept {
                    let row = &mut self.rows.get_mut(&key).unwrap().row;
                    row.present = false;
                    if row.kind == RowKind::File {
                        row.state = Some("gone".into());
                    }
                } else {
                    self.rows.remove(&key);
                }
            }
            "back" => {
                let old = self.rows.get(&key).ok_or("not in the map")?.row.clone();
                if old.present {
                    return Ok(false);
                }
                let (parent, name) = match (op.get("parent"), op.get("name")) {
                    (Some(_), Some(_)) => (parent, name),
                    (None, None) => (old.parent, old.name),
                    _ => return Err("both parent and name, or neither".into()),
                };
                let mut row = row_of(&key, &parent, &name, &op["node"]);
                if row.kind != old.kind {
                    return Err("another kind".into());
                }
                if row.kind == RowKind::File {
                    (row.state, row.content_hash) = (Some("drifted".into()), old.content_hash);
                }
                self.check_place(&key, &parent, &name)?;
                self.taken.insert((parent, name));
                self.rows.get_mut(&key).unwrap().row = row;
            }
            other => return Err(format!("unknown op {other:?}")),
        }
        Ok(true)
    }

    fn present_row(&self, key: &str) -> Result<&Held, String> {
        let held = self.rows.get(key).ok_or("not in the map")?;
        match held.row.present {
            true => Ok(held),
            false => Err("gone from the home folder".into()),
        }
    }

    fn holds(&self, folder: &str, only_present: bool) -> bool {
        self.rows
            .values()
            .any(|held| held.row.parent == folder && (held.row.present || !only_present))
    }

    /// The parent is an open folder that reaches the home folder without
    /// passing `key`, and nothing present has the place.
    fn check_place(&self, key: &str, parent: &str, name: &str) -> Result<(), String> {
        let mut at = parent;
        for _ in 0..=self.rows.len() {
            if at == ROOT_KEY {
                break;
            }
            if at == key {
                return Err("a folder cannot move into itself".into());
            }
            at = &self.rows.get(at).ok_or("no way home")?.row.parent;
        }
        if at != ROOT_KEY {
            return Err("no way home".into());
        }
        if parent != ROOT_KEY {
            let above = &self.present_row(parent)?.row;
            if above.kind != RowKind::Folder || above.closed.is_some() {
                return Err("the parent is not an open folder".into());
            }
        }
        if self.taken.contains(&(parent.to_owned(), name.to_owned())) {
            return Err("the place is taken".into());
        }
        Ok(())
    }
}

/// Something was read from the file. Its row is kept when it goes. What the bytes were
/// follows from the inode, as in the tests of the comparison.
fn read(row: &mut StoredRow) {
    row.state = Some("current".into());
    let ino: u64 = row.ino.parse().unwrap();
    row.content_hash = Some(super::diff::tests::hash_of(ino));
}

/// The row that an op makes. A field that is not one of the contract is a fault
/// of the test's subject.
fn row_of(key: &str, parent: &str, name: &str, node: &Value) -> StoredRow {
    let mut row = node.clone();
    let fields = row.as_object_mut().expect("a node");
    fields.insert("_key".into(), json!(key));
    fields.insert("parent".into(), json!(parent));
    fields.insert("name".into(), json!(name));
    fields.insert("present".into(), json!(true));
    if node["kind"] == "file" {
        fields.insert("state".into(), json!("mapped"));
    }
    serde_json::from_value(row).expect("a node of the contract")
}

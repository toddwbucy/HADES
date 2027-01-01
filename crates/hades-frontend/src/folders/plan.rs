//! What Ingest would do with the marks of the page (g13).
//!
//! It walks the disk with the new marks, which are only in memory, and compares with
//! the stored map by the code of `map`. Nothing is written and nothing is changed.
//! The calls that it makes read the map, the choices and the readings.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Context;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use super::marks::{self, Choices, Keys, Marks, Stated};
use super::{Folders, Refused};
use crate::map::diff::{self, diff, hash_candidates};
use crate::map::forget::{self, Forgotten};
use crate::map::report;
use crate::map::run::{Hashed, MapBackend, Removal, hash_all, new_key, read_whole_map, would_stop};
use crate::map::settings::{Place, Settings};
use crate::map::upload::never_taken;
use crate::map::walk::{Kind, Walk, join, walk_until};
use crate::map::wire::{ROOT_KEY, RowKind, Stored};
use crate::mcp_client::ToolError;

/// The most choices that one map holds, as `home.choose` has it.
const MAX_CHOICES: usize = 500;
/// The most documents that stay for a link that the page lists.
const MAX_LINKED: usize = 100;

#[derive(Debug, Default, Clone, Serialize)]
pub struct Plan {
    /// The id by which `ingest` names it.
    pub plan: String,
    pub map: MapCounts,
    pub embed: Embed,
    pub remove: Remove,
    pub linked: Vec<String>,
    /// Folders that go in by their names only, on the way to a mark.
    pub way: Vec<String>,
    pub notes: Vec<String>,
    /// The run would change the two lists of a settings file that has them.
    pub save: bool,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct MapCounts {
    /// Folders that come on the map.
    pub add: u64,
    /// Folders that go off it.
    pub take_off: u64,
    /// File names that come on it.
    pub files: u64,
    /// File names that go off it because the files are gone from the disk.
    pub files_off: u64,
    /// Everything else in which the map will differ: a change, a move.
    pub other: u64,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct Embed {
    pub files: u64,
    pub bytes: u64,
}

/// In files.
#[derive(Debug, Default, Clone, Serialize)]
pub struct Remove {
    pub unmapped: u64,
    pub not_embedded: u64,
    pub gone: u64,
    pub linked: u64,
    /// Of `linked`, those of files that are gone. The backend removes them only
    /// together with the gone files.
    pub gone_linked: u64,
}

impl Plan {
    /// Whether the run needs a yes to the question, before any box of it is ticked.
    pub fn removes(&self) -> bool {
        self.map.take_off + self.remove.unmapped + self.remove.not_embedded > 0
    }
}

/// A plan with what the run needs to hold to it.
pub struct Computed {
    pub plan: Plan,
    pub marks: Marks,
    /// What the disk, the settings file and the stored state said.
    pub print: [u8; 32],
    /// The settings file as it was, and as the run writes it.
    pub old: Option<Vec<u8>>,
    pub text: String,
    /// The most that the map pass may take off.
    pub removal: Removal,
    /// How many ops the map pass sends.
    pub ops: u64,
    /// The keys of the files whose readings the plan counted. No other is removed.
    pub reviewed: HashSet<String>,
}

/// A stored row as it is after the map pass.
#[derive(Clone)]
pub struct Row {
    pub folder: bool,
    pub parent: String,
    pub name: String,
    pub present: bool,
    pub state: Option<String>,
    pub size: Option<u64>,
    pub mtime: Option<String>,
    /// Whether the backend has had the bytes of the file.
    pub sent: bool,
}

pub fn has_reading(state: Option<&str>) -> bool {
    matches!(state, Some("current" | "drifted"))
}

/// Whether the backend may hold a reading of the file, which `home_forget` then
/// lists. A read that failed leaves one, and its row says `mapped` like that of a
/// file that was only sent. So this can be more than the backend lists, and never
/// less, which is the side that the run can hold to.
fn may_have_reading(row: &Row) -> bool {
    has_reading(row.state.as_deref()) || (row.state.as_deref() == Some("mapped") && row.sent)
}

/// The rows after these ops.
pub fn applied(stored: &Stored, ops: &[Value]) -> HashMap<String, Row> {
    let mut rows: HashMap<String, Row> = stored
        .rows
        .iter()
        .map(|row| {
            let held = Row {
                folder: row.kind == RowKind::Folder,
                parent: row.parent.clone(),
                name: row.name.clone(),
                present: row.present,
                state: row.state.clone(),
                size: row.size,
                mtime: row.mtime.clone(),
                sent: row.content_hash.is_some(),
            };
            (row.key.clone(), held)
        })
        .collect();
    let text = |value: &Value| value.as_str().map(str::to_owned);
    for op in ops {
        let Some(key) = op["key"].as_str() else {
            continue;
        };
        if op["op"] == "add" {
            let folder = op["node"]["kind"] == "folder";
            let row = Row {
                folder,
                parent: text(&op["parent"]).unwrap_or_default(),
                name: text(&op["name"]).unwrap_or_default(),
                present: true,
                state: (!folder).then(|| "mapped".to_owned()),
                size: op["node"]["size"].as_u64(),
                mtime: text(&op["node"]["mtime"]),
                sent: false,
            };
            rows.insert(key.to_owned(), row);
            continue;
        }
        let Some(row) = rows.get_mut(key) else {
            continue;
        };
        match op["op"].as_str() {
            // With a reason the text goes too.
            Some("gone") => {
                row.present = false;
                if op.get("reason").is_some() {
                    row.state = Some("mapped".to_owned());
                }
            }
            Some("back") => row.present = true,
            _ => {}
        }
        if let Some(parent) = text(&op["parent"]) {
            row.parent = parent;
        }
        if let Some(name) = text(&op["name"]) {
            row.name = name;
        }
    }
    rows
}

/// The keys of the folders above a row, the nearest first.
pub fn above<'a>(rows: &'a HashMap<String, Row>, key: &str) -> Vec<&'a str> {
    let mut above = Vec::new();
    let mut at = rows.get(key);
    while let Some(row) = at {
        // A map with a ring in it is not walked for ever.
        if row.parent == ROOT_KEY || above.len() > rows.len() {
            break;
        }
        above.push(row.parent.as_str());
        at = rows.get(&row.parent);
    }
    above
}

/// The place of each present row, with its key.
pub fn places(rows: &HashMap<String, Row>) -> BTreeMap<String, &str> {
    let present = rows.iter().filter(|(_, row)| row.present);
    present
        .map(|(key, row)| {
            let mut names = vec![row.name.as_str()];
            names.extend(above(rows, key).iter().map(|key| {
                let row = rows.get(*key);
                row.map_or("", |row| row.name.as_str())
            }));
            names.reverse();
            (names.join("/"), key.as_str())
        })
        .collect()
}

/// The place of each entry of the walk, the walked folder itself as `""`.
fn walk_places(walk: &Walk) -> Vec<String> {
    let mut places: Vec<String> = Vec::with_capacity(walk.entries.len());
    for entry in &walk.entries {
        let place = entry
            .parent
            .map_or_else(String::new, |parent| join(&places[parent], &entry.name));
        places.push(place);
    }
    places
}

/// The folders of the map that are marked, by place, with their keys.
pub fn marked_folders(
    rows: &HashMap<String, Row>,
    settings: &Settings,
) -> BTreeMap<String, String> {
    places(rows)
        .into_iter()
        .filter(|(place, key)| rows[*key].folder && settings.place(place) == Place::On)
        .map(|(place, key)| (place, key.to_owned()))
        .collect()
}

/// The stored choices. A list that was cut would make the run take choices off
/// that it does not know of.
pub async fn read_choices<B: MapBackend>(backend: &B) -> anyhow::Result<(Choices, Value)> {
    let reply = backend.choose(json!({})).await.context("home_choose")?;
    let stated: Vec<Stated> = serde_json::from_value(reply["choices"].clone())
        .ok()
        .context("the answer of home_choose has another shape than this program reads")?;
    anyhow::ensure!(
        reply["more"] != json!(true),
        "the endpoint cut the list of choices, so this page cannot set them. Use `hades-viewer \
         map choose`"
    );
    Ok((Choices::new(stated), reply["choices"].clone()))
}

/// Whether a file of this name and size can be read at all.
pub fn taken(name: &str, size: u64, max_file: u64) -> bool {
    /// As `home.put` has them: the extractor refuses them.
    const NEVER: &[&str] = &[
        "aac", "avi", "flac", "m4a", "mkv", "mov", "mp3", "mp4", "ogg", "wav", "webm",
    ];
    let extension = name
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase());
    size <= max_file && !extension.is_some_and(|ext| NEVER.contains(&ext.as_str()))
}

/// The endpoint for one plan: no call is made for one that nobody waits for.
struct Wanted<'a, B> {
    backend: &'a B,
    stop: &'a dyn Fn() -> bool,
}

impl<B: MapBackend> Wanted<'_, B> {
    fn open(&self) -> Result<(), ToolError> {
        match (self.stop)() {
            false => Ok(()),
            true => Err(ToolError {
                code: "PLAN_STOPPED".into(),
                message: "the plan was stopped".into(),
            }),
        }
    }
}

impl<B: MapBackend> MapBackend for Wanted<'_, B> {
    async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.list(arguments).await
    }

    async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.apply(arguments).await
    }

    async fn choose(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.choose(arguments).await
    }

    async fn chosen(&self, cursor: Option<String>) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.chosen(cursor).await
    }

    async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.put(arguments).await
    }

    async fn ingest(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.ingest(arguments).await
    }

    async fn job(&self, job_id: &str) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.job(job_id).await
    }

    async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.forget(arguments).await
    }
}

/// What a run with these marks would do. Nothing is written.
pub async fn compute<B: MapBackend>(
    folders: &Folders<B>,
    marks: &Marks,
    from: &str,
    stop: &dyn Fn() -> bool,
) -> Result<Computed, Refused> {
    let home = folders.home.as_path();
    let old = marks::read_file(home)?;
    let saved = folders.settings()?;
    folders.check_marks(marks, &saved)?;
    let backend = &Wanted {
        backend: folders.backend.as_ref(),
        stop,
    };
    let (choices, stated) = read_choices(backend).await?;
    let keys = Keys::of(home)?;
    let private = folders.private(&saved)?;
    let given = folders.saved(&saved, &keys, &private);
    // A page that loaded before something was saved would write the old back.
    if given.id(&choices) != from {
        return Err(Refused::marks_old());
    }
    let stored = read_whole_map(backend).await?;
    let (mapped, not_mapped) = folders.lists(marks, &given, &stored);

    let text = std::str::from_utf8(old.as_deref().unwrap_or_default());
    let text = text.ok().context("the settings file is not UTF-8 text")?;
    // A file that says this already stays as the person wrote it.
    let unchanged = saved.mapped.as_ref() == Some(&mapped) && saved.not_mapped == not_mapped;
    // Without `mapped` the page knows that its first Ingest writes it.
    let listed = saved.mapped.is_some();
    let (new, settings) = if unchanged {
        (text.to_owned(), saved)
    } else {
        marks::with_lists(text, &marks::settings_file(home), &mapped, &not_mapped)?
    };
    let doubt = settings
        .not_mapped_in_doubt(home)
        .context("a folder that is not mapped cannot be looked at")?;
    if !doubt.is_empty() {
        return Err(Refused::mark_missing());
    }
    let walk = walk_until(home, &settings, folders.git, stop)?;

    let mut hashes = HashMap::new();
    let mut compared =
        diff(&walk, &settings, &stored, &hashes, &mut new_key).map_err(anyhow::Error::from)?;
    let candidates = hash_candidates(&walk, &compared, &stored);
    let hashed = hash_all(
        &walk,
        &candidates,
        &mut hashes,
        &mut Hashed::default(),
        stop,
    )?;
    // Half of the hashes would say that a moved file is a new one.
    if stop() {
        return Err(Refused::stopped());
    }
    if hashed {
        compared =
            diff(&walk, &settings, &stored, &hashes, &mut new_key).map_err(anyhow::Error::from)?;
    }
    let (mut plan, reviewed) = count(
        backend, marks, &settings, &walk, &stored, &compared, &choices,
    )
    .await?;
    plan.save = listed && new != text;

    let before = applied(&stored, &[]);
    let mut gone: Vec<&str> = compared
        .ops
        .iter()
        .filter(|op| op["op"] == "gone")
        .filter_map(|op| op["key"].as_str())
        .collect();
    gone.sort_unstable();
    if plan.map.take_off == 0 && would_stop(&walk, &compared, &stored) {
        // The question is the acceptance of a large removal, and it counts folders.
        let from: HashSet<&str> = gone
            .iter()
            .filter_map(|key| before.get(*key))
            .map(|row| row.parent.as_str())
            .collect();
        plan.map.take_off = from.len() as u64;
        plan.notes.push(
            "Much of the map goes with this run, although no folder does: many files are gone."
                .into(),
        );
    }

    let removal = Removal {
        gone: gone.len() as u64,
        read: compared.taken_back,
    };
    // What the line "To do" stood on. The sizes are left out: a file that grows
    // all the time would make every plan old. The keys of new rows are drawn anew
    // each time, so the walk is told by its places.
    let said = json!([
        stored.revision,
        stated,
        walk_places(&walk),
        gone,
        [plan.map.add, plan.map.take_off, plan.embed.files],
        [plan.map.files, plan.map.files_off, plan.map.other],
        [plan.remove.unmapped, plan.remove.not_embedded],
        [
            plan.remove.gone,
            plan.remove.linked,
            plan.remove.gone_linked
        ],
        plan.way,
    ]);
    let mut print = Sha256::new();
    print.update(old.as_deref().unwrap_or_default());
    print.update([0]);
    print.update(said.to_string());
    plan.plan = new_key();
    Ok(Computed {
        reviewed,
        plan,
        marks: marks.clone(),
        print: print.finalize().into(),
        old,
        text: new,
        removal,
        ops: compared.ops.len() as u64,
    })
}

async fn count<B: MapBackend>(
    backend: &B,
    marks: &Marks,
    settings: &Settings,
    walk: &Walk,
    stored: &Stored,
    compared: &diff::Plan,
    choices: &Choices,
) -> Result<(Plan, HashSet<String>), Refused> {
    let settings = &*settings.with_marked(&walk.marked);
    let mut plan = Plan {
        notes: report::notices(walk),
        ..Plan::default()
    };
    let before = applied(stored, &[]);
    let after = applied(stored, &compared.ops);
    for op in &compared.ops {
        let Some(key) = op["key"].as_str() else {
            continue;
        };
        let folder = |rows: &HashMap<String, Row>| rows.get(key).is_some_and(|row| row.folder);
        let present = before.get(key).is_some_and(|row| row.present);
        let count = match op["op"].as_str() {
            Some("add" | "back") if folder(&after) => &mut plan.map.add,
            Some("add" | "back") => &mut plan.map.files,
            Some("gone") if present && folder(&before) => &mut plan.map.take_off,
            // With a reason the settings take it off, and not the disk.
            Some("gone") if present && op.get("reason").is_none() => &mut plan.map.files_off,
            _ => &mut plan.map.other,
        };
        *count += 1;
    }
    plan.remove.unmapped = compared.taken_back;

    let apart: HashSet<String> = walk.marked.apart.iter().cloned().collect();
    let marked = marked_folders(&after, settings);
    let then = choices.after(&marks::changes(choices, &marked, marks, &apart));
    if then.count() > MAX_CHOICES {
        return Err(Refused::too_many_choices(then.count(), MAX_CHOICES));
    }
    let covered = |key: &str, row: &Row| then.covers(key, &row.name, above(&after, key));
    // Covered until now: only such a file can have a reading that `home_forget`
    // does not list yet. One that was removed before is not counted again.
    let was_covered = |key: &str| {
        before.get(key).is_some_and(|row| {
            may_have_reading(row) && choices.covers(key, &row.name, above(&before, key))
        })
    };

    // Of what is read and gone, or read and not chosen now, the backend says which
    // has a link.
    let mut forgotten = Forgotten::default();
    let dry = forget::Asked {
        yes: false,
        with_links: false,
        not_chosen: true,
    };
    forget::forget(backend, dry, &mut forgotten).await?;
    let mut linked: HashSet<&str> = HashSet::new();
    let mut gone: HashSet<&str> = HashSet::new();
    // What is listed as not chosen now, and stays so.
    let mut unchosen: HashSet<&str> = HashSet::new();
    for reading in &forgotten.readings {
        let key = reading.file.as_str();
        let row = after.get(key);
        if row.is_some_and(|row| row.present && covered(key, row)) {
            continue;
        }
        if reading.links.values().any(|links| *links > 0) {
            linked.insert(key);
            plan.remove.gone_linked += u64::from(reading.why == "gone");
            if plan.linked.len() < MAX_LINKED {
                let place = reading.place.as_ref().unwrap_or(&reading.name);
                plan.linked.push(place.clone());
            }
        } else if reading.why == "gone" {
            gone.insert(key);
        } else if row.is_some_and(|row| row.present) {
            unchosen.insert(key);
        }
    }
    // Files that this run finds gone: their text stays until the person says. One that
    // the backend lists already counts too, whatever covers it: its read may have
    // failed, and `home_forget` then takes it with the gone ones.
    let listed: HashSet<&str> = forgotten
        .readings
        .iter()
        .map(|reading| reading.file.as_str())
        .collect();
    for op in &compared.ops {
        let Some(key) = op["key"].as_str() else {
            continue;
        };
        let read = before.get(key).is_some_and(|row| {
            !row.folder
                && row.present
                && (has_reading(row.state.as_deref()) || was_covered(key) || listed.contains(key))
        });
        if op["op"] == "gone" && op.get("reason").is_none() && read && !linked.contains(key) {
            gone.insert(key);
        }
    }
    plan.remove.gone = gone.len() as u64;
    plan.remove.linked = linked.len() as u64;
    for (key, row) in &after {
        let key = key.as_str();
        if !row.folder
            && row.present
            && !covered(key, row)
            && !linked.contains(key)
            && (has_reading(row.state.as_deref()) || was_covered(key))
        {
            unchosen.insert(key);
        }
    }
    plan.remove.not_embedded = unchosen.len() as u64;
    // The files behind the numbers of the question, which alone may lose a reading.
    let reviewed = [&gone, &unchosen, &linked]
        .into_iter()
        .flatten()
        .map(|key| (*key).to_owned())
        .collect();

    let (never, max_file) = never_taken(backend).await?;
    let rows = places(&after);
    for (entry, place) in walk.entries.iter().zip(&walk_places(walk)) {
        match entry.kind {
            Kind::Folder { .. } => {
                if !place.is_empty() && settings.place(place) == Place::Way {
                    plan.way.push(place.clone());
                }
            }
            Kind::File {
                size,
                ref mtime,
                link,
            } => {
                let Some(key) = rows.get(place).copied() else {
                    continue;
                };
                let row = &after[key];
                let current = row.state.as_deref() == Some("current")
                    && row.size == Some(size)
                    && row.mtime.as_ref() == Some(mtime);
                if !link
                    && !current
                    && covered(key, row)
                    && !never.contains(key)
                    && taken(&entry.name, size, max_file)
                {
                    plan.embed.files += 1;
                    plan.embed.bytes += size;
                }
            }
        }
    }
    plan.way.sort();
    Ok((plan, reviewed))
}

//! What a save holds of its workspace, which entry becomes which edge of its
//! node, and the rows a save writes (g12).
//!
//! `read_save_layout` and `Tx::fill` read the database. Nothing else here does.
//! The commit reads the entries and the targets inside its transaction and
//! hands them in, so what a save writes is decided from rows of one moment.

// The commit of a save uses the rest of this module, in a later change of g12.
// `expect` fails the build once it does, so this line cannot outlive that.
#![cfg_attr(not(test), expect(dead_code))]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Serialize;
use serde_json::{Value, json};

use super::draft::{Draft, Held, HeldEntry, HeldNote, WorkspaceDraft};
use super::model::{ENTRIES, SAVED_EDGES, SAVED_GRAPH, SAVED_NODES, SAVED_VECTORS, invalid};
use super::store::{
    ENTRY_BATCH, Tx, Workspace, bounded, db_error, in_order, json_error, number, rows_missing, text,
};
use crate::db::collections::CollectionProfile;
use crate::db::{ArangoPool, crud};
use crate::dispatch::{HandlerError, db_graph_list, kg_edge_row, kg_node_row};

/// The most one save may write: the row of each live entry but the pins, as
/// JSON, plus `SAVE_EDGE_BYTES`, summed. A commit is one transaction, and ArangoDB bounds
/// the changes one transaction may hold (g12).
pub(super) const MAX_SAVE_BYTES: usize = 16 * 1024 * 1024;
/// The most an edge holds beside its entry rows: the ends, the hash, the stamp.
pub(super) const SAVE_EDGE_BYTES: usize = 2_048;
/// The notes on the workspace, as JSON. Also the notes on any one entry.
pub(super) const MAX_SAVE_NOTES_BYTES: usize = 64 * 1024;
/// The whole filled draft, as JSON.
pub(super) const MAX_HELD_BYTES: usize = 160 * 1024;
/// Entries named one by one in `not_linked`. `not_linked_count` counts them all.
pub(super) const MAX_NOT_LINKED: usize = 100;

const NO_ROW: &str = "this database no longer holds the row";
const OWN_NODE: &str = "the row is the node of this workspace";
const NOTE_ON_NEITHER: &str =
    "a save holds notes on the workspace and on its items, and this note is on neither";
const HOST_NOT_LINKED: &str = "the entry this note is on is not linked";

/// What an edge may end at, read from the graph, and the collections whose rows
/// stand for their file.
#[derive(Debug, Clone, Default)]
pub(super) struct SaveLayout {
    pub ends: BTreeSet<String>,
    pub parents: Vec<Parent>,
}

/// A collection of parts. An entry on a part links to the file it is part of.
#[derive(Debug, Clone)]
pub(super) struct Parent {
    pub collection: String,
    /// The field of a part that holds its file's key.
    pub foreign_key: String,
    /// The collection of the files.
    pub metadata: String,
    /// The field of the edge that names the part: `passage` or `figure`.
    pub names: &'static str,
}

/// What the commit reads of a listed entry before it writes.
#[derive(Debug)]
pub(super) struct EntryHead {
    pub id: String,
    pub kind: String,
    pub revision: u64,
    pub removed: bool,
    /// The entry a note is on.
    pub on: Option<String>,
    pub target: Option<String>,
}

/// An entry that gets an edge of its own, with the ids of its notes, oldest
/// first.
#[derive(Debug)]
pub(super) struct Host {
    pub entry: String,
    pub target: String,
    pub notes: Vec<String>,
}

/// A listed entry that the save does not hold, and why.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct NotLinked {
    pub entry: String,
    pub target: Option<String>,
    pub reason: String,
}

#[derive(Debug)]
pub(super) struct SavePlan {
    pub hosts: Vec<Host>,
    pub not_linked: Vec<NotLinked>,
}

/// A target or parent row that exists, by `collection/key`.
#[derive(Debug)]
pub(super) struct TargetRow {
    /// The key of the file this row is part of.
    pub parent: Option<String>,
    pub content_hash: Option<String>,
}

/// One edge to write.
#[derive(Debug)]
pub(super) struct Link {
    pub host: Host,
    pub to: String,
    /// The part the entry points at, when the edge ends at its file: the edge's
    /// field, then the part's id.
    pub via: Option<(&'static str, String)>,
    pub content_hash: Option<String>,
}

// ---------------------------------------------------------------------------
// The layer
// ---------------------------------------------------------------------------

/// The layer as this database has it, or the refusal that names what is
/// missing or of the wrong type. HADES makes none of it: the layer is data that
/// an operator applies (g12).
pub(super) async fn read_save_layout(pool: &ArangoPool) -> Result<SaveLayout, HandlerError> {
    let refused = |why: String| {
        HandlerError::Conflict(format!(
            "database '{}' takes no saved workspace: {why}",
            pool.database()
        ))
    };
    let missing = |what: String| {
        refused(format!(
            "{what} is missing. config/schemas/home.yaml declares it, and an operator applies that file on the backend host"
        ))
    };
    let pool = &bounded(pool)?;
    let held = crud::list_collections(pool, true).await.map_err(db_error)?;
    for (name, number, kind) in [
        (SAVED_NODES, 2, "a document collection"),
        (SAVED_VECTORS, 2, "a document collection"),
        (SAVED_EDGES, 3, "an edge collection"),
    ] {
        let found = held
            .iter()
            .find(|c| c.name == name)
            .ok_or_else(|| missing(format!("collection '{name}'")))?;
        // Not "missing": applying the file passes over a collection that exists,
        // whatever its type.
        if found.collection_type != number {
            return Err(refused(format!(
                "collection '{name}' is not {kind}, and config/schemas/home.yaml declares it as one"
            )));
        }
    }
    let listed = db_graph_list(pool).await?;
    // `db_graph_list` has passed the shape of every definition.
    let list = |value: &Value| value.as_array().cloned().unwrap_or_default();
    let definition = list(&listed["graphs"])
        .into_iter()
        .filter(|graph| graph["name"] == SAVED_GRAPH)
        .flat_map(|graph| list(&graph["edge_definitions"]))
        .find(|definition| {
            definition["collection"] == SAVED_EDGES
                && list(&definition["from"])
                    .iter()
                    .any(|from| from == SAVED_NODES)
        })
        .ok_or_else(|| {
            missing(format!(
                "graph '{SAVED_GRAPH}' with edges from '{SAVED_NODES}' in '{SAVED_EDGES}'"
            ))
        })?;
    let ends = list(&definition["to"])
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let existing = held.into_iter().map(|c| c.name).collect();
    Ok(save_layout(ends, &existing))
}

/// `existing` are the database's collections. One that is missing is left out,
/// because a transaction cannot declare it. A part whose file collection is
/// missing goes too: it has nothing to end at.
pub(super) fn save_layout(mut ends: BTreeSet<String>, existing: &BTreeSet<String>) -> SaveLayout {
    ends.retain(|end| existing.contains(end));
    let mut parents = Vec::new();
    for (_, profile) in CollectionProfile::all() {
        let parts = [
            (Some(profile.chunks), "passage"),
            (profile.figures, "figure"),
        ];
        for (collection, names) in parts {
            if let Some(collection) = collection
                && existing.contains(collection)
                && existing.contains(profile.metadata)
            {
                parents.push(Parent {
                    collection: collection.into(),
                    foreign_key: profile.foreign_key.into(),
                    metadata: profile.metadata.into(),
                    names,
                });
            }
        }
    }
    SaveLayout { ends, parents }
}

// ---------------------------------------------------------------------------
// The draft
// ---------------------------------------------------------------------------

impl Tx {
    /// Fill in a save from the workspace as it is under the lock, and hold it
    /// to the bounds. It only reads.
    pub(super) async fn fill(
        &self,
        workspace: &Workspace,
        draft: WorkspaceDraft,
    ) -> Result<WorkspaceDraft, HandlerError> {
        check_sequence(workspace, draft.sequence)?;
        let keys = self
            .aql(
                "FOR e IN @@entries FILTER e.workspace == @workspace AND e.removed == false \
                 AND e.kind != \"pin\" SORT e.seq ASC RETURN e._key",
                json!({"@entries": ENTRIES, "workspace": workspace.key}),
            )
            .await?;
        let mut filling = Filling::new(&workspace.key);
        for batch in keys.chunks(ENTRY_BATCH) {
            let rows = self
                .aql(
                    "FOR e IN @@entries FILTER e._key IN @keys RETURN UNSET(e, \"_id\", \"_rev\")",
                    json!({"@entries": ENTRIES, "keys": batch}),
                )
                .await?;
            let rows = in_order(rows, "_key", batch)
                .ok_or_else(|| rows_missing(&format!("workspace '{}'", workspace.key)))?;
            for row in rows {
                filling.take(row)?;
            }
        }
        filling.draft(workspace)
    }
}

/// Refuse a save of a workspace that its proposer has not read as it is.
fn check_sequence(workspace: &Workspace, named: u64) -> Result<(), HandlerError> {
    let (id, held, content) = (&workspace.key, workspace.event_seq, workspace.content_seq());
    if named > held {
        return Err(invalid(
            "draft.sequence",
            format!("workspace '{id}' is at event {held}, and the draft names event {named}"),
        ));
    }
    if content > named {
        return Err(HandlerError::Conflict(format!(
            "workspace '{id}' changed at event {content}, after event {named} that the draft names"
        )));
    }
    Ok(())
}

/// A save as its entries come in, in order of number. Each is held to the
/// bounds as it is taken, so a workspace past one is not read to its end.
struct Filling<'a> {
    workspace: &'a str,
    /// The rows so far, each with room for its edge.
    bytes: usize,
    /// The notes on the workspace, and their size.
    notes: Vec<HeldNote>,
    notes_bytes: usize,
    entries: Vec<HeldEntry>,
    /// The size of the notes on each entry that gets an edge.
    hosts: HashMap<String, usize>,
}

impl<'a> Filling<'a> {
    fn new(workspace: &'a str) -> Self {
        Self {
            workspace,
            bytes: 0,
            notes: Vec::new(),
            notes_bytes: EMPTY_LIST,
            entries: Vec::new(),
            hosts: HashMap::new(),
        }
    }

    /// Take the next entry's stored row.
    fn take(&mut self, row: Value) -> Result<(), HandlerError> {
        self.bytes += json_len(&row)? + SAVE_EDGE_BYTES;
        if self.bytes > MAX_SAVE_BYTES {
            return Err(HandlerError::Conflict(format!(
                "a save of workspace '{}' passes {MAX_SAVE_BYTES} bytes, counted as each entry's stored row and {SAVE_EDGE_BYTES} bytes for its edge",
                self.workspace
            )));
        }
        let id = text(&row, "_key")?;
        let entry = HeldEntry(number(&row, "seq")?, number(&row, "revision")?);
        let (on, target) = (row["on"].as_str(), row["target"].as_str());
        match place(id, text(&row, "kind")?, on, target)? {
            Place::Host(_) => {
                self.hosts.insert(id.into(), EMPTY_LIST);
            }
            Place::Note(None) => {
                let note = held_note(id, &row)?;
                if add_note(&mut self.notes_bytes, &note)? > MAX_SAVE_NOTES_BYTES {
                    return Err(HandlerError::Conflict(format!(
                        "the notes on workspace '{}' pass {MAX_SAVE_NOTES_BYTES} bytes as JSON, the most one save holds",
                        self.workspace
                    )));
                }
                self.notes.push(note);
                return Ok(());
            }
            // A note is always newer than the entry it is on, so its host is
            // here by now. One on a pin or on another note goes on no edge, and
            // the bound is that of an edge.
            Place::Note(Some(on)) => {
                if let Some(bytes) = self.hosts.get_mut(on)
                    && add_note(bytes, &held_note(id, &row)?)? > MAX_SAVE_NOTES_BYTES
                {
                    return Err(HandlerError::Conflict(format!(
                        "the notes on entry '{on}' pass {MAX_SAVE_NOTES_BYTES} bytes as JSON, the most one save holds on one entry"
                    )));
                }
            }
        }
        self.entries.push(entry);
        Ok(())
    }

    /// The filled draft, once every entry is in.
    fn draft(self, workspace: &Workspace) -> Result<WorkspaceDraft, HandlerError> {
        let draft = WorkspaceDraft {
            sequence: workspace.content_seq(),
            held: Some(Held {
                name: workspace.name.clone(),
                purpose: workspace.purpose.clone(),
                notes: self.notes,
                entries: self.entries,
            }),
        };
        // Measured as the proposal's row holds it, with its kind.
        let n = json_len(&Draft::Workspace(draft.clone()))?;
        if n > MAX_HELD_BYTES {
            return Err(HandlerError::Conflict(format!(
                "the draft of a save of workspace '{}' holds {n} bytes, and a proposal holds at most {MAX_HELD_BYTES}",
                self.workspace
            )));
        }
        Ok(draft)
    }
}

/// An empty JSON list, less the comma that its first element does without.
const EMPTY_LIST: usize = 1;

/// Count `note` into `bytes`, the size of a list of notes as JSON, and return
/// the new size.
fn add_note(bytes: &mut usize, note: &HeldNote) -> Result<usize, HandlerError> {
    *bytes += json_len(note)? + 1;
    Ok(*bytes)
}

fn held_note(id: &str, row: &Value) -> Result<HeldNote, HandlerError> {
    Ok(HeldNote {
        entry: id.into(),
        text: text(row, "text")?.into(),
        added_by: serde_json::from_value(row["added_by"].clone()).map_err(json_error)?,
        added_at: text(row, "added_at")?.into(),
    })
}

fn json_len(value: &impl Serialize) -> Result<usize, HandlerError> {
    Ok(serde_json::to_vec(value).map_err(json_error)?.len())
}

/// Where a live entry of a save goes.
enum Place<'a> {
    /// A note, with the entry it is on. `None` is on the workspace itself.
    Note(Option<&'a str>),
    /// An edge of its own, for this target.
    Host(&'a str),
}

/// Only a pin and a note are named here. Whatever else points at a row is a
/// host, so a kind added later is saved with no change. The propose asks this
/// too, so that an entry with no place is not first refused at the commit, after
/// the person has read the save (g12).
fn place<'a>(
    id: &str,
    kind: &str,
    on: Option<&'a str>,
    target: Option<&'a str>,
) -> Result<Place<'a>, HandlerError> {
    match kind {
        "pin" => Err(unusable(id, "kind")),
        "note" => Ok(Place::Note(on)),
        _ => target
            .map(Place::Host)
            .ok_or_else(|| unusable(id, "target")),
    }
}

// ---------------------------------------------------------------------------
// The plan and the rows
// ---------------------------------------------------------------------------

/// Compare the draft with the entries as they are, and pair notes with hosts.
///
/// An entry that changed stops the save, because the person would commit words
/// that nobody reviewed. One that was removed is left out and named (g12).
pub(super) fn plan_save(
    proposal: &str,
    revision: u64,
    workspace: &str,
    held: &Held,
    heads: Vec<EntryHead>,
) -> Result<SavePlan, HandlerError> {
    let mut heads: HashMap<String, EntryHead> = heads
        .into_iter()
        .map(|head| (head.id.clone(), head))
        .collect();
    let mut listed = held.entries.clone();
    listed.sort_unstable_by_key(|entry| entry.0);

    let mut hosts: Vec<Host> = Vec::new();
    let mut host_at: HashMap<String, usize> = HashMap::new();
    let mut notes = Vec::new();
    // The removed entries that a note could have been held with. One whose row
    // is gone is among them: what it was can no longer be told.
    let mut removed_hosts = BTreeSet::new();
    let mut not_linked = Vec::new();
    for entry in listed {
        let id = format!("{workspace}-{}", entry.0);
        let head = heads.remove(&id);
        // Removal is judged first, because it moves the revision too.
        let Some(head) = head.as_ref().filter(|head| !head.removed) else {
            if head.as_ref().is_none_or(|head| head.kind != "note") {
                removed_hosts.insert(id.clone());
            }
            not_linked.push(NotLinked {
                entry: id,
                target: head.and_then(|head| head.target),
                reason: format!("the entry was removed after revision {revision} was recorded"),
            });
            continue;
        };
        if head.revision != entry.1 {
            return Err(HandlerError::Conflict(format!(
                "proposal '{proposal}' lists entry '{id}', which changed after revision {revision} was recorded"
            )));
        }
        match place(&id, &head.kind, head.on.as_deref(), head.target.as_deref())? {
            // The draft holds a note on the workspace whole, and lists none.
            Place::Note(None) => return Err(unusable(&id, "on")),
            Place::Note(Some(on)) => notes.push((id, on.to_owned())),
            Place::Host(target) => {
                host_at.insert(id.clone(), hosts.len());
                hosts.push(Host {
                    entry: id,
                    target: target.to_owned(),
                    notes: Vec::new(),
                });
            }
        }
    }
    for (id, on) in notes {
        if let Some(at) = host_at.get(&on) {
            hosts[*at].notes.push(id);
            continue;
        }
        let reason = if removed_hosts.contains(&on) {
            HOST_NOT_LINKED
        } else {
            NOTE_ON_NEITHER
        };
        not_linked.push(NotLinked {
            entry: id,
            target: None,
            reason: reason.into(),
        });
    }
    by_number(&mut not_linked);
    Ok(SavePlan { hosts, not_linked })
}

/// Move each host whose end is not there from `plan` to `not_linked`, and its
/// notes with it.
pub(super) fn link(
    layout: &SaveLayout,
    workspace: &str,
    plan: SavePlan,
    rows: &BTreeMap<String, TargetRow>,
) -> (Vec<Link>, Vec<NotLinked>) {
    let own = node_id(workspace);
    let SavePlan {
        hosts,
        mut not_linked,
    } = plan;
    let mut links = Vec::with_capacity(hosts.len());
    for host in hosts {
        // Judged before the row is looked for: this commit writes that node, so
        // whether it is there yet does not matter.
        let end = if host.target == own {
            Err(OWN_NODE.into())
        } else {
            end_of(layout, &host.target, rows)
        };
        match end {
            Ok(End { to, via }) => links.push(Link {
                content_hash: file_hash(&to, rows),
                host,
                to,
                via,
            }),
            Err(reason) => {
                not_linked.extend(host.notes.into_iter().map(|entry| NotLinked {
                    entry,
                    target: None,
                    reason: HOST_NOT_LINKED.into(),
                }));
                not_linked.push(NotLinked {
                    entry: host.entry,
                    target: Some(host.target),
                    reason,
                });
            }
        }
    }
    by_number(&mut not_linked);
    (links, not_linked)
}

/// The node of a saved workspace. `members` counts its edges.
pub(super) fn node_row(
    workspace: &str,
    held: &Held,
    members: u64,
    not_linked: &[NotLinked],
    first_saved_at: &str,
    saved_at: &str,
    stamp: Value,
) -> Result<Value, HandlerError> {
    let named = &not_linked[..not_linked.len().min(MAX_NOT_LINKED)];
    let data = json!({
        "name": held.name,
        "purpose": held.purpose,
        "notes": held.notes,
        "member_count": members,
        "not_linked": named,
        "not_linked_count": not_linked.len(),
        "first_saved_at": first_saved_at,
        "saved_at": saved_at,
    });
    kg_node_row(workspace, &data, stamp)
}

/// The edge of one entry. `copy` is the entry's row without its bookkeeping.
/// `notes` are its notes, oldest first.
///
/// The fields that belong to the entry's kind stay together under `item`. A
/// highlight has a `content_hash` of its own, and at the top it would be taken
/// for the one of the save (g12).
pub(super) fn edge_row(
    workspace: &str,
    link: &Link,
    copy: Value,
    notes: &[HeldNote],
    stamp: Value,
) -> Result<Value, HandlerError> {
    let entry = &link.host.entry;
    let mut item = match copy {
        Value::Object(fields) => fields,
        _ => return Err(unusable(entry, "kind")),
    };
    item.remove("entry");
    let mut take = |field| item.remove(field).ok_or_else(|| unusable(entry, field));
    let mut data = json!({
        "entry": entry,
        "kind": take("kind")?,
        "added_by": take("added_by")?,
        "added_at": take("added_at")?,
        "notes": notes,
    });
    data["item"] = Value::Object(item);
    if let Some(hash) = &link.content_hash {
        data["content_hash"] = json!(hash);
    }
    if let Some((names, part)) = &link.via {
        data[*names] = json!(part);
    }
    kg_edge_row(entry, &node_id(workspace), &link.to, &data, stamp)
}

struct End {
    to: String,
    via: Option<(&'static str, String)>,
}

/// Where an edge for `target` ends, or the reason that it ends nowhere.
fn end_of(
    layout: &SaveLayout,
    target: &str,
    rows: &BTreeMap<String, TargetRow>,
) -> Result<End, String> {
    let collection = collection_of(target);
    if layout.ends.contains(collection) {
        if !rows.contains_key(target) {
            return Err(NO_ROW.into());
        }
        return Ok(End {
            to: target.into(),
            via: None,
        });
    }
    // The graph decides here too: a part of a file that is no end has none.
    let part = layout
        .parents
        .iter()
        .find(|parent| parent.collection == collection && layout.ends.contains(&parent.metadata))
        .ok_or_else(|| {
            format!("collection '{collection}' is not an end of graph '{SAVED_GRAPH}'")
        })?;
    rows.get(target)
        .and_then(|row| row.parent.as_ref())
        .map(|key| format!("{}/{key}", part.metadata))
        .filter(|file| rows.contains_key(file))
        .map(|to| End {
            to,
            via: Some((part.names, target.into())),
        })
        .ok_or_else(|| NO_ROW.into())
}

/// The hash an ingest keeps of the file at `to`. A row of any other collection
/// may hold a `content_hash` that means something else, so it is not taken.
fn file_hash(to: &str, rows: &BTreeMap<String, TargetRow>) -> Option<String> {
    CollectionProfile::find_by_metadata(collection_of(to))?;
    rows.get(to)?.content_hash.clone()
}

fn collection_of(id: &str) -> &str {
    id.split_once('/').map_or(id, |(collection, _)| collection)
}

fn node_id(workspace: &str) -> String {
    format!("{SAVED_NODES}/{workspace}")
}

/// By entry number. As text, entry 10 would come before entry 2.
fn by_number(not_linked: &mut [NotLinked]) {
    not_linked.sort_by_key(|left| {
        let number = left.entry.rsplit_once('-').map(|(_, number)| number);
        number.and_then(|number| number.parse::<u64>().ok())
    });
}

/// A listed entry that this build has no place for. It stops the save, because
/// leaving it out without a word would lose it (g12).
fn unusable(entry: &str, field: &str) -> HandlerError {
    HandlerError::ServiceError(format!(
        "entry '{entry}' has no usable '{field}' for a save"
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::workspace::mocks::workspace_row;
    use crate::workspace::{
        Caller, CallerRole, HeldEntry, MAX_LABEL_BYTES, MAX_LIVE_ENTRIES, MAX_TEXT_BYTES,
    };

    const WS: &str = "0123456789abcdef";
    const PROPOSAL: &str = "0123456789abcdef-p1";
    const GONE: &str = "this database no longer holds the row";
    const REMOVED: &str = "the entry was removed after revision 3 was recorded";
    const NO_HOST: &str =
        "a save holds notes on the workspace and on its items, and this note is on neither";
    const HOST_LEFT_OUT: &str = "the entry this note is on is not linked";

    /// The ends of the design. Only the tests hold this list: the code reads
    /// them from the graph.
    const ENDS: [&str; 7] = [
        "documents",
        "codebase_files",
        "codebase_symbols",
        "home_files",
        "home_folders",
        "notes_nodes",
        "saved_workspaces",
    ];

    fn names(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn layout() -> SaveLayout {
        let mut existing = names(&ENDS);
        existing.extend(names(&[
            "chunks",
            "codebase_chunks",
            "figures",
            "embeddings",
        ]));
        save_layout(names(&ENDS), &existing)
    }

    fn id(number: u64) -> String {
        format!("{WS}-{number}")
    }

    fn targets(rows: Value) -> BTreeMap<String, TargetRow> {
        let field = |row: &Value, name: &str| row[name].as_str().map(str::to_owned);
        rows.as_object()
            .unwrap()
            .iter()
            .map(|(id, row)| {
                let row = TargetRow {
                    parent: field(row, "parent"),
                    content_hash: field(row, "content_hash"),
                };
                (id.clone(), row)
            })
            .collect()
    }

    fn head(number: u64, kind: &str, target: Option<&str>, on: Option<u64>) -> EntryHead {
        EntryHead {
            id: id(number),
            kind: kind.into(),
            revision: 1,
            removed: false,
            on: on.map(id),
            target: target.map(str::to_owned),
        }
    }

    fn item(number: u64, target: &str) -> EntryHead {
        head(number, "item", Some(target), None)
    }

    fn note(number: u64, on: u64) -> EntryHead {
        head(number, "note", None, Some(on))
    }

    /// As a removal leaves an entry: one revision on, and marked.
    fn removed(head: EntryHead) -> EntryHead {
        EntryHead {
            revision: 2,
            removed: true,
            ..head
        }
    }

    /// A draft that lists `numbers`, each at revision 1.
    fn held(numbers: &[u64]) -> Held {
        Held {
            name: "Reading list".into(),
            purpose: "p".into(),
            notes: Vec::new(),
            entries: numbers.iter().map(|n| HeldEntry(*n, 1)).collect(),
        }
    }

    fn plan(numbers: &[u64], heads: Vec<EntryHead>) -> Result<SavePlan, HandlerError> {
        plan_save(PROPOSAL, 3, WS, &held(numbers), heads)
    }

    /// One item on each target, numbered from 1.
    fn plan_of(targets: &[&str]) -> SavePlan {
        let numbers: Vec<u64> = (1..=targets.len() as u64).collect();
        let heads = numbers
            .iter()
            .zip(targets)
            .map(|(number, target)| item(*number, target))
            .collect();
        plan(&numbers, heads).unwrap()
    }

    fn left_out(number: u64, target: Option<&str>, reason: &str) -> NotLinked {
        NotLinked {
            entry: id(number),
            target: target.map(str::to_owned),
            reason: reason.into(),
        }
    }

    fn caller(name: &str, role: CallerRole) -> Caller {
        Caller {
            name: name.into(),
            role,
            user: Some("laptop".into()),
        }
    }

    fn held_note(number: u64, text: String) -> HeldNote {
        HeldNote {
            entry: id(number),
            text,
            added_by: caller("reader", CallerRole::Agent),
            added_at: "2026-12-24T00:00:00.000000Z".into(),
        }
    }

    fn json_bytes(value: &impl Serialize) -> usize {
        serde_json::to_vec(value).unwrap().len()
    }

    /// Notes that are `MAX_SAVE_NOTES_BYTES` as JSON, to the byte.
    fn full_notes() -> Vec<HeldNote> {
        let mut notes: Vec<_> = (0..5)
            .map(|i| held_note(1_000_000_000 + i, "n".repeat(MAX_TEXT_BYTES)))
            .collect();
        notes.push(held_note(1_000_000_005, String::new()));
        let room = MAX_SAVE_NOTES_BYTES - json_bytes(&notes);
        assert!(room <= MAX_TEXT_BYTES, "{room}");
        notes[5].text = "n".repeat(room);
        assert_eq!(json_bytes(&notes), 65_536);
        notes
    }

    /// The caller with the longest name a client file takes.
    fn longest() -> Value {
        json!({"name": "c".repeat(32), "role": "operator", "user": "c".repeat(32)})
    }

    /// The longest target an entry can name.
    fn long_target() -> String {
        let target = format!("{}/{}", "c".repeat(256), "k".repeat(254));
        assert_eq!(target.len(), 511);
        target
    }

    /// An entry row as the store holds it, with `fields` over those that every
    /// kind has.
    fn stored(entry: &str, fields: Value) -> Value {
        let number: u64 = entry.rsplit_once('-').unwrap().1.parse().unwrap();
        let mut row = json!({
            "_key": entry, "format": 1, "workspace": WS, "seq": number, "added_by": longest(),
            "label": null, "added_at": "2026-12-24T00:00:00.000000Z", "revision": 1,
            "removed": false, "removed_by": null, "removed_at": null, "changed_by": null,
            "changed_at": null,
        });
        row.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        row
    }

    fn stored_item(number: u64, excerpt: Value) -> Value {
        let fields = json!({"kind": "item", "target": "documents/a", "excerpt": excerpt});
        stored(&id(number), fields)
    }

    fn stored_note(note: &HeldNote, on: Option<u64>) -> Value {
        let fields = json!({
            "kind": "note", "text": note.text, "on": on.map(id), "added_by": note.added_by,
            "added_at": note.added_at,
        });
        stored(&note.entry, fields)
    }

    /// What a save of a workspace with these live entries records.
    fn filled(fields: Value, rows: Vec<Value>) -> Result<WorkspaceDraft, HandlerError> {
        let workspace: Workspace = serde_json::from_value(workspace_row(fields)).unwrap();
        let mut filling = Filling::new(&workspace.key);
        rows.into_iter().try_for_each(|row| filling.take(row))?;
        filling.draft(&workspace)
    }

    #[track_caller]
    fn past(result: Result<WorkspaceDraft, HandlerError>, message: &str) {
        match result {
            Err(HandlerError::Conflict(got)) => assert_eq!(got, message),
            Err(other) => panic!("expected a conflict, got {other:?}"),
            Ok(_) => panic!("a save past a bound was filled in"),
        }
    }

    #[test]
    fn the_notes_of_a_save_are_held_to_their_bound() {
        let mut longer = full_notes();
        longer[5].text.push('n');
        let rows = |notes: &[HeldNote], on: Option<u64>| -> Vec<Value> {
            let mut rows = vec![stored_item(1, Value::Null)];
            rows.extend(notes.iter().map(|note| stored_note(note, on)));
            rows
        };
        let empty = || json!({});

        let held = filled(empty(), rows(&full_notes(), None))
            .unwrap()
            .held
            .unwrap();
        assert_eq!(held.notes, full_notes());
        assert_eq!(held.entries, [HeldEntry(1, 1)]);
        // The fill stops at the note that passes the bound, so the text cannot
        // say how much there is in all.
        let more: Vec<_> = [longer.clone(), full_notes()].concat();
        for notes in [&longer, &more] {
            past(
                filled(empty(), rows(notes, None)),
                &format!(
                    "the notes on workspace '{WS}' pass 65536 bytes as JSON, the most one save holds"
                ),
            );
        }

        let held = filled(empty(), rows(&full_notes(), Some(1)))
            .unwrap()
            .held
            .unwrap();
        assert!(held.notes.is_empty());
        assert_eq!(held.entries.len(), 7);
        for notes in [&longer, &more] {
            past(
                filled(empty(), rows(notes, Some(1))),
                &format!(
                    "the notes on entry '{WS}-1' pass 65536 bytes as JSON, the most one save holds on one entry"
                ),
            );
        }
        // Entry 2 is not among the rows, as a pin is not. Its notes go on no
        // edge, and each is still listed.
        let held = filled(empty(), rows(&longer, Some(2)))
            .unwrap()
            .held
            .unwrap();
        assert_eq!(held.entries.len(), 7);
        // Two entries, each with notes that would not fit on one.
        let mut both = vec![stored_item(1, Value::Null), stored_item(2, Value::Null)];
        for on in [1, 2] {
            both.extend(longer[..5].iter().map(|note| stored_note(note, Some(on))));
        }
        assert_eq!(
            filled(empty(), both).unwrap().held.unwrap().entries.len(),
            12
        );
    }

    #[test]
    fn the_whole_of_a_save_is_held_to_its_bound() {
        let measure = |row: &Value| json_bytes(row) + SAVE_EDGE_BYTES;
        let item = |number: u64, n: usize| stored_item(number, json!("x".repeat(n)));
        let each = measure(&item(1_000_000_000, MAX_TEXT_BYTES));
        let count = MAX_SAVE_BYTES / each - 1;
        let numbers = 1_000_000_000..1_000_000_000 + count as u64;
        let rows: Vec<Value> = numbers.map(|n| item(n, MAX_TEXT_BYTES)).collect();
        // The last row fills what the others leave.
        let room = MAX_SAVE_BYTES - count * each - measure(&item(2_000_000_000, 0));
        let sized = |n: usize| {
            let mut rows = rows.clone();
            rows.push(item(2_000_000_000, n));
            rows
        };
        assert_eq!(sized(room).iter().map(measure).sum::<usize>(), 16_777_216);
        filled(json!({}), sized(room)).unwrap();
        past(
            filled(json!({}), sized(room + 1)),
            &format!(
                "a save of workspace '{WS}' passes 16777216 bytes, counted as each entry's stored row and 2048 bytes for its edge"
            ),
        );
    }

    #[test]
    fn a_filled_draft_is_at_most_160_kib_as_json() {
        let mut rows: Vec<Value> = (0..MAX_LIVE_ENTRIES)
            .map(|i| {
                let mut row = stored_item(2_000_000_000 + i, Value::Null);
                row["revision"] = json!(1_000);
                row
            })
            .collect();
        rows.extend(full_notes().iter().map(|note| stored_note(note, None)));
        let sized = |purpose: String| filled(json!({"purpose": purpose}), rows.clone());
        let stored = |draft: WorkspaceDraft| json_bytes(&Draft::Workspace(draft));
        let room = 163_840 - stored(sized(String::new()).unwrap());
        // A control character is six bytes as JSON, so a purpose within its own
        // limit can take the draft past this one.
        let purpose = format!("{}{}", "\u{1}".repeat(room / 6), "p".repeat(room % 6));
        assert!(purpose.len() < 2_000, "{room}");
        assert_eq!(stored(sized(purpose.clone()).unwrap()), 163_840);
        past(
            sized(purpose + "p"),
            &format!(
                "the draft of a save of workspace '{WS}' holds 163841 bytes, and a proposal holds at most 163840"
            ),
        );
    }

    #[test]
    fn a_passage_and_a_figure_end_at_their_file() {
        let rows = targets(json!({
            "chunks/c1": {"parent": "paper"}, "documents/paper": {"content_hash": "h1"},
            "codebase_chunks/k1": {"parent": "main_rs"}, "codebase_files/main_rs": {"content_hash": "h2"},
            "figures/f1": {"parent": "paper"},
        }));
        let plan = plan_of(&["chunks/c1", "codebase_chunks/k1", "figures/f1"]);
        let (links, left) = link(&layout(), WS, plan, &rows);
        let got: Vec<_> = links
            .iter()
            .map(|l| (l.to.as_str(), l.via.clone(), l.content_hash.as_deref()))
            .collect();
        assert_eq!(
            got,
            [
                (
                    "documents/paper",
                    Some(("passage", "chunks/c1".into())),
                    Some("h1")
                ),
                (
                    "codebase_files/main_rs",
                    Some(("passage", "codebase_chunks/k1".into())),
                    Some("h2")
                ),
                (
                    "documents/paper",
                    Some(("figure", "figures/f1".into())),
                    Some("h1")
                ),
            ]
        );
        assert!(left.is_empty());
    }

    #[test]
    fn every_end_of_the_graph_is_linked_directly() {
        let ends: Vec<String> = ENDS.iter().map(|end| format!("{end}/k")).collect();
        let ends: Vec<&str> = ends.iter().map(String::as_str).collect();
        // Every row holds a hash, so an end without one is the rule's doing.
        let rows = ends
            .iter()
            .map(|end| (end.to_string(), json!({"content_hash": "h"})))
            .collect();
        let rows = targets(Value::Object(rows));
        let (links, left) = link(&layout(), WS, plan_of(&ends), &rows);
        assert!(left.is_empty(), "{left:?}");
        let got: Vec<_> = links
            .iter()
            .map(|l| (l.to.as_str(), l.via.clone(), l.content_hash.as_deref()))
            .collect();
        assert_eq!(
            got,
            [
                ("documents/k", None, Some("h")),
                ("codebase_files/k", None, Some("h")),
                ("codebase_symbols/k", None, None),
                ("home_files/k", None, None),
                ("home_folders/k", None, None),
                ("notes_nodes/k", None, None),
                ("saved_workspaces/k", None, None),
            ]
        );
    }

    #[test]
    fn the_ends_come_from_the_graph() {
        let rows = targets(json!({
            "documents/paper": {}, "chunks/c1": {"parent": "paper"}, "other_things/k": {},
        }));
        let mut layout = layout();
        layout.ends.remove("documents");
        layout.ends.insert("other_things".into());
        let plan = plan_of(&["documents/paper", "chunks/c1", "other_things/k"]);
        let (links, left) = link(&layout, WS, plan, &rows);
        // A passage cannot reach a file that is no end either.
        assert_eq!(
            left,
            [
                left_out(
                    1,
                    Some("documents/paper"),
                    "collection 'documents' is not an end of graph 'workspace_graph'"
                ),
                left_out(
                    2,
                    Some("chunks/c1"),
                    "collection 'chunks' is not an end of graph 'workspace_graph'"
                ),
            ]
        );
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].to, "other_things/k");
    }

    #[test]
    fn a_missing_collection_is_left_out_of_the_layout() {
        let full: Vec<_> = layout()
            .parents
            .into_iter()
            .map(|p| (p.collection, p.foreign_key, p.metadata, p.names))
            .collect();
        let parent = |collection: &str, key: &str, metadata: &str, names: &'static str| {
            (collection.into(), key.into(), metadata.into(), names)
        };
        let chunks = parent("chunks", "parent_key", "documents", "passage");
        let figures = parent("figures", "parent_key", "documents", "figure");
        let code = parent("codebase_chunks", "file_key", "codebase_files", "passage");
        assert_eq!(full, [chunks, figures, code]);

        // `figures` is missing, and so is the file of every code passage.
        let existing = names(&["documents", "chunks", "codebase_chunks", "home_files"]);
        let layout = save_layout(names(&ENDS), &existing);
        assert_eq!(layout.ends, names(&["documents", "home_files"]));
        let parents: Vec<_> = layout.parents.iter().map(|p| &p.collection).collect();
        assert_eq!(parents, ["chunks"]);
    }

    #[test]
    fn each_entry_that_is_left_out_has_its_reason() {
        let own = format!("saved_workspaces/{WS}");
        let rows = targets(json!({
            "documents/a": {}, "documents/b": {}, "embeddings/e": {},
            "chunks/orphan": {"parent": "gone"}, "figures/orphan": {"parent": "gone"},
            "chunks/no_parent": {},
            own.clone(): {},
        }));
        // Entry 9 is a pin, so the draft does not list it, and 14 has no row.
        let mut heads = vec![
            item(1, "documents/a"),
            removed(item(2, "documents/b")),
            note(3, 2),
            item(4, "documents/gone"),
            item(5, "chunks/orphan"),
            item(6, "figures/orphan"),
            item(7, "embeddings/e"),
            item(8, &own),
            note(10, 9),
            note(11, 1),
            note(12, 11),
            note(13, 4),
            note(15, 14),
            item(16, "chunks/gone"),
            item(17, "chunks/no_parent"),
            removed(note(18, 1)),
            note(19, 18),
            note(20, 1),
        ];
        // The order of the answer is that of the numbers, whatever came in.
        heads.reverse();
        let mut numbers: Vec<u64> = (1..=20).filter(|n| *n != 9).collect();
        numbers.reverse();
        let plan = plan(&numbers, heads).unwrap();
        let (links, left) = link(&layout(), WS, plan, &rows);
        assert_eq!(
            left,
            [
                left_out(2, Some("documents/b"), REMOVED),
                left_out(3, None, HOST_LEFT_OUT),
                left_out(4, Some("documents/gone"), GONE),
                left_out(5, Some("chunks/orphan"), GONE),
                left_out(6, Some("figures/orphan"), GONE),
                left_out(
                    7,
                    Some("embeddings/e"),
                    "collection 'embeddings' is not an end of graph 'workspace_graph'"
                ),
                left_out(8, Some(&own), "the row is the node of this workspace"),
                left_out(10, None, NO_HOST),
                left_out(12, None, NO_HOST),
                left_out(13, None, HOST_LEFT_OUT),
                left_out(14, None, REMOVED),
                left_out(15, None, HOST_LEFT_OUT),
                left_out(16, Some("chunks/gone"), GONE),
                left_out(17, Some("chunks/no_parent"), GONE),
                left_out(18, None, REMOVED),
                left_out(19, None, NO_HOST),
            ]
        );
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].host.entry, id(1));
        assert_eq!(links[0].host.target, "documents/a");
        assert_eq!(links[0].host.notes, [id(11), id(20)]);
    }

    #[test]
    fn a_changed_entry_stops_the_save_and_a_removed_one_does_not() {
        let changed = |head: EntryHead| EntryHead {
            revision: 2,
            ..head
        };
        for (heads, entry) in [
            (vec![item(1, "documents/a"), changed(note(2, 1))], 2),
            (vec![changed(item(1, "documents/a")), note(2, 1)], 1),
        ] {
            match plan(&[1, 2], heads) {
                Err(HandlerError::Conflict(text)) => assert_eq!(
                    text,
                    format!(
                        "proposal '{PROPOSAL}' lists entry '{WS}-{entry}', which changed after revision 3 was recorded"
                    )
                ),
                other => panic!("expected a conflict, got {other:?}"),
            }
        }
        // A removal moves the revision too.
        let heads = vec![item(1, "documents/a"), removed(item(2, "documents/b"))];
        let plan = plan(&[1, 2], heads).unwrap();
        assert_eq!(plan.hosts.len(), 1);
        assert_eq!(plan.not_linked, [left_out(2, Some("documents/b"), REMOVED)]);
    }

    #[test]
    fn an_entry_no_save_can_place_is_refused() {
        for (head, field) in [
            (head(1, "highlight", None, None), "target"),
            (head(1, "note", None, None), "on"),
            (head(1, "pin", Some("documents/a"), None), "kind"),
        ] {
            let error = plan(&[1], vec![head]).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("service error: entry '{WS}-1' has no usable '{field}' for a save")
            );
        }
    }

    #[test]
    fn a_kind_added_later_is_carried_whole() {
        let heads = vec![head(1, "highlight", Some("documents/paper"), None)];
        let rows = targets(json!({"documents/paper": {"content_hash": "now"}}));
        let (links, left) = link(&layout(), WS, plan(&[1], heads).unwrap(), &rows);
        assert!(left.is_empty(), "{left:?}");
        let copy = json!({
            "entry": id(1), "kind": "highlight", "target": "documents/paper",
            "start": 4, "end": 9, "exact": "words", "label": "l", "content_hash": "then",
            "added_by": caller("laptop", CallerRole::Person), "added_at": "t1",
        });
        let row = edge_row(WS, &links[0], copy, &[], json!({})).unwrap();
        assert_eq!(row["kind"], "highlight");
        assert_eq!(row["content_hash"], "now");
        assert_eq!(
            row["item"],
            json!({
                "target": "documents/paper", "start": 4, "end": 9, "exact": "words",
                "label": "l", "content_hash": "then",
            })
        );
    }

    #[test]
    fn the_rows_of_a_save() {
        let laptop = json!({"name": "laptop", "role": "person", "user": "laptop"});
        let reader = json!({"name": "reader", "role": "agent", "user": "laptop"});
        let stamp = json!({"basis": "authored", "source": "workspace"});
        let at = "2026-12-24T00:00:00.000000Z";
        let mut held = held(&[1, 2, 3]);
        held.notes = vec![held_note(4, "on the whole".into())];
        let left = [left_out(5, Some("documents/gone"), GONE)];
        assert_eq!(
            node_row(WS, &held, 1, &left, "t0", "t9", stamp.clone()).unwrap(),
            json!({
                "_key": WS, "name": "Reading list", "purpose": "p",
                "notes": [
                    {"entry": id(4), "text": "on the whole", "added_by": reader, "added_at": at},
                ],
                "member_count": 1,
                "not_linked": [{"entry": id(5), "target": "documents/gone", "reason": GONE}],
                "not_linked_count": 1,
                "first_saved_at": "t0", "saved_at": "t9", "_hades": stamp,
            })
        );

        let rows = targets(json!({
            "chunks/c1": {"parent": "paper"}, "figures/f1": {"parent": "paper"},
            "documents/paper": {"content_hash": "h1"}, "home_files/f": {},
        }));
        let plan = plan_of(&["chunks/c1", "figures/f1", "home_files/f"]);
        let (links, _) = link(&layout(), WS, plan, &rows);
        let copy = |number: u64, target: &str| {
            json!({
                "entry": id(number), "kind": "item", "target": target, "excerpt": "words",
                "label": null, "added_by": laptop, "added_at": "t1",
            })
        };
        let item = |target: &str| json!({"target": target, "excerpt": "words", "label": null});
        let notes = [held_note(6, "one".into()), held_note(7, "two".into())];
        assert_eq!(
            edge_row(WS, &links[0], copy(1, "chunks/c1"), &notes, stamp.clone()).unwrap(),
            json!({
                "_key": id(1), "_from": format!("saved_workspaces/{WS}"), "_to": "documents/paper",
                "entry": id(1), "kind": "item", "added_by": laptop, "added_at": "t1",
                "item": item("chunks/c1"),
                "notes": [
                    {"entry": id(6), "text": "one", "added_by": reader, "added_at": at},
                    {"entry": id(7), "text": "two", "added_by": reader, "added_at": at},
                ],
                "content_hash": "h1", "passage": "chunks/c1", "_hades": stamp,
            })
        );
        // A field with nothing to say is left out, not written as null.
        assert_eq!(
            edge_row(WS, &links[1], copy(2, "figures/f1"), &[], stamp.clone()).unwrap(),
            json!({
                "_key": id(2), "_from": format!("saved_workspaces/{WS}"), "_to": "documents/paper",
                "entry": id(2), "kind": "item", "added_by": laptop, "added_at": "t1",
                "item": item("figures/f1"), "notes": [],
                "content_hash": "h1", "figure": "figures/f1", "_hades": stamp,
            })
        );
        assert_eq!(
            edge_row(WS, &links[2], copy(3, "home_files/f"), &[], stamp.clone()).unwrap(),
            json!({
                "_key": id(3), "_from": format!("saved_workspaces/{WS}"), "_to": "home_files/f",
                "entry": id(3), "kind": "item", "added_by": laptop, "added_at": "t1",
                "item": item("home_files/f"), "notes": [], "_hades": stamp,
            })
        );
    }

    #[test]
    fn an_entry_row_without_its_kind_or_author_makes_no_edge() {
        let rows = targets(json!({"documents/a": {}}));
        let (links, _) = link(&layout(), WS, plan_of(&["documents/a"]), &rows);
        for field in ["kind", "added_by", "added_at"] {
            let mut copy = json!({"kind": "item", "added_by": {}, "added_at": "t1"});
            copy.as_object_mut().unwrap().remove(field);
            let error = edge_row(WS, &links[0], copy, &[], json!({})).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("service error: entry '{WS}-1' has no usable '{field}' for a save")
            );
        }
    }

    #[test]
    fn two_entries_on_one_row_make_two_edges() {
        let rows = targets(json!({"documents/a": {}}));
        let plan = plan_of(&["documents/a", "documents/a"]);
        let (links, left) = link(&layout(), WS, plan, &rows);
        assert!(left.is_empty(), "{left:?}");
        let got: Vec<_> = links
            .iter()
            .map(|l| {
                let copy = json!({"kind": "item", "added_by": {}, "added_at": "t1"});
                let row = edge_row(WS, l, copy, &[], json!({})).unwrap();
                (row["_key"].clone(), row["_to"].clone())
            })
            .collect();
        assert_eq!(
            got,
            [
                (json!(id(1)), json!("documents/a")),
                (json!(id(2)), json!("documents/a")),
            ]
        );
    }

    #[test]
    fn an_edge_is_never_larger_than_its_measure() {
        let by = longest();
        let at = "2026-12-24T00:00:00.000000Z";
        let number = 1_000_000_009;
        let target = long_target();
        let excerpt = "x".repeat(MAX_TEXT_BYTES);
        let fields = json!({"kind": "item", "target": target, "excerpt": excerpt});
        let copy = json!({
            "entry": id(number), "kind": "item", "target": target, "excerpt": excerpt,
            "label": null, "added_by": by, "added_at": at,
        });
        let link = Link {
            host: Host {
                entry: id(number),
                target: target.clone(),
                notes: Vec::new(),
            },
            to: target.clone(),
            via: None,
            content_hash: Some("h".repeat(64)),
        };
        let stamp = json!({
            "basis": "authored", "source": "workspace", "workspace": WS,
            "proposal": format!("{WS}-p1000000000"), "revision": 1_000_000_000,
            "proposed_by": by, "revised_by": by, "committed_by": by, "committed_at": at,
        });
        for notes in [Vec::new(), full_notes()] {
            let row = edge_row(WS, &link, copy.clone(), &notes, stamp.clone()).unwrap();
            let entries: usize = json_bytes(&stored(&id(number), fields.clone()))
                + notes
                    .iter()
                    .map(|n| {
                        let fields = json!({"kind": "note", "text": n.text, "on": id(number)});
                        json_bytes(&stored(&n.entry, fields))
                    })
                    .sum::<usize>();
            let edge = json_bytes(&row);
            assert!(edge <= entries + SAVE_EDGE_BYTES, "{edge} {entries}");
            assert!(edge < 128 * 1024, "{edge}");
        }
    }

    #[test]
    fn the_largest_node_stays_small() {
        let collection = "c".repeat(256);
        let target = format!("{collection}/{}", "k".repeat(254));
        let reason = format!("collection '{collection}' is not an end of graph 'workspace_graph'");
        let left: Vec<_> = (0..150)
            .map(|i| left_out(1_000_000_000 + i, Some(&target), &reason))
            .collect();
        let held = Held {
            name: "n".repeat(200),
            purpose: "p".repeat(2_000),
            notes: full_notes(),
            entries: Vec::new(),
        };
        let row = node_row(WS, &held, 5_000, &left, "t0", "t9", json!({})).unwrap();
        assert_eq!(row["not_linked"], json!(left[..100]));
        assert_eq!(row["not_linked_count"], 150);
        let size = json_bytes(&row);
        assert!(size < 192 * 1024, "{size}");
    }

    #[test]
    fn a_full_workspace_keeps_to_the_bounds_of_a_save() {
        // The numbers of a workspace that has seen a billion entries.
        let held = Held {
            name: "n".repeat(200),
            purpose: "p".repeat(2_000),
            notes: full_notes(),
            entries: (0..MAX_LIVE_ENTRIES)
                .map(|i| HeldEntry(1_000_000_000 + i, 1_000))
                .collect(),
        };
        let size = json_bytes(&held);
        assert!(size <= MAX_HELD_BYTES, "{size}");
        // 5,000 items with no excerpt are within the sum, each with the longest
        // target and a label of its full length.
        let row = stored(
            &id(1_000_000_000),
            json!({
                "kind": "item", "target": long_target(), "excerpt": null,
                "label": "l".repeat(MAX_LABEL_BYTES),
            }),
        );
        let items = MAX_LIVE_ENTRIES as usize * (json_bytes(&row) + SAVE_EDGE_BYTES);
        assert!(items <= MAX_SAVE_BYTES, "{items}");
    }
}

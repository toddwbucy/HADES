//! The wire shapes of the workspace operations, and their shape checks (g8).
//!
//! `check` reads no database: whether a workspace, an entry or a target exists
//! is the store's question. Here a call is refused only for what its own bytes
//! show.

use serde::{Deserialize, Serialize};

use super::draft::{Draft, check_line};
use crate::dispatch::HandlerError;
use crate::palette;

pub const WORKSPACES: &str = "hades_ws_workspaces";
pub const ENTRIES: &str = "hades_ws_entries";
pub const PROPOSALS: &str = "hades_ws_proposals";
pub const EVENTS: &str = "hades_ws_events";
pub const COLLECTIONS: [&str; 4] = [WORKSPACES, ENTRIES, PROPOSALS, EVENTS];

pub const ROW_FORMAT: u32 = 1;
pub const MAX_ADD: usize = 100;
pub const MAX_LIVE_ENTRIES: u64 = 5_000;
pub const MAX_NAME_BYTES: usize = 200;
pub const MAX_PURPOSE_BYTES: usize = 2_000;
pub const MAX_TEXT_BYTES: usize = 12_000;
pub const MAX_LABEL_BYTES: usize = 200;
pub const MAX_REQUEST_BYTES: usize = 256 * 1024;
pub const MAX_REPLY_BYTES: usize = 1024 * 1024;
pub const PAGE_DEFAULT: u32 = 100;
pub const PAGE_MAX: u32 = 500;
pub const LIST_MAX: usize = 100;
pub const MAX_PENDING_PROPOSALS: u64 = 500;
/// The copies of one draft's evidence, as JSON (g8).
pub const MAX_EVIDENCE_BYTES: usize = 128 * 1024;
/// The most pending proposals `state` lists.
pub const STATE_PROPOSALS: usize = 100;

const MAX_REQUEST_ID_BYTES: usize = 96;
const WORKSPACE_ID_LEN: usize = 16;
/// The digits of an entry's or a proposal's number.
const MAX_ENTRY_DIGITS: usize = 10;
const MAX_COLLECTION_BYTES: usize = 256;
const MAX_KEY_BYTES: usize = 254;

/// What kind of caller a transport authenticated (g8 design, part 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallerRole {
    Person,
    Agent,
    Operator,
    #[default]
    Shared,
}

/// Who made a workspace call. Built by HADES from the transport, never parsed
/// from a request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Caller {
    /// The client entry's name. `local` on the Unix socket.
    pub name: String,
    pub role: CallerRole,
    /// The entry of the user this caller acts for: its own for a person, the
    /// `agent_of` entry for an agent, `None` for the operator.
    pub user: Option<String>,
}

/// The palette a workspace names (s52). Its kinds are in the row of
/// `hades_schema` with this name and version, which no apply changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaletteRef {
    pub name: String,
    pub version: u32,
}

// The doc comments on `EntryKind` and `NewEntry` become schema descriptions
// that agents read over MCP, so they are written in the catalog voice of
// docs/model-operation-vocabulary.md.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    /// A pointer to a library row, with an optional excerpt.
    Item,
    /// A pointer to a library row, with a note for the other party and a seen
    /// flag.
    Pin,
    /// Text on the workspace or on another entry.
    Note,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NewEntry {
    /// A pointer to a library row, with an optional excerpt.
    Item {
        /// A pointer to an existing row of this database, as collection/key.
        /// Collections whose names start with _ or hades_ are refused.
        target: String,
        /// Text held beside the pointer, at most 12000 bytes.
        #[serde(default)]
        excerpt: Option<String>,
    },
    /// A pointer to a library row, with a note for the other party and a seen
    /// flag.
    Pin {
        /// A pointer to an existing row of this database, as collection/key.
        /// Collections whose names start with _ or hades_ are refused.
        target: String,
        /// Text held with the pin, at most 12000 bytes. It can be empty.
        #[serde(default)]
        note: String,
    },
    /// Text on the workspace or on another entry.
    Note {
        /// The note itself, 1 to 12000 bytes.
        text: String,
        /// The id of the entry the note is on, when it is on one: a live entry
        /// of the same workspace. Any other id is refused.
        #[serde(default)]
        on: Option<String>,
    },
}

/// Where a proposal stands. Stored as plain text, and the list can grow (g10).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ProposalStatus {
    #[default]
    Pending,
    Committed,
    Declined,
    Retracted,
    // Closed by its own proposer, and not by a decision (s53). No doc comment:
    // one would turn the plain list in the schema an agent reads into `oneOf`.
    Withdrawn,
}

impl ProposalStatus {
    /// The status as it is stored and as a refusal names it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Committed => "committed",
            Self::Declined => "declined",
            Self::Retracted => "retracted",
            Self::Withdrawn => "withdrawn",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadRequest {
    pub operation: ReadOp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReadOp {
    List {
        #[serde(default)]
        discarded: bool,
    },
    State {
        workspace: String,
        #[serde(default)]
        kinds: Vec<EntryKind>,
        #[serde(default)]
        removed: bool,
        #[serde(default)]
        after: Option<u64>,
        #[serde(default)]
        limit: Option<u32>,
    },
    History {
        workspace: String,
        #[serde(default)]
        after: Option<u64>,
        #[serde(default)]
        limit: Option<u32>,
    },
    Proposals {
        #[serde(default)]
        status: ProposalStatus,
        #[serde(default)]
        workspace: Option<String>,
        /// A proposal id.
        #[serde(default)]
        after: Option<String>,
        #[serde(default)]
        limit: Option<u32>,
    },
    /// The palette of a workspace, with its kinds.
    Palette { workspace: String },
    /// Every palette of the database. The braces make serde refuse an unknown
    /// field here too.
    PaletteList {},
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriteRequest {
    pub request_id: String,
    /// Free text, such as a model name. A label, never identity.
    #[serde(default)]
    pub label: Option<String>,
    pub operation: WriteOp,
    /// Set by the service layer from the transport. Not on the wire.
    #[serde(skip)]
    pub caller: Option<Caller>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum WriteOp {
    Create {
        name: String,
        #[serde(default)]
        purpose: String,
        /// The two palette fields are left out of the JSON when absent: a
        /// request is known by the hash of that JSON, and one that was sent
        /// before s52 must keep its hash.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        palette: Option<String>,
        /// Without it, the newest version held.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        palette_version: Option<u32>,
    },
    Rename {
        workspace: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        purpose: Option<String>,
    },
    Add {
        workspace: String,
        entries: Vec<NewEntry>,
    },
    Change {
        workspace: String,
        entry: String,
        revision: u64,
        #[serde(default)]
        excerpt: Option<String>,
        #[serde(default)]
        note: Option<String>,
        #[serde(default)]
        seen: Option<bool>,
        #[serde(default)]
        text: Option<String>,
    },
    Remove {
        workspace: String,
        entry: String,
        revision: u64,
    },
    Discard {
        workspace: String,
    },
    Restore {
        workspace: String,
    },
    Propose {
        workspace: String,
        draft: Draft,
    },
    /// The proposal's id holds its workspace's.
    Revise {
        proposal: String,
        revision: u64,
        draft: Draft,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecideRequest {
    pub request_id: String,
    #[serde(default)]
    pub label: Option<String>,
    pub operation: DecideOp,
    #[serde(skip)]
    pub caller: Option<Caller>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecideOp {
    Delete {
        workspace: String,
    },
    /// The proposal's id holds its workspace's. The revision is the one the
    /// person read, so a later one is never committed unread.
    Commit {
        proposal: String,
        revision: u64,
    },
    /// Close a pending proposal and write nothing to the graph.
    Decline {
        proposal: String,
        revision: u64,
        #[serde(default)]
        reason: Option<String>,
    },
    /// Remove the rows a commit wrote. The revision is the committed one.
    Retract {
        proposal: String,
        revision: u64,
    },
    /// A decision and not a write, so an agent's credential is refused it (s52).
    PaletteSet {
        workspace: String,
        palette: String,
        /// Without it, the newest version held.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        palette_version: Option<u32>,
    },
}

impl ReadRequest {
    pub fn check(&self) -> Result<(), HandlerError> {
        check_size(self)?;
        match &self.operation {
            ReadOp::List { .. } | ReadOp::PaletteList {} => Ok(()),
            ReadOp::Palette { workspace } => check_workspace(workspace),
            ReadOp::State {
                workspace, limit, ..
            }
            | ReadOp::History {
                workspace, limit, ..
            } => {
                check_workspace(workspace)?;
                check_page(*limit)
            }
            ReadOp::Proposals {
                status: _,
                workspace,
                after,
                limit,
            } => {
                workspace.as_deref().map_or(Ok(()), check_workspace)?;
                if let Some(after) = after {
                    split_proposal("after", after)?;
                }
                check_page(*limit)
            }
        }
    }
}

impl WriteRequest {
    pub fn check(&self) -> Result<(), HandlerError> {
        check_size(self)?;
        check_envelope(&self.request_id, self.label.as_deref())?;
        match &self.operation {
            WriteOp::Create {
                name,
                purpose,
                palette,
                palette_version,
            } => {
                check_name(name)?;
                check_purpose(purpose)?;
                match palette {
                    Some(palette) => check_palette(palette),
                    None if palette_version.is_some() => Err(invalid(
                        "palette_version",
                        "a version belongs to a named palette, and this call names none",
                    )),
                    None => Ok(()),
                }
            }
            WriteOp::Rename {
                workspace,
                name,
                purpose,
            } => {
                check_workspace(workspace)?;
                if name.is_none() && purpose.is_none() {
                    return Err(invalid(
                        "operation",
                        "rename changes a name, a purpose or both, and this call names neither",
                    ));
                }
                name.as_deref().map_or(Ok(()), check_name)?;
                purpose.as_deref().map_or(Ok(()), check_purpose)
            }
            WriteOp::Add { workspace, entries } => {
                check_workspace(workspace)?;
                let n = entries.len();
                if !(1..=MAX_ADD).contains(&n) {
                    return Err(invalid(
                        "entries",
                        format!("1 to {MAX_ADD} entries in one call, got {n}"),
                    ));
                }
                entries
                    .iter()
                    .enumerate()
                    .try_for_each(|(index, entry)| check_entry(workspace, index, entry))
            }
            WriteOp::Change {
                workspace,
                entry,
                revision: _,
                excerpt,
                note,
                seen,
                text,
            } => {
                check_workspace(workspace)?;
                check_entry_id(workspace, "entry", entry)?;
                if excerpt.is_none() && note.is_none() && seen.is_none() && text.is_none() {
                    return Err(invalid("operation", "change names no field"));
                }
                if let Some(excerpt) = excerpt {
                    check_text("excerpt", excerpt)?;
                }
                if let Some(note) = note {
                    check_text("note", note)?;
                }
                text.as_deref()
                    .map_or(Ok(()), |text| check_note_text("text", text))
            }
            WriteOp::Remove {
                workspace, entry, ..
            } => {
                check_workspace(workspace)?;
                check_entry_id(workspace, "entry", entry)
            }
            WriteOp::Discard { workspace } | WriteOp::Restore { workspace } => {
                check_workspace(workspace)
            }
            WriteOp::Propose { workspace, draft } => {
                check_workspace(workspace)?;
                draft.check(workspace)
            }
            WriteOp::Revise {
                proposal,
                revision: _,
                draft,
            } => draft.check(proposal_workspace(proposal)?),
        }
    }
}

impl DecideRequest {
    pub fn check(&self) -> Result<(), HandlerError> {
        check_size(self)?;
        check_envelope(&self.request_id, self.label.as_deref())?;
        match &self.operation {
            DecideOp::Delete { workspace } => check_workspace(workspace),
            DecideOp::Commit {
                proposal,
                revision: _,
            }
            | DecideOp::Retract {
                proposal,
                revision: _,
            } => proposal_workspace(proposal).map(drop),
            DecideOp::Decline {
                proposal,
                revision: _,
                reason,
            } => {
                proposal_workspace(proposal)?;
                reason
                    .as_deref()
                    .map_or(Ok(()), |reason| check_line("reason", reason))
            }
            DecideOp::PaletteSet {
                workspace, palette, ..
            } => {
                check_workspace(workspace)?;
                check_palette(palette)
            }
        }
    }
}

impl WriteOp {
    /// The operation's wire tag.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Create { .. } => "create",
            Self::Rename { .. } => "rename",
            Self::Add { .. } => "add",
            Self::Change { .. } => "change",
            Self::Remove { .. } => "remove",
            Self::Discard { .. } => "discard",
            Self::Restore { .. } => "restore",
            Self::Propose { .. } => "propose",
            Self::Revise { .. } => "revise",
        }
    }
}

impl DecideOp {
    /// The operation's wire tag.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Delete { .. } => "delete",
            Self::Commit { .. } => "commit",
            Self::Decline { .. } => "decline",
            Self::Retract { .. } => "retract",
            Self::PaletteSet { .. } => "palette_set",
        }
    }
}

/// `collection/key`, with the collection rule below applied.
///
/// Collections that start with `_` are ArangoDB's and those that start with
/// `hades_` are HADES's own records, which are not library rows (g8).
pub fn split_target(target: &str) -> Result<(&str, &str), String> {
    let shaped = target.split_once('/').filter(|(collection, key)| {
        (1..=MAX_COLLECTION_BYTES).contains(&collection.len())
            && collection.bytes().all(is_name_byte)
            && (1..=MAX_KEY_BYTES).contains(&key.len())
            && !key.chars().any(|c| c == '/' || c == ' ' || c.is_control())
    });
    let Some((collection, key)) = shaped else {
        return Err(format!("'{target}' is not collection/key"));
    };
    if collection.starts_with('_') || collection.starts_with("hades_") {
        return Err(format!(
            "collection '{collection}' holds HADES's own records and no entry points into it"
        ));
    }
    Ok((collection, key))
}

pub(super) fn is_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

pub(super) fn invalid(name: impl Into<String>, reason: impl Into<String>) -> HandlerError {
    HandlerError::InvalidParameter {
        name: name.into(),
        reason: reason.into(),
    }
}

/// Measured on the request as HADES holds it, so every transport meets one
/// limit whatever its own framing allows. The caller is skipped by serde.
fn check_size(request: &impl Serialize) -> Result<(), HandlerError> {
    let n = serde_json::to_vec(request)
        .map_err(|error| invalid("request", error.to_string()))?
        .len();
    if n > MAX_REQUEST_BYTES {
        return Err(invalid(
            "request",
            format!("one call holds at most {MAX_REQUEST_BYTES} bytes, got {n}"),
        ));
    }
    Ok(())
}

fn check_envelope(request_id: &str, label: Option<&str>) -> Result<(), HandlerError> {
    if !(1..=MAX_REQUEST_ID_BYTES).contains(&request_id.len())
        || !request_id.bytes().all(is_name_byte)
    {
        return Err(invalid(
            "request_id",
            format!("1 to {MAX_REQUEST_ID_BYTES} ASCII letters, digits, underscores or hyphens"),
        ));
    }
    if label.is_some_and(|label| label.len() > MAX_LABEL_BYTES) {
        return Err(invalid("label", format!("at most {MAX_LABEL_BYTES} bytes")));
    }
    Ok(())
}

fn check_page(limit: Option<u32>) -> Result<(), HandlerError> {
    match limit {
        Some(limit) if !(1..=PAGE_MAX).contains(&limit) => Err(HandlerError::InvalidLimit {
            limit,
            max: PAGE_MAX,
        }),
        _ => Ok(()),
    }
}

fn is_workspace_id(id: &str) -> bool {
    let hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
    id.len() == WORKSPACE_ID_LEN && id.bytes().all(hex)
}

fn is_number(digits: &str) -> bool {
    (1..=MAX_ENTRY_DIGITS).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit())
}

fn check_workspace(workspace: &str) -> Result<(), HandlerError> {
    if !is_workspace_id(workspace) {
        return Err(invalid(
            "workspace",
            format!("a workspace id is {WORKSPACE_ID_LEN} hexadecimal characters"),
        ));
    }
    Ok(())
}

/// The workspace part of a proposal id. Refuses anything else with name `proposal`
/// and reason `a proposal id is a workspace id, -p and a number`.
pub fn proposal_workspace(id: &str) -> Result<&str, HandlerError> {
    split_proposal("proposal", id)
}

/// As `proposal_workspace`, for an id that came in the field `name`.
fn split_proposal<'a>(name: &str, id: &'a str) -> Result<&'a str, HandlerError> {
    id.split_once("-p")
        .filter(|(workspace, number)| is_workspace_id(workspace) && is_number(number))
        .map(|(workspace, _)| workspace)
        .ok_or_else(|| invalid(name, "a proposal id is a workspace id, -p and a number"))
}

/// An entry id carries its workspace's id, so an id from another workspace is
/// refused before any row is read.
pub(super) fn check_entry_id(workspace: &str, name: &str, entry: &str) -> Result<(), HandlerError> {
    let number = entry
        .strip_prefix(workspace)
        .and_then(|rest| rest.strip_prefix('-'));
    if !number.is_some_and(is_number) {
        return Err(invalid(
            name,
            format!("an entry id of workspace '{workspace}' is that id, a hyphen and a number"),
        ));
    }
    Ok(())
}

fn check_name(name: &str) -> Result<(), HandlerError> {
    if !(1..=MAX_NAME_BYTES).contains(&name.trim().len()) {
        return Err(invalid("name", format!("1 to {MAX_NAME_BYTES} bytes")));
    }
    Ok(())
}

fn check_palette(name: &str) -> Result<(), HandlerError> {
    palette::check_name(name).map_err(|error| invalid("palette", error.to_string()))
}

fn check_purpose(purpose: &str) -> Result<(), HandlerError> {
    if purpose.len() > MAX_PURPOSE_BYTES {
        return Err(invalid(
            "purpose",
            format!("at most {MAX_PURPOSE_BYTES} bytes"),
        ));
    }
    Ok(())
}

pub(super) fn check_text(name: &str, text: &str) -> Result<(), HandlerError> {
    if text.len() > MAX_TEXT_BYTES {
        return Err(invalid(name, format!("at most {MAX_TEXT_BYTES} bytes")));
    }
    Ok(())
}

fn check_note_text(name: &str, text: &str) -> Result<(), HandlerError> {
    if text.is_empty() {
        return Err(invalid(name, "a note holds some text"));
    }
    check_text(name, text)
}

fn check_entry(workspace: &str, index: usize, entry: &NewEntry) -> Result<(), HandlerError> {
    let field = |field: &str| format!("entries[{index}].{field}");
    let check_target = |target: &str| {
        split_target(target)
            .map(drop)
            .map_err(|reason| invalid(field("target"), reason))
    };
    match entry {
        NewEntry::Item { target, excerpt } => {
            check_target(target)?;
            excerpt
                .as_deref()
                .map_or(Ok(()), |excerpt| check_text(&field("excerpt"), excerpt))
        }
        NewEntry::Pin { target, note } => {
            check_target(target)?;
            check_text(&field("note"), note)
        }
        NewEntry::Note { text, on } => {
            check_note_text(&field("text"), text)?;
            on.as_deref()
                .map_or(Ok(()), |on| check_entry_id(workspace, &field("on"), on))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::dispatch::HandlerError;

    /// A workspace id of the shape the store hands out.
    const WS: &str = "0123456789abcdef";

    fn write(operation: serde_json::Value) -> serde_json::Value {
        json!({"request_id": "r1", "operation": operation})
    }

    fn check_write(operation: Value) -> Result<(), HandlerError> {
        serde_json::from_value::<WriteRequest>(write(operation))
            .unwrap()
            .check()
    }

    fn check_read(operation: Value) -> Result<(), HandlerError> {
        serde_json::from_value::<ReadRequest>(json!({"operation": operation}))
            .unwrap()
            .check()
    }

    fn check_decide(request: Value) -> Result<(), HandlerError> {
        serde_json::from_value::<DecideRequest>(request)
            .unwrap()
            .check()
    }

    fn check_add(entry: Value) -> Result<(), HandlerError> {
        check_write(json!({"op": "add", "workspace": WS, "entries": [entry]}))
    }

    #[track_caller]
    fn refused(result: Result<(), HandlerError>, name: &str, reason: &str) {
        match result {
            Err(HandlerError::InvalidParameter {
                name: got_name,
                reason: got_reason,
            }) => assert_eq!((got_name.as_str(), got_reason.as_str()), (name, reason)),
            other => panic!("expected a refusal of {name}, got {other:?}"),
        }
    }

    #[test]
    fn a_request_cannot_carry_its_own_caller() {
        let mut smuggled = write(json!({"op": "create", "name": "n"}));
        smuggled["caller"] = json!({"name": "laptop", "role": "person", "user": "laptop"});
        let error = serde_json::from_value::<WriteRequest>(smuggled)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `caller`"), "{error}");

        let smuggled = json!({
            "request_id": "r1",
            "operation": {"op": "delete", "workspace": WS},
            "caller": {"name": "laptop", "role": "person", "user": "laptop"},
        });
        let error = serde_json::from_value::<DecideRequest>(smuggled)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `caller`"), "{error}");
    }

    #[test]
    fn the_caller_never_reaches_the_wire() {
        let caller = Caller {
            name: "reader".into(),
            role: CallerRole::Agent,
            user: Some("laptop".into()),
        };
        let mut request: WriteRequest =
            serde_json::from_value(write(json!({"op": "create", "name": "n"}))).unwrap();
        request.caller = Some(caller.clone());
        let wire = serde_json::to_value(&request).unwrap();
        assert!(wire.get("caller").is_none(), "{wire}");

        let mut request: DecideRequest =
            serde_json::from_value(write(json!({"op": "delete", "workspace": WS}))).unwrap();
        request.caller = Some(caller);
        let wire = serde_json::to_value(&request).unwrap();
        assert!(wire.get("caller").is_none(), "{wire}");
    }

    #[test]
    fn a_pointer_names_a_library_row() {
        for good in [
            "documents/paper-1",
            "codebase_symbols/a:b",
            "home_folders/91bc",
            "notes_edges/1",
        ] {
            assert!(split_target(good).is_ok(), "{good}");
        }
        for bad in [
            "documents",
            "documents/",
            "/k",
            "other_db/documents/k",
            "docs here/k",
            "_users/root",
            "hades_schema/x",
            "hades_ws_entries/x",
            "hades_reading_sources/x",
        ] {
            assert!(split_target(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_pointer_is_refused_with_its_reason() {
        assert_eq!(split_target("documents/p"), Ok(("documents", "p")));
        let long_collection = format!("{}/k", "c".repeat(257));
        let long_key = format!("documents/{}", "k".repeat(255));
        for bad in [
            "documents",
            "documents/",
            "/k",
            "docs.v2/k",
            "documents/a b",
            "documents/a\tb",
            long_collection.as_str(),
            long_key.as_str(),
        ] {
            refused(
                check_add(json!({"kind": "item", "target": bad})),
                "entries[0].target",
                &format!("'{bad}' is not collection/key"),
            );
        }
        assert!(split_target(&format!("{}/k", "c".repeat(256))).is_ok());
        assert!(split_target(&format!("documents/{}", "k".repeat(254))).is_ok());
        for (bad, collection) in [
            ("_users/root", "_users"),
            ("hades_schema/x", "hades_schema"),
        ] {
            refused(
                check_add(json!({"kind": "pin", "target": bad})),
                "entries[0].target",
                &format!(
                    "collection '{collection}' holds HADES's own records and no entry points into it"
                ),
            );
        }
    }

    #[test]
    fn every_operation_parses_from_its_wire_shape() {
        let entry = format!("{WS}-1");
        for (name, operation) in [
            ("create", json!({"op": "create", "name": "n"})),
            (
                "rename",
                json!({"op": "rename", "workspace": WS, "name": "m"}),
            ),
            (
                "add",
                json!({"op": "add", "workspace": WS, "entries": [
                    {"kind": "item", "target": "documents/p"},
                    {"kind": "pin", "target": "documents/p"},
                    {"kind": "note", "text": "t"},
                ]}),
            ),
            (
                "change",
                json!({"op": "change", "workspace": WS, "entry": entry, "revision": 1, "seen": true}),
            ),
            (
                "remove",
                json!({"op": "remove", "workspace": WS, "entry": entry, "revision": 1}),
            ),
            ("discard", json!({"op": "discard", "workspace": WS})),
            ("restore", json!({"op": "restore", "workspace": WS})),
        ] {
            let request: WriteRequest = serde_json::from_value(write(operation)).unwrap();
            assert_eq!(request.operation.name(), name);
            request.check().unwrap();
        }

        let request: DecideRequest =
            serde_json::from_value(write(json!({"op": "delete", "workspace": WS}))).unwrap();
        assert_eq!(request.operation.name(), "delete");
        request.check().unwrap();

        for operation in [
            json!({"op": "list"}),
            json!({"op": "state", "workspace": WS, "kinds": ["item", "pin", "note"]}),
            json!({"op": "history", "workspace": WS}),
        ] {
            check_read(operation).unwrap();
        }
    }

    #[test]
    fn the_new_operations_parse_from_their_wire_shape() {
        let id = format!("{WS}-p1");
        let draft = json!({"kind": "node", "label": "Claim"});
        for (name, operation) in [
            (
                "propose",
                json!({"op": "propose", "workspace": WS, "draft": draft}),
            ),
            (
                "revise",
                json!({"op": "revise", "proposal": id, "revision": 1, "draft": draft}),
            ),
        ] {
            let request: WriteRequest = serde_json::from_value(write(operation)).unwrap();
            assert_eq!(request.operation.name(), name);
            request.check().unwrap();
        }
        for (name, operation) in [
            (
                "commit",
                json!({"op": "commit", "proposal": id, "revision": 1}),
            ),
            (
                "decline",
                json!({"op": "decline", "proposal": id, "revision": 1}),
            ),
            (
                "decline",
                json!({"op": "decline", "proposal": id, "revision": 1, "reason": "no"}),
            ),
            (
                "retract",
                json!({"op": "retract", "proposal": id, "revision": 1}),
            ),
        ] {
            let request: DecideRequest = serde_json::from_value(write(operation)).unwrap();
            assert_eq!(request.operation.name(), name);
            request.check().unwrap();
        }
        check_read(json!({"op": "proposals"})).unwrap();
        for status in ["pending", "committed", "declined", "retracted", "withdrawn"] {
            check_read(json!({
                "op": "proposals", "status": status, "workspace": WS, "after": id, "limit": 500,
            }))
            .unwrap();
        }
        let ReadOp::Proposals { status, .. } =
            serde_json::from_value(json!({"op": "proposals"})).unwrap()
        else {
            panic!("proposals parsed as another operation");
        };
        assert_eq!(status, ProposalStatus::Pending);
    }

    #[test]
    fn a_draft_is_checked_against_its_own_workspace() {
        let foreign = json!({
            "kind": "node", "label": "Claim", "evidence": ["fedcba9876543210-1"],
        });
        let reason = format!("an entry id of workspace '{WS}' is that id, a hyphen and a number");
        for operation in [
            json!({"op": "propose", "workspace": WS, "draft": foreign}),
            json!({"op": "revise", "proposal": format!("{WS}-p1"), "revision": 1, "draft": foreign}),
        ] {
            refused(check_write(operation), "draft.evidence[0]", &reason);
        }
        refused(
            check_write(json!({
                "op": "propose", "workspace": "nowhere",
                "draft": {"kind": "node", "label": "Claim"},
            })),
            "workspace",
            "a workspace id is 16 hexadecimal characters",
        );
        refused(
            check_read(json!({"op": "proposals", "workspace": "nowhere"})),
            "workspace",
            "a workspace id is 16 hexadecimal characters",
        );
    }

    #[test]
    fn the_new_operations_have_their_wire_names() {
        for operation in [
            json!({"op": "palette", "workspace": WS}),
            json!({"op": "palette_list"}),
        ] {
            check_read(operation).unwrap();
        }
        for operation in [
            json!({"op": "create", "name": "n", "palette": "lab-notes"}),
            json!({"op": "create", "name": "n", "palette": "lab-notes", "palette_version": 2}),
        ] {
            check_write(operation).unwrap();
        }
        for operation in [
            json!({"op": "palette_set", "workspace": WS, "palette": "lab-notes"}),
            json!({"op": "palette_set", "workspace": WS, "palette": "lab-notes", "palette_version": 2}),
        ] {
            let request: DecideRequest = serde_json::from_value(write(operation)).unwrap();
            assert_eq!(request.operation.name(), "palette_set");
            request.check().unwrap();
        }
        // A palette is changed by a decision, and a write that names one is not
        // a request at all.
        let operation = json!({"op": "palette_set", "workspace": WS, "palette": "lab-notes"});
        assert!(serde_json::from_value::<WriteRequest>(write(operation)).is_err());
        let operation = json!({"op": "rename", "workspace": WS, "palette": "lab-notes"});
        assert!(serde_json::from_value::<WriteRequest>(write(operation)).is_err());
    }

    /// The hash of a request covers these bytes. If they changed, a request sent
    /// before s52 and repeated after it would be refused as another payload.
    #[test]
    fn a_create_with_no_palette_serializes_as_before() {
        let request: WriteRequest =
            serde_json::from_value(write(json!({"op": "create", "name": "n"}))).unwrap();
        assert_eq!(
            serde_json::to_string(&request).unwrap(),
            r#"{"request_id":"r1","label":null,"operation":{"op":"create","name":"n","purpose":""}}"#
        );
    }

    #[test]
    fn a_proposal_id_follows_its_rule() {
        let reason = "a proposal id is a workspace id, -p and a number";
        for good in [format!("{WS}-p1"), format!("{WS}-p1234567890")] {
            assert_eq!(proposal_workspace(&good).unwrap(), WS);
        }
        for bad in [
            String::new(),
            WS.to_string(),
            format!("{WS}-1"),
            format!("{WS}-p"),
            format!("{WS}-p1x"),
            format!("{WS}-p12345678901"),
            format!("{}-p1", WS.to_uppercase()),
            format!("é{WS}-p1"),
        ] {
            refused(proposal_workspace(&bad).map(drop), "proposal", reason);
            refused(
                check_write(json!({
                    "op": "revise", "proposal": bad, "revision": 1,
                    "draft": {"kind": "node", "label": "Claim"},
                })),
                "proposal",
                reason,
            );
            for op in ["commit", "decline", "retract"] {
                refused(
                    check_decide(write(json!({"op": op, "proposal": bad, "revision": 1}))),
                    "proposal",
                    reason,
                );
            }
            refused(
                check_read(json!({"op": "proposals", "after": bad})),
                "after",
                reason,
            );
        }
    }

    #[test]
    fn a_version_needs_a_name() {
        refused(
            check_write(json!({"op": "create", "name": "n", "palette_version": 1})),
            "palette_version",
            "a version belongs to a named palette, and this call names none",
        );
    }

    #[test]
    fn a_bad_palette_name_is_refused() {
        let long = "a".repeat(65);
        for bad in [
            "",
            "Lab",
            "lab_notes",
            "1lab",
            "lab notes",
            "../x",
            long.as_str(),
        ] {
            let reason = "a palette name is 1 to 64 lowercase letters, digits and hyphens, and starts with a letter";
            refused(
                check_write(json!({"op": "create", "name": "n", "palette": bad})),
                "palette",
                reason,
            );
            refused(
                check_decide(write(
                    json!({"op": "palette_set", "workspace": WS, "palette": bad}),
                )),
                "palette",
                reason,
            );
        }
    }

    #[test]
    fn a_decline_reason_is_at_most_2000_bytes() {
        let decline = |reason: String| {
            let id = format!("{WS}-p1");
            check_decide(write(
                json!({"op": "decline", "proposal": id, "revision": 1, "reason": reason}),
            ))
        };
        decline("é".repeat(1_000)).unwrap();
        refused(decline("é".repeat(1_001)), "reason", "at most 2000 bytes");
    }

    #[test]
    fn a_role_is_stored_as_plain_text() {
        for (role, text) in [
            (CallerRole::Person, "person"),
            (CallerRole::Agent, "agent"),
            (CallerRole::Operator, "operator"),
            (CallerRole::Shared, "shared"),
        ] {
            assert_eq!(serde_json::to_value(role).unwrap(), json!(text));
        }
        assert_eq!(CallerRole::default(), CallerRole::Shared);
    }

    /// A refusal names a status as a read returns it.
    #[test]
    fn a_status_is_named_as_it_is_stored() {
        // The list of the schema, so a status added later is looked at too.
        let schema = schemars::schema_for!(ProposalStatus);
        let names = schema.as_value()["enum"].as_array().unwrap();
        assert_eq!(names.len(), 5);
        for name in names {
            let status: ProposalStatus = serde_json::from_value(name.clone()).unwrap();
            assert_eq!(status.name(), name);
            assert_eq!(&serde_json::to_value(status).unwrap(), name);
        }
    }

    #[test]
    fn withdrawn_has_its_wire_name() {
        let status = ProposalStatus::Withdrawn;
        assert_eq!(serde_json::to_value(status).unwrap(), json!("withdrawn"));
        assert_eq!(status.name(), "withdrawn");
        check_read(json!({"op": "proposals", "status": "withdrawn"})).unwrap();
    }

    #[test]
    fn a_kind_that_is_not_held_is_refused_at_parse() {
        let error = serde_json::from_value::<NewEntry>(
            json!({"kind": "highlight", "target": "documents/p"}),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unknown variant `highlight`"), "{error}");
    }

    #[test]
    fn add_takes_one_to_a_hundred_entries() {
        let add = |n: usize| {
            let entries = vec![json!({"kind": "note", "text": "t"}); n];
            check_write(json!({"op": "add", "workspace": WS, "entries": entries}))
        };
        refused(add(0), "entries", "1 to 100 entries in one call, got 0");
        refused(add(101), "entries", "1 to 100 entries in one call, got 101");
        add(1).unwrap();
        add(100).unwrap();
    }

    #[test]
    fn a_bad_entry_is_named_by_its_position() {
        let result = check_write(json!({"op": "add", "workspace": WS, "entries": [
            {"kind": "item", "target": "documents/a"},
            {"kind": "item", "target": "documents/b"},
            {"kind": "item", "target": "hades_schema/x"},
        ]}));
        refused(
            result,
            "entries[2].target",
            "collection 'hades_schema' holds HADES's own records and no entry points into it",
        );
    }

    #[test]
    fn a_request_over_256_kib_is_refused() {
        let item = json!({"kind": "item", "target": "documents/p", "excerpt": "x".repeat(12_000)});
        let operation = json!({"op": "add", "workspace": WS, "entries": vec![item; 30]});
        let request: WriteRequest = serde_json::from_value(write(operation)).unwrap();
        let bytes = serde_json::to_vec(&request).unwrap().len();
        refused(
            request.check(),
            "request",
            &format!("one call holds at most 262144 bytes, got {bytes}"),
        );
    }

    #[test]
    fn a_read_or_a_decision_over_256_kib_is_refused() {
        // Both requests are otherwise refused for the same oversized field, so
        // the size rule is what has to answer.
        let huge = "0".repeat(MAX_REQUEST_BYTES);
        for result in [
            check_read(json!({"op": "history", "workspace": huge})),
            check_decide(write(json!({"op": "delete", "workspace": huge}))),
        ] {
            match result {
                Err(HandlerError::InvalidParameter { name, reason }) => {
                    assert_eq!(name, "request");
                    assert!(
                        reason.starts_with("one call holds at most 262144 bytes, got "),
                        "{reason}"
                    );
                }
                other => panic!("expected a refusal of request, got {other:?}"),
            }
        }
    }

    #[test]
    fn ids_follow_their_rule() {
        let workspace_reason = "a workspace id is 16 hexadecimal characters";
        for bad in [
            "0123456789abcde",
            "0123456789abcdef0",
            "0123456789ABCDEF",
            "0123456789abcdeg",
        ] {
            for operation in [
                json!({"op": "rename", "workspace": bad, "name": "n"}),
                json!({"op": "add", "workspace": bad, "entries": [{"kind": "note", "text": "t"}]}),
                json!({"op": "change", "workspace": bad, "entry": "e", "revision": 1, "seen": true}),
                json!({"op": "remove", "workspace": bad, "entry": "e", "revision": 1}),
                json!({"op": "discard", "workspace": bad}),
                json!({"op": "restore", "workspace": bad}),
            ] {
                refused(check_write(operation), "workspace", workspace_reason);
            }
            for operation in [
                json!({"op": "state", "workspace": bad}),
                json!({"op": "history", "workspace": bad}),
                json!({"op": "palette", "workspace": bad}),
            ] {
                refused(check_read(operation), "workspace", workspace_reason);
            }
            for operation in [
                json!({"op": "delete", "workspace": bad}),
                json!({"op": "palette_set", "workspace": bad, "palette": "lab-notes"}),
            ] {
                refused(
                    check_decide(write(operation)),
                    "workspace",
                    workspace_reason,
                );
            }
        }

        let entry_reason =
            format!("an entry id of workspace '{WS}' is that id, a hyphen and a number");
        for bad in [
            "fedcba9876543210-1".to_string(),
            WS.to_string(),
            format!("{WS}-"),
            format!("{WS}1"),
            format!("{WS}-1a"),
            format!("{WS}-12345678901"),
        ] {
            for operation in [
                json!({"op": "change", "workspace": WS, "entry": bad, "revision": 1, "seen": true}),
                json!({"op": "remove", "workspace": WS, "entry": bad, "revision": 1}),
            ] {
                refused(check_write(operation), "entry", &entry_reason);
            }
            refused(
                check_add(json!({"kind": "note", "text": "t", "on": bad})),
                "entries[0].on",
                &entry_reason,
            );
        }
        let good = format!("{WS}-1234567890");
        check_write(json!({"op": "remove", "workspace": WS, "entry": good, "revision": 1}))
            .unwrap();
        check_add(json!({"kind": "note", "text": "t", "on": good})).unwrap();
    }

    #[test]
    fn a_request_id_is_a_short_token() {
        let reason = "1 to 96 ASCII letters, digits, underscores or hyphens";
        let create = |id: &str| {
            serde_json::from_value::<WriteRequest>(
                json!({"request_id": id, "operation": {"op": "create", "name": "n"}}),
            )
            .unwrap()
            .check()
        };
        let long = "a".repeat(97);
        for bad in ["", "a b", "a.b", "é", long.as_str()] {
            refused(create(bad), "request_id", reason);
            refused(
                check_decide(
                    json!({"request_id": bad, "operation": {"op": "delete", "workspace": WS}}),
                ),
                "request_id",
                reason,
            );
        }
        create("A-z_09").unwrap();
        create(&"a".repeat(96)).unwrap();
    }

    #[test]
    fn a_label_is_at_most_200_bytes() {
        let labelled = |label: String| {
            let mut request = write(json!({"op": "delete", "workspace": WS}));
            request["label"] = json!(label);
            let decide = check_decide(request.clone());
            request["operation"] = json!({"op": "create", "name": "n"});
            let write = serde_json::from_value::<WriteRequest>(request)
                .unwrap()
                .check();
            [write, decide]
        };
        // 101 two-byte characters: the rule counts bytes.
        for result in labelled("é".repeat(101)) {
            refused(result, "label", "at most 200 bytes");
        }
        for result in labelled("é".repeat(100)) {
            result.unwrap();
        }
    }

    #[test]
    fn a_name_and_a_purpose_are_bounded() {
        let long_name = "n".repeat(201);
        for bad in ["", "   ", long_name.as_str()] {
            for operation in [
                json!({"op": "create", "name": bad}),
                json!({"op": "rename", "workspace": WS, "name": bad}),
            ] {
                refused(check_write(operation), "name", "1 to 200 bytes");
            }
        }
        let padded = format!("  {}  ", "n".repeat(200));
        check_write(json!({"op": "create", "name": padded})).unwrap();

        let long = "p".repeat(2_001);
        for operation in [
            json!({"op": "create", "name": "n", "purpose": long}),
            json!({"op": "rename", "workspace": WS, "purpose": long}),
        ] {
            refused(check_write(operation), "purpose", "at most 2000 bytes");
        }
        check_write(json!({"op": "create", "name": "n", "purpose": "p".repeat(2_000)})).unwrap();
    }

    #[test]
    fn the_text_of_an_entry_is_bounded() {
        let long = "x".repeat(12_001);
        let full = "x".repeat(12_000);
        let reason = "at most 12000 bytes";
        for (field, mut entry) in [
            ("excerpt", json!({"kind": "item", "target": "documents/p"})),
            ("note", json!({"kind": "pin", "target": "documents/p"})),
            ("text", json!({"kind": "note"})),
        ] {
            entry[field] = json!(long);
            refused(
                check_add(entry.clone()),
                &format!("entries[0].{field}"),
                reason,
            );
            entry[field] = json!(full);
            check_add(entry).unwrap();

            let mut change = json!({
                "op": "change", "workspace": WS, "entry": format!("{WS}-1"), "revision": 1,
            });
            change[field] = json!(long);
            refused(check_write(change.clone()), field, reason);
            change[field] = json!(full);
            check_write(change).unwrap();
        }
    }

    #[test]
    fn a_note_holds_some_text() {
        refused(
            check_add(json!({"kind": "note", "text": ""})),
            "entries[0].text",
            "a note holds some text",
        );
        refused(
            check_write(json!({
                "op": "change", "workspace": WS, "entry": format!("{WS}-1"), "revision": 1,
                "text": "",
            })),
            "text",
            "a note holds some text",
        );
    }

    #[test]
    fn a_rename_or_a_change_names_something() {
        refused(
            check_write(json!({"op": "rename", "workspace": WS})),
            "operation",
            "rename changes a name, a purpose or both, and this call names neither",
        );
        check_write(json!({"op": "rename", "workspace": WS, "purpose": ""})).unwrap();

        let change = json!({
            "op": "change", "workspace": WS, "entry": format!("{WS}-1"), "revision": 1,
        });
        refused(
            check_write(change.clone()),
            "operation",
            "change names no field",
        );
        for (field, value) in [
            ("excerpt", json!("")),
            ("note", json!("")),
            ("seen", json!(false)),
            ("text", json!("t")),
        ] {
            let mut one = change.clone();
            one[field] = value;
            check_write(one).unwrap();
        }
    }

    #[test]
    fn a_page_limit_is_one_to_five_hundred() {
        for op in ["state", "history", "proposals"] {
            let read = |limit: u32| check_read(json!({"op": op, "workspace": WS, "limit": limit}));
            for bad in [0, 501] {
                match read(bad) {
                    Err(HandlerError::InvalidLimit { limit, max }) => {
                        assert_eq!((limit, max), (bad, 500));
                    }
                    other => panic!("{op}: expected a refused limit, got {other:?}"),
                }
            }
            read(1).unwrap();
            read(500).unwrap();
        }
    }
}

//! What an overview call may ask, and the shapes it answers with (g11, s55).
//!
//! All pure. Each check runs before the first query, and each shape is made in
//! one place, so that the pass, the read and the size test cannot differ.

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{
    AFTER_BYTES, GROUP_BYTES, LINK_DEFAULT_LIMIT, LINK_MAX_LIMIT, MAX_STATES, NEVER_GROUPS,
    OVERVIEW_DEFAULT_LIMIT, OVERVIEW_MAX_LIMIT, STATE_BYTES,
};
use crate::db::crud::CollectionInfo;
use crate::dispatch::HandlerError;
use crate::home::rules::{valid_key, valid_time};
use crate::home::{FILES, FOLDERS, ROOT_KEY, STATES};

/// The id of the top of a database.
const TOP: &str = "top";
/// The first value of every cursor. A cursor of another shape gets another number.
const CURSOR_VERSION: u8 = 1;
/// The refusal of a cursor.
pub(super) const CURSOR_REFUSED: &str = "the cursor was not given for this group";

/// The parameters of one overview call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverviewParams {
    /// A folder or file of the map by its id, or a collection by its name. None
    /// is the top of the database.
    pub group: Option<String>,
    /// The most children in the page.
    pub limit: Option<u32>,
    /// The cursor of the page before.
    pub after: Option<String>,
    /// The most relations in `links`.
    pub link_limit: Option<u32>,
    /// Keeps files in these states, and folders that hold such a file.
    pub state: Option<Vec<String>>,
    /// Set by the service from the transport, never read from a request (g11).
    #[serde(skip)]
    pub starts_pass: bool,
}

/// What a call opens.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Group {
    Top,
    /// The key of a folder. The home folder is [`Group::Top`].
    Folder(String),
    /// The key of a mapped file.
    File(String),
    /// The name of a collection. Whether it exists is not checked here.
    Collection(String),
}

impl Group {
    /// The group that `text` names, or `None` for an id that is not of the map.
    fn parse(text: &str) -> Option<Self> {
        match text.split_once('/') {
            None if text == TOP => Some(Self::Top),
            None => Some(Self::Collection(text.into())),
            Some((FOLDERS, ROOT_KEY)) => Some(Self::Top),
            Some((FOLDERS, key)) if valid_key(key) => Some(Self::Folder(key.into())),
            Some((FILES, key)) if valid_key(key) => Some(Self::File(key.into())),
            Some(_) => None,
        }
    }

    /// The id this group has in a reply and in a cursor.
    pub(crate) fn id(&self) -> String {
        match self {
            Self::Top => TOP.into(),
            Self::Folder(key) => format!("{FOLDERS}/{key}"),
            Self::File(key) => format!("{FILES}/{key}"),
            Self::Collection(name) => name.clone(),
        }
    }

    fn holds(&self, part: Part) -> bool {
        match self {
            Self::Top => matches!(part, Part::Folders | Part::Files | Part::Collections),
            Self::Folder(_) => matches!(part, Part::Folders | Part::Files),
            Self::File(_) => matches!(part, Part::Symbols | Part::Passages | Part::Figures),
            Self::Collection(_) => part == Part::Rows,
        }
    }
}

/// One kind of child. The children of a group come one part after the other.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Part {
    Folders,
    Files,
    Collections,
    Symbols,
    Passages,
    Figures,
    Rows,
}

impl Part {
    /// Whether children of this part can be ordered by `at`: a name or a key as
    /// text, or a line, a position or a page as a whole number.
    fn orders_by(self, at: &Value) -> bool {
        match self {
            Self::Folders | Self::Files | Self::Collections | Self::Rows => at.is_string(),
            // Null is the place of a row without one, or with one that is no whole
            // number. A figure from a picture file is stored without a page.
            Self::Symbols | Self::Passages | Self::Figures => {
                at.is_u64() || at.is_i64() || at.is_null()
            }
        }
    }
}

/// A position in the stated order: the part, the value it is ordered by, and the
/// row's key.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cursor {
    pub part: Part,
    pub at: Value,
    pub key: String,
}

impl Cursor {
    pub(crate) fn encode(&self, group: &Group) -> String {
        let list = json!([CURSOR_VERSION, group.id(), self.part, self.at, self.key]);
        URL_SAFE_NO_PAD.encode(list.to_string())
    }

    /// The position in `text`, or `None` when it is not one of `group`.
    ///
    /// It is not signed. A caller can write one, and reaches with it only the
    /// rows of a group that it can open anyway: every value is a bind variable.
    pub(crate) fn decode(text: &str, group: &Group) -> Option<Self> {
        let list = URL_SAFE_NO_PAD.decode(text).ok()?;
        let (version, id, part, at, key): (u8, String, Part, Value, String) =
            serde_json::from_slice(&list).ok()?;
        (version == CURSOR_VERSION && id == group.id() && group.holds(part) && part.orders_by(&at))
            .then_some(Self { part, at, key })
    }
}

/// A call whose parameters were checked.
#[derive(Debug)]
pub(crate) struct Asked {
    pub group: Group,
    pub limit: usize,
    pub link_limit: usize,
    pub after: Option<Cursor>,
    pub states: Option<Vec<String>>,
}

/// Check the parameters, before any query. A request may be 16 MiB, so each text
/// is measured first, and one that is too long is not repeated in the refusal.
pub(crate) fn check(params: &OverviewParams) -> Result<Asked, HandlerError> {
    let invalid = |name: &str, reason: String| HandlerError::InvalidParameter {
        name: name.into(),
        reason,
    };
    let limit = params.limit.unwrap_or(OVERVIEW_DEFAULT_LIMIT);
    if !(1..=OVERVIEW_MAX_LIMIT).contains(&limit) {
        return Err(HandlerError::InvalidLimit {
            limit,
            max: OVERVIEW_MAX_LIMIT,
        });
    }
    let link_limit = params.link_limit.unwrap_or(LINK_DEFAULT_LIMIT);
    if !(1..=LINK_MAX_LIMIT).contains(&link_limit) {
        return Err(invalid(
            "link_limit",
            format!("link_limit is 1 to {LINK_MAX_LIMIT} and this call names {link_limit}"),
        ));
    }
    for (name, given, most) in [
        ("group", &params.group, GROUP_BYTES),
        ("after", &params.after, AFTER_BYTES),
    ] {
        if let Some(bytes) = given.as_ref().map(String::len).filter(|n| *n > most) {
            return Err(invalid(
                name,
                format!("{name} is at most {most} bytes and this one holds {bytes}"),
            ));
        }
    }
    let group = Group::parse(params.group.as_deref().unwrap_or(TOP)).ok_or_else(|| {
        invalid(
            "group",
            format!("a group is {FOLDERS}/KEY, {FILES}/KEY or a collection name"),
        )
    })?;
    if let Some(states) = &params.state {
        if states.len() > MAX_STATES || states.iter().any(|state| state.len() > STATE_BYTES) {
            return Err(invalid(
                "state",
                format!("state holds 1 to {MAX_STATES} values of at most {STATE_BYTES} bytes each"),
            ));
        }
        if states.is_empty() || states.iter().any(|state| !STATES.contains(&state.as_str())) {
            return Err(invalid(
                "state",
                format!("state is one or more of {}", STATES.join(", ")),
            ));
        }
        if matches!(group, Group::File(_) | Group::Collection(_)) {
            return Err(invalid(
                "state",
                "state keeps files of the home map, and this group holds none".into(),
            ));
        }
    }
    let after = match &params.after {
        None => None,
        Some(text) => Some(
            Cursor::decode(text, &group).ok_or_else(|| invalid("after", CURSOR_REFUSED.into()))?,
        ),
    };
    Ok(Asked {
        group,
        limit: limit as usize,
        link_limit: link_limit as usize,
        after,
        states: params.state.clone(),
    })
}

/// Whether a collection may be shown as a group. A name that starts with `_` is
/// ArangoDB's own, and one that starts with `hades_` is bookkeeping.
pub(crate) fn may_be_group(name: &str, is_edge: bool) -> bool {
    !is_edge
        && !name.starts_with('_')
        && !name.starts_with("hades_")
        && !NEVER_GROUPS.contains(&name)
}

pub(super) fn is_edge(collection: &CollectionInfo) -> bool {
    collection.collection_type != CollectionInfo::DOCUMENT_TYPE
}

/// The bytes of a value inside a tool result: MCP sends the envelope as one text,
/// so it is JSON written inside a JSON string.
pub(super) fn sent(value: &Value) -> usize {
    Value::String(value.to_string()).to_string().len() - 2
}

/// The numbers of one folder, which cover everything below it.
///
/// One list, so that adding two of them cannot leave a number out.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counts(pub [u64; 16]);

impl Counts {
    /// Folders below that are present.
    pub const FOLDERS: usize = 0;
    /// Every file row below, `gone` ones too, so the four states add up to it.
    pub const FILES: usize = 1;
    pub const BYTES: usize = 2;
    /// Folders below that are present and that the mapper did not look into.
    pub const CLOSED: usize = 3;
    pub const MAPPED: usize = 4;
    pub const CURRENT: usize = 5;
    pub const DRIFTED: usize = 6;
    pub const GONE: usize = 7;
    pub const CODE: usize = 8;
    pub const DOCUMENT: usize = 9;
    pub const UNROUTED: usize = 10;
    pub const DOCUMENTS: usize = 11;
    pub const CODE_FILES: usize = 12;
    /// Rows of `chunks` and of `codebase_chunks`.
    pub const PASSAGES: usize = 13;
    pub const SYMBOLS: usize = 14;
    pub const FIGURES: usize = 15;

    /// Add `other`. A number that no longer fits stays at the largest one: a
    /// damaged size must not stop a pass.
    pub fn add(&mut self, other: &Self) {
        for (sum, more) in self.0.iter_mut().zip(other.0) {
            *sum = sum.saturating_add(more);
        }
    }

    /// The one shape that is stored and sent.
    pub fn to_json(&self) -> Value {
        let n = &self.0;
        json!({
            "folders": n[Self::FOLDERS],
            "files": n[Self::FILES],
            "bytes": n[Self::BYTES],
            "closed": n[Self::CLOSED],
            "state": {
                "mapped": n[Self::MAPPED],
                "current": n[Self::CURRENT],
                "drifted": n[Self::DRIFTED],
                "gone": n[Self::GONE],
            },
            "route": {
                "code": n[Self::CODE],
                "document": n[Self::DOCUMENT],
                "unrouted": n[Self::UNROUTED],
            },
            "documents": n[Self::DOCUMENTS],
            "code_files": n[Self::CODE_FILES],
            "passages": n[Self::PASSAGES],
            "symbols": n[Self::SYMBOLS],
            "figures": n[Self::FIGURES],
        })
    }

    /// Where [`Self::to_json`] puts each number.
    const PLACES: [&str; 16] = [
        "folders",
        "files",
        "bytes",
        "closed",
        "state.mapped",
        "state.current",
        "state.drifted",
        "state.gone",
        "route.code",
        "route.document",
        "route.unrouted",
        "documents",
        "code_files",
        "passages",
        "symbols",
        "figures",
    ];

    /// The numbers of a stored value as a list, for a query. It gives nothing else
    /// that may stand there, so a response has a known size.
    pub(crate) fn aql(stored: &str) -> String {
        let numbers = Self::PLACES.map(|place| number_aql(&format!("{stored}.{place}")));
        format!("[{}]", numbers.join(", "))
    }

    /// The counts from the list of [`Self::aql`], `None` when a number is missing.
    pub(crate) fn from_list(numbers: &Value) -> Option<Self> {
        let mut counts = Self::default();
        for (at, number) in counts.0.iter_mut().enumerate() {
            *number = numbers.get(at)?.as_u64()?;
        }
        Some(counts)
    }
}

/// A stored value in a query when it is a number, and null when it is not. A text
/// of any length may stand there, and one that is too long fails the whole read.
pub(super) fn number_aql(value: &str) -> String {
    format!("IS_NUMBER({value}) ? {value} : null")
}

/// A folder as a child. `present` is shown only when it is false.
///
/// A closed folder shows its reason and never counts: the summary has no row for
/// it, and one from before it was closed would say nothing about it now.
pub(crate) fn folder_child(
    key: &str,
    name: &str,
    present: bool,
    closed: Option<&str>,
    counts: Option<&Counts>,
) -> Value {
    let mut child = json!({"id": format!("{FOLDERS}/{key}"), "kind": "folder", "name": name});
    if !present {
        child["present"] = json!(false);
    }
    if let Some(reason) = closed {
        child["closed"] = json!(reason);
    } else if let Some(counts) = counts {
        child["counts"] = counts.to_json();
    }
    child
}

/// A file as a child, from a row of the page query, which bounds each text.
///
/// Only a time in the one shape is shown: it has 30 bytes, and another text could
/// take seven times that as MCP sends it.
pub(crate) fn file_child(row: &Value) -> Value {
    let key = row["key"].as_str().unwrap_or_default();
    let mut child = json!({
        "id": format!("{FILES}/{key}"),
        "kind": "file",
        "name": row["name"],
        "state": row["state"],
        "route": row["route"],
        "size": row["size"],
    });
    if row["mtime"].as_str().is_some_and(valid_time) {
        child["mtime"] = row["mtime"].clone();
    }
    if row["link"] == true {
        child["link"] = json!(true);
    }
    child
}

/// Add what a file was read into, and what that holds now.
pub(crate) fn add_reading(child: &mut Value, id: &str, [passages, symbols, figures]: [u64; 3]) {
    child["reading"] = json!(id);
    child["counts"] = json!({"passages": passages, "symbols": symbols, "figures": figures});
}

/// `place` and `groups` from the groups above, top first, each an id and a name.
pub(crate) fn place_json(above: &[(String, String)]) -> (Value, Value) {
    let place = above.iter().map(|(id, _)| json!(id)).collect();
    let groups: Map<String, Value> = above
        .iter()
        .map(|(id, name)| (id.clone(), json!({"name": name})))
        .collect();
    (place, Value::Object(groups))
}

#[cfg(test)]
mod tests {
    use super::super::{
        CHILD_BYTES, LINKS_BYTES, NEVER_GROUPS, OVERVIEW_MAX_LIMIT, PLACE_GROUPS, REPLY_BYTES,
    };
    use super::*;
    use crate::dispatch::DaemonResponse;
    use crate::home::CLOSED_REASONS;

    const KEY: &str = "0123456789abcdef0123456789abcdef";

    fn asked(params: Value) -> Result<Asked, HandlerError> {
        check(&serde_json::from_value(params).unwrap())
    }

    fn refusal(params: Value) -> String {
        asked(params).unwrap_err().to_string()
    }

    fn folder() -> Group {
        Group::Folder(KEY.into())
    }

    fn cursor(part: Part, at: Value) -> Cursor {
        Cursor {
            part,
            at,
            key: KEY.into(),
        }
    }

    #[test]
    fn each_refusal_has_its_text() {
        let file = format!("home_files/{KEY}");
        let not_an_id = "invalid parameter 'group': a group is home_folders/KEY, home_files/KEY or a collection name";
        let states =
            "invalid parameter 'state': state is one or more of mapped, current, drifted, gone";
        let long_states =
            "invalid parameter 'state': state holds 1 to 4 values of at most 16 bytes each";
        let no_files = "invalid parameter 'state': state keeps files of the home map, and this group holds none";
        let not_given = "invalid parameter 'after': the cursor was not given for this group";
        for (params, text) in [
            (json!({"limit": 0}), "limit must be 1..=500, got 0"),
            (json!({"limit": 501}), "limit must be 1..=500, got 501"),
            (
                json!({"link_limit": 0}),
                "invalid parameter 'link_limit': link_limit is 1 to 200 and this call names 0",
            ),
            (
                json!({"link_limit": 201}),
                "invalid parameter 'link_limit': link_limit is 1 to 200 and this call names 201",
            ),
            (
                json!({"group": "g".repeat(601)}),
                "invalid parameter 'group': group is at most 600 bytes and this one holds 601",
            ),
            (json!({"group": "home_folders/x"}), not_an_id),
            (json!({"group": "home_files/root"}), not_an_id),
            (json!({"group": format!("documents/{KEY}")}), not_an_id),
            (json!({"group": format!("{file}/x")}), not_an_id),
            (json!({"state": []}), states),
            (json!({"state": ["mapped", "new"]}), states),
            (json!({"state": vec!["gone"; 5]}), long_states),
            (json!({"state": ["m".repeat(17)]}), long_states),
            (json!({"state": ["gone"], "group": file}), no_files),
            (json!({"state": ["gone"], "group": "documents"}), no_files),
            (
                json!({"after": "a".repeat(4097)}),
                "invalid parameter 'after': after is at most 4096 bytes and this one holds 4097",
            ),
            (json!({"after": ""}), not_given),
            (json!({"after": "folders:x"}), not_given),
        ] {
            assert_eq!(refusal(params.clone()), text, "{params}");
        }
    }

    #[test]
    fn the_largest_values_are_accepted_and_the_defaults_are_stated() {
        let asked_for = asked(json!({
            "group": "g".repeat(600), "limit": 500, "link_limit": 200
        }))
        .unwrap();
        assert_eq!(asked_for.group, Group::Collection("g".repeat(600)));
        assert_eq!((asked_for.limit, asked_for.link_limit), (500, 200));
        let states = json!(["mapped", "current", "drifted", "gone"]);
        let asked_for = asked(json!({"state": states})).unwrap();
        assert_eq!(json!(asked_for.states), states);
        let asked_for = asked(json!({})).unwrap();
        assert_eq!((asked_for.limit, asked_for.link_limit), (100, 50));
        assert_eq!((asked_for.after, asked_for.states), (None, None));
    }

    #[test]
    fn the_top_has_three_names() {
        for params in [
            json!({}),
            json!({"group": "top"}),
            json!({"group": "home_folders/root"}),
        ] {
            assert_eq!(asked(params.clone()).unwrap().group, Group::Top, "{params}");
        }
        for group in [folder(), Group::File(KEY.into())] {
            assert_eq!(asked(json!({"group": group.id()})).unwrap().group, group);
        }
    }

    #[test]
    fn a_cursor_round_trips_for_every_part() {
        let longest = json!("\u{1}".repeat(255));
        let file = Group::File(KEY.into());
        let collection = Group::Collection("notes_nodes".into());
        for (group, part, at) in [
            (Group::Top, Part::Folders, longest.clone()),
            (Group::Top, Part::Files, longest.clone()),
            (Group::Top, Part::Collections, longest.clone()),
            (folder(), Part::Folders, longest.clone()),
            (folder(), Part::Files, longest),
            (file.clone(), Part::Symbols, json!(12)),
            (file.clone(), Part::Passages, json!(0)),
            (file.clone(), Part::Figures, json!(3)),
            // A figure that is a file of its own has no page.
            (file, Part::Figures, Value::Null),
            (collection, Part::Rows, json!("a-b")),
        ] {
            let given = cursor(part, at);
            let text = given.encode(&group);
            assert!(text.len() <= 4096, "{} bytes", text.len());
            assert_eq!(Cursor::decode(&text, &group), Some(given.clone()));
            let asked_for = asked(json!({"group": group.id(), "after": text})).unwrap();
            assert_eq!(asked_for.after, Some(given));
        }
    }

    #[test]
    fn a_cursor_of_another_group_is_refused() {
        let text = cursor(Part::Folders, json!("a")).encode(&folder());
        assert!(Cursor::decode(&text, &folder()).is_some());
        for group in [
            Group::Top,
            Group::Folder("f".repeat(32)),
            Group::File(KEY.into()),
            Group::Collection("notes_nodes".into()),
        ] {
            assert_eq!(Cursor::decode(&text, &group), None, "{group:?}");
            assert_eq!(
                refusal(json!({"group": group.id(), "after": text})),
                "invalid parameter 'after': the cursor was not given for this group"
            );
        }
    }

    #[test]
    fn a_cursor_that_was_changed_is_refused() {
        let id = folder().id();
        let encode = |list: Value| URL_SAFE_NO_PAD.encode(list.to_string());
        let good = encode(json!([1, id, "files", "a", KEY]));
        assert!(Cursor::decode(&good, &folder()).is_some());
        for list in [
            json!([2, id, "files", "a", KEY]),
            json!([1, id, "nothing", "a", KEY]),
            // A part that this kind of group does not hold.
            json!([1, id, "symbols", 1, KEY]),
            json!([1, id, "files", 1, KEY]),
            json!([1, id, "files", null, KEY]),
            json!([1, id, "files", ["a"], KEY]),
            json!([1, id, "files", "a", 1]),
            json!([1, id, "files", "a"]),
            json!([1, id, "files", "a", KEY, "x"]),
            json!({"part": "files"}),
        ] {
            assert_eq!(
                Cursor::decode(&encode(list.clone()), &folder()),
                None,
                "{list}"
            );
        }
        let file = Group::File(KEY.into());
        for at in [json!("1"), json!(1.5), json!([1]), json!(true)] {
            let list = json!([1, file.id(), "passages", at, KEY]);
            assert_eq!(Cursor::decode(&encode(list.clone()), &file), None, "{list}");
        }
        for text in [&good[1..], &good[..good.len() - 2], &format!("{good}=")] {
            assert_eq!(Cursor::decode(text, &folder()), None, "{text}");
        }
    }

    #[test]
    fn a_request_cannot_ask_for_a_pass() {
        for value in [true, false] {
            let request = json!({"starts_pass": value});
            assert!(serde_json::from_value::<OverviewParams>(request).is_err());
        }
        let params: OverviewParams = serde_json::from_value(json!({})).unwrap();
        assert!(!params.starts_pass);
    }

    #[test]
    fn counts_have_one_shape() {
        let counts = Counts(std::array::from_fn(|n| n as u64 + 1));
        assert_eq!(
            counts.to_json(),
            json!({
                "folders": 1, "files": 2, "bytes": 3, "closed": 4,
                "state": {"mapped": 5, "current": 6, "drifted": 7, "gone": 8},
                "route": {"code": 9, "document": 10, "unrouted": 11},
                "documents": 12, "code_files": 13, "passages": 14, "symbols": 15, "figures": 16
            })
        );
        let stored = counts.to_json();
        let mut list = Value::from_iter(Counts::PLACES.map(|place| {
            let place = format!("/{}", place.replace('.', "/"));
            stored.pointer(&place).unwrap().clone()
        }));
        assert_eq!(Counts::from_list(&list), Some(counts));
        assert!(
            Counts::aql("s.counts")
                .starts_with("[IS_NUMBER(s.counts.folders) ? s.counts.folders : null, IS_NUMBER(")
        );
        list[8] = Value::Null;
        assert_eq!(Counts::from_list(&list), None);
        assert_eq!(Counts::from_list(&Value::Null), None);
    }

    #[test]
    fn a_file_child_shows_what_is_known() {
        let time = "2026-12-24T10:11:12.123456789Z";
        let row = json!({
            "key": KEY, "name": "a.md", "state": "current", "route": "document",
            "size": 7, "mtime": time, "link": false, "reading": "documents/a"
        });
        let mut child = file_child(&row);
        let id = format!("home_files/{KEY}");
        let mut expected = json!({
            "id": id, "kind": "file", "name": "a.md", "state": "current",
            "route": "document", "size": 7, "mtime": time
        });
        // The reading is not shown before its document was found.
        assert_eq!(child, expected);
        add_reading(&mut child, "documents/a", [3, 0, 1]);
        expected["reading"] = json!("documents/a");
        expected["counts"] = json!({"passages": 3, "symbols": 0, "figures": 1});
        assert_eq!(child, expected);

        let mut row = row;
        row["link"] = json!(true);
        for mtime in [Value::Null, json!("yesterday")] {
            row["mtime"] = mtime;
            assert_eq!(
                file_child(&row),
                json!({
                    "id": id, "kind": "file", "name": "a.md", "state": "current",
                    "route": "document", "size": 7, "link": true
                })
            );
        }
    }

    /// The largest file child, from the worst value of each field: a name as long
    /// as the query lets through, and a reading with the longest key there is.
    #[test]
    fn the_largest_file_child_fits_its_limit() {
        let name = costliest().to_string().repeat(255);
        let mut largest = 0;
        for size in [json!(u64::MAX), json!(-f64::MAX), json!(f64::MIN_POSITIVE)] {
            let mut child = file_child(&json!({
                "key": KEY, "name": name, "state": "drifted", "route": "unrouted",
                "size": size, "mtime": "2026-12-24T10:11:12.123456789Z", "link": true
            }));
            add_reading(
                &mut child,
                &format!("codebase_files/{}", "k".repeat(254)),
                [u64::MAX; 3],
            );
            for field in ["mtime", "link", "reading", "counts"] {
                assert!(child.get(field).is_some(), "{field}");
            }
            largest = largest.max(sent(&child));
        }
        println!("the largest file child is {largest} bytes");
        assert!(largest <= CHILD_BYTES, "{largest} bytes");
    }

    #[test]
    fn a_sum_that_is_too_large_stays_at_the_largest_number() {
        let mut counts = Counts([u64::MAX - 1; 16]);
        counts.add(&Counts([1; 16]));
        assert_eq!(counts, Counts([u64::MAX; 16]));
        counts.add(&Counts([1; 16]));
        assert_eq!(counts, Counts([u64::MAX; 16]));
    }

    #[test]
    fn a_folder_child_shows_what_is_known() {
        let id = format!("home_folders/{KEY}");
        let counts = Counts::default();
        assert_eq!(
            folder_child(KEY, "a", true, None, Some(&counts)),
            json!({"id": id, "kind": "folder", "name": "a", "counts": counts.to_json()})
        );
        assert_eq!(
            folder_child(KEY, "a", false, None, None),
            json!({"id": id, "kind": "folder", "name": "a", "present": false})
        );
        // A row from before the folder was closed says nothing about it now.
        assert_eq!(
            folder_child(KEY, "a", true, Some("hidden"), Some(&counts)),
            json!({"id": id, "kind": "folder", "name": "a", "closed": "hidden"})
        );
    }

    #[test]
    fn a_place_is_its_ids_in_order_and_each_id_has_its_name() {
        let above = [
            ("top", "laptop_kb"),
            ("home_folders/b", "x"),
            ("home_folders/a", "x"),
        ]
        .map(|(id, name)| (id.to_string(), name.to_string()));
        let (place, groups) = place_json(&above);
        assert_eq!(place, json!(["top", "home_folders/b", "home_folders/a"]));
        assert_eq!(
            groups,
            json!({
                "top": {"name": "laptop_kb"},
                "home_folders/a": {"name": "x"},
                "home_folders/b": {"name": "x"}
            })
        );
    }

    #[test]
    fn bookkeeping_and_vectors_are_never_groups() {
        for name in [
            "hades_schema",
            "hades_nav_groups",
            "hades_nav_links",
            "hades_ws_entries",
            "_graphs",
        ]
        .iter()
        .chain(NEVER_GROUPS)
        {
            assert!(!may_be_group(name, false), "{name}");
        }
        for name in ["notes_nodes", "documents"] {
            assert!(may_be_group(name, false), "{name}");
            assert!(!may_be_group(name, true), "{name} as an edge collection");
        }
    }

    /// The character that takes the most room for each byte of a name.
    fn costliest() -> char {
        (1..=0x7f)
            .map(char::from)
            .filter(|c| *c != '/')
            .chain(['\u{e9}', '\u{2028}', '\u{1f5c2}'])
            .max_by_key(|c| sent(&json!(c.to_string().repeat(12 / c.len_utf8()))))
            .unwrap()
    }

    #[test]
    fn the_largest_page_fits_one_reply() {
        let costliest = costliest();
        assert_eq!(costliest.len_utf8(), 1);
        assert_eq!(sent(&json!(costliest.to_string())), sent(&json!("\u{1}")));
        let name = |bytes: usize| costliest.to_string().repeat(bytes);

        // The longest form of a child, of all the forms there are.
        let full = Counts([u64::MAX; 16]);
        let mut children = Vec::new();
        for present in [true, false] {
            for counts in [None, Some(&full)] {
                children.push(folder_child(KEY, &name(255), present, None, counts));
                for reason in CLOSED_REASONS {
                    children.push(folder_child(KEY, &name(255), present, Some(reason), counts));
                }
            }
        }
        // A reason that nobody writes, as long as the query lets it through.
        let reason = name(super::super::overview_aql::CLOSED_CHARS);
        children.push(folder_child(KEY, &name(255), false, Some(&reason), None));
        for child in &children {
            assert!(sent(child) <= CHILD_BYTES, "{} bytes", sent(child));
        }
        let child = children.into_iter().max_by_key(sent).unwrap();

        // The top, and then 4,096 bytes of path: as many groups as it can hold,
        // or as few.
        let above = |groups: usize, bytes: usize| -> Vec<(String, String)> {
            std::iter::once(("top".to_string(), name(128)))
                .chain((0..groups).map(|n| (format!("home_folders/{n:032x}"), name(bytes))))
                .collect()
        };
        for above in [above(PLACE_GROUPS, 1), above(16, 255)] {
            let (place, groups) = place_json(&above);
            let mut group = child.clone();
            group["place"] = place;
            let reply = json!({
                "database": name(128),
                "grouping": "map",
                "summary": {
                    "revision": u64::MAX,
                    "computed_at": "2026-12-24T18:03:11.123456789Z",
                    "stale": false,
                    "reason": name(200)
                },
                "group": group,
                "groups": groups,
                "children": vec![&child; OVERVIEW_MAX_LIMIT as usize],
                "children_total": u64::MAX,
                "order": "folders, then files, then collections, each by name",
                "more": "A".repeat(4096),
                "links": "A".repeat(LINKS_BYTES),
                "links_total": u64::MAX
            });
            let envelope = serde_json::to_value(DaemonResponse::ok(reply)).unwrap();
            let bytes = sent(&envelope);
            println!(
                "{} groups above: {bytes} bytes, a child {}",
                above.len(),
                sent(&child)
            );
            assert!(bytes < REPLY_BYTES, "{bytes} bytes");
        }
        assert_eq!(REPLY_BYTES, 2 * 1024 * 1024);
    }
}

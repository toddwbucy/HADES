//! The AQL statements of the overview (g11, s55). `overview.rs` runs them.
//!
//! Each one bounds every stored value that it returns, and takes every value of a
//! request or of a stored row as a bind variable.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use super::model::{Asked, Counts, Cursor, Group, number_aql};
use super::pass::{
    CODE_FILES, DOCUMENTS, KEY_SHAPE, PARENT_CHARS, Query, READINGS, reading_aql, revision_number,
    state_fields,
};
use super::{GROUPS, HEAD, RESPONSE_BYTES, RESPONSE_ROWS, WATCHED};
use crate::home::{FILES, FOLDERS, MAX_NAME_BYTES, ROOT_KEY, STATES};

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
pub(super) const CLIMB_STEP: usize = 16;

// The longest row of a page. A character takes at most six bytes of JSON, and
// 1,024 bytes hold a key, 16 counts of at most 24 bytes, the field names and the
// rest.
const _: () = assert!(
    RESPONSE_ROWS as usize * (6 * (NAME_CHARS + CLOSED_CHARS + TIME_CHARS + READING_CHARS) + 1_024)
        < RESPONSE_BYTES
);

/// The collections that the statements of a call may name.
pub(super) struct Held {
    pub(super) watched: Vec<&'static str>,
    pub(super) groups: bool,
    pub(super) links: bool,
}

impl Held {
    pub(super) fn has(&self, name: &str) -> bool {
        self.watched.contains(&name)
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

/// The key that the children of this group have as their parent.
pub(super) fn home_key(group: &Group) -> &str {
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

#[cfg(test)]
mod tests {
    use super::super::model::{Part, check};
    use super::super::pass::assert_binds;
    use super::*;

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
}

//! The AQL statements of the overview (g11, s55). `overview.rs` runs them.
//!
//! Each one bounds every stored value that it returns, and takes every value of a
//! request or of a stored row as a bind variable.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use super::model::{Asked, Counts, Cursor, Group, Part, number_aql};
use super::pass::{
    CODE_FILES, DOCUMENTS, KEY_SHAPE, PARENT_CHARS, Query, READINGS, reading_aql, revision_number,
    state_fields,
};
use super::{GROUPS, HEAD, OVERVIEW_MAX_LIMIT, RESPONSE_BYTES, RESPONSE_ROWS, SCAN_ROWS, WATCHED};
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
/// The characters that are read of the name of a symbol, a figure or a row.
pub(super) const TITLE_CHARS: usize = 200;
/// The characters that are read of the kind of a symbol. The longest known kind
/// has fewer than half as many.
pub(super) const KIND_CHARS: usize = 32;
/// The largest whole number up to which a double holds each one.
pub(super) const MOST_WHOLE: i64 = (1 << 53) - 1;
/// How many folders up one query climbs. Most home folders are less deep.
pub(super) const CLIMB_STEP: usize = 16;

// The longest row of a page. A character takes at most six bytes of JSON, and
// 1,024 bytes hold a key, 16 counts of at most 24 bytes, the field names and the
// rest.
const _: () = assert!(
    RESPONSE_ROWS as usize * (6 * (NAME_CHARS + CLOSED_CHARS + TIME_CHARS + READING_CHARS) + 1_024)
        < RESPONSE_BYTES
);
// A page of a collection comes as one value: a name and a key of at most 254
// bytes for each row, the field names, and the last key.
const _: () = assert!(
    (OVERVIEW_MAX_LIMIT as usize + 1) * (6 * TITLE_CHARS + 254 + 32) + 1_024 < RESPONSE_BYTES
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

/// The last query of a try: what `verdict` in `overview.rs` compares with the first one.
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
///
/// `holds` is what the file was read into and how much of it there is, null when
/// it was not read or when that document or code file is gone.
pub(super) fn group_query(held: &Held, asked: &Asked) -> Query {
    let states = asked.states.is_some();
    // A file and a collection hold no folder and no file.
    let is_folder = matches!(asked.group, Group::Top | Group::Folder(_));
    let head = if held.groups {
        format!(
            "FIRST(FOR h IN {GROUPS} FILTER h._key == \"{HEAD}\" RETURN {{{}}})",
            head_fields()
        )
    } else {
        "null".into()
    };
    let stored = if held.groups && is_folder {
        format!("DOCUMENT(CONCAT(\"{GROUPS}/\", head.current, \"_\", @folder))")
    } else {
        "null".into()
    };
    let is_file = matches!(asked.group, Group::File(_)) && held.has(FILES);
    let own = if is_folder {
        format!(
            "FIRST(FOR d IN {FOLDERS} FILTER d._key == @folder RETURN {{\
               parent: LEFT(d.parent, {PARENT_CHARS}), {}}})",
            folder_fields()
        )
    } else if is_file {
        format!(
            "FIRST(FOR d IN {FILES} FILTER d._key == @folder {} LET key = d._key RETURN {{\
               key, parent: LEFT(d.parent, {PARENT_CHARS}), \
               name: LEFT(d.name, {NAME_CHARS}), {}}})",
            known_state(),
            file_fields(held.has(READINGS))
        )
    } else {
        "null".into()
    };
    let holds = if is_file {
        format!(
            "FIRST(FOR id IN [own.reading] {})",
            held_by_id(&held.watched)
        )
    } else {
        "null".into()
    };
    let folders = match (states, held.groups) {
        _ if !is_folder => "0".into(),
        (false, _) => format!("LENGTH({} RETURN 1)", inside(FOLDERS)),
        (true, true) => format!(
            "LENGTH({} {} {HOLDS_STATE} RETURN 1)",
            inside(FOLDERS),
            in_summary("head.current")
        ),
        // Without a summary the call is refused.
        (true, false) => "0".into(),
    };
    let files = if !is_folder || !held.has(FILES) {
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
        "LET head = {head} LET stored = {stored} LET own = {own} LET holds = {holds} \
         RETURN {{{}, head, own, holds, counts: {}, folders: {folders}, files: {files}}}",
        state_fields(&held.watched),
        Counts::aql("stored.counts")
    );
    let mut bind = json!({});
    if aql.contains("@folder") {
        bind["folder"] = json!(home_key(&asked.group));
    }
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
/// `at` is the variable that the query also sorts by, and never the stored field:
/// a cut name, or a number that was checked. So two long names that are cut to one
/// text are told apart by their keys, and a name that was cut is found again by
/// the text in the cursor. Both filters are needed: the server can find two
/// different names neither smaller nor larger, and then too the key decides, in
/// the sort and here.
fn behind(at: &str, after: Option<&Cursor>, bind: &mut Map<String, Value>) -> String {
    let Some(cursor) = after else {
        return String::new();
    };
    bind.insert("at".into(), cursor.at.clone());
    bind.insert("key".into(), json!(cursor.key));
    format!("FILTER {at} >= @at FILTER {at} > @at OR d._key > @key")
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
    let behind = behind("name", after, &mut bind);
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
    let behind = behind("name", after, &mut bind);
    let mut in_states = "";
    if let Some(states) = states {
        bind.insert("states".into(), json!(states));
        in_states = "FILTER state IN @states";
    }
    let aql = format!(
        "{} LET name = LEFT(d.name, {NAME_CHARS}) {behind} {} {in_states} \
         SORT name, d._key LIMIT @n LET key = d._key RETURN {{key, name, {}}}",
        inside(FILES),
        known_state(),
        file_fields(readings)
    );
    (aql, Value::Object(bind))
}

/// What the documents and code files with these ids hold now. An id that names no
/// row gives none.
pub(super) fn readings_query(held: &[&str], ids: &BTreeSet<&str>) -> Query {
    (
        format!("FOR id IN @ids {}", held_by_id(held)),
        json!({"ids": ids}),
    )
}

/// The end of a loop over ids of documents and code files.
fn held_by_id(held: &[&str]) -> String {
    let (targets, holds) = reading_aql(held, "id");
    format!("{targets} FILTER d != null OR c != null RETURN [id, {holds}]")
}

/// What the file `d` was read into, null when nothing was.
///
/// A file is read into one row. If a damaged map has more than one edge for it,
/// the first by key counts, wherever the file is shown: so the reading of a child
/// is the one that opens.
///
/// It needs `key`, the key of `d`, before it. A loop inside another one that reads
/// a field of its row can make the server load all of that row.
fn reading_of(readings: bool) -> String {
    if !readings {
        return "null".into();
    }
    format!(
        "FIRST(FOR e IN {READINGS} FILTER e._from == CONCAT(\"{FILES}/\", key) \
         SORT e._key LIMIT 1 RETURN LEFT(e._to, {READING_CHARS}))"
    )
}

/// What is read of a file besides its key and its name. It needs `key` and
/// [`known_state`] before it.
fn file_fields(readings: bool) -> String {
    format!(
        "state, route: d.route IN [\"code\", \"document\"] ? d.route : \"unrouted\", \
         size: IS_NUMBER(d.size) ? d.size : 0, mtime: LEFT(d.mtime, {TIME_CHARS}), \
         link: d.link == true, reading: {}",
        reading_of(readings)
    )
}

/// One kind of row inside a document or a code file.
pub(super) struct Inside {
    pub(super) part: Part,
    pub(super) collection: &'static str,
    /// The field with the key of the document or code file.
    owner: &'static str,
    /// The field that orders the rows.
    place: &'static str,
    /// What a child calls its kind and its place.
    pub(super) kind: &'static str,
    pub(super) place_name: &'static str,
    /// The texts of a child: its name for one, the stored field, and the
    /// characters that are read of it.
    pub(super) texts: &'static [(&'static str, &'static str, usize)],
}

pub(super) const SYMBOLS: Inside = Inside {
    part: Part::Symbols,
    collection: "codebase_symbols",
    owner: "file_key",
    place: "start_line",
    kind: "symbol",
    place_name: "line",
    texts: &[
        ("name", "name", TITLE_CHARS),
        ("symbol_kind", "kind", KIND_CHARS),
    ],
};
/// The text of a passage is never read here. `db_get` returns it.
pub(super) const PASSAGES: Inside = Inside {
    part: Part::Passages,
    collection: "chunks",
    owner: "parent_key",
    place: "chunk_index",
    kind: "passage",
    place_name: "index",
    texts: &[],
};
pub(super) const FIGURES: Inside = Inside {
    part: Part::Figures,
    collection: "figures",
    owner: "parent_key",
    place: "page_no",
    kind: "figure",
    place_name: "page",
    texts: &[("name", "caption", TITLE_CHARS)],
};

/// A stored text, cut, and null when it is no text or an empty one.
fn text_aql(value: &str, chars: usize) -> String {
    format!("IS_STRING({value}) && {value} != \"\" ? LEFT({value}, {chars}) : null")
}

/// A stored value when it is a whole number that a double holds exactly, and null
/// when it is not. A cursor carries only such a number: another one could come
/// back from JSON a little changed, and then the page would repeat a row or lose
/// one.
fn whole_aql(value: &str) -> String {
    format!(
        "IS_NUMBER({value}) && {value} == FLOOR({value}) && ABS({value}) <= {MOST_WHOLE} \
         ? {value} : null"
    )
}

/// One page of the symbols, passages or figures of one document or code file, by
/// their place and then by key.
///
/// The server sorts null before every number, and compares it so too. So a row
/// without a place, or with one that is no whole number, comes first, and the
/// filter behind a cursor that holds null keeps every row with a number. A figure
/// that is a file of its own has no page.
pub(super) fn inside_page(what: &Inside, owner: &str, after: Option<&Cursor>, n: usize) -> Query {
    let mut bind = Map::from_iter([("owner".into(), json!(owner)), ("n".into(), json!(n))]);
    let behind = behind("at", after, &mut bind);
    let texts: String = what
        .texts
        .iter()
        .map(|(shown, field, chars)| {
            format!(", {shown}: {}", text_aql(&format!("d.{field}"), *chars))
        })
        .collect();
    let aql = format!(
        "FOR d IN {} FILTER d.{} == @owner LET at = {} {behind} \
         SORT at, d._key LIMIT @n RETURN {{key: d._key, at{texts}}}",
        what.collection,
        what.owner,
        whole_aql(&format!("d.{}", what.place))
    );
    (aql, Value::Object(bind))
}

/// One page of the rows of a collection, by key, as one value: the rows, how many
/// keys were looked at, and the last of them.
///
/// `unread` keeps the rows that no reading ends at, and then looks at
/// [`SCAN_ROWS`] keys at most. Without it, it looks at the `n` keys of the page.
///
/// The filter by key is always there, for `""` too. So one index serves the
/// filter and the sort, and they agree on the order of keys that differ in
/// capitals or marks.
///
/// The texts are taken out of the row before the loop over them. If that loop read
/// the row, the server could load each whole document of the page, with its text.
pub(super) fn rows_page(collection: &str, unread: bool, after: Option<&Cursor>, n: usize) -> Query {
    let after = after.map_or("", |cursor| cursor.key.as_str());
    let scan = if unread { SCAN_ROWS as usize } else { n };
    let mut bind = json!({"@rows": collection, "after": after, "scan": scan, "n": n});
    let mut only = String::new();
    if unread {
        bind["name"] = json!(collection);
        only = format!(
            "FILTER LENGTH(FOR e IN {READINGS} FILTER e._to == CONCAT(@name, \"/\", k) \
             LIMIT 1 RETURN 1) == 0"
        );
    }
    (
        format!(
            "LET looked = (FOR d IN @@rows FILTER d._key > @after SORT d._key LIMIT @scan \
               RETURN d._key) \
             RETURN {{looked: LENGTH(looked), last: LAST(looked), rows: (\
               FOR k IN looked {only} LIMIT @n \
                 FOR d IN @@rows FILTER d._key == k \
                 LET texts = [d.name, d.title, d.label, d.caption] \
                 RETURN {{key: k, name: FIRST(\
                   FOR v IN texts \
                     FILTER IS_STRING(v) FILTER v != \"\" LIMIT 1 \
                     RETURN LEFT(v, {TITLE_CHARS}))}})}}"
        ),
        bind,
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
pub(super) fn collections_page(names: &[&str], after: Option<&Cursor>, n: usize) -> Query {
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
    use super::super::model::check;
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
            json!({"group": "notes_nodes"}),
        ] {
            queries.push(group_query(held, &asked(params)));
        }
        for after in [None, Some(&after)] {
            queries.push(collections_page(&["a"], after, 1));
            for unread in [true, false] {
                queries.push(rows_page("documents", unread, after, 1));
            }
            for what in [&SYMBOLS, &PASSAGES, &FIGURES] {
                queries.push(inside_page(what, "a", after, 1));
            }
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

    /// Each stored field of these pages is read only inside its guard.
    #[test]
    fn a_page_inside_a_file_bounds_each_value() {
        assert_eq!(
            whole_aql("d.x"),
            "IS_NUMBER(d.x) && d.x == FLOOR(d.x) && ABS(d.x) <= 9007199254740991 ? d.x : null"
        );
        assert_eq!(
            text_aql("d.x", 200),
            "IS_STRING(d.x) && d.x != \"\" ? LEFT(d.x, 200) : null"
        );
        for what in [&SYMBOLS, &PASSAGES, &FIGURES] {
            let (aql, _) = inside_page(what, "a", None, 1);
            let mut rest = aql.replacen(&whole_aql(&format!("d.{}", what.place)), "", 1);
            for (_, field, chars) in what.texts {
                rest = rest.replacen(&text_aql(&format!("d.{field}"), *chars), "", 1);
            }
            let left: Vec<&str> = rest.split("d.").skip(1).collect();
            // The filter by the owner, and the key in the sort and in the row.
            assert_eq!(left.len(), 3, "{aql}");
            assert!(left[0].starts_with(what.owner), "{aql}");
            assert!(left[1..].iter().all(|at| at.starts_with("_key")), "{aql}");
        }
    }

    #[test]
    fn a_page_of_unread_rows_looks_at_a_bounded_number_of_keys() {
        let after = Cursor {
            part: Part::Rows,
            at: json!("b"),
            key: "b".into(),
        };
        let (aql, bind) = rows_page("documents", true, Some(&after), 101);
        assert!(aql.contains(READINGS));
        assert_eq!(
            bind,
            json!({
                "@rows": "documents", "name": "documents", "after": "b", "scan": 5_000, "n": 101,
            })
        );
        let (aql, bind) = rows_page("notes_nodes", false, None, 101);
        assert!(!aql.contains(READINGS));
        assert_eq!(
            bind,
            json!({"@rows": "notes_nodes", "after": "", "scan": 101, "n": 101})
        );
    }

    #[test]
    fn a_child_and_the_opened_file_use_one_rule_for_the_reading() {
        assert!(reading_of(true).contains("SORT e._key LIMIT 1"));
        let held = held(&WATCHED, true);
        let file = json!({"group": format!("home_files/{}", key(1))});
        let (opened, _) = group_query(&held, &asked(file));
        let (child, _) = files_page("root", true, None, None, 1);
        for aql in [opened, child] {
            assert_eq!(aql.matches(&reading_of(true)).count(), 1, "{aql}");
            assert_eq!(aql.matches("e._from").count(), 1, "{aql}");
        }
    }

    /// The server may load the whole row `d` for a loop inside it that reads a field
    /// of `d`. The text of 501 documents could pass the memory limit of the query.
    #[test]
    fn no_inner_loop_of_a_page_reads_the_row() {
        let states = ["gone".to_owned()];
        for (aql, _) in [
            rows_page("documents", true, None, 501),
            rows_page("notes_nodes", false, None, 501),
            files_page("root", true, Some(&states), None, 501),
            folders_page("root", Some(1), Some(&states), None, 501),
            inside_page(&SYMBOLS, "a", None, 501),
            inside_page(&PASSAGES, "a", None, 501),
            inside_page(&FIGURES, "a", None, 501),
        ] {
            for (at, start) in aql.match_indices("(FOR ") {
                let inner = &aql[at + start.len()..];
                // Up to the bracket that closes it, or to a loop over rows of its own.
                let mut open = 1;
                let end = inner.find(|c| {
                    open += i32::from(c == '(') - i32::from(c == ')');
                    open == 0
                });
                let inner = &inner[..end.unwrap()];
                let inner = inner.split("FOR d IN").next().unwrap();
                if !inner.starts_with("d IN") {
                    assert!(!inner.contains("d."), "{inner} in {aql}");
                }
            }
        }
    }
}

//! Writing and reading the stored choices of what is read (g13 step 2).
//!
//! [`choose`] is the only writer of [`CHOICES`], and it deletes no kept copy: a
//! changed choice is the mark, and the next read of the map's files removes what
//! is no longer chosen. Every reader goes through [`read`], so a row that
//! `choose` would not have written stops the list, the upload and the removal
//! of copies alike.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Value, json};

use super::apply::one;
use super::choice::{Choice, Choices, Rule, pattern_refusal};
use super::list::{paths, take_page};
use super::model::{ChooseParams, Unchoose};
use super::rules::{child_path, now_stamp, valid_key};
use super::{
    CHOICES, FILES, FOLDERS, LIST_PAGE_BYTES, MAX_CHOICE_EDITS, MAX_CHOICES, MAX_NAME_BYTES,
    MAX_PATTERN_BYTES, MAX_PATTERNS, ROOT_KEY, Stop, database_error, in_transaction,
};
use crate::db::query::{self, ExecutionTarget};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// Where a text that is short in every good row is cut, in characters. One more
/// than the longest pattern has bytes, so a text that was cut always fails the
/// rules and can never pass for a whole one.
const CUT: usize = MAX_PATTERN_BYTES + 1;

/// Set and remove choices, all of them or none, and list the choices held.
///
/// The largest call is [`MAX_CHOICE_EDITS`] rows. A row holds at most 1 KiB of
/// pattern text ([`MAX_PATTERNS`] of [`MAX_PATTERN_BYTES`]) and is about 1.5 KiB,
/// so the largest body sent to the database is about 150 KiB, or twice that
/// when every character of a pattern needs a JSON escape.
pub async fn choose(pool: &ArangoPool, params: ChooseParams) -> Result<Value, HandlerError> {
    check(&params)?;
    if !params.set.is_empty() || !params.remove.is_empty() {
        let caller = params.caller.unwrap_or_else(|| "local".into());
        let (set, remove) = (params.set, params.remove);
        in_transaction(
            pool,
            &[CHOICES],
            &[FOLDERS, FILES],
            "changing the choices of the home map",
            move |db| async move { edit(&db, &set, &remove, &caller).await },
        )
        .await?;
    }
    reply(pool).await
}

/// Every choice of the map. An error when a stored row breaks the rules.
///
/// A choice that cannot be read may be an exclude, so no caller goes on with
/// the others: nothing is uploaded and no copy is removed on a guess.
pub async fn choices(pool: &ArangoPool) -> Result<Choices, HandlerError> {
    let rows = read(pool, "").await?;
    Ok(Choices::new(rows.into_iter().map(|(choice, _)| choice)))
}

fn refused(list: &str, reason: String) -> HandlerError {
    HandlerError::InvalidParameter {
        name: list.into(),
        reason: format!("{reason}. Nothing was changed"),
    }
}

/// Refuse what can be refused without the database.
fn check(params: &ChooseParams) -> Result<(), HandlerError> {
    let count = params.set.len() + params.remove.len();
    if count > MAX_CHOICE_EDITS {
        return Err(refused(
            "set",
            format!("one call holds at most {MAX_CHOICE_EDITS} choices and this one holds {count}"),
        ));
    }
    let mut keys = BTreeSet::new();
    for choice in &params.set {
        if let Some(reason) = choice_refusal(choice) {
            return Err(refused("set", reason));
        }
        if !keys.insert(choice_key(&choice.node, choice.rule)) {
            let node = &choice.node;
            return Err(refused(
                "set",
                format!("node {node} is set twice with one rule"),
            ));
        }
    }
    for Unchoose { node, .. } in &params.remove {
        if let Some(reason) = node_refusal(node) {
            return Err(refused("remove", reason.into()));
        }
    }
    Ok(())
}

fn node_refusal(node: &str) -> Option<&'static str> {
    // The refusal does not repeat the text: it could be a path, or be of any size.
    (node != ROOT_KEY && !valid_key(node)).then_some("a node is a row key of the home map, or root")
}

/// Why a choice is refused whatever the map holds. Asked before a write and
/// again of each row read, so the two cannot drift apart.
fn choice_refusal(choice: &Choice) -> Option<String> {
    if let Some(reason) = node_refusal(&choice.node) {
        return Some(reason.into());
    }
    if choice.patterns.len() > MAX_PATTERNS {
        return Some(format!("one choice holds at most {MAX_PATTERNS} patterns"));
    }
    choice
        .patterns
        .iter()
        .find_map(|pattern| pattern_refusal(pattern))
        .map(String::from)
}

/// The key of a choice's row. It is what keeps a node to one choice of a rule.
fn choice_key(node: &str, rule: Rule) -> String {
    format!("{node}-{}", rule.name())
}

// ---------------------------------------------------------------------------
// The transaction
// ---------------------------------------------------------------------------

/// Everything between the lock and the commit. The map itself is only read, so
/// a row can leave it while this runs. Its choice then covers nothing, and the
/// next call drops it.
///
/// Each read gives one small value, whatever is stored.
async fn edit(
    db: &ArangoPool,
    set: &[Choice],
    remove: &[Unchoose],
    caller: &str,
) -> Result<(), Stop> {
    if !set.is_empty() {
        check_nodes(db, set).await?;
    }
    if !remove.is_empty() {
        let keys: BTreeSet<String> = remove
            .iter()
            .flat_map(|Unchoose { node, rule }| {
                [Rule::Include, Rule::Exclude]
                    .into_iter()
                    .filter(move |held| rule.is_none_or(|rule| rule == *held))
                    .map(move |held| choice_key(node, held))
            })
            .collect();
        let aql = format!("FOR c IN {CHOICES} FILTER c._key IN @keys REMOVE c._key IN {CHOICES}");
        write(db, &aql, json!({"keys": keys})).await?;
    }
    if !set.is_empty() {
        let now = now_stamp();
        let docs: Vec<Value> = set
            .iter()
            .map(|choice| {
                json!({
                    "_key": choice_key(&choice.node, choice.rule),
                    "node": choice.node,
                    "rule": choice.rule,
                    "patterns": choice.patterns,
                    "set_at": now,
                    "set_by": caller,
                })
            })
            .collect();
        let aql = format!(
            "FOR d IN @docs INSERT d INTO {CHOICES} OPTIONS {{ overwriteMode: \"replace\" }}"
        );
        write(db, &aql, json!({"docs": docs})).await?;
    }

    // Keys are random and never used again, so a choice whose row left the map
    // can cover nothing. Only a node that is a key is looked for: `root` needs no
    // row, and a damaged row stays to stop its readers, because dropping it could
    // be dropping an exclude.
    let aql = format!(
        "FOR c IN {CHOICES} \
           FILTER REGEX_TEST(c.node, \"^[0-9a-f]{{32}}$\") \
           FILTER LENGTH(FOR d IN {FOLDERS} FILTER d._key == c.node LIMIT 1 RETURN 1) == 0 \
           FILTER LENGTH(FOR d IN {FILES} FILTER d._key == c.node LIMIT 1 RETURN 1) == 0 \
           REMOVE c._key IN {CHOICES}"
    );
    write(db, &aql, json!({})).await?;

    let aql = format!("FOR c IN {CHOICES} COLLECT WITH COUNT INTO held RETURN held");
    let held = one(db, &aql, json!({})).await?;
    let held = held
        .as_u64()
        .ok_or_else(|| ArangoError::Request("a home map read returned no count".into()))?;
    if held > MAX_CHOICES as u64 {
        return Err(Stop::Refused(refused(
            "set",
            format!("one map holds at most {MAX_CHOICES} choices and this one would hold {held}"),
        )));
    }
    Ok(())
}

async fn write(db: &ArangoPool, aql: &str, bind: Value) -> Result<(), ArangoError> {
    query::query(db, aql, Some(&bind), None, false, ExecutionTarget::Writer).await?;
    Ok(())
}

/// Refuse a choice on a row that is not there to be chosen.
async fn check_nodes(db: &ArangoPool, set: &[Choice]) -> Result<(), Stop> {
    let nodes: BTreeSet<&str> = set.iter().map(|choice| choice.node.as_str()).collect();
    // Keys alone, of present rows, so a found key is the whole answer.
    let aql = format!(
        "LET folders = (FOR d IN {FOLDERS} \
           FILTER d._key IN @nodes AND d.present == true RETURN d._key) \
         LET closed = (FOR d IN {FOLDERS} \
           FILTER d._key IN @nodes AND d.present == true AND d.closed != null RETURN d._key) \
         LET files = (FOR d IN {FILES} \
           FILTER d._key IN @nodes AND d.present == true RETURN d._key) \
         RETURN {{ folders, closed, files }}"
    );
    let found = one(db, &aql, json!({"nodes": nodes})).await?;
    let holds = |field: &str, node: &str| {
        found[field]
            .as_array()
            .is_some_and(|keys| keys.iter().any(|key| key == node))
    };
    for Choice { node, patterns, .. } in set {
        // The home folder is there before the first batch makes its row.
        if node == ROOT_KEY {
            continue;
        }
        let is_file = holds("files", node);
        let reason = if !is_file && !holds("folders", node) {
            format!("node {node} is not a present row of the home map")
        } else if is_file && !patterns.is_empty() {
            "a choice on a file holds no patterns".into()
        } else if holds("closed", node) {
            format!("folder {node} is closed, and the map holds nothing inside it")
        } else {
            continue;
        };
        return Err(Stop::Refused(refused("set", reason)));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The reads
// ---------------------------------------------------------------------------

/// The stored choices in key order, each with its row as read.
///
/// `more` is AQL text for further fields of each row `c`, from constants only.
///
/// The query bounds the answer before it is sent, whatever is stored: at most
/// one row more than a map holds, `null` for a list of too many patterns, and
/// every text cut. The worst damaged row, all of it characters that JSON writes
/// in six bytes, is under 10 KiB with the fields that the reply adds, so the
/// answer is under 5 MiB. A good row is about 1.5 KiB.
async fn read(pool: &ArangoPool, more: &str) -> Result<Vec<(Choice, Value)>, HandlerError> {
    // The patterns are cut in an inline expression and not in a subquery: the
    // server runs a subquery whichever side of the `?` it stands on, and a `FOR`
    // over something that is no list is an error of the whole query. A pattern
    // that is no text becomes `null`, because `LEFT` would turn it into text.
    let aql = format!(
        "FOR c IN {CHOICES} SORT c._key LIMIT {limit} \
           RETURN {{ key: c._key, node: LEFT(c.node, {CUT}), rule: LEFT(c.rule, {CUT}), \
             patterns: (IS_ARRAY(c.patterns) AND LENGTH(c.patterns) <= {MAX_PATTERNS}) \
               ? c.patterns[* RETURN IS_STRING(CURRENT) ? LEFT(CURRENT, {CUT}) : null] \
               : null{more} }}",
        limit = MAX_CHOICES + 1,
    );
    let rows = query::query(pool, &aql, None, None, false, ExecutionTarget::Reader)
        .await
        .map_err(|source| database_error(source, "reading the choices of the home map"))?
        .results;
    checked(rows)
}

/// Refuse the whole answer when one row is not as [`choose`] writes it.
fn checked(rows: Vec<Value>) -> Result<Vec<(Choice, Value)>, HandlerError> {
    let mut choices = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        match choice_of(&row).filter(|_| i < MAX_CHOICES) {
            Some(choice) => choices.push((choice, row)),
            None => {
                let key = row["key"].as_str().unwrap_or_default();
                return Err(HandlerError::ServiceError(format!(
                    "{CHOICES} holds a row that home_choose does not write: {key}"
                )));
            }
        }
    }
    Ok(choices)
}

/// The choice in a row, `None` when `choose` would not have written the row.
fn choice_of(row: &Value) -> Option<Choice> {
    let choice: Choice = serde_json::from_value(json!({
        "node": row["node"], "rule": row["rule"], "patterns": row["patterns"],
    }))
    .ok()?;
    // Under another key, one node could hold two choices of one rule.
    let as_written = choice_refusal(&choice).is_none()
        && row["key"] == json!(choice_key(&choice.node, choice.rule));
    as_written.then_some(choice)
}

/// Every choice held, each with where its row is now.
///
/// This reads after the commit, so another call may have changed the map or the
/// choices in between. The reply then shows the newer state.
async fn reply(pool: &ArangoPool) -> Result<Value, HandlerError> {
    // The place of each row comes with its choice, in one snapshot. A good name
    // is never cut: it has at most as many characters as bytes.
    let place = format!(
        ", set_at: LEFT(c.set_at, {CUT}), \
         folder: FIRST(FOR d IN {FOLDERS} FILTER d._key == c.node LIMIT 1 \
           RETURN {{ present: d.present == true }}), \
         file: FIRST(FOR d IN {FILES} FILTER d._key == c.node LIMIT 1 \
           RETURN {{ present: d.present == true, parent: LEFT(d.parent, {CUT}), \
             name: LEFT(d.name, {MAX_NAME_BYTES}) }})"
    );
    let rows = read(pool, &place).await?;

    // One path for each choice at most. The mapper reads a folder by its full
    // path, which Linux holds to 4 KiB, so this answer is 2 MiB at most.
    let folders: BTreeSet<String> = rows
        .iter()
        // A node without a row is not asked for: `paths` would log it as damage.
        .filter_map(|(choice, row)| match &row["folder"] {
            Value::Null => row["file"]["parent"].as_str(),
            _ => Some(choice.node.as_str()),
        })
        .map(String::from)
        .collect();
    let folders: Vec<String> = folders.into_iter().collect();
    let paths = paths(pool, &folders).await?;

    let entries = rows
        .iter()
        .filter_map(|(choice, row)| entry(choice, row, &paths))
        .collect();
    let (choices, more) = take_page(entries, MAX_CHOICES, LIST_PAGE_BYTES);
    Ok(json!({"choices": choices, "more": more}))
}

/// One entry of the reply.
///
/// `None` when the choice's row has left the map: the choice covers nothing, has
/// no kind and no path to show, and the next call that changes something drops
/// it. A row with no way up to the home folder is shown without `path`, as in
/// `home_list`, so that a choice that is held is not hidden.
fn entry(choice: &Choice, row: &Value, paths: &HashMap<String, String>) -> Option<Value> {
    let (kind, present, path) = if choice.node == ROOT_KEY {
        // Present before the first batch makes its row, too.
        ("folder", true, Some(String::new()))
    } else if row["folder"].is_object() {
        let path = paths.get(&choice.node).cloned();
        ("folder", row["folder"]["present"] == true, path)
    } else if row["file"].is_object() {
        let file = &row["file"];
        let path = file["parent"]
            .as_str()
            .and_then(|parent| paths.get(parent))
            .map(|above| child_path(above, file["name"].as_str().unwrap_or_default()));
        ("file", file["present"] == true, path)
    } else {
        return None;
    };
    let mut entry = json!({
        "node": choice.node,
        "rule": choice.rule,
        "patterns": choice.patterns,
        "kind": kind,
        "present": present,
        "set_at": row["set_at"],
    });
    if let Some(path) = path {
        entry["path"] = json!(path);
    }
    Some(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODE: &str = "0123456789abcdef0123456789abcdef";

    fn include(node: &str, patterns: &[&str]) -> Choice {
        Choice {
            node: node.into(),
            rule: Rule::Include,
            patterns: patterns.iter().map(|p| p.to_string()).collect(),
        }
    }

    fn call(set: Vec<Choice>, remove: &[&str]) -> Option<String> {
        let remove = remove
            .iter()
            .map(|node| Unchoose {
                node: node.to_string(),
                rule: None,
            })
            .collect();
        let params = ChooseParams {
            set,
            remove,
            caller: None,
        };
        check(&params).err().map(|error| error.to_string())
    }

    #[test]
    fn a_bad_shape_is_refused_without_the_database() {
        let refusal = |list: &str, reason: &str| {
            Some(format!(
                "invalid parameter '{list}': {reason}. Nothing was changed"
            ))
        };
        let no_node = "a node is a row key of the home map, or root";
        let long = "p".repeat(MAX_PATTERN_BYTES + 1);

        assert_eq!(call(vec![include(ROOT_KEY, &["*.md"; 16])], &[NODE]), None);
        assert_eq!(
            call(vec![include(NODE, &["*.md"; 17])], &[]),
            refusal("set", "one choice holds at most 16 patterns")
        );
        assert_eq!(
            call(vec![include("Papers/x", &[])], &[]),
            refusal("set", no_node)
        );
        assert_eq!(call(vec![], &["Papers/x"]), refusal("remove", no_node));
        assert_eq!(
            call(vec![include(NODE, &["*.md", &long])], &[]),
            refusal(
                "set",
                "a pattern is 1 to 64 bytes and holds no slash and no control character"
            )
        );
        assert_eq!(
            call(vec![include(NODE, &[]), include(NODE, &["*.md"])], &[]),
            refusal("set", &format!("node {NODE} is set twice with one rule"))
        );
        // The two rules of one node are two choices.
        let exclude = Choice {
            rule: Rule::Exclude,
            ..include(NODE, &[])
        };
        assert_eq!(call(vec![include(NODE, &[]), exclude], &[]), None);

        // Both lists count together.
        assert_eq!(call(vec![include(NODE, &[])], &[NODE; 99]), None);
        assert_eq!(
            call(vec![include(NODE, &[])], &[NODE; 100]),
            refusal(
                "set",
                "one call holds at most 100 choices and this one holds 101"
            )
        );
    }

    /// A row as the query of [`read`] answers it.
    fn answered(n: usize) -> Value {
        let node = format!("{n:032x}");
        json!({"key": format!("{node}-include"), "node": node, "rule": "include", "patterns": []})
    }

    #[test]
    fn a_row_that_choose_does_not_write_fails_the_whole_read() {
        let full: Vec<Value> = (0..MAX_CHOICES).map(answered).collect();
        assert_eq!(checked(full.clone()).unwrap().len(), MAX_CHOICES);

        let stops = |rows: Vec<Value>, key: &Value| {
            let error = checked(rows).unwrap_err();
            assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
            let key = key.as_str().unwrap();
            assert_eq!(
                error.to_string(),
                format!(
                    "service error: home_choices holds a row that home_choose does not write: {key}"
                )
            );
        };
        let extra = answered(MAX_CHOICES);
        stops([full, vec![extra.clone()]].concat(), &extra["key"]);

        for (field, value) in [
            ("node", json!("")),
            ("node", json!(ROOT_KEY)),
            ("rule", json!("both")),
            ("key", json!(format!("{:032x}-exclude", 1))),
            // What the query answers for too many patterns, and for one that is
            // no text.
            ("patterns", Value::Null),
            ("patterns", json!([null])),
            ("patterns", json!(["p".repeat(CUT)])),
        ] {
            let mut row = answered(1);
            row[field] = value;
            stops(vec![answered(0), row.clone()], &row["key"]);
        }
    }

    #[test]
    fn an_entry_shows_where_the_row_is() {
        let paths = HashMap::from([(NODE.to_string(), "Papers".to_string())]);
        let at = |choice: Choice, row: Value| entry(&choice, &row, &paths);

        let root = at(
            include(ROOT_KEY, &[]),
            json!({"folder": null, "file": null}),
        )
        .unwrap();
        assert_eq!(root["kind"], "folder");
        assert_eq!(root["path"], "");
        assert_eq!(root["present"], true);

        let folder = at(include(NODE, &[]), json!({"folder": {"present": true}})).unwrap();
        assert_eq!(folder["kind"], "folder");
        assert_eq!(folder["path"], "Papers");

        let file =
            |parent: &str| json!({"file": {"present": false, "parent": parent, "name": "a.md"}});
        let kept = at(include(&"a".repeat(32), &[]), file(NODE)).unwrap();
        assert_eq!(kept["kind"], "file");
        assert_eq!(kept["path"], "Papers/a.md");
        assert_eq!(kept["present"], false);

        // No way up: shown, without a path. No row at all: left out.
        let lost = at(include(&"a".repeat(32), &[]), file("b")).unwrap();
        assert_eq!(lost.get("path"), None);
        let left = at(include(NODE, &[]), json!({"folder": null, "file": null}));
        assert_eq!(left, None);
    }
}

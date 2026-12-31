//! Writing and reading the stored choices of what is read (g13 step 2).
//!
//! [`choose`] is the only writer of [`CHOICES`], and it deletes no kept copy: a
//! changed choice is the mark, and the next read of the map's files removes what
//! is no longer chosen. Every reader goes through [`read`], so a row that
//! `choose` would not have written stops the list, the upload and the removal
//! of copies alike.

use std::collections::{BTreeSet, HashMap};

use serde_json::{Value, json};

use super::choice::{Choice, Choices, Rule, pattern_refusal};
use super::list::{Page, paths};
use super::model::{ChooseParams, Unchoose};
use super::rules::{child_path, now_stamp, valid_key};
use super::{
    CHOICES, FILES, FOLDERS, LIST_PAGE_BYTES, MAX_CHOICE_EDITS, MAX_CHOICES, MAX_NAME_BYTES,
    MAX_PATTERN_BYTES, MAX_PATTERNS, ROOT_KEY, Stop, database_error, in_transaction,
};
use crate::db::query::{self, FoldLimits};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// Where a text that is short in every good row is cut, in characters. One more
/// than the longest pattern has bytes, so a text that was cut always fails the
/// rules and can never pass for a whole one.
const CUT: usize = MAX_PATTERN_BYTES + 1;

/// The most rows a call can leave when the map was not over its limit before.
/// More were put there by hand, and nothing here goes through all of those.
const MOST_AFTER_A_CALL: usize = MAX_CHOICES + MAX_CHOICE_EDITS;

/// The working memory of one query on the server. A query that needs more fails,
/// and the call with it. The good rows of a full map are under 1 MiB.
///
/// The server loads a row before it cuts it and before this limit acts. So the
/// largest single stored row comes on top, and for a row put there by hand only
/// the database's own limit on a document bounds that.
const SERVER_BYTES: usize = 32 * 1024 * 1024;

/// The largest answer to one statement in the transaction. The largest that is
/// asked for is three lists of 100 keys, about 11 KiB.
const STATEMENT_BYTES: usize = 64 * 1024;

/// The largest answer to [`read`]. JSON writes a character in at most six bytes,
/// so a row is at most 6 * 65 for each of 16 patterns and for `node`, `rule`,
/// `set_at` and `parent` (7,800), 6 * 255 for `name`, 254 for the key and about
/// 300 of field names: under 10,000 bytes. 501 of those are 5,010,000 bytes.
const READ_BYTES: usize = 5 * 1024 * 1024;

/// Set and remove choices, all of them or none, and list the choices held.
///
/// The largest call is [`MAX_CHOICE_EDITS`] rows. A row holds at most 1 KiB of
/// pattern text ([`MAX_PATTERNS`] of [`MAX_PATTERN_BYTES`]) and is about 1.5 KiB,
/// so the largest body sent to the database is about 150 KiB, or twice that
/// when every character of a pattern needs a JSON escape.
///
/// What one call holds at most, its queries running one after the other:
/// - The server: [`SERVER_BYTES`] for a query, and 32 MiB for the transaction
///   (`db::transaction`), so 64 MiB, and the largest single stored row.
/// - This process: the answer of [`read`] as text and parsed ([`READ_BYTES`]
///   twice, and about 2 MiB for the parsed structure), 500 paths of 4 KiB from
///   `home::paths` (2 MiB), and a page of [`LIST_PAGE_BYTES`] built once and
///   moved into the reply (1 MiB): 15 MiB.
pub async fn choose(pool: &ArangoPool, params: ChooseParams) -> Result<Value, HandlerError> {
    check(&params)?;
    if params.set.is_empty() && params.remove.is_empty() {
        return reply(pool).await;
    }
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
    reply(pool).await.map_err(after_the_commit)
}

/// The error of a list that failed after its call's change was committed.
///
/// Every refusal here says that nothing was changed, so silence about the change
/// would be read the same way. The class stays, and with it the error code.
fn after_the_commit(error: HandlerError) -> HandlerError {
    let tell = |text: String| {
        format!(
            "the choices were changed as asked, and only the list of them could not be read: {text}"
        )
    };
    match error {
        HandlerError::ServiceError(text) => HandlerError::ServiceError(tell(text)),
        HandlerError::Query { context, source } => HandlerError::Query {
            context: tell(context),
            source,
        },
        // `home::paths`, when the map changed each time it was read.
        HandlerError::Conflict(text) => HandlerError::Conflict(tell(text)),
        // `reply` makes no other class: `read` and `home::paths` give these three.
        other => other,
    }
}

/// Every choice of the map. An error when a stored row breaks the rules.
///
/// A choice that cannot be read may be an exclude, so no caller goes on with
/// the others: nothing is uploaded and no copy is removed on a guess.
///
/// What one call holds at most. This process: the answer of [`read`] as text and
/// parsed ([`READ_BYTES`] twice, and about 2 MiB for the parsed structure), so
/// 12 MiB. The server: [`SERVER_BYTES`], and the largest single stored row.
pub async fn choices(pool: &ArangoPool) -> Result<Choices, HandlerError> {
    let rows = read(pool, "").await?;
    Ok(Choices::new(rows.into_iter().map(|(choice, _)| choice)))
}

/// [`choices`], and the rows they were read from as `[_key, _rev]`: what a removal
/// that they decide is held to.
pub(super) async fn choices_held(pool: &ArangoPool) -> Result<(Choices, Value), HandlerError> {
    let rows = read(pool, ", rev: c._rev").await?;
    let held = rows.iter().map(|(_, row)| json!([row["key"], row["rev"]]));
    let held = held.collect();
    let choices = Choices::new(rows.into_iter().map(|(choice, _)| choice));
    Ok((choices, held))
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
/// Each read gives one small value, whatever is stored, and every query goes
/// through [`statement`], which bounds its memory.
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
        // By key alone: a row put there by hand under a key that is not
        // `<node>-<rule>` is out of reach here and needs the database.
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
        statement(db, &aql, json!({"keys": keys})).await?;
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
        statement(db, &aql, json!({"docs": docs})).await?;
    }

    // Keys are random and never used again, so a choice whose row left the map
    // can cover nothing. Only a node that is a key is looked for: `root` needs no
    // row, and a damaged row stays to stop its readers, because dropping it could
    // be dropping an exclude.
    //
    // The length is asked for too, because `$` also matches before a last newline.
    //
    // The scan stops one row past `MOST_AFTER_A_CALL`, and so does the count. Only
    // a map filled by hand has more. There each call drops those that it comes to.
    let limit = MOST_AFTER_A_CALL + 1;
    let aql = format!(
        "FOR c IN {CHOICES} LIMIT {limit} \
           LET node = LEFT(c.node, {CUT}) \
           FILTER LENGTH(node) == 32 AND REGEX_TEST(node, \"^[0-9a-f]{{32}}$\") \
           FILTER LENGTH(FOR d IN {FOLDERS} FILTER d._key == node LIMIT 1 RETURN 1) == 0 \
           FILTER LENGTH(FOR d IN {FILES} FILTER d._key == node LIMIT 1 RETURN 1) == 0 \
           REMOVE c._key IN {CHOICES}"
    );
    statement(db, &aql, json!({})).await?;

    // Two calls cannot both count 499 here: the exclusive lock is taken before the
    // snapshot of the transaction, so the second counts what the first committed.
    //
    // A call that only removes always goes through, so that a map which holds too
    // many can be brought down step by step.
    if set.is_empty() {
        return Ok(());
    }
    let aql = format!("RETURN LENGTH(FOR c IN {CHOICES} LIMIT {limit} RETURN 1)");
    let held = statement(db, &aql, json!({}))
        .await?
        .as_u64()
        .ok_or_else(|| ArangoError::Request("a home map read returned no count".into()))?;
    if held > MAX_CHOICES as u64 {
        let held = if held > MOST_AFTER_A_CALL as u64 {
            format!("more than {MOST_AFTER_A_CALL}")
        } else {
            held.to_string()
        };
        return Err(Stop::Refused(refused(
            "set",
            format!("one map holds at most {MAX_CHOICES} choices and this one would hold {held}"),
        )));
    }
    Ok(())
}

/// Run one statement, here of the transaction, and give the one value it returns,
/// `null` when it returns none.
///
/// Sent straight to the cursor endpoint, because `query::query` sets no memory
/// limit. One value is one batch, so no cursor stays open on the server.
pub(super) async fn statement(
    db: &ArangoPool,
    aql: &str,
    bind: Value,
) -> Result<Value, ArangoError> {
    statement_within(db, aql, bind, 60).await
}

/// [`statement`], which the server ends after so many seconds.
pub(super) async fn statement_within(
    db: &ArangoPool,
    aql: &str,
    bind: Value,
    seconds: u32,
) -> Result<Value, ArangoError> {
    let mut answer = db
        .writer()
        .clone()
        .with_response_limit(STATEMENT_BYTES)?
        .post(
            "cursor",
            &json!({
                "query": aql, "bindVars": bind, "batchSize": 1, "memoryLimit": SERVER_BYTES,
                "options": {"maxRuntime": seconds},
            }),
        )
        .await?;
    let rows = answer["result"]
        .as_array_mut()
        .ok_or_else(|| ArangoError::Request("a home map statement returned no list".into()))?;
    Ok(rows.pop().unwrap_or_default())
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
    let found = statement(db, &aql, json!({"nodes": nodes})).await?;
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
/// every text cut. See [`READ_BYTES`] for the sum and [`SERVER_BYTES`] for what
/// the server may use. The rows come in key order from the primary index, so
/// the server sorts nothing.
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
    let limits = FoldLimits {
        batch_size: MAX_CHOICES as u32 + 1,
        response_bytes: READ_BYTES,
        max_rows: MAX_CHOICES as u64 + 1,
        server_memory_bytes: SERVER_BYTES as u64,
    };
    let keep = |rows: &mut Vec<Value>, row| {
        rows.push(row);
        Ok(())
    };
    let rows = query::query_fold(pool, &aql, json!({}), limits, Vec::new(), keep, ())
        .await
        .map_err(|source| database_error(source, "reading the choices of the home map"))?;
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

    // One path for each choice at most, and `paths` answers none that is too long
    // or too deep. A choice there is shown without its path, see `entry`.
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

    let page = entries(&rows, &paths);
    let mut reply = json!({"more": page.more});
    // Moved in. `json!` would copy the entries, and hold the page twice.
    reply["choices"] = Value::Array(page.rows);
    Ok(reply)
}

/// The entries of the reply, up to the first one that passes the page's bytes.
///
/// 500 long paths are more than a page, so nothing is built after the one entry
/// too many, which is what tells that the list was cut.
fn entries(rows: &[(Choice, Value)], paths: &HashMap<String, String>) -> Page {
    let mut page = Page::new(MAX_CHOICES, LIST_PAGE_BYTES);
    for entry in rows
        .iter()
        .filter_map(|(choice, row)| entry(choice, row, paths))
    {
        page.push(entry);
        if page.more {
            break;
        }
    }
    page
}

/// One entry of the reply.
///
/// `None` when the choice's row has left the map: the choice covers nothing, has
/// no kind and no path to show, and the next call that changes something drops
/// it. A row for which `home::paths` has no answer, because its way up is broken,
/// too deep or too long, is shown without `path`, as in `home_list`. It fails no
/// call, and a choice that is held is not hidden.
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
    use crate::cursor_mock::{Mock, Reply};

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

    const DAMAGED: &str = "service error: home_choices holds a row that home_choose does not \
                           write: bad";
    const STORED: &str = "the choices were changed as asked, and only the list of them could not \
                          be read";

    fn cursor(result: Value) -> Reply {
        Reply::page(json!({"result": result, "hasMore": false}))
    }

    fn committed() -> Reply {
        Reply::page(json!({"result": {"id": "1", "status": "committed"}}))
    }

    fn unavailable() -> Reply {
        Reply {
            status: 503,
            body: json!({"error": true, "errorMessage": "private fixture failure"}),
            gate: None,
        }
    }

    /// The answer of the list's read: one choice on a folder that is in the map.
    fn one_held() -> Reply {
        cursor(json!([{
            "key": format!("{NODE}-include"), "node": NODE, "rule": "include", "patterns": [],
            "set_at": "", "folder": {"present": true}, "file": null,
        }]))
    }

    #[tokio::test]
    async fn a_failed_list_after_a_commit_says_that_the_change_is_stored() {
        // The three ways the list fails: a damaged row, its read, and the paths.
        let failures = || {
            [
                vec![cursor(json!([{"key": "bad"}]))],
                vec![unavailable()],
                vec![one_held(), unavailable()],
            ]
        };
        let texts = [
            DAMAGED.replace("service error: ", ""),
            "reading the choices of the home map".into(),
            "reading the home map".into(),
        ];
        for ((failure, text), i) in failures().into_iter().zip(&texts).zip(0..) {
            let mut replies = up_to_the_count(1);
            replies.push(committed());
            replies.extend(failure);
            let mock = Mock::new(replies).await;
            let error = choose(&mock.pool, set_one()).await.unwrap_err();
            // The class is kept, so the code a client sees is too.
            let class = if i == 0 { "service error: " } else { "" };
            assert_eq!(
                matches!(error, HandlerError::ServiceError(_)),
                i == 0,
                "{error:?}"
            );
            assert_eq!(
                matches!(error, HandlerError::Query { .. }),
                i != 0,
                "{error:?}"
            );
            assert_eq!(error.to_string(), format!("{class}{STORED}: {text}"));
        }

        // A call that changed nothing has nothing to say about a change.
        for (failure, text) in failures().into_iter().zip(&texts) {
            let mock = Mock::new(failure).await;
            let error = choose(&mock.pool, ChooseParams::default())
                .await
                .unwrap_err();
            let shown = error.to_string();
            assert_eq!(shown.trim_start_matches("service error: "), text);
        }
        let mock = Mock::new(vec![cursor(json!([{"key": "bad"}]))]).await;
        let error = choices(&mock.pool).await.unwrap_err();
        assert_eq!(error.to_string(), DAMAGED);
    }

    /// The paths of a map that keeps changing are refused as a conflict, which
    /// alone would read as a choice that was not stored.
    #[test]
    fn a_conflict_after_a_commit_says_that_the_change_is_stored() {
        let error = after_the_commit(HandlerError::Conflict("the map changed".into()));
        assert!(matches!(error, HandlerError::Conflict(_)), "{error:?}");
        assert_eq!(error.to_string(), format!("{STORED}: the map changed"));
    }

    #[tokio::test]
    async fn a_call_that_only_removes_is_not_held_to_the_limit() {
        // No count is asked for: the mock has no answer for one.
        let replies = vec![
            Reply::page(json!({"result": {"id": "1", "status": "running"}})),
            cursor(json!([])),
            cursor(json!([])),
            committed(),
            cursor(json!([])),
        ];
        let mut mock = Mock::new(replies).await;
        let params = ChooseParams {
            remove: vec![Unchoose {
                node: NODE.into(),
                rule: None,
            }],
            ..ChooseParams::default()
        };
        let reply = choose(&mock.pool, params).await.unwrap();
        assert_eq!(reply, json!({"choices": [], "more": false}));
        for expected in [
            "POST transaction/begin",
            "POST cursor",
            "POST cursor",
            "PUT transaction/1",
            "POST cursor",
        ] {
            mock.event(expected).await;
        }
    }

    /// The answers of a call that sets one folder's choice and finds `held` rows
    /// after it: begin, the nodes, the write, the rows that left, the count.
    fn up_to_the_count(held: usize) -> Vec<Reply> {
        vec![
            Reply::page(json!({"result": {"id": "1", "status": "running"}})),
            cursor(json!([{"folders": [NODE], "closed": [], "files": []}])),
            cursor(json!([])),
            cursor(json!([])),
            cursor(json!([held])),
        ]
    }

    fn set_one() -> ChooseParams {
        ChooseParams {
            set: vec![include(NODE, &[])],
            ..ChooseParams::default()
        }
    }

    #[tokio::test]
    async fn every_query_of_a_call_has_a_memory_limit() {
        let mut replies = up_to_the_count(1);
        replies.push(committed());
        // No row of the map any more, so no path is asked for.
        let row = json!({
            "key": format!("{NODE}-include"), "node": NODE, "rule": "include", "patterns": [],
            "set_at": "", "folder": null, "file": null,
        });
        replies.push(Reply::page(json!({"result": [row], "hasMore": false})));
        let mut mock = Mock::new(replies).await;

        let reply = choose(&mock.pool, set_one()).await.unwrap();
        assert_eq!(reply, json!({"choices": [], "more": false}));

        mock.event("POST transaction/begin").await;
        for _ in 0..4 {
            let query = mock.event("POST cursor").await;
            assert_eq!(query["memoryLimit"], SERVER_BYTES, "{query}");
        }
        mock.event("PUT transaction/1").await;
        let query = mock.event("POST cursor").await;
        assert_eq!(query["memoryLimit"], SERVER_BYTES, "{query}");
    }

    #[tokio::test]
    async fn too_many_rows_drop_the_transaction() {
        for (held, text) in [(501, "501"), (600, "600"), (601, "more than 600")] {
            let mut replies = up_to_the_count(held);
            replies.push(Reply::page(
                json!({"result": {"id": "1", "status": "aborted"}}),
            ));
            let mut mock = Mock::new(replies).await;
            let error = choose(&mock.pool, set_one()).await.unwrap_err();
            assert_eq!(
                error.to_string(),
                format!(
                    "invalid parameter 'set': one map holds at most 500 choices and this one \
                     would hold {text}. Nothing was changed"
                )
            );
            mock.event("POST transaction/begin").await;
            for _ in 0..4 {
                mock.event("POST cursor").await;
            }
            mock.event("DELETE transaction/1").await;
        }
    }

    #[test]
    fn a_reply_is_not_built_past_its_page() {
        let paths = HashMap::from([(NODE.to_string(), "p".repeat(4_000))]);
        let row = json!({"file": {"present": true, "parent": NODE, "name": "a.md"}});
        let rows = vec![(include(&"a".repeat(32), &[]), row); MAX_CHOICES];
        let page = entries(&rows, &paths);
        let size = serde_json::to_string(&page.rows).unwrap().len();
        assert!(
            size > LIST_PAGE_BYTES - 8 * 1024 && size <= LIST_PAGE_BYTES,
            "{size}"
        );
        // One was left out, so the cut is reported.
        assert!(page.more);

        let few = entries(&rows[..3], &paths);
        assert_eq!((few.rows.len(), few.more), (3, false));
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

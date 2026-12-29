//! The names of removed files in the history of workspaces and saved readings (g13 step
//! 3).
//!
//! Each event of these logs holds the hash of the one before it, so an event cannot be
//! changed alone. [`clean`] rewrites the events that hold a name and seals their log again
//! from the first of them on. Such an event says `names_removed`, which its new hash
//! covers. So a log checks as whole, and a hash of its end that somebody noted before
//! shows that it was changed.
//!
//! One log is rewritten in one transaction, because half of it would not check. A
//! transaction holds 32 MiB of changes and 60 seconds of work. A longer history keeps the
//! names, and the person is told that they are still there.

use serde_json::{Value, json};

use super::list::read_error;
use super::names::{HOLDS, Names, ROWS_AT_ONCE, page, rows_of, unchanged, write};
use super::{Stop, in_transaction};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;
use crate::reading;
use crate::workspace::{self, event_hash};

/// The most events of one log. More do not fit into one transaction.
const MAX_EVENTS: usize = 100_000;

/// A log in which each event holds the hash of the one before it, and the row that holds
/// the hash of the last one.
struct Log {
    events: &'static str,
    heads: &'static str,
    /// The field of an event that names its log.
    of: &'static str,
    /// Where the head holds the hash of the last event, as a JSON pointer.
    last: &'static str,
}

const LOGS: [Log; 2] = [
    Log {
        events: workspace::EVENTS,
        heads: workspace::WORKSPACES,
        of: "workspace",
        last: "/last_event_hash",
    },
    Log {
        events: reading::EVENTS,
        heads: reading::SESSIONS,
        of: "session",
        last: "/state/last_event_hash",
    },
];

/// Take the names out of all logs and of the rows at their heads.
pub(super) async fn clean(
    pool: &ArangoPool,
    exists: &(impl Fn(&str) -> bool + Sync),
    names: &mut Names,
) -> Result<(), HandlerError> {
    let mut first = Ok(());
    for log in &LOGS {
        if exists(log.events) && exists(log.heads) {
            first = first.and(clean_logs(pool, log, names).await);
        }
    }
    first
}

async fn clean_logs(
    pool: &ArangoPool,
    log: &'static Log,
    names: &mut Names,
) -> Result<(), HandlerError> {
    let which = |rows: &str, of: &str| {
        format!("FOR d IN {rows} FILTER {HOLDS} AND d.{of} NOT IN @seen LIMIT 1 RETURN d.{of}")
    };
    let looks = [which(log.events, log.of), which(log.heads, "_key")];
    let mut seen: Vec<Value> = Vec::new();
    let mut first = Ok(());
    // A log that could not be written does not keep the others.
    loop {
        let mut found = None;
        for aql in &looks {
            let bind = json!({"names": names.pattern(), "seen": seen});
            let rows = page(pool, aql, bind, 1).await.map_err(read_error)?;
            found = found.or(rows.into_iter().next());
        }
        let Some(found) = found else {
            if seen.is_empty() || first.is_err() {
                return first;
            }
            // Once more over all of them: one that was rewritten must hold no name now.
            for aql in &looks {
                let bind = json!({"names": names.pattern(), "seen": []});
                if !page(pool, aql, bind, 1)
                    .await
                    .map_err(read_error)?
                    .is_empty()
                {
                    return Err(unchanged(log.events));
                }
            }
            return first;
        };
        seen.push(found.clone());
        // An event that names no log cannot be sealed.
        let Some(which) = found.as_str().map(String::from) else {
            first = first.and(Err(unchanged(log.events)));
            continue;
        };
        let mut new = names.clone();
        let written = [log.events, log.heads];
        let sealed = in_transaction(
            pool,
            &written,
            &[],
            "taking the name of a removed file out of a log",
            move |db| async move {
                seal_again(&db, log, &which, &mut new).await?;
                Ok::<_, Stop>(new)
            },
        );
        match sealed.await {
            Ok(new) => *names = new,
            Err(error) => first = first.and(Err(error)),
        }
    }
}

async fn seal_again(
    db: &ArangoPool,
    log: &Log,
    which: &str,
    names: &mut Names,
) -> Result<(), ArangoError> {
    // The keys alone, because a log can be larger than what one query may hold.
    let aql = format!(
        "LET begin = MIN(FOR d IN {events} FILTER d.{of} == @which AND {HOLDS} RETURN d.sequence) \
         FOR d IN {events} FILTER begin != null AND d.{of} == @which AND d.sequence >= begin \
           SORT d.sequence RETURN d._key",
        events = log.events,
        of = log.of,
    );
    let bind = json!({"which": which, "names": names.pattern()});
    let keys: Vec<String> = page(db, &aql, bind, MAX_EVENTS)
        .await?
        .iter()
        .filter_map(|key| key.as_str().map(String::from))
        .collect();
    // The new hash of the last event, once one was changed.
    let mut last: Option<String> = None;
    for group in keys.chunks(ROWS_AT_ONCE) {
        let mut events = rows_of(db, log.events, group).await?;
        events.sort_by_key(|event| event["sequence"].as_u64());
        let mut changed = Vec::new();
        for event in events {
            if let Some(new) = sealed(&event, last.as_deref(), names) {
                last = new["event_hash"].as_str().map(String::from);
                changed.push((event["_key"].clone(), new));
            }
        }
        write(db, log.events, changed).await?;
    }
    for head in rows_of(db, log.heads, &[which.to_owned()]).await? {
        let mut new = names.cleaned(&head);
        if let Some(hash) = &last {
            let new = new.get_or_insert_with(|| plain(&head));
            if let Some(place) = new.pointer_mut(log.last) {
                *place = json!(hash);
            }
        }
        if let Some(new) = new {
            write(db, log.heads, vec![(head["_key"].clone(), new)]).await?;
        }
    }
    Ok(())
}

/// The row as it is stored, without what the database adds.
fn plain(row: &Value) -> Value {
    let mut row = row.clone();
    if let Some(fields) = row.as_object_mut() {
        fields.remove("_id");
        fields.remove("_rev");
    }
    row
}

/// The new form of an event that holds a name, or that comes after one that did.
fn sealed(event: &Value, before: Option<&str>, names: &mut Names) -> Option<Value> {
    let clean = names.cleaned(event);
    if clean.is_none() && before.is_none() {
        return None;
    }
    let held = clean.is_some();
    let mut new = clean.unwrap_or_else(|| plain(event));
    if held {
        new["names_removed"] = json!(true);
    }
    if let Some(before) = before {
        new["previous_hash"] = json!(before);
    }
    new["event_hash"] = json!(event_hash(&new));
    Some(new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::home::names::tests::names_of;

    #[test]
    fn a_log_checks_as_whole_after_a_name_went() {
        let (mut names, key) = names_of("salary.py");
        let targets = [
            "documents/a".to_owned(),
            format!("codebase_files/{key}"),
            "documents/b".to_owned(),
        ];
        let mut before = String::new();
        let mut events = Vec::new();
        for (n, target) in targets.iter().enumerate() {
            let mut event = json!({"_key": n.to_string(), "_rev": "r", "sequence": n + 1,
                "request": {"target": target}, "request_hash": "h", "previous_hash": before});
            before = event_hash(&event);
            event["event_hash"] = json!(before);
            events.push(event);
        }
        let mut last: Option<String> = None;
        let mut before = json!("");
        for (n, event) in events.iter().enumerate() {
            let new = sealed(event, last.as_deref(), &mut names);
            assert_eq!(new.is_some(), n > 0);
            let new = new.unwrap_or_else(|| event.clone());
            if n > 0 {
                last = new["event_hash"].as_str().map(String::from);
            }
            assert_eq!(new["names_removed"] == true, n == 1);
            assert_eq!(new["previous_hash"], before);
            assert_eq!(new["event_hash"], event_hash(&new));
            assert!(!new.to_string().contains("salary"), "{new}");
            // So a request that is sent again is still known.
            assert_eq!(new["request_hash"], "h");
            before = new["event_hash"].clone();
        }
    }
}

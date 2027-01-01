//! Removing a conversation, or parts of one (g16).

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::model::{ForgetMark, ForgetParams, check_forget};
use super::put::{cut, describe, drop_unnamed};
use super::{
    CONVERSATIONS, FORGOTTEN, PART_FILES, PART_PULLS, PARTS, PULLS, busy_is_conflict,
    database_error, document_key, marked,
};
use crate::db::ArangoPool;
use crate::db::collections::CollectionProfile;
use crate::dispatch::HandlerError;
use crate::home::choose::statement;
use crate::home::links::{READINGS_AT_ONCE, links_to};
use crate::home::reading::DOCUMENTS;
use crate::home::{Stop, in_transaction};

const DOING: &str = "removing a conversation";
/// Parts whose ids one query gives. About 1,200 ids fill the largest answer to a
/// statement.
const PART_PAGE: usize = 500;

/// Remove a conversation or the named parts of it: rows, chunks, vectors and the links
/// that the reader of conversations made. A link that a person or an agent made is
/// theirs: it is counted, it stays, and it leads to nothing then.
///
/// With `mark: keep` the transaction that removes the last part writes the mark of the
/// conversation, and `mark: lift` removes the mark and nothing else. A call without
/// `mark` leaves the marks alone: what the settings ask for leaves no trace.
///
/// Each group of parts goes in a transaction of its own. A call that ends on the way
/// has removed whole parts, and the same call again removes the rest.
pub async fn forget(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
    forget_parts(pool, params).await.map_err(busy_is_conflict)
}

async fn forget_parts(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
    check_forget(&params)?;
    let conversation = params.conversation;
    // `None` in a database that holds no marks.
    let mark = marked(pool, &conversation).await?;
    if params.mark == Some(ForgetMark::Lift) {
        if mark.is_some() && !params.dry_run {
            let aql = format!("REMOVE @key IN {FORGOTTEN} OPTIONS {{ignoreErrors: true}}");
            statement(pool, &aql, json!({"key": conversation}))
                .await
                .map_err(|error| database_error(error, DOING))?;
        }
        return Ok(json!({
            "conversation": conversation, "parts": 0, "keys": [], "links": {},
            "removed": false, "forgotten": params.dry_run && mark == Some(true),
        }));
    }
    let keep = params.mark == Some(ForgetMark::Keep) && mark.is_some() && !params.dry_run;
    let from = format!("{CONVERSATIONS}/{conversation}");
    let prefix = format!("{DOCUMENTS}/{}", document_key(&conversation, ""));
    let ids = match &params.parts {
        Some(parts) => {
            let named: BTreeSet<String> = parts.iter().map(|p| format!("{prefix}{p}")).collect();
            json!(named)
        }
        None => Value::Null,
    };
    let found = part_ids(pool, &from, &ids).await?;

    let mut links: BTreeMap<String, u64> = BTreeMap::new();
    for group in found.chunks(READINGS_AT_ONCE) {
        for (collection, count) in links_to(pool, group).await?.into_values().flatten() {
            *links.entry(collection).or_default() += count;
        }
    }
    if !params.dry_run {
        let mut groups = found.chunks(READINGS_AT_ONCE).peekable();
        while let Some(group) = groups.next() {
            let last = groups.peek().is_none();
            remove(pool, &conversation, group.to_vec(), keep && last).await?;
        }
        // A row of a conversation that has no part, which only a hand can have made, or
        // the mark of one that was never stored.
        if found.is_empty() && params.parts.is_none() {
            remove(pool, &conversation, Vec::new(), keep).await?;
        }
    }
    let keys: Vec<&str> = found
        .iter()
        .filter_map(|id| id.strip_prefix(&prefix))
        .collect();
    Ok(json!({
        "conversation": conversation, "parts": found.len(), "keys": keys, "links": links,
        "removed": !params.dry_run && !found.is_empty(),
        "forgotten": keep || mark == Some(true),
    }))
}

/// The ids of the parts that the conversation holds, of the named ones when `named` is
/// a list. Page by page, because one answer cannot hold the ids of a long conversation.
async fn part_ids(
    pool: &ArangoPool,
    from: &str,
    named: &Value,
) -> Result<Vec<String>, HandlerError> {
    let aql = format!(
        "LET page = (FOR e IN {PARTS} FILTER e._from == @from AND e._to > @after \
             FILTER @ids == null OR e._to IN @ids \
             SORT e._to LIMIT {PART_PAGE} RETURN e._to) \
         RETURN page"
    );
    let mut found: Vec<String> = Vec::new();
    loop {
        let after = found.last().map_or("", String::as_str);
        let bind = json!({"from": from, "ids": named, "after": after});
        let page = statement(pool, &aql, bind)
            .await
            .map_err(|error| database_error(error, DOING))?;
        let page = page.as_array().map(Vec::as_slice).unwrap_or_default();
        found.extend(page.iter().filter_map(|id| id.as_str().map(str::to_owned)));
        if page.len() < PART_PAGE {
            return Ok(found);
        }
    }
}

async fn remove(
    pool: &ArangoPool,
    conversation: &str,
    parts: Vec<String>,
    mark: bool,
) -> Result<(), HandlerError> {
    // The profile that `put` stores in.
    let profile = CollectionProfile::documents();
    let mut written = vec![
        DOCUMENTS,
        profile.chunks,
        profile.embeddings,
        CONVERSATIONS,
        PULLS,
        PARTS,
        PART_FILES,
        PART_PULLS,
    ];
    written.extend(mark.then_some(FORGOTTEN));
    let conversation = conversation.to_owned();
    in_transaction(pool, &written, &[], DOING, move |db| async move {
        let pulls = cut(&db, &parts).await?;
        let edges = format!("FOR e IN {PARTS} FILTER e._to IN @parts REMOVE e IN {PARTS}");
        statement(&db, &edges, json!({"parts": parts})).await?;
        let keys: Vec<&str> = parts
            .iter()
            .filter_map(|id| id.split_once('/').map(|(_, key)| key))
            .collect();
        let bind = json!({"keys": keys});
        for rows in [profile.chunks, profile.embeddings] {
            let aql = format!(
                "FOR d IN {rows} FILTER d.{} IN @keys REMOVE d IN {rows}",
                profile.foreign_key
            );
            statement(&db, &aql, bind.clone()).await?;
        }
        let rows = format!("FOR d IN {DOCUMENTS} FILTER d._key IN @keys REMOVE d IN {DOCUMENTS}");
        statement(&db, &rows, bind).await?;
        drop_unnamed(&db, pulls).await?;
        describe(&db, &conversation).await?;
        if mark {
            keep_mark(&db, &conversation).await?;
        }
        Ok::<(), Stop>(())
    })
    .await
}

/// Write the mark, in the transaction that removed the last part. A part that another
/// call stored in the meantime would stay beside it, so that ends the transaction, and
/// the same call again removes the part and writes the mark.
async fn keep_mark(db: &ArangoPool, conversation: &str) -> Result<(), Stop> {
    let left =
        format!("RETURN LENGTH(FOR e IN {PARTS} FILTER e._from == @from LIMIT 1 RETURN 1) > 0");
    let from = format!("{CONVERSATIONS}/{conversation}");
    if statement(db, &left, json!({"from": from})).await? == true {
        return Err(Stop::Refused(HandlerError::Conflict(
            "another call stored a part of this conversation. The same call again does it".into(),
        )));
    }
    let aql =
        format!("INSERT {{_key: @key}} INTO {FORGOTTEN} OPTIONS {{overwriteMode: \"ignore\"}}");
    statement(db, &aql, json!({"key": conversation})).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    #[tokio::test]
    async fn a_call_out_of_shape_reaches_no_database() {
        let mut mock = Mock::new(vec![]).await;
        for refused in [
            json!({"conversation": "planted"}),
            json!({"conversation": "0".repeat(32), "parts": ["planted"]}),
            json!({"conversation": "0".repeat(32), "parts": []}),
        ] {
            let params: ForgetParams = serde_json::from_value(refused).unwrap();
            let error = forget(&mock.pool, params).await.unwrap_err().to_string();
            assert!(!error.contains("planted"), "{error}");
        }
        assert!(mock.events.try_recv().is_err());
    }

    /// The reply tells of the mark also when the call names parts.
    #[tokio::test]
    async fn a_removal_of_named_parts_tells_of_the_mark() {
        for is_marked in [false, true] {
            let mock = Mock::new(vec![page(json!(is_marked)), page(json!([]))]).await;
            let call = json!({"conversation": "0".repeat(32), "parts": ["t0001"]});
            let reply = forget(&mock.pool, params(call)).await.unwrap();
            assert_eq!(reply["forgotten"], is_marked);
        }
    }

    fn page(rows: Value) -> Reply {
        Reply::page(json!({"result": [rows], "hasMore": false}))
    }

    fn params(value: Value) -> ForgetParams {
        serde_json::from_value(value).unwrap()
    }

    /// A removal of named parts is what the settings ask for, which keeps no mark.
    #[tokio::test]
    async fn a_mark_is_for_a_whole_conversation_only() {
        let mut mock = Mock::new(vec![]).await;
        for mark in ["keep", "lift"] {
            let call = json!({"conversation": "0".repeat(32), "parts": ["t0001"], "mark": mark});
            let error = forget(&mock.pool, params(call)).await.unwrap_err();
            assert!(error.to_string().contains("'mark'"), "{error}");
        }
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_lift_removes_no_part() {
        for dry_run in [false, true] {
            let mut mock = Mock::new(vec![page(json!(true)), page(json!(null))]).await;
            let call = json!({"conversation": "0".repeat(32), "mark": "lift", "dry_run": dry_run});
            let reply = forget(&mock.pool, params(call)).await.unwrap();
            assert_eq!(
                (&reply["parts"], &reply["removed"], &reply["forgotten"]),
                (&json!(0), &json!(false), &json!(dry_run))
            );
            mock.event("POST cursor").await;
            if !dry_run {
                let sent = mock.event("POST cursor").await;
                assert!(sent["query"].as_str().unwrap().starts_with("REMOVE @key"));
            }
            assert!(mock.events.try_recv().is_err());
        }
    }

    /// The ids of about 1,200 parts are more than one answer may hold.
    #[tokio::test]
    async fn the_parts_of_a_long_conversation_are_asked_for_page_by_page() {
        let conversation = "0".repeat(32);
        let ids: Vec<String> = (1..=1_500)
            .map(|n| {
                format!(
                    "{DOCUMENTS}/{}",
                    document_key(&conversation, &format!("t{n:04}"))
                )
            })
            .collect();
        // First whether it is marked.
        let mut replies = vec![page(json!(false))];
        replies.extend(ids.chunks(PART_PAGE).map(|ids| page(json!(ids))));
        // The last page is full, so one more says that there is nothing after it.
        replies.push(page(json!([])));
        // No collection of authored links, for each group of parts.
        replies
            .extend((0..ids.len() / READINGS_AT_ONCE).map(|_| Reply::page(json!({"result": []}))));
        let mut mock = Mock::new(replies).await;
        let params = json!({"conversation": conversation, "dry_run": true});
        let params: ForgetParams = serde_json::from_value(params).unwrap();
        let reply = forget(&mock.pool, params).await.unwrap();
        mock.event("POST cursor").await;
        assert_eq!(reply["parts"], 1_500);
        assert_eq!(reply["keys"][1_499], "t1500");
        for after in ["", &ids[499], &ids[999], &ids[1_499]] {
            let sent = mock.event("POST cursor").await;
            assert_eq!(sent["bindVars"]["after"], after);
        }
    }

    /// A lock that was not free in time (18) and rows that another call wrote (1200) are
    /// worth the same call again, which `CONFLICT` says.
    #[tokio::test]
    async fn a_busy_database_is_a_conflict() {
        for error_num in [18, 1200] {
            let busy = || Reply {
                status: 500,
                body: json!({"error": true, "code": 500, "errorNum": error_num,
                    "errorMessage": "planted"}),
                gate: None,
            };
            let conversation = "0".repeat(32);
            let id = format!("{DOCUMENTS}/{}", document_key(&conversation, "t0001"));
            // At the first query, and where the transaction begins.
            let begin = vec![
                page(json!(false)),
                page(json!([id])),
                Reply::page(json!({"result": []})),
                busy(),
            ];
            for replies in [vec![busy()], begin] {
                let mock = Mock::new(replies).await;
                let params = json!({"conversation": conversation});
                let params: ForgetParams = serde_json::from_value(params).unwrap();
                let error = forget(&mock.pool, params).await.unwrap_err();
                let code = crate::service::handler_error_code(&error);
                assert_eq!(code, "CONFLICT", "{error_num}: {error}");
                assert!(!error.to_string().contains("planted"), "{error}");
            }
        }
    }
}

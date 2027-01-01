//! Removing a conversation, or parts of one (g16).

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::model::{ForgetParams, check_forget};
use super::put::{cut, describe, drop_unnamed};
use super::{
    CONVERSATIONS, PART_FILES, PART_PULLS, PARTS, PULLS, busy_is_conflict, database_error,
    document_key,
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
/// Each group of parts goes in a transaction of its own. A call that ends on the way
/// has removed whole parts, and the same call again removes the rest.
pub async fn forget(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
    forget_parts(pool, params).await.map_err(busy_is_conflict)
}

async fn forget_parts(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
    check_forget(&params)?;
    let conversation = params.conversation;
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
        for group in found.chunks(READINGS_AT_ONCE) {
            remove(pool, &conversation, group.to_vec()).await?;
        }
        // A row of a conversation that has no part, which only a hand can have made.
        if found.is_empty() && params.parts.is_none() {
            remove(pool, &conversation, Vec::new()).await?;
        }
    }
    let keys: Vec<&str> = found
        .iter()
        .filter_map(|id| id.strip_prefix(&prefix))
        .collect();
    Ok(json!({
        "conversation": conversation, "parts": found.len(), "keys": keys, "links": links,
        "removed": !params.dry_run && !found.is_empty(),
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
) -> Result<(), HandlerError> {
    // The profile that `put` stores in.
    let profile = CollectionProfile::documents();
    let written = [
        DOCUMENTS,
        profile.chunks,
        profile.embeddings,
        CONVERSATIONS,
        PULLS,
        PARTS,
        PART_FILES,
        PART_PULLS,
    ];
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
        Ok::<(), Stop>(())
    })
    .await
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

    fn page(rows: Value) -> Reply {
        Reply::page(json!({"result": [rows], "hasMore": false}))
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
        let mut replies: Vec<Reply> = ids.chunks(PART_PAGE).map(|ids| page(json!(ids))).collect();
        // The last page is full, so one more says that there is nothing after it.
        replies.push(page(json!([])));
        // No collection of authored links, for each group of parts.
        replies
            .extend((0..ids.len() / READINGS_AT_ONCE).map(|_| Reply::page(json!({"result": []}))));
        let mut mock = Mock::new(replies).await;
        let params = json!({"conversation": conversation, "dry_run": true});
        let params: ForgetParams = serde_json::from_value(params).unwrap();
        let reply = forget(&mock.pool, params).await.unwrap();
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

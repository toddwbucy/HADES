//! Removing a conversation, or parts of one (g16).

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::model::{ForgetParams, check_forget};
use super::put::{cut, describe, drop_unnamed};
use super::{CONVERSATIONS, PART_FILES, PART_PULLS, PARTS, PULLS, database_error, document_key};
use crate::db::ArangoPool;
use crate::db::collections::CollectionProfile;
use crate::dispatch::HandlerError;
use crate::home::choose::statement;
use crate::home::links::{READINGS_AT_ONCE, links_to};
use crate::home::reading::DOCUMENTS;
use crate::home::{Stop, in_transaction};

const DOING: &str = "removing a conversation";

/// Remove a conversation or the named parts of it: rows, chunks, vectors and the links
/// that the reader of conversations made. A link that a person or an agent made is
/// theirs: it is counted, it stays, and it leads to nothing then.
///
/// Each group of parts goes in a transaction of its own. A call that ends on the way
/// has removed whole parts, and the same call again removes the rest.
pub async fn forget(pool: &ArangoPool, params: ForgetParams) -> Result<Value, HandlerError> {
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
    let aql = format!(
        "LET ids = (FOR e IN {PARTS} FILTER e._from == @from \
             FILTER @ids == null OR e._to IN @ids SORT e._to RETURN e._to) \
         RETURN ids"
    );
    let found = statement(pool, &aql, json!({"from": from, "ids": ids}))
        .await
        .map_err(|error| database_error(error, DOING))?;
    let found: Vec<String> = found
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|id| id.as_str().map(str::to_owned))
        .collect();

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

async fn remove(
    pool: &ArangoPool,
    conversation: &str,
    parts: Vec<String>,
) -> Result<(), HandlerError> {
    let profile = CollectionProfile::default_profile();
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
    use crate::cursor_mock::Mock;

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
}

//! The mark that says the summary is older than the map (g11, s55).

use std::time::Duration;

use tracing::{debug, warn};

use super::{GROUPS, HEAD};
use crate::db::query::{self, ExecutionTarget};
use crate::db::{ArangoError, ArangoPool};

/// ArangoDB's "write-write conflict": another write holds the head row.
pub(super) const WRITE_CONFLICT: u32 = 1200;
/// ArangoDB's "unique constraint violated": of two first marks, the other one
/// made the head row.
pub(super) const UNIQUE_VIOLATED: u32 = 1210;
/// ArangoDB's "collection or view not found".
const COLLECTION_NOT_FOUND: u32 = 1203;
/// How often a mark is tried when another write got in its way.
const TRIES: u32 = 3;
/// The time for the mark, every try included. The caller's write is committed,
/// and its reply waits for this.
const TIME_LIMIT: Duration = Duration::from_secs(2);

/// Mark the summary as old. Never fails its caller: the write it follows is committed.
///
/// It runs after that write's transaction and not inside it. A transaction that
/// names a missing collection fails whole, so a database whose schema file was
/// not applied again would stop taking map writes. A lost mark does no harm:
/// every batch that changes the map raises its revision, and a reader compares
/// that and the row counts too (`Freshness` in `overview.rs`).
pub async fn mark_old(pool: &ArangoPool) {
    match tokio::time::timeout(TIME_LIMIT, mark(pool)).await {
        Ok(Ok(())) => {}
        Ok(Err(ArangoError::Api {
            error_num: COLLECTION_NOT_FOUND,
            ..
        })) => debug!("no summary to mark: this database has no {GROUPS}"),
        Ok(Err(error)) => warn!(%error, "the summary was not marked as old"),
        // The last request may still arrive, so this does not say "not marked".
        Err(_) => warn!("no answer to the mark on the summary within {TIME_LIMIT:?}"),
    }
}

async fn mark(pool: &ArangoPool) -> Result<(), ArangoError> {
    let aql = format!(
        r#"UPSERT {{_key: "{HEAD}"}}
             INSERT {{_key: "{HEAD}", mark: 1, marked_at: DATE_NOW(), next: 1}}
             UPDATE {{mark: OLD.mark + 1, marked_at: DATE_NOW()}}
             IN {GROUPS}"#
    );
    let mut tries = 1;
    loop {
        match query::query_single(pool, &aql, None, ExecutionTarget::Writer).await {
            Err(ArangoError::Api {
                error_num: WRITE_CONFLICT | UNIQUE_VIOLATED,
                ..
            }) if tries < TRIES => tries += 1,
            result => return result.map(|_| ()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde_json::{Value, json};
    use tokio::sync::Notify;

    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    fn failure(status: u16, number: u32) -> Reply {
        Reply {
            status,
            body: json!({
                "error": true, "code": status, "errorNum": number, "errorMessage": "fixture"
            }),
            gate: None,
        }
    }

    fn done() -> Reply {
        Reply::page(json!({"result": [], "hasMore": false}))
    }

    /// Run `mark_old` against scripted replies. Returns the statements it sent.
    async fn sent(replies: Vec<Reply>) -> Vec<Value> {
        let mut mock = Mock::new(replies).await;
        mark_old(&mock.pool).await;
        let mut sent = Vec::new();
        while let Ok((request, body)) = mock.events.try_recv() {
            assert_eq!(request, "POST cursor");
            sent.push(body);
        }
        sent
    }

    #[tokio::test]
    async fn a_mark_is_one_statement_without_bind_variables() {
        let sent = sent(vec![done(), done()]).await;
        assert_eq!(sent.len(), 1);
        assert!(sent[0].get("bindVars").is_none());
        let words: Vec<&str> = sent[0]["query"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .collect();
        assert_eq!(
            words.join(" "),
            "UPSERT {_key: \"head\"} \
             INSERT {_key: \"head\", mark: 1, marked_at: DATE_NOW(), next: 1} \
             UPDATE {mark: OLD.mark + 1, marked_at: DATE_NOW()} \
             IN hades_nav_groups"
        );
    }

    #[tokio::test]
    async fn a_conflict_is_tried_three_times_in_all() {
        let twice = vec![failure(409, 1200), failure(409, 1210), done(), done()];
        assert_eq!(sent(twice).await.len(), 3);
        let always = (0..4).map(|_| failure(409, 1200)).collect();
        assert_eq!(sent(always).await.len(), 3);
    }

    #[tokio::test]
    async fn another_failure_is_not_tried_again() {
        for (status, number) in [(404, 1203), (403, 11), (500, 4)] {
            let replies = vec![failure(status, number), done()];
            assert_eq!(sent(replies).await.len(), 1, "error {number}");
        }
    }

    #[tokio::test]
    async fn two_seconds_cover_every_try_and_a_request_that_hangs() {
        // The first try takes 1.5 seconds and the second never ends. A limit on
        // each try instead of on the whole would give up after 3.5 seconds.
        let (slow, never) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let mut conflict = failure(409, 1200);
        conflict.gate = Some(slow.clone());
        let mut mock = Mock::new(vec![conflict, Reply::blocked(json!({}), never)]).await;
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1_500)).await;
            slow.notify_one();
        });

        let started = Instant::now();
        let marked = tokio::time::timeout(Duration::from_secs(10), mark_old(&mock.pool)).await;
        let took = started.elapsed();
        assert!(marked.is_ok(), "a request that hangs held the caller");
        assert!(took >= Duration::from_millis(1_900), "{took:?}");
        assert!(took < Duration::from_secs(3), "{took:?}");
        mock.event("POST cursor").await;
        mock.event("POST cursor").await;
    }
}

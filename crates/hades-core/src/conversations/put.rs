//! Storing one part of a conversation (g16).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::model::{PartBody, PutParams, check, hex, invalid};
use super::{
    CONVERSATIONS, FORGOTTEN, KIND, PART_FILES, PART_PULLS, PARTS, PULLS, SOURCE, busy_is_conflict,
    database_error, document_key, has_no_collection, is_marked, marked,
};
use crate::chunking::TokenChunking;
use crate::config::HadesConfig;
use crate::db::collections::CollectionProfile;
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;
use crate::home::FILES;
use crate::home::choose::statement;
use crate::home::reading::DOCUMENTS;
use crate::persephone::embedding::{EmbeddingClient, EmbeddingError};
use crate::pipeline::{Beside, Pipeline, PipelineConfig, PipelineError};

/// Store one part with its chunks, vectors and links, in place of what it held before.
///
/// A part whose hash is held is not stored again, and without a body the call only says
/// whether it is. Both are refused for a conversation that is marked as forgotten, so
/// that whoever asks takes nothing of it for stored. The embedding is made before the transaction, so a call that fails
/// leaves the part as it was.
pub async fn put(
    pool: &ArangoPool,
    config: &HadesConfig,
    params: PutParams,
) -> Result<Value, HandlerError> {
    put_part(pool, config, params)
        .await
        .map_err(busy_is_conflict)
}

async fn put_part(
    pool: &ArangoPool,
    config: &HadesConfig,
    params: PutParams,
) -> Result<Value, HandlerError> {
    check(&params)?;
    let key = document_key(&params.conversation, &params.part);
    // `None` in a database from before the marks, which holds none.
    let has_marks = match marked(pool, &params.conversation).await? {
        Some(true) => return Err(HandlerError::ConversationForgotten),
        other => other.is_some(),
    };
    let held = format!(
        "FOR d IN {DOCUMENTS} FILTER d._key == @key AND d.sha256 == @sha256 LIMIT 1 RETURN true"
    );
    let bind = json!({"key": key, "sha256": params.sha256});
    let held = statement(pool, &held, bind)
        .await
        .map_err(|error| database_error(error, "looking for a part of a conversation"))?;
    // What this call wrote, so nothing for a part that is held.
    let nothing = |held: bool| json!({"held": held, "stored": false, "chunks": 0, "links": 0, "not_on_map": 0});
    let body = match params.body {
        Some(body) if held != true => body,
        _ => return Ok(nothing(held == true)),
    };

    let asked = body.files.len() + body.pulls.len();
    let mapped = std::sync::Arc::new(std::sync::Mutex::new(0));
    let made = mapped.clone();
    let row = fields(&params.conversation, &params.part, &params.sha256, &body);
    let text = body.text.clone();
    let conversation = params.conversation;
    let document = key.clone();
    // Looked for again under the locks, because a forget can have come in between.
    let refused = std::sync::Arc::new(AtomicBool::new(false));
    let refuse = refused.clone();
    let outside = pool.clone();
    let mut written = vec![CONVERSATIONS, PULLS, PARTS, PART_FILES, PART_PULLS];
    // Also written, so that its lock keeps a forget out until this part is committed.
    written.extend(has_marks.then_some(FORGOTTEN));
    let beside = Beside {
        fields: row,
        written,
        read: vec![FILES],
        work: Some(Box::new(move |db| {
            Box::pin(async move {
                if is_marked_by_now(&db, &outside, has_marks, &conversation).await? {
                    refuse.store(true, Ordering::Relaxed);
                    // Any error ends the transaction, and nothing of the part stays.
                    return Err(ArangoError::Request("the conversation is forgotten".into()));
                }
                let count = links(&db, &conversation, &document, &body).await?;
                *made.lock().expect("no holder of this lock panics") = count;
                Ok(())
            })
        })),
    };
    let chunks = match store(pool, config, &key, &text, beside).await {
        Err(_) if refused.load(Ordering::Relaxed) => {
            return Err(HandlerError::ConversationForgotten);
        }
        other => other?,
    };
    let links = *mapped.lock().expect("no holder of this lock panics");
    Ok(json!({
        "held": false, "stored": true, "chunks": chunks, "links": links,
        "not_on_map": asked - links,
    }))
}

/// Whether the conversation is marked when its part is written. Without a collection of
/// marks at the start of the call, the transaction `db` did not name it and cannot read
/// it. A schema file can have made it since. Then the look goes `outside`: a forget
/// writes the collections that this transaction holds, so its mark is committed by now,
/// or comes after this part and takes the part with it.
async fn is_marked_by_now(
    db: &ArangoPool,
    outside: &ArangoPool,
    has_marks: bool,
    conversation: &str,
) -> Result<bool, ArangoError> {
    if has_marks {
        return is_marked(db, conversation).await;
    }
    match is_marked(outside, conversation).await {
        Err(error) if has_no_collection(&error) => Ok(false),
        other => other,
    }
}

/// What a search can filter by and what a hit shows.
fn fields(conversation: &str, part: &str, sha256: &str, body: &PartBody) -> Map<String, Value> {
    let fields = json!({
        "kind": KIND, "source": SOURCE, "title": body.title, "project": body.project,
        "speaker": body.speaker, "branch": body.branch, "started_at": body.started_at,
        "ended_at": body.ended_at, "conversation": conversation, "part": part,
        "sha256": sha256,
    });
    match fields {
        Value::Object(fields) => fields,
        _ => Map::new(),
    }
}

async fn store(
    pool: &ArangoPool,
    config: &HadesConfig,
    key: &str,
    text: &str,
    beside: Beside,
) -> Result<usize, HandlerError> {
    let embedder = EmbeddingClient::connect_at(&config.embedding.service.socket)
        .await
        .map_err(not_embedded)?;
    // Not the environment's profile: the held check and the links name `documents`.
    let profile = CollectionProfile::documents();
    let settings = PipelineConfig {
        prechunk: config.chunking.prechunk.clone(),
        late_chunking: config.chunking.document_late_chunking,
        profile,
        embed_task: profile.passage_task.to_owned(),
        embed_batch_size: Some(config.embedding.batch.size),
        ..PipelineConfig::default()
    };
    let chunker = TokenChunking {
        chunk_size: config.embedding.chunking.size_tokens as usize,
        overlap: config.embedding.chunking.overlap_tokens as usize,
    };
    Pipeline::for_text(embedder, pool.clone(), settings)
        .process_text(text, key, beside, &chunker)
        .await
        .map_err(|error| match error {
            PipelineError::Database(source) => {
                database_error(source, "storing a part of a conversation")
            }
            PipelineError::Embedding(error) => not_embedded(error),
            PipelineError::EmptyChunks => invalid("text", "a part has a text"),
            // Its text can be one of another program.
            _ => HandlerError::ServiceError("the part was not embedded".into()),
        })
}

/// An embedder's own message can repeat what it was sent, so only the kind is told.
fn not_embedded(error: EmbeddingError) -> HandlerError {
    let why = match error {
        EmbeddingError::Timeout(seconds) => format!("did not answer in {seconds} seconds"),
        EmbeddingError::Http { status, .. } => format!("answered with HTTP status {status}"),
        EmbeddingError::Connection(_) | EmbeddingError::Io(_) => "cannot be reached".into(),
        _ => "gave no answer that can be used".into(),
    };
    HandlerError::ServiceError(format!("the part was not embedded: the embedder {why}"))
}

/// The links of a part in place of its old ones, and the row of its conversation. It
/// runs in the transaction of the part and says how many links there are.
async fn links(
    db: &ArangoPool,
    conversation: &str,
    document: &str,
    body: &PartBody,
) -> Result<usize, ArangoError> {
    let part = format!("{DOCUMENTS}/{document}");
    let old = cut(db, std::slice::from_ref(&part)).await?;

    let edge = format!(
        "INSERT {{_key: @key, _from: @from, _to: @to}} INTO {PARTS} \
           OPTIONS {{overwriteMode: \"replace\"}}"
    );
    let from = format!("{CONVERSATIONS}/{conversation}");
    let bind = json!({"key": document, "from": from, "to": part});
    statement(db, &edge, bind).await?;

    // Read under the locks: a file that left the map since the call began gets none.
    let files = format!(
        "LET made = (FOR f IN @files \
             FOR row IN {FILES} FILTER row._key == f.key \
             INSERT {{_key: CONCAT(@document, \"_\", f.key), _from: @part, _to: row._id, \
               how: f.how, count: f.count, last_at: f.last_at}} INTO {PART_FILES} \
             RETURN 1) \
         RETURN LENGTH(made)"
    );
    let bind = json!({"files": body.files, "document": document, "part": part});
    let files = statement(db, &files, bind).await?;

    let named: Vec<Value> = body
        .pulls
        .iter()
        .map(|pull| {
            json!({"key": pull_key(&pull.repository, pull.number),
                "repository": pull.repository, "number": pull.number})
        })
        .collect();
    let pulls = format!(
        "FOR p IN @pulls INSERT {{_key: p.key, repository: p.repository, number: p.number}} \
           INTO {PULLS} OPTIONS {{overwriteMode: \"ignore\"}}"
    );
    statement(db, &pulls, json!({"pulls": named})).await?;
    let edges = format!(
        "FOR p IN @pulls INSERT {{_key: CONCAT(@document, \"_\", p.key), _from: @part, \
           _to: CONCAT(\"{PULLS}/\", p.key)}} INTO {PART_PULLS}"
    );
    let bind = json!({"pulls": named, "document": document, "part": part});
    statement(db, &edges, bind).await?;

    drop_unnamed(db, old).await?;
    describe(db, conversation).await?;
    let files = files.as_u64().unwrap_or(0) as usize;
    Ok(files + body.pulls.len())
}

/// The key of a pull request's row.
fn pull_key(repository: &str, number: u64) -> String {
    hex(&Sha256::digest(format!("{repository}\0{number}")))[..32].to_owned()
}

/// Links to pull requests that one statement removes. Its answer holds their ids, and
/// about 1,300 fill the largest answer to a statement.
const CUT_PAGE: usize = 1_000;

/// Remove the links of these parts to files and pull requests, and give the ids of the
/// pull requests.
pub(super) async fn cut(db: &ArangoPool, parts: &[String]) -> Result<Value, ArangoError> {
    let bind = json!({"parts": parts});
    let files = format!("FOR e IN {PART_FILES} FILTER e._from IN @parts REMOVE e IN {PART_FILES}");
    statement(db, &files, bind.clone()).await?;
    let pulls = format!(
        "LET cut = (FOR e IN {PART_PULLS} FILTER e._from IN @parts LIMIT {CUT_PAGE} \
           REMOVE e IN {PART_PULLS} RETURN OLD._to) \
         RETURN cut"
    );
    let mut named = BTreeSet::new();
    loop {
        let page = statement(db, &pulls, bind.clone()).await?;
        let page = page.as_array().map(Vec::as_slice).unwrap_or_default();
        named.extend(page.iter().filter_map(|id| id.as_str().map(str::to_owned)));
        if page.len() < CUT_PAGE {
            return Ok(json!(named));
        }
    }
}

/// Remove those of these pull requests that no part names any more.
pub(super) async fn drop_unnamed(db: &ArangoPool, pulls: Value) -> Result<(), ArangoError> {
    let aql = format!(
        "FOR id IN @pulls \
           FILTER LENGTH(FOR e IN {PART_PULLS} FILTER e._to == id LIMIT 1 RETURN 1) == 0 \
           REMOVE PARSE_KEY(id) IN {PULLS} OPTIONS {{ignoreErrors: true}}"
    );
    let bind = json!({"pulls": pulls.as_array().cloned().unwrap_or_default()});
    statement(db, &aql, bind).await?;
    Ok(())
}

/// Write the row of a conversation by the parts that it has now, or remove it when it
/// has none. Its title is the one of the last part of the talk.
pub(super) async fn describe(db: &ArangoPool, conversation: &str) -> Result<(), ArangoError> {
    // Field by field, so that the server holds no text of a part for it.
    let aql = format!(
        "LET parts = (FOR e IN {PARTS} FILTER e._from == @id \
             FOR d IN {DOCUMENTS} FILTER d._id == e._to \
             RETURN {{title: d.title, project: d.project, branch: d.branch, \
               speaker: d.speaker, part: d.part, started_at: d.started_at, \
               ended_at: d.ended_at}}) \
         LET last = FIRST(FOR p IN parts \
             SORT p.speaker == \"talk\" DESC, p.ended_at DESC, p.part DESC LIMIT 1 RETURN p) \
         RETURN last == null ? null : {{_key: @key, source: @source, title: last.title, \
           project: last.project, branch: last.branch, started_at: MIN(parts[*].started_at), \
           ended_at: MAX(parts[*].ended_at), parts: LENGTH(parts)}}"
    );
    let id = format!("{CONVERSATIONS}/{conversation}");
    let bind = json!({"id": id, "key": conversation, "source": SOURCE});
    let row = statement(db, &aql, bind).await?;
    let (aql, bind) = if row.is_null() {
        let aql = format!("REMOVE @key IN {CONVERSATIONS} OPTIONS {{ignoreErrors: true}}");
        (aql, json!({"key": conversation}))
    } else {
        let aql =
            format!("INSERT @row INTO {CONVERSATIONS} OPTIONS {{overwriteMode: \"replace\"}}");
        (aql, json!({"row": row}))
    };
    statement(db, &aql, bind).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    fn call() -> PutParams {
        let call = include_str!("../../testdata/conversations/put_call.json");
        serde_json::from_str(call).unwrap()
    }

    fn answer(result: Value) -> Reply {
        Reply::page(json!({"result": result, "hasMore": false}))
    }

    /// The pull requests of 50 parts can be more than one answer may hold.
    #[tokio::test]
    async fn the_links_of_many_parts_are_cut_page_by_page() {
        let ids: Vec<String> = (0..1_500)
            .map(|n| format!("{PULLS}/{}", pull_key("example/demo", n)))
            .collect();
        let mock = Mock::new(vec![
            Reply::page(json!({"result": [], "hasMore": false})),
            answer(json!([ids[..1_000]])),
            answer(json!([ids[1_000..]])),
        ])
        .await;
        let cut = cut(&mock.pool, &["documents/a".into()]).await.unwrap();
        assert_eq!(cut.as_array().unwrap().len(), 1_500);
    }

    #[tokio::test]
    async fn a_call_out_of_shape_reaches_no_database() {
        let mut mock = Mock::new(vec![]).await;
        let mut params = call();
        params.sha256 = "0".repeat(64);
        let error = put(&mock.pool, &HadesConfig::default(), params).await;
        assert!(error.unwrap_err().to_string().contains("sha256"));
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_held_part_asks_once_and_embeds_nothing() {
        let mut mock = Mock::new(vec![answer(json!([false])), answer(json!([true]))]).await;
        // There is no embedder at this place, so a call to one would fail.
        let mut config = HadesConfig::default();
        config.embedding.service.socket = "/nowhere/embed.sock".into();
        let reply = put(&mock.pool, &config, call()).await.unwrap();
        assert_eq!(
            (&reply["held"], &reply["stored"]),
            (&json!(true), &json!(false))
        );
        mock.event("POST cursor").await;
        mock.event("POST cursor").await;
        assert!(mock.events.try_recv().is_err());
    }

    /// The question too, so that the front end claims no message for it.
    #[tokio::test]
    async fn a_marked_conversation_is_refused_and_asked_nothing_more() {
        for body in [true, false] {
            let mut mock = Mock::new(vec![answer(json!([true]))]).await;
            let mut params = call();
            params.body = params.body.filter(|_| body);
            let error = put(&mock.pool, &HadesConfig::default(), params).await;
            let error = error.unwrap_err();
            let code = crate::service::handler_error_code(&error);
            assert_eq!(code, "CONVERSATION_FORGOTTEN", "{error}");
            mock.event("POST cursor").await;
            assert!(mock.events.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn a_database_without_the_collection_of_marks_answers_as_before() {
        let missing = Reply {
            status: 404,
            body: json!({"error": true, "code": 404, "errorNum": 1203,
                "errorMessage": "collection or view not found"}),
            gate: None,
        };
        let mock = Mock::new(vec![missing, answer(json!([true]))]).await;
        let reply = put(&mock.pool, &HadesConfig::default(), call()).await;
        assert_eq!(reply.unwrap()["held"], true);
    }

    /// The collection of marks, and a mark in it, can be made while the part is embedded.
    #[tokio::test]
    async fn a_mark_that_came_during_the_call_is_seen() {
        let missing = || Reply {
            status: 404,
            body: json!({"error": true, "code": 404, "errorNum": 1203,
                "errorMessage": "collection or view not found"}),
            gate: None,
        };
        for (reply, expected) in [
            (missing(), false),
            (answer(json!([false])), false),
            (answer(json!([true])), true),
        ] {
            let inside = Mock::new(vec![]).await;
            let outside = Mock::new(vec![reply]).await;
            let found = is_marked_by_now(&inside.pool, &outside.pool, false, "c").await;
            assert_eq!(found.unwrap(), expected);
        }
    }

    #[tokio::test]
    async fn an_embedder_that_is_away_is_told_without_the_text() {
        let mock = Mock::new(vec![answer(json!([false])), answer(json!([]))]).await;
        let mut config = HadesConfig::default();
        config.embedding.service.socket = "/nowhere/embed.sock".into();
        let error = put(&mock.pool, &config, call()).await.unwrap_err();
        let error = error.to_string();
        assert!(error.contains("the part was not embedded"), "{error}");
        assert!(!error.contains("nowhere"), "{error}");
    }

    #[test]
    fn an_answer_of_the_embedder_is_not_repeated() {
        let error = not_embedded(EmbeddingError::Http {
            status: 422,
            message: "input: planted words".into(),
        });
        let error = error.to_string();
        assert!(
            error.contains("422") && !error.contains("planted"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_put_that_meets_a_busy_database_is_a_conflict() {
        for error_num in [18, 1200] {
            let mock = Mock::new(vec![Reply {
                status: 409,
                body: json!({"error": true, "code": 409, "errorNum": error_num,
                    "errorMessage": "planted"}),
                gate: None,
            }])
            .await;
            let error = put(&mock.pool, &HadesConfig::default(), call()).await;
            let error = error.unwrap_err();
            let code = crate::service::handler_error_code(&error);
            assert_eq!(code, "CONFLICT", "{error_num}: {error}");
        }
    }

    #[test]
    fn a_database_without_the_collections_is_told_what_it_lacks() {
        let source = ArangoError::Api {
            status: 404,
            error_num: 1203,
            message: "collection or view not found".into(),
            body: Value::Null,
        };
        let error = database_error(source, "storing").to_string();
        assert!(error.contains("home.yaml"), "{error}");
    }
}

use std::sync::{Arc, Mutex};

use hades_core::config::HadesConfig;
use hades_core::db::segment::{collection_segment, document_path};
use hades_core::db::{ArangoClient, ArangoError, ArangoPool, transaction};
use hades_core::dispatch::{
    DaemonCommand, DispatchError, HandlerError, KgAddNodeParams, KgCreateParams, dispatch,
};
use hades_core::test_support::{AccountFixture, TestAccount, with_temp_accounts};
use hades_core::workspace::{
    self, AGENT_GRANTS, COLLECTIONS, Caller, CallerRole, ENTRIES, WriteRequest,
};
use http::Method;
use serde_json::{Value, json};

/// A refusal by a login that may not enter the database at all. A broken login
/// answers 401 too, so inside an account's own database use `forbidden`.
fn refused_by_arangodb(error: &ArangoError) -> bool {
    matches!(
        error,
        ArangoError::Api {
            status: 401 | 403,
            ..
        } | ArangoError::Http {
            status: 401 | 403,
            ..
        }
    )
}

/// No HADES check is in this path: a bare client, one login, one database.
#[tokio::test]
async fn arangodb_itself_refuses_a_login_outside_its_own_database() {
    with_temp_accounts("wall", |fx| async move {
        for own in [&fx.a, &fx.b, &fx.shared] {
            fx.client(own, &own.database)
                .get("collection")
                .await
                .unwrap_or_else(|e| panic!("{} on its own database: {e}", own.user));
        }
        for (who, database) in [
            (&fx.a, &fx.b.database),
            (&fx.b, &fx.a.database),
            (&fx.a, &fx.shared.database),
            (&fx.a, &"_system".to_string()),
            (&fx.shared, &fx.a.database),
            (&fx.shared, &fx.b.database),
        ] {
            let error = fx
                .client(who, database)
                .get("collection")
                .await
                .unwrap_err();
            assert!(
                refused_by_arangodb(&error),
                "{} on {database}: {error}",
                who.user
            );
        }
    })
    .await;
}

/// Review Focus 5.
#[tokio::test]
async fn a_refused_login_names_no_secret() {
    with_temp_accounts("secret", |fx| async move {
        let wrong = hades_core::test_support::TestAccount {
            user: fx.a.user.clone(),
            password: "wrong-s3cret-value".into(),
            database: fx.a.database.clone(),
        };
        let error = fx
            .client(&wrong, &fx.a.database)
            .get("collection")
            .await
            .unwrap_err();
        assert!(refused_by_arangodb(&error), "{error}");
        let shown = format!("{error} {error:?}");
        assert!(
            !shown.contains("wrong-s3cret-value") && !shown.contains("Basic "),
            "{shown}"
        );
    })
    .await;
}

/// ArangoDB knew the login and refused what it asked: 403 and nothing else.
/// `sent` names the request, so that a failure in CI says how ArangoDB behaved.
#[track_caller]
fn forbidden(sent: &str, answer: Result<Value, ArangoError>) {
    match answer {
        Err(ArangoError::Api { status: 403, .. } | ArangoError::Http { status: 403, .. }) => {}
        Err(other) => panic!("{sent}: expected status 403, got {other:?}"),
        Ok(reply) => panic!("{sent}: expected status 403, ArangoDB accepted it: {reply}"),
    }
}

#[track_caller]
fn accepted(sent: &str, answer: Result<Value, ArangoError>) -> Value {
    answer.unwrap_or_else(|error| panic!("{sent}: expected success, got {error:?}"))
}

/// A pool on A's database, logged in as `account`.
fn pool(fx: &AccountFixture, account: &TestAccount) -> ArangoPool {
    let client = fx.client(account, &fx.a.database);
    ArangoPool::new(client.clone(), client)
}

fn node(key: &str) -> DaemonCommand {
    DaemonCommand::KgAddNode(KgAddNodeParams {
        graph: "notes".into(),
        key: key.into(),
        data: json!({"label": "n"}),
    })
}

/// A's own login makes the graph `notes`, with the row `mine` in it. That
/// also makes the collection `documents`.
async fn make_graph(fx: &AccountFixture) {
    let (pool, config) = (pool(fx, &fx.a), HadesConfig::default());
    let create = DaemonCommand::KgCreate(KgCreateParams {
        name: "notes".into(),
    });
    for (sent, command) in [("kg.create", create), ("kg.add_node", node("mine"))] {
        dispatch(&pool, &config, command)
            .await
            .unwrap_or_else(|error| panic!("{sent} as the owner: {error:?}"));
    }
}

/// Every name in this file is a good one, so a refusal is a mistake in the test.
#[track_caller]
fn segment(collection: &str) -> String {
    collection_segment(collection).unwrap()
}

async fn count(client: &ArangoClient, collection: &str) -> Value {
    let path = format!("collection/{}/count", segment(collection));
    accepted(&format!("GET {path}"), client.get(&path).await)["count"].clone()
}

/// The check of g8 step 3. No HADES gate is in this path: bare clients, and
/// `dispatch` below the service layer that holds the tier check.
#[tokio::test]
async fn arangodb_holds_the_agent_account_to_the_workspace_collections() {
    with_temp_accounts("agent", |fx| async move {
        let agent = fx.make_agent(&fx.a).await;
        make_graph(&fx).await;
        let owner = fx.client(&fx.a, &fx.a.database);
        let bare = fx.client(&agent, &fx.a.database);

        // The graph: refused for the bare login, and for the command itself.
        forbidden(
            "POST document/notes_nodes",
            bare.post("document/notes_nodes", &json!({"_key": "x"}))
                .await,
        );
        match dispatch(&pool(&fx, &agent), &HadesConfig::default(), node("theirs")).await {
            // The command lists the graphs before it inserts. The context says
            // that the insert was refused, and not that reading.
            Err(DispatchError::Handler(HandlerError::Query { context, source })) => {
                assert_eq!(
                    context, "failed to insert into 'notes_nodes'",
                    "kg.add_node stopped before its insert: {source:?}"
                );
                forbidden("kg.add_node", Err(source));
            }
            other => panic!("kg.add_node: expected ArangoDB's refusal, got {other:?}"),
        }
        assert_eq!(count(&owner, "notes_nodes").await, 1);
        // It still reads the graph.
        accepted(
            "GET document/notes_nodes/mine",
            bare.get("document/notes_nodes/mine").await,
        );

        // The workspace: accepted.
        for (collection, _) in AGENT_GRANTS {
            let path = format!("document/{}", segment(collection));
            accepted(
                &format!("POST {path}"),
                bare.post(&path, &json!({"_key": "x"})).await,
            );
        }
    })
    .await;
}

/// Insert one row under `key` into each of `into`, in one stream transaction
/// that declares `collections`. An error comes with the last request sent.
async fn insert_in_transaction(
    pool: &ArangoPool,
    collections: &[&str],
    into: &'static [&'static str],
    key: &'static str,
) -> (String, Result<Value, ArangoError>) {
    let sent = Arc::new(Mutex::new(format!(
        "POST transaction/begin over {collections:?}"
    )));
    let last = sent.clone();
    let collections = collections.iter().map(|name| name.to_string()).collect();
    let answer = transaction::run(pool, collections, move |client| async move {
        for collection in into {
            let path = format!("document/{}", collection_segment(collection)?);
            *last.lock().unwrap() = format!("POST {path} in a transaction");
            client.post(&path, &json!({"_key": key})).await?;
        }
        *last.lock().unwrap() = "PUT transaction, the commit".into();
        Ok(Value::Null)
    })
    .await;
    let sent = sent.lock().unwrap().clone();
    (sent, answer)
}

#[tokio::test]
async fn the_agent_account_writes_through_a_transaction() {
    with_temp_accounts("agenttrx", |fx| async move {
        let agent = fx.make_agent(&fx.a).await;
        make_graph(&fx).await;
        let owner = fx.client(&fx.a, &fx.a.database);
        let agent_pool = pool(&fx, &agent);

        let (sent, answer) =
            insert_in_transaction(&agent_pool, &COLLECTIONS, &[ENTRIES], "one").await;
        accepted(&sent, answer);
        let row = document_path(ENTRIES, "one").unwrap();
        accepted(&format!("GET {row}"), owner.get(&row).await);

        // The entry goes first, so an entry that outlived the refusal of the
        // node would show in the count.
        let (sent, answer) = insert_in_transaction(
            &agent_pool,
            &[ENTRIES, "notes_nodes"],
            &[ENTRIES, "notes_nodes"],
            "two",
        )
        .await;
        forbidden(&sent, answer);
        assert_eq!(count(&owner, ENTRIES).await, 1);
        assert_eq!(count(&owner, "notes_nodes").await, 1);

        // The store's own path, which also asks for each collection first.
        let write = async |request_id: &str, operation: Value| {
            let mut request: WriteRequest =
                serde_json::from_value(json!({"request_id": request_id, "operation": operation}))
                    .unwrap();
            request.caller = Some(Caller {
                name: "reader".into(),
                role: CallerRole::Agent,
                user: Some("laptop".into()),
            });
            workspace::write(&agent_pool, request)
                .await
                .unwrap_or_else(|error| panic!("workspace write {operation}: {error:?}"))
        };
        let created = write("r1", json!({"op": "create", "name": "reading list"})).await;
        let id = created["workspace"].as_str().unwrap();
        let note = json!({"kind": "note", "text": "see 4"});
        write(
            "r2",
            json!({"op": "add", "workspace": id, "entries": [note]}),
        )
        .await;
        let row = document_path(ENTRIES, &format!("{id}-1")).unwrap();
        let stored = accepted(&format!("GET {row}"), owner.get(&row).await);
        assert_eq!(stored["text"], "see 4", "{stored}");
        assert_eq!(stored["added_by"]["role"], "agent", "{stored}");
    })
    .await;
}

#[tokio::test]
async fn the_agent_account_changes_nothing_else() {
    with_temp_accounts("agentno", |fx| async move {
        let agent = fx.make_agent(&fx.a).await;
        // Every collection named below exists, so a 404 cannot stand in for a
        // refusal.
        make_graph(&fx).await;
        let owner = fx.client(&fx.a, &fx.a.database);
        accepted(
            "POST collection hades_schema",
            owner
                .post("collection", &json!({"name": "hades_schema"}))
                .await,
        );
        let mine = "document/notes_nodes/mine";
        let before = accepted("GET mine", owner.get(mine).await);

        let bare = fx.client(&agent, &fx.a.database);
        let index_path = format!("index?collection={}", segment(ENTRIES));
        let drop_path = format!("collection/{}", segment(ENTRIES));
        for (method, path, body) in [
            (
                Method::POST,
                "cursor",
                json!({"query": "INSERT {} INTO notes_nodes"}),
            ),
            (
                Method::POST,
                "cursor",
                json!({"query": "UPDATE \"mine\" WITH {label: \"changed\"} IN notes_nodes"}),
            ),
            (Method::POST, "document/hades_schema", json!({"_key": "x"})),
            (Method::POST, "document/documents", json!({"_key": "x"})),
            (Method::POST, "collection", json!({"name": "agent_made"})),
            // On a field that no index of the store covers, so this asks for a
            // new index and not for one that is there.
            (
                Method::POST,
                &index_path,
                json!({"type": "persistent", "fields": ["label"]}),
            ),
            (Method::PUT, "collection/notes_nodes/truncate", json!({})),
            (Method::DELETE, &drop_path, json!({})),
        ] {
            let sent = format!("{method} {path} {body}");
            forbidden(&sent, bare.request(method, path, Some(&body)).await);
        }

        // `_rev` is in the row, so a write of the same values shows too.
        assert_eq!(accepted("GET mine", owner.get(mine).await), before);
        assert_eq!(count(&owner, "notes_nodes").await, 1);
    })
    .await;
}

#[tokio::test]
async fn the_agent_account_reaches_no_other_database() {
    with_temp_accounts("agentdb", |fx| async move {
        let agent = fx.make_agent(&fx.a).await;
        // The login works, so the 401 that counts below is not a broken one.
        accepted(
            "GET collection in its user's database",
            fx.client(&agent, &fx.a.database).get("collection").await,
        );
        for database in [&fx.b.database, &fx.shared.database, "_system"] {
            match fx.client(&agent, database).get("collection").await {
                Err(error) if refused_by_arangodb(&error) => {}
                other => panic!("GET collection in {database}: expected 401 or 403, got {other:?}"),
            }
        }
    })
    .await;
}

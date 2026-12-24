//! Workspace proposals and the authored graph they commit into, against a
//! disposable database (g8).
use std::collections::BTreeMap;

use hades_core::db::{ArangoPool, crud, index};
use hades_core::dispatch::{DaemonCommand, HandlerError, dispatch};
use hades_core::service::handler_error_code;
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{
    self, Caller, CallerRole, DEFAULT_GRAPH, EVENTS, MAX_REPLY_BYTES, PROPOSALS, ReadRequest,
    WORKSPACES, WriteRequest,
};
use serde_json::{Value, json};

fn person() -> Caller {
    Caller {
        name: "laptop".into(),
        role: CallerRole::Person,
        user: Some("laptop".into()),
    }
}

fn agent() -> Caller {
    Caller {
        name: "reader".into(),
        role: CallerRole::Agent,
        user: Some("laptop".into()),
    }
}

async fn try_write(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    operation: Value,
) -> Result<Value, HandlerError> {
    let mut request: WriteRequest =
        serde_json::from_value(json!({"request_id": request_id, "operation": operation})).unwrap();
    request.caller = Some(caller);
    workspace::write(pool, request).await
}

async fn write(pool: &ArangoPool, caller: Caller, request_id: &str, operation: Value) -> Value {
    try_write(pool, caller, request_id, operation)
        .await
        .unwrap()
}

async fn try_read(pool: &ArangoPool, operation: Value) -> Result<Value, HandlerError> {
    let request: ReadRequest = serde_json::from_value(json!({"operation": operation})).unwrap();
    workspace::read(pool, request).await
}

async fn read(pool: &ArangoPool, operation: Value) -> Value {
    try_read(pool, operation).await.unwrap()
}

/// Create a workspace and return its id.
async fn create(pool: &ArangoPool, request_id: &str) -> String {
    let operation = json!({"op": "create", "name": "n"});
    let receipt = write(pool, person(), request_id, operation).await;
    receipt["workspace"].as_str().unwrap().to_owned()
}

/// Two documents to link to, and a workspace. Returns the workspace's id.
async fn setup(pool: &ArangoPool) -> String {
    crud::create_collection(pool, "documents", Some(2))
        .await
        .unwrap();
    for key in ["paper-1", "paper-2"] {
        crud::insert_document(pool, "documents", &json!({"_key": key, "title": key}))
            .await
            .unwrap();
    }
    create(pool, "setup").await
}

fn node(label: &str) -> Value {
    json!({"kind": "node", "label": label})
}

fn edge(from: &str, to: &str) -> Value {
    json!({"kind": "edge", "from": from, "to": to, "relation": "matches"})
}

fn linked_node(to: &str) -> Value {
    json!({"kind": "node", "label": "Claim", "links": [{"to": to, "relation": "found_in"}]})
}

fn citing_node(entries: &[&str]) -> Value {
    json!({"kind": "node", "label": "Claim", "evidence": entries})
}

async fn try_propose(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    workspace: &str,
    draft: Value,
) -> Result<Value, HandlerError> {
    let operation = json!({"op": "propose", "workspace": workspace, "draft": draft});
    try_write(pool, caller, request_id, operation).await
}

async fn propose(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    workspace: &str,
    draft: Value,
) -> Value {
    try_propose(pool, caller, request_id, workspace, draft)
        .await
        .unwrap()
}

async fn try_revise(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    proposal: &str,
    revision: u64,
    draft: Value,
) -> Result<Value, HandlerError> {
    let operation =
        json!({"op": "revise", "proposal": proposal, "revision": revision, "draft": draft});
    try_write(pool, caller, request_id, operation).await
}

async fn revise(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    proposal: &str,
    revision: u64,
    draft: Value,
) -> Value {
    try_revise(pool, caller, request_id, proposal, revision, draft)
        .await
        .unwrap()
}

/// The `proposals` read, with `fields` beside its tag.
async fn proposals(pool: &ArangoPool, mut fields: Value) -> Value {
    fields["op"] = json!("proposals");
    read(pool, fields).await
}

/// The `proposals` read followed to its end: the ids of each page.
async fn pages(pool: &ArangoPool, fields: Value) -> Vec<Vec<String>> {
    let mut pages = Vec::new();
    let mut after = Value::Null;
    loop {
        let mut fields = fields.clone();
        fields["after"] = after;
        let reply = proposals(pool, fields).await;
        assert!(serde_json::to_vec(&reply).unwrap().len() <= MAX_REPLY_BYTES);
        let ids: Vec<String> = reply["proposals"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        after = reply["more"].clone();
        if !after.is_null() {
            assert_eq!(Some(&after), ids.last().map(|id| json!(id)).as_ref());
        }
        pages.push(ids);
        if after.is_null() {
            return pages;
        }
    }
}

async fn event_seq(pool: &ArangoPool, workspace: &str) -> u64 {
    let state = read(pool, json!({"op": "state", "workspace": workspace})).await;
    state["workspace"]["event_seq"].as_u64().unwrap()
}

async fn count(pool: &ArangoPool, collection: &str) -> u64 {
    crud::count_collection(pool, collection).await.unwrap()
}

#[track_caller]
fn conflict(result: Result<Value, HandlerError>, message: &str) {
    let error = result.unwrap_err();
    assert_eq!(handler_error_code(&error), "CONFLICT", "{error:?}");
    assert_eq!(error.to_string(), message);
}

#[track_caller]
fn invalid(result: Result<Value, HandlerError>, name: &str, reason: &str) {
    let error = result.unwrap_err();
    assert_eq!(handler_error_code(&error), "INVALID_PARAMS", "{error:?}");
    match error {
        HandlerError::InvalidParameter {
            name: got_name,
            reason: got_reason,
        } => assert_eq!((got_name.as_str(), got_reason.as_str()), (name, reason)),
        other => panic!("expected a refusal of {name}, got {other:?}"),
    }
}

#[track_caller]
fn not_found(result: Result<Value, HandlerError>, collection: &str, key: &str) {
    match result.unwrap_err() {
        HandlerError::DocumentNotFound {
            collection: got_collection,
            key: got_key,
        } => assert_eq!(
            (got_collection.as_str(), got_key.as_str()),
            (collection, key)
        ),
        other => panic!("expected {collection}/{key} to be missing, got {other:?}"),
    }
}

/// The names `db.graph.list` returns.
async fn graphs(pool: &ArangoPool) -> Vec<String> {
    let listed = dispatch(pool, &Default::default(), DaemonCommand::DbGraphList {})
        .await
        .unwrap();
    listed["graphs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|graph| graph["name"].as_str().unwrap().to_owned())
        .collect()
}

/// Every collection that is not a system one, with its type.
async fn collections(pool: &ArangoPool) -> BTreeMap<String, u32> {
    crud::list_collections(pool, true)
        .await
        .unwrap()
        .into_iter()
        .map(|c| (c.name, c.collection_type))
        .collect()
}

#[tokio::test]
async fn the_first_workspace_makes_the_notes_graph() {
    with_temp_db("ws_proposals", Fixtures::Empty, |pool| async move {
        let first = create(&pool, "r1").await;
        assert_eq!(graphs(&pool).await, [DEFAULT_GRAPH]);
        let made = collections(&pool).await;
        assert_eq!(made.get("notes_nodes"), Some(&2));
        assert_eq!(made.get("notes_edges"), Some(&3));
        for field in ["workspace", "status"] {
            let indexes = index::list_indexes(&pool, PROPOSALS).await.unwrap();
            assert_eq!(
                indexes.iter().filter(|i| i.fields == [field]).count(),
                1,
                "{field}"
            );
        }

        assert_ne!(create(&pool, "r2").await, first);
        assert_eq!(graphs(&pool).await, [DEFAULT_GRAPH]);
        assert_eq!(collections(&pool).await, made);
    })
    .await;
}

/// The two calls meet in every step of making the collections and the graph.
/// Neither may fail for coming second.
#[tokio::test]
async fn two_first_workspaces_at_once_share_one_notes_graph() {
    with_temp_db("ws_proposals", Fixtures::Empty, |pool| async move {
        let (first, second) = tokio::join!(create(&pool, "r1"), create(&pool, "r2"));
        assert_ne!(first, second);
        assert_eq!(graphs(&pool).await, [DEFAULT_GRAPH]);
    })
    .await;
}

#[tokio::test]
async fn a_taken_name_does_not_stop_a_workspace() {
    with_temp_db("ws_proposals", Fixtures::Empty, |pool| async move {
        crud::create_collection(&pool, "notes_nodes", Some(2))
            .await
            .unwrap();
        crud::insert_document(
            &pool,
            "notes_nodes",
            &json!({"_key": "mine", "title": "not a graph row"}),
        )
        .await
        .unwrap();
        let row = || crud::get_document(&pool, "notes_nodes", "mine");
        let before: Value = row().await.unwrap();

        create(&pool, "r1").await;
        // The whole row, `_rev` included, so a rewrite with equal fields shows.
        assert_eq!(row().await.unwrap(), before);
        assert_eq!(
            crud::count_collection(&pool, "notes_nodes").await.unwrap(),
            1
        );
        assert!(graphs(&pool).await.is_empty());
        assert!(!collections(&pool).await.contains_key("notes_edges"));
    })
    .await;
}

#[tokio::test]
async fn a_proposal_names_its_proposer_and_its_reviser() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let receipt = propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        assert_eq!(
            (&receipt["proposal"], &receipt["revision"]),
            (&json!(id), &json!(1))
        );
        revise(&pool, person(), "p2", &id, 1, node("Sharper claim")).await;
        let row = proposals(&pool, json!({})).await["proposals"][0].clone();
        assert_eq!(
            row["proposed_by"],
            json!({"name": "reader", "role": "agent", "user": "laptop"})
        );
        assert_eq!(
            row["revised_by"],
            json!({"name": "laptop", "role": "person", "user": "laptop"})
        );
        assert_eq!(
            (&row["revision"], &row["status"]),
            (&json!(2), &json!("pending"))
        );
        assert_eq!(row["draft"]["label"], "Sharper claim");
        assert_eq!(row["id"], id);
        for internal in ["_key", "_id", "_rev"] {
            assert!(row.get(internal).is_none(), "{internal}");
        }
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}

/// On a database with no collection at all, so anything a refused call made
/// would show.
#[tokio::test]
async fn a_call_that_names_no_workspace_makes_nothing() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = "0123456789abcdef";
        let id = format!("{ws}-p1");
        not_found(
            try_propose(&pool, agent(), "p1", ws, node("Claim")).await,
            WORKSPACES,
            ws,
        );
        not_found(
            try_revise(&pool, agent(), "p2", &id, 1, node("Claim")).await,
            PROPOSALS,
            &id,
        );
        assert_eq!(
            proposals(&pool, json!({})).await,
            json!({"proposals": [], "more": null, "database": pool.database()})
        );
        not_found(
            try_read(&pool, json!({"op": "proposals", "workspace": ws})).await,
            WORKSPACES,
            ws,
        );
        assert!(collections(&pool).await.is_empty());
        assert!(graphs(&pool).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn an_end_that_is_not_held_is_refused() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let gone = format!("no row 'documents/none' in database '{}'", pool.database());
        let mut elsewhere = node("Claim");
        elsewhere["graph"] = json!("nosuch");
        for (request_id, draft, name, reason) in [
            (
                "p1",
                edge("documents/paper-1", "documents/none"),
                "draft.to",
                gone.as_str(),
            ),
            (
                "p2",
                linked_node("documents/none"),
                "draft.links[0].to",
                &gone,
            ),
            (
                "p3",
                elsewhere,
                "draft.graph",
                "'nosuch' is not an authored KG created by kg.create",
            ),
        ] {
            let result = try_propose(&pool, agent(), request_id, &ws, draft).await;
            invalid(result, name, reason);
        }
        assert_eq!(count(&pool, PROPOSALS).await, 0);
        // The one event is the workspace's own.
        assert_eq!(count(&pool, EVENTS).await, 1);
    })
    .await;
}

#[tokio::test]
async fn evidence_is_copied_from_live_entries() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let entries = json!([
            {"kind": "item", "target": "documents/paper-1", "excerpt": "one method"},
            {"kind": "note", "text": "t"},
        ]);
        write(
            &pool,
            person(),
            "a1",
            json!({"op": "add", "workspace": ws, "entries": entries}),
        )
        .await;
        let (item, note) = (format!("{ws}-1"), format!("{ws}-2"));
        write(
            &pool,
            person(),
            "a2",
            json!({"op": "remove", "workspace": ws, "entry": note, "revision": 1}),
        )
        .await;

        propose(&pool, agent(), "p1", &ws, citing_node(&[&item])).await;
        let row = proposals(&pool, json!({})).await["proposals"][0].clone();
        let mut copy = row["evidence"][0].clone();
        let added_at = copy.as_object_mut().unwrap().remove("added_at");
        assert!(added_at.is_some_and(|at| at.is_string()));
        assert_eq!(
            copy,
            json!({
                "entry": item, "kind": "item", "target": "documents/paper-1",
                "excerpt": "one method", "added_by": person(), "label": null,
            })
        );

        invalid(
            try_propose(&pool, agent(), "p2", &ws, citing_node(&[&item, &note])).await,
            "draft.evidence[1]",
            &format!("no live entry '{note}' in workspace '{ws}'"),
        );
        assert_eq!(count(&pool, PROPOSALS).await, 1);
    })
    .await;
}

#[tokio::test]
async fn a_repeat_propose_returns_the_first_result() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let draft = linked_node("documents/paper-1");
        let first = propose(&pool, agent(), "p1", &ws, draft.clone()).await;
        assert_eq!(
            propose(&pool, agent(), "p1", &ws, draft.clone()).await,
            first
        );
        crud::delete_document(&pool, "documents", "paper-1")
            .await
            .unwrap();
        assert_eq!(propose(&pool, agent(), "p1", &ws, draft).await, first);
        conflict(
            try_propose(&pool, agent(), "p1", &ws, node("Other")).await,
            "request_id 'p1' was used by this credential with a different payload",
        );
        assert_eq!(count(&pool, PROPOSALS).await, 1);
    })
    .await;
}

#[tokio::test]
async fn a_revise_names_a_revision() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let entry = format!("{ws}-1");
        write(
            &pool,
            person(),
            "a1",
            json!({"op": "add", "workspace": ws, "entries": [{"kind": "note", "text": "t"}]}),
        )
        .await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        let draft = citing_node(&[&entry]);
        let receipt = revise(&pool, agent(), "p2", &id, 1, draft.clone()).await;
        assert_eq!(
            (&receipt["changed"], &receipt["revision"]),
            (&json!(true), &json!(2))
        );
        let before = event_seq(&pool, &ws).await;

        conflict(
            try_revise(&pool, agent(), "p3", &id, 1, node("Late")).await,
            &format!("proposal '{id}' is at revision 2, not 1"),
        );
        let same = revise(&pool, person(), "p4", &id, 2, draft.clone()).await;
        assert_eq!(
            (&same["changed"], &same["revision"]),
            (&json!(false), &json!(2))
        );
        assert_eq!(event_seq(&pool, &ws).await, before);

        // The draft is the same and what it cites is not.
        write(
            &pool,
            person(),
            "a2",
            json!({"op": "change", "workspace": ws, "entry": entry, "revision": 1, "text": "u"}),
        )
        .await;
        let receipt = revise(&pool, agent(), "p5", &id, 2, draft).await;
        assert_eq!(
            (&receipt["changed"], &receipt["revision"]),
            (&json!(true), &json!(3))
        );
        let row = proposals(&pool, json!({})).await["proposals"][0].clone();
        assert_eq!(row["evidence"][0]["text"], "u");
    })
    .await;
}

#[tokio::test]
async fn two_revises_at_once_keep_one() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        let (first, second) = tokio::join!(
            try_revise(&pool, agent(), "p2", &id, 1, node("Agent's")),
            try_revise(&pool, person(), "p2", &id, 1, node("Person's")),
        );
        let (kept, refused) = match (first, second) {
            (Ok(_), second) => ("Agent's", second),
            (first, Ok(_)) => ("Person's", first),
            neither => panic!("no revise passed: {neither:?}"),
        };
        conflict(refused, &format!("proposal '{id}' is at revision 2, not 1"));
        let row = proposals(&pool, json!({})).await["proposals"][0].clone();
        assert_eq!(
            (&row["revision"], &row["draft"]["label"]),
            (&json!(2), &json!(kept))
        );
    })
    .await;
}

#[tokio::test]
async fn proposals_page_across_workspaces() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let one = setup(&pool).await;
        let two = create(&pool, "r2").await;
        let mut made = Vec::new();
        for (n, ws) in [&one, &two, &one, &two, &one].into_iter().enumerate() {
            let receipt = propose(&pool, agent(), &format!("p{n}"), ws, node("Claim")).await;
            made.push(receipt["proposal"].as_str().unwrap().to_owned());
        }
        assert_eq!(
            pages(&pool, json!({"limit": 2})).await,
            [&made[..2], &made[2..4], &made[4..]]
        );

        let discard = json!({"op": "discard", "workspace": one});
        write(&pool, person(), "d1", discard).await;
        assert_eq!(
            pages(&pool, json!({})).await,
            [[made[1].clone(), made[3].clone()]]
        );
        assert_eq!(
            pages(&pool, json!({"workspace": one, "limit": 2})).await,
            [&[made[0].clone(), made[2].clone()][..], &made[4..]]
        );
        assert_eq!(
            proposals(&pool, json!({"status": "committed"})).await["proposals"],
            json!([])
        );
        let none = format!("{one}-p9");
        invalid(
            try_read(&pool, json!({"op": "proposals", "after": none})).await,
            "after",
            &format!("no proposal '{none}' in database '{}'", pool.database()),
        );
        conflict(
            try_propose(&pool, agent(), "late", &one, node("Late")).await,
            &format!("workspace '{one}' is discarded and takes no write until it is restored"),
        );
    })
    .await;
}

#[tokio::test]
async fn large_proposals_page_without_loss() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        // Half is text outside ASCII, which ArangoDB can spell with three times
        // the bytes.
        let entries: Vec<Value> = (0..10)
            .map(|n| match n % 2 {
                0 => json!({"kind": "note", "text": "x".repeat(12_000)}),
                _ => json!({"kind": "note", "text": "é".repeat(6_000)}),
            })
            .collect();
        write(
            &pool,
            person(),
            "a1",
            json!({"op": "add", "workspace": ws, "entries": entries}),
        )
        .await;
        let cited: Vec<String> = (1..=10).map(|n| format!("{ws}-{n}")).collect();
        let cited: Vec<&str> = cited.iter().map(String::as_str).collect();
        let mut made = Vec::new();
        for n in 1..=12 {
            let draft = citing_node(&cited);
            propose(&pool, agent(), &format!("p{n}"), &ws, draft).await;
            made.push(format!("{ws}-p{n}"));
        }
        let pages = pages(&pool, json!({"limit": 500})).await;
        assert!(pages.len() > 1, "one page held all, so this proves nothing");
        assert_eq!(pages.concat(), made);
    })
    .await;
}

#[tokio::test]
async fn state_lists_what_is_pending() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let link = edge("documents/paper-1", "documents/paper-2");
        propose(&pool, person(), "p2", &ws, link).await;
        revise(
            &pool,
            person(),
            "p3",
            &format!("{ws}-p1"),
            1,
            node("Sharper"),
        )
        .await;

        let state = read(&pool, json!({"op": "state", "workspace": ws})).await;
        let mut heads = state["proposals"].as_array().unwrap().clone();
        for head in &mut heads {
            let at = head.as_object_mut().unwrap().remove("proposed_at");
            assert!(at.is_some_and(|at| at.is_string()));
        }
        assert_eq!(
            heads,
            [
                json!({
                    "id": format!("{ws}-p1"), "kind": "node", "revision": 2, "status": "pending",
                    "proposed_by": agent(), "revised_by": person(), "graph": "notes",
                    "label": "Sharper",
                }),
                json!({
                    "id": format!("{ws}-p2"), "kind": "edge", "revision": 1, "status": "pending",
                    "proposed_by": person(), "revised_by": null, "graph": "notes",
                    "from": "documents/paper-1", "to": "documents/paper-2", "relation": "matches",
                }),
            ]
        );
        assert_eq!(state["proposals_partial"], false);
        assert_eq!(state["workspace"]["pending_proposals"], 2);
        assert_eq!(state["workspace"]["committed_proposals"], 0);

        let later = json!({"op": "state", "workspace": ws, "after": 0});
        let later = read(&pool, later).await;
        assert!(later.get("proposals").is_none());
        assert!(later.get("proposals_partial").is_none());
    })
    .await;
}

#[tokio::test]
async fn a_workspace_holds_at_most_500_pending() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        for n in 1..=500 {
            propose(&pool, agent(), &format!("p{n}"), &ws, node("Claim")).await;
        }
        conflict(
            try_propose(&pool, agent(), "over", &ws, node("Claim")).await,
            &format!(
                "workspace '{ws}' holds 500 pending proposals and one workspace holds at most 500"
            ),
        );
        assert_eq!(count(&pool, PROPOSALS).await, 500);

        let state = read(&pool, json!({"op": "state", "workspace": ws})).await;
        assert_eq!(state["workspace"]["pending_proposals"], 500);
        assert_eq!(state["proposals_partial"], true);
        let heads = state["proposals"].as_array().unwrap();
        assert_eq!(heads.len(), 100);
        assert_eq!(heads[99]["id"], format!("{ws}-p100"));
    })
    .await;
}

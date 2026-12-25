//! Workspace proposals and the authored graph they commit into, against a
//! disposable database (g8).
use std::collections::BTreeMap;
use std::time::Duration;

use hades_core::config::HadesConfig;
use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::segment::{collection_segment, name_segment};
use hades_core::db::{ArangoError, ArangoPool, crud, index};
use hades_core::dispatch::{DaemonCommand, DaemonResponse, HandlerError, dispatch};
use hades_core::service::{
    ConnectionPolicy, DatabaseScope, WorkspaceGrant, handle_request, handler_error_code,
};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{
    self, Caller, CallerRole, DEFAULT_GRAPH, DecideRequest, ENTRIES, EVENTS, MAX_REPLY_BYTES,
    PROPOSALS, ReadRequest, WORKSPACES, WriteRequest,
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

async fn decide(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    operation: Value,
) -> Result<Value, HandlerError> {
    let mut request: DecideRequest =
        serde_json::from_value(json!({"request_id": request_id, "operation": operation})).unwrap();
    request.caller = Some(caller);
    workspace::decide(pool, request).await
}

/// Commit a proposal as the person.
async fn commit(
    pool: &ArangoPool,
    request_id: &str,
    proposal: &str,
    revision: u64,
) -> Result<Value, HandlerError> {
    let operation = json!({"op": "commit", "proposal": proposal, "revision": revision});
    decide(pool, person(), request_id, operation).await
}

/// Send a decision as a transport would, under the policy it would build for
/// `caller`.
async fn send_decide(
    pool: &ArangoPool,
    caller: Caller,
    grant: WorkspaceGrant,
    request_id: &str,
    operation: Value,
) -> DaemonResponse {
    let mut policy = ConnectionPolicy::agent_only();
    policy.caller = Some(caller.name);
    policy.role = caller.role;
    policy.acts_for = caller.user;
    policy.workspace = grant;
    policy.database_scope = DatabaseScope::Own(Some(pool.database().into()));
    let frame = json!({
        "command": "workspace.decide",
        "params": {"request_id": request_id, "operation": operation},
    });
    handle_request(
        pool,
        &HadesConfig::with_database(pool.database()),
        policy,
        &serde_json::to_vec(&frame).unwrap(),
        Duration::from_secs(30),
    )
    .await
}

/// The row counts a commit moves, and that of the proposals, which it does not.
async fn counts(pool: &ArangoPool) -> [u64; 4] {
    [
        count(pool, "notes_nodes").await,
        count(pool, "notes_edges").await,
        count(pool, PROPOSALS).await,
        count(pool, EVENTS).await,
    ]
}

/// Set the schema ArangoDB holds the rows of one of HADES's collections to.
/// Null takes it off.
async fn set_schema(pool: &ArangoPool, collection: &'static str, schema: Value) {
    let segment = collection_segment(collection).unwrap();
    let path = format!("collection/{segment}/properties");
    pool.writer()
        .put(&path, &json!({"schema": schema}))
        .await
        .unwrap();
}

/// Make ArangoDB refuse the event of `operation`, the last write of a decision.
async fn refuse_events(pool: &ArangoPool, operation: &str) {
    let schema = json!({
        "rule": {"properties": {"operation": {"not": {"enum": [operation]}}}},
        "level": "strict", "message": "the test refuses this event",
    });
    set_schema(pool, EVENTS, schema).await;
}

/// Add entries as the person. Their ids count on from the workspace's last.
async fn add(pool: &ArangoPool, request_id: &str, workspace: &str, entries: Value) {
    let operation = json!({"op": "add", "workspace": workspace, "entries": entries});
    write(pool, person(), request_id, operation).await;
}

/// How many events of `operation` a workspace has.
async fn events(pool: &ArangoPool, workspace: &str, operation: &str) -> usize {
    let history = read(pool, json!({"op": "history", "workspace": workspace})).await;
    let events = history["events"].as_array().unwrap();
    events
        .iter()
        .filter(|event| event["operation"] == operation)
        .count()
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

/// Run one daemon command, named as on the wire.
async fn call(pool: &ArangoPool, command: &str, params: Value) -> Value {
    let command: DaemonCommand =
        serde_json::from_value(json!({"command": command, "params": params})).unwrap();
    dispatch(pool, &Default::default(), command).await.unwrap()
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
        let mine = json!({"graph": "notes", "key": "mine", "data": {"label": "Mine"}});
        call(&pool, "kg.add_node", mine).await;
        propose(&pool, agent(), "p4", &ws, statement("mine", "is_not", "x")).await;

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
                json!({
                    "id": format!("{ws}-p3"), "kind": "field", "revision": 1, "status": "pending",
                    "proposed_by": agent(), "revised_by": null, "graph": "notes",
                    "node": "notes_nodes/mine", "field": "is_not",
                }),
            ]
        );
        assert_eq!(state["proposals_partial"], false);
        assert_eq!(state["workspace"]["pending_proposals"], 3);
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

#[tokio::test]
async fn the_agents_commit_writes_nothing_and_the_persons_writes_both() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let between = edge("documents/paper-1", "documents/paper-2");
        propose(&pool, agent(), "p2", &ws, between).await;
        let before = counts(&pool).await;
        // Through `handle_request`, with the policy a transport gives an agent's entry.
        for (request_id, n) in [("c1", 1), ("c2", 2)] {
            let refused = send_decide(
                &pool,
                agent(),
                WorkspaceGrant::Write,
                request_id,
                json!({"op": "commit", "proposal": format!("{ws}-p{n}"), "revision": 1}),
            )
            .await;
            assert_eq!(refused.error_code.as_deref(), Some("ACCESS_DENIED"));
            assert_eq!(
                refused.error.unwrap(),
                format!(
                    "workspace commit is held for the credential that owns database '{}'. \
                     This credential is an agent of 'laptop'.",
                    pool.database()
                )
            );
        }
        assert_eq!(counts(&pool).await, before);

        let (first, second) = (format!("{ws}-p1"), format!("{ws}-p2"));
        let note = commit(&pool, "c1", &first, 1).await.unwrap();
        let link = commit(&pool, "c2", &second, 1).await.unwrap();
        assert_eq!(note["created_ids"], json!([format!("notes_nodes/{first}")]));
        assert_eq!(
            link["created_ids"],
            json!([format!("notes_edges/{second}")])
        );
        // The same request, then a new one.
        assert_eq!(commit(&pool, "c1", &first, 1).await.unwrap(), note);
        let again = commit(&pool, "c9", &first, 1).await.unwrap();
        assert_eq!(
            (&again["created_ids"], &again["changed"]),
            (&note["created_ids"], &json!(false))
        );
        assert_eq!(
            (
                count(&pool, "notes_nodes").await,
                count(&pool, "notes_edges").await
            ),
            (1, 1)
        );
        let row = crud::get_document(&pool, "notes_nodes", &first)
            .await
            .unwrap();
        assert_eq!(row["_hades"]["proposed_by"]["name"], "reader");
        assert_eq!(row["_hades"]["committed_by"]["name"], "laptop");
        let state = read(&pool, json!({"op": "state", "workspace": ws})).await;
        assert_eq!(state["workspace"]["pending_proposals"], 0);
        assert_eq!(state["workspace"]["committed_proposals"], 2);
    })
    .await;
}

/// The break is ArangoDB's own: a schema on the events collection that refuses
/// the event of a commit. The event is the last write, so the graph rows, the
/// proposal and the workspace were written before it.
#[tokio::test]
async fn a_commit_broken_part_way_leaves_no_row() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, linked_node("documents/paper-1")).await;
        let id = format!("{ws}-p1");
        let before = counts(&pool).await;
        refuse_events(&pool, "commit").await;

        let broken = commit(&pool, "c1", &id, 1).await.unwrap_err();
        assert!(
            broken
                .to_string()
                .contains("hades_ws_events did not store every row"),
            "{broken}"
        );
        assert_eq!(counts(&pool).await, before);
        assert_eq!(
            proposals(&pool, json!({})).await["proposals"][0]["status"],
            "pending"
        );

        set_schema(&pool, EVENTS, Value::Null).await;
        let whole = commit(&pool, "c1", &id, 1).await.unwrap();
        assert_eq!(
            whole["created_ids"],
            json!([format!("notes_nodes/{id}"), format!("notes_edges/{id}-l1")])
        );
    })
    .await;
}

#[tokio::test]
async fn two_commits_at_once_write_one_row() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, node("Other")).await;
        let id = format!("{ws}-p1");
        let (first, second) =
            tokio::join!(commit(&pool, "c1", &id, 1), commit(&pool, "c2", &id, 1));
        let (first, second) = (first.unwrap(), second.unwrap());
        assert_eq!(first["created_ids"], json!([format!("notes_nodes/{id}")]));
        assert_eq!(first["created_ids"], second["created_ids"]);
        assert_ne!(first["changed"], second["changed"]);
        assert_eq!(count(&pool, "notes_nodes").await, 1);
        assert_eq!(events(&pool, &ws, "commit").await, 1);

        // One request sent twice.
        let id = format!("{ws}-p2");
        let (first, second) =
            tokio::join!(commit(&pool, "c3", &id, 1), commit(&pool, "c3", &id, 1));
        let first = first.unwrap();
        assert_eq!(first, second.unwrap());
        assert_eq!(first["changed"], true);
        assert_eq!(count(&pool, "notes_nodes").await, 2);
        assert_eq!(events(&pool, &ws, "commit").await, 2);
    })
    .await;
}

#[tokio::test]
async fn a_commit_and_a_revise_at_once_agree() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        let (committed, revised) = tokio::join!(
            commit(&pool, "c1", &id, 1),
            try_revise(&pool, agent(), "p2", &id, 1, node("Sharper")),
        );
        if committed.is_ok() {
            conflict(
                revised,
                &format!("proposal '{id}' is committed, and revise takes a pending proposal"),
            );
            let row = crud::get_document(&pool, "notes_nodes", &id).await.unwrap();
            assert_eq!(
                (&row["label"], &row["_hades"]["revision"]),
                (&json!("Claim"), &json!(1))
            );
        } else {
            revised.unwrap();
            conflict(
                committed,
                &format!("proposal '{id}' is at revision 2, not 1"),
            );
            assert_eq!(count(&pool, "notes_nodes").await, 0);
        }
    })
    .await;
}

#[tokio::test]
async fn a_commit_names_the_revision_the_person_read() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        revise(&pool, agent(), "p2", &id, 1, node("Sharper")).await;
        let before = counts(&pool).await;
        conflict(
            commit(&pool, "c1", &id, 1).await,
            &format!("proposal '{id}' is at revision 2, not 1"),
        );
        assert_eq!(counts(&pool).await, before);
    })
    .await;
}

#[tokio::test]
async fn changed_evidence_stops_a_commit() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let entries = json!([
            {"kind": "item", "target": "documents/paper-1", "excerpt": "one method"},
            {"kind": "note", "text": "t"},
            {"kind": "pin", "target": "documents/paper-2", "note": "see 4"},
        ]);
        add(&pool, "a1", &ws, entries).await;
        let entry = |n: u64| format!("{ws}-{n}");
        for n in 1..=3 {
            let draft = citing_node(&[&entry(n)]);
            propose(&pool, agent(), &format!("p{n}"), &ws, draft).await;
        }
        let id = |n: u64| format!("{ws}-p{n}");

        let (item, note, pin) = (entry(1), entry(2), entry(3));
        for (request_id, operation) in [
            (
                "a2",
                json!({"op": "change", "entry": item, "revision": 1, "excerpt": "two methods"}),
            ),
            ("a3", json!({"op": "remove", "entry": note, "revision": 1})),
            (
                "a4",
                json!({"op": "change", "entry": pin, "revision": 1, "seen": true}),
            ),
        ] {
            let mut operation = operation;
            operation["workspace"] = json!(ws);
            write(&pool, agent(), request_id, operation).await;
        }
        let before = counts(&pool).await;
        conflict(
            commit(&pool, "c1", &id(1), 1).await,
            &format!(
                "proposal '{}' cites entry '{item}', which changed after revision 1 was recorded",
                id(1)
            ),
        );
        conflict(
            commit(&pool, "c2", &id(2), 1).await,
            &format!(
                "proposal '{}' cites entry '{note}', which was removed after revision 1 was recorded",
                id(2)
            ),
        );
        assert_eq!(counts(&pool).await, before);

        // The same draft again takes up the evidence as it now is.
        revise(&pool, agent(), "p4", &id(1), 1, citing_node(&[&item])).await;
        commit(&pool, "c3", &id(1), 2).await.unwrap();
        let row = crud::get_document(&pool, "notes_nodes", &id(1))
            .await
            .unwrap();
        assert_eq!(row["evidence"][0]["excerpt"], "two methods");
        assert_eq!(row["_hades"]["revision"], 2);

        // Seen is the pin's own bookkeeping.
        commit(&pool, "c4", &id(3), 1).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_gone_end_stops_a_commit_and_a_changed_one_does_not() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let third = json!({"_key": "paper-3", "title": "paper-3"});
        crud::insert_document(&pool, "documents", &third)
            .await
            .unwrap();
        for (request_id, to) in [("p1", "documents/paper-2"), ("p2", "documents/paper-3")] {
            let draft = edge("documents/paper-1", to);
            propose(&pool, agent(), request_id, &ws, draft).await;
        }
        crud::delete_document(&pool, "documents", "paper-2")
            .await
            .unwrap();
        crud::update_document(&pool, "documents", "paper-1", &json!({"title": "new"}))
            .await
            .unwrap();
        let before = counts(&pool).await;
        let id = format!("{ws}-p1");
        conflict(
            commit(&pool, "c1", &id, 1).await,
            &format!(
                "proposal '{id}' names 'documents/paper-2' in draft.to, and this database no longer holds that row"
            ),
        );
        assert_eq!(counts(&pool).await, before);

        commit(&pool, "c2", &format!("{ws}-p2"), 1).await.unwrap();
        assert_eq!(count(&pool, "notes_edges").await, 1);
    })
    .await;
}

#[tokio::test]
async fn a_taken_key_stops_a_commit() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let draft = linked_node("documents/paper-1");
        propose(&pool, agent(), "p1", &ws, draft).await;
        let id = format!("{ws}-p1");
        let key = format!("{id}-l1");
        let held = json!({
            "_key": key, "_from": "documents/paper-1", "_to": "documents/paper-2",
            "relation": "mine",
        });
        crud::insert_document(&pool, "notes_edges", &held)
            .await
            .unwrap();
        // The whole row, `_rev` included, so a rewrite with equal fields shows.
        let row = || crud::get_document(&pool, "notes_edges", &key);
        let before = (row().await.unwrap(), counts(&pool).await);
        conflict(
            commit(&pool, "c1", &id, 1).await,
            &format!(
                "row 'notes_edges/{key}' exists already, and proposal '{id}' did not write it"
            ),
        );
        assert_eq!((row().await.unwrap(), counts(&pool).await), before);
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}

#[tokio::test]
async fn evidence_outlives_its_entry() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        add(&pool, "a1", &ws, json!([{"kind": "note", "text": "t"}])).await;
        let entry = format!("{ws}-1");
        propose(&pool, agent(), "p1", &ws, citing_node(&[&entry])).await;
        let id = format!("{ws}-p1");
        commit(&pool, "c1", &id, 1).await.unwrap();
        let remove = json!({"op": "remove", "workspace": ws, "entry": entry, "revision": 1});
        write(&pool, person(), "a2", remove).await;
        let row = crud::get_document(&pool, "notes_nodes", &id).await.unwrap();
        assert_eq!(
            (&row["evidence"][0]["entry"], &row["evidence"][0]["text"]),
            (&json!(entry), &json!("t"))
        );
    })
    .await;
}

#[tokio::test]
async fn a_note_goes_to_the_graph_it_names() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        call(&pool, "kg.create", json!({"name": "research"})).await;
        let mut draft = linked_node("documents/paper-1");
        draft["graph"] = json!("research");
        propose(&pool, agent(), "p1", &ws, draft).await;
        let id = format!("{ws}-p1");
        let receipt = commit(&pool, "c1", &id, 1).await.unwrap();
        assert_eq!(
            receipt["created_ids"],
            json!([
                format!("research_nodes/{id}"),
                format!("research_edges/{id}-l1")
            ])
        );
        for (collection, rows) in [
            ("research_nodes", 1),
            ("research_edges", 1),
            ("notes_nodes", 0),
            ("notes_edges", 0),
        ] {
            assert_eq!(count(&pool, collection).await, rows, "{collection}");
        }
    })
    .await;
}

#[tokio::test]
async fn the_graph_reads_return_a_commit() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let draft = linked_node("documents/paper-1");
        propose(&pool, agent(), "p1", &ws, draft).await;
        let id = format!("{ws}-p1");
        commit(&pool, "c1", &id, 1).await.unwrap();
        let params = json!({"vertex": "documents/paper-1", "graph": "notes"});
        let found = call(&pool, "db.graph.neighbors", params).await;
        let results = found["results"].as_array().unwrap();
        assert_eq!(results.len(), 1, "{found}");
        assert_eq!(results[0]["vertex"]["_id"], format!("notes_nodes/{id}"));
        assert_eq!(results[0]["vertex"]["label"], "Claim");
        assert_eq!(results[0]["edge"]["relation"], "found_in");
    })
    .await;
}

#[tokio::test]
async fn a_discarded_workspace_takes_no_commit() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let discard = json!({"op": "discard", "workspace": ws});
        write(&pool, person(), "d1", discard).await;
        let before = counts(&pool).await;
        conflict(
            commit(&pool, "c1", &format!("{ws}-p1"), 1).await,
            &format!("workspace '{ws}' is discarded and takes no write until it is restored"),
        );
        assert_eq!(counts(&pool).await, before);
    })
    .await;
}

fn row_of(note: &str) -> String {
    format!("notes_nodes/{note}")
}

/// Propose `draft` as the agent and commit it as the person. Returns the
/// proposal's id. `n` keeps the request ids apart.
async fn committed(pool: &ArangoPool, workspace: &str, n: &str, draft: Value) -> String {
    let receipt = propose(pool, agent(), &format!("p{n}"), workspace, draft).await;
    let id = receipt["proposal"].as_str().unwrap().to_owned();
    commit(pool, &format!("c{n}"), &id, 1).await.unwrap();
    id
}

async fn decline(
    pool: &ArangoPool,
    request_id: &str,
    proposal: &str,
    revision: u64,
    reason: &str,
) -> Result<Value, HandlerError> {
    let operation =
        json!({"op": "decline", "proposal": proposal, "revision": revision, "reason": reason});
    decide(pool, person(), request_id, operation).await
}

async fn retract(
    pool: &ArangoPool,
    request_id: &str,
    proposal: &str,
    revision: u64,
) -> Result<Value, HandlerError> {
    let operation = json!({"op": "retract", "proposal": proposal, "revision": revision});
    decide(pool, person(), request_id, operation).await
}

async fn delete(
    pool: &ArangoPool,
    request_id: &str,
    workspace: &str,
) -> Result<Value, HandlerError> {
    let operation = json!({"op": "delete", "workspace": workspace});
    decide(pool, person(), request_id, operation).await
}

async fn discard(pool: &ArangoPool, request_id: &str, workspace: &str) {
    let operation = json!({"op": "discard", "workspace": workspace});
    write(pool, person(), request_id, operation).await;
}

/// The status of a proposal, read from its row.
async fn status(pool: &ArangoPool, proposal: &str) -> Value {
    let row = crud::get_document(pool, PROPOSALS, proposal).await.unwrap();
    row["status"].clone()
}

/// Run a statement a test plants or counts rows with.
async fn aql(pool: &ArangoPool, statement: &str, bind: Value) -> Option<Value> {
    query::query_single(pool, statement, Some(&bind), ExecutionTarget::Writer)
        .await
        .unwrap()
}

/// How many entries, proposals and events of a workspace are stored, and
/// whether its own row is: everything a delete erases.
async fn stored(pool: &ArangoPool, workspace: &str) -> [u64; 4] {
    let mut held = [0; 4];
    for (n, collection) in [ENTRIES, PROPOSALS, EVENTS].into_iter().enumerate() {
        let counted = aql(
            pool,
            "RETURN LENGTH(FOR r IN @@collection FILTER r.workspace == @workspace RETURN 1)",
            json!({"@collection": collection, "workspace": workspace}),
        )
        .await;
        held[n] = counted.unwrap().as_u64().unwrap();
    }
    let row = aql(
        pool,
        "RETURN LENGTH(FOR w IN @@workspaces FILTER w._key == @workspace RETURN 1)",
        json!({"@workspaces": WORKSPACES, "workspace": workspace}),
    )
    .await;
    held[3] = row.unwrap().as_u64().unwrap();
    held
}

/// Plant `n` small entry rows, beside the store. A call adds at most 100.
async fn plant_entries(pool: &ArangoPool, workspace: &str, n: u64) {
    aql(
        pool,
        "FOR n IN 1..@n INSERT {_key: CONCAT(@workspace, '-', n), format: 1, \
             workspace: @workspace, seq: n, kind: 'note', text: 't', revision: 1, removed: true} \
         INTO @@entries",
        json!({"@entries": ENTRIES, "workspace": workspace, "n": n}),
    )
    .await;
}

/// Plant `n` rows of `bytes` of text in a workspace, 20 to a statement.
async fn plant_large(pool: &ArangoPool, collection: &str, workspace: &str, n: usize, bytes: usize) {
    let rows: Vec<usize> = (0..n).collect();
    for rows in rows.chunks(20) {
        aql(
            pool,
            "FOR n IN @rows INSERT {_key: CONCAT(@workspace, '-large-', n), \
                 workspace: @workspace, status: 'declined', operation: 'planted', text: @text} \
             INTO @@collection",
            json!({
                "@collection": collection, "workspace": workspace, "rows": rows,
                "text": "x".repeat(bytes),
            }),
        )
        .await;
    }
}

/// Make ArangoDB refuse the workspace row once `deleting.{count}` passes `most`.
/// Every batch of a delete stores its count on that row in the transaction that
/// erases, so the delete breaks there.
async fn break_delete_past(pool: &ArangoPool, count: &str, most: u64) {
    let rule = json!({"properties": {"deleting": {"properties": {count: {"maximum": most}}}}});
    let schema = json!({"rule": rule, "level": "strict", "message": "the test stops the delete"});
    set_schema(pool, WORKSPACES, schema).await;
}

/// A discarded workspace with one pending proposal and 2,500 planted entries,
/// whose delete `d1` broke in its second batch of entries.
async fn broken_delete(pool: &ArangoPool, workspace: &str) {
    propose(pool, agent(), "pending", workspace, node("Claim")).await;
    plant_entries(pool, workspace, 2_500).await;
    discard(pool, "discard", workspace).await;
    // The create, the propose and the discard.
    assert_eq!(stored(pool, workspace).await, [2_500, 1, 3, 1]);
    break_delete_past(pool, "entries_erased", 1_999).await;
    let broken = delete(pool, "d1", workspace).await.unwrap_err();
    assert_eq!(handler_error_code(&broken), "QUERY_FAILED", "{broken}");
    set_schema(pool, WORKSPACES, Value::Null).await;
    // The first batch is gone, the second came back whole, and the event of the
    // delete is there.
    assert_eq!(stored(pool, workspace).await, [1_500, 1, 4, 1]);
}

/// The receipt of a delete that ended, less its place in the chain.
fn erased(receipt: &Value) -> Value {
    json!([
        receipt["entries_erased"],
        receipt["proposals_erased"],
        receipt["events_erased"],
        receipt["finished"],
    ])
}

/// The one event a deleted workspace leaves, checked against its own hash.
async fn last_event(pool: &ArangoPool, workspace: &str) -> Value {
    let history = read(pool, json!({"op": "history", "workspace": workspace})).await;
    let events = history["events"].as_array().unwrap();
    assert_eq!(events.len(), 1, "{history}");
    assert_eq!(events[0]["operation"], "delete");
    assert_eq!(events[0]["event_hash"], workspace::event_hash(&events[0]));
    events[0].clone()
}

#[tokio::test]
async fn retract_removes_what_the_commit_wrote_and_no_other() {
    // Review Focus 5.
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", linked_node("documents/paper-1")).await;
        let kept = committed(&pool, &ws, "2", node("Kept")).await;
        let link = committed(&pool, &ws, "3", edge(&row_of(&kept), &row_of(&note))).await;
        let before = counts(&pool).await;
        conflict(
            retract(&pool, "x1", &note, 1).await,
            &format!(
                "edge 'notes_edges/{link}' ends at 'notes_nodes/{note}', and retract removes no row that another edge ends at"
            ),
        );
        assert_eq!(counts(&pool).await, before);

        retract(&pool, "x2", &link, 1).await.unwrap();
        let receipt = retract(&pool, "x3", &note, 1).await.unwrap();
        assert_eq!(
            receipt["removed_ids"],
            json!([format!("notes_edges/{note}-l1"), row_of(&note)])
        );
        assert_eq!(receipt["already_gone"], json!([]));
        assert_eq!(
            (
                count(&pool, "notes_nodes").await,
                count(&pool, "notes_edges").await
            ),
            (1, 0)
        );
        assert_eq!(count(&pool, "documents").await, 2);
        // The same request, then a new one.
        assert_eq!(retract(&pool, "x3", &note, 1).await.unwrap(), receipt);
        let again = retract(&pool, "x4", &note, 1).await.unwrap();
        assert_eq!(again["changed"], false);
        assert_eq!(again["removed_ids"], json!([]));
        assert_eq!(
            again["already_gone"],
            json!([row_of(&note), format!("notes_edges/{note}-l1")])
        );
        let page = proposals(&pool, json!({"status": "retracted"})).await;
        assert_eq!(page["proposals"][0]["retracted_by"], json!(person()));
        let state = read(&pool, json!({"op": "state", "workspace": ws})).await;
        assert_eq!(state["workspace"]["committed_proposals"], 1);
    })
    .await;
}

#[tokio::test]
async fn an_edge_of_any_collection_holds_a_note() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        crud::create_collection(&pool, "other_edges", Some(3))
            .await
            .unwrap();
        for (key, from, to) in [
            ("in", "documents/paper-1".to_owned(), row_of(&note)),
            ("out", row_of(&note), "documents/paper-1".to_owned()),
        ] {
            let row = json!({"_key": key, "_from": from, "_to": to});
            crud::insert_document(&pool, "other_edges", &row).await.unwrap();
            let before = counts(&pool).await;
            conflict(
                retract(&pool, "x1", &note, 1).await,
                &format!(
                    "edge 'other_edges/{key}' ends at 'notes_nodes/{note}', and retract removes no row that another edge ends at"
                ),
            );
            assert_eq!(counts(&pool).await, before);
            crud::delete_document(&pool, "other_edges", key).await.unwrap();
        }
        // The refused id was not remembered.
        retract(&pool, "x1", &note, 1).await.unwrap();
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}

#[tokio::test]
async fn a_replaced_row_is_not_removed() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        crud::delete_document(&pool, "notes_nodes", &note).await.unwrap();
        let mine = json!({"_key": note, "label": "Mine", "_hades": {"basis": "authored"}});
        crud::insert_document(&pool, "notes_nodes", &mine).await.unwrap();
        // The whole row, `_rev` included, so a rewrite with equal fields shows.
        let row = || crud::get_document(&pool, "notes_nodes", &note);
        let before = (row().await.unwrap(), counts(&pool).await);
        conflict(
            retract(&pool, "x1", &note, 1).await,
            &format!(
                "row 'notes_nodes/{note}' no longer carries the stamp of proposal '{note}', and retract removes only rows that do"
            ),
        );
        assert_eq!((row().await.unwrap(), counts(&pool).await), before);
        assert_eq!(status(&pool, &note).await, "committed");

        // With the other row out of the way nothing holds the retract.
        crud::delete_document(&pool, "notes_nodes", &note).await.unwrap();
        retract(&pool, "x1", &note, 1).await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn a_row_already_gone_does_not_hold_a_retract() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", linked_node("documents/paper-1")).await;
        crud::delete_document(&pool, "notes_nodes", &note)
            .await
            .unwrap();
        let receipt = retract(&pool, "x1", &note, 1).await.unwrap();
        assert_eq!(
            receipt["removed_ids"],
            json!([format!("notes_edges/{note}-l1")])
        );
        assert_eq!(receipt["already_gone"], json!([row_of(&note)]));
        assert_eq!(count(&pool, "notes_edges").await, 0);
    })
    .await;
}

/// Without this, dropping a graph would leave its workspaces that nobody could
/// delete.
#[tokio::test]
async fn a_dropped_graph_does_not_hold_a_retract_or_a_delete() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", linked_node("documents/paper-1")).await;
        let graph = name_segment("graph name", DEFAULT_GRAPH).unwrap();
        pool.writer()
            .delete(&format!("gharial/{graph}?dropCollections=true"))
            .await
            .unwrap();
        // No edge collection is left in the database either.
        assert!(!collections(&pool).await.values().any(|kind| *kind == 3));
        let receipt = retract(&pool, "x1", &note, 1).await.unwrap();
        assert_eq!(receipt["removed_ids"], json!([]));
        assert_eq!(receipt["already_gone"].as_array().unwrap().len(), 2);
        discard(&pool, "discard", &ws).await;
        delete(&pool, "d1", &ws).await.unwrap();
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
    })
    .await;
}

/// As `a_commit_broken_part_way_leaves_no_row`: the event is the last write.
#[tokio::test]
async fn a_broken_retract_removes_nothing() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", linked_node("documents/paper-1")).await;
        let before = counts(&pool).await;
        refuse_events(&pool, "retract").await;
        let broken = retract(&pool, "x1", &note, 1).await.unwrap_err();
        assert!(
            broken
                .to_string()
                .contains("hades_ws_events did not store every row"),
            "{broken}"
        );
        assert_eq!(counts(&pool).await, before);
        assert_eq!(status(&pool, &note).await, "committed");

        set_schema(&pool, EVENTS, Value::Null).await;
        retract(&pool, "x1", &note, 1).await.unwrap();
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}

#[tokio::test]
async fn a_decline_writes_no_graph_row() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        decline(&pool, "x1", &id, 1, "not shown in the paper")
            .await
            .unwrap();
        let declined = || async {
            let page = proposals(&pool, json!({"status": "declined"})).await;
            page["proposals"][0].clone()
        };
        let row = declined().await;
        assert_eq!(row["status"], "declined");
        assert_eq!(row["reason"], "not shown in the paper");
        assert_eq!(row["decided_by"], json!(person()));
        conflict(
            commit(&pool, "c1", &id, 1).await,
            &format!("proposal '{id}' is declined, and commit takes a pending proposal"),
        );
        let again = decline(&pool, "x2", &id, 1, "another").await.unwrap();
        assert_eq!(again["changed"], false);
        assert_eq!(declined().await, row);
        // No graph row, one proposal, and the events of the create, the propose
        // and the first decline.
        assert_eq!(counts(&pool).await, [0, 0, 1, 3]);
        let state = read(&pool, json!({"op": "state", "workspace": ws})).await;
        assert_eq!(state["workspace"]["pending_proposals"], 0);
        assert_eq!(state["proposals"], json!([]));
    })
    .await;
}

#[tokio::test]
async fn a_commit_and_a_decline_at_once_leave_one_decision() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        let (commits, declines) = tokio::join!(
            commit(&pool, "c1", &id, 1),
            decline(&pool, "x1", &id, 1, "no"),
        );
        let written = count(&pool, "notes_nodes").await;
        if commits.is_ok() {
            conflict(
                declines,
                &format!("proposal '{id}' is committed, and decline takes a pending proposal"),
            );
            assert_eq!((status(&pool, &id).await, written), (json!("committed"), 1));
        } else {
            declines.unwrap();
            conflict(
                commits,
                &format!("proposal '{id}' is declined, and commit takes a pending proposal"),
            );
            assert_eq!((status(&pool, &id).await, written), (json!("declined"), 0));
        }
    })
    .await;
}

#[tokio::test]
async fn an_agent_is_refused_every_decision() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, node("Its own")).await;
        let own = format!("{ws}-p2");
        let before = counts(&pool).await;
        for (request_id, operation) in [
            (
                "x1",
                json!({"op": "decline", "proposal": own, "revision": 1}),
            ),
            (
                "x2",
                json!({"op": "retract", "proposal": note, "revision": 1}),
            ),
        ] {
            let refused =
                send_decide(&pool, agent(), WorkspaceGrant::Write, request_id, operation).await;
            assert_eq!(refused.error_code.as_deref(), Some("ACCESS_DENIED"));
        }
        assert_eq!(counts(&pool).await, before);
        assert_eq!(status(&pool, &own).await, "pending");
        assert_eq!(status(&pool, &note).await, "committed");
    })
    .await;
}

#[tokio::test]
async fn delete_waits_for_a_retract() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        add(&pool, "a1", &ws, json!([{"kind": "note", "text": "t"}])).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, node("Pending")).await;
        discard(&pool, "w1", &ws).await;
        let before = (stored(&pool, &ws).await, counts(&pool).await);
        // One entry, two proposals, and the events of the create, the add, the
        // two proposes, the commit and the discard.
        assert_eq!(before.0, [1, 2, 6, 1]);
        conflict(
            delete(&pool, "d1", &ws).await,
            &format!(
                "workspace '{ws}' holds committed proposal '{note}', and delete erases no history behind rows in the graph"
            ),
        );
        assert_eq!((stored(&pool, &ws).await, counts(&pool).await), before);

        let restore = json!({"op": "restore", "workspace": ws});
        write(&pool, person(), "w2", restore).await;
        retract(&pool, "x1", &note, 1).await.unwrap();
        discard(&pool, "w3", &ws).await;
        let receipt = delete(&pool, "d1", &ws).await.unwrap();
        assert_eq!(erased(&receipt), json!([1, 2, 9, true]));
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
    })
    .await;
}

/// Give a workspace a retracted, a declined and a pending proposal, and discard
/// it. That is seven events beside its create. `n` keeps the request ids apart.
async fn with_three_proposals(pool: &ArangoPool, workspace: &str, n: &str) {
    let note = committed(pool, workspace, &format!("{n}1"), node("Retracted")).await;
    retract(pool, &format!("x{n}1"), &note, 1).await.unwrap();
    let draft = node("Declined");
    propose(pool, agent(), &format!("p{n}2"), workspace, draft).await;
    let declined = format!("{workspace}-p2");
    decline(pool, &format!("x{n}2"), &declined, 1, "no")
        .await
        .unwrap();
    let draft = node("Pending");
    propose(pool, agent(), &format!("p{n}3"), workspace, draft).await;
    discard(pool, &format!("w{n}"), workspace).await;
}

#[tokio::test]
async fn a_deleted_workspace_leaves_no_proposal() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let other = create(&pool, "other").await;
        propose(&pool, agent(), "o1", &other, node("Kept")).await;
        with_three_proposals(&pool, &ws, "1").await;
        assert_eq!(stored(&pool, &ws).await, [0, 3, 8, 1]);
        let receipt = delete(&pool, "d1", &ws).await.unwrap();
        assert_eq!(erased(&receipt), json!([0, 3, 8, true]));
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
        assert_eq!(stored(&pool, &other).await, [0, 1, 2, 1]);
    })
    .await;
}

#[tokio::test]
async fn a_delete_broken_after_the_proposals_resumes() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        // Broken in the proposals stage, whose batch comes back whole, and
        // after it, with every proposal gone and the workspace row still there.
        for (n, count, left) in [("1", "proposals_erased", 3), ("2", "events_erased", 0)] {
            let ws = create(&pool, &format!("r{n}")).await;
            with_three_proposals(&pool, &ws, n).await;
            break_delete_past(&pool, count, 0).await;
            delete(&pool, &format!("d{n}1"), &ws).await.unwrap_err();
            assert_eq!(stored(&pool, &ws).await, [0, left, 9, 1], "{count}");
            set_schema(&pool, WORKSPACES, Value::Null).await;

            let receipt = delete(&pool, &format!("d{n}2"), &ws).await.unwrap();
            assert_eq!(erased(&receipt), json!([0, 3, 8, true]), "{count}");
            assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0], "{count}");
        }
    })
    .await;
}

#[tokio::test]
async fn a_delete_broken_between_batches_resumes() {
    // Review Focus 6.
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        broken_delete(&pool, &ws).await;
        let receipt = delete(&pool, "d1", &ws).await.unwrap();
        assert_eq!(erased(&receipt), json!([2_500, 1, 3, true]));
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
        let event = last_event(&pool, &ws).await;
        assert_eq!(event["receipt"], receipt);
        assert_eq!(event["caller"], json!(person()));
        assert_eq!(delete(&pool, "d1", &ws).await.unwrap(), receipt);
    })
    .await;
}

/// Another credential of the commit tier ends the delete under its own id. The
/// event still names who began it.
#[tokio::test]
async fn another_caller_ends_a_broken_delete() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        broken_delete(&pool, &ws).await;
        let operator = Caller {
            name: "local".into(),
            role: CallerRole::Operator,
            user: None,
        };
        let operation = json!({"op": "delete", "workspace": ws});
        let receipt = decide(&pool, operator, "d2", operation).await.unwrap();
        assert_eq!(erased(&receipt), json!([2_500, 1, 3, true]));
        let event = last_event(&pool, &ws).await;
        assert_eq!(event["caller"], json!(person()));
        assert_eq!(event["receipt"], receipt);
        // The first caller still gets the result of the request it sent.
        assert_eq!(delete(&pool, "d1", &ws).await.unwrap(), receipt);
    })
    .await;
}

#[tokio::test]
async fn a_workspace_being_deleted_takes_no_other_write() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        broken_delete(&pool, &ws).await;
        let before = stored(&pool, &ws).await;
        let text = format!(
            "workspace '{ws}' is being deleted and takes no other write. Another delete of it continues where the last one stopped"
        );
        let id = format!("{ws}-p1");
        for (request_id, operation) in [
            ("w1", json!({"op": "add", "entries": [{"kind": "note", "text": "t"}]})),
            ("w2", json!({"op": "rename", "name": "m"})),
            ("w3", json!({"op": "restore"})),
            ("w4", json!({"op": "discard"})),
            ("w5", json!({"op": "propose", "draft": node("Late")})),
        ] {
            let mut operation = operation;
            operation["workspace"] = json!(ws);
            conflict(
                try_write(&pool, person(), request_id, operation).await,
                &text,
            );
        }
        conflict(
            try_revise(&pool, agent(), "w6", &id, 1, node("Late")).await,
            &text,
        );
        conflict(commit(&pool, "c1", &id, 1).await, &text);
        conflict(decline(&pool, "x1", &id, 1, "no").await, &text);
        let refused = send_decide(
            &pool,
            agent(),
            WorkspaceGrant::Write,
            "d1",
            json!({"op": "delete", "workspace": ws}),
        )
        .await;
        assert_eq!(refused.error_code.as_deref(), Some("ACCESS_DENIED"));
        assert_eq!(stored(&pool, &ws).await, before);

        // No read shows a part of what is left.
        let listed = read(&pool, json!({"op": "list", "discarded": true})).await;
        assert_eq!(listed["workspaces"][0]["id"], ws);
        assert_eq!(listed["workspaces"][0]["deleting"], true);
        let state = json!({"op": "state", "workspace": ws, "removed": true});
        let state = read(&pool, state).await;
        assert_eq!(state["workspace"]["deleting"], true);
        assert_eq!(
            (&state["entries"], &state["proposals"], &state["more"]),
            (&json!([]), &json!([]), &Value::Null)
        );
        for named in [json!({}), json!({"workspace": ws})] {
            assert_eq!(proposals(&pool, named).await["proposals"], json!([]));
        }
        let event = last_event(&pool, &ws).await;
        assert_eq!(event["receipt"]["finished"], false);
    })
    .await;
}

/// ArangoDB charged at least 175 bytes for the REMOVE of one entry, so 20,000
/// come to 3.5 MB or more. The limit is lowered for the one statement and for
/// the delete alike: the real one would take some 200,000 rows.
#[tokio::test]
async fn a_workspace_far_above_one_transaction_is_deleted() {
    // Review Focus 6.
    const LIMIT: u64 = 2 * 1024 * 1024;
    const PLANTED: u64 = 20_000;
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        plant_entries(&pool, &ws, PLANTED).await;
        discard(&pool, "discard", &ws).await;
        assert_eq!(stored(&pool, &ws).await, [PLANTED, 0, 2, 1]);

        let whole = pool
            .writer()
            .post(
                "cursor",
                &json!({
                    "query": "FOR r IN @@entries FILTER r.workspace == @workspace \
                              REMOVE r IN @@entries",
                    "bindVars": {"@entries": ENTRIES, "workspace": ws},
                    "options": {"maxTransactionSize": LIMIT},
                }),
            )
            .await;
        match whole {
            // Error 32 alone is also what a query past its memory gets.
            Err(ArangoError::Api {
                error_num: 32,
                message,
                ..
            }) => assert!(
                message
                    .to_ascii_lowercase()
                    .contains("transaction size limit"),
                "{message}"
            ),
            other => panic!("one transaction held it all: {other:?}"),
        }
        assert_eq!(stored(&pool, &ws).await, [PLANTED, 0, 2, 1]);

        let mut counted = 0;
        let mut last = Value::Null;
        for _ in 0..20 {
            let mut request: DecideRequest = serde_json::from_value(json!({
                "request_id": "d1", "operation": {"op": "delete", "workspace": ws},
            }))
            .unwrap();
            request.caller = Some(person());
            last = workspace::decide_within(&pool, request, LIMIT)
                .await
                .unwrap();
            let now = last["entries_erased"].as_u64().unwrap();
            assert!(now > counted, "{last}");
            counted = now;
            if last["finished"] == true {
                break;
            }
        }
        assert_eq!(erased(&last), json!([PLANTED, 0, 2, true]));
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
    })
    .await;
}

/// The largest rows there are, more of each than one batch holds, under the
/// real limit.
#[tokio::test]
async fn a_batch_of_the_largest_rows_fits_one_transaction() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        plant_large(&pool, PROPOSALS, &ws, 101, 200 * 1024).await;
        plant_large(&pool, EVENTS, &ws, 101, 264 * 1024).await;
        discard(&pool, "discard", &ws).await;
        assert_eq!(stored(&pool, &ws).await, [0, 101, 103, 1]);
        let receipt = delete(&pool, "d1", &ws).await.unwrap();
        assert_eq!(erased(&receipt), json!([0, 101, 103, true]));
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
    })
    .await;
}

#[tokio::test]
async fn two_deletes_at_once_count_each_row_once() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        plant_entries(&pool, &ws, 2_500).await;
        discard(&pool, "discard", &ws).await;
        let (first, second) = tokio::join!(delete(&pool, "d1", &ws), delete(&pool, "d2", &ws));
        for receipt in [first.unwrap(), second.unwrap()] {
            assert_eq!(erased(&receipt), json!([2_500, 0, 2, true]));
        }
        assert_eq!(stored(&pool, &ws).await, [0, 0, 1, 0]);
        last_event(&pool, &ws).await;
    })
    .await;
}

#[tokio::test]
async fn a_request_id_cannot_start_two_deletes() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        broken_delete(&pool, &ws).await;
        let other = create(&pool, "other").await;
        discard(&pool, "w1", &other).await;
        let before = stored(&pool, &other).await;
        conflict(
            delete(&pool, "d1", &other).await,
            "request_id 'd1' was used by this credential with a different payload",
        );
        assert_eq!(stored(&pool, &other).await, before);
        let state = read(&pool, json!({"op": "state", "workspace": other})).await;
        assert_eq!(state["workspace"]["deleting"], false);
        let receipt = delete(&pool, "d1", &ws).await.unwrap();
        assert_eq!(receipt["finished"], true);
    })
    .await;
}

/// A `field` draft: one statement for a list of the note `note` (s53).
fn statement(note: &str, field: &str, text: &str) -> Value {
    json!({"kind": "field", "node": row_of(note), "field": field, "text": text})
}

/// The statement as the note holds it, proposed by the agent and committed by
/// the person.
fn held_statement(proposal: &str, text: &str, entry: Value) -> Value {
    json!({
        "text": text, "entry": entry, "proposal": proposal,
        "proposed_by": agent(), "committed_by": person(),
    })
}

/// A whole row of the notes, `_rev` included, so a rewrite with equal fields
/// shows.
async fn note_row(pool: &ArangoPool, key: &str) -> Value {
    crud::get_document(pool, "notes_nodes", key).await.unwrap()
}

/// Set one field of a note as somebody other than HADES would. Null takes it
/// off the row.
async fn plant(pool: &ArangoPool, note: &str, field: &str, value: Value) {
    let planted = aql(
        pool,
        "FOR r IN @@collection FILTER r._key == @key \
         UPDATE r WITH {[@field]: @value} IN @@collection OPTIONS {keepNull: false} RETURN 1",
        json!({"@collection": "notes_nodes", "key": note, "field": field, "value": value}),
    )
    .await;
    assert_eq!(planted, Some(json!(1)));
}

#[tokio::test]
async fn a_field_commit_changes_one_list_and_nothing_else() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        add(&pool, "a1", &ws, json!([{"kind": "note", "text": "t"}])).await;
        let entry = format!("{ws}-1");
        let own = json!({
            "kind": "node", "label": "Claim", "type": "claim", "text": "body",
            "is": [{"text": "measured", "entry": entry}], "is_not": [{"text": "proven"}],
            "evidence": [entry],
            "links": [{"to": "documents/paper-1", "relation": "found_in"}],
            "inferred": true, "rationale": "r",
        });
        let note = committed(&pool, &ws, "1", own).await;
        let other = committed(&pool, &ws, "2", node("Other")).await;
        let (mut before, others) = (note_row(&pool, &note).await, note_row(&pool, &other).await);
        assert_eq!(before["type"], "claim");
        assert!(others.get("type").is_none());

        let mut draft = statement(&note, "is_not", "a proof");
        draft["evidence"] = json!([entry]);
        propose(&pool, agent(), "p3", &ws, draft).await;
        let id = format!("{ws}-p3");
        assert_eq!(note_row(&pool, &note).await, before);
        let receipt = commit(&pool, "c3", &id, 1).await.unwrap();
        assert_eq!(receipt["created_ids"], json!([]));
        assert_eq!(receipt["changed_ids"], json!([row_of(&note)]));

        let mut after = note_row(&pool, &note).await;
        let list = after["is_not"].as_array_mut().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(
            list.pop(),
            Some(held_statement(&id, "a proof", json!(entry)))
        );
        assert_ne!(after["_rev"], before["_rev"]);
        before["_rev"] = after["_rev"].clone();
        assert_eq!(after, before);
        assert_eq!(note_row(&pool, &other).await, others);
        assert_eq!(count(&pool, "notes_nodes").await, 2);
        assert_eq!(count(&pool, "notes_edges").await, 1);
    })
    .await;
}

#[tokio::test]
async fn a_field_commit_sent_twice_adds_one_statement() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, statement(&note, "is", "one")).await;
        propose(&pool, agent(), "p3", &ws, statement(&note, "is", "two")).await;
        let (first, second) = (format!("{ws}-p2"), format!("{ws}-p3"));

        let receipt = commit(&pool, "c2", &first, 1).await.unwrap();
        assert_eq!(receipt["changed"], true);
        let once = note_row(&pool, &note).await;
        assert_eq!(commit(&pool, "c2", &first, 1).await.unwrap(), receipt);
        let again = commit(&pool, "c9", &first, 1).await.unwrap();
        assert_eq!(again["changed"], false);
        assert_eq!(again["changed_ids"], receipt["changed_ids"]);
        assert_eq!(note_row(&pool, &note).await, once);

        let (one, other) = tokio::join!(
            commit(&pool, "c3", &second, 1),
            commit(&pool, "c4", &second, 1),
        );
        let (one, other) = (one.unwrap(), other.unwrap());
        assert_ne!(one["changed"], other["changed"]);
        assert_eq!(one["changed_ids"], other["changed_ids"]);
        assert_eq!(
            note_row(&pool, &note).await["is"],
            json!([
                held_statement(&first, "one", Value::Null),
                held_statement(&second, "two", Value::Null),
            ])
        );
        // The note, and each statement once.
        assert_eq!(events(&pool, &ws, "commit").await, 3);
    })
    .await;
}

#[tokio::test]
async fn a_note_from_kg_add_node_takes_no_statement() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let mine = json!({"graph": "notes", "key": "mine", "data": {"label": "Mine", "is": []}});
        call(&pool, "kg.add_node", mine).await;
        propose(&pool, agent(), "p1", &ws, statement("mine", "is", "small")).await;
        let id = format!("{ws}-p1");
        let before = (note_row(&pool, "mine").await, counts(&pool).await);
        conflict(
            commit(&pool, "c1", &id, 1).await,
            "note 'notes_nodes/mine' was not made by a workspace commit, and a field draft adds a statement only to one that was",
        );
        assert_eq!((note_row(&pool, "mine").await, counts(&pool).await), before);
        assert_eq!(status(&pool, &id).await, "pending");
    })
    .await;
}

/// What somebody else put where a list belongs is not lost, and a list that is
/// not there counts as an empty one.
#[tokio::test]
async fn a_statement_goes_only_into_a_list() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, statement(&note, "is", "small")).await;
        let id = format!("{ws}-p2");
        let no_list = format!(
            "the is field of note 'notes_nodes/{note}' is not a list, and a statement is held only in a list"
        );
        plant(&pool, &note, "is", json!("plain words")).await;
        let before = (note_row(&pool, &note).await, counts(&pool).await);
        conflict(commit(&pool, "c2", &id, 1).await, &no_list);
        assert_eq!((note_row(&pool, &note).await, counts(&pool).await), before);

        plant(&pool, &note, "is", Value::Null).await;
        assert!(note_row(&pool, &note).await.get("is").is_none());
        commit(&pool, "c2", &id, 1).await.unwrap();
        assert_eq!(
            note_row(&pool, &note).await["is"],
            json!([held_statement(&id, "small", Value::Null)])
        );

    })
    .await;
}

/// Nothing may hold a retract back for good, and with it a workspace's delete. A
/// value that is not a list holds no statement, and the other list still counts.
#[tokio::test]
async fn a_value_that_is_no_list_does_not_hold_a_retract() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        let first = committed(&pool, &ws, "2", statement(&note, "is", "one")).await;
        let second = committed(&pool, &ws, "3", statement(&note, "is_not", "two")).await;

        plant(&pool, &note, "is", json!({"0": "plain"})).await;
        let row = note_row(&pool, &note).await;
        let receipt = retract(&pool, "x1", &first, 1).await.unwrap();
        assert_eq!(receipt["changed"], true);
        assert_eq!(receipt["changed_ids"], json!([]));
        assert_eq!(receipt["already_gone"], json!([row_of(&note)]));
        assert_eq!(status(&pool, &first).await, "retracted");
        assert_eq!(note_row(&pool, &note).await, row);

        plant(&pool, &note, "is", json!("plain words")).await;
        conflict(
            retract(&pool, "x2", &note, 1).await,
            &format!(
                "note 'notes_nodes/{note}' holds a statement of proposal '{second}', and retract removes no note that another proposal added to"
            ),
        );
        retract(&pool, "x3", &second, 1).await.unwrap();
        let receipt = retract(&pool, "x2", &note, 1).await.unwrap();
        assert_eq!(receipt["removed_ids"], json!([row_of(&note)]));
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}

#[tokio::test]
async fn a_field_retract_takes_out_its_one_statement() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let own = json!({"kind": "node", "label": "Claim", "is": [{"text": "own"}]});
        let note = committed(&pool, &ws, "1", own).await;
        let mut before = note_row(&pool, &note).await;
        let first = committed(&pool, &ws, "2", statement(&note, "is", "one")).await;
        let second = committed(&pool, &ws, "3", statement(&note, "is", "two")).await;

        let receipt = retract(&pool, "x1", &first, 1).await.unwrap();
        assert_eq!(receipt["removed_ids"], json!([]));
        assert_eq!(receipt["changed_ids"], json!([row_of(&note)]));
        assert_eq!(receipt["already_gone"], json!([]));
        let mut after = note_row(&pool, &note).await;
        assert_eq!(
            after["is"].as_array_mut().unwrap().pop(),
            Some(held_statement(&second, "two", Value::Null))
        );
        before["_rev"] = after["_rev"].clone();
        assert_eq!(after, before);

        // A new request changes nothing.
        let row = note_row(&pool, &note).await;
        let again = retract(&pool, "x2", &first, 1).await.unwrap();
        assert_eq!(again["changed"], false);
        assert_eq!(again["changed_ids"], json!([]));
        assert_eq!(again["already_gone"], json!([row_of(&note)]));
        assert_eq!(note_row(&pool, &note).await, row);

        // The statement was taken out by hand, and for a third the whole note.
        plant(&pool, &note, "is", json!([])).await;
        let receipt = retract(&pool, "x3", &second, 1).await.unwrap();
        assert_eq!(receipt["changed_ids"], json!([]));
        assert_eq!(receipt["already_gone"], json!([row_of(&note)]));
        let third = committed(&pool, &ws, "4", statement(&note, "is_not", "three")).await;
        crud::delete_document(&pool, "notes_nodes", &note)
            .await
            .unwrap();
        let receipt = retract(&pool, "x4", &third, 1).await.unwrap();
        assert_eq!(receipt["changed"], true);
        assert_eq!(receipt["already_gone"], json!([row_of(&note)]));
        assert_eq!(status(&pool, &third).await, "retracted");
    })
    .await;
}

/// The statement comes from another workspace, whose delete it holds back.
#[tokio::test]
async fn a_note_with_anothers_statement_is_not_retracted() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let second = create(&pool, "r2").await;
        for (n, field) in [(1, "is"), (2, "is_not")] {
            let request = |what: &str| format!("{what}{n}");
            let own = json!({"kind": "node", "label": "Claim", field: [{"text": "own"}]});
            let note = committed(&pool, &ws, &request("n"), own).await;
            let draft = statement(&note, field, "small");
            let added = committed(&pool, &second, &request("f"), draft).await;
            let before = (note_row(&pool, &note).await, counts(&pool).await);
            conflict(
                retract(&pool, &request("x"), &note, 1).await,
                &format!(
                    "note 'notes_nodes/{note}' holds a statement of proposal '{added}', and retract removes no note that another proposal added to"
                ),
            );
            assert_eq!((note_row(&pool, &note).await, counts(&pool).await), before);

            discard(&pool, &request("d"), &second).await;
            conflict(
                delete(&pool, &request("e"), &second).await,
                &format!(
                    "workspace '{second}' holds committed proposal '{added}', and delete erases no history behind rows in the graph"
                ),
            );
            let restore = json!({"op": "restore", "workspace": second});
            write(&pool, person(), &request("o"), restore).await;

            retract(&pool, &request("y"), &added, 1).await.unwrap();
            let receipt = retract(&pool, &request("x"), &note, 1).await.unwrap();
            assert_eq!(receipt["removed_ids"], json!([row_of(&note)]));
            assert_eq!(receipt["changed_ids"], json!([]));
        }
        assert_eq!(count(&pool, "notes_nodes").await, 0);
    })
    .await;
}

/// As `a_commit_broken_part_way_leaves_no_row`: the event is the last write.
#[tokio::test]
async fn a_field_commit_broken_part_way_leaves_the_note() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        propose(&pool, agent(), "p2", &ws, statement(&note, "is", "small")).await;
        let id = format!("{ws}-p2");
        let before = (note_row(&pool, &note).await, counts(&pool).await);
        refuse_events(&pool, "commit").await;
        let broken = commit(&pool, "c2", &id, 1).await.unwrap_err();
        assert!(
            broken
                .to_string()
                .contains("hades_ws_events did not store every row"),
            "{broken}"
        );
        assert_eq!((note_row(&pool, &note).await, counts(&pool).await), before);
        assert_eq!(status(&pool, &id).await, "pending");

        set_schema(&pool, EVENTS, Value::Null).await;
        commit(&pool, "c2", &id, 1).await.unwrap();
        assert_eq!(
            note_row(&pool, &note).await["is"],
            json!([held_statement(&id, "small", Value::Null)])
        );
    })
    .await;
}

#[tokio::test]
async fn the_forty_first_statement_is_refused() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        let own = json!({"text": "own", "proposal": note});
        plant(&pool, &note, "is", json!(vec![own; 39])).await;
        for n in [2, 3] {
            let draft = statement(&note, "is", &format!("s{n}"));
            propose(&pool, agent(), &format!("p{n}"), &ws, draft).await;
        }
        // One place is left, and two commits want it at once.
        let ids = [format!("{ws}-p2"), format!("{ws}-p3")];
        let (first, second) = tokio::join!(
            commit(&pool, "c2", &ids[0], 1),
            commit(&pool, "c3", &ids[1], 1),
        );
        let (won, lost, refused) = match (first, second) {
            (Ok(_), refused) => (&ids[0], &ids[1], refused),
            (refused, Ok(_)) => (&ids[1], &ids[0], refused),
            (first, second) => panic!("neither commit passed: {first:?}, {second:?}"),
        };
        let full = format!(
            "the is list of note 'notes_nodes/{note}' holds 40 statements, the most it can hold"
        );
        conflict(refused, &full);
        let row = note_row(&pool, &note).await;
        let list = row["is"].as_array().unwrap();
        assert_eq!(list.len(), 40);
        assert_eq!(list[39]["proposal"], json!(won));
        assert_eq!(status(&pool, lost).await, "pending");
        conflict(commit(&pool, "c4", lost, 1).await, &full);
        assert_eq!(note_row(&pool, &note).await, row);

        // Each list has its own limit, and a retract makes room.
        committed(&pool, &ws, "5", statement(&note, "is_not", "other")).await;
        retract(&pool, "x1", won, 1).await.unwrap();
        commit(&pool, "c6", lost, 1).await.unwrap();
        let row = note_row(&pool, &note).await;
        assert_eq!(row["is"].as_array().unwrap().len(), 40);
        assert_eq!(row["is"][39]["proposal"], json!(lost));
    })
    .await;
}

#[tokio::test]
async fn a_withdrawn_proposal_takes_no_decision() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        propose(&pool, agent(), "p1", &ws, node("Claim")).await;
        let id = format!("{ws}-p1");
        aql(
            &pool,
            "UPDATE @key WITH {status: \"withdrawn\"} IN @@proposals RETURN 1",
            json!({"@proposals": PROPOSALS, "key": id}),
        )
        .await
        .unwrap();
        let refusal = |operation: &str| {
            format!("proposal '{id}' is withdrawn, and {operation} takes a pending proposal")
        };
        let before = counts(&pool).await;
        conflict(commit(&pool, "c1", &id, 1).await, &refusal("commit"));
        conflict(
            decline(&pool, "x1", &id, 1, "no").await,
            &refusal("decline"),
        );
        let other = node("Other");
        conflict(
            try_revise(&pool, agent(), "v1", &id, 1, other).await,
            &refusal("revise"),
        );
        assert_eq!(counts(&pool).await, before);
        assert_eq!(
            pages(&pool, json!({"status": "withdrawn"})).await,
            [[id.clone()]]
        );
        assert_eq!(proposals(&pool, json!({})).await["proposals"], json!([]));

        // It does not hold back a delete.
        discard(&pool, "d1", &ws).await;
        let receipt = delete(&pool, "e1", &ws).await.unwrap();
        assert_eq!(receipt["finished"], true);
    })
    .await;
}

#[tokio::test]
async fn a_pending_edge_to_a_retracted_note_is_refused() {
    with_temp_db("ws_prop", Fixtures::Empty, |pool| async move {
        let ws = setup(&pool).await;
        let note = committed(&pool, &ws, "1", node("Claim")).await;
        let draft = edge("documents/paper-1", &row_of(&note));
        propose(&pool, agent(), "p2", &ws, draft).await;
        let id = format!("{ws}-p2");
        retract(&pool, "x1", &note, 1).await.unwrap();
        let before = counts(&pool).await;
        conflict(
            commit(&pool, "c2", &id, 1).await,
            &format!(
                "proposal '{id}' names 'notes_nodes/{note}' in draft.to, and this database no longer holds that row"
            ),
        );
        assert_eq!(counts(&pool).await, before);
    })
    .await;
}

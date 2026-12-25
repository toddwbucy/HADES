//! The workspace store against a disposable database (g8).
use hades_core::config::HadesConfig;
use hades_core::db::{ArangoError, ArangoPool, crud, index, query};
use hades_core::dispatch::HandlerError;
use hades_core::service::{
    ConnectionPolicy, DatabaseScope, WorkspaceGrant, handle_request, handler_error_code,
};
use hades_core::test_support::{Fixtures, with_temp_db};
use hades_core::workspace::{
    self, COLLECTIONS, Caller, CallerRole, DecideRequest, ENTRIES, EVENTS, MAX_REPLY_BYTES,
    ReadRequest, WORKSPACES, WriteRequest,
};
use serde_json::{Value, json};
use std::time::Duration;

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

async fn create(pool: &ArangoPool, caller: Caller, request_id: &str, name: &str) -> String {
    let receipt = write(
        pool,
        caller,
        request_id,
        json!({"op": "create", "name": name}),
    )
    .await;
    receipt["workspace"].as_str().unwrap().to_owned()
}

async fn try_add(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    workspace: &str,
    entries: Value,
) -> Result<Value, HandlerError> {
    let operation = json!({"op": "add", "workspace": workspace, "entries": entries});
    try_write(pool, caller, request_id, operation).await
}

async fn add(
    pool: &ArangoPool,
    caller: Caller,
    request_id: &str,
    workspace: &str,
    entries: Value,
) -> Value {
    try_add(pool, caller, request_id, workspace, entries)
        .await
        .unwrap()
}

async fn try_delete(
    pool: &ArangoPool,
    request_id: &str,
    workspace: &str,
) -> Result<Value, HandlerError> {
    workspace::decide(pool, delete_request(request_id, workspace)).await
}

fn delete_request(request_id: &str, workspace: &str) -> DecideRequest {
    let mut request: DecideRequest = serde_json::from_value(json!({
        "request_id": request_id,
        "operation": {"op": "delete", "workspace": workspace},
    }))
    .unwrap();
    request.caller = Some(person());
    request
}

async fn try_read(pool: &ArangoPool, operation: Value) -> Result<Value, HandlerError> {
    let request: ReadRequest = serde_json::from_value(json!({"operation": operation})).unwrap();
    workspace::read(pool, request).await
}

async fn read(pool: &ArangoPool, operation: Value) -> Value {
    try_read(pool, operation).await.unwrap()
}

async fn read_state(pool: &ArangoPool, workspace: &str) -> Value {
    read(pool, json!({"op": "state", "workspace": workspace})).await
}

async fn read_history(pool: &ArangoPool, workspace: &str) -> Value {
    read(pool, json!({"op": "history", "workspace": workspace})).await
}

/// The ids `list` returns, in its order.
async fn listed(pool: &ArangoPool, discarded: bool) -> Vec<String> {
    let reply = read(pool, json!({"op": "list", "discarded": discarded})).await;
    assert_eq!(reply["partial"], false);
    assert_eq!(reply["database"], pool.database());
    reply["workspaces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

async fn seed_document(pool: &ArangoPool, key: &str) {
    match crud::create_collection(pool, "documents", Some(2)).await {
        Ok(_)
        | Err(ArangoError::Api {
            error_num: 1207, ..
        }) => {}
        Err(error) => panic!("create documents: {error}"),
    }
    crud::insert_document(pool, "documents", &json!({"_key": key, "title": key}))
        .await
        .unwrap();
}

async fn rows_of(pool: &ArangoPool, collection: &str, workspace: &str) -> u64 {
    query::query_single(
        pool,
        "RETURN LENGTH(FOR r IN @@collection FILTER r.workspace == @workspace RETURN 1)",
        Some(&json!({"@collection": collection, "workspace": workspace})),
        query::ExecutionTarget::Reader,
    )
    .await
    .unwrap()
    .unwrap()
    .as_u64()
    .unwrap()
}

async fn workspace_collections(pool: &ArangoPool) -> Vec<(String, u32)> {
    let mut found: Vec<_> = crud::list_collections(pool, true)
        .await
        .unwrap()
        .into_iter()
        .filter(|c| c.name.starts_with("hades_ws_"))
        .map(|c| (c.name, c.collection_type))
        .collect();
    found.sort();
    found
}

fn notes(n: usize, text: &str) -> Value {
    json!(vec![json!({"kind": "note", "text": text}); n])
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
    let error = result.unwrap_err();
    assert_eq!(handler_error_code(&error), "NOT_FOUND", "{error:?}");
    match error {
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

#[tokio::test]
async fn a_workspace_is_stored_and_history_names_each_caller() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "reading list").await;
        add(
            &pool,
            agent(),
            "r1",
            &id,
            json!([{"kind": "item", "target": "documents/paper-1"}]),
        )
        .await;
        add(
            &pool,
            person(),
            "r2",
            &id,
            json!([{"kind": "pin", "target": "documents/paper-1", "note": "see 4"}]),
        )
        .await;

        let state = read_state(&pool, &id).await;
        assert_eq!(
            state["entries"][0]["added_by"],
            json!({"name": "reader", "role": "agent", "user": "laptop"})
        );
        assert_eq!(
            state["entries"][1]["added_by"],
            json!({"name": "laptop", "role": "person", "user": "laptop"})
        );
        assert_eq!(state["entries"][0]["id"], format!("{id}-1"));
        assert_eq!(state["workspace"]["live_entries"], 2);

        let events = read_history(&pool, &id).await["events"].clone();
        let events = events.as_array().unwrap();
        assert_eq!(events.len(), 3);
        for (i, event) in events.iter().enumerate() {
            assert_eq!(event["sequence"], i as u64 + 1);
            assert_eq!(event["event_hash"], workspace::event_hash(event));
            let before = if i == 0 {
                json!("")
            } else {
                events[i - 1]["event_hash"].clone()
            };
            assert_eq!(event["previous_hash"], before);
        }
        assert_eq!(events[1]["caller"]["name"], "reader");
        assert_eq!(events[1]["caller"]["user"], "laptop");
    })
    .await;
}

#[tokio::test]
async fn add_is_all_or_none() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "n").await;
        let mut entries = vec![json!({"kind": "item", "target": "documents/paper-1"}); 100];
        entries[57]["target"] = json!("documents/none");
        invalid(
            try_add(&pool, agent(), "r1", &id, json!(entries)).await,
            "entries[57].target",
            &format!("no row 'documents/none' in database '{}'", pool.database()),
        );
        let state = read_state(&pool, &id).await;
        assert_eq!(state["entries"], json!([]));
        assert_eq!(state["workspace"]["event_seq"], 1);
        assert_eq!(rows_of(&pool, EVENTS, &id).await, 1);

        let receipt = add(&pool, agent(), "r2", &id, notes(100, "t")).await;
        assert_eq!(receipt["changed"], true);
        assert_eq!(receipt["sequence"], 2);
        let added = receipt["entries"].as_array().unwrap();
        assert_eq!(added.len(), 100);
        for (i, entry) in added.iter().enumerate() {
            let seq = i + 1;
            assert_eq!(
                entry,
                &json!({"id": format!("{id}-{seq}"), "seq": seq, "added": true})
            );
        }
        let state = read_state(&pool, &id).await;
        assert_eq!(state["entries"].as_array().unwrap().len(), 100);
        assert_eq!(state["workspace"]["live_entries"], 100);
    })
    .await;
}

#[tokio::test]
async fn a_repeat_add_returns_what_is_held() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "n").await;
        let item = json!([{"kind": "item", "target": "documents/paper-1"}]);
        let first = add(&pool, person(), "r2", &id, item.clone()).await;
        assert_eq!(first["sequence"], 2);

        let again = add(&pool, person(), "r3", &id, item).await;
        assert_eq!(
            again,
            json!({
                "workspace": id, "sequence": 2, "changed": false,
                "entries": [{"id": format!("{id}-1"), "seq": 1, "added": false}],
            })
        );
        assert_eq!(read_state(&pool, &id).await["workspace"]["event_seq"], 2);

        let quoted = add(
            &pool,
            person(),
            "r4",
            &id,
            json!([{"kind": "item", "target": "documents/paper-1", "excerpt": "q"}]),
        )
        .await;
        assert_eq!(
            quoted["entries"],
            json!([{"id": format!("{id}-2"), "seq": 2, "added": true}])
        );

        let pin = json!({"kind": "pin", "target": "documents/paper-1"});
        let pins = add(&pool, person(), "r5", &id, json!([pin, pin])).await;
        assert_eq!(
            pins["entries"],
            json!([
                {"id": format!("{id}-3"), "seq": 3, "added": true},
                {"id": format!("{id}-4"), "seq": 4, "added": true},
            ])
        );
        assert_eq!(read_state(&pool, &id).await["workspace"]["live_entries"], 4);
    })
    .await;
}

#[tokio::test]
async fn a_request_id_returns_its_first_result() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        // The person's `r1` makes the workspace and the agent's `r1` adds to
        // it: one id, two credentials, two requests.
        let id = create(&pool, person(), "r1", "n").await;
        let first = add(&pool, agent(), "r1", &id, notes(1, "one")).await;
        assert_eq!(first["changed"], true);
        let again = add(&pool, agent(), "r1", &id, notes(1, "one")).await;
        assert_eq!(first, again);
        assert_eq!(rows_of(&pool, EVENTS, &id).await, 2);
        assert_eq!(rows_of(&pool, ENTRIES, &id).await, 1);

        conflict(
            try_add(&pool, agent(), "r1", &id, notes(1, "two")).await,
            "request_id 'r1' was used by this credential with a different payload",
        );
        // The rule is the transaction's own, not only the early look of `add`.
        conflict(
            try_write(
                &pool,
                agent(),
                "r1",
                json!({"op": "discard", "workspace": id}),
            )
            .await,
            "request_id 'r1' was used by this credential with a different payload",
        );
        assert_eq!(rows_of(&pool, EVENTS, &id).await, 2);

        // A repeated create returns the first workspace and makes no second.
        assert_eq!(create(&pool, person(), "r1", "n").await, id);
        assert_eq!(listed(&pool, false).await, [id]);
    })
    .await;
}

#[tokio::test]
async fn a_replayed_add_returns_its_receipt_after_its_row_is_gone() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "n").await;
        let item = json!([{"kind": "item", "target": "documents/paper-1"}]);
        let first = add(&pool, agent(), "r2", &id, item.clone()).await;
        crud::delete_document(&pool, "documents", "paper-1")
            .await
            .unwrap();

        assert_eq!(add(&pool, agent(), "r2", &id, item).await, first);
        let history = read_history(&pool, &id).await;
        let adds = history["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| event["operation"] == "add")
            .count();
        assert_eq!(adds, 1);

        // A different payload is told about the id, not about its pointer.
        conflict(
            try_add(
                &pool,
                agent(),
                "r2",
                &id,
                json!([{"kind": "pin", "target": "documents/paper-1"}]),
            )
            .await,
            "request_id 'r2' was used by this credential with a different payload",
        );
    })
    .await;
}

#[tokio::test]
async fn change_and_remove_name_a_revision() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "n").await;
        add(
            &pool,
            person(),
            "r2",
            &id,
            json!([
                {"kind": "item", "target": "documents/paper-1"},
                {"kind": "pin", "target": "documents/paper-1", "note": "see 4"},
            ]),
        )
        .await;
        let (item, pin) = (format!("{id}-1"), format!("{id}-2"));

        let change = |entry: &str, revision: u64, field: &str, value: Value| {
            let mut operation = json!({
                "op": "change", "workspace": id, "entry": entry, "revision": revision,
            });
            operation[field] = value;
            operation
        };
        let receipt = write(&pool, agent(), "a1", change(&pin, 1, "seen", json!(true))).await;
        assert_eq!(
            receipt,
            json!({"workspace": id, "sequence": 3, "changed": true, "entry": pin, "revision": 2})
        );
        conflict(
            try_write(&pool, agent(), "a2", change(&pin, 1, "seen", json!(false))).await,
            &format!("entry '{pin}' is at revision 2, not 1"),
        );
        invalid(
            try_write(&pool, agent(), "a3", change(&item, 1, "seen", json!(true))).await,
            "seen",
            "a item holds no seen",
        );
        // The value it already holds: nothing is written.
        let same = write(&pool, agent(), "a4", change(&pin, 2, "seen", json!(true))).await;
        assert_eq!(
            same,
            json!({"workspace": id, "sequence": 3, "changed": false, "entry": pin, "revision": 2})
        );
        let absent = format!("{id}-9");
        not_found(
            try_write(
                &pool,
                agent(),
                "a5",
                change(&absent, 1, "seen", json!(true)),
            )
            .await,
            ENTRIES,
            &absent,
        );

        let entries = read_state(&pool, &id).await["entries"].clone();
        assert_eq!(entries[1]["seen"], true);
        assert_eq!(entries[1]["note"], "see 4");
        assert_eq!(entries[1]["changed_by"]["name"], "reader");
        assert_eq!(entries[1]["added_by"]["name"], "laptop");
        assert_eq!(entries[0]["revision"], 1);

        let remove = |revision: u64| json!({"op": "remove", "workspace": id, "entry": item, "revision": revision});
        conflict(
            try_write(&pool, agent(), "a6", remove(4)).await,
            &format!("entry '{item}' is at revision 1, not 4"),
        );
        let receipt = write(&pool, agent(), "a7", remove(1)).await;
        assert_eq!(
            receipt,
            json!({"workspace": id, "sequence": 4, "changed": true, "entry": item, "revision": 2})
        );
        conflict(
            try_write(&pool, agent(), "a8", change(&item, 2, "excerpt", json!("q"))).await,
            &format!("entry '{item}' was removed"),
        );

        let state = read_state(&pool, &id).await;
        assert_eq!(state["workspace"]["live_entries"], 1);
        assert_eq!(state["entries"].as_array().unwrap().len(), 1);
        assert_eq!(state["entries"][0]["id"], pin);
        let all = read(
            &pool,
            json!({"op": "state", "workspace": id, "removed": true}),
        )
        .await;
        assert_eq!(all["entries"].as_array().unwrap().len(), 2);
        assert_eq!(all["entries"][0]["id"], item);
        assert_eq!(all["entries"][0]["removed"], true);
        assert_eq!(all["entries"][0]["removed_by"]["name"], "reader");
        assert!(all["entries"][0]["removed_at"].is_string());
    })
    .await;
}

#[tokio::test]
async fn a_pointer_stays_inside_the_library() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "n").await;
        for (request_id, target) in [("r2", "documents/missing"), ("r3", "nocollection/x")] {
            invalid(
                try_add(
                    &pool,
                    person(),
                    request_id,
                    &id,
                    json!([
                        {"kind": "item", "target": "documents/paper-1"},
                        {"kind": "pin", "target": target},
                    ]),
                )
                .await,
                "entries[1].target",
                &format!("no row '{target}' in database '{}'", pool.database()),
            );
        }
        assert_eq!(rows_of(&pool, ENTRIES, &id).await, 0);
        assert_eq!(rows_of(&pool, EVENTS, &id).await, 1);
    })
    .await;
}

#[tokio::test]
async fn a_note_sits_on_a_live_entry_of_its_own_workspace() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = create(&pool, person(), "r1", "one").await;
        let other = create(&pool, person(), "r2", "two").await;
        add(&pool, person(), "r3", &id, notes(2, "t")).await;
        add(&pool, person(), "r4", &other, notes(1, "t")).await;
        let note_on = |entry: &str| json!([{"kind": "note", "text": "t", "on": entry}]);

        // The id itself names its workspace, so this one is refused by its
        // shape, before the store looks for the row.
        invalid(
            try_add(&pool, person(), "r5", &id, note_on(&format!("{other}-1"))).await,
            "entries[0].on",
            &format!("an entry id of workspace '{id}' is that id, a hyphen and a number"),
        );

        let removed = format!("{id}-1");
        write(
            &pool,
            person(),
            "r6",
            json!({"op": "remove", "workspace": id, "entry": removed, "revision": 1}),
        )
        .await;
        for (request_id, entry) in [("r7", removed), ("r8", format!("{id}-9"))] {
            invalid(
                try_add(&pool, person(), request_id, &id, note_on(&entry)).await,
                "entries[0].on",
                &format!("no live entry '{entry}' in workspace '{id}'"),
            );
        }
        assert_eq!(rows_of(&pool, ENTRIES, &id).await, 2);

        let live = format!("{id}-2");
        add(&pool, person(), "r9", &id, note_on(&live)).await;
        let state = read_state(&pool, &id).await;
        assert_eq!(state["entries"][1]["on"], live);
    })
    .await;
}

#[tokio::test]
async fn a_workspace_holds_at_most_5000_live_entries() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = create(&pool, person(), "r1", "n").await;
        for call in 0..50 {
            add(&pool, person(), &format!("fill-{call}"), &id, notes(100, "t")).await;
        }
        conflict(
            try_add(&pool, person(), "over", &id, notes(1, "t")).await,
            &format!(
                "workspace '{id}' holds 5000 live entries and one workspace holds at most 5000. This call adds 1"
            ),
        );
        assert_eq!(rows_of(&pool, ENTRIES, &id).await, 5_000);
        write(
            &pool,
            person(),
            "less",
            json!({"op": "remove", "workspace": id, "entry": format!("{id}-7"), "revision": 1}),
        )
        .await;
        let receipt = add(&pool, person(), "fits", &id, notes(1, "t")).await;
        assert_eq!(
            receipt["entries"],
            json!([{"id": format!("{id}-5001"), "seq": 5001, "added": true}])
        );
    })
    .await;
}

#[tokio::test]
async fn state_pages_and_filters() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let id = create(&pool, person(), "r1", "n").await;
        // Every fifth entry is a pin, so 200 of the 250 are notes.
        let mixed: Vec<Value> = (1..=250)
            .map(|seq| match seq % 5 {
                0 => json!({"kind": "pin", "target": "documents/paper-1"}),
                _ => json!({"kind": "note", "text": "t"}),
            })
            .collect();
        for (call, entries) in mixed.chunks(100).enumerate() {
            add(
                &pool,
                person(),
                &format!("fill-{call}"),
                &id,
                json!(entries),
            )
            .await;
        }

        let mut after = Value::Null;
        let mut seen = Vec::new();
        for (rows, more) in [(100, json!(100)), (100, json!(200)), (50, Value::Null)] {
            let page = read(
                &pool,
                json!({"op": "state", "workspace": id, "after": after}),
            )
            .await;
            let entries = page["entries"].as_array().unwrap();
            assert_eq!(entries.len(), rows);
            assert_eq!(page["more"], more);
            seen.extend(entries.iter().map(|entry| entry["seq"].as_u64().unwrap()));
            after = more;
        }
        assert_eq!(seen, (1..=250).collect::<Vec<u64>>());

        let page = read(
            &pool,
            json!({"op": "state", "workspace": id, "kinds": ["note"], "limit": 500}),
        )
        .await;
        let entries = page["entries"].as_array().unwrap();
        assert!(entries.iter().all(|entry| entry["kind"] == "note"));
        let seqs: Vec<u64> = entries
            .iter()
            .map(|entry| entry["seq"].as_u64().unwrap())
            .collect();
        assert_eq!(
            seqs,
            (1..=250).filter(|seq| seq % 5 != 0).collect::<Vec<u64>>()
        );
        assert_eq!(page["more"], Value::Null);

        let history = read(
            &pool,
            json!({"op": "history", "workspace": id, "after": 1, "limit": 2}),
        )
        .await;
        assert_eq!(history["workspace"], id);
        assert_eq!(history["events"].as_array().unwrap().len(), 2);
        assert_eq!(history["events"][0]["sequence"], 2);
        assert_eq!(history["more"], 3);
        let end = read(&pool, json!({"op": "history", "workspace": id, "after": 4})).await;
        assert_eq!(end["events"], json!([]));
        assert_eq!(end["more"], Value::Null);

        // 90 notes of 12,000 bytes pass 1 MiB. One call holds 256 KiB, so they
        // go in by eighteens.
        let big = create(&pool, person(), "r2", "big").await;
        let text = "x".repeat(12_000);
        for call in 0..5 {
            add(
                &pool,
                person(),
                &format!("big-{call}"),
                &big,
                notes(18, &text),
            )
            .await;
        }
        let first = read_state(&pool, &big).await;
        assert!(serde_json::to_vec(&first).unwrap().len() <= MAX_REPLY_BYTES);
        let held = first["entries"].as_array().unwrap().len();
        assert!((1..90).contains(&held), "{held}");
        assert_eq!(first["more"], held);
        let rest = read(
            &pool,
            json!({"op": "state", "workspace": big, "after": first["more"]}),
        )
        .await;
        assert_eq!(rest["entries"].as_array().unwrap().len(), 90 - held);
        assert_eq!(rest["entries"][0]["seq"], held + 1);
        assert_eq!(rest["more"], Value::Null);
    })
    .await;
}

/// Follow `more` from the start, and return the position of every row.
async fn walk(pool: &ArangoPool, op: &str, workspace: &str, field: &str, at: &str) -> Vec<u64> {
    let mut after = Value::Null;
    let mut seen = Vec::new();
    for page in 0.. {
        let reply = read(
            pool,
            json!({"op": op, "workspace": workspace, "after": after, "limit": 500}),
        )
        .await;
        assert!(serde_json::to_vec(&reply).unwrap().len() <= MAX_REPLY_BYTES);
        let rows = reply[field].as_array().unwrap();
        assert!(!rows.is_empty(), "{op} page {page}");
        seen.extend(rows.iter().map(|row| row[at].as_u64().unwrap()));
        after = reply["more"].clone();
        if after.is_null() {
            assert!(page > 0, "{op} fits one page, so this proves nothing");
            break;
        }
        assert_eq!(after, *seen.last().unwrap());
    }
    seen
}

#[tokio::test]
async fn large_rows_are_read_in_pages_that_lose_none() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = create(&pool, person(), "r1", "n").await;
        // Requests near 256 KiB, in runs as long as a batch of events: plain
        // text, text outside ASCII, and control characters, which JSON spells
        // with six bytes each. About 9 MB of events and 540 entries.
        let texts = [
            (21, "x".repeat(12_000)),
            (21, "é".repeat(6_000)),
            (3, "\u{1}".repeat(12_000)),
        ];
        let mut entries = 0;
        for call in 0..36 {
            let (n, text) = &texts[call / 4 % 3];
            entries += *n as u64;
            add(
                &pool,
                person(),
                &format!("fill-{call}"),
                &id,
                notes(*n, text),
            )
            .await;
        }
        assert_eq!(entries, 540);
        assert_eq!(
            walk(&pool, "state", &id, "entries", "seq").await,
            (1..=entries).collect::<Vec<u64>>()
        );
        assert_eq!(
            walk(&pool, "history", &id, "events", "sequence").await,
            (1..=37).collect::<Vec<u64>>()
        );
    })
    .await;
}

#[tokio::test]
async fn discard_restore_and_delete() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = create(&pool, person(), "r1", "n").await;
        let kept = create(&pool, person(), "r2", "kept").await;
        add(&pool, agent(), "a1", &id, notes(3, "t")).await;
        add(&pool, agent(), "a2", &kept, notes(1, "t")).await;
        // Newest `updated_at` first: `kept` was written last.
        assert_eq!(listed(&pool, false).await, [kept.clone(), id.clone()]);
        let discard = json!({"op": "discard", "workspace": id});
        let restore = json!({"op": "restore", "workspace": id});

        let unchanged = json!({"workspace": id, "sequence": 2, "changed": false});
        assert_eq!(
            write(&pool, person(), "r3", restore.clone()).await,
            unchanged
        );
        conflict(
            try_delete(&pool, "r4", &id).await,
            &format!(
                "workspace '{id}' is not discarded, and delete erases only a discarded workspace"
            ),
        );

        let receipt = write(&pool, person(), "r5", discard.clone()).await;
        assert_eq!(
            receipt,
            json!({"workspace": id, "sequence": 3, "changed": true})
        );
        assert_eq!(
            write(&pool, person(), "r6", discard.clone()).await,
            json!({"workspace": id, "sequence": 3, "changed": false})
        );
        assert_eq!(listed(&pool, false).await, std::slice::from_ref(&kept));
        assert_eq!(listed(&pool, true).await, std::slice::from_ref(&id));
        let refusal =
            format!("workspace '{id}' is discarded and takes no write until it is restored");
        conflict(
            try_add(&pool, agent(), "a3", &id, notes(1, "t")).await,
            &refusal,
        );
        conflict(
            try_write(
                &pool,
                agent(),
                "a4",
                json!({"op": "rename", "workspace": id, "name": "m"}),
            )
            .await,
            &refusal,
        );

        write(&pool, person(), "r7", restore).await;
        add(&pool, agent(), "a5", &id, notes(1, "t")).await;
        assert_eq!(listed(&pool, false).await, [id.clone(), kept.clone()]);
        write(&pool, person(), "r8", discard).await;
        let history = read_history(&pool, &id).await;
        let last = history["events"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(last["sequence"], 6);

        let receipt = try_delete(&pool, "r9", &id).await.unwrap();
        assert_eq!(
            receipt,
            json!({
                "workspace": id, "sequence": 7, "changed": true,
                "entries_erased": 4, "events_erased": 6,
            })
        );
        assert_eq!(rows_of(&pool, ENTRIES, &id).await, 0);
        assert_eq!(rows_of(&pool, EVENTS, &id).await, 1);
        assert!(listed(&pool, true).await.is_empty());
        not_found(
            try_read(&pool, json!({"op": "state", "workspace": id})).await,
            WORKSPACES,
            &id,
        );
        let history = read_history(&pool, &id).await;
        let events = history["events"].as_array().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["operation"], "delete");
        assert_eq!(events[0]["caller"], json!(person()));
        assert_eq!(events[0]["sequence"], 7);
        assert_eq!(events[0]["previous_hash"], last["event_hash"]);
        assert_eq!(events[0]["event_hash"], workspace::event_hash(&events[0]));

        assert_eq!(try_delete(&pool, "r9", &id).await.unwrap(), receipt);
        not_found(try_delete(&pool, "r10", &id).await, WORKSPACES, &id);

        // The other workspace keeps every row.
        assert_eq!(rows_of(&pool, ENTRIES, &kept).await, 1);
        assert_eq!(rows_of(&pool, EVENTS, &kept).await, 2);
    })
    .await;
}

/// A `delete` erases in one transaction, and ArangoDB limits its size. The
/// limit is lowered here, since the real one takes some 100,000 rows (g8).
#[tokio::test]
async fn a_delete_too_large_for_one_transaction_is_refused_whole() {
    // ArangoDB charges at least 175 bytes for one entry's REMOVE, so 1,000
    // entries come to 175,000 bytes or more: over five times this limit.
    const LIMIT: u64 = 32 * 1024;
    const CALLS: u64 = 10;
    const HELD: u64 = CALLS * 100;
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = create(&pool, person(), "r1", "n").await;
        for call in 0..CALLS {
            add(&pool, agent(), &format!("a{call}"), &id, notes(100, "t")).await;
        }
        let discard = json!({"op": "discard", "workspace": id});
        write(&pool, person(), "r2", discard.clone()).await;
        // The create, the adds and the discard.
        let events = CALLS + 2;

        // The second round sends the same request again: the refused id was
        // not remembered, so it is refused again and gets no receipt.
        for _ in 0..2 {
            conflict(
                workspace::decide_within(&pool, delete_request("r3", &id), LIMIT).await,
                &format!(
                    "workspace '{id}' holds {HELD} entries, removed ones included, and {events} events. A delete erases them in one transaction, and one transaction holds at most {LIMIT} bytes of changes. This delete passed that size, was refused, and erased nothing"
                ),
            );
            assert_eq!(rows_of(&pool, ENTRIES, &id).await, HELD);
            assert_eq!(rows_of(&pool, EVENTS, &id).await, events);
            assert_eq!(listed(&pool, true).await, std::slice::from_ref(&id));
            let history = read_history(&pool, &id).await;
            let held = history["events"].as_array().unwrap();
            assert_eq!(held.len() as u64, events);
            assert!(held.iter().all(|event| event["operation"] != "delete"));
        }

        let restore = json!({"op": "restore", "workspace": id});
        let receipt = write(&pool, person(), "r4", restore).await;
        assert_eq!(
            receipt,
            json!({"workspace": id, "sequence": events + 1, "changed": true})
        );
        write(&pool, person(), "r5", discard).await;

        // The control: the same rows and the same request fit the real limit.
        assert_eq!(
            try_delete(&pool, "r3", &id).await.unwrap(),
            json!({
                "workspace": id, "sequence": events + 3, "changed": true,
                "entries_erased": HELD, "events_erased": events + 2,
            })
        );
        assert_eq!(rows_of(&pool, ENTRIES, &id).await, 0);
        assert_eq!(rows_of(&pool, EVENTS, &id).await, 1);
    })
    .await;
}

#[tokio::test]
async fn a_rename_stores_a_trimmed_name_and_the_same_values_write_nothing() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let receipt = write(
            &pool,
            person(),
            "r1",
            json!({"op": "create", "name": "  papers ", "purpose": "p"}),
        )
        .await;
        let id = receipt["workspace"].as_str().unwrap().to_owned();
        assert_eq!(
            receipt,
            json!({"workspace": id, "sequence": 1, "changed": true, "name": "papers"})
        );
        let same = json!({"op": "rename", "workspace": id, "name": " papers", "purpose": "p"});
        assert_eq!(
            write(&pool, person(), "r2", same).await,
            json!({"workspace": id, "sequence": 1, "changed": false})
        );
        let other = json!({"op": "rename", "workspace": id, "name": " drafts "});
        assert_eq!(
            write(&pool, person(), "r3", other).await,
            json!({"workspace": id, "sequence": 2, "changed": true})
        );
        let state = read_state(&pool, &id).await;
        assert_eq!(state["workspace"]["name"], "drafts");
        assert_eq!(state["workspace"]["purpose"], "p");
        assert_eq!(state["workspace"]["event_seq"], 2);
    })
    .await;
}

#[tokio::test]
async fn only_what_a_save_holds_moves_the_content() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        seed_document(&pool, "paper-1").await;
        let item = json!({"kind": "item", "target": "documents/paper-1"});
        let pin = json!({"kind": "pin", "target": "documents/paper-1"});
        for (i, case) in ["rename", "add", "change", "remove"].iter().enumerate() {
            let request = |step: &str| format!("{i}-{step}");
            let id = create(&pool, person(), &request("create"), "n").await;
            let entries = json!([item, {"kind": "note", "text": "t"}, pin]);
            add(&pool, agent(), &request("fill"), &id, entries).await;
            let state = read_state(&pool, &id).await["workspace"].clone();
            assert_eq!(state["event_seq"], 2);
            assert_eq!(state.get("saved"), Some(&Value::Null));
            assert_eq!(state.get("changed_since_save"), Some(&Value::Null));

            // What a commit of a save leaves, before there is one.
            let mut saved = json!({
                "node": format!("saved_workspaces/{id}"), "proposal": format!("{id}-p1"),
                "sequence": 2, "member_count": 1, "first_saved_at": "t1", "saved_at": "t1",
                "saved_by": person(),
            });
            crud::update_document(&pool, WORKSPACES, &id, &json!({"saved": saved}))
                .await
                .unwrap();
            // The view leaves the sequence out.
            saved.as_object_mut().unwrap().remove("sequence");

            let quiet = [
                json!({"op": "add", "workspace": id, "entries": [pin]}),
                json!({
                    "op": "change", "workspace": id, "entry": format!("{id}-3"), "revision": 1,
                    "seen": true,
                }),
                json!({"op": "discard", "workspace": id}),
                json!({"op": "restore", "workspace": id}),
            ];
            for (step, operation) in quiet.into_iter().enumerate() {
                let request = request(&format!("quiet-{step}"));
                let receipt = write(&pool, person(), &request, operation.clone()).await;
                assert_eq!(receipt["sequence"], step as u64 + 3, "{operation}");
                let state = read_state(&pool, &id).await["workspace"].clone();
                assert_eq!(state["changed_since_save"], false, "{operation}");
                assert_eq!(state["saved"], saved, "{operation}");
            }

            let operation = match *case {
                "rename" => json!({"op": "rename", "workspace": id, "name": "m"}),
                "add" => json!({
                    "op": "add", "workspace": id,
                    "entries": [{"kind": "item", "target": "documents/paper-1", "excerpt": "q"}],
                }),
                "change" => json!({
                    "op": "change", "workspace": id, "entry": format!("{id}-1"), "revision": 1,
                    "excerpt": "q",
                }),
                _ => json!({
                    "op": "remove", "workspace": id, "entry": format!("{id}-2"), "revision": 1,
                }),
            };
            let receipt = write(&pool, agent(), &request("last"), operation).await;
            assert_eq!(receipt["changed"], true, "{case}");
            let state = read_state(&pool, &id).await["workspace"].clone();
            assert_eq!(state["changed_since_save"], true, "{case}");
            // The save itself stays as it was, and `list` shows the same row.
            assert_eq!(state["saved"], saved, "{case}");
            let list = read(&pool, json!({"op": "list"})).await;
            assert_eq!(list["workspaces"][0], state, "{case}");
        }
    })
    .await;
}

#[tokio::test]
async fn reads_on_a_database_without_the_collections_are_empty() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = "0123456789abcdef";
        assert!(listed(&pool, false).await.is_empty());
        for op in ["state", "history"] {
            not_found(
                try_read(&pool, json!({"op": op, "workspace": id})).await,
                WORKSPACES,
                id,
            );
        }
        // Nor does a write to a workspace that cannot be there make them.
        not_found(
            try_write(
                &pool,
                person(),
                "r1",
                json!({"op": "discard", "workspace": id}),
            )
            .await,
            WORKSPACES,
            id,
        );
        assert!(workspace_collections(&pool).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_write_with_no_caller_writes_nothing() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let request: WriteRequest = serde_json::from_value(
            json!({"request_id": "r1", "operation": {"op": "create", "name": "n"}}),
        )
        .unwrap();
        let decision: DecideRequest = serde_json::from_value(
            json!({"request_id": "r1", "operation": {"op": "delete", "workspace": "0123456789abcdef"}}),
        )
        .unwrap();
        for result in [
            workspace::write(&pool, request).await,
            workspace::decide(&pool, decision).await,
        ] {
            let error = result.unwrap_err();
            assert_eq!(handler_error_code(&error), "SERVICE_ERROR");
            assert_eq!(
                error.to_string(),
                "service error: workspace command reached its handler with no caller"
            );
        }
        assert!(workspace_collections(&pool).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn two_writers_do_not_lose_an_entry() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let id = create(&pool, person(), "r1", "n").await;
        let (first, second) = tokio::join!(
            try_add(&pool, person(), "r2", &id, notes(1, "person")),
            try_add(&pool, agent(), "r2", &id, notes(1, "agent")),
        );
        first.unwrap();
        second.unwrap();
        let state = read_state(&pool, &id).await;
        let seqs: Vec<u64> = state["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["seq"].as_u64().unwrap())
            .collect();
        assert_eq!(seqs, [1, 2]);
        assert_eq!(state["workspace"]["live_entries"], 2);
        assert_eq!(state["workspace"]["event_seq"], 3);
    })
    .await;
}

#[tokio::test]
async fn the_collections_are_asked_for_before_they_are_made() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        create(&pool, person(), "r1", "n").await;
        workspace::ensure_collections(&pool).await.unwrap();
        let mut expected: Vec<(String, u32)> = COLLECTIONS
            .iter()
            .map(|name| (name.to_string(), 2))
            .collect();
        expected.sort();
        assert_eq!(workspace_collections(&pool).await, expected);
        for collection in [ENTRIES, EVENTS] {
            let indexes = index::list_indexes(&pool, collection).await.unwrap();
            assert_eq!(
                indexes.iter().filter(|i| i.fields == ["workspace"]).count(),
                1,
                "{collection}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn a_collection_of_another_type_is_refused() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        crud::create_collection(&pool, EVENTS, Some(3))
            .await
            .unwrap();
        conflict(
            workspace::ensure_collections(&pool)
                .await
                .map(|()| Value::Null),
            &format!("collection '{EVENTS}' is not a document collection, and the workspace store writes only document collections"),
        );
    })
    .await;
}

/// Send one frame as a transport would, under the policy it would build for
/// `caller`, and return the receipt.
async fn send(pool: &ArangoPool, caller: Caller, grant: WorkspaceGrant, frame: Value) -> Value {
    let mut policy = ConnectionPolicy::agent_only();
    policy.caller = Some(caller.name);
    policy.role = caller.role;
    policy.acts_for = caller.user;
    policy.workspace = grant;
    policy.database_scope = DatabaseScope::Own(Some(pool.database().into()));
    let response = handle_request(
        pool,
        &HadesConfig::with_database(pool.database()),
        policy,
        &serde_json::to_vec(&frame).unwrap(),
        Duration::from_secs(30),
    )
    .await;
    assert!(response.success, "{response:?}");
    response.data.unwrap()
}

#[tokio::test]
async fn the_stamp_reaches_history_through_the_request_path() {
    with_temp_db("ws_store", Fixtures::Empty, |pool| async move {
        let created = send(
            &pool,
            person(),
            WorkspaceGrant::Decide,
            json!({"command": "workspace.write", "params": {
                "request_id": "r1", "operation": {"op": "create", "name": "n"},
            }}),
        )
        .await;
        let id = created["workspace"].as_str().unwrap();
        // The same request id as the person's: were the two callers one, the
        // second call would be refused as a changed repeat of the first.
        let added = send(
            &pool,
            agent(),
            WorkspaceGrant::Write,
            json!({"command": "workspace.write", "params": {
                "request_id": "r1", "label": "laptop",
                "operation": {"op": "add", "workspace": id, "entries": notes(1, "t")},
            }}),
        )
        .await;
        assert_eq!(added["sequence"], 2);

        let laptop = json!({"name": "laptop", "role": "person", "user": "laptop"});
        let reader = json!({"name": "reader", "role": "agent", "user": "laptop"});
        let history = read_history(&pool, id).await;
        let events = history["events"].as_array().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["operation"], "create");
        assert_eq!(events[0]["caller"], laptop);
        assert_eq!(events[0]["label"], Value::Null);
        assert_eq!(events[1]["operation"], "add");
        assert_eq!(events[1]["caller"], reader);
        assert_eq!(events[1]["label"], "laptop");

        let state = read_state(&pool, id).await;
        assert_eq!(state["workspace"]["created_by"], laptop);
        assert_eq!(state["entries"][0]["added_by"], reader);
        assert_eq!(state["entries"][0]["label"], "laptop");
    })
    .await;
}

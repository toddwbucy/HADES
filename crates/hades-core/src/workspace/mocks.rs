//! What the unit tests of the store share: the replies of a mock ArangoDB and
//! the calls made against it (g8).

use serde_json::{Value, json};

use super::draft::Draft;
use super::model::*;
use super::store::{read, write};
use crate::cursor_mock::{Mock, Reply};
use crate::db::ArangoPool;
use crate::dispatch::HandlerError;

pub(super) const WS: &str = "0123456789abcdef";

/// The replay lookup, as `seen` names it.
pub(super) const REPLAY: &str = "GET document/hades_ws_events";

pub(super) fn caller() -> Caller {
    Caller {
        name: "reader".into(),
        role: CallerRole::Agent,
        user: Some("laptop".into()),
    }
}

pub(super) fn cursor(rows: Value) -> Reply {
    Reply::page(json!({"result": rows, "hasMore": false}))
}

pub(super) fn not_found(error_num: u32) -> Reply {
    Reply {
        status: 404,
        body: json!({"error": true, "code": 404, "errorNum": error_num, "errorMessage": "x"}),
        gate: None,
    }
}

pub(super) fn begun() -> Reply {
    Reply::page(json!({"result": {"id": "123", "status": "running"}}))
}

pub(super) fn ended(status: &str) -> Reply {
    Reply::page(json!({"result": {"id": "123", "status": status}}))
}

/// A stored workspace. `fields` replace its own.
pub(super) fn workspace_row(fields: Value) -> Value {
    let mut row = json!({
        "_key": WS, "format": 1, "name": "n", "purpose": "", "discarded": false,
        "created_by": caller(), "created_at": "t0", "updated_at": "t0", "entry_seq": 3,
        "live_entries": 3, "proposal_seq": 1, "pending_proposals": 1,
        "committed_proposals": 0, "event_seq": 5, "last_event_hash": "h",
    });
    row.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    row
}

pub(super) fn request(request_id: &str, operation: Value) -> WriteRequest {
    let mut request: WriteRequest =
        serde_json::from_value(json!({"request_id": request_id, "operation": operation})).unwrap();
    request.caller = Some(caller());
    request
}

pub(super) async fn send(pool: &ArangoPool, operation: Value) -> Result<Value, HandlerError> {
    write(pool, request("r1", operation)).await
}

pub(super) fn decision(request_id: &str, operation: Value) -> DecideRequest {
    let mut request: DecideRequest =
        serde_json::from_value(json!({"request_id": request_id, "operation": operation})).unwrap();
    request.caller = Some(caller());
    request
}

/// The graph listing of a database that holds `notes`.
pub(super) fn graphs() -> Reply {
    let ends = json!(["notes_nodes", "documents", "codebase_files"]);
    Reply::page(json!({"graphs": [{"_key": "notes", "edgeDefinitions": [
        {"collection": "notes_edges", "from": ends, "to": ends},
    ]}]}))
}

/// A stored pending proposal, the first of its workspace.
pub(super) fn proposal_row(draft: Value, evidence: Value) -> Value {
    json!({
        "_key": format!("{WS}-p1"), "format": 1, "workspace": WS, "seq": 1,
        "kind": draft["kind"], "draft": draft, "evidence": evidence, "revision": 1,
        "status": "pending", "proposed_by": caller(), "label": null, "proposed_at": "t0",
        "revised_by": null, "revised_at": null, "drafted_by": null, "revisers": [], "decided_by": null, "decided_at": null,
        "reason": null, "created_ids": [], "retracted_by": null, "retracted_at": null, "removed_ids": [],
    })
}

/// A draft as HADES holds it, with the fields the caller left out.
pub(super) fn stored(draft: Value) -> Value {
    serde_json::to_value(serde_json::from_value::<Draft>(draft).unwrap()).unwrap()
}

pub(super) async fn ask(pool: &ArangoPool, operation: Value) -> Result<Value, HandlerError> {
    let request = serde_json::from_value(json!({"operation": operation})).unwrap();
    read(pool, request).await
}

/// The requests a mock has seen, as `METHOD path`.
pub(super) fn seen(mock: &mut Mock) -> Vec<String> {
    std::iter::from_fn(|| mock.events.try_recv().ok())
        .map(
            |(request, _)| match request.split_once(&format!("{EVENTS}/")) {
                // The event's key is a hash.
                Some((path, _)) => format!("{path}{EVENTS}"),
                None => request,
            },
        )
        .collect()
}

#[track_caller]
pub(super) fn refused(result: Result<Value, HandlerError>, name: &str, reason: &str) {
    match result {
        Err(HandlerError::InvalidParameter {
            name: got_name,
            reason: got_reason,
        }) => assert_eq!((got_name.as_str(), got_reason.as_str()), (name, reason)),
        other => panic!("expected a refusal of {name}, got {other:?}"),
    }
}

#[track_caller]
pub(super) fn conflict(result: Result<Value, HandlerError>, message: &str) {
    match result {
        Err(HandlerError::Conflict(got)) => assert_eq!(got, message),
        other => panic!("expected a conflict, got {other:?}"),
    }
}

#[track_caller]
pub(super) fn absent(result: Result<Value, HandlerError>, collection: &str, key: &str) {
    match result {
        Err(HandlerError::DocumentNotFound {
            collection: got_collection,
            key: got_key,
        }) => assert_eq!(
            (got_collection.as_str(), got_key.as_str()),
            (collection, key)
        ),
        other => panic!("expected {collection}/{key} to be missing, got {other:?}"),
    }
}

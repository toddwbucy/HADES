//! Proposals: drafts staged in a workspace, their revisions and the reads of
//! them (g8).
//!
//! Nothing here writes a graph row. A proposal reaches the graph only through a
//! commit.
//!
//! One row is up to about 200 KiB, so a statement that scans or sorts proposals
//! returns their keys alone, and touches at most four short fields. ArangoDB
//! reads whole documents once a scan touches more than five. The rows are then
//! fetched by key.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::draft::{DEFAULT_GRAPH, Draft};
use super::model::*;
use super::store::{
    PAGE_LOOKS, Page, PageCursor, PageRows, Prepared, Tx, Workspace, bounded, ensure_notes_graph,
    fetch_or_empty, in_order, json_error, missing, number, read_page, rows_missing, text,
};
use crate::db::ArangoPool;
use crate::dispatch::{HandlerError, kg_layout};

/// A row is at most 64 KiB of draft and 128 KiB of evidence, and three times
/// that when ArangoDB escapes text outside ASCII. Four are about 2.4 MiB, which
/// keeps under the 4 MiB of one reply (g8).
const PROPOSAL_BATCH: usize = 4;

const PROPOSAL_ROWS: PageRows = PageRows {
    collection: PROPOSALS,
    field: "proposals",
    cursor: PageCursor::Id,
    batch: PROPOSAL_BATCH,
};

/// A proposal row, as stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Proposal {
    /// `{workspace}-p{seq}`.
    #[serde(rename = "_key")]
    pub key: String,
    pub format: u32,
    pub workspace: String,
    pub seq: u64,
    pub kind: String,
    pub draft: Draft,
    /// A copy of each evidence entry, as it stood when this revision was recorded.
    pub evidence: Vec<Value>,
    pub revision: u64,
    pub status: ProposalStatus,
    pub proposed_by: Caller,
    /// The proposer's free text about itself, such as a model name.
    pub label: Option<String>,
    pub proposed_at: String,
    pub revised_by: Option<Caller>,
    pub revised_at: Option<String>,
    /// Who wrote the draft as it stands: the last who changed it. `None` while
    /// it is as proposed. A revise that only takes a new copy of the evidence
    /// is not one.
    #[serde(default)]
    pub drafted_by: Option<Caller>,
    /// Everybody who revised, each once, so that a later revise drops no name
    /// from the row a commit writes (g8).
    #[serde(default)]
    pub revisers: Vec<Caller>,
    pub decided_by: Option<Caller>,
    pub decided_at: Option<String>,
    pub reason: Option<String>,
    pub created_ids: Vec<String>,
    pub retracted_by: Option<Caller>,
    pub retracted_at: Option<String>,
    /// The rows the retract removed, so that a repeat under another request id
    /// still answers them.
    #[serde(default)]
    pub removed_ids: Vec<String>,
}

/// The revisers one proposal holds. They are the credentials of one user, and
/// every row of a commit carries the list.
pub(super) const MAX_REVISERS: usize = 16;

impl Proposal {
    /// Add `caller` to the revisers, or refuse when the list is full.
    fn note_reviser(&mut self, caller: &Caller) -> Result<(), HandlerError> {
        if self.revisers.contains(caller) {
            return Ok(());
        }
        if self.revisers.len() >= MAX_REVISERS {
            return Err(HandlerError::Conflict(format!(
                "proposal '{}' has been revised by {MAX_REVISERS} credentials and takes no further reviser",
                self.key
            )));
        }
        self.revisers.push(caller.clone());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Before the transaction
// ---------------------------------------------------------------------------

/// The workspace, or the refusal of an id that is not held.
async fn held_workspace(pool: &ArangoPool, id: &str) -> Result<Workspace, HandlerError> {
    let rows = fetch_or_empty(
        pool,
        "FOR w IN @@workspaces FILTER w._key == @workspace LIMIT 1 RETURN w",
        json!({"@workspaces": WORKSPACES, "workspace": id}),
        1,
    )
    .await?;
    let row = rows
        .into_iter()
        .next()
        .ok_or_else(|| missing(WORKSPACES, id))?;
    serde_json::from_value(row).map_err(json_error)
}

/// Refuse a workspace that takes no new proposal.
///
/// `prepare` can make the notes graph, and a refused call leaves nothing
/// behind. So this comes before it. The transaction asks again, and its answer
/// is the authority.
pub(super) async fn look_for_workspace(pool: &ArangoPool, id: &str) -> Result<(), HandlerError> {
    let workspace = held_workspace(pool, id).await?;
    workspace.check_writable()?;
    check_room(&workspace)
}

fn check_room(workspace: &Workspace) -> Result<(), HandlerError> {
    let pending = workspace.pending_proposals;
    if pending >= MAX_PENDING_PROPOSALS {
        return Err(HandlerError::Conflict(format!(
            "workspace '{}' holds {pending} pending proposals and one workspace holds at most {MAX_PENDING_PROPOSALS}",
            workspace.key
        )));
    }
    Ok(())
}

/// As `look_for_workspace`, for a call that names a pending proposal. It adds
/// none, so a full workspace takes it.
pub(super) async fn look_for_pending(
    pool: &ArangoPool,
    id: &str,
    revision: u64,
    operation: &str,
) -> Result<(), HandlerError> {
    let rows = fetch_or_empty(
        pool,
        "FOR p IN @@proposals FILTER p._key == @proposal LIMIT 1 \
         RETURN {status: p.status, revision: p.revision}",
        json!({"@proposals": PROPOSALS, "proposal": id}),
        1,
    )
    .await?;
    let mut row = rows
        .into_iter()
        .next()
        .ok_or_else(|| missing(PROPOSALS, id))?;
    held_workspace(pool, proposal_workspace(id)?)
        .await?
        .check_writable()?;
    let status = serde_json::from_value(row["status"].take()).map_err(json_error)?;
    check_pending(id, status, number(&row, "revision")?, revision, operation)
}

/// Refuse a proposal that is decided, or that moved past the revision the call
/// names.
pub(super) fn check_pending(
    id: &str,
    status: ProposalStatus,
    held: u64,
    named: u64,
    operation: &str,
) -> Result<(), HandlerError> {
    check_standing(id, ProposalStatus::Pending, status, held, named, operation)
}

/// Refuse a proposal that does not stand at `wanted`, or that is at another
/// revision than the call names. Status comes first: it says why no other
/// revision would pass either.
pub(super) fn check_standing(
    id: &str,
    wanted: ProposalStatus,
    status: ProposalStatus,
    held: u64,
    named: u64,
    operation: &str,
) -> Result<(), HandlerError> {
    if status != wanted {
        return Err(HandlerError::Conflict(format!(
            "proposal '{id}' is {}, and {operation} takes a {} proposal",
            status.name(),
            wanted.name()
        )));
    }
    if held != named {
        return Err(HandlerError::Conflict(format!(
            "proposal '{id}' is at revision {held}, not {named}"
        )));
    }
    Ok(())
}

impl Draft {
    /// The collections that hold this draft's ends. It makes the default graph
    /// when that is the one named and it is not there.
    pub(super) async fn prepare(&self, pool: &ArangoPool) -> Result<Prepared, HandlerError> {
        if self.graph() == DEFAULT_GRAPH {
            ensure_notes_graph(pool).await?;
        }
        let (nodes, _) = self.layout(pool).await?;
        Ok(Prepared {
            writes: Vec::new(),
            reads: vec![nodes, "documents".into(), "codebase_files".into()],
        })
    }

    /// The node and edge collections of this draft's graph, which has to be
    /// there.
    pub(super) async fn layout(&self, pool: &ArangoPool) -> Result<(String, String), HandlerError> {
        kg_layout(&bounded(pool)?, self.graph())
            .await
            .map_err(|error| match error {
                // It calls its parameter `graph`, and a draft names it by its path.
                HandlerError::InvalidParameter { reason, .. } => invalid("draft.graph", reason),
                other => other,
            })
    }
}

// ---------------------------------------------------------------------------
// Inside the transaction
// ---------------------------------------------------------------------------

impl Tx {
    pub(super) async fn propose(
        &self,
        mut workspace: Workspace,
        draft: Draft,
    ) -> Result<Value, HandlerError> {
        check_room(&workspace)?;
        let evidence = self.grounds(&workspace.key, &draft).await?;
        workspace.proposal_seq += 1;
        workspace.pending_proposals += 1;
        let proposal = Proposal {
            key: format!("{}-p{}", workspace.key, workspace.proposal_seq),
            format: ROW_FORMAT,
            workspace: workspace.key.clone(),
            seq: workspace.proposal_seq,
            kind: draft.kind().into(),
            draft,
            evidence,
            revision: 1,
            status: ProposalStatus::Pending,
            proposed_by: self.call.caller.clone(),
            label: self.call.label.clone(),
            proposed_at: self.at.clone(),
            revised_by: None,
            revised_at: None,
            drafted_by: None,
            revisers: Vec::new(),
            decided_by: None,
            decided_at: None,
            reason: None,
            created_ids: Vec::new(),
            retracted_by: None,
            retracted_at: None,
            removed_ids: Vec::new(),
        };
        let row = serde_json::to_value(&proposal).map_err(json_error)?;
        self.insert(PROPOSALS, &[row]).await?;
        self.finish(workspace, proposal.receipt()).await
    }

    pub(super) async fn revise(
        &self,
        id: &str,
        revision: u64,
        draft: Draft,
    ) -> Result<Value, HandlerError> {
        let mut proposal = self.proposal(id).await?;
        let workspace = self.writable(&proposal.workspace).await?;
        check_pending(
            id,
            proposal.status,
            proposal.revision,
            revision,
            self.call.operation,
        )?;
        let evidence = self.grounds(&workspace.key, &draft).await?;
        if draft == proposal.draft && evidence == proposal.evidence {
            return Ok(workspace.receipt(false, proposal.receipt()));
        }
        proposal.note_reviser(&self.call.caller)?;
        if draft != proposal.draft {
            proposal.drafted_by = Some(self.call.caller.clone());
        }
        proposal.kind = draft.kind().into();
        proposal.draft = draft;
        proposal.evidence = evidence;
        proposal.revision += 1;
        proposal.revised_by = Some(self.call.caller.clone());
        proposal.revised_at = Some(self.at.clone());
        self.store_proposal(&proposal).await?;
        self.finish(workspace, proposal.receipt()).await
    }

    /// Replace the stored row of a proposal that moved.
    pub(super) async fn store_proposal(&self, proposal: &Proposal) -> Result<(), HandlerError> {
        let row = serde_json::to_value(proposal).map_err(json_error)?;
        self.replace(PROPOSALS, &proposal.key, &row).await
    }

    pub(super) async fn proposal(&self, id: &str) -> Result<Proposal, HandlerError> {
        let row = self
            .row(PROPOSALS, id)
            .await?
            .ok_or_else(|| missing(PROPOSALS, id))?;
        serde_json::from_value(row).map_err(json_error)
    }

    /// Check a draft's ends, and return the copies of its evidence.
    async fn grounds(&self, workspace: &str, draft: &Draft) -> Result<Vec<Value>, HandlerError> {
        if let Some((name, id)) = self.missing_end(&draft.ends()).await? {
            return Err(invalid(
                name,
                format!("no row '{id}' in database '{}'", self.client.database()),
            ));
        }
        self.evidence(workspace, draft.evidence()).await
    }

    /// The copies of a draft's evidence entries, in the draft's order, from live entries.
    async fn evidence(&self, workspace: &str, ids: &[String]) -> Result<Vec<Value>, HandlerError> {
        copy_evidence(workspace, ids, self.live_entries(workspace, ids).await?)
    }

    /// The rows of `ids` that are live, in no order.
    pub(super) async fn live_entries(
        &self,
        workspace: &str,
        ids: &[String],
    ) -> Result<Vec<Value>, HandlerError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.aql(
            "FOR e IN @@entries \
             FILTER e._key IN @ids AND e.workspace == @workspace AND e.removed == false \
             RETURN UNSET(e, \"_id\", \"_rev\")",
            json!({"@entries": ENTRIES, "ids": ids, "workspace": workspace}),
        )
        .await
    }

    /// The first of `ends` whose row this database does not hold.
    ///
    /// One statement for each collection, because a transaction reads only the
    /// collections it declared and `DOCUMENT()` finds its collection at run time.
    pub(super) async fn missing_end(
        &self,
        ends: &[(String, String)],
    ) -> Result<Option<(String, String)>, HandlerError> {
        let mut wanted: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (_, id) in ends {
            // `check` has passed the shape. An id without it stays unheld.
            if let Some((collection, key)) = id.split_once('/') {
                wanted.entry(collection).or_default().insert(key);
            }
        }
        let mut held = BTreeSet::new();
        for (collection, keys) in wanted {
            let rows = self
                .aql(
                    "FOR r IN @@collection FILTER r._key IN @keys RETURN r._id",
                    json!({"@collection": collection, "keys": keys}),
                )
                .await?;
            held.extend(rows.iter().filter_map(Value::as_str).map(str::to_owned));
        }
        Ok(ends.iter().find(|(_, id)| !held.contains(id)).cloned())
    }
}

impl Proposal {
    /// What a receipt adds for it.
    fn receipt(&self) -> Value {
        json!({"proposal": self.key, "revision": self.revision, "kind": self.kind})
    }
}

/// The live entries `rows`, copied in the order of `ids`.
fn copy_evidence(
    workspace: &str,
    ids: &[String],
    mut rows: Vec<Value>,
) -> Result<Vec<Value>, HandlerError> {
    let mut copies = Vec::with_capacity(ids.len());
    for (i, id) in ids.iter().enumerate() {
        let at = rows
            .iter()
            .position(|row| row["_key"] == id.as_str())
            .ok_or_else(|| {
                invalid(
                    format!("draft.evidence[{i}]"),
                    format!("no live entry '{id}' in workspace '{workspace}'"),
                )
            })?;
        copies.push(copy_entry(id, rows.swap_remove(at)));
    }
    let n = serde_json::to_vec(&copies).map_err(json_error)?.len();
    if n > MAX_EVIDENCE_BYTES {
        return Err(invalid(
            "draft.evidence",
            format!(
                "the evidence holds {n} bytes, and a proposal holds at most {MAX_EVIDENCE_BYTES}"
            ),
        ));
    }
    Ok(copies)
}

/// What a proposal keeps of an entry: every field but the entry's own
/// bookkeeping. So a later kind of entry is copied whole with no change here,
/// and a pin that was marked seen does not count as changed (g8).
pub(super) fn copy_entry(id: &str, row: Value) -> Value {
    let mut copy = match row {
        Value::Object(fields) => fields,
        _ => Map::new(),
    };
    for field in [
        "_key",
        "format",
        "workspace",
        "seq",
        "revision",
        "removed",
        "removed_by",
        "removed_at",
        "changed_by",
        "changed_at",
        "seen",
    ] {
        copy.remove(field);
    }
    copy.insert("entry".into(), json!(id));
    Value::Object(copy)
}

// ---------------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------------

/// The proposals of one status, oldest first.
pub(super) async fn list(
    pool: &ArangoPool,
    status: ProposalStatus,
    workspace: Option<&str>,
    after: Option<&str>,
    limit: u32,
) -> Result<Value, HandlerError> {
    let mut bind = json!({"@proposals": PROPOSALS, "status": status, "limit": limit + 1});
    let scope = match workspace {
        Some(id) => {
            // An empty page for a mistyped id would read as "nothing pending".
            let held = held_workspace(pool, id).await?;
            // A delete erases them in batches, so a page would show some. The
            // one `after` names can be gone, so it is not looked up (g8).
            if held.deleting.is_some() {
                return Ok(json!({
                    "database": pool.database(), "proposals": [], "more": null,
                }));
            }
            bind["workspace"] = json!(id);
            bind["@workspaces"] = json!(WORKSPACES);
            // A delete can begin after that look.
            "FILTER p.workspace == @workspace \
             FOR w IN @@workspaces FILTER w._key == @workspace AND w.deleting == null "
        }
        // None of a discarded workspace's proposals can be decided. One that is
        // being deleted is discarded too.
        None => {
            bind["@workspaces"] = json!(WORKSPACES);
            "FOR w IN @@workspaces FILTER w._key == p.workspace AND w.discarded == false "
        }
    };
    let past = match after {
        Some(id) => {
            bind["at"] = json!(proposed_at(pool, id).await?);
            bind["after"] = json!(id);
            // Two workspaces can propose in one microsecond, so the time alone
            // does not say where a page ended.
            "FILTER p.proposed_at > @at OR (p.proposed_at == @at AND p._key > @after) "
        }
        None => "",
    };
    let statement = format!(
        "FOR p IN @@proposals FILTER p.status == @status {scope}{past}\
         SORT p.proposed_at ASC, p._key ASC LIMIT @limit RETURN p._key"
    );
    for _ in 0..PAGE_LOOKS {
        // The rows are read after their keys, so one that is revised or decided
        // in between is returned as it then is.
        let keys = fetch_or_empty(pool, &statement, bind.clone(), limit as usize + 1).await?;
        let reply = json!({"database": pool.database()});
        if let Some(reply) = read_page(pool, &PROPOSAL_ROWS, &keys, limit, reply).await? {
            return Ok(reply);
        }
    }
    Err(rows_missing("proposals"))
}

/// When a proposal was made, which never changes. So a page can start after one
/// that has been decided since.
async fn proposed_at(pool: &ArangoPool, id: &str) -> Result<String, HandlerError> {
    let rows = fetch_or_empty(
        pool,
        "FOR p IN @@proposals FILTER p._key == @after LIMIT 1 \
         RETURN {proposed_at: p.proposed_at}",
        json!({"@proposals": PROPOSALS, "after": id}),
        1,
    )
    .await?;
    let row = rows.first().ok_or_else(|| {
        invalid(
            "after",
            format!("no proposal '{id}' in database '{}'", pool.database()),
        )
    })?;
    text(row, "proposed_at").map(str::to_owned)
}

/// Put `proposals` and `proposals_partial` into the first page of a `state`:
/// the proposals of `keys` without their drafts. `false` means a row was gone,
/// and the caller looks again.
///
/// `keys` holds one more than `STATE_PROPOSALS` when there are more. Reading
/// 100 whole rows takes ArangoDB about 20 MiB of its 64. What comes back of one
/// is a label and two ids beside the stamps, a few KiB at its widest.
pub(super) async fn put_heads(
    pool: &ArangoPool,
    keys: &[Value],
    reply: &mut Value,
) -> Result<bool, HandlerError> {
    let wanted = &keys[..keys.len().min(STATE_PROPOSALS)];
    let rows = if wanted.is_empty() {
        Vec::new()
    } else {
        // `KEEP` passes over a field the draft does not hold, so the statement
        // need not know the kind.
        fetch_or_empty(
            pool,
            "FOR p IN @@proposals FILTER p._key IN @keys \
             RETURN MERGE( \
                 KEEP(p.draft, \"graph\", \"label\", \"from\", \"to\", \"relation\"), \
                 {id: p._key, kind: p.kind, revision: p.revision, status: p.status, \
                  proposed_by: p.proposed_by, proposed_at: p.proposed_at, \
                  revised_by: p.revised_by})",
            json!({"@proposals": PROPOSALS, "keys": wanted}),
            STATE_PROPOSALS,
        )
        .await?
    };
    let Some(rows) = in_order(rows, "id", wanted) else {
        return Ok(false);
    };
    reply["proposals"] = json!([]);
    reply["proposals_partial"] = json!(false);
    let mut page = Page::new(reply)?;
    for row in rows {
        if !page.push(row)? {
            break;
        }
    }
    reply["proposals_partial"] = json!(page.rows.len() < keys.len());
    reply["proposals"] = Value::Array(page.rows);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::super::mocks::*;
    use super::super::store::decide;
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::ArangoError;

    fn node() -> Value {
        json!({"kind": "node", "label": "Claim"})
    }

    fn propose(draft: Value) -> Value {
        json!({"op": "propose", "workspace": WS, "draft": draft})
    }

    fn revise(revision: u64, draft: Value) -> Value {
        json!({
            "op": "revise", "proposal": format!("{WS}-p1"), "revision": revision, "draft": draft,
        })
    }

    /// s37: no name a caller gives a proposal or a decision comes into a request
    /// path, and one that would leave a path is refused before anything is sent.
    /// The pool reaches no server, so a request that was sent fails as
    /// `EndpointUnavailable` and cannot pass for a refusal.
    #[tokio::test]
    async fn a_name_that_would_leave_a_path_is_refused_before_sending() {
        let (_dir, pool) = crate::db::segment::harness::unreachable_pool();
        let of_proposal = |op: &str, id: &str| json!({"op": op, "proposal": id, "revision": 1});
        let edge = |from: &str| {
            propose(json!({
                "kind": "edge", "from": from, "to": "documents/b", "relation": "cites",
            }))
        };
        let with = |field: &str, value: Value| {
            let mut draft = node();
            draft[field] = value;
            propose(draft)
        };
        let link = |to: &str| with("links", json!([{"to": to, "relation": "cites"}]));

        let mut writes = Vec::new();
        let mut decisions = Vec::new();
        let mut reads = Vec::new();
        for bad in ["../../_api/version", "..", "a\nb", ""] {
            writes.extend([
                json!({"op": "propose", "workspace": bad, "draft": node()}),
                json!({"op": "revise", "proposal": bad, "revision": 1, "draft": node()}),
                with("graph", json!(bad)),
                with("evidence", json!([bad])),
            ]);
            decisions.extend(["commit", "decline", "retract"].map(|op| of_proposal(op, bad)));
            decisions.push(json!({"op": "delete", "workspace": bad}));
            reads.extend([
                json!({"op": "proposals", "workspace": bad}),
                json!({"op": "proposals", "after": bad}),
            ]);
        }
        for bad in [
            "../k",
            "documents/../../_api/version",
            "documents/a\nb",
            "documents/",
        ] {
            writes.extend([edge(bad), link(bad)]);
        }
        #[track_caller]
        fn not_sent(result: Result<Value, HandlerError>, operation: &Value) {
            assert!(
                matches!(result, Err(HandlerError::InvalidParameter { .. })),
                "{operation}: {result:?}"
            );
        }
        for operation in writes {
            not_sent(send(&pool, operation.clone()).await, &operation);
        }
        for operation in decisions {
            let request = decision("d1", operation.clone());
            not_sent(decide(&pool, request).await, &operation);
        }
        for operation in reads {
            not_sent(ask(&pool, operation.clone()).await, &operation);
        }

        // Control: legal names are sent.
        #[track_caller]
        fn sent(result: Result<Value, HandlerError>) {
            match result {
                Err(HandlerError::Query {
                    source: ArangoError::EndpointUnavailable { .. },
                    ..
                }) => {}
                other => panic!("expected the request to be sent, got {other:?}"),
            }
        }
        let id = format!("{WS}-p1");
        sent(send(&pool, edge("documents/a")).await);
        sent(send(&pool, revise(1, node())).await);
        for op in ["commit", "decline", "retract"] {
            sent(decide(&pool, decision("d1", of_proposal(op, &id))).await);
        }
        let delete = json!({"op": "delete", "workspace": WS});
        sent(decide(&pool, decision("d1", delete)).await);
        sent(ask(&pool, json!({"op": "proposals", "after": id})).await);
    }

    #[test]
    fn an_evidence_copy_leaves_out_the_entrys_bookkeeping() {
        let id = format!("{WS}-2");
        let row = json!({
            "_key": id, "format": 1, "workspace": WS, "seq": 2, "added_by": caller(),
            "label": "m", "added_at": "t1", "revision": 4, "removed": false, "removed_by": null,
            "removed_at": null, "changed_by": caller(), "changed_at": "t2", "kind": "pin",
            "target": "documents/p", "note": "see 4", "seen": true,
            // A field of a kind that is not built yet.
            "anchor": {"page": 3},
        });
        assert_eq!(
            copy_evidence(WS, std::slice::from_ref(&id), vec![row]).unwrap(),
            [json!({
                "entry": id, "kind": "pin", "target": "documents/p", "note": "see 4",
                "added_by": caller(), "label": "m", "added_at": "t1", "anchor": {"page": 3},
            })]
        );
    }

    #[test]
    fn evidence_keeps_the_drafts_order_and_names_a_missing_entry() {
        let id = |n: usize| format!("{WS}-{n}");
        let row = |n: usize| json!({"_key": id(n), "kind": "note", "text": n.to_string()});
        let copies = copy_evidence(WS, &[id(3), id(1)], vec![row(1), row(3)]).unwrap();
        assert_eq!(
            (&copies[0]["entry"], &copies[1]["entry"]),
            (&json!(id(3)), &json!(id(1)))
        );
        refused(
            copy_evidence(WS, &[id(1), id(2)], vec![row(1)]).map(Value::from),
            "draft.evidence[1]",
            &format!("no live entry '{WS}-2' in workspace '{WS}'"),
        );
    }

    #[test]
    fn evidence_is_at_most_128_kib_as_json() {
        let ids = [format!("{WS}-1"), format!("{WS}-2")];
        let copy = |bytes: usize| {
            let row = |id: &str, n| json!({"_key": id, "kind": "note", "text": "x".repeat(n)});
            copy_evidence(WS, &ids, vec![row(&ids[0], bytes), row(&ids[1], 0)])
        };
        let empty = serde_json::to_vec(&copy(0).unwrap()).unwrap().len();
        copy(131_072 - empty).unwrap();
        refused(
            copy(131_073 - empty).map(Value::from),
            "draft.evidence",
            "the evidence holds 131073 bytes, and a proposal holds at most 131072",
        );
    }

    fn no_room() -> String {
        format!("workspace '{WS}' holds 500 pending proposals and one workspace holds at most 500")
    }

    /// A propose that passed the looks before its transaction, whose workspace
    /// is then `row` and whose further statements get `answers`. Returns the
    /// result and the requests of the transaction.
    async fn propose_inside(
        draft: Value,
        row: Value,
        answers: Vec<Reply>,
    ) -> (Result<Value, HandlerError>, Vec<String>) {
        let mut replies = vec![
            not_found(1202),
            cursor(json!([workspace_row(json!({"pending_proposals": 499}))])),
            graphs(),
            graphs(),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
        ];
        replies.extend(answers);
        replies.push(ended("aborted"));
        let mut mock = Mock::new(replies).await;
        let result = send(&mock.pool, propose(draft)).await;
        (result, seen(&mut mock).split_off(4))
    }

    #[tokio::test]
    async fn the_transaction_judges_the_limit_again() {
        // Another call took the last place after the look.
        let row = workspace_row(json!({"pending_proposals": 500}));
        let (result, sent) = propose_inside(node(), row, vec![]).await;
        conflict(result, &no_room());
        assert_eq!(
            sent,
            [
                "POST transaction/begin",
                "POST cursor",
                "POST cursor",
                "DELETE transaction/123",
            ]
        );
    }

    #[tokio::test]
    async fn an_end_that_is_not_held_is_named_by_its_field() {
        let link = |to: &str| json!({"to": to, "relation": "cites"});
        let mut linked = node();
        linked["links"] = json!([
            link("documents/a"),
            link("documents/none"),
            link("documents/none-2"),
        ]);
        let edge = json!({
            "kind": "edge", "from": "documents/none", "to": "documents/a", "relation": "cites",
        });
        for (draft, name) in [(linked, "draft.links[1].to"), (edge, "draft.from")] {
            let held = vec![cursor(json!(["documents/a"]))];
            let (result, sent) = propose_inside(draft, workspace_row(json!({})), held).await;
            refused(
                result,
                name,
                "no row 'documents/none' in database 'fixture'",
            );
            assert_eq!(sent.len(), 5, "{sent:?}");
            assert_eq!(sent[4], "DELETE transaction/123");
        }
    }

    /// Nothing is made for a call that is refused: the graph is not even asked
    /// for.
    #[tokio::test]
    async fn a_refused_call_does_not_reach_the_graph() {
        let id = format!("{WS}-p1");
        let head =
            |status: &str, revision: u64| cursor(json!([{"status": status, "revision": revision}]));
        let live = || cursor(json!([workspace_row(json!({}))]));
        let discarded = || cursor(json!([workspace_row(json!({"discarded": true}))]));
        let closed =
            format!("workspace '{WS}' is discarded and takes no write until it is restored");
        // No workspace collection at all, then one without the row.
        for gone in [|| not_found(1203), || cursor(json!([]))] {
            let mut mock = Mock::new(vec![not_found(1202), gone()]).await;
            absent(send(&mock.pool, propose(node())).await, WORKSPACES, WS);
            assert_eq!(seen(&mut mock), [REPLAY, "POST cursor"]);

            let mut mock = Mock::new(vec![not_found(1202), gone()]).await;
            absent(send(&mock.pool, revise(1, node())).await, PROPOSALS, &id);
            assert_eq!(seen(&mut mock), [REPLAY, "POST cursor"]);
        }
        let full = cursor(json!([workspace_row(json!({"pending_proposals": 500}))]));
        for (row, message) in [(discarded(), closed.as_str()), (full, &no_room())] {
            let mut mock = Mock::new(vec![not_found(1202), row]).await;
            conflict(send(&mock.pool, propose(node())).await, message);
            assert_eq!(seen(&mut mock), [REPLAY, "POST cursor"]);
        }

        for (replies, message) in [
            ([head("pending", 1), discarded()], closed.clone()),
            (
                // The status answers before the revision, which is stale too.
                [head("committed", 2), live()],
                format!("proposal '{id}' is committed, and revise takes a pending proposal"),
            ),
            (
                [head("pending", 3), live()],
                format!("proposal '{id}' is at revision 3, not 1"),
            ),
        ] {
            let [first, second] = replies;
            let mut mock = Mock::new(vec![not_found(1202), first, second]).await;
            conflict(send(&mock.pool, revise(1, node())).await, &message);
            assert_eq!(seen(&mut mock), [REPLAY, "POST cursor", "POST cursor"]);
        }
    }

    #[tokio::test]
    async fn a_graph_that_is_not_authored_is_refused_by_its_path() {
        let mut mock = Mock::new(vec![
            not_found(1202),
            cursor(json!([workspace_row(json!({}))])),
            graphs(),
        ])
        .await;
        let mut draft = node();
        draft["graph"] = json!("nosuch");
        refused(
            send(&mock.pool, propose(draft)).await,
            "draft.graph",
            "'nosuch' is not an authored KG created by kg.create",
        );
        assert_eq!(seen(&mut mock), [REPLAY, "POST cursor", "GET gharial"]);
    }

    /// The lookups outside the transaction hold their bound: a reply past it is
    /// refused and not held.
    #[tokio::test]
    async fn the_lookups_before_the_transaction_are_bounded() {
        let wide = "x".repeat(4 * 1024 * 1024);
        for replies in [
            vec![Reply::page(json!({"request_hash": wide}))],
            vec![not_found(1202), cursor(json!([{"name": wide}]))],
            vec![
                not_found(1202),
                cursor(json!([workspace_row(json!({}))])),
                graphs(),
                Reply::page(json!({"graphs": [], "x": wide})),
            ],
        ] {
            let mock = Mock::new(replies).await;
            let error = send(&mock.pool, propose(node())).await.unwrap_err();
            // The graph listing names its own context, so the cause is looked at.
            assert!(
                matches!(
                    &error,
                    HandlerError::Query { source, .. }
                        if source.to_string().contains("response body rejected")
                ),
                "{error:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_propose_writes_its_row_and_its_event_in_one_transaction() {
        let entry = json!({
            "_key": format!("{WS}-3"), "kind": "note", "text": "t", "on": null, "revision": 1,
        });
        let mut mock = Mock::new(vec![
            not_found(1202),
            cursor(json!([workspace_row(json!({}))])),
            graphs(),
            graphs(),
            begun(),
            cursor(json!([])),
            cursor(json!([workspace_row(json!({}))])),
            cursor(json!(["documents/a"])),
            cursor(json!([entry])),
            Reply::page(json!([{"_key": format!("{WS}-p2")}])),
            cursor(json!([])),
            // The event's key is not known here, so its row is refused below.
            Reply::page(json!([{"error": true, "errorNum": 1210}])),
            ended("aborted"),
        ])
        .await;
        let mut draft = node();
        draft["links"] = json!([{"to": "documents/a", "relation": "cites"}]);
        draft["evidence"] = json!([format!("{WS}-3")]);
        let error = send(&mock.pool, propose(draft)).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("hades_ws_events did not store every row"),
            "{error}"
        );

        while mock.events.try_recv().unwrap().0 != "GET gharial" {}
        mock.event("GET gharial").await;
        let begin = mock.event("POST transaction/begin").await;
        assert_eq!(
            begin["collections"],
            json!({
                "exclusive": [WORKSPACES, ENTRIES, EVENTS, PROPOSALS],
                "read": ["notes_nodes", "documents", "codebase_files"],
                "allowImplicit": false,
            })
        );
        for _ in ["event", "workspace"] {
            mock.event("POST cursor").await;
        }
        let ends = mock.event("POST cursor").await;
        assert_eq!(
            ends["bindVars"],
            json!({"@collection": "documents", "keys": ["a"]})
        );
        mock.event("POST cursor").await;
        let rows = mock.event(&format!("POST document/{PROPOSALS}")).await;
        let row = &rows[0];
        assert_eq!(row["_key"], format!("{WS}-p2"));
        assert_eq!(
            row["evidence"],
            json!([{"entry": format!("{WS}-3"), "kind": "note", "text": "t", "on": null}])
        );
        assert_eq!(
            (&row["status"], &row["revision"], &row["seq"], &row["kind"]),
            (&json!("pending"), &json!(1), &json!(2), &json!("node"))
        );
        assert_eq!(row["proposed_by"], json!(caller()));
        let workspace = mock.event("POST cursor").await["bindVars"]["row"].clone();
        assert_eq!(
            (&workspace["proposal_seq"], &workspace["pending_proposals"]),
            (&json!(2), &json!(2))
        );
        let events = mock.event(&format!("POST document/{EVENTS}")).await;
        assert_eq!(
            events[0]["receipt"],
            json!({
                "workspace": WS, "sequence": 6, "changed": true,
                "proposal": format!("{WS}-p2"), "revision": 1, "kind": "node",
            })
        );
        mock.event("DELETE transaction/123").await;
    }

    /// A proposal holds each credential that revised it once, and no more than
    /// `MAX_REVISERS` of them.
    #[test]
    fn a_reviser_is_recorded_once_and_the_list_is_bounded() {
        let mut held = proposal_row(stored(node()), json!([]));
        held["revisers"] = json!([caller()]);
        let mut held: Proposal = serde_json::from_value(held).unwrap();
        held.note_reviser(&caller()).unwrap();
        assert_eq!(held.revisers, [caller()]);
        for n in 1..MAX_REVISERS {
            let mut other = caller();
            other.name = format!("agent-{n}");
            held.note_reviser(&other).unwrap();
        }
        let mut late = caller();
        late.name = "late".into();
        let refused = held.note_reviser(&late).unwrap_err().to_string();
        assert!(refused.contains("takes no further reviser"), "{refused}");
        assert_eq!(held.revisers.len(), MAX_REVISERS);
        held.note_reviser(&caller()).unwrap();
    }

    #[tokio::test]
    async fn an_equal_revise_writes_nothing() {
        let held = cursor(json!([proposal_row(stored(node()), json!([]))]));
        // The fixture has no reply for a write, so one would fail the call.
        let mut mock = Mock::new(vec![
            not_found(1202),
            cursor(json!([{"status": "pending", "revision": 1}])),
            cursor(json!([workspace_row(json!({}))])),
            graphs(),
            graphs(),
            begun(),
            cursor(json!([])),
            held,
            cursor(json!([workspace_row(json!({}))])),
            ended("committed"),
        ])
        .await;
        assert_eq!(
            send(&mock.pool, revise(1, node())).await.unwrap(),
            json!({
                "workspace": WS, "sequence": 5, "changed": false,
                "proposal": format!("{WS}-p1"), "revision": 1, "kind": "node",
            })
        );
        assert_eq!(
            seen(&mut mock).last().map(String::as_str),
            Some("PUT transaction/123")
        );
    }

    fn ids(n: usize) -> Vec<String> {
        (1..=n).map(|seq| format!("{WS}-p{seq}")).collect()
    }

    fn rows(ids: &[String], text: &str) -> Value {
        // Not in the order asked for: ArangoDB promises none.
        ids.iter()
            .rev()
            .map(|id| json!({"_key": id, "text": text}))
            .collect()
    }

    #[tokio::test]
    async fn proposals_are_found_by_key_and_read_in_fours() {
        let ids = ids(6);
        let mut mock = Mock::new(vec![
            cursor(json!([{"proposed_at": "t9"}])),
            cursor(json!(ids)),
            cursor(rows(&ids[..4], "t")),
            cursor(rows(&ids[4..5], "t")),
        ])
        .await;
        let after = format!("{WS}-p9");
        let reply = ask(
            &mock.pool,
            json!({"op": "proposals", "after": after, "limit": 5}),
        )
        .await
        .unwrap();
        let expected: Vec<Value> = ids[..5]
            .iter()
            .map(|id| json!({"id": id, "text": "t"}))
            .collect();
        assert_eq!(
            reply,
            json!({"proposals": expected, "more": ids[4], "database": "fixture"})
        );

        mock.event("POST cursor").await;
        let scan = mock.event("POST cursor").await;
        assert_eq!(
            scan["query"],
            "FOR p IN @@proposals FILTER p.status == @status \
             FOR w IN @@workspaces FILTER w._key == p.workspace AND w.discarded == false \
             FILTER p.proposed_at > @at OR (p.proposed_at == @at AND p._key > @after) \
             SORT p.proposed_at ASC, p._key ASC LIMIT @limit RETURN p._key"
        );
        assert_eq!(
            scan["bindVars"],
            json!({
                "@proposals": PROPOSALS, "@workspaces": WORKSPACES, "status": "pending",
                "at": "t9", "after": after, "limit": 6,
            })
        );
        for batch in [&ids[..4], &ids[4..5]] {
            assert_eq!(
                mock.event("POST cursor").await["bindVars"],
                json!({"@collection": PROPOSALS, "keys": batch})
            );
        }
    }

    /// ArangoDB refuses a bind variable that its statement does not use, so
    /// each form of the statement carries its own.
    #[tokio::test]
    async fn a_named_workspace_is_read_discarded_or_not() {
        let mut mock = Mock::new(vec![
            cursor(json!([workspace_row(json!({"discarded": true}))])),
            cursor(json!([])),
        ])
        .await;
        let reply = ask(
            &mock.pool,
            json!({"op": "proposals", "workspace": WS, "status": "declined"}),
        )
        .await
        .unwrap();
        assert_eq!(
            reply,
            json!({"proposals": [], "more": null, "database": "fixture"})
        );
        mock.event("POST cursor").await;
        let scan = mock.event("POST cursor").await;
        assert_eq!(
            scan["query"],
            "FOR p IN @@proposals FILTER p.status == @status FILTER p.workspace == @workspace \
             FOR w IN @@workspaces FILTER w._key == @workspace AND w.deleting == null \
             SORT p.proposed_at ASC, p._key ASC LIMIT @limit RETURN p._key"
        );
        assert_eq!(
            scan["bindVars"],
            json!({
                "@proposals": PROPOSALS, "@workspaces": WORKSPACES, "status": "declined",
                "workspace": WS, "limit": 101,
            })
        );
    }

    /// A batch of the delete can have erased the proposal a page ended with, so
    /// `after` is not looked up. One reply: any further request would fail.
    #[tokio::test]
    async fn a_page_of_a_workspace_being_deleted_is_empty_whatever_it_follows() {
        let deleting = json!({
            "event": "k", "entries_erased": 0, "proposals_erased": 1, "events_erased": 0,
        });
        let row = workspace_row(json!({"discarded": true, "deleting": deleting}));
        for after in [None, Some(format!("{WS}-p1"))] {
            let mut mock = Mock::new(vec![cursor(json!([row]))]).await;
            let operation = json!({"op": "proposals", "workspace": WS, "after": after});
            assert_eq!(
                ask(&mock.pool, operation).await.unwrap(),
                json!({"proposals": [], "more": null, "database": "fixture"})
            );
            assert_eq!(seen(&mut mock), ["POST cursor"]);
        }
    }

    /// An empty page would read as "nothing pending". The workspace is asked
    /// for before `after`, which is not held either.
    #[tokio::test]
    async fn a_named_workspace_that_is_not_held_is_missing() {
        for gone in [cursor(json!([])), not_found(1203)] {
            let mock = Mock::new(vec![gone]).await;
            let after = format!("{WS}-p1");
            let operation = json!({"op": "proposals", "workspace": WS, "after": after});
            absent(ask(&mock.pool, operation).await, WORKSPACES, WS);
        }
    }

    #[tokio::test]
    async fn a_page_cannot_start_after_a_proposal_that_is_not_held() {
        let after = format!("{WS}-p9");
        for reply in [cursor(json!([])), not_found(1203)] {
            let mock = Mock::new(vec![reply]).await;
            refused(
                ask(&mock.pool, json!({"op": "proposals", "after": after})).await,
                "after",
                &format!("no proposal '{after}' in database 'fixture'"),
            );
        }
    }

    #[tokio::test]
    async fn a_state_lists_the_heads_in_order_and_says_when_there_are_more() {
        let ids = ids(101);
        let head = |id: &String| json!({"id": id, "kind": "node", "label": "Claim"});
        for (held, partial) in [(100, false), (101, true)] {
            let heads: Vec<Value> = ids[..100].iter().rev().map(head).collect();
            let mut mock = Mock::new(vec![
                cursor(json!([{
                    "workspace": workspace_row(json!({})), "keys": [], "pending": ids[..held],
                }])),
                cursor(json!(heads)),
            ])
            .await;
            let reply = ask(&mock.pool, json!({"op": "state", "workspace": WS}))
                .await
                .unwrap();
            let expected: Vec<Value> = ids[..100].iter().map(head).collect();
            assert_eq!(reply["proposals"], json!(expected));
            assert_eq!(reply["proposals_partial"], partial);
            let scan = mock.event("POST cursor").await;
            assert_eq!(scan["bindVars"]["first"], true);
            assert_eq!(scan["bindVars"]["heads"], 101);
            assert_eq!(
                mock.event("POST cursor").await["bindVars"],
                json!({"@proposals": PROPOSALS, "keys": ids[..100]})
            );
        }
    }

    #[tokio::test]
    async fn the_heads_count_toward_the_page() {
        // 90 heads of 6 KiB leave room for about 40 entries of 12,000 bytes.
        let pending = ids(90);
        let heads: Vec<Value> = pending
            .iter()
            .map(|id| json!({"id": id, "label": "x".repeat(6 * 1024)}))
            .collect();
        let entries: Vec<String> = (1..=100).map(|seq| format!("{WS}-{seq}")).collect();
        let batch = |keys: &[String]| -> Value {
            keys.iter()
                .enumerate()
                .map(|(i, id)| json!({"_key": id, "seq": i + 1, "text": "x".repeat(12_000)}))
                .collect()
        };
        let mock = Mock::new(vec![
            cursor(json!([{
                "workspace": workspace_row(json!({})), "keys": entries, "pending": pending,
            }])),
            cursor(json!(heads)),
            cursor(batch(&entries[..40])),
            cursor(batch(&entries[40..80])),
        ])
        .await;
        let reply = ask(&mock.pool, json!({"op": "state", "workspace": WS}))
            .await
            .unwrap();
        assert_eq!(reply["proposals"].as_array().unwrap().len(), 90);
        let held = reply["entries"].as_array().unwrap().len();
        assert!((30..45).contains(&held), "{held}");
        assert!(serde_json::to_vec(&reply).unwrap().len() <= MAX_REPLY_BYTES);
    }

    #[tokio::test]
    async fn a_later_page_of_a_state_has_no_proposals() {
        let mut mock = Mock::new(vec![cursor(json!([{
            "workspace": workspace_row(json!({})), "keys": [], "pending": [],
        }]))])
        .await;
        let reply = ask(
            &mock.pool,
            json!({"op": "state", "workspace": WS, "after": 4}),
        )
        .await
        .unwrap();
        assert!(reply.get("proposals").is_none());
        assert!(reply.get("proposals_partial").is_none());
        let scan = mock.event("POST cursor").await;
        assert_eq!(scan["bindVars"]["first"], false);
    }
}

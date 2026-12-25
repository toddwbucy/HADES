//! Decisions on a proposal, and the graph rows they write (g8).
//!
//! This is the one place where a proposal reaches a graph. A commit writes what
//! `graph_rows` builds and nothing else. A draft chooses which authored graph
//! that is, and never a key, a stamp or an author.

use serde_json::{Value, json};

use super::draft::{Draft, DraftStatement, EdgeDraft, NodeDraft};
use super::model::*;
use super::proposals::{Proposal, check_pending, copy_entry};
use super::store::{Prepared, Tx, db_error, fetch_or_empty, json_error, missing, number};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::{HandlerError, kg_edge_row, kg_names, kg_node_row};

// ---------------------------------------------------------------------------
// The rows
// ---------------------------------------------------------------------------

/// The rows one commit writes, each a full document with its `_key`.
#[derive(Debug)]
pub(super) struct GraphRows {
    pub nodes: Vec<Value>,
    pub edges: Vec<Value>,
}

/// What a commit of `proposal` writes. Reads no database.
pub(super) fn graph_rows(
    proposal: &Proposal,
    committed_by: &Caller,
    at: &str,
) -> Result<GraphRows, HandlerError> {
    let stamp = json!({
        "basis": "authored",
        "source": "workspace",
        "workspace": proposal.workspace,
        "proposal": proposal.key,
        "revision": proposal.revision,
        "proposed_by": proposal.proposed_by,
        "revised_by": proposal.revised_by,
        "committed_by": committed_by,
        "committed_at": at,
    });
    proposal.draft.rows(proposal, committed_by, &stamp)
}

impl Draft {
    /// One arm for each kind of draft.
    fn rows(
        &self,
        proposal: &Proposal,
        committed_by: &Caller,
        stamp: &Value,
    ) -> Result<GraphRows, HandlerError> {
        match self {
            Self::Node(node) => node.rows(proposal, committed_by, stamp),
            Self::Edge(edge) => edge.rows(proposal, stamp),
        }
    }

    /// The collections this kind's commit writes and reads. Outside the
    /// transaction. Both kinds write rows of one authored graph. A graph that
    /// was dropped is refused and not made again: the person read a proposal
    /// for the graph that was there.
    pub(super) async fn prepare_commit(&self, pool: &ArangoPool) -> Result<Prepared, HandlerError> {
        let (nodes, edges) = self.layout(pool).await?;
        Ok(Prepared {
            writes: vec![nodes, edges],
            reads: vec!["documents".into(), "codebase_files".into()],
        })
    }
}

impl NodeDraft {
    fn rows(
        &self,
        proposal: &Proposal,
        committed_by: &Caller,
        stamp: &Value,
    ) -> Result<GraphRows, HandlerError> {
        let key = &proposal.key;
        // Each statement names its own source, because a later tool can put
        // statements of several proposals on one node (g8).
        let statements = |list: &[DraftStatement]| -> Vec<Value> {
            list.iter()
                .map(|statement| {
                    json!({
                        "text": statement.text,
                        "entry": statement.entry,
                        "proposal": key,
                        "proposed_by": proposal.proposed_by,
                        "committed_by": committed_by,
                    })
                })
                .collect()
        };
        let data = json!({
            "label": self.label.trim(),
            "text": self.text,
            "is": statements(&self.is),
            "is_not": statements(&self.is_not),
            "evidence": proposal.evidence,
            "inferred": self.inferred,
            "rationale": self.rationale,
        });
        let (nodes, _) = kg_names(&self.graph)?;
        let from = format!("{nodes}/{key}");
        let edges = self
            .links
            .iter()
            .enumerate()
            .map(|(i, link)| {
                let why = (self.inferred, self.rationale.as_deref());
                let data = edge_data(&link.relation, &link.text, proposal, why);
                let key = format!("{key}-l{}", i + 1);
                kg_edge_row(&key, &from, &link.to, &data, stamp.clone())
            })
            .collect::<Result<_, _>>()?;
        Ok(GraphRows {
            nodes: vec![kg_node_row(key, &data, stamp.clone())?],
            edges,
        })
    }
}

impl EdgeDraft {
    fn rows(&self, proposal: &Proposal, stamp: &Value) -> Result<GraphRows, HandlerError> {
        let why = (self.inferred, self.rationale.as_deref());
        let data = edge_data(&self.relation, &self.text, proposal, why);
        let edge = kg_edge_row(&proposal.key, &self.from, &self.to, &data, stamp.clone())?;
        Ok(GraphRows {
            nodes: Vec::new(),
            edges: vec![edge],
        })
    }
}

/// The fields of every edge a commit writes, a note's link or an edge of its
/// own. `why` is the draft's `inferred` and `rationale`.
fn edge_data(
    relation: &str,
    text: &str,
    proposal: &Proposal,
    (inferred, rationale): (bool, Option<&str>),
) -> Value {
    json!({
        "relation": relation,
        "text": text,
        "evidence": proposal.evidence,
        "inferred": inferred,
        "rationale": rationale,
    })
}

// ---------------------------------------------------------------------------
// Commit
// ---------------------------------------------------------------------------

/// Look at the proposal a commit names, and learn which collections its
/// transaction declares.
///
/// A proposal that is not pending needs none: the transaction only answers for
/// it, and a decided proposal is never pending again. A revision never changes
/// under its number, so the draft read here is the draft the transaction reads.
pub(super) async fn look_for_commit(
    pool: &ArangoPool,
    id: &str,
    revision: u64,
    operation: &str,
) -> Result<Prepared, HandlerError> {
    let rows = fetch_or_empty(
        pool,
        "FOR p IN @@proposals FILTER p._key == @proposal LIMIT 1 \
         RETURN {status: p.status, revision: p.revision, draft: p.draft}",
        json!({"@proposals": PROPOSALS, "proposal": id}),
        1,
    )
    .await?;
    let mut row = rows
        .into_iter()
        .next()
        .ok_or_else(|| missing(PROPOSALS, id))?;
    let status = serde_json::from_value(row["status"].take()).map_err(json_error)?;
    if status != ProposalStatus::Pending {
        return Ok(Prepared::default());
    }
    check_pending(id, status, number(&row, "revision")?, revision, operation)?;
    let draft: Draft = serde_json::from_value(row["draft"].take()).map_err(json_error)?;
    draft.prepare_commit(pool).await
}

impl Tx {
    /// Write a pending proposal to its graph. All of its reads that can refuse
    /// come before the first write.
    pub(super) async fn commit(&self, id: &str, revision: u64) -> Result<Value, HandlerError> {
        let mut proposal = self.proposal(id).await?;
        let mut workspace = self.workspace(&proposal.workspace).await?;
        // Before the workspace is asked whether it takes writes: this writes
        // nothing, and the rows are in the graph whatever became of it since.
        if proposal.status == ProposalStatus::Committed && proposal.revision == revision {
            return Ok(workspace.receipt(false, commit_receipt(&proposal)));
        }
        workspace.check_writable()?;
        check_pending(
            id,
            proposal.status,
            proposal.revision,
            revision,
            self.call.operation,
        )?;
        self.check_ends(&proposal).await?;
        self.check_evidence(&proposal).await?;
        let rows = graph_rows(&proposal, &self.call.caller, &self.at)?;
        let (nodes, edges) = kg_names(proposal.draft.graph())?;
        let tables = [(nodes, rows.nodes), (edges, rows.edges)];
        for (collection, rows) in &tables {
            self.check_free(id, collection, rows).await?;
        }

        let mut created = Vec::new();
        for (collection, rows) in &tables {
            created.extend(self.insert_graph_rows(collection, rows).await?);
        }
        proposal.status = ProposalStatus::Committed;
        proposal.decided_by = Some(self.call.caller.clone());
        proposal.decided_at = Some(self.at.clone());
        proposal.created_ids = created;
        let row = serde_json::to_value(&proposal).map_err(json_error)?;
        self.replace(PROPOSALS, id, &row).await?;
        workspace.pending_proposals = workspace.pending_proposals.saturating_sub(1);
        workspace.committed_proposals += 1;
        self.after_graph_change(&proposal.created_ids).await?;
        self.finish(workspace, commit_receipt(&proposal)).await
    }

    /// The one place for work that follows a change of the graph (g8). It runs
    /// inside the transaction of a commit or a retract of any kind, after the
    /// graph rows and before the event. `ids` are the rows written or removed.
    /// g11's s56 marks its folder summary old here, and adds the collection it
    /// writes to `Prepared::writes`.
    pub(super) async fn after_graph_change(&self, ids: &[String]) -> Result<(), HandlerError> {
        tracing::debug!(
            operation = self.call.operation,
            rows = ids.len(),
            "a workspace decision changed the graph"
        );
        Ok(())
    }

    /// An end can have been deleted since the proposal was recorded. One that
    /// changed stays the row the draft names, so it is not compared.
    async fn check_ends(&self, proposal: &Proposal) -> Result<(), HandlerError> {
        match self.missing_end(&proposal.draft.ends()).await? {
            Some((field, end)) => Err(HandlerError::Conflict(format!(
                "proposal '{}' names '{end}' in {field}, and this database no longer holds that row",
                proposal.key
            ))),
            None => Ok(()),
        }
    }

    /// Refuse evidence that is not what the person read with this revision.
    async fn check_evidence(&self, proposal: &Proposal) -> Result<(), HandlerError> {
        let ids = proposal.draft.evidence();
        let live = self.live_entries(&proposal.workspace, ids).await?;
        for (i, id) in ids.iter().enumerate() {
            let now = live
                .iter()
                .find(|row| row["_key"] == id.as_str())
                .map(|row| copy_entry(id, row.clone()));
            let happened = match now {
                None => "was removed",
                Some(now) if proposal.evidence.get(i) != Some(&now) => "changed",
                Some(_) => continue,
            };
            return Err(HandlerError::Conflict(format!(
                "proposal '{}' cites entry '{id}', which {happened} after revision {} was recorded",
                proposal.key, proposal.revision
            )));
        }
        Ok(())
    }

    /// Refuse the first of `rows` whose key another row holds. It asks for keys
    /// alone: a row somebody else wrote can be of any size.
    async fn check_free(
        &self,
        id: &str,
        collection: &str,
        rows: &[Value],
    ) -> Result<(), HandlerError> {
        if rows.is_empty() {
            return Ok(());
        }
        let keys: Vec<&Value> = rows.iter().map(|row| &row["_key"]).collect();
        let taken = self
            .aql(
                "FOR r IN @@collection FILTER r._key IN @keys RETURN r._key",
                json!({"@collection": collection, "keys": keys}),
            )
            .await?;
        match keys.into_iter().find(|key| taken.contains(key)) {
            Some(key) => Err(HandlerError::Conflict(format!(
                "row '{collection}/{}' exists already, and proposal '{id}' did not write it",
                key.as_str().unwrap_or_default()
            ))),
            None => Ok(()),
        }
    }

    /// Insert rows of a graph and return their ids, in the order of `rows`. It
    /// is AQL and not the Document API, so that a collection a draft's graph
    /// names reaches ArangoDB as a bind variable and in no request path.
    async fn insert_graph_rows(
        &self,
        collection: &str,
        rows: &[Value],
    ) -> Result<Vec<String>, HandlerError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let stored = self
            .aql(
                "FOR row IN @rows INSERT row INTO @@collection RETURN NEW._id",
                json!({"@collection": collection, "rows": rows}),
            )
            .await?;
        let ids: Vec<String> = rows
            .iter()
            .map(|row| format!("{collection}/{}", row["_key"].as_str().unwrap_or_default()))
            .collect();
        if stored.len() != ids.len() || ids.iter().any(|id| !stored.iter().any(|got| got == id)) {
            return Err(db_error(ArangoError::Request(format!(
                "{collection} did not store every row of a workspace commit"
            ))));
        }
        Ok(ids)
    }
}

/// What a commit's receipt adds.
fn commit_receipt(proposal: &Proposal) -> Value {
    json!({
        "proposal": proposal.key,
        "revision": proposal.revision,
        "created_ids": proposal.created_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::super::mocks::*;
    use super::super::store::decide;
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::reading::record_hash;

    fn person() -> Caller {
        Caller {
            name: "laptop".into(),
            role: CallerRole::Person,
            user: Some("laptop".into()),
        }
    }

    fn id() -> String {
        format!("{WS}-p1")
    }

    fn entry() -> String {
        format!("{WS}-1")
    }

    fn copy() -> Value {
        json!({"entry": entry(), "kind": "note", "text": "t", "on": null})
    }

    /// The live entry `copy` was made from, moved on in its bookkeeping.
    fn live_entry() -> Value {
        json!({
            "_key": entry(), "kind": "note", "text": "t", "on": null, "revision": 3,
            "changed_at": "t9",
        })
    }

    fn cited_note() -> Value {
        json!({
            "kind": "node", "label": " Claim ", "text": "body",
            "is": [{"text": "one method", "entry": entry()}],
            "evidence": [entry()],
            "links": [{"to": "documents/a", "relation": "found_in", "text": "p. 4"}],
            "inferred": true, "rationale": "both name it",
        })
    }

    fn edge() -> Value {
        json!({
            "kind": "edge", "from": "documents/a", "to": "documents/b", "relation": "matches",
        })
    }

    fn proposal(draft: Value, evidence: Value) -> Proposal {
        serde_json::from_value(proposal_row(draft, evidence)).unwrap()
    }

    #[test]
    fn a_note_row_records_who_proposed_and_who_committed() {
        let mut held = proposal(cited_note(), json!([copy()]));
        held.revision = 2;
        held.revised_by = Some(person());
        let stamp = json!({
            "basis": "authored", "source": "workspace", "workspace": WS, "proposal": id(),
            "revision": 2,
            "proposed_by": {"name": "reader", "role": "agent", "user": "laptop"},
            "revised_by": {"name": "laptop", "role": "person", "user": "laptop"},
            "committed_by": {"name": "laptop", "role": "person", "user": "laptop"},
            "committed_at": "t9",
        });
        let rows = graph_rows(&held, &person(), "t9").unwrap();
        assert_eq!(
            rows.nodes,
            [json!({
                "_key": id(), "label": "Claim", "text": "body",
                "is": [{
                    "text": "one method", "entry": entry(), "proposal": id(),
                    "proposed_by": {"name": "reader", "role": "agent", "user": "laptop"},
                    "committed_by": {"name": "laptop", "role": "person", "user": "laptop"},
                }],
                "is_not": [], "evidence": [copy()], "inferred": true,
                "rationale": "both name it", "_hades": stamp,
            })]
        );
        assert_eq!(
            rows.edges,
            [json!({
                "_key": format!("{}-l1", id()), "_from": format!("notes_nodes/{}", id()),
                "_to": "documents/a", "relation": "found_in", "text": "p. 4",
                "evidence": [copy()], "inferred": true, "rationale": "both name it",
                "_hades": stamp,
            })]
        );
    }

    #[test]
    fn an_edge_row_is_one_edge() {
        let rows = graph_rows(&proposal(edge(), json!([])), &person(), "t9").unwrap();
        assert!(rows.nodes.is_empty());
        assert_eq!(
            rows.edges,
            [json!({
                "_key": id(), "_from": "documents/a", "_to": "documents/b",
                "relation": "matches", "text": "", "evidence": [], "inferred": false,
                "rationale": null,
                "_hades": {
                    "basis": "authored", "source": "workspace", "workspace": WS,
                    "proposal": id(), "revision": 1, "proposed_by": caller(), "revised_by": null,
                    "committed_by": person(), "committed_at": "t9",
                },
            })]
        );
    }

    #[test]
    fn is_and_is_not_are_lists_even_when_empty() {
        let bare = json!({"kind": "node", "label": "Claim"});
        let rows = graph_rows(&proposal(bare, json!([])), &person(), "t9").unwrap();
        assert_eq!(rows.nodes[0]["is"], json!([]));
        assert_eq!(rows.nodes[0]["is_not"], json!([]));

        let denied = json!({"kind": "node", "label": "Claim", "is_not": [{"text": "a proof"}]});
        let rows = graph_rows(&proposal(denied, json!([])), &person(), "t9").unwrap();
        assert_eq!(rows.nodes[0]["is"], json!([]));
        assert_eq!(rows.nodes[0]["is_not"][0]["text"], "a proof");
    }

    #[test]
    fn each_link_is_an_edge_of_the_drafts_own_graph() {
        let link = |to: &str| json!({"to": to, "relation": "cites"});
        let draft = json!({
            "kind": "node", "graph": "research", "label": "Claim",
            "links": [link("documents/a"), link("research_nodes/b")],
        });
        let rows = graph_rows(&proposal(draft, json!([])), &person(), "t9").unwrap();
        let ends: Vec<_> = rows
            .edges
            .iter()
            .map(|row| json!([row["_key"], row["_from"], row["_to"]]))
            .collect();
        let from = format!("research_nodes/{}", id());
        assert_eq!(
            ends,
            [
                json!([format!("{}-l1", id()), from, "documents/a"]),
                json!([format!("{}-l2", id()), from, "research_nodes/b"]),
            ]
        );
    }

    #[test]
    fn the_largest_commit_stays_small() {
        let bytes = |value: &Value| serde_json::to_vec(value).unwrap().len();
        let entries: Vec<String> = (1..=10).map(|n| format!("{WS}-{n}")).collect();
        let sized = |n: usize| {
            let statement = json!({"text": "x".repeat(750), "entry": entries[0]});
            stored(json!({
                "kind": "node", "label": "x".repeat(200), "text": "x".repeat(n),
                "is": vec![statement.clone(); 20], "is_not": vec![statement; 20],
                "evidence": entries,
                "links": vec![
                    json!({"to": "documents/a", "relation": "r".repeat(64), "text": "x".repeat(2_000)});
                    10
                ],
                "inferred": true, "rationale": "x".repeat(2_000),
            }))
        };
        let draft = sized(64 * 1024 - bytes(&sized(0)));
        assert_eq!(bytes(&draft), 64 * 1024);

        let evidence = |n: usize| json!([{"entry": entries[0], "text": "x".repeat(n)}]);
        let evidence = evidence(MAX_EVIDENCE_BYTES - bytes(&evidence(0)));
        assert_eq!(bytes(&evidence), MAX_EVIDENCE_BYTES);

        // Every statement names both callers, so their names count 40 times.
        let wide = Caller {
            name: "n".repeat(100),
            role: CallerRole::Operator,
            user: Some("u".repeat(100)),
        };
        let mut held = proposal(draft, evidence);
        held.draft.check(WS).unwrap();
        held.proposed_by = wide.clone();
        held.revised_by = Some(wide.clone());
        let rows = graph_rows(&held, &wide, "2026-12-24T00:00:00.000000Z").unwrap();
        assert_eq!((rows.nodes.len(), rows.edges.len()), (1, 10));
        let sizes: Vec<usize> = rows.nodes.iter().chain(&rows.edges).map(bytes).collect();
        assert!(sizes.iter().all(|n| *n < 256 * 1024), "{sizes:?}");
        assert!(sizes.iter().sum::<usize>() < 2 * 1024 * 1024, "{sizes:?}");
    }

    fn commit(revision: u64) -> DecideRequest {
        decision(
            "c1",
            json!({"op": "commit", "proposal": id(), "revision": revision}),
        )
    }

    /// The stored proposal, with `fields` in place of its own.
    fn held(draft: Value, evidence: Value, fields: Value) -> Value {
        let mut row = proposal_row(stored(draft), evidence);
        row.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        row
    }

    /// What the look before the transaction gets of a stored proposal.
    fn look(row: &Value) -> Reply {
        cursor(json!([{
            "status": row["status"], "revision": row["revision"], "draft": row["draft"],
        }]))
    }

    fn live_workspace() -> Reply {
        cursor(json!([workspace_row(json!({}))]))
    }

    /// Everything a mock saw, with its bodies.
    fn sent(mock: &mut Mock) -> Vec<(String, Value)> {
        std::iter::from_fn(|| mock.events.try_recv().ok()).collect()
    }

    #[tokio::test]
    async fn a_repeat_is_answered_before_any_other_read() {
        let request = commit(1);
        let hash = record_hash(&json!({"request": request, "caller": request.caller}));
        // One reply: any further request would fail the fixture.
        let mut mock = Mock::new(vec![Reply::page(
            json!({"request_hash": hash, "receipt": {"sequence": 6}}),
        )])
        .await;
        assert_eq!(
            decide(&mock.pool, request).await.unwrap(),
            json!({"sequence": 6})
        );
        assert_eq!(seen(&mut mock), [REPLAY]);
    }

    #[tokio::test]
    async fn a_commit_writes_everything_in_one_transaction() {
        let row = held(cited_note(), json!([copy()]), json!({}));
        let (note, link) = (
            format!("notes_nodes/{}", id()),
            format!("notes_edges/{}-l1", id()),
        );
        let event_key = record_hash(&json!([caller().name, "c1"]));
        let mut mock = Mock::new(vec![
            not_found(1202),
            look(&row),
            graphs(),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
            live_workspace(),
            cursor(json!(["documents/a"])),
            cursor(json!([live_entry()])),
            cursor(json!([])),
            cursor(json!([])),
            cursor(json!([note])),
            cursor(json!([link])),
            cursor(json!([])),
            cursor(json!([])),
            Reply::page(json!([{"_key": event_key}])),
            ended("committed"),
        ])
        .await;
        let receipt = decide(&mock.pool, commit(1)).await.unwrap();
        assert_eq!(
            receipt,
            json!({
                "workspace": WS, "sequence": 6, "changed": true, "proposal": id(),
                "revision": 1, "created_ids": [note, link],
            })
        );

        let sent = sent(&mut mock);
        let names: Vec<&str> = sent.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names[1..4],
            ["POST cursor", "GET gharial", "POST transaction/begin"]
        );
        assert!(names[4..15].iter().all(|name| *name == "POST cursor"));
        assert_eq!(
            names[15..],
            ["POST document/hades_ws_events", "PUT transaction/123"]
        );
        let body = |n: usize| &sent[n].1;
        assert_eq!(
            body(3)["collections"],
            json!({
                "exclusive": [
                    WORKSPACES, ENTRIES, EVENTS, PROPOSALS, "notes_nodes", "notes_edges",
                ],
                "read": ["documents", "codebase_files"],
                "allowImplicit": false,
            })
        );

        // The keys that must be free: asked for as keys, before any insert.
        for (n, collection, key) in [
            (9, "notes_nodes", id()),
            (10, "notes_edges", format!("{}-l1", id())),
        ] {
            assert_eq!(
                body(n)["query"],
                "FOR r IN @@collection FILTER r._key IN @keys RETURN r._key"
            );
            assert_eq!(
                body(n)["bindVars"],
                json!({"@collection": collection, "keys": [key]})
            );
        }
        let at = body(13)["bindVars"]["row"]["decided_at"].as_str().unwrap();
        let rows = graph_rows(&proposal(cited_note(), json!([copy()])), &caller(), at).unwrap();
        for (n, collection, rows) in [
            (11, "notes_nodes", rows.nodes),
            (12, "notes_edges", rows.edges),
        ] {
            assert_eq!(
                body(n)["query"],
                "FOR row IN @rows INSERT row INTO @@collection RETURN NEW._id"
            );
            assert_eq!(
                body(n)["bindVars"],
                json!({"@collection": collection, "rows": rows})
            );
        }
        let decided = held(
            cited_note(),
            json!([copy()]),
            json!({
                "status": "committed", "decided_by": caller(), "decided_at": at,
                "created_ids": [note, link],
            }),
        );
        assert_eq!(
            body(13)["bindVars"],
            json!({"@collection": PROPOSALS, "key": id(), "row": decided})
        );
        let workspace = &body(14)["bindVars"]["row"];
        assert_eq!(
            (
                &workspace["pending_proposals"],
                &workspace["committed_proposals"],
                &workspace["event_seq"]
            ),
            (&json!(0), &json!(1), &json!(6))
        );
        assert_eq!(body(15)[0]["operation"], "commit");
        assert_eq!(body(15)[0]["receipt"], receipt);
    }

    #[tokio::test]
    async fn a_proposal_already_committed_answers_its_ids_and_writes_nothing() {
        let ids = json!([format!("notes_edges/{}", id())]);
        let committed = held(
            edge(),
            json!([]),
            json!({"status": "committed", "created_ids": ids}),
        );
        let pending = held(edge(), json!([]), json!({}));
        // Another commit landed before the look, or between it and the lock.
        // The answer stands for a discarded workspace too.
        for (looked, discarded) in [(&committed, false), (&committed, true), (&pending, false)] {
            let raced = looked["status"] == "pending";
            let mut replies = vec![not_found(1202), look(looked)];
            if raced {
                replies.push(graphs());
            }
            replies.extend([
                begun(),
                cursor(json!([])),
                cursor(json!([committed])),
                cursor(json!([workspace_row(json!({"discarded": discarded}))])),
                ended("committed"),
            ]);
            let mut mock = Mock::new(replies).await;
            assert_eq!(
                decide(&mock.pool, commit(1)).await.unwrap(),
                json!({
                    "workspace": WS, "sequence": 5, "changed": false, "proposal": id(),
                    "revision": 1, "created_ids": ids,
                })
            );
            let seen = seen(&mut mock);
            assert_eq!(seen.contains(&"GET gharial".to_owned()), raced);
            assert_eq!(seen.last().unwrap(), "PUT transaction/123");
        }
    }

    #[tokio::test]
    async fn a_look_that_refuses_opens_no_transaction() {
        // No proposal collection at all, then one without the row.
        for gone in [not_found(1203), cursor(json!([]))] {
            let mut mock = Mock::new(vec![not_found(1202), gone]).await;
            absent(decide(&mock.pool, commit(1)).await, PROPOSALS, &id());
            assert_eq!(seen(&mut mock), [REPLAY, "POST cursor"]);
        }

        let moved = held(edge(), json!([]), json!({"revision": 2}));
        let mut mock = Mock::new(vec![not_found(1202), look(&moved)]).await;
        conflict(
            decide(&mock.pool, commit(1)).await,
            &format!("proposal '{}' is at revision 2, not 1", id()),
        );
        assert_eq!(seen(&mut mock), [REPLAY, "POST cursor"]);

        // The graph was dropped after the proposal was made. It is not made again.
        let row = held(edge(), json!([]), json!({}));
        let none = Reply::page(json!({"graphs": []}));
        let mut mock = Mock::new(vec![not_found(1202), look(&row), none]).await;
        refused(
            decide(&mock.pool, commit(1)).await,
            "draft.graph",
            "'notes' is not an authored KG created by kg.create",
        );
        assert_eq!(seen(&mut mock), [REPLAY, "POST cursor", "GET gharial"]);
    }

    #[tokio::test]
    async fn the_look_before_the_transaction_is_bounded() {
        let wide = cursor(json!([{"status": "x".repeat(4 * 1024 * 1024)}]));
        let mock = Mock::new(vec![not_found(1202), wide]).await;
        let error = decide(&mock.pool, commit(1)).await.unwrap_err();
        assert!(
            error.to_string().contains("response body rejected"),
            "{error}"
        );
    }

    /// Commit revision 1 of `row`, pending in the look, whose statements after
    /// the proposal's get `answers`. The refusal aborts before any write.
    async fn refused_inside(row: Value, answers: Vec<Reply>, message: &str) {
        let mut looked = row.clone();
        looked["status"] = json!("pending");
        looked["revision"] = json!(1);
        let mut replies = vec![
            not_found(1202),
            look(&looked),
            graphs(),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
        ];
        let asked = replies.len() + answers.len();
        replies.extend(answers);
        replies.push(ended("aborted"));
        let mut mock = Mock::new(replies).await;
        conflict(decide(&mock.pool, commit(1)).await, message);
        let sent = sent(&mut mock);
        assert_eq!(sent.len(), asked + 1, "{message}");
        assert_eq!(sent[asked].0, "DELETE transaction/123");
        for (_, body) in &sent {
            let statement = body["query"].as_str().unwrap_or_default();
            assert!(
                !statement.contains("INSERT") && !statement.contains("REPLACE"),
                "{statement}"
            );
        }
    }

    #[tokio::test]
    async fn the_transaction_judges_the_proposal_again() {
        let id = id();
        let row = |fields| held(edge(), json!([]), fields);
        let discarded = cursor(json!([workspace_row(json!({"discarded": true}))]));
        refused_inside(
            row(json!({})),
            vec![discarded],
            &format!("workspace '{WS}' is discarded and takes no write until it is restored"),
        )
        .await;
        for (fields, message) in [
            (
                json!({"revision": 2}),
                format!("proposal '{id}' is at revision 2, not 1"),
            ),
            (
                json!({"status": "declined"}),
                format!("proposal '{id}' is declined, and commit takes a pending proposal"),
            ),
            (
                // Committed, and not at the revision this call names.
                json!({"status": "committed", "revision": 2}),
                format!("proposal '{id}' is committed, and commit takes a pending proposal"),
            ),
        ] {
            refused_inside(row(fields), vec![live_workspace()], &message).await;
        }
    }

    #[tokio::test]
    async fn a_commit_stands_on_what_the_person_read() {
        let id = id();
        let row = || held(cited_note(), json!([copy()]), json!({}));
        let ends = || cursor(json!(["documents/a"]));
        refused_inside(
            row(),
            vec![live_workspace(), cursor(json!([]))],
            &format!(
                "proposal '{id}' names 'documents/a' in draft.links[0].to, and this database no longer holds that row"
            ),
        )
        .await;
        refused_inside(
            row(),
            vec![live_workspace(), ends(), cursor(json!([]))],
            &format!(
                "proposal '{id}' cites entry '{WS}-1', which was removed after revision 1 was recorded"
            ),
        )
        .await;
        // The second is longer than a proposal may hold, and is still a change.
        for text in ["u".to_owned(), "u".repeat(MAX_EVIDENCE_BYTES)] {
            let mut changed = live_entry();
            changed["text"] = json!(text);
            refused_inside(
                row(),
                vec![live_workspace(), ends(), cursor(json!([changed]))],
                &format!(
                    "proposal '{id}' cites entry '{WS}-1', which changed after revision 1 was recorded"
                ),
            )
            .await;
        }

        // ArangoDB returns the cited entries in no order of ours. Only the last
        // is not as it was read. With three, one past the first is as it was.
        let note = |n: u64, text: &str| json!({"_key": format!("{WS}-{n}"), "text": text});
        let copy = |n: u64| json!({"entry": format!("{WS}-{n}"), "text": "t"});
        for last in [2, 3] {
            let cited: Vec<String> = (1..=last).map(|n| format!("{WS}-{n}")).collect();
            let draft = json!({"kind": "node", "label": "Claim", "evidence": cited});
            let copies: Value = (1..=last).map(copy).collect();
            let kept = (1..last).rev().map(|n| note(n, "t"));
            let changed: Value = std::iter::once(note(last, "u"))
                .chain(kept.clone())
                .collect();
            for (live, happened) in [(changed, "changed"), (kept.collect(), "was removed")] {
                refused_inside(
                    held(draft.clone(), copies.clone(), json!({})),
                    vec![live_workspace(), cursor(live)],
                    &format!(
                        "proposal '{id}' cites entry '{WS}-{last}', which {happened} after revision 1 was recorded"
                    ),
                )
                .await;
            }
        }
    }

    #[tokio::test]
    async fn a_taken_key_is_named_by_its_row() {
        let id = id();
        let row = || held(cited_note(), json!([copy()]), json!({}));
        let read = || {
            vec![
                live_workspace(),
                cursor(json!(["documents/a"])),
                cursor(json!([live_entry()])),
            ]
        };
        let mut node = read();
        node.push(cursor(json!([id])));
        let mut link = read();
        link.extend([cursor(json!([])), cursor(json!([format!("{id}-l1")]))]);
        for (answers, taken) in [
            (node, format!("notes_nodes/{id}")),
            (link, format!("notes_edges/{id}-l1")),
        ] {
            refused_inside(
                row(),
                answers,
                &format!("row '{taken}' exists already, and proposal '{id}' did not write it"),
            )
            .await;
        }
    }

    /// The graph rows went in and a later write did not.
    #[tokio::test]
    async fn a_write_that_fails_aborts_the_rows_before_it() {
        let row = held(edge(), json!([]), json!({}));
        let made = || cursor(json!([format!("notes_edges/{}", id())]));
        let unstored = Reply::page(json!([{"error": true, "errorNum": 1620}]));
        for (answers, message) in [
            // ArangoDB answers for fewer rows than were sent.
            (
                vec![cursor(json!([]))],
                "notes_edges did not store every row",
            ),
            (
                vec![made(), cursor(json!([])), cursor(json!([])), unstored],
                "hades_ws_events did not store every row",
            ),
        ] {
            let mut replies = vec![
                not_found(1202),
                look(&row),
                graphs(),
                begun(),
                cursor(json!([])),
                cursor(json!([row])),
                live_workspace(),
                cursor(json!(["documents/a", "documents/b"])),
                cursor(json!([])),
            ];
            replies.extend(answers);
            replies.push(ended("aborted"));
            let mut mock = Mock::new(replies).await;
            let error = decide(&mock.pool, commit(1)).await.unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
            assert_eq!(seen(&mut mock).last().unwrap(), "DELETE transaction/123");
        }
    }
}

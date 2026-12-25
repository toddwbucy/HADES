//! Decisions: commit, decline and retract of a proposal, the graph rows they
//! write, and the delete of a workspace (g8).
//!
//! This is the one place where a proposal reaches a graph. A commit writes what
//! `graph_rows` builds and nothing else. A draft chooses which authored graph
//! that is, and never a key, a stamp or an author.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::draft::{Draft, DraftStatement, EdgeDraft, FieldDraft, MAX_NOTE_STATEMENTS, NodeDraft};
use super::model::*;
use super::proposals::{Proposal, check_pending, check_standing, copy_entry};
use super::store::{
    Call, Operation, Prepared, Tx, Workspace, bounded, db_error, event_hash, fetch_or_empty,
    json_error, missing, number, text, transact,
};
use crate::db::crud::{self, CollectionInfo};
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::{HandlerError, kg_edge_row, kg_names, kg_node_row};
use crate::palette::Field;

// ---------------------------------------------------------------------------
// The rows
// ---------------------------------------------------------------------------

/// What one commit writes: rows, each a full document with its `_key`, and
/// statements for notes that are there already.
#[derive(Debug)]
pub(super) struct GraphRows {
    pub nodes: Vec<Value>,
    pub edges: Vec<Value>,
    pub statements: Vec<Statement>,
}

/// One statement for a list of a committed note (s53).
#[derive(Debug)]
pub(super) struct Statement {
    /// The note, as `NAME_nodes/KEY`.
    pub node: String,
    pub field: Field,
    pub row: Value,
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
            Self::Field(field) => Ok(field.rows(proposal, committed_by)),
        }
    }

    /// The collections this kind's commit writes and reads. Outside the
    /// transaction. Every kind writes rows of one authored graph. A graph that
    /// was dropped is refused and not made again: the person read a proposal
    /// for the graph that was there.
    pub(super) async fn prepare_commit(&self, pool: &ArangoPool) -> Result<Prepared, HandlerError> {
        let (nodes, edges) = self.layout(pool).await?;
        Ok(match self {
            Self::Node(_) | Self::Edge(_) => Prepared {
                writes: vec![nodes, edges],
                reads: vec!["documents".into(), "codebase_files".into()],
            },
            Self::Field(_) => Prepared {
                writes: vec![nodes],
                reads: Vec::new(),
            },
        })
    }

    /// The collections this kind's retract writes and reads. Outside the
    /// transaction. It writes those of the graph's two that still exist, and
    /// reads every other edge collection, because any of them can hold an edge
    /// that ends at a row the commit wrote. A `field` commit wrote no row, so
    /// its retract needs the notes alone.
    ///
    /// It does not ask for the graph. One that was dropped would otherwise hold
    /// its proposals back for good, and with them the delete of the workspace.
    pub(super) async fn prepare_retract(
        &self,
        pool: &ArangoPool,
    ) -> Result<Prepared, HandlerError> {
        let (nodes, edges) = kg_names(self.graph())?;
        let wrote_rows = match self {
            Self::Node(_) | Self::Edge(_) => true,
            Self::Field(_) => false,
        };
        let mut prepared = Prepared::default();
        for held in crud::list_collections(&bounded(pool)?, true)
            .await
            .map_err(db_error)?
        {
            if held.name == nodes || (wrote_rows && held.name == edges) {
                prepared.writes.push(held.name);
            } else if wrote_rows && held.collection_type == CollectionInfo::EDGE_TYPE {
                prepared.reads.push(held.name);
            }
        }
        Ok(prepared)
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
        let statements = |list: &[DraftStatement]| -> Vec<Value> {
            list.iter()
                .map(|statement| {
                    let entry = statement.entry.as_deref();
                    statement_row(&statement.text, entry, proposal, committed_by)
                })
                .collect()
        };
        let mut data = json!({
            "label": self.label.trim(),
            "text": self.text,
            "is": statements(&self.is),
            "is_not": statements(&self.is_not),
            "evidence": proposal.evidence,
            "inferred": self.inferred,
            "rationale": self.rationale,
        });
        if let Some(note_type) = &self.note_type {
            data["type"] = json!(note_type);
        }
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
            statements: Vec::new(),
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
            statements: Vec::new(),
        })
    }
}

impl FieldDraft {
    /// The statement alone. Its record of who and from what is its own, because
    /// the stamp on the note is that of the note's commit (g10).
    fn rows(&self, proposal: &Proposal, committed_by: &Caller) -> GraphRows {
        // The highlight the proposal hangs on. A proposal that hangs on none
        // came from the first entry it cites (s53).
        let entry = proposal.entry.as_ref().or(self.evidence.first());
        let entry = entry.map(String::as_str);
        GraphRows {
            nodes: Vec::new(),
            edges: Vec::new(),
            statements: vec![Statement {
                node: self.node.clone(),
                field: self.field,
                row: statement_row(&self.text, entry, proposal, committed_by),
            }],
        }
    }
}

/// One statement as a note holds it. It names its own source, because a note
/// can hold statements of several proposals (g8).
fn statement_row(
    text: &str,
    entry: Option<&str>,
    proposal: &Proposal,
    committed_by: &Caller,
) -> Value {
    json!({
        "text": text,
        "entry": entry,
        "proposal": proposal.key,
        "proposed_by": proposal.proposed_by,
        "committed_by": committed_by,
    })
}

/// The attribute of a note that holds the list, and its name in a refusal.
fn list_name(field: Field) -> &'static str {
    match field {
        Field::Is => "is",
        Field::IsNot => "is_not",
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

/// Where a proposal stands and what it holds, read before the transaction.
async fn look(pool: &ArangoPool, id: &str) -> Result<(ProposalStatus, u64, Draft), HandlerError> {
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
    Ok((
        serde_json::from_value(row["status"].take()).map_err(json_error)?,
        number(&row, "revision")?,
        serde_json::from_value(row["draft"].take()).map_err(json_error)?,
    ))
}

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
    let (status, held, draft) = look(pool, id).await?;
    if status != ProposalStatus::Pending {
        return Ok(Prepared::default());
    }
    check_pending(id, status, held, revision, operation)?;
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
        for statement in &rows.statements {
            self.check_note(statement).await?;
        }

        let mut created = Vec::new();
        for (collection, rows) in &tables {
            created.extend(self.insert_graph_rows(collection, rows).await?);
        }
        let mut changed = Vec::new();
        for statement in &rows.statements {
            changed.push(self.add_statement(statement).await?);
        }
        proposal.status = ProposalStatus::Committed;
        proposal.decided_by = Some(self.call.caller.clone());
        proposal.decided_at = Some(self.at.clone());
        proposal.created_ids = created;
        proposal.changed_ids = changed;
        self.store_proposal(&proposal).await?;
        workspace.pending_proposals = workspace.pending_proposals.saturating_sub(1);
        workspace.committed_proposals += 1;
        let ids = [&proposal.created_ids[..], &proposal.changed_ids].concat();
        self.after_graph_change(&ids).await?;
        self.finish(workspace, commit_receipt(&proposal)).await
    }

    /// The one place for work that follows a change of the graph (g8). It runs
    /// inside the transaction of a commit or a retract of any kind, after the
    /// graph rows and before the event. `ids` are the rows written, removed or
    /// changed.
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

    /// Refuse a statement for a note that no workspace commit made, or whose
    /// list is full.
    ///
    /// ArangoDB judges the note and returns two yes or no and a number, because
    /// a row somebody else wrote can be of any size. The transaction holds the
    /// notes exclusively, so the number still stands when the statement goes in.
    async fn check_note(&self, statement: &Statement) -> Result<(), HandlerError> {
        let (node, field) = (&statement.node, list_name(statement.field));
        let (collection, key) = note_place(node)?;
        let found = self
            .aql(
                "FOR r IN @@collection FILTER r._key == @key LIMIT 1 LET statements = r[@field] \
                 RETURN {ours: r._hades.source == \"workspace\" AND IS_STRING(r._hades.proposal), \
                 list: statements == null OR IS_ARRAY(statements), \
                 held: IS_ARRAY(statements) ? LENGTH(statements) : 0}",
                json!({"@collection": collection, "key": key, "field": field}),
            )
            .await?;
        let note = found.first().ok_or_else(|| missing(collection, key))?;
        if note["ours"] != true {
            return Err(HandlerError::Conflict(format!(
                "note '{node}' was not made by a workspace commit, and a field draft adds a statement only to one that was"
            )));
        }
        check_list(note, node, field)?;
        if number(note, "held")? >= MAX_NOTE_STATEMENTS as u64 {
            return Err(HandlerError::Conflict(format!(
                "the {field} list of note '{node}' holds {MAX_NOTE_STATEMENTS} statements, the most it can hold"
            )));
        }
        Ok(())
    }

    /// Append a statement to its list and return the note's id. `UPDATE` with
    /// one attribute leaves every other one of the row as it is, and it replaces
    /// a list and does not merge it.
    async fn add_statement(&self, statement: &Statement) -> Result<String, HandlerError> {
        let bind = json!({"field": list_name(statement.field), "statement": statement.row});
        self.update_note(
            &statement.node,
            "PUSH(IS_ARRAY(r[@field]) ? r[@field] : [], @statement)",
            bind,
        )
        .await
    }

    /// Set the list `@field` of a note to `list`, an expression over the note
    /// `r`. `bind` holds the variables it uses.
    async fn update_note(
        &self,
        node: &str,
        list: &'static str,
        mut bind: Value,
    ) -> Result<String, HandlerError> {
        let (collection, key) = note_place(node)?;
        bind["@collection"] = json!(collection);
        bind["key"] = json!(key);
        let statement = format!(
            "FOR r IN @@collection FILTER r._key == @key \
             UPDATE r WITH {{[@field]: {list}}} IN @@collection RETURN NEW._id"
        );
        if self.aql(&statement, bind).await? != [json!(node)] {
            return Err(db_error(ArangoError::Request(format!(
                "{collection} did not store a statement of a workspace decision"
            ))));
        }
        Ok(node.to_owned())
    }
}

/// The collection and the key of a note. `check` has passed the id's shape.
fn note_place(node: &str) -> Result<(&str, &str), HandlerError> {
    node.split_once('/')
        .ok_or_else(|| invalid("draft.node", "expected collection/key"))
}

/// Refuse a list that is another value. Adding to it would lose what somebody
/// put there. `note` is what ArangoDB answered about it, where a list that is
/// absent counts as an empty one (s53).
fn check_list(note: &Value, node: &str, field: &str) -> Result<(), HandlerError> {
    if note["list"] != true {
        return Err(HandlerError::Conflict(format!(
            "the {field} field of note '{node}' is not a list, and a statement is held only in a list"
        )));
    }
    Ok(())
}

/// What a commit's receipt adds.
fn commit_receipt(proposal: &Proposal) -> Value {
    json!({
        "proposal": proposal.key,
        "revision": proposal.revision,
        "created_ids": proposal.created_ids,
        "changed_ids": proposal.changed_ids,
    })
}

// ---------------------------------------------------------------------------
// Decline
// ---------------------------------------------------------------------------

impl Tx {
    /// Close a pending proposal. It touches no graph.
    pub(super) async fn decline(
        &self,
        id: &str,
        revision: u64,
        reason: Option<String>,
    ) -> Result<Value, HandlerError> {
        let mut proposal = self.proposal(id).await?;
        let mut workspace = self.workspace(&proposal.workspace).await?;
        let receipt = json!({"proposal": id, "revision": revision});
        // As in `commit`. The first reason stays.
        if proposal.status == ProposalStatus::Declined && proposal.revision == revision {
            return Ok(workspace.receipt(false, receipt));
        }
        workspace.check_writable()?;
        check_pending(
            id,
            proposal.status,
            proposal.revision,
            revision,
            self.call.operation,
        )?;
        proposal.status = ProposalStatus::Declined;
        proposal.decided_by = Some(self.call.caller.clone());
        proposal.decided_at = Some(self.at.clone());
        proposal.reason = reason;
        self.store_proposal(&proposal).await?;
        workspace.pending_proposals = workspace.pending_proposals.saturating_sub(1);
        self.finish(workspace, receipt).await
    }
}

// ---------------------------------------------------------------------------
// Retract
// ---------------------------------------------------------------------------

/// As `look_for_commit`, for a retract. A proposal that is not committed yet is
/// refused here: one committed after this look would meet a transaction that
/// declares no graph. A retracted one is never committed again.
pub(super) async fn look_for_retract(
    pool: &ArangoPool,
    id: &str,
    revision: u64,
    operation: &str,
) -> Result<Prepared, HandlerError> {
    let (status, held, draft) = look(pool, id).await?;
    if status == ProposalStatus::Retracted {
        return Ok(Prepared::default());
    }
    let wanted = ProposalStatus::Committed;
    check_standing(id, wanted, status, held, revision, operation)?;
    draft.prepare_retract(pool).await
}

impl Tx {
    /// Remove the rows a commit wrote, or the statement it added, and no other.
    /// All of its reads that can refuse come before the first write.
    pub(super) async fn retract(&self, id: &str, revision: u64) -> Result<Value, HandlerError> {
        let mut proposal = self.proposal(id).await?;
        let mut workspace = self.workspace(&proposal.workspace).await?;
        // As in `commit`.
        if proposal.status == ProposalStatus::Retracted && proposal.revision == revision {
            return Ok(workspace.receipt(false, retract_receipt(&proposal, &[], &[])));
        }
        workspace.check_writable()?;
        check_standing(
            id,
            ProposalStatus::Committed,
            proposal.status,
            proposal.revision,
            revision,
            self.call.operation,
        )?;
        let (nodes, edges) = kg_names(proposal.draft.graph())?;
        let mut held = Vec::new();
        for collection in [&edges, &nodes] {
            // One that is not declared was gone before the transaction, and its
            // rows with it.
            if self.prepared.writes.contains(collection) {
                held.push((collection, self.stamped_rows(&proposal, collection).await?));
            }
        }
        for (collection, ids) in &held {
            if *collection == &nodes {
                self.check_no_other_statement(id, collection, ids).await?;
            }
        }
        let rows: Vec<&String> = held.iter().flat_map(|(_, ids)| ids).collect();
        self.check_no_other_edge(&proposal, &edges, &rows).await?;
        let added = match &proposal.draft {
            Draft::Field(field)
                if self.prepared.writes.contains(&nodes)
                    && self.holds_statement(id, field).await? =>
            {
                Some(field)
            }
            Draft::Field(_) | Draft::Node(_) | Draft::Edge(_) => None,
        };

        // The edges, and then the note they end at.
        let mut removed = Vec::new();
        for (collection, ids) in held {
            self.remove_graph_rows(collection, &ids).await?;
            removed.extend(ids);
        }
        let mut changed = Vec::new();
        if let Some(field) = added {
            changed.push(self.take_statement(id, field).await?);
        }
        proposal.status = ProposalStatus::Retracted;
        proposal.retracted_by = Some(self.call.caller.clone());
        proposal.retracted_at = Some(self.at.clone());
        self.store_proposal(&proposal).await?;
        workspace.committed_proposals = workspace.committed_proposals.saturating_sub(1);
        self.after_graph_change(&[&removed[..], &changed].concat())
            .await?;
        self.finish(workspace, retract_receipt(&proposal, &removed, &changed))
            .await
    }

    /// Refuse when one of `notes`, rows of `collection` that proposal `id` wrote,
    /// holds a statement that another proposal added: its record would go with
    /// the note, while that proposal still said it is in the graph (g10).
    ///
    /// ArangoDB looks through the lists and returns the first such proposal, cut
    /// to more than an id's length, for the reason `stamped_rows` gives.
    async fn check_no_other_statement(
        &self,
        id: &str,
        collection: &str,
        notes: &[String],
    ) -> Result<(), HandlerError> {
        if notes.is_empty() {
            return Ok(());
        }
        let keys: Vec<&str> = notes
            .iter()
            .filter_map(|note| Some(note.split_once('/')?.1))
            .collect();
        let lists = self
            .aql(
                "FOR r IN @@collection FILTER r._key IN @keys FOR field IN @fields \
                 LET statements = r[field] \
                 RETURN {note: r._id, field, list: statements == null OR IS_ARRAY(statements), \
                 other: FIRST(statements[* \
                 FILTER CURRENT.proposal != null AND CURRENT.proposal != @proposal \
                 LIMIT 1 RETURN LEFT(TO_STRING(CURRENT.proposal), 64)])}",
                json!({
                    "@collection": collection, "keys": keys, "proposal": id,
                    "fields": [list_name(Field::Is), list_name(Field::IsNot)],
                }),
            )
            .await?;
        for list in &lists {
            let note = text(list, "note")?;
            check_list(list, note, text(list, "field")?)?;
            if !list["other"].is_null() {
                return Err(HandlerError::Conflict(format!(
                    "note '{note}' holds a statement of proposal '{}', and retract removes no note that another proposal added to",
                    text(list, "other")?
                )));
            }
        }
        Ok(())
    }

    /// Whether the note still holds the statement of the `field` proposal `id`.
    /// A note that is gone does not.
    async fn holds_statement(&self, id: &str, draft: &FieldDraft) -> Result<bool, HandlerError> {
        let field = list_name(draft.field);
        let (collection, key) = note_place(&draft.node)?;
        let found = self
            .aql(
                "FOR r IN @@collection FILTER r._key == @key LIMIT 1 LET statements = r[@field] \
                 RETURN {list: statements == null OR IS_ARRAY(statements), \
                 held: LENGTH(statements[* FILTER CURRENT.proposal == @proposal]) > 0}",
                json!({"@collection": collection, "key": key, "field": field, "proposal": id}),
            )
            .await?;
        let Some(note) = found.first() else {
            return Ok(false);
        };
        check_list(note, &draft.node, field)?;
        Ok(note["held"] == true)
    }

    /// Take the statement of the `field` proposal `id` out of its list, and
    /// return the note's id.
    async fn take_statement(&self, id: &str, draft: &FieldDraft) -> Result<String, HandlerError> {
        self.update_note(
            &draft.node,
            "r[@field][* FILTER CURRENT.proposal != @proposal]",
            json!({"field": list_name(draft.field), "proposal": id}),
        )
        .await
    }

    /// The ids of the rows of `collection` that this proposal's commit wrote and
    /// that are still there. A row somebody put in the place of one is refused.
    ///
    /// ArangoDB compares the stamp and returns an id and a yes or no. A row, or
    /// a stamp somebody else wrote, can be of any size, and a retract that
    /// cannot read its rows would hold the workspace's delete back too (g8).
    async fn stamped_rows(
        &self,
        proposal: &Proposal,
        collection: &str,
    ) -> Result<Vec<String>, HandlerError> {
        let keys: Vec<&str> = proposal
            .created_ids
            .iter()
            .filter_map(|id| id.strip_prefix(collection)?.strip_prefix('/'))
            .collect();
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let found = self
            .aql(
                "FOR r IN @@collection FILTER r._key IN @keys \
                 RETURN {key: r._key, ours: r._hades.source == \"workspace\" \
                         AND r._hades.proposal == @proposal}",
                json!({"@collection": collection, "keys": keys, "proposal": proposal.key}),
            )
            .await?;
        let mut held = Vec::new();
        for key in keys {
            let Some(row) = found.iter().find(|row| row["key"] == key) else {
                continue;
            };
            let id = format!("{collection}/{key}");
            if row["ours"] != true {
                return Err(HandlerError::Conflict(format!(
                    "row '{id}' no longer carries the stamp of proposal '{}', and retract removes only rows that do",
                    proposal.key
                )));
            }
            held.push(id);
        }
        Ok(held)
    }

    /// Refuse when an edge that the commit did not write ends at one of `rows`.
    /// `edges` is the graph's own edge collection. The others are those the
    /// transaction reads.
    async fn check_no_other_edge(
        &self,
        proposal: &Proposal,
        edges: &String,
        rows: &[&String],
    ) -> Result<(), HandlerError> {
        if rows.is_empty() {
            return Ok(());
        }
        let own = self.prepared.writes.iter().filter(|name| *name == edges);
        for collection in own.chain(&self.prepared.reads) {
            let found = self
                .aql(
                    "FOR e IN @@edges \
                     FILTER (e._from IN @rows OR e._to IN @rows) AND e._id NOT IN @own \
                     LIMIT 1 RETURN {edge: e._id, row: e._to IN @rows ? e._to : e._from}",
                    json!({"@edges": collection, "rows": rows, "own": proposal.created_ids}),
                )
                .await?;
            if let Some(found) = found.first() {
                return Err(HandlerError::Conflict(format!(
                    "edge '{}' ends at '{}', and retract removes no row that another edge ends at",
                    text(found, "edge")?,
                    text(found, "row")?
                )));
            }
        }
        Ok(())
    }

    async fn remove_graph_rows(
        &self,
        collection: &str,
        ids: &[String],
    ) -> Result<(), HandlerError> {
        if ids.is_empty() {
            return Ok(());
        }
        let keys: Vec<&str> = ids
            .iter()
            .filter_map(|id| Some(id.split_once('/')?.1))
            .collect();
        self.aql(
            "FOR key IN @keys REMOVE key IN @@collection",
            json!({"@collection": collection, "keys": keys}),
        )
        .await
        .map(drop)
    }
}

/// What a retract's receipt adds. Every row the commit wrote or changed is under
/// one of the three lists.
fn retract_receipt(proposal: &Proposal, removed: &[String], changed: &[String]) -> Value {
    let gone: Vec<&String> = proposal
        .created_ids
        .iter()
        .chain(&proposal.changed_ids)
        .filter(|id| !removed.contains(id) && !changed.contains(id))
        .collect();
    json!({
        "proposal": proposal.key,
        "revision": proposal.revision,
        "removed_ids": removed,
        "changed_ids": changed,
        "already_gone": gone,
    })
}

// ---------------------------------------------------------------------------
// Delete
// ---------------------------------------------------------------------------

/// How far the delete of a workspace has come. On the workspace row from the
/// first step of a delete to the last.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Deleting {
    /// The key of the delete's event, which the batches leave alone.
    pub event: String,
    pub entries_erased: u64,
    pub proposals_erased: u64,
    pub events_erased: u64,
}

impl Deleting {
    /// What a delete's receipt adds.
    fn receipt(&self, finished: bool) -> Value {
        json!({
            "entries_erased": self.entries_erased,
            "proposals_erased": self.proposals_erased,
            "events_erased": self.events_erased,
            "finished": finished,
        })
    }
}

/// Rows one transaction of a delete erases, by collection.
///
/// ArangoDB charges a transaction for the keys it removes and not for the
/// bodies. A batch would fit `MAX_TRANSACTION_BYTES` even if it charged the
/// bodies: an entry is at most about 14 KiB, a proposal 200 KiB and an event
/// 264 KiB (g8).
const ERASE_ENTRIES: usize = 1_000;
const ERASE_PROPOSALS: usize = 100;
const ERASE_EVENTS: usize = 100;

/// A call starts no further batch after this long. The transport ends a request
/// at 60 seconds.
pub(super) const DELETE_BUDGET: Duration = Duration::from_secs(30);

/// Begin or resume the delete of a workspace, and run it until it ends or the
/// budget does.
///
/// A workspace has no limit on its removed entries, its decided proposals and
/// its events, so no single transaction is sure to hold them all. Each step is
/// one transaction. A break between two of them loses nothing, and the next
/// `delete` goes on from the counts on the workspace row (g8).
pub(super) async fn delete(
    pool: &ArangoPool,
    call: Call,
    workspace: &str,
    transaction_bytes: u64,
    budget: Duration,
) -> Result<Value, HandlerError> {
    let started = Instant::now();
    let step = || {
        let operation = Operation::Decide(DecideOp::Delete {
            workspace: workspace.into(),
        });
        let prepared = Prepared::default();
        transact(pool, call.clone(), operation, prepared, transaction_bytes)
    };
    // The first step can be the one that marks the workspace, which erases
    // nothing. So the budget is looked at after the second, and every call
    // comes further than the last.
    let mut receipt = step().await?;
    while receipt["finished"] == false {
        receipt = step().await?;
        if started.elapsed() >= budget {
            break;
        }
    }
    Ok(receipt)
}

impl Tx {
    /// One step of a delete.
    pub(super) async fn delete(&self, id: &str) -> Result<Value, HandlerError> {
        let Some(row) = self.row(WORKSPACES, id).await? else {
            return self.deleted(id).await;
        };
        let workspace: Workspace = serde_json::from_value(row).map_err(json_error)?;
        match workspace.deleting.clone() {
            None => self.begin_delete(workspace).await,
            Some(deleting) => self.erase_batch(workspace, deleting).await,
        }
    }

    /// The receipt of a delete that ended, for a request id other than its own.
    /// Without it a person who lost the last reply could not tell a deleted
    /// workspace from a wrong id.
    async fn deleted(&self, id: &str) -> Result<Value, HandlerError> {
        let receipts = self
            .aql(
                "FOR e IN @@events FILTER e.workspace == @workspace AND e.operation == \"delete\" \
                 LIMIT 1 RETURN e.receipt",
                json!({"@events": EVENTS, "workspace": id}),
            )
            .await?;
        let mut receipt = receipts
            .into_iter()
            .next()
            .ok_or_else(|| missing(WORKSPACES, id))?;
        receipt["changed"] = json!(false);
        Ok(receipt)
    }

    /// Mark the workspace and append the event of the delete. From here on the
    /// request id is claimed, and who deleted the workspace is on record
    /// whatever happens next.
    async fn begin_delete(&self, mut workspace: Workspace) -> Result<Value, HandlerError> {
        let id = &workspace.key;
        if !workspace.discarded {
            return Err(HandlerError::Conflict(format!(
                "workspace '{id}' is not discarded, and delete erases only a discarded workspace"
            )));
        }
        // The counter moves in the transaction of each commit and retract, so
        // none is passed over. Asking the rows alone would read every decided
        // proposal, and those have no limit.
        if workspace.committed_proposals > 0
            && let Some(proposal) = self.a_committed_proposal(id).await?
        {
            return Err(HandlerError::Conflict(format!(
                "workspace '{id}' holds committed proposal '{proposal}', and delete erases no history behind rows in the graph"
            )));
        }
        let deleting = Deleting {
            event: self.call.key.clone(),
            entries_erased: 0,
            proposals_erased: 0,
            events_erased: 0,
        };
        let receipt = deleting.receipt(false);
        workspace.deleting = Some(deleting);
        self.finish(workspace, receipt).await
    }

    async fn a_committed_proposal(&self, workspace: &str) -> Result<Option<String>, HandlerError> {
        let found = self
            .aql(
                "FOR p IN @@proposals FILTER p.workspace == @workspace AND p.status == @status \
                 LIMIT 1 RETURN p._key",
                json!({
                    "@proposals": PROPOSALS, "workspace": workspace,
                    "status": ProposalStatus::Committed,
                }),
            )
            .await?;
        Ok(found.first().and_then(Value::as_str).map(str::to_owned))
    }

    /// Erase one batch of one collection and count it in the same transaction.
    /// When no row is left, end the delete.
    ///
    /// A new collection of workspace rows has to join this list, or a deleted
    /// workspace leaves its rows behind (s40).
    async fn erase_batch(
        &self,
        mut workspace: Workspace,
        mut deleting: Deleting,
    ) -> Result<Value, HandlerError> {
        let mut erased = 0;
        for (collection, batch, count) in [
            (ENTRIES, ERASE_ENTRIES, &mut deleting.entries_erased),
            (PROPOSALS, ERASE_PROPOSALS, &mut deleting.proposals_erased),
            (EVENTS, ERASE_EVENTS, &mut deleting.events_erased),
        ] {
            let counts = self
                .aql(
                    "LET erased = (FOR r IN @@collection \
                         FILTER r.workspace == @workspace AND r._key != @event \
                         LIMIT @batch REMOVE r IN @@collection RETURN 1) \
                     RETURN LENGTH(erased)",
                    json!({
                        "@collection": collection, "workspace": workspace.key,
                        "event": deleting.event, "batch": batch,
                    }),
                )
                .await?;
            erased = counts.first().and_then(Value::as_u64).ok_or_else(|| {
                db_error(ArangoError::Request(format!(
                    "{collection} returned no count of its erased rows"
                )))
            })?;
            *count += erased;
            if erased > 0 {
                break;
            }
        }
        if erased == 0 {
            return self.end_delete(&workspace, &deleting).await;
        }
        let receipt = workspace.receipt(true, deleting.receipt(false));
        workspace.deleting = Some(deleting);
        self.store_workspace(&workspace).await?;
        Ok(receipt)
    }

    /// Put the final receipt into the event of the delete, and remove the
    /// workspace row. The event is the only one left and none follows it, so
    /// its hash can be made again without breaking the chain.
    async fn end_delete(
        &self,
        workspace: &Workspace,
        deleting: &Deleting,
    ) -> Result<Value, HandlerError> {
        let mut event = self
            .row(EVENTS, &deleting.event)
            .await?
            .ok_or_else(|| missing(EVENTS, &deleting.event))?;
        let receipt = workspace.receipt(true, deleting.receipt(true));
        event["receipt"] = receipt.clone();
        event["event_hash"] = json!(event_hash(&event));
        self.replace(EVENTS, &deleting.event, &event).await?;
        self.aql(
            "REMOVE @key IN @@collection",
            json!({"@collection": WORKSPACES, "key": workspace.key}),
        )
        .await?;
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::super::mocks::*;
    use super::super::store::decide;
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::db::transaction::MAX_TRANSACTION_BYTES;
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
                "revision": 1, "created_ids": [note, link], "changed_ids": [],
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
        for (draft, created, changed) in [
            (edge(), json!([format!("notes_edges/{}", id())]), json!([])),
            (field_draft(), json!([]), json!([target()])),
        ] {
            let committed = held(
                draft.clone(),
                json!([]),
                json!({"status": "committed", "created_ids": created, "changed_ids": changed}),
            );
            let pending = held(draft, json!([]), json!({}));
            // Another commit landed before the look, or between it and the
            // lock. The answer stands for a discarded workspace too.
            for (looked, discarded) in [(&committed, false), (&committed, true), (&pending, false)]
            {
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
                        "revision": 1, "created_ids": created, "changed_ids": changed,
                    })
                );
                let seen = seen(&mut mock);
                assert_eq!(seen.contains(&"GET gharial".to_owned()), raced);
                assert_eq!(seen.last().unwrap(), "PUT transaction/123");
            }
        }
    }

    /// The note a field draft of these tests adds to.
    fn target() -> String {
        format!("notes_nodes/{WS}-p7")
    }

    fn field_draft() -> Value {
        json!({"kind": "field", "node": target(), "field": "is_not", "text": "a proof"})
    }

    /// What a field commit learns of the note's list.
    fn note_list(ours: bool, list: bool, held: u64) -> Reply {
        cursor(json!([{"ours": ours, "list": list, "held": held}]))
    }

    #[test]
    fn a_typed_note_row_holds_its_type() {
        let row = |draft| {
            let rows = graph_rows(&proposal(draft, json!([])), &person(), "t9").unwrap();
            rows.nodes[0].clone()
        };
        let typed = row(json!({"kind": "node", "label": "Claim", "type": "claim"}));
        assert_eq!(typed["type"], "claim");
        // Left out, and not null, when the draft has none.
        let plain = row(json!({"kind": "node", "label": "Claim"}));
        assert!(plain.get("type").is_none(), "{plain}");
    }

    #[test]
    fn a_field_commit_is_one_statement() {
        let mut draft = field_draft();
        draft["evidence"] = json!([entry(), format!("{WS}-2")]);
        let mut held = proposal(draft, json!([copy()]));
        let statement = |entry: Value| {
            json!({
                "text": "a proof", "entry": entry, "proposal": id(),
                "proposed_by": {"name": "reader", "role": "agent", "user": "laptop"},
                "committed_by": {"name": "laptop", "role": "person", "user": "laptop"},
            })
        };
        let written = |held: &Proposal| {
            let mut rows = graph_rows(held, &person(), "t9").unwrap();
            assert!(rows.nodes.is_empty() && rows.edges.is_empty());
            assert_eq!(rows.statements.len(), 1);
            rows.statements.remove(0)
        };
        let one = written(&held);
        assert_eq!((one.node, one.field), (target(), Field::IsNot));
        assert_eq!(one.row, statement(json!(entry())));
        // The highlight the proposal hangs on, wherever it is in the evidence.
        held.entry = Some(format!("{WS}-2"));
        assert_eq!(written(&held).row, statement(json!(format!("{WS}-2"))));
        // It cites nothing.
        let bare = proposal(field_draft(), json!([]));
        assert_eq!(written(&bare).row, statement(Value::Null));
    }

    #[tokio::test]
    async fn a_field_commit_adds_to_one_list_in_one_transaction() {
        let row = held(field_draft(), json!([]), json!({}));
        let mut mock = Mock::new(vec![
            not_found(1202),
            look(&row),
            graphs(),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
            live_workspace(),
            cursor(json!([target()])),
            note_list(true, true, 39),
            cursor(json!([target()])),
            cursor(json!([])),
            cursor(json!([])),
            stored_event("c1"),
            ended("committed"),
        ])
        .await;
        let receipt = decide(&mock.pool, commit(1)).await.unwrap();
        assert_eq!(
            receipt,
            json!({
                "workspace": WS, "sequence": 6, "changed": true, "proposal": id(),
                "revision": 1, "created_ids": [], "changed_ids": [target()],
            })
        );
        let sent = sent(&mut mock);
        let mut exclusive = own_collections().to_vec();
        exclusive.push("notes_nodes");
        assert_eq!(
            sent[3].1["collections"],
            json!({"exclusive": exclusive, "read": [], "allowImplicit": false})
        );
        // Two yes or no and a number: nothing of a row's own size comes back.
        assert_eq!(
            sent[8].1["query"],
            "FOR r IN @@collection FILTER r._key == @key LIMIT 1 LET statements = r[@field] \
             RETURN {ours: r._hades.source == \"workspace\" AND IS_STRING(r._hades.proposal), \
             list: statements == null OR IS_ARRAY(statements), \
             held: IS_ARRAY(statements) ? LENGTH(statements) : 0}"
        );
        let place = json!({
            "@collection": "notes_nodes", "key": format!("{WS}-p7"), "field": "is_not",
        });
        assert_eq!(sent[8].1["bindVars"], place);
        assert_eq!(
            sent[9].1["query"],
            "FOR r IN @@collection FILTER r._key == @key \
             UPDATE r WITH {[@field]: PUSH(IS_ARRAY(r[@field]) ? r[@field] : [], @statement)} \
             IN @@collection RETURN NEW._id"
        );
        let mut bind = place;
        bind["statement"] = json!({
            "text": "a proof", "entry": null, "proposal": id(),
            "proposed_by": caller(), "committed_by": caller(),
        });
        assert_eq!(sent[9].1["bindVars"], bind);
        let decided = &sent[10].1["bindVars"]["row"];
        assert_eq!(
            (
                &decided["status"],
                &decided["created_ids"],
                &decided["changed_ids"]
            ),
            (&json!("committed"), &json!([]), &json!([target()]))
        );
        assert_eq!(sent[11].1["bindVars"]["row"]["committed_proposals"], 1);
        assert_eq!(sent[12].1[0]["receipt"], receipt);
    }

    #[tokio::test]
    async fn a_field_commit_refuses_a_note_it_may_not_add_to() {
        let row = || held(field_draft(), json!([]), json!({}));
        let note = target();
        let full =
            format!("the is_not list of note '{note}' holds 40 statements, the most it can hold");
        for (list, message) in [
            (
                // The note's origin answers before its list.
                note_list(false, false, 0),
                format!(
                    "note '{note}' was not made by a workspace commit, and a field draft adds a statement only to one that was"
                ),
            ),
            (
                note_list(true, false, 0),
                format!(
                    "the is_not field of note '{note}' is not a list, and a statement is held only in a list"
                ),
            ),
            (note_list(true, true, 40), full.clone()),
            // Somebody else wrote past the limit.
            (note_list(true, true, 41), full),
        ] {
            let answers = vec![live_workspace(), cursor(json!([note])), list];
            refused_inside(row(), answers, &message).await;
        }
        refused_inside(
            row(),
            vec![live_workspace(), cursor(json!([]))],
            &format!(
                "proposal '{}' names '{note}' in draft.node, and this database no longer holds that row",
                id()
            ),
        )
        .await;
    }

    /// The note answered the read and not the update.
    #[tokio::test]
    async fn a_statement_that_was_not_stored_aborts_the_commit() {
        let row = held(field_draft(), json!([]), json!({}));
        let mut mock = Mock::new(vec![
            not_found(1202),
            look(&row),
            graphs(),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
            live_workspace(),
            cursor(json!([target()])),
            note_list(true, true, 0),
            cursor(json!([])),
            ended("aborted"),
        ])
        .await;
        let error = decide(&mock.pool, commit(1)).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("notes_nodes did not store a statement"),
            "{error}"
        );
        assert_eq!(seen(&mut mock).last().unwrap(), "DELETE transaction/123");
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
                !["INSERT", "REPLACE", "UPDATE"]
                    .iter()
                    .any(|write| statement.contains(write)),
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

    fn event_key(request_id: &str) -> String {
        record_hash(&json!([caller().name, request_id]))
    }

    /// The reply to the insert of a call's event.
    fn stored_event(request_id: &str) -> Reply {
        Reply::page(json!([{"_key": event_key(request_id)}]))
    }

    /// The four collections every decision declares.
    fn own_collections() -> [&'static str; 4] {
        [WORKSPACES, ENTRIES, EVENTS, PROPOSALS]
    }

    fn decline(reason: Value) -> DecideRequest {
        decision(
            "d1",
            json!({"op": "decline", "proposal": id(), "revision": 1, "reason": reason}),
        )
    }

    #[tokio::test]
    async fn a_decline_stores_who_and_why_and_touches_no_graph() {
        let mut mock = Mock::new(vec![
            begun(),
            cursor(json!([])),
            cursor(json!([held(edge(), json!([]), json!({}))])),
            live_workspace(),
            cursor(json!([])),
            cursor(json!([])),
            stored_event("d1"),
            ended("committed"),
        ])
        .await;
        assert_eq!(
            decide(&mock.pool, decline(json!("not shown")))
                .await
                .unwrap(),
            json!({
                "workspace": WS, "sequence": 6, "changed": true, "proposal": id(), "revision": 1,
            })
        );
        let sent = sent(&mut mock);
        assert_eq!(
            sent[0].1["collections"],
            json!({"exclusive": own_collections(), "read": [], "allowImplicit": false})
        );
        let at = &sent[4].1["bindVars"]["row"]["decided_at"];
        assert!(at.is_string());
        let declined = json!({
            "status": "declined", "decided_by": caller(), "decided_at": at, "reason": "not shown",
        });
        assert_eq!(
            sent[4].1["bindVars"],
            json!({
                "@collection": PROPOSALS, "key": id(),
                "row": held(edge(), json!([]), declined),
            })
        );
        let workspace = &sent[5].1["bindVars"]["row"];
        assert_eq!(
            (
                &workspace["pending_proposals"],
                &workspace["committed_proposals"]
            ),
            (&json!(0), &json!(0))
        );
    }

    #[tokio::test]
    async fn a_second_decline_keeps_the_first_reason() {
        let declined = held(
            edge(),
            json!([]),
            json!({"status": "declined", "reason": "the first"}),
        );
        // The answer stands for a discarded workspace too. The fixture has no
        // reply for a write, so one would fail the call.
        for discarded in [false, true] {
            let mock = Mock::new(vec![
                begun(),
                cursor(json!([])),
                cursor(json!([declined])),
                cursor(json!([workspace_row(json!({"discarded": discarded}))])),
                ended("committed"),
            ])
            .await;
            assert_eq!(
                decide(&mock.pool, decline(json!("another"))).await.unwrap(),
                json!({
                    "workspace": WS, "sequence": 5, "changed": false, "proposal": id(),
                    "revision": 1,
                })
            );
        }
    }

    #[tokio::test]
    async fn a_decline_takes_a_pending_proposal_at_the_revision_it_names() {
        let id = id();
        let closed = json!({"discarded": true});
        for (fields, workspace, message) in [
            (
                json!({"revision": 2}),
                json!({}),
                format!("proposal '{id}' is at revision 2, not 1"),
            ),
            (
                json!({"status": "committed"}),
                json!({}),
                format!("proposal '{id}' is committed, and decline takes a pending proposal"),
            ),
            (
                json!({"status": "declined", "revision": 2}),
                json!({}),
                format!("proposal '{id}' is declined, and decline takes a pending proposal"),
            ),
            (
                json!({}),
                closed,
                format!("workspace '{WS}' is discarded and takes no write until it is restored"),
            ),
        ] {
            let mut mock = Mock::new(vec![
                begun(),
                cursor(json!([])),
                cursor(json!([held(edge(), json!([]), fields)])),
                cursor(json!([workspace_row(workspace)])),
                ended("aborted"),
            ])
            .await;
            conflict(decide(&mock.pool, decline(Value::Null)).await, &message);
            assert_eq!(seen(&mut mock).last().unwrap(), "DELETE transaction/123");
        }
    }

    fn retract() -> DecideRequest {
        decision(
            "x1",
            json!({"op": "retract", "proposal": id(), "revision": 1}),
        )
    }

    fn note_row() -> String {
        format!("notes_nodes/{}", id())
    }

    fn link_row() -> String {
        format!("notes_edges/{}-l1", id())
    }

    /// A committed note with one link, `fields` in place of its own.
    fn committed_note(fields: Value) -> Value {
        let mut row = held(
            cited_note(),
            json!([copy()]),
            json!({"status": "committed", "created_ids": [note_row(), link_row()]}),
        );
        row.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        row
    }

    fn collections(rows: Value) -> Reply {
        Reply::page(json!({"result": rows}))
    }

    /// The listing of a database with one edge collection beside the graph's.
    fn listed() -> Reply {
        collections(json!([
            {"name": "notes_nodes", "type": 2}, {"name": "documents", "type": 2},
            {"name": "_system_edges", "type": 3}, {"name": "other_edges", "type": 3},
            {"name": "notes_edges", "type": 3},
        ]))
    }

    fn committed_workspace() -> Reply {
        let counts = json!({"pending_proposals": 0, "committed_proposals": 1});
        cursor(json!([workspace_row(counts)]))
    }

    /// A row the retract asked for, and whether it holds the stamp.
    fn stamped(key: &str, ours: bool) -> Reply {
        cursor(json!([{"key": key, "ours": ours}]))
    }

    /// The replies of a retract up to its first statement on the graph.
    fn retract_begun() -> Vec<Reply> {
        let row = committed_note(json!({}));
        vec![
            not_found(1202),
            look(&row),
            listed(),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
            committed_workspace(),
        ]
    }

    #[tokio::test]
    async fn a_retract_removes_its_rows_in_one_transaction() {
        let none = || cursor(json!([]));
        let mut replies = retract_begun();
        replies.extend([
            stamped(&format!("{}-l1", id()), true),
            stamped(&id(), true),
            own_lists(),
            none(),
            none(),
            none(),
            none(),
            none(),
            none(),
            stored_event("x1"),
            ended("committed"),
        ]);
        let mut mock = Mock::new(replies).await;
        let receipt = decide(&mock.pool, retract()).await.unwrap();
        assert_eq!(
            receipt,
            json!({
                "workspace": WS, "sequence": 6, "changed": true, "proposal": id(), "revision": 1,
                "removed_ids": [link_row(), note_row()], "changed_ids": [], "already_gone": [],
            })
        );

        let sent = sent(&mut mock);
        assert_eq!(sent[2].0, "GET collection");
        let mut exclusive = own_collections().to_vec();
        exclusive.extend(["notes_nodes", "notes_edges"]);
        assert_eq!(
            sent[3].1["collections"],
            json!({"exclusive": exclusive, "read": ["other_edges"], "allowImplicit": false})
        );
        // An id and a yes or no: nothing of a row's own size comes back.
        for (n, collection, key) in [
            (7, "notes_edges", format!("{}-l1", id())),
            (8, "notes_nodes", id()),
        ] {
            assert_eq!(
                sent[n].1["query"],
                "FOR r IN @@collection FILTER r._key IN @keys \
                 RETURN {key: r._key, ours: r._hades.source == \"workspace\" \
                 AND r._hades.proposal == @proposal}"
            );
            assert_eq!(
                sent[n].1["bindVars"],
                json!({"@collection": collection, "keys": [key], "proposal": id()})
            );
        }
        // Whose statements the note holds, asked with no row of the note read.
        assert_eq!(
            sent[9].1["query"],
            "FOR r IN @@collection FILTER r._key IN @keys FOR field IN @fields \
             LET statements = r[field] \
             RETURN {note: r._id, field, list: statements == null OR IS_ARRAY(statements), \
             other: FIRST(statements[* \
             FILTER CURRENT.proposal != null AND CURRENT.proposal != @proposal \
             LIMIT 1 RETURN LEFT(TO_STRING(CURRENT.proposal), 64)])}"
        );
        assert_eq!(
            sent[9].1["bindVars"],
            json!({
                "@collection": "notes_nodes", "keys": [id()], "fields": ["is", "is_not"],
                "proposal": id(),
            })
        );
        for (n, collection) in [(10, "notes_edges"), (11, "other_edges")] {
            assert_eq!(
                sent[n].1["query"],
                "FOR e IN @@edges FILTER (e._from IN @rows OR e._to IN @rows) \
                 AND e._id NOT IN @own LIMIT 1 \
                 RETURN {edge: e._id, row: e._to IN @rows ? e._to : e._from}"
            );
            assert_eq!(
                sent[n].1["bindVars"],
                json!({
                    "@edges": collection, "rows": [link_row(), note_row()],
                    "own": [note_row(), link_row()],
                })
            );
        }
        for (n, collection, key) in [
            (12, "notes_edges", format!("{}-l1", id())),
            (13, "notes_nodes", id()),
        ] {
            assert_eq!(
                sent[n].1["query"],
                "FOR key IN @keys REMOVE key IN @@collection"
            );
            assert_eq!(
                sent[n].1["bindVars"],
                json!({"@collection": collection, "keys": [key]})
            );
        }
        let at = &sent[14].1["bindVars"]["row"]["retracted_at"];
        assert!(at.is_string());
        assert_eq!(
            sent[14].1["bindVars"]["row"],
            committed_note(json!({
                "status": "retracted", "retracted_by": caller(), "retracted_at": at,
            }))
        );
        assert_eq!(sent[15].1["bindVars"]["row"]["committed_proposals"], 0);
        assert_eq!(sent[16].1[0]["receipt"], receipt);
    }

    /// The retract's look at the two lists of the note.
    fn lists(is: Value, is_not: Value) -> Reply {
        let one = |field: &str, seen: Value| {
            json!({
                "note": note_row(), "field": field, "list": seen["list"], "other": seen["other"],
            })
        };
        cursor(json!([one("is", is), one("is_not", is_not)]))
    }

    /// Two lists with no statement of another proposal.
    fn own_lists() -> Reply {
        let own = || json!({"list": true, "other": null});
        lists(own(), own())
    }

    #[tokio::test]
    async fn a_field_retract_takes_its_statement_out() {
        let row = held(
            field_draft(),
            json!([]),
            json!({"status": "committed", "changed_ids": [target()]}),
        );
        let found = |list: bool, held: bool| cursor(json!([{"list": list, "held": held}]));
        let begin = |listing: Reply| {
            vec![
                not_found(1202),
                look(&row),
                listing,
                begun(),
                cursor(json!([])),
                cursor(json!([row])),
                committed_workspace(),
            ]
        };
        let end = || {
            vec![
                cursor(json!([])),
                cursor(json!([])),
                stored_event("x1"),
                ended("committed"),
            ]
        };
        let receipt = |changed: Value, gone: Value| {
            json!({
                "workspace": WS, "sequence": 6, "changed": true, "proposal": id(), "revision": 1,
                "removed_ids": [], "changed_ids": changed, "already_gone": gone,
            })
        };

        let mut replies = begin(listed());
        replies.extend([found(true, true), cursor(json!([target()]))]);
        replies.extend(end());
        let mut mock = Mock::new(replies).await;
        assert_eq!(
            decide(&mock.pool, retract()).await.unwrap(),
            receipt(json!([target()]), json!([]))
        );
        let sent = sent(&mut mock);
        // Only the notes: no edge is written, and none can hold a statement.
        let mut exclusive = own_collections().to_vec();
        exclusive.push("notes_nodes");
        assert_eq!(
            sent[3].1["collections"],
            json!({"exclusive": exclusive, "read": [], "allowImplicit": false})
        );
        assert_eq!(
            sent[7].1["query"],
            "FOR r IN @@collection FILTER r._key == @key LIMIT 1 LET statements = r[@field] \
             RETURN {list: statements == null OR IS_ARRAY(statements), \
             held: LENGTH(statements[* FILTER CURRENT.proposal == @proposal]) > 0}"
        );
        assert_eq!(
            sent[8].1["query"],
            "FOR r IN @@collection FILTER r._key == @key \
             UPDATE r WITH {[@field]: r[@field][* FILTER CURRENT.proposal != @proposal]} \
             IN @@collection RETURN NEW._id"
        );
        for n in [7, 8] {
            assert_eq!(
                sent[n].1["bindVars"],
                json!({
                    "@collection": "notes_nodes", "key": format!("{WS}-p7"), "field": "is_not",
                    "proposal": id(),
                })
            );
        }
        assert_eq!(sent[9].1["bindVars"]["row"]["status"], "retracted");
        assert_eq!(sent[10].1["bindVars"]["row"]["committed_proposals"], 0);

        // The statement is gone, the note is gone, the graph is gone.
        let dropped = collections(json!([{"name": "documents", "type": 2}]));
        for (listing, answer) in [
            (listed(), Some(found(true, false))),
            (listed(), Some(cursor(json!([])))),
            (dropped, None),
        ] {
            let mut replies = begin(listing);
            replies.extend(answer);
            replies.extend(end());
            let mock = Mock::new(replies).await;
            assert_eq!(
                decide(&mock.pool, retract()).await.unwrap(),
                receipt(json!([]), json!([target()]))
            );
        }

        let mut replies = begin(listed());
        replies.extend([found(false, false), ended("aborted")]);
        let mut mock = Mock::new(replies).await;
        conflict(
            decide(&mock.pool, retract()).await,
            &format!(
                "the is_not field of note '{}' is not a list, and a statement is held only in a list",
                target()
            ),
        );
        assert_eq!(seen(&mut mock).last().unwrap(), "DELETE transaction/123");
    }

    #[tokio::test]
    async fn a_retract_refuses_before_it_writes() {
        let link = || stamped(&format!("{}-l1", id()), true);
        let stamp = |row: String| {
            format!(
                "row '{row}' no longer carries the stamp of proposal '{}', and retract removes only rows that do",
                id()
            )
        };
        let own = || json!({"list": true, "other": null});
        let theirs = json!({"list": true, "other": format!("{WS}-p9")});
        let held_by_other = format!(
            "note '{}' holds a statement of proposal '{WS}-p9', and retract removes no note that another proposal added to",
            note_row()
        );
        let other = cursor(json!([{"edge": "other_edges/e", "row": note_row()}]));
        for (answers, message) in [
            (
                vec![stamped(&format!("{}-l1", id()), false)],
                stamp(link_row()),
            ),
            (vec![link(), stamped(&id(), false)], stamp(note_row())),
            (
                vec![link(), stamped(&id(), true), lists(own(), theirs.clone())],
                held_by_other.clone(),
            ),
            (
                vec![link(), stamped(&id(), true), lists(theirs, own())],
                held_by_other,
            ),
            (
                vec![
                    link(),
                    stamped(&id(), true),
                    lists(own(), json!({"list": false, "other": null})),
                ],
                format!(
                    "the is_not field of note '{}' is not a list, and a statement is held only in a list",
                    note_row()
                ),
            ),
            (
                vec![
                    link(),
                    stamped(&id(), true),
                    own_lists(),
                    cursor(json!([])),
                    other,
                ],
                format!(
                    "edge 'other_edges/e' ends at '{}', and retract removes no row that another edge ends at",
                    note_row()
                ),
            ),
        ] {
            let mut replies = retract_begun();
            replies.extend(answers);
            replies.push(ended("aborted"));
            let mut mock = Mock::new(replies).await;
            conflict(decide(&mock.pool, retract()).await, &message);
            let sent = sent(&mut mock);
            assert_eq!(sent.last().unwrap().0, "DELETE transaction/123");
            for (_, body) in &sent {
                let statement = body["query"].as_str().unwrap_or_default();
                assert!(
                    !statement.contains("REMOVE") && !statement.contains("REPLACE"),
                    "{statement}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_row_that_is_gone_is_passed_over_and_named() {
        let none = || cursor(json!([]));
        let mut replies = retract_begun();
        replies.extend([
            stamped(&format!("{}-l1", id()), true),
            none(),
            none(),
            none(),
            none(),
            none(),
            none(),
            stored_event("x1"),
            ended("committed"),
        ]);
        let mock = Mock::new(replies).await;
        let receipt = decide(&mock.pool, retract()).await.unwrap();
        assert_eq!(receipt["removed_ids"], json!([link_row()]));
        assert_eq!(receipt["already_gone"], json!([note_row()]));
        assert_eq!(receipt["changed"], true);
    }

    /// The graph and its collections were dropped. The retract asks for neither.
    #[tokio::test]
    async fn a_dropped_graph_does_not_hold_a_retract() {
        let row = committed_note(json!({}));
        let mut mock = Mock::new(vec![
            not_found(1202),
            look(&row),
            collections(json!([{"name": "documents", "type": 2}])),
            begun(),
            cursor(json!([])),
            cursor(json!([row])),
            committed_workspace(),
            cursor(json!([])),
            cursor(json!([])),
            stored_event("x1"),
            ended("committed"),
        ])
        .await;
        let receipt = decide(&mock.pool, retract()).await.unwrap();
        assert_eq!(receipt["removed_ids"], json!([]));
        assert_eq!(receipt["already_gone"], json!([note_row(), link_row()]));
        let sent = sent(&mut mock);
        assert_eq!(
            sent[3].1["collections"],
            json!({"exclusive": own_collections(), "read": [], "allowImplicit": false})
        );
    }

    #[tokio::test]
    async fn a_look_that_refuses_a_retract_opens_no_transaction() {
        let id = id();
        for (fields, message) in [
            (
                json!({"status": "pending"}),
                format!("proposal '{id}' is pending, and retract takes a committed proposal"),
            ),
            (
                json!({"status": "declined"}),
                format!("proposal '{id}' is declined, and retract takes a committed proposal"),
            ),
            (
                json!({"revision": 2}),
                format!("proposal '{id}' is at revision 2, not 1"),
            ),
        ] {
            let row = committed_note(fields);
            let mut mock = Mock::new(vec![not_found(1202), look(&row)]).await;
            conflict(decide(&mock.pool, retract()).await, &message);
            assert_eq!(seen(&mut mock), [REPLAY, "POST cursor"]);
        }
        let mock = Mock::new(vec![not_found(1202), cursor(json!([]))]).await;
        absent(decide(&mock.pool, retract()).await, PROPOSALS, &id);
    }

    #[tokio::test]
    async fn a_second_retract_answers_what_is_gone_and_writes_nothing() {
        let committed = committed_note(json!({}));
        let retracted = committed_note(json!({"status": "retracted"}));
        // Another retract landed before the look, or between it and the lock.
        for (looked, discarded) in [(&retracted, false), (&retracted, true), (&committed, false)] {
            let raced = looked["status"] == "committed";
            let mut replies = vec![not_found(1202), look(looked)];
            if raced {
                replies.push(listed());
            }
            replies.extend([
                begun(),
                cursor(json!([])),
                cursor(json!([retracted])),
                cursor(json!([workspace_row(json!({"discarded": discarded}))])),
                ended("committed"),
            ]);
            let mock = Mock::new(replies).await;
            assert_eq!(
                decide(&mock.pool, retract()).await.unwrap(),
                json!({
                    "workspace": WS, "sequence": 5, "changed": false, "proposal": id(),
                    "revision": 1, "removed_ids": [], "changed_ids": [],
                    "already_gone": [note_row(), link_row()],
                })
            );
        }
    }

    #[tokio::test]
    async fn the_collection_listing_of_a_retract_is_bounded() {
        let wide = collections(json!([{"name": "x".repeat(4 * 1024 * 1024), "type": 3}]));
        let row = committed_note(json!({}));
        let mock = Mock::new(vec![not_found(1202), look(&row), wide]).await;
        let error = decide(&mock.pool, retract()).await.unwrap_err();
        assert!(
            error.to_string().contains("response body rejected"),
            "{error}"
        );
    }

    fn erase(request_id: &str) -> DecideRequest {
        decision(request_id, json!({"op": "delete", "workspace": WS}))
    }

    /// The workspace while the delete `e1` runs, with the counts so far.
    fn being_deleted(entries: u64, proposals: u64, events: u64) -> Value {
        workspace_row(json!({
            "discarded": true, "event_seq": 6,
            "deleting": {
                "event": event_key("e1"), "entries_erased": entries,
                "proposals_erased": proposals, "events_erased": events,
            },
        }))
    }

    fn delete_receipt(entries: u64, proposals: u64, events: u64, finished: bool) -> Value {
        json!({
            "workspace": WS, "sequence": 6, "changed": true, "entries_erased": entries,
            "proposals_erased": proposals, "events_erased": events, "finished": finished,
        })
    }

    /// The stored event of the delete `e1`.
    fn delete_event(receipt: Value) -> Value {
        let request = erase("e1");
        json!({
            "_key": event_key("e1"), "workspace": WS, "sequence": 6, "operation": "delete",
            "request_hash": record_hash(&json!({"request": request, "caller": request.caller})),
            "receipt": receipt, "previous_hash": "h", "event_hash": "before",
        })
    }

    /// The transaction that marks the workspace.
    fn begin_step() -> Vec<Reply> {
        vec![
            begun(),
            cursor(json!([])),
            cursor(json!([workspace_row(json!({"discarded": true}))])),
            cursor(json!([])),
            stored_event("e1"),
            ended("committed"),
        ]
    }

    /// A transaction that finds `event` and the workspace `row`, and whose
    /// erases answer with `counts`.
    fn batch_step(event: Value, row: Value, counts: &[u64]) -> Vec<Reply> {
        let mut replies = vec![begun(), cursor(event), cursor(json!([row]))];
        replies.extend(counts.iter().map(|n| cursor(json!([n]))));
        replies.extend([cursor(json!([])), ended("committed")]);
        replies
    }

    /// The transaction that finds no row left.
    fn end_step(event: Value, row: Value) -> Vec<Reply> {
        let none = || cursor(json!([]));
        vec![
            begun(),
            cursor(event),
            cursor(json!([row])),
            cursor(json!([0])),
            cursor(json!([0])),
            cursor(json!([0])),
            cursor(json!([delete_event(delete_receipt(0, 0, 0, false))])),
            none(),
            none(),
            ended("committed"),
        ]
    }

    /// What each batch asked to erase from, in order.
    fn erased_from(sent: &[(String, Value)]) -> Vec<&str> {
        sent.iter()
            .filter(|(_, body)| {
                let statement = body["query"].as_str().unwrap_or_default();
                statement.starts_with("LET erased")
            })
            .map(|(_, body)| body["bindVars"]["@collection"].as_str().unwrap())
            .collect()
    }

    #[tokio::test]
    async fn a_delete_marks_the_workspace_then_erases_then_ends() {
        let claim = || json!([delete_event(delete_receipt(0, 0, 0, false))]);
        let mut replies = begin_step();
        replies.extend(batch_step(claim(), being_deleted(0, 0, 0), &[1_000]));
        replies.extend(batch_step(claim(), being_deleted(1_000, 0, 0), &[0, 3]));
        replies.extend(batch_step(claim(), being_deleted(1_000, 3, 0), &[0, 0, 5]));
        replies.extend(end_step(claim(), being_deleted(1_000, 3, 5)));
        let mut mock = Mock::new(replies).await;
        let receipt = decide(&mock.pool, erase("e1")).await.unwrap();
        assert_eq!(receipt, delete_receipt(1_000, 3, 5, true));

        let sent = sent(&mut mock);
        let begins: Vec<&Value> = sent
            .iter()
            .filter(|(name, _)| name == "POST transaction/begin")
            .map(|(_, body)| body)
            .collect();
        assert_eq!(begins.len(), 5);
        for begin in begins {
            assert_eq!(
                begin["collections"],
                json!({"exclusive": own_collections(), "read": [], "allowImplicit": false})
            );
            assert_eq!(begin["maxTransactionSize"], 32 * 1024 * 1024);
        }

        // The mark and the event that claims the request id.
        let marked = &sent[3].1["bindVars"]["row"];
        assert_eq!(marked["deleting"], being_deleted(0, 0, 0)["deleting"]);
        assert_eq!(sent[4].1[0]["receipt"], delete_receipt(0, 0, 0, false));
        // The first batch, and its count on the row in the same transaction.
        assert_eq!(
            sent[9].1["query"],
            "LET erased = (FOR r IN @@collection \
             FILTER r.workspace == @workspace AND r._key != @event \
             LIMIT @batch REMOVE r IN @@collection RETURN 1) RETURN LENGTH(erased)"
        );
        assert_eq!(
            sent[9].1["bindVars"],
            json!({
                "@collection": ENTRIES, "workspace": WS, "event": event_key("e1"), "batch": 1_000,
            })
        );
        assert_eq!(
            sent[10].1["bindVars"]["row"]["deleting"],
            being_deleted(1_000, 0, 0)["deleting"]
        );
        assert_eq!(
            erased_from(&sent),
            [
                ENTRIES, ENTRIES, PROPOSALS, ENTRIES, PROPOSALS, EVENTS, ENTRIES, PROPOSALS,
                EVENTS,
            ]
        );

        // The end: the final receipt in the event, sealed over the same place
        // in the chain, and then the row goes.
        let [.., (_, replaced), (_, removed), _] = &sent[..] else {
            panic!("too few requests");
        };
        let event = &replaced["bindVars"]["row"];
        assert_eq!(event["receipt"], receipt);
        assert_eq!(event["event_hash"], event_hash(event));
        assert_eq!(
            (&event["sequence"], &event["previous_hash"]),
            (&json!(6), &json!("h"))
        );
        assert_eq!(removed["query"], "REMOVE @key IN @@collection");
        assert_eq!(
            removed["bindVars"],
            json!({"@collection": WORKSPACES, "key": WS})
        );
    }

    /// A call out of time still erases a batch, so a repeat always comes to an
    /// end. With no time at all it stops after that one.
    #[tokio::test]
    async fn every_call_erases_at_least_one_batch() {
        let claim = || json!([delete_event(delete_receipt(0, 0, 0, false))]);
        let mut first = begin_step();
        first.extend(batch_step(claim(), being_deleted(0, 0, 0), &[1_000]));
        let mut second = batch_step(claim(), being_deleted(1_000, 0, 0), &[1_000]);
        second.extend(batch_step(claim(), being_deleted(2_000, 0, 0), &[1_000]));
        for (replies, entries) in [(first, 1_000), (second, 3_000)] {
            let mut mock = Mock::new(replies).await;
            let request = erase("e1");
            let call = Call::new(
                &request,
                &request.request_id,
                None,
                "delete",
                request.caller.as_ref(),
            )
            .unwrap();
            let limit = MAX_TRANSACTION_BYTES;
            let receipt = delete(&mock.pool, call, WS, limit, Duration::ZERO)
                .await
                .unwrap();
            assert_eq!(receipt, delete_receipt(entries, 0, 0, false));
            assert_eq!(seen(&mut mock).last().unwrap(), "PUT transaction/123");
        }
    }

    #[tokio::test]
    async fn the_event_of_a_delete_answers_only_once_the_delete_ended() {
        let begun_event = delete_event(delete_receipt(0, 0, 0, false));
        let one = |event: Value, end: &str| vec![begun(), cursor(json!([event])), ended(end)];

        // Ended: the first result, and nothing else is read.
        let last = delete_receipt(4, 0, 6, true);
        let mock = Mock::new(one(delete_event(last.clone()), "committed")).await;
        assert_eq!(decide(&mock.pool, erase("e1")).await.unwrap(), last);

        // Another payload under a claimed id, whether that delete ended or not.
        let mut other = begun_event.clone();
        other["request_hash"] = json!("another");
        let mut mock = Mock::new(one(other, "aborted")).await;
        conflict(
            decide(&mock.pool, erase("e1")).await,
            "request_id 'e1' was used by this credential with a different payload",
        );
        assert_eq!(seen(&mut mock).last().unwrap(), "DELETE transaction/123");

        // Not ended: the same request goes on, and so does a new one, which
        // leaves the first one's event alone.
        for (request_id, found) in [("e1", json!([begun_event])), ("e2", json!([]))] {
            let mut replies = batch_step(found.clone(), being_deleted(7, 0, 0), &[0, 0, 2]);
            replies.extend(end_step(found, being_deleted(7, 0, 2)));
            let mut mock = Mock::new(replies).await;
            assert_eq!(
                decide(&mock.pool, erase(request_id)).await.unwrap(),
                delete_receipt(7, 0, 2, true)
            );
            let sent = sent(&mut mock);
            assert!(
                sent.iter()
                    .all(|(name, _)| !name.starts_with("POST document"))
            );
            assert_eq!(sent[5].1["bindVars"]["event"], event_key("e1"));
        }
    }

    #[tokio::test]
    async fn a_workspace_that_is_gone_is_told_apart_from_one_that_never_was() {
        let last = delete_receipt(4, 1, 6, true);
        for (found, ended_as) in [(json!([last]), "committed"), (json!([]), "aborted")] {
            let mock = Mock::new(vec![
                begun(),
                cursor(json!([])),
                cursor(json!([])),
                cursor(found.clone()),
                ended(ended_as),
            ])
            .await;
            let result = decide(&mock.pool, erase("e2")).await;
            if found == json!([]) {
                absent(result, WORKSPACES, WS);
            } else {
                let mut expected = last.clone();
                expected["changed"] = json!(false);
                assert_eq!(result.unwrap(), expected);
            }
        }
    }

    #[tokio::test]
    async fn a_delete_that_may_not_begin_marks_nothing() {
        let held = json!({"discarded": true, "committed_proposals": 1});
        for (row, found, message) in [
            (
                json!({}),
                None,
                format!(
                    "workspace '{WS}' is not discarded, and delete erases only a discarded workspace"
                ),
            ),
            (
                held,
                Some(cursor(json!([id()]))),
                format!(
                    "workspace '{WS}' holds committed proposal '{}', and delete erases no history behind rows in the graph",
                    id()
                ),
            ),
        ] {
            let mut replies = vec![
                begun(),
                cursor(json!([])),
                cursor(json!([workspace_row(row)])),
            ];
            replies.extend(found);
            replies.push(ended("aborted"));
            let mut mock = Mock::new(replies).await;
            conflict(decide(&mock.pool, erase("e1")).await, &message);
            let sent = sent(&mut mock);
            assert_eq!(sent.last().unwrap().0, "DELETE transaction/123");
            assert!(sent.iter().all(|(_, body)| {
                !body["query"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("REPLACE")
            }));
        }
    }

    #[tokio::test]
    async fn a_workspace_being_deleted_refuses_every_other_change() {
        let message = format!(
            "workspace '{WS}' is being deleted and takes no other write. Another delete of it continues where the last one stopped"
        );
        for operation in [
            json!({"op": "rename", "workspace": WS, "name": "m"}),
            json!({"op": "discard", "workspace": WS}),
            json!({"op": "restore", "workspace": WS}),
        ] {
            let mock = Mock::new(vec![
                begun(),
                cursor(json!([])),
                cursor(json!([being_deleted(0, 0, 0)])),
                ended("aborted"),
            ])
            .await;
            conflict(send(&mock.pool, operation).await, &message);
        }
    }
}

//! The draft a proposal holds, and its shape checks (g8).
//!
//! `check` reads no database: whether an end or an evidence entry exists is
//! the store's question. The structs refuse unknown fields, so a draft cannot
//! name a key, a stamp or an author. Those come from HADES at commit.

use serde::{Deserialize, Serialize};

use super::model::{check_entry_id, check_text, invalid, is_name_byte};
use crate::dispatch::{HandlerError, kg_endpoint, kg_names};
use crate::palette::Field;

pub const DEFAULT_GRAPH: &str = "notes";
pub const MAX_DRAFT_BYTES: usize = 64 * 1024;
pub const MAX_EVIDENCE: usize = 10;
pub const MAX_LINKS: usize = 10;
pub const MAX_STATEMENTS: usize = 20;
/// Statements in one list of a committed note, its own and those that `field`
/// commits added (s53).
pub const MAX_NOTE_STATEMENTS: usize = 40;
/// A statement, a rationale, a decline reason, a link's text.
pub const MAX_LINE_BYTES: usize = 2_000;
pub const MAX_NODE_LABEL_BYTES: usize = 200;
pub const MAX_RELATION_BYTES: usize = 64;
pub const MAX_TYPE_BYTES: usize = 64;

/// What a proposal would write. Tagged by kind, and open: a later goal adds a
/// variant and one arm in each method here and in `decide.rs` (g8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Draft {
    Node(NodeDraft),
    Edge(EdgeDraft),
    Field(FieldDraft),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeDraft {
    #[serde(default = "default_graph")]
    pub graph: String,
    pub label: String,
    /// Left out when absent, so a draft without one is stored, and compared by
    /// a revise, as before this field (s53).
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub note_type: Option<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub is: Vec<DraftStatement>,
    #[serde(default)]
    pub is_not: Vec<DraftStatement>,
    #[serde(default)]
    pub evidence: Vec<String>,
    #[serde(default)]
    pub links: Vec<DraftLink>,
    #[serde(default)]
    pub inferred: bool,
    #[serde(default)]
    pub rationale: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeDraft {
    #[serde(default = "default_graph")]
    pub graph: String,
    pub from: String,
    pub to: String,
    pub relation: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub evidence: Vec<String>,
    #[serde(default)]
    pub inferred: bool,
    #[serde(default)]
    pub rationale: Option<String>,
}

/// One statement for a note that a workspace commit made. It is the one draft
/// whose commit changes a row in place of writing one (s53).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldDraft {
    #[serde(default = "default_graph")]
    pub graph: String,
    /// The committed note, as `NAME_nodes/KEY`.
    pub node: String,
    pub field: Field,
    pub text: String,
    #[serde(default)]
    pub evidence: Vec<String>,
}

// The doc comments on the fields of `DraftStatement` and `DraftLink` become
// schema descriptions that agents read over MCP, so they are written in the
// catalog voice of docs/model-operation-vocabulary.md.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DraftStatement {
    /// One statement about the note, 1 to 2000 bytes.
    pub text: String,
    /// The id of the evidence entry the statement came from, when there is one.
    #[serde(default)]
    pub entry: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DraftLink {
    /// The row the edge ends at, as collection/key: a node of the same graph, a document or a code file.
    pub to: String,
    /// The relation, 1 to 64 letters, digits, underscores or hyphens.
    pub relation: String,
    /// Text held on the edge, at most 2000 bytes.
    #[serde(default)]
    pub text: String,
}

fn default_graph() -> String {
    DEFAULT_GRAPH.into()
}

impl Draft {
    /// The draft's wire tag.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Node(_) => "node",
            Self::Edge(_) => "edge",
            Self::Field(_) => "field",
        }
    }

    /// The authored graph the draft is for.
    pub fn graph(&self) -> &str {
        match self {
            Self::Node(node) => &node.graph,
            Self::Edge(edge) => &edge.graph,
            Self::Field(field) => &field.graph,
        }
    }

    pub fn evidence(&self) -> &[String] {
        match self {
            Self::Node(node) => &node.evidence,
            Self::Edge(edge) => &edge.evidence,
            Self::Field(field) => &field.evidence,
        }
    }

    /// Shape only. Reads no database. `workspace` is the id every evidence
    /// entry must carry.
    pub fn check(&self, workspace: &str) -> Result<(), HandlerError> {
        let n = serde_json::to_vec(self)
            .map_err(|error| invalid("draft", error.to_string()))?
            .len();
        if n > MAX_DRAFT_BYTES {
            return Err(invalid(
                "draft",
                format!("a draft holds at most {MAX_DRAFT_BYTES} bytes, got {n}"),
            ));
        }
        match self {
            Self::Node(node) => node.check(workspace),
            Self::Edge(edge) => edge.check(workspace),
            Self::Field(field) => field.check(workspace),
        }
    }

    /// The rows outside the draft that must exist: field name, then
    /// `collection/key`.
    pub(super) fn ends(&self) -> Vec<(String, String)> {
        match self {
            Self::Node(node) => node
                .links
                .iter()
                .enumerate()
                .map(|(i, link)| (format!("draft.links[{i}].to"), link.to.clone()))
                .collect(),
            Self::Edge(edge) => vec![
                ("draft.from".into(), edge.from.clone()),
                ("draft.to".into(), edge.to.clone()),
            ],
            Self::Field(field) => vec![("draft.node".into(), field.node.clone())],
        }
    }
}

impl NodeDraft {
    fn check(&self, workspace: &str) -> Result<(), HandlerError> {
        let nodes = check_graph(&self.graph)?;
        check_filled("draft.label", &self.label, MAX_NODE_LABEL_BYTES)?;
        if let Some(note_type) = &self.note_type {
            check_type(note_type)?;
        }
        check_text("draft.text", &self.text)?;
        check_evidence(workspace, &self.evidence)?;
        check_statements("draft.is", &self.is, &self.evidence)?;
        check_statements("draft.is_not", &self.is_not, &self.evidence)?;
        if self.links.len() > MAX_LINKS {
            return Err(invalid("draft.links", format!("at most {MAX_LINKS} links")));
        }
        for (i, link) in self.links.iter().enumerate() {
            let field = |field: &str| format!("draft.links[{i}].{field}");
            kg_endpoint(&self.graph, &nodes, &field("to"), &link.to)?;
            check_relation(&field("relation"), &link.relation)?;
            check_line(&field("text"), &link.text)?;
        }
        check_rationale(self.inferred, self.rationale.as_deref())
    }
}

impl EdgeDraft {
    fn check(&self, workspace: &str) -> Result<(), HandlerError> {
        let nodes = check_graph(&self.graph)?;
        kg_endpoint(&self.graph, &nodes, "draft.from", &self.from)?;
        kg_endpoint(&self.graph, &nodes, "draft.to", &self.to)?;
        check_relation("draft.relation", &self.relation)?;
        check_text("draft.text", &self.text)?;
        check_evidence(workspace, &self.evidence)?;
        check_rationale(self.inferred, self.rationale.as_deref())
    }
}

impl FieldDraft {
    fn check(&self, workspace: &str) -> Result<(), HandlerError> {
        let nodes = check_graph(&self.graph)?;
        // An edge may end at a document or a code file too. Only a note holds
        // statements.
        let is_note = self
            .node
            .split_once('/')
            .is_some_and(|(collection, _)| collection == nodes)
            && kg_endpoint(&self.graph, &nodes, "draft.node", &self.node).is_ok();
        if !is_note {
            return Err(invalid(
                "draft.node",
                format!("a field draft names a note as {nodes}/KEY"),
            ));
        }
        check_filled("draft.text", &self.text, MAX_LINE_BYTES)?;
        check_evidence(workspace, &self.evidence)
    }
}

/// The graph's node collection. `kg_names` calls its parameter `graph`, and a
/// draft names it by its path.
fn check_graph(graph: &str) -> Result<String, HandlerError> {
    match kg_names(graph) {
        Ok((nodes, _)) => Ok(nodes),
        Err(HandlerError::InvalidParameter { reason, .. }) => Err(invalid("draft.graph", reason)),
        Err(other) => Err(other),
    }
}

fn check_evidence(workspace: &str, evidence: &[String]) -> Result<(), HandlerError> {
    // The count is judged first, which keeps the search for a repeat short.
    let repeated = || {
        evidence
            .iter()
            .enumerate()
            .any(|(i, id)| evidence[..i].contains(id))
    };
    if evidence.len() > MAX_EVIDENCE || repeated() {
        return Err(invalid(
            "draft.evidence",
            format!("at most {MAX_EVIDENCE} entries, each named once"),
        ));
    }
    evidence
        .iter()
        .enumerate()
        .try_for_each(|(i, id)| check_entry_id(workspace, &format!("draft.evidence[{i}]"), id))
}

fn check_statements(
    name: &str,
    statements: &[DraftStatement],
    evidence: &[String],
) -> Result<(), HandlerError> {
    if statements.len() > MAX_STATEMENTS {
        return Err(invalid(
            name,
            format!("at most {MAX_STATEMENTS} statements"),
        ));
    }
    for (i, statement) in statements.iter().enumerate() {
        check_filled(
            &format!("{name}[{i}].text"),
            &statement.text,
            MAX_LINE_BYTES,
        )?;
        if let Some(entry) = &statement.entry
            && !evidence.contains(entry)
        {
            return Err(invalid(
                format!("{name}[{i}].entry"),
                format!("'{entry}' is not in this draft's evidence"),
            ));
        }
    }
    Ok(())
}

/// Text that says something, measured as sent. The draft is stored as sent, so
/// a bound on the trimmed text would let padding through (g8).
fn check_filled(name: &str, text: &str, max: usize) -> Result<(), HandlerError> {
    if text.trim().is_empty() || text.len() > max {
        return Err(invalid(name, format!("1 to {max} bytes")));
    }
    Ok(())
}

fn check_type(note_type: &str) -> Result<(), HandlerError> {
    let plain = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_';
    if !(1..=MAX_TYPE_BYTES).contains(&note_type.len()) || !note_type.bytes().all(plain) {
        return Err(invalid(
            "draft.type",
            format!("1 to {MAX_TYPE_BYTES} lowercase letters, digits and underscores"),
        ));
    }
    Ok(())
}

fn check_relation(name: &str, relation: &str) -> Result<(), HandlerError> {
    if !(1..=MAX_RELATION_BYTES).contains(&relation.len()) || !relation.bytes().all(is_name_byte) {
        return Err(invalid(
            name,
            format!("1 to {MAX_RELATION_BYTES} ASCII letters, digits, underscores or hyphens"),
        ));
    }
    Ok(())
}

pub(super) fn check_line(name: &str, line: &str) -> Result<(), HandlerError> {
    if line.len() > MAX_LINE_BYTES {
        return Err(invalid(name, format!("at most {MAX_LINE_BYTES} bytes")));
    }
    Ok(())
}

/// An inferred claim has no source to read, so the draft says why it holds.
fn check_rationale(inferred: bool, rationale: Option<&str>) -> Result<(), HandlerError> {
    let rationale = rationale.unwrap_or_default();
    check_line("draft.rationale", rationale)?;
    if inferred && rationale.trim().is_empty() {
        return Err(invalid(
            "draft.rationale",
            "an inferred draft holds a rationale",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    const WS: &str = "0123456789abcdef";

    fn node(extra: Value) -> Value {
        let mut draft = json!({"kind": "node", "label": "Claim"});
        draft
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        draft
    }

    fn edge(extra: Value) -> Value {
        let mut draft = json!({
            "kind": "edge", "from": "documents/a", "to": "documents/b", "relation": "matches",
        });
        draft
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        draft
    }

    fn check(draft: Value) -> Result<(), String> {
        serde_json::from_value::<Draft>(draft)
            .map_err(|e| e.to_string())?
            .check(WS)
            .map_err(|e| e.to_string())
    }

    /// The whole message is compared, so another rule's refusal cannot pass
    /// for the one under test.
    #[track_caller]
    fn refused(draft: Value, name: &str, reason: &str) {
        assert_eq!(
            check(draft),
            Err(format!("invalid parameter '{name}': {reason}"))
        );
    }

    fn entry(number: usize) -> String {
        format!("{WS}-{number}")
    }

    fn statements(count: usize) -> Value {
        json!(vec![json!({"text": "t"}); count])
    }

    fn links(count: usize) -> Value {
        json!(vec![
            json!({"to": "documents/a", "relation": "cites"});
            count
        ])
    }

    #[test]
    fn a_draft_names_nothing_but_its_own_fields() {
        // Review Focus 4.
        for field in [
            "_key",
            "_id",
            "_from",
            "_hades",
            "key",
            "collection",
            "status",
            "proposed_by",
            "committed_by",
        ] {
            for draft in [node(json!({field: "x"})), edge(json!({field: "x"}))] {
                let error = check(draft).unwrap_err();
                assert!(
                    error.contains(&format!("unknown field `{field}`")),
                    "{error}"
                );
            }
        }
        let by = json!({"name": "laptop"});
        let statement = json!([{"text": "t", "proposed_by": by}]);
        let link = json!([{"to": "documents/a", "relation": "cites", "proposed_by": by}]);
        for draft in [
            node(json!({"is": statement})),
            node(json!({"is_not": statement})),
            node(json!({"links": link})),
        ] {
            let error = check(draft).unwrap_err();
            assert!(error.contains("unknown field `proposed_by`"), "{error}");
        }
    }

    #[test]
    fn an_edge_ends_only_inside_its_graph() {
        for good in ["notes_nodes/n", "documents/b", "codebase_files/f"] {
            for draft in [
                edge(json!({"from": good})),
                edge(json!({"to": good})),
                node(json!({"links": [{"to": good, "relation": "cites"}]})),
            ] {
                assert_eq!(check(draft), Ok(()), "{good}");
            }
        }
        for bad in [
            "hades_schema/x",
            "hades_ws_entries/x",
            "_users/root",
            "other_nodes/n",
            "notes_edges/e",
            "codebase_symbols/s",
            "documents",
            "documents/",
            "documents/a/b",
        ] {
            let link = json!({"to": bad, "relation": "cites"});
            let good = json!({"to": "documents/a", "relation": "cites"});
            for (draft, name) in [
                (edge(json!({"from": bad})), "draft.from"),
                (edge(json!({"to": bad})), "draft.to"),
                (node(json!({"links": [good, link]})), "draft.links[1].to"),
            ] {
                let error = check(draft).unwrap_err();
                let start = format!("invalid parameter '{name}': ");
                assert!(error.starts_with(&start), "{bad}: {error}");
            }
        }
        // The node collection follows the draft's own graph.
        let other = json!({"graph": "other", "to": "other_nodes/n"});
        assert_eq!(check(edge(other)), Ok(()));
        refused(
            edge(json!({"graph": "other", "to": "notes_nodes/n"})),
            "draft.to",
            "collection 'notes_nodes' is not in graph 'other'",
        );
    }

    #[test]
    fn a_graph_name_is_refused_with_its_own_reason() {
        let reason = "use 1–48 ASCII letters, digits, or underscores, starting with a letter";
        for bad in ["", "_system", "a-b", "a/b"] {
            refused(node(json!({"graph": bad})), "draft.graph", reason);
            refused(edge(json!({"graph": bad})), "draft.graph", reason);
        }
    }

    #[test]
    fn a_draft_left_out_graph_is_notes() {
        for draft in [node(json!({})), edge(json!({}))] {
            let draft: Draft = serde_json::from_value(draft).unwrap();
            let graph = match &draft {
                Draft::Node(node) => &node.graph,
                Draft::Edge(edge) => &edge.graph,
                Draft::Field(field) => &field.graph,
            };
            assert_eq!(graph, "notes");
            assert_eq!(serde_json::to_value(&draft).unwrap()["graph"], "notes");
        }
    }

    #[test]
    fn is_and_is_not_are_lists_of_statements() {
        for field in ["is", "is_not"] {
            let error = check(node(json!({field: "plain"}))).unwrap_err();
            assert!(error.contains("expected a sequence"), "{error}");
        }
        let draft = node(json!({
            "is": [{"text": "one"}, {"text": "two", "entry": entry(1)}],
            "is_not": [{"text": "three"}],
        }));
        let Draft::Node(node) = serde_json::from_value(draft).unwrap() else {
            panic!("a node draft parsed as another kind");
        };
        let one = |text: &str, entry: Option<String>| DraftStatement {
            text: text.into(),
            entry,
        };
        assert_eq!(node.is, [one("one", None), one("two", Some(entry(1)))]);
        assert_eq!(node.is_not, [one("three", None)]);
    }

    #[test]
    fn a_statement_cites_the_drafts_own_evidence() {
        for field in ["is", "is_not"] {
            let cites = |id: String| {
                node(json!({"evidence": [entry(1)], field: [{"text": "t", "entry": id}]}))
            };
            assert_eq!(check(cites(entry(1))), Ok(()));
            refused(
                cites(entry(2)),
                &format!("draft.{field}[0].entry"),
                &format!("'{WS}-2' is not in this draft's evidence"),
            );
        }
    }

    #[test]
    fn evidence_belongs_to_the_workspace() {
        for draft in [node, edge] {
            assert_eq!(
                check(draft(json!({"evidence": [entry(1), entry(2)]}))),
                Ok(())
            );
            let reason =
                format!("an entry id of workspace '{WS}' is that id, a hyphen and a number");
            refused(
                draft(json!({"evidence": ["fedcba9876543210-1"]})),
                "draft.evidence[0]",
                &reason,
            );
            refused(
                draft(json!({"evidence": [entry(1), "documents/a"]})),
                "draft.evidence[1]",
                &reason,
            );
            refused(
                draft(json!({"evidence": [entry(1), entry(2), entry(1)]})),
                "draft.evidence",
                "at most 10 entries, each named once",
            );
        }
    }

    #[test]
    fn an_inferred_draft_needs_a_rationale() {
        for draft in [node, edge] {
            for rationale in [json!(null), json!(""), json!(" \n")] {
                refused(
                    draft(json!({"inferred": true, "rationale": rationale})),
                    "draft.rationale",
                    "an inferred draft holds a rationale",
                );
                let plain = json!({"inferred": false, "rationale": rationale});
                assert_eq!(check(draft(plain)), Ok(()));
            }
            refused(
                draft(json!({"inferred": true})),
                "draft.rationale",
                "an inferred draft holds a rationale",
            );
            let held = json!({"inferred": true, "rationale": "both name one method"});
            assert_eq!(check(draft(held)), Ok(()));
        }
    }

    #[test]
    fn a_label_is_measured_as_sent() {
        let padded = |spaces: usize| node(json!({"label": format!("x{}", " ".repeat(spaces))}));
        assert_eq!(check(padded(199)), Ok(()));
        for spaces in [200, 65_000] {
            refused(padded(spaces), "draft.label", "1 to 200 bytes");
        }
    }

    #[test]
    fn a_blank_statement_is_refused() {
        for field in ["is", "is_not"] {
            for blank in [" ", " \n\t"] {
                refused(
                    node(json!({field: [{"text": blank}]})),
                    &format!("draft.{field}[0].text"),
                    "1 to 2000 bytes",
                );
            }
        }
    }

    #[test]
    fn each_limit_holds_at_its_edge() {
        let x = |n: usize| "x".repeat(n);
        let evidence = |n: usize| json!((1..=n).map(entry).collect::<Vec<_>>());
        let link = |relation: String, text: String| {
            node(json!({"links": [{"to": "documents/a", "relation": relation, "text": text}]}))
        };
        let line = "at most 2000 bytes";
        let relation = "1 to 64 ASCII letters, digits, underscores or hyphens";
        // The value at the limit, the first one past it, then the refusal.
        let cases = [
            (
                node(json!({"label": x(200)})),
                node(json!({"label": x(201)})),
                "draft.label",
                "1 to 200 bytes",
            ),
            (
                node(json!({"label": " x "})),
                node(json!({"label": "  "})),
                "draft.label",
                "1 to 200 bytes",
            ),
            (
                node(json!({"text": x(12_000)})),
                node(json!({"text": x(12_001)})),
                "draft.text",
                "at most 12000 bytes",
            ),
            (
                edge(json!({"text": x(12_000)})),
                edge(json!({"text": x(12_001)})),
                "draft.text",
                "at most 12000 bytes",
            ),
            (
                node(json!({"is": statements(20)})),
                node(json!({"is": statements(21)})),
                "draft.is",
                "at most 20 statements",
            ),
            (
                node(json!({"is_not": statements(20)})),
                node(json!({"is_not": statements(21)})),
                "draft.is_not",
                "at most 20 statements",
            ),
            (
                node(json!({"is": [{"text": x(2_000)}]})),
                node(json!({"is": [{"text": x(2_001)}]})),
                "draft.is[0].text",
                "1 to 2000 bytes",
            ),
            (
                node(json!({"is_not": [{"text": "x"}, {"text": "x"}]})),
                node(json!({"is_not": [{"text": "x"}, {"text": ""}]})),
                "draft.is_not[1].text",
                "1 to 2000 bytes",
            ),
            (
                node(json!({"evidence": evidence(10)})),
                node(json!({"evidence": evidence(11)})),
                "draft.evidence",
                "at most 10 entries, each named once",
            ),
            (
                edge(json!({"evidence": evidence(10)})),
                edge(json!({"evidence": evidence(11)})),
                "draft.evidence",
                "at most 10 entries, each named once",
            ),
            (
                node(json!({"links": links(10)})),
                node(json!({"links": links(11)})),
                "draft.links",
                "at most 10 links",
            ),
            (
                edge(json!({"relation": x(64)})),
                edge(json!({"relation": x(65)})),
                "draft.relation",
                relation,
            ),
            (
                edge(json!({"relation": "Aa0_-"})),
                edge(json!({"relation": ""})),
                "draft.relation",
                relation,
            ),
            (
                edge(json!({"relation": "is_a"})),
                edge(json!({"relation": "is a"})),
                "draft.relation",
                relation,
            ),
            (
                link(x(64), String::new()),
                link(x(65), String::new()),
                "draft.links[0].relation",
                relation,
            ),
            (
                link("cites".into(), x(2_000)),
                link("cites".into(), x(2_001)),
                "draft.links[0].text",
                line,
            ),
            (
                node(json!({"rationale": x(2_000)})),
                node(json!({"rationale": x(2_001)})),
                "draft.rationale",
                line,
            ),
            (
                edge(json!({"rationale": x(2_000)})),
                edge(json!({"rationale": x(2_001)})),
                "draft.rationale",
                line,
            ),
        ];
        for (at, past, name, reason) in cases {
            assert_eq!(check(at), Ok(()), "{name}");
            refused(past, name, reason);
        }
    }

    #[test]
    fn a_draft_is_at_most_64_kib_as_json() {
        // Every field keeps to its own limit, so only the whole is too large.
        let sized = |text: usize| {
            let long = json!({"text": "x".repeat(2_000)});
            node(json!({
                "is": vec![long.clone(); 20],
                "is_not": vec![long; 7],
                "text": "x".repeat(text),
            }))
        };
        // Measured as HADES holds it, with the fields the caller left out.
        let empty: Draft = serde_json::from_value(sized(0)).unwrap();
        let room = 65_536 - serde_json::to_vec(&empty).unwrap().len();
        assert!(room < 12_000, "{room}");
        assert_eq!(check(sized(room)), Ok(()));
        refused(
            sized(room + 1),
            "draft",
            "a draft holds at most 65536 bytes, got 65537",
        );
    }

    /// These texts reach agents over MCP, so they are fixed word for word.
    #[test]
    fn the_schema_text_of_a_statement_and_a_link_is_fixed() {
        let text = |schema: schemars::Schema, field: &str| {
            schema.as_value()["properties"][field]["description"].clone()
        };
        let statement = |field| text(schemars::schema_for!(DraftStatement), field);
        let link = |field| text(schemars::schema_for!(DraftLink), field);
        assert_eq!(
            statement("text"),
            "One statement about the note, 1 to 2000 bytes."
        );
        assert_eq!(
            statement("entry"),
            "The id of the evidence entry the statement came from, when there is one."
        );
        assert_eq!(
            link("to"),
            "The row the edge ends at, as collection/key: a node of the same graph, a document or a code file."
        );
        assert_eq!(
            link("relation"),
            "The relation, 1 to 64 letters, digits, underscores or hyphens."
        );
        assert_eq!(link("text"), "Text held on the edge, at most 2000 bytes.");
    }

    #[test]
    fn a_kind_that_is_not_held_is_refused_at_parse() {
        let error = check(json!({"kind": "workspace", "label": "Claim"})).unwrap_err();
        assert!(error.contains("unknown variant `workspace`"), "{error}");
    }

    #[test]
    fn a_type_is_optional_and_checked() {
        let typed = |note_type: &str| node(json!({"type": note_type}));
        for good in ["claim", "a", "claim_2", "0", &"x".repeat(64)] {
            assert_eq!(check(typed(good)), Ok(()), "{good}");
            let draft: Draft = serde_json::from_value(typed(good)).unwrap();
            assert_eq!(serde_json::to_value(&draft).unwrap()["type"], good);
        }
        assert_eq!(check(node(json!({}))), Ok(()));
        for bad in ["", "Claim", "a b", "a-b", "é", &"x".repeat(65)] {
            refused(
                typed(bad),
                "draft.type",
                "1 to 64 lowercase letters, digits and underscores",
            );
        }
        let error = check(edge(json!({"type": "claim"}))).unwrap_err();
        assert!(error.contains("unknown field `type`"), "{error}");
    }

    /// A stored draft and an equal revise compare as they did before `type`.
    #[test]
    fn a_draft_with_no_type_serializes_as_before() {
        for (draft, text) in [
            (
                node(json!({})),
                r#"{"kind":"node","graph":"notes","label":"Claim","text":"","is":[],"is_not":[],"evidence":[],"links":[],"inferred":false,"rationale":null}"#,
            ),
            (
                edge(json!({})),
                r#"{"kind":"edge","graph":"notes","from":"documents/a","to":"documents/b","relation":"matches","text":"","evidence":[],"inferred":false,"rationale":null}"#,
            ),
        ] {
            let draft: Draft = serde_json::from_value(draft).unwrap();
            assert_eq!(serde_json::to_string(&draft).unwrap(), text);
        }
    }

    fn field(extra: Value) -> Value {
        let mut draft = json!({
            "kind": "field", "node": "notes_nodes/n", "field": "is", "text": "small",
        });
        draft
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        draft
    }

    #[test]
    fn a_field_draft_names_a_note_of_its_graph() {
        for (list, held) in [("is", Field::Is), ("is_not", Field::IsNot)] {
            let draft = field(json!({"field": list, "evidence": [entry(1)]}));
            assert_eq!(check(draft.clone()), Ok(()));
            let draft: Draft = serde_json::from_value(draft).unwrap();
            assert_eq!(draft.kind(), "field");
            assert_eq!(draft.graph(), "notes");
            assert_eq!(draft.evidence(), [entry(1)]);
            assert_eq!(
                draft.ends(),
                [("draft.node".to_string(), "notes_nodes/n".to_string())]
            );
            // The card on the page reads these names.
            assert_eq!(
                serde_json::to_string(&draft).unwrap(),
                format!(
                    r#"{{"kind":"field","graph":"notes","node":"notes_nodes/n","field":"{list}","text":"small","evidence":["{WS}-1"]}}"#
                )
            );
            let Draft::Field(draft) = draft else {
                panic!("a field draft parsed as another kind");
            };
            assert_eq!(draft.field, held);
        }
        for bad in [
            "documents/a",
            "other_nodes/n",
            "notes_edges/e",
            "notes_nodes",
            "notes_nodes/",
            "notes_nodes/a/b",
            "",
        ] {
            refused(
                field(json!({"node": bad})),
                "draft.node",
                "a field draft names a note as notes_nodes/KEY",
            );
        }
        // The node collection follows the draft's own graph.
        let other = json!({"graph": "other", "node": "other_nodes/n"});
        assert_eq!(check(field(other)), Ok(()));
        refused(
            field(json!({"graph": "other"})),
            "draft.node",
            "a field draft names a note as other_nodes/KEY",
        );
        refused(
            field(json!({"graph": "a-b"})),
            "draft.graph",
            "use 1–48 ASCII letters, digits, or underscores, starting with a letter",
        );
    }

    #[test]
    fn a_field_draft_holds_one_statement_and_nothing_else() {
        assert_eq!(check(field(json!({"text": "x".repeat(2_000)}))), Ok(()));
        for text in [String::new(), " \n".into(), "x".repeat(2_001)] {
            refused(
                field(json!({"text": text})),
                "draft.text",
                "1 to 2000 bytes",
            );
        }
        refused(
            field(json!({"evidence": [entry(1), entry(1)]})),
            "draft.evidence",
            "at most 10 entries, each named once",
        );
        let error = check(field(json!({"field": "label"}))).unwrap_err();
        assert!(error.contains("unknown variant `label`"), "{error}");
        for name in ["_key", "_hades", "proposal", "entry", "committed_by", "is"] {
            let error = check(field(json!({name: "x"}))).unwrap_err();
            assert!(
                error.contains(&format!("unknown field `{name}`")),
                "{error}"
            );
        }
    }

    #[test]
    fn ends_names_every_row_the_draft_points_at() {
        let parse = |draft: Value| serde_json::from_value::<Draft>(draft).unwrap();
        let pair = |name: &str, id: &str| (name.to_string(), id.to_string());
        let node = parse(node(json!({"links": [
            {"to": "documents/a", "relation": "cites"},
            {"to": "codebase_files/f", "relation": "cites"},
        ]})));
        assert_eq!(node.kind(), "node");
        assert_eq!(
            node.ends(),
            [
                pair("draft.links[0].to", "documents/a"),
                pair("draft.links[1].to", "codebase_files/f"),
            ]
        );
        let edge = parse(edge(json!({"evidence": [entry(1)]})));
        assert_eq!(edge.kind(), "edge");
        assert_eq!(edge.evidence(), [entry(1)]);
        assert_eq!(
            edge.ends(),
            [
                pair("draft.from", "documents/a"),
                pair("draft.to", "documents/b"),
            ]
        );
    }
}

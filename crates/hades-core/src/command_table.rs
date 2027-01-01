//! One row for every command: its tier, and where its writes land (g8).
//!
//! Until agents hold database accounts of their own, an agent's calls log in as
//! its user, and HADES's own checks are all that keeps them out of the user's
//! graph. A command added without deciding both columns fails here, and so does
//! one that changes either of them without its row.
//!
//! The policies and the request helpers are `service::workspace_gate_tests`'
//! own, so there is one definition of what an agent's credential holds.

use serde_json::{Value, json};

use crate::dispatch::{AccessTier, DaemonCommand, WriteScope};
use crate::service::workspace_gate_tests::{
    CREATE_BEGINS, agent, code, create, passed, person, refused, with_each_other_field,
};
use crate::service::{ConnectionPolicy, DatabaseScope, SessionKind, WorkspaceGrant};
use crate::workspace::CallerRole;

type Row = (&'static str, &'static str, AccessTier, WriteScope);

/// One row for every command: its wire name, the smallest params that parse,
/// its tier and where it writes.
const TABLE: &[Row] = &[
    // Reading desk
    ("reading.read", "{}", AccessTier::Agent, WriteScope::None),
    (
        "reading.capabilities",
        "{}",
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "reading.open",
        r#"{"id":"s","title":"t","source_hash":"h","actor":"a"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "reading.open_or_resume",
        r#"{"id":"s","title":"t","source_hash":"h","actor":"a"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "reading.upload",
        r#"{"filename":"f","content_base64":""}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "reading.extract",
        r#"{"source_hash":"h"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "reading.mutate",
        r#"{"session":"s","request_id":"r","expected_revision":0,"actor":"a","action":{"action":"archive","archived":true}}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "reading.propose",
        r#"{"session":"s","request_id":"r","expected_revision":0,"actor":"a","action":{"action":"archive","archived":true}}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    // Workspaces
    (
        "workspace.read",
        r#"{"operation":{"op":"list"}}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "workspace.write",
        r#"{"request_id":"r","operation":{"op":"discard","workspace":"00000000000000aa"}}"#,
        AccessTier::Workspace,
        WriteScope::Workspace,
    ),
    (
        "workspace.decide",
        r#"{"request_id":"r","operation":{"op":"delete","workspace":"00000000000000aa"}}"#,
        AccessTier::Commit,
        WriteScope::Other,
    ),
    // System
    ("orient", "{}", AccessTier::Agent, WriteScope::None),
    ("status", "{}", AccessTier::Internal, WriteScope::None),
    // Database
    (
        "db.query",
        r#"{"text":"t"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "db.aql",
        r#"{"aql":"RETURN 1"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.get",
        r#"{"collection":"c","key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "db.figure",
        r#"{"figure_key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "db.lookup",
        r#"{"collection":"c","field":"f","value":1}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    ("db.list", "{}", AccessTier::Agent, WriteScope::None),
    (
        "db.insert",
        r#"{"collection":"c","data":{}}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.update",
        r#"{"collection":"c","key":"k","data":{}}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.delete",
        r#"{"collection":"c","key":"k"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.purge",
        r#"{"document_id":"d"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.create_collection",
        r#"{"name":"c"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.create_index",
        r#"{"collection":"c","force":true}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.count",
        r#"{"collection":"c"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    ("db.collections", "{}", AccessTier::Agent, WriteScope::None),
    ("db.stats", "{}", AccessTier::Internal, WriteScope::None),
    ("db.health", "{}", AccessTier::Internal, WriteScope::None),
    (
        "db.check",
        r#"{"document_id":"c/k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    ("db.recent", "{}", AccessTier::Agent, WriteScope::None),
    // Graphs
    (
        "db.graph.traverse",
        r#"{"start":"c/k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "db.graph.shortest_path",
        r#"{"source":"c/a","target":"c/b"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "db.graph.neighbors",
        r#"{"vertex":"c/k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    ("db.graph.list", "{}", AccessTier::Agent, WriteScope::None),
    (
        "db.graph.create",
        r#"{"name":"g"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.graph.drop",
        r#"{"name":"g"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "db.graph.materialize",
        "{}",
        AccessTier::Admin,
        WriteScope::Other,
    ),
    // Schema
    (
        "db.schema.init",
        r#"{"seed":"empty"}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "db.schema.list",
        "{}",
        AccessTier::Internal,
        WriteScope::None,
    ),
    (
        "db.schema.show",
        r#"{"name":"n"}"#,
        AccessTier::Internal,
        WriteScope::None,
    ),
    (
        "db.schema.version",
        "{}",
        AccessTier::Internal,
        WriteScope::None,
    ),
    // Embeddings
    (
        "embed.text",
        r#"{"text":"t"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "graph_embed.embed",
        r#"{"node_id":"c/k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "graph_embed.neighbors",
        r#"{"node_id":"c/k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    // Task board
    ("task.list", "{}", AccessTier::Agent, WriteScope::None),
    (
        "task.show",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "task.create",
        r#"{"title":"t"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.update",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.close",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.start",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.context",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "task.review",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.approve",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.block",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.unblock",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.handoff",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    (
        "task.handoff_show",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "task.log",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "task.sessions",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "task.dep",
        r#"{"key":"k"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    ("task.usage", "{}", AccessTier::Agent, WriteScope::None),
    (
        "task.graph_integration",
        "{}",
        AccessTier::Agent,
        WriteScope::None,
    ),
    // Smells
    (
        "smell.check",
        r#"{"path":"no/such"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "smell.verify",
        r#"{"path":"no/such"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "smell.report",
        r#"{"path":"no/such"}"#,
        AccessTier::Admin,
        WriteScope::Other,
    ),
    (
        "smell.stored_report",
        r#"{"path":"p"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    (
        "link_code_smell",
        r#"{"source_id":"c/k","smell_id":"s/k","enforcement":"static"}"#,
        AccessTier::Agent,
        WriteScope::Other,
    ),
    // Provisioning
    (
        "db.create_database",
        r#"{"name":"n"}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "kg.create",
        r#"{"name":"g"}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "kg.add_node",
        r#"{"graph":"g","key":"k","data":{}}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "kg.add_edge",
        r#"{"graph":"g","key":"k","from":"c/a","to":"c/b","data":{}}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "ingest.start",
        r#"{"path":"no/such"}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "ingest.status",
        r#"{"job_id":"00000000000000aa"}"#,
        AccessTier::Agent,
        WriteScope::None,
    ),
    // Home map
    ("home.list", "{}", AccessTier::Agent, WriteScope::None),
    (
        "home.apply",
        r#"{"revision":0,"ops":[]}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "home.choose",
        "{}",
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "home.put",
        r#"{"key":"00000000000000aa","sha256":"0","size":0,"mtime":"m"}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    // A dry run changes nothing, and needs the same tier and scope.
    (
        "home.ingest",
        r#"{"dry_run":true}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "home.forget",
        r#"{"dry_run":true}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    // Conversations
    (
        "conversation.put",
        r#"{"conversation":"c","part":"t0001","sha256":"0"}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    (
        "conversation.forget",
        r#"{"conversation":"c","dry_run":true}"#,
        AccessTier::Provisioning,
        WriteScope::Other,
    ),
    // Codebase
    ("codebase.stats", "{}", AccessTier::Agent, WriteScope::None),
];

/// The agent tier commands that write outside a workspace. They were there
/// before g8. A new name here needs a reason in review.
const AGENT_TIER_WRITES: &[&str] = &[
    "task.create",
    "task.update",
    "task.close",
    "task.start",
    "task.review",
    "task.approve",
    "task.block",
    "task.unblock",
    "task.handoff",
    "task.dep",
    "link_code_smell",
];

/// The writing forms of the commands whose `TABLE` row is a form that changes
/// nothing: it only reads, or the handler refuses it. A scope belongs to the
/// command and not to its params, so these are refused as the row is.
const WRITING_FORMS: &[(&str, &str)] = &[
    (
        "reading.propose",
        r#"{"session":"s","request_id":"r","expected_revision":0,"actor":"a","action":{"action":"propose","id":"p","draft":{"title":"t","note":"n","standing":"s","highlight":"h","basis":"b","inferred":false}}}"#,
    ),
    ("db.graph.drop", r#"{"name":"g","force":true}"#),
    (
        "home.choose",
        r#"{"set":[{"node":"root","rule":"include"}]}"#,
    ),
    ("home.ingest", "{}"),
    (
        "home.ingest",
        r#"{"files":["00000000000000000000000000000001"]}"#,
    ),
    ("home.forget", "{}"),
    ("conversation.forget", r#"{"conversation":"c"}"#),
    ("task.update", r#"{"key":"k","status":"closed"}"#),
    ("task.dep", r#"{"key":"k","add":"d"}"#),
    ("task.dep", r#"{"key":"k","remove":"d"}"#),
];

// Tiers and counts that the two documents state by hand (#328).
#[test]
fn the_documents_state_the_tiers_of_the_table() {
    let protocol = include_str!("../../../docs/daemon-protocol.md");
    let vocabulary = include_str!("../../../docs/model-operation-vocabulary.md");
    let tier = |name: &str| {
        let row = TABLE.iter().find(|row| row.0 == name);
        format!("{:?}", row.unwrap_or_else(|| panic!("no command {name}")).2)
    };
    for row in TABLE {
        assert!(protocol.contains(&format!("`{}`", row.0)), "{}", row.0);
    }
    for heading in protocol.lines().filter_map(|l| l.strip_prefix("### `")) {
        if let Some((name, stated)) = heading.split_once("` (") {
            assert_eq!(stated.trim_end_matches(')'), tier(name), "{name}");
        }
    }
    let mut section = "";
    for line in vocabulary.lines() {
        if let Some(title) = line.strip_prefix("## ") {
            section = match title.split_once('.').map(|(number, _)| number) {
                Some("3") => "Agent",
                Some("4") => "Admin",
                Some("5") => "Internal",
                _ => "",
            };
        } else if !section.is_empty()
            && let Some((name, rest)) = line.strip_prefix("| `").and_then(|l| l.split_once('`'))
            && rest.starts_with(" |")
        {
            assert_eq!(tier(name), section, "{name}");
        }
    }
    for line in vocabulary.lines().filter(|l| l.starts_with("| **")) {
        let tier = line.split("**").nth(1).unwrap();
        let count = TABLE.iter().filter(|r| format!("{:?}", r.2) == tier);
        assert!(line.ends_with(&format!("| {} |", count.count())), "{tier}");
    }
    let all = TABLE.len();
    assert!(vocabulary.contains(&format!("{all} commands in all")));
    assert!(vocabulary.contains(&format!("all {all} variants")));
    assert!(protocol.contains(&format!("**{all} commands**")));
}

fn request(name: &str, params: &str) -> Value {
    json!({"command": name, "params": serde_json::from_str::<Value>(params).unwrap()})
}

fn command(name: &str, params: &str) -> DaemonCommand {
    serde_json::from_value(request(name, params)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Every wire name the code holds, read from serde's own refusal of an unknown
/// one.
fn every_wire_name() -> Vec<String> {
    let error =
        serde_json::from_value::<DaemonCommand>(json!({"command": "no.such", "params": {}}))
            .unwrap_err()
            .to_string();
    let (_, listed) = error
        .split_once("expected one of ")
        .expect("serde lists the variants");
    listed
        .split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect()
}

/// The gate's refusal, on the mock's database.
fn outside(name: &str) -> String {
    format!(
        "an agent credential writes only the workspace collections of database 'fixture'. \
         '{name}' writes outside them."
    )
}

/// The name, params and tier of every call that writes outside a workspace:
/// each row of that scope, and the writing forms.
fn writes_outside() -> impl Iterator<Item = (&'static str, &'static str, AccessTier)> {
    let rows = TABLE
        .iter()
        .filter(|row| row.3 == WriteScope::Other)
        .map(|(name, params, tier, _)| (*name, *params, *tier));
    let forms = WRITING_FORMS.iter().map(|(name, params)| {
        let row = TABLE.iter().find(|row| row.0 == *name).unwrap();
        (*name, *params, row.2)
    });
    rows.chain(forms)
}

#[test]
fn every_command_has_a_row() {
    // Review Focus 1.
    let names = every_wire_name();
    assert!(
        names.len() >= 79,
        "serde listed only {} commands",
        names.len()
    );
    let rows: Vec<&str> = TABLE.iter().map(|row| row.0).collect();
    for name in &names {
        assert!(
            rows.contains(&name.as_str()),
            "command '{name}' has no row in TABLE"
        );
    }
    assert_eq!(
        rows.len(),
        names.len(),
        "TABLE has a row for a command that is gone, or a row twice"
    );
}

#[test]
fn the_table_test_sees_a_planted_command() {
    let names = every_wire_name();
    for known in ["workspace.decide", "orient"] {
        assert!(names.iter().any(|name| name == known), "{known}");
    }
    assert!(names.iter().all(|name| !name.is_empty()));
}

#[test]
fn each_row_is_what_the_code_says() {
    for (name, params, tier, scope) in TABLE {
        let cmd = command(name, params);
        assert_eq!(cmd.wire_name(), *name);
        assert_eq!(cmd.access_tier(), *tier, "{name}");
        assert_eq!(cmd.write_scope(), *scope, "{name}");
    }
}

#[test]
fn no_command_that_writes_outside_a_workspace_is_agent_tier() {
    // Review Focus 2.
    for (name, _, tier, scope) in TABLE {
        if *tier == AccessTier::Agent && *scope == WriteScope::Other {
            assert!(
                AGENT_TIER_WRITES.contains(name),
                "'{name}' writes outside a workspace at agent tier"
            );
        }
        // The scope and the tier of a workspace write name each other.
        assert_eq!(
            *scope == WriteScope::Workspace,
            *tier == AccessTier::Workspace,
            "{name}"
        );
        // A decision can write the authored graph.
        if *tier == AccessTier::Commit {
            assert_eq!(*scope, WriteScope::Other, "{name}");
        }
    }
    for name in AGENT_TIER_WRITES {
        assert!(
            TABLE
                .iter()
                .any(|row| row.0 == *name && row.3 == WriteScope::Other),
            "{name}"
        );
    }
}

#[tokio::test]
async fn an_agent_is_refused_every_write_outside_a_workspace() {
    // Review Focus 2.
    for (name, params, tier) in writes_outside() {
        let text = refused(agent(), request(name, params)).await;
        // The tier answers first, and for a decision it says who holds it. The
        // scope gate answers for what the agent's tier would have let through.
        let expected = match tier {
            AccessTier::Agent => outside(name),
            AccessTier::Commit => "workspace delete is held for the credential that owns \
                 database 'fixture'. This credential is an agent of 'laptop'."
                .into(),
            _ => format!("Agent session cannot invoke {tier:?}-tier command on this endpoint"),
        };
        assert_eq!(text, expected);
    }
}

#[tokio::test]
async fn an_agent_that_held_every_tier_would_still_write_only_workspaces() {
    // No transport builds this policy. It stands in for a command given the
    // wrong tier: every check before the scope gate lets it through, so each
    // answer is the gate's own.
    let mut raised = agent();
    raised.max_tier = SessionKind::Admin;
    raised.allow_provisioning = true;
    raised.workspace = WorkspaceGrant::Decide;
    for (name, params, _) in writes_outside() {
        assert_eq!(
            refused(raised.clone(), request(name, params)).await,
            outside(name)
        );
    }
}

#[tokio::test]
async fn an_agent_reads_and_writes_its_workspace() {
    for (request, begins) in [
        (
            request("db.get", r#"{"collection":"c","key":"k"}"#),
            "POST cursor",
        ),
        (
            request("db.count", r#"{"collection":"c"}"#),
            "GET collection/c/count",
        ),
        (request("task.list", "{}"), "POST cursor"),
        (request("home.list", "{}"), "POST cursor"),
        (request("home.list", r#"{"chosen":true}"#), "POST cursor"),
        (
            request("workspace.read", r#"{"operation":{"op":"list"}}"#),
            "POST cursor",
        ),
        (create(), CREATE_BEGINS),
    ] {
        assert_eq!(
            code(agent(), request.clone()).await,
            passed(begins),
            "{request}"
        );
    }
}

#[tokio::test]
async fn the_refusal_names_the_command() {
    assert_eq!(
        refused(agent(), request("task.create", r#"{"title":"t"}"#)).await,
        "an agent credential writes only the workspace collections of database 'fixture'. \
         'task.create' writes outside them."
    );
}

#[tokio::test]
async fn only_the_agent_role_is_held_to_workspace_writes() {
    let task = || request("task.create", r#"{"title":"t"}"#);
    let begins = "POST document/persephone_tasks";
    for policy in [
        person(),
        ConnectionPolicy::agent_only(),
        ConnectionPolicy::local_admin(),
    ] {
        assert_eq!(code(policy, task()).await, passed(begins));
    }

    // An agent that restricts its own session is still an agent.
    let mut restricted = task();
    restricted["session"] = json!("agent");
    assert_eq!(refused(agent(), restricted).await, outside("task.create"));

    // The gate holds on every database and not only on the agent's own. The
    // own-database gate does not answer here: it covers the workspace tiers.
    let mut stray = agent();
    stray.database_scope = DatabaseScope::Own(Some("laptop_kb".into()));
    assert_eq!(refused(stray, task()).await, outside("task.create"));

    // No other field stands in for the role, in either direction.
    for base in [person(), agent(), ConnectionPolicy::agent_only()] {
        for policy in with_each_other_field(base) {
            if policy.role == CallerRole::Agent {
                assert_eq!(refused(policy, task()).await, outside("task.create"));
            } else {
                assert_eq!(code(policy, task()).await, passed(begins));
            }
        }
    }
}

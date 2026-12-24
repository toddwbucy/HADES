//! The choices of a home map against a real server, one fresh database per test
//! (g13 step 2). Use a separate ArangoDB server; ARANGO_TESTS=1 makes
//! prerequisites strict.
use std::future::Future;

use hades_core::db::query::{self, ExecutionTarget};
use hades_core::db::{ArangoPool, crud};
use hades_core::dispatch::HandlerError;
use hades_core::home::{
    self, MAX_CHOICES,
    choice::{Choice, Rule},
    model::{ApplyParams, ChooseParams, Unchoose},
    rules::valid_time,
};
use hades_core::schema_apply::{self, ApplyOptions, SchemaFile};
use hades_core::test_support::{Fixtures, with_temp_db};
use serde_json::{Value, json};

const FOLDERS: &str = "home_folders";
const FILES: &str = "home_files";
const CONTAINS: &str = "home_contains_edges";
const CHOICES: &str = "home_choices";
const T1: &str = "2026-12-24T10:11:12.123456789Z";

fn home_schema() -> SchemaFile {
    schema_apply::parse(include_str!("../../../config/schemas/home.yaml"))
        .expect("home.yaml must parse")
}

/// A fresh database with the shipped `home.yaml` applied.
async fn with_home<F, Fut>(tag: &str, f: F)
where
    F: FnOnce(ArangoPool) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    with_temp_db(tag, Fixtures::Empty, |pool| async move {
        schema_apply::apply(&pool, &home_schema(), ApplyOptions::default())
            .await
            .expect("home.yaml must apply to an empty database");
        f(pool).await;
    })
    .await;
}

fn key(n: u32) -> String {
    format!("{n:032x}")
}

fn folder(ino: u32) -> Value {
    json!({"kind": "folder", "dev": "66306", "ino": ino.to_string(), "btime": T1, "repo": false})
}

fn closed_folder(ino: u32) -> Value {
    json!({
        "kind": "folder", "dev": "66306", "ino": ino.to_string(),
        "closed": "hidden", "repo": false,
    })
}

fn file(ino: u32) -> Value {
    json!({
        "kind": "file", "dev": "66306", "ino": ino.to_string(), "btime": T1,
        "size": 5, "mtime": T1, "link": false,
    })
}

fn add(n: u32, parent: &str, name: &str, node: Value) -> Value {
    json!({"op": "add", "key": key(n), "parent": parent, "name": name, "node": node})
}

fn gone(n: u32) -> Value {
    json!({"op": "gone", "key": key(n)})
}

/// Send a batch in which every op must change the map.
async fn applied(pool: &ArangoPool, revision: u64, ops: Vec<Value>) {
    // From JSON, so that a field another step adds to the type changes nothing here.
    let params: ApplyParams =
        serde_json::from_value(json!({"revision": revision, "ops": ops})).unwrap();
    let reply = home::apply(pool, params).await.unwrap();
    assert_eq!(reply["revision"], json!(revision + 1), "{reply}");
    assert_eq!(reply["unchanged"], 0, "{reply}");
}

fn choice(node: &str, rule: Rule, patterns: &[&str]) -> Choice {
    Choice {
        node: node.into(),
        rule,
        patterns: patterns.iter().map(|p| p.to_string()).collect(),
    }
}

fn include(node: &str, patterns: &[&str]) -> Choice {
    choice(node, Rule::Include, patterns)
}

fn exclude(node: &str, patterns: &[&str]) -> Choice {
    choice(node, Rule::Exclude, patterns)
}

fn unchoose(node: &str, rule: Option<Rule>) -> Unchoose {
    Unchoose {
        node: node.into(),
        rule,
    }
}

async fn edit(
    pool: &ArangoPool,
    set: Vec<Choice>,
    remove: Vec<Unchoose>,
) -> Result<Value, HandlerError> {
    let params = ChooseParams {
        set,
        remove,
        caller: None,
    };
    home::choose(pool, params).await
}

async fn set(pool: &ArangoPool, set: Vec<Choice>) -> Value {
    edit(pool, set, vec![]).await.unwrap()
}

async fn listed(pool: &ArangoPool) -> Result<Value, HandlerError> {
    home::choose(pool, ChooseParams::default()).await
}

async fn all(pool: &ArangoPool, collection: &str) -> Vec<Value> {
    query::query(
        pool,
        "FOR d IN @@c SORT d._key RETURN d",
        Some(&json!({"@c": collection})),
        Some(10_000),
        false,
        ExecutionTarget::Reader,
    )
    .await
    .unwrap()
    .results
}

/// Every row of the map and of its choices, `_rev` included, so an equal dump
/// means that nothing was written.
async fn dump(pool: &ArangoPool) -> [Vec<Value>; 4] {
    [
        all(pool, FOLDERS).await,
        all(pool, FILES).await,
        all(pool, CONTAINS).await,
        all(pool, CHOICES).await,
    ]
}

async fn insert(pool: &ArangoPool, collection: &str, docs: &[Value]) {
    let result = crud::insert_documents(pool, collection, docs, false)
        .await
        .unwrap();
    assert_eq!(result.created, docs.len() as u64);
}

/// Store a file that something was read from, with its edge. `gone` keeps the
/// row of such a file and removes the row of any other.
async fn insert_read_file(pool: &ArangoPool, n: u32, parent: &str, name: &str) {
    let doc = json!({
        "_key": key(n), "parent": parent, "name": name, "entry": format!("{parent}/{name}"),
        "dev": "66306", "ino": n.to_string(), "btime": T1, "first_seen": T1, "present": true,
        "size": 10, "mtime": T1, "ext": "md", "route": "document", "state": "current",
        "link": false,
    });
    insert(pool, FILES, &[doc]).await;
    let edge = json!({
        "_key": key(n),
        "_from": format!("{FOLDERS}/{parent}"),
        "_to": format!("{FILES}/{}", key(n)),
    });
    insert(pool, CONTAINS, &[edge]).await;
}

/// A choice row written by hand, past every check of `home::choose`.
fn stored_choice(node: &str, rule: &str, patterns: Value) -> Value {
    json!({
        "_key": format!("{node}-{rule}"), "node": node, "rule": rule, "patterns": patterns,
        "set_at": T1, "set_by": "local",
    })
}

/// Make a call that must be refused, and check that it wrote nothing.
async fn refusal(pool: &ArangoPool, set: Vec<Choice>, remove: Vec<Unchoose>) -> String {
    let before = dump(pool).await;
    let error = edit(pool, set, remove).await.unwrap_err();
    assert!(
        matches!(error, HandlerError::InvalidParameter { .. }),
        "{error:?}"
    );
    assert_eq!(dump(pool).await, before, "a refused call left something");
    error.to_string()
}

fn refusal_text(reason: &str) -> String {
    format!("invalid parameter 'set': {reason}. Nothing was changed")
}

/// The keys of the choices in a reply, as `<node>-<rule>`.
fn held(reply: &Value) -> Vec<String> {
    reply["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            format!(
                "{}-{}",
                c["node"].as_str().unwrap(),
                c["rule"].as_str().unwrap()
            )
        })
        .collect()
}

#[tokio::test]
async fn a_choice_is_stored_listed_with_its_path_and_replaced() {
    with_home("choice_stored", |pool| async move {
        // Before the first batch the home folder has no row, and it can be chosen.
        let reply = set(&pool, vec![include("root", &[])]).await;
        assert_eq!(held(&reply), ["root-include"]);
        assert_eq!(reply["choices"][0]["kind"], "folder");
        assert_eq!(reply["choices"][0]["path"], "");
        assert_eq!(reply["choices"][0]["present"], true);

        applied(
            &pool,
            0,
            vec![
                add(1, "root", "Papers", folder(1)),
                add(2, &key(1), "a b.pdf", file(2)),
            ],
        )
        .await;
        let reply = set(
            &pool,
            vec![include(&key(1), &["*.pdf"]), exclude(&key(2), &[])],
        )
        .await;
        assert_eq!(reply["more"], false);
        let choices = reply["choices"].as_array().unwrap();
        // The server chooses the time, so it is checked apart.
        for entry in choices {
            assert!(valid_time(entry["set_at"].as_str().unwrap()), "{entry}");
        }
        let shown: Vec<Value> = choices
            .iter()
            .cloned()
            .map(|mut entry| {
                entry.as_object_mut().unwrap().remove("set_at");
                entry
            })
            .collect();
        assert_eq!(
            shown,
            [
                json!({
                    "node": key(1), "rule": "include", "patterns": ["*.pdf"],
                    "kind": "folder", "path": "Papers", "present": true,
                }),
                json!({
                    "node": key(2), "rule": "exclude", "patterns": [],
                    "kind": "file", "path": "Papers/a b.pdf", "present": true,
                }),
                json!({
                    "node": "root", "rule": "include", "patterns": [],
                    "kind": "folder", "path": "", "present": true,
                }),
            ]
        );
        // The fixture is what the front end reads, so a real entry has its fields.
        let fixture: Value =
            serde_json::from_str(include_str!("../testdata/home/choose_reply.json")).unwrap();
        let fields = |entry: &Value| {
            let mut names: Vec<String> = entry.as_object().unwrap().keys().cloned().collect();
            names.sort();
            names
        };
        for entry in choices {
            assert_eq!(fields(entry), fields(&fixture["choices"][0]));
        }

        set(&pool, vec![include(&key(1), &["*.md", "*.txt"])]).await;
        let stored = all(&pool, CHOICES).await;
        assert_eq!(stored.len(), 3, "{stored:?}");
        assert_eq!(stored[0]["_key"], json!(format!("{}-include", key(1))));
        assert_eq!(stored[0]["patterns"], json!(["*.md", "*.txt"]));

        // What every other reader of the choices sees.
        let choices = home::choices(&pool).await.unwrap();
        let (papers, a) = (key(1), key(2));
        let above = [papers.as_str(), "root"];
        assert!(choices.covers(&key(9), "x.md", above));
        assert!(!choices.covers(&key(9), "x.pdf", above));
        assert!(!choices.covers(&a, "a b.md", above));
        assert!(choices.covers(&key(9), "x.pdf", ["root"]));
    })
    .await;
}

#[tokio::test]
async fn include_and_exclude_on_one_folder_are_two_rows() {
    with_home("choice_two_rules", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "logs", folder(1))]).await;
        let both = || vec![include(&key(1), &[]), exclude(&key(1), &["*.log"])];
        let (in_key, out_key) = (format!("{}-include", key(1)), format!("{}-exclude", key(1)));
        let reply = set(&pool, both()).await;
        assert_eq!(held(&reply), [out_key.clone(), in_key.clone()]);

        // With a rule, only that one goes.
        let reply = edit(&pool, vec![], vec![unchoose(&key(1), Some(Rule::Exclude))])
            .await
            .unwrap();
        assert_eq!(held(&reply), std::slice::from_ref(&in_key));

        set(&pool, both()).await;
        let reply = edit(&pool, vec![], vec![unchoose(&key(1), None)])
            .await
            .unwrap();
        assert_eq!(reply, json!({"choices": [], "more": false}));
        assert!(all(&pool, CHOICES).await.is_empty());

        // `remove` comes first, so one call can take both off and set one.
        set(&pool, both()).await;
        let reply = edit(
            &pool,
            vec![include(&key(1), &["*.md"])],
            vec![unchoose(&key(1), None)],
        )
        .await
        .unwrap();
        assert_eq!(held(&reply), [in_key]);
        assert_eq!(reply["choices"][0]["patterns"], json!(["*.md"]));
    })
    .await;
}

#[tokio::test]
async fn one_bad_choice_changes_nothing() {
    with_home("choice_one_bad", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "a", folder(1))]).await;
        let text = refusal(
            &pool,
            vec![include(&key(1), &[]), include(&key(7), &[])],
            vec![],
        )
        .await;
        assert_eq!(
            text,
            refusal_text(&format!(
                "node {} is not a present row of the home map",
                key(7)
            ))
        );
        assert!(all(&pool, CHOICES).await.is_empty());
    })
    .await;
}

#[tokio::test]
async fn a_choice_on_a_gone_or_closed_or_unknown_row_is_refused() {
    with_home("choice_refused", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "notes", folder(1)),
                add(2, "root", ".cache", closed_folder(2)),
                add(3, &key(1), "a.md", file(3)),
            ],
        )
        .await;
        insert_read_file(&pool, 4, &key(1), "read.md").await;
        set(&pool, vec![include(&key(4), &[])]).await;
        applied(&pool, 1, vec![gone(4)]).await;

        let not_present = |n: u32| format!("node {} is not a present row of the home map", key(n));
        let closed = format!(
            "folder {} is closed, and the map holds nothing inside it",
            key(2)
        );
        for (choice, reason) in [
            (include(&key(4), &[]), not_present(4)),
            (include(&key(7), &[]), not_present(7)),
            (exclude(&key(2), &[]), closed),
            (
                include(&key(3), &["*.md"]),
                "a choice on a file holds no patterns".into(),
            ),
        ] {
            assert_eq!(
                refusal(&pool, vec![choice], vec![]).await,
                refusal_text(&reason)
            );
        }

        // The choice made before the file went stands on its kept row, and a
        // choice on a row that is gone can still be taken back.
        let reply = listed(&pool).await.unwrap();
        assert_eq!(held(&reply), [format!("{}-include", key(4))]);
        assert_eq!(reply["choices"][0]["present"], false);
        assert_eq!(reply["choices"][0]["path"], "notes/read.md");
        let reply = edit(&pool, vec![], vec![unchoose(&key(4), None)])
            .await
            .unwrap();
        assert_eq!(held(&reply), Vec::<String>::new());
    })
    .await;
}

#[tokio::test]
async fn a_choice_follows_a_renamed_folder() {
    with_home("choice_renamed", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "old", folder(1)),
                add(2, &key(1), "deep", folder(2)),
            ],
        )
        .await;
        let reply = set(&pool, vec![include(&key(2), &[])]).await;
        assert_eq!(reply["choices"][0]["path"], "old/deep");
        applied(
            &pool,
            1,
            vec![json!({"op": "move", "key": key(1), "parent": "root", "name": "new"})],
        )
        .await;
        let reply = listed(&pool).await.unwrap();
        assert_eq!(held(&reply), [format!("{}-include", key(2))]);
        assert_eq!(reply["choices"][0]["path"], "new/deep");
    })
    .await;
}

#[tokio::test]
async fn a_choice_whose_row_left_the_map_is_dropped() {
    with_home("choice_dropped", |pool| async move {
        applied(
            &pool,
            0,
            vec![
                add(1, "root", "a", folder(1)),
                add(2, "root", "b", folder(2)),
                add(3, "root", "c.md", file(3)),
            ],
        )
        .await;
        set(
            &pool,
            vec![
                include(&key(1), &[]),
                include(&key(3), &[]),
                exclude("root", &[]),
            ],
        )
        .await;
        // Nothing was read from either, so both rows leave the map.
        applied(&pool, 1, vec![gone(1), gone(3)]).await;

        // A call that sets nothing drops nothing, and shows no such choice.
        let reply = listed(&pool).await.unwrap();
        assert_eq!(held(&reply), ["root-exclude"]);
        assert_eq!(all(&pool, CHOICES).await.len(), 3);

        let reply = set(&pool, vec![include(&key(2), &[])]).await;
        let left = [format!("{}-include", key(2)), "root-exclude".into()];
        assert_eq!(held(&reply), left);
        let stored = all(&pool, CHOICES).await;
        let keys: Vec<&str> = stored.iter().map(|c| c["_key"].as_str().unwrap()).collect();
        assert_eq!(keys, left);
    })
    .await;
}

#[tokio::test]
async fn the_501st_choice_is_refused() {
    with_home("choice_501", |pool| async move {
        let max = MAX_CHOICES as u32;
        let ops = (1..=max + 110)
            .map(|n| add(n, "root", &format!("{n}.md"), file(n)))
            .collect();
        applied(&pool, 0, ops).await;
        let docs: Vec<Value> = (1..=max)
            .map(|n| stored_choice(&key(n), "include", json!([])))
            .collect();
        insert(&pool, CHOICES, &docs).await;

        // Full is accepted, by the readers and by a call that replaces a choice.
        home::choices(&pool).await.unwrap();
        let reply = set(&pool, vec![include(&key(1), &[])]).await;
        assert_eq!(held(&reply).len(), MAX_CHOICES);
        assert_eq!(reply["more"], false);

        let text = refusal(&pool, vec![include(&key(max + 1), &[])], vec![]).await;
        assert_eq!(
            text,
            refusal_text("one map holds at most 500 choices and this one would hold 501")
        );

        // A 501st row that came another way stops the readers.
        let over = stored_choice(&key(max + 1), "include", json!([]));
        insert(&pool, CHOICES, &[over]).await;
        let damaged = damaged_text(&format!("{}-include", key(max + 1)));
        let error = home::choices(&pool).await.unwrap_err();
        assert_eq!(error.to_string(), damaged);
        assert_eq!(listed(&pool).await.unwrap_err().to_string(), damaged);

        // Past what one full call on a full map could make, the rows are not
        // counted one by one.
        let more: Vec<Value> = (max + 2..=max + 110)
            .map(|n| stored_choice(&key(n), "include", json!([])))
            .collect();
        insert(&pool, CHOICES, &more).await;
        let text = refusal(&pool, vec![include(&key(1), &[])], vec![]).await;
        assert_eq!(
            text,
            refusal_text("one map holds at most 500 choices and this one would hold more than 600")
        );

        // A call that only removes is held to no limit, so the map can be brought
        // down. The list fails until it is down, and says that the change is stored.
        let off = |from: u32, to: u32| (from..=to).map(|n| unchoose(&key(n), None)).collect();
        let error = edit(&pool, vec![], off(1, 100)).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            stored_text(&format!("{}-include", key(601)))
        );
        assert_eq!(all(&pool, CHOICES).await.len(), 510);
        let reply = edit(&pool, vec![], off(101, 110)).await.unwrap();
        assert_eq!(held(&reply).len(), MAX_CHOICES);
    })
    .await;
}

/// The error of a call whose change was stored and whose list met a bad row.
fn stored_text(key: &str) -> String {
    format!(
        "service error: the choices were changed as asked, and only the list of them could not be \
         read: home_choices holds a row that home_choose does not write: {key}"
    )
}

fn damaged_text(key: &str) -> String {
    format!("service error: home_choices holds a row that home_choose does not write: {key}")
}

#[tokio::test]
async fn a_stored_choice_that_breaks_the_rules_stops_every_reader() {
    with_home("choice_damaged", |pool| async move {
        applied(&pool, 0, vec![add(1, "root", "a", folder(1))]).await;
        set(&pool, vec![include("root", &[])]).await;

        let node = key(1);
        let include_key = format!("{node}-include");
        let good = || stored_choice(&node, "include", json!([]));
        let with = |field: &str, value: Value| {
            let mut row = good();
            row[field] = value;
            row
        };
        for row in [
            with("patterns", json!(vec!["*.md"; 17])),
            with("patterns", json!(["p".repeat(100_000)])),
            with("patterns", json!([5])),
            with("patterns", json!("*.md")),
            with("patterns", Value::Null),
            with("rule", json!("both")),
            with("node", json!("no key")),
            with("node", Value::Null),
            // A second row of one node and rule, under a key of its own.
            with("node", json!("root")),
        ] {
            insert(&pool, CHOICES, std::slice::from_ref(&row)).await;
            for error in [
                home::choices(&pool).await.unwrap_err(),
                listed(&pool).await.unwrap_err(),
            ] {
                assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
                assert_eq!(error.to_string(), damaged_text(&include_key));
            }
            // Setting the same choice again writes a good row in its place.
            set(&pool, vec![include(&node, &[])]).await;
            home::choices(&pool).await.unwrap();
            crud::delete_document(&pool, CHOICES, &include_key)
                .await
                .unwrap();
        }

        // A row that names no node is not taken for one whose row left the map:
        // dropping it could be dropping an exclude. The same for one that is a key
        // but for a newline at its end. The change itself is stored each time.
        for (node, patterns) in [
            (Value::Null, "*.a"),
            (json!(format!("{}\n", key(9))), "*.b"),
        ] {
            insert(&pool, CHOICES, &[with("node", node)]).await;
            let error = edit(&pool, vec![include("root", &[patterns])], vec![])
                .await
                .unwrap_err();
            assert!(matches!(error, HandlerError::ServiceError(_)), "{error:?}");
            assert_eq!(error.to_string(), stored_text(&include_key));
            let stored = all(&pool, CHOICES).await;
            assert_eq!(stored.len(), 2, "{stored:?}");
            assert_eq!(stored[1]["patterns"], json!([patterns]));
            crud::delete_document(&pool, CHOICES, &include_key)
                .await
                .unwrap();
        }
    })
    .await;
}

#[tokio::test]
async fn the_caller_is_recorded_on_the_choice() {
    with_home("choice_caller", |pool| async move {
        let params = ChooseParams {
            set: vec![include("root", &["*.md"])],
            remove: vec![],
            caller: Some("laptop".into()),
        };
        let reply = home::choose(&pool, params).await.unwrap();
        assert_eq!(reply["choices"][0].get("set_by"), None);
        let stored = all(&pool, CHOICES).await;
        assert_eq!(stored[0]["set_by"], "laptop");
        assert_eq!(stored[0]["set_at"], reply["choices"][0]["set_at"]);
        let mut fields: Vec<&str> = stored[0]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .filter(|name| !["_id", "_rev"].contains(name))
            .collect();
        fields.sort_unstable();
        assert_eq!(
            fields,
            ["_key", "node", "patterns", "rule", "set_at", "set_by"]
        );

        // Without a transport there is no name to record.
        set(&pool, vec![exclude("root", &["*.log"])]).await;
        assert_eq!(all(&pool, CHOICES).await[0]["set_by"], "local");
    })
    .await;
}

#[tokio::test]
async fn an_empty_call_writes_nothing() {
    with_home("choice_empty", |pool| async move {
        let reply = listed(&pool).await.unwrap();
        assert_eq!(reply, json!({"choices": [], "more": false}));
        applied(&pool, 0, vec![add(1, "root", "a", folder(1))]).await;
        set(&pool, vec![include(&key(1), &[]), exclude("root", &[])]).await;
        let before = dump(&pool).await;
        let reply = listed(&pool).await.unwrap();
        assert_eq!(held(&reply).len(), 2);
        assert_eq!(dump(&pool).await, before);
    })
    .await;
}

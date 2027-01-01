//! The folder screen over a made-up home and a backend in memory, through the whole
//! router with its guard.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::os::unix::fs::{PermissionsExt as _, symlink};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tower::ServiceExt;

use super::marks::{Choices, Stated};
use super::{Folders, routes};
use crate::access::Access;
use crate::calls::tests::{Fake as Calling, fake};
use crate::map::model::Model;
use crate::map::run::MapBackend;
use crate::map::testing::{Locked, is_superuser, put};
use crate::map::walk::Git;
use crate::map::wire::{RowKind, Stored};
use crate::mcp_client::ToolError;
use crate::server::router;

/// The endpoint's rules, as far as a run of the page needs them, in memory.
struct Backend {
    model: Mutex<Model>,
    /// By node and rule: the patterns.
    choices: Mutex<BTreeMap<(String, String), Vec<String>>>,
    /// Every call with its arguments.
    calls: Mutex<Vec<(&'static str, Value)>>,
    /// The files whose bytes are held.
    held: Mutex<HashSet<String>>,
    /// The links that end at what was read of a file.
    links: Mutex<HashMap<String, u64>>,
    /// `home_apply` waits for a permit.
    gate: Semaphore,
}

impl Default for Backend {
    fn default() -> Self {
        Self {
            model: Mutex::default(),
            choices: Mutex::default(),
            calls: Mutex::default(),
            held: Mutex::default(),
            links: Mutex::default(),
            gate: Semaphore::new(1_000),
        }
    }
}

impl Backend {
    fn log(&self, name: &'static str, arguments: &Value) {
        self.calls.lock().unwrap().push((name, arguments.clone()));
    }

    fn stored(&self) -> Stored {
        self.model.lock().unwrap().stored()
    }

    /// The places of the present rows, each with its state.
    fn rows(&self) -> BTreeMap<String, Option<String>> {
        let rows = super::plan::applied(&self.stored(), &[]);
        let places = super::plan::places(&rows);
        places
            .into_iter()
            .map(|(place, key)| (place, rows[key].state.clone()))
            .collect()
    }

    fn places(&self) -> Vec<String> {
        self.rows().into_keys().collect()
    }

    fn state(&self, place: &str) -> Option<String> {
        self.rows()[place].clone()
    }

    fn key(&self, place: &str) -> String {
        self.model.lock().unwrap().key(place)
    }

    fn listed(&self) -> Vec<Value> {
        let kinds: HashMap<String, &str> = self
            .stored()
            .rows
            .iter()
            .map(|row| {
                let kind = match row.kind {
                    RowKind::Folder => "folder",
                    RowKind::File => "file",
                };
                (row.key.clone(), kind)
            })
            .collect();
        let choices = self.choices.lock().unwrap();
        choices
            .iter()
            .map(|((node, rule), patterns)| {
                json!({"node": node, "rule": rule, "patterns": patterns,
                       "kind": kinds.get(node)})
            })
            .collect()
    }

    fn chosen_files(&self) -> Vec<String> {
        let stated: Vec<Stated> = serde_json::from_value(json!(self.listed())).unwrap();
        let choices = Choices::new(stated);
        let rows = super::plan::applied(&self.stored(), &[]);
        rows.iter()
            .filter(|(key, row)| {
                !row.folder
                    && row.present
                    && choices.covers(key, &row.name, super::plan::above(&rows, key))
            })
            .map(|(key, _)| key.clone())
            .collect()
    }
}

impl MapBackend for Backend {
    async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_list", &arguments);
        Ok(self.model.lock().unwrap().page(&arguments, 2_000))
    }

    async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_apply", &arguments);
        let _open = self.gate.acquire().await.unwrap();
        let revision = arguments["revision"].as_u64().unwrap();
        let ops = arguments["ops"].as_array().unwrap();
        let mut model = self.model.lock().unwrap();
        model
            .apply_batch(revision, ops)
            .map_err(|message| ToolError {
                code: "INVALID_PARAMS".into(),
                message,
            })
    }

    async fn choose(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_choose", &arguments);
        {
            let mut choices = self.choices.lock().unwrap();
            for entry in arguments["remove"].as_array().into_iter().flatten() {
                choices.retain(|(node, _), _| entry["node"] != *node);
            }
            for entry in arguments["set"].as_array().into_iter().flatten() {
                let text = |field: &str| entry[field].as_str().unwrap().to_owned();
                let node = (text("node"), text("rule"));
                let patterns = serde_json::from_value(entry["patterns"].clone());
                choices.insert(node, patterns.unwrap_or_default());
            }
        }
        Ok(json!({"choices": self.listed(), "more": false}))
    }

    async fn chosen(&self, _: Option<String>) -> Result<Value, ToolError> {
        let held = self.held.lock().unwrap().clone();
        let rows: Vec<Value> = self
            .chosen_files()
            .into_iter()
            .map(|key| {
                let upload = if held.contains(&key) {
                    "kept"
                } else {
                    "wanted"
                };
                json!({"_key": key, "upload": upload, "content_hash": null})
            })
            .collect();
        Ok(json!({"rows": rows, "next": null, "limits": {"max_file": null}}))
    }

    async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_put", &arguments);
        let key = arguments["key"].as_str().unwrap().to_owned();
        self.held.lock().unwrap().insert(key.clone());
        Ok(
            json!({"key": key, "held": true, "received": arguments["size"],
                  "part_bytes": 8 << 20}),
        )
    }

    async fn ingest(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_ingest", &arguments);
        let chosen = self.chosen_files();
        let held = self.held.lock().unwrap().clone();
        let rows = self.stored().rows;
        let mut model = self.model.lock().unwrap();
        let files = rows
            .iter()
            .filter(|row| row.present && row.kind == RowKind::File);
        for (at, row) in files.enumerate() {
            if chosen.contains(&row.key) && held.contains(&row.key) {
                model.set_read_at(at);
            }
        }
        Ok(json!({"job_id": null, "status": "nothing_to_read"}))
    }

    async fn job(&self, _: &str) -> Result<Value, ToolError> {
        unreachable!("no job is started")
    }

    async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_forget", &arguments);
        let flag = |name: &str| arguments[name].as_bool().unwrap();
        let (dry, with_links, gone_only) = (flag("dry_run"), flag("with_links"), flag("gone_only"));
        let chosen = self.chosen_files();
        let links = self.links.lock().unwrap().clone();
        let (mut removed, mut kept, mut readings) = (0, 0, Vec::new());
        for row in self.stored().rows {
            let read = row.is_read();
            let covered = chosen.contains(&row.key);
            if !read || (row.present && (covered || gone_only)) {
                continue;
            }
            let linked = links.get(&row.key).copied().unwrap_or_default();
            let done = !dry && (linked == 0 || with_links);
            removed += u64::from(done);
            kept += u64::from(!dry && !done);
            if done {
                self.model.lock().unwrap().unread(&row.key);
            }
            let counts: Value = match linked {
                0 => json!({}),
                links => json!({"edges": links}),
            };
            readings.push(json!({
                "file": row.key, "reading": null, "name": row.name,
                "why": if row.present { "not_chosen" } else { "gone" },
                "links": counts, "done": done,
            }));
        }
        Ok(
            json!({"dry_run": dry, "removed": removed, "kept_for_links": kept,
                  "next": null, "readings": readings}),
        )
    }
}

const HOST: &str = "127.0.0.1:4321";
const ROUTES: [&str; 5] = ["marks", "list", "plan", "ingest", "run"];

struct Screen {
    app: Router,
    cookie: String,
    page_key: String,
    home: tempfile::TempDir,
    backend: Arc<Backend>,
}

fn calls() -> Arc<crate::calls::Calls<Calling>> {
    fake(1000, crate::calls::tests::from_files)
}

async fn open(folders: Option<Router>) -> (Router, String, String) {
    let calls = calls();
    let access = Access::new(HOST.parse().unwrap(), calls.database().to_owned());
    let link = access.link();
    let app = router(calls, Arc::new(access), folders);
    let uri = link.strip_prefix("http://127.0.0.1:4321").unwrap();
    let request = Request::get(uri).header(header::HOST, HOST);
    let opened = app
        .clone()
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let cookie = opened.headers()[header::SET_COOKIE].to_str().unwrap();
    let cookie = cookie.split(';').next().unwrap().to_owned();
    let page = to_bytes(opened.into_body(), 1 << 20).await.unwrap();
    let page = String::from_utf8(page.to_vec()).unwrap();
    let (_, rest) = page.split_once("page-key\" content=\"").unwrap();
    let page_key = rest.split_once('"').unwrap().0.to_owned();
    (app, cookie, page_key)
}

/// A screen over a home folder with these files.
async fn screen(files: &[&str]) -> Screen {
    let home = tempfile::tempdir().unwrap();
    for file in files {
        put(home.path(), file, "text");
    }
    let backend = Arc::new(Backend::default());
    let folders = Folders::of(
        Arc::clone(&backend),
        Some(home.path().as_os_str().to_owned()),
        Git::Nothing,
    );
    let (app, cookie, page_key) = open(folders.map(routes)).await;
    Screen {
        app,
        cookie,
        page_key,
        home,
        backend,
    }
}

fn marks(mapped: &[&str], embedded: &[&str]) -> Value {
    json!({"mapped": mapped, "not_mapped": [], "embedded": embedded, "not_embedded": []})
}

impl Screen {
    /// The headers that the page sends.
    fn headers(&self) -> Vec<(&'static str, String)> {
        vec![
            ("host", HOST.into()),
            ("cookie", self.cookie.clone()),
            ("x-hades-page-key", self.page_key.clone()),
            ("x-hades-database", "laptop_kb".into()),
            ("x-hades-workspace", "1".into()),
            ("origin", format!("http://{HOST}")),
        ]
    }

    async fn send(
        &self,
        route: &str,
        headers: &[(&'static str, String)],
        body: String,
    ) -> (StatusCode, Value) {
        let uri = format!("/api/folders/{route}");
        let mut request = Request::builder().method(Method::POST).uri(uri);
        for (name, value) in headers {
            request = request.header(*name, value);
        }
        let request = request.body(Body::from(body)).unwrap();
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 24).await.unwrap();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        (status, serde_json::from_str(&text).unwrap_or(json!(text)))
    }

    async fn post(&self, route: &str, body: Value) -> (StatusCode, Value) {
        self.send(route, &self.headers(), body.to_string()).await
    }

    async fn ok(&self, route: &str, body: Value) -> Value {
        let (status, value) = self.post(route, body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {value}");
        value
    }

    async fn refused(&self, route: &str, body: Value) -> (String, String) {
        let (status, value) = self.post(route, body).await;
        assert_ne!(status, StatusCode::OK, "{route}: {value}");
        let text = |name: &str| value[name].as_str().unwrap_or_default().to_owned();
        (text("code"), text("error"))
    }

    async fn plan(&self, marks: &Value) -> Value {
        self.ok("plan", json!({"marks": marks})).await
    }

    /// Starts the run of a plan and waits for its end.
    async fn ingest(&self, plan: &Value, yes: [bool; 3]) -> Value {
        let [confirmed, remove_gone, with_links] = yes;
        let body = json!({"plan": plan["plan"], "confirmed": confirmed,
                          "remove_gone": remove_gone, "with_links": with_links});
        self.ok("ingest", body).await;
        self.ended().await
    }

    async fn ended(&self) -> Value {
        for _ in 0..2_000 {
            let run = self.ok("run", json!({})).await["run"].clone();
            if run["running"] == false {
                return run;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        panic!("the run does not end");
    }

    /// Plans these marks and runs them, with the question answered.
    async fn take(&self, marks: &Value) -> Value {
        let plan = self.plan(marks).await;
        let run = self.ingest(&plan, [true, false, false]).await;
        assert_eq!(run["error"], Value::Null, "{run}");
        run
    }

    fn settings(&self) -> String {
        std::fs::read_to_string(self.home.path().join(".config/hades/map.yaml")).unwrap_or_default()
    }

    fn write_settings(&self, text: &str) {
        put(self.home.path(), ".config/hades/map.yaml", text);
    }

    fn path(&self, rel: &str) -> std::path::PathBuf {
        self.home.path().join(rel)
    }

    /// Everything that was sent to the endpoint.
    fn sent(&self) -> String {
        format!("{:?}", self.backend.calls.lock().unwrap())
    }
}

#[tokio::test]
async fn each_route_stands_behind_the_guard() {
    let screen = screen(&["Docs/a.md"]).await;
    let none = marks(&[], &[]);
    for route in ROUTES {
        let body = match route {
            "list" => json!({"at": "", "hidden": false}),
            "plan" => json!({"marks": none}),
            "ingest" => json!({"plan": "x", "confirmed": false, "remove_gone": false}),
            _ => json!({}),
        };
        for (name, value, status) in [
            ("cookie", None, StatusCode::UNAUTHORIZED),
            ("x-hades-page-key", None, StatusCode::UNAUTHORIZED),
            (
                "origin",
                Some("http://example.invalid"),
                StatusCode::FORBIDDEN,
            ),
            ("origin", None, StatusCode::FORBIDDEN),
            ("x-hades-workspace", None, StatusCode::FORBIDDEN),
            ("x-hades-database", Some("other"), StatusCode::CONFLICT),
        ] {
            let mut headers = screen.headers();
            headers.retain(|(held, _)| *held != name);
            headers.extend(value.map(|value| (name, value.to_owned())));
            let (got, value) = screen.send(route, &headers, body.to_string()).await;
            assert_eq!(got, status, "{route} without {name}: {value}");
        }
        assert!(screen.sent() == "[]", "{route}");
    }
    assert_eq!(screen.settings(), "");
}

#[tokio::test]
async fn without_the_screen_there_is_no_route_and_no_page() {
    assert!(Folders::of(Arc::new(Backend::default()), None, Git::Nothing).is_none());
    let relative = Some("home".into());
    assert!(Folders::of(Arc::new(Backend::default()), relative, Git::Nothing).is_none());
    for (folders, has) in [(None, false), (Some(()), true)] {
        let screen = screen(&[]).await;
        let (app, cookie, page_key) = match folders {
            None => open(None).await,
            Some(()) => (screen.app, screen.cookie, screen.page_key),
        };
        for uri in [
            "/folders",
            "/folders.js",
            "/folders-model.js",
            "/folders.css",
        ] {
            let request = Request::get(uri)
                .header(header::HOST, HOST)
                .header("cookie", &cookie);
            let request = request.body(Body::empty()).unwrap();
            let status = app.clone().oneshot(request).await.unwrap().status();
            assert_eq!(status == StatusCode::OK, has, "{uri}");
        }
        let request = Request::get("/api/start")
            .header(header::HOST, HOST)
            .header("cookie", &cookie)
            .header("x-hades-page-key", &page_key);
        let request = request.body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let start: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(start["folders"], has, "{start}");
    }
}

#[tokio::test]
async fn a_body_too_long_or_of_another_shape_is_refused_without_its_words() {
    let screen = screen(&[]).await;
    let long = "x".repeat(super::MAX_BODY + 1);
    let (status, _) = screen.send("plan", &screen.headers(), long).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    for (route, body) in [
        ("marks", json!({"secretname": 1})),
        ("list", json!({"at": "", "hidden": false, "secretname": 1})),
        ("plan", json!({"marks": {"secretname": []}})),
        ("ingest", json!({"plan": "secretname"})),
        ("run", json!(["secretname"])),
    ] {
        let (code, error) = screen.refused(route, body).await;
        assert_eq!(code, "INVALID_PARAMS", "{route}");
        assert!(!error.contains("secretname"), "{error}");
    }
    let many: Vec<String> = (0..=super::MAX_MARKS).map(|n| n.to_string()).collect();
    let many = json!({"marks": {"mapped": many, "not_mapped": [], "embedded": [],
                                "not_embedded": []}});
    assert_eq!(screen.refused("plan", many).await.0, "BAD_PLACE");
}

#[tokio::test]
async fn a_place_that_is_not_plain_and_below_the_home_folder_is_refused() {
    let screen = screen(&["Docs/secretname/a.md"]).await;
    symlink("Docs", screen.path("other")).unwrap();
    for place in [
        "..",
        "Docs/..",
        "Docs/../Docs",
        "/etc",
        "Docs//secretname",
        "Docs/./secretname",
        "Docs/",
        "Docs\0",
        "other",
        "other/secretname",
    ] {
        for list in ["mapped", "not_mapped", "embedded", "not_embedded"] {
            // A link at the last part of not_mapped is the walk's to refuse.
            if place == "other" && list == "not_mapped" {
                continue;
            }
            let mut body = marks(&["Docs"], &[]);
            body[list] = json!([place]);
            let (code, error) = screen.refused("plan", json!({"marks": body})).await;
            assert_eq!(code, "BAD_PLACE", "{list} {place:?}: {error}");
            assert!(!error.contains("secretname"), "{error}");
        }
        let asked = json!({"at": place, "hidden": true});
        assert_eq!(
            screen.refused("list", asked).await.0,
            "BAD_PLACE",
            "{place:?}"
        );
    }
    assert_eq!(screen.sent(), "[]");
    assert_eq!(screen.settings(), "");
}

#[tokio::test]
async fn private_closed_and_key_folders_cannot_be_marked_by_a_made_up_request() {
    let screen = screen(&[
        "Hidden/a.md",
        "Shut/a.md",
        ".ssh/id",
        ".config/hades/x",
        ".claude/todos/t",
        ".claude/plans/p.md",
        ".claude/projects/n/memory/m.md",
        "Docs/.aws/credentials",
    ])
    .await;
    symlink(".ssh", screen.path("Docs/keys")).unwrap();
    screen.write_settings("private:\n- Hidden\nclosed:\n- Shut\n");
    let before = screen.settings();
    for place in [
        "Hidden",
        "Shut",
        ".ssh",
        ".config/hades",
        ".claude",
        ".claude/todos",
        ".claude/projects",
        "Docs/.aws",
    ] {
        for list in ["mapped", "embedded"] {
            let mut body = marks(&[], &[]);
            body[list] = json!([place]);
            let (code, error) = screen.refused("plan", json!({"marks": body})).await;
            assert_eq!(code, "BAD_PLACE", "{list} {place}: {error}");
        }
    }
    for at in ["Hidden", ".ssh", "Docs/.aws", ".claude/todos"] {
        let asked = json!({"at": at, "hidden": true});
        assert_eq!(screen.refused("list", asked).await.0, "BAD_PLACE", "{at}");
    }
    assert_eq!(screen.sent(), "[]");
    assert_eq!(screen.settings(), before);
    let allowed = marks(
        &[".claude/plans", ".claude/projects/n/memory"],
        &[".claude/plans"],
    );
    let run = screen.take(&allowed).await;
    assert_eq!(run["part"], "done", "{run}");
    assert_eq!(
        screen.backend.state(".claude/plans/p.md"),
        Some("current".into())
    );
    assert!(!screen.sent().contains("todos"));
}

#[tokio::test]
async fn the_tree_shows_locks_and_what_is_stored() {
    let screen = screen(&[
        "Docs/old/a.md",
        "Docs/b.md",
        "Hidden/a.md",
        "Shut/a.md",
        "node_modules/x",
        "loose.txt",
        ".ssh/id",
        ".claude/plans/p.md",
        ".claude/projects/n/memory/m.md",
    ])
    .await;
    screen.write_settings("private:\n- Hidden\nclosed:\n- Shut\n");
    let root = screen.ok("list", json!({"at": "", "hidden": false})).await;
    assert_eq!(root["files"], 1);
    let by_name = |answer: &Value| -> BTreeMap<String, Value> {
        let rows = answer["rows"].as_array().unwrap();
        rows.iter()
            .map(|row| (row["name"].as_str().unwrap().to_owned(), row.clone()))
            .collect()
    };
    let rows = by_name(&root);
    assert_eq!(
        rows.keys().collect::<Vec<_>>(),
        ["Docs", "Hidden", "Shut", "node_modules"]
    );
    assert_eq!(rows["Hidden"]["lock"], "private");
    assert_eq!(rows["Hidden"]["has_folders"], false);
    assert_eq!(rows["Hidden"]["files"], 0);
    assert_eq!(rows["Shut"]["lock"], "closed");
    assert_eq!(rows["node_modules"]["lock"], "skipped");
    assert_eq!(rows["Docs"]["lock"], Value::Null);
    assert_eq!(rows["Docs"]["has_folders"], true);
    assert_eq!(rows["Docs"]["files"], 1);
    assert_eq!(rows["Docs"]["stored"], Value::Null);

    let all = by_name(&screen.ok("list", json!({"at": "", "hidden": true})).await);
    assert_eq!(all[".ssh"]["lock"], "keys");
    assert_eq!(all[".ssh"]["has_folders"], false);
    assert_eq!(all[".claude"]["lock"], "keys");
    assert_eq!(all[".claude"]["has_folders"], true);
    let claude = screen
        .ok("list", json!({"at": ".claude", "hidden": true}))
        .await;
    assert_eq!(by_name(&claude)["plans"]["lock"], Value::Null);

    screen.take(&marks(&["Docs"], &["Docs/old"])).await;
    let rows = by_name(&screen.ok("list", json!({"at": "", "hidden": false})).await);
    assert_eq!(rows["Docs"]["stored"], "mapped");
    assert_eq!(rows["Docs"]["waiting"], 0);
    let docs = screen
        .ok("list", json!({"at": "Docs", "hidden": false}))
        .await;
    assert_eq!(by_name(&docs)["old"]["stored"], "embedded");
    put(screen.home.path(), "Docs/old/new.md", "text");
}

#[tokio::test]
async fn two_marks_are_run_and_a_folder_without_one_is_in_no_request() {
    let screen = screen(&[
        "Docs/a.md",
        "Code/main.rs",
        "Photosecret/holidaysecret.md",
        "deep/waysecret/inner/x.md",
        "deep/othersecret/y.md",
    ])
    .await;
    screen.write_settings("# mine\n# kept\nsecrets: []\n");
    let wanted = marks(&["Docs", "Code", "deep/waysecret/inner"], &["Docs"]);
    let plan = screen.plan(&wanted).await;
    assert_eq!(plan["map"]["add"], 5, "{plan}");
    assert_eq!(plan["embed"]["files"], 1, "{plan}");
    assert_eq!(plan["way"], json!(["deep", "deep/waysecret"]));
    // A plan writes nothing.
    assert_eq!(screen.settings(), "# mine\n# kept\nsecrets: []\n");
    assert!(screen.backend.places().is_empty());
    let run = screen.ingest(&plan, [false; 3]).await;
    assert_eq!(run["part"], "done", "{run}");
    assert_eq!(
        run["summary"],
        "Read 0 files and removed what was read of 0 files."
    );
    assert_eq!(screen.backend.state("Docs/a.md"), Some("current".into()));
    assert_eq!(screen.backend.state("Code/main.rs"), Some("mapped".into()));
    for name in ["Photosecret", "holidaysecret", "othersecret"] {
        assert!(!screen.sent().contains(name), "{name}");
    }
    let text = screen.settings();
    assert!(
        text.starts_with("# mine\n# kept\nsecrets: []\nmapped:\n"),
        "{text}"
    );
    let file = screen.path(".config/hades/map.yaml");
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    let before = screen.path(".config/hades/map.yaml.before");
    assert_eq!(
        std::fs::read_to_string(before).unwrap(),
        "# mine\n# kept\nsecrets: []\n"
    );

    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["first"], false);
    assert_eq!(answer["marks"]["embedded"], json!(["Docs"]), "{answer}");
    assert_eq!(answer["missing"], json!([]));
    assert_eq!(answer["other_disks"], json!([]));
    assert_eq!(answer["run"]["part"], "done");

    // A new folder at the top stays out, one inside a marked folder goes in.
    put(screen.home.path(), "Newsecret/a.md", "text");
    put(screen.home.path(), "Docs/inside/a.md", "text");
    screen.take(&wanted).await;
    assert!(!screen.sent().contains("Newsecret"));
    assert!(
        screen
            .backend
            .places()
            .contains(&"Docs/inside/a.md".to_owned())
    );
}

#[tokio::test]
async fn what_a_run_removes_needs_the_yes() {
    let screen = screen(&["Docs/a.md", "Docs/b.md", "Code/c.md"]).await;
    let both = marks(&["Docs", "Code"], &["Docs"]);
    screen.take(&both).await;

    // Embed off: the text goes, the names stay.
    let off = marks(&["Docs", "Code"], &[]);
    let plan = screen.plan(&off).await;
    assert_eq!(plan["remove"]["not_embedded"], 2, "{plan}");
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false});
    assert_eq!(screen.refused("ingest", body).await.0, "CONFIRM");
    assert_eq!(screen.backend.state("Docs/a.md"), Some("current".into()));
    screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(screen.backend.state("Docs/a.md"), Some("mapped".into()));

    // Map off: the names go too.
    let plan = screen.plan(&marks(&["Code"], &[])).await;
    assert_eq!(plan["map"]["take_off"], 1, "{plan}");
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false});
    assert_eq!(screen.refused("ingest", body).await.0, "CONFIRM");
    assert!(screen.backend.places().contains(&"Docs/a.md".to_owned()));
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(screen.backend.places(), ["Code", "Code/c.md"]);
}

#[tokio::test]
async fn deleted_files_and_linked_documents_have_boxes_of_their_own() {
    let screen = screen(&["Docs/a.md", "Docs/b.md", "Docs/c.md", "Docs/d.md"]).await;
    let all = marks(&["Docs"], &["Docs"]);
    screen.take(&all).await;
    std::fs::remove_file(screen.path("Docs/a.md")).unwrap();
    let plan = screen.plan(&all).await;
    assert_eq!(plan["remove"]["gone"], 1, "{plan}");
    let run = screen.ingest(&plan, [false; 3]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    let read = |screen: &Screen| {
        let rows = screen.backend.stored().rows;
        rows.iter().filter(|row| row.is_read()).count()
    };
    assert_eq!(read(&screen), 4);
    let plan = screen.plan(&all).await;
    screen.ingest(&plan, [true, true, false]).await;
    assert_eq!(read(&screen), 3);

    let linked = screen.backend.key("Docs/b.md");
    screen.backend.links.lock().unwrap().insert(linked, 2);
    let off = marks(&["Docs"], &[]);
    screen.take(&off).await;
    assert_eq!(read(&screen), 1);
    let plan = screen.plan(&off).await;
    assert_eq!(plan["remove"]["linked"], 1, "{plan}");
    assert_eq!(plan["linked"], json!(["Docs/b.md"]));
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["kept_for_links"], 1, "{run}");
    assert_eq!(read(&screen), 1);
    let plan = screen.plan(&off).await;
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false,
                      "with_links": true});
    assert_eq!(screen.refused("ingest", body).await.0, "CONFIRM");
    let run = screen.ingest(&plan, [true, false, true]).await;
    assert_eq!(run["links_cut"], 2, "{run}");
    assert_eq!(read(&screen), 0);
}

#[tokio::test]
async fn a_large_removal_is_accepted_by_the_question_alone() {
    let files: Vec<String> = (0..20).map(|n| format!("Docs/f{n}.md")).collect();
    let mut files: Vec<&str> = files.iter().map(String::as_str).collect();
    files.push("Code/a.md");
    let screen = screen(&files).await;
    let both = marks(&["Docs", "Code"], &[]);
    screen.take(&both).await;
    for file in &files[..20] {
        std::fs::remove_file(screen.path(file)).unwrap();
    }
    let plan = screen.plan(&both).await;
    assert_eq!(plan["map"]["take_off"], 1, "{plan}");
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false});
    assert_eq!(screen.refused("ingest", body).await.0, "CONFIRM");
    assert_eq!(screen.backend.places().len(), 23);
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(screen.backend.places(), ["Code", "Code/a.md", "Docs"]);
}

#[tokio::test]
async fn a_plan_that_is_old_writes_and_sends_nothing() {
    let screen = screen(&["Docs/a.md"]).await;
    let wanted = marks(&["Docs"], &[]);
    let refused = |plan: &Value| {
        json!({"plan": plan["plan"], "confirmed": true,
                                        "remove_gone": false})
    };
    let first = screen.plan(&wanted).await;
    let second = screen.plan(&wanted).await;
    assert_eq!(
        screen.refused("ingest", refused(&first)).await.0,
        "PLAN_OLD"
    );
    put(screen.home.path(), "Docs/b.md", "text");
    assert_eq!(
        screen.refused("ingest", refused(&second)).await.0,
        "PLAN_OLD"
    );
    let third = screen.plan(&wanted).await;
    screen.write_settings("secrets: []\n");
    assert_eq!(
        screen.refused("ingest", refused(&third)).await.0,
        "PLAN_OLD"
    );
    assert_eq!(screen.settings(), "secrets: []\n");
    assert!(!screen.sent().contains("home_apply"));
    // A refusal leaves no run behind.
    assert_eq!(screen.ok("run", json!({})).await["run"], Value::Null);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_most_one_run_goes_at_a_time() {
    let screen = screen(&["Docs/a.md"]).await;
    let wanted = marks(&["Docs"], &[]);
    let plan = screen.plan(&wanted).await;
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false});
    let all = screen.backend.gate.available_permits() as u32;
    let shut = screen.backend.gate.acquire_many(all).await.unwrap();
    let (first, second) = tokio::join!(
        screen.post("ingest", body.clone()),
        screen.post("ingest", body.clone())
    );
    let mut codes = [first, second].map(|(status, value)| match status {
        StatusCode::OK => "started".to_owned(),
        _ => value["code"].as_str().unwrap().to_owned(),
    });
    codes.sort();
    assert_eq!(codes, ["RUNNING", "started"]);
    assert_eq!(
        screen.refused("plan", json!({"marks": wanted})).await.0,
        "RUNNING"
    );
    // A page that is opened during the run sees it.
    assert_eq!(screen.ok("marks", json!({})).await["run"]["running"], true);
    drop(shut);
    assert_eq!(screen.ended().await["part"], "done");
    let applies = screen.sent().matches("home_apply").count();
    assert_eq!(applies, 1);
}

#[tokio::test]
async fn a_settings_file_that_cannot_be_written_changes_nothing() {
    let screen = screen(&["Docs/a.md", "elsewhere.yaml"]).await;
    let wanted = marks(&["Docs"], &[]);
    let body = |plan: &Value| {
        json!({"plan": plan["plan"], "confirmed": false,
                                     "remove_gone": false})
    };
    std::fs::create_dir_all(screen.path(".config/hades")).unwrap();
    symlink(
        "../../elsewhere.yaml",
        screen.path(".config/hades/map.yaml"),
    )
    .unwrap();
    let (_, error) = screen.refused("plan", json!({"marks": wanted})).await;
    assert!(error.contains("link"), "{error}");
    std::fs::remove_file(screen.path(".config/hades/map.yaml")).unwrap();

    if !is_superuser() {
        let plan = screen.plan(&wanted).await;
        let _locked = Locked::with(screen.path(".config/hades"), 0o500);
        screen.refused("ingest", body(&plan)).await;
        assert!(!screen.sent().contains("home_apply"));
        assert_eq!(screen.ok("run", json!({})).await["run"], Value::Null);
    }
}

#[tokio::test]
async fn a_settings_file_written_in_another_way_is_refused_and_says_what_to_do() {
    let screen = screen(&["Docs/a.md", "Code/a.md"]).await;
    let wanted = marks(&["Docs"], &[]);
    for text in [
        "mapped:\n- Code # why\n",
        "mapped: [Code,\n  Docs]\n",
        "{mapped: [Code]}\n",
    ] {
        screen.write_settings(text);
        let (_, error) = screen.refused("plan", json!({"marks": wanted})).await;
        assert!(
            error.contains("comment") || error.contains("by hand"),
            "{text}: {error}"
        );
        assert_eq!(screen.settings(), text);
    }
}

#[tokio::test]
async fn a_file_without_mapped_shows_what_the_map_holds() {
    let screen = screen(&["Docs/a.md", "Code/deep/a.md", ".hidden/a.md"]).await;
    let empty = screen.ok("marks", json!({})).await;
    assert_eq!(empty["first"], true);
    assert_eq!(empty["marks"], marks(&[], &[]));

    screen.take(&marks(&["Docs", "Code"], &["Code"])).await;
    screen.write_settings("private: []\n");
    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["first"], true);
    assert_eq!(
        answer["marks"],
        marks(&["Code", "Docs"], &["Code"]),
        "{answer}"
    );
}

#[tokio::test]
async fn the_entry_of_a_key_folder_is_not_shown_and_a_renamed_one_stops_the_plan() {
    let screen = screen(&[".local/share/keyrings/k", ".local/share/other/a.md"]).await;
    let wanted = marks(&[".local"], &[]);
    screen.take(&wanted).await;
    assert!(screen.settings().contains(".local/share/keyrings"));
    assert!(!screen.sent().contains("keyrings"));
    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["marks"]["not_mapped"], json!([]));
    assert_eq!(answer["missing"], json!([]));
    // The entry stays while the page sends what it was given.
    screen.take(&answer["marks"]).await;
    assert!(screen.settings().contains(".local/share/keyrings"));

    std::fs::rename(
        screen.path(".local/share/keyrings"),
        screen.path(".local/share/oldkeys"),
    )
    .unwrap();
    let answer = screen.ok("marks", json!({})).await;
    let entry = json!([".local/share/keyrings"]);
    assert_eq!(answer["marks"]["not_mapped"], entry, "{answer}");
    assert_eq!(answer["missing"], entry);
    let (code, error) = screen
        .refused("plan", json!({"marks": answer["marks"]}))
        .await;
    assert_eq!(code, "MARK_MISSING");
    assert!(!error.contains("keyrings"), "{error}");
    assert!(!screen.sent().contains("oldkeys"));
    // A page that was not given the entry does not lose it.
    let lacking = json!({"marks": wanted});
    assert_eq!(screen.refused("plan", lacking).await.0, "MARK_MISSING");
    // The person takes the mark off.
    let dropped = json!({"marks": wanted, "seen": answer["marks"]["not_mapped"]});
    screen.ok("plan", dropped).await;
}

#[tokio::test]
async fn a_mapped_folder_that_is_gone_is_missing_and_its_rows_go_after_the_question() {
    let screen = screen(&["Docs/a.md", "Code/a.md"]).await;
    let both = marks(&["Docs", "Code"], &[]);
    screen.take(&both).await;
    std::fs::remove_dir_all(screen.path("Docs")).unwrap();
    assert_eq!(
        screen.ok("marks", json!({})).await["missing"],
        json!(["Docs"])
    );
    let plan = screen.plan(&both).await;
    assert_eq!(plan["map"]["take_off"], 1, "{plan}");
    screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(screen.backend.places(), ["Code", "Code/a.md"]);
}

/// A request that never asked for the marks cannot lose an entry of the file.
#[tokio::test]
async fn an_entry_that_the_page_was_not_given_stays_in_the_file() {
    let screen = screen(&["Docs/a.md", "Docs/out/secretname.md"]).await;
    screen.write_settings("mapped:\n- Docs\nnot_mapped:\n- Docs/out\n");
    screen.take(&marks(&["Docs"], &[])).await;
    assert!(screen.settings().contains("Docs/out"));
    // Also after another page asked for the marks: this one was not given it.
    screen.ok("marks", json!({})).await;
    screen.take(&marks(&["Docs"], &[])).await;
    assert!(screen.settings().contains("Docs/out"));
    assert!(!screen.sent().contains("secretname"));
    // One that had it and sends it no more takes it off.
    let body = json!({"marks": marks(&["Docs"], &[]), "seen": ["Docs/out"]});
    let plan = screen.ok("plan", body).await;
    screen.ingest(&plan, [false; 3]).await;
    assert!(!screen.settings().contains("Docs/out"));
}

/// Ingest is never off while a run would do something.
#[tokio::test]
async fn the_plan_counts_all_that_makes_the_map_differ() {
    let screen = screen(&["Docs/a.md", "Docs/b.md"]).await;
    let wanted = marks(&["Docs"], &[]);
    screen.take(&wanted).await;
    let counted = |plan: &Value| {
        let map = &plan["map"];
        let number = |name: &str| map[name].as_u64().unwrap();
        (
            [
                number("add"),
                number("take_off"),
                number("files"),
                number("files_off"),
            ],
            number("other"),
            plan["save"] == true,
        )
    };
    assert_eq!(counted(&screen.plan(&wanted).await), ([0; 4], 0, false));

    put(screen.home.path(), "Docs/new.md", "text");
    let plan = screen.plan(&wanted).await;
    assert_eq!(counted(&plan), ([0, 0, 1, 0], 0, false));
    // A new name, and one that is gone, need no question.
    std::fs::remove_file(screen.path("Docs/a.md")).unwrap();
    let plan = screen.plan(&wanted).await;
    assert_eq!(counted(&plan), ([0, 0, 1, 1], 0, false));
    let run = screen.ingest(&plan, [false; 3]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(
        screen.backend.places(),
        ["Docs", "Docs/b.md", "Docs/new.md"]
    );

    put(screen.home.path(), "Docs/b.md", "longer text");
    assert_eq!(counted(&screen.plan(&wanted).await), ([0; 4], 1, false));
    screen.take(&wanted).await;
    std::fs::rename(screen.path("Docs/b.md"), screen.path("Docs/c.md")).unwrap();
    let (files, other, _) = counted(&screen.plan(&wanted).await);
    assert_eq!((files, other), ([0; 4], 1));
    screen.take(&wanted).await;

    // The settings file gets an entry, and nothing of the map changes.
    std::fs::create_dir_all(screen.path("Docs/.local/share")).unwrap();
    screen.take(&marks(&["Docs", "Docs/.local"], &[])).await;
    std::fs::create_dir(screen.path("Docs/.local/share/keyrings")).unwrap();
    let both = marks(&["Docs", "Docs/.local"], &[]);
    assert_eq!(counted(&screen.plan(&both).await), ([0; 4], 0, true));
}

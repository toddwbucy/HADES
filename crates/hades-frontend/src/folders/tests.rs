//! The folder screen over a made-up home and a backend in memory, through the whole
//! router with its guard.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::os::unix::fs::{PermissionsExt as _, symlink};
use std::sync::atomic::Ordering::Relaxed;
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
    /// The files that have an edge to what a read of them stored, or tried to, with
    /// their names. The backend goes by these edges and not by the rows.
    edges: Mutex<BTreeMap<String, String>>,
    /// The report of the last job, as `hades-cli`'s `home_read` writes it.
    report: Mutex<Value>,
    /// The names of the files whose read fails.
    fails: Mutex<HashSet<String>>,
    /// The links that end at what was read of a file.
    links: Mutex<HashMap<String, u64>>,
    /// The files of one page of `home_forget`, and all on one page without it.
    forget_page: Mutex<Option<usize>>,
    /// Called before `home_forget` answers, with its arguments.
    on_forget: Mutex<Option<OnForget>>,
    /// A backend from before `home_forget` took a list of files.
    no_list: std::sync::atomic::AtomicBool,
    /// With it a job takes a check for each file that it reads, and one more: the
    /// rows turn current one by one.
    slow: std::sync::atomic::AtomicBool,
    /// The rows that the job has yet to turn current, by their number.
    queued: Mutex<VecDeque<usize>>,
    /// `home_list` of the chosen rows fails while a job runs.
    chosen_fails: std::sync::atomic::AtomicBool,
    /// How often it did.
    failed_counts: std::sync::atomic::AtomicUsize,
    /// `home_apply` waits for a permit.
    gate: Semaphore,
    /// And `home_list` for one of these.
    listing: Semaphore,
}

type OnForget = Box<dyn FnMut(&Backend, &Value) + Send>;

impl Default for Backend {
    fn default() -> Self {
        Self {
            model: Mutex::default(),
            choices: Mutex::default(),
            calls: Mutex::default(),
            held: Mutex::default(),
            edges: Mutex::default(),
            report: Mutex::default(),
            fails: Mutex::default(),
            links: Mutex::default(),
            slow: Default::default(),
            queued: Mutex::default(),
            chosen_fails: Default::default(),
            failed_counts: Default::default(),
            forget_page: Mutex::default(),
            on_forget: Mutex::default(),
            no_list: Default::default(),
            gate: Semaphore::new(1_000),
            listing: Semaphore::new(1_000),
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
        let _open = self.listing.acquire().await.unwrap();
        Ok(self.model.lock().unwrap().page(&arguments, 2_000))
    }

    async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_apply", &arguments);
        let _open = self.gate.acquire().await.unwrap();
        let revision = arguments["revision"].as_u64().unwrap();
        let ops = arguments["ops"].as_array().unwrap();
        // What was read of a row that the settings take off goes with it, and the
        // reply says of how many files.
        let taken: Vec<&Value> = ops.iter().filter(|op| op.get("reason").is_some()).collect();
        let read: HashSet<String> = match taken.is_empty() {
            true => HashSet::new(),
            false => self
                .stored()
                .rows
                .into_iter()
                .filter(|row| row.is_read())
                .map(|row| row.key)
                .collect(),
        };
        let mut withheld = 0;
        for op in taken {
            let key = op["key"].as_str().unwrap();
            let edge = self.edges.lock().unwrap().remove(key).is_some();
            withheld += u64::from(edge || read.contains(key));
        }
        let mut model = self.model.lock().unwrap();
        let mut reply = model
            .apply_batch(revision, ops)
            .map_err(|message| ToolError {
                code: "INVALID_PARAMS".into(),
                message,
            })?;
        if withheld > 0 {
            reply["withheld"] = json!({"readings": withheld, "links_cut": 0});
        }
        Ok(reply)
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
        self.log("home_list chosen", &Value::Null);
        if self.chosen_fails.load(Relaxed) && !self.queued.lock().unwrap().is_empty() {
            self.failed_counts.fetch_add(1, Relaxed);
            return Err(ToolError {
                code: "MCP_BUSY".into(),
                message: "busy".into(),
            });
        }
        let states: HashMap<String, Option<String>> = self
            .stored()
            .rows
            .into_iter()
            .map(|row| (row.key, row.state))
            .collect();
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
                let state = states.get(&key).cloned().flatten();
                json!({"_key": key, "upload": upload, "content_hash": null, "state": state})
            })
            .collect();
        Ok(json!({"rows": rows, "next": null, "limits": {"max_file": null}}))
    }

    async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_put", &arguments);
        let key = arguments["key"].as_str().unwrap().to_owned();
        self.held.lock().unwrap().insert(key.clone());
        self.model.lock().unwrap().set_bytes(&key);
        Ok(
            json!({"key": key, "held": true, "received": arguments["size"],
                  "part_bytes": 8 << 20}),
        )
    }

    async fn ingest(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_ingest", &arguments);
        let dry = arguments["dry_run"] == true;
        let slow = self.slow.load(Relaxed);
        let chosen = self.chosen_files();
        let held = self.held.lock().unwrap().clone();
        let rows = self.stored().rows;
        let mut model = self.model.lock().unwrap();
        let files = rows
            .iter()
            .filter(|row| row.present && row.kind == RowKind::File);
        let (mut read, mut failed) = (0, Vec::new());
        for (at, row) in files.enumerate() {
            let waits = row.state.as_deref() != Some("current");
            if waits && chosen.contains(&row.key) && held.contains(&row.key) {
                if dry {
                    read += 1;
                    continue;
                }
                let mut edges = self.edges.lock().unwrap();
                edges.insert(row.key.clone(), row.name.clone());
                if self.fails.lock().unwrap().contains(&row.name) {
                    failed.push(json!({"key": row.key, "reason": "unreadable", "detail": ""}));
                } else {
                    match slow {
                        true => self.queued.lock().unwrap().push_back(at),
                        false => model.set_read_at(at),
                    }
                    read += 1;
                }
            }
        }
        if dry {
            return Ok(
                json!({"dry_run": true, "counts": {"documents": read, "code_files": 0,
                             "cannot_read": 0, "complete": true}}),
            );
        }
        if read == 0 && failed.is_empty() {
            return Ok(json!({"job_id": null, "status": "nothing_to_read"}));
        }
        let outcome = if failed.is_empty() {
            "completed"
        } else {
            "partial"
        };
        *self.report.lock().unwrap() = json!({
            "outcome": outcome, "copies_removed": 0, "analyzers": "in_process",
            "documents": {"read": read, "unchanged": 0, "failed": failed.len()},
            "code": {"read": 0, "unchanged": 0, "failed": 0, "roots": 0},
            "needs_bytes": 0, "left": 0, "drifted": 0, "kept_for_links": 0,
            "withheld": {"readings": 0, "links_cut": 0}, "not_read": [],
            "failed_total": failed.len(), "failed": failed, "names_left": false,
        });
        Ok(json!({"job_id": "00000000000000000000000000000001", "status": "running"}))
    }

    async fn job(&self, job: &str) -> Result<Value, ToolError> {
        let next = self.queued.lock().unwrap().pop_front();
        if let Some(at) = next {
            self.model.lock().unwrap().set_read_at(at);
            return Ok(json!({"job_id": job, "status": "running", "result": null}));
        }
        let data = self.report.lock().unwrap().clone();
        let status = data["outcome"].clone();
        Ok(json!({"job_id": job, "status": status,
                  "result": {"success": status == "completed", "data": data}}))
    }

    async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
        self.log("home_forget", &arguments);
        let hook = self.on_forget.lock().unwrap().take();
        if let Some(mut hook) = hook {
            hook(self, &arguments);
            *self.on_forget.lock().unwrap() = Some(hook);
        }
        // As the endpoint refuses an argument that its tool does not have.
        if self.no_list.load(Relaxed) && arguments.get("files").is_some() {
            return Err(ToolError {
                code: "REFUSED".into(),
                message: "failed to deserialize parameters: unknown field `files`, expected one \
                          of `db`, `dry_run`, `with_links`, `gone_only`, `cursor`"
                    .into(),
            });
        }
        let flag = |name: &str| arguments[name].as_bool().unwrap();
        let (dry, with_links, gone_only) = (flag("dry_run"), flag("with_links"), flag("gone_only"));
        let listed: Option<HashSet<String>> = arguments
            .get("files")
            .map(|files| serde_json::from_value(files.clone()).unwrap());
        let named = |key: &str| listed.as_ref().is_none_or(|listed| listed.contains(key));
        let chosen = self.chosen_files();
        let links = self.links.lock().unwrap().clone();
        let rows: HashMap<String, _> = self
            .stored()
            .rows
            .into_iter()
            .map(|row| (row.key.clone(), row))
            .collect();
        // As `home_forget`: the files with an edge, and the rows of gone files. A
        // row that a read was set on by hand has its edge.
        let mut edges = self.edges.lock().unwrap().clone();
        for row in rows.values() {
            if row.kind == RowKind::File && (row.is_read() || !row.present) {
                edges.insert(row.key.clone(), row.name.clone());
            }
        }
        let (mut removed, mut kept, mut readings) = (0, 0, Vec::new());
        let after = arguments["cursor"].as_str().unwrap_or_default();
        let page = self.forget_page.lock().unwrap().unwrap_or(usize::MAX);
        let mut left = (edges.keys())
            .filter(|key| key.as_str() > after && named(key))
            .peekable();
        let mut next = None;
        for (looked, key) in (&mut left).take(page).enumerate() {
            if looked + 1 == page {
                next = Some(key.clone());
            }
            let row = rows.get(key);
            let gone = row.is_none_or(|row| !row.present);
            if !gone && (chosen.contains(key) || gone_only) {
                continue;
            }
            let linked = links.get(key).copied().unwrap_or_default();
            let done = !dry && (linked == 0 || with_links);
            removed += u64::from(done);
            kept += u64::from(!dry && !done);
            if done {
                self.edges.lock().unwrap().remove(key);
                self.model.lock().unwrap().unread(key);
            }
            let counts: Value = match linked {
                0 => json!({}),
                links => json!({"edges": links}),
            };
            readings.push(json!({
                // A row that left the map has no name any more.
                "file": key, "reading": null, "name": row.map(|row| &row.name),
                "why": if gone { "gone" } else { "not_chosen" },
                "links": counts, "done": done,
            }));
        }
        let next = next.filter(|_| left.peek().is_some());
        let mut reply = json!({"dry_run": dry, "removed": removed, "kept_for_links": kept,
                               "next": next, "readings": readings});
        // At the end of a list, as `home_forget`: what a call without it would remove.
        if listed.is_some() && next.is_none() {
            let others = edges.keys().filter(|key| {
                let gone = rows.get(*key).is_none_or(|row| !row.present);
                let loose = gone || (!chosen.contains(*key) && !gone_only);
                !named(key) && loose && (with_links || !links.contains_key(*key))
            });
            reply["others"] = json!(others.count());
        }
        Ok(reply)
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
    folders: Arc<Folders<Backend>>,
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
    let folders = folders.expect("a home");
    let (app, cookie, page_key) = open(Some(routes(Arc::clone(&folders)))).await;
    Screen {
        folders,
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

    /// The state that a page which loads now is given.
    async fn state(&self) -> Value {
        self.ok("marks", json!({})).await["state"].clone()
    }

    /// The body of a plan of a page that has just loaded.
    async fn body(&self, marks: &Value) -> Value {
        json!({"marks": marks, "from": self.state().await})
    }

    async fn plan(&self, marks: &Value) -> Value {
        let body = self.body(marks).await;
        self.ok("plan", body).await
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
            "plan" => json!({"marks": none, "from": ""}),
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
                                "not_embedded": []}, "from": ""});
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
            let (code, error) = screen
                .refused("plan", json!({"marks": body, "from": ""}))
                .await;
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
            let (code, error) = screen
                .refused("plan", json!({"marks": body, "from": ""}))
                .await;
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
    assert_eq!(run["summary"], "Mapped 5 folders and 3 files. Read 1 file.");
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
        screen
            .refused("plan", json!({"marks": wanted, "from": ""}))
            .await
            .0,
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
    let linked = json!({"marks": wanted, "from": ""});
    let (_, error) = screen.refused("plan", linked).await;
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
        // Some of these texts cannot be loaded either.
        let from = screen.post("marks", json!({})).await.1["state"].clone();
        let body = json!({"marks": wanted, "from": from.as_str().unwrap_or_default()});
        let (_, error) = screen.refused("plan", body).await;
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

    let before = screen.state().await;
    std::fs::rename(
        screen.path(".local/share/keyrings"),
        screen.path(".local/share/oldkeys"),
    )
    .unwrap();
    // The page that loaded before was not given the entry. It loads again.
    let stale = json!({"marks": wanted, "from": before});
    assert_eq!(screen.refused("plan", stale).await.0, "MARKS_OLD");
    let answer = screen.ok("marks", json!({})).await;
    let entry = json!([".local/share/keyrings"]);
    assert_eq!(answer["marks"]["not_mapped"], entry, "{answer}");
    assert_eq!(answer["missing"], entry);
    let body = screen.body(&answer["marks"]).await;
    let (code, error) = screen.refused("plan", body).await;
    assert_eq!(code, "MARK_MISSING");
    assert!(!error.contains("keyrings"), "{error}");
    assert!(!screen.sent().contains("oldkeys"));
    // The person takes the mark off.
    screen.plan(&wanted).await;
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
async fn a_stale_page_takes_nothing_back_that_another_one_wrote() {
    let screen = screen(&["Docs/a.md", "Docs/out/secretname.md", "Code/a.md"]).await;
    let both = marks(&["Docs", "Code"], &[]);
    screen.take(&both).await;
    let loaded = screen.state().await;
    // Another page, or a person in the file, takes a folder out.
    screen.write_settings("mapped:\n- Docs\nnot_mapped:\n- Docs/out\n");
    let stale = json!({"marks": both, "from": loaded});
    let (code, error) = screen.refused("plan", stale).await;
    assert_eq!(code, "MARKS_OLD", "{error}");
    assert!(screen.settings().contains("Docs/out"));
    assert!(!screen.settings().contains("Code"));

    // The same between the line "To do" and the press of Ingest.
    let plan = screen.plan(&marks(&["Docs"], &[])).await;
    screen.write_settings("mapped:\n- Docs\nnot_mapped:\n- Docs/out\n- Code\n");
    let body = json!({"plan": plan["plan"], "confirmed": true, "remove_gone": false});
    assert_eq!(screen.refused("ingest", body).await.0, "MARKS_OLD");
    assert!(screen.settings().contains("- Code"));

    // Choices that were changed elsewhere count too.
    let loaded = screen.state().await;
    let embedded = marks(&["Docs"], &["Docs"]);
    screen.take(&embedded).await;
    let stale = json!({"marks": marks(&["Docs"], &[]), "from": loaded});
    assert_eq!(screen.refused("plan", stale).await.0, "MARKS_OLD");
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

/// Another disk takes nothing from above, whether it has a mark of its own or not.
#[tokio::test]
async fn a_folder_on_another_disk_takes_nothing_from_above() {
    let screen = screen(&["Projects/a.md", "Projects/disk/secretname.md"]).await;
    // Made up: the test has one file system.
    crate::map::settings::made_up_disk(&screen.path("Projects/disk"));
    let both = marks(&["Projects", "Projects/disk"], &["Projects"]);
    let plan = screen.plan(&both).await;
    assert_eq!(plan["embed"]["files"], 1, "{plan}");
    screen.ingest(&plan, [false; 3]).await;
    assert_eq!(
        screen.backend.state("Projects/disk/secretname.md"),
        Some("mapped".into())
    );
    assert_eq!(
        screen.backend.state("Projects/a.md"),
        Some("current".into())
    );
    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["marks"]["embedded"], json!(["Projects"]), "{answer}");

    // Its box is ticked too, and then Map off takes it off whole: no name stays.
    let all = marks(
        &["Projects", "Projects/disk"],
        &["Projects", "Projects/disk"],
    );
    screen.take(&all).await;
    let plan = screen.plan(&marks(&["Projects"], &["Projects"])).await;
    assert_eq!(plan["map"]["take_off"], 1, "{plan}");
    assert_eq!(plan["remove"]["unmapped"], 1, "{plan}");
    assert_eq!(plan["remove"]["gone"], 0, "{plan}");
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(screen.backend.places(), ["Projects", "Projects/a.md"]);
    let again = screen.plan(&marks(&["Projects"], &["Projects"])).await;
    assert_eq!(again["map"]["take_off"], 0, "{again}");
    assert_eq!(again["way"], json!([]), "{again}");
}

/// `home_forget` lists every file with a reading, also one whose read failed.
#[tokio::test]
async fn a_file_that_could_not_be_read_blocks_no_removal() {
    let screen = screen(&["Docs/a.md", "Docs/bad.md", "Docs/lost.md"]).await;
    let failing = ["bad.md".to_owned(), "lost.md".to_owned()];
    screen.backend.fails.lock().unwrap().extend(failing);
    screen.take(&marks(&["Docs"], &["Docs"])).await;
    assert_eq!(screen.backend.state("Docs/bad.md"), Some("mapped".into()));

    // A file that failed and is deleted: its row leaves, and its edge stays.
    std::fs::remove_file(screen.path("Docs/lost.md")).unwrap();
    let embedded = marks(&["Docs"], &["Docs"]);
    let plan = screen.plan(&embedded).await;
    assert_eq!(plan["remove"]["gone"], 1, "{plan}");
    let run = screen.ingest(&plan, [true, true, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(run["notes"], json!([]), "{run}");
    assert_eq!(screen.backend.edges.lock().unwrap().len(), 2);

    // Embed off: both go, the one that was read and the one that failed.
    let mapped = marks(&["Docs"], &[]);
    let plan = screen.plan(&mapped).await;
    assert_eq!(plan["remove"]["not_embedded"], 2, "{plan}");
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(run["notes"], json!([]), "{run}");
    assert!(screen.backend.edges.lock().unwrap().is_empty());
    // What was removed is not asked about again.
    let plan = screen.plan(&mapped).await;
    assert_eq!(plan["remove"]["not_embedded"], 0, "{plan}");
    assert_eq!(plan["remove"]["gone"], 0, "{plan}");
}

/// The backend removes a linked document of a gone file only with the gone files.
#[tokio::test]
async fn a_linked_document_of_a_gone_file_needs_both_boxes() {
    let screen = screen(&["Docs/a.md", "Docs/b.md"]).await;
    let embedded = marks(&["Docs"], &["Docs"]);
    screen.take(&embedded).await;
    let key = screen.backend.key("Docs/a.md");
    screen.backend.links.lock().unwrap().insert(key.clone(), 1);
    std::fs::remove_file(screen.path("Docs/a.md")).unwrap();
    let plan = screen.plan(&embedded).await;
    screen.ingest(&plan, [true, false, false]).await;

    let plan = screen.plan(&embedded).await;
    assert_eq!(plan["remove"]["linked"], 1, "{plan}");
    assert_eq!(plan["remove"]["gone_linked"], 1, "{plan}");
    assert_eq!(plan["remove"]["gone"], 0, "{plan}");
    for (gone, links) in [(false, true), (true, false)] {
        let body = json!({"plan": plan["plan"], "confirmed": true,
                          "remove_gone": gone, "with_links": links});
        let (code, error) = screen.refused("ingest", body).await;
        assert_eq!(code, "BOTH_BOXES", "{error}");
        assert!(error.contains("both boxes"), "{error}");
    }
    let run = screen.ingest(&plan, [true, true, true]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert!(!screen.backend.edges.lock().unwrap().contains_key(&key));
}

impl Screen {
    fn calls_of(&self, tool: &str) -> usize {
        let calls = self.backend.calls.lock().unwrap();
        calls.iter().filter(|(name, _)| *name == tool).count()
    }

    /// Waits until a request is held at the gate of `home_list`.
    async fn listing_begins(&self, before: usize) {
        while self.calls_of("home_list") == before {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    }
}

const SOON: std::time::Duration = std::time::Duration::from_millis(100);

/// A page that gave up gets no run: the answer could not reach it.
#[tokio::test]
async fn an_ingest_whose_page_is_gone_writes_and_sends_nothing() {
    let screen = screen(&["Docs/a.md"]).await;
    let plan = screen.plan(&marks(&["Docs"], &["Docs"])).await;
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false});
    let shut = screen.backend.listing.acquire_many(1_000).await.unwrap();
    // The limit of the route, or a closed connection: the request is dropped.
    let asked = screen.post("ingest", body.clone());
    assert!(tokio::time::timeout(SOON, asked).await.is_err());
    drop(shut);
    tokio::time::sleep(SOON).await;
    assert_eq!(screen.settings(), "");
    assert_eq!(screen.calls_of("home_apply"), 0);
    assert_eq!(screen.ok("run", json!({})).await["run"], Value::Null);
    // The slot is free again.
    screen.ok("ingest", body).await;
    assert_eq!(screen.ended().await["part"], "done");
}

#[tokio::test]
async fn a_newer_plan_stops_the_older_one() {
    let screen = screen(&["Docs/a.md", "Code/a.md"]).await;
    let old = screen.body(&marks(&["Docs"], &[])).await;
    let new = screen.body(&marks(&["Code"], &[])).await;
    let shut = screen.backend.listing.acquire_many(1_000).await.unwrap();
    let before = screen.calls_of("home_list");
    let second = async {
        screen.listing_begins(before).await;
        screen.post("plan", new).await
    };
    let release = async {
        screen.listing_begins(before).await;
        tokio::time::sleep(SOON).await;
        // One at a time: the second has not begun.
        assert_eq!(screen.calls_of("home_list"), before + 1);
        drop(shut);
    };
    let (first, second, ()) = tokio::join!(screen.post("plan", old), second, release);
    assert_eq!(first.1["code"], "PLAN_STOPPED", "{}", first.1);
    assert_eq!(second.0, StatusCode::OK, "{}", second.1);
    let run = screen.ingest(&second.1, [false; 3]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(screen.backend.places(), ["Code", "Code/a.md"]);
}

#[tokio::test]
async fn a_plan_whose_page_is_gone_goes_no_further() {
    let screen = screen(&["Docs/a.md"]).await;
    let body = screen.body(&marks(&["Docs"], &[])).await;
    let shut = screen.backend.listing.acquire_many(1_000).await.unwrap();
    let asked = screen.post("plan", body);
    assert!(tokio::time::timeout(SOON, asked).await.is_err());
    let forgets = screen.calls_of("home_forget");
    drop(shut);
    tokio::time::sleep(SOON).await;
    assert_eq!(screen.calls_of("home_forget"), forgets);
}

/// The first Ingest changes no more than the marks say: what the map shows of a
/// closed folder stays.
#[tokio::test]
async fn the_first_ingest_keeps_the_name_of_a_closed_folder() {
    let screen = screen(&["Docs/a.md", "Shut/a.md", ".config/x/a"]).await;
    screen.write_settings("closed:\n- Shut\n");
    // The map as `hades-viewer map` made it before there were marks.
    let settings = screen.folders.settings().unwrap();
    let home = screen.home.path();
    let walk = crate::map::walk::walk_under(home, &settings, Git::Nothing).unwrap();
    let asked = crate::map::run::Asked {
        dry_run: false,
        allow_large_removal: false,
        tell: None,
        no_more_than: None,
    };
    crate::map::run::run(screen.backend.as_ref(), &walk, &settings, asked)
        .await
        .unwrap();
    assert_eq!(
        screen.backend.places(),
        [".config", "Docs", "Docs/a.md", "Shut"]
    );

    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["marks"]["mapped"], json!(["Docs"]), "{answer}");
    let plan = screen.plan(&answer["marks"]).await;
    // The hidden closed row goes, and is counted.
    assert_eq!(plan["map"]["take_off"], 1, "{plan}");
    screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(screen.backend.places(), ["Docs", "Docs/a.md", "Shut"]);
    assert!(
        screen.settings().contains("- \"Shut\""),
        "{}",
        screen.settings()
    );
    // It stays, and asks nothing more.
    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["marks"]["mapped"], json!(["Docs"]), "{answer}");
    let plan = screen.plan(&answer["marks"]).await;
    assert_eq!(plan["map"]["take_off"], 0, "{plan}");
    assert_eq!(screen.backend.places(), ["Docs", "Docs/a.md", "Shut"]);
}

/// Whatever a folder is called, the settings file can hold its mark.
#[test]
fn a_name_with_a_control_character_is_written_and_read_back() {
    for name in [
        "a\tb",
        "a\u{1}b",
        "a\nb",
        "a\rb",
        "a\u{7f}b",
        "a\u{85}b",
        "a\u{9f}",
        "a\u{fffe}",
        "a \u{2028} b",
        "a \u{2029}b",
        "a\u{2028} ",
        " \u{2029}",
    ] {
        let at = std::path::Path::new("map.yaml");
        let entry = [name.to_owned()];
        let done = super::marks::with_lists("", at, &entry, &[]);
        let (_, settings) = done.unwrap_or_else(|error| panic!("{name:?}: {error:#}"));
        assert_eq!(settings.mapped.as_deref(), Some(&entry[..]), "{name:?}");
    }
}

#[tokio::test]
async fn new_lines_of_the_settings_file_end_as_its_lines_do() {
    let screen = screen(&["Docs/a.md", "Code/a.md", "Docs/out/b.md"]).await;
    screen.write_settings("# mine\r\nmapped:\r\n- Code\r\n");
    let mut wanted = marks(&["Docs"], &[]);
    wanted["not_mapped"] = json!(["Docs/out"]);
    screen.take(&wanted).await;
    let text = screen.settings();
    assert!(text.contains("- \"Docs/out\"\r\n"), "{text:?}");
    assert_eq!(
        text.matches('\n').count(),
        text.matches("\r\n").count(),
        "{text:?}"
    );
}

#[tokio::test]
async fn more_choices_than_a_map_holds_are_refused_before_anything_is_sent() {
    let files: Vec<String> = (0..501).map(|n| format!("f{n:03}/a.md")).collect();
    let screen = screen(&files.iter().map(String::as_str).collect::<Vec<_>>()).await;
    let folders: Vec<String> = (0..501).map(|n| format!("f{n:03}")).collect();
    let folders: Vec<&str> = folders.iter().map(String::as_str).collect();
    let body = screen.body(&marks(&folders, &folders)).await;
    let (code, error) = screen.refused("plan", body).await;
    assert_eq!(code, "TOO_MANY_CHOICES", "{error}");
    assert!(error.contains("501") && error.contains("500"), "{error}");
    assert_eq!(screen.calls_of("home_apply"), 0);
    assert_eq!(screen.settings(), "");
}

impl Screen {
    /// The plan of these marks, worked out, and `change` made before its run.
    async fn run_after(&self, marks: &Value, change: impl FnOnce(&Screen)) -> Value {
        let marks = serde_json::from_value(marks.clone()).unwrap();
        let from = self.state().await;
        let from = from.as_str().unwrap();
        let computed = super::plan::compute(&self.folders, &marks, from, &|| false)
            .await
            .unwrap_or_else(|_| panic!("no plan"));
        super::marks::save(self.home.path(), computed.old.as_deref(), &computed.text).unwrap();
        self.folders.slot.claim().unwrap().keep();
        change(self);
        let yes = super::run::Yes {
            confirmed: true,
            remove_gone: false,
            with_links: false,
        };
        super::run::execute(Arc::clone(&self.folders), computed, yes).await;
        self.ok("run", json!({})).await["run"].clone()
    }
}

#[tokio::test]
async fn the_map_pass_takes_off_no_more_than_the_question_said() {
    let screen = screen(&["Docs/a.md", "Docs/sub/b.md", "Docs/other/c.md"]).await;
    let wanted = marks(&["Docs"], &[]);
    screen.take(&wanted).await;
    let before = screen.backend.places();
    let run = screen
        .run_after(&wanted, |screen| {
            std::fs::remove_dir_all(screen.path("Docs/sub")).unwrap();
        })
        .await;
    assert_ne!(run["error"], Value::Null, "{run}");
    assert_eq!(screen.backend.places(), before);
}

#[tokio::test]
async fn no_more_readings_go_than_the_question_said() {
    let screen = screen(&["Docs/a.md", "Docs/b.md"]).await;
    let mapped = marks(&["Docs"], &[]);
    screen.take(&mapped).await;
    screen.backend.model.lock().unwrap().set_read("Docs/a.md");
    let run = screen
        .run_after(&mapped, |screen| {
            screen.backend.model.lock().unwrap().set_read("Docs/b.md");
        })
        .await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert!(
        run["notes"][0]
            .as_str()
            .unwrap()
            .contains("more would have gone"),
        "{run}"
    );
    for place in ["Docs/a.md", "Docs/b.md"] {
        assert_eq!(
            screen.backend.state(place),
            Some("current".into()),
            "{place}"
        );
    }
}

/// A mark that the page is never given stays in the file.
#[tokio::test]
async fn a_mark_on_a_locked_folder_stays_in_the_file() {
    let screen = screen(&["Docs/a.md", "Shut/a.md"]).await;
    screen.write_settings("mapped:\n- Docs\n- Shut\nclosed:\n- Shut\n");
    screen.take(&marks(&["Docs"], &[])).await;
    assert!(screen.settings().contains("Shut\n- ") || screen.settings().contains("- Shut"));
    let settings = screen.folders.settings().unwrap();
    assert_eq!(settings.mapped.unwrap(), ["Docs", "Shut"]);
    assert_eq!(screen.backend.places(), ["Docs", "Docs/a.md", "Shut"]);
}

/// The summary says what the question said, and what came of it.
#[tokio::test]
async fn the_summary_says_what_the_map_and_the_readings_did() {
    let screen = screen(&["Docs/a.md", "Docs/old/b.md", "Docs/old/c.md"]).await;
    let embedded = marks(&["Docs"], &["Docs"]);
    let run = screen.take(&embedded).await;
    assert_eq!(
        run["summary"],
        "Mapped 2 folders and 3 files. Read 3 files."
    );
    let run = screen.take(&embedded).await;
    assert_eq!(run["summary"], "Nothing had to change.");

    // Two go with their folder in the map pass, and one with the removal.
    let mut one = marks(&["Docs"], &[]);
    one["not_mapped"] = json!(["Docs/old"]);
    let plan = screen.plan(&one).await;
    assert_eq!(plan["remove"]["unmapped"], 2, "{plan}");
    assert_eq!(plan["remove"]["not_embedded"], 1, "{plan}");
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(
        run["summary"],
        "Took 1 folder off the map. Removed what was read of 3 files."
    );

    std::fs::remove_file(screen.path("Docs/a.md")).unwrap();
    let run = screen.take(&one).await;
    assert_eq!(run["summary"], "Took 1 file off the map.");
}

#[tokio::test]
async fn the_summary_says_why_fewer_went_than_the_question_said() {
    let screen = screen(&["Docs/a.md", "Docs/b.md", "Docs/c.md"]).await;
    let embedded = marks(&["Docs"], &["Docs"]);
    screen.take(&embedded).await;
    // A link is made, and a reading leaves by another way, after the question.
    let mapped = marks(&["Docs"], &[]);
    let run = screen
        .run_after(&mapped, |screen| {
            let linked = screen.backend.key("Docs/a.md");
            screen.backend.links.lock().unwrap().insert(linked, 1);
            let gone = screen.backend.key("Docs/b.md");
            screen.backend.edges.lock().unwrap().remove(&gone);
            screen.backend.model.lock().unwrap().unread(&gone);
        })
        .await;
    assert_eq!(
        run["summary"],
        "Removed what was read of 1 file. The question said 3: 1 stays because of a link, \
         and 1 was not there any more."
    );
}

#[tokio::test]
async fn the_summary_says_when_no_file_could_be_read() {
    let screen = screen(&["Docs/bad.md"]).await;
    screen.backend.fails.lock().unwrap().insert("bad.md".into());
    let run = screen.take(&marks(&["Docs"], &["Docs"])).await;
    assert_eq!(run["summary"], "Mapped 1 folder and 1 file.");
    let run = screen.take(&marks(&["Docs"], &["Docs"])).await;
    assert_eq!(run["summary"], "No file was read.");
}

/// A file whose read failed leaves a reading. When no choice covers it any more and it
/// is deleted, the run counts it with the gone ones, and refuses nothing.
#[tokio::test]
async fn a_failed_file_that_no_choice_covers_and_that_is_gone_is_counted() {
    let screen = screen(&["Docs/a.md", "Docs/lost.md"]).await;
    screen
        .backend
        .fails
        .lock()
        .unwrap()
        .insert("lost.md".into());
    screen.take(&marks(&["Docs"], &["Docs"])).await;
    // Another command takes the choice back, and the file is deleted.
    screen.backend.choices.lock().unwrap().clear();
    std::fs::remove_file(screen.path("Docs/lost.md")).unwrap();
    let mapped = marks(&["Docs"], &[]);
    let plan = screen.plan(&mapped).await;
    assert_eq!(plan["remove"]["gone"], 1, "{plan}");
    assert_eq!(plan["remove"]["not_embedded"], 1, "{plan}");
    let run = screen.ingest(&plan, [true, true, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(run["notes"], json!([]), "{run}");
    assert!(screen.backend.edges.lock().unwrap().is_empty());
}

/// The disks are looked for at the marks, at the choices and above both, not at
/// every row of the map.
#[tokio::test]
async fn disks_are_looked_for_where_a_mark_or_a_choice_is() {
    let screen = screen(&["Docs/chosen/a.md", "Docs/plain/b.md"]).await;
    screen.take(&marks(&["Docs"], &["Docs/chosen"])).await;
    crate::map::settings::made_up_disk(&screen.path("Docs/chosen"));
    crate::map::settings::made_up_disk(&screen.path("Docs/plain"));
    let answer = screen.ok("marks", json!({})).await;
    assert_eq!(answer["other_disks"], json!(["Docs/chosen"]), "{answer}");
}

/// A choice by type stops where the marks stop: at a hidden folder and at another
/// disk, which take nothing from above.
#[tokio::test]
async fn a_choice_by_type_does_not_reach_a_folder_that_takes_nothing_from_above() {
    let screen = screen(&[
        "Projects/a.md",
        "Projects/disk/b.md",
        "Projects/.own/c.md",
        "Projects/.way/inner/d.md",
    ])
    .await;
    crate::map::settings::made_up_disk(&screen.path("Projects/disk"));
    let mapped = [
        "Projects",
        "Projects/disk",
        "Projects/.own",
        "Projects/.way/inner",
    ];
    screen.take(&marks(&mapped, &[])).await;
    // As `map choose --types md` makes it.
    let node = (screen.backend.key("Projects"), "include".to_owned());
    let types = vec!["*.md".to_owned()];
    screen.backend.choices.lock().unwrap().insert(node, types);

    let wanted = screen.ok("marks", json!({})).await["marks"].clone();
    let plan = screen.plan(&wanted).await;
    assert_eq!(plan["embed"]["files"], 1, "{plan}");
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    let state = |place: &str| screen.backend.state(place);
    assert_eq!(state("Projects/a.md"), Some("current".into()));
    for place in [
        "Projects/disk/b.md",
        "Projects/.own/c.md",
        "Projects/.way/inner/d.md",
    ] {
        assert_eq!(state(place), Some("mapped".into()), "{place}");
    }
    let again = screen.ok("marks", json!({})).await;
    assert_eq!(again["by_type"], json!(["Projects"]), "{again}");
    let plan = screen.plan(&again["marks"]).await;
    for (part, fields) in [
        (
            "map",
            &["add", "take_off", "files", "files_off", "other"][..],
        ),
        ("embed", &["files"]),
        ("remove", &["unmapped", "not_embedded", "gone", "linked"]),
    ] {
        for field in fields {
            assert_eq!(plan[part][field], 0, "{part}.{field} of {plan}");
        }
    }

    // Their boxes still work.
    let mut all = again["marks"].clone();
    all["embedded"] = json!(["Projects/disk", "Projects/.own"]);
    screen.take(&all).await;
    assert_eq!(state("Projects/disk/b.md"), Some("current".into()));
    assert_eq!(state("Projects/.own/c.md"), Some("current".into()));
}

/// `.claude` may be a link to a folder of another name, which then is one by identity.
#[tokio::test]
async fn the_way_into_claude_is_open_also_under_another_name() {
    let screen = screen(&["d/claude/plans/p.md", "d/claude/todos/t.md"]).await;
    std::os::unix::fs::symlink("d/claude", screen.path(".claude")).unwrap();
    let answer = screen
        .ok("list", json!({"at": "d/claude", "hidden": false}))
        .await;
    let locks: Vec<(&str, &Value)> = answer["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["place"].as_str().unwrap(), &row["lock"]))
        .collect();
    let keys = json!("keys");
    assert_eq!(
        locks,
        [("d/claude/plans", &Value::Null), ("d/claude/todos", &keys)]
    );
}

#[tokio::test]
async fn a_disk_on_the_way_is_listed_as_the_way() {
    let screen = screen(&["a/x.md", "a/disk/sub/y.md"]).await;
    crate::map::settings::made_up_disk(&screen.path("a/disk"));
    screen.take(&marks(&["a", "a/disk/sub"], &[])).await;
    let answer = screen.ok("list", json!({"at": "a", "hidden": false})).await;
    assert_eq!(answer["rows"][0]["stored"], "way", "{answer}");
}

/// Three files are read and one is only mapped. Embed goes off, and `change` happens
/// after the plan.
async fn embed_off_with(change: impl FnOnce(&Screen, String)) -> (Screen, Value, String) {
    let screen = screen(&["Docs/a.md", "Docs/b.md", "Docs/c.md", "Other/x.md"]).await;
    screen.take(&marks(&["Docs", "Other"], &["Docs"])).await;
    let stray = screen.backend.key("Other/x.md");
    let mapped = marks(&["Docs", "Other"], &[]);
    let inside = stray.clone();
    let run = screen
        .run_after(&mapped, move |screen| change(screen, inside))
        .await;
    (screen, run, stray)
}

fn holds_edge(screen: &Screen, key: &str) -> bool {
    screen.backend.edges.lock().unwrap().contains_key(key)
}

/// One reading goes away and another turns up: the numbers are the same, and the
/// person never saw the new one.
#[tokio::test]
async fn a_reading_that_the_question_did_not_count_is_not_removed() {
    let (screen, run, stray) = embed_off_with(|screen, stray| {
        let gone = screen.backend.key("Docs/b.md");
        let mut edges = screen.backend.edges.lock().unwrap();
        edges.remove(&gone);
        screen.backend.model.lock().unwrap().unread(&gone);
        edges.insert(stray, "x.md".into());
    })
    .await;
    assert!(holds_edge(&screen, &stray), "{run}");
    assert_eq!(run["notes"].as_array().unwrap().len(), 1, "{run}");
}

/// The three of `Docs`, by their keys.
fn docs(screen: &Screen) -> Vec<String> {
    let mut keys: Vec<String> = ["a", "b", "c"]
        .map(|name| screen.backend.key(&format!("Docs/{name}.md")))
        .to_vec();
    keys.sort();
    keys
}

fn notes(run: &Value) -> usize {
    run["notes"].as_array().unwrap().len()
}

/// A file that turns up between the dry run and the write is not in the list, and
/// stays. No page is listed again before a write.
#[tokio::test]
async fn the_write_names_the_confirmed_files_and_nothing_else_goes() {
    let (screen, run, stray) = embed_off_with(|screen, stray| {
        *screen.backend.forget_page.lock().unwrap() = Some(1);
        *screen.backend.on_forget.lock().unwrap() = Some(Box::new(move |backend, asked| {
            if asked["dry_run"] == false {
                let mut edges = backend.edges.lock().unwrap();
                edges.insert(stray.clone(), "x.md".into());
            }
        }));
    })
    .await;
    assert!(holds_edge(&screen, &stray), "{run}");
    assert!(docs(&screen).iter().all(|key| !holds_edge(&screen, key)));
    assert_eq!(notes(&run), 1, "{run}");
    let calls = screen.backend.calls.lock().unwrap();
    let writes: Vec<&Value> = (calls.iter())
        .filter(|(name, asked)| *name == "home_forget" && asked["dry_run"] == false)
        .map(|(_, asked)| asked)
        .collect();
    assert_eq!(writes.len(), 3, "{calls:?}");
    let first = calls
        .iter()
        .position(|(_, asked)| asked.get("files").is_some());
    let after = calls[first.unwrap()..].iter();
    for (name, asked) in after.filter(|(name, _)| *name == "home_forget") {
        assert_eq!(
            (
                asked["dry_run"].clone(),
                asked["files"].as_array().unwrap().len()
            ),
            (json!(false), 3),
            "{name} {asked}"
        );
    }
}

/// A file of the list that is chosen again before the write stays, and the run says
/// that not all of them went.
#[tokio::test]
async fn a_listed_file_that_is_chosen_again_stays() {
    let (screen, run, _) = embed_off_with(|screen, _| {
        let again = screen.backend.key("Docs/a.md");
        *screen.backend.on_forget.lock().unwrap() = Some(Box::new(move |backend, asked| {
            if asked["dry_run"] == false {
                let mut choices = backend.choices.lock().unwrap();
                choices.insert((again.clone(), "include".into()), Vec::new());
            }
        }));
    })
    .await;
    assert!(
        holds_edge(&screen, &screen.backend.key("Docs/a.md")),
        "{run}"
    );
    assert!(
        !holds_edge(&screen, &screen.backend.key("Docs/b.md")),
        "{run}"
    );
    let summary = run["summary"].to_string();
    assert!(summary.contains("1 was not removed"), "{run}");
    assert_eq!(notes(&run), 1, "{run}");
}

/// A backend that does not know the list would take all: nothing is removed by it.
#[tokio::test]
async fn an_older_backend_removes_nothing_and_the_run_says_so() {
    let (screen, run, _) = embed_off_with(|screen, _| {
        screen.backend.no_list.store(true, Relaxed);
    })
    .await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert!(docs(&screen).iter().all(|key| holds_edge(&screen, key)));
    let summary = run["summary"].to_string();
    assert!(summary.contains("3 were not removed"), "{run}");
    assert_eq!(notes(&run), 1, "{run}");
    let told = run["notes"].to_string();
    assert!(told.contains("older"), "{run}");
    // The steps before it may have removed some.
    assert!(told.contains("The last step removed nothing."), "{run}");
    let calls = screen.backend.calls.lock().unwrap();
    // One try with the list, and no write without one.
    let writes = (calls.iter())
        .filter(|(name, asked)| *name == "home_forget" && asked["dry_run"] == false)
        .collect::<Vec<_>>();
    assert_eq!(writes.len(), 1, "{calls:?}");
    assert!(writes[0].1.get("files").is_some(), "{calls:?}");
}

/// The list holds what is not embedded, so it goes without the files that are gone.
#[tokio::test]
async fn what_is_not_embedded_goes_while_the_gone_files_stay() {
    let screen = screen(&["Docs/a.md", "Docs/lost.md"]).await;
    screen.take(&marks(&["Docs"], &["Docs"])).await;
    let lost = screen.backend.key("Docs/lost.md");
    std::fs::remove_file(screen.path("Docs/lost.md")).unwrap();
    let mapped = marks(&["Docs"], &[]);
    let plan = screen.plan(&mapped).await;
    assert_eq!(plan["remove"]["not_embedded"], 1, "{plan}");
    let run = screen.ingest(&plan, [true, false, false]).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert!(
        !holds_edge(&screen, &screen.backend.key("Docs/a.md")),
        "{run}"
    );
    assert!(holds_edge(&screen, &lost), "{run}");
    let summary = run["summary"].to_string();
    assert!(summary.contains("of 1 file."), "{run}");
    assert_eq!(run["notes"], json!([]), "{run}");
}

/// Starts an Ingest of these marks, and gives what `run` said of the read part every
/// half second until the end, and the run at its end.
async fn watch_the_read(screen: &Screen, wanted: &Value) -> (Vec<(u64, Value)>, Value) {
    let plan = screen.plan(wanted).await;
    let body = json!({"plan": plan["plan"], "confirmed": true, "remove_gone": false,
                      "with_links": false});
    screen.ok("ingest", body).await;
    let mut seen = Vec::new();
    for _ in 0..600 {
        let run = screen.ok("run", json!({})).await["run"].clone();
        if run["running"] == false {
            return (seen, run);
        }
        if run["part"] == "read" {
            seen.push((run["done"].as_u64().unwrap(), run["total"].clone()));
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    panic!("the run does not end");
}

async fn four_to_read() -> (Screen, Value) {
    let screen = screen(&[
        "Docs/old.md",
        "Docs/new/a.md",
        "Docs/new/b.md",
        "Docs/new/bad.md",
        "Docs/new/c.md",
    ])
    .await;
    let mut wanted = marks(&["Docs"], &["Docs"]);
    wanted["not_embedded"] = json!(["Docs/new"]);
    screen.take(&wanted).await;
    screen.backend.fails.lock().unwrap().insert("bad.md".into());
    screen.backend.slow.store(true, Relaxed);
    (screen, marks(&["Docs"], &["Docs"]))
}

#[tokio::test]
async fn the_read_says_how_many_files_are_done_while_the_job_runs() {
    let (screen, wanted) = four_to_read().await;
    let (seen, run) = watch_the_read(&screen, &wanted).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    // The one that was read before is not counted, and the one that fails is.
    assert!(seen.iter().all(|(_, total)| *total == json!(4)), "{seen:?}");
    let done: Vec<u64> = seen.iter().map(|(done, _)| *done).collect();
    assert!(done.is_sorted(), "{done:?}");
    assert!(done.iter().all(|done| *done <= 4), "{done:?}");
    let mut steps = done.clone();
    steps.dedup();
    // Two numbers show that it rises while the job runs. How many more are seen depends
    // on how busy the machine is.
    assert!(steps.len() >= 2, "{done:?}");
}

#[tokio::test]
async fn a_count_that_fails_does_not_fail_the_run() {
    let (screen, wanted) = four_to_read().await;
    screen.backend.chosen_fails.store(true, Relaxed);
    let (seen, run) = watch_the_read(&screen, &wanted).await;
    assert_eq!(run["error"], Value::Null, "{run}");
    assert_eq!(run["summary"], "Read 3 files.", "{run}");
    // The counts were asked for, and the last number stands.
    assert!(screen.backend.failed_counts.load(Relaxed) >= 2);
    // Nothing is known until the job ends and says what it read.
    let done = |done: &u64| *done == 0 || *done == 3;
    assert!(seen.iter().all(|(now, _)| done(now)), "{seen:?}");
}

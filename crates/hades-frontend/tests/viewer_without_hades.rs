//! The real `hades-viewer` program against a fake endpoint, on a `PATH` that is
//! an empty folder (g9 step 2). Every process here is started by its test, and
//! ended by its own handle.

#[path = "support/fake_endpoint.rs"]
mod fake_endpoint;

use std::fs::{File, Permissions};
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use fake_endpoint::{FakeEndpoint, made_up_pdf};
use rustls_pki_types::CertificateDer;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A word that is in no other text, so finding it anywhere is a leak.
const TOKEN: &str = "marker-token-5b1f0c7e94";
const LIMIT: Duration = Duration::from_secs(20);
const READY: &str = "hades-viewer is ready. Open this link once: ";

// --- the machine: an identity folder, an empty PATH, a HOME ---

struct Machine {
    dir: tempfile::TempDir,
    client: rcgen::Certificate,
}

impl Machine {
    fn new() -> Self {
        Self::within(tempfile::tempdir().unwrap())
    }

    fn within(dir: tempfile::TempDir) -> Self {
        for folder in ["id", "bin", "home"] {
            std::fs::create_dir(dir.path().join(folder)).unwrap();
        }
        let key = rcgen::KeyPair::generate().unwrap();
        let params = rcgen::CertificateParams::new(vec!["laptop".to_string()]).unwrap();
        let client = params.self_signed(&key).unwrap();
        let machine = Self { dir, client };
        machine.set_mode("id", 0o700);
        machine.write("client.token", &format!("{TOKEN}\n"), 0o600);
        machine.write("client.crt", &machine.client.pem(), 0o600);
        machine.write("client.key", &key.serialize_pem(), 0o600);
        machine
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn set_mode(&self, name: &str, mode: u32) {
        std::fs::set_permissions(self.path(name), Permissions::from_mode(mode)).unwrap();
    }

    fn write(&self, name: &str, content: &str, mode: u32) {
        let name = format!("id/{name}");
        std::fs::write(self.path(&name), content).unwrap();
        self.set_mode(&name, mode);
    }

    fn certificate(&self) -> CertificateDer<'static> {
        self.client.der().clone()
    }

    /// An endpoint that takes this machine's certificate and no other, and is
    /// pinned in the identity folder.
    async fn endpoint(&self) -> FakeEndpoint {
        let endpoint = FakeEndpoint::start(Some(self.certificate())).await;
        self.write("endpoint.crt", &endpoint.certificate, 0o644);
        endpoint
    }

    /// Every line of the token and of the key file that says something.
    fn secrets(&self) -> Vec<String> {
        let key = std::fs::read_to_string(self.path("id/client.key")).unwrap();
        let lines = key.lines().filter(|line| !line.starts_with("-----"));
        let lines: Vec<String> = lines.map(str::to_owned).chain([TOKEN.into()]).collect();
        assert!(lines.len() > 1 && lines.iter().all(|line| line.len() >= 8));
        lines
    }

    fn start(&self, endpoint: &FakeEndpoint, more: &[&str]) -> Viewer {
        let stdout = File::create(self.path("stdout")).unwrap();
        self.start_to(endpoint, more, stdout)
    }

    fn start_to(&self, endpoint: &FakeEndpoint, more: &[&str], stdout: File) -> Viewer {
        let child = Command::new(env!("CARGO_BIN_EXE_hades-viewer"))
            .args(["serve", "--mcp-endpoint", &endpoint.url, "--identity-dir"])
            .arg(self.path("id"))
            .args(more)
            .env_clear()
            .env("PATH", self.path("bin"))
            .env("HOME", self.path("home"))
            // Everything the program can say about itself.
            .env("RUST_LOG", "trace")
            .current_dir(self.dir.path())
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(File::create(self.path("stderr")).unwrap())
            .spawn()
            .unwrap();
        Viewer {
            child,
            stdout: self.path("stdout"),
            stderr: self.path("stderr"),
        }
    }

    /// The viewer, up to its ready line, and the page opened by its link.
    async fn open(&self, endpoint: &FakeEndpoint) -> (Viewer, Page) {
        let mut viewer = self.start(endpoint, &[]);
        let link = viewer.link().await;
        let page = Page::open(&link).await;
        (viewer, page)
    }
}

// --- the process ---

struct Viewer {
    child: Child,
    stdout: PathBuf,
    stderr: PathBuf,
}

impl Drop for Viewer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

impl Viewer {
    async fn link(&mut self) -> String {
        let start = Instant::now();
        loop {
            let text = read(&self.stdout);
            if text.ends_with('\n') {
                let link = text.strip_prefix(READY);
                let link = link.unwrap_or_else(|| panic!("not the ready line: {text}"));
                return link.trim_end().to_owned();
            }
            let ended = self.child.try_wait().unwrap();
            assert!(ended.is_none(), "it ended: {}", read(&self.stderr));
            assert!(start.elapsed() < LIMIT, "no link: {}", read(&self.stderr));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn ended(&mut self, limit: Duration) -> ExitStatus {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(start.elapsed() < limit, "it still runs");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// A start that must fail. Nothing is printed to stdout, so no link to a
    /// port that is closed.
    async fn refused(mut self) -> String {
        assert!(!self.ended(LIMIT).await.success());
        assert_eq!(read(&self.stdout), "");
        read(&self.stderr)
    }

    fn signal(&self, signal: libc::c_int) {
        let id = libc::pid_t::try_from(self.child.id()).unwrap();
        // SAFETY: `id` is this test's own child, which nobody has waited for yet.
        assert_eq!(unsafe { libc::kill(id, signal) }, 0);
    }
}

// --- the page ---

struct Reply {
    status: u16,
    head: String,
    body: String,
}

impl Reply {
    fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or_else(|_| panic!("no JSON: {}", self.body))
    }
}

async fn get(addr: SocketAddr, target: &str, headers: &str) -> Reply {
    exchange(addr, "GET", target, headers, "").await
}

async fn exchange(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &str,
    body: &str,
) -> Reply {
    let exchange = async {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let request = format!(
            "{method} {target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{headers}\r\n{body}"
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut reply = Vec::new();
        stream.read_to_end(&mut reply).await.unwrap();
        String::from_utf8_lossy(&reply).into_owned()
    };
    let reply = tokio::time::timeout(LIMIT, exchange).await.unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    Reply {
        status: head.split(' ').nth(1).unwrap().parse().unwrap(),
        head: head.to_owned(),
        body: body.to_owned(),
    }
}

struct Page {
    addr: SocketAddr,
    link_key: String,
    cookie: String,
    key: String,
    opened: Reply,
}

/// What a person does in a minute of reading, and a text of each reply that
/// comes from the reply files.
const PASS: [(&str, &str); 9] = [
    ("/api/start", "laptop_kb"),
    ("/api/list?corpus=default", "Pooling after the window"),
    ("/api/list?corpus=codebase", "documents/paper_a"),
    (
        "/api/search?corpus=default&text=how%20late%20chunking%20works",
        "A reader opens each page in order.",
    ),
    (
        "/api/passage?corpus=default&parent=paper_a&index=0",
        "chunks/paper_a_chunk_0",
    ),
    ("/api/node?id=documents/paper_a", "papers/paper_a.md"),
    (
        "/api/node?id=chunks/paper_a_chunk_0",
        "Late chunking reads the whole window first.",
    ),
    (
        "/api/neighbors?id=documents/paper_a&graph=papers",
        "paper_chunk_edges/paper_a_has_chunk_0",
    ),
    (
        "/api/text?corpus=default&parent=paper_a",
        "the whole window first. Each passage is then pooled.",
    ),
];

const FILES: [&str; 10] = [
    "/",
    "/viewer.js",
    "/workspace.js",
    "/workspace-model.js",
    "/workspace.css",
    "/hades-logo.png",
    "/open.js",
    "/vendor/graphology.min.js",
    "/vendor/sigma.min.js",
    "/vendor/fa2.bundle.min.js",
];

impl Page {
    async fn open(link: &str) -> Self {
        let (addr, target) = link
            .strip_prefix("http://")
            .and_then(|rest| rest.split_at_checked(rest.find('/')?))
            .unwrap();
        let addr = addr.parse().unwrap();
        let opened = get(addr, target, "").await;
        assert_eq!(opened.status, 200, "{}", opened.body);
        let part = |text: &str, before: &str, after: &str| {
            let (_, rest) = text.split_once(before).unwrap();
            rest.split_once(after).unwrap().0.to_owned()
        };
        Self {
            addr,
            link_key: target.split_once("key=").unwrap().1.to_owned(),
            cookie: part(&opened.head, "set-cookie: ", ";"),
            key: part(&opened.body, "page-key\" content=\"", "\""),
            opened,
        }
    }

    async fn get(&self, target: &str) -> Reply {
        let headers = format!(
            "Cookie: {}\r\nx-hades-page-key: {}\r\nx-hades-database: laptop_kb\r\n",
            self.cookie, self.key
        );
        get(self.addr, target, &headers).await
    }

    /// A write as the page of the folder screen makes it.
    async fn post(&self, route: &str, body: serde_json::Value) -> Reply {
        let body = body.to_string();
        let headers = format!(
            "Cookie: {}\r\nx-hades-page-key: {}\r\nx-hades-database: laptop_kb\r\n\
             x-hades-workspace: 1\r\nOrigin: http://{}\r\nContent-Length: {}\r\n",
            self.cookie,
            self.key,
            self.addr,
            body.len()
        );
        let target = format!("/api/folders/{route}");
        exchange(self.addr, "POST", &target, &headers, &body).await
    }

    async fn ok(&self, route: &str, body: serde_json::Value) -> serde_json::Value {
        let reply = self.post(route, body).await;
        assert_eq!(reply.status, 200, "{route}: {}", reply.body);
        reply.json()
    }

    /// Starts the run of a plan, waits for its end and gives its summary.
    async fn ingest(&self, plan: &serde_json::Value, confirmed: bool) -> String {
        let body = json!({"plan": plan["plan"], "confirmed": confirmed, "remove_gone": false});
        self.ok("ingest", body).await;
        let start = Instant::now();
        loop {
            let run = self.ok("run", json!({})).await["run"].clone();
            if run["running"] == false {
                assert_eq!(run["error"], serde_json::Value::Null, "{run}");
                return run["summary"].as_str().unwrap().to_owned();
            }
            assert!(start.elapsed() < LIMIT, "the run does not end: {run}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

// --- the tests ---

#[tokio::test]
async fn the_viewer_works_with_no_hades_program() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let (_viewer, page) = machine.open(&endpoint).await;
    for file in FILES {
        assert_eq!(page.get(file).await.status, 200, "{file}");
    }
    for (target, text) in PASS {
        let reply = page.get(target).await;
        assert_eq!(reply.status, 200, "{target}: {}", reply.body);
        assert!(reply.body.contains(text), "{target}: {}", reply.body);
    }

    let calls = endpoint.calls();
    let tools: Vec<_> = calls.iter().filter(|call| call.tool.is_some()).collect();
    assert_eq!(tools[0].tool.as_deref(), Some("orient"));
    // Two calls for the start and for each node, one for each of the others.
    assert_eq!(tools.len(), 1 + PASS.len() + 3);
    for call in &tools[1..] {
        assert_eq!(call.arguments["db"], "laptop_kb", "{:?}", call.tool);
    }
}

#[tokio::test]
async fn no_secret_leaves_the_process() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let (mut viewer, page) = machine.open(&endpoint).await;

    // Everything the page can get: when all is well, when every call is refused,
    // with the page's own proofs wrong, and with the endpoint gone.
    let mut seen = vec![format!("{}\n{}", page.opened.head, page.opened.body)];
    let targets = || PASS.iter().map(|(target, _)| *target).chain(FILES);
    for round in ["healthy", "refused", "gone"] {
        match round {
            "refused" => endpoint.refuse_all("not for this client"),
            "gone" => endpoint.stop().await,
            _ => {}
        }
        for target in targets() {
            let reply = page.get(target).await;
            let expected = match (round, target.starts_with("/api/")) {
                ("refused", true) => 403,
                ("gone", true) => 502,
                _ => 200,
            };
            assert_eq!(reply.status, expected, "{round} {target}: {}", reply.body);
            seen.push(format!("{}\n{}", reply.head, reply.body));
        }
    }
    for target in ["/api/start", "/", "/open?key=wrong", "/nothing"] {
        let reply = get(page.addr, target, "").await;
        assert_eq!(reply.status, 401, "{target}");
        seen.push(format!("{}\n{}", reply.head, reply.body));
    }
    let command = std::fs::read(format!("/proc/{}/cmdline", viewer.child.id())).unwrap();
    let command = String::from_utf8_lossy(&command).replace('\0', " ");
    assert!(command.contains("--identity-dir"));
    viewer.signal(libc::SIGTERM);
    assert!(viewer.ended(LIMIT).await.success());
    let (stdout, stderr) = (read(&viewer.stdout), read(&viewer.stderr));
    assert!(stderr.contains("hades-viewer serving"), "{stderr}");

    let outputs = seen.iter().chain([&stdout, &stderr, &command]);
    for (index, output) in outputs.enumerate() {
        for secret in machine.secrets() {
            // The value itself is not printed by a failure.
            assert!(!output.contains(&secret), "output {index} holds a secret");
        }
    }
    // The proofs of the page belong to the page and to the one printed line.
    let cookie = page.cookie.split_once('=').unwrap().1;
    for (name, proof) in [
        ("link key", page.link_key.as_str()),
        ("cookie", cookie),
        ("page key", &page.key),
    ] {
        assert_eq!(proof.len(), 64, "{name}");
        assert!(!stderr.contains(proof), "the log holds the {name}");
        assert!(!command.contains(proof), "the command line has the {name}");
        let printed = stdout.contains(proof);
        assert_eq!(printed, name == "link key", "stdout and the {name}");
        // The first reply is the link's own, which gives both out.
        assert!(
            !seen[1..].iter().any(|reply| reply.contains(proof)),
            "{name}"
        );
    }

    let calls = endpoint.calls();
    assert!(calls.len() > PASS.len());
    for call in calls {
        assert!(!call.request_line.contains(TOKEN));
        assert!(!call.arguments.to_string().contains(TOKEN));
        for (name, value) in call.headers {
            if name == "authorization" {
                assert_eq!(value, format!("Bearer {TOKEN}"));
            } else {
                assert!(!value.contains(TOKEN), "{name}");
            }
        }
    }
}

#[tokio::test]
async fn a_key_others_can_read_stops_the_start() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    for file in ["client.key", "client.token"] {
        let name = format!("id/{file}");
        machine.set_mode(&name, 0o640);
        let stderr = machine.start(&endpoint, &[]).refused().await;
        assert!(stderr.contains(file), "{stderr}");
        assert!(stderr.contains("0640"), "{stderr}");
        machine.set_mode(&name, 0o600);
    }
    assert_eq!(endpoint.connections(), 0);
}

#[tokio::test]
async fn an_endpoint_with_another_certificate_stops_the_start() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let other = FakeEndpoint::start(None).await;
    machine.write("endpoint.crt", &other.certificate, 0o644);
    machine.start(&endpoint, &[]).refused().await;
    assert_eq!(endpoint.connections(), 1);
    assert!(
        endpoint.calls().is_empty(),
        "nothing was sent, no token either"
    );
}

#[tokio::test]
async fn the_certificate_is_presented() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let (viewer, page) = machine.open(&endpoint).await;
    assert_eq!(page.get("/api/start").await.status, 200);
    drop(viewer);

    let calls = endpoint.calls().len();
    for file in ["client.crt", "client.key"] {
        std::fs::remove_file(machine.path(&format!("id/{file}"))).unwrap();
    }
    machine.start(&endpoint, &[]).refused().await;
    assert_eq!(endpoint.calls().len(), calls);
}

#[tokio::test]
async fn a_changed_database_is_a_refusal() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let (_viewer, page) = machine.open(&endpoint).await;
    let text = "database 'laptop_kb' is not held for this client (held: reader_kb)";
    endpoint.refuse_all(text);
    let reply = page.get("/api/list?corpus=default").await;
    assert_eq!(reply.status, 403);
    assert_eq!(
        reply.json(),
        serde_json::json!({"code": "REFUSED", "error": text})
    );
}

#[tokio::test]
async fn a_bind_off_loopback_stops_the_start() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let viewer = machine.start(&endpoint, &["--bind", "0.0.0.0:0"]);
    let stderr = viewer.refused().await;
    assert!(stderr.contains("binds loopback only"), "{stderr}");
    assert_eq!(endpoint.connections(), 0);
}

#[tokio::test]
async fn a_signal_stops_the_viewer() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    for signal in [libc::SIGTERM, libc::SIGINT] {
        let mut viewer = machine.start(&endpoint, &[]);
        viewer.link().await;
        viewer.signal(signal);
        assert_eq!(viewer.ended(Duration::from_secs(5)).await.code(), Some(0));
    }
}

/// A full disk behind stdout: without its link the viewer is of no use, and the
/// log does not get the link instead.
#[tokio::test]
async fn a_link_that_cannot_be_written_stops_the_start() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let full = File::options().write(true).open("/dev/full").unwrap();
    let mut viewer = machine.start_to(&endpoint, &[], full);
    assert!(!viewer.ended(LIMIT).await.success());
    let stderr = read(&viewer.stderr);
    assert!(stderr.contains("could not be written"), "{stderr}");
    assert!(
        !stderr.contains("/open") && !stderr.contains("key="),
        "{stderr}"
    );
}

/// The original comes from the home folder, by its place in the map, and only while it
/// is the file that was read.
#[tokio::test]
async fn the_original_pdf_is_given_while_it_is_the_one_that_was_read() {
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    let (_viewer, page) = machine.open(&endpoint).await;
    let ask = || page.get("/api/original?parent=made_up");
    assert_eq!(ask().await.json()["code"], "ORIGINAL_GONE");
    let file = machine.path("home/papers/Made up.pdf");
    std::fs::create_dir(machine.path("home/papers")).unwrap();
    std::fs::write(&file, made_up_pdf()).unwrap();
    assert_eq!(ask().await.status, 200);
    std::fs::write(&file, b"%PDF another").unwrap();
    let reply = ask().await;
    assert_eq!(reply.status, 410);
    assert_eq!(reply.json()["code"], "ORIGINAL_CHANGED");
    // A document that did not come from the home folder has none.
    let reply = page.get("/api/original?parent=paper_a").await;
    assert_eq!(reply.status, 204);
}

/// The page in a real browser, with a profile folder of its own. It needs Node
/// 22 or later and a Chromium, so CI does not run it.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs Chromium: set CHROMIUM_PATH"]
async fn the_page_works_in_a_browser() {
    let chromium = std::env::var("CHROMIUM_PATH").expect("CHROMIUM_PATH");
    let machine = Machine::new();
    let endpoint = machine.endpoint().await;
    std::fs::create_dir(machine.path("home/papers")).unwrap();
    std::fs::write(machine.path("home/papers/Made up.pdf"), made_up_pdf()).unwrap();
    let mut viewer = machine.start(&endpoint, &[]);
    let link = viewer.link().await;
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/web/tests/browser-smoke.cjs");
    let mut browser = Command::new("node");
    browser
        .arg(script)
        .env("CHROMIUM_PATH", chromium)
        .env("VIEWER_LINK", link)
        .env("BROWSER_PROFILE", machine.path("profile"));
    let run = tokio::task::spawn_blocking(move || browser.status());
    assert!(run.await.unwrap().unwrap().success());
    for call in endpoint.calls() {
        assert!(
            call.tool.is_none()
                || call.tool.as_deref() == Some("orient")
                || call.arguments["db"] == "laptop_kb"
        );
    }
}

// --- the folder screen ---

/// Writes one file of the made-up home.
fn put(home: &Path, place: &str, text: &str) {
    let path = home.join(place);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn the_folder_screen_marks_plans_ingests_and_takes_off() {
    let machine = Machine::new();
    let home = machine.path("home");
    for place in [
        "Docs/a.md",
        "Docs/old/b.md",
        "Pictures/c.md",
        "Unmarked/secretname.md",
    ] {
        put(&home, place, "text");
    }
    let endpoint = machine.endpoint().await;
    let (_viewer, page) = machine.open(&endpoint).await;
    assert_eq!(page.get("/folders").await.status, 200);
    assert_eq!(page.get("/api/start").await.json()["folders"], true);
    let tree = page.ok("list", json!({"at": "", "hidden": false})).await;
    assert_eq!(tree["rows"].as_array().unwrap().len(), 3, "{tree}");

    let both = json!({"mapped": ["Docs", "Pictures"], "not_mapped": [],
                      "embedded": ["Docs"], "not_embedded": []});
    let state = page.ok("marks", json!({})).await["state"].clone();
    let plan = page.ok("plan", json!({"marks": both, "from": state})).await;
    assert_eq!(plan["map"]["add"], 3, "{plan}");
    assert_eq!(plan["map"]["files"], 3, "{plan}");
    assert_eq!(plan["embed"]["files"], 2, "{plan}");
    assert!(endpoint.places().is_empty());
    let summary = page.ingest(&plan, false).await;
    assert_eq!(summary, "Mapped 3 folders and 3 files. Read 2 files.");
    let places = endpoint.places();
    assert_eq!(places["Docs/a.md"].as_deref(), Some("current"));
    assert_eq!(places["Docs/old/b.md"].as_deref(), Some("current"));
    assert_eq!(places["Pictures/c.md"].as_deref(), Some("mapped"));

    // Take a folder off: the question, and without its answer nothing happens.
    let one = json!({"mapped": ["Pictures"], "not_mapped": [],
                     "embedded": [], "not_embedded": []});
    let state = page.ok("marks", json!({})).await["state"].clone();
    let plan = page.ok("plan", json!({"marks": one, "from": state})).await;
    assert_eq!(plan["map"]["take_off"], 2, "{plan}");
    assert_eq!(plan["remove"]["unmapped"], 2, "{plan}");
    let body = json!({"plan": plan["plan"], "confirmed": false, "remove_gone": false});
    let refused = page.post("ingest", body).await;
    assert_eq!(refused.json()["code"], "CONFIRM", "{}", refused.body);
    assert_eq!(endpoint.places(), places);
    let summary = page.ingest(&plan, true).await;
    assert_eq!(
        summary,
        "Took 2 folders off the map. Removed what was read of 2 files."
    );
    let left: Vec<String> = endpoint.places().into_keys().collect();
    assert_eq!(left, ["Pictures", "Pictures/c.md"]);

    let sent = format!(
        "{:?}",
        endpoint
            .calls()
            .iter()
            .map(|c| c.arguments.clone())
            .collect::<Vec<_>>()
    );
    assert!(!sent.contains("secretname") && !sent.contains("Unmarked"));
}

/// Not a test: the viewer over a made-up home and the stand-in endpoint, for a
/// person to try the folder screen in a browser. It runs until it is stopped.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs until stopped: a folder screen to try by hand"]
async fn a_folder_screen_to_try() {
    if std::env::var_os("HADES_TRY_FOLDERS").is_none() {
        return;
    }
    let cache = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/hades-tmp");
    std::fs::create_dir_all(&cache).unwrap();
    // Each start makes a new one. An older one can be deleted by hand.
    let dir = tempfile::Builder::new()
        .prefix("folder-trial-")
        .tempdir_in(cache)
        .unwrap();
    let machine = Machine::within(dir);
    let home = machine.path("home");
    made_up_home(&home);
    let endpoint = machine.endpoint().await;
    let mut viewer = machine.start(&endpoint, &[]);
    let link = viewer.link().await;
    println!("\nThe made-up home is {}", home.display());
    println!("Open this link once: {link}");
    println!("Then press \"Folders\". To stop, press Ctrl+C here.\n");
    viewer.ended(Duration::from_secs(24 * 60 * 60)).await;
}

fn made_up_home(home: &Path) {
    let long = "a-very-long-folder-name-that-goes-on-and-on-".repeat(5);
    for place in [
        "Documents/letters/2025/spring.md",
        "Documents/letters/2026/winter.md",
        "Documents/papers/new/one.md",
        "Documents/papers/old/two.md",
        "Documents/papers/old-2/three.md",
        "Pictures/holiday/beach/list.txt",
        "Code/app/src/main.rs",
        "Code/app/node_modules/pkg/index.js",
        "node_modules/pkg/index.js",
        "Work/closed-project/plan.md",
        "Private/diary.md",
        ".cache/thing/x",
        ".config/fish/config.fish",
        ".local/share/notes/n.md",
        "Odd <b>bold<b> & \"quoted\" 'names'/a <i>file<i>.md",
        "loose-file.txt",
    ] {
        put(home, place, "made up\n");
    }
    put(home, &format!("{long}/inside.md"), "made up\n");
    for number in 0..300 {
        put(home, &format!("Reading/paper-{number:03}.md"), "made up\n");
    }
    for place in [".ssh/id_ed25519", ".ssh/known_hosts"] {
        put(home, place, "");
    }
    put(
        home,
        ".config/hades/map.yaml",
        "private:\n- Private\nclosed:\n- Work/closed-project\n",
    );
    // The viewer refuses a settings file that others can write.
    for (place, mode) in [(".config/hades", 0o700), (".config/hades/map.yaml", 0o600)] {
        std::fs::set_permissions(home.join(place), std::fs::Permissions::from_mode(mode)).unwrap();
    }
}

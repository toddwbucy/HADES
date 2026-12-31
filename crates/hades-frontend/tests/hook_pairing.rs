//! The pairing with the real program on both ends of the socket: `hades-viewer
//! serve` against a fake endpoint, and `hades-viewer hook` as Claude Code runs
//! it (g9 step 3). No Claude Code is in it. Every process here is started by its
//! test, and ended by its own handle.

// The other test of this crate reads what the endpoint recorded in full.
#[allow(dead_code)]
#[path = "support/fake_endpoint.rs"]
mod fake_endpoint;

use std::fs::{File, Permissions};
use std::io::Write;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use fake_endpoint::FakeEndpoint;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Words that are in no other text, so finding one anywhere is a leak.
const TOKEN: &str = "marker-token-9d3a71c2e8";
const OTHER: &str = "marker-session-4417";
const LIMIT: Duration = Duration::from_secs(20);
/// Far more than a hook takes, with room for a loaded machine, and far less
/// than a hook that waits for someone.
const PROMPTLY: Duration = Duration::from_secs(5);
/// What the settings file holds (`hook::HOOK_COMMAND`).
const HOOK_COMMAND: &str = "hades-viewer hook 2>/dev/null || true";
const READY: &str = "hades-viewer is ready. Open this link once: ";

// --- the machine: an identity folder, a runtime folder, an empty PATH, a HOME ---

struct Machine {
    dir: tempfile::TempDir,
    key_lines: Vec<String>,
}

impl Machine {
    fn new() -> (Self, rcgen::Certificate) {
        let dir = tempfile::tempdir().unwrap();
        for folder in ["id", "run", "bin", "home"] {
            std::fs::create_dir(dir.path().join(folder)).unwrap();
        }
        let key = rcgen::KeyPair::generate().unwrap();
        let params = rcgen::CertificateParams::new(vec!["laptop".to_string()]).unwrap();
        let client = params.self_signed(&key).unwrap();
        let pem = key.serialize_pem();
        let key_lines = pem.lines().filter(|line| !line.starts_with("-----"));
        let key_lines = key_lines.map(str::to_owned).collect();
        let machine = Self { dir, key_lines };
        for folder in ["id", "run"] {
            machine.set_mode(folder, 0o700);
        }
        machine.write("client.token", &format!("{TOKEN}\n"), 0o600);
        machine.write("client.crt", &client.pem(), 0o600);
        machine.write("client.key", &pem, 0o600);
        (machine, client)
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

    /// The viewer, up to its ready line.
    async fn start(&self, endpoint: &FakeEndpoint) -> (Viewer, Page) {
        let child = Command::new(env!("CARGO_BIN_EXE_hades-viewer"))
            .args(["serve", "--mcp-endpoint", &endpoint.url, "--identity-dir"])
            .arg(self.path("id"))
            .env_clear()
            .env("PATH", self.path("bin"))
            .env("HOME", self.path("home"))
            .env("CLAUDE_CONFIG_DIR", self.path("home"))
            .env("XDG_RUNTIME_DIR", self.path("run"))
            .env("RUST_LOG", "trace")
            .current_dir(self.dir.path())
            .stdin(Stdio::null())
            .stdout(File::create(self.path("stdout")).unwrap())
            .stderr(File::create(self.path("stderr")).unwrap())
            .spawn()
            .unwrap();
        let mut viewer = Viewer(child);
        let start = Instant::now();
        let link = loop {
            let text = std::fs::read_to_string(self.path("stdout")).unwrap();
            if let Some(line) = text.strip_suffix('\n') {
                break line.strip_prefix(READY).unwrap().to_owned();
            }
            let log = || std::fs::read_to_string(self.path("stderr")).unwrap();
            assert!(
                viewer.0.try_wait().unwrap().is_none(),
                "it ended: {}",
                log()
            );
            assert!(start.elapsed() < LIMIT, "no link: {}", log());
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        (viewer, Page::open(&link).await)
    }

    /// The program with the argument `hook`, as Claude Code starts it.
    fn hook(&self, input: &Value) -> Run {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hades-viewer"));
        command.arg("hook").env_clear();
        command.env("XDG_RUNTIME_DIR", self.path("run"));
        run(command, Some(input))
    }

    /// The command of the settings file, in a shell with this PATH.
    fn through_shell(&self, path: &Path, input: &Value) -> Run {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", HOOK_COMMAND]).env_clear();
        command.env("PATH", path);
        command.env("XDG_RUNTIME_DIR", self.path("run"));
        run(command, Some(input))
    }
}

struct Run {
    code: Option<i32>,
    out: String,
    err: String,
    took: Duration,
}

impl Run {
    /// Nothing on either stream, and no notice for the person.
    fn silent(&self) -> &Self {
        assert_eq!(
            (self.code, self.out.as_str(), self.err.as_str()),
            (Some(0), "", "")
        );
        assert!(self.took < PROMPTLY, "it took {:?}", self.took);
        self
    }
}

/// With no input, standard input stays open: nobody ever ends it.
fn run(mut command: Command, input: Option<&Value>) -> Run {
    let start = Instant::now();
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let held = match input {
        Some(input) => {
            // A program that is not ours can end before it has read.
            let mut stdin = child.stdin.take().unwrap();
            let _ = stdin.write_all(input.to_string().as_bytes());
            None
        }
        None => child.stdin.take(),
    };
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > LIMIT {
            let _ = child.kill();
            panic!("it still runs");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let took = start.elapsed();
    drop(held);
    let output = child.wait_with_output().unwrap();
    Run {
        code: output.status.code(),
        out: String::from_utf8(output.stdout).unwrap(),
        err: String::from_utf8(output.stderr).unwrap(),
        took,
    }
}

fn event(name: &str, session: &str) -> Value {
    json!({
        "hook_event_name": name,
        "session_id": session,
        "cwd": "/work/my-project",
        "source": "startup",
        "prompt": "What is open?",
        "tool_name": "mcp__hades__db_get",
    })
}

struct Viewer(Child);

impl Drop for Viewer {
    /// SIGKILL: the viewer gets no chance to take its socket file away.
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

// --- the page ---

struct Page {
    addr: SocketAddr,
    cookie: String,
    key: String,
}

async fn exchange(addr: SocketAddr, request: String) -> (u16, String, String) {
    let exchange = async {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut reply = Vec::new();
        stream.read_to_end(&mut reply).await.unwrap();
        String::from_utf8_lossy(&reply).into_owned()
    };
    let reply = tokio::time::timeout(LIMIT, exchange).await.unwrap();
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    (status, head.to_owned(), body.to_owned())
}

impl Page {
    async fn open(link: &str) -> Self {
        let rest = link.strip_prefix("http://").unwrap();
        let (addr, target) = rest.split_at(rest.find('/').unwrap());
        let addr: SocketAddr = addr.parse().unwrap();
        let request = format!("GET {target} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        let (status, head, body) = exchange(addr, request).await;
        assert_eq!(status, 200, "{body}");
        let part = |text: &str, before: &str, after: &str| {
            let (_, rest) = text.split_once(before).unwrap();
            rest.split_once(after).unwrap().0.to_owned()
        };
        Self {
            addr,
            cookie: part(&head, "set-cookie: ", ";"),
            key: part(&body, "page-key\" content=\"", "\""),
        }
    }

    fn headers(&self) -> String {
        format!(
            "Host: {}\r\nConnection: close\r\nCookie: {}\r\nx-hades-page-key: {}\r\n\
             x-hades-database: laptop_kb\r\n",
            self.addr, self.cookie, self.key
        )
    }

    async fn post(&self, target: &str, body: Value) {
        let body = body.to_string();
        let request = format!(
            "POST {target} HTTP/1.1\r\n{}Origin: http://{}\r\nx-hades-workspace: 1\r\n\
             Content-Length: {}\r\n\r\n{body}",
            self.headers(),
            self.addr,
            body.len()
        );
        let (status, _, reply) = exchange(self.addr, request).await;
        assert_eq!(status, 204, "{target}: {reply}");
    }

    async fn pick(&self, session: &str) {
        let body = json!({"session": session, "picked": true});
        self.post("/api/pair", body).await;
    }

    async fn show(&self, name: &str) {
        let node = json!({"id": "documents/paper_a", "name": name});
        let view = json!({"graph": "papers", "node": node, "edge": null});
        self.post("/api/view", json!({"tab": "t1", "view": view}))
            .await;
    }

    /// The rows of the session list.
    async fn sessions(&self) -> Vec<Value> {
        let request = format!("GET /api/pairing HTTP/1.1\r\n{}\r\n", self.headers());
        let (status, _, body) = exchange(self.addr, request).await;
        assert_eq!(status, 200, "{body}");
        let list: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(list["state"], "on", "{body}");
        list["sessions"].as_array().unwrap().clone()
    }
}

/// A viewer with one picked session, `s1`, and a node open.
async fn paired(machine: &Machine, endpoint: &FakeEndpoint) -> (Viewer, Page) {
    let (viewer, page) = machine.start(endpoint).await;
    machine.hook(&event("SessionStart", "s1")).silent();
    page.show("Paper A").await;
    page.pick("s1").await;
    (viewer, page)
}

async fn endpoint(machine: &Machine, client: &rcgen::Certificate) -> FakeEndpoint {
    let endpoint = FakeEndpoint::start(Some(client.der().clone())).await;
    machine.write("endpoint.crt", &endpoint.certificate, 0o644);
    endpoint
}

// --- the tests ---

#[tokio::test]
async fn a_picked_session_gets_the_packet() {
    let (machine, client) = Machine::new();
    let endpoint = endpoint(&machine, &client).await;
    let (_viewer, page) = machine.start(&endpoint).await;
    machine.hook(&event("SessionStart", "s1")).silent();
    page.show("/srv/people/alice/Paper A.pdf").await;
    page.pick("s1").await;

    let run = machine.hook(&event("UserPromptSubmit", "s1"));
    assert_eq!((run.code, run.err.as_str()), (Some(0), ""));
    let lines: Vec<_> = run.out.lines().collect();
    assert_eq!(lines.len(), 3, "{}", run.out);
    assert!(lines[0].starts_with("HADES front end, view at "));
    assert_eq!(lines[1], "database: laptop_kb");
    assert_eq!(
        lines[2],
        "graph: papers, node documents/paper_a \"Paper A.pdf\""
    );
    assert!(!run.out.contains("alice") && !run.out.contains("people"));
    assert_eq!(page.sessions().await[0]["last_packet"]["text"], run.out);
    // Nothing has changed, so nothing is said again.
    machine.hook(&event("UserPromptSubmit", "s1")).silent();
}

#[tokio::test]
async fn a_session_that_was_not_picked_gets_nothing() {
    let (machine, client) = Machine::new();
    let endpoint = endpoint(&machine, &client).await;
    let (_viewer, page) = paired(&machine, &endpoint).await;
    let calls = endpoint.calls().len();

    for name in ["SessionStart", "UserPromptSubmit", "PostToolUse"] {
        machine.hook(&event(name, OTHER)).silent();
    }
    let rows = page.sessions().await;
    let other = rows.iter().find(|row| row["id"] == OTHER).expect("listed");
    assert_eq!(other["picked"], false);
    assert_eq!(other["last_packet"], Value::Null);
    machine.hook(&event("SessionEnd", OTHER)).silent();
    assert_eq!(page.sessions().await.len(), 1);

    let held: Vec<_> = std::fs::read_dir(machine.path("run/hades-viewer"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(held.len(), 2, "{held:?}");
    let lock = std::fs::read(machine.path("run/hades-viewer/hook.lock")).unwrap();
    assert!(lock.is_empty());
    let log = std::fs::read_to_string(machine.path("stderr")).unwrap();
    assert!(!log.contains(OTHER), "{log}");
    assert_eq!(endpoint.calls().len(), calls);
}

#[tokio::test]
async fn with_no_viewer_the_hook_is_silent_and_fast() {
    let (machine, _) = Machine::new();
    let prompt = event("UserPromptSubmit", "s1");
    // No folder of the viewer's, then a socket file that nobody listens on.
    machine.hook(&prompt).silent();
    std::fs::create_dir(machine.path("run/hades-viewer")).unwrap();
    drop(UnixListener::bind(machine.path("run/hades-viewer/hook.sock")).unwrap());
    machine.hook(&prompt).silent();

    let mut command = Command::new(env!("CARGO_BIN_EXE_hades-viewer"));
    command.arg("hook").env_clear();
    run(command, Some(&prompt)).silent();

    machine.set_mode("run", 0o755);
    machine.hook(&prompt).silent();
}

#[tokio::test]
async fn with_a_viewer_that_hangs_the_hook_still_ends() {
    let (machine, _) = Machine::new();
    std::fs::create_dir(machine.path("run/hades-viewer")).unwrap();
    // It takes the connection into its queue and never answers.
    let _listener = UnixListener::bind(machine.path("run/hades-viewer/hook.sock")).unwrap();
    machine.hook(&event("UserPromptSubmit", "s1")).silent();

    // And the same with an input that nobody ends.
    let mut command = Command::new(env!("CARGO_BIN_EXE_hades-viewer"));
    command.arg("hook").env_clear();
    run(command, None).silent();
}

#[tokio::test]
async fn the_command_line_never_blocks_a_prompt() {
    let (machine, _) = Machine::new();
    let prompt = event("UserPromptSubmit", "s1");
    // No `hades-viewer` at all: the shell's own code would be 127.
    machine
        .through_shell(&machine.path("bin"), &prompt)
        .silent();
    // An older one, which does not know `hook`: clap ends with 2, and 2 blocks.
    let old = machine.path("bin/hades-viewer");
    std::fs::write(&old, "#!/bin/sh\necho unrecognized >&2\nexit 2\n").unwrap();
    machine.set_mode("bin/hades-viewer", 0o755);
    machine
        .through_shell(&machine.path("bin"), &prompt)
        .silent();
}

#[tokio::test]
async fn a_tool_call_shows_in_the_list() {
    let (machine, client) = Machine::new();
    let endpoint = endpoint(&machine, &client).await;
    let (_viewer, page) = paired(&machine, &endpoint).await;
    machine.hook(&event("PostToolUse", "s1")).silent();
    assert_eq!(page.sessions().await[0]["last_tool"]["name"], "db_get");
}

#[tokio::test]
async fn no_secret_reaches_a_hook() {
    let (machine, client) = Machine::new();
    let endpoint = endpoint(&machine, &client).await;
    let (_viewer, page) = paired(&machine, &endpoint).await;
    let mut said = String::new();
    for name in [
        "SessionStart",
        "UserPromptSubmit",
        "PostToolUse",
        "SessionEnd",
    ] {
        let run = machine.hook(&event(name, "s1"));
        said.push_str(&run.out);
        said.push_str(&run.err);
    }
    assert!(said.contains("documents/paper_a"), "a packet went out");
    said.push_str(&format!("{:?}", page.sessions().await));
    assert!(!said.contains(TOKEN));
    assert!(!machine.key_lines.is_empty());
    for line in &machine.key_lines {
        assert!(!said.contains(line.as_str()));
    }
}

#[tokio::test]
async fn a_viewer_killed_and_started_again_answers() {
    let (machine, client) = Machine::new();
    let endpoint = endpoint(&machine, &client).await;
    let (viewer, _) = paired(&machine, &endpoint).await;
    drop(viewer);
    assert!(machine.path("run/hades-viewer/hook.sock").exists());
    machine.hook(&event("UserPromptSubmit", "s1")).silent();

    let (_viewer, page) = machine.start(&endpoint).await;
    // The new one holds no pick.
    machine.hook(&event("UserPromptSubmit", "s1")).silent();
    page.show("Paper A").await;
    page.pick("s1").await;
    let run = machine.hook(&event("UserPromptSubmit", "s1"));
    assert!(run.out.contains("documents/paper_a"), "{}", run.out);
}

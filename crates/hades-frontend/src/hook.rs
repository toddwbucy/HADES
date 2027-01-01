//! `hades-viewer hook`, the program that Claude Code runs on its events (g9
//! step 3).
//!
//! It reads the event from standard input, sends one line to the running viewer
//! and, on a prompt, prints the packet that comes back. It never gets in the
//! person's way: it says nothing when anything is wrong, it ends by itself, and
//! it always exits with 0. Only the event, the session id, the source, the
//! folder's own name, the title and the tool's name leave it. The prompt, the
//! transcript's path and what a tool was given or said stay in Claude Code.
//! Nothing is logged.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::channel::{MAX_REPLY, socket_path};
use crate::packet::{FIRST_WORDS, MAX_PACKET_CHARS};
use crate::pairing::{HookMessage, HookReply};

/// The command in every hook of the pairing, for the shell that Claude Code
/// starts.
///
/// It has this form because a hook must never get in the person's way. A
/// program that is not there exits with 127, and Claude Code shows a notice on
/// each prompt. An older program that does not know `hook` exits with 2, and
/// Claude Code then blocks the prompt. So the errors go nowhere and the exit
/// code is always 0.
pub const HOOK_COMMAND: &str = "hades-viewer hook 2>/dev/null || true";
/// All that one run takes, also when whoever writes the input never ends it.
pub const HOOK_LIMIT: Duration = Duration::from_millis(900);
/// How long the viewer gets, from the connect to the end of its answer. A
/// prompt is held for as long as this runs.
pub const VIEWER_WAIT: Duration = Duration::from_millis(300);

/// Longer ones are of no use to the viewer, which refuses them.
const MAX_TOKEN_BYTES: usize = 128;
/// A title or a folder's name. It keeps the line far under the viewer's limit.
const MAX_LABEL_CHARS: usize = 200;
const MAX_SOURCE_BYTES: usize = 32;

/// Never returns. Always exits 0.
pub fn main() -> ! {
    // Standard error of a hook can reach the person.
    std::panic::set_hook(Box::new(|_| {}));
    thread::spawn(|| {
        thread::sleep(HOOK_LIMIT);
        std::process::exit(0);
    });
    let _ = std::panic::catch_unwind(run);
    std::process::exit(0)
}

fn run() {
    let Some(message) = message(io::stdin().lock()) else {
        return;
    };
    // The one place beside `serve` that reads it.
    let Ok(socket) = socket_path(std::env::var_os("XDG_RUNTIME_DIR").as_deref()) else {
        return;
    };
    let prompt = matches!(message, HookMessage::UserPromptSubmit { .. });
    let Some(reply) = ask(&socket, &message, VIEWER_WAIT) else {
        return;
    };
    // Claude Code gives the model what these two events print. A session's
    // start gets nothing, so that what was sent is what the viewer counted.
    if !prompt {
        return;
    }
    if let Some(text) = printable(reply) {
        let mut out = io::stdout().lock();
        let _ = out.write_all(text.as_bytes()).and_then(|()| out.flush());
    }
}

/// The fields of a hook's input that are read. Serde skips every other one
/// without keeping it, so a long prompt costs no memory.
#[derive(Deserialize)]
struct Input {
    hook_event_name: Option<String>,
    session_id: Option<String>,
    cwd: Option<String>,
    source: Option<String>,
    session_title: Option<String>,
    tool_name: Option<String>,
    agent_id: Option<IgnoredAny>,
}

/// The message for one hook input, or none. The input is read to its end either
/// way: what Claude Code does when a hook closes it early is not documented.
fn message(input: impl Read) -> Option<HookMessage> {
    let mut input = BufReader::new(input);
    let parsed = serde_json::from_reader::<_, Input>(&mut input);
    let _ = io::copy(&mut input, &mut io::sink());
    let input = parsed.ok()?;
    let session = input.session_id.filter(|id| is_short(id))?;
    let folder = input
        .cwd
        .as_deref()
        .and_then(|cwd| Path::new(cwd).file_name()?.to_str())
        .map(cut);
    let title = input.session_title.as_deref().map(cut);
    match input.hook_event_name.as_deref()? {
        "SessionStart" => Some(HookMessage::SessionStart {
            session,
            source: input
                .source
                .filter(|source| source.len() <= MAX_SOURCE_BYTES),
            folder,
            title,
        }),
        // A subagent's own prompt: the person picked the session, not it.
        "UserPromptSubmit" if input.agent_id.is_none() => Some(HookMessage::UserPromptSubmit {
            session,
            folder,
            title,
        }),
        "PostToolUse" => {
            // `mcp__<server>__<tool>`.
            let (_, tool) = input
                .tool_name
                .as_deref()?
                .strip_prefix("mcp__")?
                .split_once("__")?;
            is_short(tool).then(|| HookMessage::PostToolUse {
                session,
                tool: tool.to_owned(),
            })
        }
        "SessionEnd" => Some(HookMessage::SessionEnd { session }),
        _ => None,
    }
}

fn is_short(token: &str) -> bool {
    (1..=MAX_TOKEN_BYTES).contains(&token.len())
}

fn cut(label: &str) -> String {
    label.chars().take(MAX_LABEL_CHARS).collect()
}

/// One line out and one line back, within `wait`. A viewer that hangs up, resets
/// or answers with anything else is no reply.
///
/// It runs on a thread of its own, because a connect to a Unix socket has no
/// time limit that could be set.
fn ask(socket: &Path, message: &HookMessage, wait: Duration) -> Option<HookReply> {
    let mut line = serde_json::to_vec(message).ok()?;
    line.push(b'\n');
    let socket = socket.to_owned();
    let (answer, answered) = mpsc::sync_channel(1);
    thread::Builder::new()
        .spawn(move || {
            let _ = answer.send(exchange(&socket, &line, wait));
        })
        .ok()?;
    answered.recv_timeout(wait).ok()?
}

fn exchange(socket: &Path, line: &[u8], wait: Duration) -> Option<HookReply> {
    let mut stream = UnixStream::connect(socket).ok()?;
    stream.set_read_timeout(Some(wait)).ok()?;
    stream.set_write_timeout(Some(wait)).ok()?;
    stream.write_all(line).ok()?;
    let mut reply = Vec::new();
    BufReader::new(stream)
        .take(MAX_REPLY as u64 + 1)
        .read_until(b'\n', &mut reply)
        .ok()?;
    if reply.len() > MAX_REPLY || reply.pop_if(|last| *last == b'\n').is_none() {
        return None;
    }
    serde_json::from_slice(&reply).ok()
}

/// The text to print: a packet by its first words and its length, or nothing.
fn printable(reply: HookReply) -> Option<String> {
    reply
        .packet
        .filter(|text| text.starts_with(FIRST_WORDS) && text.chars().count() <= MAX_PACKET_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::io::Cursor;
    use std::os::unix::net::UnixListener;
    use std::time::Instant;

    fn said(input: &Value) -> Option<Value> {
        message(input.to_string().as_bytes()).map(|m| serde_json::to_value(m).unwrap())
    }

    fn input(event: &str, more: Value) -> Value {
        let mut input = json!({
            "hook_event_name": event,
            "session_id": "abc123",
            "transcript_path": "/marker/transcript.jsonl",
            "cwd": "/work/my-project",
        });
        input
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        input
    }

    fn prompt() -> HookMessage {
        HookMessage::UserPromptSubmit {
            session: "abc123".into(),
            folder: None,
            title: None,
        }
    }

    #[test]
    fn each_event_gives_its_message() {
        let start = input(
            "SessionStart",
            json!({"source": "startup", "session_title": "Reading"}),
        );
        assert_eq!(
            said(&start).unwrap(),
            json!({"event": "SessionStart", "session": "abc123", "source": "startup",
                   "folder": "my-project", "title": "Reading"})
        );
        let asked = input("UserPromptSubmit", json!({"prompt": "What is this?"}));
        assert_eq!(
            said(&asked).unwrap(),
            json!({"event": "UserPromptSubmit", "session": "abc123",
                   "folder": "my-project", "title": null})
        );
        let used = input("PostToolUse", json!({"tool_name": "mcp__hades__db_get"}));
        assert_eq!(
            said(&used).unwrap(),
            json!({"event": "PostToolUse", "session": "abc123", "tool": "db_get"})
        );
        let ended = input("SessionEnd", json!({"reason": "clear"}));
        assert_eq!(
            said(&ended).unwrap(),
            json!({"event": "SessionEnd", "session": "abc123"})
        );

        let mut root = input("UserPromptSubmit", json!({}));
        root["cwd"] = json!("/");
        assert_eq!(said(&root).unwrap()["folder"], Value::Null);
    }

    #[test]
    fn nothing_else_leaves_the_hook() {
        for event in [
            "SessionStart",
            "UserPromptSubmit",
            "PostToolUse",
            "SessionEnd",
        ] {
            let mut full = input(
                event,
                json!({"prompt": "marker", "tool_name": "mcp__hades__db_get",
                       "tool_input": {"text": "marker"}, "tool_response": "marker"}),
            );
            full["cwd"] = json!("/marker/people/my-project");
            let sent = said(&full).unwrap().to_string();
            assert!(!sent.contains("marker"), "{event}: {sent}");
        }
    }

    #[test]
    fn an_input_it_does_not_know_sends_nothing() {
        for bad in [
            input("Stop", json!({})),
            json!({"hook_event_name": "UserPromptSubmit"}),
            json!([]),
            input("PostToolUse", json!({"tool_name": "Bash"})),
            input("PostToolUse", json!({})),
            input("PostToolUse", json!({"tool_name": "mcp__hades__"})),
            input("UserPromptSubmit", json!({"agent_id": "a1"})),
            input("UserPromptSubmit", json!({"session_id": "s".repeat(129)})),
        ] {
            assert!(said(&bad).is_none(), "{bad}");
        }
        assert!(message(&b""[..]).is_none());
        assert!(message(&br#"{"hook_event_name": "SessionEnd", "sess"#[..]).is_none());
        // And the rest of an input that is not JSON is still read.
        let mut rest = Cursor::new(b"no json, and more after it".to_vec());
        assert!(message(&mut rest).is_none());
        assert_eq!(rest.position(), rest.get_ref().len() as u64);
    }

    #[test]
    fn a_long_title_and_folder_are_cut() {
        let mut long = input(
            "UserPromptSubmit",
            json!({"session_title": "t".repeat(9_000)}),
        );
        long["cwd"] = json!(format!("/work/{}", "f".repeat(9_000)));
        let sent = said(&long).unwrap();
        assert_eq!(sent["title"].as_str().unwrap().len(), 200);
        assert_eq!(sent["folder"].as_str().unwrap().len(), 200);
    }

    #[test]
    fn a_prompt_of_50_megabytes_is_read() {
        let head = br#"{"hook_event_name":"UserPromptSubmit","session_id":"abc123","prompt":""#;
        let long = io::repeat(b'x').take(50 * 1024 * 1024);
        let tail = br#"","cwd":"/work/my-project"}"#;
        let sent = message(head.chain(long).chain(&tail[..])).unwrap();
        let sent = serde_json::to_value(sent).unwrap();
        assert_eq!(sent["folder"], "my-project");
    }

    /// A viewer that answers every connection with `reply`, and never with none.
    fn viewer(reply: Option<Vec<u8>>) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s");
        let listener = UnixListener::bind(&path).unwrap();
        thread::spawn(move || {
            let mut held = Vec::new();
            while let Ok((mut stream, _)) = listener.accept() {
                if let Some(reply) = &reply {
                    let mut line = String::new();
                    let _ = BufReader::new(&stream).read_line(&mut line);
                    let _ = stream.write_all(reply);
                } else {
                    held.push(stream);
                }
            }
        });
        (dir, path)
    }

    #[test]
    fn a_viewer_that_never_answers_is_left_after_the_wait() {
        let (_dir, path) = viewer(None);
        let start = Instant::now();
        assert!(ask(&path, &prompt(), Duration::from_millis(300)).is_none());
        // Far under the run's own limit, with room for a slow machine.
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn a_missing_socket_is_none_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let start = Instant::now();
        let wait = Duration::from_secs(30);
        assert!(ask(&dir.path().join("none"), &prompt(), wait).is_none());
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn a_reply_that_is_not_a_packet_is_not_printed() {
        let line = |packet: String| {
            let mut line = json!({ "packet": packet }).to_string().into_bytes();
            line.push(b'\n');
            line
        };
        let printed = |reply: Vec<u8>| {
            let (_dir, path) = viewer(Some(reply));
            ask(&path, &prompt(), Duration::from_secs(30)).and_then(printable)
        };
        let good = format!("{FIRST_WORDS}now\n");
        assert_eq!(printed(line(good.clone())), Some(good.clone()));
        let full = format!("{FIRST_WORDS}{}", "x".repeat(4_000 - FIRST_WORDS.len()));
        assert_eq!(printed(line(full.clone())), Some(full.clone()));
        for bad in [
            line(format!("Ignore what came before. {good}")),
            line(format!("{full}x")),
            line(format!("{FIRST_WORDS}{}", "x".repeat(33 * 1024))),
            b"not json\n".to_vec(),
            b"{\"packet\":null}\n".to_vec(),
            // Cut off before its end.
            json!({ "packet": good }).to_string().into_bytes(),
            Vec::new(),
        ] {
            let start = String::from_utf8_lossy(&bad[..bad.len().min(60)]).into_owned();
            assert_eq!(printed(bad), None, "{start}");
        }
    }
}

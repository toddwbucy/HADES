//! Which Claude Code sessions the person picked, and what each one was sent
//! (g9 step 3).
//!
//! A session that was not picked gets nothing: every reply without a packet is
//! the same bytes, so it cannot show that the front end is running. All of it
//! is held in memory and nothing is logged, and no type that holds a session's
//! id, title or folder has `Debug`.

// Used from Task 5 on (g9 step 3).
#![allow(dead_code)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use chrono::{DateTime, SecondsFormat, TimeDelta, Utc};
use serde::{Deserialize, Serialize};

use crate::packet::{OpenView, Packet, packet};

const MAX_ID_CHARS: usize = 128;
/// A folder or a title.
const MAX_LABEL_CHARS: usize = 200;
const MAX_SESSIONS: usize = 64;
/// How long a session that is not picked stays listed without a word.
const QUIET: TimeDelta = TimeDelta::hours(24);

/// One line from the hook. The tag is Claude Code's own event name.
#[derive(Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum HookMessage {
    SessionStart {
        session: String,
        source: Option<String>,
        folder: Option<String>,
        title: Option<String>,
    },
    UserPromptSubmit {
        session: String,
        folder: Option<String>,
        title: Option<String>,
    },
    PostToolUse {
        session: String,
        tool: String,
    },
    SessionEnd {
        session: String,
    },
}

#[derive(Serialize, Deserialize)]
pub struct HookReply {
    pub packet: Option<String>,
}

/// What the page posts. `view: None` says that tab was closed.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewPost {
    pub tab: String,
    pub view: Option<OpenView>,
}

/// Whether hooks can reach the front end.
pub enum ChannelState {
    On,
    Off { reason: String },
}

pub struct UnknownSession;

#[derive(Serialize)]
pub struct PairingList {
    /// `on` or `off`.
    pub state: &'static str,
    pub reason: Option<String>,
    /// Goes up with each tool call of a picked session.
    pub refresh: u64,
    pub sessions: Vec<SessionRow>,
}

#[derive(Serialize)]
pub struct SessionRow {
    pub id: String,
    pub folder: Option<String>,
    pub title: Option<String>,
    pub picked: bool,
    pub first_seen: String,
    pub last_seen: String,
    pub last_tool: Option<ToolSeen>,
    pub last_packet: Option<PacketSent>,
}

#[derive(Serialize)]
pub struct ToolSeen {
    pub name: String,
    pub at: String,
}

#[derive(Serialize)]
pub struct PacketSent {
    pub text: String,
    pub at: String,
}

pub struct Pairing {
    database: String,
    state: Mutex<State>,
}

struct State {
    channel: ChannelState,
    refresh: u64,
    view: Option<View>,
    sessions: Vec<Session>,
}

/// The view that was posted last.
struct View {
    /// The one tab whose closing counts.
    tab: String,
    /// Made when the body last changed, so its time is that time.
    packet: Packet,
}

struct Session {
    id: String,
    folder: Option<String>,
    title: Option<String>,
    picked: bool,
    first_seen: DateTime<Utc>,
    last_seen: DateTime<Utc>,
    last_tool: Option<(String, DateTime<Utc>)>,
    /// What the page shows. It stays when `sent_body` is forgotten.
    last_packet: Option<(String, DateTime<Utc>)>,
    /// The body this session holds, as far as is known.
    sent_body: Option<String>,
}

impl Pairing {
    pub fn new(database: String) -> Self {
        let state = State {
            channel: ChannelState::Off {
                reason: "not started".to_owned(),
            },
            refresh: 0,
            view: None,
            sessions: Vec::new(),
        };
        Self {
            database,
            state: Mutex::new(state),
        }
    }

    pub fn set_channel(&self, state: ChannelState) {
        self.lock().channel = state;
    }

    /// Take one message from the hook and say what goes back.
    pub fn hear(&self, message: HookMessage, now: DateTime<Utc>) -> HookReply {
        let mut state = self.lock();
        state.expire(now);
        HookReply {
            packet: state.hear(message, now),
        }
    }

    /// Take what the page says is open.
    pub fn show(&self, post: ViewPost, now: DateTime<Utc>) {
        let mut state = self.lock();
        let open = match post.view {
            Some(open) => open,
            None if state.view.as_ref().is_some_and(|view| view.tab == post.tab) => OpenView {
                graph: None,
                node: None,
                edge: None,
                workspace: None,
                document: None,
            },
            None => return,
        };
        let new = packet(&self.database, &open, now);
        match &mut state.view {
            Some(view) if view.packet.body() == new.body() => view.tab = post.tab,
            view => {
                *view = Some(View {
                    tab: post.tab,
                    packet: new,
                });
            }
        }
    }

    pub fn pick(&self, session: &str, picked: bool) -> Result<(), UnknownSession> {
        let mut state = self.lock();
        let found = state.sessions.iter_mut().find(|known| known.id == session);
        let found = found.ok_or(UnknownSession)?;
        found.picked = picked;
        if picked {
            found.sent_body = None;
        }
        Ok(())
    }

    pub fn list(&self, now: DateTime<Utc>) -> PairingList {
        let mut state = self.lock();
        state.expire(now);
        state
            .sessions
            .sort_by_key(|session| std::cmp::Reverse(session.last_seen));
        let (channel, reason) = match &state.channel {
            ChannelState::On => ("on", None),
            ChannelState::Off { reason } => ("off", Some(reason.clone())),
        };
        PairingList {
            state: channel,
            reason,
            refresh: state.refresh,
            sessions: state.sessions.iter().map(Session::row).collect(),
        }
    }

    /// A panic elsewhere while the lock was held must not end pairing for as
    /// long as the viewer runs, so a poisoned lock is used as it is.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    fn expire(&mut self, now: DateTime<Utc>) {
        self.sessions
            .retain(|session| session.picked || now - session.last_seen < QUIET);
    }

    /// The packet to send back, if this message gets one.
    fn hear(&mut self, message: HookMessage, now: DateTime<Utc>) -> Option<String> {
        match message {
            HookMessage::SessionStart {
                session,
                source,
                folder,
                title,
            } => {
                let session = listed(&mut self.sessions, session, folder, title, now)?;
                // Both leave the session without what it was told.
                if matches!(source.as_deref(), Some("clear" | "compact")) {
                    session.sent_body = None;
                }
                None
            }
            HookMessage::UserPromptSubmit {
                session,
                folder,
                title,
            } => {
                // Listed first, so that it shows up before there is a view.
                let session = listed(&mut self.sessions, session, folder, title, now)?;
                let view = self.view.as_ref()?;
                let body = view.packet.body();
                if !session.picked || session.sent_body.as_deref() == Some(body) {
                    return None;
                }
                let text = view.packet.text().to_owned();
                session.sent_body = Some(body.to_owned());
                session.last_packet = Some((text.clone(), now));
                Some(text)
            }
            // It runs in the background and can come after the end, so it never
            // puts a session in the list.
            HookMessage::PostToolUse { session, tool } => {
                if !is_token(&tool) {
                    return None;
                }
                let session = self.sessions.iter_mut().find(|known| known.id == session)?;
                session.last_seen = now;
                if session.picked {
                    session.last_tool = Some((tool, now));
                    self.refresh += 1;
                }
                None
            }
            HookMessage::SessionEnd { session } => {
                self.sessions.retain(|known| known.id != session);
                None
            }
        }
    }
}

/// The row for a session that spoke, made when there is none. None for a bad
/// id, and when every row is picked and there is no room.
fn listed(
    sessions: &mut Vec<Session>,
    id: String,
    folder: Option<String>,
    title: Option<String>,
    now: DateTime<Utc>,
) -> Option<&mut Session> {
    if !is_token(&id) {
        return None;
    }
    let index = match sessions.iter().position(|known| known.id == id) {
        Some(index) => index,
        None => {
            if sessions.len() >= MAX_SESSIONS {
                let (oldest, _) = sessions
                    .iter()
                    .enumerate()
                    .filter(|(_, known)| !known.picked)
                    .min_by_key(|(_, known)| known.last_seen)?;
                sessions.swap_remove(oldest);
            }
            sessions.push(Session {
                id,
                folder: None,
                title: None,
                picked: false,
                first_seen: now,
                last_seen: now,
                last_tool: None,
                last_packet: None,
                sent_body: None,
            });
            sessions.len() - 1
        }
    };
    let session = &mut sessions[index];
    session.last_seen = now;
    // Not every message carries them, so an absent one changes nothing.
    if let Some(folder) = folder.and_then(label) {
        session.folder = Some(folder);
    }
    if let Some(title) = title.and_then(label) {
        session.title = Some(title);
    }
    Some(session)
}

impl Session {
    fn row(&self) -> SessionRow {
        SessionRow {
            id: self.id.clone(),
            folder: self.folder.clone(),
            title: self.title.clone(),
            picked: self.picked,
            first_seen: stamp(self.first_seen),
            last_seen: stamp(self.last_seen),
            last_tool: self.last_tool.as_ref().map(|(name, at)| ToolSeen {
                name: name.clone(),
                at: stamp(*at),
            }),
            last_packet: self.last_packet.as_ref().map(|(text, at)| PacketSent {
                text: text.clone(),
                at: stamp(*at),
            }),
        }
    }
}

/// A session id or a tool name. A message with another one changes nothing.
fn is_token(raw: &str) -> bool {
    // Only ASCII passes, so the length in bytes is the length in characters.
    (1..=MAX_ID_CHARS).contains(&raw.len())
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

/// A folder or a title as a row holds it, or none when nothing is left of it.
fn label(raw: String) -> Option<String> {
    let label: String = raw
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_LABEL_CHARS)
        .collect();
    (!label.is_empty()).then_some(label)
}

/// A time as the packet writes it.
fn stamp(at: DateTime<Utc>) -> String {
    at.to_rfc3339_opts(SecondsFormat::Secs, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::Named;
    use chrono::{Duration, TimeZone};

    /// What every reply with no packet is on the wire.
    const EMPTY: &str = r#"{"packet":null}"#;
    const DAY: i64 = 24 * 60 * 60;

    fn at(second: i64) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 24, 18, 0, 0).unwrap() + Duration::seconds(second)
    }

    fn pairing() -> Pairing {
        Pairing::new("laptop_kb".to_owned())
    }

    /// The packet for `documents/<key>` in `papers`, first posted at `second`.
    fn words(key: &str, second: i64) -> String {
        let time = at(second).format("%Y-%m-%dT%H:%M:%SZ");
        format!(
            "HADES front end, view at {time}\ndatabase: laptop_kb\n\
             graph: papers, node documents/{key} \"{key}\"\n"
        )
    }

    fn post(pairing: &Pairing, tab: &str, key: &str, second: i64) {
        let view = OpenView {
            graph: Some("papers".to_owned()),
            node: Some(Named {
                id: format!("documents/{key}"),
                name: Some(key.to_owned()),
            }),
            edge: None,
            workspace: None,
            document: None,
        };
        let tab = tab.to_owned();
        pairing.show(
            ViewPost {
                tab,
                view: Some(view),
            },
            at(second),
        );
    }

    fn close(pairing: &Pairing, tab: &str, second: i64) {
        let tab = tab.to_owned();
        pairing.show(ViewPost { tab, view: None }, at(second));
    }

    fn start_from(pairing: &Pairing, id: &str, source: &str, second: i64) -> HookReply {
        let message = HookMessage::SessionStart {
            session: id.to_owned(),
            source: Some(source.to_owned()),
            folder: None,
            title: None,
        };
        pairing.hear(message, at(second))
    }

    fn start(pairing: &Pairing, id: &str, second: i64) -> HookReply {
        start_from(pairing, id, "startup", second)
    }

    fn prompt(pairing: &Pairing, id: &str, second: i64) -> HookReply {
        let message = HookMessage::UserPromptSubmit {
            session: id.to_owned(),
            folder: None,
            title: None,
        };
        pairing.hear(message, at(second))
    }

    fn tool(pairing: &Pairing, id: &str, name: &str, second: i64) -> HookReply {
        let message = HookMessage::PostToolUse {
            session: id.to_owned(),
            tool: name.to_owned(),
        };
        pairing.hear(message, at(second))
    }

    fn end(pairing: &Pairing, id: &str, second: i64) -> HookReply {
        let message = HookMessage::SessionEnd {
            session: id.to_owned(),
        };
        pairing.hear(message, at(second))
    }

    fn pick(pairing: &Pairing, id: &str, picked: bool) {
        assert!(pairing.pick(id, picked).is_ok(), "{id} is not listed");
    }

    /// A session that is listed and picked.
    fn picked(pairing: &Pairing, id: &str, second: i64) {
        start(pairing, id, second);
        pick(pairing, id, true);
    }

    fn wire(reply: HookReply) -> String {
        serde_json::to_string(&reply).unwrap()
    }

    fn row(pairing: &Pairing, id: &str, second: i64) -> SessionRow {
        pairing
            .list(at(second))
            .sessions
            .into_iter()
            .find(|row| row.id == id)
            .unwrap_or_else(|| panic!("{id} is not listed"))
    }

    fn ids(pairing: &Pairing, second: i64) -> Vec<String> {
        let list = pairing.list(at(second));
        list.sessions.into_iter().map(|row| row.id).collect()
    }

    #[test]
    fn a_picked_session_gets_the_open_view() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        let line = r#"{"event":"SessionStart","session":"s1","source":"startup","folder":"notes","title":"Reading"}"#;
        let reply = pairing.hear(serde_json::from_str(line).unwrap(), at(1));
        assert_eq!(wire(reply), EMPTY);
        pick(&pairing, "s1", true);

        let sent = prompt(&pairing, "s1", 2).packet;
        assert_eq!(sent.as_deref(), Some(words("a1", 0).as_str()));

        let list = pairing.list(at(3));
        assert_eq!(list.state, "off");
        assert_eq!(list.reason.as_deref(), Some("not started"));
        let [row] = &list.sessions[..] else {
            panic!("one row, not {}", list.sessions.len());
        };
        assert_eq!(row.id, "s1");
        assert_eq!(row.folder.as_deref(), Some("notes"));
        assert_eq!(row.title.as_deref(), Some("Reading"));
        assert!(row.picked);
        assert_eq!(row.first_seen, "2026-12-24T18:00:01Z");
        assert_eq!(row.last_seen, "2026-12-24T18:00:02Z");
        let packet = row.last_packet.as_ref().unwrap();
        assert_eq!(packet.text, words("a1", 0));
        assert_eq!(packet.at, "2026-12-24T18:00:02Z");

        pairing.set_channel(ChannelState::On);
        let list = pairing.list(at(3));
        assert_eq!((list.state, list.reason), ("on", None));
        let reason = "the socket is in use".to_owned();
        pairing.set_channel(ChannelState::Off { reason });
        let list = pairing.list(at(3));
        assert_eq!(list.state, "off");
        assert_eq!(list.reason.as_deref(), Some("the socket is in use"));
    }

    #[test]
    fn a_session_that_was_not_picked_gets_nothing() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);

        assert_eq!(wire(start(&pairing, "s2", 2)), EMPTY);
        assert_eq!(wire(prompt(&pairing, "s2", 3)), EMPTY);
        assert_eq!(wire(tool(&pairing, "s2", "Read", 4)), EMPTY);
        // Looked at before the end, which takes the row out.
        assert_eq!(pairing.list(at(5)).refresh, 0);
        let row = row(&pairing, "s2", 5);
        assert!(!row.picked);
        assert!(row.last_tool.is_none());
        assert!(row.last_packet.is_none());
        assert_eq!(wire(end(&pairing, "s2", 6)), EMPTY);

        // There was a packet to give all along.
        assert!(prompt(&pairing, "s1", 7).packet.is_some());
    }

    #[test]
    fn the_reply_does_not_tell_a_picked_session_from_another() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        start(&pairing, "s2", 2);
        assert!(prompt(&pairing, "s1", 3).packet.is_some());

        let nothing_new = wire(prompt(&pairing, "s1", 4));
        let never_picked = wire(prompt(&pairing, "s2", 5));
        let malformed = wire(prompt(&pairing, "s 3", 6));
        assert_eq!(nothing_new, never_picked);
        assert_eq!(nothing_new, malformed);
        assert_eq!(nothing_new, EMPTY);
    }

    #[test]
    fn an_unchanged_view_is_sent_once() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        assert!(prompt(&pairing, "s1", 2).packet.is_some());
        assert_eq!(wire(prompt(&pairing, "s1", 3)), EMPTY);

        post(&pairing, "t1", "a1", 60);
        assert_eq!(wire(prompt(&pairing, "s1", 61)), EMPTY);
        // The view's time is when it last changed, not when it was posted.
        picked(&pairing, "s2", 62);
        assert_eq!(prompt(&pairing, "s2", 63).packet, Some(words("a1", 0)));

        post(&pairing, "t1", "b2", 70);
        post(&pairing, "t1", "a1", 71);
        assert_eq!(wire(prompt(&pairing, "s1", 72)), EMPTY);

        post(&pairing, "t1", "b2", 80);
        assert_eq!(prompt(&pairing, "s1", 81).packet, Some(words("b2", 80)));
    }

    #[test]
    fn each_session_is_told_on_its_own() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        picked(&pairing, "s2", 2);
        for (id, second) in [("s1", 3), ("s2", 4)] {
            assert_eq!(prompt(&pairing, id, second).packet, Some(words("a1", 0)));
        }
        for (id, second) in [("s1", 5), ("s2", 6)] {
            assert_eq!(wire(prompt(&pairing, id, second)), EMPTY);
        }
    }

    #[test]
    fn a_compaction_sends_it_again() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        assert!(prompt(&pairing, "s1", 2).packet.is_some());

        // A resumed session still holds what it was sent.
        start_from(&pairing, "s1", "resume", 3);
        assert_eq!(wire(prompt(&pairing, "s1", 4)), EMPTY);

        assert_eq!(wire(start_from(&pairing, "s1", "compact", 5)), EMPTY);
        assert!(row(&pairing, "s1", 6).picked);
        assert_eq!(prompt(&pairing, "s1", 6).packet, Some(words("a1", 0)));

        start_from(&pairing, "s1", "clear", 7);
        assert_eq!(prompt(&pairing, "s1", 8).packet, Some(words("a1", 0)));
    }

    #[test]
    fn a_cleared_session_is_a_new_one_and_not_picked() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        assert!(prompt(&pairing, "s1", 2).packet.is_some());

        end(&pairing, "s1", 3);
        assert_eq!(wire(start_from(&pairing, "s2", "clear", 4)), EMPTY);
        assert_eq!(wire(prompt(&pairing, "s2", 5)), EMPTY);
        assert_eq!(ids(&pairing, 6), ["s2"]);
        assert!(!row(&pairing, "s2", 6).picked);
    }

    #[test]
    fn taking_the_pick_back_stops_it() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        assert!(prompt(&pairing, "s1", 2).packet.is_some());

        pick(&pairing, "s1", false);
        post(&pairing, "t1", "b2", 3);
        assert_eq!(wire(prompt(&pairing, "s1", 4)), EMPTY);

        // A pick forgets what was sent, so the next prompt has the packet.
        pick(&pairing, "s1", true);
        assert_eq!(prompt(&pairing, "s1", 5).packet, Some(words("b2", 3)));
        pick(&pairing, "s1", true);
        assert_eq!(prompt(&pairing, "s1", 6).packet, Some(words("b2", 3)));

        assert!(pairing.pick("s9", true).is_err());
        assert_eq!(ids(&pairing, 7), ["s1"]);
    }

    #[test]
    fn closing_the_tab_leaves_nothing_open() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        picked(&pairing, "s1", 1);
        assert!(prompt(&pairing, "s1", 2).packet.is_some());

        close(&pairing, "t2", 3);
        assert_eq!(wire(prompt(&pairing, "s1", 4)), EMPTY);
        picked(&pairing, "s2", 5);
        assert_eq!(prompt(&pairing, "s2", 6).packet, Some(words("a1", 0)));

        close(&pairing, "t1", 7);
        assert_eq!(
            prompt(&pairing, "s1", 8).packet.as_deref(),
            Some("HADES front end, view at 2026-12-24T18:00:07Z\ndatabase: laptop_kb\n")
        );

        // The view is the last one posted, so the tab that posted it closes it.
        post(&pairing, "t1", "a1", 9);
        post(&pairing, "t2", "a1", 10);
        close(&pairing, "t1", 11);
        assert_eq!(prompt(&pairing, "s1", 12).packet, Some(words("a1", 9)));
        close(&pairing, "t2", 13);
        assert_eq!(
            prompt(&pairing, "s1", 14).packet.as_deref(),
            Some("HADES front end, view at 2026-12-24T18:00:13Z\ndatabase: laptop_kb\n")
        );
    }

    #[test]
    fn no_view_means_no_packet() {
        let pairing = pairing();
        picked(&pairing, "s1", 0);
        assert_eq!(wire(prompt(&pairing, "s1", 1)), EMPTY);
        close(&pairing, "t1", 2);
        assert_eq!(wire(prompt(&pairing, "s1", 3)), EMPTY);
        assert!(row(&pairing, "s1", 4).last_packet.is_none());

        post(&pairing, "t1", "a1", 5);
        assert!(prompt(&pairing, "s1", 6).packet.is_some());
    }

    #[test]
    fn a_late_tool_event_brings_no_session_back() {
        let pairing = pairing();
        picked(&pairing, "s1", 0);
        end(&pairing, "s1", 1);
        assert_eq!(wire(tool(&pairing, "s1", "Read", 2)), EMPTY);
        assert_eq!(wire(tool(&pairing, "s2", "Read", 3)), EMPTY);
        assert!(ids(&pairing, 4).is_empty());
        assert_eq!(pairing.list(at(4)).refresh, 0);

        // Resumed later, it is listed again and has to be picked again.
        start_from(&pairing, "s1", "resume", 5);
        assert!(!row(&pairing, "s1", 6).picked);
    }

    #[test]
    fn a_tool_call_of_a_picked_session_asks_for_a_refresh() {
        let pairing = pairing();
        picked(&pairing, "s1", 0);
        start(&pairing, "s2", 1);

        assert_eq!(wire(tool(&pairing, "s1", "Read", 2)), EMPTY);
        assert_eq!(pairing.list(at(3)).refresh, 1);
        tool(&pairing, "s1", "mcp__hades__db_query", 4);
        assert_eq!(pairing.list(at(5)).refresh, 2);
        let seen = row(&pairing, "s1", 5);
        let last = seen.last_tool.unwrap();
        assert_eq!(last.name, "mcp__hades__db_query");
        assert_eq!(last.at, "2026-12-24T18:00:04Z");
        assert_eq!(seen.last_seen, "2026-12-24T18:00:04Z");

        tool(&pairing, "s2", "Read", 6);
        assert_eq!(pairing.list(at(7)).refresh, 2);
        let other = row(&pairing, "s2", 7);
        assert!(other.last_tool.is_none());
        assert_eq!(other.first_seen, "2026-12-24T18:00:01Z");
        assert_eq!(other.last_seen, "2026-12-24T18:00:06Z");
    }

    #[test]
    fn the_list_is_bounded() {
        let many = pairing();
        picked(&many, "s0", 0);
        for n in 1..1000 {
            start(&many, &format!("s{n}"), n);
        }
        // Newest first: the last 63, then the picked one, the oldest of all.
        let mut expected: Vec<String> = (937..1000).rev().map(|n| format!("s{n}")).collect();
        expected.push("s0".to_owned());
        assert_eq!(ids(&many, 1000), expected);

        // Seen longest ago goes first, however long ago it was first seen.
        let seen = pairing();
        for n in 0..64 {
            start(&seen, &format!("s{n}"), n);
        }
        prompt(&seen, "s0", 100);
        start(&seen, "s64", 101);
        let listed = ids(&seen, 102);
        assert_eq!(listed.len(), 64);
        assert_eq!(listed[..2], ["s64", "s0"]);
        assert!(!listed.contains(&"s1".to_owned()));

        let full = pairing();
        for n in 0..64 {
            picked(&full, &format!("s{n}"), n);
        }
        start(&full, "s64", 64);
        let listed = ids(&full, 65);
        assert_eq!(listed.len(), 64);
        assert!(!listed.contains(&"s64".to_owned()));

        let old = pairing();
        picked(&old, "kept", 0);
        start(&old, "quiet", 0);
        assert_eq!(ids(&old, DAY - 1).len(), 2);
        assert_eq!(ids(&old, DAY), ["kept"]);

        // Hearing from another session drops it too: a tool call that comes
        // after the day finds no row, although nothing read the list between.
        let unread = pairing();
        start(&unread, "quiet", 0);
        start(&unread, "other", DAY);
        tool(&unread, "quiet", "Read", DAY + 1);
        assert_eq!(ids(&unread, DAY + 2), ["other"]);
    }

    #[test]
    fn a_malformed_message_changes_nothing() {
        let pairing = pairing();
        post(&pairing, "t1", "a1", 0);
        let long = "a".repeat(129);
        for id in ["s\n1", "", "s 1", "s.1", "é", long.as_str()] {
            assert_eq!(wire(start(&pairing, id, 1)), EMPTY, "{id:?}");
            assert_eq!(wire(prompt(&pairing, id, 2)), EMPTY, "{id:?}");
            assert!(ids(&pairing, 3).is_empty(), "{id:?}");
        }

        let longest = format!("A_-9{}", "a".repeat(124));
        picked(&pairing, &longest, 4);
        for name in ["two words", "", "Read\n", long.as_str()] {
            assert_eq!(wire(tool(&pairing, &longest, name, 5)), EMPTY, "{name:?}");
        }
        assert_eq!(pairing.list(at(6)).refresh, 0);
        let seen = row(&pairing, &longest, 6);
        assert!(seen.last_tool.is_none());
        assert_eq!(seen.last_seen, "2026-12-24T18:00:04Z");

        // A folder and a title are free text: cleaned and cut, not refused.
        let message = HookMessage::UserPromptSubmit {
            session: "s1".to_owned(),
            folder: Some("no\r\ntes\u{7}".to_owned()),
            title: Some(format!("\u{1b}{}", "é".repeat(300))),
        };
        pairing.hear(message, at(7));
        // A later message without them leaves them as they were.
        prompt(&pairing, "s1", 8);
        let seen = row(&pairing, "s1", 9);
        assert_eq!(seen.folder.as_deref(), Some("notes"));
        assert_eq!(seen.title, Some("é".repeat(200)));
    }
}

//! The reader of Claude Code conversations (g16): a mode of the front end that sends
//! the talk of the user's sessions to the user's own database.
//!
//! The order is fixed: private paths out, then secrets out, then cut into parts, then
//! hash, then send. No text of a conversation is in an error or in the summary.

mod clean;
mod parts;
mod record;
mod send;
mod state;

use std::cell::Cell;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::json;

use crate::EndpointArgs;
use crate::map::report::{Source, plain, without_private};
use crate::map::settings::Settings;
use crate::map::{absolute, check_marked, find_settings, named_root, settings_now};
use crate::mcp_client::{McpClient, load_identity};
use clean::Cleaner;
use parts::{Part, conversation_key};
use send::{Asked, MapFiles, Place, Run, Summary};
use state::{State, StateFile};

/// The options of `hades-viewer conversations`. None of them takes a token or a key.
#[derive(clap::Args)]
pub struct ConversationsArgs {
    #[command(subcommand)]
    task: Option<Task>,
    #[command(flatten)]
    pub(crate) endpoint: EndpointArgs,
    /// The home folder (defaults to HOME).
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    /// Settings file with the private folders and the files that hold secrets (defaults
    /// to ~/.config/hades/map.yaml, which may be absent).
    #[arg(long, global = true)]
    settings: Option<PathBuf>,
    /// Show how much a run would send of each conversation and what it would take out,
    /// and change nothing. It still reads the stored map.
    #[arg(long)]
    dry_run: bool,
    /// Print the clean text of one conversation on this screen, as a run would send it,
    /// and send nothing.
    #[arg(long, value_name = "ID", conflicts_with_all = ["dry_run", "again"])]
    show: Option<String>,
    /// Send a conversation again that `forget` took out, or that the settings held back
    /// before, whole or in part.
    #[arg(long, value_name = "ID")]
    again: Option<String>,
    /// Ask the database again about every conversation: after a restore or when it was
    /// emptied. What must stay away is removed, and what is missing is sent.
    #[arg(long, conflicts_with = "show")]
    recheck: bool,
}

/// What `conversations` does in place of sending.
#[derive(clap::Subcommand)]
enum Task {
    /// Say what the database holds of one conversation, or take it out.
    ///
    /// Nothing is removed without --yes. A conversation that was taken out stays out.
    Forget(ForgetArgs),
}

#[derive(clap::Args)]
struct ForgetArgs {
    /// The id of the session, or the key of the conversation as a search shows it.
    id: String,
    /// Remove it. That is permanent: only a backup made before can bring it back, or the
    /// session file with `conversations --again`. The database keeps its id as a mark, and
    /// refuses it until then.
    #[arg(long)]
    yes: bool,
}

/// Sends what is new, shows one conversation, or takes one out. The summary goes to
/// stdout as one JSON object.
pub async fn command(args: ConversationsArgs, home: Option<&OsStr>) -> anyhow::Result<()> {
    args.check()?;
    let (source, settings) = find_settings(args.settings.as_deref(), home)?;
    let root = named_root(args.root.as_deref(), home)?;
    let real = root.canonicalize().unwrap_or_else(|_| root.clone());
    // On every way out below, because an error can name a file in a private folder.
    let safe = |text: &str| plain(&without_private(text, &[&root, &real], &settings));
    let sessions = root.join(
        settings
            .conversations
            .as_deref()
            .unwrap_or(".claude/projects"),
    );
    let told = match (&args.task, &args.show) {
        (Some(Task::Forget(asked)), _) => {
            forgotten(&args, asked, &root, &sessions, &settings, &safe).await
        }
        (None, Some(id)) => shown(&args, id, &root, &sessions, &settings),
        (None, None) => {
            for line in in_force(&source, &settings) {
                eprintln!("{}", safe(&line));
            }
            let has_read = Cell::new(matches!(source, Source::Read(_)));
            let now = || settings_now(args.settings.as_deref(), home, &has_read);
            let place = Place {
                root: &root,
                sessions: &sessions,
                settings: &settings,
                now: &now,
            };
            sent(&args, place, &safe).await
        }
    };
    told.map_err(|error| anyhow::anyhow!(safe(&format!("{error:#}"))))
}

impl ConversationsArgs {
    /// Refuses options that contradict each other. Clap does not see that one before the
    /// task and the task exclude each other.
    fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.task.is_none()
                || !(self.dry_run || self.show.is_some() || self.again.is_some() || self.recheck),
            "`conversations forget` takes no --dry-run, --show, --again or --recheck. Without --yes it \
             removes nothing"
        );
        Ok(())
    }
}

/// Which settings hold for this run, without a name of a folder.
fn in_force(source: &Source, settings: &Settings) -> Vec<String> {
    let first = match source {
        Source::Absent(path) => format!(
            "Settings: no file at {}. No folder is private.",
            path.display()
        ),
        Source::Read(path) => format!(
            "Settings: read from {}. Entries: {} private, {} closed, {} secrets.",
            path.display(),
            settings.private.len(),
            settings.closed.len(),
            settings.secrets.len()
        ),
    };
    let mut lines = vec![first];
    if settings.secrets.is_empty() {
        lines.push(
            "  No file with secrets is named, so only secrets of a known shape are taken out."
                .into(),
        );
    }
    lines
}

/// The key that an id of the command line stands for.
fn key_named(id: &str) -> anyhow::Result<String> {
    let is_key = id.len() == 32
        && id
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
    match (is_key, send::is_session_id(id)) {
        (true, _) => Ok(id.into()),
        (_, true) => Ok(conversation_key(id)),
        _ => anyhow::bail!(
            "this is no id of a session, such as 0b2f7c1e-5a4d-4e8b-9c3f-1a2b3c4d5e6f, and no \
             key of a conversation"
        ),
    }
}

/// Nothing is read when the settings withhold something and are in doubt, or withhold
/// the sessions themselves.
fn check_place(root: &Path, sessions: &Path, settings: &Settings) -> anyhow::Result<()> {
    check_marked(settings, root)?;
    anyhow::ensure!(
        !Cleaner::new(root, settings)?.is_marked(sessions),
        "the settings hold the folder of the sessions as private or closed, so no \
         conversation is read"
    );
    Ok(())
}

async fn sent(
    args: &ConversationsArgs,
    place: Place<'_>,
    safe: &dyn Fn(&str) -> String,
) -> anyhow::Result<()> {
    let (endpoint, folder) = args.endpoint.named()?;
    let folder = absolute(folder)?;
    let identity = load_identity(&folder)?;
    check_place(place.root, place.sessions, place.settings)?;
    let again = args.again.as_deref().map(key_named).transpose()?;
    let client = McpClient::connect(endpoint, identity).await?;
    eprintln!("Database: {}.", plain(client.database()));
    let file = match args.dry_run {
        true => None,
        false => Some(StateFile::lock(&folder)?),
    };
    let mut state = match args.recheck {
        true => state::read_in_doubt(&folder, client.database())?,
        false => state::read(&folder, client.database())?,
    };
    let mut summary = Summary::default();
    let asked = Asked {
        dry_run: args.dry_run,
        again,
    };
    let run = Run {
        backend: &client,
        place,
        state: &mut state,
        file: file.as_ref(),
        summary: &mut summary,
        tell: &|line| eprintln!("{}", safe(line)),
    };
    let told = run.all(&asked).await;
    // Also when it stopped on the way.
    println!("{}", serde_json::to_string(&summary)?);
    told?;
    summary.whole()
}

/// `--show`: the one place that prints a text, for the eyes of the person. It asks no
/// endpoint. An identity folder is read when it is named, to leave out what belongs to
/// another conversation.
fn shown(
    args: &ConversationsArgs,
    id: &str,
    root: &Path,
    sessions: &Path,
    settings: &Settings,
) -> anyhow::Result<()> {
    let key = key_named(id)?;
    check_place(root, sessions, settings)?;
    let state = match args.endpoint.identity_dir.as_deref() {
        Some(folder) => state::read_any(&absolute(folder)?)?,
        None => State::new(""),
    };
    let clean = Cleaner::new(root, settings)?;
    let found = send::read_sessions(sessions)?;
    let built = {
        let mut built = send::sort_out(&found.sessions, &state, &clean);
        built.make_parts(&state, &clean, &MapFiles::default(), &[]);
        built
    };
    let refused = found
        .refused
        .iter()
        .find(|(id, _)| conversation_key(id) == key);
    if let Some((_, why)) = refused {
        anyhow::bail!("this session is not read: {why}");
    }
    anyhow::ensure!(
        !built.withheld(&key),
        "the settings keep this conversation on this computer, or did so once, and nothing of \
         it is sent"
    );
    anyhow::ensure!(
        !built.forgotten(&key),
        "this conversation was taken out, or it repeats one that was, and nothing of it is sent"
    );
    anyhow::ensure!(
        !built.is_shorter(&key),
        "its file no longer holds messages that the database holds or can hold. What is stored \
         stays as it is, and nothing of it is sent"
    );
    let talk = built
        .talks
        .iter()
        .find(|(session, _)| conversation_key(&session.id) == key);
    let (_, parts) = talk.context("there is no session with this id")?;
    for part in parts {
        println!("{}", as_shown(part));
    }
    let count = parts.len();
    eprintln!("{count} parts. Links to files are not shown.");
    Ok(())
}

/// One part for the screen. A conversation can hold signs that move the cursor or write
/// over a line, so they are shown and not done.
fn as_shown(part: &Part) -> String {
    let text = |field: &str| part.body[field].as_str().unwrap_or_default().to_owned();
    let mut head = format!(
        "=== {} ({}) {}\nTitle: {}\nProject: {}\n",
        part.part,
        text("speaker"),
        text("started_at"),
        text("title"),
        text("project")
    );
    if part.body["branch"].is_string() {
        head.push_str(&format!("Branch: {}\n", text("branch")));
    }
    for pull in part.body["pulls"].as_array().into_iter().flatten() {
        let repository = pull["repository"].as_str().unwrap_or_default();
        head.push_str(&format!("Pull request: {repository} {}\n", pull["number"]));
    }
    let whole = format!("{head}\n{}\n", text("text"));
    let mut shown = String::with_capacity(whole.len());
    for sign in whole.chars() {
        // The second group turns the direction of a line around.
        let is_plain = matches!(sign, '\n' | '\t')
            || !(sign.is_control()
                || matches!(sign, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'));
        match is_plain {
            true => shown.push(sign),
            false => shown.extend(sign.escape_unicode()),
        }
    }
    shown
}

async fn forgotten(
    args: &ConversationsArgs,
    asked: &ForgetArgs,
    root: &Path,
    sessions: &Path,
    settings: &Settings,
    safe: &dyn Fn(&str) -> String,
) -> anyhow::Result<()> {
    let key = key_named(&asked.id)?;
    let (endpoint, folder) = args.endpoint.named()?;
    let folder = absolute(folder)?;
    let client = McpClient::connect(endpoint, load_identity(&folder)?).await?;
    eprintln!("Database: {}.", plain(client.database()));
    let mut private = false;
    let reply = if asked.yes {
        let file = StateFile::lock(&folder)?;
        let mut state = state::read(&folder, client.database())?;
        // Its messages are noted, so that no session that repeats them brings them back.
        let found = send::read_sessions(sessions).unwrap_or_default().sessions;
        let is_here = found.iter().any(|one| conversation_key(&one.id) == key);
        if !is_here && !state.conversations.contains_key(&key) {
            eprintln!(
                "{}",
                safe(
                    "Its session file is not here or cannot be read. A session that repeats its \
                     messages can bring them back."
                )
            );
        }
        // Without the files of secrets: one that cannot be read must not stop a removal.
        let folders = Settings {
            private: settings.private.clone(),
            closed: settings.closed.clone(),
            open: settings.open.clone(),
            ..Settings::default()
        };
        let clean = Cleaner::new(root, &folders)?;
        private = send::is_private(&key, &found, &state, &clean);
        send::forget(&client, &key, &found, private, Some((&mut state, &file))).await?
    } else {
        send::forget(&client, &key, &[], false, None).await?
    };
    if private {
        eprintln!(
            "Your settings keep this conversation on this computer, so the database gets no mark \
             of it. It stays out as long as the settings say so, or this record is here."
        );
    } else if asked.yes && reply["forgotten"] != true {
        eprintln!("{}", send::NO_MARK);
    }
    let parts = reply["parts"].as_u64().unwrap_or(0);
    let links = send::links_in(&reply);
    eprintln!(
        "{parts} parts{}. {links} links that you or an agent made end at them{}.",
        if asked.yes {
            " were removed for good"
        } else {
            " are in the database, and nothing was removed. --yes removes them for good"
        },
        if asked.yes {
            " and lead to nothing now"
        } else {
            ""
        },
    );
    println!(
        "{}",
        json!({"conversation": key, "parts": parts, "links": reply["links"],
               "removed": reply["removed"], "forgotten": reply["forgotten"] == true})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::map::testing::put;

    const ID: &str = "11111111-1111-4111-8111-111111111111";

    fn args() -> ConversationsArgs {
        ConversationsArgs {
            task: None,
            endpoint: EndpointArgs {
                mcp_endpoint: None,
                identity_dir: None,
            },
            root: None,
            settings: None,
            dry_run: false,
            show: None,
            again: None,
            recheck: false,
        }
    }

    #[test]
    fn a_conversation_is_named_by_its_session_or_by_its_key() {
        let key = conversation_key(ID);
        assert_eq!(key_named(ID).unwrap(), key);
        assert_eq!(key_named(&key).unwrap(), key);
        for wrong in ["", "11111111", "../planted", &ID.replace('1', "A")] {
            let error = key_named(wrong).unwrap_err().to_string();
            assert!(!error.contains("planted"), "{error}");
        }
    }

    #[test]
    fn forget_stands_alone() {
        let forget = |more: fn(&mut ConversationsArgs)| {
            let mut args = args();
            args.task = Some(Task::Forget(ForgetArgs {
                id: ID.into(),
                yes: true,
            }));
            more(&mut args);
            args.check().is_ok()
        };
        assert!(forget(|_| ()));
        assert!(!forget(|args| args.dry_run = true));
        assert!(!forget(|args| args.show = Some(ID.into())));
        assert!(!forget(|args| args.again = Some(ID.into())));
    }

    #[test]
    fn what_is_shown_moves_no_cursor() {
        let part = Part {
            conversation: String::new(),
            part: "t0001".into(),
            sha256: String::new(),
            body: json!({"speaker": "talk", "started_at": "2026-12-24", "title": "A\u{1b}[2J",
                "project": "demo", "text": "One\n\ttwo\r\u{202e}three é",
                "pulls": [{"repository": "example/demo", "number": 7}]}),
            uuids: Vec::new(),
            folders: Default::default(),
            finds: Default::default(),
            cuts: Default::default(),
            newly_cut: false,
        };
        let shown = as_shown(&part);
        assert!(shown.starts_with("=== t0001 (talk) 2026-12-24\nTitle: A\\u{1b}[2J\n"));
        assert!(shown.contains("Pull request: example/demo 7\n"));
        assert!(
            shown.ends_with("One\n\ttwo\\u{d}\\u{202e}three é\n"),
            "{shown}"
        );
    }

    /// Nothing is read while the settings are in doubt or hold the sessions back.
    #[test]
    fn the_place_of_the_sessions_is_checked_first() {
        let home = tempfile::tempdir().unwrap();
        put(home.path(), ".claude/projects/p/x", "");
        let sessions = home.path().join(".claude/projects");
        let with = |private: &[&str], closed: &[&str]| {
            let list = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
            let settings = Settings {
                private: list(private),
                closed: list(closed),
                ..Settings::default()
            };
            check_place(home.path(), &sessions, &settings)
        };
        with(&[], &[]).unwrap();
        for kept in [with(&[".claude"], &[]), with(&[], &[".claude/projects"])] {
            assert!(kept.unwrap_err().to_string().contains("private or closed"));
        }
        assert!(with(&["Misspelled"], &[]).is_err());
    }

    /// The first line says it: only the shapes are known when no file is named.
    #[test]
    fn a_run_says_which_settings_are_in_force() {
        let absent = in_force(&Source::Absent("/home/ann/x".into()), &Settings::default());
        assert!(absent[0].contains("No folder is private") && absent.len() == 2);
        let settings = Settings {
            private: vec!["planted".into()],
            secrets: vec!["planted".into()],
            ..Settings::default()
        };
        let read = in_force(&Source::Read("/home/ann/x".into()), &settings);
        assert!(read[0].contains("1 private, 0 closed, 1 secrets") && read.len() == 1);
        assert!(!read[0].contains("planted"));
    }

    #[test]
    fn show_leaves_out_what_is_withheld() {
        let home = tempfile::tempdir().unwrap();
        let line = |id: &str, folder: &str| {
            let line = json!({"type": "user", "uuid": id, "cwd": home.path().join(folder),
                "timestamp": "2026-12-24T10:00:00.000Z", "origin": {"kind": "human"},
                "message": {"role": "user", "content": "Hello"}});
            put(
                home.path(),
                &format!(".claude/projects/p/{id}.jsonl"),
                &format!("{line}\n"),
            );
        };
        line(ID, "demo");
        // Its file lost a message that the database holds.
        let short = ID.replace('1', "4");
        line(&short, "demo");
        let identity = tempfile::tempdir().unwrap();
        std::fs::set_permissions(identity.path(), PermissionsExt::from_mode(0o700)).unwrap();
        let mut state = State::new("laptop_kb");
        let known = state.known(&conversation_key(&short));
        known.uuids.insert("lost".into());
        known.parts.insert("t0001".into(), Default::default());
        let file = StateFile::lock(identity.path()).unwrap();
        file.write(&state).unwrap();
        let mut named = args();
        named.endpoint.identity_dir = Some(identity.path().into());
        let other = ID.replace('1', "2");
        line(&other, "Secret");
        std::fs::create_dir_all(home.path().join("Secret")).unwrap();
        let settings = Settings {
            private: vec!["Secret".into()],
            ..Settings::default()
        };
        let sessions = home.path().join(".claude/projects");
        let show = |id: &str| shown(&named, id, home.path(), &sessions, &settings);
        let lost = show(&short).unwrap_err().to_string();
        assert!(lost.contains("no longer holds messages"), "{lost}");
        show(ID).unwrap();
        assert!(
            show(&other)
                .unwrap_err()
                .to_string()
                .contains("nothing of it")
        );
        let none = show(&ID.replace('1', "3")).unwrap_err().to_string();
        assert!(none.contains("no session"), "{none}");
    }
}

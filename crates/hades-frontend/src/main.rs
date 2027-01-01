//! `hades-viewer` — the local front end of HADES.
//!
//! It runs on the user's own machine and is a client of the MCP endpoint. It
//! starts no other program and opens no database connection, and the crate
//! depends on no other HADES crate (g9 step 2). The credential is in the
//! identity folder, stays in this process, and is never an argument.
//!
//! Its modes:
//!   * `hades-viewer serve --mcp-endpoint <url> --identity-dir <dir>` -> serve the page
//!     on loopback, and print the link that opens it.
//!   * `hades-viewer map --mcp-endpoint <url> --identity-dir <dir>` -> bring the map of the
//!     home folder in the user's own database in step with the disk (g13 step 1).
//!   * `hades-viewer conversations --mcp-endpoint <url> --identity-dir <dir>` -> send the
//!     talk of the user's Claude Code sessions, without the secrets that it recognizes
//!     (g16).
//!   * `hades-viewer hook` -> what Claude Code runs on its events, to pair a session
//!     with the front end (g9 step 3).
//!   * `hades-viewer claude-setup` -> print what Claude Code needs, or with `--write`
//!     put the hooks into its settings (g9 step 3).

mod access;
mod calls;
mod channel;
mod claude_setup;
mod contract;
mod conversations;
mod hook;
mod map;
mod mcp_client;
mod packet;
mod pairing;
mod passages;
mod payload;
mod server;
mod settings_edit;
mod shutdown;
mod transport_limits;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};

/// Where `serve` binds with no `--bind`: loopback, on a port that the system
/// picks at each start.
///
/// A browser treats `http://127.0.0.1:<port>` as one place, whoever serves it.
/// On a known port another user's program can serve a page while the viewer is
/// down, and that page, in an open tab or as a service worker, then acts on the
/// viewer as the viewer's own. Nobody can know a port ahead that is picked at the
/// start (g9 step 2, hub choice c-my280hyo).
const DEFAULT_BIND: &str = "127.0.0.1:0";

#[derive(Parser)]
#[command(
    name = "hades-viewer",
    version,
    about = "The local HADES front end: a viewer and a home folder mapper over MCP"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the viewer on this machine, and print the link that opens it.
    Serve(ServeArgs),
    /// Map the home folder into the user's own database over MCP. It sends
    /// names, sizes and times, and no file content. `map choose` names what is
    /// to be read, and `map upload` sends the files of it.
    Map(map::MapArgs),
    /// Send the talk of Claude Code sessions to the user's own database, without the
    /// private paths and the secrets that it recognizes. Taking secrets out is a net
    /// and no promise: only a private folder of the settings file is one.
    Conversations(conversations::ConversationsArgs),
    /// Used by Claude Code. Not for a person to run.
    Hook,
    /// Print the Claude Code settings for the pairing. With --write, put the
    /// hooks into the settings file.
    ClaudeSetup(claude_setup::SetupArgs),
}

/// How this machine reaches the endpoint, the same for each mode. None takes a token
/// or a key.
///
/// The two are global, so that they stand before or after a task of `map` (g13
/// step 2). Clap takes no option that is global and required, so
/// [`named`](Self::named) asks for them.
#[derive(Args)]
struct EndpointArgs {
    /// Address of the MCP endpoint, its path included.
    // Its value is not shown in the help: a credential can be pasted into it.
    #[arg(
        long,
        global = true,
        env = "HADES_MCP_ENDPOINT",
        hide_env_values = true
    )]
    mcp_endpoint: Option<String>,
    /// Folder that holds client.token and endpoint.crt, and client.crt with
    /// client.key when the backend's entry lists a certificate.
    #[arg(
        long,
        global = true,
        env = "HADES_IDENTITY_DIR",
        hide_env_values = true
    )]
    identity_dir: Option<PathBuf>,
}

impl EndpointArgs {
    /// The endpoint's address and the identity folder, or what is missing.
    fn named(&self) -> Result<(&str, &Path)> {
        let endpoint = self
            .mcp_endpoint
            .as_deref()
            .context("the endpoint is not named. Give --mcp-endpoint or set HADES_MCP_ENDPOINT")?;
        let folder = self.identity_dir.as_deref().context(
            "the identity folder is not named. Give --identity-dir or set HADES_IDENTITY_DIR",
        )?;
        Ok((endpoint, folder))
    }
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    endpoint: EndpointArgs,
    /// Address to bind, as IP:PORT. Loopback only.
    ///
    /// With no --bind, the system picks a free port at each start. The link that
    /// the viewer prints holds it.
    ///
    /// --bind 127.0.0.1:<port> sets a fixed port, for a machine only you use. On
    /// a shared machine a fixed port leaves this open: a page that another user's
    /// program served on that port while the viewer was down, in an open tab or
    /// as a service worker, can use the viewer as its own page once it starts.
    #[arg(long, default_value = DEFAULT_BIND)]
    bind: String,
}

/// The targets of the crates that read ignore rules. At debug level they write
/// the text of a rule, which can hold a private name, and `RUST_LOG` can ask for
/// that level (g13 step 1).
fn may_be_logged(target: &str, level: &tracing::Level) -> bool {
    let of = |name: &str| target.split("::").next() == Some(name);
    *level <= tracing::Level::WARN || !(of("ignore") || of("globset"))
}

/// The log, which goes to `writer`: stderr, because stdout holds a command's
/// output.
fn log_to<W>(filter: tracing_subscriber::EnvFilter, writer: W) -> impl tracing::Subscriber
where
    W: for<'a> tracing_subscriber::fmt::MakeWriter<'a> + Send + Sync + 'static,
{
    use tracing_subscriber::layer::SubscriberExt;
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::filter::filter_fn(|meta| {
            may_be_logged(meta.target(), meta.level())
        }))
        .with(tracing_subscriber::fmt::layer().with_writer(writer))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // The hook comes before the log and before any runtime: it writes nothing
    // but a packet, and a prompt waits while it runs (g9 step 3).
    if matches!(cli.command, Command::Hook) {
        hook::main();
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to start the runtime")?
        .block_on(run(cli.command))
}

async fn run(command: Command) -> Result<()> {
    use tracing_subscriber::util::SubscriberInitExt;
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "hades_viewer=info".into());
    log_to(filter, std::io::stderr).init();

    match command {
        Command::Serve(args) => {
            let (endpoint, identity_dir) = args.endpoint.named()?;
            shutdown::install_shutdown_signals()?;
            server::serve(endpoint, identity_dir, &args.bind).await
        }
        // With no signal handler: a run is ended by the signal itself, and the
        // next run sends what is left.
        Command::Map(args) => map::command(args, std::env::var_os("HOME").as_deref()).await,
        Command::Conversations(args) => {
            conversations::command(args, std::env::var_os("HOME").as_deref()).await
        }
        Command::Hook => hook::main(),
        Command::ClaudeSetup(args) => claude_setup::command(args),
    }
}

#[cfg(test)]
mod map_tests {
    use super::Cli;
    use clap::error::ErrorKind;
    use clap::{CommandFactory, Parser};

    fn parse(line: &str) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(line.split(' '))
    }

    #[test]
    fn the_map_flags_work_before_and_after_a_subcommand() {
        Cli::command().debug_assert();
        const FLAGS: &str = "--mcp-endpoint https://e/mcp --identity-dir id --root r --settings s";
        for line in [
            format!("hades-viewer map {FLAGS}"),
            format!("hades-viewer map {FLAGS} --dry-run --allow-large-removal"),
            format!("hades-viewer map {FLAGS} choose a b --pattern *.pdf --pattern *.md"),
            format!("hades-viewer map choose {FLAGS} a --exclude"),
            format!("hades-viewer map choose a {FLAGS}"),
            format!("hades-viewer map choose {FLAGS}"),
            format!("hades-viewer map {FLAGS} --dry-run upload"),
            format!("hades-viewer map upload --dry-run {FLAGS} --allow-large-removal"),
            format!("hades-viewer map ingest {FLAGS} --again"),
            format!("hades-viewer map ingest {FLAGS} --dry-run"),
            format!("hades-viewer map forget --with-links --not-chosen {FLAGS} --dry-run"),
            format!("hades-viewer map {FLAGS} forget --yes"),
        ] {
            let cli = parse(&line).unwrap_or_else(|error| panic!("{line}: {error}"));
            let super::Command::Map(args) = cli.command else {
                panic!("not a map command")
            };
            assert_eq!(args.named(), ["https://e/mcp", "id", "r", "s"], "{line}");
            // Lost on the way, a dry run would be a real one.
            assert_eq!(args.dry_run, line.contains("--dry-run"), "{line}");
        }
    }

    /// One of the two would win without a word, and the wrong one removes for good.
    #[test]
    fn yes_and_a_dry_run_exclude_each_other() {
        for (line, taken) in [
            ("forget --yes --dry-run", false),
            ("--dry-run forget --yes", false),
            ("--allow-large-removal forget", false),
            ("forget --yes", true),
            ("forget --dry-run", true),
        ] {
            let Ok(cli) = parse(&format!("hades-viewer map {line}")) else {
                panic!("{line} is not parsed")
            };
            let super::Command::Map(args) = cli.command else {
                panic!("not a map command")
            };
            assert_eq!(args.check().is_ok(), taken, "{line}");
        }
    }

    #[test]
    fn the_conversations_flags_are_parsed() {
        const FLAGS: &str = "--mcp-endpoint https://e/mcp --identity-dir id --root r --settings s";
        for (line, taken) in [
            (FLAGS.to_string(), true),
            (format!("{FLAGS} --dry-run"), true),
            (format!("--show x {FLAGS}"), true),
            (format!("--again x --dry-run {FLAGS}"), true),
            (format!("forget x {FLAGS} --yes"), true),
            (format!("{FLAGS} forget x"), true),
            ("forget".into(), false),
            ("--yes".into(), false),
            ("--show x --dry-run".into(), false),
            ("--show x --again y".into(), false),
        ] {
            let cli = parse(&format!("hades-viewer conversations {line}"));
            assert_eq!(cli.is_ok(), taken, "{line}");
        }
    }

    #[test]
    fn remove_stands_alone() {
        assert!(parse("hades-viewer map choose a --remove").is_ok());
        for with in ["--exclude", "--pattern *.pdf"] {
            let error = parse(&format!("hades-viewer map choose a --remove {with}")).err();
            assert_eq!(error.map(|e| e.kind()), Some(ErrorKind::ArgumentConflict));
        }
        // Without a path it would list, and drop the option without a word.
        for option in ["--remove", "--exclude", "--pattern *.pdf"] {
            let error = parse(&format!("hades-viewer map choose {option}")).err();
            let kind = error.map(|e| e.kind());
            assert_eq!(kind, Some(ErrorKind::MissingRequiredArgument), "{option}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::net::SocketAddr;

    const TWO: [&str; 4] = ["--mcp-endpoint", "https://e/mcp", "--identity-dir", "id"];

    fn parse(mode: &str, more: &[&str]) -> Result<Command, clap::Error> {
        let args = ["hades-viewer", mode].into_iter().chain(TWO);
        Cli::try_parse_from(args.chain(more.iter().copied())).map(|cli| cli.command)
    }

    fn bind_of(more: &[&str]) -> SocketAddr {
        match parse("serve", more).unwrap() {
            Command::Serve(serve) => serve.bind.parse().unwrap(),
            _ => panic!("not a serve command"),
        }
    }

    /// The two settings are all that `serve` needs, and the others take the same.
    #[test]
    fn serve_and_map_read_the_same_two_settings() {
        for mode in ["serve", "map", "conversations"] {
            let endpoint = match parse(mode, &[]).unwrap() {
                Command::Serve(serve) => serve.endpoint,
                Command::Map(map) => map.endpoint,
                Command::Conversations(args) => args.endpoint,
                _ => panic!("not asked for"),
            };
            assert_eq!(
                endpoint.named().unwrap(),
                ("https://e/mcp", Path::new("id"))
            );
            let mut cli = Cli::command();
            let command = cli.find_subcommand_mut(mode).unwrap();
            for (id, variable) in [
                ("mcp_endpoint", "HADES_MCP_ENDPOINT"),
                ("identity_dir", "HADES_IDENTITY_DIR"),
            ] {
                let arg = command.get_arguments().find(|arg| arg.get_id() == id);
                let arg = arg.unwrap_or_else(|| panic!("{mode} has no {id}"));
                assert_eq!(arg.get_env().unwrap(), variable);
                assert!(arg.is_hide_env_values_set());
            }
        }
    }

    /// Clap does not ask for them, so what is missing is said here.
    #[test]
    fn a_missing_setting_is_named() {
        for (held, missing) in [(0, "HADES_IDENTITY_DIR"), (1, "HADES_MCP_ENDPOINT")] {
            let to = EndpointArgs {
                mcp_endpoint: (held == 0).then(|| "https://e/mcp".into()),
                identity_dir: (held == 1).then(|| "id".into()),
            };
            assert!(to.named().unwrap_err().to_string().contains(missing));
        }
    }

    #[test]
    fn serve_takes_no_secret_and_no_old_flag() {
        for (flag, value) in [
            ("--db", Some("a")),
            ("--hades-bin", Some("hades")),
            ("--limit", Some("5")),
            ("--password", Some("x")),
            ("--password-file", Some("x")),
            ("--reading-socket", Some("x")),
            ("--reading-db", Some("x")),
            ("--token", Some("x")),
            ("--key", Some("x")),
        ] {
            let more: Vec<_> = std::iter::once(flag).chain(value).collect();
            let error = parse("serve", &more).err().map(|error| error.kind());
            assert_eq!(
                error,
                Some(clap::error::ErrorKind::UnknownArgument),
                "{flag}"
            );
        }
        let gone = parse("dump", &[]).err().map(|error| error.kind());
        assert_eq!(gone, Some(clap::error::ErrorKind::InvalidSubcommand));

        for command in Cli::command().get_subcommands() {
            for arg in command.get_arguments() {
                let id = arg.get_id().as_str();
                for word in ["token", "key", "password", "secret"] {
                    assert!(!id.contains(word), "{} takes {id}", command.get_name());
                }
            }
        }
    }

    #[test]
    fn the_hook_command_takes_no_argument() {
        assert!(Cli::try_parse_from(["hades-viewer", "hook"]).is_ok());
        for more in ["x", "--mcp-endpoint"] {
            assert!(Cli::try_parse_from(["hades-viewer", "hook", more]).is_err());
        }
    }

    #[test]
    fn serve_asks_the_system_for_a_loopback_port_unless_told_one() {
        let default = bind_of(&[]);
        assert!(default.ip().is_loopback(), "{default}");
        assert_eq!(default.port(), 0, "a known port can be served by another");

        let fixed = ["--bind", "127.0.0.1:4321"];
        assert_eq!(bind_of(&fixed), "127.0.0.1:4321".parse().unwrap());
    }

    /// The person who fixes the port learns there what that needs and what it
    /// leaves open.
    #[test]
    fn the_bind_help_states_the_condition_for_a_fixed_port() {
        let mut cli = Cli::command();
        let serve = cli.find_subcommand_mut("serve").unwrap();
        let bind = serve
            .get_arguments()
            .find(|arg| arg.get_id() == "bind")
            .unwrap();
        let help = bind.get_long_help().unwrap().to_string();
        for part in [
            "the system picks a free port at each start",
            "The link that the viewer prints holds it",
            "--bind 127.0.0.1:<port>",
            "for a machine only you use",
            "while the viewer was down",
            "in an open tab or as a service worker",
        ] {
            assert!(help.contains(part), "missing {part:?} in: {help}");
        }
    }
}

#[cfg(test)]
mod log_tests {
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Kept(Arc<Mutex<Vec<u8>>>);

    impl Write for Kept {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Whatever `RUST_LOG` asks for, no text of an ignore rule is logged. The
    /// rules are built by the crates themselves, which write records of the `log`
    /// crate, and those come in through its bridge.
    #[test]
    fn the_rule_crates_are_quiet_at_every_filter() {
        use tracing_subscriber::util::SubscriberInitExt;
        for filter in ["trace", "globset=trace,ignore=debug", "globset::glob=trace"] {
            let kept = Kept::default();
            let writer = kept.clone();
            let log = super::log_to(filter.into(), move || writer.clone());
            // Sets the bridge up too, as `init` does.
            let guard = log.set_default();
            let mut rules = ignore::gitignore::GitignoreBuilder::new("/");
            rules.add_line(None, "mark*er/x?[ab]").unwrap();
            rules.build().unwrap();
            tracing::warn!(target: "globset", "a warning");
            drop(guard);
            let text = String::from_utf8(kept.0.lock().unwrap().clone()).unwrap();
            assert!(!text.contains("mark"), "{filter}: {text}");
            assert!(!text.contains("glob set"), "{filter}: {text}");
            assert_eq!(text.contains("a warning"), !filter.contains("::glob"));
        }
    }
}

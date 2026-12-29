//! `hades-viewer` — the local front end of HADES.
//!
//! It runs on the user's own machine and is a client of the MCP endpoint. It
//! starts no other program and opens no database connection, and the crate
//! depends on no other HADES crate (g9 step 2). The credential is in the
//! identity folder, stays in this process, and is never an argument.
//!
//! Two modes:
//!   * `hades-viewer serve --mcp-endpoint <url> --identity-dir <dir>` -> serve the page
//!     on loopback, and print the link that opens it.
//!   * `hades-viewer map --mcp-endpoint <url> --identity-dir <dir>` -> bring the map of the
//!     home folder in the user's own database in step with the disk (g13 step 1).

mod access;
mod calls;
mod contract;
mod map;
mod mcp_client;
mod passages;
mod payload;
mod server;
mod shutdown;
mod transport_limits;

use std::path::PathBuf;

use anyhow::Result;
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
    /// names, sizes and times, and no file content.
    Map(map::MapArgs),
}

/// How this machine reaches the endpoint, the same for `serve` and for `map`.
/// Neither takes a token or a key.
#[derive(Args)]
struct EndpointArgs {
    /// Address of the MCP endpoint, its path included.
    // Its value is not shown in the help: a credential can be pasted into it.
    #[arg(long, env = "HADES_MCP_ENDPOINT", hide_env_values = true)]
    mcp_endpoint: String,
    /// Folder that holds client.token and endpoint.crt, and client.crt with
    /// client.key when the backend's entry lists a certificate.
    #[arg(long, env = "HADES_IDENTITY_DIR", hide_env_values = true)]
    identity_dir: PathBuf,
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

#[tokio::main]
async fn main() -> Result<()> {
    use tracing_subscriber::util::SubscriberInitExt;
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "hades_viewer=info".into());
    log_to(filter, std::io::stderr).init();

    match Cli::parse().command {
        Command::Serve(args) => {
            shutdown::install_shutdown_signals()?;
            let to = args.endpoint;
            server::serve(&to.mcp_endpoint, &to.identity_dir, &args.bind).await
        }
        // With no signal handler: a run is ended by the signal itself, and the
        // next run sends what is left.
        Command::Map(args) => map::command(args, std::env::var_os("HOME").as_deref()).await,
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
            Command::Map(_) => panic!("not a serve command"),
        }
    }

    /// The two settings are all that `serve` needs, and `map` takes the same.
    #[test]
    fn serve_and_map_read_the_same_two_settings() {
        for mode in ["serve", "map"] {
            let endpoint = match parse(mode, &[]).unwrap() {
                Command::Serve(serve) => serve.endpoint,
                Command::Map(map) => map.endpoint,
            };
            assert_eq!(endpoint.mcp_endpoint, "https://e/mcp");
            assert_eq!(endpoint.identity_dir, PathBuf::from("id"));
            let mut cli = Cli::command();
            let command = cli.find_subcommand_mut(mode).unwrap();
            for (id, variable) in [
                ("mcp_endpoint", "HADES_MCP_ENDPOINT"),
                ("identity_dir", "HADES_IDENTITY_DIR"),
            ] {
                let arg = command.get_arguments().find(|arg| arg.get_id() == id);
                let arg = arg.unwrap_or_else(|| panic!("{mode} has no {id}"));
                assert_eq!(arg.get_env().unwrap(), variable);
                assert!(arg.is_hide_env_values_set() && arg.is_required_set());
            }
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

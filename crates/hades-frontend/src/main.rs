//! `hades-viewer` — a local, WebGL graph-visualization frontend for HADES graphs.
//!
//! Graph reads consume the CLI JSON contract. Guided reading uses the shared
//! core contracts over the daemon Unix socket; the daemon owns all mutations.
//!
//! Three modes:
//!   * `hades-viewer dump  --db <db> --graph <g>`  -> print the graph-JSON to stdout
//!     (proves the coupling contract with no frontend involved).
//!   * `hades-viewer serve --db <db> [--bind ...]` -> serve the viewer + graph API.
//!   * `hades-viewer map --mcp-endpoint <url> --identity-dir <dir>` -> bring the map of the
//!     home folder in the user's own database in step with the disk (g13 step 1).

mod access;
mod assemble;
mod backend_process;
mod calls;
mod contract;
mod map;
mod mcp_client;
mod payload;
mod reading;
mod server;
mod transport_limits;

use anyhow::Result;
use assemble::Backend;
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
    about = "WebGL graph viewer for HADES graphs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Assemble a graph snapshot and print it as JSON (no server, no frontend).
    Dump(DumpArgs),
    /// Serve the interactive viewer over loopback.
    Serve(ServeArgs),
    /// Map the home folder into the user's own database over MCP. It sends
    /// names, sizes and times, and no file content.
    Map(map::MapArgs),
}

/// Shared backend-invocation options.
#[derive(Args, Clone)]
struct BackendArgs {
    /// Source database (passed to `hades --db`).
    #[arg(long)]
    db: String,
    /// Path to the `hades` binary (defaults to `hades` on PATH).
    #[arg(long, default_value = "hades")]
    hades_bin: String,
    /// Cap documents per collection; marks the snapshot partial when hit.
    #[arg(long)]
    limit: Option<u32>,
}

impl BackendArgs {
    fn backend(&self) -> Backend {
        Backend {
            bin: self.hades_bin.clone(),
            database: self.db.clone(),
            limit: self.limit,
        }
    }
}

#[derive(Args)]
struct DumpArgs {
    #[command(flatten)]
    backend: BackendArgs,
    /// Named graph to assemble.
    #[arg(long)]
    graph: String,
    /// Pretty-print the JSON.
    #[arg(long)]
    pretty: bool,
}

#[derive(Args)]
struct ServeArgs {
    /// Databases the viewer may serve — repeat `--db` to restrict to a specific
    /// set (first is the default). Omit entirely to serve EVERY database the
    /// hades user can access (ArangoDB ACLs are the gate).
    #[arg(long = "db")]
    databases: Vec<String>,
    /// Path to the `hades` binary (defaults to `hades` on PATH).
    #[arg(long, default_value = "hades")]
    hades_bin: String,
    /// Cap documents per collection; marks the snapshot partial when hit.
    #[arg(long)]
    limit: Option<u32>,
    /// Require HTTP Basic auth with this password (any username). Mandatory when
    /// binding to a non-loopback address, since the viewer reads whole databases.
    #[arg(long)]
    password: Option<String>,
    /// Read authentication password from a local file. Required for LAN reading writes.
    #[arg(long, conflicts_with = "password")]
    password_file: Option<std::path::PathBuf>,
    /// Unix daemon serving the guided-reading database.
    #[arg(long, requires = "reading_db")]
    reading_socket: Option<std::path::PathBuf>,
    /// Explicit database served by the reading daemon.
    #[arg(long, requires = "reading_socket")]
    reading_db: Option<String>,
    /// Address to bind, as IP:PORT (loopback or a private LAN IP only).
    ///
    /// With no --bind, the system picks a free port at each start, and the
    /// viewer prints the address.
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

    let cli = Cli::parse();
    let command = match cli.command {
        // Before the signal handlers, which only end the child processes of the
        // other modes. A map run is ended by the signal itself, and the next run
        // sends what is left.
        Command::Map(args) => return map::command(args, std::env::var_os("HOME").as_deref()).await,
        command => command,
    };
    backend_process::install_shutdown_signals()?;
    let result = async {
        match command {
            Command::Map(_) => unreachable!("it has returned above"),
            Command::Dump(args) => {
                let snapshot = args.backend.backend().assemble(&args.graph).await?;
                let json = if args.pretty {
                    serde_json::to_string_pretty(&snapshot)?
                } else {
                    serde_json::to_string(&snapshot)?
                };
                println!("{json}");
                Ok(())
            }
            Command::Serve(args) => {
                if args.reading_socket.is_some() && args.password.is_some() {
                    anyhow::bail!("guided reading requires --password-file rather than a command-line password");
                }
                let password = load_password(args.password_file, args.password)?;
                server::serve(
                    args.hades_bin,
                    args.limit,
                    args.databases,
                    password,
                    args.reading_socket.zip(args.reading_db),
                    &args.bind,
                    print_ready,
                )
                .await
            }
        }
    }
    .await;
    backend_process::shutdown_and_wait().await;
    result
}

/// The ready line is the command's output, so it goes to stdout, not to the log.
/// A stdout that nobody reads does not stop the viewer: the log on stderr holds
/// the same address.
fn print_ready(line: &str) {
    use std::io::Write;
    if let Err(error) = writeln!(std::io::stdout(), "{line}") {
        tracing::warn!(%error, "could not print the viewer's address on stdout");
    }
}

/// Read a file-backed credential without treating an empty file as authentication.
fn load_password(
    file: Option<std::path::PathBuf>,
    inline: Option<String>,
) -> anyhow::Result<Option<String>> {
    let password = match file {
        Some(path) => Some(
            std::fs::read_to_string(path)?
                .trim_end_matches(['\r', '\n'])
                .to_owned(),
        ),
        None => inline,
    };
    anyhow::ensure!(
        password.as_deref() != Some(""),
        "password must not be empty"
    );
    Ok(password)
}

#[cfg(test)]
mod bind_tests {
    use super::*;
    use clap::CommandFactory;
    use std::net::SocketAddr;

    fn bind_of(args: &[&str]) -> SocketAddr {
        match Cli::try_parse_from(args).unwrap().command {
            Command::Serve(serve) => serve.bind.parse().unwrap(),
            Command::Dump(_) | Command::Map(_) => panic!("not a serve command"),
        }
    }

    #[test]
    fn serve_asks_the_system_for_a_loopback_port_unless_told_one() {
        let default = bind_of(&["hades-viewer", "serve"]);
        assert!(default.ip().is_loopback(), "{default}");
        assert_eq!(default.port(), 0, "a known port can be served by another");

        let fixed = ["hades-viewer", "serve", "--bind", "127.0.0.1:4321"];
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
            "prints the address",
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
mod password_tests {
    use super::load_password;

    #[test]
    fn empty_credentials_fail_without_requiring_reading_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("password");
        for value in ["", "\n", "\r\n"] {
            std::fs::write(&path, value).unwrap();
            assert!(load_password(Some(path.clone()), None).is_err());
        }
        assert!(load_password(None, Some(String::new())).is_err());
        assert_eq!(load_password(None, None).unwrap(), None);
        std::fs::write(&path, " fixture password \r\n").unwrap();
        assert_eq!(
            load_password(Some(path), None).unwrap().as_deref(),
            Some(" fixture password ")
        );
        assert_eq!(
            load_password(None, Some("nonempty".into()))
                .unwrap()
                .as_deref(),
            Some("nonempty")
        );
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

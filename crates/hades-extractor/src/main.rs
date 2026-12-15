//! `hades-extractor`: the extraction gRPC service on a Unix socket.
//!
//! Ported from `serve()` in `services/extraction/server.py`: validate the
//! configuration, bind the socket group-connectable, serve until SIGTERM or
//! SIGINT, then stop admission, drain admitted work, unload the models and
//! remove the socket. A second signal during the drain exits at once (143 for
//! SIGTERM, 130 for SIGINT) after removing the socket.

use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal};
use std::os::fd::{AsFd, AsRawFd};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use hades_extractor::config::Config;
use hades_extractor::docling_converter::DoclingConverter;
use hades_extractor::service::{ExtractorService, grpc_server};
use hades_extractor::socket::{bind_socket, remove_socket};
use tokio::signal::unix::{Signal, SignalKind, signal};
use tracing_subscriber::fmt::writer::BoxMakeWriter;

/// A configuration error: distinct from a runtime failure (1) because
/// restarting the service cannot fix it.
const EXIT_CONFIG: u8 = 2;

/// Point fd 2 at `/dev/null` and return a duplicate of the original stderr,
/// which the log writes to instead.
///
/// docling.rs (and ONNX Runtime) write warnings straight to stderr with
/// `eprintln!`, outside tracing, and some quote the document: an xlsx sheet's
/// name, an epub part, the encoding a file was guessed to be in. Under
/// systemd stderr is the journal, which must not hold document content, and
/// none of those call sites can be switched off. So the process's fd 2 goes
/// to `/dev/null`, and only the service's own tracing output, through the
/// duplicate, reaches the original stderr.
///
/// Returns the log file, if the duplicate could be made, and the error that
/// left library output undiverted, if any.
fn divert_stderr() -> (Option<File>, Option<io::Error>) {
    // `try_clone_to_owned` is `F_DUPFD_CLOEXEC`: a duplicate no child inherits.
    let log = match io::stderr().as_fd().try_clone_to_owned() {
        Ok(fd) => File::from(fd),
        Err(e) => return (None, Some(e)),
    };
    let diverted = OpenOptions::new()
        .write(true)
        .open("/dev/null")
        .and_then(|null| {
            // SAFETY: `dup2` only changes which open file descriptor 2 names;
            // no Rust value owns fd 2 (std's `Stderr` refers to it by number),
            // and `null` stays owned by its `File`, which closes its own fd.
            if unsafe { libc::dup2(null.as_raw_fd(), libc::STDERR_FILENO) } == -1 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    (Some(log), diverted.err())
}

fn init_tracing(log: Option<File>) {
    // Colour codes only on a terminal: under systemd stderr is the journal,
    // where they arrive as literal escape sequences.
    let (writer, ansi) = match log {
        Some(file) => {
            let ansi = file.is_terminal();
            (BoxMakeWriter::new(Arc::new(file)), ansi)
        }
        None => (BoxMakeWriter::new(io::stderr), io::stderr().is_terminal()),
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(writer)
        .with_ansi(ansi)
        .init();
}

/// Send panics to the log instead of the default hook's raw stderr print.
///
/// The payload is left out on purpose. A panic inside lopdf or docling.rs can
/// format the bytes it choked on, so its message may quote document text, and
/// the service must not write a document's content (or the path it came
/// from) to the journal. The source location is enough to find the bug; the
/// request that hit it already fails as INTERNAL.
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_default();
        let thread = std::thread::current()
            .name()
            .unwrap_or("<unnamed>")
            .to_string();
        tracing::error!(%location, %thread, "panic (payload withheld)");
    }));
}

fn main() -> ExitCode {
    let (log, undiverted) = divert_stderr();
    init_tracing(log);
    install_panic_hook();
    if let Some(e) = undiverted {
        tracing::warn!("library stderr output is not diverted from the log: {e}");
    }

    let config = match Config::from_lookup(|k| std::env::var(k).ok()) {
        Ok(config) => config,
        Err(e) => {
            tracing::error!("hades-extractor: {e}");
            return ExitCode::from(EXIT_CONFIG);
        }
    };

    // docling.rs reads its model directory from this variable each time it
    // resolves a model, and has no programmatic setter (R3). `Config` read
    // the same variable, so this normally rewrites the value it already has;
    // it is set explicitly so the converters use exactly the directory
    // `Config` validated, whatever the source of that value becomes.
    //
    // SAFETY: `set_var` is unsound only when another thread reads or writes
    // the environment at the same time. No other thread exists yet: the
    // tracing subscriber spawns none, and the tokio runtime is built below,
    // after this call, which is why `main` builds it by hand instead of using
    // `#[tokio::main]`.
    unsafe { std::env::set_var("DOCLING_RS_MODELS_DIR", &config.models_dir) };

    // ONNX Runtime's CPU memory arena off, whatever the environment says.
    // The arena keeps a slab for every tensor shape a session has seen and
    // never returns it, and a PDF's pages all differ, so a long-lived worker
    // ratchets up with every document it serves. On VM 180 one worker held
    // 13.4 GiB after one pass over the s8 corpus and 15.1 GiB after two,
    // above the 12 GiB budget and the unit's MemoryMax=16G, although no single
    // file peaked above 6.9 GiB on a fresh process. Unloading the pipeline
    // gave the memory back (1.3 GiB), so it was held by the sessions, not
    // leaked; malloc_trim alone and swapping the Rust allocator (mimalloc,
    // jemalloc) left it in place. With the arena off the same two passes
    // peaked at 3.8 GiB. docling.rs reads this flag (`docling_onnx`'s
    // `memory_opts`) as each session is built, so it must be set before the
    // first conversion; its own `serve` turns it on by default for the same
    // reason. Measured in docs/evidence/rust-extractor-acceptance-2026-12-14.json.
    //
    // SAFETY: as above; still no other thread.
    unsafe { std::env::set_var("DOCLING_RS_NO_ARENA", "1") };

    // Defense in depth for the socket, which `bind_socket` already creates
    // unreachable and moves into place at 0770: nothing this process creates
    // is world-accessible, with or without systemd's `UMask=0007`. Set here,
    // before any thread exists, because the umask is process-wide.
    //
    // SAFETY: `umask` cannot fail and touches no memory.
    unsafe { libc::umask(0o007) };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            tracing::error!("failed to start the async runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(serve(config)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!("hades-extractor: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// A shutdown signal.
#[derive(Debug, Clone, Copy)]
enum Shutdown {
    Term,
    Int,
}

impl Shutdown {
    fn name(self) -> &'static str {
        match self {
            Shutdown::Term => "SIGTERM",
            Shutdown::Int => "SIGINT",
        }
    }

    /// The shell's convention for a process ended by the signal: 128 + n.
    fn exit_code(self) -> i32 {
        128 + match self {
            Shutdown::Term => libc::SIGTERM,
            Shutdown::Int => libc::SIGINT,
        }
    }
}

async fn next_signal(term: &mut Signal, int: &mut Signal) -> Shutdown {
    tokio::select! {
        _ = term.recv() => Shutdown::Term,
        _ = int.recv() => Shutdown::Int,
    }
}

async fn serve(config: Config) -> anyhow::Result<()> {
    // Handlers first, so a signal during startup is not the default
    // terminate that would leave the socket behind.
    let mut term = signal(SignalKind::terminate()).context("installing the SIGTERM handler")?;
    let mut int = signal(SignalKind::interrupt()).context("installing the SIGINT handler")?;

    let workers: Vec<DoclingConverter> = (0..config.workers)
        .map(|_| DoclingConverter::new(&config))
        .collect();
    let socket_path = config.socket.clone();
    tracing::info!(
        socket = %socket_path.display(),
        workers = config.workers,
        ocr = config.ocr,
        picture_ocr = config.picture_ocr,
        formula_enrichment = config.formula_enrichment,
        idle_timeout_secs = config.idle_timeout.map(|t| t.as_secs()),
        "starting extraction service"
    );
    let service = Arc::new(
        ExtractorService::new(config, workers).context("creating the extraction service")?,
    );

    let listener = bind_socket(&socket_path)?;
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        if let Err(e) = &next {
            // tonic skips a failed accept and asks again; pause so a
            // persistent error (EMFILE) does not spin a core.
            tracing::warn!("accept failed: {e}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Some((next, listener))
    });

    let idle = tokio::spawn(service.clone().idle_monitor());

    // The handlers stay installed for the whole run, so the signals are
    // watched by one task: the first closes admission and starts the drain,
    // a second ends a drain that is taking too long.
    let (first_tx, first_rx) = tokio::sync::oneshot::channel::<()>();
    {
        let service = service.clone();
        let socket = socket_path.clone();
        tokio::spawn(async move {
            let first = next_signal(&mut term, &mut int).await;
            tracing::info!(
                signal = first.name(),
                "shutdown signal received; refusing new requests"
            );
            service.stop_admission();
            let _ = first_tx.send(());

            let second = next_signal(&mut term, &mut int).await;
            tracing::error!(
                signal = second.name(),
                in_flight = service.in_flight(),
                "second shutdown signal during drain; exiting without waiting for admitted work"
            );
            if let Err(e) = remove_socket(&socket) {
                tracing::warn!(socket = %socket.display(), "failed to remove socket: {e}");
            }
            // `_exit`, not `process::exit`: conversions may still be running
            // inside ONNX Runtime on blocking threads, and running C++ static
            // destructors under them can crash the exit itself. The log is
            // written unbuffered, so nothing is lost.
            //
            // SAFETY: `_exit` ends the process at once and returns to nothing.
            unsafe { libc::_exit(second.exit_code()) }
        });
    }
    let shutdown = async move {
        // An error means the signal task is gone; shut down rather than
        // serve on without a way to stop.
        let _ = first_rx.await;
    };

    tracing::info!("extraction service ready");
    // Returns once the signal has fired and every connection has closed;
    // requests already admitted run to completion meanwhile.
    let served = tonic::transport::Server::builder()
        .add_service(grpc_server(service.clone()))
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await;

    // Drain and clean up on every exit, including a server error.
    service.drain_and_unload().await;
    if idle.await.is_err() {
        tracing::error!("idle monitor failed");
    }
    if let Err(e) = remove_socket(&socket_path) {
        tracing::warn!(socket = %socket_path.display(), "failed to remove socket: {e}");
    }
    served.context("serving the extraction service")?;
    tracing::info!("extraction service stopped");
    Ok(())
}

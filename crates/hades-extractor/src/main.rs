//! `hades-extractor`: the extraction gRPC service on a Unix socket.
//!
//! Ported from `serve()` in `services/extraction/server.py`: validate the
//! configuration, bind the socket group-connectable, serve until SIGTERM or
//! SIGINT, then stop admission, drain admitted work, unload the models and
//! remove the socket.

use std::io::IsTerminal;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use hades_extractor::config::Config;
use hades_extractor::docling_converter::DoclingConverter;
use hades_extractor::service::{ExtractorService, grpc_server};
use hades_extractor::socket::{bind_socket, remove_socket};
use tokio::signal::unix::{SignalKind, signal};

/// A configuration error: distinct from a runtime failure (1) because
/// restarting the service cannot fix it.
const EXIT_CONFIG: u8 = 2;

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        // Colour codes only on a terminal: under systemd stderr is the
        // journal, where they arrive as literal escape sequences.
        .with_ansi(std::io::stderr().is_terminal())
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
    init_tracing();
    install_panic_hook();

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

/// Resolves with the name of the first shutdown signal.
async fn shutdown_signal(
    mut term: tokio::signal::unix::Signal,
    mut int: tokio::signal::unix::Signal,
) -> &'static str {
    tokio::select! {
        _ = term.recv() => "SIGTERM",
        _ = int.recv() => "SIGINT",
    }
}

async fn serve(config: Config) -> anyhow::Result<()> {
    // Handlers first, so a signal during startup is not the default
    // terminate that would leave the socket behind.
    let term = signal(SignalKind::terminate()).context("installing the SIGTERM handler")?;
    let int = signal(SignalKind::interrupt()).context("installing the SIGINT handler")?;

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
    let admission = service.clone();
    let shutdown = async move {
        let name = shutdown_signal(term, int).await;
        tracing::info!(
            signal = name,
            "shutdown signal received; refusing new requests"
        );
        admission.stop_admission();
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

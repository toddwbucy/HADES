//! The signals that end `hades-viewer serve`.

use std::sync::LazyLock;
use tokio::sync::watch;

static SHUTDOWN: LazyLock<watch::Sender<bool>> = LazyLock::new(|| watch::channel(false).0);

/// From here on SIGINT and SIGTERM do not end the process by themselves. They
/// end what waits on [`shutdown_requested`].
pub fn install_shutdown_signals() -> std::io::Result<()> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::spawn(async move {
        tokio::select! { _ = interrupt.recv() => {}, _ = terminate.recv() => {} }
        tracing::debug!("viewer shutdown requested");
        SHUTDOWN.send_replace(true);
    });
    Ok(())
}

/// Whether a signal has asked the program to end.
pub fn is_requested() -> bool {
    *SHUTDOWN.borrow()
}

pub async fn shutdown_requested() {
    let mut receiver = SHUTDOWN.subscribe();
    let _ = receiver.wait_for(|requested| *requested).await;
}

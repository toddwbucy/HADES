//! Process-wide admission for detached ingestion. Database rows are history,
//! not an atomic lock: all endpoints in this process must share this registry.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use tokio_util::sync::CancellationToken;

pub(crate) mod process;
pub(crate) mod records;

pub(crate) const COLLECTION: &str = "hades_ingest_jobs";

/// Process-local admission set by foreground tree routing or a sealed child handoff.
/// Ordinary YAML cannot select admission; presence does not identify a child worker.
#[derive(Debug, Clone)]
pub enum Binding {
    Legacy,
    Profiled(Box<crate::embedding_profile::store::ProfilePin>),
}

impl Binding {
    /// Recheck the original admission before another phase or no-op result.
    pub async fn check(&self, pool: &crate::db::ArangoPool) -> anyhow::Result<()> {
        match self {
            Self::Legacy => {
                crate::embedding_profile::admission::require_legacy(pool, "legacy ingestion")
                    .await?
            }
            Self::Profiled(pin) => pin.check(
                &crate::embedding_profile::store::ProfileStore::new(pool.clone())?
                    .load()
                    .await?,
            )?,
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

static INSTANCE: LazyLock<String> = LazyLock::new(|| format!("{:032x}", rand::random::<u128>()));
pub(crate) fn instance() -> &'static str {
    &INSTANCE
}
pub(crate) fn owns(database: &str, job: &str) -> bool {
    ADMISSION.entries.lock().is_ok_and(|entries| {
        entries.values().any(|entry| {
            entry
                .identity
                .as_ref()
                .is_some_and(|(db, id)| db == database && id == job)
        })
    })
}

/// Reservations this process holds, finishing ones included. Admission sizes its
/// query for unfinished records from this, so owned rows cannot fill the result and
/// hide an unowned one. A poisoned registry reads as 0; `reserve` refuses first.
pub(crate) fn owned_count() -> usize {
    ADMISSION.entries.lock().map_or(0, |entries| entries.len())
}

const MAX_CONCURRENT: usize = 2;
static ADMISSION: LazyLock<Arc<Admission>> =
    LazyLock::new(|| Arc::new(Admission::new(MAX_CONCURRENT)));

/// Why a job is not admitted.
#[derive(Debug, thiserror::Error)]
pub(crate) enum NotAdmitted {
    #[error("ingest admission unavailable")]
    Unavailable,
    #[error("ingest service is shutting down")]
    Closing,
    #[error("an ingest already owns this tree or an overlapping tree")]
    Overlap,
    #[error("{0} ingest jobs are already admitted across this service; wait for one to finish")]
    Full(usize),
}

struct Admission {
    limit: usize,
    // Keyed by reservation, not by path: a finishing owner and the next job over
    // the same tree hold entries at once.
    entries: Mutex<HashMap<u64, Entry>>,
    next: AtomicU64,
    shutdown: CancellationToken,
}

struct Entry {
    path: PathBuf,
    identity: Option<(String, String)>,
    /// The child is reaped and only its outcome is still being written. Its tree and
    /// its concurrency slot are free, because a client that reads the terminal record
    /// may start the next job at once (CI run 42886974807, #225). Drain and `owns`
    /// still see the entry until the write returns.
    finishing: bool,
}

impl Admission {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            entries: Mutex::new(HashMap::new()),
            next: AtomicU64::new(0),
            shutdown: CancellationToken::new(),
        }
    }

    fn reserve(self: &Arc<Self>, canonical_path: &Path) -> Result<Reservation, NotAdmitted> {
        let mut entries = self.entries.lock().map_err(|_| NotAdmitted::Unavailable)?;
        if self.shutdown.is_cancelled() {
            return Err(NotAdmitted::Closing);
        }
        let active: Vec<_> = entries.values().filter(|entry| !entry.finishing).collect();
        // Ancestors and descendants also overlap. Database selection does not
        // make concurrent analyzers over the same source tree independent.
        if active.iter().any(|entry| {
            entry.path.starts_with(canonical_path) || canonical_path.starts_with(&entry.path)
        }) {
            return Err(NotAdmitted::Overlap);
        }
        if active.len() >= self.limit {
            return Err(NotAdmitted::Full(self.limit));
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        entries.insert(
            id,
            Entry {
                path: canonical_path.to_owned(),
                identity: None,
                finishing: false,
            },
        );
        Ok(Reservation {
            admission: Arc::clone(self),
            id,
        })
    }

    fn close(&self) {
        // Serialize cancellation with admission. Even on poison, cancellation
        // reaches existing owners and the registry continues failing closed.
        let _guard = self.entries.lock();
        self.shutdown.cancel();
    }

    async fn drain(&self) -> anyhow::Result<()> {
        loop {
            if self
                .entries
                .lock()
                .map_err(|_| anyhow::anyhow!("ingest registry poisoned during shutdown"))?
                .is_empty()
            {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
}

/// Hold from before the first job-record await until child cleanup completes.
/// This type is intentionally neither Clone nor keyed by caller-supplied IDs.
pub(crate) struct Reservation {
    admission: Arc<Admission>,
    id: u64,
}

impl Reservation {
    pub(crate) fn identify(&self, database: &str, job: &str) -> Result<(), String> {
        let mut entries = self
            .admission
            .entries
            .lock()
            .map_err(|_| "ingest admission unavailable")?;
        let entry = entries
            .get_mut(&self.id)
            .ok_or("ingest reservation missing")?;
        entry.identity = Some((database.to_owned(), job.to_owned()));
        Ok(())
    }

    /// Free the tree once the child is reaped, before its outcome is written. The
    /// reservation still holds drain and the job's identity until it is dropped.
    pub(crate) fn release_tree(&self) {
        // A poisoned registry stays closed; there is nothing safe to mark.
        if let Ok(mut entries) = self.admission.entries.lock()
            && let Some(entry) = entries.get_mut(&self.id)
        {
            entry.finishing = true;
        }
    }

    pub(crate) fn shutdown(&self) -> CancellationToken {
        self.admission.shutdown.clone()
    }
}

/// Stop new reservations and request cleanup of every owned ingestion process.
pub fn begin_shutdown() {
    ADMISSION.close();
}

/// Wait for the daemon's shutdown signal without creating another OS handler.
pub async fn shutdown_requested() {
    ADMISSION.shutdown.cancelled().await;
}

/// Keep the runtime alive through child cleanup and completion persistence.
pub async fn shutdown_and_wait() -> anyhow::Result<()> {
    begin_shutdown();
    ADMISSION.drain().await
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // A poisoned registry stays unavailable; do not reopen admission after
        // an invariant failure by recovering a potentially inconsistent set.
        if let Ok(mut entries) = self.admission.entries.lock() {
            entries.remove(&self.id);
        }
    }
}

pub(crate) fn reserve(canonical_path: &Path) -> Result<Reservation, NotAdmitted> {
    ADMISSION.reserve(canonical_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn concurrent_admission_is_atomic_and_reusable() {
        let admission = Arc::new(Admission::new(2));
        let barrier = Arc::new(Barrier::new(24));
        let reservations = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..24)
                .map(|index| {
                    let admission = Arc::clone(&admission);
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        // Reservations survive until all racing calls finish.
                        admission.reserve(Path::new(&format!("/fixture/tree-{index}")))
                    })
                })
                .collect();
            handles
                .into_iter()
                .filter_map(|handle| handle.join().unwrap().ok())
                .collect::<Vec<_>>()
        });
        assert_eq!(reservations.len(), 2);
        assert!(
            admission
                .reserve(Path::new("/different-database/tree"))
                .is_err()
        );
        drop(reservations);
        assert!(admission.reserve(Path::new("/fixture/new-tree")).is_ok());
    }

    #[test]
    fn overlapping_trees_conflict_without_prefix_false_positives() {
        let admission = Arc::new(Admission::new(4));
        let owned = admission.reserve(Path::new("/fixture/tree")).unwrap();
        for path in ["/fixture/tree", "/fixture", "/fixture/tree/subdir"] {
            assert!(admission.reserve(Path::new(path)).is_err(), "{path}");
        }
        let sibling = admission.reserve(Path::new("/fixture/tree-two")).unwrap();
        drop(owned);
        assert!(admission.reserve(Path::new("/fixture/tree/subdir")).is_ok());
        drop(sibling);
    }

    #[tokio::test]
    async fn a_finishing_owner_frees_its_tree_and_slot_but_holds_drain() {
        let admission = Arc::new(Admission::new(1));
        let finishing = admission.reserve(Path::new("/fixture/tree")).unwrap();
        finishing.release_tree();
        let next = admission.reserve(Path::new("/fixture/tree")).unwrap();
        assert!(admission.reserve(Path::new("/fixture/tree")).is_err());
        drop(next);
        admission.close();
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(30), admission.drain())
                .await
                .is_err()
        );
        drop(finishing);
        tokio::time::timeout(std::time::Duration::from_secs(1), admission.drain())
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn cancellation_before_spawn_releases_reservation() {
        let admission = Arc::new(Admission::new(1));
        let (ready, started) = tokio::sync::oneshot::channel();
        let owner = Arc::clone(&admission);
        let task = tokio::spawn(async move {
            let _reservation = owner.reserve(Path::new("/fixture/tree")).unwrap();
            ready.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        started.await.unwrap();
        assert!(admission.reserve(Path::new("/fixture/tree")).is_err());
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(admission.reserve(Path::new("/fixture/tree")).is_ok());
    }

    #[test]
    fn poisoned_admission_fails_closed() {
        let admission = Arc::new(Admission::new(2));
        let broken = Arc::clone(&admission);
        let _ = std::thread::spawn(move || {
            let _lock = broken.entries.lock().unwrap();
            panic!("private fixture invariant failure");
        })
        .join();
        assert!(admission.reserve(Path::new("/fixture/tree")).is_err());
    }

    #[tokio::test]
    async fn shutdown_refuses_admission_and_waits_for_existing_owner() {
        let admission = Arc::new(Admission::new(2));
        let owned = admission.reserve(Path::new("/fixture/tree")).unwrap();
        let shutdown = owned.shutdown();
        admission.close();
        assert!(shutdown.is_cancelled());
        assert!(admission.reserve(Path::new("/fixture/other")).is_err());
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(30), admission.drain())
                .await
                .is_err()
        );
        drop(owned);
        tokio::time::timeout(std::time::Duration::from_secs(1), admission.drain())
            .await
            .unwrap()
            .unwrap();
    }
}

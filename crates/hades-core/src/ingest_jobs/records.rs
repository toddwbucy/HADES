//! Persisted phases and detached ownership of ingestion startup/completion.
use super::{COLLECTION, NotAdmitted, Reservation, process::Process};
use crate::config::HadesConfig;
use crate::db::{ArangoPool, crud, query};
use crate::dispatch::HandlerError;
use crate::home::HomeRead;
use crate::home::files::UserFiles;
use crate::home::reading::{self, Which};
use futures::FutureExt;
use serde_json::{Value, json};
use std::os::unix::process::ExitStatusExt;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

fn service(error: impl std::fmt::Display) -> HandlerError {
    HandlerError::ServiceError(error.to_string())
}

pub(crate) async fn start(
    pool: &ArangoPool,
    config: &HadesConfig,
    path: &str,
    force: bool,
    allow_degraded_enrichment: bool,
) -> Result<Value, HandlerError> {
    let exe = std::env::current_exe().map_err(service)?;
    start_with(
        pool,
        config,
        path,
        force,
        allow_degraded_enrichment,
        tokio::process::Command::new(exe),
    )
    .await
}

async fn start_with(
    pool: &ArangoPool,
    config: &HadesConfig,
    path: &str,
    force: bool,
    allow_degraded_enrichment: bool,
    mut command: tokio::process::Command,
) -> Result<Value, HandlerError> {
    let bounded_pool = ArangoPool::new(
        pool.reader()
            .clone()
            .with_response_limit(64 * 1024)
            .map_err(service)?,
        pool.writer()
            .clone()
            .with_response_limit(64 * 1024)
            .map_err(service)?,
    );
    let pool = &bounded_pool;
    let database = config.effective_database().map_err(service)?.to_owned();
    if database != pool.database() {
        return Err(service(
            "ingestion configuration and selected database differ",
        ));
    }
    let resolved = std::fs::canonicalize(path).map_err(|e| HandlerError::InvalidParameter {
        name: "path".into(),
        reason: e.to_string(),
    })?;
    if resolved.to_str().is_none() {
        return Err(HandlerError::InvalidParameter {
            name: "path".into(),
            reason: "canonical ingestion path must be valid UTF-8".into(),
        });
    }
    // Reject before reserving, creating records or spawning: a file child cannot
    // apply the semantic override, so persisting true would be misleading (#185).
    if allow_degraded_enrichment && !resolved.is_dir() {
        return Err(HandlerError::InvalidParameter {
            name: "allow_degraded_enrichment".into(),
            reason: "applies to a directory ingest; pass the directory instead".into(),
        });
    }
    let provenance = crate::source_git::Batch::default();
    let source_git = provenance.resolve(&resolved).await.map_err(service)?;
    let binding = if crate::embedding_profile::admission::is_managed(pool)
        .await
        .map_err(service)?
    {
        if allow_degraded_enrichment {
            return Err(service(
                "model-bound document jobs do not support degraded code enrichment",
            ));
        }
        if resolved.is_file()
            && crate::ingest_routing::route_for(&resolved) != crate::ingest_routing::Route::Document
        {
            return Err(service(
                "model-bound jobs require document files or directories; named code files are disabled_by_profile",
            ));
        }
        if !(1..=4).contains(&config.batch_processing.concurrency) {
            return Err(service(
                "model-bound document jobs require concurrency 1..=4",
            ));
        }
        // Match the worker's traversal (including ignore files and shebangs)
        // before contacting the provider or creating history for an impossible job.
        let tree_pin = if resolved.is_dir() {
            let root = resolved.clone();
            // Walking and shebang probes perform blocking filesystem I/O. Keep
            // large trees off the runtime shared by daemon and MCP requests.
            let found = tokio::task::spawn_blocking(move || {
                crate::ingest_routing::discovery::discover_by_route(&root, &Default::default())
            })
            .await
            .map_err(service)?
            .map_err(service)?;
            let admission = crate::embedding_profile::admission::document_tree_admission(
                pool,
                !found.code.is_empty(),
            )
            .await
            .map_err(|error| service(format!("background ingestion unavailable for this model-bound or initializing workspace: {error}")))?;
            Some(admission.pin.ok_or_else(|| {
                service("workspace profile disappeared during background admission")
            })?)
        } else {
            None
        };
        let routes = config.registered_providers.as_ref().ok_or_else(|| service("model-bound or initializing workspace requires registered_providers for background ingestion"))?;
        let catalog = routes.catalog().map_err(service)?;
        let documents = match tree_pin {
            Some(pin) => crate::pipeline::profiled_documents::ProfiledDocuments::connect_pinned(pool.clone(), &catalog, &pin).await,
            None => crate::pipeline::profiled_documents::ProfiledDocuments::connect(pool.clone(), &catalog).await,
        }.map_err(|error| service(format!("background ingestion unavailable for this model-bound or initializing workspace: {error}")))?;
        super::Binding::Profiled(Box::new(documents.job_pin().map_err(service)?))
    } else {
        super::Binding::Legacy
    };
    let profile_pin = match &binding {
        super::Binding::Profiled(pin) => Some(pin.clone()),
        super::Binding::Legacy => None,
    };
    let reservation = super::reserve(&resolved).map_err(service)?;
    if profile_pin.is_some() {
        prepare_profiled_history(pool).await?;
    } else if let Err(error) = crud::create_collection(pool, COLLECTION, Some(2)).await
        && error.kind() != crate::db::ArangoErrorKind::Conflict
    {
        return Err(service(format!("cannot prepare ingest records: {error}")));
    }

    // Database history is not a lock. Unowned unfinished rows require explicit
    // reconciliation; a numeric PID's existence cannot establish ownership.
    // Owned unfinished rows number at most the registry's entries, so one row more
    // cannot all be owned when an unowned row exists. Finishing entries sit outside
    // MAX_CONCURRENT, but each lives only through persist's bounded retries, so the
    // count stays small without a cap (#225).
    let limit = super::owned_count() + 1;
    let rows = query::query_fold(pool,
        "FOR j IN hades_ingest_jobs FILTER j.status IN ['starting','running'] LIMIT @limit RETURN {key:j._key, current_owner:j.owner_instance == @owner}",
        json!({"owner":super::instance(),"limit":limit}),
        query::FoldLimits { batch_size:limit as u32, response_bytes:64*1024, max_rows:limit as u64, server_memory_bytes:8*1024*1024 },
        Vec::new(), |rows, row| { rows.push(row); Ok(()) }, ()
    ).await.map_err(|e| service(format!("cannot verify ingest admission: {e}")))?;
    if rows.iter().any(|row| {
        row["current_owner"] != true
            || !row["key"]
                .as_str()
                .is_some_and(|key| super::owns(&database, key))
    }) {
        return Err(service(
            "unfinished ingest records are not owned by this service; review and reconcile them before retrying",
        ));
    }

    let job = format!("{:032x}", rand::random::<u128>());
    let mut child_config = config.clone();
    child_config.ingest_binding = Some(binding);
    // One checkpoint per job, in a folder the service may write: the CLI's
    // relative default resolved against the daemon's `/` (s19).
    let state_file = job_state_dir(config)?.join(format!("ingest-{job}.json"));
    child_config.batch_processing.state_file = Some(state_file.clone());
    let snapshot = crate::config::snapshot::Snapshot::with_provenance(
        &child_config,
        provenance.snapshot().await.map_err(service)?,
    )
    .map_err(service)?;
    let fd = snapshot.inherit(&mut command);
    command.arg("--resolved-config-fd").arg(fd.to_string());
    match &config.gpu.cuda_visible_devices {
        Some(mask) => {
            command.env("CUDA_VISIBLE_DEVICES", mask);
        }
        None => {
            command.env_remove("CUDA_VISIBLE_DEVICES");
        }
    }
    reservation.identify(&database, &job).map_err(service)?;
    let row = json!({"_key":job,"status":"starting","owner_instance":super::instance(),
        "database":database,"path":resolved,"source_git":source_git,"profile_pin":profile_pin,"force":force,"allow_degraded_enrichment":allow_degraded_enrichment,"started_at":chrono::Utc::now().to_rfc3339(),
        "output_storage":"bounded_job_record","log_path":null,"stderr_path":null});
    command.arg("ingest").arg(&resolved);
    if force {
        command.arg("--force");
    }
    if allow_degraded_enrichment {
        command.arg("--allow-degraded-enrichment");
    }
    let pool = pool.clone();
    let (reply, receive) = oneshot::channel();
    // Ownership transfers before the first job insertion await. A cancelled
    // caller cannot strand a starting row without its cleanup task.
    tokio::spawn(own_start(
        pool,
        row,
        command,
        reservation,
        Leftovers::Checkpoint(state_file),
        reply,
    ));
    receive
        .await
        .map_err(|_| service("ingest startup owner stopped"))?
}

/// Start the child that reads one user's chosen files (g13 step 3).
///
/// The row names no path and no file but by key: a job row stays when a file is made
/// private later.
pub(crate) async fn start_home(
    pool: &ArangoPool,
    config: &HadesConfig,
    files: UserFiles,
    which: Which,
) -> Result<Value, HandlerError> {
    let exe = std::env::current_exe().map_err(service)?;
    start_home_with(
        pool,
        config,
        files,
        which,
        tokio::process::Command::new(exe),
    )
    .await
}

async fn start_home_with(
    pool: &ArangoPool,
    config: &HadesConfig,
    files: UserFiles,
    which: Which,
    mut command: tokio::process::Command,
) -> Result<Value, HandlerError> {
    let database = config.effective_database().map_err(service)?.to_owned();
    if database != pool.database() {
        return Err(service(
            "ingestion configuration and selected database differ",
        ));
    }
    let reservation = super::reserve(&files.user_path()).map_err(|why| match why {
        NotAdmitted::Overlap => read_runs(),
        NotAdmitted::Full(limit) => HandlerError::ReadRefused {
            reason: "busy",
            detail: format!(
                "{limit} ingest jobs are running on this backend, and it runs {limit} at a time"
            ),
        },
        NotAdmitted::Unavailable | NotAdmitted::Closing => service(why),
    })?;
    // Only with the tree reserved: whoever held it before has said in its row what it
    // left undone, and gave up the job with the tree. Before the child, which blames.
    crate::home::end_dead_reads(pool, &files).await?;
    if let Err(error) = crud::create_collection(pool, COLLECTION, Some(2)).await
        && error.kind() != crate::db::ArangoErrorKind::Conflict
    {
        return Err(service(format!("cannot prepare ingest records: {error}")));
    }

    let job = format!("{:032x}", rand::random::<u128>());
    let row = json!({"_key":job,"kind":HOME,"status":"starting","owner_instance":super::instance(),
        "database":database,"older_than":which.older_than,"files":which.only,
        "started_at":chrono::Utc::now().to_rfc3339()});
    let mut child_config = config.clone();
    child_config.ingest_binding = Some(super::Binding::Legacy);
    child_config.home_read = Some(HomeRead {
        files: files.clone(),
        job: job.clone(),
        which,
    });
    let snapshot = crate::config::snapshot::Snapshot::new(&child_config).map_err(service)?;
    let fd = snapshot.inherit(&mut command);
    command.arg("--resolved-config-fd").arg(fd.to_string());
    command.arg("ingest");
    match &config.gpu.cuda_visible_devices {
        Some(mask) => command.env("CUDA_VISIBLE_DEVICES", mask),
        None => command.env_remove("CUDA_VISIBLE_DEVICES"),
    };
    reservation.identify(&database, &job).map_err(service)?;
    let (reply, receive) = oneshot::channel();
    // As above: the owner is there before the first write of the row.
    tokio::spawn(own_start(
        pool.clone(),
        row,
        command,
        reservation,
        Leftovers::Home { files, job },
        reply,
    ));
    receive
        .await
        .map_err(|_| service("ingest startup owner stopped"))?
}

/// The `kind` of a job that reads a user's chosen files.
const HOME: &str = "home";

pub(crate) fn read_runs() -> HandlerError {
    HandlerError::ReadRefused {
        reason: "busy",
        detail: "a read of this user's chosen files is running".into(),
    }
}

/// End the rows of reads whose process has died, and remove their trees. And settle the
/// marks of ended reads whose owner could not: the next read would blame their files.
/// For whoever holds the user's read lock: no read runs then.
///
/// A read that this service still owns is left alone: its outcome is on its way.
pub(crate) async fn close_dead_reads(
    pool: &ArangoPool,
    files: &UserFiles,
) -> Result<(), HandlerError> {
    let found = query::query_fold(
        pool,
        "FOR j IN hades_ingest_jobs FILTER j.kind == @kind \
           AND (j.status IN ['starting','running'] OR j.unsettled != null) \
           LIMIT 100 RETURN {job: j._key, \
             unsettled: j.status IN ['starting','running'] ? null : j.unsettled}",
        json!({"kind": HOME}),
        query::FoldLimits {
            batch_size: 100,
            response_bytes: 64 * 1024,
            max_rows: 100,
            server_memory_bytes: 8 * 1024 * 1024,
        },
        Vec::new(),
        |jobs: &mut Vec<(String, Value)>, mut found: Value| {
            let job = found["job"].as_str().map(String::from);
            jobs.extend(job.map(|job| (job, found["unsettled"].take())));
            Ok(())
        },
        (),
    )
    .await;
    let jobs = match found {
        Ok(jobs) => jobs,
        // No job ever ran here.
        Err(crate::db::ArangoError::Api {
            error_num: 1203, ..
        }) => return Ok(()),
        Err(error) => return Err(service(format!("cannot look for ended reads: {error}"))),
    };
    for (job, unsettled) in jobs {
        if super::owns(pool.database(), &job) {
            continue;
        }
        // Before its row is closed, so that a failure here is made good the next time.
        if unsettled == ITSELF {
            reading::ended(pool, &job).await?;
        } else {
            reading::ended_from_outside(pool, &job).await?;
        }
        let update = if unsettled.is_null() {
            failed("the backend stopped while this read was running")
        } else {
            json!({"unsettled": null})
        };
        if !persist(pool, &job, &update).await {
            return Err(service("an ended read could not be closed"));
        }
        remove_tree(files, &job).await;
    }
    Ok(())
}

async fn remove_tree(files: &UserFiles, job: &str) {
    let (files, name) = (files.clone(), job.to_owned());
    let removed = tokio::task::spawn_blocking(move || files.remove_view(&name)).await;
    if !matches!(removed, Ok(Ok(()))) {
        // The next read and the next start of the daemon remove it.
        tracing::warn!(job, "the named tree of an ended read was not removed");
    }
}

/// What a child leaves on the disk. The owner removes it, because a child that is
/// stopped cannot.
enum Leftovers {
    /// A job is never resumed, so its checkpoint has no reader once it ends.
    Checkpoint(PathBuf),
    /// The names of the copies that a home read took.
    Home { files: UserFiles, job: String },
}

impl Leftovers {
    async fn remove(&self) {
        match self {
            Self::Checkpoint(file) => {
                let _ = std::fs::remove_file(file);
            }
            Self::Home { files, job } => remove_tree(files, job).await,
        }
    }

    fn outcome(&self, output: super::process::Output) -> Value {
        match self {
            Self::Checkpoint(_) => outcome(output),
            Self::Home { files, .. } => home_outcome(output, files),
        }
    }
}

/// How the process of a home read ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// By itself, with a report.
    Itself,
    /// Something outside of it ended it: this service, its time limit or a person.
    Outside,
    /// It died. A file did that most likely, by the depth of its nesting or its need
    /// for memory.
    Died,
}

impl End {
    /// `None`: this service ended it.
    fn of(output: Option<&super::process::Output>) -> Self {
        // Nothing in a process sends itself one of these: hangup, interrupt, terminate.
        const ASKED_TO_END: [i32; 3] = [1, 2, 15];
        let Some(output) = output else {
            return Self::Outside;
        };
        if output
            .status
            .signal()
            .is_some_and(|signal| ASKED_TO_END.contains(&signal))
        {
            Self::Outside
        } else if serde_json::from_slice::<Value>(&output.stdout).is_ok() {
            Self::Itself
        } else {
            Self::Died
        }
    }
}

/// How the process of a home read ended, for the log of this service. No text of the
/// process is in it, because that can name a file.
fn log_end(job: &str, end: End, output: Option<&super::process::Output>) {
    let code = output.and_then(|output| output.status.code());
    let signal = output.and_then(|output| output.status.signal());
    if end == End::Itself {
        tracing::info!(job, ?code, "a home read ended");
    } else {
        tracing::warn!(
            job,
            ?end,
            ?code,
            ?signal,
            "a home read ended without a report"
        );
    }
}

/// The values of `unsettled` in the row of a read, by how it ended.
const ITSELF: &str = "itself";
const OUTSIDE: &str = "outside";

/// Settle the marks of a home read on the files that it was at when it ended. After a
/// death they stay: the next read finds them, and names the file.
///
/// The answer is what its row must say in `unsettled` when that failed. Then
/// [`close_dead_reads`] settles them before another read starts.
async fn end_marks(pool: &ArangoPool, job: &str, end: End) -> Option<&'static str> {
    let settled = async {
        match end {
            End::Itself => reading::ended(pool, job).await,
            End::Outside => reading::ended_from_outside(pool, job).await,
            End::Died => Ok(()),
        }
    };
    if !matches!(timeout(WRITE_TIMEOUT, settled).await, Ok(Ok(()))) {
        tracing::warn!(job, "the marks of an ended read were not settled yet");
        return Some(if end == End::Itself { ITSELF } else { OUTSIDE });
    }
    None
}

/// Write how a job ended, and free its tree before that: see [`own_start`]. With marks
/// that are not settled the tree stays held, and goes with the ownership when the owner
/// drops its reservation: another read must find `unsettled` in the row, and would pass
/// over a job that is still owned.
async fn close(
    pool: &ArangoPool,
    job: &str,
    mut update: Value,
    unsettled: Option<&str>,
    reservation: &Reservation,
) {
    if let Some(end) = unsettled {
        update["unsettled"] = json!(end);
        persist(pool, job, &update).await;
    } else {
        reservation.release_tree();
        persist(pool, job, &update).await;
    }
}

/// The text for a home read that ended without a report.
const NO_REPORT: &str = "it ended without a report. The next read names the file it was at, \
     and goes on with the others";

/// [`outcome`] of a home read. What the child wrote to stderr is dropped: it names
/// files, the row stays when one of them is made private, and no one cleans it. The
/// envelope says what failed, by key. The log of this service has the job and how its
/// process ended, and no text of it.
fn home_outcome(output: super::process::Output, files: &UserFiles) -> Value {
    let died = End::of(Some(&output)) == End::Died;
    let mut row = outcome(output);
    if let Some(detail) = row["detail"].as_str() {
        let first = detail.lines().next().unwrap_or_default().to_owned();
        let told = row["result"]["data"]["error"].as_str();
        row["detail"] = match told {
            Some(told) => json!(format!("{first}\n{told}")),
            None if died => json!(format!("{first}\n{NO_REPORT}")),
            None => json!(first),
        };
    }
    without_folder(&mut row, &files.user_path().to_string_lossy());
    row
}

/// Take a user's folder out of every text of `value`.
fn without_folder(value: &mut Value, folder: &str) {
    match value {
        Value::String(text) if text.contains(folder) => *text = text.replace(folder, "<files>"),
        Value::Array(items) => items.iter_mut().for_each(|one| without_folder(one, folder)),
        Value::Object(fields) => fields
            .values_mut()
            .for_each(|one| without_folder(one, folder)),
        _ => {}
    }
}

/// Require synchronous, primary-only job history before admitting a managed worker.
async fn prepare_profiled_history(pool: &ArangoPool) -> Result<(), HandlerError> {
    // A concurrent first job may win creation after our missing-collection probe.
    // Recheck its exact schema without another create or any property changes.
    if crate::workspace_setup::database::collection(pool.writer(), COLLECTION, true)
        .await
        .is_err()
    {
        crate::workspace_setup::database::collection(pool.writer(), COLLECTION, false)
            .await
            .map_err(service)?;
    }
    Ok(())
}

async fn persist(pool: &ArangoPool, job: &str, update: &Value) -> bool {
    for attempt in 0..3 {
        if matches!(
            timeout(
                WRITE_TIMEOUT,
                crud::update_document(pool, COLLECTION, job, update)
            )
            .await,
            Ok(Ok(_))
        ) {
            return true;
        }
        if attempt < 2 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    // Do not dump database error bodies or captured child output into logs.
    tracing::error!(
        job,
        "ingest outcome persistence failed after bounded retries; reconciliation required"
    );
    false
}

fn failed(reason: &str) -> Value {
    json!({"status":"failed","finished_at":chrono::Utc::now().to_rfc3339(),"detail":reason,"result":null,"stderr_bytes":null,"stderr_truncated":null})
}

async fn own_start(
    pool: ArangoPool,
    row: Value,
    mut command: tokio::process::Command,
    reservation: Reservation,
    leftovers: Leftovers,
    reply: oneshot::Sender<Result<Value, HandlerError>>,
) {
    let job = row["_key"]
        .as_str()
        .expect("internally constructed job key");
    let shutdown = reservation.shutdown();
    if !matches!(
        timeout(
            WRITE_TIMEOUT,
            crud::insert_document(&pool, COLLECTION, &row)
        )
        .await,
        Ok(Ok(_))
    ) {
        // Insertion may have committed even if the response was lost.
        reservation.release_tree();
        persist(
            &pool,
            job,
            &failed("job insertion was not confirmed; child not started"),
        )
        .await;
        let _ = reply.send(Err(service(
            "failed to confirm ingest job record; child not started",
        )));
        return;
    }
    if shutdown.is_cancelled() || reply.is_closed() {
        reservation.release_tree();
        persist(&pool, job, &failed("ingest cancelled before child startup")).await;
        let _ = reply.send(Err(service("ingest cancelled before child startup")));
        return;
    }
    let child = match Process::spawn(&mut command) {
        Ok(child) => child,
        Err(_) => {
            reservation.release_tree();
            persist(&pool, job, &failed("failed to spawn ingest child")).await;
            let _ = reply.send(Err(service("failed to spawn ingest child")));
            return;
        }
    };
    let pid = child.id();
    let running =
        json!({"status":"running","pid":pid,"running_at":chrono::Utc::now().to_rfc3339()});
    let child = match confirm_child_running(
        child,
        crud::update_document(&pool, COLLECTION, job, &running),
        &shutdown,
    )
    .await
    {
        Ok(child) => child,
        Err(()) => {
            // The child may have checkpointed before confirmation failed. It is
            // reaped by now, so it cannot write the file again after this.
            let unsettled = match &leftovers {
                Leftovers::Home { .. } => end_marks(&pool, job, End::Outside).await,
                Leftovers::Checkpoint(_) => None,
            };
            leftovers.remove().await;
            let update = failed("ingest stopped because running state was not confirmed");
            close(&pool, job, update, unsettled, &reservation).await;
            let _ = reply.send(Err(service(
                "ingest running state not confirmed; child stopped",
            )));
            return;
        }
    };
    let started = match &leftovers {
        Leftovers::Checkpoint(_) => {
            json!({"job_id":job,"status":"running","database":row["database"],"path":row["path"],"source_git":row["source_git"],"profile_pin":row["profile_pin"],"pid":pid,"poll":"ingest.status"})
        }
        Leftovers::Home { .. } => {
            json!({"job_id":job,"status":"running","database":row["database"],"poll":"ingest_status"})
        }
    };
    let _ = reply.send(Ok(started));
    let finished = child.finish(shutdown).await;
    // Before another read can start: it looks for the marks that this one left.
    let mut unsettled = None;
    if let Leftovers::Home { .. } = &leftovers {
        let end = End::of(finished.as_ref().ok());
        log_end(job, end, finished.as_ref().ok());
        unsettled = end_marks(&pool, job, end).await;
    }
    let update = match finished {
        Ok(output) => leftovers.outcome(output),
        Err(error) => failed(&error.to_string()),
    };
    leftovers.remove().await;
    // The child is reaped. A client may read this outcome and start the next job
    // over the same tree before this write returns, so the tree is freed first; the
    // reservation, dropped on return, still holds shutdown drain over the write.
    close(&pool, job, update, unsettled, &reservation).await;
}

async fn confirm_child_running<E>(
    child: Process,
    write: impl Future<Output = Result<Value, E>>,
    shutdown: &CancellationToken,
) -> Result<Process, ()> {
    // Keep the spawned process outside the database future's unwind boundary.
    // A panic must follow the same reap-before-release path as an uncertain write.
    let recorded = AssertUnwindSafe(async {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => false,
            result = timeout(WRITE_TIMEOUT, write) => matches!(result, Ok(Ok(_))),
        }
    })
    .catch_unwind()
    .await
    .unwrap_or(false);
    if recorded {
        return Ok(child);
    }
    let cancel = CancellationToken::new();
    cancel.cancel();
    let _ = child.finish(cancel).await;
    Err(())
}

/// Where this service keeps job checkpoints: the configured folder, else
/// systemd's `$STATE_DIRECTORY`, else the XDG state folder.
fn job_state_dir(config: &HadesConfig) -> Result<PathBuf, HandlerError> {
    let dir = match &config.batch_processing.state_dir {
        Some(dir) => dir.clone(),
        None => std::env::var_os("STATE_DIRECTORY")
            .and_then(|dirs| std::env::split_paths(&dirs).next())
            .or_else(|| std::env::var_os("XDG_STATE_HOME").map(|d| PathBuf::from(d).join("hades")))
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state/hades"))
            })
            .ok_or_else(|| {
                service("no folder for ingest checkpoints: set batch_processing.state_dir")
            })?,
    };
    if !dir.is_absolute() {
        return Err(service(format!(
            "batch_processing.state_dir must be absolute, got {}",
            dir.display()
        )));
    }
    // Created by the child on its first save (`BatchState::save`), so starting
    // a job touches no disk; systemd creates `$STATE_DIRECTORY` itself.
    Ok(dir)
}

fn outcome(output: super::process::Output) -> Value {
    let parsed = serde_json::from_slice::<Value>(&output.stdout);
    let mut diagnostic = String::from_utf8_lossy(&output.stderr_tail).into_owned();
    let mut start = diagnostic.len().saturating_sub(64 * 1024);
    while !diagnostic.is_char_boundary(start) {
        start += 1;
    }
    let truncated = start != 0 || output.stderr_bytes > output.stderr_tail.len() as u64;
    diagnostic.drain(..start);
    let success = output.status.success() && parsed.is_ok();
    // The child exits non-zero when any file failed (#166). Its envelope says
    // whether others were stored, which a poller cannot see from "failed" (s19).
    let partial = !success
        && parsed
            .as_ref()
            .is_ok_and(|value| value["data"]["outcome"] == "partial");
    let detail = if success {
        None
    } else {
        let reason = if output.status.success() {
            "ingest returned malformed JSON".to_owned()
        } else {
            output.status.to_string()
        };
        Some(format!("{reason}\n{diagnostic}"))
    };
    // The child prints `error_code: <CODE>` before a proxy failure's message
    // (s12b), so a poller can tell "try later" from "never" without parsing
    // `detail`. Only a failed job carries one.
    let error_code = if success {
        None
    } else {
        crate::service::error_code_from_stderr(&diagnostic)
    };
    let status = if success {
        "completed"
    } else if partial {
        "partial"
    } else {
        "failed"
    };
    json!({"status":status,"finished_at":chrono::Utc::now().to_rfc3339(),"detail":detail,"result":parsed.ok(),"stderr_bytes":output.stderr_bytes,"stderr_truncated":truncated,"error_code":error_code})
}

pub(crate) async fn status(pool: &ArangoPool, job: &str) -> Result<Value, HandlerError> {
    if !matches!(job.len(), 16 | 32) || !job.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HandlerError::InvalidParameter {
            name: "job_id".into(),
            reason: "expected a 16- or 32-character hexadecimal job ID".into(),
        });
    }
    let mut row = read_job(pool, job).await?;
    let owned = row["owner_instance"] == super::instance() && super::owns(pool.database(), job);
    if matches!(row["status"].as_str(), Some("starting" | "running"))
        && row["owner_instance"] == super::instance()
        && !owned
    {
        // The owner persists its outcome before releasing admission. A read
        // begun before that write can finish after release. Refresh once after
        // observing the release rather than misclassifying a completed job.
        row = read_job(pool, job).await?;
    }
    if matches!(row["status"].as_str(), Some("starting" | "running")) {
        row["owned_by_service"] = json!(owned);
        if !owned {
            row["recorded_status"] = row["status"].clone();
            row["status"] = json!("recovery_required");
            row["note"] = json!(
                "No current owner can verify this unfinished record. Process liveness and final outcome are unknown; reconcile before retrying. This response does not modify the stored record."
            );
        }
    }
    Ok(row)
}

async fn read_job(pool: &ArangoPool, job: &str) -> Result<Value, HandlerError> {
    pool.reader()
        .clone()
        .with_response_limit(16 * 1024 * 1024)
        .map_err(service)?
        .get(&format!("document/{COLLECTION}/{job}"))
        .await
        .map_err(|error| {
            if error.is_not_found() {
                HandlerError::DocumentNotFound {
                    collection: COLLECTION.into(),
                    key: job.into(),
                }
            } else {
                service(error)
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use std::sync::Arc;
    use tokio::sync::Notify;

    fn collection_error(status: u16) -> Reply {
        Reply {
            status,
            body: json!({"error":true,"code":status,"errorMessage":"fixture collection error"}),
            gate: None,
        }
    }

    fn history_properties() -> Value {
        json!({"name":COLLECTION,"type":2,"waitForSync":true,"isSystem":false})
    }

    fn history_indexes() -> Value {
        json!({"indexes":[{"type":"primary","unique":true,"fields":["_key"]}]})
    }

    fn users_folder() -> UserFiles {
        let limits = crate::home::files::FileLimits {
            max_file: 1,
            max_user: 1,
            reserve: 0,
        };
        let root = std::path::Path::new("/srv/hades/files");
        UserFiles::for_database(root, "alpha_kb", limits).unwrap()
    }

    fn ended(code: i32, stdout: Value, stderr: &str) -> crate::ingest_jobs::process::Output {
        crate::ingest_jobs::process::Output {
            status: std::process::ExitStatus::from_raw(code << 8),
            stdout: stdout.to_string().into_bytes(),
            stderr_tail: stderr.as_bytes().to_vec(),
            stderr_bytes: stderr.len() as u64,
        }
    }

    /// The row of a job can be read by the user's agents, and it stays when a file is
    /// made private later (g13 step 3).
    #[test]
    fn the_users_folder_and_the_log_of_a_read_are_in_no_row() {
        let folder = "/srv/hades/files/alpha_kb";
        let failed = json!({"key": "k", "reason": "extract",
            "detail": format!("cannot open {folder}/view-1/x")});
        let data = json!({"outcome": "partial", "failed": [failed]});
        let output = ended(
            1,
            json!({"success": false, "data": data}),
            &format!("a tail\nWARN {folder}/view-1/documents/k/salary.pdf is odd\n"),
        );
        let row = home_outcome(output, &users_folder());
        assert_eq!(row["status"], "partial");
        assert_eq!(row["detail"], "exit status: 1");
        let told = &row["result"]["data"]["failed"][0]["detail"];
        assert_eq!(told, "cannot open <files>/view-1/x");
        let row = row.to_string();
        assert!(!row.contains(folder) && !row.contains("salary"), "{row}");
    }

    /// Only a process that ended without a report was ended by what it read, and a signal
    /// that asks a process to end comes from outside.
    #[test]
    fn a_death_is_told_from_an_end_and_a_stop() {
        let died = |raw: i32| {
            let mut output = ended(0, Value::Null, "thread overflowed at salary.py");
            output.stdout.clear();
            output.status = std::process::ExitStatus::from_raw(raw);
            output
        };
        let report = ended(1, json!({"data": {"outcome": "partial"}}), "");
        for (output, end) in [
            (Some(report), End::Itself),
            (None, End::Outside),
            // SIGTERM, SIGABRT of a stack that ran over, SIGKILL for memory, a panic.
            (Some(died(15)), End::Outside),
            (Some(died(6)), End::Died),
            (Some(died(9)), End::Died),
            (Some(died(101 << 8)), End::Died),
        ] {
            assert_eq!(End::of(output.as_ref()), end);
        }
        let row = home_outcome(died(6), &users_folder());
        assert_eq!(row["status"], "failed");
        assert_eq!(row["detail"], format!("signal: 6 (SIGABRT)\n{NO_REPORT}"));
        assert!(!row.to_string().contains("salary"), "{row}");
    }

    #[test]
    fn a_read_that_ended_early_says_why() {
        let data = json!({"outcome": "failed", "error": "the embedding service is away"});
        let output = ended(
            1,
            json!({"success": false, "data": data}),
            "error_code: X\n",
        );
        let row = home_outcome(output, &users_folder());
        assert_eq!(row["status"], "failed");
        assert_eq!(
            row["detail"],
            "exit status: 1\nthe embedding service is away"
        );
    }

    /// A losing first creator must validate the winner's collection before using it.
    #[tokio::test]
    async fn profiled_history_rechecks_schema_after_concurrent_create() {
        let mut mock = Mock::new(vec![
            collection_error(404),
            collection_error(409),
            Reply::page(history_properties()),
            Reply::page(history_indexes()),
        ])
        .await;
        prepare_profiled_history(&mock.pool).await.unwrap();
        mock.event("GET collection/hades_ingest_jobs/properties")
            .await;
        assert_eq!(
            mock.event("POST collection").await,
            json!({"name":COLLECTION,"type":2,"waitForSync":true})
        );
        mock.event("GET collection/hades_ingest_jobs/properties")
            .await;
        mock.event("GET index?collection=hades_ingest_jobs").await;
        assert!(mock.events.try_recv().is_err());
    }

    /// A failed create cannot admit missing, incompatible or additionally indexed history.
    #[tokio::test]
    async fn profiled_history_rejects_missing_or_incompatible_winners() {
        for defect in [
            "missing",
            "name",
            "type",
            "waitForSync",
            "isSystem",
            "indexes",
        ] {
            let mut properties = history_properties();
            let mut indexes = history_indexes();
            match defect {
                "name" => properties["name"] = json!("another_collection"),
                "type" => properties["type"] = json!(3),
                "waitForSync" => properties["waitForSync"] = json!(false),
                "isSystem" => properties["isSystem"] = json!(true),
                "indexes" => indexes["indexes"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"type":"persistent","unique":false,"fields":["status"]})),
                _ => {}
            }
            let mut replies = vec![collection_error(404), collection_error(409)];
            replies.push(if defect == "missing" {
                collection_error(404)
            } else {
                Reply::page(properties)
            });
            if defect == "indexes" {
                replies.push(Reply::page(indexes));
            }
            let mut mock = Mock::new(replies).await;
            assert!(
                prepare_profiled_history(&mock.pool).await.is_err(),
                "{defect}"
            );
            mock.event("GET collection/hades_ingest_jobs/properties")
                .await;
            mock.event("POST collection").await;
            mock.event("GET collection/hades_ingest_jobs/properties")
                .await;
            if defect == "indexes" {
                mock.event("GET index?collection=hades_ingest_jobs").await;
            }
            assert!(mock.events.try_recv().is_err(), "{defect}");
        }
    }

    #[tokio::test]
    async fn panicking_pid_confirmation_reaps_before_admission_release() {
        let admission = Arc::new(super::super::Admission::new(1));
        let path = std::path::Path::new("/private-confirmation-fixture");
        let reservation = admission.reserve(path).unwrap();
        let child = Process::spawn(&mut python("import time; time.sleep(10)")).unwrap();
        let pid = child.id();
        let write = async {
            tokio::task::yield_now().await;
            panic!("private PID persistence fault");
            #[allow(unreachable_code)]
            Ok::<Value, std::io::Error>(json!({}))
        };
        assert!(
            confirm_child_running(child, write, &reservation.shutdown())
                .await
                .is_err()
        );
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        assert!(
            admission
                .reserve(std::path::Path::new("/another-private-fixture"))
                .is_err()
        );
        drop(reservation);
        assert!(admission.reserve(path).is_ok());
    }

    #[tokio::test]
    async fn source_git_is_preserved_in_job_start_and_status() {
        let _test = super::super::TEST_LOCK.lock().await;
        let root = tempfile::tempdir().unwrap();
        let config = HadesConfig::with_database("fixture");
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(root.path())
                .args(args)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            out
        };
        let mut expected = Value::Null;
        for state in ["non_git", "clean", "dirty"] {
            if state == "clean" {
                git(&["init", "-q"]);
                git(&[
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "commit",
                    "--allow-empty",
                    "-qm",
                    "fixture",
                ]);
                expected = json!({"commit": String::from_utf8(git(&["rev-parse", "HEAD"]).stdout).unwrap().trim(), "dirty":false});
            } else if state == "dirty" {
                std::fs::write(root.path().join("untracked"), "dirty").unwrap();
                expected["dirty"] = json!(true);
            }
            let mut replies = admission();
            replies.extend([ok(), ok(), ok()]);
            let mut mock = Mock::new(replies).await;
            let started = start_with(
                &mock.pool,
                &config,
                root.path().to_str().unwrap(),
                false,
                false,
                python("print('{}')"),
            )
            .await
            .unwrap();
            let mut row = inserted(&mut mock).await;
            assert_eq!(row.get("source_git"), Some(&expected));
            assert_eq!(started.get("source_git"), Some(&expected));
            let job = row["_key"].as_str().unwrap().to_owned();
            mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
                .await;
            let finished = mock
                .event(&format!("PATCH document/{COLLECTION}/{job}"))
                .await;
            released(&job).await;
            row.as_object_mut()
                .unwrap()
                .extend(finished.as_object().unwrap().clone());
            let read = Mock::new(vec![Reply::page(row)]).await;
            let reported = status(&read.pool, &job).await.unwrap();
            assert_eq!(reported.get("source_git"), Some(&expected));
        }
    }

    #[tokio::test]
    async fn missing_git_is_named_at_job_admission() {
        const CHILD: &str = "HADES_MISSING_GIT_TEST_CHILD";
        let root = tempfile::tempdir().unwrap();
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "ingest_jobs::records::tests::missing_git_is_named_at_job_admission",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("PATH", root.path())
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
            return;
        }
        let mut mock = Mock::new(vec![]).await;
        let error = start_with(
            &mock.pool,
            &HadesConfig::with_database("fixture"),
            root.path().to_str().unwrap(),
            false,
            false,
            tokio::process::Command::new("/bin/false"),
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("git executable not found on PATH"),
            "{error}"
        );
        assert!(
            mock.events.try_recv().is_err(),
            "missing git must fail before database admission"
        );
    }

    /// A child may checkpoint before its running state is confirmed. When that
    /// confirmation fails the child is reaped, and its checkpoint must go with it:
    /// a job is never resumed, so nothing would ever read or remove the file
    /// (CodeRabbit on PR 275).
    #[tokio::test]
    async fn an_unconfirmed_job_leaves_no_checkpoint() {
        let _test = super::super::TEST_LOCK.lock().await;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_str().unwrap().to_owned();
        let state = tempfile::tempdir().unwrap();
        let mut config = HadesConfig::with_database("fixture");
        config.batch_processing.state_dir = Some(state.path().to_path_buf());
        let gate = Arc::new(Notify::new());
        let mut replies = admission();
        replies.extend([
            ok(),
            Reply {
                gate: Some(gate.clone()),
                ..unavailable()
            },
            ok(),
        ]);
        let mut mock = Mock::new(replies).await;
        let child = python(
            "import json,os,sys,time\nfd=int(sys.argv[sys.argv.index('--resolved-config-fd')+1])\ns=json.loads(os.pread(fd,65536,0))\nopen(s['config']['batch_processing']['state_file'],'w').write('{}')\ntime.sleep(10)",
        );
        let pool = mock.pool.clone();
        let start =
            tokio::spawn(
                async move { start_with(&pool, &config, &path, false, false, child).await },
            );
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap().to_owned();
        let checkpoint = state.path().join(format!("ingest-{job}.json"));
        timeout(Duration::from_secs(5), async {
            while !checkpoint.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the child never wrote its checkpoint");
        gate.notify_one();
        let error = start.await.unwrap().unwrap_err();
        assert!(error.to_string().contains("running state not confirmed"));
        released(&job).await;
        assert!(
            !checkpoint.exists(),
            "an unconfirmed job left its checkpoint"
        );
    }

    /// A job that reads the files of a user, with this child.
    async fn start_read(pool: &ArangoPool, files: UserFiles, script: &str) -> Value {
        let config = HadesConfig::with_database("fixture");
        let which = Which::default();
        start_home_with(pool, &config, files, which, python(script))
            .await
            .unwrap_or_else(|error| json!(error.to_string()))
    }

    fn made_up_folder(dir: &tempfile::TempDir) -> UserFiles {
        let limits = crate::home::files::FileLimits {
            max_file: 1,
            max_user: 1,
            reserve: 0,
        };
        UserFiles::for_database(dir.path(), "fixture", limits).unwrap()
    }

    /// The next read blames whoever still has a mark, and this service stopped the child.
    #[tokio::test]
    async fn a_read_that_was_not_confirmed_blames_no_file() {
        let _test = super::super::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let marks = Reply::page(json!({"result": [], "hasMore": false}));
        let mut mock = Mock::new(vec![none_ended(), ok(), ok(), unavailable(), marks, ok()]).await;
        let told = start_read(
            &mock.pool,
            made_up_folder(&dir),
            "import time; time.sleep(10)",
        );
        assert!(told.await.to_string().contains("not confirmed"));
        mock.event("POST cursor").await;
        mock.event("POST collection").await;
        let row = mock.event("POST document/hades_ingest_jobs").await;
        let job = row["_key"].as_str().unwrap();
        let place = format!("PATCH document/{COLLECTION}/{job}");
        mock.event(&place).await;
        let settled = mock.event("POST cursor").await;
        assert_eq!(settled["bindVars"]["job"], job);
        assert_eq!(settled["bindVars"]["stopped"]["doubt"], true);
        let row = mock.event(&place).await;
        assert_eq!(
            (&row["status"], row.get("unsettled")),
            (&json!("failed"), None)
        );
        released(job).await;
    }

    /// The marks of a stopped read that could not be settled are settled before the next
    /// read looks for whom to blame.
    #[tokio::test]
    async fn marks_that_were_not_settled_are_settled_before_the_next_read() {
        let _test = super::super::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let files = made_up_folder(&dir);
        let mut mock = Mock::new(vec![none_ended(), ok(), ok(), ok(), unavailable(), ok()]).await;
        let script = "import os; os.kill(os.getpid(), 15)";
        let started = start_read(&mock.pool, files.clone(), script).await;
        let job = started["job_id"].as_str().unwrap();
        let place = format!("PATCH document/{COLLECTION}/{job}");
        for event in [
            "POST cursor",
            "POST collection",
            "POST document/hades_ingest_jobs",
            &place,
        ] {
            mock.event(event).await;
        }
        mock.event("POST cursor").await;
        let row = mock.event(&place).await;
        assert_eq!(
            (&row["status"], &row["unsettled"]),
            (&json!("failed"), &json!("outside"))
        );
        released(job).await;

        let page = |rows: Value| Reply::page(json!({"result": rows, "hasMore": false}));
        for (unsettled, blamed) in [("outside", true), ("itself", false)] {
            let found = json!([{"job": job, "unsettled": unsettled}]);
            let mut mock = Mock::new(vec![page(found), page(json!([])), ok()]).await;
            close_dead_reads(&mock.pool, &files).await.unwrap();
            let look = mock.event("POST cursor").await;
            assert!(
                look["query"]
                    .as_str()
                    .unwrap()
                    .contains("j.unsettled != null")
            );
            let settled = mock.event("POST cursor").await;
            assert_eq!(settled["bindVars"]["job"], job);
            assert_eq!(settled["bindVars"].get("stopped").is_some(), blamed);
            // How it ended stays.
            assert_eq!(mock.event(&place).await, json!({"unsettled": null}));
        }
        // While they cannot be settled, no read starts.
        let found = json!([{"job": job, "unsettled": "outside"}]);
        let mock = Mock::new(vec![page(found), unavailable()]).await;
        assert!(close_dead_reads(&mock.pool, &files).await.is_err());
    }

    /// A read asked for while the owner of a stopped one still settles its marks. It
    /// starts only after the owner gave up and said so in the row, and it settles them
    /// before its own child, which is what blames, is there.
    #[tokio::test]
    async fn a_read_asked_for_while_marks_are_settled_blames_no_file() {
        let _test = super::super::TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let files = made_up_folder(&dir);
        let gate = Arc::new(Notify::new());
        let mut settling = unavailable();
        settling.gate = Some(gate.clone());
        let mut old = Mock::new(vec![none_ended(), ok(), ok(), ok(), settling, ok()]).await;
        let script = "import os; os.kill(os.getpid(), 15)";
        let started = start_read(&old.pool, files.clone(), script).await;
        let job = started["job_id"].as_str().unwrap().to_owned();
        let place = format!("PATCH document/{COLLECTION}/{job}");
        for event in [
            "POST cursor",
            "POST collection",
            "POST document/hades_ingest_jobs",
            &place,
        ] {
            old.event(event).await;
        }
        old.event("POST cursor").await;

        // The child is gone and its marks are being settled: the tree is still held.
        let mut early = Mock::new(vec![]).await;
        let told = start_read(&early.pool, files.clone(), "pass").await;
        assert!(told.to_string().contains("is running"), "{told}");
        assert!(early.events.try_recv().is_err());

        gate.notify_one();
        assert_eq!(old.event(&place).await["unsettled"], "outside");
        released(&job).await;

        let page = |rows: Value| Reply::page(json!({"result": rows, "hasMore": false}));
        let found = json!([{"job": job, "unsettled": "outside"}]);
        let mut next = Mock::new(vec![
            page(found),
            page(json!([])),
            ok(),
            ok(),
            ok(),
            ok(),
            // Its own marks, and how it ended.
            page(json!([])),
            ok(),
        ])
        .await;
        let started = start_read(&next.pool, files, script).await;
        next.event("POST cursor").await;
        let settled = next.event("POST cursor").await;
        assert_eq!(settled["bindVars"]["job"], job.as_str());
        assert_eq!(next.event(&place).await, json!({"unsettled": null}));
        next.event("POST collection").await;
        next.event("POST document/hades_ingest_jobs").await;
        let own = started["job_id"].as_str().unwrap();
        let place = format!("PATCH document/{COLLECTION}/{own}");
        for event in [&place, "POST cursor", &place] {
            next.event(event).await;
        }
        released(own).await;
        assert!(next.events.try_recv().is_err());
    }

    /// A row with `unsettled` is still owned for a moment. A read that could start in
    /// that moment would pass over it, so the tree and the ownership end together.
    #[tokio::test]
    async fn marks_that_are_not_settled_hold_the_tree_as_long_as_the_job_is_owned() {
        let _test = super::super::TEST_LOCK.lock().await;
        let tree = std::path::Path::new("/private-fixture/unsettled");
        let reservation = super::super::reserve(tree).unwrap();
        let job = "a".repeat(32);
        reservation.identify("fixture", &job).unwrap();
        let mock = Mock::new(vec![ok()]).await;
        let update = failed("fixture");
        close(&mock.pool, &job, update, Some(OUTSIDE), &reservation).await;
        assert!(super::super::owns("fixture", &job));
        assert!(super::super::reserve(tree).is_err());
        drop(reservation);
        assert!(super::super::reserve(tree).is_ok());
    }

    fn ok() -> Reply {
        Reply::page(json!({}))
    }
    /// The answer to the look for ended reads that each start of a read takes, when
    /// there are none.
    fn none_ended() -> Reply {
        Reply::page(json!({"result": [], "hasMore": false}))
    }
    fn unavailable() -> Reply {
        Reply {
            status: 503,
            body: json!({"error":true,"errorMessage":"private fixture failure"}),
            gate: None,
        }
    }
    fn admission() -> Vec<Reply> {
        vec![ok(), Reply::page(json!({"result":[],"hasMore":false}))]
    }
    fn python(script: &str) -> tokio::process::Command {
        let mut command = tokio::process::Command::new("/usr/bin/python3");
        command.args(["-c", script]);
        command
    }
    async fn inserted(mock: &mut Mock) -> Value {
        mock.event("POST collection").await;
        let query = mock.event("POST cursor").await;
        assert_eq!(query["memoryLimit"], 8 * 1024 * 1024);
        let row = mock.event("POST document/hades_ingest_jobs").await;
        assert_eq!(row["status"], "starting");
        assert_eq!(row["owner_instance"], super::super::instance());
        assert_eq!(row["log_path"], Value::Null);
        row
    }
    async fn released(job: &str) {
        timeout(Duration::from_secs(3), async {
            while super::super::owns("fixture", job) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    /// A client that reads the terminal record may start the next job over the same
    /// tree at once. The terminal write is held here after it reached the database: the
    /// reaped child must no longer claim the tree, while the owner keeps its identity
    /// until persistence returns (CI run 42886974807, #225).
    #[tokio::test]
    async fn a_visible_terminal_record_leaves_the_tree_free() {
        let _test = super::super::TEST_LOCK.lock().await;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_str().unwrap();
        let canonical = std::fs::canonicalize(root.path()).unwrap();
        let config = HadesConfig::with_database("fixture");
        let gate = Arc::new(Notify::new());
        let mut replies = admission();
        replies.extend([ok(), ok(), Reply::blocked(json!({}), gate.clone())]);
        let mut mock = Mock::new(replies).await;
        start_with(
            &mock.pool,
            &config,
            path,
            false,
            false,
            python("print('{}')"),
        )
        .await
        .unwrap();
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        let finished = mock
            .event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        assert_eq!(finished["status"], "completed");
        let next = super::super::reserve(&canonical);
        assert!(next.is_ok(), "{:?}", next.err());
        assert!(super::super::owns("fixture", job));
        drop(next);
        gate.notify_one();
        released(job).await;
        assert!(mock.events.try_recv().is_err());
    }

    /// Finishing owners sit outside the concurrency limit, so owned unfinished rows can
    /// outnumber MAX_CONCURRENT. The admission query must still reach an unowned row
    /// behind them. Here one active and two finishing jobs are owned; the new start's
    /// own reservation makes four entries, so the query asks for five rows (#225).
    #[tokio::test]
    async fn owned_finishing_rows_cannot_hide_an_unowned_record() {
        let _test = super::super::TEST_LOCK.lock().await;
        let owned: Vec<_> = (0..3)
            .map(|index| {
                let reservation =
                    super::super::reserve(std::path::Path::new(&format!("/private-owned-{index}")))
                        .unwrap();
                let job = format!("{index:032x}");
                reservation.identify("fixture", &job).unwrap();
                if index > 0 {
                    reservation.release_tree();
                }
                (reservation, job)
            })
            .collect();
        let mut rows: Vec<_> = owned
            .iter()
            .map(|(_, job)| json!({"key":job,"current_owner":true}))
            .collect();
        rows.push(json!({"key":"f".repeat(32),"current_owner":true}));
        let root = tempfile::tempdir().unwrap();
        let config = HadesConfig::with_database("fixture");
        let mut mock = Mock::new(vec![
            ok(),
            Reply::page(json!({"result":rows,"hasMore":false})),
        ])
        .await;
        let error = start_with(
            &mock.pool,
            &config,
            root.path().to_str().unwrap(),
            false,
            false,
            python("print('{}')"),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("not owned"), "{error}");
        mock.event("POST collection").await;
        let query = mock.event("POST cursor").await;
        assert_eq!(query["bindVars"]["limit"], 5, "{query}");
        assert!(mock.events.try_recv().is_err());
        drop(owned);
    }

    #[tokio::test]
    async fn persisted_phases_cover_success_spawn_pid_output_and_retry_failures() {
        let _test = super::super::TEST_LOCK.lock().await;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_str().unwrap();
        let config = HadesConfig::with_database("fixture");
        for (script, expected) in [
            ("print('{\"ok\":true}')", "completed"),
            ("print('not-json')", "failed"),
            (
                "import os;os.write(2,b'\\xff'*65533+b'END');os._exit(1)",
                "failed",
            ),
        ] {
            let mut replies = admission();
            replies.extend([ok(), ok(), ok()]);
            let mut mock = Mock::new(replies).await;
            let started = start_with(&mock.pool, &config, path, false, false, python(script))
                .await
                .unwrap();
            let row = inserted(&mut mock).await;
            assert_eq!(row["_key"], started["job_id"]);
            let job = row["_key"].as_str().unwrap();
            let running = mock
                .event(&format!("PATCH document/{COLLECTION}/{job}"))
                .await;
            assert_eq!(running["status"], "running");
            assert_eq!(running["pid"], started["pid"]);
            let finished = mock
                .event(&format!("PATCH document/{COLLECTION}/{job}"))
                .await;
            assert_eq!(finished["status"], expected);
            if script.contains("xff") {
                assert!(finished["detail"].as_str().unwrap().ends_with("END"));
                assert!(finished["detail"].as_str().unwrap().len() <= 64 * 1024 + 128);
                assert_eq!(finished["stderr_truncated"], true);
                assert_eq!(finished["stderr_bytes"], 65536);
            }
            released(job).await;
            assert!(mock.events.try_recv().is_err());
        }

        // Exercise the actual startup command's handoff, not only snapshot
        // serialization. Return booleans so no credential enters the job result.
        let mut effective = config.clone();
        effective.database.password = Some("fixture-snapshot-secret".into());
        effective.embedding.service.socket = "/private/selected-embed.sock".into();
        effective.gpu.enabled = false;
        effective.gpu.cuda_visible_devices = Some("fixture-mask".into());
        let mut command = python(
            "import json,os,sys\nfd=int(sys.argv[sys.argv.index('--resolved-config-fd')+1])\ns=json.loads(os.pread(fd,65536,0))\nprint(json.dumps({'preserved':s['password']=='fixture-snapshot-secret' and s['config']['database']['name']=='fixture' and s['config']['embedding']['service']['socket']=='/private/selected-embed.sock' and not s['config']['gpu']['enabled'] and os.environ.get('CUDA_VISIBLE_DEVICES')=='fixture-mask'}))",
        );
        command
            .env("CUDA_VISIBLE_DEVICES", "wrong")
            .env("HADES_CONFIG", "/nonexistent/fixture");
        let mut replies = admission();
        replies.extend([ok(), ok(), ok()]);
        let mut mock = Mock::new(replies).await;
        start_with(&mock.pool, &effective, path, false, false, command)
            .await
            .unwrap();
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        let done = mock
            .event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        assert_eq!(done["status"], "completed");
        assert_eq!(done["result"], json!({"preserved":true}));
        assert!(!done.to_string().contains("fixture-snapshot-secret"));
        released(job).await;

        // Each job checkpoints to its own file under a writable state folder. The
        // daemon's working directory is `/`, read-only under the system unit, so
        // the CLI's relative default failed every job with a failed file (s19).
        let state = tempfile::tempdir().unwrap();
        let mut stateful = config.clone();
        stateful.batch_processing.state_dir = Some(state.path().join("hades"));
        let command = python(
            "import json,os,sys\nfd=int(sys.argv[sys.argv.index('--resolved-config-fd')+1])\ns=json.loads(os.pread(fd,65536,0))\np=s['config']['batch_processing']['state_file']\nos.makedirs(os.path.dirname(p),exist_ok=True)\nopen(p,'w').write('{}')\nprint(json.dumps({'state_file':p}))",
        );
        let mut replies = admission();
        replies.extend([ok(), ok(), ok()]);
        let mut mock = Mock::new(replies).await;
        start_with(&mock.pool, &stateful, path, false, false, command)
            .await
            .unwrap();
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        let done = mock
            .event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        let expected = state
            .path()
            .join("hades")
            .join(format!("ingest-{job}.json"));
        assert_eq!(done["status"], "completed", "{done}");
        assert_eq!(done["result"]["state_file"], expected.to_str().unwrap());
        assert!(!expected.exists(), "the job's state file outlives the job");
        released(job).await;

        // A failed spawn receives a terminal record before returning its error.
        let mut replies = admission();
        replies.extend([ok(), ok()]);
        let mut mock = Mock::new(replies).await;
        let error = start_with(
            &mock.pool,
            &config,
            path,
            false,
            false,
            tokio::process::Command::new(root.path().join("missing-executable")),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("failed to spawn"));
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        assert_eq!(
            mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
                .await["status"],
            "failed"
        );
        released(job).await;
        assert!(mock.events.try_recv().is_err());

        // Lost PID persistence stops/reaps the actual private child before the
        // failure record or caller error; it does not return a running job.
        let mut replies = admission();
        replies.extend([ok(), unavailable(), ok()]);
        let mut mock = Mock::new(replies).await;
        assert!(
            start_with(
                &mock.pool,
                &config,
                path,
                false,
                false,
                python("import time;time.sleep(10)")
            )
            .await
            .unwrap_err()
            .to_string()
            .contains("running state not confirmed")
        );
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        let running = mock
            .event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        let pid = running["pid"].as_u64().unwrap() as i32;
        // SAFETY: signal zero only inspects the recorded private child.
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        assert_eq!(
            mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
                .await["status"],
            "failed"
        );
        released(job).await;

        // Completion retries are bounded; a stale row then reports unknown
        // ownership even when its numeric PID happens to be a live process.
        let mut replies = admission();
        replies.extend([ok(), ok(), unavailable(), unavailable(), unavailable()]);
        let mut mock = Mock::new(replies).await;
        let started = start_with(
            &mock.pool,
            &config,
            path,
            false,
            false,
            python("print('{}')"),
        )
        .await
        .unwrap();
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        for _ in 0..3 {
            assert_eq!(
                mock.event(&format!("PATCH document/{COLLECTION}/{job}"))
                    .await["status"],
                "completed"
            );
        }
        released(job).await;
        assert!(mock.events.try_recv().is_err());
        let mut stale = row.clone();
        stale["status"] = json!("running");
        stale["pid"] = json!(std::process::id());
        let mut reader =
            Mock::new(vec![Reply::page(stale.clone()), Reply::page(stale.clone())]).await;
        let result = status(&reader.pool, started["job_id"].as_str().unwrap())
            .await
            .unwrap();
        assert_eq!(result["status"], "recovery_required");
        assert_eq!(result["recorded_status"], "running");
        assert_eq!(result["owned_by_service"], false);
        reader
            .event(&format!("GET document/{COLLECTION}/{job}"))
            .await;
        reader
            .event(&format!("GET document/{COLLECTION}/{job}"))
            .await;
        assert!(reader.events.try_recv().is_err());

        // A delayed running snapshot must not override the terminal state
        // persisted before the owner released its reservation.
        let terminal = json!({"_key":job,"owner_instance":super::super::instance(),
            "status":"completed","result":{"success":true}});
        let mut reader = Mock::new(vec![Reply::page(stale), Reply::page(terminal.clone())]).await;
        assert_eq!(status(&reader.pool, job).await.unwrap(), terminal);
        for _ in 0..2 {
            reader
                .event(&format!("GET document/{COLLECTION}/{job}"))
                .await;
        }
        assert!(reader.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancelled_startup_finishes_its_record_without_spawning() {
        let _test = super::super::TEST_LOCK.lock().await;
        let root = tempfile::tempdir().unwrap();
        let marker = root.path().join("must-not-exist");
        let gate = Arc::new(Notify::new());
        let mut replies = admission();
        replies.extend([Reply::blocked(json!({}), gate.clone()), ok()]);
        let mut mock = Mock::new(replies).await;
        let pool = mock.pool.clone();
        let path = root.path().to_owned();
        let command = python(&format!(
            "from pathlib import Path;Path({:?}).touch()",
            marker.to_str().unwrap()
        ));
        let task = tokio::spawn(async move {
            start_with(
                &pool,
                &HadesConfig::with_database("fixture"),
                path.to_str().unwrap(),
                false,
                false,
                command,
            )
            .await
        });
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(super::super::owns("fixture", job));
        gate.notify_one();
        let finished = mock
            .event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        assert_eq!(finished["status"], "failed");
        assert!(
            finished["detail"]
                .as_str()
                .unwrap()
                .contains("before child startup")
        );
        released(job).await;
        assert!(!marker.exists());
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn unconfirmed_insert_and_unowned_records_do_not_spawn() {
        let _test = super::super::TEST_LOCK.lock().await;
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_str().unwrap();
        let marker = root.path().join("must-not-exist");
        let script = format!(
            "from pathlib import Path;Path({:?}).touch()",
            marker.to_str().unwrap()
        );
        let config = HadesConfig::with_database("fixture");
        let mut replies = admission();
        replies.extend([unavailable(), ok()]);
        let mut mock = Mock::new(replies).await;
        assert!(
            start_with(&mock.pool, &config, path, false, false, python(&script))
                .await
                .unwrap_err()
                .to_string()
                .contains("failed to confirm")
        );
        let row = inserted(&mut mock).await;
        let job = row["_key"].as_str().unwrap();
        let failure = mock
            .event(&format!("PATCH document/{COLLECTION}/{job}"))
            .await;
        assert_eq!(failure["status"], "failed");
        assert!(
            failure["detail"]
                .as_str()
                .unwrap()
                .contains("child not started")
        );
        released(job).await;
        assert!(!marker.exists());

        // An old owner and a current-instance row whose owner has finished
        // both block admission. PID presence is deliberately not consulted.
        for current_owner in [false, true] {
            let mut mock = Mock::new(vec![
                ok(),
                Reply::page(
                    json!({"result":[{"key":job,"current_owner":current_owner}],"hasMore":false}),
                ),
            ])
            .await;
            assert!(
                start_with(&mock.pool, &config, path, false, false, python(&script))
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("not owned")
            );
            mock.event("POST collection").await;
            mock.event("POST cursor").await;
            assert!(mock.events.try_recv().is_err());
            assert!(!marker.exists());
        }

        let mut mock = Mock::new(vec![]).await;
        for invalid in ["../other", "", "abc", "0123456789abcde/"] {
            assert!(matches!(
                status(&mock.pool, invalid).await,
                Err(HandlerError::InvalidParameter { .. })
            ));
        }
        // A UTF-8 symlink can resolve to a non-UTF-8 directory. Reject it
        // before serializing the job row or issuing any database request.
        use std::os::unix::ffi::OsStringExt;
        let native = root
            .path()
            .join(std::ffi::OsString::from_vec(vec![b'x', 0xff]));
        std::fs::create_dir(&native).unwrap();
        let alias = root.path().join("native-alias");
        std::os::unix::fs::symlink(&native, &alias).unwrap();
        assert!(matches!(
            start_with(
                &mock.pool,
                &config,
                alias.to_str().unwrap(),
                false,
                false,
                python(&script)
            )
            .await,
            Err(HandlerError::InvalidParameter { .. })
        ));
        assert!(mock.events.try_recv().is_err());
    }
    fn child_output(code: i32, stderr: &str) -> super::super::process::Output {
        use std::os::unix::process::ExitStatusExt;
        super::super::process::Output {
            status: std::process::ExitStatus::from_raw(code << 8),
            stdout: Vec::new(),
            stderr_tail: stderr.as_bytes().to_vec(),
            stderr_bytes: stderr.len() as u64,
        }
    }

    #[test]
    fn ingest_outcome_stores_error_code_from_stderr_tail() {
        let refused = outcome(child_output(
            1,
            "INFO starting\nerror_code: PROXY_REFUSED\nthe read-write proxy refused POST /x: no\n",
        ));
        assert_eq!(refused["status"], "failed");
        assert_eq!(refused["error_code"], "PROXY_REFUSED");

        let down = outcome(child_output(
            1,
            "error_code: DATABASE_UNAVAILABLE\nsocket missing\n",
        ));
        assert_eq!(down["error_code"], "DATABASE_UNAVAILABLE");

        let plain = outcome(child_output(1, "something else failed\n"));
        assert_eq!(plain["status"], "failed");
        assert!(plain["error_code"].is_null(), "{plain}");

        // A success never carries a code, even if the tail mentions one.
        let mut finished = child_output(0, "error_code: PROXY_REFUSED\n");
        finished.stdout = b"{}".to_vec();
        let ok = outcome(finished);
        assert_eq!(ok["status"], "completed");
        assert!(ok["error_code"].is_null(), "{ok}");
    }

    #[test]
    fn ingest_outcome_is_partial_only_when_the_child_says_so() {
        // Some files stored and some failed: the child still exits non-zero
        // (#166), and its envelope names the run partial (s19).
        let mut some = child_output(1, "Error: 1 of 12 items failed\n");
        some.stdout = br#"{"success":false,"data":{"outcome":"partial"}}"#.to_vec();
        let partial = outcome(some);
        assert_eq!(partial["status"], "partial", "{partial}");
        assert!(partial["detail"].as_str().unwrap().contains("1 of 12"));
        assert_eq!(partial["result"]["data"]["outcome"], "partial");

        let mut none = child_output(1, "Error: 12 of 12 items failed\n");
        none.stdout = br#"{"success":false,"data":{"outcome":"failed"}}"#.to_vec();
        assert_eq!(outcome(none)["status"], "failed");
    }
}

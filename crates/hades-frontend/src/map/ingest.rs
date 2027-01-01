//! Reading the chosen files into the graph (g13 step 3).
//!
//! The backend does the work in a job of its own. This program starts it, asks how
//! far it is, and starts the next one while files are left. When the program ends,
//! the job goes on.

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::time::Instant;

use super::open::{Gate, path_of};
use super::run::{MapBackend, read_whole_map};
use super::settings::Settings;
use super::walk::Walk;
use super::wire::entries_by_key;
use crate::mcp_client::{TRANSPORT, ToolError};

/// How long to wait between two questions, in the first minute of a job and after it.
const SOON: Duration = Duration::from_secs(2);
const LATER: Duration = Duration::from_secs(10);
const FIRST: Duration = Duration::from_secs(60);

/// How many answers in a row may fail to come. The one after them ends the program.
const MAX_LOST: u32 = 5;

/// What the jobs of one run did. It goes to stdout under `read`.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct ReadSummary {
    /// How many jobs ran, one after the other.
    pub rounds: u64,
    pub documents: Half,
    pub code: Half,
    /// Copies of files that are no longer chosen, which a job removes first.
    pub copies_removed: u64,
    /// Chosen files that were taken back, left out or changed while a job ran.
    pub not_read: u64,
    pub drifted: u64,
    /// What the settings had made private or closed, and a job removed at its end.
    pub withheld: Withheld,
    /// Of the last job: whether what somebody wrote about a removed file may still hold a
    /// part of its name.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub names_left: bool,
    /// Of the last job: files whose copy the backend does not hold.
    pub needs_bytes: u64,
    /// Of the last job: files that still wait to be read.
    pub left: u64,
    /// The files that no job could read. Their list can be shorter than the number.
    pub failed_total: u64,
    pub failed: Vec<Failed>,
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Half {
    pub read: u64,
    /// The graph held just this content already, and nothing was embedded.
    pub unchanged: u64,
}

#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Withheld {
    pub readings: u64,
    pub links_cut: u64,
}

/// A file that was not read, by the key of its row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Failed {
    pub key: String,
    pub reason: String,
    #[serde(default)]
    pub detail: String,
    /// Its place below the mapped folder, which only this computer adds. Absent when
    /// this run did not walk the file, or the settings keep its name here now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<String>,
}

impl ReadSummary {
    /// Whether every chosen file that the backend can read is read now.
    pub fn is_whole(&self) -> bool {
        self.failed_total == 0 && self.left == 0
    }
}

/// What a job says of itself at its end.
#[derive(Deserialize)]
struct Report {
    copies_removed: u64,
    documents: Half,
    code: Half,
    needs_bytes: u64,
    left: u64,
    drifted: u64,
    withheld: Withheld,
    #[serde(default)]
    names_left: bool,
    #[serde(default)]
    not_read: Vec<Value>,
    failed: Vec<Failed>,
    failed_total: u64,
}

/// What a read would take, in the backend's own numbers. It starts nothing.
pub async fn would_read<B: MapBackend>(backend: &B, again: Option<&str>) -> anyhow::Result<Value> {
    let mut reply = backend
        .ingest(request(true, again))
        .await
        .context("home_ingest")?;
    let counts = reply["counts"].take();
    anyhow::ensure!(counts.is_object(), other_shape("home_ingest"));
    Ok(counts)
}

/// The arguments of one `home_ingest`.
fn request(dry_run: bool, again: Option<&str>) -> Value {
    let mut arguments = json!({"dry_run": dry_run});
    if let Some(older_than) = again {
        arguments["older_than"] = json!(older_than);
    }
    arguments
}

fn other_shape(tool: &str) -> String {
    format!("the answer of {tool} has another shape than this program reads")
}

/// Reads until no chosen file is left, one job after the other.
///
/// `again` is a time, and every reading from before it is made again. It is one time
/// for the whole run, so that no job takes up what the one before it has read.
/// `tell` gets a line for the person when a job starts.
///
/// `after_job` gets what is done in all when a job ends. `summary` holds what was done
/// also when this ends with an error.
pub async fn read<B: MapBackend>(
    backend: &B,
    again: Option<&str>,
    tell: &dyn Fn(&str),
    after_job: &dyn Fn(&ReadSummary),
    summary: &mut ReadSummary,
) -> anyhow::Result<()> {
    let mut failed: HashMap<String, Failed> = HashMap::new();
    let mut before = None;
    loop {
        let reply = backend
            .ingest(request(false, again))
            .await
            .context("home_ingest")?;
        let Some(job) = reply["job_id"].as_str() else {
            let nothing = reply["status"] == "nothing_to_read";
            anyhow::ensure!(nothing, other_shape("home_ingest"));
            return Ok(());
        };
        tell(&format!(
            "The backend reads the chosen files as job {job}. It goes on with it when this \
             program ends."
        ));
        let report = finished(backend, job).await?;
        summary.rounds += 1;
        summary.copies_removed += report.copies_removed;
        for (sum, half) in [
            (&mut summary.documents, &report.documents),
            (&mut summary.code, &report.code),
        ] {
            sum.read += half.read;
            sum.unchanged += half.unchanged;
        }
        summary.withheld.readings += report.withheld.readings;
        summary.withheld.links_cut += report.withheld.links_cut;
        summary.names_left = report.names_left;
        summary.drifted += report.drifted;
        summary.not_read += report.not_read.len() as u64;
        summary.needs_bytes = report.needs_bytes;
        summary.left = report.left;
        // Each job names all files that fail now, so one that it does not name was read
        // since. A list that was cut cannot say that.
        if report.failed.len() as u64 == report.failed_total {
            failed.clear();
        }
        for file in report.failed {
            failed.insert(file.key.clone(), file);
        }
        summary.failed = failed.values().cloned().collect();
        summary.failed.sort_by(|a, b| a.key.cmp(&b.key));
        summary.failed_total = report.failed_total.max(failed.len() as u64);
        after_job(summary);

        let halves = [&report.documents, &report.code];
        let any = halves.iter().any(|half| half.read + half.unchanged > 0);
        // The second check is for a clock here that runs ahead of the backend's: with
        // `again` each job would then take up the same files.
        let fewer = before.is_none_or(|before| report.left < before);
        if report.left == 0 || !any || !fewer {
            return Ok(());
        }
        before = Some(report.left);
    }
}

/// Waits for the end of a job, and gives its report.
async fn finished<B: MapBackend>(backend: &B, job: &str) -> anyhow::Result<Report> {
    let began = Instant::now();
    let mut lost = 0;
    loop {
        let wait = match began.elapsed() < FIRST {
            true => SOON,
            false => LATER,
        };
        tokio::time::sleep(wait).await;
        let status = match backend.job(job).await {
            Ok(status) => status,
            Err(error) if passes(&error) && lost < MAX_LOST => {
                lost += 1;
                continue;
            }
            Err(error) => {
                return Err(anyhow::Error::new(error).context(format!(
                    "ingest_status of job {job}, which may still be running on the backend"
                )));
            }
        };
        lost = 0;
        match status["status"].as_str() {
            Some("starting" | "running") => {}
            // A job that failed on some of its files has a report all the same.
            Some(word @ ("completed" | "partial" | "failed" | "recovery_required")) => {
                let report = Report::deserialize(&status["result"]["data"]);
                return report.ok().with_context(|| {
                    let part = |field: &str| status[field].as_str().unwrap_or("none").to_owned();
                    format!(
                        "job {job} ended as {word} without a report. Its error code: {}. Its \
                         last words: {}",
                        part("error_code"),
                        part("detail")
                    )
                });
            }
            _ => anyhow::bail!(other_shape("ingest_status")),
        }
    }
}

/// Whether the same question can go well a moment later.
fn passes(error: &ToolError) -> bool {
    matches!(
        error.code.as_str(),
        TRANSPORT | "MCP_BUSY" | "DATABASE_UNAVAILABLE"
    )
}

/// Adds the place of each failed file. The backend knows the file by its key, and
/// this computer knows where it is.
///
/// The settings are read again first: a file whose name they keep here now is not
/// named. When they are in doubt, none is.
pub async fn name_the_failed<B: MapBackend>(
    backend: &B,
    root: &Path,
    walk: &Walk,
    settings: &dyn Fn() -> anyhow::Result<Settings>,
    summary: &mut ReadSummary,
) -> anyhow::Result<()> {
    if summary.failed.is_empty() {
        return Ok(());
    }
    let stored = read_whole_map(backend).await?;
    let entries = entries_by_key(walk, &stored);
    let gate = Gate::new(root, walk, settings)?;
    gate.read_settings()?;
    for file in &mut summary.failed {
        let entry = entries.get(&file.key);
        let entry = entry.filter(|entry| gate.may_be_named(**entry));
        file.place = entry.map(|entry| path_of(walk, *entry));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::run::tests::{InMemory, map};
    use super::super::run::{self, Asked};
    use super::super::testing::put;
    use super::super::upload::{UploadSummary, upload};
    use super::super::walk::walk_for_tests;
    use super::*;

    const JOB: &str = "7d1f0b6c2a9e4d58b3c7e1f5a8d20694";

    fn started() -> Result<Value, ToolError> {
        Ok(
            json!({"job_id": JOB, "status": "running", "database": "alpha_kb",
                  "poll": "ingest_status"}),
        )
    }

    fn error(code: &str, message: &str) -> ToolError {
        ToolError {
            code: code.into(),
            message: message.into(),
        }
    }

    /// The end of a job that read this many documents.
    fn ended(read: u64, left: u64, failed: &[&str]) -> Result<Value, ToolError> {
        let status = if failed.is_empty() {
            "completed"
        } else {
            "partial"
        };
        let files: Vec<Value> = failed
            .iter()
            .map(|key| json!({"key": key, "reason": "not_utf8", "detail": "it is not text"}))
            .collect();
        Ok(
            json!({"_key": JOB, "status": status, "result": {"success": failed.is_empty(), "data": {
            "outcome": status, "copies_removed": 1, "analyzers": "in_process",
            "documents": {"read": read, "unchanged": 0, "failed": failed.len()},
            "code": {"roots": 0, "read": 0, "unchanged": 0, "failed": 0},
            "needs_bytes": 0, "left": left, "drifted": 0, "kept_for_links": 0,
            "withheld": {"readings": 0, "links_cut": 0}, "not_read": [],
            "failed": files, "failed_total": failed.len()}}}),
        )
    }

    fn running() -> Result<Value, ToolError> {
        Ok(json!({"_key": JOB, "status": "running", "result": null}))
    }

    /// A backend with these answers of `home_ingest` and of `ingest_status`.
    fn backend(
        starts: Vec<Result<Value, ToolError>>,
        jobs: Vec<Result<Value, ToolError>>,
    ) -> InMemory {
        let backend = InMemory::new();
        *backend.ingest_replies.borrow_mut() = starts.into();
        *backend.jobs.borrow_mut() = jobs.into();
        backend
    }

    async fn rounds(backend: &InMemory, again: Option<&str>) -> (ReadSummary, anyhow::Result<()>) {
        let mut summary = ReadSummary::default();
        let told = read(backend, again, &|_| {}, &|_| {}, &mut summary).await;
        (summary, told)
    }

    /// Map pass, upload and read of one chosen file, as the command makes them.
    async fn whole(backend: &InMemory, root: &Path) -> anyhow::Result<ReadSummary> {
        let now = || Ok(Settings::default());
        map(backend, root).await;
        backend.set_upload("a.md", "wanted");
        backend.log.borrow_mut().clear();
        let walk = walk_for_tests(root, &Settings::default()).unwrap();
        let mut sent = UploadSummary::after(map(backend, root).await);
        upload(backend, root, &walk, &now, &mut sent).await?;
        let mut summary = ReadSummary::default();
        read(backend, None, &|_| {}, &|_| {}, &mut summary).await?;
        name_the_failed(backend, root, &walk, &now, &mut summary).await?;
        Ok(summary)
    }

    #[tokio::test(start_paused = true)]
    async fn the_loop_is_map_upload_start_and_poll() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "text");
        let backend = backend(vec![started()], vec![running(), ended(1, 0, &[])]);
        let summary = whole(&backend, dir.path()).await.unwrap();
        assert_eq!(summary.documents.read, 1);
        assert!(summary.is_whole());
        assert_eq!(
            *backend.log.borrow(),
            [
                "home_list",
                "home_list",
                "home_list chosen",
                "home_put",
                "home_ingest",
                "ingest_status",
                "ingest_status"
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_waits_are_short_in_the_first_minute_only() {
        let mut jobs: Vec<_> = (0..32).map(|_| running()).collect();
        jobs.push(ended(1, 0, &[]));
        let backend = backend(vec![started()], jobs);
        let began = Instant::now();
        rounds(&backend, None).await.1.unwrap();
        // 30 waits of 2 seconds reach the minute, and 3 of 10 seconds follow.
        assert_eq!(began.elapsed().as_secs(), 90);
    }

    #[tokio::test(start_paused = true)]
    async fn the_next_round_starts_while_files_are_left() {
        let jobs = vec![ended(20, 7, &[]), ended(7, 0, &[])];
        let backend = backend(vec![started(), started()], jobs);
        let (summary, told) = rounds(&backend, None).await;
        told.unwrap();
        assert_eq!((summary.rounds, summary.documents.read), (2, 27));
        assert_eq!((summary.left, summary.copies_removed), (0, 2));
        assert_eq!(backend.ingests.borrow().len(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_round_that_reads_nothing_is_the_last() {
        let backend = backend(vec![started()], vec![ended(0, 7, &["k"])]);
        let (summary, told) = rounds(&backend, None).await;
        told.unwrap();
        assert_eq!((summary.rounds, summary.left), (1, 7));
        assert!(!summary.is_whole());

        // Nor does one follow another that left as many files.
        let same = self::backend(
            vec![started(), started()],
            vec![ended(5, 7, &[]), ended(5, 7, &[])],
        );
        assert_eq!(rounds(&same, None).await.0.rounds, 2);

        // Nothing was there to begin with.
        let none = json!({"job_id": null, "status": "nothing_to_read", "database": "alpha_kb"});
        let empty = self::backend(vec![Ok(none)], vec![]);
        let (summary, told) = rounds(&empty, None).await;
        told.unwrap();
        assert_eq!(summary, ReadSummary::default());
    }

    #[tokio::test(start_paused = true)]
    async fn again_names_one_time_in_every_round() {
        let jobs = vec![ended(20, 7, &[]), ended(7, 0, &[])];
        let backend = backend(vec![started(), started()], jobs);
        let time = "2026-12-24T10:11:12.123456789Z";
        rounds(&backend, Some(time)).await.1.unwrap();
        let call = json!({"dry_run": false, "older_than": time});
        assert_eq!(*backend.ingests.borrow(), [call.clone(), call]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_file_is_named_by_its_place_and_ends_with_code_1() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "text");
        put(dir.path(), "diary/b.md", "text");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        let keys = ["a.md", "diary/b.md"].map(|path| backend.model.borrow().key(path));
        let failed = [keys[0].as_str(), keys[1].as_str()];
        backend.ingest_replies.borrow_mut().push_back(started());
        // The first round fails on it too, and it is one file.
        backend.ingest_replies.borrow_mut().push_back(started());
        backend
            .jobs
            .borrow_mut()
            .push_back(ended(3, 1, &failed[..1]));
        backend.jobs.borrow_mut().push_back(ended(1, 0, &failed));
        let (mut summary, told) = rounds(&backend, None).await;
        told.unwrap();
        assert_eq!((summary.failed_total, summary.failed.len()), (2, 2));
        // What the exit code is made of.
        assert!(!summary.is_whole());

        // The folder became private while the job ran, so its file gets no name.
        let private = || {
            Ok(Settings {
                private: vec!["diary".into()],
                ..Settings::default()
            })
        };
        let walk = walk_for_tests(dir.path(), &Settings::default()).unwrap();
        name_the_failed(&backend, dir.path(), &walk, &private, &mut summary)
            .await
            .unwrap();
        let mut places: Vec<_> = summary.failed.iter().map(|f| f.place.as_deref()).collect();
        places.sort_unstable();
        assert_eq!(places, [None, Some("a.md")]);
        assert!(!serde_json::to_string(&summary).unwrap().contains("diary"));
    }

    /// Its copy got other bytes between two jobs, and the second job read it.
    #[tokio::test(start_paused = true)]
    async fn a_file_that_a_later_job_reads_is_not_failed_any_more() {
        let two = || vec![started(), started()];
        let backend = backend(two(), vec![ended(3, 1, &["k", "m"]), ended(1, 0, &["m"])]);
        let (summary, told) = rounds(&backend, None).await;
        told.unwrap();
        let keys: Vec<&str> = summary.failed.iter().map(|file| &*file.key).collect();
        assert_eq!((summary.failed_total, keys), (1, vec!["m"]));

        let backend = self::backend(two(), vec![ended(3, 1, &["k"]), ended(1, 0, &[])]);
        assert!(rounds(&backend, None).await.0.is_whole());

        // A list that was cut does not say that the others were read.
        let mut cut = ended(1, 0, &["m"]).unwrap();
        cut["result"]["data"]["failed_total"] = json!(2);
        let backend = self::backend(two(), vec![ended(3, 1, &["k", "m"]), Ok(cut)]);
        let summary = rounds(&backend, None).await.0;
        assert_eq!((summary.failed_total, summary.failed.len()), (2, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn a_lost_poll_is_asked_again_and_the_sixth_failure_names_the_job() {
        let lost = || Err(error(TRANSPORT, "no route"));
        // Five, an answer, and five again: the count starts anew.
        let mut jobs: Vec<_> = (0..5).map(|_| lost()).collect();
        jobs.push(running());
        jobs.extend((0..5).map(|_| lost()));
        jobs.push(ended(1, 0, &[]));
        let backend = self::backend(vec![started()], jobs);
        rounds(&backend, None).await.1.unwrap();

        let backend = self::backend(vec![started()], (0..9).map(|_| lost()).collect());
        let told = format!("{:#}", rounds(&backend, None).await.1.unwrap_err());
        assert!(told.contains(JOB) && told.contains("no route"), "{told}");
        assert_eq!(backend.jobs.borrow().len(), 3, "six were asked");

        // Another refusal does not pass.
        let refused = Err(error("ACCESS_DENIED", "no"));
        let backend = self::backend(vec![started()], vec![refused]);
        let told = format!("{:#}", rounds(&backend, None).await.1.unwrap_err());
        assert!(told.contains("ACCESS_DENIED: no"), "{told}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_job_without_a_report_is_told_with_its_last_words() {
        let died = json!({"_key": JOB, "status": "failed", "error_code": "CONFIG_ERROR",
                          "detail": "no embedder", "result": null});
        let backend = backend(vec![started()], vec![Ok(died)]);
        let told = rounds(&backend, None).await.1.unwrap_err().to_string();
        for part in [JOB, "failed", "CONFIG_ERROR", "no embedder"] {
            assert!(told.contains(part), "{told}");
        }
    }

    #[tokio::test]
    async fn a_busy_backend_stops_the_run_with_its_text() {
        let busy = Err(error("READ_REFUSED", "busy: a read is running"));
        let backend = backend(vec![busy], vec![]);
        let told = format!("{:#}", rounds(&backend, None).await.1.unwrap_err());
        assert_eq!(told, "home_ingest: READ_REFUSED: busy: a read is running");
    }

    #[tokio::test]
    async fn a_full_quota_starts_no_read() {
        for reason in ["quota: the folder is full", "no_space: the disk is full"] {
            let dir = tempfile::tempdir().unwrap();
            put(dir.path(), "a.md", "text");
            let backend = backend(vec![started()], vec![]);
            let refused = error("UPLOAD_REFUSED", reason);
            backend.answers.borrow_mut().push_back(Some(refused));
            let told = whole(&backend, dir.path()).await.unwrap_err();
            assert!(format!("{told:#}").contains(reason), "{told:#}");
            assert!(backend.ingests.borrow().is_empty());
        }
    }

    #[tokio::test]
    async fn a_dry_run_sends_no_bytes_and_starts_no_job() {
        let reply: Value = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/ingest_dry_reply.json"
        ))
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a.md", "text");
        let backend = backend(vec![Ok(reply.clone())], vec![]);
        map(&backend, dir.path()).await;
        backend.set_upload("a.md", "wanted");
        // A change that a real run would send.
        put(dir.path(), "b.md", "text");
        backend.log.borrow_mut().clear();

        let now = || Ok(Settings::default());
        let walk = walk_for_tests(dir.path(), &Settings::default()).unwrap();
        let dry = Asked {
            dry_run: true,
            ..Asked::default()
        };
        let pass = run::run(&backend, &walk, &Settings::default(), dry).await;
        let mut sent = UploadSummary::after(pass.unwrap());
        upload(&backend, dir.path(), &walk, &now, &mut sent)
            .await
            .unwrap();
        assert_eq!(sent.would_send.unwrap().files, 1);
        let counts = would_read(&backend, None).await.unwrap();
        assert_eq!(counts, reply["counts"]);
        assert_eq!(*backend.ingests.borrow(), [json!({"dry_run": true})]);
        assert_eq!(
            *backend.log.borrow(),
            ["home_list", "home_list", "home_list chosen", "home_ingest"]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_requests_match_the_fixtures() {
        let fixture = |text: &str| -> Value { serde_json::from_str(text).unwrap() };
        let call = fixture(include_str!(
            "../../../hades-core/testdata/home/ingest_call.json"
        ));
        let time = call["older_than"].as_str().unwrap();
        assert_eq!(request(false, Some(time)), call);

        let start = fixture(include_str!(
            "../../../hades-core/testdata/home/ingest_reply.json"
        ));
        let status = fixture(include_str!(
            "../../../hades-core/testdata/home/ingest_status_reply.json"
        ));
        let backend = backend(
            vec![Ok(start.clone()), Ok(start.clone())],
            vec![Ok(status.clone()), Ok(status)],
        );
        let (summary, told) = rounds(&backend, None).await;
        told.unwrap();
        assert_eq!(
            *backend.asked.borrow(),
            [start["job_id"].as_str().unwrap(); 2]
        );
        assert_eq!((summary.documents.read, summary.code.read), (4, 2));
        assert_eq!((summary.left, summary.not_read), (3, 2));
        assert_eq!((summary.failed_total, summary.failed.len()), (1, 1));
        assert_eq!(summary.failed[0].reason, "not_utf8");
    }
}

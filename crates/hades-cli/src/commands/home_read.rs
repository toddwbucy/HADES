//! The child that reads the chosen files of one user's home map (g13 step 3).
//!
//! The daemon starts it, and only a sealed snapshot tells it what to read. It holds
//! the user's read lock for its whole life. For each file it says on the reading edge
//! what it is about to store, stores it, and records it, so a kill at any moment
//! leaves nothing that the file does not lead to.
//!
//! Its envelope is kept in the job's row, which the user's agents can read and which
//! stays when a file is made private later. So it names a file by its key alone, and
//! an error text has the file's place taken out.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};

use hades_core::HadesConfig;
use hades_core::db::query::{self, FoldLimits};
use hades_core::db::{ArangoPool, collections::CODEBASE};
use hades_core::home::files::MapKey;
use hades_core::home::links::{self, Leaving, TakenOut};
use hades_core::home::reading::{
    self, CodeRoot, MAX_FAILED, NotRead, Reading, Recorded, ToRead, Unreadable,
};
use hades_core::home::view::{CodeBase, Linked, ReadLock, View, Wanted};
use hades_core::home::{self, HomeRead};
use hades_core::source_git;

use super::codebase_ingest::{self, CodeSource, HomeFile, HomeSource};
use super::ingest::{IngestFailure, KeyedDocument, KeyedError, KeyedIngest, KeyedResult};
use super::output::{self, OutputFormat};

/// How long the child waits for the read lock. The daemon holds it for a moment when
/// it cleans up.
const LOCK_WAIT: Duration = Duration::from_secs(30);
/// Documents that get their place in the tree and their edge together. So what a
/// person takes back during a long read is not read any more, but for one group.
const DOCUMENTS_AT_ONCE: usize = 500;
/// The longest text of one failure, in characters.
const DETAIL: usize = 300;

/// Read, and print the envelope.
pub async fn run(config: &HadesConfig, read: HomeRead) -> Result<()> {
    let mut report = Report::default();
    let done = read_chosen(config, &read, &mut report).await;
    let mut data = report.data();
    if let Err(error) = &done {
        data["outcome"] = json!("failed");
        data["error"] = json!(short(&format!("{error:#}")));
        // The daemon reads the code of a proxy failure here, as `main` prints it.
        let code = error
            .chain()
            .find_map(hades_core::service::arango_code_in_chain);
        if let Some(code) = code {
            eprintln!("error_code: {code}");
        }
        eprintln!("Error: {error:#}");
    }
    let success = data["outcome"] == "completed";
    output::print_output_with_success("ingest", data, &OutputFormat::Json, success);
    if success {
        return Ok(());
    }
    // The envelope says it all, so the caller only sets the exit code.
    let failed = usize::try_from(report.failed_total).unwrap_or(usize::MAX);
    let read = usize::try_from(report.read_in_all()).unwrap_or(usize::MAX);
    let total = failed.saturating_add(read);
    Err(IngestFailure { total, failed }.into())
}

fn short(text: &str) -> String {
    text.chars().take(DETAIL).collect()
}

/// Read, unchanged and failed files.
#[derive(Debug, Default, Clone, Copy)]
struct Tally {
    read: u64,
    unchanged: u64,
    failed: u64,
}

/// What a read did.
#[derive(Debug, Default)]
struct Report {
    copies_removed: u64,
    documents: Tally,
    code: Tally,
    roots: u64,
    needs_bytes: u64,
    left: u64,
    drifted: u64,
    kept_for_links: u64,
    not_read: Vec<NotRead>,
    failed: Vec<Unreadable>,
    failed_total: u64,
    /// Readings that the user's settings took back, removed on the way.
    withheld: TakenOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Half {
    Documents,
    Code,
}

impl Report {
    fn half(&mut self, half: Half) -> &mut Tally {
        match half {
            Half::Documents => &mut self.documents,
            Half::Code => &mut self.code,
        }
    }

    fn fail(&mut self, half: Half, key: &str, reason: &'static str, detail: &str) {
        self.half(half).failed += 1;
        self.failed_total += 1;
        if self.failed.len() < MAX_FAILED {
            self.failed.push(Unreadable {
                key: key.into(),
                reason,
                detail: short(detail),
            });
        }
    }

    fn read_in_all(&self) -> u64 {
        [self.documents, self.code]
            .iter()
            .map(|half| half.read + half.unchanged)
            .sum()
    }

    fn data(&self) -> Value {
        let outcome = match (self.failed_total, self.read_in_all()) {
            (0, _) => "completed",
            (_, 0) => "failed",
            _ => "partial",
        };
        let tally = |half: Tally| json!({"read": half.read, "unchanged": half.unchanged, "failed": half.failed});
        let mut code = tally(self.code);
        code["roots"] = json!(self.roots);
        json!({
            "outcome": outcome,
            "copies_removed": self.copies_removed,
            "analyzers": "in_process",
            "documents": tally(self.documents),
            "code": code,
            "needs_bytes": self.needs_bytes,
            "left": self.left,
            "drifted": self.drifted,
            "kept_for_links": self.kept_for_links,
            "withheld": {
                "readings": self.withheld.readings, "links_cut": self.withheld.links_cut,
            },
            "not_read": self.not_read,
            "failed": self.failed,
            "failed_total": self.failed_total,
        })
    }
}

/// Take the place of a file out of an error text: the row of a job must not keep the
/// name of a file. The longest text goes first.
fn without_place(text: &str, path: &Path, place: &str) -> String {
    let path = path.to_string_lossy();
    let name = place.rsplit('/').next().unwrap_or_default();
    [path.as_ref(), place, name]
        .into_iter()
        // A shorter name is in every text by chance.
        .filter(|hidden| hidden.len() >= 3)
        .fold(text.to_owned(), |text, hidden| {
            text.replace(hidden, "the file")
        })
}

/// Work with the user's folder, which blocks.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .context("work on the user's folder ended early")?
        .context("the user's folder on the backend is not usable")
}

async fn read_chosen(config: &HadesConfig, read: &HomeRead, report: &mut Report) -> Result<()> {
    let force = read.which.older_than.is_some();
    let only = read.which.only.as_deref();

    let files = read.files.clone();
    let lock = blocking(move || files.read_lock_within(LOCK_WAIT)).await?;
    let lock =
        lock.ok_or_else(|| anyhow!("busy: a read of this user's chosen files is running"))?;
    // First of all, so that a missing service ends the read before a change.
    let keyed = Arc::new(KeyedIngest::connect(config, force).await?);
    let pool = keyed.pool();
    if let Some(binding) = &config.ingest_binding {
        binding.check(pool).await?;
    }

    let files = read.files.clone();
    let job = read.job.clone();
    let (lock, view) = blocking(move || {
        // The trees of reads that died. No other read runs.
        files.clear_views(Some(&lock))?;
        let view = files.open_view(&job)?;
        Ok((lock, view))
    })
    .await?;
    let view = Arc::new(view);

    if only.is_none() {
        report.copies_removed = home::sweep(pool, &read.files, None, None).await?;
    }
    take_back(pool, read, &lock, report).await?;
    reading::settle(pool, only).await?;
    links::purge_old(pool, only).await?;

    let plan = reading::plan(pool, &read.which, None).await?;
    report.needs_bytes = plan.counts.needs_bytes;
    report.left = plan.counts.left;
    report.not_read = plan.not_read;
    // Those that no read can take. A folder stands for all its files.
    report.failed_total = plan.counts.cannot_read;
    report.code.failed = plan.counts.cannot_read;
    report.failed = plan.failed;

    let work = Work {
        config,
        pool,
        read,
        view: &view,
        force,
    };
    for root in plan.code {
        report.roots += 1;
        work.code(root, report).await?;
    }
    for group in plan.documents.chunks(DOCUMENTS_AT_ONCE) {
        work.documents(&keyed, group, report).await?;
    }

    // What left the map meanwhile, and the old places of what moved.
    take_back(pool, read, &lock, report).await?;
    report.kept_for_links = links::purge_old(pool, only).await?;
    links::drop_empty(pool).await?;
    Ok(())
}

/// Remove the readings that the user's settings took back and nobody could remove yet,
/// and those of a first read that was cut off before its file went.
async fn take_back(
    pool: &ArangoPool,
    read: &HomeRead,
    lock: &ReadLock,
    report: &mut Report,
) -> Result<()> {
    let out = &mut report.withheld;
    links::take_out(
        pool,
        Some(&read.files),
        Some(lock),
        Leaving::AllMarked,
        None,
        out,
    )
    .await?;
    let mut unrecorded = TakenOut::default();
    links::take_out(
        pool,
        Some(&read.files),
        Some(lock),
        Leaving::Unrecorded,
        None,
        &mut unrecorded,
    )
    .await?;
    Ok(())
}

struct Work<'a> {
    config: &'a HadesConfig,
    pool: &'a ArangoPool,
    read: &'a HomeRead,
    view: &'a Arc<View>,
    force: bool,
}

/// A file that has its place in the tree.
struct Placed {
    file: ToRead,
    path: PathBuf,
}

fn key_of(file: &ToRead) -> Result<MapKey> {
    MapKey::parse(&file.key).context("a row of the map has no map key")
}

fn why_not_linked(reason: &str) -> &'static str {
    match reason {
        "name" => "its name cannot be a name on this backend",
        "too_deep" => "its place is too deep",
        "taken" => "another file has its place",
        _ => "its copy is not there. The next upload sends it again",
    }
}

fn why_refused(why: Recorded) -> (&'static str, &'static str) {
    match why {
        Recorded::TooManyOldRows => (
            "old_rows",
            "too many earlier readings of it are kept for the links that end at them",
        ),
        _ => ("left_map", "it left the home map while it was read"),
    }
}

impl Work<'_> {
    /// Give files their places. A file without one is failed, unless `half` is `None`.
    async fn place(
        &self,
        files: Vec<ToRead>,
        wanted: impl Fn(&ToRead) -> Result<Wanted>,
        half: Option<Half>,
        report: &mut Report,
    ) -> Result<Vec<Placed>> {
        let wanted = files.iter().map(wanted).collect::<Result<Vec<_>>>()?;
        let view = self.view.clone();
        let linked = blocking(move || view.link(&wanted)).await?;
        let mut placed = Vec::with_capacity(files.len());
        for (file, linked) in files.into_iter().zip(linked) {
            match (linked, half) {
                (Linked::Yes(path), _) => placed.push(Placed { file, path }),
                (Linked::No(reason), Some(half)) => {
                    report.fail(half, &file.key, reason, why_not_linked(reason));
                }
                (Linked::No(_), None) => {}
            }
        }
        Ok(placed)
    }

    fn reading(&self, file: &str, to: String, hash: String, root: Option<&str>) -> Reading {
        Reading {
            file: file.into(),
            to,
            hash,
            root: root.map(String::from),
            job: self.read.job.clone(),
        }
    }

    /// Say on the edges what is about to be stored, and leave out what may not be.
    async fn intend(
        &self,
        placed: Vec<Placed>,
        root: Option<&str>,
        half: Half,
        report: &mut Report,
    ) -> Result<Vec<Placed>> {
        let readings: Vec<Reading> = placed
            .iter()
            .map(|one| {
                let to = match root {
                    Some(root) => reading::code_id(root, &one.file.names),
                    None => reading::document_id(&one.file.key),
                };
                self.reading(&one.file.key, to, one.file.content_hash.clone(), root)
            })
            .collect();
        let refused = reading::intend(self.pool, &readings).await?;
        let mut stays = Vec::with_capacity(placed.len());
        for one in placed {
            match refused.get(&one.file.key) {
                Some(why) => {
                    let (reason, detail) = why_refused(*why);
                    report.fail(half, &one.file.key, reason, detail);
                }
                None => stays.push(one),
            }
        }
        Ok(stays)
    }

    async fn documents(
        &self,
        keyed: &Arc<KeyedIngest>,
        group: &[ToRead],
        report: &mut Report,
    ) -> Result<()> {
        let wanted = |file: &ToRead| {
            Ok(Wanted::Document {
                key: key_of(file)?,
                name: file.names.last().cloned().unwrap_or_default(),
            })
        };
        let half = Half::Documents;
        let placed = self
            .place(group.to_vec(), wanted, Some(half), report)
            .await?;
        let placed = self.intend(placed, None, half, report).await?;
        let documents = placed.iter().map(|one| KeyedDocument {
            key: one.file.key.clone(),
            path: one.path.clone(),
        });

        let (pool, job) = (self.pool.clone(), self.read.job.clone());
        let on_done = move |result: KeyedResult| {
            let (pool, job) = (pool.clone(), job.clone());
            async move {
                let Some(hash) = result.hash.clone() else {
                    return result;
                };
                let to = reading::document_id(&result.key);
                let file = result.key.clone();
                let reading = Reading {
                    file: file.clone(),
                    to,
                    hash,
                    root: None,
                    job,
                };
                match keep(&pool, reading).await {
                    Ok(recorded) => KeyedResult {
                        recorded: Some(recorded),
                        ..result
                    },
                    Err(error) => {
                        let error = Some(KeyedError::new("store", format!("{error:#}")));
                        KeyedResult { error, ..result }
                    }
                }
            }
        };
        let results = keyed
            .run(documents.collect(), self.force, on_done)
            .await
            .context("the documents could not be read")?;
        for (one, result) in placed.iter().zip(results) {
            let key = &one.file.key;
            if let Some(error) = result.error {
                let place = one.file.names.join("/");
                let detail = without_place(&error.detail, &one.path, &place);
                report.fail(half, key, error.reason, &detail);
                continue;
            }
            count(report, half, key, result.unchanged, result.recorded);
        }
        Ok(())
    }

    async fn code(&self, code: CodeRoot, report: &mut Report) -> Result<()> {
        let CodeRoot {
            root,
            files,
            context,
        } = code;
        let base = CodeBase::parse(&root).context("a code root has no map key")?;
        let wanted = |file: &ToRead| {
            Ok(Wanted::Code {
                root: base.clone(),
                names: file.names.clone(),
                key: key_of(file)?,
            })
        };
        let half = Half::Code;
        let placed = self.place(files, wanted, Some(half), report).await?;
        let context = self.place(context, wanted, None, report).await?;
        let placed = self.intend(placed, Some(&root), half, report).await?;
        if placed.is_empty() {
            return Ok(());
        }
        let home_file = |one: &Placed| HomeFile {
            path: one.path.clone(),
            key: one.file.key.clone(),
        };
        let source = CodeSource::Home(HomeSource {
            base: self.view.code_base(&base),
            namespace: root.clone(),
            files: placed.iter().map(home_file).collect(),
            context: context.iter().map(home_file).collect(),
        });
        let outcome = codebase_ingest::run_phase(
            self.config,
            source,
            None,
            false,
            &[],
            None,
            self.force,
            // The bytes that the user sent count, also when a parser takes less of them
            // than of the ones before.
            true,
            false,
            "",
            Arc::new(source_git::Batch::default()),
        )
        .await;
        let outcome = match outcome {
            Ok(outcome) => outcome,
            // One project's trouble. The others and the documents are read.
            Err(error) => {
                for one in &placed {
                    let place = one.file.names.join("/");
                    let detail = without_place(&format!("{error:#}"), &one.path, &place);
                    report.fail(half, &one.file.key, "store", &detail);
                }
                return Ok(());
            }
        };
        let stored = self.stored(&root, &placed).await?;
        for (i, one) in placed.iter().enumerate() {
            let key = &one.file.key;
            let result = &outcome.data["results"][i];
            let id = reading::code_id(&root, &one.file.names);
            let place = one.file.names.join("/");
            if result["success"] != true {
                let (reason, detail) = why_failed(result, &one.path).await;
                let detail = without_place(&detail, &one.path, &place);
                report.fail(half, key, reason, &detail);
                continue;
            }
            let Some(hash) = stored.get(&id) else {
                let detail = outcome.data["relationship_error"].as_str();
                let detail = detail.unwrap_or("its links were not stored");
                let detail = without_place(detail, &one.path, &place);
                report.fail(half, key, "store", &detail);
                continue;
            };
            let reading = self.reading(key, id, hash.clone(), Some(&root));
            let recorded = keep(self.pool, reading).await?;
            count(report, half, key, result["skipped"] == true, Some(recorded));
        }
        Ok(())
    }

    /// The hash of each of these code files that is stored whole, by its id.
    async fn stored(&self, root: &str, placed: &[Placed]) -> Result<BTreeMap<String, String>> {
        let mut stored = BTreeMap::new();
        for group in placed.chunks(500) {
            let ids: Vec<String> = group
                .iter()
                .map(|one| reading::code_id(root, &one.file.names))
                .collect();
            let aql = format!(
                "FOR f IN {} FILTER f._id IN @ids AND f.relationships_pending != true \
                   RETURN [f._id, f.content_hash]",
                CODEBASE.files
            );
            let limits = FoldLimits {
                batch_size: 500,
                response_bytes: 1024 * 1024,
                max_rows: 500,
                server_memory_bytes: 64 * 1024 * 1024,
            };
            let keep = |rows: &mut Vec<(String, String)>, row| {
                rows.push(serde_json::from_value(row).map_err(|_| {
                    hades_core::db::ArangoError::Request("a code row has no hash".into())
                })?);
                Ok(())
            };
            let bind = json!({"ids": ids});
            stored.extend(
                query::query_fold(self.pool, &aql, bind, limits, Vec::new(), keep, ()).await?,
            );
        }
        Ok(stored)
    }
}

/// Record a reading that is stored, and take it out again when its file left the map.
async fn keep(pool: &ArangoPool, reading: Reading) -> Result<Recorded> {
    let (file, id) = (reading.file.clone(), reading.to.clone());
    let recorded = reading::record(pool, reading).await?;
    if recorded == Recorded::LeftTheMap {
        links::purge_reading(pool, &file, &id, true).await?;
    }
    Ok(recorded)
}

fn count(report: &mut Report, half: Half, key: &str, unchanged: bool, recorded: Option<Recorded>) {
    if let Some(why @ (Recorded::LeftTheMap | Recorded::TooManyOldRows)) = recorded {
        let (reason, detail) = why_refused(why);
        report.fail(half, key, reason, detail);
        return;
    }
    if unchanged {
        report.half(half).unchanged += 1;
    } else {
        report.half(half).read += 1;
    }
    report.drifted += u64::from(recorded == Some(Recorded::Drifted));
}

/// Why the code phase did not take a file.
async fn why_failed(result: &Value, path: &Path) -> (&'static str, String) {
    if let Some(error) = result["embedding_error"].as_str() {
        return ("embed", error.into());
    }
    // At most 4 MiB.
    let text = tokio::fs::read(path).await;
    if text.is_ok_and(|bytes| std::str::from_utf8(&bytes).is_err()) {
        return ("not_utf8", "it is not text in UTF-8".into());
    }
    let error = result["error"].as_str().unwrap_or("it could not be stored");
    ("store", error.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_result_names_200_failures_and_counts_all() {
        let mut report = Report::default();
        for n in 0..250 {
            let key = format!("{n:032x}");
            report.fail(Half::Documents, &key, "extract", &"é".repeat(400));
        }
        let data = report.data();
        assert_eq!(data["outcome"], "failed");
        assert_eq!(data["failed"].as_array().unwrap().len(), 200);
        assert_eq!(data["failed_total"], 250);
        assert_eq!(data["documents"]["failed"], 250);
        let detail = data["failed"][0]["detail"].as_str().unwrap();
        assert_eq!(detail.chars().count(), 300);

        report.code.unchanged = 1;
        assert_eq!(report.data()["outcome"], "partial");
        assert_eq!(Report::default().data()["outcome"], "completed");
    }

    /// The row of a job stays when a file is made private later, so it has no name.
    #[test]
    fn a_failure_does_not_name_the_file() {
        let path = Path::new("/srv/files/alpha/view-1/code/k/pay/salary.py");
        for text in [
            "failed to read /srv/files/alpha/view-1/code/k/pay/salary.py: denied",
            "source changed since semantic preparation for pay/salary.py; retry ingestion",
            "salary.py: line 3",
        ] {
            let told = without_place(text, path, "pay/salary.py");
            assert!(!told.contains("salary") && !told.contains("/srv"), "{told}");
            assert!(told.contains("the file"), "{told}");
        }
    }

    /// The replies that the front end is written against.
    #[test]
    fn the_ingest_fixtures_match() {
        let status: Value = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/ingest_status_reply.json"
        ))
        .unwrap();
        let named = &status["result"]["data"];
        let mut report = Report {
            roots: 1,
            left: 3,
            ..Report::default()
        };
        report.documents.read = 2;
        report.code.read = 1;
        report.not_read.push(NotRead {
            key: named["not_read"][0]["key"].as_str().unwrap().into(),
            reason: "not_chosen",
        });
        report.fail(
            Half::Code,
            named["failed"][0]["key"].as_str().unwrap(),
            "not_utf8",
            "it is not text in UTF-8",
        );
        assert_eq!(&report.data(), named);
    }
}

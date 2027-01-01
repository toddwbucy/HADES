//! The run behind the Ingest button (g13): the map pass, the choices, the upload,
//! the read and the removal, each by the code of `map`.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use anyhow::Context;
use serde::Serialize;
use serde_json::Value;

use super::Folders;
use super::marks;
use super::plan::{self, Computed};
use super::progress;
use crate::map::forget::{self, Forgotten, Only, Reading};
use crate::map::ingest::{self, ReadSummary};
use crate::map::report;
use crate::map::run::{self as map_run, Asked, MapBackend, read_whole_map};
use crate::map::upload::{self, NotSent, UploadSummary};
use crate::map::walk::walk_under;
use crate::mcp_client::ToolError;
use crate::shutdown;

/// The most failed files that the page gets by name.
const MAX_FAILED: usize = 50;

/// What the page is told of a run.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Run {
    pub running: bool,
    /// `map`, `choose`, `send`, `read`, `remove` or `done`.
    pub part: &'static str,
    pub done: u64,
    pub total: Option<u64>,
    pub failed: Vec<Failure>,
    pub failed_total: u64,
    pub kept_for_links: u64,
    pub links_cut: u64,
    pub error: Option<String>,
    pub summary: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Failure {
    pub place: String,
    pub why: String,
}

/// The run of this viewer. At most one goes at a time.
#[derive(Default)]
pub struct Slot(Mutex<Run>);

impl Slot {
    fn held(&self) -> MutexGuard<'_, Run> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn change(&self, with: impl FnOnce(&mut Run)) {
        with(&mut self.held());
    }

    pub fn running(&self) -> bool {
        self.held().running
    }

    /// The last run, or the one that goes on, and `None` before the first.
    pub fn seen(&self) -> Option<Run> {
        let run = self.held();
        (!run.part.is_empty()).then(|| run.clone())
    }

    /// Takes the slot, in one step, and `None` when a run holds it. It goes back to
    /// what it showed unless [`Claim::keep`] says that the run started.
    pub fn claim(self: &Arc<Self>) -> Option<Claim> {
        let mut run = self.held();
        if run.running {
            return None;
        }
        let starting = Run {
            running: true,
            part: "map",
            ..Run::default()
        };
        Some(Claim {
            slot: Arc::clone(self),
            before: Some(std::mem::replace(&mut *run, starting)),
        })
    }
}

pub struct Claim {
    slot: Arc<Slot>,
    before: Option<Run>,
}

impl Claim {
    pub fn keep(mut self) {
        self.before = None;
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        if let Some(before) = self.before.take() {
            *self.slot.held() = before;
        }
    }
}

/// The endpoint, with the run's count kept, and closed once a signal asked the
/// program to end: a run stops between two requests.
struct Watched<'a, B> {
    backend: &'a B,
    slot: &'a Slot,
}

impl<B: MapBackend> Watched<'_, B> {
    fn open(&self) -> Result<(), ToolError> {
        match shutdown::is_requested() {
            false => Ok(()),
            true => Err(ToolError {
                code: "MCP_SHUTTING_DOWN".into(),
                message: "hades-viewer is stopping. The next Ingest does the rest".into(),
            }),
        }
    }

    fn count(&self, more: u64) {
        self.slot.change(|run| run.done += more);
    }
}

impl<B: MapBackend> MapBackend for Watched<'_, B> {
    async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.list(arguments).await
    }

    async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        let ops = arguments["ops"].as_array().map_or(0, Vec::len) as u64;
        let reply = self.backend.apply(arguments).await?;
        self.count(ops);
        Ok(reply)
    }

    async fn choose(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.choose(arguments).await
    }

    async fn chosen(&self, cursor: Option<String>) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.chosen(cursor).await
    }

    async fn put(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        let reply = self.backend.put(arguments).await?;
        self.count(u64::from(reply["held"] == Value::Bool(true)));
        Ok(reply)
    }

    async fn ingest(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.ingest(arguments).await
    }

    async fn job(&self, job_id: &str) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.job(job_id).await
    }

    async fn forget(&self, arguments: Value) -> Result<Value, ToolError> {
        self.open()?;
        self.backend.forget(arguments).await
    }
}

/// What the person agreed to.
#[derive(Debug, Clone, Copy, Default)]
pub struct Yes {
    pub confirmed: bool,
    pub remove_gone: bool,
    pub with_links: bool,
}

#[derive(Default)]
struct Totals {
    failed: Vec<Failure>,
    failed_total: u64,
    kept_for_links: u64,
    links_cut: u64,
    mapped: map_run::Kinds,
    read: u64,
    removed: u64,
    /// What the question said would go.
    said: u64,
    /// Of what the person agreed to: the files that were not removed.
    stayed: u64,
    /// Of the files that stay because of a link: the ones the question did not list.
    new_links: u64,
}

fn counted(number: u64, one: &str) -> String {
    match number {
        1 => format!("1 {one}"),
        _ => format!("{number} {one}s"),
    }
}

fn files(number: u64) -> String {
    counted(number, "file")
}

/// "2 folders and 1 file", without a part that is zero.
fn folders_and_files(folders: u64, files: u64) -> Option<String> {
    let parts: Vec<String> = [(folders, "folder"), (files, "file")]
        .into_iter()
        .filter(|(number, _)| *number > 0)
        .map(|(number, one)| counted(number, one))
        .collect();
    (!parts.is_empty()).then(|| parts.join(" and "))
}

/// What the run did, and why less was removed than the question said.
fn summary(totals: &Totals) -> String {
    let mut lines = Vec::new();
    let map = &totals.mapped;
    if let Some(on) = folders_and_files(map.folders_on, map.files_on) {
        lines.push(format!("Mapped {on}."));
    }
    if let Some(off) = folders_and_files(map.folders_off, map.files_off) {
        lines.push(format!("Took {off} off the map."));
    }
    if totals.read > 0 {
        lines.push(format!("Read {}.", files(totals.read)));
    }
    if totals.removed > 0 {
        lines.push(format!(
            "Removed what was read of {}.",
            files(totals.removed)
        ));
    }
    let short = totals.said.saturating_sub(totals.removed);
    if short > 0 {
        let linked = short.min(totals.new_links);
        let stayed = (short - linked).min(totals.stayed);
        let were = |number| if number == 1 { "was" } else { "were" };
        let mut why = Vec::new();
        if linked > 0 {
            let stay = if linked == 1 { "stays" } else { "stay" };
            why.push(format!("{linked} {stay} because of a link"));
        }
        if stayed > 0 {
            why.push(format!("{stayed} {} not removed", were(stayed)));
        }
        let gone = short - linked - stayed;
        if gone > 0 {
            why.push(format!("{gone} {} not there any more", were(gone)));
        }
        let last = why.pop().unwrap_or_default();
        let why = match why.is_empty() {
            true => last,
            false => format!("{}, and {last}", why.join(", ")),
        };
        lines.push(format!("The question said {}: {why}.", totals.said));
    }
    if lines.is_empty() {
        let none = match totals.failed_total {
            0 => "Nothing had to change.",
            _ => "No file was read.",
        };
        lines.push(none.into());
    }
    lines.join(" ")
}

/// Runs to the end, and leaves in the slot what happened.
pub async fn execute<B: MapBackend>(folders: Arc<Folders<B>>, computed: Computed, yes: Yes) {
    let mut totals = Totals::default();
    let told = parts(&folders, &computed, yes, &mut totals).await;
    let error = told.err().map(|error| {
        tracing::warn!("an Ingest of the folder screen stopped before its end");
        folders.safe(&format!("{error:#}"))
    });
    // The tree shows what the run left behind.
    let places = totals.failed.iter().map(|file| file.place.clone());
    folders.remember(places.collect());
    if folders.refresh().await.is_err() {
        tracing::debug!("the map could not be read again after the run");
    }
    let failed_total = totals.failed_total.max(totals.failed.len() as u64);
    totals.failed.truncate(MAX_FAILED);
    let said = summary(&totals);
    folders.slot.change(|run| {
        run.running = false;
        if error.is_none() {
            run.part = "done";
            run.summary = said;
        }
        run.error = error;
        run.failed = totals.failed;
        run.failed_total = failed_total;
        run.kept_for_links = totals.kept_for_links;
        run.links_cut = totals.links_cut;
    });
}

fn part(slot: &Slot, part: &'static str, total: Option<u64>) {
    slot.change(|run| {
        run.part = part;
        run.done = 0;
        run.total = total;
    });
}

fn note(slot: &Slot, lines: Vec<String>) {
    slot.change(|run| run.notes.extend(lines));
}

async fn parts<B: MapBackend>(
    folders: &Folders<B>,
    computed: &Computed,
    yes: Yes,
    totals: &mut Totals,
) -> anyhow::Result<()> {
    let slot: &Slot = &folders.slot;
    let backend = &Watched {
        backend: folders.backend.as_ref(),
        slot,
    };
    let home = folders.home.as_path();
    // The file was written a moment ago, so one that is gone now stops the run.
    let was_read = Cell::new(true);
    let again = || folders.settings_now(&was_read);

    part(slot, "map", Some(computed.ops));
    let settings = again()?;
    let walk = walk_under(home, &settings, folders.git)?;
    note(slot, report::notices(&walk));
    let asked = Asked {
        dry_run: false,
        allow_large_removal: yes.confirmed,
        tell: None,
        no_more_than: Some(computed.removal),
    };
    let mut mapped = map_run::run(backend, &walk, &settings, asked).await?;
    totals.links_cut += mapped.taken_back.links_cut;
    totals.removed += mapped.taken_back.readings;
    totals.mapped = std::mem::take(&mut mapped.sent.kinds);
    let mapped_left = mapped.readings_left;
    let planned = &computed.plan.remove;
    if yes.confirmed {
        totals.said += planned.unmapped + planned.not_embedded;
    }
    if yes.remove_gone {
        totals.said += planned.gone;
    }
    // The page shows the deleted files itself, and `kept` names a command for them.
    let gone = std::mem::take(&mut mapped.gone_and_read);
    note(slot, report::kept(&mapped));
    mapped.gone_and_read = gone;

    part(slot, "choose", None);
    let settings = &*settings.with_marked(&walk.marked);
    let stored = read_whole_map(backend).await?;
    let marked = plan::marked_folders(&plan::applied(&stored, &[]), settings);
    let apart: HashSet<String> = walk.marked.apart.iter().cloned().collect();
    let (choices, _) = plan::read_choices(backend).await?;
    let changes = marks::changes(&choices, &marked, &computed.marks, &apart);
    for request in choices.requests(&changes) {
        backend.choose(request).await.context("home_choose")?;
    }

    if choices.after(&changes).any_include() {
        part(slot, "send", Some(computed.plan.embed.files));
        let mut sent = UploadSummary::after(mapped);
        let told = upload::upload(backend, home, &walk, &again, &mut sent).await;
        for note in &sent.notes {
            let why = match &note.why {
                NotSent::Changed => "it changed while the run went on".to_owned(),
                NotSent::Unreadable => "it cannot be read".to_owned(),
                NotSent::Failed(why) => report::plain(why),
            };
            totals.failed.push(Failure {
                place: note.path.clone(),
                why,
            });
        }
        totals.failed_total += sent.changed + sent.unreadable + sent.failed;
        told?;

        part(slot, "read", None);
        let mut read = ReadSummary::default();
        let told = progress::read(backend, slot, &mut read).await;
        // A file that the graph held already was read all the same.
        totals.read = [&read.documents, &read.code]
            .iter()
            .map(|half| half.read + half.unchanged)
            .sum();
        totals.removed += read.withheld.readings;
        totals.links_cut += read.withheld.links_cut;
        if ingest::name_the_failed(backend, home, &walk, &again, &mut read)
            .await
            .is_err()
        {
            tracing::debug!("the files that were not read cannot be named");
        }
        for file in &read.failed {
            let why = match file.detail.as_str() {
                "" => &file.reason,
                detail => detail,
            };
            totals.failed.push(Failure {
                place: file.place.clone().unwrap_or_else(|| "a file".into()),
                why: report::plain(why),
            });
        }
        totals.failed_total += read.failed_total;
        told?;
        if read.left > 0 {
            let line = format!(
                "Still to be read: {}. Press Ingest again.",
                files(read.left)
            );
            note(slot, vec![line]);
        }
    }

    part(slot, "remove", None);
    remove(backend, computed, yes, totals, slot).await?;
    // What the backend could not yet take back is still there.
    if mapped_left {
        totals.stayed = totals.said;
    }
    Ok(())
}

const MORE_THAN_SAID: &str = "Not everything was removed, because more would have gone than \
     the question said. Look at the new line, then press Ingest again.";

/// What `home_forget` would take: by why, and by whether a link ends there. In the
/// order not chosen, not chosen and linked, gone, gone and linked.
fn groups(readings: &Forgotten) -> [u64; 4] {
    let mut groups = [0; 4];
    for reading in &readings.readings {
        groups[group(reading)] += 1;
    }
    groups
}

/// The one of [`groups`] that a reading is in.
fn group(reading: &Reading) -> usize {
    let linked = reading.links.values().any(|links| *links > 0);
    2 * usize::from(reading.why == "gone") + usize::from(linked)
}

/// Removes what the person agreed to, and nothing else.
///
/// `home_forget` takes the gone files with the ones that are not chosen, and has no
/// way to name a file. So of its four forms the one is taken that removes the most
/// of what was agreed to and nothing that was not.
async fn remove<B: MapBackend>(
    backend: &B,
    computed: &Computed,
    yes: Yes,
    totals: &mut Totals,
    slot: &Slot,
) -> anyhow::Result<()> {
    let planned = &computed.plan.remove;
    let mut dry = Forgotten::default();
    let asked = forget::Asked {
        yes: false,
        with_links: false,
        not_chosen: true,
    };
    forget::forget(backend, asked, &mut dry).await?;
    let found = groups(&dry);
    // A group whose number fits may still hold a file that the question did not
    // count, in the place of one that went away.
    let mut known = [true; 4];
    for reading in &dry.readings {
        known[group(reading)] &= computed.reviewed.contains(&reading.file);
    }
    let [unchosen, unchosen_linked, gone, gone_linked] = found;
    let linked = unchosen_linked + gone_linked;
    totals.kept_for_links = linked;
    // A group may go when the person agreed to it, and when it is not larger than
    // what the question said.
    let agreed = [
        yes.confirmed,
        yes.with_links,
        yes.remove_gone,
        yes.remove_gone && yes.with_links,
    ];
    let said = [
        unchosen <= planned.not_embedded,
        linked <= planned.linked,
        gone <= planned.gone,
        linked <= planned.linked,
    ];
    let may: [bool; 4] =
        std::array::from_fn(|at| found[at] == 0 || (agreed[at] && said[at] && known[at]));
    // The arguments not_chosen and with_links, and the groups that each takes.
    let forms = [
        (true, true, [true, true, true, true]),
        (true, false, [true, false, true, false]),
        (false, true, [false, false, true, true]),
        (false, false, [false, false, true, false]),
    ];
    let taken =
        |takes: &[bool; 4]| -> u64 { (0..4).filter(|at| takes[*at]).map(|at| found[at]).sum() };
    let form = forms
        .iter()
        .filter(|(_, _, takes)| (0..4).all(|at| !takes[at] || may[at]))
        .max_by_key(|(_, _, takes)| taken(takes))
        .filter(|(_, _, takes)| taken(takes) > 0);

    let mut removed = [false; 4];
    if let Some(&(not_chosen, with_links, takes)) = form {
        let mut told = Forgotten::default();
        let asked = forget::Asked {
            yes: true,
            with_links,
            not_chosen,
        };
        // Directly before each write the same page is listed again, and only what
        // was counted just now, and by the plan, is let go.
        let confirmed: HashSet<&str> = dry
            .readings
            .iter()
            .filter(|reading| takes[group(reading)])
            .map(|reading| reading.file.as_str())
            .collect();
        let ended = forget::forget_only(backend, asked, &confirmed, &mut told).await;
        totals.removed += told.removed;
        totals.kept_for_links = if with_links {
            told.kept_for_links
        } else {
            linked
        };
        let done = told.readings.iter().filter(|reading| reading.done);
        totals.links_cut += done.flat_map(|reading| reading.links.values()).sum::<u64>();
        removed = takes;
        if told.names_left {
            note(slot, vec![map_run::NAMES_LEFT.to_owned()]);
        }
        match ended? {
            Only::Done => {}
            Only::Stopped => {
                totals.stayed += taken(&takes).saturating_sub(told.removed);
                note(slot, vec![MORE_THAN_SAID.to_owned()]);
            }
            Only::More => note(
                slot,
                vec![
                    "A file that the question did not count was removed with the others: the \
                     marks changed while they were removed. The removal stopped there."
                        .to_owned(),
                ],
            ),
        }
    }
    totals.new_links = totals.kept_for_links.saturating_sub(planned.linked);
    // The two groups without a link.
    totals.stayed += [0, 2]
        .into_iter()
        .filter(|at| agreed[*at] && !removed[*at])
        .map(|at| found[at])
        .sum::<u64>();
    if (0..4).any(|at| found[at] > 0 && agreed[at] && !removed[at]) {
        let why = if gone + gone_linked > 0 && !yes.remove_gone {
            "Not everything was removed: the backend removes what is not embedded only together \
             with the files that are gone from your disk. Press Ingest again and tick the box for \
             those files."
        } else {
            MORE_THAN_SAID
        };
        note(slot, vec![why.to_owned()]);
    }
    Ok(())
}

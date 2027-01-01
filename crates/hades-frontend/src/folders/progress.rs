//! How far the read part of an Ingest is.
//!
//! The job of the backend says that it runs, and no more, until its end. So the files
//! that are done are counted in the map's own rows, which the backend sets one by one.
//! A file that could not be read stays as it was there, and is counted when its job
//! ends.

use std::collections::HashSet;
use std::time::Duration;

use serde::Deserialize;
use tokio::time::Instant;

use super::run::Slot;
use crate::map::ingest::{self, ReadSummary};
use crate::map::run::MapBackend;

/// The waits between two counts, which are those between two questions about a job.
const SOON: Duration = Duration::from_secs(2);
const LATER: Duration = Duration::from_secs(10);
const FIRST: Duration = Duration::from_secs(60);

/// A count that took this long is not made again before this many times as long.
const REST: u32 = 10;

#[derive(Deserialize)]
struct Page {
    rows: Vec<Row>,
    next: Option<String>,
}

#[derive(Deserialize)]
struct Row {
    #[serde(rename = "_key")]
    key: String,
    upload: String,
    state: Option<String>,
}

/// [`ingest::read`], with `done` and `total` of the run kept while it goes on. No
/// count fails the run, and none holds up its end.
pub(super) async fn read<B: MapBackend>(
    backend: &B,
    slot: &Slot,
    summary: &mut ReadSummary,
) -> anyhow::Result<()> {
    // Asked before the job starts: what waits, and what an earlier read gave up on.
    let would = ingest::would_read(backend, None).await.ok();
    let number = |name: &str| would.as_ref().and_then(|counts| counts[name].as_u64());
    let complete = would
        .as_ref()
        .is_some_and(|counts| counts["complete"] == true);
    let total = match (number("documents"), number("code_files")) {
        (Some(documents), Some(code)) if complete => Some(documents + code),
        _ => None,
    };
    let given_up = number("cannot_read").unwrap_or_default();
    let waiting = match rows(backend).await {
        Ok(rows) => rows
            .into_iter()
            .filter(|row| row.upload == "kept" && row.state.as_deref() != Some("current"))
            .map(|row| row.key)
            .collect(),
        Err(_) => HashSet::new(),
    };
    slot.change(|run| run.total = total.filter(|total| *total > 0));

    // It never goes back, and never past the total.
    let done = |now: u64| {
        slot.change(|run| run.done = run.done.max(now.min(run.total.unwrap_or(u64::MAX))));
    };
    let after_job = |summary: &ReadSummary| {
        let read = [&summary.documents, &summary.code];
        let read: u64 = read.iter().map(|half| half.read + half.unchanged).sum();
        done(read + summary.failed_total.saturating_sub(given_up));
    };
    let counting = async {
        let began = Instant::now();
        let mut took = Duration::ZERO;
        loop {
            let every = match began.elapsed() < FIRST {
                true => SOON,
                false => LATER,
            };
            tokio::time::sleep(every.max(took * REST)).await;
            let asked = Instant::now();
            let now = rows(backend).await;
            took = asked.elapsed();
            // Else the last number stays.
            if let Ok(now) = now {
                let current = now.iter().filter(|row| {
                    row.state.as_deref() == Some("current") && waiting.contains(&row.key)
                });
                done(current.count() as u64);
            }
        }
    };
    // The count is dropped where it stands as soon as the read is over.
    tokio::select! {
        told = ingest::read(backend, None, &|_| {}, &after_job, summary) => told,
        never = counting => never,
    }
}

/// The chosen rows, over every page.
async fn rows<B: MapBackend>(backend: &B) -> anyhow::Result<Vec<Row>> {
    let mut rows = Vec::new();
    let mut cursor = None;
    loop {
        let reply = backend.chosen(cursor.clone()).await?;
        let page: Page = serde_json::from_value(reply)
            // The parser's own error can repeat a name of the map.
            .map_err(|_| anyhow::anyhow!("another shape"))?;
        rows.extend(page.rows);
        if page.next.is_none() {
            return Ok(rows);
        }
        anyhow::ensure!(page.next != cursor, "the same page twice");
        cursor = page.next;
    }
}

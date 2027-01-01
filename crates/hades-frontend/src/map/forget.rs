//! Removing what was read of files that are gone (g13 step 3).
//!
//! A deleted file keeps its text in the graph until the person says otherwise, and so
//! does one that was moved to where the map does not look. Which files these are, the
//! backend says. This program shows them, and removes only with `--yes`.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::run::{MapBackend, read_whole_map};
use super::walk::join;
use super::wire::{ROOT_KEY, Stored, StoredRow};

/// What the person asked for.
#[derive(Debug, Default, Clone, Copy)]
pub struct Asked {
    pub yes: bool,
    /// Also what somebody has made a link to.
    pub with_links: bool,
    /// Also files that are there and that no choice covers.
    pub not_chosen: bool,
}

/// What a run listed or removed. It goes to stdout.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Forgotten {
    pub dry_run: bool,
    pub removed: u64,
    /// How many stay because somebody made a link to them.
    pub kept_for_links: u64,
    /// Whether what somebody wrote about a removed file may still hold a part of its name.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub names_left: bool,
    pub readings: Vec<Reading>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct Reading {
    pub file: String,
    /// The row that was read from the file, when there is one.
    pub reading: Option<String>,
    /// Empty for a file whose row left the map while its reading stayed.
    #[serde(deserialize_with = "or_empty")]
    pub name: String,
    /// Its place below the mapped folder, or its last one. Only this computer adds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<String>,
    /// `gone` or `not_chosen`.
    pub why: String,
    /// How many links end at it, by collection.
    pub links: BTreeMap<String, u64>,
    pub done: bool,
}

fn or_empty<'de, D: serde::Deserializer<'de>>(value: D) -> Result<String, D::Error> {
    Ok(Option::deserialize(value)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct Page {
    removed: u64,
    kept_for_links: u64,
    #[serde(default)]
    names_left: bool,
    next: Option<String>,
    readings: Vec<Reading>,
}

async fn page<B: MapBackend>(
    backend: &B,
    asked: Asked,
    cursor: Option<&str>,
) -> anyhow::Result<Page> {
    let reply = backend
        .forget(request(asked, cursor))
        .await
        .context("home_forget")?;
    // The parser's own error can repeat a name of the map.
    serde_json::from_value(reply)
        .ok()
        .context("the answer of home_forget has another shape than this program reads")
}

impl Forgotten {
    fn add(&mut self, page: Page, places: &HashMap<String, String>) {
        self.removed += page.removed;
        self.kept_for_links += page.kept_for_links;
        self.names_left |= page.names_left;
        // A page can hold nothing while more follow.
        let readings = page.readings.into_iter().map(|reading| Reading {
            place: places.get(&reading.file).cloned(),
            ..reading
        });
        self.readings.extend(readings);
    }
}

/// Lists what would go, or removes it, over every page.
///
/// `forgotten` holds what was removed also when this ends with an error.
pub async fn forget<B: MapBackend>(
    backend: &B,
    asked: Asked,
    forgotten: &mut Forgotten,
) -> anyhow::Result<()> {
    forgotten.dry_run = !asked.yes;
    // Before anything is removed, because a gone row leaves the map with its reading.
    let places = places(&read_whole_map(backend).await?);
    let mut cursor: Option<String> = None;
    loop {
        let page = page(backend, asked, cursor.as_deref()).await?;
        let next = page.next.clone();
        forgotten.add(page, &places);
        if next.is_none() {
            return Ok(());
        }
        anyhow::ensure!(next != cursor, "home_forget gave the same page twice");
        cursor = next;
    }
}

/// What [`forget_only`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Only {
    /// Nothing but what was confirmed went.
    Done,
    /// A page held another file, and was not written. Nothing after it was either.
    Stopped,
    /// Another file went with a page that was written, and nothing after it.
    More,
}

/// Removes, page by page, and only the files of `confirmed`.
///
/// `home_forget` picks its files again at each call and takes no list and no bound.
/// So each page is listed first, and written only when each file that the write
/// would take is confirmed. What stays open is the time between the two calls for
/// one page: a file that becomes loose then, and falls on that page, goes with it,
/// and is only seen afterwards.
///
/// `forgotten` holds what was removed also when this ends with an error. No place
/// is added, because the map is not read in between.
pub async fn forget_only<B: MapBackend>(
    backend: &B,
    asked: Asked,
    confirmed: &HashSet<&str>,
    forgotten: &mut Forgotten,
) -> anyhow::Result<Only> {
    forgotten.dry_run = false;
    let places = HashMap::new();
    let dry = Asked {
        yes: false,
        ..asked
    };
    let mut cursor: Option<String> = None;
    loop {
        let listed = page(backend, dry, cursor.as_deref()).await?;
        let linked = |reading: &Reading| reading.links.values().any(|links| *links > 0);
        let mut takes = listed
            .readings
            .iter()
            .filter(|reading| asked.with_links || !linked(reading))
            .peekable();
        let next = if takes.peek().is_none() {
            // Nothing to take, so nothing is written, whatever has turned up since.
            let next = listed.next.clone();
            forgotten.kept_for_links += listed.kept_for_links;
            next
        } else {
            if takes.any(|reading| !confirmed.contains(reading.file.as_str())) {
                return Ok(Only::Stopped);
            }
            let written = page(backend, asked, cursor.as_deref()).await?;
            let more = written
                .readings
                .iter()
                .any(|reading| reading.done && !confirmed.contains(reading.file.as_str()));
            let next = written.next.clone();
            forgotten.add(written, &places);
            if more {
                return Ok(Only::More);
            }
            next
        };
        if next.is_none() {
            return Ok(Only::Done);
        }
        anyhow::ensure!(next != cursor, "home_forget gave the same page twice");
        cursor = next;
    }
}

/// The arguments of one `home_forget`.
fn request(asked: Asked, cursor: Option<&str>) -> Value {
    let mut arguments = json!({
        "dry_run": !asked.yes, "with_links": asked.with_links, "gone_only": !asked.not_chosen,
    });
    if let Some(cursor) = cursor {
        arguments["cursor"] = json!(cursor);
    }
    arguments
}

/// The place of every file that was read, by its key. A gone one has its last place.
fn places(stored: &Stored) -> HashMap<String, String> {
    let rows: HashMap<&str, &StoredRow> = stored
        .rows
        .iter()
        .map(|row| (row.key.as_str(), row))
        .collect();
    let place = |row: &StoredRow| {
        let mut names = vec![row.name.as_str()];
        let mut at = row.parent.as_str();
        while at != ROOT_KEY {
            let above = rows.get(at)?;
            // A map with a ring in it is not walked for ever.
            if names.len() > rows.len() {
                return None;
            }
            names.push(&above.name);
            at = &above.parent;
        }
        Some(
            names
                .iter()
                .rev()
                .fold(String::new(), |at, name| join(&at, name)),
        )
    };
    let read = stored.rows.iter().filter(|row| row.is_read());
    read.filter_map(|row| Some((row.key.clone(), place(row)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::run::tests::{InMemory, map};
    use super::super::testing::put;
    use super::*;
    use crate::mcp_client::ToolError;

    fn page(files: &[&str], removed: u64, next: Option<&str>) -> Result<Value, ToolError> {
        let readings: Vec<Value> = files
            .iter()
            .map(|file| {
                json!({"file": file, "reading": format!("documents/{file}"), "name": "a.md",
                       "why": "gone", "links": {}, "done": removed > 0})
            })
            .collect();
        Ok(
            json!({"dry_run": removed == 0, "removed": removed, "kept_for_links": 0,
                  "next": next, "readings": readings}),
        )
    }

    fn backend(replies: Vec<Result<Value, ToolError>>) -> InMemory {
        let backend = InMemory::new();
        *backend.forget_replies.borrow_mut() = replies.into();
        backend
    }

    async fn run(backend: &InMemory, asked: Asked) -> Forgotten {
        let mut forgotten = Forgotten::default();
        forget(backend, asked, &mut forgotten).await.unwrap();
        forgotten
    }

    const YES: Asked = Asked {
        yes: true,
        with_links: false,
        not_chosen: false,
    };

    #[tokio::test]
    async fn forget_without_yes_is_a_dry_run() {
        for asked in [
            Asked::default(),
            Asked {
                with_links: true,
                not_chosen: true,
                ..Asked::default()
            },
        ] {
            let backend = backend(vec![page(&["k1"], 0, Some("k1")), page(&["k2"], 0, None)]);
            let forgotten = run(&backend, asked).await;
            assert!(forgotten.dry_run);
            assert_eq!((forgotten.removed, forgotten.readings.len()), (0, 2));
            let sent = backend.forgets.borrow();
            assert_eq!(sent.len(), 2);
            assert!(sent.iter().all(|body| body["dry_run"] == true), "{sent:?}");
        }
    }

    /// Without another word it takes what `hades-viewer map` told of, and no file that
    /// is still there.
    #[tokio::test]
    async fn only_gone_files_are_taken_unless_the_person_says_more() {
        for (not_chosen, gone_only) in [(false, true), (true, false)] {
            let backend = backend(vec![page(&[], 0, None)]);
            run(&backend, Asked { not_chosen, ..YES }).await;
            let sent = backend.forgets.borrow();
            assert_eq!(
                *sent,
                [json!({"dry_run": false, "with_links": false, "gone_only": gone_only})]
            );
        }
    }

    #[tokio::test]
    async fn forget_follows_the_cursor() {
        // The second page has no reading, and more follow all the same.
        let backend = backend(vec![
            page(&["k1", "k2"], 2, Some("c1")),
            page(&[], 0, Some("c2")),
            page(&["k3"], 1, None),
        ]);
        let forgotten = run(&backend, YES).await;
        assert_eq!((forgotten.removed, forgotten.readings.len()), (3, 3));
        let sent = backend.forgets.borrow();
        let cursors: Vec<_> = sent
            .iter()
            .map(|body| body.get("cursor").cloned())
            .collect();
        assert_eq!(cursors, [None, Some(json!("c1")), Some(json!("c2"))]);
    }

    #[tokio::test]
    async fn what_was_removed_before_an_error_is_known() {
        let busy = ToolError {
            code: "READ_REFUSED".into(),
            message: "busy: a read is running".into(),
        };
        let backend = backend(vec![page(&["k1"], 1, Some("c1")), Err(busy)]);
        let mut forgotten = Forgotten::default();
        let told = forget(&backend, YES, &mut forgotten).await.unwrap_err();
        assert_eq!(
            format!("{told:#}"),
            "home_forget: READ_REFUSED: busy: a read is running"
        );
        assert_eq!(forgotten.removed, 1);
    }

    /// Two files of one name are told apart by where they were.
    #[tokio::test]
    async fn a_gone_file_is_named_with_its_last_place() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "Papers/old/a.md", "text");
        put(dir.path(), "x", "");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        backend.model.borrow_mut().set_read("Papers/old/a.md");
        let key = backend.model.borrow().key("Papers/old/a.md");
        std::fs::remove_dir_all(dir.path().join("Papers")).unwrap();
        map(&backend, dir.path()).await;
        let replies = &backend.forget_replies;
        replies.borrow_mut().push_back(page(&[&key], 0, None));
        let forgotten = run(&backend, Asked::default()).await;
        let place = forgotten.readings[0].place.as_deref();
        assert_eq!(place, Some("Papers/old/a.md"));
    }

    #[tokio::test]
    async fn the_requests_match_the_fixtures() {
        let fixture = |text: &str| -> Value { serde_json::from_str(text).unwrap() };
        let call = fixture(include_str!(
            "../../../hades-core/testdata/home/forget_call.json"
        ));
        let cursor = call["cursor"].as_str();
        assert_eq!(request(Asked::default(), cursor), call);
        let reply = fixture(include_str!(
            "../../../hades-core/testdata/home/forget_reply.json"
        ));
        let backend = backend(vec![Ok(reply)]);
        let forgotten = run(&backend, Asked::default()).await;
        assert_eq!((forgotten.kept_for_links, forgotten.readings.len()), (1, 1));
        assert_eq!(forgotten.readings[0].links["notes_edges"], 2);
    }
}

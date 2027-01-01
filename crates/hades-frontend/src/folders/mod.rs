//! The folder screen (g13): the marks of the home folder on the page, what Ingest
//! would do with them, and the run behind the button.
//!
//! It is the engine of `map` behind five routes. No name of a folder is in an
//! address, and no name of one without a mark is sent to the endpoint. `server.rs`
//! puts the routes behind the guard of `access.rs`.

pub mod marks;
pub mod plan;
mod progress;
pub mod run;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest as _, Sha256};
use tokio::runtime::Handle;
use tokio::sync::oneshot;

use self::marks::{Choices, Keys, Marks};
use self::plan::Computed;
use self::run::{Claim, Slot, Yes};
use crate::map::run::{MapBackend, read_whole_map};
use crate::map::settings::{
    Identity, Place, Settings, disks_among, folder_if_there, starts_a_disk,
};
use crate::map::upload::never_taken;
use crate::map::walk::{Git, join, look_into};
use crate::map::wire::{ROOT_KEY, RowKind, Stored};
use crate::map::{SKIP_DIRS, find_settings, report, settings_now};
use crate::mcp_client::ToolError;
use crate::payload::BoundedJson;

/// The most bytes of one request.
const MAX_BODY: usize = 1024 * 1024;
/// The most marks that one request holds, all four lists together.
const MAX_MARKS: usize = 2_000;
/// The longest place that a request names.
const MAX_PLACE: usize = 4_096;
/// How long one of these routes may take. A plan walks the home folder.
pub const ROUTE_TIME: Duration = Duration::from_secs(300);

/// A request that is answered with `{"code", "error"}`.
#[derive(Debug)]
pub struct Refused {
    status: StatusCode,
    code: String,
    error: String,
}

impl Refused {
    fn new(status: StatusCode, code: &str, error: impl Into<String>) -> Self {
        Self {
            status,
            code: code.to_owned(),
            error: error.into(),
        }
    }

    fn place(error: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "BAD_PLACE", error)
    }

    pub fn mark_missing() -> Self {
        Self::new(
            StatusCode::CONFLICT,
            "MARK_MISSING",
            "A folder that you took off the map is not there any more. It may have a new name. \
             Take its mark off below, and check the folders around it.",
        )
    }

    pub fn marks_old() -> Self {
        Self::new(
            StatusCode::CONFLICT,
            "MARKS_OLD",
            "The marks were changed somewhere else. Load them again",
        )
    }

    pub(super) fn stopped() -> Self {
        Self::new(
            StatusCode::CONFLICT,
            "PLAN_STOPPED",
            "Another page asked what Ingest would do. Change a mark to ask again here",
        )
    }

    pub fn too_many_choices(would: usize, most: usize) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "TOO_MANY_CHOICES",
            format!(
                "your Embed marks would make {would} choices, and one database holds at most \
                 {most}. Tick Embed on a folder higher up, and untick fewer folders inside it"
            ),
        )
    }

    pub fn plan_old() -> Self {
        Self::new(
            StatusCode::CONFLICT,
            "PLAN_OLD",
            "Something changed since the line To do was made. Look at the new one",
        )
    }

    fn running() -> Self {
        Self::new(StatusCode::CONFLICT, "RUNNING", "An Ingest is running")
    }
}

impl From<anyhow::Error> for Refused {
    fn from(error: anyhow::Error) -> Self {
        let text = format!("{error:#}");
        match error.downcast_ref::<ToolError>() {
            Some(tool) => Self::new(StatusCode::BAD_GATEWAY, &tool.code, text),
            None => Self::new(StatusCode::INTERNAL_SERVER_ERROR, "VIEWER_ERROR", text),
        }
    }
}

/// What the page was last given, and what the stored state said then.
#[derive(Default)]
struct View {
    stored: Option<Stored>,
    choices: Choices,
    /// The keys of the chosen files that the endpoint never takes, and the largest
    /// file that it takes.
    never: HashSet<String>,
    max_file: u64,
    /// The places of the files that the last run could not read.
    failed: Vec<String>,
}

/// The folder screen of one home folder.
pub struct Folders<B> {
    backend: Arc<B>,
    home: PathBuf,
    git: Git,
    slot: Arc<Slot>,
    planned: Mutex<Option<Planned>>,
    /// The number of the newest plan that was asked for.
    asked: AtomicU64,
    /// At most one plan is worked out at a time.
    planning: tokio::sync::Mutex<()>,
    view: Mutex<View>,
}

struct Planned {
    id: String,
    marks: Marks,
    from: String,
    print: [u8; 32],
}

#[derive(Serialize)]
struct MarksAnswer {
    marks: Marks,
    /// See [`Saved::id`].
    state: String,
    missing: Vec<String>,
    by_type: Vec<String>,
    other_disks: Vec<String>,
    first: bool,
    run: Option<run::Run>,
}

#[derive(Serialize)]
struct Row {
    name: String,
    place: String,
    lock: Option<&'static str>,
    hidden: bool,
    other_disk: bool,
    has_folders: bool,
    files: u64,
    stored: Option<&'static str>,
    waiting: u64,
    failed: u64,
}

#[derive(Serialize)]
struct ListAnswer {
    at: String,
    rows: Vec<Row>,
    files: u64,
    left_out: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Nothing {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListBody {
    at: String,
    hidden: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanBody {
    marks: Marks,
    /// The state that the marks of the page come from.
    from: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IngestBody {
    plan: String,
    confirmed: bool,
    remove_gone: bool,
    #[serde(default)]
    with_links: bool,
}

/// What of the saved lists a page is given, and what it never gets: marks on locked
/// folders, and the entry of a key folder that is there.
struct Saved<'a> {
    settings: &'a Settings,
    mapped_held: Vec<String>,
    not_mapped_held: Vec<String>,
}

impl Saved<'_> {
    /// Stands for the two lists and the choices as they are, and for what of the lists
    /// a page does not get. A page may change only what it was given.
    fn id(&self, choices: &Choices) -> String {
        let said = json!([
            self.settings.mapped,
            self.settings.not_mapped,
            self.mapped_held,
            self.not_mapped_held,
            format!("{choices:?}"),
        ]);
        let hash = Sha256::digest(said.to_string());
        hash.iter().take(16).map(|b| format!("{b:02x}")).collect()
    }
}

fn held<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<B: MapBackend> Folders<B> {
    /// The screen of the home folder that `HOME` names, and `None` without one.
    pub fn of(backend: Arc<B>, home: Option<OsString>, git: Git) -> Option<Arc<Self>> {
        let home = home.filter(|home| Path::new(home).is_absolute())?;
        let home = Path::new(&home).canonicalize().ok()?;
        home.is_dir().then(|| {
            Arc::new(Self {
                backend,
                home,
                git,
                slot: Arc::default(),
                planned: Mutex::default(),
                asked: AtomicU64::new(0),
                planning: tokio::sync::Mutex::default(),
                view: Mutex::default(),
            })
        })
    }

    /// The real path of the home folder.
    pub fn home(&self) -> &Path {
        &self.home
    }

    pub fn running(&self) -> bool {
        self.slot.running()
    }

    fn settings(&self) -> anyhow::Result<Settings> {
        Ok(find_settings(None, Some(self.home.as_os_str()))?.1)
    }

    fn settings_now(&self, read: &std::cell::Cell<bool>) -> anyhow::Result<Settings> {
        settings_now(None, Some(self.home.as_os_str()), read)
    }

    /// A text for the page, without the paths of private folders and of folders
    /// that are not mapped.
    fn safe(&self, text: &str) -> String {
        let settings = self.settings().unwrap_or_default();
        let roots = [self.home.as_path()];
        let text = report::without_private(text, &roots, &settings);
        report::plain(&report::without_unmapped(&text, &roots, &settings))
    }

    /// Why a place cannot be marked to be mapped or embedded.
    fn locked(
        &self,
        settings: &Settings,
        keys: &Keys,
        private: &[Identity],
        place: &str,
    ) -> Option<&'static str> {
        let is_in = |list: &[String]| marks::upwards(place).any(|at| list.iter().any(|e| e == at));
        let known = || {
            marks::upwards(place).any(|at| {
                let found = folder_if_there(&self.home, at);
                matches!(found, Ok(Some((identity, _))) if private.contains(&identity))
            })
        };
        if is_in(&settings.private) || known() {
            Some("private")
        } else if keys.locks(place) {
            Some("keys")
        } else if is_in(&settings.closed) {
            Some("closed")
        } else {
            None
        }
    }

    /// The identities of the private folders.
    fn private(&self, settings: &Settings) -> anyhow::Result<Vec<Identity>> {
        Ok(settings
            .check_private_and_closed(&self.home)?
            .private_identities())
    }

    /// Checks every place that a request names. A refusal holds no name.
    fn check_marks(&self, marks: &Marks, saved: &Settings) -> Result<(), Refused> {
        let total: usize = marks.lists().iter().map(|(_, list)| list.len()).sum();
        if total > MAX_MARKS {
            return Err(Refused::place("there are more marks than this page takes"));
        }
        let keys = Keys::of(&self.home)?;
        let private = self.private(saved)?;
        for (list, places) in marks.lists() {
            for (place, number) in places.iter().zip(1..) {
                let refused = |why: &str| Refused::place(format!("entry {number} of {list} {why}"));
                if place.is_empty() {
                    return Err(refused("is empty"));
                }
                self.check_place(place, list != "not_mapped")
                    .map_err(refused)?;
                if matches!(list, "mapped" | "embedded") {
                    match self.locked(saved, &keys, &private, place) {
                        Some("private") => return Err(refused("is a private folder")),
                        Some("keys") => return Err(refused("holds keys")),
                        Some(_) => return Err(refused("is a closed folder")),
                        None => {}
                    }
                }
            }
        }
        Ok(())
    }

    /// A place below the home folder with no link on the way. With `last`, the
    /// place itself is no link either.
    fn check_place(&self, place: &str, last: bool) -> Result<(), &'static str> {
        if place.len() > MAX_PLACE || place.contains('\0') {
            return Err("is no place");
        }
        if place.is_empty() {
            return Ok(());
        }
        if place.split('/').any(|part| matches!(part, "" | "." | "..")) {
            return Err("is no place below the home folder");
        }
        let mut at = self.home.clone();
        let mut parts = place.split('/').peekable();
        while let Some(part) = parts.next() {
            at.push(part);
            if parts.peek().is_none() && !last {
                break;
            }
            match at.symlink_metadata() {
                Ok(meta) if meta.is_symlink() => return Err("goes through a link"),
                Ok(_) => {}
                // What is not there has nothing below it.
                Err(_) => break,
            }
        }
        Ok(())
    }

    fn saved<'a>(&self, settings: &'a Settings, keys: &Keys, private: &[Identity]) -> Saved<'a> {
        let real = |place: &str| matches!(folder_if_there(&self.home, place), Ok(Some(_)));
        let mapped = settings.mapped.iter().flatten();
        let mapped_held = mapped
            .filter(|entry| self.locked(settings, keys, private, entry).is_some())
            .cloned()
            .collect();
        // The entry of a key folder that is there is of no use to the person.
        let not_mapped_held = settings
            .not_mapped
            .iter()
            .filter(|entry| keys.locks(entry) && real(entry))
            .cloned()
            .collect();
        Saved {
            settings,
            mapped_held,
            not_mapped_held,
        }
    }

    /// The two lists as the settings file is to hold them, from the marks of a page
    /// that was given the present state.
    fn lists(
        &self,
        marks: &Marks,
        saved: &Saved<'_>,
        stored: &Stored,
    ) -> (Vec<String>, Vec<String>) {
        let mut mapped = marks.mapped.clone();
        let mut not_mapped = marks.not_mapped.clone();
        // What the page is never given stays in the file.
        for (list, held) in [
            (&mut mapped, &saved.mapped_held),
            (&mut not_mapped, &saved.not_mapped_held),
        ] {
            for entry in held {
                if !list.contains(entry) {
                    list.push(entry.clone());
                }
            }
        }
        let saved = saved.settings;
        // The first Ingest: a closed folder whose name the map shows gets a mark of
        // its own, or `mapped` would take off what the person did not touch. A
        // hidden one goes, as everything hidden without a mark does.
        if saved.mapped.is_none() {
            for row in &stored.rows {
                if row.present
                    && row.parent == ROOT_KEY
                    && row.kind == RowKind::Folder
                    && !row.name.starts_with('.')
                    && saved.closed.contains(&row.name)
                    && !mapped.contains(&row.name)
                {
                    mapped.push(row.name.clone());
                }
            }
        }
        for entry in marks::key_entries(&self.home, &mapped) {
            if !not_mapped.contains(&entry) {
                not_mapped.push(entry);
            }
        }
        // The same entries in another order leave the file as it is.
        let same = |a: &[String], b: &[String]| {
            let set = |list: &[String]| list.iter().cloned().collect::<HashSet<_>>();
            a.len() == b.len() && set(a) == set(b)
        };
        if let Some(before) = &saved.mapped
            && same(before, &mapped)
        {
            mapped = before.clone();
        }
        if same(&saved.not_mapped, &not_mapped) {
            not_mapped = saved.not_mapped.clone();
        }
        (mapped, not_mapped)
    }

    /// Reads the stored map, the choices and what is never taken again.
    async fn refresh(&self) -> anyhow::Result<()> {
        let backend = self.backend.as_ref();
        let stored = read_whole_map(backend).await?;
        let (choices, _) = plan::read_choices(backend).await?;
        let (never, max_file) = never_taken(backend).await?;
        let mut view = held(&self.view);
        view.stored = Some(stored);
        view.choices = choices;
        view.never = never;
        view.max_file = max_file;
        Ok(())
    }

    fn remember(&self, failed: Vec<String>) {
        held(&self.view).failed = failed;
    }

    async fn marks(&self) -> Result<MarksAnswer, Refused> {
        let saved = self.settings()?;
        self.refresh().await?;
        let keys = Keys::of(&self.home)?;
        let private = self.private(&saved)?;
        let open = |place: &str| self.locked(&saved, &keys, &private, place).is_none();
        let (stored, choices) = {
            let view = held(&self.view);
            (
                view.stored.clone().unwrap_or_default(),
                view.choices.clone(),
            )
        };
        let rows = plan::applied(&stored, &[]);
        let real = |place: &str| matches!(folder_if_there(&self.home, place), Ok(Some(_)));

        let first = saved.mapped.is_none();
        let mapped: Vec<String> = match &saved.mapped {
            Some(mapped) => mapped.iter().filter(|entry| open(entry)).cloned().collect(),
            // What the stored map holds now.
            None => {
                let places = plan::places(&rows);
                let folders = places.iter().filter(|(_, key)| rows[**key].folder);
                folders
                    .map(|(place, _)| place)
                    .filter(|place| {
                        let top = !place.contains('/') && !place.starts_with('.');
                        (top || saved.open.contains(place)) && real(place) && open(place)
                    })
                    .cloned()
                    .collect()
            }
        };
        let given = self.saved(&saved, &keys, &private);
        let state = given.id(&choices);
        let not_mapped: Vec<String> = saved
            .not_mapped
            .iter()
            .filter(|entry| !given.not_mapped_held.contains(entry))
            .cloned()
            .collect();

        let mut missing: Vec<String> = mapped.iter().filter(|e| !real(e)).cloned().collect();
        let stale = |entry: &&String| {
            let meta = self.home.join(entry).symlink_metadata();
            self.check_place(entry, true).is_err()
                || !meta.is_ok_and(|meta| meta.is_dir() || meta.is_file())
        };
        missing.extend(not_mapped.iter().filter(stale).cloned());

        // A disk matters where a mark or a choice is, and above it. The map may hold
        // far more places than that, and each look is a few calls on the disk.
        let chosen: Vec<String> = plan::places(&rows)
            .into_iter()
            .filter(|(_, key)| choices.has(key))
            .map(|(place, _)| place)
            .collect();
        let asked = mapped.iter().chain(&not_mapped).chain(&chosen);
        let other_disks = disks_among(asked.map(String::as_str), &|place| {
            starts_a_disk(&self.home, place)
        });

        let mut settings = saved.clone();
        settings.mapped = Some(mapped.clone());
        settings.not_mapped = not_mapped.clone();
        settings.apart = other_disks.clone();
        let folders = plan::marked_folders(&rows, &settings);
        let apart: HashSet<String> = other_disks.iter().cloned().collect();
        let (embedded, not_embedded, by_type) = marks::from_choices(&choices, &folders, &apart);
        Ok(MarksAnswer {
            state,
            marks: Marks {
                mapped,
                not_mapped,
                embedded,
                not_embedded,
            },
            missing,
            by_type,
            other_disks,
            first,
            run: self.slot.seen(),
        })
    }

    /// Of each folder of the stored map: its key, and the chosen files below it
    /// that still wait.
    fn stored_places(&self) -> (BTreeMap<String, String>, HashMap<String, u64>) {
        let view = held(&self.view);
        let Some(stored) = &view.stored else {
            return Default::default();
        };
        let rows = plan::applied(stored, &[]);
        let (mut folders, mut waiting) = (BTreeMap::new(), HashMap::new());
        for (place, key) in plan::places(&rows) {
            let row = &rows[key];
            if row.folder {
                folders.insert(place, key.to_owned());
                continue;
            }
            let waits = row.state.as_deref() != Some("current")
                && view.choices.covers(key, &row.name, plan::above(&rows, key))
                && !view.never.contains(key)
                && plan::taken(&row.name, row.size.unwrap_or_default(), view.max_file);
            if waits {
                for at in marks::upwards(&place).skip(1) {
                    *waiting.entry(at.to_owned()).or_insert(0) += 1;
                }
            }
        }
        (folders, waiting)
    }

    async fn list(&self, at: &str, hidden: bool) -> Result<ListAnswer, Refused> {
        self.check_place(at, true)
            .map_err(|why| Refused::place(format!("the folder {why}")))?;
        let settings = self.settings()?;
        let keys = Keys::of(&self.home)?;
        let private = self.private(&settings)?;
        if !at.is_empty() {
            match self.locked(&settings, &keys, &private, at) {
                Some("keys") if keys.way_into_claude(at) => {}
                Some(_) => return Err(Refused::place("the folder is locked")),
                None => {}
            }
        }
        if held(&self.view).stored.is_none() {
            self.refresh().await?;
        }
        let looked = look_into(&self.home, &settings, self.git, at)?;
        // The settings with the disks, which the place of a stored folder needs too.
        let mut apart = settings.clone();
        apart.apart = settings.separate_disks(&|rel| starts_a_disk(&self.home, rel));
        let (folders, waiting) = self.stored_places();
        let (choices, failed) = {
            let view = held(&self.view);
            (view.choices.clone(), view.failed.clone())
        };
        let mut rows = Vec::new();
        for child in looked.folders {
            let is_hidden = child.name.starts_with('.');
            if is_hidden && !hidden {
                continue;
            }
            let place = join(at, &child.name);
            let mut lock = self.locked(&settings, &keys, &private, &place);
            if lock.is_none() && (child.ignored || SKIP_DIRS.contains(&child.name.as_str())) {
                lock = Some("skipped");
            }
            let openable = lock.is_none() || (lock == Some("keys") && keys.way_into_claude(&place));
            let (mut has_folders, mut files) = (false, 0);
            if openable {
                match look_into(&self.home, &settings, self.git, &place) {
                    Ok(inside) => {
                        has_folders = !inside.folders.is_empty();
                        files = if lock.is_none() { inside.files } else { 0 };
                    }
                    Err(_) => lock = lock.or(Some("unreadable")),
                }
            }
            let stored = folders.get(&place).map(|key| {
                if apart.place(&place) == Place::Way {
                    return "way";
                }
                let above = marks::upwards(&place).filter_map(|at| folders.get(at));
                let way = std::iter::once(key).chain(above.skip(1));
                match choices.covers_folder(way.map(String::as_str)) {
                    true => "embedded",
                    false => "mapped",
                }
            });
            let below = |file: &&String| {
                let rest = file.strip_prefix(&place);
                rest.is_some_and(|rest| rest.starts_with('/'))
            };
            rows.push(Row {
                name: child.name,
                lock,
                hidden: is_hidden,
                other_disk: child.other_disk,
                has_folders,
                files,
                stored,
                waiting: waiting.get(&place).copied().unwrap_or_default(),
                failed: failed.iter().filter(below).count() as u64,
                place,
            });
        }
        Ok(ListAnswer {
            at: at.to_owned(),
            rows,
            files: looked.files,
            left_out: looked.left_out,
        })
    }

    /// What Ingest would do. A newer request stops an older one, which also never
    /// replaces what a newer one left. `gone` says that the page waits no more.
    async fn plan(
        &self,
        marks: &Marks,
        from: &str,
        gone: &dyn Fn() -> bool,
    ) -> Result<plan::Plan, Refused> {
        if self.slot.running() {
            return Err(Refused::running());
        }
        let mine = self.asked.fetch_add(1, SeqCst) + 1;
        let stop = || self.asked.load(SeqCst) != mine || gone();
        let _one = self.planning.lock().await;
        if stop() {
            return Err(Refused::stopped());
        }
        let computed = plan::compute(self, marks, from, &stop).await;
        let mut planned = held(&self.planned);
        if stop() {
            return Err(Refused::stopped());
        }
        let computed = computed?;
        *planned = Some(Planned {
            id: computed.plan.plan.clone(),
            marks: computed.marks,
            from: from.to_owned(),
            print: computed.print,
        });
        Ok(computed.plan)
    }

    /// Takes the run's slot and checks that the plan still holds, then writes the
    /// settings file. Nothing else is changed before the file is written, and that
    /// is not written when `gone` says that the page waits no more.
    async fn start(
        &self,
        body: &IngestBody,
        gone: &dyn Fn() -> bool,
    ) -> Result<(Computed, Yes, Claim), Refused> {
        let claim = self.slot.claim().ok_or_else(Refused::running)?;
        let (marks, from, print) = held(&self.planned)
            .as_ref()
            .filter(|planned| planned.id == body.plan)
            .map(|planned| (planned.marks.clone(), planned.from.clone(), planned.print))
            .ok_or_else(Refused::plan_old)?;
        let computed = plan::compute(self, &marks, &from, gone).await?;
        if computed.print != print {
            return Err(Refused::plan_old());
        }
        let remove = &computed.plan.remove;
        // Nothing of what a box says would happen, so it is said and not run.
        if remove.gone_linked > 0
            && ((body.with_links && !body.remove_gone)
                || (body.remove_gone && !body.with_links && remove.gone == 0))
        {
            return Err(Refused::new(
                StatusCode::BAD_REQUEST,
                "BOTH_BOXES",
                "a linked document belongs to a file that is gone. To remove it, tick both \
                 boxes: the gone files and the linked documents",
            ));
        }
        let removes = computed.plan.removes() || body.remove_gone || body.with_links;
        if removes && !body.confirmed {
            return Err(Refused::new(
                StatusCode::BAD_REQUEST,
                "CONFIRM",
                "this run removes something, which is permanent. Confirm it",
            ));
        }
        // The walk and the calls took a while. A page that gave up meanwhile
        // could not be told of a run, so there is none.
        if gone() {
            return Err(Refused::stopped());
        }
        marks::save(&self.home, computed.old.as_deref(), &computed.text)?;
        *held(&self.planned) = None;
        let yes = Yes {
            confirmed: body.confirmed,
            remove_gone: body.remove_gone,
            with_links: body.with_links,
        };
        Ok((computed, yes, claim))
    }

    fn refused(&self, mut refused: Refused) -> Response {
        refused.error = self.safe(&refused.error);
        let body = json!({"code": refused.code, "error": refused.error});
        (refused.status, BoundedJson(body)).into_response()
    }

    fn answer<T: Serialize>(&self, result: Result<T, Refused>) -> Response {
        match result {
            Ok(value) => BoundedJson(value).into_response(),
            Err(refused) => self.refused(refused),
        }
    }
}

fn read<T: DeserializeOwned>(body: &[u8]) -> Result<T, Refused> {
    // The parser's own error can repeat a name.
    serde_json::from_slice(body).map_err(|_| {
        Refused::new(
            StatusCode::BAD_REQUEST,
            "INVALID_PARAMS",
            "the request holds another shape than this route reads",
        )
    })
}

/// Runs the work off the async threads: the walk reads the disk, and the futures
/// of a map backend stay on one thread.
async fn apart<B, F>(folders: Arc<Folders<B>>, work: F) -> Response
where
    B: MapBackend + Send + Sync + 'static,
    F: FnOnce(&Folders<B>, &Handle) -> Response + Send + 'static,
{
    let handle = Handle::current();
    let task = tokio::task::spawn_blocking(move || work(&folders, &handle));
    task.await.unwrap_or_else(|_| {
        tracing::error!("a request of the folder screen broke off");
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    })
}

type Held<B> = State<Arc<Folders<B>>>;

async fn marks_route<B>(State(folders): Held<B>, body: Bytes) -> Response
where
    B: MapBackend + Send + Sync + 'static,
{
    apart(folders, move |folders, handle| {
        let work = async {
            read::<Nothing>(&body)?;
            folders.marks().await
        };
        folders.answer(handle.block_on(work))
    })
    .await
}

async fn list_route<B>(State(folders): Held<B>, body: Bytes) -> Response
where
    B: MapBackend + Send + Sync + 'static,
{
    apart(folders, move |folders, handle| {
        let work = async {
            let body: ListBody = read(&body)?;
            folders.list(&body.at, body.hidden).await
        };
        folders.answer(handle.block_on(work))
    })
    .await
}

/// Set when the request of the page is dropped: by the limit of the route, or by a
/// closed connection.
struct Waiting(Arc<AtomicBool>);

impl Drop for Waiting {
    fn drop(&mut self) {
        self.0.store(true, SeqCst);
    }
}

async fn plan_route<B>(State(folders): Held<B>, body: Bytes) -> Response
where
    B: MapBackend + Send + Sync + 'static,
{
    let waiting = Waiting(Arc::new(AtomicBool::new(false)));
    let gone = Arc::clone(&waiting.0);
    apart(folders, move |folders, handle| {
        let work = async {
            let body: PlanBody = read(&body)?;
            let gone = || gone.load(SeqCst);
            folders.plan(&body.marks, &body.from, &gone).await
        };
        folders.answer(handle.block_on(work))
    })
    .await
}

/// Starts the run in a task of its own, which goes on when the page is closed, and
/// answers as soon as it has started or is refused.
async fn ingest_route<B>(State(folders): Held<B>, body: Bytes) -> Response
where
    B: MapBackend + Send + Sync + 'static,
{
    let (answer, answered) = oneshot::channel();
    let handle = Handle::current();
    let (running, slot) = (Arc::clone(&folders), Arc::clone(&folders.slot));
    let task = tokio::task::spawn_blocking(move || {
        let started = handle.block_on(async {
            let body: IngestBody = read(&body)?;
            running.start(&body, &|| answer.is_closed()).await
        });
        match started {
            Ok((computed, yes, claim)) => {
                let seen = running.slot.seen();
                // A run starts only when the page can be told of it. Once told,
                // the page may go away, and the run goes on.
                let told = answer.send(BoundedJson(json!({"run": seen})).into_response());
                if told.is_ok() {
                    claim.keep();
                    handle.block_on(run::execute(running, computed, yes));
                }
            }
            Err(refused) => {
                let _ = answer.send(running.refused(refused));
            }
        }
    });
    tokio::spawn(async move {
        if task.await.is_err() {
            tracing::error!("an Ingest of the folder screen broke off");
            slot.change(|run| {
                run.running = false;
                run.error = Some("the run broke off. Start hades-viewer again".into());
            });
        }
    });
    answered
        .await
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn run_route<B>(State(folders): Held<B>, body: Bytes) -> Response
where
    B: MapBackend + Send + Sync + 'static,
{
    folders.answer(read::<Nothing>(&body).map(|_| json!({"run": folders.slot.seen()})))
}

async fn deadline(request: Request, next: Next) -> Response {
    match tokio::time::timeout(ROUTE_TIME, next.run(request)).await {
        Ok(response) => response,
        Err(_) => {
            let body = json!({"code": "VIEWER_TIMEOUT", "error": "this took too long"});
            (StatusCode::GATEWAY_TIMEOUT, BoundedJson(body)).into_response()
        }
    }
}

/// The five routes. The guard of `access.rs` is put around them by the server.
pub fn routes<B: MapBackend + Send + Sync + 'static>(folders: Arc<Folders<B>>) -> Router {
    Router::new()
        .route("/api/folders/marks", post(marks_route::<B>))
        .route("/api/folders/list", post(list_route::<B>))
        .route("/api/folders/plan", post(plan_route::<B>))
        .route("/api/folders/ingest", post(ingest_route::<B>))
        .route("/api/folders/run", post(run_route::<B>))
        .route_layer(middleware::from_fn(deadline))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(folders)
}

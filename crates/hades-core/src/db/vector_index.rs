//! Vector index rules, and the build that follows them (s32).
//!
//! The bar, the list count, the probe count, the index name and the choice to
//! build, keep, rebuild or drop, as pure functions. Search, the ingest and the
//! check command all have to agree on these, so they are decided here once and
//! can be tested without a database. [`ensure`] applies them to one collection
//! and [`status`] reports on one.

use std::time::{Duration, Instant};

use serde::Serialize;
use tracing::{info, warn};

use super::collections::CollectionProfile;
use super::crud;
use super::error::ArangoError;
use super::index::{self, IndexInfo, VectorIndexSpec, VectorMetric};
use super::pool::ArangoPool;
use super::query::{self, ExecutionTarget};
use super::segment::shown;
use crate::config::VectorIndexConfig;
use crate::embedding_profile::admission;

/// Start of the name of every vector index HADES builds.
pub const INDEX_NAME_PREFIX: &str = "hades_vec_";

/// The document field a vector index is built over.
pub const VECTOR_FIELD: &str = "embedding";

/// How many rows past the asked-for limit an index query fetches.
const SPARE_CANDIDATES: u32 = 16;

/// The name of an index trained on `trained` rows, asked for by build `tag`.
///
/// The count lives in the name so that growth since the last build can be read
/// from the index list alone, with no second record to keep in step. The tag is
/// drawn once for each build. Two builds over the same rows would otherwise want
/// one name, and a failed one could not tell its own remains from the index the
/// other has just made (s32).
pub fn index_name(trained: u64, tag: u32) -> String {
    format!("{INDEX_NAME_PREFIX}{trained}_{tag:08x}")
}

/// The row count an index was trained on, or `None` for a name HADES did not give.
///
/// A name that ends after the count is from before the tag, and still ours.
pub fn trained_count(name: &str) -> Option<u64> {
    let rest = name.strip_prefix(INDEX_NAME_PREFIX)?;
    let digits = match rest.split_once('_') {
        Some((digits, tag)) => {
            let hex = |b: u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
            if tag.len() != 8 || !tag.bytes().all(hex) {
                return None;
            }
            digits
        }
        None => rest,
    };
    // `u64::from_str` accepts a leading `+`, which `index_name` never writes.
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The list count for an index over `rows` vectors: the square root, rounded to
/// nearest, at least 1.
pub fn n_lists(rows: u64) -> u32 {
    let floor = rows.isqrt();
    // (floor + 0.5)^2 is floor^2 + floor + 0.25, so a whole remainder above
    // `floor` is what rounds up.
    let nearest = floor + u64::from(rows - floor * floor > floor);
    u32::try_from(nearest.max(1)).unwrap_or(u32::MAX)
}

/// How many rows an index query asks for when the caller wants `limit`.
pub fn candidates(limit: u32) -> u32 {
    limit.saturating_add(SPARE_CANDIDATES)
}

/// How many lists a query probes.
///
/// The larger of two amounts: `probe_percent` of the lists, and as many lists as
/// hold four times `candidates` at the average list size. The second is what
/// stops a large limit on a small collection coming back short.
pub fn n_probe(n_lists: u32, trained: u64, candidates: u32, probe_percent: u32) -> u32 {
    let lists = u64::from(n_lists.max(1));
    let share = (lists * u64::from(probe_percent.clamp(1, 100))).div_ceil(100);
    let cover = (u64::from(candidates) * 4)
        .saturating_mul(lists)
        .div_ceil(trained.max(1));
    // Held to `lists`, which came from a `u32`.
    share.max(cover).clamp(1, lists) as u32
}

/// What to do with a collection's vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Leave,
    Build,
    Keep,
    Rebuild,
    Drop,
}

/// Decide from the row count, the bar and the rows the current index was trained
/// on (`None` when there is no index).
///
/// An existing index is rebuilt once the collection has doubled or halved. The
/// bar only decides a first build and whether a shrunken collection keeps an
/// index at all, so one built by hand below the bar is not dropped at once.
pub fn plan(rows: u64, min_vectors: u64, trained: Option<u64>) -> Action {
    let Some(trained) = trained else {
        return if rows >= min_vectors {
            Action::Build
        } else {
            Action::Leave
        };
    };
    if rows == 0 {
        Action::Drop
    } else if rows >= trained.saturating_mul(2) {
        Action::Rebuild
    } else if rows.saturating_mul(2) <= trained {
        if rows >= min_vectors {
            Action::Rebuild
        } else {
            Action::Drop
        }
    } else {
        Action::Keep
    }
}

/// A collection that holds vectors, and the fields that lead back from a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorSource {
    pub collection: &'static str,
    /// Field naming the row the vector was made from.
    pub key_field: &'static str,
    /// Field naming that row's parent document or file.
    pub foreign_key: &'static str,
}

impl VectorSource {
    /// The profile's text vectors.
    pub fn text(profile: &CollectionProfile) -> Self {
        Self {
            collection: profile.embeddings,
            key_field: "chunk_key",
            foreign_key: profile.foreign_key,
        }
    }

    /// The profile's figure vectors, when it holds any.
    pub fn figures(profile: &CollectionProfile) -> Option<Self> {
        profile.figure_embeddings.map(|collection| Self {
            collection,
            key_field: "figure_key",
            foreign_key: "parent_key",
        })
    }
}

/// Every vector collection the profiles name.
pub fn vector_sources() -> Vec<VectorSource> {
    CollectionProfile::all()
        .iter()
        .flat_map(|(_, profile)| {
            std::iter::once(VectorSource::text(profile)).chain(VectorSource::figures(profile))
        })
        .collect()
}

/// Longest wait for one build. The proxy in front of ArangoDB cuts a request at
/// 120 seconds, and HADES has to give up first to tell a slow build from a
/// failed one.
///
/// One [`ensure`] spends it up to three times: on a build it finds unfinished,
/// on the read of every row's model and dimension, and on its own build. That
/// is 330 seconds for one collection, and its short requests come on top (s32).
pub const BUILD_TIMEOUT: Duration = Duration::from_secs(110);

/// What is on one vector collection, and what the rule would do next.
#[derive(Debug, Clone, Serialize)]
pub struct IndexStatus {
    pub collection: String,
    /// Whether the collection exists.
    pub present: bool,
    pub vectors: u64,
    /// The index HADES built, by name.
    pub index: Option<String>,
    /// Rows that index was trained on.
    pub trained: Option<u64>,
    pub n_lists: Option<u32>,
    pub dimension: Option<u64>,
    pub training_state: Option<String>,
    /// Ids of every other vector index on the same field.
    pub other_vector_indexes: Vec<String>,
    pub action: Action,
}

/// What one [`ensure`] call did.
#[derive(Debug, Clone, Serialize)]
pub struct IndexReport {
    pub collection: String,
    pub vectors: u64,
    pub outcome: &'static str,
    pub reason: Option<String>,
    /// The index that was built, kept, or is still building.
    pub index: Option<String>,
    pub n_lists: Option<u32>,
    pub duration_ms: u64,
}

/// How long [`wait_until_settled`] sleeps between two looks at the index list.
const POLL_INTERVAL: Duration = Duration::from_millis(250);

/// The largest dimension HADES stores, and so the largest it indexes.
const MAX_DIMENSION: u64 = 8192;

/// Whether the server is done with an index, so that searches can use it.
///
/// `unusable` is no verdict, with a message or without one. Release 3.12.11
/// answers so, "not enough training data for vector index", for about a second
/// after a create call in the background, and then trains the index by itself.
/// So every state but `ready` is waited out, and only the deadline ends a wait
/// (s32).
fn is_ready(index: &IndexInfo) -> bool {
    match index.training_state.as_deref() {
        // Before 3.12.9 the server reports no state. `vector_indexes` has
        // marked the ones it is still building.
        None => true,
        Some(state) => state == "ready",
    }
}

/// Every vector index on the field HADES searches, those still being built in
/// the background included.
async fn vector_indexes(
    pool: &ArangoPool,
    collection: &str,
) -> Result<Vec<IndexInfo>, ArangoError> {
    let mut found = index::list_indexes_with_building(pool, collection).await?;
    found.retain(|i| i.index_type == "vector" && i.fields == [VECTOR_FIELD]);
    // Before 3.12.9 an index carries no training state, and what tells a build
    // in flight from a finished one is that the plain list leaves it out. It is
    // read second, so an index that finishes in between counts as finished.
    if found.iter().any(|i| i.training_state.is_none()) {
        let finished = index::list_indexes(pool, collection).await?;
        for index in found.iter_mut().filter(|i| i.training_state.is_none()) {
            if !finished.iter().any(|f| f.id == index.id) {
                index.training_state = Some("building".to_string());
            }
        }
    }
    Ok(found)
}

/// Whether HADES gave the index its name.
fn is_ours(index: &IndexInfo) -> bool {
    trained_count(&index.name).is_some()
}

/// What orders the indexes HADES named: the number in the id, then the name.
///
/// Only what never changes for an index is in it, so every caller gets the same
/// order whenever it looks. The row count, the plan and which index a caller
/// built or waited for are not: two callers that went by those could each drop
/// what the other kept, and leave none (s32).
fn age(index: &IndexInfo) -> (Option<u64>, &str) {
    let number = index.id.split_once('/').and_then(|(_, n)| n.parse().ok());
    (number, &index.name)
}

/// Of the ready indexes HADES named, the one every caller leaves in place (s32).
fn survivor(indexes: &[IndexInfo]) -> Option<&IndexInfo> {
    indexes
        .iter()
        .filter(|index| is_ours(index) && is_ready(index))
        .max_by_key(|&index| age(index))
}

/// The ready indexes HADES named that the [`survivor`] of the same list replaces.
///
/// An index goes only below a newer one seen ready beside it. So whatever calls
/// run at once, the newest that was ever ready is dropped by none of them (s32).
/// One still being built belongs to a build in flight and is not among these.
fn superseded(indexes: &[IndexInfo]) -> impl Iterator<Item = &IndexInfo> {
    let newest = survivor(indexes).map(age);
    indexes
        .iter()
        .filter(move |index| is_ours(index) && is_ready(index) && Some(age(index)) < newest)
}

/// Of the indexes HADES named, the one the rule is applied to: the newest (s32).
///
/// Once no build is in flight, and [`apply_rule`] plans only then, this is the
/// [`survivor`]. Until then it can be the index being built, so that a status
/// shows its training state.
fn current(indexes: &[IndexInfo]) -> Option<&IndexInfo> {
    indexes
        .iter()
        .filter(|index| is_ours(index))
        .max_by_key(|&index| age(index))
}

/// A number from the `params` the server lists for an index.
fn listed_param(index: &IndexInfo, name: &str) -> Option<u64> {
    index.params.as_ref()?.get(name)?.as_u64()
}

fn listed_n_lists(index: &IndexInfo) -> Option<u32> {
    u32::try_from(listed_param(index, "nLists")?).ok()
}

/// The status, and the vector indexes on the field that it was read from.
async fn inspect(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    collection: &str,
) -> Result<(IndexStatus, Vec<IndexInfo>), ArangoError> {
    let mut status = IndexStatus {
        collection: collection.to_string(),
        present: false,
        vectors: 0,
        index: None,
        trained: None,
        n_lists: None,
        dimension: None,
        training_state: None,
        other_vector_indexes: Vec::new(),
        action: Action::Leave,
    };
    status.vectors = match crud::count_collection(pool, collection).await {
        Ok(rows) => rows,
        // 1203 is "no such collection". Any other 404, a missing database for
        // one, is a failure and not an answer (as in `is_managed`).
        Err(ArangoError::Api {
            status: 404,
            error_num: 1203,
            ..
        }) => return Ok((status, Vec::new())),
        Err(error) => return Err(error),
    };
    status.present = true;

    let indexes = vector_indexes(pool, collection).await?;

    let ours = current(&indexes);
    if let Some(ours) = ours {
        status.index = Some(ours.name.clone());
        status.trained = trained_count(&ours.name);
        status.n_lists = listed_n_lists(ours);
        status.dimension = listed_param(ours, "dimension");
        status.training_state = ours.training_state.clone();
    }
    status.other_vector_indexes = indexes
        .iter()
        .filter(|index| ours.is_none_or(|ours| ours.id != index.id))
        .map(|index| index.id.clone())
        .collect();
    status.action = plan(status.vectors, cfg.min_vectors, status.trained);
    Ok((status, indexes))
}

/// Read what is on a collection. Changes nothing.
pub async fn status(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    collection: &str,
) -> Result<IndexStatus, ArangoError> {
    Ok(inspect(pool, cfg, collection).await?.0)
}

/// Refuse a collection no profile names, with the ones they do.
pub fn check_collection(collection: &str) -> Result<(), String> {
    source_of(collection).map(|_| ())
}

/// The vector collection of that name. Refuses as [`check_collection`] does.
pub fn source_of(collection: &str) -> Result<VectorSource, String> {
    let sources = vector_sources();
    if let Some(source) = sources.iter().find(|s| s.collection == collection) {
        return Ok(*source);
    }
    let held: Vec<_> = sources.iter().map(|s| s.collection).collect();
    Err(format!(
        "'{}' is not a vector collection. The vector collections are: {}",
        shown(collection),
        held.join(", ")
    ))
}

/// Build, rebuild, drop or keep one collection's vector index by the rule.
///
/// Never an error: an ingest calls this last, and a failed build must not fail
/// an ingest whose rows are stored. The report says what happened.
pub async fn ensure(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    collection: &str,
    force: bool,
) -> IndexReport {
    let tag = rand::random();
    ensure_within(pool, cfg, collection, force, BUILD_TIMEOUT, tag).await
}

/// [`ensure`] over every vector collection the profiles name.
pub async fn ensure_all(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    force: bool,
) -> Vec<IndexReport> {
    let mut reports = Vec::new();
    for source in vector_sources() {
        reports.push(ensure(pool, cfg, source.collection, force).await);
    }
    reports
}

/// [`ensure`] with its build budget as a parameter, so a test of the timeout
/// does not take 110 seconds, and with the tag of its index name, so a test can
/// list what this build made.
async fn ensure_within(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    collection: &str,
    force: bool,
    budget: Duration,
    tag: u32,
) -> IndexReport {
    let started = Instant::now();
    let mut report = IndexReport {
        collection: collection.to_string(),
        vectors: 0,
        outcome: "failed",
        reason: None,
        index: None,
        n_lists: None,
        duration_ms: 0,
    };
    let outcome = apply_rule(pool, cfg, collection, force, budget, tag, &mut report)
        .await
        .unwrap_or_else(|error| Outcome::Failed(error.to_string()));
    (report.outcome, report.reason) = outcome.told();
    report.duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if report.outcome == "failed" {
        warn!(?report, "vector index not built");
    } else {
        info!(?report, "vector index checked");
    }
    report
}

/// How one [`ensure`] ended.
enum Outcome {
    Managed,
    Absent,
    BelowThreshold,
    Built,
    Rebuilt,
    Kept,
    Dropped,
    TimedOut,
    Failed(String),
}

impl Outcome {
    /// The `outcome` and `reason` of the report.
    fn told(self) -> (&'static str, Option<String>) {
        let (outcome, reason) = match self {
            Self::Managed => ("skipped", "managed_database"),
            Self::Absent => ("skipped", "absent"),
            Self::BelowThreshold => ("none", "below_threshold"),
            Self::Built => return ("built", None),
            Self::Rebuilt => return ("rebuilt", None),
            Self::Kept => return ("kept", None),
            Self::Dropped => ("dropped", "below_threshold"),
            Self::TimedOut => ("pending", "build_timed_out"),
            Self::Failed(reason) => return ("failed", Some(reason)),
        };
        (outcome, Some(reason.to_string()))
    }
}

async fn apply_rule(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    collection: &str,
    force: bool,
    budget: Duration,
    tag: u32,
    report: &mut IndexReport,
) -> Result<Outcome, ArangoError> {
    // Before the first request, which does not carry the name and so would be
    // sent for any (s32).
    if let Err(refusal) = check_collection(collection) {
        return Ok(Outcome::Failed(refusal));
    }
    if admission::is_managed(pool).await? {
        return Ok(Outcome::Managed);
    }
    let (mut status, mut indexes) = inspect(pool, cfg, collection).await?;
    if !status.present {
        return Ok(Outcome::Absent);
    }
    report.vectors = status.vectors;

    // A build an earlier call gave up waiting for. It is waited for here, also
    // under `force`: a second one next to it would do the same work twice.
    let deadline = Instant::now() + budget;
    // An index that shows up during the wait is another caller's fresh build. It
    // has not had the whole budget, so it is never dropped as untrained (s32).
    let there_at_first: Vec<String> = indexes.iter().map(|i| i.id.clone()).collect();
    let mut waited: Option<IndexInfo> = None;
    while let Some(building) = indexes
        .iter()
        .find(|i| trained_count(&i.name).is_some() && !is_ready(i))
    {
        match wait_until_settled(pool, collection, &building.id, deadline).await? {
            Settled::Pending => {
                if there_at_first.contains(&building.id)
                    && let Some(reason) = never_trained(pool, collection, &building.id).await?
                {
                    drop_vector_index(pool, &building.id).await?;
                    return Ok(Outcome::Failed(reason));
                }
                report.index = Some(building.name.clone());
                return Ok(Outcome::TimedOut);
            }
            // The plan below starts from what is there now.
            Settled::Ready(_) | Settled::Gone(_) => waited = Some(building.clone()),
        }
        (status, indexes) = inspect(pool, cfg, collection).await?;
    }
    report.vectors = status.vectors;

    // Under `force`, a build that ended during this call is the one asked for, so
    // where the rule would keep what is there now, no other one is started. Which
    // index stays is not for this call to say by what it waited for: that is the
    // newest ready one, as for every caller (s32).
    //
    // The build may be gone because a newer one, which came up during the wait,
    // was ready first. That one is as fresh and stands for it.
    let waited_for = waited.is_some_and(|build| {
        indexes.iter().any(|i| i.id == build.id)
            || survivor(&indexes)
                .is_some_and(|i| age(i) > age(&build) && !there_at_first.contains(&i.id))
    });

    let action = match status.action {
        Action::Keep if waited_for => Action::Keep,
        // No rows, no shape to read and nothing to train on, whatever the bar
        // or `force` says.
        Action::Build | Action::Rebuild if status.vectors == 0 => Action::Leave,
        // Forced, every action is a build. `Drop` too: whoever asks for an index
        // below the bar must not lose the one there is.
        Action::Leave if force && status.vectors > 0 => Action::Build,
        Action::Keep | Action::Drop if force && status.vectors > 0 => Action::Rebuild,
        action => action,
    };
    match action {
        Action::Leave => Ok(Outcome::BelowThreshold),
        Action::Keep => {
            report.index = status.index;
            report.n_lists = status.n_lists;
            // With the ones HADES did not name.
            for other in superseded(&indexes).chain(indexes.iter().filter(|i| !is_ours(i))) {
                drop_vector_index(pool, &other.id).await?;
            }
            Ok(Outcome::Kept)
        }
        Action::Drop => {
            // Every index of ours: a leftover would be picked up as the current
            // one by the next call.
            for index in indexes.iter().filter(|i| trained_count(&i.name).is_some()) {
                drop_vector_index(pool, &index.id).await?;
            }
            Ok(Outcome::Dropped)
        }
        Action::Build | Action::Rebuild => {
            let done = if action == Action::Build {
                Outcome::Built
            } else {
                Outcome::Rebuilt
            };
            build(pool, cfg, &indexes, budget, tag, report, done).await
        }
    }
}

/// Build the index `report.vectors` calls for, then drop the ones it replaces.
///
/// `standing` is what is on the field now. It stays until the new index is
/// ready, unless the server will not make the new one beside it. What goes then
/// is read from the list that shows the new one ready, and not from `standing`,
/// which is from before the build (s32).
async fn build(
    pool: &ArangoPool,
    cfg: &VectorIndexConfig,
    standing: &[IndexInfo],
    budget: Duration,
    tag: u32,
    report: &mut IndexReport,
    done: Outcome,
) -> Result<Outcome, ArangoError> {
    let collection = report.collection.clone();
    let rows = report.vectors;
    let Some(dimension) = stored_dimension(pool, &collection, budget).await? else {
        return Ok(Outcome::Failed("mixed_rows".to_string()));
    };

    let name = index_name(rows, tag);
    let lists = n_lists(rows);
    let deadline = Instant::now() + budget;
    let create = async || {
        let spec = VectorIndexSpec {
            name: Some(&name),
            field: VECTOR_FIELD,
            dimension,
            n_lists: lists,
            default_n_probe: n_probe(lists, rows, candidates(10), cfg.probe_percent),
            metric: VectorMetric::Cosine,
            in_background: true,
            request_timeout: Some(deadline.saturating_duration_since(Instant::now())),
        };
        index::create_vector_index(pool, &collection, &spec).await
    };
    let stood_before = |index: &IndexInfo| standing.iter().any(|old| old.id == index.id);
    // The server answers a definition it already holds with the index that has
    // it. One of ours that was not there before is another caller's fresh build:
    // it was made a moment ago from the same definition, so it serves as the new
    // one. It must not be dropped to make room for a second (s32).
    let is_new = |index: &IndexInfo| {
        !stood_before(index)
            && (index.is_newly_created != Some(false) || trained_count(&index.name).is_some())
    };

    let mut result = create().await;
    // Only an old index that is handed back is in the way. It is when the numbers
    // above come out as they did for it, which a changed row count does not rule
    // out: 128 and 130 rows give one definition (s32). After an error the
    // drop would lose a good index, and the second create would fail the same way.
    let retry = matches!(&result, Ok(index) if stood_before(index));
    if retry {
        warn!(
            collection,
            name, "server kept the old vector index in place of a new one; dropping it"
        );
        for old in standing {
            drop_vector_index(pool, &old.id).await?;
        }
        result = create().await;
    }

    let new = match result {
        Ok(index) if is_new(&index) => index,
        Ok(index) => {
            return Ok(Outcome::Failed(format!(
                "the server returned the existing index '{}' in place of a new one",
                index.name
            )));
        }
        Err(error) if error.is_request_timeout() => {
            report.index = Some(name);
            report.n_lists = Some(lists);
            return Ok(Outcome::TimedOut);
        }
        Err(error) => {
            let mut reason = error.to_string();
            if retry {
                reason += " (the index it was to replace had to be dropped first)";
            }
            if let Err(cleanup) = drop_remains(pool, &collection, &name).await {
                reason += &format!("; then {cleanup}");
            }
            return Ok(Outcome::Failed(reason));
        }
    };

    match wait_until_settled(pool, &collection, &new.id, deadline).await? {
        Settled::Ready(indexes) => {
            // The newest ready one stays, as for every caller. That is another
            // caller's when its build began after this one and has ended too,
            // and then this build's own index goes like any older one (s32).
            let stays = survivor(&indexes).unwrap_or(&new);
            report.index = Some(stays.name.clone());
            report.n_lists = if stays.id == new.id {
                Some(lists)
            } else {
                listed_n_lists(stays)
            };
            // Of those HADES did not name, only what stood before this build.
            let replaced = |index: &&IndexInfo| !is_ours(index) && stood_before(index);
            for old in superseded(&indexes).chain(indexes.iter().filter(replaced)) {
                drop_vector_index(pool, &old.id).await?;
            }
            Ok(done)
        }
        Settled::Pending => {
            report.index = Some(new.name);
            report.n_lists = Some(lists);
            Ok(Outcome::TimedOut)
        }
        Settled::Gone(indexes) => {
            // Another caller that saw a newer one ready has dropped this one, as
            // the `Ready` arm would have. An older one is no answer: it is what
            // this build was to replace (s32).
            let fits = |index: &&IndexInfo| {
                let params = index.params.as_ref();
                let metric = params.and_then(|params| params["metric"].as_str());
                age(index) > age(&new)
                    && metric == Some(VectorMetric::Cosine.as_str())
                    && listed_param(index, "dimension") == Some(u64::from(dimension))
                    && plan(rows, cfg.min_vectors, trained_count(&index.name)) == Action::Keep
            };
            if let Some(stays) = survivor(&indexes).filter(fits) {
                report.index = Some(stays.name.clone());
                report.n_lists = listed_n_lists(stays);
                return Ok(done);
            }
            Ok(Outcome::Failed(format!(
                "index '{}' was gone before it was ready",
                new.name
            )))
        }
    }
}

/// Drop what a failed create call left under `name`.
///
/// Up to 3.12.9 the server answers an index it could not train with an error
/// and keeps the index. Its name says it was trained, so the next call would
/// keep it, and it can answer no search. The name is this build's alone, so what
/// has it came from this build's own request. The state would not tell: another
/// caller's index is listed as `unusable` too in its first second.
///
/// One listed as `ready` is no remains. Only the answer to the request was lost,
/// and another caller may have dropped the old index for it already (s32).
async fn drop_remains(pool: &ArangoPool, collection: &str, name: &str) -> Result<(), ArangoError> {
    for index in vector_indexes(pool, collection).await? {
        if index.name == name && index.training_state.as_deref() != Some("ready") {
            drop_vector_index(pool, &index.id).await?;
        }
    }
    Ok(())
}

/// Why an index that was waited for to the deadline will never be trained, or
/// `None` when it still may be.
///
/// It is given up only when the plain list holds it as `unusable`. A server that
/// hides a build in flight from that list is still at work on one it leaves out.
/// Release 3.12.11 hides none, and lists a new index as `unusable` for about a
/// second, so there it is the full wait before this that tells the two apart
/// (s32).
///
/// The state and the message come from one entry of one list, so an index that
/// has just become ready is not judged by what an earlier list said of it.
async fn never_trained(
    pool: &ArangoPool,
    collection: &str,
    id: &str,
) -> Result<Option<String>, ArangoError> {
    let plain = index::list_indexes(pool, collection).await?;
    Ok(plain
        .into_iter()
        .find(|i| i.id == id && i.training_state.as_deref() == Some("unusable"))
        .map(|untrained| {
            untrained
                .error_message
                // The server sends an empty message in some answers.
                .filter(|message| !message.is_empty())
                .unwrap_or_else(|| "untrained".to_string())
        }))
}

/// The dimension of the stored vectors, or `None` when the rows do not all name
/// one model and one usable dimension.
///
/// It has to look at every row, so it gets the budget of a build and not the
/// client's 30 seconds: a first build of a large collection would otherwise
/// never start (s32).
async fn stored_dimension(
    pool: &ArangoPool,
    collection: &str,
    budget: Duration,
) -> Result<Option<u32>, ArangoError> {
    // Of each row only two short fields are asked for, never the vector. Two
    // groups are enough to know there is more than one.
    let aql = "RETURN (FOR e IN @@col \
               COLLECT model = e.model, dimension = e.dimension WITH COUNT INTO rows \
               LIMIT 2 RETURN { model, dimension, rows })";
    let bind = serde_json::json!({ "@col": collection });
    let target = ExecutionTarget::Reader;
    let groups = query::query_single_within(pool, aql, Some(&bind), target, budget).await?;
    let Some([group]) = groups
        .as_ref()
        .and_then(|g| g.as_array())
        .map(Vec::as_slice)
    else {
        return Ok(None);
    };
    Ok(group["dimension"]
        .as_u64()
        .filter(|d| (1..=MAX_DIMENSION).contains(d) && group["model"].is_string())
        .and_then(|d| u32::try_from(d).ok()))
}

/// What became of an index that was still building.
enum Settled {
    /// With every vector index on the field, the new one included.
    Ready(Vec<IndexInfo>),
    /// No longer listed: dropped by someone, or its build failed. With the vector
    /// indexes that are on the field instead.
    Gone(Vec<IndexInfo>),
    Pending,
}

/// Read the index list until `id` is ready or gone, or `deadline` passes.
async fn wait_until_settled(
    pool: &ArangoPool,
    collection: &str,
    id: &str,
    deadline: Instant,
) -> Result<Settled, ArangoError> {
    loop {
        if Instant::now() >= deadline {
            return Ok(Settled::Pending);
        }
        let listing = vector_indexes(pool, collection);
        let Ok(indexes) = tokio::time::timeout_at(deadline.into(), listing).await else {
            return Ok(Settled::Pending);
        };
        let indexes = indexes?;
        let Some(index) = indexes.iter().find(|index| index.id == id) else {
            return Ok(Settled::Gone(indexes));
        };
        if is_ready(index) {
            return Ok(Settled::Ready(indexes));
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Drop an index. One that is already gone is what was asked for.
async fn drop_vector_index(pool: &ArangoPool, id: &str) -> Result<(), ArangoError> {
    match index::drop_index(pool, id).await {
        Err(error) if !error.is_not_found() => Err(ArangoError::Request(format!(
            "could not drop vector index {id}: {error}"
        ))),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use serde_json::{Value, json};

    #[test]
    fn the_name_carries_the_trained_count() {
        assert_eq!(index_name(2048, 0xb), "hades_vec_2048_0000000b");
        assert_eq!(trained_count("hades_vec_2048_0000000b"), Some(2048));
        assert_eq!(trained_count("hades_vec_2048"), Some(2048));
        for other in [
            "idx_123",
            "hades_vec_",
            "hades_vec_12x",
            "hades_vec_+5",
            "hades_vec_5_",
            "hades_vec__0000000b",
            "hades_vec_5_b",
            "hades_vec_5_0000000B",
            "hades_vec_5_0000000g",
            "hades_vec_5_0000000b_1",
            "HADES_VEC_5",
            "",
        ] {
            assert_eq!(trained_count(other), None, "{other}");
        }
    }

    /// Whatever order the server lists them in, and whatever is listed beside
    /// them, every caller leaves the same index and drops only older ones (s32).
    #[test]
    fn the_survivor_is_one_for_every_caller() {
        let index = |id: &str, name: &str, state: &str| -> IndexInfo {
            serde_json::from_value(json!({
                "id": id, "name": name, "type": "vector", "fields": ["embedding"],
                "trainingState": state,
            }))
            .unwrap()
        };
        // By number and not by text, or 9 would come after 10. The trained count
        // and the name do not count here.
        let numbered = [
            index("embeddings/9", "hades_vec_900_ffffffff", "ready"),
            index("embeddings/10", "hades_vec_100_0000000a", "ready"),
            index("embeddings/8", "hades_vec_500", "ready"),
            index("embeddings/11", "hades_vec_900_0000000c", "training"),
            index("embeddings/12", "idx_12", "ready"),
        ];
        // The name decides where no id has a number.
        let unnumbered = [
            index("embeddings/a", "hades_vec_64_0000000b", "ready"),
            index("embeddings/b", "hades_vec_64_0000000a", "ready"),
        ];
        for (mut list, stays, mut go) in [
            (
                numbered.to_vec(),
                "embeddings/10",
                vec!["embeddings/8", "embeddings/9"],
            ),
            (unnumbered.to_vec(), "embeddings/a", vec!["embeddings/b"]),
        ] {
            go.sort();
            for turned in [false, true] {
                if turned {
                    list.reverse();
                }
                for _ in 0..list.len() {
                    list.rotate_left(1);
                    assert_eq!(survivor(&list).unwrap().id, stays);
                    let mut dropped: Vec<_> = superseded(&list).map(|i| i.id.as_str()).collect();
                    dropped.sort();
                    assert_eq!(dropped, go);
                }
            }
        }
        assert!(survivor(&numbered[3..]).is_none());
        assert_eq!(superseded(&numbered[3..]).count(), 0);
        // A status shows the build in flight, which is the newest.
        assert_eq!(current(&numbered).unwrap().id, "embeddings/11");
    }

    #[test]
    fn lists_are_the_square_root_of_the_rows() {
        for (rows, lists) in [
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 2),
            (300, 17),
            (1024, 32),
            (2000, 45),
            (100_000, 316),
        ] {
            assert_eq!(n_lists(rows), lists, "{rows}");
        }
    }

    #[test]
    fn probes_are_a_share_of_the_lists() {
        assert_eq!((candidates(10), candidates(1000)), (26, 1016));
        // (lists, trained, candidates, percent) -> probes
        for ((lists, trained, wanted, percent), probes) in [
            ((16, 1024, 26, 25), 4), // the benchmark pilot's setting
            ((45, 2000, 26, 25), 12),
            ((316, 100_000, 26, 25), 79),
            ((316, 100_000, 26, 0), 4), // the percent is held to 1..=100
            ((316, 100_000, 26, 250), 316),
            ((1, 5, 26, 25), 1),
        ] {
            assert_eq!(
                n_probe(lists, trained, wanted, percent),
                probes,
                "{lists} {trained} {wanted} {percent}"
            );
        }
    }

    #[test]
    fn n_probe_covers_a_large_limit() {
        assert_eq!(n_probe(17, 300, 26, 25), 6);
        assert_eq!(n_probe(45, 2000, 1016, 25), 45);
        assert_eq!(n_probe(316, 100_000, 1016, 25), 79);
    }

    #[test]
    fn the_plan_builds_keeps_rebuilds_and_drops() {
        use Action::*;
        // (rows, bar, rows at the last build) -> action
        for ((rows, bar, trained), action) in [
            ((1999, 2000, None), Leave),
            ((2000, 2000, None), Build),
            ((3999, 2000, Some(2000)), Keep),
            ((4000, 2000, Some(2000)), Rebuild),
            ((2500, 2000, Some(5000)), Rebuild),
            ((1500, 2000, Some(2000)), Keep),
            ((1000, 2000, Some(2000)), Drop),
            ((0, 2000, Some(0)), Drop),
            ((300, 2000, Some(300)), Keep), // built by hand below the bar
            ((600, 2000, Some(300)), Rebuild),
        ] {
            assert_eq!(plan(rows, bar, trained), action, "{rows} {bar} {trained:?}");
        }
    }

    #[test]
    fn vector_sources_come_from_the_profiles() {
        let mut got: Vec<_> = vector_sources()
            .iter()
            .map(|s| (s.collection, s.key_field, s.foreign_key))
            .collect();
        got.sort();
        assert_eq!(
            got,
            [
                ("codebase_embeddings", "chunk_key", "file_key"),
                ("embeddings", "chunk_key", "parent_key"),
                ("figure_embeddings", "figure_key", "parent_key"),
            ]
        );
    }

    #[test]
    fn vector_index_defaults_and_a_file_with_the_old_keys() {
        let default = VectorIndexConfig::default();
        assert_eq!((default.min_vectors, default.probe_percent), (2_000, 25));

        // A config file written before s32 must still load.
        let old: VectorIndexConfig =
            serde_yaml::from_str("default_n_probe: 10\nmetric: cosine\nauto_n_lists: true\n")
                .unwrap();
        assert_eq!((old.min_vectors, old.probe_percent), (2_000, 25));
    }

    #[test]
    fn index_info_reads_the_training_state() {
        let info: IndexInfo = serde_json::from_value(json!({
            "id": "embeddings/1", "type": "vector", "fields": ["embedding"],
            "isNewlyCreated": true,
            "trainingState": "unusable",
            "errorMessage": "too few rows",
        }))
        .unwrap();
        assert_eq!(info.is_newly_created, Some(true));
        assert_eq!(info.training_state.as_deref(), Some("unusable"));
        assert_eq!(info.error_message.as_deref(), Some("too few rows"));

        let bare: IndexInfo = serde_json::from_value(json!({
            "id": "embeddings/0", "type": "primary", "fields": ["_key"],
        }))
        .unwrap();
        assert_eq!(bare.is_newly_created, None);
        assert_eq!(bare.training_state, None);
        assert_eq!(bare.error_message, None);
    }

    // -- ensure (s32) ------------------------------------------------------

    /// A pool whose two sockets do not exist.
    fn dead_pool() -> (tempfile::TempDir, ArangoPool) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::HadesConfig::with_database("route_db");
        config.database.sockets.fallback = false;
        config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
        config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
        let pool = ArangoPool::from_config(&config).unwrap();
        (dir, pool)
    }

    const LONG: Duration = Duration::from_secs(20);
    /// The list with indexes still being built, and the one without.
    const PLAIN: &str = "GET index?collection=embeddings";
    const COUNT: &str = "GET collection/embeddings/count";
    const LIST: &str = "GET index?collection=embeddings&withHidden=true";
    const CREATE: &str = "POST index?collection=embeddings";
    const SHAPE: &str = "POST cursor";
    /// The names `scripted` builds under.
    const OURS_64: &str = "hades_vec_64_0000000a";
    const OURS_100: &str = "hades_vec_100_0000000a";
    const OURS_128: &str = "hades_vec_128_0000000a";

    fn cfg(min_vectors: u64) -> VectorIndexConfig {
        VectorIndexConfig {
            min_vectors,
            probe_percent: 25,
        }
    }

    fn count(rows: u64) -> Reply {
        Reply::page(json!({"count": rows}))
    }

    /// One model and one dimension, as the shape query answers.
    fn one_shape(rows: u64) -> Reply {
        Reply::page(json!({"hasMore": false,
            "result": [[{"model": "fixture-model", "dimension": 16, "rows": rows}]]}))
    }

    /// A vector index as the server lists it, with `extra` laid over it.
    fn vector(id: u32, name: &str, extra: Value) -> Value {
        let mut index = json!({
            "id": format!("embeddings/{id}"), "name": name, "type": "vector",
            "fields": ["embedding"], "trainingState": "ready",
            "params": {"metric": "cosine", "dimension": 16, "nLists": 8},
        });
        let extra = extra.as_object().unwrap().clone();
        index.as_object_mut().unwrap().extend(extra);
        index
    }

    fn listed(vectors: &[Value]) -> Reply {
        let mut indexes = vec![json!({
            "id": "embeddings/0", "name": "primary", "type": "primary", "fields": ["_key"],
        })];
        indexes.extend_from_slice(vectors);
        Reply::page(json!({"indexes": indexes}))
    }

    fn created(id: u32, name: &str, new: bool) -> Reply {
        Reply::page(vector(id, name, json!({"isNewlyCreated": new})))
    }

    fn dropped() -> Reply {
        Reply::page(json!({"error": false, "code": 200}))
    }

    fn refused(status: u16, number: u32, message: &str) -> Reply {
        let mut reply = Reply::page(json!({
            "error": true, "code": status, "errorNum": number, "errorMessage": message,
        }));
        reply.status = status;
        reply
    }

    /// Run `ensure` on `embeddings` against scripted replies. Gives the report
    /// and every request the server saw, in order.
    async fn scripted(
        replies: Vec<Reply>,
        min_vectors: u64,
        force: bool,
        budget: Duration,
    ) -> (IndexReport, Vec<String>) {
        let mut mock = Mock::new(replies).await;
        let cfg = cfg(min_vectors);
        let report = ensure_within(&mock.pool, &cfg, "embeddings", force, budget, 0xa).await;
        let mut seen = Vec::new();
        while let Ok((request, _)) = mock.events.try_recv() {
            seen.push(request);
        }
        (report, seen)
    }

    fn told(report: &IndexReport) -> (&'static str, Option<&str>) {
        (report.outcome, report.reason.as_deref())
    }

    #[tokio::test]
    async fn a_failed_build_is_reported_not_raised() {
        let (_dir, pool) = dead_pool();
        let report = ensure(&pool, &VectorIndexConfig::default(), "embeddings", false).await;
        assert_eq!(report.outcome, "failed");
        assert!(report.reason.is_some_and(|r| !r.is_empty()));
        assert_eq!(
            ensure_all(&pool, &VectorIndexConfig::default(), false)
                .await
                .len(),
            vector_sources().len()
        );
    }

    #[test]
    fn a_request_timeout_is_told_apart() {
        assert!(ArangoError::Request("request timed out after 110s".into()).is_request_timeout());
        assert!(!ArangoError::Request("other".into()).is_request_timeout());
    }

    #[tokio::test]
    async fn an_empty_collection_is_never_built_over() {
        for (bar, force) in [(0, false), (0, true), (2_000, true)] {
            let (report, seen) = scripted(vec![count(0), listed(&[])], bar, force, LONG).await;
            assert_eq!(
                (report.outcome, report.reason.as_deref()),
                ("none", Some("below_threshold")),
                "bar {bar} force {force}"
            );
            assert_eq!(seen, [COUNT, LIST]);
        }
    }

    /// The deployment notes give the way to another vector length by this. An
    /// index HADES did not name goes while there are rows, by a forced build, and
    /// never from an empty collection (s32).
    #[tokio::test]
    async fn an_index_hades_did_not_name_goes_only_while_there_are_rows() {
        let other = vector(1, "idx_1", json!({}));
        for force in [false, true] {
            let replies = vec![count(0), listed(std::slice::from_ref(&other))];
            let (report, seen) = scripted(replies, 64, force, LONG).await;
            assert_eq!(told(&report), ("none", Some("below_threshold")), "{force}");
            assert_eq!(seen, [COUNT, LIST], "{force}");
        }

        // Below the bar, at it, and over it.
        for rows in [32, 64, 100] {
            let ours = format!("hades_vec_{rows}_0000000a");
            let (report, seen) = scripted(
                vec![
                    count(rows),
                    listed(std::slice::from_ref(&other)),
                    one_shape(rows),
                    created(2, &ours, true),
                    listed(&[other.clone(), vector(2, &ours, json!({}))]),
                    dropped(),
                ],
                64,
                true,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("built", None), "{rows}");
            let drop_other = "DELETE index/embeddings/1";
            assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, LIST, drop_other]);
        }
    }

    #[tokio::test]
    async fn a_rebuild_drops_the_old_index_only_after_the_new_one_is_ready() {
        let old = vector(1, "hades_vec_64", json!({}));
        let training = vector(2, "hades_vec_128", json!({"trainingState": "training"}));
        let ready = vector(2, "hades_vec_128", json!({"trainingState": "ready"}));
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                created(2, "hades_vec_128", true),
                listed(&[old.clone(), training]),
                listed(&[old, ready]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "rebuilt", "{report:?}");
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(report.n_lists, Some(11));
        assert_eq!(
            seen,
            [
                COUNT,
                LIST,
                SHAPE,
                CREATE,
                LIST,
                LIST,
                "DELETE index/embeddings/1"
            ]
        );
    }

    /// The definition the server is sent. Built in the foreground, an index
    /// would keep every writer out until it was done (s32).
    #[tokio::test]
    async fn the_create_call_carries_the_rules_numbers() {
        let mut names = Vec::new();
        for _ in 0..2 {
            let mut mock = Mock::new(vec![
                count(100),
                listed(&[]),
                one_shape(100),
                created(1, "hades_vec_100", true),
                listed(&[vector(1, "hades_vec_100", json!({}))]),
            ])
            .await;
            let report = ensure(&mock.pool, &cfg(64), "embeddings", false).await;
            assert_eq!(told(&report), ("built", None));
            for before in [COUNT, LIST, SHAPE] {
                mock.event(before).await;
            }
            let mut sent = mock.event(CREATE).await;
            let name = sent.as_object_mut().unwrap().remove("name").unwrap();
            assert_eq!(trained_count(name.as_str().unwrap()), Some(100), "{name}");
            names.push(name);
            assert_eq!(
                sent,
                json!({
                    "type": "vector", "fields": ["embedding"], "inBackground": true,
                    "params": {"metric": "cosine", "dimension": 16, "nLists": 10, "defaultNProbe": 10},
                })
            );
        }
        // Two builds over the same rows never ask for the same name.
        assert_ne!(names[0], names[1]);
    }

    /// An index another caller is still building belongs to that build, and one
    /// HADES did not name goes only when it stood before this build (s32).
    #[tokio::test]
    async fn a_build_leaves_a_build_in_flight_and_a_new_index_it_did_not_name() {
        let old = vector(1, "hades_vec_64", json!({}));
        let ours = vector(2, "hades_vec_128", json!({}));
        let theirs = vector(3, "hades_vec_130", json!({"trainingState": "training"}));
        let other = vector(4, "idx_4", json!({}));
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                created(2, "hades_vec_128", true),
                listed(&[old, ours, theirs, other]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(told(&report), ("rebuilt", None));
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        let drop_old = "DELETE index/embeddings/1";
        assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, LIST, drop_old]);
    }

    #[tokio::test]
    async fn a_build_that_times_out_is_pending_and_keeps_the_old_index() {
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(&[vector(1, "hades_vec_64", json!({}))]),
                one_shape(128),
                Reply::blocked(json!({}), gate),
            ],
            64,
            false,
            Duration::from_millis(300),
        )
        .await;
        assert_eq!(
            (report.outcome, report.reason.as_deref()),
            ("pending", Some("build_timed_out"))
        );
        assert_eq!(report.index.as_deref(), Some(OURS_128));
        assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE]);
    }

    /// The read before a build goes through every row. Under the client's own
    /// 30 seconds, or a query's 60, a collection large enough to need an index
    /// would never get one (s32).
    #[tokio::test]
    async fn the_stored_shape_is_read_under_the_build_budget() {
        // Longer than both defaults, and seen in what the server is told.
        let mut mock = Mock::new(vec![count(64), listed(&[]), refused(500, 4, "stop here")]).await;
        let report = ensure(&mock.pool, &cfg(64), "embeddings", false).await;
        assert_eq!(report.outcome, "failed", "{report:?}");
        mock.event(COUNT).await;
        mock.event(LIST).await;
        let body = mock.event(SHAPE).await;
        let runtime = body["options"]["maxRuntime"].as_f64().unwrap();
        assert!(runtime >= BUILD_TIMEOUT.as_secs_f64(), "{runtime}");
        // Two short fields of each row, and never the vector.
        let aql = body["query"].as_str().unwrap();
        assert_eq!(aql.matches("e.").count(), 2, "{aql}");
        assert!(
            aql.contains("e.model") && aql.contains("e.dimension"),
            "{aql}"
        );

        // The client waits as long as the budget says, and not its default.
        let gate = std::sync::Arc::new(tokio::sync::Notify::new());
        let blocked = Reply::blocked(json!({}), gate);
        let (report, seen) = scripted(
            vec![count(64), listed(&[]), blocked],
            64,
            false,
            Duration::from_secs(1),
        )
        .await;
        assert_eq!(report.outcome, "failed", "{report:?}");
        let reason = report.reason.unwrap();
        assert!(reason.contains("request timed out after 1s"), "{reason}");
        assert_eq!(seen, [COUNT, LIST, SHAPE]);
    }

    #[tokio::test]
    async fn an_index_still_building_is_waited_for_and_not_built_twice() {
        let old = vector(1, "hades_vec_64", json!({}));
        let building = vector(2, "hades_vec_128", json!({"trainingState": "ingesting"}));
        let done = vector(2, "hades_vec_128", json!({}));

        // Still building when the budget ends, and `force` starts no second one.
        let (report, seen) = scripted(
            vec![
                count(130),
                listed(&[old.clone(), building.clone()]),
                listed(&[old.clone(), building.clone()]),
            ],
            64,
            true,
            Duration::ZERO,
        )
        .await;
        assert_eq!(
            (report.outcome, report.reason.as_deref()),
            ("pending", Some("build_timed_out"))
        );
        assert!(!seen.iter().any(|r| r == CREATE), "{seen:?}");

        // Done during the wait: kept, and the index it replaces goes.
        let (report, seen) = scripted(
            vec![
                count(130),
                listed(&[old.clone(), building]),
                listed(&[old.clone(), done.clone()]),
                count(130),
                listed(&[old, done]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "kept", "{report:?}");
        assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(
            seen,
            [COUNT, LIST, LIST, COUNT, LIST, "DELETE index/embeddings/1"]
        );
    }

    /// What 3.12.11 says of an index it has just made in the background.
    const NO_DATA: &str = "not enough training data for vector index";

    fn unusable(id: u32, name: &str, message: Option<&str>) -> Value {
        vector(
            id,
            name,
            json!({"trainingState": "unusable", "errorMessage": message}),
        )
    }

    #[tokio::test]
    async fn a_new_index_listed_as_unusable_is_waited_for() {
        // With the message is what 3.12.11 answers right after a create call in
        // the background.
        for message in [Some(NO_DATA), None] {
            let (report, seen) = scripted(
                vec![
                    count(64),
                    listed(&[]),
                    one_shape(64),
                    created(1, "hades_vec_64", true),
                    listed(&[unusable(1, "hades_vec_64", message)]),
                    listed(&[unusable(1, "hades_vec_64", message)]),
                    listed(&[vector(1, "hades_vec_64", json!({}))]),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("built", None), "{message:?}");
            assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, LIST, LIST, LIST]);
        }
    }

    #[tokio::test]
    async fn a_new_index_still_unusable_at_the_deadline_is_pending_and_both_stay() {
        let old = vector(1, "hades_vec_64", json!({}));
        for message in [Some(NO_DATA), None] {
            let mut replies = vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                created(2, "hades_vec_128", true),
            ];
            // More looks than the budget has time for.
            replies.extend(
                (0..8).map(|_| listed(&[old.clone(), unusable(2, "hades_vec_128", message)])),
            );
            let (report, seen) = scripted(replies, 64, false, Duration::from_millis(600)).await;
            assert_eq!(
                told(&report),
                ("pending", Some("build_timed_out")),
                "{message:?}"
            );
            assert_eq!(report.index.as_deref(), Some("hades_vec_128"));
            assert!(!seen.iter().any(|r| r.starts_with("DELETE")), "{seen:?}");
        }
    }

    #[tokio::test]
    async fn a_found_index_listed_as_unusable_is_waited_for() {
        let ready = || listed(&[vector(1, "hades_vec_64", json!({}))]);
        for message in [Some(NO_DATA), None] {
            let (report, seen) = scripted(
                vec![
                    count(64),
                    listed(&[unusable(1, "hades_vec_64", message)]),
                    listed(&[unusable(1, "hades_vec_64", message)]),
                    ready(),
                    count(64),
                    ready(),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("kept", None), "{message:?}");
            assert_eq!(seen, [COUNT, LIST, LIST, LIST, COUNT, LIST]);
        }
    }

    #[tokio::test]
    async fn a_found_index_that_never_trains_is_dropped_at_the_deadline() {
        // Listed in full and still untrained: no build is running that could
        // end this, and without the drop every later call would wait again.
        // The server sends an empty message in some answers. It tells nothing.
        for (message, reason) in [
            (Some(NO_DATA), NO_DATA),
            (None, "untrained"),
            (Some(""), "untrained"),
        ] {
            let found = || listed(&[unusable(1, "hades_vec_64", message)]);
            let (report, seen) = scripted(
                vec![count(64), found(), found(), dropped()],
                64,
                false,
                Duration::ZERO,
            )
            .await;
            assert_eq!(told(&report), ("failed", Some(reason)));
            assert_eq!(seen, [COUNT, LIST, PLAIN, "DELETE index/embeddings/1"]);
        }
    }

    #[tokio::test]
    async fn an_index_that_appears_during_the_wait_is_never_dropped() {
        // The call waits for the first index. When that is done, another caller
        // has just made the second, and the budget ends before it is trained.
        let first = vector(1, "hades_vec_64", json!({}));
        let second = unusable(2, "hades_vec_65", Some(NO_DATA));
        let both = || listed(&[first.clone(), second.clone()]);
        let mut replies = vec![
            count(65),
            listed(&[vector(
                1,
                "hades_vec_64",
                json!({"trainingState": "training"}),
            )]),
            listed(std::slice::from_ref(&first)),
            count(65),
        ];
        // Every look from here on, more than the budget has time for.
        replies.extend((0..8).map(|_| both()));
        let (report, seen) = scripted(replies, 64, false, Duration::from_millis(600)).await;
        assert_eq!(told(&report), ("pending", Some("build_timed_out")));
        assert_eq!(report.index.as_deref(), Some("hades_vec_65"));
        assert!(!seen.iter().any(|r| r.starts_with("DELETE")), "{seen:?}");
    }

    #[tokio::test]
    async fn an_index_that_is_ready_at_the_last_look_is_not_dropped() {
        // Unusable when the wait ended, trained by the time the plain list is read.
        let (report, seen) = scripted(
            vec![
                count(64),
                listed(&[unusable(1, "hades_vec_64", Some(NO_DATA))]),
                listed(&[vector(1, "hades_vec_64", json!({}))]),
            ],
            64,
            false,
            Duration::ZERO,
        )
        .await;
        assert_eq!(told(&report), ("pending", Some("build_timed_out")));
        assert_eq!(seen, [COUNT, LIST, PLAIN]);
    }

    #[tokio::test]
    async fn a_found_index_still_hidden_at_the_deadline_is_pending_and_stays() {
        for message in [Some(NO_DATA), None] {
            let found = || listed(&[unusable(1, "hades_vec_64", message)]);
            let (report, seen) = scripted(
                vec![count(64), found(), listed(&[])],
                64,
                false,
                Duration::ZERO,
            )
            .await;
            assert_eq!(
                told(&report),
                ("pending", Some("build_timed_out")),
                "{message:?}"
            );
            assert_eq!(seen, [COUNT, LIST, PLAIN]);
        }
    }

    #[tokio::test]
    async fn force_keeps_the_build_it_waited_for() {
        // The build that ends during this call is the one `--force` asked for.
        // Building again would drop it, and a build longer than the budget could
        // go round like that without end.
        let building = vector(1, "hades_vec_64", json!({"trainingState": "training"}));
        let ready = || listed(&[vector(1, "hades_vec_64", json!({}))]);
        let (report, seen) = scripted(
            vec![count(64), listed(&[building]), ready(), count(64), ready()],
            64,
            true,
            LONG,
        )
        .await;
        assert_eq!(told(&report), ("kept", None));
        assert_eq!(seen, [COUNT, LIST, LIST, COUNT, LIST]);
    }

    #[tokio::test]
    async fn the_build_a_call_waited_for_is_kept_over_a_larger_old_index() {
        // The rule would keep either one, and by trained count the old one wins.
        let old = vector(1, "hades_vec_64", json!({}));
        let building = vector(2, "hades_vec_60", json!({"trainingState": "training"}));
        let both = || listed(&[old.clone(), vector(2, "hades_vec_60", json!({}))]);
        for force in [true, false] {
            let (report, seen) = scripted(
                vec![
                    count(60),
                    listed(&[old.clone(), building.clone()]),
                    both(),
                    count(60),
                    both(),
                    dropped(),
                ],
                64,
                force,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("kept", None), "force {force}");
            assert_eq!(
                report.index.as_deref(),
                Some("hades_vec_60"),
                "force {force}"
            );
            let drop_old = "DELETE index/embeddings/1";
            assert_eq!(seen, [COUNT, LIST, LIST, COUNT, LIST, drop_old]);
        }
    }

    #[tokio::test]
    async fn a_finished_rebuild_of_a_halved_collection_is_kept() {
        // The largest trained count is the index to replace here, not the one
        // that replaces it. Choosing by size alone would build a second time.
        let (report, seen) = scripted(
            vec![
                count(100),
                listed(&[
                    vector(1, "hades_vec_256", json!({})),
                    vector(2, "hades_vec_100", json!({})),
                ]),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "kept", "{report:?}");
        assert_eq!(report.index.as_deref(), Some("hades_vec_100"));
        assert_eq!(seen, [COUNT, LIST, "DELETE index/embeddings/1"]);
    }

    #[tokio::test]
    async fn force_rebuilds_a_collection_that_halved_to_under_the_bar() {
        // The rule alone would drop here. An operator who asks for a build must
        // not get a drop.
        let old = vector(1, "hades_vec_64", json!({}));
        let new = vector(2, "hades_vec_32", json!({}));
        let (report, seen) = scripted(
            vec![
                count(32),
                listed(std::slice::from_ref(&old)),
                one_shape(32),
                created(2, "hades_vec_32", true),
                listed(&[old.clone(), new.clone()]),
                dropped(),
            ],
            64,
            true,
            LONG,
        )
        .await;
        assert_eq!(told(&report), ("rebuilt", None));
        assert_eq!(report.index.as_deref(), Some("hades_vec_32"));
        let drop_old = "DELETE index/embeddings/1";
        assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, LIST, drop_old]);

        // The next call without force keeps it, though it is below the bar.
        let (report, seen) = scripted(vec![count(32), listed(&[new])], 64, false, LONG).await;
        assert_eq!(told(&report), ("kept", None));
        assert_eq!(seen, [COUNT, LIST]);

        // Over no rows there is nothing to build from: the index goes.
        let (report, seen) =
            scripted(vec![count(0), listed(&[old]), dropped()], 64, true, LONG).await;
        assert_eq!(told(&report), ("dropped", Some("below_threshold")));
        assert_eq!(seen, [COUNT, LIST, drop_old]);
    }

    #[tokio::test]
    async fn an_old_index_in_the_way_is_dropped_and_the_build_runs_once_more() {
        let old = vector(1, "hades_vec_64", json!({}));
        let ready = || listed(&[vector(2, "hades_vec_64", json!({}))]);
        let (report, seen) = scripted(
            vec![
                count(64),
                listed(std::slice::from_ref(&old)),
                one_shape(64),
                created(1, "hades_vec_64", false),
                dropped(),
                created(2, "hades_vec_64", true),
                ready(),
            ],
            64,
            true,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "rebuilt", "{report:?}");
        let drop_old = "DELETE index/embeddings/1";
        assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, drop_old, CREATE, LIST]);
    }

    #[tokio::test]
    async fn what_a_failed_create_leaves_behind_is_dropped() {
        // Up to 3.12.9 the server answers an error and keeps the untrained
        // index, with no training state to tell it by.
        let old = vector(1, "hades_vec_64", json!({"trainingState": null}));
        let remains = vector(2, OURS_128, json!({"trainingState": null}));
        let both = [old.clone(), remains];
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                refused(400, 10, "too few training points"),
                listed(&both),
                listed(&both),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "failed");
        assert!(
            report
                .reason
                .is_some_and(|r| r.contains("too few training points"))
        );
        // The old index stays: it was not what the server refused.
        assert_eq!(
            seen,
            [
                COUNT,
                LIST,
                PLAIN,
                SHAPE,
                CREATE,
                LIST,
                PLAIN,
                "DELETE index/embeddings/2"
            ]
        );
    }

    fn deletes(seen: &[String]) -> Vec<&str> {
        seen.iter()
            .filter_map(|request| request.strip_prefix("DELETE index/embeddings/"))
            .collect()
    }

    /// The end of the name another caller's index has, and its state. An older
    /// binary writes no end.
    const THEIRS: [(&str, &str); 5] = [
        ("", "ready"),
        ("", "training"),
        ("", "unusable"),
        ("_0000000b", "ready"),
        ("_0000000b", "unusable"),
    ];

    /// Two callers build over the same rows, and only this one's create fails.
    /// The other caller drops the old index once its own is ready, so if this one
    /// dropped the other's, none would be left (s32).
    #[tokio::test]
    async fn a_failed_create_never_drops_another_callers_index() {
        for (tag, state) in THEIRS {
            let old = vector(1, "hades_vec_64", json!({}));
            let name = format!("hades_vec_128{tag}");
            let theirs = vector(3, &name, json!({"trainingState": state}));
            // It appears between this caller's list and its failed create.
            let (report, seen) = scripted(
                vec![
                    count(128),
                    listed(std::slice::from_ref(&old)),
                    one_shape(128),
                    refused(500, 4, "internal"),
                    listed(&[old, theirs]),
                    dropped(),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(report.outcome, "failed", "{name} {state}");
            assert_eq!(deletes(&seen), Vec::<&str>::new(), "{name} {state}");
        }
    }

    /// The same, while this caller was handed the old index back and tries once
    /// more.
    #[tokio::test]
    async fn a_failed_second_create_never_drops_another_callers_index() {
        for (tag, state) in THEIRS {
            let old = vector(1, "hades_vec_64", json!({}));
            let name = format!("hades_vec_64{tag}");
            let theirs = vector(3, &name, json!({"trainingState": state}));
            let (report, seen) = scripted(
                vec![
                    count(64),
                    listed(std::slice::from_ref(&old)),
                    one_shape(64),
                    created(1, "hades_vec_64", false),
                    dropped(),
                    refused(500, 4, "internal"),
                    listed(&[theirs]),
                    dropped(),
                ],
                64,
                true,
                LONG,
            )
            .await;
            assert_eq!(report.outcome, "failed", "{name} {state}");
            assert_eq!(deletes(&seen), ["1"], "{name} {state}");
        }
    }

    #[tokio::test]
    async fn what_a_failed_second_create_leaves_behind_is_dropped() {
        let (report, seen) = scripted(
            vec![
                count(64),
                listed(&[vector(1, "hades_vec_64", json!({}))]),
                one_shape(64),
                created(1, "hades_vec_64", false),
                dropped(),
                refused(400, 10, "too few training points"),
                listed(&[
                    vector(2, OURS_64, json!({"trainingState": "unusable"})),
                    vector(3, "hades_vec_64_0000000b", json!({})),
                ]),
                dropped(),
            ],
            64,
            true,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "failed", "{report:?}");
        assert_eq!(deletes(&seen), ["1", "2"]);
    }

    /// The create call made the index and only its answer was lost. Another
    /// caller may have taken it over by the time this one looks, and dropped the
    /// old one for it (s32).
    #[tokio::test]
    async fn drop_remains_leaves_a_ready_index() {
        let old = vector(1, "hades_vec_64", json!({}));
        for (state, gone) in [("ready", vec![]), ("training", vec!["2"])] {
            let made = vector(2, OURS_128, json!({"trainingState": state}));
            let (report, seen) = scripted(
                vec![
                    count(128),
                    listed(std::slice::from_ref(&old)),
                    one_shape(128),
                    refused(500, 4, "internal"),
                    listed(&[old.clone(), made]),
                    dropped(),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(report.outcome, "failed", "{state}");
            assert_eq!(deletes(&seen), gone, "{state}");
        }
    }

    /// Nothing is sent for a name no profile holds, not even the question
    /// whether the database is managed (s32).
    #[tokio::test]
    async fn ensure_refuses_a_collection_no_profile_names_before_any_io() {
        for collection in ["documents", "../../_api/version", "..", "a\nb", ""] {
            let mut mock = Mock::with_policy_responses(Vec::new()).await;
            let report = ensure(&mock.pool, &cfg(64), collection, true).await;
            assert_eq!(report.outcome, "failed");
            let reason = report.reason.unwrap();
            assert!(reason.contains("is not a vector collection"), "{reason}");
            assert!(mock.events.try_recv().is_err(), "{collection}");
        }
    }

    #[test]
    fn a_refused_collection_is_shown_escaped_and_cut() {
        let refusal = check_collection("a\n\u{1b}[31mb").unwrap_err();
        assert!(
            refusal.starts_with(r"'a\n\u{1b}[31mb' is not a vector collection."),
            "{refusal}"
        );
        let refusal = check_collection(&"k".repeat(500)).unwrap_err();
        let shown = format!("'{}\u{2026}' is not a vector collection.", "k".repeat(64));
        assert!(refusal.starts_with(&shown), "{refusal}");
    }

    /// The server answers a create of a definition it already has with the index
    /// that has it. One that was not there before is another caller's fresh
    /// build, and it is as good as the one asked for (s32).
    #[tokio::test]
    async fn another_callers_index_handed_back_is_taken_over() {
        // 130 rows give the same 11 lists as 128, and so the same definition.
        for name in ["hades_vec_128", "hades_vec_128_0000000b", "hades_vec_130"] {
            let old = vector(1, "hades_vec_64", json!({}));
            let (report, seen) = scripted(
                vec![
                    count(128),
                    listed(std::slice::from_ref(&old)),
                    one_shape(128),
                    created(3, name, false),
                    listed(&[old, vector(3, name, json!({}))]),
                    dropped(),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("rebuilt", None), "{name}");
            assert_eq!(report.index.as_deref(), Some(name));
            assert_eq!(deletes(&seen), ["1"], "{name}");
        }

        // One HADES did not name is not taken over, and not dropped either.
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(&[]),
                one_shape(128),
                created(3, "idx_3", false),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "failed");
        assert!(report.reason.is_some_and(|r| r.contains("'idx_3'")));
        assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE]);
    }

    /// An index built before the name had its second part is still ours (s32).
    #[tokio::test]
    async fn both_forms_of_the_name_follow_the_rule() {
        for name in ["hades_vec_64", "hades_vec_64_0000000b"] {
            let found = vector(1, name, json!({}));
            let only = || listed(std::slice::from_ref(&found));

            let (report, seen) = scripted(vec![count(64), only()], 64, false, LONG).await;
            assert_eq!(told(&report), ("kept", None), "{name}");
            assert_eq!(report.index.as_deref(), Some(name));
            assert_eq!(seen, [COUNT, LIST]);

            let new = vector(2, OURS_128, json!({}));
            let (report, seen) = scripted(
                vec![
                    count(128),
                    only(),
                    one_shape(128),
                    created(2, OURS_128, true),
                    listed(&[found.clone(), new]),
                    dropped(),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("rebuilt", None), "{name}");
            assert_eq!(deletes(&seen), ["1"], "{name}");

            let (report, seen) =
                scripted(vec![count(32), only(), dropped()], 64, false, LONG).await;
            assert_eq!(report.outcome, "dropped", "{name}");
            assert_eq!(deletes(&seen), ["1"], "{name}");
        }
    }

    /// Two calls that both report success must not leave the field empty. `Y`
    /// stands, a forced rebuild has just made `X` ready, and a plain call lists
    /// both. By count or by name the plain call would keep `Y`, which the
    /// rebuild drops (s32).
    #[tokio::test]
    async fn two_callers_never_drop_each_others_index() {
        let gone = || refused(404, 1212, "index not found");
        for y in ["hades_vec_70_0000000a", "hades_vec_64_ffffffff"] {
            for builder_first in [true, false] {
                let old = vector(1, y, json!({}));
                let both = || listed(&[old.clone(), vector(2, OURS_64, json!({}))]);
                let (by_builder, by_plain) = if builder_first {
                    (dropped(), gone())
                } else {
                    (gone(), dropped())
                };
                let (rebuilt, builder) = scripted(
                    vec![
                        count(64),
                        listed(std::slice::from_ref(&old)),
                        one_shape(64),
                        created(2, OURS_64, true),
                        both(),
                        by_builder,
                    ],
                    64,
                    true,
                    LONG,
                )
                .await;
                let (kept, plain) =
                    scripted(vec![count(64), both(), by_plain], 64, false, LONG).await;
                assert_eq!((rebuilt.outcome, kept.outcome), ("rebuilt", "kept"));
                assert_eq!((deletes(&builder), deletes(&plain)), (vec!["1"], vec!["1"]));
                for report in [&rebuilt, &kept] {
                    assert_eq!(report.index.as_deref(), Some(OURS_64), "{y}");
                }
            }
        }
    }

    /// This caller's index is ready, and so is a newer one of another caller.
    /// The newer one stays for both, so this caller's own goes (s32).
    #[tokio::test]
    async fn a_builder_gives_way_to_a_newer_ready_index() {
        let old = vector(1, "hades_vec_64", json!({}));
        let ours = vector(2, OURS_128, json!({}));
        let theirs = vector(3, "hades_vec_130_0000000b", json!({}));
        let (report, seen) = scripted(
            vec![
                count(128),
                listed(std::slice::from_ref(&old)),
                one_shape(128),
                created(2, OURS_128, true),
                listed(&[old, ours, theirs]),
                dropped(),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(told(&report), ("rebuilt", None));
        assert_eq!(report.index.as_deref(), Some("hades_vec_130_0000000b"));
        assert_eq!(report.n_lists, Some(8)); // as listed, not this build's 11
        assert_eq!(deletes(&seen), ["1", "2"]);
    }

    /// The same for a call that waited for one build while a newer one ended.
    /// Forced, it still starts no build of its own (s32).
    #[tokio::test]
    async fn a_build_waited_for_gives_way_to_a_newer_ready_index() {
        let waited = |state| vector(2, "hades_vec_64", json!({"trainingState": state}));
        let newer = vector(3, "hades_vec_60", json!({}));
        for force in [false, true] {
            let (report, seen) = scripted(
                vec![
                    count(64),
                    listed(&[waited("training")]),
                    listed(&[waited("ready")]),
                    count(64),
                    listed(&[waited("ready"), newer.clone()]),
                    dropped(),
                ],
                64,
                force,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("kept", None), "{force}");
            assert_eq!(report.index.as_deref(), Some("hades_vec_60"), "{force}");
            assert_eq!(seen[3..], [COUNT, LIST, "DELETE index/embeddings/2"]);
        }
    }

    /// A build over 128 rows beside an index of 64, whose own index is no longer
    /// in the list that comes back after the create call.
    async fn build_gone(after: &[Value]) -> (IndexReport, Vec<String>) {
        scripted(
            vec![
                count(128),
                listed(&[vector(1, "hades_vec_64", json!({}))]),
                one_shape(128),
                created(2, OURS_128, true),
                listed(after),
            ],
            64,
            false,
            LONG,
        )
        .await
    }

    /// Another caller tidied between two looks: its newer index was ready, so
    /// this caller's went. The field has a good index, and that is no failure
    /// (s32).
    #[tokio::test]
    async fn a_build_whose_index_was_replaced_reports_the_newer_one() {
        let old = vector(1, "hades_vec_64", json!({}));
        let newer = vector(3, "hades_vec_130_0000000b", json!({}));
        for after in [vec![newer.clone()], vec![old, newer]] {
            let (report, seen) = build_gone(&after).await;
            assert_eq!(told(&report), ("rebuilt", None));
            assert_eq!(report.index.as_deref(), Some("hades_vec_130_0000000b"));
            assert_eq!(report.n_lists, Some(8));
            assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, LIST]);
        }
    }

    #[tokio::test]
    async fn a_build_whose_index_is_gone_does_not_hide_behind_an_older_one() {
        let newer = |extra| vector(3, "hades_vec_130_0000000b", extra);
        let shape = |metric: &str, dimension: u32| json!({"params": {"metric": metric, "dimension": dimension, "nLists": 8}});
        for after in [
            vec![],
            vec![vector(1, "hades_vec_64", json!({}))],
            // An older one the rule would keep is still not what was asked for.
            vec![vector(1, "hades_vec_128", json!({}))],
            // Newer, but not ready, not HADES's own, or not fit for the rows.
            vec![newer(json!({"trainingState": "training"}))],
            vec![vector(3, "idx_3", json!({}))],
            vec![vector(3, "hades_vec_64_0000000b", json!({}))],
            vec![newer(shape("l2", 16))],
            vec![newer(shape("cosine", 32))],
        ] {
            let (report, seen) = build_gone(&after).await;
            let words = "index 'hades_vec_128_0000000a' was gone before it was ready";
            assert_eq!(told(&report), ("failed", Some(words)), "{after:?}");
            assert_eq!(report.index, None, "{after:?}");
            assert_eq!(deletes(&seen), Vec::<&str>::new(), "{after:?}");
        }
    }

    /// The build a forced call waited for is gone. A newer one that came up
    /// meanwhile replaced it and is as fresh, so no other is started. One that
    /// was ready before the call is what `force` was to replace (s32).
    #[tokio::test]
    async fn a_forced_call_takes_the_index_that_replaced_the_build_it_waited_for() {
        let building = vector(2, "hades_vec_64", json!({"trainingState": "training"}));
        let newer = vector(3, "hades_vec_60", json!({}));
        let only = || listed(std::slice::from_ref(&newer));
        let (report, seen) = scripted(
            vec![
                count(64),
                listed(std::slice::from_ref(&building)),
                only(),
                count(64),
                only(),
            ],
            64,
            true,
            LONG,
        )
        .await;
        assert_eq!(told(&report), ("kept", None));
        assert_eq!(report.index.as_deref(), Some("hades_vec_60"));
        assert_eq!(seen, [COUNT, LIST, LIST, COUNT, LIST]);

        for there in [vector(1, "hades_vec_60", json!({})), newer.clone()] {
            let only = || listed(std::slice::from_ref(&there));
            let made = vector(4, OURS_64, json!({}));
            let (report, seen) = scripted(
                vec![
                    count(64),
                    listed(&[there.clone(), building.clone()]),
                    only(),
                    count(64),
                    only(),
                    one_shape(64),
                    created(4, OURS_64, true),
                    listed(&[there.clone(), made]),
                    dropped(),
                ],
                64,
                true,
                LONG,
            )
            .await;
            assert_eq!(told(&report), ("rebuilt", None), "{there}");
            assert!(seen.iter().any(|r| r == CREATE), "{there}");
        }
    }

    /// Two builds end close together and a plain call tidies between them. Each
    /// caller sees one of the lists there can be at that time (s32).
    #[tokio::test]
    async fn a_plain_call_between_two_builds_leaves_one() {
        let y = || vector(1, "hades_vec_200", json!({}));
        let x = || vector(2, "hades_vec_100_0000000b", json!({}));
        let z = |state| vector(3, OURS_100, json!({"trainingState": state}));
        // What the first builder, the plain call and the second builder see.
        for (first_sees, plain_sees, second_sees) in [
            // All three once both are ready.
            (
                vec![y(), x(), z("ready")],
                vec![y(), x(), z("ready")],
                vec![y(), x(), z("ready")],
            ),
            // The first builder before the second index is ready.
            (
                vec![y(), x(), z("training")],
                vec![y(), x(), z("ready")],
                vec![x(), z("ready")],
            ),
            // The plain call before the second index is there.
            (vec![y(), x()], vec![y(), x()], vec![y(), x(), z("ready")]),
        ] {
            let mut left = vec!["1", "2", "3"];
            for (made, sees) in [(2, &first_sees), (3, &second_sees)] {
                let name = sees
                    .iter()
                    .find(|i| i["id"] == format!("embeddings/{made}"));
                let name = name.unwrap()["name"].as_str().unwrap();
                let (report, seen) = scripted(
                    vec![
                        count(100),
                        listed(&[y()]),
                        one_shape(100),
                        created(made, name, true),
                        listed(sees),
                    ],
                    64,
                    false,
                    LONG,
                )
                .await;
                assert_eq!(report.outcome, "rebuilt", "{report:?}");
                left.retain(|id| !deletes(&seen).contains(id));
            }
            let (report, seen) =
                scripted(vec![count(100), listed(&plain_sees)], 64, false, LONG).await;
            assert_eq!(report.outcome, "kept", "{report:?}");
            left.retain(|id| !deletes(&seen).contains(id));
            assert_eq!(left, ["3"], "{first_sees:?} {plain_sees:?}");
        }
    }

    /// The newer index is the current one, also where an older one was trained
    /// on more rows, and also where only the older one would still fit (s32).
    #[tokio::test]
    async fn the_plan_is_applied_to_the_survivor() {
        for (rows, older, newer, action) in [
            (100, "hades_vec_128", "hades_vec_100", Action::Keep),
            (128, "hades_vec_128", "hades_vec_64", Action::Rebuild),
        ] {
            let both = [vector(9, older, json!({})), vector(10, newer, json!({}))];
            let mock = Mock::new(vec![count(rows), listed(&both)]).await;
            let status = status(&mock.pool, &cfg(64), "embeddings").await.unwrap();
            assert_eq!(status.index.as_deref(), Some(newer));
            assert_eq!(status.other_vector_indexes, ["embeddings/9"]);
            assert_eq!(status.action, action);
        }
    }

    /// What two builds at once can leave. Whatever order the server lists them
    /// in, the newer one stays, so two calls that tidy at once keep one (s32).
    #[tokio::test]
    async fn the_next_call_leaves_one_of_two_indexes_of_one_count() {
        let first = vector(1, "hades_vec_64_0000000c", json!({}));
        let second = vector(2, "hades_vec_64_0000000b", json!({}));
        for both in [[&first, &second], [&second, &first]] {
            let both = both.map(Clone::clone);
            let (report, seen) =
                scripted(vec![count(64), listed(&both), dropped()], 64, false, LONG).await;
            assert_eq!(told(&report), ("kept", None));
            assert_eq!(report.index.as_deref(), Some("hades_vec_64_0000000b"));
            assert_eq!(deletes(&seen), ["1"]);
        }
    }

    #[tokio::test]
    async fn without_a_training_state_the_plain_list_tells_a_build_in_flight() {
        let old = vector(1, "hades_vec_64", json!({"trainingState": null}));
        let new = vector(2, "hades_vec_128", json!({"trainingState": null}));
        let both = [old.clone(), new];
        let mut mock = Mock::new(vec![
            count(130),
            listed(&both),
            listed(std::slice::from_ref(&old)),
        ])
        .await;
        let status = status(&mock.pool, &cfg(64), "embeddings").await.unwrap();
        assert_eq!(status.index.as_deref(), Some("hades_vec_128"));
        assert_eq!(status.training_state.as_deref(), Some("building"));
        assert_eq!(status.other_vector_indexes, ["embeddings/1"]);
        for expected in [COUNT, LIST, PLAIN] {
            mock.event(expected).await;
        }

        // In flight, then finished: the old one goes only then.
        let (report, seen) = scripted(
            vec![
                count(130),
                listed(&both),
                listed(std::slice::from_ref(&old)),
                listed(&both),
                listed(&both),
                count(130),
                listed(&both),
                listed(&both),
                dropped(),
            ],
            64,
            false,
            LONG,
        )
        .await;
        assert_eq!(report.outcome, "kept", "{report:?}");
        assert_eq!(
            seen,
            [
                COUNT,
                LIST,
                PLAIN,
                LIST,
                PLAIN,
                COUNT,
                LIST,
                PLAIN,
                "DELETE index/embeddings/1"
            ]
        );
    }

    #[tokio::test]
    async fn status_checks_the_collection() {
        use crate::db::segment::harness::{assert_refused, assert_sent, unreachable_pool};
        let (_dir, pool) = unreachable_pool();
        let cfg = VectorIndexConfig::default();
        for collection in ["../../_api/version", "..", "a\nb", ""] {
            assert_refused(status(&pool, &cfg, collection).await);
        }
        assert_sent(status(&pool, &cfg, "embeddings").await);
    }

    /// The id a drop sends comes from the server's list. One that would leave
    /// the path is refused, and the report says so (s37).
    #[tokio::test]
    async fn a_drop_checks_the_id_the_server_listed() {
        let (_dir, pool) = crate::db::segment::harness::unreachable_pool();
        let refusal = "was refused because";
        for id in ["../1", "embeddings/..", "embeddings/1/2", "1", ""] {
            let error = drop_vector_index(&pool, id).await.unwrap_err().to_string();
            assert!(error.contains(refusal), "{id}: {error}");
        }
        let sent = drop_vector_index(&pool, "embeddings/1").await;
        let error = sent.unwrap_err().to_string();
        assert!(!error.contains(refusal), "{error}");
    }

    #[tokio::test]
    async fn a_failure_no_drop_can_cure_leaves_the_old_index() {
        for failure in [
            refused(400, 10, "bad parameter"),
            refused(403, 11, "not allowed"),
            refused(409, 1207, "duplicate name"),
            refused(500, 4, "internal"),
            refused(503, 503, "try later"),
        ] {
            let status = failure.status;
            let (report, seen) = scripted(
                vec![
                    count(128),
                    listed(&[vector(1, "hades_vec_64", json!({}))]),
                    one_shape(128),
                    failure,
                    listed(&[vector(1, "hades_vec_64", json!({}))]),
                ],
                64,
                false,
                LONG,
            )
            .await;
            assert_eq!(report.outcome, "failed", "{status}");
            assert!(
                report
                    .reason
                    .is_some_and(|r| r.contains(&status.to_string()))
            );
            assert_eq!(seen, [COUNT, LIST, SHAPE, CREATE, LIST], "{status}");
        }
    }
}

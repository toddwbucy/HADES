//! The workspace store: four collections, three entry points and a
//! hash-chained history (g8).
//!
//! Every write is one transaction that changes its rows and appends its event,
//! or does nothing. A string that came from a caller reaches ArangoDB only as
//! an AQL bind variable, in a JSON body or through `db::crud`. The only request
//! paths built here hold one of the four fixed collection names, and those go
//! through `db::segment` too: s37's rule has no exception for a name of our own.
//! A stored pointer always passes the segment helpers, so a later build can open
//! its row by path.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::model::*;
use crate::db::query::{self, FoldLimits};
use crate::db::segment::collection_segment;
use crate::db::transaction::MAX_TRANSACTION_BYTES;
use crate::db::{ArangoClient, ArangoError, ArangoPool, crud, index, transaction};
use crate::dispatch::HandlerError;
use crate::palette::{self, Effect, Held, Kind};
use crate::reading::record_hash;

/// The most one ArangoDB reply to a read may hold (g8).
///
/// A reply is held whole before it is parsed, so this and not the row count is
/// what bounds a read's memory: at most this much on the wire beside a page of
/// at most `MAX_REPLY_BYTES`. The two batches below keep under it at their
/// worst. An event holds a request of up to 256 KiB, which is three times that
/// if ArangoDB escapes text outside ASCII, so four events are about 3.2 MiB. An
/// entry's 12,000 bytes are six times that when all are control characters, so
/// forty entries are about 3 MiB.
const READ_REPLY_BYTES: usize = 4 * 1024 * 1024;
const EVENT_BATCH: usize = 4;
const ENTRY_BATCH: usize = 40;

/// What ArangoDB may use for one read statement. Rows are sorted by key and
/// position alone, so this is room for a long history and not for its bodies.
const READ_SERVER_BYTES: u64 = 64 * 1024 * 1024;

/// A workspace row, as stored.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Workspace {
    #[serde(rename = "_key")]
    key: String,
    format: u32,
    name: String,
    purpose: String,
    discarded: bool,
    created_by: Caller,
    created_at: String,
    updated_at: String,
    /// The number of the last entry added. It never goes down, so an entry's
    /// number is never used twice.
    entry_seq: u64,
    live_entries: u64,
    event_seq: u64,
    last_event_hash: String,
    /// `None` on a row made before s52, and in a database that held no palette
    /// when it was made. Both read as the database's default.
    #[serde(default)]
    palette: Option<PaletteRef>,
}

impl Workspace {
    /// What a read returns of it.
    fn view(&self) -> Value {
        json!({
            "id": self.key,
            "name": self.name,
            "purpose": self.purpose,
            "discarded": self.discarded,
            "created_by": self.created_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "live_entries": self.live_entries,
            "event_seq": self.event_seq,
            "palette": self.palette,
        })
    }

    fn receipt(&self, changed: bool, extra: Value) -> Value {
        let mut receipt =
            json!({"workspace": self.key, "sequence": self.event_seq, "changed": changed});
        if let (Some(receipt), Value::Object(extra)) = (receipt.as_object_mut(), extra) {
            receipt.extend(extra);
        }
        receipt
    }
}

/// What the write and decide commands have in common once their shapes passed.
enum Operation {
    Write(WriteOp),
    Decide(DecideOp),
}

impl Operation {
    /// The workspace the operation names. `create` names none.
    fn workspace(&self) -> Option<&str> {
        match self {
            Self::Write(WriteOp::Create { .. }) => None,
            Self::Write(
                WriteOp::Rename { workspace, .. }
                | WriteOp::Add { workspace, .. }
                | WriteOp::Change { workspace, .. }
                | WriteOp::Remove { workspace, .. }
                | WriteOp::Discard { workspace }
                | WriteOp::Restore { workspace },
            )
            | Self::Decide(
                DecideOp::Delete { workspace } | DecideOp::PaletteSet { workspace, .. },
            ) => Some(workspace),
        }
    }
}

/// One accepted request: who sent it, and the identity a repeat is known by.
struct Call {
    /// The event's key. It covers the caller's name, so two credentials can
    /// both send `r1`.
    key: String,
    request_id: String,
    operation: &'static str,
    caller: Caller,
    label: Option<String>,
    request: Value,
    request_hash: String,
}

impl Call {
    fn new(
        request: &impl Serialize,
        request_id: &str,
        label: Option<&str>,
        operation: &'static str,
        caller: Option<&Caller>,
    ) -> Result<Self, HandlerError> {
        let caller = caller.ok_or_else(|| {
            HandlerError::ServiceError(
                "workspace command reached its handler with no caller".into(),
            )
        })?;
        let request = serde_json::to_value(request).map_err(json_error)?;
        Ok(Self {
            key: record_hash(&json!([caller.name, request_id])),
            request_id: request_id.into(),
            operation,
            caller: caller.clone(),
            label: label.map(str::to_owned),
            request_hash: record_hash(&json!({"request": request, "caller": caller})),
            request,
        })
    }

    /// The answer to a request whose id already has an event.
    fn replay(&self, event: &Value) -> Result<Value, HandlerError> {
        if event["request_hash"] != self.request_hash.as_str() {
            return Err(HandlerError::Conflict(format!(
                "request_id '{}' was used by this credential with a different payload",
                self.request_id
            )));
        }
        Ok(event["receipt"].clone())
    }

    /// Count one more event on `workspace`, and return the receipt and the
    /// event that holds it.
    fn seal(&self, workspace: &mut Workspace, at: &str, extra: Value) -> (Value, Value) {
        workspace.event_seq += 1;
        workspace.updated_at = at.into();
        let receipt = workspace.receipt(true, extra);
        let mut event = json!({
            "_key": self.key,
            "format": ROW_FORMAT,
            "workspace": workspace.key,
            "sequence": workspace.event_seq,
            "operation": self.operation,
            "caller": self.caller,
            "label": self.label,
            "at": at,
            "request": self.request,
            "request_hash": self.request_hash,
            "receipt": receipt,
            "previous_hash": workspace.last_event_hash,
        });
        let hash = event_hash(&event);
        event["event_hash"] = json!(hash);
        workspace.last_event_hash = hash;
        (receipt, event)
    }
}

/// The hash of an event row, with its own `event_hash` field left out.
///
/// `_id` and `_rev` are left out too: ArangoDB sets them after the hash is
/// made. So the hash of a stored row and of the event `history` returns are the
/// same.
pub fn event_hash(event: &Value) -> String {
    let mut unsigned = event.clone();
    if let Some(fields) = unsigned.as_object_mut() {
        for name in ["_id", "_rev", "event_hash"] {
            fields.remove(name);
        }
    }
    record_hash(&unsigned)
}

fn db_error(source: ArangoError) -> HandlerError {
    HandlerError::Query {
        context: source.to_string(),
        source,
    }
}

fn json_error(error: serde_json::Error) -> HandlerError {
    db_error(error.into())
}

/// Whether ArangoDB said that a collection is not there: error 1203, and not
/// any 404. A missing database is a 404 too (1228), and reading that as "no
/// collection yet" would report a mistyped database as an empty one.
fn no_collection(error: &ArangoError) -> bool {
    matches!(
        error,
        ArangoError::Api {
            status: 404,
            error_num: 1203,
            ..
        }
    )
}

/// As `no_collection`, or the collection is there and the document is not.
fn no_document(error: &ArangoError) -> bool {
    no_collection(error)
        || matches!(
            error,
            ArangoError::Api {
                status: 404,
                error_num: 1202,
                ..
            }
        )
}

/// Whether ArangoDB refused a change because its transaction is full (g8).
/// Error 32 alone does not say so: a query that needs too much memory gets the
/// same number, and only the text tells them apart.
fn too_large(error: &HandlerError) -> bool {
    matches!(
        error,
        HandlerError::Query {
            source: ArangoError::Api { error_num: 32, message, .. },
            ..
        } if names_transaction_size(message)
    )
}

fn names_transaction_size(message: &str) -> bool {
    message
        .to_ascii_lowercase()
        .contains("transaction size limit")
}

fn missing(collection: &str, key: &str) -> HandlerError {
    HandlerError::DocumentNotFound {
        collection: collection.into(),
        key: key.into(),
    }
}

// ---------------------------------------------------------------------------
// The collections
// ---------------------------------------------------------------------------

/// Make the four collections and their indexes if they are missing. It asks
/// for each collection first and creates only a missing one, so a login that
/// may not create a collection can still call it once they exist (build step 3).
pub async fn ensure_collections(pool: &ArangoPool) -> Result<(), HandlerError> {
    for name in COLLECTIONS {
        let segment = collection_segment(name).map_err(db_error)?;
        let path = format!("collection/{segment}/properties");
        let (properties, made) = match pool.writer().get(&path).await {
            Ok(properties) => (properties, false),
            Err(error) if no_collection(&error) => {
                match crud::create_collection(pool, name, Some(2)).await {
                    // 1207: another call made it since the question above.
                    Ok(_)
                    | Err(ArangoError::Api {
                        error_num: 1207, ..
                    }) => {}
                    Err(error) => return Err(db_error(error)),
                }
                let properties = pool.writer().get(&path).await.map_err(db_error)?;
                (properties, true)
            }
            Err(error) => return Err(db_error(error)),
        };
        if properties["type"] != 2 {
            return Err(HandlerError::Conflict(format!(
                "collection '{name}' is not a document collection, and the workspace store writes only document collections"
            )));
        }
        if made && [ENTRIES, EVENTS].contains(&name) {
            index::ensure_lookup_index(pool, name, "workspace")
                .await
                .map_err(db_error)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Writes
// ---------------------------------------------------------------------------

/// Run one write. A request sent again under the same id returns the first
/// result.
pub async fn write(pool: &ArangoPool, request: WriteRequest) -> Result<Value, HandlerError> {
    request.check()?;
    let call = Call::new(
        &request,
        &request.request_id,
        request.label.as_deref(),
        request.operation.name(),
        request.caller.as_ref(),
    )?;
    let mut picked = None;
    match &request.operation {
        WriteOp::Create {
            palette,
            palette_version,
            ..
        } => {
            ensure_collections(pool).await?;
            picked = pick(pool, palette.as_deref(), *palette_version).await?;
        }
        WriteOp::Add { entries, .. } => {
            // A repeat is answered before its pointers are looked at: a row can
            // have gone since the first call, and the first result still stands.
            // The lookup inside the transaction remains the authority.
            match crud::get_document(pool, EVENTS, &call.key).await {
                Ok(event) => return call.replay(&event),
                Err(error) if no_document(&error) => {}
                Err(error) => return Err(db_error(error)),
            }
            check_targets(pool, entries).await?;
        }
        _ => {}
    }
    let operation = Operation::Write(request.operation);
    transact(pool, call, operation, picked, MAX_TRANSACTION_BYTES).await
}

/// Run one decision, which the service layer holds for the credential that owns
/// the database.
pub async fn decide(pool: &ArangoPool, request: DecideRequest) -> Result<Value, HandlerError> {
    decide_in(pool, request, MAX_TRANSACTION_BYTES).await
}

/// As `decide`, in a transaction that holds at most `transaction_bytes` of
/// changes. For tests only (g8 step 1): a `delete` passes the real limit only
/// with some 100,000 rows, which is more than a test database can be given. It
/// goes away with the one-transaction `delete`, which s40 replaces with a
/// staged one.
#[cfg(feature = "test-support")]
pub async fn decide_within(
    pool: &ArangoPool,
    request: DecideRequest,
    transaction_bytes: u64,
) -> Result<Value, HandlerError> {
    decide_in(pool, request, transaction_bytes).await
}

async fn decide_in(
    pool: &ArangoPool,
    request: DecideRequest,
    transaction_bytes: u64,
) -> Result<Value, HandlerError> {
    request.check()?;
    let call = Call::new(
        &request,
        &request.request_id,
        request.label.as_deref(),
        request.operation.name(),
        request.caller.as_ref(),
    )?;
    let picked = match &request.operation {
        DecideOp::PaletteSet {
            palette,
            palette_version,
            ..
        } => pick(pool, Some(palette), *palette_version).await?,
        DecideOp::Delete { .. } => None,
    };
    let operation = Operation::Decide(request.operation);
    transact(pool, call, operation, picked, transaction_bytes).await
}

/// The palette a call puts on its workspace (s52).
///
/// It is read before the transaction, whose collections stay the store's own. No
/// apply changes a palette's kinds or removes one, so what is held here is still
/// held in the transaction.
async fn pick(
    pool: &ArangoPool,
    name: Option<&str>,
    version: Option<u32>,
) -> Result<Option<PaletteRef>, HandlerError> {
    let held = palette::held(pool).await.map_err(db_error)?;
    let row = choose(pool.database(), &held, name, version)?;
    Ok(row.map(|row| PaletteRef {
        name: row.palette.palette.clone(),
        version: row.palette.version,
    }))
}

/// The row that a name and a version, a name alone, or neither stands for.
/// `None` when neither is given and the database has no default.
///
/// `held` is in the order of `palette::held`, so the first row of a name is its
/// newest version.
fn choose<'a>(
    database: &str,
    held: &'a [Held],
    name: Option<&str>,
    version: Option<u32>,
) -> Result<Option<&'a Held>, HandlerError> {
    let Some(name) = name else {
        return Ok(held.iter().find(|row| row.default));
    };
    if held.is_empty() {
        return Err(invalid(
            "palette",
            format!("database '{database}' holds no palette"),
        ));
    }
    let named = || held.iter().filter(|row| row.palette.palette == name);
    let Some(newest) = named().next() else {
        let all: Vec<String> = held
            .iter()
            .map(|row| format!("{} version {}", row.palette.palette, row.palette.version))
            .collect();
        return Err(invalid(
            "palette",
            format!(
                "database '{database}' holds no palette '{name}'. It holds {}",
                all.join(", ")
            ),
        ));
    };
    let Some(version) = version else {
        return Ok(Some(newest));
    };
    let row = named().find(|row| row.palette.version == version);
    row.map(Some).ok_or_else(|| {
        let versions: Vec<String> = named().map(|row| row.palette.version.to_string()).collect();
        invalid(
            "palette_version",
            format!(
                "database '{database}' holds palette '{name}' in version {}, and not in version {version}",
                versions.join(", ")
            ),
        )
    })
}

/// Refuse the first pointer whose row this database does not hold.
///
/// It runs before the transaction, which can read only the collections it
/// declares. A row can go away a moment after any check.
async fn check_targets(pool: &ArangoPool, entries: &[NewEntry]) -> Result<(), HandlerError> {
    let mut targets = Vec::new();
    let mut wanted: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (index, entry) in entries.iter().enumerate() {
        let (NewEntry::Item { target, .. } | NewEntry::Pin { target, .. }) = entry else {
            continue;
        };
        let name = format!("entries[{index}].target");
        let (collection, key) =
            split_target(target).map_err(|reason| invalid(name.clone(), reason))?;
        wanted.entry(collection).or_default().insert(key);
        targets.push((name, target));
    }
    let mut held = BTreeSet::new();
    for (collection, keys) in wanted {
        // `_id` and not `_key`: ArangoDB also resolves a collection by its
        // number and a view by its name, and a row found that way answers with
        // another collection's name. So neither passes for the pointer sent,
        // and a number cannot reach a collection the pointer rule refuses.
        let rows = fetch(
            pool,
            "FOR r IN @@collection FILTER r._key IN @keys RETURN r._id",
            json!({"@collection": collection, "keys": keys}),
            MAX_ADD,
        )
        .await;
        match rows {
            Ok(rows) => held.extend(rows.iter().filter_map(Value::as_str).map(str::to_owned)),
            // 1208: a name ArangoDB allows for no collection.
            Err(ArangoError::Api {
                error_num: 1208, ..
            }) => {}
            Err(error) if no_collection(&error) => {}
            Err(error) => return Err(db_error(error)),
        }
    }
    match targets
        .into_iter()
        .find(|(_, target)| !held.contains(target.as_str()))
    {
        Some((name, target)) => Err(invalid(
            name,
            format!("no row '{target}' in database '{}'", pool.database()),
        )),
        None => Ok(()),
    }
}

/// Run one call in one transaction over the three collections it can touch.
async fn transact(
    pool: &ArangoPool,
    call: Call,
    operation: Operation,
    picked: Option<PaletteRef>,
    transaction_bytes: u64,
) -> Result<Value, HandlerError> {
    let workspace = operation.workspace().map(str::to_owned);
    // `run_within` carries only an `ArangoError` out of its closure. The
    // typed refusal goes through this slot, and the error beside it makes the
    // transaction abort.
    let refusal = Arc::new(Mutex::new(None));
    let slot = refusal.clone();
    let collections = vec![WORKSPACES.into(), ENTRIES.into(), EVENTS.into()];
    let run = move |client| async move {
        let tx = Tx {
            client,
            call,
            // Taken under the lock, so the times of a workspace's events never
            // run against their sequence. A fixed width keeps them sortable.
            at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true),
            picked,
            transaction_bytes,
        };
        tx.apply(operation).await.map_err(|error| {
            *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
            ArangoError::Request("workspace call refused".into())
        })
    };
    let result =
        transaction::run_within(pool, collections, Vec::new(), transaction_bytes, (), run).await;
    result.map_err(|source| {
        let refused = refusal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        match (refused, workspace) {
            (Some(error), _) => error,
            // The transaction could not begin, because this database has no
            // workspace collections yet. So it does not hold the workspace.
            (None, Some(workspace)) if no_collection(&source) => missing(WORKSPACES, &workspace),
            (None, _) => db_error(source),
        }
    })
}

/// One call inside its transaction.
struct Tx {
    client: ArangoClient,
    call: Call,
    at: String,
    /// What a `create` or a `palette_set` puts on its workspace. See `pick`.
    picked: Option<PaletteRef>,
    /// The size limit this transaction began with.
    transaction_bytes: u64,
}

impl Tx {
    async fn apply(&self, operation: Operation) -> Result<Value, HandlerError> {
        if let Some(event) = self.row(EVENTS, &self.call.key).await? {
            return self.call.replay(&event);
        }
        match operation {
            Operation::Write(WriteOp::Create { name, purpose, .. }) => {
                self.create(name, purpose).await
            }
            Operation::Write(WriteOp::Rename {
                workspace,
                name,
                purpose,
            }) => {
                let workspace = self.writable(&workspace).await?;
                self.rename(workspace, name, purpose).await
            }
            Operation::Write(WriteOp::Add { workspace, entries }) => {
                let workspace = self.writable(&workspace).await?;
                self.add(workspace, &entries).await
            }
            Operation::Write(WriteOp::Change {
                workspace,
                entry,
                revision,
                excerpt,
                note,
                seen,
                text,
            }) => {
                let workspace = self.writable(&workspace).await?;
                let fields = [
                    ("excerpt", "item", excerpt.map(Value::from)),
                    ("note", "pin", note.map(Value::from)),
                    ("seen", "pin", seen.map(Value::from)),
                    ("text", "note", text.map(Value::from)),
                ];
                self.change(workspace, &entry, revision, fields).await
            }
            Operation::Write(WriteOp::Remove {
                workspace,
                entry,
                revision,
            }) => {
                let workspace = self.writable(&workspace).await?;
                self.remove(workspace, &entry, revision).await
            }
            Operation::Write(WriteOp::Discard { workspace }) => {
                self.set_discarded(&workspace, true).await
            }
            Operation::Write(WriteOp::Restore { workspace }) => {
                self.set_discarded(&workspace, false).await
            }
            Operation::Decide(DecideOp::Delete { workspace }) => self.delete(&workspace).await,
            Operation::Decide(DecideOp::PaletteSet { workspace, .. }) => {
                let workspace = self.writable(&workspace).await?;
                self.set_palette(workspace).await
            }
        }
    }

    async fn create(&self, name: String, purpose: String) -> Result<Value, HandlerError> {
        let mut workspace = Workspace {
            key: format!("{:016x}", rand::random::<u64>()),
            format: ROW_FORMAT,
            // The name rule measures the trimmed name, so that is what is kept.
            name: name.trim().to_owned(),
            purpose,
            discarded: false,
            created_by: self.call.caller.clone(),
            created_at: self.at.clone(),
            updated_at: self.at.clone(),
            entry_seq: 0,
            live_entries: 0,
            event_seq: 0,
            last_event_hash: String::new(),
            palette: self.picked.clone(),
        };
        let extra = json!({"name": workspace.name, "palette": workspace.palette});
        let (receipt, event) = self.call.seal(&mut workspace, &self.at, extra);
        self.insert(WORKSPACES, &[to_row(&workspace)?]).await?;
        self.insert(EVENTS, &[event]).await?;
        Ok(receipt)
    }

    async fn rename(
        &self,
        mut workspace: Workspace,
        name: Option<String>,
        purpose: Option<String>,
    ) -> Result<Value, HandlerError> {
        let name = name.map_or_else(|| workspace.name.clone(), |name| name.trim().to_owned());
        let purpose = purpose.unwrap_or_else(|| workspace.purpose.clone());
        if name == workspace.name && purpose == workspace.purpose {
            return Ok(workspace.receipt(false, json!({})));
        }
        workspace.name = name;
        workspace.purpose = purpose;
        self.finish(workspace, json!({})).await
    }

    /// Only the workspace row changes. An entry keeps what it holds.
    async fn set_palette(&self, mut workspace: Workspace) -> Result<Value, HandlerError> {
        let extra = json!({"palette": self.picked});
        if workspace.palette == self.picked {
            return Ok(workspace.receipt(false, extra));
        }
        workspace.palette = self.picked.clone();
        self.finish(workspace, extra).await
    }

    async fn add(
        &self,
        mut workspace: Workspace,
        entries: &[NewEntry],
    ) -> Result<Value, HandlerError> {
        self.check_notes(&workspace.key, entries).await?;
        let held = self.held_items(&workspace.key, entries).await?;
        let (results, rows) = plan_add(&mut workspace, entries, held, &self.call, &self.at)?;
        let extra = json!({"entries": results});
        if rows.is_empty() {
            return Ok(workspace.receipt(false, extra));
        }
        self.insert(ENTRIES, &rows).await?;
        self.finish(workspace, extra).await
    }

    /// Refuse the first note that sits on something other than a live entry.
    async fn check_notes(&self, workspace: &str, entries: &[NewEntry]) -> Result<(), HandlerError> {
        let on: Vec<(usize, &str)> = entries
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| match entry {
                NewEntry::Note { on: Some(on), .. } => Some((index, on.as_str())),
                _ => None,
            })
            .collect();
        if on.is_empty() {
            return Ok(());
        }
        let ids: BTreeSet<&str> = on.iter().map(|(_, id)| *id).collect();
        let live = self
            .aql(
                "FOR e IN @@entries \
                 FILTER e._key IN @ids AND e.workspace == @workspace AND e.removed == false \
                 RETURN e._key",
                json!({"@entries": ENTRIES, "ids": ids, "workspace": workspace}),
            )
            .await?;
        match on.iter().find(|(_, id)| !live.iter().any(|key| key == id)) {
            Some((index, id)) => Err(invalid(
                format!("entries[{index}].on"),
                format!("no live entry '{id}' in workspace '{workspace}'"),
            )),
            None => Ok(()),
        }
    }

    /// The number of the live item with no excerpt on each target of the call
    /// that has one.
    async fn held_items(
        &self,
        workspace: &str,
        entries: &[NewEntry],
    ) -> Result<HashMap<String, u64>, HandlerError> {
        let targets: BTreeSet<&str> = entries
            .iter()
            .filter_map(|entry| match entry {
                NewEntry::Item {
                    target,
                    excerpt: None,
                } => Some(target.as_str()),
                _ => None,
            })
            .collect();
        if targets.is_empty() {
            return Ok(HashMap::new());
        }
        let rows = self
            .aql(
                "FOR e IN @@entries \
                 FILTER e.workspace == @workspace AND e.kind == \"item\" \
                 AND e.removed == false AND e.excerpt == null AND e.target IN @targets \
                 RETURN {target: e.target, seq: e.seq}",
                json!({"@entries": ENTRIES, "workspace": workspace, "targets": targets}),
            )
            .await?;
        rows.iter()
            .map(|row| Ok((text(row, "target")?.to_owned(), number(row, "seq")?)))
            .collect()
    }

    async fn change(
        &self,
        workspace: Workspace,
        id: &str,
        revision: u64,
        fields: [(&str, &str, Option<Value>); 4],
    ) -> Result<Value, HandlerError> {
        let mut entry = self.live_entry(id, revision).await?;
        if !change_entry(&mut entry, fields)? {
            let extra = json!({"entry": id, "revision": revision});
            return Ok(workspace.receipt(false, extra));
        }
        entry["revision"] = json!(revision + 1);
        entry["changed_by"] = json!(self.call.caller);
        entry["changed_at"] = json!(self.at);
        self.replace(ENTRIES, id, &entry).await?;
        let extra = json!({"entry": id, "revision": revision + 1});
        self.finish(workspace, extra).await
    }

    async fn remove(
        &self,
        mut workspace: Workspace,
        id: &str,
        revision: u64,
    ) -> Result<Value, HandlerError> {
        let mut entry = self.live_entry(id, revision).await?;
        entry["removed"] = json!(true);
        entry["removed_by"] = json!(self.call.caller);
        entry["removed_at"] = json!(self.at);
        entry["revision"] = json!(revision + 1);
        self.replace(ENTRIES, id, &entry).await?;
        workspace.live_entries = workspace.live_entries.saturating_sub(1);
        let extra = json!({"entry": id, "revision": revision + 1});
        self.finish(workspace, extra).await
    }

    async fn set_discarded(&self, id: &str, discarded: bool) -> Result<Value, HandlerError> {
        let mut workspace = self.workspace(id).await?;
        if workspace.discarded == discarded {
            return Ok(workspace.receipt(false, json!({})));
        }
        workspace.discarded = discarded;
        self.finish(workspace, json!({})).await
    }

    /// Erase the workspace, its entries and its history, then record that. The
    /// one event left continues the erased chain, and it is what a repeat of
    /// this request is answered from. The request ids of the erased events are
    /// forgotten with them.
    async fn delete(&self, id: &str) -> Result<Value, HandlerError> {
        let workspace = self.workspace(id).await?;
        if !workspace.discarded {
            return Err(HandlerError::Conflict(format!(
                "workspace '{id}' is not discarded, and delete erases only a discarded workspace"
            )));
        }
        // Both are exact row counts: neither ever skips a number, and only a
        // whole `delete` erases a row.
        let (entries, events) = (workspace.entry_seq, workspace.event_seq);
        // Removed entries and events have no cap, so a workspace can outgrow
        // one transaction, and then every delete of it fails here. ArangoDB's
        // own refusal is read and no count is checked first: what a row is
        // charged varies, so a safe count would refuse workspaces that fit.
        // A stopgap: s40 makes `delete` staged (g8).
        self.erase_all(workspace).await.map_err(|error| {
            if !too_large(&error) {
                return error;
            }
            HandlerError::Conflict(format!(
                "workspace '{id}' holds {entries} entries, removed ones included, and {events} events. A delete erases them in one transaction, and one transaction holds at most {} bytes of changes. This delete passed that size, was refused, and erased nothing",
                self.transaction_bytes
            ))
        })
    }

    async fn erase_all(&self, mut workspace: Workspace) -> Result<Value, HandlerError> {
        let id = &workspace.key;
        let entries = self.erase(ENTRIES, "workspace", id).await?;
        let events = self.erase(EVENTS, "workspace", id).await?;
        self.erase(WORKSPACES, "_key", id).await?;
        let extra = json!({"entries_erased": entries, "events_erased": events});
        let (receipt, event) = self.call.seal(&mut workspace, &self.at, extra);
        self.insert(EVENTS, &[event]).await?;
        Ok(receipt)
    }

    /// Append the event of a change and store the workspace it moved.
    async fn finish(&self, mut workspace: Workspace, extra: Value) -> Result<Value, HandlerError> {
        let (receipt, event) = self.call.seal(&mut workspace, &self.at, extra);
        self.replace(WORKSPACES, &workspace.key, &to_row(&workspace)?)
            .await?;
        self.insert(EVENTS, &[event]).await?;
        Ok(receipt)
    }

    async fn workspace(&self, id: &str) -> Result<Workspace, HandlerError> {
        let row = self
            .row(WORKSPACES, id)
            .await?
            .ok_or_else(|| missing(WORKSPACES, id))?;
        serde_json::from_value(row).map_err(json_error)
    }

    async fn writable(&self, id: &str) -> Result<Workspace, HandlerError> {
        let workspace = self.workspace(id).await?;
        if workspace.discarded {
            return Err(HandlerError::Conflict(format!(
                "workspace '{id}' is discarded and takes no write until it is restored"
            )));
        }
        Ok(workspace)
    }

    /// The entry, when it is live and at the revision the call names. Its id
    /// starts with its workspace's id, which `check` has compared.
    async fn live_entry(&self, id: &str, revision: u64) -> Result<Value, HandlerError> {
        let entry = self
            .row(ENTRIES, id)
            .await?
            .ok_or_else(|| missing(ENTRIES, id))?;
        // Before the revision, which a removal also moves: "was removed" says
        // why no newer revision would pass either.
        if entry["removed"] == true {
            return Err(HandlerError::Conflict(format!("entry '{id}' was removed")));
        }
        let held = number(&entry, "revision")?;
        if held != revision {
            return Err(HandlerError::Conflict(format!(
                "entry '{id}' is at revision {held}, not {revision}"
            )));
        }
        Ok(entry)
    }

    async fn row(
        &self,
        collection: &'static str,
        key: &str,
    ) -> Result<Option<Value>, HandlerError> {
        let rows = self
            .aql(
                "FOR r IN @@collection FILTER r._key == @key LIMIT 1 \
                 RETURN UNSET(r, \"_id\", \"_rev\")",
                json!({"@collection": collection, "key": key}),
            )
            .await?;
        Ok(rows.into_iter().next())
    }

    /// Insert rows through the Document API, which answers for each row and
    /// reports a refused one inside a successful reply.
    async fn insert(&self, collection: &'static str, rows: &[Value]) -> Result<(), HandlerError> {
        let segment = collection_segment(collection).map_err(db_error)?;
        let reply = self
            .client
            .post(&format!("document/{segment}"), &json!(rows))
            .await
            .map_err(db_error)?;
        // A row refused for the transaction's size keeps its number and text,
        // which `delete` reads. The status is what ArangoDB answers with when
        // error 32 refuses a whole statement: a row's own error carries none.
        let oversized = reply.as_array().and_then(|acks| {
            acks.iter().find_map(|ack| {
                let message = ack["errorMessage"].as_str()?;
                (ack["errorNum"] == 32 && names_transaction_size(message)).then_some((ack, message))
            })
        });
        if let Some((ack, message)) = oversized {
            return Err(db_error(ArangoError::Api {
                status: 500,
                error_num: 32,
                message: message.into(),
                body: ack.clone(),
            }));
        }
        let stored = reply.as_array().is_some_and(|acks| {
            acks.len() == rows.len()
                && acks
                    .iter()
                    .zip(rows)
                    .all(|(ack, row)| ack["error"] != true && ack["_key"] == row["_key"])
        });
        if !stored {
            return Err(db_error(ArangoError::Request(format!(
                "{collection} did not store every row of a workspace write"
            ))));
        }
        Ok(())
    }

    async fn replace(
        &self,
        collection: &'static str,
        key: &str,
        row: &Value,
    ) -> Result<(), HandlerError> {
        self.aql(
            "REPLACE @key WITH @row IN @@collection",
            json!({"@collection": collection, "key": key, "row": row}),
        )
        .await
        .map(drop)
    }

    /// Remove every row whose `field` is `value`, and return how many.
    async fn erase(
        &self,
        collection: &'static str,
        field: &'static str,
        value: &str,
    ) -> Result<u64, HandlerError> {
        let counts = self
            .aql(
                "LET erased = (FOR r IN @@collection FILTER r.@field == @value \
                 REMOVE r IN @@collection RETURN 1) RETURN LENGTH(erased)",
                json!({"@collection": collection, "field": field, "value": value}),
            )
            .await?;
        counts.first().and_then(Value::as_u64).ok_or_else(|| {
            db_error(ArangoError::Request(format!(
                "{collection} returned no count of its erased rows"
            )))
        })
    }

    /// Run AQL inside the transaction. No statement here returns more rows than
    /// one workspace has live entries, so the first batch is the whole answer.
    async fn aql(&self, statement: &str, bind: Value) -> Result<Vec<Value>, HandlerError> {
        let reply = self
            .client
            .post(
                "cursor",
                &json!({
                    "query": statement, "bindVars": bind, "batchSize": MAX_LIVE_ENTRIES + 1,
                    "ttl": 30, "options": {"maxRuntime": 30},
                }),
            )
            .await
            .map_err(db_error)?;
        query::completed_rows(&reply).cloned().map_err(db_error)
    }
}

fn to_row(workspace: &Workspace) -> Result<Value, HandlerError> {
    serde_json::to_value(workspace).map_err(json_error)
}

fn number(row: &Value, field: &str) -> Result<u64, HandlerError> {
    row[field].as_u64().ok_or_else(|| malformed(field))
}

fn text<'a>(row: &'a Value, field: &str) -> Result<&'a str, HandlerError> {
    row[field].as_str().ok_or_else(|| malformed(field))
}

fn malformed(field: &str) -> HandlerError {
    db_error(ArangoError::Request(format!(
        "a stored workspace row has no usable '{field}'"
    )))
}

/// Number the new entries of an `add`, count them on `workspace`, and return
/// one result for each entry sent and the rows to insert.
///
/// `held` maps a target to the live item with no excerpt that already points at
/// it. Such an item is not written again, and that holds within one call too.
fn plan_add(
    workspace: &mut Workspace,
    entries: &[NewEntry],
    mut held: HashMap<String, u64>,
    call: &Call,
    at: &str,
) -> Result<(Vec<Value>, Vec<Value>), HandlerError> {
    let id = |seq: u64| format!("{}-{seq}", workspace.key);
    let mut seq = workspace.entry_seq;
    let mut results = Vec::with_capacity(entries.len());
    let mut rows = Vec::new();
    for entry in entries {
        let plain = match entry {
            NewEntry::Item {
                target,
                excerpt: None,
            } => Some(target),
            _ => None,
        };
        if let Some(&seq) = plain.and_then(|target| held.get(target)) {
            results.push(json!({"id": id(seq), "seq": seq, "added": false}));
            continue;
        }
        seq += 1;
        if let Some(target) = plain {
            held.insert(target.clone(), seq);
        }
        results.push(json!({"id": id(seq), "seq": seq, "added": true}));
        let mut row = json!({
            "_key": id(seq),
            "format": ROW_FORMAT,
            "workspace": workspace.key,
            "seq": seq,
            "added_by": call.caller,
            "label": call.label,
            "added_at": at,
            "revision": 1,
            "removed": false,
            "removed_by": null,
            "removed_at": null,
            "changed_by": null,
            "changed_at": null,
        });
        // The kind and the fields that belong to it, spelled as on the wire.
        let Value::Object(fields) = serde_json::to_value(entry).map_err(json_error)? else {
            return Err(malformed("kind"));
        };
        for (field, value) in fields {
            row[field] = value;
        }
        if matches!(entry, NewEntry::Pin { .. }) {
            row["seen"] = json!(false);
        }
        rows.push(row);
    }
    let live = workspace.live_entries + rows.len() as u64;
    if live > MAX_LIVE_ENTRIES {
        return Err(HandlerError::Conflict(format!(
            "workspace '{}' holds {} live entries and one workspace holds at most {MAX_LIVE_ENTRIES}. This call adds {}",
            workspace.key,
            workspace.live_entries,
            rows.len()
        )));
    }
    workspace.entry_seq = seq;
    workspace.live_entries = live;
    Ok((results, rows))
}

/// Put the named fields into an entry, and say whether that changed it. Each
/// field comes with the one kind that holds it.
fn change_entry(
    entry: &mut Value,
    fields: [(&str, &str, Option<Value>); 4],
) -> Result<bool, HandlerError> {
    let kind = text(entry, "kind")?.to_owned();
    let mut changed = false;
    for (field, holder, value) in fields {
        let Some(value) = value else { continue };
        if kind != holder {
            return Err(invalid(field, format!("a {kind} holds no {field}")));
        }
        changed |= entry[field] != value;
        entry[field] = value;
    }
    Ok(changed)
}

// ---------------------------------------------------------------------------
// Reads
// ---------------------------------------------------------------------------

/// Answer one read. It never makes a collection.
pub async fn read(pool: &ArangoPool, request: ReadRequest) -> Result<Value, HandlerError> {
    request.check()?;
    match request.operation {
        ReadOp::List { discarded } => list(pool, discarded).await,
        ReadOp::State {
            workspace,
            kinds,
            removed,
            after,
            limit,
        } => {
            let limit = limit.unwrap_or(PAGE_DEFAULT);
            state(pool, &workspace, &kinds, removed, after.unwrap_or(0), limit).await
        }
        ReadOp::History {
            workspace,
            after,
            limit,
        } => {
            let limit = limit.unwrap_or(PAGE_DEFAULT);
            history(pool, &workspace, after.unwrap_or(0), limit).await
        }
        ReadOp::Palette { workspace } => palette_of(pool, &workspace).await,
        ReadOp::PaletteList {} => palette_list(pool).await,
    }
}

async fn list(pool: &ArangoPool, discarded: bool) -> Result<Value, HandlerError> {
    let rows = fetch_or_empty(
        pool,
        "FOR w IN @@workspaces FILTER w.discarded == @discarded \
         SORT w.updated_at DESC, w._key ASC LIMIT @limit RETURN w",
        json!({"@workspaces": WORKSPACES, "discarded": discarded, "limit": LIST_MAX + 1}),
        LIST_MAX + 1,
    )
    .await?;
    let fetched = rows.len();
    let mut reply = json!({"workspaces": [], "partial": false, "database": pool.database()});
    let mut page = Page::new(&reply)?;
    for row in rows.into_iter().take(LIST_MAX) {
        if !page.push(view(row)?)? {
            break;
        }
    }
    reply["partial"] = json!(page.rows.len() < fetched);
    reply["workspaces"] = Value::Array(page.rows);
    Ok(reply)
}

/// The palette of one workspace, with its kinds (s52).
async fn palette_of(pool: &ArangoPool, id: &str) -> Result<Value, HandlerError> {
    let rows = fetch_or_empty(
        pool,
        "FOR w IN @@workspaces FILTER w._key == @workspace LIMIT 1 RETURN w",
        json!({"@workspaces": WORKSPACES, "workspace": id}),
        1,
    )
    .await?;
    let row = rows
        .into_iter()
        .next()
        .ok_or_else(|| missing(WORKSPACES, id))?;
    let workspace: Workspace = serde_json::from_value(row).map_err(json_error)?;
    let held = palette::held(pool).await.map_err(db_error)?;
    let row = match &workspace.palette {
        Some(named) => held
            .iter()
            .find(|row| row.palette.palette == named.name && row.palette.version == named.version)
            // No apply removes a row, but a general write command can.
            .ok_or_else(|| {
                let key = palette::row_key(&named.name, named.version);
                missing(palette::COLLECTION, &key)
            })?,
        None => {
            choose(pool.database(), &held, None, None)?.ok_or_else(|| HandlerError::NoPalette {
                database: pool.database().into(),
            })?
        }
    };
    Ok(json!({
        "workspace": id,
        "palette": row.palette.palette,
        "version": row.palette.version,
        "kinds": kinds_view(&row.palette.kinds)?,
    }))
}

/// Every palette of the database, in the order of `palette::held`. It is never
/// cut: a database holds at most `MAX_PALETTES`, and those fit one reply.
async fn palette_list(pool: &ArangoPool) -> Result<Value, HandlerError> {
    let held = palette::held(pool).await.map_err(db_error)?;
    let palettes = held
        .iter()
        .map(|row| {
            Ok(json!({
                "palette": row.palette.palette,
                "version": row.palette.version,
                "default": row.default,
                "kinds": kinds_view(&row.palette.kinds)?,
            }))
        })
        .collect::<Result<Vec<_>, HandlerError>>()?;
    Ok(json!({"palettes": palettes, "database": pool.database()}))
}

/// The kinds as a read returns them. An `edge` kind that names no relation says
/// so with a null, because whoever marks the passage then has to name one.
fn kinds_view(kinds: &[Kind]) -> Result<Vec<Value>, HandlerError> {
    kinds
        .iter()
        .map(|kind| {
            let mut view = serde_json::to_value(kind).map_err(json_error)?;
            if kind.effect == Effect::Edge {
                view["relation"] = json!(kind.relation);
            }
            Ok(view)
        })
        .collect()
}

async fn state(
    pool: &ArangoPool,
    id: &str,
    kinds: &[EntryKind],
    removed: bool,
    after: u64,
    limit: u32,
) -> Result<Value, HandlerError> {
    for _ in 0..PAGE_LOOKS {
        // One statement, so the workspace's counts and which entries the page
        // holds are of one moment. The entries themselves are read after it, so
        // one that is changed or removed in between is returned as it then is.
        let found = fetch_or_empty(
            pool,
            "FOR w IN @@workspaces FILTER w._key == @workspace LIMIT 1 \
             LET keys = (FOR e IN @@entries \
                 FILTER e.workspace == @workspace AND e.seq > @after \
                 FILTER @removed OR e.removed == false \
                 FILTER LENGTH(@kinds) == 0 OR e.kind IN @kinds \
                 SORT e.seq ASC LIMIT @limit RETURN e._key) \
             RETURN {workspace: w, keys: keys}",
            json!({
                "@workspaces": WORKSPACES, "@entries": ENTRIES, "workspace": id, "after": after,
                "removed": removed, "kinds": kinds, "limit": limit + 1,
            }),
            1,
        )
        .await?;
        let mut found = found
            .into_iter()
            .next()
            .ok_or_else(|| missing(WORKSPACES, id))?;
        let keys = take_rows(&mut found, "keys")?;
        let reply = json!({"workspace": view(found["workspace"].take())?});
        if let Some(reply) = read_page(pool, &ENTRY_ROWS, &keys, limit, reply).await? {
            return Ok(reply);
        }
    }
    Err(rows_missing(id))
}

async fn history(
    pool: &ArangoPool,
    id: &str,
    after: u64,
    limit: u32,
) -> Result<Value, HandlerError> {
    for _ in 0..PAGE_LOOKS {
        // Every workspace has an event from the moment it is made, and a
        // deleted one keeps one. So the events alone say whether the id is
        // known, and an empty page past the end is told apart from an unknown
        // workspace.
        let found = fetch_or_empty(
            pool,
            "LET known = (FOR e IN @@events FILTER e.workspace == @workspace LIMIT 1 RETURN 1) \
             LET keys = (FOR e IN @@events \
                 FILTER e.workspace == @workspace AND e.sequence > @after \
                 SORT e.sequence ASC LIMIT @limit RETURN e._key) \
             RETURN {known: LENGTH(known), keys: keys}",
            json!({"@events": EVENTS, "workspace": id, "after": after, "limit": limit + 1}),
            1,
        )
        .await?;
        let mut found = found
            .into_iter()
            .next()
            .ok_or_else(|| missing(WORKSPACES, id))?;
        if number(&found, "known")? == 0 {
            return Err(missing(WORKSPACES, id));
        }
        let keys = take_rows(&mut found, "keys")?;
        let reply = json!({"workspace": id});
        if let Some(reply) = read_page(pool, &EVENT_ROWS, &keys, limit, reply).await? {
            return Ok(reply);
        }
    }
    Err(rows_missing(id))
}

/// How one collection's rows are read into a page.
struct PageRows {
    collection: &'static str,
    /// The reply's field for the rows.
    field: &'static str,
    /// The row's field that orders them.
    position: &'static str,
    batch: usize,
}

const ENTRY_ROWS: PageRows = PageRows {
    collection: ENTRIES,
    field: "entries",
    position: "seq",
    batch: ENTRY_BATCH,
};
const EVENT_ROWS: PageRows = PageRows {
    collection: EVENTS,
    field: "events",
    position: "sequence",
    batch: EVENT_BATCH,
};

/// How often a read looks for its page. See `read_page`.
const PAGE_LOOKS: usize = 2;

fn rows_missing(id: &str) -> HandlerError {
    db_error(ArangoError::Request(format!(
        "rows of workspace '{id}' were listed and then not returned"
    )))
}

/// Fill `reply` with the rows of `keys`, a few at a time, until the page is
/// full. `keys` holds one more than `limit` when there is a next page.
///
/// `None` means a row was gone. Only `delete` erases rows and it erases them
/// all, so the caller looks again and finds what a deleted workspace leaves. An
/// id is never deleted twice, so a second look is enough.
async fn read_page(
    pool: &ArangoPool,
    of: &PageRows,
    keys: &[Value],
    limit: u32,
    mut reply: Value,
) -> Result<Option<Value>, HandlerError> {
    reply[of.field] = json!([]);
    // The widest `more` there is, so filling it in cannot pass the bound.
    reply["more"] = json!(u64::MAX);
    let mut page = Page::new(&reply)?;
    let wanted = &keys[..keys.len().min(limit as usize)];
    'full: for batch in wanted.chunks(of.batch) {
        let rows = fetch_or_empty(
            pool,
            "FOR r IN @@collection FILTER r._key IN @keys SORT r.@position ASC \
             RETURN UNSET(r, \"_id\", \"_rev\")",
            json!({"@collection": of.collection, "keys": batch, "position": of.position}),
            of.batch,
        )
        .await?;
        if rows.len() != batch.len() {
            return Ok(None);
        }
        for mut row in rows {
            // An entry's key is its public id. An event keeps `_key`, which its
            // hash covers.
            if of.collection == ENTRIES
                && let Some(fields) = row.as_object_mut()
                && let Some(key) = fields.remove("_key")
            {
                fields.insert("id".into(), key);
            }
            if !page.push(row)? {
                break 'full;
            }
        }
    }
    reply["more"] = match page.rows.last() {
        Some(last) if page.rows.len() < keys.len() => json!(number(last, of.position)?),
        _ => Value::Null,
    };
    reply[of.field] = Value::Array(page.rows);
    Ok(Some(reply))
}

/// The rows of a reply, held to `MAX_REPLY_BYTES` with everything around them.
struct Page {
    bytes: usize,
    rows: Vec<Value>,
}

impl Page {
    /// `envelope` is the reply with no row in it.
    fn new(envelope: &Value) -> Result<Self, HandlerError> {
        Ok(Self {
            bytes: serde_json::to_vec(envelope).map_err(json_error)?.len(),
            rows: Vec::new(),
        })
    }

    /// Take the row, or say that it would pass the bound.
    fn push(&mut self, row: Value) -> Result<bool, HandlerError> {
        // The row and the comma before it.
        let bytes = self.bytes + serde_json::to_vec(&row).map_err(json_error)?.len() + 1;
        // One request holds 256 KiB, so one row always fits. Were one not to,
        // an empty page would stop a reader for good.
        if bytes > MAX_REPLY_BYTES && !self.rows.is_empty() {
            return Ok(false);
        }
        self.bytes = bytes;
        self.rows.push(row);
        Ok(true)
    }
}

fn view(row: Value) -> Result<Value, HandlerError> {
    let workspace: Workspace = serde_json::from_value(row).map_err(json_error)?;
    Ok(workspace.view())
}

fn take_rows(found: &mut Value, field: &str) -> Result<Vec<Value>, HandlerError> {
    match found[field].take() {
        Value::Array(rows) => Ok(rows),
        _ => Err(malformed(field)),
    }
}

/// Run a read-only statement outside a transaction that returns at most `rows`
/// rows, in one reply of at most `READ_REPLY_BYTES`. `db::query` owns the rule
/// for which endpoint serves a cursor when reader and writer differ.
async fn fetch(
    pool: &ArangoPool,
    aql: &str,
    bind: Value,
    rows: usize,
) -> Result<Vec<Value>, ArangoError> {
    let limits = FoldLimits {
        // One more than there can be, so the first reply is also the last.
        batch_size: rows as u32 + 1,
        response_bytes: READ_REPLY_BYTES,
        max_rows: rows as u64,
        server_memory_bytes: READ_SERVER_BYTES,
    };
    let keep = |kept: &mut Vec<Value>, row| {
        kept.push(row);
        Ok(())
    };
    query::query_fold(pool, aql, bind, limits, Vec::new(), keep, ()).await
}

/// As `fetch`, on the store's own collections. A database that has none of
/// them holds no workspace, and a read does not make them.
async fn fetch_or_empty(
    pool: &ArangoPool,
    aql: &str,
    bind: Value,
    rows: usize,
) -> Result<Vec<Value>, HandlerError> {
    match fetch(pool, aql, bind, rows).await {
        Ok(rows) => Ok(rows),
        Err(error) if no_collection(&error) => Ok(Vec::new()),
        Err(error) => Err(db_error(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    const WS: &str = "0123456789abcdef";

    fn caller() -> Caller {
        Caller {
            name: "reader".into(),
            role: CallerRole::Agent,
            user: Some("laptop".into()),
        }
    }

    fn workspace() -> Workspace {
        Workspace {
            key: WS.into(),
            format: ROW_FORMAT,
            name: "n".into(),
            purpose: String::new(),
            discarded: false,
            created_by: caller(),
            created_at: "t0".into(),
            updated_at: "t0".into(),
            entry_seq: 0,
            live_entries: 0,
            event_seq: 0,
            last_event_hash: String::new(),
            palette: None,
        }
    }

    fn request(request_id: &str, operation: Value) -> WriteRequest {
        let mut request: WriteRequest =
            serde_json::from_value(json!({"request_id": request_id, "operation": operation}))
                .unwrap();
        request.caller = Some(caller());
        request
    }

    fn call(request: &WriteRequest) -> Call {
        Call::new(
            request,
            &request.request_id,
            request.label.as_deref(),
            request.operation.name(),
            request.caller.as_ref(),
        )
        .unwrap()
    }

    fn call_of(request: &DecideRequest) -> Call {
        Call::new(
            request,
            &request.request_id,
            request.label.as_deref(),
            request.operation.name(),
            request.caller.as_ref(),
        )
        .unwrap()
    }

    fn entries(entries: Value) -> Vec<NewEntry> {
        serde_json::from_value(entries).unwrap()
    }

    fn plan(
        workspace: &mut Workspace,
        new: Value,
        held: &[(&str, u64)],
    ) -> Result<(Vec<Value>, Vec<Value>), HandlerError> {
        let call = call(&request("r1", json!({"op": "create", "name": "n"})));
        let held = held.iter().map(|(t, seq)| (t.to_string(), *seq)).collect();
        plan_add(workspace, &entries(new), held, &call, "t1")
    }

    #[test]
    fn an_event_hash_covers_all_but_what_is_set_after_it() {
        let mut workspace = workspace();
        let call = call(&request("r1", json!({"op": "create", "name": "n"})));
        let (_, event) = call.seal(&mut workspace, "t1", json!({"name": "n"}));
        assert_eq!(event["event_hash"], event_hash(&event));
        assert_eq!(event["event_hash"], workspace.last_event_hash);

        let mut stored = event.clone();
        stored["_id"] = json!("hades_ws_events/k");
        stored["_rev"] = json!("_x");
        assert_eq!(event_hash(&stored), event_hash(&event));

        for field in event.as_object().unwrap().keys() {
            if field == "event_hash" {
                continue;
            }
            let mut forged = event.clone();
            forged[field] = json!("forged");
            assert_ne!(event_hash(&forged), event_hash(&event), "{field}");
        }
    }

    #[test]
    fn each_event_continues_the_chain() {
        let mut workspace = workspace();
        let first = call(&request("r1", json!({"op": "create", "name": "n"})));
        let second = call(&request("r2", json!({"op": "discard", "workspace": WS})));
        let (receipt, one) = first.seal(&mut workspace, "t1", json!({"name": "n"}));
        assert_eq!(
            receipt,
            json!({"workspace": WS, "sequence": 1, "changed": true, "name": "n"})
        );
        let (receipt, two) = second.seal(&mut workspace, "t2", json!({}));
        assert_eq!(
            receipt,
            json!({"workspace": WS, "sequence": 2, "changed": true})
        );
        assert_eq!(one["previous_hash"], "");
        assert_eq!(two["previous_hash"], one["event_hash"]);
        assert_eq!(
            (&two["sequence"], &two["operation"]),
            (&json!(2), &json!("discard"))
        );
        assert_eq!(two["receipt"], receipt);
        assert_eq!(two["caller"], json!(caller()));
        assert!(two["request"].get("caller").is_none());
        assert_eq!(workspace.updated_at, "t2");
    }

    #[test]
    fn a_request_is_known_by_its_caller_its_id_and_its_payload() {
        let discard = json!({"op": "discard", "workspace": WS});
        let sent = request("r1", discard.clone());
        let first = call(&sent);
        let mut other = sent.clone();
        other.caller = Some(Caller {
            name: "laptop".into(),
            role: CallerRole::Person,
            user: Some("laptop".into()),
        });
        assert_ne!(first.key, call(&other).key);
        assert_ne!(first.key, call(&request("r2", discard)).key);

        let event = json!({"request_hash": first.request_hash, "receipt": {"sequence": 4}});
        assert_eq!(call(&sent).replay(&event).unwrap(), json!({"sequence": 4}));
        let changed = call(&request("r1", json!({"op": "restore", "workspace": WS})));
        assert_eq!(first.key, changed.key);
        match changed.replay(&event) {
            Err(HandlerError::Conflict(message)) => assert_eq!(
                message,
                "request_id 'r1' was used by this credential with a different payload"
            ),
            other => panic!("expected a conflict, got {other:?}"),
        }
    }

    const FOURTH: &str = include_str!("../../tests/fixtures/palette_fourth.yaml");

    fn held(name: &str, version: u32, default: bool) -> Held {
        let mut palette = palette::parse(FOURTH).unwrap();
        (palette.palette, palette.version) = (name.into(), version);
        Held { palette, default }
    }

    #[test]
    fn a_pick_is_the_row_it_names_the_newest_or_the_default() {
        // As `palette::held` orders them.
        let rows = [
            held("atlas", 1, false),
            held("lab-notes", 10, false),
            held("lab-notes", 2, true),
            held("lab-notes", 1, false),
        ];
        let pick = |name, version| {
            choose("lab", &rows, name, version)
                .unwrap()
                .map(|row| (row.palette.palette.as_str(), row.palette.version))
        };
        assert_eq!(pick(Some("lab-notes"), Some(1)), Some(("lab-notes", 1)));
        assert_eq!(pick(Some("lab-notes"), None), Some(("lab-notes", 10)));
        assert_eq!(pick(Some("atlas"), None), Some(("atlas", 1)));
        // Neither, for a new workspace and for a row with no palette.
        assert_eq!(pick(None, None), Some(("lab-notes", 2)));
        // A database with no palette has no default, which is no refusal.
        assert_eq!(choose("lab", &[], None, None).unwrap(), None);
    }

    #[test]
    fn a_pick_that_is_not_held_is_refused_with_what_is() {
        let rows = [
            held("atlas", 1, true),
            held("lab-notes", 2, false),
            held("lab-notes", 1, false),
        ];
        for (rows, name, version, field, reason) in [
            (
                &rows[..],
                "other",
                None,
                "palette",
                "database 'lab' holds no palette 'other'. It holds atlas version 1, lab-notes version 2, lab-notes version 1",
            ),
            (
                &rows[..],
                "lab-notes",
                Some(3),
                "palette_version",
                "database 'lab' holds palette 'lab-notes' in version 2, 1, and not in version 3",
            ),
            (
                &[],
                "lab-notes",
                Some(1),
                "palette",
                "database 'lab' holds no palette",
            ),
        ] {
            match choose("lab", rows, Some(name), version) {
                Err(HandlerError::InvalidParameter {
                    name: got_field,
                    reason: got_reason,
                }) => assert_eq!((got_field.as_str(), got_reason.as_str()), (field, reason)),
                other => panic!("expected a refusal, got {other:?}"),
            }
        }
    }

    #[test]
    fn an_old_workspace_row_still_parses() {
        let mut row = to_row(&workspace()).unwrap();
        assert_eq!(row["palette"], Value::Null);
        assert!(row.as_object_mut().unwrap().remove("palette").is_some());
        assert_eq!(view(row.clone()).unwrap()["palette"], Value::Null);
        row["palette"] = json!({"name": "lab-notes", "version": 1});
        assert_eq!(view(row.clone()).unwrap()["palette"], row["palette"]);
    }

    #[test]
    fn a_plain_item_is_written_once_for_each_target() {
        let mut workspace = workspace();
        workspace.entry_seq = 7;
        workspace.live_entries = 3;
        let (results, rows) = plan(
            &mut workspace,
            json!([
                {"kind": "item", "target": "documents/held"},
                {"kind": "item", "target": "documents/new"},
                {"kind": "item", "target": "documents/new"},
                {"kind": "item", "target": "documents/held", "excerpt": "q"},
                {"kind": "pin", "target": "documents/held"},
                {"kind": "note", "text": "t"},
            ]),
            &[("documents/held", 2)],
        )
        .unwrap();
        let result = |seq: u64, added: bool| json!({"id": format!("{WS}-{seq}"), "seq": seq, "added": added});
        assert_eq!(
            results,
            [
                result(2, false),
                result(8, true),
                result(8, false),
                result(9, true),
                result(10, true),
                result(11, true),
            ]
        );
        assert_eq!(rows.len(), 4);
        assert_eq!((workspace.entry_seq, workspace.live_entries), (11, 7));
    }

    #[test]
    fn an_entry_row_holds_the_fields_of_its_kind() {
        let (_, rows) = plan(
            &mut workspace(),
            json!([
                {"kind": "item", "target": "documents/p"},
                {"kind": "pin", "target": "documents/p", "note": "see 4"},
                {"kind": "note", "text": "t"},
            ]),
            &[],
        )
        .unwrap();
        let row = |seq: u64, own: Value| {
            let mut row = json!({
                "_key": format!("{WS}-{seq}"), "format": 1, "workspace": WS, "seq": seq,
                "added_by": caller(), "label": null, "added_at": "t1", "revision": 1,
                "removed": false, "removed_by": null, "removed_at": null,
                "changed_by": null, "changed_at": null,
            });
            row.as_object_mut()
                .unwrap()
                .extend(own.as_object().unwrap().clone());
            row
        };
        assert_eq!(
            rows,
            [
                row(
                    1,
                    json!({"kind": "item", "target": "documents/p", "excerpt": null})
                ),
                row(
                    2,
                    json!({"kind": "pin", "target": "documents/p", "note": "see 4", "seen": false})
                ),
                row(3, json!({"kind": "note", "text": "t", "on": null})),
            ]
        );
    }

    #[test]
    fn the_limit_counts_only_what_a_call_would_write() {
        let mut full = workspace();
        full.live_entries = 4_999;
        full.entry_seq = 9_000;
        let held = json!({"kind": "item", "target": "documents/held"});
        let note = json!({"kind": "note", "text": "t"});
        let refused = plan(
            &mut full,
            json!([held, note, note]),
            &[("documents/held", 1)],
        );
        match refused {
            Err(HandlerError::Conflict(message)) => assert_eq!(
                message,
                format!(
                    "workspace '{WS}' holds 4999 live entries and one workspace holds at most 5000. This call adds 2"
                )
            ),
            other => panic!("expected a conflict, got {other:?}"),
        }
        plan(&mut full, json!([held, note]), &[("documents/held", 1)]).unwrap();
        assert_eq!(full.live_entries, 5_000);
    }

    #[test]
    fn a_change_names_only_fields_its_kind_holds() {
        let fields = |excerpt: Option<Value>, note, seen, text| {
            [
                ("excerpt", "item", excerpt),
                ("note", "pin", note),
                ("seen", "pin", seen),
                ("text", "note", text),
            ]
        };
        let mut pin = json!({"kind": "pin", "note": "a", "seen": false});
        let both = || fields(None, Some(json!("b")), Some(json!(true)), None);
        assert!(change_entry(&mut pin, both()).unwrap());
        assert_eq!(pin, json!({"kind": "pin", "note": "b", "seen": true}));
        assert!(!change_entry(&mut pin, both()).unwrap());

        let refused = change_entry(&mut pin, fields(None, None, None, Some(json!("t"))));
        match refused {
            Err(HandlerError::InvalidParameter { name, reason }) => {
                assert_eq!(
                    (name.as_str(), reason.as_str()),
                    ("text", "a pin holds no text")
                );
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn cursor(rows: Value) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }

    fn not_found(error_num: u32) -> Reply {
        Reply {
            status: 404,
            body: json!({"error": true, "code": 404, "errorNum": error_num, "errorMessage": "x"}),
            gate: None,
        }
    }

    fn begun() -> Reply {
        Reply::page(json!({"result": {"id": "123", "status": "running"}}))
    }

    #[tokio::test]
    async fn a_refusal_keeps_its_type_and_aborts() {
        let mut mock = Mock::new(vec![
            begun(),
            cursor(json!([])),
            cursor(json!([])),
            Reply::page(json!({"result": {"id": "123", "status": "aborted"}})),
        ])
        .await;
        let result = write(
            &mock.pool,
            request("r1", json!({"op": "discard", "workspace": WS})),
        )
        .await;
        match result {
            Err(HandlerError::DocumentNotFound { collection, key }) => {
                assert_eq!((collection.as_str(), key.as_str()), (WORKSPACES, WS));
            }
            other => panic!("expected a missing workspace, got {other:?}"),
        }
        let begin = mock.event("POST transaction/begin").await;
        assert_eq!(
            begin["collections"]["exclusive"],
            json!([WORKSPACES, ENTRIES, EVENTS])
        );
        let event = mock.event("POST cursor").await;
        assert_eq!(event["bindVars"]["@collection"], EVENTS);
        let row = mock.event("POST cursor").await;
        assert_eq!(
            row["bindVars"],
            json!({"@collection": WORKSPACES, "key": WS})
        );
        mock.event("DELETE transaction/123").await;
    }

    #[tokio::test]
    async fn a_row_refused_inside_a_good_reply_aborts_the_write() {
        let mut workspace = workspace();
        workspace.event_seq = 1;
        let mut mock = Mock::new(vec![
            not_found(1202),
            begun(),
            cursor(json!([])),
            cursor(json!([to_row(&workspace).unwrap()])),
            Reply::page(json!([
                {"_key": format!("{WS}-1")},
                {"error": true, "errorNum": 1210, "errorMessage": "unique constraint violated"},
            ])),
            Reply::page(json!({"result": {"id": "123", "status": "aborted"}})),
        ])
        .await;
        let note = json!({"kind": "note", "text": "t"});
        let operation = json!({"op": "add", "workspace": WS, "entries": [note, note]});
        let sent = request("r1", operation);
        let key = call(&sent).key;
        let error = write(&mock.pool, sent).await.unwrap_err();
        assert!(
            error.to_string().contains("did not store every row"),
            "{error}"
        );
        mock.event(&format!("GET document/{EVENTS}/{key}")).await;
        mock.event("POST transaction/begin").await;
        mock.event("POST cursor").await;
        mock.event("POST cursor").await;
        let rows = mock.event(&format!("POST document/{ENTRIES}")).await;
        assert_eq!(rows.as_array().unwrap().len(), 2);
        mock.event("DELETE transaction/123").await;
    }

    const SIZE: &str = "Maximal transaction size limit of 33554432 bytes is reached";

    /// Send a `delete` of a discarded workspace with 7 entries and 9 events,
    /// whose transaction answers with `answers` after the workspace row.
    /// Returns the error and the requests from the first erase on.
    async fn refused_delete(
        answers: Vec<Reply>,
        transaction_bytes: u64,
    ) -> (HandlerError, Vec<String>) {
        let mut held = workspace();
        (held.discarded, held.entry_seq, held.live_entries) = (true, 7, 2);
        held.event_seq = 9;
        let mut replies = vec![
            begun(),
            cursor(json!([])),
            cursor(json!([to_row(&held).unwrap()])),
        ];
        replies.extend(answers);
        replies.push(Reply::page(
            json!({"result": {"id": "123", "status": "aborted"}}),
        ));
        let mut mock = Mock::new(replies).await;
        let mut request: DecideRequest = serde_json::from_value(
            json!({"request_id": "r1", "operation": {"op": "delete", "workspace": WS}}),
        )
        .unwrap();
        request.caller = Some(caller());
        // The public door when the limit is the real one, so its constant is
        // under test too.
        let result = if transaction_bytes == MAX_TRANSACTION_BYTES {
            decide(&mock.pool, request).await
        } else {
            decide_in(&mock.pool, request, transaction_bytes).await
        };
        let begin = mock.event("POST transaction/begin").await;
        assert_eq!(begin["maxTransactionSize"], transaction_bytes);
        mock.event("POST cursor").await;
        mock.event("POST cursor").await;
        let mut sent = Vec::new();
        while let Ok((request, _)) = mock.events.try_recv() {
            sent.push(request);
        }
        (result.unwrap_err(), sent)
    }

    fn error_32(message: &str) -> Reply {
        Reply {
            status: 500,
            body: json!({"error": true, "code": 500, "errorNum": 32, "errorMessage": message}),
            gate: None,
        }
    }

    #[track_caller]
    fn assert_too_large(error: &HandlerError, limit: &str) {
        match error {
            HandlerError::Conflict(message) => assert_eq!(
                message,
                &format!(
                    "workspace '{WS}' holds 7 entries, removed ones included, and 9 events. A delete erases them in one transaction, and one transaction holds at most {limit} bytes of changes. This delete passed that size, was refused, and erased nothing"
                )
            ),
            other => panic!("expected a conflict, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_delete_past_the_transaction_size_says_so_and_aborts() {
        let abort = "DELETE transaction/123";
        // The refusal can come at any of the three erases.
        for done in 0..3 {
            let mut answers: Vec<Reply> = (0..done).map(|_| cursor(json!([1]))).collect();
            answers.push(error_32(SIZE));
            let (error, sent) = refused_delete(answers, MAX_TRANSACTION_BYTES).await;
            assert_too_large(&error, "33554432");
            let mut expected = vec!["POST cursor"; done + 1];
            expected.push(abort);
            assert_eq!(sent, expected);
        }
        // Any case, and the limit in force, not the constant.
        let (error, _) = refused_delete(vec![error_32(&SIZE.to_uppercase())], 4_096).await;
        assert_too_large(&error, "4096");
        // The event insert reports it inside a successful reply.
        let mut answers: Vec<Reply> = (0..3).map(|_| cursor(json!([1]))).collect();
        answers.push(Reply::page(
            json!([{"error": true, "errorNum": 32, "errorMessage": SIZE}]),
        ));
        let (error, sent) = refused_delete(answers, MAX_TRANSACTION_BYTES).await;
        assert_too_large(&error, "33554432");
        let insert = format!("POST document/{EVENTS}");
        assert_eq!(
            sent,
            ["POST cursor", "POST cursor", "POST cursor", &insert, abort]
        );
    }

    #[tokio::test]
    async fn a_delete_refused_for_query_memory_keeps_the_database_error() {
        let memory = "query would use more memory than allowed";
        let (error, sent) = refused_delete(vec![error_32(memory)], MAX_TRANSACTION_BYTES).await;
        assert_eq!(
            crate::service::handler_error_code(&error),
            "QUERY_FAILED",
            "{error:?}"
        );
        assert!(error.to_string().contains(memory), "{error}");
        assert_eq!(sent, ["POST cursor", "DELETE transaction/123"]);
    }

    #[tokio::test]
    async fn a_repeated_add_is_answered_before_its_pointers_are_looked_at() {
        let item = json!([{"kind": "item", "target": "documents/gone"}]);
        let sent = request("r1", json!({"op": "add", "workspace": WS, "entries": item}));
        let hash = call(&sent).request_hash;
        // One reply: any further request would fail the fixture.
        let mock = Mock::new(vec![Reply::page(
            json!({"request_hash": hash, "receipt": {"sequence": 2}}),
        )])
        .await;
        assert_eq!(
            write(&mock.pool, sent).await.unwrap(),
            json!({"sequence": 2})
        );
    }

    #[tokio::test]
    async fn a_row_found_under_another_name_is_not_the_one_pointed_at() {
        // A collection's number resolves to the collection, whose rows answer
        // with its name.
        let mock = Mock::new(vec![cursor(json!(["_users/root"])), not_found(1203)]).await;
        let new = entries(json!([
            {"kind": "item", "target": "17/root"},
            {"kind": "item", "target": "nocollection/x"},
        ]));
        match check_targets(&mock.pool, &new).await {
            Err(HandlerError::InvalidParameter { name, reason }) => {
                assert_eq!(name, "entries[0].target");
                assert_eq!(reason, "no row '17/root' in database 'fixture'");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// s37: a pointer that would leave a request path if it were put into one is
    /// refused by the pointer rule. The pool reaches no server, so a request that
    /// was sent fails as `EndpointUnavailable` and cannot pass for a refusal.
    #[tokio::test]
    async fn a_pointer_that_would_leave_a_path_is_refused_before_sending() {
        let (_dir, pool) = crate::db::segment::harness::unreachable_pool();
        let add = |target: &str| {
            let item = json!([{"kind": "item", "target": target}]);
            write(
                &pool,
                request("r1", json!({"op": "add", "workspace": WS, "entries": item})),
            )
        };
        for bad in [
            "../k",
            "./k",
            "a?b/k",
            "a#b/k",
            "documents/../../_api/version",
            "documents/a/b",
            "documents/a\nb",
            "documents/",
        ] {
            match add(bad).await {
                Err(HandlerError::InvalidParameter { name, reason }) => {
                    assert_eq!(name, "entries[0].target", "{bad:?}");
                    assert_eq!(reason, format!("'{bad}' is not collection/key"));
                }
                other => panic!("{bad:?}: expected a refusal before sending, got {other:?}"),
            }
        }
        // These the segment helpers refuse, in their own words.
        for (bad, reason) in [
            (
                "documents/..",
                r#"the document key ".." was refused because it is a relative path segment"#,
            ),
            (
                "documents/a?b",
                r#"the document key "a?b" was refused because it holds '?'"#,
            ),
        ] {
            match add(bad).await {
                Err(HandlerError::InvalidParameter { name, reason: got }) => {
                    assert_eq!((name.as_str(), got.as_str()), ("entries[0].target", reason));
                }
                other => panic!("{bad:?}: expected a refusal before sending, got {other:?}"),
            }
        }
        // Control: a call with a legal pointer gets as far as sending.
        match add("documents/p").await {
            Err(HandlerError::Query {
                source: ArangoError::EndpointUnavailable { .. },
                ..
            }) => {}
            other => panic!("expected the request to be sent, got {other:?}"),
        }
    }

    /// A whole `add` of a pointer whose key a request path would encode (g8,
    /// s37). Encoding is for a path, so the row, the event and every lookup hold
    /// the pointer as the caller wrote it. Every request is compared, so a path
    /// built from a pointer anywhere in the call would show here.
    #[tokio::test]
    async fn a_pointer_key_a_path_would_encode_is_stored_as_written() {
        const KEY: &str = "all_-.@()+,=;$!*'%:end";
        let target = format!("documents/{KEY}");
        assert_ne!(crate::db::segment::key_segment(KEY).unwrap(), KEY);
        let sent = request(
            "r1",
            json!({"op": "add", "workspace": WS, "entries": [{"kind": "item", "target": target}]}),
        );
        let event_key = call(&sent).key;
        let mut mock = Mock::new(vec![
            not_found(1202),
            cursor(json!([target])),
            begun(),
            cursor(json!([])),
            cursor(json!([to_row(&workspace()).unwrap()])),
            cursor(json!([])),
            Reply::page(json!([{"_key": format!("{WS}-1")}])),
            cursor(json!([])),
            Reply::page(json!([{"_key": event_key}])),
            Reply::page(json!({"result": {"id": "123", "status": "committed"}})),
        ])
        .await;
        let receipt = write(&mock.pool, sent).await.unwrap();
        assert_eq!(receipt["entries"][0]["added"], true);

        mock.event(&format!("GET document/{EVENTS}/{event_key}"))
            .await;
        let look = mock.event("POST cursor").await;
        assert_eq!(
            look["bindVars"],
            json!({"@collection": "documents", "keys": [KEY]})
        );
        mock.event("POST transaction/begin").await;
        // The event of a repeat, then the workspace.
        mock.event("POST cursor").await;
        mock.event("POST cursor").await;
        let held = mock.event("POST cursor").await;
        assert_eq!(held["bindVars"]["targets"], json!([target]));
        let rows = mock.event(&format!("POST document/{ENTRIES}")).await;
        assert_eq!(rows[0]["target"], target);
        // The workspace row is replaced.
        mock.event("POST cursor").await;
        let events = mock.event(&format!("POST document/{EVENTS}")).await;
        assert_eq!(
            events[0]["request"]["operation"]["entries"][0]["target"],
            target
        );
        mock.event("PUT transaction/123").await;
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_write_without_the_collections_names_the_missing_workspace() {
        let mock = Mock::new(vec![not_found(1203)]).await;
        let sent = request("r1", json!({"op": "restore", "workspace": WS}));
        match write(&mock.pool, sent).await {
            Err(HandlerError::DocumentNotFound { collection, key }) => {
                assert_eq!((collection.as_str(), key.as_str()), (WORKSPACES, WS));
            }
            other => panic!("expected a missing workspace, got {other:?}"),
        }
    }

    fn decision(operation: Value) -> DecideRequest {
        let mut request: DecideRequest =
            serde_json::from_value(json!({"request_id": "r1", "operation": operation})).unwrap();
        request.caller = Some(caller());
        request
    }

    #[tokio::test]
    async fn a_bad_name_is_refused_before_any_read() {
        let mut mock = Mock::new(Vec::new()).await;
        let create = json!({"op": "create", "name": "n", "palette": "Lab"});
        let set = json!({"op": "palette_set", "workspace": WS, "palette": "Lab"});
        for result in [
            write(&mock.pool, request("r1", create)).await,
            decide(&mock.pool, decision(set)).await,
        ] {
            match result {
                Err(HandlerError::InvalidParameter { name, .. }) => assert_eq!(name, "palette"),
                other => panic!("expected a refusal, got {other:?}"),
            }
        }
        assert!(mock.events.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_palette_set_stores_the_pick_and_one_event() {
        let committed = || Reply::page(json!({"result": {"id": "123", "status": "committed"}}));
        let picked = json!({"name": "lab-notes", "version": 2});
        let palettes = || {
            cursor(json!([
                held("lab-notes", 2, true),
                held("lab-notes", 1, false)
            ]))
        };
        let set =
            || decision(json!({"op": "palette_set", "workspace": WS, "palette": "lab-notes"}));
        let mut mock = Mock::new(vec![
            palettes(),
            begun(),
            cursor(json!([])),
            cursor(json!([to_row(&workspace()).unwrap()])),
            cursor(json!([])),
            Reply::page(json!([{"_key": call_of(&set()).key}])),
            committed(),
        ])
        .await;
        assert_eq!(
            decide(&mock.pool, set()).await.unwrap(),
            json!({"workspace": WS, "sequence": 1, "changed": true, "palette": picked})
        );
        mock.event("POST cursor").await;
        mock.event("POST transaction/begin").await;
        mock.event("POST cursor").await;
        mock.event("POST cursor").await;
        let stored = mock.event("POST cursor").await;
        assert_eq!(stored["bindVars"]["row"]["palette"], picked);
        mock.event(&format!("POST document/{EVENTS}")).await;
        mock.event("PUT transaction/123").await;

        // The palette it already names: the transaction ends with no write.
        let mut same = workspace();
        same.palette = serde_json::from_value(picked.clone()).unwrap();
        let mut mock = Mock::new(vec![
            palettes(),
            begun(),
            cursor(json!([])),
            cursor(json!([to_row(&same).unwrap()])),
            committed(),
        ])
        .await;
        assert_eq!(
            decide(&mock.pool, set()).await.unwrap(),
            json!({"workspace": WS, "sequence": 0, "changed": false, "palette": picked})
        );
        for event in [
            "POST cursor",
            "POST transaction/begin",
            "POST cursor",
            "POST cursor",
            "PUT transaction/123",
        ] {
            mock.event(event).await;
        }
    }

    #[tokio::test]
    async fn a_palette_read_says_what_its_row_holds() {
        let mut list = held("lab-notes", 1, true);
        list.palette.kinds[2].relation = None;
        let kinds = json!([
            {"label": "keepsake", "shown_as": "Keepsake", "color": "teal",
                "meaning": "Kept for later.", "effect": "nothing"},
            {"label": "hunch", "shown_as": "Hunch", "color": "orange",
                "meaning": "A guess to test.", "effect": "note", "type": "hunch"},
            {"label": "rests_on", "shown_as": "Rests on", "color": "blue",
                "meaning": "The passage rests on a node the graph holds.",
                "effect": "edge", "relation": null},
        ]);
        let row = |palette: Value| {
            let mut row = to_row(&workspace()).unwrap();
            row["palette"] = palette;
            cursor(json!([row]))
        };
        let gone = json!({"name": "lab-notes", "version": 7});
        let mut mock = Mock::new(vec![
            row(Value::Null),
            cursor(json!([list])),
            cursor(json!([list])),
            // A database with no palette, a pick whose row is gone, and an
            // unknown workspace.
            row(Value::Null),
            not_found(1203),
            row(gone),
            cursor(json!([list])),
            cursor(json!([])),
        ])
        .await;
        let palette = || json!({"op": "palette", "workspace": WS});
        assert_eq!(
            ask(&mock.pool, palette()).await.unwrap(),
            json!({"workspace": WS, "palette": "lab-notes", "version": 1, "kinds": kinds})
        );
        assert_bounded(&mock.event("POST cursor").await, 1);
        assert_eq!(
            ask(&mock.pool, json!({"op": "palette_list"}))
                .await
                .unwrap(),
            json!({
                "palettes": [
                    {"palette": "lab-notes", "version": 1, "default": true, "kinds": kinds},
                ],
                "database": "fixture",
            })
        );
        for text in [
            "database 'fixture' holds no palette",
            "document not found: hades_schema/palette__lab-notes__7",
            "document not found: hades_ws_workspaces/0123456789abcdef",
        ] {
            let error = ask(&mock.pool, palette()).await.unwrap_err();
            assert_eq!(crate::service::handler_error_code(&error), "NOT_FOUND");
            assert_eq!(error.to_string(), text);
        }
    }

    async fn ask(pool: &ArangoPool, operation: Value) -> Result<Value, HandlerError> {
        read(
            pool,
            serde_json::from_value(json!({"operation": operation})).unwrap(),
        )
        .await
    }

    fn keys(n: usize) -> Vec<String> {
        (1..=n).map(|seq| format!("{WS}-{seq}")).collect()
    }

    /// Rows of either collection: each has the position the other one uses.
    fn rows(seqs: std::ops::RangeInclusive<usize>, text: &str) -> Value {
        seqs.map(
            |seq| json!({"_key": format!("{WS}-{seq}"), "seq": seq, "sequence": seq, "text": text}),
        )
        .collect()
    }

    /// The bounds every read statement carries, whatever it asks for.
    fn assert_bounded(body: &Value, rows: usize) {
        assert_eq!(body["batchSize"], rows + 1);
        assert_eq!(body["memoryLimit"], READ_SERVER_BYTES);
    }

    #[tokio::test]
    async fn a_state_reads_its_entries_in_bounded_batches() {
        let mut mock = Mock::new(vec![
            cursor(json!([{"workspace": to_row(&workspace()).unwrap(), "keys": keys(83)}])),
            cursor(rows(1..=40, "t")),
            cursor(rows(41..=80, "t")),
            cursor(rows(81..=82, "t")),
        ])
        .await;
        let reply = ask(
            &mock.pool,
            json!({"op": "state", "workspace": WS, "limit": 82}),
        )
        .await
        .unwrap();
        let held = reply["entries"].as_array().unwrap();
        assert_eq!(held.len(), 82);
        assert_eq!(
            held[81],
            json!({"id": format!("{WS}-82"), "seq": 82, "sequence": 82, "text": "t"})
        );
        assert_eq!(reply["more"], 82);

        let first = mock.event("POST cursor").await;
        assert_bounded(&first, 1);
        assert_eq!(first["bindVars"]["limit"], 83);
        for batch in keys(82).chunks(ENTRY_BATCH) {
            let body = mock.event("POST cursor").await;
            assert_bounded(&body, ENTRY_BATCH);
            assert_eq!(
                body["bindVars"],
                json!({"@collection": ENTRIES, "keys": batch, "position": "seq"})
            );
        }
    }

    #[tokio::test]
    async fn a_page_stops_before_a_mebibyte_and_asks_for_no_more() {
        // Four events of 300,000 bytes: three fit. The fixture has no reply for
        // a second batch, so asking for one fails the read.
        let mut mock = Mock::new(vec![
            cursor(json!([{"known": 1, "keys": keys(501)}])),
            cursor(rows(1..=EVENT_BATCH, &"x".repeat(300_000))),
        ])
        .await;
        let reply = ask(
            &mock.pool,
            json!({"op": "history", "workspace": WS, "limit": 500}),
        )
        .await
        .unwrap();
        assert_eq!(reply["events"].as_array().unwrap().len(), 3);
        assert_eq!(reply["more"], 3);
        assert!(serde_json::to_vec(&reply).unwrap().len() <= MAX_REPLY_BYTES);
        assert_bounded(&mock.event("POST cursor").await, 1);
        let body = mock.event("POST cursor").await;
        assert_bounded(&body, EVENT_BATCH);
        assert_eq!(body["bindVars"]["keys"], json!(keys(EVENT_BATCH)));
    }

    #[tokio::test]
    async fn a_reply_past_the_ceiling_is_refused_and_not_held() {
        let mock = Mock::new(vec![
            cursor(json!([{"known": 1, "keys": keys(1)}])),
            cursor(rows(1..=1, &"x".repeat(READ_REPLY_BYTES))),
        ])
        .await;
        let error = ask(&mock.pool, json!({"op": "history", "workspace": WS}))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("response body rejected"),
            "{error}"
        );
    }

    #[test]
    fn a_page_is_exact_at_its_bound_and_never_empty() {
        let envelope = json!({"entries": []});
        let empty = serde_json::to_vec(&envelope).unwrap().len();
        // A string of n bytes is n + 2 on the wire, and a comma.
        let fits = Value::from("x".repeat(MAX_REPLY_BYTES - empty - 3 - 4));
        let mut page = Page::new(&envelope).unwrap();
        assert!(page.push(fits).unwrap());
        assert!(!page.push(json!("abc")).unwrap());
        assert!(page.push(json!("a")).unwrap());

        let mut page = Page::new(&envelope).unwrap();
        assert!(page.push(json!("x".repeat(MAX_REPLY_BYTES))).unwrap());
        assert!(!page.push(json!(1)).unwrap());
        assert_eq!(page.rows.len(), 1);
    }

    #[tokio::test]
    async fn a_list_past_a_mebibyte_is_partial() {
        let mut wide = workspace();
        // A control character is six bytes on the wire.
        wide.purpose = "\u{1}".repeat(MAX_PURPOSE_BYTES);
        let mut mock = Mock::new(vec![cursor(json!(vec![to_row(&wide).unwrap(); 100]))]).await;
        let reply = ask(&mock.pool, json!({"op": "list"})).await.unwrap();
        assert_eq!(reply["partial"], true);
        let held = reply["workspaces"].as_array().unwrap().len();
        assert!((80..100).contains(&held), "{held}");
        assert!(serde_json::to_vec(&reply).unwrap().len() <= MAX_REPLY_BYTES);
        assert_bounded(&mock.event("POST cursor").await, LIST_MAX + 1);
    }

    #[tokio::test]
    async fn a_list_says_when_there_are_more_than_it_shows() {
        for (held, partial) in [(LIST_MAX, false), (LIST_MAX + 1, true)] {
            let row = to_row(&workspace()).unwrap();
            let mock = Mock::new(vec![cursor(json!(vec![row; held]))]).await;
            let reply = ask(&mock.pool, json!({"op": "list"})).await.unwrap();
            assert_eq!(reply["workspaces"].as_array().unwrap().len(), LIST_MAX);
            assert_eq!(reply["partial"], partial);
        }
    }

    #[tokio::test]
    async fn a_workspace_deleted_during_a_read_is_looked_for_again() {
        let mock = Mock::new(vec![
            cursor(json!([{"workspace": to_row(&workspace()).unwrap(), "keys": keys(2)}])),
            cursor(json!([])),
            cursor(json!([])),
        ])
        .await;
        match ask(&mock.pool, json!({"op": "state", "workspace": WS})).await {
            Err(HandlerError::DocumentNotFound { collection, key }) => {
                assert_eq!((collection.as_str(), key.as_str()), (WORKSPACES, WS));
            }
            other => panic!("expected a missing workspace, got {other:?}"),
        }
    }

    /// 1228 is "database not found", a 404 like a missing collection.
    #[tokio::test]
    async fn a_missing_database_is_not_an_empty_one() {
        #[track_caller]
        fn reported(result: Result<Value, HandlerError>) {
            match result {
                Err(HandlerError::Query {
                    source:
                        ArangoError::Api {
                            error_num: 1228, ..
                        },
                    ..
                }) => {}
                other => panic!("expected the database's error, got {other:?}"),
            }
        }
        for operation in [
            json!({"op": "list"}),
            json!({"op": "state", "workspace": WS}),
            json!({"op": "history", "workspace": WS}),
        ] {
            let mock = Mock::new(vec![not_found(1228)]).await;
            reported(ask(&mock.pool, operation).await);
        }
        // Transaction begin.
        let mock = Mock::new(vec![not_found(1228)]).await;
        let restore = request("r1", json!({"op": "restore", "workspace": WS}));
        reported(write(&mock.pool, restore).await);
        // The early look of `add`, then its pointer cursor.
        let item = json!([{"kind": "item", "target": "documents/p"}]);
        let add = request("r1", json!({"op": "add", "workspace": WS, "entries": item}));
        for replies in [
            vec![not_found(1228)],
            vec![not_found(1203), not_found(1228)],
        ] {
            let mock = Mock::new(replies).await;
            reported(write(&mock.pool, add.clone()).await);
        }
    }

    #[tokio::test]
    async fn existing_collections_are_asked_for_and_not_made() {
        let there = || Reply::page(json!({"type": 2}));
        let mut mock = Mock::new(vec![there(), there(), there(), there()]).await;
        ensure_collections(&mock.pool).await.unwrap();
        for name in COLLECTIONS {
            mock.event(&format!("GET collection/{name}/properties"))
                .await;
        }
        assert!(mock.events.try_recv().is_err());
    }
}

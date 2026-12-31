//! Starting a read of the chosen files (g13 step 3).
//!
//! The read itself is a detached child, `commands/home_read.rs` of the CLI, as every
//! ingest that the daemon starts. Here a request is checked, and either answered at
//! once or handed on. Two reads of one user never run at the same time: the child
//! holds a lock in the user's folder, and the kernel frees it when the child ends.

use std::collections::BTreeMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::files::UserFiles;
use super::model::{IngestParams, MAX_NAMED_FILES};
use super::put::paired;
use super::reading::{self, Which};
use super::rules::{valid_key, valid_time};
use crate::config::HadesConfig;
use crate::db::ArangoPool;
use crate::dispatch::HandlerError;
use crate::ingest_jobs::records;

/// The time that a dry run looks at the map, of the 60 seconds of a request.
const DRY_BUDGET: Duration = Duration::from_secs(40);
/// How long a request waits for the read lock: a cleanup holds it for a moment too.
const LOCK_WAIT: Duration = Duration::from_secs(5);

/// What the child of a read is told. Only the sealed snapshot carries it, so no file
/// and no argument can make a process read a user's folder.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeRead {
    pub files: UserFiles,
    pub job: String,
    pub which: Which,
}

fn refused(reason: &'static str, detail: String) -> HandlerError {
    HandlerError::ReadRefused { reason, detail }
}

fn invalid(name: &str, reason: String) -> HandlerError {
    HandlerError::InvalidParameter {
        name: name.into(),
        reason,
    }
}

/// The shape of a request. It comes before any query, and no text repeats a value.
fn check(params: &IngestParams) -> Result<(), HandlerError> {
    if let Some(than) = &params.older_than
        && !valid_time(than)
    {
        return Err(invalid(
            "older_than",
            "a time has the shape 2026-12-24T10:11:12.123456789Z".into(),
        ));
    }
    let Some(files) = &params.files else {
        return Ok(());
    };
    if !(1..=MAX_NAMED_FILES).contains(&files.len()) {
        return Err(invalid(
            "files",
            format!(
                "files names 1 to {MAX_NAMED_FILES} row keys of home_files. This call names {}",
                files.len()
            ),
        ));
    }
    let mut seen = BTreeMap::new();
    for (i, key) in files.iter().enumerate() {
        if !valid_key(key) {
            return Err(invalid(
                "files",
                format!(
                    "files[{i}] is not a row key of home_files. A key is 32 lowercase \
                     hexadecimal characters"
                ),
            ));
        }
        if let Some(first) = seen.insert(key, i) {
            return Err(invalid(
                "files",
                format!("files names the same row key twice, at {first} and at {i}"),
            ));
        }
    }
    Ok(())
}

/// Start a read of the chosen files, or say what one would do.
pub async fn ingest(
    pool: &ArangoPool,
    config: &HadesConfig,
    params: IngestParams,
) -> Result<Value, HandlerError> {
    check(&params)?;
    let Some(files) = params.user_files else {
        return Err(refused(
            "off",
            "this endpoint keeps no copies of chosen files, so there is nothing to read".into(),
        ));
    };
    paired(pool, &files)?;
    if crate::embedding_profile::admission::is_managed(pool)
        .await
        .map_err(super::list::read_error)?
    {
        return Err(refused(
            "model_bound",
            "this database is bound to a model profile and holds no home map".into(),
        ));
    }
    let mut which = Which {
        only: params.files,
        older_than: params.older_than,
    };

    if params.dry_run {
        return dry_run(pool, &which).await;
    }
    let mut not_read = None;
    if let Some(keys) = &which.only {
        let (read, others) = reading::named(pool, keys, which.older_than.as_deref()).await?;
        if read.is_empty() {
            return Ok(json!({
                "job_id": null, "status": "nothing_to_read", "database": pool.database(),
                "not_read": others,
            }));
        }
        which.only = Some(read);
        not_read = Some(others);
    }

    let mut reply = records::start_home(pool, config, files, which).await?;
    if let Some(not_read) = not_read {
        reply["not_read"] = json!(not_read);
    }
    Ok(reply)
}

/// [`records::close_dead_reads`] under the user's read lock: no read runs then, so a
/// job of one that says it does has died.
pub(crate) async fn end_dead_reads(
    pool: &ArangoPool,
    files: &UserFiles,
) -> Result<(), HandlerError> {
    let folder = files.clone();
    let lock = tokio::task::spawn_blocking(move || folder.read_lock_within(LOCK_WAIT)).await;
    let lock = lock
        .map_err(|_| unavailable())?
        .map_err(|error| {
            tracing::warn!(%error, "a user's folder cannot be locked for a read");
            unavailable()
        })?
        .ok_or_else(records::read_runs)?;
    records::close_dead_reads(pool, files).await?;
    drop(lock);
    Ok(())
}

fn unavailable() -> HandlerError {
    refused(
        "unavailable",
        "this user's folder on the backend is not usable".into(),
    )
}

/// What a read would do. It writes nothing: no sweep, no state, no folder, no job.
async fn dry_run(pool: &ArangoPool, which: &Which) -> Result<Value, HandlerError> {
    let mut reply = json!({"dry_run": true, "database": pool.database()});
    if which.only.is_some() {
        let plan = reading::plan(pool, which, Some(DRY_BUDGET)).await?;
        reply["counts"] = json!(plan.counts);
        reply["not_read"] = json!(plan.not_read);
    } else {
        let older_than = which.older_than.as_deref();
        let counts = reading::count(pool, older_than, Some(DRY_BUDGET)).await?;
        reply["counts"] = json!(counts);
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::Mock;

    async fn asked(params: Value) -> (String, bool) {
        let mut mock = Mock::new(vec![]).await;
        let params: IngestParams = serde_json::from_value(params).unwrap();
        let config = HadesConfig::default();
        let error = ingest(&mock.pool, &config, params).await.unwrap_err();
        (error.to_string(), mock.events.try_recv().is_err())
    }

    #[tokio::test]
    async fn a_bad_list_of_files_reaches_no_database() {
        let key = |n: usize| format!("{n:032x}");
        let many: Vec<String> = (0..21).map(key).collect();
        let shape = "files[1] is not a row key of home_files. A key is 32 lowercase hexadecimal \
                     characters";
        for (files, text) in [
            (
                json!([]),
                "files names 1 to 20 row keys of home_files. This call names 0",
            ),
            (
                json!(many),
                "files names 1 to 20 row keys of home_files. This call names 21",
            ),
            (
                json!([key(1), key(2), key(1)]),
                "files names the same row key twice, at 0 and at 2",
            ),
            (json!([key(1), "0A".repeat(16)]), shape),
            (json!([key(1), "Work/secret.md"]), shape),
        ] {
            let (error, untouched) = asked(json!({"files": files})).await;
            assert_eq!(error, format!("invalid parameter 'files': {text}"));
            assert!(untouched, "{text}");
        }
        let (error, untouched) = asked(json!({"older_than": "yesterday"})).await;
        assert!(error.contains("a time has the shape"), "{error}");
        assert!(untouched);
    }

    #[tokio::test]
    async fn without_a_folder_there_is_nothing_to_read() {
        for params in [json!({}), json!({"dry_run": true})] {
            let (error, untouched) = asked(params).await;
            assert_eq!(
                error,
                "off: this endpoint keeps no copies of chosen files, so there is nothing to read"
            );
            assert!(untouched);
        }
    }

    /// The folder comes from the transport. A list in `files` is keys and never one.
    #[test]
    fn no_request_can_name_a_folder() {
        let folder = json!({"files_dir": "/srv", "database": "beta", "limits": {}});
        for params in [json!({"user_files": folder}), json!({"files": folder})] {
            assert!(serde_json::from_value::<IngestParams>(params).is_err());
        }
    }
}

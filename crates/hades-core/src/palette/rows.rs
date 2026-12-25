//! Palettes as rows of a database (s52).
//!
//! One name and version is one row of `hades_schema`, with `schema_type`
//! `palette`. A highlight names its palette by name and version for as long as
//! it is kept, so a row's kinds never change, and nothing here removes a row.
//! Only the default mark moves.

use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{Palette, PaletteError, check};
use crate::db::query::{FoldLimits, completed_mutation, completed_rows, query_fold};
use crate::db::{ArangoClient, ArangoError, ArangoPool, transaction};

/// The most palettes one database holds.
pub const MAX_PALETTES: usize = 50;

pub(crate) const COLLECTION: &str = "hades_schema";
/// ArangoDB's "collection or view not found". A missing database carries another
/// number, and a schema would not mend that.
const COLLECTION_NOT_FOUND: u32 = 1203;
/// One answer that carries stored rows. The largest list there can be is under
/// 400 KiB, so only a row that no apply wrote reaches this.
pub const MAX_READ_BYTES: usize = 1024 * 1024;
const SERVER_MEMORY_BYTES: u64 = 32 * 1024 * 1024;

/// The palette rows, each in the shape of [`Held`]. The limit is one row over
/// [`MAX_PALETTES`], so a list that is too long is seen and not cut.
const PALETTES: &str = "FOR d IN hades_schema FILTER d.schema_type == \"palette\" \
     SORT d.palette ASC, d.version DESC LIMIT @limit \
     RETURN {palette: {palette: d.palette, version: d.version, kinds: d.kinds}, \
     default: d.default == true}";
const LIMIT: usize = MAX_PALETTES + 1;

/// One row of `hades_schema` with `schema_type: "palette"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Held {
    pub palette: Palette,
    pub default: bool,
}

/// What an [`apply()`] did.
#[derive(Debug, Clone, Serialize)]
pub struct Applied {
    pub palette: String,
    pub version: u32,
    /// The row is new.
    pub added: bool,
    /// This row holds the default mark now.
    pub default: bool,
    /// Something was written.
    pub changed: bool,
}

/// What an apply writes.
#[derive(Debug)]
pub(crate) struct Change {
    /// A new row.
    added: bool,
    /// The default mark goes to this palette, from the row that holds it.
    takes_mark: bool,
    /// This palette holds the mark afterwards.
    default: bool,
}

/// Check the palette, then add its row, in one transaction.
///
/// The transaction holds `hades_schema` exclusively from before the read until
/// the commit. So of two applies at once the second sees what the first wrote,
/// and one row holds the mark.
pub async fn apply(
    pool: &ArangoPool,
    palette: &Palette,
    make_default: bool,
) -> Result<Applied, PaletteError> {
    check(palette)?;

    // `transaction::run` aborts only on an `ArangoError`, which cannot carry a
    // refusal. So the refusal is handed out through this slot.
    let refusal = Arc::new(Mutex::new(None));
    let slot = refusal.clone();
    let database = pool.database().to_string();
    let palette = palette.clone();
    let result = transaction::run(pool, vec![COLLECTION.into()], move |client| async move {
        read_and_write(client, &database, &palette, make_default)
            .await
            .map_err(|stop| match stop {
                PaletteError::Database(error) => error,
                refused => {
                    *slot.lock().expect("no holder of this lock panics") = Some(refused);
                    ArangoError::Request("palette refused".into())
                }
            })
    })
    .await;

    let source = match result {
        Ok(applied) => return Ok(applied),
        Err(source) => source,
    };
    if let Some(refused) = refusal
        .lock()
        .expect("no holder of this lock panics")
        .take()
    {
        return Err(refused);
    }
    // The transaction names its collection, so it does not begin without one.
    if is_missing_collection(&source) {
        return Err(no_schema(pool.database()));
    }
    Err(source.into())
}

/// Every palette of the database: name ascending, then the newest version
/// first. Empty when the database has none, or no `hades_schema`.
pub async fn held(pool: &ArangoPool) -> Result<Vec<Held>, ArangoError> {
    let limits = FoldLimits {
        batch_size: LIMIT as u32,
        response_bytes: MAX_READ_BYTES,
        max_rows: MAX_PALETTES as u64,
        server_memory_bytes: SERVER_MEMORY_BYTES,
    };
    let read = query_fold(
        pool,
        PALETTES,
        json!({"limit": LIMIT}),
        limits,
        Vec::new(),
        |rows, row| {
            rows.push(serde_json::from_value(row)?);
            Ok(())
        },
        (),
    )
    .await;
    match read {
        Err(error) if is_missing_collection(&error) => Ok(Vec::new()),
        read => read,
    }
}

/// Everything between the lock and the commit.
async fn read_and_write(
    client: ArangoClient,
    database: &str,
    palette: &Palette,
    make_default: bool,
) -> Result<Applied, PaletteError> {
    // `query_fold` takes a pool and opens its own cursor, so the transaction's
    // own client reads here, under the same bound.
    let client = client.with_response_limit(MAX_READ_BYTES)?;
    let held = read_locked(&client)
        .await?
        .ok_or_else(|| no_schema(database))?;
    let change = decide(database, &held, palette, make_default)?;

    // Off the old holder first, so no moment has two. Every row with the mark is
    // cleared, which also mends a database where a hand-written row has it too.
    if change.takes_mark {
        let aql = "FOR d IN hades_schema \
             FILTER d.schema_type == \"palette\" AND d.default == true \
             UPDATE d WITH {default: false} IN hades_schema";
        write(&client, aql, json!({})).await?;
    }
    let key = row_key(&palette.palette, palette.version);
    if change.added {
        let row = json!({
            "_key": key,
            "schema_type": "palette",
            "palette": palette.palette,
            "version": palette.version,
            "kinds": palette.kinds,
            "default": change.default,
            "applied_at": chrono::Utc::now().to_rfc3339(),
        });
        write(
            &client,
            "INSERT @row INTO hades_schema",
            json!({"row": row}),
        )
        .await?;
    } else if change.takes_mark {
        let aql = "UPDATE @key WITH {default: true} IN hades_schema";
        write(&client, aql, json!({"key": key})).await?;
    }

    Ok(Applied {
        palette: palette.palette.clone(),
        version: palette.version,
        added: change.added,
        default: change.default,
        changed: change.added || change.takes_mark,
    })
}

/// The palettes as the transaction sees them, or `None` when no schema was ever
/// applied to the database.
async fn read_locked(client: &ArangoClient) -> Result<Option<Vec<Held>>, ArangoError> {
    #[derive(Deserialize)]
    struct Read {
        schema: bool,
        palettes: Vec<Held>,
    }
    let aql = format!(
        "RETURN {{schema: LENGTH(FOR d IN hades_schema \
         FILTER d.schema_type == \"schema_meta\" LIMIT 1 RETURN 1) > 0, \
         palettes: ({PALETTES})}}"
    );
    let body = json!({
        "query": aql,
        "bindVars": {"limit": LIMIT},
        "memoryLimit": SERVER_MEMORY_BYTES,
    });
    let answer = client.post("cursor", &body).await?;
    let row = completed_rows(&answer)?
        .first()
        .ok_or_else(|| ArangoError::Request("the palette read answered no row".into()))?;
    let read = Read::deserialize(row)?;
    Ok(read.schema.then_some(read.palettes))
}

async fn write(
    client: &ArangoClient,
    aql: &str,
    bind_vars: serde_json::Value,
) -> Result<(), ArangoError> {
    let body = json!({"query": aql, "bindVars": bind_vars});
    completed_mutation(&client.post("cursor", &body).await?)
}

/// Pure. What `apply` does, given what is held.
pub(crate) fn decide(
    database: &str,
    held: &[Held],
    palette: &Palette,
    make_default: bool,
) -> Result<Change, PaletteError> {
    let same = held.iter().find(|row| {
        row.palette.palette == palette.palette && row.palette.version == palette.version
    });
    if same.is_some_and(|row| row.palette.kinds != palette.kinds) {
        return Err(PaletteError::Refused(format!(
            "palette '{}' version {} is held with other kinds. The kinds of a version never \
             change, and a change is a new version",
            palette.palette, palette.version
        )));
    }
    if same.is_none() && held.len() >= MAX_PALETTES {
        return Err(PaletteError::Refused(format!(
            "database '{database}' holds {MAX_PALETTES} palettes, the most it can hold"
        )));
    }
    let has_mark = same.is_some_and(|row| row.default);
    // The first palette takes the mark unasked, so a database that holds a
    // palette has a default.
    let takes_mark = !has_mark && (make_default || held.is_empty());
    Ok(Change {
        added: same.is_none(),
        takes_mark,
        default: has_mark || takes_mark,
    })
}

/// The key of the row that holds this name and version.
pub(crate) fn row_key(name: &str, version: u32) -> String {
    format!("palette__{name}__{version}")
}

fn no_schema(database: &str) -> PaletteError {
    PaletteError::Refused(format!(
        "database '{database}' has no schema yet. Its schema is applied first, with hades schema apply"
    ))
}

fn is_missing_collection(error: &ArangoError) -> bool {
    matches!(
        error,
        ArangoError::Api {
            error_num: COLLECTION_NOT_FOUND,
            ..
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};
    use crate::palette::{Color, Effect, Kind, parse};
    use serde_json::Value;

    const FOURTH: &str = include_str!("../../tests/fixtures/palette_fourth.yaml");

    fn fourth() -> Palette {
        parse(FOURTH).unwrap()
    }

    fn named(name: &str, version: u32) -> Palette {
        Palette {
            palette: name.into(),
            version,
            ..fourth()
        }
    }

    fn row(palette: Palette, default: bool) -> Held {
        Held { palette, default }
    }

    /// What `decide` answers for a palette it takes.
    fn change(held: &[Held], palette: &Palette, make_default: bool) -> (bool, bool, bool) {
        let change = decide("db", held, palette, make_default).unwrap();
        (change.added, change.takes_mark, change.default)
    }

    fn refusal(result: Result<impl std::fmt::Debug, PaletteError>) -> String {
        match result {
            Err(PaletteError::Refused(text)) => text,
            other => panic!("not refused: {other:?}"),
        }
    }

    #[test]
    fn the_first_palette_is_the_default() {
        for flag in [false, true] {
            assert_eq!(change(&[], &fourth(), flag), (true, true, true));
        }
        // The second one is not, without the flag.
        let held = [row(named("first", 1), true)];
        assert_eq!(change(&held, &fourth(), false), (true, false, false));
    }

    #[test]
    fn the_flag_moves_the_mark() {
        let held = [row(named("first", 1), true), row(fourth(), false)];
        // To a new row, and to one that is held.
        assert_eq!(change(&held, &named("third", 1), true), (true, true, true));
        assert_eq!(change(&held, &fourth(), true), (false, true, true));
        // The holder keeps it, and nothing is written for that.
        assert_eq!(
            change(&held, &named("first", 1), true),
            (false, false, true)
        );
    }

    #[test]
    fn a_new_version_does_not_take_the_mark() {
        let held = [row(named("lab-notes", 1), true)];
        let next = named("lab-notes", 2);
        assert_eq!(change(&held, &next, false), (true, false, false));
        assert_eq!(change(&held, &next, true), (true, true, true));
    }

    #[test]
    fn a_held_version_keeps_its_kinds() {
        let held = [row(fourth(), true)];
        let mut meaning = fourth();
        meaning.kinds[1].meaning = "Another guess.".into();
        let mut order = fourth();
        order.kinds.swap(0, 1);
        let mut added = fourth();
        added.kinds.push(Kind {
            label: "extra".into(),
            color: Color::Red,
            ..added.kinds[0].clone()
        });
        for changed in [meaning, order, added] {
            for flag in [false, true] {
                assert_eq!(
                    refusal(decide("db", &held, &changed, flag)),
                    "palette 'lab-notes' version 1 is held with other kinds. The kinds of a \
                     version never change, and a change is a new version"
                );
            }
        }
    }

    #[test]
    fn the_same_file_again_changes_nothing() {
        for default in [false, true] {
            let held = [row(named("first", 1), !default), row(fourth(), default)];
            assert_eq!(change(&held, &fourth(), false), (false, false, default));
        }
    }

    #[test]
    fn the_fifty_first_is_refused() {
        let mut held: Vec<Held> = (1..50).map(|v| row(named("many", v), v == 1)).collect();
        assert_eq!(change(&held, &fourth(), false), (true, false, false));
        held.push(row(fourth(), false));
        assert_eq!(held.len(), MAX_PALETTES);
        assert_eq!(
            refusal(decide("lab", &held, &named("many", 51), true)),
            "database 'lab' holds 50 palettes, the most it can hold"
        );
        // A full database still takes a file it holds, and still moves the mark.
        assert_eq!(change(&held, &fourth(), false), (false, false, false));
        assert_eq!(change(&held, &fourth(), true), (false, true, true));
    }

    #[test]
    fn the_largest_list_fits_its_limit() {
        // Every text is quotes, and JSON writes each one in two bytes.
        let colors = [
            Color::Yellow,
            Color::Purple,
            Color::Blue,
            Color::Green,
            Color::Red,
            Color::Orange,
            Color::Teal,
        ];
        let kinds = colors
            .into_iter()
            .enumerate()
            .map(|(i, color)| Kind {
                label: format!("{}{i}", "k".repeat(31)),
                shown_as: "\"".repeat(40),
                color,
                meaning: "\"".repeat(300),
                effect: if i == 0 {
                    Effect::Nothing
                } else {
                    Effect::Edge
                },
                note_type: None,
                relation: (i > 0).then(|| "r".repeat(64)),
                field: None,
            })
            .collect();
        let palette = Palette {
            palette: "n".repeat(64),
            version: u32::MAX,
            kinds,
        };
        check(&palette).unwrap();
        // One byte more in a text is refused, so no palette is larger.
        let mut over = palette.clone();
        over.kinds[0].meaning.push('"');
        assert!(check(&over).is_err());

        let rows = vec![row(palette, false); MAX_PALETTES];
        let bytes = serde_json::to_vec(&json!({"result": rows, "hasMore": false}))
            .unwrap()
            .len();
        assert!(bytes < MAX_READ_BYTES, "{bytes} bytes");
    }

    #[tokio::test]
    async fn a_bad_palette_sends_nothing() {
        let mut mock = Mock::new(Vec::new()).await;
        let mut palette = fourth();
        palette.kinds.truncate(1);
        assert_eq!(
            refusal(apply(&mock.pool, &palette, true).await),
            "palette 'lab-notes' holds 1 kinds, and a palette holds 2 to 7"
        );
        assert!(mock.events.try_recv().is_err());
    }

    fn transaction(status: &str) -> Reply {
        Reply::page(json!({"result": {"id": "123", "status": status}}))
    }

    fn rows(rows: Value) -> Reply {
        Reply::page(json!({"result": rows, "hasMore": false}))
    }

    fn api_error(status: u16, error_num: u32) -> Reply {
        Reply {
            status,
            body: json!({"error": true, "code": status, "errorNum": error_num, "errorMessage": "injected"}),
            gate: None,
        }
    }

    #[tokio::test]
    async fn an_apply_reads_then_writes_in_one_transaction() {
        let held = json!([{"schema": true, "palettes": [row(named("first", 1), true)]}]);
        let mut mock = Mock::new(vec![
            transaction("running"),
            rows(held),
            rows(json!([])),
            rows(json!([])),
            transaction("committed"),
        ])
        .await;
        let applied = apply(&mock.pool, &fourth(), true).await.unwrap();
        assert_eq!(
            serde_json::to_value(applied).unwrap(),
            json!({"palette": "lab-notes", "version": 1, "added": true, "default": true, "changed": true})
        );
        let begin = mock.event("POST transaction/begin").await;
        assert_eq!(begin["collections"]["exclusive"], json!(["hades_schema"]));
        let read = mock.event("POST cursor").await;
        assert_eq!(read["bindVars"], json!({"limit": 51}));
        // The mark is off the old holder before the new row has it.
        let clear = mock.event("POST cursor").await;
        assert!(clear["query"].as_str().unwrap().contains("UPDATE"));
        let insert = mock.event("POST cursor").await;
        let stored = &insert["bindVars"]["row"];
        assert_eq!(stored["_key"], "palette__lab-notes__1");
        assert_eq!(stored["schema_type"], "palette");
        assert_eq!(stored["default"], true);
        assert_eq!(stored["kinds"], json!(fourth().kinds));
        assert!(stored["applied_at"].is_string());
        mock.event("PUT transaction/123").await;
    }

    #[tokio::test]
    async fn a_refusal_inside_the_transaction_aborts_it() {
        let mut mock = Mock::new(vec![
            transaction("running"),
            rows(json!([{"schema": false, "palettes": []}])),
            transaction("aborted"),
        ])
        .await;
        assert_eq!(
            refusal(apply(&mock.pool, &fourth(), false).await),
            "database 'fixture' has no schema yet. Its schema is applied first, with hades schema apply"
        );
        mock.event("POST transaction/begin").await;
        mock.event("POST cursor").await;
        mock.event("DELETE transaction/123").await;
    }

    #[tokio::test]
    async fn only_a_missing_collection_reads_as_no_schema() {
        let mock = Mock::new(vec![api_error(404, 1203), api_error(404, 1203)]).await;
        assert!(
            refusal(apply(&mock.pool, &fourth(), false).await)
                .starts_with("database 'fixture' has no schema yet.")
        );
        assert_eq!(held(&mock.pool).await.unwrap(), []);

        // 1228 is a missing database, and 11 a refused account.
        for (status, error_num) in [(404, 1228), (403, 11)] {
            let mock = Mock::new(vec![
                api_error(status, error_num),
                api_error(status, error_num),
            ])
            .await;
            assert!(matches!(
                apply(&mock.pool, &fourth(), false).await,
                Err(PaletteError::Database(_))
            ));
            assert!(held(&mock.pool).await.is_err());
        }
    }

    #[tokio::test]
    async fn a_read_over_its_limit_is_refused() {
        let large = "x".repeat(MAX_READ_BYTES);
        let mock = Mock::new(vec![
            transaction("running"),
            rows(json!([large])),
            transaction("aborted"),
            rows(json!([large])),
        ])
        .await;
        for error in [
            apply(&mock.pool, &fourth(), false)
                .await
                .unwrap_err()
                .to_string(),
            held(&mock.pool).await.unwrap_err().to_string(),
        ] {
            assert!(error.contains("response body rejected"), "{error}");
        }
    }
}

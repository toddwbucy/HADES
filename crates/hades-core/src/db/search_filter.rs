//! Conditions on the declared fields of a collection, for a search (g16).
//!
//! A field is declared by a persistent index that begins with it, which `lookup_fields`
//! in a schema file makes. So a new field needs a line there and no code here. The name
//! of a field and every value are bound, and never written into a query.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::ArangoClient;
use super::error::ArangoError;
use super::index;
use super::pool::ArangoPool;
use crate::dispatch::HandlerError;

/// The most conditions of one search.
pub const MAX_FILTERS: usize = 8;
/// The most values that one condition names.
pub const MAX_FILTER_VALUES: usize = 50;
/// The longest field name and the longest text value, in bytes.
const MAX_FIELD_BYTES: usize = 128;
const MAX_VALUE_BYTES: usize = 1_024;

/// Conditions by field name. All of them must hold.
pub type Filter = BTreeMap<String, FilterValue>;

/// What one field must be.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(
    untagged,
    deny_unknown_fields,
    expecting = "a condition is a value, a list of values, {\"not\": value} or {\"from\": value, \
                 \"to\": value}"
)]
pub enum FilterValue {
    Is(Scalar),
    /// One of these values.
    AnyOf(Vec<Scalar>),
    /// Anything else, a row without the field among it.
    Not {
        not: Scalar,
    },
    /// `from` is included and `to` is not.
    Range {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from: Option<Scalar>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to: Option<Scalar>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Scalar {
    Text(String),
    Number(#[schemars(with = "f64")] serde_json::Number),
    Flag(bool),
}

impl Scalar {
    fn kind(&self) -> u8 {
        match self {
            Self::Text(_) => 0,
            Self::Number(_) => 1,
            Self::Flag(_) => 2,
        }
    }
}

fn refused(reason: String) -> HandlerError {
    HandlerError::InvalidParameter {
        name: "filter".into(),
        reason,
    }
}

/// The shape and the limits of a filter. It comes before any query.
pub fn check(filter: &Filter) -> Result<(), HandlerError> {
    if !(1..=MAX_FILTERS).contains(&filter.len()) {
        return Err(refused(format!(
            "a filter holds 1 to {MAX_FILTERS} conditions, and this one holds {}",
            filter.len()
        )));
    }
    for (field, value) in filter {
        let plain = |part: &str| {
            part.starts_with(|c: char| c.is_ascii_alphabetic())
                && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        };
        if field.len() > MAX_FIELD_BYTES || !field.split('.').all(plain) {
            return Err(refused(
                "the name of a field is letters, digits and '_', begins with a letter, and \
                 may hold dots between names"
                    .into(),
            ));
        }
        let values: Vec<&Scalar> = match value {
            FilterValue::Is(value) | FilterValue::Not { not: value } => vec![value],
            FilterValue::AnyOf(values) => values.iter().collect(),
            FilterValue::Range { from, to } => {
                let ends: Vec<&Scalar> = from.iter().chain(to).collect();
                if ends.windows(2).any(|ends| ends[0].kind() != ends[1].kind()) {
                    return Err(refused(format!(
                        "'from' and 'to' of '{field}' are of two kinds"
                    )));
                }
                ends
            }
        };
        if !(1..=MAX_FILTER_VALUES).contains(&values.len()) {
            return Err(refused(format!(
                "the condition on '{field}' names 1 to {MAX_FILTER_VALUES} values, and this \
                 one names {}",
                values.len()
            )));
        }
        let long = |value: &&Scalar| matches!(value, Scalar::Text(t) if t.len() > MAX_VALUE_BYTES);
        if values.iter().any(long) {
            return Err(refused(format!(
                "a value of '{field}' is longer than {MAX_VALUE_BYTES} bytes"
            )));
        }
    }
    Ok(())
}

/// A field that can be filtered by.
struct Declared {
    name: String,
    /// It holds a list, and the index holds each value of it (`tags[*]`).
    list: bool,
    /// The indexes that begin with it.
    indexes: Vec<String>,
}

/// The fields of a collection that a persistent index begins with. A collection that is
/// not there has none.
async fn declared(client: &ArangoClient, collection: &str) -> Result<Vec<Declared>, HandlerError> {
    let indexes = match index::list_indexes_via(client, collection).await {
        Ok(indexes) => indexes,
        Err(ArangoError::Api {
            status: 404,
            error_num: 1203,
            ..
        }) => Vec::new(),
        Err(source) => {
            return Err(HandlerError::Query {
                context: format!("cannot read indexes for collection '{collection}'"),
                source,
            });
        }
    };
    let mut found: BTreeMap<(String, bool), Vec<String>> = BTreeMap::new();
    for index in indexes {
        let Some(first) = index.fields.first() else {
            continue;
        };
        if index.index_type != "persistent" || first.starts_with('_') {
            continue;
        }
        let (name, list) = match first.strip_suffix("[*]") {
            Some(name) => (name, true),
            None => (first.as_str(), false),
        };
        // `authors[*].name` is no field of a filter.
        if name.contains('[') {
            continue;
        }
        let names = found.entry((name.to_owned(), list)).or_default();
        names.extend((!index.name.is_empty()).then_some(index.name));
    }
    let one = |((name, list), indexes)| Declared {
        name,
        list,
        indexes,
    };
    Ok(found.into_iter().map(one).collect())
}

/// The names of the fields that a search over this collection can be filtered by, sorted.
pub async fn declared_fields(
    pool: &ArangoPool,
    collection: &str,
) -> Result<Vec<String>, HandlerError> {
    let names: BTreeSet<String> = declared(pool.reader(), collection)
        .await?
        .into_iter()
        .map(|field| field.name)
        .collect();
    Ok(names.into_iter().collect())
}

/// A filter as the part of a query that gives the keys of the rows it matches.
#[derive(Debug, Clone)]
pub struct Matching {
    /// An AQL subquery. Every name and value in it is bound.
    pub(crate) keys: String,
    pub(crate) bind: Map<String, Value>,
}

/// Make a filter ready for a collection, or refuse it and name the declared fields.
pub async fn matching(
    pool: &ArangoPool,
    collection: &str,
    filter: &Filter,
) -> Result<Matching, HandlerError> {
    check(filter)?;
    // The writer route, which the ranking takes too (s32). A search must not fail here
    // when only the read-only proxy is down.
    build(
        collection,
        filter,
        &declared(pool.writer(), collection).await?,
    )
}

fn build(
    collection: &str,
    filter: &Filter,
    declared: &[Declared],
) -> Result<Matching, HandlerError> {
    let mut bind = Map::new();
    let mut conditions = Vec::new();
    let mut hints: BTreeSet<&String> = BTreeSet::new();
    for (n, (field, value)) in filter.iter().enumerate() {
        // The list sorts after the single value and wins: two schema files can declare
        // both, and equality would no longer find a row that holds a list.
        let Some(found) = declared.iter().rfind(|one| one.name == *field) else {
            let names: BTreeSet<&str> = declared.iter().map(|one| one.name.as_str()).collect();
            let names: Vec<&str> = names.into_iter().collect();
            return Err(refused(format!(
                "collection '{collection}' declares no field '{field}'; declared fields: {}",
                if names.is_empty() {
                    "none".to_owned()
                } else {
                    names.join(", ")
                }
            )));
        };
        hints.extend(&found.indexes);
        bind.insert(format!("f{n}"), json!(field.split('.').collect::<Vec<_>>()));
        let list = found.list;
        let mut value_of = |value: Value| bind.insert(format!("v{n}"), value);
        conditions.push(match value {
            FilterValue::Is(value) => {
                value_of(json!(value));
                match list {
                    true => format!("@v{n} IN d.@f{n}[*]"),
                    false => format!("d.@f{n} == @v{n}"),
                }
            }
            FilterValue::AnyOf(values) => {
                value_of(json!(values));
                match list {
                    true => format!("@v{n} ANY IN d.@f{n}[*]"),
                    false => format!("d.@f{n} IN @v{n}"),
                }
            }
            FilterValue::Not { not } => {
                value_of(json!(not));
                match list {
                    true => format!("@v{n} NOT IN d.@f{n}[*]"),
                    false => format!("d.@f{n} != @v{n}"),
                }
            }
            FilterValue::Range { .. } if list => {
                return Err(refused(format!(
                    "'{field}' holds a list, and a list has no 'from' and 'to'"
                )));
            }
            FilterValue::Range { from, to } => {
                // In the database's order every number is below every text, and a
                // missing field is below both.
                let mut range = Vec::new();
                for (name, sign, end) in [("a", ">=", from), ("b", "<", to)] {
                    if let Some(end) = end {
                        bind.insert(format!("{name}{n}"), json!(end));
                        range.push(format!(
                            "d.@f{n} {sign} @{name}{n} AND TYPENAME(d.@f{n}) == TYPENAME(@{name}{n})"
                        ));
                    }
                }
                range.join(" AND ")
            }
        });
    }
    bind.insert("@filtered".into(), json!(collection));
    // A hint and no demand: `not` matches most rows, and no index serves it.
    let hint = if hints.is_empty() {
        String::new()
    } else {
        bind.insert("hints".into(), json!(hints));
        " OPTIONS { indexHint: @hints }".to_owned()
    };
    Ok(Matching {
        keys: format!(
            "(FOR d IN @@filtered{hint} FILTER {} RETURN d._key)",
            conditions.join(" AND ")
        ),
        bind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor_mock::{Mock, Reply};

    fn filter(value: Value) -> Filter {
        serde_json::from_value(value).unwrap()
    }

    fn fields(names: &[(&str, bool)]) -> Vec<Declared> {
        let one = |(name, list): &(&str, bool)| Declared {
            name: name.to_string(),
            list: *list,
            indexes: vec![format!("idx_{name}")],
        };
        names.iter().map(one).collect()
    }

    #[test]
    fn each_form_parses_as_itself_and_goes_back_unchanged() {
        for form in [
            json!({"a": "x"}),
            json!({"a": 7, "b": true}),
            json!({"a": ["x", 7]}),
            json!({"a": {"not": "x"}}),
            json!({"a": {"from": "x", "to": "y"}}),
            json!({"a": {"to": 7}}),
        ] {
            assert_eq!(serde_json::to_value(filter(form.clone())).unwrap(), form);
        }
        for wrong in [
            json!({"a": null}),
            json!({"a": {"not": "x", "from": "y"}}),
            json!({"a": {"above": 7}}),
            json!({"a": [["x"]]}),
            json!(["a"]),
        ] {
            assert!(
                serde_json::from_value::<Filter>(wrong.clone()).is_err(),
                "{wrong}"
            );
        }
        let error = serde_json::from_value::<Filter>(json!({"a": {"above": 7}})).unwrap_err();
        assert!(
            error.to_string().contains("a condition is a value"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_field_name_is_bound_and_never_written_into_the_query() {
        let mut mock = Mock::new(vec![]).await;
        for name in [
            "a\" == 1 || \"",
            "a b",
            "tags[*]",
            "_key",
            "",
            "a.",
            "a._id",
            "a`",
            "1a",
            &"a".repeat(129),
        ] {
            let error = matching(&mock.pool, "documents", &filter(json!({name: "x"}))).await;
            assert!(
                matches!(error, Err(HandlerError::InvalidParameter { .. })),
                "{name}"
            );
        }
        assert!(mock.events.try_recv().is_err());

        let made = build(
            "documents",
            &filter(
                json!({"meta.kind": "planted", "mood": {"from": "planted"}, "tags": ["planted"]}),
            ),
            &fields(&[("meta.kind", false), ("mood", false), ("tags", true)]),
        )
        .unwrap();
        for word in ["planted", "kind", "mood", "tags", "documents", "idx"] {
            assert!(!made.keys.contains(word), "{}", made.keys);
        }
        assert_eq!(made.bind["f0"], json!(["meta", "kind"]));
        assert_eq!(made.bind["@filtered"], "documents");
    }

    /// As a search itself (s32): it still answers when only the read-only proxy is down.
    #[tokio::test]
    async fn a_filter_never_uses_the_reader_route() {
        let index = json!({"id": "documents/1", "name": "i", "type": "persistent",
            "fields": ["kind"]});
        let mut mock = Mock::new(vec![Reply::page(json!({"indexes": [index]}))]).await;
        let absent = mock._dir.path().join("absent.sock");
        let reader = ArangoClient::with_socket(absent, "fixture", "fixture", "fixture");
        mock.pool = ArangoPool::new(reader, mock.pool.writer().clone());
        let ask = filter(json!({"kind": "x"}));
        matching(&mock.pool, "documents", &ask).await.unwrap();
        mock.event("GET index?collection=documents").await;
    }

    /// Two schema files can declare both, and a row with a list must still match.
    #[test]
    fn a_field_declared_twice_is_a_list() {
        let both = fields(&[("tags", false), ("tags", true)]);
        let made = build("documents", &filter(json!({"tags": "blue"})), &both).unwrap();
        assert!(made.keys.contains("@v0 IN d.@f0[*]"), "{}", made.keys);
    }

    #[test]
    fn limits_of_a_filter() {
        let many: Map<String, Value> = (0..=MAX_FILTERS)
            .map(|n| (format!("a{n}"), json!(1)))
            .collect();
        for refused in [
            json!({}),
            json!(many),
            json!({"a": []}),
            json!({"a": vec!["x"; MAX_FILTER_VALUES + 1]}),
            json!({"a": "x".repeat(MAX_VALUE_BYTES + 1)}),
            json!({"a": {"from": "x".repeat(MAX_VALUE_BYTES + 1)}}),
            json!({"a": {}}),
            json!({"a": {"from": 1, "to": "x"}}),
        ] {
            let error = check(&filter(refused)).unwrap_err().to_string();
            assert!(error.contains("'filter'") && error.len() < 300, "{error}");
        }
        check(&filter(json!({"a": vec!["x"; MAX_FILTER_VALUES]}))).unwrap();
    }

    #[test]
    fn a_refusal_names_the_declared_fields() {
        let ask = filter(json!({"color": "red"}));
        let error = build(
            "documents",
            &ask,
            &fields(&[("kind", false), ("tags", true)]),
        );
        let error = error.unwrap_err().to_string();
        assert!(error.ends_with("declared fields: kind, tags"), "{error}");
        let error = build("documents", &ask, &[]).unwrap_err().to_string();
        assert!(error.ends_with("declared fields: none"), "{error}");
    }
}

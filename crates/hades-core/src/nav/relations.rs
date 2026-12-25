//! The relations at the top of a database with no map: its `links` (g11, s55).
//!
//! They come from the server's list of named graphs. Any client that can make a
//! graph can write what stands there, so only names that are in the server's own
//! list of collections are kept. They are held as places in that list, because the
//! definitions can be 1 MiB of short names.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Deserialize;
use serde_json::{Value, json};

use super::model::{is_edge, may_be_group, sent};
use super::{LINKS_BYTES, RESPONSE_BYTES};
use crate::db::crud::CollectionInfo;
use crate::db::{ArangoError, ArangoPool};
use crate::dispatch::HandlerError;

/// The named graphs, as the server lists them.
#[derive(Deserialize)]
pub(super) struct GraphList {
    graphs: Vec<Graph>,
}

#[derive(Deserialize)]
struct Graph {
    #[serde(rename = "edgeDefinitions")]
    definitions: Vec<Definition>,
}

#[derive(Deserialize)]
struct Definition {
    collection: String,
    from: Vec<String>,
    to: Vec<String>,
}

pub(super) async fn graphs(pool: &ArangoPool) -> Result<GraphList, ArangoError> {
    let limited = pool.reader().clone().with_response_limit(RESPONSE_BYTES)?;
    let list = limited.get("gharial").await?;
    // The error of the parser can repeat a text of any length.
    serde_json::from_value(list).map_err(|_| {
        ArangoError::Request("the list of named graphs has a shape that is not known".into())
    })
}

/// An edge collection that a named graph defines, and the groups that it joins.
/// Each is a place in the list of collections.
pub(super) struct Relation {
    collection: usize,
    from: BTreeSet<u32>,
    to: BTreeSet<u32>,
}

impl Relation {
    pub(super) fn name<'a>(&self, there: &'a [CollectionInfo]) -> &'a str {
        &there[self.collection].name
    }
}

/// The relations that the graphs define, each once: one that is in two graphs has
/// the groups of both.
///
/// The bookkeeping of HADES and the edges of the home map are left out. So is a
/// relation whose collection was dropped, which a graph can go on naming: a query
/// that counted it would fail. A list names only what can be opened as a group.
pub(super) fn relations(list: GraphList, there: &[CollectionInfo]) -> Vec<Relation> {
    let places: HashMap<&str, usize> = there
        .iter()
        .enumerate()
        .map(|(at, collection)| (collection.name.as_str(), at))
        .collect();
    let mut found: BTreeMap<usize, Relation> = BTreeMap::new();
    for definition in list.graphs.into_iter().flat_map(|graph| graph.definitions) {
        let name = definition.collection.as_str();
        let Some(&collection) = places.get(name) else {
            continue;
        };
        if !is_edge(&there[collection]) || name.starts_with("home_") || name.starts_with("hades_") {
            continue;
        }
        let groups = |names: &[String]| -> Vec<u32> {
            names
                .iter()
                .filter_map(|name| places.get(name.as_str()))
                .filter(|at| may_be_group(&there[**at].name, is_edge(&there[**at])))
                .filter_map(|at| u32::try_from(*at).ok())
                .collect()
        };
        let relation = found.entry(collection).or_insert_with(|| Relation {
            collection,
            from: BTreeSet::new(),
            to: BTreeSet::new(),
        });
        relation.from.extend(groups(&definition.from));
        relation.to.extend(groups(&definition.to));
    }
    found.into_values().collect()
}

/// The first `limit` relations, the largest count first and then by name. `counts`
/// has the number of edges of each.
///
/// They are held to [`LINKS_BYTES`]. More than that is refused, for a list that
/// ends early would look like all of it.
pub(super) fn links(
    relations: Vec<Relation>,
    counts: &[u64],
    there: &[CollectionInfo],
    limit: usize,
) -> Result<Vec<Value>, HandlerError> {
    let mut relations: Vec<(u64, Relation)> = counts.iter().copied().zip(relations).collect();
    relations.sort_by(|(more, a), (fewer, b)| {
        fewer
            .cmp(more)
            .then_with(|| a.name(there).cmp(b.name(there)))
    });
    relations.truncate(limit);

    let names = |places: &BTreeSet<u32>| -> Vec<&str> {
        let mut names: Vec<&str> = places
            .iter()
            .map(|at| there[*at as usize].name.as_str())
            .collect();
        names.sort_unstable();
        names
    };
    let mut bytes = BRACKETS;
    let mut links = Vec::with_capacity(relations.len());
    for (count, relation) in relations {
        let link = link(
            relation.name(there),
            &names(&relation.from),
            &names(&relation.to),
            count,
        );
        bytes += sent(&link) + 1;
        // Before the next one is made: 200 of them could be large.
        if bytes > LINKS_BYTES + 1 {
            return Err(HandlerError::InvalidParameter {
                name: "link_limit".into(),
                reason: "the relations of this page name more collections than one reply holds. \
                         A smaller link_limit fits"
                    .into(),
            });
        }
        links.push(link);
    }
    Ok(links)
}

/// The brackets around the list.
const BRACKETS: usize = 2;

/// One relation. If it is over [`LINKS_BYTES`] by itself, no `link_limit` could
/// show it. Then its two lists are cut to what fits, a name of each in turn, and
/// `groups_cut: true` says that they are not whole. Its count is always whole.
fn link(name: &str, from: &[&str], to: &[&str], count: u64) -> Value {
    let whole = json!({
        "relation": name, "from_groups": from, "to_groups": to, "count": count,
    });
    if sent(&whole) + BRACKETS <= LINKS_BYTES {
        return whole;
    }
    let mut cut = json!({
        "relation": name, "from_groups": [], "to_groups": [], "count": count,
        "groups_cut": true,
    });
    let mut room = LINKS_BYTES - BRACKETS - sent(&cut);
    let mut kept = [Vec::new(), Vec::new()];
    'full: for at in 0..from.len().max(to.len()) {
        for (list, kept) in [from, to].into_iter().zip(&mut kept) {
            let Some(name) = list.get(at) else { continue };
            // The comma after it too.
            let bytes = sent(&json!(name)) + 1;
            if bytes > room {
                break 'full;
            }
            room -= bytes;
            kept.push(*name);
        }
    }
    let [from, to] = kept;
    cut["from_groups"] = json!(from);
    cut["to_groups"] = json!(to);
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Collections of these names. One that ends in `_edges` joins others.
    fn there<T: AsRef<str>>(names: &[T]) -> Vec<CollectionInfo> {
        names
            .iter()
            .map(|name| CollectionInfo {
                name: name.as_ref().into(),
                collection_type: if name.as_ref().ends_with("_edges") {
                    3
                } else {
                    CollectionInfo::DOCUMENT_TYPE
                },
            })
            .collect()
    }

    fn list(graphs: Value) -> GraphList {
        serde_json::from_value(json!({"graphs": graphs})).unwrap()
    }

    fn definition(collection: &str, from: Value, to: Value) -> Value {
        json!({"collection": collection, "from": from, "to": to})
    }

    #[test]
    fn a_relation_of_two_graphs_is_listed_once() {
        let there = there(&["b", "a", "c", "z_edges", "x_edges", "y_edges"]);
        let graphs = json!([
            {"name": "one", "edgeDefinitions": [
                definition("z_edges", json!(["b"]), json!(["a"])),
                definition("y_edges", json!(["a"]), json!(["a"])),
            ]},
            {"name": "two", "edgeDefinitions": [
                definition("z_edges", json!(["b", "a"]), json!(["c"])),
                definition("x_edges", json!([]), json!(["c"])),
            ]},
        ]);
        let found = relations(list(graphs.clone()), &there);
        let names: Vec<&str> = found.iter().map(|r| r.name(&there)).collect();
        assert_eq!(names, ["z_edges", "x_edges", "y_edges"]);
        let shown = |limit| {
            let found = relations(list(graphs.clone()), &there);
            // In the order of the collections: z, x and y.
            links(found, &[5, 7, 5], &there, limit).unwrap()
        };
        let all = [
            json!({"relation": "x_edges", "from_groups": [], "to_groups": ["c"], "count": 7}),
            json!({"relation": "y_edges", "from_groups": ["a"], "to_groups": ["a"], "count": 5}),
            json!({
                "relation": "z_edges", "from_groups": ["a", "b"], "to_groups": ["a", "c"],
                "count": 5,
            }),
        ];
        assert_eq!(shown(3), all);
        assert_eq!(shown(2), all[..2]);
    }

    #[test]
    fn a_name_that_cannot_be_opened_is_not_listed() {
        let there = there(&[
            "notes",
            "embeddings",
            "hades_ws_entries",
            "notes_edges",
            "home_contains_edges",
            "hades_ws_edges",
        ]);
        let long = "x".repeat(10_000);
        let graphs = json!([{"edgeDefinitions": [
            definition("notes_edges", json!(["notes", "embeddings", long]),
                json!(["hades_ws_entries", "gone", "notes_edges"])),
            definition("home_contains_edges", json!(["notes"]), json!(["notes"])),
            definition("hades_ws_edges", json!(["notes"]), json!(["notes"])),
            definition("gone_edges", json!(["notes"]), json!(["notes"])),
            // A collection that holds rows and no edges.
            definition("notes", json!(["notes"]), json!(["notes"])),
        ]}]);
        let found = relations(list(graphs), &there);
        let names: Vec<&str> = found.iter().map(|r| r.name(&there)).collect();
        assert_eq!(names, ["notes_edges"]);
        assert_eq!(
            links(found, &[1], &there, 50).unwrap(),
            [json!({
                "relation": "notes_edges", "from_groups": ["notes"], "to_groups": [], "count": 1,
            })]
        );
    }

    /// `n` different names of 256 bytes, each byte as costly as it can be: a quote
    /// is four bytes as MCP sends it, and no name holds a control character.
    fn worst_names(n: usize) -> Vec<String> {
        (0..n)
            .map(|n| format!("{n:05}{}", "\"".repeat(251)))
            .collect()
    }

    /// `n` relations, each from `from` to `to` groups of the list.
    fn worst(n: usize, from: u32, to: u32) -> (Vec<Relation>, Vec<CollectionInfo>) {
        let mut names = worst_names(from.max(to) as usize);
        let groups = names.len();
        names.extend((0..n).map(|n| format!("{n:03}{}_edges", "\"".repeat(247))));
        let relations = (0..n)
            .map(|n| Relation {
                collection: groups + n,
                from: (0..from).collect(),
                to: (0..to).collect(),
            })
            .collect();
        (relations, there(&names))
    }

    #[test]
    fn a_page_of_relations_over_the_limit_is_refused() {
        // One relation with 40 of these names is about 42 KiB.
        let shown = |limit| {
            let (relations, there) = worst(200, 20, 20);
            links(relations, &[1; 200], &there, limit)
        };
        let page = shown(5).unwrap();
        assert_eq!(page.len(), 5);
        assert!(page.iter().all(|link| link.get("groups_cut").is_none()));
        assert!(sent(&json!(page)) <= LINKS_BYTES);
        for limit in [7, 200] {
            let error = shown(limit).unwrap_err();
            assert_eq!(
                error.to_string(),
                "invalid parameter 'link_limit': the relations of this page name more \
                 collections than one reply holds. A smaller link_limit fits"
            );
        }
    }

    #[test]
    fn a_relation_over_the_limit_by_itself_is_cut_and_says_so() {
        for (from, to) in [(400, 400), (3, 400), (400, 0)] {
            let (relations, there) = worst(1, from, to);
            let page = links(relations, &[9], &there, 50).unwrap();
            let link = &page[0];
            assert_eq!(link["groups_cut"], true);
            assert_eq!(link["count"], 9);
            let bytes = sent(&json!(page));
            assert!(bytes <= LINKS_BYTES, "{bytes} bytes");
            // No room for one more name.
            assert!(bytes > LINKS_BYTES - 2 * 1_024, "{bytes} bytes");
            let listed = |field: &str| link[field].as_array().unwrap().len();
            let (from_groups, to_groups) = (listed("from_groups"), listed("to_groups"));
            match (from, to) {
                (400, 400) => assert!(from_groups - to_groups <= 1 && to_groups > 100),
                (3, _) => assert!(from_groups == 3 && to_groups > 200),
                _ => assert!(from_groups > 200 && to_groups == 0),
            }
        }
        // Beside another one it does not fit, and by itself it does.
        for (limit, fits) in [(1, true), (2, false)] {
            let (relations, there) = worst(2, 400, 400);
            assert_eq!(links(relations, &[1, 1], &there, limit).is_ok(), fits);
        }
    }

    #[test]
    fn a_list_of_another_shape_is_an_error() {
        for body in [
            json!({}),
            json!({"graphs": [{"name": "a"}]}),
            json!({"graphs": [{"edgeDefinitions": [{"collection": 1, "from": [], "to": []}]}]}),
        ] {
            assert!(serde_json::from_value::<GraphList>(body).is_err());
        }
    }
}

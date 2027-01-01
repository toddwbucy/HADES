//! The wire types of the map's calls (g13 steps 1 and 2).
//!
//! Every type refuses a field it does not list. A map row says where something
//! is and what it looks like from outside, and a field for anything else, such
//! as file content, must fail rather than be dropped or stored.
//!
//! An optional value of a [`Node`] is left out when there is none, never
//! written as `null`, so that what is read is what is written.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::choice::{Choice, Rule};
use super::files::UserFiles;

/// What the mapper saw of one folder or file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Node {
    Folder {
        dev: String,
        ino: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        btime: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        closed: Option<String>,
        repo: bool,
    },
    File {
        dev: String,
        ino: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        btime: Option<String>,
        size: u64,
        mtime: String,
        link: bool,
    },
}

/// Why the user's own settings take something off the map (g13 step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Withheld {
    /// It is private: nothing of it may be known here, not even its name.
    Private,
    /// It is in a closed folder, of which only the name may be known.
    Closed,
}

/// One change to the map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    Add {
        key: String,
        parent: String,
        name: String,
        node: Node,
    },
    Move {
        key: String,
        parent: String,
        name: String,
    },
    Change {
        key: String,
        node: Node,
    },
    Gone {
        key: String,
        /// Left out when the thing is only not there any more. With it, what the
        /// database holds of it goes: the row, and for a file its reading. That is
        /// also so for a thing that is gone already (g13 step 3).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<Withheld>,
    },
    /// `parent` and `name` are for a row that comes back at another place, and
    /// both or neither are there. Without them it returns to its last place.
    Back {
        key: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        node: Node,
    },
}

/// The arguments of one `home_apply` call.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplyParams {
    pub revision: u64,
    pub ops: Vec<serde_json::Value>,
    /// Set by the service from the transport, never read from a request (g13).
    #[serde(skip)]
    pub caller: Option<String>,
    /// The caller's folder of kept copies, set like `caller` (g13 step 2). With
    /// it, the copies of the files that the batch takes off the map go too.
    #[serde(skip)]
    pub files: Option<UserFiles>,
}

/// Why a `home_put` call that is no [`PutParams`] is refused (g13 step 2).
///
/// Whoever parses such a call answers with this text and not with serde's, which
/// repeats what was sent, and that can be the content of a file.
pub const PUT_SHAPE: &str = "a put holds key, sha256 and mtime as text and size as a whole \
                             number, and it may hold offset as a whole number and data as \
                             text. This one lacks a field, holds a value of another type or \
                             holds a field that is not listed";

/// The arguments of one `home_put` call (g13 step 2).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PutParams {
    /// The key of the file's row. The only name a client can give a file.
    pub key: String,
    /// The hash of the whole file, 64 lowercase hex characters.
    pub sha256: String,
    /// The size of the whole file, as the map holds it.
    pub size: u64,
    /// The time the map holds.
    pub mtime: String,
    /// Where `data` starts in the file, 0 when it is left out.
    pub offset: Option<u64>,
    /// One part of the file in base64 with padding. Without it the call asks
    /// whether the copy is held.
    pub data: Option<String>,
    /// The caller's folder of kept copies, set by the service from the
    /// transport, never read from a request.
    #[serde(skip)]
    pub files: Option<UserFiles>,
}

/// By hand: a derived one would print the content of the file.
impl fmt::Debug for PutParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data.as_ref().map(|data| data.len());
        f.debug_struct("PutParams")
            .field("key", &self.key)
            .field("sha256", &self.sha256)
            .field("size", &self.size)
            .field("mtime", &self.mtime)
            .field("offset", &self.offset)
            .field("data_characters", &data)
            .finish_non_exhaustive()
    }
}

/// The most files that one read may name.
pub const MAX_NAMED_FILES: usize = 20;

/// The arguments of one `home_ingest` call (g13 step 3).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestParams {
    /// Count, and start and change nothing.
    #[serde(default)]
    pub dry_run: bool,
    /// A time. A reading that was made before it is made again.
    pub older_than: Option<String>,
    /// 1 to [`MAX_NAMED_FILES`] row keys of `home_files`: read these and no other.
    pub files: Option<Vec<String>>,
    /// The caller's folder of kept copies, set by the service from the transport,
    /// never read from a request. It has a name of its own, because `files` is taken.
    #[serde(skip)]
    pub user_files: Option<UserFiles>,
}

/// The arguments of one `home_forget` call (g13 step 3).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForgetParams {
    /// Say what would go, and change nothing.
    #[serde(default)]
    pub dry_run: bool,
    /// Also the readings that authored links end at. The links stay.
    #[serde(default)]
    pub with_links: bool,
    /// Only the files that are gone from the map, and not those that are only not
    /// chosen.
    #[serde(default)]
    pub gone_only: bool,
    /// The `next` of the call before.
    pub cursor: Option<String>,
    /// 1 to [`MAX_BATCH_OPS`](super::MAX_BATCH_OPS) row keys of `home_files`: take
    /// no other. It widens nothing: a named file goes only when it is gone or not
    /// chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<Vec<String>>,
    /// The caller's folder of kept copies, set by the service from the transport,
    /// never read from a request. It has a name of its own, because `files` is taken.
    #[serde(skip)]
    pub user_files: Option<UserFiles>,
}

/// The arguments of one `home_list` call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListParams {
    /// A folder's key.
    pub folder: Option<String>,
    /// A path below the home folder, `""` for the home folder itself.
    pub path: Option<String>,
    /// With a folder: everything below it, not only what is in it.
    pub below: Option<bool>,
    /// `folder` or `file`.
    pub kind: Option<String>,
    /// Part of a name, letter case ignored.
    pub name: Option<String>,
    pub ext: Option<String>,
    pub state: Option<String>,
    /// `first_seen`, `mtime` or `gone_at`.
    pub date_field: Option<String>,
    /// A time or the start of one, included.
    pub from: Option<String>,
    /// A time or the start of one, not included.
    pub to: Option<String>,
    /// `false` leaves `path` out of every row.
    pub paths: Option<bool>,
    /// `true`: only the present files that a choice covers, each with what an
    /// upload of it would do (g13 step 2).
    pub chosen: Option<bool>,
    pub limit: Option<u32>,
    pub cursor: Option<String>,
    /// The largest file that the endpoint keeps for this client, for the reply. Set
    /// by the service from the transport, never read from a request.
    #[serde(skip)]
    pub max_file: Option<u64>,
}

/// The arguments of one `home_choose` call (g13 step 2). With neither list it
/// changes nothing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChooseParams {
    #[serde(default)]
    pub set: Vec<Choice>,
    #[serde(default)]
    pub remove: Vec<Unchoose>,
    /// Set by the service from the transport, never read from a request.
    #[serde(skip)]
    pub caller: Option<String>,
}

/// A choice to remove (g13 step 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Unchoose {
    pub node: String,
    /// With no rule, both choices of the node.
    pub rule: Option<Rule>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::home::rules::{valid_key, valid_time};
    use serde_json::{Value, json};

    const APPLY_CALL: &str = include_str!("../../testdata/home/apply_call.json");

    #[test]
    fn the_call_fixture_parses_as_ops() {
        let call: Value = serde_json::from_str(APPLY_CALL).unwrap();
        let ops = call["ops"].as_array().unwrap();

        let mut kinds = Vec::new();
        for raw in ops {
            let op: Op = serde_json::from_value(raw.clone()).unwrap();
            // The fixture is the wire contract: what is read is what is
            // written, so an absent value stays absent and never turns null.
            assert_eq!(&serde_json::to_value(&op).unwrap(), raw);
            kinds.push(match op {
                Op::Add { .. } => "add",
                Op::Move { .. } => "move",
                Op::Change { .. } => "change",
                Op::Gone { .. } => "gone",
                Op::Back { .. } => "back",
            });
        }
        kinds.sort_unstable();
        assert_eq!(kinds, ["add", "back", "back", "change", "gone", "move"]);

        let add = ops.iter().find(|op| op["op"] == "add").unwrap();
        let mut extra = add.clone();
        extra["content"] = json!("x");
        assert!(serde_json::from_value::<Op>(extra).is_err());

        // A node holds nothing but what is listed, either: no file text can
        // ride along one level down.
        let mut extra_in_node = add.clone();
        extra_in_node["node"]["content"] = json!("x");
        assert!(serde_json::from_value::<Op>(extra_in_node).is_err());

        let mut unknown = add.clone();
        unknown["op"] = json!("erase");
        assert!(serde_json::from_value::<Op>(unknown).is_err());
    }

    #[test]
    fn apply_params_refuse_a_caller_on_the_wire() {
        let wire = r#"{"revision":0,"ops":[],"caller":"x"}"#;
        assert!(serde_json::from_str::<ApplyParams>(wire).is_err());
    }

    const CHOOSE_CALL: &str = include_str!("../../testdata/home/choose_call.json");
    const CHOOSE_REPLY: &str = include_str!("../../testdata/home/choose_reply.json");

    #[test]
    fn the_choose_fixture_parses() {
        let params: ChooseParams = serde_json::from_str(CHOOSE_CALL).unwrap();
        assert_eq!(params.caller, None);
        let [folder, file] = params.set.as_slice() else {
            panic!("two choices set")
        };
        assert_eq!(folder.rule, Rule::Include);
        assert_eq!(folder.patterns.len(), 2);
        // Left out on the wire: patterns are optional.
        assert_eq!(file.rule, Rule::Exclude);
        assert!(file.patterns.is_empty());
        let [removed] = params.remove.as_slice() else {
            panic!("one choice removed")
        };
        assert_eq!(removed.rule, None);
        for node in [&folder.node, &file.node, &removed.node] {
            assert!(valid_key(node), "{node}");
        }

        let call: Value = serde_json::from_str(CHOOSE_CALL).unwrap();
        for list in ["set", "remove"] {
            let mut extra = call.clone();
            extra[list][0]["path"] = json!("x");
            assert!(serde_json::from_value::<ChooseParams>(extra).is_err());
        }

        // The reply has no type: it is read row by row. These are the fields
        // and the order the writer of the reply is held to.
        let reply: Value = serde_json::from_str(CHOOSE_REPLY).unwrap();
        assert_eq!(reply["more"], json!(false));
        let mut order = Vec::new();
        for row in reply["choices"].as_array().unwrap() {
            let mut fields: Vec<&String> = row.as_object().unwrap().keys().collect();
            fields.sort();
            assert_eq!(
                fields,
                [
                    "kind", "node", "path", "patterns", "present", "rule", "set_at"
                ]
            );
            let choice: Choice = serde_json::from_value(json!({
                "node": row["node"], "rule": row["rule"], "patterns": row["patterns"],
            }))
            .unwrap();
            assert!(valid_key(&choice.node));
            assert!(valid_time(row["set_at"].as_str().unwrap()));
            order.push(format!("{}-{}", choice.node, row["rule"].as_str().unwrap()));
        }
        assert_eq!(order.len(), 2);
        assert!(order.is_sorted(), "{order:?}");
    }

    #[test]
    fn choose_params_refuse_a_caller_on_the_wire() {
        assert!(serde_json::from_str::<ChooseParams>("{}").is_ok());
        let wire = r#"{"set":[],"remove":[],"caller":"x"}"#;
        assert!(serde_json::from_str::<ChooseParams>(wire).is_err());
    }
}

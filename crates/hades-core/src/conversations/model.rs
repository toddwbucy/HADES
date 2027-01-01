//! The wire types of the two operations on conversations (g16), and their limits.
//!
//! Every type refuses a field that it does not list. The text of a conversation is in
//! these types, so no `Debug` form and no refusal repeats a value.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{MAX_LABEL_BYTES, MAX_NAMED_PARTS, MAX_PART_BYTES, MAX_PART_LINKS};
use crate::canonical_json;
use crate::dispatch::HandlerError;
use crate::home::rules::{valid_key, valid_time};

/// Why a call that does not parse as a [`PutParams`] is refused.
///
/// Whoever parses such a call answers with this text and not with serde's, which
/// repeats what was sent, and that can be the text of a conversation.
pub const PUT_SHAPE: &str = "a conversation put holds conversation, part and sha256 as text, and \
                             it may hold body as an object with the fields of a part. This one \
                             lacks a field, holds a value of another type or holds a field that \
                             is not listed";

/// The arguments of one `conversation_put`.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PutParams {
    /// The key of the conversation: 32 lowercase hexadecimal characters.
    pub conversation: String,
    /// `t0001` and on for the talk, `h0001` and on for reports of helper agents.
    pub part: String,
    /// The SHA-256 of `body` as JSON with sorted keys and no spaces.
    pub sha256: String,
    /// Without it, the call asks whether a part with this hash is held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<PartBody>,
}

/// By hand, as the one of [`PartBody`].
impl fmt::Debug for PutParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PutParams")
            .field("conversation", &self.conversation.len())
            .field("part", &self.part.len())
            .field("sha256", &self.sha256.len())
            .field("body", &self.body)
            .finish()
    }
}

/// Who speaks in a part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Speaker {
    /// The person and the agent they talk with.
    Talk,
    /// One report of a helper agent.
    Helper,
}

/// One part of a conversation. It holds no path.
#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PartBody {
    #[schemars(description = "The title that the conversation had at this part")]
    pub title: String,
    #[schemars(
        description = "The name of the folder that the session was started in, never a path"
    )]
    pub project: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(description = "The git branch at the start of the part")]
    pub branch: Option<String>,
    #[schemars(description = "Time of the first message, as `2026-12-24T10:11:12.123456789Z`")]
    pub started_at: String,
    #[schemars(description = "Time of the last message, in the same shape")]
    pub ended_at: String,
    #[schemars(
        description = "`talk` for the person and the agent, `helper` for one report of a helper agent"
    )]
    pub speaker: Speaker,
    #[schemars(description = "The text of the part")]
    pub text: String,
    #[schemars(description = "Files of the home map that the part changed or read")]
    pub files: Vec<FileLink>,
    #[schemars(description = "Pull requests that the part names")]
    pub pulls: Vec<PullLink>,
}

/// Sizes only: a derived one would print the conversation.
impl fmt::Debug for PartBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PartBody")
            .field("title_bytes", &self.title.len())
            .field("text_bytes", &self.text.len())
            .field("files", &self.files.len())
            .field("pulls", &self.pulls.len())
            .finish_non_exhaustive()
    }
}

/// What a part did with a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum How {
    Changed,
    Read,
}

/// A link from a part to a file of the map.
#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FileLink {
    #[schemars(description = "Row key of the file in the home map")]
    pub key: String,
    #[schemars(description = "`changed` or `read`")]
    pub how: How,
    #[schemars(description = "How often")]
    pub count: u32,
    #[schemars(description = "When last")]
    pub last_at: String,
}

/// A link from a part to a pull request.
#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PullLink {
    #[schemars(description = "The repository, as `owner/name`")]
    pub repository: String,
    #[schemars(description = "The number of the pull request")]
    pub number: u64,
}

/// The arguments of one `conversation_forget`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForgetParams {
    /// The key of the conversation.
    pub conversation: String,
    /// Only these parts. Without it, the whole conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<Vec<String>>,
    /// Say what would go, and change nothing.
    #[serde(default)]
    pub dry_run: bool,
    /// What becomes of the mark of a forgotten conversation. Without it the marks stay
    /// as they are, which is right for a removal that the settings ask for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mark: Option<ForgetMark>,
}

/// The mark of a forgotten conversation: a row that holds its key and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ForgetMark {
    /// The person forgets the conversation. `conversation.put` refuses it from then on.
    Keep,
    /// The person asks for it again. The mark goes, and no part does.
    Lift,
}

/// Whether `part` is `t` or `h` and 4 to 6 digits.
pub fn valid_part(part: &str) -> bool {
    part.strip_prefix(['t', 'h']).is_some_and(|number| {
        (4..=6).contains(&number.len()) && number.bytes().all(|b| b.is_ascii_digit())
    })
}

pub(super) fn invalid(name: &str, reason: impl Into<String>) -> HandlerError {
    HandlerError::InvalidParameter {
        name: name.into(),
        reason: reason.into(),
    }
}

fn check_names(conversation: &str, parts: &[String]) -> Result<(), HandlerError> {
    if !valid_key(conversation) {
        return Err(invalid(
            "conversation",
            "the key of a conversation is 32 lowercase hexadecimal characters",
        ));
    }
    if !parts.iter().all(|part| valid_part(part)) {
        return Err(invalid(
            "part",
            "the name of a part is t or h and 4 to 6 digits, as t0001",
        ));
    }
    Ok(())
}

/// The shape of a forget. It comes before any query.
pub(super) fn check_forget(params: &ForgetParams) -> Result<(), HandlerError> {
    let parts = params.parts.as_deref().unwrap_or_default();
    check_names(&params.conversation, parts)?;
    if params.mark.is_some() && params.parts.is_some() {
        return Err(invalid(
            "mark",
            "a mark is of a whole conversation, with no parts",
        ));
    }
    // An empty list is no list by mistake, and must not take the whole conversation.
    if params.parts.is_some() && !(1..=MAX_NAMED_PARTS).contains(&parts.len()) {
        return Err(invalid(
            "parts",
            format!(
                "parts names 1 to {MAX_NAMED_PARTS} parts, and this call names {}",
                parts.len()
            ),
        ));
    }
    Ok(())
}

/// The hash that belongs to a body: over its JSON with sorted keys and no spaces, which
/// holds no `branch` when there is none.
pub fn hash_of(body: &PartBody) -> String {
    hex(&Sha256::digest(canonical(body)))
}

fn canonical(body: &PartBody) -> Vec<u8> {
    canonical_json::to_vec(&serde_json::to_value(body).unwrap_or(Value::Null))
}

/// The shape and the size of a put. It comes before any query, and a refusal names the
/// field and repeats no value.
pub(super) fn check(params: &PutParams) -> Result<(), HandlerError> {
    check_names(&params.conversation, std::slice::from_ref(&params.part))?;
    if params.sha256.len() != 64
        || !(params.sha256.bytes()).all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(invalid(
            "sha256",
            "a hash is 64 lowercase hexadecimal characters",
        ));
    }
    let Some(body) = &params.body else {
        return Ok(());
    };
    let branch = body.branch.iter().map(|branch| ("branch", branch));
    let labels = [("title", &body.title), ("project", &body.project)];
    let repositories = body.pulls.iter().map(|pull| ("pulls", &pull.repository));
    for (name, text) in labels.into_iter().chain(branch).chain(repositories) {
        if text.is_empty() || text.len() > MAX_LABEL_BYTES {
            return Err(invalid(
                name,
                format!("a name here is 1 to {MAX_LABEL_BYTES} bytes long"),
            ));
        }
    }
    if body.project.contains('/') {
        return Err(invalid("project", "a project is a name and no path"));
    }
    let last = body.files.iter().map(|file| ("files", &file.last_at));
    let times = [
        ("started_at", &body.started_at),
        ("ended_at", &body.ended_at),
    ];
    for (name, time) in times.into_iter().chain(last) {
        if !valid_time(time) {
            return Err(invalid(
                name,
                "a time has the shape 2026-12-24T10:11:12.123456789Z",
            ));
        }
    }
    if body.started_at > body.ended_at {
        return Err(invalid("ended_at", "a part ends before it starts"));
    }
    if body.text.trim().is_empty() {
        return Err(invalid("text", "a part has a text"));
    }
    if body.files.len() + body.pulls.len() > MAX_PART_LINKS {
        return Err(invalid(
            "files",
            format!("a part has at most {MAX_PART_LINKS} links"),
        ));
    }
    if !body.files.iter().all(|file| valid_key(&file.key)) {
        return Err(invalid(
            "files",
            "the key of a file is 32 lowercase hexadecimal characters",
        ));
    }
    let files: BTreeSet<&str> = body.files.iter().map(|file| file.key.as_str()).collect();
    let pulls: BTreeSet<(&str, u64)> = body
        .pulls
        .iter()
        .map(|pull| (pull.repository.as_str(), pull.number))
        .collect();
    if files.len() < body.files.len() || pulls.len() < body.pulls.len() {
        return Err(invalid("files", "a part links to the same thing once"));
    }
    let bytes = canonical(body);
    if bytes.len() > MAX_PART_BYTES {
        return Err(invalid(
            "body",
            format!(
                "a part is at most {MAX_PART_BYTES} bytes of JSON, and this one has {}",
                bytes.len()
            ),
        ));
    }
    if hex(&Sha256::digest(&bytes)) != params.sha256 {
        return Err(invalid(
            "sha256",
            "it is not the hash of the body as JSON with sorted keys",
        ));
    }
    Ok(())
}

pub(super) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const PUT_CALL: &str = include_str!("../../testdata/conversations/put_call.json");
    const PUT_REPLY: &str = include_str!("../../testdata/conversations/put_reply.json");
    const FORGET_CALL: &str = include_str!("../../testdata/conversations/forget_call.json");
    const FORGET_REPLY: &str = include_str!("../../testdata/conversations/forget_reply.json");
    const KEEP_CALL: &str = include_str!("../../testdata/conversations/forget_keep_call.json");
    const LIFT_CALL: &str = include_str!("../../testdata/conversations/forget_lift_call.json");

    fn call() -> Value {
        serde_json::from_str(PUT_CALL).unwrap()
    }

    /// The call with this change, under the hash that belongs to it.
    fn changed(change: impl FnOnce(&mut Value)) -> PutParams {
        let mut call = call();
        change(&mut call["body"]);
        let mut params: PutParams = serde_json::from_value(call).unwrap();
        params.sha256 = hex(&Sha256::digest(canonical(params.body.as_ref().unwrap())));
        params
    }

    #[test]
    fn a_put_with_an_unknown_field_is_refused() {
        for at in ["", "/body", "/body/files/0", "/body/pulls/0"] {
            let mut call = call();
            call.pointer_mut(at).unwrap()["path"] = json!("x");
            assert!(serde_json::from_value::<PutParams>(call).is_err(), "{at}");
        }
        let forget = json!({"conversation": "x", "dryrun": true});
        assert!(serde_json::from_value::<ForgetParams>(forget).is_err());
    }

    #[test]
    fn a_part_key_has_one_shape() {
        for good in ["t0001", "h123456", "t99999"] {
            assert!(valid_part(good), "{good}");
        }
        for bad in [
            "t1", "x0001", "t0001/", "", "t", "0001", "t1234567", "tt001",
        ] {
            assert!(!valid_part(bad), "{bad}");
        }
    }

    #[test]
    fn the_debug_form_of_a_put_holds_no_text() {
        let mut call = call();
        for field in ["title", "project", "branch", "text"] {
            call["body"][field] = json!("planted");
        }
        call["conversation"] = json!("planted");
        let params: PutParams = serde_json::from_value(call).unwrap();
        let shown = format!("{params:?}");
        assert!(!shown.contains("planted"), "{shown}");
        assert!(shown.contains("text_bytes: 7"), "{shown}");
    }

    #[test]
    fn the_fixtures_parse_as_the_calls() {
        let params: PutParams = serde_json::from_value(call()).unwrap();
        assert_eq!(serde_json::to_value(&params).unwrap(), call());
        check(&params).unwrap();
        let forget: Value = serde_json::from_str(FORGET_CALL).unwrap();
        let params: ForgetParams = serde_json::from_value(forget.clone()).unwrap();
        assert_eq!(serde_json::to_value(&params).unwrap(), forget);
        check_forget(&params).unwrap();
        for (text, mark) in [(KEEP_CALL, ForgetMark::Keep), (LIFT_CALL, ForgetMark::Lift)] {
            let call: Value = serde_json::from_str(text).unwrap();
            let params: ForgetParams = serde_json::from_value(call.clone()).unwrap();
            assert_eq!(serde_json::to_value(&params).unwrap(), call);
            assert_eq!(params.mark, Some(mark));
            check_forget(&params).unwrap();
        }
        let fields = |text: &str| {
            let reply: Value = serde_json::from_str(text).unwrap();
            let mut fields: Vec<String> = reply.as_object().unwrap().keys().cloned().collect();
            fields.sort();
            fields
        };
        assert_eq!(
            fields(PUT_REPLY),
            ["chunks", "held", "links", "not_on_map", "stored"]
        );
        assert_eq!(
            fields(FORGET_REPLY),
            [
                "conversation",
                "forgotten",
                "keys",
                "links",
                "parts",
                "removed"
            ]
        );
        // The call is no dry run and names two parts, so this reply removed them.
        let reply: Value = serde_json::from_str(FORGET_REPLY).unwrap();
        assert_eq!(reply["removed"], true);
    }

    #[test]
    fn each_bound_names_its_field_and_repeats_no_value() {
        let long = "planted ".repeat(200);
        let file = call()["body"]["files"][0].clone();
        let at = |field: &'static str, value: Value| {
            (field, changed(|body| body[field] = value.clone()))
        };
        let mut cases = vec![
            at("title", json!(long)),
            at("project", json!("")),
            at("project", json!("planted/path")),
            at("branch", json!(long)),
            at("started_at", json!("planted")),
            at("ended_at", json!("2020-01-01T00:00:00.000000000Z")),
            at("text", json!(" \n")),
            at("files", json!(vec![file; 2])),
            (
                "pulls",
                changed(|body| body["pulls"][0]["repository"] = json!(long)),
            ),
            (
                "files",
                changed(|body| body["files"][0]["key"] = json!("planted")),
            ),
            (
                "files",
                changed(|body| body["files"][0]["last_at"] = json!("planted")),
            ),
            // Four bytes of text, and six times that as JSON.
            (
                "body",
                changed(|body| body["text"] = json!("\u{1}".repeat(MAX_PART_BYTES / 6))),
            ),
        ];
        let many = (0..=MAX_PART_LINKS as u64)
            .map(|number| json!({"repository": "planted", "number": number}))
            .collect::<Vec<_>>();
        cases.push(("files", changed(|body| body["pulls"] = json!(many))));
        let mut wrong = changed(|_| {});
        wrong.sha256 = "0".repeat(64);
        cases.push(("sha256", wrong.clone()));
        wrong.part = "planted".into();
        cases.push(("part", wrong.clone()));
        wrong.conversation = "planted".into();
        cases.push(("conversation", wrong));
        for (field, params) in cases {
            let error = check(&params).unwrap_err().to_string();
            assert!(error.contains(&format!("'{field}'")), "{field}: {error}");
            assert!(!error.contains("planted"), "{error}");
        }
    }

    #[test]
    fn an_empty_list_of_parts_is_not_the_whole_conversation() {
        let mut params: ForgetParams = serde_json::from_str(FORGET_CALL).unwrap();
        params.parts = Some(Vec::new());
        assert!(check_forget(&params).is_err());
        params.parts = Some(vec!["t0001".into(); MAX_NAMED_PARTS + 1]);
        assert!(check_forget(&params).is_err());
        params.parts = None;
        assert!(check_forget(&params).is_ok());
    }

    #[test]
    fn both_operations_are_provisioning_and_other() {
        use crate::dispatch::{AccessTier, DaemonCommand, WriteScope};
        for (name, call) in [
            ("conversation.put", PUT_CALL),
            ("conversation.forget", FORGET_CALL),
        ] {
            let params: Value = serde_json::from_str(call).unwrap();
            let command = json!({"command": name, "params": params});
            let command: DaemonCommand = serde_json::from_value(command).unwrap();
            assert_eq!(command.wire_name(), name);
            assert_eq!(command.access_tier(), AccessTier::Provisioning);
            assert_eq!(command.write_scope(), WriteScope::Other);
        }
    }
}

//! The one place a string becomes a segment of an ArangoDB request path (s37).
//!
//! Callers name collections and documents, and those names are formatted into
//! `/_db/{database}/_api/{path}`. HTTP leaves `..`, `/`, `?` and `#` with
//! meanings of their own, so an unchecked name could address something other
//! than the document it claims to name. Each function here refuses the few
//! characters no encoding makes safe and percent-encodes the rest.
//!
//! The segments `.` and `..` are refused for keys too, although ArangoDB's key
//! rules admit them: percent-encoding does not neutralise them, `db::keys`
//! never produces them, and the allowlist proxies already refuse `%2E%2E`.

use super::error::ArangoError;

/// Characters of a refused value shown back to the caller.
const SHOWN_CHARS: usize = 64;

/// Why a value cannot be any path segment, or `None`.
fn never_a_segment(value: &str) -> Option<&'static str> {
    match value {
        "" => return Some("it is empty"),
        "." | ".." => return Some("it is a relative path segment"),
        _ => {}
    }
    value.chars().find_map(|c| match c {
        '/' => Some("it holds '/'"),
        c if c.is_ascii_control() => Some("it holds a control character"),
        _ => None,
    })
}

/// Why a value that could be a segment is still not a document key, or `None`.
fn never_a_key(value: &str) -> Option<&'static str> {
    value.chars().find_map(|c| match c {
        '\\' => Some("it holds a backslash"),
        '?' => Some("it holds '?'"),
        '#' => Some("it holds '#'"),
        ' ' => Some("it holds a space"),
        _ => None,
    })
}

/// A refused value as it is shown back: escaped, and cut to [`SHOWN_CHARS`].
pub(crate) fn shown(value: &str) -> String {
    let mut shown: String = value
        .chars()
        .take(SHOWN_CHARS)
        .flat_map(char::escape_debug)
        .collect();
    if value.chars().nth(SHOWN_CHARS).is_some() {
        shown.push('\u{2026}');
    }
    shown
}

fn refuse(what: &'static str, value: &str, reason: &'static str) -> ArangoError {
    ArangoError::InvalidSegment {
        what,
        shown: shown(value).into(),
        reason,
    }
}

/// Everything outside RFC 3986's unreserved set becomes `%XX`.
fn encode(value: &str) -> String {
    urlencoding::encode(value).into_owned()
}

/// A collection, database or graph name, or the second half of an index id.
///
/// ArangoDB's extended names may hold spaces, `?`, `#`, a backslash and
/// non-ASCII letters, so those are encoded and never refused. `what` names the
/// segment in the refusal.
pub fn name_segment(what: &'static str, name: &str) -> Result<String, ArangoError> {
    match never_a_segment(name) {
        Some(reason) => Err(refuse(what, name, reason)),
        None => Ok(encode(name)),
    }
}

/// [`name_segment`] for a collection name.
pub fn collection_segment(name: &str) -> Result<String, ArangoError> {
    name_segment("collection name", name)
}

/// A document key. Stricter than a name, because ArangoDB's key alphabet holds
/// none of the characters refused here.
pub fn key_segment(key: &str) -> Result<String, ArangoError> {
    match never_a_segment(key).or_else(|| never_a_key(key)) {
        Some(reason) => Err(refuse("document key", key, reason)),
        None => Ok(encode(key)),
    }
}

/// `document/{collection}/{key}`, both halves checked.
pub fn document_path(collection: &str, key: &str) -> Result<String, ArangoError> {
    Ok(format!(
        "document/{}/{}",
        collection_segment(collection)?,
        key_segment(key)?
    ))
}

/// [`document_path`] for a full `collection/key` id held in one string.
pub fn document_id_path(id: &str) -> Result<String, ArangoError> {
    let (collection, key) = id
        .split_once('/')
        .ok_or_else(|| refuse("document id", id, "it holds no '/'"))?;
    document_path(collection, key)
}

/// `index/{collection}/{number}` for a full index id held in one string.
pub fn index_id_path(id: &str) -> Result<String, ArangoError> {
    let (collection, number) = id
        .split_once('/')
        .ok_or_else(|| refuse("index id", id, "it holds no '/'"))?;
    Ok(format!(
        "index/{}/{}",
        collection_segment(collection)?,
        name_segment("index id", number)?
    ))
}

/// Fixtures for proving a refusal happened before anything was sent.
#[cfg(test)]
pub(crate) mod harness {
    use crate::config::HadesConfig;
    use crate::db::{ArangoError, ArangoPool};

    /// A pool pinned to two sockets that do not exist. A request that is sent
    /// fails as `EndpointUnavailable`, so it cannot pass for a refusal.
    pub(crate) fn unreachable_config(dir: &tempfile::TempDir) -> HadesConfig {
        let mut config = HadesConfig::with_database("fixture");
        config.database.sockets.fallback = false;
        for (slot, name) in [
            (&mut config.database.sockets.readonly, "ro.sock"),
            (&mut config.database.sockets.readwrite, "rw.sock"),
        ] {
            *slot = Some(dir.path().join(name).display().to_string());
        }
        config
    }

    pub(crate) fn unreachable_pool() -> (tempfile::TempDir, ArangoPool) {
        let dir = tempfile::tempdir().unwrap();
        let pool = ArangoPool::from_config(&unreachable_config(&dir)).unwrap();
        (dir, pool)
    }

    #[track_caller]
    pub(crate) fn assert_refused<T: std::fmt::Debug>(result: Result<T, ArangoError>) {
        match result {
            Err(ArangoError::InvalidSegment { .. }) => {}
            other => panic!("expected a refusal before sending, got {other:?}"),
        }
    }

    #[track_caller]
    pub(crate) fn assert_sent<T: std::fmt::Debug>(result: Result<T, ArangoError>) {
        match result {
            Err(ArangoError::EndpointUnavailable { .. }) => {}
            other => panic!("expected the request to be sent, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::harness::assert_refused;
    use super::*;

    #[track_caller]
    fn refused_by_both(value: &str) {
        assert_refused(collection_segment(value));
        assert_refused(key_segment(value));
    }

    #[test]
    fn empty_is_refused() {
        refused_by_both("");
    }

    #[test]
    fn a_dot_is_refused() {
        refused_by_both(".");
    }

    #[test]
    fn two_dots_are_refused() {
        refused_by_both("..");
    }

    #[test]
    fn a_slash_is_refused() {
        refused_by_both("a/b");
        refused_by_both("../../_api/version");
    }

    #[test]
    fn a_nul_is_refused() {
        refused_by_both("a\0b");
    }

    #[test]
    fn every_ascii_control_character_is_refused() {
        for byte in (0u8..0x20).chain([0x7f]) {
            refused_by_both(&format!("a{}b", char::from(byte)));
        }
    }

    #[test]
    fn a_backslash_is_refused_in_a_key() {
        assert_refused(key_segment("a\\b"));
    }

    #[test]
    fn a_question_mark_is_refused_in_a_key() {
        assert_refused(key_segment("a?b"));
    }

    #[test]
    fn a_hash_is_refused_in_a_key() {
        assert_refused(key_segment("a#b"));
    }

    #[test]
    fn a_space_is_refused_in_a_key() {
        assert_refused(key_segment("a b"));
    }

    /// Every special character ArangoDB documents as legal in a key passes,
    /// and what reaches the path is only unreserved characters and escapes.
    #[test]
    fn every_documented_key_character_passes() {
        for (key, sent) in [
            ("2501_12345", "2501_12345"),
            ("a-b", "a-b"),
            ("a.b", "a.b"),
            ("...", "..."),
            ("..a", "..a"),
            ("a@b", "a%40b"),
            ("a(b", "a%28b"),
            ("a)b", "a%29b"),
            ("a+b", "a%2Bb"),
            ("a,b", "a%2Cb"),
            ("a=b", "a%3Db"),
            ("a;b", "a%3Bb"),
            ("a$b", "a%24b"),
            ("a!b", "a%21b"),
            ("a*b", "a%2Ab"),
            ("a'b", "a%27b"),
            ("a%b", "a%25b"),
            ("a%2Fb", "a%252Fb"),
            ("%2E%2E", "%252E%252E"),
            ("a:b", "a%3Ab"),
        ] {
            assert_eq!(key_segment(key).unwrap(), sent, "{key}");
        }
    }

    /// Traditional names go out unchanged; extended ones are never refused.
    #[test]
    fn legal_collection_names_pass() {
        for (name, sent) in [
            ("codebase_files", "codebase_files"),
            ("_graphs", "_graphs"),
            ("My-Papers2", "My-Papers2"),
            ("abc? <> 123!", "abc%3F%20%3C%3E%20123%21"),
            ("a#b", "a%23b"),
            ("a\\b", "a%5Cb"),
            ("a%b", "a%25b"),
            ("@abc123", "%40abc123"),
            ("M\u{fc}nchen", "M%C3%BCnchen"),
        ] {
            assert_eq!(collection_segment(name).unwrap(), sent, "{name}");
        }
    }

    #[test]
    fn a_document_id_is_split_and_both_halves_are_checked() {
        assert_eq!(
            document_id_path("notes/a:b").unwrap(),
            "document/notes/a%3Ab"
        );
        for id in [
            "",
            "notes",
            "/a",
            "notes/",
            "notes/a/b",
            "../a",
            "notes/..",
            "notes/a?b",
        ] {
            assert_refused(document_id_path(id));
        }
    }

    #[test]
    fn an_index_id_is_split_and_both_halves_are_checked() {
        assert_eq!(index_id_path("notes/123").unwrap(), "index/notes/123");
        for id in ["", "123", "/1", "notes/", "notes/1/2", "../1", "notes/.."] {
            assert_refused(index_id_path(id));
        }
    }

    /// One plain sentence that names the segment and the reason, with the
    /// value escaped and shortened.
    #[test]
    fn a_refusal_names_the_value_and_the_reason_without_echoing_it_raw() {
        let message = key_segment("a\n\u{1b}[31mb").unwrap_err().to_string();
        assert_eq!(
            message,
            r#"the document key "a\n\u{1b}[31mb" was refused because it holds a control character"#
        );
        let long = key_segment(&format!("{}/", "k".repeat(500)))
            .unwrap_err()
            .to_string();
        assert!(long.len() < 200, "{long}");
        assert!(long.contains("\u{2026}"), "{long}");
        assert!(long.contains("it holds '/'"), "{long}");
    }
}

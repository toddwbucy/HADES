//! The map's rules: keys, names, times, paths and file states (g13 step 1).
//!
//! All pure, so that the writer, the reader and the front end cannot each read
//! a rule their own way.

use std::path::Path;

use chrono::{DateTime, SecondsFormat, Utc};

use super::MAX_NAME_BYTES;
use crate::ingest_routing::{Route, route_for};

/// Whether `key` is a map row's key: 32 characters of `0-9` and `a-f`.
///
/// Such a key holds no `.`, `/` or `v`, so
/// [`normalize_document_key`](crate::db::keys::normalize_document_key) leaves it
/// as it is. [`ROOT_KEY`](super::ROOT_KEY) is deliberately not one.
pub fn valid_key(key: &str) -> bool {
    key.len() == 32 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Why a name is refused, or `None` when it is accepted.
///
/// Only what no file system entry can be called is refused. Anything stricter
/// would leave real files off the map.
pub fn name_refusal(name: &str) -> Option<&'static str> {
    let refused = name.is_empty()
        || name.len() > MAX_NAME_BYTES
        || name == "."
        || name == ".."
        || name.contains(['/', '\0']);
    refused.then_some(
        "a name is 1 to 255 bytes, is not '.' or '..', and holds no slash and no null byte",
    )
}

/// Whether `text` is 1 to 20 ASCII digits.
///
/// Device and inode numbers cross the wire as text, because a `u64` does not
/// survive a JSON reader that holds numbers as doubles.
pub fn valid_number(text: &str) -> bool {
    (1..=20).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_digit())
}

/// The one shape of a time: UTC, nine digits after the point, `Z`.
///
/// One shape means that times sort and compare as text.
fn stamp(time: DateTime<Utc>) -> String {
    time.to_rfc3339_opts(SecondsFormat::Nanos, true)
}

/// Whether `text` is a real time written in the one shape, for example
/// `2026-12-24T10:11:12.123456789Z`.
pub fn valid_time(text: &str) -> bool {
    // Written back out and compared, so another offset or precision that names
    // the same instant is refused.
    DateTime::parse_from_rfc3339(text).is_ok_and(|time| stamp(time.to_utc()) == text)
}

/// The present moment, in the one shape.
pub fn now_stamp() -> String {
    stamp(Utc::now())
}

/// The moment so long ago, in the one shape.
pub fn stamp_before(ago: std::time::Duration) -> String {
    stamp(Utc::now() - ago)
}

/// The stored lookup text of a row: `<parent key>/<name>`.
///
/// A key holds no slash, so the first slash splits it again for any name.
pub fn entry_of(parent: &str, name: &str) -> String {
    format!("{parent}/{name}")
}

/// The path of `name` in the folder at `parent_path`, `""` being the home folder.
///
/// Made when a page is read. No path is stored, so a moved folder rewrites one
/// row and not everything below it.
pub fn child_path(parent_path: &str, name: &str) -> String {
    if parent_path.is_empty() {
        name.to_string()
    } else {
        format!("{parent_path}/{name}")
    }
}

/// The extension of a name in lowercase, without the dot, `""` when it has none.
pub fn ext_of(name: &str) -> String {
    Path::new(name)
        .extension()
        .map(|ext| ext.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

/// Which ingest pipeline would claim a file: `code`, `document` or `unrouted`.
///
/// A link is always `unrouted`: its name says nothing about what it points at.
pub fn route_of(name: &str, link: bool) -> &'static str {
    if link {
        return "unrouted";
    }
    match route_for(Path::new(name)) {
        Route::Code(_) => "code",
        Route::Document => "document",
        Route::Unrouted => "unrouted",
    }
}

/// The [`STATES`](super::STATES) entry for a stored state.
///
/// A state nobody writes is read as `drifted`: the row is kept when its file is
/// gone, and nothing claims that its content is current.
fn known_state(state: &str) -> &'static str {
    super::STATES
        .iter()
        .find(|known| **known == state)
        .copied()
        .unwrap_or("drifted")
}

/// The state of a file after the mapper saw it again.
///
/// Only `current` moves: it becomes `drifted` when size or time changed.
pub fn state_after_change(state: &str, size_or_time_changed: bool) -> &'static str {
    match known_state(state) {
        "current" if size_or_time_changed => "drifted",
        other => other,
    }
}

/// The state of a file that was gone and is back.
///
/// `gone` becomes `drifted`, not `current`: this step cannot check a hash, so it
/// does not claim that the content is what was read.
pub fn state_after_back(state: &str) -> &'static str {
    match known_state(state) {
        "gone" => "drifted",
        other => other,
    }
}

/// Whether the row of a file that is gone stays on the map.
///
/// Only a `mapped` file has had nothing read from it, so only its row can be
/// dropped without losing anything.
pub fn kept_when_gone(state: &str) -> bool {
    state != "mapped"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::keys::normalize_document_key;

    const ACCEPTED: &[&str] = &[
        "my notes.md",
        "R&D.txt",
        "na\u{ef}ve caf\u{e9}.pdf",
        "...",
        "a.b",
        "a_b",
        "2501.12345v2",
        "two\nlines",
    ];

    fn longest_name() -> String {
        "n".repeat(MAX_NAME_BYTES)
    }

    #[test]
    fn a_key_is_32_lowercase_hex() {
        assert!(valid_key("0123456789abcdef0123456789abcdef"));
        assert!(!valid_key("0123456789abcdef0123456789abcde"));
        assert!(!valid_key("0123456789Abcdef0123456789abcdef"));
        assert!(!valid_key("root"));
        assert!(!valid_key("a/b"));
    }

    #[test]
    fn a_map_key_is_never_changed_by_the_document_key_rule() {
        // Every byte value sixteen times over, so every ending occurs,
        // `1` and `f1` among them.
        for byte in 0..=u8::MAX {
            let key = format!("{byte:02x}").repeat(16);
            assert!(valid_key(&key), "{key}");
            assert_eq!(normalize_document_key(&key), key);
        }
    }

    #[test]
    fn names_are_refused_for_four_reasons_only() {
        for name in ACCEPTED {
            assert_eq!(name_refusal(name), None, "{name:?}");
        }
        assert_eq!(name_refusal(&longest_name()), None);

        let too_long = "n".repeat(MAX_NAME_BYTES + 1);
        for name in ["", ".", "..", "a/b", "a\0b", too_long.as_str()] {
            assert_eq!(
                name_refusal(name),
                Some(
                    "a name is 1 to 255 bytes, is not '.' or '..', \
                     and holds no slash and no null byte"
                ),
                "{name:?}"
            );
        }
    }

    #[test]
    fn a_path_is_the_parent_path_and_the_name() {
        assert_eq!(child_path("", "a"), "a");
        assert_eq!(child_path("a", "b c"), "a/b c");
    }

    #[test]
    fn an_entry_is_the_parent_key_a_slash_and_the_name() {
        assert_eq!(entry_of("root", "a b"), "root/a b");
        let longest = longest_name();
        for name in ACCEPTED.iter().copied().chain([longest.as_str()]) {
            let entry = entry_of("0123456789abcdef0123456789abcdef", name);
            assert_eq!(entry.split_once('/').map(|(_, rest)| rest), Some(name));
        }
    }

    #[test]
    fn ext_and_route_come_from_the_name() {
        for (name, ext, route) in [
            ("Notes.MD", "md", "document"),
            ("main.rs", "rs", "code"),
            ("LICENSE", "", "unrouted"),
        ] {
            assert_eq!(ext_of(name), ext, "{name}");
            assert_eq!(route_of(name, false), route, "{name}");
        }
        assert_eq!(route_of("x.pdf", true), "unrouted");
    }

    #[test]
    fn a_time_has_one_shape() {
        assert!(valid_time("2026-12-24T10:11:12.123456789Z"));
        assert!(!valid_time("2026-12-24T10:11:12.123456789+00:00"));
        assert!(!valid_time("2026-12-24T10:11:12.123456Z"));
        assert!(!valid_time("2026-12-24"));
        assert!(valid_time(&now_stamp()));
    }

    #[test]
    fn the_state_rules() {
        // A change of size or time.
        assert_eq!(state_after_change("current", true), "drifted");
        assert_eq!(state_after_change("current", false), "current");
        for state in ["mapped", "drifted", "gone"] {
            assert_eq!(state_after_change(state, true), state);
            assert_eq!(state_after_change(state, false), state);
        }
        // A file that is back.
        assert_eq!(state_after_back("gone"), "drifted");
        for state in ["mapped", "current", "drifted"] {
            assert_eq!(state_after_back(state), state);
        }
        // A file that is gone.
        assert!(!kept_when_gone("mapped"));
        for state in ["current", "drifted", "gone"] {
            assert!(kept_when_gone(state), "{state}");
        }
    }
}

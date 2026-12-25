//! Where marked words are in a stored text (g10 step 3, s53).
//!
//! **"The words match" means:** the bytes `start..end` of the stored
//! `full_text`, in UTF-8, equal the bytes of `exact`. The comparison is `==`
//! on `&str`. Nothing is trimmed, folded, normalized or joined. `\r\n` and
//! `\n` differ. An `e` with a combining accent and an accented `e` of one code
//! point differ. A range that starts or ends inside a character matches
//! nothing.
//!
//! **"Occurs once" means:** the bytes `prefix + exact + suffix` start at
//! exactly one position of the stored text. Positions that overlap count each.
//!
//! Every offset is a byte of UTF-8. The module is pure: the caller reads the
//! stored text, whole or in parts, and passes it in. AQL's own `==` and search
//! functions are not used for this, because they can follow a language's
//! collation.

use serde::Serialize;

/// The most bytes of marked words.
pub const MAX_EXACT_BYTES: usize = 12_000;
/// The most bytes kept on each side of the marked words.
pub const CONTEXT_BYTES: usize = 500;
/// A search for an exact count stops here. The refusal then says "at least".
pub const COUNT_STOP: u32 = 100;

/// The most bytes of a note's label (s53).
const LABEL_BYTES: usize = 80;

/// Looks for one needle in a text that arrives in parts, so that a stored text
/// is never held whole (s53).
pub struct Finder {
    needle: String,
    stop_after: u32,
    count: u32,
    first: Option<u64>,
    /// The last `needle.len() - 1` bytes of everything seen, and up to 3 more
    /// so that it starts at a character. A hit over a join starts in here.
    tail: String,
    /// Bytes of the parts before the one being pushed.
    seen: u64,
}

impl Finder {
    /// `needle` is not empty. `stop_after` is 2 when only "exactly once"
    /// matters.
    ///
    /// # Panics
    ///
    /// If `needle` is empty: it starts everywhere, so no count of it means
    /// anything.
    pub fn new(needle: String, stop_after: u32) -> Self {
        assert!(!needle.is_empty(), "the needle of a search is not empty");
        Self {
            needle,
            stop_after,
            count: 0,
            first: None,
            tail: String::new(),
            seen: 0,
        }
    }

    /// The next part, in order. A part is any length and ends between
    /// characters.
    pub fn push(&mut self, part: &str) {
        if self.done() {
            return;
        }
        let keep = self.needle.len() - 1;

        // The join: only a hit that starts before it and ends after it counts
        // here. The others were counted before, or lie in the part.
        let head = &part[..part.ceil_char_boundary(keep.min(part.len()))];
        let mut joined = std::mem::take(&mut self.tail);
        let before = joined.len();
        joined.push_str(head);
        self.scan(&joined, self.seen - before as u64, before, before);

        // The part itself, where it lies: it is never copied whole.
        self.scan(part, self.seen, part.len(), 0);
        self.seen += part.len() as u64;

        // A part no longer than `head` is all in `joined`, which also holds
        // what came before it. A longer part fills the tail by itself.
        let last = if head.len() == part.len() {
            &joined
        } else {
            part
        };
        let from = last.floor_char_boundary(last.len().saturating_sub(keep));
        self.tail = last[from..].to_owned();
    }

    /// Count the hits in `hay`, which starts at byte `base` of the whole text,
    /// that start before `starts_before` and end after `ends_after`.
    fn scan(&mut self, hay: &str, base: u64, starts_before: usize, ends_after: usize) {
        // A hit starts with the needle's first character, so this far on is
        // the next place a hit can start, overlapping ones too.
        let step = self.needle.chars().next().map_or(1, char::len_utf8);
        let mut from = 0;
        while !self.done() {
            let Some(at) = hay[from..].find(self.needle.as_str()) else {
                break;
            };
            let at = from + at;
            if at >= starts_before {
                break;
            }
            if at + self.needle.len() > ends_after {
                self.count += 1;
                self.first.get_or_insert(base + at as u64);
            }
            from = at + step;
        }
    }

    /// Positions where the needle starts, overlapping ones too, up to
    /// `stop_after`.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// The byte offset of the first one in the whole text.
    pub fn first(&self) -> Option<u64> {
        self.first
    }

    /// The count has reached `stop_after`, so more parts change nothing.
    pub fn done(&self) -> bool {
        self.count >= self.stop_after
    }
}

/// What an old anchor has, on the wire as `anchor.result` (s53).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum Judged {
    InPlace { start: u64, end: u64 },
    FoundElsewhere { start: u64, end: u64 },
    NoLongerMatches,
}

/// The marked words at the stored place, compared byte for byte. `cut` is
/// None where the stored offsets cut no text: past the end, or inside a
/// character.
pub fn in_place(exact: &str, cut: Option<&str>) -> bool {
    cut == Some(exact)
}

/// What a search for `prefix + exact + suffix` says about words not in place.
/// `found` searched with a `stop_after` of at least 2: with 1, a second place
/// would not be seen.
pub fn elsewhere(prefix: &str, exact: &str, found: &Finder) -> Judged {
    match found.first() {
        Some(first) if found.count() == 1 => {
            let start = first + prefix.len() as u64;
            Judged::FoundElsewhere {
                start,
                end: start + exact.len() as u64,
            }
        }
        _ => Judged::NoLongerMatches,
    }
}

/// Whether the file changed since a mark. None when either hash is missing.
pub fn file_changed(marked: Option<&str>, now: Option<&str>) -> Option<bool> {
    Some(marked? != now?)
}

/// The first words of a passage as a note's label: runs of white space become
/// one space, then whole words up to 80 bytes. A longer first word is cut
/// between characters.
pub fn first_words(text: &str) -> String {
    let mut label = String::new();
    for word in text.split_whitespace() {
        if label.is_empty() {
            if word.len() > LABEL_BYTES {
                return word[..word.floor_char_boundary(LABEL_BYTES)].to_owned();
            }
        } else if label.len() + 1 + word.len() > LABEL_BYTES {
            break;
        } else {
            label.push(' ');
        }
        label.push_str(word);
    }
    label
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    const TEXT: &str = "\u{e9}\u{65e5}\u{1f600} the marked words, and more.";

    /// Push `parts` in order and say what was found.
    fn search<'a>(
        needle: &str,
        stop_after: u32,
        parts: impl IntoIterator<Item = &'a str>,
    ) -> (u32, Option<u64>) {
        let mut finder = Finder::new(needle.into(), stop_after);
        for part in parts {
            finder.push(part);
        }
        (finder.count(), finder.first())
    }

    /// `text` in parts of `chars` characters each, the last one shorter.
    fn parts_of(text: &str, chars: usize) -> Vec<&str> {
        let mut parts = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let end = rest
                .char_indices()
                .nth(chars)
                .map_or(rest.len(), |(at, _)| at);
            let (part, after) = rest.split_at(end);
            parts.push(part);
            rest = after;
        }
        parts
    }

    #[test]
    fn the_offset_counts_bytes() {
        let mut finder = Finder::new("the marked words".into(), COUNT_STOP);
        finder.push(TEXT);
        assert_eq!((finder.count(), finder.first()), (1, Some(10))); // not 4, not 5
        assert_eq!(&TEXT[10..26], "the marked words");
    }

    #[test]
    fn every_cut_gives_the_same_answer() {
        // Characters of 3 and 4 bytes at the needle's edges, so that a join
        // and a kept tail have to move to a character's edge.
        let needle = "\u{65e5}marked\u{1f600}";
        let fill = |n: usize| "\u{e9}".repeat(n);
        let long = format!(
            "{}{needle}{}{needle}.{}{needle}",
            fill(500),
            fill(500),
            fill(480)
        );
        assert_eq!(long.len(), 3_000);

        for (text, needle, expected) in [
            (TEXT, "the marked words", (1, Some(10))),
            (long.as_str(), needle, (3, Some(1_000))),
        ] {
            for (cut, _) in text.char_indices() {
                let (head, rest) = text.split_at(cut);
                assert_eq!(
                    search(needle, COUNT_STOP, [head, rest]),
                    expected,
                    "cut at byte {cut}"
                );
            }
            for chars in [1, 7, 1_000] {
                assert_eq!(
                    search(needle, COUNT_STOP, parts_of(text, chars)),
                    expected,
                    "parts of {chars} characters"
                );
            }
        }
    }

    #[test]
    fn a_hit_over_three_parts_is_found() {
        let parts = ["\u{e9} the mar", "ked", "", " words."];
        assert_eq!(search("the marked words", COUNT_STOP, parts), (1, Some(3)));
    }

    #[test]
    fn overlapping_hits_count_each() {
        assert_eq!(search("aa", COUNT_STOP, ["aaa"]), (2, Some(0)));
        assert_eq!(search("aa", COUNT_STOP, ["a", "a", "a"]), (2, Some(0)));
        let e = "\u{e9}\u{e9}";
        assert_eq!(
            search(e, COUNT_STOP, ["\u{e9}\u{e9}", "\u{e9}"]),
            (2, Some(0))
        );
    }

    #[test]
    fn the_count_stops() {
        let text = "x".repeat(1_000);
        let mut finder = Finder::new("x".into(), 100);
        assert!(!finder.done());
        finder.push(&text);
        assert_eq!(finder.count(), 100);
        assert!(finder.done());
        finder.push(&text);
        assert_eq!((finder.count(), finder.first()), (100, Some(0)));
    }

    #[test]
    fn bytes_and_nothing_else_match() {
        for (exact, stored) in [
            ("caf\u{e9}", "cafe\u{301}"),
            ("one\r\ntwo", "one\ntwo"),
            ("Words", "words"),
            ("word ", "word"),
        ] {
            assert!(!in_place(exact, Some(stored)), "{exact:?} in place");
            assert_eq!(
                search(exact, COUNT_STOP, [stored]),
                (0, None),
                "{exact:?} found"
            );
        }
    }

    #[test]
    fn the_three_results() {
        let (prefix, exact, suffix) = ("see ", "the words", ", here");
        let judge = |stored: &str| {
            let mut finder = Finder::new(format!("{prefix}{exact}{suffix}"), 2);
            finder.push(stored);
            elsewhere(prefix, exact, &finder)
        };

        let stored = "\u{e9} see the words, here.";
        assert!(in_place(exact, stored.get(7..16)));

        let moved = format!("new. {stored}");
        assert!(!in_place(exact, moved.get(7..16)));
        assert_eq!(judge(&moved), Judged::FoundElsewhere { start: 12, end: 21 });
        assert_eq!(&moved[12..21], exact);

        assert_eq!(judge("nothing of it"), Judged::NoLongerMatches);
        assert_eq!(
            judge("see the words, here; see the words, here"),
            Judged::NoLongerMatches
        );
        // A range past the end of the text, or inside a character, cuts nothing.
        assert!(!in_place(exact, None));
    }

    #[test]
    fn the_wire_names() {
        for (judged, wire) in [
            (
                Judged::InPlace { start: 1, end: 2 },
                serde_json::json!({"result": "in_place", "start": 1, "end": 2}),
            ),
            (
                Judged::FoundElsewhere { start: 3, end: 4 },
                serde_json::json!({"result": "found_elsewhere", "start": 3, "end": 4}),
            ),
            (
                Judged::NoLongerMatches,
                serde_json::json!({"result": "no_longer_matches"}),
            ),
        ] {
            assert_eq!(serde_json::to_value(judged).unwrap(), wire);
        }
    }

    #[test]
    fn a_missing_hash_says_nothing() {
        assert_eq!(file_changed(Some("a"), Some("a")), Some(false));
        assert_eq!(file_changed(Some("a"), Some("b")), Some(true));
        assert_eq!(file_changed(None, Some("b")), None);
        assert_eq!(file_changed(Some("a"), None), None);
        assert_eq!(file_changed(None, None), None);
    }

    #[test]
    fn first_words_are_a_label() {
        assert_eq!(first_words(" one\r\n\ttwo\u{2028}three  "), "one two three");

        // Sixteen words of 4 letters are 79 bytes; the next one does not fit.
        let many = "word\n".repeat(40);
        let label = first_words(&many);
        assert_eq!(label, ["word"; 16].join(" "));
        assert!(label.len() <= 80);

        // Exactly 80 bytes fit.
        let full = format!("{} {}", "a".repeat(39), "b".repeat(40));
        assert_eq!(first_words(&format!("{full} c")), full);

        // 80 is not a multiple of 3, so the cut moves back to 78.
        let long = "\u{65e5}".repeat(67);
        assert!(long.len() > 200);
        assert_eq!(first_words(&long), "\u{65e5}".repeat(26));

        assert_eq!(first_words(""), "");
        assert_eq!(first_words(" \r\n "), "");
    }

    #[test]
    fn sixteen_mib_are_searched() {
        const SIZE: usize = 16 * 1024 * 1024;
        const PART: usize = 1024 * 1024;

        let needle = format!("{}!", "q".repeat(12_999));
        let mut text = "lorem ipsum ".repeat(SIZE / 12 + 1);
        text.truncate(SIZE - needle.len());
        text.push_str(&needle);
        let parts: Vec<&str> = parts_of_ascii(&text, PART);
        let started = Instant::now();
        let found = search(&needle, COUNT_STOP, parts);
        println!("16 MiB, needle at the end: {:?}", started.elapsed());
        assert_eq!(found, (1, Some((SIZE - needle.len()) as u64)));

        let text = "a".repeat(SIZE);
        let started = Instant::now();
        let mut finder = Finder::new("a".repeat(MAX_EXACT_BYTES), COUNT_STOP);
        for part in parts_of_ascii(&text, PART) {
            finder.push(part);
        }
        println!("16 MiB of one letter: {:?}", started.elapsed());
        assert_eq!((finder.count(), finder.first()), (COUNT_STOP, Some(0)));
        assert!(finder.done());
    }

    /// Parts of `size` bytes of a text that is all ASCII.
    fn parts_of_ascii(text: &str, size: usize) -> Vec<&str> {
        (0..text.len())
            .step_by(size)
            .map(|at| &text[at..text.len().min(at + size)])
            .collect()
    }
}

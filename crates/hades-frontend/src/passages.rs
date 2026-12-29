//! One text out of the passages that ingest stored.
//!
//! Ingest cuts a document into passages that overlap, 500 words with 200 of the
//! passage before by default. Each row holds where its text stood, as BYTE
//! offsets. What `hades-core/src/chunking` and `code/chunking.rs` write decides
//! the rules here:
//!
//! - A document's passage is exactly the bytes between its offsets.
//! - A code passage that was cut at line ends is shorter than its span. Each
//!   carriage return is gone, and so are the last line break and blank lines at
//!   the start.
//! - White space alone between two definitions, or between two passages with no
//!   overlap, is in no passage.
//! - Rows from an older ingest can lack offsets, or count characters.
//!
//! So the offsets say where an overlap should be, and the bytes have to agree
//! before anything is left out. Text that was not shown is never left out.

use serde::Serialize;

/// White space that no passage holds is short. A longer hole can be a text.
const MAX_BLANK: usize = 16;

/// One stored passage. The offsets are as the row has them, used or not.
pub struct Passage {
    pub index: u32,
    pub text: String,
    pub start: Option<usize>,
    pub end: Option<usize>,
}

impl Passage {
    /// The offsets, if they can be true: no text is longer than its own span.
    fn span(&self) -> Option<(usize, usize)> {
        let (start, end) = (self.start?, self.end?);
        (end.checked_sub(start)? >= self.text.len()).then_some((start, end))
    }

    /// How many bytes of the span the text lost.
    fn lost(&self) -> usize {
        self.span().map_or(0, |(s, e)| e - s - self.text.len())
    }
}

/// The text of a document or file, and what is not exact about it.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Text {
    pub text: String,
    /// False when passages may be missing. Which ones is then unknown.
    pub whole: bool,
    /// Passages may overlap, so words can be there twice.
    pub overlap: bool,
    /// [`GAP`] stands at each place where a part may be missing.
    pub gap: bool,
    /// White space between two passages is a guess.
    pub spacing: bool,
}

/// What the page shows where a part may be missing.
const GAP: &str = "[…]";

/// Joins `rows` by their index. `code` says that a passage holds whole lines.
pub fn join(mut rows: Vec<Passage>, code: bool, whole: bool) -> Text {
    rows.sort_by_key(|row| row.index);
    let mut out = Text {
        whole,
        ..Text::default()
    };
    let mut before: Option<Passage> = None;
    // Where the text so far ends in the source.
    let mut reached = None;
    for row in rows {
        let span = row.span();
        let Some(last) = before else {
            if row.index > 0 && row.start != Some(0) {
                out.gap();
            }
            out.text.push_str(&row.text);
            reached = span.map(|(_, end)| end);
            before = Some(row);
            continue;
        };
        let missing = row.index > last.index.saturating_add(1);
        // The last line break is what a shortened passage always lost.
        let line = |out: &mut Text| {
            if last.lost() > 0 {
                out.text.push('\n');
                out.spacing |= last.lost() > 1;
            }
        };
        let mut new = row.text.as_str();
        match (reached, span) {
            (Some(end), Some((start, _))) if start < end => {
                match unseen(&out.text, new, end - start) {
                    Some(rest) => new = rest,
                    None => {
                        out.part(code);
                        out.overlap = true;
                    }
                }
            }
            (Some(end), Some((start, _))) if start == end => line(&mut out),
            (Some(end), Some((start, _))) if !missing && start - end <= MAX_BLANK => {
                line(&mut out);
                out.part(code);
                if code && start - end > 1 {
                    out.text.push('\n');
                }
                out.spacing = true;
            }
            (Some(_), Some(_)) => out.gap(),
            _ if missing => out.gap(),
            _ => {
                out.part(code);
                out.overlap = true;
            }
        }
        out.text.push_str(new);
        reached = match (reached, span) {
            (Some(reached), Some((_, end))) => Some(reached.max(end)),
            (_, span) => span.map(|(_, end)| end),
        };
        before = Some(row);
    }
    out
}

/// What of `new` is not at the end of `shown` yet, when the last `overlap` bytes
/// of `shown` are the first of `new`. None when they are not.
fn unseen<'a>(shown: &str, new: &'a str, overlap: usize) -> Option<&'a str> {
    let tail = &shown.as_bytes()[shown.len().checked_sub(overlap)?..];
    let known = overlap.min(new.len());
    // `get` is None inside a character, and nothing is cut there.
    let rest = new.get(known..)?;
    (tail[..known] == new.as_bytes()[..known]).then_some(rest)
}

impl Text {
    /// The next passage starts on a line of its own.
    fn part(&mut self, code: bool) {
        if !code {
            self.text.push_str("\n\n");
        } else if !self.text.is_empty() && !self.text.ends_with('\n') {
            self.text.push('\n');
        }
    }

    fn gap(&mut self) {
        if !self.text.is_empty() {
            self.text.push_str("\n\n");
        }
        self.text.push_str(GAP);
        self.text.push_str("\n\n");
        self.gap = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of `source` between these offsets, in this order.
    fn cut(source: &str, spans: &[(usize, usize)]) -> Vec<Passage> {
        let rows = spans.iter().enumerate();
        rows.map(|(index, &(start, end))| passage(index, &source[start..end], start, end))
            .collect()
    }

    fn passage(index: usize, text: &str, start: usize, end: usize) -> Passage {
        Passage {
            index: index as u32,
            text: text.into(),
            start: Some(start),
            end: Some(end),
        }
    }

    fn exact(text: &str) -> Text {
        Text {
            text: text.into(),
            whole: true,
            ..Text::default()
        }
    }

    #[test]
    fn overlapping_passages_are_the_source_again() {
        // Bytes, characters and UTF-16 units all differ in the overlap.
        let source = "Le café 🦀 naïve lit\nla fenêtre 👩‍🔬 entière, puis\n\nécrit.";
        let at = |word: &str| source.find(word).unwrap();
        let spans = [
            (0, at("entière")),
            (at("café"), at("puis")),
            (at("👩"), source.len()),
        ];
        let mut rows = cut(source, &spans);
        rows.reverse();
        assert_eq!(join(rows, false, true), exact(source));

        // One passage that lies within the one before it adds nothing.
        let inside = [
            (0, at("puis")),
            (at("naïve"), at("la")),
            (at("la"), source.len()),
        ];
        assert_eq!(join(cut(source, &inside), false, true), exact(source));
        // Passages that touch, as a split of one too long gives them.
        let touching = [(0, at("la")), (at("la"), source.len())];
        assert_eq!(join(cut(source, &touching), false, true), exact(source));
    }

    #[test]
    fn an_overlap_that_the_text_does_not_show_is_not_cut() {
        for (second, start, end) in [
            // Other words than the offsets promise.
            ("other words here", 6, 22),
            // The offset lies inside a character of the next passage.
            ("aé and more", 8, 20),
        ] {
            let rows = vec![
                passage(0, "one two th", 0, 10),
                passage(1, second, start, end),
            ];
            let text = join(rows, false, true);
            assert_eq!(text.text, format!("one two th\n\n{second}"));
            assert!(text.overlap && !text.gap);
        }
    }

    #[test]
    fn rows_without_usable_offsets_are_all_shown() {
        for (start, end) in [
            (None, None),
            (Some(4), None),
            (Some(9), Some(4)),
            // Characters where bytes belong: the span is shorter than the text.
            (Some(5), Some(11)),
        ] {
            let row = |index, text: &str| Passage {
                index,
                text: text.into(),
                start,
                end,
            };
            let text = join(vec![row(0, "un café"), row(1, "café noir")], false, true);
            assert_eq!(text.text, "un café\n\ncafé noir");
            assert!(text.overlap && !text.gap && !text.spacing);
            // One passage overlaps nothing.
            assert_eq!(join(vec![row(0, "un café")], false, true), exact("un café"));
        }
    }

    #[test]
    fn a_missing_part_is_marked() {
        let source = "First part. A part that is not there any more. Last part.";
        let last = source.find("Last").unwrap();
        let shown = "First part.\n\n[…]\n\nLast part.";
        let mut rows = cut(source, &[(0, 11), (last, source.len())]);
        let text = join(rows, false, true);
        assert_eq!((text.text.as_str(), text.gap), (shown, true));
        // With no offsets, the index alone tells it.
        rows = cut(source, &[(0, 11), (last, source.len())]);
        rows[1].index = 2;
        rows.iter_mut().for_each(|row| row.start = None);
        let text = join(rows, false, true);
        assert_eq!((text.text.as_str(), text.gap), (shown, true));
        // The start is missing.
        rows = cut(source, &[(0, 11), (last, source.len())]);
        rows.remove(0);
        assert_eq!(join(rows, false, true).text, "[…]\n\nLast part.");
    }

    #[test]
    fn passages_of_code_keep_their_lines() {
        // Definitions end before their line break, and the space between them
        // is in no passage.
        let source = "def foo():\n    pass\ndef bar():\n    pass\n\n\ndef baz():\n    pass";
        let at = |word: &str| source.find(word).unwrap();
        let spans = [
            (0, at("\ndef bar")),
            (at("def bar"), at("\n\n\ndef baz")),
            (at("def baz"), source.len()),
        ];
        let text = join(cut(source, &spans), true, true);
        let shown = "def foo():\n    pass\ndef bar():\n    pass\n\ndef baz():\n    pass";
        assert_eq!(text.text, shown);
        assert!(text.spacing && !text.overlap && !text.gap);
    }

    #[test]
    fn a_long_definition_cut_at_line_ends_gets_them_back() {
        // Each text lost the line break that its span still holds.
        let rows = vec![
            passage(0, "def big():\n    a = 1", 0, 21),
            passage(1, "    b = 2\n", 21, 32),
            passage(2, "    c = 3", 32, 42),
        ];
        let source = "def big():\n    a = 1\n    b = 2\n\n    c = 3";
        assert_eq!(join(rows, true, true), exact(source));

        // With carriage returns more is lost, and what it was is not known.
        let rows = vec![
            passage(0, "a = 1\nb = 2", 0, 14),
            passage(1, "c = 3", 14, 21),
        ];
        let text = join(rows, true, true);
        assert_eq!(text.text, "a = 1\nb = 2\nc = 3");
        assert!(text.spacing);

        // Rows with no offsets.
        let row = |index, text: &str| Passage {
            index,
            text: text.into(),
            start: None,
            end: None,
        };
        let rows = vec![row(0, "pass"), row(1, "def bar():\n"), row(2, "    x")];
        assert_eq!(join(rows, true, true).text, "pass\ndef bar():\n    x");
    }
}

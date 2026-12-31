//! Which files a set of choices covers (g13 step 2).
//!
//! All pure, like [`rules`](super::rules): the stored choices, the list of
//! chosen files and the gate on uploads have to give one answer for one file.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use super::{MAX_LOOSE_BYTES, MAX_PATTERN_BYTES};

/// Extensions that are never uploaded (g13 step 2).
///
/// The routing table calls these documents, and the extractor refuses them, so
/// a kept copy of one could never be read.
const NEVER_UPLOADED: &[&str] = &[
    "aac", "avi", "flac", "m4a", "mkv", "mov", "mp3", "mp4", "ogg", "wav", "webm",
];

/// What a choice says about what it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    Include,
    Exclude,
}

impl Rule {
    /// The rule as the wire and the row's key spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Include => "include",
            Self::Exclude => "exclude",
        }
    }
}

/// One choice on a folder or a file of the map.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    /// A map row's key, or [`ROOT_KEY`](super::ROOT_KEY) for the home folder.
    pub node: String,
    pub rule: Rule,
    /// File name patterns. With none, the rule covers every name.
    #[serde(default)]
    pub patterns: Vec<String>,
}

/// The choices at one node, each as its patterns with every character
/// [folded](fold). A name meets up to 8,000 of them, so this is done once.
#[derive(Debug, Clone, Default)]
struct Place {
    include: Option<Vec<Box<str>>>,
    exclude: Option<Vec<Box<str>>>,
}

/// The choices of one map, by node.
#[derive(Debug, Clone, Default)]
pub struct Choices {
    by_node: HashMap<String, Place>,
}

impl Choices {
    /// A node holds at most one choice of each rule: the database cannot hold
    /// two, because the row's key is `<node>-<rule>`. So the last one given
    /// wins here.
    pub fn new(choices: impl IntoIterator<Item = Choice>) -> Self {
        let mut by_node: HashMap<String, Place> = HashMap::new();
        for choice in choices {
            let place = by_node.entry(choice.node).or_default();
            let folded = |p: &String| p.chars().map(fold).collect::<String>().into();
            let patterns = choice.patterns.iter().map(folded).collect();
            match choice.rule {
                Rule::Include => place.include = Some(patterns),
                Rule::Exclude => place.exclude = Some(patterns),
            }
        }
        Self { by_node }
    }

    /// The keys that hold a choice. No other place can change what [`covers`]
    /// answers.
    ///
    /// [`covers`]: Self::covers
    pub(super) fn nodes(&self) -> impl Iterator<Item = &str> {
        self.by_node.keys().map(String::as_str)
    }

    /// Whether the file with the key `file` and the name `name` is chosen.
    ///
    /// `above`: the keys of the folders that hold the file, nearest first, the
    /// root last. g11's summary calls this (g13 design, "What later goals ask
    /// of the map").
    ///
    /// The work grows with the length of `name` and nothing here ends it, so
    /// whoever reads the name from a stored row checks its length first.
    pub fn covers<'a>(
        &self,
        file: &'a str,
        name: &str,
        above: impl IntoIterator<Item = &'a str>,
    ) -> bool {
        self.chosen_at(file, name, above).is_some()
    }

    /// The key of the choice that covers the file, the nearest at or above it,
    /// and `None` when the file is not chosen. The arguments are those of
    /// [`covers`](Self::covers) (g13 step 3).
    pub fn chosen_at<'a>(
        &self,
        file: &'a str,
        name: &str,
        above: impl IntoIterator<Item = &'a str>,
    ) -> Option<&'a str> {
        let name: Vec<char> = name.chars().map(fold).collect();
        // One buffer for all patterns.
        let mut one: Vec<char> = Vec::new();
        // The nearest place with something to say about this name decides.
        std::iter::once(file)
            .chain(above)
            .filter_map(|node| Some((node, self.by_node.get(node)?)))
            .find_map(|(node, place)| {
                let mut applies = |patterns: &Vec<Box<str>>| {
                    patterns.is_empty()
                        || patterns.iter().any(|pattern| {
                            one.clear();
                            one.extend(pattern.chars());
                            matches_folded(&one, &name)
                        })
                };
                if place.exclude.as_ref().is_some_and(&mut applies) {
                    return Some(None);
                }
                // An include that does not match also stops the walk: it
                // narrows what a choice further up covers. An exclude that does
                // not match says nothing.
                let include = place.include.as_ref().map(applies);
                include.map(|applies| applies.then_some(node))
            })
            .flatten()
    }
}

/// Whether `name` matches `pattern`: `*` is any run of characters, `?` is one,
/// and every other character is itself, letter case ignored.
///
/// Only the last `*` is ever gone back to, so the work is at most the length of
/// the pattern times the length of the name, however many stars there are.
pub fn matches(pattern: &str, name: &str) -> bool {
    let folded = |text: &str| text.chars().map(fold).collect::<Vec<char>>();
    matches_folded(&folded(pattern), &folded(name))
}

/// The one character that stands for the lowercase form of `c`.
///
/// Only U+0130 has a form of two characters. It stands for itself, and no other
/// character has it as its form, so comparing two folded characters compares the
/// whole forms. A test goes through all characters.
fn fold(c: char) -> char {
    let mut form = c.to_lowercase();
    match (form.next(), form.next()) {
        (Some(one), None) => one,
        _ => c,
    }
}

/// [`matches`] for a pattern and a name that are folded already.
fn matches_folded(pattern: &[char], name: &[char]) -> bool {
    let (mut p, mut n) = (0, 0);
    // The pattern position after the last star, and the name position up to
    // which that star has taken.
    let mut star: Option<(usize, usize)> = None;
    while n < name.len() {
        match pattern.get(p) {
            Some('*') => {
                p += 1;
                star = Some((p, n));
            }
            Some(&c) if c == '?' || c == name[n] => {
                p += 1;
                n += 1;
            }
            _ => {
                let Some((after, taken)) = star else {
                    return false;
                };
                p = after;
                n = taken + 1;
                star = Some((after, n));
            }
        }
    }
    pattern[p..].iter().all(|&c| c == '*')
}

/// Why a pattern is refused, or `None` when it is accepted.
pub fn pattern_refusal(pattern: &str) -> Option<&'static str> {
    let refused = pattern.is_empty()
        || pattern.len() > MAX_PATTERN_BYTES
        || pattern.contains(|c: char| c == '/' || c.is_control());
    refused.then_some("a pattern is 1 to 64 bytes and holds no slash and no control character")
}

/// Why a chosen file is not uploaded: `link`, `media` or `unrouted`. `None`
/// when it is.
///
/// `ext` and `route` are the map row's own, and `in_repo` says whether a folder
/// above the file is a repository: there a small file that no pipeline claims,
/// such as a `Makefile`, is part of the code.
pub fn not_taken(
    ext: &str,
    route: &str,
    link: bool,
    size: u64,
    in_repo: bool,
) -> Option<&'static str> {
    if link {
        Some("link")
    } else if NEVER_UPLOADED.contains(&ext) {
        Some("media")
    } else if route == "unrouted" && !(in_repo && size <= MAX_LOOSE_BYTES) {
        Some("unrouted")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::home::{MAX_LOOSE_BYTES, MAX_PATTERN_BYTES, ROOT_KEY};
    use crate::ingest_routing::is_document_extension;

    const FOLDER: &str = "1111111111111111111111111111111a";
    const FILE: &str = "2222222222222222222222222222222b";

    fn choice(node: &str, rule: Rule, patterns: &[&str]) -> Choice {
        Choice {
            node: node.into(),
            rule,
            patterns: patterns.iter().map(|p| p.to_string()).collect(),
        }
    }

    fn include(node: &str, patterns: &[&str]) -> Choice {
        choice(node, Rule::Include, patterns)
    }

    fn exclude(node: &str, patterns: &[&str]) -> Choice {
        choice(node, Rule::Exclude, patterns)
    }

    #[test]
    fn chosen_at_names_the_nearest_choice() {
        let choices = Choices::new([
            include(ROOT_KEY, &[]),
            include(FOLDER, &["*.md"]),
            exclude(FOLDER, &["draft*"]),
        ]);
        let above = [FOLDER, ROOT_KEY];
        let at = |choices: &Choices, name| choices.chosen_at(FILE, name, above);
        assert_eq!(at(&choices, "a.md"), Some(FOLDER));
        assert_eq!(at(&choices, "draft.md"), None);
        // The include of the folder narrows the one above it.
        assert_eq!(at(&choices, "a.txt"), None);
        assert_eq!(choices.chosen_at(FILE, "a.txt", [ROOT_KEY]), Some(ROOT_KEY));
        let own = Choices::new([include(ROOT_KEY, &[]), include(FILE, &[])]);
        assert_eq!(at(&own, "a.md"), Some(FILE));
    }

    #[test]
    fn the_nearest_choice_decides() {
        // The file is `a.txt` in `FOLDER`, which lies in the home folder.
        let cases = [
            (
                "a plain exclude",
                vec![include(ROOT_KEY, &[]), exclude(FOLDER, &[])],
                false,
            ),
            (
                "a matching exclude wins over an include at the same place",
                vec![include(FOLDER, &[]), exclude(FOLDER, &["*.txt"])],
                false,
            ),
            ("a plain include", vec![include(FOLDER, &[])], true),
            (
                "a matching include",
                vec![include(FOLDER, &["*.txt"])],
                true,
            ),
            (
                "an include that does not match stops",
                vec![include(ROOT_KEY, &[]), include(FOLDER, &["*.pdf"])],
                false,
            ),
            (
                "an include that does not match stops beside such an exclude",
                vec![
                    include(ROOT_KEY, &[]),
                    include(FOLDER, &["*.pdf"]),
                    exclude(FOLDER, &["*.log"]),
                ],
                false,
            ),
            (
                "an exclude that does not match goes up",
                vec![include(ROOT_KEY, &[]), exclude(FOLDER, &["*.log"])],
                true,
            ),
            ("no choice at all", vec![], false),
            (
                "an exclude that does not match and nothing above",
                vec![exclude(FOLDER, &["*.log"])],
                false,
            ),
            (
                "a file's own exclude below an included folder",
                vec![include(FOLDER, &[]), exclude(FILE, &[])],
                false,
            ),
            (
                "a file's own include below an excluded folder",
                vec![exclude(FOLDER, &[]), include(FILE, &[])],
                true,
            ),
        ];
        for (case, choices, covered) in cases {
            let choices = Choices::new(choices);
            assert_eq!(
                choices.covers(FILE, "a.txt", [FOLDER, ROOT_KEY]),
                covered,
                "{case}"
            );
        }
    }

    #[test]
    fn an_include_with_patterns_narrows_the_one_above() {
        let choices = Choices::new([include(ROOT_KEY, &[]), include(FOLDER, &["*.pdf"])]);
        assert!(!choices.covers(FILE, "a.txt", [FOLDER, ROOT_KEY]));
        assert!(choices.covers(FILE, "b.txt", [ROOT_KEY]));
    }

    #[test]
    fn an_exclude_with_patterns_takes_out_only_what_matches() {
        let choices = Choices::new([include(FOLDER, &[]), exclude(FOLDER, &["*.log"])]);
        assert!(!choices.covers(FILE, "a.log", [FOLDER, ROOT_KEY]));
        assert!(choices.covers(FILE, "a.txt", [FOLDER, ROOT_KEY]));
    }

    #[test]
    fn one_matching_pattern_of_several_is_enough() {
        let choices = Choices::new([include(FOLDER, &["*.pdf", "*.txt"])]);
        assert!(choices.covers(FILE, "a.txt", [FOLDER, ROOT_KEY]));
        let choices = Choices::new([include(FOLDER, &[]), exclude(FOLDER, &["*.log", "*.tmp"])]);
        assert!(!choices.covers(FILE, "a.tmp", [FOLDER, ROOT_KEY]));
    }

    #[test]
    fn patterns_match_a_name_with_star_and_question_mark() {
        assert!(matches("*.pdf", "A.PDF"));
        assert!(!matches("*.pdf", "a.pdf.txt"));
        assert!(matches("a?c", "abc"));
        assert!(matches("a?c", "a\u{e9}c"));
        assert!(!matches("a?c", "ac"));
        assert!(matches("[a]", "[a]"));
        assert!(!matches("[a]", "a"));
        // The last star takes more when what follows it fails.
        assert!(matches("*ab", "aab"));
        // Here two characters match before the third fails, so the name has to
        // be gone back over and not only the pattern.
        assert!(matches("*aab", "aaab"));
        assert!(matches("a*", "a"));
        assert!(matches("*", ""));
        assert!(!matches("", "a"));
    }

    /// Two characters are the same to a pattern when their whole lowercase
    /// forms are, and `*` and `?` stay what they are.
    #[test]
    fn one_folded_character_stands_for_the_whole_lowercase_form() {
        let mut folds: HashMap<String, char> = HashMap::new();
        let mut forms: HashMap<char, String> = HashMap::new();
        for c in '\0'..=char::MAX {
            let form: String = c.to_lowercase().collect();
            assert_eq!(
                *folds.entry(form.clone()).or_insert(fold(c)),
                fold(c),
                "{c:?}"
            );
            assert_eq!(*forms.entry(fold(c)).or_insert(form.clone()), form, "{c:?}");
            assert_eq!(
                matches!(fold(c), '*' | '?'),
                matches!(c, '*' | '?'),
                "{c:?}"
            );
        }
        // The one character whose lowercase form is two.
        assert!(matches("\u{130}.md", "\u{130}.MD"));
        assert!(!matches("\u{130}", "i"));
        assert!(!matches("\u{130}", "i\u{307}"));
        assert!(matches("?", "\u{130}"));
    }

    #[test]
    fn a_stored_pattern_ignores_letter_case_as_matches_does() {
        let choices = Choices::new([include(FOLDER, &["*.P\u{c9}F", "A?\u{130}*"])]);
        for (name, covered) in [
            ("x.p\u{e9}f", true),
            ("aB\u{130}c", true),
            ("abi\u{307}c", false),
            ("x.pdf", false),
        ] {
            assert_eq!(choices.covers(FILE, name, [FOLDER]), covered, "{name}");
        }
    }

    #[test]
    fn a_pattern_with_many_stars_is_not_slow() {
        let pattern = "*a".repeat(32);
        let name = format!("{}b", "a".repeat(255));
        let start = Instant::now();
        assert!(!matches(&pattern, &name));
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn a_pattern_is_refused_for_a_slash_a_control_character_or_its_size() {
        assert_eq!(pattern_refusal(&"p".repeat(MAX_PATTERN_BYTES)), None);
        // Bytes, not characters: 32 two-byte characters are 64 bytes.
        assert_eq!(pattern_refusal(&"\u{e9}".repeat(32)), None);

        let too_long = "p".repeat(MAX_PATTERN_BYTES + 1);
        let two_byte = "\u{e9}".repeat(33);
        for pattern in [
            "",
            "a/b",
            "a\0b",
            "a\nb",
            "a\u{7f}b",
            too_long.as_str(),
            two_byte.as_str(),
        ] {
            assert_eq!(
                pattern_refusal(pattern),
                Some("a pattern is 1 to 64 bytes and holds no slash and no control character"),
                "{pattern:?}"
            );
        }
    }

    #[test]
    fn links_media_and_loose_files_are_not_taken() {
        assert_eq!(not_taken("pdf", "document", false, 1, false), None);
        assert_eq!(not_taken("rs", "code", false, 1, false), None);
        // A link is named first, whatever else holds.
        assert_eq!(not_taken("mp3", "unrouted", true, 1, true), Some("link"));
        assert_eq!(not_taken("mp3", "document", false, 1, true), Some("media"));

        assert_eq!(
            not_taken("", "unrouted", false, MAX_LOOSE_BYTES, true),
            None
        );
        assert_eq!(
            not_taken("", "unrouted", false, MAX_LOOSE_BYTES + 1, true),
            Some("unrouted")
        );
        assert_eq!(
            not_taken("", "unrouted", false, MAX_LOOSE_BYTES, false),
            Some("unrouted")
        );
    }

    #[test]
    fn every_never_uploaded_extension_is_one_the_routing_claims() {
        for ext in NEVER_UPLOADED {
            assert!(is_document_extension(ext), "{ext}");
        }
    }
}

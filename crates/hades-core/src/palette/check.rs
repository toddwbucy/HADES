//! The rules of a palette (s52).

use super::{Effect, Kind, MAX_KINDS, MIN_KINDS, Palette, PaletteError};

const MAX_NAME_BYTES: usize = 64;
const MAX_LABEL_BYTES: usize = 32;
const MAX_SHOWN_AS_BYTES: usize = 40;
const MAX_MEANING_BYTES: usize = 300;
const MAX_SHORT_NAME_BYTES: usize = 64;

/// Whether `palette` keeps every rule. The error is the first rule broken.
///
/// Each rule runs over all the kinds before the next rule starts. The later
/// refusals name a kind by its label, so every label is known to be good, and
/// to be the only one of its name, before one of them is written.
pub fn check(palette: &Palette) -> Result<(), PaletteError> {
    let name = &palette.palette;
    let kinds = &palette.kinds;

    check_name(name)?;
    if palette.version == 0 {
        return refuse("a palette version is a whole number from 1");
    }
    if !(MIN_KINDS..=MAX_KINDS).contains(&kinds.len()) {
        return refuse(format!(
            "palette '{name}' holds {} kinds, and a palette holds {MIN_KINDS} to {MAX_KINDS}",
            kinds.len()
        ));
    }

    // A bad label is not repeated: it can hold anything. The kinds count from 1.
    if let Some(i) = kinds
        .iter()
        .position(|kind| !is_name(&kind.label, MAX_LABEL_BYTES, '_'))
    {
        return refuse(format!(
            "a label is 1 to {MAX_LABEL_BYTES} lowercase letters, digits and underscores, and starts with a letter: kind {}",
            i + 1
        ));
    }
    if let Some((_, kind)) = first_pair(kinds, |a, b| a.label == b.label) {
        return refuse(format!("label '{}' is there twice", kind.label));
    }
    if let Some((a, b)) = first_pair(kinds, |a, b| a.color == b.color) {
        return refuse(format!(
            "color '{}' is on both '{}' and '{}'",
            a.color, a.label, b.label
        ));
    }

    for kind in kinds {
        if !is_text(&kind.shown_as, MAX_SHOWN_AS_BYTES) {
            return refuse(format!(
                "kind '{}': shown_as is 1 to {MAX_SHOWN_AS_BYTES} bytes with no control character",
                kind.label
            ));
        }
    }
    for kind in kinds {
        if !is_text(&kind.meaning, MAX_MEANING_BYTES) {
            return refuse(format!(
                "kind '{}': meaning is 1 to {MAX_MEANING_BYTES} bytes with no control character",
                kind.label
            ));
        }
    }

    for kind in kinds {
        let parameters = [
            ("type", kind.note_type.is_some(), Effect::Note),
            ("relation", kind.relation.is_some(), Effect::Edge),
            ("field", kind.field.is_some(), Effect::Field),
        ];
        for (key, given, owner) in parameters {
            if given && kind.effect != owner {
                return refuse(format!(
                    "kind '{}': the effect '{}' takes no '{key}'",
                    kind.label, kind.effect
                ));
            }
        }
    }
    for kind in kinds {
        if kind.effect == Effect::Field && kind.field.is_none() {
            return refuse(format!(
                "kind '{}': the effect 'field' names its list, is or is_not",
                kind.label
            ));
        }
    }
    for kind in kinds {
        for (key, value) in [("relation", &kind.relation), ("type", &kind.note_type)] {
            if value.as_deref().is_some_and(|value| !is_short_name(value)) {
                return refuse(format!(
                    "kind '{}': '{key}' is 1 to {MAX_SHORT_NAME_BYTES} lowercase letters, digits and underscores",
                    kind.label
                ));
            }
        }
    }

    // So that a passage can always be kept without proposing anything.
    if !kinds.iter().any(|kind| kind.effect == Effect::Nothing) {
        return refuse(format!(
            "palette '{name}' has no kind with the effect 'nothing'"
        ));
    }
    Ok(())
}

/// Whether `name` can be a palette's name. A workspace call names a palette too
/// (s52), and it is held to this rule before anything is read.
pub fn check_name(name: &str) -> Result<(), PaletteError> {
    if !is_name(name, MAX_NAME_BYTES, '-') {
        return refuse(format!(
            "a palette name is 1 to {MAX_NAME_BYTES} lowercase letters, digits and hyphens, and starts with a letter"
        ));
    }
    Ok(())
}

fn refuse(reason: impl Into<String>) -> Result<(), PaletteError> {
    Err(PaletteError::Refused(reason.into()))
}

/// Lowercase letters, digits and `joint`, from a letter on.
fn is_name(value: &str, max_bytes: usize, joint: char) -> bool {
    value.len() <= max_bytes
        && value.starts_with(|c: char| c.is_ascii_lowercase())
        && value
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == joint)
}

/// A relation or a note type. It may start with a digit or an underscore,
/// because a relation named while marking may too.
fn is_short_name(value: &str) -> bool {
    (1..=MAX_SHORT_NAME_BYTES).contains(&value.len())
        && value
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn is_text(value: &str, max_bytes: usize) -> bool {
    value.len() <= max_bytes && !value.trim().is_empty() && !value.chars().any(char::is_control)
}

/// The first two kinds, in file order, that `same` holds for.
fn first_pair(kinds: &[Kind], same: impl Fn(&Kind, &Kind) -> bool) -> Option<(&Kind, &Kind)> {
    kinds.iter().enumerate().find_map(|(i, later)| {
        let earlier = kinds[..i].iter().find(|earlier| same(earlier, later))?;
        Some((earlier, later))
    })
}

#[cfg(test)]
mod tests {
    use crate::palette::{
        Color, Effect, Field, MAX_FILE_BYTES, Palette, PaletteError, parse, read_bounded, read_file,
    };
    use std::io::Read;
    use std::path::Path;

    const GRAPH_RELATION: &str = include_str!("../../../../config/palettes/graph-relation.yaml");
    const READING: &str = include_str!("../../../../config/palettes/reading-v1.yaml");
    const CONTENT_KIND: &str = include_str!("../../../../config/palettes/content-kind.yaml");
    const FOURTH: &str = include_str!("../../tests/fixtures/palette_fourth.yaml");

    /// The fourth palette with one piece of its text changed. The piece must be
    /// there exactly once, so a case cannot pass by changing nothing.
    fn fourth_with(from: &str, to: &str) -> String {
        assert_eq!(FOURTH.matches(from).count(), 1, "{from:?}");
        FOURTH.replace(from, to)
    }

    fn refusal(yaml: &str) -> String {
        match parse(yaml) {
            Err(PaletteError::Refused(text)) => text,
            other => panic!("not refused: {other:?}\n{yaml}"),
        }
    }

    /// A palette of `n` kinds, each valid alone. The eighth has to repeat a
    /// color, because there are seven.
    fn palette_of(n: usize) -> String {
        let colors = [
            "yellow", "purple", "blue", "green", "red", "orange", "teal", "teal",
        ];
        let mut yaml = String::from("palette: sized\nversion: 1\nkinds:\n");
        for (i, color) in colors.iter().take(n).enumerate() {
            yaml.push_str(&format!(
                "  - {{label: k{i}, shown_as: K, color: {color}, meaning: M., effect: nothing}}\n"
            ));
        }
        yaml
    }

    #[test]
    fn the_three_shipped_files_are_the_designs_table() {
        use Color::*;
        use Effect::{Edge, Field as FieldEffect, Note, Nothing};
        // The design's table (5.5), written out. The parameter is its key and
        // its value, so one under the wrong key does not pass.
        #[rustfmt::skip]
        let table = [
            ("graph-relation", "mark", "Mark", Yellow, "Worth coming back to. It says nothing about the graph.", Nothing, None),
            ("graph-relation", "question", "Question", Purple, "Something to ask or to check.", Nothing, None),
            ("graph-relation", "new", "New", Blue, "An idea the graph does not hold yet.", Note, None),
            ("graph-relation", "matches", "Matches", Green, "The passage is about a node the graph holds.", Edge, Some("relation matches")),
            ("graph-relation", "conflicts", "Conflicts", Red, "The passage disagrees with a node the graph holds.", Edge, Some("relation conflicts_with")),
            ("reading-v1", "node", "New node", Blue, "An idea worth a note of its own.", Note, None),
            ("reading-v1", "is", "IS", Green, "The passage says what a note is.", FieldEffect, Some("field is")),
            ("reading-v1", "is_not", "IS NOT", Red, "The passage says what a note is not.", FieldEffect, Some("field is_not")),
            ("reading-v1", "question", "Question", Purple, "Something to ask or to check.", Nothing, None),
            ("content-kind", "claim", "Claim", Blue, "The passage asserts something that can be checked.", Note, Some("type claim")),
            ("content-kind", "definition", "Definition", Green, "The passage says what a term means.", Note, Some("type definition")),
            ("content-kind", "question", "Question", Purple, "Something to ask or to check.", Nothing, None),
            ("content-kind", "link", "Link", Orange, "The passage ties this document to a node the graph holds.", Edge, None),
        ];
        let expected: Vec<_> = table
            .into_iter()
            .map(|(p, l, s, c, m, e, param)| {
                let texts = [p, l, s, m].map(str::to_string);
                (texts, c, e, param.map(str::to_string))
            })
            .collect();

        let mut found = Vec::new();
        for yaml in [GRAPH_RELATION, READING, CONTENT_KIND] {
            let palette = parse(yaml).unwrap();
            assert_eq!(palette.version, 1, "{}", palette.palette);
            for kind in palette.kinds {
                let parameters: Vec<String> = [
                    kind.note_type.map(|v| format!("type {v}")),
                    kind.relation.map(|v| format!("relation {v}")),
                    kind.field.map(|v| match v {
                        Field::Is => "field is".to_string(),
                        Field::IsNot => "field is_not".to_string(),
                    }),
                ]
                .into_iter()
                .flatten()
                .collect();
                found.push((
                    [
                        palette.palette.clone(),
                        kind.label,
                        kind.shown_as,
                        kind.meaning,
                    ],
                    kind.color,
                    kind.effect,
                    (!parameters.is_empty()).then(|| parameters.join(", ")),
                ));
            }
        }
        assert_eq!(found, expected);
    }

    #[test]
    fn each_rule_refuses_its_file() {
        let name = "a palette name is 1 to 64 lowercase letters, digits and hyphens, and starts with a letter";
        let label = "a label is 1 to 32 lowercase letters, digits and underscores, and starts with a letter: kind 2";
        let shown_as = "kind 'hunch': shown_as is 1 to 40 bytes with no control character";
        let meaning = "kind 'hunch': meaning is 1 to 300 bytes with no control character";
        let note_type = "kind 'hunch': 'type' is 1 to 64 lowercase letters, digits and underscores";
        let long = |key: &str, n: usize| format!("{key}: {}\n", "a".repeat(n));

        let cases: Vec<(&str, String, &str)> = vec![
            // It parses, with no unknown key.
            (
                "version: 1",
                "version: one".into(),
                "the palette file does not parse: version: invalid type: string \"one\", expected u32 at line 4 column 10",
            ),
            (
                "version: 1",
                "version: 1\nowner: me".into(),
                "the palette file does not parse: unknown field `owner`, expected one of `palette`, `version`, `kinds` at line 5 column 1",
            ),
            (
                "    type: hunch",
                "    kind: hunch".into(),
                "the palette file does not parse: kinds[1]: unknown field `kind`, expected one of `label`, `shown_as`, `color`, `meaning`, `effect`, `type`, `relation`, `field` at line 16 column 5",
            ),
            (
                "color: teal",
                "color: pink".into(),
                "the palette file does not parse: kinds[0].color: unknown variant `pink`, expected one of `yellow`, `purple`, `blue`, `green`, `red`, `orange`, `teal` at line 8 column 12",
            ),
            (
                "effect: nothing",
                "effect: delete".into(),
                "the palette file does not parse: kinds[0].effect: unknown variant `delete`, expected one of `nothing`, `note`, `edge`, `field` at line 10 column 13",
            ),
            // The name.
            ("palette: lab-notes", "palette: ''".into(), name),
            ("palette: lab-notes", "palette: 1ab".into(), name),
            ("palette: lab-notes", "palette: -lab".into(), name),
            ("palette: lab-notes", "palette: Lab".into(), name),
            ("palette: lab-notes", "palette: lab_notes".into(), name),
            ("palette: lab-notes\n", long("palette", 65), name),
            // The version.
            (
                "version: 1",
                "version: 0".into(),
                "a palette version is a whole number from 1",
            ),
            // The label.
            ("label: hunch", "label: ''".into(), label),
            ("label: hunch", "label: 1hunch".into(), label),
            ("label: hunch", "label: _hunch".into(), label),
            ("label: hunch", "label: Hunch".into(), label),
            ("label: hunch", "label: a-hunch".into(), label),
            ("label: hunch\n", long("label", 33), label),
            // Labels and colors differ.
            (
                "label: hunch",
                "label: keepsake".into(),
                "label 'keepsake' is there twice",
            ),
            (
                "color: blue",
                "color: teal".into(),
                "color 'teal' is on both 'keepsake' and 'rests_on'",
            ),
            // The two texts.
            ("shown_as: Hunch", "shown_as: ''".into(), shown_as),
            ("shown_as: Hunch", "shown_as: '  '".into(), shown_as),
            ("shown_as: Hunch", "shown_as: \"a\\tb\"".into(), shown_as),
            ("shown_as: Hunch\n", long("shown_as", 41), shown_as),
            // Bytes, not characters: 21 characters of two bytes each.
            (
                "shown_as: Hunch",
                format!("shown_as: {}", "é".repeat(21)),
                shown_as,
            ),
            ("meaning: A guess to test.", "meaning: ''".into(), meaning),
            ("meaning: A guess to test.", "meaning: ' '".into(), meaning),
            (
                "meaning: A guess to test.",
                "meaning: \"a\\nb\"".into(),
                meaning,
            ),
            ("meaning: A guess to test.\n", long("meaning", 301), meaning),
            // Only its own parameter.
            (
                "effect: nothing",
                "effect: nothing\n    type: a".into(),
                "kind 'keepsake': the effect 'nothing' takes no 'type'",
            ),
            (
                "    type: hunch",
                "    relation: a".into(),
                "kind 'hunch': the effect 'note' takes no 'relation'",
            ),
            (
                "    relation: rests_on",
                "    field: is".into(),
                "kind 'rests_on': the effect 'edge' takes no 'field'",
            ),
            (
                "effect: edge",
                "effect: field".into(),
                "kind 'rests_on': the effect 'field' takes no 'relation'",
            ),
            // A field kind names its list.
            (
                "effect: edge\n    relation: rests_on",
                "effect: field".into(),
                "kind 'rests_on': the effect 'field' names its list, is or is_not",
            ),
            // The short names.
            ("type: hunch", "type: ''".into(), note_type),
            ("type: hunch", "type: a guess".into(), note_type),
            ("type: hunch\n", long("type", 65), note_type),
            (
                "relation: rests_on",
                "relation: rests-on".into(),
                "kind 'rests_on': 'relation' is 1 to 64 lowercase letters, digits and underscores",
            ),
            // One kind that proposes nothing.
            (
                "effect: nothing",
                "effect: note".into(),
                "palette 'lab-notes' has no kind with the effect 'nothing'",
            ),
        ];
        for (from, to, expected) in cases {
            assert_eq!(refusal(&fourth_with(from, &to)), expected, "{to:?}");
        }
    }

    #[test]
    fn a_value_at_its_bound_passes() {
        for (from, key, bound) in [
            ("palette: lab-notes\n", "palette", 64),
            ("label: hunch\n", "label", 32),
            ("shown_as: Hunch\n", "shown_as", 40),
            ("meaning: A guess to test.\n", "meaning", 300),
            ("type: hunch\n", "type", 64),
            ("relation: rests_on\n", "relation", 64),
        ] {
            let yaml = fourth_with(from, &format!("{key}: {}\n", "a".repeat(bound)));
            assert!(parse(&yaml).is_ok(), "{key} of {bound} bytes");
        }
    }

    #[test]
    fn the_first_broken_rule_is_the_reason() {
        // The third kind breaks an earlier rule than the first kind does, so
        // the rules run in order over the whole palette, not kind by kind.
        let yaml = fourth_with("meaning: Kept for later.", "meaning: ''")
            .replace("label: rests_on", "label: Rests");
        assert_eq!(
            refusal(&yaml),
            "a label is 1 to 32 lowercase letters, digits and underscores, and starts with a letter: kind 3"
        );
    }

    #[test]
    fn a_palette_of_two_kinds_and_one_of_seven_pass() {
        for n in [2, 7] {
            assert_eq!(parse(&palette_of(n)).unwrap().kinds.len(), n);
        }
        for n in [1, 8] {
            assert_eq!(
                refusal(&palette_of(n)),
                format!("palette 'sized' holds {n} kinds, and a palette holds 2 to 7")
            );
        }
    }

    #[test]
    fn a_large_file_is_not_read_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("palette.yaml");
        let text = |result: Result<Palette, PaletteError>| match result {
            Err(PaletteError::Refused(text)) => text,
            other => panic!("not refused: {other:?}"),
        };

        // Not YAML and not UTF-8, so a read that went on to parse says so.
        std::fs::write(&path, vec![0xff; 1024 * 1024]).unwrap();
        assert_eq!(
            text(read_file(&path)),
            "the palette file is over 65536 bytes"
        );

        // The refusal alone does not show where the read stopped. The source
        // says how much was taken from it.
        let size = 1024 * 1024;
        let mut source = std::io::repeat(b'#').take(size);
        assert!(read_bounded(&mut source).is_err());
        assert_eq!(size - source.limit(), MAX_FILE_BYTES + 1);

        // The bound itself passes and one byte more does not.
        let mut padded = format!("{FOURTH}#");
        padded.push_str(&"x".repeat(MAX_FILE_BYTES as usize - padded.len()));
        std::fs::write(&path, &padded).unwrap();
        assert_eq!(read_file(&path).unwrap(), parse(FOURTH).unwrap());
        padded.push('x');
        std::fs::write(&path, &padded).unwrap();
        assert_eq!(
            text(read_file(&path)),
            "the palette file is over 65536 bytes"
        );

        assert_eq!(
            text(read_file(dir.path())),
            format!("{} is not a regular file", dir.path().display())
        );
        let fifo = dir.path().join("fifo");
        assert_eq!(
            text(read_fifo(&fifo)),
            format!("{} is not a regular file", fifo.display())
        );
    }

    /// Make a FIFO at `path` and read it as a palette, in a thread, so a read
    /// that waits for a writer fails the test and does not hang it.
    fn read_fifo(path: &Path) -> Result<Palette, PaletteError> {
        let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let (send, receive) = std::sync::mpsc::channel();
        let owned = path.to_path_buf();
        std::thread::spawn(move || send.send(read_file(&owned)));
        receive
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("reading a FIFO blocked")
    }

    #[test]
    fn a_file_that_is_not_there_or_not_text_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("palette.yaml");
        assert!(matches!(read_file(&path), Err(PaletteError::Io(_))));
        std::fs::write(&path, b"palette: \xff").unwrap();
        let error = read_file(&path).unwrap_err();
        assert!(matches!(error, PaletteError::Refused(_)), "{error:?}");
        assert!(
            error
                .to_string()
                .starts_with("the palette file does not parse: "),
            "{error}"
        );
    }

    #[test]
    fn a_symlink_to_a_palette_file_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let (path, link) = (dir.path().join("palette.yaml"), dir.path().join("link"));
        std::fs::write(&path, FOURTH).unwrap();
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert_eq!(read_file(&link).unwrap(), parse(FOURTH).unwrap());
    }

    #[test]
    fn a_label_nobody_knows_passes() {
        let palette = parse(FOURTH).unwrap();
        let labels: Vec<_> = palette.kinds.iter().map(|k| k.label.as_str()).collect();
        assert_eq!(labels, ["keepsake", "hunch", "rests_on"]);
    }

    #[test]
    fn a_palette_reads_back_as_it_was_written() {
        for yaml in [GRAPH_RELATION, READING, CONTENT_KIND, FOURTH] {
            let palette = parse(yaml).unwrap();
            let json = serde_json::to_value(&palette).unwrap();
            // A parameter that a kind does not have is left out, not null.
            assert!(!json.to_string().contains("null"), "{json}");
            assert_eq!(serde_json::from_value::<Palette>(json).unwrap(), palette);
        }
    }

    #[test]
    fn a_name_in_a_refusal_is_the_name_in_the_file() {
        use Color::*;
        for color in [Yellow, Purple, Blue, Green, Red, Orange, Teal] {
            assert_eq!(serde_json::to_value(color).unwrap(), color.as_str());
        }
        for effect in [Effect::Nothing, Effect::Note, Effect::Edge, Effect::Field] {
            assert_eq!(serde_json::to_value(effect).unwrap(), effect.as_str());
        }
    }
}

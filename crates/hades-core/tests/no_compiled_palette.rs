//! A palette is data, so no source file names one that ships (g10, s52).
//! Without this, a page or a command could come to depend on a shipped palette
//! and draw or commit nothing for one that a user wrote.
use std::path::{Path, PathBuf};

/// The one file that may name them: it embeds them for a new database.
const SEEDS: &str = "crates/hades-cli/src/commands/user_add.rs";
/// A test module in a file of its own, so no `#[cfg(test)]` is in it.
const TEST_FILE: &str = "mcp_protocol_tests.rs";

fn entries(folder: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(folder)
        .unwrap_or_else(|e| panic!("{}: {e}", folder.display()))
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    paths
}

fn has_extension(path: &Path, wanted: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| wanted.contains(&e))
}

fn rust_files(folder: &Path, found: &mut Vec<PathBuf>) {
    for path in entries(folder) {
        if path.is_dir() {
            rust_files(&path, found);
        } else if has_extension(&path, &["rs"]) {
            found.push(path);
        }
    }
}

/// Whether `line` opens an inline module, with any visibility.
fn opens_module(line: &str) -> bool {
    let line = line.trim();
    let line = match line.strip_prefix("pub") {
        Some(rest) if rest.starts_with('(') => rest.split_once(')').map_or("", |(_, rest)| rest),
        Some(rest) => rest,
        None => line,
    };
    line.trim_start().starts_with("mod ") && line.ends_with('{')
}

/// The lines of a Rust file that are not in an inline test module, with their
/// numbers from 1.
///
/// Only a `#[cfg(test)]` that opens an inline module leaves lines out. In this
/// repository the attribute also stands on imports, functions, fields and
/// `mod name;` lines, often near the top of a file, and production code follows
/// each of those. Production code follows some inline modules too, as in
/// `code/lsp/session.rs`, so the search goes on after the closing brace, which
/// rustfmt puts at the indentation of the attribute. A brace there inside a raw
/// string ends the module early, and then more is searched and not less.
fn production_lines(text: &str) -> Vec<(usize, &str)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut kept = Vec::new();
    let mut at = 0;
    while at < lines.len() {
        let line = lines[at];
        if line.trim() == "#[cfg(test)]" {
            // Other attributes may stand between it and the module.
            let item = lines[at + 1..]
                .iter()
                .position(|l| !l.trim().starts_with("#["))
                .map(|n| at + 1 + n);
            if let Some(item) = item.filter(|&n| opens_module(lines[n])) {
                let indent = &line[..line.len() - line.trim_start().len()];
                let end = format!("{indent}}}");
                at = lines[item..]
                    .iter()
                    .position(|l| *l == end)
                    .map_or(lines.len(), |n| item + n + 1);
                continue;
            }
        }
        kept.push((at + 1, line));
        at += 1;
    }
    kept
}

#[test]
fn only_an_inline_test_module_is_left_out() {
    let source = "\
#[cfg(test)]
use a::B;
#[cfg(test)]
mod in_a_file;
#[cfg(test)]
fn helper() {
}
fn first() {}
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod testing {
    fn left_out() {}
}
fn second() {}
impl X {
    #[cfg(test)]
    mod tests {
        fn left_out() {}
    }
    fn third() {}
}
#[cfg(test)]
mod tests {
    fn left_out() {}
}";
    let kept = production_lines(source);
    assert!(kept.iter().all(|(_, line)| !line.contains("left_out")));
    for (number, line) in [
        (2, "use a::B;"),
        (4, "mod in_a_file;"),
        (8, "fn first() {}"),
        (14, "fn second() {}"),
        (20, "    fn third() {}"),
    ] {
        assert!(kept.contains(&(number, line)), "{line}: {kept:?}");
    }
}

/// The labels are not searched: `mark`, `new` and `question` are common words.
/// `fixtures/palette_fourth.yaml` is the proof for those, because it works and
/// no code holds its words.
#[test]
fn no_source_names_a_palette() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let palettes: Vec<(String, String)> = entries(&root.join("config/palettes"))
        .into_iter()
        .filter(|path| has_extension(path, &["yaml", "yml"]))
        .map(|path| {
            let palette = hades_core::palette::parse(&std::fs::read_to_string(&path).unwrap());
            let file = path.file_name().unwrap().to_str().unwrap().to_string();
            (palette.unwrap().palette, file)
        })
        .collect();
    assert!(palettes.len() >= 3, "{palettes:?}");

    let mut files = Vec::new();
    for member in entries(&root.join("crates")) {
        if member.join("src").is_dir() {
            rust_files(&member.join("src"), &mut files);
        }
    }
    files.retain(|path| !path.ends_with(TEST_FILE));
    // Not its folders: `tests` holds tests, and `vendor` other people's code.
    let web = entries(&root.join("crates/hades-frontend/web"));
    files.extend(
        web.into_iter()
            .filter(|path| path.is_file() && has_extension(path, &["js", "html", "css"])),
    );
    // So a wrong path cannot make this pass.
    assert!(files.len() > 50, "only {} files searched", files.len());

    let seeds: Vec<String> = palettes
        .iter()
        .map(|(_, file)| format!("include_str!(\"../../../../config/palettes/{file}\"),"))
        .collect();
    let mut seeded = 0;
    let mut named = Vec::new();
    for path in &files {
        let shown = path.strip_prefix(&root).unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        let lines = if has_extension(path, &["rs"]) {
            production_lines(&text)
        } else {
            text.lines().enumerate().map(|(n, l)| (n + 1, l)).collect()
        };
        for (number, line) in lines {
            if !palettes.iter().any(|(name, _)| line.contains(name)) {
                continue;
            }
            if shown == Path::new(SEEDS) && seeds.iter().any(|seed| seed == line.trim()) {
                seeded += 1;
            } else {
                named.push(format!("{}:{number}: {}", shown.display(), line.trim()));
            }
        }
    }
    assert!(
        named.is_empty(),
        "a source file names a shipped palette:\n{}",
        named.join("\n")
    );
    // The search does see a name where one is.
    assert_eq!(seeded, 3, "the seeds of a new database in {SEEDS}");
}

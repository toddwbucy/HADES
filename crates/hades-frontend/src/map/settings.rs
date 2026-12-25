//! The user's settings for the map (g13 step 1). They stay on the machine,
//! because they decide what leaves it.

use std::io::ErrorKind;
use std::path::Path;

use anyhow::Context;
use serde::Deserialize;

use super::read_configured;

/// Folders by their path below the home folder, with `/` between the parts.
///
/// `private` wins over `closed`, and `closed` wins over `open`.
///
/// In the file an entry is a literal path, not a pattern, and nothing in it is
/// expanded:
/// - A name that holds one of `* ? [ ] { }` is written with a backslash before
///   that character, as in `\[old\]`. So is a `$` at the start, and a first
///   part that is only `~`. A backslash itself is written as `\\`.
/// - The same characters without the backslash stop the run, so `~/Secret`,
///   `$HOME/Secret` and `Secret*` do. A backslash before any other character
///   does too.
/// - Each entry of `private` and `closed` must name a folder that is there, by
///   its real path and in the exact letters it has on disk. If not, the run
///   stops. An entry for a folder that was deleted must be taken out.
///
/// The fields hold the paths with those backslashes taken out.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Hidden folders to map all the same.
    pub open: Vec<String>,
    /// Folders to record as closed, with nothing from inside.
    pub closed: Vec<String>,
    /// Folders that leave no trace, not even their name.
    pub private: Vec<String>,
}

/// Reads the settings file, or gives the empty settings when none is named.
///
/// Every doubt is an error, so the run stops before anything is sent: a file
/// read wrongly could send the name of a folder that the user marked private.
///
/// An error names the entry it is about. That text goes to the user's own
/// screen and never into a request.
pub fn load_settings(path: Option<&Path>) -> anyhow::Result<Settings> {
    let Some(path) = path else {
        return Ok(Settings::default());
    };
    let at = path.display();
    let bytes = read_configured(path)
        .context("the settings file")?
        .with_context(|| format!("the settings file {at} is missing"))?;
    let text = String::from_utf8(bytes)
        .ok()
        .with_context(|| format!("the settings file {at} is not UTF-8 text"))?;
    // An `Option`, so that a file with only comments gives the empty settings.
    let mut settings = match serde_yaml::from_str::<Option<Settings>>(&text) {
        Ok(settings) => settings.unwrap_or_default(),
        Err(error) => {
            let line = error.location().map_or(String::new(), |place| {
                format!(" near line {}", place.line())
            });
            anyhow::bail!(
                "the settings file {at} does not parse{line}: it holds the lists \
                 open, closed and private, and nothing else"
            );
        }
    };
    for (list, entries) in [
        ("open", &mut settings.open),
        ("closed", &mut settings.closed),
        ("private", &mut settings.private),
    ] {
        for (index, entry) in entries.iter_mut().enumerate() {
            *entry = literal_path(entry).with_context(|| {
                let number = index + 1;
                format!("the settings file {at}: entry {number} of {list} ('{entry}')")
            })?;
        }
    }
    Ok(settings)
}

/// The path that one entry names, with its backslashes taken out.
///
/// What a shell or a pattern would expand is refused. Taken as it stands, it
/// would match no folder, and the folder the user meant would be sent.
fn literal_path(entry: &str) -> anyhow::Result<String> {
    let entry = entry.strip_suffix('/').unwrap_or(entry);
    anyhow::ensure!(
        entry != "~" && !entry.starts_with("~/") && !entry.starts_with('$'),
        "a path starts below the home folder, as in Documents/letters. A name that \
         begins with ~ or $ is written with a backslash before it"
    );
    let mut path = String::new();
    let mut characters = entry.chars();
    while let Some(character) = characters.next() {
        if character == '\\' {
            let escaped = characters
                .next()
                .filter(|next| matches!(next, '\\' | '~' | '$') || PATTERN.contains(next));
            path.push(escaped.context(
                "a backslash stands only before one of \\ ~ $ * ? [ ] { }. A backslash \
                 in a name is written as two",
            )?);
            continue;
        }
        anyhow::ensure!(
            !PATTERN.contains(&character),
            "the lists hold no patterns. In a name, {character} is written with a \
             backslash before it"
        );
        path.push(character);
    }
    anyhow::ensure!(
        path.split('/').all(|part| !matches!(part, "" | "." | "..")),
        "it is not a path below the home folder, such as Documents/letters"
    );
    Ok(path)
}

/// Characters that patterns use.
const PATTERN: &[char] = &['*', '?', '[', ']', '{', '}'];

/// A path as an entry must write it, for a message.
fn written(path: &str) -> String {
    let mut entry = String::new();
    if path == "~" || path.starts_with("~/") || path.starts_with('$') {
        entry.push('\\');
    }
    for character in path.chars() {
        if character == '\\' || PATTERN.contains(&character) {
            entry.push('\\');
        }
        entry.push(character);
    }
    entry
}

impl Settings {
    /// Makes sure that each private and closed entry names a real folder below
    /// `root`, which is one a walk can meet.
    ///
    /// An entry that names none hides nothing: it can be misspelled, or be in
    /// another Unicode form than the name on disk. So the run stops. The cost
    /// is that a folder which was deleted must be taken off its list.
    ///
    /// An open entry is not checked, because one that names nothing opens
    /// nothing.
    pub(super) fn check_folders(&self, root: &Path) -> anyhow::Result<()> {
        for (list, entries) in [("closed", &self.closed), ("private", &self.private)] {
            for (index, entry) in entries.iter().enumerate() {
                real_folder(root, entry).with_context(|| {
                    let (number, entry) = (index + 1, written(entry));
                    format!("the settings: entry {number} of {list} ('{entry}')")
                })?;
            }
        }
        Ok(())
    }
}

/// Follows `path` from `root`, part by part. No link is taken, because the
/// walk takes none and would meet the folder under its real path.
fn real_folder(root: &Path, path: &str) -> anyhow::Result<()> {
    let mut at = root.to_path_buf();
    for part in path.split('/') {
        at.push(part);
        let meta = match at.symlink_metadata() {
            Ok(meta) => meta,
            Err(error) if error.kind() == ErrorKind::NotFound => anyhow::bail!(
                "'{part}' is not there. Correct the entry, or take it off the list if \
                 the folder is gone"
            ),
            Err(error) => return Err(error).with_context(|| format!("'{part}' cannot be read")),
        };
        anyhow::ensure!(
            !meta.is_symlink(),
            "'{part}' is a link. The entry must name the real folder"
        );
        anyhow::ensure!(meta.is_dir(), "'{part}' is not a folder");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::MAX_READ;
    use super::super::testing::{in_time, make_pipe};
    use super::*;

    fn load(text: &str) -> anyhow::Result<Settings> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("map.yaml");
        std::fs::write(&path, text).unwrap();
        load_settings(Some(&path))
    }

    #[test]
    fn no_settings_file_gives_the_empty_settings() {
        let settings = load_settings(None).unwrap();
        assert!(settings.open.is_empty());
        assert!(settings.closed.is_empty());
        assert!(settings.private.is_empty());
        // A template with every line commented out asks for nothing either.
        assert!(load("# open: [.config]\n").unwrap().open.is_empty());
    }

    #[test]
    fn a_settings_file_gives_its_three_lists() {
        let settings =
            load("open: [.config/app]\nclosed: [big/data]\nprivate: [diary/]\n").unwrap();
        assert_eq!(settings.open, [".config/app"]);
        assert_eq!(settings.closed, ["big/data"]);
        // Kept with its slash, the entry would match no folder and the name
        // would leave the machine.
        assert_eq!(settings.private, ["diary"]);
    }

    #[test]
    fn a_bad_settings_file_stops_the_run() {
        for text in [
            "privat: [diary]\n",
            "private: diary\n",
            "private: [diary\n",
            "closed: [a/../b]\n",
            "private: [../diary]\n",
            "private: [/diary]\n",
            "private: [./diary]\n",
            "private: [a//diary]\n",
            "private: ['']\n",
            "private: [/]\n",
        ] {
            assert!(load(text).is_err(), "accepted {text:?}");
        }
        let dir = tempfile::tempdir().unwrap();
        assert!(load_settings(Some(&dir.path().join("missing.yaml"))).is_err());
        assert!(load_settings(Some(dir.path())).is_err());
    }

    #[test]
    fn an_entry_that_a_shell_would_expand_stops_the_run() {
        for entry in [
            "~/Secret",
            "~",
            "$HOME/Secret",
            "Secret*",
            "Secre?",
            "[Ss]ecret",
            "{a,b}",
            r"a\b",
            r"Secret\",
        ] {
            for list in ["open", "closed", "private"] {
                let error = load(&format!("{list}: [fine, '{entry}']\n"))
                    .expect_err(&format!("accepted {entry} under {list}"));
                let error = format!("{error:#}");
                let place = format!("entry 2 of {list} ('{entry}')");
                assert!(error.contains(&place), "{error}");
            }
        }
    }

    #[test]
    fn a_backslash_gives_the_character_after_it() {
        let text = r"private: ['\[old\]', '\~', '\$x/a\*\?', '\{b\}\\', 'a~$']";
        let settings = load(text).unwrap();
        assert_eq!(settings.private, ["[old]", "~", "$x/a*?", r"{b}\", "a~$"]);
    }

    #[test]
    fn a_settings_file_over_the_limit_stops_the_run() {
        let limit = usize::try_from(MAX_READ).unwrap();
        assert!(load(&"#".repeat(limit)).is_ok());
        assert!(load(&"#".repeat(limit + 1)).is_err());
    }

    #[test]
    fn a_pipe_as_the_settings_file_stops_the_run_and_does_not_hang() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("map.yaml");
        make_pipe(&path);
        assert!(in_time(move || load_settings(Some(&path)).is_err()));
    }

    #[test]
    fn a_settings_file_named_through_a_link_is_read() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("real"), "private: [diary]\n").unwrap();
        let link = dir.path().join("map.yaml");
        std::os::unix::fs::symlink("real", &link).unwrap();
        assert_eq!(load_settings(Some(&link)).unwrap().private, ["diary"]);
    }
}

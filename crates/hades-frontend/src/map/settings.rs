//! The user's settings for the map (g13 step 1). They stay on the machine,
//! because they decide what leaves it.

use std::path::Path;

use anyhow::Context;
use serde::Deserialize;

/// Folders by their path below the home folder, with `/` between the parts.
///
/// `private` wins over `closed`, and `closed` wins over `open`.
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
/// For the same reason no error repeats text from the file.
pub fn load_settings(path: Option<&Path>) -> anyhow::Result<Settings> {
    let Some(path) = path else {
        return Ok(Settings::default());
    };
    let at = path.display();
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("the settings file {at} cannot be read"))?;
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
            if entry.ends_with('/') {
                entry.pop();
            }
            // An empty part or a `.` would match no folder, and a private
            // folder spelled that way would be sent.
            anyhow::ensure!(
                entry
                    .split('/')
                    .all(|part| !matches!(part, "" | "." | "..")),
                "the settings file {at}: entry {} of {list} is not a path below the \
                 home folder, such as Documents/letters",
                index + 1
            );
        }
    }
    Ok(settings)
}

#[cfg(test)]
mod tests {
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
    fn an_error_does_not_repeat_a_name_from_the_file() {
        for text in ["private: diary\n", "private: [../diary]\n"] {
            let text = format!("{:#}", load(text).unwrap_err());
            assert!(!text.contains("diary"), "{text}");
        }
    }
}

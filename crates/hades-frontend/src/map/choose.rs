//! Choosing which folders and files of the map are read (g13 step 2).
//!
//! A path is turned into the key of its row on this machine, from the stored map,
//! and only the key is sent. The path itself could name a private folder.

use std::path::{Component, Path};

use anyhow::Context;
use serde_json::{Value, json};

use super::report::plain;
use super::run::{MapBackend, read_whole_map};
use super::settings::{Place, Settings};
use super::wire::key_at;
use super::wire::{ROOT_KEY, RowKind};

/// What the person asked for, on the folders and files that they named.
#[derive(Debug, Default)]
pub(crate) struct Choosing {
    pub(crate) exclude: bool,
    pub(crate) patterns: Vec<String>,
    /// Take both rules off each path.
    pub(crate) remove: bool,
}

/// The parts of `path` below `root`, by text alone. It opens nothing and follows no
/// link.
pub(crate) fn names_below(root: &Path, cwd: &Path, path: &Path) -> anyhow::Result<Vec<String>> {
    anyhow::ensure!(
        !path.components().any(|part| part == Component::ParentDir),
        "it holds '..'. Name it without that"
    );
    // An absolute path replaces the folder it is joined to.
    let whole = cwd.join(path);
    let below = whole
        .strip_prefix(root)
        .ok()
        .context("it is not in the mapped folder")?;
    let names = below.components().map(|part| match part {
        Component::Normal(name) => name.to_str().context("its name is not UTF-8"),
        _ => anyhow::bail!("it is not a path below the mapped folder"),
    });
    names.map(|name| Ok(name?.to_owned())).collect()
}

/// Whether the settings keep this place, or a folder above it, off the map
/// altogether.
fn is_private(settings: &Settings, names: &[String]) -> bool {
    (1..=names.len()).any(|end| settings.private.contains(&names[..end].join("/")))
}

/// Sets, removes or, with no path, lists choices, and gives the endpoint's answer:
/// the choices that are held after it.
///
/// `paths` are the names of each place below the mapped folder. Nothing is sent
/// when one of them is refused. An error names a private place by its number alone.
pub(crate) async fn choose<B: MapBackend>(
    backend: &B,
    settings: &Settings,
    paths: &[Vec<String>],
    asked: &Choosing,
) -> anyhow::Result<Value> {
    let mut arguments = json!({});
    if !paths.is_empty() {
        let stored = read_whole_map(backend).await?;
        let mut places = Vec::new();
        for (names, number) in paths.iter().zip(1..) {
            let private = is_private(settings, names);
            // A folder that is only the way holds nothing that could be read, and a
            // choice on the home folder would cover every mark.
            let mut unmarked = settings.place(&names.join("/")) != Place::On;
            // Known by identity, so also under another name.
            let mut at = ROOT_KEY;
            let way = names.iter().map_while(|name| {
                let row = stored
                    .rows
                    .iter()
                    .find(|row| row.present && row.parent == at && row.name == *name)?;
                at = &row.key;
                let identity = row.dev.parse().ok().zip(row.ino.parse().ok());
                Some((row.kind, name.as_str(), identity))
            });
            let way: Vec<_> = way.collect();
            // A file is read only from a folder that has its mark, also when
            // `mapped` names the file itself.
            let last = way.get(names.len().wrapping_sub(1));
            if last.is_some_and(|(kind, ..)| *kind == RowKind::File) {
                unmarked |= settings.place(&names[..names.len() - 1].join("/")) != Place::On;
            }
            let folders = way
                .into_iter()
                .filter(|(kind, ..)| *kind == RowKind::Folder);
            let held = settings.key_place(folders.map(|(_, name, known)| (name, known)));
            anyhow::ensure!(
                asked.remove || held != Place::Off,
                "path {number} holds keys, so it cannot be chosen"
            );
            // One that was chosen before it became private, or lost its mark, can
            // still be taken back.
            anyhow::ensure!(
                asked.remove || !private,
                "path {number} is private in your settings, so it cannot be chosen"
            );
            anyhow::ensure!(
                asked.remove || !unmarked,
                "path {number} has no mark in your settings, so it cannot be chosen"
            );
            let key = key_at(&stored, names).with_context(|| {
                if private {
                    format!("path {number} is private in your settings, and not in the map")
                } else if unmarked {
                    format!("path {number} has no mark in your settings, and is not in the map")
                } else {
                    format!(
                        "'{}' is not in the stored map. Run `hades-viewer map` first, or look \
                         whether it is hidden, ignored or in a closed folder",
                        plain(&names.join("/"))
                    )
                }
            })?;
            let mut place = json!({"node": key});
            if !asked.remove {
                place["rule"] = json!(if asked.exclude { "exclude" } else { "include" });
                if !asked.patterns.is_empty() {
                    place["patterns"] = json!(asked.patterns);
                }
            }
            places.push(place);
        }
        arguments[if asked.remove { "remove" } else { "set" }] = json!(places);
    }
    backend.choose(arguments).await.context("home_choose")
}

#[cfg(test)]
mod tests {
    use super::super::run::tests::{InMemory, map};
    use super::super::testing::put;
    use super::super::wire::ROOT_KEY;
    use super::*;

    fn names(path: &str) -> Vec<String> {
        path.split('/').map(str::to_owned).collect()
    }

    async fn mapped() -> (tempfile::TempDir, InMemory) {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "caf\u{e9} projects/my notes.md", "x");
        put(dir.path(), "Papers/a.pdf", "x");
        put(dir.path(), "Papers/deep/a.pdf", "x");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        (dir, backend)
    }

    #[test]
    fn a_path_becomes_names_below_the_root() {
        let below = |cwd: &str, path: &str| {
            names_below(Path::new("/home/reader"), Path::new(cwd), Path::new(path)).unwrap()
        };
        assert_eq!(below("/", "/home/reader/a b/c"), ["a b", "c"]);
        assert_eq!(below("/home/reader/a b", "./c/"), ["a b", "c"]);
        assert_eq!(below("/home/reader/a", "."), ["a"]);
        assert!(below("/home/reader", ".").is_empty());
        assert!(below("/etc", "/home/reader/").is_empty());
    }

    #[test]
    fn a_path_outside_the_root_or_with_dots_is_refused() {
        use std::os::unix::ffi::OsStrExt;
        let refused = |cwd: &str, path: &Path| {
            let root = Path::new("/home/reader");
            names_below(root, Path::new(cwd), path).unwrap_err();
        };
        refused("/home/reader", Path::new("/etc/passwd"));
        refused("/etc", Path::new("passwd"));
        refused("/home/reader", Path::new("/home/reader2/a"));
        refused("/home/reader/a", Path::new("../b"));
        refused("/home/reader", Path::new("/home/reader/a/../b"));
        let bytes = std::ffi::OsStr::from_bytes(b"a\xff");
        refused("/home/reader", Path::new(bytes));
    }

    #[tokio::test]
    async fn a_choice_is_sent_by_key_and_the_path_never_leaves() {
        let (_dir, backend) = mapped().await;
        let paths = [
            names("caf\u{e9} projects"),
            names("Papers/deep/a.pdf"),
            vec![],
        ];
        let asked = Choosing {
            patterns: vec!["*.pdf".into(), "*.md".into()],
            ..Choosing::default()
        };
        choose(&backend, &Settings::default(), &paths, &asked)
            .await
            .unwrap();
        let sent = backend.chooses.borrow().clone();
        let keys = [
            backend.model.borrow().key("caf\u{e9} projects"),
            backend.model.borrow().key("Papers/deep/a.pdf"),
            ROOT_KEY.to_owned(),
        ];
        let set = keys
            .clone()
            .map(|key| json!({"node": key, "rule": "include", "patterns": ["*.pdf", "*.md"]}));
        assert_eq!(sent, [json!({"set": set})]);
        // The fields are the fixture's own.
        let call: Value = serde_json::from_str(include_str!(
            "../../../hades-core/testdata/home/choose_call.json"
        ))
        .unwrap();
        let fields =
            |value: &Value| -> Vec<String> { value.as_object().unwrap().keys().cloned().collect() };
        assert_eq!(fields(&sent[0]["set"][0]), fields(&call["set"][0]));

        backend.chooses.borrow_mut().clear();
        let exclude = Choosing {
            exclude: true,
            ..Choosing::default()
        };
        choose(&backend, &Settings::default(), &paths[1..2], &exclude)
            .await
            .unwrap();
        let sent = backend.chooses.borrow().clone();
        assert_eq!(
            sent,
            [json!({"set": [{"node": keys[1], "rule": "exclude"}]})]
        );
        assert_eq!(fields(&sent[0]["set"][0]), fields(&call["set"][1]));

        for body in backend.bodies() {
            let body = body.to_string();
            assert!(
                !body.contains("projects") || body.contains("\"op\""),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn a_path_that_is_not_mapped_sends_nothing() {
        let (_dir, backend) = mapped().await;
        let paths = [names("Papers/a.pdf"), names("Papers/b.pdf")];
        let error = choose(&backend, &Settings::default(), &paths, &Choosing::default())
            .await
            .unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("'Papers/b.pdf' is not in the stored map"),
            "{error}"
        );
        assert!(backend.chooses.borrow().is_empty());
    }

    /// Made private after it was mapped, and not mapped since.
    #[tokio::test]
    async fn a_private_path_cannot_be_chosen_and_its_name_is_not_told() {
        let (_dir, backend) = mapped().await;
        let settings = Settings {
            private: vec!["Papers/deep".into()],
            ..Settings::default()
        };
        for path in ["Papers/deep", "Papers/deep/a.pdf", "Papers/deep/no.pdf"] {
            let paths = [names(path)];
            let error = choose(&backend, &settings, &paths, &Choosing::default())
                .await
                .unwrap_err();
            let error = format!("{error:#}");
            assert!(error.contains("path 1 is private"), "{error}");
            assert!(!error.contains("deep"), "{error}");
        }
        assert!(backend.chooses.borrow().is_empty());

        let remove = Choosing {
            remove: true,
            ..Choosing::default()
        };
        let error = choose(&backend, &settings, &[names("Papers/deep/no.pdf")], &remove)
            .await
            .unwrap_err();
        assert!(!format!("{error:#}").contains("deep"), "{error:#}");
        choose(&backend, &settings, &[names("Papers/deep")], &remove)
            .await
            .unwrap();
        assert_eq!(backend.chooses.borrow().len(), 1);
    }

    #[tokio::test]
    async fn no_path_lists_the_choices_and_sets_none() {
        let backend = InMemory::new();
        let reply = choose(&backend, &Settings::default(), &[], &Choosing::default())
            .await
            .unwrap();
        assert!(reply["choices"].is_array(), "{reply}");
        assert_eq!(*backend.chooses.borrow(), [json!({})]);
        assert!(backend.lists.borrow().is_empty());
    }

    #[tokio::test]
    async fn remove_takes_both_rules() {
        let (_dir, backend) = mapped().await;
        let remove = Choosing {
            remove: true,
            ..Choosing::default()
        };
        choose(
            &backend,
            &Settings::default(),
            &[names("Papers/a.pdf")],
            &remove,
        )
        .await
        .unwrap();
        let key = backend.model.borrow().key("Papers/a.pdf");
        assert_eq!(
            *backend.chooses.borrow(),
            [json!({"remove": [{"node": key}]})]
        );
    }

    #[tokio::test]
    async fn a_place_without_a_mark_is_refused_as_a_private_one_is() {
        let (_dir, backend) = mapped().await;
        let settings = Settings {
            mapped: Some(vec!["Papers".into()]),
            not_mapped: vec!["Papers/deep".into()],
            ..Settings::default()
        };
        for path in [
            "Papers/deep",
            "Papers/deep/a.pdf",
            "caf\u{e9} projects",
            "Papers/.no",
        ] {
            let paths = [names(path)];
            let asked = Choosing::default();
            let error = choose(&backend, &settings, &paths, &asked).await;
            let error = format!("{:#}", error.unwrap_err());
            assert!(error.contains("path 1 has no mark"), "{error}");
            assert!(!error.contains(path), "{error}");
        }
        assert!(backend.chooses.borrow().is_empty());
        // A choice from before it lost its mark can still be taken back.
        let remove = Choosing {
            remove: true,
            ..Choosing::default()
        };
        let paths = [names("Papers/deep")];
        choose(&backend, &settings, &paths, &remove).await.unwrap();
        let paths = [names("Papers/a.pdf"), names("Papers")];
        let asked = Choosing::default();
        choose(&backend, &settings, &paths, &asked).await.unwrap();
    }

    /// Nothing is read of a folder that is only the way, and a choice on the home
    /// folder would cover every mark.
    #[tokio::test]
    async fn a_folder_on_the_way_cannot_be_chosen() {
        let (_dir, backend) = mapped().await;
        let settings = Settings {
            mapped: Some(vec!["Papers/deep".into()]),
            ..Settings::default()
        };
        for paths in [[names("Papers")], [Vec::new()]] {
            let asked = Choosing::default();
            let error = choose(&backend, &settings, &paths, &asked).await;
            let error = format!("{:#}", error.unwrap_err());
            assert!(error.contains("path 1 has no mark"), "{error}");
        }
        assert!(backend.chooses.borrow().is_empty());
        let asked = Choosing::default();
        let paths = [names("Papers/deep")];
        choose(&backend, &settings, &paths, &asked).await.unwrap();
    }

    /// Mapped before it turned out to hold keys.
    #[tokio::test]
    async fn a_folder_with_the_identity_of_a_key_folder_cannot_be_chosen() {
        let (dir, backend) = mapped().await;
        std::os::unix::fs::symlink("Papers/deep", dir.path().join(".ssh")).unwrap();
        let settings = Settings {
            mapped: Some(vec!["Papers".into()]),
            ..Settings::default()
        };
        let marked = settings.check_folders(dir.path()).unwrap();
        let settings = settings.with_marked(&marked);
        for path in ["Papers/deep", "Papers/deep/a.pdf"] {
            let paths = [names(path)];
            let error = choose(&backend, &settings, &paths, &Choosing::default()).await;
            let error = format!("{:#}", error.unwrap_err());
            assert!(error.contains("path 1 holds keys"), "{error}");
            assert!(!error.contains("deep"), "{error}");
        }
        assert!(backend.chooses.borrow().is_empty());
        let paths = [names("Papers/a.pdf")];
        choose(&backend, &settings, &paths, &Choosing::default())
            .await
            .unwrap();
    }

    /// An entry of `mapped` that names a file gives nothing that could be read.
    #[tokio::test]
    async fn a_file_that_mapped_names_in_a_folder_without_a_mark_cannot_be_chosen() {
        let (_dir, backend) = mapped().await;
        let settings = Settings {
            mapped: Some(vec!["Papers/deep".into(), "Papers/a.pdf".into()]),
            ..Settings::default()
        };
        let paths = [names("Papers/a.pdf")];
        let error = choose(&backend, &settings, &paths, &Choosing::default()).await;
        let error = format!("{:#}", error.unwrap_err());
        assert!(error.contains("path 1 has no mark"), "{error}");
        assert!(backend.chooses.borrow().is_empty());
    }
}

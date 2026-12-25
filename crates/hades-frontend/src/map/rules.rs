//! The ignore rules of the map (g13 step 1): how the text of a rule file is
//! read, where git's global file is, and what the rules say of one entry.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::Context;
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};

use super::read_configured;

/// The rules of one ignore file.
pub(super) struct Rules {
    pub(super) matcher: Gitignore,
    /// How many of its lines did not parse.
    pub(super) left_out: u64,
}

impl Rules {
    pub(super) fn none() -> Self {
        Self {
            matcher: Gitignore::empty(),
            left_out: 0,
        }
    }
}

/// The rules of git's global ignore file, found from the values of `HOME` and
/// `XDG_CONFIG_HOME`.
///
/// The lookup is the one of `ignore` 0.4.25 (`gitignore.rs:570`,
/// `gitconfig_excludes_path`): the file that `$HOME/.gitconfig` names, or else
/// the one that `$XDG_CONFIG_HOME/git/config` names, or else
/// `$XDG_CONFIG_HOME/git/ignore`. The crate leaves out a file that it cannot
/// read without a word. Here that stops the run, because the file decides what
/// leaves the machine. So does a config file that cannot be read: without it
/// nobody knows which ignore file git uses.
///
/// With no `HOME`, the crate asks the system for the home folder. Git does
/// not, and neither does this.
pub(super) fn global_rules(home: Option<&OsStr>, xdg: Option<&OsStr>) -> anyhow::Result<Rules> {
    let set = |value: Option<&OsStr>| value.filter(|value| !value.is_empty()).map(PathBuf::from);
    let home = set(home);
    let config = set(xdg).or_else(|| home.as_ref().map(|home| home.join(".config")));

    let mut found = None;
    let of_home = home.as_ref().map(|home| home.join(".gitconfig"));
    let of_xdg = config.as_ref().map(|config| config.join("git/config"));
    for path in [of_home, of_xdg].into_iter().flatten() {
        let text = read_configured(&path).context("git's configuration")?;
        found = text.and_then(|text| excludes_file(&text, home.as_deref()));
        if found.is_some() {
            break;
        }
    }
    let Some(path) = found.or_else(|| config.map(|config| config.join("git/ignore"))) else {
        return Ok(Rules::none());
    };
    match read_configured(&path).context("git's global ignore file")? {
        Some(text) => parse_rules(&text)
            .with_context(|| format!("git's global ignore file {}", path.display())),
        None => Ok(Rules::none()),
    }
}

/// The value of `excludesFile` in the text of a git config file.
///
/// It takes the lines that the crate takes (`gitignore.rs:628`,
/// `parse_excludes_file`): the first one with that key in any section, whose
/// value holds no space. A `~` stands for the home folder.
fn excludes_file(text: &[u8], home: Option<&Path>) -> Option<PathBuf> {
    let value = text
        .split(|byte| *byte == b'\n')
        .find_map(excludes_file_value)?;
    let value = std::str::from_utf8(value).ok()?;
    Some(match home {
        Some(home) => value.replace('~', &home.to_string_lossy()).into(),
        None => value.into(),
    })
}

fn excludes_file_value(line: &[u8]) -> Option<&[u8]> {
    const KEY: &[u8] = b"excludesfile";
    let (key, value) = line.trim_ascii().split_at_checked(KEY.len())?;
    if !key.eq_ignore_ascii_case(KEY) {
        return None;
    }
    let value = value.trim_ascii_start().strip_prefix(b"=")?.trim_ascii();
    let value = value.strip_prefix(b"\"").unwrap_or(value);
    let value = value.strip_suffix(b"\"").unwrap_or(value).trim_ascii();
    (!value.is_empty() && !value.iter().any(u8::is_ascii_whitespace)).then_some(value)
}

/// The ignore rules one folder adds to those above it.
pub(super) struct Level {
    pub(super) above: Option<Rc<Level>>,
    /// Where the part of a path that these rules match starts.
    pub(super) start: usize,
    /// Whether the folder is a repository. Git's rules from above end here.
    pub(super) repo: bool,
    pub(super) hadesignore: Gitignore,
    pub(super) ignore: Gitignore,
    pub(super) gitignore: Gitignore,
    pub(super) exclude: Gitignore,
}

/// Whether an ignore rule matches. The order is the one of `ignore`
/// 0.4.25, `matched_ignore` (`dir.rs:430`): the first kind of file that
/// decides, and in each kind the deepest folder that decides.
pub(super) fn ignored(global: &Gitignore, rules: Option<&Level>, rel: &str, is_dir: bool) -> bool {
    let mut decided = [None; 4];
    // Where the path below the nearest repository starts, once it is found.
    let mut repo = None;
    let mut next = rules;
    while let Some(level) = next {
        let below = &rel[level.start..];
        let [hadesignore, ignore, gitignore, exclude] = &mut decided;
        *hadesignore = hadesignore.or_else(|| decide(&level.hadesignore, below, is_dir));
        *ignore = ignore.or_else(|| decide(&level.ignore, below, is_dir));
        if repo.is_none() {
            *gitignore = gitignore.or_else(|| decide(&level.gitignore, below, is_dir));
            *exclude = exclude.or_else(|| decide(&level.exclude, below, is_dir));
        }
        if level.repo && repo.is_none() {
            repo = Some(level.start);
        }
        next = level.above.as_deref();
    }
    decided
        .into_iter()
        .flatten()
        .next()
        // The global file is git's, so it counts only in a repository, and
        // from the top of it. The crate matches it from the working
        // directory (`dir.rs:541`), where an anchored rule hides nothing.
        .or_else(|| decide(global, &rel[repo?..], is_dir))
        .unwrap_or(false)
}

/// Whether a repository holds the folder with these rules.
pub(super) fn in_repo(rules: Option<&Level>) -> bool {
    std::iter::successors(rules, |level| level.above.as_deref()).any(|level| level.repo)
}

/// The rules in the text of one ignore file. A line that does not parse is
/// counted, and the others stand.
///
/// The crate gets the lines and not the path. It would open the path a second
/// time, follow a link there, and wait on a pipe.
pub(super) fn parse_rules(bytes: &[u8]) -> anyhow::Result<Rules> {
    // Paths are matched below the folder, so the matcher needs no root.
    let mut builder = GitignoreBuilder::new("");
    let mut left_out = 0;
    let text = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    for line in text.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let parsed =
            std::str::from_utf8(line).is_ok_and(|line| builder.add_line(None, line).is_ok());
        if !parsed {
            left_out += 1;
        }
    }
    Ok(Rules {
        matcher: builder.build()?,
        left_out,
    })
}

/// What one set of rules says: ignore, let back in, or nothing.
fn decide(rules: &Gitignore, path: impl AsRef<Path>, is_dir: bool) -> Option<bool> {
    match rules.matched(path, is_dir) {
        Match::None => None,
        Match::Ignore(_) => Some(true),
        Match::Whitelist(_) => Some(false),
    }
}

#[cfg(test)]
mod tests {
    use super::super::MAX_READ;
    use super::super::testing::{Locked, is_superuser, put};
    use super::*;
    use std::fs;

    /// Whether git's global rules, looked up from these two folders, ignore a
    /// file named `x.tmp`.
    fn global_ignores(home: Option<&Path>, xdg: Option<&Path>) -> anyhow::Result<bool> {
        let rules = global_rules(home.map(Path::as_os_str), xdg.map(Path::as_os_str))?;
        Ok(decide(&rules.matcher, "x.tmp", false) == Some(true))
    }

    #[test]
    fn the_global_file_is_the_one_git_config_names() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        put(&home, "mine", "*.tmp\n");
        let mine = home.join("mine");
        for config in [
            "[core]\n\texcludesFile = ~/mine\n".to_owned(),
            "[user]\nname = x\n[core]\nEXCLUDESFILE=\"~/mine\"\r\n".to_owned(),
            format!("[core]\n  excludesfile = {}  \n", mine.display()),
        ] {
            put(&home, ".gitconfig", &config);
            assert!(global_ignores(Some(&home), None).unwrap(), "{config}");
        }
        // The file in the home folder decides before the other one is read.
        let xdg = dir.path().join("xdg");
        put(&xdg, "git/config", "excludesfile = /nowhere/at/all\n");
        assert!(global_ignores(Some(&home), Some(&xdg)).unwrap());
        fs::remove_file(home.join(".gitconfig")).unwrap();
        assert!(!global_ignores(Some(&home), Some(&xdg)).unwrap());
        put(&home, ".config/git/config", "excludesfile = ~/mine\n");
        assert!(global_ignores(Some(&home), None).unwrap());
    }

    #[test]
    fn the_global_file_has_a_default_place() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let xdg = dir.path().join("xdg");
        put(&home, ".gitconfig", "[user]\n\tname = x\n");
        put(&home, ".config/git/ignore", "*.tmp\n");
        put(&xdg, "git/ignore", "*.bak\n");
        assert!(global_ignores(Some(&home), None).unwrap());
        assert!(global_ignores(Some(&home), Some(Path::new(""))).unwrap());
        assert!(!global_ignores(Some(&home), Some(&xdg)).unwrap());
    }

    #[test]
    fn no_global_file_gives_no_rules() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!global_ignores(Some(dir.path()), None).unwrap());
        assert!(!global_ignores(None, None).unwrap());
        put(dir.path(), ".gitconfig", "excludesfile = ~/missing\n");
        assert!(!global_ignores(Some(dir.path()), None).unwrap());
    }

    #[test]
    fn a_global_file_that_cannot_be_read_stops_the_run() {
        for name in [".gitconfig", ".config/git/config", ".config/git/ignore"] {
            let dir = tempfile::tempdir().unwrap();
            let home = dir.path();
            let path = home.join(name);
            let check = |why: &str| {
                let error = global_ignores(Some(home), None).expect_err(why);
                let error = format!("{error:#}");
                assert!(error.contains(path.to_str().unwrap()), "{error}");
            };
            fs::create_dir_all(&path).unwrap();
            check("a folder");
            fs::remove_dir(&path).unwrap();

            let file = fs::File::create(&path).unwrap();
            // Sparse: the length counts and no block is written.
            file.set_len(MAX_READ + 1).unwrap();
            check("over the limit");
            file.set_len(0).unwrap();
            assert!(!global_ignores(Some(home), None).unwrap());

            if !is_superuser() {
                let _locked = Locked::new(path.clone());
                check("mode 000");
            }
        }
    }
}

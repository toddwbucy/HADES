//! The operator's folder for the files that users upload (g13 step 2).
//!
//! The endpoint keeps one copy of each chosen file in
//! `<user files dir>/<database>/home/`. This module checks the folder at startup
//! and gives each account client its own part of it. What is done in there is
//! `hades_core::home::files`.
//!
//! The folder must not overlap a folder that the clients share. Any client may
//! ingest from an `--mcp-ingest-root` or fetch pictures from an
//! `--mcp-attach-root`, so an overlap would show one user's files to the others.

use std::fs::Metadata;
use std::io::{self, ErrorKind};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hades_core::home::files::{FileLimits, LARGEST_MAX_FILE_MIB, UserFiles, daemon_uid};

/// What the operator set for the users' files. The folder is not checked yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserFilesOptions {
    pub dir: PathBuf,
    pub limits: FileLimits,
}

/// The three limits, given in MiB.
pub fn limits(file_mib: u64, user_mib: u64, reserve_mib: u64) -> Result<FileLimits> {
    anyhow::ensure!(
        file_mib <= LARGEST_MAX_FILE_MIB,
        "--mcp-user-file-max-mib is at most {LARGEST_MAX_FILE_MIB}, the largest file whose \
         hash fits one request"
    );
    let bytes = |flag: &str, mib: u64| {
        mib.checked_mul(1024 * 1024)
            .with_context(|| format!("{flag} {mib} is too large"))
    };
    Ok(FileLimits {
        max_file: bytes("--mcp-user-file-max-mib", file_mib)?,
        max_user: bytes("--mcp-user-files-max-mib", user_mib)?,
        reserve: bytes("--mcp-user-files-reserve-mib", reserve_mib)?,
    })
}

/// The folder that holds the kept copies of every user, checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserFilesRoot {
    /// Without links, so that a link in the setting that is turned later does
    /// not swap the folder that was checked for another one.
    dir: PathBuf,
    limits: FileLimits,
}

impl UserFilesRoot {
    /// Check the folder at startup. `shared`: the ingest and picture folders of
    /// the endpoint.
    ///
    /// The messages show the paths, which are the operator's own settings.
    pub fn load(dir: &Path, limits: FileLimits, shared: &[PathBuf]) -> Result<Self> {
        let at = format!("--mcp-user-files-dir {}", dir.display());
        // A relative folder would be another one from each working directory.
        anyhow::ensure!(dir.is_absolute(), "{at} must be an absolute path");
        let real = std::fs::canonicalize(dir)
            .map_err(|error| anyhow::anyhow!("{at} is not a folder: {error}"))?;
        let info = std::fs::metadata(&real)
            .map_err(|error| anyhow::anyhow!("{at} is not a folder: {error}"))?;
        if let Some(broken) = broken_rule(&info, daemon_uid()) {
            anyhow::bail!("{at} {broken}");
        }
        for folder in shared {
            let other = resolve(folder).map_err(|error| {
                let folder = folder.display();
                anyhow::anyhow!("{at} cannot be compared with {folder}: {error}")
            })?;
            anyhow::ensure!(
                !real.starts_with(&other) && !other.starts_with(&real),
                "{at} overlaps {}, which every client of this endpoint can read from",
                folder.display()
            );
        }
        Ok(Self { dir: real, limits })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The folder of the user whose database is `database`. It may not exist yet.
    pub fn for_database(&self, database: &str) -> Option<UserFiles> {
        UserFiles::for_database(&self.dir, database, self.limits)
    }
}

/// The first rule that the operator's folder breaks, for a daemon that runs as
/// `daemon`.
fn broken_rule(info: &Metadata, daemon: u32) -> Option<String> {
    let (owner, mode) = (info.uid(), info.mode() & 0o7777);
    if !info.is_dir() {
        Some("is not a folder".into())
    } else if owner != daemon {
        Some(format!(
            "is owned by uid {owner}, and the daemon runs as uid {daemon}"
        ))
    } else if mode != 0o700 {
        Some(format!(
            "has mode {mode:04o}, and the mode it needs is 0700"
        ))
    } else {
        None
    }
}

/// `path` without links. Of a path that does not exist yet, the part that does
/// is resolved and the rest is taken as written, so that a link in a parent
/// hides no overlap.
fn resolve(path: &Path) -> io::Result<PathBuf> {
    // As many links as Linux follows in one path.
    resolve_within(&std::path::absolute(path)?, &mut 40)
}

fn resolve_within(path: &Path, links: &mut u32) -> io::Result<PathBuf> {
    match std::fs::canonicalize(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        resolved => return resolved,
    }
    let Some(parent) = path.parent() else {
        return Ok(path.to_owned());
    };
    let mut folder = resolve_within(parent, links)?;
    let Some(name) = path.file_name() else {
        // The path ends in `..`.
        folder.pop();
        return Ok(folder);
    };
    let whole = folder.join(name);
    // A link whose target does not exist yet leads there once it does.
    let Ok(target) = std::fs::read_link(&whole) else {
        return Ok(whole);
    };
    // Going on past a part that is missing can meet the same link again, which
    // `canonicalize` does not see.
    *links = links
        .checked_sub(1)
        .ok_or_else(|| io::Error::other("too many links"))?;
    resolve_within(&folder.join(target), links)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::mcp_server::REQUEST_TIMEOUT;
    use hades_core::home::SWEEP_BUDGET;
    use hades_core::home::files::{LOCK_WAIT, PART_BYTES};
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::time::Duration;

    const MIB: u64 = 1024 * 1024;

    fn some_limits() -> FileLimits {
        limits(1, 1, 0).unwrap()
    }

    fn make(path: PathBuf) -> PathBuf {
        std::fs::create_dir_all(&path).unwrap();
        let mode = std::fs::Permissions::from_mode(0o700);
        std::fs::set_permissions(&path, mode).unwrap();
        path
    }

    fn refusal(dir: &Path, shared: &[PathBuf]) -> String {
        let error = UserFilesRoot::load(dir, some_limits(), shared).unwrap_err();
        format!("{error:#}")
    }

    #[test]
    fn a_folder_that_breaks_a_rule_stops_startup() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = make(tmp.path().join("files"));
        let at = |dir: &Path| format!("--mcp-user-files-dir {}", dir.display());

        assert_eq!(
            refusal(Path::new("some/files"), &[]),
            "--mcp-user-files-dir some/files must be an absolute path"
        );
        let file = tmp.path().join("file");
        std::fs::write(&file, "x").unwrap();
        assert_eq!(
            refusal(&file, &[]),
            format!("{} is not a folder", at(&file))
        );
        let missing = tmp.path().join("missing");
        let said = refusal(&missing, &[]);
        assert!(
            said.starts_with(&format!("{} is not a folder: ", at(&missing))),
            "{said}"
        );
        for (mode, shown) in [(0o755, "0755"), (0o701, "0701"), (0o500, "0500")] {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(
                refusal(&dir, &[]),
                format!(
                    "{} has mode {shown}, and the mode it needs is 0700",
                    at(&dir)
                )
            );
        }
        make(dir.clone());
        assert!(UserFilesRoot::load(&dir, some_limits(), &[]).is_ok());

        // A test cannot give a folder away, so another daemon asks instead.
        let info = std::fs::metadata(&dir).unwrap();
        assert_eq!(broken_rule(&info, info.uid()), None);
        assert_eq!(
            broken_rule(&info, info.uid() + 1),
            Some(format!(
                "is owned by uid {}, and the daemon runs as uid {}",
                info.uid(),
                info.uid() + 1
            ))
        );
    }

    #[test]
    fn a_shared_folder_that_overlaps_the_user_files_stops_startup() {
        let tmp = tempfile::tempdir().unwrap();
        let around = make(tmp.path().join("a"));
        let files = make(around.join("files"));
        let inside = make(files.join("inside"));
        let beside = make(around.join("files2"));
        let links = make(tmp.path().join("links"));
        let link = |name: &str, target: &Path| {
            let link = links.join(name);
            symlink(target, &link).unwrap();
            link
        };

        let overlapping = [
            around.clone(),
            files.clone(),
            inside.clone(),
            link("around", &around),
            link("same", &files),
            link("inside", &inside),
            // Not there yet, and it would be in the user files.
            files.join("later/on"),
            links.join("same/later/on"),
            links.join("missing/../same/later"),
            link("dangling", &files.join("later")),
            link("relative", Path::new("../a/files/later")).join("on"),
        ];
        // The setting itself may be a link, or lead through one.
        for dir in [&files, &links.join("same"), &links.join("around/files")] {
            for folder in &overlapping {
                let shared = [beside.clone(), folder.clone()];
                assert_eq!(
                    refusal(dir, &shared),
                    format!(
                        "--mcp-user-files-dir {} overlaps {}, which every client of this \
                         endpoint can read from",
                        dir.display(),
                        folder.display()
                    )
                );
            }
        }

        let apart = [beside.clone(), around.join("later"), link("b", &beside)];
        let root = UserFilesRoot::load(&links.join("same"), some_limits(), &apart).unwrap();
        assert_eq!(root.dir(), std::fs::canonicalize(&files).unwrap());
        // Where a loop of links leads cannot be told.
        for looped in [
            link("loop", &links.join("loop")),
            link("loop2", &links.join("missing/../loop2")),
        ] {
            let said = refusal(&files, std::slice::from_ref(&looped));
            assert!(
                said.contains(&format!("cannot be compared with {}", looped.display())),
                "{said}"
            );
        }
    }

    #[test]
    fn the_largest_file_setting_is_512_mib() {
        assert_eq!(
            limits(512, 20_480, 10_240).unwrap(),
            FileLimits {
                max_file: 512 * MIB,
                max_user: 20_480 * MIB,
                reserve: 10_240 * MIB,
            }
        );
        assert_eq!(
            limits(513, 20_480, 10_240).unwrap_err().to_string(),
            "--mcp-user-file-max-mib is at most 512, the largest file whose hash fits one request"
        );
        let too_large = limits(1, u64::MAX / MIB + 1, 0).unwrap_err().to_string();
        assert!(
            too_large.starts_with("--mcp-user-files-max-mib "),
            "{too_large}"
        );
        assert!(limits(1, 1, u64::MAX).is_err());
    }

    /// The longest calls with the largest file, on a slow host. Raising the
    /// largest file or a wait without a look at the others fails here.
    #[test]
    fn the_largest_file_fits_the_request_limit() {
        // Assumptions, in MiB a second: a slow disk that reads and that writes
        // with a flush, and a processor without SHA instructions.
        const READ: f64 = 100.0;
        const HASH: f64 = 150.0;
        const WRITE: f64 = 50.0;
        const MARGIN: Duration = Duration::from_secs(20);

        let at = |mib: u64, rate: f64| Duration::from_secs_f64(mib as f64 / rate);
        let file = LARGEST_MAX_FILE_MIB;
        let check = at(file, READ) + at(file, HASH);
        let part = at(PART_BYTES as u64 / MIB, WRITE);
        let rows = [
            ("the last part", LOCK_WAIT + part + check),
            (
                "the question, when another file's copy is used",
                LOCK_WAIT + check + check + at(file, WRITE),
            ),
            (
                "the first part, when a sweep makes room",
                LOCK_WAIT * 2 + SWEEP_BUDGET + part,
            ),
        ];
        for (call, takes) in rows {
            assert!(
                takes + MARGIN <= REQUEST_TIMEOUT,
                "{call} takes {takes:?} of {REQUEST_TIMEOUT:?}"
            );
        }
    }
}

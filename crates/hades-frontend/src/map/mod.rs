//! The home folder mapper (g13 step 1): a mode of the front end that turns the
//! user's home folder into map entries.
//!
//! Only names, sizes, times, device and inode numbers leave this module. No
//! file is opened for its content but the ignore files and the settings file,
//! because those decide what leaves the machine.

mod settings;
mod walk;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Folder names that are closed wherever they are: the ingest walker's list,
/// so the map and an ingest of one tree skip the same folders.
///
/// A copy, because this crate is to lose its dependency on `hades-core` (g9).
/// A test compares the two.
pub const SKIP_DIRS: &[&str] = &[
    "__pycache__",
    "node_modules",
    "target",
    "venv",
    "dist",
    "build",
];

/// The folder the map stands for: the one the flag names, or else the value of
/// `HOME` that the caller passes in. g10's viewer calls this to find a file on
/// disk.
pub fn home_root(flag: Option<&Path>, home_env: Option<&OsStr>) -> anyhow::Result<PathBuf> {
    if let Some(flag) = flag {
        anyhow::ensure!(flag.is_dir(), "{} is not a folder", flag.display());
        return Ok(flag.to_path_buf());
    }
    let home = home_env
        .filter(|home| !home.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("HOME is not set, and no folder was named to map"))?;
    // Its value is not repeated: the user did not type it.
    anyhow::ensure!(home.is_dir(), "HOME does not name a folder");
    Ok(home)
}

#[cfg(test)]
mod tests {
    use super::*;

    // When the g9 work takes `hades-core` out of this crate, this test moves
    // to a place that sees both lists.
    #[test]
    fn the_skip_list_is_the_ingest_walkers() {
        assert_eq!(SKIP_DIRS, hades_core::ingest_routing::discovery::SKIP_DIRS);
    }

    #[test]
    fn home_root_takes_the_flag_or_the_passed_home_and_refuses_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let flag = dir.path().join("flag");
        let home = dir.path().join("home");
        let file = dir.path().join("file");
        std::fs::create_dir(&flag).unwrap();
        std::fs::create_dir(&home).unwrap();
        std::fs::write(&file, "x").unwrap();

        let env = Some(home.as_os_str());
        assert_eq!(home_root(Some(&flag), env).unwrap(), flag);
        assert_eq!(home_root(None, env).unwrap(), home);

        assert!(home_root(Some(&file), env).is_err());
        assert!(home_root(None, None).is_err());
        assert!(home_root(None, Some(OsStr::new(""))).is_err());
        // The user did not type the value of HOME, so the error leaves it out.
        let error = format!("{:#}", home_root(None, Some(file.as_os_str())).unwrap_err());
        assert!(!error.contains(file.to_str().unwrap()), "{error}");
    }
}

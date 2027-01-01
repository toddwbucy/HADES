//! The original file of a document, from the home folder of this machine.
//!
//! The endpoint names the file, by the names of its folders and its own, and the
//! hash of what was read from it. The file is given to the page only when it has that
//! hash, so an endpoint cannot make the viewer open a file that it does not hold
//! already, and a file that was changed since is not shown as the one that was read.

use std::fs::File;
use std::io::Read;
use std::os::fd::AsFd;
use std::path::Path;

use rustix::fs::{CWD, Mode, OFlags, openat};
use sha2::{Digest, Sha256};

use crate::calls::CallError;

/// The largest file, which is also the largest one that the endpoint takes.
const MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Where the original is, as the endpoint knows it.
#[derive(Debug, PartialEq, Eq)]
pub struct Original {
    /// The folders below the home folder, and last the file.
    pub names: Vec<String>,
    /// SHA-256 of the file that was read, in hex.
    pub hash: String,
}

fn gone() -> CallError {
    CallError::new(
        "ORIGINAL_GONE",
        "The PDF is not at its place on this machine any more. This is the text that was read from it.",
    )
}

fn changed() -> CallError {
    CallError::new(
        "ORIGINAL_CHANGED",
        "The PDF was changed after it was read. This is the text from before the change. An Ingest reads it again.",
    )
}

/// The code of [`none`].
pub const NONE: &str = "NO_ORIGINAL";

pub fn none() -> CallError {
    CallError::new(NONE, "this has no PDF in the home folder of this machine")
}

/// The bytes of the original, when it is still the file that was read.
///
/// It goes down from the home folder one name at a time and takes no link, so no name
/// leads out of it. NONBLOCK: a pipe in the place of the file opens at once, and is
/// then refused.
pub fn read(home: &Path, original: &Original) -> Result<Vec<u8>, CallError> {
    let (file, folders) = original.names.split_last().ok_or_else(none)?;
    if !file.to_ascii_lowercase().ends_with(".pdf") {
        return Err(none());
    }
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut at = openat(CWD, home, flags | OFlags::DIRECTORY, Mode::empty()).map_err(|_| gone())?;
    for name in folders {
        let name = plain(name)?;
        let next = openat(at.as_fd(), name, flags | OFlags::DIRECTORY, Mode::empty());
        at = next.map_err(|_| gone())?;
    }
    let flags = flags | OFlags::NONBLOCK | OFlags::NOCTTY;
    let file = openat(at.as_fd(), plain(file)?, flags, Mode::empty()).map_err(|_| gone())?;
    let file = File::from(file);
    let meta = file.metadata().map_err(|_| gone())?;
    if !meta.is_file() {
        return Err(gone());
    }
    let mut bytes = Vec::new();
    // One more than allowed, so that a file that grows while it is read is seen.
    let read = file.take(MAX_BYTES + 1).read_to_end(&mut bytes);
    read.map_err(|_| gone())?;
    let hash: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if bytes.len() as u64 > MAX_BYTES || hash != original.hash {
        return Err(changed());
    }
    Ok(bytes)
}

/// One name, and nothing that leads elsewhere.
fn plain(name: &str) -> Result<&str, CallError> {
    let odd = name.is_empty() || name == "." || name == ".." || name.contains(['/', '\0']);
    if odd { Err(none()) } else { Ok(name) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn original(names: &[&str], content: &[u8]) -> Original {
        let hash = Sha256::digest(content);
        Original {
            names: names.iter().map(|name| name.to_string()).collect(),
            hash: hash.iter().map(|b| format!("{b:02x}")).collect(),
        }
    }

    #[test]
    fn only_the_file_that_was_read_is_given() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        std::fs::create_dir_all(home.join("papers/a.pdf.d")).unwrap();
        std::fs::write(home.join("papers/a.pdf"), b"%PDF one").unwrap();
        std::fs::write(home.join("papers/key.txt"), b"secret").unwrap();
        std::fs::write(dir.path().join("out.pdf"), b"%PDF out").unwrap();
        std::os::unix::fs::symlink("../out.pdf", home.join("link.pdf")).unwrap();
        std::os::unix::fs::symlink("papers", home.join("way")).unwrap();
        std::fs::create_dir(home.join("folder.pdf")).unwrap();
        let code = |names: &[&str], content: &[u8]| {
            read(&home, &original(names, content)).map_err(|error| error.code)
        };

        assert_eq!(
            code(&["papers", "a.pdf"], b"%PDF one").unwrap(),
            b"%PDF one"
        );
        for (names, content, expected) in [
            (
                &["papers", "a.pdf"][..],
                &b"%PDF two"[..],
                "ORIGINAL_CHANGED",
            ),
            (&["papers", "b.pdf"], b"%PDF one", "ORIGINAL_GONE"),
            (&["other", "a.pdf"], b"%PDF one", "ORIGINAL_GONE"),
            (&["folder.pdf"], b"", "ORIGINAL_GONE"),
            // No link is taken, neither as the file nor on the way to it.
            (&["link.pdf"], b"%PDF out", "ORIGINAL_GONE"),
            (&["way", "a.pdf"], b"%PDF one", "ORIGINAL_GONE"),
            // No name leads elsewhere, and no other kind of file is given.
            (&["..", "out.pdf"], b"%PDF out", "NO_ORIGINAL"),
            (&["../out.pdf"], b"%PDF out", "NO_ORIGINAL"),
            (&["", "a.pdf"], b"%PDF one", "NO_ORIGINAL"),
            (&["papers", "key.txt"], b"secret", "NO_ORIGINAL"),
            (&[], b"", "NO_ORIGINAL"),
        ] {
            assert_eq!(code(names, content).unwrap_err(), expected, "{names:?}");
        }
    }
}

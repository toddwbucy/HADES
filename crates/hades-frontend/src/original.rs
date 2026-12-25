//! The original file of a document, from the user's own disk (g10 step 1, s51).
//!
//! The database holds the text of a document and the hash of the file it was
//! read from. This module finds that file below the user's home folder and
//! gives its bytes only when their hash is the stored one. The path comes from
//! a database, so it is not trusted: it may not lead outside the folder, and it
//! may not name anything but a plain file of a few formats.
//!
//! The checks stand in the order of their cost, and each refusal is decided
//! before the next one costs anything: the text of the path, the format, the
//! open, the size, the hash.
//!
//! Nothing here logs, and no refusal or error holds the path: the names in a
//! person's home folder are private. The caller knows which document it asked
//! for.

#![allow(dead_code)] // used from Task 9 on (g10 step 1)

use axum::body::{Body, Bytes};
use futures::stream;
use rustix::fs::{Mode, OFlags, openat};
use rustix::io::Errno;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The largest file that is opened, 256 MiB. The whole file is hashed before
/// its first byte leaves, so this bounds the wait.
pub const MAX_ORIGINAL: u64 = 256 * 1024 * 1024;

/// How much of the file one read holds.
const PIECE: usize = 64 * 1024;

/// How each folder is opened. The root is the one folder that may be a link.
const FOLDER: OFlags = OFlags::RDONLY
    .union(OFlags::DIRECTORY)
    .union(OFlags::CLOEXEC);

/// Why there is no file to show. It says nothing of the path, so that it can go
/// into a reply or a log as it is.
#[derive(Debug, PartialEq)]
pub enum Refusal {
    /// The path is not a plain way down from the root.
    Path,
    /// Nothing is there, or it cannot be read.
    Missing,
    /// A link, a folder, a pipe or the like, at the end of the path or on it.
    NotAFile,
    TooLarge,
    /// The file is not, or is no longer, the one the document was read from.
    Changed,
    /// The document names no SHA-256 to hold the file against.
    NoHash,
    /// The name does not end in one of the formats that are shown.
    Format,
}

/// A file whose hash fitted when it was opened. It has no `Debug`, because that
/// of the open file prints the path.
pub struct Original {
    pub content_type: &'static str,
    pub len: u64,
    file: File,
    want: String,
}

/// Opens `relative` below `root` if it is the file with the hash `want_hash`.
///
/// Blocking. The caller runs it in `spawn_blocking`.
pub fn open(root: &Path, relative: &str, want_hash: Option<&str>) -> Result<Original, Refusal> {
    let (folders, name) = parts(relative)?;
    let content_type = content_type(name).ok_or(Refusal::Format)?;

    let mut folder = open_root(root)?;
    for next in folders {
        folder = open_folder(&folder, next)?;
    }
    let file = open_last(&folder, name)?;

    // Asked of the open file. A second look at the path could see another one.
    let meta = file.metadata().map_err(|_| Refusal::Missing)?;
    if !meta.is_file() {
        return Err(Refusal::NotAFile);
    }
    let len = meta.len();
    if len > MAX_ORIGINAL {
        return Err(Refusal::TooLarge);
    }

    // A malformed hash is `NoHash` and not `Changed`: no file can ever fit it,
    // so to tell the person that their file changed would be untrue. It also
    // spares the reading of a file that is refused whatever it holds.
    let want = want_hash
        .filter(|hash| is_sha256(hash))
        .ok_or(Refusal::NoHash)?;
    let mut hasher = Sha256::new();
    let mut offset = 0;
    while offset < len {
        let piece = read_piece(&file, offset, len).map_err(|_| Refusal::Changed)?;
        hasher.update(&piece);
        offset += piece.len() as u64;
    }
    if hex(&hasher.finalize()) != want {
        return Err(Refusal::Changed);
    }
    Ok(Original {
        content_type,
        len,
        file,
        want: want.to_owned(),
    })
}

/// The folders on the way and the name at the end. A trailing slash leaves an
/// empty name, so it is refused, as an absolute path is for its empty start.
fn parts(relative: &str) -> Result<(Vec<&str>, &str), Refusal> {
    let mut parts: Vec<&str> = relative.split('/').collect();
    if relative.contains('\0') || parts.iter().any(|part| matches!(*part, "" | "." | "..")) {
        return Err(Refusal::Path);
    }
    let name = parts.pop().ok_or(Refusal::Path)?;
    Ok((parts, name))
}

/// The closed table of formats. The last extension decides, and never the bytes
/// of the file: a browser is told what the name says, so a page of HTML that is
/// named `x.pdf` goes out as a PDF. SVG and HTML are not in the table, because
/// both can hold script.
fn content_type(name: &str) -> Option<&'static str> {
    let extension = Path::new(name).extension()?.to_str()?;
    match extension.to_ascii_lowercase().as_str() {
        "pdf" => Some("application/pdf"),
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        _ => None,
    }
}

/// The root comes from the person's own command line, so it may be a link. This
/// is the only place where a path is opened: all that follows is one name at a
/// time below a handle, so a folder that is swapped meanwhile leads nowhere.
fn open_root(root: &Path) -> Result<OwnedFd, Refusal> {
    rustix::fs::open(root, FOLDER, Mode::empty()).map_err(refused)
}

fn open_folder(parent: &OwnedFd, name: &str) -> Result<OwnedFd, Refusal> {
    openat(
        parent.as_fd(),
        name,
        FOLDER | OFlags::NOFOLLOW,
        Mode::empty(),
    )
    .map_err(refused)
}

/// `NONBLOCK`, because the open of a pipe would else wait for a writer. It
/// means nothing for a plain file.
///
/// A hard link cannot be told from a file, because it is one: a second name for
/// the same bytes. The hash is what covers it. A file that is not the one the
/// document was read from is refused under any name.
fn open_last(parent: &OwnedFd, name: &str) -> Result<File, Refusal> {
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
    openat(parent.as_fd(), name, flags, Mode::empty())
        .map(File::from)
        .map_err(refused)
}

fn refused(error: Errno) -> Refusal {
    match error {
        // A link is LOOP at the end of the path and NOTDIR on the way, and a
        // socket is NXIO.
        Errno::LOOP | Errno::NOTDIR | Errno::NXIO => Refusal::NotAFile,
        _ => Refusal::Missing,
    }
}

/// 64 lowercase hex characters, the one form ingest writes.
fn is_sha256(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The piece at `offset`, up to `len` and never past it. A file that ends
/// before `len` is an error.
fn read_piece(file: &File, offset: u64, len: u64) -> io::Result<Vec<u8>> {
    let mut piece = vec![0; (len - offset).min(PIECE as u64) as usize];
    file.read_exact_at(&mut piece, offset)?;
    Ok(piece)
}

impl Original {
    /// Reads the open file again, hashes it again, and ends with an error if it
    /// changed.
    ///
    /// The handle keeps the file from being swapped, but not from being written
    /// to in place, so the first hash does not cover these reads. The last
    /// piece is held back until the second hash fits. A file that changed thus
    /// always ends in an error, and never in a complete body.
    ///
    /// What a reader can still have received before that error is every piece
    /// but the last, and changed bytes can be among them. Only a file of one
    /// piece gives nothing. To give nothing in every case, the whole file would
    /// have to be held in memory.
    pub fn into_body(self) -> Body {
        let reader = Reader {
            file: self.file,
            len: self.len,
            want: self.want,
            offset: 0,
            hasher: Sha256::new(),
            held: None,
        };
        // Each step is one piece of work on the threads for blocking work, and
        // starts only when the reader asks. When the reader goes away, nothing
        // asks again, and the file is closed with the last step.
        Body::from_stream(stream::try_unfold(reader, |reader| async {
            tokio::task::spawn_blocking(|| reader.next())
                .await
                .map_err(io::Error::other)?
        }))
    }
}

/// The second reading of an [`Original`]. It holds two pieces at most.
struct Reader {
    file: File,
    len: u64,
    want: String,
    offset: u64,
    hasher: Sha256,
    /// Read and hashed, and not given yet.
    held: Option<Bytes>,
}

impl Reader {
    /// The next piece, or `None` after the last one.
    fn next(mut self) -> io::Result<Option<(Bytes, Self)>> {
        while self.offset < self.len {
            let piece = read_piece(&self.file, self.offset, self.len)?;
            self.offset += piece.len() as u64;
            self.hasher.update(&piece);
            if let Some(ready) = self.held.replace(piece.into()) {
                return Ok(Some((ready, self)));
            }
        }
        // All of it is read, so what is held is the last piece.
        let Some(last) = self.held.take() else {
            return Ok(None);
        };
        if hex(&self.hasher.finalize_reset()) != self.want {
            return Err(io::Error::other("the file changed while it was read"));
        }
        Ok(Some((last, self)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use futures::StreamExt;
    use rustix::fs::{CWD, FileType, mknodat};
    use rustix::io::{FdFlags, fcntl_getfd};
    use std::fs::{self, OpenOptions};
    use std::os::unix::fs::{FileExt, symlink};
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::time::Duration;

    /// A folder of the test's own, with the root inside it, so that a file
    /// beside the root is still the test's own file.
    struct Place {
        _dir: tempfile::TempDir,
        beside: PathBuf,
        root: PathBuf,
    }

    fn place() -> Place {
        let dir = tempfile::tempdir().unwrap();
        let beside = dir.path().to_path_buf();
        let root = beside.join("home");
        fs::create_dir(&root).unwrap();
        Place {
            _dir: dir,
            beside,
            root,
        }
    }

    fn hash(bytes: &[u8]) -> String {
        hex(Sha256::digest(bytes).as_slice())
    }

    /// Bytes that differ from piece to piece, so a piece out of place shows.
    fn long_bytes(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i / 1000 + i) as u8).collect()
    }

    fn refusal(root: &Path, relative: &str, want: Option<&str>) -> Option<Refusal> {
        open(root, relative, want).err()
    }

    /// Everything the reader received, and whether the body ended in an error.
    async fn drain(body: Body) -> (Vec<u8>, bool) {
        let mut stream = body.into_data_stream();
        let mut got = Vec::new();
        while let Some(piece) = stream.next().await {
            match piece {
                Ok(piece) => got.extend_from_slice(&piece),
                Err(_) => {
                    assert!(stream.next().await.is_none(), "nothing follows the error");
                    return (got, true);
                }
            }
        }
        (got, false)
    }

    #[tokio::test]
    async fn a_file_with_the_right_hash_is_served() {
        let p = place();
        fs::create_dir_all(p.root.join("a/b")).unwrap();
        for len in [0, 5, PIECE, PIECE + 1, 3 * PIECE, 3 * PIECE + 7] {
            let bytes = long_bytes(len);
            fs::write(p.root.join("a/b/x.pdf"), &bytes).unwrap();
            let original = open(&p.root, "a/b/x.pdf", Some(&hash(&bytes)))
                .ok()
                .unwrap();
            assert_eq!(original.content_type, "application/pdf");
            assert_eq!(original.len, len as u64);
            assert_eq!(drain(original.into_body()).await, (bytes, false), "{len}");
        }
    }

    #[test]
    fn a_changed_file_is_refused() {
        let p = place();
        fs::write(p.root.join("x.pdf"), b"new bytes").unwrap();
        let old = hash(b"old bytes");
        assert_eq!(
            refusal(&p.root, "x.pdf", Some(&old)),
            Some(Refusal::Changed)
        );
    }

    #[test]
    fn a_document_with_no_hash_is_refused() {
        let p = place();
        fs::write(p.root.join("x.pdf"), b"bytes").unwrap();
        let right = hash(b"bytes");
        assert_eq!(refusal(&p.root, "x.pdf", None), Some(Refusal::NoHash));
        // None of these can be a hash we stored, the right one in another
        // spelling included.
        for malformed in [
            String::new(),
            "abc".into(),
            right.to_uppercase(),
            format!("{right}\n"),
            format!("sha256:{right}"),
            right[..63].into(),
            format!("{}g", &right[..63]),
        ] {
            assert_eq!(
                refusal(&p.root, "x.pdf", Some(&malformed)),
                Some(Refusal::NoHash),
                "{malformed:?}"
            );
        }
        assert_eq!(refusal(&p.root, "x.pdf", Some(&right)), None);
    }

    #[test]
    fn a_path_that_leaves_the_root_is_refused() {
        let p = place();
        // Every target is real, and its hash is right: code that followed one
        // of these paths would serve the file.
        fs::write(p.beside.join("x.pdf"), b"beside the root").unwrap();
        fs::create_dir(p.root.join("a")).unwrap();
        fs::write(p.root.join("a/x.pdf"), b"beside the root").unwrap();
        fs::write(p.root.join("x.pdf"), b"beside the root").unwrap();
        let want = hash(b"beside the root");
        let absolute = p.beside.join("x.pdf");
        for path in [
            absolute.to_str().unwrap(),
            "../x.pdf",
            "a/../../x.pdf",
            "a/../x.pdf",
            "a//x.pdf",
            "./x.pdf",
            "a/./x.pdf",
            "/x.pdf",
            "",
            "/",
            ".",
            "..",
            "x.pdf/",
            "a/",
            "x.pdf\0",
            "a\0/x.pdf",
        ] {
            assert_eq!(
                refusal(&p.root, path, Some(&want)),
                Some(Refusal::Path),
                "{path:?}"
            );
        }
        // Judged by the text alone, so that no build of this code can open it.
        assert_eq!(parts("/etc/x.pdf").err(), Some(Refusal::Path));
    }

    #[test]
    fn a_link_is_refused_even_inside_the_root() {
        let p = place();
        let want = hash(b"bytes");
        fs::create_dir_all(p.root.join("real/deep")).unwrap();
        fs::create_dir(p.beside.join("other")).unwrap();
        for target in [
            p.root.join("real/x.pdf"),
            p.root.join("real/deep/x.pdf"),
            p.beside.join("other/x.pdf"),
        ] {
            fs::write(target, b"bytes").unwrap();
        }
        symlink("real/x.pdf", p.root.join("file.pdf")).unwrap();
        symlink("real", p.root.join("folder")).unwrap();
        symlink("../real/deep", p.root.join("real/again")).unwrap();
        symlink(p.beside.join("other/x.pdf"), p.root.join("out.pdf")).unwrap();
        symlink(p.beside.join("other"), p.root.join("outside")).unwrap();
        for path in [
            "file.pdf",
            "folder/x.pdf",
            "folder/deep/x.pdf",
            "real/again/x.pdf",
            "out.pdf",
            "outside/x.pdf",
        ] {
            assert_eq!(
                refusal(&p.root, path, Some(&want)),
                Some(Refusal::NotAFile),
                "{path}"
            );
        }
        assert_eq!(refusal(&p.root, "real/x.pdf", Some(&want)), None);
    }

    #[test]
    fn the_root_itself_may_be_a_link() {
        let p = place();
        fs::write(p.root.join("x.pdf"), b"bytes").unwrap();
        let link = p.beside.join("link");
        symlink(&p.root, &link).unwrap();
        assert_eq!(refusal(&link, "x.pdf", Some(&hash(b"bytes"))), None);
    }

    /// What makes a swap during [`open`] harmless: each step starts from the
    /// handle of the step before, so a new meaning of a name is never asked.
    #[test]
    fn a_folder_swapped_for_a_link_leads_nowhere() {
        let p = place();
        fs::create_dir_all(p.root.join("a/b")).unwrap();
        fs::write(p.root.join("a/b/x.pdf"), b"inside").unwrap();
        fs::create_dir_all(p.beside.join("other/b")).unwrap();
        fs::write(p.beside.join("other/b/x.pdf"), b"outside").unwrap();

        let root = open_root(&p.root).unwrap();
        let a = open_folder(&root, "a").unwrap();
        fs::rename(p.root.join("a"), p.root.join("moved")).unwrap();
        symlink(p.beside.join("other"), p.root.join("a")).unwrap();

        // The walk that passed `a` before the swap stays in the real folder.
        let b = open_folder(&a, "b").unwrap();
        let file = open_last(&b, "x.pdf").unwrap();
        let mut got = [0; 6];
        file.read_exact_at(&mut got, 0).unwrap();
        assert_eq!(&got, b"inside");
        // The walk that comes to `a` after the swap ends there.
        assert_eq!(open_folder(&root, "a").err(), Some(Refusal::NotAFile));
    }

    #[test]
    fn no_handle_reaches_a_child_process() {
        let p = place();
        fs::create_dir(p.root.join("a")).unwrap();
        fs::write(p.root.join("a/x.pdf"), b"bytes").unwrap();
        let root = open_root(&p.root).unwrap();
        let folder = open_folder(&root, "a").unwrap();
        let file = open_last(&folder, "x.pdf").unwrap();
        for flags in [fcntl_getfd(&root), fcntl_getfd(&folder), fcntl_getfd(&file)] {
            assert!(flags.unwrap().contains(FdFlags::CLOEXEC));
        }
    }

    #[test]
    fn a_pipe_and_a_folder_are_not_files() {
        let p = place();
        for name in ["pipe", "folder", "socket"] {
            fs::create_dir(p.root.join(name)).unwrap();
        }
        mknodat(
            CWD,
            p.root.join("pipe/x.pdf"),
            FileType::Fifo,
            Mode::RUSR | Mode::WUSR,
            0,
        )
        .unwrap();
        fs::create_dir(p.root.join("folder/x.pdf")).unwrap();
        let _socket = UnixListener::bind(p.root.join("socket/x.pdf")).unwrap();
        for path in ["pipe/x.pdf", "folder/x.pdf", "socket/x.pdf"] {
            let (tell, told) = mpsc::channel();
            let root = p.root.clone();
            std::thread::spawn(move || tell.send(refusal(&root, path, Some(&hash(b"")))));
            let answer = told
                .recv_timeout(Duration::from_secs(1))
                .unwrap_or_else(|_| panic!("{path} hangs"));
            assert_eq!(answer, Some(Refusal::NotAFile), "{path}");
        }
    }

    #[test]
    fn a_file_that_is_not_there_is_missing() {
        let p = place();
        let want = hash(b"");
        for path in ["x.pdf", "a/x.pdf"] {
            assert_eq!(
                refusal(&p.root, path, Some(&want)),
                Some(Refusal::Missing),
                "{path}"
            );
        }
        let gone = p.beside.join("gone");
        assert_eq!(refusal(&gone, "x.pdf", Some(&want)), Some(Refusal::Missing));
    }

    /// Bytes this thread has read so far, as the kernel counts them.
    fn bytes_read() -> u64 {
        let io = fs::read_to_string("/proc/thread-self/io").unwrap();
        let line = io.lines().find_map(|l| l.strip_prefix("rchar: ")).unwrap();
        line.parse().unwrap()
    }

    #[test]
    fn a_file_over_the_limit_is_refused_before_it_is_read() {
        let p = place();
        // Sparse: neither file takes room on the disk.
        let sparse = |name: &str, len| {
            let file = fs::File::create(p.root.join(name)).unwrap();
            file.set_len(len).unwrap();
        };
        sparse("over.pdf", MAX_ORIGINAL + 1);
        sparse("limit.pdf", MAX_ORIGINAL);

        // The count of bytes, and not the time, shows that nothing was hashed.
        let before = bytes_read();
        let answer = refusal(&p.root, "over.pdf", Some(&hash(b"")));
        let read = bytes_read() - before;
        assert_eq!(answer, Some(Refusal::TooLarge));
        assert!(read < PIECE as u64, "{read} bytes were read");

        // The limit itself is allowed: this one gets past the size to the hash.
        assert_eq!(refusal(&p.root, "limit.pdf", None), Some(Refusal::NoHash));
    }

    #[test]
    fn another_format_is_refused_without_an_open() {
        let p = place();
        let want = hash(b"");
        // None of these exists, so an open would answer `Missing`.
        for path in [
            "x.svg",
            "x.html",
            "x.xhtml",
            "x.pdf.svg",
            "x",
            "x.",
            "pdf",
            ".pdf",
            "x.pdf ",
            "a.pdf/x",
        ] {
            assert_eq!(
                refusal(&p.root, path, Some(&want)),
                Some(Refusal::Format),
                "{path:?}"
            );
        }
        // The text of the path is judged first.
        assert_eq!(
            refusal(&p.root, "../x.svg", Some(&want)),
            Some(Refusal::Path)
        );
    }

    #[test]
    fn the_name_alone_gives_the_content_type() {
        let p = place();
        // A page of HTML under each name: its bytes never choose the type.
        let page = b"<!DOCTYPE html><script>alert(1)</script>";
        for (name, content_type) in [
            ("x.pdf", "application/pdf"),
            ("x.PDF", "application/pdf"),
            ("x.svg.pdf", "application/pdf"),
            ("x.png", "image/png"),
            ("x.jpg", "image/jpeg"),
            ("x.JpEg", "image/jpeg"),
            ("x.gif", "image/gif"),
            ("x.webp", "image/webp"),
        ] {
            fs::write(p.root.join(name), page).unwrap();
            let original = open(&p.root, name, Some(&hash(page))).ok().unwrap();
            assert_eq!(original.content_type, content_type, "{name}");
        }
    }

    #[test]
    fn any_other_byte_may_stand_in_a_name() {
        let p = place();
        for name in [
            "with space.pdf",
            "back\\slash.pdf",
            "..\\x.pdf",
            "日本語 é.pdf",
            "line\nbreak.pdf",
            "%2e%2e%2fx.pdf",
            "...pdf",
        ] {
            fs::create_dir(p.root.join(name)).unwrap();
            fs::write(p.root.join(name).join(name), b"bytes").unwrap();
            let path = format!("{name}/{name}");
            assert_eq!(
                refusal(&p.root, &path, Some(&hash(b"bytes"))),
                None,
                "{name:?}"
            );
        }
    }

    /// The hash is what covers a hard link: it cannot be told from a file.
    #[test]
    fn a_hard_link_is_served_only_when_the_hash_fits() {
        let p = place();
        fs::write(p.beside.join("x.pdf"), b"private").unwrap();
        fs::hard_link(p.beside.join("x.pdf"), p.root.join("x.pdf")).unwrap();
        let other = hash(b"the document");
        assert_eq!(
            refusal(&p.root, "x.pdf", Some(&other)),
            Some(Refusal::Changed)
        );
        assert_eq!(refusal(&p.root, "x.pdf", Some(&hash(b"private"))), None);
    }

    /// Opens `x.pdf` with `bytes` in it, and then lets `change` at the file.
    fn changed_after_open(bytes: &[u8], change: impl FnOnce(&fs::File)) -> (Place, Original) {
        let p = place();
        let path = p.root.join("x.pdf");
        fs::write(&path, bytes).unwrap();
        let original = open(&p.root, "x.pdf", Some(&hash(bytes))).ok().unwrap();
        // In place: a new file under the same name would not reach the handle.
        change(&OpenOptions::new().write(true).open(&path).unwrap());
        (p, original)
    }

    #[tokio::test]
    async fn a_file_changed_after_the_check_breaks_the_body() {
        let (_p, original) = changed_after_open(b"old bytes", |file| {
            file.write_all_at(b"new bytes", 0).unwrap();
        });
        assert_eq!(drain(original.into_body()).await, (vec![], true));
    }

    #[tokio::test]
    async fn the_last_piece_waits_for_the_second_hash() {
        // A whole number of pieces and a part of one: both ends are covered.
        for len in [3 * PIECE, 3 * PIECE + 7] {
            let bytes = long_bytes(len);
            let (_p, original) = changed_after_open(&bytes, |file| {
                let last = len as u64 - 1;
                file.write_all_at(&[!bytes[len - 1]], last).unwrap();
            });
            let (got, failed) = drain(original.into_body()).await;
            let before_last = (len - 1) / PIECE * PIECE;
            assert!(failed);
            assert!(got == bytes[..before_last], "{} bytes came", got.len());
        }
    }

    #[tokio::test]
    async fn a_grown_file_gives_the_checked_bytes_and_a_shrunk_one_an_error() {
        // The zero at the end is what an unfilled read would leave there, so
        // the hash alone would not see that it is gone.
        let mut bytes = long_bytes(2 * PIECE + 9);
        bytes[2 * PIECE + 8] = 0;
        let (_p, original) = changed_after_open(&bytes, |file| {
            file.write_all_at(b"more", bytes.len() as u64).unwrap();
        });
        assert!(drain(original.into_body()).await == (bytes.clone(), false));

        for left in [0, PIECE as u64, bytes.len() as u64 - 1] {
            let (_p, original) = changed_after_open(&bytes, |file| file.set_len(left).unwrap());
            let (got, failed) = drain(original.into_body()).await;
            assert!(failed, "{left}");
            assert!(got.len() < bytes.len(), "{left}");
        }
    }

    /// The body reads as the reader takes, and one piece ahead: a change behind
    /// that point is still seen.
    #[tokio::test]
    async fn the_body_does_not_read_ahead_of_its_reader() {
        let bytes = long_bytes(5 * PIECE);
        let (p, original) = changed_after_open(&bytes, |_| ());
        let mut stream = original.into_body().into_data_stream();
        assert!(stream.next().await.unwrap().unwrap() == bytes[..PIECE]);
        let file = OpenOptions::new()
            .write(true)
            .open(p.root.join("x.pdf"))
            .unwrap();
        file.write_all_at(&[!bytes[2 * PIECE]], 2 * PIECE as u64)
            .unwrap();
        assert!(drain(Body::from_stream(stream)).await.1);
    }

    #[test]
    fn the_body_reads_on_the_threads_for_blocking_work() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let (_p, original) = changed_after_open(b"bytes", |_| ());
        runtime.block_on(async {
            // With the only such thread taken, a read cannot have happened.
            let (free, wait) = mpsc::channel::<()>();
            let taken = tokio::task::spawn_blocking(move || wait.recv());
            let mut stream = original.into_body().into_data_stream();
            assert!(futures::poll!(stream.next()).is_pending());
            drop(free);
            assert!(taken.await.unwrap().is_err());
            assert_eq!(stream.next().await.unwrap().unwrap(), b"bytes"[..]);
        });
    }

    #[tokio::test]
    async fn a_reader_that_goes_away_closes_the_file() {
        let bytes = long_bytes(5 * PIECE);
        let (p, original) = changed_after_open(&bytes, |_| ());
        let path = fs::canonicalize(p.root.join("x.pdf")).unwrap();
        let is_open = || {
            fs::read_dir("/proc/self/fd")
                .unwrap()
                .filter_map(|fd| fs::read_link(fd.ok()?.path()).ok())
                .any(|target| target == path)
        };
        let mut stream = original.into_body().into_data_stream();
        stream.next().await.unwrap().unwrap();
        assert!(is_open());
        // Dropped while a read is under way, which ends with that one piece.
        let _ = futures::poll!(stream.next());
        drop(stream);
        for _ in 0..500 {
            if !is_open() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the file is still open");
    }
}

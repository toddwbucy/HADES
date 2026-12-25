//! The Unix socket on which `hades-viewer hook` reaches the running viewer
//! (g9 step 3).
//!
//! One line of JSON comes in, one goes out, and the connection closes. Only a
//! program of the same user is answered: the socket is in a folder that no other
//! user can enter, and each connection's user is checked as well. A message
//! names a session, so nothing of it is logged, not even the parser's error,
//! which quotes what it read.

// Used from Task 5 on (g9 step 3).
#![allow(dead_code)]

use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, DirBuilder, File, OpenOptions, Permissions, TryLockError};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::task::JoinSet;

use crate::packet::MAX_PACKET_CHARS;
use crate::pairing::{HookMessage, HookReply, Pairing};

/// Hook to viewer, without the newline that ends the line.
pub const MAX_LINE: usize = 8 * 1024;
/// Viewer to hook.
pub const MAX_REPLY: usize = 32 * 1024;

// A reply always fits: JSON writes a character of the packet in at most four
// bytes, because the packet holds no control character except its newlines.
const _: () = assert!(4 * MAX_PACKET_CHARS + 64 <= MAX_REPLY);

const FOLDER: &str = "hades-viewer";
const SOCKET: &str = "hook.sock";
const LOCK: &str = "hook.lock";
/// `sun_path` holds 108 bytes, and the last is a NUL.
const MAX_PATH: usize = 107;
const MAX_CONNECTIONS: usize = 8;
/// All that one connection gets, from accept to close.
const LIMIT: Duration = Duration::from_secs(1);
/// An accept that fails for want of file descriptors fails again at once.
const ACCEPT_PAUSE: Duration = Duration::from_millis(100);

/// Why hooks cannot reach this viewer. The page shows the text.
#[derive(Debug)]
pub enum ChannelOff {
    NoRuntimeDir,
    NotPrivate,
    InUse,
    NotASocket,
    PathTooLong,
    Io(io::Error),
}

impl fmt::Display for ChannelOff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoRuntimeDir => "this system names no runtime directory (XDG_RUNTIME_DIR)",
            Self::NotPrivate => "the runtime directory is open to other users",
            Self::InUse => "another hades-viewer already holds the pairing",
            Self::NotASocket => "hook.sock is not a socket",
            Self::PathTooLong => "the runtime directory's path is too long for a socket",
            Self::Io(error) => return write!(f, "the pairing socket could not be made: {error}"),
        })
    }
}

impl From<io::Error> for ChannelOff {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// `$XDG_RUNTIME_DIR/hades-viewer/hook.sock`. Checks the runtime directory and
/// makes nothing.
///
/// There is no other place to fall back to: in a shared folder another user's
/// program could answer.
pub fn socket_path(runtime_dir: Option<&OsStr>) -> Result<PathBuf, ChannelOff> {
    let dir = Path::new(runtime_dir.unwrap_or_default());
    if !dir.is_absolute() {
        return Err(ChannelOff::NoRuntimeDir);
    }
    let path = dir.join(FOLDER).join(SOCKET);
    if path.as_os_str().len() > MAX_PATH {
        return Err(ChannelOff::PathTooLong);
    }
    check_private(dir, own_uid())?;
    Ok(path)
}

/// Whether `path` is a folder, no link, that belongs to `own` and that no other
/// user has any permission on.
fn check_private(path: &Path, own: u32) -> Result<(), ChannelOff> {
    // `components` leaves out a `/` or `/.` at the end. With one there, lstat
    // follows a link and would report the folder that it leads to.
    let path: PathBuf = path.components().collect();
    let found = match fs::symlink_metadata(path) {
        Ok(found) => found,
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Err(ChannelOff::NotPrivate);
        }
        Err(error) => return Err(error.into()),
    };
    if found.is_dir() && found.uid() == own && found.mode() & 0o077 == 0 {
        Ok(())
    } else {
        Err(ChannelOff::NotPrivate)
    }
}

fn own_uid() -> u32 {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

/// The socket, held by this viewer alone for as long as this exists.
pub struct Channel {
    listener: UnixListener,
    lock: File,
    path: PathBuf,
    /// [`LIMIT`]. A test that is not about it sets one that never comes, so
    /// that a slow machine cannot change what the test sees.
    limit: Duration,
}

impl Channel {
    /// Call it inside a tokio runtime: the listener registers with it.
    pub fn open(runtime_dir: Option<&OsStr>) -> Result<Self, ChannelOff> {
        let path = socket_path(runtime_dir)?;
        let folder = path.parent().expect("the socket is in a folder");
        match DirBuilder::new().mode(0o700).create(folder) {
            Err(error) if error.kind() != ErrorKind::AlreadyExists => return Err(error.into()),
            _ => {}
        }
        check_private(folder, own_uid())?;

        // The system lets the lock go when its process dies. So under the lock
        // a socket file that is there is known to be left over, with no guess
        // and no test connection, and nothing is looked at before.
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            // Without O_NONBLOCK, a FIFO with this name would hold the start up
            // until something reads it.
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(folder.join(LOCK))?;
        if !lock.metadata()?.is_file() {
            return Err(io::Error::from(ErrorKind::InvalidInput).into());
        }
        match lock.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(ChannelOff::InUse),
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
        match fs::symlink_metadata(&path) {
            Ok(found) if found.file_type().is_socket() => fs::remove_file(&path)?,
            Ok(_) => return Err(ChannelOff::NotASocket),
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }

        let listener = UnixListener::bind(&path)?;
        // Made before the chmod, so that a failure there takes the file away.
        let channel = Self {
            listener,
            lock,
            path,
            limit: LIMIT,
        };
        // The bind gave it the umask's mode. The folder kept others out.
        fs::set_permissions(&channel.path, Permissions::from_mode(0o600))?;
        Ok(channel)
    }

    /// Answer hooks until the future is dropped. Dropping it takes the socket
    /// file away and ends the open connections.
    pub async fn run(self, pairing: Arc<Pairing>) {
        let own = own_uid();
        // Its length is the count of open connections, so there is no permit
        // that a way out could forget to give back.
        let mut open = JoinSet::new();
        loop {
            let stream = match self.listener.accept().await {
                Ok((stream, _)) => stream,
                Err(error) => {
                    tracing::debug!(kind = ?error.kind(), "no hook connection was accepted");
                    tokio::time::sleep(ACCEPT_PAUSE).await;
                    continue;
                }
            };
            while open.try_join_next().is_some() {}
            let peer = stream.peer_cred().ok().map(|peer| peer.uid());
            // The stream is dropped here, and that closes it.
            if !admits(peer, own) || open.len() >= MAX_CONNECTIONS {
                tracing::debug!("a hook connection was closed unheard");
                continue;
            }
            open.spawn(serve(stream, pairing.clone(), self.limit));
        }
    }
}

impl Drop for Channel {
    /// The file goes before the lock. After the lock it could be the socket of
    /// the viewer that took over.
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.path) {
            tracing::debug!(kind = ?error.kind(), "the pairing socket was not removed");
        }
        // Not left to the close: a child between fork and exec still holds a
        // copy of the descriptor, and with it the lock.
        let _ = self.lock.unlock();
    }
}

/// Whether the program at the other end runs as our own user.
fn admits(peer: Option<u32>, own: u32) -> bool {
    peer == Some(own)
}

async fn serve(stream: UnixStream, pairing: Arc<Pairing>, limit: Duration) {
    let done = tokio::time::timeout(limit, exchange(stream, &pairing)).await;
    if let Err(error) = done.unwrap_or_else(|_| Err(ErrorKind::TimedOut.into())) {
        tracing::debug!(kind = ?error.kind(), "a hook connection ended with no reply");
    }
}

/// One line in, one line out. An error closes the connection with no reply.
async fn exchange(mut stream: UnixStream, pairing: &Pairing) -> io::Result<()> {
    let mut line = Vec::new();
    BufReader::new(&mut stream)
        .take(MAX_LINE as u64 + 1)
        .read_until(b'\n', &mut line)
        .await?;
    if line.pop_if(|last| *last == b'\n').is_none() {
        return Err(if line.len() > MAX_LINE {
            ErrorKind::InvalidData.into()
        } else {
            ErrorKind::UnexpectedEof.into()
        });
    }
    let message: HookMessage = serde_json::from_slice(&line).map_err(|_| ErrorKind::InvalidData)?;
    let reply: HookReply = pairing.hear(message, Utc::now());
    let mut reply = serde_json::to_vec(&reply).map_err(|_| ErrorKind::InvalidData)?;
    reply.push(b'\n');
    stream.write_all(&reply).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::{Named, OpenView};
    use crate::pairing::ViewPost;
    use std::ffi::CString;
    use std::io::Write;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;
    use std::os::unix::net::UnixListener as StdListener;
    use std::sync::Mutex;
    use std::time::Instant;
    use tempfile::TempDir;
    use tokio::net::UnixStream;
    use tokio::task::JoinHandle;

    const NO_DIR: &str = "this system names no runtime directory (XDG_RUNTIME_DIR)";
    const OPEN_TO_OTHERS: &str = "the runtime directory is open to other users";
    const IN_USE: &str = "another hades-viewer already holds the pairing";
    const NOT_A_SOCKET: &str = "hook.sock is not a socket";
    const TOO_LONG: &str = "the runtime directory's path is too long for a socket";
    /// What a test waits before it says that the viewer hangs. Nothing that works
    /// comes near it, on a slow machine either.
    const PATIENCE: Duration = Duration::from_secs(30);
    /// Far past [`PATIENCE`]: a connection that ends was not ended by this.
    const NO_LIMIT: Duration = Duration::from_secs(3_600);
    const PROMPT: &[u8] = b"{\"event\":\"UserPromptSubmit\",\"session\":\"s1\"}\n";

    /// A folder that stands for the runtime directory.
    fn runtime() -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        chmod(dir.path(), 0o700);
        dir
    }

    fn chmod(path: &Path, mode: u32) {
        fs::set_permissions(path, Permissions::from_mode(mode)).unwrap();
    }

    fn mode(path: &Path) -> u32 {
        fs::symlink_metadata(path).unwrap().permissions().mode() & 0o7777
    }

    /// A folder of ours with this mode, whatever the umask is.
    fn folder(path: &Path, mode: u32) {
        fs::create_dir(path).unwrap();
        chmod(path, mode);
    }

    fn is_empty(dir: &Path) -> bool {
        fs::read_dir(dir).unwrap().next().is_none()
    }

    fn there(path: &Path) -> bool {
        fs::symlink_metadata(path).is_ok()
    }

    fn home(dir: &TempDir) -> PathBuf {
        dir.path().join("hades-viewer")
    }

    fn sock(dir: &TempDir) -> PathBuf {
        home(dir).join("hook.sock")
    }

    fn open(dir: &Path) -> Result<Channel, ChannelOff> {
        Channel::open(Some(dir.as_os_str()))
    }

    /// A channel whose connections end for every reason but the time.
    fn opened(dir: &TempDir) -> Channel {
        let mut channel = open(dir.path()).unwrap();
        channel.limit = NO_LIMIT;
        channel
    }

    /// Why there is no channel, as the page shows it.
    fn off(result: Result<Channel, ChannelOff>) -> String {
        match result {
            Ok(_) => panic!("the channel is on"),
            Err(off) => off.to_string(),
        }
    }

    /// A pairing in which `s1` is picked and a node is open.
    fn pairing() -> Arc<Pairing> {
        let pairing = Pairing::new("laptop_kb".to_owned());
        let start = HookMessage::SessionStart {
            session: "s1".to_owned(),
            source: None,
            folder: None,
            title: None,
        };
        pairing.hear(start, Utc::now());
        assert!(pairing.pick("s1", true).is_ok());
        let view = OpenView {
            graph: Some("papers".to_owned()),
            node: Some(Named {
                id: "documents/one".to_owned(),
                name: Some("one".to_owned()),
            }),
            edge: None,
            workspace: None,
            document: None,
        };
        let post = ViewPost {
            tab: "t1".to_owned(),
            view: Some(view),
        };
        pairing.show(post, Utc::now());
        Arc::new(pairing)
    }

    fn run(channel: Channel) -> JoinHandle<()> {
        tokio::spawn(channel.run(pairing()))
    }

    async fn stop(running: JoinHandle<()>) {
        running.abort();
        assert!(running.await.unwrap_err().is_cancelled());
    }

    async fn connect(path: &Path) -> UnixStream {
        UnixStream::connect(path).await.unwrap()
    }

    /// All that comes back until the viewer closes. A close with unread input
    /// reaches the client as a reset, and a reset is a close here.
    async fn rest(stream: &mut UnixStream) -> Vec<u8> {
        let mut reply = Vec::new();
        let read = tokio::time::timeout(PATIENCE, stream.read_to_end(&mut reply)).await;
        if let Err(error) = read.expect("the viewer did not close the connection") {
            assert_eq!(error.kind(), ErrorKind::ConnectionReset);
        }
        reply
    }

    /// Send bytes, leave the sending side open, and take what comes back.
    async fn ask(path: &Path, bytes: &[u8]) -> String {
        let mut stream = connect(path).await;
        // The viewer may close before it has read everything.
        let _ = stream.write_all(bytes).await;
        String::from_utf8(rest(&mut stream).await).unwrap()
    }

    /// The same, but the sending side closes after the bytes.
    async fn ask_and_stop(path: &Path, bytes: &[u8]) -> String {
        let mut stream = connect(path).await;
        stream.write_all(bytes).await.unwrap();
        stream.shutdown().await.unwrap();
        String::from_utf8(rest(&mut stream).await).unwrap()
    }

    /// Any session that is not picked gets this, so it proves that a line was
    /// heard and answered, as often as it is sent.
    async fn answers(path: &Path) -> bool {
        let line = b"{\"event\":\"SessionEnd\",\"session\":\"other\"}\n";
        ask(path, line).await == "{\"packet\":null}\n"
    }

    #[tokio::test]
    async fn the_socket_and_its_folder_are_private() {
        let dir = runtime();
        let channel = opened(&dir);
        assert_eq!(mode(&home(&dir)), 0o700);
        assert_eq!(mode(&sock(&dir)), 0o600);
        assert_eq!(mode(&home(&dir).join("hook.lock")), 0o600);
        assert_eq!(
            socket_path(Some(dir.path().as_os_str())).unwrap(),
            sock(&dir)
        );
        drop(channel);
    }

    #[tokio::test]
    async fn a_line_in_gives_a_line_out() {
        let dir = runtime();
        let pairing = pairing();
        let _running = tokio::spawn(opened(&dir).run(pairing.clone()));

        let reply = ask(&sock(&dir), PROMPT).await;

        let line = reply.strip_suffix('\n').expect("the reply ends its line");
        assert!(!line.contains('\n'), "{reply}");
        let packet = serde_json::from_str::<HookReply>(line).unwrap().packet;
        let packet = packet.expect("a picked session gets the packet");
        assert!(packet.contains("documents/one"), "{packet}");
        let sent = pairing.list(Utc::now()).sessions.remove(0).last_packet;
        assert_eq!(packet, sent.unwrap().text);
    }

    #[tokio::test]
    async fn without_a_private_runtime_directory_there_is_no_socket() {
        for unnamed in [None, Some(""), Some("run/user"), Some(".")] {
            let unnamed = unnamed.map(OsStr::new);
            assert_eq!(off(Channel::open(unnamed)), NO_DIR, "{unnamed:?}");
            assert_eq!(socket_path(unnamed).unwrap_err().to_string(), NO_DIR);
        }

        let dir = runtime();
        let missing = dir.path().join("missing");
        assert_eq!(off(open(&missing)), OPEN_TO_OTHERS);
        assert!(is_empty(dir.path()));

        let file = dir.path().join("file");
        fs::write(&file, "").unwrap();
        // Only its type is wrong.
        chmod(&file, 0o700);
        assert_eq!(off(open(&file)), OPEN_TO_OTHERS);

        for shared in [0o750, 0o701, 0o720, 0o704, 0o1777] {
            let dir = runtime();
            chmod(dir.path(), shared);
            assert_eq!(off(open(dir.path())), OPEN_TO_OTHERS, "{shared:o}");
            let path = socket_path(Some(dir.path().as_os_str()));
            assert_eq!(path.unwrap_err().to_string(), OPEN_TO_OTHERS);
            assert!(is_empty(dir.path()), "{shared:o}");
        }
    }

    /// `lstat` follows a link whose path ends in a slash.
    #[tokio::test]
    async fn a_link_to_a_good_runtime_directory_is_refused_however_it_ends() {
        let dir = runtime();
        let good = dir.path().join("good");
        folder(&good, 0o700);
        let link = dir.path().join("link");
        symlink(&good, &link).unwrap();
        for end in ["", "/", "//", "/.", "/./", "/.//./"] {
            let mut path = link.clone().into_os_string();
            path.push(end);
            assert_eq!(off(Channel::open(Some(&path))), OPEN_TO_OTHERS, "{end:?}");
            assert!(is_empty(&good), "{end:?}");
        }
        // The same endings are no fault in a folder that is not a link.
        for end in ["/", "/./"] {
            let mut path = good.clone().into_os_string();
            path.push(end);
            let path = socket_path(Some(&path)).unwrap();
            assert_eq!(path, good.join("hades-viewer/hook.sock"));
        }
    }

    #[test]
    fn a_folder_of_another_user_is_refused() {
        let dir = runtime();
        let own = own_uid();
        assert!(check_private(dir.path(), own).is_ok());
        let refused = check_private(dir.path(), own.wrapping_add(1));
        assert_eq!(refused.unwrap_err().to_string(), OPEN_TO_OTHERS);
    }

    #[tokio::test]
    async fn a_folder_of_ours_that_others_can_open_is_refused() {
        let dir = runtime();
        folder(&home(&dir), 0o755);
        assert_eq!(off(open(dir.path())), OPEN_TO_OTHERS);
        assert_eq!(mode(&home(&dir)), 0o755);
        assert!(is_empty(&home(&dir)));
    }

    #[tokio::test]
    async fn a_link_in_place_of_our_folder_is_refused() {
        let dir = runtime();
        let elsewhere = runtime();
        symlink(elsewhere.path(), home(&dir)).unwrap();
        assert_eq!(off(open(dir.path())), OPEN_TO_OTHERS);
        assert!(is_empty(elsewhere.path()));
    }

    #[tokio::test]
    async fn a_path_too_long_for_a_socket_makes_nothing() {
        let dir = runtime();
        // Longest first, so that the good one leaves nothing for the bad one.
        for (bytes, good) in [(108, false), (107, true)] {
            let around = dir.path().as_os_str().len() + "//hades-viewer/hook.sock".len();
            let long = dir.path().join("x".repeat(bytes - around));
            folder(&long, 0o700);
            let result = open(&long);
            if good {
                let path = result.unwrap().path.clone();
                assert_eq!(path.as_os_str().len(), bytes);
            } else {
                assert_eq!(off(result), TOO_LONG);
                assert!(is_empty(&long));
            }
        }
    }

    #[tokio::test]
    async fn a_socket_left_behind_is_taken_over() {
        let dir = runtime();
        folder(&home(&dir), 0o700);
        drop(StdListener::bind(sock(&dir)).unwrap());
        assert!(there(&sock(&dir)));

        let _running = run(opened(&dir));

        assert!(ask(&sock(&dir), PROMPT).await.contains("documents/one"));
    }

    #[tokio::test]
    async fn a_second_viewer_does_not_take_the_socket() {
        let dir = runtime();
        let _running = run(opened(&dir));
        assert_eq!(off(open(dir.path())), IN_USE);
        assert_eq!(off(open(dir.path())), IN_USE);
        assert!(ask(&sock(&dir), PROMPT).await.contains("documents/one"));
    }

    #[tokio::test]
    async fn a_plain_file_is_not_removed() {
        let dir = runtime();
        folder(&home(&dir), 0o700);
        fs::write(sock(&dir), "mine").unwrap();
        assert_eq!(off(open(dir.path())), NOT_A_SOCKET);
        assert_eq!(fs::read(sock(&dir)).unwrap(), b"mine");
    }

    /// Also when it leads to a real socket.
    #[tokio::test]
    async fn a_link_in_place_of_the_socket_is_not_removed() {
        let dir = runtime();
        folder(&home(&dir), 0o700);
        let real = dir.path().join("real.sock");
        let _listener = StdListener::bind(&real).unwrap();
        symlink(&real, sock(&dir)).unwrap();
        assert_eq!(off(open(dir.path())), NOT_A_SOCKET);
        assert_eq!(fs::read_link(sock(&dir)).unwrap(), real);
        assert!(there(&real));
    }

    #[tokio::test]
    async fn a_link_in_place_of_the_lock_is_not_followed() {
        let dir = runtime();
        folder(&home(&dir), 0o700);
        let target = dir.path().join("target");
        symlink(&target, home(&dir).join("hook.lock")).unwrap();
        // One link that leads nowhere, then the same one to a file.
        for exists in [false, true] {
            if exists {
                fs::write(&target, "").unwrap();
            }
            assert!(matches!(open(dir.path()), Err(ChannelOff::Io(_))));
            assert_eq!(there(&target), exists);
            assert!(!there(&sock(&dir)));
        }
    }

    /// An open for writing waits until a FIFO has a reader.
    #[tokio::test]
    async fn a_fifo_in_place_of_the_lock_is_refused_at_once() {
        let dir = runtime();
        folder(&home(&dir), 0o700);
        let fifo = home(&dir).join("hook.lock");
        let name = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a C string that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let mut reader = None;
        for with_reader in [false, true] {
            if with_reader {
                let mut options = OpenOptions::new();
                options.read(true).custom_flags(libc::O_NONBLOCK);
                reader = Some(options.open(&fifo).unwrap());
            }
            // On a thread of its own, so that an open that waits fails this test
            // and does not hang the others.
            let (tell, told) = std::sync::mpsc::channel();
            let path = dir.path().to_owned();
            let runtime = tokio::runtime::Handle::current();
            std::thread::spawn(move || {
                let _runtime = runtime.enter();
                let _ = tell.send(matches!(open(&path), Err(ChannelOff::Io(_))));
            });
            let refused = told.recv_timeout(PATIENCE).expect("the open hangs");
            assert!(refused, "with a reader: {with_reader}");
            assert!(!there(&sock(&dir)));
        }
        drop(reader);
    }

    #[tokio::test]
    async fn the_socket_is_gone_after_a_stop() {
        let dir = runtime();
        let running = run(opened(&dir));
        assert!(answers(&sock(&dir)).await);
        stop(running).await;
        assert!(!there(&sock(&dir)));
        // The lock is free again.
        drop(opened(&dir));
    }

    #[tokio::test]
    async fn the_socket_is_gone_when_the_channel_never_ran() {
        let dir = runtime();
        drop(opened(&dir));
        assert!(!there(&sock(&dir)));
        let never_polled = opened(&dir).run(pairing());
        assert!(there(&sock(&dir)));
        drop(never_polled);
        assert!(!there(&sock(&dir)));
        drop(opened(&dir));
    }

    /// If the lock went first, the file that goes could be the next viewer's.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_viewer_that_stops_leaves_the_next_ones_socket() {
        let dir = runtime();
        let handle = tokio::runtime::Handle::current();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let _runtime = handle.enter();
                    for _ in 0..500 {
                        match open(dir.path()) {
                            Ok(channel) => {
                                std::thread::yield_now();
                                assert!(there(&channel.path), "another viewer removed it");
                            }
                            Err(ChannelOff::InUse) => std::thread::yield_now(),
                            Err(off) => panic!("{off}"),
                        }
                    }
                });
            }
        });
    }

    #[tokio::test]
    async fn an_open_connection_ends_with_the_channel() {
        let dir = runtime();
        let running = run(opened(&dir));
        let mut client = connect(&sock(&dir)).await;
        // Accepted after the first, so the first is open by now.
        assert!(answers(&sock(&dir)).await);
        stop(running).await;
        assert!(rest(&mut client).await.is_empty());
    }

    #[tokio::test]
    async fn a_long_or_broken_line_gets_no_reply() {
        let dir = runtime();
        let _running = run(opened(&dir));
        let mut long = vec![b' '; 9_000 - PROMPT.len()];
        long.extend_from_slice(PROMPT);
        let broken: [&[u8]; 6] = [
            &long,
            &[b'x'; 9_000],
            b"not json\n",
            b"\n",
            b"\xff\xfe\n",
            b"{\"event\":\"Stop\",\"session\":\"s1\"}\n",
        ];
        for line in broken {
            let shown = String::from_utf8_lossy(&line[..line.len().min(40)]);
            assert_eq!(ask(&sock(&dir), line).await, "", "{shown}");
            assert!(answers(&sock(&dir)).await);
        }
        // The packet was not spent on a line that got no reply.
        assert!(ask(&sock(&dir), PROMPT).await.contains("documents/one"));
    }

    #[tokio::test]
    async fn a_line_that_stops_before_its_end_gets_no_reply() {
        let dir = runtime();
        let _running = run(opened(&dir));
        for line in [PROMPT.strip_suffix(b"\n").unwrap(), b""] {
            assert_eq!(ask_and_stop(&sock(&dir), line).await, "");
            assert!(answers(&sock(&dir)).await);
        }
    }

    /// The limit that a running viewer has. Only its lower end is timed: how
    /// late a close is seen depends on the machine.
    #[tokio::test]
    async fn a_client_that_never_ends_its_line_gets_one_second() {
        let dir = runtime();
        let channel = open(dir.path()).unwrap();
        assert_eq!(channel.limit, Duration::from_secs(1));
        let _running = run(channel);
        let before = Instant::now();
        let mut waiting = Vec::new();
        for index in 0..MAX_CONNECTIONS {
            let mut client = connect(&sock(&dir)).await;
            // Half of them send nothing at all. After a stall the write can come
            // too late, and that is no fault.
            if index % 2 == 0 {
                let _ = client.write_all(b"{\"event\":").await;
            }
            waiting.push(client);
        }
        for client in &mut waiting {
            assert!(rest(client).await.is_empty());
            assert!(before.elapsed() >= Duration::from_secs(1));
        }
        // Their places are free again. A stall can cost one good line its own
        // second, so it is sent until it is answered.
        while !answers(&sock(&dir)).await {
            assert!(before.elapsed() < PATIENCE, "no place came free");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn the_longest_line_is_answered() {
        let dir = runtime();
        let _running = run(opened(&dir));
        for (length, answered) in [(MAX_LINE + 1, false), (MAX_LINE, true)] {
            let mut line = vec![b' '; length + 1 - PROMPT.len()];
            line.extend_from_slice(PROMPT);
            let reply = ask(&sock(&dir), &line).await;
            assert_eq!(reply.contains("documents/one"), answered, "{length}");
        }
    }

    #[tokio::test]
    async fn a_ninth_connection_is_closed() {
        let dir = runtime();
        let _running = run(opened(&dir));
        let mut idle = Vec::new();
        for _ in 0..MAX_CONNECTIONS {
            idle.push(connect(&sock(&dir)).await);
        }
        assert_eq!(ask(&sock(&dir), PROMPT).await, "");
        // One that ends makes room for one.
        let mut first = idle.remove(0);
        first.shutdown().await.unwrap();
        assert!(rest(&mut first).await.is_empty());
        assert!(ask(&sock(&dir), PROMPT).await.contains("documents/one"));
    }

    #[tokio::test]
    async fn every_way_out_makes_room() {
        let dir = runtime();
        let _running = run(opened(&dir));
        for _ in 0..3 * MAX_CONNECTIONS {
            assert!(answers(&sock(&dir)).await);
            assert_eq!(ask(&sock(&dir), b"not json\n").await, "");
            drop(connect(&sock(&dir)).await);
        }
        assert!(answers(&sock(&dir)).await);
    }

    #[test]
    fn another_users_connection_gets_no_reply() {
        assert!(admits(Some(1000), 1000));
        assert!(!admits(Some(1001), 1000));
        assert!(!admits(Some(0), 1000));
        assert!(!admits(None, 1000));
        assert!(!admits(None, 0));
    }

    /// What was logged, as text.
    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);

    impl Write for Log {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn nothing_about_a_session_is_logged() {
        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        // With one dispatcher alive, tracing asks only the thread that first
        // reaches a log line whether anyone listens, and another test's thread
        // says no for good. A second one makes it ask them all.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        // The test and the channel share this one thread.
        let _guard = tracing::subscriber::set_default(subscriber);

        let dir = runtime();
        let pairing = pairing();
        let _running = tokio::spawn(opened(&dir).run(pairing.clone()));
        let start = b"{\"event\":\"SessionStart\",\"session\":\"MARKER-id\",\
            \"folder\":\"/MARKER-folder\",\"title\":\"MARKER-title\"}\n";
        assert_eq!(ask(&sock(&dir), start).await, "{\"packet\":null}\n");
        assert!(pairing.pick("MARKER-id", true).is_ok());
        let prompt = b"{\"event\":\"UserPromptSubmit\",\"session\":\"MARKER-id\",\
            \"folder\":\"/MARKER-folder\",\"title\":\"MARKER-title\"}\n";
        assert!(ask(&sock(&dir), prompt).await.contains("documents/one"));
        let broken: [&[u8]; 3] = [
            b"MARKER-text\n",
            b"{\"event\":\"MARKER-event\",\"session\":\"MARKER-id\"}\n",
            b"{\"event\":\"SessionEnd\",\"session\":[\"MARKER-id\"]}\n",
        ];
        for line in broken {
            assert_eq!(ask(&sock(&dir), line).await, "");
        }
        let unended = b"{\"event\":\"SessionEnd\",\"session\":\"MARKER-id\"}";
        assert_eq!(ask_and_stop(&sock(&dir), unended).await, "");

        let log = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        assert!(!log.contains("MARKER"), "{log}");
        assert!(!log.contains("documents/one"), "{log}");
        // An empty log would prove nothing.
        let ours = log.lines().filter(|line| line.contains("channel"));
        assert_eq!(ours.count(), broken.len() + 1, "one line for each: {log}");
    }
}

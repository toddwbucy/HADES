//! The listening socket, as `serve()` in `services/extraction/server.py` set
//! it up: parent created, a stale socket replaced, anything else refused, and
//! the result group-connectable.

use std::io;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Group members (the `hades` group) connect; nobody else does. Connecting to
/// a Unix socket needs the write bit, so the ambient umask (often 022, which
/// leaves 0755) is not enough outside systemd's `UMask=0007`.
const SOCKET_MODE: u32 = 0o770;

#[derive(thiserror::Error, Debug)]
pub enum SocketError {
    #[error("failed to create socket directory {path}: {source}")]
    CreateDir { path: PathBuf, source: io::Error },
    // Python's message. Removing whatever sits at a misconfigured path could
    // delete a real file, so only a socket is ever replaced.
    #[error("Path {0} exists but is not a socket; refusing to remove")]
    NotASocket(PathBuf),
    #[error("failed to inspect {path}: {source}")]
    Inspect { path: PathBuf, source: io::Error },
    #[error("failed to create a socket staging directory in {path}: {source}")]
    Staging { path: PathBuf, source: io::Error },
    #[error("failed to move the socket into place at {path}: {source}")]
    Rename { path: PathBuf, source: io::Error },
    #[error("failed to bind {path}: {source}")]
    Bind { path: PathBuf, source: io::Error },
    #[error("failed to chmod {path} to 0770; aborting startup: {source}")]
    Chmod { path: PathBuf, source: io::Error },
}

/// Whether `path` itself (not a symlink's target) is a socket. `None` when
/// nothing is there.
fn socket_at(path: &Path) -> io::Result<Option<bool>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => Ok(Some(meta.file_type().is_socket())),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Bind the service socket at `path`. Must run inside a tokio runtime.
///
/// The socket is bound inside a fresh 0700 staging directory next to `path`,
/// set to 0770 there, and only then renamed onto `path`. `bind` creates the
/// file with `0777 & !umask`, so binding at `path` and chmodding afterwards
/// left a window in which, under a permissive umask, any local user could
/// connect (and the kernel would queue that connection). In the staging
/// directory nobody else can reach it, and `rename` replaces a stale socket
/// atomically instead of a remove followed by a bind.
///
/// A symlink counts as "not a socket", even one pointing at a socket: Python
/// followed it with `Path.exists`, but replacing a link to somewhere else is
/// not what replacing a stale socket means.
///
/// Residual races, both of which need write access to the socket's parent
/// directory (which is the service's own, `/run/hades`): something can be
/// put at `path` between the `socket_at` check and the `rename`, and the
/// rename then replaces it; and a symlinked parent directory (or ancestor)
/// is followed, as `create_dir_all` and `bind` follow it.
pub fn bind_socket(path: &Path) -> Result<tokio::net::UnixListener, SocketError> {
    let parent = match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent,
        None => Path::new("."),
    };
    std::fs::create_dir_all(parent).map_err(|source| SocketError::CreateDir {
        path: parent.to_path_buf(),
        source,
    })?;
    // Refuse a non-socket before creating anything.
    check_replaceable(path)?;

    // `tempdir_in` creates the directory 0700 whatever the umask, and removes
    // it (and anything left in it) when dropped, on every exit below. The
    // short names keep the staged path within `sun_path`'s 108 bytes for any
    // final path within about 12 bytes of that limit.
    let staging = tempfile::Builder::new()
        .prefix(".hx")
        .rand_bytes(6)
        .tempdir_in(parent)
        .map_err(|source| SocketError::Staging {
            path: parent.to_path_buf(),
            source,
        })?;
    let staged = staging.path().join("s");
    let listener = tokio::net::UnixListener::bind(&staged).map_err(|source| SocketError::Bind {
        path: path.to_path_buf(),
        source,
    })?;
    std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(SOCKET_MODE)).map_err(
        |source| SocketError::Chmod {
            path: path.to_path_buf(),
            source,
        },
    )?;
    // Checked again just before the rename, which would otherwise replace a
    // regular file that appeared meanwhile without a word.
    check_replaceable(path)?;
    std::fs::rename(&staged, path).map_err(|source| SocketError::Rename {
        path: path.to_path_buf(),
        source,
    })?;
    // The listener keeps the socket's inode, not its name: connections to
    // `path` reach it. Removing the now-empty staging directory is all the
    // drop does; a failure there leaves an empty 0700 directory behind.
    if let Err(e) = staging.close() {
        tracing::warn!("failed to remove the socket staging directory: {e}");
    }
    Ok(listener)
}

/// Nothing at `path`, or a socket the rename may replace.
fn check_replaceable(path: &Path) -> Result<(), SocketError> {
    match socket_at(path) {
        Ok(None | Some(true)) => Ok(()),
        Ok(Some(false)) => Err(SocketError::NotASocket(path.to_path_buf())),
        Err(source) => Err(SocketError::Inspect {
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Remove the socket at shutdown, if what is there is still a socket.
pub fn remove_socket(path: &Path) -> io::Result<()> {
    match socket_at(path)? {
        Some(true) => std::fs::remove_file(path),
        _ => Ok(()),
    }
}

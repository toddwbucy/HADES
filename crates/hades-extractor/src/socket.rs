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
    #[error("failed to remove stale socket {path}: {source}")]
    RemoveStale { path: PathBuf, source: io::Error },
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
/// A symlink counts as "not a socket", even one pointing at a socket: Python
/// followed it with `Path.exists`, but removing a link to somewhere else is
/// not what replacing a stale socket means.
pub fn bind_socket(path: &Path) -> Result<tokio::net::UnixListener, SocketError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|source| SocketError::CreateDir {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    match socket_at(path) {
        Ok(None) => {}
        Ok(Some(true)) => {
            std::fs::remove_file(path).map_err(|source| SocketError::RemoveStale {
                path: path.to_path_buf(),
                source,
            })?;
        }
        Ok(Some(false)) => return Err(SocketError::NotASocket(path.to_path_buf())),
        Err(source) => {
            return Err(SocketError::Inspect {
                path: path.to_path_buf(),
                source,
            });
        }
    }

    let listener = tokio::net::UnixListener::bind(path).map_err(|source| SocketError::Bind {
        path: path.to_path_buf(),
        source,
    })?;
    if let Err(source) =
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(SOCKET_MODE))
    {
        // Never advertise a socket group clients cannot use, and leave nothing
        // behind for the next start to find.
        drop(listener);
        let _ = std::fs::remove_file(path);
        return Err(SocketError::Chmod {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(listener)
}

/// Remove the socket at shutdown, if what is there is still a socket.
pub fn remove_socket(path: &Path) -> io::Result<()> {
    match socket_at(path)? {
        Some(true) => std::fs::remove_file(path),
        _ => Ok(()),
    }
}

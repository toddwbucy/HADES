//! Socket binding: the parent is created, a stale socket is replaced, any
//! other file is refused, and the socket ends up group-connectable (0770).
//! Ported from `serve()` in `services/extraction/server.py`.

use std::os::unix::fs::{FileTypeExt, PermissionsExt};

use hades_extractor::socket::bind_socket;

#[tokio::test]
async fn stale_socket_is_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extractor.sock");
    // A listener that went away without removing its file: what a crashed
    // service leaves behind.
    drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
    assert!(
        std::fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_socket()
    );

    let listener = bind_socket(&path).expect("a stale socket is replaced");
    let accept = tokio::spawn(async move { listener.accept().await.map(|_| ()) });
    tokio::net::UnixStream::connect(&path)
        .await
        .expect("the new socket accepts connections");
    accept.await.unwrap().unwrap();
}

#[tokio::test]
async fn regular_file_at_socket_path_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extractor.sock");
    std::fs::write(&path, b"not a socket").unwrap();

    let err = bind_socket(&path).expect_err("a regular file must not be removed");
    let msg = err.to_string();
    assert!(msg.contains("not a socket"), "{msg}");
    assert!(msg.contains("refusing to remove"), "{msg}");
    assert_eq!(std::fs::read(&path).unwrap(), b"not a socket");
}

#[tokio::test]
async fn socket_mode_is_0770() {
    let dir = tempfile::tempdir().unwrap();
    // The parent does not exist yet: the service creates it.
    let path = dir.path().join("run").join("hades").join("extractor.sock");

    let _listener = bind_socket(&path).unwrap();
    let meta = std::fs::symlink_metadata(&path).unwrap();
    assert!(meta.file_type().is_socket());
    assert_eq!(meta.permissions().mode() & 0o7777, 0o770);
}

/// The socket is bound inside a private staging directory and renamed into
/// place only once it is 0770, so no observer of the final path ever sees it
/// with another mode, and the staging directory is gone when `bind_socket`
/// returns.
///
/// An observer thread polls the final path for the whole call, many times
/// over, replacing a stale socket each time. A bind-then-chmod at the final
/// path would let it see the umask's mode; it can only miss that window, never
/// invent one, so the test cannot fail spuriously.
#[tokio::test]
async fn socket_is_never_visible_with_open_mode() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("extractor.sock");
    let done = Arc::new(AtomicBool::new(false));
    let observer = {
        let (path, done) = (path.clone(), done.clone());
        std::thread::spawn(move || {
            let mut seen = std::collections::BTreeSet::new();
            while !done.load(Ordering::Relaxed) {
                if let Ok(meta) = std::fs::symlink_metadata(&path) {
                    seen.insert((
                        meta.file_type().is_socket(),
                        meta.permissions().mode() & 0o7777,
                    ));
                }
            }
            seen
        })
    };

    for _ in 0..200 {
        let listener = bind_socket(&path).unwrap();
        let meta = std::fs::symlink_metadata(&path).unwrap();
        assert!(meta.file_type().is_socket());
        assert_eq!(meta.permissions().mode() & 0o7777, 0o770);
        // Only the socket is left in the parent: no staging directory.
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("extractor.sock")]);
        // The file stays behind as a stale socket for the next round.
        drop(listener);
    }
    done.store(true, Ordering::Relaxed);
    let seen = observer.join().unwrap();
    assert_eq!(
        seen,
        [(true, 0o770)].into_iter().collect(),
        "modes observed at the final path"
    );
}

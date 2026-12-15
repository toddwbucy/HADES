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

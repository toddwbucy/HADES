//! The ArangoDB password as its own type (s34).

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// An ArangoDB password that never shows itself in diagnostics.
///
/// s34 has the daemon hold one password per MCP account, so a stray `{:?}` on
/// a config would leak many of them. There is deliberately no `Display`,
/// `Serialize` or `Deserialize`: reading the value takes an explicit
/// [`expose`](Self::expose), which is easy to find and review.
#[derive(Clone, PartialEq, Eq)]
pub struct Password(String);

impl Password {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The secret itself, for building credentials. Never log the result.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Password {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<hidden>")
    }
}

impl From<String> for Password {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for Password {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

/// Open a password file so that its caller can check and read the same file.
///
/// `None` means the path holds a link or a socket, which can be refused but not
/// opened. The caller checks the type and the mode on the returned handle: a
/// check on the path says nothing about the file a later open finds (s34).
///
/// `O_NOFOLLOW`: what a link points at can be changed by someone who cannot
/// write the folder the link is in. `O_NONBLOCK`: a FIFO opens at once instead
/// of waiting for a writer, which would hang the daemon's startup, and the
/// caller's type check then refuses it. Neither changes the read of a regular
/// file.
pub fn open_password_file(path: &Path) -> io::Result<Option<File>> {
    let opened = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path);
    match opened {
        Ok(file) => Ok(Some(file)),
        // A link, and a socket.
        Err(e) if matches!(e.raw_os_error(), Some(libc::ELOOP | libc::ENXIO)) => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::Password;

    #[test]
    fn a_password_prints_as_hidden() {
        let password = Password::new("s3cret-value");
        assert_eq!(format!("{password:?}"), "<hidden>");
        assert_eq!(password.expose(), "s3cret-value");
    }

    #[test]
    fn a_config_never_prints_its_password() {
        let mut config = crate::config::HadesConfig::default();
        config.database.password = Some("s3cret-value".into());
        let shown = format!("{config:?}");
        assert!(!shown.contains("s3cret-value"), "{shown}");
        assert!(shown.contains("<hidden>"), "{shown}");
    }
}

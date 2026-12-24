//! The secrets `hades user` makes, and where it gets the ArangoDB root
//! password (s35).
//!
//! Every secret is a [`Password`], so a stray `{:?}` prints `<hidden>`. No
//! message here carries a value that was read or made.

// The crate is a binary, so an item that nothing calls is dead code, and the
// first caller is `hades user add`. s35 Task 4 adds it and removes this line.
#![allow(dead_code)]

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use hades_core::config::Password;
use sha2::{Digest, Sha256};

use super::mcp_accounts::read_secret_file;

/// The environment variable that may hold the ArangoDB root password.
pub const ROOT_PASSWORD_ENV: &str = "ARANGO_ROOT_PASSWORD";

/// The kernel's random source. It needs no dependency, and a read after boot
/// neither blocks nor returns less than was asked.
const RANDOM_SOURCE: &str = "/dev/urandom";

/// 32 bytes from /dev/urandom as 64 lowercase hex characters.
pub fn random_secret() -> Result<Password> {
    Ok(Password::new(random_hex(32)?))
}

/// `bytes` random bytes as lowercase hex, for ids and temporary names. Not a
/// secret: the result is a plain `String`, which prints.
pub fn random_hex(bytes: usize) -> Result<String> {
    let mut buffer = vec![0u8; bytes];
    File::open(RANDOM_SOURCE)
        .and_then(|mut source| source.read_exact(&mut buffer))
        .with_context(|| format!("{RANDOM_SOURCE} cannot be read"))?;
    Ok(hex(&buffer))
}

/// The `token_sha256` of `token`: 64 lowercase hex.
pub fn sha256_hex(token: &Password) -> String {
    hex(&Sha256::digest(token.expose().as_bytes()))
}

/// The ArangoDB root password, from exactly one of the two places. `env_value`
/// is a parameter so that no test changes the process environment.
pub fn root_password(file: Option<&Path>, env_value: Option<String>) -> Result<Password> {
    match (file, env_value) {
        // Neither place wins quietly: the operator would not know which
        // password was tried.
        (Some(_), Some(_)) => anyhow::bail!(
            "the ArangoDB root password is given twice: use {ROOT_PASSWORD_ENV} or \
             --root-password-file, not both"
        ),
        (None, None) => anyhow::bail!(
            "no ArangoDB root password: set {ROOT_PASSWORD_ENV} or give --root-password-file"
        ),
        (None, Some(value)) => {
            anyhow::ensure!(
                !value.is_empty(),
                "{ROOT_PASSWORD_ENV} is empty: set it to the ArangoDB root password or give \
                 --root-password-file"
            );
            Ok(Password::new(value))
        }
        // Stricter than a user's file: root's password is for its owner alone.
        (Some(path), None) => read_secret_file("the ArangoDB root user", path, 0o077),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use std::fs::Permissions;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    #[test]
    fn a_secret_is_64_hex_and_prints_as_hidden() {
        let (a, b) = (random_secret().unwrap(), random_secret().unwrap());
        // No message on any assertion here: a failure would print the secret.
        for s in [&a, &b] {
            assert_eq!(s.expose().len(), 64);
            assert!(
                s.expose()
                    .bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            );
        }
        assert!(a != b);
        assert_eq!(format!("{a:?}"), "<hidden>");
        assert_eq!(
            sha256_hex(&Password::new("abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn the_root_password_comes_from_exactly_one_place() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("root.pw");
        std::fs::write(&file, "from-file-s3cret\n").unwrap();
        std::fs::set_permissions(&file, Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            root_password(Some(&file), None).unwrap().expose(),
            "from-file-s3cret"
        );
        assert_eq!(
            root_password(None, Some("from-env-s3cret".into()))
                .unwrap()
                .expose(),
            "from-env-s3cret"
        );
        let both = root_password(Some(&file), Some("from-env-s3cret".into())).unwrap_err();
        let neither = root_password(None, None).unwrap_err();
        let empty = root_password(None, Some(String::new())).unwrap_err();
        for m in [
            format!("{both:#}"),
            format!("{neither:#}"),
            format!("{empty:#}"),
        ] {
            assert!(
                m.contains("ARANGO_ROOT_PASSWORD") && m.contains("--root-password-file"),
                "{m}"
            );
            assert!(!m.contains("s3cret"), "{m}");
        }
        // Stricter than a user's file: the group may not read root's password.
        std::fs::set_permissions(&file, Permissions::from_mode(0o640)).unwrap();
        let m = format!("{:#}", root_password(Some(&file), None).unwrap_err());
        assert!(
            m.contains("group or others") && !m.contains("s3cret"),
            "{m}"
        );
    }
}

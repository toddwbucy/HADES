//! The client certificates that `hades user` makes, and the identity folder that
//! carries one to the user's machine (g9 design, 5.2 and 5.3).
//!
//! Three parts: [`issue`] makes a key and its certificate, [`EndpointCert`] is
//! the endpoint's own certificate that goes along, and [`write_identity_dir`]
//! writes the folder. A private key exists here in memory and in that folder.
//! No message shows a key, a token or a certificate.

use std::fmt;
use std::fs::{DirBuilder, File};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate, TimeDelta};
use hades_core::config::{Password, open_password_file};
use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;

use super::mcp_client_certs::CertFingerprint;
use super::user_store::{
    check_writers, effective_uid, folder_of, new_private_file, read_regular, set_mode,
    sync_folder_of, temporary_name, token_file_hash, write_atomic,
};

/// The stated lifetime of a client certificate (g9 design, 5.3).
pub const CLIENT_CERT_DAYS: i64 = 825;

/// The names in an identity folder. The front end reads them (g9 design, 5.2).
pub const CERT_FILE: &str = "client.crt";
pub const KEY_FILE: &str = "client.key";
pub const TOKEN_FILE: &str = "client.token";
pub const ENDPOINT_FILE: &str = "endpoint.crt";

/// The most that is read of the endpoint's certificate file. A certificate is
/// about 1 KiB, so more than this is another file.
const ENDPOINT_CERT_LIMIT: usize = 64 * 1024;

// ── the client's certificate ───────────────────────────────────────

/// A new key and its self-signed certificate.
pub(crate) struct IssuedCert {
    cert_pem: String,
    key_pem: Password,
    fingerprint: CertFingerprint,
    not_after: NaiveDate,
}

impl IssuedCert {
    pub fn fingerprint(&self) -> CertFingerprint {
        self.fingerprint
    }

    /// The day the stated lifetime ends, at 00:00 UTC, for `cert_not_after`.
    pub fn not_after(&self) -> NaiveDate {
        self.not_after
    }
}

/// The fingerprint and the date, and neither the key nor the certificate.
impl fmt::Debug for IssuedCert {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IssuedCert")
            .field("fingerprint", &self.fingerprint)
            .field("not_after", &self.not_after)
            .finish_non_exhaustive()
    }
}

/// A new key and a certificate for the client `name`, from `today`, a UTC date.
///
/// Nothing on the endpoint reads a field of the certificate: it is found by its
/// fingerprint. The fields say what it is to a person who looks at the file.
pub(crate) fn issue(name: &str, today: NaiveDate) -> Result<IssuedCert> {
    let not_after = today
        .checked_add_signed(TimeDelta::days(CLIENT_CERT_DAYS))
        .context("the end date of the certificate is out of range")?;
    // A new name and not a change of the default one, which holds a common name
    // of rcgen's own. The certificate goes to any server that asks for one, so
    // it names the client entry and no person, host or project.
    let mut subject = rcgen::DistinguishedName::new();
    subject.push(rcgen::DnType::CommonName, name);
    let mut params = rcgen::CertificateParams::default();
    params.distinguished_name = subject;
    params.extended_key_usages = vec![rcgen::ExtendedKeyUsagePurpose::ClientAuth];
    // Months and days fit a byte. Both are the start of the day in UTC.
    let midnight =
        |day: NaiveDate| rcgen::date_time_ymd(day.year(), day.month() as u8, day.day() as u8);
    params.not_before = midnight(today);
    params.not_after = midnight(not_after);

    // P-256, as the endpoint's own certificate. `KeyPair::generate` makes P-384.
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)
        .context("a client key cannot be made")?;
    let cert = params
        .self_signed(&key)
        .context("a client certificate cannot be made")?;
    Ok(IssuedCert {
        cert_pem: cert.pem(),
        key_pem: Password::new(key.serialize_pem()),
        fingerprint: CertFingerprint::of_der(cert.der()),
        not_after,
    })
}

// ── the endpoint's certificate ─────────────────────────────────────

/// The checked content of the file that holds the endpoint's own certificate.
///
/// It has no `Debug`, so nothing prints it. It is read once, before anything is
/// made, so that a wrong path stops the command while there is nothing to undo.
pub(crate) struct EndpointCert(Vec<u8>);

impl EndpointCert {
    /// Read and check `path`. No message repeats what the file holds: the path
    /// may be that of the key.
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let at = || format!("the endpoint's certificate {}", path.display());
        let cannot = || format!("{} cannot be read", at());
        // Links are followed, as `load_tls` follows them: one variable names
        // the file for both. The open then follows none and waits on no FIFO.
        let resolved = path.canonicalize().with_context(cannot)?;
        let file = open_password_file(&resolved).with_context(cannot)?;
        let regular = match file {
            Some(file) if file.metadata().with_context(cannot)?.is_file() => Some(file),
            _ => None,
        };
        let file = regular.with_context(|| format!("{} is not a regular file", at()))?;
        let mut content = Vec::new();
        file.take(ENDPOINT_CERT_LIMIT as u64 + 1)
            .read_to_end(&mut content)
            .with_context(cannot)?;
        ensure!(
            content.len() <= ENDPOINT_CERT_LIMIT,
            "{} is larger than {ENDPOINT_CERT_LIMIT} bytes, so it is another file",
            at()
        );
        // The words of every PEM label for a private key, whatever the kind, and
        // also in a block that is cut off. The PEM parser knows only three kinds
        // and passes over the others.
        const KEY_LABEL: &[u8] = b"PRIVATE KEY";
        ensure!(
            !content.windows(KEY_LABEL.len()).any(|w| w == KEY_LABEL),
            "{} holds a private key. The file is copied to the user's machine, so it must hold \
             certificates alone",
            at()
        );
        let mut certificates = 0;
        for certificate in CertificateDer::pem_slice_iter(&content) {
            // Without the cause, which can quote a line of the file.
            ensure!(certificate.is_ok(), "{} is not valid PEM", at());
            certificates += 1;
        }
        ensure!(certificates > 0, "{} holds no certificate", at());
        Ok(Self(content))
    }
}

// ── the identity folder ────────────────────────────────────────────

/// Name, content and mode of a file in the folder.
type NewFile<'a> = (&'a str, &'a [u8], u32);

/// Public: every server shows its certificate.
const ENDPOINT_MODE: u32 = 0o644;

/// Make `dir`, mode 0700, with its four files. Nothing may be at `dir`, and its
/// parent must be a folder that only this command's user can write.
///
/// The folder is made whole beside its path and then renamed, so a command that
/// is killed leaves nothing at `dir`. It can leave `.<name>.<hex>.new` beside
/// it, with a key that no client entry lists.
pub(crate) fn write_identity_dir(
    dir: &Path,
    issued: &IssuedCert,
    token: &Password,
    endpoint_cert: &EndpointCert,
) -> Result<()> {
    let dir = normal(dir);
    check_parent(&dir)?;
    let line = Password::new(format!("{}\n", token.expose()));
    write_whole(
        &dir,
        &[
            (CERT_FILE, issued.cert_pem.as_bytes(), 0o600),
            (KEY_FILE, issued.key_pem.expose().as_bytes(), 0o600),
            (TOKEN_FILE, line.expose().as_bytes(), 0o600),
            (ENDPOINT_FILE, &endpoint_cert.0, ENDPOINT_MODE),
        ],
    )
}

/// Make the folder `dir` with `files`, all of it or nothing.
fn write_whole(dir: &Path, files: &[NewFile<'_>]) -> Result<()> {
    ensure_free(dir)?;
    let new = make_beside(dir, files)?;
    put_in_place(&new, dir)?;
    // Not kept when this fails: the caller reports a failure, and a folder that
    // is there would stop the next run of a command that has no record of it.
    sync_folder_of(dir)
        .with_context(|| format!("identity folder {} cannot be synced", dir.display()))
        .map_err(|e| take_back(&new, dir, e))
}

/// Make the whole folder under a temporary name beside `dir`, and return it.
fn make_beside(dir: &Path, files: &[NewFile<'_>]) -> Result<PathBuf> {
    let cannot = || format!("identity folder {} cannot be made", dir.display());
    let name = dir.file_name().with_context(cannot)?;
    let new = dir.with_file_name(temporary_name(&name.to_string_lossy())?);
    make_folder(&new).with_context(cannot)?;
    fill(&new, files).map_err(|e| discard_folder(&new, e))?;
    Ok(new)
}

/// A new folder that is never open to others, not even before its mode is set.
fn make_folder(path: &Path) -> std::io::Result<()> {
    DirBuilder::new().mode(0o700).create(path)
}

/// Rename the finished folder `new` to `dir`, or remove it.
fn put_in_place(new: &Path, dir: &Path) -> Result<()> {
    // Linux renames a folder onto an EMPTY folder without an error, so the
    // rename alone does not keep an operator's folder. This look does. What
    // appears after it can only come from this user, who alone can write the
    // parent, and a folder with something in it stops the rename.
    ensure_free(dir)
        .and_then(|()| {
            std::fs::rename(new, dir)
                .with_context(|| format!("identity folder {} cannot be made", dir.display()))
        })
        .map_err(|e| discard_folder(new, e))
}

/// Remove the finished folder from `dir` after `error`. It goes back to its
/// temporary name `new` first and is taken apart there, so a command that is
/// killed meanwhile leaves no part of a folder at `dir`.
fn take_back(new: &Path, dir: &Path, error: anyhow::Error) -> anyhow::Error {
    match std::fs::rename(dir, new) {
        Ok(()) => discard_folder(new, error),
        Err(e) => error.context(format!(
            "identity folder {} is whole, but it is not in use and could not be removed ({e}): \
             remove it by hand",
            dir.display()
        )),
    }
}

/// Write `files` into the new folder `folder` and sync them and it.
fn fill(folder: &Path, files: &[NewFile<'_>]) -> Result<()> {
    let cannot = |path: &Path| format!("{} cannot be written", path.display());
    let handle = File::open(folder).with_context(|| cannot(folder))?;
    // It was made with this mode. A umask can only have taken bits away, and
    // this gives them back.
    set_mode(&handle, folder, 0o700).with_context(|| cannot(folder))?;
    for (name, content, mode) in files {
        let path = folder.join(name);
        let mut file = new_private_file(&path).with_context(|| cannot(&path))?;
        file.write_all(content)
            .and_then(|()| set_mode(&file, &path, *mode))
            .and_then(|()| file.sync_all())
            .with_context(|| cannot(&path))?;
    }
    handle.sync_all().with_context(|| cannot(folder))
}

/// Make `endpoint.crt` in `dir` a copy of `endpoint_cert`, when it is not one.
///
/// Only for a folder whose two hashes are the recorded ones: they prove that
/// this setup made it. This is the one file that may be replaced there. It is
/// public, and it is no part of what was issued. With an old or a wrong copy the
/// user could not connect, and the run that corrects it would report success
/// (g9).
pub(crate) fn update_endpoint_cert(dir: &Path, endpoint_cert: &EndpointCert) -> Result<()> {
    let path = dir.join(ENDPOINT_FILE);
    let held =
        std::fs::read(&path).with_context(|| format!("{} cannot be read", path.display()))?;
    if held == endpoint_cert.0 {
        return Ok(());
    }
    write_atomic(&path, &endpoint_cert.0, ENDPOINT_MODE, None, None)
}

/// Remove the folder `made` after `error`: the four files by their names, and
/// then the folder. Never recursively, so nothing that this command did not
/// write is deleted. When that fails too, the error names the folder, because
/// it may hold a key.
pub(crate) fn discard_folder(made: &Path, error: anyhow::Error) -> anyhow::Error {
    for name in [CERT_FILE, KEY_FILE, TOKEN_FILE, ENDPOINT_FILE] {
        // One that stays makes the removal of the folder fail, which is reported.
        let _ = std::fs::remove_file(made.join(name));
    }
    match std::fs::remove_dir(made) {
        Ok(()) => error,
        Err(e) => error.context(format!(
            "folder {} is unfinished, may hold a private key, and could not be removed ({e}): \
             remove it by hand",
            made.display()
        )),
    }
}

/// Refuse a path where anything is, a dangling link too.
fn ensure_free(dir: &Path) -> Result<()> {
    let at = || format!("identity folder {}", dir.display());
    match std::fs::symlink_metadata(dir) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("{} cannot be checked", at())),
        Ok(_) => bail!("{} already exists, and it is never written into", at()),
    }
}

/// Refuse a parent of `dir` that is missing, or that anyone but this command's
/// user can write: they could put another folder under the name.
pub(crate) fn check_parent(dir: &Path) -> Result<()> {
    check_parent_as(dir, effective_uid()?)
}

/// [`check_parent`] for a command that runs as user `me`.
fn check_parent_as(dir: &Path, me: u32) -> Result<()> {
    let dir = normal(dir);
    ensure!(
        dir.file_name().is_some(),
        "the path {} does not name a folder that can be made: give a new name in a folder that \
         exists",
        dir.display()
    );
    let parent = folder_of(&dir);
    let what = format!("the folder {} of the identity folder", parent.display());
    // A link is followed, as for the folder of the clients file.
    let meta = match std::fs::metadata(parent) {
        Ok(meta) => meta,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            bail!("{what} does not exist, and it is not made here")
        }
        Err(e) => return Err(e).with_context(|| format!("{what} cannot be read")),
    };
    ensure!(meta.is_dir(), "{what} is not a folder");
    check_writers(
        &what,
        meta.uid(),
        meta.mode(),
        me,
        "name one that only the user who runs this command can write",
    )
}

/// `dir` rebuilt from its components. That drops a trailing slash, which would
/// make a check of the path follow a link.
fn normal(dir: &Path) -> PathBuf {
    dir.components().collect()
}

/// The fingerprint of the certificate and the hash of the token in the identity
/// folder `dir`, or `None` when nothing is there. An error when it is not a
/// folder with all four files: without one of them the user cannot connect.
pub(crate) fn identity_dir_hashes(dir: &Path) -> Result<Option<(CertFingerprint, String)>> {
    let dir = normal(dir);
    let exists = || format!("identity folder {} exists", dir.display());
    match std::fs::symlink_metadata(&dir) {
        Ok(meta) if meta.is_dir() => {}
        Ok(_) => bail!("{} and is not a folder", exists()),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(e)
                .with_context(|| format!("identity folder {} cannot be read", dir.display()));
        }
    }
    let cannot_use = |file: &str| format!("{} and its {file} is missing or not usable", exists());
    for file in [CERT_FILE, KEY_FILE, TOKEN_FILE, ENDPOINT_FILE] {
        let whole = std::fs::symlink_metadata(dir.join(file))
            .is_ok_and(|meta| meta.is_file() && meta.len() > 0);
        ensure!(whole, cannot_use(file));
    }
    let cert = read_regular("certificate", &dir.join(CERT_FILE))
        .with_context(|| cannot_use(CERT_FILE))?
        // Without the parser's error, which can quote a line of the file.
        .and_then(|(pem, _)| CertificateDer::from_pem_slice(pem.as_bytes()).ok())
        .with_context(|| cannot_use(CERT_FILE))?;
    let token = token_file_hash(&dir.join(TOKEN_FILE))
        .with_context(|| cannot_use(TOKEN_FILE))?
        .with_context(|| cannot_use(TOKEN_FILE))?;
    Ok(Some((CertFingerprint::of_der(&cert), token)))
}

/// What the tests of the other `hades user` modules need of this one.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// The checked certificate of an endpoint that exists only here. The same
    /// one each time, as two runs of a command find it.
    pub(crate) fn endpoint_cert() -> EndpointCert {
        static PEM: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        EndpointCert(PEM.get_or_init(|| another_endpoint_cert().0).clone())
    }

    /// A new one each time.
    pub(crate) fn another_endpoint_cert() -> EndpointCert {
        let made = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        EndpointCert(made.cert.pem().into_bytes())
    }

    /// Whether `endpoint.crt` in `dir` is a copy of `cert`.
    pub(crate) fn holds_endpoint_cert(dir: &Path, cert: &EndpointCert) -> bool {
        std::fs::read(dir.join(ENDPOINT_FILE)).unwrap() == cert.0
    }

    /// Whether `client.key` in `dir` is the key of its `client.crt`.
    pub(crate) fn key_fits(dir: &Path) -> bool {
        use rustls_pki_types::PrivateKeyDer;
        let cert = CertificateDer::from_pem_file(dir.join(CERT_FILE)).unwrap();
        // No cause in the message: it could show a part of the key.
        let Ok(key) = PrivateKeyDer::from_pem_file(dir.join(KEY_FILE)) else {
            panic!("{KEY_FILE} holds no key");
        };
        let provider = crate::commands::mcp_tls::server_provider();
        let key = provider.key_provider.load_private_key(key).unwrap();
        rustls::sign::CertifiedKey::new(vec![cert], key)
            .keys_match()
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use std::fs::Permissions;
    use std::os::unix::fs::{PermissionsExt, symlink};

    use rustls::server::danger::ClientCertVerifier;
    use rustls_pki_types::UnixTime;

    use super::testing::{endpoint_cert, key_fits};
    use super::*;
    use crate::commands::mcp_client_certs::ListedClientCerts;
    use crate::commands::mcp_tls::server_provider;
    use crate::commands::user_secrets::sha256_hex;

    fn day() -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 12, 24).unwrap()
    }

    fn token() -> Password {
        Password::new("fake-t0ken")
    }

    fn write(dir: &Path) -> Result<()> {
        write_identity_dir(dir, &issue("laptop", day())?, &token(), &endpoint_cert())
    }

    fn mode_of(path: &Path) -> u32 {
        std::fs::symlink_metadata(path)
            .unwrap()
            .permissions()
            .mode()
            & 0o7777
    }

    fn set_mode(path: &Path, mode: u32) {
        std::fs::set_permissions(path, Permissions::from_mode(mode)).unwrap();
    }

    fn private_folder() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        // Set explicitly: with some umasks its group could write in it.
        set_mode(dir.path(), 0o700);
        dir
    }

    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    fn der_of(issued: &IssuedCert) -> CertificateDer<'static> {
        CertificateDer::from_pem_slice(issued.cert_pem.as_bytes()).unwrap()
    }

    fn count(haystack: &[u8], needle: &[u8]) -> usize {
        haystack
            .windows(needle.len())
            .filter(|w| *w == needle)
            .count()
    }

    // ── the certificate ────────────────────────────────────────────

    #[test]
    fn an_issued_certificate_passes_the_endpoints_own_check() {
        let issued = issue("laptop", day()).unwrap();
        let der = der_of(&issued);
        assert_eq!(issued.fingerprint(), CertFingerprint::of_der(&der));
        let check = ListedClientCerts::new(
            vec![issued.fingerprint()],
            true,
            server_provider().signature_verification_algorithms,
        );
        assert!(check.verify_client_cert(&der, &[], UnixTime::now()).is_ok());
    }

    #[test]
    fn an_issued_certificate_states_825_days_and_names_only_its_client() {
        let issued = issue("laptop", day()).unwrap();
        assert_eq!(issued.not_after() - day(), chrono::TimeDelta::days(825));
        let der = der_of(&issued);
        // The whole name in DER: one attribute, the common name. It is there as
        // the subject and as the issuer, because the certificate signs itself.
        let name = b"\x30\x11\x31\x0f\x30\x0d\x06\x03\x55\x04\x03\x0c\x06laptop";
        assert_eq!(count(&der, name), 2);
        assert_eq!(count(&der, b"laptop"), 2);
        for (what, bytes, times) in [
            ("rcgen's own name", &b"rcgen"[..], 0),
            (
                "the first day and the last",
                b"\x17\x0d261224000000Z\x17\x0d290328000000Z",
                1,
            ),
            (
                "the curve P-256",
                b"\x06\x08\x2a\x86\x48\xce\x3d\x03\x01\x07",
                1,
            ),
            (
                "only client authentication",
                b"\x30\x0a\x06\x08\x2b\x06\x01\x05\x05\x07\x03\x02",
                1,
            ),
            ("alternative names", b"\x55\x1d\x11", 0),
            ("the authority flag", b"\x55\x1d\x13", 0),
        ] {
            assert_eq!(count(&der, bytes), times, "{what}");
        }
    }

    #[test]
    fn two_issued_keys_differ() {
        let (a, b) = (
            issue("laptop", day()).unwrap(),
            issue("laptop", day()).unwrap(),
        );
        assert_ne!(a.fingerprint(), b.fingerprint());
        // No operands: they are keys.
        assert!(a.key_pem != b.key_pem);
    }

    #[test]
    fn the_debug_of_an_issued_certificate_shows_its_fingerprint_and_no_key() {
        let issued = issue("laptop", day()).unwrap();
        let debug = format!("{issued:?} {issued:#?}");
        assert!(debug.contains(&issued.fingerprint().to_string()));
        for text in [issued.key_pem.expose(), &issued.cert_pem] {
            // Every line of both PEM texts that is long enough to tell anything.
            assert!(
                text.lines()
                    .all(|line| line.len() < 9 || !debug.contains(line))
            );
        }
        assert!(!debug.contains("PRIVATE"));
    }

    // ── the folder ─────────────────────────────────────────────────

    const UMASK: &str = "HADES_TEST_IDENTITY_UMASK";
    const UMASK_PARENT: &str = "HADES_TEST_IDENTITY_PARENT";

    /// The umask belongs to the whole process, and other tests run in this one.
    /// So the test starts itself again for each umask, alone in a new process.
    #[test]
    fn an_identity_folder_is_private_under_any_umask() {
        if let Ok(umask) = std::env::var(UMASK) {
            let umask = u32::from_str_radix(&umask, 8).unwrap();
            // SAFETY: `umask` takes a number, and cannot fail.
            unsafe { libc::umask(umask) };
            let parent = PathBuf::from(std::env::var_os(UMASK_PARENT).unwrap());
            // The mode it is made with, before anything sets one: never wider.
            let bare = parent.join("bare");
            make_folder(&bare).unwrap();
            assert_eq!(mode_of(&bare), 0o700 & !umask);
            std::fs::remove_dir(&bare).unwrap();
            write(&parent.join("laptop")).unwrap();
            return;
        }
        for umask in ["000", "077", "0277"] {
            let parent = private_folder();
            let run = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "commands::user_certs::tests::an_identity_folder_is_private_under_any_umask",
                ])
                .env(UMASK, umask)
                .env(UMASK_PARENT, parent.path())
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&run.stdout);
            assert!(run.status.success(), "{umask}: {said}");
            // Also not zero tests, which a changed name would give.
            assert!(said.contains("1 passed"), "{umask}: {said}");

            let dir = parent.path().join("laptop");
            assert_eq!(mode_of(&dir), 0o700, "{umask}");
            for (file, mode) in [
                (CERT_FILE, 0o600),
                (KEY_FILE, 0o600),
                (TOKEN_FILE, 0o600),
                (ENDPOINT_FILE, 0o644),
            ] {
                assert_eq!(mode_of(&dir.join(file)), mode, "{umask}: {file}");
            }
            assert_eq!(names_in(parent.path()), ["laptop"]);
        }
    }

    #[test]
    fn an_identity_folder_holds_what_was_issued_and_is_never_written_into() {
        let parent = private_folder();
        let dir = parent.path().join("laptop");
        let (issued, endpoint) = (issue("laptop", day()).unwrap(), endpoint_cert());
        assert_eq!(identity_dir_hashes(&dir).unwrap(), None);
        write_identity_dir(&dir, &issued, &token(), &endpoint).unwrap();

        let mut files = [CERT_FILE, KEY_FILE, TOKEN_FILE, ENDPOINT_FILE];
        files.sort();
        assert_eq!(names_in(&dir), files);
        let read = || files.map(|file| std::fs::read(dir.join(file)).unwrap());
        let first = read();
        assert!(std::fs::read(dir.join(TOKEN_FILE)).unwrap() == b"fake-t0ken\n");
        assert!(std::fs::read(dir.join(ENDPOINT_FILE)).unwrap() == endpoint.0);
        assert!(key_fits(&dir));
        let hashes = Some((issued.fingerprint(), sha256_hex(&token())));
        assert_eq!(identity_dir_hashes(&dir).unwrap(), hashes);

        let m = format!("{:#}", write(&dir).unwrap_err());
        let want = format!(
            "identity folder {} already exists, and it is never written into",
            dir.display()
        );
        assert_eq!(m, want);
        assert!(read() == first);
        assert_eq!(names_in(parent.path()), ["laptop"]);
    }

    /// An empty folder too: Linux would rename the new folder onto it.
    #[test]
    fn nothing_that_is_at_the_path_is_written_to_or_replaced() {
        let parent = private_folder();
        let at = |name: &str| parent.path().join(name);
        std::fs::create_dir(at("target")).unwrap();
        std::fs::create_dir(at("folder")).unwrap();
        std::fs::write(at("file"), "something else").unwrap();
        symlink(at("target"), at("link")).unwrap();
        symlink(at("absent"), at("dangling")).unwrap();
        let before = names_in(parent.path());
        for name in [
            "folder",
            "file",
            "link",
            "dangling",
            "link/",
            "dangling/",
            "folder/.",
        ] {
            let m = format!("{:#}", write(&at(name)).unwrap_err());
            assert!(m.contains("already exists"), "{name}: {m}");
            assert_eq!(names_in(parent.path()), before, "{name}");
        }
        assert!(names_in(&at("target")).is_empty() && names_in(&at("folder")).is_empty());
        assert_eq!(std::fs::read(at("file")).unwrap(), b"something else");
        for link in ["link", "dangling"] {
            assert!(at(link).is_symlink());
        }
        // Paths that end in no name of their own.
        for path in [Path::new("/"), Path::new(""), &at("folder/..")] {
            let m = format!("{:#}", write(path).unwrap_err());
            assert!(m.contains("does not name a folder"), "{m}");
        }
    }

    #[test]
    fn a_parent_that_is_missing_or_that_others_can_write_is_refused() {
        let root = private_folder();
        let parent = root.path().join("parent");
        let dir = parent.join("laptop");
        let me = effective_uid().unwrap();

        let m = format!("{:#}", write(&dir).unwrap_err());
        assert!(m.contains("parent") && m.contains("does not exist"), "{m}");
        assert!(!parent.exists(), "it is never made");

        std::fs::write(&parent, "a file").unwrap();
        let m = format!("{:#}", write(&dir).unwrap_err());
        assert!(m.contains("parent"), "{m}");
        std::fs::remove_file(&parent).unwrap();

        std::fs::create_dir(&parent).unwrap();
        for mode in [0o720, 0o702, 0o1777] {
            set_mode(&parent, mode);
            let m = format!("{:#}", write(&dir).unwrap_err());
            assert!(m.contains("can be written by more than its owner"), "{m}");
        }
        set_mode(&parent, 0o755);
        let m = format!("{:#}", check_parent_as(&dir, me + 1).unwrap_err());
        assert!(m.contains(&format!("is owned by user id {me}")), "{m}");
        assert!(names_in(&parent).is_empty());
        check_parent_as(&dir, me).unwrap();
        write(&dir).unwrap();
    }

    /// A name that is there twice cannot be made the second time, which stops
    /// root too. The disk that fills half way takes the same way out.
    #[test]
    fn a_write_that_stops_half_way_leaves_nothing() {
        let parent = private_folder();
        let dir = parent.path().join("laptop");
        let files: [NewFile<'_>; 3] = [
            (CERT_FILE, b"cert", 0o600),
            (KEY_FILE, b"fake-key", 0o600),
            (CERT_FILE, b"again", 0o600),
        ];
        let m = format!("{:#}", write_whole(&dir, &files).unwrap_err());
        assert!(m.contains(CERT_FILE), "{m}");
        assert!(!m.contains("remove it by hand"), "{m}");
        assert!(names_in(parent.path()).is_empty());
    }

    /// The moment after the first look at the path. Linux would rename the new
    /// folder onto the empty one.
    #[test]
    fn an_empty_folder_that_appears_during_the_write_is_not_replaced() {
        let parent = private_folder();
        let dir = parent.path().join("laptop");
        let new = make_beside(&dir, &[(KEY_FILE, b"fake-key", 0o600)]).unwrap();
        std::fs::create_dir(&dir).unwrap();
        let inode = std::fs::metadata(&dir).unwrap().ino();
        let m = format!("{:#}", put_in_place(&new, &dir).unwrap_err());
        assert!(m.contains("already exists"), "{m}");
        assert_eq!(std::fs::metadata(&dir).unwrap().ino(), inode);
        assert_eq!(names_in(parent.path()), ["laptop"]);
        assert!(names_in(&dir).is_empty());
    }

    /// After a sync that failed. The folder leaves its path in one rename, so a
    /// kill never leaves a part of it there.
    #[test]
    fn a_folder_that_is_taken_back_leaves_its_path_whole() {
        let parent = private_folder();
        let (dir, new) = (parent.path().join("laptop"), parent.path().join("new"));
        write(&dir).unwrap();
        let m = format!("{:#}", take_back(&new, &dir, anyhow::anyhow!("no sync")));
        assert_eq!(m, "no sync");
        assert!(names_in(parent.path()).is_empty());

        // When it cannot leave, it stays whole and is named.
        write(&dir).unwrap();
        std::fs::create_dir(&new).unwrap();
        std::fs::write(new.join("in-the-way"), "").unwrap();
        let m = format!("{:#}", take_back(&new, &dir, anyhow::anyhow!("no sync")));
        for part in [dir.to_str().unwrap(), "remove it by hand", "no sync"] {
            assert!(m.contains(part), "{part}: {m}");
        }
        assert!(identity_dir_hashes(&dir).unwrap().is_some());
        assert_eq!(names_in(&new), ["in-the-way"]);
    }

    #[test]
    fn a_leftover_that_cannot_be_removed_is_named_and_nothing_else_is_deleted() {
        let parent = private_folder();
        let made = parent.path().join(".laptop.0011.new");
        std::fs::create_dir(&made).unwrap();
        std::fs::write(made.join(KEY_FILE), "fake-key").unwrap();
        std::fs::write(made.join("not-ours"), "kept").unwrap();
        let m = format!("{:#}", discard_folder(&made, anyhow::anyhow!("no space")));
        for part in [made.to_str().unwrap(), "remove it by hand", "no space"] {
            assert!(m.contains(part), "{part}: {m}");
        }
        assert_eq!(names_in(&made), ["not-ours"]);
    }

    #[test]
    fn of_two_writes_at_once_one_wins_and_leaves_a_whole_folder() {
        for _ in 0..20 {
            let parent = private_folder();
            let dir = parent.path().join("laptop");
            let start = std::sync::Barrier::new(2);
            let run = || {
                start.wait();
                write(&dir).is_ok()
            };
            let won = std::thread::scope(|s| {
                let (a, b) = (s.spawn(run), s.spawn(run));
                [a.join().unwrap(), b.join().unwrap()]
            });
            assert_eq!(won.iter().filter(|w| **w).count(), 1);
            assert_eq!(names_in(parent.path()), ["laptop"]);
            assert!(key_fits(&dir));
        }
    }

    #[test]
    fn an_identity_folder_that_is_not_whole_is_refused_by_the_name_of_the_file() {
        let parent = private_folder();
        let dir = parent.path().join("laptop");
        write(&dir).unwrap();
        let aside = parent.path().join("aside");
        for file in [CERT_FILE, KEY_FILE, TOKEN_FILE, ENDPOINT_FILE] {
            let path = dir.join(file);
            std::fs::rename(&path, &aside).unwrap();
            for put in ["nothing", "a link to it", "an empty file", "a folder"] {
                match put {
                    "a link to it" => symlink(&aside, &path).unwrap(),
                    "an empty file" => std::fs::write(&path, "").unwrap(),
                    "a folder" => std::fs::create_dir(&path).unwrap(),
                    _ => {}
                }
                let m = format!("{:#}", identity_dir_hashes(&dir).unwrap_err());
                let want = format!("identity folder {} exists", dir.display());
                assert!(m.contains(&want) && m.contains(file), "{put}: {m}");
                match put {
                    "nothing" => {}
                    "a folder" => std::fs::remove_dir(&path).unwrap(),
                    _ => std::fs::remove_file(&path).unwrap(),
                }
            }
            std::fs::rename(&aside, &path).unwrap();
        }
        assert!(identity_dir_hashes(&dir).unwrap().is_some());
        // A link to a whole one, and a file.
        let link = parent.path().join("link");
        symlink(&dir, &link).unwrap();
        for path in [link.clone(), link.join(""), dir.join(CERT_FILE)] {
            let m = format!("{:#}", identity_dir_hashes(&path).unwrap_err());
            assert!(m.contains("exists and is not a folder"), "{m}");
        }
    }

    // ── the endpoint's certificate ─────────────────────────────────

    #[test]
    fn the_endpoints_certificate_is_read_as_the_daemon_reads_it() {
        let dir = private_folder();
        let (file, link) = (dir.path().join("real.crt"), dir.path().join("endpoint.crt"));
        // Two certificates and a comment: copied as they are.
        let text = [
            b"# renewed in March\n".to_vec(),
            endpoint_cert().0,
            endpoint_cert().0,
        ]
        .concat();
        std::fs::write(&file, &text).unwrap();
        symlink(&file, &link).unwrap();
        for path in [&file, &link] {
            assert!(EndpointCert::read(path).map(|c| c.0).unwrap() == text);
        }
        // Up to the limit, and not one byte more.
        let mut padded = text;
        padded.resize(ENDPOINT_CERT_LIMIT, b'\n');
        std::fs::write(&file, &padded).unwrap();
        assert!(EndpointCert::read(&file).is_ok());
        padded.push(b'\n');
        std::fs::write(&file, &padded).unwrap();
        let m = format!("{:#}", EndpointCert::read(&file).err().unwrap());
        assert!(m.contains("real.crt") && m.contains("larger than"), "{m}");
    }

    #[test]
    fn a_file_that_is_not_only_certificates_is_refused_and_not_repeated() {
        let dir = private_folder();
        let path = dir.path().join("endpoint.crt");
        let read = || format!("{:#}", EndpointCert::read(&path).err().unwrap());
        let m = read();
        assert!(
            m.contains("endpoint.crt") && m.contains("cannot be read"),
            "{m}"
        );
        std::fs::create_dir(&path).unwrap();
        assert!(read().contains("is not a regular file"));
        std::fs::remove_dir(&path).unwrap();

        let cert = String::from_utf8(endpoint_cert().0).unwrap();
        let key = |label: &str| {
            format!("-----BEGIN {label}-----\nZmFrZS1zM2NyZXQ=\n-----END {label}-----\n")
        };
        let mut cases = vec![
            (String::new(), "holds no certificate"),
            ("just s3cret text\n".into(), "holds no certificate"),
            (key("PUBLIC KEY"), "holds no certificate"),
            // The parser's own message would show this line.
            ("-----BEGIN s3cret\n".into(), "is not valid PEM"),
            (
                format!("{cert}-----BEGIN CERTIFICATE-----\nZmFr"),
                "is not valid PEM",
            ),
        ];
        for label in [
            "PRIVATE KEY",
            "RSA PRIVATE KEY",
            "EC PRIVATE KEY",
            "DSA PRIVATE KEY",
            "ENCRYPTED PRIVATE KEY",
            "OPENSSH PRIVATE KEY",
        ] {
            cases.push((format!("{cert}{}", key(label)), "holds a private key"));
            cases.push((format!("{}{cert}", key(label)), "holds a private key"));
        }
        // Without its last line, and behind other text on the line.
        for broken in [
            "-----BEGIN PRIVATE KEY-----\nZmFr",
            " -----BEGIN PRIVATE KEY-----\n",
        ] {
            cases.push((format!("{cert}{broken}"), "holds a private key"));
        }
        for (content, want) in cases {
            std::fs::write(&path, &content).unwrap();
            let m = read();
            assert!(
                m.contains(want) && m.contains("endpoint.crt"),
                "{want}: {m}"
            );
            // Nothing after it: the parser's cause shows the line as numbers.
            if want != "holds a private key" {
                assert!(m.ends_with(want), "{m}");
            }
            for part in ["s3cret", "ZmFr", "BEGIN", "MII"] {
                assert!(!m.contains(part), "{part}: {m}");
            }
        }
    }

    /// On a thread, so a version that waits for a writer fails this test
    /// instead of stopping the run.
    #[test]
    fn a_fifo_as_the_endpoints_certificate_is_refused_without_waiting() {
        let dir = private_folder();
        let (path, link) = (dir.path().join("fifo"), dir.path().join("link"));
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated string for the whole call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        symlink(&path, &link).unwrap();
        for path in [path, link] {
            let (send, receive) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = send.send(EndpointCert::read(&path).err().map(|e| format!("{e:#}")));
            });
            let m = receive
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the read waited on a FIFO")
                .unwrap();
            assert!(m.contains("is not a regular file"), "{m}");
        }
    }
}

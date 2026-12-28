//! `hades user rotate` (g7, s35): a user gets a new ArangoDB password, new
//! credentials for the endpoint, or both. The credentials are a bearer token, or
//! a token and a client certificate that belong together (g9).
//!
//! Both are changed only for a user that the clients file names, with an
//! account of its own: with `root` in a hand-edited entry, the ArangoDB root
//! user would get a new password, and a file in the users folder would hold it.
//! Every refusal but one comes from the files alone, before any request. That
//! an account does not exist is found with a read, before anything is changed.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use chrono::NaiveDate;
use serde_json::{Value, json};

use super::mcp_client_certs::CertFingerprint;
use super::mcp_clients::{ClientsDoc, FileEntry};
use super::user::{acts_on_a_user, check_entries};
use super::user_add::{Credentials, check_place, refusal};
use super::user_arango::{UserBackend, may_have_been_sent};
use super::user_certs::{
    EndpointCert, identity_dir_hashes, issue, update_endpoint_cert, write_identity_dir,
};
use super::user_secrets::{random_secret, sha256_hex};
use super::user_store::{
    ROTATION_FORMAT, RotationRecord, UsersDir, token_file_hash, write_token_file,
};

/// What became of one of the two secrets.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Change {
    /// The old one is in force.
    #[default]
    No,
    /// The new one is in force, and its file holds it.
    Yes,
    /// The run stopped where the new one may be in force and may be lost, so
    /// the old one cannot be counted on.
    Unknown,
}

impl Change {
    /// As the report shows it. Not `false` for `Unknown`: a script that reads
    /// only this would take the old secret for a good one (s35).
    pub(crate) fn shown(self) -> Value {
        match self {
            Self::No => json!(false),
            Self::Yes => json!(true),
            Self::Unknown => json!("unknown"),
        }
    }
}

/// What one run has done. The caller keeps it, so that the report of a run that
/// stopped says it too.
#[derive(Debug, Default)]
pub(crate) struct Rotated {
    pub password: Change,
    /// With an identity folder, the certificate too: they change in one save.
    pub token: Change,
    /// There once the identity folder is, whether or not its pair got into the
    /// clients file.
    pub identity: Option<Identity>,
    /// The user's agents, whose calls log in with its password (g8).
    pub agents: Vec<String>,
}

/// The identity folder of one rotation (g9). It holds no secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Identity {
    pub dir: PathBuf,
    pub cert_sha256: String,
    pub cert_not_after: String,
    pub origin: Origin,
    /// Whether the entry listed a certificate before this run.
    pub had_cert: bool,
}

/// Which run made the certificate and token of an identity folder (g9). An
/// operator who gets a folder a second time must be told that it is not new.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// This one.
    New,
    /// An earlier one, which stopped before the clients file.
    Adopted,
    /// An earlier one, which stopped after the clients file.
    InForce,
}

/// What [`Change::Unknown`] means for the user. `secret` is `password`, `token`
/// or [`PAIR`]. The error and the notice both say it.
pub(crate) fn may_be_locked_out(name: &str, secret: &str) -> String {
    format!(
        "The old {secret} may no longer work, and then calls from '{name}' fail until this command \
         is run again and the daemon is restarted"
    )
}

/// What an identity rotation replaces, for [`may_be_locked_out`].
pub(crate) const PAIR: &str = "certificate and token";

/// One `user rotate` that no check refused.
pub(crate) struct Rotation<'a> {
    users: &'a UsersDir,
    clients_file: &'a Path,
    doc: ClientsDoc,
    name: &'a str,
    /// The entry's, which need not be the user's name. `None` for an agent,
    /// which has none of its own (g8).
    account: Option<String>,
    credentials: Option<&'a Credentials>,
    /// What an earlier identity rotation of this user left, whatever became of
    /// it since.
    record: Option<RotationRecord>,
    /// The pair in the identity folder, when an earlier run made it.
    made: Option<Made>,
}

/// The certificate and the token of an identity folder that is there.
struct Made {
    cert: CertFingerprint,
    token_sha256: String,
    not_after: NaiveDate,
    origin: Origin,
}

impl<'a> Rotation<'a> {
    /// Every refusal that needs no ArangoDB. Nothing is written, and it comes
    /// before the root login. With both secrets to change, a token file or a
    /// folder that is in the way must stop the run before the password is new
    /// (s35).
    pub(crate) fn check(
        users: &'a UsersDir,
        clients_file: &'a Path,
        service: &str,
        name: &'a str,
        password: bool,
        credentials: Option<&'a Credentials>,
    ) -> Result<Self> {
        Self::find(users, clients_file, service, name, password, credentials)
            .map_err(|e| refusal(format!("{e:#}")))
    }

    fn find(
        users: &'a UsersDir,
        clients_file: &'a Path,
        service: &str,
        name: &'a str,
        password: bool,
        credentials: Option<&'a Credentials>,
    ) -> Result<Self> {
        // The record holds the hash of the token that the setup made. With
        // another one in the entry, `add` would no longer know the entry as its
        // own, and could not finish. This also refuses what is not a user name,
        // without repeating it.
        ensure!(
            users.record(name)?.is_none(),
            "the setup of user '{name}' is unfinished. Finish it with the command that began it, \
             or clear it with `hades user remove {name} --force`"
        );
        let file = clients_file.display();
        let doc = ClientsDoc::load(clients_file)?;
        let entry = doc
            .entry(name)
            .with_context(|| format!("there is no user '{name}' in {file}"))?;
        let account = match acts_on_a_user(entry) {
            // Its token and certificate are its own, and its password is not (g8).
            Some(_) if !password => None,
            Some(why) => bail!("{why}. An agent has no ArangoDB password of its own"),
            None => Some(entry.arango_user.clone().with_context(|| {
                format!(
                    "client '{name}' has no arango_user, so it is not a user this command \
                     manages"
                )
            })?),
        };
        check_entries(&doc, clients_file, service)?;
        // Read whatever the flags are: a run that finishes leaves no record that
        // is out of date.
        let record = users.rotation_record(name)?;
        let mut made = None;
        if let Some(credentials) = credentials {
            // An operator who takes a user's old token out of force would leave
            // these in force, and may have lost them with it (g8).
            let agents = doc.agent_names(name);
            ensure!(
                agents.is_empty(),
                "user '{name}' has agents, and their tokens would stay in force beside its new \
                 one: '{}'. Remove each with `hades user agent remove`, rotate, and add them \
                 again",
                agents.join("', '")
            );
            if matches!(credentials, Credentials::TokenFile(_)) {
                // The new token would be beside the certificate of another issue,
                // and with the old one the token in the old folder would be dead.
                ensure!(
                    entry.cert_sha256.is_none(),
                    "client '{name}' lists a certificate, so its token and certificate change \
                     together: give --identity-dir"
                );
            }
            check_place(credentials, users.path(), clients_file)?;
            match credentials {
                Credentials::TokenFile(path) => check_token_file(&doc, path)?,
                Credentials::IdentityDir { dir, .. } => {
                    made = check_identity_dir(&doc, entry, record.as_ref(), dir)?;
                }
            }
        }
        Ok(Self {
            users,
            clients_file,
            doc,
            name,
            account,
            credentials,
            record,
            made,
        })
    }

    /// With `arango`, the password is changed, and it goes first. With
    /// `credentials`, the token is, and with an identity folder the certificate.
    pub(crate) async fn run<B: UserBackend>(
        &mut self,
        arango: Option<&B>,
        rotated: &mut Rotated,
    ) -> Result<()> {
        if let Some(arango) = arango {
            rotated.agents = self.doc.agent_names(self.name);
            self.password(arango, &mut rotated.password).await?;
        }
        // The pair of a rotation that stopped is still wanted after a new
        // password. After a new token it is not, and it must not come back.
        let pending = self
            .record
            .as_ref()
            .zip(self.doc.entry(self.name))
            .is_some_and(|(record, entry)| is_pending(record, entry));
        match self.credentials {
            Some(Credentials::TokenFile(path)) => self.token(path, &mut rotated.token)?,
            Some(Credentials::IdentityDir {
                dir,
                endpoint_cert,
                today,
            }) => self.identity(dir, endpoint_cert, *today, rotated)?,
            None if pending => return Ok(()),
            None => {}
        }
        let removed = self.users.remove_rotation_record(self.name);
        removed.with_context(|| {
            format!(
                "the rotation of user '{}' is done, and only the record of an identity folder is \
                 left. It is out of date, and the next `hades user rotate` of this user removes it",
                self.name
            )
        })?;
        Ok(())
    }

    /// ArangoDB first: the new password is on disk only when it is the one that
    /// works. The old one stops at once.
    async fn password<B: UserBackend>(&self, arango: &B, change: &mut Change) -> Result<()> {
        let name = self.name;
        let account = self.account.as_ref();
        let account = account.context("an agent has no ArangoDB account of its own")?;
        let exists = arango.account_exists(account).await;
        if !exists.map_err(|e| refusal(format!("{e:#}")))? {
            return Err(refusal(format!(
                "the ArangoDB account '{account}' of user '{name}' does not exist"
            )));
        }
        let again = "Run the same command again: it makes another password, and then ArangoDB and \
                     the password file hold the same one";
        let password = random_secret()?;
        let locked_out = may_be_locked_out(name, "password");
        // From here until the file holds it, every way out leaves it open.
        *change = Change::Unknown;
        if let Err(e) = arango.set_password(account, &password).await {
            if !may_have_been_sent(&e) {
                *change = Change::No;
                return Err(refusal(format!("{e:#}")));
            }
            return Err(e.context(format!(
                "it is not known whether ArangoDB took the new password of user '{name}'. If it \
                 did, no file holds that password. {again}. {locked_out}"
            )));
        }
        let written = self.users.write_password(account, &password);
        written.with_context(|| {
            format!(
                "ArangoDB has a new password for user '{name}', and writing the password file \
                 failed, so no file may hold it. {again}. {locked_out}"
            )
        })?;
        *change = Change::Yes;
        Ok(())
    }

    /// The token file first: an entry whose token nobody has would lock the
    /// user out. The old token works until the daemon restarts.
    fn token(&mut self, path: &Path, change: &mut Change) -> Result<()> {
        let name = self.name;
        let token = random_secret()?;
        write_token_file(path, &token)
            .with_context(|| format!("the token of user '{name}' was not changed"))?;
        let hash = sha256_hex(&token);
        self.doc.set_token_hash(name, &hash)?;
        let Err(e) = self.doc.save(self.users.gid()) else {
            *change = Change::Yes;
            return Ok(());
        };
        let mut what = format!(
            "the new token in {} did not get into the clients file, unless the cause below says \
             that the file is written. Delete the token file and run the same command again",
            path.display()
        );
        // A save can also fail after its rename, and then the token is valid.
        if self.may_be_in_the_clients_file(&hash) {
            *change = Change::Unknown;
            what = format!("{what}. {}", may_be_locked_out(name, "token"));
        }
        Err(e.context(what))
    }

    /// The folder first, as [`Self::token`] writes its file first, and then both
    /// hashes in one save: a half of one issue never stands beside a half of
    /// another (g9). Until that save the entry holds the old pair.
    fn identity(
        &mut self,
        dir: &Path,
        endpoint_cert: &EndpointCert,
        today: NaiveDate,
        rotated: &mut Rotated,
    ) -> Result<()> {
        let name = self.name;
        let unchanged = || format!("the certificate and token of user '{name}' were not changed");
        let had_cert = self
            .doc
            .entry(name)
            .is_some_and(|entry| entry.cert_sha256.is_some());
        let made = match self.made.take() {
            Some(made) => {
                update_endpoint_cert(dir, endpoint_cert).with_context(unchanged)?;
                made
            }
            None => self
                .new_pair(dir, endpoint_cert, today)
                .with_context(unchanged)?,
        };
        rotated.identity = Some(Identity {
            dir: dir.into(),
            cert_sha256: made.cert.to_string(),
            cert_not_after: made.not_after.to_string(),
            origin: made.origin,
            had_cert,
        });
        self.doc.set_token_hash(name, &made.token_sha256)?;
        self.doc
            .set_cert(name, Some((&made.cert, made.not_after)))?;
        // Also when the entry holds the pair already: the run that stopped may
        // have done so before the folder of the clients file was synced.
        let Err(e) = self.doc.save(self.users.gid()) else {
            rotated.token = Change::Yes;
            return Ok(());
        };
        let mut what = format!(
            "the new certificate and token in {} did not get into the clients file, unless the \
             cause below says that the file is written. Run the same command again: it finishes \
             with that folder",
            dir.display()
        );
        if self.may_be_in_the_clients_file(&made.token_sha256) {
            rotated.token = Change::Unknown;
            what = format!("{what}. {}", may_be_locked_out(name, PAIR));
        }
        Err(e.context(what))
    }

    /// A new token and certificate, their record, and their folder at `dir`.
    ///
    /// The record goes first. When the run stops after the folder, the next one
    /// knows the folder by it.
    fn new_pair(&self, dir: &Path, endpoint_cert: &EndpointCert, today: NaiveDate) -> Result<Made> {
        let entry = self.doc.entry(self.name);
        let entry = entry.context("the clients file has no such client")?;
        let token = random_secret()?;
        let issued = issue(self.name, today)?;
        let made = Made {
            cert: issued.fingerprint(),
            token_sha256: sha256_hex(&token),
            not_after: issued.not_after(),
            origin: Origin::New,
        };
        self.users.save_rotation_record(&RotationRecord {
            format: ROTATION_FORMAT.into(),
            name: self.name.into(),
            replaces_token_sha256: entry.token_sha256.clone(),
            token_sha256: made.token_sha256.clone(),
            cert_sha256: made.cert.to_string(),
            cert_not_after: made.not_after.to_string(),
        })?;
        write_identity_dir(dir, &issued, &token, endpoint_cert)?;
        Ok(made)
    }

    /// Read from the file, and true when that fails: only an entry that still
    /// holds another hash shows that the old token is in force.
    fn may_be_in_the_clients_file(&self, hash: &str) -> bool {
        match ClientsDoc::load(self.clients_file) {
            Ok(doc) => doc.entry(self.name).is_none_or(|e| e.token_sha256 == hash),
            Err(_) => true,
        }
    }
}

/// Whether the entry still holds the token that the pair of `record` was made to
/// replace, so that the pair was never in force and nothing newer took its
/// place.
fn is_pending(record: &RotationRecord, entry: &FileEntry) -> bool {
    record.replaces_token_sha256 == entry.token_sha256
}

/// What to do about a folder at the path of the new identity folder (g9).
///
/// `None` when nothing is there. A folder that a stopped run of this command
/// made is used, and any other is refused. The record tells them apart, because
/// the folder of a pair that was rotated out has everything else in common.
fn check_identity_dir(
    doc: &ClientsDoc,
    entry: &FileEntry,
    record: Option<&RotationRecord>,
    dir: &Path,
) -> Result<Option<Made>> {
    let at = dir.display();
    let what_to_do = "It is never written into: remove it, or name another folder";
    let found = identity_dir_hashes(dir).map_err(|e| anyhow!("{e:#}. {what_to_do}"))?;
    let Some((cert, token_sha256)) = found else {
        return Ok(None);
    };
    let shown = Some(cert.to_string());
    let in_force = entry.token_sha256 == token_sha256 && entry.cert_sha256 == shown;
    let recorded = record.filter(|record| {
        record.token_sha256 == token_sha256 && Some(&record.cert_sha256) == shown.as_ref()
    });
    if let Some(record) = recorded
        && (in_force || is_pending(record, entry))
    {
        let not_after = NaiveDate::parse_from_str(&record.cert_not_after, "%Y-%m-%d");
        return Ok(Some(Made {
            cert,
            token_sha256,
            // Without the cause, as for the other fields of a record.
            not_after: not_after.ok().with_context(|| {
                format!(
                    "the rotation record of user '{}' holds no valid end date",
                    entry.name
                )
            })?,
            origin: if in_force {
                Origin::InForce
            } else {
                Origin::Adopted
            },
        }));
    }
    let holds = |e: &&FileEntry| e.token_sha256 == token_sha256 || e.cert_sha256 == shown;
    if let Some(client) = doc.entries().iter().find(holds) {
        bail!(
            "identity folder {at} exists, and client '{}' uses it: the clients file lists what it \
             holds. Name another folder",
            client.name
        );
    }
    bail!(
        "identity folder {at} exists, and it does not hold the certificate and token of a rotation \
         of user '{}' that stopped. No client in the clients file uses it. {what_to_do}",
        entry.name
    )
}

/// A file at the token path is never written over. One that a stopped rotation
/// left is told from one that a client still needs, by its hash.
fn check_token_file(doc: &ClientsDoc, path: &Path) -> Result<()> {
    let at = path.display();
    let left = "If a `hades user rotate` that stopped left it, it can be deleted";
    let hash = match token_file_hash(path) {
        Ok(None) => return Ok(()),
        Ok(Some(hash)) => hash,
        Err(e) => return Err(anyhow!("{e:#}. {left}")),
    };
    if let Some(client) = doc.entries().iter().find(|e| e.token_sha256 == hash) {
        bail!(
            "token file {at} exists and holds the token of client '{}'. Name another file",
            client.name
        );
    }
    bail!(
        "token file {at} exists, and it is never overwritten. {left}: what it holds is not the \
         token of any client in the clients file"
    )
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::PathBuf;

    use hades_core::config::Password;

    use super::*;
    use crate::commands::mcp_accounts::AccountSet;
    use crate::commands::mcp_clients::ClientSet;
    use crate::commands::mcp_server::ClientPolicies;
    use crate::commands::user::testing::Fx;
    use crate::commands::user_arango::testing::FakeArango;
    use crate::commands::user_certs::testing::{
        another_endpoint_cert, endpoint_cert, holds_endpoint_cert, key_fits,
    };
    use crate::commands::user_certs::{KEY_FILE, TOKEN_FILE};

    const PASSWORD_LOCKED_OUT: &str = "The old password may no longer work, and then calls from \
        'laptop' fail until this command is run again and the daemon is restarted";
    const TOKEN_LOCKED_OUT: &str = "The old token may no longer work, and then calls from \
        'laptop' fail until this command is run again and the daemon is restarted";

    /// `laptop` with `laptop_kb`, finished. The log is empty.
    async fn finished() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.clear();
        fx
    }

    fn next_token(fx: &Fx) -> PathBuf {
        fx.token_dir().join("laptop-2.token")
    }

    /// The client that the daemon takes the token in `path` for.
    fn client_of(fx: &Fx, path: &Path) -> Option<String> {
        let token = std::fs::read_to_string(path).unwrap();
        let set = ClientSet::load(&fx.clients_file()).unwrap();
        set.authenticate(token.trim_end()).map(|c| c.name.clone())
    }

    /// `assert!`: a failure must not print the passwords.
    fn assert_password_agrees(fx: &Fx, account: &str) {
        assert!(fx.arango.password_of(account).as_ref() == Some(&fx.password(account)));
    }

    /// Every file of the install by path, with its content. Not the lock file,
    /// which the first command makes.
    fn files(fx: &Fx) -> Vec<(PathBuf, Vec<u8>)> {
        let users = fx.users_dir();
        let clients = fx.clients_file();
        let mut files = Vec::new();
        for folder in [&users, clients.parent().unwrap(), &fx.token_dir()] {
            for entry in std::fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                // An identity folder.
                for inner in std::fs::read_dir(&path).into_iter().flatten() {
                    let inner = inner.unwrap().path();
                    let content = std::fs::read(&inner).unwrap();
                    files.push((inner, content));
                }
                let content = std::fs::read(&path).unwrap_or_default();
                files.push((path, content));
            }
        }
        files.retain(|(path, _)| !path.ends_with(".lock"));
        files.sort();
        files
    }

    /// The message of a rotation of `laptop` that is refused, with no request
    /// and no change.
    async fn refused(fx: &Fx, password: bool, token_file: Option<&Path>) -> String {
        let before = files(fx);
        let outcome = fx.rotate("laptop", password, token_file).await;
        assert_refused(fx, before, outcome)
    }

    fn assert_refused(
        fx: &Fx,
        before: Vec<(PathBuf, Vec<u8>)>,
        (rotated, result): (Rotated, Result<()>),
    ) -> String {
        let m = format!("{:#}", result.expect_err("the rotation is refused"));
        assert!(m.ends_with("Nothing was changed."), "{m}");
        assert_eq!((rotated.password, rotated.token), (Change::No, Change::No));
        assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        // `assert!`: a failure must not print the files.
        assert!(files(fx) == before, "a file changed");
        m
    }

    // ── what it does ───────────────────────────────────────────────

    #[tokio::test]
    async fn a_rotated_token_replaces_the_hash_and_the_old_token_stops_matching() {
        let fx = finished().await;
        let (old, next) = (fx.token_dir().join("laptop.token"), next_token(&fx));
        let (rotated, result) = fx.rotate("laptop", false, Some(&next)).await;
        result.unwrap();
        assert_eq!((rotated.password, rotated.token), (Change::No, Change::Yes));
        assert_eq!(client_of(&fx, &old), None);
        assert_eq!(client_of(&fx, &next).as_deref(), Some("laptop"));
        let mode = std::fs::metadata(&next).unwrap().permissions().mode();
        assert_eq!(mode & 0o7777, 0o600);
        assert!(fx.arango.calls().is_empty(), "the token needs no ArangoDB");

        // The same path again is refused, and the hash stays.
        let m = refused(&fx, false, Some(&next)).await;
        assert!(m.contains("exists and holds the token of client 'laptop'"));
        assert!(!m.contains("can be deleted"), "{m}");
        assert_eq!(client_of(&fx, &next).as_deref(), Some("laptop"));
    }

    #[tokio::test]
    async fn a_rotated_password_reaches_arangodb_and_the_file() {
        let fx = finished().await;
        let old = fx.password("laptop");
        let (rotated, result) = fx.rotate("laptop", true, None).await;
        result.unwrap();
        assert_eq!((rotated.password, rotated.token), (Change::Yes, Change::No));
        assert!(fx.password("laptop") != old);
        assert_password_agrees(&fx, "laptop");
        assert_eq!(fx.arango.writes(), ["set_password laptop"]);
        let path = fx.users_dir().join("laptop.password");
        let mode = std::fs::metadata(path).unwrap().permissions().mode();
        assert_eq!(mode & 0o7777, 0o640);
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn both_are_rotated_in_one_run() {
        let fx = finished().await;
        let (old, next) = (fx.password("laptop"), next_token(&fx));
        let (rotated, result) = fx.rotate("laptop", true, Some(&next)).await;
        result.unwrap();
        assert_eq!(
            (rotated.password, rotated.token),
            (Change::Yes, Change::Yes)
        );
        assert!(fx.password("laptop") != old);
        assert_password_agrees(&fx, "laptop");
        assert_eq!(client_of(&fx, &next).as_deref(), Some("laptop"));
    }

    /// The account is the entry's, and its name need not be the user's.
    #[tokio::test]
    async fn the_account_of_the_entry_gets_the_password() {
        let fx = Fx::with(
            FakeArango::new()
                .with_account("laptop")
                .with_account("account-1"),
        );
        fx.write_entry("laptop", Some("account-1"), None);
        let other = fx.arango.password_of("laptop");
        fx.rotate("laptop", true, None).await.1.unwrap();
        assert_password_agrees(&fx, "account-1");
        assert!(fx.arango.password_of("laptop") == other);
        assert_eq!(fx.arango.writes(), ["set_password account-1"]);
    }

    /// The other entries come back as they were, with their certificates (g9). For
    /// `laptop` itself a certificate would stop the run.
    #[tokio::test]
    async fn a_rotated_token_changes_nothing_else_in_the_clients_file() {
        let fx = finished().await;
        fx.add("reader", "reader_kb").await.unwrap();
        fx.write_entry("viewer", None, Some("shared_kb"));
        let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        for (name, digit) in [("reader", "a"), ("viewer", "b")] {
            let mut entry = doc.remove(name).unwrap();
            entry.cert_sha256 = Some(digit.repeat(64));
            entry.cert_not_after = Some("2029-03-28".into());
            doc.add(entry).unwrap();
        }
        doc.save(fx.admin().users.gid()).unwrap();
        let before = doc.entries().to_vec();

        let next = next_token(&fx);
        fx.rotate("laptop", false, Some(&next)).await.1.unwrap();
        let after = ClientsDoc::load(&fx.clients_file()).unwrap();
        let mut want = before.clone();
        let laptop = want.iter_mut().find(|e| e.name == "laptop").unwrap();
        laptop.token_sha256 = token_file_hash(&next).unwrap().unwrap();
        assert_ne!(want, before);
        assert_eq!(after.entries(), want);
    }

    // ── refusals ───────────────────────────────────────────────────

    /// Each way to call it: the password, the token, and both.
    async fn refused_each_way(fx: &Fx, want: &str) {
        let next = next_token(fx);
        for (password, token_file) in [(true, None), (false, Some(&*next)), (true, Some(&*next))] {
            let m = refused(fx, password, token_file).await;
            assert!(m.contains(want), "{m}");
        }
    }

    #[tokio::test]
    async fn rotate_refuses_a_client_without_an_account() {
        let fx = Fx::with(FakeArango::new().with_account("laptop"));
        fx.write_entry("laptop", None, None);
        refused_each_way(&fx, "client 'laptop' has no arango_user").await;
    }

    #[tokio::test]
    async fn rotate_refuses_a_name_that_no_entry_has() {
        let fx = Fx::with(FakeArango::new().with_account("laptop"));
        refused_each_way(&fx, "does not exist").await;
        fx.write_entry("reader", Some("reader"), None);
        refused_each_way(&fx, "there is no user 'laptop'").await;
    }

    /// Ruling 11. The daemon's loader has the first three, and it runs first.
    #[tokio::test]
    async fn an_account_that_is_not_the_users_own_is_never_rotated() {
        for (account, want) in [
            ("root", "is reserved"),
            ("hades", "is reserved"),
            ("''", "not an account name"),
            ("svc", "not an account of its own"),
        ] {
            let mut fx = Fx::with(FakeArango::new().with_account("root").with_account("svc"));
            fx.add("laptop", "laptop_kb").await.unwrap();
            fx.service = "svc".into();
            fx.replace_account("laptop", account);
            fx.arango.clear();
            refused_each_way(&fx, want).await;
        }
        // Two entries with one account.
        let fx = finished().await;
        fx.add("reader", "reader_kb").await.unwrap();
        fx.replace_account("reader", "laptop");
        fx.arango.clear();
        refused_each_way(&fx, "already used by another").await;
    }

    #[tokio::test]
    async fn an_unfinished_setup_is_finished_before_a_rotation() {
        let fx = Fx::new();
        fx.arango.lose_ack("apply_schema");
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        fx.arango.clear();
        refused_each_way(&fx, "the setup of user 'laptop' is unfinished").await;

        // With its entry there, and only the record's removal still to do.
        let record = fx.admin().users.record("laptop").unwrap().unwrap();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.admin().users.save_record(&record).unwrap();
        fx.arango.clear();
        refused_each_way(&fx, "the setup of user 'laptop' is unfinished").await;
    }

    #[tokio::test]
    async fn an_account_that_is_gone_is_refused() {
        let fx = finished().await;
        (*fx.arango).delete_account("laptop").await.unwrap();
        let before = files(&fx);
        let next = next_token(&fx);
        let (rotated, result) = fx.rotate("laptop", true, Some(&next)).await;
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("account 'laptop' of user 'laptop' does not exist"));
        assert!(m.ends_with("Nothing was changed."), "{m}");
        assert_eq!((rotated.password, rotated.token), (Change::No, Change::No));
        assert!(fx.arango.writes().is_empty());
        assert!(files(&fx) == before, "a file changed");
    }

    /// With both flags, before the password is new.
    #[tokio::test]
    async fn a_token_file_that_is_there_stops_the_whole_run() {
        let fx = finished().await;
        let next = next_token(&fx);
        for password in [false, true] {
            std::fs::write(&next, "something else\n").unwrap();
            let m = refused(&fx, password, Some(&next)).await;
            assert!(m.contains("exists, and it is never overwritten"), "{m}");
            // A stop between the file's creation and its content leaves this.
            std::fs::write(&next, "").unwrap();
            let m = refused(&fx, password, Some(&next)).await;
            assert!(m.contains("is empty. If a `hades user rotate`"), "{m}");
            std::fs::remove_file(&next).unwrap();
            std::fs::create_dir(&next).unwrap();
            let m = refused(&fx, password, Some(&next)).await;
            assert!(m.contains("is not a regular file"), "{m}");
            std::fs::remove_dir(&next).unwrap();
        }
    }

    // ── stops ──────────────────────────────────────────────────────

    #[tokio::test]
    async fn a_rotation_that_stops_in_arangodb_is_finished_by_a_second_run() {
        // The call, whether it takes effect, what the message says, and what
        // is known about the password. Call 2 sets it.
        for (stop, lost, want, change) in [
            (1, false, "Nothing was changed.", Change::No),
            (1, true, "Nothing was changed.", Change::No),
            (2, false, "Nothing was changed.", Change::No),
            (2, true, "no file holds that password", Change::Unknown),
        ] {
            let fx = finished().await;
            let next = next_token(&fx);
            if lost {
                fx.arango.lose_answer_on(stop);
            } else {
                fx.arango.fail_on(stop);
            }
            let (rotated, result) = fx.rotate("laptop", true, Some(&next)).await;
            let m = format!("{:#}", result.unwrap_err());
            assert!(m.contains(want), "{m}");
            let open = change == Change::Unknown;
            assert_eq!(m.contains("Run the same command again"), open, "{m}");
            assert_eq!(m.contains(PASSWORD_LOCKED_OUT), open, "{m}");
            assert_eq!((rotated.password, rotated.token), (change, Change::No));
            // The token comes after the password, so it is not there yet.
            assert!(!next.exists());
            let in_step = fx.arango.password_of("laptop") == Some(fx.password("laptop"));
            assert_eq!(in_step, (stop, lost) != (2, true));

            fx.rotate("laptop", true, Some(&next)).await.1.unwrap();
            assert_password_agrees(&fx, "laptop");
            assert_eq!(client_of(&fx, &next).as_deref(), Some("laptop"));
        }
    }

    /// ArangoDB answered, and the answer is an error. The request was sent.
    #[tokio::test]
    async fn an_error_from_arangodb_leaves_the_password_unknown() {
        let fx = finished().await;
        fx.arango.refuse("set_password laptop");
        let (rotated, result) = fx.rotate("laptop", true, None).await;
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("it is not known whether ArangoDB took"), "{m}");
        assert!(m.contains(PASSWORD_LOCKED_OUT), "{m}");
        assert_eq!(rotated.password, Change::Unknown);
    }

    #[tokio::test]
    async fn a_password_that_no_file_holds_is_put_right_by_a_second_run() {
        let fx = finished().await;
        let old = fx.password("laptop");
        // A folder cannot be replaced by a file.
        let path = fx.users_dir().join("laptop.password");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let (rotated, result) = fx.rotate("laptop", true, None).await;
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("ArangoDB has a new password for user 'laptop'"));
        assert!(m.contains("no file may hold it. Run the same command again"));
        assert!(m.contains(PASSWORD_LOCKED_OUT), "{m}");
        assert_eq!(rotated.password, Change::Unknown);
        let lost = fx.arango.password_of("laptop").unwrap();
        assert!(lost != old);
        assert!(!m.contains(lost.expose()), "the message holds the password");

        std::fs::remove_dir(&path).unwrap();
        fx.rotate("laptop", true, None).await.1.unwrap();
        assert_password_agrees(&fx, "laptop");
        assert!(fx.password("laptop") != lost);
    }

    #[tokio::test]
    async fn a_token_that_did_not_reach_the_clients_file_can_be_deleted() {
        let fx = finished().await;
        let next = next_token(&fx);
        // The save fails, and the check before it does not.
        let unwritable = fx.unwritable_clients_file();
        let to_file = Credentials::TokenFile(next.clone());
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        let mut rotation = Rotation::check(
            &users,
            &unwritable,
            "hades",
            "laptop",
            false,
            Some(&to_file),
        )
        .unwrap();
        let mut rotated = Rotated::default();
        let result = rotation.run(Some(&fx.arango), &mut rotated).await;
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("did not get into the clients file"), "{m}");
        assert!(m.contains("Delete the token file and run the same command"));
        // What was done before the stop is known to the report. The clients
        // file still holds the old token, so nobody is locked out.
        assert_eq!((rotated.password, rotated.token), (Change::Yes, Change::No));
        assert!(!m.contains("may no longer work"), "{m}");
        let token = std::fs::read_to_string(&next).unwrap();
        assert!(!m.contains(token.trim_end()), "the message holds the token");
        drop(rotation);
        drop(users);
        std::fs::remove_file(&unwritable).unwrap();
        assert_password_agrees(&fx, "laptop");

        // The old token is still the one, and the file that is left is refused.
        assert_eq!(client_of(&fx, &next), None);
        let old = fx.token_dir().join("laptop.token");
        assert_eq!(client_of(&fx, &old).as_deref(), Some("laptop"));
        fx.arango.clear();
        let m = refused(&fx, false, Some(&next)).await;
        assert!(m.contains("exists, and it is never overwritten"), "{m}");
        assert!(m.contains("that stopped left it, it can be deleted"), "{m}");

        std::fs::remove_file(&next).unwrap();
        fx.rotate("laptop", false, Some(&next)).await.1.unwrap();
        assert_eq!(client_of(&fx, &next).as_deref(), Some("laptop"));
    }

    /// The save failed after its rename: the new token is in the clients file,
    /// and a power loss may bring the old one back.
    #[tokio::test]
    async fn a_token_that_may_be_in_the_clients_file_is_unknown() {
        let fx = finished().await;
        let next = next_token(&fx);
        let file = fx.clients_file();
        let etc = file.parent().unwrap();
        // No file mode stops root.
        if std::fs::metadata(etc).unwrap().uid() == 0 {
            return;
        }
        // A folder that takes a rename and cannot be opened, so not synced.
        let mode = |mode| std::fs::set_permissions(etc, PermissionsExt::from_mode(mode)).unwrap();
        mode(0o300);
        let (rotated, result) = fx.rotate("laptop", false, Some(&next)).await;
        mode(0o700);
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("is written, but its folder"), "{m}");
        assert!(m.contains(TOKEN_LOCKED_OUT), "{m}");
        assert_eq!(
            (rotated.password, rotated.token),
            (Change::No, Change::Unknown)
        );
        assert_eq!(client_of(&fx, &next).as_deref(), Some("laptop"));
        let token = std::fs::read_to_string(&next).unwrap();
        assert!(!m.contains(token.trim_end()), "the message holds the token");

        // A file that cannot be read shows nothing about the old token.
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        let rotation = Rotation::check(&users, &file, "hades", "laptop", true, None).unwrap();
        assert!(!rotation.may_be_in_the_clients_file("another hash"));
        std::fs::write(&file, "fake").unwrap();
        assert!(rotation.may_be_in_the_clients_file("another hash"));
    }

    #[tokio::test]
    async fn a_token_file_that_cannot_be_made_changes_nothing() {
        let fx = finished().await;
        // `run` refuses this folder first. Here it goes after that check.
        let next = fx.token_dir().join("absent/laptop.token");
        let (_, result) = fx.rotate("laptop", false, Some(&next)).await;
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("the token of user 'laptop' was not changed"));
        let old = fx.token_dir().join("laptop.token");
        assert_eq!(client_of(&fx, &old).as_deref(), Some("laptop"));
    }

    /// The other user of the server keeps its own password and token.
    #[tokio::test]
    async fn a_rotation_touches_one_user() {
        let fx = finished().await;
        fx.add("reader", "reader_kb").await.unwrap();
        let shared: Option<Password> = fx.arango.password_of("hades");
        let next = next_token(&fx);
        fx.rotate("laptop", true, Some(&next)).await.1.unwrap();
        fx.assert_finished("reader", "reader_kb");
        assert!(fx.arango.password_of("hades") == shared);
    }

    // ── the identity folder (g9) ───────────────────────────────────

    fn day(day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 12, day).unwrap()
    }

    /// `laptop` with a certificate, in `laptop.identity`, and `reader` with a
    /// token alone. The log is empty.
    async fn with_a_certificate() -> Fx {
        let fx = Fx::new();
        let request = fx.identity_request("laptop", "laptop_kb", day(24));
        crate::commands::user_add::add(&fx.admin(), &request)
            .await
            .unwrap();
        fx.add("reader", "reader_kb").await.unwrap();
        fx.arango.clear();
        fx
    }

    fn next_dir(fx: &Fx) -> PathBuf {
        fx.token_dir().join("laptop-2.identity")
    }

    fn entry(fx: &Fx, name: &str) -> FileEntry {
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        doc.entry(name).unwrap().clone()
    }

    fn record(fx: &Fx) -> Option<RotationRecord> {
        fx.admin().users.rotation_record("laptop").unwrap()
    }

    /// The certificate and the token hash that `dir` holds, as an entry has them.
    fn pair_in(dir: &Path) -> (Option<String>, String) {
        let (cert, token) = identity_dir_hashes(dir).unwrap().unwrap();
        (Some(cert.to_string()), token)
    }

    fn pair_of(entry: &FileEntry) -> (Option<String>, String) {
        (entry.cert_sha256.clone(), entry.token_sha256.clone())
    }

    /// The folder is whole, the entry lists what it holds, and no record is left.
    fn assert_rotated_to(fx: &Fx, dir: &Path) {
        assert_eq!(pair_of(&entry(fx, "laptop")), pair_in(dir));
        assert!(key_fits(dir));
        assert_eq!(record(fx), None);
    }

    async fn identity_refused(fx: &Fx, password: bool, dir: &Path) -> String {
        let before = files(fx);
        let outcome = fx.rotate_identity("laptop", password, dir, day(26)).await;
        assert_refused(fx, before, outcome)
    }

    /// The policies of a daemon that starts now.
    fn daemon(fx: &Fx) -> ClientPolicies {
        let clients = ClientSet::load(&fx.clients_file()).unwrap();
        let accounts = AccountSet::load(&clients, Some(&fx.users_dir()), true).unwrap();
        let endpoint = hades_core::service::ConnectionPolicy::agent_only();
        ClientPolicies::new(clients, &accounts, &endpoint).unwrap()
    }

    /// Whether `daemon` accepts the token of the first folder with the
    /// certificate of the second.
    fn accepts(daemon: &ClientPolicies, token: &Path, cert: &Path) -> bool {
        let token = std::fs::read_to_string(token.join(TOKEN_FILE)).unwrap();
        let (cert, _) = identity_dir_hashes(cert).unwrap().unwrap();
        daemon.authorize(token.trim_end(), Some(&cert)).is_ok()
    }

    /// An identity rotation that stopped between the folder and the save.
    async fn stopped_before_the_save(fx: &Fx, dir: &Path) {
        let unwritable = fx.unwritable_clients_file();
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        let credentials = Credentials::IdentityDir {
            dir: dir.into(),
            endpoint_cert: endpoint_cert(),
            today: day(25),
        };
        let mut rotated = Rotated::default();
        let mut rotation = Rotation::check(
            &users,
            &unwritable,
            "hades",
            "laptop",
            false,
            Some(&credentials),
        )
        .unwrap();
        let none: Option<&crate::commands::user_arango::testing::Counted<FakeArango>> = None;
        let m = format!("{:#}", rotation.run(none, &mut rotated).await.unwrap_err());
        std::fs::remove_file(&unwritable).unwrap();
        assert!(m.contains("did not get into the clients file"), "{m}");
        assert!(m.contains("Run the same command again"), "{m}");
        assert!(!m.contains("may no longer work"), "{m}");
        assert_eq!(rotated.token, Change::No);
        assert_eq!(rotated.identity.unwrap().origin, Origin::New);
        for file in [TOKEN_FILE, KEY_FILE] {
            let secret = std::fs::read_to_string(dir.join(file)).unwrap();
            for line in secret.lines() {
                assert!(!m.contains(line), "the message holds a part of {file}");
            }
        }
    }

    #[tokio::test]
    async fn a_rotation_replaces_both_hashes_in_one_save() {
        let fx = with_a_certificate().await;
        let (old, next) = (fx.identity_dir("laptop"), next_dir(&fx));
        let (before, reader) = (entry(&fx, "laptop"), entry(&fx, "reader"));
        let old_files: Vec<_> = files(&fx)
            .into_iter()
            .filter(|(path, _)| path.starts_with(&old))
            .collect();
        let (rotated, result) = fx.rotate_identity("laptop", false, &next, day(26)).await;
        result.unwrap();
        assert_rotated_to(&fx, &next);
        let after = entry(&fx, "laptop");
        assert_ne!(after.token_sha256, before.token_sha256);
        assert_ne!(after.cert_sha256, before.cert_sha256);
        assert_eq!(after.cert_not_after.as_deref(), Some("2029-03-30"));
        // Nothing else in the entry, the other entry, or the old folder.
        let same = FileEntry {
            token_sha256: before.token_sha256.clone(),
            cert_sha256: before.cert_sha256.clone(),
            cert_not_after: before.cert_not_after.clone(),
            ..after.clone()
        };
        assert_eq!(same, before);
        assert_eq!(entry(&fx, "reader"), reader);
        let kept = files(&fx)
            .into_iter()
            .filter(|(path, _)| path.starts_with(&old));
        // `assert!`: a failure must not print the files.
        assert!(kept.collect::<Vec<_>>() == old_files);

        assert_eq!((rotated.password, rotated.token), (Change::No, Change::Yes));
        assert_eq!(
            rotated.identity,
            Some(Identity {
                dir: next,
                cert_sha256: after.cert_sha256.unwrap(),
                cert_not_after: "2029-03-30".into(),
                origin: Origin::New,
                had_cert: true,
            })
        );
        assert!(fx.arango.calls().is_empty(), "it needs no ArangoDB");
    }

    #[tokio::test]
    async fn an_entry_without_a_certificate_gets_one_by_a_rotation() {
        let fx = finished().await;
        let next = next_dir(&fx);
        let (rotated, result) = fx.rotate_identity("laptop", true, &next, day(26)).await;
        result.unwrap();
        assert_rotated_to(&fx, &next);
        assert_eq!(
            (rotated.password, rotated.token),
            (Change::Yes, Change::Yes)
        );
        assert!(!rotated.identity.unwrap().had_cert);
        assert_password_agrees(&fx, "laptop");
    }

    #[tokio::test]
    async fn the_old_pair_works_until_the_restart_and_the_new_pair_after() {
        let fx = with_a_certificate().await;
        let (old, new) = (fx.identity_dir("laptop"), next_dir(&fx));
        let before = daemon(&fx);
        fx.rotate_identity("laptop", false, &new, day(26))
            .await
            .1
            .unwrap();
        let after = daemon(&fx);
        assert!(accepts(&before, &old, &old) && !accepts(&before, &new, &new));
        assert!(accepts(&after, &new, &new) && !accepts(&after, &old, &old));
        for daemon in [&before, &after] {
            assert!(!accepts(daemon, &old, &new) && !accepts(daemon, &new, &old));
        }
    }

    #[tokio::test]
    async fn a_token_only_rotation_of_an_entry_with_a_certificate_is_refused() {
        let fx = with_a_certificate().await;
        let next = next_token(&fx);
        for password in [false, true] {
            let m = refused(&fx, password, Some(&next)).await;
            assert_eq!(
                m,
                "client 'laptop' lists a certificate, so its token and certificate change \
                 together: give --identity-dir. Nothing was changed."
            );
        }
        // The password alone is another matter.
        fx.rotate("laptop", true, None).await.1.unwrap();
        assert_password_agrees(&fx, "laptop");
    }

    /// Every refusal of an identity folder comes before the password is new.
    #[tokio::test]
    async fn an_identity_folder_that_cannot_be_used_stops_the_whole_run() {
        use std::fs::{create_dir, remove_dir};
        let fx = with_a_certificate().await;
        let mode = |path: &Path, mode| {
            std::fs::set_permissions(path, PermissionsExt::from_mode(mode)).unwrap()
        };
        let (dir, open) = (next_dir(&fx), fx.token_dir().join("open"));
        create_dir(&open).unwrap();
        mode(&open, 0o777);
        let etc = fx.clients_file().parent().unwrap().to_path_buf();
        for password in [false, true] {
            for (path, want) in [
                (fx.users_dir().join("d"), "is in the users folder"),
                (fx.clients_file(), "is the clients file or its folder"),
                (etc.clone(), "is the clients file or its folder"),
                (fx.token_dir().join("absent/d"), "does not exist"),
                (open.join("d"), "can be written by more than its owner"),
                (fx.identity_dir("laptop"), "client 'laptop' uses it"),
            ] {
                let m = identity_refused(&fx, password, &path).await;
                assert!(m.contains(want), "{m}");
            }
            create_dir(&dir).unwrap();
            let m = identity_refused(&fx, password, &dir).await;
            let want = format!("identity folder {} exists", dir.display());
            assert!(m.contains(&want), "{m}");
            assert!(m.contains("remove it, or name another folder"), "{m}");
            remove_dir(&dir).unwrap();
        }
    }

    /// The folder of another client is named as that client's.
    #[tokio::test]
    async fn the_folder_of_another_client_is_not_offered_for_removal() {
        let fx = with_a_certificate().await;
        let theirs = fx.token_dir().join("reader.identity");
        fx.rotate_identity("reader", false, &theirs, day(24))
            .await
            .1
            .unwrap();
        let m = identity_refused(&fx, false, &theirs).await;
        assert!(m.contains("client 'reader' uses it"), "{m}");
        assert!(!m.contains("remove it"), "{m}");
    }

    // ── stops of an identity rotation ──────────────────────────────

    #[tokio::test]
    async fn a_rotation_that_stopped_before_its_folder_makes_a_new_pair() {
        let fx = with_a_certificate().await;
        let (old, next) = (entry(&fx, "laptop"), next_dir(&fx));
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        let file = fx.clients_file();
        let credentials = Credentials::IdentityDir {
            dir: next.clone(),
            endpoint_cert: endpoint_cert(),
            today: day(25),
        };
        let mut rotation =
            Rotation::check(&users, &file, "hades", "laptop", false, Some(&credentials)).unwrap();
        // After the check, so the write of the folder fails.
        std::fs::create_dir(&next).unwrap();
        let mut rotated = Rotated::default();
        let result = rotation.run(Some(&fx.arango), &mut rotated).await;
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("certificate and token of user 'laptop' were not changed"));
        // The password went first, and the report has no folder.
        assert_eq!((rotated.password, rotated.token), (Change::Yes, Change::No));
        assert_eq!(rotated.identity, None);
        drop(rotation);
        drop(users);
        std::fs::remove_dir(&next).unwrap();
        let lost = record(&fx).unwrap();
        assert_eq!(entry(&fx, "laptop"), old);

        let (rotated, result) = fx.rotate_identity("laptop", false, &next, day(26)).await;
        result.unwrap();
        assert_rotated_to(&fx, &next);
        assert_eq!(rotated.identity.unwrap().origin, Origin::New);
        assert_ne!(entry(&fx, "laptop").token_sha256, lost.token_sha256);
    }

    #[tokio::test]
    async fn a_rotation_that_stopped_before_the_save_is_finished_with_its_folder() {
        let fx = with_a_certificate().await;
        let (old, next) = (fx.identity_dir("laptop"), next_dir(&fx));
        stopped_before_the_save(&fx, &next).await;
        // Until the second run the old pair is the one, also after a restart.
        let stopped = daemon(&fx);
        assert!(accepts(&stopped, &old, &old) && !accepts(&stopped, &next, &next));
        assert!(!accepts(&stopped, &old, &next) && !accepts(&stopped, &next, &old));

        let made = pair_in(&next);
        // The endpoint has another certificate by now.
        let endpoint = another_endpoint_cert();
        assert!(!holds_endpoint_cert(&next, &endpoint));
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        let file = fx.clients_file();
        let credentials = Credentials::IdentityDir {
            dir: next.clone(),
            endpoint_cert: endpoint,
            today: day(27),
        };
        let mut rotated = Rotated::default();
        let mut rotation =
            Rotation::check(&users, &file, "hades", "laptop", false, Some(&credentials)).unwrap();
        rotation.run(Some(&fx.arango), &mut rotated).await.unwrap();
        drop(rotation);
        drop(users);
        assert_rotated_to(&fx, &next);
        assert_eq!(pair_in(&next), made);
        let Credentials::IdentityDir { endpoint_cert, .. } = &credentials else {
            unreachable!()
        };
        assert!(holds_endpoint_cert(&next, endpoint_cert));
        let identity = rotated.identity.unwrap();
        assert_eq!(identity.origin, Origin::Adopted);
        // The day of the run that made it, and not of this one.
        assert_eq!(identity.cert_not_after, "2029-03-29");
        assert_eq!(
            entry(&fx, "laptop").cert_not_after.as_deref(),
            Some("2029-03-29")
        );
    }

    /// The same command finishes, says that nothing is new, and changes no pair.
    #[tokio::test]
    async fn a_rotation_that_stopped_after_the_save_is_finished_and_makes_nothing() {
        let fx = with_a_certificate().await;
        let next = next_dir(&fx);
        stopped_before_the_save(&fx, &next).await;
        let left = record(&fx).unwrap();
        fx.rotate_identity("laptop", false, &next, day(26))
            .await
            .1
            .unwrap();
        fx.admin().users.save_rotation_record(&left).unwrap();
        let before = entry(&fx, "laptop");

        let (rotated, result) = fx.rotate_identity("laptop", false, &next, day(27)).await;
        result.unwrap();
        assert_eq!(rotated.identity.unwrap().origin, Origin::InForce);
        assert_eq!(rotated.token, Change::Yes);
        assert_eq!(entry(&fx, "laptop"), before);
        assert_rotated_to(&fx, &next);

        // Once it is finished, the folder is one that a client uses.
        let m = identity_refused(&fx, true, &next).await;
        assert!(m.contains("client 'laptop' uses it"), "{m}");
    }

    #[tokio::test]
    async fn a_folder_that_was_rotated_out_never_comes_back() {
        let fx = with_a_certificate().await;
        let (first, second) = (fx.identity_dir("laptop"), next_dir(&fx));
        stopped_before_the_save(&fx, &second).await;
        let of_second = record(&fx).unwrap();
        fx.rotate_identity("laptop", false, &second, day(26))
            .await
            .1
            .unwrap();
        let third = fx.token_dir().join("third");
        fx.rotate_identity("laptop", false, &third, day(26))
            .await
            .1
            .unwrap();
        for with_record in [false, true] {
            if with_record {
                // As after a stop before its removal and an entry that was then
                // changed by hand.
                fx.admin().users.save_rotation_record(&of_second).unwrap();
            }
            for old in [&first, &second] {
                let m = identity_refused(&fx, true, old).await;
                assert!(m.contains("does not hold the certificate and token"), "{m}");
                assert!(m.contains("No client in the clients file uses it"), "{m}");
            }
        }
        assert_eq!(pair_of(&entry(&fx, "laptop")), pair_in(&third));
    }

    /// A folder that lost a file, or holds a half of another issue.
    #[tokio::test]
    async fn a_folder_of_a_stopped_rotation_is_adopted_only_whole() {
        let fx = with_a_certificate().await;
        let (old, next) = (fx.identity_dir("laptop"), next_dir(&fx));
        stopped_before_the_save(&fx, &next).await;
        let key = std::fs::read(next.join(KEY_FILE)).unwrap();
        std::fs::remove_file(next.join(KEY_FILE)).unwrap();
        let m = identity_refused(&fx, true, &next).await;
        assert!(m.contains("client.key is missing or not usable"), "{m}");
        std::fs::write(next.join(KEY_FILE), key).unwrap();
        let token = std::fs::read(next.join(TOKEN_FILE)).unwrap();
        std::fs::copy(old.join(TOKEN_FILE), next.join(TOKEN_FILE)).unwrap();
        identity_refused(&fx, true, &next).await;
        std::fs::write(next.join(TOKEN_FILE), token).unwrap();

        // Whole again, and with an end date that is none.
        let good = record(&fx).unwrap();
        let bad = RotationRecord {
            cert_not_after: "soon".into(),
            ..good.clone()
        };
        fx.admin().users.save_rotation_record(&bad).unwrap();
        let m = identity_refused(&fx, true, &next).await;
        assert!(m.contains("holds no valid end date"), "{m}");
        fx.admin().users.save_rotation_record(&good).unwrap();
        fx.rotate_identity("laptop", false, &next, day(26))
            .await
            .1
            .unwrap();
        assert_rotated_to(&fx, &next);
    }

    /// Which runs end the wait for the folder of a stopped rotation.
    #[tokio::test]
    async fn no_finished_rotation_leaves_a_record_that_is_out_of_date() {
        // A new password is no reason to give up a pair that is still wanted.
        let fx = finished().await;
        let next = next_dir(&fx);
        stopped_before_the_save(&fx, &next).await;
        let waiting = record(&fx).unwrap();
        fx.rotate("laptop", true, None).await.1.unwrap();
        assert_eq!(record(&fx).as_ref(), Some(&waiting));
        fx.arango.clear();

        // A new token is, and then the folder is not used any more.
        fx.rotate("laptop", false, Some(&next_token(&fx)))
            .await
            .1
            .unwrap();
        assert_eq!(record(&fx), None);
        let m = identity_refused(&fx, false, &next).await;
        assert!(m.contains("does not hold the certificate and token"), "{m}");

        // Another folder, too.
        let other = fx.token_dir().join("other");
        fx.admin()
            .users
            .save_rotation_record(&RotationRecord {
                replaces_token_sha256: entry(&fx, "laptop").token_sha256,
                ..waiting.clone()
            })
            .unwrap();
        fx.rotate_identity("laptop", false, &other, day(26))
            .await
            .1
            .unwrap();
        assert_rotated_to(&fx, &other);

        // And one that is out of date goes with a new password.
        fx.admin().users.save_rotation_record(&waiting).unwrap();
        fx.rotate("laptop", true, None).await.1.unwrap();
        assert_eq!(record(&fx), None);
    }

    /// The next user of the name gets no part of an old rotation.
    #[tokio::test]
    async fn a_removed_or_a_new_user_has_no_rotation_record() {
        let fx = with_a_certificate().await;
        let next = next_dir(&fx);
        stopped_before_the_save(&fx, &next).await;
        let waiting = record(&fx).unwrap();
        fx.remove("laptop").await.unwrap();
        assert_eq!(record(&fx), None);

        // The entry of `desk` was taken out by hand, and its record stayed.
        let of_desk = RotationRecord {
            name: "desk".into(),
            ..waiting
        };
        fx.admin().users.save_rotation_record(&of_desk).unwrap();
        fx.add("desk", "desk_kb").await.unwrap();
        assert_eq!(fx.admin().users.rotation_record("desk").unwrap(), None);
    }

    /// The save failed after its rename, so the new pair may be in force.
    #[tokio::test]
    async fn a_pair_that_may_be_in_the_clients_file_is_unknown_and_then_finished() {
        let fx = with_a_certificate().await;
        let next = next_dir(&fx);
        let etc = fx.clients_file().parent().unwrap().to_path_buf();
        // No file mode stops root.
        if std::fs::metadata(&etc).unwrap().uid() == 0 {
            return;
        }
        let mode = |mode| std::fs::set_permissions(&etc, PermissionsExt::from_mode(mode)).unwrap();
        mode(0o300);
        let (rotated, result) = fx.rotate_identity("laptop", false, &next, day(25)).await;
        mode(0o700);
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("The old certificate and token may no longer work"));
        assert_eq!(rotated.token, Change::Unknown);
        let (rotated, result) = fx.rotate_identity("laptop", false, &next, day(26)).await;
        result.unwrap();
        assert_eq!(rotated.identity.unwrap().origin, Origin::InForce);
        assert_rotated_to(&fx, &next);
    }
}

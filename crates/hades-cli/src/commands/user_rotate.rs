//! `hades user rotate` (g7, s35): a user gets a new ArangoDB password, a new
//! bearer token, or both.
//!
//! Both are changed only for a user that the clients file names, with an
//! account of its own: with `root` in a hand-edited entry, the ArangoDB root
//! user would get a new password, and a file in the users folder would hold it.
//! Every refusal but one comes from the files alone, before any request. That
//! an account does not exist is found with a read, before anything is changed.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::{Value, json};

use super::mcp_clients::ClientsDoc;
use super::user::check_entries;
use super::user_add::refusal;
use super::user_arango::{UserBackend, may_have_been_sent};
use super::user_secrets::{random_secret, sha256_hex};
use super::user_store::{UsersDir, token_file_hash, write_token_file};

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
    pub token: Change,
}

/// What [`Change::Unknown`] means for the user. `secret` is `password` or
/// `token`. The error and the notice both say it.
pub(crate) fn may_be_locked_out(name: &str, secret: &str) -> String {
    format!(
        "The old {secret} may no longer work, and then calls from '{name}' fail until this command \
         is run again and the daemon is restarted"
    )
}

/// One `user rotate` that no check refused.
pub(crate) struct Rotation<'a> {
    users: &'a UsersDir,
    clients_file: &'a Path,
    doc: ClientsDoc,
    name: &'a str,
    /// The entry's, which need not be the user's name.
    account: String,
    token_file: Option<&'a Path>,
}

impl<'a> Rotation<'a> {
    /// Every refusal that needs no ArangoDB. Nothing is written, and it comes
    /// before the root login. With both secrets to change, a token file that is
    /// in the way must stop the run before the password is new (s35).
    pub(crate) fn check(
        users: &'a UsersDir,
        clients_file: &'a Path,
        service: &str,
        name: &'a str,
        token_file: Option<&'a Path>,
    ) -> Result<Self> {
        Self::find(users, clients_file, service, name, token_file)
            .map_err(|e| refusal(format!("{e:#}")))
    }

    fn find(
        users: &'a UsersDir,
        clients_file: &'a Path,
        service: &str,
        name: &'a str,
        token_file: Option<&'a Path>,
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
        let account = entry.arango_user.clone().with_context(|| {
            format!("client '{name}' has no arango_user, so it is not a user this command manages")
        })?;
        check_entries(&doc, clients_file, service)?;
        if let Some(path) = token_file {
            check_token_file(&doc, path)?;
        }
        Ok(Self {
            users,
            clients_file,
            doc,
            name,
            account,
            token_file,
        })
    }

    /// With `arango`, the password is changed, and it goes first. With a token
    /// file, the token is.
    pub(crate) async fn run<B: UserBackend>(
        &mut self,
        arango: Option<&B>,
        rotated: &mut Rotated,
    ) -> Result<()> {
        if let Some(arango) = arango {
            self.password(arango, &mut rotated.password).await?;
        }
        if let Some(path) = self.token_file {
            self.token(path, &mut rotated.token)?;
        }
        Ok(())
    }

    /// ArangoDB first: the new password is on disk only when it is the one that
    /// works. The old one stops at once.
    async fn password<B: UserBackend>(&self, arango: &B, change: &mut Change) -> Result<()> {
        let (name, account) = (self.name, &self.account);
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

    /// Read from the file, and true when that fails: only an entry that still
    /// holds another hash shows that the old token is in force.
    fn may_be_in_the_clients_file(&self, hash: &str) -> bool {
        match ClientsDoc::load(self.clients_file) {
            Ok(doc) => doc.entry(self.name).is_none_or(|e| e.token_sha256 == hash),
            Err(_) => true,
        }
    }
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
    use crate::commands::mcp_clients::ClientSet;
    use crate::commands::user::testing::Fx;
    use crate::commands::user_arango::testing::FakeArango;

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
        let (rotated, result) = fx.rotate("laptop", password, token_file).await;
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

    /// The certificate fields (g9) and the other entries come back as they were.
    #[tokio::test]
    async fn a_rotated_token_changes_nothing_else_in_the_clients_file() {
        let fx = finished().await;
        fx.add("reader", "reader_kb").await.unwrap();
        fx.write_entry("viewer", None, Some("shared_kb"));
        let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        for (name, digit) in [("laptop", "a"), ("viewer", "b")] {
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
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        let mut rotation =
            Rotation::check(&users, &unwritable, "hades", "laptop", Some(&next)).unwrap();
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
        let rotation = Rotation::check(&users, &file, "hades", "laptop", None).unwrap();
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
}

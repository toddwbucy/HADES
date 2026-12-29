//! `hades user agent` (g8): the entry of an agent that works for a user, and the
//! agent's own credentials.
//!
//! Both commands change files alone. In this step an agent has no ArangoDB
//! account: its calls log in as its user's, so there is nothing to ask ArangoDB
//! and no root password is needed.
//!
//! An agent entry lives only beside its user's: `user remove` takes both out in
//! one save. Its credentials are its own, so new ones for its user leave them
//! valid, and `user rotate` says so.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

use super::mcp_clients::{ClientTier, ClientsDoc, FileEntry};
use super::user::{UserArgs, check_entries, delivery, may_be_a_users_account};
use super::user_add::{Credentials, Delivered, check_place, refusal};
use super::user_certs::{discard_folder, issue, write_identity_dir};
use super::user_secrets::{random_secret, sha256_hex};
use super::user_store::{UsersDir, check_name, discard, folder_of, write_token_file};

#[derive(Debug, clap::Subcommand)]
pub enum AgentCmd {
    /// Make an agent of a user: an entry in the clients file, and a token file
    /// or an identity folder of its own.
    ///
    /// The agent reads its user's database and writes workspaces in it. It has
    /// no ArangoDB account, so this asks for no root password.
    Add(AgentAddArgs),

    /// Remove an agent's entry from the clients file. Its user stays.
    Remove(AgentRemoveArgs),
}

#[derive(Debug, clap::Args)]
#[command(group = clap::ArgGroup::new("credentials")
    .required(true)
    .args(["token_file", "identity_dir"]))]
pub struct AgentAddArgs {
    /// The agent's name, which is its client name.
    pub name: String,

    /// The user this agent acts for.
    #[arg(long)]
    pub of: String,

    /// Where the agent's new bearer token is written, mode 0600. The file must
    /// not exist.
    #[arg(long)]
    pub token_file: Option<PathBuf>,

    /// Where the agent's identity folder is made, mode 0700. The rules are those
    /// of `user add --identity-dir`.
    #[arg(long)]
    pub identity_dir: Option<PathBuf>,

    #[command(flatten)]
    pub common: UserArgs,
}

#[derive(Debug, clap::Args)]
pub struct AgentRemoveArgs {
    pub name: String,

    #[command(flatten)]
    pub common: UserArgs,
}

/// Make the agent `name` of `user`. The secrets are written first, as `user
/// rotate` does: an entry whose token nobody has would be of no use.
pub(crate) fn agent_add(
    users: &UsersDir,
    clients_file: &Path,
    service: &str,
    name: &str,
    user: &str,
    credentials: &Credentials,
) -> Result<Delivered> {
    let mut doc = check_add(users, clients_file, service, name, user, credentials)
        .map_err(|e| refusal(format!("{e:#}")))?;
    // One that an entry taken out by hand left behind. It is out of date by its
    // own words, as in `user add`.
    users.remove_rotation_record(name)?;

    let token = random_secret()?;
    let mut entry = FileEntry {
        name: name.into(),
        tier: ClientTier::Read,
        token_sha256: sha256_hex(&token),
        default_db: None,
        arango_user: None,
        agent_of: Some(user.into()),
        cert_sha256: None,
        cert_not_after: None,
    };
    let delivered = match credentials {
        Credentials::TokenFile(path) => {
            write_token_file(path, &token)?;
            Delivered::TokenFile(path.clone())
        }
        Credentials::IdentityDir {
            dir,
            endpoint_cert,
            today,
        } => {
            let issued = issue(name, *today)?;
            write_identity_dir(dir, &issued, &token, endpoint_cert)?;
            let (cert, end) = (
                issued.fingerprint().to_string(),
                issued.not_after().to_string(),
            );
            entry.cert_sha256 = Some(cert.clone());
            entry.cert_not_after = Some(end.clone());
            Delivered::IdentityDir {
                dir: dir.clone(),
                cert_sha256: cert,
                cert_not_after: end,
            }
        }
    };
    doc.add(entry)
        .and_then(|()| doc.save(users.gid()))
        .map_err(|e| not_saved(clients_file, name, credentials, e))?;
    Ok(delivered)
}

/// Every refusal. Nothing is written here.
fn check_add(
    users: &UsersDir,
    clients_file: &Path,
    service: &str,
    name: &str,
    user: &str,
    credentials: &Credentials,
) -> Result<ClientsDoc> {
    // Neither is repeated when it breaks the rule: a secret may have been
    // pasted there.
    check_name(name)?;
    check_name(user)?;
    ensure!(
        may_be_a_users_account(name, service),
        "the name '{name}' is reserved: it is an ArangoDB account that is not a user's"
    );
    let file = clients_file.display();
    let doc = ClientsDoc::load(clients_file)?;
    check_entries(&doc, clients_file, service)?;
    ensure!(
        doc.entry(name).is_none(),
        "'{name}' is already in {file}. Name another agent"
    );
    // An unfinished setup of `name` would find this entry in its way. One of
    // `user` may still have to write its entry again, which it cannot while an
    // agent names it.
    for unfinished in [name, user] {
        ensure!(
            users.record(unfinished)?.is_none(),
            "the setup of user '{unfinished}' is unfinished. Finish it with the command that \
             began it, or clear it with `hades user remove {unfinished} --force`"
        );
    }
    ensure!(
        doc.entry(user).is_some_and(|e| e.arango_user.is_some()),
        "'{user}' is not a user in {file}: an agent acts for an entry with an arango_user"
    );
    check_place(credentials, users.path(), clients_file)?;
    let (what, path) = match credentials {
        Credentials::TokenFile(path) => {
            let folder = folder_of(path);
            ensure!(
                folder.is_dir(),
                "the folder {} of the token file does not exist",
                folder.display()
            );
            ("token file", path)
        }
        Credentials::IdentityDir { dir, .. } => ("identity folder", dir),
    };
    let at = path.display();
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(doc),
        Err(e) => Err(e).with_context(|| format!("{what} {at} cannot be checked")),
        // It may hold what another client needs, so its removal is not offered.
        Ok(_) => bail!("{what} {at} exists, and it is never written over. Name another path"),
    }
}

/// What a failed save leaves. New secrets that no entry lists open nothing, so
/// they are removed, and the same command can run again.
fn not_saved(
    clients_file: &Path,
    name: &str,
    credentials: &Credentials,
    error: anyhow::Error,
) -> anyhow::Error {
    // A save can also fail after its rename, and then the agent is there.
    let absent = ClientsDoc::load(clients_file).is_ok_and(|doc| doc.entry(name).is_none());
    let (Credentials::TokenFile(path) | Credentials::IdentityDir { dir: path, .. }) = credentials;
    if !absent {
        return error.context(format!(
            "agent '{name}' may be in the clients file, and its secrets are in {}. To begin \
             again, run `hades user agent remove {name}`, and then this command with another path",
            path.display()
        ));
    }
    let error = match credentials {
        Credentials::TokenFile(path) => discard(path, error),
        Credentials::IdentityDir { dir, .. } => discard_folder(dir, error),
    };
    error.context(format!("agent '{name}' was not made"))
}

/// Take the entry of agent `name` out, and return the user it was an agent of.
pub(crate) fn agent_remove(users: &UsersDir, clients_file: &Path, name: &str) -> Result<String> {
    let (mut doc, user) =
        check_remove(clients_file, name).map_err(|e| refusal(format!("{e:#}")))?;
    // Before the entry: without it a second run finds no agent (g9).
    users.remove_rotation_record(name)?;
    doc.remove(name)?;
    doc.save(users.gid()).map_err(|e| {
        // A save can also fail after its rename, and then a second run finds no
        // agent.
        let gone = ClientsDoc::load(clients_file).is_ok_and(|doc| doc.entry(name).is_none());
        e.context(if gone {
            format!(
                "agent '{name}' is removed from the clients file. Restart the daemon: until then \
                 the agent's token works"
            )
        } else {
            format!(
                "the removal of agent '{name}' stopped. Run the same `hades user agent remove` \
                 again to finish it"
            )
        })
    })?;
    Ok(user)
}

fn check_remove(clients_file: &Path, name: &str) -> Result<(ClientsDoc, String)> {
    check_name(name)?;
    let doc = ClientsDoc::load(clients_file)?;
    let user = doc.entry(name).and_then(|entry| entry.agent_of.clone());
    let user = user.with_context(|| {
        format!(
            "'{name}' is not an agent entry in {}",
            clients_file.display()
        )
    })?;
    Ok((doc, user))
}

/// The `success` and the data of the `user.agent.add` envelope. It names files
/// and holds no secret.
pub(crate) fn agent_add_envelope(
    name: &str,
    user: &str,
    clients_file: &Path,
    result: &Result<Delivered>,
) -> (bool, Value) {
    let report = match result {
        Ok(delivered) => {
            let (token_file, identity_dir, cert, not_after) = delivery(delivered);
            json!({
                "name": name,
                "agent_of": user,
                "clients_file": clients_file.display().to_string(),
                "token_file": token_file,
                "identity_dir": identity_dir,
                "cert_sha256": cert,
                "cert_not_after": not_after,
                "restart_required": true,
            })
        }
        Err(e) => json!({ "name": name, "agent_of": user, "error": format!("{e:#}") }),
    };
    (result.is_ok(), report)
}

/// As [`agent_add_envelope`], for `user.agent.remove`.
pub(crate) fn agent_remove_envelope(name: &str, result: &Result<String>) -> (bool, Value) {
    let report = match result {
        Ok(user) => json!({ "name": name, "agent_of": user, "restart_required": true }),
        Err(e) => json!({ "name": name, "error": format!("{e:#}") }),
    };
    (result.is_ok(), report)
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::PathBuf;

    use chrono::NaiveDate;
    use hades_core::service::ConnectionPolicy;
    use hades_core::workspace::CallerRole;
    use serde_json::{Value, json};

    use super::*;
    use crate::commands::mcp_accounts::AccountSet;
    use crate::commands::mcp_clients::{ClientSet, policy_for};
    use crate::commands::mcp_server::ClientPolicies;
    use crate::commands::user::testing::Fx;
    use crate::commands::user::{UserCmd, rotate_envelope, rotate_notices};
    use crate::commands::user_certs::testing::{endpoint_cert, key_fits};
    use crate::commands::user_certs::{KEY_FILE, TOKEN_FILE, identity_dir_hashes};
    use crate::commands::user_list::list_notices;
    use crate::commands::user_rotate::Change;
    use crate::commands::user_store::{ROTATION_FORMAT, RotationRecord};

    /// `laptop` with `laptop_kb` and its agent `reader`. The log is empty.
    async fn with_agent() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add_agent("reader", "laptop").unwrap();
        fx.arango.clear();
        fx
    }

    fn day(day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 12, day).unwrap()
    }

    fn identity(dir: &Path) -> Credentials {
        Credentials::IdentityDir {
            dir: dir.into(),
            endpoint_cert: endpoint_cert(),
            today: day(24),
        }
    }

    fn token_file(fx: &Fx, name: &str) -> PathBuf {
        fx.token_dir().join(format!("{name}.token"))
    }

    /// The folder of the clients file takes a rename and cannot be synced, so
    /// each save fails after its rename. False for root, whom no mode stops.
    fn sync_fails(fx: &Fx, fails: bool) -> bool {
        let file = fx.clients_file();
        let etc = file.parent().unwrap();
        let mode = if fails { 0o300 } else { 0o700 };
        std::fs::set_permissions(etc, PermissionsExt::from_mode(mode)).unwrap();
        std::fs::metadata(etc).unwrap().uid() != 0
    }

    /// The record of an identity rotation of `name` that stopped.
    fn leave_rotation_record(fx: &Fx, name: &str) {
        let record = RotationRecord {
            format: ROTATION_FORMAT.into(),
            name: name.into(),
            replaces_token_sha256: "a".repeat(64),
            token_sha256: "b".repeat(64),
            cert_sha256: "c".repeat(64),
            cert_not_after: "2029-03-28".into(),
        };
        fx.admin().users.save_rotation_record(&record).unwrap();
    }

    fn doc(fx: &Fx) -> ClientsDoc {
        ClientsDoc::load_or_new(&fx.clients_file()).unwrap()
    }

    fn names(fx: &Fx) -> Vec<String> {
        doc(fx).entries().iter().map(|e| e.name.clone()).collect()
    }

    /// Every path under the folders of the install, with its content. Not the
    /// lock file, which the first command makes.
    fn files(fx: &Fx) -> Vec<(PathBuf, Vec<u8>)> {
        let clients = fx.clients_file();
        let mut found = Vec::new();
        let mut folders = vec![
            fx.users_dir(),
            clients.parent().unwrap().into(),
            fx.token_dir(),
        ];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path.clone());
                }
                let content = std::fs::read(&path).unwrap_or_default();
                found.push((path, content));
            }
        }
        found.retain(|(path, _)| !path.ends_with(".lock"));
        found.sort();
        found
    }

    /// The client that a daemon which starts now takes the token in `path` for.
    fn client_of(fx: &Fx, path: &Path) -> Option<String> {
        let token = std::fs::read_to_string(path).unwrap();
        let set = ClientSet::load(&fx.clients_file()).unwrap();
        set.authenticate(token.trim_end()).map(|c| c.name.clone())
    }

    // ── agent add ──────────────────────────────────────────────────

    #[tokio::test]
    async fn agent_add_writes_an_entry_and_a_token_and_asks_arangodb_nothing() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.clear();
        let laptop = doc(&fx).entry("laptop").unwrap().clone();
        let delivered = fx.add_agent("reader", "laptop").unwrap();
        let token = token_file(&fx, "reader");
        assert_eq!(delivered, Delivered::TokenFile(token.clone()));

        let set = ClientSet::load(&fx.clients_file()).unwrap();
        let reader = set.clients().iter().find(|c| c.name == "reader").unwrap();
        assert_eq!(reader.agent_of.as_deref(), Some("laptop"));
        assert_eq!(reader.default_db.as_deref(), Some("laptop_kb"));
        assert_eq!((&reader.arango_user, reader.cert), (&None, None));
        assert_eq!(reader.tier, ClientTier::Read);
        assert_eq!(client_of(&fx, &token).as_deref(), Some("reader"));
        let mode = std::fs::metadata(&token).unwrap().permissions().mode();
        assert_eq!(mode & 0o7777, 0o600);
        // The user's own entry and token stay as they were.
        assert_eq!(doc(&fx).entry("laptop"), Some(&laptop));
        let own = client_of(&fx, &token_file(&fx, "laptop"));
        assert_eq!(own.as_deref(), Some("laptop"));
        assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        // No password file was made for the agent.
        assert!(!fx.admin().users.password_path("reader").exists());
    }

    /// What the command wrote, through the daemon's own three loaders: the
    /// agent logs in as its user and has the policy of an agent.
    #[tokio::test]
    async fn the_daemon_takes_the_agent_for_an_agent_with_both_halves_of_its_folder() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let dir = fx.identity_dir("reader");
        let delivered = fx
            .add_agent_with("reader", "laptop", &identity(&dir))
            .unwrap();
        let entry = doc(&fx).entry("reader").unwrap().clone();
        let (cert, hash) = identity_dir_hashes(&dir).unwrap().unwrap();
        assert_eq!(entry.token_sha256, hash);
        assert_eq!(entry.cert_sha256, Some(cert.to_string()));
        assert_eq!(entry.cert_not_after.as_deref(), Some("2029-03-28"));
        assert_eq!(
            delivered,
            Delivered::IdentityDir {
                dir: dir.clone(),
                cert_sha256: cert.to_string(),
                cert_not_after: "2029-03-28".into(),
            }
        );
        assert!(key_fits(&dir));
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode(&dir), 0o700);
        for file in [KEY_FILE, TOKEN_FILE] {
            assert_eq!(mode(&dir.join(file)), 0o600, "{file}");
        }

        let clients = ClientSet::load(&fx.clients_file()).unwrap();
        let accounts = AccountSet::load(&clients, Some(&fx.users_dir()), true).unwrap();
        assert_eq!(accounts.for_client("reader").unwrap().user, "laptop");
        let policy =
            policy_for(&ConnectionPolicy::agent_only(), &clients.clients()[1], None).unwrap();
        assert_eq!(policy.role, CallerRole::Agent);
        assert_eq!(policy.acts_for.as_deref(), Some("laptop"));
        let endpoint = ConnectionPolicy::agent_only();
        let daemon = ClientPolicies::new(clients, &accounts, &endpoint, None).unwrap();
        let token = std::fs::read_to_string(dir.join(TOKEN_FILE)).unwrap();
        // `assert!`: a failure must not print the token.
        assert!(daemon.authorize(token.trim_end(), Some(&cert)).is_ok());
        assert!(daemon.authorize(token.trim_end(), None).is_err());
        let laptop = std::fs::read_to_string(token_file(&fx, "laptop")).unwrap();
        assert!(daemon.authorize(laptop.trim_end(), Some(&cert)).is_err());
    }

    #[tokio::test]
    async fn each_agent_add_refusal_changes_nothing() {
        let fx = with_agent().await;
        fx.write_entry("desk", None, None);
        // A setup of `phone` that stopped, with a record and no entry.
        fx.arango.lose_ack("create_database");
        fx.add("phone", "phone_kb").await.unwrap_err();
        std::fs::write(fx.token_dir().join("taken"), "x").unwrap();
        let file = fx.clients_file().display().to_string();
        let at = |name: &str| fx.token_dir().join(name);
        let new = Credentials::TokenFile(at("new"));
        let before = files(&fx);
        let taken = format!("token file {} exists", at("taken").display());
        let folder = format!("identity folder {} exists", at("taken").display());
        let absent = Credentials::TokenFile(at("absent/new"));
        for (name, user, credentials, want) in [
            (
                "laptop",
                "laptop",
                &new,
                format!("'laptop' is already in {file}"),
            ),
            (
                "reader",
                "laptop",
                &new,
                format!("'reader' is already in {file}"),
            ),
            (
                "second",
                "nobody",
                &new,
                format!("'nobody' is not a user in {file}"),
            ),
            (
                "second",
                "desk",
                &new,
                format!("'desk' is not a user in {file}"),
            ),
            (
                "second",
                "reader",
                &new,
                format!("'reader' is not a user in {file}"),
            ),
            (
                "second",
                "phone",
                &new,
                "the setup of user 'phone' is unfinished".into(),
            ),
            (
                "phone",
                "laptop",
                &new,
                "the setup of user 'phone' is unfinished".into(),
            ),
            ("hades", "laptop", &new, "'hades' is reserved".into()),
            ("root", "laptop", &new, "'root' is reserved".into()),
            (
                "second",
                "laptop",
                &Credentials::TokenFile(at("taken")),
                taken,
            ),
            ("second", "laptop", &identity(&at("taken")), folder),
            (
                "second",
                "laptop",
                &absent,
                format!(
                    "the folder {} of the token file does not exist",
                    at("absent").display()
                ),
            ),
            (
                "second",
                "laptop",
                &Credentials::TokenFile(fx.users_dir().join("second.password")),
                "is in the users folder".into(),
            ),
            ("Pasted-S3cret!", "laptop", &new, "not a user name".into()),
            ("second", "Pasted-S3cret!", &new, "not a user name".into()),
        ] {
            let e = fx.add_agent_with(name, user, credentials).unwrap_err();
            let m = format!("{e:#}");
            assert!(m.contains(&want), "{want}: {m}");
            assert!(m.ends_with("Nothing was changed."), "{m}");
            assert!(!m.contains("S3cret"), "{m}");
            // `assert!`: a failure must not print the files.
            assert!(files(&fx) == before, "{want}: a file changed");
        }
    }

    #[tokio::test]
    async fn a_failed_save_leaves_no_new_secret() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let before = files(&fx);
        let unwritable = fx.unwritable_clients_file();
        let path = token_file(&fx, "reader");
        for credentials in [Credentials::TokenFile(path.clone()), identity(&path)] {
            let users = UsersDir::open(&fx.users_dir()).unwrap();
            let e = agent_add(
                &users,
                &unwritable,
                "hades",
                "reader",
                "laptop",
                &credentials,
            )
            .unwrap_err();
            let m = format!("{e:#}");
            assert!(m.contains("cannot be written"), "{m}");
            assert!(std::fs::symlink_metadata(&path).is_err(), "{m}");
        }
        std::fs::remove_file(&unwritable).unwrap();
        assert!(files(&fx) == before, "something was left");
    }

    // ── agent remove ───────────────────────────────────────────────

    #[tokio::test]
    async fn agent_remove_removes_one_entry() {
        let fx = with_agent().await;
        fx.add_agent("second", "laptop").unwrap();
        leave_rotation_record(&fx, "reader");
        let user = agent_remove(&fx.admin().users, &fx.clients_file(), "reader").unwrap();
        assert_eq!(user, "laptop");
        assert_eq!(names(&fx), ["laptop", "second"]);
        assert_eq!(fx.admin().users.rotation_record("reader").unwrap(), None);
        assert_eq!(client_of(&fx, &token_file(&fx, "reader")), None);
        let second = client_of(&fx, &token_file(&fx, "second"));
        assert_eq!(second.as_deref(), Some("second"));
        assert!(fx.arango.calls().is_empty());
    }

    /// A second run would find no agent, so the first one must not ask for it.
    #[tokio::test]
    async fn an_agent_whose_removal_is_saved_and_not_synced_is_said_to_be_removed() {
        let fx = with_agent().await;
        let runs = sync_fails(&fx, true);
        let result = agent_remove(&fx.admin().users, &fx.clients_file(), "reader");
        sync_fails(&fx, false);
        if !runs {
            return;
        }
        let m = format!("{:#}", result.unwrap_err());
        assert_eq!(names(&fx), ["laptop"]);
        assert!(m.contains("agent 'reader' is removed"), "{m}");
        assert!(m.contains("Restart the daemon"), "{m}");
        assert!(m.contains("a power loss may undo it"), "{m}");
        assert!(!m.contains("again"), "{m}");
    }

    /// The entry is still there, so the second run finds it.
    #[tokio::test]
    async fn an_agent_removal_that_is_not_saved_is_run_again() {
        let fx = with_agent().await;
        let file = fx.clients_file();
        let etc = file.parent().unwrap();
        let mode = |mode| std::fs::set_permissions(etc, PermissionsExt::from_mode(mode)).unwrap();
        mode(0o500);
        let result = agent_remove(&fx.admin().users, &file, "reader");
        mode(0o700);
        if std::fs::metadata(etc).unwrap().uid() == 0 {
            return;
        }
        let m = format!("{:#}", result.unwrap_err());
        assert!(m.contains("same `hades user agent remove` again"), "{m}");
        agent_remove(&fx.admin().users, &file, "reader").unwrap();
    }

    #[tokio::test]
    async fn agent_remove_refuses_what_is_no_agent() {
        let fx = with_agent().await;
        fx.write_entry("desk", None, None);
        let before = files(&fx);
        for (name, want) in [
            ("laptop", "'laptop' is not an agent entry"),
            ("desk", "'desk' is not an agent entry"),
            ("nobody", "'nobody' is not an agent entry"),
            ("Pasted-S3cret!", "not a user name"),
        ] {
            let e = agent_remove(&fx.admin().users, &fx.clients_file(), name).unwrap_err();
            let m = format!("{e:#}");
            assert!(m.contains(want), "{m}");
            assert!(m.ends_with("Nothing was changed."), "{m}");
            assert!(!m.contains("S3cret"), "{m}");
        }
        assert!(files(&fx) == before);
    }

    // ── the commands that act on a user ────────────────────────────

    #[tokio::test]
    async fn an_agents_credentials_can_be_rotated() {
        let fx = with_agent().await;
        let laptop = doc(&fx).entry("laptop").unwrap().clone();
        let (old, next) = (token_file(&fx, "reader"), token_file(&fx, "reader-2"));
        let (rotated, result) = fx.rotate("reader", false, Some(&next)).await;
        result.unwrap();
        assert_eq!(rotated.token, Change::Yes);
        assert_eq!(client_of(&fx, &old), None);
        assert_eq!(client_of(&fx, &next).as_deref(), Some("reader"));

        let dir = fx.identity_dir("reader");
        let rotation = fx.rotate_identity("reader", false, &dir, day(26)).await;
        rotation.1.unwrap();
        let entry = doc(&fx).entry("reader").unwrap().clone();
        let (cert, hash) = identity_dir_hashes(&dir).unwrap().unwrap();
        assert_eq!(entry.cert_sha256, Some(cert.to_string()));
        assert_eq!(entry.token_sha256, hash);
        assert_eq!(entry.agent_of.as_deref(), Some("laptop"));
        // With a certificate, the token never changes alone, as for a user.
        let third = token_file(&fx, "reader-3");
        let m = fx.rotate("reader", false, Some(&third)).await;
        let m = format!("{:#}", m.1.unwrap_err());
        assert!(m.contains("give --identity-dir"), "{m}");
        assert_eq!(doc(&fx).entry("laptop"), Some(&laptop));
        assert!(fx.arango.calls().is_empty());
    }

    #[tokio::test]
    async fn an_agent_has_no_password_to_rotate() {
        let fx = with_agent().await;
        let next = token_file(&fx, "reader-2");
        let before = files(&fx);
        for token in [None, Some(next.as_path())] {
            let (rotated, result) = fx.rotate("reader", true, token).await;
            let m = format!("{:#}", result.unwrap_err());
            assert!(
                m.contains("'reader' is an agent of 'laptop', and this command acts on a user"),
                "{m}"
            );
            assert!(m.ends_with("Nothing was changed."), "{m}");
            assert_eq!((rotated.password, rotated.token), (Change::No, Change::No));
        }
        assert!(files(&fx) == before);
        assert!(fx.arango.calls().is_empty());
    }

    /// An agent's credentials are its own. The report and stderr say that they
    /// stay valid, which matters after a theft.
    #[tokio::test]
    async fn new_credentials_for_a_user_leave_its_agents_as_they_are_and_name_them() {
        let fx = with_agent().await;
        fx.add_agent("second", "laptop").unwrap();
        let agents = |fx: &Fx| {
            let doc = doc(fx);
            ["reader", "second"].map(|name| doc.entry(name).unwrap().clone())
        };
        let before = agents(&fx);
        let (old, next) = (token_file(&fx, "laptop"), token_file(&fx, "laptop-2"));
        let dir = fx.identity_dir("laptop");
        for (at, (rotated, result)) in [
            (&next, fx.rotate("laptop", false, Some(&next)).await),
            (
                &dir.join(TOKEN_FILE),
                fx.rotate_identity("laptop", true, &dir, day(26)).await,
            ),
        ] {
            let (success, report) = rotate_envelope("laptop", None, &rotated, &result);
            assert!(success, "{report}");
            assert_eq!(report["agents_unchanged"], json!(["reader", "second"]));
            let notices = rotate_notices("laptop", &rotated).join("\n");
            for want in [
                "The logins of the agents of 'laptop' are their own. They were not changed and \
                 stay valid: 'reader', 'second'.",
                "hades user rotate <agent>",
                "hades user agent remove <agent>",
            ] {
                assert!(notices.contains(want), "{want}: {notices}");
            }
            assert!(at.exists());
        }
        assert_eq!(client_of(&fx, &old), None);
        let user = client_of(&fx, &dir.join(TOKEN_FILE));
        assert_eq!(user.as_deref(), Some("laptop"));
        assert_eq!(agents(&fx), before);
        for agent in ["reader", "second"] {
            let taken_for = client_of(&fx, &token_file(&fx, agent));
            assert_eq!(taken_for.as_deref(), Some(agent));
        }

        // A run that is refused changed nothing, and names nobody.
        let (rotated, result) = fx.rotate("laptop", false, Some(&next)).await;
        let (success, report) = rotate_envelope("laptop", None, &rotated, &result);
        assert!(!success);
        assert_eq!(report["agents_unchanged"], json!([]));
        assert!(rotate_notices("laptop", &rotated).is_empty());
    }

    /// Its agents log in with it too, so the new one is theirs as well.
    #[tokio::test]
    async fn a_users_password_can_be_rotated_beside_its_agents() {
        let fx = with_agent().await;
        let (rotated, result) = fx.rotate("laptop", true, None).await;
        result.unwrap();
        assert_eq!(rotated.password, Change::Yes);
        assert_eq!(rotated.agents, ["reader"]);
        // Their token is not what this run is about, and the line on the
        // password names them.
        let (_, report) = rotate_envelope("laptop", None, &rotated, &Ok(()));
        assert_eq!(report["agents_unchanged"], json!([]));
        let clients = ClientSet::load(&fx.clients_file()).unwrap();
        let accounts = AccountSet::load(&clients, Some(&fx.users_dir()), true).unwrap();
        let login = &accounts.for_client("reader").unwrap().password;
        // `assert!`: a failure must not print the passwords.
        assert!(*login == fx.password("laptop"));
        assert!(fx.arango.password_of("laptop").as_ref() == Some(login));
    }

    #[tokio::test]
    async fn removing_a_user_removes_its_agents() {
        let fx = with_agent().await;
        fx.add("desk", "desk_kb").await.unwrap();
        fx.add_agent("second", "laptop").unwrap();
        fx.add_agent("other", "desk").unwrap();
        leave_rotation_record(&fx, "second");
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(fx.admin().users.rotation_record("second").unwrap(), None);
        assert_eq!(outcome.agents_removed, ["reader", "second"]);
        assert_eq!(outcome.clients_left, 2);
        assert_eq!(names(&fx), ["desk", "other"]);
        // The daemon starts on it, and takes neither token.
        for gone in ["laptop", "reader", "second"] {
            assert_eq!(client_of(&fx, &token_file(&fx, gone)), None, "{gone}");
        }
        let other = client_of(&fx, &token_file(&fx, "other"));
        assert_eq!(other.as_deref(), Some("other"));
    }

    /// The agents go in the save that takes the user out, so no stop leaves an
    /// agent without its user.
    #[tokio::test]
    async fn a_stopped_removal_takes_the_agents_on_the_second_run() {
        let clean = with_agent().await;
        clean.remove("laptop").await.unwrap();
        let calls = clean.arango.calls().len();
        assert!(calls > 1);
        for stop in 1..=calls {
            let fx = with_agent().await;
            fx.arango.fail_on(stop);
            fx.remove("laptop").await.unwrap_err();
            assert_eq!(names(&fx), ["laptop", "reader"], "stop {stop}");
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(outcome.agents_removed, ["reader"], "stop {stop}");
            assert!(names(&fx).is_empty(), "stop {stop}");
        }
    }

    /// As for an agent: a second run would find no user. What the lost report
    /// would have said is in the error.
    #[tokio::test]
    async fn a_user_whose_removal_is_saved_and_not_synced_is_said_to_be_removed() {
        let fx = with_agent().await;
        let runs = sync_fails(&fx, true);
        let result = fx.remove("laptop").await;
        sync_fails(&fx, false);
        if !runs {
            return;
        }
        let m = format!("{:#}", result.unwrap_err());
        assert!(names(&fx).is_empty());
        for want in [
            "user 'laptop' is removed",
            "Restart the daemon",
            "'reader'",
            "Database 'laptop_kb' stays",
            "a power loss may undo it",
        ] {
            assert!(m.contains(want), "{want}: {m}");
        }
        assert!(!m.contains("again"), "{m}");
    }

    #[tokio::test]
    async fn user_remove_and_user_add_refuse_the_name_of_an_agent() {
        let fx = with_agent().await;
        let before = files(&fx);
        let removal = format!("{:#}", fx.remove("reader").await.unwrap_err());
        assert!(
            removal.contains("'reader' is an agent of 'laptop', and this command acts on a user"),
            "{removal}"
        );
        assert!(
            removal.contains("hades user agent remove reader"),
            "{removal}"
        );
        let add = format!("{:#}", fx.add("reader", "reader_kb").await.unwrap_err());
        assert!(add.contains("'reader' is an agent of 'laptop'"), "{add}");
        for m in [removal, add] {
            assert!(m.ends_with("Nothing was changed."), "{m}");
        }
        assert!(files(&fx) == before);
        assert!(fx.arango.calls().is_empty());
    }

    #[tokio::test]
    async fn a_transfer_that_stops_names_the_agents_of_the_old_owner_in_one_of_two_runs() {
        const LEFT: &str = "hold no database now: 'reader', 'second'";
        let start = async || {
            let fx = with_agent().await;
            fx.add_agent("second", "laptop").unwrap();
            fx.add_without_database("desk").await.unwrap();
            fx.arango.clear();
            fx
        };
        let clean = start().await;
        clean.transfer("laptop_kb", "desk").await.unwrap();
        let mut after_the_save = 0;
        for lost in [false, true] {
            for stop in 1..=clean.arango.calls().len() {
                let fx = start().await;
                if lost {
                    fx.arango.lose_answer_on(stop);
                } else {
                    fx.arango.fail_on(stop);
                }
                let e = fx.transfer("laptop_kb", "desk").await.unwrap_err();
                let m = format!("{e:#}");
                let saved = doc(&fx).entry("desk").unwrap().default_db.is_some();
                after_the_save += usize::from(saved);
                // Before the save they still hold it by the clients file.
                assert_eq!(m.contains(LEFT), saved, "stop {stop}: {m}");
                let second = fx.transfer("laptop_kb", "desk").await.unwrap();
                let named = second.agents_without_database == ["reader", "second"];
                assert_eq!(named, !saved, "stop {stop}");
            }
        }
        assert!(after_the_save > 0, "no run stopped after the save");

        // A save that fails after its rename is one too.
        let fx = start().await;
        let runs = sync_fails(&fx, true);
        let result = fx.transfer("laptop_kb", "desk").await;
        sync_fails(&fx, false);
        if runs {
            let m = format!("{:#}", result.unwrap_err());
            assert!(m.contains(LEFT), "{m}");
        }
    }

    #[tokio::test]
    async fn a_transfer_leaves_agent_entries_with_their_user() {
        let fx = with_agent().await;
        fx.add_without_database("desk").await.unwrap();
        fx.add_agent("other", "desk").unwrap();
        let outcome = fx.transfer("laptop_kb", "desk").await.unwrap();
        assert_eq!(outcome.agents_without_database, ["reader"]);
        assert_eq!(outcome.agents_with_access, ["other"]);

        let set = ClientSet::load(&fx.clients_file()).unwrap();
        let of = |name: &str| set.clients().iter().find(|c| c.name == name).unwrap();
        assert_eq!(of("reader").agent_of.as_deref(), Some("laptop"));
        assert_eq!(of("reader").default_db, None);
        assert_eq!(of("other").default_db.as_deref(), Some("laptop_kb"));
        // It holds no database, and its login gets into none.
        let policy = policy_for(&ConnectionPolicy::agent_only(), of("reader"), None).unwrap();
        let none = hades_core::service::DatabaseScope::Own(None);
        assert_eq!(policy.database_scope, none);
        let grant = fx.arango.grant("laptop", "laptop_kb");
        assert_eq!(grant, crate::commands::user_arango::Grant::None);

        // An agent names a user, so the user cannot go without it.
        let mut doc = doc(&fx);
        doc.remove("laptop").unwrap();
        let m = format!("{:#}", doc.save(fx.admin().users.gid()).unwrap_err());
        assert!(m.contains("names no entry with an arango_user"), "{m}");
    }

    #[tokio::test]
    async fn a_database_does_not_go_to_an_agent() {
        let fx = with_agent().await;
        let before = files(&fx);
        for result in [
            fx.transfer("laptop_kb", "reader").await,
            fx.transfer_new("laptop_kb", "reader").await,
        ] {
            let m = format!("{:#}", result.unwrap_err());
            assert!(
                m.contains("'reader' is an agent of 'laptop', and this command acts on a user"),
                "{m}"
            );
        }
        assert!(files(&fx) == before);
        assert!(fx.arango.calls().is_empty());
    }

    // ── list ───────────────────────────────────────────────────────

    #[tokio::test]
    async fn list_shows_a_users_agents() {
        let fx = with_agent().await;
        let dir = fx.identity_dir("second");
        fx.add_agent_with("second", "laptop", &identity(&dir))
            .unwrap();
        let cert = doc(&fx).entry("second").unwrap().cert_sha256.clone();
        let (data, ok) = fx.list().await.unwrap();
        assert!(ok, "{data}");
        assert_eq!(data["users"].as_array().unwrap().len(), 1);
        assert_eq!(data["users"][0]["agents"], json!(["reader", "second"]));
        assert_eq!(
            data["agents"],
            json!([
                {"name": "reader", "agent_of": "laptop", "cert_sha256": null,
                 "cert_not_after": null, "cert_days_left": null, "differs": []},
                {"name": "second", "agent_of": "laptop", "cert_sha256": cert,
                 "cert_not_after": "2029-03-28", "cert_days_left": 825, "differs": []},
            ])
        );
        assert_eq!(data["other_clients"], json!([]));
        assert_eq!(data["problems"], json!([]));
        assert_eq!(list_notices(&data), Vec::<String>::new());

        // Past its date it is a fault of the agent and not of its user.
        let late = NaiveDate::from_ymd_opt(2029, 3, 29).unwrap();
        let (data, ok) = fx.list_on(late).await.unwrap();
        assert!(!ok);
        let line = "certificate past its stated end date 2029-03-28";
        assert_eq!(data["users"][0]["differs"], json!([]));
        assert_eq!(data["agents"][0]["differs"], json!([]));
        assert_eq!(data["agents"][1]["differs"], json!([line]));
        assert_eq!(
            list_notices(&data),
            [format!("Agent 'second' of 'laptop': {line}")]
        );
    }

    // ── the commands as they are typed ─────────────────────────────

    /// The root password file of these arguments is missing, so a run that asks
    /// for a login fails.
    #[tokio::test]
    async fn neither_command_asks_for_a_root_password() {
        let fx = with_agent().await;
        let common = || crate::commands::user::testing::common_of(&fx);
        let config = hades_core::config::HadesConfig::default();
        let add = |name: &str, token: Option<PathBuf>, dir: Option<PathBuf>| {
            UserCmd::Agent(AgentCmd::Add(AgentAddArgs {
                name: name.into(),
                of: "laptop".into(),
                token_file: token,
                identity_dir: dir,
                common: common(),
            }))
        };
        let run = async |command| crate::commands::user::run(&config, command, None, "json").await;
        run(add("second", Some(token_file(&fx, "second")), None))
            .await
            .unwrap();
        // As for a user, a folder needs the endpoint's certificate.
        let m = run(add("third", None, Some(fx.identity_dir("third")))).await;
        let m = format!("{:#}", m.unwrap_err());
        assert!(m.contains("--endpoint-cert"), "{m}");
        assert_eq!(names(&fx), ["laptop", "reader", "second"]);
        let remove = AgentRemoveArgs {
            name: "reader".into(),
            common: common(),
        };
        run(UserCmd::Agent(AgentCmd::Remove(remove))).await.unwrap();
        assert_eq!(names(&fx), ["laptop", "second"]);
    }

    #[tokio::test]
    async fn the_reports_of_both_commands_hold_no_secret() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let file = fx.clients_file();
        let result = fx.add_agent("reader", "laptop");
        let (success, report) = agent_add_envelope("reader", "laptop", &file, &result);
        assert!(success);
        assert_eq!(
            report,
            json!({
                "name": "reader",
                "agent_of": "laptop",
                "clients_file": file.display().to_string(),
                "token_file": token_file(&fx, "reader").display().to_string(),
                "identity_dir": null,
                "cert_sha256": null,
                "cert_not_after": null,
                "restart_required": true,
            })
        );
        let token = std::fs::read_to_string(token_file(&fx, "reader")).unwrap();
        assert!(!format!("{report} {result:?}").contains(token.trim_end()));

        let again = fx.add_agent("reader", "laptop");
        let (success, report) = agent_add_envelope("reader", "laptop", &file, &again);
        assert!(!success);
        assert!(report["error"].as_str().unwrap().contains("already in"));
        assert_eq!(report["restart_required"], Value::Null);

        let removed = agent_remove(&fx.admin().users, &file, "reader");
        let (success, report) = agent_remove_envelope("reader", &removed);
        assert!(success);
        assert_eq!(
            report,
            json!({"name": "reader", "agent_of": "laptop", "restart_required": true})
        );
        let removed = agent_remove(&fx.admin().users, &file, "reader");
        assert!(!agent_remove_envelope("reader", &removed).0);
    }
}

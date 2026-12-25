//! The ArangoDB login of each MCP client that has an account (g7).
//!
//! The clients file names the account; the password never sits in it. Each
//! password has its own file, `<users dir>/<account>.password`, which the
//! operator makes root-owned with mode 0640. Its content is the password, less
//! one trailing newline.
//!
//! A user has two accounts: its own `arango_user`, and the `agent_account` that
//! every agent of it logs in as (g8). An agent never gets the first one, nor
//! the shared login: without a login of its own it stops startup.
//!
//! Every file is read once at startup and every rule is checked then, so a bad
//! one stops the daemon before the listener opens (s34). No message here
//! carries anything read from a password file: it would reach the daemon's log.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use hades_core::config::{Password, open_password_file};

use super::mcp_clients::{Client, ClientSet, Login};

/// One client's ArangoDB login.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Account {
    pub user: String,
    pub password: Password,
}

/// The login of every client that has an account, keyed by client name.
#[derive(Debug, Clone, Default)]
pub struct AccountSet {
    accounts: HashMap<String, Arc<Account>>,
}

impl AccountSet {
    /// Read the password of every user's own account and of its agents'
    /// account. Fails closed on the first one that cannot be used, naming the
    /// user's entry. With `require_accounts`, a client without an account fails
    /// too. The agents of one user get one login, the same `Arc`, and an agent
    /// for which there is none is an error, whatever its user logs in as (g8).
    /// A relative `users_dir` fails before any password file is read.
    pub fn load(
        clients: &ClientSet,
        users_dir: Option<&Path>,
        require_accounts: bool,
    ) -> Result<Self> {
        // A relative folder resolves from the process working directory, so the
        // same setting would name different password files from different
        // directories (s34). The socket settings refuse one for that reason.
        if let Some(dir) = users_dir {
            anyhow::ensure!(
                dir.is_absolute(),
                "--mcp-users-dir (HADES_MCP_USERS_DIR) must name an absolute path; got '{}'",
                dir.display()
            );
        }
        let mut accounts = HashMap::new();
        // The agents' logins, by account name and apart from the users' own, so
        // that no lookup for an agent can find a user's (g8).
        let mut agent_logins: HashMap<&str, Arc<Account>> = HashMap::new();
        // The agents wait until every user is read, because one may come first
        // in the file.
        let mut agents: Vec<(&Client, &str)> = Vec::new();
        for client in clients.clients() {
            let name = &client.name;
            let user = match client.login() {
                Login::Shared => {
                    anyhow::ensure!(
                        !require_accounts,
                        "MCP client '{name}' has neither an arango_user nor an agent_of, and \
                         --mcp-require-accounts requires one of them on every entry"
                    );
                    continue;
                }
                Login::Missing => return Err(no_login_of_its_own(client)),
                Login::Account(account) if client.agent_of.is_some() => {
                    agents.push((client, account));
                    continue;
                }
                Login::Account(user) => user,
            };
            let dir = users_dir.with_context(|| {
                format!(
                    "MCP client '{name}' has an arango_user, but no folder of password files \
                     is set: give --mcp-users-dir or HADES_MCP_USERS_DIR"
                )
            })?;
            let read = |owner: &str, account: &str| -> Result<Arc<Account>> {
                let path = dir.join(format!("{account}.password"));
                Ok(Arc::new(Account {
                    user: account.to_string(),
                    password: read_secret_file(owner, &path, 0o007)?,
                }))
            };
            accounts.insert(name.clone(), read(&format!("MCP client '{name}'"), user)?);
            // Read also while the user has no agent, so that a bad file shows
            // now and not at the start that follows the first agent (g8).
            if let Some(account) = &client.agent_account {
                let owner = format!("MCP client '{name}', agent account");
                agent_logins.insert(account, read(&owner, account)?);
            }
        }
        for (client, account) in agents {
            let login = agent_logins
                .get(account)
                .with_context(|| no_login_loaded(client, account))?;
            accounts.insert(client.name.clone(), login.clone());
        }
        Ok(Self { accounts })
    }

    /// The login of `client`, or `None` when it has no account.
    pub fn for_client(&self, client: &str) -> Option<Arc<Account>> {
        self.accounts.get(client).cloned()
    }

    /// How many accounts the clients log in to. The agents of one user share
    /// one, and an agent account that no agent uses yet is not counted (g8).
    pub fn len(&self) -> usize {
        let users: HashSet<&str> = self.accounts.values().map(|a| a.user.as_str()).collect();
        users.len()
    }

    /// Test-only: (client name, account, password).
    #[cfg(test)]
    pub(crate) fn from_entries(entries: &[(&str, &str, &str)]) -> Self {
        let accounts = entries
            .iter()
            .map(|(client, user, password)| {
                let account = Account {
                    user: user.to_string(),
                    password: Password::new(*password),
                };
                (client.to_string(), Arc::new(account))
            })
            .collect();
        Self { accounts }
    }
}

/// Why startup stops on a client whose login is [`Login::Missing`] (g8).
pub(super) fn no_login_of_its_own(client: &Client) -> anyhow::Error {
    anyhow::anyhow!(
        "MCP client '{}' is an agent and has no login of its own: its user's entry names no \
         agent_account",
        client.name
    )
}

/// Why startup stops on a client whose `account` has no login in the set (g8).
pub(super) fn no_login_loaded(client: &Client, account: &str) -> String {
    format!(
        "MCP client '{}' has no login loaded for account '{account}'",
        client.name
    )
}

/// The password in `path`, which belongs to `owner`: a client here, or the
/// ArangoDB root user in `hades user` (s35). A file with any permission in
/// `forbidden_mode` is refused: `0o007` lets the group read it, `0o077` does not.
pub(crate) fn read_secret_file(owner: &str, path: &Path, forbidden_mode: u32) -> Result<Password> {
    let at = || format!("{owner}: password file {}", path.display());
    let file = match open_password_file(path) {
        Ok(Some(file)) => file,
        Ok(None) => anyhow::bail!("{} is not a regular file", at()),
        Err(e) if e.kind() == ErrorKind::NotFound => anyhow::bail!("{} is missing", at()),
        Err(e) => return Err(e).with_context(|| format!("{} cannot be read", at())),
    };
    password_from(owner, path, forbidden_mode, file)
}

/// The password in `file`, which was opened from `path`. Every check and the
/// read go through the handle, and `path` is only named in messages: a file
/// put under that name after the open is never looked at (s34).
fn password_from(
    owner: &str,
    path: &Path,
    forbidden_mode: u32,
    mut file: File,
) -> Result<Password> {
    let at = || format!("{owner}: password file {}", path.display());
    let meta = file
        .metadata()
        .with_context(|| format!("{} cannot be read", at()))?;
    anyhow::ensure!(meta.is_file(), "{} is not a regular file", at());
    let rule = if forbidden_mode & 0o070 == 0 {
        "is readable by others: remove every permission for others (mode 0640)"
    } else {
        "is readable by group or others: remove every permission for both (mode 0600)"
    };
    anyhow::ensure!(
        meta.permissions().mode() & forbidden_mode == 0,
        "{} {rule}",
        at()
    );
    let mut password = String::new();
    file.read_to_string(&mut password)
        .with_context(|| format!("{} cannot be read", at()))?;
    // One line ending, the one an editor or `echo` adds. Anything else is part
    // of the password.
    if password.ends_with('\n') {
        password.pop();
        if password.ends_with('\r') {
            password.pop();
        }
    }
    anyhow::ensure!(!password.is_empty(), "{} is empty", at());
    Ok(Password::new(password))
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::commands::mcp_clients::ClientTier;

    fn users_dir(files: &[(&str, &str, u32)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (account, content, mode) in files {
            let path = dir.path().join(format!("{account}.password"));
            std::fs::write(&path, content).unwrap();
            // Set explicitly: the mode a write leaves depends on the umask.
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(*mode)).unwrap();
        }
        dir
    }

    fn one_account(name: &str) -> ClientSet {
        ClientSet::from_entries(vec![(name.into(), ClientTier::Read, "t".into())])
            .with_account(name, name)
    }

    fn load_err(clients: &ClientSet, users_dir: Option<&Path>, require: bool) -> String {
        format!(
            "{:#}",
            AccountSet::load(clients, users_dir, require).unwrap_err()
        )
    }

    #[test]
    fn a_password_file_is_read_without_its_last_newline() {
        // Review Focus 1.
        let dir = users_dir(&[("alpha", " two words \n", 0o640)]);
        let set = AccountSet::load(&one_account("alpha"), Some(dir.path()), false).unwrap();
        let account = set.for_client("alpha").unwrap();
        assert_eq!(account.user, "alpha");
        assert_eq!(account.password.expose(), " two words ");
    }

    #[test]
    fn only_one_line_ending_is_removed() {
        for (content, want) in [
            ("pw\r\n", "pw"),
            ("pw\n\n", "pw\n"),
            ("pw\r\n\r\n", "pw\r\n"),
            ("pw\r", "pw\r"),
            ("pw\t", "pw\t"),
            ("pw", "pw"),
        ] {
            let dir = users_dir(&[("alpha", content, 0o640)]);
            let set = AccountSet::load(&one_account("alpha"), Some(dir.path()), false).unwrap();
            let account = set.for_client("alpha").unwrap();
            assert_eq!(account.password.expose(), want, "{content:?}");
        }
    }

    #[test]
    fn a_refusal_never_carries_the_password() {
        let dir = users_dir(&[("alpha", "s3cret-value\n", 0o644)]);
        let m = format!(
            "{:#}",
            AccountSet::load(&one_account("alpha"), Some(dir.path()), false).unwrap_err()
        );
        assert!(
            m.contains("'alpha'") && m.contains("readable by others"),
            "{m}"
        );
        assert!(m.contains("alpha.password"), "{m}");
        assert!(!m.contains("s3cret-value"), "{m}");
    }

    #[test]
    fn any_permission_for_others_stops_the_load() {
        for mode in [0o641, 0o642, 0o644] {
            let dir = users_dir(&[("alpha", "s3cret-value\n", mode)]);
            let m = load_err(&one_account("alpha"), Some(dir.path()), false);
            assert!(m.contains("readable by others"), "{mode:o}: {m}");
        }
    }

    #[test]
    fn no_users_folder_stops_the_load() {
        let m = load_err(&one_account("alpha"), None, false);
        assert!(
            m.contains("'alpha'") && m.contains("--mcp-users-dir"),
            "{m}"
        );
        assert!(m.contains("HADES_MCP_USERS_DIR"), "{m}");
    }

    #[test]
    fn a_relative_users_folder_stops_the_load() {
        let plain = ClientSet::from_entries(vec![("beta".into(), ClientTier::Read, "t".into())]);
        // Refused as a setting, so also where no client needs the folder yet.
        for clients in [one_account("alpha"), plain] {
            for dir in ["users", "./users", "../users", ""] {
                let m = load_err(&clients, Some(Path::new(dir)), false);
                assert!(m.contains("must name an absolute path"), "{dir:?}: {m}");
                assert!(
                    m.contains("--mcp-users-dir") && m.contains("HADES_MCP_USERS_DIR"),
                    "{m}"
                );
            }
        }
    }

    #[test]
    fn a_missing_password_file_stops_the_load() {
        let dir = users_dir(&[]);
        let m = load_err(&one_account("alpha"), Some(dir.path()), false);
        assert!(m.contains("'alpha'") && m.contains("is missing"), "{m}");
        assert!(m.contains("alpha.password"), "{m}");
    }

    #[test]
    fn a_symlinked_password_file_stops_the_load() {
        // The target alone would pass, so only the link is at fault.
        let dir = users_dir(&[("target", "s3cret-value\n", 0o640)]);
        std::os::unix::fs::symlink(
            dir.path().join("target.password"),
            dir.path().join("alpha.password"),
        )
        .unwrap();
        let m = load_err(&one_account("alpha"), Some(dir.path()), false);
        assert!(
            m.contains("'alpha'") && m.contains("not a regular file"),
            "{m}"
        );
        assert!(m.contains("alpha.password"), "{m}");
    }

    /// The file that was opened is the one that is checked and read, whatever
    /// takes its name afterwards (s34).
    #[test]
    fn a_file_swapped_in_after_the_open_is_never_read() {
        let dir = users_dir(&[
            ("alpha", "s3cret-value\n", 0o640),
            ("other", "swapped-in\n", 0o644),
        ]);
        let path = dir.path().join("alpha.password");
        let other = dir.path().join("other.password");
        let file = File::open(&path).unwrap();
        std::fs::rename(&other, &path).unwrap();
        let password = password_from("MCP client 'alpha'", &path, 0o007, file).unwrap();
        assert_eq!(password.expose(), "s3cret-value");
        // The other way round: a good file under the name does not vouch for
        // an open one that others can read.
        let file = File::open(&path).unwrap();
        std::fs::write(&other, "s3cret-value\n").unwrap();
        std::fs::set_permissions(&other, std::fs::Permissions::from_mode(0o640)).unwrap();
        std::fs::rename(&other, &path).unwrap();
        let m = format!(
            "{:#}",
            password_from("MCP client 'alpha'", &path, 0o007, file).unwrap_err()
        );
        assert!(m.contains("readable by others"), "{m}");
        assert!(!m.contains("swapped-in"), "{m}");
    }

    /// Opening a FIFO for reading waits for a writer unless told not to, and a
    /// wait here would hang the daemon's startup. On a thread, so a version
    /// that waits fails this test instead of stopping the run.
    #[test]
    fn a_fifo_is_refused_without_waiting_for_a_writer() {
        let dir = users_dir(&[]);
        let path = dir.path().join("alpha.password");
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated string for the whole call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o640) }, 0);
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(format!(
                "{:#}",
                read_secret_file("MCP client 'alpha'", &path, 0o007).unwrap_err()
            ));
        });
        let m = receive
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("read_secret_file waited on a FIFO");
        assert!(m.contains("is not a regular file"), "{m}");
    }

    #[test]
    fn a_socket_or_a_folder_at_the_path_stops_the_load() {
        let dir = users_dir(&[]);
        let path = dir.path().join("alpha.password");
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let m = load_err(&one_account("alpha"), Some(dir.path()), false);
        assert!(m.contains("is not a regular file"), "{m}");
        drop(listener);
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let m = load_err(&one_account("alpha"), Some(dir.path()), false);
        assert!(m.contains("is not a regular file"), "{m}");
    }

    #[test]
    fn an_empty_password_stops_the_load() {
        for content in ["", "\n", "\r\n"] {
            let dir = users_dir(&[("alpha", content, 0o640)]);
            let m = load_err(&one_account("alpha"), Some(dir.path()), false);
            assert!(
                m.contains("'alpha'") && m.contains("is empty"),
                "{content:?}: {m}"
            );
            assert!(m.contains("alpha.password"), "{m}");
        }
    }

    #[test]
    fn require_accounts_refuses_an_entry_without_one() {
        let clients = ClientSet::from_entries(vec![("beta".into(), ClientTier::Read, "t".into())]);
        let m = load_err(&clients, None, true);
        assert!(
            m.contains("'beta'") && m.contains("--mcp-require-accounts"),
            "{m}"
        );
    }

    #[test]
    fn no_accounts_needs_no_users_folder() {
        let clients = ClientSet::from_entries(vec![("beta".into(), ClientTier::Read, "t".into())]);
        let absent = Path::new("/nonexistent/hades/users");
        let set = AccountSet::load(&clients, Some(absent), false).unwrap();
        assert_eq!(set.len(), 0);
        assert!(set.for_client("beta").is_none());
    }

    // --- the account of a user's agents (g8) -------------------------------

    /// The user `laptop` and `agents` of it, in the file order of `names`.
    fn laptop_and(names: &[&str], agents: &[&str]) -> ClientSet {
        let entries = names
            .iter()
            .map(|name| (name.to_string(), ClientTier::Read, format!("tok-{name}")))
            .collect();
        let set = ClientSet::from_entries(entries).with_account("laptop", "laptop");
        agents
            .iter()
            .fold(set, |set, agent| set.with_agent(agent, "laptop"))
    }

    #[test]
    fn an_agent_never_gets_its_users_login() {
        let clients = ClientSet::from_entries(vec![
            ("laptop".into(), ClientTier::Read, "t".into()),
            ("reader".into(), ClientTier::Read, "u".into()),
        ])
        .with_account("laptop", "laptop")
        .with_agent("reader", "laptop");
        let dir = users_dir(&[
            ("laptop", "pw-person\n", 0o640),
            ("laptop_agent", "pw-agent\n", 0o640),
        ]);
        let set = AccountSet::load(&clients, Some(dir.path()), true).unwrap();
        assert_eq!(set.for_client("laptop").unwrap().user, "laptop");
        let agent = set.for_client("reader").unwrap();
        assert_eq!(
            (agent.user.as_str(), agent.password.expose()),
            ("laptop_agent", "pw-agent")
        );

        // Without the agent's file the user's own is right there, and is not used.
        std::fs::remove_file(dir.path().join("laptop_agent.password")).unwrap();
        let m = load_err(&clients, Some(dir.path()), true);
        assert!(
            m.contains("'laptop', agent account") && m.contains("laptop_agent.password is missing"),
            "{m}"
        );
    }

    /// In any file order. A file that carries an agent's own name is never
    /// opened: this one would stop the load if it were.
    #[test]
    fn the_agents_of_a_user_share_one_login() {
        let dir = users_dir(&[
            ("laptop", "pw-person\n", 0o640),
            ("laptop_agent", "pw-agent\n", 0o640),
            ("reader", "not-to-be-read\n", 0o644),
        ]);
        for names in [["laptop", "reader", "scout"], ["scout", "laptop", "reader"]] {
            let clients = laptop_and(&names, &["reader", "scout"]);
            let set = AccountSet::load(&clients, Some(dir.path()), true).unwrap();
            let login = |name: &str| set.for_client(name).unwrap();
            assert!(Arc::ptr_eq(&login("reader"), &login("scout")));
            assert_eq!(login("reader").user, "laptop_agent");
            assert_eq!(login("laptop").user, "laptop");
            // Two logins for three clients.
            assert_eq!(set.len(), 2);
        }
    }

    /// No clients file gives such an agent. `load` does not lean on that, and
    /// it stops with or without `--mcp-require-accounts`.
    #[test]
    fn an_agent_entry_without_an_account_stops_the_load() {
        let dir = users_dir(&[
            ("laptop", "pw-person\n", 0o640),
            ("laptop_agent", "pw-agent\n", 0o640),
        ]);
        let clients = laptop_and(&["laptop", "reader"], &["reader"]);
        for require in [true, false] {
            let m = load_err(
                &clients.clone().without_agent_account("reader"),
                Some(dir.path()),
                require,
            );
            assert_eq!(
                m,
                "MCP client 'reader' is an agent and has no login of its own: its user's entry \
                 names no agent_account"
            );
            // An account that no user's entry gives to its agents.
            let m = load_err(
                &clients.clone().without_agent_account("laptop"),
                Some(dir.path()),
                require,
            );
            assert_eq!(
                m,
                "MCP client 'reader' has no login loaded for account 'laptop_agent'"
            );
        }
    }

    #[test]
    fn an_unsafe_agent_password_file_stops_startup() {
        let clients = laptop_and(&["laptop", "reader"], &["reader"]);
        let refused = |dir: &tempfile::TempDir, want: &str| {
            let m = load_err(&clients, Some(dir.path()), true);
            assert!(
                m.contains("MCP client 'laptop', agent account")
                    && m.contains("laptop_agent.password")
                    && m.contains(want),
                "{want}: {m}"
            );
            assert!(
                !m.contains("s3cret-value") && !m.contains("pw-person"),
                "{m}"
            );
        };
        let person = ("laptop", "pw-person\n", 0o640);
        refused(
            &users_dir(&[person, ("laptop_agent", "s3cret-value\n", 0o644)]),
            "readable by others",
        );
        refused(
            &users_dir(&[person, ("laptop_agent", "\n", 0o640)]),
            "is empty",
        );
        // The target alone would pass, so only the link is at fault.
        let linked = users_dir(&[person, ("target", "s3cret-value\n", 0o640)]);
        std::os::unix::fs::symlink(
            linked.path().join("target.password"),
            linked.path().join("laptop_agent.password"),
        )
        .unwrap();
        refused(&linked, "is not a regular file");
    }

    #[test]
    fn the_agent_password_is_read_with_no_agent_entry() {
        // `reader` gives the user its agent account and is then no client.
        let clients = laptop_and(&["laptop"], &["reader"]);
        assert_eq!(clients.clients().len(), 1);
        let dir = users_dir(&[("laptop", "pw-person\n", 0o640)]);
        let m = load_err(&clients, Some(dir.path()), false);
        assert!(
            m.contains("'laptop', agent account") && m.contains("laptop_agent.password is missing"),
            "{m}"
        );
    }

    #[test]
    fn a_set_built_for_a_test_answers_by_client_name() {
        let set = AccountSet::from_entries(&[("laptop", "alpha", "s3cret-value")]);
        let account = set.for_client("laptop").unwrap();
        assert_eq!(account.user, "alpha");
        assert_eq!(account.password.expose(), "s3cret-value");
        assert_eq!(set.len(), 1);
        assert!(!format!("{set:?}").contains("s3cret-value"));
    }
}

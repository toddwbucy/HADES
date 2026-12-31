//! The MCP endpoint's clients: one credential per client (s11).
//!
//! The clients file names each client, its tier and the SHA-256 of its bearer
//! token, never the token itself, so a copy of the file grants nothing:
//!
//! ```yaml
//! clients:
//!   - name: laptop
//!     tier: provision   # or: read
//!     token_sha256: <64 lowercase hex: sha256 of the exact token string>
//!     # default_db: research_kg   # optional (s30): used when a call names no database
//!     # arango_user: laptop       # optional (g7): the ArangoDB account its calls run as
//!     # cert_sha256: <64 lowercase hex>   # optional (g9): sha256 of its whole certificate, DER form
//!     # cert_not_after: 2029-03-28        # optional (g9): startup warns when this date is near
//!   - name: reader
//!     tier: read
//!     token_sha256: <64 lowercase hex>
//!     # agent_of: laptop          # optional (g8): the user's entry this is an agent of
//! ```
//!
//! The file is read once at startup and every rule here is checked then, so a
//! bad entry stops the daemon before the listener opens rather than refusing
//! one client later. A change takes effect on restart; revoking a client is
//! deleting its entry, and for a user the entries of its agents too, or the
//! daemon does not start (g8).

use std::collections::{HashMap, HashSet};
use std::fs::Metadata;
use std::io::ErrorKind;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hades_core::service::{ConnectionPolicy, DatabaseScope, WorkspaceGrant};
use hades_core::workspace::CallerRole;
use sha2::{Digest, Sha256};

use super::mcp_client_certs::CertFingerprint;
use super::mcp_user_files::UserFilesRoot;
use super::user_store::{check_writers, effective_uid, folder_of, write_atomic_checked};

/// What a client may do. Neither reaches `Admin`: a network transport keeps
/// the agent ceiling (CLAUDE.md), so the most a credential grants is the
/// endpoint's own provisioning limits.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum ClientTier {
    /// The agent tier: read, search and fetch, no provisioning.
    Read,
    /// The agent tier plus the endpoint's provisioning limits.
    Provision,
}

/// One client the endpoint accepts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Client {
    pub name: String,
    pub tier: ClientTier,
    /// The database a call from this client runs against when it names none
    /// (s30). Readable by this client only; `None` falls back to the
    /// endpoint's own database.
    pub default_db: Option<String>,
    /// The ArangoDB account this client's calls run as (g7). A client with one
    /// is held to its own database, `default_db`; `None` there means it holds
    /// no database yet.
    pub arango_user: Option<String>,
    /// The entry of the user this client is an agent of (g8). The loader gives
    /// an agent its user's `default_db`.
    pub agent_of: Option<String>,
    /// The certificate this client's entry lists (g9).
    pub cert: Option<CertFingerprint>,
    /// The end date the operator states for `cert` (g9). It only drives the
    /// startup warning; the certificate works past it.
    pub cert_not_after: Option<chrono::NaiveDate>,
}

impl Client {
    /// The entry of the user this client acts for: its own name with an
    /// `arango_user`, the `agent_of` name for an agent, `None` otherwise (g8).
    pub fn user(&self) -> Option<&str> {
        self.agent_of
            .as_deref()
            .or_else(|| self.arango_user.as_ref().map(|_| self.name.as_str()))
    }
}

/// One entry of the clients file, as it is written there. [`ClientsDoc`] writes
/// it back, so a key that was not set stays out of the file (s35).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FileEntry {
    pub name: String,
    pub tier: ClientTier,
    pub token_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_db: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arango_user: Option<String>,
    /// Never blank as absent: that entry would be an ordinary client on the
    /// shared login (g8).
    #[serde(
        default,
        deserialize_with = "present_text",
        skip_serializing_if = "Option::is_none"
    )]
    pub agent_of: Option<String>,
    #[serde(
        default,
        deserialize_with = "present_text",
        skip_serializing_if = "Option::is_none"
    )]
    pub cert_sha256: Option<String>,
    #[serde(
        default,
        deserialize_with = "present_text",
        skip_serializing_if = "Option::is_none"
    )]
    pub cert_not_after: Option<String>,
}

/// The keys of a [`FileEntry`], for the message about an unknown one (s35).
const KEYS: [&str; 8] = [
    "name",
    "tier",
    "token_sha256",
    "default_db",
    "arango_user",
    "agent_of",
    "cert_sha256",
    "cert_not_after",
];

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientsFile {
    clients: Vec<serde_yaml::Value>,
}

/// The clients the endpoint accepts, each with the hash of its token.
#[derive(Debug, Clone)]
pub struct ClientSet {
    clients: Vec<Client>,
    hashes: Vec<[u8; 32]>,
}

const UNAUTHENTICATED: &str = "the MCP endpoint never serves unauthenticated";

impl ClientSet {
    /// Load and check the clients file. Fails closed on a missing, unreadable
    /// or empty file, and on any entry that breaks a rule, naming that entry's
    /// client.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| {
            format!(
                "failed to read MCP clients file {}: {UNAUTHENTICATED}",
                path.display()
            )
        })?;
        let file = parse_file(&raw, path)?;
        anyhow::ensure!(
            !file.clients.is_empty(),
            "MCP clients file {} names no client: {UNAUTHENTICATED}",
            path.display()
        );
        let mut clients = Vec::new();
        let mut hashes = Vec::new();
        let mut names = HashSet::new();
        let mut seen = HashSet::new();
        let mut accounts = HashSet::new();
        let mut certs = HashMap::new();
        for (at, value) in file.clients.into_iter().enumerate() {
            // Parse each entry alone so an error names the client it is about.
            // By its position when the name is not one: it may be a token
            // pasted in the wrong place (s35).
            let label = match value.get("name").and_then(|n| n.as_str()) {
                Some(name) if valid_name(name) => format!("'{name}'"),
                _ => format!("entry {}", at + 1),
            };
            // The parser's error is dropped, because it quotes what it found.
            let entry: FileEntry = serde_yaml::from_value(value.clone()).map_err(|_| {
                let why = why_not_an_entry(&value);
                anyhow::anyhow!("MCP client {label} in {}: {why}", path.display())
            })?;
            anyhow::ensure!(
                valid_name(&entry.name),
                "MCP client {label} in {}: a name is 1 to 32 characters of a-z, 0-9, '-' and '_', \
                 starting with a letter or digit",
                path.display()
            );
            anyhow::ensure!(
                names.insert(entry.name.clone()),
                "MCP client '{}' in {}: that name is already used by another entry",
                entry.name,
                path.display()
            );
            let hash = parse_hash(&entry.token_sha256).ok_or_else(|| {
                anyhow::anyhow!(
                    "MCP client '{}' in {}: token_sha256 must be 64 lowercase hex characters, \
                     the SHA-256 of the exact token",
                    entry.name,
                    path.display()
                )
            })?;
            anyhow::ensure!(
                seen.insert(hash),
                "MCP client '{}' in {}: its token_sha256 is already used by another entry, \
                 so the two could not be told apart",
                entry.name,
                path.display()
            );
            // An agent has nothing of its own but a name, a token and, if its
            // entry lists one, a certificate (g8, g9). Checked before the
            // fields of a user, whose errors repeat a value that this entry
            // should not have.
            if let Some(user) = &entry.agent_of {
                let at = || format!("MCP client '{}' in {}", entry.name, path.display());
                anyhow::ensure!(
                    entry.arango_user.is_none(),
                    "{}: agent_of and arango_user cannot both be set: an entry is a user or an \
                     agent of one",
                    at()
                );
                anyhow::ensure!(
                    entry.default_db.is_none(),
                    "{}: an agent entry has no default_db: its calls run in its user's database",
                    at()
                );
                anyhow::ensure!(
                    entry.tier == ClientTier::Read,
                    "{}: an agent entry has tier read: provisioning is held for its user",
                    at()
                );
                // Not echoed, as for `arango_user` below.
                anyhow::ensure!(
                    valid_name(user),
                    "{}: agent_of is not a client name: 1 to 32 characters of a-z, 0-9, '-' and \
                     '_', starting with a letter or digit",
                    at()
                );
            }
            let (cert, cert_not_after) = check_certificate(&entry, path, &mut certs)?;
            // The same name rule a call's `db` argument meets, checked here so a
            // bad entry stops startup naming its client rather than failing
            // every call that client makes (s30). Existence is not checked,
            // as for HADES_DATABASE: a missing one shows as orient's resolved
            // name with zero counts, and reads get ArangoDB's 1228.
            if let Some(db) = &entry.default_db {
                anyhow::ensure!(
                    super::mcp_server::is_valid_db_name(db),
                    "MCP client '{}' in {}: default_db is not a database name: \
                     expected [A-Za-z0-9_-], 1 to 64 characters",
                    entry.name,
                    path.display()
                );
            }
            if let Some(account) = &entry.arango_user {
                // The operator gives the account `rw` on this database, and on
                // `_system` that grant reaches every database without an
                // explicit one (s34).
                // The name is not echoed, here and below: a pasted token can be a
                // well-formed one (s35, ruling 41).
                let system = |db: &String| db.starts_with('_');
                anyhow::ensure!(
                    !entry.default_db.as_ref().is_some_and(system),
                    "MCP client '{}' in {}: its default_db starts with '_'. That cannot be the \
                     database of a client with an arango_user, because such names are ArangoDB's \
                     system databases",
                    entry.name,
                    path.display()
                );
                // The value is not echoed (s34): a password or token pasted
                // into the wrong field would reach the daemon's log.
                anyhow::ensure!(
                    valid_name(account),
                    "MCP client '{}' in {}: arango_user is not an account name: \
                     1 to 32 characters of a-z, 0-9, '-' and '_', starting with a letter or digit",
                    entry.name,
                    path.display()
                );
                // Neither is a client's account: `root` administers the server
                // and `hades` is the daemon's own user (g7).
                anyhow::ensure!(
                    !matches!(account.as_str(), "root" | "hades"),
                    "MCP client '{}' in {}: arango_user '{account}' is reserved",
                    entry.name,
                    path.display()
                );
                anyhow::ensure!(
                    accounts.insert(account.clone()),
                    "MCP client '{}' in {}: arango_user '{account}' is already used by another \
                     entry",
                    entry.name,
                    path.display()
                );
            }
            clients.push(Client {
                name: entry.name,
                tier: entry.tier,
                default_db: entry.default_db,
                arango_user: entry.arango_user,
                agent_of: entry.agent_of,
                cert,
                cert_not_after,
            });
            hashes.push(hash);
        }
        // An account owns its database, so no other entry may default to it
        // (g7). Checked after the loop: the other entry may come first.
        for owner in clients.iter().filter(|c| c.arango_user.is_some()) {
            let Some(db) = &owner.default_db else {
                continue;
            };
            if let Some(other) = clients
                .iter()
                .find(|c| c.name != owner.name && c.default_db.as_ref() == Some(db))
            {
                anyhow::bail!(
                    "MCP client '{}' in {}: it has an arango_user, so client '{}' cannot have \
                     the same default_db",
                    owner.name,
                    path.display(),
                    other.name
                );
            }
        }
        // Checked after the loop, because an agent may come before its user
        // (g8). An agent has no `arango_user`, so this also refuses an agent of
        // an agent and an entry that is its own agent. The copy comes after the
        // check above, which must see only what the file says: an agent sharing
        // its user's database is no second owner.
        for i in 0..clients.len() {
            let Some(user) = &clients[i].agent_of else {
                continue;
            };
            let database = clients
                .iter()
                .find(|c| c.name == *user && c.arango_user.is_some())
                .map(|c| c.default_db.clone())
                .with_context(|| {
                    // Without the value: a pasted password can look like a name.
                    format!(
                        "MCP client '{}' in {}: agent_of names no entry with an \
                         arango_user",
                        clients[i].name,
                        path.display()
                    )
                })?;
            clients[i].default_db = database;
        }
        Ok(Self { clients, hashes })
    }

    /// Clients built from (name, tier, token), hashing each token. Test-only:
    /// production reads hashes from the file and never sees a token at rest.
    #[cfg(test)]
    pub(crate) fn from_entries(entries: Vec<(String, ClientTier, String)>) -> Self {
        let (clients, hashes) = entries
            .into_iter()
            .map(|(name, tier, token)| {
                let client = Client {
                    name,
                    tier,
                    default_db: None,
                    arango_user: None,
                    agent_of: None,
                    cert: None,
                    cert_not_after: None,
                };
                (client, sha256(token.as_bytes()))
            })
            .unzip();
        Self { clients, hashes }
    }

    /// The same set with `client`'s default database set to `db`. Test-only,
    /// so `from_entries` keeps its shape for the s11 tests.
    #[cfg(test)]
    pub(crate) fn with_default_db(mut self, client: &str, db: &str) -> Self {
        for c in &mut self.clients {
            if c.name == client {
                c.default_db = Some(db.to_string());
            }
        }
        self
    }

    /// The same set with `client`'s account set to `arango_user`. Test-only,
    /// like [`Self::with_default_db`].
    #[cfg(test)]
    pub(crate) fn with_account(mut self, client: &str, arango_user: &str) -> Self {
        for c in &mut self.clients {
            if c.name == client {
                c.arango_user = Some(arango_user.to_string());
            }
        }
        self
    }

    /// The same set with `client` made an agent of `user` (g8). Test-only, like
    /// [`Self::with_account`]. It copies the user's `default_db` as the loader
    /// does, so call it after `with_default_db`.
    #[cfg(test)]
    pub(crate) fn with_agent(mut self, client: &str, user: &str) -> Self {
        let database = self
            .clients
            .iter()
            .find(|c| c.name == user)
            .and_then(|c| c.default_db.clone());
        for c in &mut self.clients {
            if c.name == client {
                c.agent_of = Some(user.to_string());
                c.default_db = database.clone();
            }
        }
        self
    }

    /// The same set with `client`'s certificate set to `cert`. Test-only,
    /// like [`Self::with_default_db`].
    #[cfg(test)]
    pub(crate) fn with_cert(mut self, client: &str, cert: CertFingerprint) -> Self {
        for c in &mut self.clients {
            if c.name == client {
                c.cert = Some(cert);
            }
        }
        self
    }

    /// The client whose token is exactly `presented`, if any.
    ///
    /// Every stored hash is compared in constant time and the loop never
    /// stops early, so which entry matched, or whether one did, is not
    /// observable through timing.
    pub fn authenticate(&self, presented: &str) -> Option<&Client> {
        let candidate = sha256(presented.as_bytes());
        let mut found = None;
        for (i, hash) in self.hashes.iter().enumerate() {
            if ct_eq(hash, &candidate) {
                found = Some(i);
            }
        }
        found.map(|i| &self.clients[i])
    }

    /// The clients, in file order.
    pub fn clients(&self) -> &[Client] {
        &self.clients
    }

    /// The entry that lists this certificate, if any. At most one does (g9).
    pub fn by_cert(&self, cert: &CertFingerprint) -> Option<&Client> {
        self.clients.iter().find(|c| c.cert.as_ref() == Some(cert))
    }
}

/// The head of a file that [`ClientsDoc::save`] wrote.
const WRITTEN_BY: &str = "# MCP clients. Written by hades user. Comments are not kept.\n\
     # Format: docs/mcp-deployment.md, \"Clients and credentials\".\n";

/// The mode of a clients file that [`ClientsDoc::save`] makes: the daemon
/// reads it through its group, and nobody else reads it (s35).
const NEW_FILE_MODE: u32 = 0o640;

/// The clients file as a document the `hades user` commands change (s35).
#[derive(Debug)]
pub struct ClientsDoc {
    path: PathBuf,
    entries: Vec<FileEntry>,
    /// Whether the file was there when it was read.
    existed: bool,
}

impl ClientsDoc {
    /// The file must exist. With entries it must pass `ClientSet::load`. A
    /// file this command left with no entry is an empty document.
    pub fn load(path: &Path) -> Result<Self> {
        anyhow::ensure!(
            regular_file(path)?.is_some(),
            "MCP clients file {} does not exist",
            path.display()
        );
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("MCP clients file {} cannot be read", path.display()))?;
        let file = parse_file(&raw, path)?;
        // `ClientSet::load` refuses a file with no client, which is what
        // removing the last one leaves.
        let entries = if file.clients.is_empty() {
            Vec::new()
        } else {
            // The daemon's loader first, so a bad entry gets its message.
            ClientSet::load(path)?;
            file.clients
                .into_iter()
                .map(serde_yaml::from_value)
                .collect::<Result<_, _>>()
                // Only a file changed since that load gets here. No cause, for
                // the same reason as above.
                .map_err(|_| anyhow::anyhow!("MCP clients file {} is not valid", path.display()))?
        };
        Ok(Self {
            path: path.to_path_buf(),
            entries,
            existed: true,
        })
    }

    /// As `load`, but a missing file is an empty document. For the first `user add`.
    pub fn load_or_new(path: &Path) -> Result<Self> {
        if regular_file(path)?.is_some() {
            return Self::load(path);
        }
        Ok(Self {
            path: path.to_path_buf(),
            entries: Vec::new(),
            existed: false,
        })
    }

    /// Whether the file was there. Only `load_or_new` gives a document of one
    /// that was not.
    pub fn existed(&self) -> bool {
        self.existed
    }

    pub fn entries(&self) -> &[FileEntry] {
        &self.entries
    }

    pub fn entry(&self, name: &str) -> Option<&FileEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The entry with an `arango_user` whose `default_db` is `database`.
    pub fn owner_of(&self, database: &str) -> Option<&FileEntry> {
        self.entries
            .iter()
            .find(|e| e.arango_user.is_some() && e.default_db.as_deref() == Some(database))
    }

    /// The entries of the agents of `user`, in file order (g8).
    pub fn agents_of(&self, user: &str) -> Vec<&FileEntry> {
        let entries = self.entries.iter();
        entries
            .filter(|e| e.agent_of.as_deref() == Some(user))
            .collect()
    }

    /// The names of [`Self::agents_of`].
    pub fn agent_names(&self, user: &str) -> Vec<String> {
        let agents = self.agents_of(user);
        agents.iter().map(|e| e.name.clone()).collect()
    }

    /// Append `entry`. The rules of the file are checked by `save`.
    pub fn add(&mut self, entry: FileEntry) -> Result<()> {
        anyhow::ensure!(
            self.entry(&entry.name).is_none(),
            "MCP clients file {}: there is already a client '{}'",
            self.path.display(),
            entry.name
        );
        self.entries.push(entry);
        Ok(())
    }

    pub fn remove(&mut self, name: &str) -> Result<FileEntry> {
        let at = self.position(name)?;
        Ok(self.entries.remove(at))
    }

    pub fn set_default_db(&mut self, name: &str, database: Option<&str>) -> Result<()> {
        let at = self.position(name)?;
        self.entries[at].default_db = database.map(str::to_string);
        Ok(())
    }

    pub fn set_token_hash(&mut self, name: &str, token_sha256: &str) -> Result<()> {
        let at = self.position(name)?;
        self.entries[at].token_sha256 = token_sha256.to_string();
        Ok(())
    }

    /// List `cert` with its stated end date, or clear both with `None` (g9). A
    /// caller that gives a certificate sets the hash of the token made with it
    /// before the same `save`: the endpoint accepts only the two together.
    pub fn set_cert(
        &mut self,
        name: &str,
        cert: Option<(&CertFingerprint, chrono::NaiveDate)>,
    ) -> Result<()> {
        let at = self.position(name)?;
        let entry = &mut self.entries[at];
        entry.cert_sha256 = cert.map(|(fingerprint, _)| fingerprint.to_string());
        entry.cert_not_after = cert.map(|(_, not_after)| not_after.to_string());
        Ok(())
    }

    /// Replace the file. `new_file_gid` is used only when the file did not exist.
    ///
    /// The new file replaces the old one only after the daemon's own loader has
    /// accepted it, so a save cannot leave a file the daemon would not start
    /// with. A file with no entry is the exception: the daemon refuses it, and
    /// it is what removing the last client has to leave.
    ///
    /// No lock is taken and no lock file is made here. The caller holds the
    /// users folder's lock (`UsersDir::open`) for the whole command.
    ///
    /// A process killed inside this call can leave the new file beside the
    /// clients file, as `.<file name>.<hex>.new`. It holds token hashes, not
    /// tokens. The daemon never reads it, and nothing here removes it.
    ///
    /// A POSIX ACL on the old file is not carried over. With one, the group
    /// bits of the mode are its mask, so the new file gives those bits to the
    /// owning group and drops the named entries.
    pub fn save(&self, new_file_gid: u32) -> Result<()> {
        #[derive(serde::Serialize)]
        struct Written<'a> {
            clients: &'a [FileEntry],
        }

        let (mode, uid, gid) = match regular_file(&self.path)? {
            Some(meta) => (meta.mode() & 0o7777, Some(meta.uid()), meta.gid()),
            // Writing it again would bring back every client in it.
            None if self.existed => anyhow::bail!(
                "MCP clients file {} was removed after it was read, so it is not written",
                self.path.display()
            ),
            None => (NEW_FILE_MODE, None, new_file_gid),
        };
        let body = serde_yaml::to_string(&Written {
            clients: &self.entries,
        })
        .with_context(|| format!("MCP clients file {} cannot be written", self.path.display()))?;
        let content = format!("{WRITTEN_BY}{body}");
        write_atomic_checked(
            &self.path,
            content.as_bytes(),
            mode,
            uid,
            Some(gid),
            |new| {
                if self.entries.is_empty() {
                    return Ok(());
                }
                // The loader's message names the new file, which is then removed.
                ClientSet::load(new).map(drop).with_context(|| {
                    format!(
                        "the daemon would refuse the new clients file, so {} is not changed",
                        self.path.display()
                    )
                })
            },
        )
    }

    /// Where `name` is. A name that is not a user name is not repeated: it may
    /// be a token pasted in the wrong place.
    fn position(&self, name: &str) -> Result<usize> {
        self.entries
            .iter()
            .position(|e| e.name == name)
            .with_context(|| {
                let what = if valid_name(name) {
                    format!("there is no client '{name}'")
                } else {
                    "there is no client of that name, which is not a user name".to_string()
                };
                format!("MCP clients file {}: {what}", self.path.display())
            })
    }
}

/// The metadata of the clients file, or `None` when nothing is at `path`.
///
/// A link or anything else that is not a regular file is refused (s35): the
/// save renames a new file over `path`, which would replace a link with a file
/// without a word, and a command run as root must not write through one.
///
/// So is one that anyone but this command's user could have written, or whose
/// folder they could write (s35). `hades user` takes the entries at their word:
/// `remove` deletes the account an entry names, and `transfer` opens a database
/// to it. The daemon's loader does not come through here: it runs as another
/// user than the owner of the file.
fn regular_file(path: &Path) -> Result<Option<Metadata>> {
    let me = effective_uid()?;
    check_folder(path, me)?;
    regular_file_as(path, me)
}

/// Whoever can write the folder can put another file under the name `path`. A
/// folder that is a link is followed: the one it leads to holds the file.
fn check_folder(path: &Path, me: u32) -> Result<()> {
    let folder = folder_of(path);
    let what = || format!("the folder {} of the MCP clients file", folder.display());
    match std::fs::metadata(folder) {
        Ok(meta) => check_writers(
            &what(),
            meta.uid(),
            meta.mode(),
            me,
            "make it root-owned, and writable by root alone",
        ),
        // Then the file is missing too, and the caller says so.
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("{} cannot be read", what())),
    }
}

fn regular_file_as(path: &Path, me: u32) -> Result<Option<Metadata>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => {
            check_writers(
                &format!("MCP clients file {}", path.display()),
                meta.uid(),
                meta.mode(),
                me,
                "check every entry in it, then make it root-owned, group hades, mode 0640",
            )?;
            Ok(Some(meta))
        }
        Ok(_) => anyhow::bail!("MCP clients file {} is not a regular file", path.display()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => {
            Err(e).with_context(|| format!("MCP clients file {} cannot be read", path.display()))
        }
    }
}

/// The policy `client` runs under on an endpoint whose flags gave `endpoint`.
///
/// The endpoint policy is the ceiling: a client never gets more than it, and
/// the endpoint-wide settings (guided reading, attach roots) apply to every
/// client. A `provision` client on an endpoint without provisioning is an
/// error rather than a quiet `read`, so a misconfigured file stops startup
/// instead of surprising the client at its first ingest.
///
/// It also says who the client is, and what it may do to a workspace (g8). An
/// agent's calls log in as its user, so ArangoDB cannot tell the two apart:
/// what is set here is all that keeps an agent's credential out of its user's
/// graph.
///
/// `files` is the folder of the users' kept copies, when the endpoint has one
/// (g13 step 2). It is closed to every client, except for the part that belongs
/// to the client's own database, or to its user's for an agent.
pub fn policy_for(
    endpoint: &ConnectionPolicy,
    client: &Client,
    files: Option<&UserFilesRoot>,
) -> Result<ConnectionPolicy> {
    // The loader holds an agent entry to tier read. An agent provisions
    // nothing even if that rule is ever lost (g8).
    let tier = match client.agent_of {
        Some(_) => ClientTier::Read,
        None => client.tier,
    };
    let mut policy = match tier {
        ClientTier::Read => {
            let mut policy = ConnectionPolicy::agent_only();
            policy.guided_reading = endpoint.guided_reading;
            policy.attach_roots = endpoint.attach_roots.clone();
            policy
        }
        ClientTier::Provision => {
            anyhow::ensure!(
                endpoint.allow_provisioning,
                "MCP client '{}' has tier provision, but this endpoint has provisioning off: \
                 give both --mcp-db-prefix and --mcp-ingest-root, or set the client to \
                 tier: read",
                client.name
            );
            endpoint.clone()
        }
    };
    policy.caller = Some(client.name.clone());
    // `agent_of` is read first, so an entry that somehow had both fields would
    // get the smaller grant (g8).
    (policy.role, policy.workspace) = match (&client.agent_of, &client.arango_user) {
        (Some(_), _) => (CallerRole::Agent, WorkspaceGrant::Write),
        (None, Some(_)) => (CallerRole::Person, WorkspaceGrant::Decide),
        (None, None) => (CallerRole::Shared, WorkspaceGrant::Read),
    };
    policy.acts_for = client.user().map(str::to_string);
    // In both tiers (g7), and for a user's agents (g8): an account with no
    // database is `Own(None)`, never `Transport`, which would bring the prefix
    // rule back for it.
    if client.user().is_some() {
        policy.database_scope = DatabaseScope::Own(client.default_db.clone());
        // The endpoint's folders are shared, and an account's files are its own: they
        // come through its home map and from no folder of the host (g13 step 3).
        policy.provisioning.ingest_roots.clear();
        policy.attach_roots.clear();
    }
    if let Some(files) = files {
        policy.closed_dir = Some(files.dir().to_owned());
        // By the scope and not by the account, so that every entry that is held
        // to one database sees that database's pictures (g13 step 2).
        if let DatabaseScope::Own(Some(own)) = &policy.database_scope {
            policy.user_files = files.for_database(own);
            // The clients file is held to the same names, so this is for the day
            // on which the two rules differ. Neither the name nor a path is
            // logged: the name was refused because it may be no plain name.
            if policy.user_files.is_none() {
                tracing::warn!(
                    client = %client.name,
                    "MCP client gets no folder for uploaded files: its database name cannot \
                     name one"
                );
            }
        }
        let home = policy.user_files.as_ref().map(|files| files.home());
        policy.attach_roots.extend(home);
    }
    Ok(policy)
}

/// The text of a key that is present in an entry (g9). A key with no value, or
/// with a value that is not text, becomes the empty string, which the field's
/// own rule then refuses. A blank `cert_sha256:` read as absent would leave the
/// entry open to its token alone, a blank `agent_of:` would make an agent an
/// ordinary client (g8), and serde's type error would print the value.
fn present_text<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error> {
    use serde::Deserialize as _;
    Ok(Some(match serde_yaml::Value::deserialize(deserializer)? {
        serde_yaml::Value::String(text) => text,
        _ => String::new(),
    }))
}

/// The list in the file, with its entries not yet parsed.
///
/// The parser's message quotes what it found, and in the wrong file that is a
/// whole token or password (`--token-file` given as `--clients-file`), so only
/// the place is reported (s35).
fn parse_file(raw: &str, path: &Path) -> Result<ClientsFile> {
    serde_yaml::from_str(raw).map_err(|e| {
        let place = e.location().map_or_else(String::new, |at| {
            format!(" (line {}, column {})", at.line(), at.column())
        });
        anyhow::anyhow!(
            "MCP clients file {} is not a YAML `clients:` list{place}. That is its only key, and \
             no key may be there twice. Its content is not shown",
            path.display()
        )
    })
}

/// Why `value` did not parse as a [`FileEntry`], in fixed words (s35). It looks
/// again, field by field, because the parser tells which field it was only in a
/// message that also quotes the value.
fn why_not_an_entry(value: &serde_yaml::Value) -> String {
    let Some(entry) = value.as_mapping() else {
        return "an entry is a mapping of keys to values, and this is none".into();
    };
    let known = |key: &serde_yaml::Value| key.as_str().is_some_and(|key| KEYS.contains(&key));
    if !entry.keys().all(known) {
        return format!(
            "it has an unknown key, which is not shown. An entry may hold only {}",
            KEYS.join(", ")
        );
    }
    for key in ["name", "tier", "token_sha256"] {
        if !entry.contains_key(key) {
            return format!("it has no {key}, which every entry needs");
        }
    }
    // By the parser itself, so that this finds the field that it refused.
    fn refused<T: serde::de::DeserializeOwned>(value: Option<&serde_yaml::Value>) -> bool {
        value.is_some_and(|value| serde_yaml::from_value::<T>(value.clone()).is_err())
    }
    if refused::<ClientTier>(entry.get("tier")) {
        return "tier must be read or provision".into();
    }
    let name = "1 to 32 characters of a-z, 0-9, '-' and '_', starting with a letter or digit";
    let hash = "64 lowercase hex characters";
    let database = "1 to 64 characters of [A-Za-z0-9_-]";
    let texts = [
        ("name", refused::<String>(entry.get("name")), name),
        (
            "token_sha256",
            refused::<String>(entry.get("token_sha256")),
            hash,
        ),
        (
            "default_db",
            refused::<Option<String>>(entry.get("default_db")),
            database,
        ),
        (
            "arango_user",
            refused::<Option<String>>(entry.get("arango_user")),
            name,
        ),
    ];
    match texts.into_iter().find(|(_, refused, _)| *refused) {
        Some((key, _, form)) => {
            format!("{key} must be text (a number needs quotes) of this form: {form}")
        }
        // `present_text` takes any value for the other three keys. An entry that
        // holds one field twice, as `name` and `!x name`, gets here.
        None => "it is not a valid entry".into(),
    }
}

/// The certificate rules of one entry (g9). `listed` holds the fingerprints of
/// the entries before it, each with its client's name. No message repeats a
/// value, because a token pasted into the wrong field would reach the daemon's
/// log (the s34 rule).
fn check_certificate(
    entry: &FileEntry,
    path: &Path,
    listed: &mut HashMap<CertFingerprint, String>,
) -> Result<(Option<CertFingerprint>, Option<chrono::NaiveDate>)> {
    let at = || format!("MCP client '{}' in {}", entry.name, path.display());
    let mut cert = None;
    if let Some(hex) = &entry.cert_sha256 {
        let fingerprint = CertFingerprint::parse(hex).with_context(|| {
            format!(
                "{}: cert_sha256 must be 64 lowercase hex characters with no colons, the \
                 SHA-256 of the whole certificate in DER form",
                at()
            )
        })?;
        if let Some(other) = listed.insert(fingerprint, entry.name.clone()) {
            anyhow::bail!(
                "{}: its cert_sha256 is already listed by client '{other}', so the two could \
                 not be told apart",
                at()
            );
        }
        cert = Some(fingerprint);
    }
    let mut not_after = None;
    if let Some(date) = &entry.cert_not_after {
        // The form is checked first because chrono alone reads `28-03-29` as
        // the year 28. Its parse error is dropped: the message says the form.
        let well_formed = date.len() == 10
            && date.bytes().enumerate().all(|(i, b)| match i {
                4 | 7 => b == b'-',
                _ => b.is_ascii_digit(),
            });
        let date = well_formed
            .then(|| chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").ok())
            .flatten()
            .with_context(|| {
                format!(
                    "{}: cert_not_after must be a date written as YYYY-MM-DD",
                    at()
                )
            })?;
        anyhow::ensure!(
            cert.is_some(),
            "{}: cert_not_after is set, but the entry lists no cert_sha256",
            at()
        );
        not_after = Some(date);
    }
    Ok((cert, not_after))
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// The rule for a client's name and for its account's. `hades user` holds the
/// names it builds paths from to it too (s35).
pub(crate) fn valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    (1..=32).contains(&bytes.len())
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_')
}

pub(super) fn parse_hash(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64
        || !bytes
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
    {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in bytes.chunks(2).enumerate() {
        out[i] = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

/// Constant-time byte-slice equality. Length differences return early:
/// lengths are not secret, contents are.
pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    use hades_core::service::SessionKind;

    use super::*;

    const ALPHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const BETA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn private_folder() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        // Set explicitly: with some umasks its group could write in it.
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    fn write(body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = private_folder();
        let path = dir.path().join("mcp-clients.yaml");
        std::fs::write(&path, body).unwrap();
        // Set explicitly: with some umasks a new file is writable by its group.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        (dir, path)
    }

    fn load_err(body: &str) -> String {
        let (_dir, path) = write(body);
        format!("{:#}", ClientSet::load(&path).unwrap_err())
    }

    #[test]
    fn a_clients_file_loads_names_and_tiers() {
        let (_dir, path) = write(&format!(
            "clients:\n  - name: laptop\n    tier: provision\n    token_sha256: {ALPHA}\n  \
             - name: reader-1\n    tier: read\n    token_sha256: {BETA}\n"
        ));
        let set = ClientSet::load(&path).unwrap();
        let got: Vec<_> = set
            .clients()
            .iter()
            .map(|c| (c.name.as_str(), c.tier))
            .collect();
        assert_eq!(
            got,
            vec![
                ("laptop", ClientTier::Provision),
                ("reader-1", ClientTier::Read)
            ]
        );
    }

    #[test]
    fn an_empty_or_missing_clients_file_fails_closed() {
        let message = load_err("clients: []\n");
        assert!(
            message.contains("never serves unauthenticated"),
            "{message}"
        );
        let missing = std::path::Path::new("/nonexistent/hades/mcp-clients.yaml");
        let message = format!("{:#}", ClientSet::load(missing).unwrap_err());
        assert!(
            message.contains("never serves unauthenticated"),
            "{message}"
        );
        assert!(message.contains("mcp-clients.yaml"), "{message}");
    }

    fn entry(name: &str, tier: &str, hash: &str) -> String {
        format!("  - name: {name}\n    tier: {tier}\n    token_sha256: {hash}\n")
    }

    #[test]
    fn a_client_may_name_its_default_database() {
        let body = format!(
            "clients:\n  - name: alpha\n    tier: read\n    token_sha256: {}\n    default_db: alpha_kg\n{}",
            "a".repeat(64),
            entry("beta", "read", &"b".repeat(64)),
        );
        let (_dir, path) = write(&body);
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[0].default_db.as_deref(), Some("alpha_kg"));
        assert_eq!(set.clients()[1].default_db, None);
    }

    #[test]
    fn a_default_db_that_is_not_a_database_name_names_its_client() {
        for bad in [
            "\"\"",
            "\"has space\"",
            "\"dots.not.allowed\"",
            &"x".repeat(65),
        ] {
            let body = format!(
                "clients:\n  - name: alpha\n    tier: read\n    token_sha256: {}\n    default_db: {bad}\n",
                "a".repeat(64)
            );
            let err = load_err(&body);
            assert!(
                err.contains("'alpha'") && err.contains("default_db"),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn a_duplicate_name_names_its_client() {
        let m = load_err(&format!(
            "clients:\n{}{}",
            entry("dup", "read", ALPHA),
            entry("dup", "read", BETA)
        ));
        assert!(m.contains("'dup'") && m.contains("name"), "{m}");
    }

    #[test]
    fn a_duplicate_hash_names_its_client() {
        let m = load_err(&format!(
            "clients:\n{}{}",
            entry("one", "read", ALPHA),
            entry("two", "read", ALPHA)
        ));
        assert!(m.contains("'two'") && m.contains("token_sha256"), "{m}");
    }

    #[test]
    fn a_hash_that_is_not_lowercase_hex_names_its_client() {
        for bad in [
            ALPHA.to_uppercase(),
            "abc".to_string(),
            format!("{}g", &ALPHA[..63]),
        ] {
            let m = load_err(&format!("clients:\n{}", entry("hashy", "read", &bad)));
            assert!(
                m.contains("'hashy'") && m.contains("64 lowercase hex"),
                "{m}"
            );
        }
    }

    #[test]
    fn a_name_outside_the_pattern_names_its_entry_by_position() {
        for bad in ["Upper", "-lead", "has space", &"x".repeat(33)] {
            let m = load_err(&format!(
                "clients:\n{}{}",
                entry("reader", "read", BETA),
                entry(&format!("'{bad}'"), "read", ALPHA)
            ));
            assert!(m.contains("MCP client entry 2 in"), "{m}");
            assert!(m.contains("a name is 1 to 32 characters"), "{m}");
            assert!(!m.contains(bad), "{m}");
        }
    }

    #[test]
    fn an_unknown_field_names_its_client() {
        let m = load_err(&format!(
            "clients:\n  - name: extra\n    tier: read\n    token_sha256: {ALPHA}\n    admin: true\n"
        ));
        assert!(m.contains("'extra'") && m.contains("unknown key"), "{m}");
        assert!(m.contains(&KEYS.join(", ")), "{m}");
        assert!(!m.contains("admin"), "{m}");
    }

    #[test]
    fn an_unknown_tier_names_its_client() {
        let m = load_err(&format!("clients:\n{}", entry("tiered", "admin", ALPHA)));
        let want = "tier must be read or provision";
        assert!(m.contains("'tiered'") && m.contains(want), "{m}");
        assert!(!m.contains("admin"), "{m}");
    }

    #[test]
    fn authenticate_matches_the_exact_token() {
        let set = ClientSet::from_entries(vec![
            ("alpha".into(), ClientTier::Read, "alpha-token".into()),
            ("beta".into(), ClientTier::Provision, "beta-token".into()),
        ]);
        assert_eq!(
            set.authenticate("alpha-token").map(|c| c.name.as_str()),
            Some("alpha")
        );
        assert_eq!(
            set.authenticate("beta-token").map(|c| c.name.as_str()),
            Some("beta")
        );
        for wrong in ["alpha-token\n", " alpha-token", "", "gamma-token"] {
            assert!(set.authenticate(wrong).is_none(), "{wrong:?}");
        }
    }

    #[test]
    fn the_last_entry_matches_as_well_as_the_first() {
        let set = ClientSet::from_entries(
            (1..=5)
                .map(|i| (format!("c{i}"), ClientTier::Read, format!("token-{i}")))
                .collect(),
        );
        assert_eq!(
            set.authenticate("token-1").map(|c| c.name.as_str()),
            Some("c1")
        );
        assert_eq!(
            set.authenticate("token-5").map(|c| c.name.as_str()),
            Some("c5")
        );
    }

    fn endpoint_with_provisioning() -> ConnectionPolicy {
        let mut policy =
            ConnectionPolicy::agent_with_provisioning(hades_core::service::ProvisioningLimits {
                database_prefixes: vec!["agent_".into()],
                ingest_roots: vec!["/srv/hades-ingest".into()],
            });
        policy.guided_reading = true;
        policy.attach_roots = vec!["/srv/hades-ingest".into()];
        policy
    }

    fn client(name: &str, tier: ClientTier) -> Client {
        Client {
            name: name.into(),
            tier,
            default_db: None,
            arango_user: None,
            agent_of: None,
            cert: None,
            cert_not_after: None,
        }
    }

    #[test]
    fn a_read_client_gets_the_agent_ceiling() {
        let endpoint = endpoint_with_provisioning();
        let got = policy_for(&endpoint, &client("alpha", ClientTier::Read), None).unwrap();
        let mut want = ConnectionPolicy::agent_only();
        want.guided_reading = true;
        want.attach_roots = endpoint.attach_roots.clone();
        want.caller = Some("alpha".into());
        assert_eq!(got, want);
        assert!(!got.allow_provisioning);
    }

    #[test]
    fn a_provision_client_gets_the_endpoint_limits() {
        let endpoint = endpoint_with_provisioning();
        let got = policy_for(&endpoint, &client("beta", ClientTier::Provision), None).unwrap();
        let mut want = endpoint.clone();
        want.caller = Some("beta".into());
        assert_eq!(got, want);
    }

    #[test]
    fn a_provision_client_on_an_endpoint_without_provisioning_stops_startup() {
        let endpoint = ConnectionPolicy::agent_only();
        let m = format!(
            "{:#}",
            policy_for(&endpoint, &client("beta", ClientTier::Provision), None).unwrap_err()
        );
        for needle in [
            "'beta'",
            "--mcp-db-prefix",
            "--mcp-ingest-root",
            "tier: read",
        ] {
            assert!(m.contains(needle), "{needle}: {m}");
        }
    }

    const ACCOUNT: &str = "clients:\n  - name: alpha\n    tier: read\n    token_sha256: {A}\n    \
                           arango_user: alpha\n    default_db: alpha_kb\n";

    #[test]
    fn an_entry_may_name_its_account() {
        let (_dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[0].arango_user.as_deref(), Some("alpha"));
        assert_eq!(set.clients()[0].default_db.as_deref(), Some("alpha_kb"));
    }

    #[test]
    fn an_account_may_hold_no_database_yet() {
        let body = ACCOUNT
            .replace("{A}", ALPHA)
            .replace("    default_db: alpha_kb\n", "");
        let (_dir, path) = write(&body);
        assert_eq!(
            ClientSet::load(&path).unwrap().clients()[0].default_db,
            None
        );
    }

    #[test]
    fn a_bad_or_reserved_account_name_stops_the_load() {
        for bad in [
            "root",
            "hades",
            "Alpha",
            "",
            "a b",
            "-lead",
            &"x".repeat(33),
        ] {
            let m = load_err(
                &ACCOUNT
                    .replace("{A}", ALPHA)
                    .replace("arango_user: alpha", &format!("arango_user: '{bad}'")),
            );
            assert!(
                m.contains("'alpha'") && m.contains("arango_user"),
                "{bad}: {m}"
            );
        }
    }

    #[test]
    fn a_rejected_account_value_is_not_echoed() {
        let bad = "Pasted-S3cret-Value!";
        let m = load_err(
            &ACCOUNT
                .replace("{A}", ALPHA)
                .replace("arango_user: alpha", &format!("arango_user: '{bad}'")),
        );
        assert!(m.contains("'alpha'") && m.contains("arango_user"), "{m}");
        assert!(!m.contains(bad), "{m}");
    }

    #[test]
    fn two_entries_cannot_share_an_account() {
        let m = load_err(&format!(
            "{}{}    arango_user: alpha\n",
            ACCOUNT.replace("{A}", ALPHA),
            entry("beta", "read", BETA)
        ));
        assert!(m.contains("'beta'") && m.contains("arango_user"), "{m}");
    }

    #[test]
    fn an_account_shares_its_database_with_no_other_entry() {
        let account = ACCOUNT.replace("{A}", ALPHA);
        let plain = format!("{}    default_db: alpha_kb\n", entry("beta", "read", BETA));
        // The rule needs every entry, so it holds in either file order.
        let before = account.replacen("clients:\n", &format!("clients:\n{plain}"), 1);
        for body in [format!("{account}{plain}"), before] {
            let m = load_err(&body);
            assert!(
                m.contains("MCP client 'alpha' in") && m.contains("'beta'"),
                "{m}"
            );
            assert!(m.contains("cannot have the same default_db"), "{m}");
            assert!(!m.contains("alpha_kb"), "{m}");
        }
    }

    /// s34: a unique `arango_user` on each entry does not make the database
    /// they share any less shared.
    #[test]
    fn two_accounts_cannot_share_a_database() {
        let with = |name: &str, hash: &str| {
            format!(
                "{}    arango_user: {name}\n    default_db: alpha_kb\n",
                entry(name, "read", hash)
            )
        };
        let (alpha, beta) = (with("alpha", ALPHA), with("beta", BETA));
        for body in [format!("{alpha}{beta}"), format!("{beta}{alpha}")] {
            let m = load_err(&format!("clients:\n{body}"));
            assert!(m.contains("'alpha'") && m.contains("'beta'"), "{m}");
            assert!(m.contains("cannot have the same default_db"), "{m}");
            assert!(!m.contains("alpha_kb"), "{m}");
        }
    }

    #[test]
    fn an_account_cannot_hold_a_system_database() {
        let account = ACCOUNT
            .replace("{A}", ALPHA)
            .replace("default_db: alpha_kb", "default_db: _system");
        let m = load_err(&account);
        assert!(
            m.contains("'alpha'") && m.contains("default_db starts with '_'"),
            "{m}"
        );
        assert!(m.contains("system databases"), "{m}");
        assert!(!m.contains("_system"), "{m}");
        // An entry without an account keeps the rule it had.
        let (_dir, path) = write(&account.replace("    arango_user: alpha\n", ""));
        assert_eq!(
            ClientSet::load(&path).unwrap().clients()[0]
                .default_db
                .as_deref(),
            Some("_system")
        );
    }

    #[test]
    fn entries_without_an_account_may_still_share_a_default() {
        let (_dir, path) = write(&format!(
            "clients:\n{}    default_db: shared_kb\n{}    default_db: shared_kb\n",
            entry("alpha", "read", ALPHA),
            entry("beta", "read", BETA)
        ));
        assert_eq!(ClientSet::load(&path).unwrap().clients().len(), 2);
    }

    /// The user files dir of a test, and what `load` makes of it.
    fn user_files() -> (tempfile::TempDir, UserFilesRoot) {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let limits = super::super::mcp_user_files::limits(1, 2, 3).unwrap();
        let root = UserFilesRoot::load(tmp.path(), limits, &[]).unwrap();
        (tmp, root)
    }

    #[test]
    fn an_account_client_sees_pictures_from_its_own_folder_only() {
        let endpoint = endpoint_with_provisioning();
        let (_tmp, files) = user_files();
        for tier in [ClientTier::Read, ClientTier::Provision] {
            let account = |name: &str| {
                let mut client = client(name, tier);
                client.arango_user = Some(name.into());
                client.default_db = Some(format!("{name}_kb"));
                policy_for(&endpoint, &client, Some(&files)).unwrap()
            };
            let (alpha, beta) = (account("alpha"), account("beta"));
            // An agent sees its own user's pictures, and has no other rights in the
            // folder (g8).
            let mut reader = client("reader", ClientTier::Read);
            reader.agent_of = Some("alpha".into());
            reader.default_db = Some("alpha_kb".into());
            let reader = policy_for(&endpoint, &reader, Some(&files)).unwrap();
            assert_eq!(reader.role, CallerRole::Agent);
            let homes = ["alpha_kb", "beta_kb"].map(|db| files.for_database(db).unwrap().home());
            assert_ne!(homes[0], homes[1]);
            for (policy, database, home) in [
                (&alpha, "alpha_kb", &homes[0]),
                (&beta, "beta_kb", &homes[1]),
                (&reader, "alpha_kb", &homes[0]),
            ] {
                assert_eq!(policy.attach_roots.as_slice(), std::slice::from_ref(home));
                assert!(policy.provisioning.ingest_roots.is_empty());
                assert_eq!(policy.user_files, files.for_database(database));
                assert_eq!(policy.closed_dir.as_deref(), Some(files.dir()));
            }
            // The rest of the tier stays, and so does a client without an account.
            let plain = policy_for(&endpoint, &client("plain", tier), None).unwrap();
            let prefixes =
                |policy: &ConnectionPolicy| policy.provisioning.database_prefixes.clone();
            assert_eq!(prefixes(&alpha), prefixes(&plain));
            assert_eq!(plain.attach_roots, endpoint.attach_roots);
        }
    }

    #[test]
    fn a_client_without_an_account_has_no_user_folder() {
        let endpoint = endpoint_with_provisioning();
        let (_tmp, files) = user_files();
        for tier in [ClientTier::Read, ClientTier::Provision] {
            let mut plain = client("plain", tier);
            plain.default_db = Some("plain_kb".into());
            // An account that holds no database yet has no folder either.
            let mut empty = client("empty", tier);
            empty.arango_user = Some("empty".into());
            for (client, roots) in [(plain, &endpoint.attach_roots), (empty, &vec![])] {
                let policy = policy_for(&endpoint, &client, Some(&files)).unwrap();
                assert_eq!(policy.user_files, None);
                assert_eq!(&policy.attach_roots, roots);
                // The others' folders are closed to it all the same.
                assert_eq!(policy.closed_dir.as_deref(), Some(files.dir()));
            }
        }
    }

    #[test]
    fn a_database_name_that_makes_no_folder_is_logged_with_its_client() {
        use crate::commands::mcp_server::protocol_tests::LogLines;
        let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let sink = lines.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || LogLines(sink.clone()))
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        // As in `mcp_protocol_tests`: with one subscriber alone, another test's
        // thread could decide that the line is off.
        let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());

        let (_tmp, files) = user_files();
        let mut odd = client("laptop", ClientTier::Read);
        odd.arango_user = Some("alpha".into());
        odd.default_db = Some("../beta_kb".into());
        let policy = policy_for(&endpoint_with_provisioning(), &odd, Some(&files)).unwrap();
        assert_eq!(policy.user_files, None);
        let logged = String::from_utf8(lines.lock().unwrap().clone()).unwrap();
        assert!(
            logged.contains("WARN") && logged.contains("client=laptop"),
            "{logged}"
        );
        for hidden in ["beta_kb", files.dir().to_str().unwrap()] {
            assert!(!logged.contains(hidden), "{logged}");
        }
    }

    #[test]
    fn an_account_sets_the_own_database_scope_in_both_tiers() {
        let endpoint = endpoint_with_provisioning();
        // An account holding no database is still `Own`: `Transport` would
        // bring the prefix rule back for it.
        let set = ClientSet::from_entries(vec![("alpha".into(), ClientTier::Read, "t".into())])
            .with_account("alpha", "alpha");
        for tier in [ClientTier::Read, ClientTier::Provision] {
            for db in [Some("alpha_kb".to_string()), None] {
                let mut client = set.clients()[0].clone();
                client.tier = tier;
                client.default_db = db.clone();
                let policy = policy_for(&endpoint, &client, None).unwrap();
                assert_eq!(policy.database_scope, DatabaseScope::Own(db));
            }
        }
        let mut plain = client("beta", ClientTier::Provision);
        plain.default_db = Some("beta_kb".into());
        assert_eq!(
            policy_for(&endpoint, &plain, None).unwrap().database_scope,
            DatabaseScope::Transport
        );
    }

    // --- an agent of a user (g8) -------------------------------------------

    /// The user `alpha`, then `reader`, an agent of it, with `extra` lines.
    fn with_agent(extra: &str) -> String {
        format!(
            "{}{}    agent_of: alpha\n{extra}",
            ACCOUNT.replace("{A}", ALPHA),
            entry("reader", "read", BETA)
        )
    }

    #[test]
    fn an_agent_entry_runs_in_its_users_database() {
        let (_dir, path) = write(&with_agent(""));
        let set = ClientSet::load(&path).unwrap();
        let reader = &set.clients()[1];
        assert_eq!(reader.agent_of.as_deref(), Some("alpha"));
        assert_eq!(reader.default_db.as_deref(), Some("alpha_kb"));
        assert_eq!(reader.arango_user, None);
        assert_eq!(
            (reader.user(), set.clients()[0].user()),
            (Some("alpha"), Some("alpha"))
        );
        assert_eq!(client("beta", ClientTier::Read).user(), None);
    }

    #[test]
    fn an_agent_may_come_before_its_user_in_the_file() {
        let user = ACCOUNT.replace("{A}", ALPHA).replace("clients:\n", "");
        let agent = format!("{}    agent_of: alpha\n", entry("reader", "read", BETA));
        let (_dir, path) = write(&format!("clients:\n{agent}{user}"));
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[0].name, "reader");
        assert_eq!(set.clients()[0].default_db.as_deref(), Some("alpha_kb"));
    }

    /// `agent_of` names an entry, and that entry's account may be called
    /// something else.
    #[test]
    fn agent_of_names_the_entry_and_not_the_account() {
        let renamed =
            |body: String| body.replace("arango_user: alpha\n", "arango_user: alpha-login\n");
        let (_dir, path) = write(&renamed(with_agent("")));
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[1].user(), Some("alpha"));

        let m = load_err(
            &renamed(with_agent("")).replace("agent_of: alpha\n", "agent_of: alpha-login\n"),
        );
        assert!(
            m.ends_with("agent_of names no entry with an arango_user"),
            "{m}"
        );
    }

    #[test]
    fn a_user_may_have_two_agents() {
        let gamma = entry("second", "read", &"c".repeat(64));
        let (_dir, path) = write(&with_agent(&format!("{gamma}    agent_of: alpha\n")));
        let set = ClientSet::load(&path).unwrap();
        let agents: Vec<_> = set.clients()[1..]
            .iter()
            .map(|c| (c.name.as_str(), c.user(), c.default_db.as_deref()))
            .collect();
        assert_eq!(
            agents,
            vec![
                ("reader", Some("alpha"), Some("alpha_kb")),
                ("second", Some("alpha"), Some("alpha_kb")),
            ]
        );
    }

    #[test]
    fn an_agent_of_a_user_with_no_database_holds_none() {
        let (_dir, path) = write(&with_agent("").replace("    default_db: alpha_kb\n", ""));
        let set = ClientSet::load(&path).unwrap();
        let agent = policy_for(&ConnectionPolicy::agent_only(), &set.clients()[1], None).unwrap();
        // `Own(None)` holds no database. `Transport` would open the endpoint's.
        assert_eq!(agent.database_scope, DatabaseScope::Own(None));
        assert_eq!(agent.role, CallerRole::Agent);
    }

    /// One body for each rule. An operator may paste a token or a password into
    /// any of these fields, and the error reaches the daemon's log.
    #[test]
    fn each_agent_rule_stops_the_load() {
        const PASTED: &str = "Pasted-S3cret-Value!";
        const NAME_SHAPED: &str = "pasted-s3cret-value";
        let not_a_name = "agent_of is not a client name: 1 to 32 characters of a-z, 0-9, '-' \
                          and '_', starting with a letter or digit";
        let agent_of = |value: &str| {
            with_agent("").replace("agent_of: alpha\n", &format!("agent_of: {value}\n"))
        };
        let as_provision = with_agent("").replace(
            "name: reader\n    tier: read\n",
            "name: reader\n    tier: provision\n",
        );
        let both = "agent_of and arango_user cannot both be set: an entry is a user or an agent \
                    of one";
        let own_db = "an agent entry has no default_db: its calls run in its user's database";
        for (body, want) in [
            (with_agent("    arango_user: reader\n"), both),
            (with_agent(&format!("    arango_user: '{PASTED}'\n")), both),
            (with_agent("    default_db: reader_kb\n"), own_db),
            // Its user's own database is no exception.
            (with_agent("    default_db: alpha_kb\n"), own_db),
            (with_agent(&format!("    default_db: '{PASTED}'\n")), own_db),
            (
                as_provision,
                "an agent entry has tier read: provisioning is held for its user",
            ),
            (agent_of(&format!("'{PASTED}'")), not_a_name),
            (agent_of("''"), not_a_name),
            (agent_of("Alpha"), not_a_name),
            // Left blank, the entry would otherwise load as an ordinary client
            // on the shared login.
            (agent_of(""), not_a_name),
            // Not text, which the parser's own error would repeat.
            (agent_of("90210777"), not_a_name),
            (agent_of(&format!("['{PASTED}']")), not_a_name),
            (
                agent_of("nobody"),
                "agent_of names no entry with an arango_user",
            ),
            // A password can have the form of a name.
            (
                agent_of(NAME_SHAPED),
                "agent_of names no entry with an arango_user",
            ),
        ] {
            let (_dir, path) = write(&body);
            let m = format!("{:#}", ClientSet::load(&path).unwrap_err());
            assert_eq!(
                m,
                format!("MCP client 'reader' in {}: {want}", path.display()),
                "{body}"
            );
            for secret in [PASTED, NAME_SHAPED, "90210777", ALPHA, BETA] {
                assert!(!m.contains(secret), "{m}");
            }
        }
    }

    #[test]
    fn an_agent_cannot_be_the_agent_of_an_agent() {
        let m = load_err(&with_agent(&format!(
            "{}    agent_of: reader\n",
            entry("second", "read", &"c".repeat(64))
        )));
        assert!(
            m.contains("MCP client 'second' in")
                && m.ends_with("agent_of names no entry with an arango_user"),
            "{m}"
        );
    }

    #[test]
    fn an_entry_cannot_be_its_own_agent() {
        let m = load_err(&with_agent("").replace("agent_of: alpha\n", "agent_of: reader\n"));
        assert!(
            m.contains("MCP client 'reader' in")
                && m.ends_with("agent_of names no entry with an arango_user"),
            "{m}"
        );
    }

    #[test]
    fn an_agent_holds_the_workspace_tier_and_its_user_holds_both() {
        let (_dir, path) = write(&with_agent(""));
        let set = ClientSet::load(&path).unwrap();
        let endpoint = endpoint_with_provisioning();
        let person = policy_for(&endpoint, &set.clients()[0], None).unwrap();
        let agent = policy_for(&endpoint, &set.clients()[1], None).unwrap();
        assert_eq!(
            (person.role, person.workspace),
            (CallerRole::Person, WorkspaceGrant::Decide)
        );
        assert_eq!(
            (agent.role, agent.workspace),
            (CallerRole::Agent, WorkspaceGrant::Write)
        );
        assert_eq!(agent.acts_for.as_deref(), Some("alpha"));
        assert_eq!(agent.caller.as_deref(), Some("reader"));
        assert!(!agent.allow_provisioning);
        assert_eq!(
            agent.database_scope,
            DatabaseScope::Own(Some("alpha_kb".into()))
        );
    }

    /// The endpoint policies the daemon builds from its flags (`mcp_policy` in
    /// `daemon.rs`): plain, plain with a figure folder, provisioning, and
    /// guided reading, which provisions with a prefix and no ingest root.
    fn endpoints() -> [(&'static str, ConnectionPolicy); 4] {
        let limits = |roots: &[&str]| hades_core::service::ProvisioningLimits {
            database_prefixes: vec!["agent_".into()],
            ingest_roots: roots.iter().map(|r| r.into()).collect(),
        };
        let mut figures = ConnectionPolicy::agent_only();
        figures.attach_roots = vec!["/srv/photos".into()];
        let mut provisioning =
            ConnectionPolicy::agent_with_provisioning(limits(&["/srv/hades-ingest"]));
        provisioning.attach_roots = vec!["/srv/hades-ingest".into()];
        let mut guided = ConnectionPolicy::agent_with_provisioning(limits(&[]));
        guided.guided_reading = true;
        [
            ("plain", ConnectionPolicy::agent_only()),
            ("figures", figures),
            ("provisioning", provisioning),
            ("guided", guided),
        ]
    }

    /// Every field of every policy a clients file can lead to (g8). Until
    /// agents hold database accounts of their own, HADES's checks on these
    /// fields are the only wall between an agent and its user's graph. The
    /// policy wanted is written out in full, so a new field has to be decided
    /// here for each kind of entry.
    #[test]
    fn every_kind_of_entry_gets_exactly_its_policy_on_every_endpoint() {
        let entry = |name: &str, tier, db: Option<&str>, user: Option<&str>, of: Option<&str>| {
            let mut entry = client(name, tier);
            entry.default_db = db.map(str::to_string);
            entry.arango_user = user.map(str::to_string);
            entry.agent_of = of.map(str::to_string);
            entry
        };
        use CallerRole::{Agent, Person, Shared};
        use ClientTier::{Provision, Read};
        let own = || DatabaseScope::Own(Some("laptop_kb".into()));
        let person = |tier| entry("laptop", tier, Some("laptop_kb"), Some("login"), None);
        for (endpoint_name, endpoint) in endpoints() {
            for (client, role, acts_for, workspace, database_scope) in [
                (
                    person(Read),
                    Person,
                    Some("laptop"),
                    WorkspaceGrant::Decide,
                    own(),
                ),
                (
                    person(Provision),
                    Person,
                    Some("laptop"),
                    WorkspaceGrant::Decide,
                    own(),
                ),
                (
                    entry("reader", Read, Some("laptop_kb"), None, Some("laptop")),
                    Agent,
                    Some("laptop"),
                    WorkspaceGrant::Write,
                    own(),
                ),
                (
                    entry("desk", Read, Some("desk_kb"), None, None),
                    Shared,
                    None,
                    WorkspaceGrant::Read,
                    DatabaseScope::Transport,
                ),
                (
                    entry("desk", Provision, None, None, None),
                    Shared,
                    None,
                    WorkspaceGrant::Read,
                    DatabaseScope::Transport,
                ),
            ] {
                let label = format!("{endpoint_name}: {client:?}");
                let provisions = client.tier == Provision;
                let got = policy_for(&endpoint, &client, None);
                if provisions && !endpoint.allow_provisioning {
                    let m = got.unwrap_err().to_string();
                    assert!(m.contains("has provisioning off"), "{label}: {m}");
                    continue;
                }
                // An account reads no shared folder of the host (g13 step 3).
                let shared = database_scope == DatabaseScope::Transport;
                let want = ConnectionPolicy {
                    guided_reading: endpoint.guided_reading,
                    max_tier: SessionKind::Agent,
                    allow_provisioning: provisions,
                    provisioning: match (provisions, shared) {
                        (true, true) => endpoint.provisioning.clone(),
                        (true, false) => hades_core::service::ProvisioningLimits {
                            ingest_roots: vec![],
                            ..endpoint.provisioning.clone()
                        },
                        (false, _) => Default::default(),
                    },
                    database_scope,
                    reserved_databases: Vec::new(),
                    attach_roots: if shared {
                        endpoint.attach_roots.clone()
                    } else {
                        vec![]
                    },
                    user_files: None,
                    closed_dir: None,
                    caller: Some(client.name.clone()),
                    role,
                    acts_for: acts_for.map(str::to_string),
                    workspace,
                };
                assert_eq!(got.unwrap(), want, "{label}");
            }
        }
    }

    /// The loader refuses these entries. `policy_for` does not lean on that:
    /// an agent is an agent whatever else its entry says (g8).
    #[test]
    fn an_agent_never_provisions_or_decides_whatever_its_entry_holds() {
        for (_, endpoint) in endpoints() {
            for tier in [ClientTier::Read, ClientTier::Provision] {
                for account in [None, Some("login".to_string())] {
                    let mut agent = client("reader", tier);
                    agent.agent_of = Some("laptop".into());
                    agent.arango_user = account;
                    let policy = policy_for(&endpoint, &agent, None).unwrap();
                    assert!(!policy.allow_provisioning, "{agent:?}");
                    assert_eq!(policy.provisioning, Default::default(), "{agent:?}");
                    assert_eq!(policy.max_tier, SessionKind::Agent);
                    assert_eq!(policy.role, CallerRole::Agent);
                    assert_eq!(policy.workspace, WorkspaceGrant::Write);
                    assert_eq!(policy.acts_for.as_deref(), Some("laptop"));
                }
            }
        }
    }

    #[test]
    fn a_client_with_no_account_reads_only() {
        for (_, endpoint) in endpoints() {
            for tier in [ClientTier::Read, ClientTier::Provision] {
                if tier == ClientTier::Provision && !endpoint.allow_provisioning {
                    continue;
                }
                let policy = policy_for(&endpoint, &client("beta", tier), None).unwrap();
                assert_eq!(
                    (policy.role, policy.workspace, policy.acts_for),
                    (CallerRole::Shared, WorkspaceGrant::Read, None)
                );
            }
        }
    }

    fn file_entry(name: &str, hash: &str, account: bool, db: Option<&str>) -> FileEntry {
        FileEntry {
            name: name.into(),
            tier: ClientTier::Read,
            token_sha256: hash.into(),
            default_db: db.map(str::to_string),
            arango_user: account.then(|| name.to_string()),
            agent_of: None,
            cert_sha256: None,
            cert_not_after: None,
        }
    }

    #[test]
    fn a_rewrite_keeps_hand_made_entries_and_loads_as_the_daemon_loads_it() {
        let (dir, path) = write(&format!(
            "# hand-made\nclients:\n{}    default_db: research_kg\n",
            entry("reader", "read", ALPHA)
        ));
        // A mode no umask gives, so a save that sets its own mode shows.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o604)).unwrap();
        let before = std::fs::metadata(&path).unwrap();
        let mut doc = ClientsDoc::load(&path).unwrap();
        doc.add(file_entry("laptop", BETA, true, Some("laptop_kb")))
            .unwrap();
        doc.save(before.gid()).unwrap();
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[0].name, "reader");
        assert_eq!(set.clients()[0].default_db.as_deref(), Some("research_kg"));
        assert_eq!(set.clients()[1].arango_user.as_deref(), Some("laptop"));
        // The file keeps its mode, and no temporary file is left.
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(after.permissions().mode(), before.permissions().mode());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    /// A rewrite that dropped `agent_of` would make the agent an ordinary
    /// client on the shared login (g8).
    #[test]
    fn a_rewrite_keeps_an_agent_an_agent() {
        let (_dir, path) = write(&with_agent(""));
        let mut doc = ClientsDoc::load(&path).unwrap();
        let before = doc.entry("reader").unwrap().clone();
        assert_eq!(doc.agent_names("alpha"), ["reader"]);
        assert!(doc.agent_names("reader").is_empty());
        doc.add(file_entry("desk", &"c".repeat(64), true, Some("desk_kb")))
            .unwrap();
        doc.save(0).unwrap();
        let after = ClientsDoc::load(&path).unwrap();
        assert_eq!(after.entry("reader"), Some(&before));
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[1].user(), Some("alpha"));
        // The two other kinds of entry get no such key.
        let body = std::fs::read_to_string(&path).unwrap();
        assert_eq!(body.matches("agent_of").count(), 1, "{body}");
    }

    #[test]
    fn names_that_yaml_reads_as_numbers_or_words_survive() {
        // Review Focus 2.
        let dir = private_folder();
        let path = dir.path().join("mcp-clients.yaml");
        let names = ["123", "true", "null", "off", "1e3", "0"];
        let mut doc = ClientsDoc::load_or_new(&path).unwrap();
        for (i, name) in names.iter().enumerate() {
            // Database names start with a letter, and may still be a YAML word.
            let db = ["no", "yes", "on", "y", "n", "inf"][i];
            doc.add(file_entry(name, &format!("{i:064x}"), true, Some(db)))
                .unwrap();
        }
        doc.save(std::fs::metadata(dir.path()).unwrap().gid())
            .unwrap();
        let set = ClientSet::load(&path).unwrap();
        let got: Vec<_> = set.clients().iter().map(|c| c.name.as_str()).collect();
        assert_eq!(got, names);
        assert_eq!(set.clients()[0].default_db.as_deref(), Some("no"));
        // Review Focus 1: a new file is exactly 0640.
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o7777,
            0o640
        );
    }

    #[test]
    fn a_new_file_takes_the_group_it_is_given() {
        // A group the test process is not in. With its own, a file that was
        // never given a group would pass too.
        let dir = private_folder();
        let path = dir.path().join("mcp-clients.yaml");
        let is_root = std::fs::metadata(dir.path()).unwrap().uid() == 0;
        let mut doc = ClientsDoc::load_or_new(&path).unwrap();
        doc.add(file_entry("laptop", ALPHA, true, Some("laptop_kb")))
            .unwrap();
        let saved = doc.save(54321);
        if is_root {
            saved.unwrap();
            assert_eq!(std::fs::metadata(&path).unwrap().gid(), 54321);
        } else {
            let m = format!("{:#}", saved.expect_err("the group was not set"));
            assert!(m.contains("mcp-clients.yaml"), "{m}");
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn a_save_that_breaks_a_load_rule_changes_nothing() {
        let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let bytes = std::fs::read(&path).unwrap();
        let mut doc = ClientsDoc::load(&path).unwrap();
        // A second entry that names the account entry's database.
        doc.add(file_entry("beta", BETA, false, Some("alpha_kb")))
            .unwrap();
        let m = format!("{:#}", doc.save(0).unwrap_err());
        assert!(m.contains("'alpha'") && m.contains("'beta'"), "{m}");
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_missing_file_is_an_empty_document_only_for_load_or_new() {
        let dir = private_folder();
        let path = dir.path().join("mcp-clients.yaml");
        let m = format!("{:#}", ClientsDoc::load(&path).unwrap_err());
        assert!(m.contains(path.to_str().unwrap()), "{m}");
        assert!(ClientsDoc::load_or_new(&path).unwrap().entries().is_empty());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn add_refuses_a_name_that_is_there() {
        let (_dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let mut doc = ClientsDoc::load(&path).unwrap();
        let before = doc.entries().to_vec();
        let m = format!(
            "{:#}",
            doc.add(file_entry("alpha", BETA, false, None)).unwrap_err()
        );
        assert!(m.contains("'alpha'") && m.contains("already"), "{m}");
        assert_eq!(doc.entries(), before);
    }

    #[test]
    fn a_change_to_a_name_that_is_not_there_is_refused() {
        let (_dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let mut doc = ClientsDoc::load(&path).unwrap();
        let before = doc.entries().to_vec();
        for error in [
            doc.remove("beta").unwrap_err(),
            doc.set_default_db("beta", Some("beta_kb")).unwrap_err(),
            doc.set_token_hash("beta", BETA).unwrap_err(),
        ] {
            let m = format!("{error:#}");
            assert!(m.contains("'beta'"), "{m}");
        }
        assert_eq!(doc.entries(), before);
        // What is not a user name may be a mis-pasted token.
        let pasted = "Pasted-S3cret-Value!";
        let m = format!("{:#}", doc.remove(pasted).unwrap_err());
        assert!(!m.contains(pasted), "{m}");
    }

    #[test]
    fn the_owner_of_a_database_is_the_entry_with_an_account() {
        let (_dir, path) = write(&format!(
            "{}{}    default_db: shared_kb\n",
            ACCOUNT.replace("{A}", ALPHA),
            entry("beta", "read", BETA)
        ));
        let doc = ClientsDoc::load(&path).unwrap();
        assert_eq!(doc.owner_of("alpha_kb"), doc.entry("alpha"));
        assert!(doc.entry("alpha").is_some());
        // An entry without an account owns nothing.
        assert_eq!(doc.owner_of("shared_kb"), None);
        assert_eq!(doc.owner_of("other_kb"), None);
    }

    #[test]
    fn the_last_entry_can_be_removed() {
        let (_dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let mut doc = ClientsDoc::load(&path).unwrap();
        assert_eq!(doc.remove("alpha").unwrap().name, "alpha");
        doc.save(0).unwrap();
        let body = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            body,
            "# MCP clients. Written by hades user. Comments are not kept.\n\
             # Format: docs/mcp-deployment.md, \"Clients and credentials\".\n\
             clients: []\n"
        );
        let m = format!("{:#}", ClientSet::load(&path).unwrap_err());
        assert!(m.contains("names no client"), "{m}");
        assert!(ClientsDoc::load(&path).unwrap().entries().is_empty());
    }

    #[test]
    fn one_entry_changes_and_the_rest_do_not() {
        let (_dir, path) = write(&format!(
            "{}{}    default_db: shared_kb\n",
            ACCOUNT.replace("{A}", ALPHA),
            entry("beta", "read", BETA)
        ));
        let mut doc = ClientsDoc::load(&path).unwrap();
        let beta = doc.entry("beta").unwrap().clone();
        let new_hash = "c".repeat(64);
        doc.set_token_hash("alpha", &new_hash).unwrap();
        doc.set_default_db("alpha", None).unwrap();
        doc.save(0).unwrap();
        let after = ClientsDoc::load(&path).unwrap();
        assert_eq!(after.entries()[0].token_sha256, new_hash);
        assert_eq!(after.entries()[0].default_db, None);
        assert_eq!(after.entry("beta"), Some(&beta));
        // A cleared default_db leaves no key: beta's is the only one.
        let body = std::fs::read_to_string(&path).unwrap();
        assert_eq!(body.matches("default_db").count(), 1, "{body}");
    }

    #[test]
    fn a_file_removed_after_the_load_is_not_written_again() {
        let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let doc = ClientsDoc::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        // A group it can set, so only the removal can refuse the save.
        let gid = std::fs::metadata(dir.path()).unwrap().gid();
        let m = format!("{:#}", doc.save(gid).unwrap_err());
        assert!(m.contains("was removed"), "{m}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_file_that_is_not_a_clients_file_is_not_repeated() {
        // `--token-file` or a password file given as `--clients-file`.
        for content in ["fake-token-s3cret", "fake-password-s3cret\n"] {
            let (_dir, path) = write(content);
            for result in [ClientsDoc::load(&path), ClientsDoc::load_or_new(&path)] {
                let error = result.unwrap_err();
                for m in [format!("{error:#}"), format!("{error:?}")] {
                    assert!(!m.contains("s3cret"), "{m}");
                    assert!(m.contains(path.to_str().unwrap()), "{m}");
                }
            }
        }
    }

    /// Obvious fakes. The first is no name of any kind. The second has the
    /// shape of a token of `hades user`, which is that of a hash too.
    const PLANTED: &str = "Planted-Fake-S3cret!";
    const PLANTED_HEX: &str = "fa4efa4efa4efa4efa4efa4efa4efa4efa4efa4efa4efa4efa4efa4efa4efa4e";

    /// Files with `planted` in one place each, and what the error must name.
    fn planted_files(planted: &str) -> Vec<(String, Vec<&'static str>)> {
        let first = entry("reader", "read", ALPHA);
        let mut files = Vec::new();
        // The bad entry is the second, so that its position is seen to count.
        let mut second = |lines: &[(&str, &str)], names: Vec<&'static str>| {
            let lines: Vec<_> = lines.iter().map(|(k, v)| format!("{k}: {v}")).collect();
            let body = format!("clients:\n{first}  - {}\n", lines.join("\n    "));
            files.push((body, names));
        };
        let good = [("name", "laptop"), ("tier", "read"), ("token_sha256", BETA)];
        let list = format!("[{planted}]");
        let mapping = format!("{{x: {planted}}}");
        let key = format!("{{{planted}: x}}");
        for field in KEYS {
            for value in [planted, &list, &mapping, &key] {
                let mut lines = good.to_vec();
                lines.retain(|(k, _)| *k != field);
                lines.push((field, value));
                let client = if field == "name" {
                    "MCP client entry 2 "
                } else {
                    "MCP client 'laptop' "
                };
                second(&lines, vec![client, field]);
            }
        }
        for unknown in [(planted, "x"), ("x-key", planted)] {
            let mut lines = good.to_vec();
            lines.push(unknown);
            let mut names = vec!["MCP client 'laptop' ", "unknown key"];
            names.extend(KEYS);
            second(&lines, names);
            // Without a name too.
            second(&lines[1..], vec!["MCP client entry 2 ", "unknown key"]);
        }
        if planted == PLANTED_HEX {
            // The other one cannot be a YAML tag.
            let tag = format!("!{planted} read");
            let lines = [good[0], ("tier", &tag), good[2]];
            second(&lines, vec!["MCP client 'laptop' ", "tier"]);
        }
        for whole in [planted, &list] {
            let body = format!("clients:\n{first}  - {whole}\n");
            files.push((body, vec!["MCP client entry 2 ", "mapping"]));
        }
        for body in [
            planted.to_string(),
            format!("clients: {planted}\n"),
            format!("clients: {{{planted}: x}}\n"),
            format!("clients:\n{first}{planted}: x\n"),
            format!("{planted}: x\n"),
            format!("clients:\n{first}    {planted}: x\n    {planted}: x\n"),
            format!("clients: [{planted}\n"),
            format!("clients: *{planted}\n"),
        ] {
            files.push((body, vec!["`clients:`"]));
        }
        files
    }

    /// Ruling 36. The clients file is where hashes are pasted, so a token in
    /// the wrong place is the likely mistake, and the errors go to the daemon's
    /// log and to the output of `hades user`.
    #[test]
    fn no_error_repeats_what_the_file_holds() {
        // All of them, so that a failure lists every place that leaks.
        let mut wrong = Vec::new();
        for planted in [PLANTED, PLANTED_HEX] {
            for (body, names) in planted_files(planted) {
                let (_dir, path) = write(&body);
                // A token of `hades user` is a well-formed hash and a
                // well-formed database name. Such a file loads, as before.
                let loads = ["token_sha256", "cert_sha256", "default_db"]
                    .iter()
                    .any(|field| body.contains(&format!(" {field}: {PLANTED_HEX}\n")));
                for (loader, result) in [
                    ("daemon", ClientSet::load(&path).map(drop)),
                    ("command", ClientsDoc::load(&path).map(drop)),
                ] {
                    let e = match result {
                        Ok(()) if loads => continue,
                        Ok(()) => {
                            wrong.push(format!("{loader} loads:\n{body}"));
                            continue;
                        }
                        Err(e) if loads => {
                            wrong.push(format!("{loader} refuses:\n{body}{e:#}"));
                            continue;
                        }
                        Err(e) => e,
                    };
                    for m in [format!("{e}"), format!("{e:#}"), format!("{e:?}")] {
                        if m.contains(planted) || m.contains("x-key") {
                            wrong.push(format!("{loader} repeats: {m}"));
                        }
                        if !names.iter().all(|name| m.contains(name))
                            || !m.contains(path.to_str().unwrap())
                        {
                            wrong.push(format!("{loader} does not name {names:?}: {m}"));
                        }
                        // That message lists every field, so it would pass above.
                        if m.contains("unknown key") && !names.contains(&"unknown key") {
                            wrong.push(format!("{loader} calls {names:?} unknown: {m}"));
                        }
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    }

    /// 43 characters, the shape of a token made as `docs/mcp-deployment.md`
    /// says. As [`PLANTED_HEX`] it is a well-formed database name.
    const PLANTED_URLSAFE: &str = "fake-planted_fake-planted_fake-planted_fake";

    /// Each way to read `path`, and every form of its error.
    fn errors_of(path: &Path) -> Vec<String> {
        [
            ClientSet::load(path).map(drop),
            ClientsDoc::load(path).map(drop),
        ]
        .into_iter()
        .flat_map(|result| {
            let e = result.expect_err("the file is refused");
            [format!("{e}"), format!("{e:#}"), format!("{e:?}")]
        })
        .collect()
    }

    /// Ruling 41. A token pasted as `default_db` passes the rule for a name, so
    /// a checked one is not repeated either.
    #[test]
    fn no_error_repeats_a_well_formed_database_name() {
        assert_eq!(PLANTED_URLSAFE.len(), 43);
        let mut wrong = Vec::new();
        for planted in [PLANTED_HEX, PLANTED_URLSAFE] {
            let owner = format!(
                "{}    arango_user: laptop\n    default_db: {planted}\n",
                entry("laptop", "read", ALPHA)
            );
            let plain = format!("{}    default_db: {planted}\n", entry("desk", "read", BETA));
            let account = format!("{plain}    arango_user: desk\n");
            // Its first character is replaced: with one more the hex would be
            // too long for a name.
            let system = format!("_{}", &planted[1..]);
            let files = [
                (format!("{owner}{plain}"), "'desk'"),
                (format!("{plain}{owner}"), "'desk'"),
                (format!("{owner}{account}"), "'desk'"),
                (owner.replace(planted, &system), "starts with '_'"),
            ];
            for (body, other) in files {
                let (_dir, path) = write(&format!("clients:\n{body}"));
                for m in errors_of(&path) {
                    if m.contains(&planted[1..]) {
                        wrong.push(format!("repeats: {m}"));
                    }
                    let names = ["MCP client 'laptop' in", path.to_str().unwrap()];
                    let names = [&names[..], &[other, "default_db"]].concat();
                    if !names.iter().all(|name| m.contains(name)) {
                        wrong.push(format!("does not name {names:?}: {m}"));
                    }
                }
            }

            // The save too.
            let (_dir, path) = write(&format!("clients:\n{owner}{}", entry("desk", "read", BETA)));
            let mut doc = ClientsDoc::load(&path).unwrap();
            doc.set_default_db("desk", Some(planted)).unwrap();
            let e = doc.save(0).unwrap_err();
            for m in [format!("{e}"), format!("{e:#}"), format!("{e:?}")] {
                if m.contains(planted) {
                    wrong.push(format!("save repeats: {m}"));
                }
            }
            // By the refusal that this is about. `{e}` alone does not show it.
            for m in [format!("{e:#}"), format!("{e:?}")] {
                if !m.contains("cannot have the same default_db") {
                    wrong.push(format!("save refuses something else: {m}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    }

    /// YAML keeps `name` and `!x name` as two keys, and the parser of an entry
    /// takes both for the same field. No single field is wrong then.
    #[test]
    fn an_entry_with_a_tagged_key_twice_is_refused_and_not_repeated() {
        for planted in [PLANTED, PLANTED_HEX, PLANTED_URLSAFE, "desk"] {
            let good = entry("laptop", "read", BETA);
            let (_dir, path) = write(&format!(
                "clients:\n{}{good}    !x name: {planted}\n",
                entry("reader", "read", ALPHA)
            ));
            let want = format!(
                "MCP client 'laptop' in {}: it is not a valid entry",
                path.display()
            );
            for forms in errors_of(&path).chunks(3) {
                let [plain, chain, debug] = forms else {
                    panic!("three forms of each error: {forms:?}");
                };
                assert!(forms.iter().all(|m| !m.contains(planted)), "{forms:?}");
                assert_eq!((plain, chain), (&want, &want));
                // With RUST_BACKTRACE set, a backtrace follows.
                assert!(debug.starts_with(&want), "{debug}");
            }
        }
    }

    /// The save runs the same loader over what it is about to write.
    #[test]
    fn a_save_that_is_refused_does_not_repeat_a_value() {
        let (_dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let mut by_hash = ClientsDoc::load(&path).unwrap();
        by_hash.set_token_hash("alpha", PLANTED).unwrap();
        let mut by_database = ClientsDoc::load(&path).unwrap();
        by_database.set_default_db("alpha", Some(PLANTED)).unwrap();
        for (doc, field) in [(by_hash, "token_sha256"), (by_database, "default_db")] {
            let e = doc.save(0).unwrap_err();
            for m in [format!("{e:#}"), format!("{e:?}")] {
                assert!(!m.contains(PLANTED), "{m}");
                assert!(m.contains("'alpha'") && m.contains(field), "{m}");
            }
        }
    }

    /// Without the parser's text the message still says what to put right.
    #[test]
    fn an_entry_that_does_not_parse_says_why() {
        for (second, want) in [
            (
                format!("tier: read\n    token_sha256: {BETA}"),
                "entry 2 in {}: it has no name, which every entry needs",
            ),
            (
                format!("name: laptop\n    token_sha256: {BETA}"),
                "'laptop' in {}: it has no tier, which every entry needs",
            ),
            (
                "name: laptop\n    tier: read".into(),
                "'laptop' in {}: it has no token_sha256, which every entry needs",
            ),
            (
                format!("name: 123\n    tier: read\n    token_sha256: {BETA}"),
                "entry 2 in {}: name must be text (a number needs quotes) of this form: 1 to 32 \
                 characters of a-z, 0-9, '-' and '_', starting with a letter or digit",
            ),
            (
                "name: laptop\n    tier: read\n    token_sha256: 8675309".into(),
                "'laptop' in {}: token_sha256 must be text (a number needs quotes) of this form: \
                 64 lowercase hex characters",
            ),
            (
                format!(
                    "name: laptop\n    tier: read\n    token_sha256: {BETA}\n    default_db: 8675309"
                ),
                "'laptop' in {}: default_db must be text (a number needs quotes) of this form: 1 \
                 to 64 characters of [A-Za-z0-9_-]",
            ),
            (
                format!(
                    "name: laptop\n    tier: read\n    token_sha256: {BETA}\n    arango_user: [desk]"
                ),
                "'laptop' in {}: arango_user must be text (a number needs quotes) of this form: 1 \
                 to 32 characters of a-z, 0-9, '-' and '_', starting with a letter or digit",
            ),
            (
                "~".into(),
                "entry 2 in {}: an entry is a mapping of keys to values, and this is none",
            ),
        ] {
            let (_dir, path) = write(&format!(
                "clients:\n{}  - {second}\n",
                entry("reader", "read", ALPHA)
            ));
            let want = want.replace("{}", path.to_str().unwrap());
            let e = ClientSet::load(&path).unwrap_err();
            assert_eq!(format!("{e:#}"), format!("MCP client {want}"));
        }
    }

    /// [`KEYS`] is what an error offers for an unknown key.
    #[test]
    fn the_keys_an_error_lists_are_those_of_an_entry() {
        let full = FileEntry {
            agent_of: Some("desk".into()),
            cert_sha256: Some(CERT_A.into()),
            cert_not_after: Some("2029-03-28".into()),
            ..file_entry("laptop", ALPHA, true, Some("laptop_kb"))
        };
        let written = serde_yaml::to_value(&full).unwrap();
        let keys = written.as_mapping().unwrap().keys();
        let keys: Vec<_> = keys.map(|k| k.as_str().unwrap()).collect();
        assert_eq!(keys, KEYS);
    }

    #[test]
    fn a_change_touches_the_named_entry_and_keeps_the_order() {
        // Four, and the second removed: with three, `swap_remove` of the
        // middle one leaves the same order as `remove`.
        let (_dir, path) = write(&format!(
            "clients:\n{}{}{}{}",
            entry("one", "read", ALPHA),
            entry("two", "read", BETA),
            entry("three", "read", &"c".repeat(64)),
            entry("four", "read", &"d".repeat(64)),
        ));
        let mut doc = ClientsDoc::load(&path).unwrap();
        let was = doc.entries().to_vec();
        assert_eq!(doc.remove("two").unwrap(), was[1]);
        assert_eq!(
            doc.entries(),
            [was[0].clone(), was[2].clone(), was[3].clone()]
        );
        let new_hash = "e".repeat(64);
        doc.set_token_hash("four", &new_hash).unwrap();
        doc.set_default_db("four", Some("four_kb")).unwrap();
        let mut four = was[3].clone();
        four.token_sha256 = new_hash;
        four.default_db = Some("four_kb".into());
        assert_eq!(doc.entries(), [was[0].clone(), was[2].clone(), four]);
    }

    #[test]
    fn a_link_put_there_after_the_load_is_not_replaced() {
        let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let doc = ClientsDoc::load(&path).unwrap();
        let moved = dir.path().join("moved.yaml");
        std::fs::rename(&path, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &path).unwrap();
        // A group it can set, so only the link can refuse the save.
        let gid = std::fs::metadata(dir.path()).unwrap().gid();
        let m = format!("{:#}", doc.save(gid).unwrap_err());
        assert!(m.contains("not a regular file"), "{m}");
        assert!(std::fs::symlink_metadata(&path).unwrap().is_symlink());
    }

    #[test]
    fn a_path_that_is_not_a_regular_file_is_refused() {
        let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let link = dir.path().join("link.yaml");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        let folder = dir.path().join("folder.yaml");
        std::fs::create_dir(&folder).unwrap();
        // A link to nothing is not a missing file either.
        let dangling = dir.path().join("dangling.yaml");
        std::os::unix::fs::symlink(dir.path().join("absent"), &dangling).unwrap();
        for bad in [&link, &folder, &dangling] {
            for result in [ClientsDoc::load(bad), ClientsDoc::load_or_new(bad)] {
                let m = format!("{:#}", result.unwrap_err());
                assert!(
                    m.contains(bad.to_str().unwrap()) && m.contains("not a regular file"),
                    "{m}"
                );
            }
        }
    }

    #[test]
    fn a_clients_file_that_another_user_owns_is_refused() {
        let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let owner = std::fs::metadata(&path).unwrap().uid();
        check_folder(&path, owner).unwrap();
        assert!(regular_file_as(&path, owner).unwrap().is_some());

        // The same two, for a command that runs as someone else. Each alone: a
        // folder of root's may hold a file of another user.
        let m = format!("{:#}", check_folder(&path, owner + 1).unwrap_err());
        assert!(
            m.contains(&format!("the folder {} of", dir.path().display())),
            "{m}"
        );
        assert!(m.contains(&format!("owned by user id {owner},")), "{m}");
        let m = format!("{:#}", regular_file_as(&path, owner + 1).unwrap_err());
        assert!(m.contains(path.to_str().unwrap()), "{m}");
        assert!(m.contains(&format!("owned by user id {owner},")), "{m}");
    }

    /// Through the public functions, so that the user they compare with is the
    /// one the command runs as. The folder `/etc` passes the check of the mode.
    #[test]
    fn a_clients_file_of_root_is_refused_when_root_does_not_run_the_command() {
        if effective_uid().unwrap() == 0 {
            // Root owns `/etc`, so there is nothing to refuse.
            return;
        }
        let path = Path::new("/etc/passwd");
        for result in [ClientsDoc::load(path), ClientsDoc::load_or_new(path)] {
            let m = format!("{:#}", result.unwrap_err());
            assert!(
                m.starts_with("the folder /etc of the MCP clients file is owned by user id 0,"),
                "{m}"
            );
            assert!(m.ends_with(": run this command as root"), "{m}");
        }
    }

    #[test]
    fn a_clients_file_that_its_group_or_others_could_write_is_refused() {
        let mode = |path: &Path, mode| {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        let (dir, path) = write(&ACCOUNT.replace("{A}", ALPHA));
        let bytes = std::fs::read(&path).unwrap();
        let absent = dir.path().join("absent.yaml");
        let doc = ClientsDoc::load(&path).unwrap();
        let new = ClientsDoc::load_or_new(&absent).unwrap();
        let gid = std::fs::metadata(dir.path()).unwrap().gid();
        let refused = |result: Result<()>, named: &Path| {
            let m = format!("{:#}", result.unwrap_err());
            assert!(
                m.contains(named.to_str().unwrap()) && m.contains("written by more than its owner"),
                "{m}"
            );
        };

        for bad in [0o660, 0o642] {
            mode(&path, bad);
            refused(ClientsDoc::load(&path).map(drop), &path);
            refused(ClientsDoc::load_or_new(&path).map(drop), &path);
            // The save looks again, and does not only trust the load's answer.
            refused(doc.save(gid), &path);
        }
        mode(&path, 0o640);

        // Whoever can write the folder can put another file under the name.
        for bad in [0o770, 0o702, 0o1777] {
            mode(dir.path(), bad);
            refused(ClientsDoc::load(&path).map(drop), dir.path());
            // Before the file is there too: the folder is where it is made.
            refused(ClientsDoc::load_or_new(&absent).map(drop), dir.path());
            refused(new.save(gid), dir.path());
        }
        mode(dir.path(), 0o755);
        doc.save(gid).unwrap();
        assert_ne!(std::fs::read(&path).unwrap(), bytes);
        assert!(!absent.exists());

        // The daemon runs as another user than the file's owner, and its loader
        // checks neither owner nor mode.
        mode(&path, 0o664);
        ClientSet::load(&path).unwrap();
    }

    const CERT_A: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    const CERT_B: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    #[test]
    fn an_entry_may_list_its_certificate() {
        let (_dir, path) = write(&format!(
            "clients:\n{}    cert_sha256: {CERT_A}\n    cert_not_after: 2029-03-28\n{}",
            entry("alpha", "read", ALPHA),
            entry("beta", "read", BETA)
        ));
        let set = ClientSet::load(&path).unwrap();
        let [alpha, beta] = set.clients() else {
            panic!("two entries, got {}", set.clients().len());
        };
        assert!(alpha.cert.is_some());
        assert_eq!(alpha.cert, CertFingerprint::parse(CERT_A));
        assert_eq!(
            alpha.cert_not_after,
            chrono::NaiveDate::from_ymd_opt(2029, 3, 28)
        );
        assert_eq!((beta.cert, beta.cert_not_after), (None, None));
    }

    #[test]
    fn a_fingerprint_in_the_wrong_form_names_its_client() {
        let colons = vec!["AB"; 32].join(":");
        assert_eq!(colons.len(), 95);
        for bad in [
            CERT_A.to_uppercase(),
            colons,
            CERT_A[..63].to_string(),
            format!("{CERT_A}c"),
            format!("{}g", &CERT_A[..63]),
            String::new(),
        ] {
            let m = load_err(&format!(
                "clients:\n{}    cert_sha256: \"{bad}\"\n",
                entry("alpha", "read", ALPHA)
            ));
            for needle in ["'alpha'", "cert_sha256", "64 lowercase hex"] {
                assert!(m.contains(needle), "{bad:?}: {needle}: {m}");
            }
        }
    }

    /// s35 meets g9: every change rewrites the whole file. A lost fingerprint
    /// would leave the entry open to its token alone, without a word.
    #[test]
    fn every_change_of_the_clients_file_keeps_a_certificate() {
        type Change = fn(&mut ClientsDoc) -> Result<()>;
        let changes: [(&str, Change); 8] = [
            ("no change", |_| Ok(())),
            ("add another", |doc| {
                doc.add(file_entry("desk", &"e".repeat(64), true, Some("desk_kb")))
            }),
            ("remove another", |doc| doc.remove("beta").map(drop)),
            ("default_db of another", |doc| {
                doc.set_default_db("beta", Some("beta_kb"))
            }),
            ("token of another", |doc| {
                doc.set_token_hash("beta", &"e".repeat(64))
            }),
            ("certificate of another", |doc| {
                let other = CertFingerprint::parse(&"e".repeat(64)).unwrap();
                doc.set_cert("beta", Some((&other, day(2030, 1, 2))))
            }),
            ("its own default_db", |doc| {
                doc.set_default_db("alpha", Some("alpha_kb"))
            }),
            ("its own token", |doc| {
                doc.set_token_hash("alpha", &"f".repeat(64))
            }),
        ];
        // The last two are numbers to YAML, so the writer must quote them.
        for cert in [
            CERT_A.to_string(),
            "7".repeat(64),
            format!("1e{}", "7".repeat(62)),
        ] {
            for (what, change) in changes {
                let (dir, path) = write(&format!(
                    "clients:\n{}    cert_sha256: '{cert}'\n    cert_not_after: 2029-03-28\n{}",
                    entry("alpha", "read", ALPHA),
                    entry("beta", "read", BETA)
                ));
                let mut doc = ClientsDoc::load(&path).unwrap();
                change(&mut doc).unwrap();
                doc.save(std::fs::metadata(dir.path()).unwrap().gid())
                    .unwrap();

                let after = ClientsDoc::load(&path).unwrap();
                assert_eq!(after.entries(), doc.entries(), "{what}");
                let alpha = after.entry("alpha").unwrap();
                assert_eq!(alpha.cert_sha256.as_deref(), Some(&cert[..]), "{what}");
                assert_eq!(alpha.cert_not_after.as_deref(), Some("2029-03-28"));

                // The daemon reads the same, and no other entry gained one that it
                // was not given.
                let set = ClientSet::load(&path).unwrap();
                let fingerprint = CertFingerprint::parse(&cert).unwrap();
                assert_eq!(set.by_cert(&fingerprint).unwrap().name, "alpha", "{what}");
                assert_eq!(set.clients()[0].cert_not_after, Some(day(2029, 3, 28)));
                let listed = 1 + usize::from(what == "certificate of another");
                let certs = set.clients().iter().filter(|c| c.cert.is_some());
                assert_eq!(certs.count(), listed, "{what}");
                let body = std::fs::read_to_string(&path).unwrap();
                assert_eq!(body.matches("cert_").count(), 2 * listed, "{what}: {body}");
            }
        }
    }

    #[test]
    fn a_certificate_is_set_with_its_date_and_cleared_with_it() {
        let (dir, path) = write(&format!("clients:\n{}", entry("alpha", "read", ALPHA)));
        let gid = std::fs::metadata(dir.path()).unwrap().gid();
        let mut doc = ClientsDoc::load(&path).unwrap();
        let cert = CertFingerprint::parse(CERT_A).unwrap();
        doc.set_cert("alpha", Some((&cert, day(2029, 3, 28))))
            .unwrap();
        doc.save(gid).unwrap();
        let set = ClientSet::load(&path).unwrap();
        let alpha = set.by_cert(&cert).unwrap();
        assert_eq!(alpha.name, "alpha");
        assert_eq!(alpha.cert_not_after, Some(day(2029, 3, 28)));

        doc.set_cert("alpha", None).unwrap();
        doc.save(gid).unwrap();
        let body = std::fs::read_to_string(&path).unwrap();
        assert!(!body.contains("cert_"), "{body}");

        let before = doc.entries().to_vec();
        let m = doc.set_cert("beta", None).unwrap_err().to_string();
        assert!(m.contains("there is no client 'beta'"), "{m}");
        assert_eq!(doc.entries(), before);
    }

    fn day(year: i32, month: u32, day: u32) -> chrono::NaiveDate {
        chrono::NaiveDate::from_ymd_opt(year, month, day).unwrap()
    }

    #[test]
    fn a_rejected_fingerprint_is_not_echoed() {
        let bad = "Pasted-S3cret-Value!";
        let m = load_err(&format!(
            "clients:\n{}    cert_sha256: '{bad}'\n",
            entry("alpha", "read", ALPHA)
        ));
        assert!(m.contains("'alpha'") && m.contains("cert_sha256"), "{m}");
        assert!(!m.contains(bad), "{m}");
    }

    #[test]
    fn two_entries_cannot_list_one_certificate() {
        let m = load_err(&format!(
            "clients:\n{}    cert_sha256: {CERT_A}\n{}    cert_sha256: {CERT_A}\n",
            entry("alpha", "read", ALPHA),
            entry("beta", "read", BETA)
        ));
        for needle in ["client 'alpha'", "MCP client 'beta' in", "cert_sha256"] {
            assert!(m.contains(needle), "{needle}: {m}");
        }
    }

    #[test]
    fn an_end_date_needs_a_certificate_and_a_real_date() {
        let alpha = entry("alpha", "read", ALPHA);
        let m = load_err(&format!(
            "clients:\n{alpha}    cert_not_after: 2029-03-28\n"
        ));
        for needle in ["'alpha'", "cert_not_after", "cert_sha256"] {
            assert!(m.contains(needle), "{needle}: {m}");
        }
        for bad in ["2029-13-01", "28-03-2029", "soon", ""] {
            let m = load_err(&format!(
                "clients:\n{alpha}    cert_sha256: {CERT_B}\n    cert_not_after: \"{bad}\"\n"
            ));
            assert!(
                m.contains("'alpha'") && m.contains("YYYY-MM-DD"),
                "{bad:?}: {m}"
            );
            assert!(bad.is_empty() || !m.contains(bad), "{bad:?}: {m}");
        }
    }

    /// g9: chrono alone takes one-digit months, leading spaces and a year of
    /// two digits. Every value is tried, so a failure lists all that got in.
    #[test]
    fn an_end_date_is_held_to_its_ten_character_form() {
        let alpha = entry("alpha", "read", ALPHA);
        let mut accepted = Vec::new();
        for bad in [
            "2029-3-8",
            // The one value here that only the length check stops.
            "2029-03-2",
            " 2029-03-28",
            "28-03-29",
            "2029-03-28T00:00:00",
            "2029-02-30",
        ] {
            let (_dir, path) = write(&format!(
                "clients:\n{alpha}    cert_sha256: {CERT_B}\n    cert_not_after: \"{bad}\"\n"
            ));
            let Err(e) = ClientSet::load(&path) else {
                accepted.push(bad);
                continue;
            };
            let m = format!("{e:#}");
            assert!(
                m.contains("'alpha'") && m.contains("YYYY-MM-DD"),
                "{bad:?}: {m}"
            );
            assert!(!m.contains(bad), "{bad:?}: {m}");
        }
        assert!(accepted.is_empty(), "accepted: {accepted:?}");
    }

    #[test]
    fn a_token_hash_and_a_fingerprint_may_be_equal_across_entries() {
        let (_dir, path) = write(&format!(
            "clients:\n{}{}    cert_sha256: {CERT_A}\n",
            entry("alpha", "read", CERT_A),
            entry("beta", "read", BETA)
        ));
        let set = ClientSet::load(&path).unwrap();
        assert_eq!(set.clients()[0].cert, None);
        assert_eq!(set.clients()[1].cert, CertFingerprint::parse(CERT_A));
    }

    /// g9: read as "lists none", a blank key would leave the entry open to its
    /// token alone while the operator believes it is pinned.
    #[test]
    fn a_certificate_key_with_no_value_is_refused() {
        let alpha = entry("alpha", "read", ALPHA);
        for blank in ["cert_sha256:", "cert_sha256: ~"] {
            let m = load_err(&format!("clients:\n{alpha}    {blank}\n"));
            for needle in ["'alpha'", "cert_sha256", "64 lowercase hex"] {
                assert!(m.contains(needle), "{blank}: {needle}: {m}");
            }
        }
        let m = load_err(&format!(
            "clients:\n{alpha}    cert_sha256: {CERT_A}\n    cert_not_after:\n"
        ));
        assert!(m.contains("'alpha'") && m.contains("YYYY-MM-DD"), "{m}");
    }

    /// g9: serde's own type error prints a scalar it rejects.
    #[test]
    fn a_certificate_value_of_another_yaml_type_is_refused_and_not_echoed() {
        let alpha = entry("alpha", "read", ALPHA);
        for bad in ["8675309", "[8675309]", "{x: 8675309}"] {
            let m = load_err(&format!("clients:\n{alpha}    cert_sha256: {bad}\n"));
            assert!(
                m.contains("'alpha'") && m.contains("64 lowercase hex"),
                "{bad}: {m}"
            );
            assert!(!m.contains("8675309"), "{bad}: {m}");
            let m = load_err(&format!(
                "clients:\n{alpha}    cert_sha256: {CERT_A}\n    cert_not_after: {bad}\n"
            ));
            assert!(
                m.contains("'alpha'") && m.contains("YYYY-MM-DD"),
                "{bad}: {m}"
            );
            assert!(!m.contains("8675309"), "{bad}: {m}");
        }
    }

    // --- an agent's own certificate (g8, g9) -------------------------------

    #[test]
    fn an_agent_entry_may_list_its_own_certificate() {
        let (_dir, path) = write(&with_agent(&format!(
            "    cert_sha256: {CERT_B}\n    cert_not_after: 2029-03-28\n"
        )));
        let set = ClientSet::load(&path).unwrap();
        let [alpha, reader] = set.clients() else {
            panic!("two entries, got {}", set.clients().len());
        };
        assert!(reader.cert.is_some());
        assert_eq!(reader.cert, CertFingerprint::parse(CERT_B));
        assert_eq!(
            reader.cert_not_after,
            chrono::NaiveDate::from_ymd_opt(2029, 3, 28)
        );
        // Its database is still its user's, and its certificate is not.
        assert_eq!(reader.user(), Some("alpha"));
        assert_eq!(reader.default_db.as_deref(), Some("alpha_kb"));
        assert_eq!((alpha.cert, alpha.cert_not_after), (None, None));
    }

    /// One certificate on both would select two entries, so it could not tell
    /// the agent from its user.
    #[test]
    fn an_agent_cannot_list_its_users_certificate() {
        let user = format!(
            "{}    cert_sha256: {CERT_A}\n",
            ACCOUNT.replace("{A}", ALPHA).replace("clients:\n", "")
        );
        let agent = format!(
            "{}    agent_of: alpha\n    cert_sha256: {CERT_A}\n",
            entry("reader", "read", BETA)
        );
        // The later entry is the one refused, whichever of the two it is.
        for (body, first, second) in [
            (format!("{user}{agent}"), "alpha", "reader"),
            (format!("{agent}{user}"), "reader", "alpha"),
        ] {
            let m = load_err(&format!("clients:\n{body}"));
            assert!(
                m.contains(&format!("MCP client '{second}' in"))
                    && m.contains(&format!(
                        "cert_sha256 is already listed by client '{first}'"
                    )),
                "{m}"
            );
            assert!(!m.contains(CERT_A), "{m}");
        }
    }
}

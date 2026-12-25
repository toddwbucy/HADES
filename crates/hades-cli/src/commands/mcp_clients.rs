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
//! ```
//!
//! The file is read once at startup and every rule here is checked then, so a
//! bad entry stops the daemon before the listener opens rather than refusing
//! one client later. A change takes effect on restart; revoking a client is
//! deleting its entry.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use hades_core::service::{ConnectionPolicy, DatabaseScope};
use sha2::{Digest, Sha256};

use super::mcp_client_certs::CertFingerprint;
use super::mcp_user_files::UserFilesRoot;

/// What a client may do. Neither reaches `Admin`: a network transport keeps
/// the agent ceiling (CLAUDE.md), so the most a credential grants is the
/// endpoint's own provisioning limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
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
    /// The certificate this client's entry lists (g9).
    pub cert: Option<CertFingerprint>,
    /// The end date the operator states for `cert` (g9). It only drives the
    /// startup warning; the certificate works past it.
    pub cert_not_after: Option<chrono::NaiveDate>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FileEntry {
    name: String,
    tier: ClientTier,
    token_sha256: String,
    #[serde(default)]
    default_db: Option<String>,
    #[serde(default)]
    arango_user: Option<String>,
    #[serde(default, deserialize_with = "present_text")]
    cert_sha256: Option<String>,
    #[serde(default, deserialize_with = "present_text")]
    cert_not_after: Option<String>,
}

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
        let file: ClientsFile = serde_yaml::from_str(&raw)
            .with_context(|| format!("MCP clients file {} is not valid", path.display()))?;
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
        for value in file.clients {
            // Parse each entry alone so an error names the client it is about.
            let label = value
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("<no name>")
                .to_string();
            let entry: FileEntry = serde_yaml::from_value(value)
                .map_err(|e| anyhow::anyhow!("MCP client '{label}' in {}: {e}", path.display()))?;
            anyhow::ensure!(
                valid_name(&entry.name),
                "MCP client '{}' in {}: a name is 1 to 32 characters of a-z, 0-9, '-' and '_', \
                 starting with a letter or digit",
                entry.name,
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
            let (cert, cert_not_after) = check_certificate(&entry, path, &mut certs)?;
            // The same name rule a call's `db` argument meets, checked here so a
            // bad entry stops startup naming its client rather than failing
            // every call that client makes (s30). Existence is not checked,
            // as for HADES_DATABASE: a missing one shows as orient's resolved
            // name with zero counts, and reads get ArangoDB's 1228.
            if let Some(db) = &entry.default_db {
                anyhow::ensure!(
                    super::mcp_server::is_valid_db_name(db),
                    "MCP client '{}' in {}: default_db '{db}' is not a database name: \
                     expected [A-Za-z0-9_-], 1 to 64 characters",
                    entry.name,
                    path.display()
                );
            }
            if let Some(account) = &entry.arango_user {
                // The operator gives the account `rw` on this database, and on
                // `_system` that grant reaches every database without an
                // explicit one (s34).
                if let Some(db) = entry.default_db.as_deref().filter(|db| db.starts_with('_')) {
                    anyhow::bail!(
                        "MCP client '{}' in {}: default_db '{db}' cannot be the database of a \
                         client with an arango_user, because names that start with '_' are \
                         ArangoDB's system databases",
                        entry.name,
                        path.display()
                    );
                }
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
                    "MCP client '{}' in {}: it has an arango_user, so client '{}' cannot also \
                     name default_db '{db}'",
                    owner.name,
                    path.display(),
                    other.name
                );
            }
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

/// The policy `client` runs under on an endpoint whose flags gave `endpoint`.
///
/// The endpoint policy is the ceiling: a client never gets more than it, and
/// the endpoint-wide settings (guided reading, attach roots) apply to every
/// client. A `provision` client on an endpoint without provisioning is an
/// error rather than a quiet `read`, so a misconfigured file stops startup
/// instead of surprising the client at its first ingest.
///
/// `files` is the folder of the users' kept copies, when the endpoint has one
/// (g13 step 2). It is closed to every client, except for the part that belongs
/// to the client's own database.
pub fn policy_for(
    endpoint: &ConnectionPolicy,
    client: &Client,
    files: Option<&UserFilesRoot>,
) -> Result<ConnectionPolicy> {
    let mut policy = match client.tier {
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
    // In both tiers (g7): an account with no database is `Own(None)`, never
    // `Transport`, which would bring the prefix rule back for it.
    if client.arango_user.is_some() {
        policy.database_scope = DatabaseScope::Own(client.default_db.clone());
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
/// entry open to its token alone, and serde's type error would print the value.
fn present_text<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error> {
    use serde::Deserialize as _;
    Ok(Some(match serde_yaml::Value::deserialize(deserializer)? {
        serde_yaml::Value::String(text) => text,
        _ => String::new(),
    }))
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

fn valid_name(name: &str) -> bool {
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
    use super::*;

    const ALPHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const BETA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn write(body: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mcp-clients.yaml");
        std::fs::write(&path, body).unwrap();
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
    fn a_name_outside_the_pattern_names_its_client() {
        for bad in ["Upper", "-lead", "has space", &"x".repeat(33)] {
            let m = load_err(&format!(
                "clients:\n{}",
                entry(&format!("'{bad}'"), "read", ALPHA)
            ));
            assert!(m.contains(bad), "{m}");
        }
    }

    #[test]
    fn an_unknown_field_names_its_client() {
        let m = load_err(&format!(
            "clients:\n  - name: extra\n    tier: read\n    token_sha256: {ALPHA}\n    admin: true\n"
        ));
        assert!(m.contains("'extra'") && m.contains("admin"), "{m}");
    }

    #[test]
    fn an_unknown_tier_names_its_client() {
        let m = load_err(&format!("clients:\n{}", entry("tiered", "admin", ALPHA)));
        assert!(m.contains("'tiered'") && m.contains("admin"), "{m}");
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
            assert!(m.contains("alpha_kb"), "{m}");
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
            assert!(m.contains("alpha_kb"), "{m}");
        }
    }

    #[test]
    fn an_account_cannot_hold_a_system_database() {
        let account = ACCOUNT
            .replace("{A}", ALPHA)
            .replace("default_db: alpha_kb", "default_db: _system");
        let m = load_err(&account);
        assert!(
            m.contains("'alpha'") && m.contains("default_db '_system'"),
            "{m}"
        );
        assert!(m.contains("system databases"), "{m}");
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
    fn an_account_client_sees_pictures_from_its_own_folder_and_the_shared_ones() {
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
            let homes = ["alpha_kb", "beta_kb"].map(|db| files.for_database(db).unwrap().home());
            assert_ne!(homes[0], homes[1]);
            for (policy, database, home) in [
                (&alpha, "alpha_kb", &homes[0]),
                (&beta, "beta_kb", &homes[1]),
            ] {
                let mut roots = endpoint.attach_roots.clone();
                roots.push(home.clone());
                assert_eq!(policy.attach_roots, roots);
                assert_eq!(policy.user_files, files.for_database(database));
                assert_eq!(policy.closed_dir.as_deref(), Some(files.dir()));
            }
            // What may be ingested stays as the tier has it.
            let plain = policy_for(&endpoint, &client("plain", tier), None).unwrap();
            assert_eq!(alpha.provisioning, plain.provisioning);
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
            for client in [plain, empty] {
                let policy = policy_for(&endpoint, &client, Some(&files)).unwrap();
                assert_eq!(policy.user_files, None);
                assert_eq!(policy.attach_roots, endpoint.attach_roots);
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
}

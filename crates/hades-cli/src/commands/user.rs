//! `hades user`: the users of the MCP endpoint, managed as root on its host
//! (g7, s35).
//!
//! It is CLI only. It talks to ArangoDB's own socket as `root` and edits the
//! clients file and the users folder, so nothing that a socket carries may
//! reach it: there is no `DaemonCommand` for any of this.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use hades_core::config::{HadesConfig, Password};
use serde_json::{Value, json};

use super::mcp_clients::{ClientTier, ClientsDoc, FileEntry, valid_name};
use super::output::{self, OutputFormat};
use super::user_add::{AddOutcome, AddRequest, Credentials, Delivered, add, refusal};
use super::user_agent::{
    AgentCmd, agent_add, agent_add_envelope, agent_remove, agent_remove_envelope,
};
use super::user_arango::{
    MARK_COLLECTION, Reach, RootArango, UserBackend, reach, refuse_proxy_socket,
};
use super::user_certs::EndpointCert;
use super::user_list::{list, list_notices};
use super::user_remove::{RemoveOutcome, remove};
use super::user_rotate::{Change, Origin, PAIR, Rotated, Rotation, may_be_locked_out};
use super::user_secrets::{ROOT_PASSWORD_ENV, root_password};
use super::user_store::{UsersDir, check_name, folder_of};
use super::user_transfer::{TransferOutcome, TransferRequest, check_names, transfer};

#[derive(Debug, clap::Subcommand)]
pub enum UserCmd {
    /// Make a user: an ArangoDB account, its private database (`--db`), a
    /// password file, a token file or an identity folder, and an entry in the
    /// clients file.
    ///
    /// A run that stopped is finished by the same command. An account or a
    /// database that this command did not make is never taken over.
    Add(AddArgs),

    /// Give a user's database (`--db`) to another user, who holds none.
    ///
    /// The old owner loses its access first, and keeps its account and its
    /// client entry. A run that stopped is finished by the same command. A
    /// database that this command did not make is never moved.
    Transfer(TransferArgs),

    /// Delete a user's ArangoDB account, password file and client entry, and the
    /// entries of its agents. Its database stays, without an owner, until
    /// `transfer` gives it to one.
    ///
    /// This also clears a `user add` that stopped. What that setup cannot be
    /// shown to have made is named and left.
    Remove(RemoveArgs),

    /// Give a user a new ArangoDB password, new credentials for the endpoint, or
    /// both. The credentials are a bearer token, or a token and a client
    /// certificate.
    ///
    /// The old password stops working at once, the old credentials when the
    /// daemon restarts. A run that stopped is finished by the same command.
    ///
    /// An agent gets new credentials the same way, and has no password. Those of
    /// a user's agents are not changed with the user's: rotate each agent too.
    Rotate(RotateArgs),

    /// Show every user with its account and its database, and what differs from
    /// what ArangoDB holds.
    ///
    /// It changes nothing. It opens no database but the users' own.
    List(ListArgs),

    /// Make or remove an agent of a user: a client of its own, that reads its
    /// user's database and writes workspaces in it.
    #[command(subcommand)]
    Agent(AgentCmd),
}

/// What every subcommand takes.
#[derive(Debug, clap::Args)]
pub struct UserArgs {
    /// The clients file of the MCP endpoint, as the daemon's --mcp-clients-file.
    #[arg(long, env = "HADES_MCP_CLIENTS_FILE")]
    pub clients_file: PathBuf,

    /// The folder of ArangoDB password files, as the daemon's --mcp-users-dir.
    #[arg(long, env = "HADES_MCP_USERS_DIR")]
    pub users_dir: PathBuf,

    /// ArangoDB's own socket. Any other that the config names as a route is
    /// refused, because it may be a proxy's.
    #[arg(long, default_value = hades_core::db::DIRECT_SOCKET)]
    pub arango_socket: PathBuf,

    /// File with the ArangoDB root password, mode 0600. Without it the password
    /// comes from ARANGO_ROOT_PASSWORD.
    #[arg(long)]
    pub root_password_file: Option<PathBuf>,

    /// The ArangoDB account that the daemon itself uses. It is shut out of
    /// every user's database.
    #[arg(long, default_value = "hades")]
    pub service_account: String,

    /// The endpoint's own certificate, as the daemon's --mcp-tls-cert. An identity
    /// folder gets a copy of it. Without --identity-dir it is not read.
    #[arg(long, env = "HADES_MCP_TLS_CERT")]
    pub endpoint_cert: Option<PathBuf>,

    /// Exists only to be refused. A `Password`, so no debug print shows it.
    #[arg(long, hide = true)]
    pub root_password: Option<Password>,
}

#[derive(Debug, clap::Args)]
#[command(group = clap::ArgGroup::new("credentials")
    .required(true)
    .args(["token_file", "identity_dir"]))]
pub struct AddArgs {
    /// The user's name, which is also its client name and its ArangoDB account.
    pub name: String,

    /// Where the user's new bearer token is written, mode 0600. The file must
    /// not exist.
    #[arg(long)]
    pub token_file: Option<PathBuf>,

    /// Where the user's identity folder is made, mode 0700: a new token, a new
    /// client certificate with its key, and the endpoint's certificate. The
    /// folder must not exist. The one it goes in must exist, and only the user
    /// who runs this command may be able to write there.
    #[arg(long)]
    pub identity_dir: Option<PathBuf>,

    /// What the user may do over MCP.
    #[arg(long, value_enum, default_value = "read")]
    pub tier: ClientTier,

    /// Schema file for the database. Default: the built-in schema for code.
    #[arg(long)]
    pub schema: Option<PathBuf>,

    #[command(flatten)]
    pub common: UserArgs,
}

#[derive(Debug, clap::Args)]
pub struct TransferArgs {
    /// The user who gets the database.
    #[arg(long)]
    pub to: String,

    /// Make the new owner in this run.
    #[arg(long, requires = "token_file")]
    pub new: bool,

    /// With --new: where the new user's bearer token is written, mode 0600. The
    /// file must not exist.
    #[arg(long, requires = "new")]
    pub token_file: Option<PathBuf>,

    /// With --new: what the new user may do over MCP.
    #[arg(long, value_enum, default_value = "read", requires = "new")]
    pub tier: ClientTier,

    #[command(flatten)]
    pub common: UserArgs,
}

#[derive(Debug, clap::Args)]
pub struct RemoveArgs {
    pub name: String,

    /// Without this nothing is removed.
    #[arg(short = 'y', long)]
    pub force: bool,

    #[command(flatten)]
    pub common: UserArgs,
}

#[derive(Debug, clap::Args)]
#[command(group(
    clap::ArgGroup::new("what")
        .required(true)
        .multiple(true)
        .args(["password", "token_file", "identity_dir"])
))]
pub struct RotateArgs {
    pub name: String,

    /// Make a new ArangoDB password.
    #[arg(long)]
    pub password: bool,

    /// Make a new bearer token, and write it to this file, mode 0600. The file
    /// must not exist. Refused for a user whose entry lists a certificate.
    #[arg(long)]
    pub token_file: Option<PathBuf>,

    /// Make a new bearer token and a new client certificate with its key, in
    /// this new folder, mode 0700, with the endpoint's certificate. The rules
    /// are those of `user add --identity-dir`.
    #[arg(long, conflicts_with = "token_file")]
    pub identity_dir: Option<PathBuf>,

    #[command(flatten)]
    pub common: UserArgs,
}

#[derive(Debug, clap::Args)]
pub struct ListArgs {
    /// Show what the files say and ask ArangoDB nothing. It needs no root
    /// password.
    #[arg(long)]
    pub files_only: bool,

    #[command(flatten)]
    pub common: UserArgs,
}

/// Whether `name` may be the account of a user. The one rule for an entry of
/// the clients file, for a setup record and for `--to`: `root`, the daemon's own
/// account and the shared `service` account are never deleted, and never get a
/// user's grants (s35).
pub(crate) fn may_be_a_users_account(name: &str, service: &str) -> bool {
    valid_name(name) && !["root", "hades", service].contains(&name)
}

/// Why a command that acts on a user refuses `entry`: it is an agent's. `None`
/// for any other entry (g8).
pub(crate) fn acts_on_a_user(entry: &FileEntry) -> Option<String> {
    let user = entry.agent_of.as_ref()?;
    let name = &entry.name;
    Some(format!(
        "'{name}' is an agent of '{user}', and this command acts on a user"
    ))
}

/// Refuse a clients file in which an account is not its user's own: these
/// commands delete accounts, change their grants and give them new passwords
/// (s35). The daemon's loader refuses most of this too. It does not know
/// --service-account.
///
/// Not only a method of [`Admin`]: `rotate` asks before there is a login.
pub(crate) fn check_entries(doc: &ClientsDoc, clients_file: &Path, service: &str) -> Result<()> {
    let file = clients_file.display();
    let accounts = || {
        let entries = doc.entries().iter();
        entries.filter_map(|e| Some((&e.name, e.arango_user.as_ref()?)))
    };
    for (name, account) in accounts() {
        // The account is not repeated: a password may have been pasted.
        ensure!(
            may_be_a_users_account(account, service),
            "the arango_user of client '{name}' in {file} is not an account of its own: it is \
             not a user name, or it is root or a shared account"
        );
        ensure!(
            accounts().filter(|(_, other)| *other == account).count() == 1,
            "the arango_user of client '{name}' in {file} is also that of another client"
        );
    }
    Ok(())
}

/// What `add`, `transfer` and `remove` work with. Holding one holds the lock of the users
/// folder.
pub(crate) struct Admin<'a, B: UserBackend> {
    pub arango: &'a B,
    pub users: UsersDir,
    pub clients_file: PathBuf,
    pub service_account: String,
}

impl<B: UserBackend> Admin<'_, B> {
    /// [`check_entries`] with this command's file and shared account.
    pub(crate) fn check_entries(&self, doc: &ClientsDoc) -> Result<()> {
        check_entries(doc, &self.clients_file, &self.service_account)
    }

    /// The accounts of the users in `doc` that reach `database`, and through
    /// which grant, without the users in `keep`.
    ///
    /// A transfer that stopped before the mark leaves its target with `rw`.
    /// When the database then goes elsewhere, no file says so any more, and
    /// only the grants show it. A `ro` or `rw` on `*` or on `_system` opens the
    /// database too, and an explicit `none` there is what closes it (s35).
    pub(crate) async fn others_with_access(
        &self,
        doc: &ClientsDoc,
        database: &str,
        keep: &[&str],
    ) -> Result<Vec<(String, Reach)>> {
        let mut found = Vec::new();
        for entry in doc.entries() {
            if let Some(account) = &entry.arango_user
                && !keep.contains(&entry.name.as_str())
                && self.arango.account_exists(account).await?
            {
                let grants = self.arango.explicit_grants(account).await?;
                if let Some(reach) = reach(&grants, database) {
                    found.push((account.clone(), reach));
                }
            }
        }
        Ok(found)
    }
}

/// Run one subcommand. `database` is `--db` as it was typed: a database is made
/// or moved under that name, so one that only HADES_DATABASE names is not taken
/// (s35).
pub async fn run(
    config: &HadesConfig,
    command: UserCmd,
    database: Option<&str>,
    format: &str,
) -> Result<()> {
    let format = OutputFormat::parse(format)?;
    match command {
        UserCmd::Add(args) => {
            let common = &args.common;
            check_common(config, common)?;
            // Before the users folder is opened, so a mistyped name touches nothing.
            let database = database.context(
                "user add needs --db <database>, the database to make for this user. \
                 HADES_DATABASE is not used here",
            )?;
            let request = AddRequest::new(
                &args.name,
                Some(database),
                args.tier,
                args.schema.as_deref(),
                credentials(
                    args.token_file.as_deref(),
                    args.identity_dir.as_deref(),
                    common,
                )?
                .context("user add needs --token-file or --identity-dir")?,
                &common.service_account,
            )?;
            let (users, arango) = open(config, common).await?;
            let admin = admin(&arango, users, common);
            let result = add(&admin, &request).await;
            let (success, report) = add_envelope(&admin, &request, &result);
            output::print_output_with_success("user.add", report, &format, success);
            let outcome = result?;
            eprintln!("Restart the daemon to load client '{}'.", request.name);
            if matches!(outcome.delivered, Delivered::EntryKept { .. }) {
                eprintln!("{}", entry_kept_notice(&request.name));
            }
            if let Some(notice) = token_only_notice(&common.clients_file, &request.name) {
                eprintln!("{notice}");
            }
            Ok(())
        }
        UserCmd::Transfer(args) => {
            let common = &args.common;
            check_common(config, common)?;
            let database = database.context(
                "user transfer needs --db <database>, the database to move. HADES_DATABASE is \
                 not used here",
            )?;
            // Here too, and not only in `transfer`: the report of a run repeats
            // both, and a secret may have been pasted there (s35).
            check_names(database, &args.to, &common.service_account)?;
            let new_user = match &args.token_file {
                Some(token_file) if args.new => Some(AddRequest::new(
                    &args.to,
                    None,
                    args.tier,
                    None,
                    Credentials::TokenFile(token_file.clone()),
                    &common.service_account,
                )?),
                _ => None,
            };
            let request = TransferRequest {
                database: database.into(),
                to: args.to.clone(),
                new_user,
            };
            let (users, arango) = open(config, common).await?;
            let result = transfer(&admin(&arango, users, common), &request).await;
            let (success, report) = transfer_envelope(&request, &result);
            output::print_output_with_success("user.transfer", report, &format, success);
            let outcome = result?;
            eprintln!("Restart the daemon to load the new owner of '{database}'.");
            for notice in transfer_notices(&request, &outcome) {
                eprintln!("{notice}");
            }
            if outcome.entry_kept {
                eprintln!("{}", entry_kept_notice(&args.to));
            }
            // Not only when this run made the user: one that stopped after it
            // made the user did not say it.
            if args.new
                && let Some(notice) = token_only_notice(&common.clients_file, &args.to)
            {
                eprintln!("{notice}");
            }
            Ok(())
        }
        UserCmd::Remove(args) => {
            let common = &args.common;
            check_common(config, common)?;
            check_force(&args)?;
            let (users, arango) = open(config, common).await?;
            let result = remove(&admin(&arango, users, common), &args.name).await;
            let (success, report) = remove_envelope(&args.name, &result);
            output::print_output_with_success("user.remove", report, &format, success);
            for notice in remove_notices(&args.name, &result?) {
                eprintln!("{notice}");
            }
            Ok(())
        }
        UserCmd::Rotate(args) => {
            let common = &args.common;
            check_common(config, common)?;
            let credentials = check_rotate(&args)?;
            let users = UsersDir::open(&common.users_dir)?;
            let token_file = args.token_file.as_deref();
            let mut rotated = Rotated::default();
            let result = async {
                let (file, service) = (&common.clients_file, &common.service_account);
                // Before the login, so that a refusal sends no request at all.
                let mut rotation = Rotation::check(
                    &users,
                    file,
                    service,
                    &args.name,
                    args.password,
                    credentials.as_ref(),
                )?;
                // The credentials alone need no ArangoDB, and so no root password.
                let arango = if args.password {
                    Some(connect(config, common).await?)
                } else {
                    None
                };
                rotation.run(arango.as_ref(), &mut rotated).await
            }
            .await;
            let (success, report) = rotate_envelope(&args.name, token_file, &rotated, &result);
            output::print_output_with_success("user.rotate", report, &format, success);
            // After a stop too: the password may be new already.
            for notice in rotate_notices(&args.name, &rotated) {
                eprintln!("{notice}");
            }
            if rotated.token == Change::Yes
                && let Some(notice) = token_only_notice(&common.clients_file, &args.name)
            {
                eprintln!("{notice}");
            }
            result
        }
        UserCmd::List(args) => {
            let common = &args.common;
            check_common(config, common)?;
            check_list(&args, std::env::var_os(ROOT_PASSWORD_ENV).is_some())?;
            // No lock: it changes nothing, and must work beside a command that
            // does.
            let users = UsersDir::read_only(&common.users_dir)?;
            let arango = if args.files_only {
                None
            } else {
                Some(connect(config, common).await?)
            };
            let (file, service) = (&common.clients_file, &common.service_account);
            let today = chrono::Utc::now().date_naive();
            let result = list(arango.as_ref(), &users, file, service, today).await;
            let (success, report) = list_envelope(&result);
            let notices = list_notices(&report);
            output::print_output_with_success("user.list", report, &format, success);
            for notice in notices {
                eprintln!("{notice}");
            }
            result?;
            ensure!(
                success,
                "something is not as it must be: see `differs` and `problems` in the report"
            );
            Ok(())
        }
        UserCmd::Agent(AgentCmd::Add(args)) => {
            let (common, name, user) = (&args.common, &args.name, &args.of);
            check_common(config, common)?;
            // Before the report repeats them.
            check_name(name)?;
            check_name(user)?;
            let credentials = credentials(
                args.token_file.as_deref(),
                args.identity_dir.as_deref(),
                common,
            )?
            .context("user agent add needs --token-file or --identity-dir")?;
            let users = UsersDir::open(&common.users_dir)?;
            let (file, service) = (&common.clients_file, &common.service_account);
            let result = agent_add(&users, file, service, name, user, &credentials);
            let (success, report) = agent_add_envelope(name, user, file, &result);
            output::print_output_with_success("user.agent.add", report, &format, success);
            result?;
            eprintln!("Restart the daemon to load client '{name}'.");
            if let Some(notice) = token_only_notice(file, name) {
                eprintln!("{notice}");
            }
            Ok(())
        }
        UserCmd::Agent(AgentCmd::Remove(args)) => {
            let (common, name) = (&args.common, &args.name);
            check_common(config, common)?;
            check_name(name)?;
            let users = UsersDir::open(&common.users_dir)?;
            let result = agent_remove(&users, &common.clients_file, name);
            let (success, report) = agent_remove_envelope(name, &result);
            output::print_output_with_success("user.agent.remove", report, &format, success);
            result?;
            eprintln!(
                "Restart the daemon. Until then the token of '{name}' still works. The token \
                 file or the identity folder that this agent was given can be deleted."
            );
            Ok(())
        }
    }
}

/// Take the lock of the users folder, then log in.
async fn open(config: &HadesConfig, args: &UserArgs) -> Result<(UsersDir, RootArango)> {
    let users = UsersDir::open(&args.users_dir)?;
    Ok((users, connect(config, args).await?))
}

fn admin<'a>(arango: &'a RootArango, users: UsersDir, args: &UserArgs) -> Admin<'a, RootArango> {
    Admin {
        arango,
        users,
        clients_file: args.clients_file.clone(),
        service_account: args.service_account.clone(),
    }
}

fn check_force(args: &RemoveArgs) -> Result<()> {
    check_name(&args.name)?;
    ensure!(
        args.force,
        "refusing to remove user '{}' without --force (-y). Its ArangoDB account, password file \
         and client entry are deleted. Its database stays.",
        args.name
    );
    Ok(())
}

/// How the new secrets are handed over, or `None` without either flag. The
/// endpoint's certificate is read here, before the users folder is opened, so a
/// wrong path touches nothing.
fn credentials(
    token_file: Option<&Path>,
    identity_dir: Option<&Path>,
    common: &UserArgs,
) -> Result<Option<Credentials>> {
    let Some(dir) = identity_dir else {
        return Ok(token_file.map(|path| Credentials::TokenFile(path.into())));
    };
    let endpoint_cert = common.endpoint_cert.as_deref().context(
        "--identity-dir needs the endpoint's certificate to copy: give --endpoint-cert or \
         HADES_MCP_TLS_CERT",
    )?;
    Ok(Some(Credentials::IdentityDir {
        dir: dir.into(),
        endpoint_cert: EndpointCert::read(endpoint_cert)?,
        today: chrono::Utc::now().date_naive(),
    }))
}

/// Before the users folder is opened, and before any report repeats the name.
fn check_rotate(args: &RotateArgs) -> Result<Option<Credentials>> {
    check_name(&args.name).map_err(|e| refusal(format!("{e:#}")))?;
    if let Some(folder) = args.token_file.as_deref().map(folder_of) {
        // With both to change, the password would be new already when the token
        // file could not be made.
        ensure!(
            folder.is_dir(),
            refusal(format!(
                "the folder {} of the token file does not exist",
                folder.display()
            ))
        );
    }
    credentials(
        args.token_file.as_deref(),
        args.identity_dir.as_deref(),
        &args.common,
    )
    .map_err(|e| refusal(format!("{e:#}")))
}

/// `env_is_set`: whether the environment holds a root password. A parameter so
/// that no test changes the process environment.
fn check_list(args: &ListArgs, env_is_set: bool) -> Result<()> {
    ensure!(
        args.files_only || env_is_set || args.common.root_password_file.is_some(),
        refusal(format!(
            "user list checks the grants as the ArangoDB root user. Give {ROOT_PASSWORD_ENV} or \
             --root-password-file, or --files-only for the files alone"
        ))
    );
    Ok(())
}

/// The refusals that need nothing but the arguments and the config.
fn check_common(config: &HadesConfig, args: &UserArgs) -> Result<()> {
    ensure!(
        args.root_password.is_none(),
        "a password on the command line is refused: it is in the shell history and in the \
         process list. Give {ROOT_PASSWORD_ENV} or --root-password-file, and change the password \
         that was typed"
    );
    // Its grant on each user's database is set to `none`. With `root` there,
    // that would take the server's own administrator out (s35).
    ensure!(
        valid_name(&args.service_account) && args.service_account != "root",
        "--service-account does not name a shared account: it is 1 to 32 characters of a-z, \
         0-9, '-' and '_', starting with a letter or digit, and never root"
    );
    refuse_proxy_socket(config, &args.arango_socket)
}

async fn connect(config: &HadesConfig, args: &UserArgs) -> Result<RootArango> {
    // `.ok()`: the error for a value that is not Unicode prints the value.
    let from_env = std::env::var(ROOT_PASSWORD_ENV).ok();
    let password = root_password(args.root_password_file.as_deref(), from_env)?;
    RootArango::connect(config, &args.arango_socket, password).await
}

/// The token file, the identity folder, and the fingerprint and end date of the
/// certificate, as the reports of `user add` and `user agent add` show them.
pub(crate) fn delivery(
    delivered: &Delivered,
) -> (Option<String>, Option<String>, Option<&str>, Option<&str>) {
    let shown = |path: &Path| Some(path.display().to_string());
    match delivered {
        Delivered::TokenFile(path) => (shown(path), None, None, None),
        Delivered::IdentityDir {
            dir,
            cert_sha256,
            cert_not_after,
        } => (None, shown(dir), Some(cert_sha256), Some(cert_not_after)),
        // The entry's own, so that the report agrees with the file.
        Delivered::EntryKept {
            cert_sha256,
            cert_not_after,
        } => (
            None,
            None,
            cert_sha256.as_deref(),
            cert_not_after.as_deref(),
        ),
    }
}

/// The `success` and the data of the `user.add` envelope. It names files and
/// holds no secret.
///
/// A failure has one too: a stopped setup leaves things behind, so a script
/// that reads only stdout must see that it stopped (s35).
fn add_envelope<B: UserBackend>(
    admin: &Admin<'_, B>,
    request: &AddRequest,
    result: &Result<AddOutcome>,
) -> (bool, Value) {
    let shown = |path: &Path| path.display().to_string();
    let report = match result {
        Ok(outcome) => {
            let (token_file, identity_dir, cert, not_after) = delivery(&outcome.delivered);
            json!({
                "name": request.name,
                "arango_user": request.name,
                "database": request.database,
                "tier": request.tier,
                // The database is closed to this one, so the operator can see that
                // it is the account the daemon uses.
                "service_account": admin.service_account,
                "clients_file": shown(&admin.clients_file),
                "password_file": shown(&outcome.password_file),
                "token_file": token_file,
                "identity_dir": identity_dir,
                "cert_sha256": cert,
                "cert_not_after": not_after,
                "resumed": outcome.resumed,
                // The daemon reads the clients file only when it starts.
                "restart_required": true,
            })
        }
        Err(e) => json!({
            "name": request.name,
            "database": request.database,
            "error": format!("{e:#}"),
        }),
    };
    (result.is_ok(), report)
}

/// What is said after a command that made the user `name` with a token alone.
/// `None` when the entry lists a certificate (g9).
///
/// The entry is read back, because `transfer --new` may have found a user that
/// was there. A file that cannot be read gives no notice: the command is done.
fn token_only_notice(clients_file: &Path, name: &str) -> Option<String> {
    let doc = ClientsDoc::load(clients_file).ok()?;
    doc.entry(name)?.cert_sha256.is_none().then(|| {
        format!(
            "Client '{name}' lists no certificate. A daemon that requires client certificates \
             (--mcp-require-client-certs) refuses to start with this entry. A certificate is \
             given by: hades user rotate {name} --identity-dir <folder>"
        )
    })
}

/// What is said when a setup was finished around an entry whose certificate was
/// changed by hand. The path that the operator gave holds nothing new (g9).
fn entry_kept_notice(name: &str) -> String {
    format!(
        "The certificate of client '{name}' in the clients file was changed by hand after an \
         earlier run saved the entry. The entry was left as it is, and no token and no \
         certificate was made. A new pair is made by: hades user rotate {name} --identity-dir \
         <folder>"
    )
}

/// As [`add_envelope`], for `user.transfer`.
fn transfer_envelope(request: &TransferRequest, result: &Result<TransferOutcome>) -> (bool, Value) {
    let report = match result {
        Ok(outcome) => json!({
            "database": request.database,
            "from": outcome.from,
            "to": request.to,
            "made_user": outcome.made_user,
            "changed": outcome.changed,
            "agents_without_database": outcome.agents_without_database,
            "agents_with_access": outcome.agents_with_access,
            // Without a change too: a run that stopped after it saved the
            // clients file did not say it.
            "restart_required": true,
        }),
        Err(e) => json!({
            "database": request.database,
            "to": request.to,
            "error": format!("{e:#}"),
        }),
    };
    (result.is_ok(), report)
}

/// What a finished `user transfer` says of the agents of both users: the move
/// changed what each of them reaches (g8).
fn transfer_notices(request: &TransferRequest, outcome: &TransferOutcome) -> Vec<String> {
    let (database, to) = (&request.database, &request.to);
    let mut notices = Vec::new();
    if let Some(from) = &outcome.from {
        for agent in &outcome.agents_without_database {
            notices.push(format!(
                "Agent '{agent}' of '{from}' keeps its entry and its token, and holds no database \
                 now, as '{from}' holds none. It would reach the next database that '{from}' \
                 gets. To end it: hades user agent remove {agent}"
            ));
        }
    }
    for agent in &outcome.agents_with_access {
        notices.push(format!(
            "Agent '{agent}' of '{to}' reads database '{database}' from the restart on, and writes \
             workspaces in it."
        ));
    }
    notices
}

/// As [`add_envelope`], for `user.remove`.
fn remove_envelope(name: &str, result: &Result<RemoveOutcome>) -> (bool, Value) {
    let report = match result {
        Ok(outcome) => json!({
            "name": name,
            "account_deleted": outcome.account_deleted,
            "database_left": outcome.database_left,
            "unreadable_mark": outcome.unreadable_mark,
            "mark_not_written": outcome.mark_not_written,
            "mark_write_unknown": outcome.mark_write_unknown,
            "named_by_no_file": outcome.named_by_no_file,
            "left_for_the_operator": outcome.left(),
            "agents_removed": outcome.agents_removed,
            "clients_left": outcome.clients_left,
            "restart_required": true,
        }),
        Err(e) => json!({ "name": name, "error": format!("{e:#}") }),
    };
    (result.is_ok(), report)
}

/// What a finished `user remove` says on stderr.
fn remove_notices(name: &str, outcome: &RemoveOutcome) -> Vec<String> {
    let mut notices = Vec::new();
    if let Some(database) = &outcome.unreadable_mark {
        notices.push(format!(
            "The mark of database '{database}' could not be read as one of this command's. It was \
             not changed, and `hades user transfer` does not move the database."
        ));
    }
    if let Some(database) = &outcome.mark_not_written {
        notices.push(format!(
            "The mark of database '{database}' still names '{name}' as its owner, because \
             ArangoDB refused the write. `hades user transfer` can move the database after root \
             has repaired the collection {MARK_COLLECTION} there, so that it takes writes again."
        ));
    }
    if let Some(database) = &outcome.mark_write_unknown {
        notices.push(format!(
            "The mark of database '{database}' may still name '{name}' as its owner: ArangoDB \
             answered the write with a server error, so it is not known whether it was stored. \
             `hades user transfer` can move the database in both cases. If it stops at the mark \
             too, root has to repair the collection {MARK_COLLECTION} there first."
        ));
    }
    if let Some(database) = &outcome.named_by_no_file {
        let mark = if outcome.unreadable_mark.is_some() {
            " Repairing its mark alone does not change that."
        } else {
            ""
        };
        notices.push(format!(
            "No file of this command names database '{database}' any more, so `hades user \
             transfer` does not open it.{mark}"
        ));
    }
    for left in &outcome.left_for_the_operator {
        notices.push(format!(
            "Left as it is: {}. {}. Check it by hand.",
            left.what, left.why
        ));
    }
    // The record of a setup does not hold the path of either.
    notices.push(format!(
        "Restart the daemon, and it no longer knows client '{name}'. The token file or the \
         identity folder that this user was given can be deleted."
    ));
    for agent in &outcome.agents_removed {
        notices.push(format!(
            "Client '{agent}' was an agent of '{name}', and its entry is removed too. Its token \
             file or identity folder can be deleted."
        ));
    }
    if outcome.clients_left == 0 {
        notices.push(
            "The clients file names no client now. The daemon will not start until one is added."
                .into(),
        );
    }
    notices
}

/// As [`add_envelope`], for `user.rotate`. A run that stopped may have changed
/// one of the two. Its report says so, or that it is not known.
pub(crate) fn rotate_envelope(
    name: &str,
    token_file: Option<&Path>,
    rotated: &Rotated,
    result: &Result<()>,
) -> (bool, Value) {
    // Null until a certificate is there, so that no report names a folder that
    // this command did not make.
    let identity = rotated.identity.as_ref();
    let mut report = json!({
        "name": name,
        "password_rotated": rotated.password.shown(),
        "token_rotated": rotated.token.shown(),
        // Only beside new credentials of the user: these did not change with them.
        "agents_unchanged": if rotated.token == Change::No {
            &[][..]
        } else {
            &rotated.agents[..]
        },
        "token_file": token_file.map(|path| path.display().to_string()),
        "identity_dir": identity.map(|made| made.dir.display().to_string()),
        "cert_sha256": identity.map(|made| &made.cert_sha256),
        "cert_not_after": identity.map(|made| &made.cert_not_after),
        // The certificate and token are those of an earlier run that stopped.
        "resumed": identity.is_some_and(|made| made.origin != Origin::New),
        "restart_required": rotated.password != Change::No || rotated.token != Change::No,
    });
    if let Err(e) = result {
        report["error"] = json!(format!("{e:#}"));
    }
    (result.is_ok(), report)
}

/// What `user rotate` says on stderr about the daemon, which still holds what it
/// read when it started.
pub(crate) fn rotate_notices(name: &str, rotated: &Rotated) -> Vec<String> {
    let mut notices = Vec::new();
    match rotated.password {
        Change::No => {}
        Change::Yes => notices.push(format!(
            "Restart the daemon. Until then it logs in with the old password, and calls from \
             '{name}' fail."
        )),
        Change::Unknown => notices.push(may_be_locked_out(name, "password") + "."),
    }
    if rotated.password != Change::No && !rotated.agents.is_empty() {
        notices.push(format!(
            "The same holds for the agents of '{name}', whose calls log in with that password: \
             '{}'.",
            rotated.agents.join("', '")
        ));
    }
    let identity = rotated.identity.as_ref();
    if let Some(made) = identity.filter(|made| made.origin != Origin::New) {
        notices.push(format!(
            "The certificate and token in {} were made by an earlier run of this command that \
             stopped. This run made no new ones.",
            made.dir.display()
        ));
    }
    match (rotated.token, identity) {
        (Change::No, _) => {}
        (Change::Yes, None) => notices.push(format!(
            "Restart the daemon. Until then the old token of '{name}' works, and the new one does \
             not."
        )),
        // The daemon may have restarted since that run, so nothing is said of
        // what it accepts now.
        (Change::Yes, Some(made)) if made.origin == Origin::InForce => notices.push(format!(
            "That run had put them in the clients file. If the daemon has not restarted since, \
             restart it: until then it refuses them for '{name}'."
        )),
        (Change::Yes, Some(made)) if made.had_cert => notices.push(format!(
            "Restart the daemon. Until then it accepts the old certificate and token of '{name}', \
             and refuses the new ones."
        )),
        (Change::Yes, Some(_)) => notices.push(format!(
            "Restart the daemon. Until then it accepts the old token of '{name}' without a \
             certificate, and refuses the new certificate and token."
        )),
        (Change::Unknown, None) => notices.push(may_be_locked_out(name, "token") + "."),
        (Change::Unknown, Some(_)) => notices.push(may_be_locked_out(name, PAIR) + "."),
    }
    if rotated.token != Change::No && !rotated.agents.is_empty() {
        notices.push(format!(
            "The logins of the agents of '{name}' are their own. They were not changed and stay \
             valid: '{}'. `hades user rotate <agent>` renews one, and `hades user agent \
             remove <agent>` ends it.",
            rotated.agents.join("', '")
        ));
    }
    notices
}

/// As [`add_envelope`], for `user.list`. It fails also when the listing is
/// complete and shows that something is wrong.
fn list_envelope(result: &Result<(Value, bool)>) -> (bool, Value) {
    match result {
        Ok((data, ok)) => (*ok, data.clone()),
        Err(e) => (false, json!({ "error": format!("{e:#}") })),
    }
}

/// What the tests of every subcommand run on (s35).
#[cfg(test)]
pub(crate) mod testing {
    use std::ops::Deref;
    use std::os::unix::fs::PermissionsExt;

    use chrono::NaiveDate;
    use hades_core::test_support::AuthServer;

    use super::*;
    use crate::commands::mcp_accounts::AccountSet;
    use crate::commands::mcp_clients::{ClientSet, ClientsDoc, FileEntry};
    use crate::commands::user_add::{AddOutcome, Credentials};
    use crate::commands::user_arango::testing::{Counted, FakeArango};
    use crate::commands::user_arango::{Grant, UserBackend};
    use crate::commands::user_certs::testing::{endpoint_cert, key_fits};
    use crate::commands::user_certs::{TOKEN_FILE, identity_dir_hashes};
    use crate::commands::user_secrets::sha256_hex;

    /// The files of one install in a temporary folder, and a backend.
    pub(crate) struct Fixture<B> {
        dir: tempfile::TempDir,
        pub(crate) service: String,
        pub(crate) arango: Counted<B>,
    }

    /// The fixture without a server.
    pub(crate) type Fx = Fixture<FakeArango>;

    fn mode_of(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o7777
    }

    impl<B: UserBackend> Fixture<B> {
        fn over(backend: B, service: &str) -> Self {
            let dir = tempfile::tempdir().unwrap();
            for (name, mode) in [("users", 0o750), ("etc", 0o700), ("tokens", 0o700)] {
                let path = dir.path().join(name);
                std::fs::create_dir(&path).unwrap();
                // Set explicitly: the mode a new folder gets depends on the umask.
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            }
            Self {
                dir,
                service: service.into(),
                arango: Counted::new(backend),
            }
        }

        /// This takes the lock of the users folder, so a test holds one at a time.
        pub(crate) fn admin(&self) -> Admin<'_, Counted<B>> {
            Admin {
                arango: &self.arango,
                users: UsersDir::open(&self.users_dir()).unwrap(),
                clients_file: self.clients_file(),
                service_account: self.service.clone(),
            }
        }

        pub(crate) fn users_dir(&self) -> PathBuf {
            self.dir.path().join("users")
        }

        /// Alone in its folder, and not there until a user is added.
        pub(crate) fn clients_file(&self) -> PathBuf {
            self.dir.path().join("etc/mcp-clients.yaml")
        }

        pub(crate) fn token_dir(&self) -> PathBuf {
            self.dir.path().join("tokens")
        }

        /// The content of the token file that [`Self::request`] names.
        pub(crate) fn token(&self, name: &str) -> String {
            std::fs::read_to_string(self.token_dir().join(format!("{name}.token"))).unwrap()
        }

        /// Tier `read` and the default schema.
        pub(crate) fn request(&self, name: &str, database: Option<&str>) -> AddRequest {
            let token = self.token_dir().join(format!("{name}.token"));
            AddRequest::new(
                name,
                database,
                ClientTier::Read,
                None,
                Credentials::TokenFile(token),
                &self.service,
            )
            .unwrap()
        }

        pub(crate) fn identity_dir(&self, name: &str) -> PathBuf {
            self.token_dir().join(format!("{name}.identity"))
        }

        /// [`Self::request`] with an identity folder in place of the token file.
        pub(crate) fn identity_request(
            &self,
            name: &str,
            database: &str,
            today: NaiveDate,
        ) -> AddRequest {
            self.identity_request_at(&self.identity_dir(name), name, database, today)
        }

        pub(crate) fn identity_request_at(
            &self,
            dir: &Path,
            name: &str,
            database: &str,
            today: NaiveDate,
        ) -> AddRequest {
            AddRequest {
                credentials: Credentials::IdentityDir {
                    dir: dir.into(),
                    endpoint_cert: endpoint_cert(),
                    today,
                },
                ..self.request(name, Some(database))
            }
        }

        /// The token file of a finished user. With a certificate in the entry it
        /// is the one in the identity folder, which must hold that certificate,
        /// its key and that token: a pair of two issues opens nothing (g9).
        fn delivered_token(&self, name: &str, entry: &FileEntry) -> PathBuf {
            let Some(cert) = &entry.cert_sha256 else {
                return self.token_dir().join(format!("{name}.token"));
            };
            let dir = self.identity_dir(name);
            let (held, token) = identity_dir_hashes(&dir).unwrap().unwrap();
            assert_eq!((&held.to_string(), &token), (cert, &entry.token_sha256));
            assert!(key_fits(&dir));
            dir.join(TOKEN_FILE)
        }

        pub(crate) async fn add(&self, name: &str, database: &str) -> Result<AddOutcome> {
            add(&self.admin(), &self.request(name, Some(database))).await
        }

        pub(crate) async fn add_without_database(&self, name: &str) -> Result<AddOutcome> {
            add(&self.admin(), &self.request(name, None)).await
        }

        pub(crate) async fn transfer(&self, database: &str, to: &str) -> Result<TransferOutcome> {
            let request = TransferRequest {
                database: database.into(),
                to: to.into(),
                new_user: None,
            };
            transfer(&self.admin(), &request).await
        }

        pub(crate) async fn transfer_new(
            &self,
            database: &str,
            to: &str,
        ) -> Result<TransferOutcome> {
            let request = TransferRequest {
                database: database.into(),
                to: to.into(),
                new_user: Some(self.request(to, None)),
            };
            transfer(&self.admin(), &request).await
        }

        pub(crate) async fn remove(&self, name: &str) -> Result<RemoveOutcome> {
            remove(&self.admin(), name).await
        }

        /// An agent of `user`, with its token in `<name>.token` (g8).
        pub(crate) fn add_agent(&self, name: &str, user: &str) -> Result<Delivered> {
            let token = self.token_dir().join(format!("{name}.token"));
            self.add_agent_with(name, user, &Credentials::TokenFile(token))
        }

        pub(crate) fn add_agent_with(
            &self,
            name: &str,
            user: &str,
            credentials: &Credentials,
        ) -> Result<Delivered> {
            let (users, file) = (self.admin().users, self.clients_file());
            agent_add(&users, &file, &self.service, name, user, credentials)
        }

        /// What the run finished, and its result, as `run` in this file does it.
        pub(crate) async fn rotate(
            &self,
            name: &str,
            password: bool,
            token_file: Option<&Path>,
        ) -> (Rotated, Result<()>) {
            let token_file = token_file.map(|path| Credentials::TokenFile(path.into()));
            self.rotate_with(name, password, token_file).await
        }

        /// [`Self::rotate`] with an identity folder at `dir`.
        pub(crate) async fn rotate_identity(
            &self,
            name: &str,
            password: bool,
            dir: &Path,
            today: NaiveDate,
        ) -> (Rotated, Result<()>) {
            let identity = Credentials::IdentityDir {
                dir: dir.into(),
                endpoint_cert: endpoint_cert(),
                today,
            };
            self.rotate_with(name, password, Some(identity)).await
        }

        async fn rotate_with(
            &self,
            name: &str,
            password: bool,
            credentials: Option<Credentials>,
        ) -> (Rotated, Result<()>) {
            let users = UsersDir::open(&self.users_dir()).unwrap();
            let mut rotated = Rotated::default();
            let result = async {
                let file = self.clients_file();
                let mut rotation = Rotation::check(
                    &users,
                    &file,
                    &self.service,
                    name,
                    password,
                    credentials.as_ref(),
                )?;
                let arango = password.then_some(&self.arango);
                rotation.run(arango, &mut rotated).await
            }
            .await;
            (rotated, result)
        }

        /// On the day that the tests issue their certificates.
        pub(crate) async fn list(&self) -> Result<(Value, bool)> {
            self.list_on(NaiveDate::from_ymd_opt(2026, 12, 24).unwrap())
                .await
        }

        pub(crate) async fn list_on(&self, today: NaiveDate) -> Result<(Value, bool)> {
            let users = UsersDir::read_only(&self.users_dir()).unwrap();
            let file = self.clients_file();
            list(Some(&self.arango), &users, &file, &self.service, today).await
        }

        /// An entry as an operator writes one by hand.
        pub(crate) fn write_entry(
            &self,
            name: &str,
            account: Option<&str>,
            database: Option<&str>,
        ) {
            let mut doc = ClientsDoc::load_or_new(&self.clients_file()).unwrap();
            doc.add(FileEntry {
                name: name.into(),
                tier: ClientTier::Read,
                token_sha256: sha256_hex(&Password::new(name)),
                default_db: database.map(str::to_string),
                arango_user: account.map(str::to_string),
                agent_of: None,
                cert_sha256: None,
                cert_not_after: None,
            })
            .unwrap();
            doc.save(self.admin().users.gid()).unwrap();
        }

        /// Write `yaml` as the account of `name`, past every check. The user's
        /// account must have its name.
        pub(crate) fn replace_account(&self, name: &str, yaml: &str) {
            let text = std::fs::read_to_string(self.clients_file()).unwrap();
            let old = format!("arango_user: {name}\n");
            assert_eq!(text.matches(&old).count(), 1);
            let text = text.replace(&old, &format!("arango_user: {yaml}\n"));
            std::fs::write(self.clients_file(), text).unwrap();
        }

        /// The clients file under a second name, where it can be read and not
        /// saved: the new file beside it would have a name that is too long.
        /// This holds for root too, whom no file mode stops.
        pub(crate) fn unwritable_clients_file(&self) -> PathBuf {
            let path = self.clients_file().with_file_name("c".repeat(250));
            std::fs::hard_link(self.clients_file(), &path).unwrap();
            path
        }

        /// The password in the file of account `name`.
        pub(crate) fn password(&self, name: &str) -> Password {
            let path = self.admin().users.password_path(name);
            Password::new(std::fs::read_to_string(path).unwrap().trim_end())
        }

        /// The files of a finished user, read as the daemon reads them. Returns
        /// the account's password. No message here holds a secret.
        fn assert_files(&self, name: &str, database: &str) -> Password {
            let clients = ClientSet::load(&self.clients_file()).unwrap();
            let doc = ClientsDoc::load(&self.clients_file()).unwrap();
            let entry = doc.entry(name).unwrap();
            assert_eq!(entry.arango_user.as_deref(), Some(name));
            assert_eq!(entry.default_db.as_deref(), Some(database));
            assert_eq!(entry.tier, ClientTier::Read);

            let token_path = self.delivered_token(name, entry);
            let token = std::fs::read_to_string(&token_path).unwrap();
            assert_eq!(mode_of(&token_path), 0o600);
            let token = token.strip_suffix('\n').expect("one line");
            assert_eq!(sha256_hex(&Password::new(token)), entry.token_sha256);
            let client = clients.authenticate(token).map(|c| c.name.as_str());
            assert_eq!(client, Some(name));

            let admin = self.admin();
            assert_eq!(admin.users.record(name).unwrap(), None);
            assert_eq!(mode_of(&admin.users.password_path(name)), 0o640);
            let accounts = AccountSet::load(&clients, Some(admin.users.path()), true).unwrap();
            accounts.for_client(name).unwrap().password.clone()
        }
    }

    /// The arguments of a command over the files of `fx`. Its root password
    /// file is missing, so a run that gets as far as the login stops there.
    pub(crate) fn common_of(fx: &Fx) -> UserArgs {
        UserArgs {
            clients_file: fx.clients_file(),
            users_dir: fx.users_dir(),
            arango_socket: fx.users_dir().join("absent.sock"),
            root_password_file: Some(fx.users_dir().join("absent.pw")),
            service_account: "hades".into(),
            endpoint_cert: None,
            root_password: None,
        }
    }

    impl Fixture<FakeArango> {
        pub(crate) fn new() -> Self {
            Self::with(FakeArango::new())
        }

        pub(crate) fn with(fake: FakeArango) -> Self {
            Self::over(fake, "hades")
        }

        /// What two runs that end alike have in common: the entries, the
        /// files of the users folder, and `database` with who reaches it.
        pub(crate) fn state(&self, database: &str) -> Vec<String> {
            let doc = ClientsDoc::load_or_new(&self.clients_file()).unwrap();
            let mut state: Vec<String> = doc
                .entries()
                .iter()
                .map(|e| format!("{} {:?} {:?}", e.name, e.arango_user, e.default_db))
                .collect();
            let folder = std::fs::read_dir(self.users_dir()).unwrap();
            let mut files: Vec<_> = folder
                .map(|f| f.unwrap().file_name().into_string().unwrap())
                .collect();
            files.sort();
            state.extend(files);
            state.push(format!(
                "exists {} owner {:?}",
                self.arango.has_database(database),
                self.arango.mark(database).map(|m| m.owner)
            ));
            for account in ["hades", "laptop", "desk", "reader"] {
                state.push(format!(
                    "{account} {} {} {}",
                    self.arango.has_account(account),
                    self.arango.grant(account, database),
                    self.arango.grant(account, "_system")
                ));
            }
            state
        }

        /// Everything a finished `add` leaves, on disk and in ArangoDB.
        pub(crate) fn assert_finished(&self, name: &str, database: &str) {
            let password = self.assert_files(name, database);
            // `assert!`: a failure must not print the passwords.
            assert!(self.arango.password_of(name).as_ref() == Some(&password));
            assert!(self.arango.schema_applied(database));
            for (account, on, grant) in [
                (name, database, Grant::Rw),
                (name, "_system", Grant::None),
                ("hades", database, Grant::None),
            ] {
                assert_eq!(self.arango.grant(account, on), grant, "{account} on {on}");
            }
            let mark = self.arango.mark(database).unwrap();
            assert_eq!(mark.owner.as_deref(), Some(name));
        }
    }

    /// The same on the server that a runner made, with a stand-in for the
    /// shared account that holds `rw` on `_system`.
    pub(crate) struct ServerFx<'a> {
        files: Fixture<RootArango>,
        server: &'a AuthServer,
        service_password: Password,
    }

    impl Deref for ServerFx<'_> {
        type Target = Fixture<RootArango>;
        fn deref(&self) -> &Self::Target {
            &self.files
        }
    }

    impl<'a> ServerFx<'a> {
        pub(crate) async fn new(server: &'a AuthServer) -> Self {
            let root = Password::new(server.root_password.clone());
            let arango = RootArango::connect(&HadesConfig::default(), &server.socket, root)
                .await
                .unwrap();
            let (service, service_password) = (server.name("svc"), Password::new("fake-pw-svc"));
            // Before the counter, so the log holds only what a command did.
            arango
                .create_account(&service, &service_password)
                .await
                .unwrap();
            arango
                .set_grant(&service, "_system", Grant::Rw)
                .await
                .unwrap();
            Self {
                files: Fixture::over(arango, &service),
                server,
                service_password,
            }
        }

        /// Whether ArangoDB lets `name` read `database` with its password file.
        pub(crate) async fn logs_in(&self, name: &str, database: &str) -> bool {
            let (arango, password) = (&*self.arango, self.password(name));
            arango.login_works(name, &password, database).await.unwrap()
        }

        pub(crate) async fn shared_account_reaches(&self, database: &str) -> bool {
            let (arango, password) = (&*self.arango, &self.service_password);
            let login = arango.login_works(&self.service, password, database);
            login.await.unwrap()
        }

        /// ArangoDB itself holds the wall: the user reaches its own database
        /// and nothing else, and the shared account does not reach it.
        pub(crate) async fn assert_walled(&self, name: &str, database: &str) {
            let password = self.assert_files(name, database);
            // Past the counter, whose log belongs to the command under test.
            let arango: &RootArango = &self.arango;
            // Only this test lists every database. The command never does.
            let listing = self.server.root().get("database").await.unwrap();
            let others = listing["result"].as_array().unwrap().iter();
            let others = others
                .map(|name| name.as_str().unwrap())
                .filter(|d| d.starts_with(&self.server.prefix) && *d != database);
            assert!(arango.login_works(name, &password, database).await.unwrap());
            for other in others.chain(["_system"]) {
                assert!(
                    !arango.login_works(name, &password, other).await.unwrap(),
                    "'{name}' reaches '{other}'"
                );
            }
            let mark = arango.read_mark(database).await.unwrap().unwrap();
            assert_eq!(mark.owner.as_deref(), Some(name));
            for (on, reached) in [("_system", true), (database, false)] {
                let got = self.shared_account_reaches(on).await;
                assert_eq!(got, reached, "the shared account on '{on}'");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use chrono::NaiveDate;

    use super::testing::{Fx, common_of};
    use super::*;
    use crate::commands::user_arango::Grant;
    use crate::commands::user_arango::testing::FakeArango;
    use crate::commands::user_certs::TOKEN_FILE;
    use crate::commands::user_remove::Left;

    /// Arguments that nothing is wrong with, over a users folder in `dir`.
    fn args(dir: &Path) -> AddArgs {
        let users = dir.join("users");
        std::fs::create_dir(&users).unwrap();
        std::fs::set_permissions(&users, std::fs::Permissions::from_mode(0o750)).unwrap();
        AddArgs {
            name: "laptop".into(),
            token_file: Some(dir.join("t")),
            identity_dir: None,
            tier: ClientTier::Read,
            schema: None,
            common: UserArgs {
                clients_file: dir.join("mcp-clients.yaml"),
                users_dir: users,
                arango_socket: dir.join("absent.sock"),
                // Missing, so a run that gets past the checks stops here and
                // reads no variable of the test's own environment.
                root_password_file: Some(dir.join("absent.pw")),
                service_account: "hades".into(),
                endpoint_cert: None,
                root_password: None,
            },
        }
    }

    /// Run `user add` with `change` made to good arguments. It must be refused
    /// before the users folder is opened, which would leave a lock file there.
    async fn refused(
        config: &HadesConfig,
        database: Option<&str>,
        change: impl FnOnce(&mut AddArgs),
    ) -> String {
        let dir = tempfile::tempdir().unwrap();
        let mut args = args(dir.path());
        change(&mut args);
        let users = args.common.users_dir.clone();
        let e = run(config, UserCmd::Add(args), database, "json")
            .await
            .unwrap_err();
        assert_eq!(std::fs::read_dir(users).unwrap().count(), 0, "{e:#}");
        format!("{e:#} {e:?}")
    }

    #[tokio::test]
    async fn a_typed_root_password_is_refused_and_not_repeated() {
        for typed in ["typed-s3cret", ""] {
            let m = refused(&HadesConfig::default(), Some("laptop_kb"), |a| {
                a.common.root_password = Some(Password::new(typed));
            })
            .await;
            assert!(
                m.contains("a password on the command line is refused"),
                "{m}"
            );
            assert!(
                m.contains("ARANGO_ROOT_PASSWORD") && !m.contains("s3cret"),
                "{m}"
            );
        }
    }

    #[tokio::test]
    async fn a_shared_account_that_cannot_be_one_is_refused() {
        // With `root`, the `Grants` step would take root's access away.
        for service in ["", "root", "Hades", "has space", "../hades"] {
            let m = refused(&HadesConfig::default(), Some("laptop_kb"), |a| {
                a.common.service_account = service.into();
            })
            .await;
            assert!(m.contains("--service-account"), "{service}: {m}");
        }
    }

    /// Every subcommand, with a root password file that does not exist: the
    /// socket is refused before the password is looked for.
    #[tokio::test]
    async fn a_proxy_socket_is_refused_before_the_root_password_is_read() {
        for fallback in [false, true] {
            let mut config = HadesConfig::default();
            config.database.sockets.fallback = fallback;
            config.database.sockets.readwrite = Some("/run/proxy/readwrite.sock".into());
            for subcommand in ["add", "transfer", "remove", "rotate", "list"] {
                let dir = tempfile::tempdir().unwrap();
                let mut add = args(dir.path());
                add.common.arango_socket = "/run/proxy/readwrite.sock".into();
                assert!(!add.common.root_password_file.as_ref().unwrap().exists());
                let (name, common) = ("laptop".to_string(), add.common);
                let command = match subcommand {
                    "add" => UserCmd::Add(AddArgs { common, ..add }),
                    "transfer" => UserCmd::Transfer(TransferArgs {
                        to: "desk".into(),
                        new: false,
                        token_file: None,
                        tier: ClientTier::Read,
                        common,
                    }),
                    "remove" => UserCmd::Remove(RemoveArgs {
                        name,
                        force: true,
                        common,
                    }),
                    "rotate" => UserCmd::Rotate(RotateArgs {
                        name,
                        password: true,
                        identity_dir: None,
                        token_file: None,
                        common,
                    }),
                    _ => UserCmd::List(ListArgs {
                        files_only: false,
                        common,
                    }),
                };
                let e = run(&config, command, Some("laptop_kb"), "json").await;
                let m = format!("{:#}", e.unwrap_err());
                assert!(
                    m.contains("is taken for a proxy socket") && !m.contains("absent.pw"),
                    "{subcommand}, fallback {fallback}: {m}"
                );
                // Nor is the lock taken.
                let users = std::fs::read_dir(dir.path().join("users")).unwrap();
                assert_eq!(users.count(), 0, "{subcommand}");
            }
        }
    }

    #[tokio::test]
    async fn add_needs_a_typed_database() {
        // What HADES_DATABASE sets. It is not taken.
        let mut config = HadesConfig::default();
        config.database.name = Some("elsewhere".into());
        let m = refused(&config, None, |_| {}).await;
        assert!(
            m.contains(
                "user add needs --db <database>, the database to make for this user. \
                 HADES_DATABASE is not used here"
            ),
            "{m}"
        );
        assert!(!m.contains("elsewhere"), "{m}");
    }

    /// The other side of [`refused`]: good arguments do get to the root
    /// password, so those refusals are not of something else.
    #[tokio::test]
    async fn good_arguments_get_to_the_root_password() {
        let dir = tempfile::tempdir().unwrap();
        let args = args(dir.path());
        let e = run(
            &HadesConfig::default(),
            UserCmd::Add(args),
            Some("laptop_kb"),
            "json",
        )
        .await
        .unwrap_err();
        let m = format!("{e:#}");
        assert!(m.contains("absent.pw") && m.contains("is missing"), "{m}");
        assert!(dir.path().join("users/.lock").exists());
        assert!(!dir.path().join("mcp-clients.yaml").exists());
    }

    #[tokio::test]
    async fn the_report_names_the_files_and_no_secret() {
        let fx = Fx::new();
        let request = fx.request("laptop", Some("laptop_kb"));
        let admin = fx.admin();
        let result = add(&admin, &request).await;
        let (success, report) = add_envelope(&admin, &request, &result);
        assert!(success);
        let path = |p: PathBuf| p.display().to_string();
        assert_eq!(
            report,
            json!({
                "name": "laptop",
                "arango_user": "laptop",
                "database": "laptop_kb",
                "tier": "read",
                "service_account": "hades",
                "clients_file": path(fx.clients_file()),
                "password_file": path(admin.users.password_path("laptop")),
                "token_file": path(fx.token_dir().join("laptop.token")),
                "identity_dir": null,
                "cert_sha256": null,
                "cert_not_after": null,
                "resumed": false,
                "restart_required": true,
            })
        );
        let text = report.to_string();
        let password = fx.arango.password_of("laptop").unwrap();
        assert!(!text.contains(password.expose()) && !text.contains(fx.token("laptop").trim()));
    }

    #[tokio::test]
    async fn the_report_names_the_identity_folder_and_no_secret() {
        let fx = Fx::new();
        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let request = fx.identity_request("laptop", "laptop_kb", today);
        let admin = fx.admin();
        let result = add(&admin, &request).await;
        let (success, report) = add_envelope(&admin, &request, &result);
        assert!(success);
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        let dir = fx.identity_dir("laptop");
        assert_eq!(report["token_file"], Value::Null);
        assert_eq!(report["identity_dir"], dir.display().to_string());
        assert_eq!(
            report["cert_sha256"].as_str(),
            doc.entry("laptop").unwrap().cert_sha256.as_deref()
        );
        assert_eq!(report["cert_not_after"], "2029-03-28");
        let text = report.to_string();
        let token = std::fs::read_to_string(dir.join(TOKEN_FILE)).unwrap();
        assert!(!text.contains(token.trim()) && !text.contains("BEGIN"));
    }

    /// `--endpoint-cert` is checked with the arguments, before anything is made.
    #[tokio::test]
    async fn an_identity_folder_needs_the_endpoints_certificate() {
        let m = refused(&HadesConfig::default(), Some("laptop_kb"), |a| {
            a.identity_dir = a.token_file.take();
        })
        .await;
        assert!(
            m.contains(
                "--identity-dir needs the endpoint's certificate to copy: give --endpoint-cert or \
                 HADES_MCP_TLS_CERT"
            ),
            "{m}"
        );
        let m = refused(&HadesConfig::default(), Some("laptop_kb"), |a| {
            a.identity_dir = a.token_file.take();
            a.common.endpoint_cert = Some("/nonexistent/endpoint.crt".into());
        })
        .await;
        assert!(
            m.contains("/nonexistent/endpoint.crt cannot be read"),
            "{m}"
        );
    }

    /// The other side of it: a good certificate gets as far as good arguments
    /// do. The daemon's variable is no reason to stop a token file.
    #[tokio::test]
    async fn a_good_endpoint_certificate_gets_to_the_root_password() {
        for with_folder in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let mut args = args(dir.path());
            let cert = dir.path().join("endpoint.crt");
            if with_folder {
                let made = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
                std::fs::write(&cert, made.cert.pem()).unwrap();
                args.identity_dir = args.token_file.take();
            }
            args.common.endpoint_cert = Some(cert);
            let command = UserCmd::Add(args);
            let e = run(&HadesConfig::default(), command, Some("laptop_kb"), "json").await;
            let m = format!("{:#}", e.unwrap_err());
            assert!(m.contains("absent.pw") && m.contains("is missing"), "{m}");
        }
    }

    #[tokio::test]
    async fn an_entry_without_a_certificate_gets_a_notice() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let notice = |name: &str| token_only_notice(&fx.clients_file(), name);
        assert_eq!(
            notice("laptop").unwrap(),
            "Client 'laptop' lists no certificate. A daemon that requires client certificates \
             (--mcp-require-client-certs) refuses to start with this entry. A certificate is given \
             by: hades user rotate laptop --identity-dir <folder>"
        );
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        assert!(notice("desk").unwrap().contains("Client 'desk' lists no"));

        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let request = fx.identity_request("reader", "reader_kb", today);
        add(&fx.admin(), &request).await.unwrap();
        assert_eq!(notice("reader"), None);
    }

    #[tokio::test]
    async fn the_transfer_report_and_its_failure() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let request = TransferRequest {
            database: "laptop_kb".into(),
            to: "desk".into(),
            new_user: Some(fx.request("desk", None)),
        };
        let admin = fx.admin();
        fx.arango.lose_ack("write_mark");
        let result = transfer(&admin, &request).await;
        let (success, report) = transfer_envelope(&request, &result);
        assert!(!success, "{report}");
        assert_eq!(
            (&report["database"], &report["to"]),
            (&json!("laptop_kb"), &json!("desk"))
        );
        let error = report["error"].as_str().unwrap();
        assert!(error.contains("write_mark laptop_kb"), "{error}");

        let result = transfer(&admin, &request).await;
        let (success, report) = transfer_envelope(&request, &result);
        assert!(success);
        assert_eq!(
            report,
            json!({
                "database": "laptop_kb",
                "from": "laptop",
                "to": "desk",
                // The run that stopped made it.
                "made_user": false,
                "changed": true,
                "agents_without_database": [],
                "agents_with_access": [],
                "restart_required": true,
            })
        );
    }

    #[tokio::test]
    async fn the_remove_report_and_its_failure() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let admin = fx.admin();
        fx.arango.lose_ack("write_mark");
        let result = remove(&admin, "laptop").await;
        let (success, report) = remove_envelope("laptop", &result);
        assert!(!success, "{report}");
        assert_eq!(report["name"], "laptop");
        let error = report["error"].as_str().unwrap();
        assert!(error.contains("write_mark laptop_kb"), "{error}");

        let result = remove(&admin, "laptop").await;
        let (success, report) = remove_envelope("laptop", &result);
        assert!(success);
        assert_eq!(
            report,
            json!({
                "name": "laptop",
                // The run that stopped deleted it.
                "account_deleted": false,
                "database_left": "laptop_kb",
                "unreadable_mark": null,
                "mark_not_written": null,
                "mark_write_unknown": null,
                "named_by_no_file": null,
                "left_for_the_operator": [],
                "agents_removed": [],
                "clients_left": 0,
                "restart_required": true,
            })
        );
        let notices = remove_notices("laptop", &result.unwrap()).join("\n");
        assert!(
            notices.contains(
                "The clients file names no client now. The daemon will not start until one is \
                 added."
            ),
            "{notices}"
        );
        assert!(notices.contains("The token file") && notices.contains("can be deleted"));
    }

    /// Each command that touches a user says what became of its agents (g8).
    #[tokio::test]
    async fn the_notices_name_the_agents_of_the_user() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add_agent("reader", "laptop").unwrap();
        fx.add_without_database("desk").await.unwrap();
        fx.add_agent("other", "desk").unwrap();

        let (rotated, result) = fx.rotate("laptop", true, None).await;
        result.unwrap();
        let notices = rotate_notices("laptop", &rotated);
        assert_eq!(notices.len(), 2);
        assert!(notices[1].contains("the agents of 'laptop'"), "{notices:?}");
        assert!(notices[1].ends_with("'reader'."), "{notices:?}");

        let request = TransferRequest {
            database: "laptop_kb".into(),
            to: "desk".into(),
            new_user: None,
        };
        let result = transfer(&fx.admin(), &request).await;
        let (_, report) = transfer_envelope(&request, &result);
        assert_eq!(report["agents_without_database"], json!(["reader"]));
        assert_eq!(report["agents_with_access"], json!(["other"]));
        let notices = transfer_notices(&request, &result.unwrap());
        assert_eq!(notices.len(), 2);
        assert!(
            notices[0].starts_with("Agent 'reader' of 'laptop' keeps its entry and its token")
                && notices[0].ends_with("hades user agent remove reader"),
            "{notices:?}"
        );
        assert!(
            notices[1].starts_with("Agent 'other' of 'desk' reads database 'laptop_kb'"),
            "{notices:?}"
        );

        let (report, notices) = removal_of_laptop(&fx).await;
        assert_eq!(report["agents_removed"], json!(["reader"]));
        assert!(
            notices.contains("Client 'reader' was an agent of 'laptop'"),
            "{notices}"
        );
    }

    #[test]
    fn the_notices_of_a_removal_name_what_it_left() {
        let outcome = RemoveOutcome {
            unreadable_mark: Some("laptop_kb".into()),
            left_for_the_operator: vec![Left {
                what: "account 'laptop'".into(),
                why: "A reason".into(),
            }],
            clients_left: 1,
            ..RemoveOutcome::default()
        };
        let notices = remove_notices("laptop", &outcome).join("\n");
        assert!(notices.contains("The mark of database 'laptop_kb' could not be read"));
        let left = "Left as it is: account 'laptop'. A reason. Check it by hand.";
        assert!(notices.contains(left), "{notices}");
        assert!(!notices.contains("names no client"), "{notices}");
        assert!(!notices.contains("No file of this command"), "{notices}");
        assert!(!notices.contains("still names"), "{notices}");
    }

    /// The report and the notices of `user remove laptop`.
    async fn removal_of_laptop(fx: &Fx) -> (Value, String) {
        let result = remove(&fx.admin(), "laptop").await;
        let (success, report) = remove_envelope("laptop", &result);
        assert!(success, "{report}");
        (
            report,
            remove_notices("laptop", &result.unwrap()).join("\n"),
        )
    }

    #[tokio::test]
    async fn a_removal_says_that_arangodb_refused_the_mark() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.refuse("write_mark laptop_kb");
        let (report, notices) = removal_of_laptop(&fx).await;
        assert_eq!(report["mark_not_written"], "laptop_kb");
        assert_eq!(report["mark_write_unknown"], Value::Null);
        assert_eq!(report["database_left"], "laptop_kb");
        assert_eq!(report["named_by_no_file"], Value::Null);
        let want = "The mark of database 'laptop_kb' still names 'laptop' as its owner, because \
                    ArangoDB refused the write. `hades user transfer` can move the database after \
                    root has repaired the collection hades_user_mark there";
        assert!(notices.contains(want), "{notices}");
        assert!(!notices.contains("may still name"), "{notices}");
    }

    /// Ruling 38: true whether the write was stored or not.
    #[tokio::test]
    async fn a_removal_does_not_state_the_mark_after_a_server_error() {
        for stored in [false, true] {
            let fx = Fx::new();
            fx.add("laptop", "laptop_kb").await.unwrap();
            fx.arango.answer_with("write_mark laptop_kb", 500, stored);
            let (report, notices) = removal_of_laptop(&fx).await;
            assert_eq!(report["mark_not_written"], Value::Null);
            assert_eq!(report["mark_write_unknown"], "laptop_kb");
            assert_eq!(report["database_left"], "laptop_kb");
            assert_eq!(report["named_by_no_file"], Value::Null);
            let want = "The mark of database 'laptop_kb' may still name 'laptop' as its owner: \
                        ArangoDB answered the write with a server error, so it is not known \
                        whether it was stored. `hades user transfer` can move the database in \
                        both cases. If it stops at the mark too, root has to repair the \
                        collection hades_user_mark there first.";
            assert!(notices.contains(want), "{notices}");
            for known in ["still names", "refused"] {
                assert!(!notices.contains(known), "{notices}");
            }
        }
    }

    /// Without its mark, and with one that is not valid.
    #[tokio::test]
    async fn a_removal_says_when_no_file_names_the_database_any_more() {
        let unnamed = "No file of this command names database 'laptop_kb' any more, so `hades \
                       user transfer` does not open it.";
        let not_enough = "Repairing its mark alone does not change that.";

        let fx = Fx::with(FakeArango::new().with_database("laptop_kb"));
        (*fx.arango)
            .create_account("laptop", &Password::new("fake-pw"))
            .await
            .unwrap();
        fx.write_entry("laptop", Some("laptop"), Some("laptop_kb"));
        let (report, notices) = removal_of_laptop(&fx).await;
        assert_eq!(report["named_by_no_file"], "laptop_kb");
        assert!(notices.contains(unnamed), "{notices}");
        assert!(!notices.contains(not_enough), "{notices}");

        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.break_mark("laptop_kb");
        let (report, notices) = removal_of_laptop(&fx).await;
        assert_eq!(report["named_by_no_file"], "laptop_kb");
        assert!(notices.contains(unnamed), "{notices}");
        assert!(notices.contains(not_enough), "{notices}");
        // And so it is.
        fx.add_without_database("desk").await.unwrap();
        let m = format!("{:#}", fx.transfer("laptop_kb", "desk").await.unwrap_err());
        assert!(m.contains("does not open it"), "{m}");

        // A removal that leaves a record says nothing of the kind.
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let (report, notices) = removal_of_laptop(&fx).await;
        assert_eq!(report["named_by_no_file"], Value::Null);
        assert!(!notices.contains("No file"), "{notices}");
    }

    /// Of a stopped setup: a create that was acknowledged, and one that was not.
    #[tokio::test]
    async fn the_notice_of_a_left_database_says_what_is_missing() {
        for acknowledged in [false, true] {
            let fx = Fx::new();
            if acknowledged {
                fx.arango.lose_ack("apply_schema");
            } else {
                fx.arango.lose_ack("create_database");
            }
            fx.add("laptop", "laptop_kb").await.unwrap_err();
            let (report, notices) = removal_of_laptop(&fx).await;
            assert_eq!(
                report["left_for_the_operator"],
                json!(["database 'laptop_kb'"])
            );
            let unproven = "Nothing proves that the stopped setup of user 'laptop' made it";
            let unmarked = "It carries no valid mark of the stopped setup of user 'laptop'";
            assert_eq!(notices.contains(unproven), !acknowledged, "{notices}");
            assert_eq!(notices.contains(unmarked), acknowledged, "{notices}");
            assert!(notices.contains("No file of this command"), "{notices}");
        }
    }

    #[tokio::test]
    async fn a_removal_names_who_still_reaches_the_database() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add_without_database("desk").await.unwrap();
        let stray = (*fx.arango).set_grant("desk", "laptop_kb", Grant::Rw);
        stray.await.unwrap();
        fx.arango.break_mark("laptop_kb");
        let (report, notices) = removal_of_laptop(&fx).await;
        let what = "account 'desk' holds rw on database 'laptop_kb'";
        assert_eq!(report["left_for_the_operator"], json!([what]));
        assert!(
            notices.contains(&format!("Left as it is: {what}. The mark")),
            "{notices}"
        );
    }

    /// Run `command` over the users folder of `dir`. It must be refused before
    /// that folder is opened.
    async fn refused_untouched(dir: &Path, command: UserCmd, database: Option<&str>) -> String {
        // What HADES_DATABASE sets. It is not taken.
        let mut config = HadesConfig::default();
        config.database.name = Some("elsewhere".into());
        let e = run(&config, command, database, "json").await.unwrap_err();
        let users = std::fs::read_dir(dir.join("users")).unwrap();
        assert_eq!(users.count(), 0, "{e:#}");
        format!("{e:#}")
    }

    #[tokio::test]
    async fn remove_needs_force() {
        let dir = tempfile::tempdir().unwrap();
        let command = |name: &str, dir: &Path| {
            UserCmd::Remove(RemoveArgs {
                name: name.into(),
                force: false,
                common: args(dir).common,
            })
        };
        let m = refused_untouched(dir.path(), command("laptop", dir.path()), None).await;
        assert_eq!(
            m,
            "refusing to remove user 'laptop' without --force (-y). Its ArangoDB account, \
             password file and client entry are deleted. Its database stays."
        );
        let dir = tempfile::tempdir().unwrap();
        let command = command("Pasted-S3cret", dir.path());
        let m = refused_untouched(dir.path(), command, None).await;
        assert!(!m.contains("S3cret"), "{m}");
    }

    #[tokio::test]
    async fn transfer_needs_a_typed_database() {
        let dir = tempfile::tempdir().unwrap();
        let command = UserCmd::Transfer(TransferArgs {
            to: "desk".into(),
            new: false,
            token_file: None,
            tier: ClientTier::Read,
            common: args(dir.path()).common,
        });
        let m = refused_untouched(dir.path(), command, None).await;
        assert!(m.contains("user transfer needs --db <database>"), "{m}");
        assert!(m.contains("HADES_DATABASE is not used here"), "{m}");
    }

    /// The report of a run repeats `--to` and `--db`, so a value that is not a
    /// name must stop the command before there is a run.
    #[tokio::test]
    async fn transfer_repeats_no_value_that_is_not_a_name() {
        for (to, database, want) in [
            ("Pasted-S3cret", "laptop_kb", "--to does not name a user"),
            ("hades", "laptop_kb", "--to does not name a user"),
            ("desk", "Pasted S3cret", "not a name for a user database"),
            ("desk", "_system", "not a name for a user database"),
        ] {
            for new in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let command = UserCmd::Transfer(TransferArgs {
                    to: to.into(),
                    new,
                    token_file: new.then(|| dir.path().join("t")),
                    tier: ClientTier::Read,
                    common: args(dir.path()).common,
                });
                let m = refused_untouched(dir.path(), command, Some(database)).await;
                assert!(m.contains(want) && !m.contains("S3cret"), "{m}");
            }
        }
    }

    /// The report repeats the name, so what is not one stops the command early.
    #[tokio::test]
    async fn rotate_repeats_no_value_that_is_not_a_name() {
        for name in ["Pasted-S3cret", "../laptop", ""] {
            let dir = tempfile::tempdir().unwrap();
            let command = UserCmd::Rotate(RotateArgs {
                name: name.into(),
                password: true,
                token_file: None,
                identity_dir: None,
                common: args(dir.path()).common,
            });
            let m = refused_untouched(dir.path(), command, None).await;
            assert!(m.contains("that is not a user name"), "{m}");
            assert!(m.ends_with(". Nothing was changed."), "{m}");
            assert!(!m.contains("S3cret"), "{m}");
        }
    }

    #[tokio::test]
    async fn rotate_needs_the_folder_of_the_token_file() {
        let dir = tempfile::tempdir().unwrap();
        let command = UserCmd::Rotate(RotateArgs {
            name: "laptop".into(),
            password: true,
            token_file: Some(dir.path().join("absent/t")),
            identity_dir: None,
            common: args(dir.path()).common,
        });
        let m = refused_untouched(dir.path(), command, None).await;
        let want = "absent of the token file does not exist. Nothing was changed.";
        assert!(m.ends_with(want), "{m}");
    }

    #[tokio::test]
    async fn rotate_logs_in_only_for_a_password_and_after_the_checks() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let next = fx.token_dir().join("laptop-2.token");
        let rotate = async |name: &str, password: bool| {
            let command = UserCmd::Rotate(RotateArgs {
                name: name.into(),
                password,
                token_file: Some(next.clone()),
                identity_dir: None,
                common: common_of(&fx),
            });
            run(&HadesConfig::default(), command, None, "json").await
        };
        // Refused from the files, before the root password is asked for.
        let m = format!("{:#}", rotate("reader", true).await.unwrap_err());
        assert!(m.contains("there is no user 'reader'"), "{m}");
        let m = format!("{:#}", rotate("laptop", true).await.unwrap_err());
        assert!(m.contains("absent.pw") && m.contains("is missing"), "{m}");
        assert!(!next.exists());
        // The token alone needs none.
        rotate("laptop", false).await.unwrap();
        assert!(next.exists());
    }

    #[tokio::test]
    async fn the_rotate_report_and_its_failure() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let next = fx.token_dir().join("laptop-2.token");
        let (rotated, result) = fx.rotate("laptop", true, Some(&next)).await;
        let (success, report) = rotate_envelope("laptop", Some(&next), &rotated, &result);
        assert!(success);
        assert_eq!(
            report,
            json!({
                "name": "laptop",
                "password_rotated": true,
                "token_rotated": true,
                "agents_unchanged": [],
                "token_file": next.display().to_string(),
                "identity_dir": null,
                "cert_sha256": null,
                "cert_not_after": null,
                "resumed": false,
                "restart_required": true,
            })
        );
        let notices = rotate_notices("laptop", &rotated).join("\n");
        assert!(notices.contains(
            "Restart the daemon. Until then it logs in with the old password, and calls from \
             'laptop' fail."
        ));
        assert!(notices.contains("the old token of 'laptop' works"));
        let token = std::fs::read_to_string(&next).unwrap();
        let shown = format!("{report} {notices}");
        for secret in [fx.password("laptop").expose(), token.trim_end()] {
            assert!(!shown.contains(secret), "a secret is shown");
        }

        // Stopped between the two: the report says that the password is new.
        let result = Err(anyhow::anyhow!("stopped"));
        let rotated = Rotated {
            password: Change::Yes,
            ..Rotated::default()
        };
        let (success, report) = rotate_envelope("laptop", Some(&next), &rotated, &result);
        assert!(!success);
        assert_eq!(report["password_rotated"], true);
        assert_eq!(report["token_rotated"], false);
        assert_eq!(report["restart_required"], true);
        assert_eq!(report["error"], "stopped");
        assert_eq!(rotate_notices("laptop", &rotated).len(), 1);
        // A refusal changed nothing, so nothing needs a restart.
        let (_, report) = rotate_envelope("laptop", None, &Rotated::default(), &result);
        assert_eq!(report["restart_required"], false);
        assert!(rotate_notices("laptop", &Rotated::default()).is_empty());

        // Stopped where the old one may be dead: not `false`, and a restart.
        let (no, unknown) = (Change::No, Change::Unknown);
        for (password, token, shown, secret) in [
            (unknown, no, [json!("unknown"), json!(false)], "password"),
            (no, unknown, [json!(false), json!("unknown")], "token"),
        ] {
            let rotated = Rotated {
                password,
                token,
                ..Rotated::default()
            };
            let (_, report) = rotate_envelope("laptop", None, &rotated, &result);
            assert_eq!(report["password_rotated"], shown[0]);
            assert_eq!(report["token_rotated"], shown[1]);
            assert_eq!(report["restart_required"], true);
            let want = format!(
                "The old {secret} may no longer work, and then calls from 'laptop' fail until this \
                 command is run again and the daemon is restarted."
            );
            assert_eq!(rotate_notices("laptop", &rotated), [want]);
        }
    }

    #[tokio::test]
    async fn the_rotate_report_of_an_identity_folder() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let (first, second) = (fx.token_dir().join("one"), fx.token_dir().join("two"));
        let mut shown = String::new();
        // The entry had no certificate, and then it has one.
        for (dir, want) in [
            (
                &first,
                "Restart the daemon. Until then it accepts the old token of 'laptop' without a \
                 certificate, and refuses the new certificate and token.",
            ),
            (
                &second,
                "Restart the daemon. Until then it accepts the old certificate and token of \
                 'laptop', and refuses the new ones.",
            ),
        ] {
            let (rotated, result) = fx.rotate_identity("laptop", false, dir, today).await;
            let (success, report) = rotate_envelope("laptop", None, &rotated, &result);
            assert!(success);
            let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            assert_eq!(
                report,
                json!({
                    "name": "laptop",
                    "password_rotated": false,
                    "token_rotated": true,
                    "agents_unchanged": [],
                    "token_file": null,
                    "identity_dir": dir.display().to_string(),
                    "cert_sha256": doc.entry("laptop").unwrap().cert_sha256,
                    "cert_not_after": "2029-03-28",
                    "resumed": false,
                    "restart_required": true,
                })
            );
            let notices = rotate_notices("laptop", &rotated);
            assert_eq!(notices, [want]);
            shown += &format!("{report} {notices:?} {rotated:?}");
        }
        assert_eq!(token_only_notice(&fx.clients_file(), "laptop"), None);

        // What an earlier run made is not called new.
        let made = |origin, token| Rotated {
            token,
            identity: Some(crate::commands::user_rotate::Identity {
                dir: "/d".into(),
                cert_sha256: "c".repeat(64),
                cert_not_after: "2029-03-28".into(),
                origin,
                had_cert: true,
            }),
            ..Rotated::default()
        };
        for origin in [Origin::Adopted, Origin::InForce] {
            let rotated = made(origin, Change::Yes);
            let (_, report) = rotate_envelope("laptop", None, &rotated, &Ok(()));
            assert_eq!(report["resumed"], true);
            let notices = rotate_notices("laptop", &rotated);
            assert_eq!(notices.len(), 2);
            assert!(
                notices[0].contains("This run made no new ones"),
                "{notices:?}"
            );
            let maybe = notices[1].contains("If the daemon has not restarted since");
            assert_eq!(maybe, origin == Origin::InForce, "{notices:?}");
        }
        let notices = rotate_notices("laptop", &made(Origin::New, Change::Unknown));
        assert_eq!(notices.len(), 1);
        assert!(notices[0].starts_with("The old certificate and token may no longer work"));

        for dir in [&first, &second] {
            for file in ["client.token", "client.key", "client.crt"] {
                let secret = std::fs::read_to_string(dir.join(file)).unwrap();
                for line in secret.lines().filter(|line| !line.starts_with("-----")) {
                    // No operands: they hold the secret.
                    assert!(!shown.contains(line), "a part of {file} is shown");
                }
            }
        }
    }

    /// The endpoint's certificate is read before the users folder is opened.
    #[tokio::test]
    async fn rotate_with_an_identity_folder_needs_the_endpoints_certificate() {
        for (cert, want) in [
            (None, "give --endpoint-cert or HADES_MCP_TLS_CERT. Nothing"),
            (Some("/nonexistent/endpoint.crt"), "cannot be read"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut common = args(dir.path()).common;
            common.endpoint_cert = cert.map(PathBuf::from);
            let command = UserCmd::Rotate(RotateArgs {
                name: "laptop".into(),
                password: true,
                token_file: None,
                identity_dir: Some(dir.path().join("identity")),
                common,
            });
            let m = refused_untouched(dir.path(), command, None).await;
            assert!(m.contains(want), "{m}");
            assert!(m.ends_with(". Nothing was changed."), "{m}");
        }
    }

    #[tokio::test]
    async fn list_needs_a_root_password_or_files_only() {
        let fx = Fx::new();
        let list_args = |files_only: bool, file: bool| {
            let mut common = common_of(&fx);
            if !file {
                common.root_password_file = None;
            }
            ListArgs { files_only, common }
        };
        let m = format!(
            "{:#}",
            check_list(&list_args(false, false), false).unwrap_err()
        );
        assert_eq!(
            m,
            "user list checks the grants as the ArangoDB root user. Give ARANGO_ROOT_PASSWORD or \
             --root-password-file, or --files-only for the files alone. Nothing was changed."
        );
        check_list(&list_args(false, false), true).unwrap();
        check_list(&list_args(false, true), false).unwrap();
        check_list(&list_args(true, false), false).unwrap();
    }

    #[tokio::test]
    async fn list_logs_in_unless_it_shows_the_files_only() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        std::fs::remove_file(fx.users_dir().join(".lock")).unwrap();
        let list = async |files_only: bool| {
            let command = UserCmd::List(ListArgs {
                files_only,
                common: common_of(&fx),
            });
            run(&HadesConfig::default(), command, None, "json").await
        };
        let m = format!("{:#}", list(false).await.unwrap_err());
        assert!(m.contains("absent.pw") && m.contains("is missing"), "{m}");
        list(true).await.unwrap();
        // A difference is an exit code too.
        std::fs::remove_file(fx.users_dir().join("laptop.password")).unwrap();
        let m = format!("{:#}", list(true).await.unwrap_err());
        assert!(m.contains("see `differs` and `problems`"), "{m}");
        assert!(!fx.users_dir().join(".lock").exists(), "list took the lock");
    }

    #[tokio::test]
    async fn a_list_that_failed_or_found_something_reports_no_success() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        assert!(list_envelope(&fx.list().await).0);
        fx.arango.break_mark("laptop_kb");
        let (success, report) = list_envelope(&fx.list().await);
        assert!(!success);
        assert_eq!(report["users"][0]["name"], "laptop");
        std::fs::write(fx.clients_file(), "fake-t0ken").unwrap();
        let (success, report) = list_envelope(&fx.list().await);
        assert!(!success);
        let error = report["error"].as_str().unwrap();
        assert!(error.contains("mcp-clients.yaml") && !error.contains("fake-t0ken"));
    }

    /// Ruling 36: a token pasted into the wrong place of an entry. The error of
    /// `user list` reaches stdout in the report and stderr as itself.
    #[tokio::test]
    async fn no_output_repeats_what_a_bad_clients_file_holds() {
        let planted = "Planted-Fake-S3cret!";
        for (bad, field) in [
            (format!("tier: {planted}"), "tier"),
            (format!("tier: read\n  {planted}: x"), "unknown key"),
        ] {
            let fx = Fx::new();
            fx.add("laptop", "laptop_kb").await.unwrap();
            let good = std::fs::read_to_string(fx.clients_file()).unwrap();
            assert_eq!(good.matches("  tier: read\n").count(), 1, "the entry");
            let text = good.replace("  tier: read\n", &format!("  {bad}\n"));
            std::fs::write(fx.clients_file(), text).unwrap();

            let listed = fx.list().await;
            let (success, report) = list_envelope(&listed);
            assert!(!success);
            let e = listed.unwrap_err();
            let mut outputs = vec![report.to_string(), format!("{e:#}"), format!("{e:?}")];
            let notices = list_notices(&report).join("\n");
            assert!(!notices.contains(planted), "{notices}");

            let token_file = fx.token_dir().join("next.token");
            for (password, token_file) in [(true, None), (false, Some(&*token_file))] {
                let (rotated, result) = fx.rotate("laptop", password, token_file).await;
                let (success, report) = rotate_envelope("laptop", token_file, &rotated, &result);
                assert!(!success);
                let e = result.unwrap_err();
                outputs.extend([report.to_string(), format!("{e:#}"), format!("{e:?}")]);
            }
            for output in outputs {
                assert!(!output.contains(planted), "{output}");
                assert!(
                    output.contains("client 'laptop'") && output.contains(field),
                    "{output}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_failed_add_never_reports_success() {
        let fx = Fx::new();
        let request = fx.request("laptop", Some("laptop_kb"));
        let admin = fx.admin();
        // The last write of ArangoDB: everything but the client is there.
        fx.arango.fail_on(12);
        let result = add(&admin, &request).await;
        let (success, report) = add_envelope(&admin, &request, &result);
        assert!(!success, "{report}");
        assert_eq!(report["name"], "laptop");
        assert_eq!(report["database"], "laptop_kb");
        let error = report["error"].as_str().unwrap();
        assert!(error.contains("set_grant laptop _system none"), "{error}");
    }
}

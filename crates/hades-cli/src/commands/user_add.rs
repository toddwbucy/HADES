//! `hades user add` (g7, s35): one ArangoDB account, one private database, and
//! the files that let the user in.
//!
//! The steps are [`AddStep`]. A setup record in the users folder says which of
//! them are done, so a second run of the same command finishes a stopped one.
//! It never adopts. An account is this command's when its `create_account` was
//! answered, in this run or in the one that wrote the record. A database is,
//! when `create_database` was answered. On a second run it must also have the id
//! that the record holds, and its mark must not say otherwise. Every write rests
//! on one of these proofs, but one: the shared account's `none` goes before the
//! database (see `Setup::create_walled`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use chrono::NaiveDate;
use hades_core::config::Password;
use hades_core::schema_apply::{self, SchemaFile};

use super::mcp_clients::{ClientTier, ClientsDoc, FileEntry, valid_name};
use super::user::{Admin, acts_on_a_user};
use super::user_arango::{Grant, Mark, UserBackend, grant_differences, name_is_taken};
use super::user_certs::{
    EndpointCert, check_parent, identity_dir_hashes, issue, update_endpoint_cert,
    write_identity_dir,
};
use super::user_secrets::{random_hex, random_secret, sha256_hex};
use super::user_store::{
    AddStep, RECORD_FORMAT, SetupRecord, check_database_name, folder_of, token_file_hash,
    write_token_file,
};

/// The schema of a new user database when `--schema` is not given. Built in, so
/// the command does not depend on where the repository is (s35).
pub const DEFAULT_SCHEMA: &str = include_str!("../../../../config/schemas/codebase.yaml");

/// One `user add`, checked as far as the arguments alone allow.
pub(crate) struct AddRequest {
    pub name: String,
    /// `None` only from `transfer --new`: the user gets an existing database.
    pub database: Option<String>,
    pub tier: ClientTier,
    /// There exactly when `database` is.
    pub schema: Option<SchemaFile>,
    pub schema_sha256: Option<String>,
    pub credentials: Credentials,
}

/// How the operator gets a user's new secrets, from `add` and from `rotate` (g9).
pub(crate) enum Credentials {
    /// A bearer token alone, in this file.
    TokenFile(PathBuf),
    /// A token and a client certificate with its key, in this folder.
    IdentityDir {
        dir: PathBuf,
        /// Copied into the folder.
        endpoint_cert: EndpointCert,
        /// The first day of the certificate, a UTC date.
        today: NaiveDate,
    },
}

impl AddRequest {
    /// Check the names and read the schema. No ArangoDB, no write.
    pub fn new(
        name: &str,
        database: Option<&str>,
        tier: ClientTier,
        schema: Option<&Path>,
        credentials: Credentials,
        service_account: &str,
    ) -> Result<Self> {
        // A name that breaks a rule is not repeated: a secret may have been
        // pasted in its place.
        ensure!(
            valid_name(name),
            "that is not a user name: a name is 1 to 32 characters of a-z, 0-9, '-' and '_', \
             starting with a letter or digit"
        );
        ensure!(
            !["root", "hades", service_account].contains(&name),
            "the name '{name}' is reserved: it is an ArangoDB account that is not a user's"
        );
        database.map_or(Ok(()), check_database_name)?;
        let (schema, schema_sha256) = match database {
            Some(_) => {
                let (parsed, sha256) = read_schema(schema)?;
                (Some(parsed), Some(sha256))
            }
            None => {
                ensure!(schema.is_none(), "a schema needs a database to go into");
                (None, None)
            }
        };
        // The folder of an identity folder has stricter rules, which `add` checks.
        if let Credentials::TokenFile(token_file) = &credentials {
            let folder = folder_of(token_file);
            ensure!(
                folder.is_dir(),
                "the folder {} of the token file does not exist",
                folder.display()
            );
        }
        Ok(Self {
            name: name.into(),
            database: database.map(str::to_string),
            tier,
            schema,
            schema_sha256,
            credentials,
        })
    }
}

/// Whether two paths name one file, whatever links and `..` lead there. The
/// file need not exist. A folder that does not exist holds neither.
fn same_place(a: &Path, b: &Path) -> bool {
    let place = |path: &Path| {
        let folder = folder_of(path).canonicalize().ok()?;
        Some(folder.join(path.file_name()?))
    };
    place(a).is_some_and(|a| place(b) == Some(a))
}

/// Whether two paths lead to one folder that exists.
fn same_folder(a: &Path, b: &Path) -> bool {
    a.canonicalize()
        .is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b))
}

/// Refuse a path for new secrets that is the wrong place for them, whatever is
/// there. `user add` and `user rotate` both ask before they change anything.
pub(crate) fn check_place(
    credentials: &Credentials,
    users_dir: &Path,
    clients_file: &Path,
) -> Result<()> {
    let (flag, path) = match credentials {
        Credentials::TokenFile(path) => ("--token-file", path),
        Credentials::IdentityDir { dir, .. } => ("--identity-dir", dir),
    };
    let at = path.display();
    // The command writes files of its own there. `laptop.password` may be free
    // now and not when the user's secrets are written.
    ensure!(
        !same_folder(folder_of(path), users_dir),
        "{flag} {at} is in the users folder, which is for the files of this command: name a path \
         in another folder"
    );
    match credentials {
        // The token would be written there, and then the clients file over it.
        Credentials::TokenFile(_) => {
            ensure!(
                !same_place(path, clients_file),
                "{flag} {at} is the clients file"
            );
            Ok(())
        }
        // In the folder it would be carried away with the user's secrets, and
        // the daemon could not read it.
        Credentials::IdentityDir { dir, .. } => {
            ensure!(
                !same_place(dir, clients_file) && !same_place(dir, folder_of(clients_file)),
                "{flag} {at} is the clients file or its folder"
            );
            check_parent(dir)
        }
    }
}

/// The schema in `path`, or the built-in one, and the SHA-256 of its text.
fn read_schema(path: Option<&Path>) -> Result<(SchemaFile, String)> {
    let at = || match path {
        Some(path) => format!("schema file {}", path.display()),
        None => "the built-in schema".to_string(),
    };
    let text = match path {
        Some(path) => std::fs::read_to_string(path).with_context(at)?,
        None => DEFAULT_SCHEMA.to_string(),
    };
    let schema = schema_apply::parse(&text).with_context(at)?;
    schema_apply::validate(&schema).with_context(at)?;
    Ok((schema, sha256_hex(&Password::new(text))))
}

#[derive(Debug)]
pub(crate) struct AddOutcome {
    /// This run finished a setup that an earlier one began.
    pub resumed: bool,
    pub password_file: PathBuf,
    pub delivered: Delivered,
}

/// What a finished run left for the operator to carry to the user. It names
/// files and holds no secret.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Delivered {
    TokenFile(PathBuf),
    IdentityDir {
        dir: PathBuf,
        cert_sha256: String,
        cert_not_after: String,
    },
    /// Nothing new. The entry that an earlier run saved had its certificate
    /// changed by hand since, and it was left as it is. These are its fields.
    EntryKept {
        cert_sha256: Option<String>,
        cert_not_after: Option<String>,
    },
}

/// Make the user, or finish making it.
pub(crate) async fn add<B: UserBackend>(
    admin: &Admin<'_, B>,
    request: &AddRequest,
) -> Result<AddOutcome> {
    let mut setup = Setup::open(admin, request)?;
    setup.run().await?;
    let delivered = match (setup.kept, &request.credentials) {
        (Some(entry), _) => Delivered::EntryKept {
            cert_sha256: entry.cert_sha256,
            cert_not_after: entry.cert_not_after,
        },
        (None, Credentials::TokenFile(path)) => Delivered::TokenFile(path.clone()),
        (None, Credentials::IdentityDir { dir, .. }) => {
            // From the record: a folder that was kept has its own end date.
            let (cert, not_after) = (setup.record.cert_sha256, setup.record.cert_not_after);
            Delivered::IdentityDir {
                dir: dir.clone(),
                cert_sha256: cert.context("this setup has no certificate")?,
                cert_not_after: not_after.context("this setup has no certificate")?,
            }
        }
    };
    Ok(AddOutcome {
        resumed: setup.resumed,
        password_file: admin.users.password_path(&request.name),
        delivered,
    })
}

/// A refusal of the checks, which come before the first write.
pub(crate) fn refusal(why: impl std::fmt::Display) -> anyhow::Error {
    anyhow!("{why}. Nothing was changed.")
}

/// One run of `add`.
struct Setup<'a, B: UserBackend> {
    admin: &'a Admin<'a, B>,
    request: &'a AddRequest,
    /// What is done. Saved before a request that makes something, and after
    /// each step.
    record: SetupRecord,
    /// `record` came from an earlier run.
    resumed: bool,
    /// The password that this run gave the account, until its file is written.
    password: Option<Password>,
    /// A create request was sent and its answer is not recorded, so what it
    /// made, if anything, stops the next run.
    create_sent: bool,
    /// ArangoDB answered that it made the database, and its id is not read yet.
    /// When a run stops here, the next one is refused.
    id_missing: bool,
    /// The entry that was there, when its certificate is not the recorded one.
    kept: Option<FileEntry>,
}

impl<'a, B: UserBackend> Setup<'a, B> {
    /// Read the record of an earlier run, or begin a new one. Nothing is saved.
    fn open(admin: &'a Admin<'a, B>, request: &'a AddRequest) -> Result<Self> {
        let earlier = admin.users.record(&request.name)?;
        let resumed = earlier.is_some();
        let record = match earlier {
            Some(record) => record,
            None => SetupRecord {
                format: RECORD_FORMAT.into(),
                name: request.name.clone(),
                database: request.database.clone(),
                database_id: None,
                tier: request.tier,
                schema_sha256: request.schema_sha256.clone(),
                service_account: admin.service_account.clone(),
                setup_id: random_hex(16)?,
                next: AddStep::Account,
                in_flight: false,
                token_sha256: None,
                cert_sha256: None,
                cert_not_after: None,
            },
        };
        Ok(Self {
            admin,
            request,
            record,
            resumed,
            password: None,
            create_sent: false,
            id_missing: false,
            kept: None,
        })
    }

    async fn run(&mut self) -> Result<()> {
        self.check().await?;
        // Whatever the record says, a run that reports success has set the
        // grants and checked them itself (s35).
        self.record.next = self.record.next.min(AddStep::Grants);
        self.steps().await.map_err(|e| {
            let what_now = self.what_now(&e);
            e.context(what_now)
        })
    }

    /// What the operator can do after `error` stopped the steps. It promises a
    /// second run only where that run is not refused.
    fn what_now(&self, error: &anyhow::Error) -> String {
        let (name, remove) = (&self.request.name, self.remove_command());
        // Without a database this is the setup of `transfer --new`, and
        // `user add` always asks for one.
        let command = match self.request.database {
            Some(_) => "hades user add",
            None => "hades user transfer",
        };
        let next = if !self.create_sent {
            format!(
                "Run the same `{command}` again to finish it, or `{remove}` to clear it. \
                 Neither drops a database"
            )
        } else if self.id_missing || name_is_taken(error) {
            format!(
                "`{command}` is refused for this user until the setup is cleared with \
                 `{remove}`"
            )
        } else {
            format!(
                "If ArangoDB did not make what this run last asked for, the same `{command}` \
                 finishes the setup. If it did, that is refused, and `{remove}` clears the setup"
            )
        };
        format!("the setup of user '{name}' stopped. {next}")
    }

    fn remove_command(&self) -> String {
        format!("hades user remove {} --force", self.request.name)
    }

    // ── the checks ─────────────────────────────────────────────────

    /// Every refusal. Nothing is written here, on disk or in ArangoDB.
    async fn check(&self) -> Result<()> {
        self.check_same_setup()?;
        self.check_clients_file()?;
        self.check_credentials()?;

        let (arango, name) = (self.admin.arango, &self.request.name);
        let service = &self.admin.service_account;
        if !arango.account_exists(service).await? {
            return Err(refusal(format!(
                "the shared account '{service}' does not exist on this server"
            )));
        }
        let exists = arango.account_exists(name).await?;
        self.check_ours("account", name, AddStep::Account, exists)?;
        if let Some(database) = &self.request.database {
            let exists = arango.database_exists(database).await?;
            self.check_ours("database", database, AddStep::Database, exists)?;
            if self.record.next > AddStep::Database {
                self.check_id(database).await?;
                self.check_mark(database).await?;
            }
        }
        Ok(())
    }

    /// A second run must ask for what the first one began.
    fn check_same_setup(&self) -> Result<()> {
        let (record, request) = (&self.record, self.request);
        let other = if record.database != request.database {
            "its database"
        } else if record.tier != request.tier {
            "its tier"
        } else if record.schema_sha256 != request.schema_sha256 {
            "its schema"
        } else if record.service_account != self.admin.service_account {
            "its shared account"
        } else {
            return Ok(());
        };
        let database = match &record.database {
            Some(database) => format!("--db {database}"),
            None => "no database".into(),
        };
        let tier = clap::ValueEnum::to_possible_value(&record.tier);
        Err(refusal(format!(
            "a setup of user '{}' is unfinished. It was started with {database} and tier {}, with \
             the shared account '{}', and this run differs in {other}. Run it as it was started, \
             or clear it with `{}`",
            record.name,
            tier.as_ref().map_or("unknown", |t| t.get_name()),
            record.service_account,
            self.remove_command()
        )))
    }

    /// No entry stands in the way. An entry that this setup wrote itself does
    /// not, whatever certificate it lists now: the run stopped after the save, or
    /// the save failed after its rename.
    fn check_clients_file(&self) -> Result<()> {
        let (name, path) = (&self.request.name, self.admin.clients_file.display());
        let doc = ClientsDoc::load_or_new(&self.admin.clients_file)?;
        if let Some(entry) = doc.entry(name)
            && !self.wrote(entry)
        {
            if let Some(why) = acts_on_a_user(entry) {
                return Err(refusal(format!("{why}. Name another user")));
            }
            return Err(refusal(format!("user '{name}' is already in {path}")));
        }
        // The account that every user's database is closed to is not a user's
        // own: with a wrong one here the daemon's account would be let in.
        let service = &self.admin.service_account;
        if let Some(user) = doc
            .entries()
            .iter()
            .find(|e| e.arango_user.as_ref() == Some(service))
        {
            return Err(refusal(format!(
                "--service-account '{service}' is not the shared account: it is the account of \
                 client '{}' in {path}",
                user.name
            )));
        }
        for other in doc.entries().iter().filter(|e| e.name != *name) {
            let held = if other.arango_user.as_ref() == Some(name) {
                format!("the ArangoDB account '{name}'")
            } else if let Some(database) = &self.request.database
                && other.default_db.as_ref() == Some(database)
            {
                format!("the database '{database}'")
            } else {
                continue;
            };
            return Err(refusal(format!(
                "client '{}' in {path} already has {held}",
                other.name
            )));
        }
        Ok(())
    }

    /// Something at the path for the secrets is there only when this setup
    /// wrote it.
    fn check_credentials(&self) -> Result<()> {
        let credentials = &self.request.credentials;
        check_place(
            credentials,
            self.admin.users.path(),
            &self.admin.clients_file,
        )
        .and_then(|()| match credentials {
            Credentials::TokenFile(path) => self.holds_own_token(path).map(drop),
            Credentials::IdentityDir { dir, .. } => self.holds_own_identity(dir).map(drop),
        })
        .map_err(|e| refusal(format!("{e:#}")))
    }

    /// Whether the token file is there. One that this setup did not write is an
    /// error.
    fn holds_own_token(&self, path: &Path) -> Result<bool> {
        let Some(hash) = token_file_hash(path)? else {
            return Ok(false);
        };
        // "Newest", because after a change of flag the token of an earlier run is
        // of this setup too, and the record no longer has its hash (g9).
        let why = if self.record.token_sha256 != Some(hash) {
            "it does not hold the newest token of this setup"
        } else if self.record.cert_sha256.is_some() {
            // No use without the key beside it.
            "its token belongs to an identity folder"
        } else {
            return Ok(true);
        };
        bail!(
            "token file {} exists, and {why}. It is never overwritten: remove it, or name another \
             file",
            path.display()
        )
    }

    /// As [`Self::holds_own_token`], for the identity folder. It is this setup's
    /// when both its hashes are the recorded ones, and it must be whole.
    fn holds_own_identity(&self, dir: &Path) -> Result<bool> {
        let what_to_do = "It is never written into: remove it, or name another folder";
        let found = identity_dir_hashes(dir).map_err(|e| anyhow!("{e:#}. {what_to_do}"))?;
        let Some((cert, token)) = found else {
            return Ok(false);
        };
        ensure!(
            self.record.cert_sha256 == Some(cert.to_string())
                && self.record.token_sha256 == Some(token),
            "identity folder {} exists, and it does not hold the newest certificate and token of \
             this setup. {what_to_do}",
            dir.display()
        );
        Ok(true)
    }

    /// Whether `made`, an account or a database that `step` makes, may be used.
    fn check_ours(&self, what: &str, made: &str, step: AddStep, exists: bool) -> Result<()> {
        let remove = self.remove_command();
        let why = match (exists, self.record.next > step) {
            (true, true) | (false, false) => return Ok(()),
            (true, false) if self.record.next == step && self.record.in_flight => {
                // Only what is known: the run may have died before the grant.
                let wall = if step == AddStep::Database {
                    format!(
                        "If the earlier run got as far as its first request, the shared account \
                         '{}' holds `none` on it, and the clearing leaves that as it is. ",
                        self.record.service_account
                    )
                } else {
                    String::new()
                };
                format!(
                    "the earlier run stopped while {what} '{made}' was being made. It exists now, \
                     and this command cannot tell who made it. {wall}Clear the setup with \
                     `{remove}`"
                )
            }
            (true, false) => {
                let what = if what == "account" {
                    "ArangoDB account"
                } else {
                    what
                };
                format!("{what} '{made}' exists and this command did not make it")
            }
            (false, true) => format!(
                "this setup made {what} '{made}' and it is gone. Clear the setup with `{remove}`"
            ),
        };
        Err(refusal(why))
    }

    /// Whether the database is the very one that the earlier run made. It may
    /// have been dropped and made again under the name since, and before the
    /// mark is written only the id shows that (s35).
    ///
    /// Asked before the mark, so nothing is read from a database that is not
    /// this setup's.
    async fn check_id(&self, database: &str) -> Result<()> {
        let remove = self.remove_command();
        let Some(made) = &self.record.database_id else {
            return Err(refusal(format!(
                "the setup record of user '{}' does not hold the id of database '{database}', so \
                 nothing proves that this setup made it. Clear the setup with `{remove}`",
                self.record.name
            )));
        };
        // A server that did not answer is no reason to clear anything.
        let found = self.admin.arango.database_id(database).await.map_err(|e| {
            refusal(format!(
                "database '{database}' could not be compared with the one that this setup made: \
                 {e:#}. If ArangoDB did not answer, run the same command again. If it answered \
                 without an id, clear the setup with `{remove}`"
            ))
        })?;
        ensure!(
            found == *made,
            refusal(format!(
                "database '{database}' is not the one that this setup made: its id is '{found}', \
                 and the setup record has '{made}'. It was dropped and made again since. Clear \
                 the setup with `{remove}`"
            ))
        );
        Ok(())
    }

    /// What the database itself says. A `transfer` may have moved it, and the
    /// user of the database can change its mark.
    ///
    /// Before the first write and not only before the mark's, so nothing goes
    /// into a database that carries another mark.
    async fn check_mark(&self, database: &str) -> Result<()> {
        // A mark that is not valid fails every run, so the way out is named. A
        // server that did not answer is no reason to clear anything.
        let mark = self.admin.arango.read_mark(database).await.map_err(|e| {
            refusal(format!(
                "the mark of database '{database}' could not be read: {e:#}. If ArangoDB did not \
                 answer, run the same command again. If the mark is not valid, clear the setup \
                 with `{}`",
                self.remove_command()
            ))
        })?;
        let why = match mark {
            // The owner too: a transfer keeps the `setup_id`.
            Some(mark)
                if mark.setup_id == self.record.setup_id
                    && mark.owner.as_ref() == Some(&self.request.name) =>
            {
                return Ok(());
            }
            // The step that writes it is not acknowledged.
            None if self.record.next <= AddStep::Mark => return Ok(()),
            Some(_) => "it carries the mark of another setup or owner",
            None => "this setup marked it and the mark is missing",
        };
        Err(refusal(format!(
            "database '{database}' is not the one that this setup made: {why}. Clear the setup \
             with `{}`",
            self.remove_command()
        )))
    }

    // ── the steps ──────────────────────────────────────────────────

    /// From the first step that is not done to the last.
    async fn steps(&mut self) -> Result<()> {
        let (arango, name) = (self.admin.arango, &self.request.name);
        loop {
            match self.record.next {
                AddStep::Account => self.create_account().await?,
                AddStep::PasswordFile => self.write_password().await?,
                AddStep::Database => self.create_walled(self.database()?).await?,
                AddStep::Schema => {
                    let schema = self.request.schema.as_ref();
                    let schema = schema.context("this setup has no schema")?;
                    arango.apply_schema(self.database()?, schema).await?;
                    self.done(AddStep::Mark)?;
                }
                AddStep::Mark => {
                    let mark = Mark {
                        setup_id: self.record.setup_id.clone(),
                        owner: Some(name.clone()),
                        made_at: chrono::Utc::now().to_rfc3339(),
                    };
                    arango.write_mark(self.database()?, &mark).await?;
                    self.done(AddStep::Grants)?;
                }
                AddStep::Grants => self.set_grants().await?,
                AddStep::Client => self.write_client()?,
                AddStep::Done => {
                    // An entry that was taken out by hand can have left one. It
                    // is out of date by its own words, and goes so that nobody
                    // wonders about it (g9).
                    self.admin.users.remove_rotation_record(name)?;
                    self.admin.users.remove_record(name)?;
                    return Ok(());
                }
            }
        }
    }

    /// The database of the steps that have one. Without one they are skipped,
    /// so only a record that was edited by hand gets the error.
    fn database(&self) -> Result<&'a str> {
        let database = self.request.database.as_deref();
        database.context("the setup record names a database step, and this setup has no database")
    }

    /// Record that the request of this step is about to be sent. From here
    /// until its answer is recorded, nobody can tell whether it took effect.
    fn announce(&mut self) -> Result<()> {
        self.record.in_flight = true;
        self.admin.users.save_record(&self.record)
    }

    /// Record that every step before `next` is done.
    fn done(&mut self, next: AddStep) -> Result<()> {
        self.record.next = next;
        self.record.in_flight = false;
        self.admin.users.save_record(&self.record)?;
        self.create_sent = false;
        Ok(())
    }

    async fn create_account(&mut self) -> Result<()> {
        self.announce()?;
        let password = random_secret()?;
        let name = &self.request.name;
        self.create_sent = true;
        self.admin.arango.create_account(name, &password).await?;
        self.password = Some(password);
        self.done(AddStep::PasswordFile)
    }

    async fn write_password(&mut self) -> Result<()> {
        let name = &self.request.name;
        let password = match self.password.take() {
            Some(password) => password,
            // An earlier run made the account, and only its memory held the
            // password.
            None => {
                let password = random_secret()?;
                self.admin.arango.set_password(name, &password).await?;
                password
            }
        };
        // A `<name>.password` that is there without a record is replaced: the
        // checks have just shown that no account of that name existed and that
        // no client entry names one, so the file belongs to nobody.
        self.admin.users.write_password(name, &password)?;
        self.done(if self.request.database.is_some() {
            AddStep::Database
        } else {
            AddStep::Grants
        })
    }

    /// Shut the shared account out of the new database, then make it.
    ///
    /// That account holds `rw` on `_system`, which in ArangoDB 3.12 is admin
    /// over every database where it has no explicit grant. Made first, the
    /// database would be open to it until the grant arrived. ArangoDB keeps a
    /// grant on a database that does not exist yet, so there is no such moment:
    /// `server_a_grant_set_before_its_database_exists` pins that (s35).
    ///
    /// The record is saved before the grant, because the server's listing does
    /// not show a grant on a database that was then never made. It gets the id
    /// of the database in the save that ends this step, so a record past this
    /// step always says which database it means (s35).
    async fn create_walled(&mut self, database: &str) -> Result<()> {
        self.announce()?;
        self.wall(database)
            .await
            .with_context(|| format!("database '{database}' was not made"))?;
        self.create_sent = true;
        if let Err(e) = self.admin.arango.create_database(database).await {
            return Err(self.not_made(database, e));
        }
        // Without the id the record stays at this step, and the next run
        // refuses the database: nothing would tell it from another of its name.
        self.id_missing = true;
        let id = self.admin.arango.database_id(database).await;
        let id = id.with_context(|| {
            format!("database '{database}' was made, and nothing recorded identifies it")
        })?;
        self.id_missing = false;
        self.record.database_id = Some(id);
        self.done(AddStep::Schema)
    }

    /// What a failed `create_database` means, now that the grant is set.
    fn not_made(&self, database: &str, e: anyhow::Error) -> anyhow::Error {
        let service = &self.admin.service_account;
        if name_is_taken(&e) {
            // Something else made it after the checks. No other path of `add`
            // changes anything about a database that is not its own.
            return e.context(format!(
                "database '{database}' was made by something else while this run was at work. \
                 This command did not make it and will not use it, but this run set the shared \
                 account's grant on it: '{service}' now holds `none` there. What it held before \
                 is not known. To give it the access it must have, set that grant as root: `PUT \
                 /_api/user/{service}/database/{database}` with {{\"grant\": \"ro\"}}, \"rw\" or \
                 \"none\". Removing the grant instead leaves '{service}' with full access through \
                 `_system`"
            ));
        }
        e.context(format!(
            "it is not known whether ArangoDB made database '{database}'. The shared account \
             '{service}' holds `none` on it"
        ))
    }

    async fn wall(&self, database: &str) -> Result<()> {
        let service = &self.admin.service_account;
        let arango = self.admin.arango;
        arango.set_grant(service, database, Grant::None).await
    }

    async fn set_grants(&mut self) -> Result<()> {
        let (arango, name) = (self.admin.arango, &self.request.name);
        let database = self.request.database.as_deref();
        if let Some(database) = database {
            self.wall(database).await?;
            arango.set_grant(name, database, Grant::Rw).await?;
        }
        arango.set_grant(name, "_system", Grant::None).await?;
        let service = &self.admin.service_account;
        let differences = grant_differences(arango, name, database, service).await?;
        ensure!(
            differences.is_empty(),
            "the grants of user '{name}' are not what they must be: {}",
            differences.join("; ")
        );
        self.done(AddStep::Client)
    }

    /// The entry that this setup writes. `None` before it has a token.
    fn own_entry(&self) -> Option<FileEntry> {
        Some(FileEntry {
            name: self.request.name.clone(),
            tier: self.request.tier,
            token_sha256: self.record.token_sha256.clone()?,
            default_db: self.request.database.clone(),
            arango_user: Some(self.request.name.clone()),
            agent_of: None,
            cert_sha256: self.record.cert_sha256.clone(),
            cert_not_after: self.record.cert_not_after.clone(),
        })
    }

    /// Whether this setup wrote `entry`. The certificate is not compared: an
    /// operator may list one by hand, or take one out, before the setup is
    /// finished. That must not leave `user remove` as the only way out of a user
    /// that works (g9). The token shows whose entry it is, since no other setup
    /// has it.
    fn wrote(&self, entry: &FileEntry) -> bool {
        self.own_entry().is_some_and(|own| {
            *entry
                == FileEntry {
                    cert_sha256: entry.cert_sha256.clone(),
                    cert_not_after: entry.cert_not_after.clone(),
                    ..own
                }
        })
    }

    /// The user's secrets and the entry. The hashes are in the record before
    /// the secrets are on disk, so a second run knows them as its own.
    fn write_client(&mut self) -> Result<()> {
        let admin = self.admin;
        let name = &self.request.name;
        let mut doc = ClientsDoc::load_or_new(&admin.clients_file)?;
        // What the operator listed stays, and no secret is made for it: a new
        // token would have to replace the entry, and the certificate with it.
        if let Some(entry) = doc.entry(name)
            && self.wrote(entry)
            && Some(entry) != self.own_entry().as_ref()
        {
            self.kept = Some(entry.clone());
            return self.done(AddStep::Done);
        }
        let written = match &self.request.credentials {
            Credentials::TokenFile(path) => self.holds_own_token(path)?,
            Credentials::IdentityDir {
                dir, endpoint_cert, ..
            } => {
                let own = self.holds_own_identity(dir)?;
                if own {
                    update_endpoint_cert(dir, endpoint_cert)?;
                }
                own
            }
        };
        if !written {
            // The entry of a token that is lost goes first. With the new hash
            // recorded and the old entry still there, the next run would not
            // know that entry as its own.
            if doc.entry(name).is_some() && doc.entry(name) == self.own_entry().as_ref() {
                doc.remove(name)?;
                doc.save(admin.users.gid())?;
            }
            self.write_credentials()?;
        }
        let own = self.own_entry().context("this setup has no token")?;
        if doc.entry(name) != Some(&own) {
            doc.add(own)?;
            doc.save(admin.users.gid())?;
        }
        self.done(AddStep::Done)
    }

    /// Make the secrets, record their hashes, then write them. An earlier run
    /// may have been given the other flag, so all three fields of the record are
    /// set in one save: a certificate never stays beside a token that was not
    /// made with it (g9).
    fn write_credentials(&mut self) -> Result<()> {
        let users = &self.admin.users;
        let token = random_secret()?;
        self.record.token_sha256 = Some(sha256_hex(&token));
        match &self.request.credentials {
            Credentials::TokenFile(path) => {
                self.record.cert_sha256 = None;
                self.record.cert_not_after = None;
                users.save_record(&self.record)?;
                write_token_file(path, &token)
            }
            Credentials::IdentityDir {
                dir,
                endpoint_cert,
                today,
            } => {
                let issued = issue(&self.request.name, *today)?;
                self.record.cert_sha256 = Some(issued.fingerprint().to_string());
                self.record.cert_not_after = Some(issued.not_after().to_string());
                users.save_record(&self.record)?;
                write_identity_dir(dir, &issued, &token, endpoint_cert)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    use hades_core::test_support::with_auth_server;

    use super::*;
    use crate::commands::user::testing::{Fx, ServerFx};
    use crate::commands::user_arango::testing::FakeArango;
    use crate::commands::user_arango::{MARK_COLLECTION, UserBackend};
    use crate::commands::user_certs::testing::{
        another_endpoint_cert, endpoint_cert, holds_endpoint_cert, key_fits,
    };
    use crate::commands::user_certs::{CERT_FILE, ENDPOINT_FILE, KEY_FILE, TOKEN_FILE};
    use crate::commands::user_store::effective_uid;

    const CLEAN_WRITES: [&str; 8] = [
        "create_account laptop",
        "set_grant hades laptop_kb none",
        "create_database laptop_kb",
        "apply_schema laptop_kb",
        "write_mark laptop_kb",
        "set_grant hades laptop_kb none",
        "set_grant laptop laptop_kb rw",
        "set_grant laptop _system none",
    ];

    fn to(token_file: &Path) -> Credentials {
        Credentials::TokenFile(token_file.into())
    }

    /// The calls of a run that nothing stops.
    async fn clean_calls() -> Vec<String> {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.calls()
    }

    /// A first run that stopped at the first `call`, and its error.
    async fn stopped_at(call: &str) -> (Fx, String) {
        let at = clean_calls().await.iter().position(|c| c == call);
        let fx = Fx::new();
        fx.arango
            .fail_on(at.unwrap_or_else(|| panic!("no '{call}'")) + 1);
        let m = failure(&fx, "laptop_kb").await;
        (fx, m)
    }

    /// The whole message of an `add` of `laptop` that must fail.
    async fn failure(fx: &Fx, database: &str) -> String {
        format!("{:#}", fx.add("laptop", database).await.unwrap_err())
    }

    /// As [`failure`], for a refusal: nothing was written, and it says so.
    async fn refusal(fx: &Fx, database: &str) -> String {
        let before = fx.arango.writes();
        let m = failure(fx, database).await;
        assert_eq!(fx.arango.writes(), before, "{m}");
        assert!(m.ends_with("Nothing was changed."), "{m}");
        m
    }

    fn record(fx: &Fx) -> SetupRecord {
        fx.admin().users.record("laptop").unwrap().unwrap()
    }

    fn save_record(fx: &Fx, record: &SetupRecord) {
        fx.admin().users.save_record(record).unwrap();
    }

    fn token_path(fx: &Fx) -> PathBuf {
        fx.token_dir().join("laptop.token")
    }

    /// A first run that stopped in the `Client` step after the token file: the
    /// folder of the clients file is not there. It is back when this returns.
    async fn stopped_after_the_token_file() -> (Fx, String) {
        let fx = Fx::new();
        let folder = fx.clients_file().parent().unwrap().to_path_buf();
        std::fs::remove_dir(&folder).unwrap();
        let m = failure(&fx, "laptop_kb").await;
        std::fs::create_dir(&folder).unwrap();
        // Set explicitly: with some umasks its group could write in it.
        let mode = std::fs::Permissions::from_mode(0o700);
        std::fs::set_permissions(&folder, mode).unwrap();
        assert!(token_path(&fx).exists(), "stopped before the token: {m}");
        assert!(!fx.clients_file().exists());
        (fx, m)
    }

    /// A finished setup whose record is there again, as after a stop between
    /// the save of the clients file and the removal of the record.
    async fn stopped_before_the_record_was_removed() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let schema_sha256 = fx.request("laptop", Some("laptop_kb")).schema_sha256;
        save_record(
            &fx,
            &SetupRecord {
                format: RECORD_FORMAT.into(),
                name: "laptop".into(),
                database: Some("laptop_kb".into()),
                database_id: Some((*fx.arango).database_id("laptop_kb").await.unwrap()),
                tier: ClientTier::Read,
                schema_sha256,
                service_account: "hades".into(),
                setup_id: fx.arango.mark("laptop_kb").unwrap().setup_id,
                next: AddStep::Client,
                in_flight: false,
                token_sha256: token_file_hash(&token_path(&fx)).unwrap(),
                cert_sha256: None,
                cert_not_after: None,
            },
        );
        fx
    }

    // ── a run that nothing stops ───────────────────────────────────

    #[tokio::test]
    async fn add_makes_everything_in_the_design_order() {
        let fx = Fx::new();
        let outcome = fx.add("laptop", "laptop_kb").await.unwrap();
        assert!(!outcome.resumed);
        assert_eq!(fx.arango.writes(), CLEAN_WRITES);
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_user_without_a_database_gets_no_database_steps() {
        let fx = Fx::new();
        fx.add_without_database("laptop").await.unwrap();
        assert_eq!(
            fx.arango.writes(),
            ["create_account laptop", "set_grant laptop _system none"]
        );
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        let entry = doc.entry("laptop").unwrap();
        assert_eq!(entry.default_db, None);
        assert_eq!(entry.arango_user.as_deref(), Some("laptop"));
        assert!(fx.admin().users.record("laptop").unwrap().is_none());
    }

    #[tokio::test]
    async fn a_second_user_joins_the_first() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add("reader", "reader_kb").await.unwrap();
        fx.assert_finished("laptop", "laptop_kb");
        fx.assert_finished("reader", "reader_kb");
    }

    // ── the wall (s35 Ruling 15) ───────────────────────────────────

    #[tokio::test]
    async fn the_shared_account_is_shut_out_before_the_database_exists() {
        let writes = {
            let fx = Fx::new();
            fx.add("laptop", "laptop_kb").await.unwrap();
            fx.arango.writes()
        };
        let at = |write: &str| writes.iter().position(|w| w == write).unwrap();
        assert!(at("set_grant hades laptop_kb none") < at("create_database laptop_kb"));
    }

    #[tokio::test]
    async fn a_failed_wall_stops_add_before_the_database_is_made() {
        let (fx, m) = stopped_at("set_grant hades laptop_kb none").await;
        assert_eq!(fx.arango.writes(), CLEAN_WRITES[..2]);
        assert!(!fx.arango.has_database("laptop_kb"));
        for part in [
            "database 'laptop_kb' was not made",
            "same `hades user add` again",
            "hades user remove laptop --force",
        ] {
            assert!(m.contains(part), "{part}: {m}");
        }
        // The grant may have arrived, and the server does not list it, so the
        // record is what names the database.
        let record = record(&fx);
        assert_eq!((record.next, record.in_flight), (AddStep::Database, true));

        fx.arango.clear();
        assert!(fx.add("laptop", "laptop_kb").await.unwrap().resumed);
        assert_eq!(fx.arango.writes(), CLEAN_WRITES[1..]);
        fx.assert_finished("laptop", "laptop_kb");
    }

    /// Something makes the database between the checks and the create request.
    /// `Setup::steps` without the checks is that moment.
    #[tokio::test]
    async fn a_database_made_during_the_run_is_not_used() {
        let fx = Fx::with(FakeArango::new().with_database("laptop_kb"));
        let admin = fx.admin();
        let request = fx.request("laptop", Some("laptop_kb"));
        let mut setup = Setup::open(&admin, &request).unwrap();
        let e = setup.steps().await.unwrap_err();
        let m = format!("{e:#}");
        for part in [
            "database 'laptop_kb' was made by something else",
            "did not make it and will not use it",
            "'hades' now holds `none` there",
            "What it held before is not known",
            "PUT /_api/user/hades/database/laptop_kb",
            "Removing the grant instead leaves 'hades' with full access through `_system`",
        ] {
            assert!(m.contains(part), "{part}: {m}");
        }
        // It would open the database to the shared account.
        assert!(!m.contains("DELETE"), "{m}");
        // The next run is refused, so none is promised.
        let what_now = setup.what_now(&e);
        assert!(what_now.contains("is refused for this user"), "{what_now}");
        assert!(what_now.contains("hades user remove laptop --force"));
        assert!(!what_now.contains("finish"), "{what_now}");
        assert_eq!(fx.arango.writes(), CLEAN_WRITES[..3]);
        drop(admin);
        // Nor by the next run.
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("cannot tell who made it"), "{m}");
    }

    // ── a second run ───────────────────────────────────────────────

    /// Any but the read of the new database's id.
    #[tokio::test]
    async fn a_stop_at_any_arangodb_call_is_finished_by_a_second_run() {
        let mut cut_off = 0;
        for stop in 1..=clean_calls().await.len() {
            let fx = Fx::new();
            fx.arango.fail_on(stop);
            fx.add("laptop", "laptop_kb")
                .await
                .expect_err("the first run stops");
            // The password file is written after the account and before the
            // database.
            let has_file = fx.admin().users.password_path("laptop").exists();
            assert_eq!(has_file, fx.arango.has_account("laptop"), "stop {stop}");
            if stopped_before_the_id(&fx) {
                cut_off += 1;
                refusal(&fx, "laptop_kb").await;
                continue;
            }
            fx.add("laptop", "laptop_kb")
                .await
                .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
            fx.assert_finished("laptop", "laptop_kb");
        }
        assert_eq!(cut_off, 1, "only the read of the id cannot be made up for");
    }

    #[tokio::test]
    async fn a_stop_at_any_call_of_a_user_without_a_database_is_finished_too() {
        let clean = Fx::new();
        clean.add_without_database("laptop").await.unwrap();
        for stop in 1..=clean.arango.calls().len() {
            let fx = Fx::new();
            fx.arango.fail_on(stop);
            fx.add_without_database("laptop").await.unwrap_err();
            fx.add_without_database("laptop")
                .await
                .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
            assert_eq!(fx.arango.grant("laptop", "_system"), Grant::None);
            assert!(fx.admin().users.record("laptop").unwrap().is_none());
        }
    }

    /// Only memory held the first password, so the second run sets a new one.
    #[tokio::test]
    async fn a_stop_before_the_password_file_gets_a_new_password() {
        let fx = Fx::new();
        let path = fx.admin().users.password_path("laptop");
        std::fs::create_dir(&path).unwrap();
        failure(&fx, "laptop_kb").await;
        assert_eq!(fx.arango.writes(), ["create_account laptop"]);
        assert_eq!(record(&fx).next, AddStep::PasswordFile);
        std::fs::remove_dir(&path).unwrap();

        fx.arango.clear();
        fx.add("laptop", "laptop_kb").await.unwrap();
        assert_eq!(fx.arango.writes()[0], "set_password laptop");
        assert_eq!(fx.arango.writes()[1..], CLEAN_WRITES[1..]);
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_stop_after_the_token_file_keeps_the_token() {
        let (fx, _) = stopped_after_the_token_file().await;
        let token = std::fs::read(token_path(&fx)).unwrap();
        fx.add("laptop", "laptop_kb").await.unwrap();
        // No operands in the message: they are the token.
        assert!(std::fs::read(token_path(&fx)).unwrap() == token);
        // That the entry holds its hash is one of these checks.
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_token_file_that_is_gone_gets_a_new_token() {
        let (fx, _) = stopped_after_the_token_file().await;
        let first = record(&fx).token_sha256;
        std::fs::remove_file(token_path(&fx)).unwrap();
        fx.add("laptop", "laptop_kb").await.unwrap();
        assert_ne!(token_file_hash(&token_path(&fx)).unwrap(), first);
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_stop_before_the_record_is_removed_adds_no_second_entry() {
        for next in [AddStep::Client, AddStep::Done] {
            let fx = stopped_before_the_record_was_removed().await;
            save_record(
                &fx,
                &SetupRecord {
                    next,
                    ..record(&fx)
                },
            );
            let token = std::fs::read(token_path(&fx)).unwrap();
            let clients = std::fs::read(fx.clients_file()).unwrap();
            // Something opened the database again since. A run that says
            // "done" has set and checked the grants itself.
            fx.arango
                .set_grant("hades", "laptop_kb", Grant::Rw)
                .await
                .unwrap();
            assert!(fx.add("laptop", "laptop_kb").await.unwrap().resumed);
            let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            assert_eq!(doc.entries().len(), 1);
            assert!(std::fs::read(token_path(&fx)).unwrap() == token);
            assert_eq!(std::fs::read(fx.clients_file()).unwrap(), clients);
            fx.assert_finished("laptop", "laptop_kb");
        }
    }

    /// The entry is this setup's own, and its token is lost. The old entry goes
    /// before the new token is recorded, so a stop anywhere in between leaves a
    /// state that the next run knows.
    #[tokio::test]
    async fn an_own_entry_whose_token_file_is_gone_gets_a_new_token() {
        let fx = stopped_before_the_record_was_removed().await;
        let first = token_file_hash(&token_path(&fx)).unwrap();
        std::fs::remove_file(token_path(&fx)).unwrap();
        // The first try stops at the new token file: its folder is gone.
        std::fs::remove_dir(fx.token_dir()).unwrap();
        let admin = fx.admin();
        let request = AddRequest {
            credentials: to(&token_path(&fx)),
            ..AddRequest::new(
                "laptop",
                Some("laptop_kb"),
                ClientTier::Read,
                None,
                to(&fx.clients_file()),
                "hades",
            )
            .unwrap()
        };
        add(&admin, &request).await.unwrap_err();
        drop(admin);
        std::fs::create_dir(fx.token_dir()).unwrap();
        assert_eq!(
            ClientsDoc::load(&fx.clients_file())
                .unwrap()
                .entries()
                .len(),
            0
        );

        fx.add("laptop", "laptop_kb").await.unwrap();
        assert_ne!(token_file_hash(&token_path(&fx)).unwrap(), first);
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_second_run_with_another_database_is_refused() {
        // Review Focus 4.
        let (fx, _) = stopped_at("create_database laptop_kb").await;
        let m = refusal(&fx, "other_kb").await;
        assert!(m.contains("--db laptop_kb and tier read"), "{m}");
        assert!(m.contains("hades user remove laptop --force"), "{m}");
        assert!(!fx.arango.has_database("other_kb"));
    }

    #[tokio::test]
    async fn a_second_run_with_another_tier_or_schema_is_refused() {
        let (fx, _) = stopped_at("create_database laptop_kb").await;
        let mut tier = fx.request("laptop", Some("laptop_kb"));
        tier.tier = ClientTier::Provision;
        let mut schema = fx.request("laptop", Some("laptop_kb"));
        schema.schema_sha256 = Some("0".repeat(64));
        for (request, what) in [(tier, "its tier"), (schema, "its schema")] {
            let before = fx.arango.writes();
            let m = format!("{:#}", add(&fx.admin(), &request).await.unwrap_err());
            assert!(m.contains("--db laptop_kb and tier read"), "{m}");
            assert!(m.contains(what), "{m}");
            assert_eq!(fx.arango.writes(), before);
        }
    }

    /// The database is closed to the account that the setup started with. Under
    /// another one it would be open to that one until `Grants`.
    #[tokio::test]
    async fn a_second_run_with_another_shared_account_is_refused() {
        // `hades2` exists, so only the record stands in the way.
        let fx = Fx::with(FakeArango::new().with_account("hades2"));
        fx.arango.lose_ack("apply_schema");
        failure(&fx, "laptop_kb").await;
        assert_eq!(record(&fx).service_account, "hades");
        let before = fx.arango.writes();
        let mut admin = fx.admin();
        admin.service_account = "hades2".into();
        let request = fx.request("laptop", Some("laptop_kb"));
        let m = format!("{:#}", add(&admin, &request).await.unwrap_err());
        assert_eq!(fx.arango.writes(), before, "{m}");
        for part in [
            "the shared account 'hades'",
            "its shared account",
            "hades user remove laptop --force",
        ] {
            assert!(m.contains(part), "{part}: {m}");
        }
        assert!(m.ends_with("Nothing was changed."), "{m}");
        drop(admin);
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.assert_finished("laptop", "laptop_kb");
    }

    /// Every pair of stops: one in the first run, one in the second.
    #[tokio::test]
    async fn a_second_run_that_stops_is_finished_by_a_third() {
        for first in 1..=clean_calls().await.len() {
            for second in 1.. {
                let fx = Fx::new();
                fx.arango.fail_on(first);
                failure(&fx, "laptop_kb").await;
                if stopped_before_the_id(&fx) {
                    break;
                }
                fx.arango.fail_on(second);
                // The second run has fewer calls than `second`: no stop is left.
                let finished = fx.add("laptop", "laptop_kb").await.is_ok();
                assert!(second > 1 || !finished, "no second run was stopped");
                if !finished {
                    if stopped_before_the_id(&fx) {
                        refusal(&fx, "laptop_kb").await;
                        continue;
                    }
                    fx.add("laptop", "laptop_kb")
                        .await
                        .unwrap_or_else(|e| panic!("third run, {first} then {second}: {e:#}"));
                }
                fx.assert_finished("laptop", "laptop_kb");
                if finished {
                    break;
                }
            }
        }
    }

    #[tokio::test]
    async fn a_lost_answer_is_finished_except_for_the_two_creates() {
        let calls = clean_calls().await;
        let mut lost = Vec::new();
        for (at, call) in calls.iter().enumerate() {
            if !CLEAN_WRITES.contains(&call.as_str()) {
                continue;
            }
            lost.push(call.as_str());
            let fx = Fx::new();
            fx.arango.lose_answer_on(at + 1);
            let m = failure(&fx, "laptop_kb").await;
            assert!(
                m.contains(&format!("answer lost by the test: {call}")),
                "{m}"
            );
            if call.starts_with("create_") {
                let m = refusal(&fx, "laptop_kb").await;
                assert!(m.contains("cannot tell who made it"), "{call}: {m}");
            } else {
                assert!(m.contains("again to finish it"), "{call}: {m}");
                fx.add("laptop", "laptop_kb")
                    .await
                    .unwrap_or_else(|e| panic!("second run after a lost {call}: {e:#}"));
                fx.assert_finished("laptop", "laptop_kb");
            }
        }
        assert_eq!(lost, CLEAN_WRITES);
    }

    /// The fake's own marks are always valid, so a failed read stands in for
    /// one that is not.
    #[tokio::test]
    async fn a_mark_that_cannot_be_read_names_the_way_out() {
        let (fx, _) = stopped_at("apply_schema laptop_kb").await;
        // Two accounts, the database and its id are looked up before it.
        fx.arango.fail_on(5);
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("stopped by the test before: read_mark"), "{m}");
        assert!(m.contains("run the same command again"), "{m}");
        assert!(m.contains("hades user remove laptop --force"), "{m}");
    }

    // ── the last check before "done" ───────────────────────────────

    /// A run that the grant check stopped: no entry, so nobody can log in to
    /// the endpoint as this user, and a record, so a second run goes on.
    fn assert_stopped_at_the_grants(fx: &Fx, m: &str, difference: &str) {
        assert!(m.contains("are not what they must be"), "{m}");
        assert!(m.contains(difference), "{m}");
        assert!(!fx.clients_file().exists() && !token_path(fx).exists());
        assert_eq!(record(fx).next, AddStep::Grants);
    }

    #[tokio::test]
    async fn a_grant_that_no_step_repairs_stops_add() {
        let (fx, _) = stopped_at("set_grant laptop _system none").await;
        (*fx.arango)
            .set_grant("laptop", "*", Grant::Rw)
            .await
            .unwrap();
        let m = failure(&fx, "laptop_kb").await;
        assert_stopped_at_the_grants(&fx, &m, "'laptop' holds rw on every database by default");
    }

    #[tokio::test]
    async fn a_shared_account_that_is_not_shut_out_stops_add() {
        assert!(
            clean_calls()
                .await
                .contains(&"explicit_grants hades".into())
        );
        let fx = Fx::new();
        // Answered with success and without effect, so only the check can see it.
        fx.arango.ignore_grant("hades laptop_kb none");
        let m = failure(&fx, "laptop_kb").await;
        assert_stopped_at_the_grants(
            &fx,
            &m,
            "'hades' holds unset on 'laptop_kb', expected an explicit none",
        );
    }

    // ── nothing is adopted ─────────────────────────────────────────

    #[tokio::test]
    async fn what_something_else_made_is_never_adopted() {
        for (fx, needle) in [
            (
                Fx::with(FakeArango::new().with_account("laptop")),
                "ArangoDB account 'laptop' exists",
            ),
            (
                Fx::with(FakeArango::new().with_database("laptop_kb")),
                "database 'laptop_kb' exists",
            ),
        ] {
            let m = refusal(&fx, "laptop_kb").await;
            assert!(m.contains(needle) && m.contains("did not make it"), "{m}");
            assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
            assert!(fx.admin().users.record("laptop").unwrap().is_none());
        }
    }

    /// The record of a stopped run proves only what it acknowledges.
    #[tokio::test]
    async fn a_database_that_appeared_between_the_runs_is_not_adopted() {
        let fx = Fx::new();
        let path = fx.admin().users.password_path("laptop");
        std::fs::create_dir(&path).unwrap();
        failure(&fx, "laptop_kb").await;
        std::fs::remove_dir(&path).unwrap();
        // Something else, so past the counter.
        (*fx.arango).create_database("laptop_kb").await.unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        assert!(
            m.contains("database 'laptop_kb' exists") && m.contains("did not make it"),
            "{m}"
        );
    }

    #[tokio::test]
    async fn a_run_that_died_inside_a_create_request_is_not_adopted() {
        // Review Focus 5.
        for (method, what) in [
            ("create_account", "account 'laptop'"),
            ("create_database", "database 'laptop_kb'"),
        ] {
            let fx = Fx::new();
            fx.arango.lose_ack(method);
            let first = failure(&fx, "laptop_kb").await;
            let m = refusal(&fx, "laptop_kb").await;
            assert!(
                m.contains(&format!(
                    "the earlier run stopped while {what} was being made"
                )),
                "{m}"
            );
            assert!(
                m.contains(what) && m.contains("cannot tell who made it"),
                "{m}"
            );
            assert!(m.contains("hades user remove laptop --force"), "{m}");
            if method == "create_database" {
                assert!(first.contains("it is not known whether"), "{first}");
                assert!(!first.contains("made by something else"), "{first}");
                assert!(
                    m.contains(
                        "If the earlier run got as far as its first request, \
                         the shared account 'hades' holds `none` on it"
                    ),
                    "{m}"
                );
            }
            // It would open the database to the shared account.
            assert!(!m.contains("DELETE") && !first.contains("DELETE"), "{m}");
            // The first run does not promise what the second one refuses.
            assert!(!first.contains("again to finish it"), "{first}");
            assert!(first.contains("If it did, that is refused"), "{first}");
        }
    }

    /// Whether the run stopped between the answer that the database was made
    /// and the read of its id. That one stop cannot be finished.
    fn stopped_before_the_id(fx: &Fx) -> bool {
        let record = fx.admin().users.record("laptop").unwrap();
        fx.arango.has_database("laptop_kb")
            && record.is_some_and(|r| r.next == AddStep::Database && r.in_flight)
    }

    #[tokio::test]
    async fn the_id_of_the_database_is_recorded_when_it_is_made() {
        let calls = clean_calls().await;
        let made = calls.iter().position(|c| c == "create_database laptop_kb");
        assert_eq!(calls[made.unwrap() + 1], "database_id laptop_kb");
        let (fx, _) = stopped_at("apply_schema laptop_kb").await;
        let id = (*fx.arango).database_id("laptop_kb").await.unwrap();
        let record = record(&fx);
        assert_eq!((record.next, record.in_flight), (AddStep::Schema, false));
        assert_eq!(record.database_id, Some(id));
    }

    #[tokio::test]
    async fn an_id_that_cannot_be_read_leaves_the_record_in_flight() {
        let (fx, m) = stopped_at("database_id laptop_kb").await;
        for part in [
            "database 'laptop_kb' was made, and nothing recorded identifies it",
            "stopped by the test before: database_id laptop_kb",
            "is refused for this user until the setup is cleared",
            "hades user remove laptop --force",
        ] {
            assert!(m.contains(part), "{part}: {m}");
        }
        assert!(!m.contains("finish"), "{m}");
        let record = record(&fx);
        assert_eq!((record.next, record.in_flight), (AddStep::Database, true));
        assert_eq!(record.database_id, None);
        assert!(stopped_before_the_id(&fx));
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("cannot tell who made it"), "{m}");
        // The way out works, and the database stays.
        fx.remove("laptop").await.unwrap();
        assert!(fx.arango.has_database("laptop_kb"));
        fx.add("laptop", "second_kb").await.unwrap();
        fx.assert_finished("laptop", "second_kb");
    }

    /// Something else dropped the database and made another under its name.
    #[tokio::test]
    async fn a_database_made_again_under_the_name_is_not_adopted() {
        for call in [
            "apply_schema laptop_kb",
            "write_mark laptop_kb",
            "set_grant laptop laptop_kb rw",
        ] {
            // Also with this setup's own mark in it, as in a restored copy.
            for with_mark in [false, true] {
                let (fx, _) = stopped_at(call).await;
                let first = record(&fx);
                fx.arango.remake_database("laptop_kb");
                if with_mark {
                    let mark = Mark {
                        setup_id: first.setup_id.clone(),
                        owner: Some("laptop".into()),
                        made_at: "2026-12-24T00:00:00Z".into(),
                    };
                    (*fx.arango).write_mark("laptop_kb", &mark).await.unwrap();
                }
                let mark = fx.arango.mark("laptop_kb");
                fx.arango.clear();
                let m = refusal(&fx, "laptop_kb").await;
                assert!(
                    m.contains("database 'laptop_kb' is not the one that this setup made"),
                    "{m}"
                );
                assert!(m.contains("hades user remove laptop --force"), "{m}");
                // Nothing went into it, and it was not opened.
                assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
                let calls = fx.arango.calls();
                assert!(!calls.contains(&"read_mark laptop_kb".into()), "{calls:?}");
                assert!(!fx.arango.schema_applied("laptop_kb"));
                assert_eq!(fx.arango.mark("laptop_kb"), mark);
                assert_eq!(record(&fx), first);
            }
        }
    }

    #[tokio::test]
    async fn a_record_past_the_database_without_its_id_is_refused() {
        for call in ["apply_schema laptop_kb", "explicit_grants hades"] {
            let (fx, _) = stopped_at(call).await;
            let without = SetupRecord {
                database_id: None,
                ..record(&fx)
            };
            save_record(&fx, &without);
            fx.arango.clear();
            let m = refusal(&fx, "laptop_kb").await;
            assert!(
                m.contains("does not hold the id of database 'laptop_kb'"),
                "{m}"
            );
            assert!(m.contains("hades user remove laptop --force"), "{m}");
            let calls = fx.arango.calls();
            assert!(!calls.contains(&"read_mark laptop_kb".into()), "{calls:?}");
        }
    }

    /// A server that does not answer is no reason to clear anything.
    #[tokio::test]
    async fn an_id_that_cannot_be_compared_names_both_ways_on() {
        let (fx, _) = stopped_at("apply_schema laptop_kb").await;
        // Two accounts and the database are looked up before it.
        fx.arango.fail_on(4);
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("stopped by the test before: database_id"), "{m}");
        assert!(m.contains("run the same command again"), "{m}");
        assert!(m.contains("hades user remove laptop --force"), "{m}");
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_mark_of_another_setup_stops_a_second_run() {
        // Stopped at the first write that rests on the record alone, and at the
        // mark itself.
        for call in ["apply_schema laptop_kb", "write_mark laptop_kb"] {
            let (fx, _) = stopped_at(call).await;
            let foreign = Mark {
                setup_id: "0123abcd".into(),
                owner: Some("laptop".into()),
                made_at: "2026-12-24T00:00:00Z".into(),
            };
            (*fx.arango)
                .write_mark("laptop_kb", &foreign)
                .await
                .unwrap();
            let m = refusal(&fx, "laptop_kb").await;
            assert!(
                m.contains("'laptop_kb'") && m.contains("mark of another setup"),
                "{m}"
            );
            assert!(m.contains("hades user remove laptop --force"), "{m}");
            assert_eq!(fx.arango.mark("laptop_kb"), Some(foreign));
        }
    }

    #[tokio::test]
    async fn a_missing_mark_stops_every_grant_of_a_second_run() {
        let (fx, _) = stopped_at("write_mark laptop_kb").await;
        for next in [AddStep::Grants, AddStep::Client, AddStep::Done] {
            // The record says that the mark was written, and it is not there.
            save_record(
                &fx,
                &SetupRecord {
                    next,
                    ..record(&fx)
                },
            );
            let m = refusal(&fx, "laptop_kb").await;
            assert!(
                m.contains("'laptop_kb'") && m.contains("mark is missing"),
                "{m}"
            );
            assert!(m.contains("hades user remove laptop --force"), "{m}");
        }
        assert_eq!(fx.arango.grant("laptop", "laptop_kb"), Grant::Unset);
    }

    /// A transfer keeps the `setup_id`, so the owner is compared too.
    #[tokio::test]
    async fn a_database_that_went_to_another_owner_is_not_taken_back() {
        let (fx, _) = stopped_at("set_grant laptop laptop_kb rw").await;
        let moved = Mark {
            owner: Some("desk".into()),
            ..fx.arango.mark("laptop_kb").unwrap()
        };
        (*fx.arango).write_mark("laptop_kb", &moved).await.unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("mark of another setup or owner"), "{m}");
    }

    #[tokio::test]
    async fn what_this_setup_made_and_is_gone_is_not_made_again() {
        let (fx, _) = stopped_at("create_database laptop_kb").await;
        (*fx.arango).delete_account("laptop").await.unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        assert!(
            m.contains("this setup made account 'laptop' and it is gone"),
            "{m}"
        );

        let (fx, _) = stopped_at("create_database laptop_kb").await;
        save_record(
            &fx,
            &SetupRecord {
                next: AddStep::Schema,
                in_flight: false,
                ..record(&fx)
            },
        );
        let m = refusal(&fx, "laptop_kb").await;
        assert!(
            m.contains("this setup made database 'laptop_kb' and it is gone"),
            "{m}"
        );
    }

    // ── refusals before anything is made ───────────────────────────

    #[tokio::test]
    async fn a_missing_shared_account_stops_add_before_it_makes_anything() {
        // Review Focus 3.
        let fx = Fx::new();
        let mut admin = fx.admin();
        admin.service_account = "hadse".into();
        let request = fx.request("laptop", Some("laptop_kb"));
        let m = format!("{:#}", add(&admin, &request).await.unwrap_err());
        assert!(m.contains("'hadse' does not exist"), "{m}");
        assert!(m.ends_with("Nothing was changed."), "{m}");
        assert!(fx.arango.writes().is_empty());
        assert!(admin.users.record("laptop").unwrap().is_none());
    }

    fn write_clients(fx: &Fx, entry: &str) {
        let hash = "a".repeat(64);
        let content = format!("clients:\n  - tier: read\n    token_sha256: {hash}\n{entry}");
        std::fs::write(fx.clients_file(), content).unwrap();
        // Set explicitly: with some umasks a new file is writable by its group.
        let mode = std::fs::Permissions::from_mode(0o640);
        std::fs::set_permissions(fx.clients_file(), mode).unwrap();
    }

    #[tokio::test]
    async fn a_name_in_the_clients_file_is_refused() {
        let fx = Fx::new();
        write_clients(&fx, "    name: laptop\n");
        let m = refusal(&fx, "laptop_kb").await;
        let path = fx.clients_file();
        let want = format!("user 'laptop' is already in {}", path.display());
        assert!(m.contains(&want), "{m}");
        assert!(fx.arango.writes().is_empty());
    }

    /// With a record too: only an entry that this setup wrote is its own.
    #[tokio::test]
    async fn an_entry_that_this_setup_did_not_write_is_refused_on_a_second_run() {
        let (fx, _) = stopped_after_the_token_file().await;
        write_clients(
            &fx,
            "    name: laptop\n    arango_user: laptop\n    default_db: laptop_kb\n",
        );
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("user 'laptop' is already in"), "{m}");
    }

    #[tokio::test]
    async fn a_database_another_entry_holds_is_refused() {
        for entry in [
            "    name: reader\n    default_db: laptop_kb\n",
            "    name: reader\n    arango_user: reader\n    default_db: laptop_kb\n",
            "    name: reader\n    arango_user: laptop\n",
        ] {
            let fx = Fx::new();
            write_clients(&fx, entry);
            let m = refusal(&fx, "laptop_kb").await;
            assert!(m.contains("client 'reader'"), "{m}");
            assert!(fx.arango.writes().is_empty());
        }
    }

    #[tokio::test]
    async fn the_account_of_a_client_is_not_the_shared_account() {
        let fx = Fx::with(FakeArango::new().with_account("reader"));
        write_clients(&fx, "    name: desk\n    arango_user: reader\n");
        let mut admin = fx.admin();
        admin.service_account = "reader".into();
        let request = fx.request("laptop", Some("laptop_kb"));
        let m = format!("{:#}", add(&admin, &request).await.unwrap_err());
        assert!(
            m.contains("--service-account 'reader'") && m.contains("client 'desk'"),
            "{m}"
        );
        assert!(m.ends_with("Nothing was changed."), "{m}");
        assert!(fx.arango.writes().is_empty());
    }

    #[test]
    fn reserved_and_malformed_names_are_refused_before_arangodb() {
        let dir = tempfile::tempdir().unwrap();
        let token = dir.path().join("t");
        let new = |name: &str, database: &str| {
            AddRequest::new(
                name,
                Some(database),
                ClientTier::Read,
                None,
                to(&token),
                "svc",
            )
        };
        let ok = new("laptop", "laptop_kb").unwrap();
        assert!(ok.schema.is_some() && ok.schema_sha256.is_some());
        new(&"a".repeat(32), &"a".repeat(64)).unwrap();
        for name in ["root", "hades", "svc"] {
            let m = format!("{:#}", new(name, "laptop_kb").err().unwrap());
            assert!(m.contains(&format!("'{name}' is reserved")), "{m}");
        }
        // These are not repeated: a secret may have been pasted there.
        for name in ["Laptop", "", "has space", "../laptop", &"a".repeat(33)] {
            let m = format!("{:#}", new(name, "laptop_kb").err().unwrap());
            assert!(m.contains("1 to 32 characters"), "{m}");
            assert!(name.is_empty() || !m.contains(name), "{m}");
        }
        for database in ["_system", "_x", "1db", "has space", "", &"a".repeat(65)] {
            let m = format!("{:#}", new("laptop", database).err().unwrap());
            assert!(m.contains("1 to 64 characters"), "{database}: {m}");
        }
    }

    #[test]
    fn a_bad_schema_and_a_missing_token_folder_are_refused_before_arangodb() {
        let dir = tempfile::tempdir().unwrap();
        let (schema, token) = (dir.path().join("schema.yaml"), dir.path().join("t"));
        let new = |schema: Option<&Path>, token: &Path| {
            AddRequest::new(
                "laptop",
                Some("laptop_kb"),
                ClientTier::Read,
                schema,
                to(token),
                "hades",
            )
            .map(|r| r.schema_sha256)
        };
        let named = |m: &str| assert!(m.contains(schema.to_str().unwrap()), "{m}");
        named(&format!("{:#}", new(Some(&schema), &token).unwrap_err()));
        // One that does not parse, and one that `validate` refuses.
        for content in ["just a word", "not_declared:\n  - name: x\n"] {
            std::fs::write(&schema, content).unwrap();
            named(&format!("{:#}", new(Some(&schema), &token).unwrap_err()));
        }
        // The built-in schema, and the same text from a file, are one schema.
        std::fs::write(&schema, DEFAULT_SCHEMA).unwrap();
        assert_eq!(
            new(Some(&schema), &token).unwrap(),
            new(None, &token).unwrap()
        );

        let m = format!("{:#}", new(None, &dir.path().join("absent/t")).unwrap_err());
        assert!(m.contains("absent") && m.contains("does not exist"), "{m}");
        // A bare file name is in the current folder.
        new(None, Path::new("t")).unwrap();
    }

    // ── the token file ─────────────────────────────────────────────

    #[tokio::test]
    async fn an_existing_token_file_is_never_overwritten() {
        let fx = Fx::new();
        std::fs::write(token_path(&fx), "something else\n").unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        let want = format!("token file {} exists", token_path(&fx).display());
        assert!(m.contains(&want), "{m}");
        assert_eq!(fx.token("laptop"), "something else\n");
        assert!(fx.arango.writes().is_empty());
    }

    /// The token would be written there and then replaced by the clients file.
    #[tokio::test]
    async fn the_clients_file_cannot_be_the_token_file() {
        let fx = Fx::new();
        let link = fx.token_dir().join("linked");
        symlink(fx.clients_file().parent().unwrap(), &link).unwrap();
        for path in [
            fx.clients_file(),
            fx.token_dir().join("../etc/mcp-clients.yaml"),
            link.join("mcp-clients.yaml"),
        ] {
            let mut request = fx.request("laptop", Some("laptop_kb"));
            request.credentials = Credentials::TokenFile(path);
            let m = format!("{:#}", add(&fx.admin(), &request).await.unwrap_err());
            assert!(m.contains("is the clients file"), "{m}");
            assert!(fx.arango.writes().is_empty() && !fx.clients_file().exists());
        }
    }

    /// After the checks and before the token is written. The record has the
    /// hash of a token already, so only this check keeps it out of an entry.
    #[tokio::test]
    async fn a_token_file_that_appears_during_the_run_is_not_used() {
        let (fx, _) = stopped_after_the_token_file().await;
        std::fs::remove_file(token_path(&fx)).unwrap();
        let admin = fx.admin();
        let request = fx.request("laptop", Some("laptop_kb"));
        let mut setup = Setup::open(&admin, &request).unwrap();
        setup.check().await.unwrap();
        std::fs::write(token_path(&fx), "something else\n").unwrap();
        let m = format!("{:#}", setup.steps().await.unwrap_err());
        let want = format!("token file {} exists", token_path(&fx).display());
        assert!(m.contains(&want), "{m}");
        assert_eq!(fx.token("laptop"), "something else\n");
        assert!(!fx.clients_file().exists());
    }

    #[tokio::test]
    async fn an_empty_or_cut_off_token_file_is_refused_on_a_second_run() {
        let (fx, _) = stopped_after_the_token_file().await;
        let whole = std::fs::read(token_path(&fx)).unwrap();
        for part in [&whole[..0], &whole[..20]] {
            std::fs::write(token_path(&fx), part).unwrap();
            let m = refusal(&fx, "laptop_kb").await;
            assert!(m.contains(token_path(&fx).to_str().unwrap()), "{m}");
            assert!(std::fs::read(token_path(&fx)).unwrap() == part);
        }
        assert!(!fx.clients_file().exists());
    }

    #[tokio::test]
    async fn a_link_at_the_token_path_is_refused_on_a_second_run() {
        let (fx, _) = stopped_after_the_token_file().await;
        // The target holds the right token, so only a read of it would pass.
        let target = fx.token_dir().join("target");
        std::fs::rename(token_path(&fx), &target).unwrap();
        symlink(&target, token_path(&fx)).unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("is not a regular file"), "{m}");
        assert!(!fx.clients_file().exists());
    }

    // ── the identity folder (g9) ───────────────────────────────────

    const FOLDER_FILES: [&str; 4] = [CERT_FILE, KEY_FILE, TOKEN_FILE, ENDPOINT_FILE];

    fn day(day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 12, day).unwrap()
    }

    async fn add_request(fx: &Fx, request: AddRequest) -> Result<AddOutcome> {
        add(&fx.admin(), &request).await
    }

    /// As [`refusal`], for `request`: ArangoDB, the clients file and what is at
    /// the path of the identity folder are as they were.
    async fn refused(fx: &Fx, request: AddRequest) -> String {
        let state = || {
            let clients = std::fs::read(fx.clients_file()).ok();
            (fx.arango.writes(), clients, folder(fx))
        };
        let before = state();
        let m = format!("{:#}", add_request(fx, request).await.err().unwrap());
        // No operands: they hold a key.
        assert!(state() == before, "{m}");
        assert!(m.ends_with("Nothing was changed."), "{m}");
        m
    }

    /// The bytes of the files in the identity folder of `laptop`.
    fn folder(fx: &Fx) -> [Option<Vec<u8>>; 4] {
        FOLDER_FILES.map(|file| std::fs::read(fx.identity_dir("laptop").join(file)).ok())
    }

    fn entry(fx: &Fx) -> FileEntry {
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        doc.entry("laptop").unwrap().clone()
    }

    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }

    /// A run of `request` that stopped in the `Client` step, after the folder or
    /// the token file and before the entry.
    async fn stop_before_the_entry(fx: &Fx, request: AddRequest) {
        let place = fx.clients_file().parent().unwrap().to_path_buf();
        std::fs::remove_dir(&place).unwrap();
        add_request(fx, request).await.err().unwrap();
        std::fs::create_dir(&place).unwrap();
        // Set explicitly: with some umasks its group could write in it.
        let mode = std::fs::Permissions::from_mode(0o700);
        std::fs::set_permissions(&place, mode).unwrap();
        assert_eq!(record(fx).next, AddStep::Client);
    }

    /// The setup record as it was before a finished run removed it.
    async fn bring_the_record_back(fx: &Fx) {
        let entry = entry(fx);
        save_record(
            fx,
            &SetupRecord {
                format: RECORD_FORMAT.into(),
                name: "laptop".into(),
                database: Some("laptop_kb".into()),
                database_id: Some((*fx.arango).database_id("laptop_kb").await.unwrap()),
                tier: ClientTier::Read,
                schema_sha256: fx.request("laptop", Some("laptop_kb")).schema_sha256,
                service_account: "hades".into(),
                setup_id: fx.arango.mark("laptop_kb").unwrap().setup_id,
                next: AddStep::Done,
                in_flight: false,
                token_sha256: Some(entry.token_sha256),
                cert_sha256: entry.cert_sha256,
                cert_not_after: entry.cert_not_after,
            },
        );
    }

    #[tokio::test]
    async fn add_with_an_identity_folder_lists_the_certificate() {
        let fx = Fx::new();
        let outcome = add_request(&fx, fx.identity_request("laptop", "laptop_kb", day(24)))
            .await
            .unwrap();
        // That the entry has the two hashes of the folder is one of these checks.
        fx.assert_finished("laptop", "laptop_kb");
        let entry = entry(&fx);
        assert_eq!(entry.cert_not_after.as_deref(), Some("2029-03-28"));
        assert_eq!(
            outcome.delivered,
            Delivered::IdentityDir {
                dir: fx.identity_dir("laptop"),
                cert_sha256: entry.cert_sha256.unwrap(),
                cert_not_after: "2029-03-28".into(),
            }
        );
        assert!(!token_path(&fx).exists());
        assert_eq!(names_in(&fx.token_dir()), ["laptop.identity"]);
        // A second user, for the rule that no two entries list one certificate.
        add_request(&fx, fx.identity_request("reader", "reader_kb", day(24)))
            .await
            .unwrap();
        fx.assert_finished("reader", "reader_kb");
    }

    /// The end date is the one in the kept certificate, also on a later day.
    #[tokio::test]
    async fn a_stop_after_the_identity_folder_keeps_it() {
        let fx = Fx::new();
        stop_before_the_entry(&fx, fx.identity_request("laptop", "laptop_kb", day(24))).await;
        let first = folder(&fx);
        assert!(first.iter().all(Option::is_some));
        assert!(!fx.clients_file().exists());
        let outcome = add_request(&fx, fx.identity_request("laptop", "laptop_kb", day(26)))
            .await
            .unwrap();
        assert!(outcome.resumed);
        assert!(folder(&fx) == first, "the folder is kept byte for byte");
        assert_eq!(entry(&fx).cert_not_after.as_deref(), Some("2029-03-28"));
        fx.assert_finished("laptop", "laptop_kb");
    }

    /// The first run was given a certificate that is not the endpoint's. A user
    /// with that copy could not connect, and a second run that corrects the flag
    /// must not report success over it.
    #[tokio::test]
    async fn a_kept_folder_gets_the_endpoint_certificate_of_this_run() {
        for after_the_entry in [false, true] {
            let fx = Fx::new();
            let dir = fx.identity_dir("laptop");
            let right = || fx.identity_request("laptop", "laptop_kb", day(24));
            let mut wrong = right();
            wrong.credentials = Credentials::IdentityDir {
                dir: dir.clone(),
                endpoint_cert: another_endpoint_cert(),
                today: day(24),
            };
            if after_the_entry {
                add_request(&fx, wrong).await.unwrap();
                bring_the_record_back(&fx).await;
            } else {
                stop_before_the_entry(&fx, wrong).await;
            }
            let before = folder(&fx);
            assert!(!holds_endpoint_cert(&dir, &endpoint_cert()));

            add_request(&fx, right()).await.unwrap();
            fx.assert_finished("laptop", "laptop_kb");
            assert!(holds_endpoint_cert(&dir, &endpoint_cert()));
            assert!(folder(&fx)[..3] == before[..3], "the secrets are kept");
            let meta = || std::fs::metadata(dir.join(ENDPOINT_FILE)).unwrap();
            assert_eq!(meta().mode() & 0o7777, 0o644);
            assert_eq!(names_in(&dir).len(), 4);

            // One that is right already is left alone.
            let inode = meta().ino();
            bring_the_record_back(&fx).await;
            add_request(&fx, right()).await.unwrap();
            assert_eq!(meta().ino(), inode);
        }
    }

    /// After a change of flag, the file or folder of the first run is of this
    /// setup, and the message must not deny it.
    #[tokio::test]
    async fn what_an_earlier_run_wrote_is_called_old_and_not_foreign() {
        for folder_first in [true, false] {
            let fx = Fx::new();
            let request = |with_folder: bool| {
                if with_folder {
                    fx.identity_request("laptop", "laptop_kb", day(24))
                } else {
                    fx.request("laptop", Some("laptop_kb"))
                }
            };
            stop_before_the_entry(&fx, request(folder_first)).await;
            stop_before_the_entry(&fx, request(!folder_first)).await;
            let m = refused(&fx, request(folder_first)).await;
            let want = if folder_first {
                "exists, and it does not hold the newest certificate and token of this setup"
            } else {
                "exists, and it does not hold the newest token of this setup"
            };
            assert!(m.contains(want), "{m}");
        }
    }

    /// The setup writes its own files there: `laptop.password` would be taken
    /// by the time the user's secrets are written.
    #[tokio::test]
    async fn nothing_for_the_user_goes_into_the_users_folder() {
        let fx = Fx::new();
        let users = fx.admin().users.path().to_path_buf();
        let link = fx.token_dir().join("link");
        symlink(&users, &link).unwrap();
        for path in [users.join("laptop.password"), link.join("laptop")] {
            let mut token = fx.request("laptop", Some("laptop_kb"));
            token.credentials = to(&path);
            for (flag, request) in [
                ("--token-file", token),
                (
                    "--identity-dir",
                    fx.identity_request_at(&path, "laptop", "laptop_kb", day(24)),
                ),
            ] {
                let m = refused(&fx, request).await;
                assert!(
                    m.contains(flag) && m.contains("is in the users folder"),
                    "{m}"
                );
            }
        }
        assert!(fx.arango.writes().is_empty());
        assert_eq!(names_in(&users), [".lock"]);
    }

    /// The record has the hashes of a pair that no folder holds. The folder
    /// cannot be made here: the new one beside it has a name that is too long.
    #[tokio::test]
    async fn a_stop_between_the_record_and_the_folder_gets_a_new_pair() {
        let fx = Fx::new();
        let request = fx.identity_request_at(
            &fx.token_dir().join("i".repeat(250)),
            "laptop",
            "laptop_kb",
            day(24),
        );
        add_request(&fx, request).await.err().unwrap();
        let lost = record(&fx);
        assert!(lost.token_sha256.is_some() && lost.cert_sha256.is_some());
        assert_eq!(lost.cert_not_after.as_deref(), Some("2029-03-28"));
        assert!(names_in(&fx.token_dir()).is_empty() && !fx.clients_file().exists());

        add_request(&fx, fx.identity_request("laptop", "laptop_kb", day(26)))
            .await
            .unwrap();
        let entry = entry(&fx);
        assert_ne!(Some(entry.token_sha256), lost.token_sha256);
        assert_ne!(entry.cert_sha256, lost.cert_sha256);
        assert_eq!(entry.cert_not_after.as_deref(), Some("2029-03-30"));
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn a_stop_after_the_entry_changes_nothing_more() {
        let fx = Fx::new();
        let request = |on| fx.identity_request("laptop", "laptop_kb", day(on));
        add_request(&fx, request(24)).await.unwrap();
        bring_the_record_back(&fx).await;
        let before = (folder(&fx), std::fs::read(fx.clients_file()).unwrap());
        assert!(add_request(&fx, request(26)).await.unwrap().resumed);
        assert!((folder(&fx), std::fs::read(fx.clients_file()).unwrap()) == before);
        fx.assert_finished("laptop", "laptop_kb");
    }

    /// The entry is this setup's own and its folder is gone. The old entry goes
    /// before the new hashes are recorded, so a stop in between is known.
    #[tokio::test]
    async fn an_own_entry_whose_folder_is_gone_gets_a_new_pair() {
        let fx = Fx::new();
        let request = |on| fx.identity_request("laptop", "laptop_kb", day(on));
        add_request(&fx, request(24)).await.unwrap();
        bring_the_record_back(&fx).await;
        let first = entry(&fx);
        std::fs::remove_dir_all(fx.identity_dir("laptop")).unwrap();
        let stopped = fx.identity_request_at(
            &fx.token_dir().join("i".repeat(250)),
            "laptop",
            "laptop_kb",
            day(24),
        );
        add_request(&fx, stopped).await.err().unwrap();
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        assert!(doc.entries().is_empty());

        add_request(&fx, request(26)).await.unwrap();
        let second = entry(&fx);
        assert_ne!(second.token_sha256, first.token_sha256);
        assert_ne!(second.cert_sha256, first.cert_sha256);
        fx.assert_finished("laptop", "laptop_kb");
    }

    /// Both ways round, stopped before the entry and after it. An entry never
    /// has the certificate of one issue and the token of another.
    #[tokio::test]
    async fn a_second_run_may_give_the_other_flag() {
        for folder_first in [true, false] {
            for after_the_entry in [true, false] {
                let fx = Fx::new();
                let request = |with_folder: bool| {
                    if with_folder {
                        fx.identity_request("laptop", "laptop_kb", day(24))
                    } else {
                        fx.request("laptop", Some("laptop_kb"))
                    }
                };
                if after_the_entry {
                    add_request(&fx, request(folder_first)).await.unwrap();
                    bring_the_record_back(&fx).await;
                } else {
                    stop_before_the_entry(&fx, request(folder_first)).await;
                }
                let first = record(&fx);
                assert_eq!(first.cert_sha256.is_some(), folder_first);
                add_request(&fx, request(!folder_first)).await.unwrap();
                let entry = entry(&fx);
                assert_ne!(Some(&entry.token_sha256), first.token_sha256.as_ref());
                assert_eq!(entry.cert_sha256.is_some(), !folder_first);
                assert_eq!(entry.cert_not_after.is_some(), !folder_first);
                fx.assert_finished("laptop", "laptop_kb");
            }
        }
    }

    /// The save of the record that has the new token is the one that clears the
    /// certificate, so a stop right after it cannot leave a mixed pair.
    #[tokio::test]
    async fn a_new_token_alone_clears_the_certificate_in_the_record() {
        let fx = Fx::new();
        stop_before_the_entry(&fx, fx.identity_request("laptop", "laptop_kb", day(24))).await;
        let first = record(&fx);
        stop_before_the_entry(&fx, fx.request("laptop", Some("laptop_kb"))).await;
        let second = record(&fx);
        assert_ne!(second.token_sha256, first.token_sha256);
        assert_eq!((second.cert_sha256, second.cert_not_after), (None, None));
    }

    /// The token of an identity folder has a certificate beside it, so it is
    /// not a token file of this setup.
    #[tokio::test]
    async fn the_token_of_an_identity_folder_is_not_taken_as_a_token_file() {
        let fx = Fx::new();
        stop_before_the_entry(&fx, fx.identity_request("laptop", "laptop_kb", day(24))).await;
        let mut request = fx.request("laptop", Some("laptop_kb"));
        request.credentials = to(&fx.identity_dir("laptop").join(TOKEN_FILE));
        let m = refused(&fx, request).await;
        assert!(m.contains("its token belongs to an identity folder"), "{m}");
    }

    /// The entry of a stopped setup, with the certificate fields changed by hand.
    /// Its token is still the recorded one.
    async fn stopped_with_an_edited_certificate(
        identity: bool,
        cert: Option<&str>,
        not_after: Option<&str>,
    ) -> Fx {
        let fx = Fx::new();
        let request = if identity {
            fx.identity_request("laptop", "laptop_kb", day(24))
        } else {
            fx.request("laptop", Some("laptop_kb"))
        };
        add_request(&fx, request).await.unwrap();
        bring_the_record_back(&fx).await;
        let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        let mut entry = doc.remove("laptop").unwrap();
        entry.cert_sha256 = cert.map(str::to_string);
        entry.cert_not_after = not_after.map(str::to_string);
        doc.add(entry).unwrap();
        doc.save(fx.admin().users.gid()).unwrap();
        fx
    }

    /// The operator listed a certificate, or took one out, after the entry was
    /// saved and before the setup was finished. The second run finishes, and
    /// leaves the entry and every secret as they are (g9).
    #[tokio::test]
    async fn a_certificate_changed_by_hand_does_not_strand_a_stopped_setup() {
        let by_hand = "d".repeat(64);
        for (identity, cert, not_after) in [
            (false, Some(&*by_hand), None),
            (false, Some(&*by_hand), Some("2029-03-28")),
            (true, Some(&*by_hand), Some("2029-03-28")),
            (true, None, None),
        ] {
            for other_flag in [false, true] {
                // The operator may have carried the secrets away already.
                for carried in [false, true] {
                    let fx = stopped_with_an_edited_certificate(identity, cert, not_after).await;
                    if carried && identity {
                        std::fs::remove_dir_all(fx.identity_dir("laptop")).unwrap();
                    } else if carried {
                        std::fs::remove_file(token_path(&fx)).unwrap();
                    }
                    let before = (std::fs::read(fx.clients_file()).unwrap(), folder(&fx));
                    let secrets = names_in(&fx.token_dir());
                    let request = if identity != other_flag {
                        fx.identity_request("laptop", "laptop_kb", day(26))
                    } else {
                        fx.request("laptop", Some("laptop_kb"))
                    };
                    let outcome = add_request(&fx, request).await.unwrap();
                    assert!(outcome.resumed);
                    assert_eq!(
                        outcome.delivered,
                        Delivered::EntryKept {
                            cert_sha256: cert.map(str::to_string),
                            cert_not_after: not_after.map(str::to_string),
                        }
                    );
                    // No operands: they hold a key.
                    assert!((std::fs::read(fx.clients_file()).unwrap(), folder(&fx)) == before);
                    assert_eq!(names_in(&fx.token_dir()), secrets);
                    assert_eq!(fx.admin().users.record("laptop").unwrap(), None);
                }
            }
        }
    }

    #[tokio::test]
    async fn a_stopped_setup_with_a_certificate_added_by_hand_can_be_removed() {
        let cert = "d".repeat(64);
        let fx = stopped_with_an_edited_certificate(false, Some(&cert), None).await;
        let outcome = fx.remove("laptop").await.unwrap();
        assert!(outcome.account_deleted);
        assert_eq!(outcome.clients_left, 0);
        assert_eq!(fx.admin().users.record("laptop").unwrap(), None);
    }

    /// Only the certificate may differ. Another token, account, tier or database
    /// is another client's entry.
    #[tokio::test]
    async fn an_entry_that_differs_in_more_than_the_certificate_is_refused() {
        type Change = fn(&mut FileEntry);
        let changes: [Change; 4] = [
            |e| e.token_sha256 = "e".repeat(64),
            |e| e.arango_user = Some("other".into()),
            |e| e.tier = ClientTier::Provision,
            |e| e.default_db = None,
        ];
        for change in changes {
            let cert = "d".repeat(64);
            let fx = stopped_with_an_edited_certificate(false, Some(&cert), None).await;
            let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            let mut entry = doc.remove("laptop").unwrap();
            change(&mut entry);
            doc.add(entry).unwrap();
            doc.save(fx.admin().users.gid()).unwrap();
            let m = refused(&fx, fx.request("laptop", Some("laptop_kb"))).await;
            assert!(m.contains("user 'laptop' is already in"), "{m}");
        }
    }

    /// On a first run nothing is made, and on a second one nothing is changed.
    #[tokio::test]
    async fn a_folder_that_is_not_this_setups_own_is_refused() {
        let fx = Fx::new();
        let request = || fx.identity_request("laptop", "laptop_kb", day(24));
        let dir = fx.identity_dir("laptop");
        let want = format!("identity folder {} exists", dir.display());
        let aside = fx.token_dir().join("aside");
        // A whole folder of another setup, an empty one, a file, and links.
        let other = Fx::new();
        add_request(
            &other,
            other.identity_request("laptop", "laptop_kb", day(24)),
        )
        .await
        .unwrap();
        for stopped in [false, true] {
            if stopped {
                stop_before_the_entry(&fx, request()).await;
                std::fs::rename(&dir, &aside).unwrap();
            }
            std::fs::create_dir(&dir).unwrap();
            let m = refused(&fx, request()).await;
            assert!(
                m.contains(&want) && m.contains("remove it, or name another"),
                "{m}"
            );
            for file in FOLDER_FILES {
                std::fs::copy(other.identity_dir("laptop").join(file), dir.join(file)).unwrap();
            }
            let m = refused(&fx, request()).await;
            assert!(
                m.contains(&want) && m.contains("remove it, or name another"),
                "{m}"
            );
            std::fs::remove_dir_all(&dir).unwrap();

            std::fs::write(&dir, "something else").unwrap();
            assert!(refused(&fx, request()).await.contains(&want));
            std::fs::remove_file(&dir).unwrap();
            // The second time a link to the right folder.
            symlink(&aside, &dir).unwrap();
            assert!(refused(&fx, request()).await.contains(&want));
            std::fs::remove_file(&dir).unwrap();
            assert_eq!(fx.arango.writes().is_empty(), !stopped);
        }
        std::fs::rename(&aside, &dir).unwrap();
        add_request(&fx, request()).await.unwrap();
        fx.assert_finished("laptop", "laptop_kb");
    }

    #[tokio::test]
    async fn an_own_folder_that_lacks_a_file_is_refused_by_its_name() {
        let fx = Fx::new();
        let request = || fx.identity_request("laptop", "laptop_kb", day(24));
        stop_before_the_entry(&fx, request()).await;
        for file in FOLDER_FILES {
            let path = fx.identity_dir("laptop").join(file);
            let content = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let m = refused(&fx, request()).await;
            assert!(m.contains(file) && m.contains("identity folder"), "{m}");
            std::fs::write(&path, content).unwrap();
        }
        add_request(&fx, request()).await.unwrap();
    }

    /// After the checks and before the folder is made.
    #[tokio::test]
    async fn an_identity_folder_that_appears_during_the_run_is_not_used() {
        let fx = Fx::new();
        let admin = fx.admin();
        let request = fx.identity_request("laptop", "laptop_kb", day(24));
        let mut setup = Setup::open(&admin, &request).unwrap();
        setup.check().await.unwrap();
        std::fs::create_dir(fx.identity_dir("laptop")).unwrap();
        let m = format!("{:#}", setup.steps().await.unwrap_err());
        let want = format!(
            "identity folder {} exists",
            fx.identity_dir("laptop").display()
        );
        assert!(m.contains(&want), "{m}");
        assert!(names_in(&fx.identity_dir("laptop")).is_empty());
        assert!(!fx.clients_file().exists());
    }

    #[tokio::test]
    async fn a_parent_that_cannot_hold_an_identity_folder_stops_add_before_arangodb() {
        let fx = Fx::new();
        let at = |dir: PathBuf| fx.identity_request_at(&dir, "laptop", "laptop_kb", day(24));
        let m = refused(&fx, at(fx.token_dir().join("absent/laptop"))).await;
        assert!(m.contains("absent") && m.contains("does not exist"), "{m}");
        assert!(!fx.token_dir().join("absent").exists());

        let open = fx.token_dir().join("open");
        std::fs::create_dir(&open).unwrap();
        for mode in [0o770, 0o707] {
            std::fs::set_permissions(&open, std::fs::Permissions::from_mode(mode)).unwrap();
            let m = refused(&fx, at(open.join("laptop"))).await;
            assert!(m.contains("can be written by more than its owner"), "{m}");
        }
        assert!(names_in(&open).is_empty());
        // `/` is root's. The name is not there, and no root run gets here.
        if effective_uid().unwrap() != 0 {
            let m = refused(&fx, at("/hades-test-identity".into())).await;
            assert!(m.contains("is owned by user id 0"), "{m}");
        }
        assert!(fx.arango.writes().is_empty());
        assert!(fx.admin().users.record("laptop").unwrap().is_none());
    }

    /// The folder of the clients file too: the save would put that file among
    /// the user's secrets.
    #[tokio::test]
    async fn the_identity_folder_is_not_the_clients_file_or_its_folder() {
        let fx = Fx::new();
        let etc = fx.clients_file().parent().unwrap().to_path_buf();
        for (path, missing) in [(fx.clients_file(), false), (etc.clone(), true)] {
            if missing {
                std::fs::remove_dir(&etc).unwrap();
            }
            let request = fx.identity_request_at(&path, "laptop", "laptop_kb", day(24));
            let m = refused(&fx, request).await;
            assert!(
                m.contains("--identity-dir") && m.contains("clients file"),
                "{m}"
            );
            assert!(fx.arango.writes().is_empty());
        }
    }

    #[tokio::test]
    async fn no_key_or_token_of_the_folder_reaches_another_place() {
        let fx = Fx::new();
        let request = || fx.identity_request("laptop", "laptop_kb", day(24));
        stop_before_the_entry(&fx, request()).await;
        let users = fx.admin().users.path().to_path_buf();
        let record = std::fs::read_to_string(users.join("laptop.setup.json")).unwrap();
        // A refusal that reads the folder.
        let (key, aside) = (
            fx.identity_dir("laptop").join(KEY_FILE),
            fx.token_dir().join("aside"),
        );
        std::fs::rename(&key, &aside).unwrap();
        let refusal = refused(&fx, request()).await;
        std::fs::rename(&aside, &key).unwrap();
        let outcome = format!("{:?}", add_request(&fx, request()).await.unwrap());
        let clients = std::fs::read_to_string(fx.clients_file()).unwrap();
        let said = [record, refusal, outcome, clients];
        assert!(key_fits(&fx.identity_dir("laptop")));
        for file in [CERT_FILE, KEY_FILE, TOKEN_FILE] {
            let text = std::fs::read_to_string(fx.identity_dir("laptop").join(file)).unwrap();
            // The last line of a PEM text can be too short to tell anything.
            for line in text.lines().filter(|line| line.len() > 8) {
                // The line itself is not in the message.
                assert!(said.iter().all(|s| !s.contains(line)), "a line of {file}");
            }
        }
    }

    // ── secrets ────────────────────────────────────────────────────

    /// The secrets that exist after a run, and no other place that holds one.
    fn assert_no_secret(fx: &Fx, message: &str, when: &str) {
        let password = fx.arango.password_of("laptop");
        let token = std::fs::read_to_string(token_path(fx)).ok();
        let read = |path: PathBuf| std::fs::read_to_string(path).unwrap_or_default();
        let users = fx.admin().users.path().to_path_buf();
        for (place, text) in [
            ("record", read(users.join("laptop.setup.json"))),
            ("clients file", read(fx.clients_file())),
            ("message", message.to_string()),
            ("calls", fx.arango.calls().concat()),
        ] {
            for (what, secret) in [
                ("password", password.as_ref().map(|p| p.expose())),
                ("token", token.as_deref().map(str::trim_end)),
            ] {
                // The secret itself is not in the message.
                assert!(
                    secret.is_none_or(|s| !s.is_empty() && !text.contains(s)),
                    "{when}: the {place} holds the {what}"
                );
            }
        }
    }

    #[tokio::test]
    async fn no_secret_reaches_the_record_the_clients_file_or_an_error() {
        for stop in 1..=clean_calls().await.len() {
            let fx = Fx::new();
            fx.arango.fail_on(stop);
            let e = fx.add("laptop", "laptop_kb").await.unwrap_err();
            assert_no_secret(&fx, &format!("{e:#} {e:?}"), &format!("stop {stop}"));
        }
        let (fx, m) = stopped_after_the_token_file().await;
        assert_no_secret(&fx, &m, "stop at the clients file");
        let outcome = fx.add("laptop", "laptop_kb").await.unwrap();
        assert_no_secret(&fx, &format!("{outcome:?}"), "finished");
        let mode = std::fs::metadata(token_path(&fx)).unwrap().permissions();
        assert_eq!(mode.mode() & 0o7777, 0o600);
    }

    // ── the real server ────────────────────────────────────────────

    #[tokio::test]
    async fn server_add_twice_gives_two_walled_users() {
        with_auth_server("useradd", |server| async move {
            let fx = ServerFx::new(&server).await;
            let users = [("a", "akb"), ("b", "bkb")].map(|(u, d)| (server.name(u), server.name(d)));
            for (name, database) in &users {
                fx.add(name, database).await.unwrap();
            }
            for (name, database) in &users {
                fx.assert_walled(name, database).await;
                let root = server.client("root", &server.root_password, database);
                let meta = root.get("document/hades_schema/meta").await.unwrap();
                assert!(
                    !meta["relation_order"].as_array().unwrap().is_empty(),
                    "{meta}"
                );
            }
        })
        .await;
    }

    #[tokio::test]
    async fn server_a_stopped_add_is_finished_by_a_second_run() {
        with_auth_server("userstop", |server| async move {
            let fx = ServerFx::new(&server).await;
            let (name, database) = (server.name("u0"), server.name("kb0"));
            fx.add(&name, &database).await.unwrap();
            let calls = fx.arango.calls();
            // Without the id nothing proves whose the database is, so that one
            // stop is refused.
            let id = calls.iter().position(|c| c.starts_with("database_id "));
            for stop in (1..=calls.len()).filter(|stop| *stop != id.unwrap() + 1) {
                let name = server.name(&format!("u{stop}"));
                let database = server.name(&format!("kb{stop}"));
                fx.arango.fail_on(stop);
                fx.add(&name, &database)
                    .await
                    .expect_err("the first run stops");
                fx.add(&name, &database)
                    .await
                    .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
                fx.assert_walled(&name, &database).await;
            }
        })
        .await;
    }

    /// The drop is this test's own. No code of the command drops a database.
    #[tokio::test]
    async fn server_a_database_made_again_under_the_name_is_not_adopted() {
        with_auth_server("userid", |server| async move {
            let fx = ServerFx::new(&server).await;
            let (name, database) = (server.name("u0"), server.name("kb0"));
            fx.add(&name, &database).await.unwrap();
            let calls = fx.arango.calls();
            let schema = calls.iter().position(|c| c.starts_with("apply_schema "));

            // Stopped with the database made and nothing in it.
            let (name, database) = (server.name("u"), server.name("kb"));
            fx.arango.fail_on(schema.unwrap() + 1);
            fx.add(&name, &database).await.expect_err("the run stops");
            let made = fx.admin().users.record(&name).unwrap().unwrap();
            assert_eq!(made.next, AddStep::Schema);
            let first = (*fx.arango).database_id(&database).await.unwrap();
            assert_eq!(made.database_id.as_deref(), Some(first.as_str()));

            let root = server.root();
            root.delete(&format!("database/{database}")).await.unwrap();
            let body = serde_json::json!({ "name": database });
            root.post("database", &body).await.unwrap();
            let second = (*fx.arango).database_id(&database).await.unwrap();
            assert_ne!(first, second, "ArangoDB gave the id a second time");

            fx.arango.clear();
            let m = format!("{:#}", fx.add(&name, &database).await.unwrap_err());
            assert!(m.contains("is not the one that this setup made"), "{m}");
            assert!(m.ends_with("Nothing was changed."), "{m}");
            assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
            let calls = fx.arango.calls();
            assert!(
                calls.iter().all(|c| !c.starts_with("read_mark ")),
                "{calls:?}"
            );
            // Only ArangoDB's own collections are in it.
            let client = server.client("root", &server.root_password, &database);
            let listed = client.get("collection").await.unwrap();
            let collections = listed["result"].as_array().unwrap();
            assert!(
                collections
                    .iter()
                    .all(|c| c["name"].as_str().unwrap().starts_with('_')),
                "{listed}"
            );
            assert!(!fx.logs_in(&name, &database).await, "the user is let in");
        })
        .await;
    }

    #[tokio::test]
    async fn server_add_refuses_what_something_else_made() {
        with_auth_server("userown", |server| async move {
            let fx = ServerFx::new(&server).await;
            let (name, database) = (server.name("u"), server.name("kb"));
            let body = serde_json::json!({ "name": database });
            server.root().post("database", &body).await.unwrap();
            let m = format!("{:#}", fx.add(&name, &database).await.unwrap_err());
            assert!(m.contains("did not make it"), "{m}");
            assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
            let root = server.client("root", &server.root_password, &database);
            let listed = root.get("collection").await.unwrap();
            let collections = listed["result"].as_array().unwrap();
            assert!(
                collections.iter().all(|c| c["name"] != MARK_COLLECTION),
                "{listed}"
            );
        })
        .await;
    }
}

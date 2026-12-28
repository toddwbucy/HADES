//! `hades user remove` (g7, s35): a user loses its access, and its database
//! stays without an owner.
//!
//! An account carries no mark, so the root-owned files are the proof for it: a
//! client entry with an `arango_user`, or a setup record that acknowledges the
//! account. A database is written to only when its mark agrees with them. A
//! mark that does not never keeps an account alive: it stops only the write.
//!
//! Access goes first. The file that names the account goes last, so a second
//! run still knows what a stopped one left.

use anyhow::{Context, Result, bail, ensure};

use super::mcp_clients::{ClientsDoc, valid_name};
use super::user::{Admin, acts_on_a_user, may_be_a_users_account};
use super::user_add::refusal;
use super::user_arango::{
    Grant, Mark, Reach, UserBackend, mark_is_invalid, mark_is_known_unwritten,
    mark_write_was_refused,
};
use super::user_store::{AddStep, LEFT_FORMAT, LeftDatabase, SetupRecord, check_database_name};

#[derive(Debug, Default)]
pub(crate) struct RemoveOutcome {
    /// False when the account was already gone, or is not this command's.
    pub account_deleted: bool,
    /// The database the user held. It stays, with no owner.
    pub database_left: Option<String>,
    /// The database whose mark is there and is not valid. It was not written.
    pub unreadable_mark: Option<String>,
    /// The database whose mark still names the user, because ArangoDB refused
    /// the write. Its left-database record is there.
    pub mark_not_written: Option<String>,
    /// The database whose mark may still name the user: ArangoDB answered the
    /// write with a server error, and may have stored it first. Its
    /// left-database record is there (s35).
    pub mark_write_unknown: Option<String>,
    /// The database that stays with no left-database record, so that `transfer`
    /// does not open it.
    pub named_by_no_file: Option<String>,
    /// What this command will not touch. The operator checks these by hand.
    pub left_for_the_operator: Vec<Left>,
    pub clients_left: usize,
    /// The agents of the user, whose entries went with its own (g8).
    pub agents_removed: Vec<String>,
}

#[derive(Debug)]
pub(crate) struct Left {
    /// `account 'x'`, `database 'x'`, `account 'x' holds rw on database 'y'`, or
    /// `account 'x' reaches database 'y': ...` for access that is inherited.
    pub what: String,
    /// Why it was left, as a sentence without its full stop.
    pub why: String,
}

impl RemoveOutcome {
    /// [`Self::left_for_the_operator`] without the reasons.
    pub(crate) fn left(&self) -> Vec<&str> {
        let left = self.left_for_the_operator.iter();
        left.map(|l| l.what.as_str()).collect()
    }
}

/// Remove the user, or clear a setup of it that stopped, or both.
pub(crate) async fn remove<B: UserBackend>(
    admin: &Admin<'_, B>,
    name: &str,
) -> Result<RemoveOutcome> {
    let mut removal = Removal::check(admin, name).map_err(|e| refusal(format!("{e:#}")))?;
    match removal.run().await {
        Ok(()) => Ok(removal.outcome),
        Err(e) => Err(e.context(removal.stopped())),
    }
}

/// One run of `remove`.
struct Removal<'a, B: UserBackend> {
    admin: &'a Admin<'a, B>,
    name: &'a str,
    doc: ClientsDoc,
    /// The account and the database of the client entry.
    entry: Option<(String, Option<String>)>,
    record: Option<SetupRecord>,
    outcome: RemoveOutcome,
}

impl<'a, B: UserBackend> Removal<'a, B> {
    /// Every refusal, from the files alone. No request is sent for one.
    fn check(admin: &'a Admin<'a, B>, name: &'a str) -> Result<Self> {
        // This also refuses what is not a user name, without repeating it.
        let record = admin.users.record(name)?;
        let doc = ClientsDoc::load_or_new(&admin.clients_file)?;
        let entry = match doc.entry(name) {
            Some(entry) => {
                if let Some(why) = acts_on_a_user(entry) {
                    bail!("{why}. `hades user agent remove {name}` removes the agent");
                }
                let account = entry.arango_user.clone().with_context(|| {
                    format!(
                        "client '{name}' has no arango_user, so it is not a user this command \
                         manages"
                    )
                })?;
                Some((account, entry.default_db.clone()))
            }
            None => None,
        };
        if entry.is_none() && record.is_none() {
            bail!(
                "there is no user '{name}': {} has no such client, and {} has no record of an \
                 unfinished setup of it",
                admin.clients_file.display(),
                admin.users.path().display()
            );
        }
        admin.check_entries(&doc)?;
        if let Some(record) = &record {
            check_record(admin, &doc, record)?;
        }
        Ok(Self {
            admin,
            name,
            doc,
            entry,
            record,
            outcome: RemoveOutcome::default(),
        })
    }

    async fn run(&mut self) -> Result<()> {
        if let Some((account, database)) = self.entry.take() {
            self.remove_client(&account, database.as_deref()).await?;
        }
        // After an entry too: the setup may have made more than the entry
        // names, and a stop from here on leaves just this record.
        if let Some(record) = self.record.take() {
            self.clear_setup(&record).await?;
        }
        self.outcome.clients_left = self.doc.entries().len();
        Ok(())
    }

    /// What to do after an error. A save can fail after its rename, and then a
    /// second run may find no user. No report follows, so this says what is left.
    fn stopped(&self) -> String {
        let (admin, name) = (self.admin, self.name);
        let gone = ClientsDoc::load_or_new(&admin.clients_file)
            .is_ok_and(|doc| doc.entry(name).is_none())
            && matches!(admin.users.record(name), Ok(None));
        if !gone {
            return format!(
                "the removal of user '{name}' stopped. Run the same `hades user remove` again to \
                 finish it"
            );
        }
        let mut what = format!(
            "user '{name}' is removed. Restart the daemon: until then it still knows this client"
        );
        let outcome = &self.outcome;
        if !outcome.agents_removed.is_empty() {
            let agents = outcome.agents_removed.join("', '");
            what += &format!(". The agents of '{name}' are removed too: '{agents}'");
        }
        if let Some(database) = &outcome.database_left {
            what += &format!(". Database '{database}' stays, without an owner");
        }
        for left in outcome.left() {
            what += &format!(". Left as it is, check it by hand: {left}");
        }
        what
    }

    async fn remove_client(&mut self, account: &str, database: Option<&str>) -> Result<()> {
        let admin = self.admin;
        self.outcome.account_deleted = admin.arango.delete_account(account).await?;
        if let Some(database) = database {
            // An entry that was written by hand can name a database that this
            // command would never make. Such a one is not opened.
            let mark = match check_database_name(database) {
                Ok(()) => self.read_mark(database).await?,
                Err(_) => None,
            };
            if let Some(mark) = &mark {
                self.disown(database, mark).await?;
            }
            // Without a mark it may be gone, and then nothing is left.
            if mark.is_some() {
                self.outcome.database_left = Some(database.into());
            } else if admin.arango.database_exists(database).await? {
                self.outcome.database_left = Some(database.into());
                self.name_who_reaches(database).await?;
                self.note_unnamed(database);
            }
        }
        admin.users.remove_password(account)?;
        // Before the entry: without it a second run finds no user (g9).
        admin.users.remove_rotation_record(self.name)?;
        // In the same save as their user: the daemon does not start on an agent
        // without one, and their tokens must not outlive it (g8).
        let agents = self.doc.agent_names(self.name);
        for agent in &agents {
            admin.users.remove_rotation_record(agent)?;
            self.doc.remove(agent)?;
        }
        self.doc.remove(self.name)?;
        self.outcome.agents_removed = agents;
        self.doc.save(admin.users.gid())?;
        Ok(())
    }

    async fn clear_setup(&mut self, record: &SetupRecord) -> Result<()> {
        let (admin, name) = (self.admin, self.name);
        let ours = record.next > AddStep::Account;
        if ours {
            let deleted = admin.arango.delete_account(name).await?;
            self.outcome.account_deleted |= deleted;
        } else if admin.arango.account_exists(name).await? {
            self.leave(format!("account '{name}'"), unproven(name));
        }
        // With an owner in the clients file the database was transferred since,
        // and the mark still has the `setup_id` of this record.
        if let Some(database) = &record.database
            && self.doc.owner_of(database).is_none()
        {
            // `add` writes no other name, but root can edit the record. Such a
            // database is not opened, as one that an entry names is not.
            if check_database_name(database).is_ok() {
                self.clear_database(record, database).await?;
            } else {
                let why = "That is not a name that `hades user add` gives a database";
                self.leave(format!("database '{database}'"), why.into());
            }
        }
        if ours {
            // Without the account no step of the setup wrote the file.
            admin.users.remove_password(name)?;
        }
        admin.users.remove_rotation_record(name)?;
        admin.users.remove_record(name)?;
        Ok(())
    }

    async fn clear_database(&mut self, record: &SetupRecord, database: &str) -> Result<()> {
        let (arango, service) = (self.admin.arango, &record.service_account);
        if !arango.database_exists(database).await? {
            // `add` shuts the shared account out before it makes the database.
            // No listing shows that grant, and it would act on any database
            // that gets this name later. It is this setup's own only when its
            // request was sent, and an account that is gone took it along. On a
            // database that exists it is never cleared: it is the wall (s35).
            let sent = record.next > AddStep::Database
                || (record.next == AddStep::Database && record.in_flight);
            if sent && arango.account_exists(service).await? {
                arango.clear_grant(service, database).await?;
            }
            return Ok(());
        }
        // Until the create is acknowledged the database may be anybody's, so
        // it is not opened.
        let acknowledged = record.next > AddStep::Database;
        let mark = if acknowledged {
            self.read_mark(database).await?
        } else {
            None
        };
        if let Some(mark) = mark.filter(|mark| mark.setup_id == record.setup_id) {
            self.outcome.database_left = Some(database.into());
            return self.disown(database, &mark).await;
        }
        let why = if acknowledged {
            let name = self.name;
            format!("It carries no valid mark of the stopped setup of user '{name}'")
        } else {
            unproven(self.name)
        };
        self.leave(format!("database '{database}'"), why);
        if acknowledged {
            self.name_who_reaches(database).await?;
        }
        self.note_unnamed(database);
        Ok(())
    }

    /// An entry and a record of one user can lead to the same thing twice.
    fn leave(&mut self, what: String, why: String) {
        if !self.outcome.left().contains(&what.as_str()) {
            self.outcome.left_for_the_operator.push(Left { what, why });
        }
    }

    /// Name the other users that reach `database`, when its mark does not let
    /// this command shut them out. A transfer that stopped leaves its target
    /// with `rw`, and nothing else would show it (s35).
    async fn name_who_reaches(&mut self, database: &str) -> Result<()> {
        let admin = self.admin;
        let others = admin
            .others_with_access(&self.doc, database, &[self.name])
            .await?;
        for (account, reach) in others {
            let inherited = |held: String| {
                (
                    format!(
                        "account '{account}' reaches database '{database}': it holds {held}, and \
                         no grant on the database itself"
                    ),
                    "No `hades user` command gives such a grant",
                )
            };
            let (what, cause) = match reach {
                Reach::Own(grant) => (
                    format!("account '{account}' holds {grant} on database '{database}'"),
                    "A transfer that stopped may have left this one",
                ),
                Reach::Default(grant) => inherited(format!("{grant} on every database by default")),
                Reach::System(grant) => inherited(format!("{grant} on '_system'")),
            };
            self.leave(
                what,
                format!(
                    "The mark of the database does not name the removed user, so no grant was \
                     changed. {cause}"
                ),
            );
        }
        Ok(())
    }

    /// An earlier run may have saved a record while the mark was still good.
    fn note_unnamed(&mut self, database: &str) {
        if !matches!(self.admin.users.left_database(database), Ok(Some(_))) {
            self.outcome.named_by_no_file = Some(database.into());
        }
    }

    /// The mark, or `None` also for one that is not valid, which the outcome
    /// then names. Any other error stops the run: with the entry gone and no
    /// left-database record, nothing would name the database again.
    async fn read_mark(&mut self, database: &str) -> Result<Option<Mark>> {
        match self.admin.arango.read_mark(database).await {
            Err(e) if mark_is_invalid(&e) => {
                self.outcome.unreadable_mark = Some(database.into());
                Ok(None)
            }
            read => read,
        }
    }

    /// Take the owner out of the mark, and record that the database is there.
    ///
    /// A mark with another owner is not written: a transfer to that one stopped
    /// before the clients file, or the user changed the mark.
    ///
    /// Nor does a write that ArangoDB refuses stop the run. The user of the
    /// database can bring that about for good, and the mark that was read is
    /// valid, so the record can say whose it was. Without an answer the run
    /// stops, and the next one sees what the mark says (s35, ruling 27).
    async fn disown(&mut self, database: &str, mark: &Mark) -> Result<()> {
        let Admin { arango, users, .. } = self.admin;
        // An entry and a record of one user can both lead here, and `mark` was
        // read after what the first pass noted (s35).
        let outcome = &mut self.outcome;
        for noted in [
            &mut outcome.mark_not_written,
            &mut outcome.mark_write_unknown,
        ] {
            noted.take_if(|noted| noted == database);
        }
        if mark.owner.as_deref().is_none_or(|owner| owner == self.name) {
            // A transfer that stopped before the mark leaves its target here.
            // Another user can also get in through `*` or `_system`. The
            // explicit `none` closes this one database, and that grant stays.
            let others = self
                .admin
                .others_with_access(&self.doc, database, &[self.name])
                .await?;
            for (account, _) in others {
                arango.set_grant(&account, database, Grant::None).await?;
            }
            if mark.owner.is_some() {
                let ownerless = Mark {
                    owner: None,
                    ..mark.clone()
                };
                match arango.write_mark(database, &ownerless).await {
                    Err(e) if mark_write_was_refused(&e) => {
                        let noted = if mark_is_known_unwritten(&e) {
                            &mut self.outcome.mark_not_written
                        } else {
                            &mut self.outcome.mark_write_unknown
                        };
                        *noted = Some(database.into());
                    }
                    written => written?,
                }
            }
        } else {
            self.name_who_reaches(database).await?;
        }
        users.save_left_database(&LeftDatabase {
            format: LEFT_FORMAT.into(),
            database: database.into(),
            setup_id: mark.setup_id.clone(),
            removed_user: self.name.into(),
            removed_at: chrono::Utc::now().to_rfc3339(),
        })
    }
}

/// Why something of a stopped setup is left that may be somebody else's.
fn unproven(name: &str) -> String {
    format!("Nothing proves that the stopped setup of user '{name}' made it")
}

/// The accounts that a record names are held to the rules of an entry. No step
/// of `add` writes a record that breaks one, but root can edit the file.
fn check_record<B: UserBackend>(
    admin: &Admin<'_, B>,
    doc: &ClientsDoc,
    record: &SetupRecord,
) -> Result<()> {
    let (name, service) = (&record.name, &record.service_account);
    ensure!(
        [service, &admin.service_account]
            .iter()
            .all(|shared| may_be_a_users_account(name, shared)),
        "the setup record of user '{name}' names an account that is not an account of its own"
    );
    ensure!(
        valid_name(service) && service != "root",
        "the setup record of user '{name}' does not name a shared account"
    );
    // An account that is not acknowledged is left, whoever uses it.
    if record.next > AddStep::Account
        && let Some(other) = doc
            .entries()
            .iter()
            .find(|e| e.name != *name && e.arango_user.as_ref() == Some(name))
    {
        bail!(
            "client '{}' in {} logs in as the ArangoDB account '{name}', which would be deleted",
            other.name,
            admin.clients_file.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::user::testing::Fx;
    use crate::commands::user_arango::testing::FakeArango;
    use crate::commands::user_arango::{Grant, Mark, UserBackend};

    /// `laptop` with `laptop_kb`, finished. The log is empty.
    async fn finished() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.clear();
        fx
    }

    /// An `add` of `laptop` that stopped before the first `call`. The log is
    /// empty.
    async fn stopped_at(call: &str) -> Fx {
        let clean = Fx::new();
        clean.add("laptop", "laptop_kb").await.unwrap();
        let at = clean.arango.calls().iter().position(|c| c == call);
        let fx = Fx::new();
        fx.arango
            .fail_on(at.unwrap_or_else(|| panic!("no '{call}'")) + 1);
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        fx.arango.clear();
        fx
    }

    /// A finished user whose setup record is there again, as after a stop
    /// before the record's removal.
    async fn finished_with_its_record() -> Fx {
        let fx = stopped_at("explicit_grants hades").await;
        let record = fx.admin().users.record("laptop").unwrap().unwrap();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.admin().users.save_record(&record).unwrap();
        fx.arango.clear();
        fx
    }

    fn refused_text(result: Result<RemoveOutcome>) -> String {
        let m = format!("{:#}", result.expect_err("the removal is refused"));
        assert!(m.ends_with("Nothing was changed."), "{m}");
        m
    }

    /// Nothing in the files names `laptop`.
    fn assert_no_files(fx: &Fx) {
        let admin = fx.admin();
        assert!(!admin.users.password_path("laptop").exists());
        assert_eq!(admin.users.record("laptop").unwrap(), None);
        let doc = ClientsDoc::load_or_new(&fx.clients_file()).unwrap();
        assert!(doc.entry("laptop").is_none());
    }

    fn left(fx: &Fx) -> Option<LeftDatabase> {
        fx.admin().users.left_database("laptop_kb").unwrap()
    }

    // ── a finished user ────────────────────────────────────────────

    #[tokio::test]
    async fn remove_takes_the_account_and_leaves_the_database_without_an_owner() {
        let fx = finished().await;
        let before = fx.arango.mark("laptop_kb").unwrap();
        let setup_id = before.setup_id.clone();
        let outcome = fx.remove("laptop").await.unwrap();
        assert!(outcome.account_deleted);
        assert_eq!(outcome.database_left.as_deref(), Some("laptop_kb"));
        assert!(outcome.left_for_the_operator.is_empty());
        assert_eq!(outcome.clients_left, 0);
        // Access goes first.
        assert_eq!(
            fx.arango.writes(),
            ["delete_account laptop", "write_mark laptop_kb"]
        );
        assert!(!fx.arango.has_account("laptop") && fx.arango.has_database("laptop_kb"));
        let mark = fx.arango.mark("laptop_kb").unwrap();
        // The rest of the mark is kept.
        assert_eq!(
            mark,
            Mark {
                owner: None,
                ..before
            }
        );
        assert_eq!(outcome.mark_not_written, None);
        assert_eq!(fx.arango.grant("hades", "laptop_kb"), Grant::None);
        assert_no_files(&fx);
        let left = left(&fx).unwrap();
        assert_eq!(
            (left.setup_id, left.removed_user.as_str()),
            (setup_id, "laptop")
        );
        // And the ownerless database can go to a new user.
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        fx.assert_finished("desk", "laptop_kb");
    }

    #[tokio::test]
    async fn remove_keeps_the_other_users() {
        let fx = finished().await;
        fx.add("reader", "reader_kb").await.unwrap();
        assert_eq!(fx.remove("laptop").await.unwrap().clients_left, 1);
        fx.assert_finished("reader", "reader_kb");
    }

    #[tokio::test]
    async fn a_user_without_a_database_is_removed() {
        let fx = Fx::new();
        fx.add_without_database("laptop").await.unwrap();
        fx.arango.clear();
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.database_left, None);
        assert_eq!(fx.arango.calls(), ["delete_account laptop"]);
        assert_no_files(&fx);
    }

    #[tokio::test]
    async fn a_stopped_remove_is_finished_by_a_second_run() {
        for with_record in [false, true] {
            let start = async || {
                if !with_record {
                    finished().await
                } else {
                    finished_with_its_record().await
                }
            };
            let clean = start().await;
            clean.remove("laptop").await.unwrap();
            for lost in [false, true] {
                for stop in 1..=clean.arango.calls().len() {
                    let fx = start().await;
                    if lost {
                        fx.arango.lose_answer_on(stop);
                    } else {
                        fx.arango.fail_on(stop);
                    }
                    let e = fx.remove("laptop").await.expect_err("the first run stops");
                    let m = format!("{e:#}");
                    assert!(m.contains("same `hades user remove` again"), "{m}");
                    let outcome = fx
                        .remove("laptop")
                        .await
                        .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
                    assert_eq!(outcome.database_left.as_deref(), Some("laptop_kb"));
                    assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
                    assert!(left(&fx).is_some());
                    assert_no_files(&fx);
                }
            }
        }
    }

    /// Stops that are not ArangoDB's: at each file, in the order of the steps.
    #[tokio::test]
    async fn a_remove_that_a_file_stops_is_finished_by_a_second_run() {
        let clean = finished().await;
        clean.remove("laptop").await.unwrap();
        for stop in ["left record", "password file", "clients file"] {
            let fx = finished().await;
            let mut admin = fx.admin();
            // A folder cannot be replaced by a file, or removed as one.
            let password = admin.users.password_path("laptop");
            let blocked = match stop {
                "left record" => Some(admin.users.path().join("laptop_kb.left.json")),
                "password file" => {
                    std::fs::remove_file(&password).unwrap();
                    Some(password)
                }
                _ => {
                    admin.clients_file = fx.unwritable_clients_file();
                    None
                }
            };
            if let Some(path) = &blocked {
                std::fs::create_dir(path).unwrap();
            }
            let e = remove(&admin, "laptop").await.expect_err(stop);
            assert!(!fx.arango.has_account("laptop"), "{stop}: {e:#}");
            // The entry still names the database.
            let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            assert!(doc.owner_of("laptop_kb").is_some(), "{stop}");
            drop(admin);
            if let Some(path) = &blocked {
                std::fs::remove_dir(path).unwrap();
            }
            fx.remove("laptop").await.unwrap();
            assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
            assert_no_files(&fx);
        }
    }

    // ── what a mark cannot do ──────────────────────────────────────

    /// The user can rewrite the mark, and that must not keep its account alive.
    #[tokio::test]
    async fn no_mark_stops_the_removal_of_the_account() {
        for owner in ["root", "hades", "Not A Name", "desk"] {
            let fx = finished().await;
            let forged = Mark {
                owner: Some(owner.into()),
                ..fx.arango.mark("laptop_kb").unwrap()
            };
            (*fx.arango).write_mark("laptop_kb", &forged).await.unwrap();
            fx.remove("laptop").await.unwrap();
            // The mark is not written.
            assert_eq!(fx.arango.writes(), ["delete_account laptop"], "{owner}");
            assert_eq!(fx.arango.mark("laptop_kb"), Some(forged));
            assert_no_files(&fx);
            assert!(left(&fx).is_some());
        }
    }

    /// A transfer to `desk` stopped and left it `rw`. Then the mark was changed
    /// so that nothing proves whose the database is: no grant is changed, and
    /// the outcome names `desk`.
    #[tokio::test]
    async fn who_still_reaches_a_database_with_an_unusable_mark_is_named() {
        for mark in ["broken", "root"] {
            let fx = finished().await;
            fx.add_without_database("desk").await.unwrap();
            fx.add_without_database("reader").await.unwrap();
            let stray = (*fx.arango).set_grant("desk", "laptop_kb", Grant::Rw);
            stray.await.unwrap();
            if mark == "broken" {
                fx.arango.break_mark("laptop_kb");
            } else {
                let forged = Mark {
                    owner: Some(mark.into()),
                    ..fx.arango.mark("laptop_kb").unwrap()
                };
                (*fx.arango).write_mark("laptop_kb", &forged).await.unwrap();
            }
            fx.arango.clear();
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(
                outcome.left(),
                ["account 'desk' holds rw on database 'laptop_kb'"],
                "{mark}"
            );
            assert_eq!(fx.arango.writes(), ["delete_account laptop"], "{mark}");
            assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::Rw);
            assert_no_files(&fx);
        }
    }

    // ── access through a grant that is not on the database ─────────

    /// `laptop` with its database, and `reader` with none that holds `grants`.
    /// The log is empty.
    async fn beside_a_reader_with(grants: &[(&str, Grant)]) -> Fx {
        let fx = finished().await;
        fx.add_without_database("reader").await.unwrap();
        for (on, grant) in grants {
            (*fx.arango).set_grant("reader", on, *grant).await.unwrap();
        }
        fx.arango.clear();
        fx
    }

    /// Each lets `reader` in, with what a report says of it.
    const INHERITED: [(&[(&str, Grant)], &str); 5] = [
        (&[("*", Grant::Rw)], "rw on every database by default"),
        (&[("*", Grant::Ro)], "ro on every database by default"),
        (&[("_system", Grant::Rw)], "rw on '_system'"),
        (&[("_system", Grant::Ro)], "ro on '_system'"),
        (
            &[("_system", Grant::Ro), ("*", Grant::None)],
            "ro on '_system'",
        ),
    ];

    async fn reader_reaches(fx: &Fx) -> bool {
        let login = fx.password("reader");
        let reached = (*fx.arango).login_works("reader", &login, "laptop_kb");
        reached.await.unwrap()
    }

    #[tokio::test]
    async fn remove_shuts_out_a_user_whose_access_is_inherited() {
        for (grants, _) in INHERITED {
            let fx = beside_a_reader_with(grants).await;
            assert!(reader_reaches(&fx).await, "{grants:?}");
            let outcome = fx.remove("laptop").await.unwrap();
            assert!(!reader_reaches(&fx).await, "{grants:?}");
            // One explicit `none`, and the grant it came from is as it was.
            assert_eq!(
                fx.arango.writes(),
                [
                    "delete_account laptop",
                    "set_grant reader laptop_kb none",
                    "write_mark laptop_kb",
                ],
                "{grants:?}"
            );
            for (on, grant) in grants {
                assert_eq!(fx.arango.grant("reader", on), *grant);
            }
            assert!(outcome.left().is_empty(), "{:?}", outcome.left());
        }
    }

    /// Wherever the first run stops, the second one shuts `reader` out.
    #[tokio::test]
    async fn a_stopped_remove_shuts_out_an_inherited_reader_on_the_second_run() {
        let start = || beside_a_reader_with(&[("_system", Grant::Ro)]);
        let clean = start().await;
        clean.remove("laptop").await.unwrap();
        for lost in [false, true] {
            for stop in 1..=clean.arango.calls().len() {
                let fx = start().await;
                if lost {
                    fx.arango.lose_answer_on(stop);
                } else {
                    fx.arango.fail_on(stop);
                }
                fx.remove("laptop").await.expect_err("the first run stops");
                fx.remove("laptop")
                    .await
                    .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
                assert!(!reader_reaches(&fx).await, "{stop}");
                assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
            }
        }
    }

    #[tokio::test]
    async fn remove_leaves_a_grant_that_gives_no_access() {
        const CLOSED: (&str, Grant) = ("laptop_kb", Grant::None);
        // An explicit `none` on the database wins, and two grants of `none`
        // elsewhere give nothing.
        for grants in [
            [("*", Grant::Rw), CLOSED],
            [("_system", Grant::Ro), CLOSED],
            [("_system", Grant::None), ("*", Grant::None)],
        ] {
            let fx = beside_a_reader_with(&grants).await;
            assert!(!reader_reaches(&fx).await, "{grants:?}");
            fx.remove("laptop").await.unwrap();
            let writes = ["delete_account laptop", "write_mark laptop_kb"];
            assert_eq!(fx.arango.writes(), writes);
        }
    }

    /// The mark does not let this command change a grant, so it says through
    /// which one the account gets in.
    #[tokio::test]
    async fn inherited_access_to_a_database_with_an_unusable_mark_is_named() {
        for (grants, shown) in INHERITED {
            let fx = beside_a_reader_with(grants).await;
            fx.arango.break_mark("laptop_kb");
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(
                outcome.left(),
                [format!(
                    "account 'reader' reaches database 'laptop_kb': it holds {shown}, and no \
                     grant on the database itself"
                )]
            );
            let why = &outcome.left_for_the_operator[0].why;
            assert!(why.contains("so no grant was changed"), "{why}");
            assert!(!why.contains("transfer that stopped"), "{why}");
            assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
        }
    }

    // ── a mark that cannot be written ──────────────────────────────

    /// Ruling 27: a user with `rw` can make ArangoDB refuse the write for good.
    #[tokio::test]
    async fn a_refused_mark_write_does_not_stop_a_removal() {
        // A finished user, and a stopped setup whose mark names it.
        for finished_user in [true, false] {
            let fx = if finished_user {
                finished().await
            } else {
                stopped_at("set_grant laptop laptop_kb rw").await
            };
            fx.arango.refuse("write_mark laptop_kb");
            let outcome = fx.remove("laptop").await.unwrap();
            assert!(outcome.account_deleted && !fx.arango.has_account("laptop"));
            assert_eq!(outcome.mark_not_written.as_deref(), Some("laptop_kb"));
            assert_eq!(outcome.mark_write_unknown, None);
            assert_eq!(outcome.database_left.as_deref(), Some("laptop_kb"));
            assert_eq!(outcome.unreadable_mark, None);
            assert_eq!(outcome.named_by_no_file, None);
            assert_no_files(&fx);
            assert_eq!(left(&fx).unwrap().removed_user, "laptop");
            let owner = fx.arango.mark("laptop_kb").unwrap().owner;
            assert_eq!(owner.as_deref(), Some("laptop"));

            // Once root has repaired the collection, nothing else is needed.
            fx.arango.allow_all();
            fx.transfer_new("laptop_kb", "desk").await.unwrap();
            fx.assert_finished("desk", "laptop_kb");
            assert_eq!(left(&fx), None);
        }
    }

    /// Ruling 38: the same requests as after a refusal, and the outcome tells
    /// the two apart. Either state of the mark lets a transfer open the database.
    #[tokio::test]
    async fn a_server_error_at_the_mark_does_not_stop_a_removal_and_is_not_a_refusal() {
        let refused = finished().await;
        refused.arango.refuse("write_mark laptop_kb");
        let outcome = refused.remove("laptop").await.unwrap();
        assert_eq!(outcome.mark_not_written.as_deref(), Some("laptop_kb"));
        assert_eq!(outcome.mark_write_unknown, None);
        for (status, stored) in [(500, false), (500, true), (502, true), (504, false)] {
            let fx = finished().await;
            fx.arango
                .answer_with("write_mark laptop_kb", status, stored);
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(fx.arango.calls(), refused.arango.calls());
            assert_eq!(outcome.mark_not_written, None, "{status} {stored}");
            assert_eq!(outcome.mark_write_unknown.as_deref(), Some("laptop_kb"));
            assert_eq!(outcome.database_left.as_deref(), Some("laptop_kb"));
            assert_no_files(&fx);
            assert_eq!(left(&fx).unwrap().removed_user, "laptop");
            let owner = fx.arango.mark("laptop_kb").unwrap().owner;
            assert_eq!(owner.is_none(), stored);

            fx.arango.allow_all();
            fx.transfer_new("laptop_kb", "desk").await.unwrap();
            fx.assert_finished("desk", "laptop_kb");
            assert_eq!(left(&fx), None);
        }
    }

    /// An entry and a record of one user lead to the mark twice, and the
    /// second read is the newer one.
    #[tokio::test]
    async fn the_outcome_says_what_was_last_seen_of_the_mark() {
        let database = Some("laptop_kb".to_owned());
        for (status, stored, not_written, unknown) in [
            // The second read finds no owner, so the write was stored.
            (500, true, None, None),
            (500, false, None, database.clone()),
            (400, false, database.clone(), None),
        ] {
            let fx = finished_with_its_record().await;
            fx.arango
                .answer_with("write_mark laptop_kb", status, stored);
            let outcome = fx.remove("laptop").await.unwrap();
            let reads = fx.arango.calls();
            let reads = reads.iter().filter(|c| *c == "read_mark laptop_kb");
            assert_eq!(reads.count(), 2);
            assert_eq!(outcome.mark_not_written, not_written, "{status} {stored}");
            assert_eq!(outcome.mark_write_unknown, unknown, "{status} {stored}");
            assert_no_files(&fx);
        }
    }

    /// Without an answer nobody knows what the mark says, so the entry stays.
    #[tokio::test]
    async fn a_mark_write_without_an_answer_stops_a_removal() {
        let clean = finished().await;
        clean.remove("laptop").await.unwrap();
        let calls = clean.arango.calls();
        let at = calls.iter().position(|c| c == "write_mark laptop_kb");
        for stored in [false, true] {
            let fx = finished().await;
            if stored {
                fx.arango.lose_answer_on(at.unwrap() + 1);
            } else {
                fx.arango.fail_on(at.unwrap() + 1);
            }
            let m = format!("{:#}", fx.remove("laptop").await.unwrap_err());
            assert!(m.contains("write_mark laptop_kb"), "{m}");
            assert_eq!(left(&fx), None);
            let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            assert!(doc.owner_of("laptop_kb").is_some());
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(outcome.mark_not_written, None);
            assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"));
        }
    }

    #[tokio::test]
    async fn a_database_without_a_mark_is_only_reported() {
        // Two databases: one that something else made, and one whose name this
        // command would never give.
        for database in ["plain_db", "1db"] {
            let fx = Fx::with(
                FakeArango::new()
                    .with_database(database)
                    .with_account("laptop"),
            );
            fx.write_entry("laptop", Some("laptop"), Some(database));
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(outcome.database_left.as_deref(), Some(database));
            assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
            let read = fx.arango.calls().contains(&format!("read_mark {database}"));
            assert_eq!(read, database == "plain_db");
            assert_eq!(fx.arango.mark(database), None);
            assert_no_files(&fx);
            let folder = std::fs::read_dir(fx.admin().users.path()).unwrap();
            assert_eq!(folder.count(), 1, "only the lock file");
        }
    }

    #[tokio::test]
    async fn a_mark_that_is_not_valid_stops_only_the_mark_write() {
        let fx = finished().await;
        fx.arango.break_mark("laptop_kb");
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.unreadable_mark.as_deref(), Some("laptop_kb"));
        assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
        assert!(left(&fx).is_none());
        assert_no_files(&fx);

        // The same for a stopped setup.
        let fx = stopped_at("explicit_grants hades").await;
        fx.arango.break_mark("laptop_kb");
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.unreadable_mark.as_deref(), Some("laptop_kb"));
        assert_eq!(outcome.left(), ["database 'laptop_kb'"]);
        assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
        assert!(left(&fx).is_none());
        assert_no_files(&fx);
    }

    #[tokio::test]
    async fn a_database_that_is_gone_is_not_reported_as_left() {
        let fx = Fx::with(FakeArango::new().with_account("laptop"));
        fx.write_entry("laptop", Some("laptop"), Some("laptop_kb"));
        assert_eq!(fx.remove("laptop").await.unwrap().database_left, None);
        assert_no_files(&fx);
    }

    // ── refusals ───────────────────────────────────────────────────

    #[tokio::test]
    async fn remove_refuses_a_client_without_an_account() {
        let fx = Fx::with(FakeArango::new().with_account("laptop"));
        fx.write_entry("laptop", None, None);
        let m = refused_text(fx.remove("laptop").await);
        assert!(
            m.contains(
                "client 'laptop' has no arango_user, so it is not a user this command manages"
            ),
            "{m}"
        );
        assert!(fx.arango.calls().is_empty());
    }

    #[tokio::test]
    async fn remove_refuses_a_name_it_does_not_know() {
        let fx = Fx::with(FakeArango::new().with_account("reader"));
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.clear();
        let m = refused_text(fx.remove("reader").await);
        assert!(m.contains("there is no user 'reader'"), "{m}");
        for name in ["", "../laptop", "Pasted-S3cret"] {
            let m = refused_text(fx.remove(name).await);
            assert!(
                m.contains("not a user name") && !m.contains("S3cret"),
                "{m}"
            );
        }
        assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
    }

    /// Ruling 11.
    #[tokio::test]
    async fn an_account_that_is_not_the_users_own_is_never_deleted() {
        // The daemon's loader has these, and it runs first.
        for account in ["root", "''", "hades"] {
            let fx = finished().await;
            fx.replace_account("laptop", account);
            refused_text(fx.remove("laptop").await);
            assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        }
        // The shared account under another name.
        let fx = finished().await;
        let mut admin = fx.admin();
        admin.service_account = "laptop".into();
        let m = refused_text(remove(&admin, "laptop").await);
        assert!(m.contains("not an account of its own"), "{m}");
        assert!(fx.arango.calls().is_empty());
        drop(admin);
        // Two entries with one account.
        fx.add("reader", "reader_kb").await.unwrap();
        fx.arango.clear();
        fx.replace_account("reader", "laptop");
        refused_text(fx.remove("laptop").await);
        assert!(fx.arango.calls().is_empty());
    }

    /// The same for the account of a stopped setup, which no entry names.
    #[tokio::test]
    async fn the_account_of_a_stopped_setup_is_held_to_the_same_rules() {
        // Another client logs in as it.
        let fx = stopped_at("create_database laptop_kb").await;
        fx.write_entry("reader", Some("laptop"), None);
        let m = refused_text(fx.remove("laptop").await);
        assert!(m.contains("client 'reader'"), "{m}");
        assert!(fx.arango.calls().is_empty());

        // It is the shared account, by the flag and by the record.
        for by_flag in [true, false] {
            let fx = stopped_at("create_database laptop_kb").await;
            let mut admin = fx.admin();
            if by_flag {
                admin.service_account = "laptop".into();
            } else {
                let mut record = admin.users.record("laptop").unwrap().unwrap();
                record.service_account = "laptop".into();
                admin.users.save_record(&record).unwrap();
            }
            let m = refused_text(remove(&admin, "laptop").await);
            assert!(m.contains("not an account of its own"), "{m}");
            assert!(fx.arango.calls().is_empty());
        }

        // Accounts that are never a user's, whatever the shared account is.
        for account in ["root", "hades"] {
            let fx = stopped_at("create_database laptop_kb").await;
            let mut admin = fx.admin();
            admin.service_account = "svc".into();
            let mut record = admin.users.record("laptop").unwrap().unwrap();
            record.name = account.into();
            record.service_account = "svc".into();
            admin.users.save_record(&record).unwrap();
            let m = refused_text(remove(&admin, account).await);
            assert!(m.contains("not an account of its own"), "{account}: {m}");
            assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        }

        // The shared account of the record is one whose grant is cleared.
        for service in ["root", "", "Not A Name"] {
            let fx = stopped_at("create_database laptop_kb").await;
            let mut record = fx.admin().users.record("laptop").unwrap().unwrap();
            record.service_account = service.into();
            fx.admin().users.save_record(&record).unwrap();
            let m = refused_text(fx.remove("laptop").await);
            assert!(m.contains("does not name a shared account"), "{m}");
            assert!(!m.contains("Not A Name"), "{m}");
            assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        }
    }

    // ── a stopped setup ────────────────────────────────────────────

    #[tokio::test]
    async fn remove_clears_a_stopped_setup() {
        // Review Focus 5.
        let fx = Fx::new();
        fx.arango.lose_ack("create_database");
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        fx.arango.clear();
        let outcome = fx.remove("laptop").await.unwrap();
        assert!(outcome.account_deleted);
        assert_eq!(outcome.left(), ["database 'laptop_kb'"]);
        assert_eq!(outcome.database_left, None);
        assert!(fx.arango.has_database("laptop_kb") && !fx.arango.has_account("laptop"));
        // Nobody can tell whose it is, so the shared account stays out, and
        // the database is not opened.
        assert_eq!(fx.arango.grant("hades", "laptop_kb"), Grant::None);
        assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
        assert!(!fx.arango.calls().contains(&"read_mark laptop_kb".into()));
        assert_no_files(&fx);
        fx.add("laptop", "second_kb").await.unwrap();
        fx.assert_finished("laptop", "second_kb");
    }

    #[tokio::test]
    async fn remove_leaves_an_account_it_cannot_prove_it_made() {
        let fx = Fx::new();
        fx.arango.lose_ack("create_account");
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        // A password file that this setup did not write.
        let path = fx.admin().users.password_path("laptop");
        std::fs::write(&path, "something else\n").unwrap();
        fx.arango.clear();
        let outcome = fx.remove("laptop").await.unwrap();
        assert!(!outcome.account_deleted);
        assert_eq!(outcome.left(), ["account 'laptop'"]);
        assert!(fx.arango.has_account("laptop"));
        assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
        assert!(path.exists());
        assert_eq!(fx.admin().users.record("laptop").unwrap(), None);

        // Nor does it stop the clearing that another client logs in as it.
        let fx = Fx::new();
        fx.arango.lose_ack("create_account");
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        fx.write_entry("reader", Some("laptop"), None);
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.left(), ["account 'laptop'"]);
        assert!(fx.arango.has_account("laptop"));
    }

    #[tokio::test]
    async fn remove_names_a_database_a_stopped_setup_left_unmarked() {
        let fx = stopped_at("apply_schema laptop_kb").await;
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.left(), ["database 'laptop_kb'"]);
        assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
        assert!(left(&fx).is_none());
        assert_no_files(&fx);
    }

    #[tokio::test]
    async fn a_marked_database_of_a_stopped_setup_can_be_transferred() {
        let fx = stopped_at("set_grant laptop laptop_kb rw").await;
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.database_left.as_deref(), Some("laptop_kb"));
        assert!(outcome.left_for_the_operator.is_empty());
        assert_eq!(fx.arango.mark("laptop_kb").unwrap().owner, None);
        assert_eq!(left(&fx).unwrap().removed_user, "laptop");
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        fx.assert_finished("desk", "laptop_kb");
    }

    #[tokio::test]
    async fn a_foreign_mark_in_the_database_of_a_stopped_setup_is_left() {
        let fx = stopped_at("write_mark laptop_kb").await;
        let foreign = Mark {
            setup_id: "0123abcd".into(),
            owner: Some("laptop".into()),
            made_at: "2026-12-24T00:00:00Z".into(),
        };
        (*fx.arango)
            .write_mark("laptop_kb", &foreign)
            .await
            .unwrap();
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.left(), ["database 'laptop_kb'"]);
        assert_eq!(fx.arango.writes(), ["delete_account laptop"]);
        assert_eq!(fx.arango.mark("laptop_kb"), Some(foreign));
        assert!(left(&fx).is_none());
    }

    /// Ruling 17(c). The listing does not show this grant, so nothing else
    /// would ever find it.
    #[tokio::test]
    async fn the_grant_on_a_database_that_was_never_made_is_cleared() {
        for call in [
            "create_database laptop_kb",
            "set_grant hades laptop_kb none",
        ] {
            let fx = stopped_at(call).await;
            let mut admin = fx.admin();
            // The account of the record, and not the one of the flag.
            admin.service_account = "elsewhere".into();
            let outcome = remove(&admin, "laptop").await.unwrap();
            assert_eq!(
                fx.arango.writes(),
                ["delete_account laptop", "clear_grant hades laptop_kb"]
            );
            assert!(outcome.left_for_the_operator.is_empty());
            assert_eq!(fx.arango.grant("hades", "laptop_kb"), Grant::Unset);
        }
        // The record is at that step, and says that no request was sent.
        let fx = stopped_at("create_database laptop_kb").await;
        let mut record = fx.admin().users.record("laptop").unwrap().unwrap();
        assert!(record.next == AddStep::Database && record.in_flight);
        record.in_flight = false;
        fx.admin().users.save_record(&record).unwrap();
        fx.remove("laptop").await.unwrap();
        assert_eq!(fx.arango.writes(), ["delete_account laptop"]);

        // This setup sent no grant, so one that is there is not its own.
        let fx = Fx::new();
        fx.arango.fail_on(4);
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        assert_eq!(fx.arango.writes(), ["create_account laptop"]);
        let hades = (*fx.arango).set_grant("hades", "laptop_kb", Grant::None);
        hades.await.unwrap();
        fx.remove("laptop").await.unwrap();
        assert_eq!(fx.arango.grant("hades", "laptop_kb"), Grant::None);
    }

    /// `add` writes no such name into a record, but root can.
    #[tokio::test]
    async fn a_name_that_is_no_user_database_in_a_record_is_not_opened() {
        for database in ["_system", "1db", "a/b"] {
            for next in [AddStep::Database, AddStep::Grants] {
                let fx = stopped_at("create_database laptop_kb").await;
                let mut record = fx.admin().users.record("laptop").unwrap().unwrap();
                (record.database, record.next) = (Some(database.into()), next);
                fx.admin().users.save_record(&record).unwrap();
                let outcome = fx.remove("laptop").await.unwrap();
                assert_eq!(fx.arango.calls(), ["delete_account laptop"]);
                assert_eq!(outcome.left(), [format!("database '{database}'")]);
                assert_eq!(outcome.database_left, None);
                assert_no_files(&fx);
            }
        }
    }

    #[tokio::test]
    async fn a_stopped_clearing_is_finished_by_a_second_run() {
        for state in [
            "create_database laptop_kb",
            "apply_schema laptop_kb",
            "set_grant laptop laptop_kb rw",
        ] {
            let clean = stopped_at(state).await;
            clean.remove("laptop").await.unwrap();
            for lost in [false, true] {
                for stop in 1..=clean.arango.calls().len() {
                    let fx = stopped_at(state).await;
                    if lost {
                        fx.arango.lose_answer_on(stop);
                    } else {
                        fx.arango.fail_on(stop);
                    }
                    fx.remove("laptop").await.expect_err("the first run stops");
                    fx.remove("laptop")
                        .await
                        .unwrap_or_else(|e| panic!("{state}, stop {stop}: {e:#}"));
                    assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"));
                    assert_no_files(&fx);
                }
            }
        }
    }

    #[tokio::test]
    async fn what_a_setup_made_and_is_gone_does_not_stop_the_clearing() {
        // The account, and the shared account that the record names.
        for account in ["laptop", "hades"] {
            let fx = stopped_at("create_database laptop_kb").await;
            (*fx.arango).delete_account(account).await.unwrap();
            let outcome = fx.remove("laptop").await.unwrap();
            assert_eq!(outcome.account_deleted, account != "laptop");
            assert!(outcome.left_for_the_operator.is_empty());
            assert_no_files(&fx);
        }
        // The database: a record that acknowledges one that is not there.
        let fx = stopped_at("create_database laptop_kb").await;
        let mut record = fx.admin().users.record("laptop").unwrap().unwrap();
        (record.next, record.in_flight) = (AddStep::Grants, false);
        fx.admin().users.save_record(&record).unwrap();
        let outcome = fx.remove("laptop").await.unwrap();
        assert!(outcome.left_for_the_operator.is_empty());
        assert_no_files(&fx);
    }

    /// The record of a finished setup was not removed, and the database has
    /// gone to `desk` since. A transfer keeps the `setup_id`.
    #[tokio::test]
    async fn an_old_record_does_not_take_a_database_from_its_new_owner() {
        let fx = finished_with_its_record().await;
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        fx.arango.clear();
        let outcome = fx.remove("laptop").await.unwrap();
        assert_eq!(outcome.database_left, None);
        assert_eq!(
            fx.arango.writes(),
            ["delete_account laptop", "delete_account laptop"]
        );
        assert!(left(&fx).is_none());
        fx.assert_finished("desk", "laptop_kb");
        assert_no_files(&fx);
    }
}

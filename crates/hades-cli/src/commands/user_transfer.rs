//! `hades user transfer` (g7, s35): a user database goes to another user.
//!
//! It never adopts. A database is moved only when a file of this command names
//! it, its mark is there, and the two agree. The files come first: without one,
//! not a single request is sent. What the mark says is only compared, because
//! the user of that database can rewrite it. Every account that gets a grant
//! here comes from the clients file.

use anyhow::{Context, Result, bail, ensure};

use super::mcp_clients::ClientsDoc;
use super::user::{Admin, acts_on_a_user, may_be_a_users_account};
use super::user_add::{AddRequest, Delivered, add, refusal};
use super::user_arango::{
    Grant, Mark, SYSTEM, UserBackend, gives_access, grant_differences, mark_is_invalid,
    mark_is_known_unwritten,
};
use super::user_store::check_database_name;

pub(crate) struct TransferRequest {
    pub database: String,
    pub to: String,
    /// With `--new`: how to make `to`, without a database of its own.
    pub new_user: Option<AddRequest>,
}

#[derive(Debug)]
pub(crate) struct TransferOutcome {
    /// The user that the clients file gave the database to before this run.
    pub from: Option<String>,
    /// This run made the new owner, or finished making it.
    pub made_user: bool,
    /// The new owner's entry was there with a certificate that was changed by
    /// hand, so no token was made for it (g9).
    pub entry_kept: bool,
    /// False when everything already said `to`.
    pub changed: bool,
    /// The agents of the old owner. They stay its agents, and hold no
    /// database, as it holds none (g8).
    pub agents_without_database: Vec<String>,
    /// The agents of the new owner, whose calls run in the database now (g8).
    pub agents_with_access: Vec<String>,
}

/// What the checks found, for the steps.
struct Plan {
    from: Option<String>,
    /// The old owner's account, when it exists.
    old_account: Option<String>,
    /// Other users' accounts that reach the database.
    others: Vec<String>,
    to_account: String,
    mark: Mark,
    /// `to` is still to be made, or its setup to be finished.
    make: bool,
    done: bool,
    agents_of_from: Vec<String>,
    agents_of_to: Vec<String>,
}

/// Give the database to `to`, or finish a transfer to it that stopped.
pub(crate) async fn transfer<B: UserBackend>(
    admin: &Admin<'_, B>,
    request: &TransferRequest,
) -> Result<TransferOutcome> {
    let (database, to) = (&request.database, &request.to);
    let plan = check(admin, request)
        .await
        .map_err(|e| refusal(format!("{e:#}")))?;
    let mut entry_kept = false;
    if !plan.done {
        if let Some(new_user) = request.new_user.as_ref().filter(|_| plan.make) {
            let made = add(admin, new_user).await;
            let made = made.with_context(|| format!("database '{database}' was not moved"))?;
            entry_kept = matches!(made.delivered, Delivered::EntryKept { .. });
        }
        steps(admin, request, &plan).await.with_context(|| {
            format!(
                "the transfer of database '{database}' to user '{to}' stopped. Run the same \
                 `hades user transfer` again to finish it{}",
                agents_left_behind(admin, request, &plan)
            )
        })?;
    }
    // Last: until everything else is done and checked, this may be the only
    // file that names the database (s35). A run that finds the rest done
    // removes one that an earlier run did not get to.
    let removed = admin.users.remove_left_database(database);
    removed.with_context(|| {
        format!(
            "database '{database}' belongs to user '{to}' now, and only the record that it had no \
             owner is left. Run the same `hades user transfer` again to remove it{}",
            agents_left_behind(admin, request, &plan)
        )
    })?;
    Ok(TransferOutcome {
        from: plan.from,
        made_user: plan.make,
        entry_kept,
        changed: !plan.done,
        agents_without_database: plan.agents_of_from,
        agents_with_access: plan.agents_of_to,
    })
}

/// The agents of the old owner, for the error of a run that stopped after the
/// clients file gave the database to the new one. The next run finds no old
/// owner there, so it cannot name them (g8).
fn agents_left_behind<B: UserBackend>(
    admin: &Admin<'_, B>,
    request: &TransferRequest,
    plan: &Plan,
) -> String {
    let moved = ClientsDoc::load(&admin.clients_file).is_ok_and(|doc| {
        let owner = doc.owner_of(&request.database);
        owner.is_some_and(|owner| owner.name == request.to)
    });
    match &plan.from {
        Some(from) if moved && !plan.agents_of_from.is_empty() => format!(
            ". The agents of '{from}' keep their entries and tokens, and hold no database now: \
             '{}'. `hades user agent remove <agent>` ends one",
            plan.agents_of_from.join("', '")
        ),
        _ => String::new(),
    }
}

/// The rules for `--db` and `--to`. A value that breaks one is not repeated: a
/// secret may have been pasted there.
pub(crate) fn check_names(database: &str, to: &str, service: &str) -> Result<()> {
    ensure!(
        may_be_a_users_account(to, service),
        "--to does not name a user: a name is 1 to 32 characters of a-z, 0-9, '-' and '_', \
         starting with a letter or digit, and never an account that is not a user's"
    );
    check_database_name(database)
}

/// Every refusal. Nothing is written here, on disk or in ArangoDB.
async fn check<B: UserBackend>(admin: &Admin<'_, B>, request: &TransferRequest) -> Result<Plan> {
    let (arango, service) = (admin.arango, &admin.service_account);
    let (database, to) = (&request.database, &request.to);
    let file = admin.clients_file.display();

    // ── from the files alone ───────────────────────────────────────
    check_names(database, to, service)?;
    let doc = ClientsDoc::load_or_new(&admin.clients_file)?;
    admin.check_entries(&doc)?;
    // Read also when an entry names the database, so that one that cannot be
    // used stops the run here and not after its last step.
    let left = admin.users.left_database(database)?;
    let holder = doc.owner_of(database);
    ensure!(
        holder.is_some() || left.is_some(),
        "database '{database}' is not the database of a user in {file}, and no left-database \
         record in {} names it, so this command does not open it",
        admin.users.path().display()
    );
    // The daemon refuses a user's database that another client names too, so
    // the clients file could not be saved after the grants had moved.
    if let Some(other) = doc
        .entries()
        .iter()
        .find(|e| e.arango_user.is_none() && e.default_db.as_ref() == Some(database))
    {
        bail!(
            "client '{}' in {file} has database '{database}' as its default_db and no \
             arango_user. Take one of the two out of the file first",
            other.name
        );
    }
    let entry = doc.entry(to);
    let to_account = match entry {
        Some(entry) => {
            if let Some(why) = acts_on_a_user(entry) {
                bail!(why);
            }
            if let Some(other) = entry.default_db.as_ref().filter(|db| *db != database) {
                bail!("user '{to}' already holds database '{other}'");
            }
            let account = entry.arango_user.clone();
            account.with_context(|| {
                format!("client '{to}' has no arango_user, so it cannot own a database")
            })?
        }
        None => {
            ensure!(
                request.new_user.is_some(),
                "user '{to}' is not in {file}. --new makes it in this run, with --token-file"
            );
            to.clone()
        }
    };
    // With an entry too when its setup stopped just before its last step: the
    // record would stay for ever.
    let make = request.new_user.is_some()
        && match entry {
            None => true,
            Some(entry) => entry.default_db.is_none() && admin.users.record(to)?.is_some(),
        };

    // ── from ArangoDB ──────────────────────────────────────────────
    let mark = match arango.read_mark(database).await {
        Ok(Some(mark)) => mark,
        Ok(None) => bail!(
            "database '{database}' carries no user mark, so it is not a user database \
             (or it is gone)"
        ),
        // Its content is not repeated: the user of the database wrote it.
        Err(e) if mark_is_invalid(&e) => bail!(
            "the mark of database '{database}' is not valid, so nothing proves that this command \
             made the database"
        ),
        Err(e) => return Err(e),
    };
    let from = holder.filter(|h| h.name != *to);
    // `remove` finishes also when ArangoDB refuses to take the owner out of the
    // mark. Its record then says that this owner is gone (s35).
    let removed = left.as_ref().filter(|_| holder.is_none());
    let agree = match &mark.owner {
        Some(owner) => {
            owner == to
                || from.is_some_and(|h| h.name == *owner)
                || removed.is_some_and(|left| left.removed_user == *owner)
        }
        None => from.is_none(),
    };
    if !agree {
        bail!(disagreement(
            database,
            mark.owner.as_deref(),
            from.map(|h| h.name.as_str()),
            service
        ));
    }
    if let Some(left) = removed {
        ensure!(
            left.setup_id == mark.setup_id,
            "database '{database}' carries the mark of another setup than the one whose user was \
             removed"
        );
    }
    let mut need = vec![service];
    if !make {
        need.push(&to_account);
    }
    for account in need {
        // A mistyped shared account too: the old owner would lose its access
        // before the grant that fails (s35).
        ensure!(
            arango.account_exists(account).await?,
            "the ArangoDB account '{account}' does not exist"
        );
    }
    if !make {
        let grants = arango.explicit_grants(&to_account).await?;
        if let Some((other, grant)) = grants
            .iter()
            .find(|(name, grant)| gives_access(**grant) && *name != database && *name != SYSTEM)
        {
            // The check after the last step would find it, with the database
            // already moved.
            bail!(
                "the account of user '{to}' holds {grant} on '{other}', and a user reaches only \
                 its own database. If a transfer that stopped left this, finish it, or send that \
                 database back to its owner. If not, set the grant to `none` as root"
            );
        }
    }
    let mut keep = vec![to.as_str()];
    keep.extend(from.map(|h| h.name.as_str()));
    let others = admin.others_with_access(&doc, database, &keep).await?;
    let others: Vec<String> = others.into_iter().map(|(account, _)| account).collect();
    let done = holder.is_some_and(|h| h.name == *to)
        && mark.owner.as_ref() == Some(to)
        && others.is_empty()
        && grant_differences(arango, &to_account, Some(database), service)
            .await?
            .is_empty();
    let mut old_account = from.and_then(|h| h.arango_user.clone());
    if let Some(account) = &old_account
        && !arango.account_exists(account).await?
    {
        old_account = None;
    }
    Ok(Plan {
        from: from.map(|h| h.name.clone()),
        old_account,
        others,
        to_account,
        mark,
        make,
        done,
        agents_of_from: from.map_or_else(Vec::new, |h| doc.agent_names(&h.name)),
        agents_of_to: doc.agent_names(to),
    })
}

/// Why a mark whose owner is neither the user that holds the database by the
/// clients file nor the new one stops a transfer, and what ends that state.
fn disagreement(database: &str, owner: Option<&str>, from: Option<&str>, service: &str) -> String {
    let (says, way_out) = match owner {
        Some(owner) if may_be_a_users_account(owner, service) => (
            format!("names '{owner}' as its owner"),
            format!(
                "If a transfer to '{owner}' stopped, run that one again, with --new when \
                 '{owner}' is not in the clients file"
            ),
        ),
        // Not repeated: whoever has `rw` on the database wrote it.
        Some(_) => (
            "names an owner that cannot be a user".into(),
            "This command did not write that, so it must be put right by hand".into(),
        ),
        None => (
            "names no owner".into(),
            "If a removal stopped, run `hades user remove` for that user again".into(),
        ),
    };
    let files = match from {
        Some(from) => format!("the clients file gives it to '{from}'"),
        None => "the files give it to no other user".into(),
    };
    format!(
        "the mark of database '{database}' {says}, and {files}. Run hades user list to see \
         what the files say. {way_out}"
    )
}

/// What holds when the mark could not be written, and the way back.
///
/// The write can be refused every time, so "run it again" is not enough. The
/// way back is open as long as the mark names the old owner, because it then
/// writes no mark (s35). `unwritten` is whether the mark is known to be as it
/// was.
fn stopped_at_the_mark(request: &TransferRequest, plan: &Plan, unwritten: bool) -> String {
    let (database, to) = (&request.database, &request.to);
    let holds = format!("user '{to}' holds `rw` on database '{database}' now");
    let Some(from) = &plan.from else {
        let mark = if unwritten { "does" } else { "may" };
        return format!(
            "{holds}, and its mark {mark} not name '{to}' yet. No other user holds the database, \
             so there is no move to take back"
        );
    };
    let mark = if unwritten {
        format!("the mark and the clients file still name '{from}'")
    } else {
        format!("the clients file still names '{from}', and the mark names one of the two")
    };
    let back = if plan.old_account.is_none() {
        format!("The ArangoDB account of '{from}' is gone, so the move cannot be taken back")
    } else {
        let limit = if unwritten {
            ""
        } else {
            ", unless the mark names the new owner already"
        };
        format!(
            "To take the move back, run `hades user transfer --db {database} --to {from}`: it \
             writes no mark{limit}"
        )
    };
    format!("{holds}, and {mark}. {back}")
}

/// The old owner loses its access first. Every step can be done twice.
async fn steps<B: UserBackend>(
    admin: &Admin<'_, B>,
    request: &TransferRequest,
    plan: &Plan,
) -> Result<()> {
    let (arango, service) = (admin.arango, &admin.service_account);
    let (database, to, account) = (&request.database, &request.to, &plan.to_account);
    for closed in plan.old_account.iter().chain(&plan.others).chain([service]) {
        arango.set_grant(closed, database, Grant::None).await?;
    }
    arango.set_grant(account, database, Grant::Rw).await?;
    arango.set_grant(account, SYSTEM, Grant::None).await?;
    // Not written when it says so already. That keeps the way back open when
    // ArangoDB refuses every write of the mark (s35).
    if plan.mark.owner.as_ref() != Some(to) {
        let mark = Mark {
            owner: Some(to.clone()),
            ..plan.mark.clone()
        };
        if let Err(e) = arango.write_mark(database, &mark).await {
            let unwritten = mark_is_known_unwritten(&e);
            return Err(e.context(stopped_at_the_mark(request, plan, unwritten)));
        }
    }

    // Read again: `add` may have written an entry since the checks.
    let mut doc = ClientsDoc::load(&admin.clients_file)?;
    if let Some(from) = &plan.from {
        doc.set_default_db(from, None)?;
    }
    doc.set_default_db(to, Some(database))?;
    doc.save(admin.users.gid())?;

    let differences = grant_differences(arango, account, Some(database), service).await?;
    ensure!(
        differences.is_empty(),
        "the grants of user '{to}' are not what they must be: {}",
        differences.join("; ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use hades_core::config::Password;
    use hades_core::test_support::with_auth_server;

    use super::*;
    use crate::commands::mcp_clients::{ClientTier, FileEntry};
    use crate::commands::user::testing::{Fx, ServerFx};
    use crate::commands::user_arango::testing::FakeArango;
    use crate::commands::user_arango::{Grant, Mark, UserBackend};
    use crate::commands::user_store::{AddStep, RECORD_FORMAT, SetupRecord};

    const CLEAN_WRITES: [&str; 5] = [
        "set_grant laptop laptop_kb none",
        "set_grant hades laptop_kb none",
        "set_grant desk laptop_kb rw",
        "set_grant desk _system none",
        "write_mark laptop_kb",
    ];

    /// `laptop` owns `laptop_kb`, `desk` holds no database, and the log is empty.
    async fn two_users() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add_without_database("desk").await.unwrap();
        fx.arango.clear();
        fx
    }

    /// `laptop_kb` after its owner was removed. The log is empty.
    async fn ownerless() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.remove("laptop").await.unwrap();
        fx.arango.clear();
        fx
    }

    /// A transfer to `desk` that must be refused: nothing was written, on the
    /// server or in the clients file, and the message says so.
    async fn refusal(fx: &Fx, database: &str) -> String {
        refusal_of(fx, database, "desk").await
    }

    /// As [`refusal`], of `laptop_kb` to `to`.
    async fn refusal_to(fx: &Fx, to: &str) -> String {
        refusal_of(fx, "laptop_kb", to).await
    }

    async fn refusal_of(fx: &Fx, database: &str, to: &str) -> String {
        let clients = std::fs::read(fx.clients_file()).ok();
        let before = fx.arango.writes();
        let e = fx.transfer(database, to).await.unwrap_err();
        let m = format!("{e:#}");
        assert_eq!(fx.arango.writes(), before, "{m}");
        assert_eq!(std::fs::read(fx.clients_file()).ok(), clients, "{m}");
        assert!(m.ends_with("Nothing was changed."), "{m}");
        m
    }

    /// As [`refusal`], and not one request was sent.
    async fn refusal_from_the_files(fx: &Fx, database: &str) -> String {
        fx.arango.clear();
        let m = refusal(fx, database).await;
        assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        m
    }

    /// Change the mark of `laptop_kb` as a user with `rw` there can.
    async fn forge(fx: &Fx, owner: Option<&str>) -> Mark {
        let forged = Mark {
            owner: owner.map(str::to_string),
            ..fx.arango.mark("laptop_kb").unwrap()
        };
        (*fx.arango).write_mark("laptop_kb", &forged).await.unwrap();
        forged
    }

    /// Stop a transfer to `desk` at the save of the clients file.
    async fn stop_at_the_clients_file(fx: &Fx) {
        let mut admin = fx.admin();
        admin.clients_file = fx.unwritable_clients_file();
        let request = TransferRequest {
            database: "laptop_kb".into(),
            to: "desk".into(),
            new_user: None,
        };
        let m = format!("{:#}", transfer(&admin, &request).await.unwrap_err());
        assert!(m.contains("cannot be written"), "{m}");
        assert!(m.contains("same `hades user transfer` again"), "{m}");
        assert_eq!(fx.arango.mark("laptop_kb").unwrap().owner.unwrap(), "desk");
    }

    /// A transfer to `desk` that stopped before the mark: `desk` holds `rw`,
    /// and `laptop` is still the owner. `reader` is a third user.
    async fn stopped_before_the_mark() -> Fx {
        let start = async || {
            let fx = two_users().await;
            fx.add_without_database("reader").await.unwrap();
            fx.arango.clear();
            fx
        };
        let clean = start().await;
        clean.transfer("laptop_kb", "desk").await.unwrap();
        let calls = clean.arango.calls();
        let at = calls.iter().position(|c| c == "write_mark laptop_kb");
        let fx = start().await;
        fx.arango.fail_on(at.unwrap() + 1);
        fx.transfer("laptop_kb", "desk").await.unwrap_err();
        assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::Rw);
        assert_eq!(
            fx.arango.mark("laptop_kb").unwrap().owner.unwrap(),
            "laptop"
        );
        fx
    }

    // ── a run that nothing stops ───────────────────────────────────

    /// The setup of `desk` stopped after its entry, and the operator then listed
    /// a certificate there. The transfer goes on and leaves it (g9).
    #[tokio::test]
    async fn a_certificate_added_by_hand_does_not_stop_a_transfer_to_a_new_user() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add_without_database("desk").await.unwrap();
        let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        let mut entry = doc.remove("desk").unwrap();
        let record = SetupRecord {
            format: RECORD_FORMAT.into(),
            name: "desk".into(),
            database: None,
            database_id: None,
            tier: ClientTier::Read,
            schema_sha256: None,
            service_account: "hades".into(),
            setup_id: "00ff".into(),
            next: AddStep::Done,
            in_flight: false,
            token_sha256: Some(entry.token_sha256.clone()),
            cert_sha256: None,
            cert_not_after: None,
        };
        fx.admin().users.save_record(&record).unwrap();
        entry.cert_sha256 = Some("d".repeat(64));
        doc.add(entry.clone()).unwrap();
        doc.save(fx.admin().users.gid()).unwrap();

        let outcome = fx.transfer_new("laptop_kb", "desk").await.unwrap();
        assert!(outcome.made_user && outcome.entry_kept);
        entry.default_db = Some("laptop_kb".into());
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        assert_eq!(doc.entry("desk"), Some(&entry));
        assert_eq!(fx.admin().users.record("desk").unwrap(), None);
    }

    #[tokio::test]
    async fn transfer_moves_access_old_owner_first() {
        let fx = two_users().await;
        let before = fx.arango.mark("laptop_kb").unwrap();
        let outcome = fx.transfer("laptop_kb", "desk").await.unwrap();
        assert_eq!(outcome.from.as_deref(), Some("laptop"));
        assert!(outcome.changed && !outcome.made_user);
        assert_eq!(fx.arango.writes(), CLEAN_WRITES);
        // The rest of the mark is kept.
        let mark = fx.arango.mark("laptop_kb").unwrap();
        assert_eq!(mark.owner.as_deref(), Some("desk"));
        assert_eq!(
            (mark.setup_id, mark.made_at),
            (before.setup_id, before.made_at)
        );
        fx.assert_finished("desk", "laptop_kb");
        // The old user keeps its account and entry, and holds no database.
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        assert_eq!(doc.entry("laptop").unwrap().default_db, None);
        assert!(fx.arango.has_account("laptop"));
        assert_eq!(fx.arango.grant("laptop", "laptop_kb"), Grant::None);
    }

    #[tokio::test]
    async fn transfer_new_makes_the_owner_in_the_same_run() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let outcome = fx.transfer_new("laptop_kb", "desk").await.unwrap();
        assert!(outcome.made_user && outcome.changed);
        assert_eq!(outcome.from.as_deref(), Some("laptop"));
        fx.assert_finished("desk", "laptop_kb");
    }

    #[tokio::test]
    async fn a_transfer_that_is_already_done_changes_nothing() {
        let fx = two_users().await;
        fx.transfer("laptop_kb", "desk").await.unwrap();
        fx.arango.clear();
        let clients = std::fs::read(fx.clients_file()).unwrap();
        for new in [false, true] {
            let outcome = if new {
                fx.transfer_new("laptop_kb", "desk").await
            } else {
                fx.transfer("laptop_kb", "desk").await
            }
            .unwrap();
            assert!(!outcome.changed && !outcome.made_user);
            assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
        }
        assert_eq!(std::fs::read(fx.clients_file()).unwrap(), clients);
    }

    /// The account comes from the entry, and the mark holds the user's name.
    #[tokio::test]
    async fn an_account_with_another_name_than_its_user_gets_the_grants() {
        let fx = Fx::with(FakeArango::new().with_account("desk-account"));
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.write_entry("desk", Some("desk-account"), None);
        fx.transfer("laptop_kb", "desk").await.unwrap();
        assert_eq!(fx.arango.grant("desk-account", "laptop_kb"), Grant::Rw);
        assert_eq!(fx.arango.mark("laptop_kb").unwrap().owner.unwrap(), "desk");
    }

    // ── a second run ───────────────────────────────────────────────

    #[tokio::test]
    async fn a_stopped_transfer_is_finished_by_a_second_run() {
        let clean = two_users().await;
        clean.transfer("laptop_kb", "desk").await.unwrap();
        let calls = clean.arango.calls().len();
        assert!(calls > CLEAN_WRITES.len());
        for lost in [false, true] {
            for stop in 1..=calls {
                let fx = two_users().await;
                if lost {
                    fx.arango.lose_answer_on(stop);
                } else {
                    fx.arango.fail_on(stop);
                }
                fx.transfer("laptop_kb", "desk")
                    .await
                    .expect_err("the first run stops");
                fx.transfer("laptop_kb", "desk")
                    .await
                    .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
                assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
            }
        }
    }

    #[tokio::test]
    async fn a_stopped_transfer_new_is_finished_and_keeps_its_token() {
        let start = async || {
            let fx = Fx::new();
            fx.add("laptop", "laptop_kb").await.unwrap();
            fx.arango.clear();
            fx
        };
        let clean = start().await;
        clean.transfer_new("laptop_kb", "desk").await.unwrap();
        let mut kept = 0;
        for stop in 1..=clean.arango.calls().len() {
            let fx = start().await;
            fx.arango.fail_on(stop);
            fx.transfer_new("laptop_kb", "desk")
                .await
                .expect_err("the first run stops");
            let path = fx.token_dir().join("desk.token");
            let token = std::fs::read(&path).ok();
            fx.transfer_new("laptop_kb", "desk")
                .await
                .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
            if token.is_some() {
                kept += 1;
                // No operands in the message: they are the token.
                assert!(std::fs::read(&path).ok() == token, "stop {stop}");
            }
            assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
            fx.assert_finished("desk", "laptop_kb");
        }
        assert!(kept > 0, "no run stopped after the token file");
    }

    /// The advice names the command that was run: `user add` would be refused.
    #[tokio::test]
    async fn a_transfer_new_that_stops_in_the_setup_names_itself() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.arango.lose_ack("create_account");
        let e = fx.transfer_new("laptop_kb", "desk").await.unwrap_err();
        let m = format!("{e:#}");
        assert!(m.contains("`hades user transfer`"), "{m}");
        assert!(!m.contains("hades user add"), "{m}");
        assert!(m.contains("database 'laptop_kb' was not moved"), "{m}");
        assert_eq!(fx.arango.grant("laptop", "laptop_kb"), Grant::Rw);
    }

    /// The new user is whole and only its setup record is left.
    #[tokio::test]
    async fn a_setup_record_left_beside_the_new_entry_is_finished() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        // A stop in the setup leaves a record. Put it back after the setup.
        fx.arango.lose_ack("set_grant");
        fx.add_without_database("desk").await.unwrap_err();
        let record = fx.admin().users.record("desk").unwrap().unwrap();
        fx.add_without_database("desk").await.unwrap();
        let hash = ClientsDoc::load(&fx.clients_file()).unwrap();
        let hash = hash.entry("desk").unwrap().token_sha256.clone();
        fx.admin()
            .users
            .save_record(&SetupRecord {
                token_sha256: Some(hash),
                ..record
            })
            .unwrap();
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        // That there is no record is one of these checks.
        fx.assert_finished("desk", "laptop_kb");
    }

    /// Ruling 19: the mark names the new owner and the file still the old one.
    #[tokio::test]
    async fn a_transfer_stopped_at_the_clients_file_is_finished() {
        let clean = two_users().await;
        clean.transfer("laptop_kb", "desk").await.unwrap();
        let fx = two_users().await;
        stop_at_the_clients_file(&fx).await;
        let outcome = fx.transfer("laptop_kb", "desk").await.unwrap();
        assert_eq!(outcome.from.as_deref(), Some("laptop"));
        assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"));

        // And when the old owner is removed first.
        let fx = two_users().await;
        stop_at_the_clients_file(&fx).await;
        fx.remove("laptop").await.unwrap();
        assert_eq!(fx.arango.mark("laptop_kb").unwrap().owner.unwrap(), "desk");
        fx.transfer("laptop_kb", "desk").await.unwrap();
        fx.assert_finished("desk", "laptop_kb");
        assert_eq!(fx.admin().users.left_database("laptop_kb").unwrap(), None);
    }

    /// The new owner of a stopped transfer was removed, and the mark still
    /// names it. The message says how to go on, and that works.
    #[tokio::test]
    async fn a_transfer_whose_new_owner_was_removed_is_finished_with_new() {
        let fx = two_users().await;
        fx.add_without_database("reader").await.unwrap();
        stop_at_the_clients_file(&fx).await;
        fx.remove("desk").await.unwrap();
        let e = fx.transfer("laptop_kb", "reader").await.unwrap_err();
        let m = format!("{e:#}");
        assert!(m.contains("run that one again, with --new"), "{m}");
        assert!(m.ends_with("Nothing was changed."), "{m}");
        std::fs::remove_file(fx.token_dir().join("desk.token")).unwrap();
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        fx.assert_finished("desk", "laptop_kb");
        fx.transfer("laptop_kb", "reader").await.unwrap();
        fx.assert_finished("reader", "laptop_kb");
    }

    #[tokio::test]
    async fn an_old_owner_without_its_account_does_not_stop_a_transfer() {
        let fx = two_users().await;
        (*fx.arango).delete_account("laptop").await.unwrap();
        fx.transfer("laptop_kb", "desk").await.unwrap();
        assert_eq!(fx.arango.writes(), CLEAN_WRITES[1..]);
        fx.assert_finished("desk", "laptop_kb");
    }

    /// A stopped transfer to `desk` that the operator then sends to `reader`.
    /// Nothing else would take the grant of `desk` back.
    #[tokio::test]
    async fn the_target_of_a_stopped_transfer_does_not_keep_access() {
        for removed_first in [false, true] {
            let fx = stopped_before_the_mark().await;
            if removed_first {
                fx.remove("laptop").await.unwrap();
                assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::None);
            }
            fx.transfer("laptop_kb", "reader").await.unwrap();
            assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::None);
            fx.assert_finished("reader", "laptop_kb");
        }
    }

    /// A third user that gets in through `*` or `_system` gets an explicit
    /// `none` on this one database, also when all the rest is done already.
    #[tokio::test]
    async fn a_transfer_shuts_out_a_user_whose_access_is_inherited() {
        // `reader` holds `none` on `_system` and nothing on `*` until then.
        let cases: [&[(&str, Grant)]; 5] = [
            &[("*", Grant::Rw)],
            &[("*", Grant::Ro)],
            &[("_system", Grant::Rw)],
            &[("_system", Grant::Ro)],
            &[("_system", Grant::Ro), ("*", Grant::None)],
        ];
        for grants in cases {
            for moved_before in [false, true] {
                let fx = two_users().await;
                fx.add_without_database("reader").await.unwrap();
                if moved_before {
                    fx.transfer("laptop_kb", "desk").await.unwrap();
                }
                for (on, grant) in grants {
                    let stray = (*fx.arango).set_grant("reader", on, *grant);
                    stray.await.unwrap();
                }
                let login = fx.password("reader");
                let reaches = || (*fx.arango).login_works("reader", &login, "laptop_kb");
                assert!(reaches().await.unwrap(), "{grants:?}");
                fx.arango.clear();
                let moved = fx.transfer("laptop_kb", "desk").await.unwrap();
                assert!(moved.changed, "{grants:?}");
                let writes = fx.arango.writes();
                let closed = writes.iter().filter(|w| w.contains(" reader "));
                let closed: Vec<_> = closed.collect();
                assert_eq!(closed, ["set_grant reader laptop_kb none"], "{grants:?}");
                assert!(!reaches().await.unwrap(), "{grants:?}");
                for (on, grant) in grants {
                    assert_eq!(fx.arango.grant("reader", on), *grant);
                }
                fx.assert_finished("desk", "laptop_kb");
                // Nothing is left to do, though that grant is still there.
                assert!(!fx.transfer("laptop_kb", "desk").await.unwrap().changed);
            }
        }
    }

    /// Wherever the first run stops, the second one shuts `reader` out.
    #[tokio::test]
    async fn a_stopped_transfer_shuts_out_an_inherited_reader_on_the_second_run() {
        let start = async || {
            let fx = two_users().await;
            fx.add_without_database("reader").await.unwrap();
            let stray = (*fx.arango).set_grant("reader", "_system", Grant::Ro);
            stray.await.unwrap();
            fx.arango.clear();
            fx
        };
        let clean = start().await;
        clean.transfer("laptop_kb", "desk").await.unwrap();
        for lost in [false, true] {
            for stop in 1..=clean.arango.calls().len() {
                let fx = start().await;
                if lost {
                    fx.arango.lose_answer_on(stop);
                } else {
                    fx.arango.fail_on(stop);
                }
                let first = fx.transfer("laptop_kb", "desk").await;
                first.expect_err("the first run stops");
                fx.transfer("laptop_kb", "desk")
                    .await
                    .unwrap_or_else(|e| panic!("second run after stop {stop}: {e:#}"));
                assert_eq!(fx.arango.grant("reader", "laptop_kb"), Grant::None);
                assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
            }
        }
    }

    /// The same command to the present owner takes a stopped transfer back.
    #[tokio::test]
    async fn a_stopped_transfer_can_be_taken_back() {
        let fx = stopped_before_the_mark().await;
        assert!(fx.transfer("laptop_kb", "laptop").await.unwrap().changed);
        assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::None);
        fx.assert_finished("laptop", "laptop_kb");
        // That grant alone is reason enough not to say "already done".
        let stray = (*fx.arango).set_grant("desk", "laptop_kb", Grant::Rw);
        stray.await.unwrap();
        assert!(fx.transfer("laptop_kb", "laptop").await.unwrap().changed);
        assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::None);
    }

    /// Ruling 27: ArangoDB refuses the mark every time, so the same command
    /// does not end it. The way back does, because it writes no mark.
    #[tokio::test]
    async fn a_transfer_whose_mark_is_refused_can_be_taken_back() {
        let fx = two_users().await;
        fx.arango.refuse("write_mark laptop_kb");
        for _ in 0..2 {
            let e = fx.transfer("laptop_kb", "desk").await.unwrap_err();
            let m = format!("{e:#}");
            assert!(
                m.contains("Run the same `hades user transfer` again"),
                "{m}"
            );
            let want = "user 'desk' holds `rw` on database 'laptop_kb' now, and the mark and the \
                        clients file still name 'laptop'. To take the move back, run `hades user \
                        transfer --db laptop_kb --to laptop`: it writes no mark: ";
            assert!(m.contains(want), "{m}");
            // And that is what holds.
            assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::Rw);
            let owner = fx.arango.mark("laptop_kb").unwrap().owner;
            assert_eq!(owner.as_deref(), Some("laptop"));
            let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            assert_eq!(doc.owner_of("laptop_kb").unwrap().name, "laptop");
        }
        fx.arango.clear();
        assert!(fx.transfer("laptop_kb", "laptop").await.unwrap().changed);
        assert!(!fx.arango.calls().contains(&"write_mark laptop_kb".into()));
        assert_eq!(fx.arango.grant("desk", "laptop_kb"), Grant::None);
        fx.assert_finished("laptop", "laptop_kb");
    }

    /// Ruling 38: after a 5xx the mark may be written or not, and nobody is
    /// stuck in either state.
    #[tokio::test]
    async fn a_server_error_at_the_mark_leaves_open_whom_it_names() {
        for (status, stored) in [(500, false), (500, true), (502, true), (504, false)] {
            let fx = two_users().await;
            fx.arango
                .answer_with("write_mark laptop_kb", status, stored);
            let m = format!("{:#}", fx.transfer("laptop_kb", "desk").await.unwrap_err());
            assert_eq!(fx.arango.writes(), CLEAN_WRITES);
            let want = "user 'desk' holds `rw` on database 'laptop_kb' now, and the clients file \
                        still names 'laptop', and the mark names one of the two. To take the move \
                        back, run `hades user transfer --db laptop_kb --to laptop`: it writes no \
                        mark, unless the mark names the new owner already: ";
            assert!(m.contains(want), "{status} {stored}: {m}");

            fx.arango.allow_all();
            if stored {
                // The way back is not open, and the refusal names the way on.
                let m = refusal_to(&fx, "laptop").await;
                assert!(m.contains("If a transfer to 'desk' stopped, run that one"));
                assert!(fx.transfer("laptop_kb", "desk").await.unwrap().changed);
                fx.assert_finished("desk", "laptop_kb");
            } else {
                assert!(fx.transfer("laptop_kb", "laptop").await.unwrap().changed);
                fx.assert_finished("laptop", "laptop_kb");
                fx.transfer("laptop_kb", "desk").await.unwrap();
                fx.assert_finished("desk", "laptop_kb");
            }
        }

        // Nobody held the database.
        for stored in [false, true] {
            let fx = ownerless().await;
            fx.add_without_database("desk").await.unwrap();
            fx.arango.answer_with("write_mark laptop_kb", 500, stored);
            let m = format!("{:#}", fx.transfer("laptop_kb", "desk").await.unwrap_err());
            assert!(m.contains("its mark may not name 'desk' yet"), "{m}");
            fx.arango.allow_all();
            fx.transfer("laptop_kb", "desk").await.unwrap();
            fx.assert_finished("desk", "laptop_kb");
        }
    }

    /// The message names no way that is not there.
    #[tokio::test]
    async fn a_stop_at_the_mark_says_only_what_is_known() {
        let stop =
            async |fx: &Fx| format!("{:#}", fx.transfer("laptop_kb", "desk").await.unwrap_err());
        // No answer: the mark may name either.
        let fx = two_users().await;
        fx.arango.lose_ack("write_mark");
        let m = stop(&fx).await;
        assert!(m.contains("the mark names one of the two"), "{m}");
        assert!(
            m.contains("unless the mark names the new owner already"),
            "{m}"
        );
        assert!(!m.contains("still name 'laptop'"), "{m}");

        // The old owner's account is gone.
        let fx = two_users().await;
        (*fx.arango).delete_account("laptop").await.unwrap();
        fx.arango.refuse("write_mark laptop_kb");
        let m = stop(&fx).await;
        assert!(m.contains("the move cannot be taken back"), "{m}");
        assert!(!m.contains("--to laptop"), "{m}");

        // Nobody held the database.
        let fx = ownerless().await;
        fx.add_without_database("desk").await.unwrap();
        fx.arango.refuse("write_mark laptop_kb");
        let m = stop(&fx).await;
        assert!(m.contains("its mark does not name 'desk' yet"), "{m}");
        assert!(m.contains("there is no move to take back"), "{m}");
    }

    #[tokio::test]
    async fn a_grant_without_effect_is_not_reported_as_done() {
        let fx = two_users().await;
        fx.arango.ignore_grant("desk laptop_kb rw");
        let e = fx.transfer("laptop_kb", "desk").await.unwrap_err();
        let m = format!("{e:#}");
        assert!(m.contains("'desk' holds unset on 'laptop_kb'"), "{m}");
    }

    // ── the left-database record ───────────────────────────────────

    #[tokio::test]
    async fn an_ownerless_database_goes_to_a_new_owner_and_its_record_goes_last() {
        let clean = ownerless().await;
        assert!(
            clean
                .admin()
                .users
                .left_database("laptop_kb")
                .unwrap()
                .is_some()
        );
        let outcome = clean.transfer_new("laptop_kb", "desk").await.unwrap();
        assert_eq!(outcome.from, None);
        clean.assert_finished("desk", "laptop_kb");
        assert_eq!(
            clean.admin().users.left_database("laptop_kb").unwrap(),
            None
        );
        // The record is there after a stop at any call, so a second run can
        // open the database.
        for stop in 1..=clean.arango.calls().len() {
            let fx = ownerless().await;
            fx.arango.fail_on(stop);
            fx.transfer_new("laptop_kb", "desk").await.unwrap_err();
            let left = fx.admin().users.left_database("laptop_kb").unwrap();
            assert!(left.is_some(), "stop {stop}");
            fx.transfer_new("laptop_kb", "desk").await.unwrap();
            assert_eq!(fx.state("laptop_kb"), clean.state("laptop_kb"), "{stop}");
        }
    }

    /// The first run stopped between its last check and the removal.
    #[tokio::test]
    async fn a_left_record_beside_a_finished_transfer_is_removed() {
        let fx = ownerless().await;
        let left = fx.admin().users.left_database("laptop_kb").unwrap();
        fx.transfer_new("laptop_kb", "desk").await.unwrap();
        fx.admin().users.save_left_database(&left.unwrap()).unwrap();
        fx.arango.clear();
        assert!(!fx.transfer("laptop_kb", "desk").await.unwrap().changed);
        assert!(fx.arango.writes().is_empty());
        assert_eq!(fx.admin().users.left_database("laptop_kb").unwrap(), None);
    }

    #[tokio::test]
    async fn a_left_record_that_is_no_regular_file_is_refused() {
        let fx = ownerless().await;
        fx.add_without_database("desk").await.unwrap();
        let path = fx.admin().users.path().join("laptop_kb.left.json");
        // The target holds the right record, so only a read of it would pass.
        let target = fx.token_dir().join("target");
        std::fs::rename(&path, &target).unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        assert!(m.contains("is not a regular file"), "{m}");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        assert!(m.contains("is not a regular file"), "{m}");
    }

    /// The database was dropped and made again since the removal.
    #[tokio::test]
    async fn a_left_record_of_another_setup_is_refused() {
        let fx = ownerless().await;
        fx.add_without_database("desk").await.unwrap();
        let mark = Mark {
            setup_id: "0123abcd".into(),
            ..fx.arango.mark("laptop_kb").unwrap()
        };
        (*fx.arango).write_mark("laptop_kb", &mark).await.unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("the mark of another setup"), "{m}");
    }

    /// Only the owner that the record says was removed counts as nobody, and
    /// only as long as no entry gives the database to a user.
    #[tokio::test]
    async fn a_mark_that_names_the_removed_user_does_not_stop_a_transfer() {
        let fx = ownerless().await;
        fx.add_without_database("desk").await.unwrap();
        forge(&fx, Some("laptop")).await;
        fx.transfer("laptop_kb", "desk").await.unwrap();
        fx.assert_finished("desk", "laptop_kb");

        // The same mark and record, with `reader` as the holder.
        let fx = ownerless().await;
        let left = fx.admin().users.left_database("laptop_kb").unwrap();
        fx.transfer_new("laptop_kb", "reader").await.unwrap();
        fx.admin().users.save_left_database(&left.unwrap()).unwrap();
        fx.add_without_database("desk").await.unwrap();
        forge(&fx, Some("laptop")).await;
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("names 'laptop' as its owner"), "{m}");
    }

    // ── refusals from the files alone ──────────────────────────────

    /// Ruling 12.
    #[tokio::test]
    async fn a_database_that_no_file_names_is_not_opened() {
        let fx = Fx::with(FakeArango::new().with_database("plain_db"));
        fx.add_without_database("desk").await.unwrap();
        // Without an account an entry is no proof.
        fx.write_entry("reader", None, Some("plain_db"));
        for database in ["plain_db", "absent_db"] {
            let m = refusal_from_the_files(&fx, database).await;
            let want = format!(
                "database '{database}' is not the database of a user in {}, and no \
                 left-database record in {} names it, so this command does not open it",
                fx.clients_file().display(),
                fx.admin().users.path().display()
            );
            assert!(m.contains(&want), "{m}");
        }
        // The record of an unfinished setup does not open it either.
        fx.arango.lose_ack("apply_schema");
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        assert!(m.contains("no left-database record in"), "{m}");
        for database in ["_system", "../x", ""] {
            let m = refusal_from_the_files(&fx, database).await;
            assert!(m.contains("not a name for a user database"), "{m}");
        }
    }

    #[tokio::test]
    async fn a_target_that_holds_a_database_is_refused() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add("desk", "desk_kb").await.unwrap();
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        assert!(
            m.contains("user 'desk' already holds database 'desk_kb'"),
            "{m}"
        );
    }

    #[tokio::test]
    async fn a_target_without_an_account_is_refused() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.write_entry("desk", None, None);
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        assert!(m.contains("client 'desk' has no arango_user"), "{m}");
    }

    #[tokio::test]
    async fn a_missing_target_names_the_new_flag() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        let want = format!("user 'desk' is not in {}", fx.clients_file().display());
        assert!(m.contains(&want) && m.contains("--new"), "{m}");
    }

    /// Ruling 11, for the new owner and for the old one.
    #[tokio::test]
    async fn an_account_that_is_not_a_users_own_is_refused() {
        // `desk` and then `laptop` has the shared account.
        for service in ["desk", "laptop"] {
            let fx = two_users().await;
            let mut admin = fx.admin();
            admin.service_account = service.into();
            // The name of the target is another one, so the entry is at fault.
            let to = if service == "desk" { "laptop" } else { "desk" };
            let request = TransferRequest {
                database: "laptop_kb".into(),
                to: to.into(),
                new_user: None,
            };
            let m = format!("{:#}", transfer(&admin, &request).await.unwrap_err());
            assert!(m.contains(&format!("client '{service}'")), "{m}");
            assert!(m.contains("not an account of its own"), "{m}");
            assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());
        }
        // The daemon's loader has these, and it runs first.
        for account in ["root", "''", "hades"] {
            for name in ["desk", "laptop"] {
                let fx = two_users().await;
                fx.replace_account(name, account);
                let m = refusal_from_the_files(&fx, "laptop_kb").await;
                assert!(m.contains(&format!("'{name}'")), "{account}: {m}");
            }
        }
        // As a name, which goes into the mark. A pasted secret is not repeated.
        let fx = two_users().await;
        for to in ["root", "hades", "", "Pasted-S3cret"] {
            fx.arango.clear();
            let m = format!("{:#}", fx.transfer("laptop_kb", to).await.unwrap_err());
            assert!(m.contains("--to does not name a user"), "{m}");
            assert!(!m.contains("S3cret"), "{m}");
            assert!(fx.arango.calls().is_empty());
        }
    }

    /// The daemon refuses a file where such an entry names a user's database,
    /// so the save at the end could never succeed.
    #[tokio::test]
    async fn another_client_that_names_the_database_is_refused_first() {
        let fx = ownerless().await;
        fx.add_without_database("desk").await.unwrap();
        fx.write_entry("reader", None, Some("laptop_kb"));
        let m = refusal_from_the_files(&fx, "laptop_kb").await;
        assert!(m.contains("client 'reader'"), "{m}");
    }

    // ── refusals that ask ArangoDB ─────────────────────────────────

    #[tokio::test]
    async fn a_database_without_the_mark_cannot_be_transferred() {
        let fx = Fx::with(
            FakeArango::new()
                .with_database("plain_db")
                .with_account("reader"),
        );
        fx.add_without_database("desk").await.unwrap();
        fx.write_entry("reader", Some("reader"), Some("plain_db"));
        fx.arango.clear();
        let m = refusal(&fx, "plain_db").await;
        assert!(
            m.contains(
                "database 'plain_db' carries no user mark, so it is not a user \
                 database"
            ),
            "{m}"
        );
        assert!(fx.arango.writes().is_empty());
    }

    /// The user of a database can write anything into its mark.
    #[tokio::test]
    async fn a_forged_owner_gets_nothing_and_stops_the_transfer() {
        for owner in ["root", "hades", "Not A Name", "", "reader"] {
            let fx = two_users().await;
            forge(&fx, Some(owner)).await;
            let m = refusal(&fx, "laptop_kb").await;
            assert!(m.contains("Run hades user list"), "{m}");
            assert!(!m.contains("Not A Name"), "{m}");
            let named = m.contains("names 'reader' as its owner");
            assert_eq!(named, owner == "reader", "{m}");
            let calls = fx.arango.calls();
            assert!(
                calls.iter().all(|c| !c.starts_with("set_grant")),
                "{calls:?}"
            );
        }
    }

    /// The same for a database that only a left-database record names.
    #[tokio::test]
    async fn an_ownerless_database_whose_mark_names_another_is_refused() {
        let fx = ownerless().await;
        fx.add_without_database("desk").await.unwrap();
        forge(&fx, Some("reader")).await;
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("names 'reader' as its owner"), "{m}");
        assert!(m.contains("Run hades user list"), "{m}");
    }

    /// The clients file gives the database to `laptop`, and the mark to nobody:
    /// a removal of `laptop` that stopped.
    #[tokio::test]
    async fn a_database_whose_owner_is_half_removed_is_refused() {
        let fx = two_users().await;
        forge(&fx, None).await;
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("the clients file gives it to 'laptop'"), "{m}");
        assert!(m.contains("Run hades user list"), "{m}");
    }

    #[tokio::test]
    async fn a_mark_that_is_not_valid_stops_a_transfer() {
        let fx = two_users().await;
        fx.arango.break_mark("laptop_kb");
        let m = refusal(&fx, "laptop_kb").await;
        assert!(
            m.contains("the mark of database 'laptop_kb' is not valid"),
            "{m}"
        );
        // What the mark holds is not repeated.
        assert!(!m.contains("forged"), "{m}");
    }

    #[tokio::test]
    async fn a_missing_account_is_refused_before_the_old_owner_loses_access() {
        // The target's, and the shared one, which a typing error names.
        let fx = two_users().await;
        (*fx.arango).delete_account("desk").await.unwrap();
        let m = refusal(&fx, "laptop_kb").await;
        assert!(m.contains("account 'desk' does not exist"), "{m}");

        let fx = two_users().await;
        let mut admin = fx.admin();
        admin.service_account = "hadse".into();
        let request = TransferRequest {
            database: "laptop_kb".into(),
            to: "desk".into(),
            new_user: None,
        };
        let m = format!("{:#}", transfer(&admin, &request).await.unwrap_err());
        assert!(m.contains("'hadse' does not exist"), "{m}");
        assert!(fx.arango.writes().is_empty());
    }

    /// The last check would fail every run, after the database has moved.
    #[tokio::test]
    async fn a_target_that_reaches_another_database_is_refused_first() {
        for on in ["other_kb", "*"] {
            let fx = Fx::with(FakeArango::new().with_database("other_kb"));
            fx.add("laptop", "laptop_kb").await.unwrap();
            fx.add_without_database("desk").await.unwrap();
            (*fx.arango).set_grant("desk", on, Grant::Ro).await.unwrap();
            let m = refusal(&fx, "laptop_kb").await;
            assert!(m.contains(&format!("holds ro on '{on}'")), "{m}");
        }
    }

    // ── secrets ────────────────────────────────────────────────────

    #[tokio::test]
    async fn no_secret_reaches_the_left_record_or_an_error() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let mut secrets = vec![
            fx.arango.password_of("laptop").unwrap(),
            Password::new(fx.token("laptop").trim()),
        ];
        fx.remove("laptop").await.unwrap();
        let path = fx.admin().users.path().join("laptop_kb.left.json");
        let mut text = std::fs::read_to_string(path).unwrap();
        // A stop at the mark: the new user is whole and the transfer is not.
        fx.arango.lose_ack("write_mark");
        let e = fx.transfer_new("laptop_kb", "desk").await.unwrap_err();
        text.push_str(&format!("{e:#} {e:?}"));
        secrets.push(fx.arango.password_of("desk").unwrap());
        secrets.push(Password::new(fx.token("desk").trim()));
        assert!(secrets.iter().all(|s| !text.contains(s.expose())));
    }

    // ── the real server ────────────────────────────────────────────

    #[tokio::test]
    async fn server_transfer_moves_access_to_the_new_owner() {
        with_auth_server("userxfer", |server| async move {
            let fx = ServerFx::new(&server).await;
            let [a, b, c, d] = ["a", "b", "c", "d"].map(|n| server.name(n));
            let kb = server.name("kb");
            fx.add(&a, &kb).await.unwrap();
            let create = fx
                .arango
                .calls()
                .iter()
                .position(|call| call.starts_with("create_database "))
                .unwrap();
            fx.assert_walled(&a, &kb).await;

            fx.transfer_new(&kb, &b).await.unwrap();
            fx.assert_walled(&b, &kb).await;
            assert!(!fx.logs_in(&a, &kb).await, "the old owner is let in");

            // An ownerless database goes to a third user.
            let password = fx.password(&b);
            fx.remove(&b).await.unwrap();
            let arango = &*fx.arango;
            assert!(!arango.login_works(&b, &password, &kb).await.unwrap());
            assert!(!fx.shared_account_reaches(&kb).await);
            fx.transfer_new(&kb, &c).await.unwrap();
            fx.assert_walled(&c, &kb).await;

            // A setup that stopped before its database was made leaves nothing
            // that would act on a later database of that name.
            let never = server.name("never");
            fx.arango.fail_on(create + 1);
            let m = format!("{:#}", fx.add(&d, &never).await.unwrap_err());
            assert!(m.contains("create_database"), "{m}");
            fx.remove(&d).await.unwrap();
            let body = serde_json::json!({ "name": never });
            server.root().post("database", &body).await.unwrap();
            assert!(fx.shared_account_reaches(&never).await);

            // It was made by something else, so it is not opened.
            fx.arango.clear();
            let m = format!("{:#}", fx.transfer(&never, &a).await.unwrap_err());
            assert!(m.contains("does not open it"), "{m}");
            assert!(fx.arango.calls().is_empty(), "{:?}", fx.arango.calls());

            // Nor used when an entry names it: it has no mark.
            fx.write_entry(&d, Some(&d), Some(&never));
            let m = format!("{:#}", fx.transfer(&never, &a).await.unwrap_err());
            assert!(m.contains("carries no user mark"), "{m}");
            assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
        })
        .await;
    }

    #[test]
    fn every_entry_is_held_to_the_account_rules() {
        // The loader refuses most of these first, so they are put into a
        // document that was never a file.
        let fx = Fx::new();
        let admin = fx.admin();
        let entry = |name: &str, account: &str| FileEntry {
            name: name.into(),
            tier: ClientTier::Read,
            token_sha256: "a".repeat(64),
            default_db: None,
            arango_user: Some(account.into()),
            agent_of: None,
            cert_sha256: None,
            cert_not_after: None,
        };
        for bad in ["", "root", "hades", "Not A Name"] {
            let mut doc = ClientsDoc::load_or_new(&fx.clients_file()).unwrap();
            doc.add(entry("reader", "reader")).unwrap();
            admin.check_entries(&doc).unwrap();
            doc.add(entry("desk", bad)).unwrap();
            let m = format!("{:#}", admin.check_entries(&doc).unwrap_err());
            assert!(m.contains("client 'desk'"), "{bad}: {m}");
            assert!(!m.contains("Not A Name"), "{m}");
        }
        let mut doc = ClientsDoc::load_or_new(&fx.clients_file()).unwrap();
        doc.add(entry("reader", "shared")).unwrap();
        doc.add(entry("desk", "shared")).unwrap();
        let m = format!("{:#}", admin.check_entries(&doc).unwrap_err());
        assert!(
            m.contains("client 'reader'") && m.contains("another"),
            "{m}"
        );
    }
}

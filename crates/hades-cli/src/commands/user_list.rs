//! `hades user list` (g7, s35): what the files say about the users, and whether
//! ArangoDB agrees.
//!
//! It changes nothing: it takes no lock, writes no file and sends only reads.
//! It opens a database only when a client entry with an account names it. So a
//! database without an owner is known here from its record in the users folder,
//! and nothing walks over all databases.
//!
//! What a mark says is shown and never acted on: the user of that database can
//! write anything into it.

use std::path::Path;

use anyhow::Result;
use chrono::NaiveDate;
use serde_json::{Value, json};

use super::mcp_accounts::read_secret_file;
use super::mcp_clients::{ClientsDoc, FileEntry, valid_name};
use super::user::may_be_a_users_account;
use super::user_arango::{UserBackend, grant_differences};
use super::user_store::{UsersDir, check_database_name};

/// The data of the report, and whether nothing in it is wrong. `arango` is
/// `None` with `--files-only`. `today` is a UTC date, as the daemon counts.
pub(crate) async fn list<B: UserBackend>(
    arango: Option<&B>,
    users: &UsersDir,
    clients_file: &Path,
    service: &str,
    today: NaiveDate,
) -> Result<(Value, bool)> {
    let mut problems = Vec::new();
    // Not an error: a first `user add` that stopped has left a record and no
    // clients file yet.
    let doc = ClientsDoc::load_or_new(clients_file)?;
    if !doc.existed() {
        let path = clients_file.display();
        problems.push(format!("MCP clients file {path} does not exist"));
    }

    let (mut rows, mut agents, mut other_clients) = (Vec::new(), Vec::new(), Vec::new());
    let mut all_agree = true;
    for entry in doc.entries() {
        let (days_left, past) = end_of_certificate(entry, today);
        if let Some(user) = &entry.agent_of {
            // Its database, its login and its tier are its user's or fixed, and
            // the loader has checked that the user is there (g8).
            all_agree &= past.is_none();
            agents.push(json!({
                "name": entry.name,
                "agent_of": user,
                "cert_sha256": entry.cert_sha256,
                "cert_not_after": entry.cert_not_after,
                "cert_days_left": days_left,
                "differs": past.as_slice(),
            }));
            continue;
        }
        let Some(account) = &entry.arango_user else {
            other_clients.push(json!({
                "name": entry.name,
                "tier": entry.tier,
                "database": entry.default_db,
            }));
            continue;
        };
        let mut differs = differences(arango, users, entry, account, service).await;
        differs.extend(past);
        all_agree &= differs.is_empty();
        rows.push(json!({
            "name": entry.name,
            "tier": entry.tier,
            "arango_user": account,
            "database": entry.default_db,
            "cert_sha256": entry.cert_sha256,
            "cert_not_after": entry.cert_not_after,
            "cert_days_left": days_left,
            "agents": doc.agent_names(&entry.name),
            "differs": differs,
        }));
    }

    let setups = usable(users.records()?, &mut problems);
    let unfinished: Vec<Value> = setups
        .iter()
        .map(|r| json!({ "name": r.name, "database": r.database, "next": r.next }))
        .collect();
    // A record is out of date when a user holds a database of that name again.
    let left = usable(users.left_databases()?, &mut problems);
    let ownerless: Vec<Value> = left
        .iter()
        .filter(|left| doc.owner_of(&left.database).is_none())
        .map(|left| {
            json!({
                "database": left.database,
                "removed_user": left.removed_user,
                "removed_at": left.removed_at,
            })
        })
        .collect();

    let ok = all_agree && problems.is_empty();
    let data = json!({
        "users": rows,
        "agents": agents,
        "other_clients": other_clients,
        "unfinished_setups": unfinished,
        "ownerless_databases": ownerless,
        "problems": problems,
        "arango_checked": arango.is_some(),
    });
    Ok((data, ok))
}

/// The days until the stated end of the entry's certificate, and what is wrong
/// once that day is past.
fn end_of_certificate(entry: &FileEntry, today: NaiveDate) -> (Option<i64>, Option<String>) {
    // The clients file has passed the daemon's loader, so a date that is there
    // is valid.
    let not_after = entry.cert_not_after.as_deref();
    let end = not_after.and_then(|date| NaiveDate::parse_from_str(date, "%Y-%m-%d").ok());
    // The endpoint goes on accepting it, so nothing else would stop a script
    // that goes by the exit code (g9). Below zero, as in the daemon's warning:
    // the stated date itself is still a good day.
    let past = end.filter(|end| *end < today);
    (
        end.map(|end| (end - today).num_days()),
        past.map(|end| format!("certificate past its stated end date {end}")),
    )
}

/// What `user list` says on stderr: every difference and every problem in full,
/// each unfinished setup and each database without an owner. The table shows
/// the users alone and cuts long cells (s35).
///
/// Built from the report and nothing else, so it shows no more than that does.
/// The report of a listing that failed has none of these fields.
pub(crate) fn list_notices(report: &Value) -> Vec<String> {
    let items = |from: &Value, key: &str| from[key].as_array().cloned().unwrap_or_default();
    let text = |from: &Value| from.as_str().unwrap_or_default().to_owned();
    let mut notices = Vec::new();
    for user in items(report, "users") {
        let name = text(&user["name"]);
        for line in items(&user, "differs") {
            notices.push(format!("User '{name}': {}", text(&line)));
        }
    }
    for agent in items(report, "agents") {
        let (name, user) = (text(&agent["name"]), text(&agent["agent_of"]));
        for line in items(&agent, "differs") {
            notices.push(format!("Agent '{name}' of '{user}': {}", text(&line)));
        }
    }
    for line in items(report, "problems") {
        notices.push(format!("Problem: {}", text(&line)));
    }
    for setup in items(report, "unfinished_setups") {
        let name = text(&setup["name"]);
        let database = match setup["database"].as_str() {
            Some(database) => format!(" with database '{database}'"),
            None => String::new(),
        };
        // This command takes no lock, so the setup may be going on right now, and
        // then the removal would take a good user away (s35).
        notices.push(format!(
            "The setup of user '{name}'{database} is unfinished, at step '{}'. A `hades user add` \
             or `hades user transfer --new` that is running now shows the same way. If no command \
             is working on it, finish it with the command that began it, or clear it with `hades \
             user remove {name} --force`.",
            text(&setup["next"])
        ));
    }
    for left in items(report, "ownerless_databases") {
        notices.push(format!(
            "Database '{}' has no owner. Its user '{}' was removed at {}.",
            text(&left["database"]),
            text(&left["removed_user"]),
            text(&left["removed_at"])
        ));
    }
    notices
}

/// The records that can be used. Each other one gets a line in `problems`, so
/// that it does not hide the rest.
fn usable<T>(records: Vec<Result<T>>, problems: &mut Vec<String>) -> Vec<T> {
    let mut good = Vec::new();
    for record in records {
        match record {
            Ok(record) => good.push(record),
            // The outer message alone. It names the file, and the causes under
            // it can quote what the file holds.
            Err(e) => problems.push(e.to_string()),
        }
    }
    good
}

/// What is wrong with one user. An error is a line here too, so that one user
/// does not hide the others.
async fn differences<B: UserBackend>(
    arango: Option<&B>,
    users: &UsersDir,
    entry: &FileEntry,
    account: &str,
    service: &str,
) -> Vec<String> {
    let name = &entry.name;
    // The grant lines would call for `none` on `_system`, which is not for the
    // shared account. The other subcommands refuse such a file as a whole.
    if !may_be_a_users_account(account, service) {
        return vec![format!(
            "the arango_user of client '{name}' is a shared account and not an account of its own"
        )];
    }
    let mut lines = Vec::new();
    let path = users.password_path(account);
    // As the daemon reads it.
    let password = match read_secret_file(&format!("user '{name}'"), &path, 0o007) {
        Ok(password) => Some(password),
        Err(e) => {
            lines.push(format!("{e:#}"));
            None
        }
    };
    let Some(arango) = arango else {
        return lines;
    };

    let database = entry.default_db.as_deref();
    match grant_differences(arango, account, database, service).await {
        Ok(found) => lines.extend(found),
        Err(e) => lines.push(format!("{e:#}")),
    }
    // Without a database there is no login to try: an account that holds only
    // `none` gets in nowhere, also with the right password.
    let Some(database) = database else {
        return lines;
    };
    if check_database_name(database).is_err() {
        lines.push(format!(
            "'{database}' is not a name that `hades user add` gives a database, so it was not \
             opened"
        ));
        return lines;
    }
    if let Some(password) = &password {
        match arango.login_works(account, password, database).await {
            Ok(true) => {}
            Ok(false) => lines.push(format!(
                "login refused with the password in {}",
                path.display()
            )),
            Err(e) => lines.push(format!("{e:#}")),
        }
    }
    lines.extend(mark_difference(arango, name, database).await);
    lines
}

/// What the mark of `database` says other than that `name` owns it.
async fn mark_difference<B: UserBackend>(arango: &B, name: &str, database: &str) -> Option<String> {
    let mark = match arango.read_mark(database).await {
        Ok(Some(mark)) => mark,
        Ok(None) => {
            return Some(format!(
                "database '{database}' carries no user mark, or it is gone"
            ));
        }
        // No cause: it can quote the mark.
        Err(_) => return Some(format!("the mark of '{database}' cannot be read")),
    };
    match mark.owner.as_deref() {
        Some(owner) if owner == name => None,
        Some(owner) if valid_name(owner) => {
            Some(format!("the mark of '{database}' names '{owner}' as owner"))
        }
        Some(_) => Some(format!(
            "the mark of '{database}' names an owner that is not a valid user name"
        )),
        None => Some(format!("the mark of '{database}' names no owner")),
    }
}

#[cfg(test)]
mod tests {
    use std::fs::Permissions;
    use std::os::unix::fs::PermissionsExt;

    use chrono::TimeDelta;
    use hades_core::config::Password;
    use hades_core::test_support::with_auth_server;

    use super::*;
    use crate::commands::output::find_primary_array;
    use crate::commands::user::testing::{Fx, ServerFx};
    use crate::commands::user_add::add;
    use crate::commands::user_arango::testing::{Counted, FakeArango};
    use crate::commands::user_arango::{Grant, Mark};

    /// `laptop` with `laptop_kb` and `reader` with `reader_kb`, finished. The
    /// log is empty.
    async fn two_users() -> Fx {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add("reader", "reader_kb").await.unwrap();
        fx.arango.clear();
        fx
    }

    async fn files_only(fx: &Fx) -> (Value, bool) {
        let users = UsersDir::read_only(&fx.users_dir()).unwrap();
        let none: Option<&Counted<FakeArango>> = None;
        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        list(none, &users, &fx.clients_file(), "hades", today)
            .await
            .unwrap()
    }

    fn differs(data: &Value, row: usize) -> Vec<String> {
        serde_json::from_value(data["users"][row]["differs"].clone()).unwrap()
    }

    #[tokio::test]
    async fn list_is_clean_after_add_and_names_each_difference() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let (data, ok) = fx.list().await.unwrap();
        assert!(ok, "{data}");
        assert_eq!(
            data,
            json!({
                "users": [{
                    "name": "laptop",
                    "tier": "read",
                    "arango_user": "laptop",
                    "database": "laptop_kb",
                    "cert_sha256": null,
                    "cert_not_after": null,
                    "cert_days_left": null,
                    "agents": [],
                    "differs": [],
                }],
                "agents": [],
                "other_clients": [],
                "unfinished_setups": [],
                "ownerless_databases": [],
                "problems": [],
                "arango_checked": true,
            })
        );
        // A stray grant, a lost shared grant, a changed password, and the owner
        // of the mark.
        let arango = &*fx.arango;
        arango
            .set_grant("laptop", "_system", Grant::Ro)
            .await
            .unwrap();
        arango.clear_grant("hades", "laptop_kb").await.unwrap();
        let elsewhere = Password::new("changed-elsewhere");
        arango.set_password("laptop", &elsewhere).await.unwrap();
        forge(&fx, Some("desk")).await;
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        let path = fx.users_dir().join("laptop.password");
        assert_eq!(
            differs(&data, 0),
            [
                "'laptop' holds ro on _system, expected none".to_string(),
                "'hades' holds unset on 'laptop_kb', expected an explicit none".to_string(),
                format!("login refused with the password in {}", path.display()),
                "the mark of 'laptop_kb' names 'desk' as owner".to_string(),
            ]
        );
    }

    /// The certificate of an entry and the days until its stated end (g9).
    #[tokio::test]
    async fn list_shows_the_days_left() {
        let fx = Fx::new();
        let issued = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let request = fx.identity_request("laptop", "laptop_kb", issued);
        add(&fx.admin(), &request).await.unwrap();
        fx.add("reader", "reader_kb").await.unwrap();
        let doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        let cert = doc.entry("laptop").unwrap().cert_sha256.clone().unwrap();

        // The last day is a good one: the daemon counts the same way.
        for (after, left) in [(0, 825), (795, 30), (825, 0)] {
            let today = issued + TimeDelta::days(after);
            let (data, ok) = fx.list_on(today).await.unwrap();
            assert!(ok, "{data}");
            let laptop = &data["users"][0];
            assert_eq!(laptop["cert_sha256"], *cert);
            assert_eq!(laptop["cert_not_after"], "2029-03-28");
            assert_eq!(laptop["cert_days_left"], left);
            for key in ["cert_sha256", "cert_not_after", "cert_days_left"] {
                assert_eq!(data["users"][1][key], Value::Null, "{key}");
            }
        }
        let (data, ok) = fx.list_on(issued + TimeDelta::days(826)).await.unwrap();
        assert!(!ok);
        assert_eq!(data["users"][0]["cert_days_left"], -1);
        let line = "certificate past its stated end date 2029-03-28";
        assert_eq!(differs(&data, 0), [line]);
        assert!(differs(&data, 1).is_empty());
        assert_eq!(list_notices(&data), [format!("User 'laptop': {line}")]);
    }

    /// An entry may state no end date, and the files alone show a past one, also
    /// for a user with another fault.
    #[tokio::test]
    async fn a_certificate_without_a_date_has_no_days_left() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        let list_with = async |not_after: Option<&str>| {
            let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
            let mut entry = doc.remove("laptop").unwrap();
            entry.cert_sha256 = Some("d".repeat(64));
            entry.cert_not_after = not_after.map(str::to_string);
            doc.add(entry).unwrap();
            doc.save(fx.admin().users.gid()).unwrap();
            files_only(&fx).await
        };
        let (data, ok) = list_with(None).await;
        assert!(ok, "{data}");
        assert_eq!(data["users"][0]["cert_sha256"], "d".repeat(64));
        assert_eq!(data["users"][0]["cert_not_after"], Value::Null);
        assert_eq!(data["users"][0]["cert_days_left"], Value::Null);

        std::fs::remove_file(fx.users_dir().join("laptop.password")).unwrap();
        let (data, ok) = list_with(Some("2026-12-23")).await;
        assert!(!ok);
        let lines = differs(&data, 0);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[1], "certificate past its stated end date 2026-12-23");
    }

    /// Give the mark of `laptop_kb` another owner.
    async fn forge(fx: &Fx, owner: Option<&str>) {
        let forged = Mark {
            owner: owner.map(str::to_string),
            ..fx.arango.mark("laptop_kb").unwrap()
        };
        (*fx.arango).write_mark("laptop_kb", &forged).await.unwrap();
    }

    /// The account's name need not be the user's, and the mark holds the user's.
    #[tokio::test]
    async fn an_account_with_another_name_is_the_one_that_is_checked() {
        let fx = Fx::with(FakeArango::new().with_account("account-1"));
        fx.write_entry("laptop", Some("account-1"), None);
        let system = (*fx.arango).set_grant("account-1", "_system", Grant::None);
        system.await.unwrap();
        fx.rotate("laptop", true, None).await.1.unwrap();
        let (data, ok) = fx.list().await.unwrap();
        // No login is tried for a user without a database (Ruling 4).
        assert!(ok, "{data}");
        assert_eq!(data["users"][0]["arango_user"], "account-1");
        assert_eq!(data["users"][0]["database"], Value::Null);

        fx.add("reader", "reader_kb").await.unwrap();
        fx.transfer("reader_kb", "laptop").await.unwrap();
        let owner = fx.arango.mark("reader_kb").unwrap().owner;
        assert_eq!(owner.as_deref(), Some("laptop"));
        fx.arango.clear();
        let (data, ok) = fx.list().await.unwrap();
        assert!(ok, "{data}");
        let calls = fx.arango.calls();
        assert!(calls.contains(&"login_works account-1 reader_kb".into()));
    }

    #[tokio::test]
    async fn list_files_only_asks_arangodb_nothing() {
        let fx = Fx::new();
        fx.add("laptop", "laptop_kb").await.unwrap();
        // A difference that only ArangoDB shows.
        fx.arango.break_mark("laptop_kb");
        let (data, ok) = files_only(&fx).await;
        assert!(ok, "{data}");
        assert_eq!(data["arango_checked"], false);
        assert_eq!(data["users"].as_array().unwrap().len(), 1);

        let path = fx.users_dir().join("laptop.password");
        std::fs::set_permissions(&path, Permissions::from_mode(0o644)).unwrap();
        let (data, ok) = files_only(&fx).await;
        assert!(!ok);
        let lines = differs(&data, 0);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("user 'laptop': password file"));
        assert!(lines[0].contains("readable by others"), "{lines:?}");
    }

    #[tokio::test]
    async fn list_shows_other_clients_unfinished_setups_and_ownerless_databases() {
        let fx = two_users().await;
        fx.write_entry("viewer", None, Some("shared_kb"));
        fx.arango.lose_ack("create_database");
        fx.add("desk", "desk_kb").await.unwrap_err();
        fx.remove("reader").await.unwrap();
        // The files know all of it, so both ways show it.
        for (data, ok) in [fx.list().await.unwrap(), files_only(&fx).await] {
            assert!(ok, "{data}");
            assert_eq!(data["users"].as_array().unwrap().len(), 1);
            assert_eq!(
                data["other_clients"],
                json!([{ "name": "viewer", "tier": "read", "database": "shared_kb" }])
            );
            assert_eq!(
                data["unfinished_setups"],
                json!([{ "name": "desk", "database": "desk_kb", "next": "database" }])
            );
            let ownerless = data["ownerless_databases"].as_array().unwrap();
            assert_eq!(ownerless.len(), 1, "{data}");
            assert_eq!(ownerless[0]["database"], "reader_kb");
            assert_eq!(ownerless[0]["removed_user"], "reader");
            assert!(ownerless[0]["removed_at"].is_string());
        }
    }

    /// The database was dropped by hand and made again for a new user, and the
    /// record of the removal is still there.
    #[tokio::test]
    async fn a_left_record_of_a_database_that_a_user_holds_is_not_shown() {
        let fx = two_users().await;
        fx.remove("reader").await.unwrap();
        fx.write_entry("desk", Some("desk"), Some("reader_kb"));
        let (data, _) = files_only(&fx).await;
        assert_eq!(data["ownerless_databases"], json!([]));
    }

    /// Ruling 12.
    #[tokio::test]
    async fn list_opens_only_the_databases_of_the_users() {
        let fx = Fx::with(FakeArango::new().with_database("foreign_kb"));
        fx.add("laptop", "laptop_kb").await.unwrap();
        fx.add("reader", "reader_kb").await.unwrap();
        fx.add("desk", "desk_kb").await.unwrap();
        // One with a record and a mark without an owner, and one whose record
        // is gone.
        fx.remove("reader").await.unwrap();
        fx.remove("desk").await.unwrap();
        fx.admin().users.remove_left_database("desk_kb").unwrap();
        // One that a client without an account names.
        fx.write_entry("viewer", None, Some("foreign_kb"));
        fx.arango.clear();
        let (data, ok) = fx.list().await.unwrap();
        assert!(ok, "{data}");
        assert_eq!(
            fx.arango.calls(),
            [
                "account_exists laptop",
                "explicit_grants laptop",
                "explicit_grants hades",
                "login_works laptop laptop_kb",
                "read_mark laptop_kb",
            ]
        );
    }

    #[tokio::test]
    async fn a_name_that_is_no_user_database_is_not_opened() {
        let fx = Fx::with(
            FakeArango::new()
                .with_account("laptop")
                .with_database("1db"),
        );
        fx.write_entry("laptop", Some("laptop"), Some("1db"));
        let users = UsersDir::open(&fx.users_dir()).unwrap();
        users
            .write_password("laptop", &Password::new("fake-pw"))
            .unwrap();
        drop(users);
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        assert!(data.to_string().contains("so it was not opened"), "{data}");
        let calls = fx.arango.calls();
        assert!(!calls.iter().any(|c| c.ends_with(" 1db")), "{calls:?}");
    }

    /// Ruling 20. The user of a database can write anything into its mark.
    #[tokio::test]
    async fn a_forged_mark_is_one_line_and_hides_no_row() {
        for (owner, want) in [
            (
                Some("root"),
                "the mark of 'laptop_kb' names 'root' as owner",
            ),
            (
                Some("Forged Text"),
                "the mark of 'laptop_kb' names an owner that is not a valid user name",
            ),
            (None, "the mark of 'laptop_kb' names no owner"),
        ] {
            let fx = two_users().await;
            forge(&fx, owner).await;
            assert_one_line(&fx, want).await;
        }
        // Another format, which the message of the cause quotes.
        let fx = two_users().await;
        fx.arango.break_mark("laptop_kb");
        let cause = (*fx.arango).read_mark("laptop_kb").await.unwrap_err();
        assert!(format!("{cause:#}").contains("forged"));
        assert_one_line(&fx, "the mark of 'laptop_kb' cannot be read").await;
    }

    async fn assert_one_line(fx: &Fx, want: &str) {
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        assert_eq!(differs(&data, 0), [want]);
        assert_eq!(data["users"][1]["name"], "reader");
        assert!(differs(&data, 1).is_empty(), "{data}");
        assert!(!data.to_string().to_lowercase().contains("forged"));
        assert!(fx.arango.writes().is_empty());
    }

    #[tokio::test]
    async fn a_database_without_a_mark_is_named() {
        let fx = Fx::with(FakeArango::new().with_database("plain_kb"));
        fx.add_without_database("laptop").await.unwrap();
        for (account, grant) in [("laptop", Grant::Rw), ("hades", Grant::None)] {
            let set = (*fx.arango).set_grant(account, "plain_kb", grant);
            set.await.unwrap();
        }
        let mut doc = ClientsDoc::load(&fx.clients_file()).unwrap();
        doc.set_default_db("laptop", Some("plain_kb")).unwrap();
        doc.save(fx.admin().users.gid()).unwrap();
        let (data, _) = fx.list().await.unwrap();
        assert_eq!(
            differs(&data, 0),
            ["database 'plain_kb' carries no user mark, or it is gone"]
        );
    }

    /// Of a setup and of a removed user. What the file holds is not repeated.
    #[tokio::test]
    async fn an_unusable_record_is_named_and_hides_nothing() {
        let fx = two_users().await;
        fx.arango.lose_ack("create_database");
        fx.add("desk", "desk_kb").await.unwrap_err();
        fx.remove("reader").await.unwrap();
        let setup = std::fs::read_to_string(fx.users_dir().join("desk.setup.json")).unwrap();
        let left = std::fs::read_to_string(fx.users_dir().join("reader_kb.left.json")).unwrap();
        // Before the good ones in the order of the names, so a stop at the
        // first bad one is seen.
        let bad = [
            // A value that the parser would quote.
            (
                "bad-1.setup.json",
                setup.replace("\"tier\": \"read\"", "\"tier\": \"held-t3xt\""),
                0o600,
            ),
            ("bad-2.setup.json", "held-t3xt".into(), 0o600),
            // One that another user could have written.
            ("bad-3.setup.json", setup.clone(), 0o620),
            ("Bad.setup.json", setup.clone(), 0o600),
            ("bad_1.left.json", left.clone(), 0o600),
            (
                "bad_2.left.json",
                left.replace("\"removed_at\"", "\"held-t3xt\""),
                0o600,
            ),
        ];
        for (file, content, mode) in &bad {
            let path = fx.users_dir().join(file);
            std::fs::write(&path, content).unwrap();
            std::fs::set_permissions(&path, Permissions::from_mode(*mode)).unwrap();
        }
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        let problems: Vec<String> = serde_json::from_value(data["problems"].clone()).unwrap();
        assert_eq!(problems.len(), bad.len(), "{problems:?}");
        for (file, ..) in &bad {
            let named = problems.iter().filter(|p| p.contains(&format!("/{file}")));
            assert_eq!(named.count(), 1, "{file}: {problems:?}");
        }
        assert!(!data.to_string().contains("held-t3xt"), "{data}");
        assert_eq!(data["unfinished_setups"][0]["name"], "desk");
        assert_eq!(data["ownerless_databases"][0]["database"], "reader_kb");
        assert!(differs(&data, 0).is_empty());
    }

    /// The first `user add` of an install stopped, so no clients file is there.
    /// A mistyped path looks the same, and must not look like an install that
    /// is in order.
    #[tokio::test]
    async fn a_missing_clients_file_is_a_problem_and_not_an_error() {
        let fx = Fx::new();
        fx.arango.lose_ack("create_database");
        fx.add("laptop", "laptop_kb").await.unwrap_err();
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        let problem = data["problems"][0].as_str().unwrap();
        assert!(problem.contains("mcp-clients.yaml does not exist"));
        assert_eq!(data["unfinished_setups"][0]["name"], "laptop");
    }

    #[tokio::test]
    async fn an_error_for_one_user_is_a_line_and_the_others_are_shown() {
        for call in [
            "account_exists laptop",
            "explicit_grants laptop",
            "login_works laptop laptop_kb",
            "read_mark laptop_kb",
        ] {
            let fx = two_users().await;
            fx.arango.refuse(call);
            let (data, ok) = fx.list().await.unwrap();
            assert!(!ok, "{call}");
            let lines = differs(&data, 0);
            assert_eq!(lines.len(), 1, "{call}: {lines:?}");
            let want = if call.starts_with("read_mark") {
                "the mark of 'laptop_kb' cannot be read"
            } else {
                call
            };
            assert!(lines[0].contains(want), "{lines:?}");
            assert!(differs(&data, 1).is_empty(), "{call}: {data}");
        }
    }

    /// The daemon's loader does not know the shared account by this name.
    #[tokio::test]
    async fn a_user_with_the_shared_account_is_named_and_not_checked() {
        let mut fx = two_users().await;
        fx.service = "laptop".into();
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        let lines = differs(&data, 0);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].contains("is a shared account"), "{lines:?}");
    }

    #[tokio::test]
    async fn list_changes_nothing() {
        let fx = two_users().await;
        fx.remove("reader").await.unwrap();
        fx.arango.clear();
        // What a killed command left, which only a command with the lock clears.
        let leftover = fx.users_dir().join(".laptop.password.0123456789abcdef.new");
        std::fs::write(&leftover, "fake-pw").unwrap();
        std::fs::remove_file(fx.users_dir().join(".lock")).unwrap();
        let snapshot = || {
            let clients = fx.clients_file();
            let mut files: Vec<_> = [&fx.users_dir(), clients.parent().unwrap()]
                .into_iter()
                .flat_map(|folder| std::fs::read_dir(folder).unwrap())
                .map(|file| {
                    let path = file.unwrap().path();
                    let meta = std::fs::metadata(&path).unwrap();
                    (
                        path.clone(),
                        std::fs::read(&path).unwrap(),
                        meta.permissions().mode(),
                        meta.modified().unwrap(),
                    )
                })
                .collect();
            files.sort();
            files
        };
        let before = snapshot();
        fx.list().await.unwrap();
        files_only(&fx).await;
        assert!(snapshot() == before, "a file changed");
        assert!(!fx.arango.calls().is_empty());
        assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());
        // Another command that holds the lock does not stop it.
        let _held = fx.admin();
        fx.list().await.unwrap();
    }

    #[tokio::test]
    async fn list_never_shows_a_secret() {
        let fx = two_users().await;
        let password = fx.password("laptop");
        let token = fx.token("laptop");
        let path = fx.users_dir().join("laptop.password");
        let elsewhere = Password::new("changed-elsewhere");
        let check = async |state: &str, clean: bool| {
            let (data, ok) = fx.list().await.unwrap();
            assert_eq!(ok, clean, "{state}");
            let notices = list_notices(&data);
            assert_eq!(notices.is_empty(), clean, "{state}");
            // Both are searched: the JSON escapes some characters.
            let text = format!("{data}\n{}", notices.join("\n"));
            for secret in [password.expose(), token.trim_end(), elsewhere.expose()] {
                assert!(!text.contains(secret), "a secret is shown: {state}");
            }
        };
        check("clean", true).await;
        let set = (*fx.arango).set_password("laptop", &elsewhere);
        set.await.unwrap();
        check("login refused", false).await;
        fx.arango.refuse("login_works laptop laptop_kb");
        check("login failed", false).await;
        std::fs::set_permissions(&path, Permissions::from_mode(0o644)).unwrap();
        check("password file open to others", false).await;
        // Not text: the password with a byte that is not UTF-8.
        let mut bytes = password.expose().as_bytes().to_vec();
        bytes.push(0xff);
        std::fs::write(&path, bytes).unwrap();
        std::fs::set_permissions(&path, Permissions::from_mode(0o640)).unwrap();
        check("password file not readable", false).await;
    }

    #[tokio::test]
    async fn the_notices_hold_every_line_in_full() {
        let fx = two_users().await;
        let (data, _) = fx.list().await.unwrap();
        assert_eq!(list_notices(&data), [""; 0]);

        fx.write_entry("viewer", None, Some("shared_kb"));
        fx.arango.lose_ack("create_database");
        fx.add("desk", "desk_kb").await.unwrap_err();
        fx.remove("reader").await.unwrap();
        std::fs::write(fx.users_dir().join("bad.setup.json"), "{").unwrap();
        std::fs::remove_file(fx.users_dir().join("laptop.password")).unwrap();
        fx.arango.break_mark("laptop_kb");
        let (data, ok) = fx.list().await.unwrap();
        assert!(!ok);
        let differs = differs(&data, 0);
        assert_eq!(differs.len(), 2, "{data}");
        let problem = data["problems"][0].as_str().unwrap();
        let removed_at = data["ownerless_databases"][0]["removed_at"].as_str();
        assert_eq!(
            list_notices(&data),
            [
                format!("User 'laptop': {}", differs[0]),
                format!("User 'laptop': {}", differs[1]),
                format!("Problem: {problem}"),
                "The setup of user 'desk' with database 'desk_kb' is unfinished, at step \
                 'database'. A `hades user add` or `hades user transfer --new` that is running now \
                 shows the same way. If no command is working on it, finish it with the command \
                 that began it, or clear it with `hades user remove desk --force`."
                    .to_owned(),
                format!(
                    "Database 'reader_kb' has no owner. Its user 'reader' was removed at {}.",
                    removed_at.unwrap()
                ),
            ]
        );
        assert!(list_notices(&json!({ "error": "fake" })).is_empty());
    }

    /// Without it the table is the first array by name, `other_clients`.
    #[tokio::test]
    async fn the_table_shows_the_users() {
        let fx = two_users().await;
        fx.write_entry("viewer", None, Some("shared_kb"));
        let (data, _) = fx.list().await.unwrap();
        let (key, rows) = find_primary_array(data.as_object().unwrap()).unwrap();
        assert_eq!(key, "users");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["name"], "laptop");
    }

    // ── the real server ────────────────────────────────────────────

    #[tokio::test]
    async fn server_list_matches_arangodb_and_a_rotated_password_locks_the_old_one_out() {
        with_auth_server("userlist", |server| async move {
            let fx = ServerFx::new(&server).await;
            let [a, b] = ["a", "b"].map(|n| server.name(n));
            let [akb, bkb] = ["akb", "bkb"].map(|n| server.name(n));
            fx.add(&a, &akb).await.unwrap();
            fx.add(&b, &bkb).await.unwrap();
            fx.arango.clear();
            let (data, ok) = fx.list().await.unwrap();
            assert!(ok, "{data}");
            assert_eq!(data["users"].as_array().unwrap().len(), 2);
            assert!(fx.arango.writes().is_empty(), "{:?}", fx.arango.writes());

            // Changed past the command, as an operator with a shell would.
            let path = format!("user/{b}/database/{akb}");
            let body = json!({ "grant": "ro" });
            server.root().put(&path, &body).await.unwrap();
            let (data, ok) = fx.list().await.unwrap();
            assert!(!ok);
            assert!(differs(&data, 0).is_empty(), "{data}");
            let stray = format!("'{b}' holds ro on '{akb}', expected no grant");
            assert_eq!(differs(&data, 1), [stray]);

            let old = fx.password(&a);
            fx.rotate(&a, true, None).await.1.unwrap();
            assert!(fx.password(&a) != old);
            assert!(fx.logs_in(&a, &akb).await, "the new password is refused");
            let started = std::time::Instant::now();
            while fx.arango.login_works(&a, &old, &akb).await.unwrap() {
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(10),
                    "the old password still works"
                );
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            // The grants came through it.
            fx.assert_walled(&a, &akb).await;
            let (data, _) = fx.list().await.unwrap();
            assert!(differs(&data, 0).is_empty(), "{data}");
        })
        .await;
    }
}

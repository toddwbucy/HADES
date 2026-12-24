# Design: each install is a user that owns one private database (g7)

Each front end install becomes a user on the backend. A user has an ArangoDB account, one database and one MCP client entry. Every MCP call runs as the caller's own account, so ArangoDB itself refuses anything outside that user's database. One admin command on the backend host sets a user up, and one moves a database to a new owner.

## Why

Today every MCP client reaches ArangoDB as the one `hades` account. The wall between clients is a check inside HADES (`PoolCache::entry_for`, `mcp_server.rs:315`). After s30 a client can still read `HADES_DATABASE`, every `--mcp-dbs` name and every name under a provisioning prefix. One bug in that check opens another person's database, and ArangoDB would allow it.

The owner wants HADES to behave like any other service in a managed environment. An install is a user. A user owns a database. The database server's own access control is the wall. Moving to another machine is a change of owner, not a copy.

## Decisions the owner made

- **No shared database.** "there shouldnt be a shared database IMO" (2026-12-23, in chat).
- **One install, one user, one database.** One front end install in one environment is its own database on the backend. What the environment is, and how people log in to it, is not HADES's concern (2026-12-23).
- **Moving machines is a change of owner.** "changing ownership of a database to a new user", so the access control structure keeps working for us (2026-12-23).
- **A client with no database goes through new user setup** on the ArangoDB side (2026-12-24).
- **A real ArangoDB account per install,** made by one admin command on the backend host (2026-12-24, "yes").
- **The laptop client gets a brand-new database.** `Conveyance_KG` is set aside and is not touched or migrated (2026-12-24).
- **No sync and no kept versions** (hub choice c-my17ksnu). **Workspace data is designed with g8** (c-my17ksnv). **Three goals:** g7 is ownership, g13 is the home folder map, g14 is fast search and backups (c-my17kspi, approved as q-my1qtq6o).
- **Build approach A below:** one daemon, one account per client (hub choice c-my1qvcgo, 2026-12-24).

## Approaches

- **A. One daemon, one account per client.** The MCP endpoint stays one service on one port. Each client entry names its account and its database. Each password sits in its own file on the backend host. Every call connects as the caller's account. It is the smallest change: one place builds database connections today, and the proxies need no change. Its cost: the one daemon can read every user's password, so the wall stops a HADES bug or a wrong database name, but not a daemon that has been broken into. **Picked.**
- **B. One daemon per user.** Each user gets a daemon unit, a port, a token and a password file. A daemon that has been broken into reaches one database. It costs a port, a firewall rule and a unit per user, which is heavy for one user. Not picked.
- **C. The password lives on the front end.** The backend stores no user passwords, and the front end sends its own with every call. It puts two secrets on every client and a database password on the wire for each call. Not picked.

## Goals

- One command on the backend host sets up a user: ArangoDB account, empty database, grants, password file, client entry and token.
- Every MCP call from a client with an account runs as that account.
- Such a client reads and writes its own database and no other. It never falls back to `HADES_DATABASE`.
- The shared `hades` account cannot read a user's database.
- One command moves a database to a new owner. One command resets a user's secrets.
- The laptop client is the first real user, with a new empty database.

## Non-goals

- The home folder map, and any ingest into the new database (g13).
- Vector-index search and backups (g14).
- The front end on MCP, and client certificates (g9).
- More than one database per user, or a user choosing their own default (g8, s22).
- Touching or migrating `Conveyance_KG`.
- Logins, single sign-on or directory services. Those belong to the user's environment.
- Dropping a database. HADES has no drop command by design (#118).
- Reloading the clients file without a restart.
- Per-user ingest folders. See "Calls of mine", number 8.
- Removing the shared-account mode. See "Calls of mine".

## Anti-goals

- A wall that only HADES enforces.
- A password or token in a command line, a log line, an error, a response, the clients file or the repository.
- Any way for a network client to create an account or change a grant.
- A setup that stops halfway and leaves an account with more access than its own database.
- A setup that adopts a database or an account it did not create.

## Constraints

- Both proxies refuse every method on `/_api/user`, and the read-write proxy refuses a `users` field on database creation (`docs/specs/proxy-only-arango.md` 1.4 and 1.7). So accounts and grants are made on ArangoDB's own socket, as the ArangoDB root user, by an operator on the backend host. That stays true. The proxies do not change.
- The proxies pass the caller's `Authorization` header through. Only hop-by-hop headers are removed. A per-user login works through them as they are. The plan confirms this against the deployed proxy version with a test.
- ArangoDB 3.12: a new account starts with no access to any database. Access comes only from an explicit grant.
- ArangoDB 3.12: `rw` on `_system` reaches every database that has no explicit grant for that account (CLAUDE.md, critical rule 1). The `hades` account has that grant. So each user database gets an explicit `hades` grant of `none`.
- The clients file refuses unknown fields and is read once at startup (`mcp_clients.rs`).
- A password never sits in YAML. Today it comes from `ARANGO_PASSWORD` only.
- A database needs a schema file applied, not only the empty seed (CLAUDE.md, critical rule 4).
- Tests write only to databases made for the test.

## Design

### 1. The user record

A user is one entry in the clients file with two fields that travel together:

```yaml
clients:
  - name: laptop
    tier: provision
    token_sha256: <64 lowercase hex>
    arango_user: laptop
    default_db: laptop_kb
```

- `arango_user` is new and optional. An entry that has it must also have `default_db`, or the user holds no database yet (see section 3).
- No two entries share an `arango_user`. An entry with an account shares its `default_db` with no other entry. Entries without an account may still share one, as they can today.
- `root` and `hades` are refused as `arango_user`.
- The password is not in this file. It sits in `<users dir>/<arango_user>.password`, owned by root, group `hades`, mode 0640, in a folder of mode 0750. The daemon is told the folder by `--mcp-users-dir` or `HADES_MCP_USERS_DIR`.

### 2. Startup

The endpoint reads each account's password file when it reads the clients file. Each of these stops startup before the listener opens, with a message that names the client and the path and never the content:

- an entry names an account and no users folder is set
- the password file is missing, empty, or readable by others
- `--mcp-require-accounts` is set and an entry has no `arango_user`

Reading the accounts adds no ArangoDB request at startup. The route health check a proxy-only daemon runs today (`daemon.rs:218`) is unchanged. A wrong password shows at the user's first call, and in `hades user list`.

### 3. A call from a client with an account

The change sits in three places.

**Which login a call uses** (`PoolCache::entry_for`, `mcp_server.rs`). Today it copies one base config and swaps the database name. For a client with an account it also swaps the username and password, and it keys the pool by account and database.

- The call runs against the client's own database. A call that names another database is refused by HADES before any connection is made, and the refusal lists only the client's own database.
- `HADES_DATABASE`, `--mcp-dbs` and the provisioning prefixes add nothing to what this client can read.
- A user with no database is refused on every database call, with a message that says it holds none.
- If HADES's check were wrong, ArangoDB would still refuse the request. A test proves that with the check bypassed (see Checks).

**Where a provisioning write may land** (`service.rs:421`, `permits_database`). Today `db_schema_init`, `ingest_start`, `kg_create`, `kg_add_node`, `kg_add_edge` and `reading_propose` may write only into a database whose name starts with a provisioning prefix. That gate exists because one `db_schema_init` wiped a production schema (#193). For a client with an account the rule becomes exact: those six commands may write only into the client's own database, by its full name. The prefixes are not consulted for it. For a client without an account the gate is unchanged.

- `db_create_database` is refused for a client with an account, by name. Its account has no access to `_system`, so ArangoDB would refuse it too.
- Replacing a populated schema stays refused over every transport, as today (#193).
- `ingest_status` and every read follow the first rule above.

**What a tier needs at startup** (`policy_for`, `mcp_clients.rs:216`). Unchanged in g7. A `provision` client still needs an endpoint with provisioning on, which takes both `--mcp-db-prefix` and `--mcp-ingest-root`. VM 180 has both today. The prefix flag goes away with the shared-account mode, in the later step named under "Calls of mine".

The ingest roots stay endpoint-wide in g7. A `provision` user may ingest any folder under them into its own database. See "Calls of mine", number 8.

An ingest started over MCP runs as a child process. It gets the caller's whole config, password included, through the sealed memory file that exists today (`config/snapshot.rs`). So the child connects as the user with no new code path. A test pins that.

Refusal text states what is held and names no next action for an agent, as the catalog rule requires (s27).

### 4. The admin command

A new CLI group, `hades user`, with `add`, `list`, `transfer`, `rotate` and `remove`. It is CLI only. It is not a daemon command, so neither the Unix socket nor the MCP endpoint can reach it.

- It connects to ArangoDB's own socket as the ArangoDB root user. It refuses a proxy socket by name, since a proxy would refuse the work anyway.
- It takes the root password from `ARANGO_ROOT_PASSWORD` or from a file named on the command line. A password on the command line is refused.
- It edits the clients file and the users folder, so it runs as root on the backend host.

**`hades user add <name> --db <database>`** does this, in this order:

1. Checks the names. Refuses a name already in the clients file, an account that exists, and a database that exists.
2. Creates the account with a generated password and no grants.
3. Writes the password file.
4. Creates the database, then seeds its schema and applies a schema file. The default is `config/schemas/codebase.yaml`. Writes a mark inside the database that says HADES made it as a user database, and for which user.
5. Grants `hades` `none` on the new database. Then grants the account `rw` on it, and `none` on `_system`.
6. Adds the client entry with the hash of a new token. Writes the token to a file the operator names, mode 0600. The token goes nowhere else.
7. Says that the daemon must be restarted to load the new client.

A second run of the same command finishes a setup that stopped halfway. It continues only what its own earlier run made. It never adopts a database or an account from anywhere else.

The database is made the plain way, as MCP-made databases are today. `hades db setup` is not used. A database with a stored embedding profile returns no figures and no hybrid ranking (`dispatch.rs:6089`), and g6 and s20 are both wanted in a user's database.

The mark is the durable record of which databases are user databases. It outlives the account and the client entry. `transfer` and `list` read it. A database without the mark is never treated as a user database.

**`hades user transfer`** moves a user database to another user. The database is one that carries the mark: it has an owner, or its owner was removed. The new owner is an existing user with no database, or a new user made in the same run. The old owner's grant becomes `none` first. Then the new owner's becomes `rw`. Then the mark and the clients file change. The old user keeps its account and entry but holds no database.

**`hades user rotate <name>`** makes a new token, a new ArangoDB password, or both. The old ones stop working at the next daemon restart for the token, and at once for the password. This is the reset for a lost token or a reinstall on the same machine.

**`hades user remove <name>`** deletes the account, the password file and the client entry. The database stays, with no owner. Only the ArangoDB root user can reach it, until `transfer` gives it to a user.

**`hades user list`** shows each user, its account and its database. It reads the real grants from ArangoDB and marks any that differ from the clients file. It also lists marked databases that have no owner.

### 5. The shared `hades` account

It stays, for work on the backend host: the Unix socket daemon, the viewer unit and `Conveyance_KG`. It gains one `none` grant per user database and loses nothing else in g7. Its grant on `_system` stays as it is.

The viewer on the backend host keeps showing `Conveyance_KG`. It cannot open a user's database after g7. Giving the viewer a user's login is carried to g13 (s31), where the new database first has something to show.

### 6. Printing the config

`DatabaseConfig` derives `Debug` and its password is a plain string (`config/types.rs:256`). With many passwords in memory, one stray debug print would leak one. The password field gets a type that prints as hidden, and a test holds a known password and checks that no log line, error or response carries it.

### 7. Documents

- `deploy/systemd/README.md`: the user setup runbook and the users folder.
- `docs/mcp-deployment.md`: the new field, the per-user rules and refusals.
- `docs/installation.md`: a pointer from the ArangoDB user step.
- `CHANGELOG.md`.
- CLAUDE.md says 14 command groups and describes one `hades` account. The owner edits that file. The pull request names the lines that go stale.

## Checks

- **Unit tests,** no server: the clients file rules in section 1, each startup refusal in section 2, the per-call rules in section 3, and the hidden password in section 6.
- **Isolated ArangoDB tests,** on a server the test starts with authentication on and its own root password. `scripts/test_isolated_database.py` runs with authentication off, so grants cannot fail there. `scripts/verify_database_acl.py` already starts a server the right way and is the model:
  - `user add` twice gives two accounts and two databases with the grants in section 4.
  - With HADES's own check bypassed, account A asking for database B is refused by ArangoDB. So is `hades` asking for either.
  - A stopped `user add` is finished by a second run, and a database made by something else is refused.
  - After `transfer`, the new owner reads the database and ArangoDB refuses the old one. A database whose owner was removed can be transferred, and a database without the mark cannot.
  - An ingest started as user A through the real authorization path writes into A's database. The same call aimed at another database is refused.
- **On VM 180,** with users and databases made for the check and dropped after it:
  - Two check users each read their own database over MCP when they name none.
  - Each is refused the other's database, and `Conveyance_KG`.
  - `rotate` makes the old token fail and the new one work.
  - `list` matches what ArangoDB reports.
  - Both proxies are in the path for every call.
- **The real user,** last: `hades user add` for the laptop client. The laptop's MCP client reads its own empty database and is refused `Conveyance_KG`. The endpoint runs with `--mcp-require-accounts`.

## Left to the builder

- Module layout, flag names beyond those written here, and the JSON envelope fields of each `hades user` command.
- How a halfway setup is recorded so a second run can finish it.
- Where the mark sits inside the database. It must not disturb the schema loader, which reads `hades_schema`.
- How the test server with authentication on is started: a mode of the isolated runner, or a runner of its own.
- How the clients file is edited safely (lock, temporary file and rename).
- The source of random bytes and the length of generated secrets, at least 32 bytes each.
- The exact refusal texts, within the catalog rule.
- Whether `hades user list` needs the root password for its ArangoDB half or can show the file half without it.
- The default tier `hades user add` writes. I would default to `read` and let the operator ask for `provision`.

## Calls of mine

The owner has not ruled on these. Each can be changed before the plan is written.

1. **The shared-account mode stays in the code for now.** An entry without `arango_user` behaves as it does today. VM 180 runs with `--mcp-require-accounts`, so no such entry can load there. Removing the mode, `--mcp-dbs`, the prefixes and `db_create_database` is a larger change. I would propose it as its own step once g7's check has passed.
2. **The laptop client switches at the end of g7.** From then on it reads an empty database until g13 fills it. `Conveyance_KG` is reachable on the backend host only.
3. **The scored search runs need a new home.** They create scratch databases over MCP today. On an endpoint that requires accounts they cannot. A later scored run uses a check user whose database an operator makes.
4. **The `hades` account keeps `rw` on `_system`.** Taking it away would end database creation through the proxy. That is safe to decide later, since the proxies already refuse drops and grant changes.
5. **The token is written to a file, never shown.** Today the operator makes the token by hand.
6. **One client entry per account.** If the front end and Claude Code on one machine need separate tokens for one user, that is decided in g9.
7. **The database name is the operator's choice** at `hades user add`. I would use `laptop_kb` for the first user.
8. **Ingest folders stay shared in g7.** The folders an ingest may read are set for the whole endpoint, not per user. Two `provision` users could each ingest the same backend folder and read it. With one user there is nothing to leak. Per-user folders are decided in g13, with how file content reaches the backend. The VM 180 evidence will claim a database wall and nothing more.
9. **For a user, ownership replaces the prefix rule.** The six write commands in section 3 may land only in the user's own database. That narrows the gate added after #193 for these clients, and leaves it alone for the rest.

## Carried to later goals

- g13 (s31): the viewer reading a user's database, and how file content reaches the backend when the home folder is on another machine.
- g9 (s23): client certificates in place of bearer tokens, and the front end as an MCP client.
- g8 (s22): a user changing their own default database.

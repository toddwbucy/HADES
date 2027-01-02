# Backups and restore on the backend host

`hades-backup` copies every database on the backend host each night, writes a
plain export of each one, and restores one database under a new name. This page
is for the operator, who is root on that host.

In a hurry? To bring a database back, go to
[4. Restore one database](#4-restore-one-database).

**What is proven.** CI runs the script against a real ArangoDB with logins on
(`python3 scripts/test_isolated_database.py --docker --backup`). It has not been
run on the backend host, and no real systemd has loaded the units. The
[drill](#6-the-drill) is what shows both.

## 1. What is backed up, and what is not

Each run asks ArangoDB which databases exist and copies all of them. There is no
list to keep. Everything lands under one folder:

| Path under `/var/backups/hades` | What it is |
|---|---|
| `runs/<run id>/<database>/` | one backup: ArangoDB's own dump, and `manifest.json` with counts and SHA-256 sums |
| `runs/<run id>/run.json` | how that run ended |
| `export/<database>/` | the newest plain export of that database |
| `status.json` | the last run |
| `unfinished-restores/<database>` | the mark of a restore that did not end well ([4.3](#43-if-it-stopped)) |

A run id is the start of the run in UTC, such as `20261225T091500Z`. A folder
that ends in `.partial` is not a backup: its dump did not finish.

- **A backup** holds every document, edge, index and named graph, and the
  vectors. It is the way back into HADES.
- **The plain export** is one JSON Lines file for each collection, plus
  `graphs.json`, `manifest.json` and `README.txt`. It needs no database to read.
  It leaves vectors out, and its manifest names each field that was left out and
  how often. A vector is any list of 64 or more numbers of which at least one is
  not a whole number. There is no command that loads an export into HADES.

Every folder is mode 0700 and every file 0600, owned by root. A backup of a
private database is as private as the database.

**Not in a backup:**

- `_system`, and so every ArangoDB account and grant. They are made again by hand.
- Files on the host: everything in `/etc/hades` (the clients file, password
  files, certificates, settings) and the units with their drop-ins. Copy these
  yourself to a private place.
- The setup ledger and the model registration of a managed database. See
  [model-bound recovery](model-bound-recovery.md).
- Anything written after the last good run.

**Who can do what in ArangoDB.** The nightly job logs in as its own account,
`hades_backup`, on ArangoDB's own socket and not through the proxies. That
account has `ro` on every database, also on ones made later, and nothing else. So it
also reads the private database of a user that [`hades user`](../../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)
made, which the shared account `hades` cannot. No `hades user` command changes its
grants, as long as no entry of the clients file names it.
The contract in CI shows ArangoDB refusing a write from it. Its password is in
`/etc/hades/backup-password`, which only root can read, and is never on a
command line. A restore logs in as ArangoDB's root user, and only a person runs
it.

## 2. Install

Run this section as root on the backend host, from a checkout of the repository.
Do the steps in order, one block at a time.

### 2.1 Check the tools

The script needs ArangoDB's `arangodump` and `arangorestore`, and Python 3.9 or
newer. It was run on Python 3.12 (in CI) and 3.14, and not on 3.9.

```sh
arangodump --version
arangorestore --version
python3 --version
```

The first two numbers of both tool versions must be those of the server. Step 2.5
reads the server's version. Compare both tools yourself: each run checks
`arangodump`, but `arangorestore` is checked only when you restore. A wrong one
shows on the bad day.

Look at how systemd knows that ArangoDB has started:

```sh
systemctl show -p Type arangodb3.service
```

With `Type=simple` or `Type=exec`, systemd calls the server started before it can
answer. A backup that makes up for a missed night starts right after a boot, so it
could come too early. Each run therefore waits up to 60 seconds for the first
answer, and asks every 3 seconds. If your server needs longer than that after a
boot, that backup is refused and the alert speaks: start it by hand then. If the
unit has another name on your host, add that name to `After=` in
`hades-backup.service` and `hades-backup-check.service`.

### 2.2 Install the script

```sh
install -m 0755 deploy/systemd/hades-backup /usr/local/bin/hades-backup
```

### 2.3 Make the backup folder

The backups go on a second disk, mounted at `/var/backups/hades`. It covers the
loss of the database's disk only if it is other physical storage. The folder has
to exist, owned by root with mode 0700, before the first run.

Make the mount point:

```sh
install -d -m 0700 /var/backups/hades
```

Add the disk to `/etc/fstab` with that mount point. Put `nofail` and a device
timeout in its options. This is the form, with your disk and its file system:

```text
UUID=<uuid-of-the-disk>  /var/backups/hades  ext4  defaults,nofail,x-systemd.device-timeout=30s  0  2
```

Without `nofail`, a backup disk that is dead or gone stops the whole host from
booting: no ArangoDB, no check and no alert. With it the host comes up without the
disk, the backup is refused, and the check says so. The timeout is how long the
boot waits for the disk.

Then mount it, and set the owner and mode again, because they are now those of the
disk:

```sh
mount /var/backups/hades
chown root:root /var/backups/hades
chmod 0700 /var/backups/hades
```

Look at the result:

```sh
findmnt /var/backups/hades
stat -c '%U %a %n' / /var /var/backups /var/backups/hades
```

`findmnt` must print a line. Every folder must be owned by `root`. The last one
must be `700`, and none may be writable for group or others. No part of the path
may be a link. The script checks all of this at each start, and a refusal names
the folder that is wrong. If your path crosses a link, name the real path in the
settings.

*A folder on another machine?* An NFS share works too, and it also covers the loss
of the host. Export it to this host only, with `no_root_squash`, because the folder
has to stay owned by root. This is the form in `/etc/fstab`:

```text
<server>:<folder>  /var/backups/hades  nfs  vers=4.2,hard,nosuid,nodev,noexec,_netdev,nofail,x-systemd.mount-timeout=30s  0  0
```

With `hard`, a server that goes silent during a run makes the run wait, and not
fail. The check and [the dashboard file](#the-dashboard-file) are what show it.

*No second disk?* Set `HADES_BACKUP_REQUIRE_MOUNT=0` in step 2.4. A lost disk
then takes the backups with it, and only the free-space limit
(`HADES_BACKUP_MIN_FREE_GIB`) protects the disk of the database. The limit is
looked at once, when a run starts.

*Another folder?* See [Move the backup folder](#move-the-backup-folder).

### 2.4 Write the settings

This replaces an existing `/etc/hades/backup.conf`. Skip it if you have one.

```sh
install -m 0644 -o root -g root deploy/systemd/backup.conf.example /etc/hades/backup.conf
```

Edit the file if a default does not suit you. Each setting is explained in it.
It holds no secret. It must stay owned by root and writable by nobody else,
because `HADES_BACKUP_NOTIFY` in it is a command that runs as root. The script
reads the file itself and refuses it otherwise. No unit loads it.

`HADES_BACKUP_USER` must be a plain account name. An empty name, or one that holds
an `@` or a `:`, is refused by every command but `alert`. `init-account` also
refuses `root`, `hades`, `.`, `..`, and a name that holds a `/` or a control
character. `restore` also refuses `hades`.

### 2.5 Make the backup account

This needs the password of ArangoDB's root user, in a file that is owned by root
with mode 0600. You choose the file. The password may not hold a space or an `@`,
because ArangoDB's tools read `@` as a placeholder.

```sh
ROOT_PW=/path/to/your/root-only-file
```

Only if you have no such file: make it empty first, so that nobody else can read
it at any moment. This empties a file that exists. Then open it in an editor,
write the password in it, and remove the file when you are done with this page.

```sh
install -m 0600 /dev/null "$ROOT_PW"
```

Define `rootcurl` as at the start of [section 4](#4-restore-one-database), and
read the server's version, under `version` in the answer. Its first two numbers
must be those of both tools in step 2.1:

```sh
rootcurl http://localhost/_api/version
```

Make the account:

```sh
hades-backup init-account --root-password-file "$ROOT_PW"
```

Look for `"success": true` and `"created": true`. The command makes the account,
gives it `ro` on `_system` and on `*`, and writes its password file. Nobody types
or sees that password.

If `ARANGO_ROOT_PASSWORD` is set in your shell, it is used instead of the file.

Run again, the command gives the account a new password and writes the file
again. It refuses an account that exists and that it did not make, and changes
nothing then. If it fails with `Run init-account again, or backups cannot log
in`, do that: the account and the file no longer agree.

### 2.6 Install the units and make the first backup

The last line runs a whole backup and returns when it has ended.

```sh
install -m 0644 deploy/systemd/hades-backup*.service deploy/systemd/hades-backup*.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now hades-backup.timer
systemctl start hades-backup.service
```

### 2.7 Look at how that run ended

Do not go on before you have read this.

```sh
systemctl status hades-backup.service
```

```sh
hades-backup list
```

The unit must have ended with status 0. The list must show each of your
databases with `"ok": true`. The first run also tells you how large a backup is
(`bytes`). About ten of each database are kept.

If the unit failed, read `journalctl -u hades-backup.service`, repair the cause,
and start it again.

### 2.8 Enable the morning check

Only when a backup is there. The check timer comes last because, enabled on a
host that has been up more than 20 minutes, it fires at once and would find no
backup.

```sh
systemctl enable --now hades-backup-check.timer
```

```sh
systemctl list-timers 'hades-backup*'
```

The list must show both timers. Now set up the
[alarm](#the-alarm), or a failure shows only on this host.

### Move the backup folder

Set `HADES_BACKUP_DIR` in `/etc/hades/backup.conf`. The backup unit cannot read
that file, so it also needs a drop-in. Open one with
`systemctl edit hades-backup.service` and write this, with your path:

```ini
[Unit]
RequiresMountsFor=/srv/hades-backups

[Service]
ReadWritePaths=
ReadWritePaths=/srv/hades-backups
```

The empty `ReadWritePaths=` takes the old path away. Without it, an old path that
does not exist fails the unit at start.

A drop-in can only add to `RequiresMountsFor=`. If a mount entry for the old path
is still there, the unit still waits for that mount. Remove the entry, or
override the whole unit.

A folder under `/home` or `/root` cannot be used, because the unit hides both.
The new folder follows the rules of step 2.3.

## 3. Each day

Two timers do the work. The backup runs at 03:15, or after the next boot if the
host was off. The check runs at 09:00 and 20 minutes after a boot. The unit is
ordered so that the check waits for a backup that is still running. That is still
to be tried on a real host (see the end of [the drill](#6-the-drill)).

### Look

```sh
hades-backup check
hades-backup list --database alpha_kb | python3 -m json.tool
systemctl status hades-backup
```

Every command prints one line of JSON on stdout and its log on stderr. It exits
0 when it is done, 1 when the work failed, and 2 when it refused to start.

- `check` exits 1 when a database has no good backup younger than 36 hours, and
  names it under `stale`. It also exits 1 when no run was ever recorded. A
  database made since the last run is not stale. `last_run_ok` tells how the last
  run ended, and does not change the exit code.
- `check` also exits 1 with `"all_gone": true`: no database that has a backup from
  before the last run is on this server. See [What is kept](#what-is-kept).
- `gone`, in `check` and in `status.json`, names each database that has a good
  backup and is not on this server, with the date of the newest one. It is
  information and changes no exit code. Look at it: a name you did not delete is a
  database you lost.
- `list` shows every backup, good or not, with its counts. `ok` false with a time
  under `finished` is a failed backup. `ok` false with `"finished": null` is one
  whose manifest cannot be read.
- `status.json` in the backup folder names each database that failed, with its
  error. A database can have a good backup and a failed export (`export_ok`).
  The run counts as failed then too.

To read a whole backup back and compare it with its manifest:

```sh
hades-backup verify --database alpha_kb
```

`changed`, `missing` and `extra` must be empty. A manifest cannot vouch for
itself: `verify` finds a damaged or added file, and cannot see an edited manifest.

### What is kept

- For each database, the newest good backup of each of the last 7 days that have
  one, and of each of the last 4 weeks that have one. Days are UTC dates.
- The newest good backup of a database is never deleted by a run, also when the
  database is gone. A failed night uses up no slot.
- When a database is gone, its older backups are deleted once its newest good one
  is more than 30 days old (`HADES_BACKUP_KEEP_GONE_DAYS`). The newest good one and
  the export **stay until a person removes them**
  ([how](#remove-the-last-copy-of-a-deleted-database)). They take disk space, and
  they hold everything that was in the database.
- Before those older backups go, the run reads the newest one in full. If it does not
  match its manifest, all the older ones stay, also when one of them is whole. Each run
  then exits 1 and names the newest one under `prune_errors`. Try the older ones with
  `verify --run <run id>`. When one of them is whole, move the damaged folder out of
  the backup folder. If none is whole, copy out what you want to keep, look at the
  export, which may still be good, and then
  [remove them all](#remove-the-last-copy-of-a-deleted-database).
- That read happens only when older backups are about to go. Before that, no run reads
  the kept backup of a gone database, and damage to it is not reported. To look
  earlier, run `hades-backup verify --database <name>`, which reads the newest good one.
- Nothing is deleted under a name with a mark in `unfinished-restores`
  ([4.3](#43-if-it-stopped)).

**When none of the databases with a backup is on the server,** a run deletes no
backup of them, the older ones too. It exits 1, with a line under `prune_errors` in
`status.json`, and `check` exits 1. The server is then a new one or an empty one, and
those backups may be the last copies. This guard ends when one database that is there
has a backup from an earlier run. A database made on the new server has one after a
single night. From then on the 30 days count again for the older backups. The newest
good one of each database and its export stay in any case. If you swapped or
replaced the only database of the host, this alert comes once and is expected. If you
deleted the last database of the host and made no other, it comes every day until you
make one or [remove the last copies](#remove-the-last-copy-of-a-deleted-database).

**An empty database under an old name counts as that database.** If somebody makes
`alpha_kb` again, by `hades user add` too, and it is not restored, the next run takes the empty
one as a good database. Its export replaces the old export at once, and its backup
replaces one of the same date. From then on its backups take the slots, and after
about four weeks the last backup of the real one is gone. Nothing warns of this. So
restore first, take another name for a new database, and [copy the backup out](#keep-a-backup-for-longer) when a name was
made again by mistake.

**A backup whose manifest cannot be read** is kept, because it may be the last
one. `status.json` names it under `prune_errors`. Each night's run exits 1 until
you repair it or move it out of the backup folder. For a database that is gone,
it also holds back the removal of that database's older backups.

#### Keep a backup for longer

**A second good run on the same UTC date removes the first of that date.** So a
backup made by hand before a risky change is gone after the next good run of that
date.
Copy it out of the backup folder to keep it. Put your run id and database in every
path:

```sh
install -d -m 0700 /srv/hades-kept /srv/hades-kept/20261225T091500Z
mkdir -m 0700 /srv/hades-kept/20261225T091500Z/alpha_kb &&
  cp -a /var/backups/hades/runs/20261225T091500Z/alpha_kb/. /srv/hades-kept/20261225T091500Z/alpha_kb/
```

If `mkdir` says `File exists`, nothing was copied: you kept that backup before.
Look at the result. This must print `same` and nothing else:

```sh
diff -r /var/backups/hades/runs/20261225T091500Z/alpha_kb /srv/hades-kept/20261225T091500Z/alpha_kb && echo same
```

To use it later, copy it back to `runs/<run id>/<database>` under its old run id.
Make the run folder again with mode 0700 if it is gone. Restore from it before the
next run, which may delete it again.

### Remove the last copy of a deleted database

**This deletes the last copy there is.** No run does it, no command does it, and
nothing brings the data back. Do it only when the database was deleted on purpose and
nobody needs what was in it. For a user's private database, that user says so.

Read all of this first, with the real name in place of `<gone-database>`:

1. **It is gone, and on purpose.** `check` must name it under `gone`, with the date
   of the newest backup. It must not be a database that waits for its restore. If the
   name is not there, stop: it may be a live database.

   ```sh
   hades-backup check | python3 -m json.tool
   ```

2. **What you are about to delete.** This shows every backup of it, with the counts of
   each collection:

   ```sh
   hades-backup list --database '<gone-database>' | python3 -m json.tool
   ```

3. **What is in it.** The export is plain text, so look at some of it:

   ```sh
   ls -l '/var/backups/hades/export/<gone-database>'
   ```

4. **Whether somebody still wants a copy.** If so, stop here and
   [copy it out](#keep-a-backup-for-longer) first.

Then set the name once. The second line must print it. If it prints nothing, the name
is not under `gone`: stop, because it may be mistyped, or the name of a live database.

```sh
GONE='<gone-database>'
hades-backup check | python3 -c 'import json, sys; print(*[n for n in json.load(sys.stdin)["data"]["gone"] if n == sys.argv[1]])' "$GONE" | grep .
```

Delete the export first. Once the backups are gone, nothing names an export that is
left. Then delete the backup folder of each run that step 2 showed with `"ok": true`
or with `"finished": null`: repeat the `RUN` line and the last one for each. The others
are failed backups, and the next run deletes them.

```sh
RUN='<run id>'
rm -r -- "/var/backups/hades/export/${GONE:?}"
rm -r -- "/var/backups/hades/runs/${RUN:?}/${GONE:?}"
```

A folder has the name of its database, but every character that is not a letter, a
digit, `_`, `-` or `~` is written as `%` and two hex digits. For such a name, type the
folder's name in place of `${GONE:?}`.

Do not do this while a run is going on. The next run removes a run folder that is
empty then. Look again: `list` for that name shows no backup, and `check` no longer
names it under `gone`. A copy that you made outside the backup folder is still there.

### Make an export of an older backup

This needs no login and no server. The folder must be new or empty. It and every
folder above it must be owned by root and writable by nobody else, with no link
on the path. So a folder inside a person's home is refused under `sudo`: that
person owns the folder above.

```sh
install -d -m 0700 /srv/hades-exports
hades-backup export --database alpha_kb --run 20261225T091500Z --out /srv/hades-exports/alpha_kb
```

Leave out `--run` for the newest good backup.

### The alarm

When the backup or the check fails, systemd starts `hades-backup-alert@`. It
writes one line to its journal, with counts and no database names:

```text
HADES backup: hades-backup.service failed. Last run 20261225T091500Z: 1 of 3 databases failed. Run "hades-backup check" on the backend host.
```

Set `HADES_BACKUP_NOTIFY` in `/etc/hades/backup.conf` to the command that must
get this line. It gets the line on its stdin. The script splits the setting into
words as a shell would, and runs no shell. The command has 60 seconds.

It runs as root inside the alert unit's sandbox. It sees nothing under `/home`,
`/root` or `/run/user`. It can write only to its private `/tmp`. It cannot use a
setuid or setgid helper, so a local mail queue does not work. Keep a token it
needs in a root-only file of its own, not in the settings.

Test it in that sandbox. This sends a real message that says the backup failed,
so tell the receiver first:

```sh
systemctl start hades-backup-alert@hades-backup.service.service
journalctl -n 20 -u hades-backup-alert@hades-backup.service.service
```

What the middle sentence means:

| Sentence | Meaning |
|---|---|
| `Last run <run>: 1 of 3 databases failed.` | that run ended, and one database has no good backup or no export from it |
| `..., and old backups could not be removed.` | see `prune_errors` in `status.json`. This is also the sentence when none of the databases with a backup is on the server ([What is kept](#what-is-kept)) |
| `Last run <run> did not finish cleanly.` | it was stopped, or it could not write its record |
| `The last run was refused before it started.` | too little space, a password file it refused, no usable answer from ArangoDB (it waits 60 seconds for the first, and up to about two minutes when the socket accepts and nothing answers), or an `arangodump` that is missing or of another version |
| `No run is recorded.` | there is no `status.json`. You also get this when the backup disk is not mounted |
| `The status file could not be read in time.` | the backup disk did not answer within 10 seconds. It may hang. Look at the disk first: `hades-backup check` reads it too, and may hang as well |
| `The status file cannot be read.` | the file is damaged, the script refused the whole settings file (its owner, its mode, or it cannot be read), or `HADES_BACKUP_DIR` has a wrong value |

Three things the line cannot tell:

- **After a kill or a power loss, `check` is the signal.** `status.json` may
  still show the last clean run. `check` then gives the run that was cut off as
  `newest_run`, with `"last_run_ok": false`. It exits 1 only once a backup is
  stale.
- **After a refusal of any other setting, of the backup folder (its owner, its
  mode, a link), or because another run or a restore holds the lock,** the line
  gives the facts of the last recorded run and not the reason. The journal of the
  failed unit has the reason.
- **With a settings file that the script refuses whole,** no command runs at all. The
  line is in the alert unit's journal only.

It is not known whether an absent backup disk starts the alert that night: that
needs a real systemd. The morning check is the alarm either way, because it does
not wait for the disk and fails without it. That needs a host that boots without
the disk, which is what `nofail` in [step 2.3](#23-make-the-backup-folder) is for.

### The dashboard file

This part is for a host with a Prometheus node exporter that reads text files from
`/var/lib/prometheus/node-exporter`. It is not needed for the backups. It shows a
backup that failed or is missing where you already look, such as in Grafana.

```sh
install -m 0755 deploy/systemd/hades-backup-metrics /usr/local/bin/hades-backup-metrics
install -m 0644 deploy/systemd/hades-backup-metrics.service deploy/systemd/hades-backup-metrics.timer /etc/systemd/system/
for unit in hades-backup hades-backup-check; do
  install -d -m 0755 /etc/systemd/system/$unit.service.d
  install -m 0644 deploy/systemd/hades-backup-metrics.conf /etc/systemd/system/$unit.service.d/metrics.conf
done
systemctl daemon-reload
systemctl enable --now hades-backup-metrics.timer
```

It writes `hades_backup.prom` every 15 minutes, and after each backup and each check.

| Metric | Meaning |
|---|---|
| `hades_backup_last_success_timestamp_seconds{database="..."}` | end of the newest good backup, `0` if the check misses one and there is none |
| `hades_backup_last_size_bytes{database="..."}` | its size |
| `hades_backup_last_run_success`, `hades_backup_last_run_timestamp_seconds` | how and when the last run ended |
| `hades_backup_check_success`, `hades_backup_check_timestamp_seconds` | the same for the morning check |
| `hades_backup_share_mounted` | `1` when `/var/backups/hades` is a mount point |
| `hades_backup_metrics_timestamp_seconds` | when the file was written |

Three rules for the dashboard:

- Work out the age of a backup from its time. There is no "stale" flag, so a script
  that stopped shows old numbers and not good ones.
- Show a missing metric as a fault. What the script cannot read, it leaves out. When
  the backup folder hangs, it gives up on each command after 60 seconds, so the
  metrics of the databases are missing from a file that is new.
- Show a file older than 45 minutes as a fault. Then the script itself no longer runs
  to its end.

The file holds the names of the databases, and every user of the host can read it.
The folder `/var/backups/hades` is fixed in the script, so
`hades_backup_share_mounted` is of no use after
[a move of the backup folder](#move-the-backup-folder).

## 4. Restore one database

A restore never writes into a database that exists. It makes a new one, the
copy. You look at the copy, and then you swap by hand.

Before you start:

- **Do not start when the nightly run is due.** A restore and a run take the same
  lock. A run that meets a restore is refused with `a restore is going on`, the
  alert speaks, and that night has no backup. Start one by hand when the restore
  has ended: `systemctl start hades-backup.service`. A restore that meets a run is
  refused too. Wait for the run to end.
- **Work in a session that survives a dropped connection,** such as `tmux` or
  `screen`. Start it first, and do all of this section in it. A restore whose
  terminal goes away is stopped, with its load tool, and its copy has to be
  removed. One started under `nohup` goes on.
- **Make no ArangoDB accounts while it runs.** The restore looks for new accounts
  once more after the load. One made after that look gets no `none` grant on the
  copy.
- **Know which run you want.** The default is the newest good backup. If the
  damage is older than last night, that backup holds the damage too.
- Have room on the database's disk for a second copy.

Run this section in one shell, as root. Set it up first. `rootcurl` sends one
request to ArangoDB's own socket as ArangoDB's root user. It reads the password
from your root-only file and puts it on no command line. It does not work with a
password that holds a `"` or a `\`.

```sh
ROOT_PW=/path/to/your/root-only-file
rootcurl() {
  sudo sh -c 'printf "user = \"root:%s\"\n" "$(cat "$0")" | curl -sS -K - --unix-socket /run/arangodb3/arangodb.sock "$@"' "$ROOT_PW" "$@"
}
```

**Read the answer to every `PUT` and `DELETE`.** It must hold `"error":false`. Do
not count anything else as done, an empty answer too: read the state back. Do not
go by the exit code. `rootcurl` exits 0 when ArangoDB answers with an error, and
not 0 when it gets no connection. Read a grant back with a `GET` of the same
address (`result` is the grant), and a deleted database with the list of
databases:

```sh
rootcurl http://localhost/_api/user/laptop/database/alpha_kb_check
rootcurl http://localhost/_api/database
```

### 4.1 Pick the backup

```sh
hades-backup list --database alpha_kb | python3 -m json.tool
```

Take the `run` of the last one with `"ok": true` from before the damage.

### 4.2 Load it into a copy

```sh
hades-backup restore --database alpha_kb --run 20261225T091500Z --as alpha_kb_check --root-password-file "$ROOT_PW"
```

The name after `--as` takes 1 to 64 letters, digits, `_` and `-`. The command
does this, in this order:

1. It checks every file of the backup against its manifest.
2. It refuses a target that exists, and `_system`. It refuses tools of another
   version than the server, an account name that no request can hold, and a
   `HADES_BACKUP_USER` that `init-account` did not make. Up to here nothing has
   changed.
3. It writes a mark for the copy, the file `unfinished-restores/<copy>` in the
   backup folder. Then it makes the copy, empty.
4. It closes the copy. Every account except `root` and the backup account gets an
   explicit `none` on it. Then it reads each grant back from the server, and
   stops before any data is loaded when one is not confirmed.
5. It loads the dump. Then it lists the accounts again, and closes the copy to
   each new one in the same way.
6. It compares the copy with the manifest: the count and type of each collection,
   the named graphs, and the indexes. Only when nothing differs does it remove the
   mark.

Keep the line of JSON that it prints. When you
[remove the copy](#remove-a-database-by-hand), it shows who made it.

Look for:

- Exit 0 and `"success": true`.
- `"differences": []`. Under `collections`, `expected` and `found` are the same.
- `closed_to`: the accounts for which the server confirmed `none`. `hades` and
  every client account must be there.
- `warnings`: a vector index that did not come back is named here and is no
  failure. The vectors are there, and the index can be built from them.

A [vector index](../../deploy/systemd/README.md#vector-index) comes back under its old
name. ArangoDB trains it again by itself, so for a short time it is there and not ready.
In CI, on 256 small vectors, that took under a second or two. How long it takes on a
large collection is not measured. Until then a search compares every vector, and over
100,000 vectors it is refused. The restore does not wait for the training and does not
report it. Once you may read the copy ([4.4](#44-look-at-the-copy)), `hades db
index-status` shows the state. If the index is missing or stays unusable,
`hades db create-index`, run on the restored database with a login that has `rw` on
it, builds it. If it answers `failed`, run it once more. A collection with fewer than
2,000 vectors gets an index only with `--force`, and is searched without one.

**Who can open the copy, at each point:**

| Point | Who |
|---|---|
| made, before the grants | also an account that reaches new databases, such as `hades` with `rw` on `_system`. The copy is empty |
| closed, during the load, and after it | `root`. The backup account can read it |
| after a grant of yours | also the account you named |

**What the closing is worth.** An explicit `none` keeps an account from reading
the copy. It does not keep an account with `rw` on `_system` from dropping it
through `_system`. In a [proxy-only deployment](../../deploy/systemd/README.md#proxy-only-arangodb)
the proxy's refusal is what stops that. The read-back has a limit too: for an
account that had no access of its own, the server's `none` does not show that the
grant took. That `none` shuts out an account with `rw` on `_system` is proven in
CI (check 10 of the contract), not by the read-back.

### 4.3 If it stopped

The script never drops a database, also not a failed copy. The end of the error
says what is there:

| Text | What is there |
|---|---|
| exit 2, `refused: ...` | this restore made nothing |
| `may be there, empty and closed to nobody` | perhaps an empty database |
| `is empty and was not closed to every account` | an empty copy. A grant failed |
| `is empty and is not confirmed as closed to every account` | an empty copy. The server did not confirm a grant |
| `is loaded and is not confirmed as closed to ...` | a loaded copy that the named account may be able to open. It was made while the restore ran |
| `is closed to every account but root and hades_backup` | a copy, perhaps loaded in part or in full. If the command printed `differences`, they say what is wrong |

To try again, use another name after `--as`, or
[remove the copy](#remove-a-database-by-hand) first.

**If it printed nothing,** it was killed, or the host went down. `kill -9` does not
reach the load tool, which may go on alone. Look for it, and wait until this prints
nothing:

```sh
pgrep -a arangorestore
```

The copy may then be there, and it was never compared. Do not open it to anybody.
Remove it and start again.

**The mark.** A restore that did not end well leaves its mark, the file
`/var/backups/hades/unfinished-restores/<copy>`. While it is there and the database
exists, each run counts that database as failed, does not back it up, and deletes
no older backup of that name. So a copy that is loaded in part never takes the place
of a good backup. The mark goes by itself:

- When a second restore into that name ends with no difference.
- At the next run after the database was removed.

Only if you have looked at the copy, know what differs, and still want to keep it,
remove the mark yourself. The next run then takes the copy for a good database. If
the copy has the name of a database with older backups, its backup replaces the good
one of the same date. So [copy that one out](#keep-a-backup-for-longer) first. The mark
has the name of the copy, the one you gave with `--as`, and not that of the database it
came from:

```sh
rm /var/backups/hades/unfinished-restores/alpha_kb_check
```

**An account whose name holds a `/`** stops every restore before anything is made.
The refusal says
`the account name 'a/b' cannot be used in a request: it holds '/'`. The same goes
for a name with a control character, and for `.` and `..`. No restore works until
you remove that account, or replace it by one with a plain name, for example in
`arangosh`.

**A refusal that names `HADES_BACKUP_USER`** means that the account in that setting
was not made by `init-account`. The restore would leave the copy open to it. Set
the name of the account from [step 2.5](#25-make-the-backup-account).

### 4.4 Look at the copy

As ArangoDB's root user, without opening the copy to anybody. Replace `notes` with
a collection of yours:

```sh
rootcurl 'http://localhost/_db/alpha_kb_check/_api/collection?excludeSystem=true'
rootcurl http://localhost/_db/alpha_kb_check/_api/collection/notes/count
```

If the database is not private to one user, you can let `hades` read the copy, and
use the `hades` commands on it:

```sh
rootcurl -X PUT http://localhost/_api/user/hades/database/alpha_kb_check -d '{"grant":"ro"}'
```

Close it again when you have looked. Without `"error":false` in the answer, count
it as still open and read the grant back:

```sh
rootcurl -X PUT http://localhost/_api/user/hades/database/alpha_kb_check -d '{"grant":"none"}'
```

### 4.5 Swap

There are two ways. Prefer the first: the data is there at every moment.

**A database that [`hades user`](../../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client)
made** comes back with its [mark](../mcp-deployment.md#the-mark), which names its
owner at the time of that backup. No grant comes back: the restore sets `none` for
every account, the owner's too, and `none` for `hades` is what such a database needs.
So set the owner's grant by hand as below. `hades user transfer` cannot do it for a
copy: it opens only a database that the clients file or a record of its own names, and
the copy has a new name. If the database went to another user after that backup, the
mark names the old one. `hades user list` then says so, and root sets `owner` in the
mark to the user who has it now.

**Keep the copy.** The client moves to the new name.

1. Give the owner `rw` on the copy, and look for `"error":false`. For the client
   account `laptop`:

   ```sh
   rootcurl -X PUT http://localhost/_api/user/laptop/database/alpha_kb_check -d '{"grant":"rw"}'
   ```

   For a database that is used on the shared login, name `hades` instead of
   `laptop`.
2. In the clients file, set the client's `default_db` to `alpha_kb_check`. If the
   database is named in the settings of the daemon (`/etc/hades/daemon.conf`),
   change it there.
3. Only on a host that still runs the old `hades-viewer` unit: stop it, because it
   would go on serving the damaged database. It reads the name of its database when it
   starts.

   ```sh
   systemctl stop hades-viewer
   ```

   To keep it until it is
   [removed](../../deploy/systemd/README.md#remove-the-old-viewer-from-the-backend-host),
   set `HADES_VIEWER_DB` to `alpha_kb_check` in `/etc/hades/viewer.conf` and start it
   again.
4. [Take the owner's agents out](#keep-the-agents-out-until-the-recheck). Then
   restart the daemon, which reads the clients file at startup:

   ```sh
   systemctl restart hades-daemon
   ```

**From now on `alpha_kb_check` is the live database.** It is no copy any more,
whatever its name says, and all new work goes into it. Never remove it. What you may
remove later is the damaged database, which still has the old name `alpha_kb`.

The owner, `root` and the backup account can open the live database. The damaged
one stays, with its old grants, until you remove it. HADES no longer counts
it as owned by the client, so only its `none` grant for `hades` keeps the others
out ([why](../mcp-deployment.md#a-database-a-client-owns-is-closed-to-the-others)).

To remove the damaged database, wait until the owner has worked with the live one
and found the data there. Then close the damaged one to every account that could
open it, `laptop` here. Read the address twice: it must hold the old name.

```sh
rootcurl -X PUT http://localhost/_api/user/laptop/database/alpha_kb -d '{"grant":"none"}'
```

If somebody now misses their database, you closed the wrong one: grant `rw` again,
and nothing is lost. If nobody does,
[remove it by hand](#remove-a-database-by-hand).

**Keep the name.** The damaged database goes, and the backup is loaded under the
old name. Between the two there is no such database.

1. Do 4.2 first and look at the copy, so that you know the backup loads. Keep the
   copy until the end.
2. Copy that backup out of the backup folder, as in [Keep a backup for longer](#keep-a-backup-for-longer).
3. Stop the daemon, so that nobody makes a database under the old name:

   ```sh
   systemctl stop hades-daemon
   ```

   While it is stopped,
   [take the owner's agents out](#keep-the-agents-out-until-the-recheck).

4. [Remove the damaged database by hand](#remove-a-database-by-hand), and read there
   what is different for this way. The name to remove is `alpha_kb`, and **not** the
   copy `alpha_kb_check` of step 1. There is no way back but the backup.
5. Restore under the old name, and name the run. Without `--run` you may get a
   backup of the damaged database:

   ```sh
   hades-backup restore --database alpha_kb --run 20261225T091500Z --as alpha_kb --root-password-file "$ROOT_PW"
   ```

6. The new database is closed to its owner too. Open it, for `hades` instead of
   `laptop` if it is used on the shared login:

   ```sh
   rootcurl -X PUT http://localhost/_api/user/laptop/database/alpha_kb -d '{"grant":"rw"}'
   ```

   When the answer holds `"error":false`, start the daemon:

   ```sh
   systemctl start hades-daemon
   ```

After either way, [check the grants](../mcp-deployment.md#check-the-grants). For a
user's database, `hades user list` does that, and `differs` must be empty for this
user. After "Keep the copy" it names the owner's grant on the damaged database until
you have closed that one.

**The last step is the owner's.** The backup can hold conversations that the owner took
out or made private since. Their computer does not notice the restore. So the owner runs
this once, with their usual options, whichever way you took:

```sh
hades-viewer conversations --recheck
```

It removes what must stay away, and sends what is missing
([After a restore](../frontend-workspace.md#after-a-restore)). When it has ended well,
[put the agents back](#keep-the-agents-out-until-the-recheck).

### Keep the agents out until the recheck

Until the owner's recheck ends, the restored database can hold conversations that the
owner has since made private. The owner's agents (the entries with `agent_of`) could
read them. So take those entries out of the clients file before the daemon starts on
the restored database, and put them back after the recheck. The daemon reads the file
only when it starts. Keep the owner's own entry and its grant: the recheck goes
through the daemon with them.

This is about a user's own database. A database on the shared login has no agents,
and these steps do not keep its other clients out.

**Take them out.** In a root shell that is set up as for
[`hades user`](../../deploy/systemd/README.md#users-one-account-and-one-database-for-each-client).
Name your own clients file and users folder if they are elsewhere. First save the
whole file, with its owner and mode. This must print `saved`. If it does not, stop:
an earlier copy may be there, and it must not be written over.

```sh
export HADES_MCP_CLIENTS_FILE=/etc/hades/mcp-clients.yaml
export HADES_MCP_USERS_DIR=/etc/hades/users
test ! -e "$HADES_MCP_CLIENTS_FILE.with-agents" && cp -p "$HADES_MCP_CLIENTS_FILE" "$HADES_MCP_CLIENTS_FILE.with-agents" && echo saved
```

Then list the agents. Under `agents`, each one whose `agent_of` is the owner's entry
must go:

```sh
hades user list --files-only -f json
```

Remove each of them by its name, here `reader`. Read `"success": true` each time:

```sh
hades user agent remove reader
```

On a host that has no users folder, `hades user` does not run. Delete each of those
entries whole in an editor instead, and never only its `agent_of` line.

**Do not use `hades user agent remove` alone, without the copy.** An entry holds the
hash of the agent's token and of its certificate. Without the copy the agent needs a
new entry and new credentials.

**Put them back** after the recheck. The copy replaces the whole file. So until then,
do not edit the clients file, and run no `hades user` command that changes something.
Such a change would be lost.

```sh
mv /etc/hades/mcp-clients.yaml.with-agents /etc/hades/mcp-clients.yaml
stat -c '%U:%G %a' /etc/hades/mcp-clients.yaml
systemctl restart hades-daemon
```

On a standard install the second line prints `root:hades 640`. Use your own path in
all three lines if the clients file is elsewhere. The agents' old tokens and
certificates work again.

### Remove a database by hand

This is a root action on ArangoDB's own socket. HADES has no command for it, on
purpose, and there is no way back. It is for a copy that you no longer need, and
for a damaged database after a swap.

**The name alone proves nothing.** After "Keep the copy" the database with the name
of a copy is the live one. So go through all the checks, with the real name in place
of `<name-to-remove>`. **A check that is not met means stop:** remove nothing until
you know why.

Set the name once, and use the same shell to the end of this section. The second line must
print the name, and nothing else. If it prints nothing, no such database exists: the
name is mistyped, or the placeholder is still there. Stop, because the checks below
would then pass and prove nothing:

```sh
NAME='<name-to-remove>'
rootcurl http://localhost/_api/database | python3 -c 'import json, sys; print(*[n for n in json.load(sys.stdin)["result"] if n == sys.argv[1]])' "$NAME" | grep .
```

1. **No client uses it.** The clients file is the one that
   `HADES_MCP_CLIENTS_FILE` or `--mcp-clients-file` names. This must print `0`:

   ```sh
   grep -cwF -- "${NAME:?}" /path/to/your/mcp-clients.yaml
   ```

2. **Neither the daemon nor the viewer uses it.** The first command prints the name
   of each settings file that holds the name, and must print nothing. The second
   looks at the flags in the units, and must print `0`:

   ```sh
   grep -RlwF -- "${NAME:?}" /etc/hades
   systemctl cat hades-daemon hades-viewer | grep -cwF -- "${NAME:?}"
   ```

   A database that is used only with a `--db` flag is in no file. Ask the people who
   use this host.

3. **It is closed to every account.** List the accounts, and then read the grants of
   each one but `root` and the backup account:

   ```sh
   rootcurl http://localhost/_api/user
   rootcurl 'http://localhost/_api/user/hades/database?full=true'
   rootcurl 'http://localhost/_api/user/laptop/database?full=true'
   ```

   In each answer the `permission` of the name to remove must be `none`. Any `ro` or
   `rw` means that it may be in use. `undefined` is not enough.

4. **You can show who made it.** ArangoDB does not tell. For a copy, one of these
   must hold its name: the line of JSON that its restore printed (`restored_as`), or
   the mark of a restore that did not end well. This shows the mark, with the run it
   came from:

   ```sh
   cat "/var/backups/hades/unfinished-restores/${NAME:?}"
   ```

   Then look at what is in it. An empty copy has an empty `result`. A loaded one has
   the collections that `hades-backup list` shows for its backup, and no other. A
   live database can have the same ones, so this alone is no proof:

   ```sh
   rootcurl "http://localhost/_db/${NAME:?}/_api/collection?excludeSystem=true"
   ```

**What is different:**

- **An empty copy that was not closed.** The restore stopped before or during the
  grants, so check 3 fails. If checks 1, 2 and 4 are met and its `result` is empty,
  close it to each account with a `PUT` of `{"grant":"none"}` as above, and do check 3
  again.
- **The damaged database after "Keep the copy".** You made no such restore, so in
  place of check 4: the live database, under its other name, opens for its owner and
  holds the data, and the clients file or the settings name that one. Other accounts may show `undefined`:
  close the database to each of them in the same way.
- **The damaged database in "Keep the name".** The settings still name it, because
  the new one gets the same name. In place of checks 1 and 2, the daemon is stopped:
  `systemctl is-active hades-daemon` prints `inactive`. In place of check 4, the copy
  of step 1 was restored with no difference, and `diff` printed `same` for the backup
  that you kept in step 2. For check 3, first close it to its owner with a `PUT` of
  `{"grant":"none"}`. Other accounts may show `undefined`:
  close the database to each of them in the same way.
  **If step 5 was already done, stop.** That is so when a restore
  printed `alpha_kb` under `restored_as`, or a file with that name is in
  `unfinished-restores`. Then this is the new database and not the damaged one. After
  a restore that ended well, go on with step 6. After one that failed, see the next
  point.
- **A failed restore under the OLD name** ("Keep the name" step 5, or a new host). The
  settings name it too. In place of checks 1 and 2, the daemon is stopped:
  `systemctl is-active hades-daemon` prints `inactive`, and it has not run since that
  restore. In place of check 4, the mark is there: the `cat` above prints it. Without
  the mark, stop: the restore ended well, or a person kept the copy. Check 3 stays as
  it is, or see the first point for an empty copy that was not closed. Then remove it,
  and do the restore again.
- **The database of a user that `hades user remove` removed.** The first command of
  check 2 names its record, `/etc/hades/users/<database>.left.json`, and only that. For
  check 3, `hades` has its `none` already. Other accounts may show `undefined`: close
  the database to each of them with a `PUT` of `{"grant":"none"}`, and read again. In
  place of check 4, that record names the removed user. After the delete, remove the
  record too, or `hades user list` goes on naming the database.

Only when every check is met, print the name and read it once more:

```sh
echo "${NAME:?}"
```

Then delete that database. Without a name the line stops with an error and does nothing:

```sh
rootcurl -X DELETE "http://localhost/_api/database/${NAME:?}"
```

Run `unset NAME` after it, so that no later line can use the name again.

It answers `{"error":false,"code":200,"result":true}`. Remove a copy soon after you
are done with it. It takes space, and each night backs it up as a database of its
own, or counts it as failed while it has a mark.

## 5. A new host

For a host that is lost. These steps were not tried as a whole.

**Until the restores are done, make no database and do not start the daemon.** A
restore refuses a name that exists, and a client of a running daemon that may make
databases could take a name before its restore.

1. **Install ArangoDB,** with the same first two version numbers as before
   (`server_version` in a backup's `manifest.json`). Turn logins on.
2. **Install HADES, but only in part.** Follow the
   [installation page](../installation.md) through its step 6, and stop before
   [step 7](../installation.md#7-enable-and-start-the-daemon), which starts the
   daemon. In [step 6](../installation.md#6-set-the-daemon-environment), leave out
   the two `hades` commands at its end: they make the endpoint's database
   (`mcp_home` there), and yours comes from its backup. On a proxy-only host, also
   leave out each command that restarts the daemon or the viewer.

   Bring back your own copies of the files in `/etc/hades`, in place of the ones
   that the page makes, and of the drop-ins. The users folder is one of them, with
   its password files and records. Leave `/etc/hades/backup-password`
   out: step 4 makes a new one.
3. **Make the accounts,** before you restore, so that each restore closes its
   database to them. Do not use `hades user add` for a user whose database you
   restore: it makes a new, empty database, and it refuses a name that the clients
   file holds already. By hand, as ArangoDB's root user on ArangoDB's own socket:

   - `hades` you made in step 2 of the installation page. Its password must be the
     one in `/etc/hades/daemon.conf`.
   - Make each client account in `arangosh` with the `users.save` call of that
     step, but **not with the grants of `hades`**. Its password must be the one in
     the client's password file. Its own database does not exist yet, so the only
     grant now is `none` on `_system`.

     That call needs the root password file and `rootcurl`. If you have no such
     file, make it now as in [step 2.5](#25-make-the-backup-account): empty with
     mode 0600 first, and only then edited. Then set `ROOT_PW` and define
     `rootcurl` as at the start of [section 4](#4-restore-one-database). Steps 4 to
     7 use both too, so stay in this shell.

     ```sh
     rootcurl -X PUT http://localhost/_api/user/laptop/database/_system -d '{"grant":"none"}'
     ```

4. **Install the backup script** by steps 2.1 to 2.5, and stop there.
   **Do not start the backup and do not enable a timer yet.** To a run on the new
   host your databases are gone. While none of them is there, a run deletes no
   backup of them and fails. That guard ends as soon as one database with a backup is
   there ([What is kept](#what-is-kept)). From then on, a run deletes the older
   backups of each database that is still missing, if its newest good one is more than
   30 days old. The newest good one and the export stay. Each run also deletes every
   failed backup.
5. **Copy the backup folder over,** `runs` at least, with a tool that keeps modes,
   and over an encrypted connection. The files are not encrypted. Then make
   sure that root owns everything, and check each backup:

   ```sh
   chown -R root:root /var/backups/hades
   hades-backup list | python3 -m json.tool
   hades-backup verify --database alpha_kb
   ```

6. **Restore each database that you want back, under its own name,** the endpoint's
   database too. Not every name in the list is one: check copies, and databases
   that were removed on purpose, keep their last backup. No such name exists yet,
   if you made none in step 2:

   ```sh
   hades-backup restore --database alpha_kb --as alpha_kb --root-password-file "$ROOT_PW"
   ```

   Read the result as in 4.2. The database `beta_kb` gets the same command with
   its own name. If a name does exist, do not remove that database unseen: restore
   under another name and swap as in [4.5](#45-swap). Leave out the daemon commands
   there, because on a new host the daemon starts only in step 8.
7. **Open the databases again.** Each one is now closed to every account but
   `root` and the backup account, and so to `hades` too. The old grants are in no
   backup: the clients file and the daemon's settings say who uses which database.
   Each answer must hold `"error":false`.

   A client's own database, for the client's account:

   ```sh
   rootcurl -X PUT http://localhost/_api/user/laptop/database/alpha_kb -d '{"grant":"rw"}'
   ```

   A database that the daemon opens on the shared login, for `hades`. The
   endpoint's own database (`HADES_DATABASE`) is one of these, unless it is
   `_system`:

   ```sh
   rootcurl -X PUT http://localhost/_api/user/hades/database/beta_kb -d '{"grant":"rw"}'
   ```

   `rw` is what the installation page gives `hades` on every new database. Write
   `ro` for one that `hades` may only read. Give `hades` nothing on a client's own
   database. Then [check the grants](../mcp-deployment.md#check-the-grants). For the
   users that `hades user` made, run `hades user list`: `differs` must be empty for
   each. It also tries the password in each password file.
8. **Start the daemon,** last. Before that,
   [take out the agents](#keep-the-agents-out-until-the-recheck) of each user whose
   database you restored. If `HADES_DATABASE` is `_system`, there is nothing to
   make: it exists on every server, and is never made or seeded by hand. If it
   names another database, and that one was in no backup, make it now with the two
   commands you left out, and its own name in place of `mcp_home`. Then go on with
   step 7 of the installation page, and on a proxy-only host with the restarts you
   left out.
9. **Finish the install** with steps 2.6 to 2.8. The first run deletes:

   - every failed backup;
   - the older backups of a database that you did not restore, if its newest good
     one is more than 30 days old. That one and the export stay, and `check` names
     the database under `gone`;
   - of the other databases, the backups that the daily and weekly slots no longer
     keep ([What is kept](#what-is-kept)).

   Copy out first whatever of these you want to keep.
10. **Each user runs `hades-viewer conversations --recheck` once,** as at the end of
    [4.5](#45-swap). When all of them have, put the agents back.

## 6. The drill

The drill shows on the real host that a backup comes back. It makes its own
database, `s33_drill`, backs it up, removes it and restores it. It has not been
run yet. Run it only with the owner's go-ahead.

**This block is not one paste.** Run it step by step, and read each result
against the table below before you go on. If a step does not pass, stop there.

`$ROOT_PW` is a file that holds the ArangoDB root password, owned by root with
mode 0600. You name it before you start. The `hades` commands need a shell set up
as in [installation, step 8](../installation.md#8-verify). On a proxy-only host
the shell also needs `HADES_CONFIG` and the three socket lines, which are the
exports near the end of
[installation, step 6](../installation.md#6-set-the-daemon-environment). Take only
its `export` lines, and not the `hades` commands under them.

Step 2 backs up every database on the host. **Two steps delete a database,** both
made by the drill: step 5 deletes `s33_drill`, and step 11 deletes the copy
`s33_drill_restored`. The comment in the block names only the first. Do not run
the drill when the nightly run is due.

```sh
D=s33_drill
rootcurl() {
  sudo sh -c 'printf "user = \"root:%s\"\n" "$(cat "$0")" | curl -sS -K - --unix-socket /run/arangodb3/arangodb.sock "$@"' "$ROOT_PW" "$@"
}

# 1. Make the check database, as the shared hades account.
hades --db _system db create-database $D
hades --db $D db schema init --seed empty
hades --db $D db create drill_notes
hades --db $D db create drill_links -t edge
hades --db $D db create embeddings
hades --db $D db insert drill_notes --data '[{"_key":"n1","text":"the first note"},{"_key":"n2","text":"the second note"}]'
hades --db $D db insert drill_links --data '[{"_key":"e1","_from":"drill_notes/n1","_to":"drill_notes/n2"}]'
hades --db $D db graph create drill_graph --edge-definitions '[{"collection":"drill_links","from":["drill_notes"],"to":["drill_notes"]}]'
V=$(mktemp)
python3 -c 'import json, random
random.seed(33)
print(json.dumps([{"_key": "v%d" % i, "model": "drill", "dimension": 64, "embedding": [random.random() for _ in range(64)]} for i in range(64)]))' > "$V"
hades --db $D db insert embeddings -i "$V"
hades --db $D db create-index -c embeddings --force
hades --db $D db index-status -c embeddings

# 2. Back up every database with the real unit.
sudo systemctl start hades-backup.service
sudo hades-backup list --database $D

# 3. The plain export.
sudo ls /var/backups/hades/export/$D
sudo cat /var/backups/hades/export/$D/drill_notes.jsonl
sudo grep -c '"embedding":' /var/backups/hades/export/$D/embeddings.jsonl
sudo grep -A 1 '"left_out"' /var/backups/hades/export/$D/manifest.json

# 4. The files are private.
sudo find /var/backups/hades -perm /077 | wc -l
sudo -u hades ls /var/backups/hades

# 5. Lose the database. The one destructive step, on the database made in step 1.
rootcurl -X DELETE http://localhost/_api/database/$D

# 6. Bring it back under a check name.
sudo hades-backup restore --database $D --as ${D}_restored --root-password-file "$ROOT_PW"

# 7. The copy is closed.
hades --db ${D}_restored db collections

# 8. Open it to the shared account for reading, and read it.
rootcurl -X PUT http://localhost/_api/user/hades/database/${D}_restored -d '{"grant":"ro"}'
hades --db ${D}_restored db get --fields text drill_notes n1
hades --db ${D}_restored db graph list
hades --db ${D}_restored db count embeddings
hades --db ${D}_restored db index-status -c embeddings

# 9. A second restore onto the same name.
sudo hades-backup restore --database $D --as ${D}_restored --root-password-file "$ROOT_PW"

# 10. The check and the alarm.
sudo hades-backup check
sudo hades-backup check --max-age-hours 0
sudo hades-backup alert hades-backup.service

# 11. Clean up.
rootcurl -X DELETE http://localhost/_api/database/${D}_restored
rm -f "$V"
```

What output means pass:

| Step | Pass |
|---|---|
| 1 | every `hades` command prints `"success": true`. `create-index` says `"outcome": "built"`: 64 vectors are under the bar of 2,000, and `--force` builds all the same. `index-status` names an `index` and says `"training_state": "ready"`. Write the name down |
| 2 | `systemctl start` returns 0, which means that every database on the host was backed up. `list` shows one backup with `"ok": true`. Under `collections` it has `drill_notes` 2, `drill_links` 1 and `embeddings` 64, beside `hades_schema` and system collections, and under `graphs` it has `drill_graph` |
| 3 | `ls` shows at least `drill_notes.jsonl`, `drill_links.jsonl`, `embeddings.jsonl`, `graphs.json`, `manifest.json` and `README.txt`. `cat` shows both notes as text. `grep -c` prints `0`: no line holds the field `embedding`. The last command shows the line `"embedding": 64` once, after the `"left_out"` of `embeddings` |
| 4 | `0`, then `Permission denied` |
| 5 | `{"error":false,"code":200,"result":true}` |
| 6 | exit 0, `"success": true`, `"differences": []`, `hades` in `closed_to`. Under `collections`, `expected` and `found` are 2 and 2 for `drill_notes`, 1 and 1 for `drill_links`, 64 and 64 for `embeddings`. `"warnings": []`: a vector index named there did not come back, and the drill has not passed |
| 7 | the command fails, and the error is ArangoDB's refusal (401 or 403), not one that says a proxy refused |
| 8 | `the first note`, `drill_graph`, `64`. `index-status` names the same `index` as in step 1 and says `"training_state": "ready"`. ArangoDB trains it again after the restore, so if it says something else, ask again for up to two minutes |
| 9 | exit 2, and the text says `the database 's33_drill_restored' exists, and a restore goes only into a new one` |
| 10 | exit 0 and `"stale": []`. Then exit 1, with every database that exists now under `stale`, `s33_drill_restored` too. Then exit 0 and the line `HADES backup: hades-backup.service failed. Last run <run>: 0 of <n> databases failed. Run "hades-backup check" on the backend host.` With `HADES_BACKUP_NOTIFY` set, the receiver gets that line too, and `sent` is true |
| 11 | `{"error":false,"code":200,"result":true}` |

The vector check in step 3 differs from the plan's on purpose: the plan counted
the bare word `embedding`, and every exported line has that in its `_id`, which
holds the collection's name (`embeddings/v0`).

The controller writes the results, scrubbed, to
`docs/archive/evidence/backup-restore-drill-s33-2026-12.json` and commits it as
`Record the s33 restore drill on the backend host (s33)`. The last backup and the
export of `s33_drill`, and of `s33_drill_restored` if a run met it, stay until you
[remove them](#remove-the-last-copy-of-a-deleted-database).

**Also try by hand.** Nothing but the real host can show these. Record what
happens.

- **The backup disk is absent.** Does the backup unit fail, and does that start
  the alert? To unmount the disk is not enough: the unit asks for the mount, and
  systemd may mount it again from `/etc/fstab`. Then start
  `hades-backup-check.service`. It must fail and start the alert, and the line
  must say `No run is recorded.`
- **The check waits for a running backup.** Start `hades-backup.service` in one
  shell, and `hades-backup-check.service` in another while it runs. The check must
  start only after the backup has ended.
- **The units under a real systemd.** Do they load with no warning in the journal?
  Does each timer fire at its time? Does the notify command work inside the
  sandbox ([The alarm](#the-alarm))? In step 10 it runs outside it.
- **A disk that hangs.** The script does not wait for it, and a test shows that. It is
  not known whether systemd can set up the alert unit's sandbox while a mount hangs.

## 7. Limits

- **Each run is a full copy.** About ten copies of each database are kept,
  vectors included. Of a deleted database, one copy and its export are kept until a
  person removes them, so the disk fills slowly if nobody does.
- **An empty database made again under an old name** pushes the real backups out over
  about four weeks ([What is kept](#what-is-kept)).
- **A restore goes back to the last good night.** What was written after it is
  lost.
- **The files are not encrypted.** Encrypt them when they leave the host. A lost
  host takes the second disk with it, unless you copy the folder elsewhere.
- **A restored check copy counts toward the 100 GiB dataset limit** of ArangoDB's
  Community Edition. Near the limit, remove the copy soon.
- **One database's dump, or its load in a restore, may take 120 minutes**
  (`HADES_BACKUP_DUMP_TIMEOUT_MIN`). A whole run may take 6 hours, which the unit
  sets.
- **A long collection name fails the export.** The file name may have 255 bytes.
  A letter, a digit, `_` and `-` take one byte each, other characters at least
  three, and `.jsonl` takes six. Over that, the database's export fails every
  night, and the run with it. The backup itself is good.
- **A database whose name holds an `@` is not backed up.** ArangoDB's tools read
  `@` as a placeholder. Each run records it as failed.
- **Not tested on a real host.** This build never ran the script on the backend
  host, and no real systemd loaded the units. The sizes and the times there are
  not known. Python 3.9 was not tried.

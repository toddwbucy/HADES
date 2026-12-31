//! `hades-viewer claude-setup`: what Claude Code needs to know of HADES and of
//! the front end (g9 step 3).
//!
//! By default it prints two blocks of JSON and touches nothing. It opens no
//! file in either identity folder, so no token and no key can be in what it
//! prints.
//!
//! With `--write` it puts the hooks, and only them, into the person's settings,
//! and `--undo` takes them out again. The file belongs to the person.
//! `settings_edit` makes the new text. This shows the change, waits for a typed
//! yes, keeps a backup and swaps the file in one step.

use std::ffi::OsStr;
use std::fs::{self, File, Metadata, OpenOptions, Permissions};
use std::io::{self, BufRead, ErrorKind, IsTerminal, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, fchown};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use serde_json::{Value, json};

use crate::settings_edit::{
    Edit, Refusal, add_hooks, all_hooks_off, group_lines, hook_groups, remove_hooks,
};

const FILE: &str = "settings.json";
const MAX_BYTES: usize = 1024 * 1024;

const CHANGED: &str = "The settings file changed while this ran. Nothing was written.";
const ALL_OFF: &str =
    "This file turns all hooks off, so the pairing does nothing until that changes.";

const ENDPOINT: &str = "<endpoint address>";
const AGENT_FOLDER: &str = "<agent identity folder>";
const PERSON_FOLDER: &str = "<your identity folder>";
const NOT_ON_PATH: &str = "hades-viewer is not on PATH here, and the hooks do nothing until it is on the PATH that Claude Code has.";
const HOOKS_ONLY: &str =
    "Only the hooks are written. `hades-viewer claude-setup` without a flag prints the rest.";

#[derive(clap::Args)]
pub struct SetupArgs {
    /// The name the HADES server has in Claude Code.
    #[arg(long, default_value = "hades")]
    pub server_name: String,
    /// Address of the MCP endpoint, its path included.
    #[arg(long)]
    pub mcp_endpoint: Option<String>,
    /// The agent's identity folder, which Claude Code reads.
    #[arg(long)]
    pub agent_identity_dir: Option<PathBuf>,
    /// Your identity folder, which Claude Code is denied.
    #[arg(long)]
    pub identity_dir: Option<PathBuf>,
    /// Put the hooks into Claude Code's settings, after you type yes.
    #[arg(long, conflicts_with_all = ["undo", "mcp_endpoint", "agent_identity_dir", "identity_dir"])]
    pub write: bool,
    /// Take the hooks out of Claude Code's settings, after you type yes.
    #[arg(long, conflicts_with_all = ["mcp_endpoint", "agent_identity_dir", "identity_dir"])]
    pub undo: bool,
}

/// `hades-viewer claude-setup`.
pub fn command(args: SetupArgs) -> Result<()> {
    check_server_name(&args.server_name)?;
    let out = &mut io::stdout().lock();
    if args.write || args.undo {
        let settings = settings_path(
            std::env::var_os("CLAUDE_CONFIG_DIR").as_deref(),
            std::env::var_os("HOME").as_deref(),
        )?;
        let input = io::stdin();
        let terminal = input.is_terminal();
        let answer = &mut input.lock();
        if args.undo {
            return run_undo(&settings, &args.server_name, terminal, answer, out);
        }
        run_write(&settings, &args.server_name, terminal, answer, out)?;
        writeln!(out, "{HOOKS_ONLY}")?;
    } else {
        write!(out, "{}", printed(&args)?)?;
    }
    warn_off_path(std::env::var_os("PATH").as_deref(), &mut io::stderr())?;
    Ok(())
}

/// Hooks that name a program which is not found do nothing, and say nothing.
fn warn_off_path(path: Option<&OsStr>, err: &mut dyn Write) -> Result<()> {
    if !on_path(path) {
        writeln!(err, "{NOT_ON_PATH}")?;
    }
    Ok(())
}

/// The name goes into a matcher, which Claude Code reads as a regular
/// expression, and `__` ends the server's part of a tool's name.
fn check_server_name(name: &str) -> Result<()> {
    let plain = (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'));
    if !plain || name.contains("__") {
        bail!("a server name is 1 to 64 letters, digits, _ and -, with no __ in it");
    }
    Ok(())
}

/// The two blocks, each under one line that says where it goes.
pub fn printed(args: &SetupArgs) -> Result<String> {
    check_server_name(&args.server_name)?;
    let endpoint = match args.mcp_endpoint.as_deref() {
        Some(address) => checked_endpoint(address)?,
        None => ENDPOINT,
    };
    let agent = absolute(args.agent_identity_dir.as_deref())?;
    let person = absolute(args.identity_dir.as_deref())?;
    if let (Some(agent), Some(person)) = (&agent, &person)
        && resolved(agent) == resolved(person)
    {
        bail!("Claude Code and the front end each need an identity folder of their own");
    }
    let agent = agent.as_deref().map_or(Ok(AGENT_FOLDER), setting_text)?;
    let deny = match &person {
        Some(person) => denied(person)?,
        None => vec![deny_rule(PERSON_FOLDER)],
    };

    let hooks: serde_json::Map<String, Value> = hook_groups(&args.server_name)
        .into_iter()
        .map(|(event, group)| (event.to_owned(), json!([group])))
        .collect();
    let settings = json!({
        "hooks": hooks,
        "env": {
            "CLAUDE_CODE_CLIENT_CERT": format!("{agent}/client.crt"),
            "CLAUDE_CODE_CLIENT_KEY": format!("{agent}/client.key"),
            "NODE_EXTRA_CA_CERTS": format!("{agent}/endpoint.crt"),
        },
        "permissions": { "deny": deny },
    });
    // The helper reads the token when Claude Code connects, so the token is in
    // no settings file (`docs/mcp-deployment.md`, "Client registration").
    let servers = json!({
        "mcpServers": {
            (args.server_name.as_str()): {
                "type": "http",
                "url": endpoint,
                "headersHelper": format!(
                    "<checkout>/deploy/client/hades-mcp-headers {}",
                    shell_word(&format!("{agent}/client.token"))
                ),
            }
        }
    });
    Ok(format!(
        "For settings.json in Claude Code's folder:\n{}\n\n\
         For the MCP servers in .claude.json, which Claude Code keeps beside its folder:\n{}\n",
        serde_json::to_string_pretty(&settings)?,
        serde_json::to_string_pretty(&servers)?,
    ))
}

/// No message repeats the address: a credential can be pasted into it.
fn checked_endpoint(address: &str) -> Result<&str> {
    let host = address
        .strip_prefix("https://")
        .map(|rest| rest.split(['/', '?', '#']).next().unwrap_or_default());
    match host {
        Some(host)
            if !host.is_empty()
                && !host.contains('@')
                // Claude Code would fill `${NAME}` in from the environment.
                && !address.contains("${")
                && !address.chars().any(|c| c.is_whitespace() || c.is_control()) =>
        {
            Ok(address)
        }
        _ => bail!("the endpoint is an https:// address with no user or password in it"),
    }
}

fn absolute(folder: Option<&Path>) -> Result<Option<PathBuf>> {
    folder
        .map(|folder| std::path::absolute(folder).context("an identity folder has no path"))
        .transpose()
        // Without the `/` that a shell's completion leaves at the end.
        .map(|folder| folder.map(|folder| folder.components().collect()))
}

/// Where a folder leads, so that a link to the other one is seen. One that is
/// not there yet is compared by its path.
fn resolved(folder: &Path) -> PathBuf {
    fs::canonicalize(folder).unwrap_or_else(|_| folder.to_owned())
}

fn text_of(folder: &Path) -> Result<&str> {
    folder
        .to_str()
        .context("the path of an identity folder is not text, so no setting can hold it")
}

/// A path as a setting or a command line holds it. Claude Code fills `${NAME}`
/// in from the environment, so a path that holds it would not stay the same.
fn setting_text(folder: &Path) -> Result<&str> {
    let text = text_of(folder)?;
    if text.contains("${") || text.chars().any(char::is_control) {
        bail!(
            "the path of an identity folder holds `${{` or a control character, which a setting \
             cannot hold as it is"
        );
    }
    Ok(text)
}

/// A rule names an absolute path with two slashes, and the path brings one.
fn deny_rule(folder: &str) -> String {
    let root = if folder.starts_with('/') { "/" } else { "//" };
    format!("Read({root}{folder}/**)")
}

/// Characters that a permission rule reads as a pattern or as its own end. A
/// rule has no sure way to write one as itself.
const PATTERN_SIGNS: &[char] = &['*', '?', '[', ']', '{', '}', '!', '(', ')', '\\'];

/// The rules that deny Claude Code the person's folder. A rule is matched as
/// text, so one that is made from another spelling of the folder can protect
/// nothing while the person thinks that it does. Hence the folder has to be
/// there, and the rule names where it leads. Where the given path differs, it
/// gets a rule too, unless it goes through `..`, which no rule can follow.
fn denied(given: &Path) -> Result<Vec<String>> {
    let real = fs::canonicalize(given).context(
        "your identity folder was not found. The rule that denies it is made from where the \
         folder leads, so it has to be there",
    )?;
    if !real.is_dir() {
        bail!("your identity folder is not a folder");
    }
    let mut folders = vec![real.as_path()];
    if given != real && !given.components().any(|part| part == Component::ParentDir) {
        folders.push(given);
    }
    folders
        .into_iter()
        .map(|folder| {
            let text = setting_text(folder)?;
            if text.contains(PATTERN_SIGNS) {
                bail!(
                    "the path of your identity folder holds one of * ? [ ] {{ }} ! ( ) \\, which \
                     a permission rule reads as a pattern. No rule can be made that surely \
                     denies it, so move the folder to a path without them"
                );
            }
            Ok(deny_rule(text))
        })
        .collect()
}

/// As one word of a shell command. A placeholder stays as it is.
fn shell_word(path: &str) -> String {
    let plain = path.starts_with('<')
        || path
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c));
    if plain {
        return path.to_owned();
    }
    format!("'{}'", path.replace('\'', r"'\''"))
}

fn on_path(path: Option<&OsStr>) -> bool {
    path.is_some_and(|path| {
        std::env::split_paths(path).any(|folder| {
            fs::metadata(folder.join("hades-viewer"))
                .is_ok_and(|found| found.is_file() && found.mode() & 0o111 != 0)
        })
    })
}

/// `settings.json` in `CLAUDE_CONFIG_DIR`, or in `.claude` in the home folder.
/// The caller reads the two variables, so that a test cannot reach the real
/// file.
pub fn settings_path(config_dir: Option<&OsStr>, home: Option<&OsStr>) -> Result<PathBuf> {
    if let Some(folder) = config_dir {
        let folder = Path::new(folder);
        if !folder.is_absolute() {
            bail!("CLAUDE_CONFIG_DIR is not an absolute path. Nothing was changed.");
        }
        return Ok(folder.join(FILE));
    }
    let home = Path::new(home.unwrap_or_default());
    if !home.is_absolute() {
        bail!("HOME names no absolute path, so Claude Code's settings folder is not known.");
    }
    Ok(home.join(".claude").join(FILE))
}

/// `claude-setup --write`. `terminal` is whether standard input is one.
pub fn run_write(
    settings: &Path,
    server: &str,
    terminal: bool,
    answer: &mut dyn BufRead,
    out: &mut dyn Write,
) -> Result<()> {
    needs_terminal("--write", terminal)?;
    write(settings, server, answer, out)
}

/// `claude-setup --undo`. `terminal` is whether standard input is one.
pub fn run_undo(
    settings: &Path,
    server: &str,
    terminal: bool,
    answer: &mut dyn BufRead,
    out: &mut dyn Write,
) -> Result<()> {
    needs_terminal("--undo", terminal)?;
    undo(settings, server, answer, out)
}

/// The yes is the person's own. A pipe could be anyone's, and no flag stands in
/// for it.
fn needs_terminal(flag: &str, terminal: bool) -> Result<()> {
    if !terminal {
        bail!(
            "`claude-setup {flag}` takes a typed answer, and standard input is not a terminal. Nothing was changed."
        );
    }
    Ok(())
}

/// Shows the change, and makes it after a `yes`. `answer` is where the person
/// types.
pub fn write(
    settings: &Path,
    server: &str,
    answer: &mut dyn BufRead,
    out: &mut dyn Write,
) -> Result<()> {
    needs_folder(settings)?;
    let before = read_settings(settings)?;
    if before.is_none() {
        own_folder(settings, own_uid())?;
    }
    let old = before.as_ref().map(|current| &*current.bytes);
    let edit = add_hooks(old, server).map_err(|refusal| refusal.error(settings))?;
    let Edit::Changed(new) = edit else {
        writeln!(out, "The hooks are already in {}.", settings.display())?;
        if old.is_some_and(all_hooks_off) {
            writeln!(out, "{ALL_OFF}")?;
        }
        return Ok(());
    };
    if new.len() > MAX_BYTES {
        // An undo would then refuse the file that this made.
        return Err(Refusal::NotWritable("with the hooks it is larger than 1 MiB").error(settings));
    }

    writeln!(out, "{}", settings.display())?;
    write!(out, "{}", group_lines('-', old.unwrap_or_default()))?;
    write!(out, "{}", group_lines('+', &new))?;
    let stamp = Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    if let Some(old) = old {
        let backup = free_backup(settings, &stamp)?;
        writeln!(out, "The backup is {}", backup.display())?;
        if all_hooks_off(old) {
            writeln!(out, "{ALL_OFF}")?;
        }
    } else {
        writeln!(out, "The file does not exist yet, so this makes it.")?;
    }
    if !confirmed(answer, out)? {
        return Ok(());
    }

    // The first look, before the backup: a change found here leaves nothing.
    if read_settings(settings)? != before {
        bail!(CHANGED);
    }
    let backup = match &before {
        Some(current) => Some(make_backup(settings, &stamp, current)?),
        None => None,
    };
    put_in_place(settings, before.as_ref(), &new).map_err(|error| match &backup {
        Some(backup) => anyhow!("{error:#}\nThe backup stays at {}", backup.display()),
        None => error,
    })?;
    writeln!(out, "The hooks are in {}.", settings.display())?;
    if let Some(backup) = backup {
        writeln!(out, "The file from before is {}", backup.display())?;
    }
    Ok(())
}

/// Shows what goes out, and takes it out after a `yes`. It makes no backup.
pub fn undo(
    settings: &Path,
    server: &str,
    answer: &mut dyn BufRead,
    out: &mut dyn Write,
) -> Result<()> {
    needs_folder(settings)?;
    let before = read_settings(settings)?;
    let edit = match &before {
        Some(current) => remove_hooks(&current.bytes).map_err(|refusal| refusal.error(settings))?,
        None => Edit::Unchanged,
    };
    let (Some(current), Edit::Changed(without)) = (&before, edit) else {
        writeln!(out, "There is nothing to undo.")?;
        return Ok(());
    };

    writeln!(out, "{}", settings.display())?;
    write!(out, "{}", group_lines('-', &current.bytes))?;
    // A backup that cannot be read or does not fit is no reason to stop: the
    // hooks come out of the present text just as well.
    let backup = newest_backup(settings).and_then(|path| {
        let found = read_settings(&path).ok()??;
        came_from(&current.bytes, &found.bytes, server).then_some((path, found.bytes))
    });
    let new = if let Some((path, bytes)) = backup {
        writeln!(out, "The file gets back the text of {}", path.display())?;
        bytes
    } else {
        writeln!(out, "All else in the file stays as it is now.")?;
        without
    };
    if !confirmed(answer, out)? {
        return Ok(());
    }

    if read_settings(settings)? != before {
        bail!(CHANGED);
    }
    put_in_place(settings, Some(current), &new)?;
    writeln!(out, "The hooks are out of {}.", settings.display())?;
    Ok(())
}

/// Whether `present` is `backup` with our hooks added and nothing else. A
/// backup that itself holds a hook of ours, from before a new server name, does
/// not count: an undo ends with none.
fn came_from(present: &[u8], backup: &[u8], server: &str) -> bool {
    remove_hooks(backup) == Ok(Edit::Unchanged)
        && matches!(add_hooks(Some(backup), server), Ok(Edit::Changed(new)) if new == present)
}

fn confirmed(answer: &mut dyn BufRead, out: &mut dyn Write) -> Result<bool> {
    const LIMIT: usize = 64;
    write!(out, "Write this change? Type yes: ")?;
    out.flush()?;
    let mut line = Vec::new();
    Read::take(answer, LIMIT as u64).read_until(b'\n', &mut line)?;
    // A line that was cut off could go on after its `yes`.
    if line.len() < LIMIT && line.trim_ascii() == b"yes" {
        return Ok(true);
    }
    writeln!(out, "Nothing was changed.")?;
    Ok(false)
}

fn folder_of(settings: &Path) -> &Path {
    settings.parent().unwrap_or(Path::new("/"))
}

/// The folder itself may be a link: many people keep it somewhere else.
fn needs_folder(settings: &Path) -> Result<()> {
    let folder = folder_of(settings);
    if !folder.is_dir() {
        bail!(
            "Claude Code has no settings folder at {}. Start Claude Code once, then try again.",
            folder.display()
        );
    }
    Ok(())
}

/// A file made in another user's folder would be ours and not theirs: a root
/// shell would leave the person a settings file they cannot change.
fn own_folder(settings: &Path, own: u32) -> Result<()> {
    let folder = folder_of(settings);
    let found =
        fs::metadata(folder).with_context(|| format!("{} cannot be read", folder.display()))?;
    if found.uid() != own {
        bail!(
            "{} belongs to another user, so no file is made in it. Nothing was changed.",
            folder.display()
        );
    }
    Ok(())
}

/// The file as it was at one look. It has no `Debug`: the text is the person's.
#[derive(PartialEq)]
struct Current {
    bytes: Vec<u8>,
    mode: u32,
    group: u32,
}

/// `None` when there is no file. Whatever is not a plain file of this user is
/// refused, and so is a link, wherever it leads.
fn read_settings(path: &Path) -> Result<Option<Current>> {
    let refused = |refusal: Refusal| Err(refusal.error(path));
    // By name first, because opening a device can already do something.
    let found = match fs::symlink_metadata(path) {
        Ok(found) => found,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("{} cannot be read", path.display()));
        }
    };
    if let Some(refusal) = not_writable(&found, own_uid()) {
        return refused(refusal);
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .with_context(|| format!("{} cannot be read", path.display()))?;
    // Again on what was opened, which may be another file by now.
    let found = file.metadata()?;
    if let Some(refusal) = not_writable(&found, own_uid()) {
        return refused(refusal);
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_BYTES {
        return refused(TOO_LARGE);
    }
    Ok(Some(Current {
        bytes,
        mode: found.mode() & 0o7777,
        group: found.gid(),
    }))
}

const TOO_LARGE: Refusal = Refusal::NotWritable("it is larger than 1 MiB");

fn not_writable(found: &Metadata, own: u32) -> Option<Refusal> {
    if found.is_symlink() {
        Some(Refusal::Link)
    } else if !found.is_file() {
        Some(Refusal::NotWritable("it is not a regular file"))
    } else if found.uid() != own {
        Some(Refusal::NotWritable("it belongs to another user"))
    } else if found.len() > MAX_BYTES as u64 {
        Some(TOO_LARGE)
    } else {
        None
    }
}

fn own_uid() -> u32 {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

/// Makes a file that was not there and syncs it. It is private while it is
/// written and gets the mode and group of `like` at the end, so no moment opens
/// the text to more people than before. A failure leaves no file.
fn save_new(path: &Path, bytes: &[u8], like: Option<&Current>) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    let filled = fill(&mut file, bytes, like);
    if filled.is_err() {
        let _ = fs::remove_file(path);
    }
    filled
}

fn fill(file: &mut File, bytes: &[u8], like: Option<&Current>) -> io::Result<()> {
    file.write_all(bytes)?;
    if let Some(like) = like {
        // The group first: the mode's group bits are meant for that group. With
        // none set it opens nothing, so a group that cannot be given is no
        // reason to stop.
        if file.metadata()?.gid() != like.group
            && let Err(error) = fchown(&*file, None, Some(like.group))
            && like.mode & 0o070 != 0
        {
            return Err(error);
        }
        file.set_permissions(Permissions::from_mode(like.mode))?;
    }
    file.sync_all()
}

/// The names for a backup of one second, in the order they are tried.
fn backup_names(settings: &Path, stamp: &str) -> impl Iterator<Item = PathBuf> {
    let first = format!("{}{stamp}", backup_prefix());
    let more = (2..=9).map({
        let first = first.clone();
        move |n| format!("{first}-{n}")
    });
    let folder = folder_of(settings).to_owned();
    std::iter::once(first)
        .chain(more)
        .map(move |name| folder.join(name))
}

fn backup_prefix() -> String {
    format!("{FILE}.hades-viewer-")
}

const NO_NAME: &str = "There are nine backups of this second already. Nothing was changed.";

/// The name to show in the question. `make_backup` still has the last word.
fn free_backup(settings: &Path, stamp: &str) -> Result<PathBuf> {
    backup_names(settings, stamp)
        .find(|path| fs::symlink_metadata(path).is_err())
        .context(NO_NAME)
}

fn make_backup(settings: &Path, stamp: &str, current: &Current) -> Result<PathBuf> {
    for path in backup_names(settings, stamp) {
        match save_new(&path, &current.bytes, Some(current)) {
            Ok(()) => {
                // It must outlast a crash that comes after the rename.
                sync_folder(settings)
                    .context("The backup could not be synced. The settings file is as it was.")?;
                return Ok(path);
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => {
                return Err(error).context("The backup could not be made. Nothing was changed.");
            }
        }
    }
    bail!(NO_NAME)
}

/// By the time in the name, which sorts as text, as does the number after it.
fn newest_backup(settings: &Path) -> Option<PathBuf> {
    let prefix = backup_prefix();
    fs::read_dir(folder_of(settings))
        .ok()?
        .filter_map(|entry| {
            let name = entry.ok()?.file_name().into_string().ok()?;
            is_stamp(name.strip_prefix(&prefix)?).then_some(name)
        })
        .max()
        .map(|name| folder_of(settings).join(name))
}

/// `20261224T180311Z`, or that with `-2` to `-9`.
fn is_stamp(text: &str) -> bool {
    let shape: String = text
        .chars()
        .map(|c| if c.is_ascii_digit() { '0' } else { c })
        .collect();
    shape == "00000000T000000Z" || shape == "00000000T000000Z-0"
}

/// The finished text beside the settings file. Dropping it removes it.
struct Temporary(PathBuf);

impl Temporary {
    fn new(settings: &Path, bytes: &[u8], like: Option<&Current>) -> Result<Self> {
        // The time as well: one that a crash left behind must not be in the way
        // when the process number comes round again.
        let now = Utc::now().format("%Y%m%dT%H%M%S%f");
        let name = format!(".{FILE}.hades-viewer-{}-{now}.tmp", std::process::id());
        let path = folder_of(settings).join(name);
        save_new(&path, bytes, like)
            .context("The new text could not be saved. Nothing was changed.")?;
        Ok(Self(path))
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        // After the rename there is nothing under this name.
        let _ = fs::remove_file(&self.0);
    }
}

/// Swaps the whole file in one step, if it is still the one from `before`.
/// Whatever stops this, the name `settings.json` leads to the whole old text or
/// to the whole new one.
fn put_in_place(settings: &Path, before: Option<&Current>, new: &[u8]) -> Result<()> {
    let temporary = Temporary::new(settings, new, before)?;
    if before.is_some() {
        // The second look, as late as it can be.
        if read_settings(settings)?.as_ref() != before {
            bail!(CHANGED);
        }
        fs::rename(&temporary.0, settings)
            .context("The new text could not be put in place. Nothing was changed.")?;
    } else {
        // A rename would replace a file that has appeared since. A hard link
        // fails instead, and no look can be as late as that.
        match fs::hard_link(&temporary.0, settings) {
            Err(error) if error.kind() == ErrorKind::AlreadyExists => bail!(CHANGED),
            linked => {
                linked.context("The new text could not be put in place. Nothing was changed.")?
            }
        }
    }
    drop(temporary);
    sync_folder(settings).context("The change is in place, but its folder could not be synced")
}

fn sync_folder(settings: &Path) -> io::Result<()> {
    File::open(folder_of(settings))?.sync_all()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::fs::Permissions;
    use std::io::Read;
    use std::os::unix::fs::{PermissionsExt, symlink};

    use serde_json::{Value, json};

    use super::*;
    use crate::hook::HOOK_COMMAND;
    use crate::settings_edit::hook_groups;
    use crate::settings_edit::tests::{FILES, added, theirs, value};

    struct Home {
        folder: tempfile::TempDir,
        settings: PathBuf,
    }

    impl Home {
        fn empty() -> Self {
            let folder = tempfile::tempdir().unwrap();
            let settings = folder.path().join("settings.json");
            Self { folder, settings }
        }

        fn with(text: impl AsRef<[u8]>) -> Self {
            let home = Self::empty();
            fs::write(&home.settings, text).unwrap();
            home
        }

        fn bytes(&self) -> Vec<u8> {
            fs::read(&self.settings).unwrap()
        }

        /// Every name in the folder with its mode and bytes.
        fn everything(&self) -> BTreeMap<OsString, (u32, Vec<u8>)> {
            fs::read_dir(self.folder.path())
                .unwrap()
                .map(|entry| {
                    let entry = entry.unwrap();
                    let mode = fs::symlink_metadata(entry.path()).unwrap().mode() & 0o7777;
                    let bytes = fs::read(entry.path()).unwrap_or_default();
                    (entry.file_name(), (mode, bytes))
                })
                .collect()
        }

        fn backups(&self) -> Vec<PathBuf> {
            self.everything()
                .into_keys()
                .filter(|name| name.to_string_lossy().contains(".hades-viewer-"))
                .map(|name| self.folder.path().join(name))
                .collect()
        }

        /// The output, or the text of the error.
        fn write(&self, server: &str, mut typed: &[u8]) -> Result<String, String> {
            let mut out = Vec::new();
            write(&self.settings, server, &mut typed, &mut out)
                .map(|()| String::from_utf8(out).unwrap())
                .map_err(|error| format!("{error:#}"))
        }

        fn undo(&self, server: &str, mut typed: &[u8]) -> Result<String, String> {
            let mut out = Vec::new();
            undo(&self.settings, server, &mut typed, &mut out)
                .map(|()| String::from_utf8(out).unwrap())
                .map_err(|error| format!("{error:#}"))
        }
    }

    /// Someone who does something else between the question and the answer.
    struct Meanwhile<F: FnMut()> {
        act: Option<F>,
        typed: &'static [u8],
    }

    impl<F: FnMut()> Read for Meanwhile<F> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.fill_buf()?;
            self.typed.read(buffer)
        }
    }

    impl<F: FnMut()> BufRead for Meanwhile<F> {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if let Some(mut act) = self.act.take() {
                act();
            }
            Ok(self.typed)
        }

        fn consume(&mut self, count: usize) {
            self.typed = &self.typed[count..];
        }
    }

    fn meanwhile<F: FnMut()>(act: F) -> Meanwhile<F> {
        Meanwhile {
            act: Some(act),
            typed: b"yes\n",
        }
    }

    fn handler(command: &str) -> Value {
        json!({ "type": "command", "command": command })
    }

    fn setup(line: &[&str]) -> SetupArgs {
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            args: SetupArgs,
        }
        let line = std::iter::once("claude-setup").chain(line.iter().copied());
        <Line as clap::Parser>::try_parse_from(line).unwrap().args
    }

    /// The two printed objects, in order.
    fn blocks(printed: &str) -> [Value; 2] {
        let (first, second) = printed.split_once("\n\nFor the MCP servers").unwrap();
        let after_the_line = |part: &str| value(part.split_once('\n').unwrap().1.as_bytes());
        [after_the_line(first), after_the_line(second)]
    }

    #[test]
    fn the_example_file_is_what_is_printed() {
        let example = include_str!("../../../config/examples/claude-code-hooks.json");
        let [settings, _] = blocks(&printed(&setup(&[])).unwrap());
        assert_eq!(
            value(example.as_bytes()),
            json!({"hooks": settings["hooks"]})
        );
    }

    #[test]
    fn every_hook_runs_the_one_command() {
        assert_eq!(HOOK_COMMAND, "hades-viewer hook 2>/dev/null || true");
        let [settings, _] = blocks(&printed(&setup(&[])).unwrap());
        let hooks = settings["hooks"].as_object().unwrap();
        assert_eq!(hooks.len(), 4);
        for (event, groups) in hooks {
            let handler = &groups[0]["hooks"][0];
            assert_eq!(handler["command"], HOOK_COMMAND, "{event}");
            assert_eq!(handler["async"] == true, event == "PostToolUse", "{event}");
        }
    }

    #[test]
    fn the_matcher_follows_the_server_name() {
        let args = setup(&["--server-name", "library"]);
        let [settings, servers] = blocks(&printed(&args).unwrap());
        assert_eq!(
            settings["hooks"]["PostToolUse"][0]["matcher"],
            "mcp__library__.*"
        );
        assert!(servers["mcpServers"]["library"].is_object());
    }

    #[test]
    fn no_secret_is_read_or_printed() {
        let dir = tempfile::tempdir().unwrap();
        let folders = ["agent", "person"].map(|name| dir.path().join(name));
        for folder in &folders {
            fs::create_dir(folder).unwrap();
            for file in ["client.token", "client.key"] {
                fs::write(folder.join(file), "marker").unwrap();
                fs::set_permissions(folder.join(file), Permissions::from_mode(0o000)).unwrap();
            }
        }
        let [agent, person] = folders.map(|folder| folder.to_str().unwrap().to_owned());
        let args = setup(&[
            "--agent-identity-dir",
            &agent,
            "--identity-dir",
            &person,
            "--mcp-endpoint",
            "https://backend.example:10443/mcp",
        ]);
        let text = printed(&args).unwrap();
        assert!(
            !text.contains("marker") && !text.contains("Bearer"),
            "{text}"
        );
        let [settings, servers] = blocks(&text);
        assert_eq!(
            settings["env"]["CLAUDE_CODE_CLIENT_KEY"],
            format!("{agent}/client.key")
        );
        let helper = servers["mcpServers"]["hades"]["headersHelper"]
            .as_str()
            .unwrap();
        assert!(
            helper.ends_with(&format!(" {agent}/client.token")),
            "{helper}"
        );
    }

    #[test]
    fn a_path_with_a_space_is_one_word_for_the_helper() {
        let args = setup(&["--agent-identity-dir", "/home/x/my agent's"]);
        let [_, servers] = blocks(&printed(&args).unwrap());
        let helper = servers["mcpServers"]["hades"]["headersHelper"]
            .as_str()
            .unwrap();
        assert!(
            helper.ends_with(r" '/home/x/my agent'\''s/client.token'"),
            "{helper}"
        );
    }

    #[test]
    fn one_folder_for_both_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().to_str().unwrap();
        let link = dir.path().join("link");
        symlink(dir.path(), &link).unwrap();
        let slash = format!("{folder}/");
        for agent in [folder, link.to_str().unwrap(), &slash] {
            let args = setup(&["--agent-identity-dir", agent, "--identity-dir", folder]);
            let error = printed(&args).unwrap_err().to_string();
            assert!(error.contains("of their own"), "{agent}: {error}");
        }
    }

    /// The deny rules that are printed for this folder of the person's.
    fn rules(folder: &Path) -> Result<Vec<String>> {
        let text = printed(&setup(&["--identity-dir", folder.to_str().unwrap()]))?;
        let [settings, _] = blocks(&text);
        let rules = settings["permissions"]["deny"].as_array().unwrap();
        Ok(rules
            .iter()
            .map(|rule| rule.as_str().unwrap().to_owned())
            .collect())
    }

    #[test]
    fn the_deny_rule_names_an_absolute_path() {
        let [settings, _] = blocks(&printed(&setup(&[])).unwrap());
        assert_eq!(
            settings["permissions"]["deny"],
            json!(["Read(//<your identity folder>/**)"])
        );
        let dir = tempfile::tempdir().unwrap();
        let person = fs::canonicalize(dir.path()).unwrap().join("person");
        fs::create_dir(&person).unwrap();
        let rule = format!("Read(/{}/**)", person.display());
        assert!(rule.starts_with("Read(//"));
        let slash = format!("{}/", person.display());
        assert_eq!(rules(&person).unwrap(), std::slice::from_ref(&rule));
        assert_eq!(rules(Path::new(&slash)).unwrap(), [rule]);
    }

    #[test]
    fn the_deny_rule_names_where_the_folder_leads() {
        let dir = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let [person, other] = ["person", "other"].map(|name| root.join(name));
        fs::create_dir(&person).unwrap();
        fs::create_dir(&other).unwrap();
        let rule = |folder: &Path| format!("Read(/{}/**)", folder.display());

        // A rule with `..` in it would match nothing, so there is none.
        assert_eq!(rules(&other.join("../person")).unwrap(), [rule(&person)]);
        // Through a link, both spellings are denied.
        let link = root.join("link");
        symlink(&person, &link).unwrap();
        assert_eq!(rules(&link).unwrap(), [rule(&person), rule(&link)]);
    }

    #[test]
    fn a_folder_that_no_rule_can_surely_deny_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let said = |folder: &Path| rules(folder).unwrap_err().to_string();
        assert!(said(&dir.path().join("none")).contains("was not found"));
        let file = dir.path().join("file");
        fs::write(&file, "x").unwrap();
        assert!(said(&file).contains("not a folder"));
        for name in [
            "a[1]", "a*", "a?", "a{b}", "a)", "a(", "!a", "a\\b", "a${HOME}", "a\nb",
        ] {
            let folder = dir.path().join(name);
            fs::create_dir(&folder).unwrap();
            assert!(rules(&folder).is_err(), "{name:?}");
        }
        // A link with a plain name to such a folder, and the other way round.
        let link = dir.path().join("plain");
        symlink(dir.path().join("a*"), &link).unwrap();
        assert!(rules(&link).is_err());
        fs::create_dir(dir.path().join("real")).unwrap();
        let odd = dir.path().join("b[");
        symlink(dir.path().join("real"), &odd).unwrap();
        assert!(rules(&odd).is_err());
    }

    /// The agent's folder goes into settings and into a command line.
    #[test]
    fn an_agent_folder_that_a_setting_would_change_is_refused() {
        for folder in ["/a/${HOME}", "/a/x\ny"] {
            let args = setup(&["--agent-identity-dir", folder]);
            assert!(printed(&args).is_err(), "{folder:?}");
        }
        // What a shell would read is inside quotes.
        let args = setup(&["--agent-identity-dir", "/a/$(x);y `z`"]);
        let [_, servers] = blocks(&printed(&args).unwrap());
        let helper = servers["mcpServers"]["hades"]["headersHelper"]
            .as_str()
            .unwrap();
        assert!(
            helper.ends_with(" '/a/$(x);y `z`/client.token'"),
            "{helper}"
        );
    }

    #[test]
    fn an_endpoint_that_claude_code_would_fill_in_is_refused() {
        let args = setup(&["--mcp-endpoint", "https://backend.example/${TOKEN}"]);
        assert!(printed(&args).is_err());
    }

    #[test]
    fn a_bad_name_or_a_plain_http_address_is_refused() {
        let long = "n".repeat(65);
        for name in ["", "a b", "a__b", ".*", long.as_str()] {
            assert!(printed(&setup(&["--server-name", name])).is_err(), "{name}");
        }
        for address in [
            "http://backend.example/mcp",
            "backend.example",
            "https://",
            "https://marker@backend.example/mcp",
            "https://backend.example/mcp marker",
        ] {
            let args = setup(&["--mcp-endpoint", address]);
            let error = printed(&args).unwrap_err().to_string();
            assert!(!error.contains("marker"), "{error}");
        }
    }

    #[test]
    fn a_program_that_is_not_on_the_path_is_said() {
        let dir = tempfile::tempdir().unwrap();
        let said = || {
            let mut err = Vec::new();
            warn_off_path(Some(dir.path().as_os_str()), &mut err).unwrap();
            String::from_utf8(err).unwrap()
        };
        assert_eq!(said(), format!("{NOT_ON_PATH}\n"));
        let program = dir.path().join("hades-viewer");
        fs::write(&program, "").unwrap();
        fs::set_permissions(&program, Permissions::from_mode(0o755)).unwrap();
        assert_eq!(said(), "");
    }

    #[test]
    fn a_second_write_says_that_hooks_are_off() {
        let home = Home::with(r#"{"disableAllHooks": true}"#);
        home.write("hades", b"yes\n").unwrap();
        let said = home.write("hades", b"").unwrap();
        assert!(said.contains("already") && said.contains(ALL_OFF), "{said}");
    }

    #[test]
    fn a_group_that_cannot_be_given_stops_only_where_the_mode_needs_it() {
        let home = Home::empty();
        // Group 0 is not one of an ordinary user's groups. As root it can be
        // given, and then both succeed.
        let like = |mode| Current {
            bytes: Vec::new(),
            mode,
            group: 0,
        };
        let path = |name: &str| home.folder.path().join(name);
        save_new(&path("closed"), b"x", Some(&like(0o600))).unwrap();
        let open = save_new(&path("open"), b"x", Some(&like(0o640)));
        match open {
            Ok(()) => assert_eq!(fs::metadata(path("open")).unwrap().gid(), 0),
            Err(_) => assert!(!path("open").exists()),
        }
    }

    #[test]
    fn no_file_is_made_in_another_users_folder() {
        let home = Home::empty();
        assert!(own_folder(&home.settings, own_uid()).is_ok());
        let error = own_folder(&home.settings, own_uid().wrapping_add(1)).unwrap_err();
        assert!(error.to_string().contains("another user"), "{error}");
    }

    #[test]
    fn the_result_holds_the_four_hooks_once() {
        for (name, old) in FILES {
            let home = Home::with(old);
            home.write("hades", b"yes\n").unwrap();
            let new = value(home.bytes());
            for (event, group) in hook_groups("hades") {
                let groups = new["hooks"][event].as_array().unwrap();
                assert_eq!(
                    groups.iter().filter(|found| **found == group).count(),
                    1,
                    "{name}: {event}"
                );
            }

            let before = home.everything();
            let said = home.write("hades", b"yes\n").unwrap();
            assert_eq!(said.lines().count(), 1, "{name}: {said}");
            assert!(!said.contains("Type yes"), "{name}: {said}");
            assert_eq!(home.everything(), before, "{name}");
        }
    }

    #[test]
    fn the_file_is_made_when_it_is_missing() {
        let home = Home::empty();
        let said = home.write("hades", b"yes\n").unwrap();
        let mode = fs::metadata(&home.settings).unwrap().mode() & 0o7777;
        assert_eq!(mode, 0o600);
        assert_eq!(home.everything().len(), 1, "no backup and no other file");
        let wanted: serde_json::Map<_, _> = hook_groups("hades")
            .into_iter()
            .map(|(event, group)| (event.to_owned(), json!([group])))
            .collect();
        assert_eq!(value(home.bytes()), json!({ "hooks": wanted }));
        assert!(!said.contains("backup"), "{said}");

        let settings = home.folder.path().join("none").join("settings.json");
        let error = write(&settings, "hades", &mut &b"yes\n"[..], &mut Vec::new()).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "Claude Code has no settings folder at {}. Start Claude Code once, then try again.",
                settings.parent().unwrap().display()
            )
        );
        assert_eq!(home.everything().len(), 1);
    }

    #[test]
    fn nothing_is_written_without_a_yes() {
        let long = [b"yes".as_slice(), &[b' '; 80], b"no\n"].concat();
        for typed in [
            b"no\n".as_slice(),
            b"y\n",
            b"\n",
            b"",
            b"YES\n",
            b"yes please\n",
            b"\xff\n",
            &long,
        ] {
            let home = Home::with(FILES[0].1);
            let before = home.everything();
            let said = home.write("hades", typed).unwrap();
            assert!(said.ends_with("Nothing was changed.\n"), "{said}");
            assert_eq!(home.everything(), before);

            home.write("hades", b"yes\n").unwrap();
            let before = home.everything();
            let said = home.undo("hades", typed).unwrap();
            assert!(said.ends_with("Nothing was changed.\n"), "{said}");
            assert_eq!(home.everything(), before);
        }
    }

    #[test]
    fn the_change_is_shown_before_the_question() {
        let home = Home::with(r#"{"env":{"TOKEN":"marker"},"disableAllHooks":true}"#);
        let said = home.write("hades", b"no\n").unwrap();
        let (shown, _) = said.split_once("Write this change? Type yes:").unwrap();
        assert!(!shown.contains("yes"), "{shown}");
        assert!(shown.contains(home.settings.to_str().unwrap()), "{shown}");
        assert!(shown.contains("settings.json.hades-viewer-"), "{shown}");
        for (event, _) in hook_groups("hades") {
            assert!(shown.contains(&format!("+ hooks.{event}: ")), "{shown}");
        }
        assert!(
            shown.contains(
                "This file turns all hooks off, so the pairing does nothing until that changes."
            ),
            "{shown}"
        );
        assert!(!said.contains("marker") && !said.contains("TOKEN"));

        home.write("hades", b"yes\n").unwrap();
        let said = home.undo("hades", b"no\n").unwrap();
        let (shown, _) = said.split_once("Write this change? Type yes:").unwrap();
        assert!(shown.contains(home.settings.to_str().unwrap()), "{shown}");
        for (event, _) in hook_groups("hades") {
            assert!(shown.contains(&format!("- hooks.{event}: ")), "{shown}");
        }
    }

    #[test]
    fn the_backup_holds_the_old_bytes_and_mode() {
        for mode in [0o600, 0o640] {
            let old = r#"{"env": {"TOKEN": "marker"}}"#;
            let home = Home::with(old);
            fs::set_permissions(&home.settings, Permissions::from_mode(mode)).unwrap();
            home.write("hades", b"yes\n").unwrap();
            home.undo("hades", b"yes\n").unwrap();
            assert_eq!(home.backups().len(), 1, "an undo makes no backup");
            home.write("hades", b"yes\n").unwrap();
            assert_eq!(home.backups().len(), 2);
            for backup in home.backups() {
                assert_eq!(fs::read(&backup).unwrap(), old.as_bytes());
                assert_eq!(fs::metadata(&backup).unwrap().mode() & 0o7777, mode);
            }
            assert_eq!(fs::metadata(&home.settings).unwrap().mode() & 0o7777, mode);
            assert_eq!(home.everything().len(), 3, "no temporary file is left");
        }
    }

    #[test]
    fn backups_of_one_second_get_a_number() {
        let home = Home::empty();
        let mut names = Vec::new();
        for n in 1..=9 {
            fs::write(&home.settings, format!("{n}")).unwrap();
            let current = read_settings(&home.settings).unwrap().unwrap();
            let made = make_backup(&home.settings, "20261224T180311Z", &current).unwrap();
            assert_eq!(newest_backup(&home.settings).as_ref(), Some(&made));
            names.push(made.file_name().unwrap().to_str().unwrap().to_owned());
        }
        assert_eq!(names[0], "settings.json.hades-viewer-20261224T180311Z");
        assert_eq!(names[1], "settings.json.hades-viewer-20261224T180311Z-2");
        assert_eq!(names[8], "settings.json.hades-viewer-20261224T180311Z-9");

        let before = home.everything();
        let current = read_settings(&home.settings).unwrap().unwrap();
        make_backup(&home.settings, "20261224T180311Z", &current).unwrap_err();
        assert_eq!(home.everything(), before);
        for (n, name) in (1..).zip(&names) {
            assert_eq!(
                fs::read(home.folder.path().join(name)).unwrap(),
                format!("{n}").as_bytes()
            );
        }
    }

    #[test]
    fn a_link_is_refused() {
        let elsewhere = Home::with("{}");
        let home = Home::empty();
        symlink(&elsewhere.settings, &home.settings).unwrap();
        for error in [
            home.write("hades", b"yes\n").unwrap_err(),
            home.undo("hades", b"yes\n").unwrap_err(),
        ] {
            assert!(
                error.starts_with(&format!(
                    "{} is a link. Its target is managed somewhere else, so this command does not write it.",
                    home.settings.display()
                )),
                "{error}"
            );
            assert!(error.contains("`hades-viewer claude-setup`"), "{error}");
        }
        assert_eq!(fs::read_link(&home.settings).unwrap(), elsewhere.settings);
        assert_eq!(elsewhere.bytes(), b"{}");
        assert_eq!(home.everything().len(), 1);

        // One that leads nowhere is no missing file.
        fs::remove_file(&elsewhere.settings).unwrap();
        let error = home.write("hades", b"yes\n").unwrap_err();
        assert!(error.contains("is a link."), "{error}");
        assert_eq!(elsewhere.everything().len(), 0);
    }

    #[test]
    fn a_link_to_the_folder_is_followed() {
        let home = Home::with("{}");
        let outside = tempfile::tempdir().unwrap();
        let folder = outside.path().join("claude");
        symlink(home.folder.path(), &folder).unwrap();
        let mut out = Vec::new();
        write(
            &folder.join("settings.json"),
            "hades",
            &mut &b"yes\n"[..],
            &mut out,
        )
        .unwrap();
        assert!(String::from_utf8(home.bytes()).unwrap() == added("{}", "hades"));
    }

    #[test]
    fn what_is_no_settings_file_is_refused() {
        let home = Home::empty();
        fs::create_dir(&home.settings).unwrap();
        let error = home.write("hades", b"yes\n").unwrap_err();
        assert!(
            error.starts_with(&format!(
                "{} is not a settings file this command can write: it is not a regular file",
                home.settings.display()
            )),
            "{error}"
        );

        let large = format!("{{}}{}", " ".repeat(MAX_BYTES));
        let home = Home::with(&large);
        let error = home.write("hades", b"yes\n").unwrap_err();
        assert!(error.contains("it is larger than 1 MiB"), "{error}");
        assert!(home.bytes() == large.as_bytes());

        // One that only the hooks would make too large for an undo.
        let home = Home::with(&large[..MAX_BYTES]);
        let error = home.write("hades", b"yes\n").unwrap_err();
        assert!(error.contains("larger than 1 MiB"), "{error}");
        assert_eq!(home.everything().len(), 1);

        let home = Home::with("{}");
        let found = fs::metadata(&home.settings).unwrap();
        assert!(not_writable(&found, found.uid()).is_none());
        assert_eq!(
            not_writable(&found, found.uid() + 1),
            Some(Refusal::NotWritable("it belongs to another user"))
        );
    }

    #[test]
    fn a_broken_file_is_refused() {
        for (text, line, column) in [
            (b"{".as_slice(), 1, 1),
            (b"", 1, 1),
            (b"{\n  // marker\n}", 2, 3),
            (b"{\n  \"marker\": 1,\n}", 3, 1),
            (b"\n [\"marker\"]", 2, 2),
            (b"{\n \"marker\xff\": 1}", 2, 9),
            (b"{} marker", 1, 4),
        ] {
            let home = Home::with(text);
            for error in [
                home.write("hades", b"yes\n").unwrap_err(),
                home.undo("hades", b"yes\n").unwrap_err(),
            ] {
                assert!(
                    error.starts_with(&format!(
                        "{} is not valid JSON at line {line}, column {column}. Nothing was changed.",
                        home.settings.display()
                    )),
                    "{error}"
                );
                assert!(!error.contains("marker"), "{error}");
            }
            assert_eq!(home.bytes(), text);
            assert_eq!(home.everything().len(), 1);
        }
    }

    #[test]
    fn an_unknown_form_is_refused() {
        for (text, place) in [
            (r#"{"hooks": []}"#, "hooks (line 1, column 11)"),
            (
                r#"{"hooks": {"SessionStart": {}}}"#,
                "hooks.SessionStart (line 1, column 28)",
            ),
            (r#"{"hooks": {"Marker": 1}}"#, "line 1, column 22"),
            (r#"{"hooks": {}, "hooks": {}}"#, "hooks (line 1, column 24)"),
            (
                r#"{"hooks": {}, "hook\u0073": {}}"#,
                "hooks (line 1, column 29)",
            ),
            (
                r#"{"hooks": {"SessionEnd": [], "SessionEnd": []}}"#,
                "hooks.SessionEnd (line 1, column 44)",
            ),
            (r#"{"marker": 1, "marker": 2}"#, "line 1, column 25"),
            (
                r#"{"hooks": {"SessionEnd": ["marker"]}}"#,
                "hooks.SessionEnd (line 1, column 27)",
            ),
            (
                r#"{"hooks": {"SessionEnd": [{"hooks": [], "hooks": []}]}}"#,
                "hooks.SessionEnd (line 1, column 50)",
            ),
        ] {
            let home = Home::with(text);
            for error in [
                home.write("hades", b"yes\n").unwrap_err(),
                home.undo("hades", b"yes\n").unwrap_err(),
            ] {
                assert!(
                    error.starts_with(&format!(
                        "{} has a form this command does not know at {place}. Nothing was changed.",
                        home.settings.display()
                    )),
                    "{error}"
                );
                assert!(!error.to_lowercase().contains("marker"), "{error}");
            }
            assert_eq!(home.bytes(), text.as_bytes());
            assert_eq!(home.everything().len(), 1);
        }
    }

    #[test]
    fn our_command_beside_another_is_refused() {
        let mixed = json!({"hooks": {"SessionStart": [
            {"hooks": [handler(HOOK_COMMAND), handler("marker")]}
        ]}});
        let home = Home::with(mixed.to_string());
        for error in [
            home.write("hades", b"yes\n").unwrap_err(),
            home.undo("hades", b"yes\n").unwrap_err(),
        ] {
            assert!(error.starts_with("hooks.SessionStart (line 1, column "));
            assert!(
                error.contains(") holds the HADES hook beside another hook. Edit it by hand."),
                "{error}"
            );
            assert!(!error.contains("marker"), "{error}");
        }
        assert_eq!(home.everything().len(), 1);
    }

    #[test]
    fn a_file_that_changed_in_between_is_not_overwritten() {
        let home = Home::with("{}");
        let mut answer = meanwhile(|| fs::write(&home.settings, r#"{"theirs": 1}"#).unwrap());
        let error = write(&home.settings, "hades", &mut answer, &mut Vec::new()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "The settings file changed while this ran. Nothing was written."
        );
        assert_eq!(home.bytes(), br#"{"theirs": 1}"#);
        assert_eq!(home.everything().len(), 1, "no backup, no temporary file");

        let home = Home::with(added("{}", "hades"));
        let mut answer = meanwhile(|| fs::write(&home.settings, r#"{"theirs": 1}"#).unwrap());
        undo(&home.settings, "hades", &mut answer, &mut Vec::new()).unwrap_err();
        assert_eq!(home.bytes(), br#"{"theirs": 1}"#);
        assert_eq!(home.everything().len(), 1);
    }

    /// The second look, for a change after the backup was made.
    #[test]
    fn a_change_right_before_the_rename_is_seen() {
        let home = Home::with("{}");
        let before = read_settings(&home.settings).unwrap().unwrap();
        fs::write(&home.settings, r#"{"theirs": 1}"#).unwrap();
        let error = put_in_place(&home.settings, Some(&before), b"ours").unwrap_err();
        assert_eq!(error.to_string(), CHANGED);
        assert_eq!(home.bytes(), br#"{"theirs": 1}"#);
        assert_eq!(home.everything().len(), 1, "no temporary file is left");

        // The same bytes, now through a link.
        let elsewhere = Home::with("{}");
        fs::remove_file(&home.settings).unwrap();
        symlink(&elsewhere.settings, &home.settings).unwrap();
        let error = put_in_place(&home.settings, Some(&before), b"ours").unwrap_err();
        assert!(error.to_string().contains("is a link."), "{error}");
        assert_eq!(elsewhere.bytes(), b"{}");
        assert_eq!(home.everything().len(), 1);

        fs::remove_file(&home.settings).unwrap();
        put_in_place(&home.settings, Some(&before), b"ours").unwrap_err();
        assert_eq!(home.everything().len(), 0, "a deleted file stays deleted");
    }

    #[test]
    fn a_file_that_appeared_is_not_overwritten() {
        let home = Home::empty();
        let mut answer = meanwhile(|| fs::write(&home.settings, "theirs").unwrap());
        let error = write(&home.settings, "hades", &mut answer, &mut Vec::new()).unwrap_err();
        assert_eq!(error.to_string(), CHANGED);
        assert_eq!(home.bytes(), b"theirs");
        assert_eq!(home.everything().len(), 1);

        // After the first look, only the hard link stands in the way.
        let error = put_in_place(&home.settings, None, b"ours").unwrap_err();
        assert_eq!(error.to_string(), CHANGED);
        assert_eq!(home.bytes(), b"theirs");
        assert_eq!(home.everything().len(), 1);
    }

    #[test]
    fn undo_gives_the_old_bytes_back() {
        for (name, old) in FILES {
            let home = Home::with(old);
            home.write("hades", b"yes\n").unwrap();
            assert!(home.bytes() != old.as_bytes(), "{name}");
            home.undo("hades", b"yes\n").unwrap();
            assert_eq!(String::from_utf8(home.bytes()).unwrap(), old, "{name}");
            assert_eq!(home.everything().len(), 2, "{name}: the file, the backup");
        }
    }

    #[test]
    fn undo_after_another_edit_takes_out_only_our_hooks() {
        for (name, old) in FILES {
            let home = Home::with(old);
            home.write("hades", b"yes\n").unwrap();
            let edited = String::from_utf8(home.bytes()).unwrap() + "\n \n";
            fs::write(&home.settings, &edited).unwrap();
            home.undo("hades", b"yes\n").unwrap();
            let left = String::from_utf8(home.bytes()).unwrap();
            assert!(!left.contains(HOOK_COMMAND), "{name}");
            assert!(left.ends_with("\n \n"), "{name}: the edit stays");
            assert_eq!(theirs(old), theirs(&left), "{name}");
        }
    }

    /// Undo always ends without our hooks, so a backup that was made when an
    /// old server name was replaced does not come back.
    #[test]
    fn undo_does_not_bring_our_older_hooks_back() {
        let old = "{\n  \"z\": 1\n}\n";
        let home = Home::with(added(old, "hades"));
        home.write("library", b"yes\n").unwrap();
        assert_eq!(home.backups().len(), 1);
        home.undo("library", b"yes\n").unwrap();
        assert_eq!(home.bytes(), old.as_bytes());
    }

    #[test]
    fn undo_with_nothing_to_undo_says_so() {
        for home in [Home::empty(), Home::with(FILES[6].1)] {
            let before = home.everything();
            assert_eq!(
                home.undo("hades", b"yes\n").unwrap(),
                "There is nothing to undo.\n"
            );
            assert_eq!(home.everything(), before);
        }
    }

    #[test]
    fn without_a_terminal_nothing_happens() {
        for run in [run_write, run_undo] {
            for text in ["{}", &added("{}", "library")] {
                let home = Home::with(text);
                let before = home.everything();
                let mut out = Vec::new();
                let error =
                    run(&home.settings, "hades", false, &mut &b"yes\n"[..], &mut out).unwrap_err();
                assert!(error.to_string().contains("not a terminal"), "{error}");
                assert!(out.is_empty());
                assert_eq!(home.everything(), before);
            }
        }
        let home = Home::with("{}");
        let mut out = Vec::new();
        run_write(&home.settings, "hades", true, &mut &b"yes\n"[..], &mut out).unwrap();
        assert!(home.bytes() != b"{}");
        run_undo(&home.settings, "hades", true, &mut &b"yes\n"[..], &mut out).unwrap();
        assert_eq!(home.bytes(), b"{}");
    }

    #[test]
    fn the_path_follows_the_two_variables() {
        let path = |config: Option<&str>, home: Option<&str>| {
            settings_path(config.map(OsStr::new), home.map(OsStr::new)).ok()
        };
        let made = |text: &str| Some(PathBuf::from(text));
        assert_eq!(
            path(Some("/made/up"), Some("/home/x")),
            made("/made/up/settings.json")
        );
        assert_eq!(
            path(None, Some("/home/x")),
            made("/home/x/.claude/settings.json")
        );
        assert_eq!(path(Some("made/up"), Some("/home/x")), None);
        assert_eq!(path(Some(""), Some("/home/x")), None);
        assert_eq!(path(None, Some("x")), None);
        assert_eq!(path(None, None), None);
    }
}

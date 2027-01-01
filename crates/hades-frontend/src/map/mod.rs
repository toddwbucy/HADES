//! The home folder mapper (g13 step 1): a mode of the front end that turns the
//! user's home folder into map entries, and sends the files that the person chose
//! (g13 step 2).
//!
//! A map pass sends names, sizes, times, device and inode numbers. For its content it
//! opens the ignore files, the settings file and git's configuration files, because
//! those decide what leaves the machine, and a new file of the size of one that was
//! read and is missing, to compare their hashes here (g13 step 3). Only `upload.rs` sends what is in a file, and only through the gate of `open.rs`.

mod choose;
pub(crate) mod diff;
pub(crate) mod forget;
pub(crate) mod ingest;
#[cfg(test)]
pub(crate) mod model;
mod open;
pub(crate) mod report;
mod rules;
pub(crate) mod run;
pub(crate) mod settings;
pub(crate) mod upload;
pub(crate) mod walk;
pub(crate) mod wire;

use std::cell::Cell;
use std::ffi::OsStr;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind, IsTerminal, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::json;

use crate::EndpointArgs;
use crate::mcp_client::{McpClient, check_folder, effective_user, load_identity};
use report::Source;
pub(crate) use run::read_whole_map;
use settings::{Settings, load_settings};

/// The options of `hades-viewer map`. None of them takes a token or a key.
///
/// They are global, so that each stands before or after a task (g13 step 2).
#[derive(clap::Args)]
pub struct MapArgs {
    #[command(subcommand)]
    task: Option<Task>,
    #[command(flatten)]
    pub(crate) endpoint: EndpointArgs,
    /// Folder to map (defaults to the home folder).
    #[arg(long, global = true)]
    root: Option<PathBuf>,
    /// Settings file with the lists private, closed, open, mapped and not_mapped (defaults to
    /// ~/.config/hades/map.yaml, which may be absent).
    #[arg(long, global = true)]
    settings: Option<PathBuf>,
    /// Show what a run would send, and change nothing. It still reads the
    /// stored map.
    #[arg(long, global = true)]
    pub dry_run: bool,
    /// Go on when the run takes more than half of the stored map off it.
    #[arg(long, global = true)]
    allow_large_removal: bool,
}

/// What `map` does in place of one pass over the home folder.
#[derive(clap::Subcommand)]
enum Task {
    /// Bring the map in step, and send the chosen files that the backend does not
    /// hold yet.
    ///
    /// The settings file is read again before each file, so a folder that became
    /// private is not sent. With --dry-run no file is opened.
    Upload,
    /// Bring the map in step, send the chosen files, and read them into the graph.
    ///
    /// The backend reads them in a job of its own, which goes on when this program
    /// ends. With --dry-run nothing is sent and no job starts.
    Ingest(IngestArgs),
    /// List the files that were read and are gone, or remove what was read of them.
    ///
    /// Gone is a file that was deleted, or moved or hidden to where the map does not
    /// look. Nothing is removed without --yes.
    Forget(ForgetArgs),
    /// Choose folders and files of the map to be read, or list the choices.
    ///
    /// It sends no file. A path goes to the endpoint as the key of its row, and
    /// never as text.
    Choose(ChooseArgs),
}

#[derive(clap::Args)]
struct IngestArgs {
    /// Read every chosen file again, also one that did not change.
    #[arg(long)]
    again: bool,
}

#[derive(clap::Args)]
struct ForgetArgs {
    /// Remove what is listed without it. That is permanent: only a backup made before can
    /// bring it back.
    #[arg(long)]
    yes: bool,
    /// Also remove what a person or an agent has made a link to.
    #[arg(long)]
    with_links: bool,
    /// Also take files that are still there and that no choice covers any more.
    #[arg(long)]
    not_chosen: bool,
}

#[derive(clap::Args)]
struct ChooseArgs {
    /// Folders or files of the mapped folder. With none, the choices are listed.
    paths: Vec<PathBuf>,
    /// Take out what the paths cover, in place of choosing it.
    #[arg(long, requires = "paths")]
    exclude: bool,
    /// Only file names that match, such as '*.pdf'. It can be given more than once.
    #[arg(long = "pattern", value_name = "GLOB", requires = "paths")]
    patterns: Vec<String>,
    /// Take the choices off the paths.
    #[arg(long, requires = "paths", conflicts_with_all = ["exclude", "patterns"])]
    remove: bool,
}

/// Maps the home folder, or chooses in the map: one pass, and then it ends.
///
/// The person is told what is in force and what the walk met before the first
/// connection. The summary goes to stdout as one JSON object.
pub async fn command(args: MapArgs, home: Option<&OsStr>) -> anyhow::Result<()> {
    args.check()?;
    let (source, settings) = find_settings(args.settings.as_deref(), home)?;
    // `map forget` opens nothing in the folder, which can be gone with its files. It is
    // named then only to keep private paths out of a message.
    let root = match &args.task {
        Some(Task::Forget(_)) => named_root(args.root.as_deref(), home)?,
        _ => home_root(args.root.as_deref(), home)?,
    };
    let real = root.canonicalize().unwrap_or_else(|_| root.clone());
    // On every way out below, because an error can name a file that lies in a
    // private folder, or a folder with a name that is made for a terminal.
    let safe = |text: &str| {
        let roots = [root.as_path(), &real];
        let text = report::without_private(text, &roots, &settings);
        report::without_unmapped(&text, &roots, &settings)
    };
    let told = match &args.task {
        None | Some(Task::Upload | Task::Ingest(_)) => {
            mapped(&args, &source, &settings, home, &root, &safe).await
        }
        Some(Task::Forget(asked)) => forgotten(&args, asked, &safe).await,
        Some(Task::Choose(asked)) => chosen(&args, asked, &settings, &root).await,
    };
    told.map_err(|error| anyhow::anyhow!(report::plain(&safe(&format!("{error:#}")))))
}

impl MapArgs {
    /// Refuses options that contradict each other. Not left to clap: it does not see
    /// that a global option before the task and one of the task exclude each other.
    pub fn check(&self) -> anyhow::Result<()> {
        if let Some(Task::Forget(asked)) = &self.task {
            anyhow::ensure!(
                !(asked.yes && self.dry_run),
                "`map forget` takes --yes or --dry-run, and not both"
            );
            anyhow::ensure!(
                !self.allow_large_removal,
                "`map forget` takes no --allow-large-removal"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
impl MapArgs {
    /// The four options with a value, for the test of the command line.
    pub fn named(&self) -> [&str; 4] {
        fn path(path: &Option<PathBuf>) -> &str {
            path.as_ref().unwrap().to_str().unwrap()
        }
        [
            self.endpoint.mcp_endpoint.as_ref().unwrap(),
            path(&self.endpoint.identity_dir),
            path(&self.root),
            path(&self.settings),
        ]
    }
}

/// `map choose`. The answer goes to stdout, with the paths that the map holds.
async fn chosen(
    args: &MapArgs,
    asked: &ChooseArgs,
    settings: &Settings,
    root: &Path,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !args.dry_run && !args.allow_large_removal,
        "`map choose` takes no --dry-run and no --allow-large-removal"
    );
    let (endpoint, folder) = args.endpoint.named()?;
    let identity = load_identity(&absolute(folder)?)?;
    // As for a walk: an entry in doubt may be the folder that is chosen here.
    let real = root
        .canonicalize()
        .context("the mapped folder cannot be read")?;
    let marked = settings.check_folders(&real)?;
    let settings = &*settings.with_marked(&marked);
    let cwd = std::env::current_dir().context("the current folder cannot be read")?;
    let paths = asked.paths.iter().zip(1..).map(|(path, number)| {
        // The current folder is known by its real path, and a path can be typed
        // with the name that the root has.
        choose::names_below(root, &cwd, path)
            .or_else(|_| choose::names_below(&real, &cwd, path))
            .with_context(|| format!("path {number}"))
    });
    let paths = paths.collect::<anyhow::Result<Vec<_>>>()?;
    let client = McpClient::connect(endpoint, identity).await?;
    let asked = choose::Choosing {
        exclude: asked.exclude,
        patterns: asked.patterns.clone(),
        remove: asked.remove,
    };
    let reply = choose::choose(&client, settings, &paths, &asked).await?;
    println!("{}", serde_json::to_string(&reply)?);
    Ok(())
}

/// `map forget`. The files are named on stderr and on stdout, for the person's eyes: a
/// file that is gone can be told by its name alone.
async fn forgotten(
    args: &MapArgs,
    asked: &ForgetArgs,
    safe: &dyn Fn(&str) -> String,
) -> anyhow::Result<()> {
    let (endpoint, folder) = args.endpoint.named()?;
    let identity = load_identity(&absolute(folder)?)?;
    let client = McpClient::connect(endpoint, identity).await?;
    eprintln!("Database: {}.", report::plain(client.database()));
    let asked = forget::Asked {
        yes: asked.yes,
        with_links: asked.with_links,
        not_chosen: asked.not_chosen,
    };
    let mut summary = forget::Forgotten::default();
    let told = forget::forget(&client, asked, &mut summary).await;
    // Also when it stopped on the way: what is removed is named nowhere else.
    if told.is_ok() || summary.removed > 0 {
        for line in report::forgotten(&summary) {
            eprintln!("{}", safe(&line));
        }
    }
    told?;
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

async fn mapped(
    args: &MapArgs,
    source: &Source,
    settings: &Settings,
    home: Option<&OsStr>,
    root: &Path,
    safe: &dyn Fn(&str) -> String,
) -> anyhow::Result<()> {
    let started = walk::stamp(std::time::SystemTime::now());
    // Before the walk, so a missing token is told at once.
    let (endpoint, folder) = args.endpoint.named()?;
    let identity = load_identity(&absolute(folder)?)?;
    let walk = walk::walk(root, settings)?;
    for line in report::before_sending(source, settings, &walk) {
        eprintln!("{}", safe(&line));
    }
    if args.dry_run {
        let terminal = io::stderr().is_terminal();
        for line in report::folders(settings, &walk, terminal) {
            eprintln!("{line}");
        }
    }
    let client = McpClient::connect(endpoint, identity).await?;
    eprintln!("Database: {}.", report::plain(client.database()));
    let asked = run::Asked {
        dry_run: args.dry_run,
        allow_large_removal: args.allow_large_removal,
        tell: Some(|line| eprintln!("{line}")),
        no_more_than: None,
    };
    let summary = run::run(&client, &walk, settings, asked).await?;
    for line in report::kept(&summary) {
        eprintln!("{}", safe(&line));
    }
    for line in report::compared(&summary) {
        eprintln!("{line}");
    }
    if args.task.is_none() {
        println!("{}", serde_json::to_string(&summary)?);
        return Ok(());
    }
    // One for the whole run: what the upload read counts for the reading too.
    let has_read = Cell::new(matches!(source, Source::Read(_)));
    let from = (args.settings.as_deref(), home, &has_read);
    let (summary, told) = uploaded(&client, root, &walk, from, summary).await;
    // Also when the run stopped: what it left until then is named nowhere else.
    for line in report::uploaded(&summary) {
        eprintln!("{}", safe(&line));
    }
    // A read starts only after an upload that came to its end. One that stopped for a
    // full disk or a full folder would leave the job without the files it is for.
    told?;
    let left = summary.left();
    let Some(Task::Ingest(asked)) = &args.task else {
        println!("{}", serde_json::to_string(&summary)?);
        anyhow::ensure!(
            left == 0,
            "the run finished, and {left} of the chosen files were not sent"
        );
        return Ok(());
    };
    let again = asked.again.then_some(started.as_str());
    if args.dry_run {
        let counts = ingest::would_read(&client, again).await?;
        for line in report::would_read(&counts) {
            eprintln!("{line}");
        }
        println!("{}", json!({"upload": summary, "would_read": counts}));
        return Ok(());
    }
    let mut read = ingest::ReadSummary::default();
    let told = ingest::read(
        &client,
        again,
        &|line| eprintln!("{line}"),
        &|_| {},
        &mut read,
    )
    .await;
    let now = || settings_now(from.0, from.1, from.2);
    // Without their places the files are still told by their keys.
    if let Err(error) = ingest::name_the_failed(&client, root, &walk, &now, &mut read).await {
        let why = report::plain(&safe(&format!("{error:#}")));
        eprintln!("The files that were not read are told by their keys: {why}");
    }
    for line in report::read(&read) {
        eprintln!("{}", safe(&line));
    }
    told?;
    println!("{}", json!({"upload": summary, "read": read}));
    anyhow::ensure!(
        left == 0 && read.is_whole(),
        "the run finished. Of the chosen files, {left} were not sent, {} could not be read and \
         {} still wait",
        read.failed_total,
        read.left
    );
    Ok(())
}

/// The upload after a map pass. With it come the flag, the home folder and whether this
/// run has read a settings file: the settings are read again as the run goes on.
async fn uploaded<B: run::MapBackend>(
    backend: &B,
    root: &Path,
    walk: &walk::Walk,
    (flag, home, has_read): (Option<&Path>, Option<&OsStr>, &Cell<bool>),
    map: run::Summary,
) -> (upload::UploadSummary, anyhow::Result<()>) {
    let now = || settings_now(flag, home, has_read);
    let mut summary = upload::UploadSummary::after(map);
    let told = upload::upload(backend, root, walk, &now, &mut summary).await;
    (summary, told)
}

/// The settings as they are now. `read` says whether this run has read a settings
/// file before, at its start or since.
///
/// A file that is gone now can be one that is being replaced, and "no file" would
/// send with nothing private. So that stops the run, where before the first read
/// it is a first run.
pub(crate) fn settings_now(
    flag: Option<&Path>,
    home: Option<&OsStr>,
    read: &Cell<bool>,
) -> anyhow::Result<Settings> {
    let (source, settings) = find_settings(flag, home)?;
    match source {
        Source::Read(_) => read.set(true),
        Source::Absent(_) => anyhow::ensure!(
            !read.get(),
            "the settings file went away while the run went on"
        ),
    }
    Ok(settings)
}

/// The path from `/` that a person's path stands for, with its links followed as
/// far as it exists. A message shows it, and only a whole path can be seen to lie
/// in a private folder ([`report::without_private`]).
pub(crate) fn absolute(path: &Path) -> anyhow::Result<PathBuf> {
    let path = std::path::absolute(path).context("the current folder cannot be read")?;
    for above in path.ancestors() {
        if let (Ok(real), Ok(rest)) = (above.canonicalize(), path.strip_prefix(above)) {
            // Joined with nothing, a path would end in a slash.
            return Ok(match rest.as_os_str().is_empty() {
                true => real,
                false => real.join(rest),
            });
        }
    }
    Ok(path)
}

/// The settings that are in force, and where they came from.
///
/// Only the default place may be empty. Whatever is there is read or stops the
/// run, a link that leads nowhere among it.
pub(crate) fn find_settings(
    flag: Option<&Path>,
    home: Option<&OsStr>,
) -> anyhow::Result<(Source, Settings)> {
    if let Some(path) = flag {
        // Before its links are resolved.
        check_way(path)?;
        let path = absolute(path)?;
        let settings = load_settings(Some(&path))?;
        return Ok((Source::Read(path), settings));
    }
    let home = home.filter(|home| !home.is_empty()).context(
        "HOME is not set, so the settings file cannot be found. Name it with --settings",
    )?;
    let path = Path::new(home).join(".config/hades/map.yaml");
    check_way(&path)?;
    match path.symlink_metadata() {
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            Ok((Source::Absent(path), Settings::default()))
        }
        _ => {
            let settings = load_settings(Some(&path))?;
            Ok((Source::Read(path), settings))
        }
    }
}

/// Makes sure that each private and closed entry names a folder that is there. One that
/// names none hides nothing (g16).
pub(crate) fn check_marked(settings: &Settings, root: &Path) -> anyhow::Result<()> {
    let real = root
        .canonicalize()
        .context("the home folder cannot be read")?;
    settings.check_private_and_closed(&real).map(|_| ())
}

/// Refuses the way to the settings file when others can write the folder that the
/// file is in, or one that holds a link on the way. They could take the file away,
/// which looks like a first run, or put an older one there.
///
/// Links are followed one by one, as the system does. A folder that is not there
/// holds no file, but a link that leads nowhere is refused: what it stands for may
/// only be missing now.
///
/// The limit of this check: other folders on the way are not looked at, and who
/// can write one of them can rename what is in it.
fn check_way(file: &Path) -> anyhow::Result<()> {
    let file = std::path::absolute(file).context("the current folder cannot be read")?;
    let parts = |path: &Path| -> Vec<PathBuf> {
        let parts = path.components().rev();
        parts.map(|part| PathBuf::from(part.as_os_str())).collect()
    };
    let mut left = parts(&file);
    let mut at = PathBuf::new();
    while let Some(part) = left.pop() {
        if part.as_os_str() == ".." {
            at.pop();
            continue;
        }
        // The root replaces what is before it.
        let next = at.join(part);
        let meta = next.symlink_metadata();
        let is_link = meta.as_ref().is_ok_and(Metadata::is_symlink);
        if is_link || left.is_empty() {
            check_folder(&at, effective_user()).context("a folder on the way to the settings")?;
        }
        let unread = || format!("the settings: {} cannot be read", next.display());
        match meta {
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error).with_context(unread),
            Ok(_) if is_link => {
                next.metadata().with_context(unread)?;
                left.extend(parts(&next.read_link().with_context(unread)?));
            }
            Ok(_) => at = next,
        }
    }
    Ok(())
}

/// Folder names that are closed wherever they are: the ingest walker's list,
/// so the map and an ingest of one tree skip the same folders.
///
/// A copy, because this crate depends on no other HADES crate (g9). Both crates
/// test their list against `hades-core/testdata/ingest/skip_dirs.json`.
pub const SKIP_DIRS: &[&str] = &[
    "__pycache__",
    "node_modules",
    "target",
    "venv",
    "dist",
    "build",
];

/// The most that is read of one file: the settings, git's configuration, or an
/// ignore file.
const MAX_READ: u64 = 1024 * 1024;

/// Reads a file that the user's own configuration names. `None` when there is
/// none.
///
/// A link is followed, because the user chose the path. O_NONBLOCK: a pipe
/// opens at once instead of waiting for a writer, and [`read_capped`] then
/// refuses it. `check` sees the open file's owner and mode.
fn read_configured(
    path: &Path,
    check: impl FnOnce(&Metadata) -> anyhow::Result<()>,
) -> anyhow::Result<Option<Vec<u8>>> {
    let opened = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path);
    let bytes = match opened {
        // On the open file, so the one that is read is the one that was checked.
        Ok(file) => file
            .metadata()
            .map_err(anyhow::Error::from)
            .and_then(|meta| check(&meta))
            .and_then(|()| Ok(read_capped(file)?)),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Ok(None);
        }
        Err(error) => Err(error.into()),
    };
    bytes
        .map(Some)
        .with_context(|| format!("{} cannot be read", path.display()))
}

/// Type and size are taken from the open file, so nothing can be put in its
/// place in between.
///
/// Its own two refusals are `InvalidInput` for what is no regular file and
/// `FileTooLarge`. They carry no error number, where one of the system does.
fn read_capped(file: File) -> io::Result<Vec<u8>> {
    if !file.metadata()?.is_file() {
        let error = "it is not a regular file";
        return Err(io::Error::new(ErrorKind::InvalidInput, error));
    }
    let mut bytes = Vec::new();
    file.take(MAX_READ + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_READ {
        let error = format!("it is longer than {MAX_READ} bytes, the most that is read");
        return Err(io::Error::new(ErrorKind::FileTooLarge, error));
    }
    Ok(bytes)
}

/// The folder the map stands for: the one the flag names, or else the value of
/// `HOME` that the caller passes in. g10's viewer calls this to find a file on
/// disk.
pub fn home_root(flag: Option<&Path>, home_env: Option<&OsStr>) -> anyhow::Result<PathBuf> {
    let root = named_root(flag, home_env)?;
    if flag.is_some() {
        anyhow::ensure!(root.is_dir(), "{} is not a folder", root.display());
    } else {
        // Its value is not repeated: the user did not type it.
        anyhow::ensure!(root.is_dir(), "HOME does not name a folder");
    }
    Ok(root)
}

/// [`home_root`], also when there is no such folder.
pub(crate) fn named_root(flag: Option<&Path>, home_env: Option<&OsStr>) -> anyhow::Result<PathBuf> {
    flag.map(Path::as_os_str)
        .or(home_env.filter(|home| !home.is_empty()))
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("HOME is not set, and no folder was named to map"))
}

/// What the tests of this module's files share.
#[cfg(test)]
pub(crate) mod testing {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    /// Takes every right off a path, and puts the mode back on drop, so a
    /// failed assertion leaves nothing that cannot be deleted.
    pub struct Locked(PathBuf, u32);

    impl Locked {
        pub fn new(path: PathBuf) -> Self {
            Self::with(path, 0o000)
        }

        /// The same with the rights that `left` names.
        pub fn with(path: PathBuf, left: u32) -> Self {
            let mode = std::fs::metadata(&path).unwrap().mode();
            std::fs::set_permissions(&path, PermissionsExt::from_mode(left)).unwrap();
            Self(path, mode)
        }
    }

    impl Drop for Locked {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, PermissionsExt::from_mode(self.1));
        }
    }

    /// Root reads a file of mode 000, so those tests prove nothing as root.
    pub fn is_superuser() -> bool {
        // SAFETY: geteuid takes no argument and cannot fail.
        unsafe { libc::geteuid() == 0 }
    }

    pub fn put(root: &Path, rel: &str, text: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    pub fn make_pipe(path: &Path) {
        let name = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a C string that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    }

    /// Runs `work` on a thread with a time limit: an open that waits for a
    /// writer never comes back, and must fail its test without holding up the
    /// others.
    pub fn in_time<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || send.send(work()));
        receive
            .recv_timeout(Duration::from_secs(5))
            .expect("it waits on the pipe")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `hades-core` compares its own list with the same file.
    #[test]
    fn the_skip_list_is_the_ingest_walkers() {
        let file = include_str!("../../../hades-core/testdata/ingest/skip_dirs.json");
        let walker: Vec<&str> = serde_json::from_str(file).unwrap();
        assert_eq!(SKIP_DIRS, walker);
    }

    /// Rows S6 and S7 of the review: what is in force is known to the person.
    #[test]
    fn the_default_settings_file_may_be_absent_and_nothing_else_may() {
        let dir = tempfile::tempdir().unwrap();
        let home = Some(dir.path().as_os_str());
        let path = dir.path().join(".config/hades/map.yaml");
        let (source, settings) = find_settings(None, home).unwrap();
        assert_eq!(source, Source::Absent(path.clone()));
        assert!(settings.private.is_empty());

        testing::put(dir.path(), ".config/hades/map.yaml", "private: [diary]\n");
        let (source, settings) = find_settings(None, home).unwrap();
        assert_eq!(source, Source::Read(path.clone()));
        assert_eq!(settings.private, ["diary"]);

        // The flag wins, and the file that it names must be there.
        testing::put(dir.path(), "other.yaml", "private: []\n");
        let other = dir.path().join("other.yaml");
        let (source, settings) = find_settings(Some(&other), home).unwrap();
        assert_eq!(source, Source::Read(other.canonicalize().unwrap()));
        assert!(settings.private.is_empty());
        assert!(find_settings(Some(&dir.path().join("missing")), home).is_err());

        // A link that leads nowhere is no absent file.
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink("nowhere", &path).unwrap();
        assert!(find_settings(None, home).is_err());
        assert!(find_settings(None, None).is_err());
        assert!(find_settings(None, Some(OsStr::new(""))).is_err());
    }

    #[test]
    fn a_settings_file_that_goes_away_during_a_run_stops_it() {
        let dir = tempfile::tempdir().unwrap();
        let home = Some(dir.path().as_os_str());
        let read = Cell::new(false);
        assert!(settings_now(None, home, &read).is_ok());

        testing::put(dir.path(), ".config/hades/map.yaml", "private: [diary]\n");
        // One that is written while the run goes on counts from then on.
        let now = settings_now(None, home, &read).unwrap();
        assert_eq!(now.private, ["diary"]);
        testing::put(dir.path(), ".config/hades/map.yaml", "private: [letters]\n");
        assert_eq!(
            settings_now(None, home, &read).unwrap().private,
            ["letters"]
        );
        // Half written, and then gone.
        testing::put(dir.path(), ".config/hades/map.yaml", "");
        assert!(settings_now(None, home, &read).is_err());
        std::fs::remove_file(dir.path().join(".config/hades/map.yaml")).unwrap();
        assert!(settings_now(None, home, &read).is_err());
    }

    /// The file on the disk is what counts, read again as the run goes on.
    #[tokio::test]
    async fn a_settings_file_that_changes_during_an_upload_is_obeyed() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("files");
        testing::put(&root, "Diary/x.md", "a secret");
        testing::put(&root, "Diary/y.md", "a secret");
        let file = "settings/map.yaml";
        testing::put(dir.path(), file, "private: []\n");
        let flag = dir.path().join(file);
        let (began, settings) = find_settings(Some(&flag), None).unwrap();
        for (written, ends) in [(Some("private: [Diary]\n"), true), (None, false)] {
            testing::put(dir.path(), file, "private: []\n");
            let backend = run::tests::InMemory::new();
            let map = run::tests::map_with(&backend, &root, &settings).await;
            backend.set_upload("Diary/x.md", "wanted");
            backend.set_upload("Diary/y.md", "wanted");
            let place = flag.clone();
            backend.on_put(move |_| match written {
                Some(text) => std::fs::write(&place, text).unwrap(),
                None => std::fs::remove_file(&place).unwrap(),
            });
            let walk = walk::walk_for_tests(&root, &settings).unwrap();
            let has_read = Cell::new(matches!(began, Source::Read(_)));
            let from = (Some(flag.as_path()), None, &has_read);
            let (summary, told) = uploaded(&backend, &root, &walk, from, map).await;
            assert_eq!(told.is_ok(), ends, "{told:?}");
            // One was sent before the file on the disk changed, and then none.
            assert_eq!((summary.sent.files, summary.withheld), (1, u64::from(ends)));
            assert_eq!(backend.puts.borrow().len(), 1);
        }
    }

    /// Absent, read, and absent again: the defaults would send what the file named
    /// private while it was there.
    #[tokio::test]
    async fn a_settings_file_that_came_and_went_during_an_upload_stops_it() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("files");
        let home = dir.path().join("home");
        std::fs::create_dir(&home).unwrap();
        for name in ["a/x.md", "b/x.md", "c/x.md"] {
            testing::put(&root, name, "text");
        }
        let (began, settings) = find_settings(None, Some(home.as_os_str())).unwrap();
        let backend = run::tests::InMemory::new();
        let map = run::tests::map_with(&backend, &root, &settings).await;
        for name in ["a/x.md", "b/x.md", "c/x.md"] {
            backend.set_upload(name, "wanted");
        }
        let (place, puts) = (home.clone(), Cell::new(0));
        backend.on_put(move |_| {
            puts.set(puts.get() + 1);
            match puts.get() {
                1 => testing::put(&place, ".config/hades/map.yaml", "private: []\n"),
                2 => std::fs::remove_file(place.join(".config/hades/map.yaml")).unwrap(),
                _ => {}
            }
        });
        let walk = walk::walk_for_tests(&root, &settings).unwrap();
        let has_read = Cell::new(matches!(began, Source::Read(_)));
        let from = (None, Some(home.as_os_str()), &has_read);
        let (summary, told) = uploaded(&backend, &root, &walk, from, map).await;
        let told = format!("{:#}", told.unwrap_err());
        assert!(told.contains("went away while the run went on"), "{told}");
        assert_eq!((summary.sent.files, backend.puts.borrow().len()), (2, 2));
    }

    /// Whoever can write the folder can take the settings file away, and "no file"
    /// would then map with nothing private.
    #[test]
    fn a_settings_folder_that_others_can_write_stops_the_run() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let home = Some(dir.path().as_os_str());
        let folder = dir.path().join(".config/hades");
        std::fs::create_dir_all(&folder).unwrap();
        let mode = |mode| std::fs::set_permissions(&folder, PermissionsExt::from_mode(mode));
        let file = folder.join("map.yaml");
        for present in [false, true] {
            if present {
                testing::put(&folder, "map.yaml", "private: []\n");
            }
            for flag in [None, present.then_some(file.as_path())] {
                mode(0o755).unwrap();
                assert!(find_settings(flag, home).is_ok());
                mode(0o775).unwrap();
                let error = format!("{:#}", find_settings(flag, home).unwrap_err());
                assert!(error.contains("writable by other users"), "{error}");
            }
        }
        // Not there yet is a normal first run, and a file in its place is not.
        mode(0o755).unwrap();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(find_settings(None, home).is_ok());
        testing::put(dir.path(), ".config/hades", "");
        assert!(find_settings(None, home).is_err());
    }

    /// Whoever can write a folder that holds a link chooses the file.
    #[test]
    fn a_link_to_the_settings_in_a_folder_that_others_can_write_stops_the_run() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().unwrap();
        let at = |path: &str| dir.path().join(path);
        let mode = |path: &str, mode| {
            std::fs::set_permissions(at(path), PermissionsExt::from_mode(mode)).unwrap();
        };
        testing::put(dir.path(), "good/map.yaml", "private: []\n");
        for folder in ["links", "home/.config", "file/.config/hades"] {
            std::fs::create_dir_all(at(folder)).unwrap();
        }
        symlink("../good/map.yaml", at("links/map.yaml")).unwrap();
        symlink("../good", at("links/folder")).unwrap();
        symlink("links/map.yaml", at("twice")).unwrap();
        symlink("../../good", at("home/.config/hades")).unwrap();
        symlink("../../../good/map.yaml", at("file/.config/hades/map.yaml")).unwrap();
        let find = |flag: Option<&str>, home: &str| {
            find_settings(flag.map(at).as_deref(), Some(at(home).as_os_str()))
        };
        let cases = [
            (Some("links/map.yaml"), "", "links"),
            (Some("links/folder/map.yaml"), "", "links"),
            (Some("twice"), "", "links"),
            (Some("links/map.yaml"), "", "good"),
            (None, "home", "home/.config"),
            (None, "home", "good"),
            (None, "file", "file/.config/hades"),
            (None, "file", "good"),
        ];
        for (flag, home, open) in cases {
            mode(open, 0o755);
            let (source, _) = find(flag, home).unwrap();
            assert!(matches!(source, Source::Read(_)), "{flag:?} {home}");
            mode(open, 0o777);
            // Before anything is loaded: the file could not be.
            std::fs::write(at("good/map.yaml"), "nonsense").unwrap();
            let error = format!("{:#}", find(flag, home).unwrap_err());
            let folder = at(open).display().to_string();
            assert!(error.contains(&folder), "{flag:?} {home}: {error}");
            assert!(error.contains("writable by other users"), "{error}");
            std::fs::write(at("good/map.yaml"), "private: []\n").unwrap();
            mode(open, 0o755);
        }

        // A linked folder without the file is a first run. A link that leads
        // nowhere, at any place on the way, is not.
        std::fs::remove_file(at("good/map.yaml")).unwrap();
        assert!(matches!(find(None, "home").unwrap().0, Source::Absent(_)));
        assert!(find(None, "file").is_err());
        std::fs::create_dir(at("lost")).unwrap();
        symlink("nowhere", at("lost/.config")).unwrap();
        assert!(find(None, "lost").is_err());
    }

    /// `--identity-dir Diary/id` with a private Diary: the path in an error is
    /// one that the filter knows.
    #[test]
    fn a_path_is_made_whole_before_a_message_shows_it() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        testing::put(&root, "Diary/x", "");
        testing::put(&root, "b/x", "");
        std::os::unix::fs::symlink("Diary", root.join("link")).unwrap();
        for (path, whole) in [
            ("Diary", "Diary"),
            ("Diary/missing/id", "Diary/missing/id"),
            ("b/../Diary/id", "Diary/id"),
            ("link/id", "Diary/id"),
        ] {
            assert_eq!(absolute(&root.join(path)).unwrap(), root.join(whole));
        }
        // No test changes the folder that all of them run in.
        let here = std::env::current_dir().unwrap().canonicalize().unwrap();
        assert_eq!(absolute(Path::new("no/id")).unwrap(), here.join("no/id"));
    }

    /// Its files can be forgotten after the folder itself was deleted.
    #[tokio::test]
    async fn forget_needs_no_mapped_folder() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            map: MapArgs,
        }
        let dir = tempfile::tempdir().unwrap();
        testing::put(dir.path(), "map.yaml", "private: []\n");
        let at = |name: &str| dir.path().join(name).to_str().unwrap().to_owned();
        let (settings, root, id) = (at("map.yaml"), at("deleted"), at("no-identity"));
        let told = async |task: &str| {
            let endpoint = "https://127.0.0.1:1/mcp";
            let line = [
                "map",
                "--settings",
                &settings,
                "--root",
                &root,
                "--identity-dir",
                &id,
                "--mcp-endpoint",
                endpoint,
                task,
            ];
            let args = Line::parse_from(line).map;
            format!("{:#}", command(args, None).await.unwrap_err())
        };
        // It comes to what a run needs next.
        let forget = told("forget").await;
        assert!(!forget.contains("is not a folder"), "{forget}");
        assert!(forget.contains("no-identity"), "{forget}");
        for task in ["upload", "ingest"] {
            let error = told(task).await;
            assert!(error.contains("is not a folder"), "{error}");
        }
    }

    #[test]
    fn home_root_takes_the_flag_or_the_passed_home_and_refuses_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let flag = dir.path().join("flag");
        let home = dir.path().join("home");
        let file = dir.path().join("file");
        std::fs::create_dir(&flag).unwrap();
        std::fs::create_dir(&home).unwrap();
        std::fs::write(&file, "x").unwrap();

        let env = Some(home.as_os_str());
        assert_eq!(home_root(Some(&flag), env).unwrap(), flag);
        assert_eq!(home_root(None, env).unwrap(), home);

        assert!(home_root(Some(&file), env).is_err());
        assert!(home_root(None, None).is_err());
        assert!(home_root(None, Some(OsStr::new(""))).is_err());
        // The user did not type the value of HOME, so the error leaves it out.
        let error = format!("{:#}", home_root(None, Some(file.as_os_str())).unwrap_err());
        assert!(!error.contains(file.to_str().unwrap()), "{error}");
    }

    /// An error can name a path, and a folder that was taken off the map is not named.
    #[tokio::test]
    async fn an_error_of_a_command_names_no_folder_that_is_not_mapped() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            map: MapArgs,
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        testing::put(&root, "Docs/Diary/x", "");
        testing::put(
            &root,
            "map.yaml",
            "mapped: [Docs]\nnot_mapped: [Docs/Diary]\n",
        );
        let at = |name: &str| root.join(name).to_str().unwrap().to_owned();
        let line = [
            "map",
            "--settings",
            &at("map.yaml"),
            "--root",
            &at(""),
            "--identity-dir",
            &at("Docs/Diary/id"),
            "--mcp-endpoint",
            "https://127.0.0.1:1/mcp",
        ];
        let args = Line::parse_from(line).map;
        let error = format!("{:#}", command(args, None).await.unwrap_err());
        assert!(error.contains("(a folder that is not mapped)"), "{error}");
        assert!(!error.contains("Diary"), "{error}");
    }
}

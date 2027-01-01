//! One Git observation per repository per ingestion run (#171, #186).
//! This is an observation at admission/preparation, not an atomic tree snapshot.
use futures::{
    FutureExt,
    future::{BoxFuture, Shared},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ffi::{OsStr, OsString},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{Arc, OnceLock},
    time::SystemTime,
};
use tokio::sync::Mutex;

#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error("{stage}: {source}")]
    Io {
        stage: &'static str,
        source: Arc<std::io::Error>,
    },
    #[error("git executable not found on PATH")]
    MissingGit,
    #[error(
        "source Git state needs Git 2.31 or later: this git ignores GIT_CONFIG_COUNT, \
         so a repository's own settings would apply"
    )]
    OldGit,
    #[error(
        "cannot read source Git state: the repository sets filter.{0}.process, \
         which would switch off the operator's filter.{0}.clean"
    )]
    FilterConflict(String),
    #[error("cannot inspect source Git {0}")]
    Git(&'static str),
    #[error("source Git {0} is not valid UTF-8")]
    Encoding(&'static str),
    #[error("source Git worker failed: {0}")]
    Worker(Arc<tokio::task::JoinError>),
}
type Result<T> = std::result::Result<T, Error>;
fn io(stage: &'static str, source: std::io::Error) -> Error {
    Error::Io {
        stage,
        source: Arc::new(source),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceGit {
    pub commit: Option<String>,
    pub dirty: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Location {
    canonical: PathBuf,
    repository: Option<PathBuf>,
}

/// Only observations, never credentials or subprocess state, cross the sealed
/// admission-to-child handoff. Separate repositories keep separate identities.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Snapshot {
    locations: Vec<(PathBuf, Location)>,
    repositories: Vec<(PathBuf, SourceGit)>,
    checkpoint: Option<PathBuf>,
}
type Pending<T> = Shared<BoxFuture<'static, Result<T>>>;
fn worker<T: Clone + Send + Sync + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Pending<T> {
    // Start once before sharing the future. Cancelling a waiter cannot cause
    // another git status: the running job and its result remain in this batch.
    tokio::task::spawn_blocking(work)
        .map(|r| r.map_err(|e| Error::Worker(Arc::new(e))).and_then(|r| r))
        .boxed()
        .shared()
}
fn ready<T: Clone + Send + Sync + 'static>(value: T) -> Pending<T> {
    futures::future::ready(Ok(value)).boxed().shared()
}

pub struct Batch {
    locations: Mutex<HashMap<PathBuf, Pending<Location>>>,
    repositories: Mutex<HashMap<PathBuf, Pending<SourceGit>>>,
    checkpoint: Option<PathBuf>,
}
impl Default for Batch {
    fn default() -> Self {
        Self::from_snapshot(Snapshot {
            checkpoint: std::env::current_dir()
                .ok()
                .map(|p| p.join(".hades-batch-state.json")),
            ..Snapshot::default()
        })
    }
}
impl Batch {
    pub fn from_snapshot(snapshot: Snapshot) -> Self {
        Self {
            locations: Mutex::new(
                snapshot
                    .locations
                    .into_iter()
                    .map(|(k, v)| (k, ready(v)))
                    .collect(),
            ),
            repositories: Mutex::new(
                snapshot
                    .repositories
                    .into_iter()
                    .map(|(k, v)| (k, ready(v)))
                    .collect(),
            ),
            checkpoint: snapshot.checkpoint,
        }
    }
    async fn location(&self, input: &Path) -> Result<Location> {
        let pending = {
            let mut locations = self.locations.lock().await;
            locations
                .entry(input.to_owned())
                .or_insert_with(|| {
                    let input = input.to_owned();
                    worker(move || locate(&input))
                })
                .clone()
        };
        let location = pending.clone().await?;
        self.locations
            .lock()
            .await
            .entry(location.canonical.clone())
            .or_insert(pending);
        Ok(location)
    }
    pub async fn canonical(&self, input: &Path) -> Result<PathBuf> {
        Ok(self.location(input).await?.canonical)
    }
    pub async fn resolve(&self, input: &Path) -> Result<Option<SourceGit>> {
        let Some(repository) = self.location(input).await?.repository else {
            return Ok(None);
        };
        let pending = {
            let mut repositories = self.repositories.lock().await;
            repositories
                .entry(repository.clone())
                .or_insert_with(|| {
                    let checkpoint = self.checkpoint.clone();
                    worker(move || observe(&repository, checkpoint.as_deref()))
                })
                .clone()
        };
        pending.await.map(Some)
    }
    /// Observe all named inputs before batch checkpoints or phase writes. A bad
    /// input stays a per-item failure; its cached error is reported by that item.
    pub async fn prepare(&self, inputs: &[PathBuf]) {
        for input in inputs {
            let _ = self.resolve(input).await;
        }
    }
    /// A mixed-repository envelope is populated only when its inputs agree.
    pub async fn common(&self, inputs: &[PathBuf]) -> Result<Option<SourceGit>> {
        let mut common = None;
        for input in inputs {
            let observed = self.resolve(input).await?;
            match &common {
                None => common = Some(observed),
                Some(previous) if previous != &observed => return Ok(None),
                _ => {}
            }
        }
        Ok(common.flatten())
    }

    pub async fn snapshot(&self) -> Result<Snapshot> {
        let locations: Vec<_> = self
            .locations
            .lock()
            .await
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let repositories: Vec<_> = self
            .repositories
            .lock()
            .await
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut snapshot = Snapshot {
            checkpoint: self.checkpoint.clone(),
            ..Snapshot::default()
        };
        for (path, pending) in locations {
            snapshot.locations.push((path, pending.await?));
        }
        for (path, pending) in repositories {
            snapshot.repositories.push((path, pending.await?));
        }
        Ok(snapshot)
    }
}
// Git reads the configuration of the repository it inspects, and some settings
// there name programs for it to run. A tree that was copied or unpacked brings
// its own, so those settings are overridden on every call.

/// Settings that are turned off whatever the repository says.
const QUIET: [(&str, &str); 3] = [
    ("core.fsmonitor", "false"),
    ("core.hooksPath", "/dev/null"),
    ("status.submoduleSummary", "false"),
];

/// Variables that would point git at another repository, index, object store
/// or configuration than the one asked about.
const LOCATION_VARIABLES: [&str; 6] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    // It would replace the files that `git config` reads.
    "GIT_CONFIG",
];

fn git(
    directory: &Path,
    args: &[&str],
    extra: Option<OsString>,
    overrides: &[(String, String)],
) -> Result<Output> {
    let mut command = Command::new("git");
    command
        .arg("-C")
        .arg(directory)
        .args(args)
        .env("GIT_OPTIONAL_LOCKS", "0")
        // A partial clone fetches missing objects, and a transport can be a
        // command from the repository's config. Nothing here needs a fetch.
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_ALLOW_PROTOCOL", "")
        .env("LC_ALL", "C");
    for variable in LOCATION_VARIABLES {
        command.env_remove(variable);
    }
    // Passed through the environment because a filter's name may contain `=`,
    // which `-c` cannot express. Entries the operator already set are kept.
    let first: usize = std::env::var("GIT_CONFIG_COUNT")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    let settings = QUIET
        .iter()
        .map(|(k, v)| (*k, *v))
        .chain(overrides.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    let mut count = first;
    for (key, value) in settings {
        command
            .env(format!("GIT_CONFIG_KEY_{count}"), key)
            .env(format!("GIT_CONFIG_VALUE_{count}"), value);
        count += 1;
    }
    command.env("GIT_CONFIG_COUNT", count.to_string());
    if let Some(extra) = extra {
        command.arg(extra);
    }
    command.output().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            Error::MissingGit
        } else {
            io("cannot run git to inspect source state", e)
        }
    })
}

/// Refuse a git that does not take settings from the environment, because
/// every override above would be ignored without a word.
///
/// It is asked, not judged by its version. Only success is remembered, so a
/// failure with another cause is tried again.
fn require_environment_config(directory: &Path) -> Result<()> {
    static HONORED: OnceLock<()> = OnceLock::new();
    if HONORED.get().is_some() {
        return Ok(());
    }
    // A repository's config cannot guess the value.
    let expected = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos())
    );
    let answer = git(
        directory,
        &["config", "--get", "hades.probe"],
        None,
        &[("hades.probe".to_owned(), expected.clone())],
    )?;
    // Status 1 means that the key is not set.
    match answer.status.code() {
        Some(0) if answer.stdout.trim_ascii_end() == expected.as_bytes() => {
            let _ = HONORED.set(());
            Ok(())
        }
        Some(0 | 1) => Err(Error::OldGit),
        _ => Err(Error::Git("config")),
    }
}

/// The repository and every submodule `git status` would enter.
fn work_trees(repository: &Path) -> Result<Vec<PathBuf>> {
    let mut trees = vec![repository.to_owned()];
    let mut seen = HashSet::from([repository.to_owned()]);
    let mut next = 0;
    while next < trees.len() {
        let tree = trees[next].clone();
        next += 1;
        let index = git(&tree, &["ls-files", "--stage", "-z"], None, &[])?;
        if !index.status.success() {
            return Err(Error::Git("index"));
        }
        for entry in index.stdout.split(|b| *b == 0) {
            // `<mode> <object> <stage>\t<path>`, where 160000 is a gitlink.
            let Some(tab) = entry.iter().position(|b| *b == b'\t') else {
                continue;
            };
            if !entry.starts_with(b"160000 ") {
                continue;
            }
            let path = tree.join(OsStr::from_bytes(&entry[tab + 1..]));
            if !path.join(".git").exists() {
                continue;
            }
            let path = path
                .canonicalize()
                .map_err(|e| io("cannot resolve submodule", e))?;
            if seen.insert(path.clone()) {
                trees.push(path);
            }
        }
    }
    Ok(trees)
}

/// The `lfs.*` settings that a repository may have without steering what
/// git-lfs writes or runs. `git lfs install --local` and a clone write them.
/// Any other key counts as steering, such as `lfs.storage`, `lfs.extension.*`
/// and `lfs.customtransfer.*`.
fn is_harmless_lfs_key(key: &str) -> bool {
    matches!(
        key,
        "lfs.repositoryformatversion" | "lfs.url" | "lfs.pushurl" | "lfs.locksverify"
    ) || (!key.starts_with("lfs.extension.")
        && !key.starts_with("lfs.customtransfer.")
        && (key.ends_with(".access") || key.ends_with(".locksverify")))
}

/// Overrides for the filters that one work tree's own config defines. They are
/// built per tree, because `includeIf.gitdir` can give a submodule other
/// settings of the operator's than its parent has.
///
/// A filter from the operator's system or global config stays as it is, so a
/// tree that uses one (git-lfs, say) reads as before. Where the repository
/// redefines a filter, the operator's definition is restored, and a filter only
/// the repository defines is switched off. git-lfs also reads the repository's
/// `lfs.*` settings, so one outside the harmless ones switches its filter off.
fn filter_overrides(tree: &Path) -> Result<Vec<(String, String)>> {
    let mut operators = HashMap::new();
    let mut redefined: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut lfs_settings = false;
    let listed = git(
        tree,
        &[
            "config",
            "--show-scope",
            "-z",
            "--get-regexp",
            r"^(filter|lfs)\.",
        ],
        None,
        &[],
    )?;
    // Status 1 means that nothing matched.
    if !listed.status.success() && listed.status.code() != Some(1) {
        return Err(Error::Git("config"));
    }
    let listed = String::from_utf8(listed.stdout).map_err(|_| Error::Encoding("config"))?;
    // `<scope>\0<key>\n<value>\0`, repeated.
    let mut fields = listed.split_terminator('\0');
    while let (Some(scope), Some(entry)) = (fields.next(), fields.next()) {
        let (key, value) = entry.split_once('\n').unwrap_or((entry, "true"));
        let own = matches!(scope, "local" | "worktree");
        if let Some(filter) = key.strip_prefix("filter.") {
            if own {
                if let Some((name, variable)) = filter.rsplit_once('.') {
                    redefined
                        .entry(name.to_owned())
                        .or_default()
                        .insert(variable.to_owned());
                }
            } else {
                operators.insert(key.to_owned(), value.to_owned());
            }
        } else if own && key.starts_with("lfs.") && !is_harmless_lfs_key(key) {
            lfs_settings = true;
        }
    }
    // No lfs filter at all for a repository that steers git-lfs.
    if lfs_settings {
        redefined
            .entry("lfs".to_owned())
            .or_default()
            .extend(["clean", "smudge", "process"].map(str::to_owned));
    }
    let mut overrides = Vec::new();
    for (name, variables) in redefined {
        let trusted = |variable: &str| {
            if lfs_settings && name == "lfs" {
                return None;
            }
            operators.get(&format!("filter.{name}.{variable}")).cloned()
        };
        // Git skips `clean` when `process` is set at all, even to nothing, and
        // an override cannot unset it. Without the operator's filter no state
        // would be right.
        let clean = trusted("clean").is_some_and(|command| !command.is_empty());
        let process = trusted("process");
        if variables.contains("process") && process.is_none() && clean {
            return Err(Error::FilterConflict(name.escape_debug().to_string()));
        }
        // Only what the repository sets is overridden: git reads an empty
        // `process` as present, which would also switch off `clean`.
        for variable in ["clean", "smudge", "process"] {
            if variables.contains(variable) {
                overrides.push((
                    format!("filter.{name}.{variable}"),
                    trusted(variable).unwrap_or_default(),
                ));
            }
        }
        // A required filter without a command fails the status. Git takes
        // `process` where there is one, and `clean` only where there is none.
        let runs = process.map_or(clean, |command| !command.is_empty());
        let required = trusted("required").filter(|_| runs);
        overrides.push((
            format!("filter.{name}.required"),
            required.unwrap_or_else(|| "false".to_owned()),
        ));
    }
    Ok(overrides)
}
fn locate(input: &Path) -> Result<Location> {
    let canonical = input
        .canonicalize()
        .map_err(|e| io("cannot resolve provenance input", e))?;
    let metadata = canonical
        .metadata()
        .map_err(|e| io("cannot inspect provenance input", e))?;
    let directory = if metadata.is_file() {
        canonical.parent().expect("canonical file has a parent")
    } else {
        &canonical
    };
    let top = git(directory, &["rev-parse", "--show-toplevel"], None, &[])?;
    let repository = if top.status.success() {
        let top = String::from_utf8(top.stdout).map_err(|_| Error::Encoding("repository path"))?;
        Some(
            PathBuf::from(top.strip_suffix('\n').unwrap_or(&top))
                .canonicalize()
                .map_err(|e| io("cannot resolve repository top-level", e))?,
        )
    } else if String::from_utf8_lossy(&top.stderr).contains("not a git repository")
        || String::from_utf8_lossy(&top.stderr).contains("must be run in a work tree")
    {
        None
    } else {
        return Err(Error::Git("worktree"));
    };
    Ok(Location {
        canonical,
        repository,
    })
}
fn observe(repository: &Path, checkpoint: Option<&Path>) -> Result<SourceGit> {
    require_environment_config(repository)?;
    let head = git(repository, &["rev-parse", "--verify", "HEAD"], None, &[])?;
    let commit = if head.status.success() {
        Some(
            String::from_utf8(head.stdout)
                .map_err(|_| Error::Encoding("HEAD"))?
                .trim()
                .to_owned(),
        )
    } else {
        if !git(repository, &["symbolic-ref", "-q", "HEAD"], None, &[])?
            .status
            .success()
        {
            return Err(Error::Git("HEAD"));
        }
        None
    };
    // Exclude only this run's managed checkpoint, not similarly named files in
    // other directories. Checkpoint placement and --resume remain compatible.
    let excluded = checkpoint
        .and_then(|p| p.strip_prefix(repository).ok())
        .map(|relative| {
            let mut spec = OsString::from(":(top,literal,exclude)");
            spec.push(relative);
            spec
        });
    // One status for each work tree, with that tree's own overrides. Git would
    // run the status of a submodule itself, with the overrides of its parent,
    // so it is told to compare only the commit that is checked out there.
    let mut dirty = false;
    for (index, tree) in work_trees(repository)?.iter().enumerate() {
        let status = git(
            tree,
            &[
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--ignore-submodules=dirty",
                // Finding renames reads file contents and cannot change
                // whether the tree is dirty.
                "--no-renames",
                "--",
                ".",
            ],
            // The checkpoint is excluded from the tree that was asked about.
            excluded.clone().filter(|_| index == 0),
            &filter_overrides(tree)?,
        )?;
        if !status.status.success() {
            return Err(Error::Git("dirty state"));
        }
        dirty |= !status.stdout.is_empty();
    }
    Ok(SourceGit { commit, dirty })
}

/// One-shot synchronous observation for synchronous callers. Async ingestion
/// uses Batch; no Git subprocess runs on its async worker threads.
pub fn resolve(root: &Path) -> Result<Option<SourceGit>> {
    locate(root)?
        .repository
        .map(|repo| observe(&repo, None))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Git for a fixture, at `directory` whatever the caller's environment
    /// says. `cargo test` from a git hook inherits the hook's repository.
    fn test_git(directory: &Path) -> Command {
        let mut command = Command::new("git");
        command.arg("-C").arg(directory);
        for variable in LOCATION_VARIABLES {
            command.env_remove(variable);
        }
        command
    }

    fn committed_fixture(root: &Path) {
        let git = |args: &[&str]| {
            let output = test_git(root)
                .args(["-c", "commit.gpgsign=false"])
                .args(args)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
        };
        git(&["init", "-q"]);
        std::fs::write(root.join("source.txt"), root.to_string_lossy().as_bytes()).unwrap();
        git(&["add", "."]);
        git(&[
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ]);
    }

    #[tokio::test]
    async fn observations_are_per_run_and_survive_snapshot_serialization() {
        let root = tempfile::tempdir().unwrap();
        committed_fixture(root.path());
        let batch = Batch::default();
        let original = batch.resolve(root.path()).await.unwrap().unwrap();
        assert!(!original.dirty);
        let snapshot = batch.snapshot().await.unwrap();
        // JSON is the exact representation carried by the sealed handoff.
        let snapshot: Snapshot =
            serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap();
        std::fs::write(root.path().join("source.txt"), "changed after observation").unwrap();
        let restored = Batch::from_snapshot(snapshot);
        assert_eq!(
            batch.resolve(root.path()).await.unwrap(),
            Some(original.clone())
        );
        assert_eq!(
            restored
                .resolve(&root.path().join("source.txt"))
                .await
                .unwrap(),
            Some(original)
        );
        assert!(
            Batch::default()
                .resolve(root.path())
                .await
                .unwrap()
                .unwrap()
                .dirty
        );
    }

    #[tokio::test]
    async fn only_the_managed_checkpoint_is_excluded_and_nested_repos_are_distinct() {
        let root = tempfile::tempdir().unwrap();
        committed_fixture(root.path());
        let checkpoint = root.path().join(".hades-batch-state.json");
        std::fs::write(&checkpoint, "private state").unwrap();
        let make_batch = || {
            Batch::from_snapshot(Snapshot {
                checkpoint: Some(checkpoint.clone()),
                ..Snapshot::default()
            })
        };
        assert!(
            !make_batch()
                .resolve(root.path())
                .await
                .unwrap()
                .unwrap()
                .dirty
        );
        let nested = root.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        committed_fixture(&nested);
        std::fs::write(nested.join(".hades-batch-state.json"), "unrelated state").unwrap();
        let batch = make_batch();
        let parent = batch
            .resolve(&root.path().join("source.txt"))
            .await
            .unwrap()
            .unwrap();
        let child = batch
            .resolve(&nested.join("source.txt"))
            .await
            .unwrap()
            .unwrap();
        assert!(parent.dirty && child.dirty);
        assert_ne!(parent.commit, child.commit);
        assert_eq!(
            batch
                .common(&[root.path().join("source.txt"), nested.join("source.txt")])
                .await
                .unwrap(),
            None
        );
        let non_git = tempfile::tempdir().unwrap();
        assert_eq!(batch.resolve(non_git.path()).await.unwrap(), None);
    }

    #[test]
    fn non_git_observation_forces_c_locale() {
        use std::os::unix::fs::PermissionsExt;
        const CHILD: &str = "HADES_GIT_LOCALE_TEST_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            assert_eq!(resolve(Path::new(&root)).unwrap(), None);
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let git = root.path().join("git");
        std::fs::write(&git, "#!/bin/sh\nif [ \"$LC_ALL\" = C ]; then echo 'fatal: not a git repository' >&2; else echo 'fatal: kein Git-Repository' >&2; fi\nexit 128\n").unwrap();
        std::fs::set_permissions(&git, std::fs::Permissions::from_mode(0o700)).unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "source_git::tests::non_git_observation_forces_c_locale",
                "--nocapture",
            ])
            .env(CHILD, root.path())
            .env("PATH", root.path())
            .env("LANG", "de_DE.UTF-8")
            .env("LC_ALL", "de_DE.UTF-8")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
    }

    #[test]
    fn observes_committed_dirty_and_non_git_inputs() {
        let tree = tempfile::tempdir().unwrap();
        assert_eq!(resolve(tree.path()).unwrap(), None);
        let run = |args: &[&str]| {
            let output = test_git(tree.path()).args(args).output().unwrap();
            assert!(output.status.success(), "{output:?}");
            output
        };
        run(&["init", "-q"]);
        std::fs::write(tree.path().join("a.txt"), "initial").unwrap();
        run(&["add", "."]);
        run(&[
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ]);
        let expected = String::from_utf8(run(&["rev-parse", "HEAD"]).stdout)
            .unwrap()
            .trim()
            .to_owned();
        assert_eq!(
            resolve(tree.path()).unwrap(),
            Some(SourceGit {
                commit: Some(expected.clone()),
                dirty: false
            })
        );
        std::fs::write(tree.path().join("untracked.txt"), "new").unwrap();
        assert_eq!(
            resolve(&tree.path().join("a.txt")).unwrap(),
            Some(SourceGit {
                commit: Some(expected),
                dirty: true
            })
        );
    }

    /// Run git with only the fixture's own configuration.
    fn fixture_git(root: &Path, args: &[&str]) {
        let output = test_git(root)
            .args(["-c", "commit.gpgsign=false", "-c", "user.name=Fixture"])
            .args(["-c", "user.email=fixture@example.invalid"])
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
    }

    fn script(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }

    /// Make git read the file again: same content, another modification time.
    fn age(path: &Path) {
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
    }

    /// A tree that was copied or unpacked brings its own `.git/config`.
    #[test]
    fn a_repositorys_own_config_runs_no_program() {
        let tools = tempfile::tempdir().unwrap();
        let marker = tools.path().join("marker");
        let run = tools.path().join("run");
        script(&run, &format!("echo ran >> '{}'\ncat", marker.display()));
        let run = run.display().to_string();

        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        for (repo, names) in [
            (&nested, &["deep"][..]),
            (&root.to_path_buf(), &["clean", "a=b", "proc", "inc"][..]),
        ] {
            fixture_git(repo, &["init", "-q"]);
            let mut attributes = String::new();
            for name in names {
                std::fs::write(repo.join(format!("{name}.txt")), "content\n").unwrap();
                attributes += &format!("{name}.txt filter={name}\n");
            }
            std::fs::write(repo.join(".gitattributes"), attributes).unwrap();
            fixture_git(repo, &["add", "."]);
            fixture_git(repo, &["commit", "-qm", "fixture"]);
        }
        let included = tools.path().join("included");
        std::fs::write(&included, format!("[filter \"inc\"]\n\tclean = {run}\n")).unwrap();
        fixture_git(
            root,
            &["config", "include.path", included.to_str().unwrap()],
        );
        for name in ["clean", "a=b"] {
            let path = root.join(".git/config");
            let mut config = std::fs::read_to_string(&path).unwrap();
            config += &format!("[filter \"{name}\"]\n\tclean = {run}\n\trequired = true\n");
            std::fs::write(path, config).unwrap();
        }
        fixture_git(root, &["config", "filter.proc.process", &run]);
        fixture_git(&nested, &["config", "filter.deep.clean", &run]);
        fixture_git(&nested, &["config", "core.fsmonitor", &run]);
        fixture_git(root, &["config", "core.fsmonitor", &run]);
        script(&root.join(".git/hooks/post-index-change"), &run);
        for file in [
            "clean.txt",
            "a=b.txt",
            "proc.txt",
            "inc.txt",
            "nested/deep.txt",
        ] {
            age(&root.join(file));
        }
        let _ = std::fs::remove_file(&marker);

        let observed = resolve(root).unwrap().unwrap();

        assert!(!marker.exists(), "the repository's config ran a program");
        assert!(!observed.dirty);
        std::fs::write(root.join("nested/deep.txt"), "changed\n").unwrap();
        assert!(resolve(root).unwrap().unwrap().dirty);
        assert!(!marker.exists(), "the repository's config ran a program");
    }

    /// Filters of the operator's own config decide what a clean tree is, also
    /// when the repository names them too.
    #[test]
    fn the_operators_filters_still_apply() {
        const CHILD: &str = "HADES_GIT_FILTER_TEST_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            assert!(!resolve(Path::new(&root)).unwrap().unwrap().dirty);
            return;
        }
        let tools = tempfile::tempdir().unwrap();
        let marker = tools.path().join("marker");
        let run = tools.path().join("run");
        script(&run, &format!("echo ran >> '{}'\ncat", marker.display()));
        let global = tools.path().join("gitconfig");
        std::fs::write(&global, "[filter \"upper\"]\n\tclean = tr a-z A-Z\n").unwrap();

        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        fixture_git(root, &["init", "-q"]);
        std::fs::write(root.join(".gitattributes"), "a.txt filter=upper\n").unwrap();
        std::fs::write(root.join("a.txt"), "content\n").unwrap();
        fixture_git(root, &["-c", "filter.upper.clean=tr a-z A-Z", "add", "."]);
        fixture_git(root, &["commit", "-qm", "fixture"]);
        fixture_git(
            root,
            &["config", "filter.upper.clean", run.to_str().unwrap()],
        );
        age(&root.join("a.txt"));

        // From the global file, then from the environment alone.
        let from_file = [
            ("GIT_CONFIG_GLOBAL", global.to_str().unwrap()),
            ("GIT_CONFIG_NOSYSTEM", "1"),
        ];
        let from_environment = [
            ("GIT_CONFIG_GLOBAL", "/dev/null"),
            ("GIT_CONFIG_NOSYSTEM", "1"),
            ("GIT_CONFIG_COUNT", "1"),
            ("GIT_CONFIG_KEY_0", "filter.upper.clean"),
            ("GIT_CONFIG_VALUE_0", "tr a-z A-Z"),
        ];
        for environment in [&from_file[..], &from_environment[..]] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "source_git::tests::the_operators_filters_still_apply",
                    "--nocapture",
                ])
                .env(CHILD, root)
                .envs(environment.iter().copied())
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
        }
        assert!(!marker.exists(), "the repository's config ran a program");
    }

    /// A partial clone fetches a missing object through a transport that its
    /// config names, and a transport can be a command.
    #[test]
    fn a_missing_object_is_not_fetched() {
        let tools = tempfile::tempdir().unwrap();
        let marker = tools.path().join("marker");
        let run = tools.path().join("run");
        script(&run, &format!("echo ran >> '{}'", marker.display()));
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        fixture_git(root, &["init", "-q"]);
        std::fs::write(root.join("a.txt"), "content\n").unwrap();
        fixture_git(root, &["add", "."]);
        fixture_git(root, &["commit", "-qm", "fixture"]);
        let id = test_git(root)
            .args(["rev-parse", "HEAD^{tree}"])
            .output()
            .unwrap();
        let id = String::from_utf8(id.stdout).unwrap();
        let (folder, name) = id.trim().split_at(2);
        std::fs::remove_file(root.join(".git/objects").join(folder).join(name)).unwrap();
        let url = format!("ext::{}", run.display());
        for (key, value) in [
            ("core.repositoryformatversion", "1"),
            ("extensions.partialClone", "origin"),
            ("remote.origin.url", url.as_str()),
            ("remote.origin.promisor", "true"),
            ("protocol.ext.allow", "always"),
        ] {
            fixture_git(root, &["config", key, value]);
        }

        // The state cannot be read, and reading it must not fetch.
        assert!(resolve(root).is_err());
        assert!(!marker.exists(), "the repository's transport ran");
    }

    /// Git before 2.31 ignores settings passed in the environment, so the
    /// repository's own settings would apply.
    #[test]
    fn a_git_that_ignores_the_overrides_is_refused() {
        const CHILD: &str = "HADES_GIT_OLD_TEST_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            let error = resolve(Path::new(&root)).unwrap_err().to_string();
            assert!(error.contains("2.31"), "{error}");
            return;
        }
        let tools = tempfile::tempdir().unwrap();
        let marker = tools.path().join("marker");
        let run = tools.path().join("run");
        script(&run, &format!("echo ran >> '{}'\ncat", marker.display()));
        let path = std::env::var_os("PATH").unwrap();
        let real = std::env::split_paths(&path)
            .map(|dir| dir.join("git"))
            .find(|git| git.is_file())
            .unwrap();
        script(
            &tools.path().join("git"),
            &format!("unset GIT_CONFIG_COUNT\nexec '{}' \"$@\"", real.display()),
        );

        let tree = tempfile::tempdir().unwrap();
        let root = tree.path();
        fixture_git(root, &["init", "-q"]);
        std::fs::write(root.join(".gitattributes"), "a.txt filter=own\n").unwrap();
        std::fs::write(root.join("a.txt"), "content\n").unwrap();
        fixture_git(root, &["add", "."]);
        fixture_git(root, &["commit", "-qm", "fixture"]);
        fixture_git(root, &["config", "filter.own.clean", run.to_str().unwrap()]);
        // A repository cannot answer the check for git.
        fixture_git(root, &["config", "hades.probe", "1"]);
        age(&root.join("a.txt"));

        let mut wrapped = vec![tools.path().to_owned()];
        wrapped.extend(std::env::split_paths(&path));
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "source_git::tests::a_git_that_ignores_the_overrides_is_refused",
                "--nocapture",
            ])
            .env(CHILD, root)
            .env("PATH", std::env::join_paths(wrapped).unwrap())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(!marker.exists(), "the repository's config ran a program");
    }

    /// git-lfs reads the repository's `lfs.*` settings, some of which say
    /// where it writes or what it runs.
    #[test]
    fn a_repositorys_lfs_settings_switch_the_lfs_filter_off() {
        const CHILD: &str = "HADES_GIT_LFS_TEST_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            resolve(Path::new(&root)).unwrap();
            return;
        }
        let tools = tempfile::tempdir().unwrap();
        let marker = tools.path().join("marker");
        // Stands in for the operator's git-lfs.
        let lfs = tools.path().join("lfs");
        script(&lfs, &format!("echo ran >> '{}'\ncat", marker.display()));
        let global = tools.path().join("gitconfig");
        std::fs::write(
            &global,
            format!("[filter \"lfs\"]\n\tclean = {}\n", lfs.display()),
        )
        .unwrap();

        let harmless: [(&str, &str); 3] = [
            ("lfs.repositoryformatversion", "0"),
            ("lfs.https://example.invalid/r.git/info/lfs.access", "basic"),
            ("lfs.url", "https://example.invalid/r.git"),
        ];
        let unsafe_keys = [
            ("lfs.storage", "elsewhere"),
            ("lfs.extension.x.clean", "tool"),
            ("lfs.customtransfer.x.path", "tool"),
            ("lfs.anythingelse", "1"),
        ];
        let cases = harmless
            .iter()
            .map(|c| (*c, true))
            .chain(unsafe_keys.iter().map(|c| (*c, false)));
        for ((key, value), runs) in cases {
            let tree = tempfile::tempdir().unwrap();
            let root = tree.path();
            fixture_git(root, &["init", "-q"]);
            std::fs::write(root.join(".gitattributes"), "a.txt filter=lfs\n").unwrap();
            std::fs::write(root.join("a.txt"), "content\n").unwrap();
            fixture_git(root, &["add", "."]);
            fixture_git(root, &["commit", "-qm", "fixture"]);
            fixture_git(root, &["config", key, value]);
            age(&root.join("a.txt"));
            let _ = std::fs::remove_file(&marker);

            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "source_git::tests::a_repositorys_lfs_settings_switch_the_lfs_filter_off",
                    "--nocapture",
                ])
                .env(CHILD, root)
                .env("GIT_CONFIG_GLOBAL", &global)
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .output()
                .unwrap();

            assert!(output.status.success(), "{output:?}");
            assert_eq!(marker.exists(), runs, "{key}");
        }
    }

    /// Commit `content` in a new repository at `root`, with `a.txt` assigned
    /// to the filter `upper`. `clean` is the filter used while adding.
    fn filtered_fixture(root: &Path, content: &str, clean: &str) {
        std::fs::create_dir_all(root).unwrap();
        fixture_git(root, &["init", "-q"]);
        std::fs::write(root.join(".gitattributes"), "a.txt filter=upper\n").unwrap();
        std::fs::write(root.join("a.txt"), content).unwrap();
        let clean = format!("filter.upper.clean={clean}");
        fixture_git(root, &["-c", &clean, "add", "."]);
        fixture_git(root, &["commit", "-qm", "fixture"]);
    }

    /// Run one test of this module again with another environment.
    fn run_child(test: &str, environment: &[(&str, &OsStr)]) -> Output {
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("source_git::tests::{test}"),
                "--nocapture",
            ])
            .envs(environment.iter().copied())
            .output()
            .unwrap()
    }

    /// `includeIf.gitdir` gives a submodule other filters than its parent.
    #[test]
    fn each_work_tree_keeps_the_operators_own_filters() {
        const CHILD: &str = "HADES_GIT_PER_TREE_TEST_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            assert!(!resolve(Path::new(&root)).unwrap().unwrap().dirty);
            return;
        }
        let tools = tempfile::tempdir().unwrap();
        let marker = tools.path().join("marker");
        let run = tools.path().join("run");
        script(&run, &format!("echo ran >> '{}'\ncat", marker.display()));

        let tree = tempfile::tempdir().unwrap();
        let root = tree.path().canonicalize().unwrap();
        let nested = root.join("nested");
        filtered_fixture(&nested, "content\n", "cat");
        filtered_fixture(&root, "content\n", "tr a-z A-Z");
        let other = tools.path().join("nested.gitconfig");
        std::fs::write(&other, "[filter \"upper\"]\n\tclean = cat\n").unwrap();
        let global = tools.path().join("gitconfig");
        std::fs::write(
            &global,
            format!(
                "[filter \"upper\"]\n\tclean = tr a-z A-Z\n\
                 [includeIf \"gitdir:{}/.git\"]\n\tpath = {}\n",
                nested.display(),
                other.display()
            ),
        )
        .unwrap();
        for repository in [&root, &nested] {
            fixture_git(
                repository,
                &["config", "filter.upper.clean", run.to_str().unwrap()],
            );
            age(&repository.join("a.txt"));
        }

        let output = run_child(
            "each_work_tree_keeps_the_operators_own_filters",
            &[
                (CHILD, root.as_os_str()),
                ("GIT_CONFIG_GLOBAL", global.as_os_str()),
                ("GIT_CONFIG_NOSYSTEM", OsStr::new("1")),
            ],
        );

        assert!(output.status.success(), "{output:?}");
        assert!(!marker.exists(), "the repository's config ran a program");
    }

    /// Every kind of change in a submodule, at any depth, makes the tree dirty.
    #[test]
    fn changes_inside_submodules_are_dirty() {
        let tree = tempfile::tempdir().unwrap();
        let root = tree.path().join("root");
        let middle = root.join("middle");
        let deep = middle.join("deep");
        for repository in [&deep, &middle, &root] {
            filtered_fixture(repository, "content\n", "cat");
        }
        let dirty = || resolve(&root).unwrap().unwrap().dirty;
        assert!(!dirty());
        for repository in [&middle, &deep] {
            let file = repository.join("a.txt");
            std::fs::write(&file, "changed\n").unwrap();
            assert!(dirty(), "modified file in {repository:?}");
            std::fs::write(&file, "content\n").unwrap();
            let untracked = repository.join("new.txt");
            std::fs::write(&untracked, "new\n").unwrap();
            assert!(dirty(), "untracked file in {repository:?}");
            std::fs::remove_file(&untracked).unwrap();
            assert!(!dirty());
        }
        fixture_git(&deep, &["commit", "-qm", "moved", "--allow-empty"]);
        assert!(dirty(), "another commit checked out in a submodule");
    }

    /// Git skips `clean` when `process` is set at all, and a setting cannot be
    /// unset from outside. The operator's filter cannot be applied, so no
    /// state is reported.
    #[test]
    fn a_process_filter_over_the_operators_clean_is_refused() {
        const CHILD: &str = "HADES_GIT_PROCESS_TEST_CHILD";
        if let Some(root) = std::env::var_os(CHILD) {
            let error = resolve(Path::new(&root)).unwrap_err().to_string();
            assert!(error.contains("filter.upper.process"), "{error}");
            assert!(!error.contains("repository-command"), "{error}");
            return;
        }
        for required in ["false", "true"] {
            let tools = tempfile::tempdir().unwrap();
            let marker = tools.path().join("marker");
            let run = tools.path().join("repository-command");
            script(&run, &format!("echo ran >> '{}'\ncat", marker.display()));
            let global = tools.path().join("gitconfig");
            std::fs::write(
                &global,
                format!("[filter \"upper\"]\n\tclean = tr a-z A-Z\n\trequired = {required}\n"),
            )
            .unwrap();
            let tree = tempfile::tempdir().unwrap();
            let root = tree.path();
            filtered_fixture(root, "content\n", "tr a-z A-Z");
            fixture_git(
                root,
                &["config", "filter.upper.process", run.to_str().unwrap()],
            );
            age(&root.join("a.txt"));

            let output = run_child(
                "a_process_filter_over_the_operators_clean_is_refused",
                &[
                    (CHILD, root.as_os_str()),
                    ("GIT_CONFIG_GLOBAL", global.as_os_str()),
                    ("GIT_CONFIG_NOSYSTEM", OsStr::new("1")),
                ],
            );

            assert!(output.status.success(), "required={required}: {output:?}");
            assert!(!marker.exists(), "the repository's config ran a program");
        }
    }
}

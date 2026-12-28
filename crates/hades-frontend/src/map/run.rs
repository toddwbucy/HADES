//! One run of the mapper against the backend (g13 step 1): read the stored map,
//! compare it with the walk, and send the difference in batches.

use anyhow::Context;
use serde::Serialize;
use serde_json::{Value, json};

use super::diff::diff;
use super::walk::{Kind, Skipped, Walk};
use super::wire::{Stored, read_page};
use crate::mcp_client::{McpClient, ToolError};

/// Rows in one page: the most that `home_list` gives.
const PAGE_ROWS: u32 = 2_000;

/// How often a run meets a map that another run has changed before it stops.
const MAX_CONFLICTS: u32 = 3;

/// The two calls of the mapper. A trait, so that a test sees every request.
pub(crate) trait MapBackend {
    /// The arguments of one `home_list`.
    async fn list(&self, arguments: Value) -> Result<Value, ToolError>;
    /// The arguments of one `home_apply`.
    async fn apply(&self, arguments: Value) -> Result<Value, ToolError>;
}

impl MapBackend for McpClient {
    async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_list", arguments).await
    }

    async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
        self.call("home_apply", arguments).await
    }
}

/// What a run did, in numbers. It is the command's output on stdout, and holds
/// no name.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Summary {
    pub walked: Walked,
    pub skipped: SkippedCounts,
    pub rules: Rules,
    /// The present rows of the stored map after the run.
    pub stored: u64,
    pub sent: Sent,
    /// Only in a dry run: the ops that a real one would have sent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub would_send: Option<Ops>,
    /// Bytes of file content. The mapper opens no file for its content, so
    /// nothing adds to it.
    pub content_bytes_sent: u64,
    pub revision: u64,
    pub dry_run: bool,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Walked {
    /// Without the mapped folder itself, closed ones included.
    pub folders: u64,
    /// Links included.
    pub files: u64,
    pub links: u64,
    pub closed: u64,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct SkippedCounts {
    pub not_utf8: u64,
    pub special: u64,
    pub vanished: u64,
    pub name_too_long: u64,
}

/// Rule lines that were not read as a rule, and what the person was told.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Rules {
    pub left_out: u64,
    pub notices: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct Ops {
    pub add: u64,
    #[serde(rename = "move")]
    pub moves: u64,
    pub change: u64,
    pub gone: u64,
    pub back: u64,
}

impl Ops {
    fn count(&mut self, ops: &[Value]) {
        for op in ops {
            match op["op"].as_str() {
                Some("add") => self.add += 1,
                Some("move") => self.moves += 1,
                Some("change") => self.change += 1,
                Some("gone") => self.gone += 1,
                Some("back") => self.back += 1,
                _ => {}
            }
        }
    }
}

/// The ops of the batches that were applied.
#[derive(Debug, Default, PartialEq, Serialize)]
pub struct Sent {
    #[serde(flatten)]
    pub ops: Ops,
    pub batches: u64,
    /// The arguments of every `home_apply`, a refused one included.
    pub bytes: u64,
}

impl Walked {
    pub fn of(walk: &Walk) -> Self {
        let mut walked = Self::default();
        for entry in walk.entries.iter().filter(|entry| entry.parent.is_some()) {
            match &entry.kind {
                Kind::Folder { closed, .. } => {
                    walked.folders += 1;
                    walked.closed += u64::from(closed.is_some());
                }
                Kind::File { link, .. } => {
                    walked.files += 1;
                    walked.links += u64::from(*link);
                }
            }
        }
        walked
    }
}

impl SkippedCounts {
    fn of(skipped: &Skipped) -> Self {
        Self {
            not_utf8: skipped.not_utf8,
            special: skipped.special,
            vanished: skipped.vanished,
            name_too_long: skipped.name_too_long,
        }
    }
}

/// Brings the stored map in step with `walk`, or with `dry_run` only says what
/// that would take.
///
/// A run that is cut short leaves whole batches behind it, and the next run
/// sends the rest.
pub async fn run<B: MapBackend>(backend: &B, walk: Walk, dry_run: bool) -> anyhow::Result<Summary> {
    let mut summary = Summary {
        walked: Walked::of(&walk),
        skipped: SkippedCounts::of(&walk.skipped),
        rules: Rules {
            left_out: walk.rules_left_out,
            notices: walk.notices.len() as u64 + walk.notices_left_out,
        },
        dry_run,
        ..Summary::default()
    };
    let mut conflicts = 0;
    loop {
        let Some(stored) = read_map(backend).await? else {
            conflicts += 1;
            anyhow::ensure!(
                conflicts < MAX_CONFLICTS,
                "the stored map changed each time it was read. Another run may be under way"
            );
            continue;
        };
        let plan = diff(&walk, &stored, &mut new_key)?;
        let present = stored.rows.iter().filter(|row| row.present).count() as u64;
        if dry_run {
            let mut ops = Ops::default();
            ops.count(&plan.ops);
            summary.would_send = Some(ops);
            summary.stored = present;
            summary.revision = stored.revision;
            return Ok(summary);
        }
        match send(backend, &stored, &plan.ops, present, &mut summary.sent).await? {
            Outcome::Applied { revision, present } => {
                summary.revision = revision;
                summary.stored = present;
                // The count comes from the backend's answers. It can differ only
                // when the two sides read a rule in two ways.
                anyhow::ensure!(
                    present == plan.present_after,
                    "the stored map holds {present} entries, and {} were expected",
                    plan.present_after
                );
                return Ok(summary);
            }
            // The map is at another revision, or no turn came free at the
            // backend. To read it again is right for both.
            Outcome::Conflict(error) => {
                conflicts += 1;
                if conflicts == MAX_CONFLICTS {
                    return Err(anyhow::Error::new(error).context(format!(
                        "the backend refused {MAX_CONFLICTS} batches in turn. Another run may be \
                         under way"
                    )));
                }
            }
        }
    }
}

/// The whole stored map, or `None` when it changed between two pages.
async fn read_map<B: MapBackend>(backend: &B) -> anyhow::Result<Option<Stored>> {
    let mut stored: Option<Stored> = None;
    let mut cursor: Option<String> = None;
    loop {
        // No other field: the mapper reads no path, and with `paths` the backend
        // would make one for every row.
        let mut arguments = json!({"limit": PAGE_ROWS, "paths": false});
        if let Some(cursor) = &cursor {
            arguments["cursor"] = json!(cursor);
        }
        let page = backend.list(arguments).await.context("home_list")?;
        let (revision, rows, next, batch_ops) = read_page(&page)?;
        let map = stored.get_or_insert_with(|| Stored {
            revision,
            batch_ops,
            ..Stored::default()
        });
        if map.revision != revision {
            return Ok(None);
        }
        map.rows.extend(rows);
        if next.is_none() {
            return Ok(stored);
        }
        anyhow::ensure!(next != cursor, "home_list gave the same page twice");
        cursor = next;
    }
}

enum Outcome {
    Applied { revision: u64, present: u64 },
    Conflict(ToolError),
}

/// Sends the ops, each batch against the revision that the one before made.
/// `present` is the count of present rows, which the answers move.
async fn send<B: MapBackend>(
    backend: &B,
    stored: &Stored,
    ops: &[Value],
    mut present: u64,
    sent: &mut Sent,
) -> anyhow::Result<Outcome> {
    let mut revision = stored.revision;
    for batch in ops.chunks(stored.batch_ops) {
        let arguments = json!({"revision": revision, "ops": batch});
        sent.bytes += arguments.to_string().len() as u64;
        let reply = match backend.apply(arguments).await {
            Ok(reply) => reply,
            Err(error) if error.code == "CONFLICT" => return Ok(Outcome::Conflict(error)),
            Err(error) => return Err(anyhow::Error::new(error).context("home_apply")),
        };
        sent.batches += 1;
        sent.ops.count(batch);
        let applied = |op: &str| reply["applied"][op].as_u64();
        let counts = (applied("add"), applied("back"), applied("gone"));
        let (Some(next), (Some(add), Some(back), Some(gone))) =
            (reply["revision"].as_u64(), counts)
        else {
            anyhow::bail!("the answer of home_apply has another shape than this mapper reads");
        };
        revision = next;
        present = (present + add + back).saturating_sub(gone);
    }
    Ok(Outcome::Applied { revision, present })
}

/// 16 random bytes as 32 lowercase hex characters. A key is made from no name
/// and no path, so it tells nothing and never has to change.
pub fn new_key() -> String {
    format!("{:032x}", rand::random::<u128>())
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::Path;

    use super::super::model::{BATCH_OPS, Model};
    use super::super::settings::Settings;
    use super::super::testing::{Locked, is_superuser, put};
    use super::super::walk::walk_for_tests;
    use super::*;

    /// The backend's rules in memory, with every request that came in.
    #[derive(Default)]
    struct InMemory {
        model: RefCell<Model>,
        lists: RefCell<Vec<Value>>,
        applies: RefCell<Vec<Value>>,
        /// How many of the next batches find that another run was faster.
        conflicts: RefCell<u32>,
        /// Whether the map changes between any two pages.
        restless: bool,
        page_rows: usize,
    }

    impl InMemory {
        fn new() -> Self {
            Self {
                page_rows: 2_000,
                ..Self::default()
            }
        }

        fn bodies(&self) -> Vec<Value> {
            let lists = self.lists.borrow();
            let applies = self.applies.borrow();
            lists.iter().chain(applies.iter()).cloned().collect()
        }
    }

    impl MapBackend for InMemory {
        async fn list(&self, arguments: Value) -> Result<Value, ToolError> {
            self.lists.borrow_mut().push(arguments.clone());
            let mut model = self.model.borrow_mut();
            let from = arguments["cursor"].as_str().map_or(0, |cursor| {
                cursor.strip_prefix("row:").unwrap().parse().unwrap()
            });
            if self.restless && from > 0 {
                model.revision += 1;
            }
            let stored = model.stored();
            let rows: Vec<Value> = stored
                .rows
                .iter()
                .skip(from)
                .take(self.page_rows)
                .map(|row| {
                    json!({
                        "_key": row.key, "kind": match row.kind {
                            super::super::wire::RowKind::Folder => "folder",
                            super::super::wire::RowKind::File => "file",
                        },
                        "parent": row.parent, "name": row.name, "present": row.present,
                        "dev": row.dev, "ino": row.ino, "btime": row.btime,
                        "closed": row.closed, "repo": row.repo, "size": row.size,
                        "mtime": row.mtime, "link": row.link,
                        "first_seen": "2026-12-24T10:11:12.000000000Z",
                    })
                })
                .collect();
            let after = from + rows.len();
            let next = (after < stored.rows.len()).then(|| format!("row:{after}"));
            Ok(json!({
                "revision": stored.revision, "rows": rows, "next": next,
                "limits": {"batch_ops": BATCH_OPS, "list_limit": 2000},
            }))
        }

        async fn apply(&self, arguments: Value) -> Result<Value, ToolError> {
            self.applies.borrow_mut().push(arguments.clone());
            let refused = |code: &str, message: &str| {
                Err(ToolError {
                    code: code.into(),
                    message: message.into(),
                })
            };
            let mut model = self.model.borrow_mut();
            if *self.conflicts.borrow() > 0 {
                *self.conflicts.borrow_mut() -= 1;
                model.revision += 1;
            }
            let revision = arguments["revision"].as_u64().unwrap();
            if revision != model.revision {
                return refused("CONFLICT", "the map is at another revision");
            }
            let ops = arguments["ops"].as_array().unwrap();
            model
                .apply_batch(revision, ops)
                .or_else(|why| refused("INVALID_PARAMS", &why))
        }
    }

    /// Walks a tree that a test made, with no git configuration of the machine.
    fn walk(root: &Path, settings: &Settings) -> Walk {
        walk_for_tests(root, settings).unwrap()
    }

    async fn map(backend: &InMemory, root: &Path) -> Summary {
        run(backend, walk(root, &Settings::default()), false)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_run_pages_the_map_and_chains_the_revisions() {
        let dir = tempfile::tempdir().unwrap();
        for n in 0..4_500 {
            put(dir.path(), &format!("d/{n:04}"), "");
        }
        let backend = InMemory::new();
        let first = map(&backend, dir.path()).await;
        assert_eq!((first.stored, first.revision), (4_501, 3));
        assert_eq!((first.sent.ops.add, first.sent.batches), (4_501, 3));
        let revisions: Vec<_> = backend
            .applies
            .borrow()
            .iter()
            .map(|body| body["revision"].clone())
            .collect();
        assert_eq!(revisions, [0, 1, 2]);

        backend.lists.borrow_mut().clear();
        let second = map(&backend, dir.path()).await;
        let cursors: Vec<_> = backend
            .lists
            .borrow()
            .iter()
            .map(|body| body.get("cursor").cloned())
            .collect();
        assert_eq!(
            cursors,
            [None, Some(json!("row:2000")), Some(json!("row:4000"))]
        );
        assert_eq!(second.sent, Sent::default(), "a second run sends nothing");
        assert_eq!((second.stored, second.revision), (4_501, 3));
    }

    #[tokio::test]
    async fn a_conflict_starts_the_read_again_and_a_third_one_stops() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "");
        let backend = InMemory::new();
        *backend.conflicts.borrow_mut() = 2;
        let summary = map(&backend, dir.path()).await;
        assert_eq!((summary.stored, summary.sent.batches), (2, 1));
        assert_eq!(backend.lists.borrow().len(), 3);
        assert_eq!(backend.applies.borrow().len(), 3);

        let backend = InMemory::new();
        *backend.conflicts.borrow_mut() = 3;
        let walk = walk(dir.path(), &Settings::default());
        let error = format!("{:#}", run(&backend, walk, false).await.unwrap_err());
        assert!(
            error.contains("CONFLICT") && error.contains("3 batches"),
            "{error}"
        );
        assert_eq!(backend.applies.borrow().len(), 3);
        assert_eq!(backend.model.borrow().present(), 0);
    }

    #[tokio::test]
    async fn a_map_that_changes_between_its_pages_is_read_again() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "");
        let mut backend = InMemory::new();
        map(&backend, dir.path()).await;
        backend.lists.borrow_mut().clear();
        (backend.restless, backend.page_rows) = (true, 1);
        let walk = walk(dir.path(), &Settings::default());
        let error = run(&backend, walk, false).await.unwrap_err();
        assert!(error.to_string().contains("changed each time"), "{error}");
        assert_eq!(backend.lists.borrow().len(), 6);
    }

    #[tokio::test]
    async fn another_refusal_stops_the_run_with_its_code_and_text() {
        struct Refuses;
        impl MapBackend for Refuses {
            async fn list(&self, _: Value) -> Result<Value, ToolError> {
                Err(ToolError {
                    code: "ACCESS_DENIED".into(),
                    message: "this client holds no database".into(),
                })
            }
            async fn apply(&self, _: Value) -> Result<Value, ToolError> {
                unreachable!("nothing is sent after a refused read")
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let walk = walk(dir.path(), &Settings::default());
        let error = format!("{:#}", run(&Refuses, walk, false).await.unwrap_err());
        assert_eq!(
            error,
            "home_list: ACCESS_DENIED: this client holds no database"
        );
    }

    #[tokio::test]
    async fn a_dry_run_sends_no_apply() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "a/x", "");
        put(dir.path(), "a/y", "");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        backend.applies.borrow_mut().clear();
        std::fs::remove_file(dir.path().join("a/x")).unwrap();
        put(dir.path(), "b", "");
        let walk = walk(dir.path(), &Settings::default());
        let summary = run(&backend, walk, true).await.unwrap();
        assert!(backend.applies.borrow().is_empty());
        assert_eq!(summary.sent, Sent::default());
        let would_send = summary.would_send.unwrap();
        assert_eq!((would_send.add, would_send.gone), (1, 1));
        // What is stored now, and not what would be.
        assert_eq!((summary.stored, summary.revision), (3, 1));
        assert!(summary.dry_run);
    }

    /// The whole of what leaves the machine, field by field.
    #[tokio::test]
    async fn every_request_holds_only_listed_fields() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "Documents/a.md", "the text of a file");
        put(root, "Documents/letters/b.md", "the text of a file");
        put(root, "proj/.git/HEAD", "the text of a file");
        put(root, "proj/.gitignore", "marker-of-a-rule\n[z-a]\n");
        put(root, "Big/data", "the text of a file");
        put(root, "marker-private/marker-inside", "the text of a file");
        std::os::unix::fs::symlink("marker-link-target", root.join("link")).unwrap();
        let settings = Settings {
            private: vec!["marker-private".into(), "Documents/letters".into()],
            closed: vec!["Big".into()],
            ..Settings::default()
        };
        let backend = InMemory::new();
        let seen = walk(root, &settings);
        assert_eq!(seen.notices.len(), 1);
        run(&backend, seen, false).await.unwrap();
        // A second run with a changed tree, for the other ops.
        std::fs::rename(root.join("Documents"), root.join("Papers")).unwrap();
        std::fs::remove_file(root.join("link")).unwrap();
        put(root, "Papers/a.md", "the longer text of a file");
        let settings = Settings {
            private: vec!["marker-private".into(), "Papers/letters".into()],
            ..settings
        };
        let summary = run(&backend, walk(root, &settings), false).await.unwrap();
        let ops = &summary.sent.ops;
        assert_eq!((ops.moves, ops.change, ops.gone), (1, 1, 1));

        let within = |value: &Value, allowed: &[&str]| {
            for field in value.as_object().unwrap().keys() {
                assert!(allowed.contains(&field.as_str()), "{field} in {value}");
            }
        };
        for body in backend.applies.borrow().iter() {
            within(body, &["revision", "ops"]);
            for op in body["ops"].as_array().unwrap() {
                within(op, &["op", "key", "parent", "name", "node"]);
                if let Some(node) = op.get("node") {
                    within(
                        node,
                        &[
                            "kind", "dev", "ino", "btime", "size", "mtime", "link", "closed",
                            "repo",
                        ],
                    );
                }
            }
        }
        for body in backend.lists.borrow().iter() {
            within(body, &["limit", "cursor", "paths"]);
            assert_eq!(body["paths"], json!(false));
        }
        for body in backend.bodies() {
            let text = body.to_string();
            for marker in ["text of a file", "marker-", "letters", "data", "z-a"] {
                assert!(!text.contains(marker), "{marker} in {text}");
            }
        }
        let summary = serde_json::to_string(&summary).unwrap();
        for name in ["marker", "Papers", "Big", "letters"] {
            assert!(!summary.contains(name), "{summary}");
        }
    }

    /// S21: a folder is mapped, then listed as private. The next run takes its
    /// rows off the map, and names it in no request.
    #[tokio::test]
    async fn a_folder_made_private_later_leaves_no_row() {
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "diary/2026/may", "");
        put(dir.path(), "x", "");
        let backend = InMemory::new();
        assert_eq!(map(&backend, dir.path()).await.stored, 4);
        backend.applies.borrow_mut().clear();
        backend.lists.borrow_mut().clear();
        let settings = Settings {
            private: vec!["diary".into()],
            ..Settings::default()
        };
        let summary = run(&backend, walk(dir.path(), &settings), false)
            .await
            .unwrap();
        assert_eq!((summary.sent.ops.gone, summary.stored), (3, 1));
        let rows = backend.model.borrow().stored().rows;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].name, "x");
        for body in backend.bodies() {
            assert!(!body.to_string().contains("diary"), "{body}");
        }
    }

    #[tokio::test]
    async fn an_unreadable_file_is_mapped_without_being_opened() {
        if is_superuser() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        put(dir.path(), "shut", "12345");
        let _locked = Locked::new(dir.path().join("shut"));
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        let applies = backend.applies.borrow();
        assert_eq!(applies[0]["ops"][0]["node"]["size"], json!(5));
    }

    #[tokio::test]
    async fn the_root_path_never_leaves() {
        let dir = tempfile::Builder::new()
            .prefix("marker-root")
            .tempdir()
            .unwrap();
        put(dir.path(), "a/x", "");
        let backend = InMemory::new();
        map(&backend, dir.path()).await;
        for body in backend.bodies() {
            assert!(!body.to_string().contains("marker-root"), "{body}");
        }
    }

    #[tokio::test]
    async fn a_tree_of_20000_files_maps_in_bounded_batches() {
        let dir = tempfile::tempdir().unwrap();
        for folder in 0..100 {
            let folder = dir.path().join(format!("d{folder:02}"));
            std::fs::create_dir(&folder).unwrap();
            for file in 0..200 {
                std::fs::File::create(folder.join(format!("{file:03}"))).unwrap();
            }
        }
        let backend = InMemory::new();
        let summary = map(&backend, dir.path()).await;
        assert_eq!(summary.stored, 20_100);
        assert_eq!(
            summary.stored,
            summary.walked.folders + summary.walked.files
        );
        let sizes: Vec<_> = backend
            .applies
            .borrow()
            .iter()
            .map(|body| body["ops"].as_array().unwrap().len())
            .collect();
        assert_eq!(sizes.iter().max(), Some(&BATCH_OPS));
        assert_eq!(sizes.len(), 11);
    }

    #[tokio::test]
    async fn the_summary_counts_what_was_walked_and_sent() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        put(root, "a/x", "12");
        put(root, ".hidden/x", "");
        put(root, "proj/.git/HEAD", "");
        put(root, "proj/.gitignore", "[z-a]\n");
        std::os::unix::fs::symlink("a", root.join("link")).unwrap();
        super::super::testing::make_pipe(&root.join("pipe"));
        let summary = map(&InMemory::new(), root).await;
        let bytes = summary.sent.bytes;
        assert!(bytes > 0);
        let expected = json!({
            "walked": {"folders": 4, "files": 2, "links": 1, "closed": 2},
            "skipped": {"not_utf8": 0, "special": 1, "vanished": 0, "name_too_long": 0},
            "rules": {"left_out": 1, "notices": 1},
            "stored": 6,
            "sent": {"add": 6, "move": 0, "change": 0, "gone": 0, "back": 0,
                     "batches": 1, "bytes": bytes},
            "content_bytes_sent": 0, "revision": 1, "dry_run": false,
        });
        assert_eq!(serde_json::to_value(&summary).unwrap(), expected);
    }

    #[test]
    fn a_new_key_is_32_lowercase_hex_and_two_are_never_equal() {
        let keys: std::collections::HashSet<String> = (0..1_000).map(|_| new_key()).collect();
        assert_eq!(keys.len(), 1_000);
        for key in keys {
            let hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
            assert!(key.len() == 32 && key.bytes().all(hex), "{key}");
        }
    }
}

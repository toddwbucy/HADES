//! The comparison of a walk with the stored map (g13 step 1, design section 1).
//!
//! A row's place is the key of its folder and its name. So the comparison goes
//! from the home folder down and builds no path.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde_json::Value;

use super::settings::{KeyWay, Place, Settings, claude_place, holds_keys};
use super::walk::{Entry, Kind, Verdict, Walk, goes_only_on, join, on_the_way, verdict};
use super::wire::{
    ROOT_KEY, RowKind, Stored, StoredRow, add_op, back_op, change_op, gone_op, move_op,
};

/// What makes the stored map the same as the walk.
#[derive(Debug)]
pub struct Plan {
    /// In an order in which every first part of it leaves a valid map.
    pub ops: Vec<Value>,
    /// How many rows are present once all of it is applied.
    pub present_after: u64,
    /// The folders that could not be read this time and keep their rows.
    pub kept: Vec<Kept>,
    /// How many of the rows that go are listed as private in the settings now,
    /// or are inside a folder that is private or closed there. A folder without a
    /// mark, once `mapped` is written, is as a private one here and below.
    pub by_settings: u64,
    /// How many files that were read are gone once the plan is applied, and not
    /// because of the settings: those keep their reading.
    pub gone_and_read: u64,
    /// How many files that were read lose their text, because the settings make them
    /// private or closed now.
    pub taken_back: u64,
    /// The files of the walk that got a new key.
    new_files: Vec<usize>,
    /// The rows of files that were read and that nothing in the walk is, as far as
    /// place and identity tell. Another file may be one of them by its bytes.
    missing: Vec<usize>,
    /// How many ops take off a row that was gone already: a file that was read keeps
    /// its row, and the settings make its place private or closed now (g13 step 3).
    pub gone_before: u64,
}

/// A folder whose rows stay as they are, because this run could not read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kept {
    /// Its path below the mapped folder. For the person's own screen only.
    pub place: String,
    /// How many rows below it stay.
    pub rows: u64,
}

/// The tree on disk changed while it was walked.
#[derive(Debug, PartialEq, Eq)]
pub enum WalkChanged {
    /// Two walked folders are one folder on disk.
    TwoPlaces,
    /// A folder of the map was there when its own folder was listed, and was
    /// gone when the walk came to it.
    WentAway(String),
}

impl fmt::Display for WalkChanged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TwoPlaces => f.write_str(
                "one folder was met at two places, so nothing was sent. Either the tree changed \
                 during the walk, and another run is right, or the folder is mounted at both \
                 places, and one of them has to be unmounted",
            ),
            Self::WentAway(place) => write!(
                f,
                "the folder '{place}' was moved, replaced or deleted while the map was made, so \
                 nothing was sent. Start it again"
            ),
        }
    }
}

impl std::error::Error for WalkChanged {}

/// Device, inode and birth time. They prove a move on one machine.
type Identity<'a> = (u64, u64, Option<&'a str>);

fn walked(entry: &Entry) -> Identity<'_> {
    (entry.dev, entry.ino, entry.btime.as_deref())
}

/// `None` for a row whose numbers are none, which then never moves.
fn stored_identity(row: &StoredRow) -> Option<Identity<'_>> {
    let (dev, ino) = (row.dev.parse().ok()?, row.ino.parse().ok()?);
    Some((dev, ino, row.btime.as_deref()))
}

/// How a walked entry gets its row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Match {
    /// The row at the same place.
    Same(usize),
    /// A gone row: its last place is this one, or it has the same bytes.
    Back(usize),
    /// A present row from another place.
    Moved(usize),
    New,
}

/// The rows by place and by identity, and what the comparison has settled.
struct Rows<'a> {
    rows: &'a [StoredRow],
    by_key: HashMap<&'a str, usize>,
    present: HashMap<(&'a str, &'a str, RowKind), usize>,
    /// `None` when more than one gone row has the place.
    gone: HashMap<(&'a str, &'a str, RowKind), Option<usize>>,
    /// Of the present rows, with how many share the identity.
    identities: HashMap<Identity<'a>, (usize, usize)>,
    matched: Vec<bool>,
    /// The rows that something of the other kind took the place of.
    replaced: HashSet<usize>,
}

impl<'a> Rows<'a> {
    fn new(rows: &'a [StoredRow]) -> Self {
        let mut index = Self {
            rows,
            by_key: HashMap::with_capacity(rows.len()),
            present: HashMap::with_capacity(rows.len()),
            gone: HashMap::new(),
            identities: HashMap::with_capacity(rows.len()),
            matched: vec![false; rows.len()],
            replaced: HashSet::new(),
        };
        for (at, row) in rows.iter().enumerate() {
            index.by_key.insert(&row.key, at);
            let place = (row.parent.as_str(), row.name.as_str(), row.kind);
            if row.present {
                index.present.insert(place, at);
                if let Some(identity) = stored_identity(row) {
                    index.identities.entry(identity).or_insert((at, 0)).1 += 1;
                }
            } else {
                let only = index.gone.entry(place).or_insert(Some(at));
                if *only != Some(at) {
                    *only = None;
                }
            }
        }
        index
    }

    /// The row at the place of `entry`. One of the other kind there is marked
    /// as replaced.
    fn at_place(&mut self, parent: &str, entry: &Entry) -> Option<Match> {
        let kind = RowKind::of(entry);
        let other = match kind {
            RowKind::Folder => RowKind::File,
            RowKind::File => RowKind::Folder,
        };
        if let Some(&at) = self.present.get(&(parent, entry.name.as_str(), other)) {
            // It may have moved away from here already, as a folder one level
            // up or higher.
            if !self.matched[at] {
                self.replaced.insert(at);
            }
        }
        let place = (parent, entry.name.as_str(), kind);
        // A folder that has moved away left its place to this one.
        let same = self.present.get(&place).filter(|at| !self.matched[**at]);
        let found = match (same, self.gone.get(&place)) {
            (Some(at), _) => Match::Same(*at),
            (None, Some(Some(at))) => Match::Back(*at),
            _ => return None,
        };
        self.take(found);
        Some(found)
    }

    /// The present row that is the same file or folder at another place.
    fn moved(&mut self, entry: &Entry, walk: &HashMap<Identity<'_>, usize>) -> Option<Match> {
        let identity = walked(entry);
        let &(at, count) = self.identities.get(&identity)?;
        let row = &self.rows[at];
        let certain = match &entry.kind {
            Kind::Folder { .. } => entry.btime.is_some(),
            Kind::File { size, mtime, .. } => {
                entry.btime.is_some()
                    || (row.size == Some(*size) && row.mtime.as_ref() == Some(mtime))
            }
        };
        let alone = count == 1 && walk.get(&identity) == Some(&1);
        if !certain
            || !alone
            || row.kind != RowKind::of(entry)
            || self.matched[at]
            // A folder moves before anything of a replaced one goes, so it can
            // leave its own place to a file, or come out from below one. A file
            // moves after that, when its row would be gone.
            || (row.kind == RowKind::File && self.below_replaced(at))
        {
            return None;
        }
        self.take(Match::Moved(at));
        Some(Match::Moved(at))
    }

    fn take(&mut self, found: Match) {
        if let Match::Same(at) | Match::Back(at) | Match::Moved(at) = found {
            self.matched[at] = true;
        }
    }

    /// Whether the row, or a folder above it, had its place taken by the other
    /// kind. A folder that is matched is out of that, with all it holds.
    fn below_replaced(&self, row: usize) -> bool {
        let mut at = row;
        // A map with a ring in it is not walked for ever.
        for _ in 0..=self.rows.len() {
            if self.replaced.contains(&at) {
                return true;
            }
            match self.by_key.get(self.rows[at].parent.as_str()) {
                Some(&above) if !self.matched[above] => at = above,
                _ => return false,
            }
        }
        false
    }

    /// How many folders are above each row, for the rows of `of`.
    fn depths(&self, of: &[usize]) -> HashMap<usize, usize> {
        let mut depths: HashMap<usize, usize> = HashMap::new();
        for &row in of {
            let mut way = Vec::new();
            let mut at = Some(row);
            let mut depth = 0;
            while let Some(row) = at {
                if let Some(known) = depths.get(&row) {
                    depth = known + 1;
                    break;
                }
                if way.len() > self.rows.len() {
                    break;
                }
                way.push(row);
                at = self.by_key.get(self.rows[row].parent.as_str()).copied();
            }
            for row in way.into_iter().rev() {
                depths.insert(row, depth);
                depth += 1;
            }
        }
        depths
    }
}

/// The files that are worth hashing before the comparison is made again: a walked
/// file that has no row yet, of the size of a missing file that was read. A file of
/// any other size cannot have its bytes, so it is not opened (g13 step 3).
pub(crate) fn hash_candidates(walk: &Walk, plan: &Plan, stored: &Stored) -> Vec<usize> {
    let sizes: HashSet<u64> = plan
        .missing
        .iter()
        .filter_map(|row| stored.rows[*row].size)
        .collect();
    let of_size = |at: &usize| match walk.entries[*at].kind {
        // Empty files are all alike, and a link is not followed.
        Kind::File { size, link, .. } => size > 0 && !link && sizes.contains(&size),
        Kind::Folder { .. } => false,
    };
    plan.new_files.iter().copied().filter(of_size).collect()
}

/// Gives a missing file that was read to a walked file without a row that has the
/// same bytes: rule 3 of the design, after place and identity. That is how a file
/// keeps its key on a new machine, or when it was copied and the old one deleted.
///
/// Of several with one hash those of the same name belong together first. The rest
/// follow in the byte order of key and of name.
fn match_by_hash(
    entries: &[Entry],
    hashes: &HashMap<usize, String>,
    rows: &mut Rows<'_>,
    missing: &[usize],
    matches: &mut [Match],
) -> bool {
    let mut held: HashMap<&str, Vec<usize>> = HashMap::new();
    for &row in missing {
        if let Some(hash) = &rows.rows[row].content_hash {
            held.entry(hash).or_default().push(row);
        }
    }
    for held in held.values_mut() {
        held.sort_unstable_by(|a, b| rows.rows[*a].key.cmp(&rows.rows[*b].key));
    }
    let mut files: Vec<(usize, &str)> = hashes
        .iter()
        .filter(|(at, _)| matches[**at] == Match::New)
        .map(|(at, hash)| (*at, hash.as_str()))
        .collect();
    files.sort_unstable_by_key(|(at, _)| (entries[*at].name.as_bytes(), *at));
    let mut any = false;
    for same_name in [true, false] {
        for &(at, hash) in &files {
            let Some(held) = held.get_mut(hash).filter(|_| matches[at] == Match::New) else {
                continue;
            };
            let fits = |row: &usize| !same_name || rows.rows[*row].name == entries[at].name;
            let Some(row) = held.iter().position(fits).map(|found| held.remove(found)) else {
                continue;
            };
            matches[at] = match rows.rows[row].present {
                true => Match::Moved(row),
                false => Match::Back(row),
            };
            rows.take(matches[at]);
            any = true;
        }
    }
    any
}

/// The ops that take `stored` to `walk`. The same input always gives the same
/// ops, but for the keys that `new_key` draws.
///
/// `hashes` holds the SHA-256 of files of the walk, by their index. It is empty for
/// the first comparison, which says which files to hash ([`hash_candidates`]).
pub fn diff(
    walk: &Walk,
    settings: &Settings,
    stored: &Stored,
    hashes: &HashMap<usize, String>,
    new_key: &mut dyn FnMut() -> String,
) -> Result<Plan, WalkChanged> {
    // Where another disk starts on the way to a mark, as the walk had it.
    let settings = &*settings.with_marked(&walk.marked);
    let entries = &walk.entries;
    let mut identities: HashMap<Identity<'_>, usize> = HashMap::with_capacity(entries.len());
    let mut folders = HashSet::new();
    for entry in entries {
        *identities.entry(walked(entry)).or_default() += 1;
        let folder = matches!(entry.kind, Kind::Folder { .. });
        if folder && !folders.insert((entry.dev, entry.ino)) {
            return Err(WalkChanged::TwoPlaces);
        }
    }

    let mut rows = Rows::new(&stored.rows);
    let mut keys = vec![String::new(); entries.len()];
    let mut matches = vec![Match::New; entries.len()];
    if let Some(root) = keys.first_mut() {
        *root = ROOT_KEY.to_owned();
    }

    // Folders from the top down. A whole depth is looked at by place first, the
    // files too, because a file can have taken the place of a folder.
    let depths = by_depth(entries);
    for level in &depths {
        let mut open = Vec::new();
        for &at in level {
            let Some(parent) = entries[at].parent else {
                continue;
            };
            match rows.at_place(&keys[parent], &entries[at]) {
                Some(found) => matches[at] = found,
                None => open.push(at),
            }
        }
        for at in open {
            if matches!(entries[at].kind, Kind::Folder { .. })
                && let Some(found) = rows.moved(&entries[at], &identities)
            {
                matches[at] = found;
            }
        }
        for &at in level {
            if entries[at].parent.is_some() {
                keys[at] = match matches[at] {
                    Match::Same(row) | Match::Back(row) | Match::Moved(row) => {
                        stored.rows[row].key.clone()
                    }
                    Match::New => new_key(),
                };
            }
        }
    }
    // Files by identity, now that every folder is settled and every file was
    // compared by place. A key that was drawn for one is given up.
    for &at in depths.iter().flatten() {
        if matches[at] == Match::New
            && matches!(entries[at].kind, Kind::File { .. })
            && let Some(found @ Match::Moved(row)) = rows.moved(&entries[at], &identities)
        {
            matches[at] = found;
            keys[at] = stored.rows[row].key.clone();
        }
    }
    for (parent, name) in &walk.went_away {
        let place = (keys[*parent].as_str(), name.as_str(), RowKind::Folder);
        if rows
            .present
            .get(&place)
            .is_some_and(|at| !rows.matched[*at])
        {
            let place = join(&place_of(entries, *parent), name);
            return Err(WalkChanged::WentAway(place));
        }
    }
    let mut judged = judge(walk, settings, &rows, &matches);
    let mut missing = missing(&rows, &judged);
    if match_by_hash(entries, hashes, &mut rows, &missing, &mut matches) {
        for (at, found) in matches.iter().enumerate() {
            if let Match::Moved(row) | Match::Back(row) = found {
                keys[at].clone_from(&stored.rows[*row].key);
            }
        }
        missing.retain(|row| !rows.matched[*row]);
        judged = judge(walk, settings, &rows, &matches);
    }
    let mut plan = order(entries, stored, &rows, &matches, &keys, &depths, &judged);
    plan.kept = judged.kept_in;
    plan.by_settings = judged.by_settings;
    plan.gone_and_read = (0..stored.rows.len())
        .filter(|at| !rows.matched[*at] && stored.rows[*at].is_read())
        .filter(|at| !judged.kept.contains(at) && !judged.withheld.contains_key(at))
        .count() as u64;
    plan.taken_back = (judged.withheld.keys())
        .filter(|at| stored.rows[**at].is_read())
        .count() as u64;
    plan.missing = missing;
    plan.new_files = (0..entries.len())
        .filter(|at| matches[*at] == Match::New && matches!(entries[*at].kind, Kind::File { .. }))
        .collect();
    Ok(plan)
}

/// The rows of files that were read, and that the walk met neither at their place
/// nor by their identity.
///
/// Not among them: a file in a folder that could not be read, because it is likely
/// still there, and one that the settings keep private or closed now, because what
/// was read of it has to go whatever has the same bytes elsewhere. And, as for
/// [`Rows::moved`], one whose folder leaves the map before the files are settled.
fn missing(rows: &Rows<'_>, judged: &Judged) -> Vec<usize> {
    let is_missing = |at: &usize| {
        let row = &rows.rows[*at];
        !rows.matched[*at]
            && row.is_read()
            && row.content_hash.is_some()
            && !judged.kept.contains(at)
            && !judged.withheld.contains_key(at)
            && !rows.below_replaced(*at)
    };
    (0..rows.rows.len()).filter(is_missing).collect()
}

/// The path of an entry below the mapped folder.
fn place_of(entries: &[Entry], at: usize) -> String {
    let mut names = Vec::new();
    let mut at = &entries[at];
    while let Some(parent) = at.parent {
        names.push(at.name.as_str());
        at = &entries[parent];
    }
    names.reverse();
    names.join("/")
}

/// What becomes of the present rows that no entry has.
#[derive(Default)]
struct Judged {
    /// They stay as they are, and so do the folders they are in.
    kept: HashSet<usize>,
    kept_in: Vec<Kept>,
    /// How many go because the settings make them private or closed: see
    /// [`Plan::by_settings`].
    by_settings: u64,
    /// The rows that the settings take off the map, and why: `private` or `closed`.
    /// Also rows that are gone already, because they hold a name.
    withheld: HashMap<usize, &'static str>,
}

/// Judges each row that no entry has. A row that is gone already stays as it is,
/// unless the settings take it off.
///
/// Those below a folder that is open in the map and that this walk could not
/// read stay. What is in it is not known, and to take it off the map would give
/// all of it new keys. Every other one goes.
///
/// Privacy wins over keeping. The folder cannot be looked into, so the rules of
/// the walk are asked with the names of the rows, and with the device and inode
/// of a private folder. What is private goes with all below it, and of a folder
/// that is closed what is inside.
fn judge(walk: &Walk, settings: &Settings, rows: &Rows<'_>, matches: &[Match]) -> Judged {
    let mut judged = Judged::default();
    if (0..rows.rows.len()).all(|at| rows.matched[at]) {
        return judged;
    }
    let entry_of: HashMap<usize, usize> = matches
        .iter()
        .enumerate()
        .filter_map(|(at, found)| match found {
            Match::Same(row) | Match::Back(row) | Match::Moved(row) => Some((*row, at)),
            Match::New => None,
        })
        .collect();
    let mut unread: HashMap<usize, (usize, u64)> = HashMap::new();
    for (at, row) in rows.rows.iter().enumerate() {
        if rows.matched[at] {
            continue;
        }
        let present = row.present;
        // Up to the first folder that the walk met, or to the mapped one.
        let mut way = vec![at];
        let mut above = rows.by_key.get(row.parent.as_str()).copied();
        while let Some(folder) = above.filter(|folder| !rows.matched[*folder]) {
            // A map with a ring in it is not walked for ever.
            if way.len() > rows.rows.len() {
                break;
            }
            way.push(folder);
            above = rows.by_key.get(rows.rows[folder].parent.as_str()).copied();
        }
        let entry = above.and_then(|folder| entry_of.get(&folder).copied());
        let start = entry.unwrap_or(0);
        let start_entry = &walk.entries[start];
        let closed = match start_entry.kind {
            Kind::Folder { closed, .. } => closed,
            Kind::File { .. } => None,
        };
        let mut place = place_of(&walk.entries, start);
        let mut only_way = is_only_way(&place, settings);
        let mut stays = closed == Some("unreadable");
        // By its identity too: a folder of the settings that an ignore rule matches
        // as well has the reason "ignored".
        let identity = (start_entry.dev, start_entry.ino);
        let mut by_settings = closed == Some("settings") || walk.marked.closed.contains(&identity);
        let mut reason = "closed";
        // Apart from private and closed: a row that only loses its mark counts for
        // the stop, because one misspelled entry of `mapped` does that to a tree.
        let mut unmarked = false;
        let was = above.and_then(|folder| was_in_hidden(walk, rows, &entry_of, folder, &way));
        if let Some(was) = was {
            stays = false;
            by_settings |= was != Was::Unmarked;
            unmarked |= was == Was::Unmarked;
            if was == Was::Private {
                reason = "private";
            }
        }
        // The folders that the walk met on the way down, and then those of the rows.
        let mut walked_way = Vec::new();
        let mut at_entry = Some(start);
        while let Some((index, parent)) = at_entry.and_then(|at| {
            let entry = &walk.entries[at];
            Some((at, entry.parent?))
        }) {
            walked_way.push(index);
            at_entry = Some(parent);
        }
        let mut keys = KeyWay::default();
        let mut allowed = Place::On;
        let mut enter = |name: &str, identity| {
            if allowed != Place::Off {
                let marked = &walk.marked;
                (keys, allowed) = keys.enter(&marked.keys, &marked.claude, identity, name);
            }
            allowed
        };
        let mut held = Place::On;
        for &index in walked_way.iter().rev() {
            let entry = &walk.entries[index];
            held = enter(&entry.name, Some((entry.dev, entry.ino)));
        }
        for &step in way.iter().rev() {
            let row = &rows.rows[step];
            let inside = held;
            if row.kind == RowKind::Folder {
                let known = stored_identity(row).map(|(dev, ino, _)| (dev, ino));
                held = enter(&row.name, known);
            }
            // A file goes only from a folder that has its mark: one that has become
            // the way to a mark keeps its name and none of its files.
            let mut only_way_file =
                row.kind == RowKind::File && settings.place(&place) != Place::On;
            place = join(&place, &row.name);
            only_way_file |= row.kind == RowKind::File && settings.place(&place) == Place::Way;
            let is_in = |list: &[(u64, u64)]| {
                stored_identity(row)
                    .is_some_and(|(dev, ino, btime)| walk.marked.holds(list, (dev, ino), btime))
            };
            let off = settings.place(&place) == Place::Off;
            let not_mapped = is_in(&walk.marked.not_mapped) && settings.place(&place) != Place::Way;
            // A folder that holds keys, by its name or its identity, goes as a
            // private one, and so does a file that only its way holds.
            let holds = settings.mapped.is_some()
                && holds_keys(&place)
                && settings.place(&place) != Place::Way;
            let keyed = match row.kind {
                RowKind::Folder => held == Place::Off,
                RowKind::File => inside != Place::On,
            };
            let private =
                is_in(&walk.marked.private) || settings.private.contains(&place) || holds || keyed;
            let lost = only_way_file || not_mapped || off;
            let closed = step != at && is_in(&walk.marked.closed);
            // Not on another file system, as far as anyone knows.
            let verdict = verdict(&row.name, &place, 0, 0, settings);
            if private || lost || matches!(verdict, Verdict::Private) {
                reason = "private";
            }
            unmarked |= lost;
            stays &= !lost && !matches!(verdict, Verdict::Private);
            match verdict {
                _ if private || closed => (stays, by_settings) = (false, true),
                Verdict::Private => {}
                Verdict::Closed(reason) if step != at => {
                    stays = false;
                    by_settings |= reason == "settings";
                }
                Verdict::Closed(_) | Verdict::Open => {}
            }
            // The rule of the walk: see `Folder::way`.
            stays &= !only_way || on_the_way(&place, settings);
            only_way = goes_only_on(only_way, &row.name, &place, settings);
        }
        if (by_settings || unmarked) && !stays {
            judged.withheld.insert(at, reason);
        }
        if !present {
            continue;
        }
        judged.by_settings += u64::from(by_settings);
        if let Some(folder) = above.filter(|_| stays) {
            judged.kept.insert(at);
            unread.entry(folder).or_insert((start, 0)).1 += 1;
        }
    }
    let mut unread: Vec<_> = unread.into_iter().collect();
    unread.sort_unstable_by_key(|(_, (at, _))| *at);
    for (row, (at, count)) in unread {
        // The folder's own row stays open in the map with them.
        judged.kept.insert(row);
        judged.kept_in.push(Kept {
            place: place_of(&walk.entries, at),
            rows: count,
        });
    }
    judged
}

/// What [`was_in_hidden`] found.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Was {
    Private,
    Closed,
    /// A folder of `not_mapped`.
    Unmarked,
}

/// Whether what the map holds in the matched row `folder` is now in a private or
/// closed folder. A new folder that took the place of a renamed one has its row,
/// and what the row holds went with the renamed one.
///
/// A folder that holds keys counts as a private one. `way` are the rows from the one that is
/// asked about up to below `folder`, which [`claude_place`] judges by their names
/// when a folder above them is `.claude` now.
fn was_in_hidden(
    walk: &Walk,
    rows: &Rows<'_>,
    entry_of: &HashMap<usize, usize>,
    folder: usize,
    way: &[usize],
) -> Option<Was> {
    let mut at = Some(folder);
    // The names below `at`, the deepest first.
    let name = |row: &usize| rows.rows[*row].name.as_str();
    let mut below: Vec<&str> = way.iter().map(name).collect();
    // A map with a ring in it is not walked for ever.
    for _ in 0..=rows.rows.len() {
        let folder = at?;
        let row = &rows.rows[folder];
        if let Some((dev, ino, btime)) = stored_identity(row) {
            let marked = &walk.marked;
            let is_in = |list| marked.holds(list, (dev, ino), btime);
            if is_in(&marked.private) || marked.keys.contains(&(dev, ino)) {
                return Some(Was::Private);
            }
            if is_in(&marked.closed) {
                return Some(Was::Closed);
            }
            if marked.claude.contains(&(dev, ino)) {
                let down: Vec<&str> = below.iter().rev().copied().collect();
                if claude_place(&down) != Place::On {
                    return Some(Was::Private);
                }
            }
            // The walk met this very folder, so it is in nothing that is hidden.
            let entry = entry_of.get(&folder).map(|entry| &walk.entries[*entry]);
            if entry.is_some_and(|entry| (entry.dev, entry.ino) == (dev, ino)) {
                return None;
            }
            // Only for one that the walk did not meet: a folder that is not mapped
            // can be the way to a mark, and what was deleted there keeps its text.
            if is_in(&marked.not_mapped) {
                return Some(Was::Unmarked);
            }
        }
        below.push(&row.name);
        at = rows.by_key.get(row.parent.as_str()).copied();
    }
    None
}

/// Whether the folder at `place` is open only as the way down to an opened one.
fn is_only_way(place: &str, settings: &Settings) -> bool {
    let mut only_way = false;
    let mut at = String::new();
    for name in place.split('/').filter(|name| !name.is_empty()) {
        at = join(&at, name);
        only_way = goes_only_on(only_way, name, &at, settings);
    }
    only_way
}

/// The entries at each depth, in the byte order of their names.
fn by_depth(entries: &[Entry]) -> Vec<Vec<usize>> {
    let mut depth = vec![0; entries.len()];
    let mut depths: Vec<Vec<usize>> = Vec::new();
    for (at, entry) in entries.iter().enumerate() {
        if let Some(parent) = entry.parent {
            depth[at] = depth[parent] + 1;
        }
        if depths.len() <= depth[at] {
            depths.resize_with(depth[at] + 1, Vec::new);
        }
        depths[depth[at]].push(at);
    }
    for level in &mut depths {
        // Stable, so equal names keep the order of the walk.
        level.sort_by(|a, b| entries[*a].name.as_bytes().cmp(entries[*b].name.as_bytes()));
    }
    depths
}

/// Puts the ops in an order in which each finds its place free and its parent
/// open, so a run that is cut short leaves a valid map for the next one.
fn order(
    entries: &[Entry],
    stored: &Stored,
    rows: &Rows<'_>,
    matches: &[Match],
    keys: &[String],
    depths: &[Vec<usize>],
    judged: &Judged,
) -> Plan {
    let (kept, withheld) = (&judged.kept, &judged.withheld);
    let mut ops = Vec::new();
    let mut added = 0;

    let mut left: Vec<usize> = (0..stored.rows.len())
        .filter(|row| {
            let goes = stored.rows[*row].present && !rows.matched[*row] && !kept.contains(row);
            goes || withheld.contains_key(row)
        })
        .collect();
    let gone_before = left.iter().filter(|row| !stored.rows[**row].present);
    let gone_before = gone_before.count();
    let below = rows.depths(&left);
    left.sort_by_key(|row| (std::cmp::Reverse(below[row]), *row));
    let goes = |ops: &mut Vec<Value>, some: &dyn Fn(usize) -> bool| {
        for &row in left.iter().filter(|row| some(**row)) {
            ops.push(gone_op(&stored.rows[row].key, withheld.get(&row).copied()));
        }
    };
    let replaced: Vec<bool> = (0..stored.rows.len())
        .map(|row| {
            let goes = stored.rows[row].present || withheld.contains_key(&row);
            goes && !rows.matched[row] && rows.below_replaced(row)
        })
        .collect();
    let file_replaced =
        |row: usize| stored.rows[row].kind == RowKind::File && rows.replaced.contains(&row);

    // 1. A file whose place a folder takes. Nothing has to leave it first.
    goes(&mut ops, &file_replaced);

    let mut closing = Vec::new();
    let mut settle = |ops: &mut Vec<Value>, kind: RowKind| {
        for &at in depths.iter().flatten() {
            let entry = &entries[at];
            let Some(parent) = entry.parent.filter(|_| RowKind::of(entry) == kind) else {
                continue;
            };
            let (key, parent) = (keys[at].as_str(), keys[parent].as_str());
            let row = match matches[at] {
                Match::New => {
                    ops.push(add_op(key, parent, entry));
                    added += 1;
                    continue;
                }
                Match::Back(row) => {
                    let row = &stored.rows[row];
                    let stays = row.parent == parent && row.name == entry.name;
                    let place = (!stays).then_some((parent, entry.name.as_str()));
                    ops.push(back_op(key, place, entry));
                    added += 1;
                    continue;
                }
                Match::Moved(row) => {
                    ops.push(move_op(key, parent, &entry.name));
                    row
                }
                Match::Same(row) => row,
            };
            if !kept.contains(&row) && !stored.rows[row].is_as(entry) {
                let change = change_op(key, entry);
                match entry.kind {
                    Kind::Folder {
                        closed: Some(_), ..
                    } => closing.push(change),
                    _ => ops.push(change),
                }
            }
        }
    };
    // 2. Folders, a parent before what it holds. They come before the files, so
    //    a folder can leave one that is gone or that a file takes the place of.
    settle(&mut ops, RowKind::Folder);
    // 3. A folder whose place a file takes, with all it still holds.
    goes(&mut ops, &|row| replaced[row] && !file_replaced(row));
    // 4. Files.
    settle(&mut ops, RowKind::File);
    // 5. Everything else that is gone, the deepest first.
    goes(&mut ops, &|row| !replaced[row]);
    // 6. Folders that are closed now. The backend closes only an empty one.
    ops.append(&mut closing);

    let before = stored.rows.iter().filter(|row| row.present).count();
    Plan {
        ops,
        present_after: (before + gone_before - left.len() + added) as u64,
        kept: Vec::new(),
        by_settings: 0,
        gone_and_read: 0,
        taken_back: 0,
        new_files: Vec::new(),
        missing: Vec::new(),
        gone_before: gone_before as u64,
    }
}

#[cfg(test)]
pub(super) mod tests {
    use serde_json::json;

    use super::super::model::Model;
    use super::super::settings::Marked;
    use super::super::walk::Skipped;
    use super::*;

    pub fn walk_of(entries: Vec<Entry>) -> Walk {
        Walk {
            root: std::path::PathBuf::new(),
            entries,
            skipped: Skipped::default(),
            rules_left_out: 0,
            notices: Vec::new(),
            notices_left_out: 0,
            went_away: Vec::new(),
            marked: Marked::default(),
        }
    }

    /// The comparison without any hash, as most of these tests want it.
    fn diff(
        walk: &Walk,
        settings: &Settings,
        stored: &Stored,
        new_key: &mut dyn FnMut() -> String,
    ) -> Result<Plan, WalkChanged> {
        super::diff(walk, settings, stored, &HashMap::new(), new_key)
    }

    /// The bytes of a file, as its hash. Here they follow from the inode, so a test
    /// says which files are alike.
    pub fn hash_of(ino: u64) -> String {
        format!("bytes {}", ino % 100)
    }

    /// Both comparisons, as a run makes them.
    fn diff_hashed(
        walk: &Walk,
        settings: &Settings,
        stored: &Stored,
        new_key: &mut dyn FnMut() -> String,
    ) -> Result<Plan, WalkChanged> {
        let first = diff(walk, settings, stored, new_key)?;
        let hashes = hash_candidates(walk, &first, stored)
            .into_iter()
            .map(|at| (at, hash_of(walk.entries[at].ino)))
            .collect();
        super::diff(walk, settings, stored, &hashes, new_key)
    }

    fn none() -> Settings {
        Settings::default()
    }

    /// Keys in the order they are drawn, starting from `from`.
    fn keys_from(from: u128) -> impl FnMut() -> String {
        let mut next = from;
        move || {
            next += 1;
            format!("{next:032x}")
        }
    }

    /// A tree that a test builds by path. An inode of its own is a file's or
    /// folder's identity, and its birth time follows from it.
    #[derive(Clone)]
    struct Tree(Vec<(String, Entry)>);

    impl Tree {
        fn new() -> Self {
            let root = Entry {
                parent: None,
                name: String::new(),
                dev: 1,
                ino: 1,
                btime: Some(time(1)),
                kind: FOLDER,
            };
            Self(vec![(String::new(), root)])
        }

        fn put(mut self, path: &str, ino: u64, kind: Kind) -> Self {
            let (above, name) = path.rsplit_once('/').unwrap_or(("", path));
            let parent = self.0.iter().position(|(path, _)| path == above);
            let entry = Entry {
                parent: Some(parent.unwrap_or_else(|| panic!("no folder {above}"))),
                name: name.to_owned(),
                dev: 1,
                ino,
                btime: Some(time(ino)),
                kind,
            };
            self.0.push((path.to_owned(), entry));
            self
        }

        fn folder(self, path: &str, ino: u64) -> Self {
            self.put(path, ino, FOLDER)
        }

        fn closed(self, path: &str, ino: u64) -> Self {
            let closed = Some("settings");
            self.put(
                path,
                ino,
                Kind::Folder {
                    closed,
                    repo: false,
                },
            )
        }

        fn file(self, path: &str, ino: u64) -> Self {
            self.put(path, ino, file(1))
        }

        fn edit(mut self, path: &str, change: impl FnOnce(&mut Entry)) -> Self {
            let found = self.0.iter_mut().find(|(at, _)| at == path).unwrap();
            change(&mut found.1);
            self
        }

        fn walk(&self) -> Walk {
            walk_of(self.0.iter().map(|(_, entry)| entry.clone()).collect())
        }
    }

    const FOLDER: Kind = Kind::Folder {
        closed: None,
        repo: false,
    };

    fn file(size: u64) -> Kind {
        Kind::File {
            size,
            mtime: time(size),
            link: false,
        }
    }

    fn time(n: u64) -> String {
        format!("2026-12-24T10:11:12.{n:09}Z")
    }

    /// The map after a first run over this tree.
    fn mapped(tree: &Tree) -> Model {
        let mut model = Model::default();
        run(&mut model, tree, 0);
        model
    }

    /// Applies the plan one op at a time, so every first part of it is seen to
    /// leave a map that the rules accept. Checks what the whole plan promises.
    fn run(model: &mut Model, tree: &Tree, from: u128) -> Vec<Value> {
        let walk = tree.walk();
        let plan = diff_hashed(&walk, &none(), &model.stored(), &mut keys_from(from)).unwrap();
        for op in &plan.ops {
            let changed = model.apply(op).unwrap_or_else(|why| {
                panic!("{op} was refused: {why}\nin {:#?}", plan.ops);
            });
            assert!(changed, "{op} had nothing to do");
        }
        assert_eq!(model.present() as u64, plan.present_after);
        assert_eq!(plan.present_after, walk.entries.len() as u64 - 1);
        assert_eq!(model.paths(), paths(tree));
        let again = diff_hashed(&walk, &none(), &model.stored(), &mut keys_from(1 << 100)).unwrap();
        assert!(again.ops.is_empty(), "a second run sends {:#?}", again.ops);
        plan.ops
    }

    fn paths(tree: &Tree) -> Vec<String> {
        let mut paths: Vec<String> = tree.0[1..].iter().map(|(path, _)| path.clone()).collect();
        paths.sort();
        paths
    }

    /// The word of each op, and the path its key had before or has after.
    fn told(ops: &[Value]) -> Vec<&str> {
        ops.iter().map(|op| op["op"].as_str().unwrap()).collect()
    }

    #[test]
    fn an_empty_map_gets_one_add_for_each_entry_parents_first() {
        let tree = Tree::new()
            .folder("b", 2)
            .file("b/x", 3)
            .folder("a", 4)
            .closed("a/shut", 5);
        let ops = run(&mut Model::default(), &tree, 0);
        assert_eq!(told(&ops), ["add"; 4]);
        let names: Vec<_> = ops.iter().map(|op| op["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["a", "b", "shut", "x"]);
        // The same two always give the same plan.
        assert_eq!(ops, run(&mut Model::default(), &tree, 0));
    }

    #[test]
    fn a_second_run_sends_nothing() {
        // `run` checks it after every plan of these tests as well.
        let tree = Tree::new().folder("a", 2).file("a/x", 3);
        let mut model = mapped(&tree);
        assert!(run(&mut model, &tree, 100).is_empty());
    }

    #[test]
    fn an_edited_file_is_a_change() {
        let tree = Tree::new().file("x", 2);
        let mut model = mapped(&tree);
        let key = model.key("x");
        let ops = run(&mut model, &tree.edit("x", |x| x.kind = file(9)), 100);
        assert_eq!(told(&ops), ["change"]);
        assert_eq!(model.key("x"), key);
    }

    #[test]
    fn a_deleted_file_is_gone() {
        let mut model = mapped(&Tree::new().file("x", 2).file("y", 3));
        assert_eq!(
            told(&run(&mut model, &Tree::new().file("y", 3), 100)),
            ["gone"]
        );
    }

    #[test]
    fn a_renamed_file_is_a_move_and_keeps_its_key() {
        let mut model = mapped(&Tree::new().file("x", 2));
        let key = model.key("x");
        let ops = run(&mut model, &Tree::new().file("y", 2), 100);
        assert_eq!(told(&ops), ["move"]);
        assert_eq!(model.key("y"), key);
    }

    #[test]
    fn a_moved_folder_is_one_move_and_nothing_below_it_is_sent() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("a/b", 3)
            .folder("a/b/c", 4)
            .file("a/b/c/x", 5)
            .folder("z", 6);
        let after = Tree::new()
            .folder("a", 2)
            .folder("z", 6)
            .folder("z/b", 3)
            .folder("z/b/c", 4)
            .file("z/b/c/x", 5);
        let mut model = mapped(&before);
        assert_eq!(told(&run(&mut model, &after, 100)), ["move"]);
    }

    /// The step's own check, without a server: a top folder is renamed, and the
    /// next run sends one change however much is below it.
    #[test]
    fn a_renamed_top_folder_is_one_op() {
        let tree = |top: &str| {
            let mut entries = Tree::new().folder(top, 2).walk().entries;
            for n in 0..20_000 {
                entries.push(Entry {
                    parent: Some(1),
                    name: format!("f{n:05}"),
                    dev: 1,
                    ino: 10 + n,
                    btime: Some(time(10 + n)),
                    kind: file(1),
                });
            }
            walk_of(entries)
        };
        let mut model = Model::default();
        let first = diff(&tree("old"), &none(), &model.stored(), &mut keys_from(0)).unwrap();
        for op in &first.ops {
            model.apply(op).unwrap();
        }
        let plan = diff(
            &tree("new"),
            &none(),
            &model.stored(),
            &mut keys_from(1 << 100),
        )
        .unwrap();
        assert_eq!(told(&plan.ops), ["move"]);
        assert_eq!(plan.present_after, 20_001);
    }

    #[test]
    fn what_is_inside_a_moved_folder_is_matched_by_its_key() {
        let mut model = mapped(&Tree::new().folder("a", 2).file("a/x", 3).file("a/y", 4));
        let after = Tree::new()
            .folder("b", 2)
            .file("b/x", 3)
            .file("b/y", 4)
            .edit("b/x", |x| x.kind = file(9));
        assert_eq!(told(&run(&mut model, &after, 100)), ["move", "change"]);
    }

    #[test]
    fn a_moved_and_edited_file_keeps_its_key() {
        let mut model = mapped(&Tree::new().file("x", 2));
        let key = model.key("x");
        let after = Tree::new().file("y", 2).edit("y", |y| y.kind = file(9));
        assert_eq!(told(&run(&mut model, &after, 100)), ["move", "change"]);
        assert_eq!(model.key("y"), key);
    }

    #[test]
    fn a_file_saved_by_moving_the_old_one_aside_keeps_its_key() {
        let mut model = mapped(&Tree::new().file("a.pdf", 5));
        let key = model.key("a.pdf");
        let after = Tree::new().file("a.pdf", 9).file("a.pdf.bak", 5);
        assert_eq!(told(&run(&mut model, &after, 100)), ["change", "add"]);
        assert_eq!(model.key("a.pdf"), key);
    }

    #[test]
    fn a_file_moved_out_of_a_deleted_folder_keeps_its_key() {
        let mut model = mapped(&Tree::new().folder("a", 2).file("a/x", 3));
        let key = model.key("a/x");
        let ops = run(&mut model, &Tree::new().file("x", 3), 100);
        assert_eq!(told(&ops), ["move", "gone"]);
        assert_eq!(model.key("x"), key);
    }

    #[test]
    fn a_file_moved_into_a_new_folder_follows_that_folders_add() {
        let mut model = mapped(&Tree::new().file("x", 3));
        let ops = run(&mut model, &Tree::new().folder("z", 2).file("z/x", 3), 100);
        assert_eq!(told(&ops), ["add", "move"]);
    }

    #[test]
    fn a_file_replaced_by_a_folder_of_the_same_name_is_gone_then_add() {
        let mut model = mapped(&Tree::new().file("x", 3));
        let after = Tree::new().folder("x", 4).file("x/y", 5);
        assert_eq!(told(&run(&mut model, &after, 100)), ["gone", "add", "add"]);
    }

    /// The moves out of it come before the folder is gone, and the file comes
    /// after it.
    #[test]
    fn a_folder_replaced_by_a_file_lets_its_folders_leave_first() {
        let before = Tree::new()
            .folder("m", 2)
            .folder("m/z", 3)
            .folder("m/z/y", 4)
            .file("m/z/y/f", 5)
            .file("m/z/old", 6);
        let after = Tree::new()
            .folder("m", 2)
            .file("m/z", 7)
            .folder("y", 4)
            .file("y/f", 5);
        let ops = run(&mut mapped(&before), &after, 100);
        assert_eq!(told(&ops), ["move", "gone", "gone", "add"]);
    }

    /// `mv proj Media/proj && ln -s Media/proj proj`: the folder and all below it
    /// keep their keys, and only the link is new.
    #[test]
    fn a_folder_that_left_a_link_at_its_place_is_a_move() {
        let before = Tree::new()
            .folder("Media", 2)
            .folder("proj", 3)
            .folder("proj/src", 4)
            .file("proj/src/a", 5)
            .file("proj/b", 6);
        let after = Tree::new()
            .folder("Media", 2)
            .folder("Media/proj", 3)
            .folder("Media/proj/src", 4)
            .file("Media/proj/src/a", 5)
            .file("Media/proj/b", 6)
            .file("proj", 7);
        let ops = run(&mut mapped(&before), &after, 100);
        assert_eq!(told(&ops), ["move", "add"]);
        // And back again.
        let mut model = mapped(&after);
        assert_eq!(told(&run(&mut model, &before, 200)), ["gone", "move"]);
    }

    /// The inner folder comes out of a folder that a file took the place of, and
    /// takes that one in.
    #[test]
    fn a_replaced_folder_can_move_into_the_one_that_it_held() {
        let before = Tree::new().folder("a", 2).folder("a/b", 3).file("a/x", 4);
        let after = Tree::new()
            .file("a", 9)
            .folder("b", 3)
            .folder("b/a", 2)
            .file("b/a/x", 4);
        let ops = run(&mut mapped(&before), &after, 100);
        assert_eq!(told(&ops), ["move", "move", "add"]);
    }

    const UNREADABLE: Kind = Kind::Folder {
        closed: Some("unreadable"),
        repo: false,
    };

    fn run_kept(model: &mut Model, tree: &Tree, settings: &Settings) -> Plan {
        apply_kept(model, tree, settings, 900)
    }

    fn run_kept_from(model: &mut Model, tree: &Tree, from: u128) {
        apply_kept(model, tree, &none(), from);
    }

    /// Applies the plan of a walk that could not read every folder.
    fn apply_kept(model: &mut Model, tree: &Tree, settings: &Settings, from: u128) -> Plan {
        let plan = diff_hashed(
            &tree.walk(),
            settings,
            &model.stored(),
            &mut keys_from(from),
        )
        .unwrap();
        for op in &plan.ops {
            let changed = model.apply(op).unwrap_or_else(|why| {
                panic!("{op} was refused: {why}\nin {:#?}", plan.ops);
            });
            assert!(changed, "{op} had nothing to do");
        }
        assert_eq!(model.present() as u64, plan.present_after);
        plan
    }

    #[test]
    fn a_folder_that_cannot_be_read_this_time_keeps_its_rows() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("a/b", 3)
            .file("a/b/x", 4)
            .file("a/y", 5);
        let mut model = mapped(&before);
        let stored = model.stored().rows;
        let plan = run_kept(&mut model, &Tree::new().put("a", 2, UNREADABLE), &none());
        assert!(plan.ops.is_empty(), "{:#?}", plan.ops);
        let kept = |place: &str, rows| Kept {
            place: place.into(),
            rows,
        };
        assert_eq!(plan.kept, [kept("a", 3)]);
        assert_eq!(model.stored().rows, stored);
        assert!(run(&mut model, &before, 100).is_empty());

        // Renamed as well: the new name is sent, and what is below it stays.
        let plan = run_kept(&mut model, &Tree::new().put("z", 2, UNREADABLE), &none());
        assert_eq!(told(&plan.ops), ["move"]);
        assert_eq!(plan.kept, [kept("z", 3)]);
        assert_eq!(model.paths(), ["z", "z/b", "z/b/x", "z/y"]);

        // What left it is followed, and an empty one is closed as any other.
        let after = Tree::new()
            .put("z", 2, UNREADABLE)
            .folder("b", 3)
            .file("y", 5);
        let after = after.file("b/x", 4);
        let plan = run_kept(&mut model, &after, &none());
        assert_eq!(told(&plan.ops), ["move", "move", "change"]);
        assert!(plan.kept.is_empty());
    }

    /// Privacy wins over keeping. The names in the map decide, because the
    /// folder cannot be looked into.
    #[test]
    fn a_private_folder_in_one_that_cannot_be_read_leaves_the_map() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("a/diary", 3)
            .folder("a/diary/2026", 4)
            .file("a/diary/2026/may", 5)
            .folder("a/big", 6)
            .file("a/big/data", 7)
            .folder("a/.app", 8)
            .file("a/.app/conf", 9)
            .file("a/y", 10);
        let shut = Tree::new().put("a", 2, UNREADABLE);
        let list = |entry: &str| vec![entry.to_owned()];
        let settings = Settings {
            private: list("a/diary"),
            closed: list("a/big"),
            open: list("a/.app"),
            ..Settings::default()
        };
        let mut model = mapped(&before);
        let plan = run_kept(&mut model, &shut, &settings);
        assert_eq!(told(&plan.ops), ["gone"; 4]);
        assert_eq!(
            model.paths(),
            ["a", "a/.app", "a/.app/conf", "a/big", "a/y"]
        );
        assert_eq!(plan.kept[0].rows, 4);
        // A hidden folder that no entry opens any more is as a closed one.
        run_kept(&mut model, &shut, &none());
        assert_eq!(model.paths(), ["a", "a/.app", "a/big", "a/y"]);

        // Private under another name, which its device and inode tell.
        let mut model = mapped(&before);
        let mut walk = shut.walk();
        walk.marked.private = vec![(1, 3)];
        let plan = diff(&walk, &none(), &model.stored(), &mut keys_from(900)).unwrap();
        for op in &plan.ops {
            model.apply(op).unwrap();
        }
        assert!(!model.paths().iter().any(|path| path.contains("diary")));
    }

    /// The rule of the walk for a folder that is only the way down to an opened
    /// one: nothing else in it is on the map.
    #[test]
    fn a_narrowed_open_entry_holds_in_a_folder_that_cannot_be_read() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("a/.config", 3)
            .folder("a/.config/app", 4)
            .file("a/.config/app/conf", 5)
            .folder("a/.config/other", 6)
            .file("a/.config/other/x", 7)
            .file("a/.config/file", 8)
            .file("a/y", 9);
        let open = |entry: &str| Settings {
            open: vec![entry.to_owned()],
            ..none()
        };
        let mut model = mapped(&before);
        let shut = Tree::new().put("a", 2, UNREADABLE);
        assert!(
            run_kept(&mut model, &shut, &open("a/.config"))
                .ops
                .is_empty()
        );
        run_kept(&mut model, &shut, &open("a/.config/app"));
        let left = [
            "a",
            "a/.config",
            "a/.config/app",
            "a/.config/app/conf",
            "a/y",
        ];
        assert_eq!(model.paths(), left);

        // The folder that cannot be read is itself on the way.
        let mut model = mapped(&before);
        let shut = Tree::new().folder("a", 2).put("a/.config", 3, UNREADABLE);
        run_kept(&mut model, &shut.file("a/y", 9), &open("a/.config/app"));
        assert_eq!(model.paths(), left);
    }

    /// `mv a b`, with `b` private or closed, and a new `a` that cannot be read. The
    /// place matches, and what the map holds below it is in `b`.
    #[test]
    fn a_replacement_that_cannot_be_read_keeps_no_name_of_a_folder_hidden_since() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("a/sub", 3)
            .file("a/sub/x", 4)
            .file("a/y", 5);
        // Itself unreadable, a new folder in it that is, and one that can be read.
        let shut = Tree::new().put("a", 9, UNREADABLE);
        let deeper = Tree::new().folder("a", 9).put("a/sub", 8, UNREADABLE);
        let open = Tree::new().folder("a", 9);
        let run = |tree: &Tree, private: Vec<(u64, u64)>, closed: Vec<(u64, u64)>| {
            let mut model = mapped(&before);
            let key = model.key("a");
            let mut walk = tree.walk();
            walk.marked = Marked {
                private,
                closed,
                ..Marked::default()
            };
            let plan = diff(&walk, &none(), &model.stored(), &mut keys_from(900)).unwrap();
            for op in &plan.ops {
                model.apply(op).unwrap();
            }
            assert_eq!(model.key("a"), key);
            (model.paths(), plan.by_settings)
        };
        for (tree, left, gone) in [
            (&shut, vec!["a"], 3),
            (&deeper, vec!["a", "a/sub"], 2),
            (&open, vec!["a"], 3),
        ] {
            let left: Vec<String> = left.into_iter().map(str::to_owned).collect();
            assert_eq!(run(tree, vec![(1, 2)], vec![]), (left.clone(), gone));
            assert_eq!(run(tree, vec![], vec![(1, 2)]), (left, gone));
        }
        // Hidden is something else: the names stay, as for any unreadable folder.
        assert_eq!(run(&shut, vec![(1, 77)], vec![]).0.len(), 4);

        // `sub` left `a` before that, and the walk met it, so it is not in `b`.
        let out = shut.put("c", 3, UNREADABLE);
        let (paths, gone) = run(&out, vec![(1, 2)], vec![]);
        assert_eq!(
            (paths, gone),
            (["a", "c", "c/x"].map(str::to_owned).to_vec(), 1)
        );
    }

    #[test]
    fn what_goes_because_of_the_settings_is_counted_apart() {
        let before = Tree::new()
            .folder("diary", 2)
            .folder("diary/2026", 3)
            .file("diary/2026/may", 4)
            .folder("big", 5)
            .file("big/data", 6)
            .folder("old", 7)
            .file("old/x", 8)
            .file("y", 9);
        let settings = Settings {
            private: vec!["diary".into()],
            closed: vec!["big".into()],
            ..none()
        };
        let by_settings = |tree: &Tree, private: Vec<(u64, u64)>, settings: &Settings| {
            let mut walk = tree.walk();
            walk.marked.private = private;
            let stored = mapped(&before).stored();
            diff(&walk, settings, &stored, &mut keys_from(900))
                .unwrap()
                .by_settings
        };
        // Three of diary and one in big. Those of old went for another reason.
        let after = Tree::new().closed("big", 5).file("y", 9);
        assert_eq!(by_settings(&after, vec![], &settings), 4);
        // A closed folder that is not there is no folder that was closed.
        assert_eq!(by_settings(&Tree::new(), vec![], &settings), 4);
        // Renamed and private since, which its device and inode tell.
        assert_eq!(by_settings(&after, vec![(1, 2)], &none()), 4);
        // What is private inside a folder that moved.
        let moved = Tree::new().folder("new", 2).closed("big", 5).file("y", 9);
        let settings = Settings {
            private: vec!["new/2026".into()],
            ..none()
        };
        assert_eq!(by_settings(&moved, vec![], &settings), 3);
        // A folder that is closed for another reason is not in the settings.
        let hidden = Kind::Folder {
            closed: Some("ignored"),
            repo: false,
        };
        let after = Tree::new().put("diary", 2, hidden);
        assert_eq!(by_settings(&after, vec![], &none()), 0);
        // Neither is a hidden one that no entry opens any more.
        let stored = mapped(&Tree::new().folder(".app", 2).file(".app/x", 3)).stored();
        let walk = Tree::new().walk();
        let plan = diff(&walk, &none(), &stored, &mut keys_from(900)).unwrap();
        assert_eq!((plan.ops.len(), plan.by_settings), (2, 0));
    }

    /// What was read of a file goes with it only when the settings say so, and then
    /// also for a file that the disk lost before (g13 step 3).
    #[test]
    fn what_the_settings_take_back_goes_with_a_reason_and_leaves_no_row() {
        let before = Tree::new()
            .folder("diary", 2)
            .folder("diary/2026", 3)
            .file("diary/2026/may", 4)
            .file("diary/2026/june", 5)
            .folder("big", 6)
            .file("big/data", 7)
            .file("big/lost", 8)
            .file("y", 9)
            .file("z", 10);
        let mut model = mapped(&before);
        for path in [
            "diary/2026/may",
            "diary/2026/june",
            "big/data",
            "big/lost",
            "y",
            "z",
        ] {
            model.set_read(path);
        }
        // Lost, with a reading that stays: no op has a reason.
        let after = Tree::new()
            .folder("diary", 2)
            .folder("diary/2026", 3)
            .file("diary/2026/may", 4)
            .folder("big", 6)
            .file("big/data", 7)
            .file("z", 10);
        let plan = run_kept(&mut model, &after, &none());
        assert_eq!(told(&plan.ops), ["gone"; 3]);
        assert!(plan.ops.iter().all(|op| op.get("reason").is_none()));
        assert_eq!(model.stored().rows.len(), 9);

        let settings = Settings {
            private: vec!["diary".into()],
            closed: vec!["big".into()],
            ..none()
        };
        let hidden = Tree::new().closed("big", 6).file("z", 10);
        let plan = run_kept(&mut model, &hidden, &settings);
        let reasons = |reason: &str| {
            let ops = plan.ops.iter();
            ops.filter(|op| op["reason"] == reason).count()
        };
        assert_eq!((reasons("private"), reasons("closed")), (4, 2));
        assert_eq!((plan.by_settings, plan.gone_before), (4, 2));
        // `y` was only deleted, so its row and its reading stay.
        let names = model.stored().rows.into_iter().map(|row| row.name);
        let mut names: Vec<String> = names.collect();
        names.sort();
        assert_eq!(names, ["big", "y", "z"]);
        assert!(run_kept(&mut model, &hidden, &settings).ops.is_empty());
    }

    /// A disk gives the number of a deleted folder to a new one.
    #[test]
    fn a_new_private_folder_with_the_number_of_a_deleted_one_takes_no_reading_back() {
        let mut model = mapped(&Tree::new().folder("old", 2).file("old/paper", 3));
        model.set_read("old/paper");
        let run = |model: &Model, born: &str| {
            let mut walk = Tree::new().walk();
            walk.marked.private = vec![(1, 2)];
            walk.marked.born = vec![((1, 2), born.to_owned())];
            diff(&walk, &none(), &model.stored(), &mut keys_from(900)).unwrap()
        };
        let renamed = run(&model, &time(2));
        assert_eq!(renamed.by_settings, 2);
        assert!(renamed.ops.iter().all(|op| op["reason"] == "private"));
        let another = run(&model, &time(77));
        assert_eq!((another.ops.len(), another.by_settings), (2, 0));
        assert!(another.ops.iter().all(|op| op.get("reason").is_none()));
    }

    #[test]
    fn a_folder_of_the_map_that_went_away_during_the_walk_stops_the_run() {
        let model = mapped(&Tree::new().folder("a", 2).folder("a/b", 3).file("a/b/x", 4));
        let check = |tree: &Tree, name: &str| {
            let mut walk = tree.walk();
            walk.went_away = vec![(1, name.to_owned())];
            diff(&walk, &none(), &model.stored(), &mut keys_from(900))
        };
        let without = Tree::new().folder("a", 2);
        let changed = WalkChanged::WentAway("a/b".into());
        assert_eq!(check(&without, "b").unwrap_err(), changed);
        // A temporary folder that no map holds is no reason to stop.
        assert!(check(&without, "tmp").is_ok());
        // The walk met it again at its new place, so nothing is lost.
        let moved = without.folder("c", 3).file("c/x", 4);
        assert_eq!(told(&check(&moved, "b").unwrap().ops), ["move"]);
    }

    /// `mv proj old && mkdir proj`. The place decides first (rule 1 of the design),
    /// so the new folder takes over the key of `proj`. What was in it is found by
    /// its identity.
    #[test]
    fn a_new_folder_at_the_place_of_a_renamed_one_leaves_the_files_their_keys() {
        let before = Tree::new()
            .folder("proj", 2)
            .folder("proj/src", 3)
            .file("proj/src/a", 4)
            .file("proj/b", 5);
        let mut model = mapped(&before);
        let keys = ["proj", "proj/src", "proj/src/a", "proj/b"].map(|path| model.key(path));
        let after = Tree::new()
            .folder("proj", 9)
            .folder("old", 2)
            .folder("old/src", 3)
            .file("old/src/a", 4)
            .file("old/b", 5);
        let ops = run(&mut model, &after, 100);
        assert_eq!(told(&ops), ["add", "change", "move", "move"]);
        let found = ["proj", "old/src", "old/src/a", "old/b"].map(|path| model.key(path));
        assert_eq!(found, keys);
    }

    /// A file of the replaced folder is never matched. Here it took the
    /// folder's own place, and neither could go first.
    #[test]
    fn a_file_that_took_the_place_of_its_own_folder_is_new() {
        let mut model = mapped(&Tree::new().folder("z", 2).file("z/x", 3));
        let ops = run(&mut model, &Tree::new().file("z", 3), 100);
        assert_eq!(told(&ops), ["gone", "gone", "add"]);
    }

    #[test]
    fn a_gone_row_whose_place_fills_again_is_back() {
        let tree = Tree::new().folder("a", 2).file("a/x", 3);
        let mut model = mapped(&tree);
        // Something was read from it, so its row is kept when it goes.
        model.set_read("a/x");
        let key = model.key("a/x");
        run(&mut model, &Tree::new(), 100);
        let after = Tree::new().folder("a", 8).file("a/x", 9);
        assert_eq!(told(&run(&mut model, &after, 200)), ["back", "back"]);
        assert_eq!(model.key("a/x"), key);
    }

    /// The files that a run would hash.
    fn candidates(model: &Model, tree: &Tree) -> Vec<String> {
        let walk = tree.walk();
        let plan = diff(&walk, &none(), &model.stored(), &mut keys_from(900)).unwrap();
        let found = hash_candidates(&walk, &plan, &model.stored());
        found.iter().map(|at| tree.0[*at].0.clone()).collect()
    }

    /// Inodes that differ by a hundred stand for files of the same bytes.
    #[test]
    fn a_file_at_a_new_place_with_the_same_bytes_keeps_its_key() {
        let before = Tree::new().folder("a", 2).file("a/x", 3).folder("b", 4);
        let empty = Tree::new().folder("a", 2).folder("b", 4);
        // Copied to another folder under another name, and the old one deleted.
        let after = empty.clone().file("b/y", 103);
        let mut model = mapped(&before);
        model.set_read("a/x");
        let key = model.key("a/x");
        assert_eq!(told(&run(&mut model, &after, 100)), ["move", "change"]);
        assert_eq!(model.key("b/y"), key);

        // The same with a run between the two, which took the file off the map.
        let mut model = mapped(&before);
        model.set_read("a/x");
        run(&mut model, &empty, 100);
        let ops = run(&mut model, &after, 200);
        assert_eq!(told(&ops), ["back"]);
        assert_eq!(
            (&ops[0]["key"], &ops[0]["name"]),
            (&json!(key), &json!("y"))
        );
        assert_eq!(ops[0]["parent"], json!(model.key("b")));
        assert_eq!(model.key("b/y"), key);
    }

    #[test]
    fn another_file_of_the_same_size_is_new() {
        let mut model = mapped(&Tree::new().file("x", 3));
        model.set_read("x");
        let after = Tree::new().file("y", 104);
        assert_eq!(candidates(&model, &after), ["y"]);
        assert_eq!(told(&run(&mut model, &after, 100)), ["add", "gone"]);
        let larger = Tree::new().file("z", 105).edit("z", |z| z.kind = file(9));
        assert!(candidates(&model, &larger).is_empty());
    }

    #[test]
    fn a_copy_of_a_file_that_is_still_there_is_new() {
        let before = Tree::new().folder("a", 2).file("a/x", 3);
        let mut model = mapped(&before);
        model.set_read("a/x");
        let after = before.clone().file("y", 103);
        assert!(candidates(&model, &after).is_empty());
        // Nor when its folder cannot be read this time.
        let shut = Tree::new().put("a", 2, UNREADABLE).file("y", 103);
        assert!(candidates(&model, &shut).is_empty());
        assert_eq!(told(&run(&mut model, &after, 100)), ["add"]);
    }

    /// What was read of a private file goes, whatever has the same bytes elsewhere.
    #[test]
    fn a_copy_of_a_file_that_is_private_now_does_not_take_its_reading() {
        let mut model = mapped(&Tree::new().folder("diary", 2).file("diary/x", 3));
        model.set_read("diary/x");
        let private = Settings {
            private: vec!["diary".into()],
            ..none()
        };
        let walk = Tree::new().file("y", 103).walk();
        let stored = model.stored();
        let plan = diff(&walk, &private, &stored, &mut keys_from(900)).unwrap();
        assert!(hash_candidates(&walk, &plan, &stored).is_empty());
        let hashes = HashMap::from([(1, hash_of(103))]);
        let plan = super::diff(&walk, &private, &stored, &hashes, &mut keys_from(900)).unwrap();
        assert_eq!(told(&plan.ops), ["add", "gone", "gone"]);
        assert_eq!(plan.ops[1]["reason"], "private");
    }

    #[test]
    fn a_missing_file_without_a_reading_is_not_hashed() {
        let mut model = mapped(&Tree::new().file("x", 3));
        let after = Tree::new().file("y", 103);
        assert!(candidates(&model, &after).is_empty());
        assert_eq!(told(&run(&mut model, &after, 100)), ["add", "gone"]);
    }

    #[test]
    fn two_files_with_the_same_bytes_are_paired_by_name() {
        let before = Tree::new()
            .folder("a", 2)
            .file("a/m", 103)
            .file("a/x", 203)
            .file("a/y", 303);
        let mut model = mapped(&before);
        for path in ["a/m", "a/x", "a/y"] {
            model.set_read(path);
        }
        let keys = ["a/m", "a/x", "a/y"].map(|path| model.key(path));
        // By name alone each of the two comes to another key than by order.
        let after = Tree::new()
            .folder("b", 5)
            .file("b/k", 403)
            .file("b/m", 503)
            .file("b/z", 603);
        run(&mut model, &after, 100);
        assert_eq!(["b/m", "b/k", "b/z"].map(|path| model.key(path)), keys);
    }

    #[test]
    fn an_empty_file_is_never_matched_by_hash() {
        let empty = |x: &mut Entry| x.kind = file(0);
        let mut model = mapped(&Tree::new().file("x", 3).edit("x", empty));
        model.set_read("x");
        let after = Tree::new().file("y", 103).edit("y", empty);
        assert!(candidates(&model, &after).is_empty());
        assert_eq!(told(&run(&mut model, &after, 100)), ["add", "gone"]);
    }

    #[test]
    fn two_gone_rows_at_one_place_are_an_add() {
        let mut model = mapped(&Tree::new().file("x", 2));
        model.set_read("x");
        run(&mut model, &Tree::new(), 100);
        model.copy_gone_row("x", "f".repeat(32));
        let ops = run(&mut model, &Tree::new().file("x", 5), 200);
        assert_eq!(told(&ops), ["add"]);
    }

    #[test]
    fn two_hard_links_are_two_rows_and_never_a_move() {
        let mut model = mapped(&Tree::new().file("x", 2));
        let after = Tree::new().file("y", 2).file("z", 2);
        assert_eq!(told(&run(&mut model, &after, 100)), ["add", "add", "gone"]);
        // One of the two goes, and the other is no move either.
        let ops = run(&mut model, &Tree::new().file("w", 2), 200);
        assert_eq!(told(&ops), ["add", "gone", "gone"]);
    }

    #[test]
    fn a_reused_inode_with_another_birth_time_is_gone_and_add() {
        let mut model = mapped(&Tree::new().file("x", 2));
        let after = Tree::new()
            .file("y", 2)
            .edit("y", |y| y.btime = Some(time(77)));
        assert_eq!(told(&run(&mut model, &after, 100)), ["add", "gone"]);
    }

    #[test]
    fn without_a_birth_time_a_file_needs_size_and_time_and_a_folder_never_moves() {
        let no_birth = |tree: Tree, path| tree.edit(path, |entry| entry.btime = None);
        let before = no_birth(Tree::new().file("x", 2), "x");
        let same = no_birth(Tree::new().file("y", 2), "y");
        assert_eq!(told(&run(&mut mapped(&before), &same, 100)), ["move"]);
        let other = same.edit("y", |y| y.kind = file(9));
        assert_eq!(
            told(&run(&mut mapped(&before), &other, 100)),
            ["add", "gone"]
        );
        let before = no_birth(Tree::new().folder("a", 2), "a");
        let after = no_birth(Tree::new().folder("b", 2), "b");
        assert_eq!(
            told(&run(&mut mapped(&before), &after, 100)),
            ["add", "gone"]
        );
    }

    #[test]
    fn two_folders_with_one_identity_stop_the_run() {
        let walk = Tree::new().folder("a", 2).folder("b", 2).walk();
        let result = diff(&walk, &none(), &Stored::default(), &mut keys_from(0));
        assert_eq!(result.unwrap_err(), WalkChanged::TwoPlaces);
    }

    /// S21: the row of a folder that became private is taken off the map by the
    /// next run, as for a folder that was deleted. The walk has no entry for it.
    #[test]
    fn a_folder_made_private_takes_its_rows_off_the_map() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("diary", 3)
            .folder("diary/2026", 4)
            .file("diary/2026/may", 5);
        let mut model = mapped(&before);
        let ops = run(&mut model, &Tree::new().folder("a", 2), 100);
        assert_eq!(told(&ops), ["gone"; 3]);
        // No row is kept, not even one that is gone.
        let names: Vec<_> = model.stored().rows.into_iter().map(|r| r.name).collect();
        assert_eq!(names, ["a"]);
        for op in &ops {
            assert_eq!(op.as_object().unwrap().len(), 2, "no name is sent: {op}");
        }
    }

    /// The backend refuses to close a folder that still holds present rows.
    #[test]
    fn a_folder_that_is_closed_now_is_emptied_first() {
        let before = Tree::new()
            .folder("a", 2)
            .folder("a/b", 3)
            .file("a/b/x", 4)
            .file("a/keep", 5);
        let after = Tree::new().closed("a", 2).file("keep", 5);
        let mut model = mapped(&before);
        let ops = run(&mut model, &after, 100);
        assert_eq!(told(&ops), ["move", "gone", "gone", "change"]);
        // And opened again: the change comes before what is inside.
        let ops = run(&mut model, &before, 200);
        assert_eq!(told(&ops), ["change", "add", "move", "add"]);
    }

    #[test]
    fn two_folders_that_changed_places_with_what_holds_them() {
        let before = Tree::new().folder("a", 2).folder("a/b", 3).file("a/b/x", 4);
        let after = Tree::new().folder("b", 3).folder("b/a", 2).file("b/x", 4);
        let ops = run(&mut mapped(&before), &after, 100);
        assert_eq!(told(&ops), ["move", "move"]);
    }

    /// Random trees, each made from the one before by a few changes. [`run`]
    /// applies each plan op by op to the backend's rules.
    #[test]
    fn every_prefix_of_the_ops_leaves_a_valid_map() {
        let mut seed = 0x2026_1228_u64;
        let mut random = move |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        for round in 0..2_000_u128 {
            let mut model = Model::default();
            let mut nodes: Vec<Node> = Vec::new();
            let mut next_ino = 2;
            for step in 0..6_u128 {
                for _ in 0..1 + random(6) {
                    mutate(&mut nodes, &mut next_ino, &mut random);
                }
                let tree = tree_of(&nodes);
                let from = (round + 1) * 1_000 * (step + 1);
                // First a run that cannot read some of the folders.
                let mut seen = tree.clone();
                let folders = tree.0.iter().skip(1);
                let shut: Vec<String> = folders
                    .filter(|(_, entry)| entry.kind == FOLDER && random(4) == 0)
                    .map(|(path, _)| format!("{path}/"))
                    .collect();
                seen.0
                    .retain(|(path, _)| !shut.iter().any(|shut| path.starts_with(shut)));
                let seen = seen
                    .0
                    .iter()
                    .map(|(path, _)| path.clone())
                    .collect::<Vec<_>>();
                let seen = seen.iter().skip(1).fold(Tree::new(), |seen, path| {
                    let entry = &tree.0.iter().find(|(at, _)| at == path).unwrap().1;
                    let kind = match shut.contains(&format!("{path}/")) {
                        true => UNREADABLE,
                        false => entry.kind.clone(),
                    };
                    seen.put(path, entry.ino, kind)
                });
                run_kept_from(&mut model, &seen, from + 500);
                run(&mut model, &tree, from);
                if random(3) > 0 {
                    model.set_read_at(random(8));
                }
            }
        }
    }

    /// A folder or file of the random disk.
    struct Node {
        ino: u64,
        /// The inode of its folder, 1 for the root.
        parent: u64,
        name: &'static str,
        folder: bool,
        closed: bool,
        size: u64,
    }

    fn mutate(nodes: &mut Vec<Node>, ino: &mut u64, random: &mut impl FnMut(usize) -> usize) {
        const NAMES: [&str; 4] = ["p", "q", "r", "s"];
        let folders: Vec<u64> = std::iter::once(1)
            .chain(nodes.iter().filter(|n| n.folder).map(|n| n.ino))
            .collect();
        let parent = folders[random(folders.len())];
        let name = NAMES[random(NAMES.len())];
        let what = random(6);
        // Whatever holds the place makes room, with all it holds.
        let clear = |nodes: &mut Vec<Node>, keep: u64| {
            nodes.retain(|n| n.ino == keep || n.parent != parent || n.name != name);
            loop {
                let held: Vec<u64> = nodes.iter().map(|n| n.ino).chain([1]).collect();
                let before = nodes.len();
                nodes.retain(|n| held.contains(&n.parent));
                if nodes.len() == before {
                    return;
                }
            }
        };
        if what < 3 || nodes.is_empty() {
            clear(nodes, 0);
            if parent != 1 && !nodes.iter().any(|n| n.ino == parent) {
                return;
            }
            *ino += 1;
            nodes.push(Node {
                // Three contents for all files, so many are alike: see `hash_of`.
                ino: *ino * 100 + random(3) as u64,
                parent,
                name,
                folder: random(2) == 0,
                closed: false,
                size: 1,
            });
            return;
        }
        let at = random(nodes.len());
        match what {
            3 => {
                nodes[at].size += 1;
                nodes[at].closed = !nodes[at].closed;
            }
            4 => {
                nodes.remove(at);
                let nowhere = |nodes: &mut Vec<Node>| {
                    let held: Vec<u64> = nodes.iter().map(|n| n.ino).chain([1]).collect();
                    let before = nodes.len();
                    nodes.retain(|n| held.contains(&n.parent));
                    nodes.len() != before
                };
                while nowhere(nodes) {}
            }
            _ => {
                // A move, when it is not into itself and not onto what holds it.
                let moved = nodes[at].ino;
                let mut above = parent;
                let mut chain = vec![above];
                while above != 1 {
                    above = nodes.iter().find(|n| n.ino == above).unwrap().parent;
                    chain.push(above);
                }
                let holder = nodes
                    .iter()
                    .find(|n| n.parent == parent && n.name == name && n.ino != moved)
                    .map(|n| n.ino);
                let mut above = nodes[at].parent;
                let mut own = vec![above];
                while above != 1 {
                    above = nodes.iter().find(|n| n.ino == above).unwrap().parent;
                    own.push(above);
                }
                if chain.contains(&moved) || holder.is_some_and(|ino| own.contains(&ino)) {
                    // `mv z/x z` is done in two steps: the file takes the place
                    // of the folder that held it.
                    return;
                }
                clear(nodes, moved);
                let old = nodes.iter_mut().find(|n| n.ino == moved).map(|node| {
                    let old = (node.parent, node.name);
                    (node.parent, node.name) = (parent, name);
                    // A copy with the old one deleted: another inode, the same bytes.
                    if !node.folder && random(2) == 0 {
                        *ino += 1;
                        node.ino = *ino * 100 + node.ino % 100;
                    }
                    old
                });
                // A link at the place that it left.
                if let Some(old) = old.filter(|old| *old != (parent, name))
                    && random(2) == 0
                    && (old.0 == 1 || nodes.iter().any(|n| n.ino == old.0))
                {
                    *ino += 1;
                    nodes.push(Node {
                        ino: *ino,
                        parent: old.0,
                        name: old.1,
                        folder: false,
                        closed: false,
                        size: 1,
                    });
                }
            }
        }
    }

    /// The tree as a walk sees it: nothing below a closed folder.
    fn tree_of(nodes: &[Node]) -> Tree {
        let mut tree = Tree::new();
        let mut open = vec![(1, String::new())];
        while let Some((ino, path)) = open.pop() {
            for node in nodes.iter().filter(|n| n.parent == ino) {
                let at = match path.as_str() {
                    "" => node.name.to_owned(),
                    path => format!("{path}/{}", node.name),
                };
                tree = match (node.folder, node.closed) {
                    (true, true) => tree.closed(&at, node.ino),
                    (true, false) => {
                        open.push((node.ino, at.clone()));
                        tree.folder(&at, node.ino)
                    }
                    (false, _) => tree.put(&at, node.ino, file(node.size)),
                };
            }
        }
        tree
    }
}

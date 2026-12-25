//! The folders of the map as a pass holds them, and the sum over them (g11, s55).
//!
//! One list of folders without names or paths. No other list is made at any
//! step, so the size of [`Folder`] is what a folder costs.
//!
//! A damaged map ends the work like a sound one. What becomes of each row:
//!
//! | The row | What happens |
//! | --- | --- |
//! | Its key is no map key, or its parent is neither one nor `root` | left out and counted as unplaced |
//! | Its key was pushed before | left out and counted as unplaced, and the first one stays |
//! | It is its own parent, or in a ring, or below one | counted as unplaced, no row |
//! | Its parent is not there, or it lies below such a folder | counted as unplaced, no row |
//! | It is closed | counted in `folders` and `closed` above it, no row. What still lies below it counts above it |
//! | It is not present | not counted as a folder. It has a row, and its files count |
//! | It is not present and closed | not counted as a folder, no row |

use super::MAX_FOLDERS;
use super::model::Counts;
use crate::home::ROOT_KEY;
use crate::home::rules::valid_key;

/// The tree holds as many folders as it was made for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Full;

/// Where the parent of a folder is.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Above {
    /// It lies directly in the home folder.
    Top,
    /// The place of the parent in the list. The most folders are 500,000.
    Folder(u32),
    /// The list has no such folder. So it is for every folder before `seal`.
    Missing,
}

/// Whether the folders above a folder lead to the home folder.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Reach {
    Unknown,
    /// On the way that is being followed right now.
    Climbing,
    Yes,
    No,
}

pub(crate) struct Folder {
    pub key: u128,
    /// The parent's key, and 0 for a folder directly in the home folder.
    pub parent: u128,
    /// What it holds itself, and after `sum` everything below it.
    pub counts: Counts,
    above: Above,
    /// The folders directly in it that were not yet added to it.
    open: u32,
    /// Its number among the pushed rows. It decides which of two rows with one
    /// key stays.
    pushed: u32,
    reach: Reach,
    present: bool,
    closed: bool,
    /// Whether it was added to the folder above it.
    taken: bool,
}

/// Every folder of a map, in one list that is allocated once and sorted by key.
///
/// The order of use is `push`, `seal`, `add`, `sum`, `rows`.
pub(crate) struct Tree {
    folders: Vec<Folder>,
    /// A growing list would hold two copies of itself, so there is no growing.
    capacity: usize,
    top: Counts,
    /// Rows that are in no list: see the table above.
    left_out: u64,
}

/// The number that the 32 hex characters of a map key spell.
fn number_of(key: &str) -> Option<u128> {
    valid_key(key)
        .then(|| u128::from_str_radix(key, 16).ok())
        .flatten()
}

impl Tree {
    /// Room for `folders` folders, at most [`MAX_FOLDERS`].
    pub(crate) fn with_capacity(folders: usize) -> Self {
        debug_assert!(folders <= MAX_FOLDERS, "a tree of {folders} folders");
        Self {
            folders: Vec::with_capacity(folders),
            capacity: folders,
            top: Counts::default(),
            left_out: 0,
        }
    }

    /// Take one folder row. The order of the rows does not matter.
    ///
    /// A row that is no folder of the map is left out and counted, and is no
    /// error: one damaged row must not stop every summary. The home folder's own
    /// row, `root`, is such a row, so the caller does not push it.
    pub(crate) fn push(
        &mut self,
        key: &str,
        parent: &str,
        present: bool,
        closed: bool,
    ) -> Result<(), Full> {
        let (at_top, parent) = match parent {
            ROOT_KEY => (true, Some(0)),
            parent => (false, number_of(parent)),
        };
        let (Some(key), Some(parent)) = (number_of(key), parent) else {
            self.left_out += 1;
            return Ok(());
        };
        if self.folders.len() == self.capacity {
            return Err(Full);
        }
        self.folders.push(Folder {
            key,
            parent,
            counts: Counts::default(),
            above: if at_top { Above::Top } else { Above::Missing },
            open: 0,
            pushed: self.folders.len() as u32,
            reach: Reach::Unknown,
            present,
            closed,
            taken: false,
        });
        Ok(())
    }

    /// Sort the folders and find each one's parent. Every row was pushed.
    ///
    /// Once for each tree: a second time would count the folders in each folder
    /// twice, and then [`sum`](Self::sum) would wait for some that never come.
    pub(crate) fn seal(&mut self) {
        debug_assert!(
            self.folders.iter().all(|f| f.reach == Reach::Unknown),
            "a tree is sealed once"
        );
        // The sort that keeps equal rows in order would allocate half the list
        // again, so the order of pushing is part of what is compared.
        self.folders.sort_unstable_by_key(|f| (f.key, f.pushed));
        let pushed = self.folders.len();
        self.folders.dedup_by_key(|f| f.key);
        self.left_out += (pushed - self.folders.len()) as u64;

        for at in 0..self.folders.len() {
            if self.folders[at].above != Above::Top
                && let Some(parent) = self.find(self.folders[at].parent)
            {
                self.folders[at].above = Above::Folder(parent as u32);
                self.folders[parent].open += 1;
            }
        }
        for at in 0..self.folders.len() {
            self.find_reach(at);
        }
    }

    fn find(&self, key: u128) -> Option<usize> {
        self.folders.binary_search_by_key(&key, |f| f.key).ok()
    }

    /// Set `reach` for the folder at `start` and for each one above it. A folder
    /// is climbed through once in all, because the next climb stops at it.
    fn find_reach(&mut self, start: usize) {
        let mut at = start;
        let reach = loop {
            let folder = &mut self.folders[at];
            match (folder.reach, folder.above) {
                // The way came back to itself: a ring.
                (Reach::Climbing, _) => break Reach::No,
                (Reach::Unknown, above) => {
                    folder.reach = Reach::Climbing;
                    match above {
                        Above::Top => break Reach::Yes,
                        Above::Missing => break Reach::No,
                        Above::Folder(parent) => at = parent as usize,
                    }
                }
                (known, _) => break known,
            }
        };
        let mut at = start;
        while self.folders[at].reach == Reach::Climbing {
            self.folders[at].reach = reach;
            if let Above::Folder(parent) = self.folders[at].above {
                at = parent as usize;
            }
        }
    }

    /// Add what one file, or one reading, holds to its own folder, `root` being
    /// the home folder. `false`: no such folder.
    ///
    /// What is added to a folder that does not reach the home folder is in no
    /// number of the top. [`sum`](Self::sum) counts that folder as unplaced.
    pub(crate) fn add(&mut self, folder: &str, counts: &Counts) -> bool {
        let held = if folder == ROOT_KEY {
            &mut self.top
        } else {
            let Some(at) = number_of(folder).and_then(|key| self.find(key)) else {
                return false;
            };
            &mut self.folders[at].counts
        };
        held.add(counts);
        true
    }

    /// Sum every folder into the ones above it. Returns the top's counts and how
    /// many folders do not reach it, the rows that were left out among them.
    ///
    /// It goes from the leaves up. A folder is added to its parent when the last
    /// folder in it was added to it, so each one is taken once.
    pub(crate) fn sum(&mut self) -> (Counts, u64) {
        let mut unplaced = self.left_out;
        for start in 0..self.folders.len() {
            if self.folders[start].reach != Reach::Yes {
                unplaced += 1;
                continue;
            }
            let mut at = start;
            loop {
                let folder = &mut self.folders[at];
                if folder.open > 0 || folder.taken {
                    break;
                }
                folder.taken = true;
                let above = folder.above;
                let mut counts = folder.counts.clone();
                if folder.present {
                    let mut itself = Counts::default();
                    itself.0[Counts::FOLDERS] = 1;
                    itself.0[Counts::CLOSED] = u64::from(folder.closed);
                    counts.add(&itself);
                }
                let Above::Folder(parent) = above else {
                    self.top.add(&counts);
                    break;
                };
                at = parent as usize;
                self.folders[at].counts.add(&counts);
                self.folders[at].open -= 1;
            }
        }
        (self.top.clone(), unplaced)
    }

    /// Every folder that reaches the top and is not closed, by key. Its counts
    /// cover everything below it once [`sum`](Self::sum) has run.
    pub(crate) fn rows(&self) -> impl Iterator<Item = (String, &Counts)> {
        self.folders
            .iter()
            .filter(|f| f.reach == Reach::Yes && !f.closed)
            .map(|f| (format!("{:032x}", f.key), &f.counts))
    }
}

#[cfg(test)]
mod tests {
    use super::super::FOLDER_BYTES;
    use super::*;

    /// The key of folder `n`.
    fn key(n: u32) -> String {
        format!("{n:032x}")
    }

    /// A sealed tree of present, open folders, each given as itself and its parent.
    fn tree(folders: &[(&str, &str)]) -> Tree {
        let mut tree = Tree::with_capacity(folders.len());
        for (key, parent) in folders {
            tree.push(key, parent, true, false).unwrap();
        }
        tree.seal();
        tree
    }

    /// One file of `bytes` bytes, or one reading: a 1 at each of `at`.
    fn holds(bytes: u64, at: &[usize]) -> Counts {
        let mut counts = Counts::default();
        counts.0[Counts::BYTES] = bytes;
        for at in at {
            counts.0[*at] += 1;
        }
        counts
    }

    fn rows(tree: &Tree) -> Vec<(String, [u64; 16])> {
        tree.rows().map(|(key, counts)| (key, counts.0)).collect()
    }

    #[test]
    fn counts_add_up_from_the_leaves() {
        use Counts as C;
        // 1 holds 2, and 2 holds 3 and the closed folder 4. 5 is empty. They are
        // pushed from the bottom up, because no order is asked for.
        let mut tree = Tree::with_capacity(5);
        for (n, parent, closed) in [
            (5, "root".to_string(), false),
            (4, key(2), true),
            (3, key(2), false),
            (2, key(1), false),
            (1, "root".to_string(), false),
        ] {
            tree.push(&key(n), &parent, true, closed).unwrap();
        }
        tree.seal();
        for (folder, counts) in [
            ("root".into(), holds(1, &[C::FILES, C::MAPPED, C::UNROUTED])),
            (key(1), holds(10, &[C::FILES, C::CURRENT, C::CODE])),
            (key(1), holds(0, &[C::CODE_FILES, C::PASSAGES, C::SYMBOLS])),
            (key(2), holds(100, &[C::FILES, C::DRIFTED, C::DOCUMENT])),
            (key(2), holds(0, &[C::DOCUMENTS, C::PASSAGES, C::FIGURES])),
            (key(3), holds(1000, &[C::FILES, C::CURRENT, C::CODE])),
        ] {
            assert!(tree.add(&folder, &counts), "{folder}");
        }

        let (top, unplaced) = tree.sum();
        // folders, files, bytes, closed; mapped, current, drifted, gone;
        // code, document, unrouted; documents, code_files, passages, symbols, figures
        assert_eq!(top.0, [5, 4, 1111, 1, 1, 2, 1, 0, 2, 1, 1, 1, 1, 2, 1, 1]);
        assert_eq!(unplaced, 0);
        assert_eq!(
            rows(&tree),
            [
                (key(1), [3, 3, 1110, 1, 0, 2, 1, 0, 2, 1, 0, 1, 1, 2, 1, 1]),
                (key(2), [2, 2, 1100, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1]),
                (key(3), [0, 1, 1000, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]),
                (key(5), [0; 16]),
            ]
        );
    }

    #[test]
    fn a_gone_file_is_counted_in_files_and_gone() {
        let mut tree = tree(&[(&key(1), "root")]);
        let gone = holds(7, &[Counts::FILES, Counts::GONE, Counts::DOCUMENT]);
        assert!(tree.add(&key(1), &gone));
        let (top, _) = tree.sum();
        assert_eq!(top.0, [1, 1, 7, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn a_ring_and_an_orphan_are_left_out_and_counted() {
        // 1 and 2 hold each other, 3 names a parent that is not there, and 4 is sound.
        let mut tree = tree(&[
            (&key(1), &key(2)),
            (&key(2), &key(1)),
            (&key(3), &key(9)),
            (&key(4), "root"),
        ]);
        for n in 1..=4 {
            assert!(tree.add(&key(n), &holds(10, &[Counts::FILES])));
        }
        let (top, unplaced) = tree.sum();
        assert_eq!(unplaced, 3);
        assert_eq!(top.0[..3], [1, 1, 10]);
        let rows = rows(&tree);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, key(4));
        assert_eq!(rows[0].1[..3], [0, 1, 10]);
    }

    #[test]
    fn a_folder_is_taken_once_wherever_its_key_sorts() {
        // Keys are random, so a parent can come after its children. 9 holds 1 and
        // 5, and 5 holds 0, whose key spells the number that `root` is held as.
        let mut tree = tree(&[
            (&key(9), "root"),
            (&key(1), &key(9)),
            (&key(5), &key(9)),
            (&key(0), &key(5)),
        ]);
        for n in [0, 1, 5, 9] {
            assert!(tree.add(&key(n), &holds(10, &[Counts::FILES])));
        }
        for _ in 0..2 {
            let (top, unplaced) = tree.sum();
            assert_eq!((&top.0[..3], unplaced), (&[4, 4, 40][..], 0));
        }
        let rows: Vec<_> = rows(&tree)
            .into_iter()
            .map(|(key, counts)| (key, counts[0], counts[1]))
            .collect();
        assert_eq!(
            rows,
            [
                (key(0), 0, 1),
                (key(1), 0, 1),
                (key(5), 1, 2),
                (key(9), 3, 4)
            ]
        );
    }

    #[test]
    fn what_hangs_below_a_ring_or_an_orphan_is_unplaced_too() {
        // 1 is its own parent and holds 2. 3 is an orphan and holds 4.
        let mut tree = tree(&[
            (&key(1), &key(1)),
            (&key(2), &key(1)),
            (&key(3), &key(9)),
            (&key(4), &key(3)),
        ]);
        assert_eq!(tree.sum(), (Counts::default(), 4));
        assert_eq!(rows(&tree), []);
    }

    #[test]
    fn a_row_that_is_no_folder_of_the_map_is_left_out_and_counted() {
        let mut tree = Tree::with_capacity(1);
        for (bad, parent) in [
            ("notes".to_string(), "root".to_string()),
            ("root".into(), "root".into()),
            ("F".repeat(32), "root".into()),
            (key(2), "home_folders/root".into()),
            (key(3), String::new()),
        ] {
            assert_eq!(tree.push(&bad, &parent, true, false), Ok(()), "{bad}");
        }
        // None of them took the one place.
        tree.push(&key(1), "root", true, false).unwrap();
        tree.seal();
        assert!(!tree.add("notes", &holds(1, &[Counts::FILES])));
        assert!(!tree.add(&key(2), &holds(1, &[Counts::FILES])));
        let (top, unplaced) = tree.sum();
        assert_eq!(unplaced, 5);
        assert_eq!(top.0[..3], [1, 0, 0]);
        assert_eq!(rows(&tree), [(key(1), [0; 16])]);
    }

    #[test]
    fn of_two_rows_with_one_key_the_first_stays() {
        let mut tree = Tree::with_capacity(4);
        tree.push(&key(2), "root", true, false).unwrap();
        tree.push(&key(1), "root", true, false).unwrap();
        // The second row would put 2 into 1, and close it.
        tree.push(&key(2), &key(1), true, true).unwrap();
        tree.seal();
        let (top, unplaced) = tree.sum();
        assert_eq!(unplaced, 1);
        assert_eq!(top.0[..4], [2, 0, 0, 0]);
        assert_eq!(rows(&tree), [(key(1), [0; 16]), (key(2), [0; 16])]);
    }

    #[test]
    fn what_a_closed_folder_still_holds_counts_above_it() {
        // 1 was closed after 2 and its file had been mapped.
        let mut tree = Tree::with_capacity(2);
        tree.push(&key(1), "root", true, true).unwrap();
        tree.push(&key(2), &key(1), true, false).unwrap();
        tree.seal();
        assert!(tree.add(&key(2), &holds(10, &[Counts::FILES])));
        let (top, unplaced) = tree.sum();
        assert_eq!(unplaced, 0);
        assert_eq!(top.0[..4], [2, 1, 10, 1]);
        let rows = rows(&tree);
        assert_eq!(rows.len(), 1, "a closed folder has no row");
        assert_eq!(rows[0].0, key(2));
    }

    #[test]
    fn a_folder_that_is_not_present_keeps_its_files_and_is_not_counted() {
        let mut tree = Tree::with_capacity(2);
        tree.push(&key(1), "root", false, false).unwrap();
        tree.push(&key(2), "root", false, true).unwrap();
        tree.seal();
        let gone = holds(10, &[Counts::FILES, Counts::GONE]);
        assert!(tree.add(&key(1), &gone));
        let (top, unplaced) = tree.sum();
        assert_eq!((&top, unplaced), (&gone, 0));
        assert_eq!(rows(&tree), [(key(1), gone.0)]);
    }

    #[test]
    fn one_more_folder_than_the_capacity_is_refused() {
        let mut tree = Tree::with_capacity(2);
        assert_eq!(tree.push(&key(1), "root", true, false), Ok(()));
        assert_eq!(tree.push(&key(2), "root", true, false), Ok(()));
        assert_eq!(tree.push(&key(3), "root", true, false), Err(Full));
        tree.seal();
        assert_eq!(tree.sum().0.0[Counts::FOLDERS], 2);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a tree is sealed once")]
    fn a_second_seal_is_a_mistake_of_the_caller() {
        tree(&[(&key(1), "root")]).seal();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a tree of 500001 folders")]
    fn a_tree_for_too_many_folders_is_a_mistake_of_the_caller() {
        Tree::with_capacity(MAX_FOLDERS + 1);
    }

    #[test]
    fn a_folder_costs_192_bytes() {
        assert_eq!(FOLDER_BYTES, 192);
        assert!(size_of::<Folder>() <= FOLDER_BYTES);
    }
}

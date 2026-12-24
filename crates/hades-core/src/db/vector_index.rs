//! Vector index rules (s32).
//!
//! The bar, the list count, the probe count, the index name and the choice to
//! build, keep, rebuild or drop, as pure functions. Search, the ingest and the
//! check command all have to agree on these, so they are decided here once and
//! can be tested without a database.

use serde::Serialize;

use super::collections::CollectionProfile;

/// Start of the name of every vector index HADES builds.
pub const INDEX_NAME_PREFIX: &str = "hades_vec_";

/// The document field a vector index is built over.
pub const VECTOR_FIELD: &str = "embedding";

/// How many rows past the asked-for limit an index query fetches.
const SPARE_CANDIDATES: u32 = 16;

/// The name of an index trained on `trained` rows.
///
/// The count lives in the name so that growth since the last build can be read
/// from the index list alone, with no second record to keep in step.
pub fn index_name(trained: u64) -> String {
    format!("{INDEX_NAME_PREFIX}{trained}")
}

/// The row count an index was trained on, or `None` for a name HADES did not give.
pub fn trained_count(name: &str) -> Option<u64> {
    let digits = name.strip_prefix(INDEX_NAME_PREFIX)?;
    // `u64::from_str` accepts a leading `+`, which `index_name` never writes.
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The list count for an index over `rows` vectors: the square root, rounded to
/// nearest, at least 1.
pub fn n_lists(rows: u64) -> u32 {
    let floor = rows.isqrt();
    // (floor + 0.5)^2 is floor^2 + floor + 0.25, so a whole remainder above
    // `floor` is what rounds up.
    let nearest = floor + u64::from(rows - floor * floor > floor);
    u32::try_from(nearest.max(1)).unwrap_or(u32::MAX)
}

/// How many rows an index query asks for when the caller wants `limit`.
pub fn candidates(limit: u32) -> u32 {
    limit.saturating_add(SPARE_CANDIDATES)
}

/// How many lists a query probes.
///
/// The larger of two amounts: `probe_percent` of the lists, and as many lists as
/// hold four times `candidates` at the average list size. The second is what
/// stops a large limit on a small collection coming back short.
pub fn n_probe(n_lists: u32, trained: u64, candidates: u32, probe_percent: u32) -> u32 {
    let lists = u64::from(n_lists.max(1));
    let share = (lists * u64::from(probe_percent.clamp(1, 100))).div_ceil(100);
    let cover = (u64::from(candidates) * 4)
        .saturating_mul(lists)
        .div_ceil(trained.max(1));
    // Held to `lists`, which came from a `u32`.
    share.max(cover).clamp(1, lists) as u32
}

/// What to do with a collection's vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Leave,
    Build,
    Keep,
    Rebuild,
    Drop,
}

/// Decide from the row count, the bar and the rows the current index was trained
/// on (`None` when there is no index).
///
/// An existing index is rebuilt once the collection has doubled or halved. The
/// bar only decides a first build and whether a shrunken collection keeps an
/// index at all, so one built by hand below the bar is not dropped at once.
pub fn plan(rows: u64, min_vectors: u64, trained: Option<u64>) -> Action {
    let Some(trained) = trained else {
        return if rows >= min_vectors {
            Action::Build
        } else {
            Action::Leave
        };
    };
    if rows == 0 {
        Action::Drop
    } else if rows >= trained.saturating_mul(2) {
        Action::Rebuild
    } else if rows.saturating_mul(2) <= trained {
        if rows >= min_vectors {
            Action::Rebuild
        } else {
            Action::Drop
        }
    } else {
        Action::Keep
    }
}

/// A collection that holds vectors, and the fields that lead back from a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorSource {
    pub collection: &'static str,
    /// Field naming the row the vector was made from.
    pub key_field: &'static str,
    /// Field naming that row's parent document or file.
    pub foreign_key: &'static str,
}

impl VectorSource {
    /// The profile's text vectors.
    pub fn text(profile: &CollectionProfile) -> Self {
        Self {
            collection: profile.embeddings,
            key_field: "chunk_key",
            foreign_key: profile.foreign_key,
        }
    }

    /// The profile's figure vectors, when it holds any.
    pub fn figures(profile: &CollectionProfile) -> Option<Self> {
        profile.figure_embeddings.map(|collection| Self {
            collection,
            key_field: "figure_key",
            foreign_key: "parent_key",
        })
    }
}

/// Every vector collection the profiles name.
pub fn vector_sources() -> Vec<VectorSource> {
    CollectionProfile::all()
        .iter()
        .flat_map(|(_, profile)| {
            std::iter::once(VectorSource::text(profile)).chain(VectorSource::figures(profile))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VectorIndexConfig;
    use crate::db::index::IndexInfo;
    use serde_json::json;

    #[test]
    fn the_name_carries_the_trained_count() {
        assert_eq!(index_name(2048), "hades_vec_2048");
        assert_eq!(trained_count("hades_vec_2048"), Some(2048));
        for other in [
            "idx_123",
            "hades_vec_",
            "hades_vec_12x",
            "hades_vec_+5",
            "HADES_VEC_5",
            "",
        ] {
            assert_eq!(trained_count(other), None, "{other}");
        }
    }

    #[test]
    fn lists_are_the_square_root_of_the_rows() {
        for (rows, lists) in [
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 2),
            (300, 17),
            (1024, 32),
            (2000, 45),
            (100_000, 316),
        ] {
            assert_eq!(n_lists(rows), lists, "{rows}");
        }
    }

    #[test]
    fn probes_are_a_share_of_the_lists() {
        assert_eq!((candidates(10), candidates(1000)), (26, 1016));
        // (lists, trained, candidates, percent) -> probes
        for ((lists, trained, wanted, percent), probes) in [
            ((16, 1024, 26, 25), 4), // the benchmark pilot's setting
            ((45, 2000, 26, 25), 12),
            ((316, 100_000, 26, 25), 79),
            ((316, 100_000, 26, 0), 4), // the percent is held to 1..=100
            ((316, 100_000, 26, 250), 316),
            ((1, 5, 26, 25), 1),
        ] {
            assert_eq!(
                n_probe(lists, trained, wanted, percent),
                probes,
                "{lists} {trained} {wanted} {percent}"
            );
        }
    }

    #[test]
    fn n_probe_covers_a_large_limit() {
        assert_eq!(n_probe(17, 300, 26, 25), 6);
        assert_eq!(n_probe(45, 2000, 1016, 25), 45);
        assert_eq!(n_probe(316, 100_000, 1016, 25), 79);
    }

    #[test]
    fn the_plan_builds_keeps_rebuilds_and_drops() {
        use Action::*;
        // (rows, bar, rows at the last build) -> action
        for ((rows, bar, trained), action) in [
            ((1999, 2000, None), Leave),
            ((2000, 2000, None), Build),
            ((3999, 2000, Some(2000)), Keep),
            ((4000, 2000, Some(2000)), Rebuild),
            ((2500, 2000, Some(5000)), Rebuild),
            ((1500, 2000, Some(2000)), Keep),
            ((1000, 2000, Some(2000)), Drop),
            ((0, 2000, Some(0)), Drop),
            ((300, 2000, Some(300)), Keep), // built by hand below the bar
            ((600, 2000, Some(300)), Rebuild),
        ] {
            assert_eq!(plan(rows, bar, trained), action, "{rows} {bar} {trained:?}");
        }
    }

    #[test]
    fn vector_sources_come_from_the_profiles() {
        let mut got: Vec<_> = vector_sources()
            .iter()
            .map(|s| (s.collection, s.key_field, s.foreign_key))
            .collect();
        got.sort();
        assert_eq!(
            got,
            [
                ("codebase_embeddings", "chunk_key", "file_key"),
                ("embeddings", "chunk_key", "parent_key"),
                ("figure_embeddings", "figure_key", "parent_key"),
            ]
        );
    }

    #[test]
    fn vector_index_defaults_and_a_file_with_the_old_keys() {
        let default = VectorIndexConfig::default();
        assert_eq!((default.min_vectors, default.probe_percent), (2_000, 25));

        // A config file written before s32 must still load.
        let old: VectorIndexConfig =
            serde_yaml::from_str("default_n_probe: 10\nmetric: cosine\nauto_n_lists: true\n")
                .unwrap();
        assert_eq!((old.min_vectors, old.probe_percent), (2_000, 25));
    }

    #[test]
    fn index_info_reads_the_training_state() {
        let info: IndexInfo = serde_json::from_value(json!({
            "id": "embeddings/1", "type": "vector", "fields": ["embedding"],
            "isNewlyCreated": true,
            "trainingState": "unusable",
            "errorMessage": "too few rows",
        }))
        .unwrap();
        assert_eq!(info.is_newly_created, Some(true));
        assert_eq!(info.training_state.as_deref(), Some("unusable"));
        assert_eq!(info.error_message.as_deref(), Some("too few rows"));

        let bare: IndexInfo = serde_json::from_value(json!({
            "id": "embeddings/0", "type": "primary", "fields": ["_key"],
        }))
        .unwrap();
        assert_eq!(bare.is_newly_created, None);
        assert_eq!(bare.training_state, None);
        assert_eq!(bare.error_message, None);
    }
}

//! The part of the palettes a commit needs. The palettes themselves are step
//! s52, whose own file takes the place of this one (g10, s53).

use serde::{Deserialize, Serialize};

/// The list of a note that a `field` kind adds to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Field {
    Is,
    IsNot,
}

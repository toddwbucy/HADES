//! Palettes: named lists of highlight kinds (g10, s52).
//!
//! A palette is data. This module knows seven colors and four commit effects,
//! and it knows no palette, no kind and no label. The colors and the effects are
//! enums because the code acts on them: a page draws a color, and a commit
//! carries out an effect. A label is a string because the code only repeats it.
//! So a new palette is a new file, and no code changes with it.
//!
//! [`read_file`] and [`parse`] return a palette only when [`check()`] passes it.
//! [`apply()`] checks again and stores the palette as a row of a database, and
//! [`held()`] reads the rows back. No transport reaches [`apply()`]: only the
//! person on the backend host adds a palette.

mod check;
mod rows;

use std::fmt;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use check::{check, check_name};
pub use rows::{Applied, Held, MAX_PALETTES, MAX_READ_BYTES, apply, held};
pub(crate) use rows::{COLLECTION, row_key};

use crate::db::ArangoError;

/// The largest palette file. Seven kinds at their longest texts are far below
/// it, so it only stops a file that is no palette.
pub const MAX_FILE_BYTES: u64 = 64 * 1024;
/// One kind is no choice.
pub const MIN_KINDS: usize = 2;
/// One kind for each [`Color`], because no two kinds share one.
pub const MAX_KINDS: usize = 7;

/// A named, versioned list of highlight kinds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Palette {
    pub palette: String,
    pub version: u32,
    pub kinds: Vec<Kind>,
}

/// One kind of highlight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kind {
    /// The name stored on a highlight.
    pub label: String,
    /// The words on the page.
    pub shown_as: String,
    pub color: Color,
    /// One sentence that the person and the agent both read.
    pub meaning: String,
    pub effect: Effect,
    /// Only with the effect `note`.
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub note_type: Option<String>,
    /// Only with the effect `edge`. Without it, whoever marks the passage names
    /// the relation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<String>,
    /// Only with the effect `field`, and required there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<Field>,
}

/// The colors the page can draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Color {
    Yellow,
    Purple,
    Blue,
    Green,
    Red,
    Orange,
    Teal,
}

impl Color {
    /// The name in a palette file.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yellow => "yellow",
            Self::Purple => "purple",
            Self::Blue => "blue",
            Self::Green => "green",
            Self::Red => "red",
            Self::Orange => "orange",
            Self::Teal => "teal",
        }
    }
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a commit of a highlight writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// Nothing. The highlight stays in its workspace.
    Nothing,
    /// One note node, and its edge to the document.
    Note,
    /// One edge from the document to a node the graph holds.
    Edge,
    /// One statement, added to a list of a note.
    Field,
}

impl Effect {
    /// The name in a palette file.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nothing => "nothing",
            Self::Note => "note",
            Self::Edge => "edge",
            Self::Field => "field",
        }
    }
}

impl fmt::Display for Effect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The list of a note that a `field` kind adds to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Field {
    Is,
    IsNot,
}

/// Why a palette is not taken.
#[derive(Debug, thiserror::Error)]
pub enum PaletteError {
    /// The palette breaks a rule, or the database does not take it. The text is
    /// the whole reason.
    #[error("{0}")]
    Refused(String),
    #[error("the palette file cannot be read: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Database(#[from] ArangoError),
}

/// Read at most [`MAX_FILE_BYTES`], parse, check. Nothing is written.
///
/// `O_NONBLOCK`: a plain open of a FIFO waits for a writer for ever. With the
/// flag it opens at once, and the question to the open handle refuses it. The
/// handle is asked and not the path, so what was checked is what is read. A
/// symlink is followed, because an operator names the path.
pub fn read_file(path: &Path) -> Result<Palette, PaletteError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(PaletteError::Refused(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let bytes = read_bounded(file)?;
    parse(std::str::from_utf8(&bytes).map_err(does_not_parse)?)
}

/// The length in the metadata is not trusted: a file can grow after it is
/// asked. One byte over the bound is enough to know.
fn read_bounded(source: impl Read) -> Result<Vec<u8>, PaletteError> {
    let mut bytes = Vec::new();
    source.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(PaletteError::Refused(format!(
            "the palette file is over {MAX_FILE_BYTES} bytes"
        )));
    }
    Ok(bytes)
}

/// Parse the text of a palette file, and check it.
pub fn parse(yaml: &str) -> Result<Palette, PaletteError> {
    let palette: Palette = serde_yaml::from_str(yaml).map_err(does_not_parse)?;
    check(&palette)?;
    Ok(palette)
}

fn does_not_parse(reason: impl fmt::Display) -> PaletteError {
    PaletteError::Refused(format!("the palette file does not parse: {reason}"))
}

//! `hades-viewer claude-setup --write` and `--undo`: put the hooks into the
//! person's Claude Code settings, and take them out again (g9 step 3).
//!
//! The file belongs to the person. It can hold secrets and hooks of their own,
//! so it is parsed only for its shape and changed as text, and whatever this
//! code does not know is refused. No message quotes any of it except our own
//! hooks.
//!
//! The first half is text in and text out. The second half works on the file.

// Used from Task 7 on (g9 step 3).
#![allow(dead_code)]

use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions, Permissions};
use std::io::{self, BufRead, ErrorKind, Read, Write};
use std::ops::Range;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, fchown};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::ser::PrettyFormatter;
use serde_json::value::RawValue;
use serde_json::{Value, json};

use crate::hook::HOOK_COMMAND;

const FILE: &str = "settings.json";
const MAX_BYTES: usize = 1024 * 1024;
const JSON_SPACE: [char; 4] = [' ', '\t', '\r', '\n'];

const CHANGED: &str = "The settings file changed while this ran. Nothing was written.";
const BY_HAND: &str =
    "`hades-viewer claude-setup` prints the hooks as a block, for an edit by hand.";
const ALL_OFF: &str =
    "This file turns all hooks off, so the pairing does nothing until that changes.";

/// The four events, in this order, each with its one matcher group.
pub fn hook_groups(server: &str) -> [(&'static str, Value); 4] {
    let timed = |seconds: u64| {
        json!({
            "hooks": [{ "type": "command", "command": HOOK_COMMAND, "timeout": seconds }]
        })
    };
    [
        ("SessionStart", timed(2)),
        ("UserPromptSubmit", timed(2)),
        (
            "PostToolUse",
            json!({
                "matcher": format!("mcp__{server}__.*"),
                "hooks": [{ "type": "command", "command": HOOK_COMMAND, "async": true }]
            }),
        ),
        ("SessionEnd", timed(1)),
    ]
}

/// What an edit makes of the file. It has no `Debug`: the text is the person's.
#[derive(PartialEq)]
pub enum Edit {
    Unchanged,
    Changed(Vec<u8>),
}

/// Why the file is left alone.
#[derive(Debug, PartialEq)]
pub enum Refusal {
    Link,
    NotWritable(&'static str),
    NotJson { line: usize, column: usize },
    UnknownForm { place: String },
    BesideAnother { place: String },
    WrongResult,
}

impl Refusal {
    fn text(&self, path: &Path) -> String {
        let path = path.display();
        match self {
            Self::Link => format!(
                "{path} is a link. Its target is managed somewhere else, so this command does not write it."
            ),
            Self::NotWritable(why) => {
                format!("{path} is not a settings file this command can write: {why}")
            }
            Self::NotJson { line, column } => format!(
                "{path} is not valid JSON at line {line}, column {column}. Nothing was changed."
            ),
            Self::UnknownForm { place } => format!(
                "{path} has a form this command does not know at {place}. Nothing was changed."
            ),
            Self::BesideAnother { place } => {
                format!("{place} holds the HADES hook beside another hook. Edit it by hand.")
            }
            Self::WrongResult => format!(
                "The new text of {path} did not pass this command's own check. Nothing was changed."
            ),
        }
    }

    fn error(&self, path: &Path) -> anyhow::Error {
        anyhow!("{}\n{BY_HAND}", self.text(path))
    }
}

// ---- The shape of the text ----

/// An object's members in the order of the text, and also those whose key is
/// there twice, which a map would drop without a word.
struct Pairs<'a>(Vec<(String, &'a RawValue)>);

impl<'de> Deserialize<'de> for Pairs<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Collect;
        impl<'de> Visitor<'de> for Collect {
            type Value = Pairs<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut pairs = Vec::new();
                while let Some(pair) = map.next_entry()? {
                    pairs.push(pair);
                }
                Ok(Pairs(pairs))
            }
        }
        deserializer.deserialize_map(Collect)
    }
}

/// A member of an object, or an entry of a list, whose key is then empty.
struct Item<'a> {
    /// With its escapes decoded, so `"hook\u0073"` is `hooks`.
    key: String,
    raw: &'a str,
    /// The place of the value, not of the key.
    at: Range<usize>,
}

/// An object or a list, by its places in the whole text.
struct Items<'a> {
    /// All between the brackets.
    inner: Range<usize>,
    items: Vec<Item<'a>>,
}

impl<'a> Items<'a> {
    fn object(text: &str, raw: &'a str) -> Option<Self> {
        let Pairs(pairs) = serde_json::from_str(raw).ok()?;
        Some(Self::new(text, raw, pairs))
    }

    fn list(text: &str, raw: &'a str) -> Option<Self> {
        let values: Vec<&RawValue> = serde_json::from_str(raw).ok()?;
        let pairs = values.into_iter().map(|value| (String::new(), value));
        Some(Self::new(text, raw, pairs.collect()))
    }

    fn new(text: &str, raw: &'a str, pairs: Vec<(String, &'a RawValue)>) -> Self {
        let whole = place_of(text, raw);
        Self {
            inner: whole.start + 1..whole.end - 1,
            items: pairs
                .into_iter()
                .map(|(key, value)| Item {
                    key,
                    raw: value.get(),
                    at: place_of(text, value.get()),
                })
                .collect(),
        }
    }

    /// The second of two members with one key.
    fn repeated(&self) -> Option<&Item<'a>> {
        self.items
            .iter()
            .enumerate()
            .find(|(n, item)| self.items[..*n].iter().any(|other| other.key == item.key))
            .map(|(_, item)| item)
    }

    /// The place of the comma after an item that is not the last.
    fn comma_after(&self, text: &str, n: usize) -> usize {
        let end = self.items[n].at.end;
        // Only space can stand between a value and its comma.
        end + text[end..].find(',').expect("a comma between two items")
    }

    /// What to cut so that these items are gone, each with one comma. After an
    /// insertion this gives back the text from before it.
    fn cuts(&self, text: &str, gone: &[bool]) -> Vec<Range<usize>> {
        let Some(last) = self.items.last().filter(|_| gone.contains(&true)) else {
            return Vec::new();
        };
        let Some(last_kept) = gone.iter().rposition(|gone| !gone) else {
            return std::iter::once(self.inner.start..last.at.end).collect();
        };
        let mut cuts: Vec<_> = (0..last_kept)
            .filter(|&n| gone[n])
            .map(|n| {
                let start = match n {
                    0 => self.inner.start,
                    n => self.comma_after(text, n - 1) + 1,
                };
                start..self.comma_after(text, n) + 1
            })
            .collect();
        if last_kept + 1 < self.items.len() {
            cuts.push(self.comma_after(text, last_kept)..last.at.end);
        }
        cuts
    }
}

/// The place in `text` of a part that was borrowed from it.
fn place_of(text: &str, part: &str) -> Range<usize> {
    let start = part.as_ptr() as usize - text.as_ptr() as usize;
    start..start + part.len()
}

/// Counted from 1, the column in bytes.
fn line_and_column(before: &[u8]) -> (usize, usize) {
    let line = before.iter().filter(|byte| **byte == b'\n').count() + 1;
    let column = before.iter().rev().take_while(|byte| **byte != b'\n');
    (line, column.count() + 1)
}

/// A place for a message. A name that is not ours is the person's, so only the
/// line and the column tell where that is.
fn place(text: &str, key: &str, at: &Range<usize>) -> String {
    let (line, column) = line_and_column(&text.as_bytes()[..at.start]);
    if key == "hooks" {
        format!("hooks (line {line}, column {column})")
    } else if is_our_event(key) {
        format!("hooks.{key} (line {line}, column {column})")
    } else {
        format!("line {line}, column {column}")
    }
}

fn is_our_event(event: &str) -> bool {
    hook_groups("").iter().any(|(ours, _)| *ours == event)
}

/// The text, if it is strict JSON. The error names a place and quotes nothing.
fn parsed(bytes: &[u8]) -> Result<(&str, Value), Refusal> {
    let text = std::str::from_utf8(bytes).map_err(|error| {
        let (line, column) = line_and_column(&bytes[..error.valid_up_to()]);
        Refusal::NotJson { line, column }
    })?;
    let value = serde_json::from_str(text).map_err(|error| Refusal::NotJson {
        line: error.line().max(1),
        // At the end of a line the parser counts from 0.
        column: error.column().max(1),
    })?;
    Ok((text, value))
}

struct Event<'a> {
    groups: Items<'a>,
    /// For each group, whether it is ours.
    ours: Vec<bool>,
}

struct Shape<'a> {
    top: Items<'a>,
    /// The place in `top`, and the events.
    hooks: Option<(usize, Items<'a>)>,
    /// One for each item of `hooks`.
    events: Vec<Event<'a>>,
}

/// Finds the places that an edit needs, in a text that `parsed` took, and
/// refuses every form in which an edit could lose something.
///
/// Events that are not ours are read as well: our hook can be there from
/// another version or by hand, and an undo ends with none.
fn read_shape(text: &str) -> Result<Shape<'_>, Refusal> {
    let unknown = |key: &str, at: &Range<usize>| Refusal::UnknownForm {
        place: place(text, key, at),
    };
    let raw = text.trim_matches(JSON_SPACE);
    let Some(top) = Items::object(text, raw) else {
        let (line, column) = line_and_column(&text.as_bytes()[..place_of(text, raw).start]);
        return Err(Refusal::NotJson { line, column });
    };
    // Any key, not only `hooks`: which of the two counts is the reader's
    // choice, so nobody can say what the file means.
    if let Some(item) = top.repeated() {
        let key = if item.key == "hooks" { "hooks" } else { "" };
        return Err(unknown(key, &item.at));
    }
    let Some(n) = top.items.iter().position(|item| item.key == "hooks") else {
        return Ok(Shape {
            top,
            hooks: None,
            events: Vec::new(),
        });
    };
    let item = &top.items[n];
    let hooks = Items::object(text, item.raw).ok_or_else(|| unknown("hooks", &item.at))?;
    if let Some(item) = hooks.repeated() {
        return Err(unknown(&item.key, &item.at));
    }
    let mut events = Vec::new();
    for item in &hooks.items {
        let groups = Items::list(text, item.raw).ok_or_else(|| unknown(&item.key, &item.at))?;
        let mut ours = Vec::new();
        for group in &groups.items {
            ours.push(group_is_ours(text, &item.key, group)?);
        }
        events.push(Event { groups, ours });
    }
    Ok(Shape {
        top,
        hooks: Some((n, hooks)),
        events,
    })
}

/// A group is ours when it has handlers and each one runs our command.
fn group_is_ours(text: &str, event: &str, group: &Item) -> Result<bool, Refusal> {
    let unknown = |at: &Range<usize>| Refusal::UnknownForm {
        place: place(text, event, at),
    };
    fn object<'a>(
        text: &str,
        item: &Item<'a>,
        unknown: impl Fn(&Range<usize>) -> Refusal,
    ) -> Result<Items<'a>, Refusal> {
        let members = Items::object(text, item.raw).ok_or_else(|| unknown(&item.at))?;
        match members.repeated() {
            Some(second) => Err(unknown(&second.at)),
            None => Ok(members),
        }
    }
    let members = object(text, group, unknown)?;
    let handlers = members
        .items
        .iter()
        .find(|member| member.key == "hooks")
        .and_then(|member| Items::list(text, member.raw))
        .ok_or_else(|| unknown(&group.at))?;
    let mut ours = 0;
    for handler in &handlers.items {
        let members = object(text, handler, unknown)?;
        let runs_ours = members.items.iter().any(|member| {
            member.key == "command"
                && serde_json::from_str::<String>(member.raw)
                    .is_ok_and(|command| command == HOOK_COMMAND)
        });
        ours += usize::from(runs_ours);
    }
    match ours {
        0 => Ok(false),
        ours if ours == handlers.items.len() => Ok(true),
        _ => Err(Refusal::BesideAnother {
            place: place(text, event, &group.at),
        }),
    }
}

impl Shape<'_> {
    /// Our groups with the event that each one is on.
    fn ours(&self) -> Vec<(&str, Value)> {
        let Some((_, hooks)) = &self.hooks else {
            return Vec::new();
        };
        hooks
            .items
            .iter()
            .zip(&self.events)
            .flat_map(|(item, event)| {
                let groups = event.groups.items.iter().zip(&event.ours);
                groups.filter(|(_, ours)| **ours).map(|(group, _)| {
                    (&*item.key, serde_json::from_str(group.raw).expect("parsed"))
                })
            })
            .collect()
    }

    /// The text without our groups, and without an event's list and `hooks`
    /// where our groups were all they held.
    fn without_ours(&self, text: &str) -> String {
        let Some((n, hooks)) = &self.hooks else {
            return text.to_owned();
        };
        let emptied: Vec<bool> = self
            .events
            .iter()
            .map(|event| !event.ours.is_empty() && event.ours.iter().all(|ours| *ours))
            .collect();
        let mut cuts = if !emptied.is_empty() && emptied.iter().all(|emptied| *emptied) {
            let gone: Vec<bool> = (0..self.top.items.len()).map(|other| other == *n).collect();
            self.top.cuts(text, &gone)
        } else {
            let mut cuts = hooks.cuts(text, &emptied);
            for (event, _) in self.events.iter().zip(&emptied).filter(|(_, gone)| !**gone) {
                cuts.extend(event.groups.cuts(text, &event.ours));
            }
            cuts
        };
        cuts.sort_by_key(|cut| cut.start);
        let mut new = text.to_owned();
        for cut in cuts.into_iter().rev() {
            new.replace_range(cut, "");
        }
        new
    }
}

// ---- What goes in ----

/// How a file with line breaks is laid out. A file without them has none.
struct Layout {
    newline: &'static str,
    /// One step of indentation.
    unit: String,
}

/// The line break and the indentation before the first item, if it is on a line
/// of its own.
fn first_line<'a>(text: &'a str, items: &Items) -> Option<(&'static str, &'a str)> {
    let inner = &text[items.inner.clone()];
    let space = &inner[..inner.len() - inner.trim_start_matches(JSON_SPACE).len()];
    let (before, indent) = space.rsplit_once('\n')?;
    let newline = if before.ends_with('\r') { "\r\n" } else { "\n" };
    Some((newline, indent))
}

impl Layout {
    fn of(text: &str, top: &Items) -> Option<Self> {
        if top.items.is_empty() {
            let newline = if text.contains("\r\n") { "\r\n" } else { "\n" };
            let unit = "  ".to_owned();
            return Some(Self { newline, unit });
        }
        let (newline, indent) = first_line(text, top)?;
        let unit = indent.to_owned();
        Some(Self { newline, unit })
    }
}

/// One value on one line, or laid out with `indent` before each line but the
/// first.
fn print(value: &Value, lines: Option<(&str, &str, &str)>) -> String {
    let Some((newline, indent, unit)) = lines else {
        return value.to_string();
    };
    let mut printed = Vec::new();
    let formatter = PrettyFormatter::with_indent(unit.as_bytes());
    let mut serializer = serde_json::Serializer::with_formatter(&mut printed, formatter);
    value
        .serialize(&mut serializer)
        .expect("our own value prints");
    // A line break inside a string is written as an escape, so each one here
    // is the formatter's.
    String::from_utf8(printed)
        .expect("JSON is UTF-8")
        .replace('\n', &format!("{newline}{indent}"))
}

struct Insertion {
    at: usize,
    text: String,
}

/// Puts `added` right after the opening bracket, which is `depth` brackets
/// deep. A list's entry has no key. The items that are there keep their own
/// bytes, space included.
fn insertion(
    text: &str,
    items: &Items,
    depth: usize,
    layout: Option<&Layout>,
    added: &[(Option<&str>, Value)],
) -> Insertion {
    let first = first_line(text, items);
    let unit = layout.map_or("  ", |layout| &layout.unit);
    let deep = unit.repeat(depth);
    let lines = if items.items.is_empty() {
        layout.map(|layout| (layout.newline, &*deep))
    } else {
        first
    };
    let new: Vec<_> = added
        .iter()
        .map(|(key, value)| {
            let value = print(
                value,
                lines.map(|(newline, indent)| (newline, indent, unit)),
            );
            let (newline, indent) = lines.unwrap_or_default();
            let space = if lines.is_some() { " " } else { "" };
            let key = key.map_or(String::new(), |key| format!("\"{key}\":{space}"));
            format!("{newline}{indent}{key}{value}")
        })
        .collect();
    let mut new = new.join(",");
    if !items.items.is_empty() {
        new.push(',');
    } else if let (Some((newline, _)), None) = (lines, first) {
        // The closing bracket gets a line of its own.
        new += newline;
        new += &unit.repeat(depth - 1);
    }
    Insertion {
        at: items.inner.start,
        text: new,
    }
}

/// All that `add_hooks` puts into a text with no group of ours, in the order of
/// the text.
fn insertions(text: &str, shape: &Shape, server: &str) -> Vec<Insertion> {
    let layout = Layout::of(text, &shape.top);
    let layout = layout.as_ref();
    let groups = hook_groups(server);
    let Some((_, hooks)) = &shape.hooks else {
        let events = groups.map(|(event, group)| (event.to_owned(), json!([group])));
        let all = Value::Object(events.into_iter().collect());
        return vec![insertion(
            text,
            &shape.top,
            1,
            layout,
            &[(Some("hooks"), all)],
        )];
    };
    let mut made = Vec::new();
    let mut missing = Vec::new();
    for (event, group) in groups {
        match hooks.items.iter().position(|item| item.key == event) {
            Some(n) => {
                let list = &shape.events[n].groups;
                made.push(insertion(text, list, 3, layout, &[(None, group)]));
            }
            None => missing.push((Some(event), json!([group]))),
        }
    }
    if !missing.is_empty() {
        made.push(insertion(text, hooks, 2, layout, &missing));
    }
    made.sort_by_key(|insertion| insertion.at);
    made
}

// ---- The two edits ----

/// Pure. `None` is a file that does not exist.
fn add_hooks(current: Option<&[u8]>, server: &str) -> Result<Edit, Refusal> {
    let (old, _) = parsed(current.unwrap_or(b"{}\n"))?;
    let shape = read_shape(old)?;
    let wanted = hook_groups(server);
    if same_groups(&shape.ours(), &wanted) {
        return Ok(Edit::Unchanged);
    }
    // Ours in another form, such as with an old server name, go out first.
    let mut new = shape.without_ours(old);
    for part in insertions(&new, &read_shape(&new)?, server).iter().rev() {
        new.insert_str(part.at, &part.text);
    }
    checked(old, new, &wanted)
}

/// Pure. Takes out our groups, whatever server they name.
fn remove_hooks(current: &[u8]) -> Result<Edit, Refusal> {
    let (old, _) = parsed(current)?;
    let shape = read_shape(old)?;
    if shape.ours().is_empty() {
        return Ok(Edit::Unchanged);
    }
    checked(old, shape.without_ours(old), &[])
}

fn same_groups(found: &[(&str, Value)], wanted: &[(&'static str, Value)]) -> bool {
    found.len() == wanted.len() && wanted.iter().all(|group| found.contains(group))
}

/// The last word on an edit, by another way than the edit itself: the new text
/// is parsed, it must hold exactly the `wanted` groups of ours, and without
/// ours the old and the new value must be equal.
fn checked(old: &str, new: String, wanted: &[(&'static str, Value)]) -> Result<Edit, Refusal> {
    let holds = || -> Result<bool, Refusal> {
        let (_, old) = parsed(old.as_bytes())?;
        let (text, value) = parsed(new.as_bytes())?;
        Ok(same_groups(&read_shape(text)?.ours(), wanted)
            && without_ours(old) == without_ours(value))
    };
    match holds() {
        Ok(true) => Ok(Edit::Changed(new.into_bytes())),
        _ => Err(Refusal::WrongResult),
    }
}

/// The value without our groups. An empty list on one of our events and an
/// empty `hooks` count as absent, because an edit can fill the one or take out
/// the other, and neither runs anything.
fn without_ours(mut value: Value) -> Value {
    let is_ours = |group: &Value| {
        group["hooks"].as_array().is_some_and(|handlers| {
            !handlers.is_empty()
                && handlers
                    .iter()
                    .all(|handler| handler["command"] == HOOK_COMMAND)
        })
    };
    let Some(top) = value.as_object_mut() else {
        return value;
    };
    if let Some(hooks) = top.get_mut("hooks").and_then(Value::as_object_mut) {
        hooks.retain(|event, groups| {
            let Some(groups) = groups.as_array_mut() else {
                return true;
            };
            let before = groups.len();
            groups.retain(|group| !is_ours(group));
            !groups.is_empty() || (before == 0 && !is_our_event(event))
        });
        if hooks.is_empty() {
            top.remove("hooks");
        }
    }
    value
}

// ---- The file ----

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
    let old = before.as_ref().map(|current| &*current.bytes);
    let edit = add_hooks(old, server).map_err(|refusal| refusal.error(settings))?;
    let Edit::Changed(new) = edit else {
        writeln!(out, "The hooks are already in {}.", settings.display())?;
        return Ok(());
    };
    if new.len() > MAX_BYTES {
        // An undo would then refuse the file that this made.
        return Err(Refusal::NotWritable("with the hooks it is larger than 1 MiB").error(settings));
    }

    writeln!(out, "{}", settings.display())?;
    show_groups(out, '-', old)?;
    show_groups(out, '+', Some(&new))?;
    let stamp = Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    if let Some(old) = old {
        let backup = free_backup(settings, &stamp)?;
        writeln!(out, "The backup is {}", backup.display())?;
        if parsed(old).is_ok_and(|(_, value)| value["disableAllHooks"] == true) {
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
    show_groups(out, '-', Some(&current.bytes))?;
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

/// One line for each group of ours in the text.
fn show_groups(out: &mut dyn Write, sign: char, text: Option<&[u8]>) -> Result<()> {
    let Some(Ok((text, _))) = text.map(parsed) else {
        return Ok(());
    };
    let Ok(shape) = read_shape(text) else {
        return Ok(());
    };
    for (event, group) in shape.ours() {
        // The name of any other event is the person's text.
        let event = if is_our_event(event) {
            format!("hooks.{event}")
        } else {
            "another event".to_owned()
        };
        writeln!(out, "{sign} {event}: {group}")?;
    }
    Ok(())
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
        // The group first: the mode's group bits are meant for that group.
        if file.metadata()?.gid() != like.group {
            fchown(&*file, None, Some(like.group))?;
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

    use super::*;

    /// One file per way of writing JSON that a parse and a print would change.
    const FILES: [(&str, &str); 13] = [
        (
            "tabs",
            "{\n\t\"model\": \"a\",\n\t\"env\": {\n\t\t\"A\": \"b\"\n\t}\n}\n",
        ),
        (
            "four spaces",
            "{\n    \"z\": 1,\n    \"a\": [1,2,   3]\n}\n",
        ),
        ("one line", r#"{"z":1, "a" : {"b":[ ]}}"#),
        (
            "carriage returns",
            "{\r\n  \"z\": 1,\r\n  \"hooks\": {\r\n    \"Stop\": []\r\n  }\r\n}\r\n",
        ),
        (
            "an escaped letter",
            "{\n  \"name\": \"caf\\u00e9 \\/ é\"\n}\n",
        ),
        ("numbers", "{\n  \"a\": 1.0,\n  \"b\": 1e3,\n  \"c\": -0\n}"),
        (
            "hooks of the person",
            "{\n  \"hooks\": {\n    \"SessionStart\": [\n      { \"hooks\": [{ \"type\": \"command\", \"command\": \"mine\" }] }\n    ],\n    \"PostToolUse\": [{\"matcher\":\"Bash\",\"hooks\":[{\"type\":\"command\",\"command\":\"mine too\"}]}]\n  },\n  \"z\": 1\n}\n",
        ),
        ("empty hooks", "{\n  \"hooks\": {},\n  \"z\": 1\n}\n"),
        (
            "an empty event",
            "{\n  \"hooks\": {\n    \"SessionEnd\": [\n    ]\n  }\n}\n",
        ),
        ("empty hooks on one line", r#"{"hooks": {}}"#),
        ("an empty object", "{}"),
        ("an empty object on two lines", "\n{\n}\n\n"),
        (
            "escapes in the keys",
            r#"{"hook\u0073": {"Session\u0053tart": []}, "z": 1}"#,
        ),
    ];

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

    fn added(text: &str, server: &str) -> String {
        match add_hooks(Some(text.as_bytes()), server).unwrap() {
            Edit::Changed(new) => String::from_utf8(new).unwrap(),
            Edit::Unchanged => panic!("nothing was added"),
        }
    }

    fn removed(text: &str) -> String {
        match remove_hooks(text.as_bytes()).unwrap() {
            Edit::Changed(new) => String::from_utf8(new).unwrap(),
            Edit::Unchanged => panic!("nothing was removed"),
        }
    }

    fn value(text: impl AsRef<[u8]>) -> Value {
        serde_json::from_slice(text.as_ref()).unwrap()
    }

    fn handler(command: &str) -> Value {
        json!({ "type": "command", "command": command })
    }

    #[test]
    fn the_groups_run_the_one_command() {
        let groups = hook_groups("library");
        assert_eq!(
            groups.each_ref().map(|(event, _)| *event),
            [
                "SessionStart",
                "UserPromptSubmit",
                "PostToolUse",
                "SessionEnd"
            ]
        );
        let timed = |seconds| json!({"hooks": [{"type": "command", "command": "hades-viewer hook 2>/dev/null || true", "timeout": seconds}]});
        assert_eq!(groups[0].1, timed(2));
        assert_eq!(groups[1].1, timed(2));
        assert_eq!(
            groups[2].1,
            json!({"matcher": "mcp__library__.*", "hooks": [{"type": "command", "command": "hades-viewer hook 2>/dev/null || true", "async": true}]})
        );
        assert_eq!(groups[3].1, timed(1));
    }

    #[test]
    fn every_other_byte_stays() {
        for (name, old) in FILES {
            let mut new = added(old, "hades");
            // From the front, so each place is the one in the old text.
            for part in insertions(old, &read_shape(old).unwrap(), "hades") {
                let end = part.at + part.text.len();
                assert_eq!(new.get(part.at..end), Some(&*part.text), "{name}");
                new.replace_range(part.at..end, "");
            }
            assert_eq!(new, old, "{name}");
        }
    }

    #[test]
    fn the_new_lines_look_like_the_others() {
        let new = added("{\n\t\"z\": 1\n}\n", "hades");
        assert!(
            new.starts_with(
                "{\n\t\"hooks\": {\n\t\t\"PostToolUse\": [\n\t\t\t{\n\t\t\t\t\"hooks\": [\n"
            ),
            "{new}"
        );
        assert!(new.ends_with("\n\t\t]\n\t},\n\t\"z\": 1\n}\n"), "{new}");

        let new = added("{\r\n  \"hooks\": {}\r\n}\r\n", "hades");
        assert_eq!(
            new.matches('\n').count(),
            new.matches("\r\n").count(),
            "{new}"
        );
        assert!(new.ends_with("\r\n    ]\r\n  }\r\n}\r\n"), "{new}");

        let new = added(r#"{"z":1}"#, "hades");
        assert!(!new.contains('\n'), "{new}");
        assert!(new.ends_with(r#"]},"z":1}"#), "{new}");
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
    fn a_new_server_name_replaces_the_matcher() {
        for (name, old) in FILES {
            let first = added(old, "hades");
            let second = added(&first, "library");
            assert!(!second.contains("mcp__hades__"), "{name}");
            assert!(second.contains("mcp__library__.*"), "{name}");
            assert_eq!(
                second.matches(HOOK_COMMAND).count(),
                4,
                "{name}: each hook is there once"
            );
        }
    }

    #[test]
    fn hooks_that_are_there_twice_or_in_part_become_four() {
        let [start, ..] = hook_groups("hades");
        let old = json!({"hooks": {"SessionStart": [start.1, start.1], "Stop": [start.1]}});
        let new = value(added(&old.to_string(), "hades"));
        assert_eq!(new["hooks"]["SessionStart"], json!([start.1]));
        assert_eq!(new["hooks"].as_object().unwrap().len(), 4);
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

    /// "Every handler" is true of a list without one.
    #[test]
    fn a_group_without_a_handler_is_not_ours() {
        let old = r#"{"hooks": {"SessionStart": [{"hooks": []}]}}"#;
        assert!(remove_hooks(old.as_bytes()).unwrap() == Edit::Unchanged);
        let new = added(old, "hades");
        assert_eq!(
            value(&new)["hooks"]["SessionStart"][1],
            json!({"hooks": []})
        );
        assert_eq!(removed(&new), old);
    }

    #[test]
    fn a_wrong_result_is_not_written() {
        let old = r#"{"z": 1, "hooks": {"Stop": [{"hooks": []}]}}"#;
        let new = added(old, "hades");
        let wanted = hook_groups("hades");
        assert!(checked(old, new.clone(), &wanted).is_ok());
        for wrong in [
            new.replace(r#""z": 1"#, r#""z": 2"#),
            new.replace(r#""z": 1, "#, ""),
            new.replace(r#"{"hooks": []}"#, ""),
            new.replace("SessionEnd", "SessionStop"),
            new.replace("mcp__hades__", "mcp__other__"),
            format!("{new},"),
            old.to_owned(),
        ] {
            assert!(
                matches!(
                    checked(old, wrong.clone(), &wanted),
                    Err(Refusal::WrongResult)
                ),
                "{wrong}"
            );
        }
        // A removal that left one of them.
        assert!(checked(&new, new.clone(), &[]).is_err());
        assert!(checked(&new, old.to_owned(), &[]).is_ok());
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
            assert_eq!(
                without_ours(value(old)),
                without_ours(value(&left)),
                "{name}"
            );
        }
        // Where the lists had something in them, not one byte is lost.
        let (_, old) = FILES[6];
        let [start, _, tool, _] = hook_groups("hades");
        let both = json!({"hooks": {"SessionStart": [start.1], "PostToolUse": [tool.1]}});
        assert_eq!(removed(&both.to_string()), "{}");
        assert_eq!(removed(&added(old, "hades")), old);
    }

    #[test]
    fn a_removal_takes_one_comma_with_each_group() {
        let ours = hook_groups("hades")[0].1.to_string();
        for (list, left) in [
            (format!("[ {ours} , 1x ]"), "[ 1x ]"),
            (format!("[ 1x, {ours} ]"), "[ 1x ]"),
            (format!("[1x,{ours},2x,{ours},{ours}]"), "[1x,2x]"),
            (format!("[{ours},{ours},1x,{ours},2x]"), "[1x,2x]"),
        ] {
            let theirs = |text: &str| {
                let text = text
                    .replace("1x", r#"{"hooks":[]}"#)
                    .replace("2x", r#"{"hooks":[],"n":2}"#);
                format!(r#"{{"hooks":{{"Stop":{text}}}}}"#)
            };
            assert_eq!(removed(&theirs(&list)), theirs(left));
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

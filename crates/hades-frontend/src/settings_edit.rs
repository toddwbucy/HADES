//! The hooks of the pairing as an edit of a settings text: text in, text out
//! (g9 step 3). `claude_setup` does the work on the file.
//!
//! The text belongs to the person. It can hold secrets and hooks of their own,
//! so it is parsed only for its shape and changed as text, and whatever this
//! code does not know is refused. No message quotes any of it except our own
//! hooks.

// Used from Task 7 on (g9 step 3).
#![allow(dead_code)]

use std::fmt;
use std::ops::Range;
use std::path::Path;

use anyhow::anyhow;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::ser::PrettyFormatter;
use serde_json::value::RawValue;
use serde_json::{Value, json};

use crate::hook::HOOK_COMMAND;

const JSON_SPACE: [char; 4] = [' ', '\t', '\r', '\n'];

const BY_HAND: &str =
    "`hades-viewer claude-setup` prints the hooks as a block, for an edit by hand.";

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

    pub(crate) fn error(&self, path: &Path) -> anyhow::Error {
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
pub(crate) fn add_hooks(current: Option<&[u8]>, server: &str) -> Result<Edit, Refusal> {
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
pub(crate) fn remove_hooks(current: &[u8]) -> Result<Edit, Refusal> {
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

// ---- What the question shows ----

/// One line for each group of ours in the text, none for a text that an edit
/// would refuse.
pub(crate) fn group_lines(sign: char, text: &[u8]) -> String {
    let Ok((text, _)) = parsed(text) else {
        return String::new();
    };
    let Ok(shape) = read_shape(text) else {
        return String::new();
    };
    let line = |(event, group): (&str, Value)| {
        // The name of any other event is the person's text.
        if is_our_event(event) {
            format!("{sign} hooks.{event}: {group}\n")
        } else {
            format!("{sign} another event: {group}\n")
        }
    };
    shape.ours().into_iter().map(line).collect()
}

/// Whether the file turns every hook off, ours with them.
pub(crate) fn all_hooks_off(text: &[u8]) -> bool {
    parsed(text).is_ok_and(|(_, value)| value["disableAllHooks"] == true)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One file per way of writing JSON that a parse and a print would change.
    pub(crate) const FILES: [(&str, &str); 13] = [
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

    pub(crate) fn added(text: &str, server: &str) -> String {
        match add_hooks(Some(text.as_bytes()), server).unwrap() {
            Edit::Changed(new) => String::from_utf8(new).unwrap(),
            Edit::Unchanged => panic!("nothing was added"),
        }
    }

    pub(crate) fn value(text: impl AsRef<[u8]>) -> Value {
        serde_json::from_slice(text.as_ref()).unwrap()
    }

    fn removed(text: &str) -> String {
        match remove_hooks(text.as_bytes()).unwrap() {
            Edit::Changed(new) => String::from_utf8(new).unwrap(),
            Edit::Unchanged => panic!("nothing was removed"),
        }
    }

    /// The value without our groups, to compare two files by what is theirs.
    pub(crate) fn theirs(text: &str) -> Value {
        without_ours(value(text))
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

    #[test]
    fn a_removal_gives_the_text_from_before_the_insertion() {
        let (_, old) = FILES[6];
        let [start, _, tool, _] = hook_groups("hades");
        let both = json!({"hooks": {"SessionStart": [start.1], "PostToolUse": [tool.1]}});
        assert_eq!(removed(&both.to_string()), "{}");
        assert_eq!(removed(&added(old, "hades")), old);
    }
}

//! The `home_*` tools of the stand-in endpoint, in memory: as far as a run of the
//! folder screen needs them, and with none of the endpoint's checks.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value, json};

const ROOT: &str = "root";

#[derive(Default)]
pub struct Home {
    revision: u64,
    rows: BTreeMap<String, Map<String, Value>>,
    /// By node and rule.
    choices: BTreeMap<(String, String), Value>,
    /// The files whose bytes are held.
    held: BTreeSet<String>,
    /// The files that have an edge to what was read of them. `home_forget` goes by
    /// these and by the gone rows, as in `hades-core/src/home/forget.rs`.
    edges: BTreeSet<String>,
    /// The report of the last job, as `hades-cli`'s `home_read` writes it.
    report: Value,
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_owned()
}

impl Home {
    /// The places of the present rows, each with the state of a file.
    pub fn places(&self) -> BTreeMap<String, Option<String>> {
        let present = self.rows.keys().filter(|key| self.present(key));
        present
            .map(|key| {
                let mut names = Vec::new();
                let mut at = key.clone();
                while let Some(row) = self.rows.get(&at) {
                    names.push(text(&row["name"]));
                    at = text(&row["parent"]);
                }
                names.reverse();
                let state = self.rows[key].get("state").and_then(Value::as_str);
                (names.join("/"), state.map(str::to_owned))
            })
            .collect()
    }

    fn present(&self, key: &str) -> bool {
        self.rows.get(key).is_some_and(|row| row["present"] == true)
    }

    fn is_file(&self, key: &str) -> bool {
        self.rows[key]["kind"] == "file"
    }

    fn is_read(&self, key: &str) -> bool {
        let state = self.rows[key].get("state").and_then(Value::as_str);
        self.is_file(key) && state.is_some_and(|state| state != "mapped")
    }

    /// The nearest choice at or above the file, and no choice by type.
    fn chosen(&self, key: &str) -> bool {
        let mut at = key.to_owned();
        loop {
            let has = |rule: &str| self.choices.contains_key(&(at.clone(), rule.into()));
            if has("exclude") {
                return false;
            }
            if has("include") {
                return true;
            }
            if at == ROOT {
                return false;
            }
            at = match self.rows.get(&at) {
                Some(row) => text(&row["parent"]),
                None => ROOT.into(),
            };
        }
    }

    fn list(&self, arguments: &Value) -> Value {
        let rows: Vec<Value> = if arguments["chosen"] == true {
            self.rows
                .keys()
                .filter(|key| self.present(key) && self.is_file(key) && self.chosen(key))
                .map(|key| {
                    let kept = self.held.contains(key);
                    let upload = if kept { "kept" } else { "wanted" };
                    json!({"_key": key, "upload": upload, "content_hash": null})
                })
                .collect()
        } else {
            self.rows.values().cloned().map(Value::Object).collect()
        };
        json!({"revision": self.revision, "rows": rows, "next": null,
               "limits": {"batch_ops": 2000, "list_limit": 2000, "max_file": null}})
    }

    fn apply(&mut self, arguments: &Value) -> Value {
        let mut applied =
            BTreeMap::from(["add", "move", "change", "gone", "back"].map(|op| (op, 0)));
        let mut withheld = 0;
        for op in arguments["ops"].as_array().unwrap() {
            let key = text(&op["key"]);
            let name = op["op"].as_str().unwrap();
            *applied.get_mut(name).unwrap() += 1;
            if name == "gone" {
                let holds = self.rows.values().any(|row| row["parent"] == key.as_str());
                if op.get("reason").is_none() && (self.is_read(&key) || holds) {
                    let row = self.rows.get_mut(&key).unwrap();
                    row.insert("present".into(), json!(false));
                    if row["kind"] == "file" {
                        row.insert("state".into(), json!("gone"));
                    }
                } else {
                    self.rows.remove(&key);
                }
                // With a reason the edge leaves with the row, and its reading too.
                if op.get("reason").is_some() {
                    withheld += u64::from(self.edges.remove(&key));
                }
                continue;
            }
            let row = self.rows.entry(key).or_default();
            row.insert("_key".into(), op["key"].clone());
            for field in ["parent", "name"] {
                if let Some(value) = op.get(field) {
                    row.insert(field.into(), value.clone());
                }
            }
            if let Some(node) = op["node"].as_object() {
                row.extend(node.clone());
            }
            row.insert("present".into(), json!(true));
            if name == "add" && row["kind"] == "file" {
                row.insert("state".into(), json!("mapped"));
            }
            let read = row.get("state").is_some_and(|state| state == "current");
            if read && matches!(name, "change" | "back") {
                row.insert("state".into(), json!("drifted"));
            }
        }
        self.revision += 1;
        let mut reply = json!({"revision": self.revision, "applied": applied, "unchanged": 0});
        if withheld > 0 {
            reply["withheld"] = json!({"readings": withheld, "links_cut": 0});
        }
        reply
    }

    fn choose(&mut self, arguments: &Value) -> Value {
        for entry in arguments["remove"].as_array().into_iter().flatten() {
            self.choices.retain(|(node, _), _| entry["node"] != **node);
        }
        for entry in arguments["set"].as_array().into_iter().flatten() {
            let patterns = entry.get("patterns").cloned().unwrap_or_else(|| json!([]));
            self.choices
                .insert((text(&entry["node"]), text(&entry["rule"])), patterns);
        }
        let choices: Vec<Value> = self
            .choices
            .iter()
            .map(|((node, rule), patterns)| {
                let kind = self.rows.get(node).map(|row| row["kind"].clone());
                json!({"node": node, "rule": rule, "patterns": patterns, "kind": kind})
            })
            .collect();
        json!({"choices": choices, "more": false})
    }

    /// Every chosen file that waits and whose bytes are held is read, in a job: the
    /// reply names it, and `ingest_status` gives its report.
    fn ingest(&mut self, dry: bool) -> Value {
        let read: Vec<String> = self
            .held
            .iter()
            .filter(|key| self.present(key) && self.chosen(key))
            .filter(|key| self.rows[*key]["state"] != "current")
            .cloned()
            .collect();
        if dry {
            return json!({"dry_run": true, "counts": {"documents": read.len(),
                          "code_files": 0, "cannot_read": 0, "complete": true}});
        }
        if read.is_empty() {
            return json!({"job_id": null, "status": "nothing_to_read"});
        }
        self.report = json!({
            "outcome": "completed", "copies_removed": 0, "analyzers": "in_process",
            "documents": {"read": read.len(), "unchanged": 0, "failed": 0},
            "code": {"read": 0, "unchanged": 0, "failed": 0, "roots": 0},
            "needs_bytes": 0, "left": 0, "drifted": 0, "kept_for_links": 0,
            "withheld": {"readings": 0, "links_cut": 0}, "not_read": [],
            "failed_total": 0, "failed": [], "names_left": false,
        });
        for key in read {
            self.edges.insert(key.clone());
            let row = self.rows.get_mut(&key).unwrap();
            row.insert("state".into(), json!("current"));
        }
        json!({"job_id": "00000000000000000000000000000001", "status": "running"})
    }

    /// Which files are listed, and why: those with an edge and the rows of gone
    /// files; `gone` when the row is absent or not present, else `not_chosen`, and a
    /// chosen file that is there is never listed. `gone_only` leaves the others out.
    /// No file here has a link, so `with_links` and `kept_for_links` change nothing.
    fn forget(&mut self, arguments: &Value) -> Value {
        let dry = arguments["dry_run"] == true;
        let gone_only = arguments["gone_only"] == true;
        let mut listed = self.edges.clone();
        let rows = self.rows.keys();
        listed.extend(
            rows.filter(|key| !self.present(key) && self.is_file(key))
                .cloned(),
        );
        let mut readings = Vec::new();
        for key in listed {
            let present = self.present(&key);
            if present && (gone_only || self.chosen(&key)) {
                continue;
            }
            let why = if present { "not_chosen" } else { "gone" };
            let name = self.rows.get(&key).map(|row| row["name"].clone());
            readings.push(json!({"file": key, "reading": null, "name": name,
                                 "why": why, "links": {}, "done": !dry}));
        }
        if !dry {
            for reading in &readings {
                let key = text(&reading["file"]);
                self.held.remove(&key);
                self.edges.remove(&key);
                if self.present(&key) {
                    let row = self.rows.get_mut(&key).unwrap();
                    row.insert("state".into(), json!("mapped"));
                } else {
                    self.rows.remove(&key);
                }
            }
        }
        let removed = if dry { 0 } else { readings.len() };
        json!({"dry_run": dry, "removed": removed, "kept_for_links": 0,
               "next": null, "readings": readings})
    }

    pub fn reply(&mut self, tool: &str, arguments: &Value) -> Value {
        match tool {
            "home_list" => self.list(arguments),
            "home_apply" => self.apply(arguments),
            "home_choose" => self.choose(arguments),
            "home_put" => {
                let key = text(&arguments["key"]);
                if let Some(row) = self.rows.get_mut(&key) {
                    row.insert("content_hash".into(), arguments["sha256"].clone());
                }
                self.held.insert(key);
                json!({"key": arguments["key"], "held": true, "received": arguments["size"],
                       "part_bytes": 8 << 20})
            }
            "home_ingest" => self.ingest(arguments["dry_run"] == true),
            "ingest_status" => {
                json!({"job_id": arguments["job_id"], "status": "completed",
                       "result": {"success": true, "data": self.report}})
            }
            "home_forget" => self.forget(arguments),
            other => panic!("the stand-in has no tool named {other}"),
        }
    }
}

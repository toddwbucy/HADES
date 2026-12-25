//! Shared CLI output formatting.
//!
//! Provides a consistent output contract across all commands:
//! - **JSON envelope**: `{success, command, data, timestamp}` wrapper
//!   matching the Python HADES convention for automation compatibility.
//! - **Table format**: Simple column-aligned text for human readability.
//! - **Format validation**: Accepts "json", "jsonl", and "table".

use anyhow::Result;
use chrono::Utc;
use serde_json::Value;

// Global CLI choice also reaches handlers that historically hard-coded JSON (#164).
static FORMAT: std::sync::OnceLock<OutputFormat> = std::sync::OnceLock::new();

pub fn set_format(format: &str) {
    if let Ok(format) = OutputFormat::parse(format) {
        let _ = FORMAT.set(format);
    }
}

/// Supported output formats.
pub enum OutputFormat {
    Json,
    Jsonl,
    Table,
}

impl OutputFormat {
    /// Parse a format string, returning an error for unknown values.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "json" => Ok(Self::Json),
            "jsonl" => Ok(Self::Jsonl),
            "table" => Ok(Self::Table),
            other => {
                anyhow::bail!("unsupported format '{other}' — supported values: json, table, jsonl")
            }
        }
    }
}

/// Wrap data in the standard HADES JSON envelope.
///
/// Matches the Python HADES output convention:
/// ```json
/// { "success": true, "command": "db.collections", "data": {...}, "timestamp": "..." }
/// ```
pub fn envelope(command: &str, data: Value) -> Value {
    serde_json::json!({
        "success": true,
        "command": command,
        "data": data,
        "timestamp": Utc::now().to_rfc3339(),
    })
}

/// Wrap an error in the standard HADES JSON envelope.
///
/// `error_code` is the stable code a caller branches on (s12b:
/// `DATABASE_UNAVAILABLE` retries later, `PROXY_REFUSED` never will). It is
/// left out entirely when there is none, so errors without a code keep the
/// shape they always had.
pub fn error_envelope(command: &str, message: &str, error_code: Option<&str>) -> Value {
    let mut envelope = serde_json::json!({
        "success": false,
        "command": command,
        "error": message,
        "timestamp": Utc::now().to_rfc3339(),
    });
    if let Some(code) = error_code {
        envelope["error_code"] = Value::String(code.to_owned());
    }
    envelope
}

/// Report a top-level command failure that carries a stable error code.
///
/// stderr gets `error_code: <CODE>` first, then the error: that line is what an
/// ingest job's parent reads back out of the child's stderr tail. With the
/// default or an explicit `json`/`jsonl` format the envelope also goes to
/// stdout, so a script that only reads stdout sees the code too.
pub fn print_coded_error(command: &str, error: &anyhow::Error, code: &str) {
    eprintln!("error_code: {code}");
    eprintln!("Error: {error:?}");
    let message = hades_core::service::error_chain(error.as_ref());
    print_error_envelope(command, &message, Some(code));
}

/// Put an error envelope on stdout, in the chosen format. A table has no form
/// for one, so that caller reads the error on stderr alone.
pub fn print_error_envelope(command: &str, message: &str, error_code: Option<&str>) {
    match FORMAT.get() {
        Some(OutputFormat::Table) => {}
        format => {
            let envelope = error_envelope(command, message, error_code);
            let rendered = if matches!(format, Some(OutputFormat::Jsonl)) {
                serde_json::to_string(&envelope)
            } else {
                serde_json::to_string_pretty(&envelope)
            };
            if let Ok(rendered) = rendered {
                println!("{rendered}");
            }
        }
    }
}

/// Like [`print_output`], but with an explicit envelope `success` value.
///
/// `print_output` hardcodes `success: true`, which is right for commands whose
/// failure path is an early `Err` — by the time they print, they succeeded.
/// Batch commands are different: the batch RUNNING is not the batch
/// SUCCEEDING, and an envelope that says `success: true` above a result list
/// where every item failed misleads exactly the callers the JSON interface
/// exists for (#166). Batch commands pass their real outcome here.
pub fn print_output_with_success(command: &str, data: Value, format: &OutputFormat, success: bool) {
    let format = FORMAT.get().unwrap_or(format);
    match format {
        OutputFormat::Json | OutputFormat::Jsonl => {
            let mut wrapped = envelope(command, data);
            wrapped["success"] = Value::Bool(success);
            let s = if matches!(format, OutputFormat::Json) {
                serde_json::to_string_pretty(&wrapped)
            } else {
                serde_json::to_string(&wrapped)
            };
            println!("{}", s.unwrap_or_default());
        }
        OutputFormat::Table => print_table(&data),
    }
}

/// Print data in the requested format with the standard envelope and
/// `success: true` — correct for commands whose failure path is an early
/// `Err`; by the time they print, they succeeded. Batch commands with
/// per-item outcomes use [`print_output_with_success`].
pub fn print_output(command: &str, data: Value, format: &OutputFormat) {
    print_output_with_success(command, data, format, true)
}

/// Render a JSON value as a human-readable table.
///
/// Handles common output shapes:
/// - Object with a top-level array field → tabular rows
/// - Array of objects → tabular rows
/// - Simple object → key-value pairs
fn print_table(value: &Value) {
    match value {
        Value::Object(map) => {
            // Look for the primary array field to render as table rows.
            // Common patterns: "collections", "tasks", "results", etc.
            if let Some((key, arr)) = find_primary_array(map) {
                // Print any scalar fields as a header.
                for (k, v) in map {
                    if k != key && !v.is_array() && !v.is_object() {
                        eprintln!("{k}: {}", format_scalar(v));
                    }
                }
                print_array_table(arr);
            } else {
                // No array — print as key-value pairs.
                print_kv_table(map);
            }
        }
        Value::Array(arr) => {
            print_array_table(arr);
        }
        _ => {
            println!(
                "{}",
                serde_json::to_string_pretty(value).unwrap_or_default()
            );
        }
    }
}

/// Find the primary array field in an object for table rendering.
pub(super) fn find_primary_array(
    map: &serde_json::Map<String, Value>,
) -> Option<(&str, &Vec<Value>)> {
    // Prefer known field names.
    for name in &[
        "collections",
        "tasks",
        "results",
        "documents",
        "entries",
        "edges",
        "symbols",
        // `user list`: its report has other arrays too (s35).
        "users",
    ] {
        if let Some(Value::Array(arr)) = map.get(*name) {
            return Some((name, arr));
        }
    }
    // Fall back to the first array field.
    for (k, v) in map {
        if let Value::Array(arr) = v {
            return Some((k.as_str(), arr));
        }
    }
    None
}

/// Print an array of objects as aligned columns.
fn print_array_table(arr: &[Value]) {
    if arr.is_empty() {
        println!("(empty)");
        return;
    }

    // Collect all keys from the first object to determine columns.
    let columns: Vec<String> = match &arr[0] {
        Value::Object(map) => map.keys().cloned().collect(),
        _ => {
            // Array of scalars — just print one per line.
            for item in arr {
                println!("{}", format_scalar(item));
            }
            return;
        }
    };

    // Compute column widths using character count (safe for multi-byte UTF-8).
    let mut widths: Vec<usize> = columns.iter().map(|c| c.chars().count()).collect();
    let rows: Vec<Vec<String>> = arr
        .iter()
        .map(|item| {
            columns
                .iter()
                .enumerate()
                .map(|(i, col)| {
                    let s = match item.get(col) {
                        Some(v) => format_scalar(v),
                        None => String::new(),
                    };
                    let char_len = s.chars().count();
                    if char_len > widths[i] {
                        widths[i] = char_len;
                    }
                    s
                })
                .collect()
        })
        .collect();

    // Cap column widths at 60 chars for readability.
    for w in &mut widths {
        if *w > 60 {
            *w = 60;
        }
    }

    // Print header.
    let header: String = columns
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{:width$}", c, width = widths[i]))
        .collect::<Vec<_>>()
        .join("  ");
    println!("{header}");
    let separator: String = widths
        .iter()
        .map(|w| "-".repeat(*w))
        .collect::<Vec<_>>()
        .join("  ");
    println!("{separator}");

    // Print rows.
    for row in &rows {
        let line: String = row
            .iter()
            .enumerate()
            .map(|(i, val)| {
                let char_len = val.chars().count();
                let truncated = if char_len > widths[i] {
                    let mut s: String = val.chars().take(widths[i] - 1).collect();
                    s.push('…');
                    s
                } else {
                    val.clone()
                };
                format!("{:width$}", truncated, width = widths[i])
            })
            .collect::<Vec<_>>()
            .join("  ");
        println!("{line}");
    }
}

/// Print an object as key-value pairs.
fn print_kv_table(map: &serde_json::Map<String, Value>) {
    let max_key_len = map.keys().map(|k| k.len()).max().unwrap_or(0);
    for (k, v) in map {
        match v {
            Value::Object(_) | Value::Array(_) => {
                println!(
                    "{:width$}  {}",
                    k,
                    serde_json::to_string_pretty(v).unwrap_or_default(),
                    width = max_key_len
                );
            }
            _ => {
                println!("{:width$}  {}", k, format_scalar(v), width = max_key_len);
            }
        }
    }
}

/// Format a scalar JSON value for display.
fn format_scalar(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        _ => serde_json::to_string(v).unwrap_or_default(),
    }
}

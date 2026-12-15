//! The CLI names proxy failures (s12b, spec 2.4): `error_code: <CODE>` as the
//! first stderr line of the error, and with `-f json` an error envelope on
//! stdout carrying `error_code`. No ArangoDB is involved: the pinned socket
//! does not exist.

use std::process::Command;

use serde_json::Value;

fn run(args: &[&str]) -> std::process::Output {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("rw.sock");
    let config = dir.path().join("hades.json");
    std::fs::write(
        &config,
        serde_json::to_vec(&serde_json::json!({
            "database": {
                "name": "s12b_cli_codes",
                "sockets": {
                    "readonly": dir.path().join("ro.sock"),
                    "readwrite": missing,
                    "fallback": false,
                },
            },
        }))
        .unwrap(),
    )
    .unwrap();
    Command::new(env!("CARGO_BIN_EXE_hades"))
        .args(args)
        .env("HADES_CONFIG", &config)
        .env_remove("HADES_DATABASE")
        .env_remove("ARANGO_SOCKET_FALLBACK")
        .env_remove("ARANGO_RO_SOCKET")
        .env_remove("ARANGO_RW_SOCKET")
        .output()
        .unwrap()
}

#[test]
fn cli_prints_error_code_line_and_json_envelope() {
    let output = run(&["-f", "json", "db", "insert", "c", "--data", r#"{"a":1}"#]);
    assert!(!output.status.success());

    let stderr = String::from_utf8_lossy(&output.stderr);
    let first = stderr
        .lines()
        .find(|line| line.starts_with("error_code:"))
        .unwrap_or_else(|| panic!("no error_code line in stderr: {stderr}"));
    assert_eq!(first, "error_code: DATABASE_UNAVAILABLE", "{stderr}");
    // Tracing lines may precede the error; the code leads the error itself.
    let lines: Vec<&str> = stderr.lines().collect();
    let at = lines.iter().position(|l| *l == first).unwrap();
    assert!(
        lines.get(at + 1).is_some_and(|l| l.starts_with("Error:"))
            && lines[at..].iter().any(|l| l.contains("does not exist")),
        "the message follows the code line: {stderr}"
    );

    let envelope: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("no JSON envelope ({e}): {output:?}"));
    assert_eq!(envelope["success"], false);
    assert_eq!(envelope["error_code"], "DATABASE_UNAVAILABLE");
    assert!(
        envelope["error"]
            .as_str()
            .is_some_and(|m| m.contains("does not exist")),
        "{envelope}"
    );
}

#[test]
fn cli_table_format_prints_code_line_without_envelope() {
    let output = run(&["-f", "table", "db", "insert", "c", "--data", r#"{"a":1}"#]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr
            .lines()
            .any(|l| l == "error_code: DATABASE_UNAVAILABLE"),
        "{stderr}"
    );
    assert!(output.stdout.is_empty(), "{:?}", output.stdout);
}

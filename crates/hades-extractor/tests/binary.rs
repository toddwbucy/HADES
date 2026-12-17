//! The `hades-extractor` binary as systemd runs it: a child process, signals,
//! and what reaches its stderr (the journal).

mod common;

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::pdf_fixture::{PageSpec, build_pdf};
use hades_core::persephone::extraction::{ExtractOptions, ExtractionClient};
use hades_extractor::config::REQUIRED_MODELS;

/// The running binary, its stderr collected by a reader thread. Dropping it
/// kills the child, so a failed assertion cannot leave it running.
struct Service {
    child: Child,
    stderr: Arc<Mutex<String>>,
    socket: PathBuf,
}

impl Service {
    fn start(models: &Path, socket: &Path) -> Service {
        Service::start_in(None, models, socket)
    }

    /// Start the binary in `cwd`, against which a relative `models` or
    /// `socket` is resolved.
    fn start_in(cwd: Option<&Path>, models: &Path, socket: &Path) -> Service {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hades-extractor"));
        if let Some(cwd) = cwd {
            command.current_dir(cwd);
        }
        let mut child = command
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HADES_EXTRACTOR_SOCKET", socket)
            .env("DOCLING_RS_MODELS_DIR", models)
            .env("HADES_EXTRACTOR_WORKERS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr = Arc::new(Mutex::new(String::new()));
        let pipe = child.stderr.take().unwrap();
        let sink = stderr.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines() {
                let Ok(line) = line else { break };
                let mut s = sink.lock().unwrap();
                s.push_str(&line);
                s.push('\n');
            }
        });
        let service = Service {
            child,
            stderr,
            socket: cwd.map_or_else(|| socket.to_path_buf(), |cwd| cwd.join(socket)),
        };
        service.wait_for_log("extraction service ready");
        service
    }

    fn log(&self) -> String {
        self.stderr.lock().unwrap().clone()
    }

    fn wait_for_log(&self, needle: &str) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !self.log().contains(needle) {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {needle:?}; stderr so far:\n{}",
                self.log()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn signal(&self, sig: libc::c_int) {
        // SAFETY: `kill` on the PID of our own child, which has not been
        // reaped (`wait` has not returned), so the PID cannot be reused.
        let rc = unsafe { libc::kill(self.child.id() as libc::pid_t, sig) };
        assert_eq!(rc, 0, "kill failed");
    }

    /// The exit code, or `None` if the child is still running at `within`.
    fn exit_within(&mut self, within: Duration) -> Option<i32> {
        let deadline = Instant::now() + within;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return Some(status.code().expect("exited, not killed by a signal"));
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Empty files where the models would be: enough for the startup check, and
/// for conversions that never load a model (text, Office, HTML).
fn fake_models() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fake_models_in(dir.path());
    dir
}

fn fake_models_in(dir: &Path) {
    for m in REQUIRED_MODELS {
        let p = dir.join(m);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"").unwrap();
    }
}

/// Library `eprintln!` output (docling.rs, ONNX Runtime) can quote document
/// content and must not reach the journal; the service's own tracing output
/// must. A windows-1252 text file makes docling.rs print its encoding guess.
// Multi-threaded: the waits below block the test's thread, and the client's
// connection tasks must keep running meanwhile.
#[tokio::test(flavor = "multi_thread")]
async fn library_stderr_is_discarded_and_tracing_is_kept() {
    let models = fake_models();
    let work = tempfile::tempdir().unwrap();
    let socket = work.path().join("run").join("extractor.sock");
    let mut service = Service::start(models.path(), &socket);

    let text = work.path().join("latin1.txt");
    // "café" in windows-1252: not UTF-8, so docling.rs guesses the encoding
    // and says so on stderr.
    std::fs::write(&text, b"HADES format parity caf\xe9 sentence\n").unwrap();
    let client = ExtractionClient::connect_unix_at(&socket).await.unwrap();
    let r = client
        .extract_file(&text, ExtractOptions::all())
        .await
        .unwrap();
    assert!(r.full_text.contains("caf\u{e9}"), "{}", r.full_text);

    // The client keeps its connection open: an idle connection must not hold
    // the shutdown up.
    service.signal(libc::SIGTERM);
    assert_eq!(service.exit_within(Duration::from_secs(30)), Some(0));
    drop(client);
    let log = service.log();
    assert!(log.contains("extraction service ready"), "{log}");
    assert!(log.contains("extract request"), "{log}");
    assert!(log.contains("extraction service stopped"), "{log}");
    assert!(
        !log.contains("not UTF-8"),
        "library output reached stderr:\n{log}"
    );
    assert!(!socket.exists(), "the socket is removed on shutdown");
    eprintln!("child stderr:\n{log}");
}

/// Libraries that log through the `log` crate (lopdf, html5ever, usvg,
/// calamine) can quote document content in their records, as library
/// `eprintln!` can, so none of it is bridged into the journal (R16, security
/// fix F3). A PDF with a broken `startxref` makes lopdf, loading it for
/// scanned detection, log that it recovered the cross-reference table.
#[tokio::test(flavor = "multi_thread")]
async fn library_log_records_are_not_bridged_to_the_journal() {
    let models = fake_models();
    let work = tempfile::tempdir().unwrap();
    let socket = work.path().join("run").join("extractor.sock");
    let mut service = Service::start(models.path(), &socket);

    // The fixture ends in an xref stream (object 7, the catalog 6); a plain
    // trailer lets lopdf rebuild the table once `startxref` points nowhere.
    let mut pdf = build_pdf(&[PageSpec::letter().with_text(0)]);
    let at = pdf
        .windows(10)
        .rposition(|w| w == b"startxref\n")
        .expect("the fixture has a startxref");
    pdf.truncate(at);
    pdf.extend_from_slice(b"trailer\n<</Root 6 0 R/Size 8>>\nstartxref\n999999\n%%EOF\n");
    let path = work.path().join("broken-xref.pdf");
    std::fs::write(&path, &pdf).unwrap();
    // A proof the fixture provokes the record: lopdf's own load recovers.
    assert!(lopdf::Document::load(&path).is_ok());

    let client = ExtractionClient::connect_unix_at(&socket).await.unwrap();
    // The fake models fail the conversion; the scanned detection before it
    // is what loads the PDF with lopdf.
    let _ = client.extract_file(&path, ExtractOptions::all()).await;
    service.signal(libc::SIGTERM);
    assert_eq!(service.exit_within(Duration::from_secs(30)), Some(0));
    drop(client);
    let log = service.log();
    assert!(log.contains("extract request"), "{log}");
    assert!(
        !log.contains("cross-reference") && !log.contains("lopdf"),
        "a library log record reached stderr:\n{log}"
    );
}

/// docling.rs resolves a model under `.models/` in the current directory
/// before `DOCLING_RS_MODELS_DIR`, so a service started in a directory holding
/// a `.models/` would load that set instead of the pinned one. The binary
/// resolves its own relative paths against the start directory, then moves
/// to `/`.
#[tokio::test(flavor = "multi_thread")]
async fn binary_leaves_its_start_dir_after_resolving_relative_paths() {
    let work = tempfile::tempdir().unwrap();
    fake_models_in(&work.path().join("models"));
    fake_models_in(&work.path().join(".models"));
    let mut service = Service::start_in(
        Some(work.path()),
        Path::new("models"),
        Path::new("run/extractor.sock"),
    );
    let cwd = std::fs::read_link(format!("/proc/{}/cwd", service.child.id())).unwrap();
    assert_eq!(cwd, Path::new("/"), "the service stayed in its start dir");

    let socket = work.path().join("run/extractor.sock");
    let client = ExtractionClient::connect_unix_at(&socket).await.unwrap();
    let text = work.path().join("note.md");
    std::fs::write(&text, b"# HADES start dir\n").unwrap();
    let r = client
        .extract_file(&text, ExtractOptions::all())
        .await
        .unwrap();
    assert!(r.full_text.contains("HADES start dir"), "{}", r.full_text);

    service.signal(libc::SIGTERM);
    assert_eq!(service.exit_within(Duration::from_secs(30)), Some(0));
    drop(client);
    assert!(
        !socket.exists(),
        "the relative socket path is removed on shutdown:\n{}",
        service.log()
    );
}

/// A page of 40 visible lines, so that a 40-page PDF keeps the layout model
/// busy for a long time on CPU.
fn text_page() -> PageSpec {
    let mut ops = String::from("BT /F1 12 Tf 14 TL 72 720 Td\n");
    for _ in 0..40 {
        ops.push_str("(HADES second signal sentence) Tj T*\n");
    }
    ops.push_str("ET\n");
    PageSpec::letter().with_raw_content(ops.as_bytes())
}

/// A second SIGTERM or SIGINT while the drain waits on a conversion exits at
/// once with the conventional code, removing the socket. Needs the real
/// models (opt in with `HADES_TEST_DOCLING_MODELS`), because only a model
/// conversion is slow enough to hold the drain open.
#[tokio::test(flavor = "multi_thread")]
async fn second_signal_during_drain_exits_at_once() {
    let Some(models) = std::env::var_os("HADES_TEST_DOCLING_MODELS") else {
        eprintln!("skipped: set HADES_TEST_DOCLING_MODELS to a docling.rs models directory");
        return;
    };
    let work = tempfile::tempdir().unwrap();
    let pdf = work.path().join("long.pdf");
    std::fs::write(&pdf, build_pdf(&vec![text_page(); 40])).unwrap();

    for (second, name, code) in [
        (libc::SIGTERM, "SIGTERM", 143),
        (libc::SIGINT, "SIGINT", 130),
    ] {
        let socket = work.path().join(format!("{name}.sock"));
        let mut service = Service::start(Path::new(&models), &socket);
        let client = ExtractionClient::connect_unix_at(&socket).await.unwrap();
        let pdf = pdf.clone();
        let request =
            tokio::spawn(async move { client.extract_file(&pdf, ExtractOptions::all()).await });
        service.wait_for_log("extract request");

        service.signal(libc::SIGTERM);
        service.wait_for_log("shutdown signal received");
        assert_eq!(
            service.exit_within(Duration::from_secs(1)),
            None,
            "the drain waits for the conversion"
        );

        service.signal(second);
        assert_eq!(
            service.exit_within(Duration::from_secs(10)),
            Some(code),
            "second {name}; stderr:\n{}",
            service.log()
        );
        let log = service.log();
        assert!(log.contains("second shutdown signal"), "{log}");
        assert!(!service.socket.exists(), "the socket is removed");
        // The client sees the connection go away, not a success.
        assert!(request.await.unwrap().is_err());
        eprintln!("second {name}: exit {code}; stderr:\n{log}");
    }
}

/// If stderr cannot be diverted, the service refuses to start: with fd 2
/// still on the journal, library output quoting a document would land there.
/// A descriptor limit of 4 leaves room for 0-2 and the log's duplicate of
/// stderr, so opening `/dev/null` fails with EMFILE, the cheapest way to make
/// the diversion fail without a mount namespace. The configuration is valid,
/// so only the diversion can stop it, and it must stop with the
/// no-restart code before it binds the socket.
#[test]
fn undiverted_stderr_refuses_to_start() {
    use std::os::unix::process::CommandExt;

    let models = fake_models();
    let work = tempfile::tempdir().unwrap();
    let socket = work.path().join("extract.sock");
    let mut command = Command::new(env!("CARGO_BIN_EXE_hades-extractor"));
    command
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HADES_EXTRACTOR_SOCKET", &socket)
        .env("DOCLING_RS_MODELS_DIR", models.path())
        .env("HADES_EXTRACTOR_WORKERS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // SAFETY: runs in the forked child before exec, and calls only
    // async-signal-safe system calls.
    unsafe {
        command.pre_exec(|| {
            // Descriptors the test process inherited without CLOEXEC (cargo's
            // jobserver pipe) would use up the limit before the loader runs;
            // close them at exec. Command's own error pipe is already CLOEXEC.
            if libc::syscall(
                libc::SYS_close_range,
                3u32,
                u32::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            ) == -1
            {
                return Err(std::io::Error::last_os_error());
            }
            let limit = libc::rlimit {
                rlim_cur: 4,
                rlim_max: 4,
            };
            if libc::setrlimit(libc::RLIMIT_NOFILE, &limit) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command.spawn().unwrap();
    let mut pipe = child.stderr.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut log = String::new();
        let _ = std::io::Read::read_to_string(&mut pipe, &mut log);
        log
    });
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the service started with stderr undiverted");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let log = reader.join().unwrap();
    assert_eq!(status.code(), Some(2), "stderr:\n{log}");
    assert!(log.contains("cannot divert library stderr"), "{log}");
    assert!(log.contains("refusing to start"), "{log}");
    assert!(!log.contains("extraction service ready"), "{log}");
    assert!(!socket.exists(), "no socket is bound");
}

/// A page cap that does not parse stops the service before it binds, with the
/// configuration exit code and the setting named in the journal.
#[test]
fn bad_max_pages_exits_2() {
    let models = fake_models();
    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_hades-extractor"))
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HADES_EXTRACTOR_SOCKET", dir.path().join("x.sock"))
        .env("DOCLING_RS_MODELS_DIR", models.path())
        .env("HADES_EXTRACTOR_MAX_PAGES", "2k")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Bounded: a service that ignored the setting would run until killed.
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut stderr = String::new();
    std::io::Read::read_to_string(&mut child.stderr.take().unwrap(), &mut stderr).unwrap();
    assert_eq!(status.and_then(|s| s.code()), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("HADES_EXTRACTOR_MAX_PAGES"),
        "journal must name the setting: {stderr}"
    );
    assert!(!dir.path().join("x.sock").exists());
}

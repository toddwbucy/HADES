mod common;

use common::pdf_fixture::{PageSpec, build_pdf_with_object_stream, write_pdf};
use hades_extractor::scanned::{ScanError, detect, detect_with_limit};

const FULL: [f64; 6] = [612.0, 0.0, 0.0, 792.0, 0.0, 0.0];
const HALF: [f64; 6] = [612.0, 0.0, 0.0, 396.0, 0.0, 0.0];

fn verdict(pages: &[PageSpec]) -> (usize, usize, bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = write_pdf(dir.path(), "t.pdf", pages);
    let v = detect(&path).unwrap();
    (v.pages, v.scanned_pages, v.scanned())
}

#[test]
fn full_page_image_with_invisible_text_is_scanned() {
    let page = PageSpec::letter().with_image(FULL).with_text(3);
    assert_eq!(verdict(&[page]), (1, 1, true));
}

#[test]
fn full_page_image_without_text_is_scanned() {
    let page = PageSpec::letter().with_image(FULL);
    assert_eq!(verdict(&[page]), (1, 1, true));
}

#[test]
fn visible_text_page_is_not_scanned() {
    let page = PageSpec::letter().with_text(0);
    assert_eq!(verdict(&[page]), (1, 0, false));
}

#[test]
fn half_page_image_is_not_scanned() {
    let page = PageSpec::letter().with_image(HALF).with_text(3);
    assert_eq!(verdict(&[page]), (1, 0, false));
}

#[test]
fn image_with_visible_text_is_not_scanned() {
    let page = PageSpec::letter().with_image(FULL).with_text(0);
    assert_eq!(verdict(&[page]), (1, 0, false));
}

#[test]
fn majority_rule() {
    let (s, b) = (PageSpec::scanned(), PageSpec::born_digital());
    assert_eq!(verdict(&[s.clone(), s.clone(), b.clone()]), (3, 2, true));
    assert_eq!(verdict(&[s, b]), (2, 1, false));
}

#[test]
fn image_inside_form_xobject_counts() {
    let page = PageSpec::letter()
        .with_image(FULL)
        .with_text(3)
        .form_wrapped();
    assert_eq!(verdict(&[page]), (1, 1, true));
}

#[test]
fn small_form_wrapped_image_is_not_scanned() {
    let page = PageSpec::letter().with_image(HALF).form_wrapped();
    assert_eq!(verdict(&[page]), (1, 0, false));
}

#[test]
fn image_overhanging_the_page_is_clipped_to_the_mediabox() {
    // Twice the page in each direction, centred: still covers the page.
    let page = PageSpec::letter().with_image([1224.0, 0.0, 0.0, 1584.0, -306.0, -396.0]);
    assert_eq!(verdict(&[page]), (1, 1, true));
    // Mostly off-page: under 90% inside the MediaBox.
    let page = PageSpec::letter().with_image([612.0, 0.0, 0.0, 792.0, 300.0, 0.0]);
    assert_eq!(verdict(&[page]), (1, 0, false));
}

#[test]
fn garbage_bytes_are_a_parse_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("junk.pdf");
    std::fs::write(&path, b"not a pdf").unwrap();
    assert!(matches!(detect(&path), Err(ScanError::Parse(_))));
}

#[test]
fn oversized_content_stream_is_unreadable_not_scanned() {
    let dir = tempfile::tempdir().unwrap();
    // 1 MiB of spaces deflates to about a kilobyte; the cap is 4 KiB.
    let bomb = PageSpec::letter().with_inflated_content(1024 * 1024);
    let path = write_pdf(dir.path(), "bomb.pdf", &[bomb, PageSpec::scanned()]);
    let v = detect_with_limit(&path, 4096).unwrap();
    assert_eq!((v.pages, v.scanned_pages, v.unreadable_pages), (2, 1, 1));
    // Under the default cap the same file reads fine.
    let v = detect(&path).unwrap();
    assert_eq!(v.unreadable_pages, 0);
}

#[test]
fn undecodable_content_is_counted_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let bad = PageSpec::letter().with_raw_content(b"BI /W 1 /H 1 ID \x00\x01\x02");
    let path = write_pdf(dir.path(), "bad.pdf", &[bad]);
    let v = detect(&path).unwrap();
    assert_eq!((v.pages, v.scanned_pages, v.unreadable_pages), (1, 0, 1));
}

#[test]
fn corrupt_flate_content_is_counted_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_pdf(
        dir.path(),
        "corrupt.pdf",
        &[PageSpec::letter().with_corrupt_flate()],
    );
    let v = detect(&path).unwrap();
    assert_eq!((v.pages, v.scanned_pages, v.unreadable_pages), (1, 0, 1));
}

/// Log output written while `f` runs on this thread.
///
/// One global subscriber is installed for the whole test binary, and its
/// writer appends to a thread-local buffer. A thread-scoped
/// `tracing::subscriber::with_default` is not enough: tests on other threads
/// run with no subscriber, and the first thread to reach a `warn!` callsite
/// can cache that callsite's interest as "never", so a scoped subscriber
/// installed later on another thread misses the event and the capture comes
/// back empty. A global subscriber keeps every callsite interesting, and the
/// thread-local buffer keeps each test's output separate. Detection runs on
/// the calling thread, so the events land in the caller's buffer.
fn logs_of(f: impl FnOnce()) -> String {
    use std::cell::RefCell;
    use std::sync::Once;

    thread_local! {
        static LOGS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    struct ThreadBuf;
    impl std::io::Write for ThreadBuf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            LOGS.with(|l| l.borrow_mut().extend_from_slice(b));
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(|| ThreadBuf)
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .expect("no other global subscriber in this test binary");
    });

    LOGS.with(|l| l.borrow_mut().clear());
    f();
    LOGS.with(|l| String::from_utf8(std::mem::take(&mut *l.borrow_mut())).unwrap())
}

/// F3: an unreadable page is logged by a fixed category, never by lopdf's
/// error text, which can carry bytes from the document (R16).
#[test]
fn unreadable_page_logs_a_fixed_category() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        (
            "decode",
            write_pdf(
                dir.path(),
                "bad.pdf",
                &[PageSpec::letter().with_raw_content(b"BI /W 1 /H 1 ID \x00\x01\x02")],
            ),
            None,
        ),
        (
            "decompress",
            write_pdf(
                dir.path(),
                "corrupt.pdf",
                &[PageSpec::letter().with_corrupt_flate()],
            ),
            None,
        ),
        (
            "cap",
            write_pdf(
                dir.path(),
                "bomb.pdf",
                &[PageSpec::letter().with_inflated_content(1024 * 1024)],
            ),
            Some(4096),
        ),
    ];
    for (category, path, cap) in cases {
        let logs = logs_of(|| {
            let v = match cap {
                Some(cap) => detect_with_limit(&path, cap),
                None => detect(&path),
            }
            .unwrap();
            assert_eq!(v.unreadable_pages, 1, "{category}");
        });
        let lines: Vec<&str> = logs
            .lines()
            .filter(|l| l.contains("PDF page content unreadable"))
            .collect();
        assert_eq!(lines.len(), 1, "{category}: {logs}");
        // The line ends with its fields: the page number and the category.
        assert!(
            lines[0].ends_with(&format!("page=1 reason=\"{category}\"")),
            "{category}: {}",
            lines[0]
        );
    }
}

#[test]
fn repeated_form_draws_share_the_page_budget() {
    let dir = tempfile::tempdir().unwrap();
    let form_page = |draws| {
        PageSpec::letter()
            .with_image(FULL)
            .form_wrapped()
            .with_form_draws(draws)
    };
    let one = write_pdf(dir.path(), "one.pdf", &[form_page(1)]);
    let many = write_pdf(dir.path(), "many.pdf", &[form_page(10)]);
    // Roomy enough for one draw of the form, not for ten.
    let cap = 150;
    let v = detect_with_limit(&one, cap).unwrap();
    assert_eq!((v.scanned_pages, v.unreadable_pages), (1, 0));
    let v = detect_with_limit(&many, cap).unwrap();
    assert_eq!((v.scanned_pages, v.unreadable_pages), (0, 1));
}

/// Saved graphics states are bounded, so a page of nothing but `q` cannot grow
/// the detector's stack without end.
#[test]
fn deeply_nested_graphics_state_is_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let nested = |n: usize| PageSpec::letter().with_raw_content("q\n".repeat(n).as_bytes());
    let path = write_pdf(dir.path(), "ok.pdf", &[nested(1024)]);
    assert_eq!(detect(&path).unwrap().unreadable_pages, 0);
    let path = write_pdf(dir.path(), "deep.pdf", &[nested(1025)]);
    assert_eq!(detect(&path).unwrap().unreadable_pages, 1);
}

/// One page's decompressed content is capped at 16 MiB.
#[test]
fn page_content_over_16_mib_is_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let page = PageSpec::letter().with_inflated_content(17 * 1024 * 1024);
    let path = write_pdf(dir.path(), "heavy.pdf", &[page]);
    assert_eq!(detect(&path).unwrap().unreadable_pages, 1);
}

/// `Document::load` inflates object streams eagerly, before any page cap
/// applies. The load is capped too, and a stream over the cap fails detection
/// (scanned "unknown") rather than inflating without bound.
#[test]
fn object_stream_bomb_fails_detection_not_memory() {
    let dir = tempfile::tempdir().unwrap();
    let pages = [PageSpec::scanned()];
    let bytes = build_pdf_with_object_stream(&pages, 256 * 1024);
    assert!(bytes.len() < 16 * 1024, "fixture must be a small file");
    let path = dir.path().join("bomb.pdf");
    std::fs::write(&path, &bytes).unwrap();

    // Under the default cap the same file reads normally, so the failure
    // below comes from the cap, not from the object-stream layout.
    let v = detect(&path).unwrap();
    assert_eq!((v.pages, v.scanned_pages), (1, 1));

    let err = detect_with_limit(&path, 64 * 1024).unwrap_err();
    assert!(matches!(err, ScanError::Parse(_)), "{err:?}");
}

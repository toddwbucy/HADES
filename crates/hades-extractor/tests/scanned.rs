mod common;

use common::pdf_fixture::{PageSpec, write_pdf};
use hades_extractor::scanned::{ScanError, detect};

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

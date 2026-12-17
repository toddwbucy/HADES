//! Formats parity with real docling.rs, through gRPC: ported from
//! `services/tests/test_docling_formats.py`.
//!
//! Opt in with `HADES_TEST_DOCLING_MODELS=<models dir>` (the directory
//! `scripts/install/fetch_docling_models.sh` fills). Without it the two tests
//! that need models (`office_and_text_formats_convert` and
//! `truncated_pdf_fails_closed`) return early with a skip note, so CI, which
//! has no models, passes. The rest load no model and always run: the Office
//! and text formats on declarative backends, `.json` read as text, and audio
//! and video refused by format. The conversions run on CPU; on a laptop run this
//! file alone with `--test-threads=1`.
//!
//! Every fixture is generated here, so no third-party document is committed.

mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};

use common::pdf_fixture::{PageSpec, build_pdf};
use hades_core::persephone::extraction::{ExtractOptions, ExtractionClient, ExtractionError};
use hades_extractor::config::Config;
use hades_extractor::docling_converter::DoclingConverter;
use hades_extractor::service::{ExtractorService, grpc_server};
use hades_extractor::socket::bind_socket;
use tonic::Code;

const SENTENCE: &str = "HADES format parity sentence";

/// The models directory, or `None` (with a note) when the run did not opt in.
fn models() -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("HADES_TEST_DOCLING_MODELS") else {
        eprintln!("skipped: set HADES_TEST_DOCLING_MODELS to a docling.rs models directory");
        return None;
    };
    static SET: Once = Once::new();
    SET.call_once(|| {
        // docling.rs reads its models from this variable, as the binary's
        // `main` arranges (R3).
        //
        // SAFETY: every test in this binary calls `models()` before it starts
        // a runtime or touches docling.rs, and `call_once` makes this the
        // only write, completed before any caller returns. While it runs, the
        // other test threads are blocked here or have not started, so no
        // thread reads the environment through libc; std's own readers
        // (libtest's) take std's environment lock, as `set_var` does.
        unsafe { std::env::set_var("DOCLING_RS_MODELS_DIR", &dir) };
    });
    Some(PathBuf::from(dir))
}

struct Harness {
    client: ExtractionClient,
    server: tokio::task::JoinHandle<()>,
    work: tempfile::TempDir,
    _sock: tempfile::TempDir,
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

/// The real service, one docling.rs worker, served on a private socket and
/// reached through the HADES client.
async fn harness(models: &Path) -> Harness {
    let models = models.to_str().expect("UTF-8 models path").to_string();
    let config = Config::from_lookup(|k| match k {
        "DOCLING_RS_MODELS_DIR" => Some(models.clone()),
        "HADES_EXTRACTOR_WORKERS" => Some("1".into()),
        "HADES_EXTRACTOR_IDLE_TIMEOUT" => Some("0".into()),
        _ => None,
    })
    .expect("the models directory passes the startup check");
    harness_with(config).await
}

/// The same service with a models directory that does not exist, built
/// directly because `Config::from_lookup` would refuse it at startup.
///
/// The Office and text backends are declarative and never open a model, so
/// this is still real docling.rs, through gRPC. It is what CI runs: the
/// runner has no models, and when s9 deleted `test_docling_formats.py`, the
/// Python test CI ran without models, this kept a real conversion of those
/// formats in CI.
async fn model_free_harness() -> Harness {
    harness_with(Config {
        socket: PathBuf::from("/nonexistent/extractor.sock"),
        ocr: true,
        picture_ocr: true,
        formula_enrichment: true,
        idle_timeout: None,
        workers: 1,
        max_pages: Some(hades_extractor::config::DEFAULT_MAX_PAGES),
        models_dir: PathBuf::from("/nonexistent/hades-extractor-models"),
    })
    .await
}

async fn harness_with(config: Config) -> Harness {
    let workers = vec![DoclingConverter::new(&config)];
    let service = Arc::new(ExtractorService::new(config, workers).unwrap());

    let sock = tempfile::tempdir().unwrap();
    let path = sock.path().join("extractor.sock");
    let listener = bind_socket(&path).unwrap();
    let incoming = futures::stream::unfold(listener, |listener| async {
        let next = listener.accept().await.map(|(stream, _)| stream);
        Some((next, listener))
    });
    let grpc = grpc_server(service);
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(grpc)
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });
    let client = ExtractionClient::connect_unix_at(&path).await.unwrap();
    Harness {
        client,
        server,
        work: tempfile::tempdir().unwrap(),
        _sock: sock,
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A ZIP of `parts`, entries stored, as the OOXML packages are.
fn package(parts: &[(&str, String)]) -> Vec<u8> {
    let mut zw = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, body) in parts {
        zw.start_file(*name, opts).unwrap();
        zw.write_all(body.as_bytes()).unwrap();
    }
    zw.finish().unwrap().into_inner()
}

const RELS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const OFFICE_REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

fn docx() -> Vec<u8> {
    package(&[
        (
            "[Content_Types].xml",
            r#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#.into(),
        ),
        (
            "_rels/.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="{OFFICE_REL}/officeDocument" Target="word/document.xml"/></Relationships>"#),
        ),
        (
            "word/document.xml",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{SENTENCE}</w:t></w:r></w:p></w:body></w:document>"#),
        ),
        (
            "word/_rels/document.xml.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"></Relationships>"#),
        ),
    ])
}

fn pptx() -> Vec<u8> {
    const P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
    const A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
    let text_box = format!(
        r#"<p:sp><p:nvSpPr><p:cNvPr id="2" name="TextBox 2"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="457200" y="457200"/><a:ext cx="6000000" cy="400000"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>{SENTENCE}</a:t></a:r></a:p></p:txBody></p:sp>"#
    );
    package(&[
        (
            "[Content_Types].xml",
            r#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/></Types>"#.into(),
        ),
        (
            "_rels/.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="{OFFICE_REL}/officeDocument" Target="ppt/presentation.xml"/></Relationships>"#),
        ),
        (
            "ppt/presentation.xml",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><p:presentation xmlns:p="{P}" xmlns:r="{OFFICE_REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst><p:sldSz cx="9144000" cy="6858000"/></p:presentation>"#),
        ),
        (
            "ppt/_rels/presentation.xml.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="{OFFICE_REL}/slide" Target="slides/slide1.xml"/></Relationships>"#),
        ),
        (
            "ppt/slides/slide1.xml",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><p:sld xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{OFFICE_REL}"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>{text_box}</p:spTree></p:cSld></p:sld>"#),
        ),
        (
            "ppt/slides/_rels/slide1.xml.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"></Relationships>"#),
        ),
    ])
}

fn xlsx() -> Vec<u8> {
    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    package(&[
        (
            "[Content_Types].xml",
            r#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>"#.into(),
        ),
        (
            "_rels/.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="{OFFICE_REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#),
        ),
        (
            "xl/workbook.xml",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{S}" xmlns:r="{OFFICE_REL}"><sheets><sheet name="Sheet" sheetId="1" r:id="rId1"/></sheets></workbook>"#),
        ),
        (
            "xl/_rels/workbook.xml.rels",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="{OFFICE_REL}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#),
        ),
        (
            "xl/worksheets/sheet1.xml",
            format!(r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{S}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Evidence</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>{SENTENCE}</t></is></c></row></sheetData></worksheet>"#),
        ),
    ])
}

/// A DoclingDocument JSON, as Python's fixture saved one with
/// `DoclingDocument.save_as_json`: here docling.rs writes it from Markdown.
fn docling_json() -> Vec<u8> {
    let source = docling::SourceDocument::from_bytes(
        "source.md",
        docling::InputFormat::Md,
        format!("{SENTENCE}\n").into_bytes(),
    );
    let doc = docling::DocumentConverter::new()
        .convert(source)
        .expect("Markdown converts")
        .document;
    serde_json::to_vec(&doc.export_to_json_value()).unwrap()
}

/// Every fixture of the Python test, `.markdown` included, keyed by extension.
/// `json` is not here: a `.json` is read as text (security fix F1, R23), and
/// `docling_json_reads_as_text` holds Python's fixture to that.
fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
    let text = |s: String| s.into_bytes();
    vec![
        ("docx", docx()),
        ("pptx", pptx()),
        ("xlsx", xlsx()),
        (
            "html",
            text(format!(
                "<!DOCTYPE html><html><body><p>{SENTENCE}</p></body></html>"
            )),
        ),
        ("md", text(format!("# Source\n\n{SENTENCE}\n"))),
        ("markdown", text(format!("# Source\n\n{SENTENCE}\n"))),
        ("txt", text(SENTENCE.to_string())),
        ("csv", text(format!("Evidence\n{SENTENCE}\n"))),
        ("adoc", text(format!("= Source\n\n{SENTENCE}\n"))),
        (
            "vtt",
            text(format!(
                "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n{SENTENCE}\n"
            )),
        ),
    ]
}

/// One second of 8 kHz mono 16-bit silence: a valid WAV file.
fn wav() -> Vec<u8> {
    let data_len: u32 = 16_000;
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&8_000u32.to_le_bytes()); // sample rate
    b.extend_from_slice(&16_000u32.to_le_bytes()); // byte rate
    b.extend_from_slice(&2u16.to_le_bytes()); // block align
    b.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    b.resize(b.len() + data_len as usize, 0);
    b
}

/// A page of 40 visible lines of the sentence, so a short PDF is long enough
/// that cutting it at 2 KiB loses most of it, and so its text is body text
/// that the layout model keeps.
fn text_page() -> PageSpec {
    let mut ops = String::from("BT /F1 12 Tf 14 TL 72 720 Td\n");
    for _ in 0..40 {
        ops.push_str(&format!("({SENTENCE}) Tj T*\n"));
    }
    ops.push_str("ET\n");
    PageSpec::letter().with_raw_content(ops.as_bytes())
}

fn status(err: ExtractionError) -> tonic::Status {
    match err {
        ExtractionError::Status(s) => *s,
        other => panic!("expected a gRPC status, got {other}"),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn office_and_text_formats_convert() {
    let Some(models) = models() else { return };
    convert_every_fixture(&harness(&models).await).await;
}

/// Runs without `HADES_TEST_DOCLING_MODELS`, so CI runs it. See
/// `model_free_harness`.
#[tokio::test]
async fn office_and_text_formats_convert_without_models() {
    convert_every_fixture(&model_free_harness().await).await;
}

/// Each fixture converts through gRPC to `full_text` holding the sentence,
/// marked as docling.rs output, and the caller's file is left as it was.
async fn convert_every_fixture(h: &Harness) {
    let mut failures = Vec::new();
    for (ext, bytes) in fixtures() {
        let path = h.work.path().join(format!("source.{ext}"));
        std::fs::write(&path, &bytes).unwrap();
        let outcome = match h.client.extract_file(&path, ExtractOptions::all()).await {
            Ok(r) if r.full_text.trim().is_empty() => Err("empty full_text".to_string()),
            Ok(r) if !r.full_text.contains(SENTENCE) => {
                Err(format!("full_text lacks the sentence: {:?}", r.full_text))
            }
            Ok(r) if r.metadata.get("extractor").map(String::as_str) != Some("docling-rs") => Err(
                format!("extractor metadata {:?}", r.metadata.get("extractor")),
            ),
            Ok(r) => Ok(r.full_text.len()),
            Err(e) => Err(format!("{e}")),
        };
        // The service reads the caller's file and never changes it.
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "{ext} was modified");
        match &outcome {
            Ok(len) => eprintln!("format {ext:>8}: ok ({len} bytes of full_text)"),
            Err(why) => eprintln!("format {ext:>8}: FAILED: {why}"),
        }
        if let Err(why) = outcome {
            failures.push(format!("{ext}: {why}"));
        }
    }
    assert!(failures.is_empty(), "formats failed: {failures:#?}");
}

#[tokio::test]
async fn audio_fails_closed() {
    let h = model_free_harness().await;
    let path = h.work.path().join("source.wav");
    std::fs::write(&path, wav()).unwrap();

    let err = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .expect_err("audio is not compiled in and must not succeed");
    let s = status(err);
    eprintln!("format      wav: refused: {}", s.message());
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().contains("Docling extraction failed"),
        "{}",
        s.message()
    );
    // The refusal names the format, as the spec asks.
    assert!(s.message().contains("audio"), "{}", s.message());
}

/// Python converted a DoclingDocument JSON into structure; this service reads
/// a `.json` as text (R23), because docling.rs's docling-JSON backend reads any
/// file a picture's `uri` names (security fix F1). The response is the raw JSON.
#[tokio::test]
async fn docling_json_reads_as_text() {
    let h = model_free_harness().await;
    let path = h.work.path().join("source.json");
    let bytes = docling_json();
    std::fs::write(&path, &bytes).unwrap();
    let r = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .expect("a .json reads as text");
    eprintln!("format     json: text ({} bytes)", r.full_text.len());
    assert_eq!(r.full_text.as_bytes(), bytes.as_slice());
    assert!(r.full_text.contains(SENTENCE));
    assert!(!r.metadata.contains_key("docling_rs_version"));
}

/// The start of an MP4: an `ftyp` box naming the ISO base media brands, then
/// an empty `mdat`. Enough for any reader to call it video.
fn mp4() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&24u32.to_be_bytes());
    b.extend_from_slice(b"ftypisom");
    b.extend_from_slice(&0x200u32.to_be_bytes());
    b.extend_from_slice(b"isommp41");
    b.extend_from_slice(&8u32.to_be_bytes());
    b.extend_from_slice(b"mdat");
    b
}

#[tokio::test]
async fn video_fails_closed() {
    let h = model_free_harness().await;
    let path = h.work.path().join("source.mp4");
    std::fs::write(&path, mp4()).unwrap();

    let err = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .expect_err("video is not compiled in and must not succeed");
    let s = status(err);
    eprintln!("format      mp4: refused: {}", s.message());
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().contains("Docling extraction failed"),
        "{}",
        s.message()
    );
    // The refusal names the format, as the spec asks.
    assert!(s.message().contains("video"), "{}", s.message());
}

#[tokio::test]
async fn truncated_pdf_fails_closed() {
    let Some(models) = models() else { return };
    let h = harness(&models).await;
    let pdf = build_pdf(&[text_page(), text_page(), text_page()]);
    assert!(
        pdf.len() > 4096,
        "the fixture must be cut well short: {}",
        pdf.len()
    );

    // Control: whole, the same PDF converts, so the refusal below is the
    // truncation's doing and not a fixture docling.rs cannot read at all.
    let whole = h.work.path().join("whole.pdf");
    std::fs::write(&whole, &pdf).unwrap();
    let r = h
        .client
        .extract_file(&whole, ExtractOptions::all())
        .await
        .expect("the untruncated fixture converts");
    assert_eq!(r.metadata.get("num_pages").map(String::as_str), Some("3"));
    assert!(r.full_text.contains(SENTENCE), "{}", r.full_text);

    let path = h.work.path().join("source.pdf");
    std::fs::write(&path, &pdf[..2048]).unwrap();

    let err = h
        .client
        .extract_file(&path, ExtractOptions::all())
        .await
        .expect_err("a truncated PDF must not be returned as a success");
    let s = status(err);
    eprintln!("format      pdf (truncated): refused: {}", s.message());
    assert_eq!(s.code(), Code::Internal);
    assert!(
        s.message().contains("Docling extraction failed"),
        "{}",
        s.message()
    );
}

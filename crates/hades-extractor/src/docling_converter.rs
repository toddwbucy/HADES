//! The production `Converter`: docling.rs 2.100.1, linked in.
//!
//! Each converter owns one `WarmPipeline`, the loaded layout, TableFormer,
//! OCR and enrichment models. A warm pipeline serializes the conversions that
//! share it, which is why the service builds one converter per worker rather
//! than sharing one pipeline between them.
//!
//! docling.rs finds its models through `DOCLING_RS_MODELS_DIR`, which it reads
//! itself, after first trying `.models/` in the current directory. It has no
//! programmatic setter, so `main` sets the variable and moves to `/` before
//! any thread starts (R3); this module never touches the environment.

use std::sync::{Mutex, MutexGuard};

use docling::{
    ConversionStatus, DocumentConverter, InputFormat, MarkdownExportOptions, SourceDocument,
    WarmPipeline,
};

use crate::config::Config;
use crate::converter::{ConvertError, ConvertRequest, Converted, Converter, PageImage};
use crate::mapping::page_count;

/// The docling.rs release this binary links, reported as
/// `metadata["docling_rs_version"]`. Cargo pins it with `=2.100.1`.
pub const DOCLING_RS_VERSION: &str = "2.100.1";

/// The refusal for docling-JSON input. Fixed, so neither the caller's path
/// nor anything the file holds reaches the client or the journal.
pub const DOCLING_JSON_REFUSED: &str = "Unsupported format: docling JSON input is not accepted";

/// `ACCEPTED_FORMATS` lists every `InputFormat` but docling JSON, and an
/// exhaustive match over the same list plus `JsonDocling` fails to compile
/// if a docling.rs upgrade adds a format, so a new one is a decision rather
/// than a silent admission. A name listed twice, or `JsonDocling` listed,
/// is an unreachable pattern, which clippy's `-D warnings` refuses.
macro_rules! accepted_formats {
    ($($format:ident),+ $(,)?) => {
        /// The formats docling.rs may convert: all of them but docling JSON.
        ///
        /// docling.rs's docling-JSON backend inlines every picture whose
        /// `image.uri` is a path or a `file://` URL by reading that file,
        /// absolute or relative to the JSON's directory, and it does so even
        /// with `fetch_images(false)` (docling 2.100.1,
        /// `backend/docling_json.rs`, `inline_referenced_images`). Picture
        /// OCR then puts the file's text into `full_text`, so a caller's JSON
        /// could read any file the service user can, past the MCP ingest
        /// roots; a `uri` naming `/dev/zero` or a FIFO is read without bound.
        /// Handing docling.rs this list makes its own format gate refuse such
        /// input on every path inside a conversion, its retry under the
        /// sniffed format included, not only the first dispatch.
        pub const ACCEPTED_FORMATS: &[InputFormat] = &[$(InputFormat::$format),+];

        const _: fn(InputFormat) = |format| match format {
            $(InputFormat::$format)|+ => {}
            InputFormat::JsonDocling => {}
        };
    };
}

accepted_formats! {
    Docx, Pptx, Html, Image, Pdf, Asciidoc, Md, Csv, Xlsx, Doc, Xls, Ppt, Odt, Ods, Odp,
    XmlUspto, XmlJats, XmlXbrl, XmlRis, XmlDoclang, DocTags, Dclx, MetsGbs, Audio, Video,
    Vtt, Ebcdic, Afp, Latex, Email, Epub, Mhtml, Rtf, Visio, Svg, Pages, Numbers, Keynote,
    Abiword, WordPerfect, Works, Dbf, Dif, Sylk, QuattroPro, Lotus, StarOffice5, T602, Prn,
    PalmDoc, Hwp, Cgm, MacWp, Lwp, Djvu, Text, Jsonl, Xml, Ipynb, Feed, Boxnote, Calendar,
    MediaWiki, Plugin,
}

/// The service's conversion settings, fixed at startup.
#[derive(Debug, Clone, Copy)]
struct Settings {
    ocr: bool,
    picture_ocr: bool,
    formula_enrichment: bool,
}

/// One pipeline and the two converters lent it. Force-full-page OCR is a
/// per-conversion setting, not one of the switches a built pipeline cannot
/// change, so both converters run on the same loaded models.
struct Loaded {
    auto: DocumentConverter,
    full_page: DocumentConverter,
}

impl Loaded {
    fn new(settings: Settings) -> Self {
        // Both converters hold a clone of this handle; dropping `Loaded` drops
        // the last of them, and with it the models.
        let warm = WarmPipeline::new();
        let build = |full_page: bool| {
            DocumentConverter::with_allowed_formats(ACCEPTED_FORMATS.iter().copied())
                .warm_pipeline(&warm)
                .ocr_engine("ppocr")
                .ocr_lang("en")
                .no_ocr(!settings.ocr)
                .do_picture_ocr(settings.picture_ocr)
                .do_formula_enrichment(settings.formula_enrichment)
                .do_picture_classification(true)
                .force_full_page_ocr(full_page)
                // The service reads only the file it was given: no image a
                // document references is resolved, local or remote.
                .fetch_images(false)
        };
        Self {
            auto: build(false),
            full_page: build(true),
        }
    }
}

/// docling.rs behind the `Converter` trait.
pub struct DoclingConverter {
    settings: Settings,
    /// `None` until the first conversion and after an unload. The models
    /// themselves load lazily, on the first PDF or image the pipeline sees.
    loaded: Mutex<Option<Loaded>>,
}

impl DoclingConverter {
    pub fn new(config: &Config) -> Self {
        Self {
            settings: Settings {
                ocr: config.ocr,
                picture_ocr: config.picture_ocr,
                formula_enrichment: config.formula_enrichment,
            },
            loaded: Mutex::new(None),
        }
    }

    /// Whether a pipeline is held. For tests of `unload`.
    pub fn is_loaded(&self) -> bool {
        self.lock().is_some()
    }

    fn lock(&self) -> MutexGuard<'_, Option<Loaded>> {
        self.loaded.lock().unwrap_or_else(|poisoned| {
            // A conversion panicked while holding the pipeline. docling.rs
            // discards a poisoned warm pipeline itself; drop ours too, so the
            // next conversion starts from a clean one.
            let mut loaded = poisoned.into_inner();
            *loaded = None;
            self.loaded.clear_poison();
            loaded
        })
    }
}

impl Converter for DoclingConverter {
    fn convert(&self, req: &ConvertRequest) -> Result<Converted, ConvertError> {
        // With ONNX Runtime's arena off (`main`), a conversion's tensors and
        // page bitmaps are plain mallocs, and glibc keeps what they free in
        // its per-thread arenas. Trimming when the conversion's scope ends,
        // on every exit path, hands those pages back: on VM 180 a warm
        // worker rested at 2.8 GiB after two passes over the s8 corpus
        // without it and 2.1 GiB with it, the same as after one pass.
        // Declared first, so it drops last, after the buffers below are gone.
        let _trim = docling::memory::TrimOnDrop;

        // docling.rs picks the format from the extension, and its table maps
        // `.markdown` to Markdown (docling#4306), so the caller's file is read
        // as it is: no `.md` copy is needed (R15(a)).
        let source =
            SourceDocument::from_file(&req.path).map_err(|e| ConvertError(e.to_string()))?;
        // The format `from_file` resolved is the one the converter dispatches
        // on: the extension, else the sniffed bytes, so docling JSON with an
        // odd name or none is caught too. Refused here, before conversion,
        // with a message of our own; `ACCEPTED_FORMATS` is the same refusal
        // inside docling.rs. Notebooks (`.ipynb`) and Box Notes keep
        // converting: their backends read only the file's own bytes. The
        // service reads a `.json` as text and never sends one here (R23);
        // one that arrives anyway is `JsonDocling` whatever it holds, and is
        // refused.
        if source.format == InputFormat::JsonDocling {
            return Err(ConvertError(DOCLING_JSON_REFUSED.to_string()));
        }

        let result = {
            let mut guard = self.lock();
            let loaded = guard.get_or_insert_with(|| Loaded::new(self.settings));
            let converter = if req.full_page_ocr {
                &loaded.full_page
            } else {
                &loaded.auto
            };
            converter
                .convert(source)
                .map_err(|e| ConvertError(e.to_string()))?
        };

        // Fail closed: a partial document (a spent budget, a page docling
        // skipped) is not returned as a success.
        if result.status != ConversionStatus::Success {
            let errors: Vec<String> = result.errors.iter().map(|e| e.describe()).collect();
            return Err(ConvertError(format!(
                "conversion status {}: {}",
                result.status.as_str(),
                if errors.is_empty() {
                    "no errors recorded".to_string()
                } else {
                    errors.join("; ")
                }
            )));
        }

        let (markdown, _artifacts) =
            result
                .document
                .export_to_markdown_with_options(&MarkdownExportOptions {
                    // Text inside figures stays searchable (`--traverse-pictures`).
                    traverse_pictures: true,
                    ..MarkdownExportOptions::default()
                });
        let document = result.document.export_to_json_value();
        let num_pages = page_count(&document);
        Ok(Converted {
            markdown,
            document,
            num_pages,
        })
    }

    fn render_page(
        &self,
        pdf: &[u8],
        page_no: usize,
        scale: f32,
    ) -> Result<PageImage, ConvertError> {
        let _trim = docling::memory::TrimOnDrop;
        // pdfium is not thread-safe, and a conversion on this worker drives
        // it through the same lock, so a render takes that lock too. It does
        // not load the models, which a render never reads.
        let _guard = self.lock();
        let mut pages = docling::render_pdf_pages(pdf, None, Some((page_no, page_no)), scale)
            .map_err(|e| ConvertError(e.to_string()))?;
        let page = pages
            .pop()
            .ok_or_else(|| ConvertError("the renderer returned no page".into()))?;
        Ok(PageImage {
            png: page.png,
            width: page.width,
            height: page.height,
        })
    }

    fn unload(&self) {
        // Idempotent: unloading a converter that never loaded, or one an idle
        // unload already emptied, leaves `None` in place.
        let dropped = self.lock().take();
        drop(dropped);
        // The models' weights and sessions are freed now; hand the pages
        // back to the OS rather than leave them in glibc's arenas: on VM
        // 180 an unloaded worker rested at 1.3 GiB without the trim and 0.1
        // GiB with it.
        docling::memory::release_free_memory();
    }

    fn version(&self) -> &'static str {
        DOCLING_RS_VERSION
    }
}

// `Converter` requires `Send + Sync`; fail here, next to the type, rather
// than at the service's generic bound if a docling.rs upgrade changes that.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DoclingConverter>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A config that never reaches the models: these tests convert text,
    /// which docling.rs reads without the ML pipeline.
    fn config() -> Config {
        Config {
            socket: PathBuf::from("/nonexistent/extractor.sock"),
            ocr: true,
            picture_ocr: true,
            formula_enrichment: true,
            idle_timeout: None,
            workers: 1,
            max_pages: Some(crate::config::DEFAULT_MAX_PAGES),
            models_dir: PathBuf::from("/nonexistent/models"),
        }
    }

    #[test]
    fn unload_is_idempotent_on_a_converter_that_never_loaded() {
        let c = DoclingConverter::new(&config());
        assert!(!c.is_loaded());
        c.unload();
        c.unload();
        assert!(!c.is_loaded());
    }

    #[test]
    fn unload_drops_the_pipeline_and_convert_reloads_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("note.md");
        std::fs::write(&path, "# Note\n\nHADES format parity sentence\n").unwrap();
        let c = DoclingConverter::new(&config());
        let req = ConvertRequest {
            path,
            full_page_ocr: false,
        };
        c.convert(&req).unwrap();
        assert!(c.is_loaded());
        c.unload();
        assert!(!c.is_loaded());
        c.unload();
        let again = c.convert(&req).unwrap();
        assert!(again.markdown.contains("HADES format parity sentence"));
        assert!(c.is_loaded());
    }

    #[test]
    fn markdown_extension_converts_as_markdown_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.markdown");
        let body = "# Heading\n\nHADES format parity sentence\n";
        std::fs::write(&path, body).unwrap();
        let c = DoclingConverter::new(&config());
        let out = c
            .convert(&ConvertRequest {
                path: path.clone(),
                full_page_ocr: false,
            })
            .unwrap();
        assert!(out.markdown.contains("HADES format parity sentence"));
        // Parsed by the Markdown backend: the `#` line became a title item.
        assert!(out.markdown.contains("# Heading"), "{}", out.markdown);
        assert_eq!(
            out.document["texts"][0]["label"], "title",
            "{}",
            out.document
        );
        // The caller's file is untouched and still has its name.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), body);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn missing_file_is_an_error() {
        let c = DoclingConverter::new(&config());
        assert!(
            c.convert(&ConvertRequest {
                path: PathBuf::from("/nonexistent/hades/x.md"),
                full_page_ocr: false,
            })
            .is_err()
        );
    }

    /// A DoclingDocument JSON whose one picture references `uri`.
    fn docling_json_referencing(uri: &str) -> Vec<u8> {
        let source = SourceDocument::from_bytes(
            "source.md",
            InputFormat::Md,
            b"# Title\n\n![figure](figure.png)\n".to_vec(),
        );
        let mut json = DocumentConverter::new()
            .convert(source)
            .unwrap()
            .document
            .export_to_json_value();
        json["pictures"][0]["image"] = serde_json::json!({
            "mimetype": "image/png",
            "dpi": 72,
            "size": {"width": 1.0, "height": 1.0},
            "uri": uri,
        });
        serde_json::to_vec(&json).unwrap()
    }

    /// F1: a picture `uri` naming a FIFO would block docling.rs's read
    /// forever (and `/dev/zero` would read without bound). The refusal comes
    /// before anything opens it. On a regression the conversion blocks; the
    /// test then opens the FIFO's write end to free it, and fails.
    #[test]
    fn docling_json_never_opens_a_referenced_fifo() {
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("pipe");
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path that outlives the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        let path = dir.path().join("doc.json");
        std::fs::write(&path, docling_json_referencing(fifo.to_str().unwrap())).unwrap();

        let (tx, rx) = mpsc::channel();
        let converting = std::thread::spawn(move || {
            let c = DoclingConverter::new(&config());
            let out = c.convert(&ConvertRequest {
                path,
                full_page_ocr: false,
            });
            let _ = tx.send(out.map(|o| o.markdown).map_err(|e| e.0));
        });
        let outcome = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(outcome) => outcome,
            Err(_) => {
                // A reader is blocked in open(2); a non-blocking writer frees it.
                let _ = std::fs::OpenOptions::new()
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&fifo);
                converting.join().unwrap();
                panic!("the conversion opened the FIFO a picture referenced");
            }
        };
        converting.join().unwrap();
        assert_eq!(outcome.unwrap_err(), DOCLING_JSON_REFUSED);
    }

    /// The notebook and Box Note backends read only their own bytes, so they
    /// stay; a `.json` is docling.rs's docling-JSON format whatever it holds,
    /// so a notebook saved as `.json` is refused here with the rest. (The
    /// service routes `.json` to the text read and never sends one; R23.)
    #[test]
    fn notebooks_and_box_notes_convert_but_any_json_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let secret = dir.path().join("secret.txt");
        std::fs::write(&secret, "HADES secret marker").unwrap();
        let notebook = serde_json::json!({
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [{
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Notebook\n",
                    "HADES notebook sentence\n",
                    format!("![x]({})\n", secret.display()),
                ],
            }],
        })
        .to_string();
        let box_note = serde_json::json!({"doc": {"type": "doc", "content": [{
            "type": "paragraph",
            "content": [{"type": "text", "text": "HADES box note sentence"}],
        }]}})
        .to_string();

        let c = DoclingConverter::new(&config());
        let convert = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, body).unwrap();
            c.convert(&ConvertRequest {
                path,
                full_page_ocr: false,
            })
        };
        for (name, body, sentence) in [
            ("nb.ipynb", &notebook, "HADES notebook sentence"),
            // Extensionless: docling.rs sniffs a notebook by its keys.
            ("nb", &notebook, "HADES notebook sentence"),
            ("note.boxnote", &box_note, "HADES box note sentence"),
        ] {
            let out = convert(name, body).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(out.markdown.contains(sentence), "{name}: {}", out.markdown);
            assert!(!out.markdown.contains("HADES secret marker"), "{name}");
        }
        for (name, body) in [("nb.json", &notebook), ("note.json", &box_note)] {
            assert_eq!(convert(name, body).unwrap_err().0, DOCLING_JSON_REFUSED);
        }
    }

    /// docling.rs's own format gate admits everything but docling JSON, so
    /// no route inside a conversion, its sniffing retry included, reaches
    /// the docling-JSON backend.
    #[test]
    fn accepted_formats_are_every_format_but_docling_json() {
        assert!(!ACCEPTED_FORMATS.contains(&InputFormat::JsonDocling));
        for f in [
            InputFormat::Pdf,
            InputFormat::Md,
            InputFormat::Text,
            InputFormat::Latex,
            InputFormat::MetsGbs,
            InputFormat::Ipynb,
            InputFormat::Boxnote,
            InputFormat::Docx,
            InputFormat::Image,
        ] {
            assert!(ACCEPTED_FORMATS.contains(&f), "{f:?}");
        }
    }

    #[test]
    fn version_is_the_pinned_release() {
        assert_eq!(DoclingConverter::new(&config()).version(), "2.100.1");
    }
}

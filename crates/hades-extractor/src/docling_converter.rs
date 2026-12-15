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
    ConversionStatus, DocumentConverter, MarkdownExportOptions, SourceDocument, WarmPipeline,
};

use crate::config::Config;
use crate::converter::{ConvertError, ConvertRequest, Converted, Converter};
use crate::mapping::page_count;

/// The docling.rs release this binary links, reported as
/// `metadata["docling_rs_version"]`. Cargo pins it with `=2.100.1`.
pub const DOCLING_RS_VERSION: &str = "2.100.1";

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
            DocumentConverter::new()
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

    #[test]
    fn version_is_the_pinned_release() {
        assert_eq!(DoclingConverter::new(&config()).version(), "2.100.1");
    }
}

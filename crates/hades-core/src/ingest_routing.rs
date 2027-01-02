//! One routing table: what a file extension means for ingestion.
//!
//! The tree used to have two ingest commands, one for code and one for
//! documents, and the operator had to know which was which. That is how a
//! mixed tree lost half of itself: `codebase ingest` reported markdown as "no
//! handler for extension" and `hades ingest` sent a `.py` file to docling. The
//! extension is the only thing that decides, and it decides in one place.
//!
//! [`Route`] is deliberately exhaustive over the decision rather than over the
//! languages: a caller that adds an extension has to say which pipeline claims
//! it, and a file that matches nothing is reported rather than dropped.

pub mod discovery;

use std::path::Path;

use crate::code::Language;

/// Which pipeline claims a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// Source code with a dedicated or structural analyzer: symbols, edges,
    /// AST-aligned chunks, late-chunked embeddings.
    Code(Language),
    /// A document: extraction (docling, LaTeX, or a plain read), then chunking
    /// and embedding into the document profile.
    Document,
    /// Nothing claims it. The caller reports these rather than ignoring them,
    /// because "silently skipped" is the failure this module exists to end.
    Unrouted,
}

/// Extensions the extraction service can turn into text.
///
/// Pinned against `hades-extractor`'s advertised `supported_extensions` by its
/// contract test. The Python test that pinned it to Python Docling's registry
/// went with that service (s9). Docling owns these document formats, including
/// Markdown and Office files.
/// Native RST and arXiv archive handling remain available. Optional upstream
/// dependencies may be required for legacy Office, audio and specialized XML.
/// Missing dependencies fail extraction explicitly, never trigger a text fallback.
const DOCUMENT_EXTENSIONS: &[&str] = &[
    "aac", "adoc", "asc", "asciidoc", "avi", "bmp", "boxnote", "csv", "dclg", "dclg.xml", "dclx",
    "doc", "docm", "docx", "dot", "dotm", "dotx", "ebc", "ebcdic", "eml", "epub", "flac", "gz",
    "htm", "html", "jpeg", "jpg", "json", "latex", "m4a", "markdown", "md", "mkv", "mov", "mp3",
    "mp4", "msg", "nxml", "odp", "ods", "odt", "ogg", "otp", "ots", "ott", "pages", "pdf", "png",
    "pot", "potm", "potx", "pps", "ppsm", "ppsx", "ppt", "pptm", "pptx", "qmd", "rmd", "rst",
    "tar.gz", "tex", "text", "tgz", "tif", "tiff", "txt", "vtt", "wav", "webm", "webp", "xbrl",
    "xhtml", "xls", "xlsm", "xlsx", "xlt", "xml",
];

/// Extensions of whole image files, stored as a document with one figure (s15/g6).
///
/// A subset of [`DOCUMENT_EXTENSIONS`]: routing still sends these down the
/// document pipeline, which then stores the picture itself beside whatever text
/// OCR found. Without this, a photo with no text failed as "extraction returned
/// no content" and could be neither stored nor found.
const IMAGE_EXTENSIONS: &[&str] = &["bmp", "jpeg", "jpg", "png", "tif", "tiff", "webp"];

/// Whether `path` is a whole image file, by extension, in any case.
pub fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// Route one path by its extension.
///
/// Code wins over documents where both could claim an extension, because a
/// dedicated analyzer produces symbols and edges that extraction cannot.
pub fn route_for(path: &Path) -> Route {
    if let Some(lang) = Language::from_path(&path.to_string_lossy()) {
        return Route::Code(lang);
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return Route::Unrouted;
    };
    if DOCUMENT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()) {
        return Route::Document;
    }
    Route::Unrouted
}

/// Every extension the document pipeline claims, without the leading dot.
///
/// Read-only so `hades-extractor`'s contract test can pin this list against
/// the extractor's advertised `supported_extensions`. The Python test it
/// replaced parsed this file's source text.
pub fn document_extensions() -> &'static [&'static str] {
    DOCUMENT_EXTENSIONS
}

/// Whether this extension is claimed by the document pipeline.
#[cfg(test)]
pub fn is_document_extension(ext: &str) -> bool {
    DOCUMENT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn code_extensions_route_to_their_analyzer() {
        for (file, lang) in [
            ("src/main.rs", Language::Rust),
            ("app.py", Language::Python),
            ("kernel.cu", Language::Cpp),
            ("header.hpp", Language::Cpp),
            ("server.go", Language::Go),
        ] {
            assert_eq!(route_for(&PathBuf::from(file)), Route::Code(lang), "{file}");
        }
    }

    #[test]
    fn document_extensions_route_to_extraction() {
        for file in [
            "README.md",
            "spec.markdown",
            "notes.txt",
            "guide.rst",
            "paper.pdf",
            "paper.tex",
            "arxiv.gz",
        ] {
            assert_eq!(route_for(&PathBuf::from(file)), Route::Document, "{file}");
        }
    }

    #[test]
    fn docling_formats_route_to_documents() {
        for ext in DOCUMENT_EXTENSIONS {
            let file = format!("fixture.{ext}");
            assert_eq!(route_for(Path::new(&file)), Route::Document, "{file}");
        }
    }

    /// The case that cost a corpus: a markdown file in a code tree.
    #[test]
    fn markdown_in_a_code_tree_is_not_unrouted() {
        assert_eq!(
            route_for(&PathBuf::from("crates/weaver-spu/README.md")),
            Route::Document
        );
    }

    #[test]
    fn unknown_and_extensionless_are_reported_not_guessed() {
        assert_eq!(
            route_for(&PathBuf::from("vendor/sigma.min.js")),
            Route::Unrouted
        );
        assert_eq!(route_for(&PathBuf::from("Makefile")), Route::Unrouted);
        assert_eq!(
            route_for(&PathBuf::from("image.unsupported")),
            Route::Unrouted
        );
    }

    #[test]
    fn image_extensions_are_recognised_in_any_case() {
        for file in [
            "a.PNG", "b.webp", "c.tif", "d.JpEg", "e.bmp", "f.tiff", "g.jpg",
        ] {
            assert!(is_image_file(Path::new(file)), "{file}");
        }
        for file in ["d.pdf", "notes.txt", "png", "photo.gif"] {
            assert!(!is_image_file(Path::new(file)), "{file}");
        }
    }

    /// An image file reaches the image branch only through the document route,
    /// so every image extension must also be a document extension.
    #[test]
    fn every_image_extension_routes_to_documents() {
        for ext in IMAGE_EXTENSIONS {
            assert!(is_document_extension(ext), "{ext}");
        }
    }

    /// `.ts` has no analyzer and no registered grammar today, so it must not
    /// quietly become a document: it would be embedded as prose with no symbols
    /// and nothing would say so.
    #[test]
    fn typescript_is_unrouted_rather_than_treated_as_prose() {
        assert_eq!(route_for(&PathBuf::from("app.ts")), Route::Unrouted);
    }
}

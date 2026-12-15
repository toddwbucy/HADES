//! Which path a file takes through the service, by extension.
//!
//! The extension decides, as in the Python service and in hades-core's
//! `ingest_routing`. A request's `source_type` only labels the response; it
//! never chooses a pipeline, so a client cannot steer a binary file onto the
//! plain-text read by calling it TEXT.

use std::path::Path;

use hades_proto::extraction::SourceType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// docling.rs, OCR mode `auto`.
    Docling,
    /// docling.rs after scanned-PDF detection picks the OCR mode.
    DoclingPdf,
    /// Read as UTF-8 with replacement and returned as is, as Python's
    /// `_extract_text` did. `.json` too (R23).
    Passthrough,
    /// `gz`, `tgz`, `tar.gz`: unpacked under bounds, main `.tex` converted.
    LatexArchive,
    /// A METS-GBS archive, which docling.rs reads itself. Only `probe` turns
    /// a `LatexArchive` into this; `route` never returns it.
    MetsArchive,
}

/// `rst`, the code extensions Python's Capabilities listed, and `json`.
///
/// `json` is read as text so docling.rs never parses it (security fix F1,
/// R23). docling.rs reads any `.json` with its docling-JSON backend, which
/// inlines every file a picture's `image.uri` names, absolute or relative,
/// despite `fetch_images(false)`: a caller's JSON could read any file the
/// service user can, and a `uri` naming a FIFO or `/dev/zero` is read without
/// bound. Read as text, a DoclingDocument, a notebook or a Box Note saved as
/// `.json` ingests as its raw JSON rather than as structure, and HADES's
/// routing and the Capabilities lists keep `.json`. JSON that still reaches
/// docling.rs (no extension, or one it does not know) is refused by the
/// converter.
const PASSTHROUGH: &[&str] = &[
    "rst", "py", "rs", "cu", "cpp", "c", "js", "ts", "go", "java", "json",
];

/// The lowercase file name, which archive detection needs whole: `.tar.gz`
/// is a compound suffix that `Path::extension` would cut to `gz`.
fn lower_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

fn lower_ext(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// Route by lowercase extension. Anything unrecognised goes to docling.rs,
/// which fails closed on what it cannot read.
pub fn route(path: &Path) -> Route {
    // Matches Python's `str(path).lower().endswith((".tar.gz", ".tgz", ".gz"))`.
    let name = lower_name(path);
    if name.ends_with(".gz") || name.ends_with(".tgz") {
        return Route::LatexArchive;
    }
    let ext = lower_ext(path);
    if ext == "pdf" {
        Route::DoclingPdf
    } else if PASSTHROUGH.contains(&ext.as_str()) {
        Route::Passthrough
    } else {
        Route::Docling
    }
}

/// `metadata["format"]`: the final extension, lowercase, as Python's
/// `path.suffix.lower().lstrip(".")` gave it (so `.tar.gz` reports `gz`).
pub fn file_format(path: &Path) -> String {
    lower_ext(path)
}

/// The `source_type` a response reports when the request left it UNKNOWN.
/// Ported from Python's `_EXT_TO_SOURCE` and `_detect_source_type`.
pub fn source_type_for(path: &Path) -> SourceType {
    let name = lower_name(path);
    if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        return SourceType::Latex;
    }
    match lower_ext(path).as_str() {
        "pdf" => SourceType::Pdf,
        "tex" | "gz" => SourceType::Latex,
        "py" | "rs" | "cu" | "cpp" | "c" | "js" | "ts" | "go" | "java" => SourceType::Code,
        "md" | "markdown" => SourceType::Markdown,
        "txt" | "text" | "rst" => SourceType::Text,
        _ => SourceType::Unknown,
    }
}

/// The suffix an upload's temp file keeps: `.tar.gz` whole, else the final
/// extension, else nothing. Only the suffix is taken from the client's name;
/// the name itself never becomes a path.
pub fn upload_suffix(file_path: &str) -> String {
    let path = Path::new(file_path);
    // R12(a): archive detection reads the file name, and a `.tar.gz` that is
    // not a tar fails closed only while the name still says `.tar.gz`.
    if lower_name(path).ends_with(".tar.gz") {
        return ".tar.gz".to_string();
    }
    match path.extension() {
        Some(ext) => format!(".{}", ext.to_string_lossy()),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_suffix_keeps_only_the_suffix() {
        assert_eq!(upload_suffix("../../etc/evil.pdf"), ".pdf");
        assert_eq!(upload_suffix("/abs/dir/Paper.PDF"), ".PDF");
        assert_eq!(upload_suffix("../../x/src.tar.gz"), ".tar.gz");
        assert_eq!(upload_suffix("SRC.TAR.GZ"), ".tar.gz");
        assert_eq!(upload_suffix("src.tgz"), ".tgz");
        assert_eq!(upload_suffix("a.b.c.md"), ".md");
        assert_eq!(upload_suffix("../../etc/evil"), "");
        assert_eq!(upload_suffix(".."), "");
        assert_eq!(upload_suffix(""), "");
        assert_eq!(upload_suffix("dir.pdf/"), ".pdf");
    }

    #[test]
    fn source_type_follows_python_table() {
        for (name, t) in [
            ("a.pdf", SourceType::Pdf),
            ("a.tex", SourceType::Latex),
            ("a.gz", SourceType::Latex),
            ("a.tar.gz", SourceType::Latex),
            ("a.tgz", SourceType::Latex),
            ("a.java", SourceType::Code),
            ("a.MD", SourceType::Markdown),
            ("a.markdown", SourceType::Markdown),
            ("a.text", SourceType::Text),
            ("a.rst", SourceType::Text),
            ("a.docx", SourceType::Unknown),
            ("noext", SourceType::Unknown),
        ] {
            assert_eq!(source_type_for(Path::new(name)), t, "{name}");
        }
    }
}

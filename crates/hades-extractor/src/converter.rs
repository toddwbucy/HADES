//! The conversion boundary. Production links docling.rs behind it; the
//! contract tests use a fake, so they run without the models.

use std::path::PathBuf;

/// One conversion: the file to read and whether to force full-page OCR.
#[derive(Debug, Clone)]
pub struct ConvertRequest {
    pub path: PathBuf,
    pub full_page_ocr: bool,
}

/// What a successful conversion produced.
#[derive(Debug, Clone)]
pub struct Converted {
    /// The Markdown export, picture text included; becomes `full_text`.
    pub markdown: String,
    /// The DoclingDocument JSON, which `mapping` reads.
    pub document: serde_json::Value,
    pub num_pages: usize,
}

/// One rendered PDF page.
#[derive(Debug, Clone)]
pub struct PageImage {
    pub png: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

#[derive(thiserror::Error, Debug)]
#[error("{0}")]
pub struct ConvertError(pub String);

/// A synchronous converter. Each one is used by one request at a time; the
/// service runs it on a blocking thread.
pub trait Converter: Send + Sync + 'static {
    fn convert(&self, req: &ConvertRequest) -> Result<Converted, ConvertError>;
    /// Render one page (1-based) of a PDF at `scale` pixels per point.
    fn render_page(
        &self,
        pdf: &[u8],
        page_no: usize,
        scale: f32,
    ) -> Result<PageImage, ConvertError>;
    /// Release the loaded models. The next `convert` loads them again.
    fn unload(&self);
    fn version(&self) -> &'static str;
}

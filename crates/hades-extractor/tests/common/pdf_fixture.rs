//! Builds small PDFs with lopdf for detector and contract tests.
//!
//! The PDFs carry structure only (one 1x1 image XObject, optional text), which
//! is all the scanned-PDF detector reads.

use lopdf::content::{Content, Operation};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};

/// One page of a fixture PDF.
#[derive(Clone, Debug)]
pub struct PageSpec {
    pub width: f64,
    pub height: f64,
    /// The CTM (`a b c d e f`) the image is drawn under; the image occupies
    /// the unit square transformed by it. `None` draws no image.
    pub image_ctm: Option<[f64; 6]>,
    /// Text render mode for a `(hello) Tj`. `None` shows no text.
    pub text_mode: Option<i64>,
    /// Draw the image from inside a Form XObject whose `/Matrix` is
    /// `image_ctm`, instead of directly on the page.
    pub form_wrapped: bool,
    /// Replace the page content stream with these raw bytes (uncompressed).
    pub raw_content: Option<Vec<u8>>,
    /// Replace the page content stream with a Flate stream of this many
    /// spaces, which inflates far past its compressed size.
    pub inflated_len: Option<usize>,
    /// Replace the page content stream with one that claims FlateDecode but
    /// holds bytes that are not valid zlib.
    pub corrupt_flate: bool,
    /// How many times a form-wrapped image is drawn (default 1).
    pub form_draws: usize,
}

impl PageSpec {
    /// A blank US Letter page.
    pub fn letter() -> Self {
        Self {
            width: 612.0,
            height: 792.0,
            image_ctm: None,
            text_mode: None,
            form_wrapped: false,
            raw_content: None,
            inflated_len: None,
            corrupt_flate: false,
            form_draws: 1,
        }
    }

    pub fn with_raw_content(mut self, bytes: &[u8]) -> Self {
        self.raw_content = Some(bytes.to_vec());
        self
    }

    pub fn with_corrupt_flate(mut self) -> Self {
        self.corrupt_flate = true;
        self
    }

    pub fn with_form_draws(mut self, n: usize) -> Self {
        self.form_draws = n;
        self
    }

    pub fn with_inflated_content(mut self, len: usize) -> Self {
        self.inflated_len = Some(len);
        self
    }

    pub fn with_image(mut self, ctm: [f64; 6]) -> Self {
        self.image_ctm = Some(ctm);
        self
    }

    pub fn with_text(mut self, render_mode: i64) -> Self {
        self.text_mode = Some(render_mode);
        self
    }

    pub fn form_wrapped(mut self) -> Self {
        self.form_wrapped = true;
        self
    }

    /// A page-sized raster under invisible text, as an OCR'd scan has.
    pub fn scanned() -> Self {
        Self::letter()
            .with_image([612.0, 0.0, 0.0, 792.0, 0.0, 0.0])
            .with_text(3)
    }

    /// A born-digital page: visible text, no image.
    pub fn born_digital() -> Self {
        Self::letter().with_text(0)
    }
}

fn num(v: f64) -> Object {
    Object::Real(v as f32)
}

fn text_ops(mode: i64) -> Vec<Operation> {
    vec![
        Operation::new("BT", vec![]),
        Operation::new("Tf", vec!["F1".into(), 12.into()]),
        Operation::new("Tr", vec![mode.into()]),
        Operation::new("Td", vec![10.into(), 10.into()]),
        Operation::new("Tj", vec![Object::string_literal("hello")]),
        Operation::new("ET", vec![]),
    ]
}

/// Build a PDF with the given pages and return its bytes.
pub fn build_pdf(pages: &[PageSpec]) -> Vec<u8> {
    let mut doc = build_doc(pages);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    bytes
}

/// Build a PDF whose non-stream objects (the catalog, the page tree and
/// pages included) live in FlateDecode object streams (`/Type /ObjStm`) under
/// a cross-reference stream, plus a `padding`-byte string object stored with
/// them. The padding compresses to almost nothing, so a small file inflates to
/// more than `padding` bytes while it loads.
pub fn build_pdf_with_object_stream(pages: &[PageSpec], padding: usize) -> Vec<u8> {
    let mut doc = build_doc(pages);
    doc.add_object(Object::string_literal(vec![b'a'; padding]));
    let options = lopdf::SaveOptions::builder()
        .use_object_streams(true)
        .use_xref_streams(true)
        .max_objects_per_stream(1000)
        // The builder's default level is 0, which stores the stream raw.
        .compression_level(6)
        .build();
    let mut bytes = Vec::new();
    doc.save_with_options(&mut bytes, options).unwrap();
    bytes
}

fn build_doc(pages: &[PageSpec]) -> Document {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let image_id = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Image",
            "Width" => 1, "Height" => 1,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
        },
        vec![0x80],
    ));

    let mut kids = Vec::new();
    for spec in pages {
        let mut xobjects = Dictionary::new();
        let mut ops: Vec<Operation> = Vec::new();

        if let Some(ctm) = spec.image_ctm {
            if spec.form_wrapped {
                let inner = Content {
                    operations: vec![
                        Operation::new("q", vec![]),
                        Operation::new(
                            "cm",
                            vec![1.into(), 0.into(), 0.into(), 1.into(), 0.into(), 0.into()],
                        ),
                        Operation::new("Do", vec!["Im0".into()]),
                        Operation::new("Q", vec![]),
                    ],
                };
                let form_id = doc.add_object(Stream::new(
                    dictionary! {
                        "Type" => "XObject", "Subtype" => "Form",
                        "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
                        "Matrix" => ctm.iter().map(|v| num(*v)).collect::<Vec<_>>(),
                        "Resources" => dictionary! {
                            "XObject" => dictionary! { "Im0" => image_id },
                        },
                    },
                    inner.encode().unwrap(),
                ));
                xobjects.set("Fm0", form_id);
                for _ in 0..spec.form_draws {
                    ops.push(Operation::new("Do", vec!["Fm0".into()]));
                }
            } else {
                xobjects.set("Im0", image_id);
                ops.push(Operation::new("q", vec![]));
                ops.push(Operation::new("cm", ctm.iter().map(|v| num(*v)).collect()));
                ops.push(Operation::new("Do", vec!["Im0".into()]));
                ops.push(Operation::new("Q", vec![]));
            }
        }
        if let Some(mode) = spec.text_mode {
            ops.extend(text_ops(mode));
        }

        let content_id = if spec.corrupt_flate {
            doc.add_object(Stream::new(
                dictionary! { "Filter" => "FlateDecode" },
                b"this is not zlib data".to_vec(),
            ))
        } else if let Some(len) = spec.inflated_len {
            let mut stream = Stream::new(Dictionary::new(), vec![b' '; len]);
            stream.compress().unwrap();
            doc.add_object(stream)
        } else if let Some(raw) = &spec.raw_content {
            doc.add_object(Stream::new(Dictionary::new(), raw.clone()))
        } else {
            doc.add_object(Stream::new(
                Dictionary::new(),
                Content { operations: ops }.encode().unwrap(),
            ))
        };
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), num(spec.width), num(spec.height)],
            "Contents" => content_id,
            "Resources" => dictionary! {
                "Font" => dictionary! { "F1" => font_id },
                "XObject" => xobjects,
            },
        });
        kids.push(Object::Reference(page_id));
    }

    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => pages.len() as i64,
        }),
    );
    let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog_id);
    doc
}

/// Build a PDF and write it into `dir`, returning its path.
pub fn write_pdf(dir: &std::path::Path, name: &str, pages: &[PageSpec]) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, build_pdf(pages)).unwrap();
    path
}

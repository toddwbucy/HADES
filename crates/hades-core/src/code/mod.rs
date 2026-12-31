//! Multi-language code analysis engine.
//!
//! Provides per-file analyzer dispatch, symbol extraction, code metrics, and
//! structure-aware chunking for multilingual source trees.
//!
//! Dedicated analyzers are preferred. Registered Tree-sitter grammars provide
//! an explicitly structural fallback, with raw text handled by the ingest
//! layer only after both higher tiers fail.

use std::path::PathBuf;

mod chunking;
mod cpp;
pub mod cpp_edges;
mod language;
pub mod lsp;
mod python;
pub mod python_calls;
mod rust_ast;
pub mod rust_imports;
mod symbols;
pub mod tree_sitter;
pub mod tree_sitter_edges;

pub use chunking::AstChunking;
pub use language::Language;
pub use symbols::{
    AnalysisTier, CodeMetrics, FileAnalysis, Symbol, SymbolKind, TopLevelDef, compute_content_hash,
};

/// Optional project context used by analyzers that need build-system data.
#[derive(Debug, Clone, Default)]
pub struct AnalysisOptions {
    /// Path to `compile_commands.json` or the directory containing it.
    /// C/C++/CUDA analysis uses the matching command's include paths,
    /// defines, language standard, and CUDA target flags.
    pub compilation_database: Option<PathBuf>,
    /// Use only parsers that read the text they are given (g13).
    ///
    /// libclang opens every file that an `#include` names, whatever its path is. For
    /// a project that a user sent, that is any file the backend can read, another
    /// user's among them. C, C++ and CUDA then get their structural analysis.
    pub text_only: bool,
}

/// Analyze a source file, extracting symbols, metrics, and structure.
///
/// Detects the language from the file extension, then dispatches to
/// the appropriate parser.  Returns an error if the language is not
/// supported or parsing fails.
pub fn analyze(source: &str, file_path: &str) -> Result<FileAnalysis, CodeAnalysisError> {
    let lang = Language::from_path(file_path)
        .ok_or_else(|| CodeAnalysisError::UnsupportedLanguage(file_path.to_string()))?;
    analyze_with_language(source, lang, file_path)
}

/// Analyze source code with an explicitly specified language.
///
/// `file_path` is used by analyzers that need it (the C++ path passes it to
/// libclang for CUDA detection and include resolution); the Python and Rust
/// paths ignore it.
pub fn analyze_with_language(
    source: &str,
    lang: Language,
    file_path: &str,
) -> Result<FileAnalysis, CodeAnalysisError> {
    analyze_with_options(source, lang, file_path, &AnalysisOptions::default())
}

/// Analyze source with per-project build context.
pub fn analyze_with_options(
    source: &str,
    lang: Language,
    file_path: &str,
    options: &AnalysisOptions,
) -> Result<FileAnalysis, CodeAnalysisError> {
    match analyze_with_fallback(source, lang, file_path, options) {
        AnalyzerOutcome::Success(analysis) => Ok(analysis),
        AnalyzerOutcome::Failed { analyzer, reason } => Err(CodeAnalysisError::ParseError(
            format!("{analyzer}: {reason}"),
        )),
    }
}

/// Typed result of per-file analyzer selection.
#[derive(Debug)]
pub enum AnalyzerOutcome {
    Success(FileAnalysis),
    Failed {
        analyzer: &'static str,
        reason: String,
    },
}

/// Brackets open at one place in a file that is parsed. CPython takes 200 and clang
/// 256 by default, so a file with more was made by a program or to do harm.
const MAX_NESTING: usize = 1_000;
/// The stack of a parse. syn and the walks over a tree call themselves for each level:
/// up to 13 KB in a release build and 85 KB in a debug build. Only what is used of it
/// takes memory.
const PARSE_STACK: usize = 512 * 1024 * 1024;

/// Why this text is not parsed, when its brackets are nested too deep.
///
/// Brackets in texts and comments count too: the look costs less than a lexer for each
/// language, and a file that is refused by mistake is still read as text. Nesting
/// without brackets, as in a chain of signs, is left to [`on_deep_stack`].
fn too_nested(source: &str) -> Option<CodeAnalysisError> {
    let (mut open, mut deepest) = (0_usize, 0_usize);
    for byte in source.bytes() {
        match byte {
            b'(' | b'[' | b'{' => {
                open += 1;
                deepest = deepest.max(open);
            }
            b')' | b']' | b'}' => open = open.saturating_sub(1),
            _ => {}
        }
    }
    (deepest > MAX_NESTING).then(|| {
        CodeAnalysisError::ParseError(format!(
            "brackets are nested more than {MAX_NESTING} deep, and no parser is given such a file"
        ))
    })
}

/// Run `work`, which parses source text, on a thread with room for deep nesting. A
/// stack that is used up ends the whole process, and no caller can catch it (g13).
///
/// `None` when the thread could not be started, or `work` panicked.
fn on_deep_stack<T: Send>(work: impl FnOnce() -> T + Send) -> Option<T> {
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .name("parse".into())
            .stack_size(PARSE_STACK)
            .spawn_scoped(scope, work);
        thread.ok()?.join().ok()
    })
}

/// `work` on a deep stack, for a text that is not nested too deep.
fn parsed_deep<T: Send>(source: &str, work: impl FnOnce() -> Option<T> + Send) -> Option<T> {
    if too_nested(source).is_some() {
        return None;
    }
    on_deep_stack(work).flatten()
}

/// Select the highest-fidelity available analyzer for one file.
///
/// A file that is nested too deep, or whose parser panics, is `Failed`, and the caller
/// can still take it as text.
pub fn analyze_with_fallback(
    source: &str,
    lang: Language,
    file_path: &str,
    options: &AnalysisOptions,
) -> AnalyzerOutcome {
    on_deep_stack(|| analyze_here(source, lang, file_path, options)).unwrap_or_else(|| {
        AnalyzerOutcome::Failed {
            analyzer: semantic_analyzer(lang),
            reason: "the parser ended early".into(),
        }
    })
}

fn analyze_here(
    source: &str,
    lang: Language,
    file_path: &str,
    options: &AnalysisOptions,
) -> AnalyzerOutcome {
    // libclang has a limit of its own.
    let own_limit = lang == Language::Cpp && !options.text_only;
    let semantic = match too_nested(source).filter(|_| !own_limit) {
        Some(why) => Err(why),
        None => analyze_semantic(source, lang, file_path, options),
    };
    match semantic {
        Ok(mut analysis) => {
            annotate(
                &mut analysis,
                AnalysisTier::Semantic,
                semantic_analyzer(lang),
                None,
            );
            AnalyzerOutcome::Success(analysis)
        }
        Err(semantic_failure) => {
            let fallback_reason = semantic_failure.to_string();
            let structural = match too_nested(source) {
                Some(why) => Err(why.to_string()),
                None => tree_sitter::analyze(source, lang),
            };
            match structural {
                Ok(mut analysis) => {
                    annotate(
                        &mut analysis,
                        AnalysisTier::Structural,
                        "tree-sitter",
                        Some(fallback_reason),
                    );
                    AnalyzerOutcome::Success(analysis)
                }
                Err(reason) => AnalyzerOutcome::Failed {
                    analyzer: "tree-sitter",
                    reason: format!("semantic: {fallback_reason}; structural: {reason}"),
                },
            }
        }
    }
}

fn analyze_semantic(
    source: &str,
    lang: Language,
    file_path: &str,
    options: &AnalysisOptions,
) -> Result<FileAnalysis, CodeAnalysisError> {
    match lang {
        Language::Python => python::analyze(source),
        Language::Rust => rust_ast::analyze(source),
        Language::Cpp if options.text_only => Err(CodeAnalysisError::AnalyzerUnavailable(
            "libclang opens the files that a source includes, and this read allows none".into(),
        )),
        Language::Cpp => cpp::analyze(source, file_path, options.compilation_database.as_deref()),
        Language::Go => Err(CodeAnalysisError::AnalyzerUnavailable(
            "gopls integration is tracked by #99".to_string(),
        )),
    }
}

fn semantic_analyzer(lang: Language) -> &'static str {
    match lang {
        Language::Python => "rustpython-parser",
        Language::Rust => "syn",
        Language::Cpp => "libclang",
        Language::Go => "gopls",
    }
}

fn annotate(
    analysis: &mut FileAnalysis,
    tier: AnalysisTier,
    analyzer: &str,
    fallback_reason: Option<String>,
) {
    analysis.analysis_tier = tier;
    analysis.analyzer = analyzer.to_string();
    analysis.fallback_reason = fallback_reason;
    for symbol in &mut analysis.symbols {
        if !symbol.metadata.is_object() {
            symbol.metadata = serde_json::json!({});
        }
        symbol.metadata["analysis_tier"] = serde_json::json!(tier.as_str());
        symbol.metadata["analyzer"] = serde_json::json!(analyzer);
    }
}

/// Typed error for code analysis operations.
#[derive(Debug, thiserror::Error)]
pub enum CodeAnalysisError {
    /// The file's language is not supported for analysis.
    #[error("unsupported language for file: {0}")]
    UnsupportedLanguage(String),

    /// The parser failed to produce a valid AST.
    #[error("parse error: {0}")]
    ParseError(String),

    /// A dedicated analyzer is not installed or not yet registered.
    #[error("analyzer unavailable: {0}")]
    AnalyzerUnavailable(String),

    /// I/O error reading source files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_language_dispatch_is_per_file() {
        let rust = analyze_with_fallback(
            "fn main() {}",
            Language::Rust,
            "main.rs",
            &AnalysisOptions::default(),
        );
        let go = analyze_with_fallback(
            "package main\nfunc main() {}",
            Language::Go,
            "main.go",
            &AnalysisOptions::default(),
        );
        assert!(matches!(
            rust,
            AnalyzerOutcome::Success(FileAnalysis {
                analysis_tier: AnalysisTier::Semantic,
                ..
            })
        ));
        assert!(matches!(
            go,
            AnalyzerOutcome::Success(FileAnalysis {
                analysis_tier: AnalysisTier::Structural,
                ..
            })
        ));
    }

    /// An include of a pipe with no writer would block whoever opens it (g13).
    #[test]
    fn text_only_never_opens_an_include() {
        let dir = tempfile::tempdir().unwrap();
        let pipe = dir.path().join("pipe.h");
        rustix::fs::mknodat(
            rustix::fs::CWD,
            &pipe,
            rustix::fs::FileType::Fifo,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
            0,
        )
        .unwrap();
        let source = format!(
            "#include \"{}\"\nint one() {{ return 1; }}\n",
            pipe.display()
        );
        let path = dir.path().join("a.cpp").to_string_lossy().into_owned();
        let options = AnalysisOptions {
            text_only: true,
            ..AnalysisOptions::default()
        };
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = send.send(analyze_with_fallback(
                &source,
                Language::Cpp,
                &path,
                &options,
            ));
        });
        let outcome = receive
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the analysis waits for the included file");
        let AnalyzerOutcome::Success(analysis) = outcome else {
            panic!("{outcome:?}")
        };
        assert_eq!(analysis.analysis_tier, AnalysisTier::Structural);
        assert!(analysis.symbols.iter().any(|symbol| symbol.name == "one"));
    }

    /// Each of these ended the whole process: a stack that is used up cannot be caught.
    #[test]
    fn a_deeply_nested_file_ends_no_process() {
        let of = |n: usize, open: &str, close: &str| (open.repeat(n), close.repeat(n));
        let analyzed = |source: &str, lang| {
            let options = AnalysisOptions {
                text_only: true,
                ..AnalysisOptions::default()
            };
            analyze_with_fallback(source, lang, "a", &options)
        };
        for (n, taken) in [(MAX_NESTING - 1, true), (3_000, false), (500_000, false)] {
            let (open, close) = of(n, "(", ")");
            for (source, lang) in [
                (
                    format!("fn f() {{ let a = {open}1{close}; }}"),
                    Language::Rust,
                ),
                (format!("a = {open}1{close}\n"), Language::Python),
                (format!("package m\nvar a = {open}1{close}\n"), Language::Go),
                (format!("int a = {open}1{close};\n"), Language::Cpp),
            ] {
                match analyzed(&source, lang) {
                    AnalyzerOutcome::Success(_) => assert!(taken, "{lang:?} {n}"),
                    AnalyzerOutcome::Failed { reason, .. } => {
                        assert!(!taken, "{lang:?} {n}: {reason}");
                        assert!(reason.contains("nested more than 1000"), "{reason}");
                    }
                }
            }
        }
        // Nested without a bracket: the room of the stack is what holds.
        for source in [
            format!("fn f() {{ let a = {}1; }}", "!".repeat(5_000)),
            format!("fn f(a: {}u8) {{}}", "&".repeat(5_000)),
            format!("fn f() {{ let a = 1{}; }}", "+1".repeat(20_000)),
        ] {
            let outcome = analyzed(&source, Language::Rust);
            assert!(matches!(outcome, AnalyzerOutcome::Success(_)));
        }
    }

    #[test]
    fn a_parser_that_panics_ends_no_process() {
        assert_eq!(on_deep_stack(|| 7), Some(7));
        assert_eq!(
            on_deep_stack(|| -> u8 { panic!("made for this test") }),
            None
        );
    }

    #[test]
    fn empty_file_is_success_but_malformed_file_is_failed() {
        let empty =
            analyze_with_fallback("", Language::Go, "empty.go", &AnalysisOptions::default());
        assert!(matches!(empty, AnalyzerOutcome::Success(_)));

        let malformed = analyze_with_fallback(
            "func (",
            Language::Go,
            "broken.go",
            &AnalysisOptions::default(),
        );
        assert!(matches!(malformed, AnalyzerOutcome::Failed { .. }));
    }
}

//! C / C++ / CUDA source analysis via libclang.
//!
//! The analyzer uses compiler arguments from `compile_commands.json` when one
//! is supplied (or found near the source tree), parses function bodies, and
//! records libclang-resolved calls in symbol metadata. Graph materialization
//! happens after all files are ingested in [`super::cpp_edges`].

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use clang::{Clang, CompilationDatabase, Entity, EntityKind, Index, Unsaved};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tracing::{debug, warn};

use super::Language;
use super::symbols::{CodeMetrics, FileAnalysis, Symbol, SymbolKind, TopLevelDef};

static CLANG_LOCK: Mutex<()> = Mutex::new(());

/// Analyze C/C++/CUDA source, returning symbols, resolved call metadata,
/// metrics, and AST-aligned definition boundaries.
pub fn analyze(
    source: &str,
    file_path: &str,
    compilation_database: Option<&Path>,
) -> Result<FileAnalysis, super::CodeAnalysisError> {
    let (symbols, top_level_defs) =
        extract(source, file_path, compilation_database).map_err(|e| {
            if e.starts_with("libclang unavailable:") {
                super::CodeAnalysisError::AnalyzerUnavailable(e)
            } else {
                super::CodeAnalysisError::ParseError(e)
            }
        })?;
    let metrics = compute_metrics(source);

    // Calls, namespace ownership, and template identity are part of the graph
    // structure. Hash serialized symbols rather than bare names so an edited
    // call site triggers authoritative re-ingest even when declarations did
    // not change.
    let encoded = cpp_symbol_digest_input(&symbols);
    let symbol_hash = Sha256::digest(encoded)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();

    Ok(FileAnalysis {
        language: Language::Cpp,
        symbols,
        metrics,
        symbol_hash,
        top_level_defs,
        analysis_tier: super::AnalysisTier::Semantic,
        analyzer: "libclang".to_string(),
        fallback_reason: None,
    })
}

fn cpp_symbol_digest_input(symbols: &[Symbol]) -> Vec<u8> {
    let mut value = serde_json::to_value(symbols).unwrap_or(Value::Null);
    remove_machine_local_paths(&mut value);
    crate::canonical_json::to_vec(&value)
}

fn remove_machine_local_paths(value: &mut Value) {
    match value {
        Value::Array(values) => {
            for value in values {
                remove_machine_local_paths(value);
            }
        }
        Value::Object(fields) => {
            // The resolved USR, qualified name, target line, and call site are
            // stable semantic identity. libclang's absolute target path is
            // machine-local provenance and must not invalidate the digest.
            fields.remove("target_file");
            for value in fields.values_mut() {
                remove_machine_local_paths(value);
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone, Copy)]
enum Mode {
    Cuda,
    C,
    Cpp,
}

fn detect_mode(file_path: &str, source: &str) -> Mode {
    if file_path.ends_with(".cu")
        || file_path.ends_with(".cuh")
        || source.contains("__global__")
        || source.contains("__device__")
        || source.contains("__host__")
    {
        Mode::Cuda
    } else if file_path.ends_with(".c") {
        Mode::C
    } else {
        Mode::Cpp
    }
}

/// Locate a CUDA toolkit for clang to parse against.
///
/// This was hardcoded to `/usr/local/cuda`, and the consequence was silent
/// rather than loud. On a host installing CUDA elsewhere, clang fails with
/// "cannot find CUDA installation", the parse degrades, `<<<...>>>` never
/// resolves into a kernel call, and extraction still reports success with
/// every launch edge missing. Measured on a real file: 30 launches present,
/// 48 symbols recovered, 0 launch edges.
///
/// There is deliberately no fallback to `-nocudainc`. Without CUDA headers
/// `__global__` is not even a known type name, so kernels stop being
/// recognised at all — a worse failure, and equally quiet.
///
/// `CUDA_PATH` is honoured first because it is the toolkit's own convention.
fn cuda_path() -> Option<String> {
    if let Ok(p) = std::env::var("CUDA_PATH") {
        if Path::new(&p).is_dir() {
            return Some(p);
        }
        warn!(
            cuda_path = %p,
            "CUDA_PATH is set but is not a directory; falling back to probing"
        );
    }
    ["/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda"]
        .into_iter()
        .find(|candidate| Path::new(candidate).is_dir())
        .map(str::to_string)
}

/// HADES's own CUDA settings. A database cannot name a toolkit, so these are
/// added to its arguments as well as to the defaults.
fn cuda_toolkit_args() -> Vec<String> {
    let Some(cuda) = cuda_path() else {
        warn!(
            "no CUDA toolkit found (set CUDA_PATH, or install to /usr/local/cuda, \
             /opt/cuda or /usr/lib/cuda); kernel launch edges will not resolve"
        );
        return Vec::new();
    };
    vec![
        format!("--cuda-path={cuda}"),
        "--no-cuda-version-check".to_string(),
    ]
}

fn default_parse_args(mode: Mode) -> Vec<String> {
    let args: &[&str] = match mode {
        Mode::Cuda => &["-x", "cuda", "--cuda-host-only", "-std=c++17"],
        Mode::C => &["-x", "c", "-std=c17"],
        Mode::Cpp => &["-x", "c++", "-std=c++17"],
    };
    let mut args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    if matches!(mode, Mode::Cuda) {
        args.extend(cuda_toolkit_args());
    }
    args
}

fn extract(
    source: &str,
    file_path: &str,
    compilation_database: Option<&Path>,
) -> Result<(Vec<Symbol>, Vec<TopLevelDef>), String> {
    // `clang-rs` permits one live `Clang` token per process. Recover from a
    // poisoned lock rather than cascading failures across the ingest batch.
    let _guard = CLANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let clang = Clang::new().map_err(|e| format!("libclang unavailable: {e}"))?;
    let index = Index::new(&clang, false, false);
    let mode = detect_mode(file_path, source);
    let (args, from_database) = match compilation_arguments(file_path, compilation_database) {
        Some(mut args) => {
            if matches!(mode, Mode::Cuda) {
                args.extend(cuda_toolkit_args());
            }
            (args, true)
        }
        None => (default_parse_args(mode), false),
    };

    let parse = |arguments: &[String]| {
        let refs: Vec<&str> = arguments.iter().map(String::as_str).collect();
        index
            .parser(file_path)
            .arguments(&refs)
            .unsaved(&[Unsaved::new(file_path, source)])
            .skip_function_bodies(false)
            .detailed_preprocessing_record(true)
            .parse()
            .map_err(|e| format!("{e:?}"))
    };

    // A compilation database may contain driver-only flags that libclang does
    // not accept. Preserve availability by retrying with conservative language
    // defaults while making the downgrade visible in logs.
    let tu = match parse(&args) {
        Ok(tu) => tu,
        Err(first) if from_database => {
            warn!(
                file = file_path,
                error = %first,
                "compile-command parse failed; retrying with default clang arguments"
            );
            parse(&default_parse_args(mode))?
        }
        Err(e) => return Err(e),
    };

    let serious_diagnostics = tu
        .get_diagnostics()
        .into_iter()
        .filter(|d| {
            matches!(
                d.get_severity(),
                clang::diagnostic::Severity::Error | clang::diagnostic::Severity::Fatal
            )
        })
        .count();
    if serious_diagnostics > 0 {
        debug!(
            file = file_path,
            serious_diagnostics, "libclang parsed with diagnostics"
        );
    }

    let lines: Vec<&str> = source.lines().collect();
    let mut symbols = Vec::new();
    let mut defs = Vec::new();
    collect(
        tu.get_entity(),
        true,
        source,
        &lines,
        &mut symbols,
        &mut defs,
    );

    // libclang can expose the same declaration through a template wrapper and
    // its child cursor. Span identity is the contract, so deduplicate exactly
    // on the stored identity tuple while retaining distinct overloads and
    // specializations at different spans.
    let mut seen = HashSet::new();
    symbols.retain(|s| seen.insert((s.qualified_name(), s.start_line, s.kind.lang_kind())));
    let mut seen_defs = HashSet::new();
    defs.retain(|d| seen_defs.insert((d.start_byte, d.end_byte, d.kind.lang_kind())));

    Ok((symbols, defs))
}

/// Load the matching command from a compilation database. An explicit path
/// may name either the JSON file or its directory; without one, search source
/// ancestors and their conventional `build/` directory.
fn compilation_arguments(file_path: &str, explicit: Option<&Path>) -> Option<Vec<String>> {
    let file = Path::new(file_path);
    let directory = explicit
        .and_then(compilation_database_directory)
        .or_else(|| discover_compilation_database(file))?;
    let database = CompilationDatabase::from_directory(&directory).ok()?;
    let commands = database.get_compile_commands(file).ok()?;
    let command = commands.get_commands().into_iter().next()?;
    // CMake writes an absolute `directory`. Anything else is read as relative
    // to the database, so paths never start with the file's own text.
    let working_directory = std::path::absolute(&directory)
        .ok()?
        .join(command.get_directory());
    let raw = command.get_arguments();
    let args = allowed_compile_arguments(&raw, &working_directory);
    if args.is_empty() {
        return None;
    }
    debug!(
        file = file_path,
        database = %directory.display(),
        argument_count = args.len(),
        "using compilation database"
    );
    Some(args)
}

fn compilation_database_directory(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        if path.file_name().and_then(|n| n.to_str()) == Some("compile_commands.json") {
            return path.parent().map(Path::to_path_buf);
        }
        return None;
    }
    path.join("compile_commands.json")
        .is_file()
        .then(|| path.to_path_buf())
}

fn discover_compilation_database(file: &Path) -> Option<PathBuf> {
    let start = file.parent()?;
    for ancestor in start.ancestors() {
        if ancestor.join("compile_commands.json").is_file() {
            return Some(ancestor.to_path_buf());
        }
        let build = ancestor.join("build");
        if build.join("compile_commands.json").is_file() {
            return Some(build);
        }
    }
    None
}

// A compilation database comes with the tree being read, and a compiler
// command line can run programs, load plugins and write files. So only the
// options below reach libclang, and everything else is dropped, including any
// option a later compiler adds. An option belongs here only if no value of it
// can name a program, a plugin or an output file. The database loader expands
// response files before this sees the list.

/// Options that take no value.
const SWITCHES: &[&str] = &[
    "-ansi",
    "-undef",
    "-pthread",
    "-nostdinc",
    "-nostdinc++",
    "-nostdlibinc",
    "-nobuiltininc",
    "-nocudainc",
    "-nocudalib",
    "--cuda-host-only",
    "--cuda-device-only",
    "-m32",
    "-m64",
    "-mx32",
    "-mthumb",
    "-marm",
    // Optimization levels define __OPTIMIZE__.
    "-O",
    "-O0",
    "-O1",
    "-O2",
    "-O3",
    "-Os",
    "-Oz",
    "-Og",
    "-Ofast",
];

/// `-f<name>` and `-fno-<name>` that change the language or its predefines.
const LANGUAGE_FEATURES: &[&str] = &[
    "PIC",
    "PIE",
    "pic",
    "pie",
    "exceptions",
    "cxx-exceptions",
    "rtti",
    "openmp",
    "permissive",
    "ms-extensions",
    "ms-compatibility",
    "delayed-template-parsing",
    "declspec",
    "blocks",
    "char8_t",
    "coroutines",
    "concepts",
    "gnu89-inline",
    "short-enums",
    "short-wchar",
    "signed-char",
    "unsigned-char",
    "freestanding",
    "builtin",
    "aligned-new",
    "sized-deallocation",
    "fast-math",
];

/// Options whose value is one plain word, such as a standard or a CPU name.
const WORD_VALUED: &[&str] = &[
    "-std=",
    "--std=",
    "-stdlib=",
    "-march=",
    "-mcpu=",
    "-mtune=",
    "-mabi=",
    "-mfpu=",
    "-mfloat-abi=",
    "-fopenmp=",
    "-fvisibility=",
    "-ftemplate-depth=",
    "-fconstexpr-depth=",
    "-fconstexpr-steps=",
    "-fbracket-depth=",
    "-fms-compatibility-version=",
];

/// x86 feature switches (`-mavx2`, `-mno-sse4.2`) define the macros that
/// vectorized code is guarded by. The list is by family, not all of `-m`,
/// because `-mllvm` hands options to the backend.
const X86_FEATURES: &[&str] = &[
    "sse", "ssse", "avx", "fma", "f16c", "bmi", "popcnt", "lzcnt", "aes", "pclmul",
];

/// Options that name a header or a directory of headers. The sysroot is apart
/// because its joined spelling has its own form, `--sysroot=`.
const PATH_OPTIONS: &[&str] = &[
    "-I",
    "-isystem",
    "-iquote",
    "-idirafter",
    "-include",
    "-imacros",
    "-isysroot",
];

/// Options whose value is a macro, a language or a target.
const VALUE_OPTIONS: &[&str] = &["-D", "-U", "-x", "-target"];

const DRIVER_MODES: &[&str] = &["--driver-mode=g++", "--driver-mode=gcc"];

/// CPU targets. A GPU target is left out: with a native architecture the
/// driver runs a detection tool during the parse.
const TARGET_ARCHES: &[&str] = &[
    "x86_64",
    "i386",
    "i486",
    "i586",
    "i686",
    "aarch64",
    "arm",
    "thumb",
    "riscv",
    "powerpc",
    "ppc",
    "mips",
    "s390x",
    "sparc",
    "loongarch",
    "wasm",
    "avr",
    "msp430",
    "xtensa",
    "hexagon",
    "bpf",
];

const LANGUAGES: &[&str] = &["c", "c++", "c-header", "c++-header", "cuda"];

fn is_word(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_.+-".contains(c))
}

fn is_cpu_target(target: &str) -> bool {
    is_word(target) && TARGET_ARCHES.iter().any(|arch| target.starts_with(arch))
}

/// The option HADES writes for an argument that is complete in itself. The
/// text comes from the tables above, and at most a checked word is added.
fn standalone(arg: &str) -> Option<String> {
    if let Some(option) = SWITCHES
        .iter()
        .chain(DRIVER_MODES)
        .find(|option| **option == arg)
    {
        return Some(option.to_string());
    }
    if let Some(name) = arg.strip_prefix("-f") {
        let (negation, name) = match name.strip_prefix("no-") {
            Some(name) => ("no-", name),
            None => ("", name),
        };
        if let Some(feature) = LANGUAGE_FEATURES.iter().find(|f| **f == name) {
            return Some(format!("-f{negation}{feature}"));
        }
    }
    if let Some(name) = arg.strip_prefix("-m") {
        let (negation, name) = match name.strip_prefix("no-") {
            Some(name) => ("no-", name),
            None => ("", name),
        };
        if is_word(name) && X86_FEATURES.iter().any(|family| name.starts_with(family)) {
            return Some(format!("-m{negation}{name}"));
        }
    }
    WORD_VALUED.iter().find_map(|option| {
        let word = arg.strip_prefix(option).filter(|word| is_word(word))?;
        Some(format!("{option}{word}"))
    })
}

/// A macro definition starts with its name.
fn is_macro(value: &str) -> bool {
    value.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && !value.chars().any(char::is_control)
}

/// An absolute path can be read as neither an option nor a response file.
fn is_absolute_path(value: &str) -> bool {
    value.starts_with('/') && !value.chars().any(char::is_control)
}

/// A header or header directory in the one form HADES writes for it, or
/// nothing when there is no absolute path to give.
///
/// A forced include is handed to the frontend through `-Xclang`. Spelled for
/// the driver, `-include a.h` loads a precompiled `a.h.pch` or `a.h.gch` from
/// beside the header when there is one, which is a binary file of the tree's
/// choosing.
fn path_option(option: &str, value: &str, cwd: &Path) -> Vec<String> {
    if value.is_empty() {
        return Vec::new();
    }
    let path = absolutize(value, cwd);
    if !is_absolute_path(&path) {
        return Vec::new();
    }
    match option {
        "-include" | "-imacros" => vec![
            "-Xclang".to_string(),
            option.to_string(),
            "-Xclang".to_string(),
            path,
        ],
        "--sysroot" => vec![format!("--sysroot={path}")],
        _ => vec![option.to_string(), path],
    }
}

/// A macro, language or target in the one form HADES writes for it.
fn value_option(option: &str, value: &str) -> Vec<String> {
    match option {
        "-D" | "-U" if is_macro(value) => vec![format!("{option}{value}")],
        "-x" => LANGUAGES
            .iter()
            .find(|language| **language == value)
            .map(|language| vec!["-x".to_string(), language.to_string()])
            .unwrap_or_default(),
        "-target" if is_cpu_target(value) => vec![format!("--target={value}")],
        _ => Vec::new(),
    }
}

/// Read the database's command and write HADES's own from it. No argument of
/// the database is passed on as it stands.
fn allowed_compile_arguments(raw: &[String], cwd: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let arg = raw[i].as_str();
        // A value that looks like an option is no value. It is left in place
        // and judged by itself.
        let next = raw
            .get(i + 1)
            .map(String::as_str)
            .filter(|v| !v.starts_with('-'));
        i += 1;

        // CMake with clang spells a forced include through `-Xclang`.
        if arg == "-Xclang" {
            if let Some([option, marker, header]) = raw.get(i..i + 3)
                && matches!(option.as_str(), "-include" | "-imacros")
                && marker == "-Xclang"
                && !header.starts_with('-')
            {
                out.extend(path_option(option, header, cwd));
                i += 3;
            }
            continue;
        }

        // The separate spelling, whose value is the next argument.
        if PATH_OPTIONS.contains(&arg) || VALUE_OPTIONS.contains(&arg) || arg == "--sysroot" {
            if let Some(value) = next {
                i += 1;
                if VALUE_OPTIONS.contains(&arg) {
                    out.extend(value_option(arg, value));
                } else {
                    out.extend(path_option(arg, value, cwd));
                }
            }
            continue;
        }

        // The joined spelling. After `-include` or `-imacros`, a rest that
        // starts with `-` is another option, such as `-include-pch`, which
        // loads a binary file. After a directory option it is a directory name.
        let joined = PATH_OPTIONS
            .iter()
            .find_map(|option| Some((*option, arg.strip_prefix(option)?)))
            .or_else(|| Some(("--sysroot", arg.strip_prefix("--sysroot=")?)));
        if let Some((option, path)) = joined {
            if !(path.starts_with('-') && matches!(option, "-include" | "-imacros")) {
                out.extend(path_option(option, path, cwd));
            }
            continue;
        }
        let joined = ["-D", "-U", "-x"]
            .iter()
            .find_map(|option| Some((*option, arg.strip_prefix(option)?)))
            .or_else(|| Some(("-target", arg.strip_prefix("--target=")?)));
        if let Some((option, value)) = joined {
            out.extend(value_option(option, value));
            continue;
        }

        out.extend(standalone(arg));
    }
    only_built_forms(out)
}

/// The last check before libclang: keep an argument only if it is one of the
/// forms built above, or the value that belongs to one.
fn only_built_forms(args: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let rest: Vec<&str> = args[i..].iter().take(4).map(String::as_str).collect();
        let length = match rest.as_slice() {
            ["-Xclang", "-include" | "-imacros", "-Xclang", path] if is_absolute_path(path) => 4,
            [
                "-I" | "-isystem" | "-iquote" | "-idirafter" | "-isysroot",
                path,
                ..,
            ] if is_absolute_path(path) => 2,
            ["-x", language, ..] if LANGUAGES.contains(language) => 2,
            [arg, ..] => {
                let built = standalone(arg).as_deref() == Some(*arg)
                    || arg.strip_prefix("--sysroot=").is_some_and(is_absolute_path)
                    || arg.strip_prefix("--target=").is_some_and(is_cpu_target)
                    || arg.strip_prefix("-D").is_some_and(is_macro)
                    || arg.strip_prefix("-U").is_some_and(is_macro);
                usize::from(built)
            }
            [] => 0,
        };
        out.extend_from_slice(&args[i..i + length]);
        i += length.max(1);
    }
    out
}

fn absolutize(value: &str, cwd: &Path) -> String {
    let path = Path::new(value);
    if path.is_absolute() {
        value.to_string()
    } else {
        cwd.join(path).to_string_lossy().into_owned()
    }
}

/// Walk declarations in the main file. Calls are collected recursively from
/// each callable body and attached to that symbol's metadata.
fn collect(
    entity: Entity,
    top: bool,
    source: &str,
    lines: &[&str],
    symbols: &mut Vec<Symbol>,
    defs: &mut Vec<TopLevelDef>,
) {
    for child in entity.get_children() {
        let in_main = child
            .get_location()
            .map(|l| l.is_in_main_file())
            .unwrap_or(false);
        let kind = child.get_kind();

        if in_main {
            if is_callable(kind) {
                if let Some(sym) = func_symbol(&child, source, lines) {
                    symbols.push(sym);
                }
            } else if let Some(symbol_kind) = type_symbol_kind(kind)
                && let Some(sym) = type_symbol(&child, symbol_kind)
            {
                symbols.push(sym);
            }

            if top
                && (is_callable(kind) || type_symbol_kind(kind).is_some())
                && let Some(def) = top_level_def(&child)
            {
                defs.push(def);
            }
        }

        match kind {
            EntityKind::Namespace | EntityKind::LinkageSpec => {
                collect(child, top, source, lines, symbols, defs);
            }
            EntityKind::StructDecl
            | EntityKind::ClassDecl
            | EntityKind::ClassTemplate
            | EntityKind::ClassTemplatePartialSpecialization => {
                collect(child, false, source, lines, symbols, defs);
            }
            _ => {}
        }
    }
}

fn is_callable(kind: EntityKind) -> bool {
    matches!(
        kind,
        EntityKind::FunctionDecl
            | EntityKind::Method
            | EntityKind::Constructor
            | EntityKind::Destructor
            | EntityKind::ConversionFunction
            | EntityKind::FunctionTemplate
    )
}

fn type_symbol_kind(kind: EntityKind) -> Option<SymbolKind> {
    match kind {
        EntityKind::StructDecl => Some(SymbolKind::Struct),
        EntityKind::ClassDecl
        | EntityKind::ClassTemplate
        | EntityKind::ClassTemplatePartialSpecialization => Some(SymbolKind::Class),
        EntityKind::EnumDecl => Some(SymbolKind::Enum),
        EntityKind::TypeAliasDecl | EntityKind::TypedefDecl | EntityKind::TypeAliasTemplateDecl => {
            Some(SymbolKind::TypeAlias)
        }
        _ => None,
    }
}

fn span_lines(entity: &Entity) -> Option<(usize, usize)> {
    let range = entity.get_range()?;
    let start = range.get_start().get_file_location().line as usize;
    let end = range.get_end().get_file_location().line as usize;
    Some((start.max(1), end.max(start)))
}

fn func_symbol(entity: &Entity, source: &str, lines: &[&str]) -> Option<Symbol> {
    let name = entity.get_name()?;
    let (start_line, end_line) = span_lines(entity)?;
    let mut meta = common_metadata(entity);

    if let Some(line) = lines.get(start_line.saturating_sub(1)) {
        if line.contains("__global__") {
            meta.insert("is_kernel".into(), json!(true));
        }
        if line.contains("__device__") {
            meta.insert("is_device".into(), json!(true));
        }
        if line.contains("__host__") {
            meta.insert("is_host".into(), json!(true));
        }
    }

    let mut calls = Vec::new();
    collect_calls(*entity, source, &mut calls);
    if !calls.is_empty() {
        meta.insert("calls".into(), Value::Array(calls));
    }

    Some(Symbol {
        name,
        kind: SymbolKind::Function,
        start_line,
        end_line,
        metadata: Value::Object(meta),
    })
}

fn type_symbol(entity: &Entity, kind: SymbolKind) -> Option<Symbol> {
    let name = entity.get_name()?;
    let (start_line, end_line) = span_lines(entity)?;
    Some(Symbol {
        name,
        kind,
        start_line,
        end_line,
        metadata: Value::Object(common_metadata(entity)),
    })
}

fn common_metadata(entity: &Entity) -> serde_json::Map<String, Value> {
    let mut meta = serde_json::Map::new();
    meta.insert("qualified_name".into(), json!(qualified_name(entity)));
    meta.insert("analyzer".into(), json!("libclang"));
    meta.insert("analysis_tier".into(), json!("semantic"));
    meta.insert("is_definition".into(), json!(entity.is_definition()));
    if let Some(display) = entity.get_display_name() {
        meta.insert("signature".into(), json!(display));
    }
    if let Some(usr) = entity.get_usr() {
        meta.insert("usr".into(), json!(usr.0));
    }
    if matches!(
        entity.get_kind(),
        EntityKind::FunctionTemplate
            | EntityKind::ClassTemplate
            | EntityKind::ClassTemplatePartialSpecialization
            | EntityKind::TypeAliasTemplateDecl
    ) {
        meta.insert("is_template".into(), json!(true));
    }
    if let Some(template) = entity.get_template() {
        meta.insert("is_template_instantiation".into(), json!(true));
        if let Some(usr) = template.get_usr() {
            meta.insert("template_usr".into(), json!(usr.0));
        }
    }
    meta
}

fn qualified_name(entity: &Entity) -> String {
    let mut parts = entity.get_name().into_iter().collect::<Vec<_>>();
    let mut parent = entity.get_semantic_parent();
    while let Some(current) = parent {
        let kind = current.get_kind();
        if matches!(
            kind,
            EntityKind::Namespace
                | EntityKind::StructDecl
                | EntityKind::ClassDecl
                | EntityKind::ClassTemplate
                | EntityKind::ClassTemplatePartialSpecialization
                | EntityKind::EnumDecl
        ) && let Some(name) = current.get_name()
            && !name.is_empty()
        {
            parts.push(name);
        }
        if kind == EntityKind::TranslationUnit {
            break;
        }
        parent = current.get_semantic_parent();
    }
    parts.reverse();
    parts.join("::")
}

fn collect_calls(entity: Entity, source: &str, calls: &mut Vec<Value>) {
    for child in entity.get_children() {
        if child.get_kind() == EntityKind::CallExpr
            && let Some(call) = call_metadata(&child, source)
        {
            calls.push(call);
        }
        collect_calls(child, source, calls);
    }
}

fn call_metadata(call: &Entity, source: &str) -> Option<Value> {
    let referenced = call.get_reference().or_else(|| {
        call.get_children()
            .into_iter()
            .find_map(|child| child.get_reference())
    })?;
    let target = referenced.get_definition().unwrap_or(referenced);
    let target_location = target.get_location()?.get_file_location();
    let target_file = target_location.file?.get_path();
    let name = referenced.get_name().or_else(|| target.get_name())?;
    let qname = qualified_name(&referenced);
    let call_location = call.get_location()?.get_file_location();
    let snippet = call
        .get_range()
        .map(|range| {
            let start = range.get_start().get_file_location().offset as usize;
            let end = range.get_end().get_file_location().offset as usize;
            source.get(start..end).unwrap_or("")
        })
        .unwrap_or("");
    let is_kernel = target
        .get_children()
        .iter()
        .any(|child| child.get_kind() == EntityKind::CudaGlobalAttr);

    let mut value = json!({
        "name": name,
        "qualified_name": qname,
        "target_file": target_file.to_string_lossy(),
        "target_line": target_location.line,
        "call_line": call_location.line,
        "is_kernel_launch": is_kernel && snippet.contains("<<<"),
        "resolution": "semantic",
        "analyzer": "libclang",
    });
    if let Some(usr) = referenced.get_usr().or_else(|| target.get_usr()) {
        value["target_usr"] = json!(usr.0);
    }
    Some(value)
}

fn top_level_def(entity: &Entity) -> Option<TopLevelDef> {
    let name = entity.get_name()?;
    let range = entity.get_range()?;
    let start = range.get_start().get_file_location();
    let end = range.get_end().get_file_location();
    let kind = if is_callable(entity.get_kind()) {
        SymbolKind::Function
    } else {
        type_symbol_kind(entity.get_kind())?
    };
    Some(TopLevelDef {
        name,
        kind,
        start_line: (start.line as usize).max(1),
        end_line: (end.line as usize).max(start.line as usize),
        start_byte: start.offset as usize,
        end_byte: end.offset as usize,
    })
}

fn compute_metrics(source: &str) -> CodeMetrics {
    let mut total: usize = 0;
    let mut blank: usize = 0;
    let mut comment: usize = 0;
    for raw in source.lines() {
        total += 1;
        let t = raw.trim();
        if t.is_empty() {
            blank += 1;
        } else if t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') {
            comment += 1;
        }
    }
    CodeMetrics {
        total_lines: total,
        lines_of_code: total.saturating_sub(blank + comment),
        blank_lines: blank,
        comment_lines: comment,
        cyclomatic_complexity: 0,
        max_nesting_depth: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    const CUDA: &str = "__global__ void my_kernel(float* x, int n) {}\n\
extern \"C\" void launch(float* x, int n) { my_kernel<<<1, 1>>>(x, n); }\n\
namespace engine { struct Cfg { int a; void reset(); }; }\n";

    fn available(analysis: &FileAnalysis) -> bool {
        if analysis.symbols.is_empty() {
            eprintln!("SKIP: libclang unavailable (no symbols extracted)");
            false
        } else {
            true
        }
    }

    #[test]
    fn analyze_cuda_extracts_kernel_call_method_and_type() {
        if !Path::new("/usr/local/cuda").is_dir() {
            eprintln!("SKIP: default CUDA toolkit unavailable at /usr/local/cuda");
            return;
        }
        let analysis = analyze(CUDA, "test.cu", None).unwrap();
        if !available(&analysis) {
            return;
        }
        let by_name = |n: &str| analysis.symbols.iter().find(|s| s.name == n);
        let kernel = by_name("my_kernel").expect("kernel extracted");
        assert_eq!(kernel.kind, SymbolKind::Function);
        assert_eq!(kernel.metadata["is_kernel"], json!(true));

        let launch = by_name("launch").expect("host function");
        let calls = launch.metadata["calls"].as_array().expect("calls metadata");
        assert!(calls.iter().any(|c| {
            c["name"] == "my_kernel"
                && c["is_kernel_launch"] == true
                && c["resolution"] == "semantic"
        }));
        assert!(
            analysis
                .symbols
                .iter()
                .any(|s| { s.name == "Cfg" && s.qualified_name() == "engine::Cfg" })
        );
        assert!(
            analysis
                .symbols
                .iter()
                .any(|s| { s.name == "reset" && s.qualified_name() == "engine::Cfg::reset" })
        );
    }

    #[test]
    fn analyze_c_file_parses_as_c() {
        let analysis =
            analyze("int add(int a, int b) { return a + b; }\n", "math.c", None).unwrap();
        if !available(&analysis) {
            return;
        }
        assert!(analysis.symbols.iter().any(|s| s.name == "add"));
    }

    #[test]
    fn out_of_line_method_and_overloads_keep_distinct_span_identities() {
        let src = "namespace n { struct C { void reset(); }; }\n\
void n::C::reset() {}\n\
void f(int) {}\n\
void f(double) {}\n";
        let analysis = analyze(src, "c.cpp", None).unwrap();
        if !available(&analysis) {
            return;
        }
        assert!(
            analysis
                .top_level_defs
                .iter()
                .any(|d| d.name == "reset" && d.start_line == 2)
        );
        let overloads: Vec<_> = analysis.symbols.iter().filter(|s| s.name == "f").collect();
        assert_eq!(overloads.len(), 2);
        assert_ne!(overloads[0].start_line, overloads[1].start_line);
    }

    #[test]
    fn compilation_database_arguments_are_loaded_and_sanitized() {
        let temp = tempfile::tempdir().unwrap();
        let source_path = temp.path().join("main.cpp");
        fs::write(&source_path, "int answer() { return VALUE; }\n").unwrap();
        fs::create_dir(temp.path().join("include")).unwrap();
        let database = json!([{
            "directory": temp.path(),
            "file": source_path,
            "arguments": ["clang++", "-DVALUE=42", "-I", "include", "-std=c++20", "-c", source_path, "-o", "main.o"]
        }]);
        fs::write(
            temp.path().join("compile_commands.json"),
            serde_json::to_vec(&database).unwrap(),
        )
        .unwrap();

        let args = {
            // `CompilationDatabase` is a libclang API and therefore requires
            // the runtime library to be loaded on this thread.
            let _guard = CLANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _clang = match Clang::new() {
                Ok(clang) => clang,
                Err(_) => return,
            };
            compilation_arguments(source_path.to_str().unwrap(), Some(temp.path()))
                .expect("matching compile command")
        };
        assert!(args.contains(&"-DVALUE=42".to_string()));
        assert!(args.contains(&"-std=c++20".to_string()));
        assert!(!args.contains(&"-c".to_string()));
        assert!(!args.iter().any(|a| a == source_path.to_str().unwrap()));

        let analysis = analyze(
            "int answer() { return VALUE; }\n",
            source_path.to_str().unwrap(),
            Some(temp.path()),
        )
        .unwrap();
        if available(&analysis) {
            assert!(analysis.symbols.iter().any(|s| s.name == "answer"));
        }
    }

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| a.to_string()).collect()
    }

    #[test]
    fn only_allowed_compile_arguments_are_passed_on() {
        let cwd = Path::new("/build");
        let kept = [
            "-DA=1",
            "-UC",
            "-std=gnu++17",
            "-stdlib=libc++",
            "-x",
            "c++",
            "-fPIC",
            "-fno-rtti",
            "-fopenmp",
            "-O2",
            "-pthread",
            "-m64",
            "-mavx2",
            "-mno-sse4.2",
            "-march=armv8-a+crc",
            "--target=arm-none-eabi",
            "--driver-mode=g++",
        ];
        assert_eq!(
            allowed_compile_arguments(&strings(&kept), cwd),
            strings(&kept)
        );

        let dropped = [
            "clang++",
            "-c",
            "main.cpp",
            "-o",
            "main.o",
            "-ofile",
            "--output=f",
            "-MD",
            "-MF",
            "deps",
            "-MJ",
            "f",
            "--serialize-diagnostics",
            "f",
            "-fplugin=p.so",
            "-fpass-plugin=p.so",
            "-Xclang",
            "-load",
            "-Xclang",
            "p.so",
            "-mllvm",
            "-x=1",
            "-include-pch",
            "a.pch",
            "--config=f",
            "--config",
            "f",
            "@flags.rsp",
            "-Bbin",
            "-B",
            "bin",
            "--gcc-toolchain=t",
            "--gcc-install-dir=t",
            "-resource-dir",
            "r",
            "--cuda-path=c",
            "--offload-arch=native",
            "--nvptx-arch-tool=t",
            "--amdgpu-arch-tool=t",
            "--offload-arch-tool=t",
            "-fmodules",
            "-fmodules-cache-path=m",
            "-fprofile-instr-generate=f",
            "--target=amdgcn-amd-amdhsa",
            "-target",
            "nvptx64-nvidia-cuda",
            "-x",
            "hip",
            "--driver-mode=cl",
            "-Wp,-MD,f",
            "-Wl,x",
            "-save-temps",
            "--",
            "--sysroot=",
            "-isystem",
            "-I",
            "-D",
        ];
        assert_eq!(
            allowed_compile_arguments(&strings(&dropped), cwd),
            Vec::<String>::new()
        );

        // A value that looks like an option is judged by itself.
        assert_eq!(
            allowed_compile_arguments(&strings(&["-I", "-fplugin=p.so", "-include", "-O2"]), cwd),
            strings(&["-O2"])
        );
        // Each option leaves in one form, with an absolute path.
        assert_eq!(
            allowed_compile_arguments(
                &strings(&[
                    "-Iinc",
                    "-isystem",
                    "/abs",
                    "--sysroot",
                    "root",
                    "--sysroot=root",
                    "-includea.h",
                    "-Xclang",
                    "-include",
                    "-Xclang",
                    "pch.hxx",
                    "-D",
                    "B",
                    "-xc",
                    "-target",
                    "x86_64-linux-gnu",
                    "-I-generated",
                    "-isystem-vendor",
                    "--sysroot=-root",
                    "-include-pch",
                    "-imacros-pch",
                ]),
                cwd
            ),
            strings(&[
                "-I",
                "/build/inc",
                "-isystem",
                "/abs",
                "--sysroot=/build/root",
                "--sysroot=/build/root",
                "-Xclang",
                "-include",
                "-Xclang",
                "/build/a.h",
                "-Xclang",
                "-include",
                "-Xclang",
                "/build/pch.hxx",
                "-DB",
                "-x",
                "c",
                "--target=x86_64-linux-gnu",
                "-I",
                "/build/-generated",
                "-isystem",
                "/build/-vendor",
                "--sysroot=/build/-root",
            ])
        );
    }

    /// Hostile values through every option that takes one, under directories
    /// that are and are not paths.
    #[test]
    fn no_value_becomes_an_argument_of_its_own() {
        let values = [
            "",
            "-",
            "--",
            "-fplugin=p.so",
            "--config=f",
            "@flags.rsp",
            "x\n--config=f",
            "relative",
            "../up",
            "/abs",
            "--sysroot=",
            "-include-pch",
            "a=b",
        ];
        let separate = PATH_OPTIONS
            .iter()
            .chain(VALUE_OPTIONS)
            .chain(&["--sysroot", "-Xclang"]);
        let joined = PATH_OPTIONS
            .iter()
            .chain(VALUE_OPTIONS)
            .chain(WORD_VALUED)
            .chain(&[
                "--sysroot=",
                "--target=",
                "--driver-mode=",
                "-f",
                "-m",
                "-O",
                "-Xclang",
            ]);
        let mut cases = Vec::new();
        for value in values {
            for option in separate.clone() {
                cases.push(strings(&[option, value]));
                cases.push(strings(&[option, value, value]));
            }
            for option in joined.clone() {
                cases.push(vec![format!("{option}{value}"), value.to_string()]);
            }
            for option in ["-include", "-imacros"] {
                cases.push(strings(&["-Xclang", option, "-Xclang", value]));
            }
        }
        for cwd in ["/build", "--config=/x", "@rsp", "rel", "", "-"] {
            for case in &cases {
                let out = allowed_compile_arguments(case, Path::new(cwd));
                assert_well_formed(&out, &format!("{case:?} in {cwd:?}"));
            }
        }
    }

    /// Written apart from the sanitizer's own last check, on purpose.
    fn assert_well_formed(args: &[String], case: &str) {
        let mut rest = args.iter().map(String::as_str);
        while let Some(arg) = rest.next() {
            assert!(!arg.chars().any(char::is_control), "{arg:?} from {case}");
            match arg {
                "-I" | "-isystem" | "-iquote" | "-idirafter" | "-isysroot" => {
                    let path = rest.next().unwrap_or("");
                    assert!(path.starts_with('/'), "{arg} {path:?} from {case}");
                }
                "-x" => {
                    let language = rest.next().unwrap_or("");
                    assert!(LANGUAGES.contains(&language), "{language:?} from {case}");
                }
                "-Xclang" => {
                    let forced: Vec<&str> = rest.by_ref().take(3).collect();
                    assert!(
                        matches!(forced.as_slice(), ["-include" | "-imacros", "-Xclang", path]
                            if path.starts_with('/')),
                        "{forced:?} from {case}"
                    );
                }
                _ => {
                    let defines = ["-D", "-U"].iter().any(|option| {
                        arg.strip_prefix(option).is_some_and(|name| {
                            name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                        })
                    });
                    let words = WORD_VALUED.iter().any(|o| arg.starts_with(o));
                    let other = SWITCHES.contains(&arg)
                        || DRIVER_MODES.contains(&arg)
                        || arg.starts_with("--sysroot=/")
                        || arg.starts_with("--target=")
                        || arg.starts_with("-f")
                        || arg.starts_with("-m");
                    assert!(defines || words || other, "{arg:?} from {case}");
                    assert!(!arg.starts_with("-mllvm"), "{arg:?} from {case}");
                    assert!(!arg.starts_with("-fplugin"), "{arg:?} from {case}");
                }
            }
        }
    }

    fn libclang_present() -> bool {
        let _guard = CLANG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let present = Clang::new().is_ok();
        if !present {
            eprintln!("SKIP: libclang unavailable");
        }
        present
    }

    fn write_database(dir: &Path, file: &Path, arguments: &[String]) {
        write_database_at(dir, dir, file, arguments);
    }

    fn write_database_at(at: &Path, directory: &Path, file: &Path, arguments: &[String]) {
        let database = json!([{ "directory": directory, "file": file, "arguments": arguments }]);
        fs::write(
            at.join("compile_commands.json"),
            serde_json::to_vec(&database).unwrap(),
        )
        .unwrap();
    }

    /// A database is part of the tree being read, so nothing in it may run a
    /// program or write a file.
    #[test]
    fn a_hostile_database_runs_no_program_and_writes_no_file() {
        use std::os::unix::fs::PermissionsExt;
        if !libclang_present() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let marker = dir.join("marker");
        let tool = dir.join("tool");
        fs::write(
            &tool,
            format!("#!/bin/sh\necho ran > '{}'\necho sm_80\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&tool, fs::Permissions::from_mode(0o700)).unwrap();
        let victim = dir.join("victim");
        let source = "int answer() { return 1; }\n";
        let file = dir.join("main.cu");
        fs::write(&file, source).unwrap();
        let tool = tool.display().to_string();
        let victim_name = victim.display();
        let arch = "--offload-arch=native".to_string();
        fs::write(
            dir.join("flags.rsp"),
            format!("{arch}\n--nvptx-arch-tool={tool}\n"),
        )
        .unwrap();
        let cases = [
            vec![arch.clone(), format!("--nvptx-arch-tool={tool}")],
            vec![arch.clone(), format!("--offload-arch-tool={tool}")],
            vec![format!("@{}", dir.join("flags.rsp").display())],
            vec![format!("--config={}", dir.join("flags.rsp").display())],
            vec!["--serialize-diagnostics".into(), victim_name.to_string()],
            vec!["-MJ".into(), victim_name.to_string()],
        ];
        // A directory name that begins with a dash stays a directory name.
        let joined = [
            "-I",
            "-isystem",
            "-iquote",
            "-idirafter",
            "-isysroot",
            "--sysroot=",
        ]
        .iter()
        .flat_map(|option| {
            [
                vec![arch.clone(), format!("{option}--nvptx-arch-tool={tool}")],
                vec![
                    format!("{option}{arch}"),
                    format!("{option}-fplugin={tool}"),
                    format!("{option}-load"),
                    format!("{option}--config={}", dir.join("flags.rsp").display()),
                    format!("{option}-MJ{victim_name}"),
                ],
            ]
        });
        let cases: Vec<Vec<String>> = cases.into_iter().chain(joined).collect();
        for case in cases {
            fs::write(&victim, "untouched").unwrap();
            let mut arguments = vec!["clang++".to_string()];
            arguments.extend(case.clone());
            arguments.extend(["-c".to_string(), file.display().to_string()]);
            write_database(dir, &file, &arguments);

            let analysis = analyze(source, file.to_str().unwrap(), Some(dir)).unwrap();

            assert!(!marker.exists(), "a program ran for {case:?}");
            assert_eq!(
                fs::read_to_string(&victim).unwrap(),
                "untouched",
                "a file was written for {case:?}"
            );
            assert!(analysis.symbols.iter().any(|s| s.name == "answer"));
        }
    }

    /// A `directory` that is not a path must not turn a value into an option.
    #[test]
    fn a_relative_directory_cannot_smuggle_an_option() {
        use std::os::unix::fs::PermissionsExt;
        if !libclang_present() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let marker = dir.join("marker");
        let tool = dir.join("tool");
        fs::write(
            &tool,
            format!("#!/bin/sh\necho ran > '{}'\necho sm_80\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&tool, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(
            dir.join("flags.cfg"),
            format!(
                "--offload-arch=native\n--nvptx-arch-tool={}\n",
                tool.display()
            ),
        )
        .unwrap();
        let source = "int answer() { return 1; }\n";
        let file = dir.join("main.cu");
        fs::write(&file, source).unwrap();
        let directory = format!("--config={}", dir.display());
        // The `file` field only selects the entry, and is checked the same way.
        let odd = dir.join("--config=flags.cfg");
        for spelling in [
            "--sysroot=",
            "--sysroot",
            "-isysroot",
            "-isystem",
            "-iquote",
            "-idirafter",
            "-I",
            "-include",
            "-imacros",
        ] {
            let arguments: Vec<String> = [
                "clang++",
                spelling,
                "flags.cfg",
                "-c",
                file.to_str().unwrap(),
            ]
            .map(str::to_string)
            .to_vec();
            write_database_at(dir, Path::new(&directory), &file, &arguments);

            analyze(source, file.to_str().unwrap(), Some(dir)).unwrap();

            assert!(!marker.exists(), "a program ran through {spelling}");

            write_database(dir, &odd, &arguments);
            analyze(source, file.to_str().unwrap(), Some(dir)).unwrap();
            assert!(
                !marker.exists(),
                "a program ran through {spelling} and file"
            );
        }
    }

    /// The driver loads a precompiled header that sits beside a forced
    /// include, and that binary file is the tree's to choose.
    #[test]
    fn a_planted_precompiled_header_is_not_read() {
        if !libclang_present() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        for (header, name) in [("a.h", "A"), ("b.h", "B"), ("c.h", "C"), ("d.h", "D")] {
            fs::write(dir.join(header), format!("#define {name} 1\n")).unwrap();
            // Reading any of these fails the parse.
            fs::write(dir.join(format!("{header}.pch")), "planted").unwrap();
        }
        fs::create_dir(dir.join("a.h.gch")).unwrap();
        fs::write(dir.join("a.h.gch/planted"), "planted").unwrap();
        fs::write(dir.join("module.modulemap"), "not a module map").unwrap();
        let source = "#include \"d.h\"\n\
#ifdef A\nvoid a() {}\n#endif\n\
#ifdef B\nvoid b() {}\n#endif\n\
#ifdef C\nvoid c() {}\n#endif\n\
#ifdef D\nvoid d() {}\n#endif\n";
        let file = dir.join("main.cpp");
        fs::write(&file, source).unwrap();
        let arguments: Vec<String> = [
            "clang++",
            "-I.",
            "-include",
            "a.h",
            "-includeb.h",
            "-Xclang",
            "-include",
            "-Xclang",
            "c.h",
            "-c",
            "main.cpp",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        write_database(dir, &file, &arguments);

        let analysis = analyze(source, file.to_str().unwrap(), Some(dir)).unwrap();

        let mut names: Vec<&str> = analysis.symbols.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, ["a", "b", "c", "d"]);
    }

    /// The flags a normal build writes still decide what the parser sees.
    #[test]
    fn a_usual_cmake_database_keeps_its_symbols() {
        if !libclang_present() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        for sub in ["include", "vendor", "build", "src"] {
            fs::create_dir(dir.join(sub)).unwrap();
        }
        fs::write(
            dir.join("include/shape.hpp"),
            "#pragma once\nnamespace geo { int area(int side); }\n",
        )
        .unwrap();
        fs::write(dir.join("vendor/vendor.hpp"), "#define VENDORED 1\n").unwrap();
        fs::write(dir.join("build/pch.hpp"), "#define FORCED 1\n").unwrap();
        fs::write(dir.join("build/config.h"), "#define CONFIGURED 1\n").unwrap();
        let source = "#include \"shape.hpp\"\n\
#include <vendor.hpp>\n\
int caller() { return geo::area(VALUE); }\n\
#ifdef VENDORED\nvoid vendored() {}\n#endif\n\
#ifdef FORCED\nvoid forced() {}\n#endif\n\
#ifdef CONFIGURED\nvoid configured() {}\n#endif\n\
#ifdef __PIC__\nvoid position_independent() {}\n#endif\n\
#ifdef __OPTIMIZE__\nvoid optimized() {}\n#endif\n\
#ifdef _REENTRANT\nvoid threaded() {}\n#endif\n\
#if __cplusplus >= 202002L\nvoid modern() {}\n#endif\n";
        let file = dir.join("src/main.cpp");
        fs::write(&file, source).unwrap();
        let build = dir.join("build");
        let arguments: Vec<String> = [
            "/usr/bin/c++",
            "-DVALUE=42",
            "-I../include",
            "-isystem",
            "../vendor",
            "-O2",
            "-g",
            "-std=c++20",
            "-Wall",
            "-Werror",
            "-fPIC",
            "-fvisibility=hidden",
            "-pthread",
            "-march=native",
            "-Winvalid-pch",
            "-Xclang",
            "-include",
            "-Xclang",
            "pch.hpp",
            "-include",
            "config.h",
            "-MD",
            "-MT",
            "main.o",
            "-MF",
            "main.o.d",
            "-o",
            "main.o",
            "-c",
        ]
        .into_iter()
        .map(str::to_string)
        .chain([file.display().to_string()])
        .collect();
        write_database(&build, &file, &arguments);
        // The database names its own directory, as CMake writes it.
        let analysis = analyze(source, file.to_str().unwrap(), Some(&build)).unwrap();

        let mut names: Vec<&str> = analysis.symbols.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "caller",
                "configured",
                "forced",
                "modern",
                "optimized",
                "position_independent",
                "threaded",
                "vendored"
            ]
        );
        let caller = analysis
            .symbols
            .iter()
            .find(|s| s.name == "caller")
            .unwrap();
        assert_eq!(caller.metadata["calls"][0]["qualified_name"], "geo::area");
    }

    #[test]
    fn call_changes_affect_incremental_digest() {
        let before = "void a() {} void b() { a(); }\n";
        let after = "void a() {} void c() {} void b() { c(); }\n";
        let a = analyze(before, "calls.cpp", None).unwrap();
        let b = analyze(after, "calls.cpp", None).unwrap();
        if available(&a) && available(&b) {
            assert_ne!(a.symbol_hash, b.symbol_hash);
        }
    }

    #[test]
    fn machine_local_target_paths_do_not_affect_incremental_digest() {
        let symbol = |target_file: &str| Symbol {
            name: "caller".into(),
            kind: SymbolKind::Function,
            start_line: 1,
            end_line: 3,
            metadata: json!({
                "qualified_name": "caller",
                "calls": [{
                    "name": "target",
                    "qualified_name": "ns::target",
                    "target_usr": "stable-usr",
                    "target_file": target_file,
                    "target_line": 10,
                    "call_line": 2
                }]
            }),
        };

        assert_eq!(
            cpp_symbol_digest_input(&[symbol("/checkout-a/src/target.cpp")]),
            cpp_symbol_digest_input(&[symbol("/checkout-b/src/target.cpp")])
        );
    }
}

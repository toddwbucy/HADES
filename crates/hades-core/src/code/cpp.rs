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
    let working_directory = command.get_directory();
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

/// Options that name a header or a directory of headers. Both the separate and
/// the joined spelling are read, and the value is made absolute.
const INPUT_PATHS: &[&str] = &[
    "-I",
    "-isystem",
    "-iquote",
    "-idirafter",
    "-include",
    "-imacros",
    "-isysroot",
    "--sysroot=",
];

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

/// Whether an argument that is complete in itself may be passed on.
fn is_allowed_alone(arg: &str) -> bool {
    if SWITCHES.contains(&arg) {
        return true;
    }
    if let Some(name) = arg.strip_prefix("-f")
        && LANGUAGE_FEATURES.contains(&name.strip_prefix("no-").unwrap_or(name))
    {
        return true;
    }
    if let Some(name) = arg.strip_prefix("-m") {
        let name = name.strip_prefix("no-").unwrap_or(name);
        if is_word(name) && X86_FEATURES.iter().any(|family| name.starts_with(family)) {
            return true;
        }
    }
    if WORD_VALUED
        .iter()
        .any(|option| arg.strip_prefix(option).is_some_and(is_word))
    {
        return true;
    }
    matches!(arg, "--driver-mode=g++" | "--driver-mode=gcc")
        || arg.strip_prefix("--target=").is_some_and(is_cpu_target)
        || arg
            .strip_prefix("-x")
            .is_some_and(|language| LANGUAGES.contains(&language))
        // Macro definitions, joined to their option.
        || ((arg.starts_with("-D") || arg.starts_with("-U")) && arg.len() > 2)
}

/// A header or header directory, with its path made absolute.
///
/// A forced include is handed to the frontend through `-Xclang`. Spelled for
/// the driver, `-include a.h` loads a precompiled `a.h.pch` or `a.h.gch` from
/// beside the header when there is one, which is a binary file of the tree's
/// choosing.
fn input_path(option: &str, path: &str, cwd: &Path) -> Vec<String> {
    let path = absolutize(path, cwd);
    match option {
        "-include" | "-imacros" => ["-Xclang", option, "-Xclang", &path]
            .map(str::to_string)
            .to_vec(),
        _ => vec![option.to_string(), path],
    }
}

fn allowed_compile_arguments(raw: &[String], cwd: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let arg = raw[i].as_str();
        // A value that looks like an option is no value. It is left in place
        // and judged by itself.
        let value = raw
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
                out.extend(input_path(option, header, cwd));
                i += 3;
            }
            continue;
        }

        // `--sysroot <dir>` is the separate spelling of `--sysroot=`.
        let separate = if arg == "--sysroot" {
            "--sysroot="
        } else {
            arg
        };
        if INPUT_PATHS.contains(&separate) || matches!(arg, "-D" | "-U" | "-x" | "-target") {
            let Some(value) = value else { continue };
            i += 1;
            match arg {
                "-D" | "-U" => out.extend([arg.to_string(), value.to_string()]),
                "-x" if LANGUAGES.contains(&value) => {
                    out.extend([arg.to_string(), value.to_string()]);
                }
                "-target" if is_cpu_target(value) => {
                    out.extend([arg.to_string(), value.to_string()]);
                }
                "-x" | "-target" => {}
                _ => out.extend(input_path(arg, value, cwd)),
            }
            continue;
        }
        // Joined paths. A rest that starts with `-` is another option, such as
        // `-include-pch`, which loads a binary file.
        if let Some((option, path)) = INPUT_PATHS.iter().find_map(|option| {
            let path = arg.strip_prefix(option)?;
            (!path.is_empty() && !path.starts_with('-')).then_some((option, path))
        }) {
            // Joined spellings are kept joined, except for a forced include.
            if matches!(*option, "-include" | "-imacros") {
                out.extend(input_path(option, path, cwd));
            } else {
                out.push(format!("{option}{}", absolutize(path, cwd)));
            }
            continue;
        }

        if is_allowed_alone(arg) {
            out.push(arg.to_string());
        }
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

    #[test]
    fn only_allowed_compile_arguments_are_passed_on() {
        let strings = |args: &[&str]| args.iter().map(|a| a.to_string()).collect::<Vec<_>>();
        let cwd = Path::new("/build");
        let kept = [
            "-DA=1",
            "-D",
            "B",
            "-UC",
            "-std=gnu++17",
            "-stdlib=libc++",
            "-x",
            "c++",
            "-xc",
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
            "-target",
            "x86_64-linux-gnu",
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
                ]),
                cwd
            ),
            strings(&[
                "-I/build/inc",
                "-isystem",
                "/abs",
                "--sysroot",
                "/build/root",
                "--sysroot=/build/root",
                "-Xclang",
                "-include",
                "-Xclang",
                "/build/a.h",
                "-Xclang",
                "-include",
                "-Xclang",
                "/build/pch.hxx",
            ])
        );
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
        let database = json!([{ "directory": dir, "file": file, "arguments": arguments }]);
        fs::write(
            dir.join("compile_commands.json"),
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
        let tool = tool.display();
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

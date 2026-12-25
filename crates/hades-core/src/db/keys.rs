//! ArangoDB document key normalization.
//!
//! Pure functions for transforming raw identifiers (file paths, external IDs,
//! anything with dots/slashes/version suffixes) into valid ArangoDB document keys.

use regex::Regex;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::LazyLock;

/// Regex to strip trailing version suffix (e.g. `v1`, `v2`, `v12`).
static VERSION_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"v\d+$").expect("invalid regex"));

/// Normalize a raw identifier into an ArangoDB document key.
///
/// 1. Strip trailing version suffix (`v1`, `v2`, etc.)
/// 2. Replace `.` and `/` with `_`
///
/// # Examples
/// ```
/// # use hades_core::db::keys::normalize_document_key;
/// assert_eq!(normalize_document_key("2501.12345v2"), "2501_12345");
/// assert_eq!(normalize_document_key("hep-th/9901001"), "hep-th_9901001");
/// ```
pub fn normalize_document_key(raw: &str) -> String {
    let stripped = VERSION_SUFFIX.replace(raw, "");
    stripped.replace(['.', '/'], "_")
}

/// The longest `_key` ArangoDB accepts, in bytes.
const MAX_KEY_LEN: usize = 254;

/// The longest text any derived key appends to a document key:
/// `_chunk_{index}_emb` with a 20-digit index. `_fig_{index}_emb` is shorter.
const LONGEST_DOCUMENT_KEY_SUFFIX: usize = "_chunk_".len() + 20 + "_emb".len();

/// The longest document key kept as the rule before s38 gave it, 244 bytes.
///
/// A stored document always has a picture or a passage beside it, written in
/// the same transaction. The least it can have is one picture and no text, and
/// then the longest key built from it is `{key}_fig_0_emb` (a first passage
/// needs two bytes more). Past this length that key was refused and the
/// transaction with it, so no document can be sitting under such a key and
/// changing it moves nothing (s38).
const LONGEST_KEPT_DOCUMENT_KEY: usize = MAX_KEY_LEN - "_fig_0_emb".len();

/// Characters ArangoDB documents as legal in a `_key`.
fn is_key_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '_' | '-'
                | ':'
                | '.'
                | '@'
                | '('
                | ')'
                | '+'
                | ','
                | '='
                | ';'
                | '$'
                | '!'
                | '*'
                | '\''
                | '%'
        )
}

/// The document key for a file, from its path relative to the ingested root, or
/// from its bare name when there is no root (s38).
///
/// This is the one rule for turning a document's path into a key. Every caller
/// that writes or looks up a document by its path goes through here.
///
/// 1. Drop the extension and apply [`normalize_document_key`]. If a document
///    can be stored under that, it is the answer, byte for byte: it is legal
///    and at most `LONGEST_KEPT_DOCUMENT_KEY` bytes. Ingest finds the stored
///    document again by this key, so a key that moved would store every
///    document a second time.
/// 2. Otherwise the old rule could never have stored the file, and the key is
///    `{readable}__{digest}`. `readable` is the path with each illegal
///    character, `.` and `/` as `_`, cut from the front when it is too long,
///    because the file's own name is at the end. `digest` is the first 16 hex
///    digits of a SHA-256 over the whole path, extension and version suffix
///    included, taken over its bytes so that names that are not UTF-8 differ
///    too.
///
/// The `__` separator is the one the other digest-bearing keys here use. The
/// digest is 64 bits rather than the 32 of an edge key, because a million fixed
/// names then share one with a chance of about 1 in 37 million, and rather than
/// a whole hash because an operator types these keys. A fixed key ends in
/// `__` and hex digits, so [`normalize_document_key`] leaves it as it is.
///
/// **Not guaranteed.** Two paths that both had a legal key can still share one:
/// `a.b.md` and `a_b.md`, `a/b.md` and `a_b.md`, `x.pdf` and `x.md`, or two
/// versions of one paper. That was so before s38 and is left alone, because
/// separating them would move stored keys. A file whose own name spells out
/// another file's fixed key shares it as well. Without a root the name is all
/// there is, so one name in two directories is one key, whether or not it
/// needed fixing. Ingest refuses the second file in each of these cases when
/// both were ingested with a root or both without, because it compares the
/// source it recorded.
///
/// Only a fixed key reserves room for every chunk. A kept key a few bytes under
/// the limit can still be too long for a document with text or many passages,
/// which fails as before. It stays, because a smaller document can be stored
/// under it.
///
/// # Examples
/// ```
/// # use hades_core::db::keys::document_path_key;
/// # use std::path::Path;
/// assert_eq!(document_path_key(Path::new("docs/plan.md")), "docs_plan");
/// assert_eq!(
///     document_path_key(Path::new("notes/My File.pdf")),
///     "notes_My_File__c455e3f3833c0ab6"
/// );
/// ```
pub fn document_path_key(rel_path: &Path) -> String {
    let stem = rel_path.with_extension("");
    let stem = stem.to_string_lossy();
    let key = normalize_document_key(&stem);
    // `.` and `..` cannot come out of the normalization, which maps every dot.
    if (1..=LONGEST_KEPT_DOCUMENT_KEY).contains(&key.len()) && key.chars().all(is_key_char) {
        return key;
    }

    let mut hasher = Sha256::new();
    hasher.update(b"hades:document:v1\0");
    hasher.update(rel_path.as_os_str().as_encoded_bytes());
    let digest = hex_digest(&hasher.finalize()[..8]);

    // From the stem rather than `key`, so a version suffix stays readable.
    let readable: String = stem
        .chars()
        .map(|c| if is_key_char(c) && c != '.' { c } else { '_' })
        .collect();
    // ASCII only by now, so a byte offset is a character boundary.
    let budget = MAX_KEY_LEN - LONGEST_DOCUMENT_KEY_SUFFIX - "__".len() - digest.len();
    let readable = &readable[readable.len().saturating_sub(budget)..];
    format!("{readable}__{digest}")
}

/// Strip a trailing `v\d+` version suffix from an identifier without
/// replacing other delimiters. Works on any string with that versioning
/// convention (e.g. `2501.12345v1` → `2501.12345`, `libfoo-1.0v3` → `libfoo-1.0`).
///
/// # Examples
/// ```
/// # use hades_core::db::keys::strip_version;
/// assert_eq!(strip_version("2501.12345v1"), "2501.12345");
/// assert_eq!(strip_version("2501.12345"), "2501.12345");
/// ```
pub fn strip_version(id: &str) -> String {
    VERSION_SUFFIX.replace(id, "").into_owned()
}

/// Build a chunk key from a normalized document key and chunk index.
///
/// # Examples
/// ```
/// # use hades_core::db::keys::chunk_key;
/// assert_eq!(chunk_key("2501_12345", 3), "2501_12345_chunk_3");
/// ```
pub fn chunk_key(doc_key: &str, index: usize) -> String {
    format!("{doc_key}_chunk_{index}")
}

/// Build an embedding key from a chunk key.
///
/// # Examples
/// ```
/// # use hades_core::db::keys::embedding_key;
/// assert_eq!(embedding_key("2501_12345_chunk_3"), "2501_12345_chunk_3_emb");
/// ```
pub fn embedding_key(chunk_key: &str) -> String {
    format!("{chunk_key}_emb")
}

/// Build a figure key from a normalized document key and the figure's position
/// among that document's figures (s15/g6).
///
/// # Examples
/// ```
/// # use hades_core::db::keys::figure_key;
/// assert_eq!(figure_key("2501_12345", 0), "2501_12345_fig_0");
/// ```
pub fn figure_key(doc_key: &str, index: usize) -> String {
    format!("{doc_key}_fig_{index}")
}

/// Build a figure-embedding key from a figure key, the way
/// [`embedding_key`] does for chunks.
///
/// # Examples
/// ```
/// # use hades_core::db::keys::figure_embedding_key;
/// assert_eq!(figure_embedding_key("2501_12345_fig_0"), "2501_12345_fig_0_emb");
/// ```
pub fn figure_embedding_key(figure_key: &str) -> String {
    format!("{figure_key}_emb")
}

/// Versioned, collision-resistant file identity in an unscoped namespace.
/// Production ingest uses [`scoped_file_key`] with its canonical root.
pub fn file_key(rel_path: &str) -> String {
    scoped_file_key("", rel_path)
}

/// Identify a file by its exact root namespace and relative UTF-8 path.
///
/// Full SHA-256 covers length-delimited components; the bounded ASCII prefix
/// is cosmetic. Callers canonicalize the root and reject non-UTF-8 paths before
/// use. Changing roots intentionally changes identities and requires migration.
/// The result leaves room for symbol/chunk/embedding suffixes under ArangoDB's
/// 254-byte document-key limit.
pub fn scoped_file_key(namespace: &str, rel_path: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"hades:file:v2\0");
    for component in [namespace, rel_path] {
        hasher.update((component.len() as u64).to_be_bytes());
        hasher.update(component.as_bytes());
    }
    let readable: String = rel_path
        .chars()
        .take(32)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let digest = hex_digest(&hasher.finalize());
    format!("f2_{readable}__{digest}")
}

/// Pre-v2 key shape, solely for migration inspection and legacy read lookup.
/// Never use this for a new ingest write.
pub fn legacy_file_key(rel_path: &str) -> String {
    rel_path.replace(['.', '/'], "_")
}

/// Build a symbol key from a file key and qualified symbol name.
///
/// Produces a human-readable prefix plus a truncated SHA-256 hash of the
/// original qualified name to prevent collisions from lossy normalization
/// (e.g., `Vec<T>` vs `Vec_T_` would otherwise map to the same key).
///
/// Format: `{file_key}__{readable}__{hash8}`
///
/// The readable prefix is guaranteed ArangoDB-legal: characters that ArangoDB
/// rejects in `_key` (e.g. `& [ ] #`, non-ASCII) are replaced with `_`, and
/// the prefix is truncated so the full key stays within ArangoDB's 254-byte
/// `_key` limit (issue #180). Keys that were previously storable are
/// unchanged by this sanitization.
///
/// `line` is the symbol's 1-based definition line. It disambiguates symbols
/// that share a qualified name within one file -- e.g. `impl Foo { fn new }` in
/// sibling inline modules, whose qualified name collapses to `Foo::new` (the
/// module prefix is dropped to match the rust-analyzer enrichment key). Both
/// analyzers agree on this line (syn item-span line == rust-analyzer `range`
/// line + 1), so a syn-written vertex and its RA enrichment for the same symbol
/// still derive the same key. See issue #148 and `tests/ra_span_agreement.rs`.
///
/// # Examples
/// ```
/// # use hades_core::db::keys::{file_key, symbol_key};
/// let key = symbol_key("src_lib_rs", "Config::new", 12);
/// assert!(key.starts_with("src_lib_rs__Config__new__"));
/// assert_eq!(key.len(), "src_lib_rs__Config__new__".len() + 8);
/// ```
pub fn symbol_key(file_key: &str, qualified_name: &str, line: usize) -> String {
    // Readable prefix: replace :: with __, then keep only characters that are
    // both ArangoDB-legal AND survived the historical sanitizer. ArangoDB `_key`
    // allows ASCII alphanumerics plus `_ - : . @ ( ) + , = ; $ ! * ' %`; of
    // those, `: ' ( ) ,` (and space, `< > "`) were already replaced before
    // issue #180, so they stay replaced to keep existing keys byte-identical.
    // Everything else — `& [ ] # { }`, non-ASCII, etc. — maps to `_` because it
    // would 400 the import with error 1221 (illegal document key). Characters
    // in the keep-set could never produce an illegal key, and characters
    // outside it could never have been stored, so no stored key changes.
    let mut readable: String = qualified_name
        .replace("::", "__")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric()
                || matches!(
                    c,
                    '_' | '-' | '.' | '@' | '+' | '=' | ';' | '$' | '!' | '*' | '%'
                )
            {
                c
            } else {
                '_'
            }
        })
        .collect();

    // Deterministic 8-char hex hash of the qualified name plus the definition
    // line. The line is what makes two same-qualified-name symbols in one file
    // (sibling-module impl methods, #148) resolve to distinct keys.
    let mut hasher = Sha256::new();
    hasher.update(qualified_name.as_bytes());
    hasher.update(b"\n");
    // Fixed-width u64 encoding so keys are identical across architectures
    // (usize::to_le_bytes() is 8 bytes on 64-bit, 4 on 32-bit).
    hasher.update((line as u64).to_le_bytes());

    // ArangoDB caps `_key` at 254 bytes. Generic-heavy qualified names (deep
    // candle/tensor impls) can exceed it, which is the same 1221 error as an
    // illegal character. The readable prefix is cosmetic — the hash carries
    // uniqueness — so truncate it to whatever budget the file_key leaves.
    // All kept characters are ASCII, so byte and char counts agree.
    const OVERHEAD: usize = 2 + 2 + 8; // two "__" separators + hash8

    // A file_key so long it leaves no room even for an empty readable prefix
    // could never have produced a storable key (the full key always exceeded
    // 254 bytes → error 1221), so re-deriving is migration-free. Truncate the
    // prefix and fold the full file_key into the hash so two distinct overlong
    // file_keys sharing a truncated prefix cannot collide.
    let fk_budget = MAX_KEY_LEN - OVERHEAD;
    let fk: &str = if file_key.len() > fk_budget {
        hasher.update(b"\n");
        hasher.update(file_key.as_bytes());
        // file_key may contain non-ASCII (it only maps `.` and `/`), so back
        // the cut off to a char boundary rather than slicing blindly.
        let mut cut = fk_budget;
        while !file_key.is_char_boundary(cut) {
            cut -= 1;
        }
        &file_key[..cut]
    } else {
        file_key
    };

    readable.truncate(MAX_KEY_LEN.saturating_sub(fk.len() + OVERHEAD));

    let digest = hasher.finalize();
    let hash8 = hex8(&digest);

    format!("{fk}__{readable}__{hash8}")
}

/// Allocate a fresh managed symbol key when its provisional key is already
/// retained by another definition. Existing endpoints are never re-keyed.
pub(crate) fn disambiguated_symbol_key(base: &str, identity: &[u8; 32], attempt: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"hades:managed-symbol:v1\0");
    for component in [base.as_bytes(), identity.as_slice()] {
        hasher.update((component.len() as u64).to_be_bytes());
        hasher.update(component);
    }
    hasher.update((attempt as u64).to_be_bytes());
    let digest = hex_digest(&hasher.finalize());
    format!("bsym_{digest}")
}

/// Build a deterministic edge key from source, type, and target.
///
/// Uses a truncated SHA-256 hash of the combined input to keep keys
/// short while preventing collisions from lossy normalization.
///
/// Format: `{from_prefix}__{kind}__{to_prefix}__{hash8}`
///
/// # Examples
/// ```
/// # use hades_core::db::keys::edge_key;
/// let key = edge_key("src_lib_rs__Config__abc12345", "defines", "src_lib_rs__Config__new__def67890");
/// assert!(key.contains("defines"));
/// ```
pub fn edge_key(from: &str, kind: &str, to: &str) -> String {
    // Truncate from/to for readability (first 20 chars each).
    let from_prefix: String = from.chars().take(20).collect();
    let to_prefix: String = to.chars().take(20).collect();

    // Deterministic hash of the full from+kind+to.
    let mut hasher = Sha256::new();
    hasher.update(from.as_bytes());
    hasher.update(b"|");
    hasher.update(kind.as_bytes());
    hasher.update(b"|");
    hasher.update(to.as_bytes());
    let digest = hasher.finalize();
    let hash8 = hex8(&digest);

    format!("{from_prefix}__{kind}__{to_prefix}__{hash8}")
}

/// Build a collision-resistant compliance-edge key from its components.
///
/// Compliance edges link a source document (in any collection) to a
/// `smell_specs` document. The key format is:
///
/// ```text
/// {source_col}__{source_key}__{spec_key}__{hash8}
/// ```
///
/// The hash uses null-byte-separated components, so
/// `("codebase_files", "foo_bar", "smell-001")` and
/// `("codebase", "files_foo_bar", "smell-001")` produce different
/// hashes — the readable prefix can collide under truncation, but the
/// hash disambiguates.
///
/// # Examples
/// ```
/// # use hades_core::db::keys::compliance_edge_key;
/// let key = compliance_edge_key("codebase_files", "foo", "smell-010");
/// assert!(key.starts_with("codebase_files__foo__smell-010__"));
/// // Different inputs that would collide under naive concatenation
/// // produce different keys here:
/// let a = compliance_edge_key("codebase_files", "foo_bar", "s");
/// let b = compliance_edge_key("codebase", "files_foo_bar", "s");
/// assert_ne!(a, b);
/// ```
pub fn compliance_edge_key(source_col: &str, source_key: &str, spec_key: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(source_col.as_bytes());
    hasher.update(b"\0");
    hasher.update(source_key.as_bytes());
    hasher.update(b"\0");
    hasher.update(spec_key.as_bytes());
    let digest = hasher.finalize();
    let hash8 = hex8(&digest);

    let readable: String = format!("{source_col}__{source_key}__{spec_key}")
        .chars()
        .take(40)
        .collect();
    format!("{readable}__{hash8}")
}

/// Compute a deterministic hash of a model identifier for stale-embedding detection.
///
/// Returns the full hex-encoded SHA-256 of the model string. When the model
/// name or version changes, the hash changes, triggering re-embedding.
pub fn model_hash(model_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(model_id.as_bytes());
    let digest = hasher.finalize();
    hex_digest(&digest)
}

/// Encode a digest consistently without changing existing key formats.
pub(crate) fn hex_digest(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// First 8 hex chars of a SHA-256 digest.
fn hex8(digest: &[u8]) -> String {
    // 4 bytes = 8 hex chars
    hex_digest(&digest[..4])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_document_key() {
        assert_eq!(normalize_document_key("2501.12345v2"), "2501_12345");
        assert_eq!(normalize_document_key("2501.12345v1"), "2501_12345");
        assert_eq!(normalize_document_key("2501.12345"), "2501_12345");
        assert_eq!(normalize_document_key("hep-th/9901001"), "hep-th_9901001");
        assert_eq!(normalize_document_key("simple_key"), "simple_key");
        assert_eq!(
            normalize_document_key("path/to/file.txt"),
            "path_to_file_txt"
        );
        // Version-like substring in the middle should NOT be stripped
        assert_eq!(normalize_document_key("v2_doc.key"), "v2_doc_key");
    }

    /// The rule for a document path as it stood before s38, kept as the oracle:
    /// the key ingest looked a document up by. The pipeline then stripped once
    /// more, which moved only names with two touching version suffixes, such as
    /// `ipv6v2`; their ingest never completed.
    fn document_path_key_before_s38(rel_path: &str) -> String {
        let rel = Path::new(rel_path).with_extension("");
        let rel = rel.to_string_lossy();
        let stripped = VERSION_SUFFIX.replace(&rel, "");
        stripped.replace(['.', '/'], "_")
    }

    /// Spelled out again rather than calling the production check, so that a
    /// mistake there cannot also hide here.
    #[track_caller]
    fn assert_legal_key(key: &str) {
        assert!((1..=254).contains(&key.len()), "{} bytes: {key}", key.len());
        assert!(key != "." && key != "..", "{key}");
        assert!(
            key.chars()
                .all(|c| c.is_ascii_alphanumeric() || "_-:.@()+,=;$!*'%".contains(c)),
            "{key:?}"
        );
        crate::db::segment::key_segment(key).unwrap();
    }

    fn awkward_paths() -> Vec<String> {
        vec![
            "notes/My File.pdf".into(),
            "notes/R&D.pdf".into(),
            "notes/issue #4.md".into(),
            "notes/why?.md".into(),
            "notes/a\\b.md".into(),
            "notes/a\nb.md".into(),
            "notes/[draft] {one}.md".into(),
            "M\u{fc}nchen.pdf".into(),
            "\u{65e5}\u{672c}.pdf".into(),
            "party \u{1f389}.md".into(),
            " leading.md".into(),
            "trailing .md".into(),
            " .md".into(),
            "My Folder/plain.md".into(),
            // The version strip leaves nothing of this one.
            "v2.pdf".into(),
            // Dots alone were always mapped to underscores; still legal.
            "...".into(),
            "....pdf".into(),
            format!("{}.pdf", "n".repeat(300)),
            format!("{}.pdf", "\u{fc}".repeat(300)),
            format!("{}deep.md", "folder/".repeat(60)),
        ]
    }

    #[test]
    fn any_document_path_gives_a_legal_key() {
        for path in awkward_paths() {
            assert_legal_key(&document_path_key(Path::new(&path)));
        }
    }

    #[test]
    fn a_fixed_document_key_is_readable_and_pinned() {
        for (path, key) in [
            ("notes/My File.pdf", "notes_My_File__c455e3f3833c0ab6"),
            ("M\u{fc}nchen & co.md", "M_nchen___co__b3a2cb44ee3a84ef"),
            ("v2.pdf", "v2__8f1c867a8830adfb"),
        ] {
            assert_eq!(document_path_key(Path::new(path)), key, "{path}");
        }
        // The file's own name is at the end of a path, so that end is kept.
        let long = document_path_key(Path::new(&format!("{}report.md", "folder/".repeat(60))));
        assert!(long.contains("folder_report__"), "{long}");
    }

    #[test]
    fn paths_that_differ_only_in_what_the_rule_replaces_keep_two_keys() {
        for (a, b) in [
            ("My File.pdf", "My_File.pdf"),
            ("My File.pdf", "My&File.pdf"),
            ("My File.pdf", "My File.md"),
            ("My File v1.pdf", "My File v2.pdf"),
            ("a b/c.md", "a b_c.md"),
            ("\u{fc}.md", "\u{f6}.md"),
            ("v1.pdf", "v2.pdf"),
        ] {
            assert_ne!(
                document_path_key(Path::new(a)),
                document_path_key(Path::new(b)),
                "{a} and {b}"
            );
        }
        let long = "n".repeat(300);
        assert_ne!(
            document_path_key(Path::new(&format!("a{long}.md"))),
            document_path_key(Path::new(&format!("b{long}.md")))
        );
        let distinct: std::collections::HashSet<_> = awkward_paths()
            .iter()
            .map(|p| document_path_key(Path::new(p)))
            .collect();
        // "..." and "....pdf" were legal before and shared no key either.
        assert_eq!(distinct.len(), awkward_paths().len());
    }

    /// Two names that are not UTF-8 look alike once decoded, so the digest is
    /// taken over the bytes.
    #[cfg(unix)]
    #[test]
    fn names_that_are_not_utf8_keep_two_keys() {
        use std::os::unix::ffi::OsStrExt;
        let key = |bytes: &[u8]| {
            let key = document_path_key(Path::new(std::ffi::OsStr::from_bytes(bytes)));
            assert_legal_key(&key);
            key
        };
        assert_ne!(key(b"a\xff.md"), key(b"a\xfe.md"));
    }

    #[test]
    fn a_document_key_that_was_legal_does_not_change() {
        // Literals taken from the rule before s38, so the oracle is pinned too.
        for (path, key) in [
            ("README.md", "README"),
            ("docs/daemon-protocol.md", "docs_daemon-protocol"),
            ("deploy/systemd/README.md", "deploy_systemd_README"),
            ("papers/2501.12345v2.pdf", "papers_2501_12345"),
            ("2501.12345.pdf", "2501_12345"),
            ("archive.tar.gz", "archive_tar"),
            ("notes/v2/plan.v3.md", "notes_v2_plan_"),
            ("notes/v2.md", "notes_"),
            (".hidden", "_hidden"),
            ("Makefile", "Makefile"),
            ("report(final).docx", "report(final)"),
            ("a+b,c=d;e$f!g*h'i%j@k:l.txt", "a+b,c=d;e$f!g*h'i%j@k:l"),
            ("....pdf", "___"),
        ] {
            assert_eq!(document_path_key_before_s38(path), key, "oracle: {path}");
            assert_eq!(document_path_key(Path::new(path)), key, "{path}");
        }
    }

    /// 244 bytes is the longest key a stored document can have: a picture with
    /// no text, whose longest key is `{key}_fig_0_emb`. From 245 up nothing was
    /// ever stored, so those are fixed, and every key they lead to fits.
    #[test]
    fn an_old_key_is_kept_exactly_while_a_document_could_be_stored_under_it() {
        let shortest_longest = |key: &str| figure_embedding_key(&figure_key(key, 0)).len();
        let kept = "n".repeat(244);
        assert_eq!(shortest_longest(&kept), 254);
        assert_eq!(document_path_key(Path::new(&format!("{kept}.md"))), kept);

        for length in [245, 254, 255] {
            let old = "n".repeat(length);
            assert!(shortest_longest(&old) > 254);
            let key = document_path_key(Path::new(&format!("{old}.md")));
            assert_ne!(key, old, "{length}");
            let chunk = chunk_key(&key, usize::MAX);
            let figure = figure_key(&key, usize::MAX);
            for derived in [
                embedding_key(&chunk),
                figure_embedding_key(&figure),
                chunk,
                figure,
                key,
            ] {
                assert_legal_key(&derived);
            }
        }
    }

    /// Random paths from an alphabet that is mostly legal: wherever the rule
    /// before s38 gave a key a document could be stored under, the new one gives the same bytes, and
    /// everywhere else it gives a legal one.
    #[test]
    fn generated_paths_keep_every_key_that_was_legal() {
        const LEGAL: &[u8] = b"abcXYZ0123456789vvv__--..//:@()+,=;$!*'%";
        // A fixed linear congruential generator, so a failure repeats.
        let mut state: u64 = 38;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % bound
        };
        let (mut kept, mut fixed) = (0, 0);
        for round in 0..20_000 {
            let length = 1 + next(if round % 10 == 0 { 400 } else { 40 });
            let mut path: String = (0..length)
                .map(|_| char::from(LEGAL[next(LEGAL.len())]))
                .collect();
            if round % 4 == 0 {
                path.push([' ', '&', '#', '\u{e9}'][next(4)]);
            }
            path.push_str([".md", ".pdf", "", "v2.pdf"][next(4)]);
            let before = document_path_key_before_s38(&path);
            let now = document_path_key(Path::new(&path));
            assert_legal_key(&now);
            let was_kept = (1..=244).contains(&before.len())
                && before
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "_-:.@()+,=;$!*'%".contains(c));
            if was_kept {
                assert_eq!(now, before, "{path:?}");
                kept += 1;
            } else {
                assert_ne!(now, before, "{path:?}");
                fixed += 1;
            }
        }
        assert!(kept > 5_000 && fixed > 1_000, "kept {kept}, fixed {fixed}");
    }

    #[test]
    fn every_key_built_from_a_fixed_document_key_is_legal() {
        for path in awkward_paths() {
            let before = document_path_key_before_s38(&path);
            let key = document_path_key(Path::new(&path));
            if key == before {
                continue;
            }
            let chunk = chunk_key(&key, usize::MAX);
            let figure = figure_key(&key, usize::MAX);
            for derived in [
                embedding_key(&chunk),
                figure_embedding_key(&figure),
                chunk,
                figure,
            ] {
                assert_legal_key(&derived);
            }
        }
        // The budget is used in full: the longest path gives the longest key.
        let key = document_path_key(Path::new(&"n/".repeat(1000)));
        assert_eq!(embedding_key(&chunk_key(&key, usize::MAX)).len(), 254);
    }

    /// The pipeline and every lookup take the key as text; reading it again as
    /// a raw identifier must not move it.
    #[test]
    fn a_fixed_document_key_survives_normalization() {
        for path in awkward_paths() {
            let key = document_path_key(Path::new(&path));
            assert_eq!(normalize_document_key(&key), key, "{path}");
        }
    }

    #[test]
    fn test_strip_version() {
        // Dotted identifiers with trailing version
        assert_eq!(strip_version("2501.12345v1"), "2501.12345");
        assert_eq!(strip_version("2501.12345v12"), "2501.12345");
        assert_eq!(strip_version("2501.12345"), "2501.12345");
        // Function is generic over any `v\d+` suffix
        assert_eq!(strip_version("libfoo-1.0v3"), "libfoo-1.0");
        assert_eq!(strip_version("libfoo-1.0"), "libfoo-1.0");
        // version-like substring NOT at the end is left alone
        assert_eq!(strip_version("v2_doc.key"), "v2_doc.key");
    }

    #[test]
    fn test_chunk_key() {
        assert_eq!(chunk_key("doc_key", 0), "doc_key_chunk_0");
        assert_eq!(chunk_key("2501_12345", 3), "2501_12345_chunk_3");
    }

    #[test]
    fn test_figure_keys() {
        assert_eq!(figure_key("doc", 0), "doc_fig_0");
        assert_eq!(figure_key("2501_12345", 4), "2501_12345_fig_4");
        assert_eq!(figure_embedding_key("doc_fig_0"), "doc_fig_0_emb");
    }

    #[test]
    fn test_embedding_key() {
        assert_eq!(embedding_key("doc_chunk_0"), "doc_chunk_0_emb");
        assert_eq!(
            embedding_key("2501_12345_chunk_3"),
            "2501_12345_chunk_3_emb"
        );
    }

    #[test]
    fn test_file_key() {
        let key = file_key("core/models.py");
        assert!(key.starts_with("f2_core_models_py__"));
        assert_eq!(key, scoped_file_key("", "core/models.py"));
        assert_ne!(file_key("a/b.py"), file_key("a_b.py"));
        assert_ne!(file_key("a.b.py"), file_key("a_b.py"));
        assert_ne!(
            scoped_file_key("/one", "src/main.py"),
            scoped_file_key("/two", "src/main.py")
        );
        assert_ne!(scoped_file_key("a", "bc"), scoped_file_key("ab", "c"));
        assert_eq!(legacy_file_key("core/models.py"), "core_models_py");
    }

    #[test]
    fn file_identity_handles_unicode_and_long_paths_with_legal_bounded_keys() {
        let paths = [
            "src/λ.py".to_string(),
            "src/_.py".into(),
            "a/".repeat(1000),
            "b/".repeat(1000),
        ];
        let mut distinct = std::collections::HashSet::new();
        for path in paths {
            let key = scoped_file_key("/root/δ", &path);
            assert!(key.len() <= 101);
            assert!(key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'));
            assert!(distinct.insert(key.clone()));
            assert!(embedding_key(&chunk_key(&key, usize::MAX)).len() <= 254);
            assert!(symbol_key(&key, &"λ".repeat(1000), 10).len() <= 254);
        }
    }

    #[test]
    fn test_symbol_key() {
        let key = symbol_key("src_lib_rs", "Config::new", 12);
        assert!(key.starts_with("src_lib_rs__Config__new__"), "key: {key}");
        // Hash suffix is 8 hex chars.
        let suffix = key.strip_prefix("src_lib_rs__Config__new__").unwrap();
        assert_eq!(suffix.len(), 8, "hash suffix: {suffix}");

        let key2 = symbol_key("src_lib_rs", "Display for Config", 5);
        assert!(
            key2.starts_with("src_lib_rs__Display_for_Config__"),
            "key: {key2}"
        );

        let key3 = symbol_key("src_lib_rs", "Vec<String>", 1);
        assert!(key3.starts_with("src_lib_rs__Vec_String___"), "key: {key3}");
    }

    #[test]
    fn test_symbol_key_deterministic() {
        // Same input (including line) → same key.
        let a = symbol_key("src_lib_rs", "Config::new", 12);
        let b = symbol_key("src_lib_rs", "Config::new", 12);
        assert_eq!(a, b);
    }

    #[test]
    fn test_symbol_key_line_disambiguates() {
        // #148: two impl methods in sibling inline modules collapse to the same
        // qualified name (`Cfg::build`) but sit at different definition lines.
        // The line must make their keys distinct so neither overwrites the
        // other on insert.
        let a = symbol_key("src_lib_rs", "Cfg::build", 19);
        let b = symbol_key("src_lib_rs", "Cfg::build", 26);
        assert_ne!(a, b, "same qualified name, different line must not collide");
        // The readable prefix is identical; only the hash suffix differs.
        assert!(a.starts_with("src_lib_rs__Cfg__build__"));
        assert!(b.starts_with("src_lib_rs__Cfg__build__"));
        // Same line → same key (so syn and RA still agree on the same symbol).
        assert_eq!(a, symbol_key("src_lib_rs", "Cfg::build", 19));
    }

    #[test]
    fn test_edge_key_deterministic() {
        let a = edge_key("src_lib_rs__Config__abc", "defines", "src_lib_rs__new__def");
        let b = edge_key("src_lib_rs__Config__abc", "defines", "src_lib_rs__new__def");
        assert_eq!(a, b);
    }

    #[test]
    fn test_edge_key_no_collision() {
        let a = edge_key("src_lib_rs__Config__abc", "defines", "src_lib_rs__new__def");
        let b = edge_key("src_lib_rs__Config__abc", "calls", "src_lib_rs__new__def");
        assert_ne!(a, b, "different edge kinds should produce different keys");
    }

    #[test]
    fn test_symbol_key_no_collision() {
        // Different qualified names → different keys even if readable prefix matches.
        let a = symbol_key("src_lib_rs", "Vec<T>", 1);
        let b = symbol_key("src_lib_rs", "Vec_T_", 1);
        assert_ne!(a, b, "should not collide: a={a}, b={b}");
    }

    #[test]
    fn test_symbol_key_sanitizes_arango_illegal_chars() {
        // #180: rust-analyzer qualified names from generic/impl-heavy code
        // carry characters ArangoDB rejects in `_key` — `&` (references),
        // `[ ]` (slices/arrays), `#` (closure disambiguators), `{ }`.
        // Every one must be sanitized or the atomic import 400s (error 1221).
        for qname in [
            "Module for &Tensor",
            "Index<usize> for [f32]",
            "<&T as Iterator>::next",
            "outer::{closure#0}",
            "impl Deref for Box<[u8; 32]>",
            "unicode_τ::λ",
        ] {
            let key = symbol_key("src_lib_rs", qname, 1);
            for c in key.chars() {
                assert!(
                    is_key_char(c),
                    "illegal char {c:?} in key {key:?} for qualified name {qname:?}"
                );
            }
        }
    }

    #[test]
    fn test_symbol_key_previously_storable_keys_unchanged() {
        // The #180 sanitizer must not move any key that was storable before it:
        // stored graphs address symbols by `_key`, so a changed derivation
        // orphans existing documents. Pin the exact pre-#180 outputs.
        assert!(
            symbol_key("src_lib_rs", "Config::new", 12).starts_with("src_lib_rs__Config__new__")
        );
        assert!(
            symbol_key("src_go", "pkg.Type.Method", 3).starts_with("src_go__pkg.Type.Method__"),
            "gopls dotted names passed through before #180 and must still"
        );
        assert!(
            symbol_key("src_lib_rs", "Vec<String>", 1).starts_with("src_lib_rs__Vec_String___"),
            "chars in the historical denylist must sanitize exactly as before"
        );
    }

    #[test]
    fn test_symbol_key_respects_arango_length_limit() {
        // ArangoDB caps `_key` at 254 bytes; a monster generic qualified name
        // must truncate the readable prefix, not produce an illegal key.
        let long_name = format!("Module for {}", "Wrapper<".repeat(60));
        let key = symbol_key("crates_weaver-spu_src_forward_rs", &long_name, 7);
        assert!(key.len() <= 254, "key too long: {} bytes", key.len());

        // Uniqueness must survive truncation: two long names sharing a 254-byte
        // prefix still differ via the hash suffix.
        let a = symbol_key("f", &format!("{}A", "x".repeat(400)), 1);
        let b = symbol_key("f", &format!("{}B", "x".repeat(400)), 1);
        assert_ne!(a, b, "hash suffix must disambiguate truncated prefixes");
        assert!(a.ends_with(|c: char| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_symbol_key_overlong_file_key() {
        // A pathologically deep path can push file_key alone past the 254-byte
        // budget; the key must still respect the cap, and two distinct overlong
        // file_keys sharing a truncated prefix must not collide (the full
        // file_key is folded into the hash in that case).
        let shared = "d".repeat(300);
        let a = symbol_key(&format!("{shared}_a_rs"), "Config::new", 1);
        let b = symbol_key(&format!("{shared}_b_rs"), "Config::new", 1);
        assert!(a.len() <= 254, "key too long: {} bytes", a.len());
        assert!(b.len() <= 254, "key too long: {} bytes", b.len());
        assert_ne!(a, b, "overlong file_keys must not collide after truncation");

        // Non-ASCII file_key must not panic on the boundary-safe cut.
        let unicode_fk = "π".repeat(200);
        let k = symbol_key(&unicode_fk, "Config::new", 1);
        assert!(k.len() <= 254);
    }
}

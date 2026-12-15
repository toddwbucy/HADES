//! Bounded handling of arXiv source archives (the "LaTeX archive path").
//!
//! Ports `services/extraction/latex_backend.py`. Archives are untrusted, so the
//! limits and path rules here are security boundaries: the gzip stream is
//! decompressed under a byte cap, every raw 512-byte tar header is scanned for
//! counts and metadata sizes *before* the `tar` crate sees the buffer, and members
//! are written by hand with `create_new` under a fresh temp dir. We never call
//! `Entry::unpack`, so a link member cannot be followed out of the directory.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Cursor, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use flate2::read::MultiGzDecoder;

const BLOCK: usize = 512;
const MIB: u64 = 1024 * 1024;

/// Resource limits for one archive. Defaults mirror the Python service.
#[derive(Debug, Clone)]
pub struct ArchiveLimits {
    /// Header count, metadata headers and rejected members included.
    pub members: usize,
    /// Sum of regular-file payload bytes.
    pub expanded_bytes: u64,
    /// Decompressed gzip stream, headers and padding included.
    pub stream_bytes: u64,
    /// One PAX/GNU extended header payload.
    pub header_bytes: u64,
    /// All extended header payloads together.
    pub metadata_bytes: u64,
    /// One source file, and a plain `.gz` decompressed.
    pub source_bytes: u64,
}

impl Default for ArchiveLimits {
    fn default() -> Self {
        Self {
            members: 500,
            expanded_bytes: 200 * MIB,
            stream_bytes: 200 * MIB + MIB,
            header_bytes: MIB,
            metadata_bytes: 4 * MIB,
            source_bytes: 200 * MIB,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveKind {
    Mets,
    Latex,
}

#[derive(thiserror::Error, Debug)]
pub enum ArchiveError {
    #[error("Archive expanded stream exceeds limit of {0} bytes")]
    StreamLimit(u64),
    #[error("Archive expanded size exceeds limit of {0} bytes")]
    ExpandedLimit(u64),
    #[error("Archive member count exceeds limit of {0}")]
    MemberLimit(usize),
    #[error("Archive contains duplicate source paths")]
    DuplicatePaths,
    #[error("Archive extended header exceeds byte limit")]
    HeaderLimit,
    #[error("Archive metadata exceeds byte limit")]
    MetadataLimit,
    #[error("Source expanded size exceeds limit of {0} bytes")]
    SourceLimit(u64),
    // Python's wording, which clients have seen; the parenthesis covers the
    // case Python did not have, several .tex files and no `\documentclass`.
    #[error("No .tex files found in archive (no main .tex file)")]
    NoMainTex,
    #[error("unsafe member path: {0}")]
    UnsafePath(String),
    #[error("malformed archive: {0}")]
    Malformed(String),
    #[error("archive I/O error: {0}")]
    Io(#[from] io::Error),
}

/// A source tree unpacked into a temp dir that is removed on drop.
#[derive(Debug)]
pub struct UnpackedSource {
    pub dir: tempfile::TempDir,
    pub main_tex: PathBuf,
}

/// Decompress every gzip member, refusing to grow past `cap` bytes.
fn gunzip(path: &Path, cap: u64) -> Result<Vec<u8>, ArchiveError> {
    let mut decoder = MultiGzDecoder::new(BufReader::new(File::open(path)?));
    let mut out = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = decoder.read(&mut chunk)?;
        if n == 0 {
            return Ok(out);
        }
        if out.len() as u64 + n as u64 > cap {
            return Err(ArchiveError::StreamLimit(cap));
        }
        out.extend_from_slice(&chunk[..n]);
    }
}

/// Decide whether a decompressed stream is a tar. Ustar or GNU magic at offset
/// 257 means tar: a bad checksum is then an error, never a fallback to plain
/// source (that would hand raw tar bytes to the converter). A `.tar.gz`/`.tgz`
/// name that carries no tar magic is refused too; only other names may be a
/// plain gzipped `.tex`.
fn detect_tar(path: &Path, buf: &[u8]) -> Result<bool, ArchiveError> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let named_tar = name.ends_with(".tar.gz") || name.ends_with(".tgz");
    // "ustar\0" (POSIX) and "ustar " (GNU) share the first five bytes.
    let has_magic = buf.len() >= BLOCK && &buf[257..262] == b"ustar";
    if !has_magic {
        return if named_tar {
            Err(ArchiveError::Malformed("not a tar archive".into()))
        } else {
            Ok(false)
        };
    }
    let block = &buf[..BLOCK];
    let stored = tar::Header::from_byte_slice(block).cksum().ok();
    let fields_as_spaces = |i: usize| (148..156).contains(&i);
    let unsigned: u32 = block
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            if fields_as_spaces(i) {
                32
            } else {
                u32::from(b)
            }
        })
        .sum();
    let signed: i64 = block
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            if fields_as_spaces(i) {
                32
            } else {
                i64::from(b as i8)
            }
        })
        .sum();
    // The tar crate accepts either sum, so detection must as well.
    if stored.is_some_and(|c| c == unsigned || i64::from(c) == signed) {
        Ok(true)
    } else {
        Err(ArchiveError::Malformed(
            "tar header checksum mismatch".into(),
        ))
    }
}

/// The `size=` record the tar crate would apply (same lenient parse as the
/// crate: any malformed record before it means no override).
fn pax_size(payload: &[u8]) -> Option<u64> {
    for ext in tar::PaxExtensions::new(payload) {
        let ext = ext.ok()?;
        if ext.key() == Ok("size") {
            return ext.value().ok()?.parse().ok();
        }
    }
    None
}

/// Walk raw headers and enforce member and metadata limits. This must run
/// before `tar::Archive` so a forged 1 GiB extended header fails here instead of
/// inside the crate's payload read.
///
/// The stride mirrors tar 0.4.47 exactly, because any disagreement hides
/// headers from these limits. Mirrored: a PAX `size=` record from an `x` header
/// overrides the ustar size of the next header the crate treats as a member,
/// and only `x`, `g`, `L` and `K` are exempt from that override (they keep
/// their own size). Refused outright, since arXiv sources never need them and
/// the crate handles them in ways we do not model: GNU sparse (`S`, extension
/// blocks outside `size`), Solaris `X` (the crate treats it as an ordinary
/// member, so it consumes a pending PAX size), and any header without
/// ustar/GNU magic (read as pre-ustar, ignoring extensions). Anything
/// truncated or out of range fails closed. Returns the offset of every header seen so the entry loop can
/// verify the crate never yields a header the scan did not.
fn prescan(buf: &[u8], limits: &ArchiveLimits) -> Result<HashSet<u64>, ArchiveError> {
    let malformed = |m: &str| ArchiveError::Malformed(m.into());
    let mut positions = HashSet::new();
    let mut offset = 0usize;
    let mut count = 0usize;
    let mut metadata = 0u64;
    let mut pending_pax_size: Option<u64> = None;
    while offset < buf.len() {
        if offset + BLOCK > buf.len() {
            return Err(malformed("truncated tar header"));
        }
        let block = &buf[offset..offset + BLOCK];
        if block.iter().all(|&b| b == 0) {
            break;
        }
        count += 1;
        if count > limits.members {
            return Err(ArchiveError::MemberLimit(limits.members));
        }
        positions.insert(offset as u64);
        let header = tar::Header::from_byte_slice(block);
        if header.as_gnu().is_none() && header.as_ustar().is_none() {
            return Err(malformed("tar header without ustar or GNU magic"));
        }
        let flag = block[156];
        if flag == b'S' {
            return Err(malformed("GNU sparse members are not supported"));
        }
        let header_size = header
            .entry_size()
            .map_err(|e| ArchiveError::Malformed(e.to_string()))?;
        // x PAX, g global PAX, X Solaris PAX, L GNU long name, K GNU long link.
        let is_extension = matches!(flag, b'x' | b'g' | b'X' | b'L' | b'K');
        if is_extension {
            // Size limits apply to X as well, so a forged one reports the limit.
            if header_size > limits.header_bytes {
                return Err(ArchiveError::HeaderLimit);
            }
            metadata = metadata.saturating_add(header_size);
            if metadata > limits.metadata_bytes {
                return Err(ArchiveError::MetadataLimit);
            }
        }
        if flag == b'X' {
            return Err(malformed("Solaris X extended headers are not supported"));
        }
        // Exactly x, g, L and K keep their own size; every other header takes
        // (and clears) a pending PAX size, as in the crate.
        let stride_size = if is_extension {
            header_size
        } else {
            pending_pax_size.take().unwrap_or(header_size)
        };
        let data_start = offset as u64 + BLOCK as u64;
        let next = stride_size
            .div_ceil(BLOCK as u64)
            .checked_mul(BLOCK as u64)
            .and_then(|padded| data_start.checked_add(padded))
            .ok_or_else(|| malformed("tar member size overflow"))?;
        // The last member may omit padding only if nothing follows; require the
        // payload itself to be present.
        if data_start.saturating_add(stride_size) > buf.len() as u64 {
            return Err(malformed("truncated tar member"));
        }
        if flag == b'x' {
            if pending_pax_size.is_some() {
                return Err(malformed("two pax extensions describe one member"));
            }
            let start = data_start as usize;
            pending_pax_size = pax_size(&buf[start..start + header_size as usize]);
        } else if flag == b'g' && pending_pax_size.is_some() {
            return Err(malformed("pax global header between extension and member"));
        }
        offset = usize::try_from(next).map_err(|_| malformed("tar offset overflow"))?;
        // Padding after the final member may be absent in sloppy archives.
        offset = offset.min(buf.len());
    }
    Ok(positions)
}

/// Defense in depth: every entry the crate yields must start at a header the
/// prescan walked, and the yielded count stays inside the member limit.
fn check_entry(
    entry_pos: u64,
    yielded: &mut usize,
    positions: &HashSet<u64>,
    limits: &ArchiveLimits,
) -> Result<(), ArchiveError> {
    *yielded += 1;
    if *yielded > limits.members {
        return Err(ArchiveError::MemberLimit(limits.members));
    }
    if !positions.contains(&entry_pos) {
        return Err(ArchiveError::Malformed(
            "tar entry at an offset the header scan did not see".into(),
        ));
    }
    Ok(())
}

/// Normalize a member path to a relative path of plain components. `..`,
/// absolute and prefixed paths are unsafe; `.` is dropped so `./a` equals `a`.
fn safe_relative(path: &Path) -> Result<PathBuf, ArchiveError> {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            _ => return Err(ArchiveError::UnsafePath(path.display().to_string())),
        }
    }
    if out.as_os_str().is_empty() {
        return Err(ArchiveError::UnsafePath(path.display().to_string()));
    }
    Ok(out)
}

fn write_new(root: &Path, rel: &Path, data: &[u8]) -> Result<(), ArchiveError> {
    let dest = root.join(rel);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(dest)?;
    file.write_all(data)?;
    Ok(())
}

/// Classify an archive without writing anything. A bounded member listing with
/// both page images (`tif`/`tiff`) and OCR output (`hocr`/`html`) is METS;
/// everything else, including a plain gzip that is not a tar, is LaTeX.
pub fn probe(path: &Path, limits: &ArchiveLimits) -> Result<ArchiveKind, ArchiveError> {
    let buf = gunzip(path, limits.stream_bytes)?;
    if !detect_tar(path, &buf)? {
        return Ok(ArchiveKind::Latex);
    }
    let positions = prescan(&buf, limits)?;
    let (mut images, mut ocr) = (false, false);
    let mut yielded = 0usize;
    let mut archive = tar::Archive::new(Cursor::new(buf.as_slice()));
    for entry in archive.entries()? {
        let entry = entry?;
        check_entry(
            entry.raw_header_position(),
            &mut yielded,
            &positions,
            limits,
        )?;
        let name = entry.path()?.to_string_lossy().to_ascii_lowercase();
        let ext = name.rsplit('.').next().unwrap_or("");
        images |= matches!(ext, "tif" | "tiff");
        ocr |= matches!(ext, "hocr" | "html");
    }
    Ok(if images && ocr {
        ArchiveKind::Mets
    } else {
        ArchiveKind::Latex
    })
}

/// Unpack the TeX sources of a `.tar.gz` (or a lone `.gz`) into a temp dir.
pub fn unpack_latex(path: &Path, limits: &ArchiveLimits) -> Result<UnpackedSource, ArchiveError> {
    let buf = gunzip(path, limits.stream_bytes)?;
    // 0700 set explicitly: tempfile's default is 0777 less the umask, which
    // under the unit (0007) leaves the caller's source readable by the group.
    let dir = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()?;

    if !detect_tar(path, &buf)? {
        if buf.len() as u64 > limits.source_bytes {
            return Err(ArchiveError::SourceLimit(limits.source_bytes));
        }
        write_new(dir.path(), Path::new("main.tex"), &buf)?;
        let main_tex = dir.path().join("main.tex");
        return Ok(UnpackedSource { dir, main_tex });
    }

    let positions = prescan(&buf, limits)?;
    let mut yielded = 0usize;
    // (relative path, has \documentclass) for each .tex written.
    let mut tex_files: Vec<(PathBuf, bool)> = Vec::new();
    let mut seen = HashSet::new();
    let mut total = 0u64;
    let mut archive = tar::Archive::new(Cursor::new(buf.as_slice()));
    for entry in archive.entries()? {
        let mut entry = entry?;
        check_entry(
            entry.raw_header_position(),
            &mut yielded,
            &positions,
            limits,
        )?;
        // Directories, links and special files are skipped (never created or
        // followed); they were already counted by the prescan.
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let raw = entry.path()?.into_owned();
        let Ok(rel) = safe_relative(&raw) else {
            // Skipped, not refused, as Python's backend skipped it: the rest
            // of the source still converts. The name is the caller's archive
            // data, so it stays out of the log.
            tracing::warn!("skipping an archive member with an unsafe path");
            continue;
        };
        if !seen.insert(rel.clone()) {
            return Err(ArchiveError::DuplicatePaths);
        }
        let size = entry.size();
        total = total.saturating_add(size);
        if total > limits.expanded_bytes {
            return Err(ArchiveError::ExpandedLimit(limits.expanded_bytes));
        }
        let is_tex = rel.extension().is_some_and(|e| e == "tex");
        if is_tex && size > limits.source_bytes {
            return Err(ArchiveError::SourceLimit(limits.source_bytes));
        }
        let mut data = Vec::new();
        entry.read_to_end(&mut data)?;
        write_new(dir.path(), &rel, &data)?;
        if is_tex {
            let has_class = data.windows(14).any(|w| w == b"\\documentclass");
            tex_files.push((rel, has_class));
        }
    }

    let main = pick_main(&tex_files).ok_or(ArchiveError::NoMainTex)?;
    let main_tex = dir.path().join(main);
    Ok(UnpackedSource { dir, main_tex })
}

/// Prefer files with `\documentclass`. Several candidates are ambiguous, so the
/// shortest relative path wins (a top-level `paper.tex` beats `sub/paper.tex`),
/// then the lexicographically first, which keeps the choice deterministic. With
/// no `\documentclass` at all, a lone `.tex` is accepted.
fn pick_main(tex_files: &[(PathBuf, bool)]) -> Option<&Path> {
    let key = |p: &&PathBuf| (p.as_os_str().len(), p.to_path_buf());
    let with_class = tex_files.iter().filter(|(_, c)| *c).map(|(p, _)| p);
    if let Some(best) = with_class.min_by_key(key) {
        return Some(best);
    }
    match tex_files {
        [(only, _)] => Some(only),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    fn gz(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    /// One raw ustar header. The name is written as bytes because the `tar`
    /// builder refuses `..` and `./` names, which are exactly what we test.
    fn header(name: &str, typeflag: u8, size: u64) -> [u8; BLOCK] {
        // GNU headers, so the tar crate really applies x/L/K extensions.
        let mut h = tar::Header::new_gnu();
        h.as_gnu_mut().unwrap().name[..name.len()].copy_from_slice(name.as_bytes());
        h.set_size(size);
        h.set_mode(0o644);
        let mut block = [0u8; BLOCK];
        block.copy_from_slice(h.as_bytes());
        block[156] = typeflag;
        let mut tmp = tar::Header::from_byte_slice(&block).clone();
        tmp.set_cksum();
        block.copy_from_slice(tmp.as_bytes());
        block
    }

    fn append(out: &mut Vec<u8>, name: &str, typeflag: u8, data: &[u8]) {
        out.extend_from_slice(&header(name, typeflag, data.len() as u64));
        out.extend_from_slice(data);
        out.resize(out.len().next_multiple_of(BLOCK), 0);
    }

    fn tar_bytes(members: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, data) in members {
            append(&mut out, name, b'0', data);
        }
        out.extend_from_slice(&[0u8; 2 * BLOCK]);
        out
    }

    fn write_gz(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, gz(data)).unwrap();
        path
    }

    fn err_of(r: Result<UnpackedSource, ArchiveError>) -> String {
        r.expect_err("expected failure").to_string()
    }

    #[test]
    fn source_byte_limit_is_checked_before_decode() {
        let tmp = tempfile::tempdir().unwrap();
        let limits = ArchiveLimits {
            source_bytes: 10,
            ..Default::default()
        };
        let plain = write_gz(tmp.path(), "a.tex.gz", &[b'x'; 11]);
        assert!(
            err_of(unpack_latex(&plain, &limits)).contains("Source expanded size exceeds limit")
        );
        let tarball = write_gz(
            tmp.path(),
            "a.tar.gz",
            &tar_bytes(&[("main.tex", &[b'x'; 11])]),
        );
        assert!(
            err_of(unpack_latex(&tarball, &limits)).contains("Source expanded size exceeds limit")
        );
        // Exactly at the limit is accepted.
        let ok = write_gz(tmp.path(), "ok.tex.gz", &[b'x'; 10]);
        assert!(unpack_latex(&ok, &limits).is_ok());
    }

    #[test]
    fn member_limit_counts_rejected_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_gz(
            tmp.path(),
            "a.tar.gz",
            &tar_bytes(&[
                ("../x.tex", b"x"),
                ("good.tex", b"valid"),
                ("extra.tex", b"x"),
            ]),
        );
        let limits = ArchiveLimits {
            members: 2,
            ..Default::default()
        };
        assert!(err_of(unpack_latex(&path, &limits)).contains("member count exceeds limit"));
    }

    #[test]
    fn expanded_stream_limit_precedes_tar_parsing() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_gz(tmp.path(), "a.tar.gz", &vec![b'x'; 4096]);
        let limits = ArchiveLimits {
            stream_bytes: 1024,
            ..Default::default()
        };
        assert!(err_of(unpack_latex(&path, &limits)).contains("expanded stream exceeds limit"));
        assert!(
            probe(&path, &limits)
                .unwrap_err()
                .to_string()
                .contains("expanded stream exceeds limit")
        );
    }

    #[test]
    fn payload_budget_and_safe_extraction() {
        let tmp = tempfile::tempdir().unwrap();
        let sandbox = tmp.path().join("sandbox");
        fs::create_dir(&sandbox).unwrap();
        let path = write_gz(
            &sandbox,
            "a.tar.gz",
            &tar_bytes(&[
                ("nested/main.tex", b"hello world"),
                ("../outside.tex", b"bad"),
            ]),
        );
        let unpacked = unpack_latex(&path, &ArchiveLimits::default()).unwrap();
        assert!(unpacked.main_tex.ends_with("nested/main.tex"));
        assert_eq!(fs::read(&unpacked.main_tex).unwrap(), b"hello world");
        let parent = unpacked.dir.path().parent().unwrap();
        assert!(!parent.join("outside.tex").exists());
        assert!(!sandbox.join("outside.tex").exists());
        assert!(!unpacked.dir.path().join("outside.tex").exists());

        let limits = ArchiveLimits {
            expanded_bytes: 10,
            ..Default::default()
        };
        assert!(err_of(unpack_latex(&path, &limits)).contains("expanded size exceeds limit"));
    }

    #[test]
    fn links_and_absolute_paths_are_skipped_not_followed() {
        let tmp = tempfile::tempdir().unwrap();
        let mut raw = Vec::new();
        append(&mut raw, "link", b'2', b""); // symlink
        append(&mut raw, "hard", b'1', b""); // hard link
        append(&mut raw, "/etc/evil.tex", b'0', b"x");
        append(&mut raw, "main.tex", b'0', b"\\documentclass{article}");
        raw.extend_from_slice(&[0u8; 2 * BLOCK]);
        let path = write_gz(tmp.path(), "a.tar.gz", &raw);
        let unpacked = unpack_latex(&path, &ArchiveLimits::default()).unwrap();
        assert!(unpacked.main_tex.ends_with("main.tex"));
        assert!(!unpacked.dir.path().join("link").exists());
        assert!(!unpacked.dir.path().join("hard").exists());
        assert!(!unpacked.dir.path().join("etc").exists());
    }

    /// The unpacked source is the caller's document; no other user may list
    /// or read it, whatever the process umask.
    #[test]
    fn unpack_dir_is_private() {
        let tmp = tempfile::tempdir().unwrap();
        let mut raw = Vec::new();
        append(&mut raw, "main.tex", b'0', b"\\documentclass{article}");
        raw.extend_from_slice(&[0u8; 2 * BLOCK]);
        let path = write_gz(tmp.path(), "a.tar.gz", &raw);
        let unpacked = unpack_latex(&path, &ArchiveLimits::default()).unwrap();
        let mode = fs::metadata(unpacked.dir.path())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    #[test]
    fn concatenated_gzip_members_share_source_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("a.tex.gz");
        let mut bytes = gz(&[b'x'; 8]);
        bytes.extend(gz(&[b'y'; 9]));
        fs::write(&path, bytes).unwrap();
        let limits = ArchiveLimits {
            source_bytes: 16,
            ..Default::default()
        };
        assert!(err_of(unpack_latex(&path, &limits)).contains("expanded size exceeds limit"));
    }

    #[test]
    fn duplicate_normalized_paths_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_gz(
            tmp.path(),
            "a.tar.gz",
            &tar_bytes(&[("main.tex", b"first"), ("./main.tex", b"second")]),
        );
        assert!(
            err_of(unpack_latex(&path, &ArchiveLimits::default()))
                .contains("duplicate source paths")
        );
    }

    #[test]
    fn forged_extended_header_rejected_before_payload_read() {
        let tmp = tempfile::tempdir().unwrap();
        for flag in *b"xgXLK" {
            let forged = header("metadata", flag, 1 << 30);
            let path = write_gz(tmp.path(), "forged.tar.gz", &forged);
            let msg = err_of(unpack_latex(&path, &ArchiveLimits::default()));
            assert!(
                msg.contains("extended header exceeds byte limit"),
                "{}: {msg}",
                flag as char
            );
            assert!(probe(&path, &ArchiveLimits::default()).is_err());
        }
    }

    #[test]
    fn pax_metadata_has_aggregate_budget() {
        let tmp = tempfile::tempdir().unwrap();
        let mut raw = Vec::new();
        for _ in 0..5 {
            append(&mut raw, "pax", b'x', &vec![0u8; MIB as usize]);
        }
        raw.extend_from_slice(&[0u8; 2 * BLOCK]);
        let path = write_gz(tmp.path(), "pax.tar.gz", &raw);
        let msg = err_of(unpack_latex(&path, &ArchiveLimits::default()));
        assert!(msg.contains("metadata exceeds byte limit"), "{msg}");
    }

    #[test]
    fn main_tex_prefers_documentclass() {
        let tmp = tempfile::tempdir().unwrap();
        let path = write_gz(
            tmp.path(),
            "a.tar.gz",
            &tar_bytes(&[
                ("a.tex", b"just text"),
                ("paper.tex", b"\\documentclass{article}"),
                ("sub/zz.tex", b"\\documentclass{article}"),
            ]),
        );
        let unpacked = unpack_latex(&path, &ArchiveLimits::default()).unwrap();
        assert!(unpacked.main_tex.ends_with("paper.tex"));
    }

    #[test]
    fn lone_tex_without_documentclass_is_main_and_several_are_not() {
        let tmp = tempfile::tempdir().unwrap();
        let one = write_gz(tmp.path(), "one.tar.gz", &tar_bytes(&[("only.tex", b"x")]));
        assert!(
            unpack_latex(&one, &ArchiveLimits::default())
                .unwrap()
                .main_tex
                .ends_with("only.tex")
        );
        let two = write_gz(
            tmp.path(),
            "two.tar.gz",
            &tar_bytes(&[("a.tex", b"x"), ("b.tex", b"y")]),
        );
        assert!(
            err_of(unpack_latex(&two, &ArchiveLimits::default()))
                .contains("No .tex files found in archive")
        );
    }

    /// Ten members (first one carries a documentclass) laid out back to back.
    fn hidden_region() -> Vec<u8> {
        let mut hidden = Vec::new();
        for i in 0..10 {
            let body: &[u8] = if i == 0 {
                b"\\documentclass{article}"
            } else {
                b""
            };
            append(&mut hidden, &format!("f{i}.tex"), b'0', body);
        }
        hidden.extend_from_slice(&[0u8; 2 * BLOCK]);
        hidden
    }

    #[test]
    fn pax_size_override_cannot_hide_members() {
        let tmp = tempfile::tempdir().unwrap();
        let hidden = hidden_region();
        let mut raw = Vec::new();
        // PAX size=0 tells the tar crate the cover member is empty, so it walks
        // into the region the ustar size says is payload.
        append(&mut raw, "pax", b'x', b"9 size=0\n");
        raw.extend_from_slice(&header("cover.tex", b'0', hidden.len() as u64));
        raw.extend_from_slice(&hidden);
        raw.extend_from_slice(&[0u8; 2 * BLOCK]);
        let path = write_gz(tmp.path(), "a.tar.gz", &raw);
        let limits = ArchiveLimits {
            members: 2,
            ..Default::default()
        };
        assert!(err_of(unpack_latex(&path, &limits)).contains("member count exceeds limit"));
        assert!(probe(&path, &limits).is_err());
        // With room for every header the crate's view is the one that counts.
        let roomy = ArchiveLimits {
            members: 100,
            ..Default::default()
        };
        let unpacked = unpack_latex(&path, &roomy).unwrap();
        assert!(unpacked.main_tex.ends_with("f0.tex"));
    }

    #[test]
    fn gnu_sparse_extension_cannot_hide_members() {
        let tmp = tempfile::tempdir().unwrap();
        let mut sparse = header("sp", b'S', 0);
        let mut h = tar::Header::from_byte_slice(&sparse).clone();
        let gnu = h.as_gnu_mut().unwrap();
        gnu.isextended[0] = 1;
        gnu.realsize = *b"00000000000\0";
        h.set_cksum();
        sparse.copy_from_slice(h.as_bytes());
        let mut raw = sparse.to_vec();
        raw.extend_from_slice(&[0u8; BLOCK]); // extension block, not end-of-archive
        raw.extend_from_slice(&hidden_region());
        let path = write_gz(tmp.path(), "b.tar.gz", &raw);
        let limits = ArchiveLimits {
            members: 2,
            ..Default::default()
        };
        assert!(unpack_latex(&path, &limits).is_err());
        assert!(unpack_latex(&path, &ArchiveLimits::default()).is_err());
        assert!(probe(&path, &limits).is_err());
    }

    #[test]
    fn solaris_x_header_is_refused() {
        // x(size=512), X, m.tex, a K header of 4 MiB + 512 the crate would read
        // but a prescan that exempts X would never see, then a 4 MiB member.
        let tmp = tempfile::tempdir().unwrap();
        let n = 4 * MIB as usize;
        let mut raw = Vec::new();
        append(&mut raw, "pax", b'x', b"12 size=512\n");
        raw.extend_from_slice(&header("solaris", b'X', 0));
        raw.extend_from_slice(&header("m.tex", b'0', 0));
        raw.extend_from_slice(&header("././@LongLink", b'K', (BLOCK + n) as u64));
        raw.extend_from_slice(&header("b.bin", b'0', n as u64));
        raw.extend(std::iter::repeat_n(b'a', n));
        append(&mut raw, "main.tex", b'0', b"\\documentclass{article}");
        raw.extend_from_slice(&[0u8; 2 * BLOCK]);
        let path = write_gz(tmp.path(), "x.tar.gz", &raw);
        assert!(unpack_latex(&path, &ArchiveLimits::default()).is_err());
        assert!(probe(&path, &ArchiveLimits::default()).is_err());
    }

    #[test]
    fn truncated_member_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let mut raw = header("a.tex", b'0', 4096).to_vec();
        raw.extend_from_slice(&[b'x'; 512]);
        let path = write_gz(tmp.path(), "t.tar.gz", &raw);
        assert!(unpack_latex(&path, &ArchiveLimits::default()).is_err());
    }

    #[test]
    fn corrupt_tarball_is_refused_not_read_as_source() {
        let tmp = tempfile::tempdir().unwrap();
        let mut raw = tar_bytes(&[("main.tex", b"hello")]);
        raw[148] ^= 1; // flip a checksum bit
        let path = write_gz(tmp.path(), "c.tar.gz", &raw);
        assert!(err_of(unpack_latex(&path, &ArchiveLimits::default())).contains("checksum"));
        assert!(probe(&path, &ArchiveLimits::default()).is_err());
        // Same bytes under a plain .gz name still carry the magic: refused.
        let plain_name = write_gz(tmp.path(), "c.gz", &raw);
        assert!(unpack_latex(&plain_name, &ArchiveLimits::default()).is_err());
        // A .tgz that is not a tar at all is refused too.
        let not_tar = write_gz(tmp.path(), "n.tgz", b"\\documentclass{article}");
        assert!(unpack_latex(&not_tar, &ArchiveLimits::default()).is_err());
    }

    #[test]
    fn probe_detects_mets() {
        let tmp = tempfile::tempdir().unwrap();
        let mets = write_gz(
            tmp.path(),
            "m.tar.gz",
            &tar_bytes(&[("p1.tif", b"i"), ("p1.hocr", b"o")]),
        );
        assert_eq!(
            probe(&mets, &ArchiveLimits::default()).unwrap(),
            ArchiveKind::Mets
        );
        let latex = write_gz(tmp.path(), "l.tar.gz", &tar_bytes(&[("main.tex", b"x")]));
        assert_eq!(
            probe(&latex, &ArchiveLimits::default()).unwrap(),
            ArchiveKind::Latex
        );
        let plain = write_gz(tmp.path(), "p.gz", b"plain tex source");
        assert_eq!(
            probe(&plain, &ArchiveLimits::default()).unwrap(),
            ArchiveKind::Latex
        );
    }
}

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
    #[error("no main .tex file in archive")]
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

/// True when the first block is a tar header with a valid checksum. Plain
/// gzipped sources fail this, which is how `.gz` and `.tar.gz` are told apart
/// without trusting the file name.
fn looks_like_tar(buf: &[u8]) -> bool {
    if buf.len() < BLOCK {
        return false;
    }
    let block = &buf[..BLOCK];
    let Ok(stored) = tar::Header::from_byte_slice(block).cksum() else {
        return false;
    };
    // The checksum field (148..156) counts as spaces while summing.
    let sum: u32 = block
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            if (148..156).contains(&i) {
                32
            } else {
                u32::from(b)
            }
        })
        .sum();
    sum != 32 * 8 && sum == stored
}

/// Walk raw headers and enforce member and metadata limits. This must run
/// before `tar::Archive` so a forged 1 GiB extended header fails here instead of
/// inside the crate's payload read.
fn prescan(buf: &[u8], limits: &ArchiveLimits) -> Result<(), ArchiveError> {
    let mut offset = 0usize;
    let mut count = 0usize;
    let mut metadata = 0u64;
    while offset + BLOCK <= buf.len() {
        let block = &buf[offset..offset + BLOCK];
        if block.iter().all(|&b| b == 0) {
            break;
        }
        count += 1;
        if count > limits.members {
            return Err(ArchiveError::MemberLimit(limits.members));
        }
        let size = tar::Header::from_byte_slice(block)
            .entry_size()
            .map_err(|e| ArchiveError::Malformed(e.to_string()))?;
        // x PAX, g global PAX, X Solaris PAX, L GNU long name, K GNU long link.
        if matches!(block[156], b'x' | b'g' | b'X' | b'L' | b'K') {
            if size > limits.header_bytes {
                return Err(ArchiveError::HeaderLimit);
            }
            metadata = metadata.saturating_add(size);
            if metadata > limits.metadata_bytes {
                return Err(ArchiveError::MetadataLimit);
            }
        }
        let next = (offset as u64)
            .saturating_add(BLOCK as u64)
            .saturating_add(size.div_ceil(BLOCK as u64).saturating_mul(BLOCK as u64));
        if next > buf.len() as u64 {
            break; // truncated; the tar crate reports it
        }
        offset = next as usize;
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
    if !looks_like_tar(&buf) {
        return Ok(ArchiveKind::Latex);
    }
    prescan(&buf, limits)?;
    let (mut images, mut ocr) = (false, false);
    let mut archive = tar::Archive::new(Cursor::new(buf.as_slice()));
    for entry in archive.entries()? {
        let entry = entry?;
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
    let dir = tempfile::tempdir()?;

    if !looks_like_tar(&buf) {
        if buf.len() as u64 > limits.source_bytes {
            return Err(ArchiveError::SourceLimit(limits.source_bytes));
        }
        write_new(dir.path(), Path::new("main.tex"), &buf)?;
        let main_tex = dir.path().join("main.tex");
        return Ok(UnpackedSource { dir, main_tex });
    }

    prescan(&buf, limits)?;
    // (relative path, has \documentclass) for each .tex written.
    let mut tex_files: Vec<(PathBuf, bool)> = Vec::new();
    let mut seen = HashSet::new();
    let mut total = 0u64;
    let mut archive = tar::Archive::new(Cursor::new(buf.as_slice()));
    for entry in archive.entries()? {
        let mut entry = entry?;
        // Directories, links and special files are skipped (never created or
        // followed); they were already counted by the prescan.
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let raw = entry.path()?.into_owned();
        let Ok(rel) = safe_relative(&raw) else {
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
        let mut h = tar::Header::new_old();
        h.as_old_mut().name[..name.len()].copy_from_slice(name.as_bytes());
        h.set_size(size);
        h.set_mode(0o644);
        h.as_old_mut().linkname[..0].copy_from_slice(b"");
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
            err_of(unpack_latex(&two, &ArchiveLimits::default())).contains("no main .tex file")
        );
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

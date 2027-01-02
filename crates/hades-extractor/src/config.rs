//! Service configuration, read from environment variables.
//!
//! Every setting is validated at startup so a misconfigured service refuses to
//! run instead of failing on its first request.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// Files the default settings load. Checked at startup so a missing model is a
/// named startup error rather than a failure mid-conversion.
pub const REQUIRED_MODELS: &[&str] = &[
    "layout_heron_int8.onnx",
    "tableformer/encoder_fp16.onnx",
    "tableformer/decoder_int8.onnx",
    "ocr_det.onnx",
    "ocr_rec_en.onnx",
    "picture_classifier.onnx",
    "code_formula/vision.onnx",
    "code_formula/embed.onnx",
    "code_formula/decoder_kv_int8.onnx",
    "code_formula/tokenizer.json",
];

/// Conversions at once when `HADES_EXTRACTOR_WORKERS` is unset. See
/// `Config::from_lookup` for the measurement behind it.
pub const DEFAULT_WORKERS: usize = 3;

/// Pages a PDF may have when `HADES_EXTRACTOR_MAX_PAGES` is unset. See
/// `Config::max_pages`.
pub const DEFAULT_MAX_PAGES: usize = 2000;

#[derive(thiserror::Error, Debug)]
pub enum ConfigError {
    #[error("HADES_EXTRACTOR_DEVICE={0:?} is not supported; only cpu")]
    Device(String),
    // A set fallback is refused outright: silently ignoring it would let an
    // operator believe a fallback path exists when it does not.
    #[error("HADES_EXTRACTOR_FALLBACK is set; fallback is not supported")]
    Fallback,
    #[error("DOCLING_RS_MODELS_DIR is required")]
    MissingModelsDir,
    #[error("models directory {0} does not exist")]
    ModelsDirAbsent(PathBuf),
    #[error("required model {0} is missing")]
    MissingModel(PathBuf),
    #[error("invalid value {value:?} for {key}")]
    Invalid { key: &'static str, value: String },
}

#[derive(Debug, Clone)]
pub struct Config {
    pub socket: PathBuf,
    pub ocr: bool,
    pub picture_ocr: bool,
    pub formula_enrichment: bool,
    /// `None` means models never unload.
    pub idle_timeout: Option<Duration>,
    pub workers: usize,
    /// A PDF with more pages is refused before conversion. `None` means no
    /// cap. Admitted work is never cancelled, so without one a 200,000-page
    /// file held a worker at about 5 cores for 28 minutes on VM 180, long
    /// after its client gave up (docs/archive/evidence/extractor-deployment-checks-2026-12-17.json).
    pub max_pages: Option<usize>,
    pub models_dir: PathBuf,
}

fn parse_bool(key: &'static str, raw: Option<String>, default: bool) -> Result<bool, ConfigError> {
    match raw.as_deref() {
        None => Ok(default),
        Some("true" | "1") => Ok(true),
        Some("false" | "0") => Ok(false),
        Some(other) => Err(ConfigError::Invalid {
            key,
            value: other.to_string(),
        }),
    }
}

fn parse_num<T: std::str::FromStr>(
    key: &'static str,
    raw: Option<String>,
    default: T,
) -> Result<T, ConfigError> {
    match raw {
        None => Ok(default),
        Some(v) => v
            .parse()
            .map_err(|_| ConfigError::Invalid { key, value: v }),
    }
}

impl Config {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Config, ConfigError> {
        if let Some(d) = get("HADES_EXTRACTOR_DEVICE")
            && d != "cpu"
        {
            return Err(ConfigError::Device(d));
        }
        if get("HADES_EXTRACTOR_FALLBACK").is_some() {
            return Err(ConfigError::Fallback);
        }

        let socket = get("HADES_EXTRACTOR_SOCKET")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/run/hades/extractor.sock"));
        let ocr = parse_bool("HADES_EXTRACTOR_OCR", get("HADES_EXTRACTOR_OCR"), true)?;
        let picture_ocr = parse_bool(
            "HADES_EXTRACTOR_PICTURE_OCR",
            get("HADES_EXTRACTOR_PICTURE_OCR"),
            true,
        )?;
        let formula_enrichment = parse_bool(
            "HADES_EXTRACTOR_FORMULA_ENRICHMENT",
            get("HADES_EXTRACTOR_FORMULA_ENRICHMENT"),
            true,
        )?;
        let idle_secs: u64 = parse_num(
            "HADES_EXTRACTOR_IDLE_TIMEOUT",
            get("HADES_EXTRACTOR_IDLE_TIMEOUT"),
            900,
        )?;
        let idle_timeout = (idle_secs > 0).then(|| Duration::from_secs(idle_secs));
        // Measured on VM 180 (docs/archive/evidence/rust-extractor-acceptance-2026-12-14.json):
        // the default is the largest worker count whose peak stays under the
        // 12 GiB budget, 4 GiB below the unit's MemoryMax=16G. Two passes over
        // the s8 corpus peaked at 3.8 GiB with 1 worker, 6.6 GiB with 2 and
        // 10.2 GiB with 3 serving three clients at once. Each worker loads its
        // own pipeline, about 3.4 GiB apiece at that rate, so 4 was not run:
        // the estimate is past 12 GiB.
        let workers: usize = parse_num(
            "HADES_EXTRACTOR_WORKERS",
            get("HADES_EXTRACTOR_WORKERS"),
            DEFAULT_WORKERS,
        )?;
        if workers == 0 {
            return Err(ConfigError::Invalid {
                key: "HADES_EXTRACTOR_WORKERS",
                value: "0".to_string(),
            });
        }

        let max_pages: usize = parse_num(
            "HADES_EXTRACTOR_MAX_PAGES",
            get("HADES_EXTRACTOR_MAX_PAGES"),
            DEFAULT_MAX_PAGES,
        )?;
        let max_pages = (max_pages > 0).then_some(max_pages);

        let models_dir = get("DOCLING_RS_MODELS_DIR")
            .map(PathBuf::from)
            .ok_or(ConfigError::MissingModelsDir)?;
        check_models(&models_dir)?;

        Ok(Config {
            socket,
            ocr,
            picture_ocr,
            formula_enrichment,
            idle_timeout,
            workers,
            max_pages,
            models_dir,
        })
    }
}

fn check_models(dir: &Path) -> Result<(), ConfigError> {
    if !dir.is_dir() {
        return Err(ConfigError::ModelsDirAbsent(dir.to_path_buf()));
    }
    for m in REQUIRED_MODELS {
        let p = dir.join(m);
        if !p.is_file() {
            return Err(ConfigError::MissingModel(p));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn models_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        for m in REQUIRED_MODELS {
            let p = d.path().join(m);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"").unwrap();
        }
        d
    }

    fn load(pairs: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Config::from_lookup(|k| m.get(k).cloned())
    }

    fn with_dir<'a>(
        d: &'a tempfile::TempDir,
        extra: &[(&'a str, &'a str)],
    ) -> Vec<(&'a str, String)> {
        let mut v = vec![(
            "DOCLING_RS_MODELS_DIR",
            d.path().to_str().unwrap().to_string(),
        )];
        v.extend(extra.iter().map(|(k, x)| (*k, x.to_string())));
        v
    }

    fn load_with(d: &tempfile::TempDir, extra: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let v = with_dir(d, extra);
        let r: Vec<(&str, &str)> = v.iter().map(|(k, x)| (*k, x.as_str())).collect();
        load(&r)
    }

    #[test]
    fn defaults_with_models_dir_only() {
        let d = models_dir();
        let c = load_with(&d, &[]).unwrap();
        assert_eq!(c.socket, PathBuf::from("/run/hades/extractor.sock"));
        assert!(c.ocr && c.picture_ocr && c.formula_enrichment);
        assert_eq!(c.idle_timeout, Some(Duration::from_secs(900)));
        assert_eq!(c.workers, 3);
    }

    #[test]
    fn idle_timeout_zero_means_never() {
        let d = models_dir();
        let c = load_with(&d, &[("HADES_EXTRACTOR_IDLE_TIMEOUT", "0")]).unwrap();
        assert_eq!(c.idle_timeout, None);
    }

    #[test]
    fn device_other_than_cpu_is_refused() {
        let d = models_dir();
        assert!(matches!(
            load_with(&d, &[("HADES_EXTRACTOR_DEVICE", "cuda")]),
            Err(ConfigError::Device(_))
        ));
        assert!(load_with(&d, &[("HADES_EXTRACTOR_DEVICE", "cpu")]).is_ok());
    }

    #[test]
    fn any_fallback_setting_is_refused() {
        let d = models_dir();
        assert!(matches!(
            load_with(&d, &[("HADES_EXTRACTOR_FALLBACK", "")]),
            Err(ConfigError::Fallback)
        ));
    }

    #[test]
    fn missing_models_dir_is_refused() {
        assert!(matches!(load(&[]), Err(ConfigError::MissingModelsDir)));
        assert!(matches!(
            load(&[("DOCLING_RS_MODELS_DIR", "/nonexistent/hades-models")]),
            Err(ConfigError::ModelsDirAbsent(_))
        ));
        let d = models_dir();
        std::fs::remove_file(d.path().join("ocr_det.onnx")).unwrap();
        match load_with(&d, &[]) {
            Err(ConfigError::MissingModel(p)) => assert!(p.ends_with("ocr_det.onnx")),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn booleans_parse_strictly() {
        let d = models_dir();
        assert!(matches!(
            load_with(&d, &[("HADES_EXTRACTOR_OCR", "maybe")]),
            Err(ConfigError::Invalid {
                key: "HADES_EXTRACTOR_OCR",
                ..
            })
        ));
        for (v, want) in [("true", true), ("1", true), ("false", false), ("0", false)] {
            let c = load_with(&d, &[("HADES_EXTRACTOR_OCR", v)]).unwrap();
            assert_eq!(c.ocr, want, "{v}");
        }
    }

    #[test]
    fn max_pages_defaults_to_2000() {
        let d = models_dir();
        assert_eq!(load_with(&d, &[]).unwrap().max_pages, Some(2000));
    }

    #[test]
    fn max_pages_zero_means_no_cap() {
        let d = models_dir();
        let c = load_with(&d, &[("HADES_EXTRACTOR_MAX_PAGES", "0")]).unwrap();
        assert_eq!(c.max_pages, None);
    }

    #[test]
    fn max_pages_must_be_a_plain_number() {
        let d = models_dir();
        for bad in ["-1", " 2000", "2k", ""] {
            assert!(
                matches!(
                    load_with(&d, &[("HADES_EXTRACTOR_MAX_PAGES", bad)]),
                    Err(ConfigError::Invalid {
                        key: "HADES_EXTRACTOR_MAX_PAGES",
                        ..
                    })
                ),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn workers_must_be_positive() {
        let d = models_dir();
        assert!(matches!(
            load_with(&d, &[("HADES_EXTRACTOR_WORKERS", "0")]),
            Err(ConfigError::Invalid { .. })
        ));
    }
}

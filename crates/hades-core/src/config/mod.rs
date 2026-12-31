//! Configuration loading for HADES.
//!
//! Loads configuration from YAML, environment variables, and CLI arguments.
//! Override priority (highest wins):
//!   1. CLI arguments (`--db`, `--gpu`)
//!   2. Environment variables (`ARANGO_*`, `HADES_*`)
//!   3. YAML config file (`hades.yaml`)
//!   4. Compiled-in defaults

mod password;
mod providers;
mod setup;
pub mod snapshot;
mod types;

pub use password::{Password, open_password_file};
pub use providers::{RegisteredProviderConfig, RegisteredProvidersConfig};
pub use setup::SetupConfig;
pub use types::*;

use std::env;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use tracing::debug;

/// Standard locations to search for hades.yaml, in priority order.
const CONFIG_SEARCH_PATHS: &[&str] = &["hades.yaml", "core/config/hades.yaml"];

/// Load the full HADES configuration.
///
/// Resolution order:
/// 1. Find and parse `hades.yaml` (or use defaults if not found)
/// 2. Apply environment variable overrides
///
/// CLI overrides are applied separately via [`HadesConfig::apply_cli_overrides`]
/// after this function returns.
pub fn load_config() -> Result<HadesConfig> {
    let yaml_path = find_config_file()?;

    let mut config = match yaml_path {
        Some(ref path) => {
            debug!("loading config from {}", path.display());
            let contents = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read config file: {}", path.display()))?;
            parse_config(&contents, path)?
        }
        None => {
            debug!("no config file found, using defaults");
            HadesConfig::default()
        }
    };

    config.apply_env_overrides()?;
    Ok(config)
}

/// Parse one YAML file. `load_config` calls it, and so do its tests.
fn parse_config(contents: &str, path: &Path) -> Result<HadesConfig> {
    let parse_failed = || format!("failed to parse config file: {}", path.display());
    let config = serde_yaml::from_str(contents).with_context(parse_failed)?;

    // `HadesConfig` ignores keys it does not know, so without this check a
    // config that turned the chat on would start with it silently off (g9
    // step 2). Only this one key is read as a `Value`: a `Value` of the whole
    // file refuses a repeated key inside a block the typed parse skips, and
    // such a file loads today.
    let removed: RemovedKeys = serde_yaml::from_str(contents).with_context(parse_failed)?;
    if removed.reading_chat["enabled"] == serde_yaml::Value::Bool(true) {
        anyhow::bail!(
            "{}: reading_chat.enabled is true, and the reading chat was removed (g9). \
             The conversation now runs in Claude Code, and Claude Code hooks connect it \
             to the front end. Remove the reading_chat block to start.",
            path.display()
        );
    }
    Ok(config)
}

/// Keys that left the schema and that must not be ignored in silence.
#[derive(Default, serde::Deserialize)]
#[serde(default)]
struct RemovedKeys {
    reading_chat: serde_yaml::Value,
}

/// Search for hades.yaml in standard locations.
///
/// Priority:
/// 1. `HADES_CONFIG` environment variable (explicit path — **must exist**)
/// 2. `./hades.yaml` (current directory)
/// 3. `./core/config/hades.yaml` (running from HADES repo root)
/// 4. `~/.config/hades/hades.yaml` (user config)
/// 5. `/etc/hades/hades.yaml` (system config)
///
/// Returns `Err` if `HADES_CONFIG` is set but the file does not exist.
fn find_config_file() -> Result<Option<PathBuf>> {
    // Explicit path via env var — must exist if set
    if let Ok(explicit) = env::var("HADES_CONFIG") {
        let path = PathBuf::from(&explicit);
        if path.exists() {
            return Ok(Some(path));
        }
        anyhow::bail!(
            "HADES_CONFIG={explicit} does not exist. \
             Remove the variable to use standard config search paths, \
             or set it to a valid hades.yaml path."
        );
    }

    // Current directory and repo-relative paths
    for candidate in CONFIG_SEARCH_PATHS {
        let path = PathBuf::from(candidate);
        if path.exists() {
            return Ok(Some(path));
        }
    }

    // User config directory
    if let Some(home) = env::var_os("HOME") {
        let path = Path::new(&home).join(".config/hades/hades.yaml");
        if path.exists() {
            return Ok(Some(path));
        }
    }

    // System config
    let system = PathBuf::from("/etc/hades/hades.yaml");
    if system.exists() {
        return Ok(Some(system));
    }

    Ok(None)
}

/// Shared by every test in the crate that mutates the environment, not only
/// this module's: `db::transport` sets `ARANGO_HOST`/`ARANGO_PORT` too, and a
/// second lock would let the two race exactly as one lock prevents.
#[cfg(test)]
pub(crate) mod test_env {
    /// Env vars are process-global, so tests that set/remove them race
    /// each other under the parallel test runner — the #93 flake class
    /// (HADES_USE_GPU="maybe" leaking into a concurrent test). Every
    /// env-mutating test holds this lock for its whole set→assert→remove
    /// span. `unwrap_or_else` recovers a poisoned lock: a prior test's
    /// panic doesn't invalidate serialization.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) fn env_guard() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::test_env::env_guard;
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_defaults_without_yaml() {
        let config = HadesConfig::default();
        // No implicit database — must be set via --db, env, or YAML.
        assert!(config.database.name.is_none());
        assert_eq!(config.database.host, "localhost");
        assert_eq!(config.database.port, 8529);
        assert_eq!(config.embedding.model.dimension, 2048);
        assert_eq!(config.search.limit, 10);
    }

    #[test]
    fn extraction_socket_defaults_yaml_then_env() {
        let _guard = env_guard();

        // Default: the system install's path.
        let config = HadesConfig::default();
        assert_eq!(
            config.extraction.service.socket,
            "/run/hades/extractor.sock"
        );

        // A YAML written before the key existed still parses, and keeps the
        // default. This is the case that matters: every hades.yaml on disk
        // predates the key.
        let config: HadesConfig = serde_yaml::from_str("database:\n  host: x\n").unwrap();
        assert_eq!(
            config.extraction.service.socket,
            "/run/hades/extractor.sock"
        );

        // YAML names it.
        let mut config: HadesConfig =
            serde_yaml::from_str("extraction:\n  service:\n    socket: /tmp/from-yaml.sock\n")
                .unwrap();
        assert_eq!(config.extraction.service.socket, "/tmp/from-yaml.sock");

        // Env wins over YAML, and an empty value is ignored rather than
        // overwriting a good path with one that cannot connect.
        unsafe { std::env::set_var("HADES_EXTRACTOR_SOCKET", "/tmp/from-env.sock") };
        config.apply_env_overrides().unwrap();
        assert_eq!(config.extraction.service.socket, "/tmp/from-env.sock");

        unsafe { std::env::set_var("HADES_EXTRACTOR_SOCKET", "   ") };
        config.apply_env_overrides().unwrap();
        assert_eq!(config.extraction.service.socket, "/tmp/from-env.sock");

        unsafe { std::env::remove_var("HADES_EXTRACTOR_SOCKET") };
    }

    #[test]
    fn test_load_from_yaml() {
        let yaml = r#"
database:
  host: db.example.com
  port: 9529
  database: TestDB
  sockets:
    readonly: /tmp/test-ro.sock
    readwrite: /tmp/test-rw.sock

embedding:
  model:
    dimension: 1024

search:
  limit: 25
"#;
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(yaml.as_bytes()).unwrap();

        let contents = std::fs::read_to_string(file.path()).unwrap();
        let config: HadesConfig = serde_yaml::from_str(&contents).unwrap();

        assert_eq!(config.database.host, "db.example.com");
        assert_eq!(config.database.port, 9529);
        assert_eq!(config.database.name.as_deref(), Some("TestDB"));
        assert_eq!(
            config.database.sockets.readonly.as_deref(),
            Some("/tmp/test-ro.sock")
        );
        assert_eq!(config.embedding.model.dimension, 1024);
        assert_eq!(config.search.limit, 25);
        // Unset fields keep defaults
        assert_eq!(config.embedding.model.name, "jinaai/jina-embeddings-v4");
        assert_eq!(config.rocchio.alpha, 1.0);
    }

    #[test]
    fn test_env_overrides() {
        let _env = env_guard();
        let mut config = HadesConfig::default();

        // SAFETY: test runs single-threaded via cargo test -- --test-threads=1
        // or is isolated enough that env mutation is acceptable.
        unsafe {
            env::set_var("ARANGO_USERNAME", "override-user");
            env::set_var("ARANGO_HOST", "override-host");
            env::set_var("ARANGO_PORT", "1234");
            env::set_var("HADES_DATABASE", "OverrideDB");
            env::set_var("ARANGO_PASSWORD", "secret");
        }

        config.apply_env_overrides().unwrap();

        // Default username is "root"; the override must replace it.
        assert_eq!(config.database.username, "override-user");
        assert_eq!(config.database.host, "override-host");
        assert_eq!(config.database.port, 1234);
        assert_eq!(config.database.name.as_deref(), Some("OverrideDB"));
        assert_eq!(
            config.database.password.as_ref().map(Password::expose),
            Some("secret")
        );

        // Clean up
        unsafe {
            env::remove_var("ARANGO_USERNAME");
            env::remove_var("ARANGO_HOST");
            env::remove_var("ARANGO_PORT");
            env::remove_var("HADES_DATABASE");
            env::remove_var("ARANGO_PASSWORD");
        }
    }

    #[test]
    fn test_cli_overrides() {
        let mut config = HadesConfig::default();
        assert!(config.database.name.is_none());

        config.apply_cli_overrides(Some("bident_burn"), None);
        assert_eq!(config.database.name.as_deref(), Some("bident_burn"));

        config.apply_cli_overrides(None, Some(1));
        assert_eq!(config.gpu.device, "cuda:1");
    }

    #[test]
    fn test_effective_socket_readonly() {
        let mut config = HadesConfig::default();
        config.database.sockets.readonly = Some("/tmp/ro.sock".into());
        config.database.sockets.readwrite = Some("/tmp/rw.sock".into());

        assert_eq!(config.effective_socket(true), Some("/tmp/ro.sock"));
        assert_eq!(config.effective_socket(false), Some("/tmp/rw.sock"));
    }

    /// With the fallback off a route never borrows the other's socket: a
    /// reader on the writer's socket would quietly get the write route.
    #[test]
    fn test_effective_socket_no_borrow_when_pinned() {
        let mut config = HadesConfig::default();
        config.database.sockets.readwrite = Some("/tmp/rw.sock".into());
        assert_eq!(config.effective_socket(true), Some("/tmp/rw.sock"));

        config.database.sockets.fallback = false;
        assert_eq!(config.effective_socket(true), None);
        assert_eq!(config.effective_socket(false), Some("/tmp/rw.sock"));

        config.database.sockets.readonly = Some("/tmp/ro.sock".into());
        config.database.sockets.readwrite = None;
        assert_eq!(config.effective_socket(false), None);
    }

    #[test]
    fn test_effective_database_none_by_default() {
        // No implicit default — caller must set --db, env, or YAML.
        let config = HadesConfig::default();
        assert!(config.effective_database().is_err());
    }

    #[test]
    fn test_effective_database_after_cli_override() {
        let mut config = HadesConfig::default();
        config.apply_cli_overrides(Some("bident_burn"), None);
        assert_eq!(config.effective_database().unwrap(), "bident_burn");
    }

    #[test]
    fn test_gpu_disabled_via_env() {
        let _env = env_guard();
        let mut config = HadesConfig::default();
        assert!(config.gpu.enabled);

        // SAFETY: test-only env mutation
        unsafe { env::set_var("HADES_USE_GPU", "false") };
        config.apply_env_overrides().unwrap();
        assert!(!config.gpu.enabled);

        unsafe { env::remove_var("HADES_USE_GPU") };
    }

    #[test]
    fn fallback_defaults_to_true() {
        assert!(HadesConfig::default().database.sockets.fallback);
        // A sockets block that omits the key must also default on.
        let config: HadesConfig =
            serde_yaml::from_str("database:\n  sockets:\n    readonly: /a.sock\n").unwrap();
        assert!(config.database.sockets.fallback);
    }

    #[test]
    fn yaml_fallback_false_parses() {
        let config: HadesConfig =
            serde_yaml::from_str("database:\n  sockets:\n    fallback: false\n").unwrap();
        assert!(!config.database.sockets.fallback);
    }

    #[test]
    fn env_overrides_yaml_both_ways() {
        let _env = env_guard();
        let mut off: HadesConfig =
            serde_yaml::from_str("database:\n  sockets:\n    fallback: false\n").unwrap();
        let mut on = HadesConfig::default();
        unsafe { env::set_var("ARANGO_SOCKET_FALLBACK", "yes") };
        off.apply_env_overrides().unwrap();
        unsafe { env::set_var("ARANGO_SOCKET_FALLBACK", "0") };
        on.apply_env_overrides().unwrap();
        unsafe { env::remove_var("ARANGO_SOCKET_FALLBACK") };
        assert!(off.database.sockets.fallback);
        assert!(!on.database.sockets.fallback);
    }

    #[test]
    fn bad_fallback_value_is_config_error() {
        let _env = env_guard();
        let mut config = HadesConfig::default();
        unsafe { env::set_var("ARANGO_SOCKET_FALLBACK", "maybe") };
        let result = config.apply_env_overrides();
        unsafe { env::remove_var("ARANGO_SOCKET_FALLBACK") };
        let msg = result.unwrap_err().to_string();
        assert!(msg.contains("maybe"), "{msg}");
        for accepted in ["true", "false", "1", "0", "yes", "no"] {
            assert!(msg.contains(accepted), "{msg} should list {accepted}");
        }
    }

    #[test]
    fn test_gpu_env_invalid_value_errors() {
        let _env = env_guard();
        let mut config = HadesConfig::default();

        unsafe { env::set_var("HADES_USE_GPU", "maybe") };
        let result = config.apply_env_overrides();
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("maybe"),
            "error should mention the bad value: {msg}"
        );

        unsafe { env::remove_var("HADES_USE_GPU") };
    }

    #[test]
    fn a_config_that_turns_the_chat_on_is_refused_and_names_hooks() {
        let error = parse_config(
            "reading_chat:\n  enabled: true\n",
            Path::new("/etc/example/hades.yaml"),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "/etc/example/hades.yaml: reading_chat.enabled is true, and the reading chat was \
             removed (g9). The conversation now runs in Claude Code, and Claude Code hooks \
             connect it to the front end. Remove the reading_chat block to start."
        );
    }

    #[test]
    fn a_config_with_the_chat_off_still_loads() {
        for yaml in [
            "reading_chat:\n  enabled: false\nsearch:\n  limit: 7\n",
            "reading_chat:\n  model: x\nsearch:\n  limit: 7\n",
            "reading_chat:\nsearch:\n  limit: 7\n",
            "search:\n  limit: 7\n",
        ] {
            let config = parse_config(yaml, Path::new("hades.yaml"))
                .unwrap_or_else(|e| panic!("{yaml}: {e:#}"));
            assert_eq!(config.search.limit, 7, "{yaml}");
        }
    }

    /// The check for the removed chat must not become a stricter parser: the
    /// typed parse skips keys it does not know without reading them, while a
    /// whole-file `Value` refuses a repeated key anywhere (g9 step 2).
    #[test]
    fn the_chat_check_refuses_no_file_that_loaded_before() {
        for yaml in [
            "",
            "# only a comment\n",
            "---\n",
            "unknown:\n  twice: 1\n  twice: 2\n",
            "unknown: !tagged {a: 1}\n",
        ] {
            let typed: Result<HadesConfig, _> = serde_yaml::from_str(yaml);
            typed.unwrap_or_else(|e| panic!("{yaml:?} did not load before: {e}"));
            parse_config(yaml, Path::new("hades.yaml"))
                .unwrap_or_else(|e| panic!("{yaml:?}: {e:#}"));
        }
    }

    #[test]
    fn bad_yaml_keeps_its_error_text() {
        for yaml in ["search: [", "search:\n  limit: many\n"] {
            let cause = serde_yaml::from_str::<HadesConfig>(yaml).unwrap_err();
            let error = parse_config(yaml, Path::new("hades.yaml")).unwrap_err();
            assert_eq!(
                format!("{error:#}"),
                format!("failed to parse config file: hades.yaml: {cause}")
            );
        }
    }

    #[test]
    fn test_hades_config_env_missing_file_errors() {
        let _env = env_guard();
        unsafe { env::set_var("HADES_CONFIG", "/nonexistent/hades.yaml") };
        let result = super::load_config();
        assert!(result.is_err());
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("/nonexistent/hades.yaml"),
            "error should mention the path: {msg}"
        );

        unsafe { env::remove_var("HADES_CONFIG") };
    }
}

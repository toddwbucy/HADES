//! Native Rust handler for `hades db query` — semantic search.
//!
//! Thin CLI adapter: creates an ArangoPool and delegates to the shared
//! dispatch layer in [`hades_core::dispatch`], which is the same code path
//! the daemon and the MCP `db_query` tool use. The search pipeline itself
//! (embed, cosine top-K, detail fetch, hybrid/structural reranking) lives
//! in `dispatch::handlers::db_query` so the CLI and the remote surfaces
//! cannot drift apart. See #187.

use anyhow::{Context, Result, bail};

use hades_core::config::HadesConfig;
use hades_core::db::ArangoPool;
use hades_core::db::search_filter::{Filter, FilterValue, Scalar};
use hades_core::db::vector_rank::Ranking;
use hades_core::dispatch::{self, DaemonCommand};

use super::output::{self, OutputFormat};

/// `hades db query TEXT [--limit N] [--collection C] [--hybrid] [--structural]
/// [--figure-limit N] [--exact] [--format F]`
#[allow(clippy::too_many_arguments)]
pub async fn run_query(
    config: &HadesConfig,
    search_text: &str,
    limit: u32,
    collection: Option<&str>,
    hybrid: bool,
    structural: bool,
    figure_limit: u32,
    exact: bool,
    filter: Option<Filter>,
    format: &str,
) -> Result<()> {
    let fmt = OutputFormat::parse(format)?;
    let pool = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;

    // `HADES_DEFAULT_COLLECTION` is resolved here, in the CLI, and never inside
    // the shared handler. It is a per-shell convenience belonging to whoever
    // typed the command; the same handler also runs inside a long-lived daemon
    // serving several databases to several agents, where reading it would make
    // one operator's ambient environment a process-wide default that crosses
    // database boundaries (#191 review).
    let collection = collection
        .map(str::to_string)
        .or_else(default_collection_from_env);

    let data = dispatch::dispatch(
        &pool,
        config,
        DaemonCommand::DbQuery {
            text: search_text.to_string(),
            limit: Some(limit),
            collection,
            // The CLI states its mode: plain unless `--hybrid` is given. The
            // hybrid-where-supported default is for callers that omit it (s20).
            hybrid: Some(hybrid),
            // `--rerank` is rejected in main.rs before reaching this point.
            rerank: false,
            structural,
            // Range-checked by the shared handler, so the CLI refuses an
            // out-of-range value with the same error the daemon and MCP give.
            figure_limit: Some(figure_limit),
            ranking: if exact { Ranking::Exact } else { Ranking::Auto },
            filter,
        },
    )
    .await?;

    output::print_output("db.query", data, &fmt);
    Ok(())
}

/// The conditions of a search from `--filter field=value` or `--filter-json` (g16).
pub fn parse_filter(pairs: &[String], json: Option<&str>) -> Result<Option<Filter>> {
    if let Some(json) = json {
        let filter = serde_json::from_str(json).context("--filter-json")?;
        return Ok(Some(filter));
    }
    let mut filter = Filter::new();
    for pair in pairs {
        let Some((field, value)) = pair.split_once('=') else {
            bail!("--filter takes FIELD=VALUE, and '{pair}' has no '='");
        };
        let value = FilterValue::Is(Scalar::Text(value.to_owned()));
        if filter.insert(field.to_owned(), value).is_some() {
            bail!("--filter names '{field}' twice; --filter-json takes a list of values");
        }
    }
    Ok((!filter.is_empty()).then_some(filter))
}

/// The `HADES_DEFAULT_COLLECTION` profile name, if the environment names one.
///
/// Blank or whitespace-only is treated as unset, matching the old CLI. An
/// unknown name is deliberately NOT filtered here: `resolve_query_profile`
/// rejects it, so a typo in the variable produces a loud error rather than a
/// silent sweep of the wrong collections.
fn default_collection_from_env() -> Option<String> {
    std::env::var("HADES_DEFAULT_COLLECTION")
        .ok()
        .filter(|v| !v.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::parse_filter;
    use serde_json::json;

    #[test]
    fn a_filter_of_the_command_line() {
        let pairs = |given: &[&str]| given.iter().map(|p| p.to_string()).collect::<Vec<_>>();
        let made = parse_filter(&pairs(&["project=HADES", "title=a=b"]), None).unwrap();
        assert_eq!(json!(made), json!({"project": "HADES", "title": "a=b"}));
        assert!(parse_filter(&[], None).unwrap().is_none());
        let made = parse_filter(&[], Some(r#"{"kind": {"not": "conversation"}}"#)).unwrap();
        assert_eq!(json!(made), json!({"kind": {"not": "conversation"}}));
        assert!(parse_filter(&pairs(&["project"]), None).is_err());
        assert!(parse_filter(&pairs(&["a=1", "a=2"]), None).is_err());
        assert!(parse_filter(&[], Some("[1]")).is_err());
    }

    /// The env var must not be read anywhere the daemon can reach.
    ///
    /// `db.query` runs in-process for the CLI *and* inside the shared daemon and
    /// MCP server. Reading the variable in the handler made one operator's shell
    /// setting a process-global default that applied to every database and every
    /// agent, turning a wrong-profile search into a `success` with zero results.
    /// The CLI resolves it before dispatch instead, so this test guards the
    /// boundary rather than the behaviour.
    #[test]
    fn env_default_is_not_read_by_the_shared_dispatch_layer() {
        let dispatch_src = include_str!("../../../hades-core/src/dispatch.rs");
        let handler_reads_env = dispatch_src
            .lines()
            .filter(|l| l.contains("HADES_DEFAULT_COLLECTION"))
            .any(|l| l.contains("env::var") || l.contains("env :: var"));
        assert!(
            !handler_reads_env,
            "dispatch.rs must not read HADES_DEFAULT_COLLECTION: it runs inside the \
             daemon, where the variable is a process-wide global that crosses \
             database boundaries. Resolve it in the CLI and pass it in."
        );
    }
}

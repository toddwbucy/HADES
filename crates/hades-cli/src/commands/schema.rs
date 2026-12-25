//! `hades schema apply` and friends — declarative schema commands.
//!
//! Distinct from `hades db schema {init, list, show, version}` (which
//! inspect/initialize the `hades_schema` collection itself). The
//! commands here operate on YAML files: a schema file for project bootstrap,
//! and a palette file at any time. See `docs/declarative-schema.md`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Subcommand;
use serde_json::json;

use hades_core::HadesConfig;
use hades_core::db::ArangoPool;
use hades_core::palette;
use hades_core::schema_apply::{self, ApplyOptions};

use super::output::{self, OutputFormat};

#[derive(Debug, Subcommand)]
pub enum SchemaCmd {
    /// Apply a YAML schema file to the database.
    ///
    /// Bootstrap-only by default: refuses to run if the database
    /// already has user-data in any of the file's declared
    /// collections. Pass `--force` to override (dangerous).
    Apply {
        /// Path to the YAML schema file.
        file: PathBuf,

        /// Build the plan and print it without executing any writes.
        #[arg(long)]
        dry_run: bool,

        /// Skip the in-use guard. Allows applying to a database that
        /// already has data in declared collections; existing
        /// documents are overwritten by `_key`.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// Add a palette file to the database: a named list of highlight kinds.
    ///
    /// Unlike `apply`, it runs on a database in use. The kinds of a version
    /// never change, so the same file again changes nothing, and a file with
    /// other kinds under a held name and version is refused. The first palette
    /// of a database is its default.
    Palette {
        /// Path to the YAML palette file.
        file: PathBuf,

        /// Make this palette the default of the database.
        #[arg(long)]
        default: bool,
    },
}

/// `hades --db <name> schema apply <file>`
pub async fn run_apply(
    config: &HadesConfig,
    file: &PathBuf,
    dry_run: bool,
    force: bool,
) -> Result<()> {
    let yaml = std::fs::read_to_string(file)
        .with_context(|| format!("failed to read schema file {}", file.display()))?;

    let schema = schema_apply::parse(&yaml)
        .with_context(|| format!("failed to parse {}", file.display()))?;

    if dry_run {
        // Dry-run: validate + plan, print plan as JSON, return.
        schema_apply::validate(&schema).context("schema validation failed")?;
        let ops = schema_apply::plan(&schema);
        output::print_output(
            "schema.apply",
            json!({
                "dry_run": true,
                "operations": ops,
                "operation_count": ops.len(),
            }),
            &OutputFormat::Json,
        );
        return Ok(());
    }

    let pool = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;
    let result = schema_apply::apply(
        &pool,
        &schema,
        ApplyOptions {
            dry_run: false,
            force,
        },
    )
    .await
    .context("schema apply failed")?;

    output::print_output(
        "schema.apply",
        json!({
            "applied": true,
            "result": result,
        }),
        &OutputFormat::Json,
    );
    Ok(())
}

/// `hades --db <name> schema palette <file> [--default]` (s52)
///
/// It calls the core and not `dispatch`: there is no `DaemonCommand` for a
/// palette, so no transport can add one.
pub async fn run_palette(config: &HadesConfig, file: &Path, make_default: bool) -> Result<()> {
    let palette = palette::read_file(file)?;
    let pool = ArangoPool::from_config(config).context("failed to connect to ArangoDB")?;
    let applied = palette::apply(&pool, &palette, make_default).await?;
    output::print_output("schema.palette", json!(applied), &OutputFormat::Json);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct T {
        #[command(subcommand)]
        command: SchemaCmd,
    }

    #[test]
    fn the_palette_command_parses() {
        for (args, expected) in [
            (vec!["t", "palette", "a.yaml"], false),
            (vec!["t", "palette", "a.yaml", "--default"], true),
        ] {
            let SchemaCmd::Palette { file, default } = T::try_parse_from(args).unwrap().command
            else {
                panic!("not the palette command");
            };
            assert_eq!((file, default), (PathBuf::from("a.yaml"), expected));
        }
        assert!(T::try_parse_from(["t", "palette"]).is_err());
    }

    /// The config names no database, so an error about the file shows that the
    /// file is refused before a connection is made.
    #[tokio::test]
    async fn a_broken_palette_file_is_refused_before_a_connection() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("palette.yaml");
        std::fs::write(&file, "palette: a\nversion: 1\nkinds: []\n").unwrap();
        let error = run_palette(&HadesConfig::default(), &file, false)
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "palette 'a' holds 0 kinds, and a palette holds 2 to 7"
        );
    }
}

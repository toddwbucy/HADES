//! `hades db` subcommands — database operations and graph traversal.

use std::path::PathBuf;

use clap::Subcommand;
use hades_core::db::vector_rank::MAX_VERIFY_PROBES;
use hades_core::dispatch::MAX_LIMIT;

// clap otherwise prefers Value::from(String), preserving quotes and losing JSON types (#173).
fn parse_json_value(input: &str) -> Result<serde_json::Value, String> {
    serde_json::from_str(input).map_err(|error| format!("invalid JSON: {error}"))
}

/// A share of the scan's rows. `contains` is false for NaN, which would
/// otherwise make every check fail without a word on why (s32).
fn parse_share(input: &str) -> Result<f64, String> {
    input
        .parse()
        .ok()
        .filter(|share| (0.0..=1.0).contains(share))
        .ok_or_else(|| "the overlap must be a number in 0.0..=1.0".to_string())
}

#[derive(Debug, Subcommand)]
pub enum DbCmd {
    /// Semantic search across the knowledge base.
    Query {
        /// Search text. Required — there is no interactive mode, and omitting
        /// it exits non-zero without searching.
        search_text: Option<String>,

        /// Maximum results to return.
        #[arg(short = 'n', long, default_value_t = 10)]
        limit: u32,

        /// Collection profile to search.
        #[arg(short = 'c', long)]
        collection: Option<String>,

        /// Enable hybrid search (vector + keyword).
        #[arg(short = 'H', long)]
        hybrid: bool,

        /// Enable re-ranking of results. NOT AVAILABLE: the cross-encoder this
        /// needs does not ship with the CLI, so passing it exits non-zero
        /// without searching. Use `--hybrid` and/or `--structural` instead.
        #[arg(short = 'R', long)]
        rerank: bool,

        /// Enable structural graph ranking.
        #[arg(short = 'S', long)]
        structural: bool,

        /// Figures to list beside the passages, ranked by image vector against
        /// the same query (0 to 10; 0 turns the list off).
        #[arg(long, default_value_t = hades_core::dispatch::DEFAULT_FIGURE_LIMIT)]
        figure_limit: u32,

        /// Rank by the exact scan of every stored vector, not through the vector index.
        #[arg(long)]
        exact: bool,

        /// Only documents whose field has this value, as `project=HADES`. The value is a
        /// text. Can be given for several fields, and then all must hold. A field is
        /// declared by an index in the database's schema (`lookup_fields`).
        #[arg(long, value_name = "FIELD=VALUE")]
        filter: Vec<String>,

        /// The conditions as a JSON object, for the other forms: a list of values,
        /// `{"not": value}`, or `{"from": value, "to": value}` where `to` is excluded.
        #[arg(long, value_name = "JSON", conflicts_with = "filter")]
        filter_json: Option<String>,

        /// Verbose output.
        #[arg(short = 'V', long)]
        verbose: bool,
    },

    /// Execute a raw AQL query.
    Aql {
        /// AQL query string.
        aql: String,

        /// Bind variables as JSON object.
        #[arg(short = 'b', long)]
        bind: Option<String>,

        /// Maximum results.
        #[arg(short = 'n', long)]
        limit: Option<u32>,
    },

    /// List documents in a collection.
    List {
        /// Collection profile.
        #[arg(short = 'c', long)]
        collection: Option<String>,

        /// Maximum results.
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: u32,

        /// Filter by paper ID.
        #[arg(short = 'p', long)]
        paper: Option<String>,
    },

    /// Show database statistics.
    Stats {},

    /// Show recently ingested papers.
    Recent {
        /// Vertex fields to return, including bulk fields only when named (#170).
        #[arg(long, value_delimiter = ',')]
        fields: Option<Vec<String>>,
        /// Maximum results.
        #[arg(short = 'n', long, default_value_t = 10)]
        limit: u32,
    },

    /// Check data integrity and health.
    Health {
        /// Verbose output.
        #[arg(short = 'V', long)]
        verbose: bool,
    },

    /// Check if a document exists.
    Check {
        /// Document ID to check.
        document_id: String,
    },

    /// Remove a document and its related data.
    Purge {
        /// Document ID to purge.
        document_id: String,

        /// Skip confirmation prompt.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// Create a new collection.
    Create {
        /// Collection name.
        name: String,

        /// Collection type (document, edge).
        #[arg(short = 't', long, default_value = "document")]
        r#type: String,
    },

    /// Delete a document from a collection.
    Delete {
        /// Collection name.
        collection: String,

        /// Document key.
        key: String,

        /// Skip confirmation prompt.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// List all collections in the database.
    Collections {},

    /// List all databases.
    Databases {},

    /// Create a new database.
    CreateDatabase {
        /// Database name.
        name: String,
    },

    // NOTE: there is deliberately no `drop-database` command. Dropping a whole
    // database is a console-only ritual — the data is sacrosanct, the blast
    // radius is total and irreversible, and no agent workflow needs it. Use the
    // ArangoDB console directly. See issue #118.
    /// Empty a collection in place (keeps the collection and its indexes).
    Truncate {
        /// Collection name.
        collection: String,

        /// Confirm the operation. Required — this permanently deletes all
        /// documents in the collection.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// Drop a single collection (documents, indexes, and the collection itself).
    DropCollection {
        /// Collection name.
        collection: String,

        /// Confirm the operation. Required — this permanently removes the
        /// collection.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// Count documents in a collection.
    Count {
        /// Collection name.
        collection: String,
    },

    /// Lookup documents by equality on a persistently indexed field.
    Lookup {
        collection: String,
        field: String,
        /// Equality value as JSON (quote JSON strings, e.g. '"weaver-spu"').
        #[arg(value_parser = parse_json_value)]
        value: serde_json::Value,
        #[arg(short = 'n', long, default_value_t = 10)]
        limit: u32,
        #[arg(long, value_delimiter = ',')]
        fields: Option<Vec<String>>,
    },

    /// Get a single document by key.
    Get {
        /// Vertex fields to return, including bulk fields only when named (#170).
        #[arg(long, value_delimiter = ',')]
        fields: Option<Vec<String>>,
        /// Collection name.
        collection: String,

        /// Document key.
        key: String,
    },

    /// Insert documents into a collection.
    Insert {
        /// Collection name.
        collection: String,

        /// JSON document(s) to insert (reads from stdin if omitted).
        #[arg(long)]
        data: Option<String>,

        /// Input file path.
        #[arg(short = 'i', long)]
        input: Option<PathBuf>,
    },

    /// Update a document in a collection.
    Update {
        /// Collection name.
        collection: String,

        /// Document key.
        key: String,

        /// JSON fields to update.
        #[arg(long)]
        data: Option<String>,
    },

    /// Export a collection as jsonl (default and only supported format).
    Export {
        /// Collection name.
        collection: String,

        /// Output file path.
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,

        /// Maximum documents to export.
        #[arg(short = 'n', long)]
        limit: Option<u32>,
    },

    /// Build, rebuild, drop or keep the vector indexes by the size rule.
    ///
    /// A collection gets an index once it holds `vector_index.min_vectors`
    /// vectors, a new one when it has doubled or halved since, and none when it
    /// has halved to under that bar. Exits non-zero when a build fails.
    CreateIndex {
        /// Vector collection. Every one when left out.
        #[arg(short = 'c', long)]
        collection: Option<String>,

        /// Build now, also below the bar, and replace an index that is there.
        #[arg(long)]
        force: bool,
    },

    /// Show the vector index of each vector collection, and what
    /// `create-index` would do next.
    IndexStatus {
        /// Vector collection. Every one when left out.
        #[arg(short = 'c', long)]
        collection: Option<String>,
    },

    /// Compare the vector index's answers with the exact scan's.
    ///
    /// Takes stored vectors, spread through the collection, as queries and
    /// ranks each one both ways. Needs no embedder and changes nothing. Exits
    /// non-zero when the mean overlap is under the bar or when a probe was not
    /// answered by the index. Refused without a usable index, and above the
    /// 100,000 vectors a scan reads. Gives an error and no numbers when the
    /// index changed during the check.
    IndexVerify {
        /// Vector collection. The default profile's text vectors when left out.
        #[arg(short = 'c', long)]
        collection: Option<String>,

        /// Stored vectors to rank, 1 to 200. Each one costs a full scan.
        #[arg(long, default_value_t = 20, allow_negative_numbers = true,
            value_parser = clap::value_parser!(u32).range(1..=i64::from(MAX_VERIFY_PROBES)))]
        probes: u32,

        /// Rows to compare for each probe, 1 to 1,000.
        #[arg(short = 'n', long, default_value_t = 10, allow_negative_numbers = true,
            value_parser = clap::value_parser!(u32).range(1..=i64::from(MAX_LIMIT)))]
        limit: u32,

        /// Lowest mean overlap that passes, 0.0 to 1.0.
        #[arg(long, default_value_t = 0.95, allow_negative_numbers = true,
            value_parser = parse_share)]
        min_overlap: f64,
    },

    /// Graph operations.
    #[command(subcommand)]
    Graph(DbGraphCmd),

    /// Schema management — define and inspect database ontologies.
    #[command(subcommand)]
    Schema(DbSchemaCmd),

    /// Managed (model-bound) databases through the recoverable setup ledger.
    #[command(subcommand)]
    Setup(super::db_setup::DbSetupCmd),
}

// ── db graph ───────────────────────────────────────────────────────

#[derive(Debug, Subcommand)]
pub enum DbGraphCmd {
    /// Create a named graph.
    Create {
        /// Graph name.
        name: String,

        /// Edge definitions as JSON.
        #[arg(long)]
        edge_definitions: Option<String>,
    },

    /// List all named graphs.
    List {},

    /// Drop a named graph.
    Drop {
        /// Graph name.
        name: String,

        /// Also drop associated collections.
        #[arg(long)]
        drop_collections: bool,

        /// Skip confirmation.
        #[arg(short = 'y', long)]
        force: bool,
    },

    /// Traverse the graph from a starting vertex.
    Traverse {
        /// Vertex fields to return, including bulk fields only when named (#170).
        #[arg(long, value_delimiter = ',')]
        fields: Option<Vec<String>>,
        /// Starting vertex ID.
        start: String,

        /// Traversal direction (outbound, inbound, any).
        #[arg(short = 'd', long, default_value = "outbound")]
        direction: String,

        /// Minimum depth.
        #[arg(long, default_value_t = 1)]
        min_depth: u32,

        /// Maximum depth.
        #[arg(long, default_value_t = 3)]
        max_depth: u32,

        /// Graph name.
        #[arg(long)]
        graph: Option<String>,
    },

    /// Find the shortest path between two vertices.
    ShortestPath {
        /// Vertex fields to return, including bulk fields only when named (#170).
        #[arg(long, value_delimiter = ',')]
        fields: Option<Vec<String>>,
        /// Source vertex ID.
        source: String,

        /// Target vertex ID.
        target: String,

        /// Graph name.
        #[arg(long)]
        graph: Option<String>,
    },

    /// Find neighbors of a vertex.
    Neighbors {
        /// Vertex fields to return, including bulk fields only when named (#170).
        #[arg(long, value_delimiter = ',')]
        fields: Option<Vec<String>>,
        /// Vertex ID.
        vertex: String,

        /// Traversal direction (outbound, inbound, any).
        #[arg(short = 'd', long, default_value = "any")]
        direction: String,

        /// Maximum results.
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: u32,

        /// Graph name.
        #[arg(long)]
        graph: Option<String>,
    },

    /// Materialize edges from implicit cross-reference fields.
    Materialize {
        /// Filter to a single edge definition name.
        #[arg(short = 'e', long)]
        edge: Option<String>,

        /// Preview mode — count edges without inserting.
        #[arg(long)]
        dry_run: bool,

        /// Also create named graphs via the Gharial API.
        #[arg(short = 'r', long)]
        register: bool,
    },
}

// ── db schema ─────────────────────────────────────────────────────

#[derive(Debug, Subcommand)]
pub enum DbSchemaCmd {
    /// Initialize the hades_schema collection with a seed ontology.
    Init {
        /// Seed name. Only "empty" is currently accepted — initializes a
        /// `hades_schema` collection with metadata only and no edge definitions.
        #[arg(short = 's', long)]
        seed: String,

        /// Replace a `hades_schema` that already holds documents, discarding
        /// its edge definitions and graph registrations. Without this a
        /// populated schema is refused (#193).
        #[arg(long)]
        force: bool,
    },

    /// List all edge definitions and named graphs in the schema.
    List {},

    /// Show a single edge definition or named graph by name.
    Show {
        /// Name of the edge definition or named graph.
        name: String,
    },

    /// Show schema version, checksum, and metadata.
    Version {},
}

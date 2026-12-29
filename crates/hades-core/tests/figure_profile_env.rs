//! `db.figure` reads figures from the `default` profile whatever
//! `HADES_DEFAULT_COLLECTION` says (s15/g6 review).
//!
//! A test binary of its own because it sets that variable: in the library's
//! test binary it would race every test that reads the default profile.
use hades_core::config::HadesConfig;
use hades_core::db::ArangoPool;
use hades_core::dispatch::{DaemonCommand, DbFigureParams, DispatchError, HandlerError, dispatch};

#[tokio::test]
async fn db_figure_uses_the_default_profile_when_the_env_names_codebase() {
    // SAFETY: the only test in this binary, so no other thread reads the
    // environment while it is set.
    unsafe { std::env::set_var("HADES_DEFAULT_COLLECTION", "codebase") };

    // Pinned to sockets nothing listens on: the profile is chosen before any
    // database call, so a wrong one fails by name and a right one fails later,
    // reaching the database.
    let dir = tempfile::tempdir().unwrap();
    let mut config = HadesConfig::with_database("figure_profile_env");
    config.database.sockets.fallback = false;
    config.database.sockets.readonly = Some(dir.path().join("ro.sock").display().to_string());
    config.database.sockets.readwrite = Some(dir.path().join("rw.sock").display().to_string());
    let pool = ArangoPool::from_config(&config).unwrap();

    let error = dispatch(
        &pool,
        &config,
        DaemonCommand::DbFigure(DbFigureParams {
            figure_key: "lake_fig_0".into(),
            scope: Default::default(),
            files: None,
        }),
    )
    .await
    .unwrap_err();
    let DispatchError::Handler(error) = error else {
        panic!("expected a handler error, got {error:?}");
    };
    assert!(
        !matches!(error, HandlerError::ServiceError(_)),
        "db.figure chose the codebase profile: {error:?}"
    );
    assert!(
        matches!(error, HandlerError::Query { .. }),
        "expected the figure lookup to reach the database: {error:?}"
    );
}

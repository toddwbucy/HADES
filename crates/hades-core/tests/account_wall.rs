use hades_core::db::ArangoError;
use hades_core::test_support::with_temp_accounts;

fn refused_by_arangodb(error: &ArangoError) -> bool {
    matches!(
        error,
        ArangoError::Api {
            status: 401 | 403,
            ..
        } | ArangoError::Http {
            status: 401 | 403,
            ..
        }
    )
}

/// No HADES check is in this path: a bare client, one login, one database.
#[tokio::test]
async fn arangodb_itself_refuses_a_login_outside_its_own_database() {
    with_temp_accounts("wall", |fx| async move {
        for own in [&fx.a, &fx.b, &fx.shared] {
            fx.client(own, &own.database)
                .get("collection")
                .await
                .unwrap_or_else(|e| panic!("{} on its own database: {e}", own.user));
        }
        for (who, database) in [
            (&fx.a, &fx.b.database),
            (&fx.b, &fx.a.database),
            (&fx.a, &fx.shared.database),
            (&fx.a, &"_system".to_string()),
            (&fx.shared, &fx.a.database),
            (&fx.shared, &fx.b.database),
        ] {
            let error = fx
                .client(who, database)
                .get("collection")
                .await
                .unwrap_err();
            assert!(
                refused_by_arangodb(&error),
                "{} on {database}: {error}",
                who.user
            );
        }
    })
    .await;
}

/// Review Focus 5.
#[tokio::test]
async fn a_refused_login_names_no_secret() {
    with_temp_accounts("secret", |fx| async move {
        let wrong = hades_core::test_support::TestAccount {
            user: fx.a.user.clone(),
            password: "wrong-s3cret-value".into(),
            database: fx.a.database.clone(),
        };
        let error = fx
            .client(&wrong, &fx.a.database)
            .get("collection")
            .await
            .unwrap_err();
        assert!(refused_by_arangodb(&error), "{error}");
        let shown = format!("{error} {error:?}");
        assert!(
            !shown.contains("wrong-s3cret-value") && !shown.contains("Basic "),
            "{shown}"
        );
    })
    .await;
}
